#!/usr/bin/env python3
# Append a looped-core adapter (WorkspaceEntry + CrossPassMixer + per-pass gated core LoRA + coda LoRA) to a
# Qwen3.8 27B (qwen35) GGUF. Based on loopedqwen by Jason Titus (MIT), https://github.com/jasontitus/loopedqwen
#
# The base GGUF is copied byte for byte: its header entries, tensor infos and the whole tensor data blob keep their
# bytes and offsets, the new keys and tensors are appended after them. The per-pass gates are pre-folded for every
# (T, p) the runtime may pick (T = 2..max_passes, p = 1..T-1), the same fold the adapter's vLLM plugin does at load:
#   workspace  gs = tanh(g_state_base + g_state_pass[pi] + g_state_rem[ri]), gm = g_mix_base + ...
#   mixer      g  = gamma + gamma_pass[pi] + gamma_rem[ri], dk = delta_kappa + ...
#   lora       gate = (1 + pass_delta[pi] + rem_delta[ri]) * alpha / rank     (B stays raw)
#   coda lora  B_eff = B * alpha / rank
# with pi = p - 1, ri = T - 1 - p, both clamped to the trained slots (T_max - 2) when the checkpoint names T_max.
# Column c(T, p) = (T-1)(T-2)/2 + (p-1) of each gate table holds that pass.
#
# Usage: convert_loop_adapter.py BASE.gguf ADAPTER.safetensors OUT.gguf [--passes 3] [--type f16|f32|bf16]
#        [--omega 0.15] [--mtp model-mtp.safetensors]   (the MTP option replaces blk.<n_layer>.* with that head, BF16)

import argparse
import hashlib
import json
import os
import shutil
import struct
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

GGUF_MAGIC = b"GGUF"
T_U8, T_I8, T_U16, T_I16, T_U32, T_I32, T_F32, T_BOOL, T_STR, T_ARR, T_U64, T_I64, T_F64 = range(13)
_SCALAR = {T_U8: "<B", T_I8: "<b", T_U16: "<H", T_I16: "<h", T_U32: "<I", T_I32: "<i", T_F32: "<f",
           T_BOOL: "<?", T_U64: "<Q", T_I64: "<q", T_F64: "<d"}
GGML_F32, GGML_F16, GGML_BF16 = 0, 1, 30
CREDIT = "Based on loopedqwen by Jason Titus (MIT), https://github.com/jasontitus/loopedqwen"


class Reader:
    def __init__(self, path):
        self.f = open(path, "rb")
        self.size = os.fstat(self.f.fileno()).st_size

    def read(self, n):
        b = self.f.read(n)
        if len(b) != n:
            raise ValueError("truncated GGUF")
        return b

    def u32(self):
        return struct.unpack("<I", self.read(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.read(8))[0]

    def string(self):
        return self.read(self.u64()).decode("utf-8")

    def value(self, t):
        if t == T_STR:
            return self.string()
        if t == T_ARR:
            et, n = self.u32(), self.u64()
            return [self.value(et) for _ in range(n)]
        fmt = _SCALAR[t]
        return struct.unpack(fmt, self.read(struct.calcsize(fmt)))[0]


def parse_gguf(path):
    r = Reader(path)
    if r.read(4) != GGUF_MAGIC:
        raise ValueError(f"{path}: not a GGUF file")
    version = r.u32()
    n_tensors, n_kv = r.u64(), r.u64()
    kv_start = r.f.tell()
    kv = {}
    for _ in range(n_kv):
        k = r.string()
        t = r.u32()
        kv[k] = (t, r.value(t))
    kv_end = r.f.tell()
    infos = []
    for _ in range(n_tensors):
        name = r.string()
        nd = r.u32()
        dims = [r.u64() for _ in range(nd)]
        ttype = r.u32()
        off = r.u64()
        infos.append((name, dims, ttype, off))
    info_end = r.f.tell()
    align = kv.get("general.alignment", (T_U32, 32))[1]
    data_start = (info_end + align - 1) // align * align
    r.f.seek(kv_start)
    kv_raw = r.read(kv_end - kv_start)
    return dict(version=version, kv=kv, kv_raw=kv_raw, infos=infos, align=align, data_start=data_start,
                size=r.size, reader=r)


def enc_str(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def enc_kv(key, t, val):
    out = enc_str(key) + struct.pack("<I", t)
    if t == T_STR:
        return out + enc_str(val)
    return out + struct.pack(_SCALAR[t], val)


def enc_info(name, dims, ttype, off):
    out = enc_str(name) + struct.pack("<I", len(dims))
    for d in dims:
        out += struct.pack("<Q", d)
    return out + struct.pack("<IQ", ttype, off)


def to_type(a, ttype):
    a = np.ascontiguousarray(a, dtype=np.float32)
    if ttype == GGML_F32:
        return a.tobytes()
    if ttype == GGML_F16:
        if np.abs(a).max(initial=0.0) > 65504.0:
            raise ValueError("value out of F16 range")
        return a.astype(np.float16).tobytes()
    if ttype == GGML_BF16:
        u = a.view(np.uint32)
        u = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)  # round to nearest even
        return u.tobytes()
    raise ValueError(ttype)


def v_perm(n_k, n_vpk, hd):
    # grouped (by key head) -> tiled V-head order, the same permutation the qwen35 HF converter applies
    return np.arange(n_k * n_vpk * hd).reshape(n_k, n_vpk, hd).transpose(1, 0, 2).reshape(-1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("base")
    ap.add_argument("adapter")
    ap.add_argument("out")
    ap.add_argument("--meta", help="ckpt json (default: adapter path with .json)")
    ap.add_argument("--passes", type=int, default=3, help="default pass count written to the file (runtime: LLAMA_LOOP_PASSES)")
    ap.add_argument("--omega", type=float, default=None, help="LoopCD-hidden omega (default 0.15 for T>=3, else 0)")
    ap.add_argument("--type", choices=["f16", "f32", "bf16"], default="f16", help="type of the adapter matrices")
    ap.add_argument("--mtp", help="replace the base MTP block with this safetensors head (BF16)")
    args = ap.parse_args()

    g = parse_gguf(args.base)
    kv = g["kv"]
    arch = kv["general.architecture"][1]
    if arch != "qwen35":
        sys.exit(f"base arch {arch}: only qwen35 (Qwen3.8 27B) is supported")
    if any(k.startswith(f"{arch}.loop.") for k in kv):
        sys.exit("base already carries loop keys")
    if any("hadamard" in k for k in kv):
        sys.exit("base has Hadamard-folded tensors (grouped V order at runtime): not supported")
    A = lambda k: kv[f"{arch}.{k}"][1]
    n_embd = A("embedding_length")
    n_block = A("block_count")
    n_nextn = kv.get(f"{arch}.nextn_predict_layers", (T_U32, 0))[1]
    n_layer = n_block - n_nextn
    n_k, n_v, hd = A("ssm.group_count"), A("ssm.time_step_rank"), A("ssm.state_size")
    fai = kv.get(f"{arch}.full_attention_interval", (T_U32, 4))[1]
    names = {i[0] for i in g["infos"]}

    meta_path = Path(args.meta) if args.meta else Path(args.adapter).with_suffix(".json")
    meta = json.loads(meta_path.read_text())
    lc = dict(meta.get("loop_config", meta))
    cs, ce = int(lc["core_start"]), int(lc["core_end"])
    max_passes = int(lc.get("max_passes", 8))
    alpha = float(lc.get("lora_alpha", 32.0))
    coda_n = min(int(lc.get("coda_lora_layers", 12)), n_layer - ce)
    per_pass = bool(lc.get("per_pass_conditioning", True))
    if lc.get("mode", "gated_workspace") != "gated_workspace" or lc.get("lora_targets", "routing_and_out") != "routing_and_out":
        sys.exit("only mode=gated_workspace with lora_targets=routing_and_out is supported")
    if meta.get("version", 1) < 2:
        sys.exit("v1 checkpoints (unscaled LoRA, fp32 eval) are not supported")
    raw_tmax = meta.get("T_max", lc.get("T_max", lc.get("t_max")))
    max_slot = max(0, int(raw_tmax) - 2) if raw_tmax is not None and int(raw_tmax) >= 2 else None
    if not (0 < cs < ce < n_layer) or cs % fai or ce % fai or not (2 <= args.passes <= max_passes or args.passes == 1):
        sys.exit("bad loop core or pass count")
    omega = args.omega if args.omega is not None else (0.15 if args.passes >= 3 else 0.0)

    st = load_file(args.adapter)
    wtype = {"f16": GGML_F16, "f32": GGML_F32, "bf16": GGML_BF16}[args.type]

    combos = [(T, p) for T in range(2, max_passes + 1) for p in range(1, T)]
    n_combo = len(combos)

    def clamp(idx, ns):
        cap = ns - 1
        if max_slot is not None:
            cap = min(cap, max(0, int(max_slot)))
        return max(0, min(int(idx), cap))

    def table(base, pas, rem, fn=None):
        cols = []
        for T, p in combos:
            v = base.astype(np.float32).copy()
            if per_pass and pas is not None:
                ns = pas.shape[0]
                v = v + pas[clamp(p - 1, ns)].astype(np.float32) + rem[clamp(T - 1 - p, ns)].astype(np.float32)
            cols.append(fn(v) if fn else v)
        return np.stack(cols, 0)  # [n_combo, n] row-major = ggml {n, n_combo}

    new = []  # (name, array(row-major, ggml ne reversed), ggml type)

    def add(name, arr, ttype):
        if name in names:
            sys.exit(f"tensor {name} already in base")
        new.append((name, np.ascontiguousarray(arr, dtype=np.float32), ttype))

    # workspace entry, stored under the first core block so it lives with the core layers
    w = "workspace_entry."
    add(f"blk.{cs}.loop_ws_norm_s.weight", st[w + "norm_s.weight"], GGML_F32)
    add(f"blk.{cs}.loop_ws_norm_a.weight", st[w + "norm_a.weight"], GGML_F32)
    add(f"blk.{cs}.loop_ws_entry_a.weight", st[w + "entry_a"], wtype)  # [r, 2 n_embd]
    add(f"blk.{cs}.loop_ws_entry_b.weight", st[w + "entry_b"], wtype)  # [n_embd, r]
    add(f"blk.{cs}.loop_ws_gs.weight", table(st[w + "g_state_base"], st.get(w + "g_state_pass"), st.get(w + "g_state_rem"), np.tanh), GGML_F32)
    add(f"blk.{cs}.loop_ws_gm.weight", table(st[w + "g_mix_base"], st.get(w + "g_mix_pass"), st.get(w + "g_mix_rem")), GGML_F32)

    perm_v = v_perm(n_k, n_v // n_k, hd)
    perm_h = v_perm(n_k, n_v // n_k, 1)
    qk_dim = 2 * n_k * hd

    def lora_ab(pfx, tgt, is_recr):
        a, b = st[pfx + ".lora_a"].astype(np.float32), st[pfx + ".lora_b"].astype(np.float32)  # [r, in], [out, r]
        if is_recr and n_k != n_v:
            if tgt == "qkv":
                b = np.concatenate([b[:qk_dim], b[qk_dim:][perm_v]], 0)
            elif tgt in ("beta", "alpha"):
                b = b[perm_h]
            elif tgt == "ssm_out":
                a = a[:, perm_v]
        return a, b

    hf_lin = {"qkv": "linear_attn.in_proj_qkv", "beta": "linear_attn.in_proj_b", "alpha": "linear_attn.in_proj_a",
              "ssm_out": "linear_attn.out_proj"}
    hf_att = {"q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj"}
    hf_mlp = {"up": "mlp.up_proj", "down": "mlp.down_proj"}

    def targets(il):
        is_recr = (il + 1) % fai != 0
        return is_recr, {**(hf_lin if is_recr else hf_att), **hf_mlp}

    for j, il in enumerate(range(cs, ce)):
        m = f"core_steps.{j}.mixer."
        add(f"blk.{il}.loop_mix_norm.weight", st[m + "norm.weight"], GGML_F32)
        add(f"blk.{il}.loop_mix_a.weight", st[m + "mix_a"], wtype)
        add(f"blk.{il}.loop_mix_b.weight", st[m + "mix_b"], wtype)
        add(f"blk.{il}.loop_mix_g.weight", table(st[m + "gamma"], st.get(m + "gamma_pass"), st.get(m + "gamma_rem")), GGML_F32)
        add(f"blk.{il}.loop_mix_dk.weight", table(st[m + "delta_kappa"], st.get(m + "dkappa_pass"), st.get(m + "dkappa_rem")), GGML_F32)
        is_recr, tg = targets(il)
        for tgt, hf in tg.items():
            pfx = f"core_steps.{j}.layer.{hf}"
            a, b = lora_ab(pfx, tgt, is_recr)
            r = a.shape[0]
            scale = alpha / r if alpha > 0 else 1.0
            gate = table(np.ones(r, np.float32), st.get(pfx + ".pass_delta"), st.get(pfx + ".rem_delta")) * np.float32(scale)
            add(f"blk.{il}.loop_lora_a.{tgt}", a, wtype)
            add(f"blk.{il}.loop_lora_b.{tgt}", b, wtype)
            add(f"blk.{il}.loop_lora_g.{tgt}", gate, GGML_F32)

    for j in range(coda_n):
        il = ce + j
        is_recr, tg = targets(il)
        for tgt, hf in tg.items():
            a, b = lora_ab(f"coda.{j}.{hf}", tgt, is_recr)
            scale = alpha / a.shape[0] if alpha > 0 else 1.0
            add(f"blk.{il}.loop_coda_a.{tgt}", a, wtype)
            add(f"blk.{il}.loop_coda_b.{tgt}", b * np.float32(scale), wtype)

    replaced = {}
    if args.mtp:
        if n_nextn != 1:
            sys.exit("--mtp needs a base with one MTP block")
        from safetensors import safe_open
        with safe_open(args.mtp, "pt") as f:
            mt = {k: f.get_tensor(k).float().numpy() for k in f.keys()}
        mp = {"mtp.fc.weight": "nextn.eh_proj", "mtp.pre_fc_norm_embedding.weight": "nextn.enorm",
              "mtp.pre_fc_norm_hidden.weight": "nextn.hnorm", "mtp.norm.weight": "nextn.shared_head_norm",
              "mtp.layers.0.input_layernorm.weight": "attn_norm", "mtp.layers.0.post_attention_layernorm.weight": "post_attention_norm",
              "mtp.layers.0.self_attn.q_proj.weight": "attn_q", "mtp.layers.0.self_attn.k_proj.weight": "attn_k",
              "mtp.layers.0.self_attn.v_proj.weight": "attn_v", "mtp.layers.0.self_attn.o_proj.weight": "attn_output",
              "mtp.layers.0.self_attn.q_norm.weight": "attn_q_norm", "mtp.layers.0.self_attn.k_norm.weight": "attn_k_norm",
              "mtp.layers.0.mlp.gate_proj.weight": "ffn_gate", "mtp.layers.0.mlp.up_proj.weight": "ffn_up",
              "mtp.layers.0.mlp.down_proj.weight": "ffn_down"}
        if set(mt) != set(mp):
            sys.exit(f"unexpected MTP tensors: {sorted(set(mt) ^ set(mp))}")
        for k, v in mt.items():
            nm = f"blk.{n_layer}.{mp[k]}.weight"
            if nm not in names:
                sys.exit(f"base has no {nm}")
            bdims = next(d for n, d, _, _ in g["infos"] if n == nm)
            if list(v.shape[::-1]) != list(bdims):
                sys.exit(f"MTP tensor {k} shape {list(v.shape)} does not match base {nm} {list(bdims)[::-1]}")
            if k.endswith("norm.weight"):
                v = v + np.float32(1.0)  # Qwen3.5 zero-centred RMSNorm, as the HF converter stores it
                replaced[nm] = (np.ascontiguousarray(v, np.float32), GGML_F32)
            else:
                replaced[nm] = (np.ascontiguousarray(v, np.float32), GGML_BF16)

    # ---- write
    align = g["align"]
    pad = lambda n: (align - n % align) % align
    blob_len = g["size"] - g["data_start"]
    off = blob_len + pad(blob_len)
    payload = []  # (offset, bytes)
    new_infos = []
    for name, arr, tt in new:
        b = to_type(arr, tt)
        new_infos.append(enc_info(name, list(arr.shape[::-1]), tt, off))
        payload.append((off, b))
        off += len(b) + pad(len(b))
    repl_infos = {}
    for name, (arr, tt) in replaced.items():
        b = to_type(arr, tt)
        repl_infos[name] = enc_info(name, list(arr.shape[::-1]), tt, off)
        payload.append((off, b))
        off += len(b) + pad(len(b))

    sha = hashlib.sha256()
    with open(args.adapter, "rb") as fa:
        for chunk in iter(lambda: fa.read(1 << 24), b""):
            sha.update(chunk)
    keys = [
        (f"{arch}.loop.start", T_U32, cs), (f"{arch}.loop.end", T_U32, ce),
        (f"{arch}.loop.count", T_U32, args.passes), (f"{arch}.loop.max_passes", T_U32, max_passes),
        (f"{arch}.loop.coda_lora_layers", T_U32, coda_n), (f"{arch}.loop.cd_omega", T_F32, float(omega)),
        (f"{arch}.loop.cd_ref_first", T_BOOL, lc.get("loop_cd_ref", "prev") == "first"),
        (f"{arch}.loop.cd_rms_match", T_BOOL, bool(lc.get("loop_cd_rms_match", True))),
        (f"{arch}.loop.n_combo", T_U32, n_combo),
        (f"{arch}.loop.adapter_sha256", T_STR, sha.hexdigest()),
        (f"{arch}.loop.source", T_STR, CREDIT),
    ]
    kv_raw = g["kv_raw"] + b"".join(enc_kv(*k) for k in keys)
    infos_raw = b"".join(repl_infos.get(n, None) or enc_info(n, d, t, o) for n, d, t, o in g["infos"]) + b"".join(new_infos)
    head = GGUF_MAGIC + struct.pack("<IQQ", g["version"], len(g["infos"]) + len(new), len(kv) + len(keys)) + kv_raw + infos_raw
    head += b"\0" * pad(len(head))

    tmp = args.out + ".part"
    with open(tmp, "wb") as fo:
        fo.write(head)
        src = g["reader"].f
        src.seek(g["data_start"])
        shutil.copyfileobj(src, fo, 1 << 26)
        for o, b in payload:
            cur = fo.tell() - len(head)
            if cur > o:
                raise RuntimeError("payload offset overlap")
            fo.write(b"\0" * (o - cur))
            fo.write(b)
        fo.write(b"\0" * pad(fo.tell() - len(head)))
    os.replace(tmp, args.out)
    n_bytes = sum(len(b) for _, b in payload)
    print(f"{args.out}: +{len(new)} loop tensors ({n_bytes / 2**20:.1f} MiB, {args.type}), {len(replaced)} MTP tensors replaced, "
          f"T={args.passes} omega={omega} max_slot={max_slot} n_combo={n_combo}; base tensor bytes and offsets unchanged")


if __name__ == "__main__":
    main()
