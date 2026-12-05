#!/usr/bin/env python3
# Write a looped-core adapter for Qwen3.8 Flash-Next (qwen4exp) as its own GGUF, loaded next to an unchanged base with
# LLAMA_LOOP_ADAPTER=OUT.gguf.
# Looped Qwen3.8 Flash-Next loop support ported from alesha-pro's looped-qwen4exp work (MIT),
# adapter: https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next. Loop design: Jason Titus.
#
# The per-pass gates are pre-folded for every (T, p) the runtime may pick (T = 2..max_passes, p = 1..T-1), the same fold
# the reference loader does (hc-wide vectors, 4 streams):
#   workspace  gs = tanh(g_state_base + g_state_pass[pi] + g_state_rem[ri]), gm = g_mix_base + ...
#   mixer      g  = gamma + gamma_pass[pi] + gamma_rem[ri], dk = delta_kappa + ...
#   lora       gate = (1 + pass_delta[pi] + rem_delta[ri]) * alpha / rank     (B stays raw)
#   coda lora  B_eff = B * alpha / rank
# with pi = p - 1, ri = T - 1 - p, clamped to the trained slots (t_max - 2 when the checkpoint names t_max).
# Column c(T, p) = (T-1)(T-2)/2 + (p-1) of each gate table holds that pass.
# The LoRA A matrices of one input are stacked (one matmul per layer and input): GDN [qkv|z|beta|alpha], QSA [q|k|v],
# FFN [router|shexp gate|shexp up]; out (out_proj / o_proj) and shexp down keep their own. The dflash bridges are dropped.
# GDN rows follow the base converter's V-head order (grouped by key head -> tiled).
#
# Qwen4-35B-A3B (qwen4_moe, 40 layers) adapter, loop design and adapter: Jason Titus (loopedqwen, MIT): the checkpoint may
#  - set delta_rms_match: the workspace and mixer low-rank deltas are rescaled per stream to the RMS of the state they join,
#    and the gm / gamma / delta_kappa gates are tanh-ed after the per-pass sum (the tables hold the tanh-ed values);
#  - carry a cross-pass mixer on some core layers only (the QSA layers): the others are skipped, the count is written;
#  - have every LoRA B at exactly zero (Open-Channel phase A): then no LoRA is written at all (--keep-zero-lora keeps it).
#
# Usage: convert_loop_adapter_qwen4exp.py BASE.gguf ckpt_final.safetensors OUT.gguf [--passes 2] [--type f16|f32]
#        BASE.gguf supplies the geometry only (any qwen4exp GGUF of the model, the MTP file will do).

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

sys.path.insert(0, str(Path(__file__).parent / "gguf-py"))
import gguf  # noqa: E402

CREDIT = ("Looped Qwen3.8 Flash-Next loop support ported from alesha-pro's looped-qwen4exp work (MIT), "
          "adapter: https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next. Loop design: Jason Titus.")


def v_perm(n_k, n_vpk, hd):
    # grouped (by key head) -> tiled V-head order, the permutation the qwen4exp HF converter applies
    return np.arange(n_k * n_vpk * hd).reshape(n_k, n_vpk, hd).transpose(1, 0, 2).reshape(-1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("base")
    ap.add_argument("adapter")
    ap.add_argument("out")
    ap.add_argument("--meta", help="ckpt json (default: adapter path with .json)")
    ap.add_argument("--passes", type=int, default=2, help="default pass count (runtime: LLAMA_LOOP_PASSES)")
    ap.add_argument("--omega", type=float, default=None, help="LoopCD-hidden omega (default: the checkpoint's)")
    ap.add_argument("--keep-zero-lora", action="store_true", help="write the LoRA even when every B is zero")
    ap.add_argument("--credit", default=CREDIT, help="text of the loop.source key")
    ap.add_argument("--type", choices=["f16", "f32"], default="f16", help="type of the adapter matrices")
    args = ap.parse_args()

    r = gguf.GGUFReader(args.base)
    arch = r.fields["general.architecture"].contents()
    if arch != "qwen4exp":
        sys.exit(f"base arch {arch}: only qwen4exp (Qwen3.8 Flash-Next) is supported")
    A = lambda k: r.fields[f"{arch}.{k}"].contents()
    n_embd, hc = A("embedding_length"), A("hyper_connection.count")
    n_nextn = A("nextn_predict_layers") if f"{arch}.nextn_predict_layers" in r.fields else 0
    n_layer = A("block_count") - n_nextn
    n_k, n_v, hd = A("ssm.group_count"), A("ssm.time_step_rank"), A("ssm.state_size")
    recr = A("attention.recurrent_layers")
    hc_dim = n_embd * hc

    meta_path = Path(args.meta) if args.meta else Path(args.adapter).with_suffix(".json")
    meta = json.loads(meta_path.read_text())
    lc = dict(meta.get("loop_config", meta))
    cs, ce = int(lc["core_start"]), int(lc["core_end"])
    max_passes = int(lc.get("max_passes", 8))
    alpha = float(lc.get("lora_alpha", 32.0))
    coda_n = min(int(lc.get("coda_lora_layers", 8)), n_layer - ce)
    per_pass = bool(lc.get("per_pass_conditioning", True))
    if meta.get("arch", "qwen4_exp") != "qwen4_exp" or lc.get("mode", "gated_workspace") != "gated_workspace":
        sys.exit("only qwen4_exp checkpoints with mode=gated_workspace are supported")
    raw_tmax = meta.get("T_max", lc.get("T_max", lc.get("t_max")))  # the reference loader's order
    max_slot = max(0, int(raw_tmax) - 2) if raw_tmax is not None and int(raw_tmax) >= 2 else None
    if not (0 < cs < ce <= n_layer - coda_n) or not (1 <= args.passes <= max_passes):
        sys.exit("bad loop core or pass count")
    omega = args.omega if args.omega is not None else float(lc.get("loop_cd_omega", 0.0))

    st = load_file(args.adapter)
    delta_rms = bool(lc.get("delta_rms_match", False))
    tnh = np.tanh if delta_rms else None  # the gm / gamma / delta_kappa gates act through tanh when delta_rms_match
    lora_b = [k for k in st if k.endswith(".lora_b")]
    lora_on = not (lora_b and all(not np.any(st[k]) for k in lora_b)) or args.keep_zero_lora
    if not lora_on:
        coda_n = 0
    wtype = np.float16 if args.type == "f16" else np.float32
    combos = [(T, p) for T in range(2, max_passes + 1) for p in range(1, T)]

    def clamp(idx, ns):
        cap = ns - 1 if max_slot is None else min(ns - 1, max_slot)
        return max(0, min(int(idx), cap))

    def table(base, pas, rem, fn=None):
        cols = []
        for T, p in combos:
            v = base.astype(np.float32).copy()
            if per_pass and pas is not None and rem is not None:
                ns = pas.shape[0]
                v = v + pas[clamp(p - 1, ns)].astype(np.float32) + rem[clamp(T - 1 - p, ns)].astype(np.float32)
            cols.append(fn(v) if fn else v)
        return np.stack(cols, 0)  # [n_combo, n] row-major = ggml {n, n_combo}

    out = []  # (name, array row-major)
    used = set()

    def get(k):
        used.add(k)
        return st[k].astype(np.float32)

    def opt(k):
        return get(k) if k in st else None

    def mat(a):
        a = np.ascontiguousarray(a, dtype=np.float32)
        if wtype == np.float16 and np.abs(a).max(initial=0.0) > 65504.0:
            sys.exit("value out of F16 range, use --type f32")
        return a.astype(wtype)

    def stream(v):  # [hc_dim] -> [hc, n_embd] = ggml {n_embd, hc}
        return np.ascontiguousarray(v.reshape(hc, n_embd), dtype=np.float32)

    w = "workspace_entry."
    out += [
        (f"blk.{cs}.loop_ws_norm_s.weight", stream(get(w + "norm_s.weight"))),
        (f"blk.{cs}.loop_ws_norm_a.weight", stream(get(w + "norm_a.weight"))),
        (f"blk.{cs}.loop_ws_entry_a.weight", mat(get(w + "entry_a"))),  # [r, 2 hc_dim]
        (f"blk.{cs}.loop_ws_entry_b.weight", mat(get(w + "entry_b"))),  # [hc_dim, r]
        (f"blk.{cs}.loop_ws_gs.weight", table(get(w + "g_state_base"), opt(w + "g_state_pass"), opt(w + "g_state_rem"), np.tanh)),
        (f"blk.{cs}.loop_ws_gm.weight", table(get(w + "g_mix_base"), opt(w + "g_mix_pass"), opt(w + "g_mix_rem"), tnh)),
    ]

    perm_v, perm_h, qk_dim = v_perm(n_k, n_v // n_k, hd), v_perm(n_k, n_v // n_k, 1), 2 * n_k * hd
    # group -> [(gguf target, hf name)]
    gdn = [("qkv", "linear_attn.in_proj_qkv"), ("z", "linear_attn.in_proj_z"),
           ("beta", "linear_attn.in_proj_b"), ("alpha", "linear_attn.in_proj_a")]
    qsa = [("q", "self_attn.q_proj"), ("k", "self_attn.k_proj"), ("v", "self_attn.v_proj")]
    ffn = [("router", "mlp.gate"), ("sh_gate", "mlp.shared_expert.gate_proj"), ("sh_up", "mlp.shared_expert.up_proj")]

    def groups(il):
        is_recr = bool(recr[il])
        return is_recr, [("att", gdn if is_recr else qsa), ("ffn", ffn),
                         ("out", [("out", "linear_attn.out_proj" if is_recr else "self_attn.o_proj")]),
                         ("down", [("sh_down", "mlp.shared_expert.down_proj")])]

    def lora_ab(pfx, tgt, is_recr):
        if pfx + ".lora_a" not in st:
            sys.exit(f"adapter has no LoRA for {pfx} (use the zero-LoRA strip, or an adapter that carries it)")
        a, b = get(pfx + ".lora_a"), get(pfx + ".lora_b")  # [r, in], [out, r]
        if is_recr and n_k != n_v:
            if tgt == "qkv":
                b = np.concatenate([b[:qk_dim], b[qk_dim:][perm_v]], 0)
            elif tgt == "z":
                b = b[perm_v]
            elif tgt in ("beta", "alpha"):
                b = b[perm_h]
            elif tgt == "out":
                a = a[:, perm_v]
        return a, b

    def add_layer(il, pfx, core):
        is_recr, gs = groups(il)
        kind = "lora" if core else "coda"
        for grp, tgts in gs:
            As, gates = [], []
            for tgt, hf in tgts:
                p = f"{pfx}{hf}"
                a, b = lora_ab(p, tgt, is_recr)
                rk = a.shape[0]
                scale = np.float32(alpha / rk if alpha > 0 else 1.0)
                As.append(a)
                if core:
                    gates.append(table(np.ones(rk, np.float32), opt(p + ".pass_delta"), opt(p + ".rem_delta")) * scale)
                else:
                    b = b * scale
                out.append((f"blk.{il}.loop_{kind}_b.{tgt}", mat(b)))
            out.append((f"blk.{il}.loop_{kind}_a.{grp}", mat(np.concatenate(As, 0))))
            if core:
                out.append((f"blk.{il}.loop_lora_g.{grp}", np.concatenate(gates, 1).astype(np.float32)))

    n_mixer = 0
    for j, il in enumerate(range(cs, ce)):
        m = f"core_steps.{j}.mixer."
        if m + "gamma" in st:
            n_mixer += 1
            out += [
                (f"blk.{il}.loop_mix_norm.weight", stream(get(m + "norm.weight"))),
                (f"blk.{il}.loop_mix_a.weight", mat(get(m + "mix_a"))),
                (f"blk.{il}.loop_mix_b.weight", mat(get(m + "mix_b"))),
                (f"blk.{il}.loop_mix_g.weight", table(get(m + "gamma"), opt(m + "gamma_pass"), opt(m + "gamma_rem"), tnh)),
                (f"blk.{il}.loop_mix_dk.weight", table(get(m + "delta_kappa"), opt(m + "dkappa_pass"), opt(m + "dkappa_rem"), tnh)),
            ]
        if lora_on:
            add_layer(il, f"core_steps.{j}.layer.", True)
    for j in range(coda_n):
        add_layer(ce + j, f"coda.{j}.", False)

    if not lora_on:  # zero B: the A matrices and per-pass LoRA gates do nothing and are not written
        used |= {k for k in st if k.endswith((".lora_a", ".lora_b", ".pass_delta", ".rem_delta"))}
    left = sorted(k for k in st if k not in used and not k.startswith("dflash_bridges."))
    if left:
        sys.exit(f"adapter tensors not converted: {left[:8]} ({len(left)})")

    sha = hashlib.sha256()
    with open(args.adapter, "rb") as fa:
        for chunk in iter(lambda: fa.read(1 << 24), b""):
            sha.update(chunk)

    wr = gguf.GGUFWriter(args.out, arch)
    wr.add_name("looped-qwen4exp adapter")
    k = f"{arch}.loop."
    wr.add_uint32(k + "start", cs)
    wr.add_uint32(k + "end", ce)
    wr.add_uint32(k + "count", args.passes)
    wr.add_uint32(k + "max_passes", max_passes)
    wr.add_uint32(k + "coda_lora_layers", coda_n)
    wr.add_bool(k + "delta_rms_match", delta_rms)
    wr.add_bool(k + "lora", lora_on)
    wr.add_uint32(k + "mixers", n_mixer)
    wr.add_float32(k + "cd_omega", float(omega))
    wr.add_bool(k + "cd_ref_first", lc.get("loop_cd_ref", "prev") == "first")
    wr.add_uint32(k + "n_combo", len(combos))
    wr.add_string(k + "adapter_sha256", sha.hexdigest())
    wr.add_string(k + "source", args.credit)
    n_bytes = 0
    for name, arr in out:
        wr.add_tensor(name, np.ascontiguousarray(arr))
        n_bytes += arr.nbytes
    wr.write_header_to_file()
    wr.write_kv_data_to_file()
    wr.write_tensors_to_file()
    wr.close()
    print(f"{args.out}: {len(out)} loop tensors ({n_bytes / 2**20:.1f} MiB, {args.type}), core [{cs}, {ce}), coda {coda_n}, "
          f"T={args.passes} omega={omega} max_slot={max_slot} n_combo={len(combos)} delta_rms_match={delta_rms} "
          f"mixers={n_mixer}/{ce - cs} lora={lora_on}")


if __name__ == "__main__":
    main()
