"""CPU unit tests for AIF25_V3 scale-multiplier autograd, atomic GGUF patching, NemoChonk graph, and Forward-KL healing."""

from __future__ import annotations

import hashlib
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from amp_train import (  # noqa: E402
    AIF25V3ScaleFunction,
    AIF25V3ScaleLinear,
    AmpDType,
    AmpGGUFFile,
    AmpWeightHandle,
    NemoChonkModel,
    ScaleHealConfig,
    extract_aif25v3_scales,
    load_amp_train_lib,
    patch_gguf_aif25v3_scales_and_norms,
    run_scale_norm_healing,
    sha256_aif25v3_trellis_bytes,
)
from amp_train.ffi import check_status  # noqa: E402
from amp_train.nemochonk import _gdn_l2_norm, _relu_clamp_sqr  # noqa: E402

GGML_TYPE_F32 = 0
GGML_TYPE_I16 = 25
GGML_TYPE_Q8_0 = 8
GGML_TYPE_MXFP4 = 39
GGML_TYPE_AIF25_V3 = 155
GGML_TYPE_AIF25_V3_128 = 156


def _write_gguf_v3(
    path: Path,
    kvs: Sequence[Tuple[str, str, object]],
    tensors: Sequence[Tuple[str, int, Sequence[int], bytes]],
    alignment: int = 32,
) -> None:
    """GGUF v3 writer supporting scalars, string, and int32/uint32 arrays."""
    T_U32, T_I32, T_F32, T_BOOL, T_STR, T_ARR, T_I64 = 4, 5, 6, 7, 8, 9, 11

    def pstr(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    out = bytearray(struct.pack("<IIQQ", 0x46554747, 3, len(tensors), len(kvs)))
    for k, kind, val in kvs:
        out += pstr(k)
        if kind == "str":
            out += struct.pack("<I", T_STR) + pstr(str(val))
        elif kind == "u32":
            out += struct.pack("<II", T_U32, int(val))
        elif kind == "i64":
            out += struct.pack("<Iq", T_I64, int(val))
        elif kind == "f32":
            out += struct.pack("<If", T_F32, float(val))
        elif kind == "bool":
            out += struct.pack("<IB", T_BOOL, 1 if val else 0)
        elif kind == "i32_arr":
            vals = list(val)
            out += struct.pack("<IIQ", T_ARR, T_I32, len(vals))
            for v in vals:
                out += struct.pack("<i", int(v))
        else:
            raise ValueError(kind)

    cur = 0
    payloads: List[Tuple[int, bytes]] = []
    for name, gtype, ne, raw in tensors:
        out += pstr(name) + struct.pack("<I", len(ne))
        for d in ne:
            out += struct.pack("<Q", int(d))
        out += struct.pack("<IQ", int(gtype), cur)
        payloads.append((cur, raw))
        cur += len(raw)
        if cur % alignment:
            cur += alignment - (cur % alignment)
    if len(out) % alignment:
        out += b"\x00" * (alignment - (len(out) % alignment))
    base = len(out)
    for off, raw in payloads:
        pad = base + off - len(out)
        if pad > 0:
            out += b"\x00" * pad
        out += raw
    path.write_bytes(bytes(out))


def _make_aif25v3_bytes(lib, gtype: int, K: int, M: int, E: int = 1, seed: int = 1, zero_row0: bool = False) -> bytes:
    g = torch.Generator().manual_seed(seed)
    span = 256 if gtype == GGML_TYPE_AIF25_V3 else 128
    blk_b = 1312 if span == 256 else 672
    sb = int(lib.amp_type_slice_nbytes(gtype, K, M))
    raw = bytearray(torch.randint(0, 255, (sb * E,), generator=g, dtype=torch.uint8).numpy().tobytes())
    n_slabs, n_blk = M // 16, K // span
    for e in range(E):
        for sl in range(n_slabs):
            for b in range(n_blk):
                off = e * sb + (sl * n_blk + b) * blk_b
                for r in range(16):
                    v = 0.0 if (zero_row0 and e == 0 and sl == 0 and b == 0 and r == 0) else float(0.01 + 0.002 * ((r + b) % 5))
                    bits = torch.tensor(v, dtype=torch.float16).view(torch.uint16).item()
                    struct.pack_into("<H", raw, off + 2 * r, bits)
    return bytes(raw)


def _make_mxfp4_bytes(K: int, M: int, E: int = 1, seed: int = 2) -> bytes:
    g = torch.Generator().manual_seed(seed)
    nb = (E * M * K) // 32
    raw = bytearray(torch.randint(0, 255, (nb * 17,), generator=g, dtype=torch.uint8).numpy().tobytes())
    exps = torch.randint(118, 124, (nb,), generator=g, dtype=torch.uint8).numpy()
    for i in range(nb):
        raw[i * 17] = int(exps[i])
    return bytes(raw)


def _make_f32_bytes(shape: Tuple[int, ...], std: float = 0.1, seed: int = 3) -> bytes:
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(shape, generator=g, dtype=torch.float32) * std).contiguous().numpy().astype("<f4").tobytes()


def test_aif25v3_scale_gradcheck_and_zero_scale() -> None:
    lib = load_amp_train_lib(prefer_cuda=False)
    for gtype, K in ((GGML_TYPE_AIF25_V3, 512), (GGML_TYPE_AIF25_V3_128, 256)):
        M = 32
        span = 256 if gtype == GGML_TYPE_AIF25_V3 else 128
        raw = _make_aif25v3_bytes(lib, gtype, K, M, E=1, seed=10 + gtype, zero_row0=True)
        d_u16, _ = extract_aif25v3_scales(raw, gtype, K, M, 1)
        assert d_u16[0, 0, 0] == 0, "expected row 0 block 0 zero scale"
        h = AmpWeightHandle(
            name="test.aif25.weight", ggml_type=gtype, K=K, M=M, n_slices=1, nbytes=len(raw),
            is_ai_plus=True, rot_block=span, slab_rows=16, default_tile_dtype=AmpDType.BF16,
            storage=torch.frombuffer(bytearray(raw), dtype=torch.uint8),
        )
        mod = AIF25V3ScaleLinear(h, d_u16, m_tile=16, scale_dtype=torch.float64, lib=lib)
        with torch.no_grad():
            mod.scale_mult.copy_(0.8 + 0.4 * torch.rand_like(mod.scale_mult))
        x = torch.randn((3, K), dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(
            lambda inp, s: AIF25V3ScaleFunction.apply(inp, s, h, 0, span, 16, lib),
            (x, mod.scale_mult), eps=1e-6, atol=1e-5, rtol=1e-4,
        )
        # Zero-scale row 0 block 0 must yield exactly 0 gradient and keep exact 0x0000 after export.
        y = mod(x)
        y.sum().backward()
        assert torch.isfinite(mod.scale_mult.grad).all()
        assert float(mod.scale_mult.grad[0, 0]) == 0.0
        patched = mod.patched_scales_u16()
        assert patched[0, 0, 0] == 0
    print("[PASS] test_aif25v3_scale_gradcheck_and_zero_scale (V3 H256 + V3_128 H128 + d_init==0)")


def test_atomic_gguf_scale_and_norm_patch_roundtrip() -> None:
    lib = load_amp_train_lib(prefer_cuda=False)
    K, M, E = 512, 32, 3
    raw_v3 = _make_aif25v3_bytes(lib, GGML_TYPE_AIF25_V3, K, M, E=E, seed=91, zero_row0=True)
    raw_mx = _make_mxfp4_bytes(K, M, E=2, seed=92)
    norm_init = np.linspace(0.5, 1.5, K, dtype="<f4")
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "src.gguf"
        dst = Path(td) / "dst.gguf"
        kvs = [("general.architecture", "str", "nemochonk"), ("ait.format_version", "u32", 2)]
        tensors = [
            ("blk.0.attn_norm.weight", GGML_TYPE_F32, [K], norm_init.tobytes()),
            ("blk.0.ffn_up_exps_hot.weight", GGML_TYPE_MXFP4, [K, M, 2], raw_mx),
            ("blk.0.ffn_up_exps_cold.weight", GGML_TYPE_AIF25_V3, [K, M, E], raw_v3),
        ]
        _write_gguf_v3(src, kvs, tensors)
        trellis_sha_before = sha256_aif25v3_trellis_bytes(src, "blk.0.ffn_up_exps_cold.weight", lib=lib)
        with AmpGGUFFile(src, lib=lib) as gf:
            mx_sha_before = hashlib.sha256(gf.load_tensor_bytes("blk.0.ffn_up_exps_hot.weight").numpy().tobytes()).hexdigest()
        d0_u16, _ = extract_aif25v3_scales(raw_v3, GGML_TYPE_AIF25_V3, K, M, E)
        s_mult = np.ones_like(d0_u16, dtype=np.float32)
        s_mult[1, 17, 1] = 1.375
        s_mult[0, 0, 0] = 2.5  # zero d_init must remain 0x0000
        from amp_train.aif25_scale import compute_patched_d_u16
        d_new_u16 = compute_patched_d_u16(d0_u16, s_mult)
        norm_new = (norm_init * 1.125).astype("<f4")

        # Non-finite update must fail loudly without creating dst.
        bad_norm = norm_new.copy()
        bad_norm[3] = np.nan
        try:
            patch_gguf_aif25v3_scales_and_norms(src, dst, {"blk.0.ffn_up_exps_cold.weight": d_new_u16}, {"blk.0.attn_norm.weight": bad_norm}, lib=lib)
            raise AssertionError("NaN norm must fail")
        except ValueError:
            assert not dst.exists()

        # Tiny chunk_bytes=137 forces scale headers to straddle chunk boundaries!
        patch_gguf_aif25v3_scales_and_norms(
            src, dst, {"blk.0.ffn_up_exps_cold.weight": d_new_u16}, {"blk.0.attn_norm.weight": norm_new},
            verify=True, chunk_bytes=137, lib=lib,
        )
        assert sha256_aif25v3_trellis_bytes(dst, "blk.0.ffn_up_exps_cold.weight", lib=lib) == trellis_sha_before
        with AmpGGUFFile(dst, lib=lib) as gf_d:
            mx_sha_after = hashlib.sha256(gf_d.load_tensor_bytes("blk.0.ffn_up_exps_hot.weight").numpy().tobytes()).hexdigest()
            assert mx_sha_after == mx_sha_before
            got_u16, _ = extract_aif25v3_scales(gf_d.load_tensor_bytes("blk.0.ffn_up_exps_cold.weight").numpy(), GGML_TYPE_AIF25_V3, K, M, E)
            assert np.array_equal(got_u16, d_new_u16)
            assert got_u16[0, 0, 0] == 0
            # In-place dst == src atomic patch roundtrip.
        patch_gguf_aif25v3_scales_and_norms(dst, dst, {"blk.0.ffn_up_exps_cold.weight": d0_u16}, {"blk.0.attn_norm.weight": norm_init}, verify=True, chunk_bytes=137, lib=lib)
        assert sha256_aif25v3_trellis_bytes(dst, "blk.0.ffn_up_exps_cold.weight", lib=lib) == trellis_sha_before
    print("[PASS] test_atomic_gguf_scale_and_norm_patch_roundtrip (chunk-straddle, in-place, bit-exact trellis+MXFP4 SHA)")


def _build_synthetic_nemochonk_gguf(lib, path: Path) -> Tuple[int, int]:
    """2-layer synthetic NemoChonk (L0=GDP+Dense, L1=DSA+LatentMoE hot MXFP4/cold AIF25_V3, plus ignored blk.2 MTP)."""
    D, H_att, d_head, V = 256, 4, 64, 64
    h_ssm, d_state, v_head, r_hh, d_conv = 2, 128, 64, 3, 4
    d_inner = h_ssm * v_head
    d_ssm_k = h_ssm * d_state
    C_conv = d_ssm_k + r_hh * (d_ssm_k + d_inner)
    idx_h, idx_d, top_k = 2, 128, 4  # T=8 > top_k=4 exercises lightning indexer!
    d_lat, f_exp, n_exp, n_used = 256, 256, 4, 2
    hc = 3

    kvs = [
        ("general.architecture", "str", "nemochonk"),
        ("nemochonk.block_count", "i64", 2),
        ("nemochonk.embedding_length", "i64", D),
        ("nemochonk.attention.head_count", "i64", H_att),
        ("nemochonk.attention.head_count_kv", "i32_arr", [0, 1]),
        ("nemochonk.attention.key_length", "i64", d_head),
        ("nemochonk.feed_forward_length", "i32_arr", [256, 0]),
        ("nemochonk.expert_feed_forward_length", "i32_arr", [0, f_exp]),
        ("nemochonk.expert_count", "i64", n_exp),
        ("nemochonk.expert_used_count", "i64", n_used),
        ("nemochonk.moe_latent_size", "i64", d_lat),
        ("nemochonk.hyper_connection.count", "i64", hc),
        ("nemochonk.ssm.conv_kernel", "i64", d_conv),
        ("nemochonk.ssm.inner_size", "i64", d_inner),
        ("nemochonk.ssm.state_size", "i64", d_state),
        ("nemochonk.ssm.time_step_rank", "i64", h_ssm),
        ("nemochonk.ssm.group_count", "i64", h_ssm),
        ("nemochonk.ssm.decay_min", "f32", -10.0),
        ("nemochonk.attention.indexer.head_count", "i64", idx_h),
        ("nemochonk.attention.indexer.key_length", "i64", idx_d),
        ("nemochonk.attention.indexer.top_k", "i64", top_k),
        ("nemochonk.attention.layer_norm_rms_epsilon", "f32", 1e-6),
        ("nemochonk.attention.layer_norm_epsilon", "f32", 1e-5),
        ("nemochonk.expert_weights_norm", "bool", True),
        ("nemochonk.expert_weights_scale", "f32", 1.5),
        ("nemochonk.router_bias_space", "str", "score"),
        ("ait.format_version", "u32", 2),
    ]
    ones_f = lambda n: np.ones(n, dtype="<f4").tobytes()
    hc_mix_id = np.eye(hc, dtype="<f4").tobytes()
    hc_w = np.full(hc, 1.0 / hc, dtype="<f4").tobytes()

    # Perm: expert 0,2 -> hot (slots 0,1 MXFP4); expert 1,3 -> cold (slots 0,1 AIF25_V3).
    perm = np.array([0, 0x8000 | 0, 1, 0x8000 | 1], dtype=np.uint16).view("<i2").tobytes()
    tensors = [
        ("token_embd.weight", GGML_TYPE_Q8_0, [D, V], _make_f32_to_q8(D, V, seed=1)),
        ("output.weight", GGML_TYPE_F32, [D, V], _make_f32_bytes((V, D), 0.1, 2)),
        ("output_norm.weight", GGML_TYPE_F32, [D], ones_f(D)),
        ("hc_head_read.weight", GGML_TYPE_F32, [hc], hc_w),
        # Layer 0: GDP linear attention + dense FFN
        ("blk.0.attn_norm.weight", GGML_TYPE_F32, [D], ones_f(D)),
        ("blk.0.hc_attn_read.weight", GGML_TYPE_F32, [hc], hc_w),
        ("blk.0.hc_attn_write.weight", GGML_TYPE_F32, [hc], hc_w),
        ("blk.0.hc_attn_mix.weight", GGML_TYPE_F32, [hc, hc], hc_mix_id),
        ("blk.0.attn_q.weight", GGML_TYPE_F32, [D, d_ssm_k], _make_f32_bytes((d_ssm_k, D), 0.05, 10)),
        ("blk.0.attn_k.weight", GGML_TYPE_F32, [D, d_ssm_k * r_hh], _make_f32_bytes((d_ssm_k * r_hh, D), 0.05, 11)),
        ("blk.0.attn_v.weight", GGML_TYPE_F32, [D, d_inner * r_hh], _make_f32_bytes((d_inner * r_hh, D), 0.05, 12)),
        ("blk.0.attn_output.weight", GGML_TYPE_F32, [d_inner, D], _make_f32_bytes((D, d_inner), 0.05, 13)),
        ("blk.0.attn_gate.weight", GGML_TYPE_F32, [D, d_inner], _make_f32_bytes((d_inner, D), 0.05, 14)),
        ("blk.0.ssm_conv1d.weight", GGML_TYPE_F32, [d_conv, C_conv], _make_f32_bytes((C_conv, d_conv), 0.2, 15)),
        ("blk.0.ssm_alpha.weight", GGML_TYPE_F32, [D, h_ssm], _make_f32_bytes((h_ssm, D), 0.05, 16)),
        ("blk.0.ssm_beta.weight", GGML_TYPE_F32, [D, h_ssm * r_hh], _make_f32_bytes((h_ssm * r_hh, D), 0.05, 17)),
        ("blk.0.ssm_a.weight", GGML_TYPE_F32, [h_ssm], np.full(h_ssm, -0.5, dtype="<f4").tobytes()),
        ("blk.0.ssm_dt.bias", GGML_TYPE_F32, [h_ssm], np.zeros(h_ssm, dtype="<f4").tobytes()),
        ("blk.0.ssm_norm.weight", GGML_TYPE_F32, [d_inner], ones_f(d_inner)),
        ("blk.0.ffn_norm.weight", GGML_TYPE_F32, [D], ones_f(D)),
        ("blk.0.hc_ffn_read.weight", GGML_TYPE_F32, [hc], hc_w),
        ("blk.0.hc_ffn_write.weight", GGML_TYPE_F32, [hc], hc_w),
        ("blk.0.hc_ffn_mix.weight", GGML_TYPE_F32, [hc, hc], hc_mix_id),
        ("blk.0.ffn_up.weight", GGML_TYPE_AIF25_V3, [D, 256], _make_aif25v3_bytes(lib, GGML_TYPE_AIF25_V3, D, 256, 1, 20)),
        ("blk.0.ffn_down.weight", GGML_TYPE_MXFP4, [256, D], _make_mxfp4_bytes(256, D, 1, 21)),
        # Layer 1: DSA sparse MQA + lightning indexer + split MXFP4/AIF25_V3 latent MoE
        ("blk.1.attn_norm.weight", GGML_TYPE_F32, [D], ones_f(D)),
        ("blk.1.hc_attn_read.weight", GGML_TYPE_F32, [hc], hc_w),
        ("blk.1.hc_attn_write.weight", GGML_TYPE_F32, [hc], hc_w),
        ("blk.1.hc_attn_mix.weight", GGML_TYPE_F32, [hc, hc], hc_mix_id),
        ("blk.1.attn_q.weight", GGML_TYPE_F32, [D, H_att * d_head], _make_f32_bytes((H_att * d_head, D), 0.05, 30)),
        ("blk.1.attn_k.weight", GGML_TYPE_F32, [D, d_head], _make_f32_bytes((d_head, D), 0.05, 31)),
        ("blk.1.attn_v.weight", GGML_TYPE_F32, [D, d_head], _make_f32_bytes((d_head, D), 0.05, 32)),
        ("blk.1.attn_output.weight", GGML_TYPE_F32, [H_att * d_head, D], _make_f32_bytes((D, H_att * d_head), 0.05, 33)),
        ("blk.1.indexer.q_norm.weight", GGML_TYPE_F32, [D], ones_f(D)),
        ("blk.1.indexer.q_norm.bias", GGML_TYPE_F32, [D], np.zeros(D, dtype="<f4").tobytes()),
        ("blk.1.indexer.k_norm.weight", GGML_TYPE_F32, [idx_d], ones_f(idx_d)),
        ("blk.1.indexer.k_norm.bias", GGML_TYPE_F32, [idx_d], np.zeros(idx_d, dtype="<f4").tobytes()),
        ("blk.1.indexer.attn_q_b.weight", GGML_TYPE_F32, [D, idx_d * idx_h], _make_f32_bytes((idx_d * idx_h, D), 0.05, 34)),
        ("blk.1.indexer.attn_k.weight", GGML_TYPE_F32, [D, idx_d], _make_f32_bytes((idx_d, D), 0.05, 35)),
        ("blk.1.indexer.proj.weight", GGML_TYPE_F32, [D, idx_h], _make_f32_bytes((idx_h, D), 0.05, 36)),
        ("blk.1.ffn_norm.weight", GGML_TYPE_F32, [D], ones_f(D)),
        ("blk.1.hc_ffn_read.weight", GGML_TYPE_F32, [hc], hc_w),
        ("blk.1.hc_ffn_write.weight", GGML_TYPE_F32, [hc], hc_w),
        ("blk.1.hc_ffn_mix.weight", GGML_TYPE_F32, [hc, hc], hc_mix_id),
        ("blk.1.hc_moe_read.weight", GGML_TYPE_F32, [hc], hc_w),
        ("blk.1.ffn_pre_exp_norm.weight", GGML_TYPE_F32, [D], ones_f(D)),
        ("blk.1.ffn_gate_inp.weight", GGML_TYPE_F32, [D, n_exp], _make_f32_bytes((n_exp, D), 0.1, 37)),
        ("blk.1.exp_probs_b.bias", GGML_TYPE_F32, [n_exp], np.array([0.0, 0.5, 0.0, 0.5], dtype="<f4").tobytes()),
        ("blk.1.ffn_latent_down.weight", GGML_TYPE_F32, [D, d_lat], _make_f32_bytes((d_lat, D), 0.05, 38)),
        ("blk.1.ffn_latent_up.weight", GGML_TYPE_F32, [d_lat, D], _make_f32_bytes((D, d_lat), 0.05, 39)),
        ("blk.1.ffn_routed_norm.weight", GGML_TYPE_F32, [d_lat], ones_f(d_lat)),
        ("blk.1.ffn_up_shexp.weight", GGML_TYPE_F32, [D, f_exp], _make_f32_bytes((f_exp, D), 0.05, 40)),
        ("blk.1.ffn_down_shexp.weight", GGML_TYPE_F32, [f_exp, D], _make_f32_bytes((D, f_exp), 0.05, 41)),
        ("blk.1.ffn_exps_perm.weight", GGML_TYPE_I16, [n_exp], perm),
        ("blk.1.ffn_up_exps_hot.weight", GGML_TYPE_MXFP4, [d_lat, f_exp, 2], _make_mxfp4_bytes(d_lat, f_exp, 2, 42)),
        ("blk.1.ffn_down_exps_hot.weight", GGML_TYPE_MXFP4, [f_exp, d_lat, 2], _make_mxfp4_bytes(f_exp, d_lat, 2, 43)),
        ("blk.1.ffn_up_exps_cold.weight", GGML_TYPE_AIF25_V3, [d_lat, f_exp, 2], _make_aif25v3_bytes(lib, GGML_TYPE_AIF25_V3, d_lat, f_exp, 2, 44)),
        ("blk.1.ffn_down_exps_cold.weight", GGML_TYPE_AIF25_V3, [f_exp, d_lat, 2], _make_aif25v3_bytes(lib, GGML_TYPE_AIF25_V3, f_exp, d_lat, 2, 45)),
        # Ignored MTP head blk.2.*
        ("blk.2.attn_norm.weight", GGML_TYPE_F32, [D], ones_f(D)),
    ]
    _write_gguf_v3(path, kvs, tensors)
    return V, D


def _make_f32_to_q8(K: int, M: int, seed: int) -> bytes:
    g = torch.Generator().manual_seed(seed)
    nb = (M * K) // 32
    buf = bytearray(nb * 34)
    sc = torch.tensor(0.01, dtype=torch.float16).view(torch.uint16).item()
    qs = torch.randint(-32, 32, (nb, 32), generator=g, dtype=torch.int8).view(torch.uint8).numpy()
    for i in range(nb):
        struct.pack_into("<H", buf, i * 34, sc)
        buf[i * 34 + 2 : i * 34 + 34] = qs[i].tobytes()
    return bytes(buf)


def test_nemochonk_graph_and_scale_norm_healing_loop() -> None:
    lib = load_amp_train_lib(prefer_cuda=False)
    # Sanity-check exact helper equations against llama.cpp formulas.
    z = torch.tensor([-2.0, 0.0, 8.0, 100.0])
    assert torch.allclose(_relu_clamp_sqr(z, 16.0), (F.relu(16.0 * torch.tanh(z / 16.0))) ** 2)
    q = torch.randn(4, 128)
    assert torch.allclose(_gdn_l2_norm(q, 1e-6), q / torch.sqrt(q.square().sum(dim=-1, keepdim=True) + 1e-6), atol=1e-6)

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        gguf_path = td_p / "mini_nemo.gguf"
        out_gguf = td_p / "mini_nemo_healed.gguf"
        cache_dir = td_p / "teacher_cache"
        cache_dir.mkdir()
        V, D = _build_synthetic_nemochonk_gguf(lib, gguf_path)

        # Build teacher hidden cache from unperturbed model, then perturb student norms so initial KL > 0.
        with AmpGGUFFile(gguf_path, lib=lib) as gf:
            teacher_model = NemoChonkModel(gf, device="cpu", heal_scales=True, strict=True, lib=lib)
            torch.manual_seed(77)
            ids = torch.randint(0, V, (10, 8), dtype=torch.int64)  # T=8 > top_k=4 exercises lightning indexer!
            with torch.no_grad():
                ht = teacher_model.forward_hidden(ids).to(torch.float16).numpy()
            np.save(cache_dir / "input_ids.npy", ids.numpy().astype(np.int32))
            np.save(cache_dir / "teacher_hidden.npy", ht)
            (cache_dir / "splits.json").write_text(json.dumps(["train"] * 8 + ["val"] * 2))

        # Perturb output_norm + blk.1.ffn_routed_norm into a "degraded student" GGUF.
        student_gguf = td_p / "mini_nemo_student.gguf"
        patch_gguf_aif25v3_scales_and_norms(
            gguf_path, student_gguf, {},
            {
                "output_norm.weight": np.full(D, 1.15, dtype="<f4"),
                "blk.1.ffn_routed_norm.weight": np.full(D, 0.85, dtype="<f4"),
            },
            verify=True, lib=lib,
        )
        cold_up_sha = sha256_aif25v3_trellis_bytes(student_gguf, "blk.1.ffn_up_exps_cold.weight", lib=lib)
        cold_dn_sha = sha256_aif25v3_trellis_bytes(student_gguf, "blk.1.ffn_down_exps_cold.weight", lib=lib)
        with AmpGGUFFile(student_gguf, lib=lib) as gf_s:
            hot_sha_before = hashlib.sha256(gf_s.load_tensor_bytes("blk.1.ffn_up_exps_hot.weight").numpy().tobytes()).hexdigest()

        # Verify --dry-run CLI works cleanly without creating out_gguf.
        proc = subprocess.run(
            [
                sys.executable, "-m", "amp_train.scale_heal",
                "--student-gguf", str(student_gguf),
                "--teacher-cache", str(cache_dir),
                "--out-gguf", str(out_gguf),
                "--device", "cpu",
                "--n-chunk", "4",
                "--m-tile-vocab", "16",
                "--m-tile-scale", "32",
                "--dry-run",
            ],
            cwd=str(ROOT), check=True, capture_output=True, text=True,
        )
        dry = json.loads(proc.stdout)
        assert dry["dry_run"] is True and not out_gguf.exists()
        assert dry["n_scale_params"] > 0 and dry["n_norm_params"] > 0

        # Run actual scale+norm Forward-KL healing loop and verify KL strictly drops on train & val!
        cfg = ScaleHealConfig(steps=30, lr=5e-2, batch_chunks=4, n_chunk=4, m_tile_vocab=16, m_tile_scale=32, prior_wd=1e-4, seed=0)
        summary = run_scale_norm_healing(student_gguf, cache_dir, out_gguf, cfg, device="cpu", strict=True)
        assert summary["train_kl_last"] < summary["train_kl_first"] * 0.4, f"Train KL did not drop: {summary}"
        assert summary["val_kl_best"] < summary["val_kl_before"] * 0.85, f"Val KL did not drop: {summary}"
        assert out_gguf.is_file()
        assert sha256_aif25v3_trellis_bytes(out_gguf, "blk.1.ffn_up_exps_cold.weight", lib=lib) == cold_up_sha
        assert sha256_aif25v3_trellis_bytes(out_gguf, "blk.1.ffn_down_exps_cold.weight", lib=lib) == cold_dn_sha
        with AmpGGUFFile(out_gguf, lib=lib) as gf_out:
            hot_sha_after = hashlib.sha256(gf_out.load_tensor_bytes("blk.1.ffn_up_exps_hot.weight").numpy().tobytes()).hexdigest()
            assert hot_sha_after == hot_sha_before
        # Verify reloaded patched GGUF (after FP16 scale quantization!) reproduces val_kl_best closely.
        reloaded = run_scale_norm_healing(
            out_gguf, cache_dir, None,
            ScaleHealConfig(n_chunk=4, m_tile_vocab=16, m_tile_scale=32, dry_run=True),
            device="cpu", strict=True,
        )
        assert abs(reloaded["val_kl_before"] - summary["val_kl_best"]) < 2e-3, (
            f"Reloaded patched GGUF val KL {reloaded['val_kl_before']} != {summary['val_kl_best']}"
        )
        # Empty validation split must snapshot final trained scales rather than writing untouched s=1 scales.
        cache_noval = td_p / "teacher_cache_noval"
        cache_noval.mkdir()
        np.save(cache_noval / "input_ids.npy", ids.numpy().astype(np.int32))
        np.save(cache_noval / "teacher_hidden.npy", ht)
        (cache_noval / "splits.json").write_text(json.dumps(["train"] * 10))
        out_noval = td_p / "mini_nemo_noval.gguf"
        s_nv = run_scale_norm_healing(
            student_gguf, cache_noval, out_noval,
            ScaleHealConfig(steps=10, lr=5e-2, batch_chunks=4, n_chunk=4, m_tile_vocab=16, m_tile_scale=32, seed=0),
            device="cpu", strict=True,
        )
        assert s_nv["val_split_empty"] is True and s_nv["train_kl_last"] < s_nv["train_kl_first"]
        with AmpGGUFFile(student_gguf, lib=lib) as gf_b, AmpGGUFFile(out_noval, lib=lib) as gf_a:
            nb = gf_b.dequantize_tensor_cpu("output_norm.weight")
            na = gf_a.dequantize_tensor_cpu("output_norm.weight")
            assert float((na - nb).abs().max()) > 1e-4, "empty val split must update output_norm instead of writing initial state"

        print(
            f"[PASS] test_nemochonk_graph_and_scale_norm_healing_loop "
            f"(train {summary['train_kl_first']:.5f}->{summary['train_kl_last']:.5f}, "
            f"val {summary['val_kl_before']:.5f}->{summary['val_kl_best']:.5f}, "
            f"reloaded={reloaded['val_kl_before']:.5f}, noval_updated=yes, trellis+MXFP4 SHA unchanged)"
        )


if __name__ == "__main__":
    test_aif25v3_scale_gradcheck_and_zero_scale()
    test_atomic_gguf_scale_and_norm_patch_roundtrip()
    test_nemochonk_graph_and_scale_norm_healing_loop()
    print("ALL MXFP4 SCALE-HEAL & NEMOCHONK CPU TESTS PASSED!")
