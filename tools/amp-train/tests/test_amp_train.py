"""Comprehensive PyTorch CPU unit tests for tools/amp-train (gradcheck, offload, LoRA export, drafter QAT)."""

from __future__ import annotations

import os
import struct
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

# Allow running directly without installing the package.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from amp_train import (  # noqa: E402
    AmpDType,
    AmpDrafterQATHook,
    AmpGGUFEmbedding,
    AmpGGUFFile,
    AmpGGUFLinear,
    AmpGGUFLoRAFunction,
    AmpGGUFModelBinder,
    AmpGGUFMoELinear,
    AmpTrainError,
    AmpTransformerStack,
    AmpWeightHandle,
    HybridOffloadManager,
    amp_chunked_head_loss,
    export_lora_gguf,
    load_amp_train_lib,
    plan_hybrid_offload,
)
from amp_train.ffi import check_status  # noqa: E402

# Authoritative ggml_type enum IDs from ggml/include/ggml.h
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q4_K = 12
GGML_TYPE_Q6_K = 14
GGML_TYPE_BF16 = 30
GGML_TYPE_MXFP4 = 39
GGML_TYPE_AIT5_U = 114
GGML_TYPE_AIT4_U = 117
GGML_TYPE_AIT4_U2_512 = 130
GGML_TYPE_AI65NL = 131
GGML_TYPE_AI8H = 151
GGML_TYPE_AIF25_V3 = 155
GGML_TYPE_AIF25_V3_128 = 156
GGML_TYPE_AIF35_V3 = 157
GGML_TYPE_AIF35_V3_128 = 158

AIT_MUL_4 = 0xAA73876B


def _write_gguf_v3(
    path: Path,
    kvs: Sequence[Tuple[str, str, object]],
    tensors: Sequence[Tuple[str, int, Sequence[int], bytes]],
    alignment: int = 32,
) -> None:
    """Minimal GGUF v3 writer supporting STRING/UINT32/INT64/FLOAT32 KVs and arbitrary raw tensor payloads."""
    GGUF_MAGIC = 0x46554747
    TYPE_UINT32 = 4
    TYPE_FLOAT32 = 6
    TYPE_STRING = 8
    TYPE_INT64 = 11

    def pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    out = bytearray()
    out += struct.pack("<IIQQ", GGUF_MAGIC, 3, len(tensors), len(kvs))
    for k, kind, val in kvs:
        out += pack_str(k)
        if kind == "str":
            out += struct.pack("<I", TYPE_STRING) + pack_str(str(val))
        elif kind == "u32":
            out += struct.pack("<II", TYPE_UINT32, int(val))
        elif kind == "i64":
            out += struct.pack("<Iq", TYPE_INT64, int(val))
        elif kind == "f32":
            out += struct.pack("<If", TYPE_FLOAT32, float(val))
        else:
            raise ValueError(kind)

    cur_off = 0
    aligned_payloads: List[Tuple[int, bytes]] = []
    for name, gtype, ne, raw in tensors:
        out += pack_str(name)
        out += struct.pack("<I", len(ne))
        for d in ne:
            out += struct.pack("<Q", int(d))
        out += struct.pack("<IQ", int(gtype), cur_off)
        aligned_payloads.append((cur_off, raw))
        cur_off += len(raw)
        rem = cur_off % alignment
        if rem:
            cur_off += alignment - rem

    rem = len(out) % alignment
    if rem:
        out += b"\x00" * (alignment - rem)
    data_start = len(out)
    for off, raw in aligned_payloads:
        need = data_start + off - len(out)
        if need > 0:
            out += b"\x00" * need
        out += raw
    path.write_bytes(bytes(out))


def _make_valid_quant_bytes(lib, gtype: int, K: int, M: int, E: int = 1, seed: int = 42) -> bytes:
    """Create valid finite quantized bytes for any AI+ or standard GGUF type."""
    g = torch.Generator().manual_seed(seed)
    slice_b = int(lib.amp_type_slice_nbytes(gtype, K, M))
    assert slice_b > 0, f"slice_nbytes=0 for type={gtype} K={K} M={M}"
    if gtype == GGML_TYPE_F32:
        t = (torch.randn((E, M, K), generator=g, dtype=torch.float32) * 0.1).contiguous()
        return t.numpy().tobytes()
    if gtype == GGML_TYPE_BF16:
        t = (torch.randn((E, M, K), generator=g, dtype=torch.float32) * 0.1).to(torch.bfloat16).contiguous()
        return t.view(torch.uint8).numpy().tobytes()
    if gtype == GGML_TYPE_Q8_0:
        # 2-byte FP16 d + 32 int8 qs per block
        nb = (E * M * K) // 32
        buf = bytearray(nb * 34)
        scales = (torch.randn(nb, generator=g) * 0.02).to(torch.float16).view(torch.uint16).numpy()
        qs = torch.randint(-64, 64, (nb, 32), generator=g, dtype=torch.int8).view(torch.uint8).numpy()
        for i in range(nb):
            struct.pack_into("<H", buf, i * 34, int(scales[i]))
            buf[i * 34 + 2 : i * 34 + 34] = qs[i].tobytes()
        return bytes(buf)
    if gtype == GGML_TYPE_Q4_K:
        # 144 bytes per 256-weight super-block: half2 dm (4B) + scales[12] + qs[128]
        nb = (E * M * K) // 256
        buf = bytearray(torch.randint(0, 255, (nb * 144,), generator=g, dtype=torch.uint8).numpy().tobytes())
        d_bits = torch.tensor(0.01, dtype=torch.float16).view(torch.uint16).item()
        m_bits = torch.tensor(0.005, dtype=torch.float16).view(torch.uint16).item()
        for i in range(nb):
            struct.pack_into("<HH", buf, i * 144, d_bits, m_bits)
        return bytes(buf)
    if gtype == GGML_TYPE_Q6_K:
        # 210 bytes per 256-weight super-block: ql[128] + qh[64] + scales[16] + half d (2B at offset 208)
        nb = (E * M * K) // 256
        buf = bytearray(torch.randint(0, 127, (nb * 210,), generator=g, dtype=torch.uint8).numpy().tobytes())
        d_bits = torch.tensor(0.005, dtype=torch.float16).view(torch.uint16).item()
        for i in range(nb):
            struct.pack_into("<H", buf, i * 210 + 208, d_bits)
        return bytes(buf)
    if gtype == GGML_TYPE_MXFP4:
        # 17 bytes per 32-weight block: uint8 E8M0 exponent + qs[16] packed E2M1 nibbles
        nb = (E * M * K) // 32
        buf = bytearray(torch.randint(0, 255, (nb * 17,), generator=g, dtype=torch.uint8).numpy().tobytes())
        exps = torch.randint(118, 126, (nb,), generator=g, dtype=torch.uint8).numpy()
        for i in range(nb):
            buf[i * 17] = int(exps[i])
        return bytes(buf)

    # AI+ slab16 types: random bitstream + finite small FP16 scales in headers!
    raw = bytearray(torch.randint(0, 255, (slice_b * E,), generator=g, dtype=torch.uint8).numpy().tobytes())
    n_slabs = M // 16
    sb = slice_b // n_slabs
    d_bits = torch.tensor(0.01, dtype=torch.float16).view(torch.uint16).item()

    for e in range(E):
        sbase = e * slice_b
        for sl in range(n_slabs):
            slab_off = sbase + sl * sb
            if gtype == GGML_TYPE_AI65NL:
                for u in range(K // 128):
                    d_off = slab_off + u * 1696 + (1664 if (u & 1) == 0 else 0)
                    for r in range(16):
                        struct.pack_into("<H", raw, d_off + 2 * r, d_bits)
            elif gtype == GGML_TYPE_AI8H:
                for u in range(K // 128):
                    u_off = slab_off + u * 2112
                    for r in range(16):
                        struct.pack_into("<HH", raw, u_off + 4 * r, d_bits, 0x7777)
                    for q in range(64, 2112):
                        if raw[u_off + q] == 0x80:
                            raw[u_off + q] = 0x81
            elif gtype in (GGML_TYPE_AIF25_V3, GGML_TYPE_AIF25_V3_128):
                span = 256 if gtype == GGML_TYPE_AIF25_V3 else 128
                blkb = 1312 if span == 256 else 672
                for sp in range(K // span):
                    for r in range(16):
                        struct.pack_into("<H", raw, slab_off + sp * blkb + 2 * r, d_bits)
            elif gtype in (GGML_TYPE_AIF35_V3, GGML_TYPE_AIF35_V3_128):
                span = 256 if gtype == GGML_TYPE_AIF35_V3 else 128
                blkb = 1824 if span == 256 else 928
                for sp in range(K // span):
                    for r in range(16):
                        struct.pack_into("<H", raw, slab_off + sp * blkb + 2 * r, d_bits)
            elif gtype == GGML_TYPE_AIT4_U2_512:
                blkb = 32 + 4 * 1024
                for b in range(K // 512):
                    for r in range(16):
                        struct.pack_into("<H", raw, slab_off + b * blkb + 2 * r, d_bits)
            elif gtype in (GGML_TYPE_AIT4_U, GGML_TYPE_AIT5_U):
                ub = 1056 if gtype == GGML_TYPE_AIT4_U else 1312
                for u in range(K // 128):
                    for r in range(16):
                        struct.pack_into("<H", raw, slab_off + u * ub + 2 * r, d_bits)
            else:
                raise ValueError(f"Unhandled synthetic generator for type {gtype}")
    return bytes(raw)


def _dequant_handle_f64(lib, handle: AmpWeightHandle, slice_idx: int = 0) -> torch.Tensor:
    out = torch.empty((handle.M, handle.K), dtype=torch.float64)
    assert handle.storage is not None
    check_status(
        lib,
        lib.amp_dequant_rows_cpu(
            handle.ggml_type,
            handle.storage.data_ptr(),
            handle.nbytes,
            handle.K,
            handle.M,
            slice_idx,
            0,
            handle.M,
            1,
            int(AmpDType.F64),
            out.data_ptr(),
        ),
    )
    return out


def test_gradcheck_all_formats() -> None:
    lib = load_amp_train_lib(prefer_cuda=False)
    cases = [
        (GGML_TYPE_AI65NL, 128, 16, 4),
        (GGML_TYPE_AI8H, 128, 16, 4),
        (GGML_TYPE_AIT4_U, 128, 16, 4),
        (GGML_TYPE_AIT5_U, 256, 16, 4),
        (GGML_TYPE_AIT4_U2_512, 512, 16, 4),
        (GGML_TYPE_AIF25_V3, 256, 16, 4),
        (GGML_TYPE_AIF25_V3_128, 256, 16, 4),  # H128 at K=256 edge case!
        (GGML_TYPE_AIF35_V3, 256, 16, 4),
        (GGML_TYPE_AIF35_V3_128, 256, 16, 4),  # H128 at K=256 edge case!
        (GGML_TYPE_Q4_K, 256, 16, 4),
        (GGML_TYPE_Q6_K, 256, 16, 4),
        (GGML_TYPE_Q8_0, 128, 16, 4),
        (GGML_TYPE_BF16, 128, 16, 4),
        (GGML_TYPE_MXFP4, 256, 16, 4),
    ]

    for idx, (gtype, K, M, R) in enumerate(cases):
        raw = _make_valid_quant_bytes(lib, gtype, K, M, E=1, seed=100 + idx)
        storage = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
        h = AmpWeightHandle(
            name=f"test.{gtype}.weight",
            ggml_type=gtype,
            K=K,
            M=M,
            n_slices=1,
            nbytes=len(raw),
            is_ai_plus=bool(lib.amp_type_is_ai_plus(gtype)),
            rot_block=int(lib.amp_type_rot_block(gtype, K)),
            slab_rows=int(lib.amp_type_slab_rows(gtype)),
            default_tile_dtype=AmpDType(int(lib.amp_type_default_tile_dtype(gtype))),
            storage=storage,
        )
        lin = AmpGGUFLinear(h, lora_rank=R, lora_alpha=8.0, lora_dtype=torch.float64, lib=lib)
        with torch.no_grad():
            lin.lora_b.normal_(0.0, 0.1)

        # 1. Exact torch.autograd.gradcheck in FP64.
        x = torch.randn((3, K), dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(
            lambda inp, a, b: AmpGGUFLoRAFunction.apply(inp, a, b, None, h, 0, lin.lora_scale, AmpDType.F64, lib),
            (x, lin.lora_a, lin.lora_b),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        ), f"gradcheck failed for type {gtype}"

        # 2. Exact parity vs dense PyTorch reference (both forward & gradients in FP32 and BF16).
        w_ref = _dequant_handle_f64(lib, h).float()
        x32 = torch.randn((5, K), dtype=torch.float32, requires_grad=True)
        x32_ref = x32.detach().clone().requires_grad_(True)
        a32 = lin.lora_a.detach().float().clone().requires_grad_(True)
        b32 = lin.lora_b.detach().float().clone().requires_grad_(True)
        a32_ref = a32.detach().clone().requires_grad_(True)
        b32_ref = b32.detach().clone().requires_grad_(True)

        y_got = AmpGGUFLoRAFunction.apply(x32, a32, b32, None, h, 0, lin.lora_scale, AmpDType.F32, lib)
        y_ref = F.linear(x32_ref, w_ref) + lin.lora_scale * F.linear(F.linear(x32_ref, a32_ref), b32_ref)
        dy = torch.randn_like(y_got)
        y_got.backward(dy)
        y_ref.backward(dy)

        scale_y = max(1.0, float(y_ref.detach().abs().max()))
        scale_dx = max(1.0, float(x32_ref.grad.detach().abs().max()))
        assert float((y_got.detach() - y_ref.detach()).abs().max()) / scale_y < 1e-5
        assert float((x32.grad.detach() - x32_ref.grad.detach()).abs().max()) / scale_dx < 1e-5
        assert float((a32.grad.detach() - a32_ref.grad.detach()).abs().max()) / max(1.0, float(a32_ref.grad.detach().abs().max())) < 1e-5
        assert float((b32.grad.detach() - b32_ref.grad.detach()).abs().max()) / max(1.0, float(b32_ref.grad.detach().abs().max())) < 1e-5

        # 3. Frozen input (needs_input_grad[0] == False) skips base backward cleanly.
        x_frozen = torch.randn((4, K), dtype=torch.float32, requires_grad=False)
        a_only = lin.lora_a.detach().float().clone().requires_grad_(True)
        b_only = lin.lora_b.detach().float().clone().requires_grad_(True)
        y_f = AmpGGUFLoRAFunction.apply(x_frozen, a_only, b_only, None, h, 0, lin.lora_scale, AmpDType.F32, lib)
        y_f.sum().backward()
        assert x_frozen.grad is None and a_only.grad is not None and b_only.grad is not None

        # 4. Autocast safety: under torch.amp.autocast('cpu', dtype=bfloat16), LoRA stays accurate.
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            y_ac = AmpGGUFLoRAFunction.apply(x32.detach(), a32.detach(), b32.detach(), None, h, 0, lin.lora_scale, AmpDType.F32, lib)
        assert float((y_ac.detach() - y_ref.detach()).abs().max()) / scale_y < 1e-5

    print("[PASS] test_gradcheck_all_formats (14 AI+ & std types, FP64 gradcheck + FP32 parity + autocast + frozen input)")


def test_moe_linear_and_embedding() -> None:
    lib = load_amp_train_lib(prefer_cuda=False)
    K, M, E, R = 128, 16, 4, 4
    raw = _make_valid_quant_bytes(lib, GGML_TYPE_AI65NL, K, M, E=E, seed=555)
    storage = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
    h = AmpWeightHandle(
        name="blk.0.ffn_gate_exps.weight",
        ggml_type=GGML_TYPE_AI65NL,
        K=K,
        M=M,
        n_slices=E,
        nbytes=len(raw),
        is_ai_plus=True,
        rot_block=128,
        slab_rows=16,
        default_tile_dtype=AmpDType.F16,
        storage=storage,
    )
    # 3D handle passed to 2D AmpGGUFLinear must raise ValueError.
    try:
        AmpGGUFLinear(h, lora_rank=4, lora_alpha=8.0, lib=lib)
        raise AssertionError("AmpGGUFLinear should reject 3D MoE weight handle")
    except ValueError:
        pass

    moe = AmpGGUFMoELinear(h, lora_rank=R, lora_alpha=8.0, lora_dtype=torch.float64, lib=lib)
    with torch.no_grad():
        moe.lora_b.normal_(0.0, 0.1)

    x = torch.randn((5, K), dtype=torch.float64, requires_grad=True)
    topk_ids = torch.tensor([[0, 2], [2, 3], [0, 3], [1, 2], [0, 1]], dtype=torch.long)
    topk_w = F.softmax(torch.randn((5, 2), dtype=torch.float64), dim=-1).requires_grad_(True)

    # Gradcheck on MoE forward/backward (including routing weights + 3D LoRA!).
    assert torch.autograd.gradcheck(
        lambda inp, w, la, lb: _moe_apply_helper(moe, inp, topk_ids, w, la, lb),
        (x, topk_w, moe.lora_a, moe.lora_b),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )

    # Embedding test on AI65NL (rotated slabs!) + flipped LoRA.
    V, D = 32, 128
    raw_emb = _make_valid_quant_bytes(lib, GGML_TYPE_AI65NL, D, V, E=1, seed=777)
    h_emb = AmpWeightHandle(
        name="token_embd.weight",
        ggml_type=GGML_TYPE_AI65NL,
        K=D,
        M=V,
        n_slices=1,
        nbytes=len(raw_emb),
        is_ai_plus=True,
        rot_block=128,
        slab_rows=16,
        default_tile_dtype=AmpDType.F16,
        storage=torch.frombuffer(bytearray(raw_emb), dtype=torch.uint8),
    )
    emb = AmpGGUFEmbedding(h_emb, lora_rank=4, lora_alpha=8.0, lora_dtype=torch.float32, out_dtype=torch.float32, lib=lib)
    with torch.no_grad():
        emb.lora_a.normal_(0.0, 0.1)
    ids = torch.tensor([[0, 17, 3, 17, 31]], dtype=torch.long)
    y_emb = emb(ids)
    w_full = _dequant_handle_f64(lib, h_emb).float()
    y_ref = F.embedding(ids, w_full) + emb.lora_scale * (F.embedding(ids, emb.lora_a) @ emb.lora_b.t())
    assert float((y_emb.detach() - y_ref.detach()).abs().max()) < 1e-5
    y_emb.sum().backward()
    assert emb.lora_a.grad is not None and emb.lora_b.grad is not None
    print("[PASS] test_moe_linear_and_embedding (3D MoE FP64 gradcheck + AI65NL embedding lookup & flipped LoRA)")


def _moe_apply_helper(moe: AmpGGUFMoELinear, x, topk_ids, topk_w, la, lb):
    old_a, old_b = moe.lora_a, moe.lora_b
    try:
        moe._parameters["lora_a"] = la
        moe._parameters["lora_b"] = lb
        return moe(x, topk_ids, topk_w)
    finally:
        moe._parameters["lora_a"] = old_a
        moe._parameters["lora_b"] = old_b


def test_poison_slot_hybrid_offload_modes() -> None:
    """
    Streaming slot stress suite: poison-on-evict across:
      1) checkpointing OFF (plus exact 1-copy-per-unit prefetch hit assertion)
      2) checkpointing ON (reentrant)
      3) checkpointing ON (non-reentrant)
      4) frozen input (requires_grad=False)
      5) single streamed unit
      6) custom priority order causing same-parity consecutive streamed units (0, 2, 4)
      7) mid-step exception (verifies try/finally releases refcounts cleanly)
      8) fixed resident handle reuses manager budgeted workspace
    """
    lib = load_amp_train_lib(prefer_cuda=False)
    K, M = 128, 128
    n_layers = 6
    with tempfile.TemporaryDirectory() as td:
        gpath = Path(td) / "offload_test.gguf"
        kvs = [
            ("general.architecture", "str", "qwen35"),
            ("ait.format_version", "u32", 2),
            ("ait.multiplier.117", "u32", AIT_MUL_4),
        ]
        tensors = []
        for i in range(n_layers):
            raw = _make_valid_quant_bytes(lib, GGML_TYPE_AIT4_U, K, M, E=1, seed=900 + i)
            tensors.append((f"blk.{i}.proj.weight", GGML_TYPE_AIT4_U, [K, M], raw))
        _write_gguf_v3(gpath, kvs, tensors)

        with AmpGGUFFile(gpath, lib=lib) as gf:
            units = [[f"blk.{i}.proj.weight"] for i in range(n_layers)]
            unit_sz = gf.tensors["blk.0.proj.weight"].nbytes
            unit_sz_aligned = (unit_sz + 255) & ~255

            # Reference: all resident (no offload).
            ref_layers = nn.ModuleList(
                [AmpGGUFLinear(gf.make_weight_handle(f"blk.{i}.proj.weight"), lora_rank=4, lora_alpha=8.0, lib=lib) for i in range(n_layers)]
            )
            for lyr in ref_layers:
                with torch.no_grad():
                    lyr.lora_b.normal_(0.0, 0.05)

            x0 = torch.randn((4, K), dtype=torch.float32)
            x_ref = x0.clone().requires_grad_(True)
            h_ref = x_ref
            for lyr in ref_layers:
                h_ref = lyr(h_ref)
            h_ref.pow(2).mean().backward()

            # Force 3 streamed units with same-parity indices (0, 2, 4) offloaded via custom priority!
            # Priorities: odd layers 1,3,5 have priority 0 (resident); even layers 0,2,4 have priority 10 (streamed)!
            prio = [10, 0, 10, 0, 10, 0]
            # Budget allows 3 resident + 2 double-buffer slots (5 * unit_sz_aligned) + workspace_mb=1.
            ws_mb = 1
            budget_bytes = ws_mb * 1024 * 1024 + 5 * unit_sz_aligned + 1024
            mgr = HybridOffloadManager(
                gf,
                unit_tensor_names=units,
                vram_budget_gb=budget_bytes / (1024 ** 3),
                unit_priority=prio,
                device="cpu",
                workspace_mb=ws_mb,
                poison_on_evict=True,
                lib=lib,
            )
            assert mgr.plan.n_resident_units == 3 and mgr.plan.n_offloaded_units == 3
            assert mgr.plan.is_resident == (False, True, False, True, False, True)

            def _make_offloaded_layers():
                layers = nn.ModuleList(
                    [AmpGGUFLinear(mgr.handles[f"blk.{i}.proj.weight"], lora_rank=4, lora_alpha=8.0, lib=lib) for i in range(n_layers)]
                )
                for dst_l, src_l in zip(layers, ref_layers):
                    with torch.no_grad():
                        dst_l.lora_a.copy_(src_l.lora_a)
                        dst_l.lora_b.copy_(src_l.lora_b)
                return layers

            for mode in ("no_ckpt", "reentrant", "non_reentrant"):
                layers = _make_offloaded_layers()
                hooks = mgr.attach_prefetch_hooks(layers, list(range(n_layers)))
                mgr.reset_direction()
                mgr.trace.clear()
                c0, _ = mgr.stats()
                x_run = x0.clone().requires_grad_(True)
                h = x_run
                for lyr in layers:
                    if mode == "no_ckpt":
                        h = lyr(h)
                    elif mode == "reentrant":
                        h = checkpoint(lyr, h, use_reentrant=True)
                    else:
                        h = checkpoint(lyr, h, use_reentrant=False)
                c_after_fwd, _ = mgr.stats()
                if mode == "no_ckpt":
                    # Exactly 3 offloaded units (0, 2, 4): forward pass must issue <= 3 copies (zero prefetch thrash!).
                    assert (c_after_fwd - c0) == 3, f"expected 3 forward copies, got {c_after_fwd - c0}"
                h.pow(2).mean().backward()

                assert float((h.detach() - h_ref.detach()).abs().max()) < 1e-5, f"{mode}: forward mismatch"
                assert float((x_run.grad.detach() - x_ref.grad.detach()).abs().max()) < 1e-5, f"{mode}: dX mismatch"
                for l_got, l_ref in zip(layers, ref_layers):
                    assert float((l_got.lora_a.grad.detach() - l_ref.lora_a.grad.detach()).abs().max()) < 1e-5, f"{mode}: dA mismatch"
                    assert float((l_got.lora_b.grad.detach() - l_ref.lora_b.grad.detach()).abs().max()) < 1e-5, f"{mode}: dB mismatch"
                for hk in hooks:
                    hk.remove()

            # Frozen input (x.requires_grad=False) still trains LoRA and releases all slots!
            layers_f = _make_offloaded_layers()
            hooks_f = mgr.attach_prefetch_hooks(layers_f, list(range(n_layers)))
            h_f = x0.clone().requires_grad_(False)
            for lyr in layers_f:
                h_f = lyr(h_f)
            h_f.pow(2).mean().backward()
            assert all(lyr.lora_b.grad is not None for lyr in layers_f)
            for hk in hooks_f:
                hk.remove()

            # Mid-step exception leaves zero leaked slot refcounts so next step succeeds cleanly!
            try:
                with mgr.use_unit(0):
                    raise RuntimeError("simulated mid-step OOM")
            except RuntimeError:
                pass
            # After exception, both slots must be cleanly evictable across units 0, 2, 4.
            with mgr.use_unit(0), mgr.use_unit(2):
                pass
            with mgr.use_unit(4):
                pass
            mgr.close()

            # Single streamed unit + fixed resident handle reuses manager workspace.
            mgr_one = HybridOffloadManager(
                gf,
                unit_tensor_names=units[1:4],
                fixed_resident_tensor_names=["blk.0.proj.weight"],
                vram_budget_gb=(ws_mb * 1024 * 1024 + 4 * unit_sz_aligned - 10) / (1024 ** 3),
                device="cpu",
                workspace_mb=ws_mb,
                poison_on_evict=True,
                lib=lib,
            )
            assert mgr_one.handles["blk.0.proj.weight"].manager is mgr_one
            assert mgr_one.plan.n_offloaded_units >= 1
            with mgr_one.use_unit(2):
                pass
            mgr_one.close()

    print("[PASS] test_poison_slot_hybrid_offload_modes (no_ckpt+1copy/unit, reentrant, non_reentrant, frozen, same-parity, exc)")


def test_chunked_head_loss_exactness() -> None:
    """Verify two-pass chunked vocab CE + Forward KL + Reverse KL matches unchunked PyTorch to <1e-10."""
    lib = load_amp_train_lib(prefer_cuda=False)
    N, D, V = 11, 128, 64
    raw_t = _make_valid_quant_bytes(lib, GGML_TYPE_AI65NL, D, V, E=1, seed=1201)
    h_teacher_w = AmpWeightHandle(
        name="output.weight",
        ggml_type=GGML_TYPE_AI65NL,
        K=D,
        M=V,
        n_slices=1,
        nbytes=len(raw_t),
        is_ai_plus=True,
        rot_block=128,
        slab_rows=16,
        default_tile_dtype=AmpDType.F16,
        storage=torch.frombuffer(bytearray(raw_t), dtype=torch.uint8),
    )
    wt_dense = _dequant_handle_f64(lib, h_teacher_w)

    torch.manual_seed(1234)
    hs = torch.randn((N, D), dtype=torch.float64, requires_grad=True)
    ws = (torch.randn((V, D), dtype=torch.float64) * 0.1).requires_grad_(True)
    ht = torch.randn((N, D), dtype=torch.float64)
    targets = torch.randint(0, V, (N,), dtype=torch.long)
    targets[3] = -100  # ignore_index

    temp = 1.5
    ce_w, fkl_w, rkl_w = 0.4, 0.35, 0.25

    # Chunked two-pass loss (tiny chunks N_chunk=4, M_tile=16 to force multi-chunk online LSE!).
    loss_chunked = amp_chunked_head_loss(
        hs,
        w_student_dense=ws,
        targets=targets,
        h_teacher=ht,
        teacher_handle=h_teacher_w,
        ce_weight=ce_w,
        fwd_kl_weight=fkl_w,
        rev_kl_weight=rkl_w,
        temperature=temp,
        n_chunk=4,
        m_tile=16,
        ignore_index=-100,
        lib=lib,
    )
    loss_chunked.backward()

    # Unchunked exact reference in PyTorch FP64.
    hs_ref = hs.detach().clone().requires_grad_(True)
    ws_ref = ws.detach().clone().requires_grad_(True)
    zs = (hs_ref @ ws_ref.t()) / temp
    zt = (ht @ wt_dense.t()) / temp
    log_ps = F.log_softmax(zs, dim=-1)
    log_pt = F.log_softmax(zt, dim=-1)
    ps = log_ps.exp()
    pt = log_pt.exp()
    valid = (targets != -100)
    n_valid = valid.sum().to(torch.float64)

    ce_ref = -(log_ps[valid, targets[valid]].sum() / n_valid)
    fkl_ref = ((pt * (log_pt - log_ps)).sum(dim=-1)[valid].sum() / n_valid) * (temp * temp)
    rkl_ref = ((ps * (log_ps - log_pt)).sum(dim=-1)[valid].sum() / n_valid) * (temp * temp)
    loss_ref = ce_w * ce_ref + fkl_w * fkl_ref + rkl_w * rkl_ref
    loss_ref.backward()

    assert abs(float(loss_chunked.detach() - loss_ref.detach())) < 1e-10, f"loss mismatch: {loss_chunked} vs {loss_ref}"
    assert float((hs.grad.detach() - hs_ref.grad.detach()).abs().max()) < 1e-10, "dH_s mismatch"
    assert float((ws.grad.detach() - ws_ref.grad.detach()).abs().max()) < 1e-10, "dW_s mismatch"

    # Also test shared frozen AI+ student_handle == teacher_handle (LoRA / shared-head drafter mode) + gradcheck!
    hs2 = torch.randn((4, D), dtype=torch.float64, requires_grad=True)
    ht2 = torch.randn((4, D), dtype=torch.float64)
    tgt2 = torch.tensor([1, 18, 35, 63], dtype=torch.long)
    assert torch.autograd.gradcheck(
        lambda h_in: amp_chunked_head_loss(
            h_in,
            student_handle=h_teacher_w,
            targets=tgt2,
            h_teacher=ht2,
            teacher_handle=h_teacher_w,
            ce_weight=0.5,
            fwd_kl_weight=0.3,
            rev_kl_weight=0.2,
            temperature=1.2,
            n_chunk=2,
            m_tile=16,
            lib=lib,
        ),
        (hs2,),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )
    # 2. All-ignored batch (every target == ignore_index) must return zero loss and zero grads without crashing.
    hs_ign = torch.randn((4, D), dtype=torch.float32, requires_grad=True)
    ws_ign = torch.randn((V, D), dtype=torch.float32, requires_grad=True)
    tgt_ign = torch.full((4,), -100, dtype=torch.long)
    loss_ign = amp_chunked_head_loss(hs_ign, w_student_dense=ws_ign, targets=tgt_ign, ce_weight=1.0, m_tile=16, lib=lib)
    loss_ign.backward()
    assert float(loss_ign.detach()) == 0.0
    assert hs_ign.grad is not None and float(hs_ign.grad.abs().max()) == 0.0
    assert ws_ign.grad is not None and float(ws_ign.grad.abs().max()) == 0.0

    # 3. Out-of-range targets must raise ValueError.
    for bad_val in (-1, V, V + 5):
        tgt_bad = torch.tensor([0, bad_val, 1, 2], dtype=torch.long)
        try:
            amp_chunked_head_loss(hs_ign.detach(), w_student_dense=ws_ign.detach(), targets=tgt_bad, ce_weight=1.0, m_tile=16, lib=lib)
            raise AssertionError(f"out-of-range target {bad_val} should have raised ValueError")
        except ValueError:
            pass

    # 4. FP16 hidden states return FP32 loss and apply grad_output loss scaling BEFORE casting to FP16.
    hs16 = (torch.randn((4, D), dtype=torch.float16) * 0.1).requires_grad_(True)
    tgt16 = torch.tensor([1, 18, 35, 63], dtype=torch.long)
    loss16 = amp_chunked_head_loss(hs16, student_handle=h_teacher_w, targets=tgt16, ce_weight=1.0, m_tile=16, lib=lib)
    assert loss16.dtype == torch.float32
    (loss16 * 65536.0).backward()
    assert hs16.grad is not None and hs16.grad.dtype == torch.float16 and torch.isfinite(hs16.grad).all()

    print("[PASS] test_chunked_head_loss_exactness (CE + FwdKL + RevKL + all-ignored + OOR + FP16 loss-scale + gradcheck)")


def test_end_to_end_transformer_export_and_drafter_qat() -> None:
    """End-to-end AmpTransformerStack + strict binder + LoRA GGUF export + AmpDrafterQATHook."""
    lib = load_amp_train_lib(prefer_cuda=False)
    D, FFN, V, n_layers = 128, 128, 48, 2

    with tempfile.TemporaryDirectory() as td:
        base_gguf = Path(td) / "mini_aiplus.gguf"
        lora_gguf = Path(td) / "mini_lora.gguf"

        kvs = [
            ("general.architecture", "str", "qwen35"),
            ("qwen35.block_count", "i64", n_layers),
            ("ait.format_version", "u32", 2),
            ("ait.multiplier.117", "u32", AIT_MUL_4),
        ]
        tensors = [
            ("token_embd.weight", GGML_TYPE_Q8_0, [D, V], _make_valid_quant_bytes(lib, GGML_TYPE_Q8_0, D, V, seed=1)),
            ("output_norm.weight", GGML_TYPE_F32, [D], torch.ones(D, dtype=torch.float32).numpy().tobytes()),
            ("output.weight", GGML_TYPE_AI65NL, [D, V], _make_valid_quant_bytes(lib, GGML_TYPE_AI65NL, D, V, seed=2)),
        ]
        for b in range(n_layers):
            tensors.extend([
                (f"blk.{b}.attn_norm.weight", GGML_TYPE_F32, [D], torch.ones(D, dtype=torch.float32).numpy().tobytes()),
                (f"blk.{b}.attn_q.weight", GGML_TYPE_AIT4_U, [D, D], _make_valid_quant_bytes(lib, GGML_TYPE_AIT4_U, D, D, seed=10 + b)),
                (f"blk.{b}.attn_k.weight", GGML_TYPE_AIT4_U, [D, D], _make_valid_quant_bytes(lib, GGML_TYPE_AIT4_U, D, D, seed=20 + b)),
                (f"blk.{b}.attn_v.weight", GGML_TYPE_AIT4_U, [D, D], _make_valid_quant_bytes(lib, GGML_TYPE_AIT4_U, D, D, seed=30 + b)),
                (f"blk.{b}.attn_output.weight", GGML_TYPE_AIT4_U, [D, D], _make_valid_quant_bytes(lib, GGML_TYPE_AIT4_U, D, D, seed=40 + b)),
                (f"blk.{b}.ffn_norm.weight", GGML_TYPE_F32, [D], torch.ones(D, dtype=torch.float32).numpy().tobytes()),
                (f"blk.{b}.ffn_gate.weight", GGML_TYPE_AI8H, [D, FFN], _make_valid_quant_bytes(lib, GGML_TYPE_AI8H, D, FFN, seed=50 + b)),
                (f"blk.{b}.ffn_up.weight", GGML_TYPE_AI8H, [D, FFN], _make_valid_quant_bytes(lib, GGML_TYPE_AI8H, D, FFN, seed=60 + b)),
                (f"blk.{b}.ffn_down.weight", GGML_TYPE_AI65NL, [FFN, D], _make_valid_quant_bytes(lib, GGML_TYPE_AI65NL, FFN, D, seed=70 + b)),
            ])
        _write_gguf_v3(base_gguf, kvs, tensors)

        with AmpGGUFFile(base_gguf, lib=lib) as gf:
            # AmpTransformerStack must refuse construction without reference_only=True.
            try:
                AmpTransformerStack(gf, lora_rank=4, lora_alpha=8.0, strict=True)
                raise AssertionError("AmpTransformerStack should require reference_only=True")
            except ValueError:
                pass

            # 1. Strict binder + LoRA training step (with chunked CE loss).
            model = AmpTransformerStack(gf, reference_only=True, lora_rank=4, lora_alpha=8.0, strict=True)
            # Change one layer's alpha to 16.0 and another to 0.0 (scale=1.0 => alpha_eff=rank=4.0) to verify baking!
            model.layers[1].attn_q.lora_alpha = 16.0
            model.layers[0].attn_k.lora_alpha = 0.0

            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
            input_ids = torch.tensor([[1, 5, 12, 23, 30, 41]], dtype=torch.long)
            targets = torch.tensor([[5, 12, 23, 30, 41, 2]], dtype=torch.long)

            opt.zero_grad()
            h = model.forward_hidden(input_ids)
            loss = amp_chunked_head_loss(h, student_handle=model.output_handle, targets=targets, ce_weight=1.0, m_tile=16, lib=lib)
            loss.backward()
            opt.step()

            # 2. Export LoRA GGUF and verify every tensor & metadata key via AmpGGUFFile!
            export_lora_gguf(model, lora_gguf, arch=gf.arch, outtype="f16", global_alpha=8.0, is_tied_embeddings=gf.is_tied_embeddings, lib=lib)
            with AmpGGUFFile(lora_gguf, lib=lib) as lf:
                assert lf.kv_str("general.type") == "adapter"
                assert lf.kv_str("general.architecture") == "qwen35"
                assert lf.kv_str("adapter.type") == "lora"
                assert abs(lf.kv_f32("adapter.lora.alpha") - 8.0) < 1e-6
                # 2 layers * 7 linear projections * 2 tensors (lora_a + lora_b) = 28 tensors
                assert len(lf.tensors) == 28
                assert lf.tensors["blk.0.attn_q.weight.lora_a"].ne[:2] == (D, 4)
                assert lf.tensors["blk.0.attn_q.weight.lora_b"].ne[:2] == (4, D)
                # Verify heterogeneous alpha baking (blk.1.attn_q had alpha=16 vs global=8 => B scaled by 2x).
                b_exported = lf.dequantize_tensor_cpu("blk.1.attn_q.weight.lora_b")
                b_expected = (model.layers[1].attn_q.lora_b.detach() * 2.0).to(torch.float16).float()
                assert float((b_exported - b_expected).abs().max()) < 1e-3
                # Verify alpha=0.0 (scale=1.0, alpha_eff=rank=4) is baked as 4/8=0.5x, NOT zeroed!
                bk_exported = lf.dequantize_tensor_cpu("blk.0.attn_k.weight.lora_b")
                bk_expected = (model.layers[0].attn_k.lora_b.detach() * 0.5).to(torch.float16).float()
                assert float(bk_exported.abs().max()) > 0.0
                assert float((bk_exported - bk_expected).abs().max()) < 1e-3

            # Verify token_embd export requires explicit is_tied_embeddings bool.
            try:
                export_lora_gguf(
                    {"token_embd.weight": (torch.ones((V, 4)), torch.ones((D, 4)), 4.0)},
                    lora_gguf,
                    arch=gf.arch,
                    lib=lib,
                )
                raise AssertionError("token_embd export should require explicit is_tied_embeddings")
            except ValueError:
                pass

            # 3. Exact-stored-weight Drafter QAT Hook (frozen base = 0 trainable params, trainable MTP head gets grads!).
            base_frozen = AmpTransformerStack(gf, reference_only=True, lora_rank=0, strict=True)
            assert sum(p.numel() for p in base_frozen.parameters() if p.requires_grad) == 0

            class MiniMTPHead(nn.Module):
                def __init__(self, dim: int):
                    super().__init__()
                    self.proj = nn.Linear(dim * 2, dim, bias=False)

                def forward(self, h_base: torch.Tensor, next_emb: torch.Tensor) -> torch.Tensor:
                    return self.proj(torch.cat([h_base, next_emb], dim=-1))

            mtp = MiniMTPHead(D)
            hook = AmpDrafterQATHook(
                frozen_base_hidden_fn=base_frozen.forward_hidden,
                frozen_output_handle=base_frozen.output_handle,
                drafter_head=mtp,
                ce_weight=0.5,
                fwd_kl_weight=0.5,
                m_tile=16,
                lib=lib,
            )
            next_emb = base_frozen.tok_embd(targets).detach()
            res = hook(input_ids, next_emb, targets=targets)
            res.loss.backward()
            assert mtp.proj.weight.grad is not None and float(mtp.proj.weight.grad.abs().sum()) > 0.0
            assert not res.hidden_states.requires_grad

    print("[PASS] test_end_to_end_transformer_export_and_drafter_qat (strict binder + LoRA export + alpha bake + MTP QAT)")


def test_real_shipped_gguf_planner_if_present() -> None:
    """If AMP_TRAIN_REAL_GGUFS is set (colon-separated GGUF paths), verify direct open + planner invariants."""
    lib = load_amp_train_lib(prefer_cuda=False)
    env_paths = os.environ.get("AMP_TRAIN_REAL_GGUFS", "").strip()
    paths = [Path(s) for s in env_paths.split(":") if s.strip()] if env_paths else []
    checked = 0
    for p in paths:
        if not p.is_file():
            continue
        with AmpGGUFFile(p, lib=lib) as gf:
            non_blk = 0
            blk_bytes: Dict[int, int] = {}
            blk_hot: Dict[int, int] = {}
            blk_exps: Dict[int, int] = {}
            for name, spec in gf.tensors.items():
                if not name.startswith("blk."):
                    non_blk += spec.nbytes
                else:
                    b = int(name.split(".")[1])
                    blk_bytes[b] = blk_bytes.get(b, 0) + spec.nbytes
                    if "_exps." in name:
                        blk_exps[b] = blk_exps.get(b, 0) + spec.nbytes
                    else:
                        blk_hot[b] = blk_hot.get(b, 0) + spec.nbytes
            n_blk = max(blk_bytes.keys()) + 1
            if blk_exps:
                units = [blk_exps.get(i, 0) for i in range(n_blk)]
                fixed = non_blk + sum(blk_hot.values())
                plan = plan_hybrid_offload(units, vram_budget_gb=20.0, fixed_resident_bytes=fixed, non_base_vram_bytes=int(3.70 * 1024**3), lib=lib)
            else:
                units = [blk_bytes[i] for i in range(n_blk)]
                plan = plan_hybrid_offload(units, vram_budget_gb=20.0, fixed_resident_bytes=non_blk, non_base_vram_bytes=int(5.23 * 1024**3), lib=lib)
            assert plan.fits_budget and plan.peak_vram_bytes <= int(20.0 * 1024**3)
            # Smoke-test dequantizing 16 rows of output.weight directly from the real mmap'd AI65NL GGUF!
            out_spec = gf.tensors["output.weight"]
            out_raw = gf.load_tensor_bytes("output.weight", device="cpu")
            w16 = torch.empty((16, out_spec.in_features), dtype=torch.float32)
            check_status(
                lib,
                lib.amp_dequant_rows_cpu(
                    out_spec.ggml_type, out_raw.data_ptr(), out_spec.nbytes,
                    out_spec.in_features, out_spec.out_features, 0, 0, 16, 1, int(AmpDType.F32), w16.data_ptr()
                ),
            )
            assert torch.isfinite(w16).all() and float(w16.abs().max()) > 0.0
            checked += 1
            print(
                f"  [REAL GGUF] {p.name}: arch={gf.arch} tensors={len(gf.tensors)} "
                f"res={plan.n_resident_units}/{n_blk} off={plan.n_offloaded_units} "
                f"db={plan.double_buffer_bytes/1024**3:.2f}GiB peak={plan.peak_vram_bytes/1024**3:.2f}GiB"
            )
    if checked > 0:
        print(f"[PASS] test_real_shipped_gguf_planner_if_present ({checked} real AI+ GGUF(s) opened & dequantized)")
    else:
        print("[SKIP] test_real_shipped_gguf_planner_if_present (no shipped GGUFs on disk)")


def test_cuda_bridge_if_available() -> None:
    """
    Python CUDA parity suite (runs when AMP_TRAIN_RUN_CUDA_TESTS=1, a CUDA GPU is available,
    and libamp_train.so CUDA major version matches PyTorch). Covers:
      - standalone AmpGGUFLinear fallback 64 MiB workspace on CUDA vs CPU
      - HybridOffloadManager fixed resident + streamed poison-slot handles on CUDA vs CPU
      - AmpGGUFModelBinder(device="cuda:0") library selection
    """
    if os.environ.get("AMP_TRAIN_RUN_CUDA_TESTS", "0") != "1" or not torch.cuda.is_available():
        print("[SKIP] test_cuda_bridge_if_available (set AMP_TRAIN_RUN_CUDA_TESTS=1 on a queued CUDA GPU to run)")
        return

    lib_cuda = load_amp_train_lib(prefer_cuda=True)
    lib_cpu = load_amp_train_lib(prefer_cuda=False)
    dev = torch.device("cuda:0")
    K, M = 256, 64

    with tempfile.TemporaryDirectory() as td:
        gpath = Path(td) / "cuda_bridge_test.gguf"
        kvs = [
            ("general.architecture", "str", "qwen35"),
            ("ait.format_version", "u32", 2),
            ("ait.multiplier.117", "u32", AIT_MUL_4),
        ]
        tensors = [
            ("blk.0.proj.weight", GGML_TYPE_AIT4_U, [K, M], _make_valid_quant_bytes(lib_cpu, GGML_TYPE_AIT4_U, K, M, seed=601)),
            ("blk.1.proj.weight", GGML_TYPE_AI65NL, [K, M], _make_valid_quant_bytes(lib_cpu, GGML_TYPE_AI65NL, K, M, seed=602)),
            ("blk.2.proj.weight", GGML_TYPE_AIT4_U, [K, M], _make_valid_quant_bytes(lib_cpu, GGML_TYPE_AIT4_U, K, M, seed=603)),
            ("blk.3.proj.weight", GGML_TYPE_AI65NL, [K, M], _make_valid_quant_bytes(lib_cpu, GGML_TYPE_AI65NL, K, M, seed=604)),
            ("blk.4.proj.weight", GGML_TYPE_AIT4_U, [K, M], _make_valid_quant_bytes(lib_cpu, GGML_TYPE_AIT4_U, K, M, seed=605)),
        ]
        _write_gguf_v3(gpath, kvs, tensors)

        with AmpGGUFFile(gpath, lib=lib_cpu) as gf:
            # 1. Standalone AmpGGUFLinear on CUDA (fallback 64 MiB workspace) vs CPU reference.
            lin_cpu = AmpGGUFLinear(gf.make_weight_handle("blk.0.proj.weight", device="cpu"), lora_rank=4, lora_alpha=8.0, tile_dtype=AmpDType.F32, lib=lib_cpu)
            lin_gpu = AmpGGUFLinear(gf.make_weight_handle("blk.0.proj.weight", device=dev), lora_rank=4, lora_alpha=8.0, tile_dtype=AmpDType.F32, lib=lib_cuda)
            with torch.no_grad():
                lin_cpu.lora_b.normal_(0.0, 0.05)
                lin_gpu.lora_a.copy_(lin_cpu.lora_a.to(dev))
                lin_gpu.lora_b.copy_(lin_cpu.lora_b.to(dev))

            x_cpu = torch.randn((8, K), dtype=torch.float32, requires_grad=True)
            x_gpu = x_cpu.detach().to(dev).requires_grad_(True)
            y_cpu = lin_cpu(x_cpu)
            y_gpu = lin_gpu(x_gpu)
            dy = torch.randn_like(y_cpu)
            y_cpu.backward(dy)
            y_gpu.backward(dy.to(dev))

            scale_y = max(1.0, float(y_cpu.detach().abs().max()))
            assert float((y_gpu.detach().cpu() - y_cpu.detach()).abs().max()) / scale_y < 1e-4
            assert float((x_gpu.grad.detach().cpu() - x_cpu.grad.detach()).abs().max()) / max(1.0, float(x_cpu.grad.detach().abs().max())) < 1e-4
            assert float((lin_gpu.lora_a.grad.detach().cpu() - lin_cpu.lora_a.grad.detach()).abs().max()) < 1e-4
            assert float((lin_gpu.lora_b.grad.detach().cpu() - lin_cpu.lora_b.grad.detach()).abs().max()) < 1e-4

            # 2. HybridOffloadManager (fixed blk.0 + 4 units with budget forcing >= 3 offloaded & slot eviction!)
            #    Verify exact Y, dX, dA, dB parity against CPU reference and non-zero H2D copies!
            stream_names = [f"blk.{i}.proj.weight" for i in range(1, 5)]
            max_u = max((gf.tensors[n].nbytes + 255) & ~255 for n in stream_names)
            fixed_b = (gf.tensors["blk.0.proj.weight"].nbytes + 255) & ~255
            ws_mb = 4
            # Budget allows workspace + fixed blk.0 + 2 double-buffer slots (0 resident among blk.1..4 => 4 offloaded!).
            budget_bytes = ws_mb * 1024 * 1024 + fixed_b + 2 * max_u + 512
            mgr = HybridOffloadManager(
                gf,
                unit_tensor_names=[[n] for n in stream_names],
                fixed_resident_tensor_names=["blk.0.proj.weight"],
                vram_budget_gb=budget_bytes / (1024 ** 3),
                device=dev,
                workspace_mb=ws_mb,
                poison_on_evict=True,
                lib=lib_cuda,
            )
            assert mgr.plan.n_offloaded_units >= 3, f"expected >=3 offloaded units, got {mgr.plan.n_offloaded_units}"

            binder_gpu = AmpGGUFModelBinder(gf, manager=mgr, device=dev, lora_rank=4, lora_alpha=8.0, tile_dtype=AmpDType.F32)
            binder_cpu = AmpGGUFModelBinder(gf, device="cpu", lora_rank=4, lora_alpha=8.0, tile_dtype=AmpDType.F32)
            gpu_layers = nn.ModuleList([binder_gpu.bind_linear(f"blk.{i}.proj.weight") for i in range(5)])
            cpu_layers = nn.ModuleList([binder_cpu.bind_linear(f"blk.{i}.proj.weight") for i in range(5)])
            binder_gpu.verify_all_consumed()
            binder_cpu.verify_all_consumed()

            for lg, lc in zip(gpu_layers, cpu_layers):
                with torch.no_grad():
                    lc.lora_b.normal_(0.0, 0.05)
                    lg.lora_a.copy_(lc.lora_a.to(dev))
                    lg.lora_b.copy_(lc.lora_b.to(dev))

            # Also verify standalone binder(device="cuda:0") selects CUDA library without a manager.
            binder_nomgr = AmpGGUFModelBinder(gf, device=dev)
            assert binder_nomgr._lib.amp_has_cuda() == 1

            hooks = mgr.attach_prefetch_hooks(gpu_layers[1:], list(range(4)))
            x_h_cpu = torch.randn((4, K), dtype=torch.float32, requires_grad=True)
            x_h_gpu = x_h_cpu.detach().to(dev).requires_grad_(True)

            out_c = sum(l(x_h_cpu) for l in cpu_layers)
            out_g = sum(l(x_h_gpu) for l in gpu_layers)
            dy_h = torch.randn_like(out_c)
            out_c.backward(dy_h)
            out_g.backward(dy_h.to(dev))

            copies, _ = mgr.stats()
            assert copies >= mgr.plan.n_offloaded_units, f"expected >= {mgr.plan.n_offloaded_units} copies, got {copies}"
            scale_o = max(1.0, float(out_c.detach().abs().max()))
            assert float((out_g.detach().cpu() - out_c.detach()).abs().max()) / scale_o < 1e-4
            assert float((x_h_gpu.grad.detach().cpu() - x_h_cpu.grad.detach()).abs().max()) / max(1.0, float(x_h_cpu.grad.detach().abs().max())) < 1e-4
            for lg, lc in zip(gpu_layers, cpu_layers):
                assert float((lg.lora_a.grad.detach().cpu() - lc.lora_a.grad.detach()).abs().max()) < 1e-4
                assert float((lg.lora_b.grad.detach().cpu() - lc.lora_b.grad.detach()).abs().max()) < 1e-4
            for hk in hooks:
                hk.remove()
            mgr.close()

    print("[PASS] test_cuda_bridge_if_available (standalone 64MiB ws + 4-unit poison-slot CUDA offload parity + binder)")


def test_aif35_v3_geometry_and_roundtrip_parity() -> None:
    """Verify AIF35_V3 / AIF35_V3_128 Nano byte math, H128@K256 rule, and bit-exact ggml-aif35v3.c roundtrip."""
    import ctypes

    lib = load_amp_train_lib(prefer_cuda=False)
    assert int(lib.amp_type_is_supported(GGML_TYPE_AIF35_V3)) == 1
    assert int(lib.amp_type_is_supported(GGML_TYPE_AIF35_V3_128)) == 1
    assert int(lib.amp_type_is_ai_plus(GGML_TYPE_AIF35_V3)) == 1
    assert int(lib.amp_type_rot_block(GGML_TYPE_AIF35_V3, 768)) == 256
    assert int(lib.amp_type_rot_block(GGML_TYPE_AIF35_V3_128, 256)) == 128
    assert int(lib.amp_type_slab_rows(GGML_TYPE_AIF35_V3)) == 16
    assert int(lib.amp_type_slice_nbytes(GGML_TYPE_AIF35_V3, 768, 4096)) == 1_400_832
    assert int(lib.amp_type_slice_nbytes(GGML_TYPE_AIF35_V3, 4096, 768)) == 1_400_832
    assert int(lib.amp_type_slice_nbytes(GGML_TYPE_AIF35_V3, 384, 32)) == 0

    # When libggml-base.so is co-located next to libamp_train_cpu.so, test live C quantize + dequant parity!
    lib_dir = Path(os.environ.get("AMP_TRAIN_CPU_LIB", os.environ.get("AMP_TRAIN_LIB", ""))).parent if (
        os.environ.get("AMP_TRAIN_CPU_LIB") or os.environ.get("AMP_TRAIN_LIB")
    ) else None
    ggml_cands = [lib_dir / "libggml-base.so"] if lib_dir else []
    ggml_cands.extend([ROOT / "build" / "bin" / "libggml-base.so", ROOT.parents[1] / "build" / "bin" / "libggml-base.so"])
    ggml_so = next((p for p in ggml_cands if p.is_file()), None)
    max_err = 0.0
    if ggml_so is not None:
        gb = ctypes.CDLL(str(ggml_so))
        gb.ggml_quantize_chunk.argtypes = [
            ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p,
        ]
        gb.ggml_quantize_chunk.restype = ctypes.c_size_t
        gb.ggml_aif35_v3_dequantize_slab.argtypes = [
            ctypes.c_int32, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p,
        ]
        gb.ggml_aif35_v3_dequantize_slab.restype = ctypes.c_bool
        g = torch.Generator().manual_seed(3503)
        for gtype, K, M in ((GGML_TYPE_AIF35_V3, 256, 32), (GGML_TYPE_AIF35_V3_128, 384, 32)):
            w = (torch.randn((M, K), generator=g, dtype=torch.float32) * 0.25).contiguous()
            nb = int(lib.amp_type_slice_nbytes(gtype, K, M))
            enc = torch.empty(nb, dtype=torch.uint8)
            got_nb = int(gb.ggml_quantize_chunk(gtype, w.data_ptr(), enc.data_ptr(), 0, M, K, None))
            assert got_nb == nb, f"{got_nb} != {nb}"
            ref = torch.empty((M, K), dtype=torch.float32)
            for sl in range(M // 16):
                assert gb.ggml_aif35_v3_dequantize_slab(gtype, enc.data_ptr(), K, sl, ref[sl * 16].data_ptr())
            out = torch.empty((M, K), dtype=torch.float32)
            check_status(
                lib,
                lib.amp_dequant_rows_cpu(gtype, enc.data_ptr(), nb, K, M, 0, 0, M, 1, int(AmpDType.F32), out.data_ptr()),
            )
            err = float((out - ref).abs().max().item())
            max_err = max(max_err, err)
            assert err <= 1e-5, f"AIF35_V3 parity err={err} > 1e-5"
    print(f"[PASS] test_aif35_v3_geometry_and_roundtrip_parity (ggml_so={'yes' if ggml_so else 'no'}, max_abs_err={max_err:.3e})")


if __name__ == "__main__":
    test_gradcheck_all_formats()
    test_aif35_v3_geometry_and_roundtrip_parity()
    test_moe_linear_and_embedding()
    test_poison_slot_hybrid_offload_modes()
    test_chunked_head_loss_exactness()
    test_end_to_end_transformer_export_and_drafter_qat()
    test_real_shipped_gguf_planner_if_present()
    test_cuda_bridge_if_available()
    print("ALL PYTORCH CPU UNIT TESTS PASSED!")
