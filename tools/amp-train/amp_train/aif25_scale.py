"""AIF25_V3 / AIF25_V3_128 scale-multiplier autograd and atomic GGUF scale+norm patcher."""

from __future__ import annotations

import ctypes
import hashlib
import os
import struct
from pathlib import Path
from typing import Dict, Mapping, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.autograd.function import once_differentiable

from .ffi import AmpDType, TORCH_TO_AMP_DTYPE, check_status, load_amp_train_lib, verify_cuda_version_compat
from .gguf_loader import AmpGGUFFile, AmpWeightHandle
from .linear import _current_cuda_stream_ptr, _resolve_base_ptr

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_BF16 = 30
GGML_TYPE_AIF25_V3 = 155
GGML_TYPE_AIF25_V3_128 = 156

_SLAB_ROWS = 16
_SCALE_BYTES = 32
_SPAN256_BYTES = 1312
_SPAN128_BYTES = 672
_FP16_MAX = 65504.0


def aif25_v3_geometry(ggml_type: int, K: int) -> Tuple[int, int, int]:
    """Return (span, blk_bytes, n_blk) for AIF25_V3 (155) or AIF25_V3_128 (156)."""
    if ggml_type == GGML_TYPE_AIF25_V3:
        span, blk_b = 256, _SPAN256_BYTES
    elif ggml_type == GGML_TYPE_AIF25_V3_128:
        span, blk_b = 128, _SPAN128_BYTES
    else:
        raise ValueError(f"Expected AIF25_V3 (155/156), got ggml_type={ggml_type}")
    if K <= 0 or (K % span) != 0:
        raise ValueError(f"ggml_type={ggml_type} requires K % {span} == 0, got K={K}")
    return span, blk_b, K // span


def extract_aif25v3_scales(
    raw_bytes: bytes | bytearray | memoryview | np.ndarray,
    ggml_type: int,
    K: int,
    M: int,
    n_slices: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract FP16 d[16] row-block scales from raw AIF25_V3 / AIF25_V3_128 bytes.
    Returns (u16_logical, f32_logical), each shaped [n_slices, M, K // span].
    """
    span, blk_b, n_blk = aif25_v3_geometry(ggml_type, K)
    if M <= 0 or (M % _SLAB_ROWS) != 0 or n_slices <= 0:
        raise ValueError(f"Invalid geometry M={M}, n_slices={n_slices}")
    n_slabs = M // _SLAB_ROWS
    expected = n_slices * n_slabs * n_blk * blk_b
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    if arr.size != expected:
        raise ValueError(f"Raw byte size {arr.size} != expected {expected}")
    blocks = arr.reshape(n_slices, n_slabs, n_blk, blk_b)
    u16_wire = blocks[:, :, :, :_SCALE_BYTES].copy().view("<u2").reshape(n_slices, n_slabs, n_blk, _SLAB_ROWS)
    u16_log = np.ascontiguousarray(u16_wire.transpose(0, 1, 3, 2).reshape(n_slices, M, n_blk))
    f32_log = np.ascontiguousarray(u16_log.view("<f2").astype(np.float32))
    return u16_log, f32_log


def compute_patched_d_u16(
    d_init_u16: np.ndarray,
    scale_mult: np.ndarray | torch.Tensor,
) -> np.ndarray:
    """
    Compute updated LE uint16 FP16 d[16] values from d_init_u16 and multiplier s.
    - Preserves exact original uint16 bits wherever s == 1.0 or d_init == 0.
    - Clamps scaled magnitudes to finite FP16 range [-65504, 65504].
    - Rejects NaN/Inf multipliers loudly.
    """
    s = scale_mult.detach().cpu().to(torch.float32).numpy() if isinstance(scale_mult, torch.Tensor) else np.asarray(scale_mult, dtype=np.float32)
    if s.shape != d_init_u16.shape:
        raise ValueError(f"scale_mult shape {s.shape} != d_init shape {d_init_u16.shape}")
    if not np.isfinite(s).all():
        raise ValueError("Non-finite value in AIF25_V3 scale_mult")
    d0_f32 = d_init_u16.view("<f2").astype(np.float32)
    if not np.isfinite(d0_f32).all():
        raise ValueError("Non-finite value in original AIF25_V3 FP16 scales")
    d_new_f32 = np.clip(d0_f32 * s, -_FP16_MAX, _FP16_MAX)
    d_new_u16 = d_new_f32.astype("<f2").view("<u2")
    keep_exact = (s == 1.0) | (d0_f32 == 0.0)
    return np.ascontiguousarray(np.where(keep_exact, d_init_u16, d_new_u16))


def _fp16_rounded_scale(scale_mult: torch.Tensor, d0: torch.Tensor) -> torch.Tensor:
    """Straight-through fp16 rounding: forward uses the multiplier that the fp16 write-back will actually store
    (fp16(d0 * s) / d0, as in compute_patched_d_u16), backward passes the gradient to the unrounded s."""
    with torch.no_grad():
        s32 = scale_mult.detach().to(torch.float32)
        d_q = (d0 * s32).clamp(-_FP16_MAX, _FP16_MAX).to(torch.float16).to(torch.float32)
        s_q = torch.where(d0 != 0, d_q / torch.where(d0 != 0, d0, torch.ones_like(d0)), s32)
        s_q = torch.where(s32 == 1.0, s32, s_q)
    return scale_mult + (s_q.to(scale_mult.dtype) - scale_mult).detach()


def _dequant_rot_tile(
    lib: ctypes.CDLL,
    handle: AmpWeightHandle,
    base_ptr: int,
    slice_idx: int,
    r0: int,
    rc: int,
    dtype: torch.dtype,
    device: torch.device,
    stream_ptr: int,
) -> torch.Tensor:
    out = torch.empty((rc, handle.K), dtype=dtype, device=device)
    amp_dt = TORCH_TO_AMP_DTYPE[dtype]
    if device.type == "cuda":
        verify_cuda_version_compat(lib)
        check_status(
            lib,
            lib.amp_dequant_rows_cuda(
                handle.ggml_type, base_ptr, handle.nbytes, handle.K, handle.M,
                slice_idx, r0, rc, 0, int(amp_dt), out.data_ptr(), stream_ptr,
            ),
        )
    else:
        check_status(
            lib,
            lib.amp_dequant_rows_cpu(
                handle.ggml_type, base_ptr, handle.nbytes, handle.K, handle.M,
                slice_idx, r0, rc, 0, int(amp_dt), out.data_ptr(),
            ),
        )
    return out


def _fwht_rows(lib: ctypes.CDLL, x: torch.Tensor, rb: int, inverse: bool, stream_ptr: int) -> torch.Tensor:
    orig_dt = x.dtype
    N, K = x.shape
    xf = x.to(torch.float32).contiguous()
    out = torch.empty_like(xf)
    if x.device.type == "cuda":
        verify_cuda_version_compat(lib)
        check_status(lib, lib.amp_fwht_rows_cuda(xf.data_ptr(), out.data_ptr(), N, K, rb, 1 if inverse else 0, stream_ptr))
    else:
        check_status(lib, lib.amp_fwht_rows_cpu(xf.data_ptr(), out.data_ptr(), N, K, rb, 1 if inverse else 0))
    return out.to(orig_dt)


def _fwht_rows_f64_ref(x: torch.Tensor, rb: int, inverse: bool) -> torch.Tensor:
    """Exact FP64 sign+FWHT for torch.autograd.gradcheck parity."""
    sign = torch.tensor(
        [
            -1.0 if (([0x9E3779B9, 0x7F4A7C15, 0xF39CC060, 0x5CED2A1B, 0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A][i >> 5] >> (i & 31)) & 1) else 1.0
            for i in range(rb)
        ],
        dtype=torch.float64,
        device=x.device,
    )
    N, K = x.shape
    y = x.to(torch.float64).reshape(N, K // rb, rb).clone()
    if not inverse:
        y = y * sign
    h = 1
    while h < rb:
        y = y.reshape(N, K // rb, rb // (2 * h), 2, h)
        a, b = y[:, :, :, 0, :], y[:, :, :, 1, :]
        y = torch.stack((a + b, a - b), dim=3).reshape(N, K // rb, rb)
        h <<= 1
    y = y * (rb ** -0.5)
    if inverse:
        y = y * sign
    return y.reshape(N, K)


def _apply_fwht(lib: ctypes.CDLL, x: torch.Tensor, rb: int, inverse: bool, stream_ptr: int) -> torch.Tensor:
    if x.dtype == torch.float64:
        return _fwht_rows_f64_ref(x, rb, inverse)
    return _fwht_rows(lib, x, rb, inverse, stream_ptr)


class AIF25V3ScaleFunction(torch.autograd.Function):
    """
    Exact scale-only autograd for frozen AIF25_V3 / AIF25_V3_128 trellis codes:
        Y[n, m] = sum_b s[m, b] * (X_rot[n, b] @ W_rot_init[m, b]^T)
    where s[m, b] = d_new[m, b] / d_init[m, b] (init 1.0; zero-scale blocks safely emit 0 grad).
    Trellis codes are never decoded or modified; backward recomputes rotated tiles inside VRAM budget.
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        scale_mult: torch.Tensor,
        handle: AmpWeightHandle,
        slice_idx: int,
        span: int,
        m_tile: int,
        lib: ctypes.CDLL,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, handle.K)
        N, K = x_2d.shape
        M = handle.M
        n_blk = K // span
        dev = x_2d.device
        acc_dt = torch.float64 if x_2d.dtype == torch.float64 else torch.float32
        stream_ptr = _current_cuda_stream_ptr(dev)
        rb = handle.rot_block
        step = max(_SLAB_ROWS, (int(m_tile) // _SLAB_ROWS) * _SLAB_ROWS)

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            x_rot = _apply_fwht(lib, x_2d.to(acc_dt), rb, inverse=False, stream_ptr=stream_ptr)
            s_acc = scale_mult.to(acc_dt)
            y_2d = torch.zeros((N, M), dtype=acc_dt, device=dev)
            with _resolve_base_ptr(handle, dev, stream_ptr) as (base_ptr, _ws):
                for r0 in range(0, M, step):
                    rc = min(step, M - r0)
                    w_rot = _dequant_rot_tile(lib, handle, base_ptr, slice_idx, r0, rc, acc_dt, dev, stream_ptr)
                    # [N, n_blk, span] @ [rc, n_blk, span]^T -> [n_blk, N, rc]
                    xb = x_rot.reshape(N, n_blk, span).permute(1, 0, 2)
                    wb = w_rot.reshape(rc, n_blk, span).permute(1, 2, 0)
                    part = torch.bmm(xb, wb)  # [n_blk, N, rc]
                    sb = s_acc[r0 : r0 + rc].t().unsqueeze(1)  # [n_blk, 1, rc]
                    y_2d[:, r0 : r0 + rc] = (part * sb).sum(dim=0)

        ctx.save_for_backward(x_rot, scale_mult)
        ctx.orig_shape = orig_shape
        ctx.x_dtype = x_2d.dtype
        ctx.handle = handle
        ctx.slice_idx = slice_idx
        ctx.span = span
        ctx.m_tile = step
        ctx.lib = lib
        return y_2d.to(x_2d.dtype).reshape(*orig_shape[:-1], M)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        x_rot, scale_mult = ctx.saved_tensors
        need_dx, need_ds = ctx.needs_input_grad[:2]
        dy_2d = grad_output.reshape(-1, ctx.handle.M)
        N, M = dy_2d.shape
        K = ctx.handle.K
        span = ctx.span
        n_blk = K // span
        dev = dy_2d.device
        acc_dt = torch.float64 if ctx.x_dtype == torch.float64 else torch.float32
        stream_ptr = _current_cuda_stream_ptr(dev)

        dx_out: Optional[torch.Tensor] = None
        grad_s: Optional[torch.Tensor] = None
        if need_dx or need_ds:
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                dy_acc = dy_2d.to(acc_dt)
                s_acc = scale_mult.to(acc_dt)
                dx_rot = torch.zeros((N, n_blk, span), dtype=acc_dt, device=dev) if need_dx else None
                grad_s_acc = torch.zeros((M, n_blk), dtype=acc_dt, device=dev) if need_ds else None
                with _resolve_base_ptr(ctx.handle, dev, stream_ptr) as (base_ptr, _ws):
                    for r0 in range(0, M, ctx.m_tile):
                        rc = min(ctx.m_tile, M - r0)
                        w_rot = _dequant_rot_tile(ctx.lib, ctx.handle, base_ptr, ctx.slice_idx, r0, rc, acc_dt, dev, stream_ptr)
                        dy_tile = dy_acc[:, r0 : r0 + rc]  # [N, rc]
                        wb = w_rot.reshape(rc, n_blk, span).permute(1, 0, 2)  # [n_blk, rc, span]
                        if need_ds:
                            xb = x_rot.reshape(N, n_blk, span).permute(1, 0, 2)  # [n_blk, N, span]
                            part = torch.bmm(xb, wb.transpose(1, 2))  # [n_blk, N, rc]
                            grad_s_acc[r0 : r0 + rc] = (part * dy_tile.unsqueeze(0)).sum(dim=1).t()
                        if need_dx:
                            sb = s_acc[r0 : r0 + rc].t().unsqueeze(1)  # [n_blk, 1, rc]
                            dy_sb = dy_tile.unsqueeze(0) * sb  # [n_blk, N, rc]
                            dx_rot = dx_rot + torch.bmm(dy_sb, wb).permute(1, 0, 2)
                if need_ds:
                    grad_s = grad_s_acc.to(scale_mult.dtype)
                if need_dx:
                    dx_2d = _apply_fwht(ctx.lib, dx_rot.reshape(N, K), ctx.handle.rot_block, inverse=True, stream_ptr=stream_ptr)
                    dx_out = dx_2d.to(ctx.x_dtype).reshape(ctx.orig_shape)

        return dx_out, grad_s, None, None, None, None, None


class AIF25V3ScaleLinear(nn.Module):
    """Frozen 2D AIF25_V3 / AIF25_V3_128 linear layer with trainable multiplicative FP16 d[16] scales."""

    def __init__(
        self,
        weight_handle: AmpWeightHandle,
        d_init_u16: np.ndarray,
        *,
        m_tile: int = 256,
        scale_dtype: torch.dtype = torch.float32,
        lib: Optional[ctypes.CDLL] = None,
    ):
        super().__init__()
        span, _, n_blk = aif25_v3_geometry(weight_handle.ggml_type, weight_handle.K)
        if weight_handle.n_slices != 1:
            raise ValueError("AIF25V3ScaleLinear requires a 2D weight handle")
        if d_init_u16.shape != (1, weight_handle.M, n_blk):
            raise ValueError(f"Expected d_init_u16 shape (1, {weight_handle.M}, {n_blk}), got {d_init_u16.shape}")
        self.weight_handle = weight_handle
        self.base_name = weight_handle.name
        self.span = span
        self.m_tile = int(m_tile)
        self.d_init_u16 = np.ascontiguousarray(d_init_u16[0].copy())
        prefer_cuda = (weight_handle.storage is not None and weight_handle.storage.device.type == "cuda") or (
            weight_handle.manager is not None and weight_handle.manager.use_cuda
        )
        self._lib = lib if lib is not None else load_amp_train_lib(prefer_cuda=prefer_cuda)
        dev = (
            weight_handle.manager.device
            if weight_handle.manager is not None
            else (weight_handle.storage.device if weight_handle.storage is not None else torch.device("cpu"))
        )
        self.scale_mult = nn.Parameter(torch.ones((weight_handle.M, n_blk), dtype=scale_dtype, device=dev))
        self.register_buffer("_d0", torch.from_numpy(self.d_init_u16.view("<f2").astype(np.float32)).to(dev), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s_eff = _fp16_rounded_scale(self.scale_mult, self._d0)
        return AIF25V3ScaleFunction.apply(x, s_eff, self.weight_handle, 0, self.span, self.m_tile, self._lib)

    def patched_scales_u16(self) -> np.ndarray:
        return compute_patched_d_u16(self.d_init_u16[None, ...], self.scale_mult[None, ...])


class AIF25V3ScaleMoELinear(nn.Module):
    """Frozen 3D AIF25_V3 / AIF25_V3_128 MoE stack with trainable per-expert FP16 d[16] scales."""

    def __init__(
        self,
        weight_handle: AmpWeightHandle,
        d_init_u16: np.ndarray,
        *,
        m_tile: int = 256,
        scale_dtype: torch.dtype = torch.float32,
        lib: Optional[ctypes.CDLL] = None,
    ):
        super().__init__()
        span, _, n_blk = aif25_v3_geometry(weight_handle.ggml_type, weight_handle.K)
        expected = (weight_handle.n_slices, weight_handle.M, n_blk)
        if d_init_u16.shape != expected:
            raise ValueError(f"Expected d_init_u16 shape {expected}, got {d_init_u16.shape}")
        self.weight_handle = weight_handle
        self.base_name = weight_handle.name
        self.in_features = weight_handle.K
        self.out_features = weight_handle.M
        self.num_experts = weight_handle.n_slices
        self.span = span
        self.m_tile = int(m_tile)
        self.d_init_u16 = np.ascontiguousarray(d_init_u16.copy())
        prefer_cuda = (weight_handle.storage is not None and weight_handle.storage.device.type == "cuda") or (
            weight_handle.manager is not None and weight_handle.manager.use_cuda
        )
        self._lib = lib if lib is not None else load_amp_train_lib(prefer_cuda=prefer_cuda)
        dev = (
            weight_handle.manager.device
            if weight_handle.manager is not None
            else (weight_handle.storage.device if weight_handle.storage is not None else torch.device("cpu"))
        )
        self.scale_mult = nn.Parameter(torch.ones(expected, dtype=scale_dtype, device=dev))
        self.register_buffer("_d0", torch.from_numpy(self.d_init_u16.view("<f2").astype(np.float32)).to(dev), persistent=False)

    def forward_expert(self, x_e: torch.Tensor, expert_idx: int) -> torch.Tensor:
        s_eff = _fp16_rounded_scale(self.scale_mult[expert_idx], self._d0[expert_idx])
        return AIF25V3ScaleFunction.apply(
            x_e, s_eff, self.weight_handle, expert_idx, self.span, self.m_tile, self._lib
        )

    def patched_scales_u16(self) -> np.ndarray:
        return compute_patched_d_u16(self.d_init_u16, self.scale_mult)


def _encode_norm_bytes(value: np.ndarray | torch.Tensor, ggml_type: int, n_elems: int) -> bytes:
    t = value.detach().cpu().to(torch.float32) if isinstance(value, torch.Tensor) else torch.from_numpy(np.asarray(value, dtype=np.float32))
    if t.numel() != n_elems:
        raise ValueError(f"Norm element count {t.numel()} != expected {n_elems}")
    if not torch.isfinite(t).all():
        raise ValueError("Non-finite value in norm update")
    if ggml_type == GGML_TYPE_F32:
        return t.contiguous().numpy().astype("<f4").tobytes()
    if ggml_type == GGML_TYPE_F16:
        return t.clamp(-_FP16_MAX, _FP16_MAX).to(torch.float16).contiguous().view(torch.uint8).numpy().tobytes()
    if ggml_type == GGML_TYPE_BF16:
        return t.to(torch.bfloat16).contiguous().view(torch.uint8).numpy().tobytes()
    raise ValueError(f"Unsupported norm ggml_type={ggml_type}; expected F32/F16/BF16")


def patch_gguf_aif25v3_scales_and_norms(
    src_path: str | Path,
    dst_path: str | Path,
    scale_updates_u16: Mapping[str, np.ndarray],
    norm_updates: Mapping[str, np.ndarray | torch.Tensor] = (),
    *,
    verify: bool = True,
    chunk_bytes: int = 8 << 20,
    lib: Optional[ctypes.CDLL] = None,
) -> Dict[str, object]:
    """
    Atomically copy src_path -> dst_path (via sibling .tmp + fsync + os.replace), patching ONLY:
      - 32-byte FP16 d[16] headers inside AIF25_V3 / AIF25_V3_128 tensors (trellis bytes untouched!)
      - raw bytes of updated 1D F32/F16/BF16 norm tensors.
    Safe when dst_path == src_path.
    """
    src = Path(src_path)
    dst = Path(dst_path)
    norm_map = dict(norm_updates) if isinstance(norm_updates, Mapping) else {}
    regions: list[tuple[int, int, str, int, np.ndarray]] = []
    scale_expected: Dict[str, Tuple[int, int, int, int, np.ndarray]] = {}
    norm_expected: Dict[str, bytes] = {}

    with AmpGGUFFile(src, lib=lib) as gf:
        for name, u16_log in scale_updates_u16.items():
            if name not in gf.tensors:
                raise KeyError(f"Scale tensor '{name}' not found in '{src}'")
            spec = gf.tensors[name]
            span, blk_b, n_blk = aif25_v3_geometry(spec.ggml_type, spec.in_features)
            arr = np.asarray(u16_log, dtype="<u2")
            expected_shape = (spec.n_slices, spec.out_features, n_blk)
            if arr.shape != expected_shape:
                raise ValueError(f"Scale update '{name}' shape {arr.shape} != expected {expected_shape}")
            if not np.isfinite(arr.view("<f2").astype(np.float32)).all():
                raise ValueError(f"Non-finite FP16 scale update for '{name}'")
            n_slabs = spec.out_features // _SLAB_ROWS
            wire_u8 = np.ascontiguousarray(
                arr.reshape(spec.n_slices, n_slabs, _SLAB_ROWS, n_blk).transpose(0, 1, 3, 2)
            ).view(np.uint8).reshape(-1, _SCALE_BYTES)
            regions.append((spec.offset_bytes, spec.offset_bytes + spec.nbytes, "aif25v3", blk_b, wire_u8))
            scale_expected[name] = (spec.ggml_type, spec.in_features, spec.out_features, spec.n_slices, np.ascontiguousarray(arr))

        for name, val in norm_map.items():
            if name not in gf.tensors:
                raise KeyError(f"Norm tensor '{name}' not found in '{src}'")
            spec = gf.tensors[name]
            if spec.n_dims != 1:
                raise ValueError(f"Norm tensor '{name}' must be 1D, got n_dims={spec.n_dims}")
            raw_b = _encode_norm_bytes(val, spec.ggml_type, spec.ne[0])
            if len(raw_b) != spec.nbytes:
                raise ValueError(f"Norm tensor '{name}' encoded bytes {len(raw_b)} != {spec.nbytes}")
            regions.append((spec.offset_bytes, spec.offset_bytes + spec.nbytes, "raw", 0, np.frombuffer(raw_b, dtype=np.uint8)))
            norm_expected[name] = raw_b

    regions.sort(key=lambda r: r[0])
    for i in range(1, len(regions)):
        if regions[i - 1][1] > regions[i][0]:
            raise ValueError("Overlapping GGUF patch ranges detected")

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    total_bytes = src.stat().st_size
    try:
        with open(src, "rb") as fin, open(tmp, "wb") as fout:
            ridx = 0
            pos = 0
            while pos < total_bytes:
                to_read = min(chunk_bytes, total_bytes - pos)
                buf = bytearray(fin.read(to_read))
                if not buf:
                    raise IOError(f"Unexpected EOF reading '{src}' at {pos}")
                end = pos + len(buf)
                buf_np = np.frombuffer(buf, dtype=np.uint8)
                while ridx < len(regions):
                    r_start, r_end, kind, blk_b, payload = regions[ridx]
                    if r_start >= end:
                        break
                    lo = max(pos, r_start)
                    hi = min(end, r_end)
                    if kind == "raw":
                        buf_np[lo - pos : hi - pos] = payload[lo - r_start : hi - r_start]
                    else:
                        # Vectorized patch for interior blocks + exact slice handling at chunk boundaries.
                        rel_lo = lo - r_start
                        rel_hi = hi - r_start
                        b0 = rel_lo // blk_b
                        b1 = (rel_hi + blk_b - 1) // blk_b
                        for bi in (b0, b1 - 1):
                            hdr_lo = bi * blk_b
                            hdr_hi = hdr_lo + _SCALE_BYTES
                            ov_lo = max(rel_lo, hdr_lo)
                            ov_hi = min(rel_hi, hdr_hi)
                            if ov_lo < ov_hi:
                                buf_np[r_start + ov_lo - pos : r_start + ov_hi - pos] = payload[bi, ov_lo - hdr_lo : ov_hi - hdr_lo]
                        if b1 - b0 > 2:
                            mid_lo = r_start + (b0 + 1) * blk_b - pos
                            n_mid = (b1 - b0 - 2)
                            mid_view = buf_np[mid_lo : mid_lo + n_mid * blk_b].reshape(n_mid, blk_b)
                            mid_view[:, :_SCALE_BYTES] = payload[b0 + 1 : b1 - 1]
                    if r_end <= end:
                        ridx += 1
                    else:
                        break
                fout.write(buf)
                pos = end
            if ridx != len(regions):
                raise IOError("Not all GGUF patches were applied")
            fout.flush()
            os.fsync(fout.fileno())
        os.replace(tmp, dst)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise

    result: Dict[str, object] = {
        "dst": str(dst),
        "bytes": total_bytes,
        "n_scale_tensors": len(scale_expected),
        "n_norm_tensors": len(norm_expected),
        "n_regions": len(regions),
    }
    if verify:
        with AmpGGUFFile(dst, lib=lib) as gf_out:
            for name, (gt, K, M, ns, exp_u16) in scale_expected.items():
                spec = gf_out.tensors[name]
                raw = gf_out.load_tensor_bytes(name, device="cpu").numpy()
                got_u16, _ = extract_aif25v3_scales(raw, gt, K, M, ns)
                if not np.array_equal(got_u16, exp_u16):
                    raise ValueError(f"Scale patch verification failed for '{name}'")
            for name, exp_b in norm_expected.items():
                got_b = gf_out.load_tensor_bytes(name, device="cpu").numpy().tobytes()
                if got_b != exp_b:
                    raise ValueError(f"Norm patch verification failed for '{name}'")
        result["verified"] = True
    return result


def sha256_aif25v3_trellis_bytes(path: str | Path, tensor_name: str, lib: Optional[ctypes.CDLL] = None) -> str:
    """Hash strictly the trellis bitstream bytes [32..blk_bytes) (excluding FP16 d[16] headers)."""
    h = hashlib.sha256()
    with AmpGGUFFile(path, lib=lib) as gf:
        spec = gf.tensors[tensor_name]
        _, blk_b, n_blk = aif25_v3_geometry(spec.ggml_type, spec.in_features)
        raw = gf.load_tensor_bytes(tensor_name, device="cpu").numpy()
        blocks = raw.reshape(-1, blk_b)
        h.update(blocks[:, _SCALE_BYTES:].tobytes())
    return h.hexdigest()
