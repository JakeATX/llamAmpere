"""Two-pass chunked vocabulary head loss (CE + Forward/Reverse KL) without materializing [N, V] logits."""

from __future__ import annotations

import ctypes
from typing import Optional

import torch
from torch.autograd.function import once_differentiable

from .ffi import TORCH_TO_AMP_DTYPE, check_status, load_amp_train_lib, verify_cuda_version_compat
from .gguf_loader import AmpWeightHandle
from .linear import _current_cuda_stream_ptr, _resolve_base_ptr


def _dequant_tile(
    lib: ctypes.CDLL,
    handle: AmpWeightHandle,
    base_ptr: int,
    row_start: int,
    row_count: int,
    out_dtype: torch.dtype,
    device: torch.device,
    stream_ptr: int,
) -> torch.Tensor:
    out = torch.empty((row_count, handle.K), dtype=out_dtype, device=device)
    amp_dt = TORCH_TO_AMP_DTYPE[out_dtype]
    if device.type == "cuda":
        verify_cuda_version_compat(lib)
        check_status(
            lib,
            lib.amp_dequant_rows_cuda(
                handle.ggml_type,
                base_ptr,
                handle.nbytes,
                handle.K,
                handle.M,
                0,
                row_start,
                row_count,
                1,
                int(amp_dt),
                out.data_ptr(),
                stream_ptr,
            ),
        )
    else:
        check_status(
            lib,
            lib.amp_dequant_rows_cpu(
                handle.ggml_type,
                base_ptr,
                handle.nbytes,
                handle.K,
                handle.M,
                0,
                row_start,
                row_count,
                1,
                int(amp_dt),
                out.data_ptr(),
            ),
        )
    return out


class AmpChunkedHeadLossFunction(torch.autograd.Function):
    """
    Memory-bounded two-pass chunked vocabulary loss over both N_chunk (tokens) and M_tile (vocab rows).

    Never materializes [N, V] logits or [N, V] dY for either student or teacher:
      - Pass 1: online numerically-stable log-sum-exp -> exact global logZ_s[n] and logZ_t[n].
      - Pass 2: recompute tiles -> accumulate exact CE, forward KL, reverse KL, and exact dH_s / dW_s.
    Returns loss in FP32 (or FP64 when input is FP64) and keeps saved gradients in FP32/FP64 until
    after scaling by grad_output in backward() so FP16 GradScaler loss scaling never overflows/underflows.
    """

    @staticmethod
    def forward(
        ctx,
        h_student: torch.Tensor,
        w_student_dense: Optional[torch.Tensor],
        targets: Optional[torch.Tensor],
        h_teacher: Optional[torch.Tensor],
        student_handle: Optional[AmpWeightHandle],
        teacher_handle: Optional[AmpWeightHandle],
        ce_weight: float,
        fwd_kl_weight: float,
        rev_kl_weight: float,
        temperature: float,
        n_chunk: int,
        m_tile: int,
        ignore_index: int,
        lib: ctypes.CDLL,
    ) -> torch.Tensor:
        if (w_student_dense is None) == (student_handle is None):
            raise ValueError("Specify exactly one of w_student_dense or student_handle")
        need_teacher = (fwd_kl_weight != 0.0) or (rev_kl_weight != 0.0)
        if need_teacher and (h_teacher is None or teacher_handle is None):
            raise ValueError("KL loss requires both h_teacher and teacher_handle")
        if ce_weight != 0.0 and targets is None:
            raise ValueError("CE loss requires targets")
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}")

        orig_h_dtype = h_student.dtype
        orig_w_dtype = w_student_dense.dtype if w_student_dense is not None else orig_h_dtype
        acc_dtype = torch.float64 if orig_h_dtype == torch.float64 else torch.float32
        dev = h_student.device
        stream_ptr = _current_cuda_stream_ptr(dev)

        hs_2d = h_student.reshape(-1, h_student.shape[-1])
        N, _ = hs_2d.shape
        V = w_student_dense.shape[0] if w_student_dense is not None else student_handle.M
        if need_teacher and teacher_handle is not None and teacher_handle.M != V:
            raise ValueError(f"Student vocab {V} != teacher vocab {teacher_handle.M}")

        ht_2d = h_teacher.reshape(N, -1) if h_teacher is not None else None
        tgt_1d = targets.reshape(N) if targets is not None else None

        valid_mask = (tgt_1d != ignore_index) if tgt_1d is not None else torch.ones(N, dtype=torch.bool, device=dev)
        if tgt_1d is not None and valid_mask.any():
            valid_targets = tgt_1d[valid_mask]
            if bool(((valid_targets < 0) | (valid_targets >= V)).any()):
                tmin = int(valid_targets.min().item())
                tmax = int(valid_targets.max().item())
                raise ValueError(f"Target index out of range [0, {V}): min={tmin}, max={tmax}")

        need_dw = (w_student_dense is not None and w_student_dense.requires_grad)
        n_valid = int(valid_mask.sum().item())
        if n_valid == 0:
            zero_loss = torch.zeros((), dtype=acc_dtype, device=dev)
            ctx.save_for_backward(
                torch.zeros_like(h_student, dtype=acc_dtype),
                torch.zeros_like(w_student_dense, dtype=acc_dtype) if need_dw else torch.empty(0, dtype=acc_dtype, device=dev),
            )
            ctx.has_dw = need_dw
            ctx.h_dtype = orig_h_dtype
            ctx.w_dtype = orig_w_dtype
            return zero_loss

        slab_align = 1
        if student_handle is not None:
            slab_align = max(slab_align, student_handle.slab_rows)
        if teacher_handle is not None:
            slab_align = max(slab_align, teacher_handle.slab_rows)
        m_step = max(slab_align, (m_tile // slab_align) * slab_align)
        n_step = max(1, int(n_chunk))

        inv_temp = 1.0 / float(temperature)
        t2 = float(temperature) * float(temperature)
        scale_valid = 1.0 / float(n_valid)

        total_loss = torch.zeros((), dtype=acc_dtype, device=dev)
        dh_s = torch.zeros_like(hs_2d, dtype=acc_dtype)
        dw_s = torch.zeros_like(w_student_dense, dtype=acc_dtype) if need_dw else None

        def _with_handles():
            if student_handle is not None and teacher_handle is not None:
                if student_handle is teacher_handle:
                    return _resolve_base_ptr(student_handle, dev, stream_ptr), None
                return _resolve_base_ptr(student_handle, dev, stream_ptr), _resolve_base_ptr(teacher_handle, dev, stream_ptr)
            if student_handle is not None:
                return _resolve_base_ptr(student_handle, dev, stream_ptr), None
            if teacher_handle is not None:
                return None, _resolve_base_ptr(teacher_handle, dev, stream_ptr)
            return None, None

        cm_s, cm_t = _with_handles()

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            with (cm_s if cm_s is not None else _null_ctx()) as res_s:
                with (cm_t if cm_t is not None else _null_ctx()) as res_t:
                    ptr_s = res_s[0] if res_s is not None else 0
                    ptr_t = res_t[0] if res_t is not None else (
                        ptr_s if (teacher_handle is student_handle and teacher_handle is not None) else 0
                    )
                    deq_dt = torch.float64 if acc_dtype == torch.float64 else torch.float32

                    for n0 in range(0, N, n_step):
                        n1 = min(N, n0 + n_step)
                        nc = n1 - n0
                        hs_c = hs_2d[n0:n1].to(acc_dtype)
                        ht_c = ht_2d[n0:n1].to(acc_dtype) if ht_2d is not None else None
                        vm_c = valid_mask[n0:n1].to(acc_dtype)
                        tgt_c = tgt_1d[n0:n1] if tgt_1d is not None else None

                        # Pass 1: online global logZ_s and logZ_t.
                        max_s = torch.full((nc,), -float("inf"), dtype=acc_dtype, device=dev)
                        sum_s = torch.zeros((nc,), dtype=acc_dtype, device=dev)
                        max_t = torch.full((nc,), -float("inf"), dtype=acc_dtype, device=dev) if need_teacher else None
                        sum_t = torch.zeros((nc,), dtype=acc_dtype, device=dev) if need_teacher else None

                        for r0 in range(0, V, m_step):
                            rc = min(m_step, V - r0)
                            if w_student_dense is not None:
                                ws_tile = w_student_dense[r0 : r0 + rc].to(acc_dtype)
                            else:
                                ws_tile = _dequant_tile(lib, student_handle, ptr_s, r0, rc, deq_dt, dev, stream_ptr)
                            zs = torch.matmul(hs_c, ws_tile.t()) * inv_temp
                            tile_max_s = zs.max(dim=1).values
                            new_max_s = torch.maximum(max_s, tile_max_s)
                            sum_s = sum_s * torch.exp(max_s - new_max_s) + torch.exp(zs - new_max_s.unsqueeze(1)).sum(dim=1)
                            max_s = new_max_s

                            if need_teacher:
                                if teacher_handle is student_handle and w_student_dense is None:
                                    wt_tile = ws_tile
                                else:
                                    wt_tile = _dequant_tile(lib, teacher_handle, ptr_t, r0, rc, deq_dt, dev, stream_ptr)
                                zt = torch.matmul(ht_c, wt_tile.t()) * inv_temp
                                tile_max_t = zt.max(dim=1).values
                                new_max_t = torch.maximum(max_t, tile_max_t)
                                sum_t = sum_t * torch.exp(max_t - new_max_t) + torch.exp(zt - new_max_t.unsqueeze(1)).sum(dim=1)
                                max_t = new_max_t

                        logZ_s = max_s + torch.log(sum_s)
                        logZ_t = (max_t + torch.log(sum_t)) if need_teacher else None

                        # Pass 1b (when reverse KL is enabled): accumulate exact per-row rev_kl_row.
                        rev_kl_row = torch.zeros((nc,), dtype=acc_dtype, device=dev) if rev_kl_weight != 0.0 else None
                        if rev_kl_weight != 0.0:
                            for r0 in range(0, V, m_step):
                                rc = min(m_step, V - r0)
                                ws_tile = (
                                    w_student_dense[r0 : r0 + rc].to(acc_dtype)
                                    if w_student_dense is not None
                                    else _dequant_tile(lib, student_handle, ptr_s, r0, rc, deq_dt, dev, stream_ptr)
                                )
                                wt_tile = (
                                    ws_tile
                                    if (teacher_handle is student_handle and w_student_dense is None)
                                    else _dequant_tile(lib, teacher_handle, ptr_t, r0, rc, deq_dt, dev, stream_ptr)
                                )
                                log_ps = torch.matmul(hs_c, ws_tile.t()) * inv_temp - logZ_s.unsqueeze(1)
                                log_pt = torch.matmul(ht_c, wt_tile.t()) * inv_temp - logZ_t.unsqueeze(1)
                                ps = torch.exp(log_ps)
                                rev_kl_row = rev_kl_row + (ps * (log_ps - log_pt)).sum(dim=1)

                        # Pass 2: exact loss & gradient accumulation per tile (CE and KL both use temperature-scaled logits).
                        for r0 in range(0, V, m_step):
                            rc = min(m_step, V - r0)
                            ws_tile = (
                                w_student_dense[r0 : r0 + rc].to(acc_dtype)
                                if w_student_dense is not None
                                else _dequant_tile(lib, student_handle, ptr_s, r0, rc, deq_dt, dev, stream_ptr)
                            )
                            zs = torch.matmul(hs_c, ws_tile.t()) * inv_temp
                            log_ps = zs - logZ_s.unsqueeze(1)
                            ps = torch.exp(log_ps)

                            dz = torch.zeros_like(zs)

                            if ce_weight != 0.0 and tgt_c is not None:
                                in_tile = (tgt_c >= r0) & (tgt_c < r0 + rc) & valid_mask[n0:n1]
                                if in_tile.any():
                                    rows_hit = torch.nonzero(in_tile, as_tuple=False).squeeze(-1)
                                    cols_hit = (tgt_c[rows_hit] - r0).long()
                                    total_loss = total_loss - (ce_weight * scale_valid) * log_ps[rows_hit, cols_hit].sum()
                                dz_ce = ps.clone()
                                if in_tile.any():
                                    rows_hit = torch.nonzero(in_tile, as_tuple=False).squeeze(-1)
                                    cols_hit = (tgt_c[rows_hit] - r0).long()
                                    dz_ce[rows_hit, cols_hit] -= 1.0
                                dz = dz + (ce_weight * scale_valid * inv_temp) * dz_ce * vm_c.unsqueeze(1)

                            if need_teacher:
                                wt_tile = (
                                    ws_tile
                                    if (teacher_handle is student_handle and w_student_dense is None)
                                    else _dequant_tile(lib, teacher_handle, ptr_t, r0, rc, deq_dt, dev, stream_ptr)
                                )
                                log_pt = torch.matmul(ht_c, wt_tile.t()) * inv_temp - logZ_t.unsqueeze(1)
                                pt = torch.exp(log_pt)

                                if fwd_kl_weight != 0.0:
                                    kl_tile = (pt * (log_pt - log_ps)).sum(dim=1)
                                    total_loss = total_loss + (fwd_kl_weight * t2 * scale_valid) * (kl_tile * vm_c).sum()
                                    dz = dz + (fwd_kl_weight * t2 * scale_valid * inv_temp) * (ps - pt) * vm_c.unsqueeze(1)

                                if rev_kl_weight != 0.0:
                                    rkl_tile = (ps * (log_ps - log_pt)).sum(dim=1)
                                    total_loss = total_loss + (rev_kl_weight * t2 * scale_valid) * (rkl_tile * vm_c).sum()
                                    dz_rkl = ps * ((log_ps - log_pt) - rev_kl_row.unsqueeze(1))
                                    dz = dz + (rev_kl_weight * t2 * scale_valid * inv_temp) * dz_rkl * vm_c.unsqueeze(1)

                            dh_s[n0:n1] = dh_s[n0:n1] + torch.matmul(dz, ws_tile)
                            if dw_s is not None:
                                dw_s[r0 : r0 + rc] = dw_s[r0 : r0 + rc] + torch.matmul(dz.t(), hs_c)

        # Save dh_s and dw_s in acc_dtype (FP32/FP64) so grad_output loss scaling is applied BEFORE casting to FP16.
        ctx.save_for_backward(
            dh_s.reshape(h_student.shape),
            dw_s if dw_s is not None else torch.empty(0, dtype=acc_dtype, device=dev),
        )
        ctx.has_dw = need_dw
        ctx.h_dtype = orig_h_dtype
        ctx.w_dtype = orig_w_dtype
        return total_loss

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        dh_s, dw_s = ctx.saved_tensors
        g = grad_output.to(dh_s.dtype)
        grad_h = (dh_s * g).to(ctx.h_dtype) if ctx.needs_input_grad[0] else None
        grad_w = (dw_s * g).to(ctx.w_dtype) if (ctx.has_dw and ctx.needs_input_grad[1]) else None
        return grad_h, grad_w, None, None, None, None, None, None, None, None, None, None, None, None


class _null_ctx:
    def __enter__(self):
        return None

    def __exit__(self, exc_type, exc, tb):
        return False


def amp_chunked_head_loss(
    h_student: torch.Tensor,
    *,
    w_student_dense: Optional[torch.Tensor] = None,
    student_handle: Optional[AmpWeightHandle] = None,
    targets: Optional[torch.Tensor] = None,
    h_teacher: Optional[torch.Tensor] = None,
    teacher_handle: Optional[AmpWeightHandle] = None,
    ce_weight: float = 1.0,
    fwd_kl_weight: float = 0.0,
    rev_kl_weight: float = 0.0,
    temperature: float = 1.0,
    n_chunk: int = 512,
    m_tile: int = 2048,
    ignore_index: int = -100,
    lib: Optional[ctypes.CDLL] = None,
) -> torch.Tensor:
    """Two-pass memory-bounded vocabulary CE / Forward-KL / Reverse-KL loss."""
    prefer_cuda = h_student.device.type == "cuda"
    c_lib = lib if lib is not None else load_amp_train_lib(prefer_cuda=prefer_cuda)
    return AmpChunkedHeadLossFunction.apply(
        h_student,
        w_student_dense,
        targets,
        h_teacher,
        student_handle,
        teacher_handle,
        float(ce_weight),
        float(fwd_kl_weight),
        float(rev_kl_weight),
        float(temperature),
        int(n_chunk),
        int(m_tile),
        int(ignore_index),
        c_lib,
    )
