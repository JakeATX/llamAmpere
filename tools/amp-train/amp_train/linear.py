"""PyTorch autograd Function and nn.Module layers for direct frozen AI+ GGUF base + LoRA."""

from __future__ import annotations

import contextlib
import ctypes
import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.autograd.function import once_differentiable

from .ffi import (
    AmpDType,
    TORCH_TO_AMP_DTYPE,
    check_status,
    load_amp_train_lib,
    verify_cuda_version_compat,
)
from .gguf_loader import AmpWeightHandle

_FALLBACK_WORKSPACE_BYTES = 64 * 1024 * 1024  # 64 MiB
_FALLBACK_WORKSPACES: Dict[Tuple[torch.device, int], torch.Tensor] = {}


def _current_cuda_stream_ptr(device: torch.device) -> int:
    if device.type != "cuda":
        return 0
    return int(torch.cuda.current_stream(device).cuda_stream)


def _get_fallback_workspace(device: torch.device, stream_ptr: int) -> torch.Tensor:
    key = (device, stream_ptr)
    ws = _FALLBACK_WORKSPACES.get(key)
    if ws is None:
        ws = torch.empty(_FALLBACK_WORKSPACE_BYTES, dtype=torch.uint8, device=device)
        _FALLBACK_WORKSPACES[key] = ws
    return ws


@contextlib.contextmanager
def _resolve_base_ptr(handle: AmpWeightHandle, device: torch.device, stream_ptr: int):
    """Acquire frozen base tensor pointer (resident storage or managed streamed unit) + budgeted workspace."""
    if handle.is_managed:
        assert handle.manager is not None
        with handle.manager.use_unit(handle.unit_id, cuda_stream=stream_ptr) as unit_ptr:
            yield unit_ptr + handle.byte_offset_in_unit, handle.manager.get_workspace(stream_ptr)
    else:
        if handle.storage is None:
            raise RuntimeError(f"AmpWeightHandle '{handle.name}' has neither storage nor HybridOffloadManager")
        if handle.storage.device != device:
            raise RuntimeError(
                f"AmpWeightHandle '{handle.name}' is on {handle.storage.device}, expected {device}"
            )
        ws = handle.manager.get_workspace(stream_ptr) if handle.manager is not None else None
        yield int(handle.storage.data_ptr()), ws


def _run_base_forward(
    lib: ctypes.CDLL,
    handle: AmpWeightHandle,
    base_ptr: int,
    workspace: Optional[torch.Tensor],
    x_2d: torch.Tensor,
    slice_idx: int,
    tile_dtype: AmpDType,
    stream_ptr: int,
    cpu_tile_rows: int = 256,
) -> torch.Tensor:
    N, K = x_2d.shape
    M = handle.M
    if x_2d.device.type == "cuda":
        verify_cuda_version_compat(lib)
        x_c = x_2d.contiguous()
        y_c = torch.empty((N, M), dtype=x_c.dtype, device=x_c.device)
        if workspace is None:
            workspace = _get_fallback_workspace(x_c.device, stream_ptr)
        x_dt = TORCH_TO_AMP_DTYPE[x_c.dtype]
        check_status(
            lib,
            lib.amp_linear_forward_cuda(
                handle.ggml_type,
                base_ptr,
                handle.nbytes,
                K,
                M,
                slice_idx,
                x_c.data_ptr(),
                int(x_dt),
                N,
                y_c.data_ptr(),
                int(x_dt),
                int(tile_dtype),
                workspace.data_ptr(),
                workspace.numel(),
                stream_ptr,
            ),
        )
        return y_c

    # CPU path: F64 stays F64 for gradcheck; BF16/F16 upcast to F32 for exact CPU reference.
    orig_dtype = x_2d.dtype
    compute_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    x_c = x_2d.to(dtype=compute_dtype).contiguous()
    y_c = torch.empty((N, M), dtype=compute_dtype, device="cpu")
    dt = TORCH_TO_AMP_DTYPE[compute_dtype]
    check_status(
        lib,
        lib.amp_linear_forward_cpu(
            handle.ggml_type,
            base_ptr,
            handle.nbytes,
            K,
            M,
            slice_idx,
            x_c.data_ptr(),
            int(dt),
            N,
            y_c.data_ptr(),
            int(dt),
            cpu_tile_rows,
        ),
    )
    return y_c.to(dtype=orig_dtype)


def _run_base_backward_dx(
    lib: ctypes.CDLL,
    handle: AmpWeightHandle,
    base_ptr: int,
    workspace: Optional[torch.Tensor],
    dy_2d: torch.Tensor,
    slice_idx: int,
    tile_dtype: AmpDType,
    stream_ptr: int,
    cpu_tile_rows: int = 256,
) -> torch.Tensor:
    N, M = dy_2d.shape
    K = handle.K
    if dy_2d.device.type == "cuda":
        verify_cuda_version_compat(lib)
        dy_c = dy_2d.contiguous()
        dx_c = torch.empty((N, K), dtype=dy_c.dtype, device=dy_c.device)
        if workspace is None:
            workspace = _get_fallback_workspace(dy_c.device, stream_ptr)
        dt = TORCH_TO_AMP_DTYPE[dy_c.dtype]
        check_status(
            lib,
            lib.amp_linear_backward_dx_cuda(
                handle.ggml_type,
                base_ptr,
                handle.nbytes,
                K,
                M,
                slice_idx,
                dy_c.data_ptr(),
                int(dt),
                N,
                dx_c.data_ptr(),
                int(dt),
                int(tile_dtype),
                workspace.data_ptr(),
                workspace.numel(),
                stream_ptr,
            ),
        )
        return dx_c

    orig_dtype = dy_2d.dtype
    compute_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    dy_c = dy_2d.to(dtype=compute_dtype).contiguous()
    dx_c = torch.empty((N, K), dtype=compute_dtype, device="cpu")
    dt = TORCH_TO_AMP_DTYPE[compute_dtype]
    check_status(
        lib,
        lib.amp_linear_backward_dx_cpu(
            handle.ggml_type,
            base_ptr,
            handle.nbytes,
            K,
            M,
            slice_idx,
            dy_c.data_ptr(),
            int(dt),
            N,
            dx_c.data_ptr(),
            int(dt),
            cpu_tile_rows,
        ),
    )
    return dx_c.to(dtype=orig_dtype)


class AmpGGUFLoRAFunction(torch.autograd.Function):
    """
    On-the-fly tiled dequantized base linear + primal LoRA autograd function.

    - Acquires and releases offloaded unit inside forward() and backward() via try/finally.
    - Never saves dequantized weights or transient slot pointers in ctx.
    - Saves x only when LoRA is attached; skips base backward when not ctx.needs_input_grad[0].
    - Disables torch.autocast internally so LoRA accumulation stays exact in FP32/FP64.
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        lora_a: Optional[torch.Tensor],
        lora_b: Optional[torch.Tensor],
        bias: Optional[torch.Tensor],
        handle: AmpWeightHandle,
        slice_idx: int,
        lora_scale: float,
        tile_dtype: AmpDType,
        lib: ctypes.CDLL,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, handle.K)
        dev = x_2d.device
        stream_ptr = _current_cuda_stream_ptr(dev)

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            with _resolve_base_ptr(handle, dev, stream_ptr) as (base_ptr, ws):
                y_2d = _run_base_forward(lib, handle, base_ptr, ws, x_2d, slice_idx, tile_dtype, stream_ptr)

            has_lora = (lora_a is not None and lora_b is not None)
            if has_lora:
                acc_dt = torch.float64 if x_2d.dtype == torch.float64 else torch.float32
                h = torch.matmul(x_2d.to(acc_dt), lora_a.to(acc_dt).t())
                lora_out = torch.matmul(h, lora_b.to(acc_dt).t()) * lora_scale
                y_2d = y_2d + lora_out.to(y_2d.dtype)

            if bias is not None:
                y_2d = y_2d + bias.to(y_2d.dtype)

        if has_lora:
            ctx.save_for_backward(x_2d, lora_a, lora_b)
        else:
            ctx.save_for_backward(torch.empty(0, dtype=x_2d.dtype, device=dev), torch.empty(0), torch.empty(0))
        ctx.x_dtype = x_2d.dtype
        ctx.has_lora = has_lora
        ctx.has_bias = (bias is not None)
        ctx.orig_shape = orig_shape
        ctx.handle = handle
        ctx.slice_idx = slice_idx
        ctx.lora_scale = float(lora_scale)
        ctx.tile_dtype = tile_dtype
        ctx.lib = lib
        return y_2d.reshape(*orig_shape[:-1], handle.M)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        x_2d, lora_a_saved, lora_b_saved = ctx.saved_tensors
        need_dx, need_da, need_db, need_dbias = ctx.needs_input_grad[:4]
        dy_2d = grad_output.reshape(-1, ctx.handle.M)
        dev = dy_2d.device

        dx_out: Optional[torch.Tensor] = None
        grad_a: Optional[torch.Tensor] = None
        grad_b: Optional[torch.Tensor] = None
        grad_bias: Optional[torch.Tensor] = None

        acc_dt = torch.float64 if ctx.x_dtype == torch.float64 else torch.float32

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            if ctx.has_lora:
                s = ctx.lora_scale
                dy_acc = dy_2d.to(acc_dt)
                x_acc = x_2d.to(acc_dt)
                a_acc = lora_a_saved.to(acc_dt)
                b_acc = lora_b_saved.to(acc_dt)

                if need_db:
                    h_acc = torch.matmul(x_acc, a_acc.t())
                    grad_b = (torch.matmul(dy_acc.t(), h_acc) * s).to(lora_b_saved.dtype)

                if need_da or need_dx:
                    gh_acc = torch.matmul(dy_acc, b_acc) * s
                    if need_da:
                        grad_a = torch.matmul(gh_acc.t(), x_acc).to(lora_a_saved.dtype)
                    if need_dx:
                        dx_lora = torch.matmul(gh_acc, a_acc).to(ctx.x_dtype)
                else:
                    dx_lora = None
            else:
                dx_lora = None

            if need_dx:
                stream_ptr = _current_cuda_stream_ptr(dev)
                with _resolve_base_ptr(ctx.handle, dev, stream_ptr) as (base_ptr, ws):
                    dx_base = _run_base_backward_dx(
                        ctx.lib, ctx.handle, base_ptr, ws, dy_2d, ctx.slice_idx, ctx.tile_dtype, stream_ptr
                    )
                dx_2d = dx_base.to(ctx.x_dtype)
                if dx_lora is not None:
                    dx_2d = dx_2d + dx_lora
                dx_out = dx_2d.reshape(ctx.orig_shape)

            if ctx.has_bias and need_dbias:
                grad_bias = dy_2d.to(acc_dt).sum(dim=0).to(grad_output.dtype)

        return dx_out, grad_a, grad_b, grad_bias, None, None, None, None, None


class AmpGGUFLinear(nn.Module):
    """Frozen compressed AI+ / GGUF base 2D linear projection with optional trainable LoRA."""

    def __init__(
        self,
        weight_handle: AmpWeightHandle,
        lora_rank: int = 0,
        lora_alpha: float = 0.0,
        lora_dtype: torch.dtype = torch.float32,
        tile_dtype: Optional[AmpDType] = None,
        bias: Optional[torch.Tensor] = None,
        lib: Optional[ctypes.CDLL] = None,
    ):
        super().__init__()
        if weight_handle.n_slices != 1:
            raise ValueError(
                f"AmpGGUFLinear requires a 2D weight handle (got '{weight_handle.name}' with n_slices={weight_handle.n_slices}); "
                "use AmpGGUFMoELinear for 3D expert stacks."
            )
        self.weight_handle = weight_handle
        self.base_name = weight_handle.name
        self.in_features = weight_handle.K
        self.out_features = weight_handle.M
        self.lora_rank = int(lora_rank)
        self.lora_alpha = float(lora_alpha) if lora_rank > 0 else 0.0
        self._explicit_tile_dtype = tile_dtype
        self.tile_dtype = tile_dtype if tile_dtype is not None else weight_handle.default_tile_dtype
        prefer_cuda = (
            (weight_handle.storage is not None and weight_handle.storage.device.type == "cuda")
            or (weight_handle.manager is not None and weight_handle.manager.use_cuda)
        )
        self._lib = lib if lib is not None else load_amp_train_lib(prefer_cuda=prefer_cuda)

        dev = (
            weight_handle.manager.device
            if weight_handle.manager is not None
            else (weight_handle.storage.device if weight_handle.storage is not None else torch.device("cpu"))
        )

        if self.lora_rank > 0:
            self.lora_a = nn.Parameter(torch.empty((self.lora_rank, self.in_features), dtype=lora_dtype, device=dev))
            self.lora_b = nn.Parameter(torch.zeros((self.out_features, self.lora_rank), dtype=lora_dtype, device=dev))
            nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        else:
            self.register_parameter("lora_a", None)
            self.register_parameter("lora_b", None)

        if bias is not None:
            self.bias = nn.Parameter(bias.to(device=dev), requires_grad=False)
        else:
            self.register_parameter("bias", None)

    @property
    def lora_scale(self) -> float:
        if self.lora_rank <= 0:
            return 0.0
        return (self.lora_alpha / float(self.lora_rank)) if self.lora_alpha != 0.0 else 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        eff_tile = self._explicit_tile_dtype if self._explicit_tile_dtype is not None else self.weight_handle.default_tile_dtype
        return AmpGGUFLoRAFunction.apply(
            x,
            self.lora_a,
            self.lora_b,
            self.bias,
            self.weight_handle,
            0,
            self.lora_scale,
            eff_tile,
            self._lib,
        )


class AmpGGUFMoELinear(nn.Module):
    """
    Frozen 3D compressed AI+ / GGUF MoE expert stack [K, M, E] with sparse active-expert dispatch
    and optional 3D expert LoRA adapters (A: [E, r, K], B: [E, M, r], matching llama-adapter.cpp).
    """

    def __init__(
        self,
        weight_handle: AmpWeightHandle,
        lora_rank: int = 0,
        lora_alpha: float = 0.0,
        lora_dtype: torch.dtype = torch.float32,
        tile_dtype: Optional[AmpDType] = None,
        lib: Optional[ctypes.CDLL] = None,
    ):
        super().__init__()
        if weight_handle.n_slices < 1:
            raise ValueError("AmpGGUFMoELinear requires a 3D weight handle with n_slices >= 1")
        self.weight_handle = weight_handle
        self.base_name = weight_handle.name
        self.in_features = weight_handle.K
        self.out_features = weight_handle.M
        self.num_experts = weight_handle.n_slices
        self.lora_rank = int(lora_rank)
        self.lora_alpha = float(lora_alpha) if lora_rank > 0 else 0.0
        self._explicit_tile_dtype = tile_dtype
        self.tile_dtype = tile_dtype if tile_dtype is not None else weight_handle.default_tile_dtype
        prefer_cuda = (
            (weight_handle.storage is not None and weight_handle.storage.device.type == "cuda")
            or (weight_handle.manager is not None and weight_handle.manager.use_cuda)
        )
        self._lib = lib if lib is not None else load_amp_train_lib(prefer_cuda=prefer_cuda)
        dev = (
            weight_handle.manager.device
            if weight_handle.manager is not None
            else (weight_handle.storage.device if weight_handle.storage is not None else torch.device("cpu"))
        )

        if self.lora_rank > 0:
            self.lora_a = nn.Parameter(
                torch.empty((self.num_experts, self.lora_rank, self.in_features), dtype=lora_dtype, device=dev)
            )
            self.lora_b = nn.Parameter(
                torch.zeros((self.num_experts, self.out_features, self.lora_rank), dtype=lora_dtype, device=dev)
            )
            for e in range(self.num_experts):
                nn.init.kaiming_uniform_(self.lora_a[e], a=math.sqrt(5))
        else:
            self.register_parameter("lora_a", None)
            self.register_parameter("lora_b", None)

    @property
    def lora_scale(self) -> float:
        if self.lora_rank <= 0:
            return 0.0
        return (self.lora_alpha / float(self.lora_rank)) if self.lora_alpha != 0.0 else 1.0

    def forward(
        self,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        N, top_k = topk_ids.shape
        per_route_x = (x.dim() == 3)
        if not per_route_x and x.shape != (N, self.in_features):
            raise ValueError(f"Expected x shape ({N}, {self.in_features}), got {tuple(x.shape)}")
        if per_route_x and x.shape != (N, top_k, self.in_features):
            raise ValueError(f"Expected per-route x shape ({N}, {top_k}, {self.in_features}), got {tuple(x.shape)}")

        flat_ids = topk_ids.reshape(-1)
        unique_experts = torch.unique(flat_ids, sorted=True).tolist()
        x_routes = (
            x.reshape(N * top_k, self.in_features)
            if per_route_x
            else x.unsqueeze(1).expand(N, top_k, self.in_features).reshape(N * top_k, self.in_features)
        )

        # Collect active-expert slices and scatter once (avoids O(E) full-tensor copies).
        # Unbind LoRA parameters once so autograd avoids O(E) full [E, r, K] zero-filled slices.
        la_slices = self.lora_a.unbind(0) if self.lora_a is not None else None
        lb_slices = self.lora_b.unbind(0) if self.lora_b is not None else None
        idx_parts: List[torch.Tensor] = []
        y_parts: List[torch.Tensor] = []
        eff_tile = self._explicit_tile_dtype if self._explicit_tile_dtype is not None else self.weight_handle.default_tile_dtype
        for eid in unique_experts:
            eid_i = int(eid)
            if eid_i < 0 or eid_i >= self.num_experts:
                raise IndexError(f"Expert id {eid_i} out of range [0, {self.num_experts})")
            idx = torch.nonzero(flat_ids == eid_i, as_tuple=False).squeeze(-1)
            x_e = x_routes.index_select(0, idx)
            la_e = la_slices[eid_i] if la_slices is not None else None
            lb_e = lb_slices[eid_i] if lb_slices is not None else None
            y_e = AmpGGUFLoRAFunction.apply(
                x_e,
                la_e,
                lb_e,
                None,
                self.weight_handle,
                eid_i,
                self.lora_scale,
                eff_tile,
                self._lib,
            )
            idx_parts.append(idx)
            y_parts.append(y_e)

        out_routes = torch.zeros((N * top_k, self.out_features), dtype=x.dtype, device=x.device)
        if idx_parts:
            all_idx = torch.cat(idx_parts, dim=0)
            all_y = torch.cat(y_parts, dim=0)
            out_routes = out_routes.index_copy(0, all_idx, all_y)

        out_3d = out_routes.reshape(N, top_k, self.out_features)
        if topk_weights is not None:
            return (out_3d * topk_weights.unsqueeze(-1).to(out_3d.dtype)).sum(dim=1)
        return out_3d


class AmpGGUFEmbedding(nn.Module):
    """
    Frozen quantized token_embd.weight lookup (gathers only unique rows per batch,
    dequantizing slab/row slices in FP32 to avoid double rounding, with optional flipped LoRA).
    """

    def __init__(
        self,
        weight_handle: AmpWeightHandle,
        lora_rank: int = 0,
        lora_alpha: float = 0.0,
        lora_dtype: torch.dtype = torch.float32,
        out_dtype: torch.dtype = torch.float32,
        lib: Optional[ctypes.CDLL] = None,
    ):
        super().__init__()
        if weight_handle.n_slices != 1:
            raise ValueError(f"AmpGGUFEmbedding requires a 2D weight handle (got n_slices={weight_handle.n_slices})")
        self.weight_handle = weight_handle
        self.base_name = weight_handle.name
        self.embedding_dim = weight_handle.K
        self.num_embeddings = weight_handle.M
        self.lora_rank = int(lora_rank)
        self.lora_alpha = float(lora_alpha) if lora_rank > 0 else 0.0
        self.out_dtype = out_dtype
        prefer_cuda = (
            (weight_handle.storage is not None and weight_handle.storage.device.type == "cuda")
            or (weight_handle.manager is not None and weight_handle.manager.use_cuda)
        )
        self._lib = lib if lib is not None else load_amp_train_lib(prefer_cuda=prefer_cuda)
        dev = (
            weight_handle.manager.device
            if weight_handle.manager is not None
            else (weight_handle.storage.device if weight_handle.storage is not None else torch.device("cpu"))
        )

        # llama-adapter.cpp flipped convention for token_embd.weight:
        # lora_a: PyTorch [V, r] -> ggml ne=[r, V]; lora_b: PyTorch [D, r] -> ggml ne=[r, D]
        if self.lora_rank > 0:
            self.lora_a = nn.Parameter(torch.zeros((self.num_embeddings, self.lora_rank), dtype=lora_dtype, device=dev))
            self.lora_b = nn.Parameter(torch.empty((self.embedding_dim, self.lora_rank), dtype=lora_dtype, device=dev))
            nn.init.kaiming_uniform_(self.lora_b, a=math.sqrt(5))
        else:
            self.register_parameter("lora_a", None)
            self.register_parameter("lora_b", None)

    @property
    def lora_scale(self) -> float:
        if self.lora_rank <= 0:
            return 0.0
        return (self.lora_alpha / float(self.lora_rank)) if self.lora_alpha != 0.0 else 1.0

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        orig_shape = input_ids.shape
        flat_ids = input_ids.reshape(-1)
        dev = (
            self.weight_handle.manager.device
            if self.weight_handle.manager is not None
            else (self.weight_handle.storage.device if self.weight_handle.storage is not None else flat_ids.device)
        )
        flat_ids_dev = flat_ids.to(device=dev, dtype=torch.long)

        # Dequantize only unique slabs/rows touched by input_ids in FP32 to avoid double rounding on unrotate.
        uniq_ids, inv_idx = torch.unique(flat_ids_dev, return_inverse=True)
        slab_r = max(1, self.weight_handle.slab_rows)
        uniq_slabs = torch.unique(uniq_ids // slab_r).tolist()

        stream_ptr = _current_cuda_stream_ptr(dev)
        slab_map: dict[int, torch.Tensor] = {}

        with _resolve_base_ptr(self.weight_handle, dev, stream_ptr) as (base_ptr, _ws):
            for s in uniq_slabs:
                r0 = int(s) * slab_r
                rc = min(slab_r, self.num_embeddings - r0)
                buf = torch.empty((rc, self.embedding_dim), dtype=torch.float32, device=dev)
                if dev.type == "cuda":
                    verify_cuda_version_compat(self._lib)
                    check_status(
                        self._lib,
                        self._lib.amp_dequant_rows_cuda(
                            self.weight_handle.ggml_type,
                            base_ptr,
                            self.weight_handle.nbytes,
                            self.embedding_dim,
                            self.num_embeddings,
                            0,
                            r0,
                            rc,
                            1,
                            int(AmpDType.F32),
                            buf.data_ptr(),
                            stream_ptr,
                        ),
                    )
                else:
                    check_status(
                        self._lib,
                        self._lib.amp_dequant_rows_cpu(
                            self.weight_handle.ggml_type,
                            base_ptr,
                            self.weight_handle.nbytes,
                            self.embedding_dim,
                            self.num_embeddings,
                            0,
                            r0,
                            rc,
                            1,
                            int(AmpDType.F32),
                            buf.data_ptr(),
                        ),
                    )
                slab_map[int(s)] = buf

        uniq_rows = torch.empty((uniq_ids.numel(), self.embedding_dim), dtype=torch.float32, device=dev)
        for idx_u, tok in enumerate(uniq_ids.tolist()):
            s = int(tok) // slab_r
            rem = int(tok) % slab_r
            uniq_rows[idx_u] = slab_map[s][rem]

        out = uniq_rows.index_select(0, inv_idx).to(self.out_dtype)

        if self.lora_a is not None and self.lora_b is not None:
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                a_rows = self.lora_a.index_select(0, flat_ids_dev).float()
                delta = torch.matmul(a_rows, self.lora_b.float().t()) * self.lora_scale
                out = out + delta.to(out.dtype)

        return out.reshape(*orig_shape, self.embedding_dim)
