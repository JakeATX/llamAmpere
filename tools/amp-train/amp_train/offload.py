"""VRAM-budgeted hybrid RAM/VRAM offload planner & race-free double-buffered streamer."""

from __future__ import annotations

import collections
import contextlib
import ctypes
from dataclasses import dataclass
from typing import Deque, Dict, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from .ffi import AmpOffloadPlanC, check_status, load_amp_train_lib, verify_cuda_version_compat
from .gguf_loader import AmpGGUFFile, AmpWeightHandle


def _align256(n: int) -> int:
    return (n + 255) & ~255


@dataclass(frozen=True)
class OffloadPlan:
    total_base_bytes: int
    resident_base_bytes: int
    offloaded_base_bytes: int
    double_buffer_bytes: int
    max_offloaded_unit_bytes: int
    peak_vram_bytes: int
    n_resident_units: int
    n_offloaded_units: int
    fits_budget: bool
    is_resident: Tuple[bool, ...]


def plan_hybrid_offload(
    unit_bytes: Sequence[int],
    vram_budget_gb: float,
    fixed_resident_bytes: int = 0,
    non_base_vram_bytes: int = 0,
    unit_priority: Optional[Sequence[int]] = None,
    lib: Optional[ctypes.CDLL] = None,
) -> OffloadPlan:
    """Deterministic VRAM-budgeted placement plan (exact match to amp_offload_plan C API)."""
    c_lib = lib if lib is not None else load_amp_train_lib(prefer_cuda=False)
    n = len(unit_bytes)
    ub_arr = (ctypes.c_uint64 * max(1, n))(*unit_bytes) if n > 0 else (ctypes.c_uint64 * 1)(0)
    if unit_priority is not None:
        if len(unit_priority) != n:
            raise ValueError("unit_priority length must match unit_bytes")
        pr_arr = (ctypes.c_int32 * max(1, n))(*unit_priority)
    else:
        pr_arr = None
    res_arr = (ctypes.c_int32 * max(1, n))()
    plan_c = AmpOffloadPlanC()
    budget_bytes = int(vram_budget_gb * (1024 ** 3))
    check_status(
        c_lib,
        c_lib.amp_offload_plan(
            ub_arr,
            pr_arr,
            n,
            int(fixed_resident_bytes),
            int(non_base_vram_bytes),
            budget_bytes,
            ctypes.byref(plan_c),
            res_arr,
        ),
    )
    return OffloadPlan(
        total_base_bytes=int(plan_c.total_base_bytes),
        resident_base_bytes=int(plan_c.resident_base_bytes),
        offloaded_base_bytes=int(plan_c.offloaded_base_bytes),
        double_buffer_bytes=int(plan_c.double_buffer_bytes),
        max_offloaded_unit_bytes=int(plan_c.max_offloaded_unit_bytes),
        peak_vram_bytes=int(plan_c.peak_vram_bytes),
        n_resident_units=int(plan_c.n_resident_units),
        n_offloaded_units=int(plan_c.n_offloaded_units),
        fits_budget=bool(plan_c.fits_budget),
        is_resident=tuple(bool(res_arr[i]) for i in range(n)),
    )


class _BackwardPrefetchBoundary(torch.autograd.Function):
    """Lightweight autograd boundary issuing reverse-order prefetch hints during backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, manager: "HybridOffloadManager", cur_unit_id: int, prev_unit_id: int) -> torch.Tensor:
        ctx.manager = manager
        ctx.cur_unit_id = cur_unit_id
        ctx.prev_unit_id = prev_unit_id
        return x

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        ctx.manager._in_backward = True
        if ctx.cur_unit_id >= 0:
            ctx.manager.prefetch_hint(ctx.cur_unit_id)
        if ctx.prev_unit_id >= 0:
            ctx.manager.prefetch_hint(ctx.prev_unit_id)
        return grad_out, None, None, None


class HybridOffloadManager:
    """
    VRAM-budgeted hybrid RAM/VRAM layer residency & race-free async double-buffered streamer.

    PyTorch allocates all resident buffers, staging slots, and per-stream tiled workspaces
    as torch.uint8 tensors. libamp_train manages only CUDA events, copy_stream, and slot
    refcounts/generations.
    """

    def __init__(
        self,
        gguf_file: AmpGGUFFile,
        unit_tensor_names: Sequence[Sequence[str]],
        vram_budget_gb: float = 20.0,
        non_base_vram_bytes: int = 0,
        fixed_resident_tensor_names: Sequence[str] = (),
        unit_priority: Optional[Sequence[int]] = None,
        device: str | torch.device = "cpu",
        workspace_mb: int = 64,
        host_reserve_gb: float = 4.0,
        poison_on_evict: bool = False,
        enable_trace: bool = False,
        trace_maxlen: int = 4096,
        lib: Optional[ctypes.CDLL] = None,
    ):
        self.device = torch.device(device)
        self.use_cuda = self.device.type == "cuda"
        if self.use_cuda and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.lib = lib if lib is not None else load_amp_train_lib(prefer_cuda=self.use_cuda)
        if self.use_cuda:
            verify_cuda_version_compat(self.lib)

        # Pack each unit with 256-byte aligned offsets per tensor.
        self._unit_layouts: List[Tuple[int, Dict[str, int]]] = []
        unit_byte_sizes: List[int] = []
        for names in unit_tensor_names:
            off = 0
            offsets: Dict[str, int] = {}
            for name in names:
                spec = gguf_file.tensors[name]
                offsets[name] = off
                off = _align256(off + spec.nbytes)
            self._unit_layouts.append((off, offsets))
            unit_byte_sizes.append(off)

        fixed_bytes = sum(_align256(gguf_file.tensors[n].nbytes) for n in fixed_resident_tensor_names)
        self._workspace_bytes = int(workspace_mb) * 1024 * 1024
        self.plan = plan_hybrid_offload(
            unit_bytes=unit_byte_sizes,
            vram_budget_gb=vram_budget_gb,
            fixed_resident_bytes=fixed_bytes,
            non_base_vram_bytes=non_base_vram_bytes + self._workspace_bytes,
            unit_priority=unit_priority,
            lib=self.lib,
        )
        if not self.plan.fits_budget:
            raise MemoryError(
                f"Model + non-base VRAM ({self.plan.peak_vram_bytes / 1024**3:.2f} GiB) exceeds "
                f"vram_budget_gb={vram_budget_gb:.2f} GiB even after offloading all {len(unit_byte_sizes)} units."
            )

        # Allocate PyTorch-owned default-stream tiled workspace (additional streams allocated per stream_ptr).
        default_stream = int(torch.cuda.current_stream(self.device).cuda_stream) if self.use_cuda else 0
        self.workspace: torch.Tensor = torch.empty(self._workspace_bytes, dtype=torch.uint8, device=self.device)
        self._workspaces_by_stream: Dict[int, torch.Tensor] = {default_stream: self.workspace}

        # Allocate PyTorch-owned fixed resident tensors (still linked to this manager for budgeted workspace reuse!).
        self._fixed_tensors: Dict[str, torch.Tensor] = {}
        self.handles: Dict[str, AmpWeightHandle] = {}
        for name in fixed_resident_tensor_names:
            spec = gguf_file.tensors[name]
            buf = gguf_file.load_tensor_bytes(name, device=self.device)
            self._fixed_tensors[name] = buf
            self.handles[name] = AmpWeightHandle(
                name=spec.name,
                ggml_type=spec.ggml_type,
                K=spec.in_features,
                M=spec.out_features,
                n_slices=spec.n_slices,
                nbytes=spec.nbytes,
                is_ai_plus=spec.is_ai_plus,
                rot_block=spec.rot_block,
                slab_rows=spec.slab_rows,
                default_tile_dtype=spec.default_tile_dtype,
                storage=buf,
                manager=self,
                unit_id=-1,
            )

        # Create C streamer handle (2 slots if any offloaded units, else 0 slots).
        n_units = len(unit_tensor_names)
        n_slots = 2 if self.plan.n_offloaded_units > 0 else 0
        dev_idx = self.device.index if (self.use_cuda and self.device.index is not None) else 0
        sh = ctypes.c_void_p()
        check_status(
            self.lib,
            self.lib.amp_streamer_create(
                n_units, n_slots, 1 if self.use_cuda else 0, dev_idx, 1 if poison_on_evict else 0, ctypes.byref(sh)
            ),
        )
        self._streamer = sh

        # Allocate PyTorch-owned 256-byte-aligned staging slots (keep raw tensors alive!).
        self._slot_tensors: List[torch.Tensor] = []
        self._slot_views: List[torch.Tensor] = []
        slot_cap = self.plan.max_offloaded_unit_bytes
        for sidx in range(n_slots):
            raw = torch.empty(slot_cap + 256, dtype=torch.uint8, device=self.device)
            rem = raw.data_ptr() & 255
            pad = (256 - rem) & 255
            aligned = raw.narrow(0, pad, slot_cap)
            self._slot_tensors.append(raw)
            self._slot_views.append(aligned)
            check_status(
                self.lib,
                self.lib.amp_streamer_register_slot(self._streamer, sidx, aligned.data_ptr(), slot_cap),
            )
        # Ensure any recycled PyTorch allocator blocks backing staging slots are idle before first copy_stream write.
        if self.use_cuda and n_slots > 0:
            torch.cuda.current_stream(self.device).synchronize()

        # Host pinned RAM guard: check MemAvailable + cgroup limit minus reserve before pinning per unit.
        host_reserve_bytes = int(host_reserve_gb * (1024 ** 3))
        avail_c = ctypes.c_uint64(0)
        avail_ok = self.lib.amp_host_mem_available_bytes(ctypes.byref(avail_c)) == 0
        remaining_pinnable = max(0, int(avail_c.value) - host_reserve_bytes) if avail_ok else 0

        self._resident_units: Dict[int, torch.Tensor] = {}
        self._host_units: Dict[int, torch.Tensor] = {}
        self.pinned_units: int = 0
        self.pageable_units: int = 0
        self._enable_trace: bool = bool(enable_trace)
        self.trace: Deque[Tuple[str, int]] = collections.deque(maxlen=max(1, int(trace_maxlen)))
        self._in_backward: bool = False

        for uid, (total_b, offsets) in enumerate(self._unit_layouts):
            is_res = self.plan.is_resident[uid]
            if is_res:
                host_stage = torch.empty(total_b, dtype=torch.uint8)
                for name, off in offsets.items():
                    gguf_file.copy_tensor_into(name, host_stage, off)
                dev_buf = host_stage.to(self.device) if self.use_cuda else host_stage
                self._resident_units[uid] = dev_buf
                check_status(
                    self.lib,
                    self.lib.amp_streamer_register_unit(self._streamer, uid, 1, dev_buf.data_ptr(), 0, total_b),
                )
            else:
                want_pin = self.use_cuda and (total_b <= remaining_pinnable)
                if want_pin:
                    try:
                        host_buf = torch.empty(total_b, dtype=torch.uint8, pin_memory=True)
                        remaining_pinnable -= total_b
                        self.pinned_units += 1
                    except RuntimeError:
                        host_buf = torch.empty(total_b, dtype=torch.uint8)
                        self.pageable_units += 1
                else:
                    host_buf = torch.empty(total_b, dtype=torch.uint8)
                    self.pageable_units += 1
                for name, off in offsets.items():
                    gguf_file.copy_tensor_into(name, host_buf, off)
                self._host_units[uid] = host_buf
                check_status(
                    self.lib,
                    self.lib.amp_streamer_register_unit(self._streamer, uid, 0, 0, host_buf.data_ptr(), total_b),
                )

            for name, off in offsets.items():
                spec = gguf_file.tensors[name]
                self.handles[name] = AmpWeightHandle(
                    name=spec.name,
                    ggml_type=spec.ggml_type,
                    K=spec.in_features,
                    M=spec.out_features,
                    n_slices=spec.n_slices,
                    nbytes=spec.nbytes,
                    is_ai_plus=spec.is_ai_plus,
                    rot_block=spec.rot_block,
                    slab_rows=spec.slab_rows,
                    default_tile_dtype=spec.default_tile_dtype,
                    manager=self,
                    unit_id=uid,
                    byte_offset_in_unit=off,
                )

    def get_workspace(self, cuda_stream: int = 0) -> torch.Tensor:
        """Return a dedicated PyTorch-owned workspace tensor for the given CUDA stream."""
        ws = self._workspaces_by_stream.get(cuda_stream)
        if ws is None:
            ws = torch.empty(self._workspace_bytes, dtype=torch.uint8, device=self.device)
            self._workspaces_by_stream[cuda_stream] = ws
        return ws

    def stats(self) -> Tuple[int, int]:
        """Return (copies_issued, cache_hits) from the underlying C streamer."""
        copies = ctypes.c_uint64(0)
        hits = ctypes.c_uint64(0)
        check_status(self.lib, self.lib.amp_streamer_get_stats(self._streamer, ctypes.byref(copies), ctypes.byref(hits)))
        return int(copies.value), int(hits.value)

    def prefetch_hint(self, unit_id: int) -> None:
        if 0 <= unit_id < len(self._unit_layouts):
            if self._enable_trace:
                self.trace.append(("prefetch", unit_id))
            check_status(self.lib, self.lib.amp_streamer_prefetch_hint(self._streamer, unit_id))

    @contextlib.contextmanager
    def use_unit(self, unit_id: int, cuda_stream: int = 0) -> Iterator[int]:
        """Acquire unit device pointer with guaranteed refcount release in finally."""
        dev_ptr = ctypes.c_void_p()
        slot_idx = ctypes.c_int32(-1)
        gen = ctypes.c_uint64(0)
        if self._enable_trace:
            self.trace.append(("acquire", unit_id))
        check_status(
            self.lib,
            self.lib.amp_streamer_acquire(
                self._streamer, unit_id, cuda_stream, ctypes.byref(dev_ptr), ctypes.byref(slot_idx), ctypes.byref(gen)
            ),
        )
        try:
            yield int(dev_ptr.value)
        finally:
            if self._enable_trace:
                self.trace.append(("release", unit_id))
            check_status(
                self.lib,
                self.lib.amp_streamer_release(self._streamer, int(slot_idx.value), int(gen.value), cuda_stream),
            )

    def attach_prefetch_hooks(self, layers: Sequence[nn.Module], layer_unit_ids: Sequence[int]) -> List[torch.utils.hooks.RemovableHandle]:
        """
        Attach direction-aware non-binding prefetch hints to a sequence of layers.

        - Forward pass: pre-hook on layer 0 resets direction to forward and touches unit 0;
          each layer's post-hook (after unit i finishes) prefetches the next offloaded unit (i+1),
          avoiding premature eviction of unit i+1 before it is consumed.
        - Backward pass: _BackwardPrefetchBoundary switches direction to backward so checkpoint
          recomputation never issues stale forward (L+1) hints, and prefetches previous unit (L-1).
        """
        if len(layers) != len(layer_unit_ids):
            raise ValueError("layers and layer_unit_ids must have equal length")
        hooks: List[torch.utils.hooks.RemovableHandle] = []
        n = len(layers)
        for i, layer in enumerate(layers):
            cur_u = layer_unit_ids[i]
            next_fwd = layer_unit_ids[i + 1] if (i + 1) < n else -1
            prev_bwd = layer_unit_ids[i - 1] if i > 0 else -1

            def _pre_hook(_mod, _inp, idx=i, cu=cur_u):
                if idx == 0:
                    # Reset direction at layer 0 entry (new training step or final layer-0 recompute).
                    self._in_backward = False
                    self.prefetch_hint(cu)
                elif not self._in_backward:
                    # Touch current unit so its LRU rank is refreshed before use.
                    self.prefetch_hint(cu)

            def _post_hook(_mod, _inp, out, idx=i, cu=cur_u, nxt=next_fwd, prv=prev_bwd):
                if not self._in_backward and nxt >= 0:
                    self.prefetch_hint(nxt)
                if isinstance(out, torch.Tensor) and out.requires_grad:
                    return _BackwardPrefetchBoundary.apply(out, self, cu, prv)
                if isinstance(out, tuple) and len(out) > 0 and isinstance(out[0], torch.Tensor) and out[0].requires_grad:
                    return (_BackwardPrefetchBoundary.apply(out[0], self, cu, prv),) + out[1:]
                return out

            hooks.append(layer.register_forward_pre_hook(_pre_hook))
            hooks.append(layer.register_forward_hook(_post_hook))
        return hooks

    def reset_direction(self) -> None:
        self._in_backward = False

    def close(self) -> None:
        if getattr(self, "_streamer", None):
            self.lib.amp_streamer_destroy(self._streamer)
            self._streamer = None

    def __del__(self) -> None:
        self.close()
