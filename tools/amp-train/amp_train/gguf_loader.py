"""Direct read-only AI+ GGUF loader and compressed weight handles (zero 16-bit full copy)."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, TYPE_CHECKING

import torch

from .ffi import AmpDType, AmpTensorInfoC, check_status, load_amp_train_lib

if TYPE_CHECKING:
    from .offload import HybridOffloadManager


@dataclass(frozen=True)
class AmpTensorSpec:
    index: int
    name: str
    ggml_type: int
    type_name: str
    n_dims: int
    ne: tuple[int, int, int, int]
    offset_bytes: int
    nbytes: int
    is_ai_plus: bool
    rot_block: int
    slab_rows: int
    default_tile_dtype: AmpDType

    @property
    def in_features(self) -> int:
        return self.ne[0]

    @property
    def out_features(self) -> int:
        return self.ne[1]

    @property
    def n_slices(self) -> int:
        return max(1, self.ne[2] * self.ne[3])


@dataclass
class AmpWeightHandle:
    """Descriptor for one frozen compressed base tensor (resident or hybrid-streamed)."""

    name: str
    ggml_type: int
    K: int
    M: int
    n_slices: int
    nbytes: int
    is_ai_plus: bool
    rot_block: int
    slab_rows: int
    default_tile_dtype: AmpDType
    # Direct backing tensor (when standalone or permanently resident without HybridOffloadManager):
    storage: Optional[torch.Tensor] = None
    # Managed hybrid offload coordinates (when bound to HybridOffloadManager):
    manager: Optional["HybridOffloadManager"] = None
    unit_id: int = -1
    byte_offset_in_unit: int = 0
    slice_nbytes: int = 0

    def __post_init__(self) -> None:
        if self.slice_nbytes == 0 and self.n_slices > 0:
            self.slice_nbytes = self.nbytes // self.n_slices

    @property
    def is_managed(self) -> bool:
        return self.manager is not None and self.unit_id >= 0


class AmpGGUFFile:
    """Read-only mmap reader over any llamAmpere AI+ or standard GGUF file."""

    def __init__(self, path: str | Path, lib: Optional[ctypes.CDLL] = None):
        self.path = Path(path)
        self.lib = lib if lib is not None else load_amp_train_lib(prefer_cuda=False)
        h = ctypes.c_void_p()
        st = self.lib.amp_gguf_open(str(self.path).encode("utf-8"), ctypes.byref(h))
        check_status(self.lib, st)
        self._handle = h

        arch_b = self.lib.amp_gguf_arch(self._handle)
        self.arch: str = arch_b.decode("utf-8", errors="replace") if arch_b else ""

        self.tensors: Dict[str, AmpTensorSpec] = {}
        n_t = int(self.lib.amp_gguf_n_tensors(self._handle))
        info = AmpTensorInfoC()
        for i in range(n_t):
            check_status(self.lib, self.lib.amp_gguf_tensor_info(self._handle, i, ctypes.byref(info)))
            name = info.name.decode("utf-8")
            tname_b = self.lib.amp_type_name(info.ggml_type)
            spec = AmpTensorSpec(
                index=i,
                name=name,
                ggml_type=int(info.ggml_type),
                type_name=tname_b.decode("utf-8") if tname_b else "UNKNOWN",
                n_dims=int(info.n_dims),
                ne=(int(info.ne[0]), int(info.ne[1]), int(info.ne[2]), int(info.ne[3])),
                offset_bytes=int(info.offset_bytes),
                nbytes=int(info.nbytes),
                is_ai_plus=bool(info.is_ai_plus),
                rot_block=int(info.rot_block),
                slab_rows=int(info.slab_rows),
                default_tile_dtype=AmpDType(int(info.default_tile_dtype)),
            )
            self.tensors[name] = spec

    @property
    def is_tied_embeddings(self) -> bool:
        """True when output.weight is absent while token_embd.weight exists."""
        return ("token_embd.weight" in self.tensors) and ("output.weight" not in self.tensors)

    def has_kv(self, key: str) -> bool:
        return bool(self.lib.amp_gguf_has_kv(self._handle, key.encode("utf-8")))

    def kv_str(self, key: str) -> str:
        out = ctypes.c_char_p()
        check_status(self.lib, self.lib.amp_gguf_kv_str(self._handle, key.encode("utf-8"), ctypes.byref(out)))
        return out.value.decode("utf-8") if out.value else ""

    def kv_u32(self, key: str) -> int:
        out = ctypes.c_uint32()
        check_status(self.lib, self.lib.amp_gguf_kv_u32(self._handle, key.encode("utf-8"), ctypes.byref(out)))
        return int(out.value)

    def kv_i64(self, key: str) -> int:
        out = ctypes.c_int64()
        check_status(self.lib, self.lib.amp_gguf_kv_i64(self._handle, key.encode("utf-8"), ctypes.byref(out)))
        return int(out.value)

    def kv_f32(self, key: str) -> float:
        out = ctypes.c_float()
        check_status(self.lib, self.lib.amp_gguf_kv_f32(self._handle, key.encode("utf-8"), ctypes.byref(out)))
        return float(out.value)

    def copy_tensor_into(self, name: str, dst: torch.Tensor, byte_offset: int = 0) -> None:
        """Copy raw compressed bytes of tensor `name` into a host uint8 tensor at `byte_offset`."""
        spec = self.tensors[name]
        if dst.device.type != "cpu" or dst.dtype != torch.uint8 or not dst.is_contiguous():
            raise ValueError("dst must be a contiguous CPU torch.uint8 tensor")
        if byte_offset < 0 or byte_offset + spec.nbytes > dst.numel():
            raise ValueError(f"dst slice [{byte_offset}:{byte_offset + spec.nbytes}) out of bounds ({dst.numel()})")
        dst_ptr = dst.data_ptr() + byte_offset
        check_status(self.lib, self.lib.amp_gguf_copy_tensor_bytes(self._handle, spec.index, dst_ptr, spec.nbytes))

    def load_tensor_bytes(self, name: str, device: str | torch.device = "cpu", pin_memory: bool = False) -> torch.Tensor:
        """Load raw compressed tensor bytes into a torch.uint8 buffer (CPU or GPU)."""
        spec = self.tensors[name]
        host = torch.empty(spec.nbytes, dtype=torch.uint8, pin_memory=pin_memory)
        self.copy_tensor_into(name, host, 0)
        dev = torch.device(device)
        if dev.type == "cuda":
            return host.to(dev, non_blocking=pin_memory)
        return host

    def make_weight_handle(self, name: str, device: str | torch.device = "cpu") -> AmpWeightHandle:
        """Create a standalone compressed AmpWeightHandle for one GGUF tensor."""
        spec = self.tensors[name]
        raw = self.load_tensor_bytes(name, device=device)
        return AmpWeightHandle(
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
            storage=raw,
        )

    def dequantize_tensor_cpu(self, name: str, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Dequantize a small 1D/2D tensor (e.g. norm or router) directly on CPU."""
        spec = self.tensors[name]
        if spec.n_dims > 2 or spec.n_slices > 1:
            raise ValueError(f"dequantize_tensor_cpu supports only 1D/2D tensors (got '{name}' with n_dims={spec.n_dims}, n_slices={spec.n_slices})")
        raw = self.load_tensor_bytes(name, device="cpu")
        if spec.n_dims == 1:
            if spec.ggml_type == 0:  # F32
                t = torch.frombuffer(raw.numpy(), dtype=torch.float32).clone()
                return t.to(dtype)
            out = torch.empty(spec.ne[0], dtype=torch.float32)
            check_status(
                self.lib,
                self.lib.amp_dequant_rows_cpu(
                    spec.ggml_type, raw.data_ptr(), spec.nbytes, spec.ne[0], 1, 0, 0, 1, 1, int(AmpDType.F32), out.data_ptr()
                ),
            )
            return out.to(dtype)
        out = torch.empty((spec.out_features, spec.in_features), dtype=torch.float32)
        check_status(
            self.lib,
            self.lib.amp_dequant_rows_cpu(
                spec.ggml_type,
                raw.data_ptr(),
                spec.nbytes,
                spec.in_features,
                spec.out_features,
                0,
                0,
                spec.out_features,
                1,
                int(AmpDType.F32),
                out.data_ptr(),
            ),
        )
        return out.to(dtype)

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self.lib.amp_gguf_close(self._handle)
            self._handle = None

    def __enter__(self) -> "AmpGGUFFile":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()
