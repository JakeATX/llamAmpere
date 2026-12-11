"""ctypes FFI bindings to libamp_train.so / libamp_train_cpu.so (zero libtorch C++ ABI coupling)."""

from __future__ import annotations

import ctypes
import enum
import os
from pathlib import Path
from typing import Optional

# Import torch BEFORE loading libamp_train.so so CUDA runtime/driver initialization order is clean.
import torch


class AmpTrainError(RuntimeError):
    """Error returned across the libamp_train C ABI."""

    def __init__(self, code: int, message: str):
        super().__init__(f"amp_train error {code}: {message}")
        self.code = code


class AmpDType(enum.IntEnum):
    F32 = 0
    F16 = 1
    BF16 = 2
    F64 = 3


TORCH_TO_AMP_DTYPE = {
    torch.float32: AmpDType.F32,
    torch.float16: AmpDType.F16,
    torch.bfloat16: AmpDType.BF16,
    torch.float64: AmpDType.F64,
}

AMP_TO_TORCH_DTYPE = {v: k for k, v in TORCH_TO_AMP_DTYPE.items()}


class AmpTensorInfoC(ctypes.Structure):
    _fields_ = [
        ("name", ctypes.c_char_p),
        ("ggml_type", ctypes.c_int32),
        ("n_dims", ctypes.c_int32),
        ("ne", ctypes.c_int64 * 4),
        ("offset_bytes", ctypes.c_uint64),
        ("nbytes", ctypes.c_uint64),
        ("is_ai_plus", ctypes.c_int32),
        ("rot_block", ctypes.c_int32),
        ("slab_rows", ctypes.c_int32),
        ("default_tile_dtype", ctypes.c_int32),
    ]


class AmpOffloadPlanC(ctypes.Structure):
    _fields_ = [
        ("total_base_bytes", ctypes.c_uint64),
        ("resident_base_bytes", ctypes.c_uint64),
        ("offloaded_base_bytes", ctypes.c_uint64),
        ("double_buffer_bytes", ctypes.c_uint64),
        ("max_offloaded_unit_bytes", ctypes.c_uint64),
        ("peak_vram_bytes", ctypes.c_uint64),
        ("n_resident_units", ctypes.c_int32),
        ("n_offloaded_units", ctypes.c_int32),
        ("fits_budget", ctypes.c_int32),
    ]


class AmpLoRATensorDescC(ctypes.Structure):
    _fields_ = [
        ("base_name", ctypes.c_char_p),
        ("n_dims", ctypes.c_int32),
        ("ne_a", ctypes.c_int64 * 4),
        ("ne_b", ctypes.c_int64 * 4),
        ("src_dtype", ctypes.c_int32),
        ("export_dtype", ctypes.c_int32),
        ("data_a", ctypes.c_void_p),
        ("data_b", ctypes.c_void_p),
    ]


def _configure_signatures(lib: ctypes.CDLL) -> None:
    c_p = ctypes.c_void_p
    c_i32 = ctypes.c_int32
    c_i64 = ctypes.c_int64
    c_u32 = ctypes.c_uint32
    c_u64 = ctypes.c_uint64
    c_sz = ctypes.c_size_t
    c_f32 = ctypes.c_float
    c_str = ctypes.c_char_p

    lib.amp_last_error.argtypes = []
    lib.amp_last_error.restype = c_str

    lib.amp_has_cuda.argtypes = []
    lib.amp_has_cuda.restype = c_i32

    lib.amp_cuda_runtime_version.argtypes = []
    lib.amp_cuda_runtime_version.restype = c_i32

    lib.amp_type_is_supported.argtypes = [c_i32]
    lib.amp_type_is_supported.restype = c_i32

    lib.amp_type_is_ai_plus.argtypes = [c_i32]
    lib.amp_type_is_ai_plus.restype = c_i32

    lib.amp_type_rot_block.argtypes = [c_i32, c_i64]
    lib.amp_type_rot_block.restype = c_i32

    lib.amp_type_slab_rows.argtypes = [c_i32]
    lib.amp_type_slab_rows.restype = c_i32

    lib.amp_type_slice_nbytes.argtypes = [c_i32, c_i64, c_i64]
    lib.amp_type_slice_nbytes.restype = c_u64

    lib.amp_type_default_tile_dtype.argtypes = [c_i32]
    lib.amp_type_default_tile_dtype.restype = c_i32

    lib.amp_type_name.argtypes = [c_i32]
    lib.amp_type_name.restype = c_str

    lib.amp_gguf_open.argtypes = [c_str, ctypes.POINTER(c_p)]
    lib.amp_gguf_open.restype = c_i32

    lib.amp_gguf_close.argtypes = [c_p]
    lib.amp_gguf_close.restype = None

    lib.amp_gguf_arch.argtypes = [c_p]
    lib.amp_gguf_arch.restype = c_str

    lib.amp_gguf_n_tensors.argtypes = [c_p]
    lib.amp_gguf_n_tensors.restype = c_i64

    lib.amp_gguf_find_tensor.argtypes = [c_p, c_str]
    lib.amp_gguf_find_tensor.restype = c_i64

    lib.amp_gguf_tensor_info.argtypes = [c_p, c_i64, ctypes.POINTER(AmpTensorInfoC)]
    lib.amp_gguf_tensor_info.restype = c_i32

    lib.amp_gguf_tensor_data.argtypes = [c_p, c_i64, ctypes.POINTER(c_p), ctypes.POINTER(c_sz)]
    lib.amp_gguf_tensor_data.restype = c_i32

    lib.amp_gguf_copy_tensor_bytes.argtypes = [c_p, c_i64, c_p, c_sz]
    lib.amp_gguf_copy_tensor_bytes.restype = c_i32

    lib.amp_gguf_has_kv.argtypes = [c_p, c_str]
    lib.amp_gguf_has_kv.restype = c_i32

    lib.amp_gguf_kv_str.argtypes = [c_p, c_str, ctypes.POINTER(c_str)]
    lib.amp_gguf_kv_str.restype = c_i32

    lib.amp_gguf_kv_u32.argtypes = [c_p, c_str, ctypes.POINTER(c_u32)]
    lib.amp_gguf_kv_u32.restype = c_i32

    lib.amp_gguf_kv_i64.argtypes = [c_p, c_str, ctypes.POINTER(c_i64)]
    lib.amp_gguf_kv_i64.restype = c_i32

    lib.amp_gguf_kv_f32.argtypes = [c_p, c_str, ctypes.POINTER(c_f32)]
    lib.amp_gguf_kv_f32.restype = c_i32

    lib.amp_dequant_rows_cpu.argtypes = [
        c_i32, c_p, c_sz, c_i64, c_i64, c_i64, c_i64, c_i64, c_i32, c_i32, c_p
    ]
    lib.amp_dequant_rows_cpu.restype = c_i32

    lib.amp_fwht_rows_cpu.argtypes = [c_p, c_p, c_i64, c_i64, c_i32, c_i32]
    lib.amp_fwht_rows_cpu.restype = c_i32

    lib.amp_linear_forward_cpu.argtypes = [
        c_i32, c_p, c_sz, c_i64, c_i64, c_i64, c_p, c_i32, c_i64, c_p, c_i32, c_i64
    ]
    lib.amp_linear_forward_cpu.restype = c_i32

    lib.amp_linear_backward_dx_cpu.argtypes = [
        c_i32, c_p, c_sz, c_i64, c_i64, c_i64, c_p, c_i32, c_i64, c_p, c_i32, c_i64
    ]
    lib.amp_linear_backward_dx_cpu.restype = c_i32

    lib.amp_dequant_rows_cuda.argtypes = [
        c_i32, c_p, c_sz, c_i64, c_i64, c_i64, c_i64, c_i64, c_i32, c_i32, c_p, c_p
    ]
    lib.amp_dequant_rows_cuda.restype = c_i32

    lib.amp_fwht_rows_cuda.argtypes = [c_p, c_p, c_i64, c_i64, c_i32, c_i32, c_p]
    lib.amp_fwht_rows_cuda.restype = c_i32

    lib.amp_linear_forward_cuda.argtypes = [
        c_i32, c_p, c_sz, c_i64, c_i64, c_i64, c_p, c_i32, c_i64, c_p, c_i32, c_i32, c_p, c_sz, c_p
    ]
    lib.amp_linear_forward_cuda.restype = c_i32

    lib.amp_linear_backward_dx_cuda.argtypes = [
        c_i32, c_p, c_sz, c_i64, c_i64, c_i64, c_p, c_i32, c_i64, c_p, c_i32, c_i32, c_p, c_sz, c_p
    ]
    lib.amp_linear_backward_dx_cuda.restype = c_i32

    lib.amp_offload_plan.argtypes = [
        ctypes.POINTER(c_u64), ctypes.POINTER(c_i32), c_i32, c_u64, c_u64, c_u64,
        ctypes.POINTER(AmpOffloadPlanC), ctypes.POINTER(c_i32),
    ]
    lib.amp_offload_plan.restype = c_i32

    lib.amp_host_mem_available_bytes.argtypes = [ctypes.POINTER(c_u64)]
    lib.amp_host_mem_available_bytes.restype = c_i32

    lib.amp_streamer_create.argtypes = [c_i32, c_i32, c_i32, c_i32, c_i32, ctypes.POINTER(c_p)]
    lib.amp_streamer_create.restype = c_i32

    lib.amp_streamer_destroy.argtypes = [c_p]
    lib.amp_streamer_destroy.restype = None

    lib.amp_streamer_register_slot.argtypes = [c_p, c_i32, c_p, c_sz]
    lib.amp_streamer_register_slot.restype = c_i32

    lib.amp_streamer_register_unit.argtypes = [c_p, c_i32, c_i32, c_p, c_p, c_sz]
    lib.amp_streamer_register_unit.restype = c_i32

    lib.amp_streamer_prefetch_hint.argtypes = [c_p, c_i32]
    lib.amp_streamer_prefetch_hint.restype = c_i32

    lib.amp_streamer_acquire.argtypes = [
        c_p, c_i32, c_p, ctypes.POINTER(c_p), ctypes.POINTER(c_i32), ctypes.POINTER(c_u64)
    ]
    lib.amp_streamer_acquire.restype = c_i32

    lib.amp_streamer_release.argtypes = [c_p, c_i32, c_u64, c_p]
    lib.amp_streamer_release.restype = c_i32

    lib.amp_streamer_get_stats.argtypes = [c_p, ctypes.POINTER(c_u64), ctypes.POINTER(c_u64)]
    lib.amp_streamer_get_stats.restype = c_i32

    lib.amp_lora_export_gguf.argtypes = [
        c_str, c_str, c_f32, ctypes.POINTER(AmpLoRATensorDescC), c_i32,
        ctypes.POINTER(c_u32), c_i32, c_i32,
    ]
    lib.amp_lora_export_gguf.restype = c_i32


_LIB_CACHE: dict[str, ctypes.CDLL] = {}


def check_status(lib: ctypes.CDLL, status: int) -> None:
    if status != 0:
        msg_b = lib.amp_last_error()
        msg = msg_b.decode("utf-8", errors="replace") if msg_b else "unknown error"
        raise AmpTrainError(status, msg)


def verify_cuda_version_compat(lib: ctypes.CDLL) -> None:
    """Hard-fail on CUDA major-version mismatch between torch and libamp_train.so."""
    if not lib.amp_has_cuda():
        raise AmpTrainError(6, "CUDA op requested, but loaded amp_train library was built CPU-only")
    torch_cuda = torch.version.cuda
    if not torch_cuda:
        raise AmpTrainError(6, "CUDA op requested, but PyTorch has no CUDA runtime")
    torch_major = int(torch_cuda.split(".")[0])
    lib_ver = int(lib.amp_cuda_runtime_version())
    lib_major = lib_ver // 1000
    if lib_major != torch_major:
        raise AmpTrainError(
            6,
            f"CUDA major version mismatch: PyTorch uses CUDA {torch_cuda} (major {torch_major}) "
            f"while libamp_train uses CUDA {lib_ver // 1000}.{(lib_ver % 1000) // 10} (major {lib_major}). "
            f"Rebuild libamp_train against matching CUDA toolkit or run on CPU.",
        )


def _discover_lib_path(prefer_cuda: bool) -> Path:
    env_key = "AMP_TRAIN_LIB" if prefer_cuda else "AMP_TRAIN_CPU_LIB"
    if env_key in os.environ and os.environ[env_key]:
        return Path(os.environ[env_key])
    if "AMP_TRAIN_LIB" in os.environ and os.environ["AMP_TRAIN_LIB"]:
        return Path(os.environ["AMP_TRAIN_LIB"])

    names = ["libamp_train.so", "libamp_train_cpu.so"] if prefer_cuda else ["libamp_train_cpu.so", "libamp_train.so"]
    here = Path(__file__).resolve().parent
    search_dirs = [
        here,
        here.parent / "build" / "bin",
        here.parents[2] / "build" / "bin",
    ]
    for d in search_dirs:
        for n in names:
            cand = d / n
            if cand.is_file():
                return cand
    raise FileNotFoundError(
        f"Could not locate {names}. Build with -DLLAMA_AMP_TRAIN=ON or set AMP_TRAIN_LIB=/path/to/libamp_train.so"
    )


def load_amp_train_lib(path: Optional[str | Path] = None, prefer_cuda: bool = False) -> ctypes.CDLL:
    resolved = Path(path) if path is not None else _discover_lib_path(prefer_cuda=prefer_cuda)
    key = str(resolved.resolve())
    if key in _LIB_CACHE:
        return _LIB_CACHE[key]
    lib = ctypes.CDLL(key)
    _configure_signatures(lib)
    _LIB_CACHE[key] = lib
    return lib
