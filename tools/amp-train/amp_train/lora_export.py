"""Export trained LoRA adapters straight to standard llama.cpp LoRA GGUF (matching llama-adapter.cpp)."""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from .ffi import AmpDType, AmpLoRATensorDescC, TORCH_TO_AMP_DTYPE, check_status, load_amp_train_lib
from .linear import AmpGGUFEmbedding, AmpGGUFLinear, AmpGGUFMoELinear


def _parse_export_dtype(outtype: str) -> AmpDType:
    key = outtype.lower()
    if key == "f32":
        return AmpDType.F32
    if key == "f16":
        return AmpDType.F16
    if key == "bf16":
        return AmpDType.BF16
    raise ValueError(f"Unsupported LoRA export outtype '{outtype}' (expected f32, f16, or bf16)")


def collect_lora_modules(model: nn.Module) -> List[Tuple[str, nn.Module]]:
    """Collect all AmpGGUFLinear / AmpGGUFMoELinear / AmpGGUFEmbedding modules with active LoRA weights."""
    found: List[Tuple[str, nn.Module]] = []
    for mod in model.modules():
        if isinstance(mod, (AmpGGUFLinear, AmpGGUFMoELinear, AmpGGUFEmbedding)) and mod.lora_rank > 0:
            found.append((mod.base_name, mod))
    return found


def _infer_rank(la: torch.Tensor, lb: torch.Tensor, is_emb: bool) -> int:
    if is_emb:
        return int(la.shape[1])
    if la.dim() == 2:
        return int(la.shape[0])
    if la.dim() == 3:
        return int(la.shape[1])
    raise ValueError(f"Unsupported LoRA tensor dims: A={tuple(la.shape)} B={tuple(lb.shape)}")


def export_lora_gguf(
    model_or_modules: nn.Module | Dict[str, Tuple[torch.Tensor, torch.Tensor, float]],
    out_path: str | Path,
    arch: str,
    *,
    outtype: str = "f16",
    global_alpha: Optional[float] = None,
    is_tied_embeddings: Optional[bool] = None,
    alora_invocation_tokens: Optional[Sequence[int]] = None,
    lib: Optional[ctypes.CDLL] = None,
) -> Path:
    """
    Export trained LoRA adapters to a standard llama.cpp LoRA GGUF file.

    Matches src/llama-adapter.cpp and convert_lora_to_gguf.py exact naming, metadata, and shape conventions:
      - general.type = "adapter", general.architecture = arch, adapter.type = "lora", adapter.lora.alpha = alpha
      - 2D linear:     A [r, K] -> ne=[K, r], B [M, r] -> ne=[r, M]
      - 3D MoE stack:  A [E, r, K] -> ne=[K, r, E], B [E, M, r] -> ne=[r, M, E]
      - token_embd:    A [V, r] -> ne=[r, V], B [D, r] -> ne=[r, D] (requires is_tied_embeddings=False!)
      - Effective alpha: layers trained with lora_alpha=0.0 have scale 1.0, i.e. alpha_eff = rank.
        Heterogeneous per-layer alpha_eff is baked cleanly into B as B * (alpha_eff / global_alpha).
    """
    c_lib = lib if lib is not None else load_amp_train_lib(prefer_cuda=False)
    exp_dt = _parse_export_dtype(outtype)

    entries: List[Tuple[str, torch.Tensor, torch.Tensor, float, bool]] = []
    if isinstance(model_or_modules, nn.Module):
        for bname, mod in collect_lora_modules(model_or_modules):
            assert mod.lora_a is not None and mod.lora_b is not None
            is_emb = isinstance(mod, AmpGGUFEmbedding) or bname.endswith("token_embd.weight")
            rank = _infer_rank(mod.lora_a, mod.lora_b, is_emb)
            alpha_eff = float(mod.lora_alpha) if float(mod.lora_alpha) != 0.0 else float(rank)
            entries.append((bname, mod.lora_a.detach(), mod.lora_b.detach(), alpha_eff, is_emb))
    else:
        for bname, (la, lb, lalpha) in model_or_modules.items():
            is_emb = bname.endswith("token_embd.weight")
            rank = _infer_rank(la, lb, is_emb)
            alpha_eff = float(lalpha) if float(lalpha) != 0.0 else float(rank)
            entries.append((bname, la.detach(), lb.detach(), alpha_eff, is_emb))

    if not entries:
        raise ValueError("No trainable LoRA modules found to export")

    has_tok_embd = any(e[4] for e in entries)
    if has_tok_embd and is_tied_embeddings is None:
        raise ValueError(
            "Exporting 'token_embd.weight' LoRA requires passing is_tied_embeddings explicitly "
            "(pass is_tied_embeddings=gguf_file.is_tied_embeddings)."
        )
    tied_flag = bool(is_tied_embeddings) if is_tied_embeddings is not None else False

    if global_alpha is None:
        global_alpha = entries[0][3]
    global_alpha = float(global_alpha)
    if global_alpha == 0.0 and any(abs(e[3] - _infer_rank(e[1], e[2], e[4])) > 1e-7 for e in entries):
        raise ValueError("Cannot use global_alpha=0.0 when layer effective alphas differ from rank")

    descs = (AmpLoRATensorDescC * len(entries))()
    keep_alive: List[object] = []

    for i, (bname, la, lb, alpha_eff, is_emb) in enumerate(entries):
        a_cpu = la.to(device="cpu").contiguous()
        b_cpu = lb.to(device="cpu").contiguous()
        if a_cpu.dtype == torch.float64 or exp_dt == AmpDType.F32:
            a_cpu = a_cpu.to(torch.float32)
            b_cpu = b_cpu.to(torch.float32)
        elif a_cpu.dtype != b_cpu.dtype:
            a_cpu = a_cpu.to(torch.float32)
            b_cpu = b_cpu.to(torch.float32)

        # Bake per-layer alpha scaling into B when layer alpha_eff differs from global_alpha.
        # Keep in FP32 when exporting to F32 to avoid intermediate half-precision rounding.
        if global_alpha != 0.0 and abs(alpha_eff - global_alpha) > 1e-7:
            scale_factor = alpha_eff / global_alpha
            if exp_dt == AmpDType.F32:
                b_cpu = (b_cpu.to(torch.float32) * scale_factor).contiguous()
            else:
                b_cpu = (b_cpu.to(torch.float32) * scale_factor).to(b_cpu.dtype).contiguous()

        src_dt = TORCH_TO_AMP_DTYPE[a_cpu.dtype]
        name_b = bname.encode("utf-8")
        keep_alive.extend([a_cpu, b_cpu, name_b])

        d = descs[i]
        d.base_name = name_b
        d.src_dtype = int(src_dt)
        d.export_dtype = int(exp_dt)
        d.data_a = a_cpu.data_ptr()
        d.data_b = b_cpu.data_ptr()

        if is_emb:
            if a_cpu.dim() != 2 or b_cpu.dim() != 2:
                raise ValueError(f"token_embd LoRA '{bname}' must be 2D")
            d.n_dims = 2
            d.ne_a[0], d.ne_a[1], d.ne_a[2], d.ne_a[3] = a_cpu.shape[1], a_cpu.shape[0], 1, 1
            d.ne_b[0], d.ne_b[1], d.ne_b[2], d.ne_b[3] = b_cpu.shape[1], b_cpu.shape[0], 1, 1
        elif a_cpu.dim() == 2 and b_cpu.dim() == 2:
            d.n_dims = 2
            d.ne_a[0], d.ne_a[1], d.ne_a[2], d.ne_a[3] = a_cpu.shape[1], a_cpu.shape[0], 1, 1
            d.ne_b[0], d.ne_b[1], d.ne_b[2], d.ne_b[3] = b_cpu.shape[1], b_cpu.shape[0], 1, 1
        elif a_cpu.dim() == 3 and b_cpu.dim() == 3:
            d.n_dims = 3
            d.ne_a[0], d.ne_a[1], d.ne_a[2], d.ne_a[3] = a_cpu.shape[2], a_cpu.shape[1], a_cpu.shape[0], 1
            d.ne_b[0], d.ne_b[1], d.ne_b[2], d.ne_b[3] = b_cpu.shape[2], b_cpu.shape[1], b_cpu.shape[0], 1
        else:
            raise ValueError(f"Unsupported LoRA dims for '{bname}': A={tuple(a_cpu.shape)} B={tuple(b_cpu.shape)}")

    alora_arr = None
    n_alora = 0
    if alora_invocation_tokens:
        n_alora = len(alora_invocation_tokens)
        alora_arr = (ctypes.c_uint32 * n_alora)(*[int(t) for t in alora_invocation_tokens])

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    check_status(
        c_lib,
        c_lib.amp_lora_export_gguf(
            str(out_p).encode("utf-8"),
            arch.encode("utf-8"),
            ctypes.c_float(global_alpha),
            descs,
            len(entries),
            alora_arr,
            n_alora,
            1 if tied_flag else 0,
        ),
    )
    return out_p
