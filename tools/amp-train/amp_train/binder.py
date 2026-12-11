"""GGUF-to-PyTorch strict model binder & compact reference test stack."""

from __future__ import annotations

import fnmatch
from typing import Optional, Sequence, Set

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ffi import AmpDType, load_amp_train_lib
from .gguf_loader import AmpGGUFFile, AmpWeightHandle
from .linear import AmpGGUFEmbedding, AmpGGUFLinear, AmpGGUFMoELinear
from .offload import HybridOffloadManager


class AmpGGUFModelBinder:
    """
    Binds real GGUF tensor inventory names (preserving fused layouts such as attn_qkv,
    attn_qkv_gate, ssm_beta_alpha, ffn_gate_up_exps) to PyTorch AmpGGUF* modules with
    strict fail-closed verification that every weight tensor is accounted for.
    """

    def __init__(
        self,
        gguf_file: AmpGGUFFile,
        manager: Optional[HybridOffloadManager] = None,
        device: str | torch.device = "cpu",
        lora_rank: int = 0,
        lora_alpha: float = 0.0,
        lora_target_patterns: Sequence[str] = (),
        lora_dtype: torch.dtype = torch.float32,
        tile_dtype: Optional[AmpDType] = None,
    ):
        self.gguf_file = gguf_file
        self.manager = manager
        self.device = torch.device(device)
        self._lib = (
            manager.lib
            if manager is not None
            else load_amp_train_lib(prefer_cuda=(self.device.type == "cuda"))
        )
        self.lora_rank = int(lora_rank)
        self.lora_alpha = float(lora_alpha)
        self.lora_target_patterns = tuple(lora_target_patterns)
        self.lora_dtype = lora_dtype
        self.tile_dtype = tile_dtype
        self.consumed: Set[str] = set()

    def _matches_lora(self, name: str) -> bool:
        if self.lora_rank <= 0:
            return False
        if not self.lora_target_patterns:
            return True
        return any(fnmatch.fnmatch(name, pat) for pat in self.lora_target_patterns)

    def _get_handle(self, name: str) -> AmpWeightHandle:
        if name not in self.gguf_file.tensors:
            raise KeyError(f"Tensor '{name}' not found in GGUF '{self.gguf_file.path}'")
        self.consumed.add(name)
        if self.manager is not None and name in self.manager.handles:
            return self.manager.handles[name]
        return self.gguf_file.make_weight_handle(name, device=self.device)

    def bind_linear(self, name: str, *, allow_lora: bool = True) -> AmpGGUFLinear:
        h = self._get_handle(name)
        use_lora = allow_lora and self._matches_lora(name)
        return AmpGGUFLinear(
            h,
            lora_rank=self.lora_rank if use_lora else 0,
            lora_alpha=self.lora_alpha if use_lora else 0.0,
            lora_dtype=self.lora_dtype,
            tile_dtype=self.tile_dtype,
            lib=self._lib,
        )

    def bind_moe_linear(self, name: str, *, allow_lora: bool = True) -> AmpGGUFMoELinear:
        h = self._get_handle(name)
        use_lora = allow_lora and self._matches_lora(name)
        return AmpGGUFMoELinear(
            h,
            lora_rank=self.lora_rank if use_lora else 0,
            lora_alpha=self.lora_alpha if use_lora else 0.0,
            lora_dtype=self.lora_dtype,
            tile_dtype=self.tile_dtype,
            lib=self._lib,
        )

    def bind_embedding(self, name: str = "token_embd.weight", *, allow_lora: bool = False, out_dtype: torch.dtype = torch.float32) -> AmpGGUFEmbedding:
        h = self._get_handle(name)
        use_lora = allow_lora and self._matches_lora(name) and (not self.gguf_file.is_tied_embeddings)
        return AmpGGUFEmbedding(
            h,
            lora_rank=self.lora_rank if use_lora else 0,
            lora_alpha=self.lora_alpha if use_lora else 0.0,
            lora_dtype=self.lora_dtype,
            out_dtype=out_dtype,
            lib=self._lib,
        )

    def bind_norm_parameter(self, name: str, dtype: torch.dtype = torch.float32) -> nn.Parameter:
        if name not in self.gguf_file.tensors:
            raise KeyError(f"Norm tensor '{name}' not found in GGUF '{self.gguf_file.path}'")
        self.consumed.add(name)
        t = self.gguf_file.dequantize_tensor_cpu(name, dtype=dtype).to(self.device)
        return nn.Parameter(t, requires_grad=False)

    def verify_all_consumed(self, *, ignore_patterns: Sequence[str] = ()) -> None:
        """Fail closed if any GGUF tensor was not bound to a module."""
        unconsumed = []
        for name in self.gguf_file.tensors:
            if name in self.consumed:
                continue
            if any(fnmatch.fnmatch(name, pat) for pat in ignore_patterns):
                continue
            unconsumed.append(name)
        if unconsumed:
            raise RuntimeError(
                f"AmpGGUFModelBinder(strict): {len(unconsumed)} unconsumed GGUF tensor(s): {unconsumed[:10]}"
            )


class _RMSNorm(nn.Module):
    def __init__(self, weight: nn.Parameter, eps: float = 1e-6):
        super().__init__()
        self.weight = weight
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * rms).to(x.dtype) * self.weight.to(x.dtype)


class _RefDenseBlock(nn.Module):
    def __init__(self, bid: int, binder: AmpGGUFModelBinder):
        super().__init__()
        p = f"blk.{bid}"
        self.attn_norm = _RMSNorm(binder.bind_norm_parameter(f"{p}.attn_norm.weight"))
        self.attn_q = binder.bind_linear(f"{p}.attn_q.weight")
        self.attn_k = binder.bind_linear(f"{p}.attn_k.weight")
        self.attn_v = binder.bind_linear(f"{p}.attn_v.weight")
        self.attn_output = binder.bind_linear(f"{p}.attn_output.weight")
        self.ffn_norm = _RMSNorm(binder.bind_norm_parameter(f"{p}.ffn_norm.weight"))
        self.ffn_gate = binder.bind_linear(f"{p}.ffn_gate.weight")
        self.ffn_up = binder.bind_linear(f"{p}.ffn_up.weight")
        self.ffn_down = binder.bind_linear(f"{p}.ffn_down.weight")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.attn_norm(x)
        q = self.attn_q(h)
        k = self.attn_k(h)
        v = self.attn_v(h)
        # Single-head causal scaled dot-product attention for compact reference stack.
        scale = q.shape[-1] ** -0.5
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        T = scores.shape[-1]
        mask = torch.triu(torch.ones((T, T), dtype=torch.bool, device=scores.device), diagonal=1)
        scores = scores.masked_fill(mask, -1e9)
        attn = torch.matmul(F.softmax(scores, dim=-1), v)
        x = x + self.attn_output(attn)
        h2 = self.ffn_norm(x)
        x = x + self.ffn_down(F.silu(self.ffn_gate(h2)) * self.ffn_up(h2))
        return x


class AmpTransformerStack(nn.Module):
    """
    Compact single-head reference transformer stack (no RoPE/GQA) for bridge integration tests only.
    Requires reference_only=True so it is never accidentally used to train production GQA/hybrid models.
    For production architectures (Qwen3.5, Qwen4exp, Llama), wire architecture-exact blocks using
    AmpGGUFModelBinder and verify per-layer hidden-state and logit parity against llama-server.
    """

    def __init__(
        self,
        gguf_file: AmpGGUFFile,
        *,
        reference_only: bool = False,
        manager: Optional[HybridOffloadManager] = None,
        device: str | torch.device = "cpu",
        lora_rank: int = 0,
        lora_alpha: float = 0.0,
        lora_target_patterns: Sequence[str] = ("*attn_*", "*ffn_*"),
        lora_dtype: torch.dtype = torch.float32,
        strict: bool = True,
    ):
        super().__init__()
        if not reference_only:
            raise ValueError(
                "AmpTransformerStack is a simplified single-head test stack (no RoPE/GQA). "
                "Pass reference_only=True for synthetic tests, or bind an architecture-exact "
                "model graph with AmpGGUFModelBinder for real model training."
            )
        self.arch = gguf_file.arch
        self.is_tied_embeddings = gguf_file.is_tied_embeddings
        binder = AmpGGUFModelBinder(
            gguf_file,
            manager=manager,
            device=device,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            lora_target_patterns=lora_target_patterns,
            lora_dtype=lora_dtype,
        )
        n_layers = gguf_file.kv_i64(f"{self.arch}.block_count")
        self.tok_embd = binder.bind_embedding("token_embd.weight", allow_lora=False, out_dtype=lora_dtype)
        self.layers = nn.ModuleList([_RefDenseBlock(i, binder) for i in range(n_layers)])
        self.output_norm = _RMSNorm(binder.bind_norm_parameter("output_norm.weight"))
        self.output_handle = binder._get_handle("output.weight") if not self.is_tied_embeddings else self.tok_embd.weight_handle
        if strict:
            binder.verify_all_consumed()

    def forward_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.tok_embd(input_ids)
        for layer in self.layers:
            h = layer(h)
        return self.output_norm(h)
