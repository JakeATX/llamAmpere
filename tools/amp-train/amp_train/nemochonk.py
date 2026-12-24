"""Architecture-exact PyTorch graph for Mistral 5 Nano (nemochonk) bound directly to GGUF tensors."""

from __future__ import annotations

import ctypes
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .aif25_scale import (
    AIF25V3ScaleMoELinear,
    GGML_TYPE_AIF25_V3,
    GGML_TYPE_AIF25_V3_128,
    extract_aif25v3_scales,
)
from .binder import AmpGGUFModelBinder
from .ffi import AmpDType, load_amp_train_lib
from .gguf_loader import AmpGGUFFile, AmpWeightHandle
from .linear import AmpGGUFLinear, AmpGGUFLoRAFunction, AmpGGUFMoELinear
from .offload import HybridOffloadManager

_BUCKET_COLD_BIT = 0x8000
_BUCKET_SLOT_MASK = 0x7FFF


def _read_gguf_kv_value(path: Path, target_key: str):
    """Minimal GGUF v3 KV reader supporting scalar and array values (zero extra C ABI surface)."""
    scalar_fmt = {
        0: ("<B", 1),   # UINT8
        1: ("<b", 1),   # INT8
        2: ("<H", 2),   # UINT16
        3: ("<h", 2),   # INT16
        4: ("<I", 4),   # UINT32
        5: ("<i", 4),   # INT32
        6: ("<f", 4),   # FLOAT32
        7: ("<?", 1),   # BOOL
        10: ("<Q", 8),  # UINT64
        11: ("<q", 8),  # INT64
        12: ("<d", 8),  # FLOAT64
    }

    def read_str(f) -> str:
        (n,) = struct.unpack("<Q", f.read(8))
        return f.read(n).decode("utf-8")

    def read_val(f, vtype: int):
        if vtype == 8:
            return read_str(f)
        if vtype == 9:
            etype, n = struct.unpack("<IQ", f.read(12))
            return [read_val(f, etype) for _ in range(n)]
        fmt, sz = scalar_fmt[vtype]
        return struct.unpack(fmt, f.read(sz))[0]

    with open(path, "rb") as f:
        magic, _ver, _nt, n_kv = struct.unpack("<IIQQ", f.read(24))
        if magic != 0x46554747:
            raise ValueError(f"Not a GGUF file: {path}")
        for _ in range(n_kv):
            key = read_str(f)
            (vtype,) = struct.unpack("<I", f.read(4))
            val = read_val(f, vtype)
            if key == target_key:
                return val
    return None


def _as_layer_list(val, n_layer: int, default: int = 0) -> Tuple[int, ...]:
    if val is None:
        return (int(default),) * n_layer
    if isinstance(val, list):
        return tuple(int(v) for v in val[:n_layer])
    return (int(val),) * n_layer


@dataclass(frozen=True)
class NemoChonkConfig:
    arch: str
    n_layer: int
    n_embd: int
    n_head: int
    n_head_kv_per_layer: Tuple[int, ...]
    head_dim: int
    n_ff_per_layer: Tuple[int, ...]
    n_ff_exp_per_layer: Tuple[int, ...]
    n_expert: int
    n_expert_used: int
    moe_latent_size: int
    hc_mult: int
    ssm_d_conv: int
    ssm_d_inner: int
    ssm_d_state: int
    ssm_n_group: int
    ssm_householder: int
    ssm_decay_min: float
    indexer_n_head: int
    indexer_head_size: int
    indexer_top_k: int
    f_norm_rms_eps: float
    f_norm_eps: float
    expert_weights_norm: bool
    expert_weights_scale: float
    router_bias_on_logits: bool
    relu_clamp: float = 16.0

    @classmethod
    def from_gguf(cls, gf: AmpGGUFFile) -> "NemoChonkConfig":
        arch = gf.arch
        p = Path(gf.path)
        n_layer = gf.kv_i64(f"{arch}.block_count")
        n_embd = gf.kv_i64(f"{arch}.embedding_length")
        n_head = gf.kv_i64(f"{arch}.attention.head_count")
        n_head_kv = _as_layer_list(_read_gguf_kv_value(p, f"{arch}.attention.head_count_kv"), n_layer, 0)
        head_dim = gf.kv_i64(f"{arch}.attention.key_length")
        n_ff = _as_layer_list(_read_gguf_kv_value(p, f"{arch}.feed_forward_length"), n_layer, 0)
        n_ff_exp = _as_layer_list(_read_gguf_kv_value(p, f"{arch}.expert_feed_forward_length"), n_layer, 0)
        n_expert = gf.kv_i64(f"{arch}.expert_count")
        n_expert_used = gf.kv_i64(f"{arch}.expert_used_count")
        moe_latent_size = gf.kv_i64(f"{arch}.moe_latent_size")
        hc_mult = gf.kv_i64(f"{arch}.hyper_connection.count")
        ssm_d_conv = gf.kv_i64(f"{arch}.ssm.conv_kernel")
        ssm_d_inner = gf.kv_i64(f"{arch}.ssm.inner_size")
        ssm_d_state = gf.kv_i64(f"{arch}.ssm.state_size")
        ssm_n_group = gf.kv_i64(f"{arch}.ssm.group_count")
        decay_min_raw = _read_gguf_kv_value(p, f"{arch}.ssm.decay_min")
        indexer_n_head = gf.kv_i64(f"{arch}.attention.indexer.head_count")
        indexer_head_size = gf.kv_i64(f"{arch}.attention.indexer.key_length")
        indexer_top_k = gf.kv_i64(f"{arch}.attention.indexer.top_k")
        f_norm_rms_eps = gf.kv_f32(f"{arch}.attention.layer_norm_rms_epsilon")
        f_norm_eps = gf.kv_f32(f"{arch}.attention.layer_norm_epsilon")
        ew_norm = bool(_read_gguf_kv_value(p, f"{arch}.expert_weights_norm") or False)
        ew_scale = float(_read_gguf_kv_value(p, f"{arch}.expert_weights_scale") or 1.0)
        bias_space = str(_read_gguf_kv_value(p, f"{arch}.router_bias_space") or "score")
        if bias_space not in ("score", "logit"):
            raise ValueError(f"Unsupported router_bias_space='{bias_space}'")
        return cls(
            arch=arch,
            n_layer=n_layer,
            n_embd=n_embd,
            n_head=n_head,
            n_head_kv_per_layer=n_head_kv,
            head_dim=head_dim,
            n_ff_per_layer=n_ff,
            n_ff_exp_per_layer=n_ff_exp,
            n_expert=n_expert,
            n_expert_used=n_expert_used,
            moe_latent_size=moe_latent_size,
            hc_mult=hc_mult,
            ssm_d_conv=ssm_d_conv,
            ssm_d_inner=ssm_d_inner,
            ssm_d_state=ssm_d_state,
            ssm_n_group=ssm_n_group,
            ssm_householder=3,
            ssm_decay_min=float(decay_min_raw) if decay_min_raw is not None else 0.0,
            indexer_n_head=indexer_n_head,
            indexer_head_size=indexer_head_size,
            indexer_top_k=indexer_top_k,
            f_norm_rms_eps=f_norm_rms_eps,
            f_norm_eps=f_norm_eps,
            expert_weights_norm=ew_norm,
            expert_weights_scale=ew_scale,
            router_bias_on_logits=(bias_space == "logit"),
        )


def _relu_clamp_sqr(x: torch.Tensor, limit: float) -> torch.Tensor:
    # Matches src/llama-graph.cpp:build_relu_clamp: relu(limit * tanh(x / limit))^2
    if limit > 0.0:
        x = torch.tanh(x * (1.0 / limit)) * limit
    return F.relu(x).square()


def _gdn_l2_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    # Matches src/models/models.h:build_gdn_l2_norm: rms_norm(x, eps / n) / sqrt(n)
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().sum(dim=-1, keepdim=True) + eps)).to(x.dtype)


class _RMSNorm(nn.Module):
    def __init__(self, weight: nn.Parameter, eps: float, name: str):
        super().__init__()
        self.weight = weight
        self.eps = eps
        self.gguf_name = name

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return ((xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.eps)) * self.weight.float()).to(x.dtype)


class _LayerNorm(nn.Module):
    def __init__(self, weight: nn.Parameter, bias: nn.Parameter, eps: float, name: str):
        super().__init__()
        self.weight = weight
        self.bias = bias
        self.eps = eps
        self.gguf_name = name

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x.float(), (x.shape[-1],), self.weight.float(), self.bias.float(), self.eps).to(x.dtype)


class _NemoGDPLinearAttn(nn.Module):
    """3-step Householder-style gated delta-product linear attention (matches nemochonk.cpp:build_gdp)."""

    def __init__(self, il: int, cfg: NemoChonkConfig, binder: AmpGGUFModelBinder):
        super().__init__()
        p = f"blk.{il}"
        self.h = cfg.ssm_n_group
        self.d = cfg.ssm_d_state
        self.v = cfg.ssm_d_inner // cfg.ssm_n_group
        self.r = cfg.ssm_householder
        self.d_conv = cfg.ssm_d_conv
        self.decay_min = cfg.ssm_decay_min
        self.rms_eps = cfg.f_norm_rms_eps

        self.wq = binder.bind_linear(f"{p}.attn_q.weight", allow_lora=False)
        self.wk = binder.bind_linear(f"{p}.attn_k.weight", allow_lora=False)
        self.wv = binder.bind_linear(f"{p}.attn_v.weight", allow_lora=False)
        self.wo = binder.bind_linear(f"{p}.attn_output.weight", allow_lora=False)
        self.wg = binder.bind_linear(f"{p}.attn_gate.weight", allow_lora=False)
        self.ssm_alpha = binder.bind_linear(f"{p}.ssm_alpha.weight", allow_lora=False)
        self.ssm_beta = binder.bind_linear(f"{p}.ssm_beta.weight", allow_lora=False)

        binder.consumed.update({f"{p}.ssm_conv1d.weight", f"{p}.ssm_a.weight", f"{p}.ssm_dt.bias"})
        gf = binder.gguf_file
        self.ssm_conv1d = nn.Parameter(gf.dequantize_tensor_cpu(f"{p}.ssm_conv1d.weight").to(binder.device), requires_grad=False)
        self.ssm_a = nn.Parameter(gf.dequantize_tensor_cpu(f"{p}.ssm_a.weight").to(binder.device), requires_grad=False)
        self.ssm_dt_b = nn.Parameter(gf.dequantize_tensor_cpu(f"{p}.ssm_dt.bias").to(binder.device), requires_grad=False)
        self.ssm_norm = nn.Parameter(binder.bind_norm_parameter(f"{p}.ssm_norm.weight").data, requires_grad=False)
        self.ssm_norm_name = f"{p}.ssm_norm.weight"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        qkv = torch.cat((self.wq(x), self.wk(x), self.wv(x)), dim=-1)  # [B, T, C]
        C = qkv.shape[-1]
        qkv_p = F.pad(qkv.float().transpose(1, 2), (self.d_conv - 1, 0))
        mixed = F.silu(F.conv1d(qkv_p, self.ssm_conv1d.float().unsqueeze(1), groups=C)).transpose(1, 2)

        hd = self.h * self.d
        q = _gdn_l2_norm(mixed[:, :, :hd].reshape(B, T, self.h, self.d))
        k = _gdn_l2_norm(mixed[:, :, hd : hd * (1 + self.r)].reshape(B, T, self.r, self.h, self.d))
        val = mixed[:, :, hd * (1 + self.r) :].reshape(B, T, self.r, self.h, self.v)
        beta = torch.sigmoid(self.ssm_beta(x).float()).reshape(B, T, self.r, self.h)
        g = F.softplus(self.ssm_alpha(x).float() + self.ssm_dt_b.float()) * self.ssm_a.float()
        if self.decay_min < 0.0:
            g = g.clamp(min=self.decay_min, max=0.0)

        scale_q = self.d ** -0.5
        state = x.new_zeros((B, self.h, self.v, self.d), dtype=torch.float32)
        outs: List[torch.Tensor] = []
        for t in range(T):
            state = state * torch.exp(g[:, t]).unsqueeze(-1).unsqueeze(-1)
            for u in range(self.r):
                ku = k[:, t, u]
                vu = val[:, t, u]
                bu = beta[:, t, u].unsqueeze(-1)
                sk = torch.einsum("bhvk,bhk->bhv", state, ku)
                du = bu * (vu - sk)
                state = state + torch.einsum("bhv,bhk->bhvk", du, ku)
            qt = q[:, t] * scale_q
            outs.append(torch.einsum("bhvk,bhk->bhv", state, qt))

        out = torch.stack(outs, dim=1)  # [B, T, h, v]
        gate = F.silu(self.wg(x).float()).reshape(B, T, self.h, self.v)
        out = out * gate
        out = out * torch.rsqrt(out.square().mean(dim=-1, keepdim=True) + self.rms_eps)
        out = (out.reshape(B, T, self.h * self.v) * self.ssm_norm.float()).to(x.dtype)
        return self.wo(out)


class _NemoDSAAttn(nn.Module):
    """Sparse MQA (NoPE) + lightning indexer (matches nemochonk.cpp:build_dsa)."""

    def __init__(self, il: int, cfg: NemoChonkConfig, binder: AmpGGUFModelBinder):
        super().__init__()
        p = f"blk.{il}"
        self.n_head = cfg.n_head
        self.head_dim = cfg.head_dim
        self.idx_h = cfg.indexer_n_head
        self.idx_d = cfg.indexer_head_size
        self.top_k = cfg.indexer_top_k

        self.wq = binder.bind_linear(f"{p}.attn_q.weight", allow_lora=False)
        self.wk = binder.bind_linear(f"{p}.attn_k.weight", allow_lora=False)
        self.wv = binder.bind_linear(f"{p}.attn_v.weight", allow_lora=False)
        self.wo = binder.bind_linear(f"{p}.attn_output.weight", allow_lora=False)

        self.indexer_q_norm = _LayerNorm(
            binder.bind_norm_parameter(f"{p}.indexer.q_norm.weight"),
            binder.bind_norm_parameter(f"{p}.indexer.q_norm.bias"),
            cfg.f_norm_eps,
            f"{p}.indexer.q_norm",
        )
        self.indexer_k_norm = _LayerNorm(
            binder.bind_norm_parameter(f"{p}.indexer.k_norm.weight"),
            binder.bind_norm_parameter(f"{p}.indexer.k_norm.bias"),
            cfg.f_norm_eps,
            f"{p}.indexer.k_norm",
        )
        self.indexer_attn_q_b = binder.bind_linear(f"{p}.indexer.attn_q_b.weight", allow_lora=False)
        self.indexer_attn_k = binder.bind_linear(f"{p}.indexer.attn_k.weight", allow_lora=False)
        self.indexer_proj = binder.bind_linear(f"{p}.indexer.proj.weight", allow_lora=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.wq(x).reshape(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.wk(x).reshape(B, T, 1, self.head_dim).transpose(1, 2).expand(B, self.n_head, T, self.head_dim)
        v = self.wv(x).reshape(B, T, 1, self.head_dim).transpose(1, 2).expand(B, self.n_head, T, self.head_dim)

        if T <= self.top_k:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, is_causal=True)
            return self.wo(out.transpose(1, 2).reshape(B, T, self.n_head * self.head_dim))

        # Chunk over query rows so the lightning indexer and sparse mask use O(q_chunk * T) instead of O(idx_h * T^2).
        q_chunk = 512 if T > 1024 else T
        if T > 16384 and not getattr(self, "_warned_long_t", False):
            import warnings
            warnings.warn(f"_NemoDSAAttn: sequence length T={T} > 16384; chunked indexer keeps memory bounded but may be slow.")
            self._warned_long_t = True
        with torch.no_grad():
            iq_all = self.indexer_attn_q_b(self.indexer_q_norm(x)).reshape(B, T, self.idx_h, self.idx_d).permute(0, 2, 1, 3)
            ik_all = self.indexer_k_norm(self.indexer_attn_k(x)).reshape(B, T, 1, self.idx_d).permute(0, 2, 1, 3)
            iw_all = (self.indexer_proj(x).float() * ((self.idx_d * self.idx_h) ** -0.5)).permute(0, 2, 1).unsqueeze(-1)
        out_chunks: List[torch.Tensor] = []
        col_idx = torch.arange(T, device=x.device).unsqueeze(0)
        for q0 in range(0, T, q_chunk):
            q1 = min(T, q0 + q_chunk)
            qc = q1 - q0
            with torch.no_grad():
                row_idx = torch.arange(q0, q1, device=x.device).unsqueeze(1)
                causal_ok = col_idx <= row_idx  # [qc, T]
                iq_c = iq_all[:, :, q0:q1, :].float()
                iw_c = iw_all[:, :, q0:q1, :]
                scores = (F.relu(torch.matmul(iq_c, ik_all.float().transpose(-2, -1))) * iw_c).sum(dim=1)
                scores = scores.masked_fill(~causal_ok.unsqueeze(0), float("-inf"))
                top_idx = torch.topk(scores, k=self.top_k, dim=-1).indices
                sel = torch.zeros((B, qc, T), dtype=torch.bool, device=x.device)
                sel.scatter_(-1, top_idx, True)
                sel = sel & causal_ok.unsqueeze(0)
                attn_mask = torch.zeros((B, 1, qc, T), dtype=q.dtype, device=x.device)
                attn_mask.masked_fill_(~sel.unsqueeze(1), float("-inf"))
            out_chunks.append(F.scaled_dot_product_attention(q[:, :, q0:q1, :], k, v, attn_mask=attn_mask, is_causal=False))
        out = torch.cat(out_chunks, dim=2)
        return self.wo(out.transpose(1, 2).reshape(B, T, self.n_head * self.head_dim))


class _NemoLatentMoE(nn.Module):
    """Shortcut latent MoE with hot/cold bucket split support (matches nemochonk.cpp:build_latent_moe)."""

    def __init__(self, il: int, cfg: NemoChonkConfig, binder: AmpGGUFModelBinder, *, heal_scales: bool, m_tile: int):
        super().__init__()
        p = f"blk.{il}"
        self.cfg = cfg
        self.gate_inp = binder.bind_linear(f"{p}.ffn_gate_inp.weight", allow_lora=False)
        binder.consumed.add(f"{p}.exp_probs_b.bias")
        self.exp_probs_b = nn.Parameter(
            binder.gguf_file.dequantize_tensor_cpu(f"{p}.exp_probs_b.bias").to(binder.device), requires_grad=False
        )
        self.latent_down = binder.bind_linear(f"{p}.ffn_latent_down.weight", allow_lora=False)
        self.latent_up = binder.bind_linear(f"{p}.ffn_latent_up.weight", allow_lora=False)
        self.routed_norm = _RMSNorm(binder.bind_norm_parameter(f"{p}.ffn_routed_norm.weight"), cfg.f_norm_rms_eps, f"{p}.ffn_routed_norm.weight")
        self.up_shexp = binder.bind_linear(f"{p}.ffn_up_shexp.weight", allow_lora=False)
        self.down_shexp = binder.bind_linear(f"{p}.ffn_down_shexp.weight", allow_lora=False)

        gf = binder.gguf_file
        perm_name = f"{p}.ffn_exps_perm.weight"
        self.is_split = perm_name in gf.tensors
        if self.is_split:
            binder.consumed.add(perm_name)
            perm_u16 = gf.load_tensor_bytes(perm_name, device="cpu").view(torch.int16).numpy().astype(np.int32) & 0xFFFF
            is_cold = (perm_u16 & _BUCKET_COLD_BIT) != 0
            slots = perm_u16 & _BUCKET_SLOT_MASK
            self.register_buffer("exp_is_cold", torch.from_numpy(is_cold).to(binder.device))
            self.register_buffer("exp_slot", torch.from_numpy(slots.astype(np.int64)).to(binder.device))
            self.up_hot = self._bind_expert_stack(binder, f"{p}.ffn_up_exps_hot.weight", heal_scales, m_tile)
            self.down_hot = self._bind_expert_stack(binder, f"{p}.ffn_down_exps_hot.weight", heal_scales, m_tile)
            self.up_cold = self._bind_expert_stack(binder, f"{p}.ffn_up_exps_cold.weight", heal_scales, m_tile)
            self.down_cold = self._bind_expert_stack(binder, f"{p}.ffn_down_exps_cold.weight", heal_scales, m_tile)
        else:
            self.up_all = self._bind_expert_stack(binder, f"{p}.ffn_up_exps.weight", heal_scales, m_tile)
            self.down_all = self._bind_expert_stack(binder, f"{p}.ffn_down_exps.weight", heal_scales, m_tile)
        self._expert_overrides: Optional[Dict[int, Tuple[AmpWeightHandle, AmpWeightHandle, int]]] = None
        self._lib = binder._lib

    def set_expert_overrides(self, overrides: Optional[Dict[int, Tuple[AmpWeightHandle, AmpWeightHandle, int]]]) -> None:
        """Temporarily route specific expert IDs to alternate (up_handle, down_handle, slice_idx) stacks."""
        self._expert_overrides = overrides

    @staticmethod
    def _bind_expert_stack(binder: AmpGGUFModelBinder, name: str, heal_scales: bool, m_tile: int) -> nn.Module:
        h = binder._get_handle(name)
        if heal_scales and h.ggml_type in (GGML_TYPE_AIF25_V3, GGML_TYPE_AIF25_V3_128):
            raw = binder.gguf_file.load_tensor_bytes(name, device="cpu").numpy()
            d_u16, _ = extract_aif25v3_scales(raw, h.ggml_type, h.K, h.M, h.n_slices)
            return AIF25V3ScaleMoELinear(h, d_u16, m_tile=m_tile, lib=binder._lib)
        return AmpGGUFMoELinear(h, lora_rank=0, lib=binder._lib)

    @staticmethod
    def _run_stack(mod: nn.Module, x_e: torch.Tensor, slot: int) -> torch.Tensor:
        if isinstance(mod, AIF25V3ScaleMoELinear):
            return mod.forward_expert(x_e, slot)
        assert isinstance(mod, AmpGGUFMoELinear)
        return AmpGGUFLoRAFunction.apply(x_e, None, None, None, mod.weight_handle, slot, 0.0, mod.tile_dtype, mod._lib)

    def forward(self, x: torch.Tensor, shortcut: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        N = B * T
        sc_2d = shortcut.reshape(N, -1)
        logits = self.gate_inp(sc_2d).float()
        probs = torch.sigmoid(logits)
        sel = (logits if self.cfg.router_bias_on_logits else probs) + self.exp_probs_b.float()
        topk_ids = torch.topk(sel, k=self.cfg.n_expert_used, dim=-1).indices  # [N, K]
        weights = probs.gather(-1, topk_ids)
        if self.cfg.expert_weights_norm:
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp(min=6.103515625e-5)
        if self.cfg.expert_weights_scale != 0.0 and self.cfg.expert_weights_scale != 1.0:
            weights = weights * self.cfg.expert_weights_scale

        lat = self.latent_down(sc_2d)  # [N, d_lat]
        flat_ids = topk_ids.reshape(-1)
        lat_routes = lat.unsqueeze(1).expand(N, self.cfg.n_expert_used, -1).reshape(N * self.cfg.n_expert_used, -1)

        idx_parts: List[torch.Tensor] = []
        y_parts: List[torch.Tensor] = []
        for eid in torch.unique(flat_ids, sorted=True).tolist():
            eid_i = int(eid)
            idx = torch.nonzero(flat_ids == eid_i, as_tuple=False).squeeze(-1)
            x_e = lat_routes.index_select(0, idx)
            if self._expert_overrides is not None and eid_i in self._expert_overrides:
                up_h, dn_h, slot_o = self._expert_overrides[eid_i]
                h_e = _relu_clamp_sqr(
                    AmpGGUFLoRAFunction.apply(x_e, None, None, None, up_h, slot_o, 0.0, up_h.default_tile_dtype, self._lib),
                    self.cfg.relu_clamp,
                )
                y_parts.append(
                    AmpGGUFLoRAFunction.apply(h_e, None, None, None, dn_h, slot_o, 0.0, dn_h.default_tile_dtype, self._lib)
                )
                idx_parts.append(idx)
                continue
            if self.is_split:
                cold = bool(self.exp_is_cold[eid_i].item())
                slot = int(self.exp_slot[eid_i].item())
                up_m, dn_m = (self.up_cold, self.down_cold) if cold else (self.up_hot, self.down_hot)
            else:
                slot = eid_i
                up_m, dn_m = self.up_all, self.down_all
            h_e = _relu_clamp_sqr(self._run_stack(up_m, x_e, slot), self.cfg.relu_clamp)
            y_parts.append(self._run_stack(dn_m, h_e, slot))
            idx_parts.append(idx)

        out_routes = lat.new_zeros((N * self.cfg.n_expert_used, lat.shape[-1]))
        if idx_parts:
            out_routes = out_routes.index_copy(0, torch.cat(idx_parts), torch.cat(y_parts))
        routed = (out_routes.reshape(N, self.cfg.n_expert_used, -1) * weights.unsqueeze(-1).to(lat.dtype)).sum(dim=1)
        routed = self.latent_up(self.routed_norm(routed))

        sh_h = _relu_clamp_sqr(self.up_shexp(x.reshape(N, -1)), self.cfg.relu_clamp)
        shared = self.down_shexp(sh_h)
        return (shared + routed).reshape(B, T, -1)


class _NemoBlock(nn.Module):
    def __init__(self, il: int, cfg: NemoChonkConfig, binder: AmpGGUFModelBinder, *, heal_scales: bool, m_tile: int):
        super().__init__()
        p = f"blk.{il}"
        self.attn_norm = _RMSNorm(binder.bind_norm_parameter(f"{p}.attn_norm.weight"), cfg.f_norm_rms_eps, f"{p}.attn_norm.weight")
        self.hc_attn_read = nn.Parameter(binder.gguf_file.dequantize_tensor_cpu(f"{p}.hc_attn_read.weight").to(binder.device), requires_grad=False)
        self.hc_attn_write = nn.Parameter(binder.gguf_file.dequantize_tensor_cpu(f"{p}.hc_attn_write.weight").to(binder.device), requires_grad=False)
        self.hc_attn_mix = nn.Parameter(binder.gguf_file.dequantize_tensor_cpu(f"{p}.hc_attn_mix.weight").to(binder.device), requires_grad=False)
        binder.consumed.update({f"{p}.hc_attn_read.weight", f"{p}.hc_attn_write.weight", f"{p}.hc_attn_mix.weight"})

        self.attn = (
            _NemoGDPLinearAttn(il, cfg, binder)
            if cfg.n_head_kv_per_layer[il] == 0
            else _NemoDSAAttn(il, cfg, binder)
        )

        self.has_ffn = (cfg.n_ff_per_layer[il] > 0) or (cfg.n_ff_exp_per_layer[il] > 0)
        self.is_moe = cfg.n_ff_exp_per_layer[il] > 0
        if self.has_ffn:
            self.ffn_norm = _RMSNorm(binder.bind_norm_parameter(f"{p}.ffn_norm.weight"), cfg.f_norm_rms_eps, f"{p}.ffn_norm.weight")
            self.hc_ffn_read = nn.Parameter(binder.gguf_file.dequantize_tensor_cpu(f"{p}.hc_ffn_read.weight").to(binder.device), requires_grad=False)
            self.hc_ffn_write = nn.Parameter(binder.gguf_file.dequantize_tensor_cpu(f"{p}.hc_ffn_write.weight").to(binder.device), requires_grad=False)
            self.hc_ffn_mix = nn.Parameter(binder.gguf_file.dequantize_tensor_cpu(f"{p}.hc_ffn_mix.weight").to(binder.device), requires_grad=False)
            binder.consumed.update({f"{p}.hc_ffn_read.weight", f"{p}.hc_ffn_write.weight", f"{p}.hc_ffn_mix.weight"})
            if self.is_moe:
                self.hc_moe_read = nn.Parameter(binder.gguf_file.dequantize_tensor_cpu(f"{p}.hc_moe_read.weight").to(binder.device), requires_grad=False)
                binder.consumed.add(f"{p}.hc_moe_read.weight")
                self.pre_exp_norm = _RMSNorm(binder.bind_norm_parameter(f"{p}.ffn_pre_exp_norm.weight"), cfg.f_norm_rms_eps, f"{p}.ffn_pre_exp_norm.weight")
                self.ffn = _NemoLatentMoE(il, cfg, binder, heal_scales=heal_scales, m_tile=m_tile)
            else:
                self.ffn_up = binder.bind_linear(f"{p}.ffn_up.weight", allow_lora=False)
                self.ffn_down = binder.bind_linear(f"{p}.ffn_down.weight", allow_lora=False)
                self.relu_clamp = cfg.relu_clamp

    @staticmethod
    def _hc_read(streams: torch.Tensor, w: torch.Tensor, norm: _RMSNorm) -> torch.Tensor:
        return norm((streams * w.to(streams.dtype)).sum(dim=-1))

    @staticmethod
    def _hc_write(streams: torch.Tensor, mix: torch.Tensor, w: torch.Tensor, upd: torch.Tensor) -> torch.Tensor:
        return torch.matmul(streams, mix.to(streams.dtype).t()) + upd.unsqueeze(-1) * w.to(streams.dtype)

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        cur = self._hc_read(streams, self.hc_attn_read, self.attn_norm)
        shortcut = self._hc_read(streams, self.hc_moe_read, self.pre_exp_norm) if (self.has_ffn and self.is_moe) else None
        streams = self._hc_write(streams, self.hc_attn_mix, self.hc_attn_write, self.attn(cur))
        if self.has_ffn:
            cur = self._hc_read(streams, self.hc_ffn_read, self.ffn_norm)
            if self.is_moe:
                upd = self.ffn(cur, shortcut)
            else:
                upd = self.ffn_down(_relu_clamp_sqr(self.ffn_up(cur), self.relu_clamp))
            streams = self._hc_write(streams, self.hc_ffn_mix, self.hc_ffn_write, upd)
        return streams


class NemoChonkModel(nn.Module):
    """Exact Mistral 5 Nano (nemochonk) trunk bound directly to GGUF handles (with optional AIF25_V3 scale healing)."""

    def __init__(
        self,
        gguf_file: AmpGGUFFile,
        *,
        manager: Optional[HybridOffloadManager] = None,
        device: str | torch.device = "cpu",
        heal_scales: bool = True,
        m_tile: int = 256,
        strict: bool = True,
        lib: Optional[ctypes.CDLL] = None,
    ):
        super().__init__()
        self.cfg = NemoChonkConfig.from_gguf(gguf_file)
        self.device = torch.device(device)
        c_lib = lib if lib is not None else (manager.lib if manager is not None else load_amp_train_lib(prefer_cuda=(self.device.type == "cuda")))
        binder = AmpGGUFModelBinder(gguf_file, manager=manager, device=self.device, lora_rank=0)
        binder._lib = c_lib

        self.tok_embd = binder.bind_embedding("token_embd.weight", allow_lora=False, out_dtype=torch.float32)
        self.layers = nn.ModuleList([_NemoBlock(i, self.cfg, binder, heal_scales=heal_scales, m_tile=m_tile) for i in range(self.cfg.n_layer)])
        self.hc_head_read = nn.Parameter(gguf_file.dequantize_tensor_cpu("hc_head_read.weight").to(self.device), requires_grad=False)
        binder.consumed.add("hc_head_read.weight")
        self.output_norm = _RMSNorm(binder.bind_norm_parameter("output_norm.weight"), self.cfg.f_norm_rms_eps, "output_norm.weight")
        if "output.weight" not in gguf_file.tensors:
            raise ValueError("nemochonk GGUF has no output.weight: tied embeddings are not supported (llama.cpp requires an explicit output head for this architecture)")
        self.output_handle: AmpWeightHandle = binder._get_handle("output.weight")

        if strict:
            # MTP block blk.{n_layer}.* is intentionally excluded from trunk Forward-KL healing.
            binder.verify_all_consumed(ignore_patterns=(f"blk.{self.cfg.n_layer}.*",))

    def forward_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.tok_embd(input_ids)
        streams = x.unsqueeze(-1).expand(*x.shape, self.cfg.hc_mult).contiguous()
        for layer in self.layers:
            streams = layer(streams)
        return self.output_norm((streams * self.hc_head_read.to(streams.dtype)).sum(dim=-1))

    def freeze_codes_enable_scales_and_norms(self, *, include_layernorm: bool = False) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
        """Freeze every tensor except AIF25_V3 scale_mult parameters and RMSNorm weights."""
        for p in self.parameters():
            p.requires_grad_(False)
        scale_params: List[nn.Parameter] = []
        norm_params: List[nn.Parameter] = []
        for mod in self.modules():
            if isinstance(mod, AIF25V3ScaleMoELinear):
                mod.scale_mult.requires_grad_(True)
                scale_params.append(mod.scale_mult)
            elif isinstance(mod, _RMSNorm):
                mod.weight.requires_grad_(True)
                norm_params.append(mod.weight)
            elif isinstance(mod, _NemoGDPLinearAttn):
                mod.ssm_norm.requires_grad_(True)
                norm_params.append(mod.ssm_norm)
            elif include_layernorm and isinstance(mod, _LayerNorm):
                mod.weight.requires_grad_(True)
                mod.bias.requires_grad_(True)
                norm_params.extend([mod.weight, mod.bias])
        return scale_params, norm_params

    def collect_aif25v3_scale_updates(self) -> Dict[str, np.ndarray]:
        return {mod.base_name: mod.patched_scales_u16() for mod in self.modules() if isinstance(mod, AIF25V3ScaleMoELinear)}

    def collect_norm_updates(self, *, trainable_only: bool = True) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        for mod in self.modules():
            if isinstance(mod, _RMSNorm):
                if not trainable_only or mod.weight.requires_grad:
                    out[mod.gguf_name] = mod.weight.detach()
            elif isinstance(mod, _NemoGDPLinearAttn):
                if not trainable_only or mod.ssm_norm.requires_grad:
                    out[mod.ssm_norm_name] = mod.ssm_norm.detach()
            elif isinstance(mod, _LayerNorm):
                if not trainable_only or mod.weight.requires_grad:
                    out[f"{mod.gguf_name}.weight"] = mod.weight.detach()
                if not trainable_only or mod.bias.requires_grad:
                    out[f"{mod.gguf_name}.bias"] = mod.bias.detach()
        return out
