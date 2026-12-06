#!/usr/bin/env python3
"""Clean-room frozen-expert attention surgery for Inkling 2 Mini (Pattern A, Option 1B).

Modifies ONLY the 8 physical attention blocks on slots r=2 (SWA-4K with extended
(16, 4096) relative bias) and r=4 (LSA with dynamic keep clamp(max(2048, 4%), 2048, 16384)
and learnable far-distance bias), keeping all 128 NVFP4 MoE experts, embeddings,
output head, loop controllers, and the 16 untouched attention blocks strictly frozen.

Supports:
  1. --verify-logits: exact stock 5:1 forward check against llama-server / GGUF.
  2. Online self-teacher distillation + long-range retrieval CE + DSpark tap MSE.
  3. Zero-secret public HF download (thinkingmachines/Inkling-2-Mini) or local --model-dir.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from safetensors import safe_open


MODE_GLOBAL = 0
MODE_SWA = 1
MODE_SWA_MID = 2
MODE_LSA = 3

E2M1_TABLE = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]


def lsa_n_keep_pad256(n_kv: int, keep_min: int, keep_frac: float, keep_max: int) -> int:
    """Exact mirror of llama.cpp `llama_inklsa_n_keep_for`: pad256(clamp(max(keep_min, floor(frac*n_kv)), keep_max))."""
    raw = max(int(keep_min), int(math.floor(float(keep_frac) * float(n_kv))))
    capped = min(raw, int(keep_max)) if int(keep_max) > 0 else raw
    return ((capped + 255) // 256) * 256


def rms_norm(x: torch.Tensor, weight: Optional[torch.Tensor], eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = (xf * inv).to(x.dtype)
    if weight is not None:
        y = y * weight.to(x.dtype)
    return y


def l2_clip(x: torch.Tensor, scale: Optional[torch.Tensor], threshold: float) -> torch.Tensor:
    if scale is not None:
        x = x * scale.to(x.dtype)
    norm = x.float().norm(dim=-1, keepdim=True) + 1e-6
    factor = torch.clamp(threshold / norm, max=1.0).to(x.dtype)
    return x * factor


def causal_static_sconv(x: torch.Tensor, weight_c1k: torch.Tensor) -> torch.Tensor:
    """x: [T, C], weight_c1k: [C, 1, K] -> [T, C] with residual and 1/sqrt(K+1)."""
    k = weight_c1k.shape[-1]
    c = x.shape[-1]
    xt = x.transpose(0, 1).unsqueeze(0)  # [1, C, T]
    x_pad = F.pad(xt, (k - 1, 0))
    conv_out = F.conv1d(x_pad, weight_c1k.to(x.dtype), groups=c)[0].transpose(0, 1)
    return (x + conv_out) * (1.0 / math.sqrt(k + 1))


def causal_dynamic_sconv(
    x: torch.Tensor,
    static_w_kc: torch.Tensor,
    dyn_proj_w: torch.Tensor,
    inp_for_dyn: torch.Tensor,
    n_heads: int,
) -> torch.Tensor:
    """x: [T, C], static_w_kc: [K, C] (lag 0..K-1), dyn_proj_w: [H*K, D_in], inp_for_dyn: [T, D_in]."""
    t_len, c = x.shape
    k = static_w_kc.shape[0]
    head_dim = c // n_heads
    # static_w[lag, ch] has lag 0 = current t, lag K-1 = t-(K-1); flip for conv1d causal order
    w_causal = static_w_kc.flip(0).transpose(0, 1).contiguous().unsqueeze(1)  # [C, 1, K]
    xt = x.transpose(0, 1).unsqueeze(0)
    x_pad = F.pad(xt, (k - 1, 0))
    out = F.conv1d(x_pad, w_causal.to(x.dtype), groups=c)[0].transpose(0, 1)

    dyn = F.linear(inp_for_dyn, dyn_proj_w.to(inp_for_dyn.dtype)).view(t_len, n_heads, k)
    x_h = x.view(t_len, n_heads, head_dim)
    for lag in range(k):
        tap = dyn[:, :, lag : lag + 1]  # [T, H, 1]
        if lag == 0:
            x_lag = x_h
        elif lag >= t_len:
            x_lag = torch.zeros_like(x_h)
        else:
            x_lag = F.pad(x_h[:-lag], (0, 0, 0, 0, lag, 0))
        out = out + (x_lag * tap).reshape(t_len, c)
    return (x + out) * (1.0 / math.sqrt(2 * k + 1))


def depth_mix(blocks: List[torch.Tensor], cur: torch.Tensor, query: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Attention-over-depth residual mixer. Returns [T, n_q, H]."""
    states = [rms_norm(b, None, eps).float() for b in blocks] + [rms_norm(cur, None, eps).float()]
    stacked = torch.stack(states, dim=1)  # [T, M, H]
    q = query.float()
    if q.ndim == 1:
        q = q.unsqueeze(0)  # [1, H]
    scale = 1.0 / math.sqrt(cur.shape[-1])
    scores = torch.einsum("tmh,qh->tqm", stacked, q) * scale
    w = F.softmax(scores, dim=-1)
    out = torch.einsum("tqm,tmh->tqh", w, stacked)
    return out.to(cur.dtype)


class FrozenNVFP4Experts(nn.Module):
    """Stores 128 NVFP4 or MXFP8 experts compactly and dequantizes chunks on the fly."""

    def __init__(
        self,
        w13_w: torch.Tensor,
        w13_scale: torch.Tensor,
        w13_outer: Optional[torch.Tensor],
        w2_w: torch.Tensor,
        w2_scale: torch.Tensor,
        w2_outer: Optional[torch.Tensor],
        situ_beta: float = 4.0,
        situ_linear_beta: float = 25.0,
        chunk_experts: int = 16,
    ):
        super().__init__()
        self.register_buffer("w13_w", w13_w, persistent=False)
        self.register_buffer("w13_scale", w13_scale, persistent=False)
        self.register_buffer("w13_outer", w13_outer, persistent=False)
        self.register_buffer("w2_w", w2_w, persistent=False)
        self.register_buffer("w2_scale", w2_scale, persistent=False)
        self.register_buffer("w2_outer", w2_outer, persistent=False)
        self.situ_beta = situ_beta
        self.situ_linear_beta = situ_linear_beta
        self.chunk_experts = chunk_experts

    @staticmethod
    @torch.no_grad()
    def _dequant_chunk(
        packed: torch.Tensor,
        scale: torch.Tensor,
        outer_f32: Optional[torch.Tensor],
        lut: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if outer_f32 is not None:
            # NVFP4: packed [E, R, C/2] uint8, scale [E, R, C/16] float8_e4m3fn, outer_f32 [E]
            e, r, c2 = packed.shape
            lo = lut[(packed & 0x0F).to(torch.int32)]
            hi = lut[(packed >> 4).to(torch.int32)]
            vals = torch.stack((lo, hi), dim=-1).reshape(e, r, c2 * 2)
            s = scale.to(torch.float32) * outer_f32.view(e, 1, 1)
            vals = vals.view(e, r, -1, 16) * s.unsqueeze(-1)
            return vals.reshape(e, r, c2 * 2).to(dtype)
        # MXFP8: packed [E, R, C] float8_e4m3fn, scale [E, R, C/32] uint8 (UE8M0: 2^(s - 127))
        e, r, c = packed.shape
        vals = packed.to(torch.float32)
        s = torch.ldexp(torch.ones(scale.shape, dtype=torch.float32, device=scale.device), scale.to(torch.int32) - 127)
        vals = vals.view(e, r, -1, 32) * s.unsqueeze(-1)
        return vals.reshape(e, r, c).to(dtype)

    def forward(
        self,
        x: torch.Tensor,
        top_idx: torch.Tensor,
        top_w: torch.Tensor,
        lut: torch.Tensor,
        token_chunk: int = 4096,
    ) -> torch.Tensor:
        t_len, hidden = x.shape
        if t_len > token_chunk:
            chunks = [
                self.forward(x[t0 : min(t0 + token_chunk, t_len)], top_idx[t0 : min(t0 + token_chunk, t_len)], top_w[t0 : min(t0 + token_chunk, t_len)], lut, token_chunk=token_chunk)
                for t0 in range(0, t_len, token_chunk)
            ]
            return torch.cat(chunks, dim=0)
        k_top = top_idx.shape[-1]
        n_exp = self.w13_w.shape[0]

        flat_exp = top_idx.reshape(-1)
        flat_tok = torch.arange(t_len, device=x.device).unsqueeze(1).expand(t_len, k_top).reshape(-1)
        flat_w = top_w.reshape(-1).float()

        order = torch.argsort(flat_exp, stable=True)
        sorted_exp = flat_exp[order]
        sorted_tok = flat_tok[order]
        sorted_w = flat_w[order]

        counts = torch.bincount(sorted_exp, minlength=n_exp)
        counts_cpu = counts.tolist()
        offsets = [0] * (n_exp + 1)
        acc = 0
        for i, cnt in enumerate(counts_cpu):
            acc += cnt
            offsets[i + 1] = acc

        # Atomic-free deterministic FP32 expert accumulation (eliminates CUDA index_add_ non-determinism
        # that otherwise injects noise at layer 0 and amplifies across 48 looped visits!).
        chunk_outs: List[torch.Tensor] = []
        beta = self.situ_beta
        lbeta = self.situ_linear_beta
        use_chunk_ckpt = torch.is_grad_enabled()

        for e0 in range(0, n_exp, self.chunk_experts):
            e1 = min(e0 + self.chunk_experts, n_exp)
            active = [e for e in range(e0, e1) if counts_cpu[e] > 0]
            if not active:
                continue
            s_start = offsets[active[0]]
            s_end = offsets[active[-1] + 1]
            chunk_toks = sorted_tok[s_start:s_end]
            chunk_w = sorted_w[s_start:s_end]
            chunk_x = x.index_select(0, chunk_toks)
            local_lens = [offsets[e + 1] - offsets[e] for e in active]
            idx_t = torch.tensor(active, device=x.device, dtype=torch.long)

            def _run_chunk(cx: torch.Tensor, cw: torch.Tensor, _idx=idx_t, _lens=local_lens) -> torch.Tensor:
                w13_c = self._dequant_chunk(
                    self.w13_w[_idx],
                    self.w13_scale[_idx],
                    self.w13_outer[_idx] if self.w13_outer is not None else None,
                    lut,
                    cx.dtype,
                )
                w2_c = self._dequant_chunk(
                    self.w2_w[_idx],
                    self.w2_scale[_idx],
                    self.w2_outer[_idx] if self.w2_outer is not None else None,
                    lut,
                    cx.dtype,
                )
                # Project w13 per active expert, fuse SITU in FP32 across entire chunk, then project w2
                gu_parts = []
                pos = 0
                for li, n_e in enumerate(_lens):
                    gu_parts.append(F.linear(cx[pos : pos + n_e], w13_c[li]))
                    pos += n_e
                gu_all = torch.cat(gu_parts, dim=0)
                g = gu_all[:, 0::2].float()
                u = gu_all[:, 1::2].float()
                act_all = ((beta * torch.tanh(g / beta) * torch.sigmoid(g)) * (lbeta * torch.tanh(u / lbeta))).to(cx.dtype)
                y_parts = []
                pos = 0
                for li, n_e in enumerate(_lens):
                    y_parts.append(F.linear(act_all[pos : pos + n_e], w2_c[li]))
                    pos += n_e
                return torch.cat(y_parts, dim=0).float() * cw.unsqueeze(-1)

            if use_chunk_ckpt:
                cy = checkpoint(_run_chunk, chunk_x, chunk_w, use_reentrant=False)
            else:
                cy = _run_chunk(chunk_x, chunk_w)
            chunk_outs.append(cy)

        all_cy = torch.cat(chunk_outs, dim=0)
        inv_order = torch.empty_like(order)
        inv_order[order] = torch.arange(order.numel(), device=order.device)
        out = all_cy.index_select(0, inv_order).view(t_len, k_top, hidden).sum(dim=1)
        return out.to(x.dtype)


class InklingAttentionBlock(nn.Module):
    """Single physical Inkling 2 Mini attention block (trainable on modified layers)."""

    def __init__(self, layer_idx: int, shared_norm: bool, d_model: int = 2304, n_head: int = 24, n_head_kv: int = 8, head_dim: int = 128, d_rel: int = 16, rel_extent: int = 1024, sconv_k: int = 4):
        super().__init__()
        self.layer_idx = layer_idx
        self.shared_norm = shared_norm
        self.d_model = d_model
        self.n_head = n_head
        self.n_head_kv = n_head_kv
        self.head_dim = head_dim
        self.d_rel = d_rel
        self.rel_extent = rel_extent

        if shared_norm:
            self.attn_norm = nn.Parameter(torch.empty(d_model, dtype=torch.bfloat16))
        else:
            self.q_input_norm = nn.Parameter(torch.empty(d_model, dtype=torch.bfloat16))
            self.k_input_norm = nn.Parameter(torch.empty(d_model, dtype=torch.bfloat16))
            self.v_input_norm = nn.Parameter(torch.empty(d_model, dtype=torch.bfloat16))

        self.wq = nn.Parameter(torch.empty(n_head * head_dim, d_model, dtype=torch.bfloat16))
        self.wk = nn.Parameter(torch.empty(n_head_kv * head_dim, d_model, dtype=torch.bfloat16))
        self.wv = nn.Parameter(torch.empty(n_head_kv * head_dim, d_model, dtype=torch.bfloat16))
        self.wo = nn.Parameter(torch.empty(d_model, n_head * head_dim, dtype=torch.bfloat16))
        self.w_gate = nn.Parameter(torch.empty(n_head * head_dim, d_model, dtype=torch.bfloat16))
        self.w_rel = nn.Parameter(torch.empty(n_head * d_rel, d_model, dtype=torch.bfloat16))
        self.w_sink = nn.Parameter(torch.empty(n_head, d_model, dtype=torch.bfloat16))

        self.q_clip = nn.Parameter(torch.empty(n_head, head_dim, dtype=torch.bfloat16))
        self.rel_clip = nn.Parameter(torch.empty(n_head, d_rel, dtype=torch.bfloat16))
        self.rel_bias = nn.Parameter(torch.empty(d_rel, rel_extent, dtype=torch.bfloat16))

        if shared_norm:
            self.k_sconv = nn.Parameter(torch.empty(n_head_kv * head_dim, 1, sconv_k, dtype=torch.bfloat16))
            self.v_sconv = nn.Parameter(torch.empty(n_head_kv * head_dim, 1, sconv_k, dtype=torch.bfloat16))
        else:
            self.k_static_w = nn.Parameter(torch.empty(sconv_k, n_head_kv * head_dim, dtype=torch.bfloat16))
            self.k_weight_proj = nn.Parameter(torch.empty(n_head_kv * sconv_k, d_model, dtype=torch.bfloat16))
            self.v_static_w = nn.Parameter(torch.empty(sconv_k, n_head_kv * head_dim, dtype=torch.bfloat16))
            self.v_weight_proj = nn.Parameter(torch.empty(n_head_kv * sconv_k, d_model, dtype=torch.bfloat16))

        self.attn_sconv = nn.Parameter(torch.empty(d_model, 1, sconv_k, dtype=torch.bfloat16))
        # Scalar far-distance bias applied to d >= rel_extent on LSA layers (0.0 for stock/SWA_MID)
        self.lsa_far_bias = nn.Parameter(torch.zeros(1, dtype=torch.float32), requires_grad=False)
        # Optional zero-init LoRA adapters on (wq, wk, wv, wo) so step 0 is bit-identical to pretrained
        self.lora_rank = 0
        self.lora_scale = 1.0
        self.lora_active = False
        self.lora_A = nn.ParameterDict()
        self.lora_B = nn.ParameterDict()

    def enable_lora(self, rank: int = 16, alpha: float = 16.0) -> None:
        if rank <= 0:
            return
        self.lora_rank = rank
        self.lora_scale = float(alpha) / float(rank)
        self.lora_active = True
        device = self.wq.device
        for name in ("wq", "wk", "wv", "wo"):
            w = getattr(self, name)
            out_f, in_f = w.shape
            a = torch.empty((rank, in_f), dtype=torch.float32, device=device)
            nn.init.kaiming_uniform_(a, a=math.sqrt(5))
            b = torch.zeros((out_f, rank), dtype=torch.float32, device=device)
            self.lora_A[name] = nn.Parameter(a, requires_grad=True)
            self.lora_B[name] = nn.Parameter(b, requires_grad=True)

    def _proj(self, x: torch.Tensor, name: str) -> torch.Tensor:
        w = getattr(self, name)
        y = F.linear(x, w.to(x.dtype))
        if self.lora_active and name in self.lora_A:
            a = self.lora_A[name].to(x.dtype)
            b = self.lora_B[name].to(x.dtype)
            y = y + F.linear(F.linear(x, a), b) * self.lora_scale
        return y

    def merged_weight_cpu(self, name: str, dtype: torch.dtype) -> torch.Tensor:
        w = getattr(self, name).detach().float()
        if self.lora_rank > 0 and name in self.lora_A:
            delta = (self.lora_B[name].detach().float() @ self.lora_A[name].detach().float()) * self.lora_scale
            w = w + delta
        return w.to("cpu", dtype=dtype)

    def extend_rel_bias(self, new_extent: int, init_mode: str = "tail", init_scale: float = 1.0, far_offset: float = 0.0) -> None:
        old = self.rel_bias.detach().float()  # [16, old_E]
        old_e = old.shape[1]
        if new_extent == old_e:
            return
        new_b = torch.zeros((old.shape[0], new_extent), dtype=torch.float32, device=old.device)
        new_b[:, :old_e] = old
        if init_mode == "tail":
            # Smooth continuation from edge-of-window d=1023 vector
            tail = old[:, old_e - 1 : old_e] * init_scale
            new_b[:, old_e:] = tail
        elif init_mode == "zero":
            new_b[:, old_e:] = 0.0
        else:
            raise ValueError(f"Unknown init_mode={init_mode}")
        self.rel_bias = nn.Parameter(new_b.to(self.rel_bias.dtype))
        self.rel_extent = new_extent
        if far_offset != 0.0:
            self.lsa_far_bias = nn.Parameter(torch.tensor([far_offset], dtype=torch.float32, device=old.device))

    def enable_lsa_qgate(self) -> None:
        """Append 1 zero-initialized query-dependent far-distance column (16, 1025) for MODE_LSA (d >= 1024)."""
        old = self.rel_bias.detach().float()
        if old.shape[1] == self.rel_extent + 1:
            self.rel_bias = nn.Parameter(old)
            return
        assert old.shape[1] == self.rel_extent, f"Unexpected LSA rel_bias shape {tuple(old.shape)} (rel_extent={self.rel_extent})"
        far_col = torch.zeros((old.shape[0], 1), dtype=torch.float32, device=old.device)
        self.rel_bias = nn.Parameter(torch.cat([old, far_col], dim=1))

    def snapshot_cpu(self) -> Dict[str, torch.Tensor]:
        return {k: v.detach().to("cpu", copy=True) for k, v in self.named_parameters()}

    def forward_attn(
        self,
        inputs: List[torch.Tensor],
        mode: int,
        tau: torch.Tensor,
        q_blk: int = 256,
        swa_window: int = 1024,
        swa_mid_window: int = 4096,
        lsa_keep_min: int = 2048,
        lsa_keep_frac: float = 0.04,
        lsa_keep_max: int = 16384,
        lsa_block: int = 64,
        lsa_sinks: int = 128,
        lsa_exec_mode: str = "mixed",
        lsa_vote_blk: int = 8,
        lsa_sparse_from: int = -1,
        qk_clip_thr: float = 22.627416997969522,
        rel_clip_thr: float = 8.0,
        has_messages: bool = False,
        stats_out: Optional[Dict[str, float]] = None,
    ) -> torch.Tensor:
        if self.shared_norm and has_messages:
            x0 = rms_norm(inputs[0], self.attn_norm)
            x1 = rms_norm(inputs[1], self.attn_norm)
            x2 = rms_norm(inputs[2], self.attn_norm)
        elif self.shared_norm:
            x0 = rms_norm(inputs[0], self.attn_norm)
            x1 = x2 = x0
        else:
            x0 = rms_norm(inputs[0], self.q_input_norm)
            x1 = rms_norm(inputs[1], self.k_input_norm)
            x2 = rms_norm(inputs[2], self.v_input_norm)

        t_len = x0.shape[0]
        dtype = x0.dtype

        q = self._proj(x0, "wq")
        r = F.linear(x0, self.w_rel.to(dtype))
        sinks = F.linear(x0, self.w_sink.to(dtype))  # [T, H]
        gate = F.linear(x0, self.w_gate.to(dtype))
        k = self._proj(x1, "wk")
        v = self._proj(x2, "wv")

        if self.shared_norm:
            k = causal_static_sconv(k, self.k_sconv)
            v = causal_static_sconv(v, self.v_sconv)
        else:
            k = causal_dynamic_sconv(k, self.k_static_w, self.k_weight_proj, x1, self.n_head_kv)
            v = causal_dynamic_sconv(v, self.v_static_w, self.v_weight_proj, x2, self.n_head_kv)

        q = l2_clip(q.view(t_len, self.n_head, self.head_dim), self.q_clip, qk_clip_thr)
        k = l2_clip(k.view(t_len, self.n_head_kv, self.head_dim), None, qk_clip_thr)
        v = rms_norm(v.view(t_len, self.n_head_kv, self.head_dim), None, 1e-6)
        r = l2_clip(r.view(t_len, self.n_head, self.d_rel), self.rel_clip, rel_clip_thr)

        is_swa = mode in (MODE_SWA, MODE_SWA_MID)
        if not is_swa:
            q = q * tau.to(q.dtype)
            r = r * tau.to(r.dtype)

        # Pad relative bias table once: [16, E+1] (compute per-tile [H, Bq, E+1] to avoid 3+ GiB peak at T=8K).
        # On MODE_LSA with learned query-dependent far column (shape [16, swa_window + 1]), use it directly!
        has_qgate = (mode == MODE_LSA and self.rel_bias.shape[1] == swa_window + 1)
        b_pad = self.rel_bias.float() if has_qgate else F.pad(self.rel_bias.float(), (0, 1), value=0.0)  # [16, E+1]
        use_fb = (mode == MODE_LSA) or (mode == MODE_SWA_MID and (self.lsa_far_bias.requires_grad or self.lsa_far_bias.item() != 0.0))
        fb_val = self.lsa_far_bias.float() if use_fb else None
        e_near = min(swa_window, b_pad.shape[1] - 1)

        if stats_out is not None and "_diag_rel1023" in stats_out:
            with torch.no_grad():
                b_1023 = b_pad[:, min(1023, b_pad.shape[1] - 2)]
                diag_t = torch.einsum("thd,d->th", r.float(), b_1023) - sinks.float()
                stats_out["_diag_rel1023"] = float(diag_t.mean().item())

        # Prepare K/V in [H, T, D] (repeat_interleave for GQA)
        rep = self.n_head // self.n_head_kv
        k_h = k.permute(1, 0, 2).repeat_interleave(rep, dim=0)  # [H, T, D]
        v_h = v.permute(1, 0, 2).repeat_interleave(rep, dim=0)  # [H, T, D]
        q_h = q.permute(1, 0, 2)  # [H, T, D]

        # Precompute LSA block keys if needed (exact llama.cpp INKLSA-SJ mean-pooled B=64 key index)
        k_blk_h = None
        if mode == MODE_LSA and lsa_exec_mode != "dense":
            n_blk_tot = t_len // lsa_block
            if n_blk_tot > 0:
                k_trim = k[: n_blk_tot * lsa_block].view(n_blk_tot, lsa_block, self.n_head_kv, self.head_dim)
                k_blk_kv = k_trim.float().mean(dim=1)  # [n_blk_tot, H_kv, D]
                k_blk_h = k_blk_kv.permute(1, 0, 2).repeat_interleave(rep, dim=0)  # [H, n_blk_tot, D]

        # Determine exact boundary where INKLSA-SJ sparse decode starts:
        # - "dense": 100% dense causal (exact llama.cpp prefill for T > 8)
        # - "sparse_decode": exact T<=lsa_vote_blk sparse voting from lsa_sparse_from (default 0)
        # - "mixed": dense prefill on prompt (< sparse_cut) + exact T<=lsa_vote_blk sparse decode on tail/answer
        vote_blk = max(1, min(8, int(lsa_vote_blk)))
        if mode == MODE_LSA:
            if lsa_exec_mode == "dense":
                sparse_cut = t_len
            elif lsa_exec_mode == "sparse_decode":
                sparse_cut = max(0, int(lsa_sparse_from)) if lsa_sparse_from >= 0 else 0
            else:  # "mixed"
                if lsa_sparse_from >= 0:
                    sparse_cut = min(t_len, max(int(lsa_sparse_from), t_len - 2048))
                else:
                    sparse_cut = max(0, t_len - min(1024, t_len // 4))
        else:
            sparse_cut = t_len

        scale = 1.0 / math.sqrt(self.head_dim)
        extent = b_pad.shape[1] - 1
        out_chunks = []
        far_mass_sum = 0.0
        mid_mass_sum = 0.0
        far4k_mass_sum = 0.0
        far_q_count = 0
        nested_ckpt = torch.is_grad_enabled() and t_len >= 2048

        def _attn_tile_core(
            qt_a: torch.Tensor,
            kt_a: torch.Tensor,
            vt_a: torch.Tensor,
            r_tile_a: torch.Tensor,
            s_tile_a: torch.Tensor,
            b_pad_a: torch.Tensor,
            fb_a: Optional[torch.Tensor],
            d_idx_a: torch.Tensor,
            valid_a: torch.Tensor,
        ) -> torch.Tensor:
            rt_a = torch.einsum("bhd,de->hbe", r_tile_a.float(), b_pad_a) - s_tile_a.float().transpose(0, 1).unsqueeze(-1)
            if fb_a is not None:
                rt_a = torch.cat([rt_a[:, :, :e_near], rt_a[:, :, e_near:] + fb_a], dim=-1)
            scores_a = torch.bmm(qt_a.float(), kt_a.float().transpose(1, 2)) * scale
            d_exp_a = d_idx_a.unsqueeze(0).expand(self.n_head, -1, -1)
            bias_a = torch.gather(rt_a, 2, d_exp_a)
            scores_a = (scores_a + bias_a).masked_fill(~valid_a.unsqueeze(0), -1e9)
            m_a = torch.maximum(scores_a.max(dim=-1, keepdim=True).values, torch.zeros_like(scores_a[..., :1]))
            exp_a = torch.exp(scores_a - m_a) * valid_a.unsqueeze(0).to(scores_a.dtype)
            probs_a = exp_a / (exp_a.sum(dim=-1, keepdim=True) + torch.exp(-m_a))
            return torch.bmm(probs_a.to(vt_a.dtype), vt_a)

        def _lsa_sparse_tile_core(
            q_tile_s: torch.Tensor,
            k_full_s: torch.Tensor,
            v_full_s: torch.Tensor,
            r_tile_s: torch.Tensor,
            s_tile_s: torch.Tensor,
            b_pad_s: torch.Tensor,
            fb_s: Optional[torch.Tensor],
            q0_s: int,
            q1_s: int,
        ) -> torch.Tensor:
            """Exact llama.cpp INKLSA-SJ T<=8 sparse decode over micro-groups [g0, g1) inside [q0_s, q1_s)."""
            sub_outs: List[torch.Tensor] = []
            b_lo = lsa_sinks // lsa_block
            n_win_blks = (swa_window + lsa_block - 1) // lsa_block
            for g0 in range(q0_s, q1_s, vote_blk):
                g1 = min(g0 + vote_blk, q1_s)
                loc0 = g0 - q0_s
                loc1 = g1 - q0_s
                qg = q_tile_s[:, loc0:loc1, :]
                rg = r_tile_s[loc0:loc1]
                sg = s_tile_s[loc0:loc1]
                q_pos_g = torch.arange(g0, g1, device=x0.device, dtype=torch.long)

                # Exact llama.cpp pad256 n_kv, n_keep(n_kv), nk_far, and b_hi = (p0 - window + 1) // B
                n_kv_g = ((g1 + 255) // 256) * 256
                n_keep_g = lsa_n_keep_pad256(n_kv_g, lsa_keep_min, lsa_keep_frac, lsa_keep_max)
                n_fix_sj = lsa_sinks + swa_window
                nk_far_g = ((n_keep_g - n_fix_sj) // lsa_block) if n_keep_g > n_fix_sj else 0
                n_blk_g = n_kv_g // lsa_block
                b_hi = max(b_lo, (g0 - swa_window + 1) // lsa_block)
                n_elig = max(0, min(b_hi, k_blk_h.shape[1] if k_blk_h is not None else 0) - b_lo)

                use_sparse = (
                    k_blk_h is not None
                    and n_kv_g > n_keep_g
                    and nk_far_g >= 1
                    and n_elig > nk_far_g
                    and n_blk_g > nk_far_g + b_lo + n_win_blks
                )
                if not use_sparse:
                    k_pos_g = torch.arange(0, g1, device=x0.device, dtype=torch.long)
                    kg = k_full_s[:, :g1, :]
                    vg = v_full_s[:, :g1, :]
                else:
                    with torch.no_grad():
                        b_hi_clamped = b_lo + n_elig
                        kb_elig = k_blk_h[:, b_lo:b_hi_clamped, :]  # [H, n_elig, D]
                        sc_blk = torch.bmm(qg.float(), kb_elig.transpose(1, 2)) * scale  # [H, T_g, n_elig]
                        votes = F.softmax(sc_blk, dim=-1).sum(dim=(0, 1))  # [n_elig]
                        top_b = torch.topk(votes, k=nk_far_g, largest=True, sorted=False).indices + b_lo
                        top_b = torch.sort(top_b).values
                        far_pos = (
                            top_b.unsqueeze(1) * lsa_block
                            + torch.arange(lsa_block, device=x0.device, dtype=torch.long).unsqueeze(0)
                        ).reshape(-1)
                        sink_pos = torch.arange(0, min(lsa_sinks, g1), device=x0.device, dtype=torch.long)
                        near_pos = torch.arange(b_hi_clamped * lsa_block, g1, device=x0.device, dtype=torch.long)
                        k_pos_g = torch.cat([sink_pos, far_pos, near_pos], dim=0)
                    kg = k_full_s.index_select(1, k_pos_g)
                    vg = v_full_s.index_select(1, k_pos_g)

                dist_g = q_pos_g[:, None] - k_pos_g[None, :]
                valid_g = dist_g >= 0
                d_idx_g = torch.clamp(dist_g, min=0, max=extent)
                sub_outs.append(_attn_tile_core(qg, kg, vg, rg, sg, b_pad_s, fb_s, d_idx_g, valid_g))
            return torch.cat(sub_outs, dim=1)

        # Build tile boundaries aligned with sparse_cut so dense prefill and sparse decode never mix in one tile
        tile_bounds: List[Tuple[int, int]] = []
        q_cur_pos = 0
        while q_cur_pos < t_len:
            q_next = min(q_cur_pos + q_blk, t_len)
            if mode == MODE_LSA and q_cur_pos < sparse_cut < q_next:
                q_next = sparse_cut
            tile_bounds.append((q_cur_pos, q_next))
            q_cur_pos = q_next

        for q0, q1 in tile_bounds:
            qt = q_h[:, q0:q1, :]  # [H, Bq, D]
            r_tile = r[q0:q1]      # [Bq, H, 16]
            s_tile = sinks[q0:q1]  # [Bq, H]
            q_pos = torch.arange(q0, q1, device=x0.device, dtype=torch.long)

            if mode == MODE_LSA and q0 >= sparse_cut and lsa_exec_mode != "dense":
                # Exact llama.cpp T<=8 sparse decode micro-groups (decoupled from q_blk!)
                if nested_ckpt:
                    out_q = checkpoint(
                        _lsa_sparse_tile_core, qt, k_h, v_h, r_tile, s_tile, b_pad, fb_val, q0, q1, use_reentrant=False
                    )
                else:
                    out_q = _lsa_sparse_tile_core(qt, k_h, v_h, r_tile, s_tile, b_pad, fb_val, q0, q1)
                if stats_out is not None:
                    with torch.no_grad():
                        eligible_q = q_pos >= 1024
                        n_eq = int(eligible_q.sum().item())
                        if n_eq > 0:
                            k_pos_d = torch.arange(0, q1, device=x0.device, dtype=torch.long)
                            dist_d = q_pos[:, None] - k_pos_d[None, :]
                            valid_d = dist_d >= 0
                            d_idx_d = torch.clamp(dist_d, min=0, max=extent)
                            rt_d = torch.einsum("bhd,de->hbe", r_tile.float(), b_pad) - s_tile.float().transpose(0, 1).unsqueeze(-1)
                            if fb_val is not None:
                                rt_d = torch.cat([rt_d[:, :, :e_near], rt_d[:, :, e_near:] + fb_val], dim=-1)
                            sc_d = torch.bmm(qt.float(), k_h[:, :q1, :].float().transpose(1, 2)) * scale
                            sc_d = (sc_d + torch.gather(rt_d, 2, d_idx_d.unsqueeze(0).expand(self.n_head, -1, -1))).masked_fill(~valid_d.unsqueeze(0), -1e9)
                            m_d = torch.maximum(sc_d.max(dim=-1, keepdim=True).values, torch.zeros_like(sc_d[..., :1]))
                            ex_d = torch.exp(sc_d - m_d) * valid_d.unsqueeze(0).to(sc_d.dtype)
                            pr_d = ex_d / (ex_d.sum(dim=-1, keepdim=True) + torch.exp(-m_d))
                            far_mask = valid_d & (dist_d >= 1024)
                            mid_mask = valid_d & (dist_d >= 1024) & (dist_d < 4096)
                            f4k_mask = valid_d & (dist_d >= 4096)
                            far_mass_sum += float((pr_d[:, eligible_q, :] * far_mask[eligible_q].unsqueeze(0)).sum().item()) / self.n_head
                            mid_mass_sum += float((pr_d[:, eligible_q, :] * mid_mask[eligible_q].unsqueeze(0)).sum().item()) / self.n_head
                            far4k_mass_sum += float((pr_d[:, eligible_q, :] * f4k_mask[eligible_q].unsqueeze(0)).sum().item()) / self.n_head
                            far_q_count += n_eq
                out_chunks.append(out_q.permute(1, 0, 2).reshape(q1 - q0, self.n_head * self.head_dim))
                continue

            if mode == MODE_SWA:
                k0 = max(0, q0 - (swa_window - 1))
                k_pos = torch.arange(k0, q1, device=x0.device, dtype=torch.long)
                kt = k_h[:, k0:q1, :]
                vt = v_h[:, k0:q1, :]
                dist = q_pos[:, None] - k_pos[None, :]  # [Bq, Bk]
                valid = (dist >= 0) & (dist < swa_window)
            elif mode == MODE_SWA_MID:
                k0 = max(0, q0 - (swa_mid_window - 1))
                k_pos = torch.arange(k0, q1, device=x0.device, dtype=torch.long)
                kt = k_h[:, k0:q1, :]
                vt = v_h[:, k0:q1, :]
                dist = q_pos[:, None] - k_pos[None, :]
                valid = (dist >= 0) & (dist < swa_mid_window)
            elif mode in (MODE_GLOBAL, MODE_LSA):
                # MODE_LSA dense prefill (matches llama.cpp T > 8 prefill exactly!)
                k_pos = torch.arange(0, q1, device=x0.device, dtype=torch.long)
                kt = k_h[:, :q1, :]
                vt = v_h[:, :q1, :]
                dist = q_pos[:, None] - k_pos[None, :]
                valid = dist >= 0
            else:
                raise ValueError(f"Unknown mode {mode}")

            d_idx = torch.clamp(dist, min=0, max=extent)

            if stats_out is not None and mode in (MODE_SWA_MID, MODE_LSA):
                with torch.no_grad():
                    eligible_q = q_pos >= 1024
                    n_eq = int(eligible_q.sum().item())
                    if n_eq > 0:
                        rt_d = torch.einsum("bhd,de->hbe", r_tile.float(), b_pad) - s_tile.float().transpose(0, 1).unsqueeze(-1)
                        if fb_val is not None:
                            rt_d = torch.cat([rt_d[:, :, :e_near], rt_d[:, :, e_near:] + fb_val], dim=-1)
                        sc_d = torch.bmm(qt.float(), kt.float().transpose(1, 2)) * scale
                        sc_d = (sc_d + torch.gather(rt_d, 2, d_idx.unsqueeze(0).expand(self.n_head, -1, -1))).masked_fill(~valid.unsqueeze(0), -1e9)
                        m_d = torch.maximum(sc_d.max(dim=-1, keepdim=True).values, torch.zeros_like(sc_d[..., :1]))
                        ex_d = torch.exp(sc_d - m_d) * valid.unsqueeze(0).to(sc_d.dtype)
                        pr_d = ex_d / (ex_d.sum(dim=-1, keepdim=True) + torch.exp(-m_d))
                        far_mask = valid & (dist >= 1024)
                        mid_mask = valid & (dist >= 1024) & (dist < 4096)
                        f4k_mask = valid & (dist >= 4096)
                        far_mass_sum += float((pr_d[:, eligible_q, :] * far_mask[eligible_q].unsqueeze(0)).sum().item()) / self.n_head
                        mid_mass_sum += float((pr_d[:, eligible_q, :] * mid_mask[eligible_q].unsqueeze(0)).sum().item()) / self.n_head
                        far4k_mass_sum += float((pr_d[:, eligible_q, :] * f4k_mask[eligible_q].unsqueeze(0)).sum().item()) / self.n_head
                        far_q_count += n_eq

            if nested_ckpt:
                out_q = checkpoint(
                    _attn_tile_core, qt, kt, vt, r_tile, s_tile, b_pad, fb_val, d_idx, valid, use_reentrant=False
                )
            else:
                out_q = _attn_tile_core(qt, kt, vt, r_tile, s_tile, b_pad, fb_val, d_idx, valid)
            out_chunks.append(out_q.permute(1, 0, 2).reshape(q1 - q0, self.n_head * self.head_dim))

        if stats_out is not None and far_q_count > 0 and mode in (MODE_SWA_MID, MODE_LSA):
            key_prefix = "swa_mid" if mode == MODE_SWA_MID else "lsa"
            stats_out[f"{key_prefix}_far_sum"] = stats_out.get(f"{key_prefix}_far_sum", 0.0) + far_mass_sum
            stats_out[f"{key_prefix}_mid_sum"] = stats_out.get(f"{key_prefix}_mid_sum", 0.0) + mid_mass_sum
            stats_out[f"{key_prefix}_f4k_sum"] = stats_out.get(f"{key_prefix}_f4k_sum", 0.0) + far4k_mass_sum
            stats_out[f"{key_prefix}_q_cnt"] = stats_out.get(f"{key_prefix}_q_cnt", 0.0) + far_q_count

        fa_out = torch.cat(out_chunks, dim=0)  # [T, H*D]
        gated = fa_out * torch.sigmoid(gate.float()).to(fa_out.dtype)
        proj = self._proj(gated, "wo")
        return causal_static_sconv(proj, self.attn_sconv)


class InklingLayer(nn.Module):
    def __init__(self, ip: int, shared_norm: bool):
        super().__init__()
        self.ip = ip
        self.attn = InklingAttentionBlock(ip, shared_norm=shared_norm)
        # Non-attention weights stored as frozen buffers
        self.experts: Optional[FrozenNVFP4Experts] = None

    def set_frozen(self, name: str, tensor: torch.Tensor) -> None:
        self.register_buffer(name, tensor, persistent=False)

    def forward_visit(
        self,
        cur: torch.Tensor,
        blocks: List[torch.Tensor],
        mode: int,
        tau: torch.Tensor,
        lut: torch.Tensor,
        messages: Optional[torch.Tensor],
        q_blk: int,
        stats_out: Optional[Dict[str, float]] = None,
        lsa_cfg: Optional[Dict[str, float]] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        inp_sa = cur
        if self.ip > 0:
            mixed = depth_mix(blocks, cur, self.attn_res_query)
            if self.attn.shared_norm:
                inputs = [mixed[:, 0], mixed[:, 0], mixed[:, 0]]
            else:
                inputs = [mixed[:, 0], mixed[:, 1], mixed[:, 2]]
        else:
            inputs = [cur, cur, cur]

        if messages is not None:
            inputs = [
                self._control(inputs[0], messages[:, 0], self.ctrl_q_down, self.ctrl_q_gain, self.ctrl_q_forget),
                self._control(inputs[1], messages[:, 1], self.ctrl_k_down, self.ctrl_k_gain, self.ctrl_k_forget),
                self._control(inputs[2], messages[:, 2], self.ctrl_v_down, self.ctrl_v_gain, self.ctrl_v_forget),
            ]

        lc = lsa_cfg or {}
        attn_out = self.attn.forward_attn(
            inputs=inputs,
            mode=mode,
            tau=tau,
            q_blk=q_blk,
            lsa_keep_min=int(lc.get("lsa_keep_min", 2048)),
            lsa_keep_frac=float(lc.get("lsa_keep_frac", 0.04)),
            lsa_keep_max=int(lc.get("lsa_keep_max", 16384)),
            lsa_block=int(lc.get("lsa_block", 64)),
            lsa_sinks=int(lc.get("lsa_sinks", 128)),
            lsa_exec_mode=str(lc.get("lsa_exec_mode", "mixed")),
            lsa_vote_blk=int(lc.get("lsa_vote_blk", 8)),
            lsa_sparse_from=int(lc.get("lsa_sparse_from", -1)),
            has_messages=(messages is not None),
            stats_out=stats_out,
        )

        pushed_block = None
        if self.ip % 6 == 0:
            pushed_block = inp_sa
            cur = attn_out
            cur_blocks = blocks + [inp_sa]
        else:
            cur = inp_sa + attn_out
            cur_blocks = blocks

        ffn_inp = cur
        h = depth_mix(cur_blocks, cur, self.ffn_res_query)[:, 0]
        if messages is not None:
            h = self._control(h, messages[:, 3], self.ctrl_m_down, self.ctrl_m_gain, self.ctrl_m_forget)
        h = rms_norm(h, self.mlp_norm)

        probs = torch.sigmoid(F.linear(h.float(), self.gate_weight.float()))
        sel_scores = probs + self.gate_bias.float()
        top_idx = torch.topk(sel_scores, k=8, dim=-1).indices
        top_w = probs.gather(-1, top_idx)
        top_w = (top_w / (top_w.sum(dim=-1, keepdim=True) + 1e-20)) * 8.0

        ffn_out = self.experts(h, top_idx, top_w, lut)
        ffn_out = causal_static_sconv(ffn_out, self.mlp_sconv)
        cur = ffn_inp + ffn_out
        return cur, pushed_block

    @staticmethod
    def _control(cur: torch.Tensor, msg: torch.Tensor, down_w: torch.Tensor, gain_w: torch.Tensor, forget_w: torch.Tensor) -> torch.Tensor:
        g_in = torch.cat([rms_norm(cur, None), rms_norm(msg, None)], dim=-1)
        gate = F.linear(g_in, down_w.to(g_in.dtype))
        gain = torch.tanh(F.linear(gate, gain_w.to(gate.dtype)))
        forget = torch.tanh(F.linear(gate, forget_w.to(gate.dtype)))
        return cur - forget * cur + gain * msg


class Inkling2MiniSurgeryModel(nn.Module):
    def __init__(self, model_dir: Path, device: torch.device, chunk_experts: int = 16):
        super().__init__()
        with open(model_dir / "config.json", encoding="utf-8") as f:
            cfg = json.load(f)
        tc = cfg["text_config"]
        self.hidden_size = tc["hidden_size"]
        self.n_phys = tc["num_hidden_layers"]
        self.unpadded_vocab = tc["unpadded_vocab_size"]
        self.softcap = float(tc["final_logit_softcapping"])
        lc = tc["loop_config"]
        self.core_start = lc["core_start"]
        self.core_end = lc["core_end"]
        self.n_passes = lc["num_passes"]
        local_set = set(tc["local_layer_ids"])

        self.register_buffer("e2m1_lut", torch.tensor(E2M1_TABLE, dtype=torch.float32, device=device), persistent=False)
        self.layers = nn.ModuleList([InklingLayer(ip, shared_norm=(ip in local_set)) for ip in range(self.n_phys)])

        st_path = model_dir / "model-00001-of-00001.safetensors"
        t0 = time.time()
        with safe_open(str(st_path), framework="pt", device="cpu") as sf:
            self.register_buffer("embed_w", sf.get_tensor("model.llm.embed.weight").to(device), persistent=False)
            self.register_buffer("embed_norm_w", sf.get_tensor("model.llm.embed_norm.weight").to(device), persistent=False)
            self.register_buffer("out_norm_w", sf.get_tensor("model.llm.norm.weight").to(device), persistent=False)
            self.register_buffer("out_res_q", sf.get_tensor("model.llm.attn_res.output_query").to(device), persistent=False)
            # Slice unpadded rows immediately to save memory
            self.register_buffer("unembed_w", sf.get_tensor("model.llm.unembed.weight")[: self.unpadded_vocab].contiguous().to(device), persistent=False)

            cp_q = sf.get_tensor("model.llm.middle_cycle_cross_pass_queries").to(device)
            cp_kv = sf.get_tensor("model.llm.middle_cycle_cross_pass_kv_queries").to(device)
            n_core = self.core_end - self.core_start
            msg_q = []
            for i in range(n_core):
                msg_q.append(torch.stack([cp_q[2 * i], cp_kv[2 * i], cp_kv[2 * i + 1], cp_q[2 * i + 1]], dim=0))
            self.register_buffer("msg_queries", torch.stack(msg_q, dim=0), persistent=False)  # [12, 4, H]

            for ip in range(self.n_phys):
                p = f"model.llm.layers.{ip}"
                layer = self.layers[ip]
                a = layer.attn
                if a.shared_norm:
                    a.attn_norm.data.copy_(sf.get_tensor(f"{p}.attn_norm.weight"))
                    a.k_sconv.data.copy_(sf.get_tensor(f"{p}.attn.k_sconv.weight"))
                    a.v_sconv.data.copy_(sf.get_tensor(f"{p}.attn.v_sconv.weight"))
                else:
                    a.q_input_norm.data.copy_(sf.get_tensor(f"{p}.q_input_norm.weight"))
                    a.k_input_norm.data.copy_(sf.get_tensor(f"{p}.k_input_norm.weight"))
                    a.v_input_norm.data.copy_(sf.get_tensor(f"{p}.v_input_norm.weight"))
                    a.k_static_w.data.copy_(sf.get_tensor(f"{p}.attn.k_sconv.static_w"))
                    a.k_weight_proj.data.copy_(sf.get_tensor(f"{p}.attn.k_sconv.weight_proj"))
                    a.v_static_w.data.copy_(sf.get_tensor(f"{p}.attn.v_sconv.static_w"))
                    a.v_weight_proj.data.copy_(sf.get_tensor(f"{p}.attn.v_sconv.weight_proj"))

                a.wq.data.copy_(sf.get_tensor(f"{p}.attn.wq_du.weight"))
                a.wk.data.copy_(sf.get_tensor(f"{p}.attn.wk_dv.weight"))
                a.wv.data.copy_(sf.get_tensor(f"{p}.attn.wv_dv.weight"))
                a.wo.data.copy_(sf.get_tensor(f"{p}.attn.wo_ud.weight"))
                a.w_gate.data.copy_(sf.get_tensor(f"{p}.attn.gate_attn.weight"))
                a.w_rel.data.copy_(sf.get_tensor(f"{p}.attn.wr_du.weight"))
                a.w_sink.data.copy_(sf.get_tensor(f"{p}.attn.attn_sink_proj.weight"))
                a.q_clip.data.copy_(sf.get_tensor(f"{p}.attn.q_l2_clip.scale"))
                a.rel_clip.data.copy_(sf.get_tensor(f"{p}.attn.rel_l2_clip.scale"))
                a.rel_bias.data.copy_(sf.get_tensor(f"{p}.attn.rel_logits_proj.proj"))
                a.attn_sconv.data.copy_(sf.get_tensor(f"{p}.attn_sconv.weight"))
                a.to(device)

                if ip > 0:
                    layer.set_frozen("attn_res_query", sf.get_tensor(f"model.llm.attn_res.attn_queries.{ip - 1}").to(device))
                layer.set_frozen("ffn_res_query", sf.get_tensor(f"model.llm.attn_res.mlp_queries.{ip}").to(device))
                layer.set_frozen("mlp_norm", sf.get_tensor(f"{p}.mlp_norm.weight").to(device))
                layer.set_frozen("mlp_sconv", sf.get_tensor(f"{p}.mlp_sconv.weight").to(device))
                layer.set_frozen("gate_weight", sf.get_tensor(f"{p}.mlp.gate.weight").to(device))
                layer.set_frozen("gate_bias", sf.get_tensor(f"{p}.mlp.gate.bias").to(device))

                if self.core_start <= ip < self.core_end:
                    for c_short, c_hf in (("q", "attn"), ("k", "k"), ("v", "v"), ("m", "mlp")):
                        layer.set_frozen(f"ctrl_{c_short}_down", sf.get_tensor(f"{p}.controllers.{c_hf}.down_weight").to(device))
                        layer.set_frozen(f"ctrl_{c_short}_gain", sf.get_tensor(f"{p}.controllers.{c_hf}.gain_weight").to(device))
                        layer.set_frozen(f"ctrl_{c_short}_forget", sf.get_tensor(f"{p}.controllers.{c_hf}.forget_weight").to(device))

                sf_keys = set(sf.keys())
                amax13_k = f"{p}.mlp.experts.w13_weight_amax"
                if amax13_k in sf_keys:
                    w13_amax = sf.get_tensor(amax13_k).float()
                    w13_den = sf.get_tensor(f"{p}.mlp.experts.w13_weight_outer_scale_denominator").float().item()
                    w2_amax = sf.get_tensor(f"{p}.mlp.experts.w2_weight_amax").float()
                    w2_den = sf.get_tensor(f"{p}.mlp.experts.w2_weight_outer_scale_denominator").float().item()
                    w13_outer = (w13_amax / w13_den).to(device)
                    w2_outer = (w2_amax / w2_den).to(device)
                else:
                    w13_outer = None
                    w2_outer = None
                layer.experts = FrozenNVFP4Experts(
                    w13_w=sf.get_tensor(f"{p}.mlp.experts.w13_weight").to(device),
                    w13_scale=sf.get_tensor(f"{p}.mlp.experts.w13_weight_scale").to(device),
                    w13_outer=w13_outer,
                    w2_w=sf.get_tensor(f"{p}.mlp.experts.w2_weight").to(device),
                    w2_scale=sf.get_tensor(f"{p}.mlp.experts.w2_weight_scale").to(device),
                    w2_outer=w2_outer,
                    chunk_experts=chunk_experts,
                )

        # Freeze everything by default
        for param in self.parameters():
            param.requires_grad_(False)
        vram_str = (
            f"{torch.cuda.memory_allocated(device) / (1024**3):.2f} GiB"
            if device.type == "cuda"
            else "cpu"
        )
        print(
            f"[load] Inkling 2 Mini loaded in {time.time() - t0:.1f}s | VRAM allocated: {vram_str}",
            flush=True,
        )

    def forward_sequence(
        self,
        input_ids: torch.Tensor,
        layer_modes: List[int],
        use_checkpoint: bool = False,
        q_blk: int = 256,
        tap_visits: Tuple[int, ...] = (5, 23, 41),
        stats_out: Optional[Dict[str, float]] = None,
        lsa_cfg: Optional[Dict[str, float]] = None,
    ) -> Tuple[torch.Tensor, Dict[int, torch.Tensor]]:
        """Run full 48-visit forward pass. Returns (hidden [T, H], {visit_idx: hidden [T, H]})."""
        t_len = input_ids.shape[0]
        eff_q_blk = min(q_blk, 256) if t_len >= 49152 else q_blk
        device = input_ids.device
        pos = torch.arange(t_len, device=device, dtype=torch.float32)
        tau = (1.0 + 0.1 * torch.log(torch.clamp((pos + 1.0) / 8192.0, min=1.0))).view(t_len, 1, 1)

        cur = rms_norm(F.embedding(input_ids, self.embed_w), self.embed_norm_w)
        blocks: List[torch.Tensor] = []
        taps: Dict[int, torch.Tensor] = {}
        visit_idx = 0

        def run_visit(ip: int, c_in: torch.Tensor, blks: List[torch.Tensor], msgs: Optional[torch.Tensor]) -> Tuple[torch.Tensor, List[torch.Tensor]]:
            nonlocal visit_idx
            vid = visit_idx
            if vid in tap_visits:
                taps[vid] = c_in
            visit_idx += 1
            layer = self.layers[ip]
            mode = layer_modes[ip]

            # Visits 0..1 precede the first modified layer (blk.2) and are strictly frozen
            if use_checkpoint and vid < 2 and not any(p.requires_grad for p in layer.attn.parameters()):
                with torch.no_grad():
                    c_out, pushed = layer.forward_visit(c_in, blks, mode, tau, self.e2m1_lut, msgs, eff_q_blk, None, lsa_cfg=lsa_cfg)
                new_blks = list(blks) + ([pushed] if pushed is not None else [])
                return c_out, new_blks

            if use_checkpoint:
                n_b = len(blks)
                has_m = msgs is not None

                def _fn(c_arg, *rest):
                    b_list = list(rest[:n_b])
                    m_arg = rest[n_b] if has_m else None
                    s_arg = None
                    if stats_out is not None:
                        seen = stats_out.setdefault("_seen", set())
                        if vid not in seen:
                            seen.add(vid)
                            s_arg = stats_out
                    c_out, pushed = layer.forward_visit(c_arg, b_list, mode, tau, self.e2m1_lut, m_arg, eff_q_blk, s_arg, lsa_cfg=lsa_cfg)
                    return (c_out, pushed) if pushed is not None else (c_out,)

                args = [c_in] + list(blks) + ([msgs] if has_m else [])
                res = checkpoint(_fn, *args, use_reentrant=False)
                c_out = res[0]
                new_blks = list(blks) + ([res[1]] if len(res) > 1 else [])
                return c_out, new_blks
            else:
                c_out, pushed = layer.forward_visit(c_in, blks, mode, tau, self.e2m1_lut, msgs, eff_q_blk, stats_out, lsa_cfg=lsa_cfg)
                new_blks = list(blks) + ([pushed] if pushed is not None else [])
                return c_out, new_blks

        # Prelude: layers 0..5
        for ip in range(self.core_start):
            cur, blocks = run_visit(ip, cur, blocks, None)

        prelude = cur
        prelude_blocks = list(blocks)

        # Looped core: [6..17] x 3 passes
        for pass_idx in range(self.n_passes):
            bank: List[torch.Tensor] = []
            bank_out: Optional[torch.Tensor] = None
            if pass_idx > 0:
                bank = blocks[len(prelude_blocks) + 1 :]
                bank_out = cur
                cur = prelude
                blocks = list(prelude_blocks)
            for ip in range(self.core_start, self.core_end):
                msgs = None
                if pass_idx > 0:
                    assert bank_out is not None
                    msgs = depth_mix(bank, bank_out, self.msg_queries[ip - self.core_start])
                cur, blocks = run_visit(ip, cur, blocks, msgs)

        # Epilogue: layers 18..23
        for ip in range(self.core_end, self.n_phys):
            cur, blocks = run_visit(ip, cur, blocks, None)

        cur = depth_mix(blocks, cur, self.out_res_q)[:, 0]
        cur = rms_norm(cur, self.out_norm_w)
        return cur, taps

    def lm_head_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """Project [N, H] -> softcapped FP32 logits [N, unpadded_vocab]."""
        logits = F.linear(hidden.float(), self.unembed_w.float())
        if self.softcap != 0.0:
            logits = self.softcap * torch.tanh(logits / self.softcap)
        return logits


def pattern_stock_modes(n_phys: int = 24) -> List[int]:
    return [MODE_GLOBAL if (i % 6 == 5) else MODE_SWA for i in range(n_phys)]


def pattern_a_modes(n_phys: int = 24, mid_slot: int = 2, lsa_slot: int = 4) -> List[int]:
    modes = []
    for i in range(n_phys):
        r = i % 6
        if r == 5:
            modes.append(MODE_GLOBAL)
        elif r == mid_slot:
            modes.append(MODE_SWA_MID)
        elif r == lsa_slot:
            modes.append(MODE_LSA)
        else:
            modes.append(MODE_SWA)
    return modes


def pattern_opt2_modes(n_phys: int = 24) -> List[int]:
    """Option 2 (50% long-range): [SWA(1K), SWA_MID(4K), LSA(12%/4K), SWA(1K), LSA(12%/4K), Global] x 4."""
    slot_map = (MODE_SWA, MODE_SWA_MID, MODE_LSA, MODE_SWA, MODE_LSA, MODE_GLOBAL)
    return [slot_map[i % 6] for i in range(n_phys)]


def build_layout_modes(layout: str, n_phys: int = 24, mid_slot: int = 2, lsa_slot: int = 4) -> List[int]:
    if layout == "opt1":
        return pattern_a_modes(n_phys, mid_slot=mid_slot, lsa_slot=lsa_slot)
    if layout == "opt2":
        return pattern_opt2_modes(n_phys)
    raise ValueError(f"Unsupported layout: {layout}")


def resolve_model_dir(model_dir: Optional[str], hf_repo: str) -> Path:
    if model_dir:
        p = Path(model_dir)
        if (p / "model-00001-of-00001.safetensors").is_file():
            return p
        raise FileNotFoundError(f"Missing model-00001-of-00001.safetensors in {p}")
    from huggingface_hub import hf_hub_download

    cache_dir = Path("/content/ink_hf")
    cache_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("config.json", "model-00001-of-00001.safetensors"):
        print(f"[hf] downloading public {hf_repo}/{fname} ...", flush=True)
        hf_hub_download(repo_id=hf_repo, filename=fname, local_dir=str(cache_dir), token=False)
    return cache_dir


@torch.no_grad()
def run_verify_logits(model: Inkling2MiniSurgeryModel, token_ids: List[int], out_json: Optional[str]) -> None:
    device = next(model.buffers()).device
    ids = torch.tensor(token_ids, dtype=torch.long, device=device)
    modes = pattern_stock_modes(model.n_phys)
    diag = {"_diag_rel1023": 0.0}
    hidden, taps = model.forward_sequence(ids, modes, use_checkpoint=False, q_blk=256, stats_out=diag)
    last = model.lm_head_logits(hidden[-1:])[0]
    probs = F.softmax(last, dim=-1)
    topv, topi = torch.topk(last, k=10)
    topp = probs[topi]
    res = {
        "n_tokens": len(token_ids),
        "token_ids": token_ids,
        "top10_ids": topi.tolist(),
        "top10_logits": [round(x, 5) for x in topv.tolist()],
        "top10_probs": [round(x, 6) for x in topp.tolist()],
        "tap_norms": {str(k): round(float(v[-1].float().norm().item()), 4) for k, v in taps.items()},
        "diag_rel1023_mean": round(diag["_diag_rel1023"], 4),
    }
    print(json.dumps(res, indent=2), flush=True)
    if out_json:
        Path(out_json).write_text(json.dumps(res, indent=2) + "\n")


def train_surgery(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    model_dir = resolve_model_dir(args.model_dir, args.hf_repo)
    model = Inkling2MiniSurgeryModel(model_dir, device=device, chunk_experts=args.chunk_experts)

    if args.verify_logits:
        toks = [int(x) for x in args.verify_tokens.split(",") if x.strip()]
        run_verify_logits(model, toks, args.verify_out)
        return

    pack = torch.load(args.train_pack, map_location="cpu", weights_only=True)
    kl_seqs: List[torch.Tensor] = pack["kl_seqs"]
    val_kl_seqs: List[torch.Tensor] = pack.get("val_kl_seqs", kl_seqs[-4:])
    val_long_seqs: List[torch.Tensor] = pack.get("val_long_seqs", [])
    val_long_domains: List[str] = pack.get("val_long_domains", ["long"] * len(val_long_seqs))
    ce_items: List[Dict[str, object]] = pack["ce_items"]
    print(
        f"[data] loaded {len(kl_seqs)} KL seqs, {len(val_kl_seqs)} val KL seqs, "
        f"{len(val_long_seqs)} held-out long seqs, and {len(ce_items)} CE items",
        flush=True,
    )

    stock_modes = pattern_stock_modes(model.n_phys)
    pat_a_modes = build_layout_modes(args.layout, model.n_phys, mid_slot=args.mid_slot, lsa_slot=args.lsa_slot)
    mod_layers = [i for i in range(model.n_phys) if pat_a_modes[i] in (MODE_SWA_MID, MODE_LSA)]
    print(f"[surgery] layout={args.layout} mode={args.train_mode} modified physical layers: {mod_layers}", flush=True)

    @torch.no_grad()
    def compute_long_ce_dual(
        seq_ids: torch.Tensor,
        modes: List[int],
        stats_out: Optional[Dict[str, float]] = None,
    ) -> Tuple[float, float]:
        """Compute ground-truth CE on pos>=2048 AND pos>=4096 in a single forward pass."""
        sh, _ = model.forward_sequence(seq_ids, modes, use_checkpoint=False, q_blk=args.q_blk, tap_visits=(), stats_out=stats_out)
        t_len = seq_ids.shape[0]
        s2k = max(0, min(2048, t_len - 256))
        s4k = max(0, min(4096, t_len - 256))
        ce2k_sum = 0.0
        n2k = 0
        ce4k_sum = 0.0
        n4k = 0
        for c0 in range(s2k, t_len - 1, 256):
            c1 = min(c0 + 256, t_len - 1)
            logits_c = model.lm_head_logits(sh[c0:c1])
            per_tok = F.cross_entropy(logits_c, seq_ids[c0 + 1 : c1 + 1], reduction="none")
            ce2k_sum += float(per_tok.sum().item())
            n2k += (c1 - c0)
            if c1 > s4k:
                off4 = max(0, s4k - c0)
                ce4k_sum += float(per_tok[off4:].sum().item())
                n4k += (c1 - c0 - off4)
            del logits_c, per_tok
        del sh
        return ce2k_sum / float(max(1, n2k)), ce4k_sum / float(max(1, n4k))

    # 1. Precompute exact self-teacher targets + stock held-out long-context CE BEFORE modifying weights!
    n_kl_use = min(len(kl_seqs), args.cache_teacher_seqs)
    teacher_cache: List[Tuple[torch.Tensor, Dict[int, torch.Tensor]]] = []
    val_teacher_cache: List[Tuple[torch.Tensor, Dict[int, torch.Tensor]]] = []
    stock_val_long_ce_2k = 0.0
    stock_val_long_ce_4k = 0.0
    stock_val_dom_2k: Dict[str, List[float]] = {}
    t_cache0 = time.time()
    print(
        f"[teacher] precomputing exact stock 5:1 targets for {n_kl_use} train + {len(val_kl_seqs)} val KL + {len(val_long_seqs)} held-out long seqs...",
        flush=True,
    )
    with torch.no_grad():
        for i in range(n_kl_use):
            seq_i = kl_seqs[i][: args.kl_len].to(device=device, dtype=torch.long)
            th, tt = model.forward_sequence(seq_i, stock_modes, use_checkpoint=False, q_blk=args.q_blk)
            teacher_cache.append((th.detach().to("cpu", dtype=torch.bfloat16), {k: v.detach().to("cpu", dtype=torch.bfloat16) for k, v in tt.items()}))
            del th, tt, seq_i
        for v_seq in val_kl_seqs:
            seq_i = v_seq[: args.kl_len].to(device=device, dtype=torch.long)
            th, tt = model.forward_sequence(seq_i, stock_modes, use_checkpoint=False, q_blk=args.q_blk)
            val_teacher_cache.append((th.detach().to("cpu", dtype=torch.bfloat16), {k: v.detach().to("cpu", dtype=torch.bfloat16) for k, v in tt.items()}))
            del th, tt, seq_i
        if val_long_seqs:
            ces2, ces4 = [], []
            for idx_vl, vl_seq in enumerate(val_long_seqs):
                seq_i = vl_seq[: args.ce_len].to(device=device, dtype=torch.long)
                c2, c4 = compute_long_ce_dual(seq_i, stock_modes)
                ces2.append(c2)
                ces4.append(c4)
                dom = val_long_domains[idx_vl] if idx_vl < len(val_long_domains) else "long"
                stock_val_dom_2k.setdefault(dom, []).append(c2)
                del seq_i
            stock_val_long_ce_2k = sum(ces2) / len(ces2)
            stock_val_long_ce_4k = sum(ces4) / len(ces4)
    torch.cuda.empty_cache()
    stock_dom_avg = {d: round(sum(v) / len(v), 5) for d, v in stock_val_dom_2k.items()}
    print(
        f"[teacher] cached {len(teacher_cache)} train + {len(val_teacher_cache)} val seqs in {time.time() - t_cache0:.1f}s "
        f"| stock held-out long CE >=2K={stock_val_long_ce_2k:.5f} >=4K={stock_val_long_ce_4k:.5f} | per-dom={stock_dom_avg}",
        flush=True,
    )

    # 2. Extend r=2 SWA_MID relative bias to (16, 4096) and initialize far-distance suppression (-4.0) on BOTH r=2 & r=4
    for il in mod_layers:
        attn = model.layers[il].attn
        if pat_a_modes[il] == MODE_SWA_MID:
            attn.extend_rel_bias(4096, init_mode=args.mid_bias_init, init_scale=args.mid_bias_scale, far_offset=args.mid_far_bias_init)
            attn.lsa_far_bias = nn.Parameter(
                torch.tensor([args.mid_far_bias_init], dtype=torch.float32, device=device), requires_grad=True
            )
        elif pat_a_modes[il] == MODE_LSA:
            if getattr(args, "lsa_qgate", False):
                attn.enable_lsa_qgate()
            attn.lsa_far_bias = nn.Parameter(
                torch.tensor([args.lsa_far_bias_init], dtype=torch.float32, device=device), requires_grad=True
            )

    # Optional resume from a previously saved surgery overlay (loads adapted weights + far biases before fresh zero-init LoRA)
    if args.resume_overlay:
        ov = torch.load(args.resume_overlay, map_location="cpu", weights_only=False)
        ov_layers = ov["layers"]
        ov_fb = ov.get("lsa_far_bias", [0.0] * model.n_phys)
        for il in mod_layers:
            if il not in ov_layers and str(il) not in ov_layers:
                raise KeyError(f"Resume overlay missing layer {il}")
            ld = ov_layers[il] if il in ov_layers else ov_layers[str(il)]
            attn = model.layers[il].attn
            for k in ("wq", "wk", "wv", "wo"):
                if k in ld:
                    getattr(attn, k).data.copy_(ld[k].to(device=device, dtype=getattr(attn, k).dtype))
            attn.rel_bias.data = ld["rel_bias"].to(device=device, dtype=torch.float32)
            attn.lsa_far_bias.data.fill_(float(ov_fb[il]))
        print(f"[resume] loaded adapted weights & far biases from {args.resume_overlay} (start_step={args.start_step})", flush=True)

    # Configure trainable parameters according to --train-mode
    bias_params: List[nn.Parameter] = []
    scalar_bias_params: List[nn.Parameter] = []
    weight_params: List[nn.Parameter] = []
    lora_params: List[nn.Parameter] = []
    for il in mod_layers:
        attn = model.layers[il].attn
        if args.train_mode in ("bias_only", "bias_lora"):
            # Pretrained attention projections AND near-range 0..1023 biases stay 100% frozen on BOTH r=2 & r=4!
            for name, p in attn.named_parameters():
                if name == "rel_bias" and pat_a_modes[il] == MODE_SWA_MID:
                    p.data = p.data.float()
                    p.requires_grad_(True)
                    if args.freeze_near_bias:
                        def _mask_near(grad: torch.Tensor) -> torch.Tensor:
                            g = grad.clone()
                            g[:, :1024] = 0.0
                            return g
                        p.register_hook(_mask_near)
                    bias_params.append(p)
                elif name == "rel_bias" and pat_a_modes[il] == MODE_LSA:
                    # Freeze all 0..1023 near bias on LSA too (prevents Stage-1 near-bias drift!)
                    if getattr(args, "lsa_qgate", False):
                        p.data = p.data.float()
                        p.requires_grad_(True)
                        if args.freeze_near_bias:
                            def _mask_near_lsa_s1(grad: torch.Tensor) -> torch.Tensor:
                                g = grad.clone()
                                g[:, :1024] = 0.0
                                return g
                            p.register_hook(_mask_near_lsa_s1)
                        bias_params.append(p)
                    elif args.freeze_near_bias:
                        p.requires_grad_(False)
                    else:
                        p.data = p.data.float()
                        p.requires_grad_(True)
                        bias_params.append(p)
                elif name == "lsa_far_bias":
                    p.requires_grad_(True)
                    scalar_bias_params.append(p)
                else:
                    p.requires_grad_(False)
            if args.train_mode == "bias_lora" and args.lora_rank > 0:
                attn.enable_lora(rank=args.lora_rank, alpha=args.lora_alpha)
                for p in list(attn.lora_A.values()) + list(attn.lora_B.values()):
                    lora_params.append(p)
        else:
            for name, p in attn.named_parameters():
                if name == "lsa_far_bias" and pat_a_modes[il] not in (MODE_LSA, MODE_SWA_MID):
                    p.requires_grad_(False)
                    continue
                p.data = p.data.float()
                p.requires_grad_(True)
                if name in ("rel_bias", "lsa_far_bias"):
                    bias_params.append(p)
                else:
                    weight_params.append(p)

    all_trainable = weight_params + lora_params + bias_params + scalar_bias_params
    n_trainable = sum(p.numel() for p in all_trainable)
    print(
        f"[params] trainable={n_trainable/1e6:.3f}M (weights={sum(p.numel() for p in weight_params)/1e6:.2f}M, "
        f"lora={sum(p.numel() for p in lora_params)/1e6:.3f}M, far_rel_bias={sum(p.numel() for p in bias_params)/1e6:.3f}M, "
        f"scalar_fb={len(scalar_bias_params)}) | VRAM={torch.cuda.memory_allocated(device)/(1024**3):.2f} GiB",
        flush=True,
    )

    param_groups = []
    if weight_params:
        param_groups.append({"params": weight_params, "lr": args.lr, "weight_decay": args.weight_decay, "name": "weights"})
    if lora_params:
        param_groups.append({"params": lora_params, "lr": args.lora_lr, "weight_decay": 0.0, "name": "lora"})
    if bias_params:
        param_groups.append({"params": bias_params, "lr": args.bias_lr, "weight_decay": 0.0, "name": "bias"})
    if scalar_bias_params:
        param_groups.append({"params": scalar_bias_params, "lr": args.scalar_bias_lr, "weight_decay": 0.0, "name": "scalar_bias"})
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), eps=1e-8)

    def lr_lambda_group(g_name: str):
        def _fn(step: int) -> float:
            if g_name == "lora" and step < args.stage1_steps:
                return 0.0
            s_eff = step - args.stage1_steps if g_name == "lora" else step
            tot_eff = max(1, args.steps - (args.stage1_steps if g_name == "lora" else 0))
            wu = max(1, min(args.warmup_steps, tot_eff // 3))
            if s_eff < wu:
                return float(s_eff + 1) / float(wu)
            prog = float(s_eff - wu) / float(max(1, tot_eff - wu))
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        return _fn

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, [lr_lambda_group(g["name"]) for g in param_groups])
    if args.start_step > 0:
        scheduler.last_epoch = args.start_step
        for pg, lam in zip(optimizer.param_groups, scheduler.lr_lambdas):
            pg["lr"] = pg["initial_lr"] * lam(args.start_step)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_log = []
    t_start = time.time()

    @torch.no_grad()
    def eval_val_kl_and_mass() -> Dict[str, object]:
        val_kls = []
        val_hids = []
        for v_idx, v_seq in enumerate(val_kl_seqs):
            seq_t = v_seq[: args.kl_len].to(device=device, dtype=torch.long)
            th_v_cpu, tt_v_cpu = val_teacher_cache[v_idx]
            th_v = th_v_cpu.to(device=device)
            sh_v, st_v = model.forward_sequence(seq_t, pat_a_modes, use_checkpoint=False, q_blk=args.q_blk)
            kl_start_v = 128 if seq_t.shape[0] > 256 else 0
            n_tok_v = seq_t.shape[0] - kl_start_v
            kv_sum = 0.0
            for c0 in range(kl_start_v, seq_t.shape[0], 256):
                c1 = min(c0 + 256, seq_t.shape[0])
                tp_c = F.softmax(model.lm_head_logits(th_v[c0:c1]), dim=-1)
                slp_c = F.log_softmax(model.lm_head_logits(sh_v[c0:c1]), dim=-1)
                kv_sum += float(F.kl_div(slp_c, tp_c, reduction="sum", log_target=False).item()) / float(n_tok_v)
                del tp_c, slp_c
            val_kls.append(kv_sum)
            vh = 0.0
            for tid in (5, 23, 41):
                tt_d = tt_v_cpu[tid][kl_start_v:].to(device=device, dtype=torch.float32)
                diff = st_v[tid][kl_start_v:].float() - tt_d
                denom = tt_d.pow(2).mean().clamp_min(1e-4)
                vh += float((diff.pow(2).mean() / denom).item()) / 3.0
                del tt_d
            val_hids.append(vh)
            del seq_t, th_v, sh_v, st_v
        # Held-out long-context ground-truth CE (pos>=2048 & pos>=4096) AND d>1K mass across all domains
        m_stats: Dict[str, float] = {}
        val_long_ce_2k = 0.0
        val_long_ce_4k = 0.0
        dom_ce2k: Dict[str, List[float]] = {}
        if val_long_seqs:
            ces2, ces4 = [], []
            # Measure attention mass on 1 doc per domain (first occurrence of each domain)
            seen_mass_doms = set()
            for idx_vl, vl_seq in enumerate(val_long_seqs):
                seq_i = vl_seq[: args.ce_len].to(device=device, dtype=torch.long)
                dom = val_long_domains[idx_vl] if idx_vl < len(val_long_domains) else "long"
                collect_m = dom not in seen_mass_doms
                if collect_m:
                    seen_mass_doms.add(dom)
                c2, c4 = compute_long_ce_dual(seq_i, pat_a_modes, stats_out=(m_stats if collect_m else None))
                ces2.append(c2)
                ces4.append(c4)
                dom_ce2k.setdefault(dom, []).append(c2)
                del seq_i
            val_long_ce_2k = sum(ces2) / len(ces2)
            val_long_ce_4k = sum(ces4) / len(ces4)
        else:
            ce0 = ce_items[0]["ids"][: args.ce_len].to(device=device, dtype=torch.long)
            _, _ = model.forward_sequence(ce0, pat_a_modes, use_checkpoint=False, q_blk=args.q_blk, tap_visits=(), stats_out=m_stats)
            del ce0
        torch.cuda.empty_cache()
        sm_q = m_stats.get("swa_mid_q_cnt", 0.0)
        ls_q = m_stats.get("lsa_q_cnt", 0.0)
        dom_deltas = {}
        for dom, vals in dom_ce2k.items():
            if dom in stock_val_dom_2k:
                s_avg = sum(stock_val_dom_2k[dom]) / len(stock_val_dom_2k[dom])
                dom_deltas[dom] = round((sum(vals) / len(vals)) - s_avg, 5)
        return {
            "val_kl": round(sum(val_kls) / max(1, len(val_kls)), 6),
            "val_hid_mse": round(sum(val_hids) / max(1, len(val_hids)), 5),
            "val_long_ce": round(val_long_ce_2k, 5),
            "val_long_ce_delta_vs_stock": round(val_long_ce_2k - stock_val_long_ce_2k, 5) if val_long_seqs else 0.0,
            "val_long_ce_4k": round(val_long_ce_4k, 5),
            "val_long_ce_4k_delta_vs_stock": round(val_long_ce_4k - stock_val_long_ce_4k, 5) if val_long_seqs else 0.0,
            "val_dom_delta_2k": dom_deltas,
            "val_swa4k_gt1k": round((m_stats.get("swa_mid_far_sum", 0.0) / sm_q) if sm_q > 0 else 0.0, 5),
            "val_lsa_gt1k": round((m_stats.get("lsa_far_sum", 0.0) / ls_q) if ls_q > 0 else 0.0, 5),
            "val_lsa_1k_4k": round((m_stats.get("lsa_mid_sum", 0.0) / ls_q) if ls_q > 0 else 0.0, 5),
            "val_lsa_ge4k": round((m_stats.get("lsa_f4k_sum", 0.0) / ls_q) if ls_q > 0 else 0.0, 5),
        }

    # Evaluate Step 0 baseline on Colab before any update
    v0 = eval_val_kl_and_mass()
    best_score = float("inf")
    best_intel_delta = float("inf")
    best_val_kl = float(v0["val_kl"])
    best_step = 0
    best_intel_step = 0
    save_overlay(model, mod_layers, pat_a_modes, out_dir / "best_adapted_attn.pt", args)
    print(
        f"step    0/{args.steps} | VAL kl={v0['val_kl']:.5f} hid={v0['val_hid_mse']:.4f} "
        f"ce2k={v0['val_long_ce']:.5f}({v0['val_long_ce_delta_vs_stock']:+.5f}) "
        f"ce4k={v0['val_long_ce_4k']:.5f}({v0['val_long_ce_4k_delta_vs_stock']:+.5f}) "
        f"dom={v0['val_dom_delta_2k']} mass>1K: swa4k={v0['val_swa4k_gt1k']:.4f} "
        f"lsa={v0['val_lsa_gt1k']:.4f} (1-4K={v0['val_lsa_1k_4k']:.4f}, >=4K={v0['val_lsa_ge4k']:.4f})",
        flush=True,
    )
    metrics_log.append({"step": 0, **v0})

    aborted_reason = None
    last_step = args.start_step
    for step in range(args.start_step + 1, args.steps + 1):
        if args.max_wall_sec > 0 and (time.time() - t_start) >= args.max_wall_sec:
            aborted_reason = f"wall_budget_reached: elapsed={time.time() - t_start:.1f}s >= {args.max_wall_sec}s before step {step}"
            print(f"[budget] {aborted_reason}", flush=True)
            break
        last_step = step
        t_step = time.time()
        in_stage1 = (step <= args.stage1_steps)
        if lora_params:
            for p in lora_params:
                p.requires_grad_(not in_stage1)

        if in_stage1 or args.lambda_ce <= 0.0:
            cur_lambda_ce = 0.0
        else:
            ramp = max(1, args.ce_ramp_steps)
            cur_lambda_ce = args.lambda_ce * min(1.0, float(step - args.stage1_steps) / float(ramp))

        optimizer.zero_grad(set_to_none=True)
        collect_stats = (step == 1) or (step % args.log_every == 0) or (step == args.steps)
        step_stats: Optional[Dict[str, float]] = {} if collect_stats else None

        # --- Sub-batch 1: KL + DSpark tap MSE on coding/general (4K) ---
        kl_idx = (step - 1) % len(teacher_cache)
        kl_seq = kl_seqs[kl_idx][: args.kl_len].to(device=device, dtype=torch.long)
        t_hidden_cpu, t_taps_cpu = teacher_cache[kl_idx]
        t_hidden = t_hidden_cpu.to(device=device)
        t_taps_det = {k: v.to(device=device, dtype=torch.float32) for k, v in t_taps_cpu.items()}

        s_hidden, s_taps = model.forward_sequence(
            kl_seq, pat_a_modes, use_checkpoint=True, q_blk=args.q_blk, stats_out=(step_stats if cur_lambda_ce == 0.0 else None)
        )
        kl_start = 128 if kl_seq.shape[0] > 256 else 0
        pos_w = torch.ones(kl_seq.shape[0], device=device, dtype=torch.float32)
        if args.kl_far_weight < 1.0 and kl_seq.shape[0] > 1024:
            pos_w[1024:] = args.kl_far_weight
        pos_w[:kl_start] = 0.0
        w_kl_denom = float(pos_w.sum().item())
        kl_chunk = 256
        grad_s_hidden = torch.zeros_like(s_hidden, dtype=torch.float32)
        kl_val_sum = 0.0
        for c0 in range(kl_start, kl_seq.shape[0], kl_chunk):
            c1 = min(c0 + kl_chunk, kl_seq.shape[0])
            with torch.no_grad():
                t_probs_c = F.softmax(model.lm_head_logits(t_hidden[c0:c1]), dim=-1)
            s_hc = s_hidden[c0:c1].detach().float().requires_grad_(True)
            s_logp_c = F.log_softmax(model.lm_head_logits(s_hc), dim=-1)
            tok_kl = F.kl_div(s_logp_c, t_probs_c, reduction="none", log_target=False).sum(dim=-1)
            chunk_kl = (tok_kl * pos_w[c0:c1]).sum() / max(1.0, w_kl_denom)
            kl_val_sum += float(chunk_kl.item())
            (g_hc,) = torch.autograd.grad(args.lambda_kl * chunk_kl, s_hc)
            grad_s_hidden[c0:c1] = g_hc
            del t_probs_c, s_hc, s_logp_c, tok_kl, chunk_kl, g_hc

        kl_pos = slice(kl_start, None)
        loss_hid = torch.zeros((), device=device, dtype=torch.float32)
        for tid in (5, 23, 41):
            diff = s_taps[tid][kl_pos].float() - t_taps_det[tid][kl_pos]
            denom = t_taps_det[tid][kl_pos].pow(2).mean().clamp_min(1e-4)
            loss_hid = loss_hid + (diff.pow(2).mean() / denom) / 3.0

        surrogate_1 = (s_hidden.float() * grad_s_hidden).sum() + args.lambda_hid * loss_hid
        surrogate_1.backward()
        kl_val = kl_val_sum
        hid_val = float(loss_hid.item())
        del s_hidden, grad_s_hidden, s_taps, t_hidden, t_taps_det, loss_hid, surrogate_1
        torch.cuda.empty_cache()

        # --- Sub-batch 2: Chunked FP32 LM-head real long-context + multi-needle CE (8K, Stage 2) ---
        ce_val = 0.0
        if cur_lambda_ce > 0.0:
            ce_item = ce_items[(step - 1) % len(ce_items)]
            ce_ids = ce_item["ids"][: args.ce_len].to(device=device, dtype=torch.long)
            ce_mask = ce_item["loss_mask"][: args.ce_len].to(device=device, dtype=torch.bool)
            s_ce_hidden, _ = model.forward_sequence(
                ce_ids, pat_a_modes, use_checkpoint=True, q_blk=args.q_blk, tap_visits=(), stats_out=step_stats
            )
            shift_mask = ce_mask[1:]
            sel_idx = torch.nonzero(shift_mask, as_tuple=False).squeeze(-1)
            if sel_idx.numel() == 0:
                sel_idx = torch.arange(ce_ids.shape[0] - 257, ce_ids.shape[0] - 1, device=device)
            n_ce_tok = int(sel_idx.numel())
            grad_ce_h = torch.zeros_like(s_ce_hidden, dtype=torch.float32)
            ce_sum_val = 0.0
            for i0 in range(0, n_ce_tok, 256):
                idx_c = sel_idx[i0 : i0 + 256]
                h_c = s_ce_hidden.index_select(0, idx_c).detach().float().requires_grad_(True)
                y_c = ce_ids.index_select(0, idx_c + 1)
                logits_c = model.lm_head_logits(h_c)
                loss_c = F.cross_entropy(logits_c, y_c, reduction="sum") / float(n_ce_tok)
                ce_sum_val += float(loss_c.item())
                (g_c,) = torch.autograd.grad(cur_lambda_ce * loss_c, h_c)
                grad_ce_h.index_copy_(0, idx_c, g_c)
                del h_c, y_c, logits_c, loss_c, g_c
            ((s_ce_hidden.float() * grad_ce_h).sum()).backward()
            ce_val = ce_sum_val
            del s_ce_hidden, grad_ce_h, sel_idx
            torch.cuda.empty_cache()

        grad_norm = float(torch.nn.utils.clip_grad_norm_(all_trainable, args.grad_clip).item())
        optimizer.step()
        if args.far_bias_min is not None or args.far_bias_max is not None:
            with torch.no_grad():
                for p_fb in scalar_bias_params:
                    p_fb.clamp_(min=args.far_bias_min, max=args.far_bias_max)
        scheduler.step()

        total_val = args.lambda_kl * kl_val + args.lambda_hid * hid_val + cur_lambda_ce * ce_val
        if not math.isfinite(total_val):
            raise RuntimeError(f"Non-finite loss at step {step}: total={total_val} kl={kl_val} ce={ce_val} hid={hid_val}")

        if step == args.stage1_steps:
            save_overlay(model, mod_layers, pat_a_modes, out_dir / "stage1_bias_only.pt", args)
        if args.save_every > 0 and step % args.save_every == 0:
            save_overlay(model, mod_layers, pat_a_modes, out_dir / f"ckpt_step{step:04d}.pt", args)

        do_eval = (step % args.eval_every == 0) or (step == args.stage1_steps) or (step == args.steps)
        val_info: Dict[str, object] = {}
        if do_eval:
            val_info = eval_val_kl_and_mass()
            mass_ok = (float(val_info["val_swa4k_gt1k"]) >= args.min_swa4k_mass) and (float(val_info["val_lsa_gt1k"]) >= args.min_lsa_mass)
            mean_ce_delta = 0.5 * float(val_info["val_long_ce_delta_vs_stock"]) + 0.5 * float(val_info["val_long_ce_4k_delta_vs_stock"])
            # Combined selection score: prioritize real long-context intelligence gains over stock while guarding val_kl
            sel_score = float(val_info["val_kl"]) + args.ce_select_weight * mean_ce_delta
            if mass_ok and float(val_info["val_kl"]) <= args.max_best_val_kl and sel_score < best_score:
                best_score = sel_score
                best_val_kl = float(val_info["val_kl"])
                best_step = step
                save_overlay(model, mod_layers, pat_a_modes, out_dir / "best_adapted_attn.pt", args)
            if mass_ok and float(val_info["val_kl"]) <= (args.max_best_val_kl + 0.0015) and mean_ce_delta < best_intel_delta:
                best_intel_delta = mean_ce_delta
                best_intel_step = step
                save_overlay(model, mod_layers, pat_a_modes, out_dir / "best_intel_attn.pt", args)

        if collect_stats or do_eval:
            fb_mid = {str(il): round(float(model.layers[il].attn.lsa_far_bias.item()), 3) for il in mod_layers if pat_a_modes[il] == MODE_SWA_MID}
            fb_lsa = {str(il): round(float(model.layers[il].attn.lsa_far_bias.item()), 3) for il in mod_layers if pat_a_modes[il] == MODE_LSA}
            qg_lsa = {
                str(il): round(float(model.layers[il].attn.rel_bias[:, 1024].detach().float().norm().item()), 3)
                for il in mod_layers
                if pat_a_modes[il] == MODE_LSA and model.layers[il].attn.rel_bias.shape[1] > 1024
            }
            row = {
                "step": step,
                "stage": 1 if in_stage1 else 2,
                "loss": round(total_val, 5),
                "kl": round(kl_val, 5),
                "ce_long": round(ce_val, 5),
                "cur_lambda_ce": round(cur_lambda_ce, 5),
                "hid_mse": round(hid_val, 5),
                "grad_norm": round(grad_norm, 3),
                "fb_swa4k": fb_mid,
                "fb_lsa": fb_lsa,
                "qgate_norm": qg_lsa,
                "step_sec": round(time.time() - t_step, 2),
                "vram_peak_gib": round(torch.cuda.max_memory_allocated(device) / (1024**3), 2),
                **val_info,
            }
            metrics_log.append(row)
            val_str = (
                f" | VAL kl={val_info['val_kl']:.5f} hid={val_info['val_hid_mse']:.4f} "
                f"ce2k={val_info['val_long_ce']:.5f}({val_info['val_long_ce_delta_vs_stock']:+.5f}) "
                f"ce4k={val_info['val_long_ce_4k']:.5f}({val_info['val_long_ce_4k_delta_vs_stock']:+.5f}) "
                f"swa4k={val_info['val_swa4k_gt1k']:.4f} lsa={val_info['val_lsa_gt1k']:.4f} "
                f"(best@s{best_step}, intel@s{best_intel_step})"
                if val_info
                else ""
            )
            print(
                f"step {step:4d}/{args.steps} [S{row['stage']}] | kl={row['kl']:.5f} ce={row['ce_long']:.4f}(w={cur_lambda_ce:.3f}) "
                f"hid={row['hid_mse']:.4f} gn={row['grad_norm']:.2f} | fb4k={list(fb_mid.values())} fbl={list(fb_lsa.values())}{val_str} | "
                f"{row['step_sec']:.1f}s pk={row['vram_peak_gib']:.1f}G",
                flush=True,
            )
            (out_dir / "train_metrics.json").write_text(json.dumps(metrics_log, indent=2) + "\n")

        if args.max_train_kl > 0.0 and kl_val > args.max_train_kl:
            aborted_reason = f"early_abort: train_kl={kl_val:.5f} > max_train_kl={args.max_train_kl:.5f} at step {step}"
            print(f"[abort] {aborted_reason}", flush=True)
            break

    save_overlay(model, mod_layers, pat_a_modes, out_dir / "adapted_attn.pt", args)
    summary = {
        "steps_run": last_step,
        "best_step": best_step,
        "best_val_kl": best_val_kl,
        "best_intel_step": best_intel_step,
        "best_intel_delta": round(best_intel_delta, 5) if math.isfinite(best_intel_delta) else None,
        "stock_val_long_ce_2k": round(stock_val_long_ce_2k, 5),
        "stock_val_long_ce_4k": round(stock_val_long_ce_4k, 5),
        "stock_val_dom_2k": stock_dom_avg,
        "aborted_reason": aborted_reason,
        "elapsed_sec": round(time.time() - t_start, 1),
        "mod_layers": mod_layers,
        "layer_modes": pat_a_modes,
        "final": metrics_log[-1] if metrics_log else {},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[done] saved overlays to {out_dir} in {summary['elapsed_sec']}s (best_step={best_step}, best_intel_step={best_intel_step}, best_val_kl={best_val_kl:.5f})", flush=True)


def save_overlay(
    model: Inkling2MiniSurgeryModel,
    mod_layers: List[int],
    layer_modes: List[int],
    path: Path,
    args: argparse.Namespace,
) -> None:
    is_bias_only = (getattr(args, "train_mode", "") == "bias_only")
    layers_dict: Dict[int, Dict[str, torch.Tensor]] = {}
    lsa_far_bias = [0.0] * model.n_phys
    for il in mod_layers:
        attn = model.layers[il].attn
        d: Dict[str, torch.Tensor] = {}
        if is_bias_only:
            d["rel_bias"] = attn.rel_bias.detach().to("cpu", dtype=torch.float32)
        else:
            for k in ("wq", "wk", "wv", "wo"):
                d[k] = attn.merged_weight_cpu(k, torch.bfloat16)
            for k in ("w_gate", "w_rel", "w_sink"):
                d[k] = getattr(attn, k).detach().to("cpu", dtype=torch.bfloat16)
            for k in ("attn_norm", "q_clip", "rel_clip", "rel_bias", "k_sconv", "v_sconv", "attn_sconv"):
                d[k] = getattr(attn, k).detach().to("cpu", dtype=torch.float32)
        if layer_modes[il] in (MODE_LSA, MODE_SWA_MID):
            lsa_far_bias[il] = float(attn.lsa_far_bias.detach().item())
        layers_dict[il] = d

    payload = {
        "format": "inkling2_attn_surgery_v1",
        "layout": getattr(args, "layout", "opt1"),
        "bias_only": is_bias_only,
        "lsa_qgate": bool(getattr(args, "lsa_qgate", False)),
        "n_phys": model.n_phys,
        "layer_modes": layer_modes,
        "swa_mid": 4096,
        "relative_extent_mid": 4096,
        "lsa_keep_min": int(getattr(args, "lsa_keep_min", 2048)),
        "lsa_keep_frac": float(getattr(args, "lsa_keep_frac", 0.04)),
        "lsa_keep_max": int(getattr(args, "lsa_keep_max", 16384)),
        "lsa_block": int(getattr(args, "lsa_block", 64)),
        "lsa_sinks": int(getattr(args, "lsa_sinks", 128)),
        "lsa_far_bias": lsa_far_bias,
        "mod_layers": mod_layers,
        "layers": layers_dict,
        "args": vars(args),
    }
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def _parse_curriculum(spec: str) -> List[Tuple[float, int]]:
    stages: List[Tuple[float, int]] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        frac_s, len_s = part.split(":")
        stages.append((float(frac_s), int(len_s)))
    stages.sort(key=lambda x: x[0])
    return stages or [(0.0, 16384), (0.25, 32768), (0.55, 65536)]


def _window_item_for_cap(item: Dict[str, object], max_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Answer-preserving windowing matching prep_phase2_colab.window_answer_preserving."""
    ids: torch.Tensor = item["ids"]  # type: ignore[assignment]
    mask: torch.Tensor = item["mask"]  # type: ignore[assignment]
    turn_ends: List[int] = item.get("turn_ends", [])  # type: ignore[assignment]
    n = int(ids.shape[0])
    if n <= max_len:
        return ids, mask
    good_ends = [te for te in turn_ends if (max_len // 2) <= te <= max_len]
    if good_ends:
        cut = good_ends[-1]
        sub_m = mask[:cut]
        if int(sub_m.sum().item()) >= 4:
            return ids[:cut], sub_m
    asst_pos = torch.nonzero(mask, as_tuple=False).squeeze(-1)
    if asst_pos.numel() == 0:
        return ids[:max_len], mask[:max_len]
    last_end = int(asst_pos[-1].item()) + 1
    last_start = last_end - 1
    while last_start > 0 and bool(mask[last_start - 1].item()):
        last_start -= 1
    ans_len = last_end - last_start
    max_ans = max_len // 3
    if ans_len > max_ans:
        last_end = last_start + max_ans
        ans_len = max_ans
    if last_end <= max_len:
        return ids[:last_end], mask[:last_end]
    pre_q_keep = min(1024, last_start, max(0, max_len - ans_len - 512))
    tail_start = last_start - pre_q_keep
    tail_ids = ids[tail_start:last_end]
    tail_mask = mask[tail_start:last_end]
    head_budget = min(tail_start, max_len - int(tail_ids.shape[0]))
    if head_budget > 0:
        return torch.cat([ids[:head_budget], tail_ids], dim=0), torch.cat([mask[:head_budget], tail_mask], dim=0)
    return tail_ids[:max_len], tail_mask[:max_len]


def train_phase2_sft(args: argparse.Namespace) -> None:
    """Phase 2.0 Gemma-4-style answer-masked long-horizon (16K->32K->64K) attention surgery."""
    import random as _py_random

    torch.manual_seed(args.seed)
    rng = _py_random.Random(args.seed)
    device = torch.device(args.device)
    model_dir = resolve_model_dir(args.model_dir, args.hf_repo)
    model = Inkling2MiniSurgeryModel(model_dir, device=device, chunk_experts=args.chunk_experts)

    sft_pack = torch.load(args.sft_pack, map_location="cpu", weights_only=False)
    long_train: List[Dict[str, object]] = sft_pack["long_train"]
    long_val: List[Dict[str, object]] = sft_pack["long_val"]
    short_train: List[Dict[str, object]] = sft_pack.get("short_train", [])
    short_val: List[Dict[str, object]] = sft_pack.get("short_val", [])
    kl_chat_seqs: List[torch.Tensor] = sft_pack.get("kl_chat_train", [])
    val_kl_chat_seqs: List[torch.Tensor] = sft_pack.get("kl_chat_val", [])

    kl_pack = torch.load(args.train_pack, map_location="cpu", weights_only=True)
    kl_seqs: List[torch.Tensor] = kl_pack["kl_seqs"]
    val_kl_seqs: List[torch.Tensor] = kl_pack.get("val_kl_seqs", kl_seqs[-4:])

    stock_modes = pattern_stock_modes(model.n_phys)
    pat_a_modes = build_layout_modes(args.layout, model.n_phys, mid_slot=args.mid_slot, lsa_slot=args.lsa_slot)
    mod_layers = [i for i in range(model.n_phys) if pat_a_modes[i] in (MODE_SWA_MID, MODE_LSA)]
    lsa_cfg = {
        "lsa_keep_min": args.lsa_keep_min,
        "lsa_keep_frac": args.lsa_keep_frac,
        "lsa_keep_max": args.lsa_keep_max,
        "lsa_block": args.lsa_block,
        "lsa_sinks": args.lsa_sinks,
    }
    print(
        f"[p2.0] layout={args.layout} train_mode={args.train_mode} long_train={len(long_train)} long_val={len(long_val)} "
        f"short_train={len(short_train)} short_val={len(short_val)} kl_raw={len(kl_seqs)} kl_chat={len(kl_chat_seqs)}/{len(val_kl_chat_seqs)} | "
        f"mod_layers={mod_layers} | lsa_cfg={lsa_cfg}",
        flush=True,
    )

    def _final_asst_start(mask_t: torch.Tensor) -> int:
        pos_m = torch.nonzero(mask_t, as_tuple=False).squeeze(-1)
        if pos_m.numel() == 0:
            return int(mask_t.shape[0])
        end_p = int(pos_m[-1].item()) + 1
        st_p = end_p - 1
        while st_p > 0 and bool(mask_t[st_p - 1].item()):
            st_p -= 1
        return st_p

    @torch.no_grad()
    def compute_answer_masked_ce(
        ids_cpu: torch.Tensor,
        mask_cpu: torch.Tensor,
        modes: List[int],
        stats_out: Optional[Dict[str, float]] = None,
    ) -> Tuple[float, int]:
        ids_d = ids_cpu.to(device=device, dtype=torch.long)
        mask_d = mask_cpu.to(device=device, dtype=torch.bool)
        lc_ce = dict(lsa_cfg, lsa_exec_mode="mixed", lsa_vote_blk=8, lsa_sparse_from=_final_asst_start(mask_cpu))
        sh, _ = model.forward_sequence(
            ids_d, modes, use_checkpoint=False, q_blk=args.q_blk, tap_visits=(), stats_out=stats_out, lsa_cfg=lc_ce
        )
        sel_idx = torch.nonzero(mask_d[1:], as_tuple=False).squeeze(-1)
        n_tok = int(sel_idx.numel())
        if n_tok == 0:
            del sh, ids_d, mask_d
            return 0.0, 0
        ce_sum = 0.0
        for i0 in range(0, n_tok, 256):
            idx_c = sel_idx[i0 : i0 + 256]
            logits_c = model.lm_head_logits(sh.index_select(0, idx_c))
            y_c = ids_d.index_select(0, idx_c + 1)
            ce_sum += float(F.cross_entropy(logits_c, y_c, reduction="sum").item())
            del logits_c, y_c
        del sh, ids_d, mask_d, sel_idx
        return ce_sum / float(n_tok), n_tok

    # Snapshot stock <1024 near biases BEFORE any surgery for strict 0.000000 drift verification
    stock_near_ref: Dict[int, torch.Tensor] = {
        il: model.layers[il].attn.rel_bias.detach()[:, :1024].to("cpu", dtype=torch.float32, copy=True)
        for il in mod_layers
    }

    # Precompute exact stock 5:1 self-teacher targets + stock held-out answer-masked CE
    n_kl_use = min(len(kl_seqs), args.cache_teacher_seqs)
    n_kl_chat_use = min(len(kl_chat_seqs), args.cache_teacher_seqs)
    teacher_cache: List[Tuple[torch.Tensor, Dict[int, torch.Tensor]]] = []
    val_teacher_cache: List[Tuple[torch.Tensor, Dict[int, torch.Tensor]]] = []
    chat_teacher_cache: List[Tuple[torch.Tensor, Dict[int, torch.Tensor]]] = []
    val_chat_teacher_cache: List[Tuple[torch.Tensor, Dict[int, torch.Tensor]]] = []
    t_cache0 = time.time()
    print(
        f"[p2.0-teacher] caching {n_kl_use} raw KL + {n_kl_chat_use} chat/code KL + "
        f"{len(val_kl_seqs)} raw val KL + {len(val_kl_chat_seqs)} chat val KL + stock val CE...",
        flush=True,
    )
    with torch.no_grad():
        for i in range(n_kl_use):
            seq_i = kl_seqs[i][: args.kl_len].to(device=device, dtype=torch.long)
            th, tt = model.forward_sequence(seq_i, stock_modes, use_checkpoint=False, q_blk=args.q_blk, lsa_cfg=lsa_cfg)
            teacher_cache.append((th.detach().to("cpu", dtype=torch.bfloat16), {k: v.detach().to("cpu", dtype=torch.bfloat16) for k, v in tt.items()}))
            del th, tt, seq_i
        for v_seq in val_kl_seqs:
            seq_i = v_seq[: args.kl_len].to(device=device, dtype=torch.long)
            th, tt = model.forward_sequence(seq_i, stock_modes, use_checkpoint=False, q_blk=args.q_blk, lsa_cfg=lsa_cfg)
            val_teacher_cache.append((th.detach().to("cpu", dtype=torch.bfloat16), {k: v.detach().to("cpu", dtype=torch.bfloat16) for k, v in tt.items()}))
            del th, tt, seq_i
        for i in range(n_kl_chat_use):
            seq_i = kl_chat_seqs[i][: args.kl_chat_len].to(device=device, dtype=torch.long)
            th, tt = model.forward_sequence(seq_i, stock_modes, use_checkpoint=False, q_blk=args.q_blk, lsa_cfg=lsa_cfg)
            chat_teacher_cache.append((th.detach().to("cpu", dtype=torch.bfloat16), {k: v.detach().to("cpu", dtype=torch.bfloat16) for k, v in tt.items()}))
            del th, tt, seq_i
        for v_seq in val_kl_chat_seqs:
            seq_i = v_seq[: args.kl_chat_len].to(device=device, dtype=torch.long)
            th, tt = model.forward_sequence(seq_i, stock_modes, use_checkpoint=False, q_blk=args.q_blk, lsa_cfg=lsa_cfg)
            val_chat_teacher_cache.append((th.detach().to("cpu", dtype=torch.bfloat16), {k: v.detach().to("cpu", dtype=torch.bfloat16) for k, v in tt.items()}))
            del th, tt, seq_i

        # Windowed held-out val splits (stratified fixed subset across all sources for fast periodic evals)
        if args.eval_long_max > 0 and len(long_val) > args.eval_long_max:
            by_src_v: Dict[str, List[Dict[str, object]]] = {}
            for it in long_val:
                by_src_v.setdefault(str(it.get("source", "unk")), []).append(it)
            picked_v: List[Dict[str, object]] = []
            src_keys_v = sorted(by_src_v.keys())
            round_v = 0
            while len(picked_v) < args.eval_long_max:
                added = False
                for sk in src_keys_v:
                    grp = by_src_v[sk]
                    if round_v < len(grp) and len(picked_v) < args.eval_long_max:
                        picked_v.append(grp[round_v])
                        added = True
                if not added:
                    break
                round_v += 1
            eval_long_items = picked_v
        else:
            eval_long_items = list(long_val)
        val_long_views = [_window_item_for_cap(it, args.eval_long_len) for it in eval_long_items]
        val_short_views = [_window_item_for_cap(it, 4096) for it in short_val]

        lv_ces, lv_toks = [], 0
        for vi, vm in val_long_views:
            c, nt = compute_answer_masked_ce(vi, vm, stock_modes)
            if nt > 0:
                lv_ces.append(c)
                lv_toks += nt
        stock_val_long_ce = sum(lv_ces) / max(1, len(lv_ces))

        sv_ces, sv_toks = [], 0
        for vi, vm in val_short_views:
            c, nt = compute_answer_masked_ce(vi, vm, stock_modes)
            if nt > 0:
                sv_ces.append(c)
                sv_toks += nt
        stock_val_short_ce = sum(sv_ces) / max(1, len(sv_ces)) if sv_ces else 0.0
    torch.cuda.empty_cache()
    print(
        f"[p2.0-teacher] done in {time.time() - t_cache0:.1f}s | stock answer-masked CE: "
        f"long({len(lv_ces)}, {lv_toks} asst tok)={stock_val_long_ce:.5f} | "
        f"short({len(sv_ces)}, {sv_toks} asst tok)={stock_val_short_ce:.5f}",
        flush=True,
    )

    # Extend r=2 SWA-4K relative bias to (16, 4096) and initialize far-distance bias on r=2 & r=4
    for il in mod_layers:
        attn = model.layers[il].attn
        if pat_a_modes[il] == MODE_SWA_MID:
            attn.extend_rel_bias(4096, init_mode=args.mid_bias_init, init_scale=args.mid_bias_scale, far_offset=args.mid_far_bias_init)
            attn.lsa_far_bias = nn.Parameter(
                torch.tensor([args.mid_far_bias_init], dtype=torch.float32, device=device), requires_grad=True
            )
        elif pat_a_modes[il] == MODE_LSA:
            if getattr(args, "lsa_qgate", False):
                attn.enable_lsa_qgate()
            attn.lsa_far_bias = nn.Parameter(
                torch.tensor([args.lsa_far_bias_init], dtype=torch.float32, device=device), requires_grad=True
            )

    if args.resume_overlay:
        ov = torch.load(args.resume_overlay, map_location="cpu", weights_only=False)
        ov_layers = ov["layers"]
        ov_fb = ov.get("lsa_far_bias", [0.0] * model.n_phys)
        for il in mod_layers:
            ld = ov_layers[il] if il in ov_layers else ov_layers[str(il)]
            attn = model.layers[il].attn
            for k in ("wq", "wk", "wv", "wo"):
                if k in ld:
                    getattr(attn, k).data.copy_(ld[k].to(device=device, dtype=getattr(attn, k).dtype))
            attn.rel_bias.data = ld["rel_bias"].to(device=device, dtype=torch.float32)
            attn.lsa_far_bias.data.fill_(float(ov_fb[il]))
        print(f"[p2.0-resume] loaded adapted weights & far biases from {args.resume_overlay}", flush=True)

    # Strictly freeze ALL experts, router, embeddings, output, loop gates, 16 untouched layers, and ALL <1024 near biases
    bias_params: List[nn.Parameter] = []
    scalar_bias_params: List[nn.Parameter] = []
    lora_params: List[nn.Parameter] = []
    for il in mod_layers:
        attn = model.layers[il].attn
        for name, p in attn.named_parameters():
            if name == "rel_bias" and pat_a_modes[il] == MODE_SWA_MID:
                p.data = p.data.float()
                p.requires_grad_(True)
                def _mask_near(grad: torch.Tensor) -> torch.Tensor:
                    g = grad.clone()
                    g[:, :1024] = 0.0
                    return g
                p.register_hook(_mask_near)
                bias_params.append(p)
            elif name == "rel_bias" and pat_a_modes[il] == MODE_LSA:
                if getattr(args, "lsa_qgate", False):
                    p.data = p.data.float()
                    p.requires_grad_(True)
                    def _mask_near_lsa(grad: torch.Tensor) -> torch.Tensor:
                        g = grad.clone()
                        g[:, :1024] = 0.0
                        return g
                    p.register_hook(_mask_near_lsa)
                    bias_params.append(p)
                else:
                    p.requires_grad_(False)
            elif name == "lsa_far_bias":
                p.requires_grad_(True)
                scalar_bias_params.append(p)
            else:
                p.requires_grad_(False)
        if args.train_mode != "bias_only" and args.lora_rank > 0:
            attn.enable_lora(rank=args.lora_rank, alpha=args.lora_alpha)
            for p in list(attn.lora_A.values()) + list(attn.lora_B.values()):
                lora_params.append(p)

    all_trainable = lora_params + bias_params + scalar_bias_params
    print(
        f"[p2.0-params] train_mode={args.train_mode} trainable={sum(p.numel() for p in all_trainable)/1e6:.3f}M "
        f"(lora_r{args.lora_rank if lora_params else 0}={sum(p.numel() for p in lora_params)/1e6:.3f}M, "
        f"far_rel_bias={sum(p.numel() for p in bias_params)/1e6:.3f}M, scalar_fb={len(scalar_bias_params)})",
        flush=True,
    )

    def check_near_bias_zero_drift() -> float:
        max_d = 0.0
        for il in mod_layers:
            cur_near = model.layers[il].attn.rel_bias.detach()[:, :1024].to("cpu", dtype=torch.float32)
            d = float((cur_near - stock_near_ref[il]).abs().max().item())
            if d > max_d:
                max_d = d
        if max_d != 0.0:
            raise RuntimeError(f"NEAR-BIAS DRIFT DETECTED: max_delta={max_d}")
        return max_d

    param_groups = []
    if lora_params:
        param_groups.append({"params": lora_params, "lr": args.lora_lr, "weight_decay": args.lora_weight_decay, "name": "lora"})
    if bias_params:
        param_groups.append({"params": bias_params, "lr": args.bias_lr, "weight_decay": 0.0, "name": "bias"})
    if scalar_bias_params:
        param_groups.append({"params": scalar_bias_params, "lr": args.scalar_bias_lr, "weight_decay": 0.0, "name": "scalar_bias"})
    assert param_groups, "No trainable parameter groups configured!"
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), eps=1e-8)

    warmup = max(1, args.warmup_steps if args.warmup_steps > 0 else int(round(0.05 * args.steps)))
    def _cos_lr(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, args.steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, [_cos_lr for _ in param_groups])
    if args.start_step > 0:
        scheduler.last_epoch = args.start_step
        for pg, lam in zip(optimizer.param_groups, scheduler.lr_lambdas):
            pg["lr"] = pg["initial_lr"] * lam(args.start_step)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    curriculum = _parse_curriculum(args.curriculum)
    print(f"[p2.0-curriculum] stages={curriculum} warmup={warmup}/{args.steps} grad_accum={args.grad_accum}", flush=True)

    # Auto-VRAM safety probe for the highest curriculum sequence length (64K -> graceful cap if needed)
    def _run_vram_probe(probe_item: Dict[str, object], cap_len: int) -> Tuple[int, float]:
        torch.cuda.reset_peak_memory_stats(device)
        p_ids, p_mask = _window_item_for_cap(probe_item, cap_len)
        p_ids_d = p_ids.to(device=device, dtype=torch.long)
        p_mask_d = p_mask.to(device=device, dtype=torch.bool)
        optimizer.zero_grad(set_to_none=True)
        sh_p, _ = model.forward_sequence(p_ids_d, pat_a_modes, use_checkpoint=True, q_blk=args.q_blk, tap_visits=(), lsa_cfg=lsa_cfg)
        sel_p = torch.nonzero(p_mask_d[1:], as_tuple=False).squeeze(-1)[:256]
        if sel_p.numel() > 0:
            h_p = sh_p.index_select(0, sel_p).detach().float().requires_grad_(True)
            l_p = F.cross_entropy(model.lm_head_logits(h_p), p_ids_d.index_select(0, sel_p + 1))
            (g_p,) = torch.autograd.grad(l_p, h_p)
            gh_p = torch.zeros_like(sh_p, dtype=torch.float32)
            gh_p.index_copy_(0, sel_p, g_p)
            if sh_p.requires_grad:
                ((sh_p.float() * gh_p).sum()).backward()
        pk_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
        return int(p_ids.shape[0]), pk_gib

    max_curr_cap = max(L for _, L in curriculum)
    if device.type == "cuda" and max_curr_cap >= 24576:
        probe_item = max(long_train, key=lambda x: int(x["n_tok"]))
        cand_caps = []
        for c in (max_curr_cap, 49152, 40960, 32768, 24576, 16384):
            if c <= max_curr_cap and c not in cand_caps:
                cand_caps.append(c)
        chosen_cap = 16384
        for try_cap in cand_caps:
            try:
                p_len, pk_gib = _run_vram_probe(probe_item, try_cap)
                chosen_cap = try_cap
                print(f"[p2.0-probe] len={p_len} (cap={try_cap}) forward+backward OK | peak_vram={pk_gib:.2f} GiB", flush=True)
                break
            except torch.cuda.OutOfMemoryError:
                print(f"[p2.0-probe] OOM at cap={try_cap}, trying next lower cap...", flush=True)
            finally:
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
        if chosen_cap < max_curr_cap:
            curriculum = [(f, min(L, chosen_cap)) for f, L in curriculum]
            print(f"[p2.0-probe] finalized safe curriculum: {curriculum}", flush=True)
        torch.cuda.reset_peak_memory_stats(device)

    # Index long_train by approximate length tier for curriculum sampling.
    # Never sample multiturn_verbatim_recall when n_tok > cur_cap (prevents cropping the target passage!).
    def _fits_verbatim(it: Dict[str, object], cap: int) -> bool:
        if str(it.get("source", "")) == "synthetic_long_horizon:multiturn_verbatim_recall":
            return int(it["n_tok"]) <= cap
        return True

    pool_16k = [it for it in long_train if int(it["n_tok"]) <= 36000 and _fits_verbatim(it, 16384)] or [it for it in long_train if _fits_verbatim(it, 16384)] or long_train
    pool_32k = [it for it in long_train if 12000 <= int(it["n_tok"]) <= 72000 and _fits_verbatim(it, 32768)] or long_train
    pool_64k = [it for it in long_train if int(it["n_tok"]) >= 28000] or long_train

    def sample_long_item(cur_cap: int) -> Dict[str, object]:
        if cur_cap <= 20000:
            pool = pool_16k if rng.random() < 0.85 else [it for it in long_train if _fits_verbatim(it, cur_cap)] or pool_16k
        elif cur_cap <= 40000:
            base_32k = [it for it in pool_32k if _fits_verbatim(it, cur_cap)] or pool_32k
            pool = base_32k if rng.random() < 0.80 else [it for it in long_train if _fits_verbatim(it, cur_cap)] or base_32k
        else:
            pool = pool_64k if rng.random() < 0.80 else long_train
        return pool[rng.randrange(len(pool))]

    def active_cap(step: int) -> int:
        frac = float(step - 1) / float(max(1, args.steps))
        cap = curriculum[0][1]
        for f_thr, c_len in curriculum:
            if frac >= f_thr:
                cap = c_len
        return cap

    @torch.no_grad()
    def run_eval() -> Dict[str, object]:
        near_d = check_near_bias_zero_drift()
        lc_kl = dict(lsa_cfg, lsa_exec_mode="dense")
        val_kls, val_hids = [], []
        for v_idx, v_seq in enumerate(val_kl_seqs):
            seq_t = v_seq[: args.kl_len].to(device=device, dtype=torch.long)
            th_v_cpu, tt_v_cpu = val_teacher_cache[v_idx]
            th_v = th_v_cpu.to(device=device)
            sh_v, st_v = model.forward_sequence(seq_t, pat_a_modes, use_checkpoint=False, q_blk=args.q_blk, lsa_cfg=lc_kl)
            kl_start_v = 128 if seq_t.shape[0] > 256 else 0
            n_tok_v = seq_t.shape[0] - kl_start_v
            kv_sum = 0.0
            for c0 in range(kl_start_v, seq_t.shape[0], 256):
                c1 = min(c0 + 256, seq_t.shape[0])
                tp_c = F.softmax(model.lm_head_logits(th_v[c0:c1]), dim=-1)
                slp_c = F.log_softmax(model.lm_head_logits(sh_v[c0:c1]), dim=-1)
                kv_sum += float(F.kl_div(slp_c, tp_c, reduction="sum", log_target=False).item()) / float(n_tok_v)
                del tp_c, slp_c
            val_kls.append(kv_sum)
            vh = 0.0
            for tid in (5, 23, 41):
                tt_d = tt_v_cpu[tid][kl_start_v:].to(device=device, dtype=torch.float32)
                diff = st_v[tid][kl_start_v:].float() - tt_d
                denom = tt_d.pow(2).mean().clamp_min(1e-4)
                vh += float((diff.pow(2).mean() / denom).item()) / 3.0
                del tt_d
            val_hids.append(vh)
            del seq_t, th_v, sh_v, st_v

        val_chat_kls = []
        val_chat_near_kls = []
        for v_idx, v_seq in enumerate(val_kl_chat_seqs):
            seq_t = v_seq[: args.kl_chat_len].to(device=device, dtype=torch.long)
            th_v_cpu, _tt_v_cpu = val_chat_teacher_cache[v_idx]
            th_v = th_v_cpu.to(device=device)
            sh_v, _ = model.forward_sequence(seq_t, pat_a_modes, use_checkpoint=False, q_blk=args.q_blk, tap_visits=(), lsa_cfg=lc_kl)
            kl_start_v = 128 if seq_t.shape[0] > 256 else 0
            n_tok_v = seq_t.shape[0] - kl_start_v
            near_end_v = min(1024, seq_t.shape[0])
            n_near_v = max(1, near_end_v - kl_start_v)
            kv_sum = 0.0
            kv_near_sum = 0.0
            for c0 in range(kl_start_v, seq_t.shape[0], 256):
                c1 = min(c0 + 256, seq_t.shape[0])
                tp_c = F.softmax(model.lm_head_logits(th_v[c0:c1]), dim=-1)
                slp_c = F.log_softmax(model.lm_head_logits(sh_v[c0:c1]), dim=-1)
                tok_k = F.kl_div(slp_c, tp_c, reduction="none", log_target=False).sum(dim=-1)
                kv_sum += float(tok_k.sum().item()) / float(n_tok_v)
                if c0 < near_end_v:
                    nc = min(c1, near_end_v) - c0
                    kv_near_sum += float(tok_k[:nc].sum().item()) / float(n_near_v)
                del tp_c, slp_c, tok_k
            val_chat_kls.append(kv_sum)
            val_chat_near_kls.append(kv_near_sum)
            del seq_t, th_v, sh_v

        m_stats: Dict[str, float] = {}
        lv_ces = []
        for idx_v, (vi, vm) in enumerate(val_long_views):
            c, nt = compute_answer_masked_ce(vi, vm, pat_a_modes, stats_out=(m_stats if idx_v < 4 else None))
            if nt > 0:
                lv_ces.append(c)
        val_long_ce = sum(lv_ces) / max(1, len(lv_ces))

        sv_ces = []
        for vi, vm in val_short_views:
            c, nt = compute_answer_masked_ce(vi, vm, pat_a_modes)
            if nt > 0:
                sv_ces.append(c)
        val_short_ce = sum(sv_ces) / max(1, len(sv_ces)) if sv_ces else 0.0
        torch.cuda.empty_cache()

        sm_q = m_stats.get("swa_mid_q_cnt", 0.0)
        ls_q = m_stats.get("lsa_q_cnt", 0.0)
        val_kl_mean = sum(val_kls) / max(1, len(val_kls))
        val_chat_kl_mean = (sum(val_chat_kls) / len(val_chat_kls)) if val_chat_kls else val_kl_mean
        val_chat_near_mean = (sum(val_chat_near_kls) / len(val_chat_near_kls)) if val_chat_near_kls else val_kl_mean
        return {
            "val_kl": round(val_kl_mean, 6),
            "val_kl_chat": round(val_chat_kl_mean, 6),
            "val_kl_chat_near": round(val_chat_near_mean, 6),
            "val_hid_mse": round(sum(val_hids) / max(1, len(val_hids)), 5),
            "val_sft_long_ce": round(val_long_ce, 5),
            "val_sft_long_delta_vs_stock": round(val_long_ce - stock_val_long_ce, 5),
            "val_sft_short_ce": round(val_short_ce, 5),
            "val_sft_short_delta_vs_stock": round(val_short_ce - stock_val_short_ce, 5) if sv_ces else 0.0,
            "val_swa4k_gt1k": round((m_stats.get("swa_mid_far_sum", 0.0) / sm_q) if sm_q > 0 else 0.0, 5),
            "val_lsa_gt1k": round((m_stats.get("lsa_far_sum", 0.0) / ls_q) if ls_q > 0 else 0.0, 5),
            "val_lsa_ge4k": round((m_stats.get("lsa_f4k_sum", 0.0) / ls_q) if ls_q > 0 else 0.0, 5),
            "rel_near_delta": near_d,
        }

    metrics_log = []
    t_start = time.time()
    v0 = run_eval()
    v0_chat_kl = float(v0.get("val_kl_chat", 0.0))
    best_long_ce = float(v0["val_sft_long_ce"])
    best_step = 0
    save_overlay(model, mod_layers, pat_a_modes, out_dir / "best_adapted_attn.pt", args)
    print(
        f"step    0/{args.steps} | VAL kl={v0['val_kl']:.5f} klC={v0['val_kl_chat']:.5f}(<1K={v0.get('val_kl_chat_near', 0.0):.5f}) "
        f"hid={v0['val_hid_mse']:.4f} "
        f"sft_long={v0['val_sft_long_ce']:.5f}({v0['val_sft_long_delta_vs_stock']:+.5f}) "
        f"sft_short={v0['val_sft_short_ce']:.5f}({v0['val_sft_short_delta_vs_stock']:+.5f}) "
        f"mass>1K: swa4k={v0['val_swa4k_gt1k']:.4f} lsa={v0['val_lsa_gt1k']:.4f}(>=4K={v0['val_lsa_ge4k']:.4f}) "
        f"near_d={v0['rel_near_delta']:.6f}",
        flush=True,
    )
    metrics_log.append({"step": 0, **v0})

    aborted_reason = None
    last_step = args.start_step
    chat_kl_cursor = 0
    raw_kl_cursor = 0
    kl_raw_ema = float(v0["val_kl"])
    kl_chat_ema = float(v0.get("val_kl_chat_near", v0.get("val_kl_chat", 0.0)))
    kl_ema = kl_raw_ema
    for step in range(args.start_step + 1, args.steps + 1):
        if args.max_wall_sec > 0 and (time.time() - t_start) >= args.max_wall_sec:
            aborted_reason = f"wall_budget_reached: elapsed={time.time() - t_start:.1f}s >= {args.max_wall_sec}s"
            print(f"[budget] {aborted_reason}", flush=True)
            break
        last_step = step
        t_step = time.time()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        cur_cap = active_cap(step)
        optimizer.zero_grad(set_to_none=True)

        # 1. Mixed Chat/Coding/Agentic + Raw-Text KL + DSpark tap MSE anchor
        use_chat_kl = bool(chat_teacher_cache) and (rng.random() < args.chat_kl_ratio)
        if use_chat_kl:
            kl_idx = chat_kl_cursor % len(chat_teacher_cache)
            chat_kl_cursor += 1
            kl_seq = kl_chat_seqs[kl_idx][: args.kl_chat_len].to(device=device, dtype=torch.long)
            t_hidden_cpu, t_taps_cpu = chat_teacher_cache[kl_idx]
        else:
            kl_idx = raw_kl_cursor % len(teacher_cache)
            raw_kl_cursor += 1
            kl_seq = kl_seqs[kl_idx][: args.kl_len].to(device=device, dtype=torch.long)
            t_hidden_cpu, t_taps_cpu = teacher_cache[kl_idx]
        t_hidden = t_hidden_cpu.to(device=device)
        t_taps_det = {k: v.to(device=device, dtype=torch.float32) for k, v in t_taps_cpu.items()}
        lc_kl_tr = dict(lsa_cfg, lsa_exec_mode="dense")
        s_hidden, s_taps = model.forward_sequence(kl_seq, pat_a_modes, use_checkpoint=True, q_blk=args.q_blk, lsa_cfg=lc_kl_tr)

        kl_start = 128 if kl_seq.shape[0] > 256 else 0
        pos_w = torch.ones(kl_seq.shape[0], device=device, dtype=torch.float32)
        if args.kl_far_weight < 1.0 and kl_seq.shape[0] > 1024:
            pos_w[1024:] = args.kl_far_weight
        pos_w[:kl_start] = 0.0
        w_kl_denom = float(pos_w.sum().item())
        grad_s_hidden = torch.zeros_like(s_hidden, dtype=torch.float32)
        kl_val = 0.0
        for c0 in range(kl_start, kl_seq.shape[0], 256):
            c1 = min(c0 + 256, kl_seq.shape[0])
            with torch.no_grad():
                t_probs_c = F.softmax(model.lm_head_logits(t_hidden[c0:c1]), dim=-1)
            s_hc = s_hidden[c0:c1].detach().float().requires_grad_(True)
            s_logp_c = F.log_softmax(model.lm_head_logits(s_hc), dim=-1)
            tok_kl = F.kl_div(s_logp_c, t_probs_c, reduction="none", log_target=False).sum(dim=-1)
            # On 1K chat/agentic anchors, soft-cap per-token KL (x / (1 + x)) so discrete 48-visit MoE router
            # flips on razor-sharp terminal tokens (tok_kl=6..15 even under 5e-6 Gaussian noise) cannot poison gradients.
            tok_kl_loss = (tok_kl / (1.0 + tok_kl.clamp_min(0.0))) if use_chat_kl else tok_kl
            chunk_kl = (tok_kl_loss * pos_w[c0:c1]).sum() / max(1.0, w_kl_denom)
            kl_val += float(chunk_kl.item())
            (g_hc,) = torch.autograd.grad(args.lambda_kl * chunk_kl, s_hc)
            grad_s_hidden[c0:c1] = g_hc
            del t_probs_c, s_hc, s_logp_c, tok_kl, tok_kl_loss, chunk_kl, g_hc

        kl_pos = slice(kl_start, None)
        loss_hid = torch.zeros((), device=device, dtype=torch.float32)
        for tid in (5, 23, 41):
            diff = s_taps[tid][kl_pos].float() - t_taps_det[tid][kl_pos]
            denom = t_taps_det[tid][kl_pos].pow(2).mean().clamp_min(1e-4)
            loss_hid = loss_hid + (diff.pow(2).mean() / denom) / 3.0

        if s_hidden.requires_grad or loss_hid.requires_grad:
            ((s_hidden.float() * grad_s_hidden).sum() + args.lambda_hid * loss_hid).backward()
        hid_val = float(loss_hid.item())
        del s_hidden, grad_s_hidden, s_taps, t_hidden, t_taps_det, loss_hid
        torch.cuda.empty_cache()

        # 2. Gradient-accumulated answer-masked SFT micro-batches (long-horizon + short replay)
        n_short_mb = min(args.short_replay_per_step, args.grad_accum) if short_train else 0
        n_long_mb = max(1, args.grad_accum - n_short_mb)
        total_mb = n_long_mb + n_short_mb
        ce_long_sum, ce_long_n = 0.0, 0
        ce_short_sum, ce_short_n = 0.0, 0
        tot_asst_tok_step = 0
        max_len_step = 0

        for mb_i in range(total_mb):
            is_short = mb_i >= n_long_mb
            if is_short:
                item = short_train[rng.randrange(len(short_train))]
                mb_ids_cpu, mb_mask_cpu = _window_item_for_cap(item, 4096)
            else:
                item = sample_long_item(cur_cap)
                mb_ids_cpu, mb_mask_cpu = _window_item_for_cap(item, cur_cap)

            mb_ids = mb_ids_cpu.to(device=device, dtype=torch.long)
            mb_mask = mb_mask_cpu.to(device=device, dtype=torch.bool)
            sel_idx = torch.nonzero(mb_mask[1:], as_tuple=False).squeeze(-1)
            n_ce_tok = int(sel_idx.numel())
            if n_ce_tok < 8:
                del mb_ids, mb_mask, sel_idx
                continue

            max_len_step = max(max_len_step, int(mb_ids.shape[0]))
            tot_asst_tok_step += n_ce_tok
            lc_mb = dict(lsa_cfg, lsa_exec_mode="mixed", lsa_vote_blk=8, lsa_sparse_from=_final_asst_start(mb_mask_cpu))
            s_ce_h, _ = model.forward_sequence(
                mb_ids, pat_a_modes, use_checkpoint=True, q_blk=args.q_blk, tap_visits=(), lsa_cfg=lc_mb
            )
            grad_ce_h = torch.zeros_like(s_ce_h, dtype=torch.float32)
            mb_ce_val = 0.0
            mb_weight = args.lambda_ce / float(total_mb)
            for i0 in range(0, n_ce_tok, 256):
                idx_c = sel_idx[i0 : i0 + 256]
                h_c = s_ce_h.index_select(0, idx_c).detach().float().requires_grad_(True)
                y_c = mb_ids.index_select(0, idx_c + 1)
                logits_c = model.lm_head_logits(h_c)
                loss_c = F.cross_entropy(logits_c, y_c, reduction="sum") / float(n_ce_tok)
                mb_ce_val += float(loss_c.item())
                (g_c,) = torch.autograd.grad(mb_weight * loss_c, h_c)
                grad_ce_h.index_copy_(0, idx_c, g_c)
                del h_c, y_c, logits_c, loss_c, g_c
            if s_ce_h.requires_grad:
                ((s_ce_h.float() * grad_ce_h).sum()).backward()
            if is_short:
                ce_short_sum += mb_ce_val
                ce_short_n += 1
            else:
                ce_long_sum += mb_ce_val
                ce_long_n += 1
            del s_ce_h, grad_ce_h, mb_ids, mb_mask, sel_idx
            torch.cuda.empty_cache()

        grad_norm = float(torch.nn.utils.clip_grad_norm_(all_trainable, args.grad_clip).item())
        optimizer.step()
        if args.far_bias_min is not None or args.far_bias_max is not None:
            with torch.no_grad():
                for p_fb in scalar_bias_params:
                    p_fb.clamp_(min=args.far_bias_min, max=args.far_bias_max)
        scheduler.step()

        ce_l = ce_long_sum / max(1, ce_long_n)
        ce_s = ce_short_sum / max(1, ce_short_n)
        if not (math.isfinite(kl_val) and math.isfinite(ce_l) and math.isfinite(hid_val)):
            raise RuntimeError(f"Non-finite loss at step {step}: kl={kl_val} ce_l={ce_l} hid={hid_val}")
        if use_chat_kl:
            kl_chat_ema = 0.8 * kl_chat_ema + 0.2 * kl_val
        else:
            kl_raw_ema = 0.8 * kl_raw_ema + 0.2 * kl_val
        kl_ema = max(kl_raw_ema, kl_chat_ema)

        if args.save_every > 0 and step % args.save_every == 0:
            check_near_bias_zero_drift()
            save_overlay(model, mod_layers, pat_a_modes, out_dir / f"ckpt_step{step:04d}.pt", args)

        do_eval = (step % args.eval_every == 0) or (step == args.steps)
        val_info: Dict[str, object] = {}
        if do_eval:
            val_info = run_eval()
            kl_ok = float(val_info["val_kl"]) <= args.max_best_val_kl
            chat_near_ok = (args.max_best_val_chat_kl <= 0.0) or (float(val_info.get("val_kl_chat_near", 0.0)) <= args.max_best_val_chat_kl)
            chat_delta_ok = (args.max_best_val_chat_kl_delta <= 0.0) or ((float(val_info.get("val_kl_chat", 0.0)) - v0_chat_kl) <= args.max_best_val_chat_kl_delta)
            short_ok = float(val_info["val_sft_short_delta_vs_stock"]) <= args.max_val_short_drift
            mass_ok = (float(val_info["val_swa4k_gt1k"]) >= args.min_swa4k_mass) and (float(val_info["val_lsa_gt1k"]) >= args.min_lsa_mass)
            if kl_ok and chat_near_ok and chat_delta_ok and short_ok and mass_ok and float(val_info["val_sft_long_ce"]) < best_long_ce:
                best_long_ce = float(val_info["val_sft_long_ce"])
                best_step = step
                save_overlay(model, mod_layers, pat_a_modes, out_dir / "best_adapted_attn.pt", args)

        if (step == 1) or (step % args.log_every == 0) or do_eval:
            fb_mid = [round(float(model.layers[il].attn.lsa_far_bias.item()), 3) for il in mod_layers if pat_a_modes[il] == MODE_SWA_MID]
            fb_lsa = [round(float(model.layers[il].attn.lsa_far_bias.item()), 3) for il in mod_layers if pat_a_modes[il] == MODE_LSA]
            qg_lsa = [
                round(float(model.layers[il].attn.rel_bias[:, 1024].detach().float().norm().item()), 3)
                for il in mod_layers
                if pat_a_modes[il] == MODE_LSA and model.layers[il].attn.rel_bias.shape[1] > 1024
            ]
            row = {
                "step": step,
                "cur_cap": cur_cap,
                "max_len_step": max_len_step,
                "asst_tok_step": tot_asst_tok_step,
                "kl": round(kl_val, 5),
                "kl_ema": round(kl_ema, 5),
                "hid_mse": round(hid_val, 5),
                "ce_long": round(ce_l, 5),
                "ce_short": round(ce_s, 5),
                "grad_norm": round(grad_norm, 3),
                "lr_lora": round(next((pg["lr"] for pg in optimizer.param_groups if pg.get("name") == "lora"), 0.0), 7),
                "lr_bias": round(next((pg["lr"] for pg in optimizer.param_groups if pg.get("name") == "bias"), 0.0), 7),
                "lr_scalar_bias": round(next((pg["lr"] for pg in optimizer.param_groups if pg.get("name") == "scalar_bias"), 0.0), 7),
                "fb_swa4k": fb_mid,
                "fb_lsa": fb_lsa,
                "qgate_norm": qg_lsa,
                "step_sec": round(time.time() - t_step, 2),
                "vram_peak_gib": round(torch.cuda.max_memory_allocated(device) / (1024**3), 2),
                **val_info,
            }
            metrics_log.append(row)
            val_str = (
                f" | VAL kl={val_info['val_kl']:.5f} klC={val_info.get('val_kl_chat', 0.0):.5f}(<1K={val_info.get('val_kl_chat_near', 0.0):.5f}) "
                f"hid={val_info['val_hid_mse']:.4f} "
                f"sftL={val_info['val_sft_long_ce']:.5f}({val_info['val_sft_long_delta_vs_stock']:+.5f}) "
                f"sftS={val_info['val_sft_short_ce']:.5f}({val_info['val_sft_short_delta_vs_stock']:+.5f}) "
                f"m4k={val_info['val_swa4k_gt1k']:.4f} mL={val_info['val_lsa_gt1k']:.4f} (best@s{best_step})"
                if val_info
                else ""
            )
            print(
                f"step {step:4d}/{args.steps} [cap={cur_cap//1024}K] | kl={row['kl']:.5f} ceL={row['ce_long']:.4f} "
                f"ceS={row['ce_short']:.4f} hid={row['hid_mse']:.4f} gn={row['grad_norm']:.2f} "
                f"asst={tot_asst_tok_step} | fb4k={fb_mid} fbl={fb_lsa}"
                + (f" qgn={qg_lsa}" if qg_lsa else "")
                + f"{val_str} | {row['step_sec']:.1f}s pk={row['vram_peak_gib']:.1f}G",
                flush=True,
            )
            (out_dir / "train_metrics.json").write_text(json.dumps(metrics_log, indent=2) + "\n")

        # Gate early-abort strictly on noise-free raw KL (chat anchors exhibit 0.08-0.19 KL even under 5e-6
        # Gaussian noise due to discrete 48-visit MoE router flips on razor-sharp terminal tokens).
        if args.max_train_kl > 0.0 and ((step >= 10 and kl_raw_ema > args.max_train_kl) or ((not use_chat_kl) and kl_val > 0.50)):
            aborted_reason = (
                f"early_abort: train_kl={kl_val:.5f} ({'chat' if use_chat_kl else 'raw'}) "
                f"kl_raw_ema={kl_raw_ema:.5f} kl_chat_ema={kl_chat_ema:.5f} "
                f"(max_train_kl={args.max_train_kl:.5f}) at step {step}"
            )
            print(f"[abort] {aborted_reason}", flush=True)
            break

    near_final = check_near_bias_zero_drift()
    save_overlay(model, mod_layers, pat_a_modes, out_dir / "adapted_attn.pt", args)
    summary = {
        "mode": "phase2_answer_masked_sft",
        "layout": args.layout,
        "train_mode": args.train_mode,
        "steps_run": last_step,
        "best_step": best_step,
        "best_val_sft_long_ce": round(best_long_ce, 5),
        "stock_val_sft_long_ce": round(stock_val_long_ce, 5),
        "best_val_sft_long_delta": round(best_long_ce - stock_val_long_ce, 5),
        "stock_val_sft_short_ce": round(stock_val_short_ce, 5),
        "rel_near_delta": near_final,
        "lsa_cfg": lsa_cfg,
        "aborted_reason": aborted_reason,
        "elapsed_sec": round(time.time() - t_start, 1),
        "final": metrics_log[-1] if metrics_log else {},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[p2.0-done] saved to {out_dir} in {summary['elapsed_sec']}s | best_step={best_step} delta_vs_stock={summary['best_val_sft_long_delta']:+.5f} near_d={near_final:.6f}", flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=str, default=None, help="Local dir with config.json + model-00001-of-00001.safetensors")
    ap.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--hf-repo", type=str, default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--verify-logits", action="store_true")
    ap.add_argument("--verify-tokens", type=str, default="9906,11,1268,527,499,30")
    ap.add_argument("--verify-out", type=str, default=None)
    ap.add_argument("--train-pack", type=str, default="/content/train_pack_v3.pt")
    ap.add_argument("--sft-pack", type=str, default=None, help="Phase 2.0 answer-masked tokenized SFT pack (.pt)")
    ap.add_argument("--out-dir", type=str, default="/content/out_p13a_v3")
    ap.add_argument("--train-mode", type=str, default="bias_lora", choices=["bias_only", "bias_lora", "full"])
    ap.add_argument("--freeze-near-bias", action="store_true", default=True)
    ap.add_argument("--no-freeze-near-bias", dest="freeze_near_bias", action="store_false")
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=16.0)
    ap.add_argument("--lora-weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--short-replay-per-step", type=int, default=1)
    ap.add_argument("--curriculum", type=str, default="0.0:16384,0.25:32768,0.55:65536")
    ap.add_argument("--eval-long-len", type=int, default=32768)
    ap.add_argument("--eval-long-max", type=int, default=20, help="Max stratified long_val items per periodic eval (0=all)")
    ap.add_argument("--max-val-short-drift", type=float, default=0.025)
    ap.add_argument("--lsa-keep-min", type=int, default=2048)
    ap.add_argument("--lsa-keep-frac", type=float, default=0.04)
    ap.add_argument("--lsa-keep-max", type=int, default=16384)
    ap.add_argument("--lsa-block", type=int, default=64)
    ap.add_argument("--lsa-sinks", type=int, default=128)
    ap.add_argument("--steps", type=int, default=42)
    ap.add_argument("--start-step", type=int, default=0)
    ap.add_argument("--resume-overlay", type=str, default=None)
    ap.add_argument("--stage1-steps", type=int, default=8)
    ap.add_argument("--warmup-steps", type=int, default=4)
    ap.add_argument("--log-every", type=int, default=6)
    ap.add_argument("--eval-every", type=int, default=6)
    ap.add_argument("--save-every", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1.0e-5)
    ap.add_argument("--lora-lr", type=float, default=3.0e-4)
    ap.add_argument("--bias-lr", type=float, default=2.0e-3)
    ap.add_argument("--scalar-bias-lr", type=float, default=3.0e-2)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--lambda-kl", type=float, default=1.0)
    ap.add_argument("--kl-far-weight", type=float, default=0.35, help="Relative KL-to-stock weight for pos >= 1024")
    ap.add_argument("--far-bias-min", type=float, default=-4.0, help="Lower clamp for scalar lsa_far_bias (prevents gate closing)")
    ap.add_argument("--far-bias-max", type=float, default=0.5, help="Upper clamp for scalar lsa_far_bias")
    ap.add_argument("--lambda-ce", type=float, default=0.05)
    ap.add_argument("--ce-ramp-steps", type=int, default=50)
    ap.add_argument("--lambda-hid", type=float, default=0.30)
    ap.add_argument("--max-train-kl", type=float, default=0.025)
    ap.add_argument("--max-best-val-kl", type=float, default=0.0055)
    ap.add_argument("--max-best-val-chat-kl", type=float, default=0.0100, help="Max <1K chat/coding/agentic val KL for best_adapted_attn selection")
    ap.add_argument("--max-best-val-chat-kl-delta", type=float, default=0.0150, help="Max full-4K chat val KL drift vs Step-0 baseline for best_adapted_attn selection")
    ap.add_argument("--chat-kl-ratio", type=float, default=0.75, help="Fraction of KL anchor steps drawn from chat/coding/agentic bank when present")
    ap.add_argument("--kl-chat-len", type=int, default=1024, help="Contiguous <1K token length for chat/coding/agentic KL anchors (0.00000 at Step 0; avoids fighting >1K attention)")
    ap.add_argument("--ce-select-weight", type=float, default=1.0)
    ap.add_argument("--max-wall-sec", type=float, default=22200.0)
    ap.add_argument("--min-swa4k-mass", type=float, default=0.02)
    ap.add_argument("--min-lsa-mass", type=float, default=0.01)
    ap.add_argument("--kl-len", type=int, default=4096)
    ap.add_argument("--ce-len", type=int, default=16384)
    ap.add_argument("--cache-teacher-seqs", type=int, default=32)
    ap.add_argument("--q-blk", type=int, default=512)
    ap.add_argument("--chunk-experts", type=int, default=32)
    ap.add_argument("--layout", type=str, default="opt1", choices=["opt1", "opt2"], help="Attention layout: opt1 (33% long-range) or opt2 (50% long-range)")
    ap.add_argument("--lsa-qgate", action="store_true", help="Extend MODE_LSA attn_rel_bias to (16, 1025) for query-dependent far gate on d>=1024")
    ap.add_argument("--mid-slot", type=int, default=2)
    ap.add_argument("--lsa-slot", type=int, default=4)
    ap.add_argument("--mid-bias-init", type=str, default="zero", choices=["tail", "zero"])
    ap.add_argument("--mid-bias-scale", type=float, default=1.0)
    ap.add_argument("--mid-far-bias-init", type=float, default=-4.0)
    ap.add_argument("--lsa-far-bias-init", type=float, default=-4.0)
    ap.add_argument("--seed", type=int, default=20261125)
    return ap.parse_args()


if __name__ == "__main__":
    _args = parse_args()
    if _args.sft_pack:
        train_phase2_sft(_args)
    else:
        train_surgery(_args)
