#!/usr/bin/env python3
"""GEMDRAFT fast exact long-context DSpark forward + exact mb KL audit math.
Matches dspark.py (and dflash.cpp graph_inkling2) numerically to <1e-5 while supporting 100K+ context
in training and evaluation via:
  1. SWA-sliced context K/V for layers 0 and 2 (only [max(0, a_min - N_SWA) .. a_max - 1]).
  2. Anchor-only f_rnn computation (only positions a - 1).
  3. Chunked GQA online-softmax attention for Layer 1 full attention (no [Lq, 100K] mask tensor).
  4. Gradient-checkpointed chunked backward into all 100K context positions for Layer 1.
  5. Exact common_sampler_pq_mode_distribution KL(mb||p) and KL(p||mb) matching LLAMA_SPEC_MB_KL.
"""
import math
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
import dspark as D


def ctx_layer_kv(W, feat, pos, il, dtype=torch.float32):
    """Compute (K [N, 8, HD] roped, V [N, 8, HD]) for one drafter layer il on feat [N, 4, E]."""
    fuse = torch.softmax(W['dspark_fuse.weight'].float(), -1)
    f = feat.to(dtype)
    mix = torch.einsum('nke,k->ne', f, fuse[il].to(dtype))
    c = D.rms(mix, W[f'blk.{il}.dflare_norm.weight'].to(dtype))
    k = D.mm(c, W[f'blk.{il}.attn_k_ctx.weight']).reshape(-1, D.N_HEAD_KV, D.HD)
    v = D.mm(c, W[f'blk.{il}.attn_v_ctx.weight']).reshape(-1, D.N_HEAD_KV, D.HD)
    k = D.rope_neox(D.rms(k, W[f'blk.{il}.attn_k_ctx_norm.weight'].to(k.dtype)), pos)
    return k, v


def ctx_f_rnn(W, feat, dtype=torch.float32):
    """Compute f_rnn [N, E] for rows feat [N, 4, E]."""
    fuse = torch.softmax(W['dspark_fuse.weight'].float(), -1)
    f = feat.to(dtype)
    mix = torch.einsum('nke,k->ne', f, fuse[D.N_LAYER].to(dtype))
    return D.rms(mix, W['dspark_norm.weight'].to(dtype))


def build_ctx_kv_chunked(W, feat_cpu_or_gpu, a_min, a_max, dtype=torch.float32, kv_chunk=8192):
    """Build detached context K/V tensors for anchors in [a_min, a_max]:
    - Layers 0, 2 (SWA): positions [swa_lo .. a_max - 1], offset k0 = swa_lo.
    - Layer 1 (FULL):    positions [0 .. a_max - 1], offset k0 = 0 (built in kv_chunk chunks to save VRAM).
    Returns dict(kv=[(K0,V0), (K1,V1), (K2,V2)], k0=[swa_lo, 0, swa_lo], a_max=a_max).
    """
    dev = W['dspark_fuse.weight'].device
    swa_lo = max(0, int(a_min) - D.N_SWA)
    a_max = int(a_max)
    kvs = [None, None, None]
    k0s = [swa_lo, 0, swa_lo]

    def _slice_feat(lo, hi):
        f = feat_cpu_or_gpu[lo:hi]
        if f.device != dev:
            f = f.to(dev, non_blocking=True)
        return f

    with torch.no_grad():
        for il in range(D.N_LAYER):
            lo = k0s[il]
            n = a_max - lo
            if n <= kv_chunk:
                pos = torch.arange(lo, a_max, device=dev)
                kvs[il] = ctx_layer_kv(W, _slice_feat(lo, a_max), pos, il, dtype)
            else:
                ks, vs = [], []
                for p0 in range(lo, a_max, kv_chunk):
                    p1 = min(a_max, p0 + kv_chunk)
                    pos = torch.arange(p0, p1, device=dev)
                    k, v = ctx_layer_kv(W, _slice_feat(p0, p1), pos, il, dtype)
                    ks.append(k)
                    vs.append(v)
                kvs[il] = (torch.cat(ks, 0), torch.cat(vs, 0))
    return dict(kv=kvs, k0=k0s, a_max=a_max)


def backward_ctx_kv_chunked(Wl, feat_cpu_or_gpu, ctx_leaves, k0s, a_max, dtype=torch.float32, kv_chunk=4096):
    """Backpropagate gradients from ctx_leaves [(K0_l, V0_l), ...] into Wl in memory-bounded chunks."""
    dev = Wl['dspark_fuse.weight'].device

    def _slice_feat(lo, hi):
        f = feat_cpu_or_gpu[lo:hi]
        if f.device != dev:
            f = f.to(dev, non_blocking=True)
        return f

    for il in range(D.N_LAYER):
        kl, vl = ctx_leaves[il]
        gk, gv = kl.grad, vl.grad
        if gk is None and gv is None:
            continue
        lo = k0s[il]
        for p0 in range(lo, a_max, kv_chunk):
            p1 = min(a_max, p0 + kv_chunk)
            o0, o1 = p0 - lo, p1 - lo
            gk_s = gk[o0:o1] if gk is not None else None
            gv_s = gv[o0:o1] if gv is not None else None
            if (gk_s is None or gk_s.abs().max() == 0) and (gv_s is None or gv_s.abs().max() == 0):
                continue
            pos = torch.arange(p0, p1, device=dev)
            k, v = ctx_layer_kv(Wl, _slice_feat(p0, p1), pos, il, dtype)
            outs, grads = [], []
            if gk_s is not None:
                outs.append(k); grads.append(gk_s)
            if gv_s is not None:
                outs.append(v); grads.append(gv_s)
            torch.autograd.backward(outs, grads)


def _gqa_chunked_attn_impl(q, Kc, Vc, kb, vb, anchors, k0, swa, bk_size=4096):
    """Exact GQA online-softmax attention for one layer.
    q:  [nA, BLOCK, 24, HD]
    Kc, Vc: [Lc, 8, HD] for context positions k0..k0+Lc-1
    kb, vb: [nA, BLOCK, 8, HD] for own-block positions
    Returns o: [nA, BLOCK, 24 * HD] in q.dtype.
    """
    nA, B, nH, HD = q.shape
    nKV = D.N_HEAD_KV
    rep = nH // nKV  # 3
    Lq = nA * B
    Lc = Kc.shape[0]
    dev = q.device
    scale = 1.0 / math.sqrt(HD)

    # For short contexts (<= 8192), standard PyTorch SDPA is fastest and already tiny.
    if Lc <= 8192:
        cpos = k0 + torch.arange(Lc, device=dev)
        vis = cpos[None, :] < anchors[:, None]
        if swa:
            vis = vis & (cpos[None, :] >= anchors[:, None] - D.N_SWA)
        blk = torch.eye(nA, dtype=torch.bool, device=dev).repeat_interleave(B, 0).repeat_interleave(B, 1)
        mask = torch.cat([vis.repeat_interleave(B, 0), blk], 1)[None, None]
        Kall = torch.cat([Kc.to(q.dtype), kb.reshape(Lq, nKV, HD)], 0)
        Vall = torch.cat([Vc.to(q.dtype), vb.reshape(Lq, nKV, HD)], 0)
        qq = q.reshape(Lq, nH, HD).transpose(0, 1)[None]
        kk = Kall.repeat_interleave(rep, 1).transpose(0, 1)[None]
        vv = Vall.repeat_interleave(rep, 1).transpose(0, 1)[None]
        o = F.scaled_dot_product_attention(qq, kk, vv, attn_mask=mask, scale=scale)
        return o[0].transpose(0, 1).reshape(nA, B, nH * HD)

    # Long-context exact path (full attention over 10K-100K+ keys, zero huge mask!):
    # Split context at a_min: prefix [0 .. pref_n) is visible to ALL queries (no mask!);
    # tail [pref_n .. Lc) + own block [Lq] uses a small mask.
    assert not swa, "SWA context should already be sliced <= 8192"
    a_min = int(anchors.min())
    pref_n = max(0, min(Lc, a_min - k0))

    # Reshape Q: [Lq, 8, 3, HD] -> [8, 3*Lq, HD]
    # Note: head h in 0..23 maps to kv_head = h // 3, group_idx = h % 3
    qg = q.reshape(Lq, nKV, rep, HD).permute(1, 2, 0, 3).reshape(nKV, rep * Lq, HD)

    # Tail + block chunk first (always non-empty because every query attends to its own block)
    K_tail = Kc[pref_n:].to(q.dtype)
    V_tail = Vc[pref_n:].to(q.dtype)
    Lt = K_tail.shape[0]
    K_tb = torch.cat([K_tail, kb.reshape(Lq, nKV, HD)], 0).transpose(0, 1)  # [8, Lt+Lq, HD]
    V_tb = torch.cat([V_tail, vb.reshape(Lq, nKV, HD)], 0).transpose(0, 1)

    tpos = (k0 + pref_n) + torch.arange(Lt, device=dev)
    vis_t = tpos[None, :] < anchors[:, None]  # [nA, Lt]
    blk = torch.eye(nA, dtype=torch.bool, device=dev).repeat_interleave(B, 0).repeat_interleave(B, 1)
    mask_tb = torch.cat([vis_t.repeat_interleave(B, 0), blk], 1)  # [Lq, Lt+Lq]
    mask_tb = mask_tb[None, None, :, :].expand(1, rep, Lq, Lt + Lq).reshape(1, rep * Lq, Lt + Lq)

    scores = torch.bmm(qg, K_tb.transpose(1, 2)).float() * scale
    scores = scores.masked_fill(~mask_tb, float('-inf'))
    m = scores.amax(dim=-1, keepdim=True)
    p = torch.exp(scores - m)
    l = p.sum(dim=-1, keepdim=True)
    acc = torch.bmm(p.to(V_tb.dtype), V_tb).float()

    # Stream through unmasked prefix in chunks of bk_size
    for c0 in range(0, pref_n, bk_size):
        c1 = min(pref_n, c0 + bk_size)
        K_blk = Kc[c0:c1].to(q.dtype).transpose(0, 1)  # [8, bk, HD]
        V_blk = Vc[c0:c1].to(q.dtype).transpose(0, 1)
        sc = torch.bmm(qg, K_blk.transpose(1, 2)).float() * scale
        m_blk = sc.amax(dim=-1, keepdim=True)
        m_new = torch.maximum(m, m_blk)
        alpha = torch.exp(m - m_new)
        p_blk = torch.exp(sc - m_new)
        l = l * alpha + p_blk.sum(dim=-1, keepdim=True)
        acc = acc * alpha + torch.bmm(p_blk.to(V_blk.dtype), V_blk).float()
        m = m_new

    out = (acc / l).to(q.dtype)  # [8, rep*Lq, HD]
    return out.reshape(nKV, rep, Lq, HD).permute(2, 0, 1, 3).reshape(nA, B, nH * HD)


def block_forward_fast(W, frozen, ctx_kv, ctx_k0, anchors, anchor_tok, dtype=torch.float32,
                       use_ckpt=False, bk_size=4096):
    """Exact mirror of dspark.block_forward with per-layer k0 and chunked long-context Layer 1."""
    dev = anchors.device
    nA = anchors.shape[0]
    x = torch.empty(nA, D.BLOCK, D.N_EMBD, device=dev, dtype=dtype)
    x[:, 0] = D.rms(frozen.embed(anchor_tok), frozen.tok_norm).to(dtype)
    x[:, 1:] = W['mask_embd.weight'].to(dtype)
    pos = anchors[:, None] + torch.arange(D.BLOCK, device=dev)[None, :]

    for il in range(D.N_LAYER):
        p = f'blk.{il}.'
        h = D.rms(x, W[p + 'attn_norm.weight'].to(dtype))
        q = D.mm(h, W[p + 'attn_q.weight']).reshape(nA, D.BLOCK, D.N_HEAD, D.HD)
        k = D.mm(h, W[p + 'attn_k.weight']).reshape(nA, D.BLOCK, D.N_HEAD_KV, D.HD)
        v = D.mm(h, W[p + 'attn_v.weight']).reshape(nA, D.BLOCK, D.N_HEAD_KV, D.HD)
        q = D.rope_neox(D.rms(q, W[p + 'attn_q_norm.weight'].to(dtype)), pos)
        k = D.rope_neox(D.rms(k, W[p + 'attn_k_norm.weight'].to(dtype)), pos)
        Kc, Vc = ctx_kv[il]
        swa = il in D.SWA_LAYERS
        if use_ckpt and (not swa) and Kc.shape[0] > 8192:
            o = checkpoint(_gqa_chunked_attn_impl, q, Kc, Vc, k, v, anchors, ctx_k0[il], swa, bk_size, use_reentrant=False)
        else:
            o = _gqa_chunked_attn_impl(q, Kc, Vc, k, v, anchors, ctx_k0[il], swa, bk_size)
        x = x + D.mm(o, W[p + 'attn_output.weight'])
        h = D.rms(x, W[p + 'ffn_norm.weight'].to(dtype))
        g = D.mm(h, W[p + 'ffn_gate.weight'])
        u = D.mm(h, W[p + 'ffn_up.weight'])
        x = x + D.mm(F.silu(g) * u, W[p + 'ffn_down.weight'])
    return D.rms(x, W['output_norm.weight'].to(dtype))


def mb_mode_law_kl(p, pid, q, qid, eog=D.EOG_IDS):
    """Exact differentiable PyTorch mirror of common_sampler_pq_mode_distribution (common/sampling.cpp).
    Returns dict(law, kl_mb_p, kl_p_mb, target_H) per row [R].
    """
    eq = pid[:, :, None] == qid[:, None, :]              # [R, Kp, Kq]
    q_at_p = (eq.to(q.dtype) * q[:, None, :]).sum(-1)    # [R, Kp]
    res = torch.clamp(p - q_at_p, min=0.0)
    exc = torch.clamp(q_at_p - p, min=0.0)
    total = res.sum(-1, keepdim=True)
    eog_t = eog.to(pid.device) if torch.is_tensor(eog) else torch.tensor(list(eog), device=pid.device)
    non_eog = ~torch.isin(pid, eog_t)
    ok = (p[:, :, None] >= p[:, None, :]) & non_eog[:, :, None] & non_eog[:, None, :] & (total[:, :, None] > 0)
    moved = torch.where(ok, exc[:, :, None] * res[:, None, :] / total[:, :, None].clamp_min(1e-30), torch.zeros_like(p[:, :, None]))
    law = (p + moved.sum(dim=2) - moved.sum(dim=1)).clamp_min(0.0)

    # KL(mb || p) = sum law * log(law / p) over p > 0, law > 0
    log_p = torch.log(p.clamp_min(1e-30))
    log_l = torch.log(law.clamp_min(1e-30))
    kl_mb_p = torch.where((law > 1e-12) & (p > 1e-12), law * (log_l - log_p), torch.zeros_like(p)).sum(-1)
    kl_p_mb = torch.where((p > 1e-12) & (law > 1e-12), p * (log_p - log_l), torch.zeros_like(p)).sum(-1)
    target_H = torch.where(p > 1e-12, -p * log_p, torch.zeros_like(p)).sum(-1)
    return dict(law=law, kl_mb_p=kl_mb_p, kl_p_mb=kl_p_mb, target_H=target_H)


def union_accept(p, pid, logits, k=20, temp=1.0):
    """Smooth acceptance over union(top_k(logits), pid) so target tokens outside drafter's top-K still get direct
    acceptance gradient! Returns A_union [R]."""
    _, qid = torch.topk(logits, k, -1)                   # [R, K]
    # Concatenate qid and pid, mask duplicate pid entries that already appear in qid
    dup = (pid[:, :, None] == qid[:, None, :]).any(-1)   # [R, Kp]
    u_ids = torch.cat([qid, pid], dim=-1)                # [R, K + Kp]
    u_vals = logits.gather(1, u_ids) / temp
    mask_dup = torch.cat([torch.zeros_like(qid, dtype=torch.bool), dup], dim=-1)
    u_vals = u_vals.masked_fill(mask_dup, -1e9)
    u_q = torch.softmax(u_vals, -1)                      # [R, K + Kp]
    # Map u_q back to pid positions
    eq = pid[:, :, None] == u_ids[:, None, :]            # [R, Kp, K + Kp]
    # Zero duplicate columns in eq so we don't double-count
    eq = eq & (~mask_dup[:, None, :])
    q_at_p = (eq.to(u_q.dtype) * u_q[:, None, :]).sum(-1)
    return torch.minimum(p, q_at_p).sum(-1)
