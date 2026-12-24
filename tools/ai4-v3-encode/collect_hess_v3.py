#!/usr/bin/env python3
"""Mixed-Length Multi-Domain Full-Hessian (H = X^T X) Collector for ai4-v3-encode.

Supports BOTH architectures:
  - --arch qwen35   : Qwen 3.5 / 27B (64 layers, GDN + Full Attention, K_max = 17,408)
  - --arch inkling2 : Inkling 2 Mini (24 physical layers, 3-pass looped core L6-L17, 128 top-8 MoE experts)

v2 Upgrades:
  1. Mixed-Length CALIB-H v2 Loader (512K default or 1M Inkling extended pack):
     - Loads BOTH broad short/med chunks (2K-4K) AND genuine continuous long trajectories (16K-32K)
       split strictly by source_group into half_a (H_fit) and half_b (H_val) across all 4 pillars.
     - Preserves realistic chat templates & <think> reasoning spans while applying explicit
       per-position clip_mask (0 on BOS/first-8 sinks/delimiters) + dynamic L2 norm clipping (>10x median).
  2. Chunked Streaming Prefill (--chunk-size 2048):
     - Carries exact KV + GDN/sconv recurrent state across chunks of 16K-32K sequences so long
       trajectories run cleanly on 24 GB RTX 3090 or 40/80 GB Colab A100 with zero OOM!
     - Includes pure-CPU equivalence unit test (--test-chunked-equiv) verifying max_abs_diff < 1e-5
       between full-sequence and chunked-streaming prefill on BOTH causal attention and recurrent state.
  3. Empirical-Bayes Layer-Pooled Per-Expert Shrinkage (--ink-expert-shrink tau, default 4096.0):
     - For Inkling 2 Mini (--ink-per-expert), computes:
         H_{e,shrunk} = (n_e * H_e + tau * H_layer) / (n_e + tau)
       so cold/rarely-routed experts never overfit finite-sample noise while hot experts keep
       their specialist cross-channel covariance!
  4. Half-Split Source-Disjoint H_val + Closed-Form Ledoit-Wolf CV Damping:
     - Always saves BOTH {tag}.triu.f32 (H_full) AND {tag}.val.triu.f32 (strictly held-out H_val)
       so every layer benchmark reports held-out H_val SQNR beside in-sample H_fit SQNR.
"""
from __future__ import annotations

import argparse
import faulthandler
import gc
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

faulthandler.enable()

import numpy as np

from hess_naming import collector_stem

PILLARS_4 = ("knowledge", "coding", "agentic", "rag")


def load_4pillar_corpus(
    calib_dir: Path,
    arch: str,
    max_short_per_half: int = 0,
    max_long_per_half: int = 0,
) -> Tuple[Dict[str, Dict[str, List[Tuple[np.ndarray, np.ndarray]]]], dict]:
    """Load & strictly verify CALIB-H (v1 or v2 mixed-length short+long) from build_calib_4pillar.py.

    Returns:
      halves[half_name][pillar] = list of (ids[seq_len] int32, clip_mask[seq_len] uint8) sequences
      audit dict
    """
    audit_path = calib_dir / "calib_4pillar_audit.json"
    if not audit_path.is_file():
        raise FileNotFoundError(f"Missing 4-pillar audit manifest: {audit_path}")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))

    # Ironclad firewall enforcement BEFORE any GPU forward pass
    if float(audit.get("special_token_frac", 1.0)) != 0.0:
        raise ValueError(f"CALIB-H REJECTED: special_token_frac={audit.get('special_token_frac')} != 0.0")
    if int(audit.get("e21_12gram_overlap", -1)) != 0:
        raise ValueError(f"CALIB-H REJECTED: e21_12gram_overlap={audit.get('e21_12gram_overlap')} != 0")
    if int(audit.get("mix_12gram_overlap", -1)) != 0:
        raise ValueError(f"CALIB-H REJECTED: mix_12gram_overlap={audit.get('mix_12gram_overlap')} != 0")
    if int(audit.get("holdout_12gram_overlap", -1)) != 0:
        raise ValueError(f"CALIB-H REJECTED: holdout_12gram_overlap={audit.get('holdout_12gram_overlap')} != 0")
    if int(audit.get("cross_partition_source_group_overlaps", 0)) != 0:
        raise ValueError("CALIB-H REJECTED: cross_partition_source_group_overlaps != 0")
    if not audit.get("leakage_audit", {}).get("all_pass", False):
        raise ValueError("CALIB-H REJECTED: leakage_audit.all_pass is False")

    bal = audit.get("pillar_balance_frac", {})
    for p in PILLARS_4:
        if abs(float(bal.get(p, 0.0)) - 0.25) > 0.005:
            raise ValueError(f"CALIB-H REJECTED: pillar '{p}' balance={bal.get(p)} != 0.25")

    npz_name = "calib_qwen27b.npz" if arch == "qwen35" else "calib_inkling2_mini.npz"
    npz_path = calib_dir / npz_name
    if not npz_path.is_file():
        raise FileNotFoundError(f"Missing pre-tokenized CALIB-H NPZ for arch={arch}: {npz_path}")

    z = np.load(npz_path)
    halves: Dict[str, Dict[str, List[Tuple[np.ndarray, np.ndarray]]]] = {"half_a": {}, "half_b": {}}
    n_short_tok = 0
    n_long_tok = 0
    n_active = 0

    for hname in ("half_a", "half_b"):
        for p in PILLARS_4:
            seqs: List[Tuple[np.ndarray, np.ndarray]] = []
            # v2 mixed-length layout (short + long)
            ks_ids = f"{p}_short_{hname}"
            ks_msk = f"{p}_short_{hname}_mask"
            kl_ids = f"{p}_long_{hname}"
            kl_msk = f"{p}_long_{hname}_mask"
            if ks_ids in z:
                s_ids = np.asarray(z[ks_ids], dtype=np.int32)
                s_msk = np.asarray(z[ks_msk], dtype=np.uint8) if ks_msk in z else np.ones_like(s_ids, dtype=np.uint8)
                if max_short_per_half > 0:
                    s_ids, s_msk = s_ids[:max_short_per_half], s_msk[:max_short_per_half]
                for ci in range(s_ids.shape[0]):
                    seqs.append((s_ids[ci], s_msk[ci]))
                    n_short_tok += int(s_ids[ci].size)
                    n_active += int(s_msk[ci].sum())
            elif f"{p}_{hname}" in z:
                # v1 backward compatibility
                s_ids = np.asarray(z[f"{p}_{hname}"], dtype=np.int32)
                s_msk = np.asarray(z[f"{p}_{hname}_mask"], dtype=np.uint8) if f"{p}_{hname}_mask" in z else np.ones_like(s_ids, dtype=np.uint8)
                if max_short_per_half > 0:
                    s_ids, s_msk = s_ids[:max_short_per_half], s_msk[:max_short_per_half]
                for ci in range(s_ids.shape[0]):
                    seqs.append((s_ids[ci], s_msk[ci]))
                    n_short_tok += int(s_ids[ci].size)
                    n_active += int(s_msk[ci].sum())

            if kl_ids in z:
                l_ids = np.asarray(z[kl_ids], dtype=np.int32)
                l_msk = np.asarray(z[kl_msk], dtype=np.uint8) if kl_msk in z else np.ones_like(l_ids, dtype=np.uint8)
                if max_long_per_half > 0:
                    l_ids, l_msk = l_ids[:max_long_per_half], l_msk[:max_long_per_half]
                for ci in range(l_ids.shape[0]):
                    seqs.append((l_ids[ci], l_msk[ci]))
                    n_long_tok += int(l_ids[ci].size)
                    n_active += int(l_msk[ci].sum())
            halves[hname][p] = seqs

    n_tok = n_short_tok + n_long_tok
    k_max = 17408 if arch == "qwen35" else 3072
    print(
        f"[collect_hess_v3] Certified CALIB-H loaded ({arch}): {n_tok:,} tok "
        f"(short={n_short_tok:,}, long={n_long_tok:,}, active={n_active:,}), "
        f"N/K_max={n_tok / float(k_max):.2f}x -> {npz_path}",
        flush=True,
    )
    return halves, audit


def shrink_expert_hessian_eb(H_expert: np.ndarray, n_expert: int, H_layer: np.ndarray, tau: float = 4096.0) -> np.ndarray:
    """Empirical-Bayes layer-pooled shrinkage for per-expert MoE Hessians:
        H_{e,shrunk} = (n_e * H_e + tau * H_layer) / (n_e + tau)
    Prevents cold/rarely-routed Inkling experts from overfitting finite-sample noise.
    """
    if n_expert <= 0:
        return H_layer.copy()
    w = float(n_expert) / (float(n_expert) + max(0.0, float(tau)))
    return w * H_expert + (1.0 - w) * H_layer


def compute_halfsplit_cv_shrinkage(H_fit: np.ndarray, H_val: np.ndarray) -> dict:
    """Closed-form half-split cross-validated Ledoit-Wolf shrinkage between source-disjoint H_fit & H_val.

    Evaluated in 512-row blocks to keep working memory < 150 MB even for K=17408 (2.42 GB matrices).
    """
    K = H_fit.shape[0]
    denom = 0.0
    num = 0.0
    diff_sq = 0.0
    hv_sq = 0.0
    blk = 512
    for r0 in range(0, K, blk):
        r1 = min(K, r0 + blk)
        hf = 0.5 * (H_fit[r0:r1, :] + H_fit[:, r0:r1].T)
        hv = 0.5 * (H_val[r0:r1, :] + H_val[:, r0:r1].T)
        diff = hf - hv
        diff_sq += float(np.sum(diff * diff))
        hv_sq += float(np.sum(hv * hv))
        # Subtract 1.0 on diagonal entries (i, i) for i in [r0, r1)
        rows_idx = np.arange(r1 - r0)
        hf[rows_idx, rows_idx + r0] -= 1.0
        denom += float(np.sum(hf * hf))
        num += float(np.sum(diff * hf))
    if denom <= 1e-30:
        alpha = 0.05
    else:
        alpha = max(0.01, min(0.85, num / denom))
    damp_cv = alpha / max(1.0 - alpha, 1e-6)
    rel_frob_diff = math.sqrt(diff_sq / max(hv_sq, 1e-30))
    return {
        "alpha_lw_cv": round(alpha, 5),
        "recommended_damp_cv": round(min(1.0, damp_cv), 4),
        "half_split_rel_frob_diff": round(rel_frob_diff, 5),
    }


def score_layer_in_vs_heldout_sqnr(W_ref: np.ndarray, W_q: np.ndarray, H_fit: np.ndarray, H_val: np.ndarray) -> dict:
    """Mandatory honest layer scorer: ALWAYS reports held-out H_val SQNR beside in-sample H_fit SQNR."""
    W = np.asarray(W_ref, dtype=np.float64)
    E = W - np.asarray(W_q, dtype=np.float64)
    unwt_sqnr = 10.0 * math.log10(max(float(np.sum(W * W)), 1e-30) / max(float(np.sum(E * E)), 1e-30))

    def _h_sqnr(H: np.ndarray) -> float:
        Hf = np.asarray(H, dtype=np.float64)
        sig = float(np.sum((W @ Hf) * W))
        err = float(np.sum((E @ Hf) * E))
        return 10.0 * math.log10(max(sig, 1e-30) / max(err, 1e-30))

    in_db = _h_sqnr(H_fit)
    val_db = _h_sqnr(H_val)
    return {
        "unweighted_sqnr_db": round(unwt_sqnr, 3),
        "in_sample_hfit_sqnr_db": round(in_db, 3),
        "held_out_hval_sqnr_db": round(val_db, 3),
        "overfit_gap_db": round(in_db - val_db, 3),
    }


def compute_pillar_diagnostics(per_pillar_diags: Dict[str, np.ndarray], per_pillar_counts: Dict[str, int]) -> dict:
    doms = sorted(per_pillar_diags.keys())
    raw_means: Dict[str, float] = {}
    outlier_ratios: Dict[str, float] = {}
    norm_vecs: Dict[str, np.ndarray] = {}

    for dn in doms:
        d = np.maximum(per_pillar_diags[dn].astype(np.float64), 0.0)
        m = float(np.mean(d))
        raw_means[dn] = m
        outlier_ratios[dn] = float(np.max(d) / (float(np.median(d)) + 1e-30))
        norm_vecs[dn] = d / (np.linalg.norm(d) + 1e-30)

    grand_mean = sum(raw_means.values()) / max(1, len(raw_means))
    fisher_domains = {dn: round(raw_means[dn] / max(grand_mean, 1e-30), 6) for dn in doms}
    vals = list(fisher_domains.values())
    mean_f = sum(vals) / max(1, len(vals))
    std_f = math.sqrt(sum((v - mean_f) ** 2 for v in vals) / max(1, len(vals)))

    cos_pairs: Dict[str, float] = {}
    for i in range(len(doms)):
        for j in range(i + 1, len(doms)):
            cos_pairs[f"{doms[i]}_vs_{doms[j]}"] = round(float(np.dot(norm_vecs[doms[i]], norm_vecs[doms[j]])), 5)

    return {
        "tokens_per_pillar": {dn: int(per_pillar_counts.get(dn, 0)) for dn in doms},
        "raw_mean_diag": {dn: raw_means[dn] for dn in doms},
        "outlier_max_over_med": {dn: round(outlier_ratios[dn], 3) for dn in doms},
        "fisher_domains": fisher_domains,
        "pillar_dispersion_cv": round(std_f / max(mean_f, 1e-30), 5),
        "diag_cosine_pairs": cos_pairs,
    }


def save_hess_triu_f32(
    H_f64: np.ndarray,
    path_triu: Path,
    path_diag: Optional[Path] = None,
    compute_theo: bool = True,
) -> dict:
    K = H_f64.shape[0]
    if H_f64.ndim != 2 or H_f64.shape[1] != K:
        raise ValueError(f"Expected square Hessian matrix, got shape {H_f64.shape} for {path_triu}")
    diag = np.diag(H_f64).astype(np.float64, copy=True)
    if not np.isfinite(diag).all():
        raise ValueError(f"REFUSING to save Hessian {path_triu}: NaN/Inf detected on diagonal!")

    # Row-streamed upper-triangle write with per-row finite check & atomic rename
    tmp_triu = Path(str(path_triu) + ".tmp")
    try:
        with open(tmp_triu, "wb") as f:
            for r in range(K):
                row = 0.5 * (H_f64[r, r:] + H_f64[r:, r])
                if not np.isfinite(row).all():
                    raise ValueError(f"REFUSING to save Hessian {path_triu}: NaN/Inf detected at row {r}!")
                row_f32 = row.astype(np.float32)
                if not np.isfinite(row_f32).all():
                    raise ValueError(f"REFUSING to save Hessian {path_triu}: FP32 overflow at row {r}!")
                row_f32.tofile(f)
        os.replace(tmp_triu, path_triu)
    except Exception:
        tmp_triu.unlink(missing_ok=True)
        raise

    if path_diag is not None:
        tmp_diag = Path(str(path_diag) + ".tmp")
        diag.tofile(tmp_diag)
        os.replace(tmp_diag, path_diag)

    mean_d = float(np.mean(diag))
    theo_db = 0.0
    if compute_theo:
        if K <= 8192:
            A = 0.5 * (H_f64 + H_f64.T)
            A[np.diag_indices(K)] += 0.05 * max(mean_d, 1e-12)
            try:
                L = np.linalg.cholesky(A)
                log_gm = 2.0 * float(np.mean(np.log(np.maximum(np.diag(L), 1e-30))))
                am = float(np.mean(np.diag(A)))
                theo_db = 10.0 * (math.log10(max(am, 1e-30)) - log_gm / math.log(10.0))
            except np.linalg.LinAlgError:
                theo_db = 0.0
            del A
        else:
            # For large K (e.g. 17408x17408 ffn_down), compute theoretical gain on GPU in FP32 (1.2 GB VRAM, ~0.04s)
            # instead of CPU OpenBLAS dpotrf (~40s + multi-GB RAM + OMP/OpenBLAS contention).
            try:
                import torch
                if torch.cuda.is_available():
                    with torch.no_grad():
                        A_t = torch.empty((K, K), dtype=torch.float32, device="cuda:0")
                        blk = 1024
                        for r0 in range(0, K, blk):
                            r1 = min(K, r0 + blk)
                            sym_blk = (0.5 * (H_f64[r0:r1, :] + H_f64[:, r0:r1].T)).astype(np.float32)
                            A_t[r0:r1, :].copy_(torch.from_numpy(sym_blk), non_blocking=False)
                        A_t.diagonal().add_(float(0.05 * max(mean_d, 1e-12)))
                        L_t = torch.linalg.cholesky(A_t)
                        log_gm = 2.0 * float(torch.log(L_t.diagonal().clamp(min=1e-30)).mean().item())
                        am = float(A_t.diagonal().mean().item())
                        theo_db = 10.0 * (math.log10(max(am, 1e-30)) - log_gm / math.log(10.0))
                        del A_t, L_t
                        torch.cuda.empty_cache()
            except Exception:
                theo_db = 0.0
    return {
        "K": K,
        "mean_diag": mean_d,
        "diag_max_over_med": float(np.max(diag) / (np.median(diag) + 1e-30)),
        "theo_ldlq_gain_db_d005": round(theo_db, 3),
        "triu_bytes": int(path_triu.stat().st_size),
    }


def parse_layer_set(s: str, n_layers: int) -> Set[int]:
    if not s or s == "none":
        return set()
    if s == "all":
        return set(range(n_layers))
    res: Set[int] = set()
    for part in s.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            res.update(range(int(a), int(b) + 1))
        elif part:
            res.add(int(part))
    return res


def _masked_clipped_gram_torch(x, clip_mask_t, norm_clip_mult: float = 10.0):
    import torch

    xf = x.detach().reshape(-1, x.shape[-1]).float()
    if clip_mask_t is not None and clip_mask_t.numel() == xf.shape[0]:
        xf = xf[clip_mask_t.reshape(-1) > 0]
    if xf.shape[0] == 0:
        return None, 0, 0
    norms = torch.linalg.vector_norm(xf, dim=-1)
    med = torch.median(norms).clamp(min=1e-6)
    ok = norms <= (norm_clip_mult * med)
    n_clipped = int((~ok).sum().item())
    xf = xf[ok]
    if xf.shape[0] == 0:
        return None, 0, n_clipped
    return (xf.T @ xf).double(), int(xf.shape[0]), n_clipped


def _finalize_halfsplit_slot(
    acc_slot: Dict[Tuple[str, str], np.ndarray],
    cnt_slot: Dict[Tuple[str, str], int],
    clipped_cnt: int,
    dom_names: Sequence[str],
    out_dir: Path,
    tag_name: str,
) -> Tuple[dict, dict, np.ndarray]:
    """Trace-normalize each pillar equally within half_a (H_fit) and half_b (H_val); returns (summary, diag_rep, H_full)."""
    half_mats: Dict[str, np.ndarray] = {}
    full_per_pillar_diag: Dict[str, np.ndarray] = {}
    full_per_pillar_cnt: Dict[str, int] = {dn: 0 for dn in dom_names}

    for hname in ("half_a", "half_b"):
        H_h = None
        present = 0
        for dn in dom_names:
            key = (hname, dn)
            if key not in acc_slot or cnt_slot.get(key, 0) <= 0:
                continue
            Hd = acc_slot[key] / float(cnt_slot[key])
            dvec = np.diag(Hd).copy()
            full_per_pillar_diag[dn] = dvec if dn not in full_per_pillar_diag else (full_per_pillar_diag[dn] + dvec)
            full_per_pillar_cnt[dn] += cnt_slot[key]
            Hd = Hd / max(float(np.mean(dvec)), 1e-30)
            H_h = Hd if H_h is None else (H_h + Hd)
            present += 1
        assert H_h is not None and present > 0, f"No activations accumulated for {tag_name} ({hname})"
        H_h /= float(present)
        half_mats[hname] = H_h

    for dn in list(full_per_pillar_diag.keys()):
        full_per_pillar_diag[dn] *= 0.5

    H_fit, H_val = half_mats["half_a"], half_mats["half_b"]
    H_full = 0.5 * (H_fit + H_val)

    st = save_hess_triu_f32(H_full, out_dir / f"{tag_name}.triu.f32", out_dir / f"{tag_name}.diag.f64", compute_theo=True)
    save_hess_triu_f32(H_val, out_dir / f"{tag_name}.val.triu.f32", None, compute_theo=False)
    cv = compute_halfsplit_cv_shrinkage(H_fit, H_val)
    diag_rep = compute_pillar_diagnostics(full_per_pillar_diag, full_per_pillar_cnt)
    st.update(cv)
    st["massive_act_tokens_clipped"] = int(clipped_cnt)
    st["pillar_dispersion_cv"] = diag_rep["pillar_dispersion_cv"]
    return st, diag_rep, H_full


DEFAULT_LIB_GGML = "build/bin/libggml-base.so"


class Qwen35SpineGGUFLoader:
    """Decode Qwen 3.5 27B shipped/rehealed GGUF spine weights through libggml-base.so.

    Loads quantized linear projections (with exact inverse GDN V-head permutation (3,16,128)->(16,3,128))
    and healed RMSNorm weights (subtracting +1.0 for Gemma-style norms) from a shipped GGUF spine
    (e.g. a quantized or polished GGUF), so collected Hessians match real post-quant/post-polish
    activations instead of unquantized BF16 activations.
    """

    HF_LAYER_TO_GGUF = {
        "input_layernorm.weight": ("attn_norm.weight", "norm_minus1"),
        "post_attention_layernorm.weight": ("post_attention_norm.weight", "norm_minus1"),
        "self_attn.q_norm.weight": ("attn_q_norm.weight", "norm_minus1"),
        "self_attn.k_norm.weight": ("attn_k_norm.weight", "norm_minus1"),
        "linear_attn.norm.weight": ("ssm_norm.weight", "raw"),
        "mlp.gate_proj.weight": ("ffn_gate.weight", "linear"),
        "mlp.up_proj.weight": ("ffn_up.weight", "linear"),
        "mlp.down_proj.weight": ("ffn_down.weight", "linear"),
        "linear_attn.in_proj_qkv.weight": ("attn_qkv.weight", "gdn_qkv"),
        "linear_attn.in_proj_z.weight": ("attn_gate.weight", "gdn_gate"),
        "linear_attn.out_proj.weight": ("ssm_out.weight", "gdn_out"),
        "self_attn.q_proj.weight": ("attn_q.weight", "linear"),
        "self_attn.k_proj.weight": ("attn_k.weight", "linear"),
        "self_attn.v_proj.weight": ("attn_v.weight", "linear"),
        "self_attn.o_proj.weight": ("attn_output.weight", "linear"),
    }

    def __init__(self, gguf_path: str, lib_ggml_path: str = DEFAULT_LIB_GGML):
        import ctypes
        from encode_v3_driver import SLAB16_TYPES, read_gguf_header, setup_ggml_lib

        self.ctypes = ctypes
        self.SLAB16_TYPES = SLAB16_TYPES
        self.hdr = read_gguf_header(gguf_path)
        self.tmap = {t[0]: t for t in self.hdr["tensors"]}
        self.lib = setup_ggml_lib(lib_ggml_path)

    def _decode_gguf_f32(self, name: str) -> np.ndarray:
        from encode_v3_driver import bf16_u16_to_f32

        _, dims, tt, off = self.tmap[name]
        K = int(dims[0])
        shape = tuple(reversed([int(d) for d in dims]))
        M_tot = int(np.prod(shape[:-1])) if len(shape) > 1 else 1
        with open(self.hdr["path"], "rb") as f:
            f.seek(self.hdr["data_start"] + off)
            if tt == 0:
                return np.fromfile(f, dtype=np.float32, count=M_tot * K).reshape(shape).copy()
            if tt == 1:
                return np.ascontiguousarray(np.fromfile(f, dtype=np.float16, count=M_tot * K).reshape(shape), dtype=np.float32)
            if tt == 30:
                return bf16_u16_to_f32(np.fromfile(f, dtype=np.uint16, count=M_tot * K).reshape(shape))
            if tt in self.SLAB16_TYPES:
                sb = int(self.lib.ggml_ai4_slab_nbytes(tt, K))
                assert sb > 0 and M_tot % 16 == 0, f"Invalid slab16 {name}: tt={tt} M={M_tot} K={K}"
                out = np.empty((M_tot, K), dtype=np.float32)
                for g in range(M_tot // 16):
                    raw = f.read(sb)
                    slab_out = out[g * 16 : (g + 1) * 16]
                    ok = self.lib.ggml_ai4_dequantize_slab(
                        tt, self.ctypes.c_char_p(raw), K, 0,
                        slab_out.ctypes.data_as(self.ctypes.POINTER(self.ctypes.c_float)),
                    )
                    assert ok, f"ggml_ai4_dequantize_slab failed on {name} tt={tt} slab={g}"
                return out.reshape(shape)
            tr = self.lib.ggml_get_type_traits(tt).contents
            row_b = int(self.lib.ggml_row_size(tt, K))
            assert row_b > 0, f"ggml_row_size==0 for {name} tt={tt} K={K}"
            out = np.empty((M_tot, K), dtype=np.float32)
            for r in range(M_tot):
                raw = f.read(row_b)
                tr.to_float(
                    self.ctypes.c_char_p(raw),
                    out[r].ctypes.data_as(self.ctypes.POINTER(self.ctypes.c_float)),
                    K,
                )
            return out.reshape(shape)

    def load_hf_key_f32(self, hf_key: str) -> Optional[np.ndarray]:
        if hf_key == "model.language_model.embed_tokens.weight":
            return self._decode_gguf_f32("token_embd.weight") if "token_embd.weight" in self.tmap else None
        pfx = "model.language_model.layers."
        if not hf_key.startswith(pfx):
            return None
        rest = hf_key[len(pfx) :]
        li_str, sub = rest.split(".", 1)
        spec = self.HF_LAYER_TO_GGUF.get(sub)
        if spec is None:
            return None
        g_sfx, mode = spec
        gn = f"blk.{li_str}.{g_sfx}"
        if gn not in self.tmap:
            return None
        arr = self._decode_gguf_f32(gn)
        if mode == "norm_minus1":
            return (arr - 1.0).astype(np.float32, copy=False)
        if mode == "gdn_qkv":
            # Inverse GGUF (3, 16, 128) -> HF (16, 3, 128) on V rows [4096:10240]
            qk = arr[:4096]
            v = arr[4096:].reshape(3, 16, 128, arr.shape[1]).transpose(1, 0, 2, 3).reshape(6144, arr.shape[1])
            return np.ascontiguousarray(np.concatenate([qk, v], axis=0))
        if mode == "gdn_gate":
            return np.ascontiguousarray(arr.reshape(3, 16, 128, arr.shape[1]).transpose(1, 0, 2, 3).reshape(6144, arr.shape[1]))
        if mode == "gdn_out":
            return np.ascontiguousarray(arr.reshape(arr.shape[0], 3, 16, 128).transpose(0, 2, 1, 3).reshape(arr.shape[0], 6144))
        return arr


def test_spine_gguf_layer_cpu(spine_gguf: str, model_dir: str, lib_ggml: str, layer_idx: int = 0) -> dict:
    """Pure-CPU unit test: decode 1 real layer from --spine-gguf via libggml-base.so vs BF16 safetensors."""
    import struct
    from encode_v3_driver import bf16_u16_to_f32

    loader = Qwen35SpineGGUFLoader(spine_gguf, lib_ggml)
    st_dir = Path(model_dir)
    wmap = json.loads((st_dir / "model.safetensors.index.json").read_text())["weight_map"]

    def load_st_f32(hf_key: str) -> np.ndarray:
        with open(st_dir / wmap[hf_key], "rb") as f:
            hl = struct.unpack("<Q", f.read(8))[0]
            info = json.loads(f.read(hl).decode("utf-8"))[hf_key]
            f.seek(8 + hl + info["data_offsets"][0])
            nb = info["data_offsets"][1] - info["data_offsets"][0]
            if info["dtype"] == "BF16":
                return bf16_u16_to_f32(np.fromfile(f, np.uint16, nb // 2).reshape(info["shape"]))
            if info["dtype"] == "F16":
                return np.fromfile(f, np.float16, nb // 2).astype(np.float32).reshape(info["shape"])
            if info["dtype"] != "F32":
                raise ValueError(f"unsupported safetensors dtype {info['dtype']} for {hf_key} (expected BF16/F16/F32)")
            return np.fromfile(f, np.float32, nb // 4).reshape(info["shape"])

    pfx = f"model.language_model.layers.{layer_idx}."
    rows = []
    n_quant_diff = 0
    for sub, (g_sfx, mode) in loader.HF_LAYER_TO_GGUF.items():
        hf_key = pfx + sub
        if hf_key not in wmap:
            continue
        w_sp = loader.load_hf_key_f32(hf_key)
        assert w_sp is not None, f"Failed to load {hf_key} from {spine_gguf}"
        w_bf = load_st_f32(hf_key)
        assert w_sp.shape == w_bf.shape, f"Shape mismatch on {hf_key}: {w_sp.shape} vs {w_bf.shape}"
        assert np.isfinite(w_sp).all(), f"NaN/Inf in spine tensor {hf_key}"
        n_sp = float(np.linalg.norm(w_sp.astype(np.float64)))
        n_bf = float(np.linalg.norm(w_bf.astype(np.float64)))
        diff = float(np.linalg.norm((w_sp - w_bf).astype(np.float64)))
        rel_diff = diff / max(n_bf, 1e-12)
        cos = float(np.sum(w_sp.astype(np.float64) * w_bf.astype(np.float64)) / max(n_sp * n_bf, 1e-12))
        gn = f"blk.{layer_idx}.{g_sfx}"
        tt = int(loader.tmap[gn][2])
        if mode in ("linear", "gdn_qkv", "gdn_gate", "gdn_out"):
            assert cos > 0.95, f"Low cosine {cos:.5f} on {hf_key} (check GDN perm / rotation!)"
            if tt not in (0, 1, 30):
                assert rel_diff > 1e-3, f"Expected non-zero quant diff vs BF16 on {hf_key}, got {rel_diff}"
                n_quant_diff += 1
        rows.append({
            "gguf": gn, "tt": tt, "shape": list(w_sp.shape),
            "cos_vs_bf16": round(cos, 6), "rel_diff_vs_bf16": round(rel_diff, 6),
            "norm_ratio": round(n_sp / max(n_bf, 1e-12), 6), "nans": 0,
        })
    assert n_quant_diff >= 4, f"Expected >=4 quantized spine projections in layer {layer_idx}, got {n_quant_diff}"
    return {
        "spine_gguf_selftest": "PASS",
        "spine_gguf": spine_gguf,
        "layer_idx": layer_idx,
        "quant_tensors_verified_nonzero_diff": n_quant_diff,
        "tensors": rows,
    }


def collect_qwen27b_hessians(args, halves: Dict[str, Dict[str, List[Tuple[np.ndarray, np.ndarray]]]], calib_audit: dict) -> int:
    """Layer-by-layer streaming collector (BF16 or --spine-gguf) with chunked prefill carrying KV + GDN state."""
    import torch
    from safetensors import safe_open
    from transformers import AutoConfig
    from transformers.masking_utils import create_causal_mask
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        DynamicCache,
        Qwen3_5DecoderLayer,
        Qwen3_5TextRotaryEmbedding,
        create_recurrent_attention_mask,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    chunk_sz = max(512, int(args.chunk_size))
    spine_loader = Qwen35SpineGGUFLoader(args.spine_gguf, args.lib_ggml) if args.spine_gguf else None
    src_desc = f"spine={args.spine_gguf}" if spine_loader else f"bf16={args.model_dir}"
    print(f"[collect_hess_v3] arch=qwen35 ({src_desc}) Device={device}, chunk_size={chunk_sz}, clip_mult={args.norm_clip_mult}x", flush=True)

    cfg = AutoConfig.from_pretrained(args.model_dir, local_files_only=True)
    tcfg = cfg.text_config if hasattr(cfg, "text_config") else cfg
    if not getattr(tcfg, "_attn_implementation", None):
        tcfg._attn_implementation = "sdpa"
    n_layers = int(tcfg.num_hidden_layers)

    ffn_in_layers = parse_layer_set(args.ffn_in_layers, n_layers)
    ffn_down_layers = parse_layer_set(args.ffn_down_layers, n_layers)
    attn_in_layers = parse_layer_set(args.attn_in_layers, n_layers)
    attn_out_layers = parse_layer_set(args.attn_out_layers, n_layers)
    max_needed = max(
        max(ffn_in_layers, default=-1), max(ffn_down_layers, default=-1),
        max(attn_in_layers, default=-1), max(attn_out_layers, default=-1),
    )

    wmap = json.load(open(os.path.join(args.model_dir, "model.safetensors.index.json")))["weight_map"]
    handles: Dict[str, object] = {}

    def get_tensor(key: str, dev=device):
        if spine_loader is not None:
            arr = spine_loader.load_hf_key_f32(key)
            if arr is not None:
                return torch.from_numpy(arr).to(device=dev, dtype=torch.bfloat16)
        fn = wmap[key]
        if fn not in handles:
            if len(handles) >= 4:
                handles.clear()
            handles[fn] = safe_open(os.path.join(args.model_dir, fn), framework="pt", device=str(dev))
        return handles[fn].get_tensor(key).to(torch.bfloat16)

    rot = Qwen3_5TextRotaryEmbedding(config=tcfg).to(device)
    emb_w = get_tensor("model.language_model.embed_tokens.weight", dev="cpu")
    hidden: Dict[Tuple[str, str], List[Tuple[torch.Tensor, np.ndarray]]] = {}
    with torch.no_grad():
        for hname in ("half_a", "half_b"):
            for dn in PILLARS_4:
                hidden[(hname, dn)] = [
                    (emb_w[torch.from_numpy(ids_1d).long()].unsqueeze(0).contiguous(), msk_1d)
                    for (ids_1d, msk_1d) in halves[hname][dn]
                ]
    del emb_w
    gc.collect()

    summary: Dict[str, dict] = {}
    pillar_diags: Dict[str, dict] = {}
    t_start = time.time()

    with torch.no_grad():
        for li in range(max_needed + 1):
            t_l0 = time.time()
            with torch.device("meta"):
                layer = Qwen3_5DecoderLayer(tcfg, li)
            pfx = f"model.language_model.layers.{li}."
            sd = {k: get_tensor(pfx + k, dev=device) for k in layer.state_dict().keys()}
            layer.load_state_dict(sd, strict=True, assign=True)
            layer.requires_grad_(False)
            layer.eval()

            is_gdn = hasattr(layer, "linear_attn")
            need_ai, need_ao, need_fi, need_fd = (
                li in attn_in_layers, li in attn_out_layers, li in ffn_in_layers, li in ffn_down_layers
            )
            acc: Dict[str, Dict[Tuple[str, str], torch.Tensor]] = {}
            cnt: Dict[str, Dict[Tuple[str, str], int]] = {}
            clip_tot: Dict[str, int] = {}
            half_acc: Dict[str, Dict[str, np.ndarray]] = {}
            half_present: Dict[str, Dict[str, int]] = {}
            pillar_diag: Dict[str, Dict[str, np.ndarray]] = {}
            pillar_cnt: Dict[str, Dict[str, int]] = {}
            for slot, flag in (("attn_in", need_ai), ("attn_out", need_ao), ("ffn_in", need_fi), ("ffn_down", need_fd)):
                if flag:
                    acc[slot], cnt[slot], clip_tot[slot] = {}, {}, 0
                    half_acc[slot], half_present[slot] = {}, {"half_a": 0, "half_b": 0}
                    pillar_diag[slot], pillar_cnt[slot] = {}, {dn: 0 for dn in PILLARS_4}

            cur_key = [("", "")]
            cur_mask: List[Optional[torch.Tensor]] = [None]

            def make_hook(slot: str, gdn_perm_ssm: bool = False):
                def _hook(_mod, inp):
                    x = inp[0].detach().reshape(-1, inp[0].shape[-1])
                    if gdn_perm_ssm:
                        x = x.view(-1, 16, 3, 128).transpose(1, 2).reshape(-1, 6144)
                    gram, n_kept, n_clip = _masked_clipped_gram_torch(x, cur_mask[0], args.norm_clip_mult)
                    clip_tot[slot] += n_clip
                    if gram is None:
                        return
                    key = cur_key[0]
                    acc[slot][key] = gram if key not in acc[slot] else acc[slot][key].add_(gram)
                    cnt[slot][key] = cnt[slot].get(key, 0) + n_kept
                return _hook

            hooks = []
            if need_ai:
                mod = layer.linear_attn.in_proj_qkv if is_gdn else layer.self_attn.q_proj
                hooks.append(mod.register_forward_pre_hook(make_hook("attn_in", False)))
            if need_ao:
                mod = layer.linear_attn.out_proj if is_gdn else layer.self_attn.o_proj
                hooks.append(mod.register_forward_pre_hook(make_hook("attn_out", is_gdn)))
            if need_fi:
                hooks.append(layer.mlp.gate_proj.register_forward_pre_hook(make_hook("ffn_in", False)))
            if need_fd:
                hooks.append(layer.mlp.down_proj.register_forward_pre_hook(make_hook("ffn_down", False)))

            for hname in ("half_a", "half_b"):
                for dn in PILLARS_4:
                    cur_key[0] = (hname, dn)
                    items_list = hidden[(hname, dn)]
                    for ci in range(len(items_list)):
                        x_cpu, m_np = items_list[ci]
                        seq_len = int(x_cpu.shape[1])
                        if seq_len <= chunk_sz:
                            x_gpu = x_cpu.to(device, non_blocking=True)
                            cur_mask[0] = torch.from_numpy(m_np).to(device, non_blocking=True)
                            pos_4 = torch.arange(seq_len, device=device).view(1, 1, -1).expand(4, 1, -1)
                            mask = (
                                create_recurrent_attention_mask(config=tcfg, inputs_embeds=x_gpu, attention_mask=None, past_key_values=None, position_ids=pos_4[0])
                                if is_gdn else
                                create_causal_mask(config=tcfg, inputs_embeds=x_gpu, attention_mask=None, past_key_values=None, position_ids=pos_4[0])
                            )
                            pos_emb = rot(x_gpu, pos_4[1:])
                            out = layer(x_gpu, attention_mask=mask, position_ids=pos_4[0], position_embeddings=pos_emb)
                            if isinstance(out, tuple):
                                out = out[0]
                            items_list[ci] = (out.detach().to("cpu"), m_np)
                            del x_gpu, out
                        else:
                            # Chunked streaming prefill carrying exact KV + GDN recurrent cache across chunks!
                            pkv = DynamicCache(config=tcfg)
                            out_chunks: List[torch.Tensor] = []
                            for c0 in range(0, seq_len, chunk_sz):
                                c1 = min(c0 + chunk_sz, seq_len)
                                xc = x_cpu[:, c0:c1, :].to(device, non_blocking=True)
                                cur_mask[0] = torch.from_numpy(m_np[c0:c1]).to(device, non_blocking=True)
                                cpos = torch.arange(c0, c1, device=device)
                                pos_4 = cpos.view(1, 1, -1).expand(4, 1, -1)
                                mask = (
                                    create_recurrent_attention_mask(config=tcfg, inputs_embeds=xc, attention_mask=None, past_key_values=pkv, position_ids=pos_4[0])
                                    if is_gdn else
                                    create_causal_mask(config=tcfg, inputs_embeds=xc, attention_mask=None, past_key_values=pkv, position_ids=pos_4[0])
                                )
                                pos_emb = rot(xc, pos_4[1:])
                                out_c = layer(
                                    xc, attention_mask=mask, position_ids=pos_4[0],
                                    past_key_values=pkv, cache_position=cpos, position_embeddings=pos_emb,
                                )
                                if isinstance(out_c, tuple):
                                    out_c = out_c[0]
                                out_chunks.append(out_c.detach().to("cpu"))
                                del xc, out_c
                            items_list[ci] = (torch.cat(out_chunks, dim=1), m_np)
                            del pkv, out_chunks
                    # Immediately fold finished (hname, dn) Gram into trace-normalized CPU half-accumulator
                    # so large ffn_down (17408x17408 FP64 = 2.42 GB) holds at most 2 matrices (4.8 GB) instead of 8 (19.4 GB).
                    done_key = (hname, dn)
                    for slot in acc:
                        if done_key in acc[slot] and cnt[slot].get(done_key, 0) > 0:
                            g_np = acc[slot].pop(done_key).cpu().numpy()
                            c_n = cnt[slot][done_key]
                            g_np /= float(c_n)
                            dvec = np.diag(g_np).copy()
                            pillar_diag[slot][dn] = dvec if dn not in pillar_diag[slot] else (pillar_diag[slot][dn] + dvec)
                            pillar_cnt[slot][dn] += c_n
                            g_np /= max(float(np.mean(dvec)), 1e-30)
                            if hname not in half_acc[slot]:
                                half_acc[slot][hname] = g_np
                            else:
                                half_acc[slot][hname] += g_np
                                del g_np
                            half_present[slot][hname] += 1
                    if need_fd:
                        torch.cuda.empty_cache()

            for h in hooks:
                h.remove()

            log_parts = []
            for slot, tag_name, flag in [
                ("attn_in",  collector_stem("qwen35", li, "attn_in"), need_ai),
                ("attn_out", collector_stem("qwen35", li, "ssm_out" if is_gdn else "attn_output"), need_ao),
                ("ffn_in",   collector_stem("qwen35", li, "ffn_in"), need_fi),
                ("ffn_down", collector_stem("qwen35", li, "ffn_down"), need_fd),
            ]:
                if not flag:
                    continue
                assert half_present[slot]["half_a"] > 0 and half_present[slot]["half_b"] > 0, f"No activations for {tag_name}"
                H_fit = half_acc[slot].pop("half_a")
                H_fit /= float(half_present[slot]["half_a"])
                H_val = half_acc[slot].pop("half_b")
                H_val /= float(half_present[slot]["half_b"])
                for dn in list(pillar_diag[slot].keys()):
                    pillar_diag[slot][dn] *= 0.5
                cv = compute_halfsplit_cv_shrinkage(H_fit, H_val)
                save_hess_triu_f32(H_val, out_dir / f"{tag_name}.val.triu.f32", None, compute_theo=False)
                # Fold H_full = 0.5*(H_fit + H_val) in-place into H_fit and free H_val immediately!
                H_fit += H_val
                H_fit *= 0.5
                del H_val
                st = save_hess_triu_f32(H_fit, out_dir / f"{tag_name}.triu.f32", out_dir / f"{tag_name}.diag.f64", compute_theo=True)
                del H_fit
                drep = compute_pillar_diagnostics(pillar_diag[slot], pillar_cnt[slot])
                st.update(cv)
                st["massive_act_tokens_clipped"] = int(clip_tot[slot])
                st["pillar_dispersion_cv"] = drep["pillar_dispersion_cv"]
                summary[tag_name] = st
                pillar_diags[tag_name] = drep
                log_parts.append(f"{tag_name.split('.')[-1]}(theo={st['theo_ldlq_gain_db_d005']:+.2f}dB,damp_cv={st['recommended_damp_cv']:.3f})")

            del acc, half_acc, pillar_diag, layer, sd
            gc.collect()
            torch.cuda.empty_cache()
            if log_parts or li % 8 == 0 or li == max_needed:
                print(f"  [L{li:02d}/{max_needed:02d}] {time.time() - t_l0:4.1f}s | {' | '.join(log_parts) if log_parts else 'stream'}", flush=True)

    (out_dir / "hess_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out_dir / "pillar_diagnostics.json").write_text(json.dumps({
        "arch": "qwen35",
        "pillars": list(PILLARS_4),
        "chunk_size": chunk_sz,
        "calib_audit_schema": calib_audit.get("schema_version", "unknown"),
        "tensors": pillar_diags,
    }, indent=2) + "\n")
    print(f"[collect_hess_v3] QWEN35 DONE in {time.time() - t_start:.1f}s -> {len(summary)} full+val Hessians in {out_dir}", flush=True)
    return 0


def collect_inkling2_hessians(args, halves: Dict[str, Dict[str, List[Tuple[np.ndarray, np.ndarray]]]], calib_audit: dict) -> int:
    """Full H = X^T X (+ held-out H_val + EB layer-pooled per-expert shrinkage) for Inkling 2 Mini MoE."""
    import torch
    import torch.nn.functional as F

    surgery_dir = Path(__file__).resolve().parent.parent / "inkling-surgery"
    sys.path.insert(0, str(surgery_dir))
    from adapt_attn_colab import (  # type: ignore
        Inkling2MiniSurgeryModel,
        MODE_GLOBAL,
        MODE_SWA,
        causal_static_sconv,
        depth_mix,
        rms_norm,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(
        f"[collect_hess_v3] arch=inkling2 Device={device}, chunk_size={args.chunk_size}, "
        f"ink_expert_shrink={args.ink_expert_shrink}, clip_mult={args.norm_clip_mult}x",
        flush=True,
    )

    model = Inkling2MiniSurgeryModel(Path(args.model_dir), device=device, chunk_experts=16)
    model.eval()
    n_phys = model.n_phys

    ffn_in_layers = parse_layer_set(args.ffn_in_layers, n_phys)
    ffn_down_layers = parse_layer_set(args.ffn_down_layers, n_phys)
    attn_in_layers = parse_layer_set(args.attn_in_layers, n_phys)
    attn_out_layers = parse_layer_set(args.attn_out_layers, n_phys)

    H_acc: Dict[str, Dict[Tuple[str, str], np.ndarray]] = {}
    cnt_acc: Dict[str, Dict[Tuple[str, str], int]] = {}
    clip_acc: Dict[str, int] = {}
    # Per-expert raw accumulators (shrunk toward layer-pooled H_layer via EB tau!)
    H_exp_acc: Dict[Tuple[int, int], np.ndarray] = {}
    cnt_exp_acc: Dict[Tuple[int, int], int] = {}
    exp_route_counts: Dict[int, Dict[str, np.ndarray]] = {
        li: {dn: np.zeros(128, dtype=np.int64) for dn in PILLARS_4}
        for li in (ffn_in_layers | ffn_down_layers)
    }

    def add_gram(tag: str, key: Tuple[str, str], x: torch.Tensor, mask_t: Optional[torch.Tensor]) -> None:
        gram, n_kept, n_clip = _masked_clipped_gram_torch(x, mask_t, args.norm_clip_mult)
        clip_acc[tag] = clip_acc.get(tag, 0) + n_clip
        if gram is None:
            return
        g_np = gram.cpu().numpy()
        slot_d = H_acc.setdefault(tag, {})
        slot_d[key] = g_np if key not in slot_d else (slot_d[key] + g_np)
        c_d = cnt_acc.setdefault(tag, {})
        c_d[key] = c_d.get(key, 0) + n_kept

    local_set = set(range(n_phys)) - {5, 11, 17, 23}
    # Distinct K/V inputs only occur on split-norm layers (5/11/17/23) and looped layers [core_start..core_end).
    # Non-looped shared-norm layers (0..4, 18..22) have x1 == x2 == x0 on every visit -> skip 20 duplicate fp64 Grams (~6.8 GB RAM)!
    distinct_kv_layers = {
        ip for ip in attn_in_layers
        if (not model.layers[ip].attn.shared_norm) or (model.core_start <= ip < model.core_end)
    }
    dup_kv_layers = sorted(attn_in_layers - distinct_kv_layers)
    d_model = int(model.layers[0].attn.d_model)
    n_attn_slots = len(attn_in_layers) + 2 * len(distinct_kv_layers)
    h_acc_gb = (
        (n_attn_slots + len(ffn_in_layers)) * (d_model * d_model * 8 * 8)
        + len(attn_out_layers) * ((model.layers[0].attn.n_head * model.layers[0].attn.head_dim) ** 2 * 8 * 8)
        + len(ffn_down_layers) * (1152 * 1152 * 8 * 8)
    ) / 1e9
    # Add full-size finalized copies retained in layer_H_pool (~1/8 of H_acc) + optional per-expert accumulators
    pool_gb = h_acc_gb / 8.0
    per_exp_gb = (len(ffn_down_layers) * 128 * 1152 * 1152 * 8) / 1e9 if args.ink_per_expert else 0.0
    est_ram_gb = h_acc_gb + pool_gb + per_exp_gb
    saved_ram_gb = (2 * len(dup_kv_layers) * d_model * d_model * 8 * 8) / 1e9
    print(
        f"[inkling2] Distinct K/V attn_in layers={len(distinct_kv_layers)}/{len(attn_in_layers)} "
        f"(skipping {len(dup_kv_layers)} non-looped shared-norm duplicate layers -> saving {saved_ram_gb:.1f} GB RAM; "
        f"estimated peak host RAM ~{est_ram_gb:.1f} GB [H_acc={h_acc_gb:.1f} + pool={pool_gb:.1f}"
        f"{f' + per_exp={per_exp_gb:.1f}' if per_exp_gb > 0 else ''} GB])",
        flush=True,
    )

    def run_layer_visit(
        ip: int,
        cur: torch.Tensor,
        blocks: List[torch.Tensor],
        msgs: Optional[torch.Tensor],
        tau_pos: torch.Tensor,
        key: Tuple[str, str],
        mask_t: torch.Tensor,
        seq_len: int,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        layer = model.layers[ip]
        mode = MODE_SWA if ip in local_set else MODE_GLOBAL
        inp_sa = cur
        if ip > 0:
            mixed = depth_mix(blocks, cur, layer.attn_res_query)
            inputs = [mixed[:, 0], mixed[:, 0], mixed[:, 0]] if layer.attn.shared_norm else [mixed[:, 0], mixed[:, 1], mixed[:, 2]]
        else:
            inputs = [cur, cur, cur]

        if msgs is not None:
            inputs = [
                layer._control(inputs[0], msgs[:, 0], layer.ctrl_q_down, layer.ctrl_q_gain, layer.ctrl_q_forget),
                layer._control(inputs[1], msgs[:, 1], layer.ctrl_k_down, layer.ctrl_k_gain, layer.ctrl_k_forget),
                layer._control(inputs[2], msgs[:, 2], layer.ctrl_v_down, layer.ctrl_v_gain, layer.ctrl_v_forget),
            ]

        if ip in attn_in_layers:
            if ip in distinct_kv_layers:
                if layer.attn.shared_norm and msgs is not None:
                    x0_in = rms_norm(inputs[0], layer.attn.attn_norm)
                    x1_in = rms_norm(inputs[1], layer.attn.attn_norm)
                    x2_in = rms_norm(inputs[2], layer.attn.attn_norm)
                elif layer.attn.shared_norm:
                    x0_in = rms_norm(inputs[0], layer.attn.attn_norm)
                    x1_in = x2_in = x0_in
                else:
                    x0_in = rms_norm(inputs[0], layer.attn.q_input_norm)
                    x1_in = rms_norm(inputs[1], layer.attn.k_input_norm)
                    x2_in = rms_norm(inputs[2], layer.attn.v_input_norm)
                add_gram(collector_stem("inkling2", ip, "attn_in"), key, x0_in, mask_t)
                add_gram(collector_stem("inkling2", ip, "attn_in_k"), key, x1_in, mask_t)
                add_gram(collector_stem("inkling2", ip, "attn_in_v"), key, x2_in, mask_t)
            else:
                # Non-looped shared-norm layer (x1 == x2 == x0 on every visit): accumulate once, copy to attn_in_k/v on save!
                x0_in = rms_norm(inputs[0], layer.attn.attn_norm)
                add_gram(collector_stem("inkling2", ip, "attn_in"), key, x0_in, mask_t)

        # Note: InklingAttentionBlock.forward_attn already tiles queries in q_blk=256 blocks
        # (O(T * q_blk) peak attention VRAM, fitting 16K-32K cleanly in <10 GB!)
        if ip in attn_out_layers:
            wo_shape = (layer.attn.d_model, layer.attn.n_head * layer.attn.head_dim)
            orig_linear = F.linear

            def _hooked_linear(inp_t, weight_t, bias_t=None):
                if tuple(weight_t.shape) == wo_shape:
                    add_gram(collector_stem("inkling2", ip, "attn_output"), key, inp_t, mask_t)
                return orig_linear(inp_t, weight_t, bias_t)

            F.linear = _hooked_linear
            try:
                attn_out = layer.attn.forward_attn(
                    inputs=inputs, mode=mode, tau=tau_pos, q_blk=256, has_messages=(msgs is not None)
                )
            finally:
                F.linear = orig_linear
        else:
            attn_out = layer.attn.forward_attn(
                inputs=inputs, mode=mode, tau=tau_pos, q_blk=256, has_messages=(msgs is not None)
            )

        if ip % 6 == 0:
            cur = attn_out
            new_blocks = blocks + [inp_sa]
        else:
            cur = inp_sa + attn_out
            new_blocks = blocks

        ffn_inp = cur
        h = depth_mix(new_blocks, cur, layer.ffn_res_query)[:, 0]
        if msgs is not None:
            h = layer._control(h, msgs[:, 3], layer.ctrl_m_down, layer.ctrl_m_gain, layer.ctrl_m_forget)
        h = rms_norm(h, layer.mlp_norm)

        probs = torch.sigmoid(F.linear(h.float(), layer.gate_weight.float()))
        sel_scores = probs + layer.gate_bias.float()
        top_idx = torch.topk(sel_scores, k=8, dim=-1).indices
        top_w = probs.gather(-1, top_idx)
        top_w = (top_w / (top_w.sum(dim=-1, keepdim=True) + 1e-20)) * 8.0

        if ip in exp_route_counts:
            exp_route_counts[ip][key[1]] += torch.bincount(top_idx.reshape(-1), minlength=128).cpu().numpy()

        if ip in ffn_in_layers:
            add_gram(collector_stem("inkling2", ip, "ffn_in"), key, h, mask_t)

        if ip in ffn_down_layers:
            exps = layer.experts
            assert exps is not None
            flat_exp = top_idx.reshape(-1)
            flat_tok = torch.arange(seq_len, device=device).unsqueeze(1).expand(seq_len, 8).reshape(-1)
            flat_w = top_w.reshape(-1).to(h.dtype)
            order = torch.argsort(flat_exp)
            sorted_exp, sorted_tok, sorted_w = flat_exp[order], flat_tok[order], flat_w[order]
            counts = torch.bincount(sorted_exp, minlength=128).tolist()
            offsets = [0] * 129
            acc_o = 0
            for ei, c_e in enumerate(counts):
                acc_o += c_e
                offsets[ei + 1] = acc_o
            out_e = torch.zeros_like(h)
            for e0 in range(0, 128, exps.chunk_experts):
                e1 = min(e0 + exps.chunk_experts, 128)
                active = [e for e in range(e0, e1) if counts[e] > 0]
                if not active:
                    continue
                s0, s1 = offsets[active[0]], offsets[active[-1] + 1]
                ctoks = sorted_tok[s0:s1]
                cmask = mask_t.index_select(0, ctoks)
                cw = sorted_w[s0:s1]
                cx = h.index_select(0, ctoks)
                lens = [offsets[e + 1] - offsets[e] for e in active]
                idx_t = torch.tensor(active, device=device, dtype=torch.long)
                w13_c = exps._dequant_chunk(exps.w13_w[idx_t], exps.w13_scale[idx_t], exps.w13_outer[idx_t] if exps.w13_outer is not None else None, model.e2m1_lut, cx.dtype)
                w2_c = exps._dequant_chunk(exps.w2_w[idx_t], exps.w2_scale[idx_t], exps.w2_outer[idx_t] if exps.w2_outer is not None else None, model.e2m1_lut, cx.dtype)
                gu_parts, p0 = [], 0
                for li_e, n_e in enumerate(lens):
                    gu_parts.append(F.linear(cx[p0 : p0 + n_e], w13_c[li_e]))
                    p0 += n_e
                gu_all = torch.cat(gu_parts, dim=0)
                g, u = gu_all[:, 0::2], gu_all[:, 1::2]
                act_all = (exps.situ_beta * torch.tanh(g / exps.situ_beta) * torch.sigmoid(g)) * (exps.situ_linear_beta * torch.tanh(u / exps.situ_linear_beta))
                add_gram(collector_stem("inkling2", ip, "ffn_down"), key, act_all, cmask)
                y_parts, p0 = [], 0
                for li_e, n_e in enumerate(lens):
                    if args.ink_per_expert:
                        eg, ek, _ = _masked_clipped_gram_torch(act_all[p0 : p0 + n_e], cmask[p0 : p0 + n_e], args.norm_clip_mult)
                        if eg is not None:
                            ekey = (ip, active[li_e])
                            g_np = eg.cpu().numpy()
                            H_exp_acc[ekey] = g_np if ekey not in H_exp_acc else (H_exp_acc[ekey] + g_np)
                            cnt_exp_acc[ekey] = cnt_exp_acc.get(ekey, 0) + ek
                    y_parts.append(F.linear(act_all[p0 : p0 + n_e], w2_c[li_e]))
                    p0 += n_e
                out_e.index_add_(0, ctoks, torch.cat(y_parts, dim=0) * cw.unsqueeze(-1))
            ffn_out = out_e
        else:
            ffn_out = layer.experts(h, top_idx, top_w, model.e2m1_lut)

        cur = ffn_inp + causal_static_sconv(ffn_out, layer.mlp_sconv)
        return cur, new_blocks

    t_start = time.time()
    with torch.no_grad():
        for hname in ("half_a", "half_b"):
            for dn in PILLARS_4:
                seq_list = halves[hname][dn]
                key = (hname, dn)
                t_p0 = time.time()
                print(f"  [inkling2] Running {hname}/{dn}: {len(seq_list)} seqs (lengths={sorted({int(x[0].size) for x in seq_list})})...", flush=True)
                for si, (ids_1d, msk_1d) in enumerate(seq_list):
                    seq_len = int(ids_1d.size)
                    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
                    tau_pos = (1.0 + 0.1 * torch.log(torch.clamp((pos + 1.0) / 8192.0, min=1.0))).view(seq_len, 1, 1)
                    toks_t = torch.from_numpy(ids_1d).long().to(device)
                    mask_t = torch.from_numpy(msk_1d).to(device)
                    cur = rms_norm(model.embed_w[toks_t], model.embed_norm_w)
                    blocks: List[torch.Tensor] = []

                    # Exact 3-pass looped forward matching Inkling2MiniSurgeryModel.forward_sequence
                    for ip in range(0, model.core_start):
                        cur, blocks = run_layer_visit(ip, cur, blocks, None, tau_pos, key, mask_t, seq_len)

                    prelude = cur
                    prelude_blocks = list(blocks)

                    for pass_idx in range(model.n_passes):
                        bank: List[torch.Tensor] = []
                        bank_out: Optional[torch.Tensor] = None
                        if pass_idx > 0:
                            bank = blocks[len(prelude_blocks) + 1 :]
                            bank_out = cur
                            cur = prelude
                            blocks = list(prelude_blocks)
                        for ip in range(model.core_start, model.core_end):
                            msgs = None
                            if pass_idx > 0:
                                assert bank_out is not None
                                msgs = depth_mix(bank, bank_out, model.msg_queries[ip - model.core_start])
                            cur, blocks = run_layer_visit(ip, cur, blocks, msgs, tau_pos, key, mask_t, seq_len)

                    for ip in range(model.core_end, n_phys):
                        cur, blocks = run_layer_visit(ip, cur, blocks, None, tau_pos, key, mask_t, seq_len)

                    if si == 0 or (si + 1) % 12 == 0 or si == len(seq_list) - 1:
                        print(f"    [{hname}/{dn}] seq {si+1}/{len(seq_list)} (len={seq_len}) elapsed={time.time()-t_p0:.1f}s", flush=True)
                    torch.cuda.empty_cache()

    summary: Dict[str, dict] = {}
    pillar_diags: Dict[str, dict] = {}
    layer_H_pool: Dict[str, np.ndarray] = {}
    for tag in sorted(H_acc.keys()):
        st, drep, H_full = _finalize_halfsplit_slot(H_acc[tag], cnt_acc[tag], clip_acc.get(tag, 0), PILLARS_4, out_dir, tag)
        summary[tag] = st
        pillar_diags[tag] = drep
        layer_H_pool[tag] = H_full

    # Materialize attn_in_k and attn_in_v files for non-looped shared-norm layers by copying identical attn_in files
    for ip in dup_kv_layers:
        src_tag = collector_stem("inkling2", ip, "attn_in")
        if src_tag not in summary:
            continue
        for dst_slot in ("attn_in_k", "attn_in_v"):
            dst_tag = collector_stem("inkling2", ip, dst_slot)
            for ext in (".triu.f32", ".val.triu.f32", ".diag.f64"):
                sp = out_dir / f"{src_tag}{ext}"
                if sp.exists():
                    dp = out_dir / f"{dst_tag}{ext}"
                    dp_tmp = out_dir / f"{dst_tag}{ext}.tmp"
                    shutil.copy2(sp, dp_tmp)
                    os.replace(dp_tmp, dp)
            summary[dst_tag] = dict(summary[src_tag], copied_from=src_tag)
            pillar_diags[dst_tag] = pillar_diags[src_tag]

    # Empirical-Bayes layer-pooled shrinkage for per-expert Inkling Hessians (--ink-per-expert)
    if args.ink_per_expert:
        tau = float(args.ink_expert_shrink)
        for li in sorted(ffn_down_layers):
            H_layer = layer_H_pool.get(collector_stem("inkling2", li, "ffn_down"))
            if H_layer is None:
                continue
            for ei in range(128):
                n_e = cnt_exp_acc.get((li, ei), 0)
                if n_e > 0:
                    He = H_exp_acc[(li, ei)] / float(n_e)
                    He = He / max(float(np.mean(np.diag(He))), 1e-30)
                else:
                    He = H_layer
                H_shrunk = shrink_expert_hessian_eb(He, n_e, H_layer, tau=tau)
                tag_e = collector_stem("inkling2", li, "ffn_down", expert_idx=ei)
                st_e = save_hess_triu_f32(H_shrunk, out_dir / f"{tag_e}.triu.f32", out_dir / f"{tag_e}.diag.f64")
                st_e["n_routed_tokens"] = n_e
                st_e["eb_shrink_weight_self"] = round(n_e / (n_e + tau), 4)
                summary[tag_e] = st_e

    route_summary = {
        f"blk.{li}": {
            dn: {
                "total_routes": int(exp_route_counts[li][dn].sum()),
                "min_expert": int(exp_route_counts[li][dn].min()),
                "max_expert": int(exp_route_counts[li][dn].max()),
                "cv": round(float(exp_route_counts[li][dn].std() / max(1e-9, exp_route_counts[li][dn].mean())), 4),
            }
            for dn in PILLARS_4
        }
        for li in sorted(exp_route_counts.keys())
    }

    (out_dir / "hess_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out_dir / "pillar_diagnostics.json").write_text(json.dumps({
        "arch": "inkling2",
        "pillars": list(PILLARS_4),
        "ink_expert_shrink_tau": float(args.ink_expert_shrink),
        "calib_audit_schema": calib_audit.get("schema_version", "unknown"),
        "tensors": pillar_diags,
        "moe_routing_by_pillar": route_summary,
    }, indent=2) + "\n")
    print(f"[collect_hess_v3] INKLING2 DONE in {time.time() - t_start:.1f}s -> {len(summary)} full+val Hessians in {out_dir}", flush=True)
    return 0


def test_chunked_streaming_equiv_cpu() -> dict:
    """Pure-CPU mathematical equivalence test: full-sequence vs chunked streaming prefill.

    Tests BOTH:
      1. Causal multi-head attention with KV cache carryover (full T=128 vs 4x32 chunks)
      2. Causal depthwise conv (k=4) + GDN-style gated linear recurrent state carryover (full T=128 vs 4x32 chunks)
    Asserts max_abs_diff < 1e-5 in FP32 and identical X^T X Gram matrix!
    """
    rng = np.random.default_rng(20261126)
    T, D, chunk = 128, 32, 32
    Q = rng.standard_normal((T, D)).astype(np.float64)
    K = rng.standard_normal((T, D)).astype(np.float64)
    V = rng.standard_normal((T, D)).astype(np.float64)

    # 1. Full causal attention
    scores = (Q @ K.T) / math.sqrt(D)
    tril = np.tril(np.ones((T, T), dtype=bool))
    scores = np.where(tril, scores, -1e9)
    scores -= scores.max(axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs /= probs.sum(axis=-1, keepdims=True)
    attn_full = probs @ V

    # Chunked streaming causal attention with KV cache carryover
    k_cache = np.empty((0, D), dtype=np.float64)
    v_cache = np.empty((0, D), dtype=np.float64)
    attn_chunks = []
    for c0 in range(0, T, chunk):
        c1 = c0 + chunk
        qc, kc, vc = Q[c0:c1], K[c0:c1], V[c0:c1]
        k_cache = np.vstack([k_cache, kc])
        v_cache = np.vstack([v_cache, vc])
        sc = (qc @ k_cache.T) / math.sqrt(D)
        # Causal mask for query pos c0+i attending to key pos j <= c0+i
        q_idx = np.arange(c0, c1)[:, None]
        k_idx = np.arange(0, c1)[None, :]
        sc = np.where(k_idx <= q_idx, sc, -1e9)
        sc -= sc.max(axis=-1, keepdims=True)
        pr = np.exp(sc)
        pr /= pr.sum(axis=-1, keepdims=True)
        attn_chunks.append(pr @ v_cache)
    attn_stream = np.vstack(attn_chunks)
    max_attn_diff = float(np.max(np.abs(attn_full - attn_stream)))
    assert max_attn_diff < 1e-12, f"Chunked attention mismatch: {max_attn_diff}"

    # 2. Full causal conv (k=4) + GDN-style gated linear recurrent state S_t = decay_t * S_{t-1} + k_t v_t^T
    w_conv = rng.standard_normal((4, D)) * 0.25
    decay = 0.8 + 0.15 * (1.0 / (1.0 + np.exp(-rng.standard_normal(T))))
    X = rng.standard_normal((T, D))
    # Full conv
    X_pad = np.vstack([np.zeros((3, D)), X])
    conv_full = sum(X_pad[3 - lag : 3 - lag + T] * w_conv[lag] for lag in range(4))
    # Full recurrent linear attention
    S = np.zeros((D, D))
    rec_full = np.zeros((T, D))
    for t in range(T):
        S = decay[t] * S + np.outer(conv_full[t], V[t])
        rec_full[t] = Q[t] @ S

    # Chunked streaming conv + recurrent state carryover
    conv_state = np.zeros((3, D))
    S_c = np.zeros((D, D))
    rec_chunks = []
    for c0 in range(0, T, chunk):
        c1 = c0 + chunk
        xc = X[c0:c1]
        xc_pad = np.vstack([conv_state, xc])
        conv_c = sum(xc_pad[3 - lag : 3 - lag + (c1 - c0)] * w_conv[lag] for lag in range(4))
        conv_state = xc_pad[-3:].copy()
        rc = np.zeros((c1 - c0, D))
        for i in range(c1 - c0):
            S_c = decay[c0 + i] * S_c + np.outer(conv_c[i], V[c0 + i])
            rc[i] = Q[c0 + i] @ S_c
        rec_chunks.append(rc)
    rec_stream = np.vstack(rec_chunks)
    max_rec_diff = float(np.max(np.abs(rec_full - rec_stream)))
    assert max_rec_diff < 1e-12, f"Chunked recurrent mismatch: {max_rec_diff}"

    # Check exact Gram matrix equivalence
    gram_diff = float(np.max(np.abs((attn_full.T @ attn_full) - (attn_stream.T @ attn_stream))))
    assert gram_diff < 1e-10
    return {
        "chunked_causal_attn_max_abs_diff": max_attn_diff,
        "chunked_conv_plus_recurrent_max_abs_diff": max_rec_diff,
        "chunked_gram_max_abs_diff": gram_diff,
        "pass": True,
    }


def run_dry_run_cpu_selftest(args, halves: Dict[str, Dict[str, List[Tuple[np.ndarray, np.ndarray]]]], calib_audit: dict) -> int:
    rng = np.random.default_rng(20261126)
    K, M = 64, 32
    A = rng.standard_normal((K, 16))
    Sigma = (A @ A.T) / 16.0 + 0.05 * np.eye(K)
    L_true = np.linalg.cholesky(Sigma)
    X_a = rng.standard_normal((96, K)) @ L_true.T
    X_b = rng.standard_normal((96, K)) @ L_true.T
    H_fit = (X_a.T @ X_a) / 96.0
    H_val = (X_b.T @ X_b) / 96.0
    H_fit /= np.mean(np.diag(H_fit))
    H_val /= np.mean(np.diag(H_val))
    cv = compute_halfsplit_cv_shrinkage(H_fit, H_val)
    assert 0.01 <= cv["alpha_lw_cv"] <= 0.85 and cv["recommended_damp_cv"] > 0.0

    # Test EB per-expert shrinkage (cold expert shrinks ~99% toward H_layer; hot expert keeps ~92% self)
    H_cold = shrink_expert_hessian_eb(np.eye(K), 50, H_fit, tau=args.ink_expert_shrink)
    H_hot = shrink_expert_hessian_eb(np.eye(K), 50000, H_fit, tau=args.ink_expert_shrink)
    assert float(np.linalg.norm(H_cold - H_fit)) < 0.05 * float(np.linalg.norm(np.eye(K) - H_fit))
    assert float(np.linalg.norm(H_hot - np.eye(K))) < 0.10 * float(np.linalg.norm(np.eye(K) - H_fit))

    W = rng.standard_normal((M, K))
    Wq = W + 0.1 * rng.standard_normal((M, K))
    sc = score_layer_in_vs_heldout_sqnr(W, Wq, H_fit, H_val)
    chk = test_chunked_streaming_equiv_cpu()

    seq_lens = sorted({int(ids.size) for h in ("half_a", "half_b") for p in PILLARS_4 for ids, _ in halves[h][p]})
    n_tok = sum(int(ids.size) for h in ("half_a", "half_b") for p in PILLARS_4 for ids, _ in halves[h][p])
    n_act = sum(int(msk.sum()) for h in ("half_a", "half_b") for p in PILLARS_4 for _, msk in halves[h][p])

    plan = {
        "dry_run_audit": "PASS",
        "arch": args.arch,
        "pillars": list(PILLARS_4),
        "total_tokens": n_tok,
        "active_unmasked_tokens": n_act,
        "seq_lengths_present": seq_lens,
        "chunk_size": args.chunk_size,
        "ink_expert_shrink_tau": args.ink_expert_shrink,
        "eb_expert_shrink_selftest": "PASS",
        "chunked_streaming_equiv_selftest": chk,
        "half_split_cv_selftest": cv,
        "heldout_hval_sqnr_selftest": sc,
    }
    print(json.dumps(plan, indent=2), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Mixed-length multi-domain full-Hessian collector for ai4-v3-encode")
    ap.add_argument("--arch", choices=("qwen35", "inkling2"), default="qwen35")
    ap.add_argument("--model-dir", default="", help="Path to source BF16 model directory (required)")
    ap.add_argument("--spine-gguf", default=None, help="Optional shipped/rehealed GGUF spine (e.g. L0.gguf) decoded via libggml-base.so")
    ap.add_argument("--lib-ggml", default=DEFAULT_LIB_GGML, help="Path to libggml-base.so for --spine-gguf dequantization")
    ap.add_argument("--out-dir", default=None, help="Output directory for full+val Hessians (required for collection; keep off /tmp)")
    ap.add_argument("--allow-tmp-out", action="store_true", help="Allow /tmp or /dev/shm --out-dir (tiny tests only)")
    ap.add_argument("--calib-4pillar", type=Path, help="Certified CALIB-H directory from build_calib_4pillar.py")
    ap.add_argument("--chunk-size", type=int, default=2048, help="Streaming chunk size for 16K-32K long sequences")
    ap.add_argument("--ink-expert-shrink", type=float, default=4096.0, help="EB layer-pooled shrinkage tau (tokens) for --ink-per-expert")
    ap.add_argument("--max-short-per-half", type=int, default=0)
    ap.add_argument("--max-long-per-half", type=int, default=0)
    ap.add_argument("--norm-clip-mult", type=float, default=10.0)
    ap.add_argument("--ffn-in-layers", default="all")
    ap.add_argument("--ffn-down-layers", default="all")
    ap.add_argument("--attn-in-layers", default="all")
    ap.add_argument("--attn-out-layers", default="all")
    ap.add_argument("--ink-per-expert", action="store_true")
    ap.add_argument("--dry-run-audit", action="store_true", help="CPU-only: verify CALIB-H firewall, chunked equiv, EB shrink & H_val math")
    ap.add_argument("--test-chunked-equiv", action="store_true", help="CPU-only standalone chunked streaming equivalence unit test")
    ap.add_argument("--test-spine-gguf", action="store_true", help="CPU-only: verify 1 real layer decode of --spine-gguf vs BF16 safetensors")
    ap.add_argument("--test-spine-layer", type=int, default=0, help="Layer index for --test-spine-gguf")
    args = ap.parse_args()

    if args.test_spine_gguf:
        if not args.spine_gguf:
            ap.error("--spine-gguf is required with --test-spine-gguf")
        res = test_spine_gguf_layer_cpu(args.spine_gguf, args.model_dir, args.lib_ggml, args.test_spine_layer)
        print(json.dumps(res, indent=2))
        return 0

    if args.test_chunked_equiv:
        res = test_chunked_streaming_equiv_cpu()
        print(json.dumps(res, indent=2))
        return 0

    if not args.calib_4pillar:
        ap.error("--calib-4pillar is required (or pass --test-chunked-equiv)")
    halves, calib_audit = load_4pillar_corpus(args.calib_4pillar, args.arch, args.max_short_per_half, args.max_long_per_half)
    if args.dry_run_audit:
        return run_dry_run_cpu_selftest(args, halves, calib_audit)
    if not args.out_dir:
        ap.error("--out-dir is required for Hessian collection")
    out_real = os.path.realpath(args.out_dir)
    if not args.allow_tmp_out and (out_real == "/tmp" or out_real.startswith("/tmp/") or out_real == "/dev/shm" or out_real.startswith("/dev/shm/")):
        ap.error(f"Refusing to write multi-GB Hessians into {out_real} (pass a persistent disk path or --allow-tmp-out for tiny tests)")
    if args.arch == "qwen35":
        return collect_qwen27b_hessians(args, halves, calib_audit)
    return collect_inkling2_hessians(args, halves, calib_audit)


if __name__ == "__main__":
    raise SystemExit(main())
