"""Paired document-clustered bootstrap statistics and anti-overfitting diagnostics."""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np


def paired_cluster_bootstrap(
    arm_kld: Sequence[float],
    ref_kld: Sequence[float],
    cluster_ids: Sequence[str],
    n_boot: int = 4000,
    seed: int = 20261125,
) -> Dict[str, float]:
    """Paired document/block-clustered bootstrap of ratio = mean(arm) / mean(ref) and delta.

    Resamples whole clusters (documents or contiguous blocks) with replacement so
    within-document token correlations are preserved.
    """
    a = np.asarray(arm_kld, dtype=np.float64)
    r = np.asarray(ref_kld, dtype=np.float64)
    if a.size != r.size or a.size != len(cluster_ids):
        raise ValueError("arm_kld, ref_kld, and cluster_ids must have equal length")

    # Aggregate sum and count per cluster
    cmap: Dict[str, List[int]] = {}
    for i, cid in enumerate(cluster_ids):
        cmap.setdefault(str(cid), []).append(i)
    c_keys = sorted(cmap.keys())
    n_c = len(c_keys)
    c_a = np.array([a[cmap[k]].sum() for k in c_keys], dtype=np.float64)
    c_r = np.array([r[cmap[k]].sum() for k in c_keys], dtype=np.float64)
    c_n = np.array([len(cmap[k]) for k in c_keys], dtype=np.float64)

    mean_a = float(c_a.sum() / c_n.sum())
    mean_r = float(c_r.sum() / c_n.sum())
    ratio = mean_a / max(mean_r, 1e-12)
    delta = mean_a - mean_r

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_c, size=(n_boot, n_c))
    ba = c_a[idx].sum(axis=1)
    br = c_r[idx].sum(axis=1)
    bn = c_n[idx].sum(axis=1)
    b_ratios = ba / np.maximum(br, 1e-12)
    b_deltas = (ba - br) / np.maximum(bn, 1.0)

    ci_lo, ci_hi = np.percentile(b_ratios, [2.5, 97.5])
    d_lo, d_hi = np.percentile(b_deltas, [2.5, 97.5])
    # Two-sided paired bootstrap p-value against H0: delta == 0
    p_ge = float((np.sum(b_deltas >= 0.0) + 1.0) / (n_boot + 1.0))
    p_le = float((np.sum(b_deltas <= 0.0) + 1.0) / (n_boot + 1.0))
    p_two = min(1.0, 2.0 * min(p_ge, p_le))

    return {
        "arm_mean": mean_a,
        "ref_mean": mean_r,
        "delta": delta,
        "delta_ci_lo": float(d_lo),
        "delta_ci_hi": float(d_hi),
        "ratio": ratio,
        "ratio_ci_lo": float(ci_lo),
        "ratio_ci_hi": float(ci_hi),
        "p_value": p_two,
        "n_clusters": n_c,
        "n_chunks": int(a.size),
    }


def transfer_ratio(
    cal_arm: float,
    cal_base: float,
    test_arm: float,
    test_base: float,
) -> float:
    """Anti-overfitting metric: (held-out relative KLD reduction) / (cal relative KLD reduction).

    Values near 1.0 (e.g. 0.85..1.15) indicate genuine generalization with zero overfitting.
    Values << 0.6 (like naive single-domain RCO) or < 0 indicate overfitting / Winner's Curse.
    """
    cal_rel = (cal_base - cal_arm) / max(cal_base, 1e-12)
    test_rel = (test_base - test_arm) / max(test_base, 1e-12)
    if abs(cal_rel) < 1e-9:
        return 1.0 if abs(test_rel) < 1e-9 else 0.0
    return float(test_rel / cal_rel)
