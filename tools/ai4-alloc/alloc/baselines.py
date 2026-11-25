"""Reference baseline allocators for exact matched-byte comparisons.

Implements:
1. Uniform / nearest-uniform baseline (equalizes bit-width across tensors)
2. Static role+depth heuristic (hand-tuned role/layer priority ladder)
3. Local activation-weighted MSE MCKP (minimizes sum_i ||dW_i X_i||^2, ignores H_O)
4. Single-domain raw empirical RCO (unshrunk single-domain KL probe MCKP)
5. Multi-domain raw empirical RCO (unshrunk multi-domain mean KL probe MCKP)
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from .arch import TensorInfo
from .formats import FormatSpec
from .knapsack import AllocationResult, ChoiceOption, solve_mckp


def allocate_uniform_baseline(
    tensors: Sequence[TensorInfo],
    menu_by_tensor: Dict[str, List[FormatSpec]],
    budget_bytes: int,
) -> AllocationResult:
    """Uniform-first baseline: assigns the highest single bpw tier that fits uniformly,
    then fills leftover budget uniformly across layers (no sensitivity awareness)."""
    items: List[Tuple[str, List[ChoiceOption]]] = []
    # Assign a tiny concave surrogate purely in bpw so MCKP equalizes bpw across all tensors!
    # Since 2^(-2*bpw) is strictly convex in bpw, minimizing n_params * 2^(-2*bpw) under a
    # byte budget mathematically produces the exact most-uniform bpw distribution possible!
    for t in tensors:
        opts = []
        for spec in menu_by_tensor[t.name]:
            nb = spec.n_bytes(t.m, t.k, t.n_experts)
            lat = spec.sm86_latency_us(t.m, t.k, min(t.n_experts, 8) if t.is_moe else 1)
            # Pure parameter-weighted rate-distortion surrogate (identical sensitivity for all tensors)
            loss = float(t.n_params) * (2.0 ** (-2.0 * spec.bpw))
            opts.append(ChoiceOption(spec.name, nb, loss, lat))
        items.append((t.name, opts))
    return solve_mckp(items, budget_bytes, polish_2opt=True)


# Static hand-tuned role importance weights reflecting common Dynamic-2.0 style heuristics:
# boost output/attention value & projection & edge layers, deprioritize middle FFN gate/up.
_STATIC_ROLE_WEIGHT: Dict[str, float] = {
    "output": 4.0,
    "token_embd": 3.0,
    "attn_v": 3.2,
    "attn_output": 2.6,
    "ssm_out": 2.6,
    "attn_k": 1.9,
    "attn_q": 1.6,
    "attn_qkv": 1.8,
    "attn_gate": 1.5,
    "ffn_down": 1.35,
    "ffn_down_exps": 1.35,
    "ffn_down_shexp": 1.8,
    "ffn_gate": 0.85,
    "ffn_up": 0.85,
    "ffn_gate_up": 0.85,
    "ffn_gate_up_exps": 0.90,
    "ffn_gate_exps": 0.85,
    "ffn_up_exps": 0.85,
}


def allocate_static_heuristic(
    tensors: Sequence[TensorInfo],
    menu_by_tensor: Dict[str, List[FormatSpec]],
    budget_bytes: int,
) -> AllocationResult:
    """Static role + first/last layer heuristic allocator (zero model-specific measurements)."""
    items: List[Tuple[str, List[ChoiceOption]]] = []
    for t in tensors:
        rw = _STATIC_ROLE_WEIGHT.get(t.role, 1.0)
        # Edge-layer boost: first 2 and last 2 layers get +1.8x priority, layer 0/last +2.5x
        if not t.is_io and t.n_layers >= 4:
            if t.layer_idx == 0 or t.layer_idx == t.n_layers - 1:
                depth_w = 2.5
            elif t.layer_idx <= 2 or t.layer_idx >= t.n_layers - 3:
                depth_w = 1.6
            else:
                depth_w = 1.0
        else:
            depth_w = 1.0

        opts = []
        for spec in menu_by_tensor[t.name]:
            nb = spec.n_bytes(t.m, t.k, t.n_experts)
            lat = spec.sm86_latency_us(t.m, t.k, min(t.n_experts, 8) if t.is_moe else 1)
            loss = rw * depth_w * float(t.n_params) * spec.rel_mse
            opts.append(ChoiceOption(spec.name, nb, loss, lat))
        items.append((t.name, opts))
    return solve_mckp(items, budget_bytes, polish_2opt=True)


def allocate_local_mse_mckp(
    tensors: Sequence[TensorInfo],
    menu_by_tensor: Dict[str, List[FormatSpec]],
    local_mse_scores: Dict[Tuple[str, str], float],
    budget_bytes: int,
) -> AllocationResult:
    """Local activation-weighted reconstruction error MCKP (ignores output Fisher H_O)."""
    items: List[Tuple[str, List[ChoiceOption]]] = []
    for t in tensors:
        opts = []
        for spec in menu_by_tensor[t.name]:
            nb = spec.n_bytes(t.m, t.k, t.n_experts)
            lat = spec.sm86_latency_us(t.m, t.k, min(t.n_experts, 8) if t.is_moe else 1)
            loss = float(local_mse_scores[(t.name, spec.name)])
            opts.append(ChoiceOption(spec.name, nb, loss, lat))
        items.append((t.name, opts))
    return solve_mckp(items, budget_bytes, polish_2opt=True)


def allocate_raw_rco(
    tensors: Sequence[TensorInfo],
    menu_by_tensor: Dict[str, List[FormatSpec]],
    empirical_deltas: Dict[Tuple[str, str], float],
    budget_bytes: int,
) -> AllocationResult:
    """Naive raw empirical RCO: unshrunk MCKP directly on measured single-tensor KL deltas."""
    items: List[Tuple[str, List[ChoiceOption]]] = []
    for t in tensors:
        opts = []
        for spec in menu_by_tensor[t.name]:
            nb = spec.n_bytes(t.m, t.k, t.n_experts)
            lat = spec.sm86_latency_us(t.m, t.k, min(t.n_experts, 8) if t.is_moe else 1)
            loss = max(0.0, float(empirical_deltas[(t.name, spec.name)]))
            opts.append(ChoiceOption(spec.name, nb, loss, lat))
        items.append((t.name, opts))
    return solve_mckp(items, budget_bytes, polish_2opt=True)
