#!/usr/bin/env python3
"""Shared canonical Hessian stem naming for collect_hess_v3.py and encode_v3_driver.py.

Single source of truth so collector outputs and driver lookups can never drift out of sync
across Qwen 3.5 (dense + GDN) and Inkling 2 Mini (looped MoE + 3D expert tensors).
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

# Roles reading Q / shared attention input activations (blk.<L>.attn_in)
ATTN_IN_Q_AND_SHARED_ROLES = frozenset({
    "attn_qkv",
    "attn_qkv_gate",
    "attn_gate",
    "ssm_alpha",
    "ssm_beta",
    "ssm_beta_alpha",
    "ssm_ba",
    "attn_q",
    "attn_rel",
    "attn_sink_proj",
})

# Roles reading K attention input activations:
#   - On Inkling 2 Mini: inputs[1] (separate k_input_norm on split-norm layers 5/11/17/23 + LOOP_CTRL_K on loops 1-2) -> blk.<L>.attn_in_k ONLY.
#   - On Qwen/Llama/etc.: shared attn_norm output -> blk.<L>.attn_in.
ATTN_IN_K_ROLES = frozenset({
    "attn_k",
    "attn_k_conv_proj",
})

# Roles reading V attention input activations:
#   - On Inkling 2 Mini: inputs[2] (separate v_input_norm on split-norm layers 5/11/17/23 + LOOP_CTRL_V on loops 1-2) -> blk.<L>.attn_in_v ONLY.
#   - On Qwen/Llama/etc.: shared attn_norm output -> blk.<L>.attn_in.
ATTN_IN_V_ROLES = frozenset({
    "attn_v",
    "attn_v_conv_proj",
})

# Union of all attention-input roles (kept for callers inspecting attention-input projections)
ATTN_IN_ROLES = ATTN_IN_Q_AND_SHARED_ROLES | ATTN_IN_K_ROLES | ATTN_IN_V_ROLES

# Dense FFN input roles (blk.<L>.ffn_in)
FFN_IN_DENSE_ROLES = frozenset({
    "ffn_gate",
    "ffn_up",
    "ffn_gate_up",
})

# MoE / shared-expert FFN input roles (Inkling writes blk.<L>.ffn_gate_up_exps; fallback blk.<L>.ffn_in)
FFN_IN_MOE_ROLES = frozenset({
    "ffn_gate_up_exps",
    "ffn_gate_exps",
    "ffn_up_exps",
    "ffn_gate_inp",
    "ffn_gate_shexp",
    "ffn_up_shexp",
    "ffn_gate_inp_shexp",
})

# MoE down-projection roles (Inkling writes blk.<L>.ffn_down_exps [+ .e###]; fallback blk.<L>.ffn_down)
FFN_DOWN_MOE_ROLES = frozenset({
    "ffn_down_exps",
})

# Dense / shared-expert down-projection roles
FFN_DOWN_DENSE_ROLES = frozenset({
    "ffn_down",
    "ffn_down_shexp",
})


# Canonical Inkling architecture names (real Inkling-2-Mini GGUF uses general.architecture = "inkling2_loop")
INKLING_ARCHS = frozenset({"inkling2", "inkling2_loop"})


def is_inkling_arch(arch: Optional[str]) -> bool:
    return (arch or "").strip().lower() in INKLING_ARCHS


def collector_stem(arch: str, layer_idx: int, slot: str, expert_idx: Optional[int] = None) -> str:
    """Canonical filename stem (without .triu.f32 / .diag.f64) written by collect_hess_v3.py."""
    is_ink = is_inkling_arch(arch)
    if slot == "attn_in":
        return f"blk.{layer_idx}.attn_in"
    if slot == "attn_in_k":
        return f"blk.{layer_idx}.attn_in_k"
    if slot == "attn_in_v":
        return f"blk.{layer_idx}.attn_in_v"
    if slot == "attn_output":
        return f"blk.{layer_idx}.attn_output"
    if slot == "ssm_out":
        return f"blk.{layer_idx}.ssm_out"
    if slot == "ffn_in":
        if is_ink:
            return f"blk.{layer_idx}.ffn_gate_up_exps"
        return f"blk.{layer_idx}.ffn_in"
    if slot == "ffn_down":
        if is_ink:
            base = f"blk.{layer_idx}.ffn_down_exps"
            if expert_idx is not None:
                return f"{base}.e{int(expert_idx):03d}"
            return base
        return f"blk.{layer_idx}.ffn_down"
    raise ValueError(f"Unknown collector Hessian slot '{slot}' for arch='{arch}'")


def candidate_hess_stems(
    tensor_name: str,
    expert_idx: Optional[int] = None,
    arch: Optional[str] = None,
) -> List[str]:
    """Ordered list of candidate Hessian stems for a GGUF tensor name (most specific first).

    When arch is Inkling ('inkling2' or 'inkling2_loop'), K projections (attn_k, attn_k_conv_proj)
    resolve strictly to blk.<L>.attn_in_k and V projections (attn_v, attn_v_conv_proj) resolve
    strictly to blk.<L>.attn_in_v (NO silent fallback to Q's blk.<L>.attn_in!).
    """
    is_ink = is_inkling_arch(arch)
    stems: List[str] = []

    def add(s: str) -> None:
        if s and s not in stems:
            stems.append(s)

    san = tensor_name.replace("/", "_")
    if expert_idx is not None and tensor_name.startswith("blk."):
        parts = tensor_name.split(".")
        pfx_l = f"blk.{parts[1]}."
        role = ".".join(parts[2:]).replace(".weight", "")
        add(f"{pfx_l}{role}.e{int(expert_idx):03d}")

    add(san)
    if san.endswith(".weight"):
        add(san[:-7])

    if tensor_name.startswith("blk."):
        parts = tensor_name.split(".")
        if len(parts) >= 3:
            pfx_l = f"blk.{parts[1]}."
            role = ".".join(parts[2:]).replace(".weight", "")
            add(pfx_l + role)
            if role in ATTN_IN_K_ROLES:
                add(pfx_l + "attn_in_k")
                if not is_ink:
                    add(pfx_l + "attn_in")
            elif role in ATTN_IN_V_ROLES:
                add(pfx_l + "attn_in_v")
                if not is_ink:
                    add(pfx_l + "attn_in")
            elif role in ATTN_IN_Q_AND_SHARED_ROLES:
                add(pfx_l + "attn_in")
            elif role in FFN_IN_MOE_ROLES:
                add(pfx_l + "ffn_gate_up_exps")
                add(pfx_l + "ffn_in")
            elif role in FFN_IN_DENSE_ROLES:
                add(pfx_l + "ffn_in")
            elif role in FFN_DOWN_MOE_ROLES:
                add(pfx_l + "ffn_down_exps")
                add(pfx_l + "ffn_down")
            elif role in FFN_DOWN_DENSE_ROLES:
                add(pfx_l + "ffn_down")
    return stems


def resolve_hessian_in_dir(
    tensor_name: str,
    hess_dir: Optional[str],
    expert_idx: Optional[int] = None,
    arch: Optional[str] = None,
) -> Tuple[str, Optional[str]]:
    """Resolve Hessian file in hess_dir for tensor_name. Returns (kind, path_or_None)."""
    if not hess_dir:
        return ("unwt", None)
    hd = Path(hess_dir)
    stems = candidate_hess_stems(tensor_name, expert_idx=expert_idx, arch=arch)
    for stem in stems:
        p = hd / (stem + ".triu.f32")
        if p.exists():
            return ("hess_triu", str(p))
        p = hd / (stem + ".f64.bin")
        if p.exists():
            return ("hess_f64", str(p))
    for stem in stems:
        p = hd / (stem + ".diag.f64")
        if p.exists():
            return ("diag_f64", str(p))
    return ("unwt", None)
