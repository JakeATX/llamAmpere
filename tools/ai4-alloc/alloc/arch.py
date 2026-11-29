"""Architecture-agnostic tensor role, depth-band, and structural group classification."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class TensorInfo:
    name: str
    m: int                  # output rows (GGUF ne1)
    k: int                  # input cols (GGUF ne0)
    n_experts: int          # 1 for dense, >1 for MoE stacks
    layer_idx: int          # -1 for embedding/head
    n_layers: int           # total transformer blocks
    role: str               # canonical role (attn_q, attn_k, attn_v, attn_output, attn_qkv, attn_gate, ssm_out, ffn_gate, ffn_up, ffn_down, ffn_gate_up_exps, ffn_down_exps, token_embd, output)
    depth_band: int         # 0..3 quartile band (or -1 for emb/head)
    layer_family: str       # "gdn" | "attn" | "moe" | "dense" | "io"
    is_ffn: bool
    is_moe: bool
    is_io: bool

    @property
    def n_params(self) -> int:
        return int(self.m) * int(self.k) * int(self.n_experts)

    @property
    def prior_group(self) -> str:
        """Hierarchical shrinkage prior group: (role, depth_band) with fallback to role."""
        if self.is_io:
            return f"io:{self.role}"
        return f"{self.role}:b{self.depth_band}"


_GGUF_BLK = re.compile(r"^blk\.(\d+)\.(.+?)(?:\.weight)?$")
_HF_BLK = re.compile(r"^(?:model\.)?(?:language_model\.)?layers\.(\d+)\.(.+?)(?:\.weight)?$")


def _normalize_role(suffix: str) -> str:
    s = suffix.lower()
    # Embeddings & LM head
    if s in ("token_embd", "embed_tokens", "wte", "tok_embeddings"):
        return "token_embd"
    if s in ("output", "lm_head"):
        return "output"
    # MoE experts (GGUF and HF naming)
    if "ffn_gate_up_exps" in s or ("experts" in s and "gate_up" in s):
        return "ffn_gate_up_exps"
    if "ffn_gate_exps" in s or ("experts" in s and "gate_proj" in s):
        return "ffn_gate_exps"
    if "ffn_up_exps" in s or ("experts" in s and "up_proj" in s):
        return "ffn_up_exps"
    if "ffn_down_exps" in s or ("experts" in s and "down_proj" in s):
        return "ffn_down_exps"
    if "shexp" in s or "shared_expert" in s:
        if "down" in s:
            return "ffn_down_shexp"
        if "gate" in s and "up" in s:
            return "ffn_gate_up_shexp"
        if "gate" in s:
            return "ffn_gate_shexp"
        if "up" in s:
            return "ffn_up_shexp"
    # GDN / Linear-Attention roles (Qwen3.5 / Qwen 27B)
    if "ssm_out" in s or "linear_attn.out_proj" in s:
        return "ssm_out"
    if "attn_qkv" in s or "linear_attn.in_proj_qkv" in s:
        return "attn_qkv"
    if "attn_gate" in s or "linear_attn.in_proj_z" in s:
        return "attn_gate"
    if "ssm_alpha" in s or "ssm_beta" in s or "in_proj_a" in s or "in_proj_b" in s:
        return "ssm_ab"
    # Standard Attention roles
    if "attn_q" in s or "self_attn.q_proj" in s:
        return "attn_q"
    if "attn_k" in s or "self_attn.k_proj" in s:
        return "attn_k"
    if "attn_v" in s or "self_attn.v_proj" in s:
        return "attn_v"
    if "attn_output" in s or "self_attn.o_proj" in s:
        return "attn_output"
    # Dense FFN roles
    if "ffn_gate_up" in s or "mlp.gate_up_proj" in s:
        return "ffn_gate_up"
    if "ffn_gate" in s or "mlp.gate_proj" in s or "mlp.w1" in s:
        return "ffn_gate"
    if "ffn_up" in s or "mlp.up_proj" in s or "mlp.w3" in s:
        return "ffn_up"
    if "ffn_down" in s or "mlp.down_proj" in s or "mlp.w2" in s:
        return "ffn_down"
    return s.replace(".", "_")


def parse_tensor_name(name: str) -> Tuple[int, str]:
    """Return (layer_idx, canonical_role). layer_idx == -1 for non-block tensors."""
    m = _GGUF_BLK.match(name)
    if m:
        return int(m.group(1)), _normalize_role(m.group(2))
    m = _HF_BLK.match(name)
    if m:
        return int(m.group(1)), _normalize_role(m.group(2))
    base = name[:-len(".weight")] if name.endswith(".weight") else name
    return -1, _normalize_role(base)


def depth_band_of(layer_idx: int, n_layers: int, n_bands: int = 4) -> int:
    if layer_idx < 0 or n_layers <= 0:
        return -1
    return min(n_bands - 1, (layer_idx * n_bands) // n_layers)


def classify_tensors(raw_tensors: List[Tuple[str, int, int, int]],
                     n_bands: int = 4) -> List[TensorInfo]:
    """Classify a model's linear tensors automatically without hard-coded arch tables.

    raw_tensors: list of (name, m_rows, k_cols, n_experts)
    """
    parsed = [(nm, m, k, e, *parse_tensor_name(nm)) for nm, m, k, e in raw_tensors]
    layer_indices = [li for _, _, _, _, li, _ in parsed if li >= 0]
    n_layers = (max(layer_indices) + 1) if layer_indices else 1

    # Detect per-layer family automatically from present roles
    layer_roles: Dict[int, set] = {}
    for _, _, _, e, li, role in parsed:
        if li >= 0:
            layer_roles.setdefault(li, set()).add(role)

    out: List[TensorInfo] = []
    for nm, m, k, e, li, role in parsed:
        is_io = (li < 0) or role in ("token_embd", "output")
        is_moe = (e > 1) or ("exps" in role)
        is_ffn = role.startswith("ffn_")
        if is_io:
            fam = "io"
        else:
            rset = layer_roles.get(li, set())
            if "ssm_out" in rset or "attn_qkv" in rset:
                fam = "gdn"
            elif any("exps" in r for r in rset):
                fam = "moe"
            elif "attn_q" in rset:
                fam = "attn"
            else:
                fam = "dense"
        out.append(TensorInfo(
            name=nm, m=int(m), k=int(k), n_experts=int(e),
            layer_idx=li, n_layers=n_layers, role=role,
            depth_band=depth_band_of(li, n_layers, n_bands=n_bands),
            layer_family=fam, is_ffn=is_ffn, is_moe=is_moe, is_io=is_io,
        ))
    return out


def detect_architecture_summary(tensors: List[TensorInfo]) -> Dict[str, object]:
    """Summarize detected model topology (Dense, Hybrid-GDN, MoE, Looped/Uniform)."""
    fams = sorted({t.layer_family for t in tensors if not t.is_io})
    roles = sorted({t.role for t in tensors})
    n_layers = max((t.n_layers for t in tensors), default=0)
    n_gdn = len({t.layer_idx for t in tensors if t.layer_family == "gdn"})
    n_moe = len({t.layer_idx for t in tensors if t.is_moe})
    kind = "hybrid_gdn" if n_gdn > 0 else ("moe" if n_moe > 0 else "dense")
    return {
        "kind": kind,
        "n_layers": n_layers,
        "n_tensors": len(tensors),
        "n_gdn_layers": n_gdn,
        "n_moe_layers": n_moe,
        "layer_families": fams,
        "roles": roles,
        "total_params": sum(t.n_params for t in tensors),
    }
