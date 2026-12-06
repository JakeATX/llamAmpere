"""llamAmpere Multi-Domain Empirical-Bayes Fisher-RCO Bit/Format Allocator."""
from .arch import TensorInfo, classify_tensors, detect_architecture_summary, parse_tensor_name
from .baselines import (
    allocate_local_mse_mckp,
    allocate_raw_rco,
    allocate_static_heuristic,
    allocate_uniform_baseline,
)
from .formats import DEFAULT_MENUS, FORMAT_REGISTRY, FormatSpec, valid_menu_for_tensor
from .knapsack import AllocationResult, ChoiceOption, solve_mckp, solve_speed_pareto
from .sensitivity import (
    EmpiricalProbe,
    SensitivityConfig,
    aggregate_multidomain_loss,
    compute_fisher_sensitivity_diag,
    compute_fisher_sensitivity_zero_encode,
    compute_round2_interaction_scores,
    dersimonian_laird_tau2,
    hierarchical_eb_fuse,
)
from .stats import paired_cluster_bootstrap, transfer_ratio

__all__ = [
    "AllocationResult",
    "ChoiceOption",
    "DEFAULT_MENUS",
    "EmpiricalProbe",
    "FORMAT_REGISTRY",
    "FormatSpec",
    "SensitivityConfig",
    "TensorInfo",
    "aggregate_multidomain_loss",
    "allocate_local_mse_mckp",
    "allocate_raw_rco",
    "allocate_static_heuristic",
    "allocate_uniform_baseline",
    "classify_tensors",
    "compute_fisher_sensitivity_diag",
    "compute_fisher_sensitivity_zero_encode",
    "compute_round2_interaction_scores",
    "dersimonian_laird_tau2",
    "detect_architecture_summary",
    "hierarchical_eb_fuse",
    "paired_cluster_bootstrap",
    "parse_tensor_name",
    "solve_mckp",
    "solve_speed_pareto",
    "transfer_ratio",
    "valid_menu_for_tensor",
]
