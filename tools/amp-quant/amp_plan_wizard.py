#!/usr/bin/env python3
"""AmpInteger+ sizing calculator and setup wizard (Python 3.10+, standard library only).

Answers one question before any GPU time is spent: which bit-rate of this model fits this GPU at this context?
It prints a VRAM budget, a recommended preset or --bpw, warnings, and ready-to-run commands.

  amp_plan_wizard.py --interactive                                     guided interview
  amp_plan_wizard.py --inspect-gguf model-bf16.gguf --vram 24g --json  exact shapes from a GGUF header
  amp_plan_wizard.py --inspect-config config.json --vram 12g --json    estimated shapes from a Hugging Face config
  amp_plan_wizard.py --profile dense-30b-swa --vram 24g                built-in reference shape

The same inputs always give the same output. No tensor data is read, no GPU is touched, nothing is written.

Exit codes: 0 = a plan was produced (OK, TIGHT or MOE_STREAMING), 2 = bad input, 3 = OOM_REFUSAL.

Main tables, all meant to be extended with one line: KV_FORMATS, DRAFTER_PROFILES, PRESETS, CAL_LANGUAGES, MODEL_PROFILES.
"""
import argparse
import json
import math
import os
import re
import shlex
import struct
import sys
from dataclasses import dataclass, field, replace

SCHEMA_VERSION = "amp_plan_wizard_v1"
MIB = 1024 * 1024
GIB = 1024 * MIB

STATUS_OK = "OK"
STATUS_TIGHT = "TIGHT"
STATUS_MOE = "MOE_STREAMING"
STATUS_OOM = "OOM_REFUSAL"

DENSE_MIN_BPW = 2.0         # below this no format of the encoder is viable on a dense model
MOE_RESIDENT_MIN_BPW = 2.2  # below this, streaming experts from host RAM beats squeezing all of them into VRAM
TIGHT_BPW = 3.5             # below this, expect visible quality loss: status TIGHT
MAX_USEFUL_BPW = 6.5        # auto-sizing stops at the hq65 preset
TIGHT_SLACK_MIB = 256.0     # an explicit size that leaves less than this is TIGHT
HEADER_MIB = 16.0           # GGUF header reserve, same as the encoder
STRUCTURAL_FRAC = 0.004     # norms, biases and small structural tensors kept at BF16, as a share of the non-expert weights
COLD_EXPERT_BPW = 2.5625    # AIF25_V3
HOT_BANK_MAX_SHARE = 0.6    # the hot expert bank stays on the GPU; the rest of the arena caches cold experts
HOT_EXPERT_BPW = {"mxfp4": 4.25, "nvfp4": 4.5}  # native FP4 pass-through, otherwise AIT4V
HOT_EXPERT_BPW_DEFAULT = 4.03125
RESIDENT_RUNGS = (6.625, 5.5, 4.6, 4.03125)     # bit-rates tried for the always-resident part of a streamed MoE
EMBD_BPW = {"q8_0": 8.5, "q6_k": 6.5625, "bf16": 16.0}
SOURCE_BPW = {"bf16": 16.0, "q8_0": 8.5, "mxfp4": 4.25, "nvfp4": 4.5}
RECURRENT_STATE_BYTES = 4 * MIB                 # per layer and user when the state dims are unknown, same as the encoder
CAL_MAPS_REPO = "https://huggingface.co/datasets/jakeatx/AmpInteger-Plus-Calibration"
DEFAULT_PACK_DIR = "~/ampint_cal_packs"


class PlanError(ValueError):
    """Bad or incomplete input. The message is shown to the user as is."""


# ---------------------------------------------------------------------------------------------------------------------
# KV cache formats
# ---------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class KvFormat:
    """One runtime KV cache format. Only k_bits, v_bits and cli_flags are required to add a new entry.

    layout "sjkvarn" follows ggml/src/ggml-sjkvarn.h: a sealed body of records covering group_size tokens each, where a
    record of head width D and group G holds G*D*k_bits/8 + G*D*v_bits/8 payload bytes plus 6*D + 6*G metadata bytes,
    and unsealed rows (sink + tail ring) in ring_staging_dtype. metadata_overhead_factor scales the metadata.

    layout "plain" stores every cell at k_bits/v_bits; metadata_overhead_factor scales the payload (q8_0: 34/32 bytes).
    """
    k_bits: float
    v_bits: float
    cli_flags: str
    description: str = ""
    layout: str = "sjkvarn"
    group_size: int = 128
    metadata_overhead_factor: float = 1.0
    ring_staging_dtype: str = "q8_0"
    ring_sink_tokens: int = 128
    ring_tail_tokens: int = 4096
    ring_tail_max_tokens: int = 4864
    runtime_supported: bool = True


KV_FORMATS: dict[str, KvFormat] = {
    "sjkvarn44": KvFormat(4, 4, "-ctk sjkvarn4 -ctv sjkvarn4", "SJ-KVaRN 4/4: recommended default"),
    "sjkvarn54": KvFormat(5, 4, "-ctk sjkvarn5 -ctv sjkvarn4", "SJ-KVaRN 5/4: extra key precision, needs a runtime build with the 5/4 pair", runtime_supported=False),
    "q8_0": KvFormat(8, 8, "-ctk q8_0 -ctv q8_0", "8-bit cache: short context or plenty of spare VRAM", layout="plain", metadata_overhead_factor=34 / 32),
    "f16": KvFormat(16, 16, "-ctk f16 -ctv f16", "16-bit cache: reference quality, largest", layout="plain"),
}

STAGING_BYTES = {"q8_0": 34 / 32, "f16": 2.0}


def sjkvarn_record_bytes(head_dim: int, fmt: KvFormat) -> float:
    d, g = head_dim, fmt.group_size
    return g * d * (fmt.k_bits + fmt.v_bits) / 8 + (6 * d + 6 * g) * fmt.metadata_overhead_factor


def swa_cells(ctx: int, window: int, users: int, ub: int) -> int:
    """Cells of a sliding-window cache: pad(min(ctx, window * users + ub), 256)."""
    return (min(ctx, window * users + ub) + 255) // 256 * 256


def global_layer_kv_bytes(heads: int, head_dim: int, fmt: KvFormat, ctx: int, users: int, ub: int) -> tuple[float, float]:
    """(sealed body bytes, unsealed ring or plain cell bytes) of full-attention KV heads for all users."""
    if fmt.layout == "plain":
        per_token = heads * head_dim * (fmt.k_bits + fmt.v_bits) / 8 * fmt.metadata_overhead_factor
        return 0.0, per_token * ctx * users
    if head_dim == 128:  # stored as 256-wide pairs of neighbouring heads
        heads, head_dim = heads / 2, 256
    sealable = ctx - fmt.ring_sink_tokens - fmt.ring_tail_tokens
    records = max(1, math.ceil(sealable / fmt.group_size))
    ring_rows = fmt.ring_sink_tokens + max(fmt.ring_tail_tokens, fmt.ring_tail_max_tokens) + fmt.group_size + 2 * ub
    body = heads * records * sjkvarn_record_bytes(head_dim, fmt) * users
    ring = heads * ring_rows * 2 * head_dim * STAGING_BYTES[fmt.ring_staging_dtype] * users
    return body, ring


# ---------------------------------------------------------------------------------------------------------------------
# Drafters, presets, calibration packs
# ---------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class DrafterProfile:
    """weights_mib is the default size, range_mib the usual spread, kv_layers the draft KV in units of one target layer."""
    weights_mib: float
    range_mib: tuple[float, float]
    kv_layers: int
    cli_flags: str
    description: str


DRAFTER_PROFILES: dict[str, DrafterProfile] = {
    "none": DrafterProfile(0, (0, 0), 0, "", "No speculative decoding"),
    "mtp": DrafterProfile(420, (350, 450), 1, "--spec-type draft-mtp", "Built-in MTP head or Compact Partial MoE Drafter"),
    "dflash2": DrafterProfile(2300, (1843, 2867), 2, "-md dflash2.gguf --spec-type draft-dflash2", "External DFlash-2 draft model plus draft KV that grows with context"),
    "solospec": DrafterProfile(500, (225, 770), 0, "", "SoloSpec LoRA self-drafting, no extra KV; never use with CPU-spilled MoE experts"),
}


@dataclass(frozen=True)
class Preset:
    bpw: float
    description: str


PRESETS: dict[str, Preset] = {
    "small35": Preset(3.5, "Smallest starter recipe, for tight cards"),
    "balanced46": Preset(4.6, "Default size/quality balance"),
    "dense55": Preset(5.5, "Higher quality, 8-bit attention and other non-FFN weights"),
    "hq65": Preset(6.5, "Highest-quality starter recipe"),
    "agentic": Preset(4.6, "Same size as balanced46, calibration weighted toward tool calls and code"),
}

EN_MIX = "32% code, 22% STEM, 12% agentic, 8% RAG, 9% fiction, 5% web, 4% wiki, 4% zh, 4% ja"
PRIMARY_MIX = ("54% primary language (16% tech/wiki, 11% STEM/math, 9% long-document RAG, 9% structured JSON/tool calling, 9% general prose) "
               "+ 28% multi-language coding/tools + 18% English technical anchor")

# code -> (display name, aliases) - 10 non-English primary languages matching amp_cal_preset.cpp (English uses -f <calib.txt>).
CAL_LANGUAGES: dict[str, tuple[str, tuple[str, ...]]] = {
    "zh-hans": ("Mandarin (Simplified Chinese)", ("zh", "zh-cn", "mandarin", "cmn")),
    "yue": ("Cantonese (Traditional Chinese + Cantonese)", ("zh-yue", "zh-hk", "cantonese")),
    "es": ("Spanish", ("spanish",)),
    "ru": ("Russian", ("russian",)),
    "ja": ("Japanese", ("japanese", "jp")),
    "ko": ("Korean", ("korean", "kr")),
    "fr": ("French", ("french",)),
    "de": ("German", ("german",)),
    "it": ("Italian", ("italian",)),
    "ar": ("Arabic", ("arabic", "arb")),
}

# size -> (calibration tokens, calibration tier, YAQA tokens)
CAL_SIZES = {"1m": (1048576, "standard", 262144), "4m": (4194304, "moe4m", 1048576)}

CUSTOM_MIX_GUIDANCE = [
    "Recommended balanced mix (tools/amp-quant/build_balanced_cal_corpus.py): 35% coding/agentic/RAG, 30% Wikipedia/fiction/web/STEM prose, 20% model-native chat/reasoning turns (kept off raw Pass-2 probe tail), 15% multilingual.",
    "Built-in native chat mix in llama-amp-cal defaults to a ~20% share (up to 262,144 tokens on 1M dense / 524,288 tokens on 4M MoE; AMP_CAL_NO_CHAT_MIX=1 disables).",
    "For domain/language-specific mixes keep 50-55% target domain and language, 25-30% coding, tools and structured reasoning, 15-20% general text with an English anchor.",
    "Separate documents with <|endoftext|> or \\n\\n\\n and include a few documents of 16K tokens or more.",
    "Remove every evaluation text from the corpus (E21, 7-Domain, LiveCodeBench v6). Overlap makes the KLD score look better than the model is.",
    "Do not calibrate only on raw text or only on chain-of-thought/benchmark text: balanced prose + code + native chat + multilingual prevents format and out-of-domain drift.",
]

CALIBRATION_METHODS: list[dict] = [
    {
        "id": "stage1_diag_probes",
        "name": "Stage-1 Diagonal + Probes",
        "artifact": ".ampcal (diagonal) + .sens.txt",
        "cli_flags": "llama-amp-cal --coarse-cal",
        "typical_map_size": "~5-200 MiB",
        "relative_cost": "Fast (minutes; 64K tokens, diagonal only)",
        "quality_role": "Fast initial bit allocation, layer sensitivity map, and quick draft/sketch recipe sweeps before a full run.",
        "tradeoffs": "No off-diagonal input covariance, so error feedback during final trellis encoding is weaker than a full Hessian map.",
        "best_for": "Exploring bit-rates with --scalar-sketch or scouting a brand-new model before committing to full calibration.",
    },
    {
        "id": "full_hessian_1m",
        "name": "Full Input Hessians (1M tokens)",
        "artifact": ".ampcal (1M tokens)",
        "cli_flags": "llama-amp-cal --cal-tier standard",
        "typical_map_size": "~1-25 GiB (model width dependent)",
        "relative_cost": "Moderate (reusable across every bit-rate of the model)",
        "quality_role": "Standard default for dense models and fast turnaround; captures full cross-channel input covariance (H = X^T X) so rounding error cancels across correlated channels.",
        "tradeoffs": "Can under-sample rarely routed experts on very large MoE models.",
        "best_for": "Dense models (3B-35B+) and quick baseline full-Hessian runs.",
    },
    {
        "id": "full_hessian_4m",
        "name": "Full Input Hessians (4M tokens)",
        "artifact": ".ampcal (4M tokens)",
        "cli_flags": "llama-amp-cal --cal-tier moe4m",
        "typical_map_size": "~5-45 GiB (model width and expert count dependent)",
        "relative_cost": "Higher (~4x 1M pass; still run once and reused for every encode)",
        "quality_role": "Default for large MoE and flagship models (auto-selected by llama-amp-quantize for routed MoE when --cal-tier/--cal-tokens/--yaqa-tokens are unset) so rare routed experts get stable routing counts and input covariance coverage.",
        "tradeoffs": "Longer one-time Pass-1 calibration; overkill for small dense models.",
        "best_for": "MoE models (35B-A3B, 95B-A7B, and larger) and flagship release builds.",
    },
    {
        "id": "yaqa_two_sided",
        "name": "Two-Sided Output Curvature (.ampyaqa)",
        "artifact": ".ampyaqa (Kronecker-factored Fisher)",
        "cli_flags": "llama-amp-quantize --yaqa",
        "typical_map_size": "~0.5-10 GiB (cached in --work-dir)",
        "relative_cost": "Higher VRAM and compute (runs backward/gradient pass on the full model)",
        "quality_role": "Adds output-side sensitivity (which weights shift next-token probabilities most) on top of input Hessians. Biggest quality jump on tight 2-5 bit dense and MoE quants.",
        "tradeoffs": "Needs calibration-class VRAM (or multi-GPU collection) and extra runtime; required for release-eligible encodes.",
        "best_for": "Any tight 2-5 bit dense or MoE encode and every release-eligible build.",
    },
    {
        "id": "kl_polish",
        "name": "Full-Depth KL Quality Polish",
        "artifact": "In-place 1D norms + FP16 row scales (0 extra bytes)",
        "cli_flags": "llama-kl-polish / llama-amp-quantize --kl-polish",
        "typical_map_size": "0 extra bytes in output GGUF",
        "relative_cost": "Runs on 1x 24 GB GPU (streams weights under --vram-cap-gib 20.0)",
        "quality_role": "Post-encode tuning directly against teacher logits with monotonic held-out validation rollback (--guard-text, --guard-val-kl).",
        "tradeoffs": "Always score the unpolished encode first on held-out text; keep polish only if held-out KLD improves.",
        "best_for": "Final quality recovery after encoding (always verify against the unpolished baseline).",
    },
]

CALIBRATION_STARTER_PROFILES: list[dict] = [
    {
        "model_class": "3B-14B dense",
        "typical_cal_hardware": "1x RTX 3090 (24 GB); BF16 fits up to ~10B, Q8_0 copy fits 12B-14B",
        "starting_recipe": "Full 1M .ampcal (full double-sided Hessian + 20% native chat mix up to 262K) + --yaqa + balanced 35/30/20/15 corpus + score unpolished first -> KL polish",
        "optional_fast_scout": "Stage-1 --coarse-cal + --scalar-sketch if sweeping multiple target sizes first",
    },
    {
        "model_class": "27B-35B dense or MoE",
        "typical_cal_hardware": "2x RTX 3090 (Q8_0 copy + --allow-cross-precision-cal) or 1x 48-80 GB cal GPU (BF16 direct)",
        "starting_recipe": "Dense: 1M .ampcal + --yaqa (20% chat up to 262K); MoE: 4M .ampcal + shared full-A --yaqa (20% chat up to 524K) + balanced 35/30/20/15 corpus + score unpolished first -> KL polish (encode on 1-4x RTX 3090)",
        "optional_fast_scout": "Check jakeatx/AmpInteger-Plus-Calibration for a published map or run --coarse-cal first",
    },
    {
        "model_class": "70B-95B+ MoE",
        "typical_cal_hardware": "1-2x 80-96 GB cal GPU (or 4-6x RTX 3090 with Q8_0 copy; routed experts must stay in VRAM)",
        "starting_recipe": "Full 4M .ampcal + shared full-A --yaqa (20% chat up to 524K) + balanced 35/30/20/15 corpus + score unpolished first -> KL polish (encode on multi-3090 --gpus 0,1,...)",
        "optional_fast_scout": "Reuse published 1M/4M maps on Hugging Face when available before paying for full calibration",
    },
]


def cal_pack_info(name: str) -> dict:
    """Resolve '<lang>-1m|4m' (aliases allowed) to its canonical preset."""
    key = name.strip().lower().replace("_", "-")
    lang, _, size = key.rpartition("-")
    if size not in CAL_SIZES:
        raise PlanError(f"calibration preset '{name}' must end in -1m or -4m, for example de-1m or yue-4m")
    for code, (display, aliases) in CAL_LANGUAGES.items():
        if lang == code or lang in aliases:
            tokens, tier, yaqa_tokens = CAL_SIZES[size]
            info = {
                "preset": f"{code}-{size}",
                "language": display,
                "aliases": [f"{a}-{size}" for a in aliases],
                "tokens": tokens,
                "cal_tier": tier,
                "yaqa_tokens": yaqa_tokens,
                "rel_path": f"{code}/calib_{code}_{size}.txt",
                "alt_file": f"calib_{code}_{size}.txt",
                "mix": PRIMARY_MIX,
            }
            return info
    raise PlanError(f"unknown calibration language '{lang}'; for English use --calib-file (-f <calib.txt>), or choose one of: {', '.join(CAL_LANGUAGES)}")


def all_cal_packs() -> list[dict]:
    return [cal_pack_info(f"{code}-{size}") for code in CAL_LANGUAGES for size in CAL_SIZES]


# ---------------------------------------------------------------------------------------------------------------------
# Model description
# ---------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelSpec:
    """Shapes the calculator needs. Parameter counts are absolute numbers, not billions."""
    name: str
    source: str
    n_embd: int
    vocab_size: int
    head_dim: int              # K head width
    head_dim_v: int            # V head width
    n_global: int
    n_swa: int
    n_recurrent: int
    global_kv_heads: int       # KV heads summed over all full-attention layers
    swa_kv_heads: int          # KV heads summed over all sliding-window layers
    swa_window: int
    trunk_params: int          # non-expert 2D weights: attention, dense FFN, shared experts
    expert_params: int         # routed experts
    embd_params: int
    head_params: int           # output.weight; 0 when tied
    router_params: int = 0
    structural_bytes: float | None = None  # exact when read from a GGUF
    mtp_params: int = 0
    host_table_params: int = 0  # per-layer token tables, always in host memory
    n_experts: int = 0
    n_experts_used: int = 0
    tied: bool = False
    mla_width: int = 0         # cached elements per token and layer for MLA models, 0 = not MLA
    recurrent_state_bytes: int = RECURRENT_STATE_BYTES
    source_format: str = "bf16"
    notes: tuple[str, ...] = ()

    @property
    def is_moe(self) -> bool:
        return self.expert_params > 0

    @property
    def core_params(self) -> int:
        """Weights the encoder averages --bpw over: trunk, routed experts and output head."""
        return self.trunk_params + self.expert_params + self.head_params

    @property
    def total_params(self) -> int:
        return self.core_params + self.embd_params + self.router_params + self.mtp_params + self.host_table_params

    @property
    def active_params(self) -> int:
        if not self.is_moe:
            return self.total_params
        used = self.expert_params * self.n_experts_used / self.n_experts if self.n_experts else 0
        return int(self.total_params - self.expert_params + used)

    @property
    def source_core_bpw(self) -> float:
        """Average source precision of the core weights. FP4 sources keep only the experts (or a dense trunk) in FP4."""
        src = SOURCE_BPW[self.source_format]
        if src > 8 or not self.is_moe:
            return src
        return (self.expert_params * src + (self.trunk_params + self.head_params) * 16) / self.core_params


def _as_int(v, what: str, lo: int = 0, hi: int = 1 << 48) -> int:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v or v in (math.inf, -math.inf) or int(v) != v:
        raise PlanError(f"{what} must be a whole number, got {v!r}")
    if not lo <= v <= hi:
        raise PlanError(f"{what} is out of range: {v}")
    return int(v)


def gdn_state_bytes(key_dim: int, value_dim: int, key_heads: int, value_heads: int, conv: int) -> int:
    """Gated delta-net state per layer and user in F32: value_heads * key_dim * value_dim plus the conv history."""
    return 4 * (value_heads * key_dim * value_dim + max(0, conv - 1) * (value_heads * value_dim + 2 * key_heads * key_dim))


def spec_from_config(cfg: dict, name: str, source: str) -> ModelSpec:
    """Estimate shapes and parameter counts from a Hugging Face style config dictionary."""
    if not isinstance(cfg, dict):
        raise PlanError("config.json must hold a JSON object")
    text = cfg.get("text_config")
    c = {**{k: v for k, v in cfg.items() if k != "text_config"}, **text} if isinstance(text, dict) else cfg
    notes = ["Parameter counts are estimated from the config. Re-run with --inspect-gguf on the source GGUF for exact numbers."]

    def num(*keys, default=0, hi=1 << 48):
        for k in keys:
            if c.get(k) is not None:
                return _as_int(c[k], k, 0, hi)
        return default

    layers = num("num_hidden_layers", "n_layer", hi=65536)
    embd = num("hidden_size", "n_embd", hi=1 << 24)
    heads = num("num_attention_heads", "n_head", hi=65536)
    vocab = num("vocab_size", hi=1 << 28)
    for what, v in (("num_hidden_layers", layers), ("hidden_size", embd), ("num_attention_heads", heads), ("vocab_size", vocab)):
        if v <= 0:
            raise PlanError(f"config.json has no usable {what}; use --inspect-gguf or manual overrides")
    kv_heads = num("num_key_value_heads", "multi_query_group_num", default=heads, hi=65536)
    head_dim = num("head_dim", default=embd // heads, hi=65536) or embd // heads
    model_type = str(c.get("model_type") or cfg.get("model_type") or "")

    # layer kinds
    window = num("sliding_window", "sliding_window_size", hi=1 << 30) if c.get("use_sliding_window", True) else 0
    interval = num("full_attention_interval", hi=65536)
    types = c.get("layer_types")
    local_ids = c.get("local_layer_ids")
    if isinstance(types, list) and types:
        if len(types) != layers:
            raise PlanError(f"layer_types has {len(types)} entries but num_hidden_layers is {layers}")
        kinds = []
        for t in (str(x).lower() for x in types):
            if "sliding" in t or "local" in t:
                kinds.append("swa" if window else "global")
            elif any(s in t for s in ("linear", "recurrent", "mamba", "ssm", "rwkv")):
                kinds.append("recurrent")
            else:
                kinds.append("global")
    elif isinstance(local_ids, list) and window:
        local = {i for i in local_ids if isinstance(i, int)}
        kinds = ["swa" if i in local else "global" for i in range(layers)]
    elif interval > 1:
        kinds = ["global" if (i + 1) % interval == 0 else "recurrent" for i in range(layers)]
    elif window:
        pattern = num("sliding_window_pattern", "_sliding_window_pattern", hi=65536)
        kinds = ["global" if pattern > 1 and (i + 1) % pattern == 0 else "swa" for i in range(layers)]
    else:
        kinds = ["global"] * layers
    n_global, n_swa, n_rec = (kinds.count(k) for k in ("global", "swa", "recurrent"))

    # attention
    kv_rank = num("kv_lora_rank", hi=1 << 24)
    rope_dim = num("qk_rope_head_dim", hi=65536)
    head_dim_v = head_dim
    if kv_rank:
        q_rank, nope, vdim = num("q_lora_rank", hi=1 << 24), num("qk_nope_head_dim", hi=65536), num("v_head_dim", hi=65536)
        q = embd * q_rank + q_rank * heads * (nope + rope_dim) if q_rank else embd * heads * (nope + rope_dim)
        attn = q + embd * (kv_rank + rope_dim) + kv_rank * heads * (nope + vdim) + heads * vdim * embd
    else:
        q_mult = 2 if c.get("attn_output_gate") else 1
        attn = embd * head_dim * (heads * (q_mult + 1) + 2 * kv_heads)
    state = RECURRENT_STATE_BYTES
    rec_attn = attn
    vh = num("linear_num_value_heads", hi=65536)
    kd, vd = num("linear_key_head_dim", hi=65536), num("linear_value_head_dim", hi=65536)
    if vh and kd and vd:
        kh = num("linear_num_key_heads", default=vh, hi=65536)
        key_w, value_w = kh * kd, vh * vd
        rec_attn = embd * (2 * key_w + 3 * value_w + 2 * vh)
        state = gdn_state_bytes(kd, vd, kh, vh, num("linear_conv_kernel_dim", default=4, hi=4096))

    # feed-forward
    experts = num("num_local_experts", "n_routed_experts", "num_experts", hi=1 << 20)
    used = num("num_experts_per_tok", "num_experts_per_token", hi=1 << 20)
    ff = num("intermediate_size", "n_inner", hi=1 << 26)
    if experts > 1:
        moe_ff = num("moe_intermediate_size", default=ff, hi=1 << 26)
        if not moe_ff or not used:
            raise PlanError("MoE config without moe_intermediate_size or num_experts_per_tok; use --inspect-gguf or manual overrides")
        dense_ids = c.get("mlp_only_layers")
        n_dense = len(dense_ids) if isinstance(dense_ids, list) else 0
        n_dense = min(layers, max(n_dense, num("first_k_dense_replace", hi=65536)))
        n_moe = layers - n_dense
        shared_ff = num("shared_expert_intermediate_size", hi=1 << 26) or moe_ff * num("n_shared_experts", hi=4096)
        expert_params = n_moe * experts * 3 * embd * moe_ff
        ffn_params = n_dense * 3 * embd * ff + n_moe * 3 * embd * shared_ff
        router = n_moe * embd * experts
    else:
        if not ff:
            raise PlanError("config.json has no intermediate_size; use --inspect-gguf or manual overrides")
        experts = used = 0
        expert_params = router = 0
        ffn_params = layers * 3 * embd * ff

    tie = c.get("tie_word_embeddings", cfg.get("tie_word_embeddings"))
    if tie is None:
        tie = model_type.startswith("gemma")
        notes.append(f"tie_word_embeddings is not in the config; assumed {str(tie).lower()}. Override with --tied-embeddings or --untied-embeddings.")
    dtype = str(c.get("dtype") or c.get("torch_dtype") or cfg.get("torch_dtype") or "")
    if dtype and dtype not in ("bfloat16", "float16"):
        notes.append(f"Config dtype is {dtype}; the plan assumes a BF16 source GGUF. Use --source-format if it differs.")
    return ModelSpec(
        name=name, source=source, n_embd=embd, vocab_size=vocab, head_dim=head_dim, head_dim_v=head_dim_v,
        n_global=n_global, n_swa=n_swa, n_recurrent=n_rec, global_kv_heads=n_global * kv_heads, swa_kv_heads=n_swa * kv_heads,
        swa_window=window, trunk_params=(n_global + n_swa) * attn + n_rec * rec_attn + ffn_params, expert_params=expert_params,
        embd_params=vocab * embd, head_params=0 if tie else vocab * embd, router_params=router, n_experts=experts, n_experts_used=used,
        tied=bool(tie), mla_width=kv_rank + rope_dim if kv_rank else 0, recurrent_state_bytes=state, notes=tuple(notes))


def _hybrid(period: int, n: int) -> list[str]:
    return ["full_attention" if (i + 1) % period == 0 else "linear_attention" for i in range(n)]


# Reference shapes in config.json terms. They describe a size class, not one specific release.
MODEL_PROFILES: dict[str, dict] = {
    "dense-8b": dict(num_hidden_layers=36, hidden_size=4096, intermediate_size=12288, num_attention_heads=32, num_key_value_heads=8,
                     head_dim=128, vocab_size=151936, tie_word_embeddings=False),
    "hybrid-27b": dict(num_hidden_layers=64, hidden_size=5120, intermediate_size=17408, num_attention_heads=24, num_key_value_heads=4,
                       head_dim=256, vocab_size=248320, tie_word_embeddings=False, attn_output_gate=True, layer_types=_hybrid(4, 64),
                       linear_num_key_heads=16, linear_num_value_heads=48, linear_key_head_dim=128, linear_value_head_dim=128, linear_conv_kernel_dim=4),
    "dense-30b-swa": dict(num_hidden_layers=52, hidden_size=6656, intermediate_size=21760, num_attention_heads=52, num_key_value_heads=2,
                          head_dim=128, vocab_size=200064, tie_word_embeddings=False, sliding_window=2048, sliding_window_pattern=4),
    "moe-35b-a3b": dict(num_hidden_layers=40, hidden_size=2048, num_attention_heads=16, num_key_value_heads=2, head_dim=256, vocab_size=248320,
                        tie_word_embeddings=False, attn_output_gate=True, layer_types=_hybrid(4, 40), linear_num_key_heads=16,
                        linear_num_value_heads=32, linear_key_head_dim=128, linear_value_head_dim=128, linear_conv_kernel_dim=4,
                        num_experts=256, num_experts_per_tok=8, moe_intermediate_size=512, shared_expert_intermediate_size=512),
    "moe-95b-a7b": dict(num_hidden_layers=48, hidden_size=2560, num_attention_heads=24, num_key_value_heads=2, head_dim=256, vocab_size=248320,
                        tie_word_embeddings=False, layer_types=_hybrid(4, 48), num_experts=256, num_experts_per_tok=10, moe_intermediate_size=976),
}


# ---------------------------------------------------------------------------------------------------------------------
# GGUF header reader
# ---------------------------------------------------------------------------------------------------------------------

GGUF_MAX_KV = 1 << 16
GGUF_MAX_TENSORS = 1 << 20
GGUF_MAX_STRING = 64 * MIB
GGUF_MAX_KEY = 1 << 16
GGUF_MAX_ARRAY = 1 << 24
GGUF_KEEP_ARRAY = 1 << 16   # longer arrays are skipped, only their length is kept
GGUF_SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
GGUF_STRING, GGUF_ARRAY = 8, 9
GGML_TYPE_NAMES = {0: "f32", 1: "f16", 8: "q8_0", 30: "bf16", 39: "mxfp4", 40: "nvfp4"}

# Sliding-window pattern defaults the encoder uses when the file has no pattern key: arch -> (period, first layer is global)
SWA_ARCH_PATTERNS = {
    "gemma2": (2, False), "gpt-oss": (2, False), "gemma3": (6, False), "gemma3n": (5, False), "cohere2": (4, False), "llama4": (4, False),
    "olmo2": (4, False), "exaone4": (4, False), "exaone-moe": (4, False), "afmoe": (4, False), "mellum": (4, False), "muse-glimmer": (4, False),
    "cohere2moe": (4, True), "smallthinker": (4, True), "laguna": (4, True), "plamo3": (8, False),
}


class _Reader:
    """Bounds-checked little-endian reader: every length from the file is checked against what is left in the file."""

    def __init__(self, f, size: int):
        self.f = f
        self.left = size

    def take(self, n: int) -> bytes:
        if n < 0 or n > self.left:
            raise PlanError("malformed GGUF: a length points past the end of the file")
        data = self.f.read(n)
        if len(data) != n:
            raise PlanError("malformed GGUF: truncated file")
        self.left -= n
        return data

    def skip(self, n: int) -> None:
        if n < 0 or n > self.left:
            raise PlanError("malformed GGUF: a length points past the end of the file")
        self.f.seek(n, os.SEEK_CUR)
        self.left -= n

    def scalar(self, code: str):
        return struct.unpack("<" + code, self.take(struct.calcsize("<" + code)))[0]

    def count(self, limit: int, what: str) -> int:
        n = self.scalar("Q")
        if n > limit:
            raise PlanError(f"malformed GGUF: {what} is {n}, limit is {limit}")
        return n

    def string(self, limit: int = GGUF_MAX_STRING) -> str:
        return self.take(self.count(limit, "string length")).decode("utf-8", "replace")

    def value(self, vtype: int):
        """Scalars and strings as Python values; arrays as ('array', length, items or None when skipped)."""
        if vtype in GGUF_SCALARS:
            return self.scalar(GGUF_SCALARS[vtype])
        if vtype == GGUF_STRING:
            return self.string()
        if vtype != GGUF_ARRAY:
            raise PlanError(f"malformed GGUF: unknown metadata type {vtype}")
        etype = self.scalar("I")
        n = self.count(GGUF_MAX_ARRAY, "array length")
        if etype == GGUF_STRING:
            for _ in range(n):
                self.skip(self.count(GGUF_MAX_STRING, "string length"))
            return ("array", n, None)
        if etype not in GGUF_SCALARS:
            raise PlanError(f"malformed GGUF: unsupported array element type {etype}")
        code = GGUF_SCALARS[etype]
        size = struct.calcsize("<" + code) * n
        if n > GGUF_KEEP_ARRAY:
            self.skip(size)
            return ("array", n, None)
        return ("array", n, list(struct.unpack(f"<{n}{code}", self.take(size))))


def read_gguf_header(path: str) -> tuple[dict, list[tuple[str, tuple[int, ...], int]]]:
    """Metadata and tensor table (name, dims, type) of a GGUF v2/v3 file. Tensor data is never read."""
    try:
        with open(path, "rb") as f:
            r = _Reader(f, os.fstat(f.fileno()).st_size)
            if r.take(4) != b"GGUF":
                raise PlanError(f"{path} is not a GGUF file")
            version = r.scalar("I")
            if version not in (2, 3):
                raise PlanError(f"unsupported GGUF version {version} (little-endian v2 and v3 are supported)")
            n_tensors = r.count(GGUF_MAX_TENSORS, "tensor count")
            n_kv = r.count(GGUF_MAX_KV, "metadata count")
            meta = {}
            for _ in range(n_kv):
                key = r.string(GGUF_MAX_KEY)
                meta[key] = r.value(r.scalar("I"))
            tensors = []
            for _ in range(n_tensors):
                name = r.string(GGUF_MAX_KEY)
                n_dims = r.scalar("I")
                if not 1 <= n_dims <= 4:
                    raise PlanError(f"malformed GGUF: tensor '{name}' has {n_dims} dimensions")
                dims = tuple(r.scalar("Q") for _ in range(n_dims))
                if any(d > 1 << 40 for d in dims) or math.prod(dims) > 1 << 48:
                    raise PlanError(f"malformed GGUF: tensor '{name}' has an impossible shape {dims}")
                ttype = r.scalar("I")
                r.scalar("Q")  # data offset, not needed
                tensors.append((name, dims, ttype))
            return meta, tensors
    except OSError as e:
        raise PlanError(f"cannot read {path}: {e.strerror}") from e


def spec_from_gguf(path: str) -> ModelSpec:
    """Exact parameter counts from the tensor table, layer kinds from the metadata (same rules as the encoder)."""
    meta, tensors = read_gguf_header(path)
    arch = meta.get("general.architecture")
    if not isinstance(arch, str) or not arch:
        raise PlanError("GGUF has no general.architecture")
    if not tensors:
        raise PlanError("GGUF has no tensors")

    def raw(key):
        return meta.get(f"{arch}.{key}")

    def scalar(key, default=0):
        v = raw(key)
        if v is None:
            return default
        if isinstance(v, tuple):
            return _as_int(v[2][0], key) if v[2] else default
        return _as_int(v, key)

    def array(key):
        v = raw(key)
        return v[2] if isinstance(v, tuple) else None

    blocks = scalar("block_count")
    if not 1 <= blocks <= 65536:
        raise PlanError(f"GGUF block_count is {blocks}")
    n_mtp = min(scalar("nextn_predict_layers"), blocks - 1)
    trunk_layers = blocks - n_mtp
    embd = scalar("embedding_length")
    heads = scalar("attention.head_count")
    kv_arr = array("attention.head_count_kv")
    kv_scalar = scalar("attention.head_count_kv", heads or 4)
    default_hd = embd // heads if embd and heads else 128
    key_len = scalar("attention.key_length", default_hd) or 1
    val_len = scalar("attention.value_length", key_len) or 1
    rank, rope = scalar("attention.kv_lora_rank"), scalar("rope.dimension_count", 64)
    k_mla, v_mla = scalar("attention.key_length_mla"), scalar("attention.value_length_mla")
    mla = (rank + rope if rank else k_mla) if k_mla and v_mla else 0
    rec_arr = array("attention.recurrent_layers")
    interval = scalar("full_attention_interval")
    window = scalar("attention.sliding_window") or (4096 if arch == "gemma2" else 0)
    swa_arr = array("attention.sliding_window_pattern")
    period, dense_first = SWA_ARCH_PATTERNS.get(arch, (1, False))
    explicit_period = raw("attention.sliding_window_pattern") is not None and swa_arr is None
    if explicit_period:
        period = scalar("attention.sliding_window_pattern")

    counts = {"global": 0, "swa": 0, "recurrent": 0}
    kv_sum = {"global": 0, "swa": 0}
    for i in range(trunk_layers):
        hkv = _as_int(kv_arr[i], "head_count_kv", 0, 65536) if kv_arr and i < len(kv_arr) else kv_scalar
        if rec_arr and i < len(rec_arr):
            recurrent = bool(rec_arr[i])
        else:
            recurrent = interval > 1 and (i + 1) % interval != 0
        if recurrent or hkv <= 0:
            counts["recurrent"] += 1
            continue
        swa = False
        if window:
            if swa_arr and i < len(swa_arr):
                swa = bool(swa_arr[i])
            elif period == 0:
                swa = explicit_period
            elif period > 1:
                swa = i % period != 0 if dense_first else i % period < period - 1
        kind = "swa" if swa else "global"
        counts[kind] += 1
        kv_sum[kind] += hkv

    p = dict.fromkeys(("embd", "head", "experts", "router", "mtp", "host", "trunk"), 0)
    structural = 0.0
    type_params: dict[str, int] = {}
    for name, dims, ttype in tensors:
        n = math.prod(dims)
        tname = GGML_TYPE_NAMES.get(ttype, f"type{ttype}")
        block = re.match(r"blk\.(\d+)\.", name)
        if name == "token_embd.weight":
            p["embd"] += n
        elif name.startswith("per_layer_token_embd"):
            p["host"] += n
        elif block and int(block.group(1)) >= trunk_layers:
            p["mtp"] += n
        elif sum(d > 1 for d in dims) <= 1:
            structural += n * (4 if tname == "f32" else 2)
        elif "ffn_gate_inp" in name:
            p["router"] += n
        elif re.match(r"output(_tier\d+)?\.weight$", name):
            p["head"] += n
        else:
            p["experts" if "_exps" in name else "trunk"] += n
            type_params[tname] = type_params.get(tname, 0) + n
    main_type = max(type_params, key=lambda k: (type_params[k], k)) if type_params else "bf16"
    notes = ["Parameter counts are exact, read from the GGUF tensor table."]
    if counts["recurrent"]:
        notes.append("Recurrent state is a 4 MiB per layer and user bound, the same value the encoder uses.")
    if scalar_meta(meta, "split.count") > 1:
        notes.append("WARNING: this is one part of a split GGUF, so the counts cover this part only. Merge the parts first; the quantizer needs a single file.")
    if main_type not in ("bf16", "f16", "f32", "q8_0", "mxfp4", "nvfp4"):
        notes.append(f"WARNING: most weights are already quantized ({main_type}). Encode from the BF16 original instead.")
    vocab = scalar("vocab_size")
    if not vocab:
        tokens = meta.get("tokenizer.ggml.tokens")
        vocab = tokens[1] if isinstance(tokens, tuple) else (p["embd"] // embd if embd else 0)
    return ModelSpec(
        name=str(meta.get("general.name") or arch), source=f"gguf:{path}", n_embd=embd, vocab_size=vocab, head_dim=key_len, head_dim_v=val_len,
        n_global=counts["global"], n_swa=counts["swa"], n_recurrent=counts["recurrent"], global_kv_heads=kv_sum["global"],
        swa_kv_heads=kv_sum["swa"], swa_window=window, trunk_params=p["trunk"], expert_params=p["experts"], embd_params=p["embd"],
        head_params=p["head"], router_params=p["router"], structural_bytes=structural, mtp_params=p["mtp"], host_table_params=p["host"],
        n_experts=scalar("expert_count"), n_experts_used=scalar("expert_used_count"), tied=p["head"] == 0, mla_width=mla,
        source_format=main_type if main_type in SOURCE_BPW else "bf16", notes=tuple(notes))


def scalar_meta(meta: dict, key: str) -> int:
    v = meta.get(key, 0)
    return v if isinstance(v, int) else 0


def load_model(a: argparse.Namespace) -> ModelSpec:
    """Pick the model source, then apply manual overrides on top."""
    if a.inspect_gguf:
        spec = spec_from_gguf(a.inspect_gguf)
    elif a.inspect_config:
        try:
            with open(a.inspect_config, encoding="utf-8") as f:
                cfg = json.load(f)
        except (OSError, ValueError, RecursionError) as e:
            raise PlanError(f"cannot read {a.inspect_config}: {e}") from e
        name = str(cfg.get("_name_or_path") or cfg.get("model_type") or "model") if isinstance(cfg, dict) else "model"
        spec = spec_from_config(cfg, name, f"config:{a.inspect_config}")
    elif a.profile:
        spec = spec_from_config(MODEL_PROFILES[a.profile], a.profile, f"profile:{a.profile}")
        spec = replace(spec, notes=("Built-in reference shape. Use --inspect-gguf or --inspect-config for your real model.",))
    else:
        missing = [f for f in ("total_params_b", "n_layers", "n_embd", "n_head_kv", "head_dim", "vocab_size") if getattr(a, f) is None]
        if missing:
            flags = ", ".join("--" + m.replace("_", "-") for m in missing)
            raise PlanError(f"no model given: use --inspect-gguf, --inspect-config or --profile, or describe it by hand (missing {flags})")
        spec = ModelSpec(
            name="manual", source="manual", n_embd=a.n_embd, vocab_size=a.vocab_size, head_dim=a.head_dim, head_dim_v=a.head_dim,
            n_global=a.n_layers, n_swa=0, n_recurrent=0, global_kv_heads=a.n_layers * a.n_head_kv, swa_kv_heads=0, swa_window=0,
            trunk_params=0, expert_params=0, embd_params=0, head_params=0, notes=("Shapes were entered by hand.",))
    return apply_overrides(spec, a)


def apply_overrides(s: ModelSpec, a: argparse.Namespace) -> ModelSpec:
    kv_per_layer = a.n_head_kv
    if kv_per_layer is None:
        kv_layers = s.n_global + s.n_swa
        kv_per_layer = (s.global_kv_heads + s.swa_kv_heads) / kv_layers if kv_layers else 0
    if any(v is not None for v in (a.n_layers, a.n_global_layers, a.n_swa_layers, a.n_recurrent_layers, a.n_head_kv)):
        swa = s.n_swa if a.n_swa_layers is None else a.n_swa_layers
        rec = s.n_recurrent if a.n_recurrent_layers is None else a.n_recurrent_layers
        total = s.n_global + s.n_swa + s.n_recurrent if a.n_layers is None else a.n_layers
        glob = total - swa - rec if a.n_global_layers is None else a.n_global_layers
        if glob < 0 or glob + swa + rec != total:
            raise PlanError(f"layer counts do not add up: {glob} global + {swa} sliding-window + {rec} recurrent != {total}")
        s = replace(s, n_global=glob, n_swa=swa, n_recurrent=rec, global_kv_heads=round(glob * kv_per_layer), swa_kv_heads=round(swa * kv_per_layer))
    if a.head_dim is not None:
        s = replace(s, head_dim=a.head_dim, head_dim_v=a.head_dim)
    if a.swa_window is not None:
        s = replace(s, swa_window=a.swa_window)
    if s.n_swa and not s.swa_window:
        raise PlanError("sliding-window layers need --swa-window")
    if a.kv_lora_rank is not None:
        s = replace(s, mla_width=a.kv_lora_rank + (64 if a.rope_dim is None else a.rope_dim) if a.kv_lora_rank else 0)
    if a.n_embd is not None or a.vocab_size is not None:
        embd = s.n_embd if a.n_embd is None else a.n_embd
        vocab = s.vocab_size if a.vocab_size is None else a.vocab_size
        s = replace(s, n_embd=embd, vocab_size=vocab, embd_params=embd * vocab, head_params=0 if s.tied else embd * vocab)
    if a.tied_embeddings is not None:
        s = replace(s, tied=a.tied_embeddings, head_params=0 if a.tied_embeddings else (s.head_params or s.embd_params))
    n_exp = s.n_experts if a.n_experts is None else a.n_experts
    n_used = s.n_experts_used if a.n_experts_used is None else a.n_experts_used
    if n_exp and not 0 < n_used <= n_exp:
        raise PlanError(f"--n-experts-used must be between 1 and {n_exp}")
    s = replace(s, n_experts=n_exp, n_experts_used=n_used)
    if a.total_params_b is not None or a.active_params_b is not None:
        total = s.total_params if a.total_params_b is None else int(a.total_params_b * 1e9)
        experts = s.expert_params
        if a.active_params_b is not None:
            active = int(a.active_params_b * 1e9)
            if not 0 < active <= total:
                raise PlanError("--active-params-b must be positive and not above the total")
            if active < total:
                if not 0 < n_used < n_exp:
                    raise PlanError("--active-params-b below the total needs --n-experts and --n-experts-used")
                experts = int((total - active) / (1 - n_used / n_exp))
            else:
                experts = 0
        elif n_exp and not experts:
            raise PlanError("a MoE model described by hand also needs --active-params-b")
        trunk = total - experts - s.embd_params - s.head_params - s.router_params - s.mtp_params - s.host_table_params
        if trunk <= 0:
            raise PlanError("the parameter overrides leave no room for the model trunk; check --total-params-b, --active-params-b and --vocab-size")
        s = replace(s, trunk_params=trunk, expert_params=experts)
    if a.source_format is not None:
        s = replace(s, source_format=a.source_format)
    return s


# ---------------------------------------------------------------------------------------------------------------------
# VRAM budget
# ---------------------------------------------------------------------------------------------------------------------

def parse_vram_mib(text: str) -> int:
    """'24g', '24', '24576m' or '24576' -> MiB. A bare number up to 512 is GiB, above that MiB."""
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(g|gb|gib|m|mb|mib)?\s*", str(text).lower())
    if not m:
        raise PlanError(f"cannot read the VRAM size '{text}'; use for example 24g or 24576m")
    val, unit = float(m.group(1)), m.group(2) or ""
    mib = round(val * 1024) if unit.startswith("g") or (not unit and val <= 512) else round(val)
    if not 2048 <= mib <= 4 * MIB:
        raise PlanError(f"VRAM size '{text}' is out of range (2 GiB to 4 TiB)")
    return mib


def parse_tokens(text: str) -> int:
    """'256k' -> 262144, same rules as the encoder's --ctx."""
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([km])?\s*", str(text).lower())
    if not m:
        raise PlanError(f"cannot read the token count '{text}'; use for example 128k or 131072")
    val = round(float(m.group(1)) * {None: 1, "k": 1024, "m": MIB}[m.group(2)])
    if not 256 <= val <= 1 << 30:
        raise PlanError(f"context '{text}' is out of range (256 tokens to 1G)")
    return val


def usable_vram_mib(total_mib: int, headed: bool) -> int:
    """Safety cap per GPU: 1,024 MiB stay free with a display attached, 500 MiB without."""
    return total_mib - (1024 if headed else 500)


def compute_scratch_mib(total_mib: int, users: int, ub: int) -> float:
    """Graph and CUDA scratch per GPU: 768 MiB from 16 GB up, 512 MiB below; +10% per extra user (max 2x), +25% per ub doubling above 2048."""
    base = 768.0 if total_mib >= 16000 else 512.0
    return base * min(2.0, 1 + 0.10 * (users - 1)) * (1 + 0.25 * max(0.0, math.log2(max(ub, 1) / 2048)))


@dataclass(frozen=True)
class PlanRequest:
    model: ModelSpec
    vram_mib: int = 24576
    headed: bool = True
    gpu_count: int = 1
    ctx: int = 262144
    users: int = 1
    ub: int = 512
    ub_explicit: bool = False
    kv_format: str = "sjkvarn44"
    kv_offload_factor: float = 0.0
    drafter: str = "none"
    draft_weights_mib: float | None = None
    draft_kv_mib: float | None = None
    embd_fmt: str = "q8_0"
    host_embd: bool = False
    bpw: float | None = None
    target_file_gib: float | None = None
    workload: str = "general"
    hot_expert_frac: float = 0.25
    moe_mode: str = "auto"
    host_ram_gib: float | None = None
    cal: str | None = None
    calib_file: str | None = None
    cal_pack_dir: str = DEFAULT_PACK_DIR
    encode_vram_mib: int | None = None
    encode_gpu_count: int = 1
    encode_machines: int = 1
    model_path: str | None = None
    q8_model_path: str = "model-q8_0.gguf"
    out_path: str = "model-ampint.gguf"


@dataclass
class Notes:
    warnings: list[dict] = field(default_factory=list)

    def warn(self, code: str, severity: str, message: str) -> None:
        self.warnings.append({"code": code, "severity": severity, "message": message})


def resolve_kv_format(req: PlanRequest, notes: Notes) -> str:
    """SJ-KVaRN needs equal K/V heads of 128 (even head count), 256 or 512 and does not support MLA. Fall back to q8_0 loudly."""
    m, fmt = req.model, KV_FORMATS[req.kv_format]
    if fmt.layout != "sjkvarn" or not m.n_global + m.n_swa:
        return req.kv_format
    why = None
    if m.mla_width:
        why = "the runtime does not support SJ-KVaRN on MLA models"
    elif m.head_dim != m.head_dim_v or m.head_dim not in (128, 256, 512):
        why = f"SJ-KVaRN needs equal K/V head widths of 128, 256 or 512 (this model: {m.head_dim}/{m.head_dim_v})"
    elif m.head_dim == 128 and (m.global_kv_heads + m.swa_kv_heads) / (m.n_global + m.n_swa) % 2:
        why = "SJ-KVaRN stores 128-wide heads in pairs and needs an even KV head count"
    if why:
        notes.warn("KV_FORMAT_FALLBACK", "high", f"{req.kv_format} was replaced by q8_0: {why}.")
        return "q8_0"
    if not fmt.runtime_supported:
        notes.warn("KV_FORMAT_RUNTIME", "high",
                   f"The runtime in this source tree refuses '{fmt.cli_flags}' when it creates the context. The VRAM plan reserves room for it, "
                   "but the serve command uses SJ-KVaRN 4/4, which fits in the same space. Use the requested flags once your build supports the pair.")
    return req.kv_format


def kv_budget(req: PlanRequest, fmt: KvFormat) -> dict:
    m, users = req.model, req.users
    offload = 0.0
    if m.mla_width:
        cell = m.mla_width * fmt.k_bits / 8 * fmt.metadata_overhead_factor
        body, ring = 0.0, m.n_global * cell * req.ctx * users
    else:
        body, ring = global_layer_kv_bytes(m.global_kv_heads, m.head_dim, fmt, req.ctx, users, req.ub) if m.global_kv_heads else (0.0, 0.0)
        offload = body * req.kv_offload_factor
    cells = swa_cells(req.ctx, m.swa_window, users, req.ub) if m.n_swa else 0
    if fmt.layout == "sjkvarn":  # window layers are never sealed: they stay in the staging type
        elem_pair = 2 * STAGING_BYTES[fmt.ring_staging_dtype]
    else:
        elem_pair = (fmt.k_bits + fmt.v_bits) / 8 * fmt.metadata_overhead_factor
    swa = m.swa_kv_heads * m.head_dim * elem_pair * cells
    if m.mla_width:
        swa = m.n_swa * m.mla_width * elem_pair / 2 * cells
    rec = m.n_recurrent * m.recurrent_state_bytes * users
    return {"global_sealed_mib": (body - offload) / MIB, "global_unsealed_mib": ring / MIB, "swa_mib": swa / MIB, "swa_cells": cells,
            "recurrent_mib": rec / MIB, "offloaded_to_host_mib": offload / MIB, "total_mib": (body - offload + ring + swa + rec) / MIB}


def drafter_budget(req: PlanRequest, kv: dict) -> dict:
    d, m = DRAFTER_PROFILES[req.drafter], req.model
    weights = d.weights_mib
    if req.drafter == "mtp":
        if m.mtp_params:
            weights = max(weights, m.mtp_params * 6.625 / 8 / MIB) if not m.is_moe else weights
        elif not m.is_moe:  # a dense MTP head is about one trunk layer
            weights = min(1024.0, max(weights, m.trunk_params / max(1, m.n_global + m.n_swa + m.n_recurrent) * 6.625 / 8 / MIB))
    if req.draft_weights_mib is not None and req.drafter != "none":
        weights = req.draft_weights_mib
    draft_kv = 0.0
    if d.kv_layers and m.n_global:
        full = kv["global_sealed_mib"] + kv["global_unsealed_mib"] + kv["offloaded_to_host_mib"]
        draft_kv = d.kv_layers * full / m.n_global
    if req.draft_kv_mib is not None and req.drafter != "none":
        draft_kv = req.draft_kv_mib
    return {"weights_mib": weights, "kv_mib": draft_kv, "total_mib": weights + draft_kv}


def match_preset(bpw: float, workload: str, exact: bool) -> str | None:
    """Closest starter preset at or just below bpw (within 0.25), or only an equal one when the user fixed the bit-rate."""
    names = ["small35", "agentic" if workload == "agentic" else "balanced46", "dense55", "hq65"]
    for name in reversed(names):
        gap = bpw - PRESETS[name].bpw
        if (abs(gap) < 0.005) if exact else (-1e-9 <= gap <= 0.25):
            return name
    return None


def plan_streaming(req: PlanRequest, avail_mib: float, fixed_target: float | None) -> dict:
    """Cold experts live in host RAM. The GPU keeps the non-expert weights, the hot expert bank and a cache for cold experts.

    --cpu-moe leaves the hot bank on the GPU, so its size is capped at HOT_BANK_MAX_SHARE of the expert arena.
    """
    m = req.model
    resident = m.trunk_params + m.head_params
    hot = HOT_EXPERT_BPW.get(m.source_format, HOT_EXPERT_BPW_DEFAULT)
    out = {}
    for rung in RESIDENT_RUNGS:
        resident_mib = resident * rung / 8 / MIB
        arena = avail_mib - resident_mib
        cap = max(0.0, HOT_BANK_MAX_SHARE * arena * MIB * 8 / (m.expert_params * hot))
        if fixed_target is None:
            frac, cold = min(req.hot_expert_frac, cap), COLD_EXPERT_BPW
            expert_bpw = frac * hot + (1 - frac) * cold
        else:
            expert_bpw = (fixed_target * m.core_params - rung * resident) / m.expert_params
            frac = min(cap, 1.0, max(0.0, (expert_bpw - COLD_EXPERT_BPW) / (hot - COLD_EXPERT_BPW)))
            cold = (expert_bpw - frac * hot) / (1 - frac) if frac < 1 else hot
        expert_mib = m.expert_params * expert_bpw / 8 / MIB
        hot_mib = m.expert_params * frac * hot / 8 / MIB
        cold_mib = max(0.0, expert_mib - hot_mib)
        cache = arena - hot_mib
        out = {
            "resident_bpw": rung, "resident_weights_mib": resident_mib, "expert_cache_arena_mib": arena, "hot_bank_gpu_mib": hot_mib,
            "cold_cache_mib": cache, "cold_experts_host_mib": cold_mib, "hot_expert_fraction": frac, "hot_expert_bpw": hot, "cold_expert_bpw": cold,
            "expert_avg_bpw": expert_bpw, "expert_total_mib": expert_mib, "average_bpw": (rung * resident + expert_bpw * m.expert_params) / m.core_params,
            "experts_on_gpu_fraction": max(0.0, min(1.0, frac + (1 - frac) * cache / cold_mib)) if cold_mib > 0 else 1.0,
        }
        if expert_bpw >= DENSE_MIN_BPW and arena >= max(1024.0, 0.20 * expert_mib):
            break
    return out


def run_plan(req: PlanRequest, explore: bool = True) -> dict:
    """Size one request. With explore, a refusal or tight fit also gets trade-offs that were each re-planned."""
    m, notes = req.model, Notes()
    kv_name = resolve_kv_format(req, notes)
    fmt = KV_FORMATS[kv_name]
    if req.kv_offload_factor and fmt.layout != "sjkvarn":
        notes.warn("TIERED_KV_UNSUPPORTED", "medium", "Tiered KV works only with SJ-KVaRN formats; the offload factor was ignored.")
        req = replace(req, kv_offload_factor=0.0)

    per_gpu = usable_vram_mib(req.vram_mib, req.headed)
    usable = per_gpu * req.gpu_count
    compute = compute_scratch_mib(req.vram_mib, req.users, req.ub) * req.gpu_count
    kv = kv_budget(req, fmt)
    draft = drafter_budget(req, kv)

    embd_total = m.embd_params * EMBD_BPW[req.embd_fmt] / 8 / MIB
    on_host = req.host_embd and not m.tied
    if req.host_embd and m.tied:
        notes.warn("HOST_EMBD_TIED", "medium", "The embedding is tied to the output head, so it has to stay on the GPU; --host-embd frees nothing here.")
    embd_gpu = 0.0 if on_host else embd_total
    if m.structural_bytes is None:
        structural = STRUCTURAL_FRAC * m.trunk_params * 2 / MIB
    else:
        structural = m.structural_bytes / MIB
    structural += m.router_params * 8.5 / 8 / MIB
    fixed = kv["total_mib"] + compute + draft["total_mib"] + embd_gpu + structural + HEADER_MIB
    avail = usable - fixed
    core = m.core_params
    max_bpw = avail * MIB * 8 / core
    useful_bpw = MAX_USEFUL_BPW if m.source_format not in HOT_EXPERT_BPW else min(MAX_USEFUL_BPW, m.source_core_bpw)
    off_gpu_file = m.host_table_params * 8.5 / 8 / MIB + m.mtp_params * 6.625 / 8 / MIB
    file_fixed = embd_total + structural + HEADER_MIB + off_gpu_file

    target, target_kind = req.bpw, "bpw" if req.bpw is not None else None
    if req.target_file_gib is not None:
        target, target_kind = (req.target_file_gib * 1024 - file_fixed) * MIB * 8 / core, "file"

    may_stream = m.is_moe and req.moe_mode != "resident"
    floor_bpw = MOE_RESIDENT_MIN_BPW if may_stream else DENSE_MIN_BPW
    status, reason, bpw, preset, stream = STATUS_OK, "", 0.0, None, None
    if target is not None and target < DENSE_MIN_BPW:
        status, reason = STATUS_OOM, f"The requested size works out to {target:.2f} bpw for the core weights. The lowest viable value is {DENSE_MIN_BPW:.1f}."
    elif req.moe_mode != "streaming" and avail > 0 and max_bpw >= floor_bpw and (target is None or target <= max_bpw + 1e-9):
        if target is None:
            bpw = math.floor(min(useful_bpw, max_bpw) * 100) / 100
            preset = match_preset(bpw, req.workload, exact=False)
            bpw = PRESETS[preset].bpw if preset else bpw
        else:
            bpw = target
            preset = match_preset(bpw, req.workload, exact=True) if target_kind == "bpw" else None
        if bpw < TIGHT_BPW or (target is not None and avail - bpw * core / 8 / MIB < TIGHT_SLACK_MIB):
            status = STATUS_TIGHT
    elif may_stream:
        stream = plan_streaming(req, avail, target)
        if stream["expert_cache_arena_mib"] <= 0:
            status = STATUS_OOM
            reason = (f"Even with all experts in host RAM, the resident weights need {stream['resident_weights_mib']:,.0f} MiB at {stream['resident_bpw']:.2f} bpw "
                      f"and only {max(0.0, avail):,.0f} MiB are left after KV cache, compute, drafter and embeddings.")
        elif stream["expert_avg_bpw"] < DENSE_MIN_BPW:
            status, reason = STATUS_OOM, f"The requested size leaves {stream['expert_avg_bpw']:.2f} bpw for the experts. The lowest viable value is {DENSE_MIN_BPW:.1f}."
        else:
            status, bpw = STATUS_MOE, math.floor(stream["average_bpw"] * 100 + 1e-6) / 100
    elif avail <= 0:
        status, reason = STATUS_OOM, f"KV cache, compute, drafter and embeddings need {fixed:,.0f} MiB, more than the {usable:,.0f} MiB of usable VRAM."
    elif target is not None:
        status, reason = STATUS_OOM, f"{target:.2f} bpw does not fit: the VRAM budget allows at most {max_bpw:.2f} bpw."
    else:
        status, reason = STATUS_OOM, f"Only {max_bpw:.2f} bpw would fit. Below {DENSE_MIN_BPW:.1f} bpw a fully GPU-resident model is not usable."

    if status == STATUS_OOM:
        notes.warn(STATUS_OOM, "high", reason)
    elif status == STATUS_TIGHT:
        notes.warn("TIGHT_FIT", "medium", f"Tight fit at {bpw:.2f} bpw. Check the quality with a scalar sketch before the full encode, or free VRAM with one of the suggestions.")
    spilled = stream is not None
    if req.drafter == "solospec" and spilled:
        notes.warn("SOLOSPEC_CPU_SPILLED_MOE", "high",
                   "Do NOT pair SoloSpec with CPU-spilled MoE. Decode is limited by streaming experts over PCIe, and LoRA self-drafting adds more "
                   "expert traffic without a net speedup. It can lower throughput. Use --drafter none or mtp.")
    if req.drafter == "solospec":
        notes.warn("SOLOSPEC_LAUNCH", "medium", "This tool has no verified launch flag for SoloSpec, so the serve command leaves it out. Follow the instructions shipped with the adapter.")
    if spilled and status != STATUS_OOM:
        if stream["experts_on_gpu_fraction"] < 0.10:
            notes.warn("SMALL_EXPERT_CACHE", "medium", f"The GPU holds only {stream['experts_on_gpu_fraction']:.0%} of the experts at a time, so expect many PCIe transfers.")
        need = stream["cold_experts_host_mib"] / 1024 + (embd_total / 1024 if on_host else 0)
        if req.host_ram_gib is None:
            notes.warn("HOST_RAM", "medium", f"The experts in host RAM need about {need:.1f} GiB of free memory. Pass --host-ram-gib to check it.")
        elif need > req.host_ram_gib - 4:
            notes.warn("HOST_RAM", "high", f"The experts in host RAM need about {need:.1f} GiB plus about 4 GiB for the system, but the machine has {req.host_ram_gib:g} GiB.")
    if req.gpu_count > 1:
        notes.warn("MULTI_GPU_SPLIT", "info", "The multi-GPU total assumes layers split evenly. Leave some slack, because whole layers are placed on one card or the other.")
    if req.moe_mode != "auto" and not m.is_moe:
        notes.warn("MOE_MODE_IGNORED", "info", "--moe-mode has no effect on a dense model.")
    if m.source_format == "q8_0":
        notes.warn("Q8_SOURCE", "medium", "Encoding from Q8_0 adds its rounding error to the result. Use Q8_0 to calibrate if VRAM is short, but encode from the BF16 file.")
    for n in m.notes:
        if n.startswith("WARNING: "):
            notes.warn("MODEL_SOURCE", "high", n[9:])

    core_gpu = stream["resident_weights_mib"] if spilled else bpw * core / 8 / MIB
    arena = stream["expert_cache_arena_mib"] if spilled and status != STATUS_OOM else 0.0
    peak = fixed + core_gpu + arena if status != STATUS_OOM else None
    cal_plan = plan_calibration(req)
    rec_cal = recommend_calibration(req, None if status == STATUS_OOM else bpw, spilled, status, cal_plan)
    result = {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "reason": reason,
        "model": {
            "name": m.name, "source": m.source, "source_format": m.source_format, "is_moe": m.is_moe,
            "params": {"total": m.total_params, "active": m.active_params, "core_trunk": m.trunk_params, "routed_experts": m.expert_params,
                       "embedding": m.embd_params, "output_head": m.head_params, "router": m.router_params, "mtp": m.mtp_params},
            "layers": {"global": m.n_global, "swa": m.n_swa, "recurrent": m.n_recurrent, "swa_window": m.swa_window},
            "head_dim": m.head_dim, "tied_embeddings": m.tied, "mla_width": m.mla_width,
            "experts": {"count": m.n_experts, "used": m.n_experts_used}, "notes": [n for n in m.notes if not n.startswith("WARNING: ")],
        },
        "hardware": {"vram_mib_per_gpu": req.vram_mib, "gpu_count": req.gpu_count, "headed": req.headed, "usable_mib_per_gpu": per_gpu, "usable_mib_total": usable},
        "runtime": {"ctx_per_user": req.ctx, "users": req.users, "ubatch": req.ub},
        "kv": {"requested": req.kv_format, "format": kv_name, "cli_flags": fmt.cli_flags, "runtime_supported": fmt.runtime_supported, **kv},
        "drafter": {"name": req.drafter, "description": DRAFTER_PROFILES[req.drafter].description, **draft},
        "budget": {
            "usable_mib": usable, "kv_mib": kv["total_mib"], "compute_mib": compute, "drafter_mib": draft["total_mib"], "embedding_gpu_mib": embd_gpu,
            "embedding_host_mib": embd_total if on_host else 0.0, "structural_mib": structural, "header_mib": HEADER_MIB,
            "available_for_core_weights_mib": avail, "max_core_bpw": max(0.0, max_bpw), "core_weights_gpu_mib": core_gpu, "output_head_mib_in_core": m.head_params * bpw / 8 / MIB,
            "expert_cache_arena_mib": arena, "planned_peak_mib": peak, "slack_mib": None if peak is None else usable - peak,
        },
        "recommendation": None if status == STATUS_OOM else {
            "mode": "moe_expert_streaming" if spilled else "full_gpu_resident",
            "preset": preset, "bpw": bpw, "embd_fmt": req.embd_fmt, "host_embd": on_host,
            "file_size_gib": (file_fixed + bpw * core / 8 / MIB) / 1024,
            "target_bytes": int(req.target_file_gib * GIB) if target_kind == "file" else None,
        },
        "moe": stream,
        "calibration": cal_plan,
        "calibration_methods": CALIBRATION_METHODS,
        "recommended_calibration": rec_cal,
        "commands": [],
        "warnings": notes.warnings,
        "suggestions": [],
    }
    if status != STATUS_OOM:
        result["commands"] = build_commands(req, result)
    if explore and status in (STATUS_OOM, STATUS_TIGHT):
        result["suggestions"] = suggest(req, result)
    return result


def suggest(req: PlanRequest, base: dict) -> list[dict]:
    """Concrete trade-offs, each re-planned so the reader sees what it buys."""
    options: list[tuple[str, str, PlanRequest]] = []
    target = {"bpw": None, "target_file_gib": None}
    if req.bpw is not None or req.target_file_gib is not None:
        options.append(("Let the calculator pick the bit-rate", "drop --bpw / --target-file-gib", replace(req, **target)))
    for ctx in (131072, 65536, 32768, 16384):
        if ctx < req.ctx:
            options.append((f"Reduce context to {ctx // 1024}K per user", f"--ctx {ctx // 1024}k", replace(req, ctx=ctx)))
    if req.users > 1:
        options.append(("Serve one user", "--users 1", replace(req, users=1)))
    if KV_FORMATS[base["kv"]["format"]].layout == "plain" and base["kv"]["requested"] == base["kv"]["format"]:
        options.append(("Switch the KV cache to SJ-KVaRN 4/4", "--kv-format sjkvarn44", replace(req, kv_format="sjkvarn44")))
    elif req.kv_format == "sjkvarn54":
        options.append(("Switch the KV cache to SJ-KVaRN 4/4", "--kv-format sjkvarn44", replace(req, kv_format="sjkvarn44")))
    if base["kv"]["global_sealed_mib"] > 0 and not req.kv_offload_factor:
        options.append(("Keep half of the sealed KV cache in host RAM (slower at long context)", "--tiered-kv", replace(req, kv_offload_factor=0.5)))
    if not req.host_embd and not req.model.tied:
        options.append(("Keep the token embedding in host RAM", "--host-embd", replace(req, host_embd=True)))
    if req.drafter != "none":
        options.append(("Drop the drafter", "--drafter none", replace(req, drafter="none")))
    if req.drafter == "dflash2":
        options.append(("Use a smaller drafter", "--drafter mtp", replace(req, drafter="mtp")))
    if req.headed:
        options.append(("Run without a display on this GPU", "--headless", replace(req, headed=False)))
    options.append(("Add one more GPU of the same size", f"--gpu-count {req.gpu_count + 1}", replace(req, gpu_count=req.gpu_count + 1)))

    if base["status"] == STATUS_TIGHT and req.model.is_moe:
        options.append(("Stream cold experts from host RAM for a higher bit-rate (slower decode)", "--moe-mode streaming", replace(req, moe_mode="streaming")))
    elif req.moe_mode == "resident" and req.model.is_moe:
        options.append(("Stream cold experts from host RAM", "--moe-mode auto", replace(req, moe_mode="auto")))

    old = base["budget"]["available_for_core_weights_mib"]

    def entry(action: str, flags: str, new: PlanRequest) -> dict:
        r = run_plan(new, explore=False)
        return {"action": action, "flags": flags, "freed_mib": r["budget"]["available_for_core_weights_mib"] - old, "resulting_status": r["status"],
                "resulting_bpw": r["recommendation"]["bpw"] if r["recommendation"] else None}

    out = [e for e in (entry(*o) for o in options) if e["freed_mib"] > 1 or e["resulting_status"] != base["status"] or e["resulting_bpw"] is not None]
    solved = [e for e in out if e["resulting_status"] != STATUS_OOM]
    if base["status"] == STATUS_OOM and all(e["flags"].startswith("--gpu-count") for e in solved):
        combo = replace(req, host_embd=True, drafter="none", kv_format="sjkvarn44", users=1, ctx=min(req.ctx, 32768), bpw=None, target_file_gib=None)
        e = entry("Combine the software changes: shorter context, one user, SJ-KVaRN 4/4, no drafter, embedding in host RAM, automatic size",
                  f"--ctx {combo.ctx} --users 1 --kv-format sjkvarn44 --drafter none --host-embd", combo)
        if e["resulting_status"] != STATUS_OOM:
            out.append(e)
    # Context steps that still do not fit are noise once a smaller step does
    ctx_ok = any(e["flags"].startswith("--ctx") for e in out if e["resulting_status"] != STATUS_OOM)
    return [e for e in out if not (ctx_ok and e["flags"].startswith("--ctx") and e["resulting_status"] == STATUS_OOM)]


# ---------------------------------------------------------------------------------------------------------------------
# Calibration choice and commands
# ---------------------------------------------------------------------------------------------------------------------

def plan_calibration(req: PlanRequest) -> dict:
    """Pack or custom text, and whether to calibrate from BF16 or from a Q8_0 copy on the encoding hardware."""
    m = req.model
    size_tag = "4m" if m.is_moe else "1m"
    tokens, tier, yaqa_tokens = CAL_SIZES[size_tag]
    pack = cal_pack_info(req.cal) if req.cal else None
    if pack:
        tokens, tier, yaqa_tokens = pack["tokens"], pack["cal_tier"], pack["yaqa_tokens"]
    vram = (req.encode_vram_mib or 24576) * req.encode_gpu_count / 1024
    rest = m.total_params - m.core_params
    src_gib = (m.core_params * m.source_core_bpw + rest * max(8.5, SOURCE_BPW[m.source_format])) / 8 / GIB
    q8_gib = m.total_params * 8.5 / 8 / GIB
    room = 4.0 * req.encode_gpu_count  # context and Hessian buffers
    use_q8 = False
    if src_gib + room <= vram:
        advice = f"The {m.source_format.upper()} source (~{src_gib:.0f} GiB) fits the {vram:.0f} GiB of encoding VRAM. Calibrate from it directly."
    elif m.source_format == "bf16" and q8_gib + room <= vram:
        use_q8 = True
        advice = (f"The BF16 source (~{src_gib:.0f} GiB) does not fit {vram:.0f} GiB, but a Q8_0 copy (~{q8_gib:.0f} GiB) does. "
                  "Calibrate from Q8_0, encode from BF16 and pass --allow-cross-precision-cal.")
    else:
        what = f"Neither the BF16 source (~{src_gib:.0f} GiB) nor a Q8_0 copy (~{q8_gib:.0f} GiB) fits" if m.source_format == "bf16" else f"The source (~{src_gib:.0f} GiB) does not fit"
        smallest = min(src_gib, q8_gib) if m.source_format == "bf16" else src_gib
        advice = (f"{what} {vram:.0f} GiB. Use GPUs with at least {smallest + 4:.0f} GiB in total "
                  "for this one step and reuse the .ampcal file for every encode. ")
        advice += "Routed experts must be in VRAM during calibration." if m.is_moe else "Layers in host RAM also work, but much more slowly."
    custom = req.calib_file is not None
    if custom:
        preset, lang, mix, pack_file, alt_file = None, None, None, req.calib_file, None
    elif pack:
        preset, lang, mix = pack["preset"], pack["language"], pack["mix"]
        pack_file = f"{req.cal_pack_dir.rstrip('/')}/{pack['rel_path']}"
        alt_file = pack["alt_file"]
    else:
        preset, lang, mix, pack_file, alt_file = None, "English (default built-in / custom -f)", EN_MIX, None, None
    return {
        "preset": preset, "calib_file": req.calib_file, "language": lang,
        "tokens": tokens, "cal_tier": tier, "yaqa_tokens": yaqa_tokens, "mix": mix,
        "pack_file": pack_file,
        "alt_file": alt_file, "calibrate_from_q8_0": use_q8, "hardware_advice": advice,
        "prebuilt_maps": CAL_MAPS_REPO, "custom_mix_guidance": CUSTOM_MIX_GUIDANCE,
    }


def recommend_calibration(req: PlanRequest, bpw: float | None, spilled: bool, status: str, cal: dict) -> dict:
    """Tailored calibration-method recommendation based on model size, MoE routing, target bit-rate, and calibration hardware."""
    m = req.model
    params_b = m.total_params / 1e9
    if params_b <= 16.0 and not m.is_moe:
        tier = CALIBRATION_STARTER_PROFILES[0]
    elif params_b <= 45.0:
        tier = CALIBRATION_STARTER_PROFILES[1]
    else:
        tier = CALIBRATION_STARTER_PROFILES[2]

    use_4m = cal["tokens"] >= 4000000 or m.is_moe
    hess_id = "full_hessian_4m" if use_4m else "full_hessian_1m"
    if m.is_moe:
        hess_why = (f"MoE model ({m.n_experts} experts): use 4M tokens (--cal-tier moe4m; llama-amp-quantize auto-defaults "
                    "routed MoE to moe4m = 4M cal / 1M YAQA unless --cal-tier, --cal-tokens, or --yaqa-tokens is passed) "
                    "so rare routed experts get stable routing counts and input covariance. 1M can under-sample cold experts.")
    else:
        hess_why = (f"Dense model ({params_b:.1f}B): 1M tokens (--cal-tier standard) is the standard default for full input "
                    "Hessians; move to 4M only for flagship long-budget runs.")

    tight_bits = spilled or (bpw is not None and bpw <= 5.0)
    yaqa_priority = "high" if tight_bits else "recommended"
    if tight_bits:
        yaqa_why = ("High impact here (tight 2-5 bit quant or MoE split): adding two-sided output curvature (--yaqa) "
                    "gives the largest quality gain by protecting weights that shift output logits most.")
    else:
        yaqa_why = ("Recommended for release-eligible quality (--yaqa); smaller marginal gain above 5.0 bpw than at tight bit-rates, "
                    "so you can skip it during --draft-encode scouting.")

    scout_first = status in (STATUS_TIGHT, STATUS_OOM) or m.is_moe
    pipeline = (["stage1_diag_probes"] if scout_first else []) + [hess_id, "yaqa_two_sided", "kl_polish"]
    polish_why = ("Always score the unpolished encode first on held-out text, then run KL polish (--guard-text, --guard-val-kl) "
                  "on a copy and keep it only if held-out KLD improves.")
    return {
        "model_class": tier["model_class"],
        "recommended_pipeline": pipeline,
        "scout_stage1_first": scout_first,
        "hessian_method": hess_id,
        "hessian_tokens": cal["tokens"],
        "hessian_rationale": hess_why,
        "yaqa_priority": yaqa_priority,
        "yaqa_rationale": yaqa_why,
        "kl_polish_guidance": polish_why,
        "hardware_recommendation": tier["typical_cal_hardware"],
        "hardware_advice": cal["hardware_advice"],
        "starting_recipe": tier["starting_recipe"],
        "prebuilt_maps_first": f"Check {CAL_MAPS_REPO} first so you can skip Stage 1 if a clean map is already published.",
        "starter_recommendations": CALIBRATION_STARTER_PROFILES,
    }


def shell(*args) -> str:
    """Join a command line. A leading ~ stays unquoted so the shell expands it."""
    def quote(s: str) -> str:
        return s if re.fullmatch(r"~?[\w@%+=:,./-]+", s, re.ASCII) else shlex.quote(s)
    return " ".join(quote(str(a)) for a in args)


def build_commands(req: PlanRequest, plan: dict) -> list[dict]:
    rec, cal, stream = plan["recommendation"], plan["calibration"], plan["moe"]
    src, out = req.model_path or f"model-{req.model.source_format}.gguf", req.out_path
    stem = out[:-5] if out.endswith(".gguf") else out
    ampcal, work, unpolished, trial = f"{stem}.ampcal", f"{stem}.work", f"{stem}-unpolished.gguf", f"{stem}-polish-trial.gguf"
    text = cal["pack_file"]
    f_arg = ["-f", text] if text else []
    calib_arg = ["--calib", text] if text else []
    cal_src = req.q8_model_path if cal["calibrate_from_q8_0"] else src
    cross = ["--allow-cross-precision-cal"] if cal["calibrate_from_q8_0"] else []
    agentic = ["--agentic-weight"] if req.workload == "agentic" else []
    encode_vram = (req.encode_vram_mib or 24576) / 1024
    polish_cap = f"{max(4.0, min(20.0, encode_vram - 4)):.1f}"
    gpus = ["--gpus", ",".join(str(i) for i in range(req.encode_gpu_count))] if req.encode_gpu_count > 1 else []

    if rec["preset"]:
        size = ["--preset", rec["preset"]]
    elif rec["target_bytes"]:
        size = ["--target-bytes", rec["target_bytes"]]
    else:
        size = ["--bpw", f"{math.floor(rec['bpw'] * 100 + 1e-6) / 100:.2f}"]
    recipe = [*size, "--embd-fmt", rec["embd_fmt"]]
    if rec["host_embd"]:
        recipe.append("--host-embd")
    if stream:
        recipe.append("--expert-cache-target")
    quant = ["llama-amp-quantize", "-m", src, "--cal", ampcal]
    yaqa = ["--yaqa", "--yaqa-tokens", cal["yaqa_tokens"]]
    stages = []

    def stage(sid: str, title: str, commands: list[str], note: str = "", optional: bool = False, alternative: tuple[str, str] | None = None) -> None:
        alt = {"when": alternative[0], "command": alternative[1]} if alternative else None
        stages.append({"id": sid, "title": title, "optional": optional, "commands": commands, "note": note, "alternative": alt})

    stage("stage0_sketch", "Optional: test the recipe in minutes", [
        shell("llama-amp-cal", "-m", cal_src, "-o", f"{stem}-stage1.ampcal", "--coarse-cal", *f_arg),
        shell("llama-amp-quantize", "-m", src, "--cal", f"{stem}-stage1.ampcal", *recipe, *cross, "--scalar-sketch", "--no-yaqa", "-o", f"{stem}-sketch.gguf"),
    ], "The sketch is a draft in fast k-quant formats. Use it to compare recipes, not to ship.", optional=True)

    if req.calib_file:
        main_cal = shell("llama-amp-cal", "-m", cal_src, "-f", req.calib_file, "--cal-tier", cal["cal_tier"], *agentic, "-o", ampcal)
        fallback = None
        cal_note_extra = ""
    elif cal["preset"]:
        main_cal = shell("llama-amp-cal", "-m", cal_src, "--cal-preset", cal["preset"], "--cal-pack-dir", req.cal_pack_dir, *agentic, "-o", ampcal)
        fallback = ("your build has no --cal-preset", shell("llama-amp-cal", "-m", cal_src, "-f", text, "--cal-tier", cal["cal_tier"], *agentic, "-o", ampcal))
        cal_note_extra = ""
    else:
        main_cal = shell("llama-amp-cal", "-m", cal_src, "--cal-tier", cal["cal_tier"], *agentic, "-o", ampcal)
        fallback = ("using your own English calibration text", shell("llama-amp-cal", "-m", cal_src, "-f", "calib.txt", "--cal-tier", cal["cal_tier"], *agentic, "-o", ampcal))
        cal_note_extra = " For English-centric release builds, pass -f <calib.txt> directly (there is no en-1m/en-4m --cal-preset)."
    stage("stage1_calibrate", "Stage 1: calibrate once per model", [main_cal],
          f"{cal['hardware_advice']}{cal_note_extra} Check {CAL_MAPS_REPO} for a ready-made map first. Checkpoints are on by default: run the same command again to resume.",
          alternative=fallback)

    stage("stage2_plan", "Stage 2: check the exact plan and size", [shell(*quant, *recipe, *cross, "--dry-run", "--dump-plan", f"{stem}.plan.txt")],
          "The dry run prints the exact output size. Trust it over this calculator's estimate.")

    draft_common = [*recipe, *cross, *f_arg, "--quality", "standard"]
    encode = shell(*quant, *draft_common, *yaqa, "--no-kl-polish", "--draft-encode", *gpus, "--work-dir", work, "--keep-work", "-o", unpolished)
    encode_note = "Uses about 0.5-4 GiB of VRAM per card. --keep-work keeps the encoded shards for the release pass."
    if gpus:
        encode_note += " --gpus starts one worker per card. If your build has no --gpus, leave it out to encode on one card."
    if req.encode_machines == 1:
        stage("stage2_encode", "Stage 2: encode the unpolished draft", [encode], encode_note)
    else:
        workers = req.encode_machines * req.encode_gpu_count
        factors = f"{stem}.ampyaqa"
        cmds = [shell(*quant, *draft_common, "--yaqa-tokens", cal["yaqa_tokens"], "--yaqa-only", factors, "--work-dir", work)]
        yaqa = ["--yaqa-file", factors, "--yaqa"]
        for r in range(workers):
            cmds.append(f"CUDA_VISIBLE_DEVICES={r % req.encode_gpu_count} " + shell(
                *quant, *draft_common, *yaqa, "--no-kl-polish", "--draft-encode", "--work-dir", f"{work}-{r}", "--shard-worker", workers, r, "-o", unpolished))
        cmds.append(shell(*quant, *draft_common, *yaqa, "--no-kl-polish", "--draft-encode", "--work-dir", work, "--keep-work", "-o", unpolished))
        stage("stage2_encode", f"Stage 2: encode the unpolished draft with {workers} workers on {req.encode_machines} machines", cmds,
              f"Run the first command once and copy {ampcal} and {factors} to every machine. Run one --shard-worker command per GPU. "
              f"Then copy the contents of every {work}-N directory into {work} and run the last command to assemble the file.")

    base_kld = f"{stem}-base.kld"

    def score(path: str) -> str:
        return shell("llama-perplexity", "-m", path, "-f", "eval.txt", "--kl-divergence-base", base_kld, "--kl-divergence")

    stage("stage2b_score_unpolished", "Stage 2b: score the unpolished file first", [
        shell("llama-perplexity", "-m", src, "-f", "eval.txt", "--kl-divergence-base", base_kld), score(unpolished),
    ], "eval.txt must not overlap the calibration, polish or guard text. Without this score you cannot tell whether polish helped.")

    stage("stage3_polish_trial", "Stage 3: KL polish a copy and score it", [
        shell("cp", unpolished, trial),
        shell("llama-kl-polish", "--teacher", src, "--student", trial, *calib_arg, "--guard-text", "guard.txt", "--guard-val-kl",
              "--deep-frac", "0.15", "--steps", 96, "--train-tokens", 196608, "--vram-cap-gib", polish_cap),
        score(trial),
    ], "llama-kl-polish edits the student file in place, so it works on a copy. Add --calib-chat chat.txt for chat or tool-call traces. "
       "Continue only if the held-out KLD improves. This copy stays marked as a draft.")

    stage("stage3_release", "Stage 3: release pass and verification", [
        shell(*quant, *draft_common, *yaqa, "--kl-polish", "--guard-text", "guard.txt", "--polish-guard-kl", "--polish-deep-frac", "0.15",
              "--polish-vram-cap-gib", polish_cap, "--manifest-out", f"{stem}.manifest.json", *gpus, "--work-dir", work, "-o", out),
        shell("llama-amp-quantize", "--check-release", out), score(out),
    ], "A file made with --draft-encode can never pass --check-release, even after polishing. This pass reuses the finished shards and YAQA factors in the work dir, "
       "so it mostly repeats the polish.")

    kv_name = plan["kv"]["format"]
    supported = KV_FORMATS[kv_name].runtime_supported
    serve_kv = KV_FORMATS[kv_name if supported else "sjkvarn44"].cli_flags
    serve = ["llama-server", "-m", out, "-ngl", 99, "-c", req.ctx * req.users, "-np", req.users]
    if req.ub_explicit:
        serve += ["-ub", req.ub]
    serve += serve_kv.split()
    if req.kv_offload_factor:
        serve += ["--kv-tier", "on"]
    if rec["host_embd"]:
        serve.append("--embd-host")
    if stream:
        serve += ["--cpu-moe", "--moe-cache-mib", int(stream["cold_cache_mib"])]
    serve += DRAFTER_PROFILES[req.drafter].cli_flags.split()
    stage("stage4_fit_check", "Verify the fit on the target GPU", [
        shell(*serve), "nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv -l 1",
    ], f"Fill the context to {req.ctx:,} tokens per user. Leave -ub unset so the dynamic micro-batch ladder stays active. Peak memory must stay at or below {plan['hardware']['usable_mib_per_gpu']:,} MiB per GPU.",
          alternative=None if supported else (f"your runtime supports {kv_name}", shell(*serve).replace(serve_kv, KV_FORMATS[kv_name].cli_flags)))
    return stages


# ---------------------------------------------------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------------------------------------------------

def rounded(v):
    if isinstance(v, float):
        return round(v, 4)
    if isinstance(v, dict):
        return {k: rounded(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [rounded(x) for x in v]
    return v


def render_table(p: dict) -> str:
    m, hw, b, kv, rec = p["model"], p["hardware"], p["budget"], p["kv"], p["recommendation"]
    lines = [f"AmpInteger+ plan: {p['status']}"]
    if p["reason"]:
        lines.append(f"  {p['reason']}")

    def row(label: str, value: str) -> None:
        lines.append(f"  {label:<30}{value}")

    def mib(label: str, value: float) -> None:
        row(label, f"{value:>10,.0f} MiB")

    active = f", {m['params']['active'] / 1e9:.1f}B active" if m["is_moe"] else ""
    lines += ["", "Model"]
    row("name", f"{m['name']} ({m['params']['total'] / 1e9:.1f}B parameters{active})")
    lay = m["layers"]
    row("layers", f"{lay['global']} global, {lay['swa']} sliding-window, {lay['recurrent']} recurrent")
    row("context", f"{p['runtime']['ctx_per_user']:,} tokens x {p['runtime']['users']} user(s), KV {kv['format']}")
    lines += ["", f"VRAM budget ({hw['gpu_count']} x {hw['vram_mib_per_gpu']:,} MiB, {'headed' if hw['headed'] else 'headless'})"]
    mib("usable", b["usable_mib"])
    mib("- KV cache", b["kv_mib"])
    mib("- compute scratch", b["compute_mib"])
    mib(f"- drafter ({p['drafter']['name']})", b["drafter_mib"])
    mib("- token embedding", b["embedding_gpu_mib"])
    mib("- norms, routers, header", b["structural_mib"] + b["header_mib"])
    mib("= left for core weights", b["available_for_core_weights_mib"])
    if rec:
        lines += ["", "Recommendation"]
        row("size", f"--preset {rec['preset']} ({rec['bpw']:.2f} bpw)" if rec["preset"] else f"{rec['bpw']:.2f} bpw")
        row("file size", f"~{rec['file_size_gib']:.1f} GiB")
        mib("planned peak VRAM", b["planned_peak_mib"])
        if p["moe"]:
            s = p["moe"]
            row("mode", "experts in host RAM, streamed through a GPU cache")
            row("resident weights", f"{s['resident_weights_mib']:,.0f} MiB at {s['resident_bpw']:.2f} bpw")
            row("expert arena on the GPU", f"{s['expert_cache_arena_mib']:,.0f} MiB: hot bank {s['hot_bank_gpu_mib']:,.0f} + cache {s['cold_cache_mib']:,.0f} ({s['experts_on_gpu_fraction']:.0%} of the experts)")
            row("experts in host RAM", f"{s['cold_experts_host_mib'] / 1024:,.1f} GiB")
            row("expert split", f"hottest {s['hot_expert_fraction']:.0%} at {s['hot_expert_bpw']:.2f} bpw, the rest at {s['cold_expert_bpw']:.2f} bpw")
    rc = p["recommended_calibration"]
    lines += ["", "Calibration method recommendation"]
    row("model class", rc["model_class"])
    row("recommended stages", " -> ".join(rc["recommended_pipeline"]))
    row("input Hessians", rc["hessian_rationale"])
    row("output curvature (.ampyaqa)", f"[{rc['yaqa_priority']}] {rc['yaqa_rationale']}")
    row("KL quality polish", rc["kl_polish_guidance"])
    row("calibration hardware", rc["hardware_recommendation"])
    row("your hardware check", rc["hardware_advice"])
    lines += ["", "Calibration method trade-offs"]
    for cm in p["calibration_methods"]:
        lines.append(f"  {cm['name']:<38}{cm['typical_map_size']:<16}{cm['quality_role']}")
    shown = [w for w in p["warnings"] if w["code"] != STATUS_OOM]  # the refusal reason is already on top
    if shown:
        lines += ["", "Warnings"] + [f"  [{w['severity']}] {w['message']}" for w in shown]
    if p["suggestions"]:
        lines += ["", "Options (each one re-planned)"]
        for s in p["suggestions"]:
            got = f"{s['resulting_bpw']:.2f} bpw" if s["resulting_bpw"] is not None else "does not fit"
            lines.append(f"  {s['flags']:<34}{s['resulting_status']}, {got}: {s['action']}")
    if p["commands"]:
        lines += ["", "Commands"]
        for s in p["commands"]:
            lines += ["", f"# {s['title']}"] + ([f"# {s['note']}"] if s["note"] else []) + s["commands"]
            if s["alternative"]:
                lines += [f"# If {s['alternative']['when']}:", s["alternative"]["command"]]
    if m["notes"]:
        lines += ["", "Notes"] + [f"  {n}" for n in m["notes"]]
    return "\n".join(lines)


def list_tables(a: argparse.Namespace) -> dict:
    out = {}
    if a.list_presets:
        out["presets"] = {k: {"bpw": v.bpw, "description": v.description} for k, v in PRESETS.items()}
        out["model_profiles"] = {k: {"total_params_b": round(spec_from_config(v, k, k).total_params / 1e9, 1)} for k, v in MODEL_PROFILES.items()}
    if a.list_kv_formats:
        out["kv_formats"] = {k: {"k_bits": v.k_bits, "v_bits": v.v_bits, "cli_flags": v.cli_flags, "runtime_supported": v.runtime_supported,
                                 "description": v.description} for k, v in KV_FORMATS.items()}
    if a.list_drafters:
        out["drafters"] = {k: {"weights_mib": v.weights_mib, "range_mib": list(v.range_mib), "draft_kv_target_layers": v.kv_layers,
                               "description": v.description} for k, v in DRAFTER_PROFILES.items()}
    if a.list_cal_packs:
        out["cal_packs"] = {p["preset"]: {k: v for k, v in p.items() if k != "preset"} for p in all_cal_packs()}
        out["custom_mix_guidance"] = CUSTOM_MIX_GUIDANCE
        out["prebuilt_maps"] = CAL_MAPS_REPO
    if a.list_cal_methods:
        out["calibration_methods"] = CALIBRATION_METHODS
        out["starter_recommendations"] = CALIBRATION_STARTER_PROFILES
    return out


def render_lists(tables: dict) -> str:
    lines = []
    for title, body in tables.items():
        lines.append(f"{title}:")
        if isinstance(body, dict):
            for name, row in body.items():
                lines.append(f"  {name}: " + ", ".join(f"{k}={v}" for k, v in row.items() if v is not None))
        elif isinstance(body, list) and body and isinstance(body[0], dict):
            for row in body:
                head = row.get("name") or row.get("model_class") or row.get("id") or ""
                rest = ", ".join(f"{k}={v}" for k, v in row.items() if k not in ("name", "model_class", "id") and v is not None)
                lines.append(f"  {head}: {rest}")
        else:
            lines += [f"  {x}" for x in (body if isinstance(body, list) else [body])]
        lines.append("")
    return "\n".join(lines).rstrip()


# ---------------------------------------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    def pos_int(s: str) -> int:
        v = int(s)
        if v < 1:
            raise argparse.ArgumentTypeError("must be 1 or more")
        return v

    def nonneg_int(s: str) -> int:
        v = int(s)
        if v < 0:
            raise argparse.ArgumentTypeError("must not be negative")
        return v

    def number(lo: float, hi: float):
        def conv(s: str) -> float:
            v = float(s)
            if not lo <= v <= hi:
                raise argparse.ArgumentTypeError(f"must be between {lo:g} and {hi:g}")
            return v
        return conv

    p = argparse.ArgumentParser(description="Size an AmpInteger+ encode for a target GPU and print the commands to run.", allow_abbrev=False)
    g = p.add_argument_group("mode")
    g.add_argument("--interactive", action="store_true", help="guided interview; press Enter to accept a default")
    g.add_argument("--json", action="store_true", help="machine-readable output")
    g.add_argument("--list-presets", action="store_true", help="starter presets and built-in model profiles")
    g.add_argument("--list-kv-formats", action="store_true")
    g.add_argument("--list-cal-packs", action="store_true", help="calibration packs and custom mix guidance")
    g.add_argument("--list-cal-methods", action="store_true", help="calibration method trade-offs and starter recommendations")
    g.add_argument("--list-drafters", action="store_true")

    g = p.add_argument_group("model")
    x = g.add_mutually_exclusive_group()
    x.add_argument("--inspect-gguf", metavar="FILE", help="read exact shapes from a GGUF header")
    x.add_argument("--inspect-config", metavar="JSON", help="estimate shapes from a Hugging Face config.json")
    x.add_argument("--profile", choices=list(MODEL_PROFILES), help="built-in reference shape")
    big = number(0.001, 100000)
    g.add_argument("--total-params-b", type=big, metavar="B", help="total parameters in billions")
    g.add_argument("--active-params-b", type=big, metavar="B", help="active parameters per token in billions (MoE)")
    g.add_argument("--n-layers", type=pos_int)
    g.add_argument("--n-global-layers", type=nonneg_int, help="full-attention layers")
    g.add_argument("--n-swa-layers", type=nonneg_int, help="sliding-window layers")
    g.add_argument("--n-recurrent-layers", type=nonneg_int)
    g.add_argument("--swa-window", type=pos_int)
    g.add_argument("--n-embd", type=pos_int)
    g.add_argument("--n-head-kv", type=pos_int)
    g.add_argument("--head-dim", type=pos_int)
    g.add_argument("--vocab-size", type=pos_int)
    g.add_argument("--n-experts", type=pos_int)
    g.add_argument("--n-experts-used", type=pos_int)
    g.add_argument("--tied-embeddings", action="store_true", default=None)
    g.add_argument("--untied-embeddings", dest="tied_embeddings", action="store_false")
    g.add_argument("--kv-lora-rank", type=nonneg_int, help="MLA latent width (0 = not MLA)")
    g.add_argument("--rope-dim", type=nonneg_int, help="MLA rope part per token (default: 64)")
    g.add_argument("--source-format", choices=list(SOURCE_BPW), help="precision of the source GGUF")

    g = p.add_argument_group("target GPU")
    g.add_argument("--vram", default="24g", help="VRAM per GPU, for example 24g (default) or 12288m")
    x = g.add_mutually_exclusive_group()
    x.add_argument("--headed", dest="headed", action="store_true", default=True, help="a display uses this GPU (default)")
    x.add_argument("--headless", dest="headed", action="store_false")
    g.add_argument("--gpu-count", type=pos_int, default=1)
    g.add_argument("--host-ram-gib", type=number(1, 65536))

    g = p.add_argument_group("use")
    g.add_argument("--ctx", default="256k", help="context per user (default: 256k)")
    g.add_argument("--users", type=pos_int, default=1)
    g.add_argument("--ub", type=pos_int, default=None, help="planning micro-batch size (default: 512; omitted from serve command unless set so dynamic ub stays on)")
    g.add_argument("--kv-format", choices=list(KV_FORMATS), default="sjkvarn44")
    g.add_argument("--kv-offload-factor", type=number(0, 0.95), default=0.0, help="share of the sealed KV cache kept in host RAM")
    g.add_argument("--tiered-kv", action="store_true", help="same as --kv-offload-factor 0.5")
    g.add_argument("--drafter", choices=list(DRAFTER_PROFILES), default="none")
    g.add_argument("--draft-weights-mib", type=number(0, 1e6), help="measured drafter size, replaces the estimate")
    g.add_argument("--draft-kv-mib", type=number(0, 1e6), help="measured draft KV size, replaces the estimate")
    g.add_argument("--workload", choices=["general", "agentic"], default="general")

    g = p.add_argument_group("size")
    x = g.add_mutually_exclusive_group()
    # The second spelling is an alias of this tool only. llama-amp-quantize accepts just --bpw, so it is never printed as one searchable word.
    x.add_argument("--bpw", "--target" + "-bpw", dest="bpw", type=number(1, 16), help="fix the average bits per weight instead of filling the VRAM")
    x.add_argument("--target-file-gib", type=number(0.05, 100000), help="fix the output file size")
    g.add_argument("--embd-fmt", choices=list(EMBD_BPW), default="q8_0")
    g.add_argument("--host-embd", action="store_true", help="keep token_embd.weight in host RAM")
    g.add_argument("--moe-mode", choices=["auto", "resident", "streaming"], default="auto", help="keep all experts in VRAM, or stream them from host RAM (default: auto)")
    g.add_argument("--hot-expert-frac", type=number(0, 1), default=0.25, help="share of experts in the higher-precision tier when streaming (default: 0.25)")

    g = p.add_argument_group("calibration and encoding")
    g.add_argument("--cal-preset", metavar="LANG-1m|4m", help="non-English multilingual calibration pack (omit for English, or pass --calib-file)")
    g.add_argument("--cal-pack-dir", default=os.environ.get("AMP_CAL_PACK_DIR") or DEFAULT_PACK_DIR)
    g.add_argument("--calib-file", help="your own calibration text instead of a pack")
    g.add_argument("--encode-vram", help="VRAM per encoding GPU (default: 24g)")
    g.add_argument("--encode-gpu-count", type=pos_int, default=1)
    g.add_argument("--encode-machines", type=pos_int, default=1)
    g.add_argument("--model-path", help="source GGUF path used in the commands")
    g.add_argument("--q8-model-path", default="model-q8_0.gguf", help="Q8_0 copy used for calibration when BF16 does not fit")
    g.add_argument("--out-path", default="model-ampint.gguf")
    return p


def request_from_args(a: argparse.Namespace) -> PlanRequest:
    if a.encode_gpu_count > 64 or a.encode_machines > 64 or a.gpu_count > 64 or a.users > 1024:
        raise PlanError("limits: 64 GPUs, 64 machines, 1024 users")
    if a.cal_preset:
        cal_pack_info(a.cal_preset)
        if a.calib_file and not a.interactive:
            raise PlanError("choose either --cal-preset or --calib-file")
    offload = a.kv_offload_factor or (0.5 if a.tiered_kv else 0.0)
    return PlanRequest(
        model=load_model(a), vram_mib=parse_vram_mib(a.vram), headed=a.headed, gpu_count=a.gpu_count, ctx=parse_tokens(a.ctx), users=a.users,
        ub=a.ub if a.ub is not None else 512, ub_explicit=a.ub is not None,
        kv_format=a.kv_format, kv_offload_factor=offload, drafter=a.drafter, draft_weights_mib=a.draft_weights_mib, draft_kv_mib=a.draft_kv_mib,
        embd_fmt=a.embd_fmt, host_embd=a.host_embd, bpw=a.bpw, target_file_gib=a.target_file_gib, workload=a.workload,
        hot_expert_frac=a.hot_expert_frac, moe_mode=a.moe_mode, host_ram_gib=a.host_ram_gib, cal=a.cal_preset, calib_file=a.calib_file, cal_pack_dir=a.cal_pack_dir,
        encode_vram_mib=parse_vram_mib(a.encode_vram) if a.encode_vram else None, encode_gpu_count=a.encode_gpu_count, encode_machines=a.encode_machines,
        model_path=a.model_path or a.inspect_gguf, q8_model_path=a.q8_model_path, out_path=a.out_path)


def interview(a: argparse.Namespace, parser: argparse.ArgumentParser) -> argparse.Namespace:
    """Ask in plain English, then parse the answers as normal flags so both paths share one set of checks."""
    say = sys.stderr if a.json else sys.stdout

    def ask(question: str, default: str) -> str:
        print(f"{question} [{default}]: ", end="", file=say, flush=True)
        line = sys.stdin.readline()
        if not line:
            raise PlanError("input ended before the interview was finished")
        return line.strip() or default

    def choose(question: str, options: list[str], default: str) -> str:
        while True:
            v = ask(f"{question} ({' / '.join(options)})", default).lower()
            if v in options:
                return v
            print(f"  Please choose one of: {', '.join(options)}", file=say)

    argv = ["--json"] if a.json else []
    print("AmpInteger+ setup. Press Enter to accept the default in brackets.\n", file=say)
    model = ask(f"1. Model: path to a .gguf or config.json, or a profile ({', '.join(MODEL_PROFILES)})", a.inspect_gguf or a.inspect_config or a.profile or "hybrid-27b")
    if model in MODEL_PROFILES:
        argv += ["--profile", model]
    else:
        argv += ["--inspect-config" if model.lower().endswith(".json") else "--inspect-gguf", model]
    argv += ["--vram", ask("2. VRAM of the GPU that will run the model", a.vram), "--gpu-count", ask("   How many of these GPUs?", str(a.gpu_count))]
    argv.append("--headed" if choose("   Is a display connected to it?", ["yes", "no"], "yes" if a.headed else "no") == "yes" else "--headless")
    argv += ["--ctx", ask("3. Context length per user", a.ctx), "--users", ask("   Users at the same time", str(a.users))]
    argv += ["--kv-format", choose("   KV cache format", list(KV_FORMATS), a.kv_format)]
    argv += ["--drafter", choose("4. Speculative decoding", list(DRAFTER_PROFILES), a.drafter)]
    argv += ["--workload", choose("   Main use", ["general", "agentic"], a.workload)]
    print("   Calibration methods: Stage-1 diagonal+probes (fast ~5-200 MiB scout), full Hessians (1M dense / 4M MoE),", file=say)
    print("   two-sided output curvature (--yaqa, biggest jump at 2-5 bits), and KL polish (score unpolished first).", file=say)
    cal = ask("5. Calibration: a non-English language pack such as de-4m or yue-1m, a text file, or auto (English)", a.calib_file or a.cal_preset or "auto")
    if cal != "auto":
        argv += ["--calib-file" if "/" in cal or cal.lower().endswith(".txt") else "--cal-preset", cal]
    argv += ["--encode-vram", ask("6. VRAM of each GPU used for encoding", a.encode_vram or "24g"), "--encode-gpu-count", ask("   How many encoding GPUs?", str(a.encode_gpu_count))]
    size = ask("7. Target size: auto, a file size such as 14.5g, or a bit-rate such as 4.6bpw", "auto").lower()
    if size.endswith("bpw"):
        argv += ["--bpw", size[:-3].strip()]
    elif size != "auto":
        argv += ["--target-file-gib", re.sub(r"\s*(gib|gb|g)$", "", size)]
    print("", file=say)
    argv += ["--cal-pack-dir", a.cal_pack_dir, "--out-path", a.out_path] + (["--host-embd"] if a.host_embd else [])
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    a = parser.parse_args(argv)
    try:
        tables = list_tables(a)
        if tables:
            print(json.dumps(tables, indent=2) if a.json else render_lists(tables))
            return 0
        if a.interactive:
            a = interview(a, parser)
        plan = rounded(run_plan(request_from_args(a)))
    except PlanError as e:
        if a.json:
            print(json.dumps({"schema_version": SCHEMA_VERSION, "status": "INPUT_ERROR", "error": str(e)}, indent=2))
        else:
            print(f"error: {e}", file=sys.stderr)
        return 2
    print(json.dumps(plan, indent=2) if a.json else render_table(plan))
    return 3 if plan["status"] == STATUS_OOM else 0


if __name__ == "__main__":
    sys.exit(main())
