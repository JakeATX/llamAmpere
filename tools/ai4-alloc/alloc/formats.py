"""llamAmpere format menu, exact byte-size math, shape guards, and SM 8.6 cost model."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple


@dataclass(frozen=True)
class FormatSpec:
    name: str
    bpw: float
    k_div: int
    m_div: int
    # Approximate relative weight MSE (||dW||^2 / ||W||^2) on rotated N(0,1) LLM weights
    # Used ONLY for zero-encode pre-allocation when exact quantized dW is unavailable.
    rel_mse: float
    # Relative SM 8.6 decode latency multiplier vs pure bandwidth (1.0 = pure HBM bound).
    # Reflects measured RTX 3090 unpack/LUT ALU overhead (GR-1/GR-3 hardware cost model).
    sm86_alu_factor: float
    # Canonical encoder CLI token (for aienc_file.py --tensor-list)
    enc_token: str
    # Scale-mode hint if applicable (e.g. "u2", "u2w512", "u2w384", "group", "native")
    scale_mode: str = "group"

    def valid_for_shape(self, m: int, k: int) -> bool:
        return (k % self.k_div == 0) and (m % self.m_div == 0) and m > 0 and k > 0

    def n_bytes(self, m: int, k: int, n_experts: int = 1) -> int:
        """Exact payload bytes for tensor of shape [k, m, n_experts] (GGUF ne0=k, ne1=m)."""
        if not self.valid_for_shape(m, k):
            raise ValueError(f"Format {self.name} invalid for shape M={m}, K={k}")
        n_elem = int(m) * int(k) * int(n_experts)
        # Exact rational byte calculations per format layout
        if self.name == "AIT2_U_U2W512":
            # 16 rows x 512 K: 32 B row scales + 4 * 512 B payload = 2080 B / (16*512) = 2.03125 bpw
            return n_experts * (m // 16) * (k // 512) * 2080
        if self.name == "AIT3_U_U2W512":
            # 16 rows x 512 K: 32 B row scales + 4 * 768 B payload = 3104 B / (16*512) = 3.03125 bpw
            return n_experts * (m // 16) * (k // 512) * 3104
        if self.name == "AIT4_U_U2W512":
            # 16 rows x 512 K: 32 B row scales + 4 * 1024 B payload = 4128 B / (16*512) = 4.03125 bpw
            return n_experts * (m // 16) * (k // 512) * 4128
        if self.name == "AIT2_U_U2":
            # 16 rows x 640 K: 32 B + 5 * 512 B = 2592 B (2.025 bpw)
            return n_experts * (m // 16) * (k // 640) * 2592
        if self.name == "AIF25_U_U2":
            # 16 rows x 640 K: 32 B + 5 * 640 B = 3232 B (2.525 bpw)
            return n_experts * (m // 16) * (k // 640) * 3232
        if self.name == "AIT3_U_U2":
            # 16 rows x 640 K: 32 B + 5 * 768 B = 3872 B (3.025 bpw)
            return n_experts * (m // 16) * (k // 640) * 3872
        if self.name == "AIT4_U_U2":
            # 16 rows x 640 K: 32 B + 5 * 1024 B = 5152 B (4.025 bpw)
            return n_experts * (m // 16) * (k // 640) * 5152
        if self.name == "AIT2_U_U2W384":
            return n_experts * (m // 16) * (k // 384) * 1568
        if self.name == "AIT3_U_U2W384":
            return n_experts * (m // 16) * (k // 384) * 2336
        if self.name == "AIT4_U_U2W384":
            return n_experts * (m // 16) * (k // 384) * 3104
        if self.name == "AIT2_U":
            return n_experts * (m // 16) * (k // 128) * 544
        if self.name == "AIF25_U":
            return n_experts * (m // 16) * (k // 128) * 672
        if self.name == "AIT3_U":
            return n_experts * (m // 16) * (k // 128) * 800
        if self.name == "AIT4_U":
            return n_experts * (m // 16) * (k // 128) * 1056
        if self.name == "AIT5_U":
            return n_experts * (m // 16) * (k // 128) * 1312
        if self.name == "NVFP4":
            # 64 weights = 36 bytes (4.5 bpw)
            return n_experts * m * (k // 64) * 36
        if self.name == "AI65NL_S32I4":
            # 16 rows x 128 K = 1728 B (6.75 bpw, 64B aligned)
            return n_experts * (m // 16) * (k // 128) * 1728
        if self.name == "AI8H_S32I4":
            # 16 rows x 128 K = 2112 B (8.25 bpw, 64B aligned)
            return n_experts * (m // 16) * (k // 128) * 2112
        if self.name == "Q6_K":
            # 256 weights = 210 bytes (6.5625 bpw)
            return n_experts * m * (k // 256) * 210
        if self.name == "Q8_0":
            # 32 weights = 34 bytes (8.50 bpw)
            return n_experts * m * (k // 32) * 34
        if self.name == "BF16":
            return n_elem * 2
        return int(round(n_elem * self.bpw / 8.0))

    def sm86_latency_us(self, m: int, k: int, n_experts_active: int = 1,
                        bw_gbps: float = 820.0, launch_us: float = 1.8) -> float:
        """Estimated RTX 3090 (SM 8.6) single-token decode matvec latency in microseconds."""
        nbytes = self.n_bytes(m, k, n_experts=n_experts_active)
        hbm_us = (nbytes / (bw_gbps * 1e9)) * 1e6
        return launch_us + hbm_us * self.sm86_alu_factor


# Complete llamAmpere format registry (rel_mse anchored to real-weight measurements on Qwen/Inkling)
FORMAT_REGISTRY: Dict[str, FormatSpec] = {
    # 512-span U2 family (Qwen3.5-4B widths: 2560, 4096, 9216)
    "AIT2_U_U2W512": FormatSpec("AIT2_U_U2W512", 2.03125, 512, 16, 0.0685, 1.24, "ait2u", "u2w512"),
    "AIT3_U_U2W512": FormatSpec("AIT3_U_U2W512", 3.03125, 512, 16, 0.0182, 1.18, "ait3u", "u2w512"),
    "AIT4_U_U2W512": FormatSpec("AIT4_U_U2W512", 4.03125, 512, 16, 0.0046, 1.10, "ait4u", "u2w512"),
    # 640-span U2 family (Qwen 27B / Flash-Next widths)
    "AIT2_U_U2": FormatSpec("AIT2_U_U2", 2.0250, 640, 16, 0.0688, 1.24, "ait2u", "u2"),
    "AIF25_U_U2": FormatSpec("AIF25_U_U2", 2.5250, 640, 16, 0.0360, 1.22, "aif25u", "u2"),
    "AIT3_U_U2": FormatSpec("AIT3_U_U2", 3.0250, 640, 16, 0.0183, 1.18, "ait3u", "u2"),
    "AIT4_U_U2": FormatSpec("AIT4_U_U2", 4.0250, 640, 16, 0.00465, 1.10, "ait4u", "u2"),
    # 384-span U2 family (Inkling 2 Mini widths: 2304, 1152, 3072)
    "AIT2_U_U2W384": FormatSpec("AIT2_U_U2W384", 2.041667, 384, 16, 0.0682, 1.24, "ait2u", "u2w384"),
    "AIT3_U_U2W384": FormatSpec("AIT3_U_U2W384", 3.041667, 384, 16, 0.0181, 1.18, "ait3u", "u2w384"),
    "AIT4_U_U2W384": FormatSpec("AIT4_U_U2W384", 4.041667, 384, 16, 0.00458, 1.10, "ait4u", "u2w384"),
    # Per-128 group AI+ family (universal K % 128 == 0)
    "AIT2_U": FormatSpec("AIT2_U", 2.125, 128, 16, 0.0665, 1.22, "ait2u", "group"),
    "AIF25_U": FormatSpec("AIF25_U", 2.625, 128, 16, 0.0348, 1.20, "aif25u", "group"),
    "AIT3_U": FormatSpec("AIT3_U", 3.125, 128, 16, 0.0176, 1.16, "ait3u", "group"),
    "AIT4_U": FormatSpec("AIT4_U", 4.125, 128, 16, 0.00445, 1.09, "ait4u", "group"),
    "AIT5_U": FormatSpec("AIT5_U", 5.125, 128, 16, 0.00115, 1.06, "ait5u", "group"),
    # High-precision & native formats (AI6.5NL-s32i4 / AI8H-s32i4 measured SQNR: 37.48 dB / 45.61 dB)
    "NVFP4": FormatSpec("NVFP4", 4.500, 64, 1, 0.00680, 1.03, "nvfp4", "native"),
    "AI65NL_S32I4": FormatSpec("AI65NL_S32I4", 6.750, 128, 16, 0.000178, 1.04, "ai65nl", "s32i4"),
    "AI8H_S32I4": FormatSpec("AI8H_S32I4", 8.250, 128, 16, 0.0000275, 1.02, "ai8h", "s32i4"),
    "Q6_K": FormatSpec("Q6_K", 6.5625, 256, 1, 0.000330, 1.02, "q6_k", "native"),
    "Q8_0": FormatSpec("Q8_0", 8.500, 32, 1, 0.0000310, 1.04, "q8_0", "native"),
    "BF16": FormatSpec("BF16", 16.000, 1, 1, 0.0, 1.00, "bf16", "native"),
}

# Standard format ladders by scale mode
DEFAULT_MENUS: Dict[str, List[str]] = {
    "u2w512": ["AIT2_U_U2W512", "AIF25_U", "AIT3_U_U2W512", "AIT4_U_U2W512", "AIT5_U", "AI65NL_S32I4", "AI8H_S32I4"],
    "u2w512_trellis": ["AIT2_U_U2W512", "AIT3_U_U2W512", "AIT4_U_U2W512", "AIT5_U"],
    "u2": ["AIT2_U_U2", "AIF25_U_U2", "AIT3_U_U2", "AIT4_U_U2", "AIT5_U", "AI65NL_S32I4", "AI8H_S32I4"],
    "u2w384": ["AIT2_U_U2W384", "AIF25_U", "AIT3_U_U2W384", "AIT4_U_U2W384", "AIT5_U", "AI65NL_S32I4", "AI8H_S32I4"],
    "group": ["AIT2_U", "AIF25_U", "AIT3_U", "AIT4_U", "AIT5_U", "AI65NL_S32I4", "AI8H_S32I4"],
}


def valid_menu_for_tensor(m: int, k: int, candidate_names: Iterable[str],
                          floor_bpw: float = 0.0, ceil_bpw: float = 16.0) -> List[FormatSpec]:
    """Return shape-valid formats sorted strictly by ascending bpw."""
    out: List[FormatSpec] = []
    for nm in candidate_names:
        spec = FORMAT_REGISTRY[nm]
        if spec.valid_for_shape(m, k) and floor_bpw <= spec.bpw <= ceil_bpw:
            out.append(spec)
    out.sort(key=lambda s: (s.bpw, s.name))
    return out
