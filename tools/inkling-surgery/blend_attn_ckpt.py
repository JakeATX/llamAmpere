#!/usr/bin/env python3
"""Blend Inkling 2 Mini attention-surgery overlays by scaling LoRA weight deltas while keeping
learned far-distance attention biases intact (and enforcing bit-identical d < 1,024 near biases).

Formula for each of the 8 modified attention layers' (wq, wk, wv, wo):
    W_out = W_stock + lora_scale * (W_adapted - W_stock)

All non-LoRA frozen tensors (w_gate, w_rel, w_sink, attn_norm, q_clip, rel_clip, convs) and
all near-distance relative biases (rel_bias[:, :1024]) are verified 0.000000 drift vs stock.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any, Dict, Tuple

import torch

LORA_WEIGHT_KEYS = ("wq", "wk", "wv", "wo")
FROZEN_TENSOR_KEYS = (
    "w_gate",
    "w_rel",
    "w_sink",
    "attn_norm",
    "q_clip",
    "rel_clip",
    "k_sconv",
    "v_sconv",
    "attn_sconv",
)


def blend_overlays(
    stock_ov: Dict[str, Any],
    adapted_ov: Dict[str, Any],
    lora_scale: float,
    bias_scale: float = 1.0,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Return (blended_overlay, stats_dict) with strict near-bias and NaN/Inf assertions."""
    assert stock_ov["layer_modes"] == adapted_ov["layer_modes"], "layer_modes mismatch"
    assert stock_ov["mod_layers"] == adapted_ov["mod_layers"], "mod_layers mismatch"

    out = copy.deepcopy(adapted_ov)
    stock_layers = stock_ov["layers"]
    adapt_layers = adapted_ov["layers"]
    out_layers = out["layers"]

    rel_w_deltas = []
    max_near_delta = 0.0
    max_frozen_delta = 0.0

    for il in adapted_ov["mod_layers"]:
        s_ld = stock_layers[il] if il in stock_layers else stock_layers[str(il)]
        a_ld = adapt_layers[il] if il in adapt_layers else adapt_layers[str(il)]
        o_ld = out_layers[il] if il in out_layers else out_layers[str(il)]

        # 1. Verify all non-LoRA frozen tensors match stock bit-for-bit
        for fk in FROZEN_TENSOR_KEYS:
            if fk in s_ld and fk in a_ld:
                fd = float((a_ld[fk].float() - s_ld[fk].float()).abs().max().item())
                max_frozen_delta = max(max_frozen_delta, fd)
                assert fd == 0.0, f"Frozen tensor drift on layer {il}.{fk}: {fd}"
                o_ld[fk] = s_ld[fk].clone()

        # 2. Scale LoRA attention projection deltas (wq, wk, wv, wo) in FP32 -> original dtype
        for wk in LORA_WEIGHT_KEYS:
            w0 = s_ld[wk].detach().float()
            w1 = a_ld[wk].detach().float()
            assert w0.shape == w1.shape, f"Shape mismatch on layer {il}.{wk}: {w0.shape} vs {w1.shape}"
            if lora_scale == 0.0:
                w_out = s_ld[wk].clone()
            elif lora_scale == 1.0:
                w_out = a_ld[wk].clone()
            else:
                w_out = (w0 + float(lora_scale) * (w1 - w0)).to(dtype=a_ld[wk].dtype)
            assert torch.isfinite(w_out).all(), f"Non-finite values in layer {il}.{wk}"
            o_ld[wk] = w_out
            dw = float((w_out.float() - w0).norm().item()) / max(1e-6, float(w0.norm().item()))
            rel_w_deltas.append(dw)

        # 3. Preserve bit-exact <1,024 near rel_bias; keep (or scale) >=1,024 far rel_bias
        rb0 = s_ld["rel_bias"].detach().float()
        rb1 = a_ld["rel_bias"].detach().float()
        assert rb0.shape == rb1.shape, f"rel_bias shape mismatch on layer {il}: {rb0.shape} vs {rb1.shape}"
        near_d_src = float((rb1[:, :1024] - rb0[:, :1024]).abs().max().item())
        assert near_d_src == 0.0, f"Adapted overlay has non-zero near-bias drift on layer {il}: {near_d_src}"

        if bias_scale == 1.0:
            rb_out = a_ld["rel_bias"].clone()
        else:
            rb_blend = rb0.clone()
            if rb0.shape[1] > 1024:
                rb_blend[:, 1024:] = rb0[:, 1024:] + float(bias_scale) * (rb1[:, 1024:] - rb0[:, 1024:])
            rb_out = rb_blend.to(dtype=a_ld["rel_bias"].dtype)
        # Re-enforce exact bit identity on <1,024 near slice
        rb_out[:, :1024] = s_ld["rel_bias"][:, :1024].to(dtype=rb_out.dtype)
        assert torch.isfinite(rb_out).all(), f"Non-finite rel_bias on layer {il}"
        near_d_out = float((rb_out[:, :1024].float() - rb0[:, :1024]).abs().max().item())
        assert near_d_out == 0.0, f"Output near-bias drift on layer {il}: {near_d_out}"
        max_near_delta = max(max_near_delta, near_d_out)
        o_ld["rel_bias"] = rb_out

    # 4. Keep (or scale) scalar lsa_far_bias
    s_fb = stock_ov["lsa_far_bias"]
    a_fb = adapted_ov["lsa_far_bias"]
    if bias_scale == 1.0:
        out_fb = [float(x) for x in a_fb]
    else:
        out_fb = [float(x0 + float(bias_scale) * (x1 - x0)) for x0, x1 in zip(s_fb, a_fb)]
    out["lsa_far_bias"] = out_fb

    stats = {
        "lora_scale": float(lora_scale),
        "bias_scale": float(bias_scale),
        "rel_near_delta": max_near_delta,
        "max_frozen_delta": max_frozen_delta,
        "mean_rel_dW_pct": round(100.0 * sum(rel_w_deltas) / max(1, len(rel_w_deltas)), 4),
        "max_rel_dW_pct": round(100.0 * max(rel_w_deltas, default=0.0), 4),
        "lsa_keep_min": int(out["lsa_keep_min"]),
        "lsa_keep_frac": float(out["lsa_keep_frac"]),
        "lsa_keep_max": int(out["lsa_keep_max"]),
        "mod_far_bias": [round(out_fb[il], 4) for il in out["mod_layers"]],
    }
    out["blend_meta"] = stats
    return out, stats


def run_self_test() -> int:
    torch.manual_seed(42)
    mod_layers = [2, 4]
    def _mk(offset: float) -> Dict[str, Any]:
        layers = {}
        for il in mod_layers:
            rb = torch.zeros((16, 4096 if il == 2 else 1024), dtype=torch.float32)
            rb[:, :1024] = -0.25
            if rb.shape[1] > 1024:
                rb[:, 1024:] = -4.0 + offset
            layers[il] = {
                "wq": (torch.ones((16, 128), dtype=torch.bfloat16) + offset),
                "wk": (torch.ones((16, 128), dtype=torch.bfloat16) + offset),
                "wv": (torch.ones((16, 128), dtype=torch.bfloat16) + offset),
                "wo": (torch.ones((16, 128), dtype=torch.bfloat16) + offset),
                "w_gate": torch.ones((16, 128), dtype=torch.bfloat16),
                "w_rel": torch.ones((16, 128), dtype=torch.bfloat16),
                "w_sink": torch.ones((24, 128), dtype=torch.bfloat16),
                "attn_norm": torch.ones((128,), dtype=torch.float32),
                "q_clip": torch.ones((16,), dtype=torch.float32),
                "rel_clip": torch.ones((16,), dtype=torch.float32),
                "k_sconv": torch.ones((16, 4), dtype=torch.float32),
                "v_sconv": torch.ones((16, 4), dtype=torch.float32),
                "attn_sconv": torch.ones((16, 4), dtype=torch.float32),
                "rel_bias": rb,
            }
        return {
            "format": "inkling2_attn_surgery_v1",
            "n_phys": 24,
            "layer_modes": [1, 1, 2, 1, 3, 0] * 4,
            "swa_mid": 4096,
            "relative_extent_mid": 4096,
            "lsa_keep_min": 4096,
            "lsa_keep_frac": 0.12,
            "lsa_keep_max": 16384,
            "lsa_block": 64,
            "lsa_sinks": 128,
            "lsa_far_bias": [-4.0 + offset if i in mod_layers else 0.0 for i in range(24)],
            "mod_layers": mod_layers,
            "layers": layers,
        }

    s0 = _mk(0.0)
    s1 = _mk(1.0)
    for scale in (0.0, 0.25, 0.5, 1.0):
        bl, st = blend_overlays(s0, s1, lora_scale=scale, bias_scale=1.0)
        assert st["rel_near_delta"] == 0.0 and st["max_frozen_delta"] == 0.0
        w_val = float(bl["layers"][2]["wq"].float().mean().item())
        assert abs(w_val - (1.0 + scale)) < 1e-2, f"Expected {1.0 + scale}, got {w_val}"
        # Far bias must remain 100% of s1 (-3.0) even at lora_scale=0.0
        assert abs(float(bl["layers"][2]["rel_bias"][0, 1024].item()) - (-3.0)) < 1e-5
        assert abs(bl["lsa_far_bias"][4] - (-3.0)) < 1e-5
    print("[self-test] PASS: blend_attn_ckpt scaling, near-bias freeze (0.000000), and full far-bias retention verified.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Blend attention-surgery overlay LoRA weight deltas vs stock.")
    ap.add_argument("--stock-overlay", type=Path)
    ap.add_argument("--adapted-overlay", type=Path)
    ap.add_argument("--lora-scale", type=float, default=0.5)
    ap.add_argument("--bias-scale", type=float, default=1.0)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    assert args.stock_overlay and args.adapted_overlay and args.out, "--stock-overlay, --adapted-overlay, and --out are required"
    stock_ov = torch.load(args.stock_overlay, map_location="cpu", weights_only=False)
    adapted_ov = torch.load(args.adapted_overlay, map_location="cpu", weights_only=False)
    blended, stats = blend_overlays(stock_ov, adapted_ov, lora_scale=args.lora_scale, bias_scale=args.bias_scale)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".pt.tmp")
    torch.save(blended, tmp)
    tmp.replace(args.out)
    print(f"[blend] wrote {args.out} ({args.out.stat().st_size / (1024*1024):.1f} MiB) | {json.dumps(stats)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
