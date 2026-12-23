"""Scale+norm Forward-KL healing loop using cached FP16 teacher hidden states + amp_chunked_head_loss."""

from __future__ import annotations

import argparse
import ctypes
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .aif25_scale import GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_F32, patch_gguf_aif25v3_scales_and_norms
from .ffi import load_amp_train_lib
from .gguf_loader import AmpGGUFFile, AmpWeightHandle
from .head_loss import amp_chunked_head_loss
from .nemochonk import NemoChonkModel
from .offload import HybridOffloadManager


@dataclass
class ScaleHealConfig:
    steps: int = 200
    lr: float = 1e-3
    batch_chunks: int = 1
    val_frac: float = 0.1
    n_chunk: int = 256
    m_tile_vocab: int = 2048
    m_tile_scale: int = 256
    temperature: float = 1.0
    grad_clip: float = 1.0
    scale_min: float = 0.25
    scale_max: float = 4.0
    prior_wd: float = 1e-4
    seed: int = 0
    include_layernorm: bool = False
    dry_run: bool = False


def load_teacher_hidden_cache(cache_dir: str | Path) -> Tuple[np.ndarray, np.ndarray, Optional[Sequence[str]]]:
    """
    Load cached teacher hidden states from cache_dir:
      - input_ids.npy:      int32 [n_chunks, seq_len]
      - teacher_hidden.npy: float16/float32 [n_chunks, seq_len, d_model] (mmap'd read-only)
      - splits.json (opt):  list of 'train'/'val' per chunk (defaults to last val_frac held out)
    """
    d = Path(cache_dir)
    ids = np.load(d / "input_ids.npy", mmap_mode="r")
    hidden = np.load(d / "teacher_hidden.npy", mmap_mode="r")
    if ids.ndim != 2 or hidden.ndim != 3 or ids.shape != hidden.shape[:2]:
        raise ValueError(f"Mismatched cache shapes: ids={ids.shape}, hidden={hidden.shape}")
    splits_path = d / "splits.json"
    splits = json.loads(splits_path.read_text()) if splits_path.is_file() else None
    return ids, hidden, splits


def split_train_val(n_chunks: int, val_frac: float, splits: Optional[Sequence[str]] = None) -> Tuple[List[int], List[int]]:
    if splits is not None:
        if len(splits) != n_chunks:
            raise ValueError(f"splits length {len(splits)} != n_chunks {n_chunks}")
        tr = [i for i, s in enumerate(splits) if s == "train"]
        va = [i for i, s in enumerate(splits) if s in ("val", "heldout")]
    else:
        n_val = max(1, int(round(n_chunks * val_frac))) if n_chunks > 1 else 0
        tr = list(range(0, n_chunks - n_val))
        va = list(range(n_chunks - n_val, n_chunks))
    if not tr:
        raise ValueError("Empty training split")
    return tr, va


def _eval_kl(
    model: NemoChonkModel,
    ids: np.ndarray,
    teacher_h: np.ndarray,
    indices: Sequence[int],
    teacher_out_handle: AmpWeightHandle,
    cfg: ScaleHealConfig,
    device: torch.device,
    lib: ctypes.CDLL,
) -> float:
    if not indices:
        return float("nan")
    total = 0.0
    with torch.no_grad():
        for i in indices:
            x_id = torch.from_numpy(np.array(ids[i : i + 1], dtype=np.int64, copy=True)).to(device)
            ht = torch.from_numpy(np.array(teacher_h[i : i + 1], dtype=np.float32, copy=True)).to(device)
            hs = model.forward_hidden(x_id)
            loss = amp_chunked_head_loss(
                hs,
                student_handle=model.output_handle,
                h_teacher=ht,
                teacher_handle=teacher_out_handle,
                ce_weight=0.0,
                fwd_kl_weight=1.0,
                rev_kl_weight=0.0,
                temperature=cfg.temperature,
                n_chunk=cfg.n_chunk,
                m_tile=cfg.m_tile_vocab,
                lib=lib,
            )
            total += float(loss.item())
    return total / len(indices)


def run_scale_norm_healing(
    student_gguf: str | Path,
    teacher_cache_dir: str | Path,
    out_gguf: Optional[str | Path],
    cfg: ScaleHealConfig,
    *,
    teacher_output_gguf: Optional[str | Path] = None,
    device: str | torch.device = "cpu",
    vram_budget_gb: Optional[float] = None,
    strict: bool = True,
) -> Dict[str, object]:
    """
    Freeze ALL MXFP4 and AIF25_V3 trellis codes and optimize ONLY AIF25_V3 FP16 d[16]
    scales + RMSNorm weights via exact full-vocab Forward KL against cached teacher hidden states.
    """
    dev = torch.device(device)
    prefer_cuda = dev.type == "cuda"
    lib = load_amp_train_lib(prefer_cuda=prefer_cuda)
    ids, teacher_h, raw_splits = load_teacher_hidden_cache(teacher_cache_dir)
    train_idx, val_idx = split_train_val(ids.shape[0], cfg.val_frac, raw_splits)

    with AmpGGUFFile(student_gguf, lib=lib) as gf_s:
        mgr: Optional[HybridOffloadManager] = None
        if vram_budget_gb is not None:
            n_blk = gf_s.kv_i64(f"{gf_s.arch}.block_count")
            units = [[n for n in gf_s.tensors if n.startswith(f"blk.{i}.")] for i in range(n_blk)]
            fixed = [n for n in gf_s.tensors if not n.startswith("blk.")]
            mgr = HybridOffloadManager(gf_s, units, vram_budget_gb=vram_budget_gb, fixed_resident_tensor_names=fixed, device=dev, lib=lib)
        model = NemoChonkModel(gf_s, manager=mgr, device=dev, heal_scales=True, m_tile=cfg.m_tile_scale, strict=strict, lib=lib)

        teacher_out_handle = model.output_handle
        if teacher_output_gguf is not None:
            with AmpGGUFFile(teacher_output_gguf, lib=lib) as gf_t:
                if "output.weight" not in gf_t.tensors:
                    raise ValueError(f"--teacher-output-gguf '{teacher_output_gguf}' has no output.weight (tied embeddings are not supported); pass a GGUF with an explicit output head")
                teacher_out_handle = gf_t.make_weight_handle("output.weight", device=dev)
        elif teacher_out_handle.ggml_type not in (GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16):
            import warnings
            warnings.warn("scale_heal: no --teacher-output-gguf given and the student output.weight is quantized; teacher logits will use the quantized head, so the KL target is biased. Pass --teacher-output-gguf with the unquantized head.")

        scale_params, norm_params = model.freeze_codes_enable_scales_and_norms(include_layernorm=cfg.include_layernorm)
        trainable = scale_params + norm_params
        if not trainable:
            raise RuntimeError("No trainable AIF25_V3 scale or RMSNorm parameters found")
        opt = torch.optim.AdamW(
            [
                {"params": scale_params, "lr": cfg.lr, "weight_decay": 0.0},
                {"params": norm_params, "lr": cfg.lr * 0.1, "weight_decay": 0.0},
            ]
        )

        val_kl_before = _eval_kl(model, ids, teacher_h, val_idx, teacher_out_handle, cfg, dev, lib)
        best_val = val_kl_before
        best_scales = {k: v.copy() for k, v in model.collect_aif25v3_scale_updates().items()}
        best_norms = {k: v.clone() for k, v in model.collect_norm_updates().items()}
        train_losses: List[float] = []
        rng = np.random.default_rng(cfg.seed)
        n_steps = 1 if cfg.dry_run else cfg.steps

        for _step in range(n_steps):
            opt.zero_grad(set_to_none=True)
            chosen = rng.choice(train_idx, size=min(cfg.batch_chunks, len(train_idx)), replace=False)
            step_loss = 0.0
            for ci in chosen:
                x_id = torch.from_numpy(np.array(ids[int(ci) : int(ci) + 1], dtype=np.int64, copy=True)).to(dev)
                ht = torch.from_numpy(np.array(teacher_h[int(ci) : int(ci) + 1], dtype=np.float32, copy=True)).to(dev)
                hs = model.forward_hidden(x_id)
                loss = amp_chunked_head_loss(
                    hs,
                    student_handle=model.output_handle,
                    h_teacher=ht,
                    teacher_handle=teacher_out_handle,
                    ce_weight=0.0,
                    fwd_kl_weight=1.0,
                    rev_kl_weight=0.0,
                    temperature=cfg.temperature,
                    n_chunk=cfg.n_chunk,
                    m_tile=cfg.m_tile_vocab,
                    lib=lib,
                )
                if cfg.prior_wd > 0.0 and scale_params:
                    prior = sum((p - 1.0).square().mean() for p in scale_params)
                    loss = loss + cfg.prior_wd * prior
                (loss / len(chosen)).backward()
                step_loss += float(loss.item()) / len(chosen)

            torch.nn.utils.clip_grad_norm_(trainable, cfg.grad_clip)
            if not cfg.dry_run:
                opt.step()
                with torch.no_grad():
                    for p in scale_params:
                        p.clamp_(cfg.scale_min, cfg.scale_max)
            train_losses.append(step_loss)

            if not cfg.dry_run and val_idx and ((_step + 1) % max(1, cfg.steps // 5) == 0 or _step + 1 == n_steps):
                vkl = _eval_kl(model, ids, teacher_h, val_idx, teacher_out_handle, cfg, dev, lib)
                if vkl <= best_val:
                    best_val = vkl
                    best_scales = {k: v.copy() for k, v in model.collect_aif25v3_scale_updates().items()}
                    best_norms = {k: v.clone() for k, v in model.collect_norm_updates().items()}

        if not cfg.dry_run and not val_idx:
            import warnings
            warnings.warn("scale_heal: validation split is empty; snapshotting final training state instead of initial scales.")
            best_scales = {k: v.copy() for k, v in model.collect_aif25v3_scale_updates().items()}
            best_norms = {k: v.clone() for k, v in model.collect_norm_updates().items()}

        if mgr is not None:
            mgr.close()

    summary: Dict[str, object] = {
        "dry_run": cfg.dry_run,
        "val_split_empty": len(val_idx) == 0,
        "n_scale_params": sum(p.numel() for p in scale_params),
        "n_norm_params": sum(p.numel() for p in norm_params),
        "n_train_chunks": len(train_idx),
        "n_val_chunks": len(val_idx),
        "val_kl_before": val_kl_before,
        "val_kl_best": best_val,
        "train_kl_first": train_losses[0],
        "train_kl_last": train_losses[-1],
    }
    if out_gguf is not None and not cfg.dry_run:
        summary["patch"] = patch_gguf_aif25v3_scales_and_norms(student_gguf, out_gguf, best_scales, best_norms, verify=True, lib=lib)
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Scale+norm Forward-KL healing for hybrid MXFP4 + AIF25_V3 NemoChonk GGUFs.")
    ap.add_argument("--student-gguf", required=True)
    ap.add_argument("--teacher-cache", required=True)
    ap.add_argument("--teacher-output-gguf", default=None)
    ap.add_argument("--out-gguf", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-chunks", type=int, default=1)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--n-chunk", type=int, default=256)
    ap.add_argument("--m-tile-vocab", type=int, default=2048)
    ap.add_argument("--m-tile-scale", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--scale-min", type=float, default=0.25)
    ap.add_argument("--scale-max", type=float, default=4.0)
    ap.add_argument("--prior-wd", type=float, default=1e-4)
    ap.add_argument("--vram-budget-gb", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    cfg = ScaleHealConfig(
        steps=args.steps, lr=args.lr, batch_chunks=args.batch_chunks, val_frac=args.val_frac,
        n_chunk=args.n_chunk, m_tile_vocab=args.m_tile_vocab, m_tile_scale=args.m_tile_scale,
        temperature=args.temperature, grad_clip=args.grad_clip, scale_min=args.scale_min,
        scale_max=args.scale_max, prior_wd=args.prior_wd, seed=args.seed, dry_run=args.dry_run,
    )
    res = run_scale_norm_healing(
        args.student_gguf, args.teacher_cache, args.out_gguf, cfg,
        teacher_output_gguf=args.teacher_output_gguf, device=args.device, vram_budget_gb=args.vram_budget_gb,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
