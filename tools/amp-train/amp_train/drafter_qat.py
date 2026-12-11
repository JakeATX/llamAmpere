"""Exact-stored-weight frozen AI+ base forward runner + trainable MTP drafter QAT hook."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import Callable, Optional

import torch
import torch.nn as nn

from .gguf_loader import AmpWeightHandle
from .head_loss import amp_chunked_head_loss


@dataclass
class DrafterQATStepResult:
    loss: torch.Tensor
    hidden_states: torch.Tensor


class AmpDrafterQATHook(nn.Module):
    """
    Runs a frozen compressed AI+ GGUF base model under torch.no_grad() (with hybrid
    RAM/VRAM layer streaming on 1x 24 GB RTX 3090), producing exact stored-weight target
    hidden states and two-pass chunked teacher/student KL + CE loss for a trainable MTP
    drafter head (zero base weight gradients, zero [N, V] full logits allocation).
    """

    def __init__(
        self,
        frozen_base_hidden_fn: Callable[[torch.Tensor], torch.Tensor],
        frozen_output_handle: AmpWeightHandle,
        drafter_head: nn.Module,
        *,
        drafter_lm_head_weight: Optional[torch.Tensor] = None,
        ce_weight: float = 0.5,
        fwd_kl_weight: float = 0.5,
        rev_kl_weight: float = 0.0,
        temperature: float = 1.0,
        n_chunk: int = 512,
        m_tile: int = 2048,
        ignore_index: int = -100,
        lib: Optional[ctypes.CDLL] = None,
    ):
        super().__init__()
        self._frozen_base_hidden_fn = frozen_base_hidden_fn
        self.frozen_output_handle = frozen_output_handle
        self.drafter_head = drafter_head
        self.drafter_lm_head_weight = drafter_lm_head_weight
        self.ce_weight = float(ce_weight)
        self.fwd_kl_weight = float(fwd_kl_weight)
        self.rev_kl_weight = float(rev_kl_weight)
        self.temperature = float(temperature)
        self.n_chunk = int(n_chunk)
        self.m_tile = int(m_tile)
        self.ignore_index = int(ignore_index)
        self._lib = lib

    def forward(
        self,
        input_ids: torch.Tensor,
        next_token_embeds: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
    ) -> DrafterQATStepResult:
        # 1. Exact stored-weight frozen AI+ base forward pass under torch.no_grad().
        with torch.no_grad():
            h_target = self._frozen_base_hidden_fn(input_ids).detach()

        # 2. Trainable MTP drafter head predicts shifted hidden states from (h_target, next_token_embeds).
        h_draft = self.drafter_head(h_target, next_token_embeds)

        # 3. Two-pass chunked CE + KL loss: uses either trainable drafter LM head or shared frozen AI+ output.weight.
        if self.drafter_lm_head_weight is not None:
            loss = amp_chunked_head_loss(
                h_draft,
                w_student_dense=self.drafter_lm_head_weight,
                targets=targets,
                h_teacher=h_target,
                teacher_handle=self.frozen_output_handle,
                ce_weight=self.ce_weight,
                fwd_kl_weight=self.fwd_kl_weight,
                rev_kl_weight=self.rev_kl_weight,
                temperature=self.temperature,
                n_chunk=self.n_chunk,
                m_tile=self.m_tile,
                ignore_index=self.ignore_index,
                lib=self._lib,
            )
        else:
            loss = amp_chunked_head_loss(
                h_draft,
                student_handle=self.frozen_output_handle,
                targets=targets,
                h_teacher=h_target,
                teacher_handle=self.frozen_output_handle,
                ce_weight=self.ce_weight,
                fwd_kl_weight=self.fwd_kl_weight,
                rev_kl_weight=self.rev_kl_weight,
                temperature=self.temperature,
                n_chunk=self.n_chunk,
                m_tile=self.m_tile,
                ignore_index=self.ignore_index,
                lib=self._lib,
            )
        return DrafterQATStepResult(loss=loss, hidden_states=h_target)
