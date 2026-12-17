from __future__ import annotations

# Mistral 5 NemoChonk (Nano 95B-A7B, Flash 422B-A24B): linear attention with three Householder updates per
# token, sparse attention with one shared K/V head, three residual streams, shortcut MoE with a latent expert
# space, clamped squared ReLU.
#
# Ported by hand from the upstream NemoChonk pull requests (MIT; Xuan Son Nguyen, Theophile Lafargue) and
# adapted to this tree. See /mnt/data/surge/handoffs/M5-PORT.md for every deviation.

import logging
import os
import re
from typing import Callable

import torch
from torch import Tensor

from .base import TextModel, gguf

logger = logging.getLogger("hf-to-gguf")

T = gguf.MODEL_TENSOR


class NemoChonkModel(TextModel):
    model_arch = gguf.MODEL_ARCH.NEMOCHONK
    is_mistral_format = True
    supports_mtp_export = True

    # MXFP8-style rounding of the weights that ship with a trained per-32 scale (see _fp8_round).
    # NEMOCHONK_FP8_ROUND=0 keeps the BF16 values exactly as stored in the checkpoint.
    fp8_round = os.environ.get("NEMOCHONK_FP8_ROUND", "1") != "0"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        pattern = self.hparams["hybrid_layer_pattern"]
        if len(pattern) != self.block_count:
            raise ValueError("NemoChonk layer pattern length does not match n_layers")
        if self.hparams["gdp"]["num_householder"] != 3 or self.hparams["squared_relu_tanh_clamp_scale"] != 16:
            raise ValueError("Unsupported NemoChonk update count or activation")
        if self.hparams["residual"]["wide_residual"]["num_residuals"] != 3:
            raise ValueError("Unsupported NemoChonk residual stream count")
        # each mixer (M linear attention, * sparse attention) can have a dense (-) or expert (E) FFN
        self.blocks = re.findall(r"[M*][-E]?", pattern)
        if "".join(self.blocks) != pattern:
            raise ValueError(f"Invalid NemoChonk layer pattern: {pattern}")
        self.n_trunk = len(self.blocks)
        # the MTP head is one more block after the trunk: sparse attention and an expert FFN on one residual stream
        self.has_mtp = not self.no_mtp and "mtp" in self.hparams
        if self.mtp_only and "mtp" not in self.hparams:
            raise ValueError("--mtp needs a checkpoint with an MTP head")
        if self.has_mtp or self.mtp_only:
            mtp = self.hparams["mtp"]
            if mtp.get("n_layers") != 1 or not mtp.get("is_moe") or mtp.get("norm_strategy") != "megatron":
                raise ValueError("Expected one NemoChonk MTP MoE layer with Megatron norms")
            self.has_mtp = True
            self.blocks.append("*E")
        self.block_count = len(self.blocks)
        self.tensor_map = gguf.get_tensor_name_map(self.model_arch, self.block_count)
        self.hparams["n_kv_heads"] = [0 if "M" in b else self.hparams["n_kv_heads"] for b in self.blocks]
        self.hparams["hidden_dim"] = [self.hparams["hidden_dim"] if "-" in b else 0 for b in self.blocks]

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        name, gen = item
        if cls.mtp_only:
            # the draft file also carries the embedding and the output head, it is a full draft model on its own
            if not name.startswith("mtp_") and name not in ("tok_embeddings.weight", "output.weight"):
                return None
        elif name.startswith("mtp_") and cls.no_mtp:
            return None
        if name.endswith((".read_logit", ".write_logit", ".retention_logit", ".A_log")):
            name += ".weight"
        elif name.endswith((".dt_bias", ".router_biases")):
            name += ".bias"
        return super().filter_tensors((name, gen))

    def set_vocab(self):
        self._set_vocab_mistral()

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        w = self.gguf_writer
        hp = self.hparams
        moe, gdp = hp["moe"], hp["gdp"]
        dsa = hp["mtp"]["dsa"] if self.mtp_only else hp["dsa"]
        if self.has_mtp:
            w.add_nextn_predict_layers(1)
        residual = hp["residual"]["wide_residual"]
        w.add_expert_count(moe["num_experts"])
        w.add_expert_used_count(moe["num_experts_per_tok"])
        w.add_expert_shared_count(moe["num_shared_experts"])
        w.add_expert_feed_forward_length([moe["expert_hidden_dim"] if "E" in b else 0 for b in self.blocks])
        w.add_expert_weights_scale(moe["routed_scale"])
        strategy = moe["renorm_strategy"]
        if strategy not in ("SIGMOID", "NORMALIZED_SIGMOID"):
            raise ValueError(f"Unsupported NemoChonk routing strategy: {strategy}")
        w.add_expert_weights_norm(strategy == "NORMALIZED_SIGMOID")
        w.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)
        w.add_moe_latent_size(moe["expert_latent_dim"])
        w.add_indexer_head_count(dsa["n_heads"])
        w.add_indexer_key_length(dsa["head_dim"])
        w.add_indexer_top_k(dsa["topk"])
        w.add_layer_norm_eps(dsa["norm_eps"])
        w.add_ssm_conv_kernel(gdp["conv_kernel_size"])
        w.add_ssm_group_count(gdp["n_qk_heads"])
        w.add_ssm_state_size(gdp["qk_head_dim"])
        w.add_ssm_time_step_rank(gdp["n_v_heads"])
        w.add_ssm_inner_size(gdp["n_v_heads"] * gdp["v_head_dim"])
        w.add_router_bias_space(moe["router_bias_space"])
        if gdp["decay"]["lower_bound"] is not None:
            w.add_ssm_decay_min(gdp["decay"]["lower_bound"])
        w.add_hyper_connection_count(residual["num_residuals"])

    @staticmethod
    def _fp8_round(weight: Tensor, scale: Tensor, block_size: int) -> Tensor:
        """Round BF16 weights onto their trained MXFP8 grid: float8_e4m3 values times a power-of-two scale per
        `block_size` inputs. Idempotent: a weight already on the grid is returned bit for bit. The scale itself is
        not stored; the grid is recoverable as 2^ceil(log2(max|w| / 448)) per block, or from the source file."""
        scale = scale.float().repeat_interleave(block_size, dim=1)
        x = (weight.float() / scale).clamp(-448.0, 448.0)
        # E4M3: 3 mantissa bits, subnormals below 2^-6 (step 2^-9), max 448
        step = torch.exp2(torch.floor(torch.log2(x.abs())).clamp(min=-6.0) - 3.0)
        return torch.round(x / step) * step * scale

    def _reorder_updates(self, weight: Tensor) -> Tensor:
        # delta-net processes all heads of one update before the next update: [head, update, ...] -> [update, head, ...]
        gdp = self.hparams["gdp"]
        return weight.reshape(gdp["n_qk_heads"], gdp["num_householder"], -1, weight.shape[1]).transpose(0, 1).reshape_as(weight)

    def prepare_tensors(self):
        block_ids = [bid for bid, block in enumerate(self.blocks) for _ in block]
        tensors = {}
        for name, load in self.model_tensors.items():
            if name.startswith("mtp_layers.0."):
                name = f"layers.{self.n_trunk}." + name.removeprefix("mtp_layers.0.")
            elif name.startswith("layers."):
                _, idx, rest = name.split(".", 2)
                name = f"layers.{block_ids[int(idx)]}.{rest}"
            if name in tensors:
                raise ValueError(f"Duplicate NemoChonk tensor: {name}")
            tensors[name] = load

        # BF16 weights with a trained scale (sparse attention projections, indexer query, dense and shared FFN,
        # MTP projection). qscale_weight is [out, in/32], one power of two per 32 inputs.
        q = self.hparams.get("quantization") or {}
        for name in [n for n in tensors if n.endswith(".qscale_weight")]:
            scale = tensors.pop(name)
            weight_name = name.removesuffix("qscale_weight") + "weight"
            if weight_name not in tensors:
                continue
            if not self.fp8_round:
                continue
            if q.get("qformat_weight") != "fp8_e4m3" or q.get("block_size_out") != 1 or not q.get("use_ue8m0_for_qscales"):
                raise ValueError("Unsupported NemoChonk weight quantization")
            weight = tensors[weight_name]
            tensors[weight_name] = lambda w=weight, s=scale, bs=q["block_size_in"]: self._fp8_round(w(), s(), bs).to(torch.bfloat16)
        self.model_tensors = tensors

        for bid, block in enumerate(self.blocks):
            if self.mtp_only and bid != self.block_count - 1:
                continue
            if "M" in block:
                qk, k, v = (tensors.pop(f"layers.{bid}.attention.{p}_conv1d.weight")() for p in "qkv")
                kernel = torch.cat((qk, self._reorder_updates(k), self._reorder_updates(v)))
                tensors[f"layers.{bid}.attention.conv1d.weight"] = lambda kernel=kernel: kernel
            if "E" not in block:
                continue
            prefix = f"layers.{bid}.experts."
            for proj, kind in (("w1", T.FFN_UP_EXP), ("w2", T.FFN_DOWN_EXP)):
                loaders = []
                for eid in range(self.hparams["moe"]["num_experts"]):
                    name = f"{prefix}{eid}.{proj}.weight"
                    loaders.append((self.model_tensors.pop(name), self.model_tensors.pop(name + "_scale")))
                # routed experts are native MXFP4 (trained that way): the 4-bit codes and the E8M0 scales move unchanged
                self.gguf_writer.add_tensor(self.format_tensor_name(kind, bid), self._mxfp4_expert_tensor(loaders),
                                            raw_dtype=gguf.GGMLQuantizationType.MXFP4)
        super().prepare_tensors()

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None):
        if name.startswith("mtp_"):
            kind = {
                "mtp_linear.weight": T.NEXTN_EH_PROJ,
                "mtp_norm_e.weight": T.NEXTN_ENORM,
                "mtp_norm_h.weight": T.NEXTN_HNORM,
                "mtp_norm.weight": T.NEXTN_SHARED_HEAD_NORM,
            }[name]
            yield self.format_tensor_name(kind, self.n_trunk), data_torch
            return
        # the stream weights are constant, so apply sigmoid once during conversion
        if name.endswith(".read_logit.weight"):
            data_torch = torch.sigmoid(data_torch.float())
        elif name.endswith(".write_logit.weight"):
            data_torch = 2 * torch.sigmoid(data_torch.float())
        elif name.endswith(".retention_logit.weight"):
            # each stream keeps its own residual, so the mixing matrix is diagonal
            max_forget = self.hparams["residual"]["wide_residual"]["retention"]["max_forget"]
            data_torch = torch.diag(1 - max_forget * torch.sigmoid(-data_torch.float()))
        elif name.endswith(".attention.decay.A_log.weight"):
            data_torch = -torch.exp(data_torch.float())
        elif bid is not None and "M" in self.blocks[bid] and name.endswith((".attention.wk.weight", ".attention.wv.weight", ".attention.w_beta.weight")):
            data_torch = self._reorder_updates(data_torch)
        yield self.map_tensor_name(name), data_torch

    def tensor_force_quant(self, name: str, new_name: str, bid: int | None, n_dims: int) -> gguf.GGMLQuantizationType | bool:
        # the stream mixing matrix, the decay and the router bias are tiny and decide every layer: keep them F32
        if name.endswith((".retention_logit.weight", ".read_logit.weight", ".write_logit.weight", ".A_log.weight", ".dt_bias", ".router_biases")):
            return gguf.GGMLQuantizationType.F32
        return super().tensor_force_quant(name, new_name, bid, n_dims)
