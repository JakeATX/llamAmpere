"""Unit tests for conversion.qwen4exp parameter resolution and HF #51678 parity."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import gguf
import torch
from safetensors.torch import save_file

from conversion.qwen4exp import Qwen4ExpTextModel


class CaptureWriter:
    def __init__(self) -> None:
        self.kv: dict[str, object] = {}

    def add_hyper_connection_count(self, v): self.kv["hc_count"] = v
    def add_hyper_connection_low_rank(self, v): self.kv["hc_lowrank"] = v
    def add_ssm_output_gate_type(self, v): self.kv["ssm.output_gate_type"] = v
    def add_indexer_head_count(self, v): self.kv["indexer.head_count"] = v
    def add_indexer_key_length(self, v): self.kv["indexer.key_length"] = v
    def add_indexer_top_k(self, v): self.kv["indexer.top_k"] = v
    def add_attention_compress_ratios(self, v): self.kv["attention.compress_ratios"] = list(v)
    def __getattr__(self, _name):
        return lambda *_args, **_kwargs: None


class TestQwen4ExpConverter(unittest.TestCase):
    def _run_params(self, hp: dict) -> dict[str, object]:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "config.json").write_text(json.dumps(hp))
            save_file({"model.embed_tokens.weight": torch.zeros((4, 8), dtype=torch.float32)}, str(p / "model.safetensors"))
            # Convert only metadata via lightweight ModelBase initialization + CaptureWriter.
            model = Qwen4ExpTextModel(p, gguf.LlamaFileType.ALL_F32, p / "out.gguf", hparams=hp)
            cap = CaptureWriter()
            model.gguf_writer = cap
            # Bypass parent Base.set_gguf_parameters fields requiring full tokenizer/vocab setup.
            model.set_gguf_parameters_orig = model.set_gguf_parameters
            super_cls = Qwen4ExpTextModel.__mro__[1]
            orig_super = super_cls.set_gguf_parameters
            try:
                super_cls.set_gguf_parameters = lambda _self: None
                model.set_gguf_parameters()
            finally:
                super_cls.set_gguf_parameters = orig_super
            return {"no_mtp": model.no_mtp, **cap.kv}

    def _base_hp(self, **overrides) -> dict:
        hp = {
            "model_type": "qwen4_moe",
            "architectures": ["Qwen4MoeForCausalLM"],
            "vocab_size": 8,
            "hidden_size": 8,
            "num_hidden_layers": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "intermediate_size": 16,
            "hidden_act": "silu",
            "hc_count": 4,
            "hc_lowrank": 4,
            "full_attention_interval": 2,
            "indexer_n_heads": 4,
            "indexer_head_dim": 128,
            "indexer_budget": 16,
            "indexer_compress_ratio": 4,
        }
        hp.update(overrides)
        return hp

    def test_output_gate_type_defaults_and_overrides(self):
        # HF #51678 Qwen4*/Qwen4Moe* unset output_gate_type -> hidden_act ("silu")
        res_moe = self._run_params(self._base_hp(mtp_num_hidden_layers=1))
        self.assertEqual(res_moe["ssm.output_gate_type"], "silu")
        self.assertFalse(res_moe["no_mtp"])

        res_dense = self._run_params(self._base_hp(
            model_type="qwen4_text",
            architectures=["Qwen4TextModel"],
            indexer_n_heads=None,
        ))
        self.assertEqual(res_dense["ssm.output_gate_type"], "silu")
        self.assertTrue(res_dense["no_mtp"])
        self.assertNotIn("indexer.head_count", res_dense)

        # Explicit override in config.json must always be honored verbatim
        res_sig = self._run_params(self._base_hp(output_gate_type="sigmoid"))
        self.assertEqual(res_sig["ssm.output_gate_type"], "sigmoid")
        res_silu = self._run_params(self._base_hp(
            architectures=["Qwen4ExpForConditionalGeneration"],
            output_gate_type="silu",
        ))
        self.assertEqual(res_silu["ssm.output_gate_type"], "silu")

        # Legacy Flash-Next HF configs (Qwen4ExpFor*) missing output_gate_type -> "sigmoid"
        res_fn = self._run_params(self._base_hp(
            model_type="qwen4_exp",
            architectures=["Qwen4ExpForConditionalGeneration"],
        ))
        self.assertEqual(res_fn["ssm.output_gate_type"], "sigmoid")

        with self.assertRaises(ValueError):
            self._run_params(self._base_hp(output_gate_type="gelu"))

    def test_layer_types_fallback_and_qsa(self):
        res_no_mtp = self._run_params(self._base_hp(full_attention_interval=4))
        self.assertTrue(res_no_mtp["no_mtp"])
        self.assertEqual(res_no_mtp["attention.compress_ratios"], [0, 0, 0, 4])

        res_with_mtp = self._run_params(self._base_hp(full_attention_interval=4, mtp_num_hidden_layers=1))
        self.assertFalse(res_with_mtp["no_mtp"])
        self.assertEqual(res_with_mtp["attention.compress_ratios"], [0, 0, 0, 4, 4])


if __name__ == "__main__":
    unittest.main()
