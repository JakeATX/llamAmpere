#!/usr/bin/env python3
"""Tests for amp_plan_wizard.py. Standard library only: python3 -m unittest tools/amp-quant/test_amp_plan_wizard.py"""
import contextlib
import io
import json
import os
import re
import shlex
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import amp_plan_wizard as wiz  # noqa: E402

WIZARD = os.path.join(HERE, "amp_plan_wizard.py")
WRONG_BPW_FLAG = "--target" + "-bpw"  # not a flag of the encoder
# Flags of two sibling v0.1 changes. They may not be in this tree's C++ sources yet.
SIBLING_FLAGS = {"--gpus", "--auto-multi-gpu", "--cal-preset", "--cal-pack-dir", "--list-cal-presets"}
TOOL_SOURCES = {
    "llama-amp-cal": "tools/amp-quant/llama_amp_cal_main.cpp",
    "llama-amp-quantize": "tools/amp-quant/llama_amp_quantize_main.cpp",
    "llama-kl-polish": "tools/amp-quant/llama_kl_polish_main.cpp",
    "llama-perplexity": "common/arg.cpp",
    "llama-server": "common/arg.cpp",
}


def plan(*argv: str) -> dict:
    """Plan without a subprocess."""
    args = wiz.build_parser().parse_args(list(argv))
    return wiz.rounded(wiz.run_plan(wiz.request_from_args(args)))


def run_cli(*argv: str, stdin: str | None = None) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, WIZARD, *argv], capture_output=True, text=True, input=stdin, timeout=60)


def codes(p: dict) -> set[str]:
    return {w["code"] for w in p["warnings"]}


def all_commands(p: dict) -> list[str]:
    out = []
    for s in p["commands"]:
        out += s["commands"] + ([s["alternative"]["command"]] if s["alternative"] else [])
    return out


def source_flags(tool: str) -> set[str]:
    with open(os.path.join(REPO, TOOL_SOURCES[tool]), encoding="utf-8") as f:
        return set(re.findall(r'"(--?[A-Za-z][A-Za-z0-9-]*)"', f.read()))


def command_flags(command: str) -> tuple[str, list[str]]:
    words = [w for w in shlex.split(command) if not w.startswith("CUDA_VISIBLE_DEVICES=")]
    return words[0], [w for w in words[1:] if re.match(r"--?[A-Za-z]", w)]


class DenseSwa(unittest.TestCase):
    def test_24g_headed_fits_with_full_context(self):
        p = plan("--profile", "dense-30b-swa", "--vram", "24g")
        self.assertEqual(p["status"], "OK")
        self.assertEqual(p["model"]["layers"], {"global": 13, "swa": 39, "recurrent": 0, "swa_window": 2048})
        self.assertAlmostEqual(p["model"]["params"]["total"] / 1e9, 30, delta=0.5)
        self.assertGreater(p["recommendation"]["bpw"], 5)
        self.assertLessEqual(p["budget"]["planned_peak_mib"], 23552)

    def test_10g_headed_refuses_then_host_embd_makes_a_tight_fit(self):
        p = plan("--profile", "dense-30b-swa", "--vram", "10g")
        self.assertEqual(p["status"], "OOM_REFUSAL")
        by_flag = {s["flags"]: s for s in p["suggestions"]}
        self.assertEqual(by_flag["--host-embd"]["resulting_status"], "TIGHT")
        q = plan("--profile", "dense-30b-swa", "--vram", "10g", "--host-embd")
        self.assertEqual(q["status"], "TIGHT")
        self.assertEqual(q["recommendation"]["bpw"], by_flag["--host-embd"]["resulting_bpw"])
        self.assertEqual(q["budget"]["embedding_gpu_mib"], 0)
        self.assertGreater(q["budget"]["embedding_host_mib"], 1000)

    def test_window_layers_stop_growing_with_context(self):
        a, b = (plan("--profile", "dense-30b-swa", "--ctx", c)["kv"] for c in ("64k", "256k"))
        self.assertEqual(a["swa_mib"], b["swa_mib"])
        self.assertGreater(b["global_sealed_mib"], 3.9 * a["global_sealed_mib"])

    def test_window_cell_formula(self):
        self.assertEqual(wiz.swa_cells(262144, 2048, 1, 512), 2560)
        self.assertEqual(wiz.swa_cells(262144, 2048, 4, 500), 8704)
        self.assertEqual(wiz.swa_cells(1000, 2048, 1, 512), 1024)


class HybridRecurrent(unittest.TestCase):
    def test_24g_and_12g(self):
        big = plan("--profile", "hybrid-27b", "--vram", "24g")
        self.assertEqual(big["status"], "OK")
        self.assertEqual((big["model"]["layers"]["global"], big["model"]["layers"]["recurrent"]), (16, 48))
        self.assertAlmostEqual(big["model"]["params"]["total"] / 1e9, 26.9, delta=0.2)
        self.assertEqual(plan("--profile", "hybrid-27b", "--vram", "12g")["status"], "OOM_REFUSAL")
        self.assertEqual(plan("--profile", "hybrid-27b", "--vram", "12g", "--ctx", "64k")["status"], "TIGHT")

    def test_recurrent_state_ignores_context_and_scales_with_users(self):
        kv = [plan("--profile", "hybrid-27b", "--ctx", c)["kv"] for c in ("16k", "256k")]
        self.assertEqual(kv[0]["recurrent_mib"], kv[1]["recurrent_mib"])
        two = plan("--profile", "hybrid-27b", "--ctx", "16k", "--users", "2")["kv"]
        self.assertAlmostEqual(two["recurrent_mib"], 2 * kv[0]["recurrent_mib"], places=3)

    def test_exact_state_when_dims_are_known_else_4_mib(self):
        self.assertEqual(wiz.gdn_state_bytes(128, 128, 16, 48, 4), 4 * (48 * 128 * 128 + 3 * (48 * 128 + 2 * 16 * 128)))
        self.assertEqual(plan("--profile", "moe-95b-a7b")["kv"]["recurrent_mib"], 36 * 4)


class SparseMoe(unittest.TestCase):
    def test_35b_is_resident_on_24g(self):
        p = plan("--profile", "moe-35b-a3b", "--vram", "24g")
        self.assertEqual(p["status"], "OK")
        self.assertEqual(p["recommendation"]["mode"], "full_gpu_resident")
        self.assertIsNone(p["moe"])

    def test_35b_streams_on_small_cards(self):
        for vram, cap in (("12g", 11264), ("8g", 7168)):
            with self.subTest(vram=vram):
                p = plan("--profile", "moe-35b-a3b", "--vram", vram)
                self.assertEqual(p["status"], "MOE_STREAMING")
                s = p["moe"]
                self.assertGreater(s["cold_cache_mib"], 1024)
                self.assertAlmostEqual(s["hot_bank_gpu_mib"] + s["cold_cache_mib"], s["expert_cache_arena_mib"], places=2)
                self.assertLessEqual(p["budget"]["planned_peak_mib"], cap + 0.01)
                serve = p["commands"][-1]["commands"][0]
                self.assertIn(f"--cpu-moe --moe-cache-mib {int(s['cold_cache_mib'])}", serve)

    def test_95b_on_24g_splits_hot_and_cold(self):
        p = plan("--profile", "moe-95b-a7b", "--vram", "24g", "--source-format", "mxfp4")
        self.assertEqual(p["status"], "MOE_STREAMING")
        s = p["moe"]
        self.assertEqual((s["hot_expert_bpw"], s["cold_expert_bpw"]), (4.25, 2.5625))
        self.assertLessEqual(s["hot_bank_gpu_mib"], wiz.HOT_BANK_MAX_SHARE * s["expert_cache_arena_mib"] + 0.01)
        encode = next(c for c in all_commands(p) if "--draft-encode" in c)
        self.assertIn("--expert-cache-target", encode)
        self.assertNotIn("--max-expert-codes", encode)  # the encoder default picks 2 only where the loader supports it

    def test_moe_mode_and_host_ram(self):
        tight = plan("--profile", "moe-35b-a3b", "--vram", "12g", "--ctx", "64k")
        self.assertEqual(tight["status"], "TIGHT")
        self.assertIn("--moe-mode streaming", {s["flags"] for s in tight["suggestions"]})
        self.assertEqual(plan("--profile", "moe-35b-a3b", "--vram", "8g", "--moe-mode", "resident")["status"], "OOM_REFUSAL")
        low = plan("--profile", "moe-95b-a7b", "--host-ram-gib", "16")
        self.assertIn(("HOST_RAM", "high"), {(w["code"], w["severity"]) for w in low["warnings"]})
        self.assertNotIn("HOST_RAM", codes(plan("--profile", "moe-95b-a7b", "--host-ram-gib", "128")))

    def test_refuses_when_resident_part_alone_is_too_big(self):
        p = plan("--profile", "moe-95b-a7b", "--vram", "8g", "--kv-format", "f16")
        self.assertEqual(p["status"], "OOM_REFUSAL")
        self.assertTrue(p["reason"])


class KvMath(unittest.TestCase):
    def test_record_layout(self):
        self.assertEqual(wiz.sjkvarn_record_bytes(256, wiz.KV_FORMATS["sjkvarn44"]), 128 * 128 + 128 * 128 + 6 * 256 + 6 * 128)
        self.assertEqual(wiz.sjkvarn_record_bytes(256, wiz.KV_FORMATS["sjkvarn54"]), 128 * 160 + 128 * 128 + 6 * 256 + 6 * 128)

    def test_sealed_body_and_ring(self):
        body, ring = wiz.global_layer_kv_bytes(4, 256, wiz.KV_FORMATS["sjkvarn44"], 262144, 1, 512)
        records = (262144 - 128 - 4096) // 128
        self.assertEqual(body, 4 * records * 35072)
        self.assertEqual(ring, 4 * (128 + 4864 + 128 + 1024) * 512 * 34 / 32)
        # 128-wide heads are stored as 256-wide pairs
        self.assertEqual(wiz.global_layer_kv_bytes(8, 128, wiz.KV_FORMATS["sjkvarn44"], 262144, 1, 512), (body, ring))

    def test_plain_formats(self):
        self.assertEqual(wiz.global_layer_kv_bytes(4, 256, wiz.KV_FORMATS["f16"], 1000, 2, 512), (0.0, 4 * 512 * 2 * 1000 * 2))
        self.assertEqual(wiz.global_layer_kv_bytes(4, 256, wiz.KV_FORMATS["q8_0"], 1000, 1, 512), (0.0, 4 * 512 * 34 / 32 * 1000))

    def test_strict_order(self):
        for profile in ("dense-30b-swa", "hybrid-27b", "moe-35b-a3b"):
            kv = [plan("--profile", profile, "--kv-format", f)["kv"]["total_mib"] for f in ("sjkvarn44", "sjkvarn54", "q8_0", "f16")]
            self.assertTrue(kv[0] < kv[1] < kv[2] < kv[3], (profile, kv))

    def test_new_format_is_one_line(self):
        with mock.patch.dict(wiz.KV_FORMATS, {"sjkvarn33": wiz.KvFormat(3, 3, "-ctk sjkvarn3 -ctv sjkvarn3")}):
            p = plan("--profile", "hybrid-27b", "--kv-format", "sjkvarn33")
            self.assertIn("-ctk sjkvarn3 -ctv sjkvarn3", p["commands"][-1]["commands"][0])
        self.assertLess(p["kv"]["total_mib"], plan("--profile", "hybrid-27b")["kv"]["total_mib"])

    def test_metadata_factor_scales_metadata_only(self):
        doubled = wiz.KvFormat(4, 4, "", metadata_overhead_factor=2.0)
        self.assertEqual(wiz.sjkvarn_record_bytes(256, doubled) - wiz.sjkvarn_record_bytes(256, wiz.KV_FORMATS["sjkvarn44"]), 6 * 256 + 6 * 128)

    def test_54_is_planned_but_not_launched_on_this_runtime(self):
        p = plan("--profile", "hybrid-27b", "--kv-format", "sjkvarn54")
        self.assertIn("KV_FORMAT_RUNTIME", codes(p))
        self.assertIn("-ctk sjkvarn4 -ctv sjkvarn4", p["commands"][-1]["commands"][0])
        self.assertIn("-ctk sjkvarn5 -ctv sjkvarn4", p["commands"][-1]["alternative"]["command"])

    def test_mla_and_odd_heads_fall_back_to_q8(self):
        p = plan("--profile", "dense-8b", "--ctx", "32k", "--kv-lora-rank", "512", "--rope-dim", "64")
        self.assertEqual(p["kv"]["format"], "q8_0")
        self.assertIn("KV_FORMAT_FALLBACK", codes(p))
        self.assertAlmostEqual(p["kv"]["total_mib"], 36 * 576 * 34 / 32 * 32768 / wiz.MIB, places=2)
        self.assertEqual(plan("--profile", "dense-8b", "--ctx", "8k", "--head-dim", "96")["kv"]["format"], "q8_0")

    def test_tiered_kv_moves_sealed_body_to_host(self):
        base, tier = plan("--profile", "hybrid-27b"), plan("--profile", "hybrid-27b", "--tiered-kv")
        self.assertAlmostEqual(tier["kv"]["offloaded_to_host_mib"], base["kv"]["global_sealed_mib"] / 2, places=2)
        self.assertIn("--kv-tier on", tier["commands"][-1]["commands"][0])


class VramCaps(unittest.TestCase):
    def test_caps(self):
        headed = {8: 7168, 10: 9216, 12: 11264, 16: 15360, 24: 23552}
        headless = {8: 7692, 10: 9740, 12: 11788, 16: 15884, 24: 24076}
        for gib in headed:
            self.assertEqual(wiz.usable_vram_mib(gib * 1024, True), headed[gib])
            self.assertEqual(wiz.usable_vram_mib(gib * 1024, False), headless[gib])

    def test_two_24g_cards(self):
        p = plan("--profile", "hybrid-27b", "--gpu-count", "2")
        self.assertEqual(p["hardware"]["usable_mib_total"], 47104)
        self.assertEqual(p["budget"]["compute_mib"], 2 * 768)

    def test_compute_scratch(self):
        self.assertEqual(wiz.compute_scratch_mib(12288, 1, 512), 512)
        self.assertEqual(wiz.compute_scratch_mib(16384, 1, 2048), 768)
        self.assertGreater(wiz.compute_scratch_mib(24576, 4, 512), 768)
        self.assertGreater(wiz.compute_scratch_mib(24576, 1, 4096), 768)

    def test_size_parsing(self):
        for text in ("24g", "24", "24GiB", "24576", "24576m"):
            self.assertEqual(wiz.parse_vram_mib(text), 24576)
        self.assertEqual(wiz.parse_tokens("256k"), 262144)
        for bad in ("", "-1", "0", "24x", "nan"):
            self.assertRaises(wiz.PlanError, wiz.parse_vram_mib, bad)
            self.assertRaises(wiz.PlanError, wiz.parse_tokens, bad)

    def test_budget_adds_up(self):
        for profile in wiz.MODEL_PROFILES:
            b = plan("--profile", profile, "--ctx", "64k")["budget"]
            used = sum(b[k] for k in ("kv_mib", "compute_mib", "drafter_mib", "embedding_gpu_mib", "structural_mib", "header_mib"))
            self.assertAlmostEqual(b["usable_mib"] - used, b["available_for_core_weights_mib"], places=2)
            self.assertGreaterEqual(b["slack_mib"], -0.01)


class Drafters(unittest.TestCase):
    def test_each_drafter_is_subtracted(self):
        base = plan("--profile", "moe-35b-a3b")["budget"]["available_for_core_weights_mib"]
        for name, weights, has_kv in (("none", 0, False), ("mtp", 420, True), ("dflash2", 2300, True), ("selfdraft", 500, False)):
            p = plan("--profile", "moe-35b-a3b", "--drafter", name)
            self.assertEqual(p["drafter"]["weights_mib"], weights)
            self.assertEqual(p["drafter"]["kv_mib"] > 0, has_kv)
            self.assertAlmostEqual(base - p["budget"]["available_for_core_weights_mib"], p["drafter"]["total_mib"], places=2)

    def test_dflash2_kv_grows_with_context(self):
        kv = [plan("--profile", "hybrid-27b", "--drafter", "dflash2", "--ctx", c)["drafter"]["kv_mib"] for c in ("64k", "128k")]
        self.assertGreater(kv[1], 1.5 * kv[0])

    def test_selfdraft_warns_only_with_spilled_experts(self):
        p = plan("--profile", "moe-95b-a7b", "--drafter", "selfdraft")
        hit = [w for w in p["warnings"] if w["code"] == "SELFDRAFT_CPU_SPILLED_MOE"]
        self.assertEqual([w["severity"] for w in hit], ["high"])
        self.assertIn("Do NOT pair self-draft with CPU-spilled MoE", hit[0]["message"])
        self.assertNotIn("SELFDRAFT_CPU_SPILLED_MOE", codes(plan("--profile", "moe-35b-a3b", "--drafter", "selfdraft")))
        self.assertNotIn("SELFDRAFT_CPU_SPILLED_MOE", codes(plan("--profile", "hybrid-27b", "--drafter", "selfdraft")))


class Sizing(unittest.TestCase):
    def test_explicit_bpw(self):
        p = plan("--profile", "hybrid-27b", "--bpw", "4.7")
        self.assertEqual((p["recommendation"]["bpw"], p["recommendation"]["preset"]), (4.7, None))
        self.assertTrue(any("--bpw 4.70" in c for c in all_commands(p)))
        self.assertEqual(plan("--profile", "hybrid-27b", WRONG_BPW_FLAG, "4.6")["recommendation"]["preset"], "balanced46")
        self.assertEqual(plan("--profile", "hybrid-27b", "--bpw", "6.5")["status"], "OOM_REFUSAL")
        self.assertEqual(plan("--profile", "hybrid-27b", "--bpw", "1.5")["status"], "OOM_REFUSAL")

    def test_target_file(self):
        p = plan("--profile", "hybrid-27b", "--target-file-gib", "14")
        self.assertAlmostEqual(p["recommendation"]["file_size_gib"], 14, places=3)
        self.assertTrue(any(f"--target-bytes {14 * wiz.GIB}" in c for c in all_commands(p)))

    def test_presets(self):
        self.assertEqual(wiz.match_preset(3.52, "general", False), "small35")
        self.assertEqual(wiz.match_preset(4.7, "agentic", False), "agentic")
        self.assertIsNone(wiz.match_preset(4.55, "general", False))
        self.assertIsNone(wiz.match_preset(5.2, "general", False))
        with open(os.path.join(HERE, "llama_amp_quantize_main.cpp"), encoding="utf-8") as f:
            found = dict(re.findall(r'preset_name == "(\w+)"\) \{\s*preset_bpw\s*=\s*([\d.]+);', f.read()))
        self.assertEqual({k: float(v) for k, v in found.items()}, {k: v.bpw for k, v in wiz.PRESETS.items()})

    def test_fp4_source_is_not_upsized(self):
        p = plan("--profile", "dense-8b", "--source-format", "mxfp4", "--ctx", "32k")
        self.assertLessEqual(p["recommendation"]["bpw"], 4.25)

    def test_host_embd_does_nothing_when_tied(self):
        p = plan("--profile", "dense-8b", "--ctx", "32k", "--tied-embeddings", "--host-embd")
        self.assertIn("HOST_EMBD_TIED", codes(p))
        self.assertFalse(p["recommendation"]["host_embd"])
        self.assertGreater(p["budget"]["embedding_gpu_mib"], 0)


class JsonAndCommands(unittest.TestCase):
    KEYS = {"schema_version": str, "status": str, "reason": str, "model": dict, "hardware": dict, "runtime": dict, "kv": dict, "drafter": dict,
            "budget": dict, "recommendation": dict, "moe": (dict, type(None)), "calibration": dict, "calibration_methods": list,
            "recommended_calibration": dict, "commands": list, "warnings": list, "suggestions": list}
    CASES = (
        ("--profile", "dense-30b-swa", "--vram", "24g"),
        ("--profile", "hybrid-27b", "--vram", "12g", "--ctx", "64k", "--host-embd", "--drafter", "mtp"),
        ("--profile", "moe-95b-a7b", "--vram", "24g", "--drafter", "dflash2"),
        ("--profile", "hybrid-27b", "--encode-gpu-count", "4", "--workload", "agentic", "--cal-preset", "de-1m"),
        ("--profile", "hybrid-27b", "--encode-machines", "2", "--kv-format", "sjkvarn54", "--tiered-kv"),
        ("--profile", "hybrid-27b", "--calib-file", "my corpus.txt", "--target-file-gib", "15", "--embd-fmt", "q6_k"),
    )

    def test_cli_json_schema_and_determinism(self):
        args = ("--json", "--profile", "moe-95b-a7b", "--drafter", "selfdraft")
        a, b = run_cli(*args), run_cli(*args)
        self.assertEqual((a.returncode, a.stderr), (0, ""))
        self.assertEqual(a.stdout, b.stdout)
        p = json.loads(a.stdout)
        self.assertEqual(set(p), set(self.KEYS))
        for key, kind in self.KEYS.items():
            self.assertIsInstance(p[key], kind, key)
        self.assertIn(p["status"], {"OK", "TIGHT", "MOE_STREAMING", "OOM_REFUSAL"})
        for s in p["commands"]:
            self.assertEqual(set(s), {"id", "title", "optional", "commands", "note", "alternative"})
        self.assertEqual([s["id"] for s in p["commands"]], ["stage0_sketch", "stage1_calibrate", "stage2_plan", "stage2_encode", "stage2b_score_unpolished",
                                                              "stage3_polish_trial", "stage3_release", "stage4_fit_check"])

    def test_every_emitted_flag_exists(self):
        known = {tool: source_flags(tool) for tool in TOOL_SOURCES}
        for case in self.CASES:
            for command in all_commands(plan(*case)):
                self.assertNotIn(WRONG_BPW_FLAG, command)
                tool, flags = command_flags(command)
                if tool in known:
                    unknown = set(flags) - known[tool] - (SIBLING_FLAGS if tool.startswith("llama-amp-") else set())
                    self.assertEqual(unknown, set(), command)
                else:
                    self.assertIn(tool, ("cp", "nvidia-smi"))

    def test_release_pass_is_not_a_draft_and_reuses_the_recipe(self):
        for case in self.CASES:
            stages = {s["id"]: s["commands"] for s in plan(*case)["commands"]}
            draft, release = stages["stage2_encode"][-1], stages["stage3_release"][0]
            self.assertIn("--draft-encode", draft)
            self.assertIn("--keep-work", draft)
            self.assertNotIn("--draft-encode", release)
            self.assertIn("--yaqa ", release)
            self.assertIn("--kl-polish", release)
            self.assertEqual(draft.split(" --quality")[0], release.split(" --quality")[0])
            self.assertEqual(re.search(r"--work-dir (\S+)", draft).group(1), re.search(r"--work-dir (\S+)", release).group(1))
            self.assertIn("--check-release", stages["stage3_release"][1])

    def test_multi_gpu_and_sharding(self):
        p = plan("--profile", "hybrid-27b", "--encode-gpu-count", "4")
        self.assertTrue(any("--gpus 0,1,2,3" in c for c in all_commands(p)))
        p = plan("--profile", "hybrid-27b", "--encode-gpu-count", "2", "--encode-machines", "2")
        encode = next(s for s in p["commands"] if s["id"] == "stage2_encode")["commands"]
        workers = [c for c in encode if "--shard-worker" in c]
        self.assertEqual([re.search(r"--shard-worker (\d+ \d+)", c).group(1) for c in workers], ["4 0", "4 1", "4 2", "4 3"])
        self.assertTrue(all("--yaqa-file" in c for c in workers))  # the encoder requires shared factors for sharded YAQA

    def test_calibration_hardware_choice(self):
        two = plan("--profile", "hybrid-27b", "--encode-gpu-count", "2")
        self.assertTrue(two["calibration"]["calibrate_from_q8_0"])
        self.assertTrue(any("--allow-cross-precision-cal" in c for c in all_commands(two)))
        big = plan("--profile", "hybrid-27b", "--encode-vram", "96g")
        self.assertFalse(big["calibration"]["calibrate_from_q8_0"])
        self.assertFalse(any("--allow-cross-precision-cal" in c for c in all_commands(big)))

    def test_human_table_and_lists(self):
        r = run_cli("--profile", "dense-30b-swa")
        self.assertEqual(r.returncode, 0)
        self.assertIn("AmpInteger+ plan: OK", r.stdout)
        for flag, key in (("--list-presets", "presets"), ("--list-kv-formats", "kv_formats"), ("--list-cal-packs", "cal_packs"), ("--list-drafters", "drafters")):
            r = run_cli(flag, "--json")
            self.assertEqual(r.returncode, 0)
            self.assertIn(key, json.loads(r.stdout))

    def test_interactive(self):
        answers = ["moe-35b-a3b", "12g", "", "no", "128k", "", "", "mtp", "agentic", "cantonese-1m", "", "2", ""]
        r = run_cli("--interactive", "--json", stdin="\n".join(answers) + "\n")
        self.assertEqual(r.returncode, 0, r.stderr)
        p = json.loads(r.stdout)
        self.assertEqual((p["hardware"]["usable_mib_total"], p["runtime"]["ctx_per_user"], p["drafter"]["name"]), (11788, 131072, "mtp"))
        self.assertEqual(p["calibration"]["preset"], "yue-1m")
        self.assertEqual(run_cli("--interactive", stdin="").returncode, 2)


class Refusals(unittest.TestCase):
    def test_structured_refusal(self):
        r = run_cli("--json", "--profile", "hybrid-27b", "--vram", "8g", "--ctx", "256k", "--drafter", "dflash2", "--kv-format", "f16")
        self.assertEqual(r.returncode, 3)
        p = json.loads(r.stdout)
        self.assertEqual(p["status"], "OOM_REFUSAL")
        self.assertIn("OOM_REFUSAL", codes(p))
        self.assertTrue(p["reason"])
        self.assertIsNone(p["recommendation"])
        self.assertEqual(p["commands"], [])
        flags = " ".join(s["flags"] for s in p["suggestions"])
        for want in ("--kv-format sjkvarn44", "--host-embd", "--drafter none", "--headless", "--gpu-count 2", "--ctx "):
            self.assertIn(want, flags)

    def test_suggestions_hold_when_applied(self):
        p = plan("--profile", "dense-30b-swa", "--vram", "10g")
        tried = 0
        for s in p["suggestions"]:
            again = plan("--profile", "dense-30b-swa", "--vram", "10g", *s["flags"].split())
            self.assertEqual(again["status"], s["resulting_status"], s["flags"])
            tried += 1
        self.assertGreater(tried, 3)

    def test_bad_input(self):
        for argv in ([], ["--profile", "dense-8b", "--vram", "huge"], ["--inspect-gguf", "/nonexistent.gguf"], ["--profile", "dense-8b", "--cal-preset", "xx-1m"],
                     ["--profile", "dense-8b", "--n-swa-layers", "99"]):
            r = run_cli("--json", *argv)
            self.assertEqual(r.returncode, 2, argv)
            self.assertEqual(json.loads(r.stdout)["status"], "INPUT_ERROR")


class InspectConfig(unittest.TestCase):
    def inspect(self, cfg, *argv):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "config.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(cfg, f)
            return plan("--inspect-config", path, *argv)

    DENSE = {"num_hidden_layers": 4, "hidden_size": 1024, "intermediate_size": 4096, "num_attention_heads": 8, "num_key_value_heads": 2,
             "vocab_size": 1000, "tie_word_embeddings": False}

    def test_dense(self):
        m = self.inspect(self.DENSE)["model"]
        self.assertEqual(m["params"]["core_trunk"], 4 * (1024 * 128 * (8 * 2 + 2 * 2) + 3 * 1024 * 4096))
        self.assertEqual((m["params"]["embedding"], m["params"]["output_head"], m["head_dim"]), (1024000, 1024000, 128))
        self.assertEqual(self.inspect({**self.DENSE, "tie_word_embeddings": True})["model"]["params"]["output_head"], 0)

    def test_moe(self):
        m = self.inspect({**self.DENSE, "num_local_experts": 16, "num_experts_per_tok": 2, "moe_intermediate_size": 512, "first_k_dense_replace": 1})["model"]
        self.assertEqual(m["params"]["routed_experts"], 3 * 16 * 3 * 1024 * 512)
        self.assertEqual(m["params"]["total"] - m["params"]["active"], m["params"]["routed_experts"] * 14 // 16)

    def test_hybrid_in_nested_text_config(self):
        text = {**self.DENSE, "num_hidden_layers": 8, "head_dim": 256, "full_attention_interval": 4, "linear_num_value_heads": 8,
                "linear_num_key_heads": 4, "linear_key_head_dim": 64, "linear_value_head_dim": 64, "linear_conv_kernel_dim": 4}
        p = self.inspect({"model_type": "some-vlm", "text_config": text, "vision_config": {"hidden_size": 9999}})
        self.assertEqual((p["model"]["layers"]["global"], p["model"]["layers"]["recurrent"]), (2, 6))
        self.assertAlmostEqual(p["kv"]["recurrent_mib"], 6 * wiz.gdn_state_bytes(64, 64, 4, 8, 4) / wiz.MIB, places=3)

    def test_sliding_window(self):
        types = ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"]
        cfg = {**self.DENSE, "sliding_window": 512, "layer_types": types}
        self.assertEqual(self.inspect(cfg)["model"]["layers"], {"global": 1, "swa": 3, "recurrent": 0, "swa_window": 512})
        cfg = {**self.DENSE, "sliding_window": 512, "use_sliding_window": False}
        self.assertEqual(self.inspect(cfg)["model"]["layers"]["swa"], 0)

    def test_mla(self):
        p = self.inspect({**self.DENSE, "kv_lora_rank": 512, "qk_rope_head_dim": 64, "qk_nope_head_dim": 128, "v_head_dim": 128})
        self.assertEqual((p["model"]["mla_width"], p["kv"]["format"]), (576, "q8_0"))

    def test_rejects_garbage(self):
        for cfg in ([], {}, {**self.DENSE, "hidden_size": "big"}, {**self.DENSE, "num_hidden_layers": -1}, {**self.DENSE, "layer_types": ["full_attention"]}):
            self.assertRaises(wiz.PlanError, self.inspect, cfg)

    def test_manual_model(self):
        p = plan("--total-params-b", "7", "--n-layers", "32", "--n-embd", "4096", "--n-head-kv", "8", "--head-dim", "128", "--vocab-size", "32000", "--ctx", "32k")
        self.assertEqual(p["model"]["params"]["total"], 7_000_000_000)
        p = plan("--profile", "moe-35b-a3b", "--total-params-b", "40", "--active-params-b", "4")
        self.assertAlmostEqual(p["model"]["params"]["active"] / 1e9, 4, places=3)


def gguf_string(s: str) -> bytes:
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def write_gguf(path: str, kv: list[tuple], tensors: list[tuple], version: int = 3) -> None:
    """kv: (key, type id, value); an array value is (element type, items). tensors: (name, dims, ggml type)."""
    codes_ = {4: "<I", 5: "<i", 6: "<f", 7: "<?"}
    out = b"GGUF" + struct.pack("<IQQ", version, len(tensors), len(kv))
    for key, kind, value in kv:
        out += gguf_string(key) + struct.pack("<I", kind)
        if kind == 8:
            out += gguf_string(value)
        elif kind == 9:
            etype, items = value
            out += struct.pack("<IQ", etype, len(items)) + b"".join(gguf_string(x) if etype == 8 else struct.pack(codes_[etype], x) for x in items)
        else:
            out += struct.pack(codes_[kind], value)
    for name, dims, ttype in tensors:
        out += gguf_string(name) + struct.pack(f"<I{len(dims)}QIQ", len(dims), *dims, ttype, 0)
    with open(path, "wb") as f:
        f.write(out)


class InspectGguf(unittest.TestCase):
    KV = [
        ("general.architecture", 8, "toy"), ("general.name", 8, "Toy MoE"), ("toy.block_count", 4, 5), ("toy.nextn_predict_layers", 4, 1),
        ("toy.embedding_length", 4, 512), ("toy.attention.head_count", 4, 4), ("toy.attention.head_count_kv", 9, (5, [2, 2, 0, 2, 2])),
        ("toy.attention.key_length", 4, 256), ("toy.attention.value_length", 4, 256), ("toy.attention.sliding_window", 4, 1024),
        ("toy.attention.sliding_window_pattern", 9, (7, [True, True, False, False, False])), ("toy.expert_count", 4, 8), ("toy.expert_used_count", 4, 2),
        ("tokenizer.ggml.tokens", 9, (8, ["a", "bb", "ccc"])),
    ]
    TENSORS = [
        ("token_embd.weight", (512, 1000), 30), ("output.weight", (512, 1000), 30), ("output_norm.weight", (512,), 0),
        ("blk.0.attn_q.weight", (512, 1024), 30), ("blk.0.ffn_gate_inp.weight", (512, 8), 30), ("blk.0.ffn_up_exps.weight", (512, 256, 8), 30),
        ("blk.0.ffn_up_shexp.weight", (512, 256), 30), ("blk.4.attn_q.weight", (512, 1024), 30),
    ]

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = os.path.join(self.dir.name, "toy.gguf")

    def test_exact_counts_and_layers(self):
        for version in (2, 3):
            write_gguf(self.path, self.KV, self.TENSORS, version)
            m = wiz.spec_from_gguf(self.path)
            self.assertEqual((m.trunk_params, m.expert_params, m.router_params, m.mtp_params), (512 * 1024 + 512 * 256, 512 * 256 * 8, 512 * 8, 512 * 1024))
            self.assertEqual((m.embd_params, m.head_params, m.structural_bytes, m.vocab_size), (512000, 512000, 2048, 3))
            self.assertEqual((m.n_global, m.n_swa, m.n_recurrent), (1, 2, 1))  # block 4 is the MTP head
            self.assertEqual((m.global_kv_heads, m.swa_kv_heads, m.swa_window, m.source_format), (2, 4, 1024, "bf16"))

    def test_plan_uses_the_file_path(self):
        write_gguf(self.path, self.KV, self.TENSORS)
        p = plan("--inspect-gguf", self.path, "--ctx", "8k")
        self.assertEqual(p["status"], "OK")
        self.assertIn(self.path, p["commands"][1]["commands"][0])

    def test_scalar_keys_full_attention_interval_and_mla(self):
        kv = [("general.architecture", 8, "toy"), ("toy.block_count", 4, 8), ("toy.embedding_length", 4, 512), ("toy.attention.head_count", 4, 4),
              ("toy.attention.head_count_kv", 4, 2), ("toy.full_attention_interval", 4, 4), ("toy.attention.key_length_mla", 4, 32),
              ("toy.attention.value_length_mla", 4, 32), ("toy.attention.kv_lora_rank", 4, 512), ("toy.rope.dimension_count", 4, 64)]
        write_gguf(self.path, kv, self.TENSORS)
        m = wiz.spec_from_gguf(self.path)
        self.assertEqual((m.n_global, m.n_recurrent, m.mla_width), (2, 6, 576))

    def test_malformed_files_fail_cleanly(self):
        write_gguf(self.path, self.KV, self.TENSORS)
        with open(self.path, "rb") as f:
            good = f.read()
        bad = {
            "magic": b"GGML" + good[4:],
            "version": good[:4] + struct.pack("<I", 99) + good[8:],
            "tensor count": good[:8] + struct.pack("<Q", 1 << 60) + good[16:],
            "metadata count": good[:16] + struct.pack("<Q", 1 << 60) + good[24:],
            "key length": good[:24] + struct.pack("<Q", 1 << 62) + good[32:],
            "empty": b"",
        }
        for what, data in bad.items():
            with self.subTest(what=what), open(self.path, "wb") as f:
                f.write(data)
                f.flush()
                self.assertRaises(wiz.PlanError, wiz.spec_from_gguf, self.path)
        for cut in range(0, len(good), 7):
            with open(self.path, "wb") as f:
                f.write(good[:cut])
            self.assertRaises(wiz.PlanError, wiz.spec_from_gguf, self.path)
        write_gguf(self.path, self.KV, [("blk.0.attn_q.weight", (1 << 40, 1 << 40), 30)])
        self.assertRaises(wiz.PlanError, wiz.spec_from_gguf, self.path)


class CalibrationPacks(unittest.TestCase):
    LANGS = ["zh-hans", "yue", "es", "ru", "ja", "ko", "fr", "de", "it", "ar"]

    def test_all_20_packs(self):
        packs = wiz.all_cal_packs()
        self.assertEqual([p["preset"] for p in packs], [f"{lang}-{size}" for lang in self.LANGS for size in ("1m", "4m")])
        for p in packs:
            small = p["preset"].endswith("1m")
            self.assertEqual((p["tokens"], p["cal_tier"], p["yaqa_tokens"]), (1048576, "standard", 262144) if small else (4194304, "moe4m", 1048576))
            lang, size = p["preset"].rsplit("-", 1)
            self.assertEqual(p["rel_path"], f"{lang}/calib_{lang}_{size}.txt")
            self.assertEqual(p["alt_file"], f"calib_{lang}_{size}.txt")
            self.assertIn("54% primary", p["mix"])

    def test_mixes_add_up(self):
        self.assertEqual(sum(map(int, re.findall(r"(\d+)%", wiz.EN_MIX))), 100)
        inner = re.search(r"\((.*?)\)", wiz.PRIMARY_MIX).group(1)
        self.assertEqual(sum(map(int, re.findall(r"(\d+)%", inner))), 54)

    def test_aliases(self):
        for alias, want in (("cantonese-1m", "yue-1m"), ("mandarin-4m", "zh-hans-4m"), ("zh_CN-1m", "zh-hans-1m"), ("zh-hk-4m", "yue-4m"), ("jp-1m", "ja-1m"),
                            ("KR-4m", "ko-4m"), ("arb-1m", "ar-1m"), ("german-4m", "de-4m")):
            self.assertEqual(wiz.cal_pack_info(alias)["preset"], want)
        for bad in ("en", "en-1m", "en-4m", "default-1m", "en-2m", "klingon-1m", ""):
            self.assertRaises(wiz.PlanError, wiz.cal_pack_info, bad)

    def test_defaults_fallback_and_custom_text(self):
        d8 = plan("--profile", "dense-8b", "--ctx", "32k")
        self.assertIsNone(d8["calibration"]["preset"])
        self.assertEqual(d8["calibration"]["cal_tier"], "standard")
        p = plan("--profile", "moe-35b-a3b", "--cal-pack-dir", "/packs")
        self.assertIsNone(p["calibration"]["preset"])
        self.assertEqual(p["calibration"]["cal_tier"], "moe4m")
        stage = next(s for s in p["commands"] if s["id"] == "stage1_calibrate")
        self.assertNotIn("--cal-preset", stage["commands"][0])
        self.assertIn("--cal-tier moe4m", stage["commands"][0])
        self.assertIn("-f calib.txt", stage["alternative"]["command"])
        de = plan("--profile", "moe-35b-a3b", "--cal-preset", "de-4m", "--cal-pack-dir", "/packs")
        self.assertEqual(de["calibration"]["preset"], "de-4m")
        de_stage = next(s for s in de["commands"] if s["id"] == "stage1_calibrate")
        self.assertIn("--cal-preset de-4m --cal-pack-dir /packs", de_stage["commands"][0])
        self.assertIn("-f /packs/de/calib_de_4m.txt", de_stage["alternative"]["command"])
        c = plan("--profile", "dense-8b", "--ctx", "32k", "--calib-file", "med de.txt")
        self.assertIsNone(c["calibration"]["preset"])
        self.assertTrue(any("-f 'med de.txt'" in x for x in all_commands(c)))
        guidance = " ".join(c["calibration"]["custom_mix_guidance"])
        for want in ("50-55%", "25-30%", "15-20%", "German", "C++", "evaluation text", "chain-of-thought"):
            self.assertIn(want, guidance)

    def test_calibration_methods_and_recommendations(self):
        dense8 = plan("--profile", "dense-8b", "--vram", "24g", "--ctx", "64k")
        ids = [m["id"] for m in dense8["calibration_methods"]]
        self.assertEqual(ids, ["stage1_diag_probes", "full_hessian_1m", "full_hessian_4m", "yaqa_two_sided", "kl_polish"])
        for cm in dense8["calibration_methods"]:
            for k in ("name", "artifact", "cli_flags", "typical_map_size", "relative_cost", "quality_role", "tradeoffs", "best_for"):
                self.assertTrue(cm[k], (cm["id"], k))

        rc8 = dense8["recommended_calibration"]
        self.assertEqual(rc8["model_class"], "3B-14B dense")
        self.assertEqual(rc8["hessian_method"], "full_hessian_1m")
        self.assertEqual(rc8["yaqa_priority"], "recommended")
        self.assertIn("unpolished", rc8["kl_polish_guidance"].lower())
        self.assertEqual(len(rc8["starter_recommendations"]), 3)

        h27_tight = plan("--profile", "hybrid-27b", "--vram", "12g", "--ctx", "64k", "--host-embd")
        rc27 = h27_tight["recommended_calibration"]
        self.assertEqual(rc27["model_class"], "27B-35B dense or MoE")
        self.assertEqual(rc27["hessian_method"], "full_hessian_1m")
        self.assertEqual(rc27["yaqa_priority"], "high")
        self.assertTrue(rc27["scout_stage1_first"])
        self.assertEqual(rc27["recommended_pipeline"][0], "stage1_diag_probes")

        moe35 = plan("--profile", "moe-35b-a3b", "--vram", "24g", "--ctx", "64k")
        self.assertEqual(moe35["recommended_calibration"]["hessian_method"], "full_hessian_4m")
        self.assertIn("auto-defaults", moe35["recommended_calibration"]["hessian_rationale"])
        self.assertIn("moe4m", moe35["recommended_calibration"]["hessian_rationale"])

        moe95 = plan("--profile", "moe-95b-a7b", "--vram", "24g", "--ctx", "256k")
        rc95 = moe95["recommended_calibration"]
        self.assertEqual(rc95["model_class"], "70B-95B+ MoE")
        self.assertEqual(rc95["hessian_method"], "full_hessian_4m")
        self.assertEqual(rc95["yaqa_priority"], "high")
        self.assertIn("stage1_diag_probes", rc95["recommended_pipeline"])
        self.assertIn("full_hessian_4m", rc95["recommended_pipeline"])

        table = wiz.render_table(moe95)
        self.assertIn("Calibration method recommendation", table)
        self.assertIn("Calibration method trade-offs", table)
        self.assertIn("Stage-1 Diagonal + Probes", table)

        listed = json.loads(subprocess.check_output([sys.executable, WIZARD, "--list-cal-methods", "--json"], text=True))
        self.assertEqual(len(listed["calibration_methods"]), 5)
        self.assertEqual(len(listed["starter_recommendations"]), 3)


class DocsMatchTheTools(unittest.TestCase):
    DOCS = ("AGENT_SETUP_GUIDE.md", os.path.join("skills", "amp-quant-advisor", "SKILL.md"))

    def test_documented_flags_exist(self):
        parser = wiz.build_parser()
        known = {f for a in parser._actions for f in a.option_strings} | SIBLING_FLAGS
        for tool in TOOL_SOURCES:
            known |= source_flags(tool)
        for doc in self.DOCS:
            with open(os.path.join(HERE, doc), encoding="utf-8") as f:
                text = re.sub(r"https?://\S+", "", f.read())
            used = set(re.findall(r"(?<![\w-])--[a-z][a-z0-9-]*", text)) - {"--query-gpu", "--format"}  # nvidia-smi
            self.assertTrue(used)
            self.assertEqual(used - known, set(), doc)

    def test_python_files_are_ascii(self):
        for name in ("amp_plan_wizard.py", "test_amp_plan_wizard.py"):
            with open(os.path.join(HERE, name), "rb") as f:
                self.assertTrue(f.read().isascii(), name)

    def test_main_in_process(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(wiz.main(["--profile", "dense-8b", "--ctx", "32k", "--json"]), 0)
        self.assertEqual(json.loads(out.getvalue())["schema_version"], wiz.SCHEMA_VERSION)

    def test_dynamic_ub_stays_on_by_default(self):
        default_plan = plan("--profile", "dense-30b-swa", "--vram", "24g", "--ctx", "256k")
        serve_default = next(s for s in default_plan["commands"] if s["id"] == "stage4_fit_check")["commands"][0]
        self.assertNotIn(" -ub ", serve_default)
        explicit_plan = plan("--profile", "dense-30b-swa", "--vram", "24g", "--ctx", "256k", "--ub", "2048")
        serve_explicit = next(s for s in explicit_plan["commands"] if s["id"] == "stage4_fit_check")["commands"][0]
        self.assertIn(" -ub 2048 ", serve_explicit)


if __name__ == "__main__":
    unittest.main()
