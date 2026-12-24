#!/usr/bin/env python3
"""Unit tests for tools/amp-quant/amp_paired_score.py."""

import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().with_name("amp_paired_score.py")
sys.path.insert(0, str(SCRIPT.parent))
import amp_paired_score as aps  # noqa: E402


def write_csv(path: Path, fieldnames, rows) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def base_row(
    pos: int,
    tok: int,
    kld: float,
    same_top: int = 1,
    nll_base: float = 1.0,
    base_margin: float = 1.0,
    base_p_top: float = 0.8,
    flip_p90: int = 0,
    **extra,
):
    row = {
        "pos": pos,
        "tok": tok,
        "kld": kld,
        "nll_base": nll_base,
        "same_top": same_top,
        "base_margin": base_margin,
        "base_p_top": base_p_top,
        "flip_p90": flip_p90,
    }
    row.update(extra)
    return row


class TestPairedScore(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.d = Path(td.name)
        self.fields = [
            "pos",
            "tok",
            "kld",
            "nll_base",
            "same_top",
            "base_margin",
            "base_p_top",
            "flip_p90",
        ]

    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, str(SCRIPT), *args],
            capture_output=True,
            text=True,
        )

    def test_exact_deltas_margin_bins_and_mass_metrics(self):
        fields = self.fields + ["kl_top20", "kl_top100", "kl_p95", "kl_p99"]
        base_rows = [
            # <=0.10: base wrong, cand right (fixed)
            base_row(0, 10, 0.20, same_top=0, base_margin=0.05, base_p_top=0.40, flip_p90=0,
                     kl_top20=0.10, kl_top100=0.15, kl_p95=0.12, kl_p99=0.18),
            # <=0.10: base right, cand wrong (broken)
            base_row(1, 11, 0.10, same_top=1, base_margin=0.10, base_p_top=0.45, flip_p90=0,
                     kl_top20=0.05, kl_top100=0.07, kl_p95=0.06, kl_p99=0.08),
            # 0.10-0.25: base wrong, cand right (fixed)
            base_row(2, 12, 0.30, same_top=0, base_margin=0.20, base_p_top=0.55, flip_p90=0,
                     kl_top20=0.20, kl_top100=0.25, kl_p95=0.22, kl_p99=0.27),
            # 0.25-0.50: base wrong, cand right (fixed)
            base_row(3, 13, 0.12, same_top=0, base_margin=0.40, base_p_top=0.65, flip_p90=0,
                     kl_top20=0.08, kl_top100=0.10, kl_p95=0.09, kl_p99=0.11),
            # >0.50: high-conf flip_p90 fixed
            base_row(4, 14, 0.50, same_top=0, base_margin=1.50, base_p_top=0.95, flip_p90=1,
                     kl_top20=0.35, kl_top100=0.42, kl_p95=0.38, kl_p99=0.46),
            # >0.50: high-conf p90 staying right
            base_row(5, 15, 0.08, same_top=1, base_margin=2.00, base_p_top=0.98, flip_p90=0,
                     kl_top20=0.04, kl_top100=0.06, kl_p95=0.05, kl_p99=0.07),
        ]
        cand_rows = [
            base_row(0, 10, 0.10, same_top=1, base_margin=0.05, base_p_top=0.40, flip_p90=0,
                     kl_top20=0.06, kl_top100=0.08, kl_p95=0.07, kl_p99=0.09),
            base_row(1, 11, 0.14, same_top=0, base_margin=0.10, base_p_top=0.45, flip_p90=0,
                     kl_top20=0.07, kl_top100=0.10, kl_p95=0.08, kl_p99=0.12),
            base_row(2, 12, 0.18, same_top=1, base_margin=0.20, base_p_top=0.55, flip_p90=0,
                     kl_top20=0.11, kl_top100=0.14, kl_p95=0.12, kl_p99=0.16),
            base_row(3, 13, 0.10, same_top=1, base_margin=0.40, base_p_top=0.65, flip_p90=0,
                     kl_top20=0.06, kl_top100=0.08, kl_p95=0.07, kl_p99=0.09),
            base_row(4, 14, 0.20, same_top=1, base_margin=1.50, base_p_top=0.95, flip_p90=0,
                     kl_top20=0.14, kl_top100=0.17, kl_p95=0.15, kl_p99=0.19),
            base_row(5, 15, 0.06, same_top=1, base_margin=2.00, base_p_top=0.98, flip_p90=0,
                     kl_top20=0.03, kl_top100=0.04, kl_p95=0.04, kl_p99=0.05),
        ]
        bp = self.d / "base.csv"
        cp = self.d / "cand.csv"
        jp = self.d / "report.json"
        write_csv(bp, fields, base_rows)
        write_csv(cp, fields, cand_rows)

        res = self.run_cli("--base", str(bp), "--cand", str(cp), "--block-size", "2", "--n-boot", "200", "--seed", "7", "--json-out", str(jp))
        self.assertEqual(res.returncode, 0, res.stderr)
        rep = json.loads(jp.read_text(encoding="utf-8"))

        self.assertEqual(rep["mass_metrics_present"], ["kl_top20", "kl_top100", "kl_p95", "kl_p99"])
        self.assertAlmostEqual(rep["metrics"]["kld"]["base_mean"], 1.30 / 6.0, places=9)
        self.assertAlmostEqual(rep["metrics"]["kld"]["cand_mean"], 0.78 / 6.0, places=9)
        self.assertAlmostEqual(rep["metrics"]["kld"]["delta"], -0.52 / 6.0, places=9)
        self.assertAlmostEqual(rep["metrics"]["kl_top20"]["delta"], (0.47 - 0.82) / 6.0, places=9)
        self.assertAlmostEqual(rep["metrics"]["kl_p99"]["delta"], (0.70 - 1.17) / 6.0, places=9)

        t1 = rep["top1_overall"]
        self.assertEqual((t1["fixed"], t1["broken"], t1["net_fixed"]), (4, 1, 3))
        self.assertEqual((rep["margin_stratified"]["<=0.10"]["fixed"], rep["margin_stratified"]["<=0.10"]["broken"]), (1, 1))
        self.assertEqual(rep["margin_stratified"]["0.10-0.25"]["net_fixed"], 1)
        self.assertEqual(rep["margin_stratified"]["0.25-0.50"]["net_fixed"], 1)
        self.assertEqual(rep["margin_stratified"][">0.50"]["net_fixed"], 1)

        fp = rep["flip_p90"]
        self.assertEqual((fp["n_p90"], fp["base_flips"], fp["cand_flips"], fp["fixed"], fp["broken"]), (2, 1, 0, 1, 0))
        self.assertAlmostEqual(fp["base_rate_pct"], 50.0, places=9)

    def test_alignment_failures_loud(self):
        r0 = [base_row(0, 1, 0.1), base_row(1, 2, 0.2)]
        bp = self.d / "b.csv"
        cp = self.d / "c.csv"
        write_csv(bp, self.fields, r0)

        cases = [
            ("pos mismatch", [base_row(0, 1, 0.1), base_row(9, 2, 0.2)]),
            ("tok mismatch", [base_row(0, 1, 0.1), base_row(1, 99, 0.2)]),
            ("row count mismatch", [base_row(0, 1, 0.1)]),
            ("teacher nll_base mismatch", [base_row(0, 1, 0.1, nll_base=1.5), base_row(1, 2, 0.2)]),
            ("non-finite kld", [base_row(0, 1, float("nan")), base_row(1, 2, 0.2)]),
            ("duplicate pos", [base_row(0, 1, 0.1), base_row(0, 2, 0.2)]),
        ]
        for label, bad_rows in cases:
            with self.subTest(label):
                write_csv(cp, self.fields, bad_rows)
                if label == "duplicate pos":
                    write_csv(bp, self.fields, bad_rows)
                else:
                    write_csv(bp, self.fields, r0)
                res = self.run_cli("--base", str(bp), "--cand", str(cp))
                self.assertNotEqual(res.returncode, 0, f"expected failure for {label}")
                self.assertIn("ERROR:", res.stderr)

    def test_outlier_share_and_sign_flip(self):
        # 5 tokens where cand is slightly worse (+0.1 each = +0.5),
        # plus 1 huge token where cand is much better (-1.0).
        # Total delta = -0.5; token 5 accounts for -1.0 / -0.5 = 200% and flips sign when removed.
        base_rows = [base_row(i, 100 + i, 0.2) for i in range(5)] + [base_row(5, 105, 1.5)]
        cand_rows = [base_row(i, 100 + i, 0.3) for i in range(5)] + [base_row(5, 105, 0.5)]
        bp = self.d / "bo.csv"
        cp = self.d / "co.csv"
        write_csv(bp, self.fields, base_rows)
        write_csv(cp, self.fields, cand_rows)

        rep = aps.compute_paired_report([bp], [cp], block_size=2, n_boot=100, seed=0)
        self.assertTrue(rep["outliers"]["any_token_sign_flip"])
        self.assertTrue(rep["outliers"]["any_block_sign_flip"])
        top = rep["outliers"]["top_tokens"][0]
        self.assertEqual((top["pos"], top["tok"]), (5, 105))
        self.assertAlmostEqual(top["share_of_total_delta_pct"], 200.0, places=9)
        self.assertAlmostEqual(top["loo_delta"], 0.1, places=9)
        self.assertTrue(top["sign_flip"])

        top_blk = rep["outliers"]["top_blocks"][0]
        self.assertEqual(top_blk["block_idx"], 2)
        self.assertAlmostEqual(top_blk["share_of_total_delta_pct"], 180.0, places=9)
        self.assertTrue(top_blk["sign_flip"])

    def test_bootstrap_determinism_and_identical_zero_ci(self):
        rows = [base_row(i, 50 + i, 0.01 * (i % 5)) for i in range(16)]
        bp = self.d / "idb.csv"
        cp = self.d / "idc.csv"
        write_csv(bp, self.fields, rows)
        write_csv(cp, self.fields, rows)

        rep1 = aps.compute_paired_report([bp], [cp], block_size=4, n_boot=300, seed=42)
        rep2 = aps.compute_paired_report([bp], [cp], block_size=4, n_boot=300, seed=42)
        self.assertEqual(rep1["block_bootstrap_95ci"], rep2["block_bootstrap_95ci"])
        self.assertEqual(rep1["block_bootstrap_95ci"]["kld_delta"]["ci95_lo"], 0.0)
        self.assertEqual(rep1["block_bootstrap_95ci"]["kld_delta"]["ci95_hi"], 0.0)

    def test_whole_prompt_group_col_bootstrap(self):
        fields = self.fields + ["prompt_id"]
        base_rows = []
        cand_rows = []
        # Two prompts reusing pos 0..3; opposite signs -> wide whole-prompt CI spanning 0.
        for i in range(4):
            base_rows.append(base_row(i, i, 0.2, prompt_id="p0"))
            cand_rows.append(base_row(i, i, 0.1, prompt_id="p0"))
        for i in range(4):
            base_rows.append(base_row(i, i, 0.2, prompt_id="p1"))
            cand_rows.append(base_row(i, i, 0.3, prompt_id="p1"))
        bp = self.d / "gb.csv"
        cp = self.d / "gc.csv"
        write_csv(bp, fields, base_rows)
        write_csv(cp, fields, cand_rows)

        rep = aps.compute_paired_report([bp], [cp], block_size=2, n_boot=500, seed=1, group_col="prompt_id")
        gc = rep["group_bootstrap_95ci"]
        self.assertEqual(gc["n_groups"], 2)
        self.assertAlmostEqual(gc["cis"]["kld_delta"]["ci95_lo"], -0.1, places=9)
        self.assertAlmostEqual(gc["cis"]["kld_delta"]["ci95_hi"], 0.1, places=9)

        # Mismatched group_col fails loud
        cand_rows[0]["prompt_id"] = "wrong"
        write_csv(cp, fields, cand_rows)
        with self.assertRaises(aps.AlignmentError):
            aps.compute_paired_report([bp], [cp], group_col="prompt_id")

    def test_multi_domain_file_alignment(self):
        b1, b2 = self.d / "base.coding.csv", self.d / "base.rag.csv"
        c1, c2 = self.d / "cand.coding.csv", self.d / "cand.rag.csv"
        write_csv(b1, self.fields, [base_row(10, 1, 0.4), base_row(11, 2, 0.2)])
        write_csv(c1, self.fields, [base_row(10, 1, 0.2), base_row(11, 2, 0.1)])
        write_csv(b2, self.fields, [base_row(10, 5, 0.6), base_row(11, 6, 0.4)])
        write_csv(c2, self.fields, [base_row(10, 5, 0.5), base_row(11, 6, 0.3)])

        rep = aps.compute_paired_report([b1, b2], [c1, c2], block_size=2, n_boot=200, seed=3)
        self.assertEqual(rep["domains"], ["coding", "rag"])
        self.assertEqual(rep["n_positions"], 4)
        self.assertAlmostEqual(rep["metrics"]["kld"]["delta"], -0.125, places=9)


if __name__ == "__main__":
    unittest.main()
