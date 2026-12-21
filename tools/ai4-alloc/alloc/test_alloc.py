"""Comprehensive CPU unit tests for the llamAmpere bit/format allocator."""
from __future__ import annotations

import itertools
import math
import unittest

import numpy as np

from alloc import (
    DEFAULT_MENUS,
    FORMAT_REGISTRY,
    ChoiceOption,
    EmpiricalProbe,
    SensitivityConfig,
    aggregate_multidomain_loss,
    allocate_raw_rco,
    allocate_static_heuristic,
    allocate_uniform_baseline,
    classify_tensors,
    compute_fisher_sensitivity_diag,
    compute_fisher_sensitivity_zero_encode,
    compute_round2_interaction_scores,
    detect_architecture_summary,
    hierarchical_eb_fuse,
    paired_cluster_bootstrap,
    solve_mckp,
    solve_speed_pareto,
    transfer_ratio,
    valid_menu_for_tensor,
)


class FormatAndArchTests(unittest.TestCase):
    def test_exact_byte_math_and_shape_guards(self):
        # Qwen3.5-4B widths: 2560, 4096, 9216 all divide by 512, NOT 640 (except 2560)
        self.assertTrue(FORMAT_REGISTRY["AIT2_U_U2W512"].valid_for_shape(2560, 4096))
        self.assertFalse(FORMAT_REGISTRY["AIT2_U_U2"].valid_for_shape(2560, 4096))
        # Inkling 2 Mini MoE widths: 2304, 1152 divide by 384 and 128, NOT 256 (Q6_K invalid!)
        self.assertTrue(FORMAT_REGISTRY["AI65NL_S32I4"].valid_for_shape(2304, 1152))
        self.assertTrue(FORMAT_REGISTRY["AI8H_S32I4"].valid_for_shape(2304, 1152))
        self.assertFalse(FORMAT_REGISTRY["Q6_K"].valid_for_shape(2304, 1152))
        # Exact bpw check
        b65 = FORMAT_REGISTRY["AI65NL_S32I4"].n_bytes(2304, 1152, n_experts=128)
        self.assertAlmostEqual(b65 * 8.0 / (2304 * 1152 * 128), 6.75, places=9)
        b8h = FORMAT_REGISTRY["AI8H_S32I4"].n_bytes(2304, 1152, n_experts=128)
        self.assertAlmostEqual(b8h * 8.0 / (2304 * 1152 * 128), 8.25, places=9)
        b2 = FORMAT_REGISTRY["AIT2_U_U2W512"].n_bytes(2560, 9216)
        self.assertAlmostEqual(b2 * 8.0 / (2560 * 9216), 2.03125, places=9)

    def test_auto_arch_detection(self):
        # Hybrid GDN (Qwen3.5-4B style)
        gdn_raw = [
            ("blk.0.attn_qkv.weight", 6144, 2560, 1),
            ("blk.0.ssm_out.weight", 2560, 4096, 1),
            ("blk.0.ffn_gate.weight", 9216, 2560, 1),
            ("blk.3.attn_q.weight", 4096, 2560, 1),
            ("blk.3.attn_output.weight", 2560, 4096, 1),
            ("blk.3.ffn_down.weight", 2560, 9216, 1),
        ]
        ts = classify_tensors(gdn_raw)
        summ = detect_architecture_summary(ts)
        self.assertEqual(summ["kind"], "hybrid_gdn")
        self.assertEqual(summ["n_gdn_layers"], 1)

        # MoE (Inkling 2 Mini style)
        moe_raw = [
            ("blk.0.attn_q.weight", 3072, 2304, 1),
            ("blk.0.ffn_gate_up_exps.weight", 2304, 2304, 128),
            ("blk.0.ffn_down_exps.weight", 2304, 1152, 128),
            ("output.weight", 200000, 2304, 1),
        ]
        ts_m = classify_tensors(moe_raw)
        self.assertEqual(detect_architecture_summary(ts_m)["kind"], "moe")
        self.assertTrue(ts_m[1].is_moe and ts_m[1].is_ffn)
        self.assertTrue(ts_m[3].is_io)


class KnapsackExactnessTests(unittest.TestCase):
    def test_matches_bruteforce_on_random_instances(self):
        rng = np.random.default_rng(42)
        for trial in range(40):
            n_items = 6
            items = []
            min_b = 0
            max_b = 0
            for i in range(n_items):
                base_b = int(rng.integers(100, 500))
                opts = []
                loss = float(rng.uniform(0.5, 5.0))
                b = base_b
                for k in range(4):
                    opts.append(ChoiceOption(f"f{k}", b, loss, float(b) * 0.01))
                    b += int(rng.integers(50, 300))
                    loss *= float(rng.uniform(0.25, 0.75))
                items.append((f"t{i}", opts))
                min_b += opts[0].n_bytes
                max_b += opts[-1].n_bytes

            budget = int(min_b + rng.uniform(0.15, 0.85) * (max_b - min_b))
            res = solve_mckp(items, budget, polish_2opt=True)
            self.assertLessEqual(res.total_bytes, budget)
            self.assertGreaterEqual(res.total_loss + 1e-12, res.lp_lower_bound)

            # Exhaustive brute force over all 4^6 = 4096 combinations
            best_bf = float("inf")
            for combo in itertools.product(*[opts for _, opts in items]):
                if sum(o.n_bytes for o in combo) <= budget:
                    l = sum(o.loss for o in combo)
                    if l < best_bf:
                        best_bf = l
            # Should be within 1% of exact brute-force integer optimum (typically exact!)
            self.assertLessEqual(res.total_loss, best_bf * 1.01 + 1e-9, f"trial {trial}")

    def test_speed_pareto_monotone(self):
        # Item 0: fast upgrade (low alu factor); Item 1: slow upgrade (high alu factor)
        items = [
            ("t0", [
                ChoiceOption("a", 100, 1.00, 10.0),
                ChoiceOption("b", 200, 0.50, 12.0),  # +2 us for -0.50 loss
            ]),
            ("t1", [
                ChoiceOption("a", 100, 1.00, 10.0),
                ChoiceOption("b", 200, 0.45, 35.0),  # +25 us for -0.55 loss
            ]),
        ]
        front = solve_speed_pareto(items, budget_bytes=300)
        self.assertGreaterEqual(len(front), 2)
        # Strictly monotone trade-off: faster latency => higher loss
        for i in range(len(front) - 1):
            self.assertLess(front[i][1].total_latency_us, front[i + 1][1].total_latency_us)
            self.assertGreater(front[i][1].total_loss, front[i + 1][1].total_loss)


class EmpiricalBayesAntiOverfitTests(unittest.TestCase):
    def test_eb_shrinkage_eliminates_winners_curse(self):
        """Simulate the exact failure mode of noisy single-seed RCO (ENCPROBE/GR2PLAN):
        60 tensors with true Fisher-proportional sensitivities + heavy probe noise (CV ~ 35%).
        Verify EB-FRCO dramatically beats raw RCO on TRUE held-out loss at exact equal bytes."""
        rng = np.random.default_rng(12345)
        n = 60
        raw_t = [(f"blk.{i // 2}.{'ffn_gate' if i % 2 == 0 else 'ffn_down'}.weight", 2048, 2048, 1)
                 for i in range(n)]
        tensors = classify_tensors(raw_t)
        menu = ["AIT2_U_U2W512", "AIT3_U_U2W512", "AIT4_U_U2W512"]
        menu_by_t = {t.name: valid_menu_for_tensor(t.m, t.k, menu) for t in tensors}
        fmts_by_t = {t.name: [s.name for s in menu_by_t[t.name]] for t in tensors}

        # True sensitivity: analytical Fisher * role multiplier * modest true residual (sigma=0.12)
        prior = {}
        true_kl = {}
        probes = {}
        for t in tensors:
            base_sens = float(rng.lognormal(0.0, 0.45))
            role_mul = 1.4 if t.role == "ffn_down" else 0.8
            for s in menu_by_t[t.name]:
                p = base_sens * s.rel_mse
                true_val = p * role_mul * math.exp(float(rng.normal(0.0, 0.12)))
                # Heavy probe noise matching Inkling ENCPROBE (relative SD ~ 40%)
                rel_sd = 0.40
                obs = true_val * math.exp(float(rng.normal(0.0, rel_sd)))
                se = obs * rel_sd
                prior[(t.name, s.name)] = p
                true_kl[(t.name, s.name)] = true_val
                probes[(t.name, s.name)] = EmpiricalProbe(obs, se, n_blocks=12)

        total_params = sum(t.n_params for t in tensors)
        budget = int(total_params * 3.0 / 8.0)

        # Raw unshrunk RCO
        raw_emp = {k: v.delta_kl for k, v in probes.items()}
        res_raw = allocate_raw_rco(tensors, menu_by_t, raw_emp, budget)
        true_loss_raw = sum(true_kl[(t.name, res_raw.picks[t.name])] for t in tensors)

        # Empirical-Bayes shrinkage fusion
        cfg = SensitivityConfig(disp_lambda=0.0, unc_z=0.0)
        fused, _, diag = hierarchical_eb_fuse(tensors, fmts_by_t, prior, probes, cfg)
        items_eb = [
            (t.name, [ChoiceOption(s.name, s.n_bytes(t.m, t.k), fused[(t.name, s.name)])
                      for s in menu_by_t[t.name]])
            for t in tensors
        ]
        res_eb = solve_mckp(items_eb, budget)
        true_loss_eb = sum(true_kl[(t.name, res_eb.picks[t.name])] for t in tensors)

        # EB shrinkage must strictly beat raw noisy RCO on true unseen loss AND shrink noisy weights
        self.assertLess(true_loss_eb, true_loss_raw * 0.92)
        self.assertLess(diag["mean_shrink_weight"], 0.45)

    def test_round2_interaction_recovers_coupled_optimum(self):
        """Verify Round-2 quantized-context gradient term moves budget toward coupled layers."""
        raw_t = [("blk.0.attn_v.weight", 1024, 1024, 1), ("blk.1.ffn_up.weight", 1024, 1024, 1)]
        tensors = classify_tensors(raw_t)
        fmts = {t.name: ["AIT2_U_U2W512", "AIT3_U_U2W512"] for t in tensors}
        # Round-1 BF16 Fisher sees equal sensitivity -> picks blk.1 at 3-bit, blk.0 at 2-bit
        r1 = {"web": {("blk.0.attn_v.weight", "AIT2_U_U2W512"): 1.0,
                      ("blk.0.attn_v.weight", "AIT3_U_U2W512"): 0.3,
                      ("blk.1.ffn_up.weight", "AIT2_U_U2W512"): 1.05,
                      ("blk.1.ffn_up.weight", "AIT3_U_U2W512"): 0.3}}
        r1_picks = {"blk.0.attn_v.weight": "AIT2_U_U2W512", "blk.1.ffn_up.weight": "AIT3_U_U2W512"}
        # At Round-1 quantized context, blk.0 has strong upstream amplification!
        qctx = {"web": {("blk.0.attn_v.weight", "AIT2_U_U2W512"): 2.0,
                        ("blk.0.attn_v.weight", "AIT3_U_U2W512"): 0.4,
                        ("blk.1.ffn_up.weight", "AIT2_U_U2W512"): 0.9,
                        ("blk.1.ffn_up.weight", "AIT3_U_U2W512"): 0.3}}
        gdot = {"web": {("blk.0.attn_v.weight", "AIT2_U_U2W512"): 0.0,
                        ("blk.0.attn_v.weight", "AIT3_U_U2W512"): -2.2,
                        ("blk.1.ffn_up.weight", "AIT2_U_U2W512"): 0.4,
                        ("blk.1.ffn_up.weight", "AIT3_U_U2W512"): 0.0}}
        adj = compute_round2_interaction_scores(tensors, fmts, r1_picks, r1, qctx, gdot)
        # blk.0 upgrade drop must now exceed blk.1 upgrade drop
        gain0 = adj["web"][("blk.0.attn_v.weight", "AIT2_U_U2W512")] - adj["web"][("blk.0.attn_v.weight", "AIT3_U_U2W512")]
        gain1 = adj["web"][("blk.1.ffn_up.weight", "AIT2_U_U2W512")] - adj["web"][("blk.1.ffn_up.weight", "AIT3_U_U2W512")]
        self.assertGreater(gain0, gain1)

    def test_bootstrap_and_transfer_ratio(self):
        arm = [0.08, 0.09, 0.07, 0.085, 0.075, 0.082]
        ref = [0.10, 0.11, 0.09, 0.105, 0.095, 0.102]
        cids = ["d0", "d1", "d2", "d3", "d4", "d5"]
        st = paired_cluster_bootstrap(arm, ref, cids, n_boot=2000)
        self.assertLess(st["ratio"], 0.85)
        self.assertLess(st["ratio_ci_hi"], 1.0)
        self.assertLess(st["p_value"], 0.01)
        tr = transfer_ratio(0.08, 0.10, 0.082, 0.10)
        self.assertAlmostEqual(tr, 0.90, places=6)


GOLDEN_LEGACY = {  # compute_round2_interaction_scores at c3469e3ec, default config, input in test_legacy_golden_values
    "code": {"blk.0.attn_v.weight|AIT2_U_U2W512": 1.0, "blk.0.attn_v.weight|AIT3_U_U2W512": 0.51,
             "blk.1.ffn_up.weight|AIT2_U_U2W512": 1.05, "blk.1.ffn_up.weight|AIT3_U_U2W512": 0.3},
    "web": {"blk.0.attn_v.weight|AIT2_U_U2W512": 1.5, "blk.0.attn_v.weight|AIT3_U_U2W512": 0.0,
            "blk.1.ffn_up.weight|AIT2_U_U2W512": 0.9750000000000001, "blk.1.ffn_up.weight|AIT3_U_U2W512": 0.3},
}

class Round2SelfTermTests(unittest.TestCase):
    """EXTREV-GRADALLOC: g_dot at the round-1 file holds the module's own error; the cross term must not."""

    FMTS = ["AIT2_U_U2W512", "AIT3_U_U2W512", "AIT4_U_U2W512"]

    def _module(self, seed, cross_scale=0.0, k1_idx=0):
        # One synthetic module: input Hessian H (K x K, SPD), independent per-width errors (trellis-like, cos ~ 0),
        # gradient at the round-1 file G = H E_k1 (own error) + G_cross (other modules' errors).
        rng = np.random.default_rng(seed)
        M, K = 16, 96
        A = rng.standard_normal((K, K))
        H = A @ A.T / K + 0.1 * np.eye(K)
        E = {f: rng.standard_normal((M, K)) * 0.5 ** (2 * i) for i, f in enumerate(self.FMTS)}
        k1 = self.FMTS[k1_idx]
        G_cross = cross_scale * rng.standard_normal((M, K))
        G = E[k1] @ H + G_cross
        s = {f: 0.5 * float(np.sum((E[f] @ H) * E[f])) for f in self.FMTS}
        gdot = {f: float(np.sum(G * (E[f] - E[k1]))) for f in self.FMTS}
        s_eta = {f: 0.5 * float(np.sum(((E[f] - E[k1]) @ H) * (E[f] - E[k1]))) for f in self.FMTS}
        true_cross = {f: float(np.sum(G_cross * (E[f] - E[k1]))) for f in self.FMTS}
        name = "blk.0.ffn_up.weight"
        tensors = classify_tensors([(name, 1024, 1024, 1)])
        r1 = {"web": {(name, f): s[f] for f in self.FMTS}}
        qctx = {"web": {(name, f): s[f] for f in self.FMTS}}
        g = {"web": {(name, f): gdot[f] for f in self.FMTS}}
        eta = {"web": {(name, f): s_eta[f] for f in self.FMTS}}
        return name, tensors, {name: list(self.FMTS)}, {name: k1}, r1, qctx, g, eta, s, true_cross

    def test_exact_mode_removes_self_term(self):
        # No cross-layer coupling: the right round-2 score is the plain quadratic score for every width.
        for seed, k1_idx in [(1, 0), (2, 1), (3, 2)]:
            name, tensors, fmts, picks, r1, qctx, g, eta, s, _ = self._module(seed, 0.0, k1_idx)
            cfg = SensitivityConfig(r2_self_term="exact")
            adj = compute_round2_interaction_scores(tensors, fmts, picks, r1, qctx, g, cfg, r2_eta_fisher=eta)
            for f in self.FMTS:
                self.assertAlmostEqual(adj["web"][(name, f)], s[f], delta=1e-9 * max(s[f], 1.0), msg=(seed, f))
            # Without measured eta Fisher, rho = 0 (uncorrelated codes) is close but not exact: the residual is
            # alpha * the sampled cross product, small next to the removed bias alpha * (s(k) + s(k1)).
            adj0 = compute_round2_interaction_scores(tensors, fmts, picks, r1, qctx, g, cfg)
            k1 = picks[name]
            for f in self.FMTS:
                self.assertLess(abs(adj0["web"][(name, f)] - s[f]), 0.05 * (s[f] + s[k1]) + 1e-12, msg=(seed, f))

    def test_exact_mode_keeps_true_cross_term(self):
        name, tensors, fmts, picks, r1, qctx, g, eta, s, true_cross = self._module(7, cross_scale=0.02)
        cfg = SensitivityConfig(r2_self_term="exact", r2_grad_alpha=1.0)
        adj = compute_round2_interaction_scores(tensors, fmts, picks, r1, qctx, g, cfg, r2_eta_fisher=eta)
        for f in self.FMTS:
            cap = 0.5 * max(s[f], s[picks[name]])
            want = max(0.0, s[f] + float(np.clip(true_cross[f], -cap, cap)))
            self.assertAlmostEqual(adj["web"][(name, f)], want, delta=1e-9 * max(want, 1.0), msg=f)

    def test_exact_mode_requires_grad_dot(self):
        name, tensors, fmts, picks, r1, qctx, g, eta, s, _ = self._module(5)
        del g["web"][(name, "AIT4_U_U2W512")]
        with self.assertRaises(KeyError):
            compute_round2_interaction_scores(tensors, fmts, picks, r1, qctx, g,
                                              SensitivityConfig(r2_self_term="exact"), r2_eta_fisher=eta)

    def test_legacy_mode_has_self_term_bias(self):
        # Documents the defect the exact mode fixes; legacy stays the default and is unchanged.
        name, tensors, fmts, picks, r1, qctx, g, eta, s, _ = self._module(1, 0.0, k1_idx=1)  # round 1 picked 3-bit
        legacy = compute_round2_interaction_scores(tensors, fmts, picks, r1, qctx, g)
        dflt = compute_round2_interaction_scores(tensors, fmts, picks, r1, qctx, g, SensitivityConfig())
        self.assertEqual(legacy, dflt)
        down = (name, "AIT2_U_U2W512")
        # A 3 -> 2 bit move is under-priced by alpha * (s2 + s3) ~ 37% of its loss, with no cross-layer reason.
        self.assertLess(legacy["web"][down], 0.7 * s["AIT2_U_U2W512"])
        exact = compute_round2_interaction_scores(tensors, fmts, picks, r1, qctx, g,
                                                  SensitivityConfig(r2_self_term="exact"), r2_eta_fisher=eta)
        self.assertAlmostEqual(exact["web"][down], s["AIT2_U_U2W512"], delta=1e-9 * s["AIT2_U_U2W512"])

    def test_legacy_golden_values(self):
        # Pinned output of the pre-EXTREV-GRADALLOC function (c3469e3ec) on a fixed input: flag-off identity.
        raw_t = [("blk.0.attn_v.weight", 1024, 1024, 1), ("blk.1.ffn_up.weight", 1024, 1024, 1)]
        tensors = classify_tensors(raw_t)
        f2, f3 = "AIT2_U_U2W512", "AIT3_U_U2W512"
        fmts = {t.name: [f2, f3] for t in tensors}
        picks = {"blk.0.attn_v.weight": f2, "blk.1.ffn_up.weight": f3}
        r1 = {d: {("blk.0.attn_v.weight", f2): 1.0, ("blk.0.attn_v.weight", f3): 0.3,
                  ("blk.1.ffn_up.weight", f2): 1.05, ("blk.1.ffn_up.weight", f3): 0.3} for d in ("code", "web")}
        qctx = {"web": {("blk.0.attn_v.weight", f2): 2.0, ("blk.0.attn_v.weight", f3): 0.4,
                        ("blk.1.ffn_up.weight", f2): 0.9, ("blk.1.ffn_up.weight", f3): 0.3}}
        g = {"web": {("blk.0.attn_v.weight", f3): -2.2, ("blk.1.ffn_up.weight", f2): 0.4},
             "code": {("blk.0.attn_v.weight", f3): -0.1, ("blk.1.ffn_up.weight", f2): -0.3}}
        adj = compute_round2_interaction_scores(tensors, fmts, picks, r1, qctx, g)
        want = GOLDEN_LEGACY
        self.assertEqual({d: {f"{k[0]}|{k[1]}": v for k, v in adj[d].items()} for d in adj}, want)


if __name__ == "__main__":
    unittest.main()
