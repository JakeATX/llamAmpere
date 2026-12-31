#!/usr/bin/env python3
"""Unit tests for amp_think_drift.py (AMPENC-THINK-DRIFT)."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import amp_think_drift as td  # noqa: E402


class TestThinkDrift(unittest.TestCase):
    def test_pass_near_unity(self) -> None:
        base = [
            td.parse_turn_record({"id": "t1", "reasoning_tokens": 100, "finish_reason": "stop", "preserve_thinking": True}, "b", 1, True),
            td.parse_turn_record({"id": "t2", "reasoning_tokens": 200, "finish_reason": "stop", "preserve_thinking": True}, "b", 2, True),
            td.parse_turn_record({"id": "t3", "reasoning_tokens": 150, "finish_reason": "stop", "preserve_thinking": True}, "b", 3, True),
        ]
        cand = [
            td.parse_turn_record({"id": "t1", "reasoning_tokens": 103, "finish_reason": "stop", "preserve_thinking": True}, "c", 1, True),
            td.parse_turn_record({"id": "t2", "reasoning_tokens": 195, "finish_reason": "stop", "preserve_thinking": True}, "c", 2, True),
            td.parse_turn_record({"id": "t3", "reasoning_tokens": 156, "finish_reason": "stop", "preserve_thinking": True}, "c", 3, True),
        ]
        rep = td.compare_records(base, cand)
        self.assertEqual(rep["status"], "PASS")
        self.assertAlmostEqual(rep["ratio"], 454.0 / 450.0, places=6)
        self.assertEqual(rep["preserve_thinking_enforced_turns"], 3)
        self.assertEqual(rep["flags"], [])

    def test_overthinking_flag(self) -> None:
        base = [td.parse_turn_record({"id": f"t{i}", "reasoning_tokens": 100, "preserve_thinking": True}, "b", i, True) for i in range(4)]
        cand = [td.parse_turn_record({"id": f"t{i}", "reasoning_tokens": 118, "preserve_thinking": True}, "c", i, True) for i in range(4)]
        rep = td.compare_records(base, cand)
        self.assertEqual(rep["status"], "FLAG_OVERTHINKING")
        self.assertGreater(rep["drift_pct"], 10.0)
        self.assertTrue(any("overthinking" in f for f in rep["flags"]))

    def test_shortening_flag(self) -> None:
        base = [td.parse_turn_record({"id": f"t{i}", "reasoning_tokens": 200, "preserve_thinking": True}, "b", i, True) for i in range(4)]
        cand = [td.parse_turn_record({"id": f"t{i}", "reasoning_tokens": 160, "preserve_thinking": True}, "c", i, True) for i in range(4)]
        rep = td.compare_records(base, cand)
        self.assertEqual(rep["status"], "FLAG_SHORTENING")
        self.assertLess(rep["drift_pct"], -10.0)

    def test_skipped_thinking_and_tag_extraction(self) -> None:
        base_obj = {
            "id": "m1",
            "choices": [{"finish_reason": "stop", "message": {"content": "<think>step one and step two carefully</think>Final answer."}}],
            "chat_template_kwargs": {"preserve_thinking": True},
        }
        cand_obj = {
            "id": "m1",
            "choices": [{"finish_reason": "stop", "message": {"content": "Final answer without thinking."}}],
            "chat_template_kwargs": {"preserve_thinking": True},
        }
        br = td.parse_turn_record(base_obj, "b", 1, True)
        cr = td.parse_turn_record(cand_obj, "c", 1, True)
        self.assertEqual(br["reasoning_source"], "think_tag")
        self.assertFalse(br["skipped_thinking"])
        self.assertTrue(cr["skipped_thinking"])
        rep = td.compare_records([br], [cr])
        self.assertEqual(rep["candidate"]["skipped_count"], 1)
        self.assertAlmostEqual(rep["skipped_rate_delta_pp"], 100.0)

    def test_preserve_thinking_enforcement_rejects_false_and_missing(self) -> None:
        with self.assertRaises(ValueError):
            td.parse_turn_record({"id": "x", "reasoning_tokens": 10, "preserve_thinking": False}, "b", 1, False)
        with self.assertRaises(ValueError):
            td.parse_turn_record({"id": "x", "reasoning_tokens": 10}, "b", 1, True)

    def test_reasoning_field_and_usage_details(self) -> None:
        obj = {
            "id": "u1",
            "choices": [{"finish_reason": "stop", "message": {"reasoning_content": "abc", "content": "ok"}}],
            "usage": {"completion_tokens_details": {"reasoning_tokens": 77}},
            "preserve_thinking": True,
        }
        rec = td.parse_turn_record(obj, "u", 1, True)
        self.assertEqual(rec["reasoning_tokens"], 77)
        self.assertEqual(rec["count_kind"], "reported")
        self.assertEqual(rec["reasoning_source"], "field")

    def test_http_run_enforces_preserve_thinking_payload(self) -> None:
        seen_payloads = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                seen_payloads.append(payload)
                resp = {
                    "choices": [{
                        "finish_reason": "stop",
                        "message": {"reasoning_content": "check math carefully", "content": "42"},
                    }],
                    "usage": {"completion_tokens_details": {"reasoning_tokens": 50}},
                }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

        srv = HTTPServer(("127.0.0.1", 0), Handler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                prompts_p = Path(tmp) / "prompts.jsonl"
                out_p = Path(tmp) / "report.json"
                prompts_p.write_text(json.dumps({"id": "p1", "prompt": "Solve 6*7"}) + "\n", encoding="utf-8")
                url = f"http://127.0.0.1:{port}"
                rc = td.main(["run", "--prompts", str(prompts_p), "--baseline-url", url, "--candidate-url", url, "--json-out", str(out_p), "--fail-on-flag"])
                self.assertEqual(rc, 0)
                self.assertEqual(len(seen_payloads), 2)
                for p in seen_payloads:
                    self.assertIs(p.get("chat_template_kwargs", {}).get("preserve_thinking"), True)
                rep = json.loads(out_p.read_text(encoding="utf-8"))
                self.assertEqual(rep["status"], "PASS")
                self.assertAlmostEqual(rep["ratio"], 1.0)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_help_text_and_defaults_are_generic(self) -> None:
        src = (Path(__file__).resolve().parent / "amp_think_drift.py").read_text(encoding="utf-8")
        self.assertIn("preserve_thinking", src)
        self.assertIn("DEFAULT_DRIFT_PCT = 10.0", src)


if __name__ == "__main__":
    unittest.main()
