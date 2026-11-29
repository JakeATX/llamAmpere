#!/usr/bin/env python3
"""Local CPU dry-run verification for Phase 2.0 answer-only masking, windowing, and sparse parity."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prep_phase2_colab as p2  # noqa: E402
import adapt_attn_colab as aac  # noqa: E402


def main() -> int:
    tok_dir = Path("/mnt/data/inkling2/hf-mini")
    tok = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)

    # 1. Verify exact answer-only masking on multi-turn + <think> + tool-role messages
    msgs = [
        {"role": "system", "content": "Follow repository invariants strictly."},
        {"role": "user", "content": "Inspect alpha.py and compute x = 7 * 9."},
        {"role": "assistant", "content": "<think>\n7 * 9 = 63.\n</think>\nCalling read_file on alpha.py."},
        {"role": "tool", "content": "def f(): return 63"},
        {"role": "assistant", "content": "Verified: f() returns 63."},
    ]
    rec = p2.tokenize_with_answer_mask(tok, msgs)
    assert rec is not None, "tokenize_with_answer_mask returned None"
    ids, mask = rec["ids"], rec["mask"]
    assert ids.shape == mask.shape and len(rec["turn_ends"]) == 2
    masked_txt = tok.decode(ids[~mask].tolist())
    unmasked_txt = tok.decode(ids[mask].tolist())

    # Prompt / system / thinking-effort / user / tool tokens MUST be 100% masked (never in unmasked_txt)
    for forbidden_in_loss in (
        "Follow repository invariants strictly.",
        "Thinking effort level: 0.9",
        "Inspect alpha.py and compute x = 7 * 9.",
        "<|message_tool|>",
        "def f(): return 63",
    ):
        assert forbidden_in_loss in masked_txt, f"Missing prompt text in masked region: {forbidden_in_loss}"
        assert forbidden_in_loss not in unmasked_txt, f"Prompt leaked into unmasked loss region: {forbidden_in_loss}"
    assert "[Tool Output]" not in masked_txt and "[Tool Output]" not in unmasked_txt, (
        "Tool role was flattened to synthetic [Tool Output] instead of native <|message_tool|>!"
    )

    # Assistant reasoning (<|content_thinking|>) + response MUST be 100% unmasked
    for required_in_loss in (
        "<|content_thinking|>",
        "7 * 9 = 63.",
        "Calling read_file on alpha.py.",
        "Verified: f() returns 63.",
        "<|content_model_end_sampling|>",
    ):
        assert required_in_loss in unmasked_txt, f"Missing assistant text in unmasked region: {required_in_loss}"
    assert "<think>" not in unmasked_txt and "</think>" not in unmasked_txt, "Raw <think> tag was not converted to native <|content_thinking|>"
    print("[PASS] 1. Exact Inkling chat_template formatting + 100% prompt masking + native <|content_thinking|>")

    # 2. Verify causal shift alignment (shift_mask = mask[1:], y = ids[sel+1] ONLY predicts assistant tokens)
    shift_mask = mask[1:]
    sel = torch.nonzero(shift_mask, as_tuple=False).squeeze(-1)
    pred_targets = ids.index_select(0, sel + 1)
    assert torch.equal(pred_targets, ids[mask]), "Shifted CE targets do not match exact assistant mask!"
    print(f"[PASS] 2. Causal shift alignment verified ({int(sel.numel())} assistant target tokens, 0 prompt targets)")

    # 3. Verify Answer-Preserving Windowing on single-turn long QA (answer at very end > max_len)
    long_filler = "Deterministic event log entry validating queue invariants across partition shards. " * 2600
    qa_msgs = [
        {"role": "system", "content": "Answer accurately."},
        {"role": "user", "content": long_filler + "\nQuestion: What is the final checksum code?"},
        {"role": "assistant", "content": "The final checksum code is DELTA-9421."},
    ]
    qa_rec = p2.tokenize_with_answer_mask(tok, qa_msgs)
    assert qa_rec is not None and qa_rec["n_tok"] > 16384
    w_ids, w_mask = p2.window_answer_preserving(qa_rec["ids"], qa_rec["mask"], qa_rec["turn_ends"], max_len=4096)
    assert w_ids.shape[0] <= 4096
    w_unmasked = tok.decode(w_ids[w_mask].tolist())
    w_masked = tok.decode(w_ids[~w_mask].tolist())
    assert "DELTA-9421" in w_unmasked, "Single-turn long QA answer lost during windowing!"
    assert "What is the final checksum code?" in w_masked, "Question lost during windowing!"
    assert "DELTA-9421" not in w_masked
    print(f"[PASS] 3. Answer-preserving windowing on >16K single-turn QA -> {w_ids.shape[0]} tok (answer 100% intact)")

    # 3b. Regression check: long answer (> max_len // 3) must NEVER duplicate tokens or assistant masks
    syn_ids = torch.arange(20000, dtype=torch.int32)
    syn_mask = torch.zeros(20000, dtype=torch.bool)
    syn_mask[8000:20000] = True
    for name, fn in (
        ("prep.window_answer_preserving", lambda: p2.window_answer_preserving(syn_ids, syn_mask, [20000], max_len=16384)),
        ("adapt._window_item_for_cap", lambda: aac._window_item_for_cap({"ids": syn_ids, "mask": syn_mask, "turn_ends": [20000]}, 16384)),
    ):
        wi, wm = fn()
        assert wi.shape[0] <= 16384, f"{name} exceeded max_len: {wi.shape[0]}"
        assert torch.all(wi[1:] > wi[:-1]), f"{name} produced duplicate or out-of-order tokens!"
        assert int(wm.sum().item()) == 16384 // 3, f"{name} wrong capped answer length: {int(wm.sum().item())}"
    # Also test case where last_end > max_len AND head_budget must clamp to tail_start
    syn_ids2 = torch.arange(25000, dtype=torch.int32)
    syn_mask2 = torch.zeros(25000, dtype=torch.bool)
    syn_mask2[15000:25000] = True
    for name, fn in (
        ("prep.window_answer_preserving", lambda: p2.window_answer_preserving(syn_ids2, syn_mask2, [25000], max_len=16384)),
        ("adapt._window_item_for_cap", lambda: aac._window_item_for_cap({"ids": syn_ids2, "mask": syn_mask2, "turn_ends": [25000]}, 16384)),
    ):
        wi, wm = fn()
        assert wi.shape[0] <= 16384 and torch.all(wi[1:] > wi[:-1]), f"{name} non-monotonic on case 2!"
        assert int(wm.sum().item()) == 16384 // 3
    print("[PASS] 3b. Long-answer (>max_len//3) windowing strictly monotonic with 0 duplicated tokens")

    # 3c. Verify multi-turn long-passage verbatim recall (1,400+ tok reply) rendered at reasoning_effort=0.2
    #     preserves brief truthful CoT (<|content_thinking|>) + verbatim copy-back (<|content_text|>),
    #     100% of prompt & earlier draft turns masked, and 0 truncation at 16K/32K!
    sys.path.insert(0, "/home/jakek/agy-inkmod/corpus_v2")
    import gen_synthetic_long_horizon as gslh  # type: ignore
    vr_rec, vr_meta = gslh.generate_item("multiturn_verbatim_recall", "16K-32K", 0, seed=20261127, verify=True)
    vr_tok = p2.tokenize_with_answer_mask(tok, vr_rec["messages"], reasoning_effort=0.2, mask_final_turn_only=True)
    assert vr_tok is not None and vr_tok["n_asst"] >= 750, f"Unexpected verbatim recall asst len: {vr_tok}"
    vr_unmasked = tok.decode(vr_tok["ids"][vr_tok["mask"]].tolist())
    vr_masked = tok.decode(vr_tok["ids"][~vr_tok["mask"]].tolist())
    assert "Thinking effort level: 0.2<|end_message|>" in vr_masked, "Missing Thinking effort level: 0.2 in prompt!"
    assert "Thinking effort level: 0.2" not in vr_unmasked, "Effort prompt leaked into unmasked loss!"
    assert "<|content_thinking|>" in vr_unmasked, "Brief truthful CoT <|content_thinking|> missing from verbatim recall!"
    assert vr_unmasked.startswith("<|message_model|><|content_thinking|>"), f"Unexpected unmasked start: {vr_unmasked[:80]!r}"
    assert vr_meta["doc_code"] in vr_unmasked.split("<|content_text|>", 1)[0], "CoT should identify target doc_code!"
    # Exact verbatim passage must appear in unmasked final turn
    assert vr_meta["expected_passage"][:180] in vr_unmasked and vr_meta["expected_passage"][-180:] in vr_unmasked
    # Earlier synthetic draft turns must be 100% masked out (only final assistant turn is unmasked;
    # brief CoT may enumerate matching doc_codes while counting occurrences, so verify:
    # (a) only 1 turn is unmasked, (b) non-target draft body lines never appear in vr_unmasked,
    # and (c) no non-target doc_code appears in the final <|content_text|> response!)
    assert len(vr_tok["turn_ends"]) == 1, f"Expected mask_final_turn_only=True to unmask 1 turn, got {len(vr_tok['turn_ends'])}"
    vr_think_part, vr_answer_part = vr_unmasked.split("<|content_text|>", 1)
    other_drafts = [m["content"] for m in vr_rec["messages"][2:-2:2] if vr_meta["doc_code"] not in m["content"]]
    other_codes = [d.split("[", 1)[1].split("]", 1)[0] for d in other_drafts if "[" in d]
    assert other_codes and all(c in vr_masked and c not in vr_answer_part for c in other_codes), (
        "Non-target draft doc_code leaked into final verbatim answer!"
    )
    assert all(d[:120] in vr_masked and d[:120] not in vr_unmasked for d in other_drafts), (
        "Earlier synthetic draft turn body leaked into unmasked loss region!"
    )
    for cap in (16384, 32768):
        wi, wm = p2.window_answer_preserving(vr_tok["ids"], vr_tok["mask"], vr_tok["turn_ends"], max_len=cap)
        assert wi.shape[0] <= cap and int(wm.sum().item()) == vr_tok["n_asst"], f"Verbatim reply truncated at cap={cap}: {int(wm.sum().item())} != {vr_tok['n_asst']}"
        w_txt = tok.decode(wi[wm].tolist())
        assert vr_meta["expected_passage"][:180] in w_txt and vr_meta["expected_passage"][-180:] in w_txt
        assert "<|content_thinking|>" in w_txt
    print(f"[PASS] 3c. Multi-turn verbatim recall @ reasoning_effort=0.2 ({vr_tok['n_tok']} tok, {vr_tok['n_asst']} asst tok): brief CoT preserved, 0 earlier drafts unmasked, 0 truncation at 16K/32K")

    # 4. Verify real curated local shard tokenization & turn-boundary windowing
    val_path = Path("/home/jakek/agy-inkmod/out/phase2_0/local_shards/local_val.jsonl")
    if val_path.is_file():
        checked = 0
        with open(val_path, "r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                tr = p2.tokenize_with_answer_mask(tok, r["messages"])
                assert tr is not None and tr["n_asst"] >= 16, f"Bad val record {r['id']}"
                for cap in (16384, 32768):
                    wi, wm = p2.window_answer_preserving(tr["ids"], tr["mask"], tr["turn_ends"], max_len=cap)
                    assert wi.shape[0] <= cap and int(wm.sum().item()) >= 16, f"Empty answer after cap={cap} on {r['id']}"
                checked += 1
        print(f"[PASS] 4. All {checked} held-out local_val.jsonl records tokenize & window cleanly at 16K/32K")

    # 5. Verify 0.000000 near-bias freeze hook + configurable INKLSA-SJ n_keep math
    blk = aac.InklingAttentionBlock(layer_idx=2, shared_norm=True)
    blk.rel_bias.data.fill_(-0.25)
    blk.extend_rel_bias(4096, init_mode="zero", far_offset=-4.0)
    near_ref = blk.rel_bias.detach()[:, :1024].clone()
    blk.rel_bias.data = blk.rel_bias.data.float()
    blk.rel_bias.requires_grad_(True)
    def _mask_near(g: torch.Tensor) -> torch.Tensor:
        out = g.clone()
        out[:, :1024] = 0.0
        return out
    blk.rel_bias.register_hook(_mask_near)
    opt = torch.optim.AdamW([blk.rel_bias], lr=1e-2, weight_decay=0.0)
    (blk.rel_bias.sum()).backward()
    opt.step()
    near_delta = float((blk.rel_bias.detach()[:, :1024] - near_ref).abs().max().item())
    far_delta = float((blk.rel_bias.detach()[:, 1024:]).abs().max().item())
    assert near_delta == 0.0 and far_delta > 0.0, f"Near-bias freeze failed: near={near_delta} far={far_delta}"
    print(f"[PASS] 5. Near-bias freeze verified (near_delta={near_delta:.6f}, far_delta={far_delta:.4f})")

    # Verify exact llama.cpp pad256 INKLSA-SJ n_keep formula + q_blk-decoupled MODE_LSA dense/sparse/mixed
    for n_kv, kmin, kfrac, kmax, exp in (
        (16384, 2048, 0.04, 16384, 2048),
        (65536, 2048, 0.04, 16384, 2816),
        (131072, 2048, 0.04, 16384, 5376),
        (65536, 4096, 0.12, 16384, 7936),
        (8704, 4096, 0.12, 16384, 4096),
    ):
        nk = aac.lsa_n_keep_pad256(n_kv, kmin, kfrac, kmax)
        assert nk == exp, f"pad256 n_keep mismatch: {nk} != {exp}"
    # Verify q_blk independence for MODE_LSA dense & sparse_decode (q_blk=64 vs q_blk=256 MUST match!)
    torch.manual_seed(7)
    blk_l = aac.InklingAttentionBlock(layer_idx=4, shared_norm=True)
    for p in blk_l.parameters():
        torch.nn.init.normal_(p, std=0.04)
    blk_l.lsa_far_bias = torch.nn.Parameter(torch.tensor([-3.5], dtype=torch.float32), requires_grad=False)
    x_l = torch.randn(5120, 2304, dtype=torch.bfloat16)
    pos_l = torch.arange(5120, dtype=torch.float32)
    tau_l = (1.0 + 0.1 * torch.log(torch.clamp((pos_l + 1.0) / 8192.0, min=1.0))).view(5120, 1, 1)
    with torch.no_grad():
        y_sp_a = blk_l.forward_attn(
            [x_l, x_l, x_l], aac.MODE_LSA, tau_l, q_blk=64,
            lsa_keep_min=2048, lsa_keep_frac=0.12, lsa_exec_mode="sparse_decode", lsa_vote_blk=1, lsa_sparse_from=5112,
        )
        y_sp_b = blk_l.forward_attn(
            [x_l, x_l, x_l], aac.MODE_LSA, tau_l, q_blk=256,
            lsa_keep_min=2048, lsa_keep_frac=0.12, lsa_exec_mode="sparse_decode", lsa_vote_blk=1, lsa_sparse_from=5112,
        )
    diff_qblk = float((y_sp_a[-8:] - y_sp_b[-8:]).abs().max().item())
    assert diff_qblk == 0.0, f"MODE_LSA sparse_decode depended on q_blk! max_diff={diff_qblk}"
    print("[PASS] 6. Dynamic INKLSA-SJ pad256 formula + q_blk-independent T=1 sparse_decode verified (diff=0.0)")

    # 7. Verify FrozenNVFP4Experts FP32 expert accumulation (deterministic + accurate vs exact FP32 loop + autograd OK)
    torch.manual_seed(42)
    n_exp_t, d_in_t, d_mid_t, t_tok_t = 16, 64, 32, 48
    exp_mod = aac.FrozenNVFP4Experts(
        w13_w=torch.randint(0, 256, (n_exp_t, 2 * d_mid_t, d_in_t // 2), dtype=torch.uint8),
        w13_scale=torch.full((n_exp_t, 2 * d_mid_t, d_in_t // 16), 0.25, dtype=torch.float32),
        w13_outer=torch.full((n_exp_t,), 0.5, dtype=torch.float32),
        w2_w=torch.randint(0, 256, (n_exp_t, d_in_t, d_mid_t // 2), dtype=torch.uint8),
        w2_scale=torch.full((n_exp_t, d_in_t, d_mid_t // 16), 0.25, dtype=torch.float32),
        w2_outer=torch.full((n_exp_t,), 0.5, dtype=torch.float32),
        chunk_experts=4,
    )
    lut_t = torch.tensor(aac.E2M1_TABLE, dtype=torch.float32)
    x_t = (torch.randn(t_tok_t, d_in_t, dtype=torch.bfloat16) * 2.0).requires_grad_(True)
    probs_t = torch.sigmoid(torch.randn(t_tok_t, n_exp_t))
    top_idx_t = torch.topk(probs_t, k=8, dim=-1).indices
    top_w_t = probs_t.gather(-1, top_idx_t)
    top_w_t = (top_w_t / (top_w_t.sum(dim=-1, keepdim=True) + 1e-20)) * 8.0
    y1 = exp_mod(x_t, top_idx_t, top_w_t, lut_t)
    y2 = exp_mod(x_t, top_idx_t, top_w_t, lut_t)
    assert y1.dtype == torch.bfloat16 and torch.isfinite(y1).all()
    assert float((y1 - y2).abs().max().item()) == 0.0, "FrozenNVFP4Experts non-deterministic!"
    y1.float().pow(2).mean().backward()
    assert x_t.grad is not None and torch.isfinite(x_t.grad).all() and float(x_t.grad.abs().max().item()) > 0.0
    print("[PASS] 7. FrozenNVFP4Experts FP32 accumulation deterministic + autograd backward verified")

    # 8. Verify native Inkling tool_calls (<|content_invoke_tool_json|>) & role="tool" (<|message_tool|>) round-trip
    import fetch_opensource_colab as foc  # type: ignore
    raw_tool_trace = [
        {"role": "system", "content": "You are a software engineer with shell tools."},
        {"role": "user", "content": "Inspect the failing test in tests/test_math.py and explain the cause."},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "Let me run pytest on tests/test_math.py to inspect the failure.",
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "run_shell", "arguments": '{"cmd":"pytest tests/test_math.py"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "name": "run_shell", "content": "FAILED test_add: assert 2 + 2 == 5"},
        {"role": "assistant", "reasoning_content": "The test expects 5 instead of 4.", "content": "The test assertion in `test_add` expects `5` instead of `4`."},
    ]
    norm_tool = foc._normalize_message_list(raw_tool_trace, fold_tool_role=False)
    norm_tool = foc._neutralize_swe_wrapper(norm_tool)
    clean_tool = foc.sanitize_messages(norm_tool)
    assert clean_tool is not None and len(clean_tool) == 5, f"Unexpected tool trace len: {clean_tool}"
    tool_tok = p2.tokenize_with_answer_mask(tok, clean_tool, reasoning_effort=0.9)
    assert tool_tok is not None
    full_tool_txt = tok.decode(tool_tok["ids"].tolist())
    asst_tool_txt = tok.decode(tool_tok["ids"][tool_tok["mask"]].tolist())
    masked_tool_txt = tok.decode(tool_tok["ids"][~tool_tok["mask"]].tolist())
    assert "<|content_invoke_tool_json|>" in asst_tool_txt, f"Missing native tool invoke token in assistant span: {asst_tool_txt!r}"
    assert "<|message_tool|>run_shell<|content_text|>" in masked_tool_txt, f"Missing native tool output token in masked span: {masked_tool_txt!r}"
    assert "<|content_thinking|>" in asst_tool_txt
    assert "<tool_call" not in full_tool_txt and "[Tool Output]" not in full_tool_txt, "Corrupted fake XML/user tool dialect leaked!"
    assert "FAILED test_add" in masked_tool_txt and "FAILED test_add" not in asst_tool_txt, "Tool output leaked into assistant loss mask!"
    print("[PASS] 8. Native Inkling tool_calls (<|content_invoke_tool_json|>) & role=tool (<|message_tool|>) round-trip verified")

    # 9. Verify Option 2 layout (50% long-range) + pure bias_only (0% LoRA, 0.0 near-bias grad) + compact splice dry-run
    m_opt1 = aac.build_layout_modes("opt1", 24)
    m_opt2 = aac.build_layout_modes("opt2", 24)
    assert m_opt1 == [1, 1, 2, 1, 3, 0] * 4, f"Unexpected opt1 modes: {m_opt1}"
    assert m_opt2 == [1, 2, 3, 1, 3, 0] * 4, f"Unexpected opt2 modes: {m_opt2}"
    assert [i for i, m in enumerate(m_opt2) if m == aac.MODE_SWA] == [0, 3, 6, 9, 12, 15, 18, 21]
    assert [i for i, m in enumerate(m_opt2) if m == aac.MODE_SWA_MID] == [1, 7, 13, 19]
    assert [i for i, m in enumerate(m_opt2) if m == aac.MODE_LSA] == [2, 4, 8, 10, 14, 16, 20, 22]
    assert [i for i, m in enumerate(m_opt2) if m == aac.MODE_GLOBAL] == [5, 11, 17, 23]

    # Verify bias_only autograd on tiny InklingAttentionBlock: 0.0 grad on <1024 near bias, finite non-zero grad on d>=1024
    torch.manual_seed(123)
    attn_mid = aac.InklingAttentionBlock(layer_idx=1, shared_norm=True, d_model=64, n_head=4, n_head_kv=2, head_dim=16, d_rel=4, rel_extent=1024, sconv_k=4)
    for p in attn_mid.parameters():
        torch.nn.init.normal_(p, std=0.05) if p.ndim >= 2 else torch.nn.init.ones_(p)
    attn_mid.extend_rel_bias(4096, init_mode="zero", init_scale=1.0, far_offset=-2.0)
    attn_mid.lsa_far_bias = torch.nn.Parameter(torch.tensor([-2.0], dtype=torch.float32), requires_grad=True)
    for name, p in attn_mid.named_parameters():
        if name == "rel_bias":
            p.data = p.data.float()
            p.requires_grad_(True)
            p.register_hook(lambda g: torch.cat([torch.zeros_like(g[:, :1024]), g[:, 1024:]], dim=1))
        elif name == "lsa_far_bias":
            p.requires_grad_(True)
        else:
            p.requires_grad_(False)
    assert attn_mid.lora_rank == 0 and len(attn_mid.lora_A) == 0

    tau_512 = torch.ones(512, 1, 1, dtype=torch.float32)
    tau_1280 = torch.ones(1280, 1, 1, dtype=torch.float32)
    # Short T=512: near bias grad MUST be identically 0.0 and far_bias grad identically 0.0
    x512 = torch.randn(512, 64, dtype=torch.bfloat16)
    y512 = attn_mid.forward_attn([x512], aac.MODE_SWA_MID, tau=tau_512, q_blk=256)
    y512.float().pow(2).mean().backward()
    assert float(attn_mid.rel_bias.grad[:, :1024].abs().max().item()) == 0.0, "Non-zero <1024 grad at T=512!"
    assert float(attn_mid.rel_bias.grad[:, 1024:].abs().max().item()) == 0.0, "Non-zero >=1024 grad at T=512!"
    attn_mid.zero_grad(set_to_none=True)

    # Long T=1280: <1024 grad MUST stay 0.0 while >=1024 rel_bias & lsa_far_bias grads are finite & non-zero!
    x1280 = torch.randn(1280, 64, dtype=torch.bfloat16)
    y1280 = attn_mid.forward_attn([x1280], aac.MODE_SWA_MID, tau=tau_1280, q_blk=256)
    y1280.float().pow(2).mean().backward()
    assert float(attn_mid.rel_bias.grad[:, :1024].abs().max().item()) == 0.0, "Non-zero <1024 grad at T=1280!"
    assert float(attn_mid.rel_bias.grad[:, 1024:1280].abs().max().item()) > 0.0, "Zero >=1024 far_rel_bias grad at T=1280!"
    assert attn_mid.lsa_far_bias.grad is not None and float(attn_mid.lsa_far_bias.grad.abs().item()) > 0.0, "Zero lsa_far_bias grad at T=1280!"

    # Verify MODE_LSA query-dependent far column (16, 1025) autograd: 0.0 grad at T=512, 0.0 <1024 grad + non-zero col[1024] & fb grad at T=1280
    attn_lsa = aac.InklingAttentionBlock(layer_idx=2, shared_norm=True, d_model=64, n_head=4, n_head_kv=2, head_dim=16, d_rel=4, rel_extent=1024, sconv_k=4)
    for p in attn_lsa.parameters():
        torch.nn.init.normal_(p, std=0.05) if p.ndim >= 2 else torch.nn.init.ones_(p)
    attn_lsa.enable_lsa_qgate()
    assert tuple(attn_lsa.rel_bias.shape) == (4, 1025) and float(attn_lsa.rel_bias[:, 1024].abs().max().item()) == 0.0
    attn_lsa.lsa_far_bias = torch.nn.Parameter(torch.tensor([-2.5], dtype=torch.float32), requires_grad=True)
    for name, p in attn_lsa.named_parameters():
        if name == "rel_bias":
            p.data = p.data.float()
            p.requires_grad_(True)
            p.register_hook(lambda g: torch.cat([torch.zeros_like(g[:, :1024]), g[:, 1024:]], dim=1))
        elif name == "lsa_far_bias":
            p.requires_grad_(True)
        else:
            p.requires_grad_(False)
    yl512 = attn_lsa.forward_attn([x512], aac.MODE_LSA, tau=tau_512, q_blk=256)
    yl512.float().pow(2).mean().backward()
    assert float(attn_lsa.rel_bias.grad[:, :1024].abs().max().item()) == 0.0, "Non-zero LSA <1024 grad at T=512!"
    assert float(attn_lsa.rel_bias.grad[:, 1024].abs().max().item()) == 0.0, "Non-zero LSA col[1024] grad at T=512!"
    attn_lsa.zero_grad(set_to_none=True)
    yl1280 = attn_lsa.forward_attn([x1280], aac.MODE_LSA, tau=tau_1280, q_blk=256)
    yl1280.float().pow(2).mean().backward()
    assert float(attn_lsa.rel_bias.grad[:, :1024].abs().max().item()) == 0.0, "Non-zero LSA <1024 grad at T=1280!"
    assert torch.isfinite(attn_lsa.rel_bias.grad[:, 1024]).all() and float(attn_lsa.rel_bias.grad[:, 1024].abs().max().item()) > 0.0, "Zero LSA col[1024] grad at T=1280!"
    assert attn_lsa.lsa_far_bias.grad is not None and float(attn_lsa.lsa_far_bias.grad.abs().item()) > 0.0, "Zero LSA lsa_far_bias grad at T=1280!"

    # Verify compact bias-only overlay dry-run splice with --bias-only --layout opt2 and (16, 1025) LSA qgate
    import tempfile
    import splice_combined_ai8h as sc  # type: ignore
    base_gguf = Path("/mnt/data/inkling2/Inkling-2-Mini-NVFP4-native-q8d.gguf")
    if base_gguf.is_file():
        with tempfile.TemporaryDirectory() as td:
            ov_p = Path(td) / "opt2_bias_only_test.pt"
            mod_l = [i for i, m in enumerate(m_opt2) if m in (aac.MODE_SWA_MID, aac.MODE_LSA)]
            layers_d = {
                il: {"rel_bias": torch.zeros(16, 4096 if m_opt2[il] == aac.MODE_SWA_MID else 1025, dtype=torch.float32)}
                for il in mod_l
            }
            fb = [-2.5 if m in (aac.MODE_SWA_MID, aac.MODE_LSA) else 0.0 for m in m_opt2]
            torch.save({
                "format": "inkling2_attn_surgery_v1",
                "layout": "opt2",
                "bias_only": True,
                "lsa_qgate": True,
                "n_phys": 24,
                "layer_modes": m_opt2,
                "swa_mid": 4096,
                "relative_extent_mid": 4096,
                "lsa_keep_min": 4096,
                "lsa_keep_frac": 0.12,
                "lsa_keep_max": 16384,
                "lsa_block": 64,
                "lsa_sinks": 128,
                "lsa_far_bias": fb,
                "mod_layers": mod_l,
                "layers": layers_d,
            }, ov_p)
            assert ov_p.stat().st_size < 3_000_000, f"Compact bias-only overlay too large: {ov_p.stat().st_size}"
            sc.splice_combined(base_gguf, [], ov_p, Path("/nonexistent"), Path(td) / "out.gguf", dry_run=True, bias_only=True, expected_layout="opt2")
            # Confirm guard catches missing --bias-only on compact overlay
            caught = False
            try:
                sc.splice_combined(base_gguf, [], ov_p, Path("/home/jakek/agy-inkmod/build-combined/bin/libggml-base.so.1"), Path(td) / "out.gguf", dry_run=True, bias_only=False, expected_layout="opt2")
            except ValueError:
                caught = True
            assert caught, "Expected ValueError when splicing compact bias-only overlay without --bias-only"
    print("[PASS] 9. Option 2 layout (50% long-range) + pure bias_only autograd (0.0 near grad) + compact splice dry-run verified")
    print("ALL_PHASE2_DRYRUN_CHECKS_PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
