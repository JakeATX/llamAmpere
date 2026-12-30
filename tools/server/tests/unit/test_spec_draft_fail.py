import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
import pytest
from utils import *

# A failed step of the draft model must cost the drafts and nothing else: the replies of all slots complete, and the
# server lives. LLAMA_TEST_DRAFT_FAIL=<step>:<n>[:throw] lets the n-th decode of the draft model inside a step fail.
# Needs LLAMA_TEST_MTP_MODEL_FILE (a model with an MTP head; test-mtp-state --save-model writes a small one for the CPU).

N_VOCAB = 29  # ids 3 to 31: the small model has no more
LONG = [3 + (i * i + 5 * i) % N_VOCAB for i in range(160)]
SHORT = [3 + (7 * i) % N_VOCAB for i in range(40)]


def make_server(monkeypatch, tmp_path, fail: str | None, n_slots: int = 2, ctx: int = 1024, **env) -> ServerProcess:
    model = os.environ.get("LLAMA_TEST_MTP_MODEL_FILE")
    if not model:
        pytest.skip("LLAMA_TEST_MTP_MODEL_FILE (a model with an MTP head) not set")
    for k, v in {"LLAMA_TEST_DRAFT_FAIL": fail, "LLAMA_SPEC_FAIL_SOFT": None, "LLAMA_SPEC_HYBRID_NGRAM": "0", **env}.items():
        if v is None:
            monkeypatch.delenv(k, raising=False)
        else:
            monkeypatch.setenv(k, v)
    s = ServerProcess()
    s.model_hf_repo = None
    s.model_hf_file = None
    s.model_file = model
    s.offline = True
    s.n_ctx = ctx * n_slots
    s.n_batch = 64
    s.n_ubatch = 64
    s.n_slots = n_slots
    s.temperature = 0.0
    s.spec_type = "draft-mtp"
    s.spec_draft_n_max = 3
    s.server_slots = True
    s.slot_save_path = str(tmp_path)
    s.log_path = str(tmp_path / "server.log")
    s.start()
    return s


def complete(s: ServerProcess, prompt, n_predict: int, slot: int = -1, cache: bool = True, stop=()):
    return s.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "ignore_eos": True, "seed": 1,
        "id_slot": slot, "cache_prompt": cache, "return_tokens": True, "stop": list(stop), "loop_guard": False,
    })


def check(res, n_predict: int):
    assert res.status_code == 200, res.body
    assert res.body["tokens_predicted"] == n_predict
    return res.body["tokens"]


def log(s: ServerProcess) -> str:
    with open(s.log_path, errors="replace") as f:
        return f.read()


def pair(s: ServerProcess, n_slots: int):
    """one short and one long reply; the long one goes on alone, with the row numbers of a smaller batch"""
    jobs = [(complete, (s, SHORT, 9, 0)), (complete, (s, LONG, 48, 1))] if n_slots == 2 else [(complete, (s, LONG, 48, 0))]
    out = parallel_function_calls(jobs)
    return [check(r, n) for r, n in zip(out, (9, 48) if n_slots == 2 else (48,))]


# copies: drafts from the text are accepted here, those of the small model's head never are
@pytest.mark.parametrize("copies", ["0", "1"])
@pytest.mark.parametrize("n_slots", [1, 2])
@pytest.mark.parametrize("how", ["", ":throw"])
@pytest.mark.parametrize("step", ["batch", "draft"])
def test_every_step_can_fail(monkeypatch, tmp_path, step, how, n_slots, copies):
    s = make_server(monkeypatch, tmp_path, None, n_slots, LLAMA_SPEC_HYBRID_NGRAM=copies)
    ref = pair(s, n_slots)
    s.stop()

    n_hit = 0
    for n in list(range(1, 13)) + [16, 21, 27, 34]:
        s = make_server(monkeypatch, tmp_path, f"{step}:{n}{how}", n_slots, LLAMA_SPEC_HYBRID_NGRAM=copies)
        try:
            got = pair(s, n_slots)
            hit = "failed in step" in log(s)
            n_hit += hit
            assert got == ref, f"{step}:{n}{how}: other text"
            if hit:
                # the next prompt drafts again, on every slot
                for i in range(n_slots):
                    r = complete(s, LONG[7:], 24, i)
                    check(r, 24)
                    assert r.body["timings"].get("draft_n", 0) > 0, f"{step}:{n}{how}: slot {i} got no drafts back"
        finally:
            s.stop()
    if step == "batch" and n_hit == 0:
        pytest.skip("this model feeds its drafter in the draft step only")
    assert n_hit >= 3


@pytest.mark.parametrize("how", ["", ":throw"])
def test_failure_after_a_neighbour_left(monkeypatch, tmp_path, how):
    # Slot 0 ends on a stop word, so its last batch still carries drafts and the rows of slot 1 start behind them. In the
    # next batch slot 1 is alone. When the drafter fails right there, the row numbers of the last batch point past the end.
    s = make_server(monkeypatch, tmp_path, None)
    res = complete(s, SHORT, 48, 0)
    check(res, 48)
    word = res.body["content"][:12]
    assert res.body["content"].find(word) == 0 and len(word) == 12
    ref = check(complete(s, LONG, 48, 1), 48)
    s.stop()

    after = []
    for n in range(1, 33):
        s = make_server(monkeypatch, tmp_path, f"batch:{n}{how}")
        try:
            res = complete(s, [SHORT, LONG], 48, stop=[word])  # one request: both start in the same round, every time
            assert res is not None, f"batch:{n}{how}: the server died"
            assert res.status_code == 200, res.body
            short, long = res.body
            assert short["stopping_word"] == word and short["id_slot"] == 0
            assert long["tokens"] == ref, f"batch:{n}{how}: other text"
            for _ in range(100):  # the reply can be here before the log line
                text = log(s)
                if "release: id  1" in text:
                    break
                time.sleep(0.05)
            fail, left = text.find("failed in step"), text.find("release: id  0")
            assert 0 <= left < text.find("release: id  1")
            if fail >= 0:
                after.append(fail > left)
        finally:
            s.stop()
        if after[-2:] == [True, True]:
            break
    if not after:
        pytest.skip("this model feeds its drafter in the draft step only")
    # the first failure behind the end of slot 0 is the one in the very next batch
    assert False in after and True in after, f"the batch after slot 0 was not reached: {after}"


def test_switch_off_ends_the_request(monkeypatch, tmp_path):
    s = make_server(monkeypatch, tmp_path, "draft:2:throw", 1, LLAMA_SPEC_FAIL_SOFT="0")
    try:
        assert complete(s, LONG, 48, 0).status_code == 500
        check(complete(s, LONG, 8, 0), 8)
    finally:
        s.stop()


def test_saved_slot_without_draft_state(monkeypatch, tmp_path):
    s = make_server(monkeypatch, tmp_path, "draft:3:throw", 2)
    try:
        text = check(complete(s, LONG, 24, 0), 24)
        assert "failed in step" in log(s)
        res = s.make_request("POST", "/slots/0?action=save", data={"filename": "lost.bin"})
        assert res.status_code == 200, res.body
        res = s.make_request("POST", "/slots/1?action=restore", data={"filename": "lost.bin"})
        assert res.status_code == 200, res.body
        assert "the saved text has no drafter state" in log(s)
        r = complete(s, LONG + text, 24, 1)
        check(r, 24)
        assert r.body["timings"].get("draft_n", 0) > 0  # a short text is read again for the drafts
    finally:
        s.stop()


def test_loaded_chat_keeps_its_draft_state(monkeypatch, tmp_path):
    # chat A goes to the prompt cache with its draft state, chat B loses its drafts in the same slot, then A comes back
    s = make_server(monkeypatch, tmp_path, None, 1)
    a = check(complete(s, LONG, 24, 0), 24)
    s.stop()
    for nth in range(48, 160, 4):
        s = make_server(monkeypatch, tmp_path, f"draft:{nth}:throw", 1)
        try:
            assert check(complete(s, LONG, 24, 0), 24) == a
            if "failed in step" in log(s):
                continue
            check(complete(s, [5, 6] + SHORT[::-1], 48, 0), 48)
            if "failed in step" not in log(s):
                continue
            r = complete(s, LONG + a + [4, 5], 24, 0)
            check(r, 24)
            assert "found better prompt" in log(s) or "restored prompt" in log(s)
            assert r.body["timings"]["cache_n"] > len(LONG) // 2, "chat A was read again"
            assert r.body["timings"].get("draft_n", 0) > 0, "chat A lost its drafts"
            return
        finally:
            s.stop()
    pytest.fail("no failure inside chat B")


@pytest.mark.parametrize("step", ["draft", "batch"])
@pytest.mark.parametrize("copies", ["0", "1"])
def test_slot_used_again_after_a_failure(monkeypatch, tmp_path, step, copies):
    # The drafter fails while slot 0 writes the last tokens of its reply. Slot 1 writes on and drafts, then slot 0 gets
    # another request: same text as without a failure, and drafts again. (That nothing stays marked for slot 0 inside the
    # drafter cannot be seen here: test-mtp-state --draft-failure-only.)
    other = [4, 9] + SHORT[::-1]
    n_long = 4000

    def run(s: ServerProcess):
        with ThreadPoolExecutor(1) as pool:
            long = pool.submit(complete, s, LONG, n_long, 1)
            while s.make_request("GET", "/slots").body[1]["is_processing"] is False:
                time.sleep(0.002)
            out = [check(complete(s, SHORT, 9, 0), 9)]
            time.sleep(0.02)  # some rounds of slot 1 alone
            busy = not long.done()
            res = complete(s, other, 24, 0)
            out.append(check(res, 24))
            return out + [check(long.result(), n_long)], busy, res.body["timings"].get("draft_n", 0)

    s = make_server(monkeypatch, tmp_path, None, ctx=6144, LLAMA_SPEC_HYBRID_NGRAM=copies)
    ref = [check(complete(s, SHORT, 9, 0), 9), check(complete(s, other, 24, 0), 24), check(complete(s, LONG, n_long, 1), n_long)]
    s.stop()

    n_hit = 0
    for n in range(1, 17):
        s = make_server(monkeypatch, tmp_path, f"{step}:{n}:throw", ctx=6144, LLAMA_SPEC_HYBRID_NGRAM=copies)
        try:
            got, busy, n_draft = run(s)
            assert got == ref, f"{step}:{n}: other text"
            assert busy, "slot 1 was done too early for this test"
            text = log(s)
            if 0 <= text.find("failed in step") < text.find("release: id  0"):
                n_hit += 1
            # rounds of slot 1 count too: on a busy machine the failure can come after the next request began, and that
            # request then rightly goes on without drafts
            begins = [m.start() for m in re.finditer(r"launch_slot_: id  0 \| task \d", text)]
            assert len(begins) == 2, text
            if text.find("failed in step") < begins[1]:
                assert n_draft > 0, f"{step}:{n}: no drafts for the next request"
        finally:
            s.stop()
    if step == "batch" and n_hit == 0:
        pytest.skip("this model feeds its drafter in the draft step only")
    assert n_hit >= 3


@pytest.mark.parametrize("how", ["", ":throw"])
def test_prompt_starts_in_the_round_of_a_failure(monkeypatch, tmp_path, how):
    # Three prompts for two slots. The second ends early on a stop word, the third takes its slot in the next round, and the
    # tokens the second left behind ride along in the other slot's draft decode of that round. When that decode fails, the new
    # prompt gets its drafts back in the same round and must keep them.
    other = [4, 9] + SHORT[::-1]
    s = make_server(monkeypatch, tmp_path, None, LLAMA_SPEC_DEFER_CATCHUP="1")
    res = complete(s, SHORT, 48, 0)
    check(res, 48)
    word = res.body["content"][:12]
    ref = [check(complete(s, p, 48, i), 48) for i, p in enumerate([LONG, other])]
    waits = "catch-up rows ride along" in log(s)
    s.stop()
    if not waits:
        pytest.skip("this model's drafter keeps no rows back")

    n_hit = 0
    for n in range(2, 34):
        s = make_server(monkeypatch, tmp_path, f"draft:{n}{how}", LLAMA_SPEC_DEFER_CATCHUP="1")
        try:
            res = complete(s, [LONG, SHORT, other], 48, stop=[word])  # one request: the same rounds every time
            assert res is not None and res.status_code == 200, res and res.body
            long, short, new = res.body
            assert short["stopping_word"] == word and new["id_slot"] == short["id_slot"] != long["id_slot"]
            assert [long["tokens"], new["tokens"]] == ref, f"draft:{n}{how}: other text"
            behind = log(s).split("failed in step", 1)[-1]
            if any(f"id  {new['id_slot']}" in line and "back on" in line for line in behind.splitlines()):
                n_hit += 1
                assert new["timings"].get("draft_n", 0) > 0, f"draft:{n}{how}: the drafts were back on and went off again"
        finally:
            s.stop()
    assert n_hit >= 1


@pytest.mark.parametrize("n_fail", [1, 2, 5])
def test_long_chat_gets_its_drafts_back(monkeypatch, tmp_path, n_fail):
    # three turns of a chat with more than 4,096 cached tokens, the drafter fails in the first reply
    chat = [3 + (i * i * 3 + 7 * i) % N_VOCAB for i in range(4500)]

    def turns(s: ServerProcess):
        text, out = list(chat), []
        for turn in range(3):
            res = complete(s, text, 32, 0)
            new = check(res, 32)
            out.append((new, res.body["timings"]))
            text = text + new + SHORT[turn * 8:turn * 8 + 8]
        return out

    s = make_server(monkeypatch, tmp_path, None, 1, ctx=6144)
    ref = turns(s)
    s.stop()

    s = make_server(monkeypatch, tmp_path, f"draft:{n_fail}:throw", 1, ctx=6144)
    try:
        got = turns(s)
        assert "failed in step" in log(s)
        assert [g[0] for g in got] == [r[0] for r in ref], "other text"
        for turn in (1, 2):
            assert got[turn][1]["cache_n"] == ref[turn][1]["cache_n"], f"turn {turn}: the chat was read again"
            assert got[turn][1].get("draft_n", 0) > 0, f"turn {turn}: no drafts"
    finally:
        s.stop()


@pytest.mark.parametrize("n_slots", [2, 4])
def test_waiting_rows_of_all_slots(monkeypatch, tmp_path, n_slots):
    # LLAMA_SPEC_DEFER_CATCHUP=1: accepted tokens of all slots wait for the next draft decode. When that fails, every slot
    # whose tokens were in it has lost them.
    jobs = [(LONG[i:], 24 + 17 * i) for i in range(n_slots)]
    s = make_server(monkeypatch, tmp_path, None, n_slots, LLAMA_SPEC_DEFER_CATCHUP="1")
    ref = [check(complete(s, p, n, i), n) for i, (p, n) in enumerate(jobs)]
    waits = "catch-up rows ride along" in log(s)
    s.stop()
    if not waits:
        pytest.skip("this model's drafter keeps no rows back")
    n_hit = 0
    for n in list(range(2, 12)) + [17, 23, 31]:
        for how in ("", ":throw"):
            s = make_server(monkeypatch, tmp_path, f"draft:{n}{how}", n_slots, LLAMA_SPEC_DEFER_CATCHUP="1")
            try:
                out = parallel_function_calls([(complete, (s, p, k, i)) for i, (p, k) in enumerate(jobs)])
                assert [check(r, k) for r, (_, k) in zip(out, jobs)] == ref, f"draft:{n}{how}: other text"
                n_hit += "failed in step" in log(s)
                assert "process() hook may not have run" not in log(s).split("failed in step")[-1]
            finally:
                s.stop()
    assert n_hit >= 6
