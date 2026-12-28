import os
import pytest
from utils import *

# A failed step of the draft model must cost the drafts and nothing else: the replies of all slots complete, and the
# server lives. LLAMA_TEST_DRAFT_FAIL=<step>:<n>[:throw] lets the n-th decode of the draft model inside a step fail.
# Needs LLAMA_TEST_MTP_MODEL_FILE (a model with an MTP head; test-mtp-state --save-model writes a small one for the CPU).

N_VOCAB = 29  # ids 3 to 31: the small model has no more
LONG = [3 + (i * i + 5 * i) % N_VOCAB for i in range(160)]
SHORT = [3 + (7 * i) % N_VOCAB for i in range(40)]


def make_server(monkeypatch, tmp_path, fail: str | None, n_slots: int = 2, **env) -> ServerProcess:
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
    s.n_ctx = 1024 * n_slots
    s.n_batch = 64
    s.n_ubatch = 64
    s.n_slots = n_slots
    s.temperature = 0.0
    s.spec_type = "draft-mtp"
    s.spec_draft_n_max = 3
    s.slot_save_path = str(tmp_path)
    s.log_path = str(tmp_path / "server.log")
    s.start()
    return s


def complete(s: ServerProcess, prompt, n_predict: int, slot: int = -1, cache: bool = True):
    return s.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "ignore_eos": True, "seed": 1,
        "id_slot": slot, "cache_prompt": cache, "return_tokens": True,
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
        assert r.body["timings"]["draft_n"] > 0  # a short text is read again for the drafts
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
            assert r.body["timings"]["draft_n"] > 0, "chat A lost its drafts"
            return
        finally:
            s.stop()
    pytest.fail("no failure inside chat B")
