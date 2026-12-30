# --cvec-think: a control vector that acts inside the thinking block only, and only for the requests that ask for it.
# The vector is made up (random directions): the tests look at which tokens it acts on, not at what it does to the text.
import random
import struct
from concurrent.futures import ThreadPoolExecutor

import pytest
from utils import ServerPreset

START = 3   # thinking tokens without the vector
DEADLINE = 40


@pytest.fixture(scope="session", autouse=True)
def load_server_presets():
    # Only the preset of the first test's model is used.
    pass


def write_vector(path, n_embd):
    # a GGUF with directions for the layers 1 and 2
    def text(t):
        return struct.pack("<Q", len(t)) + t.encode()

    rng = random.Random(1)
    size = (4 * n_embd + 31) // 32 * 32
    out = b"GGUF" + struct.pack("<IQQ", 3, 2, 2)
    out += text("general.architecture") + struct.pack("<I", 8) + text("controlvector")
    out += text("controlvector.layer_count") + struct.pack("<II", 4, 2)
    for i in range(2):
        out += text(f"direction.{i + 1}") + struct.pack("<IQIQ", 1, n_embd, 0, i * size)
    out += bytes(-len(out) % 32)
    for _ in range(2):
        data = struct.pack(f"<{n_embd}f", *[rng.gauss(0, 0.3) for _ in range(n_embd)])
        out += data + bytes(size - len(data))
    path.write_bytes(out)


@pytest.fixture
def start(tmp_path, monkeypatch):
    monkeypatch.setenv("LLAMA_ARG_DEVICE", "none")

    def run(name, vector=True, think=f"{START}:{DEADLINE}", think_all=False, spec=False, cache_ram=0, n_ubatch=64):
        server = ServerPreset.tinyllama2()
        server.n_ctx = 4096
        server.n_slots = 2
        server.n_batch = 256
        server.n_ubatch = n_ubatch
        server.n_threads = 2
        server.n_gpu_layer = 0
        server.server_slots = True
        server.temperature = 0.0
        server.cache_ram = cache_ram
        server.log_path = str(tmp_path / f"{name}.log")
        if vector:
            path = tmp_path / "vector.gguf"
            if not path.exists():
                probe = ServerPreset.tinyllama2()
                probe.n_gpu_layer = 0
                probe.start()
                meta = probe.make_request("GET", "/v1/models").body["data"][0]["meta"]
                probe.stop()
                write_vector(path, meta["n_embd"])
            server.control_vector = str(path)
            server.cvec_think = think
            server.cvec_think_all = think_all
        if spec:
            # the model drafts for itself, without the vector: some drafts are kept, some are not
            server.model_draft = server.model_file
            server.model_draft_hf_repo = None if server.model_file else server.model_hf_repo
            server.spec_type = "draft-simple"
            server.spec_draft_n_min = 1
            server.spec_draft_n_max = 6
        server.start()
        return server

    return run


def ids(server, text):
    return server.make_request("POST", "/tokenize", data={"content": text, "add_special": False}).body["tokens"]


def words(n, seed=0):
    rng = random.Random(seed)
    return [rng.randrange(300, 500) for _ in range(n)]


def complete(server, prompt, steer=None, slot=0, n=24, cache=True, end="stop here", **kw):
    data = {"prompt": prompt, "id_slot": slot, "temperature": 0, "n_predict": n, "ignore_eos": True, "return_tokens": True,
            "cache_prompt": cache, "n_probs": 3, "reasoning_budget_start_tag": "think now", "reasoning_budget_end_tags": [end], **kw}
    if steer is not None:
        data["cvec_think"] = steer
    res = server.make_request("POST", "/completion", data=data)
    assert res.status_code == 200, res.body
    return res.body


def rows(body):
    return [(p["id"], [(t["id"], t["logprob"]) for t in p["top_logprobs"]]) for p in body["completion_probabilities"]]


def close(a, b, eps=2e-3):
    return a["tokens"] == b["tokens"] and all(abs(x[1] - y[1]) < eps for p, q in zip(rows(a), rows(b)) for x, y in zip(p[1], q[1]))


def test_only_asked_requests_and_only_in_the_block(start):
    plain = start("plain", vector=False)
    think = ids(plain, "think now")
    head, body, tail = words(70), words(60, 1), words(30, 2)
    prompt = head + think + body
    a = [complete(plain, p, cache=False) for p in (prompt, head + body)]
    plain.stop()

    server = start("on")
    # not asked for: the bits of a server without a vector
    b = [complete(server, p, cache=False) for p in (prompt, head + body)]
    assert [rows(x) for x in b] == [rows(x) for x in a]
    # asked for, but the prompt has no thinking block
    assert rows(complete(server, head + body, steer=True, cache=False)) == rows(a[1])
    # inside the block
    assert rows(complete(server, prompt, steer=True, cache=False)) != rows(a[0])
    # the block has fewer tokens than START: the first reply tokens have the plain bits, later ones do not
    short = complete(server, head + think, steer=True, cache=False)
    ref = complete(server, head + think, cache=False)
    assert rows(short)[: START + 1] == rows(ref)[: START + 1] and rows(short)[START + 1] != rows(ref)[START + 1]
    # raw prompts without tags cannot be steered
    res = server.make_request("POST", "/completion", data={"prompt": tail, "n_predict": 1, "cvec_think": True})
    assert res.status_code == 400 and "tags" in str(res.body)


def test_all_requests_and_missing_flag(start):
    server = start("all", think_all=True)
    prompt = words(70) + ids(server, "think now") + words(60, 1)
    on = complete(server, prompt, cache=False)
    assert rows(on) == rows(complete(server, prompt, steer=True, cache=False))
    assert rows(on) != rows(complete(server, prompt, steer=False, cache=False))
    server.stop()
    server = start("without", think=None)
    res = server.make_request("POST", "/completion", data={"prompt": prompt, "n_predict": 1, "cvec_think": True})
    assert res.status_code == 400 and "--cvec-think" in str(res.body)
    # the field reaches the request through the other chat formats too
    for path, body in (("/v1/messages", {"max_tokens": 1, "messages": [{"role": "user", "content": "x"}]}), ("/v1/responses", {"input": "x"})):
        res = server.make_request("POST", path, data={**body, "cvec_think": True})
        assert res.status_code == 400 and "--cvec-think" in str(res.body)


@pytest.mark.parametrize("cache_ram", [0, 64])
def test_cached_against_fresh(start, cache_ram):
    # a CPU rounds a row differently with the number of rows computed together (also without a vector), and a warm
    # run cuts the prompt elsewhere than a fresh one: one row at a time, both compute the same
    server = start("cache", cache_ram=cache_ram, n_ubatch=1)
    think = ids(server, "think now")
    first_steered = 70 + len(think) + START
    prompt = words(70) + think + words(60, 1)
    fresh = {s: complete(server, prompt, steer=s, cache=False, slot=1) for s in (True, False)}
    assert not close(fresh[True], fresh[False])
    # the other kind of chat may keep the prompt up to the first steered token only
    for steer in (True, False, True):
        now = complete(server, prompt, steer=steer)
        assert close(now, fresh[steer])
        if cache_ram == 0: # else an older chat of the same kind may come back from the RAM cache
            assert now["timings"]["cache_n"] <= first_steered
    # the same kind keeps all of it, and the next turn continues as if it was read at once
    again = complete(server, prompt, steer=True)
    assert again["timings"]["cache_n"] > first_steered and close(again, fresh[True])
    longer = prompt + again["tokens"] + ids(server, "stop here") + words(20, 3)
    warm = complete(server, longer, steer=True)
    assert warm["timings"]["cache_n"] > len(prompt)
    assert close(warm, complete(server, longer, steer=True, cache=False, slot=1))


def test_side_by_side(start):
    server = start("two")
    prompt = words(70) + ids(server, "think now") + words(10, 1)
    want = {s: complete(server, prompt, steer=s, cache=False, n=60) for s in (True, False)}
    assert want[True]["tokens"] != want[False]["tokens"] or rows(want[True]) != rows(want[False])
    with ThreadPoolExecutor(2) as pool:
        got = {s: pool.submit(complete, server, prompt, steer=s, slot=i, cache=False, n=60) for i, s in enumerate((True, False))}
    for s in (True, False):
        # rows of both slots share a ubatch here, so the CPU rounding differs from a run alone (up to 0.007 without a
        # vector); the vector on the wrong slot moves log-probabilities by tenths
        assert close(got[s].result(), want[s], eps=2e-2)


def test_drafts_across_the_end_of_the_block(start):
    # the end tag is a token of the reply itself, so drafts run across it, and across START and DEADLINE
    server = start("nodraft")
    think = ids(server, "think now")
    loop = words(6, 4)
    prompt = words(30) + loop * 6 + think + loop
    first = complete(server, prompt, steer=True, cache=False, n=64)
    texts = [server.make_request("POST", "/detokenize", data={"tokens": [t]}).body["content"] for t in first["tokens"]]
    end = next((x for x, t in zip(texts[20:], first["tokens"][20:]) if x.strip() and ids(server, x) == [t]), None)
    if end is None:
        pytest.skip("no token of the reply can serve as a tag")
    want = complete(server, prompt, steer=True, cache=False, n=64, end=end)
    server.stop()
    server = start("draft", spec=True)
    got = complete(server, prompt, steer=True, cache=False, n=64, end=end)
    n_draft, n_kept = got["timings"].get("draft_n", 0), got["timings"].get("draft_n_accepted", 0)
    assert 0 < n_kept < n_draft
    assert close(got, want)
