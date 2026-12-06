# [S2-BORROW] prefix borrow between live slots (LLAMA_CACHE_BORROW=1, default off).
# Needs a local hybrid / recurrent model (its memory cannot be cut at any position, so the server keeps prompt
# checkpoints): set LLAMA_TEST_AGENT_CACHE_MODEL_FILE. Skipped otherwise.
# A tiny one: `test-llama-archs -a qwen35 -o <dir>` writes <dir>/qwen35-dense.gguf (5 MB, random weights).
import os
from pathlib import Path

import pytest
from utils import ServerPreset


@pytest.fixture(scope="session", autouse=True)
def load_server_presets():
    # Only an explicit local model file is used.
    pass


@pytest.fixture
def borrow_server(tmp_path, monkeypatch):
    def start(name, borrow, noreserve=False):
        model = os.environ.get("LLAMA_TEST_AGENT_CACHE_MODEL_FILE")
        if model is None:
            pytest.skip("SKIP prefix borrow: set LLAMA_TEST_AGENT_CACHE_MODEL_FILE to a local hybrid model")
        if not Path(model).is_file() or not os.access(model, os.R_OK) or Path(model).stat().st_size == 0:
            pytest.fail(f"LLAMA_TEST_AGENT_CACHE_MODEL_FILE is unusable: {model}")
        server = ServerPreset.tinyllama2()
        server.model_file = model
        server.model_hf_repo = server.model_hf_file = None
        server.n_ctx = 16384
        server.n_slots = 2
        server.n_batch = 256
        server.n_ubatch = 128
        server.n_threads = 2
        server.n_gpu_layer = 0
        server.cache_ram = 0
        server.server_slots = True
        server.slot_save_path = str(tmp_path)
        server.log_path = str(tmp_path / f"{name}.log")
        monkeypatch.setenv("LLAMA_ARG_DEVICE", "none")
        monkeypatch.setenv("LLAMA_ARG_NO_CACHE_DISK", "1")
        monkeypatch.setenv("LLAMA_ARG_CTX_CHECKPOINTS", "8")
        monkeypatch.setenv("LLAMA_CACHE_BORROW", "1" if borrow else "0")
        monkeypatch.setenv("LLAMA_CACHE_BORROW_STARTED", "1" if borrow else "0")
        monkeypatch.setenv("LLAMA_MEMCP_NORESERVE", "1" if noreserve else "0")
        server.start()
        return server

    return start


def agent_complete(server, prompt, slot, cache=True):
    response = server.make_request("POST", "/completion", data={
        "prompt": prompt, "id_slot": slot, "temperature": 0, "seed": 42,
        "n_predict": 16, "ignore_eos": True, "return_tokens": True, "cache_prompt": cache,
    })
    assert response.status_code == 200, response.body
    assert len(response.body["tokens"]) == 16
    return response.body


def erase_slot(server, slot):
    response = server.make_request("POST", f"/slots/{slot}?action=erase", data={})
    assert response.status_code == 200, response.body


PARENT = [5 + i % 24 for i in range(4096)]
# The fork is near the parent's end: on a raw token prompt the server keeps checkpoints only near the end of the prompt
# (4 and 4 + n_ubatch tokens before it), and the borrow needs one inside the shared prefix.
CHILD = PARENT[:4000] + [5 + (i * 7 + 1) % 23 for i in range(256)]


@pytest.mark.parametrize("noreserve", [False, True])
def test_borrow_prefix_and_donor_isolation(borrow_server, noreserve):
    server = borrow_server("borrow-on", borrow=True, noreserve=noreserve)
    cold = agent_complete(server, CHILD, 1, cache=False)
    erase_slot(server, 1)
    first = agent_complete(server, PARENT, 0)
    reused = agent_complete(server, CHILD, 1)
    log = Path(server.log_path).read_text()
    assert "prefix borrow: ON" in log
    assert "prefix borrow ENGAGED" in log
    # same tokens as the cold read of the child prompt, with part of the prompt taken from the parent's slot
    assert reused["tokens"] == cold["tokens"]
    assert 0 < reused["timings"]["prompt_n"] < len(CHILD)
    # the parent's slot is untouched: same answer, still cached
    donor_again = agent_complete(server, PARENT, 0)
    assert donor_again["tokens"] == first["tokens"]
    assert donor_again["timings"]["prompt_n"] < len(PARENT)


def test_borrow_off_reads_the_child_prompt(borrow_server):
    server = borrow_server("borrow-off", borrow=False)
    agent_complete(server, PARENT, 0)
    child = agent_complete(server, CHILD, 1)
    log = Path(server.log_path).read_text()
    assert "prefix borrow" not in log
    assert child["timings"]["prompt_n"] == len(CHILD)
