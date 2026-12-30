import random
import struct

import pytest
from utils import *

# A chat that goes on with other LoRA scales must not use the cells of the old ones. The adapters are random


@pytest.fixture(scope="session", autouse=True)
def load_server_presets():
    # Only the preset of the first test's model is used.
    pass


def write_gguf(path, kv, tensors, seed):
    def text(t):
        return struct.pack("<Q", len(t)) + t.encode()

    rng = random.Random(seed)
    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv))
    for key, value in kv.items():
        out += text(key)
        if isinstance(value, str):
            out += struct.pack("<I", 8) + text(value)
        elif isinstance(value, float):
            out += struct.pack("<If", 6, value)
        else:
            out += struct.pack("<II", 4, value)
    data = b""
    for name, shape in tensors.items():
        out += text(name) + struct.pack("<I", len(shape)) + struct.pack(f"<{len(shape)}Q", *shape) + struct.pack("<IQ", 0, len(data))
        n = 1
        for d in shape:
            n *= d
        data += struct.pack(f"<{n}f", *[rng.gauss(0, 0.5) for _ in range(n)])
        data += bytes(-len(data) % 32)
    path.write_bytes(out + bytes(-len(out) % 32) + data)


@pytest.fixture
def make(tmp_path, monkeypatch):
    monkeypatch.setenv("LLAMA_ARG_DEVICE", "none")
    size = []

    def run(lora=None):
        server = ServerPreset.tinyllama2()
        server.n_gpu_layer = 0
        server.n_ctx = 1024
        server.n_slots = 2
        server.temperature = 0.0
        server.cache_ram = 0
        if lora and not size:
            server.start()
            size.append(server.make_request("GET", "/v1/models").body["data"][0]["meta"]["n_embd"])
            server.stop()
        if lora:
            path = tmp_path / f"lora{lora}.gguf"
            write_gguf(path, {"general.type": "adapter", "general.architecture": "llama", "adapter.type": "lora", "adapter.lora.alpha": 4.0},
                       {"blk.0.attn_output.weight.lora_a": (size[0], 4), "blk.0.attn_output.weight.lora_b": (4, size[0])}, lora)
            server.lora_files = [str(path)]
        server.start()
        return server

    return run


PROMPT = [1] + [random.Random(7).randrange(300, 500) for _ in range(60)]


def ask(server, cache=True, slot=0, **kw):
    res = server.make_request("POST", "/completion", data={
        "prompt": PROMPT, "id_slot": slot, "n_predict": 8, "ignore_eos": True, "cache_prompt": cache, "n_probs": 3, **kw})
    assert res.status_code == 200, res.body
    return res.body


def probs(body):
    return [t["logprob"] for p in body["completion_probabilities"] for t in p["top_logprobs"]]


def same(a, b):
    return a["content"] == b["content"] and all(abs(x - y) < 1e-2 for x, y in zip(probs(a), probs(b)))


def scales(server, scale):
    assert server.make_request("POST", "/lora-adapters", data=[{"id": 0, "scale": scale}]).status_code == 200


def test_cells_of_other_scales_are_not_reused(make):
    server = make(lora=1)
    fresh_on = ask(server, cache=False, slot=1)
    scales(server, 0.0)
    fresh_off = ask(server, cache=False, slot=1)
    assert not same(fresh_on, fresh_off)

    # the scale of the server changes between two turns
    scales(server, 1.0)
    assert same(ask(server), fresh_on)
    scales(server, 0.0)
    res = ask(server)
    assert res["timings"]["cache_n"] == 0
    assert same(res, fresh_off)
    # a request without scales behind one with its own
    assert same(ask(server, lora=[{"id": 0, "scale": 1.0}]), fresh_on)
    res = ask(server)
    assert res["timings"]["cache_n"] == 0
    assert same(res, fresh_off)
    # nothing changed: the cells are used
    assert ask(server)["timings"]["cache_n"] > 0
