import random
import struct
import time

import pytest
from utils import *

# A chat that goes on with other LoRA scales must not use the cells of the old ones, and a slot file must not be restored
# into a server with another model, LoRA adapter or control vector. The adapters and vectors are random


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

    def run(lora=None, vector=None):
        server = ServerPreset.tinyllama2()
        server.n_gpu_layer = 0
        server.n_ctx = 1024
        server.n_slots = 2
        server.temperature = 0.0
        server.cache_ram = 0
        server.slot_save_path = str(tmp_path)
        server.log_path = str(tmp_path / "server.log")
        if (lora or vector) and not size:
            server.start()
            size.append(server.make_request("GET", "/v1/models").body["data"][0]["meta"]["n_embd"])
            server.stop()
        if lora:
            path = tmp_path / f"lora{lora}.gguf"
            write_gguf(path, {"general.type": "adapter", "general.architecture": "llama", "adapter.type": "lora", "adapter.lora.alpha": 4.0},
                       {"blk.0.attn_output.weight.lora_a": (size[0], 4), "blk.0.attn_output.weight.lora_b": (4, size[0])}, lora)
            server.lora_files = [str(path)]
        if vector:
            path = tmp_path / f"vector{vector}.gguf"
            write_gguf(path, {"general.architecture": "controlvector", "controlvector.layer_count": 1}, {"direction.1": (size[0],)}, vector)
            server.control_vector = str(path)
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


def action(server, name, slot=0, file="chat.bin"):
    return server.make_request("POST", f"/slots/{slot}?action={name}", data={"filename": file})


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


def test_slot_file_keeps_its_scales(make):
    server = make(lora=1)
    on = ask(server)
    assert action(server, "save").status_code == 200
    assert action(server, "restore", 1).status_code == 200
    res = ask(server, slot=1)
    assert res["timings"]["cache_n"] > 0 and same(res, on)
    # restored cells of scale 1 for a request with scale 0
    scales(server, 0.0)
    off = ask(server, cache=False)
    assert action(server, "restore", 1).status_code == 200
    res = ask(server, slot=1)
    assert res["timings"]["cache_n"] == 0 and same(res, off) and not same(off, on)
    server.stop()
    # another start with the same adapter
    server = make(lora=1)
    assert action(server, "restore").status_code == 200
    res = ask(server)
    assert res["timings"]["cache_n"] > 0 and same(res, on)


@pytest.mark.parametrize("saved,own,name", [
    (dict(lora=1), dict(lora=2), "LoRA adapters"),
    (dict(lora=1), dict(), "LoRA adapters"),
    (dict(vector=1), dict(), "control vector"),
    (dict(vector=1), dict(vector=2), "control vector"),
    (dict(vector=1), dict(vector=1), None),
])
def test_slot_file_of_another_server(make, saved, own, name, tmp_path):
    server = make(**saved)
    ask(server)
    assert action(server, "save").status_code == 200
    server.stop()
    server = make(**own)
    ask(server)
    res = action(server, "restore")
    if name is None:
        assert res.status_code == 200
        return
    assert res.status_code == 400 and f"another {name}" in res.body["error"]["message"]
    assert ask(server)["timings"]["cache_n"] > 0  # the slot kept its chat
    # an older version's file: restored, with a warning
    (tmp_path / "chat.bin..id").unlink()
    assert action(server, "restore").status_code == 200
    for _ in range(100):  # the log is written by a thread of its own, the line can come after the reply
        if "not checked that the slot file belongs to this model" in (tmp_path / "server.log").read_text(errors="replace"):
            return
        time.sleep(0.05)
    assert False, "no warning in the log"


def test_slot_file_of_another_model(make, tmp_path):
    server = make()
    ask(server)
    assert action(server, "save").status_code == 200
    path = tmp_path / "chat.bin..id"
    text = path.read_text()
    size = json.loads(text)["model"]
    path.write_text(text.replace(size, size[:-1] + ("0" if size[-1] != "0" else "1")))
    res = action(server, "restore", 1)
    assert res.status_code == 400 and "another model" in res.body["error"]["message"]
    path.write_text(text)
    assert action(server, "restore", 1).status_code == 200


def test_identity_does_not_overwrite_another_slot_file(make, tmp_path):
    server = make()
    ask(server)
    # a chat of the user whose name is the one of another chat with an ending
    for file in ("chat.bin.id", "chat.bin.id.id"):
        assert action(server, "save", file=file).status_code == 200
    before = (tmp_path / "chat.bin.id").read_bytes()
    assert action(server, "save").status_code == 200
    assert (tmp_path / "chat.bin.id").read_bytes() == before
    for file in ("chat.bin", "chat.bin.id", "chat.bin.id.id"):
        assert action(server, "restore", 1, file).status_code == 200
        assert ask(server, slot=1)["timings"]["cache_n"] > 0
    assert "not checked that the slot file belongs" not in (tmp_path / "server.log").read_text(errors="replace")
    # the name of an identity file is no name for a slot file
    before = (tmp_path / "chat.bin..id").read_bytes()
    for name in ("save", "restore"):
        assert action(server, name, file="chat.bin..id").status_code == 400
    assert (tmp_path / "chat.bin..id").read_bytes() == before
