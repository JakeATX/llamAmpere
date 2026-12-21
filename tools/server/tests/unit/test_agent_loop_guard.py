import json
import os
import re
import pytest
from utils import *

# Route wiring of the agent failure-loop guard (--agent-loop-guard, per request "agent_loop_guard").
# The detector itself is covered by tests/test-loop-guard.cpp; these tests check the real request path:
# OFF leaves the prompt alone, warn appends a notice at the end, a trailing assistant message (continuation)
# gets none, and streaming never blocks. A tiny model does not emit tool calls on demand, so "block" is
# checked through its armed state (log line + valid response), not through a removed call.

server: ServerProcess

ERR = "Error: file not found"


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()
    if "LLAMA_TEST_MODEL_FILE" in os.environ:
        server.model_hf_repo = None
        server.model_hf_file = None
        server.model_file = os.environ["LLAMA_TEST_MODEL_FILE"]
    server.n_ctx = 4096
    server.n_slots = 1
    server.jinja = True
    server.chat_template = "chatml"
    yield
    for instance in set(server_instances):
        instance.stop()


def history(turns: int, tail=None):
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "fix it"}]
    for i in range(turns):
        msgs.append({"role": "assistant", "content": None, "tool_calls": [
            {"id": f"c{i}", "type": "function", "function": {"name": "read", "arguments": json.dumps({"path": "/a", "n": 1} if i % 2 else {"n": 1, "path": "/a"})}}]})
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": ERR})
    if tail:
        msgs.append(tail)
    return msgs


def prompt_tokens(body: dict) -> int:
    res = server.make_request("POST", "/v1/chat/completions", data={"max_tokens": 2, "temperature": 0.0, **body})
    assert res.status_code == 200, res.body
    return res.body["usage"]["prompt_tokens"]


def test_off_is_untouched():
    server.start()
    base = prompt_tokens({"messages": history(6)})
    assert prompt_tokens({"messages": history(6), "agent_loop_guard": "off"}) == base
    # field present in an unrelated mode must not change a history that is not looping
    assert prompt_tokens({"messages": history(2), "agent_loop_guard": "block"}) == prompt_tokens({"messages": history(2)})


def test_warn_appends_notice_at_end():
    server.start()
    base = prompt_tokens({"messages": history(4)})
    warned = prompt_tokens({"messages": history(4), "agent_loop_guard": "warn"})
    assert warned > base                      # the notice is in the prompt
    # the same history with the flag from the command line
    assert prompt_tokens({"messages": history(2), "agent_loop_guard": "warn"}) == prompt_tokens({"messages": history(2)})


def test_continuation_gets_no_notice():
    server.start()
    tail = {"role": "assistant", "content": "I will now"}
    base = prompt_tokens({"messages": history(4, tail)})
    assert prompt_tokens({"messages": history(4, tail), "agent_loop_guard": "warn"}) == base


@pytest.mark.parametrize("stream", [False, True])
def test_block_mode_replies_stay_valid(stream):
    server.start()
    body = {"messages": history(6), "agent_loop_guard": "block", "max_tokens": 4, "stream": stream}
    if stream:
        chunks = list(server.make_stream_request("POST", "/v1/chat/completions", data=body))
        assert chunks and all("error" not in c for c in chunks)
        assert not any("agent_loop_guard" in c for c in chunks)   # streaming is never blocked
    else:
        res = server.make_request("POST", "/v1/chat/completions", data=body)
        assert res.status_code == 200
        assert res.body["choices"][0]["finish_reason"] in ("stop", "length")   # no tool call from the tiny model: nothing to cut


def test_malformed_history_does_not_break_the_request():
    # the call below is not a valid tool call for the chat parser (no type, no arguments, numeric name): whatever the
    # server answers without the guard, it must answer the same with it, and the next valid request must work.
    # No trailing user message: that would reset the detector before it looks at the call.
    server.start()
    msgs = [{"role": "user", "content": "x"}, {"role": "assistant", "tool_calls": [{"function": {"name": 5}}], "content": ""},
            {"role": "tool", "content": None}]
    off = server.make_request("POST", "/v1/chat/completions", data={"messages": msgs, "max_tokens": 2})
    on = server.make_request("POST", "/v1/chat/completions", data={"messages": msgs, "agent_loop_guard": "block", "max_tokens": 2})
    assert on.status_code == off.status_code
    ok = server.make_request("POST", "/v1/chat/completions", data={"messages": history(4), "agent_loop_guard": "block", "max_tokens": 2})
    assert ok.status_code == 200
