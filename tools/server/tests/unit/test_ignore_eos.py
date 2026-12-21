import os
import re
import pytest
from utils import *

server = ServerPreset.tinyllama2()


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()


def test_ignore_eos_populates_logit_bias():
    """ignore_eos=true must add EOG logit biases to generation_settings."""
    global server
    server.start()
    res = server.make_request("POST", "/completion", data={
        "n_predict": 8,
        "prompt": "Once upon a time",
        "ignore_eos": True,
        "temperature": 0.0,
    })
    assert res.status_code == 200
    # EOG token biases must be present with -inf bias
    logit_bias = res.body["generation_settings"]["logit_bias"]
    assert len(logit_bias) > 0
    for entry in logit_bias:
        assert entry["bias"] is None  # null in JSON represents -inf


def test_ignore_eos_false_no_logit_bias():
    """ignore_eos=false (default) must NOT add EOG logit biases."""
    global server
    server.start()
    res = server.make_request("POST", "/completion", data={
        "n_predict": 8,
        "prompt": "Once upon a time",
        "ignore_eos": False,
        "temperature": 0.0,
    })
    assert res.status_code == 200
    logit_bias = res.body["generation_settings"]["logit_bias"]
    assert len(logit_bias) == 0


# upstream rule, only with LLAMA_CHAT_UPSTREAM=1 in the server's environment (UPSYNC-P2f); by default the request runs
def _chat_upstream_on() -> bool:
    # same reading as the server (atoi != 0): leading digits, anything else is 0
    m = re.match(r"\s*[+-]?\d+", os.environ.get("LLAMA_CHAT_UPSTREAM", ""))
    return m is not None and int(m.group(0)) != 0


@pytest.mark.skipif(not _chat_upstream_on(), reason="needs LLAMA_CHAT_UPSTREAM=1")
@pytest.mark.parametrize("constraint", [
    {"grammar": 'root ::= "ok"'},
    {"json_schema": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}},
])
def test_ignore_eos_with_grammar_rejected(constraint):
    """ignore_eos is not supported together with a grammar"""
    global server
    server.start()
    res = server.make_request("POST", "/completion", data={
        "n_predict": 8,
        "prompt": "Once upon a time",
        "ignore_eos": True,
        "temperature": 0.0,
        **constraint,
    })
    assert res.status_code == 400, res.body
    assert res.body["error"]["type"] == "invalid_request_error"
