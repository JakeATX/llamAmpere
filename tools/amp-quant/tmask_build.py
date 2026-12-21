#!/usr/bin/env python3
"""Build a masked calibration corpus from chat-formatted agent sessions (EXTREV-MTOKLOSS).

Output format (read by llama-amp-cal / llama-amp-quantize --tmask, and by llama-amp-tmask):
    <|amp_doc|>   one per session
    <|amp_tgt|> ... <|/amp_tgt|>   text the MODEL wrote (assistant content, tool calls, end-of-turn marker)
Everything else (system prompt, user turns, tool output, file text, role headers) is context: the model reads
it, but it is never a loss target.

Sessions are JSONL, one per line: {"messages": [{"role": "system"|"user"|"assistant"|"tool", "content": ...,
"tool_calls": [...]?}, ...], "tools": [...]?}. They are rendered with the model's own chat template (read from the
GGUF, or --template-file, or --chatml). Assistant spans come from prefix differences:
    span(i) = render(m[:i+1]) minus render(m[:i], add_generation_prompt=True)
and every rendered prefix must be a prefix of the full render, so the masked text with markers removed is exactly
the template output. Sessions that break this (templates that rewrite earlier turns) are skipped and counted.

Subcommands:
    build     sessions JSONL ({"messages"} or ShareGPT {"conversations"}) -> masked text + stats JSON (CPU)
    markup    text already rendered with role markers -> masked text (regex presets chatml / mistral) (CPU)
    regen     replace assistant turns with this model's own samples via a running llama-server (GPU, optional)
    selftest  synthetic checks, no model, no network

Stdlib + jinja2 only (no numpy).
"""

from __future__ import annotations

import argparse
import json
import random
import struct
import sys
import urllib.request
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

DOC, ON, OFF = "<|amp_doc|>", "<|amp_tgt|>", "<|/amp_tgt|>"
MARKERS = (DOC, ON, OFF)

CHATML = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\n' }}"
    "{% if message['content'] %}{{ message['content'] }}{% endif %}"
    "{% if message.get('tool_calls') %}{% for tc in message['tool_calls'] %}"
    "{{ '<tool_call>' + (tc['function'] | tojson) + '</tool_call>' }}{% endfor %}{% endif %}"
    "{{ '<|im_end|>\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)

# ---------------------------------------------------------------- GGUF metadata (header only, no tensors)

_GGUF_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def _rd(f, fmt: str):
    n = struct.calcsize(fmt)
    b = f.read(n)
    if len(b) != n:
        raise ValueError("truncated GGUF header")
    return struct.unpack(fmt, b)[0]


def _rd_str(f) -> str:
    n = _rd(f, "<Q")
    return f.read(n).decode("utf-8", errors="replace")


def _rd_val(f, t: int, keep: bool):
    if t in _GGUF_SCALAR:
        return _rd(f, _GGUF_SCALAR[t])
    if t == 8:
        return _rd_str(f)
    if t == 9:
        at = _rd(f, "<I")
        n = _rd(f, "<Q")
        if at in _GGUF_SCALAR and not keep:
            f.seek(n * struct.calcsize(_GGUF_SCALAR[at]), 1)
            return None
        out = [] if keep else None
        for _ in range(n):
            v = _rd_val(f, at, keep)
            if keep:
                out.append(v)
        return out
    raise ValueError(f"unknown GGUF value type {t}")


def gguf_chat_meta(path: str) -> Dict[str, Any]:
    """Return chat_template, bos_token, eos_token strings from a GGUF header (reads metadata only)."""
    want = {"tokenizer.chat_template", "tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id", "tokenizer.ggml.tokens"}
    kv: Dict[str, Any] = {}
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file")
        ver = _rd(f, "<I")
        if ver < 2:
            raise ValueError("GGUF v1 not supported")
        _rd(f, "<Q")  # n_tensors
        n_kv = _rd(f, "<Q")
        for _ in range(n_kv):
            k = _rd_str(f)
            t = _rd(f, "<I")
            v = _rd_val(f, t, keep=(k in want))
            if k in want:
                kv[k] = v
    toks = kv.get("tokenizer.ggml.tokens") or []

    def tok(idx):
        return toks[idx] if isinstance(idx, int) and 0 <= idx < len(toks) else ""

    return {
        "chat_template": kv.get("tokenizer.chat_template"),
        "bos_token": tok(kv.get("tokenizer.ggml.bos_token_id")),
        "eos_token": tok(kv.get("tokenizer.ggml.eos_token_id")),
    }

# ---------------------------------------------------------------- rendering


class Renderer:
    def __init__(self, template: str, bos: str = "", eos: str = ""):
        try:
            import jinja2
            from jinja2.sandbox import ImmutableSandboxedEnvironment
        except ImportError:  # pragma: no cover
            sys.exit("tmask_build.py needs jinja2 (pip install jinja2)")

        def raise_exception(msg):
            raise jinja2.exceptions.TemplateError(msg)

        def tojson(x, indent=None, ensure_ascii=False, separators=None, sort_keys=False):
            return json.dumps(x, indent=indent, ensure_ascii=ensure_ascii, separators=separators, sort_keys=sort_keys)

        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
        env.filters["tojson"] = tojson
        env.globals["raise_exception"] = raise_exception
        env.globals["strftime_now"] = lambda fmt: datetime.now().strftime(fmt)
        self.tmpl = env.from_string(template)
        self.bos, self.eos = bos, eos

    def render(self, messages: List[dict], tools: Optional[list], gen: bool) -> str:
        kw = dict(messages=messages, add_generation_prompt=gen, bos_token=self.bos, eos_token=self.eos)
        if tools:
            kw["tools"] = tools
        return self.tmpl.render(**kw)


def make_renderer(a) -> Renderer:
    bos = eos = ""
    tmpl = None
    if getattr(a, "gguf", None):
        meta = gguf_chat_meta(a.gguf)
        tmpl, bos, eos = meta["chat_template"], meta["bos_token"], meta["eos_token"]
    if getattr(a, "template_file", None):
        with open(a.template_file, encoding="utf-8") as f:
            tmpl = f.read()
    if getattr(a, "chatml", False):
        tmpl = CHATML
    if not tmpl:
        sys.exit("no chat template: pass --gguf (with tokenizer.chat_template), --template-file or --chatml")
    if getattr(a, "bos", None) is not None:
        bos = a.bos
    if getattr(a, "eos", None) is not None:
        eos = a.eos
    return Renderer(tmpl, bos, eos)

# ---------------------------------------------------------------- masking


def mask_session(r: Renderer, sess: dict, trailing_ws_to_context: bool = True) -> Tuple[Optional[str], Dict[str, int], str]:
    """Return (masked_doc_text or None, counts, reason). Text with markers stripped == r.render(messages)."""
    msgs = sess.get("messages") or []
    tools = sess.get("tools")
    cnt = {"chars": 0, "target_chars": 0, "spans": 0}
    if not any(m.get("role") == "assistant" for m in msgs):
        return None, cnt, "no assistant turn"
    full = r.render(msgs, tools, gen=False)
    if any(mk in full for mk in MARKERS):
        return None, cnt, "session text contains a tmask marker string"
    parts: List[str] = []
    cur = 0
    for i, m in enumerate(msgs):
        if m.get("role") != "assistant":
            continue
        pre = r.render(msgs[:i], tools, gen=True)
        upto = r.render(msgs[: i + 1], tools, gen=False)
        if not upto.startswith(pre) or not full.startswith(upto) or len(pre) < cur:
            return None, cnt, f"template is not prefix-stable at message {i}"
        a, b = len(pre), len(upto)
        if trailing_ws_to_context:
            while b > a and upto[b - 1] in " \t\r\n":
                b -= 1
        if b <= a:
            continue
        parts.append(full[cur:a])
        parts.append(ON + full[a:b] + OFF)
        cnt["target_chars"] += b - a
        cnt["spans"] += 1
        cur = b
    parts.append(full[cur:])
    if cnt["spans"] == 0:
        return None, cnt, "assistant turns rendered empty"
    doc = "".join(parts)
    cnt["chars"] = len(full)
    return doc, cnt, ""


def strip_markers(s: str) -> str:
    for mk in MARKERS:
        s = s.replace(mk, "")
    return s


_SHAREGPT_ROLES = {"system": "system", "human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant",
                   "tool": "tool", "function_response": "tool", "observation": "tool"}


def normalize_session(s: dict) -> dict:
    """Accept {"messages": [...]} or ShareGPT {"conversations": [{"from", "value"}]} (e.g. hermes-function-calling)."""
    if "messages" in s:
        return s
    conv = s.get("conversations")
    if isinstance(conv, list):
        msgs = []
        for t in conv:
            role = _SHAREGPT_ROLES.get(str(t.get("from", "")).lower())
            if role is None:
                return {"messages": [], "_bad_role": str(t.get("from"))}
            msgs.append({"role": role, "content": t.get("value", "")})
        out = {k: v for k, v in s.items() if k != "conversations"}
        out["messages"] = msgs
        return out
    return {"messages": []}


def read_jsonl(path: str) -> List[dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                out.append(normalize_session(json.loads(ln)))
    return out


def cmd_build(a) -> int:
    r = make_renderer(a)
    sessions = read_jsonl(a.sessions)
    if a.shuffle_seed is not None:
        random.Random(a.shuffle_seed).shuffle(sessions)
    if a.max_sessions:
        sessions = sessions[: a.max_sessions]
    docs: List[str] = []
    skipped: Dict[str, int] = {}
    tot = {"chars": 0, "target_chars": 0, "spans": 0}
    for s in sessions:
        try:
            doc, c, why = mask_session(r, s)
        except Exception as e:  # template errors on odd sessions are reported, not fatal
            doc, c, why = None, {}, f"render error: {type(e).__name__}"
        if doc is None:
            skipped[why] = skipped.get(why, 0) + 1
            continue
        docs.append(doc)
        for k in tot:
            tot[k] += c[k]
    if not docs:
        print(f"ERROR: no usable sessions (skipped: {skipped})", file=sys.stderr)
        return 1
    with open(a.out, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(DOC)
            f.write(d)
    stats = {
        "format": "amp-tmask-v1", "sessions_in": len(sessions), "sessions_out": len(docs), "skipped": skipped,
        "chars": tot["chars"], "target_chars": tot["target_chars"], "spans": tot["spans"],
        "target_char_frac": round(tot["target_chars"] / max(1, tot["chars"]), 6),
    }
    if a.stats:
        with open(a.stats, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2)
    print(json.dumps(stats))
    if stats["target_char_frac"] < 0.01:
        print("WARNING: under 1% of the text is model-written; the masked objective will see very few targets", file=sys.stderr)
    return 0

# ---------------------------------------------------------------- markup: text already rendered with role markers

MARKUP_PRESETS = {
    # target = text after START up to and including END
    "chatml":  (r"<\|im_start\|>assistant\n", r"<\|im_end\|>"),
    "mistral": (r"\[/INST\]|\[/TOOL_RESULTS\]", r"</s>"),
}


def markup_doc(doc: str, start_re, end_re) -> Tuple[str, int, int]:
    """Wrap every START..END(inclusive) region in target markers. Returns (text, spans, target_chars)."""
    out: List[str] = []
    cur = 0
    spans = tchars = 0
    while True:
        m = start_re.search(doc, cur)
        if not m:
            break
        e = end_re.search(doc, m.end())
        if not e:
            break  # unterminated final turn stays context (no end-of-turn was written)
        out.append(doc[cur:m.end()])
        out.append(ON + doc[m.end():e.end()] + OFF)
        spans += 1
        tchars += e.end() - m.end()
        cur = e.end()
    out.append(doc[cur:])
    return "".join(out), spans, tchars


def cmd_markup(a) -> int:
    import re
    if a.preset:
        sr, er = MARKUP_PRESETS[a.preset]
    else:
        if not (a.start_re and a.end_re):
            sys.exit("markup needs --preset or both --start-re and --end-re")
        sr, er = a.start_re, a.end_re
    start_re, end_re = re.compile(sr), re.compile(er)
    with open(a.text, encoding="utf-8") as f:
        text = f.read()
    if any(mk in text for mk in MARKERS):
        sys.exit("input already contains tmask markers")
    docs = [d for d in re.split(a.doc_sep, text) if d.strip()] if a.doc_sep else [text]
    n_sp = n_t = n_c = n_docs = 0
    with open(a.out, "w", encoding="utf-8") as fo:
        for d in docs:
            md, sp, tc = markup_doc(d, start_re, end_re)
            if sp == 0 and not a.keep_unmarked:
                continue
            fo.write(DOC + md)
            n_docs += 1
            n_sp += sp
            n_t += tc
            n_c += len(d)
    stats = {"format": "amp-tmask-v1", "docs_in": len(docs), "docs_out": n_docs, "spans": n_sp, "chars": n_c,
             "target_chars": n_t, "target_char_frac": round(n_t / max(1, n_c), 6)}
    if a.stats:
        with open(a.stats, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2)
    print(json.dumps(stats))
    return 0 if n_sp > 0 else 1

# ---------------------------------------------------------------- regen (optional, GPU via llama-server)


def _post(url: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def cmd_regen(a) -> int:
    """Replace assistant text turns (no tool_calls) with samples from the target model, so targets are on-policy.
    --turns last: only the final assistant turn (later context stays consistent). --turns text: every text-only
    assistant turn (later turns then answer a reply the model did not write; approximate)."""
    r = make_renderer(a)
    sessions = read_jsonl(a.sessions)
    if a.max_sessions:
        sessions = sessions[: a.max_sessions]
    url = a.server.rstrip("/") + "/completion"
    n_done = n_fail = 0
    with open(a.out, "w", encoding="utf-8") as fo:
        for si, s in enumerate(sessions):
            msgs = [dict(m) for m in s.get("messages") or []]
            idx = [i for i, m in enumerate(msgs) if m.get("role") == "assistant" and not m.get("tool_calls")]
            if a.turns == "last":
                idx = idx[-1:] if idx and idx[-1] == len(msgs) - 1 else []
            for i in idx:
                prompt = r.render(msgs[:i], s.get("tools"), gen=True)
                body = {"prompt": prompt, "n_predict": a.n_predict, "temperature": a.temp, "top_k": 0, "top_p": 1.0,
                        "min_p": 0.0, "seed": a.seed + si * 1000 + i, "cache_prompt": True}
                try:
                    out = _post(url, body, a.timeout)
                    msgs[i]["content"] = out.get("content", "")
                    n_done += 1
                except Exception as e:
                    n_fail += 1
                    print(f"regen: session {si} turn {i} failed: {type(e).__name__}", file=sys.stderr)
            fo.write(json.dumps({**s, "messages": msgs}, ensure_ascii=False) + "\n")
    print(json.dumps({"sessions": len(sessions), "turns_regenerated": n_done, "turns_failed": n_fail}))
    return 0 if n_fail == 0 else 2

# ---------------------------------------------------------------- selftest


def cmd_selftest(_a) -> int:
    r = Renderer(CHATML)
    sess = {"messages": [
        {"role": "system", "content": "You are a coding agent."},
        {"role": "user", "content": "Fix the failing test."},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "read_file", "arguments": {"path": "t.py"}}}]},
        {"role": "tool", "content": "def test(): assert add(1, 2) == 4"},
        {"role": "assistant", "content": "The expected value is wrong; it should be 3."},
    ]}
    doc, c, why = mask_session(r, sess)
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("ok   " if cond else "FAIL ") + msg)
        ok = ok and cond

    check(doc is not None, "chatml session masks")
    full = r.render(sess["messages"], None, gen=False)
    check(strip_markers(doc) == full, "markers stripped == template output (byte exact)")
    spans = [p.split(OFF)[0] for p in doc.split(ON)[1:]]
    check(len(spans) == 2 and c["spans"] == 2, "two assistant spans")
    check(spans[0].startswith("<tool_call>") and spans[0].endswith("<|im_end|>"), "tool call + end-of-turn are targets")
    check(spans[1] == "The expected value is wrong; it should be 3.<|im_end|>", "final reply + end-of-turn is the target")
    check("Fix the failing test." not in "".join(spans) and "assert add" not in "".join(spans), "user and tool text are context")
    check(doc.split(ON)[0].endswith("<|im_start|>assistant\n"), "assistant role header is context")
    check(doc.split(ON)[1].split(OFF)[1].startswith("\n<|im_start|>tool"), "trailing newline after end-of-turn is context")
    # non-prefix-stable template (rewrites earlier assistant turns when a later one exists) must be skipped
    bad = Renderer("{% for m in messages %}{% if m['role']=='assistant' and not loop.last %}[old]{% else %}"
                   "{{ m['role'] }}:{{ m['content'] }}\n{% endif %}{% endfor %}{% if add_generation_prompt %}assistant:{% endif %}")
    d2, _, why2 = mask_session(bad, sess)
    check(d2 is None and "prefix-stable" in why2, "non-prefix-stable template is skipped with a reason")
    d3, _, why3 = mask_session(r, {"messages": [{"role": "user", "content": "x <|amp_tgt|> y"}, {"role": "assistant", "content": "z"}]})
    check(d3 is None and "marker" in why3, "session containing a marker string is skipped")
    # markup of pre-rendered text (mistral preset)
    import re
    md, sp, _ = markup_doc("<s>[INST]hi[/INST]yo</s>[TOOL_RESULTS]out[/TOOL_RESULTS]ok</s>[INST]bye[/INST]unfinished",
                           re.compile(MARKUP_PRESETS["mistral"][0]), re.compile(MARKUP_PRESETS["mistral"][1]))
    check(sp == 2 and md == "<s>[INST]hi[/INST]" + ON + "yo</s>" + OFF + "[TOOL_RESULTS]out[/TOOL_RESULTS]" + ON + "ok</s>" + OFF +
          "[INST]bye[/INST]unfinished", "markup: mistral preset marks replies incl. </s>, unterminated turn stays context")
    sg = normalize_session({"conversations": [{"from": "human", "value": "q"}, {"from": "gpt", "value": "a"}]})
    check([m["role"] for m in sg["messages"]] == ["user", "assistant"], "ShareGPT conversations normalized")
    # GGUF reader round trip on a tiny synthetic header
    import os
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "t.gguf")

        def s_(x):
            b = x.encode()
            return struct.pack("<Q", len(b)) + b
        kvs = [
            s_("general.architecture") + struct.pack("<I", 8) + s_("llama"),
            s_("tokenizer.ggml.tokens") + struct.pack("<I", 9) + struct.pack("<I", 8) + struct.pack("<Q", 3) + s_("<unk>") + s_("<s>") + s_("</s>"),
            s_("tokenizer.ggml.scores") + struct.pack("<I", 9) + struct.pack("<I", 6) + struct.pack("<Q", 3) + struct.pack("<3f", 0, 0, 0),
            s_("tokenizer.ggml.bos_token_id") + struct.pack("<I", 4) + struct.pack("<I", 1),
            s_("tokenizer.ggml.eos_token_id") + struct.pack("<I", 4) + struct.pack("<I", 2),
            s_("tokenizer.chat_template") + struct.pack("<I", 8) + s_("{{ bos_token }}hi"),
        ]
        with open(p, "wb") as f:
            f.write(b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0) + struct.pack("<Q", len(kvs)) + b"".join(kvs))
        meta = gguf_chat_meta(p)
        check(meta == {"chat_template": "{{ bos_token }}hi", "bos_token": "<s>", "eos_token": "</s>"}, "GGUF header reader")
    print("SELFTEST " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def tmpl_args(p):
        p.add_argument("--gguf", help="read tokenizer.chat_template / bos / eos from this GGUF header")
        p.add_argument("--template-file", help="jinja chat template file (overrides the GGUF one)")
        p.add_argument("--chatml", action="store_true", help="use a plain ChatML template")
        p.add_argument("--bos", help="override bos_token text")
        p.add_argument("--eos", help="override eos_token text")

    b = sub.add_parser("build", help="sessions JSONL -> masked calibration text")
    b.add_argument("--sessions", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--stats")
    b.add_argument("--max-sessions", type=int, default=0)
    b.add_argument("--shuffle-seed", type=int)
    tmpl_args(b)

    mk = sub.add_parser("markup", help="text already rendered with role markers -> masked text (regex presets)")
    mk.add_argument("--text", required=True)
    mk.add_argument("--out", required=True)
    mk.add_argument("--stats")
    mk.add_argument("--preset", choices=sorted(MARKUP_PRESETS))
    mk.add_argument("--start-re", help="regex; target text starts right after it")
    mk.add_argument("--end-re", help="regex; target text ends with (and includes) it")
    mk.add_argument("--doc-sep", default=r"\n\n\n", help="regex splitting sessions (default: three newlines; '' = one doc)")
    mk.add_argument("--keep-unmarked", action="store_true", help="keep documents with no assistant span as pure context")

    g = sub.add_parser("regen", help="on-policy assistant turns from a running llama-server (GPU)")
    g.add_argument("--sessions", required=True)
    g.add_argument("--out", required=True, help="output sessions JSONL (then run build on it)")
    g.add_argument("--server", default="http://127.0.0.1:8080")
    g.add_argument("--turns", choices=("last", "text"), default="last")
    g.add_argument("--n-predict", type=int, default=2048)
    g.add_argument("--temp", type=float, default=1.0)
    g.add_argument("--seed", type=int, default=20261221)
    g.add_argument("--timeout", type=float, default=600.0)
    g.add_argument("--max-sessions", type=int, default=0)
    tmpl_args(g)

    sub.add_parser("selftest", help="synthetic checks (no model, no network)")
    a = ap.parse_args()
    return {"build": cmd_build, "markup": cmd_markup, "regen": cmd_regen, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
