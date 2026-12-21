#!/usr/bin/env python3
"""MEGAK3-FUREUSE GPU row driver: one deep agent session against a running llama-server, follow-up prompt cost per request.

The session: a system prompt, a first user message padded with workspace text to --start-tokens (approx.), then
--turns user turns. In each turn the model may call tools (read_file / grep / run_tests); every call gets a synthetic
result (a slice of a source file, --result-chars characters) and the loop goes on until the model answers without a
tool call or --max-calls is reached. The model's own replies are sent back, with the reasoning handled per --scenario:
  keep    : reasoning_content of every earlier reply is sent back
  dropall : no reasoning is ever sent back
  turn    : reasoning is sent back inside the current tool loop, dropped for replies before the last user message
Per request it prints one JSON line: turn, call, turn_start, prompt tokens, cached (cache_n), re-read (prompt_n),
prompt_ms, time to first token (stream), predicted tokens. Run it once per arm (server started with and without
LLAMA_CKPT_FUREUSE=1) with the same --seed; compare the turn_start rows. No third-party packages.
"""
import argparse, glob, json, random, sys, time, urllib.request

TOOLS = [{'type': 'function', 'function': {'name': n, 'description': d, 'parameters': {
    'type': 'object', 'properties': {'path': {'type': 'string', 'description': 'workspace path'},
                                     'pattern': {'type': 'string', 'description': 'regex (grep only)'}},
    'required': ['path']}}} for n, d in [
        ('read_file', 'Read a file from the workspace.'),
        ('grep', 'Search a path for a regular expression.'),
        ('run_tests', 'Run the unit tests under a path and return the output.')]]

QUESTIONS = [
    'Find where the prompt checkpoints are created and explain when one is skipped.',
    'Which function decides the ubatch size for a long prompt? Check the callers too.',
    'Is there a test for the chat template message spans? If not, say what one should check.',
    'Look at the eviction of context checkpoints and tell me if the newest one can be dropped.',
    'Where does the server parse reasoning_content from the client? Quote the lines.',
    'Summarize how the prompt cache saves a slot, in five bullet points.',
    'Find a place where an env var is read on every call instead of once, and suggest a fix.',
    'What happens to the draft model state when a checkpoint is restored?',
    'Check whether tool call arguments are passed to the template as objects or strings.',
    'Wrap up: list the three riskiest spots you saw in this session and why.',
]

def post(url, body, stream):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
        if not stream:
            return json.loads(r.read()), None
        ttft, content, reasoning, calls, final = None, '', '', {}, None
        for raw in r:
            line = raw.decode('utf-8', 'replace').strip()
            if not line.startswith('data: '):
                continue
            data = line[6:]
            if data == '[DONE]':
                break
            ev = json.loads(data)
            if 'timings' in ev:
                final = ev
            for ch in ev.get('choices', []):
                d = ch.get('delta', {})
                if ttft is None and (d.get('content') or d.get('reasoning_content') or d.get('tool_calls')):
                    ttft = time.time() - t0
                content += d.get('content') or ''
                reasoning += d.get('reasoning_content') or ''
                for tc in d.get('tool_calls') or []:
                    c = calls.setdefault(tc.get('index', 0), {'id': '', 'type': 'function', 'function': {'name': '', 'arguments': ''}})
                    c['id'] = tc.get('id') or c['id']
                    f = tc.get('function') or {}
                    c['function']['name'] += f.get('name') or ''
                    c['function']['arguments'] += f.get('arguments') or ''
        msg = {'role': 'assistant', 'content': content}
        if reasoning:
            msg['reasoning_content'] = reasoning
        if calls:
            msg['tool_calls'] = [calls[k] for k in sorted(calls)]
        return msg, (ttft, final)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--url', default='http://127.0.0.1:8080')
    ap.add_argument('--scenario', choices=['keep', 'dropall', 'turn'], default='turn')
    ap.add_argument('--turns', type=int, default=10)
    ap.add_argument('--max-calls', type=int, default=6)
    ap.add_argument('--start-tokens', type=int, default=50000, help='approx. size of the first prompt (4 chars/token)')
    ap.add_argument('--result-chars', type=int, default=4800)
    ap.add_argument('--max-tokens', type=int, default=1024)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--src', default='src/*.cpp', help='glob of text used for padding and tool results')
    a = ap.parse_args()

    rng = random.Random(a.seed)
    text = ''.join(open(f, errors='replace').read() for f in sorted(glob.glob(a.src)))
    def piece(n):
        i = rng.randrange(0, max(1, len(text) - n))
        return text[i:i + n]

    msgs = [{'role': 'system', 'content': 'You are a careful coding agent in a llama.cpp fork. Use the tools to look at the code before answering.'}]
    history = []  # full replies, reasoning included
    for t in range(a.turns):
        q = QUESTIONS[t % len(QUESTIONS)]
        if t == 0:
            q = 'Workspace excerpt follows.\n\n' + piece(a.start_tokens * 4) + '\n\n' + q
        msgs.append({'role': 'user', 'content': q})
        history.append(msgs[-1])
        for c in range(a.max_calls + 1):
            last_user = max(i for i, m in enumerate(history) if m['role'] == 'user')
            send = []
            for i, m in enumerate(history):
                if m['role'] == 'assistant' and (a.scenario == 'dropall' or (a.scenario == 'turn' and i < last_user)):
                    m = {k: v for k, v in m.items() if k != 'reasoning_content'}
                send.append(m)
            body = {'messages': [msgs[0]] + send, 'tools': TOOLS, 'stream': True, 'max_tokens': a.max_tokens,
                    'temperature': 1.0, 'seed': a.seed * 1000 + t * 50 + c, 'cache_prompt': True,
                    'stream_options': {'include_usage': True}}
            if c == a.max_calls:
                body['tool_choice'] = 'none'
            reply, (ttft, final) = post(a.url + '/v1/chat/completions', body, True)
            tm = (final or {}).get('timings', {})
            print(json.dumps({'turn': t, 'call': c, 'turn_start': c == 0, 'scenario': a.scenario, 'seed': a.seed,
                              'prompt_tokens': tm.get('prompt_n', 0) + tm.get('cache_n', 0), 'cache_n': tm.get('cache_n'),
                              'reread': tm.get('prompt_n'), 'prompt_ms': tm.get('prompt_ms'), 'ttft_s': ttft,
                              'predicted_n': tm.get('predicted_n'), 'tool_calls': len(reply.get('tool_calls', []))}), flush=True)
            history.append(reply)
            if not reply.get('tool_calls'):
                break
            for tc in reply['tool_calls']:
                history.append({'role': 'tool', 'tool_call_id': tc['id'], 'content': piece(a.result_chars)})

if __name__ == '__main__':
    main()
