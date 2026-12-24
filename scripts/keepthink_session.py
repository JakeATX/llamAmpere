#!/usr/bin/env python3
"""KEEPTHINK A/B driver: one multi-turn agent session against a running llama-server, per request timing + context.

The server arm decides keep-thinking (LLAMA_SERVER_KEEP_THINKING=0/1); the client arm decides what is sent back:
  keep    : reasoning_content of every earlier reply is sent back (reference: what keep-thinking should reproduce)
  dropall : no reasoning is ever sent back (most agent clients; keep-thinking re-inserts on every request)
  turn    : reasoning sent back inside the current tool loop, dropped before the last user message (Qwen-style)

Modes
  speed : deep session over workspace text (first user message padded to --start-tokens), --turns questions, the model
          calls read_file / grep / run_tests and gets synthetic results (slices of --src files). Times only.
  tasks : executable multi-turn coding project. Each turn adds a requirement to one Python module; the model works with
          write_file / read_file / run_tests (real tests, run in a temp dir with a timeout) until it answers without a
          tool call. After every turn the harness runs the tests of all steps so far: turn_pass = 1 if they all pass.
          The first message can be padded with workspace text (--start-tokens) to put the session at depth.

Output: one JSON line per request (turn, call, turn_start, prompt_tokens, cache_n, reread = prompt_n, prompt_ms,
ttft_s, predicted_n, wall_s), one per finished turn in tasks mode ({"turn_result": ...}), and a final {"summary": ...}
line (session wall, mean/sum follow-up TTFT, prompt tokens at each turn start, turn passes). stdlib only.
"""
import argparse, glob, json, os, random, shutil, subprocess, sys, tempfile, time, urllib.request

SPEED_TOOLS = [{'type': 'function', 'function': {'name': n, 'description': d, 'parameters': {
    'type': 'object', 'properties': {'path': {'type': 'string', 'description': 'workspace path'},
                                     'pattern': {'type': 'string', 'description': 'regex (grep only)'}},
    'required': ['path']}}} for n, d in [
        ('read_file', 'Read a file from the workspace.'),
        ('grep', 'Search a path for a regular expression.'),
        ('run_tests', 'Run the unit tests under a path and return the output.')]]

TASK_TOOLS = [
    {'type': 'function', 'function': {'name': 'write_file', 'description': 'Write (replace) a file in the project.',
     'parameters': {'type': 'object', 'properties': {'path': {'type': 'string'}, 'content': {'type': 'string'}},
                    'required': ['path', 'content']}}},
    {'type': 'function', 'function': {'name': 'read_file', 'description': 'Read a file of the project.',
     'parameters': {'type': 'object', 'properties': {'path': {'type': 'string'}}, 'required': ['path']}}},
    {'type': 'function', 'function': {'name': 'run_tests', 'description': 'Run the unit tests of all steps so far.',
     'parameters': {'type': 'object', 'properties': {}}}},
]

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

# ---- executable projects: 10 steps each, tests are cumulative (all steps so far must pass)
PROJECTS = {
 'inventory': {
  'module': 'inventory.py',
  'intro': 'We are building a small inventory module, inventory.py, step by step. Keep all earlier behaviour working.',
  'steps': [
   ('Create class Inventory with add(name, qty) and count(name); count of an unknown item is 0. qty must be a positive int, else raise ValueError.',
    'from inventory import Inventory\ni=Inventory(); i.add("a",3); i.add("a",2)\nassert i.count("a")==5 and i.count("x")==0\ntry:\n    i.add("b",0); assert False\nexcept ValueError: pass'),
   ('Add remove(name, qty). Removing more than is in stock raises ValueError and changes nothing; an item at 0 disappears from the inventory.',
    'from inventory import Inventory\ni=Inventory(); i.add("a",3); i.remove("a",1)\nassert i.count("a")==2\ntry:\n    i.remove("a",5); assert False\nexcept ValueError: pass\nassert i.count("a")==2\ni.remove("a",2); assert "a" not in i.names()'),
   ('Add names(): the sorted list of item names in stock, and total_items(): the sum of all quantities.',
    'from inventory import Inventory\ni=Inventory(); i.add("b",1); i.add("a",4)\nassert i.names()==["a","b"] and i.total_items()==5'),
   ('Add low_stock(threshold): sorted names whose count is strictly below threshold.',
    'from inventory import Inventory\ni=Inventory(); i.add("a",1); i.add("b",5); i.add("c",2)\nassert i.low_stock(3)==["a","c"] and i.low_stock(1)==[]'),
   ('Add set_price(name, price) and total_value(): sum of count*price over items; items without a price count as 0. Prices are floats >= 0, else ValueError.',
    'from inventory import Inventory\ni=Inventory(); i.add("a",2); i.add("b",3); i.set_price("a",1.5)\nassert abs(i.total_value()-3.0)<1e-9\ntry:\n    i.set_price("a",-1); assert False\nexcept ValueError: pass'),
   ('Add to_json() returning a JSON string and a classmethod from_json(s) that restores counts and prices exactly.',
    'from inventory import Inventory\ni=Inventory(); i.add("a",2); i.set_price("a",0.25)\nj=Inventory.from_json(i.to_json())\nassert j.count("a")==2 and abs(j.total_value()-0.5)<1e-9'),
   ('Keep a history: history() returns a list of tuples (op, name, qty) for every successful add/remove, in order. Failed operations are not recorded.',
    'from inventory import Inventory\ni=Inventory(); i.add("a",2); i.remove("a",1)\ntry:\n    i.remove("a",9)\nexcept ValueError: pass\nassert i.history()==[("add","a",2),("remove","a",1)]'),
   ('Add undo(): reverts the last successful add or remove (and drops it from history). undo() on an empty history raises IndexError.',
    'from inventory import Inventory\ni=Inventory(); i.add("a",2); i.add("a",3); i.undo()\nassert i.count("a")==2 and i.history()==[("add","a",2)]\ni.undo(); assert i.count("a")==0\ntry:\n    i.undo(); assert False\nexcept IndexError: pass'),
   ('Add search(prefix): sorted names starting with prefix, case-insensitive.',
    'from inventory import Inventory\ni=Inventory(); i.add("Apple",1); i.add("apricot",1); i.add("banana",1)\nassert i.search("ap")==["Apple","apricot"] and i.search("B")==["banana"]'),
   ('Add merge(other): adds every item count of another Inventory into this one (prices: keep ours, take theirs when we have none), recorded in history as adds.',
    'from inventory import Inventory\na=Inventory(); a.add("x",1); a.set_price("x",2.0)\nb=Inventory(); b.add("x",2); b.add("y",1); b.set_price("x",9.0); b.set_price("y",1.0)\na.merge(b)\nassert a.count("x")==3 and a.count("y")==1 and abs(a.total_value()-7.0)<1e-9\nassert ("add","y",1) in a.history()'),
  ]},
 'intervals': {
  'module': 'intervals.py',
  'intro': 'We are building intervals.py, a set of half-open integer intervals [a, b), step by step. Keep all earlier behaviour working.',
  'steps': [
   ('Create class IntervalSet with add(a, b) (ignore empty intervals a >= b) and intervals(): sorted list of (a, b) tuples with overlapping or touching intervals merged.',
    'from intervals import IntervalSet\ns=IntervalSet(); s.add(5,7); s.add(1,3); s.add(3,4); s.add(9,9)\nassert s.intervals()==[(1,4),(5,7)]'),
   ('Add contains(x): True if x lies in one of the intervals.',
    'from intervals import IntervalSet\ns=IntervalSet(); s.add(1,4)\nassert s.contains(1) and s.contains(3) and not s.contains(4) and not s.contains(0)'),
   ('Add length(): total number of integers covered.',
    'from intervals import IntervalSet\ns=IntervalSet(); s.add(1,4); s.add(2,6); s.add(10,12)\nassert s.length()==7'),
   ('Add remove(a, b): removes [a, b) from the set, splitting intervals as needed.',
    'from intervals import IntervalSet\ns=IntervalSet(); s.add(0,10); s.remove(3,5)\nassert s.intervals()==[(0,3),(5,10)]\ns.remove(-5,1); assert s.intervals()==[(1,3),(5,10)]'),
   ('Add union(other) and intersection(other), both returning a new IntervalSet and leaving the inputs unchanged.',
    'from intervals import IntervalSet\na=IntervalSet(); a.add(0,5); b=IntervalSet(); b.add(3,8)\nassert a.union(b).intervals()==[(0,8)] and a.intersection(b).intervals()==[(3,5)] and a.intervals()==[(0,5)]'),
   ('Make IntervalSet iterable: iterating yields every covered integer in increasing order. Also support len(s) == length().',
    'from intervals import IntervalSet\ns=IntervalSet(); s.add(1,3); s.add(5,6)\nassert list(s)==[1,2,5] and len(s)==3'),
   ('Add gaps(lo, hi): IntervalSet of the parts of [lo, hi) not covered.',
    'from intervals import IntervalSet\ns=IntervalSet(); s.add(2,4); s.add(6,7)\nassert s.gaps(0,10).intervals()==[(0,2),(4,6),(7,10)]'),
   ('Add __str__: intervals as "[a,b)" joined by " U ", or "{}" when empty; and classmethod parse(text) that reads that format back.',
    'from intervals import IntervalSet\ns=IntervalSet(); s.add(1,3); s.add(5,8)\nassert str(s)=="[1,3) U [5,8)" and str(IntervalSet())=="{}"\nassert IntervalSet.parse(str(s)).intervals()==s.intervals() and IntervalSet.parse("{}").intervals()==[]'),
   ('Add __eq__ (same covered integers) and copy().',
    'from intervals import IntervalSet\na=IntervalSet(); a.add(1,3); a.add(3,5); b=IntervalSet(); b.add(1,5)\nassert a==b\nc=a.copy(); c.add(7,8); assert a!=c and a==b'),
   ('Add nearest(x): the covered integer closest to x (the smaller one on a tie); ValueError on an empty set.',
    'from intervals import IntervalSet\ns=IntervalSet(); s.add(0,2); s.add(5,8)\nassert s.nearest(3)==1 and s.nearest(4)==5 and s.nearest(7)==7 and s.nearest(-3)==0\ntry:\n    IntervalSet().nearest(0); assert False\nexcept ValueError: pass'),
  ]},
 'textstats': {
  'module': 'textstats.py',
  'intro': 'We are building textstats.py, small text statistics functions, step by step. Words are maximal runs of letters, digits or apostrophes. Keep all earlier behaviour working.',
  'steps': [
   ('Add words(text): list of words, lower-cased.',
    'from textstats import words\nassert words("Hello, world! It\'s 2 AM.")==["hello","world","it\'s","2","am"]'),
   ('Add word_count(text) and unique_words(text) (sorted list).',
    'from textstats import word_count, unique_words\nassert word_count("a b a")==3 and unique_words("b a B")==["a","b"]'),
   ('Add top_words(text, n): the n most frequent words as (word, count), ties broken alphabetically.',
    'from textstats import top_words\nassert top_words("b a c b a d", 2)==[("a",2),("b",2)] and top_words("x", 3)==[("x",1)]'),
   ('Add sentences(text): split on ., ! or ? followed by whitespace or end; strip; drop empty ones.',
    'from textstats import sentences\nassert sentences("Hi there. How are you?  Fine!")==["Hi there.","How are you?","Fine!"] and sentences("  ")==[]'),
   ('Add avg_word_length(text) rounded to 2 decimals; 0.0 for no words.',
    'from textstats import avg_word_length\nassert avg_word_length("ab abcd")==3.0 and avg_word_length("")==0.0'),
   ('Add ngrams(text, n): list of n-word tuples in order; [] when fewer than n words.',
    'from textstats import ngrams\nassert ngrams("a b c", 2)==[("a","b"),("b","c")] and ngrams("a", 2)==[]'),
   ('Add an optional stopwords argument (a set) to top_words: those words are skipped.',
    'from textstats import top_words\nassert top_words("the cat the dog the cat", 1, stopwords={"the"})==[("cat",2)]'),
   ('Add report(text) returning a dict with keys words, unique, sentences, avg_word_length.',
    'from textstats import report\nr=report("A b. A c!")\nassert r=={"words":4,"unique":3,"sentences":2,"avg_word_length":1.0}'),
   ('Add similarity(a, b): Jaccard similarity of the word sets, rounded to 3 decimals; 1.0 when both are empty.',
    'from textstats import similarity\nassert similarity("a b c","b c d")==0.5 and similarity("","")==1.0'),
   ('Add diff_words(a, b): (only_in_a, only_in_b) as sorted lists of words.',
    'from textstats import diff_words\nassert diff_words("a b c","b c d")==(["a"],["d"])'),
  ]},
}

def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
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
    return msg, ttft, final, time.time() - t0

def run_tests(workdir, project, upto):
    """run the tests of steps 0..upto; returns (all_pass, text)"""
    p = PROJECTS[project]
    out, ok = [], True
    for k in range(upto + 1):
        code = p['steps'][k][1]
        try:
            r = subprocess.run([sys.executable, '-I', '-c', 'import sys; sys.path.insert(0, "."); exec(sys.stdin.read())'],
                               input=code, cwd=workdir, capture_output=True, text=True, timeout=10)
            good = r.returncode == 0
            err = (r.stderr or '').strip().splitlines()[-3:]
        except subprocess.TimeoutExpired:
            good, err = False, ['timeout after 10 s']
        ok = ok and good
        out.append('step %d: %s%s' % (k + 1, 'PASS' if good else 'FAIL', '' if good else '\n  ' + '\n  '.join(err)))
    return ok, '\n'.join(out)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--url', default='http://127.0.0.1:8080')
    ap.add_argument('--mode', choices=['speed', 'tasks'], default='speed')
    ap.add_argument('--scenario', choices=['keep', 'dropall', 'turn'], default='dropall')
    ap.add_argument('--project', choices=sorted(PROJECTS), default='inventory', help='tasks mode')
    ap.add_argument('--turns', type=int, default=10)
    ap.add_argument('--max-calls', type=int, default=6)
    ap.add_argument('--start-tokens', type=int, default=50000, help='approx. size of the first prompt (4 chars/token)')
    ap.add_argument('--result-chars', type=int, default=4800, help='speed mode tool result size')
    ap.add_argument('--max-tokens', type=int, default=4096)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--src', default='src/*.cpp', help='glob of text used for padding and tool results')
    a = ap.parse_args()

    rng = random.Random(a.seed)
    text = ''.join(open(f, errors='replace').read() for f in sorted(glob.glob(a.src)))
    if not text and (a.mode == 'speed' or a.start_tokens > 0):
        sys.exit('keepthink_session: --src %r matched no text: the session would run without padding or tool results' % a.src)
    def piece(n):
        if n <= 0 or not text:
            return ''
        i = rng.randrange(0, max(1, len(text) - n))
        return text[i:i + n]

    workdir = tempfile.mkdtemp(prefix='keepthink-') if a.mode == 'tasks' else None
    if a.mode == 'tasks':
        proj = PROJECTS[a.project]
        tools = TASK_TOOLS
        sysmsg = ('You are a careful coding agent. Work only through the tools: write the module with write_file, check it '
                  'with run_tests, and answer briefly when the tests of the current step pass.')
        turns = min(a.turns, len(proj['steps']))
    else:
        tools = SPEED_TOOLS
        sysmsg = 'You are a careful coding agent in a llama.cpp fork. Use the tools to look at the code before answering.'
        turns = a.turns

    t_session = time.time()
    msgs = [{'role': 'system', 'content': sysmsg}]
    history, rows, turn_results, ctx_at_turn = [], [], [], []
    for t in range(turns):
        if a.mode == 'tasks':
            q = 'Step %d: %s' % (t + 1, proj['steps'][t][0])
            if t == 0:
                pad = piece(a.start_tokens * 4)
                q = (('Workspace excerpt for context (not part of the task):\n\n' + pad + '\n\n') if pad else '') + \
                    proj['intro'] + '\n\n' + q
        else:
            q = QUESTIONS[t % len(QUESTIONS)]
            if t == 0:
                q = 'Workspace excerpt follows.\n\n' + piece(a.start_tokens * 4) + '\n\n' + q
        history.append({'role': 'user', 'content': q})
        for c in range(a.max_calls + 1):
            last_user = max(i for i, m in enumerate(history) if m['role'] == 'user')
            send = []
            for i, m in enumerate(history):
                if m['role'] == 'assistant' and (a.scenario == 'dropall' or (a.scenario == 'turn' and i < last_user)):
                    m = {k: v for k, v in m.items() if k != 'reasoning_content'}
                send.append(m)
            body = {'messages': [msgs[0]] + send, 'tools': tools, 'stream': True, 'max_tokens': a.max_tokens,
                    'temperature': 1.0, 'seed': a.seed * 1000 + t * 50 + c, 'cache_prompt': True,
                    'stream_options': {'include_usage': True}}
            if c == a.max_calls:
                body['tool_choice'] = 'none'
            reply, ttft, final, wall = post(a.url + '/v1/chat/completions', body)
            tm = (final or {}).get('timings', {})
            row = {'turn': t, 'call': c, 'turn_start': c == 0, 'mode': a.mode, 'scenario': a.scenario, 'seed': a.seed,
                   'project': a.project if a.mode == 'tasks' else None,
                   'prompt_tokens': tm.get('prompt_n', 0) + tm.get('cache_n', 0), 'cache_n': tm.get('cache_n'),
                   'reread': tm.get('prompt_n'), 'prompt_ms': tm.get('prompt_ms'), 'ttft_s': ttft,
                   'predicted_n': tm.get('predicted_n'), 'predicted_ms': tm.get('predicted_ms'), 'wall_s': wall,
                   'reasoning_chars': len(reply.get('reasoning_content', '')), 'tool_calls': len(reply.get('tool_calls', []))}
            print(json.dumps(row), flush=True)
            rows.append(row)
            if c == 0:
                ctx_at_turn.append(row['prompt_tokens'])
            history.append(reply)
            if not reply.get('tool_calls'):
                break
            for tc in reply['tool_calls']:
                name = tc['function']['name']
                if a.mode != 'tasks':
                    res = piece(a.result_chars)
                else:
                    try:
                        args = json.loads(tc['function']['arguments'] or '{}')
                    except Exception:
                        args = None
                    if not isinstance(args, dict):
                        res = 'error: arguments are not a JSON object'
                    elif name == 'write_file':
                        path = os.path.basename(str(args.get('path', proj['module'])))
                        with open(os.path.join(workdir, path), 'w') as f:
                            f.write(str(args.get('content', '')))
                        res = 'wrote %s (%d chars)' % (path, len(str(args.get('content', ''))))
                    elif name == 'read_file':
                        path = os.path.join(workdir, os.path.basename(str(args.get('path', ''))))
                        res = open(path).read() if os.path.isfile(path) else 'error: no such file'
                    elif name == 'run_tests':
                        res = run_tests(workdir, a.project, t)[1]
                    else:
                        res = 'error: unknown tool ' + name
                history.append({'role': 'tool', 'tool_call_id': tc['id'], 'content': res})
        if a.mode == 'tasks':
            ok, out = run_tests(workdir, a.project, t)
            tr = {'turn_result': {'project': a.project, 'seed': a.seed, 'scenario': a.scenario, 'turn': t, 'pass': int(ok),
                                  'tests': out.replace('\n', ' | ')[:400]}}
            print(json.dumps(tr), flush=True)
            turn_results.append(int(ok))

    fu = [r for r in rows if not (r['turn'] == 0 and r['call'] == 0)]
    ts = [r for r in rows if r['turn_start'] and r['turn'] > 0]
    def mean(v):
        v = [x for x in v if x is not None]
        return sum(v) / len(v) if v else None
    summary = {'mode': a.mode, 'scenario': a.scenario, 'seed': a.seed, 'project': a.project if a.mode == 'tasks' else None,
               'n_requests': len(rows), 'session_wall_s': time.time() - t_session,
               'followup_ttft_mean_s': mean([r['ttft_s'] for r in fu]), 'followup_ttft_sum_s': sum(r['ttft_s'] or 0 for r in fu),
               'turnstart_ttft_mean_s': mean([r['ttft_s'] for r in ts]),
               'followup_reread_sum': sum(r['reread'] or 0 for r in fu), 'turnstart_reread_sum': sum(r['reread'] or 0 for r in ts),
               'ctx_at_turn_start': ctx_at_turn, 'final_prompt_tokens': rows[-1]['prompt_tokens'] if rows else 0,
               'turn_pass': turn_results, 'n_turn_pass': sum(turn_results)}
    print(json.dumps({'summary': summary}), flush=True)
    if workdir:
        shutil.rmtree(workdir, ignore_errors=True)

if __name__ == '__main__':
    main()
