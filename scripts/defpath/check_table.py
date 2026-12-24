#!/usr/bin/env python3
"""DEFSYNC table check (CPU only, no model): every env entry of the arch-defaults table must agree with the code.

The table (common/arch-defaults.cpp, between the ARCHJSON markers) is the one source of default settings. Per row entry:
  env_on    the code default must be ON (unset = on, the "off" value turns it off)
  apply_env the code default must be OFF / a different value (the table sets it), so the table is what turns it on
  watch     the code default must be OFF (gated)
and no code other than the table may set a table name with setenv / _putenv_s / common_set_env or a {"NAME", "v"} pair
(the 11-19 trap and the 0.7.5 llama_model_load stopgap), except a named, logged exception: a row's env_exceptions entry
{env, value, setter (file name), by} excuses exactly the setters in that file that set that value AND have a non-comment
LOG_* line within 12 lines saying "<by> sets <env>=<value>". Unmatched setters FAIL; an entry with no matching setter FAILs.
--selftest runs the negative cases (an undeclared setter in a declared file, a setter whose log line was removed). Card presets (common/preset.cpp) are a visible second layer
and are listed as INFO, not failures.

The reader's default comes from its getenv() call and the two lines after it (or the helper it calls). Patterns that
the classifier does not know print as UNKNOWN (INFO) so they can be added; they never pass as agreement silently.

usage: check_table.py [--root SRC_TREE]      exit 0 = PASS, 1 = FAIL
"""
import argparse, json, re, sys
from pathlib import Path

# (pattern, default when unset), most specific first; X = the getenv value. First match wins.
PATTERNS = [
    (r'if\s*\(\s*(!\s*X|X\s*==\s*nullptr)\s*\|\|[^)]*\)\s*\{?\s*return\s+(0|false)\s*;', 'OFF'),               # if (e == nullptr || e[0] == '\\0') { return 0; } (q4p-mu-lid.cu)
    (r'if\s*\(\s*!X\s*\|\|\s*!\*X\s*\)\s*\{?\s*return\s+4096u\s*;', 'OFF'),                       # if (!e || !*e) { return 4096u; } (LLAMA_NK_KV_PAD_MIN: unset keeps the old 4096-cell floor = feature off)
    (r'if\s*\(\s*!X\s*\|\|\s*!\*X\s*\)\s*\{?\s*return\s+0', 'OFF'),                                    # if (!e || !*e) return 0
    (r'if\s*\(\s*!X\s*\|\|\s*!\*X\s*\)\s*\{?\s*return\s+(false|nullptr|\{\}|r)\s*;', 'OFF'),               # if (!e || !*e) return r; (empty selection list, e.g. q8tc.cu Q8TC_M1)
    (r'!\(\s*X\s*(!=\s*nullptr\s*)?&&\s*\*X\s*&&\s*(std::)?atoi\(X\)\s*!=\s*0\s*\)', 'OFF'),             # !(e && *e && atoi(e) != 0)
    (r'!\(\s*X\s*(!=\s*nullptr\s*)?(&&\s*\*?X\s*)?&&\s*((std::)?atoi\(X\)\s*==\s*0|strcmp\(X,\s*"0"\)\s*==\s*0)\s*\)', 'ON'),
    (r'if\s*\(\s*X\s*&&\s*(std::)?atoi\(X\)\s*==\s*0\s*\)\s*\{?\s*return', 'ON'),                      # if (e && atoi(e) == 0) return
    (r'X\s*\?\s*(std::)?ato(i|ll)\(X\)\s*:\s*0\b', 'OFF'), (r'X\s*&&\s*\*X\s*\?\s*(std::)?atoi\(X\)\s*:\s*0\b', 'OFF'),
    (r'X\s*\?\s*(std::)?ato(i|ll)\(X\)\s*:\s*[1-9]', 'ON'),                                                # e ? atoi(e) : 4
    (r'(!\s*X|X\s*==\s*nullptr)\s*\|\|', 'ON'),                                                           # !e || atoi(e) != 0
    (r'(return\s+|=\s*|\(\s*)X\s*(!=\s*nullptr\s*)?&&\s*(\*X\s*&&\s*|X\[0\]\s*&&\s*)?((std::)?atoi\(X\)|strcmp\(X,\s*"1"\)\s*==\s*0)', 'OFF'),
]
SRC_DIRS = ['src', 'common', 'ggml/src', 'ggml/include', 'tools/server', 'tools/llama-bench', 'tools/batched-bench', 'tools/fit-params']
EXTS = {'.c', '.cc', '.cpp', '.h', '.hpp', '.cu', '.cuh'}


def table(root):
    txt = (root / 'common' / 'arch-defaults.cpp').read_text()
    parts = re.findall(r'R"ARCHJSON\((.*?)\)ARCHJSON"', txt, re.S)
    return json.loads(''.join(parts))


def files(root):
    for d in SRC_DIRS:
        for p in (root / d).rglob('*'):
            if p.suffix in EXTS and p.is_file():
                yield p


def classify(window):
    w = re.sub(r'\s+', ' ', window)
    for pat, cls in PATTERNS:
        if re.search(pat, w): return cls
    return None


def reader_defaults(root, name, texts, helpers):
    """code default per reader site of `name`: list of (file:line, ON|OFF|UNKNOWN)"""
    out = []
    helpers3 = set()
    for lines in texts.values():
        src = '\n'.join(lines)
        for m in re.finditer(r'static\s+int\s+(\w+)\s*\(\s*const char\s*\*\s*(\w+)\s*,[^)]*,\s*int\s+(\w+)\s*\)\s*\{(.*?)\n\}', src, re.S):
            if re.search(r'getenv\(' + m.group(2) + r'\)', m.group(4)) and re.search(r'\?\s*atoi\(\w+\)\s*:\s*' + m.group(3) + r'\b', m.group(4)):
                helpers3.add(m.group(1))
        # env-number helper (name, def): unset returns def (lsa_env_i64)
        for m in re.finditer(r'static\s+(?:int|int64_t|long)\s+(\w+)\s*\(\s*const char\s*\*\s*(\w+)\s*,\s*(?:int|int64_t|long)\s+(\w+)\s*\)\s*\{(.*?)\n\}', src, re.S):
            if re.search(r'getenv\(' + m.group(2) + r'\)', m.group(4)) and re.search(r':\s*' + m.group(3) + r'\s*;', m.group(4)):
                helpers3.add(m.group(1))
    for p, lines in texts.items():
        if p.name == 'arch-defaults.cpp': continue
        for i, l in enumerate(lines):
            if f'"{name}"' not in l: continue
            m = re.search(r'(\w+)\s*=\s*(std::)?getenv\("' + re.escape(name) + r'"\)', l)
            win = '\n'.join(lines[i:i + 3])
            if m:
                cls = classify(re.sub(r'\b' + re.escape(m.group(1)) + r'\b', 'X', win))
            elif re.search(r'(std::)?getenv\("' + re.escape(name) + r'"\)', l):
                cls = classify(re.sub(r'(std::)?getenv\("' + re.escape(name) + r'"\)', 'X', win))
            else:
                h = re.search(r'\b(\w+)\("' + re.escape(name) + r'"\)', l)
                h3 = re.search(r'\b(\w+)\("' + re.escape(name) + r'"\s*,\s*[^,()]*,\s*(-?\d+)\s*\)', l) or \
                     re.search(r'\b(\w+)\("' + re.escape(name) + r'"\s*,\s*(-?\d+)\s*\)', l)
                if h and h.group(1) in helpers:
                    cls = helpers[h.group(1)]
                elif h3 and h3.group(1) in helpers3:
                    # env-int helper (name, unused, def): unset returns def
                    cls = 'ON' if int(h3.group(2)) != 0 else 'OFF'
                else:
                    continue
            out.append((f'{p.relative_to(root)}:{i + 1}', cls or 'UNKNOWN'))
    return out


def helper_defaults(texts):
    """static bool/int helper(const char * name) { getenv(name) ... }: default of 'unset' per helper name"""
    h = {}
    for p, lines in texts.items():
        src = '\n'.join(lines)
        for m in re.finditer(r'static\s+(bool|int)\s+(\w+)\s*\(\s*const char\s*\*\s*(\w+)\s*\)\s*\{(.*?)\n\}', src, re.S):
            body, arg = m.group(4), m.group(3)
            g = re.search(r'(\w+)\s*=\s*(std::)?getenv\(' + arg + r'\)', body)
            if g:
                cls = classify(re.sub(r'\b' + g.group(1) + r'\b', 'X', body))
            else:
                inner = re.search(r'return\s+(\w+)\(' + arg + r'\)\s*!=\s*0', body)
                cls = ('ON' if h.get(inner.group(1)) == 'ON' else 'OFF') if inner and inner.group(1) in h else None
            if cls: h[m.group(2)] = cls
    # a second pass for helpers defined via another helper (gq_env_on -> gq_env_int)
    for p, lines in texts.items():
        src = '\n'.join(lines)
        for m in re.finditer(r'static\s+bool\s+(\w+)\s*\(\s*const char\s*\*\s*(\w+)\s*\)\s*\{\s*return\s+(\w+)\(\2\)\s*!=\s*0;', src):
            if m.group(3) in h: h[m.group(1)] = h[m.group(3)]
    return h


def exceptions(tab):
    """named, logged exceptions from each row's env_exceptions list"""
    return [e for r in tab['rows'] for e in r.get('env_exceptions', [])]


SETVAL = re.compile(r'(?:setenv|_putenv_s|common_set_env)\s*\(\s*"([A-Z0-9_]+)"\s*,\s*"([^"]*)"')


def excused(name, fname, lines, i, allowed, used):
    """the env_exceptions entry that covers EVERY setter call of `name` on lines[i], or None
    (each call's value must match the entry, and a non-comment LOG_* statement within 12 lines must say '<by> sets <env>=<value>')"""
    calls = [m for m in SETVAL.finditer(lines[i]) if m.group(1) == name]
    if not calls or len(calls) != len(re.findall(r'(?:setenv|_putenv_s|common_set_env)\s*\(\s*"' + re.escape(name) + '"', lines[i])):
        return None
    hit = None
    for m in calls:
        hit = None
        for k, e in enumerate(allowed):
            if e['env'] != name or e['setter'] != fname or e['value'] != m.group(2):
                continue
            want = f"{e['by']} sets {name}={e['value']}"
            for j in range(max(0, i - 12), min(len(lines), i + 13)):
                if lines[j].lstrip().startswith(('//', '/*', '*')) or 'LOG_' not in lines[j]:
                    continue
                stmt = ' '.join(x.strip() for x in lines[j:j + 3] if not x.lstrip().startswith(('//', '/*', '*')))
                if want in stmt:
                    used.add(k); hit = e; break
            if hit: break
        if not hit:
            return None
    return hit


def setters(name, texts, allowed=(), used=None):
    """code that sets `name` (not the table): file:line list, preset ones separately, named exceptions separately"""
    used = set() if used is None else used
    pat = re.compile(r'(setenv|_putenv_s|common_set_env|set_unset|llama_lsa_setenv)\s*\(\s*"' + re.escape(name) + r'"|\{\s*"' + re.escape(name) + r'"\s*,\s*"[^"]*"\s*\}')
    hits, preset, named = [], [], []
    for p, lines in texts.items():
        if p.name == 'arch-defaults.cpp': continue
        for i, l in enumerate(lines):
            if pat.search(l) and not l.lstrip().startswith('//'):
                if excused(name, p.name, lines, i, allowed, used): named.append(f'{p.name}:{i + 1}')
                else: (preset if p.name == 'preset.cpp' else hits).append(f'{p.name}:{i + 1}')
    return hits, preset, named


def selftest():
    """negative cases for env_exceptions (exit 0 = the checker catches both)"""
    class P(str):
        @property
        def name(self): return self
    good = ['    LOG_INF("speculative: MTPSHORT sets LLAMA_UB_SMALL_CARD_CAP=0 unless set\\n");',
            '#ifdef _WIN32', '    _putenv_s("LLAMA_UB_SMALL_CARD_CAP", "0");', '#else',
            '    setenv("LLAMA_UB_SMALL_CARD_CAP", "0", 0);', '#endif']
    allow = [{'env': 'LLAMA_UB_SMALL_CARD_CAP', 'value': '0', 'setter': 'spec-defaults.cpp', 'by': 'MTPSHORT'}]
    f = P('spec-defaults.cpp'); ok = True
    h, _, n = setters('LLAMA_UB_SMALL_CARD_CAP', {f: good}, allow); ok &= not h and len(n) == 2
    extra = good + [''] * 20 + ['    setenv("LLAMA_UB_SMALL_CARD_CAP", "1", 1);']           # undeclared setter, same file
    h, _, n = setters('LLAMA_UB_SMALL_CARD_CAP', {f: extra}, allow); ok &= len(h) == 1 and len(n) == 2
    nolog = ['    // MTPSHORT sets LLAMA_UB_SMALL_CARD_CAP=0 (comment only)'] + good[1:]       # log line removed
    h, _, n = setters('LLAMA_UB_SMALL_CARD_CAP', {f: nolog}, allow); ok &= len(h) == 2 and not n
    twin = good[:4] + ['    setenv("LLAMA_UB_SMALL_CARD_CAP", "0", 0); setenv("LLAMA_UB_SMALL_CARD_CAP", "1", 1);', '#endif']
    h, _, n = setters('LLAMA_UB_SMALL_CARD_CAP', {f: twin}, allow); ok &= len(h) == 1                 # second call on one line
    cmt = ['    LOG_INF("unrelated\\n");', '    // MTPSHORT sets LLAMA_UB_SMALL_CARD_CAP=0'] + good[1:]
    h, _, n = setters('LLAMA_UB_SMALL_CARD_CAP', {f: cmt}, allow); ok &= len(h) == 2 and not n          # comment after a log
    print(f'CHECK_TABLE SELFTEST {"PASS" if ok else "FAIL"}'); return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--root', default=str(Path(__file__).resolve().parents[2]))
    ap.add_argument('--selftest', action='store_true')
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    root = Path(args.root)
    tab = table(root)
    texts = {p: p.read_text(errors='replace').splitlines() for p in files(root)}
    helpers = helper_defaults(texts)
    allowed = exceptions(tab); used = set()
    want = {'env_on': 'ON', 'apply_env': 'OFF', 'watch': 'OFF'}
    fails = 0
    for row in tab['rows']:
        for lst, exp in want.items():
            for e in row.get(lst, []):
                name = e['env']
                rd = reader_defaults(root, name, texts, helpers)
                got = sorted({c for _, c in rd})
                bad = [f'{w} = {c}' for w, c in rd if c not in (exp, 'UNKNOWN')]
                unk = [w for w, c in rd if c == 'UNKNOWN']
                hits, preset, named = setters(name, texts, allowed, used)
                st = 'FAIL' if bad or hits or not rd else 'OK'
                if not rd: bad = ['no reader found']
                print(f'{st:4} {row["name"][:22]:22} {lst:9} {name:34} code default {"/".join(got) or "-":12}'
                      + (f' | table says {exp}: ' + '; '.join(bad) if bad else '')
                      + (f' | hidden setter: {", ".join(hits)}' if hits else '')
                      + (f' | INFO preset sets it: {", ".join(preset)}' if preset else '')
                      + (f' | INFO named table exception (env_exceptions, logged): {", ".join(named)}' if named else '')
                      + (f' | INFO unclassified reader: {", ".join(unk)}' if unk else ''))
                fails += st == 'FAIL'
    for k, e in enumerate(allowed):
        if k not in used:
            print(f'FAIL env_exceptions entry {e["env"]}={e["value"]} by {e["by"]} in {e["setter"]}: no matching setter + log line')
            fails += 1
    print(f'CHECK_TABLE {"PASS" if not fails else "FAIL"}: {fails} entr{"y" if fails == 1 else "ies"} disagree with the code (table {tab["version"]})')
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
