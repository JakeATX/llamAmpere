#!/usr/bin/env python3
"""kv_cover.py VISIT_DIR: does the drafter's KV hold the text before the image? Reads a probe log (LLAMA_KV_CACHE_DEBUG=1, -lv 5).
Every cache prints its used cells at each find_slot. Target cells = text + image rows, drafter cells = text rows only, so once the reply starts
the target prints 'used' >= the whole prompt and a complete drafter cache prints 'used' = prompt - image rows (+ reply tokens).
YES = both seen. NO = the target is seen but no cache holds all text rows. UNKNOWN = the log does not show the target either."""
import json, re, sys
d = sys.argv[1]; txt = open(f'{d}/server.log', errors='replace').read(); np = json.load(open(f'{d}/cells.json'))['cells'][0][2]['n_prompt']
img = sum(map(int, re.findall(r'decoding image batch \d+/\d+, n_tokens_batch = (\d+)', txt)))   # the start-up warm-up encode prints no such line
u = [int(x) for x in re.findall(r'find_slot: stream\[\d+\], n = +\d+, used = +(\d+)', txt)]
text = np - img; tgt = [x for x in u if np <= x <= np + 64]; dft = [x for x in u if text <= x < min(text + 64, np)]
print(f'KVPROBE prompt {np} = text {text} + image {img} rows; find_slot lines {len(u)}; target at full prompt {len(tgt)}, drafter at full text {len(dft)}')
print('KVCOVER ' + ('UNKNOWN' if not tgt or not img else 'YES' if dft else 'NO'))
