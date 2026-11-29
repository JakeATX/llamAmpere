# Cut 64 rows (4 slabs of 16 at M*i/4) of real BF16 tensors into raw f32 files for the offline quality lab.
import sys, json, struct, glob, numpy as np
sys.path.insert(0, '/home/jakek/ampfable/wt/gguf-py')
OUT = '/home/jakek/ampfable/cuts'
man = []
def cut(name, w, tag):   # w: [M, K] float32
    M, K = w.shape
    rows = np.concatenate([np.arange(16) + (M * i // 4) // 16 * 16 for i in range(4)])
    c = np.ascontiguousarray(w[rows].astype(np.float32))
    fn = f'{OUT}/{tag}.f32'; c.tofile(fn)
    man.append((tag, 64, K, name)); print(tag, 64, K, name, float(c.std()))
def bf16(buf, shape):
    u = np.frombuffer(buf, dtype=np.uint16).astype(np.uint32) << 16
    return u.view(np.float32).reshape(shape)
# Inkling 2 Mini (GGUF, BF16)
from gguf import GGUFReader
r = GGUFReader('/mnt/data/inkling2/Inkling-2-Mini-truth-BF16S.gguf')
want = {}
for L in (3, 17):
    want[f'blk.{L}.ffn_gate_up_exps.weight'] = f'ink_L{L}_gateup_e5'
    want[f'blk.{L}.ffn_down_exps.weight'] = f'ink_L{L}_down_e5'
    want[f'blk.{L}.attn_output.weight'] = f'ink_L{L}_attnout'
    want[f'blk.{L}.attn_gate.weight'] = f'ink_L{L}_attngate'
for t in r.tensors:
    if t.name in want:
        sh = [int(x) for x in t.shape]
        d = np.asarray(t.data)
        if t.tensor_type.name == 'BF16':
            d = (d.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        if len(sh) == 3:
            K, M, E = sh; w = d.reshape(E, M, K)[5]
        else:
            K, M = sh; w = d.reshape(M, K)
        cut(t.name, w, want[t.name])
# Qwen3.8 27B (safetensors, BF16)
qw = {}
for L in (4, 40):
    p = f'model.language_model.layers.{L}.'
    qw[p + 'mlp.gate_proj.weight'] = f'q27_L{L}_gate'
    qw[p + 'mlp.down_proj.weight'] = f'q27_L{L}_down'
    qw[p + 'linear_attn.out_proj.weight'] = f'q27_L{L}_laout'
    qw[p + 'linear_attn.in_proj_qkv.weight'] = f'q27_L{L}_qkv'
for f in sorted(glob.glob('/home/jakek/mnt-models/swift15-bf16/*.safetensors')):
    with open(f, 'rb') as fh:
        n = struct.unpack('<Q', fh.read(8))[0]; h = json.loads(fh.read(n)); base = 8 + n
        for k, v in h.items():
            if k in qw:
                a, b = v['data_offsets']; fh.seek(base + a)
                cut(k, bf16(fh.read(b - a), v['shape']), qw[k])
with open(f'{OUT}/manifest.txt', 'w') as fh:
    for m in man: fh.write(' '.join(str(x) for x in m) + '\n')
