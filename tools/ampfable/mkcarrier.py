# Weights-only fake-quant carrier: copy the BF16 GGUF, replace every eligible 2-D weight with the lab reconstruction
# stored as F16 (same byte size, so the copy is patched in place). Usage: mkcarrier.py src.gguf dst.gguf variant [list]
import sys, os, subprocess, shutil, numpy as np
sys.path.insert(0, '/home/jakek/ampfable/wt/gguf-py')
from gguf import GGUFReader
src, dst, variant = sys.argv[1:4]
LAB = '/home/jakek/ampfable/lab/amplab2'; TMP = '/home/jakek/ampfable/kld/tmp'; os.makedirs(TMP, exist_ok=True)
def eligible(t):
    if len(t.shape) != 2 or t.tensor_type.name != 'BF16': return False
    K, M = int(t.shape[0]), int(t.shape[1])
    n = t.name
    if not n.startswith('blk.') or not n.endswith('.weight') or 'norm' in n or 'nextn' in n: return False
    return K % 256 == 0 and M % 16 == 0
if variant == 'list':
    for t in GGUFReader(src).tensors: print(t.name, t.tensor_type.name, list(map(int, t.shape)), 'ELIGIBLE' if eligible(t) else '')
    sys.exit(0)
shutil.copyfile(src, dst)
r = GGUFReader(dst, 'r+')
tot = 0; num = 0.0; den = 0.0
env = dict(os.environ, OMP_NUM_THREADS='8')
for t in r.tensors:
    if not eligible(t): continue
    K, M = int(t.shape[0]), int(t.shape[1])
    raw = np.asarray(t.data).view(np.uint16).reshape(-1)
    w = (raw.astype(np.uint32) << 16).view(np.float32)
    w.tofile(TMP + '/in.f32')
    out = subprocess.run(['taskset', '-c', '1-4,13-16', LAB, '--rec', TMP + '/out.f32', TMP + '/in.f32', str(M), str(K), variant], env=env, capture_output=True, text=True).stdout
    row = [l for l in out.splitlines() if l.startswith('ROW')][0].split()
    if row[3] == 'NA': raise SystemExit('NA for ' + t.name)
    rec = np.fromfile(TMP + '/out.f32', np.float32)
    h = rec.astype(np.float16)
    e = h.astype(np.float32) - w
    num += float(np.dot(e.astype(np.float64), e)); den += float(np.dot(w.astype(np.float64), w)); tot += w.size * float(row[3])
    raw[:] = h.view(np.uint16)
    assert int(t.field.parts[4][0]) == 30, t.field.parts[4]
    t.field.parts[4][0] = 1      # tensor type BF16 (30) -> F16 (1)
    print('T', t.name, M, K, row[3], row[4], flush=True)
r.data.flush()
nw = sum(int(np.prod(t.shape)) for t in GGUFReader(dst).tensors if t.tensor_type.name == 'F16')
print('CARRIER', variant, 'weights', nw, 'bpw', tot / nw, 'sqnr_db', 10 * np.log10(den / num), flush=True)
