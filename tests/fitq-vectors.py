#!/usr/bin/env python3
# Turns the published 256x512 end-to-end FITQ 2.0 vectors into one flat file for test-fitq-cuda --vec.
# usage: fitq-vectors.py <vectors_v2/e2e_256x512> <libggml-fitq.so built from ggml/src/ggml-fitq.c> <out>
import ctypes, json, struct, sys
from pathlib import Path
import numpy as np

src, lib, out = Path(sys.argv[1]), ctypes.CDLL(sys.argv[2]), sys.argv[3]
lib.ggml_fitq_record_init.restype = ctypes.c_size_t
lib.ggml_fitq_record_init.argtypes = [ctypes.c_void_p] + [ctypes.c_int]*2 + [ctypes.c_uint32]*2 + [ctypes.c_float] + [ctypes.c_int]*3
lib.ggml_fitq_table_bytes.restype = ctypes.c_size_t
lib.ggml_fitq_table_set.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64]
lib.ggml_fitq_table_init.argtypes = [ctypes.c_void_p, ctypes.c_uint32]

raw = (src/"model.safetensors").read_bytes()
n = struct.unpack("<Q", raw[:8])[0]
index = json.loads(raw[8:8 + n])
def part(name):
    a, b = index[name]["data_offsets"]
    return raw[8 + n + a:8 + n + b]

man = json.loads((src/"fitq_manifest.json").read_text())
ref = np.load(src/"e2e_reference.npz")
x = ref["X"].astype("<f4")
names = [k for k in ref.keys() if k.startswith("y_a8__")]
recs = {t["code"]: (k, t) for k, t in man["tensors"].items() if t["kind"] == "packed"}
with open(out, "wb") as f:
    first = True
    for key in names:
        code = key[len("y_a8__"):]
        name, t = recs[code]
        N, K = t["shape"]
        if first:
            f.write(struct.pack("<4i", len(names), x.shape[0], N, K) + x.tobytes())
            first = False
        c = lib.ggml_fitq_code_by_name(code.encode())
        tab = lib.ggml_fitq_table_bytes(1)
        args = (1, c, N, K, t["unit"], t["rot_in"], t["rot_out"], man["meta"]["a8_block_size"] or 0)
        size = lib.ggml_fitq_record_init(None, *args)
        buf = (ctypes.c_uint8*(tab + size))()
        at = ctypes.addressof(buf)
        lib.ggml_fitq_table_init(at, 1)
        lib.ggml_fitq_table_set(at, 0, tab)
        assert lib.ggml_fitq_record_init(at + tab, *args) == size
        off = struct.unpack_from("<4I", bytes(buf), tab + 32)  # streams, s_row, sign_in, out_signs
        parts = [part(t["parts"]["streams"]), part(t["parts"]["s_row"]),
                 part(man["tensors"][t["sign_in"]]["parts"]["bits"]), part(t["parts"]["out_signs"])]
        for o, p in zip(off, parts):
            assert o and o + len(p) <= size
            ctypes.memmove(at + tab + o, p, len(p))
        f.write(struct.pack("<2i", c, tab + size) + bytes(buf))
        f.write(ref[key].astype("<f4").tobytes() + ref["dot_u8__" + code].astype("<i4").tobytes())
print(len(names), "codes")
