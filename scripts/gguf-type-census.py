#!/usr/bin/env python3
# Read-only header dump of a GGUF file: architecture, file_type, tensor count, and a per-type histogram of
# tensor count and bytes, split by role (experts / attention / embedding+output / other). Bytes come from tensor
# offset gaps, so it works for type IDs this build does not know (e.g. upstream F8_E4M3 = 43, which here is the
# KV-only TURBO2_0 and which the model loader refuses). Exit 1 if any tensor uses an ID the loader rejects.
#
#   python3 scripts/gguf-type-census.py FILE.gguf [--tensors]
import importlib.util
import os
import re
import struct
import sys

# gguf-py/gguf/constants.py loaded on its own: it needs only the standard library (the package pulls in numpy)
_spec = importlib.util.spec_from_file_location(
    "gguf_constants", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gguf-py", "gguf", "constants.py"))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
GGMLQuantizationType = _mod.GGMLQuantizationType

# IDs whose meaning differs from upstream ggml or that a model file must not carry (src/llama-model-loader.cpp)
LOADER_REJECTS = {43: "TURBO2_0 here; upstream F8_E4M3 (local F8_E4M3 = 60)",
                  44: "TURBO3_0 (KV-cache only)", 47: "TURBO4_0 (KV-cache only)",
                  58: "TQ6_0 (KV-cache only)", 59: "TQ5_0 (KV-cache only)"}
KNOWN_TYPES = {int(t) for t in GGMLQuantizationType}
VT_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}  # GGUF value types -> scalar size


def type_name(t):
    try:
        return GGMLQuantizationType(t).name
    except ValueError:
        return f"type{t}"


def role(name):
    if re.search(r"_(exps|shexp)\.", name):
        return "experts"
    if re.match(r"blk\.\d+\.attn_", name):
        return "attn"
    if name in ("token_embd.weight", "output.weight"):
        return "embd/out"
    return "other"


def main():
    path = sys.argv[1]
    f = open(path, "rb")
    rd = lambda fmt: struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]  # noqa: E731
    rstr = lambda: f.read(rd("Q")).decode("utf-8", "replace")  # noqa: E731
    if f.read(4) != b"GGUF":
        sys.exit("not a GGUF file")
    version, n_t, n_kv = rd("I"), rd("Q"), rd("Q")
    kv, align = {}, 32

    def rval(vt):
        if vt == 8:
            return rstr()
        if vt == 9:
            et, n = rd("I"), rd("Q")
            items = [rval(et) for _ in range(n)]
            return f"[{n} x vt{et}]" if n > 8 else items
        fmt = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}[vt]
        assert struct.calcsize(fmt) == VT_SIZES[vt]
        return rd(fmt)
    for _ in range(n_kv):
        k = rstr()
        kv[k] = rval(rd("I"))
    align = kv.get("general.alignment", align)
    tens = []
    for _ in range(n_t):
        name = rstr()
        dims = [rd("Q") for _ in range(rd("I"))]
        tens.append([name, dims, rd("I"), rd("Q")])
    data0 = (f.tell() + align - 1) // align * align
    end = os.path.getsize(path)
    order = sorted(range(n_t), key=lambda i: tens[i][3])
    for a, b in zip(order, order[1:] + [None]):
        # last tensor: up to end of file, 0 if the file is a truncated header-only download
        tens[a].append(max(0, (tens[b][3] if b is not None else end - data0) - tens[a][3]))
    if n_t and end - data0 < tens[order[-1]][3]:
        print("NOTE truncated file: data region shorter than the tensor offsets; the last tensor's bytes count as 0")
    arch = kv.get("general.architecture", "?")
    print(f"file {path}\nbytes {end}  gguf v{version}  arch {arch}  file_type {kv.get('general.file_type', '?')}"
          f"  tensors {n_t}  kv {n_kv}")
    for k in ("general.name", "general.quantized_by", "quantize.imatrix.file", f"{arch}.block_count",
              f"{arch}.expert_count", f"{arch}.expert_used_count"):
        if k in kv:
            print(f"  {k} = {kv[k]}")
    hist = {}
    for name, dims, t, off, nb in tens:
        h = hist.setdefault((t, role(name)), [0, 0, 0])
        n = 1
        for d in dims:
            n *= d
        h[0] += 1
        h[1] += nb
        h[2] += n
    print(f"{'type':>10} {'id':>3} {'role':>9} {'tensors':>8} {'bytes':>15} {'bpw':>7}")
    for (t, r), (c, nb, n) in sorted(hist.items(), key=lambda x: -x[1][1]):
        print(f"{type_name(t):>10} {t:>3} {r:>9} {c:>8} {nb:>15} {8.0 * nb / max(n, 1):7.3f}")
    bad = sorted({t for _, _, t, _, _ in tens if t in LOADER_REJECTS or t not in KNOWN_TYPES})
    for t in bad:
        reason = LOADER_REJECTS.get(t, "unknown, removed, or retired GGML type ID (not loadable by this build)")
        print(f"LOADER-REJECTS type {t}: {reason}; first tensor "
              f"{next(x[0] for x in tens if x[2] == t)}, {sum(1 for x in tens if x[2] == t)} tensors")
    bad_ftype = (kv.get("general.file_type") == 42 and kv.get("split.count", 1) <= 1 and bool(tens)
                 and not any(t == int(GGMLQuantizationType.Q8_CR) for _, _, t, _, _ in tens))
    if bad_ftype:
        print("LOADER-REJECTS file_type 42: MOSTLY_Q8_CR here (upstream MOSTLY_F8_E4M3) with no Q8_CR tensor")
    reject = bool(bad) or bad_ftype
    if "--tensors" in sys.argv:
        for name, dims, t, off, nb in tens:
            print(f"T {name} {type_name(t)} {t} {'x'.join(map(str, dims))} {nb}")
    print(f"CENSUS {'REJECT' if reject else 'LOADABLE-TYPES'}")
    return 1 if reject else 0


if __name__ == "__main__":
    sys.exit(main())
