#!/usr/bin/env python3
"""HESSDOWN splice: put re-encoded cold ffn_down_exps experts into a copy of an M5 (two-tier) GGUF.

The cold bucket tensor blk.L.ffn_down_exps_cold.weight holds n_cold expert slices of equal size, in ascending expert order
(slot = rank of the expert among the layer's cold experts; the file's blk.L.ffn_exps_perm.weight says the same, bit 15 = cold).

Each job line of --jobs (TSV, '#' comments):   layer  experts(comma list, the bench --slices order)  new.bin  control.bin
  new.bin      ai4-v3-slice-bench --out of the FULL-Hessian arm (concatenated slices, --slices order)
  control.bin  ai4-v3-slice-bench --out of the CALIBRATION (diagonal) arm for the same slices: it must equal the bytes already in
               the file, bit for bit, or the job is refused (proves slot, size, damping and encoder match the shipped encode).

  hessdown_splice.py --src nano-3.4.gguf --dst nano-3.4-hd.gguf --plan p34.m5plan --jobs jobs.tsv [--dry-run]
--dst is created as a copy of --src when missing (never patches --src). Every patched slice is logged with sha256 before/after.
"""
import argparse
import hashlib
import os
import shutil
import struct
import sys
import tempfile

GGUF_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


# M5 cold down tier -> GGML type, block width, bytes per row-block (ggml.c).
DOWN_LAYOUT = {
    "aif25": (155, 256, 82), "aif35": (157, 256, 114),
    "ait2": (115, 128, 34), "ait3": (116, 128, 50), "ait4": (117, 128, 66),
    "ait2m": (128, 512, 130), "ait3m": (129, 512, 194), "ait4m": (130, 512, 258),
}


def _read(f, fmt):
    n = struct.calcsize(fmt)
    b = f.read(n)
    if len(b) != n:
        raise ValueError("truncated GGUF header")
    return struct.unpack(fmt, b)[0]


def _str(f):
    n = _read(f, "<Q")
    if n > 1 << 26:
        raise ValueError("oversized GGUF string")
    b = f.read(n)
    if len(b) != n:
        raise ValueError("truncated GGUF string")
    return b.decode("utf-8", "replace")


def _value(f, t):
    if t in GGUF_SCALARS:
        return _read(f, GGUF_SCALARS[t])
    if t == 8:
        return _str(f)
    if t == 9:
        it = _read(f, "<I")
        n = _read(f, "<Q")
        if it == 9:
            raise ValueError("nested GGUF array")
        for _ in range(n):
            _value(f, it)
        return None
    raise ValueError("unknown GGUF value type %d" % t)


def gguf_tensors(path):
    """name -> (type_id, dims, absolute offset). Minimal GGUF v2/v3 parser (no type enum needed)."""
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError("%s is not a GGUF file" % path)
        ver = _read(f, "<I")
        if ver not in (2, 3):
            raise ValueError("GGUF v%d not supported" % ver)
        n_t = _read(f, "<Q")
        n_kv = _read(f, "<Q")
        align = 32
        for _ in range(n_kv):
            k = _str(f)
            t = _read(f, "<I")
            v = _value(f, t)
            if k == "general.alignment":
                if t != 4 or v == 0 or v & (v - 1):
                    raise ValueError("invalid GGUF alignment")
                align = v
        infos = []
        for _ in range(n_t):
            name = _str(f)
            nd = _read(f, "<I")
            if not 1 <= nd <= 4:
                raise ValueError("invalid tensor rank")
            dims = [_read(f, "<Q") for _ in range(nd)]
            tt = _read(f, "<I")
            off = _read(f, "<Q")
            if off % align or not all(dims):
                raise ValueError("invalid tensor offset or dimensions")
            infos.append((name, tt, dims, off))
        if len({i[0] for i in infos}) != n_t or len({i[3] for i in infos}) != n_t:
            raise ValueError("duplicate tensor name or offset")
        pos = f.tell()
        data = (pos + align - 1) // align * align
    return {n: (tt, dims, data + off) for (n, tt, dims, off) in infos}, infos, data


def read_plan(path):
    layers = {}
    with open(path, "rb") as f:
        body = f.read()
    lines = body.decode().splitlines()
    if not lines or lines[0] not in ("M5PLAN 1", "M5PLAN 2"):
        raise ValueError("%s is not an M5 plan" % path)
    if lines[0] == "M5PLAN 2":
        data, marker, digest = body.rpartition(b"check ")
        if not marker or not data.endswith(b"\n") or hashlib.sha256(data).hexdigest() != digest.decode().strip():
            raise ValueError("invalid plan checksum")
    shape = tier = None
    i = 0
    while i < len(lines):
        p = lines[i].split()
        if p and p[0] == "tiers":
            tier = p[2]
        if p and p[0] == "shape":
            shape = tuple(map(int, p[1:]))
        if p and p[0] == "layer":
            L, E, hot = map(int, p[1:])
            hc = lines[i + 1].strip()
            if (L in layers or not 0 < hot < E <= 32767 or hc.count("H") != hot or
                    len(hc) != E or set(hc) - {"H", "C"}):
                raise ValueError("plan layer %d: bad H/C string" % L)
            layers[L] = hc
            i += 2
            continue
        i += 1
    if tier not in DOWN_LAYOUT or not shape or len(shape) != 3 or min(shape) <= 0:
        raise ValueError("unsupported cold tier or missing plan shape")
    return layers, shape, DOWN_LAYOUT[tier]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if os.path.abspath(a.src) == os.path.abspath(a.dst) or (os.path.exists(a.dst) and os.path.samefile(a.src, a.dst)):
        sys.exit("ERROR: --dst must differ from --src (the source file is never patched)")
    plan, (m, k, n_experts), (expected_type, block, block_bytes) = read_plan(a.plan)
    tens, _, data_offset = gguf_tensors(a.src)
    perms = {}

    jobs = []
    with open(a.jobs) as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            p = line.split("\t") if "\t" in line else line.split()
            if len(p) != 4:
                sys.exit("ERROR: --jobs line %d: want 'layer experts new.bin control.bin'" % ln)
            jobs.append((int(p[0]), [int(x) for x in p[1].split(",") if x != ""], p[2], p[3]))
    if not jobs:
        sys.exit("ERROR: --jobs is empty")

    seen = set()
    patches = []   # (abs offset, new bytes, layer, expert, old sha)
    with open(a.src, "rb") as fs_:
        source_stat = os.fstat(fs_.fileno())
        if data_offset > source_stat.st_size or data_offset > 512 << 20:
            sys.exit("ERROR: invalid or oversized GGUF header")
        header = fs_.read(data_offset)
        for (L, experts, newp, ctrlp) in jobs:
            name = "blk.%d.ffn_down_exps_cold.weight" % L
            if name not in tens:
                sys.exit("ERROR: %s not in %s (not a two-tier M5 file?)" % (name, a.src))
            if L not in plan:
                sys.exit("ERROR: layer %d not in the plan" % L)
            hc = plan[L]
            cold = [e for e, c in enumerate(hc) if c == "C"]
            tt, dims, off = tens[name]
            if (tt != expected_type or k % block or m % 16 or len(hc) != n_experts or
                    dims + [1] * (4 - len(dims)) != [k, m, len(cold), 1]):
                sys.exit("ERROR: %s type or shape disagrees with the plan" % name)
            sl = m * (k // block) * block_bytes
            end = min((v[2] for v in tens.values() if v[2] > off), default=os.fstat(fs_.fileno()).st_size)
            if off + sl * len(cold) > min(end, os.fstat(fs_.fileno()).st_size):
                sys.exit("ERROR: truncated or overlapping cold tensor %s" % name)
            perm_name = "blk.%d.ffn_exps_perm.weight" % L
            if perm_name not in tens:
                sys.exit("ERROR: missing %s" % perm_name)
            pt, pd, poff = tens[perm_name]
            if pt != 25 or pd != [n_experts]:
                sys.exit("ERROR: expected I16 permutation of length %d" % n_experts)
            fs_.seek(poff)
            expected = []
            h = c = 0
            for flag in hc:
                if flag == "C":
                    expected.append(0x8000 | c)
                    c += 1
                else:
                    expected.append(h)
                    h += 1
            perms[poff] = struct.pack("<%dH" % n_experts, *expected)
            if fs_.read(2 * n_experts) != perms[poff]:
                sys.exit("ERROR: %s does not match plan membership and slot order" % perm_name)
            if not experts or any(e < 0 or e >= n_experts for e in experts):
                sys.exit("ERROR: empty or out-of-range expert list")
            size = sl * len(experts)
            if os.path.getsize(newp) != size or os.path.getsize(ctrlp) != size:
                sys.exit("ERROR: layer %d: both files must hold %d slices of %d bytes" % (L, len(experts), sl))
            with open(newp, "rb") as fn, open(ctrlp, "rb") as fc:
                new_all, ctrl_all = fn.read(size + 1), fc.read(size + 1)
                if len(new_all) != size or len(ctrl_all) != size:
                    sys.exit("ERROR: slice file size changed during verification")
            for i, e in enumerate(experts):
                if hc[e] != "C":
                    sys.exit("ERROR: layer %d expert %d is HOT in the plan (only cold experts are re-encoded)" % (L, e))
                if (L, e) in seen:
                    sys.exit("ERROR: layer %d expert %d appears twice" % (L, e))
                seen.add((L, e))
                slot = cold.index(e)
                ao = off + slot * sl
                fs_.seek(ao)
                cur = fs_.read(sl)
                ctrl = ctrl_all[i * sl:(i + 1) * sl]
                if len(cur) != sl or cur != ctrl:
                    sys.exit("ERROR: layer %d expert %d (slot %d): the control re-encode differs from the file bytes; refusing "
                             "(wrong slot, damping, encoder build or calibration)" % (L, e, slot))
                new = new_all[i * sl:(i + 1) * sl]
                if new == cur:
                    print("note: layer %d expert %d: full-Hessian bytes equal the existing ones" % (L, e))
                patches.append((ao, new, L, e, hashlib.sha256(cur).hexdigest()))
    print("%d slice(s) verified against their controls" % len(patches))
    def check_target(fd):
        dst_stat = os.fstat(fd.fileno())
        if os.path.samestat(source_stat, dst_stat):
            sys.exit("ERROR: opened destination aliases the source")
        if dst_stat.st_size != source_stat.st_size:
            sys.exit("ERROR: destination size differs from the source")
        fd.seek(0)
        if fd.read(data_offset) != header:
            sys.exit("ERROR: destination header differs from the source")
        for pos, perm in perms.items():
            fd.seek(pos)
            if fd.read(len(perm)) != perm:
                sys.exit("ERROR: destination permutation differs from the source")
        for ao, new, L, e, old_sha in patches:
            fd.seek(ao)
            if hashlib.sha256(fd.read(len(new))).hexdigest() != old_sha:
                sys.exit("ERROR: destination differs from control for layer %d expert %d" % (L, e))

    def check_and_patch(fd):
        check_target(fd)
        if a.dry_run:
            return
        for ao, new, L, e, old_sha in patches:
            fd.seek(ao)
            fd.write(new)
            print("patched blk.%d down expert %d at %d: %s -> %s" %
                  (L, e, ao, old_sha[:16], hashlib.sha256(new).hexdigest()[:16]))
        fd.flush()
        os.fsync(fd.fileno())

    def fsync_dir(path):
        dpath = os.path.dirname(os.path.abspath(path))
        try:
            dfd = os.open(dpath, os.O_RDONLY)
            try:
                os.fsync(dfd)
            finally:
                os.close(dfd)
        except OSError:
            pass

    if os.path.lexists(a.dst):
        if a.dry_run:
            with open(a.dst, "rb") as fd:
                check_target(fd)
        else:
            with open(a.dst, "rb") as fd:
                check_target(fd)
                fd.seek(0)
                tmp = tempfile.NamedTemporaryFile(dir=os.path.dirname(os.path.abspath(a.dst)), delete=False)
                try:
                    with tmp:
                        shutil.copyfileobj(fd, tmp, 8 << 20)
                        tmp.flush()
                        check_and_patch(tmp)
                    os.replace(tmp.name, a.dst)
                    fsync_dir(a.dst)
                finally:
                    try:
                        os.unlink(tmp.name)
                    except FileNotFoundError:
                        pass
    elif not a.dry_run:
        print("copying %s -> %s" % (a.src, a.dst))
        tmp = tempfile.NamedTemporaryFile(dir=os.path.dirname(os.path.abspath(a.dst)), delete=False)
        try:
            with tmp, open(a.src, "rb") as src:
                shutil.copyfileobj(src, tmp, 8 << 20)
                tmp.flush()
                check_and_patch(tmp)
            os.link(tmp.name, a.dst)  # publish only if the destination is still absent
            fsync_dir(a.dst)
        finally:
            try:
                os.unlink(tmp.name)
            except FileNotFoundError:
                pass
    if a.dry_run:
        print("dry run: nothing written")
        return
    print("done: %d slice(s) written to %s" % (len(patches), a.dst))


if __name__ == "__main__":
    main()
