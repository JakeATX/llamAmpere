#!/usr/bin/env python3
"""HESSDOWN splice: put re-encoded cold ffn_down_exps experts into a copy of an M5 (two-tier) GGUF.

The cold bucket tensor blk.L.ffn_down_exps_cold.weight holds n_cold expert slices of equal size, in ascending expert order
(slot = rank of the expert among the layer's cold experts; the file's blk.L.ffn_exps_perm.weight says the same, bit 15 = cold).

Each job line of --jobs (TSV, '#' comments):   layer  experts(comma list, the bench --slices order)  new.bin  control.bin
  new.bin      ai4-v3-slice-bench --out of the FULL-Hessian arm (concatenated slices, --slices order)
  control.bin  ai4-v3-slice-bench --out of the CALIBRATION (diagonal) arm for the same slices: it must equal the bytes already in
               the file, bit for bit, or the job is refused (proves slot, size, damping and encoder match the shipped encode).

  hessdown_splice.py --src nano-3.4.gguf --dst nano-3.4-hd.gguf --plan p34.m5plan --jobs jobs.tsv [--dry-run]
                     [--input-manifest in.json] [--require-manifest] [--manifest-out out.json]
                     [--encoder-rev REV] [--encoder-mode MODE] [--damping D] [--shrinkage A]
                     [--cal-sha256 HEX] [--overlay-sha256 HEX] [--eval-score SCORE]
--dst is created as a copy of --src when missing (never patches --src). Every patched slice is logged with sha256 before/after,
and an atomic JSON manifest (<dst>.hessdown_manifest.json unless --manifest-out is given) records full parent/slice/output hashes.
"""
import argparse
import hashlib
import json
import os
import shutil
import struct
import sys
import tempfile

MANIFEST_SCHEMA = "hessdown-splice-manifest-v1"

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


def file_sha256(path, chunk_size=8 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def fd_sha256(fd, chunk_size=8 << 20):
    h = hashlib.sha256()
    fd.seek(0)
    while True:
        b = fd.read(chunk_size)
        if not b:
            break
        h.update(b)
    return h.hexdigest()


def load_input_manifest(path):
    with open(path, "rb") as f:
        raw = f.read()
    try:
        doc = json.loads(raw.decode("utf-8"))
    except Exception as ex:
        sys.exit("ERROR: --input-manifest '%s' is not valid UTF-8 JSON: %s" % (path, ex))
    if not isinstance(doc, dict) or doc.get("schema") != MANIFEST_SCHEMA:
        sys.exit("ERROR: --input-manifest '%s': expected schema '%s'" % (path, MANIFEST_SCHEMA))
    def _is_sha(v):
        return isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)
    def _is_int(v):
        return isinstance(v, int) and not isinstance(v, bool)
    for req_sha in ("parent_gguf_sha256", "plan_sha256"):
        if not _is_sha(doc.get(req_sha)):
            sys.exit("ERROR: --input-manifest '%s': missing or invalid '%s'" % (path, req_sha))
    psz = doc.get("parent_gguf_size")
    if not _is_int(psz) or psz <= 0:
        sys.exit("ERROR: --input-manifest '%s': missing or invalid 'parent_gguf_size'" % path)
    slices = doc.get("slices")
    if not isinstance(slices, list) or not slices:
        sys.exit("ERROR: --input-manifest '%s': 'slices' must be a non-empty list" % path)
    by_key = {}
    for idx, entry in enumerate(slices):
        if not isinstance(entry, dict):
            sys.exit("ERROR: --input-manifest entry %d is not an object" % idx)
        for req in ("tensor", "layer", "original_expert_id", "physical_cold_slot", "old_slice_sha256", "new_slice_sha256"):
            if req not in entry:
                sys.exit("ERROR: --input-manifest entry %d missing '%s'" % (idx, req))
        if not _is_int(entry["layer"]) or not _is_int(entry["original_expert_id"]) or not _is_int(entry["physical_cold_slot"]):
            sys.exit("ERROR: --input-manifest entry %d has non-integer layer/expert/slot" % idx)
        if "byte_length" in entry and (not _is_int(entry["byte_length"]) or entry["byte_length"] <= 0):
            sys.exit("ERROR: --input-manifest entry %d has invalid byte_length" % idx)
        for hk in ("old_slice_sha256", "new_slice_sha256"):
            if not _is_sha(entry[hk]):
                sys.exit("ERROR: --input-manifest entry %d has invalid %s" % (idx, hk))
        key = (entry["layer"], entry["original_expert_id"])
        if key in by_key:
            sys.exit("ERROR: --input-manifest duplicate entry for layer %d expert %d" % key)
        by_key[key] = entry
    return doc, by_key, hashlib.sha256(raw).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--input-manifest", default=None)
    ap.add_argument("--require-manifest", action="store_true")
    ap.add_argument("--manifest-out", default=None)
    ap.add_argument("--encoder-rev", default=None)
    ap.add_argument("--encoder-mode", default=None)
    ap.add_argument("--damping", default=None)
    ap.add_argument("--shrinkage", default=None)
    ap.add_argument("--cal-sha256", default=None)
    ap.add_argument("--overlay-sha256", default=None)
    ap.add_argument("--eval-score", default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if os.path.abspath(a.src) == os.path.abspath(a.dst) or (os.path.exists(a.dst) and os.path.samefile(a.src, a.dst)):
        sys.exit("ERROR: --dst must differ from --src (the source file is never patched)")
    if a.require_manifest and not a.input_manifest:
        sys.exit("ERROR: --require-manifest requires --input-manifest")
    manifest_out = a.manifest_out if a.manifest_out is not None else (a.dst + ".hessdown_manifest.json")
    for label, other in (("--src", a.src), ("--dst", a.dst), ("--plan", a.plan), ("--jobs", a.jobs), ("--input-manifest", a.input_manifest)):
        if other and (os.path.abspath(manifest_out) == os.path.abspath(other) or
                      (os.path.exists(manifest_out) and os.path.exists(other) and os.path.samefile(manifest_out, other))):
            sys.exit("ERROR: --manifest-out must differ from %s" % label)

    in_manifest_doc = None
    in_manifest_slices = None
    in_manifest_sha = None
    if a.input_manifest:
        in_manifest_doc, in_manifest_slices, in_manifest_sha = load_input_manifest(a.input_manifest)

    plan, (m, k, n_experts), (expected_type, block, block_bytes) = read_plan(a.plan)
    plan_sha = file_sha256(a.plan)
    tens, _, data_offset = gguf_tensors(a.src)
    src_sha = file_sha256(a.src)
    perms = {}

    if in_manifest_doc is not None:
        exp_parent_sha = in_manifest_doc["parent_gguf_sha256"]
        if exp_parent_sha != src_sha:
            sys.exit("ERROR: parent GGUF SHA-256 mismatch (manifest %s, --src %s)" % (exp_parent_sha, src_sha))
        exp_parent_sz = in_manifest_doc["parent_gguf_size"]
        src_sz_check = os.path.getsize(a.src)
        if exp_parent_sz != src_sz_check:
            sys.exit("ERROR: parent GGUF size mismatch (manifest %s, --src %s)" % (exp_parent_sz, src_sz_check))
        exp_plan_sha = in_manifest_doc["plan_sha256"]
        if exp_plan_sha != plan_sha:
            sys.exit("ERROR: plan SHA-256 mismatch (manifest %s, --plan %s)" % (exp_plan_sha, plan_sha))

    in_prov = in_manifest_doc.get("provenance", {}) if (in_manifest_doc and isinstance(in_manifest_doc.get("provenance"), dict)) else {}
    def resolve_prov(cli_val, key, default_val=None):
        mval = in_prov.get(key)
        if cli_val is not None and mval is not None and str(cli_val) != str(mval):
            sys.exit("ERROR: provenance mismatch for '%s' (CLI '%s' vs manifest '%s')" % (key, cli_val, mval))
        if cli_val is not None:
            return cli_val
        if mval is not None:
            return mval
        return default_val

    prov_record = {
        "encoder_revision": resolve_prov(a.encoder_rev, "encoder_revision", "unknown"),
        "mode": resolve_prov(a.encoder_mode, "mode", "unknown"),
        "damping": resolve_prov(a.damping, "damping", "unknown"),
        "shrinkage": resolve_prov(a.shrinkage, "shrinkage", "unknown"),
        "main_cal_sha256": resolve_prov(a.cal_sha256, "main_cal_sha256", None),
        "overlay_sha256": resolve_prov(a.overlay_sha256, "overlay_sha256", None),
        "eval_score": resolve_prov(a.eval_score, "eval_score", None),
    }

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
                old_sha = hashlib.sha256(cur).hexdigest()
                new_sha = hashlib.sha256(new).hexdigest()
                if in_manifest_slices is not None:
                    me = in_manifest_slices.get((L, e))
                    if me is None:
                        sys.exit("ERROR: layer %d expert %d missing from --input-manifest" % (L, e))
                    if me["tensor"] != name:
                        sys.exit("ERROR: layer %d expert %d tensor mismatch (manifest '%s', expected '%s')" % (L, e, me["tensor"], name))
                    if me["physical_cold_slot"] != slot:
                        sys.exit("ERROR: layer %d expert %d cold slot mismatch (manifest %d, plan %d)" % (L, e, me["physical_cold_slot"], slot))
                    if "byte_length" in me and me["byte_length"] != sl:
                        sys.exit("ERROR: layer %d expert %d byte_length mismatch (manifest %s, actual %d)" % (L, e, me["byte_length"], sl))
                    if me["old_slice_sha256"] != old_sha:
                        sys.exit("ERROR: layer %d expert %d old_slice_sha256 mismatch (manifest %s, file %s)" % (L, e, me["old_slice_sha256"], old_sha))
                    if me["new_slice_sha256"] != new_sha:
                        sys.exit("ERROR: layer %d expert %d new_slice_sha256 mismatch (reordered or wrong replacement slice? manifest %s, new.bin %s)" % (L, e, me["new_slice_sha256"], new_sha))
                if new == cur:
                    print("note: layer %d expert %d: full-Hessian bytes equal the existing ones" % (L, e))
                patches.append((ao, new, name, L, e, slot, old_sha, new_sha))
    if in_manifest_slices is not None:
        extra = set(in_manifest_slices.keys()) - seen
        if extra:
            ex_l, ex_e = sorted(extra)[0]
            sys.exit("ERROR: --input-manifest contains %d unmatched slice(s), e.g. layer %d expert %d" % (len(extra), ex_l, ex_e))
    print("%d slice(s) verified against their controls%s" % (len(patches), " and input manifest" if in_manifest_slices is not None else ""))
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
        for ao, new, _nm, L, e, _slot, old_sha, _new_sha in patches:
            fd.seek(ao)
            if hashlib.sha256(fd.read(len(new))).hexdigest() != old_sha:
                sys.exit("ERROR: destination differs from control for layer %d expert %d" % (L, e))
        # Reject any unrelated modification in an existing destination file.
        if fd_sha256(fd) != src_sha:
            sys.exit("ERROR: destination bytes differ from source outside verified regions (refusing to preserve unrelated edits)")

    def check_and_patch(fd):
        check_target(fd)
        if a.dry_run:
            return None
        for ao, new, _nm, L, e, _slot, old_sha, new_sha in patches:
            fd.seek(ao)
            fd.write(new)
            print("patched blk.%d down expert %d at %d: %s -> %s" %
                  (L, e, ao, old_sha[:16], new_sha[:16]))
        fd.flush()
        os.fsync(fd.fileno())
        return fd_sha256(fd)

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

    def write_manifest_atomic(path, dst_sha):
        doc = {
            "schema": MANIFEST_SCHEMA,
            "parent_gguf_path": os.path.abspath(a.src),
            "parent_gguf_size": source_stat.st_size,
            "parent_gguf_sha256": src_sha,
            "plan_path": os.path.abspath(a.plan),
            "plan_sha256": plan_sha,
            "dst_gguf_path": os.path.abspath(a.dst),
            "dst_gguf_size": source_stat.st_size,
            "dst_gguf_sha256": dst_sha,
            "input_manifest_sha256": in_manifest_sha,
            "provenance": prov_record,
            "slices": [
                {
                    "tensor": nm,
                    "layer": L,
                    "original_expert_id": e,
                    "physical_cold_slot": slot,
                    "file_offset": ao,
                    "byte_length": len(new),
                    "old_slice_sha256": old_sha,
                    "new_slice_sha256": new_sha,
                    "equal_to_old": (old_sha == new_sha),
                }
                for (ao, new, nm, L, e, slot, old_sha, new_sha) in patches
            ],
        }
        mdir = os.path.dirname(os.path.abspath(path))
        tmp_m = tempfile.NamedTemporaryFile(dir=mdir, delete=False, mode="w", encoding="utf-8")
        try:
            with tmp_m:
                json.dump(doc, tmp_m, indent=2, sort_keys=True)
                tmp_m.write("\n")
                tmp_m.flush()
                os.fsync(tmp_m.fileno())
            os.replace(tmp_m.name, path)
            fsync_dir(path)
        finally:
            try:
                os.unlink(tmp_m.name)
            except FileNotFoundError:
                pass

    dst_sha = None
    if os.path.lexists(a.dst):
        if a.dry_run:
            with open(a.dst, "rb") as fd:
                check_target(fd)
        else:
            tmp_path = None
            try:
                with open(a.dst, "rb") as fd:
                    check_target(fd)
                    fd.seek(0)
                    with tempfile.NamedTemporaryFile(dir=os.path.dirname(os.path.abspath(a.dst)), delete=False) as tmp:
                        tmp_path = tmp.name
                        shutil.copyfileobj(fd, tmp, 8 << 20)
                        tmp.flush()
                        dst_sha = check_and_patch(tmp)
                # Both fd (a.dst) and tmp must be closed before os.replace (Windows denies replacing an open file).
                os.replace(tmp_path, a.dst)
                fsync_dir(a.dst)
            finally:
                if tmp_path is not None:
                    try:
                        os.unlink(tmp_path)
                    except FileNotFoundError:
                        pass
    elif not a.dry_run:
        print("copying %s -> %s" % (a.src, a.dst))
        tmp = tempfile.NamedTemporaryFile(dir=os.path.dirname(os.path.abspath(a.dst)), delete=False)
        try:
            with tmp, open(a.src, "rb") as src:
                shutil.copyfileobj(src, tmp, 8 << 20)
                tmp.flush()
                dst_sha = check_and_patch(tmp)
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
    write_manifest_atomic(manifest_out, dst_sha)
    print("done: %d slice(s) written to %s (manifest: %s, dst_sha256: %s)" % (len(patches), a.dst, manifest_out, dst_sha[:16]))


if __name__ == "__main__":
    main()
