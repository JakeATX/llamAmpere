import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest


def tensor(name, shape, kind, offset):
    return (struct.pack("<Q", len(name)) + name.encode() + struct.pack("<I", len(shape))
            + struct.pack("<%dQIQ" % len(shape), *shape, kind, offset))


class TestSplice(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        self.src = self.d / "source"
        self.dst = self.d / "output"
        plan = b"M5PLAN 2\ntiers mx4 aif25\nshape 16 256 4\nlayer 7 4 2\nHCHC\n"
        (self.d / "plan").write_bytes(plan + b"check " + hashlib.sha256(plan).hexdigest().encode() + b"\n")
        (self.d / "jobs").write_text("7 3,1 new ctrl\n")
        self.first = b"a" * 1312
        self.second = b"b" * 1312
        (self.d / "new").write_bytes(b"x" * 1312 + b"y" * 1312)
        (self.d / "ctrl").write_bytes(self.second + self.first)
        self.model()

    def model(self, perm=(0, 32768, 1, 32769), kind=25):
        header = struct.pack("<4sIQQ", b"GGUF", 3, 2 if perm else 1, 0)
        if perm:
            header += tensor("blk.7.ffn_exps_perm.weight", [4], kind, 0)
        header += tensor("blk.7.ffn_down_exps_cold.weight", [256, 16, 2], 155, 32)
        self.prefix = header + bytes(-len(header) % 32) + (struct.pack("<4H", *perm) if perm else b"").ljust(32, b"\0")
        self.src.write_bytes(self.prefix + self.first + self.second)

    def splice(self, ok=False, dry=False, extra=()):
        before = self.src.read_bytes()
        cmd = [sys.executable, str(Path(__file__).resolve().with_name("hessdown_splice.py")),
               "--src", "source", "--dst", "output", "--jobs", "jobs", "--plan", "plan"] + list(extra)
        result = subprocess.run(cmd + (["--dry-run"] if dry else []), cwd=self.d, capture_output=True)
        self.assertEqual(result.returncode == 0, ok, result.stderr)
        self.assertEqual(self.src.read_bytes(), before)

    def write_manifest(self, new_bytes=None, parent_sha=None, swap_new=False, extra_slice=False):
        new_b = self.d.joinpath("new").read_bytes() if new_bytes is None else new_bytes
        ctrl_b = self.d.joinpath("ctrl").read_bytes()
        src_b = self.src.read_bytes()
        slices = [
            {
                "tensor": "blk.7.ffn_down_exps_cold.weight",
                "layer": 7,
                "original_expert_id": 3,
                "physical_cold_slot": 1,
                "byte_length": 1312,
                "old_slice_sha256": hashlib.sha256(ctrl_b[:1312]).hexdigest(),
                "new_slice_sha256": hashlib.sha256(new_b[1312:] if swap_new else new_b[:1312]).hexdigest(),
            },
            {
                "tensor": "blk.7.ffn_down_exps_cold.weight",
                "layer": 7,
                "original_expert_id": 1,
                "physical_cold_slot": 0,
                "byte_length": 1312,
                "old_slice_sha256": hashlib.sha256(ctrl_b[1312:]).hexdigest(),
                "new_slice_sha256": hashlib.sha256(new_b[:1312] if swap_new else new_b[1312:]).hexdigest(),
            },
        ]
        if extra_slice:
            slices.append({
                "tensor": "blk.7.ffn_down_exps_cold.weight",
                "layer": 7,
                "original_expert_id": 9,
                "physical_cold_slot": 2,
                "byte_length": 1312,
                "old_slice_sha256": "0" * 64,
                "new_slice_sha256": "1" * 64,
            })
        doc = {
            "schema": "hessdown-splice-manifest-v1",
            "parent_gguf_sha256": hashlib.sha256(src_b).hexdigest() if parent_sha is None else parent_sha,
            "parent_gguf_size": len(src_b),
            "plan_sha256": hashlib.sha256(self.d.joinpath("plan").read_bytes()).hexdigest(),
            "provenance": {"encoder_revision": "abc123", "mode": "full", "damping": "0.025", "shrinkage": "1"},
            "slices": slices,
        }
        mp = self.d / "in_manifest.json"
        mp.write_text(json.dumps(doc))
        return mp

    def test_order(self):
        self.splice(ok=True, dry=True)
        self.assertFalse(self.dst.exists())
        self.assertFalse((self.d / "output.hessdown_manifest.json").exists())
        self.splice(ok=True, extra=["--encoder-rev", "rev1", "--encoder-mode", "full", "--damping", "0.025", "--shrinkage", "1"])
        expected = self.prefix + b"y" * 1312 + b"x" * 1312
        self.assertEqual(self.dst.read_bytes(), expected)
        m = json.loads((self.d / "output.hessdown_manifest.json").read_text())
        self.assertEqual(m["schema"], "hessdown-splice-manifest-v1")
        self.assertEqual(m["parent_gguf_sha256"], hashlib.sha256(self.src.read_bytes()).hexdigest())
        self.assertEqual(m["dst_gguf_sha256"], hashlib.sha256(expected).hexdigest())
        self.assertEqual(m["provenance"]["encoder_revision"], "rev1")
        self.assertEqual(m["provenance"]["mode"], "full")
        self.assertEqual(m["provenance"]["damping"], "0.025")
        self.assertEqual(m["provenance"]["shrinkage"], "1")
        self.assertEqual(len(m["slices"]), 2)
        self.assertEqual(m["slices"][0]["original_expert_id"], 3)
        self.assertEqual(m["slices"][0]["physical_cold_slot"], 1)
        self.assertEqual(m["slices"][0]["new_slice_sha256"], hashlib.sha256(b"x" * 1312).hexdigest())

    def test_manifest_guards(self):
        self.write_manifest(swap_new=True)
        self.splice(extra=["--input-manifest", "in_manifest.json", "--require-manifest"])
        self.assertFalse(self.dst.exists())
        self.write_manifest(parent_sha="f" * 64)
        self.splice(extra=["--input-manifest", "in_manifest.json"])
        self.write_manifest(extra_slice=True)
        self.splice(extra=["--input-manifest", "in_manifest.json"])
        # Omitted parent/plan binding fields or bool integers must be rejected even with --require-manifest
        for drop_key in ("parent_gguf_sha256", "parent_gguf_size", "plan_sha256"):
            mp = self.write_manifest()
            doc = json.loads(mp.read_text())
            del doc[drop_key]
            mp.write_text(json.dumps(doc))
            self.splice(extra=["--input-manifest", "in_manifest.json", "--require-manifest"])
        mp = self.write_manifest()
        doc = json.loads(mp.read_text())
        doc["slices"][0]["physical_cold_slot"] = True
        mp.write_text(json.dumps(doc))
        self.splice(extra=["--input-manifest", "in_manifest.json", "--require-manifest"])
        self.write_manifest()
        self.splice(ok=True, extra=["--input-manifest", "in_manifest.json", "--require-manifest"])
        self.assertEqual(self.dst.read_bytes(), self.prefix + b"y" * 1312 + b"x" * 1312)

    def test_control(self):
        (self.d / "ctrl").write_bytes(self.first + self.second)
        self.splice()
        (self.d / "jobs").write_text("7 1 new ctrl\n")
        for size in (0, 1, 1311, 1313):
            (self.d / "ctrl").write_bytes(self.first[:size].ljust(size, b"b"))
            (self.d / "new").write_bytes(b"x" * size)
            self.splice()
        self.assertFalse(self.dst.exists())

    def test_existing_destination(self):
        for pos in (0, len(self.prefix) - 32, len(self.prefix)):
            wrong = bytearray(self.src.read_bytes())
            wrong[pos] ^= 1
            self.dst.write_bytes(wrong)
            self.splice()
            self.assertEqual(self.dst.read_bytes(), wrong)
        self.dst.write_bytes(self.src.read_bytes())
        orig_ino = self.dst.stat().st_ino
        before_names = set(p.name for p in self.d.iterdir())
        self.splice(ok=True)
        self.assertEqual(self.dst.read_bytes(), self.prefix + b"y" * 1312 + b"x" * 1312)
        self.assertNotEqual(self.dst.stat().st_ino, orig_ino)
        self.assertEqual(set(p.name for p in self.d.iterdir()), before_names | {"output.hessdown_manifest.json"})
        # Unrelated modification inside an existing destination (not in header, perm, or patched slice) must be refused
        self.model()
        mutated = bytearray(self.src.read_bytes())
        mutated[len(self.prefix) - 1] ^= 0x55
        self.dst.write_bytes(mutated)
        self.splice()
        self.assertEqual(self.dst.read_bytes(), mutated)

    def test_existing_destination_closes_handles_before_replace(self):
        self.dst.write_bytes(self.src.read_bytes())
        probe = "\n".join([
            "import os, sys, unittest.mock as m",
            "sys.path.insert(0, sys.argv[1])",
            "import hessdown_splice",
            "real_replace = os.replace",
            "dst_abs = os.path.realpath(sys.argv[2])",
            "calls = []",
            "def checked_replace(src, dst):",
            "    calls.append(os.path.realpath(dst))",
            "    src_abs = os.path.realpath(src)",
            "    if os.path.isdir('/proc/self/fd'):",
            "        for e in os.listdir('/proc/self/fd'):",
            "            try:",
            "                target = os.path.realpath(os.readlink('/proc/self/fd/' + e))",
            "            except OSError:",
            "                continue",
            "            assert target not in (src_abs, dst_abs), 'handle still open: ' + target",
            "    return real_replace(src, dst)",
            "sys.argv = ['hessdown_splice.py', '--src', 'source', '--dst', 'output', '--jobs', 'jobs', '--plan', 'plan']",
            "m.patch.object(os, 'replace', checked_replace).start()",
            "hessdown_splice.main()",
            "assert dst_abs in calls, 'expected os.replace on destination'",
        ])
        script_dir = str(Path(__file__).resolve().parent)
        res = subprocess.run([sys.executable, "-c", probe, script_dir, str(self.dst)], cwd=self.d, capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(self.dst.read_bytes(), self.prefix + b"y" * 1312 + b"x" * 1312)

    def test_alias(self):
        self.dst.hardlink_to(self.src)
        self.splice()
        self.dst.unlink()
        self.dst.symlink_to(self.src)
        self.splice()
        self.dst.unlink()
        (self.d / "output.tmp").hardlink_to(self.src)
        self.splice(ok=True)

    def test_perm(self):
        self.model(perm=None)
        self.splice()
        self.model(kind=26)
        self.splice()
        self.model(perm=(0, 32769, 1, 32768))
        self.splice()
        self.assertFalse(self.dst.exists())


if __name__ == "__main__":
    unittest.main()
