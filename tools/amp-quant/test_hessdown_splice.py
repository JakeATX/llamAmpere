import hashlib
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

    def splice(self, ok=False, dry=False):
        before = self.src.read_bytes()
        cmd = [sys.executable, str(Path(__file__).resolve().with_name("hessdown_splice.py")),
               "--src", "source", "--dst", "output", "--jobs", "jobs", "--plan", "plan"]
        result = subprocess.run(cmd + (["--dry-run"] if dry else []), cwd=self.d, capture_output=True)
        self.assertEqual(result.returncode == 0, ok, result.stderr)
        self.assertEqual(self.src.read_bytes(), before)

    def test_order(self):
        self.splice(ok=True, dry=True)
        self.assertFalse(self.dst.exists())
        self.splice(ok=True)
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
        self.assertEqual(set(p.name for p in self.d.iterdir()), before_names)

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
