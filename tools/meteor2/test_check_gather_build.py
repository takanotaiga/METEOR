"""Synthetic bytes only. No engine, SDK or ONNX parsing."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

TOOL = Path(__file__).resolve().with_name("check_gather_build.py")
spec = importlib.util.spec_from_file_location("check_gather_build", TOOL)
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)
FILES = ("proof.json", "a.onnx", "b.engine")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode("ascii")


def mock():
    p = {key: sha(bytes([n])) for n, key in enumerate(sorted(checker.EXPORT), 10)}
    b = {key: sha(bytes([n])) for n, key in enumerate(sorted(checker.BUILD), 20)}
    p.update(inputs=json.loads(encode(checker.INPUTS)), required_outputs=json.loads(encode(checker.OUTPUTS)),
             onnx={"bytes": 1, "sha256": sha(b"A")})
    b.update(precision="mixed", tensorrt="10.8.0.43", profile_sha256=sha(encode(p)),
             engine={"bytes": 2, "sha256": sha(b"BC")})
    return {"schema": "meteor2-gather-mixed/v1", "profile": p, "build": b}


class Check(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(tmp.name)
        Path(FILES[1]).write_bytes(b"A")
        Path(FILES[2]).write_bytes(b"BC")
        self.pins = dict(
            witness_sha256="0940f3182545977dbde67115682509e8242b8eea8570cc5d54848604f486ee9c",
            profile_sha256="571d734d0fac27206a685d892fad3d8534ca0c44d02efd20835a3cad338d52bb",
            build_sha256="3246a3b1ee18a4c6ad46d7e10b57734676358ef956e24233f1dee38ec90eeeec")
        self.assertEqual(self.pins, self.install(mock()))

    def install(self, doc):
        raw = encode(doc)
        Path(FILES[0]).write_bytes(raw)
        return dict(witness_sha256=sha(raw), profile_sha256=sha(encode(doc["profile"])),
                    build_sha256=sha(encode(doc["build"])))

    def veto(self, pins, files=FILES):
        with self.assertRaises((OSError, ValueError)):
            checker.verify(*files, **pins)

    def test_cli(self):
        argv = [sys.executable, "-IB" if __debug__ else "-OIB", str(TOOL), *FILES]
        for k, v in self.pins.items():
            argv.extend(["--" + k.replace("_", "-"), v])
        before = {n: Path(n).read_bytes() for n in FILES}
        result = subprocess.run(argv, capture_output=True, check=True)
        self.assertIn(b"CLAIMS_MATCH_ONLY", result.stdout)
        for wrong in (argv[:-2], argv + argv[-2:], argv[:-1] + [sha(b"?")]):
            self.assertEqual(subprocess.run(wrong, capture_output=True).returncode, 2)
        self.assertEqual({p.name: p.read_bytes() for p in Path(".").iterdir()}, before)

    def test_missing_and_changed(self):
        for key in self.pins:
            self.veto({**self.pins, key: sha(b"?")})
        for name in FILES:
            p = Path(name)
            data = p.read_bytes()
            p.unlink()
            self.veto(self.pins)
            for bad in (b"", data + b"x", b"x" + data[1:]):
                p.write_bytes(bad)
                self.veto(self.pins)
            p.write_bytes(data)

    def test_invalid_structure_even_when_repinned(self):
        for path, value in (
            ("schema", "legacy"), ("profile.inputs.imgs", ["uint8", 1, 8, 3, 432, 768]),
            ("profile.inputs.v0", ["float32", True]), ("profile.inputs.route", ["float32", 1, 13.0]),
            ("profile.required_outputs.ego", ["float16", 1, 42]), ("build.precision", "fp16"),
            ("build.tensorrt", "latest"), ("build.accelerator_sha256", "0" * 64),
            ("profile.exporter_sha256", "unknown"), ("profile.onnx.bytes", True),
            ("build.engine.bytes", 1), ("build.engine.sha256", sha(b"A")),
            ("profile.onnx.path", "../other.onnx"), ("build.profile_sha256", sha(b"?")),
        ):
            with self.subTest(path=path):
                doc = mock()
                parent, keys = doc, path.split(".")
                for k in keys[:-1]:
                    parent = parent[k]
                parent[keys[-1]] = value
                if keys[0] == "profile":
                    doc["build"]["profile_sha256"] = sha(encode(doc["profile"]))
                self.veto(self.install(doc))
        for group, fields in (("profile", checker.EXPORT), ("build", checker.BUILD)):
            for key in fields:
                doc = mock()
                doc[group].pop(key)
                doc["build"]["profile_sha256"] = sha(encode(doc["profile"]))
                self.veto(self.install(doc))

    def test_independent_expectations(self):
        for group, fields in (("profile", checker.EXPORT), ("build", checker.BUILD)):
            for key in fields:
                doc = mock()
                doc[group][key] = sha(b"?")
                doc["build"]["profile_sha256"] = sha(encode(doc["profile"]))
                pins = self.install(doc)
                pin = group + "_sha256"
                self.veto({**pins, pin: self.pins[pin]})

    def test_bad_json(self):
        raw = encode(mock())
        for bad in (raw.replace(b'"bytes":1', b'"bytes":1,"bytes":1'), raw + b" " * 8192,
                    raw.replace(b'"bytes":1', b'"bytes":NaN'), raw[:-1], b"\xff"):
            Path(FILES[0]).write_bytes(bad)
            self.veto({**self.pins, "witness_sha256": sha(bad)})

    def test_paths(self):
        for i, name in enumerate(FILES):
            p = Path(name)
            for other in (str(p.absolute()), "./" + name, "../" + name, FILES[(i+1) % 3]):
                self.veto(self.pins, FILES[:i] + (other,) + FILES[i+1:])
            p.rename("real")
            p.symlink_to("real")
            self.veto(self.pins)
            p.unlink()
            os.link("real", name)
            self.veto(self.pins)
            p.unlink()
            os.mkfifo(name)
            self.veto(self.pins)
            p.unlink()
            Path("real").rename(p)


if __name__ == "__main__":
    unittest.main()
