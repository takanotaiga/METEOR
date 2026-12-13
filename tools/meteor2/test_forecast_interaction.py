"""CPU only: python3 -IB -m unittest discover -s tools/meteor2 -p test_forecast_interaction.py"""
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import unittest

import forecast_interaction as tool


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fixture():
    arms = []
    for role, v in zip("ARGX", (1, 2, 4, 3)):
        for repeat in "12":
            arms.append({
                "id": role + repeat,
                "common_sha256": digest(b"synthetic common conditions"),
                "input_sha256": digest(role.encode()),
                "ego": struct.pack("<42f", *(v*i for i in range(42))).hex(),
                "ego_path_6s": struct.pack("<72f", *(-v*i for i in range(72))).hex(),
            })
    return {"schema": "meteor-ego-factorial-v1", "encoding": "f32le-hex",
            "shapes": {"ego": [1, 42], "ego_path_6s": [1, 3, 12, 2]}, "arms": arms}


def call(data, pin=None):
    return tool.interaction(data, digest(data) if pin is None else pin)


def encode(doc):
    return (json.dumps(doc) + "\n").encode()


class TestInteraction(unittest.TestCase):
    def test_cli(self):
        buf = encode(fixture())
        cmd = [sys.executable, "-IB", str(Path(tool.__file__)), "--sha256", digest(buf)]
        result = json.loads(subprocess.check_output(cmd, input=buf))
        self.assertEqual(result["ego_path_6s"]["signed"], [2*i for i in range(72)])
        ego = result["ego"]
        self.assertEqual(ego["positions_3s"]["signed"], [-2*i for i in range(36)])
        self.assertEqual(ego["logits"]["signed"], [-72, -74, -76])
        self.assertEqual(ego["tail"]["signed"], [-78, -80, -82])
        wrong = subprocess.run(cmd, input=buf.rstrip(), capture_output=True)
        self.assertEqual((wrong.returncode, wrong.stdout), (2, b""))

    def test_subnormal_survives_cancellation(self):
        doc = fixture()
        for arm in doc["arms"]:
            # X-G-R+A would lose the subnormal if done in float64.
            word = {"A": 0, "R": 0x7f7fffff, "G": 1, "X": 0x7f7fffff}[arm["id"][0]]
            arm["ego"] = struct.pack("<I", word).hex() + arm["ego"][8:]
        p = call(encode(doc))["ego"]["positions_3s"]
        self.assertEqual(p["units_2m149"][0], "-1")
        self.assertEqual(p["signed"][0], -2.0**-149)

    def test_same_output_legal_for_same_or_different_input(self):
        doc = fixture()
        for arm in doc["arms"]:
            for head in tool.SHAPES:
                arm[head] = doc["arms"][0][head]
        for shared in (False, True):
            if shared:
                for arm in doc["arms"]:
                    arm["input_sha256"] = digest(b"same")
            self.assertEqual(call(encode(doc))["ego_path_6s"]["nonzero"], 0)

    def test_manifest(self):
        data = encode(fixture())
        for bad in (b"x" * (tool.LIMIT + 1), b"[" * 2000, data + b"x",
                    data.replace(b'"id": "A1"', b'"id":"X1","id":"A1"')):
            self.assertRaises(ValueError, call, bad)
        for key, value in (("encoding", "f32be-hex"), ("schema", 1), ("path", "file"),
                           ("shapes", {"ego": [1, 42], "ego_path_6s": [1, 12, 3, 2]}),
                           ("shapes", {"ego": [True, 42], "ego_path_6s": [1, 3, 12, 2]})):
            self.assertRaises(ValueError, call, encode({**fixture(), key: value}))

    def test_arms(self):
        for i in range(8):
            for field, value in (("id", "X3"), ("common_sha256", digest(b"drift")),
                                 ("input_sha256", digest(b"drift")), ("path", "ignored")):
                doc = fixture()
                doc["arms"][i][field] = value
                self.assertRaises(ValueError, call, encode(doc))
            doc = fixture()
            doc["arms"].pop(i)
            self.assertRaises(ValueError, call, encode(doc))
        doc = fixture()
        for arm in doc["arms"][2:4]:
            arm["input_sha256"] = doc["arms"][0]["input_sha256"]
        self.assertRaises(ValueError, call, encode(doc))

    def test_head_bytes(self):
        for head in tool.SHAPES:
            doc = fixture()
            original = doc["arms"][0][head]
            for invalid in ("00 0" + original[4:], original[:-2], original + "00",
                            "0000807f" + original[8:], "0000c07f" + original[8:]):
                doc["arms"][0][head] = doc["arms"][1][head] = invalid
                self.assertRaises(ValueError, call, encode(doc))
            for i in range(8):
                doc = fixture()
                arm = doc["arms"][i]
                # Flip the sign of a zero word. Numeric equality is insufficient.
                arm[head] = struct.pack("<I", 1 << 31).hex() + arm[head][8:]
                self.assertRaises(ValueError, call, encode(doc))
