"""Only invented metadata. No cameras, cache paths, model or training are accessed."""
import hashlib
import json
import math
import os
import stat
import unittest
from unittest.mock import Mock, patch

from bevlane import cache_intrinsics_check as cli
from bevlane.cache_intrinsics_check import check


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(obj):
    return json.dumps(obj).encode()


def example(width=3840, height=2160, camera="CAM_FRONT_NARROW", basis="decoded"):
    s, c, path = "1" * 64, "2" * 64, "img/synthetic.jpg"
    intr = [[1000., 0.125, width / 2], [0., 900., height / 2], [0., 0., 1.]]
    out = [[v * k for v in row] for row, k in zip(intr, (768 / width, 432 / height, 1.0))]
    manifest = dict(scene="test", img_hw=[432, 768], cams={camera: {"K": out}},
                    frames=[dict(frame=7, imgs={camera: path})])
    witness = dict(
        schema="meteor-cache-K-v1", scene="test", camera=camera, frame=7,
        source=dict(sha256=s, basis=basis, width=width, height=height, plane="P", orientation="upright"),
        calibration=dict(id="cal", source_sha256=s, width=width, height=height, plane="P",
                         orientation="upright", mapping="identity", model="pinhole", K=intr),
        declared=dict(source_sha256=s, calibration_id="cal", width=width, height=height),
        conversion=dict(source_sha256=s, calibration_id="cal", image=path, sha256=c,
                        operation="full-frame-area-only"),
        decoded_cache=dict(sha256=c, width=768, height=432, orientation="upright"))
    return witness, manifest


def pack(witness, manifest):
    witness = encode(dict(witness, manifest_sha256=digest(manifest)))
    return witness, manifest, digest(witness)


class CheckCache(unittest.TestCase):
    def test_matching_sizes(self):
        for size in [(3840, 2160), (2880, 1860), (1600, 900), (1601, 901), (768, 432)]:
            for camera in ("CAM_FRONT_WIDE", "CAM_BACK_NARROW"):
                for basis in ("decoded", "trusted-record"):
                    w, m = example(*size, camera, basis)
                    self.assertIsNone(check(*pack(w, encode(m))))

    def test_missing_and_invalid_rasters(self):
        # Even a coincidentally correct 2880x1860 fallback is not a witness.
        for name in ("source", "declared", "calibration", "decoded_cache"):
            for key in ("width", "height"):
                for v in (None, 0, -2, True, "2880", 2880., 2**31, 42, math.nan, math.inf):
                    with self.subTest(name=name, key=key, v=v):
                        w, m = example(2880, 1860)
                        if v is None:
                            del w[name][key]
                        else:
                            w[name][key] = v
                        self.assertRaises(ValueError, check, *pack(w, encode(m)))

    def test_contradictions_with_valid_digests(self):
        for field, edits in [
            ("source", dict(basis="inferred", sha256="3"*64, orientation="flipped")),
            ("calibration", dict(source_sha256="3"*64, plane="Q", mapping="scale",
                                 orientation="rotated", model="fisheye")),
            ("declared", dict(source_sha256="3"*64, calibration_id="old")),
            ("conversion", dict(calibration_id="old", operation="crop", binning=2,
                                source_sha256="3"*64, image="other.jpg")),
            ("decoded_cache", dict(sha256="3"*64, orientation="mirror")),
        ]:
            for k, value in edits.items():
                with self.subTest(field=field, key=k):
                    w, m = example()
                    w[field][k] = value
                    self.assertRaises(ValueError, check, *pack(w, encode(m)))
        w, m = example(480, 270)  # out-of-scope upsampling
        self.assertRaises(ValueError, check, *pack(w, encode(m)))

    def test_wrong_or_ambiguous_row(self):
        w, m = example()
        for changes in (dict(scene="wrong"), dict(img_hw=[768, 432]), dict(img_hw=[432., 768]),
                        dict(frames=m["frames"] * 2), dict(cams={}), dict(roi=[1, 2, 3, 4])):
            self.assertRaises(ValueError, check, *pack(w, encode(dict(m, **changes))))
        for changes in (dict(camera="OTHER"), dict(frame=7.), dict(frame=9), dict(scene="stale")):
            self.assertRaises(ValueError, check, *pack(dict(w, **changes), encode(m)))

    def test_legacy_fallback_and_exact_float64(self):
        for value in (1920 * (768 / 2880), math.nextafter(384., 0.), 384, "384", math.inf):
            w, m = example()
            m["cams"][w["camera"]]["K"][0][2] = value
            self.assertRaises(ValueError, check, *pack(w, encode(m)))
        for v in (math.nan, False, -1, 0, "1000", 2**64):
            w, m = example()
            w["calibration"]["K"][0][0] = v
            self.assertRaises(ValueError, check, *pack(w, encode(m)))

    def test_cli_capped_read(self):
        # A tiny reader verifies the actual request size, not just a post-read test.
        for data in (b"", b"1234", b"12345", None):
            stream = Mock()
            stream.read.return_value = data
            if data == b"1234":
                self.assertEqual(cli._capped(stream, 4, "manifest"), data)
            else:
                self.assertRaises(ValueError, cli._capped, stream, 4, "manifest")
            stream.read.assert_called_once_with(5)
        self.assertEqual((cli.WITNESS_LIMIT, cli.MANIFEST_LIMIT), (65536, 33554432))

    @unittest.skipUnless(os.name == "posix", "POSIX CLI")
    def test_cli_rejects_nonregular_and_oversize_before_read(self):
        for mode, size in [(stat.S_IFIFO, 1), (stat.S_IFDIR, 8),
                           (stat.S_IFREG, 0), (stat.S_IFREG, cli.WITNESS_LIMIT + 1)]:
            info = Mock(st_mode=mode, st_size=size)
            with patch.object(os, "open", return_value=11) as op, patch.object(os, "close") as close, \
                    patch.object(os, "fstat", return_value=info), patch.object(os, "fdopen") as stream:
                self.assertRaises(ValueError, cli._witness, "synthetic")
                flags = op.call_args.args[1]
                self.assertTrue(flags & os.O_NONBLOCK and flags & os.O_NOFOLLOW)
                stream.assert_not_called()
                close.assert_called_once_with(11)

    def test_wire_and_pinning(self):
        w, m = example()
        doc, raw, pin = pack(w, encode(m))
        for args in [(doc, raw, ""), (doc + b" ", raw, pin), (doc, raw + b" ", pin)]:
            self.assertRaises(ValueError, check, *args)
        for b in (b'{"scene":"test",' + raw[1:], b"\xff", b"{", b"null",
                  raw.replace(b"384.0", b"1e999")):
            self.assertRaises(ValueError, check, *pack(w, b))
        duplicate = b'{"source":{},' + doc[1:]
        self.assertRaises(ValueError, check, duplicate, raw, digest(duplicate))


if __name__ == "__main__":
    unittest.main()
