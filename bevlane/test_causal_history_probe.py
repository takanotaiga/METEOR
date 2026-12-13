"""Synthetic-only tests for the offline causal history reference."""
import math
import unittest

import numpy as np

from bevlane.causal_history_probe import ClockProbe


EPOCH = 1_755_123_456_789_013


def fixture(n=181, *, bend=False, suffix=False, jitter=False, epoch=EPOCH):
    samples, data, poses = [], [], []
    for i in range(n):
        stamp = i * 100000 + (round(27000 * math.sin(1.43 * i)) if jitter else 0)
        t = stamp / 1e6
        x = 2 * t + .05 * t**2 + (.4 * max(0., t - 8.)**2 if suffix else 0.)
        a = 3. + t * .3 if bend else 0.
        samples.append(dict(token=str(i), prev=str(i - 1) if i else "",
                            next=str(i + 1) if i + 1 < n else ""))
        data.append(dict(sample_token=str(i), filename=f"samples/LIDAR_CONCAT/{i}.bin",
                         ego_pose_token=f"p{i}", is_key_frame=True, timestamp=epoch + stamp))
        poses.append(dict(token=f"p{i}", translation=[x, 0., 0.],
                          rotation=[math.cos(a / 2), 0., 0., math.sin(a / 2)]))
    return samples, data, poses


def inputs(c, fi):
    return c.features(fi, stamp_us=c.us[fi], key=c.key)


class TestProbe(unittest.TestCase):
    def test_fresh_raw_clock(self):
        a = ClockProbe("s", 2, *fixture())
        self.assertEqual(a.us.dtype, np.int64)
        self.assertEqual(a.us[25], EPOCH + 5_000_000)
        h, ac = inputs(a, 25)
        self.assertEqual((h.dtype, h.shape, ac.dtype), (np.float32, (32,), np.float32))
        # x(4.5) is linearly interpolated at 4.4/4.6, not an analytic quadratic.
        np.testing.assert_allclose(h[:4], [.2474, .096 / 3, 0, 0], atol=5e-6)
        self.assertAlmostEqual(float(ac), .1, places=5)
        for fi in (0, 1):
            h, ac = inputs(a, fi)
            self.assertFalse(h.any())
            self.assertEqual(ac, 0.)

    def test_prefix_only(self):
        for jitter in (False, True):
            a = ClockProbe("s", 2, *fixture(jitter=jitter, bend=True))
            for opts in (dict(suffix=True), dict(n=51)):
                b = ClockProbe("s", 2, *fixture(jitter=jitter, bend=True, **opts))
                self.assertNotEqual(a.key, b.key)
                for fi in range(26):
                    h, acc = inputs(a, fi)
                    k, acc2 = inputs(b, fi)
                    self.assertEqual(h.tobytes(), k.tobytes())
                    self.assertEqual(acc.tobytes(), acc2.tobytes())

    def test_oldest_support(self):
        for delta, expected in [(-2, False), (-1, True), (0, True)]:
            rows = fixture()
            for item in rows[1][5:]:
                item["timestamp"] += delta
            h, _ = inputs(ClockProbe("s", 1, *rows), 5)
            self.assertEqual(h[0] > 0, expected)
        # The native float guard rejects 399999 us: .399999 + 1e-6 < .4.
        for delta, expected in [(-1, False), (0, True)]:
            rows = fixture()
            for item in rows[1][4:]:
                item["timestamp"] += delta
            _, ac = inputs(ClockProbe("s", 2, *rows), 2)
            self.assertEqual(ac > 0, expected)

    def test_raw_identity(self):
        rows = fixture()
        a = ClockProbe("s", 2, *rows)
        for fi, us in [(-1, a.us[0]), (25, None), (25, float(a.us[25])),
                       (25, a.us[25] + 1), (25, a.us[24]), (25, np.uint64(a.us[25]))]:
            with self.assertRaises(ValueError):
                a.features(fi, stamp_us=us, key=a.key)
        self.assertEqual(a.key, ClockProbe("s", 2, *[r[::-1] for r in rows]).key)
        for b in [ClockProbe("q", 2, *rows), ClockProbe("s", 1, *rows),
                  ClockProbe("s", 2, *fixture(epoch=EPOCH + 1))]:
            with self.assertRaises(ValueError):
                a.features(25, stamp_us=a.us[25], key=b.key)

    def test_bad_metadata(self):
        for stamp in [None, True, str(EPOCH), float(EPOCH), EPOCH // 1000, EPOCH * 1000,
                      EPOCH, EPOCH - 1, EPOCH + 500001]:
            samples, data, poses = fixture()
            data[1]["timestamp"] = stamp
            with self.assertRaises(ValueError):
                ClockProbe("s", 2, samples, data, poses)
        for invalid in ("missing", "duplicate", "chain", "gap", "pose", "no_stamp"):
            samples, data, poses = fixture()
            if invalid == "missing":
                data.pop(1)
            elif invalid == "duplicate":
                data.append(data[1])
            elif invalid == "chain":
                samples[2]["prev"] = "0"
            elif invalid == "gap":
                for row in data[2:]:
                    row["timestamp"] += 300001  # contiguous raw; strided >500 ms
            elif invalid == "pose":
                poses[4]["translation"][1] = float("nan")
            else:
                del data[0]["timestamp"]
            with self.assertRaises(ValueError):
                ClockProbe("s", 2, samples, data, poses)


if __name__ == "__main__":
    unittest.main()
