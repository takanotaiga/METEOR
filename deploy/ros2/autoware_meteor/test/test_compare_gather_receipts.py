import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "compare_gather_receipts.py"
SPEC = importlib.util.spec_from_file_location("compare_gather_receipts", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def receipt(stamp):
    return {
        "schema": 1, "stamp_ns": stamp, "width": 1152, "height": 648,
        "frame_id_hex": [f"frame_{i}".encode().hex() for i in range(8)],
        "image_fnv1a64": ["1", "2", "3", "4", "5", "6", "7", "8"],
        "K": [1.0] * 72, "T_cam_ego": [0.0] * 128,
    }


class GatherReceiptTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.scratch = Path(scratch.name)

    def log(self, name, *records):
        path = self.scratch / name
        path.write_text("noise\n" + "".join(
            "[INFO] [meteor]: gather_receipt " + json.dumps(record) + "\n"
            for record in records
        ))
        return path

    def cli(self, one, two):
        return subprocess.run([
            sys.executable, str(SCRIPT), str(one), str(two),
            "--left-stamp-ns", "10001", "--right-stamp-ns", "20001",
        ], capture_output=True, text=True, check=False)

    def test_exact_selection_ignores_other_stamps(self):
        one = self.log("left", receipt(10000), receipt(10001), receipt(10002))
        two = self.log("right", receipt(20001))
        result = self.cli(one, two)
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        self.assertTrue(data["matching_receipts"])
        self.assertEqual([v["slot"] for v in data["slots"]], list(range(8)))
        self.assertEqual(data["slots"][5]["camera"], "CAM_BACK_RIGHT")
        self.assertEqual(data["slots"][5]["frame_id"], "frame_5")

    def test_diff_reports_slot_and_nonzero(self):
        altered = receipt(20001)
        altered["image_fnv1a64"][5] = "abcde"
        altered["K"][4 * 9 + 1] += 1
        altered["T_cam_ego"][7 * 16 + 3] += 0.25
        result = self.cli(self.log("left", receipt(10001)), self.log("right", altered))
        self.assertEqual(result.returncode, 1, result.stderr)
        rows = json.loads(result.stdout)["slots"]
        self.assertFalse(rows[5]["image_fingerprints_equal"])
        self.assertEqual(rows[4]["K_max_abs_delta"], 1)
        self.assertEqual(rows[7]["T_cam_ego_max_abs_delta"], 0.25)

    def test_missing_or_duplicate_stamp_is_error(self):
        for records in ((), (receipt(10001), receipt(10001))):
            with self.subTest(records=records):
                result = self.cli(self.log("left", *records), self.log("right", receipt(20001)))
                self.assertEqual(result.returncode, 2)
                self.assertFalse(result.stdout)

    def test_invalid_shape_or_values_rejected(self):
        for field, bad in (("K", [0] * 71), ("K", [float("nan")] * 72),
                           ("T_cam_ego", [True] * 128), ("width", 1600),
                           ("schema", False), ("image_fnv1a64", ["g"] * 8),
                           ("image_fnv1a64", ["f" * 17] * 8)):
            with self.subTest(field=field, bad=bad):
                invalid = receipt(10001)
                invalid[field] = bad
                with self.assertRaises(ValueError):
                    MODULE.load_receipt(self.log("bad", invalid), 10001)

    def test_rejects_ambiguous_log_records(self):
        record = json.dumps(receipt(10001))
        for payload in (
            '{"stamp_ns": 42, ' + record[1:],
            '{"K": [], ' + record[1:],
            record + " [INFO] [meteor]: gather_receipt " + record,
            record + " garbage",
            record + " {}",
        ):
            with self.subTest(payload=payload):
                path = self.scratch / "ambiguous"
                path.write_text("[INFO] [meteor]: gather_receipt " + payload + "\n")
                result = self.cli(path, self.log("right", receipt(20001)))
                self.assertEqual(result.returncode, 2)
                self.assertFalse(result.stdout)

    def test_accepts_ros_color_reset_after_receipt(self):
        path = self.scratch / "colored"
        path.write_text("\x1b[32m[INFO] [meteor]: gather_receipt "
                        + json.dumps(receipt(10001)) + "\x1b[0m  \n")
        self.assertEqual(MODULE.load_receipt(path, 10001), receipt(10001))

    def test_rejects_swapped_camera_frame_identities(self):
        swapped = receipt(20001)
        frames = swapped["frame_id_hex"]
        frames[2], frames[7] = frames[7], frames[2]
        result = self.cli(self.log("left", receipt(10001)), self.log("right", swapped))
        self.assertEqual(result.returncode, 2)
        self.assertIn("camera frame mapping differs", result.stderr)
        self.assertFalse(result.stdout)

    def test_rejects_bad_stamp(self):
        path = self.log("bad", receipt(0))
        for stamp in (10001, 0, True):
            with self.subTest(stamp=stamp), self.assertRaises(ValueError):
                MODULE.load_receipt(path, stamp)


if __name__ == "__main__":
    unittest.main()
