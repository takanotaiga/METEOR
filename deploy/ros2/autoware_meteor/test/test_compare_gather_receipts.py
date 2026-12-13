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

    # Same bit pattern and epoch as GatherDynamic.PreservesExactBinary32OrderAndNoMutation.
    def dynamic(self, stamp):
        return {
            "schema": 1, "source": "meteor_rt_h2d_host_checked", "stamp_ns": stamp,
            "odometry_ns": stamp, "history_start_ns": stamp - 5_000_000_000,
            "samples": 112, "route_ns": stamp - 100, "path_used": True,
            "full_history": True, "routed_ready": True,
            "encoding": "ieee754_binary32_hex_msb_first",
            "v0": {"count": 1, "bits": "80000000"},
            "acc": {"count": 1, "bits": "3fc00000"},
            "ego_hist": {"count": 32, "bits": "bf800000" + 30 * "00000000" + "00000001"},
            "route": {"count": 13, "bits": 12 * "00000000" + "3f800000"},
        }

    LEFT = 1797081375110432714
    RIGHT = 10_000_000_000

    def paired(self, left, right, *, opt_in=True, right_image=None):
        def write(name, image, dynamic):
            path = self.log(name, image)
            with path.open("a") as f:
                for record in dynamic:
                    data = record if isinstance(record, str) else json.dumps(record)
                    f.write("[INFO] [meteor]: gather_dynamic_receipt " + data + "\x1b[0m\n")
            return str(path)

        return subprocess.run([
            sys.executable, str(SCRIPT),
            write("a", receipt(self.LEFT), left),
            write("b", right_image or receipt(self.RIGHT), right),
            "--left-stamp-ns", str(self.LEFT), "--right-stamp-ns", str(self.RIGHT),
            *(["--include-dynamic"] if opt_in else []),
        ], capture_output=True, text=True, check=False)

    def test_dynamic_opt_in_relative_epochs(self):
        result = self.paired([self.dynamic(self.LEFT)], [self.dynamic(self.RIGHT)])
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertTrue(report["matching_receipts"])
        self.assertEqual(report["dynamic"]["left_state"]["route_age_ns"], 100)
        self.assertEqual(report["dynamic"]["state_mismatches"], [])
        self.assertEqual(report["dynamic"]["bit_mismatches"],
                         {"v0": [], "acc": [], "ego_hist": [], "route": []})

    def test_dynamic_off_ignores_extra_records(self):
        result = self.paired(["not JSON"], [], opt_in=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        expected = MODULE.compare(receipt(self.LEFT), receipt(self.RIGHT))
        self.assertEqual(result.stdout, json.dumps(expected, indent=2) + "\n")

    def test_dynamic_reports_signed_zero_subnormal_and_axes(self):
        other = self.dynamic(self.RIGHT)
        other["v0"]["bits"] = "00000000"
        other["acc"]["bits"] = "3fc00001"
        other["ego_hist"]["bits"] = "bf800000" + "00000000" * 31
        other["route"]["bits"] = "00000000" * 11 + "3f0000003f800000"
        result = self.paired([self.dynamic(self.LEFT)], [other])
        self.assertEqual(result.returncode, 1, result.stderr)
        report = json.loads(result.stdout)
        self.assertFalse(report["matching_receipts"])
        diff = report["dynamic"]["bit_mismatches"]
        self.assertEqual(diff["v0"], [{"index": 0, "axis": "v0", "xor_hex": "80000000"}])
        self.assertEqual(diff["acc"][0]["xor_hex"], "00000001")
        self.assertEqual(diff["ego_hist"][0]["axis"], "row7.curvature")
        self.assertEqual(diff["route"][0]["axis"], "50m.y")

    def test_dynamic_keeps_optical_mismatches(self):
        image = receipt(self.RIGHT)
        image["image_fnv1a64"][2] = "f"
        result = self.paired([self.dynamic(self.LEFT)], [self.dynamic(self.RIGHT)], right_image=image)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertFalse(json.loads(result.stdout)["slots"][2]["image_fingerprints_equal"])

    def test_dynamic_metadata_only_difference(self):
        other = self.dynamic(self.RIGHT)
        other["samples"] += 1
        other["route_ns"] -= 1
        other["history_start_ns"] += 1
        result = self.paired([self.dynamic(self.LEFT)], [other])
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertEqual(set(json.loads(result.stdout)["dynamic"]["state_mismatches"]),
                         {"samples", "route_age_ns", "history_span_ns"})

    def test_dynamic_unrouted_and_degenerate_path(self):
        for path in (False, True):
            def startup(stamp):
                r = self.dynamic(stamp)
                r.update(samples=1, history_start_ns=stamp, full_history=False, routed_ready=False,
                         path_used=path, route_ns=(stamp - 1 if path else 0))
                for key in ("route", "ego_hist", "acc"):
                    r[key]["bits"] = "00000000" * r[key]["count"]
                return r
            result = self.paired([startup(self.LEFT)], [startup(self.RIGHT)])
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_dynamic_same_exposure_and_unique(self):
        r = self.dynamic(self.RIGHT)
        raw = json.dumps(r)
        for records in (
            [], [r, r], [self.dynamic(self.RIGHT + 1)], ["{"], ["malformed", r],
            [raw + " gather_receipt " + json.dumps(receipt(self.RIGHT))],
            [raw.replace('"bits":', '"bits":"0","bits":', 1)],
        ):
            with self.subTest(records=len(records)):
                result = self.paired([self.dynamic(self.LEFT)], records)
                self.assertEqual(result.returncode, 2)
                self.assertFalse(result.stdout)

    def test_dynamic_missing_duplicate_or_mislabeled_optics(self):
        raw = "gather_receipt " + json.dumps(receipt(self.RIGHT)) + "\n"
        dyn = "gather_dynamic_receipt " + json.dumps(self.dynamic(self.RIGHT)) + "\n"
        fake = receipt(self.RIGHT)
        fake["source"] = "not Gather"
        huge = receipt(self.RIGHT)
        huge["K"][0] = 1e308
        for camera in ("", raw + raw, "gather_receipt " + json.dumps(fake) + "\n",
                       "gather_receipt " + json.dumps(huge) + "\n"):
            path = self.scratch / "log"
            path.write_text(dyn + camera)
            with self.assertRaises(ValueError):
                MODULE.load_receipt(path, self.RIGHT, include_dynamic=True)

    def test_dynamic_strict_optical_schema(self):
        for version in (True, 1.0, 2):
            with self.subTest(version=version):
                camera = receipt(self.RIGHT)
                camera["schema"] = version
                result = self.paired([self.dynamic(self.LEFT)], [self.dynamic(self.RIGHT)],
                                     right_image=camera)
                self.assertEqual(result.returncode, 2)
                self.assertIn("unsupported receipt schema", result.stderr)
                self.assertFalse(result.stdout)

    def test_dynamic_declared_history_at_rounded_boundary(self):
        # For these endpoints, subtracting ns/1e9 vs ns*1e-9 as binary64
        # straddles 4.5 - 1e-6. Do not choose a rounding rule for the producer.
        stamp = 1797081375110433214
        frame = self.dynamic(stamp)
        frame["history_start_ns"] = 1797081370610434214
        other = dict(frame, full_history=False, routed_ready=False)
        result = MODULE._compare_both(
            (receipt(stamp), MODULE._dynamic(frame)), (receipt(stamp), MODULE._dynamic(other))
        )
        self.assertFalse(result["matching_receipts"])
        dynamic = result["dynamic"]
        self.assertEqual(dynamic["left_state"]["history_span_ns"], 4_499_999_000)
        self.assertEqual(dynamic["state_mismatches"], ["full_history", "routed_ready"])

    def test_dynamic_invalid_payload(self):
        for field, value in (
            ("odometry_ns", self.RIGHT - 1), ("history_start_ns", 0), ("route_ns", self.RIGHT + 1),
            ("samples", True), ("samples", 1), ("samples", 5_000_000_002),
            ("path_used", False), ("full_history", False),
            ("routed_ready", 1), ("routed_ready", False), ("source", "native_io"),
            ("schema", True), ("schema", 1.0), ("schema", 2), ("encoding", "float32_le"), ("extra", 1),
            ("v0", {"count": True, "bits": "00000000"}),
            ("v0", {"count": 1, "bits": "ABCDEF00"}),
            ("acc", {"count": 1, "bits": "7fc00000"}),
            ("acc", {"count": 1, "bits": "ff800000"}),
            ("ego_hist", {"count": 32, "bits": "00000000" * 31}),
            ("route", {"count": 13, "bits": "00000000" * 12 + "3f000000"}),
        ):
            with self.subTest(field=field, value=value):
                r = self.dynamic(self.RIGHT)
                r[field] = value
                with self.assertRaises(ValueError):
                    MODULE._dynamic(r)


if __name__ == "__main__":
    unittest.main()
