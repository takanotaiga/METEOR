"""CPU-only regression checks of the exact exposure and routing audit."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


spec = importlib.util.spec_from_file_location(
    "audit_native_history", Path(__file__).resolve().parents[1] / "scripts/audit_native_history.py")
history = importlib.util.module_from_spec(spec)
spec.loader.exec_module(history)


class NativeAuditTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.run_path = Path(directory.name)
        self.log = self.run_path / "pilot.log"
        self.entries, self.cameras, self.planning = [], [], []
        rows = []
        # Ten pose observations include exactly one fully covered 4.5 s history.
        for i in range(10):
            t = 100. + i * .5
            ns = int(t * 1e9)
            rows.append(json.dumps(dict(sim=t, x=0., y=0., yaw=0., vx=0.)))
            self.entries.append(dict(
                stamp_ns=ns, samples=i+1, age_s=0., span_s=t-100., odometry_ns=ns,
                full_history=i==9, routed_ready=i==9, route=[0.]*12+[1.],
                ego=[0.]*42, mode=0, ego_hist=[0.]*32, acc=0., v0=0.,
                queued=0, dropped=0, late=0, duplicates=0, wait_ms=1.))
            self.cameras.extend(f"{ns},{camera},100" for camera in range(8))
            self.planning.append(f"meteor,{ns}")
        self.planning.append(f"candidate,{ns}")
        (self.run_path / "ticks.jsonl").write_text("\n".join(rows))

    def audit(self):
        self.log.write_text("\n".join("native_io " + json.dumps(row) for row in self.entries))
        (self.run_path / "camera_frames.csv").write_text(
            "stamp_ns,slot,publish_ns\n" + "\n".join(self.cameras))
        (self.run_path / "planning.csv").write_text(
            "component,stamp_ns\n" + "\n".join(self.planning))
        return history.audit(self.run_path, self.log)

    def test_full_coverage_at_rest_is_valid(self):
        result = self.audit()
        self.assertTrue(result["passed"])
        self.assertEqual(result["synchronization"]["ready"], 1)
        self.assertEqual(result["nonzero_history"], 0)

    def test_startup_loss_is_visible(self):
        del self.entries[0]
        del self.planning[0]
        result = self.audit()
        self.assertFalse(result["passed"])
        self.assertEqual(result["coverage"]["startup_missing"], 1)

    def test_missing_camera_fails(self):
        self.cameras.pop()
        self.assertFalse(self.audit()["passed"])

    def test_duplicate_fails(self):
        self.planning.append(self.planning[0])
        self.assertFalse(self.audit()["passed"])

    def test_candidate_before_history_gate_fails(self):
        early = self.entries[0]["stamp_ns"]
        self.planning.append(f"candidate,{early}")
        self.assertFalse(self.audit()["passed"])

    def test_missing_candidate_fails_even_when_history_passes(self):
        self.planning.pop()
        result = self.audit()
        self.assertTrue(result["history_passed"])
        self.assertEqual(result["synchronization"]["ready_without_candidate"], 1)
        self.assertFalse(result["passed"])

    def test_one_missing_of_two_ready_candidates_fails(self):
        ns = self.entries[-1]["stamp_ns"] + 500_000_000
        self.entries.append(dict(self.entries[-1], stamp_ns=ns, odometry_ns=ns,
                                 samples=11, span_s=5.))
        self.cameras.extend(f"{ns},{camera},100" for camera in range(8))
        self.planning.append(f"meteor,{ns}")
        with (self.run_path / "ticks.jsonl").open("a") as f:
            f.write("\n" + json.dumps(dict(sim=105., x=0., y=0., yaw=0., vx=0.)))
        result = self.audit()
        self.assertEqual(result["synchronization"]["ready"], 2)
        self.assertEqual(result["synchronization"]["candidates"], 1)
        self.assertFalse(result["passed"])
        self.planning.append(f"candidate,{ns}")
        self.assertTrue(self.audit()["passed"])

    def test_no_candidate_required_before_route(self):
        self.entries[-1].update(route=[0.]*13, routed_ready=False)
        self.planning.pop()
        self.assertTrue(self.audit()["passed"])

    def test_legacy_history_does_not_require_candidates(self):
        for entry in self.entries:
            del entry["routed_ready"]
        self.planning.pop()
        self.assertTrue(self.audit()["passed"])

    def test_future_odometry_fails(self):
        self.entries[-1]["odometry_ns"] += 1
        with self.assertRaisesRegex(ValueError, "incorrect odometry"):
            self.audit()


if __name__ == "__main__":
    unittest.main()
