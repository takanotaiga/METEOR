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

    def audit(self, **kwargs):
        self.log.write_text("\n".join("native_io " + json.dumps(row) for row in self.entries))
        (self.run_path / "camera_frames.csv").write_text(
            "stamp_ns,slot,publish_ns\n" + "\n".join(self.cameras))
        (self.run_path / "planning.csv").write_text(
            "component,stamp_ns\n" + "\n".join(self.planning))
        return history.audit(self.run_path, self.log, **kwargs)

    def clock_trace(self, short_ns=0, gap_extra_ns=0, windows=((0, 10), (0, 11))):
        # Two retained half-open windows at rest, drawn from the same tick stream.
        start = 100_000_000_000
        ts = [start + i * 500_000_000 for i in range(windows[-1][1])]
        ts[0] += short_ns
        ts[2] += gap_extra_ns
        (self.run_path / "ticks.jsonl").write_text("\n".join(
            json.dumps(dict(sim=t/1e9, x=0., y=0., yaw=0., vx=0.)) for t in ts))
        self.entries, self.cameras, self.planning = [self.entries[0].copy() for _ in range(2)], [], []
        for (lo, hi), row in zip(windows, self.entries):
            first, end, n = ts[lo], ts[hi-1], hi-lo
            gaps = [ts[j]-ts[j-1] for j in range(lo + 1, hi)]
            full = end-first >= 4_499_999_000
            row.update(stamp_ns=end, samples=n, odometry_ns=end, full_history=full, routed_ready=full,
                       span_s=float(format((end-first)/1e9, ".9g")),
                       history_clock=dict(count=n, first_ns=first, last_ns=end, span_ns=end-first,
                                          min_gap_ns=min(gaps), max_gap_ns=max(gaps)))
            self.cameras.extend(f"{end},{i},100" for i in range(8))
            self.planning.append(f"meteor,{end}")
            if full:
                self.planning.append(f"candidate,{end}")

    def test_exact_duration_vs_display_rounding(self):
        for short_ns in (999, 1000, 1001):
            self.clock_trace(short_ns)
            self.assertEqual(self.entries[0]["span_s"], 4.499999)
            r = self.audit(require_history_clock=True)
            self.assertTrue(r["passed"])
            self.assertEqual(r["routed"]["complete_history"], 1 + (short_ns <= 1000))
            self.assertEqual(r["synchronization"]["retained_clock"]["max_gap_ns"], 500_000_000)
        with self.assertRaisesRegex(ValueError, "coverage flag"):
            self.audit()  # historical comparison still uses rounded span_s

    def test_internal_reset_not_span_alone(self):
        self.clock_trace(gap_extra_ns=1)
        self.assertTrue(self.audit()["passed"])  # same total span as the passing fixture
        with self.assertRaisesRegex(ValueError, "history_clock"):
            self.audit(require_history_clock=True)
        self.entries[0]["history_clock"].update(min_gap_ns=500_000_000, max_gap_ns=500_000_000)
        with self.assertRaisesRegex(ValueError, "history_clock"):
            self.audit(require_history_clock=True)

    def test_lagged_exposure_accepts_both_retained_suffixes(self):
        self.clock_trace()
        path = self.run_path / "ticks.jsonl"
        with path.open("a") as f:
            f.write("\n" + json.dumps(dict(sim=105.5, x=0., y=0., yaw=0., vx=0.)))
        self.assertTrue(self.audit(require_history_clock=True)["passed"])
        with path.open("a") as f:
            f.write("\n" + json.dumps(dict(sim=105.500000001, x=0., y=0., yaw=0., vx=0.)))
        row = self.entries[-1]
        row.update(samples=10, span_s=4.5)
        row["history_clock"].update(count=10, first_ns=100_500_000_000, span_ns=4_500_000_000)
        self.assertTrue(self.audit(require_history_clock=True)["passed"])

    def test_retained_front_cannot_move_backwards(self):
        self.clock_trace(windows=((1, 11), (1, 12)))
        self.assertTrue(self.audit(require_history_clock=True)["passed"])
        # Each window fits separately, but E=105 discarded t=100 before E=105.5 used it.
        self.clock_trace(windows=((1, 11), (0, 12)))
        self.assertTrue(self.audit()["passed"])
        with self.assertRaisesRegex(ValueError, "front moved backwards"):
            self.audit(require_history_clock=True)

    def test_duplicate_decoded_keys_strict_only(self):
        self.clock_trace()
        self.assertTrue(self.audit(require_history_clock=True)["passed"])
        for path, key, prefix in [
                (self.log, '"history_clock":', '"history_clock":null,'),
                (self.log, '"span_ns":', r'"span\u005fns":1,'),
                (self.run_path / "ticks.jsonl", '"sim":', '"sim":0,')]:
            original = path.read_text()
            path.write_text(original.replace(key, prefix + key, 1))
            self.assertTrue(history.audit(self.run_path, self.log)["passed"])
            with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
                history.audit(self.run_path, self.log, require_history_clock=True)
            path.write_text(original)

    def test_clock_opt_in_is_strict(self):
        with self.assertRaisesRegex(ValueError, "history_clock"):
            self.audit(require_history_clock=True)
        old = self.audit()
        self.assertNotIn("retained_clock", old["synchronization"])
        self.clock_trace()
        for name in self.entries[0]["history_clock"]:
            clock = self.entries[0]["history_clock"]
            clock[name] += 1
            with self.assertRaisesRegex(ValueError, "history_clock"):
                self.audit(require_history_clock=True)
            clock[name] -= 1
        self.entries[0]["history_clock"]["first_ns"] = True
        with self.assertRaisesRegex(ValueError, "history_clock"):
            self.audit(require_history_clock=True)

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
