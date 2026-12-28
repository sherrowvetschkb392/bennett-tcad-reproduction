"""Offline consistency checks for the primary comparison and portable model."""

import hashlib
import unittest

import numpy as np

from ws2.width.compact import MODEL, features, load_model, parse_sweep, predict
from ws2.paper.compare_inverse import read_run
from ws2.width.compare_width import audit_design, reference_barriers
from ws2.paper.score_inverse import DEST, NARROW, RUNS, read_predictions
from ws2.paper.sensitivity import THRESHOLD
from tests.test_reproduction import metadata, read


class WidthTests(unittest.TestCase):
    def test_schedule_and_outputs(self):
        audit_design()
        for stage in RUNS:
            scores = read_run(stage, NARROW)
            params = read_predictions(NARROW / stage)
            self.assertEqual(params.shape, (1000, 8))
            self.assertTrue(np.all(np.abs(params) <= 1))
            table = metadata(NARROW / stage / "summary.json")
            r2 = scores["current_r2"]
            self.assertAlmostEqual(np.median(r2), table["current_r2"]["median"])
            self.assertAlmostEqual(
                np.quantile(r2, 0.05), table["current_r2"]["p05_linear"]
            )
            self.assertEqual((r2 < 0.95).sum(), table["current_r2"]["n_below_0.95"])
            for row in read(NARROW / stage / "parameters.csv"):
                err = scores["error_" + row["parameter"]]
                self.assertAlmostEqual(
                    np.median(abs(err)), float(row["observed_medae"])
                )
            if stage != "synthetic":
                train = metadata(NARROW / stage / "training.json")
                self.assertLess(train["max_abs_keras_numpy"], 2e-5)
                expected = [
                    (phase, cycle, i + 1)
                    for phase, lengths in train["epochs"].items()
                    for cycle, n in enumerate(lengths, 1)
                    for i in range(n)
                ]
                self.assertEqual(
                    expected,
                    [
                        (r["phase"], int(r["cycle"]), int(r["epoch"]))
                        for r in read(NARROW / stage / "epochs.csv")
                    ],
                )

    def test_paired_values(self):
        rows = read(NARROW / "width_comparison.csv")
        self.assertEqual(len(rows), 45)
        results = {
            (stage, root): read_run(stage, root)
            for stage in RUNS
            for root in (DEST, NARROW)
        }
        low = reference_barriers() < THRESHOLD
        masks = {"below_2kBT": low, "rest": ~low, "all": np.ones_like(low)}
        for row in rows:
            mask, stage = masks[row["group"]], row["stage"]
            self.assertEqual(mask.sum(), int(row["n"]))
            key = row["metric"].removeprefix("abs_")
            a, b = (results[(stage, root)][key][mask] for root in (DEST, NARROW))
            if key.startswith("error_"):
                a, b = abs(a), abs(b)
                better = b < a
            else:
                better = b > a
            q = float(row["q"])
            left, right = np.quantile(a, q), np.quantile(b, q)
            self.assertAlmostEqual(left, float(row["w2048"]))
            self.assertAlmostEqual(right, float(row["w176"]))
            self.assertAlmostEqual(right - left, float(row["delta"]))
            self.assertEqual(better.sum(), int(row["n_narrow_better"]))
            self.assertLessEqual(float(row["ci_low"]), float(row["ci_high"]))

    def test_criteria(self):
        decision = metadata(NARROW / "decision.json")
        rows = [r for r in read(NARROW / "width_comparison.csv") if r["passes"]]
        self.assertEqual(len(rows), 9)
        for r in rows:
            self.assertEqual((r["stage"], r["group"]), ("augmented", "all"))
            if r["metric"] == "current_r2":
                self.assertEqual(float(r["q"]), 0.05)
                passed = float(r["delta"]) >= -0.005
            else:
                self.assertEqual(float(r["q"]), 0.50)
                passed = float(r["w176"]) / float(r["w2048"]) <= 1.1
            self.assertEqual(r["passes"], str(passed))
            self.assertEqual(decision["criteria"][r["metric"]], passed)
        self.assertEqual(all(decision["criteria"].values()), decision["candidate"])
        wide, narrow = [read_run("augmented", d) for d in (DEST, NARROW)]
        better = narrow["current_r2"] > wide["current_r2"]
        worse = abs(narrow["error_schottky_barrier"]) > abs(
            wide["error_schottky_barrier"]
        )
        self.assertEqual(
            decision["diagnostic_only"]["n_current_improved"], better.sum()
        )
        self.assertEqual(
            decision["diagnostic_only"]["n_current_improved_barrier_worse"],
            np.count_nonzero(worse & better),
        )


class CompactTests(unittest.TestCase):
    def test_portable_artifact(self):
        info = metadata(NARROW / "compact.json")
        self.assertEqual(hashlib.sha256(MODEL.read_bytes()).hexdigest(), info["sha256"])
        self.assertEqual(info["n_parameters"], 78152)
        self.assertEqual(info["n_test"], 1000)
        self.assertLess(info["max_abs_single_vs_keras"], 2e-5)
        self.assertLess(info["max_abs_batch_vs_keras"], 2e-5)
        single = b"Vgs,Id\n-6,1e-10\n50,1e-6\n"
        reverse = b"Vgs,Id\n50,1e-6\n-6,1e-10\n"
        x = features(single, reverse)
        np.testing.assert_allclose(x[:, :2], x[:, 2:4])
        p, phys, _ = predict(x[None], load_model())
        self.assertTrue(np.all(abs(p) <= 1))
        self.assertEqual(phys.shape, (1, 8))
        self.assertTrue(np.isfinite(phys).all())

    def test_no_extrapolation_or_duplicate_voltage(self):
        for raw in (
            b"0,1\n5,2",
            b"-6,1\n0,2\n0,3\n50,4",
            b"-6,nan\n50,2",
            b"-6,1\n50,2\n0,1",
        ):
            with self.assertRaises(ValueError):
                parse_sweep(b"x,y\n" + raw)


if __name__ == "__main__":
    unittest.main()
