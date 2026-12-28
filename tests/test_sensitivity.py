"""Check barrier units, central differencing, shared boundaries and exports."""

import unittest

import numpy as np

from ws2.paper.sensitivity import PHI, STEPS_MEV, THRESHOLD, classify, sensitivity, shift
from tests.test_reproduction import IDS, metadata, read


class SensitivityTests(unittest.TestCase):
    def test_linear_response(self):
        raw = np.array([[2.0, 4.75, 7.0]])
        np.testing.assert_allclose(shift(raw, 5.0), [[2.0, 4.745, 7.0]])
        truth = np.array([[[-2.0, -1.0], [2.0, 1.0]]])

        def linear(p):
            phi = (5000 - 1000 * p[:, PHI])[:, None, None]
            return truth * phi * 0.003

        for h in STEPS_MEV:
            np.testing.assert_allclose(sensitivity(linear, raw, truth, h), [0.003])

    def test_boundary(self):
        raw = np.array([[1.0, chi] for chi in [4.996, 4.995, 4.947, 4.505, 4.504, 4.8]])
        raw[-1, 0] = -1
        self.assertAlmostEqual(THRESHOLD, 51.704, places=3)
        groups = classify(raw, np.array([0.0, 4.5]), np.array([2.0, 5.0]))
        self.assertEqual(
            groups.tolist(),
            [
                "low_boundary",
                "below_2kBT",
                "at_or_above_2kBT",
                "at_or_above_2kBT",
                "high_boundary",
                "outside_at_center",
            ],
        )

    def test_export(self):
        rows = read("sensitivity.csv")
        report = metadata("sensitivity.json")
        self.assertEqual([r["device"] for r in rows], IDS)
        self.assertEqual(report["test_count"], len(IDS))
        self.assertEqual(report["new_sentaurus_runs"], 0)
        self.assertEqual(
            report["included"] + sum(report["exclusions"].values()), len(IDS)
        )
        lo, hi = report["training_barrier_range_meV"]
        outside = {row["device"] for row in rows if row["outside_at_center_keys"]}
        for v in metadata("audit.json")["test_set_extrema"].values():
            self.assertIn(v["device"], outside)
        self.assertEqual(
            sum(row["outside_at_center_keys"] == "DOSpeak" for row in rows), 14
        )
        self.assertEqual(
            sum(row["outside_at_center_keys"] == "DonorEmid" for row in rows), 1
        )
        names = ("s_h5_per_meV", "s_h2p5_per_meV")
        for row, prior in zip(rows, read("barrier_swaps.csv")):
            phi = float(row["reference_meV"])
            self.assertEqual(row["device"], prior["device"])
            self.assertAlmostEqual(phi, float(prior["reference_meV"]))
            if row["device"] in outside:
                label = "outside_at_center"
            elif phi < lo + 5:
                label = "low_boundary"
            elif phi > hi - 5:
                label = "high_boundary"
            else:
                label = "below_2kBT" if phi < THRESHOLD else "at_or_above_2kBT"
            self.assertEqual(row["group"], label)
            for name in names:
                self.assertEqual(row[name] == "", label in report["exclusions"])
        for label, count in report["exclusions"].items():
            self.assertEqual(sum(r["group"] == label for r in rows), count)
        for label, stats in report["groups"].items():
            data = [r for r in rows if r["group"] == label]
            self.assertEqual(len(data), stats["n"])
            full, half = [np.array([float(r[k]) for r in data]) for k in names]
            self.assertAlmostEqual(
                stats["median_abs_relative_change"], np.median(abs(half / full - 1))
            )
            for name, vals in zip(names, (full, half)):
                self.assertTrue(np.isfinite(vals).all() and (vals > 0).all())
                np.testing.assert_allclose(
                    np.percentile(vals, [25, 50, 75]),
                    [stats[name][k] for k in ("p25", "median", "p75")],
                )


if __name__ == "__main__":
    unittest.main()
