"""Checks of saved populations, paired differences, and fixed-budget comparisons."""

import unittest

import numpy as np

from ws2.measurement.interval import segments
from ws2.measurement.repeat import simulate
from ws2.measurement.repeat_audit import comparison, rows


class TestRepeatAudit(unittest.TestCase):
    def test_costs_and_triples(self):
        observed = list(comparison())
        self.assertEqual(len(observed), 12)
        self.assertEqual(
            observed,
            [
                {k: type(expected[k])(v) for k, v in saved.items()}
                for expected, saved in zip(observed, rows("comparison"))
            ],
        )
        for r in observed:
            self.assertLessEqual(r["mean_of_per_draw_minima"], r["best_fixed_mean"])
            self.assertLessEqual(r["best_fixed_mean"], r["fixed"])

    def test_noise_pairing(self):
        logs = np.ones((2, 16))
        old = np.full_like(logs, 0.03)
        fresh = np.full_like(logs, -0.01)
        for rho, delta in [(0.0, -0.01), (0.8, 0.018), (1.0, 0.03)]:
            np.testing.assert_allclose(simulate(logs, old, fresh, rho), logs + delta)

    def test_device_table_reproduces_thresholds(self):
        devices = rows("devices")
        self.assertEqual([int(r["id"]) for r in devices], list(range(25000)))
        phi = np.array([float(r["phi"]) for r in devices])
        masks = segments(phi)
        values = {
            key: np.array([float(r[key]) for r in devices])
            for key in (
                "direct",
                "refit",
                "only_L",
                "f_same",
                "restore_L",
                "restore_R",
                "f_own",
            )
        }
        for row in rows("summary"):
            if row["draw"] != "0" or row["group"] not in masks:
                continue
            m = masks[row["group"]]
            e = (values[row["method"]] - phi)[m]
            self.assertEqual(int(row["n"]), len(e))
            self.assertEqual(int(row["under100"]), int((e < -100).sum()))
            self.assertEqual(int(row["over100"]), int((e > 100).sum()))
            for t in (50, 75, 100, 125, 150):
                self.assertEqual(int(row[f"gt{t}"]), int((abs(e) > t).sum()))
        for row in rows("changes"):
            self.assertEqual(
                int(row["after"]),
                int(row["before"]) + int(row["new"]) - int(row["corrected"]),
            )
            self.assertEqual(int(row["after"]), int(row["both"]) + int(row["new"]))


if __name__ == "__main__":
    unittest.main()
