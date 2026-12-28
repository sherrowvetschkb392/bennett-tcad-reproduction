"""Regression checks for WS2 response and coordinate experiments."""

import csv
import unittest

import numpy as np

from ws2.design.ratio_controls import MODES, OUT, matrix
from ws2.design.ratio_response import difference, select, share
from ws2.design.ratio_sites import select_gates
from ws2.design.ratio_stress import transform
from ws2.design.ratio_trends import fit_trends
from ws2.design.sampling import encode


def read(filename):
    with (OUT / filename).open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


class TestRatio(unittest.TestCase):
    def test_recoverable_inputs(self):
        x = np.random.default_rng(14).normal(size=(150, 16))
        x[:, 8:] += x[:, :8]
        for mode in MODES + ("swap_high", "ridge"):
            w = transform(x, mode)
            np.testing.assert_allclose((x @ w) @ np.linalg.inv(w), x, atol=1e-12)
        np.testing.assert_allclose(x @ matrix(x, "ratio"), encode(x, "ratio"))
        z = x @ matrix(x, "zca")
        np.testing.assert_allclose(np.cov(z.T, bias=True), np.eye(16), atol=1e-11)
        w = transform(x, "swap_high")
        b = transform(x, "ratio")
        np.testing.assert_allclose(w.T @ w, b.T @ b)
        self.assertFalse(np.array_equal(w, b))

    def test_difference_and_sign(self):
        theta = np.array(
            [
                [0.1, 0.5, 0.8, 0.8, 0.7, 0.2, 0.4, 0.5],
                [0, 0.5, 0.8, 0.8, 0.7, 0.2, 0.4, 0.5],
            ]
        )
        keep = select(theta, np.zeros(8), np.ones(8))
        self.assertEqual(keep.tolist(), [True, False])
        for j in range(8):
            full, half = difference(lambda t: t, theta[keep], np.full(8, 0.01), j)
            np.testing.assert_allclose(full, half, atol=1e-14)
            expect = np.eye(8)[[j]] * (0.01 if j != 1 else -0.01)
            np.testing.assert_allclose(full, expect, atol=1e-14)
        values = np.array([[[2.0, 2.0]], [[2.0, -2.0]], [[2.0, 0.0]]])
        np.testing.assert_allclose(share(values), [0, 1, 0.5])

    def test_linear_fit_and_schedules(self):
        rng = np.random.default_rng(2)
        p = rng.uniform(180, 380, (500, 8))
        x = rng.normal(size=(500, 64))
        x[:, 32:] = x[:, :32] + p[:, [1]] * np.arange(32)
        slope, se = fit_trends(p, x[:, 32:] - x[:, :32])
        np.testing.assert_allclose(slope[1], np.arange(32), atol=1e-11)
        self.assertLess(se.max(), 1e-10)
        plans = select_gates(p, x)
        np.testing.assert_array_equal(plans["top8"], np.arange(24, 32))
        np.testing.assert_array_equal(plans["stratified"], np.arange(3, 32, 4))

    def test_full_reference_and_directional_outputs(self):
        devices = read("response_devices.csv")
        self.assertEqual(len(devices), 1000)
        keep = [d for d in devices if int(d["included"])]
        self.assertEqual(len(keep), 863)
        summary = read("response_segments.csv")
        self.assertEqual(len(summary), 8 * 4 * 3)
        for row in summary:
            self.assertTrue(0 <= float(row["contrast_fraction"]) <= 1)
            if row["group"] == "all" and row["segment"] == "all":
                field = row["parameter"] + "_fraction"
                self.assertAlmostEqual(
                    np.median([float(d[field]) for d in keep]),
                    float(row["contrast_fraction"]),
                )

    def test_repeated_baselines(self):
        actual = read("site_seeds.csv")
        reference = read("stress_seeds.csv")
        self.assertEqual(len(actual), 72)
        self.assertEqual(len(reference), 84)
        for row in actual:
            if row["group"] == "all" and row["schedule"] == "uniform":
                (ref,) = [
                    r
                    for r in reference
                    if r["mode"] == "ratio"
                    and all(r[k] == row[k] for k in ("seed", "case", "augmented"))
                ]
                for key in ("median", "gt50", "gt100", "p95", "mae"):
                    self.assertEqual(row[key], ref[key])
        self.assertEqual(len(read("control_folds.csv")), 126)
        self.assertEqual(len(read("tcad_trends.csv")), 2 * 4 * 32 * 8)


if __name__ == "__main__":
    unittest.main()
