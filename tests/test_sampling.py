"""Sampling invariants and checks on the archived out-of-fold runs."""

import unittest

import numpy as np

from ws2.design.sampling import METHODS, N, augment_epoch, conflicts, design, encode, splits, stats
from ws2.design.sampling_audit import load_predictions, read
from ws2.design.sampling_correlation import correlate


class TestSampling(unittest.TestCase):
    def test_correlated_noise_controls(self):
        e = np.random.default_rng(9).normal(size=(1000, 16))
        np.testing.assert_array_equal(correlate(e, 0), e)
        common = correlate(e, 1)
        self.assertTrue((encode(common, "ratio")[:, 8:] == 0).all())
        rows = read("correlation.csv")
        self.assertEqual(len(rows), 48)
        self.assertEqual(
            len({(r["training"], r["encoding"], r["seed"], r["rho"]) for r in rows}), 48
        )

    def test_splits(self):
        covered = []
        for train, val, test in splits():
            self.assertEqual(len(train), 12500)
            np.testing.assert_array_equal(
                np.sort(np.r_[train, val, test]), np.arange(N)
            )
            covered.extend(test)
        np.testing.assert_array_equal(np.sort(covered), np.arange(N))

    def test_thresholds(self):
        x = np.array([[0, 0], [0.05, 0], [0, 0.050001], [0, 0]])
        phi = np.array([0, 110, 112, 100])
        self.assertEqual(list(zip(*conflicts(x, phi, [0, 1]))), [(0, 1)])

    def test_schedules(self):
        rng = np.random.default_rng(7)
        x = rng.normal(0, 0.02, (75, 64))
        phi = rng.uniform(10, 510, 75)
        for name in METHODS:
            cols = design(x, phi, name)
            self.assertEqual(len(cols), 16)
            self.assertTrue(np.all(np.diff(cols) > 0))
            np.testing.assert_array_equal(cols[[0, 7, 8, 15]], [0, 31, 32, 63])
            if name in ("paired", "uniform"):
                np.testing.assert_array_equal(cols[:8] + 32, cols[8:])
            if name != "uniform":
                # No conflicts must still produce a deterministic, valid schedule.
                self.assertEqual(len(set(design(x, phi * 0, name))), 16)

    def test_encodings_recover_raw_values(self):
        z = np.random.default_rng(42).normal(size=(100, 16))
        steps = encode(z, "step").reshape(100, 2, 8)
        np.testing.assert_allclose(steps.cumsum(2).reshape(100, 16), z, atol=1e-14)
        ratio = encode(z, "ratio")
        np.testing.assert_allclose(ratio[:, :8] + ratio[:, 8:], z[:, 8:], atol=1e-14)

    def test_noise_is_paired_before_encoding(self):
        z = np.zeros((120, 16))
        a = augment_epoch(z, np.arange(16), np.random.default_rng(123))
        b = augment_epoch(z, np.arange(8, 24), np.random.default_rng(123))
        np.testing.assert_array_equal(a[:, 8:], b[:, :8])
        self.assertEqual(np.count_nonzero(np.abs(a).sum(1)), 60)
        self.assertFalse(z.any())

    def test_validation_and_archived_rows(self):
        traces = read("validation.csv")
        self.assertEqual(len(traces), 90)
        for t in traces:
            best = min(float(t[f"mae_{k}"]) for k in range(5, 101, 5))
            self.assertEqual(best, float(t["mae_" + t["epoch"]]))
        table = load_predictions()
        totals = read("overall.csv")
        self.assertEqual(len(totals), 90)
        for row in totals:
            if row["case"] == "clean":
                k = "_".join(row[j] for j in ("design", "encoding", "seed"))
                for field, value in stats(table[k], table["phi_meV"]).items():
                    self.assertAlmostEqual(float(row[field]), value, delta=0.00002)
        extra = read("noise_overall.csv")
        self.assertEqual(len(extra), 24)
        for r in extra:
            (ref,) = [
                x
                for x in totals
                if all(x[k] == r[k] for k in ("design", "encoding", "case", "seed"))
            ]
            self.assertEqual(r["base_gt100"], ref["gt100"])
            self.assertEqual(r["base_median"], ref["median"])
            self.assertEqual(r["base_gt50"], ref["gt50"])


if __name__ == "__main__":
    unittest.main()
