"""Numerical checks for gate selection and held-out reporting."""

import unittest

import numpy as np

from ws2.design.increment import (
    METHODS,
    compare_prior,
    covariances,
    linear_predictions,
    order,
    pair_cols,
    ratio_map,
    score,
)
from tests.test_ratio import read


class TestIncrement(unittest.TestCase):
    def test_score_equals_drop_in_mean_squared_error(self):
        rng = np.random.default_rng(123)
        x = rng.normal(size=(400, 64))
        y = x[:, 4] - 2 * x[:, 37] + rng.normal(size=len(x))
        cov, cross = covariances(x, y)
        gates = [0, 4, 5, 29]
        z = x[:, pair_cols(gates)]
        idx = np.arange(len(z))
        for sigma in (0, 0.01, 0.45):
            pred = linear_predictions(z, y, idx, idx, 0, sigma)
            centered = z - z.mean(axis=0)
            beta = np.linalg.lstsq(
                np.vstack((centered, np.eye(8) * sigma * np.sqrt(len(x)))),
                np.r_[y - y.mean(), np.zeros(8)],
                rcond=None,
            )[0]
            np.testing.assert_allclose(pred, centered @ beta + y.mean(), atol=1e-12)
            reduction = y.var() - np.mean((y - pred) ** 2) - sigma**2 * (beta @ beta)
            self.assertAlmostEqual(score(cov, cross, gates, sigma), reduction)

    def test_duplicate_information(self):
        # Gates 0 and 1 proxy the same signal. Gate 2 adds an independent one.
        cov = np.eye(64)
        cov[0, 1] = cov[1, 0] = 0.99
        c = np.zeros(64)
        c[:3] = [0.7, 0.69, 0.4]
        self.assertEqual(order(cov, c, "marginal", 2).tolist(), [0, 1])
        for method in ("increment", "noise_increment"):
            self.assertEqual(order(cov, c, method, 2).tolist(), [0, 2])
        for method in METHODS:
            gates = order(cov, c, method, 8)
            self.assertEqual(len(set(gates)), 8)
            self.assertTrue(((gates >= 0) & (gates < 32)).all())

    def test_same_ratio_at_both_budgets(self):
        rng = np.random.default_rng(13)
        for k in (4, 8):
            z = rng.normal(size=(50, 2 * k))
            encoded = z @ ratio_map(k)
            np.testing.assert_allclose(encoded[:, :k], z[:, :k])
            np.testing.assert_allclose(encoded[:, k:], z[:, k:] - z[:, :k])

    def test_published_shapes_and_reference(self):
        plans = read("increment_plans.csv")
        self.assertEqual(len(plans), 24)
        for row in plans:
            k = int(row["k"])
            gates = [float(v) for v in row["sorted_V"].split()]
            self.assertEqual(len(gates), k)
            self.assertEqual(gates, sorted(set(gates)))
            self.assertTrue(0 < float(row["expected_train_r2_nominal"]) < 1)
        rows = read("increment_seeds.csv")
        self.assertEqual(len(rows), 256)
        for row in rows:
            row["k"] = int(row["k"])
            for f in ("median", "gt50", "gt100", "p95", "mae"):
                row[f] = float(row[f])
        compare_prior(rows)
        self.assertEqual(len(read("increment_folds.csv")), 288)

    def test_rechecks(self):
        rows = read("increment_draws.csv")
        self.assertEqual(len(rows), 132)
        seed_rows = read("increment_seeds.csv")
        groups = {}
        for r in rows:
            key = (r["method"], r["k"], r["seed"])
            groups.setdefault(key, set()).add(int(r["draw"]))
            if r["draw"] == "0":
                (ref,) = [
                    t
                    for t in seed_rows
                    if t["estimator"] == "MLP"
                    and t["test"] == "nominal"
                    and t["augmented"] == "1"
                    and t["group"] == "all"
                    and (t["method"], t["k"], t["seed"]) == key
                ]
                for field in ("median", "mae", "p95", "gt50", "gt100"):
                    self.assertEqual(r[field], ref[field])
        self.assertEqual(len(groups), 12)
        for draws in groups.values():
            self.assertEqual(draws, set(range(11)))


if __name__ == "__main__":
    unittest.main()
