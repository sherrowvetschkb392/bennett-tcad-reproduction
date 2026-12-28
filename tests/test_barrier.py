"""Offline checks for the paired barrier swaps and their archived results."""

import unittest

import numpy as np

from ws2.paper.probe_barrier import distance, variants
from ws2.paper.recheck import score
from tests.test_reproduction import IDS, metadata, read


class BarrierTests(unittest.TestCase):
    def test_swap_only_chi0(self):
        reference = np.arange(16, dtype=float).reshape(2, 8)
        predicted = reference + 1
        cases = variants(reference, predicted)
        for case, base, source in [
            ("barrier_only", reference, predicted),
            ("restored", predicted, reference),
        ]:
            np.testing.assert_equal(cases[case][:, 1], source[:, 1])
            np.testing.assert_equal(np.flatnonzero((cases[case] != base).any(0)), [1])
        np.testing.assert_equal(predicted - reference, np.ones_like(reference))

    def test_distance(self):
        x = np.array([[[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]]])
        y = x + [0.5, -1.0]
        np.testing.assert_allclose(distance(x, x, y) ** 2, 1 - score(x, y)[0])

    def test_archived_results(self):
        rows = read("barrier_swaps.csv")
        summary = metadata("barrier_summary.json")
        self.assertEqual([row["device"] for row in rows], IDS)
        self.assertEqual(summary["test_count"], len(rows))
        self.assertEqual(summary["new_sentaurus_runs"], 0)
        data = {
            k: np.array([float(r[k]) for r in rows]) for k in rows[0] if k != "device"
        }
        for k, v in data.items():
            self.assertTrue(np.isfinite(v).all())
            self.assertAlmostEqual(summary["TEST_25000"][k], v[0])
            self.assertAlmostEqual(summary["median"][k], np.median(v))
        delta = data["r2_restored"] - data["r2_predicted"]
        np.testing.assert_allclose(delta, data["delta_r2_restore"])
        np.testing.assert_allclose(
            1 - data["r2_reference"], data["reference_mismatch"] ** 2
        )
        self.assertEqual(summary["n_restore_improves_r2"], (delta > 0).sum())
        self.assertEqual(summary["n_restore_worsens_r2"], (delta < 0).sum())
        self.assertEqual(summary["n_restore_gain_above_0.001"], (delta > 0.001).sum())
        self.assertEqual(summary["n_restore_drop_above_0.001"], (delta < -0.001).sum())
        self.assertEqual(
            summary["n_reference_change_below_mismatch"],
            (data["change_on_reference"] < data["reference_mismatch"]).sum(),
        )

        for path, column, actual, tolerance in [
            ("scores.csv", "r2_25000", data["r2_reference"], 1e-5),
            ("inverse_scores.csv", "current_r2", data["r2_predicted"], 1e-5),
            (
                "inverse_scores.csv",
                "error_schottky_barrier",
                data["reference_meV"] - data["predicted_meV"],
                0.005,
            ),
        ]:
            existing = read(path)
            self.assertEqual([row["device"] for row in existing], IDS)
            np.testing.assert_allclose(
                actual, [float(r[column]) for r in existing], atol=tolerance, rtol=0
            )


if __name__ == "__main__":
    unittest.main()
