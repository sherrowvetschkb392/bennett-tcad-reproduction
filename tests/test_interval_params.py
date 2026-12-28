"""Matched ranks use same-stratum controls without reweighting cases."""

import unittest

import numpy as np

from ws2.measurement.interval_params import associations


class TestIntervalParams(unittest.TestCase):
    def setUp(self):
        self.phi = np.array([170, 171, 179, 179, 390, 400, 169, 401, 179, 178])
        self.up = np.arange(len(self.phi)) == 8
        self.x = np.ones((len(self.phi), 8))
        self.x[:, 0] = [2, 2, 4, 3, 3, 4, 2, 1, 0, 6]
        self.preds = {
            "direct": self.phi + [100, 0, 0, 0, 0, 0, 0, 0, 0, 101],
            "only_L": self.phi + [101, 0, -100, 0, 0, -110, 130, 130, 0, 101],
            "refit": self.phi,
        }

    def test_ties_eligibility_endpoints_and_case_weight(self):
        rows = associations(self.x, self.phi, self.up, self.preds, 1)
        data = {(r["method"], r["stratum"], r["parameter"]): r for r in rows}
        self.assertNotIn("chi0", {r["parameter"] for r in rows})
        a = data["only_L", "all", "mobility"]
        self.assertEqual((a["new"], a["controls"], a["matched_new"]), (2, 4, 2))
        # 170: one tie out of three controls. 400: larger than the sole control.
        self.assertAlmostEqual(a["mean_percentile"], (100 / 6 + 100) / 2, places=4)
        self.assertEqual(data["only_L", "170/8", "DOSpeak"]["mean_percentile"], 50)
        self.assertIsNone(data["refit", "all", "mobility"]["median_percentile"])

    def test_unmatched_cases_and_hit_partition(self):
        hit = self.phi == 400
        rows = associations(
            self.x, self.phi, self.up, self.preds, 2, {"one_sided": hit, "no_hit": ~hit}
        )
        data = {
            r["stratum"]: r
            for r in rows
            if r["method"] == "only_L"
            and r["match"] == "phi_up_hit"
            and r["parameter"] == "mobility"
        }
        self.assertEqual(data["all"]["unmatched_new"], 1)
        self.assertAlmostEqual(data["all"]["mean_percentile"], 100 / 6, places=4)
        self.assertIsNone(data["390/8/one_sided"]["mean_percentile"])
        with self.assertRaises(ValueError):
            associations(self.x, self.phi, self.up, self.preds, 0, {"one_sided": hit})


if __name__ == "__main__":
    unittest.main()
