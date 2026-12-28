"""Readout timing, noise, information boundaries and archived replay."""

import csv
import unittest
from unittest.mock import patch

import numpy as np

from ws2.measurement import readout as r


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class TestReadout(unittest.TestCase):
    def test_order_and_elapsed_time(self):
        for paired, channels in (
            (False, [0, 9, 22, 31, 32, 41, 54, 63, 33, 35, 38, 47, 1, 3, 6, 15]),
            (True, [0, 32, 41, 9, 22, 54, 63, 31, 1, 33, 35, 3, 6, 38, 47, 15]),
        ):
            seq = r.order(paired)
            np.testing.assert_array_equal(r.PANEL[seq], channels)
            changes = np.r_[0, np.diff(np.array(channels) // 32) != 0]
            np.testing.assert_array_equal(r.switches(seq), changes)
            for delay in (0, 1, 4):
                time = np.arange(16) + delay * changes.cumsum()
                # Basis innovations give the exact covariance without Monte Carlo.
                basis = r.drift(np.eye(16), paired, delay)[:, seq]
                expected = 0.9 ** np.abs(np.subtract.outer(time, time))
                np.testing.assert_allclose(basis.T @ basis, expected, atol=1e-14)

    def test_reporting_limit_and_linear_addition(self):
        logs = r.LOG_F + np.log10([[0.5, 1, 2, 4]])
        noise = (np.log10([[4, 0.5, 1, 2]]), None, np.array([[-5, 0, 1, 2]]))
        iid, _ = r.observe(logs, r.Condition("iid"), noise)
        np.testing.assert_allclose(iid, r.LOG_F + np.log10([[2, 1, 2, 8]]))
        case = r.Condition("mixed", additive=0.5, floor=2)
        obs, bad = r.observe(logs, case, noise)
        np.testing.assert_allclose(obs, r.LOG_F + np.log10([[2, 2, 2.5, 9]]))
        np.testing.assert_array_equal(bad, [[True, False, False, False]])

    def test_common_gain_and_previous_protocol(self):
        noise = r.sources(1222, 3)
        logs = np.full((3, 16), r.LOG_F + 2)
        common, _ = r.observe(logs, r.Condition("common", "common"), noise)
        np.testing.assert_allclose(common, logs + 0.01 * noise[1][:, :1])
        ar, _ = r.observe(logs, r.Condition("pair", "ar", True, 4), noise)
        drift = r.drift(noise[1], True, 4)
        expected = logs + np.sqrt(0.2) * noise[0] + 0.01 * np.sqrt(0.8) * drift
        np.testing.assert_allclose(ar, expected)
        logs[:, :8] -= 3
        old, _ = r.observe(logs, r.Condition("previous", "previous"), noise)
        iid = np.random.default_rng(1222).normal(0, 0.01, (3, 64))
        np.testing.assert_array_equal(old, np.maximum(logs, r.LOG_F) + iid[:, r.PANEL])

    def test_extra_readings_cannot_change_decision(self):
        models = r.load_models()
        with np.load(r.MODELS / "examples.npz") as f:
            obs, folds = f["readings"], f["fold"]
        parts = [(None, None, None, folds == i) for i in range(3)]
        with patch.object(r, "partitions", return_value=parts):
            before, full, up, fold = r.predict(obs, models)
            obs[:, r.MORE] += 1
            other, changed, up2, _ = r.predict(obs, models)
        np.testing.assert_array_equal(fold, folds)
        np.testing.assert_array_equal(before, other)
        np.testing.assert_array_equal(up, up2)
        self.assertFalse(np.allclose(full, changed))

    def test_only_chosen_readings_and_foldwise_random_control(self):
        logs = np.full((6, 16), r.LOG_F + 1)
        logs[0, r.FIRST[0]] = r.LOG_F
        negative = np.zeros_like(logs, bool)
        negative[:, r.MORE] = True
        obs = np.where(negative, r.LOG_F, logs)
        truth = np.full(6, 200.0)
        start = truth + [101, 101, 101, 100, 0, 0]
        up = np.array([False, False, True, False, True, True])
        pred = start, truth, up, np.repeat(np.arange(3), 2)
        with patch.object(r, "predict", return_value=pred):
            _, d, _, bad = r.summarize(
                r.Condition("sample"), 0, logs, truth, obs, negative, None
            )
        self.assertEqual(d["negative_or_zero_readings"], 24)
        self.assertEqual(d["at_limit_readings"], 25)
        # Fold quotas 0/2, 1/2 and 2/2 leave 2, 0.5 and 0 expected errors.
        self.assertEqual(d["random_expected_gt100"], 2.5)
        np.testing.assert_array_equal(np.flatnonzero(bad), [0, 1])

    def test_archived_counts_and_contrasts(self):
        table = rows(r.OUT / "conditions.csv")
        data = {(x["case"], x["draw"], x["group"], x["policy"]): x for x in table}
        diag = rows(r.OUT / "decisions.csv")
        self.assertEqual(len(data), len(table))
        self.assertEqual(len(data), 12 * len(r.CASES) * len(r.DRAWS))
        self.assertEqual(len(diag), len(r.CASES) * len(r.DRAWS))
        paired = {c.name for c in r.CASES if c.paired}
        old = rows(r.ref.OUT / "adaptive/individual.csv")
        for d in diag:
            case, draw = d["case"], d["draw"]
            start = data[case, draw, "all", "start"]
            final = data[case, draw, "all", "adaptive"]
            n = r.N + int(d["upgraded"])
            self.assertEqual(int(final["readings"]), 8 * n)
            self.assertEqual(int(final["changes"]), (4 if case in paired else 1) * n)
            bad = int(final["gt100"])
            self.assertEqual(
                bad, int(start["gt100"]) - int(d["rescued"]) + int(d["introduced"])
            )
            self.assertEqual(
                bad, sum(int(d[k]) for k in ("missed", "persistent", "introduced"))
            )
            groups = [
                data[case, draw, g, "adaptive"] for g in ("at_floor", "above_floor")
            ]
            self.assertEqual(int(groups[0]["n"]), 10651)
            for key in ("n", "readings", "gt50", "gt100"):
                self.assertEqual(int(final[key]), sum(int(x[key]) for x in groups))
                if case == "previous":
                    self.assertEqual(
                        int(final[key]),
                        sum(int(x[key]) for x in old if x["draw"] == draw),
                    )
        contrasts = rows(r.OUT / "contrasts.csv")
        self.assertEqual(len(contrasts), 9 * len(r.DRAWS))
        for c in contrasts:
            before, after = (
                data[c[k], c["draw"], "all", "adaptive"] for k in ("before", "after")
            )
            self.assertEqual(int(c["net"]), int(c["new"]) - int(c["corrected"]))
            self.assertEqual(int(c["net"]), int(after["gt100"]) - int(before["gt100"]))


if __name__ == "__main__":
    unittest.main()
