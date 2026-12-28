"""Tests of fixed acquisition, censoring and feature-level diagnostics."""

import csv
import unittest
from unittest.mock import patch

import numpy as np

from ws2.replay.adaptive_meter import measure
from ws2.measurement.readout import FIRST, LOG_F, MORE, OUT, PANEL
from ws2.measurement.readout_fit import fill_values
from ws2.replay.readout_meter import (
    DEST,
    METHODS,
    compare,
    feature_controls,
    load_pair,
    paired_fill,
)
from ws2.measurement.readout_recovery import flags, recover


class TestRecovery(unittest.TestCase):
    def test_conditional_means_and_empty_column(self):
        logs = LOG_F + np.array([[-1, 1, 0], [0.2, 2, 0.5], [1, 2, 0.6]])
        fill = fill_values(logs, LOG_F + 0.5)
        np.testing.assert_allclose(fill, LOG_F + np.array([0.1, 0.5, 0.25]))

    def test_which_features_move(self):
        # Both clipped, only low clipped, only high clipped, neither clipped.
        obs = np.array([[1.0, 1.0, 3.0, 4.0, 1.0, 5.0, 1.0, 5.0]])
        np.testing.assert_array_equal(
            paired_fill(obs, 1.0, 0.0), [[0, 1, 3, 4, 0, 5, 1, 5]]
        )
        z = feature_controls(obs, 1.0, 0.0)
        np.testing.assert_array_equal(z["only_L"], [[0, 0, 3, 4, 0, 4, -2, 1]])
        np.testing.assert_array_equal(z["only_R"], [[0, 1, 3, 4, 0, 5, -3, 1]])

    def test_no_unrequested_hits(self):
        obs = np.ones((3, 16))
        obs[:, MORE[0]] = 0
        obs[2, MORE[4]] = 0
        groups = flags(obs, np.array([False, True, True]), 0)
        for i, name in enumerate(("no_hit", "one_sided", "both_only")):
            np.testing.assert_array_equal(np.flatnonzero(groups[name]), [i])

    def test_one_device_matches_batch_and_legacy_requests(self):
        for level in (2, 5):
            with np.load(DEST / "examples.npz", allow_pickle=False) as f:
                np.testing.assert_array_equal(f["columns"], PANEL)
                obs, fold = f[f"level_{level}"], f["fold"]
            models = [load_pair(level, i) for i in range(3)]
            parts = [(None, None, None, fold == i) for i in range(3)]
            with patch("ws2.measurement.readout.partitions", return_value=parts):
                batch, up, _ = recover(obs, models)
                # Unrequested readings must not affect the estimators, either.
                other = obs.copy()
                other[np.ix_(~up, MORE)] = np.log10(level * 5e-11)
                check, up2, _ = recover(other, models)
            self.assertTrue(up.any() and not up.all())
            np.testing.assert_array_equal(up, up2)
            for key in METHODS:
                np.testing.assert_array_equal(batch[key], check[key])
            for i, row in enumerate(obs):
                old, new = models[fold[i]]
                requested = []

                def read(ids, requested=requested, row=row):
                    requested.extend(ids)
                    return row[np.searchsorted(PANEL, ids)]

                n, pred = compare(old, new, read)
                expected = np.r_[FIRST, MORE] if up[i] else FIRST
                np.testing.assert_array_equal(requested, PANEL[expected])
                self.assertEqual(n, len(expected))
                legacy = measure(
                    old, lambda ids, row=row: row[np.searchsorted(PANEL, ids)]
                )
                self.assertEqual(n, legacy["readings"])
                self.assertAlmostEqual(pred["direct"], legacy["final_meV"], places=8)
                for key in METHODS:
                    self.assertAlmostEqual(pred[key], batch[key][i], places=8)
                hit = np.any(row[expected] == new["limit"])
                self.assertEqual(pred["if_hit"], pred["refit" if hit else "direct"])

    def test_same_readings_and_exhaustive_partitions(self):
        with (OUT / "recovery.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        table = {(r["case"], r["draw"], r["group"], r["method"]): r for r in rows}
        self.assertEqual(len(rows), len(table))
        self.assertEqual(len(table), 3 * 4 * 12 * len(METHODS))
        for (case, draw, group, method), r in table.items():
            direct = table[case, draw, group, "direct"]
            self.assertEqual(r["readings"], direct["readings"])
            self.assertEqual(
                int(r["gt100"]),
                int(direct["gt100"]) - int(r["corrected"]) + int(r["new"]),
            )
            if group != "all":
                continue
            for groups in [
                ("no_hit", "both_only", "one_sided"),
                ("at_floor", "above_floor"),
                ("stopped", "upgraded"),
                ("fold_0", "fold_1", "fold_2"),
            ]:
                for k in ("n", "readings", "gt50", "gt100", "corrected", "new"):
                    self.assertEqual(
                        int(r[k]),
                        sum(int(table[case, draw, g, method][k]) for g in groups),
                    )


if __name__ == "__main__":
    unittest.main()
