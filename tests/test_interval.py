"""Feature restoration, fixed acquisition and signed error transitions."""

import unittest

import numpy as np

from ws2.measurement import interval as iv
from ws2.replay.adaptive_meter import estimate
from ws2.measurement.readout import MORE
from ws2.replay.readout_meter import load_pair


def prediction(model, panel, low, ratio):
    # Reconstruct a raw two-bias panel in units of F, independently of features().
    logs = iv.LOG_F + np.log10(np.r_[low, low * ratio])
    return estimate(model, panel, logs[None, :]).mean()


class TestInterval(unittest.TestCase):
    def test_restore_features_and_undo_each_gate(self):
        low = np.array([2, 3, 7, 10, 1.5, 9, 6, 2])
        high = np.array([1, 10, 4, 7, 10, 8, 6, 1])
        lo = np.tile(iv.LOG_F + np.log10(np.r_[low, high]), (2, 1))
        hi = np.maximum(lo, iv.LIMIT)
        up, fold = np.array([False, True]), np.array([1, 0])
        models = [load_pair(5, i) for i in range(2)]
        pred, undo = iv.evaluate(hi, lo, up, fold, models)
        for i, panel, pos in [
            (0, "start", np.array([0, 4, 6, 7])),
            (1, "B", np.arange(8)),
        ]:
            old, new = models[fold[i]]
            l1, r1 = low[pos], high[pos] / low[pos]
            l5 = np.maximum(l1, 5)
            r5 = np.maximum(high[pos], 5) / l5
            filled = np.where(l1 <= 5, 1, l1)
            expected = {
                "direct": prediction(old, panel, l5, r5),
                "refit": prediction(new, panel, l5, r5),
                "only_L": prediction(old, panel, filled, r5),
                "f_same": prediction(old, panel, l1, r1),
                "restore_L": prediction(old, panel, l1, r5),
                "restore_R": prediction(old, panel, l5, r1),
            }
            for key, value in expected.items():
                self.assertAlmostEqual(pred[key][i], value, places=8)
            for j in range(8):
                partial = np.where(pos == j, l5, filled)
                self.assertAlmostEqual(
                    undo[i, j], prediction(old, panel, partial, r5), places=8
                )

        # Hiding all optional measurements on the stopped row must have no effect.
        hi[0, MORE] = lo[0, MORE] = np.nan
        again, other = iv.evaluate(hi, lo, up, fold, models)
        for key in pred:
            np.testing.assert_array_equal(again[key], pred[key])
        np.testing.assert_array_equal(other, undo)

    def test_interval_boundaries_partition_the_middle(self):
        phi = np.array(
            [159, 160, 169, 170, 180, 200, 250, 300, 350, 390, 400, 401, 410, 411]
        )
        groups = iv.segments(phi)
        for key, bounds in [
            ("mid", (170, 400)),
            ("160to390", (160, 390)),
            ("180to410", (180, 410)),
        ]:
            np.testing.assert_array_equal(
                groups[key], (phi >= bounds[0]) & (phi <= bounds[1])
            )
        np.testing.assert_array_equal(groups["low"], phi < 170)
        np.testing.assert_array_equal(groups["high"], phi > 400)
        bins = ["170to200", "200to250", "250to300", "300to350", "350to400"]
        np.testing.assert_array_equal(
            np.sum([groups[k] for k in bins], axis=0), groups["mid"]
        )
        self.assertEqual([phi[groups[k]][0] for k in bins], [170, 200, 250, 300, 350])

    def test_strict_threshold_and_direction(self):
        phi = np.full(6, 200.0)
        base = phi + [100, -80, 101, -101, 0, 0]
        method = phi + [-125, 105, -100, 150, 75, -75]
        same = phi + [100, 101, 103, -115, 0, 0]
        delta = iv.transition(base, method, same, phi)
        self.assertEqual(
            [delta[k] for k in ("before", "after", "both", "corrected")], [2, 3, 1, 1]
        )
        self.assertEqual(
            [delta[k] for k in ("new", "new_under", "new_also_bad_F")], [2, 1, 1]
        )
        self.assertEqual((delta["new_base_bias"], delta["new_mean_shift"]), (10, -20))
        self.assertEqual(iv.transition(base, base, same, phi)["new_mean_shift"], "")
        row = iv.summary(method, phi)
        self.assertEqual(
            [row[k] for k in ("under100", "over100", "gt75", "gt125", "gt150")],
            [1, 2, 4, 1, 0],
        )

    def test_gate_counts_exclude_unread_and_outside_rows(self):
        phi = np.array([170.0, 200.0, 400.0, 300.0, 160.0, 450.0])
        up = np.arange(len(phi)) != 0
        hi = np.full((len(phi), 16), iv.LIMIT + 1)
        hi[:, 1] = iv.LIMIT  # Optional gate, not acquired by device zero.
        hi[1, 9] = iv.LIMIT  # Both sides clipped.
        hi[0, 4] = iv.LIMIT  # Initial gate.
        pred = {
            "direct": phi + [0, -100, 101, 0, 120, 0],
            "only_L": phi + [-101, 101, -120, 0, 130, 130],
        }
        undo = np.tile(pred["only_L"][:, None], (1, 8))
        undo[:, 1] = phi + [-101, 100, -100, 101, 100, 100]
        undo[0, 4] = phi[0] - 100
        rows = {r["gate"]: r for r in iv.gate_rows(0, phi, up, hi, pred, undo)}
        r = rows[1]
        self.assertEqual(
            [r[k] for k in ("low_limit", "only_low_limit", "new_hits", "new_single")],
            [3, 2, 1, 0],
        )
        self.assertEqual(
            [r[k] for k in ("new_back_in_range", "corrected", "introduced")], [1, 2, 1]
        )
        self.assertEqual((r["mid_gt100_after_undo"], r["low_gt100_after_undo"]), (2, 0))
        self.assertEqual((rows[9]["new_single"], rows[9]["new_back_in_range"]), (1, 1))


if __name__ == "__main__":
    unittest.main()
