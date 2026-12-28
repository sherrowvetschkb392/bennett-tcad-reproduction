"""Check paired sensitivity, acquisition order and exported single-device replays."""

import unittest
from unittest.mock import patch

import numpy as np

from ws2.measurement.readout import FIRST, MORE, PANEL, predict
from ws2.replay.readout_meter import DEST, load_pair
from ws2.measurement.repeat import choices, dual_estimate
from ws2.replay.repeat_meter import measure_again, merge, priority, sensitivity


class TestRepeatMeter(unittest.TestCase):
    def test_pair_scores_clip_average_votes_and_break_ties(self):
        def linear(model, name, x):
            # Mean vote responds to both channels of pair 1 and low of pair 2.
            y = 3 * x[:, 1] + 4 * x[:, 9] + 6 * x[:, 2]
            return np.column_stack((y + 100 * x[:, 0], y - 100 * x[:, 0], y))

        model = {"limit": 0.0}
        panel = np.ones((2, 16))
        panel[1, 2] = 0.0
        expected = np.zeros((2, 8))
        expected[:, 1] = 0.05**2
        expected[:, 2] = [0.06**2, 0.03**2]
        with patch("ws2.replay.repeat_meter.estimate", linear):
            np.testing.assert_allclose(sensitivity(model, panel), expected, atol=1e-15)
            np.testing.assert_array_equal(
                priority(model, panel)[:, :3], [[2, 1, 0], [1, 2, 0]]
            )
        with self.assertRaises(ValueError):
            sensitivity(model, -panel)

    def test_merge_only_requested_pairs(self):
        panel = np.arange(32, dtype=float).reshape(2, 16)
        original = panel.copy()
        values = np.array([[10, 20], [30, 40]])
        result = merge(panel, np.array([[7], [0]]), values)
        np.testing.assert_array_equal(panel, original)
        original[0, [7, 15]] = [8.5, 17.5]
        original[1, [0, 8]] = [23, 32]
        np.testing.assert_array_equal(result, original)
        with self.assertRaises(ValueError):
            merge(panel, np.array([[7], [0]]), values[:, :1])

    def test_archived_devices_match_batch(self):
        with np.load(DEST / "examples.npz", allow_pickle=False) as f:
            np.testing.assert_array_equal(f["columns"], PANEL)
            obs, fold = f["level_5"], f["fold"]
        with np.load(DEST / "repeat.npz", allow_pickle=False) as f:
            np.testing.assert_array_equal(f["columns"], PANEL)
            repeats = f["independent"]
        self.assertEqual(obs.shape, (100, 16))
        models = [load_pair(5, i) for i in range(3)]
        parts = [(None, None, None, fold == i) for i in range(3)]
        with patch("ws2.measurement.readout.partitions", return_value=parts):
            _, _, up, _ = predict(obs, [old for old, _ in models])
        self.assertTrue(up.any() and not up.all())
        order = choices(obs, up, fold, models, np.random.default_rng(0))["sensitive"]
        before = dual_estimate(obs[:, FIRST], fold, models, "start")["refit"]
        before[up] = dual_estimate(obs[up], fold[up], models, "B")["refit"]
        for k in (1, 3):
            cols = np.column_stack((order[:, :k], order[:, :k] + 8))
            avg = obs.copy()
            pairs = (np.flatnonzero(up)[:, None], cols)
            avg[pairs] = (obs[pairs] + repeats[pairs]) / 2
            after = before.copy()
            after[up] = dual_estimate(avg[up], fold[up], models, "B")["refit"]
            chosen = iter(cols)
            for i in range(len(obs)):
                requests = [(False, FIRST)]
                if up[i]:
                    requests.extend([(False, MORE), (True, next(chosen))])

                def check(ids, again=False, queue=requests, row=i):
                    expect_repeat, pos = queue.pop(0)
                    self.assertEqual(again, expect_repeat)
                    np.testing.assert_array_equal(ids, PANEL[pos])
                    return (repeats if again else obs)[row, pos]

                n, a, b = measure_again(
                    *models[fold[i]], check, lambda ids, f=check: f(ids, True), k
                )
                self.assertFalse(requests)
                self.assertEqual(n, 16 + 2 * k if up[i] else 8)
                self.assertAlmostEqual(a, before[i], places=8)
                self.assertAlmostEqual(b, after[i], places=8)


if __name__ == "__main__":
    unittest.main()
