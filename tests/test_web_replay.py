"""The offline page must match the 100 frozen Python examples."""

import json
import unittest

import numpy as np

from ws2.replay.build_demo import OUTPUT, build
from ws2.replay.readout_meter import DEST, load_pair
from ws2.replay.repeat_meter import measure_again


class WebReplay(unittest.TestCase):
    def test_frozen_page(self):
        stored = json.loads(
            OUTPUT.read_text(encoding="utf-8")
            .split("const replay = ", 1)[1]
            .strip()
            .removesuffix(";")
        )
        fresh = build()
        self.assertEqual(len(stored["devices"]), 100)
        self.assertEqual(len(stored["triples"]), 56)
        self.assertEqual(stored["v"], fresh["v"])
        self.assertEqual(stored["triples"], fresh["triples"])
        self.assertEqual(sum("after" in d for d in stored["devices"]), 51)
        for got, expected in zip(stored["devices"], fresh["devices"]):
            self.assertEqual(got.keys(), expected.keys())
            for k, value in got.items():
                np.testing.assert_allclose(value, expected[k], rtol=0, atol=1.1e-6)

    def test_deployed_model_picks(self):
        data = build()
        models = [load_pair(5, i) for i in range(3)]
        with np.load(DEST / "examples.npz", allow_pickle=False) as f:
            ids, x, fold = f["columns"], f["level_5"], f["fold"]
        with np.load(DEST / "repeat.npz", allow_pickle=False) as f:
            z = f["independent"]
        for i, d in enumerate(data["devices"]):
            n, a, b = measure_again(
                *models[fold[i]],
                lambda cols, i=i: x[i, np.searchsorted(ids, cols)],
                lambda cols, i=i: z[i, np.searchsorted(ids, cols)],
            )
            self.assertAlmostEqual(d["before"], a, places=5)
            if n == 8:
                self.assertNotIn("after", d)
                self.assertEqual(len(d["logs"]), 8)
            else:
                self.assertEqual(n, 22)
                idx = data["triples"].index(d["chosen"])
                self.assertAlmostEqual(d["after"][idx], b, places=5)


if __name__ == "__main__":
    unittest.main()
