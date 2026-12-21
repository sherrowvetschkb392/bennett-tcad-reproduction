"""Compare software-only interventions at fixed stop/top-up decisions."""

import csv

import numpy as np

from adaptive_fit import DRAWS
from readout import (
    FIRST,
    LOG_F,
    OUT,
    PANEL,
    SEVERE,
    Condition,
    F,
    observe,
    predict,
    raw_panel,
    save,
    sources,
)
from readout_meter import DEST, METHODS, estimates, load_pair
from sampling import stats


def recover(obs, models):
    before, after, up, fold = predict(obs, [old for old, _ in models])
    pred = {key: np.empty(len(obs)) for key in METHODS}
    for i, (old, new) in enumerate(models):
        for name, mask, cols in (
            ("start", (fold == i) & ~up, FIRST),
            ("B", (fold == i) & up, slice(None)),
        ):
            if mask.any():
                for key, values in estimates(
                    old, new, name, obs[mask][:, cols]
                ).items():
                    pred[key][mask] = values
    np.testing.assert_allclose(
        pred["direct"], np.where(up, after, before), rtol=0, atol=1e-9
    )
    return pred, up, fold


def summaries(level, draw, phi, logs, pred, up, fold):
    hit = (logs[:, FIRST] <= LOG_F).any(axis=1)
    old = abs(pred["direct"] - phi) > SEVERE
    groups = {
        "all": np.ones(len(phi), bool),
        "at_floor": hit,
        "above_floor": ~hit,
        "170to400": (phi >= 170) & (phi <= 400),
        "stopped": ~up,
        "upgraded": up,
        **{f"fold_{i}": fold == i for i in range(3)},
    }
    for name, mask in groups.items():
        for key, p in pred.items():
            bad = abs(p - phi) > SEVERE
            yield {
                "level": level,
                "draw": draw,
                "group": name,
                "method": key,
                "readings": 8 * int(mask.sum() + up[mask].sum()),
                **stats(p[mask], phi[mask]),
                "corrected": int((mask & old & ~bad).sum()),
                "new": int((mask & ~old & bad).sum()),
            }


def run():
    logs, phi = raw_panel()
    with (OUT / "conditions.csv").open(encoding="utf-8") as f:
        expected = {
            (r["case"], int(r["draw"])): r
            for r in csv.DictReader(f)
            if r["group"] == "all" and r["policy"] == "adaptive"
        }
    rows = []
    samples = {"truth": phi[:100], "columns": PANEL}
    for level in (2, 5):
        models = [load_pair(level, i) for i in range(3)]
        case = Condition(f"floor_{level}", floor=level)
        for draw, seed in enumerate(DRAWS):
            obs, _ = observe(logs, case, sources(seed, len(phi)))
            assert np.all(obs >= np.log10(level * F))
            pred, up, fold = recover(obs, models)
            if draw == 0:
                samples["fold"] = fold[:100]
                samples[f"level_{level}"] = obs[:100]
            results = list(summaries(level, draw, phi, logs, pred, up, fold))
            ref = expected[case.name, draw]
            for r in results:
                if r["group"] != "all":
                    continue
                if r["method"] == "direct":
                    for k in ("readings", *stats(pred["direct"], phi)):
                        assert float(ref[k]) == r[k], (k, r[k], ref[k])
                print(level, draw, r["method"], r["gt100"], r["median"], flush=True)
            rows.extend(results)
    save("recovery.csv", rows)
    np.savez_compressed(DEST / "examples.npz", **samples)


if __name__ == "__main__":
    run()
