"""Compare software-only interventions at fixed stop/top-up decisions."""

import csv

import numpy as np

from ws2.measurement.adaptive_fit import DRAWS
from ws2.measurement.readout import (
    FIRST,
    LOG_F,
    MORE,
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
from ws2.replay.readout_meter import DEST, METHODS, estimates, load_pair
from ws2.design.sampling import stats


def recover(obs, models):
    before, after, up, fold = predict(obs, [old for old, _ in models])
    pred = {key: np.empty(len(obs)) for key in METHODS}
    for i, (old, new) in enumerate(models):
        for name, mask, cols in (
            ("start", (fold == i) & ~up, FIRST),
            ("B", (fold == i) & up, slice(None)),
        ):
            if mask.any():
                acquired = obs[mask][:, cols]
                for key, values in estimates(old, new, name, acquired).items():
                    pred[key][mask] = values
    np.testing.assert_allclose(
        pred["direct"], np.where(up, after, before), rtol=0, atol=1e-9
    )
    return pred, up, fold


def flags(obs, up, limit):
    hit = obs == limit
    hit[np.ix_(~up, MORE)] = False
    low, high = np.split(hit, 2, axis=1)
    any_hit = hit.any(axis=1)
    asymmetric = (low != high).any(axis=1)
    return {
        "no_hit": ~any_hit,
        "both_only": any_hit & ~asymmetric,
        "one_sided": asymmetric,
    }


def summaries(case, draw, phi, logs, obs, pred, up, fold):
    hit = (logs[:, FIRST] <= LOG_F).any(axis=1)
    old = abs(pred["direct"] - phi) > SEVERE
    groups = {
        "all": np.ones(len(phi), bool),
        "at_floor": hit,
        "above_floor": ~hit,
        "170to400": (phi >= 170) & (phi <= 400),
        "stopped": ~up,
        "upgraded": up,
        **flags(obs, up, np.log10(case.floor * F)),
        **{f"fold_{i}": fold == i for i in range(3)},
    }
    for name, mask in groups.items():
        for key, p in pred.items():
            bad = abs(p - phi) > SEVERE
            yield {
                "level": case.floor,
                "case": case.name,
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
    cases = [Condition(f"floor_{k}", floor=k) for k in (2, 5)]
    cases.append(
        Condition("mixed_5", "ar", paired=True, delay=1, additive=0.5, floor=5)
    )
    for case in cases:
        level = case.floor
        models = [load_pair(level, i) for i in range(3)]
        for draw, seed in enumerate(DRAWS):
            obs, _ = observe(logs, case, sources(seed, len(phi)))
            assert np.all(obs >= np.log10(level * F))
            pred, up, fold = recover(obs, models)
            if draw == 0 and case.kind == "iid":
                samples["fold"] = fold[:100]
                samples[f"level_{level}"] = obs[:100]
            results = list(summaries(case, draw, phi, logs, obs, pred, up, fold))
            for r in results:
                if r["group"] != "all":
                    continue
                if r["method"] == "direct" and case.kind == "iid":
                    ref = expected[case.name, draw]
                    for k in ("readings", *stats(pred["direct"], phi)):
                        assert float(ref[k]) == r[k], (k, r[k], ref[k])
                print(case.name, draw, r["method"], r["gt100"], r["median"], flush=True)
            rows.extend(results)
    save("recovery.csv", rows)
    np.savez_compressed(DEST / "examples.npz", **samples)


if __name__ == "__main__":
    run()
