"""Fit a device-by-device policy using policy-set thresholds and export numeric arrays."""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ws2.measurement.adaptive import first_decision, fit_policy
from ws2.measurement.adaptive_fit import CACHE, COLS, partitions, save
from ws2.replay.adaptive_meter import MODELS, estimate, initial
from ws2.design.increment import ratio_map
from ws2.design.sampling import SEEDS, fit_one, load_pool, stats


def flatten_forest(forest):
    roots = []
    arrays = {n: [] for n in ["left", "right", "feature", "cuts", "gain"]}
    offset = 0
    for estimator in forest.estimators_:
        t = estimator.tree_
        roots.append(offset)
        arrays["left"].append(t.children_left + offset)
        arrays["right"].append(t.children_right + offset)
        arrays["feature"].append(t.feature)
        arrays["cuts"].append(t.threshold)
        arrays["gain"].append(t.value[:, 2, 0])
        offset += t.node_count
    return {
        "roots": np.array(roots),
        **{n: np.concatenate(v) for n, v in arrays.items()},
    }


def pack_estimator(model, name, params):
    """Store three fitted regressors in the array layout used by estimate()."""
    model[name + "_center"], model[name + "_scale"] = params[0][:2]
    for j in range(3):
        model[f"{name}_W{j}"] = np.stack([a[2][j] for a in params])
        model[f"{name}_b{j}"] = np.stack([a[3][j] for a in params])[:, None, :]


def run():
    MODELS.mkdir(exist_ok=True, parents=True)
    x, phi = load_pool()
    rows = []
    examples = np.zeros((100, 16))
    fold_ids = np.full(100, -1)
    with ProcessPoolExecutor(max_workers=6) as pool:
        for i, (train, val, cal, test) in enumerate(partitions()):
            jobs = {}
            for name in ("start", "B"):
                cols = COLS[name]
                mode = ratio_map(4) if name == "start" else "ratio"
                for seed in SEEDS:
                    task = (
                        i,
                        name,
                        mode,
                        seed,
                        x[:, cols].copy(),
                        0.0,
                        phi,
                        (train, val, test),
                        cols,
                    )
                    jobs[name, seed] = pool.submit(fit_one, task, return_model=True)
            with np.load(CACHE / f"fold{i}.npz", allow_pickle=False) as f:
                assert np.array_equal(f["ids"], np.r_[cal, test])
                obs = f["obs"]
                preds = {k: f[k] for k in ("start", "A", "B", "full")}
            nc = len(cal)
            models = fit_policy(
                obs[:, :nc], {k: v[:, :nc] for k, v in preds.items()}, phi[cal], i
            )
            select = models["start"]
            cal_scores = first_decision(
                select,
                obs[:, :nc].reshape(-1, 64)[:, COLS["start"]],
                preds["start"][:, :nc].reshape(-1, 3),
            )
            cutoff = float(np.median(cal_scores[:, 2]))
            model = {
                "threshold": np.array(cutoff),
                "initial": COLS["start"],
                "extra": np.setdiff1d(COLS["B"], COLS["start"]),
                **flatten_forest(select),
            }
            for name in ("start", "B"):
                params = [jobs[name, s].result() for s in SEEDS]
                pack_estimator(model, name, params)
            np.savez_compressed(MODELS / f"meter_{i}.npz", **model)
            for draw, observations in enumerate(obs[:, nc:]):
                start = observations[:, COLS["start"]]
                y, score, upgrade = initial(model, start)
                ref = first_decision(select, start, preds["start"][draw, nc:])[:, 2]
                np.testing.assert_allclose(score, ref, atol=1e-12, rtol=0)
                np.testing.assert_array_equal(upgrade, ref >= cutoff)
                np.testing.assert_allclose(
                    y, preds["start"][draw, nc:].mean(1), atol=1e-9, rtol=0
                )
                z = observations[upgrade][:, COLS["B"]]
                votes = estimate(model, "B", z)
                np.testing.assert_allclose(
                    votes, preds["B"][draw, nc:][upgrade], atol=1e-9, rtol=0
                )
                final = y.copy()
                final[upgrade] = votes.mean(1)
                rows.append(
                    {
                        "fold": i,
                        "draw": draw,
                        "cutoff": cutoff,
                        "upgraded": int(upgrade.sum()),
                        "readings": 8 * (len(upgrade) + int(upgrade.sum())),
                        **stats(final, phi[test]),
                    }
                )
                if draw == 0:
                    take = test < 100
                    fold_ids[test[take]] = i
                    examples[test[take]] = observations[take][:, COLS["B"]]
            print("Verified fold", i, "threshold", cutoff, flush=True)
    assert (fold_ids >= 0).all()
    np.savez_compressed(
        MODELS / "examples.npz",
        fold=fold_ids,
        columns=COLS["B"],
        readings=examples,
        truth=phi[:100],
    )
    save("individual.csv", rows)


if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    run()
