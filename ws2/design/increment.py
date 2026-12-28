"""Select paired gate readings by marginal or conditional linear gain."""

import csv
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ws2.paper import recheck as ref
from ws2.design.ratio_controls import OUT, save
from ws2.design.ratio_sites import describe_sites
from ws2.design.sampling import SEEDS, N, fit_one, load_pool, splits, stats

METHODS = ("uniform", "marginal", "increment", "noise_increment")
BUDGETS = (8, 4)


def pair_cols(gates):
    v = np.asarray(gates, dtype=int)
    return np.r_[v, v + 32]


def covariances(x, y):
    z = x - x.mean(0)
    return z.T @ z / len(x), z.T @ (y - y.mean()) / len(x)


def score(cov, cross, gates, sigma):
    ix = pair_cols(gates)
    y = cross[ix]
    var = cov[np.ix_(ix, ix)] + (sigma**2) * np.eye(len(ix))
    return y @ np.linalg.solve(var, y)


def order(cov, cross, method, n):
    if method == "uniform":
        return np.rint(np.linspace(0, 31, n)).astype(int)
    if method not in METHODS:
        raise ValueError(method)
    sigma = 0.01 if method == "noise_increment" else 0
    selected = []
    while len(selected) < n:
        base = [] if method == "marginal" else selected
        selected.append(
            max(
                (j for j in range(32) if j not in selected),
                key=lambda j: score(cov, cross, base + [j], sigma),
            )
        )
    return np.asarray(selected)


def ratio_map(k):
    w = np.eye(2 * k)
    w[:k, k:] = -np.eye(k)
    return w


def linear_predictions(z, y, training, test, dz, sigma):
    x = z[training]
    cov, cross = covariances(x, y[training])
    beta = np.linalg.solve(cov + np.eye(z.shape[1]) * sigma**2, cross)
    center = x.mean(0)
    return (z[test] + dz - center) @ beta + y[training].mean()


def summarize(predictions, phi):
    rows = []
    summary = []
    for (kind, k, method, aug, case), arr in predictions.items():
        if not np.isfinite(arr).all():
            raise ValueError("Missing or invalid held-out predictions")
        ref_arr = predictions[kind, k, "uniform", aug, case]
        for label, mask in (
            ("all", np.ones(N, bool)),
            ("170to400", (phi >= 170) & (phi <= 400)),
        ):
            info = {
                "estimator": kind,
                "k": k,
                "method": method,
                "augmented": int(aug),
                "test": case,
                "group": label,
            }
            values = []
            for i, p in enumerate(arr):
                result = stats(p[mask], phi[mask])
                baseline = stats(ref_arr[i, mask], phi[mask])
                result["median_delta"] = round(result["median"] - baseline["median"], 5)
                result["gt50_delta"] = result["gt50"] - baseline["gt50"]
                result["gt100_delta"] = result["gt100"] - baseline["gt100"]
                values.append(result)
                rows.append(
                    {**info, "seed": SEEDS[i] if kind == "MLP" else 0, **result}
                )
            summary.append(
                {
                    **info,
                    **{a: float(np.median([v[a] for v in values])) for a in values[0]},
                }
            )
    compare_prior(rows)
    save("increment_seeds.csv", rows)
    save("increment_summary.csv", summary)


def compare_prior(rows):
    with (OUT / "site_seeds.csv").open(encoding="utf-8") as stream:
        previous = list(csv.DictReader(stream))
    matched = 0
    for r in rows:
        if r["estimator"] != "MLP" or r["k"] != 8 or r["method"] != "uniform":
            continue
        (old,) = [
            q
            for q in previous
            if q["schedule"] == "uniform"
            and q["case"] == r["test"]
            and all(q[a] == str(r[a]) for a in ("seed", "augmented", "group"))
        ]
        assert all(
            float(old[f]) == r[f] for f in ("median", "gt50", "gt100", "p95", "mae")
        )
        matched += 1
    assert matched == 24


def run():
    x, phi = load_pool()
    noise = np.random.default_rng(1222).normal(0, 0.01, x.shape)
    plans, foldrows = [], []
    pred = {}
    with ProcessPoolExecutor(max_workers=8) as pool:
        for i, parts in enumerate(splits()):
            train, _, test = parts
            cov, cross = covariances(x[train], phi[train])
            jobs = []
            for k in BUDGETS:
                for method in METHODS:
                    choice = order(cov, cross, method, k)
                    gates = np.sort(choice)
                    cols = pair_cols(gates)
                    z = x[:, cols].copy()
                    dz = noise[test][:, cols]
                    description = describe_sites(x[train], gates)
                    plans.append(
                        {
                            "fold": i,
                            "k": k,
                            "method": method,
                            "selection_order_V": " ".join(
                                f"{v:.1f}" for v in ref.V[choice]
                            ),
                            "sorted_V": " ".join(f"{v:.1f}" for v in ref.V[gates]),
                            "expected_train_r2_nominal": score(cov, cross, gates, 0.01)
                            / phi[train].var(),
                            **description,
                        }
                    )
                    for aug in (False, True):
                        for case, d in (("clean", 0), ("nominal", dz)):
                            result = linear_predictions(
                                z, phi, train, test, d, 0.01 if aug else 0
                            )
                            key = ("linear", k, method, aug, case)
                            if key not in pred:
                                pred[key] = np.full((1, N), np.nan)
                            pred[key][0, test] = result
                        for seed in SEEDS:
                            enc = "ratio" if k == 8 else ratio_map(k)
                            task = (i, (k, method, aug), enc, seed, z, dz, phi, parts)
                            jobs.append((*task, cols) if aug else task)
            for fold, (k, method, aug), _, seed, epoch, trace, values in pool.map(
                fit_one, jobs
            ):
                for case, p in (("clean", values[0]), ("nominal", values[2])):
                    key = ("MLP", k, method, aug, case)
                    if key not in pred:
                        pred[key] = np.full((len(SEEDS), N), np.nan)
                    pred[key][SEEDS.index(seed), test] = p
                    foldrows.append(
                        {
                            "fold": fold,
                            "k": k,
                            "method": method,
                            "augmented": int(aug),
                            "seed": seed,
                            "test": case,
                            "epoch": epoch,
                            "validation_mae": round(min(trace), 6),
                            **stats(p, phi[test]),
                        }
                    )
                if seed == 3 and aug:
                    print("Finished fold", i, "gates", k, method, flush=True)
            save("increment_plans.csv", plans)
            save("increment_folds.csv", foldrows)
    summarize(pred, phi)
    print("Verified the 24 reference rows.")


if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    run()
