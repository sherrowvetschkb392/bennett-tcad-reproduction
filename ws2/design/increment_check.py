"""Check the linear objective and repeat the primary neural noise comparison."""

import csv
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ws2.design.increment import (
    BUDGETS,
    METHODS,
    covariances,
    linear_predictions,
    order,
    pair_cols,
    ratio_map,
)
from ws2.design.ratio_controls import OUT, save
from ws2.design.sampling import SEEDS, N, fit_one, load_pool, splits, stats

PRIMARY = ("uniform", "noise_increment")
DRAWS = 10


def compare_noise(task):
    fold, method, seed, vals, y, parts, cols, initial = task
    test = parts[2]
    # Draw across all 64 physical sites before subsetting, so shared sites agree.
    rng = np.random.default_rng([2027, fold])
    noises = (initial,) + tuple(
        rng.normal(0, 0.01, (len(test), 64))[:, cols] for _ in range(DRAWS)
    )
    enc = "ratio" if len(cols) == 16 else ratio_map(len(cols) // 2)
    fit = (fold, method, enc, seed, vals, noises, y, parts, cols)
    return fit_one(fit)[-1][2:]


def run():
    x, phi = load_pool()
    noise = np.random.default_rng(1222).normal(0, 0.01, x.shape)
    linear = {}
    models = {
        (k, m, s): np.full((DRAWS + 1, N), np.nan)
        for k in BUDGETS
        for m in PRIMARY
        for s in SEEDS
    }
    with ProcessPoolExecutor(max_workers=6) as pool:
        for fold, parts in enumerate(splits()):
            train, _, test = parts
            cov, cross = covariances(x[train], phi[train])
            jobs = {}
            for k in BUDGETS:
                for method in METHODS:
                    cols = pair_cols(np.sort(order(cov, cross, method, k)))
                    z = x[:, cols].copy()
                    dz = noise[test][:, cols]
                    if method in PRIMARY:
                        for s in SEEDS:
                            payload = (fold, method, s, z, phi, parts, cols, dz)
                            jobs[k, method, s] = pool.submit(compare_noise, payload)
                    for sigma in (0.0, 0.01):
                        key = (k, method, sigma)
                        if key not in linear:
                            linear[key] = np.full(N, np.nan)
                        linear[key][test] = linear_predictions(
                            z, phi, train, test, dz if sigma else 0, sigma
                        )
            for key, job in jobs.items():
                models[key][:, test] = job.result()
            print("Checked fold", fold, flush=True)
    with (OUT / "increment_seeds.csv").open(encoding="utf-8") as f:
        old = list(csv.DictReader(f))
    rows = []
    for (k, method, sigma), p in linear.items():
        assert np.isfinite(p).all()
        m = stats(p, phi)
        (ref,) = [
            r
            for r in old
            if r["estimator"] == "linear"
            and int(r["k"]) == k
            and r["method"] == method
            and int(r["augmented"]) == int(sigma > 0)
            and r["test"] == ("nominal" if sigma else "clean")
            and r["group"] == "all"
        ]
        assert all(float(ref[j]) == m[j] for j in m)
        mse = np.mean((phi - p) ** 2)
        rows.append(
            {
                "k": k,
                "method": method,
                "sigma": sigma,
                "rmse": np.sqrt(mse),
                "r2": 1 - mse / phi.var(),
                **m,
            }
        )
    save("increment_linear.csv", rows)
    draws = []
    for (k, method, seed), preds in models.items():
        assert np.isfinite(preds).all()
        for d, p in enumerate(preds):
            m = stats(p, phi)
            if d == 0:
                (base,) = [
                    r
                    for r in old
                    if r["estimator"] == "MLP"
                    and int(r["k"]) == k
                    and r["method"] == method
                    and r["augmented"] == "1"
                    and r["test"] == "nominal"
                    and r["group"] == "all"
                    and int(r["seed"]) == seed
                ]
                assert all(float(base[j]) == m[j] for j in m)
            draws.append({"k": k, "method": method, "seed": seed, "draw": d, **m})
    save("increment_draws.csv", draws)


if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    run()
