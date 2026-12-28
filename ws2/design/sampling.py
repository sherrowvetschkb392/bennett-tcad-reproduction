"""Matched, out-of-fold WS2 sampling experiment. See docs/plans/sampling_plan.md."""

import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from zipfile import ZipFile

import numpy as np
from scipy.spatial import cKDTree
from sklearn.neural_network import MLPRegressor
from threadpoolctl import threadpool_limits

from ws2.paper import recheck as ref
from ws2.paper.inverse import PARAMETERS, convert

OUT = ref.OUT / "sampling"
N = 25_000
SEEDS = (1, 2, 3)
METHODS = ("uniform", "greedy", "balanced", "paired")
TOL = 0.05


def load_pool():
    ref.check_archive()
    with ZipFile(ref.ARCHIVE) as archive:
        x, raw, keys = ref.read_dataset(archive, archive.namelist()[0])
    if keys != [row[0] for row in PARAMETERS]:
        raise ValueError("Unexpected parameter order")
    logs = np.column_stack((x[:N, :, 1], x[:N, :, 3]))
    return logs, convert(raw[:N])[:, 1] + 10


def splits():
    groups = np.array_split(np.random.default_rng(1221).permutation(N), 3)
    for i, test in enumerate(groups):
        rest = np.r_[groups[(i + 1) % 3], groups[(i + 2) % 3]]
        yield rest[:12500], rest[12500:], test


def conflicts(x, phi, cols):
    a, b = cKDTree(x[:, cols]).query_pairs(TOL, p=np.inf, output_type="ndarray").T
    keep = np.abs(phi[a] - phi[b]) > 100
    return a[keep], b[keep]


def design(x, phi, method):
    if method not in METHODS:
        raise ValueError(method)
    if method == "uniform":
        v = np.rint(np.linspace(0, 31, 8)).astype(int)
        return np.r_[v, v + 32]
    selected = [0, 31, 32, 63]
    a, b = conflicts(x, phi, selected)
    while len(selected) < 16:
        low = sum(j < 32 for j in selected)
        if method == "paired":
            candidates = [(j, j + 32) for j in range(32) if j not in selected]
        else:
            candidates = [
                (j,)
                for j in range(64)
                if j not in selected and (low if j < 32 else len(selected) - low) < 8
            ]
        if method == "balanced":
            deg = np.bincount(np.r_[a, b], minlength=len(x))
            weights = 1 / deg[a] + 1 / deg[b]
        best_score = -1
        for candidate in candidates:
            hit = np.abs(x[a, candidate[0]] - x[b, candidate[0]]) > TOL
            if len(candidate) > 1:
                hit |= np.abs(x[a, candidate[1]] - x[b, candidate[1]]) > TOL
            score = weights[hit].sum() if method == "balanced" else hit.sum()
            if score > best_score:
                best_score, best, removed = score, candidate, hit
        selected.extend(best)
        a, b = a[~removed], b[~removed]
    return np.sort(selected)


def encode(z, mode):
    """All encodings are invertible on the 16 selected measurements."""
    if isinstance(mode, np.ndarray):
        return z @ mode
    if mode == "log":
        return z
    if mode == "step":
        return np.column_stack((z[:, 0], np.diff(z[:, :8]), z[:, 8], np.diff(z[:, 8:])))
    if mode == "ratio":
        return np.column_stack((z[:, :8], z[:, 8:] - z[:, :8]))
    raise ValueError(mode)


def augment_epoch(x, cols, rng):
    """In log-current space, perturb half the rows before any feature transform."""
    idx = rng.choice(len(x), len(x) // 2, replace=False)
    out = x.copy()
    out[idx] += rng.normal(0, 0.01, (len(idx), 64))[:, cols]
    return out


def fit_one(task, *, input_scale=None, return_model=False):
    fold, name, mode, seed, z, noise, phi, parts, *augment = task
    train, val, test = parts
    with threadpool_limits(limits=1):
        features = encode(z, mode)
        center = features[train].mean(axis=0)
        scale = features[train].std(axis=0) if input_scale is None else input_scale
        if scale.shape != center.shape or not np.all(scale > 0):
            raise ValueError("Invalid input scale")
        clean = (features - center) / scale
        x = clean[train]
        y = (phi[train] - 260) / 250
        net = MLPRegressor(
            hidden_layer_sizes=(64, 64),
            batch_size=256,
            learning_rate_init=0.002,
            max_iter=100,
            n_iter_no_change=101,
            random_state=np.random.RandomState(seed),
        )
        best_mae = np.inf
        trace = []
        if augment:
            rng = np.random.default_rng([1223, fold, seed])
            raw_train = z[train]
        for epoch in range(1, 101):
            if augment:
                current = augment_epoch(raw_train, augment[0], rng)
                x = (encode(current, mode) - center) / scale
            net.partial_fit(x, y)
            if epoch % 5 == 0:
                mae = np.abs(net.predict(clean[val]) * 250 + 260 - phi[val]).mean()
                trace.append(mae)
                if mae < best_mae:
                    winner, best_mae, chosen = deepcopy(net), mae, epoch
        perturbations = noise if isinstance(noise, tuple) else (noise,)
        noisy = [(encode(z[test] + dz, mode) - center) / scale for dz in perturbations]
        preds = (
            np.vstack(
                (
                    winner.predict(clean[test]),
                    net.predict(clean[test]),
                    *(winner.predict(a) for a in noisy),
                )
            )
            * 250
            + 260
        )
        # n_iter_ counts only the latest partial_fit call in sklearn 1.4.
        if (
            not np.isfinite(preds).all()
            or net.t_ != len(train) * 100
            or len(net.loss_curve_) != 100
        ):
            raise ValueError("Training failed")
    if return_model:
        return center,scale,winner.coefs_,winner.intercepts_
    return (fold, name, mode, seed, chosen, trace, preds)


def write_table(filename, rows):
    with (OUT / filename).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def stats(yhat, truth):
    ae = abs(yhat - truth)
    return {
        "n": len(ae),
        "median": round(float(np.median(ae)), 5),
        "mae": round(float(ae.mean()), 5),
        "p95": round(float(np.quantile(ae, 0.95)), 5),
        "gt50": int(sum(ae > 50)),
        "gt100": int(sum(ae > 100)),
    }


def experiment(workers):
    x, phi = load_pool()
    noise = np.random.default_rng(1222).normal(0, 0.01, x.shape)
    parts = list(splits())
    fold_id = np.full(N, -1)
    incident = {s: np.zeros(N, dtype=bool) for s in METHODS}
    plans, runs, traces, predictions = [], [], [], {}
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (train, val, test) in enumerate(parts):
            fold_id[test] = i
            tasks = []
            for name in METHODS:
                cols = design(x[train], phi[train], name)
                a, b = conflicts(x[test], phi[test], cols)
                end = np.unique(np.r_[a, b])
                incident[name][test[end]] = True

                def fmt(cc):
                    return " ".join(f"{ref.V[j % 32]:.1f}" for j in cc)

                plans.append(
                    {
                        "fold": i,
                        "design": name,
                        "vgs_0p1": fmt(cols[:8]),
                        "vgs_1p0": fmt(cols[8:]),
                        "n_pairs": len(a),
                        "n_devices": len(end),
                    }
                )
                modes = ["log", "step"]
                if name in ("uniform", "paired"):
                    assert np.array_equal(cols[:8] + 32, cols[8:])
                    modes.append("ratio")
                for mode in modes:
                    for seed in SEEDS:
                        tasks.append(
                            (
                                i,
                                name,
                                mode,
                                seed,
                                x[:, cols].copy(),
                                noise[test][:, cols],
                                phi,
                                parts[i],
                            )
                        )
            print("Fold", i, plans[-4:], flush=True)
            for fold, name, mode, seed, chosen, trace, preds in pool.map(
                fit_one, tasks
            ):
                info = {"fold": fold, "design": name, "encoding": mode, "seed": seed}
                traces.append(
                    dict(
                        **info,
                        epoch=chosen,
                        **{
                            f"mae_{5 * (j + 1)}": round(v, 7)
                            for j, v in enumerate(trace)
                        },
                    )
                )
                for case, pred in zip(("clean", "fixed100", "noise"), preds):
                    key = (case, name, mode, seed)
                    if key not in predictions:
                        predictions[key] = np.full(N, np.nan)
                    predictions[key][test] = pred
                    runs.append(dict(**info, case=case, **stats(pred, phi[test])))
                if seed == 3:
                    print("Finished", fold, name, mode, flush=True)
            write_table("plans.csv", plans)
            write_table("folds.csv", runs)
            write_table("validation.csv", traces)
    if not all(np.isfinite(arr).all() for arr in predictions.values()):
        raise ValueError("Missing out-of-fold predictions")
    overall = [
        dict(case=case, design=name, encoding=mode, seed=seed, **stats(arr, phi))
        for (case, name, mode, seed), arr in predictions.items()
    ]
    write_table("overall.csv", overall)
    keys = [k for k in predictions if k[0] == "clean"]
    with (OUT / "predictions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["device", "fold", "phi_meV"]
            + ["in_" + s for s in METHODS]
            + [f"{m}_{e}_{s}" for _, m, e, s in keys]
        )
        for j in range(N):
            writer.writerow(
                [f"{j:05d}", fold_id[j], f"{phi[j]:.8f}"]
                + [int(incident[s][j]) for s in METHODS]
                + [f"{predictions[k][j]:.8f}" for k in keys]
            )
    print(
        "Wrote",
        len(overall),
        "aggregate rows and",
        N,
        "held-out predictions per model.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    experiment(args.workers)
