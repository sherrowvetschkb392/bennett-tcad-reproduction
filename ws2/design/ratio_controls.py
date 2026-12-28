"""Compare reversible encodings of the same 16 existing TCAD samples."""

import csv
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ws2.design.sampling import OUT as PREVIOUS
from ws2.design.sampling import SEEDS, N, design, fit_one, load_pool, splits, stats

OUT = PREVIOUS.parent / "ratio"
MODES = ("log", "ratio", "swap", "first4", "last4", "rawscale", "zca")


def save(filename, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / filename).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def matrix(train, mode):
    """Right-multiply rows by a train-only transform before column scaling."""
    w = np.eye(16)
    if mode == "zca":
        std = train.std(axis=0)
        q = (train - train.mean(0)) / std
        lam, u = np.linalg.eigh(q.T @ q / len(q))
        if lam.min() <= 0:
            raise ValueError("Rank-deficient training matrix")
        return ((u / np.sqrt(lam)) @ u.T) / std[:, None]
    if mode not in MODES:
        raise ValueError(mode)
    if mode != "log":
        j = np.arange(8)
        if mode == "first4":
            j = j[:4]
        if mode == "last4":
            j = j[4:]
        w[j ^ 1 if mode == "swap" else j, 8 + j] = -1
    return w


def one(task):
    i, mode, seed, z, dz, phi, parts = task
    train, _, _ = parts
    scale = None
    if mode in ("log", "ratio", "rawscale"):
        encoding = "log" if mode == "log" else "ratio"
        if mode == "rawscale":
            scale = z[train].std(0)
    else:
        encoding = "log"
        w = matrix(z[train], mode)
        # Transform measurement noise together with the observed columns.
        z, dz = z @ w, dz @ w
    return fit_one((i, mode, encoding, seed, z, dz, phi, parts), input_scale=scale)


def run():
    x, phi = load_pool()
    cols = design(None, None, "uniform")
    z = x[:, cols].copy()
    dz = np.random.default_rng(1222).normal(0, 0.01, x.shape)[:, cols]
    preds = {}
    fold_rows = []
    with ProcessPoolExecutor(max_workers=8) as pool:
        for i, parts in enumerate(splits()):
            _, _, test = parts
            tasks = [(i, m, s, z, dz[test], phi, parts) for m in MODES for s in SEEDS]
            for fold, m, _, seed, epoch, trace, p in pool.map(one, tasks):
                for case, arr in (("clean", p[0]), ("noise", p[2])):
                    key = (case, m, seed)
                    if key not in preds:
                        preds[key] = np.full(N, np.nan)
                    preds[key][test] = arr
                    fold_rows.append(
                        {
                            "fold": fold,
                            "mode": m,
                            "seed": seed,
                            "case": case,
                            "epoch": epoch,
                            "val_mae": round(min(trace), 6),
                            **stats(arr, phi[test]),
                        }
                    )
                if seed == 3:
                    print("Completed", i, m, flush=True)

    previous = np.genfromtxt(PREVIOUS / "predictions.csv", delimiter=",", names=True)
    np.testing.assert_array_equal(previous["device"], np.arange(N))
    np.testing.assert_allclose(previous["phi_meV"], phi, atol=5.1e-9, rtol=0)
    for m in ("log", "ratio"):
        for s in SEEDS:
            np.testing.assert_allclose(
                previous[f"uniform_{m}_{s}"], preds["clean", m, s], atol=5.1e-9, rtol=0
            )
    result = []
    summary = []
    for case in ("clean", "noise"):
        for m in MODES:
            all_scores = []
            for s in SEEDS:
                p = preds[case, m, s]
                assert np.isfinite(p).all()
                metrics = stats(p, phi)
                result.append({"case": case, "mode": m, "seed": s, **metrics})
                all_scores.append(metrics)
            summary.append(
                {
                    "case": case,
                    "mode": m,
                    **{
                        k: float(np.median([r[k] for r in all_scores])) for k in metrics
                    },
                }
            )
    save("control_folds.csv", fold_rows)
    save("control_seeds.csv", result)
    save("control_summary.csv", summary)
    print("Reproduced all 150000 reference predictions at archived precision.")


if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    run()
