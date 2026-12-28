"""Exploratory: do strong cross-device slopes make a useful gate schedule?"""

import os
from concurrent.futures import ProcessPoolExecutor
from zipfile import ZipFile

import numpy as np

from ws2.paper import recheck as ref
from ws2.paper.inverse import PARAMETERS, convert
from ws2.design.ratio_controls import save
from ws2.design.ratio_trends import fit_trends
from ws2.design.sampling import SEEDS, N, fit_one, splits, stats

SCHEDULES = ("uniform", "top8", "stratified")


def select_gates(p, x):
    phi = p[:, 1]
    use = (phi >= 170) & (phi <= 400)
    scale = np.ptp(p, axis=0)
    slopes, _ = fit_trends(p[use] / scale, x[use, 32:] - x[use, :32])
    score = np.abs(slopes[1])
    return {
        "uniform": np.rint(np.linspace(0, 31, 8)).astype(int),
        "top8": np.sort(np.argsort(-score, kind="stable")[:8]),
        "stratified": 4 * np.arange(8) + score.reshape(8, 4).argmax(1),
    }


def describe_sites(x, indices):
    ratio = x[:, indices + 32] - x[:, indices]
    corr = np.corrcoef(ratio, rowvar=False)
    return {
        "abs_corr_median": float(
            np.median(abs(corr[np.triu_indices(len(indices), 1)]))
        ),
        "pc1_share": float(np.linalg.eigvalsh(corr)[-1] / len(indices)),
    }


def run(plans_only=False):
    ref.check_archive()
    with ZipFile(ref.ARCHIVE) as archive:
        curves, raw, keys = ref.read_dataset(archive, archive.namelist()[0])
    assert keys == [p[0] for p in PARAMETERS]
    p = convert(raw[:N])
    p[:, 1] += 10
    phi = p[:, 1]
    x = np.column_stack((curves[:N, :, 1], curves[:N, :, 3]))
    noise = np.random.default_rng(1222).normal(0, 0.01, x.shape)
    pred = {}
    plans = []
    detail = []
    with ProcessPoolExecutor(max_workers=8) as pool:
        for i, parts in enumerate(splits()):
            train, _, test = parts
            gates = select_gates(p[train], x[train])
            jobs = []
            for name in SCHEDULES:
                indices = gates[name]
                plans.append(
                    {
                        "fold": i,
                        "schedule": name,
                        "Vgs": " ".join(f"{v:.1f}" for v in ref.V[indices]),
                        **describe_sites(x[train], indices),
                    }
                )
                if plans_only:
                    continue
                cols = np.r_[indices, indices + 32]
                for aug in (False, True):
                    for seed in SEEDS:
                        task = (
                            i,
                            (name, aug),
                            "ratio",
                            seed,
                            x[:, cols].copy(),
                            noise[test][:, cols],
                            phi,
                            parts,
                        )
                        jobs.append((*task, cols) if aug else task)
            for fold, (name, aug), _, seed, epoch, trace, values in pool.map(
                fit_one, jobs
            ):
                for case, arr in (("clean", values[0]), ("nominal", values[2])):
                    key = (name, aug, case, seed)
                    if key not in pred:
                        pred[key] = np.full(N, np.nan)
                    pred[key][test] = arr
                    detail.append(
                        {
                            "fold": fold,
                            "schedule": name,
                            "augmented": int(aug),
                            "case": case,
                            "seed": seed,
                            "epoch": epoch,
                            "val_mae": round(min(trace), 6),
                            **stats(arr, phi[test]),
                        }
                    )
            print("Completed schedule fold", i, plans[-3:], flush=True)
    if plans_only:
        save("site_plans.csv", plans)
        return
    allrows = []
    summary = []
    for label, mask in (
        ("all", np.ones(N, bool)),
        ("170to400", (phi >= 170) & (phi <= 400)),
    ):
        for name in SCHEDULES:
            for aug in (False, True):
                for case in ("clean", "nominal"):
                    info = {
                        "group": label,
                        "schedule": name,
                        "augmented": int(aug),
                        "case": case,
                    }
                    group = []
                    for seed in SEEDS:
                        arr = pred[name, aug, case, seed]
                        assert np.isfinite(arr).all()
                        m = stats(arr[mask], phi[mask])
                        group.append(m)
                        allrows.append({**info, "seed": seed, **m})
                    summary.append(
                        {
                            **info,
                            **{k: float(np.median([s[k] for s in group])) for k in m},
                        }
                    )
    save("site_plans.csv", plans)
    save("site_folds.csv", detail)
    save("site_seeds.csv", allrows)
    save("site_summary.csv", summary)


if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    run()
