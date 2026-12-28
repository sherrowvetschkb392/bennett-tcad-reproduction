"""Paired contrasts of two fixed inverse training recipes on the same devices."""

import csv
import hashlib
import json

import numpy as np

from ws2.paper.inverse import PARAMETERS
from ws2.paper.score_inverse import DEST, IDS
from ws2.paper.sensitivity import THRESHOLD


def read_run(name, dest=DEST):
    folder = dest / name
    report = json.loads((folder / "summary.json").read_text(encoding="utf8"))
    digest = hashlib.sha256((folder / "test.csv").read_text(encoding="utf8").encode())
    if report["test_rows_sha256"] != digest.hexdigest() or report["stage"] != name:
        raise ValueError(f"Mixed test results for {name}")
    with (folder / "test.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    if [r["device"] for r in rows] != IDS:
        raise ValueError(f"Non-paired test IDs in {name}")
    values = {
        k: np.array([float(r[k]) for r in rows]) for k in rows[0] if k != "device"
    }
    if not all(np.isfinite(v).all() for v in values.values()):
        raise ValueError("Non-finite measurement")
    return values


def check_design(dest=DEST):
    runs = [
        json.loads((dest / s / "training.json").read_text(encoding="utf8"))
        for s in ("direct", "augmented")
    ]
    for key in (
        "seed",
        "forward_tag",
        "initial_inverse_sha256",
        "fixed_forward_sha256",
    ):
        if runs[0][key] != runs[1][key]:
            raise ValueError(f"Unmatched {key}")
    if [r["synthetic_count"] for r in runs] != [0, 100000]:
        raise ValueError("Wrong sample counts")
    if any(r["smoke_test_only"] or not r["forward_checkpoint_verified"] for r in runs):
        raise ValueError("Incomplete training")
    expected = [{"training": 10}, {"pretraining": 2, "finetuning": 3}]
    for record, cycles in zip(runs, expected):
        if {k: len(v) for k, v in record["epochs"].items()} != cycles:
            raise ValueError("Incomplete schedule")
    if max(runs[1]["epochs"]["pretraining"]) > 50:
        raise ValueError("Pretraining exceeds the paper's 50-epoch cap")
    snapshots = [
        json.loads((dest / name / "summary.json").read_text(encoding="utf8"))
        for name in ("synthetic", "augmented")
    ]
    if snapshots[0]["pretraining_sha256"] != snapshots[1]["pretraining_sha256"]:
        raise ValueError("Pretraining and fine-tuning come from different runs")


def paired(a, b, q, higher, indices):
    """Report B minus A. Resample rows once per replicate for both networks."""
    left = np.quantile(a, q)
    right = np.quantile(b, q)
    boot = np.quantile(b[indices], q, axis=1) - np.quantile(a[indices], q, axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    wins = int(np.count_nonzero(b > a if higher else b < a))
    return left, right, right - left, lo, hi, wins, int(np.count_nonzero(a == b))


def compare_barriers(runs):
    """How often does better curve reconstruction hide a worse barrier estimate?"""
    with (DEST.parent / "barrier_swaps.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    if [r["device"] for r in rows] != IDS:
        raise ValueError("Unexpected barrier reference split")
    phi = np.array([float(row["reference_meV"]) for row in rows])
    target = runs["augmented"]
    with (DEST / "barrier_groups.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "offset_meV",
                "group",
                "baseline",
                "n",
                "r2_improved",
                "barrier_abs_error_worse",
                "both",
                "medae_before",
                "medae_after",
                "delta_meV",
                "paired_low",
                "paired_high",
            ]
        )
        for offset in (0, 10):
            low = phi + offset < THRESHOLD
            for label, mask in (("low", low), ("rest", ~low)):
                n = int(mask.sum())
                idx = np.random.default_rng(19700101).integers(0, n, (2000, n))
                for name in ("direct", "synthetic"):
                    base = runs[name]
                    a = np.abs(base["error_schottky_barrier"][mask])
                    b = np.abs(target["error_schottky_barrier"][mask])
                    up = target["current_r2"][mask] > base["current_r2"][mask]
                    worse = b > a
                    stats = paired(a, b, 0.5, False, idx)
                    writer.writerow(
                        [
                            offset,
                            label,
                            name,
                            n,
                            up.sum(),
                            worse.sum(),
                            (up & worse).sum(),
                            *stats[:5],
                        ]
                    )


def main():
    check_design()
    runs = {k: read_run(k) for k in ("direct", "synthetic", "augmented")}
    compare_barriers(runs)
    # One paired resampling matrix. Intervals are conditional on these fits.
    indices = np.random.default_rng(19700101).integers(0, len(IDS), (2000, len(IDS)))
    metrics = [
        ("current_r2", "R2", 0.05, True),
        ("current_r2", "R2", 0.50, True),
        ("derivative_r2", "R2", 0.50, True),
        *(("error_" + k, u, 0.50, False) for _, k, u, *_ in PARAMETERS),
    ]
    with (DEST / "contrasts.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "baseline",
                "target",
                "metric",
                "unit",
                "quantile",
                "better",
                "baseline_value",
                "target_value",
                "delta",
                "paired_low",
                "paired_high",
                "n_target_better",
                "n_ties",
            ]
        )
        for name in ("direct", "synthetic"):
            for key, unit, q, higher in metrics:
                a = runs[name][key]
                b = runs["augmented"][key]
                if not higher:
                    a, b = np.abs(a), np.abs(b)
                values = paired(a, b, q, higher, indices)
                writer.writerow(
                    [
                        name,
                        "augmented",
                        key if higher else "abs_" + key,
                        unit,
                        q,
                        "higher" if higher else "lower",
                        *values,
                    ]
                )
    print(DEST / "contrasts.csv")


if __name__ == "__main__":
    main()
