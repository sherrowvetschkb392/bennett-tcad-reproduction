"""Compare the prespecified narrow network to the original, stage by stage."""

import csv
import hashlib
import json

import numpy as np

from ws2.paper.compare_inverse import check_design, paired, read_run
from ws2.paper.inverse import PARAMETERS
from ws2.paper.score_inverse import DEST, IDS, NARROW, RUNS
from ws2.paper.sensitivity import THRESHOLD

SEED = 19700101
MAX_R2_DROP = 0.005
MAX_ERROR_GROWTH = 0.10


def audit_design():
    for folder in (DEST, NARROW):
        check_design(folder)
    for stage in ("direct", "augmented"):
        a, b = [
            json.loads((root / stage / "training.json").read_text(encoding="utf8"))
            for root in (DEST, NARROW)
        ]
        for key in (
            "seed",
            "settings",
            "forward_tag",
            "fixed_forward_sha256",
            "synthetic_count",
            "tensorflow",
            "keras",
            "numpy",
        ):
            if a[key] != b[key]:
                raise ValueError(f"{stage}: different {key}")
        if a["initial_inverse_sha256"] == b["initial_inverse_sha256"]:
            raise ValueError("Unexpected identical weights across widths")
        if (b["hidden_width"], b["parameters"], b["seed"]) != (176, 100808, SEED):
            raise ValueError("Incorrect compact model or seed")
        if stage == "augmented":
            rng = np.random.RandomState(SEED)
            rng.permutation(25000)
            samples = rng.uniform(-1, 1, (100000, 8))
            if (
                hashlib.sha256(samples.tobytes()).hexdigest()
                != b["synthetic_parameters_sha256"]
            ):
                raise ValueError("Wrong synthetic parameter sample")


def reference_barriers():
    with (DEST.parent / "barrier_swaps.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    if [r["device"] for r in rows] != IDS:
        raise ValueError("Wrong reference device IDs")
    return np.array([float(r["reference_meV"]) for r in rows])


def summarize(stage, masks, reference=DEST, candidate=NARROW):
    a, b = read_run(stage, reference), read_run(stage, candidate)
    for group, mask in masks.items():
        n = int(mask.sum())
        indices = np.random.default_rng(SEED).integers(0, n, (2000, n))
        metrics = [
            ("current_r2", "R2", 0.05),
            ("current_r2", "R2", 0.50),
            ("derivative_r2", "R2", 0.50),
            *(("error_" + key, unit, 0.50) for _, key, unit, *_ in PARAMETERS),
        ]
        for key, unit, q in metrics:
            if group != "all" and (
                q != 0.50 or key not in ("current_r2", "error_schottky_barrier")
            ):
                continue
            error = key.startswith("error_")
            x, y = a[key][mask], b[key][mask]
            if error:
                x, y = np.abs(x), np.abs(y)
            left, right, diff, lo, hi, wins, ties = paired(x, y, q, not error, indices)
            row = dict(
                zip(
                    (
                        "stage",
                        "group",
                        "n",
                        "metric",
                        "unit",
                        "q",
                        "w2048",
                        "w176",
                        "delta",
                        "ci_low",
                        "ci_high",
                        "n_narrow_better",
                        "n_ties",
                    ),
                    (
                        stage,
                        group,
                        n,
                        "abs_" + key if error else key,
                        unit,
                        q,
                        left,
                        right,
                        diff,
                        lo,
                        hi,
                        wins,
                        ties,
                    ),
                )
            )
            row["error_change_pct"] = 100 * diff / left if error else ""
            row["passes"] = ""
            if group == "all" and stage == "augmented":
                if error:
                    row["passes"] = bool(right <= (1 + MAX_ERROR_GROWTH) * left)
                elif q == 0.05:
                    row["passes"] = bool(right >= left - MAX_R2_DROP)
            yield row


def main():
    audit_design()
    low = reference_barriers() < THRESHOLD
    masks = {"all": np.ones_like(low), "below_2kBT": low, "rest": ~low}
    rows = [r for stage in RUNS for r in summarize(stage, masks)]
    with (NARROW / "width_comparison.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    criteria = {r["metric"]: r["passes"] for r in rows if r["passes"] != ""}
    if len(criteria) != 9:
        raise ValueError("Expected a P5 criterion and eight parameter checks")
    wide, narrow = [read_run("augmented", root) for root in (DEST, NARROW)]
    improved = narrow["current_r2"] > wide["current_r2"]
    worse = abs(narrow["error_schottky_barrier"]) > abs(wide["error_schottky_barrier"])
    result = {
        "reference_width": 2048,
        "candidate_width": 176,
        "stage": "augmented",
        "max_r2_p05_drop": MAX_R2_DROP,
        "max_relative_medae_increase": MAX_ERROR_GROWTH,
        "criteria": criteria,
        "candidate": all(criteria.values()),
        "diagnostic_only": {
            "n_current_improved": int(improved.sum()),
            "n_current_improved_barrier_worse": int((improved & worse).sum()),
        },
    }
    output = json.dumps(result, indent=2, allow_nan=False) + "\n"
    (NARROW / "decision.json").write_text(output, encoding="utf8")
    print(output)


if __name__ == "__main__":
    main()
