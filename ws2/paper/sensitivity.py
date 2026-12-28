"""Local Schottky-barrier response of the released forward surrogate."""

import csv
import json
from zipfile import ZipFile

from ws2.paper import recheck as ref

# isort: split
import numpy as np

from ws2.paper import inverse as inv
from ws2.paper.probe_barrier import distance

TEMPERATURE_K = 300.0
KB_MEV_K = 0.08617333262
THRESHOLD = 2 * KB_MEV_K * TEMPERATURE_K
STEPS_MEV = (5.0, 2.5)
PHI = next(i for i, row in enumerate(inv.PARAMETERS) if row[0] == "chi0")
SLOPE, OFFSET = inv.PARAMETERS[PHI][3:]


def shift(raw, step_mev):
    """Move the barrier in meV, changing only electron affinity in eV."""
    moved = raw.copy()
    moved[:, PHI] += step_mev / SLOPE
    return moved


def classify(raw, lower, upper):
    outside = ((raw < lower) | (raw > upper)).any(axis=1)
    phi = raw[:, PHI] * SLOPE + OFFSET
    lo, hi = sorted((lower[PHI] * SLOPE + OFFSET, upper[PHI] * SLOPE + OFFSET))
    return np.select(
        [
            outside,
            phi - max(STEPS_MEV) < lo,
            phi + max(STEPS_MEV) > hi,
            phi < THRESHOLD,
        ],
        ["outside_at_center", "low_boundary", "high_boundary", "below_2kBT"],
        default="at_or_above_2kBT",
    )


def sensitivity(predict, raw, truth, step_mev):
    plus = predict(shift(raw, step_mev))
    minus = predict(shift(raw, -step_mev))
    return distance(truth, plus, minus) / (2 * step_mev)


def quartiles(values):
    q = np.quantile(values, [0.25, 0.5, 0.75])
    return dict(zip(("p25", "median", "p75"), q.tolist()))


def main():
    ref.check_archive()
    with ZipFile(ref.ARCHIVE) as archive:
        root = archive.namelist()[0]
        curves, params, keys = ref.read_dataset(archive, root)
        if keys != [row[0] for row in inv.PARAMETERS]:
            raise ValueError("Unexpected parameter order")
        weights = ref.read_weights(archive, root, "NN_forward_well_trained")

    # Match checkpoint scaling but enforce support using only the training pool.
    pool, raw = params[: -ref.TEST_N], params[-ref.TEST_N :]
    lower, upper = pool.min(axis=0), pool.max(axis=0)
    pmin, pmax = params.min(axis=0), params.max(axis=0)
    xmin, xmax = curves.min(axis=(0, 1)), curves.max(axis=(0, 1))

    def predict(moved):
        if np.any((moved < lower) | (moved > upper)):
            raise ValueError("Perturbation outside training marginal ranges")
        scaled = 2 * (moved - pmin) / (pmax - pmin) - 1
        output = ref.forward(scaled, weights).astype(float)
        return (output + 1) * 0.5 * (xmax - xmin) + xmin

    phi = inv.convert(raw)[:, PHI]
    group = classify(raw, lower, upper)
    labels = ("below_2kBT", "at_or_above_2kBT")
    keep = np.isin(group, labels)
    truth = curves[-ref.TEST_N :][keep]
    full, half = [sensitivity(predict, raw[keep], truth, h) for h in STEPS_MEV]
    if not np.isfinite([full, half]).all() or (full <= 0).any() or (half <= 0).any():
        raise ArithmeticError("Invalid sensitivity")

    ref.OUT.mkdir(exist_ok=True)
    with (ref.OUT / "sensitivity.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "device",
                "reference_meV",
                "group",
                "s_h5_per_meV",
                "s_h2p5_per_meV",
                "outside_at_center_keys",
            ]
        )
        results = iter(zip(full, half))
        for i, name in enumerate(group):
            pair = next(results) if keep[i] else ("", "")
            outside = np.flatnonzero((raw[i] < lower) | (raw[i] > upper))
            reason = ",".join(keys[j] for j in outside)
            writer.writerow([f"TEST_{len(pool) + i}", phi[i], name, *pair, reason])

    bounds = inv.convert(pool)[:, PHI]
    report = {
        "source_commit": root.rstrip("/").split("-")[-1],
        "forward_checkpoint": "NN_forward_well_trained.keras",
        "new_sentaurus_runs": 0,
        "temperature_K": TEMPERATURE_K,
        "threshold_meV": THRESHOLD,
        "training_barrier_range_meV": [float(bounds.min()), float(bounds.max())],
        "training_pool": len(pool),
        "test_count": len(raw),
        "included": int(keep.sum()),
        "exclusions": {
            tag: int((group == tag).sum())
            for tag in ("outside_at_center", "low_boundary", "high_boundary")
        },
        "groups": {},
    }
    for label in labels:
        selected = group[keep] == label
        report["groups"][label] = {
            "n": int(selected.sum()),
            "s_h5_per_meV": quartiles(full[selected]),
            "s_h2p5_per_meV": quartiles(half[selected]),
            "median_abs_relative_change": float(
                np.median(np.abs(half[selected] / full[selected] - 1))
            ),
        }
    result = json.dumps(report, indent=2, allow_nan=False)
    (ref.OUT / "sensitivity.json").write_text(result + "\n", encoding="utf8")
    print(result)


if __name__ == "__main__":
    main()
