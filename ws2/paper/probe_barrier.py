"""Counterfactual barrier swaps with the two released networks, no new TCAD."""

import csv
import json
from zipfile import ZipFile

# Initialize the same local dependency path and BLAS settings as recheck.
from ws2.paper import recheck as ref

# isort: split
import numpy as np

from ws2.paper import inverse as inv


def variants(reference, predicted):
    """Swap chi0 on each background, holding seven other coordinates fixed."""
    index = next(i for i, row in enumerate(inv.PARAMETERS) if row[0] == "chi0")
    barrier_only = reference.copy()
    restored = predicted.copy()
    barrier_only[:, index] = predicted[:, index]
    restored[:, index] = reference[:, index]
    return {
        "reference": reference,
        "barrier_only": barrier_only,
        "predicted": predicted,
        "restored": restored,
    }


def distance(truth, first, second):
    """RMS across four channels, each scaled by its TCAD standard deviation."""
    var = truth.var(axis=1)
    if np.any(var <= 0):
        raise ValueError("Constant TCAD channel")
    return np.sqrt((((first - second) ** 2).mean(axis=1) / var).mean(axis=1))


def main():
    ref.check_archive()
    with ZipFile(ref.ARCHIVE) as archive:
        root = archive.namelist()[0]
        curves, params, keys = ref.read_dataset(archive, root)
        if keys != [row[0] for row in inv.PARAMETERS]:
            raise ValueError("Unexpected parameter order")
        features, low, high = inv.inverse_features(curves)
        predicted = inv.inverse(features, inv.inverse_weights(archive, root)).astype(
            float
        )
        weights = ref.read_weights(archive, root, "NN_forward_well_trained")

    truth = curves[-ref.TEST_N :]
    pmin = params.min(axis=0)
    span = params.max(axis=0) - pmin
    raw = params[-ref.TEST_N :]
    reference = 2 * (raw - pmin) / span - 1
    phi = keys.index("chi0")
    values = {
        "reference_meV": inv.convert(raw)[:, phi],
        "predicted_meV": inv.convert(pmin + 0.5 * (predicted + 1) * span)[:, phi],
    }
    y = {}
    for tag, p in variants(reference, predicted).items():
        out = ref.forward(p, weights).astype(float)
        y[tag] = (out + 1) * 0.5 * (high[:4] - low[:4]) + low[:4]
        values["r2_" + tag] = ref.score(truth, y[tag])[0]

    values["delta_r2_restore"] = values["r2_restored"] - values["r2_predicted"]
    values["reference_mismatch"] = distance(truth, y["reference"], truth)
    values["change_on_reference"] = distance(truth, y["reference"], y["barrier_only"])
    values["change_on_prediction"] = distance(truth, y["predicted"], y["restored"])
    if not all(np.isfinite(x).all() for x in values.values()):
        raise ArithmeticError("Non-finite swap result")

    ref.OUT.mkdir(exist_ok=True)
    with (ref.OUT / "barrier_swaps.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["device", *values])
        for i, row in enumerate(zip(*values.values()), start=len(params) - ref.TEST_N):
            writer.writerow([f"TEST_{i}", *row])

    delta = values["delta_r2_restore"]
    report = {
        "source_commit": root.rstrip("/").split("-")[-1],
        "inverse_checkpoint": "NN_inverse.keras",
        "forward_checkpoint": "NN_forward_well_trained.keras",
        "new_sentaurus_runs": 0,
        "test_count": len(truth),
        "TEST_25000": {k: float(v[0]) for k, v in values.items()},
        "median": {k: float(np.median(v)) for k, v in values.items()},
        "n_restore_improves_r2": int((delta > 0).sum()),
        "n_restore_worsens_r2": int((delta < 0).sum()),
        "n_restore_gain_above_0.001": int((delta > 0.001).sum()),
        "n_restore_drop_above_0.001": int((delta < -0.001).sum()),
        "n_reference_change_below_mismatch": int(
            (values["change_on_reference"] < values["reference_mismatch"]).sum()
        ),
    }
    result = json.dumps(report, indent=2, allow_nan=False)
    (ref.OUT / "barrier_summary.json").write_text(result + "\n", encoding="utf8")
    print(result)


if __name__ == "__main__":
    main()
