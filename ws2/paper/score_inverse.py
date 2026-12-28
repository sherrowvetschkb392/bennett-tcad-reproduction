"""Score fresh inverse fits, or replay their stored outputs without TensorFlow."""

import argparse
import csv
import hashlib
import json
import os
import shutil
from zipfile import ZipFile

os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")
import h5py
import numpy as np

from ws2.paper import inverse as inv
from ws2.paper import recheck as ref
from ws2.paper.paper_checks import parameter_check
from ws2.paper.sensitivity import THRESHOLD

DEST = ref.OUT / "inverse_500"
NARROW = ref.OUT / "inverse_w176_500"
EXTENDED = ref.OUT / "inverse_w176_extended"
IDS = [f"TEST_{i}" for i in range(25000, 26000)]
NAMES = [row[1] for row in inv.PARAMETERS]
RUNS = {"direct": "direct", "synthetic": "augmented", "augmented": "augmented"}


def load_reference():
    ref.check_archive()
    with ZipFile(ref.ARCHIVE) as archive:
        root = archive.namelist()[0]
        curves, params, keys = ref.read_dataset(archive, root)
        evaluator = ref.read_weights(archive, root, "NN_forward_well_trained")
    if keys != [row[0] for row in inv.PARAMETERS]:
        raise ValueError("Parameter order mismatch")
    features, low, high = inv.inverse_features(curves)
    return curves[-ref.TEST_N :], params, features, low[:4], high[:4], evaluator


def read_predictions(folder):
    with (folder / "estimates.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.reader(f))
    if rows[0] != ["device", *NAMES] or [r[0] for r in rows[1:]] != IDS:
        raise ValueError("Wrong feature order or split in estimates.csv")
    return np.array([r[1:] for r in rows[1:]], dtype=np.float32)


def from_checkpoint(path, features):
    with h5py.File(path, "r") as f:
        weights = [
            (f[f"layers/{layer}/vars/0"][()], f[f"layers/{layer}/vars/1"][()])
            for layer in ("dense", "layer_normalization", "dense_1", "dense_2")
        ]
    return inv.inverse(features, weights)


def evaluate(estimates, data):
    truth, params, _, lo, hi, evaluator = data
    if (
        estimates.shape != (len(IDS), 8)
        or not np.isfinite(estimates).all()
        or np.max(np.abs(estimates)) > 1
    ):
        raise ValueError("Expected normalized predictions on exactly 1,000 devices")
    scaled = ref.forward(estimates, evaluator).astype(float)
    pred = (scaled + 1) * 0.5 * (hi - lo) + lo
    current, channels = ref.score(truth, pred)
    deriv, _ = ref.score(np.gradient(truth, axis=1), np.gradient(pred, axis=1))
    pmin, pmax = params.min(axis=0), params.max(axis=0)
    actual = inv.convert(params[-ref.TEST_N :])
    estimated = inv.convert(pmin + (estimates.astype(float) + 1) * 0.5 * (pmax - pmin))
    errors = actual - estimated
    if not all(np.isfinite(x).all() for x in (current, deriv, errors)):
        raise ArithmeticError("Non-finite scores")
    return current, channels, deriv, errors, actual[:, 1]


def groups(barrier, err, current):
    # Exploratory cutoff at twice k_B T in meV, not a threshold fitted to the data.
    cutoff = THRESHOLD
    report = {"cutoff_meV": cutoff}
    for label, mask in [("low", barrier < cutoff), ("rest", barrier >= cutoff)]:
        report[label] = {
            "n": int(mask.sum()),
            "medae_meV": float(np.median(np.abs(err[mask]))),
            "median_r2": float(np.median(current[mask])),
        }
    return report


def run(name, data, replay, width=2048, extended=False):
    if width not in (176, 2048):
        raise ValueError("Unsupported inverse width")
    folder = (DEST if width == 2048 else NARROW) / name
    prefix = "inverse" if width == 2048 else "inverse-w176"
    work = ref.BASE / ".models" / f"{prefix}-{RUNS[name]}-500-19700101"
    if extended:
        if width != 176 or name == "direct":
            raise ValueError("Only the narrow pretraining run has a continuation")
        folder = EXTENDED / name
        work = ref.BASE / ".models" / "inverse-w176-extended-500-19700101"
    if replay:
        estimates = read_predictions(folder)
    else:
        report = json.loads((work / "report.json").read_text(encoding="utf8"))
        if report["smoke_test_only"] or report["variant"] != RUNS[name]:
            raise ValueError("Wrong training mode")
        if report.get("hidden_width", 2048) != width:
            raise ValueError("Unexpected inverse width")
        if ("continuation" in report) != extended:
            raise ValueError("Wrong training budget")
        ckpt = "pretraining" if name == "synthetic" else "final"
        independent = from_checkpoint(work / (ckpt + ".weights.h5"), data[2])
        estimates = independent
        if name != "synthetic":
            estimates = np.load(work / "estimates.npy", allow_pickle=False)
            np.testing.assert_allclose(estimates, independent, atol=2e-5, rtol=0)
            report["max_abs_keras_numpy"] = float(np.abs(estimates - independent).max())

    current, channels, deriv, errors, phi = evaluate(estimates, data)
    summary = {
        "stage": name,
        "current_r2": inv.summarize(current),
        "derivative_r2_diagnostic": inv.summarize(deriv),
        "barrier_by_true_value": groups(phi, errors[:, 1], current),
        "barrier_with_5p01_eV_reference": groups(phi + 10, errors[:, 1], current),
        "forward_evaluator": "NN_forward_well_trained.keras",
        "new_sentaurus_runs": 0,
    }
    print(name, summary["current_r2"], summary["barrier_by_true_value"])
    if replay:
        with (folder / "test.csv").open(encoding="utf8", newline="") as f:
            rows = list(csv.reader(f))[1:]
        if [r[0] for r in rows] != IDS:
            raise ValueError("Device order mismatch")
        stored = np.array([r[1:] for r in rows], dtype=float)
        np.testing.assert_allclose(
            stored[:, :6], np.c_[current, deriv, channels], atol=1e-5, rtol=0
        )
        np.testing.assert_allclose(stored[:, 6:], errors, atol=1e-9, rtol=0)
        print(name, "replay verified on all 1000 devices")
        return

    folder.mkdir(parents=True, exist_ok=True)
    if RUNS[name] == "augmented":
        # Link the two snapshots even if somebody regenerates only one folder.
        summary["pretraining_sha256"] = hashlib.sha256(
            (work / "pretraining.weights.h5").read_bytes()
        ).hexdigest()
    if name != "synthetic":
        prior = np.loadtxt(work / "scores.csv", skiprows=1)
        np.testing.assert_allclose(prior, current, atol=1e-5, rtol=0)
        shutil.copyfile(work / "epochs.csv", folder / "epochs.csv")
        (folder / "training.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )
    with (folder / "estimates.csv").open("w", encoding="utf8", newline="") as f:
        write = csv.writer(f, lineterminator="\n")
        write.writerow(["device", *NAMES])
        write.writerows((device, *row) for device, row in zip(IDS, estimates))
    np.testing.assert_array_equal(read_predictions(folder), estimates)
    with (folder / "test.csv").open("w", encoding="utf8", newline="") as f:
        write = csv.writer(f, lineterminator="\n")
        write.writerow(
            [
                "device",
                "current_r2",
                "derivative_r2",
                *inv.CHANNELS,
                *("error_" + k for k in NAMES),
            ]
        )
        values = np.c_[current, deriv, channels, errors]
        write.writerows((device, *row) for device, row in zip(IDS, values))
    summary.update(parameter_check(errors, folder / "parameters.csv"))
    summary["test_rows_sha256"] = hashlib.sha256(
        (folder / "test.csv").read_text(encoding="utf8").encode()
    ).hexdigest()
    (folder / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, choices=(176, 2048), default=2048)
    parser.add_argument("--extended", action="store_true")
    parser.add_argument("--stage", choices=[*RUNS, "all"], default="all")
    parser.add_argument(
        "--replay",
        action="store_true",
        help="Verify committed estimates using NumPy and the upstream archive",
    )
    args = parser.parse_args()
    data = load_reference()
    stages = ["synthetic", "augmented"] if args.extended else list(RUNS)
    for stage in stages if args.stage == "all" else [args.stage]:
        run(stage, data, args.replay, args.width, args.extended)
