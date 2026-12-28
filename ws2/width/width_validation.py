"""Re-score local inverse checkpoints on the same 75 development devices.

No training or checkpoint selection. See docs/width_validation.md for the two
ways Keras aggregated the upstream nonlinear loss during training.
"""

import argparse
import csv
import hashlib
import json
import os
from zipfile import ZipFile

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import h5py
import numpy as np

from ws2.paper import inverse
from ws2.paper import recheck as ref
from ws2.paper.score_inverse import from_checkpoint

TAG = "upstream-500-19700101"
WIDTHS = (2048, 176)
STAGES = {
    "direct": ("direct", "final", "training"),
    "synthetic": ("augmented", "pretraining", None),
    "augmented": ("augmented", "final", "finetuning"),
}


def read_dev():
    ref.check_archive()
    with ZipFile(ref.ARCHIVE) as z:
        x, y, keys = ref.read_dataset(z, z.namelist()[0])
    if keys != [p[0] for p in inverse.PARAMETERS]:
        raise ValueError("Unexpected parameter order")
    with (ref.OUT / TAG / "split.csv").open(encoding="utf8", newline="") as f:
        dev = [int(r["device"]) for r in csv.DictReader(f) if r["partition"] == "dev"]
    np.testing.assert_array_equal(
        dev, np.random.RandomState(19700101).permutation(25000)[425:500]
    )
    # Match the global scaling used to fit these checkpoints. Only the
    # development rows, in their original order, enter the loss.
    _, lo, hi = inverse.inverse_features(x)
    raw = np.concatenate((x[dev], np.gradient(x[dev], ref.V, axis=1)), axis=2)
    xs = 2 * (raw - lo) / (hi - lo) - 1
    ys = 2 * (y[dev] - y.min(axis=0)) / np.ptp(y, axis=0) - 1
    return xs.astype(np.float32), ys.astype(np.float32)


def training_forward():
    with h5py.File(ref.BASE / ".models" / TAG / "final.weights.h5", "r") as f:
        weights = [
            [f[f"layers/{name}/vars/{i}"][()] for i in range(count)]
            for name, count in (
                ("dense", 2),
                ("gru/cell", 3),
                ("layer_normalization", 2),
                ("dense_1", 2),
            )
        ]
    digest = hashlib.sha256()
    for layer in weights:
        for array in layer:
            digest.update(array.tobytes())
    return weights, digest.hexdigest()


def losses_by_device(y, estimates, x, prediction):
    # Preserve the original loss's three channel joins when differencing.
    p = np.mean((y.astype(float) - estimates) ** 2, axis=1)
    residual = (x[:, :, :4].astype(float) - prediction).transpose(0, 2, 1)
    residual = residual.reshape(len(y), -1)
    c = sum(np.mean(np.diff(residual, n=j, axis=1) ** 2, axis=1) for j in (0, 1, 2))
    return p, c


def aggregate(p, c, batch):
    """Keras averages scalar batch losses weighted by the actual batch size."""
    total = 0.0
    for start in range(0, len(p), batch):
        a, b = p[start : start + batch], c[start : start + batch]
        total += len(a) * np.sqrt(a.mean() * b.mean())
    return float(total / len(p))


def audit(width, data, forward, digest, *, run=None):
    x, y = data
    prefix = "" if width == 2048 else f"w{width}-"
    for stage, (variant, checkpoint, phase) in STAGES.items():
        if run and variant == "direct":
            continue
        folder = ref.BASE / ".models" / f"inverse-{prefix}{variant}-500-19700101"
        if run:
            folder = run
        report = json.loads((folder / "report.json").read_text(encoding="utf8"))
        if (
            report["fixed_forward_sha256"] != digest
            or report["forward_tag"] != TAG
            or report["smoke_test_only"]
            or report["variant"] != variant
            or report.get("hidden_width", 2048) != width
        ):
            raise ValueError(f"Wrong training data or checkpoint in {folder}")
        path = folder / (checkpoint + ".weights.h5")
        with h5py.File(path, "r") as f:
            if f["layers/dense_1/vars/0"].shape != (width, width):
                raise ValueError("Incorrect hidden-layer width")
        estimates = from_checkpoint(path, x)
        p, c = losses_by_device(y, estimates, x, ref.forward(estimates, forward))
        full, batched = aggregate(p, c, len(x)), aggregate(p, c, 32)
        if not np.isfinite([full, batched]).all() or full + 1e-12 < batched:
            raise ArithmeticError("Inconsistent development losses")
        # Pretraining's original validation was synthetic. It cannot supply
        # a comparable minimum for this physical development set.
        logged = ""
        if phase:
            with (folder / "epochs.csv").open(encoding="utf8", newline="") as f:
                logged = min(
                    float(r["val_loss"])
                    for r in csv.DictReader(f)
                    if r["phase"] == phase
                )
        yield {
            "width": width,
            "stage": stage,
            "dev_count": len(x),
            "parameter_mse": p.mean(),
            "curve_loss": c.mean(),
            "loss_75": full,
            "loss_32": batched,
            "gap": full - batched,
            "fit_min_75": logged,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--width",
        type=int,
        choices=WIDTHS,
        help="Preview just one width on stdout without replacing the full CSV",
    )
    width = parser.parse_args().width
    data = read_dev()
    forward, digest = training_forward()
    rows = [
        row
        for w in ([width] if width else WIDTHS)
        for row in audit(w, data, forward, digest)
    ]
    for row in rows:
        print(row)
    if width is None:
        with (ref.OUT / "width_validation.csv").open(
            "w", newline="", encoding="utf8"
        ) as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
