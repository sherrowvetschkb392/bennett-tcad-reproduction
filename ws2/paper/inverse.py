"""Re-evaluate the released inverse network and its surrogate round trip.

References in docs/inverse.md.  No training, plotting or fresh TCAD calls.
Only numeric arrays and architecture metadata are read from Keras archives.
"""

import csv
import io
import json
import os
from zipfile import ZipFile

os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")
import h5py
import numpy as np

from ws2.paper import recheck as ref

# Output names and units follow demo/test_inverse/test_inverse_1_param-extract.py.
# The final two columns convert each raw parameter to displayed units as a*x+b.
PARAMETERS = (
    ("mobility", "mobility", "cm^2/(V s)", 1, 0),
    ("chi0", "schottky_barrier", "meV", -1000, 5000),
    ("DOSpeak", "effective_dos", "1e13 cm^-2", 6.15e-8 / 1e13, 0),
    ("DonorConc", "donor_peak", "1e13 cm^-2 eV^-1", 1 / 1e13, 0),
    ("DonorEmid", "donor_mid", "meV", 1000, 0),
    ("DonorEsig", "donor_width", "meV", 1000, 0),
    ("bandtailconc", "acceptor_tail_peak", "1e13 cm^-2 eV^-1", 6.15e-8 / 1e13, 0),
    ("bandtailwidth", "acceptor_tail_width", "meV", 1000, 0),
)
CHANNELS = ("id_0p1V", "log10_id_0p1V", "id_1p0V", "log10_id_1p0V")


def inverse_weights(archive, root):
    """Check the pinned architecture before reading its four sets of weights."""
    data = archive.read(root + "models/NN_inverse.keras")
    with ZipFile(io.BytesIO(data)) as model:
        layers = json.loads(model.read("config.json"))["config"]["layers"]
        types = [layer["class_name"] for layer in layers]
        if types != [
            "InputLayer",
            "Flatten",
            "Dense",
            "LayerNormalization",
            "Dense",
            "Dense",
        ]:
            raise ValueError("Unexpected inverse architecture")
        cfg = [layer["config"] for layer in layers]
        dense = [(cfg[i]["units"], cfg[i]["activation"]) for i in (2, 4, 5)]
        if (
            cfg[0]["batch_shape"][1:] != [32, 8]
            or cfg[1]["data_format"] != "channels_last"
            or dense != [(2048, "relu"), (2048, "relu"), (136, "tanh")]
            or cfg[3]["axis"] != [-1]
            or cfg[3]["epsilon"] != 0.001
        ):
            raise ValueError("Unexpected inverse layer configuration")
        with h5py.File(io.BytesIO(model.read("model.weights.h5")), "r") as f:
            return [
                (f[f"layers/{layer}/vars/0"][()], f[f"layers/{layer}/vars/1"][()])
                for layer in ("dense", "layer_normalization", "dense_1", "dense_2")
            ]


def inverse_features(currents):
    """Original global scaling across devices, with only test rows returned."""
    grad = np.gradient(currents, ref.V, axis=1)
    lows = np.concatenate([a.min(axis=(0, 1)) for a in (currents, grad)])
    highs = np.concatenate([a.max(axis=(0, 1)) for a in (currents, grad)])
    x = np.concatenate((currents[-ref.TEST_N :], grad[-ref.TEST_N :]), axis=2)
    if np.any(highs <= lows) or not np.isfinite(x).all():
        raise ValueError("Invalid feature ranges")
    scaled = 2 * (x - lows) / (highs - lows) - 1
    return scaled.astype(np.float32), lows, highs


def inverse(features, weights):
    """Extract the eight normalized parameters used by the authors at inference."""
    (w1, b1), (gain, shift), (w2, b2), (wo, bo) = weights
    h = np.maximum(features.reshape(len(features), -1) @ w1 + b1, 0)
    h -= h.mean(axis=1, keepdims=True)
    h /= np.sqrt(np.mean(h**2, axis=1, keepdims=True) + 0.001)
    h = np.maximum((h * gain + shift) @ w2 + b2, 0)
    return np.tanh(h @ wo[:, :8] + bo[:8])


def convert(params):
    a, b = np.array([row[3:] for row in PARAMETERS]).T
    return params * a + b


def summarize(values):
    return {
        "median": float(np.median(values)),
        "p05_linear": float(np.quantile(values, 0.05)),
        "p05_author_index": float(np.sort(values)[int(0.05 * len(values))]),
        "n_below_0.95": int((values < 0.95).sum()),
    }


def main():
    ref.check_archive()
    with ZipFile(ref.ARCHIVE) as archive:
        root = archive.namelist()[0]
        curves, params, keys = ref.read_dataset(archive, root)
        if keys != [row[0] for row in PARAMETERS]:
            raise ValueError("Unexpected parameter order")
        features, low, high = inverse_features(curves)
        estimates = inverse(features, inverse_weights(archive, root))
        prediction = ref.forward(
            estimates, ref.read_weights(archive, root, "NN_forward_well_trained")
        )

    truth = curves[-ref.TEST_N :]
    reconstruction = (prediction.astype(np.float64) + 1) * 0.5 * (
        high[:4] - low[:4]
    ) + low[:4]
    current, current_channels = ref.score(truth, reconstruction)
    # utils_testing.test_model_inverse_current uses index differences for this
    # optional diagnostic. On a uniform grid the voltage step cancels in R².
    derivative, derivative_channels = ref.score(
        np.gradient(truth, axis=1), np.gradient(reconstruction, axis=1)
    )
    pmin, pmax = params.min(axis=0), params.max(axis=0)
    physical = (estimates.astype(np.float64) + 1) * 0.5 * (pmax - pmin) + pmin
    errors = convert(params[-ref.TEST_N :]) - convert(physical)
    if not all(np.isfinite(a).all() for a in (errors, current, derivative)):
        raise ValueError("Non-finite parameter error or R²")

    ref.OUT.mkdir(exist_ok=True)
    with (ref.OUT / "inverse_parameters.csv").open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "source_key",
                "parameter",
                "unit",
                "median_absolute_error",
                "std_error_ddof0",
                "mean_absolute_error",
            ]
        )
        for (key, name, unit, _, _), error in zip(PARAMETERS, errors.T):
            writer.writerow(
                [
                    key,
                    name,
                    unit,
                    np.median(np.abs(error)),
                    np.std(error),
                    np.mean(np.abs(error)),
                ]
            )

    with (ref.OUT / "inverse_scores.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "device",
                "current_r2",
                "derivative_r2",
                *(f"current_r2_{c}" for c in CHANNELS),
                *(f"derivative_r2_{c}" for c in CHANNELS),
                *(f"error_{row[1]}" for row in PARAMETERS),
            ]
        )
        for i in range(ref.TEST_N):
            writer.writerow(
                [
                    f"TEST_{25000 + i}",
                    current[i],
                    derivative[i],
                    *current_channels[i],
                    *derivative_channels[i],
                    *errors[i],
                ]
            )

    report = {
        "source_commit": root.rstrip("/").split("-")[-1],
        "test_count": len(errors),
        "inverse_checkpoint": "NN_inverse.keras",
        "forward_checkpoint": "NN_forward_well_trained.keras",
        "new_sentaurus_runs": 0,
        "current_r2": summarize(current),
        "derivative_r2_diagnostic": summarize(derivative),
        "error_convention": "reference minus estimate in inverse_parameters.csv units",
        "input_min": low.tolist(),
        "input_max": high.tolist(),
    }
    result = json.dumps(report, indent=2, allow_nan=False)
    (ref.OUT / "inverse_summary.json").write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
