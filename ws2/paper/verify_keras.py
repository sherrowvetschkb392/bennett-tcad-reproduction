"""Independently interpolate test curves and check Keras against NumPy."""

import os
import tempfile
from pathlib import Path

os.environ["KERAS_BACKEND"] = "tensorflow"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "4")
import csv
import io
import json
from zipfile import ZipFile

import keras
import numpy as np
from keras import layers as L
from scipy.interpolate import interp1d

from ws2.paper.inverse import convert
from ws2.paper.recheck import ARCHIVE, FLOOR, OUT, V, check_archive


def main():
    check_archive()
    net = keras.Sequential(
        [
            keras.Input(shape=(8,)),
            L.Dense(1024, activation="tanh"),
            L.Reshape((32, 32)),
            L.GRU(512, return_sequences=True),
            L.LayerNormalization(),
            L.Dense(4, activation="tanh"),
        ]
    )
    limits = json.loads((OUT / "scaling.json").read_text(encoding="utf8"))
    curves = np.load(OUT / "curves.npz")
    inverse_scale = json.loads(
        (OUT / "inverse_summary.json").read_text(encoding="utf8")
    )
    checks = {}
    with ZipFile(ARCHIVE) as z:
        prefix = z.namelist()[0]
        params = []
        x = np.empty_like(curves["reference"])
        for i in range(1000):
            loc = prefix + f"data/raw/TEST_{25000 + i}/"
            rows = z.read(loc + "variables.csv").decode().splitlines()
            params.append([float(v) for _, v in csv.reader(rows, delimiter="=")])
            for j, vd in enumerate(("0.1", "1.0")):
                f = io.BytesIO(z.read(loc + f"IdVg_Vds={vd}.csv"))
                v, a = np.loadtxt(f, delimiter=",", skiprows=1).T
                x[i, :, 2 * j] = np.maximum(interp1d(v, a)(V), FLOOR)
                x[i, :, 2 * j + 1] = np.maximum(
                    interp1d(v, np.log10(np.abs(a)))(V), np.log10(FLOOR)
                )
        np.testing.assert_allclose(curves["reference"], x, atol=1e-16, rtol=1e-10)
        y = (
            2
            * (np.array(params) - limits["pmin"])
            / (np.array(limits["pmax"]) - limits["pmin"])
            - 1
        ).astype("float32")
        for tag, name in [("1000", "NN_forward"), ("25000", "NN_forward_well_trained")]:
            with ZipFile(
                io.BytesIO(z.read(prefix + "models/" + name + ".keras"))
            ) as archive:
                with tempfile.TemporaryDirectory() as folder:
                    path = Path(folder) / "model.weights.h5"
                    path.write_bytes(archive.read("model.weights.h5"))
                    net.load_weights(path)
            pred = np.array(net(y, training=False))
            for j in range(4):
                low, high = limits["xmin"][j], limits["xmax"][j]
                pred[:, :, j] = (pred[:, :, j] + 1) * 0.5 * (high - low) + low
            per = 1 - ((pred - x) ** 2).sum(axis=1) / (
                (x - x.mean(axis=1, keepdims=True)) ** 2
            ).sum(axis=1)
            r2 = per.mean(axis=1)
            ref = np.loadtxt(
                OUT / "scores.csv",
                delimiter=",",
                skiprows=1,
                usecols=[1 if tag == "1000" else 2],
            )
            diff = float(np.max(np.abs(r2 - ref)))
            if diff > 1e-4:
                raise ValueError(f"Forward score mismatch for {tag}: {diff}")
            checks[tag] = dict(
                max_abs_score_difference=diff,
                ranked_scores=np.sort(r2)[[5, 10, 25]].tolist(),
            )
        inv = keras.Sequential(
            [
                keras.Input(shape=(32, 8)),
                L.Flatten(),
                L.Dense(2048, activation="relu"),
                L.LayerNormalization(),
                L.Dense(2048, activation="relu"),
                L.Dense(136, activation="tanh"),
            ]
        )
        with ZipFile(io.BytesIO(z.read(prefix + "models/NN_inverse.keras"))) as archive:
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "model.weights.h5"
                path.write_bytes(archive.read("model.weights.h5"))
                inv.load_weights(path)
        features = np.concatenate((x, np.gradient(x, V, axis=1)), axis=-1)
        low = np.array(inverse_scale["input_min"])
        high = np.array(inverse_scale["input_max"])
        yp = np.array(inv(2 * (features - low) / (high - low) - 1, training=False))[
            :, :8
        ]
        reconstructed = np.array(net(yp, training=False), dtype=float)
        reconstructed = (reconstructed + 1) * 0.5 * (high[:4] - low[:4]) + low[:4]
        rr = (
            1
            - ((reconstructed - x) ** 2).sum(axis=1)
            / ((x - x.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
        ).mean(axis=1)
        obs = np.loadtxt(
            OUT / "inverse_scores.csv",
            delimiter=",",
            skiprows=1,
            usecols=[1, *range(11, 19)],
        )
        err = float(np.max(np.abs(rr - obs[:, 0])))
        pmin = np.array(limits["pmin"])
        pmax = np.array(limits["pmax"])
        estimate = (yp.astype(float) + 1) * 0.5 * (pmax - pmin) + pmin
        per_param = np.abs(convert(params) - convert(estimate) - obs[:, 1:]).max(axis=0)
        err_p = float(np.max(per_param / np.abs(convert(pmax) - convert(pmin))))
        if not np.isfinite([err, err_p]).all() or err > 1e-4 or err_p > 1e-5:
            raise ValueError(f"Inverse mismatch: {err}, {err_p}")
        checks["inverse"] = dict(
            max_abs_score_difference=err,
            max_abs_parameter_difference_fraction_of_span=err_p,
        )
    report = {
        "keras": keras.__version__,
        "backend": keras.backend.backend(),
        "checks": checks,
    }
    (OUT / "keras_check.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(report)


if __name__ == "__main__":
    main()
