"""Use the eight-output WS2 inverse network on two transfer sweeps."""

import argparse
import io
import json
import os
from pathlib import Path
from zipfile import ZipFile

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

from ws2.paper.inverse import PARAMETERS, convert, inverse
from ws2.paper.recheck import ARCHIVE, BASE, FLOOR, V, check_archive

MODEL = BASE / "models" / "ws2_w176.npz"
KEYS = ("w1", "b1", "gamma", "beta", "w2", "b2", "wo", "bo")
SHAPES = ((256, 176), (176,), (176,), (176,), (176, 176), (176,), (176, 8), (8,))


def load_model(path=MODEL):
    with np.load(path, allow_pickle=False) as z:
        tensors = [z[k] for k in KEYS]
        bounds = [z[k] for k in ("xl", "xh", "pl", "ph")]
    for t, shape in zip(tensors, SHAPES):
        if t.shape != shape or t.dtype != np.float32 or not np.isfinite(t).all():
            raise ValueError("Expected finite float32 tensors for the 176-unit model")
    if any(t.shape != (8,) or not np.isfinite(t).all() for t in bounds):
        raise ValueError("Expected eight scaling bounds")
    if any(np.any(lo >= hi) for lo, hi in (bounds[:2], bounds[2:])):
        raise ValueError("Degenerate scaling")
    return list(zip(tensors[::2], tensors[1::2])), *bounds


def parse_sweep(raw):
    """Two numeric columns after a single header, in increasing or decreasing Vgs."""
    rows = np.loadtxt(io.BytesIO(raw), delimiter=",", skiprows=1, ndmin=2)
    if rows.shape[1] != 2 or len(rows) < 2 or not np.isfinite(rows).all():
        raise ValueError("CSV requires two finite numeric columns: Vgs, Id")
    v, current = rows.T
    if np.all(np.diff(v) < 0):
        v, current = v[::-1], current[::-1]
    if not np.all(np.diff(v) > 0):
        raise ValueError("Provide one monotone sweep without duplicate Vgs")
    if v[0] > V[0] or v[-1] < V[-1]:
        raise ValueError("Sweep must cover -5.9 to 49.9 V without extrapolation")
    linear = np.maximum(np.interp(V, v, current), FLOOR)
    with np.errstate(divide="ignore", invalid="ignore"):
        logged = np.interp(V, v, np.log10(np.abs(current)))
    if np.isnan(logged).any():
        raise ValueError("Undefined log-current interpolation near a zero")
    return linear, np.maximum(logged, np.log10(FLOOR))


def features(low_bias, high_bias):
    x = np.column_stack((*parse_sweep(low_bias), *parse_sweep(high_bias)))
    return np.c_[x, np.gradient(x, V, axis=0)]


def predict(batch, model):
    weights, xl, xh, pl, ph = model
    if batch.ndim != 3 or batch.shape[1:] != (32, 8) or not np.isfinite(batch).all():
        raise ValueError("Expected a batch of 32 by 8 features")
    scaled = 2 * (batch - xl) / (xh - xl) - 1
    outside = np.any(np.abs(scaled) > 1 + 1e-6, axis=(1, 2))
    estimates = inverse(scaled.astype(np.float32), weights)
    physical = convert(pl + (estimates.astype(float) + 1) * 0.5 * (ph - pl))
    if not np.isfinite(physical).all():
        raise ValueError("Invalid prediction")
    return estimates, physical, outside


def read_example(archive, name):
    if not (name.startswith("TEST_25") and len(name) == 10 and name[-3:].isdigit()):
        raise ValueError("Example must be TEST_25000 through TEST_25999")
    folder = archive.infolist()[0].filename + "data/raw/" + name + "/"
    return features(
        *(archive.read(folder + f"IdVg_Vds={v}.csv") for v in ("0.1", "1.0"))
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--device", help="Example ID in the pinned archive, e.g. TEST_25000"
    )
    source.add_argument("--csv", nargs=2, type=Path, metavar=("VDS_0.1", "VDS_1.0"))
    args = parser.parse_args()
    if args.device:
        check_archive()
        with ZipFile(ARCHIVE) as z:
            x = read_example(z, args.device)
    else:
        x = features(*(p.read_bytes() for p in args.csv))
    _, values, outside = predict(x[None, ...], load_model())
    print(
        json.dumps(
            {
                "device": args.device or "user_sweeps",
                "model": "WS2 w176 augmented, simulation study",
                "outside_global_feature_bounds": bool(outside[0]),
                "estimates": {
                    key: {"value": value, "unit": unit}
                    for (_, key, unit, *_), value in zip(PARAMETERS, values[0])
                },
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
