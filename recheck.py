"""Re-evaluate Bennett et al., Research (2026), DOI 10.34133/research.1103.
Reads the pinned upstream archive as data, never executes stored code.
The reference preprocessing, channel order and forward score come from
src/transistor_extract/utils_{misc,testing}.py in that archive. See README.md.
"""

import csv
import hashlib
import io
import json
import os
import sys
from pathlib import Path
from zipfile import ZipFile

BASE = Path(__file__).resolve().parent
if sys.prefix == sys.base_prefix and (BASE / ".deps").is_dir():
    sys.path.append(str(BASE / ".deps"))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")
import h5py
import numpy as np

ARCHIVE = BASE / "Bennett-908a185.zip"
DIGEST = "fbecd8279b84bef01a577e0dd519b79c31bbf1c24a213c18c6c2daa09450fbb8"
V = np.linspace(-5.9, 49.9, 32)
FLOOR = 5e-11
OUT = BASE / "results"
TEST_N = 1000


def read_dataset(z, root, *, log_floor=FLOOR):
    """Unscaled currents, parameters and keys in the original device order."""
    names = sorted(
        p[: -len("variables.csv")] for p in z.namelist() if p.endswith("/variables.csv")
    )
    expected = [f"{i:05d}" for i in range(25000)] + [
        f"TEST_{i}" for i in range(25000, 26000)
    ]
    if names != [root + "data/raw/" + name + "/" for name in expected]:
        raise ValueError("Unexpected set or order of device IDs")
    x = np.empty((len(names), len(V), 4))
    params = np.empty((len(names), 8))
    for i, folder in enumerate(names):
        if i % 5000 == 0:
            print(f"Processing {i}/{len(names)}", flush=True)
        lines = z.read(folder + "variables.csv").decode().splitlines()
        if i == 0:
            keys = [s.split("=")[0] for s in lines]
        assert [s.split("=")[0] for s in lines] == keys
        params[i] = [float(s.split("=")[1]) for s in lines]
        for j, bias in enumerate(("0.1", "1.0")):
            raw = z.read(folder + f"IdVg_Vds={bias}.csv").split(b"\n", 1)[1]
            a = np.fromstring(raw.replace(b",", b" "), sep=" ").reshape(-1, 2)
            v, current = a[np.argsort(a[:, 0], kind="stable")].T
            assert v[0] <= V[0] and v[-1] >= V[-1]
            x[i, :, 2 * j] = np.maximum(np.interp(V, v, current), FLOOR)
            with np.errstate(divide="ignore"):
                log_i = np.log10(np.abs(current))
            x[i, :, 2 * j + 1] = np.maximum(np.interp(V, v, log_i), np.log10(log_floor))
    assert np.isfinite(x).all() and np.isfinite(params).all()
    return x, params, keys


def prepare(z, root):
    # Upstream process_data.py scales before splitting. We do this only for
    # comparison to its released weights. For new work fit on training only.
    x, params, keys = read_dataset(z, root)
    # Two independent output channels per drain bias: current and log current.
    lo, hi = x.min(axis=(0, 1)), x.max(axis=(0, 1))
    pmin, pmax = params.min(axis=0), params.max(axis=0)
    p_test = 2 * (params[-TEST_N:] - pmin) / (pmax - pmin) - 1
    stats = {
        "parameters": keys,
        "pmin": pmin.tolist(),
        "pmax": pmax.tolist(),
        "xmin": lo.tolist(),
        "xmax": hi.tolist(),
    }
    return p_test, x[-TEST_N:].copy(), lo, hi, stats


def read_weights(z, root, name):
    with ZipFile(io.BytesIO(z.read(root + "models/" + name + ".keras"))) as model:
        cfg = json.loads(model.read("config.json"))["config"]["layers"]
        assert [l["class_name"] for l in cfg] == [
            "InputLayer",
            "Dense",
            "Reshape",
            "GRU",
            "LayerNormalization",
            "Dense",
        ]
        assert cfg[3]["config"]["reset_after"] and cfg[4]["config"]["epsilon"] == 0.001
        with h5py.File(io.BytesIO(model.read("model.weights.h5")), "r") as f:
            return [
                [f[f"layers/{layer}/vars/{i}"][()] for i in range(count)]
                for layer, count in (
                    ("dense", 2),
                    ("gru/cell", 3),
                    ("layer_normalization", 2),
                    ("dense_1", 2),
                )
            ]


def forward(p, weights):
    # Keras reset_after=True GRU, gate order update, reset, candidate.
    (w, b), (ix, ih, gb), (gain, shift), (wo, bo) = weights
    n = len(p)
    features = np.tanh(p.astype(np.float32) @ w + b).reshape(n, 32, 32)
    seq = ((features.reshape(-1, 32) @ ix) + gb[0]).reshape(n, 32, -1)
    state = np.zeros((n, 512), dtype=np.float32)
    outputs = []
    for i in range(32):
        rec = state @ ih + gb[1]
        gates = 1 / (1 + np.exp(-(seq[:, i, :1024] + rec[:, :1024])))
        update, reset = np.split(gates, 2, axis=1)
        cand = np.tanh(seq[:, i, 1024:] + reset * rec[:, 1024:])
        state = update * state + (1 - update) * cand
        centered = state - state.mean(axis=1, keepdims=True)
        norm = centered / np.sqrt(np.mean(centered**2, axis=1, keepdims=True) + 0.001)
        outputs.append(np.tanh((gain * norm + shift) @ wo + bo))
    return np.stack(outputs, axis=1)


def score(truth, pred):
    denominator = np.sum((truth - truth.mean(axis=1, keepdims=True)) ** 2, axis=1)
    assert np.all(denominator > 0)
    channels = 1 - np.sum((truth - pred) ** 2, axis=1) / denominator
    return channels.mean(axis=1), channels


def check_archive(path=ARCHIVE):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(part)
    if digest.hexdigest() != DIGEST:
        raise ValueError("Unexpected input archive. Check the version and SHA-256.")


def main():
    check_archive()
    OUT.mkdir(exist_ok=True)
    summary = {}
    scores, curves = {}, {}
    with ZipFile(ARCHIVE) as z:
        root = z.namelist()[0]
        p, truth, lo, hi, stats = prepare(z, root)
        for tag, key in [("1000", "NN_forward"), ("25000", "NN_forward_well_trained")]:
            y = forward(p, read_weights(z, root, key))
            pred = (y.astype(np.float64) + 1) * 0.5 * (hi - lo) + lo
            scores[tag], channels = score(truth, pred)
            curves[tag] = pred
            assert np.isfinite(channels).all()
            summary[tag] = dict(
                zip(
                    ["p05", "median", "p95"],
                    np.quantile(scores[tag], [0.05, 0.50, 0.95]).tolist(),
                )
            )
            summary[tag]["min"] = float(scores[tag].min())
            summary[tag]["unique_12dp"] = int(len(np.unique(scores[tag].round(12))))
            summary[tag]["count_below_0.95"] = int((scores[tag] < 0.95).sum())
            summary[tag]["median_per_channel"] = np.median(channels, axis=0).tolist()
        diff = scores["25000"] - scores["1000"]
        summary["higher_with_25000"] = int((diff > 0).sum())
        summary["test_count"] = len(diff)
        summary["version"] = root.rstrip("/").split("-")[-1]
    for path, obj in [("summary", summary), ("scaling", stats)]:
        (OUT / (path + ".json")).write_text(json.dumps(obj, indent=2), encoding="utf8")
    with (OUT / "scores.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["device", "r2_1000", "r2_25000", "difference"])
        writer.writerows(
            (f"TEST_{25000 + i}", a, b, b - a)
            for i, (a, b) in enumerate(zip(*scores.values()))
        )
    np.savez_compressed(
        OUT / "curves.npz",
        Vgs=V,
        reference=truth,
        pred_1000=curves["1000"],
        pred_25000=curves["25000"],
    )
    # S3 uses the larger forward model. Follow the author's plotting convention:
    # zero-based int(n*q), not an interpolated sample percentile.
    values = scores["25000"]
    order = np.argsort(values)
    with (OUT / "s3.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "percentile",
                "rank_1based",
                "device",
                "paper_v2_r2",
                "recheck_r2",
                "interpolated_r2",
            ]
        )
        for q, published in [(0.005, 0.9915), (0.01, 0.9970), (0.025, 0.9973)]:
            pos = int(TEST_N * q)
            ix = order[pos]
            writer.writerow(
                [
                    100 * q,
                    pos + 1,
                    f"TEST_{25000 + ix}",
                    f"{published:.4f}",
                    values[ix],
                    np.quantile(values, q),
                ]
            )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
