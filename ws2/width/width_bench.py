"""Measure the CPU cost of the two direct inverse models, independent of TCAD."""

import csv
import hashlib
import json
import platform
from time import perf_counter_ns
from zipfile import ZipFile

import h5py
import numpy as np

from ws2.paper import inverse
from ws2.paper import recheck as ref

MODELS = {
    2048: "inverse-direct-500-19700101",
    176: "inverse-w176-direct-500-19700101",
}
BATCHES = {1: 20, 64: 4}  # calls per timed block
WARMUP = 10
ROUNDS = 31
ATOL = 2e-5


def cost(width, outputs):
    """Weights including biases and LayerNorm. MACs count dense matrices only."""
    macs = width * (256 + width + outputs)
    params = macs + 4 * width + outputs
    return {
        "parameters": params,
        "fp32_bytes": params * 4,
        "dense_macs_per_device": macs,
    }


def read_weights(path, width):
    with h5py.File(path, "r") as f:
        tensors = tuple(
            f[f"layers/{name}/vars/{i}"][()]
            for name in ("dense", "layer_normalization", "dense_1", "dense_2")
            for i in (0, 1)
        )
    shapes = [
        (256, width),
        (width,),
        (width,),
        (width,),
        (width, width),
        (width,),
        (width, 136),
        (136,),
    ]
    for x, shape in zip(tensors, shapes):
        if x.shape != shape or x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError(f"Unexpected trained array in {path.name}")
    return tensors


def trim(weights):
    # Copy both slices. A view would keep the full projection alive in memory.
    return (*weights[:-2], weights[-2][:, :8].copy(), weights[-1][:8].copy())


def predict(x, weights):
    """Same dense kernel for both widths and both projection sizes."""
    w1, b1, gamma, beta, w2, b2, wo, bo = weights
    h = np.maximum(x.reshape(len(x), 256) @ w1 + b1, 0)
    h -= h.mean(axis=1, keepdims=True)
    h /= np.sqrt(np.mean(h**2, axis=1, keepdims=True) + 0.001)
    h = np.maximum((h * gamma + beta) @ w2 + b2, 0)
    return np.tanh(h @ wo + bo)


def verify(x, width, full, short, reference):
    if reference.shape != (len(x), 8) or not np.isfinite(reference).all():
        raise ValueError("Invalid reference estimates")
    for weights in (full, short):
        expected = cost(width, len(weights[-1]))
        if sum(t.nbytes for t in weights) != expected["fp32_bytes"]:
            raise ValueError("Unexpected weight footprint")

    def run(weights, batch):
        return np.vstack(
            [predict(x[i : i + batch], weights)[:, :8] for i in range(0, len(x), batch)]
        )

    checks = []
    for batch in BATCHES:
        a, b = run(full, batch), run(short, batch)
        for left, right in ((a, b), (a, reference), (b, reference)):
            np.testing.assert_allclose(left, right, atol=ATOL, rtol=0, equal_nan=False)
        checks.append(
            {
                "batch": batch,
                "max_abs_trim": float(np.max(np.abs(a - b))),
                "max_abs_full_vs_keras": float(np.max(np.abs(a - reference))),
                "max_abs_trim_vs_keras": float(np.max(np.abs(b - reference))),
            }
        )
    return checks


def measure(x, networks):
    """Warm each case and interleave the measurements to reduce timing drift."""
    rng = np.random.default_rng(19700101)
    cases = [(w, o, b) for w, o in networks for b in BATCHES]
    for w, o, b in cases:
        for _ in range(WARMUP):
            predict(x[:b], networks[w, o])
    rows = []
    for r in range(ROUNDS):
        rng.shuffle(cases)
        start = int(rng.integers(len(x) - max(BATCHES) + 1))
        for w, o, b in cases:
            inputs = x[start : start + b]
            weights = networks[w, o]
            calls = BATCHES[b]
            t0 = perf_counter_ns()
            for _ in range(calls):
                predict(inputs, weights)
            ns = perf_counter_ns() - t0
            rows.append([r + 1, start, w, o, b, calls, ns])
    return rows


def summarize(rows, width, outputs):
    report = cost(width, outputs)
    report["timings"] = []
    for batch in BATCHES:
        us = [
            duration / calls / 1000
            for _, _, w, o, b, calls, duration in rows
            if (w, o, b) == (width, outputs, batch)
        ]
        q1, median, q3 = np.quantile(us, [0.25, 0.50, 0.75])
        report["timings"].append(
            {
                "batch": batch,
                "q25_us": q1,
                "median_us": median,
                "q75_us": q3,
                "median_us_per_device": median / batch,
            }
        )
    return report


def main():
    from threadpoolctl import threadpool_info, threadpool_limits

    ref.check_archive()
    with ZipFile(ref.ARCHIVE) as z:
        curves, _, _ = ref.read_dataset(z, z.namelist()[0])
    x = np.ascontiguousarray(inverse.inverse_features(curves)[0])
    networks = {}
    reports = {}
    with threadpool_limits(limits=1, user_api="blas"):
        blas = [
            {k: rec.get(k) for k in ("internal_api", "version", "num_threads")}
            for rec in threadpool_info()
            if rec["user_api"] == "blas"
        ]
        if not blas or any(rec["num_threads"] != 1 for rec in blas):
            raise RuntimeError("A single BLAS thread is required for this benchmark")
        for width, tag in MODELS.items():
            folder = ref.BASE / ".models" / tag
            full = read_weights(folder / "final.weights.h5", width)
            short = trim(full)
            keras_pred = np.load(folder / "estimates.npy", allow_pickle=False)
            networks[width, 136], networks[width, 8] = full, short
            reports[str(width)] = {
                "checkpoint": tag,
                "weights_sha256": hashlib.sha256(
                    b"".join(w.tobytes() for w in full)
                ).hexdigest(),
                "agreement": verify(x, width, full, short, keras_pred),
            }
        rows = measure(x, networks)
    for w, o in networks:
        reports[str(w)][str(o)] = summarize(rows, w, o)
    report = {
        "os": platform.system(),
        "cpu": platform.processor(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "blas": blas,
        "devices": len(x),
        "tolerance_abs": ATOL,
        "warmup_calls": WARMUP,
        "rounds": ROUNDS,
        "widths": reports,
    }
    ref.OUT.mkdir(exist_ok=True)
    with (ref.OUT / "width_bench.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["round", "start_index", "width", "outputs", "batch", "calls", "elapsed_ns"]
        )
        writer.writerows(rows)
    text = json.dumps(report, allow_nan=False, indent=2)
    (ref.OUT / "width_bench.json").write_text(text + "\n", encoding="utf8")
    print(text)


if __name__ == "__main__":
    main()
