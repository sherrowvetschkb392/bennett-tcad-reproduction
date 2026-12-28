"""Export the final narrow model or check the distributed numeric artifact."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from ws2.paper import recheck as ref
from ws2.width.compact import KEYS, MODEL, load_model, predict, read_example
from ws2.paper.score_inverse import IDS, NARROW, read_predictions
from ws2.width.width_bench import read_weights, trim

RECORD = NARROW / "compact.json"


def validate(path):
    model = load_model(path)
    ref.check_archive()
    with ZipFile(ref.ARCHIVE) as z:
        batch = np.stack([read_example(z, device) for device in IDS])
    pred, _, outside = predict(batch, model)
    single = np.vstack([predict(x[None, ...], model)[0] for x in batch])
    expected = read_predictions(NARROW / "augmented")
    for arr in pred, single:
        np.testing.assert_allclose(arr, expected, atol=2e-5, rtol=0, equal_nan=False)
    return {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "size_bytes": path.stat().st_size,
        "n_parameters": sum(t.size for pair in model[0] for t in pair),
        "n_test": len(batch),
        "max_abs_batch_vs_keras": float(np.abs(pred - expected).max()),
        "max_abs_single_vs_keras": float(np.abs(single - expected).max()),
        "outside_global_feature_bounds": int(outside.sum()),
    }


def export():
    checkpoint = (
        ref.BASE / ".models/inverse-w176-augmented-500-19700101/final.weights.h5"
    )
    tensors = trim(read_weights(checkpoint, 176))
    params = json.loads((ref.OUT / "scaling.json").read_text(encoding="utf8"))
    curves = json.loads((ref.OUT / "inverse_summary.json").read_text(encoding="utf8"))
    MODEL.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=MODEL.parent) as temp:
        path = Path(temp) / MODEL.name
        np.savez_compressed(
            path,
            **dict(zip(KEYS, tensors)),
            xl=curves["input_min"],
            xh=curves["input_max"],
            pl=params["pmin"],
            ph=params["pmax"],
        )
        report = validate(path)
        path.replace(MODEL)
    RECORD.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify", action="store_true", help="Only check the packaged output"
    )
    args = parser.parse_args()
    if args.verify:
        result = validate(MODEL)
        if result["sha256"] != json.loads(RECORD.read_text(encoding="utf8"))["sha256"]:
            raise ValueError("The model differs from the recorded artifact")
    else:
        result = export()
    print(json.dumps(result, indent=2))
