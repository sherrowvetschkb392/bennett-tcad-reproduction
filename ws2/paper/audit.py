"""Check identities, scaling boundaries and alternative interpretations of S3."""

import hashlib
import io
import json
from zipfile import ZipFile

import numpy as np

from ws2.paper.recheck import ARCHIVE, OUT, TEST_N, check_archive, read_dataset, score


def audit():
    check_archive()
    archive_models = {}
    with ZipFile(ARCHIVE) as z:
        root = z.namelist()[0]
        x, params, names = read_dataset(z, root)
        for name in ("NN_forward", "NN_forward_well_trained", "NN_inverse"):
            raw = z.read(root + "models/" + name + ".keras")
            with ZipFile(io.BytesIO(raw)) as k:
                meta = json.loads(k.read("metadata.json"))
            archive_models[name] = {**meta, "sha256": hashlib.sha256(raw).hexdigest()}
    n = len(x) - TEST_N
    distinct = len(np.unique(params, axis=0))
    boundaries = {}
    for j, name in enumerate(names):
        column = params[:, j]
        for label, fn in (("min", np.argmin), ("max", np.argmax)):
            row = int(fn(column))
            if row >= n:
                boundaries[f"{name}_{label}"] = {
                    "device": f"TEST_{row}",
                    "all": float(column[row]),
                    "without_test": float(column[fn(column[:n])]),
                }
    with np.load(OUT / "curves.npz") as curves:
        a, b = curves["reference"], curves["pred_25000"]
    np.testing.assert_allclose(x[n:], a, atol=0, rtol=1e-12)

    # The authors' test_model_forward uses four independently produced channels.
    # Replacing the log channels by log10(linear) is a sensitivity analysis.
    def recompute(arr):
        result = arr.copy()
        if (arr[:, :, ::2] <= 0).any():
            raise ArithmeticError("Nonpositive linear current")
        result[:, :, 1::2] = np.log10(arr[:, :, ::2])
        return result

    variants = {}
    for label, ref, model in [
        ("as_released", a, b),
        ("recompute_both_logs", recompute(a), recompute(b)),
        ("recompute_predicted_log", a, recompute(b)),
    ]:
        s = np.sort(score(ref, model)[0])
        variants[label] = {
            "minimum": float(s[0]),
            "at_indices_5_10_25": s[[5, 10, 25]].tolist(),
            "median": float(np.median(s)),
        }
    return dict(
        models=archive_models,
        distinct_parameters=distinct,
        rows=len(x),
        test_set_extrema=boundaries,
        score_variants=variants,
    )


if __name__ == "__main__":
    report = json.dumps(audit(), indent=2, allow_nan=False)
    (OUT / "audit.json").write_text(report + "\n", encoding="utf8")
    print(report)
