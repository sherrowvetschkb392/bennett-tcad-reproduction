"""Continue the 500-device demo from its saved, locally trained forward model.

Use --smoke for a short integration test only. Its outputs are never treated
as measurements of the paper's performance.
"""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from train_forward import load_upstream
from recheck import ARCHIVE, BASE, OUT, V, read_dataset, score, forward, read_weights
import numpy as np


def run(te, cfg, smoke):
    import tensorflow as tf
    import transistor_extract.utils_training as training

    seed = 19700101
    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()
    tag = "upstream-500-19700101"
    saved = BASE / ".models" / tag / "final.weights.h5"
    if not saved.exists():
        raise FileNotFoundError("Run python train_forward.py first.")
    work = BASE / ".models" / ("inverse-smoke" if smoke else "inverse-500")
    work.mkdir(parents=True, exist_ok=True)
    with ZipFile(ARCHIVE) as z:
        root = z.namelist()[0]
        x, p, _ = read_dataset(z, root)
        evaluator = read_weights(z, root, "NN_forward_well_trained")
    features = np.concatenate([x, np.gradient(x, V, axis=1)], axis=-1)
    xs, xl, xh = te.scale_X(features)
    ps, pl, ph = te.scale_Y(p)
    np.random.seed(seed)
    order = np.random.permutation(25000)[:500]
    with (OUT / tag / "split.csv").open(encoding="utf8") as f:
        split = list(csv.DictReader(f))
    np.testing.assert_array_equal(order, [int(r["device"]) for r in split])
    fwd = te.build_model_forward(8, 2, 32)
    fwd.load_weights(saved)
    # Match the demo's order of model construction before pretraining.
    te.build_model_inverse(32, 2, 4, 8)
    inv = te.build_model_inverse(32, 2, 4, 8)
    # Verify the local forward checkpoint against its recorded held-out scores.
    ref_scores = np.loadtxt(
        OUT / tag / "test.csv", skiprows=1, delimiter=",", usecols=1
    )
    reconstructed = fwd.predict(ps[25000:], batch_size=128, verbose=0).astype(float)
    reconstructed = (reconstructed + 1) * 0.5 * (np.array(xh[:4]) - xl[:4]) + xl[:4]
    np.testing.assert_allclose(
        score(x[25000:], reconstructed)[0], ref_scores, rtol=1e-5, atol=1e-5
    )
    n = 512 if smoke else 100000
    sx, sy = te.augment_data(
        fwd, n, 8, np.array([xl, xh]), np.array([pl, ph]), V, save=False
    )
    log = work / "epochs.csv"
    log.write_text("phase,cycle,epoch,loss,val_loss\n", encoding="utf8")
    history = {}

    class Trace(tf.keras.callbacks.Callback):
        def __init__(self, *args, **kwargs):
            super().__init__()
            history[phase].append(0)

        def on_epoch_end(self, epoch, logs=None):
            history[phase][-1] = epoch + 1
            with log.open("a", encoding="utf8", newline="") as fp:
                csv.writer(fp).writerow(
                    [
                        phase,
                        len(history[phase]),
                        epoch + 1,
                        logs["loss"],
                        logs["val_loss"],
                    ]
                )
            if smoke:
                self.model.stop_training = True
            if epoch % 10 == 0:
                print(
                    phase, len(history[phase]), epoch + 1, logs["val_loss"], flush=True
                )

    training.PrintEveryNEpochs = Trace
    for phase, suffix, data, target, cut in [
        ("pretraining", "pre", sx, sy, int(0.85 * n)),
        ("finetuning", "ft", xs[order], ps[order], 425),
    ]:
        history[phase] = []
        conf = cfg["inverse_" + phase]
        labels = te.concat_X_and_Y(data, target)
        inv, _ = te.train_inverse_NN(
            str(work),
            data[:cut],
            labels[:cut],
            data[cut:],
            labels[cut:],
            inv,
            phase + ".keras",
            fwd,
            conf["lr0_inverse_" + suffix],
            conf["ar_inverse_" + suffix],
            1 if smoke else conf["N_anneals_inverse_" + suffix],
            conf["patience_inverse_" + suffix],
            conf["bs_inverse_" + suffix],
        )
    estimates = inv.predict(xs[25000:], verbose=0)[:, :8]
    if estimates.shape != (1000, 8) or not np.isfinite(estimates).all():
        raise ArithmeticError("Invalid inverse parameters")
    pred = forward(estimates, evaluator).astype(float)
    pred = (pred + 1) * 0.5 * (np.array(xh[:4]) - xl[:4]) + xl[:4]
    r2 = score(x[25000:], pred)[0]
    if not np.isfinite(r2).all():
        raise ArithmeticError("Invalid round-trip results")
    report = {
        "smoke_test_only": smoke,
        "synthetic_count": n,
        "epochs": history,
        "forward_checkpoint_verified": True,
        "finite_roundtrips": len(r2),
    }
    if not smoke:
        report.update(median=float(np.median(r2)), p05=float(np.quantile(r2, 0.05)))
        np.savetxt(work / "scores.csv", r2, header="current_r2", comments="")
        inv.save_weights(work / "final.weights.h5")
    (work / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )
    if smoke:
        (OUT / "inverse_smoke.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf8"
        )
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    options = parser.parse_args()
    with TemporaryDirectory() as temp:
        run(*load_upstream(Path(temp)), options.smoke)
