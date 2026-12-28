"""One fresh forward fit using Bennett's archived Keras code and demo split."""

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "8")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
os.environ.setdefault("KERAS_BACKEND", "tensorflow")
import numpy as np

from ws2.paper.recheck import ARCHIVE, BASE, OUT, TEST_N, check_archive, read_dataset, score


def load_upstream(folder, *, inverse_width=2048):
    """Use only the pinned upstream package and configuration, not its CLI."""
    check_archive()
    with ZipFile(ARCHIVE) as z:
        root = z.namelist()[0]
        for name in (
            "config.json",
            "src/transistor_extract/__init__.py",
            "src/transistor_extract/models.py",
            "src/transistor_extract/utils_misc.py",
            "src/transistor_extract/utils_testing.py",
            "src/transistor_extract/utils_training.py",
        ):
            dest = folder / name
            dest.parent.mkdir(exist_ok=True, parents=True)
            source = z.read(root + name)
            if name.endswith("/models.py") and inverse_width != 2048:
                # Width experiment only. Leave the archive and the entire
                # forward, augmentation and training code untouched.
                original = b"Dense(2048, activation='relu')"
                if inverse_width != 176 or source.count(original) != 2:
                    raise ValueError("Unexpected width or upstream architecture")
                source = source.replace(original, b"Dense(176, activation='relu')")
            dest.write_bytes(source)
    sys.path.insert(0, str(folder / "src"))
    import transistor_extract as te

    return te, json.loads((folder / "config.json").read_text(encoding="utf8"))


def run(args, te, cfg):
    import keras
    import tensorflow as tf
    import transistor_extract.utils_training as training

    tf.keras.utils.set_random_seed(args.seed)
    tf.config.experimental.enable_op_determinism()
    with ZipFile(ARCHIVE) as z:
        x, p, _ = read_dataset(z, z.namelist()[0])
    # Mirror the demo permutation, keeping explicit IDs so the split is auditable.
    pool = len(x) - TEST_N
    if not 10 <= args.size <= pool:
        raise ValueError("Invalid training pool size")
    ids = np.arange(pool)
    np.random.seed(args.seed)
    np.random.shuffle(ids)
    train_n = args.size - int(args.size * 0.15)
    train, dev = ids[:train_n], ids[train_n : args.size]
    fit_ids = train if args.scaling == "train" else slice(None)
    _, xl, xh = te.scale_X(x[fit_ids])
    _, pl, ph = te.scale_Y(p[fit_ids])
    xs = te.scale_X(x, xl, xh)[0]
    ps = te.scale_Y(p, pl, ph)[0]
    label = f"{args.scaling}-{args.size}-{args.seed}"
    dest = OUT / label
    dest.mkdir(exist_ok=True, parents=True)
    model_dir = BASE / ".models" / label
    model_dir.mkdir(exist_ok=True, parents=True)
    with (dest / "split.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["device", "partition"])
        for group, samples in [("train", train), ("dev", dev)]:
            writer.writerows((f"{i:05d}", group) for i in samples)
    progress = dest / "epochs.csv"
    progress.write_text("cycle,epoch,lr,loss,val_loss\n", encoding="utf8")
    cycles = []

    class Record(tf.keras.callbacks.Callback):
        def __init__(self, *args, **kwargs):
            super().__init__()
            cycles.append(0)

        def on_epoch_end(self, epoch, logs=None):
            cycles[-1] += 1
            lr = float(self.model.optimizer.learning_rate.numpy())
            with progress.open("a", newline="", encoding="utf8") as f:
                csv.writer(f).writerow(
                    [len(cycles), epoch + 1, lr, logs["loss"], logs["val_loss"]]
                )
            if epoch == 0 or (epoch + 1) % 50 == 0:
                print(label, len(cycles), epoch + 1, logs["val_loss"], flush=True)

    # Replace just the console-only callback. Loss, schedule and training are upstream.
    training.PrintEveryNEpochs = Record
    settings = cfg["forward_model"]
    network = te.build_model_forward(8, 2, 32)
    network, losses = te.train_forward_NN(
        str(model_dir),
        xs[train],
        ps[train],
        xs[dev],
        ps[dev],
        network,
        "forward.keras",
        settings["lr0_forward"],
        settings["ar_forward"],
        settings["N_anneals_forward"],
        settings["patience_forward"],
        settings["bs_forward"],
    )
    network.save_weights(model_dir / "final.weights.h5")
    pred = network.predict(ps[pool:], batch_size=128, verbose=0).astype(np.float64)
    pred = (pred + 1) * 0.5 * (np.array(xh) - xl) + xl
    r2, channels = score(x[pool:], pred)
    if not np.isfinite(r2).all():
        raise ArithmeticError("Non-finite test score")
    with (dest / "test.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["device", "r2", "id_0.1", "log_id_0.1", "id_1", "log_id_1"])
        writer.writerows(
            (f"TEST_{pool + i}", r, *c) for i, (r, c) in enumerate(zip(r2, channels))
        )
    report = dict(
        seed=args.seed,
        scaling=args.scaling,
        train=len(train),
        dev=len(dev),
        test=len(r2),
        tensorflow=tf.__version__,
        keras=keras.__version__,
        numpy=np.__version__,
        optimizer_settings=settings,
        epochs=cycles,
        best_val_by_cycle=[float(a) for a in losses],
        median=float(np.median(r2)),
        p05=float(np.quantile(r2, 0.05)),
        rank_51=float(np.sort(r2)[50]),
        failed_at_095=int((r2 < 0.95).sum()),
    )
    (dest / "metrics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=500)
    parser.add_argument("--seed", type=int, default=19700101)
    parser.add_argument("--scaling", choices=("upstream", "train"), default="upstream")
    with TemporaryDirectory() as temp:
        run(parser.parse_args(), *load_upstream(Path(temp)))
