"""Training of the candidate models (Keras Sequential). Every run records parameters, training time and curves."""
import json
import shutil
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras

from . import config as C
from . import features as F
from . import models as M
from .compression import degrade_many
from .data import load_split, save_split


def set_seeds(seed: int):
    keras.utils.set_random_seed(seed)          # Python, NumPy and TensorFlow seeds at once


def ensure_augmented(out_dir=C.PROCESSED, workers: int = 4):
    """Make the degraded copies once: training copies (compression + noise) and the mixed validation set."""
    if (out_dir / "train_aug.npz").exists() and (out_dir / "val_mix.npz").exists():
        return
    rng = np.random.default_rng(C.SEED)
    waves, labels = load_split("train", out_dir)
    idx = np.sort(rng.choice(len(labels), int(C.AUG_FRACTION * len(labels)), replace=False))
    save_split("train_aug", degrade_many(waves[idx], seed=11, workers=workers, train_mode=True), labels[idx], out_dir)
    vw, vl = load_split("val", out_dir)
    vidx = np.sort(rng.choice(len(vl), len(vl) // 2, replace=False))
    vaug = degrade_many(vw[vidx], seed=12, workers=workers, train_mode=True)
    save_split("val_mix", np.concatenate([vw, vaug]), np.concatenate([vl, vl[vidx]]), out_dir)


def make_ds(waves, labels, mode, batch, shuffle, seed, spec_aug=False):
    ds = tf.data.Dataset.from_tensor_slices((waves, labels.astype("float32")))
    if shuffle:
        ds = ds.shuffle(min(len(labels), 10_000), seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(batch)

    def fn(w, y):
        x = F.make_features(tf.cast(w, tf.float32) / 32768.0, mode)
        if spec_aug:
            x = F.spec_augment(x)
        return x, y

    return ds.map(fn, num_parallel_calls=tf.data.AUTOTUNE).prefetch(2)


def plot_curves(hist: dict, title: str, path):
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ep = range(1, len(hist["loss"]) + 1)
    ax[0].plot(ep, hist["loss"], label="training"); ax[0].plot(ep, hist["val_loss"], label="validation")
    ax[0].set_title("Loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(ep, hist["accuracy"], label="training"); ax[1].plot(ep, hist["val_accuracy"], label="validation")
    ax[1].set_title("Accuracy"); ax[1].set_xlabel("epoch"); ax[1].legend()
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def train_candidate(name: str, seed: int, epochs: int = 20, batch: int = 64, max_train=None, verbose: int = 2,
                    models_dir=C.MODELS, results_dir=C.RESULTS):
    spec = M.ALL_SPECS[name]
    set_seeds(seed)
    tw, ty = load_split("train")
    if max_train is not None and max_train < len(ty):
        keep = np.sort(np.random.default_rng(seed).choice(len(ty), max_train, replace=False))
        tw, ty = tw[keep], ty[keep]
    if spec["augment"]:
        aw, ay = load_split("train_aug")
        tw, ty = np.concatenate([tw, aw]), np.concatenate([ty, ay])
    vw, vy = load_split("val_mix")

    rng = np.random.default_rng(seed)
    sample = rng.choice(len(ty), min(2048, len(ty)), replace=False)
    norm_data = F.features_numpy(tw[sample].astype(np.float32) / 32768.0, spec["mode"])
    model = M.build(name, norm_data)
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy",
                  metrics=["accuracy", keras.metrics.AUC(name="auc")])
    ds_tr = make_ds(tw, ty, spec["mode"], batch, True, seed, spec_aug=spec["augment"] and spec["mode"] != "stats")
    ds_va = make_ds(vw, vy, spec["mode"], batch, False, seed)
    callbacks = [keras.callbacks.EarlyStopping("val_loss", patience=4, restore_best_weights=True),
                 keras.callbacks.ReduceLROnPlateau("val_loss", factor=0.5, patience=2, min_lr=1e-5)]

    t0 = time.perf_counter()
    h = model.fit(ds_tr, validation_data=ds_va, epochs=epochs, callbacks=callbacks, verbose=verbose)
    train_time = time.perf_counter() - t0

    models_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "runs").mkdir(parents=True, exist_ok=True)
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    path = models_dir / f"{name}_seed{seed}.keras"
    model.save(path)
    hist = {k: [float(v) for v in vals] for k, vals in h.history.items()}
    record = {"name": name, "label": spec["label"], "seed": seed, "mode": spec["mode"], "augment": spec["augment"],
              "params": int(model.count_params()), "train_time_s": round(train_time, 1),
              "epochs_run": len(hist["loss"]), "best_epoch": int(np.argmin(hist["val_loss"])) + 1,
              "train_clips": int(len(ty)), "batch_size": batch, "optimizer": "Adam(1e-3, ReduceLROnPlateau)",
              "dropout": 0.3, "model_kb": round(path.stat().st_size / 1024, 1), "history": hist}
    (results_dir / "runs" / f"{name}_seed{seed}.json").write_text(json.dumps(record, indent=1))
    plot_curves(hist, f"{spec['label']} (seed {seed})", C.FIGURES / f"curves_{name}_seed{seed}.png")
    if seed == C.DEFAULT_SEEDS[0]:                      # the copy used by the web app
        shutil.copy(path, models_dir / f"{name}.keras")
        (models_dir / f"{name}.json").write_text(json.dumps(
            {"name": name, "label": spec["label"], "mode": spec["mode"], "params": record["params"]}, indent=1))
    keras.backend.clear_session()
    return record
