"""The candidate models. All are built with the Keras Sequential API."""
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

from . import config as C
from .features import feature_shape

# name -> description. 'augment' means: compression + noise copies of the training data and SpecAugment.
CANDIDATES = {
    "ann_stats": dict(label="ANN on log-Mel statistics", mode="stats", build="ann", augment=False),
    "cnn_baseline": dict(label="CNN on log-Mel (baseline)", mode="logmel", build="cnn", augment=False),
    "cnn_robust": dict(label="CNN with robust training (ours)", mode="logmel_cmn", build="cnn", augment=True),
}
# Optional ablation runs (python scripts/run_all.py --ablation): which part of the robust recipe helps?
ABLATIONS = {
    "cnn_cmn_only": dict(label="CNN + per-clip normalisation only", mode="logmel_cmn", build="cnn", augment=False),
    "cnn_aug_only": dict(label="CNN + augmentation only", mode="logmel", build="cnn", augment=True),
}
ALL_SPECS = {**CANDIDATES, **ABLATIONS}


def build_ann(norm_data: np.ndarray, dropout: float = 0.3) -> keras.Sequential:
    norm = layers.Normalization(axis=-1)
    norm.adapt(norm_data)
    return keras.Sequential([
        layers.Input(feature_shape("stats")), norm,
        layers.Dense(128, activation="relu"), layers.Dropout(dropout),
        layers.Dense(64, activation="relu"), layers.Dropout(dropout),
        layers.Dense(1, activation="sigmoid"),
    ], name="ann_stats")


def build_cnn(norm_data: np.ndarray, mode: str, dropout: float = 0.3, name: str = "cnn") -> keras.Sequential:
    norm = layers.Normalization(axis=None)
    norm.adapt(norm_data)

    def block(filters):
        return [layers.Conv2D(filters, 3, padding="same"), layers.BatchNormalization(),
                layers.Activation("relu"), layers.MaxPooling2D(2)]

    return keras.Sequential(
        [layers.Input(feature_shape(mode)), norm] + block(16) + block(32) + block(64) +
        [layers.GlobalAveragePooling2D(), layers.Dropout(dropout), layers.Dense(1, activation="sigmoid")],
        name=name)


def build(name: str, norm_data: np.ndarray, dropout: float = 0.3) -> keras.Sequential:
    spec = ALL_SPECS[name]
    return build_ann(norm_data, dropout) if spec["build"] == "ann" else build_cnn(norm_data, spec["mode"], dropout, name)
