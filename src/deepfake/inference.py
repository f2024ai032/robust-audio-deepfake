"""Clip-by-clip analysis of any audio, used by the web app and the evaluation scripts."""
import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

from . import config as C
from . import features as F
from .audio_io import fix_length


def predict_proba(model, waves_f32: np.ndarray, mode: str, batch: int = 256) -> np.ndarray:
    """Probability that each clip (rows of waves_f32, 2 s each) is AI-generated."""
    out = []
    for i in range(0, len(waves_f32), batch):
        x = F.make_features(waves_f32[i:i + batch], mode)
        out.append(model(x, training=False).numpy().ravel())
    return np.concatenate(out) if out else np.zeros(0)


class Bundle:
    """A trained model together with the feature mode it needs."""

    def __init__(self, name: str, models_dir: Path = C.MODELS):
        meta = json.loads((Path(models_dir) / f"{name}.json").read_text())
        self.name, self.label, self.mode, self.params = name, meta["label"], meta["mode"], meta["params"]
        self.model = keras.models.load_model(Path(models_dir) / f"{name}.keras", compile=False)

    def score(self, waves_f32: np.ndarray) -> np.ndarray:
        return predict_proba(self.model, waves_f32, self.mode)


def available_models(models_dir: Path = C.MODELS):
    return [p.stem for p in sorted(Path(models_dir).glob("*.json")) if (Path(models_dir) / f"{p.stem}.keras").exists()]


def windows(wave: np.ndarray, win_s: float = C.CLIP_SECONDS, hop_s: float = 1.0):
    """Cut a recording into overlapping fixed-length windows. Returns (array of windows, start times in seconds)."""
    n, hop = int(win_s * C.SR), int(hop_s * C.SR)
    if len(wave) <= n:
        return fix_length(wave, n)[None, :], np.array([0.0])
    starts = list(range(0, len(wave) - n + 1, hop))
    if starts[-1] + n < len(wave):
        starts.append(len(wave) - n)                      # make sure the end of the recording is covered
    return np.stack([wave[s:s + n] for s in starts]).astype(np.float32), np.array(starts) / C.SR


def analyze(wave: np.ndarray, bundle: Bundle, hop_s: float = 1.0, threshold: float = C.DECISION_THRESHOLD,
            max_seconds: float = 120.0) -> dict:
    """Score every 2-second window and combine them into one verdict."""
    wave = wave[: int(max_seconds * C.SR)]
    wins, starts = windows(wave, hop_s=hop_s)
    t0 = time.perf_counter()
    p = bundle.score(wins)
    elapsed = time.perf_counter() - t0
    overall = float(np.mean(p))
    return {"p_windows": p, "starts": starts, "win_s": C.CLIP_SECONDS, "duration": len(wave) / C.SR,
            "p_overall": overall, "p_max": float(np.max(p)), "share_flagged": float(np.mean(p >= threshold)),
            "is_fake": overall >= threshold, "confidence": float(max(overall, 1 - overall)),
            "threshold": threshold, "seconds_taken": elapsed, "model": bundle.label}


def signal_indicators(wave: np.ndarray) -> dict:
    """Simple signal measurements shown next to the verdict. They describe the recording; they are NOT proof."""
    w = wave.astype(np.float64)
    rms = float(np.sqrt(np.mean(w ** 2)) + 1e-12)
    frame = 400
    n = len(w) // frame
    fr = w[: n * frame].reshape(n, frame) if n else w[None, :]
    frame_db = 20 * np.log10(np.sqrt(np.mean(fr ** 2, axis=1)) + 1e-9)
    spec = np.abs(np.fft.rfft(w[: min(len(w), C.SR * 10)] * np.hanning(min(len(w), C.SR * 10)))) ** 2
    freqs = np.fft.rfftfreq(min(len(w), C.SR * 10), 1 / C.SR)
    hf = float(spec[freqs >= 4000].sum() / (spec.sum() + 1e-12))
    flat = float(np.exp(np.mean(np.log(spec + 1e-12))) / (np.mean(spec) + 1e-12))
    return {"loudness_dbfs": 20 * np.log10(rms), "silence_share": float(np.mean(frame_db < -50)),
            "high_freq_share": hf, "spectral_flatness": flat}
