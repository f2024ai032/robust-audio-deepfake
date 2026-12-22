"""Log-Mel features computed with TensorFlow ops, plus SpecAugment. The same code is used for training,
evaluation and the web app, so features never differ between them."""
import numpy as np
import tensorflow as tf

from . import config as C

FEATURE_MODES = ("stats", "logmel", "logmel_cmn")
_MEL = None


def _mel_matrix():
    global _MEL
    if _MEL is None:
        _MEL = tf.signal.linear_to_mel_weight_matrix(C.N_MELS, C.N_FFT // 2 + 1, C.SR, C.FMIN, C.FMAX)
    return _MEL


def logmel(wave):
    """(batch, samples) float waveform in [-1, 1]  ->  (batch, frames, mel bands) in dB (80 dB range per clip)."""
    wave = tf.convert_to_tensor(wave, dtype=tf.float32)
    stft = tf.signal.stft(wave, C.N_FFT, C.HOP, C.N_FFT, window_fn=tf.signal.hann_window, pad_end=False)
    mel = tf.matmul(tf.math.square(tf.abs(stft)), _mel_matrix())
    db = 10.0 * tf.math.log(mel + 1e-10) / tf.math.log(10.0)
    return tf.maximum(db, tf.reduce_max(db, axis=[1, 2], keepdims=True) - 80.0)


def make_features(wave, mode: str):
    """mode 'stats'      : mean and std of each mel band over time (vector of 128)  -> for the ANN
       mode 'logmel'     : log-Mel spectrogram (frames, bands, 1)                  -> for the baseline CNN
       mode 'logmel_cmn' : log-Mel with each band's clip average removed           -> for the robust CNN
                           (removes loudness and fixed channel colouring, which differ between datasets/codecs)"""
    x = logmel(wave)
    if mode == "stats":
        return tf.concat([tf.reduce_mean(x, axis=1), tf.math.reduce_std(x, axis=1)], axis=1)
    if mode == "logmel_cmn":
        x = x - tf.reduce_mean(x, axis=1, keepdims=True)
    elif mode != "logmel":
        raise ValueError(f"unknown feature mode {mode}")
    return x[..., tf.newaxis]


def feature_shape(mode: str):
    return (2 * C.N_MELS,) if mode == "stats" else (C.N_FRAMES, C.N_MELS, 1)


def spec_augment(x, n_time=2, max_t=20, n_freq=2, max_f=8):
    """SpecAugment: hide random blocks of time frames and mel bands (filled with the clip mean). x: (B, T, M, 1)."""
    b, t, m = tf.shape(x)[0], tf.shape(x)[1], tf.shape(x)[2]
    fill = tf.reduce_mean(x, axis=[1, 2, 3], keepdims=True)
    t_idx = tf.reshape(tf.range(t), (1, -1, 1, 1))
    f_idx = tf.reshape(tf.range(m), (1, 1, -1, 1))
    for _ in range(n_time):
        w = tf.random.uniform((b, 1, 1, 1), 0, max_t + 1, dtype=tf.int32)
        s = tf.cast(tf.random.uniform((b, 1, 1, 1)) * tf.cast(t - w, tf.float32), tf.int32)
        x = tf.where((t_idx >= s) & (t_idx < s + w), fill, x)
    for _ in range(n_freq):
        w = tf.random.uniform((b, 1, 1, 1), 0, max_f + 1, dtype=tf.int32)
        s = tf.cast(tf.random.uniform((b, 1, 1, 1)) * tf.cast(m - w, tf.float32), tf.int32)
        x = tf.where((f_idx >= s) & (f_idx < s + w), fill, x)
    return x


def features_numpy(waves_f32: np.ndarray, mode: str, batch: int = 512) -> np.ndarray:
    out = [make_features(waves_f32[i:i + batch], mode).numpy() for i in range(0, len(waves_f32), batch)]
    return np.concatenate(out) if out else np.zeros((0,) + feature_shape(mode), np.float32)
