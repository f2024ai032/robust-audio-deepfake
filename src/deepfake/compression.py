"""Audio degradations: real MP3 / Opus round trips (through ffmpeg) and additive noise."""
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import config as C
from .audio_io import ffmpeg_exe, fix_length, to_float, to_int16


def _ffmpeg(args, data: bytes) -> bytes:
    cmd = [ffmpeg_exe(), "-loglevel", "error", "-nostdin"] + args
    return subprocess.run(cmd, input=data, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          check=True, timeout=120).stdout


def codec_roundtrip(wave: np.ndarray, codec: str, kbps: int) -> np.ndarray:
    """Encode with MP3 (libmp3lame) or Opus (libopus, voice mode) at the given bitrate, then decode again."""
    pcm = to_int16(wave).tobytes()
    src = ["-f", "s16le", "-ar", str(C.SR), "-ac", "1", "-i", "pipe:0"]
    if codec == "mp3":
        enc = src + ["-c:a", "libmp3lame", "-b:a", f"{kbps}k", "-f", "mp3", "pipe:1"]
    elif codec == "opus":
        enc = src + ["-c:a", "libopus", "-b:a", f"{kbps}k", "-application", "voip", "-f", "ogg", "pipe:1"]
    else:
        raise ValueError(f"unknown codec {codec}")
    coded = _ffmpeg(enc, pcm)
    raw = _ffmpeg(["-i", "pipe:0", "-f", "s16le", "-ar", str(C.SR), "-ac", "1", "pipe:1"], coded)
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def add_noise(wave: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Add white Gaussian noise so that the signal-to-noise ratio equals snr_db."""
    power = float(np.mean(wave ** 2)) + 1e-10
    noise = rng.standard_normal(len(wave)).astype(np.float32) * np.sqrt(power / (10 ** (snr_db / 10)))
    return (wave + noise).astype(np.float32)


def degrade(wave: np.ndarray, condition, rng: np.random.Generator) -> np.ndarray:
    """Apply one test condition, e.g. ('mp3', 32) or ('noise', 15). None leaves the clip unchanged."""
    if condition is None:
        return wave
    kind, value = condition
    out = add_noise(wave, value, rng) if kind == "noise" else codec_roundtrip(wave, kind, value)
    return out if len(out) == len(wave) else _match_length(out, len(wave))


def _match_length(x: np.ndarray, n: int) -> np.ndarray:
    return x[:n] if len(x) >= n else np.pad(x, (0, n - len(x)))


def random_train_degradation(wave: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Training augmentation: noise with probability 0.5 (SNR 10 to 30 dB), then a random codec from TRAIN_BANK."""
    if rng.random() < 0.5:
        wave = add_noise(wave, rng.uniform(10, 30), rng)
    codec, kbps = C.TRAIN_BANK[int(rng.integers(len(C.TRAIN_BANK)))]
    return codec_roundtrip(wave, codec, kbps)


def degrade_many(waves_i16: np.ndarray, condition=None, seed: int = 0, workers: int = 4, train_mode: bool = False,
                 progress: bool = True) -> np.ndarray:
    """Degrade a whole array of clips (threads; each clip has its own reproducible random generator)."""
    n = len(waves_i16)

    def work(i):
        rng = np.random.default_rng(seed * 1_000_003 + i)
        w = to_float(waves_i16[i])
        out = random_train_degradation(w, rng) if train_mode else degrade(w, condition, rng)
        return to_int16(fix_length(out, waves_i16.shape[1]))

    if condition is None and not train_mode:
        return waves_i16.copy()
    it = range(n)
    if progress:
        from tqdm import tqdm
        it = tqdm(it, total=n, desc=("augment" if train_mode else f"degrade {condition}"), leave=False)
    with ThreadPoolExecutor(workers) as ex:
        results = list(ex.map(work, it))
    return np.stack(results)
