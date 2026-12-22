"""Reading audio from files or uploaded bytes (any common format) as 16 kHz mono float32."""
import subprocess
from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from . import config as C


def ffmpeg_exe() -> str:
    """Path of the ffmpeg program that comes with the pip package imageio-ffmpeg (no manual install needed)."""
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def fix_length(wave: np.ndarray, n: int = C.CLIP_N) -> np.ndarray:
    """Centre-crop clips that are too long, tile (repeat) clips that are too short."""
    if len(wave) == 0:
        return np.zeros(n, dtype=np.float32)
    if len(wave) >= n:
        start = (len(wave) - n) // 2
        return wave[start:start + n].astype(np.float32)
    return np.tile(wave, int(np.ceil(n / len(wave))))[:n].astype(np.float32)


def resample(wave: np.ndarray, sr_in: int, sr_out: int = C.SR) -> np.ndarray:
    if sr_in == sr_out:
        return wave.astype(np.float32)
    g = gcd(int(sr_in), int(sr_out))
    return resample_poly(wave, sr_out // g, sr_in // g).astype(np.float32)


def read_wave(path) -> np.ndarray:
    """Read an audio file with soundfile (wav, flac, ogg, mp3) and return mono float32 at 16 kHz."""
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return resample(data.mean(axis=1), sr)


def load_clip(path) -> np.ndarray:
    """One fixed-length (2 s) clip from a file."""
    return fix_length(read_wave(path))


def decode_bytes(data: bytes) -> np.ndarray:
    """Decode uploaded audio of any format (wav, mp3, m4a, aac, ogg, flac ...) to mono float32 at 16 kHz."""
    cmd = [ffmpeg_exe(), "-loglevel", "error", "-nostdin", "-i", "pipe:0",
           "-f", "f32le", "-ar", str(C.SR), "-ac", "1", "pipe:1"]
    try:
        out = subprocess.run(cmd, input=data, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             check=True, timeout=180).stdout
    except subprocess.CalledProcessError as e:
        raise ValueError("This file could not be read as audio. Try WAV, MP3, M4A, FLAC or OGG.") from e
    wave = np.frombuffer(out, dtype="<f4").copy()
    if len(wave) < 160:
        raise ValueError("The audio is empty or too short.")
    return wave


def to_int16(wave: np.ndarray) -> np.ndarray:
    return (np.clip(wave, -1.0, 1.0) * 32767.0).astype(np.int16)


def to_float(wave_i16: np.ndarray) -> np.ndarray:
    return wave_i16.astype(np.float32) / 32768.0
