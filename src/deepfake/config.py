"""Every setting of the project lives here, so results are reproducible and nothing is hidden in the code."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
SAMPLE = ROOT / "data" / "sample"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

# ---- audio and features -------------------------------------------------------------------------
SR = 16_000                       # sample rate used everywhere
CLIP_SECONDS = 2.0                # every clip is exactly 2 seconds (the length of the FoR for-2sec clips)
CLIP_N = int(SR * CLIP_SECONDS)   # 32,000 samples
N_FFT, HOP, N_MELS = 512, 320, 40  # 32 ms window, 20 ms step, 40 mel bands
FMIN, FMAX = 20.0, 8000.0
N_FRAMES = 1 + (CLIP_N - N_FFT) // HOP   # 99 time frames per clip

# ---- reproducibility ----------------------------------------------------------------------------
SEED = 42
DEFAULT_SEEDS = [1, 2, 3]

# ---- datasets (Fake-or-Real, York University; licence GNU GPLv3 as stated by the authors) --------
URL_FOR2SEC = ["https://bil.eecs.yorku.ca/share/for-2sec.tar.gz"]
URL_RERECORDED = ["https://bil.eecs.yorku.ca/share/for-rerec.tar.gz"]
UNSEEN_CAP = 2000                 # at most this many clips of the unseen dataset are used (balanced)

# ---- compression / noise ------------------------------------------------------------------------
# Used to AUGMENT training data. Bitrates differ on purpose from the test conditions below.
TRAIN_BANK = [("mp3", 24), ("mp3", 48), ("mp3", 128), ("opus", 8), ("opus", 16), ("opus", 32)]
AUG_FRACTION = 0.5                # share of training clips that get one degraded copy
# Used to TEST robustness (settings never seen in training).
TEST_CONDITIONS = {
    "clean": None,
    "mp3_64k": ("mp3", 64),
    "mp3_32k": ("mp3", 32),
    "opus_24k": ("opus", 24),
    "opus_12k": ("opus", 12),
    "noise_15dB": ("noise", 15),
}
DECISION_THRESHOLD = 0.5
