"""Index the Fake-or-Real folders, convert them to compact 2-second arrays, and load them again.
Label convention everywhere: 0 = real, 1 = fake."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .audio_io import load_clip, to_int16

SPLIT_NAMES = {"training": "train", "validation": "val", "testing": "test"}


def index_clips(root) -> pd.DataFrame:
    """List every .wav below root. The label comes from the folder name (fake / real), the split from
    the folder name (training / validation / testing). If a dataset has no split folders it is split 70/15/15."""
    rows = []
    for p in sorted(Path(root).rglob("*.wav")):
        parts = [x.lower() for x in p.parts]
        if "fake" in parts:
            label = 1
        elif "real" in parts:
            label = 0
        else:
            continue
        split = next((SPLIT_NAMES[s] for s in SPLIT_NAMES if s in parts), None)
        rows.append({"path": str(p), "label": label, "split": split})
    if not rows:
        raise FileNotFoundError(f"No real/fake .wav files found under {root}. Did the download finish?")
    df = pd.DataFrame(rows)
    if df["split"].isna().any():
        rng = np.random.default_rng(C.SEED)
        df["split"] = "train"
        for lab in (0, 1):
            idx = rng.permutation(df.index[df["label"] == lab].to_numpy())
            a, b = int(0.7 * len(idx)), int(0.85 * len(idx))
            df.loc[idx[a:b], "split"] = "val"
            df.loc[idx[b:], "split"] = "test"
    return df


def balanced_subset(df: pd.DataFrame, n_total, seed: int = C.SEED) -> pd.DataFrame:
    """Random subset with equal numbers of real and fake clips (n_total None keeps everything)."""
    if n_total is None:
        return df
    parts = [g.sample(min(len(g), n_total // 2), random_state=seed) for _, g in df.groupby("label")]
    return pd.concat(parts).sort_values("path").reset_index(drop=True)


def load_waves(df: pd.DataFrame, workers: int = 8):
    """Read all clips as int16 arrays of exactly 2 seconds. Unreadable files are skipped and counted."""
    from tqdm import tqdm

    def work(path):
        try:
            return to_int16(load_clip(path))
        except Exception:
            return None

    with ThreadPoolExecutor(workers) as ex:
        waves = list(tqdm(ex.map(work, df["path"]), total=len(df), desc="reading audio", leave=False))
    ok = np.array([w is not None for w in waves])
    if not ok.all():
        print(f"warning: {int((~ok).sum())} unreadable files were skipped")
    return np.stack([w for w in waves if w is not None]), df["label"].to_numpy()[ok].astype(np.int8), df[ok]


def save_split(name: str, waves, labels, out_dir: Path = C.PROCESSED):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / f"{name}.npz", waves=waves, labels=labels)


def load_split(name: str, out_dir: Path = C.PROCESSED):
    p = Path(out_dir) / f"{name}.npz"
    if not p.exists():
        raise FileNotFoundError(f"{p} not found. Run: python scripts/run_all.py --steps prepare")
    z = np.load(p)
    return z["waves"], z["labels"].astype(np.int64)


def prepare_forsec(raw_root, out_dir: Path = C.PROCESSED, max_train=None, workers=8):
    """Create train/val/test arrays from the for-2sec folders."""
    df = index_clips(raw_root)
    print("clips found:", df.groupby(["split", "label"]).size().unstack(fill_value=0).to_dict("index"))
    summary = {}
    for split in ("train", "val", "test"):
        part = df[df["split"] == split]
        if split == "train":
            part = balanced_subset(part, max_train)
        waves, labels, _ = load_waves(part, workers)
        save_split(split, waves, labels, out_dir)
        summary[split] = {"clips": int(len(labels)), "real": int((labels == 0).sum()), "fake": int((labels == 1).sum())}
    pd.Series(summary).to_json(Path(out_dir) / "dataset_summary.json")
    return summary


def prepare_unseen(raw_root, out_dir: Path = C.PROCESSED, cap=C.UNSEEN_CAP, workers=8):
    """The unseen dataset (re-recorded clips) is used for testing only: all its folders are pooled."""
    df = balanced_subset(index_clips(raw_root), cap)
    waves, labels, _ = load_waves(df, workers)
    save_split("unseen", waves, labels, out_dir)
    return {"clips": int(len(labels)), "real": int((labels == 0).sum()), "fake": int((labels == 1).sum())}


def make_sample(out_dir: Path = C.SAMPLE, n_per_class: int = 8, processed: Path = C.PROCESSED):
    """Write a few test clips as .wav files: a small data sample for the repository and for the app's demo buttons."""
    import soundfile as sf
    waves, labels = load_split("test", processed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(C.SEED)
    for lab, name in ((0, "real"), (1, "fake")):
        idx = rng.choice(np.where(labels == lab)[0], size=min(n_per_class, int((labels == lab).sum())), replace=False)
        for k, i in enumerate(idx):
            sf.write(out_dir / f"{name}_{k + 1:02d}.wav", waves[i], C.SR, subtype="PCM_16")
    return sorted(p.name for p in out_dir.glob("*.wav"))
