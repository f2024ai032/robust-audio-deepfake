"""Evaluation: every candidate on clean, compressed and noisy test clips and on the unseen dataset."""
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tensorflow import keras

from . import config as C
from . import features as F
from . import models as M
from .compression import degrade_many
from .data import load_split
from .inference import predict_proba, signal_indicators
from .metrics import compute_metrics


def build_test_sets(workers: int = 4):
    """Dict 'test/<condition>' -> (int16 waves, labels), plus 'unseen/clean' when that dataset was prepared.
    The degraded copies are made once and cached."""
    cache = C.PROCESSED / "test_conditions.npz"
    waves, labels = load_split("test")
    if cache.exists():
        z = np.load(cache)
        conds = {k: z[k] for k in C.TEST_CONDITIONS}
    else:
        conds = {k: degrade_many(waves, c, seed=21, workers=workers) for k, c in C.TEST_CONDITIONS.items()}
        np.savez(cache, **conds)
    sets = {f"test/{k}": (v, labels) for k, v in conds.items()}
    if (C.PROCESSED / "unseen.npz").exists():
        uw, ul = load_split("unseen")
        sets["unseen/clean"] = (uw, ul)
    return sets


def latency_ms(model, mode: str, waves_i16: np.ndarray, n: int = 60) -> float:
    """Average time to classify ONE 2-second clip (features + network), batch size 1."""
    x = waves_i16[:n].astype(np.float32) / 32768.0
    predict_proba(model, x[:3], mode)                       # warm-up
    t0 = time.perf_counter()
    for i in range(len(x)):
        predict_proba(model, x[i:i + 1], mode)
    return 1000 * (time.perf_counter() - t0) / len(x)


def evaluate_runs(seeds, names, workers: int = 4):
    sets = build_test_sets(workers)
    rows, costs = [], []
    for name in names:
        spec = M.ALL_SPECS[name]
        for seed in seeds:
            path = C.MODELS / f"{name}_seed{seed}.keras"
            if not path.exists():
                continue
            model = keras.models.load_model(path, compile=False)
            for sname, (w, y) in sets.items():
                p = predict_proba(model, w.astype(np.float32) / 32768.0, spec["mode"])
                dataset, cond = sname.split("/")
                rows.append({"model": name, "label": spec["label"], "seed": seed, "dataset": dataset,
                             "condition": cond, **compute_metrics(y, p)})
            rec = json.loads((C.RESULTS / "runs" / f"{name}_seed{seed}.json").read_text())
            costs.append({"model": name, "label": spec["label"], "seed": seed, "params": rec["params"],
                          "train_time_s": rec["train_time_s"], "epochs_run": rec["epochs_run"],
                          "model_kb": rec["model_kb"],
                          "inference_ms_per_clip": round(latency_ms(model, spec["mode"], sets["test/clean"][0]), 2)})
            keras.backend.clear_session()
    long = pd.DataFrame(rows)
    cost = pd.DataFrame(costs)
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    long.to_csv(C.RESULTS / "metrics_long.csv", index=False)
    cost.to_csv(C.RESULTS / "costs_per_run.csv", index=False)
    return long, cost, sets


def _ms(s, pct=False):
    v = np.asarray(s, dtype=float) * (100 if pct else 1)
    sd = v.std(ddof=1) if len(v) > 1 else 0.0
    return f"{v.mean():.1f} ± {sd:.1f}" if pct else f"{v.mean():.3f} ± {sd:.3f}"


def summarise(long: pd.DataFrame, cost: pd.DataFrame):
    """Mean ± std over seeds: the tables used in the reports."""
    rows = []
    for (m, label, d, c), g in long.groupby(["model", "label", "dataset", "condition"], sort=False):
        rows.append({"model": m, "label": label, "dataset": d, "condition": c, "seeds": len(g),
                     "EER %": _ms(g["eer"], True), "AUC": _ms(g["auc"]), "Accuracy": _ms(g["accuracy"]),
                     "F1 (macro)": _ms(g["f1"])})
    summary = pd.DataFrame(rows)
    summary.to_csv(C.RESULTS / "summary_by_condition.csv", index=False)
    crow = []
    for (m, label), g in cost.groupby(["model", "label"], sort=False):
        crow.append({"model": m, "label": label, "parameters": int(g["params"].iloc[0]),
                     "train time (s)": f"{g['train_time_s'].mean():.0f}",
                     "inference (ms/clip)": f"{g['inference_ms_per_clip'].mean():.1f}",
                     "model size (KB)": f"{g['model_kb'].mean():.0f}", "seeds": len(g)})
    costs = pd.DataFrame(crow)
    costs.to_csv(C.RESULTS / "costs_summary.csv", index=False)
    return summary, costs


def plot_eer_by_condition(long: pd.DataFrame, path=None):
    path = path or C.FIGURES / "eer_by_condition.png"
    conds = [f"test/{k}" for k in C.TEST_CONDITIONS] + (["unseen/clean"] if (long["dataset"] == "unseen").any() else [])
    names = list(dict.fromkeys(long["model"]))
    fig, ax = plt.subplots(figsize=(11, 4))
    width = 0.8 / max(len(names), 1)
    for j, name in enumerate(names):
        means, errs = [], []
        for cd in conds:
            d, c = cd.split("/")
            v = long[(long.model == name) & (long.dataset == d) & (long.condition == c)]["eer"] * 100
            means.append(v.mean() if len(v) else np.nan)
            errs.append(v.std(ddof=1) if len(v) > 1 else 0)
        ax.bar(np.arange(len(conds)) + (j - (len(names) - 1) / 2) * width, means, width, yerr=errs, capsize=2,
               label=M.ALL_SPECS[name]["label"])
    ax.axhline(50, color="grey", ls=":", lw=1)
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels([c.replace("/", "\n") for c in conds], fontsize=8)
    ax.set_ylabel("EER % (lower is better; 50 = guessing)")
    ax.set_title("Robustness: error rate under compression, noise and on the unseen dataset")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def failure_cases(name: str, seed: int, sets, n: int = 5):
    """The n most confident wrong predictions of one model across all test conditions (with signal facts)."""
    spec = M.ALL_SPECS[name]
    model = keras.models.load_model(C.MODELS / f"{name}_seed{seed}.keras", compile=False)
    found = []
    for sname, (w, y) in sets.items():
        p = predict_proba(model, w.astype(np.float32) / 32768.0, spec["mode"])
        wrong = np.where((p >= C.DECISION_THRESHOLD).astype(int) != y)[0]
        for i in wrong:
            found.append((abs(p[i] - 0.5), sname, int(i), int(y[i]), float(p[i])))
    found.sort(reverse=True)
    rows, specs = [], []
    for _, sname, i, y, p in found[:n]:
        wave = sets[sname][0][i].astype(np.float32) / 32768.0
        ind = signal_indicators(wave)
        rows.append({"clip": f"{sname} #{i}", "true": "fake" if y else "real", "predicted": "fake" if p >= 0.5 else "real",
                     "p_fake": round(p, 3), "loudness_dBFS": round(ind["loudness_dbfs"], 1),
                     "silence_share": round(ind["silence_share"], 2), "high_freq_share": round(ind["high_freq_share"], 3)})
        specs.append(F.make_features(wave[None, :], "logmel").numpy()[0, :, :, 0])
    df = pd.DataFrame(rows)
    df.to_csv(C.RESULTS / "failure_cases.csv", index=False)
    if specs:
        fig, axes = plt.subplots(1, len(specs), figsize=(3.0 * len(specs), 3.2), squeeze=False)
        for ax, s, r in zip(axes[0], specs, rows):
            ax.imshow(s.T, origin="lower", aspect="auto", cmap="magma")
            ax.set_title(f"{r['clip']}\ntrue {r['true']}, predicted {r['predicted']} ({r['p_fake']})", fontsize=7)
            ax.set_xlabel("time frame", fontsize=7); ax.tick_params(labelsize=6)
        axes[0][0].set_ylabel("mel band", fontsize=7)
        fig.tight_layout()
        fig.savefig(C.FIGURES / "failure_cases.png", dpi=150)
        plt.close(fig)
    keras.backend.clear_session()
    return df


def plot_confusions(names, seed, sets):
    from sklearn.metrics import ConfusionMatrixDisplay
    w, y = sets["test/clean"]
    fig, axes = plt.subplots(1, len(names), figsize=(3.6 * len(names), 3.4), squeeze=False)
    for ax, name in zip(axes[0], names):
        path = C.MODELS / f"{name}_seed{seed}.keras"
        if not path.exists():
            continue
        model = keras.models.load_model(path, compile=False)
        p = predict_proba(model, w.astype(np.float32) / 32768.0, M.ALL_SPECS[name]["mode"])
        ConfusionMatrixDisplay.from_predictions(y, (p >= 0.5).astype(int), display_labels=["real", "fake"], ax=ax, colorbar=False)
        ax.set_title(M.ALL_SPECS[name]["label"], fontsize=8)
        keras.backend.clear_session()
    fig.tight_layout()
    fig.savefig(C.FIGURES / "confusion_matrices.png", dpi=150)
    plt.close(fig)


def write_markdown_tables(summary: pd.DataFrame, costs: pd.DataFrame):
    """results/report_tables.md: ready to paste into the reports."""
    def md(df):
        cols = list(df.columns)
        lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
        return "\n".join(lines)
    text = "## Model costs\n\n" + md(costs) + "\n\n## Results (mean ± std over seeds)\n\n"
    for (d, c), g in summary.groupby(["dataset", "condition"], sort=False):
        text += f"\n### {d} / {c}\n\n" + md(g[["label", "seeds", "EER %", "AUC", "Accuracy", "F1 (macro)"]]) + "\n"
    (C.RESULTS / "report_tables.md").write_text(text)
