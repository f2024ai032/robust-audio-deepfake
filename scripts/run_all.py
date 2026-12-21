"""One command for the whole pipeline.

    python scripts/run_all.py                 # standard run: 8,000 training clips, 3 seeds (about 15-25 min on a laptop)
    python scripts/run_all.py --quick         # about 5 minutes: 3,000 training clips, 1 seed
    python scripts/run_all.py --full          # all 13,956 training clips (slower)
    python scripts/run_all.py --steps train evaluate
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from deepfake import config as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", nargs="+", default=["download", "prepare", "train", "evaluate"],
                    choices=["download", "prepare", "train", "evaluate"])
    ap.add_argument("--quick", action="store_true", help="small and fast run (3,000 training clips, 1 seed, 6 epochs)")
    ap.add_argument("--full", action="store_true", help="use every training clip instead of 8,000")
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--ablation", action="store_true", help="also train the two ablation variants")
    ap.add_argument("--only", nargs="+", default=None,
                    help="train only these models, e.g. --only cnn_cmn_only cnn_aug_only (the other results are kept)")
    ap.add_argument("--skip-unseen", action="store_true", help="do not download/use the unseen (re-recorded) dataset")
    ap.add_argument("--raw", type=Path, default=C.RAW, help="folder with the downloaded datasets")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    seeds = a.seeds or ([C.DEFAULT_SEEDS[0]] if a.quick else C.DEFAULT_SEEDS)
    epochs = a.epochs or (6 if a.quick else 12)
    max_train = 3000 if a.quick else (None if a.full else 8000)
    from deepfake import models as M

    names = list(M.CANDIDATES) + (list(M.ABLATIONS) if (a.ablation or a.only) else [])
    train_names = a.only or names
    bad = [n for n in train_names if n not in M.ALL_SPECS]
    if bad:
        raise SystemExit(f"unknown model names: {bad}. Choose from {list(M.ALL_SPECS)}")

    if "download" in a.steps:
        from deepfake import download
        download.ensure_for2sec(a.raw)
        if not a.skip_unseen:
            try:
                download.ensure_rerecorded(a.raw)
            except RuntimeError as e:
                print("WARNING: the unseen dataset could not be downloaded:", e, "\nContinuing without it.")
    if "prepare" in a.steps:
        from deepfake import data
        raw2 = next((p for p in [a.raw / "for-2sec"] if p.exists()), a.raw)
        print("summary:", data.prepare_forsec(raw2, max_train=max_train))
        rerec = a.raw / "for-rerec"
        if not a.skip_unseen and rerec.exists():
            print("unseen:", data.prepare_unseen(rerec))
        print("sample clips:", len(data.make_sample()))
    if "train" in a.steps:
        from deepfake import train
        train.ensure_augmented(workers=a.workers)
        for name in train_names:
            for s in seeds:
                print(f"\n=== {name}, seed {s} ===")
                r = train.train_candidate(name, s, epochs=epochs, verbose=2)
                print(f"-> {r['params']:,} parameters, {r['train_time_s']} s, best epoch {r['best_epoch']}")
    if "evaluate" in a.steps:
        from deepfake import evaluate as E
        long, cost, sets = E.evaluate_runs(seeds, names, a.workers)
        summary, costs = E.summarise(long, cost)
        E.plot_eer_by_condition(long)
        E.plot_confusions(names, seeds[0], sets)
        E.failure_cases("cnn_robust", seeds[0], sets, n=5)
        E.write_markdown_tables(summary, costs)
        print("\n", costs.to_string(index=False))
        print("\nresults saved in the 'results' folder")


if __name__ == "__main__":
    main()