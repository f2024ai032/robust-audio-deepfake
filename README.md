# Robust Audio Deepfake Detection Under Unseen Datasets and Audio Compression using Deep Learning

AI335 / AI335L project. A Keras (TensorFlow) system that decides whether a voice is real or AI-generated, tested on clean audio,
compressed audio (MP3, Opus), noisy audio and an unseen dataset, with a web app that shows a clip-by-clip breakdown.

## Team
| Name | Registration ID | GitHub |
|---|---|---|
| Dawood (leader) | F2024AI032 | f2024ai032 |
| Farhan Ahmed | F2024AI026 | f2024ai026 |
| Muhammad Fariz | F2024AI029 | f2024ai029 |
| Qandeel Aamir | F2024AI044 | f2024ai044 |

## Set up (once, about 10 minutes)
Needs Python 3.10, 3.11 or 3.12 (tested on 3.12) and about 4 GB of free disk. In a VS Code terminal opened in this folder:
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
(macOS/Linux: `source .venv/bin/activate`.) In VS Code choose the `.venv` interpreter (Ctrl+Shift+P, "Python: Select Interpreter").

## Run
```powershell
python scripts/run_all.py --quick      # about 5 minutes after the download: small run to check everything works
python scripts/run_all.py              # standard run: 8,000 training clips, 3 seeds (about 15-25 minutes)
streamlit run app/app.py               # the web app (opens in your browser)
python -m pytest tests -q              # tests
```
The first command also downloads the data (about 1 GB per dataset, resumes if interrupted). Steps can be run alone:
`python scripts/run_all.py --steps prepare train evaluate`. Use `--skip-unseen` if the second dataset cannot be downloaded.
The reproducible notebook for the CCP is `notebooks/CCP_AI335_reproduce.ipynb`.

## Data
* **Fake-or-Real (FoR)**, Reimao and Tzerpos, York University. Licence: GNU GPLv3 (stated by the authors). Source: https://bil.eecs.yorku.ca/datasets/
* `for-2sec`: 17,870 clips of 2 seconds, 16 kHz, labelled real or fake, balanced; official training / validation / testing folders. Used for training, validation and the in-domain test.
* `for-rerec`: the same material re-recorded through a voice channel (phone call or voice message). Used only as the **unseen dataset**.
* Not stored in git: `data/raw` and `data/processed`. `data/sample/` holds a few test clips (created by the prepare step).

## Method in short
Clip (2 s) -> log-Mel spectrogram (40 bands, TensorFlow ops) -> Keras Sequential model.
1. `ann_stats`: ANN on mean/std of each mel band (classical-style baseline).
2. `cnn_baseline`: 3-block CNN on the log-Mel spectrogram.
3. `cnn_robust` (ours): same CNN trained with MP3/Opus/noise augmentation, SpecAugment and per-clip normalisation.
Overfitting control: dropout 0.3, batch normalisation, early stopping, learning-rate reduction. Seeds 1, 2, 3.
Test conditions use settings never seen in training: MP3 64/32 kbps, Opus 24/12 kbps, noise 15 dB, plus the unseen dataset.

## Results
Written to `results/` by the pipeline: `report_tables.md` (all tables), `summary_by_condition.csv`, `costs_summary.csv`
(parameters, training time, inference time), `figures/` (curves, EER chart, confusion matrices, failure cases).
**Paste the final table here after the standard run.**

## Ethics and limits
The score is an estimate, not proof; do not use it as the only evidence against a person. The training data covers limited speakers
and generators, so accuracy can differ between speaker groups, languages and new voice generators. Voice cloning can be misused;
this tool is for detection. Audio uploaded to the app stays in memory and is not saved.

## Folder structure
`src/deepfake/` code (data, features, models, training, evaluation, inference) · `scripts/run_all.py` pipeline · `app/app.py` web app ·
`notebooks/` CCP notebook · `tests/` · `models/` trained models (under 1 MB each) · `results/` tables and figures.
