"""VoiceTrust: a clean web app for the audio deepfake detector.   Run:  streamlit run app/app.py"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import hashlib
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import soundfile as sf
import streamlit as st
from plotly.subplots import make_subplots

from deepfake import audio_io, compression, inference
from deepfake import config as C
from deepfake import features as F

st.set_page_config(page_title="VoiceTrust | AI voice deepfake detector", page_icon="🎙️", layout="wide")

ACCENT, GREEN, RED, AMBER, INK, MUTED = "#4F46E5", "#10B981", "#EF4444", "#F59E0B", "#111827", "#6B7280"
CSS = f"""
<style>
html, body, [class*="css"] {{ font-family: Inter, -apple-system, "Segoe UI", Roboto, sans-serif; color:{INK}; }}
#MainMenu, footer {{ visibility:hidden; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ max-width: 1080px; padding-top: 2.2rem; padding-bottom: 4rem; }}
[data-testid="stSidebar"] {{ background:#F7F8FC; border-right:1px solid #ECEEF6; }}
.pill {{ display:inline-block; padding:4px 12px; border-radius:999px; background:#EEF0FF; color:{ACCENT};
         font-size:.78rem; font-weight:600; }}
.pill.ok {{ background:#E8F8F1; color:#0B7A55; }}
.hero h1 {{ color:{INK} !important; font-size:3.1rem; line-height:1.08; letter-spacing:-0.03em; margin:.6rem 0 .5rem; font-weight:800; }}
.hero h1 span {{ color:{ACCENT} !important; }}
.hero p {{ color:{MUTED}; font-size:1.05rem; max-width:560px; }}
.card {{ background:#fff; border:1px solid #ECEEF6; border-radius:18px; padding:22px 24px;
         box-shadow:0 8px 30px rgba(79,70,229,.05); margin-bottom:16px; }}
.verdict-title {{ font-size:2rem; font-weight:800; letter-spacing:-0.02em; margin:.3rem 0 .2rem; }}
.muted {{ color:{MUTED}; font-size:.92rem; }}
.kpi {{ display:flex; gap:22px; align-items:center; justify-content:flex-end; }}
.insights {{ display:grid; grid-template-columns:repeat(3,1fr); gap:14px; margin-top:6px; }}
.insight {{ border:1px solid #ECEEF6; border-radius:14px; padding:14px 16px; background:#FCFCFF; }}
.insight b {{ display:block; font-size:.95rem; margin-bottom:2px; }}
.insight span {{ color:{MUTED}; font-size:.86rem; }}
[data-testid="stFileUploaderDropzone"] {{ border:2px dashed #C9CDF6; background:#FBFBFF; border-radius:18px; padding:2rem 1rem; }}
.stButton > button, .stDownloadButton > button {{ border-radius:12px; border:1px solid #DCDFF3; font-weight:600; }}
.stButton > button:hover {{ border-color:{ACCENT}; color:{ACCENT}; }}
.stTabs [data-baseweb="tab"] {{ font-weight:600; }}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ----------------------------------------------------------------------------------------- helpers
@st.cache_resource(show_spinner="Loading the model ...")
def get_bundle(name: str):
    return inference.Bundle(name)


def wav_bytes(wave: np.ndarray) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.clip(wave, -1, 1), C.SR, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def risk_color(p: float) -> str:
    return GREEN if p < 0.35 else (AMBER if p < 0.5 else RED)


def risk_word(p: float) -> str:
    for limit, word in [(0.10, "Very low"), (0.30, "Low"), (0.50, "Borderline"), (0.70, "Elevated"), (0.90, "High")]:
        if p < limit:
            return word
    return "Very high"


def ring(p: float) -> str:
    c = risk_color(p)
    return (f'<svg width="116" height="116" viewBox="0 0 120 120"><circle cx="60" cy="60" r="50" fill="none" '
            f'stroke="#EEF0F6" stroke-width="11"/><circle cx="60" cy="60" r="50" fill="none" stroke="{c}" '
            f'stroke-width="11" stroke-linecap="round" stroke-dasharray="{p * 314.16:.1f} 314.16" '
            f'transform="rotate(-90 60 60)"/><text x="60" y="67" text-anchor="middle" font-size="23" '
            f'font-weight="800" fill="{INK}">{p * 100:.1f}%</text></svg>')


def fmt_t(s: float) -> str:
    return f"{int(s // 60)}:{s % 60:04.1f}"


def analyse_cached(key, wave, model_name, hop, thr):
    cache = st.session_state.setdefault("cache", {})
    k = (key, model_name, hop, round(thr, 3))
    if k not in cache:
        cache[k] = inference.analyze(wave, get_bundle(model_name), hop_s=hop, threshold=thr)
    return cache[k]


def waveform_figure(wave, res, selected):
    n_bins = min(2400, len(wave) // 4)
    bins = np.array_split(wave, n_bins)
    t = np.linspace(0, len(wave) / C.SR, n_bins)
    mx, mn = np.array([b.max() for b in bins]), np.array([b.min() for b in bins])
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.74, 0.26], vertical_spacing=0.04)
    fig.add_trace(go.Scatter(x=t, y=mx, line=dict(color="#9AA0F5", width=1), hoverinfo="skip"), row=1, col=1)
    fig.add_trace(go.Scatter(x=t, y=mn, line=dict(color="#9AA0F5", width=1), fill="tonexty",
                             fillcolor="rgba(79,70,229,0.28)", hoverinfo="skip"), row=1, col=1)
    starts, p = res["starts"], res["p_windows"]
    hop = float(np.median(np.diff(starts))) if len(starts) > 1 else res["win_s"]
    left = starts + (res["win_s"] - hop) / 2            # each block is the centre part of its clip
    right = left + hop
    left[0], right[-1] = 0.0, res["duration"]           # the first and last blocks reach the ends of the recording
    fig.add_trace(go.Bar(x=(left + right) / 2, y=np.ones(len(p)), width=(right - left) * 0.97,
                         marker_color=[risk_color(v) for v in p], opacity=0.88,
                         customdata=np.c_[starts, starts + res["win_s"], p * 100],
                         hovertemplate="Clip %{customdata[0]:.1f}s to %{customdata[1]:.1f}s"
                                       "<br>Deepfake probability %{customdata[2]:.1f}%<extra></extra>"), row=2, col=1)
    s0 = starts[selected]
    fig.add_vrect(x0=s0, x1=s0 + res["win_s"], line_color=ACCENT, line_width=2, fillcolor="rgba(79,70,229,0.06)")
    fig.update_yaxes(visible=False, row=1, col=1)
    fig.update_yaxes(visible=False, range=[0, 1], row=2, col=1)
    fig.update_xaxes(title_text="Time (seconds)", row=2, col=1, gridcolor="#F1F2F8")
    fig.update_layout(height=330, margin=dict(l=0, r=0, t=6, b=0), showlegend=False, plot_bgcolor="white",
                      paper_bgcolor="white", bargap=0)
    return fig


def spectrogram_figure(wave, title=None, height=300):
    x = F.logmel(wave[None, :]).numpy()[0]
    fig = go.Figure(go.Heatmap(z=x.T, x=np.arange(x.shape[0]) * C.HOP / C.SR, colorscale="Viridis",
                               colorbar=dict(title="dB", thickness=10), hovertemplate="%{x:.2f}s, band %{y}<br>%{z:.0f} dB<extra></extra>"))
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=26 if title else 6, b=0), title=title,
                      xaxis_title="Time (seconds)", yaxis_title="Mel band (low to high pitch)",
                      plot_bgcolor="white", paper_bgcolor="white")
    return fig


def clip_bar_figure(res, selected):
    p = res["p_windows"] * 100
    labels = [f"{fmt_t(s)}" for s in res["starts"]]
    fig = go.Figure(go.Bar(x=labels, y=p, marker_color=[risk_color(v / 100) for v in p],
                           marker_line_color=[ACCENT if i == selected else "rgba(0,0,0,0)" for i in range(len(p))],
                           marker_line_width=2.5, hovertemplate="Clip at %{x}<br>%{y:.1f}% deepfake<extra></extra>"))
    fig.add_hline(y=res["threshold"] * 100, line_dash="dot", line_color=MUTED,
                  annotation_text="decision threshold", annotation_position="top left")
    fig.update_layout(height=260, margin=dict(l=0, r=0, t=10, b=0), yaxis=dict(range=[0, 100], title="Deepfake probability %"),
                      xaxis_title="Clip start time (min:sec)", plot_bgcolor="white", paper_bgcolor="white")
    return fig


# ---------------------------------------------------------------------------------------- sidebar
st.session_state.setdefault("history", [])
st.session_state.setdefault("threshold", C.DECISION_THRESHOLD)
st.session_state.setdefault("hop", 1.0)
models = inference.available_models()
with st.sidebar:
    st.markdown(f'<div style="font-size:1.35rem;font-weight:800;letter-spacing:-0.02em">🎙️ VoiceTrust</div>'
                f'<div class="muted" style="margin-bottom:1rem">AI voice deepfake detector</div>', unsafe_allow_html=True)
    page = st.radio("Navigate", ["Home", "History", "Settings", "About"], label_visibility="collapsed")
    if models:
        default = models.index("ann_stats") if "ann_stats" in models else 0
        model_name = st.selectbox("Model", models, index=default,
                                  format_func=lambda n: json.loads((C.MODELS / f"{n}.json").read_text())["label"])
    st.markdown('<div class="muted" style="margin-top:2rem">Audio is analysed on this computer and is not stored.</div>',
                unsafe_allow_html=True)

if not models:
    st.markdown('<div class="hero"><span class="pill">Setup needed</span><h1>No trained model <span>yet</span></h1>'
                '<p>Train the models once, then reload this page:</p></div>', unsafe_allow_html=True)
    st.code("python scripts/run_all.py --quick", language="bash")
    st.stop()

# ------------------------------------------------------------------------------------------- pages
if page == "History":
    st.markdown('<div class="hero"><span class="pill">This session</span><h1>History</h1></div>', unsafe_allow_html=True)
    if st.session_state.history:
        st.dataframe(pd.DataFrame(st.session_state.history), hide_index=True)
        if st.button("Clear history"):
            st.session_state.history = []
            st.rerun()
    else:
        st.info("Nothing analysed yet. Upload a clip on the Home page.")
    st.stop()

if page == "Settings":
    st.markdown('<div class="hero"><span class="pill">Preferences</span><h1>Settings</h1></div>', unsafe_allow_html=True)
    st.session_state.threshold = st.slider("Decision threshold (probability above which a clip is flagged)", 0.10, 0.90,
                                           float(st.session_state.threshold), 0.05)
    st.session_state.hop = st.select_slider("Step between analysed clips (seconds)", options=[0.5, 1.0, 2.0],
                                            value=float(st.session_state.hop))
    st.caption("Every clip is 2 seconds long, the length the models were trained on. A smaller step gives a finer "
               "timeline but takes longer.")
    st.stop()

if page == "About":
    meta = {n: json.loads((C.MODELS / f"{n}.json").read_text()) for n in models}
    st.markdown('<div class="hero"><span class="pill">About</span><h1>How it works</h1></div>', unsafe_allow_html=True)
    st.markdown(f"""
**Task.** Decide whether a voice is real or AI-generated, and stay reliable when the audio is compressed (for example
a voice message) or comes from a recording setting the model has never seen.

**Method.** The recording is cut into overlapping 2-second clips. Each clip becomes a log-Mel spectrogram and is scored by a
small Keras Sequential model (default: an ANN on log-Mel statistics, 18,850 parameters; CNN variants, about 24,000 parameters, can be chosen in the sidebar) The score of the whole recording is the average of the clips.

**Data.** Fake-or-Real (FoR, York University, GNU GPLv3): the for-2sec release for training and testing, and the re-recorded
release as an unseen dataset.

**Models available here:** {", ".join(f"{m['label']} ({m['params']:,} parameters)" for m in meta.values())}.

**Limits and responsible use.** The score is a statistical estimate, not proof. New voice generators, very short or noisy clips and
unusual languages can fool the models. The training data covers a limited set of speakers and generators, so
results can differ between groups of speakers. Do not use this tool as the only evidence against a person. Uploaded audio is
processed in memory on this computer and is not kept.
""")
    st.stop()

# ------------------------------------------------------------------------------------------- home
st.markdown('<div class="hero"><span class="pill">AI Voice Deepfake Detector</span>'
            '<h1>Analyze. Verify. <span>Trust.</span></h1>'
            '<p>Upload an audio clip to detect AI-generated or manipulated speech, with a clip-by-clip breakdown.</p></div>',
            unsafe_allow_html=True)

upload = st.file_uploader("Upload audio", type=["wav", "mp3", "m4a", "flac", "ogg", "aac"], label_visibility="collapsed")
samples = sorted(C.SAMPLE.glob("*.wav"))
real_s, fake_s = [p for p in samples if p.name.startswith("real")], [p for p in samples if p.name.startswith("fake")]
if samples:
    c1, c2, c3 = st.columns([1, 1, 3])
    if real_s and c1.button("Try a real sample"):
        st.session_state.sample = str(real_s[int(np.random.randint(len(real_s)))])
    if fake_s and c2.button("Try a fake sample"):
        st.session_state.sample = str(fake_s[int(np.random.randint(len(fake_s)))])
    c3.markdown('<div class="muted" style="padding-top:.55rem">Supports WAV, MP3, M4A, FLAC, OGG. Samples come from the test set.</div>',
                unsafe_allow_html=True)

wave, name, key = None, None, None
try:
    if upload is not None:
        raw = upload.getvalue()
        wave, name, key = audio_io.decode_bytes(raw), upload.name, hashlib.md5(raw).hexdigest()
        st.session_state.pop("sample", None)
    elif st.session_state.get("sample"):
        path = Path(st.session_state.sample)
        wave, name, key = audio_io.read_wave(path), path.name, str(path)
except ValueError as e:
    st.error(str(e))

if wave is None:
    st.markdown('<div class="card muted">No audio yet. Drop a file above to start.</div>', unsafe_allow_html=True)
    st.stop()

if len(wave) / C.SR > 120:
    st.warning("Only the first 2 minutes are analysed.")
thr, hop = float(st.session_state.threshold), float(st.session_state.hop)
with st.spinner("Analysing ..."):
    res = analyse_cached(key, wave, model_name, hop, thr)
wave = wave[: int(120 * C.SR)]
p = res["p_overall"]
hist_key = (name, model_name, hop, round(thr, 2))
if hist_key not in st.session_state.setdefault("seen", set()):
    st.session_state.seen.add(hist_key)
    st.session_state.history.append({"file": name, "duration (s)": round(res["duration"], 1), "model": res["model"],
                                     "deepfake probability %": round(100 * p, 1),
                                     "verdict": "AI-generated" if res["is_fake"] else "Real voice"})

title = "Likely AI-Generated Voice" if res["is_fake"] else "Real Human Voice"
sub = ("Several clips show patterns typical of synthetic speech." if res["is_fake"]
       else "This audio appears to be genuine, with no strong signs of AI manipulation.")
left, right = st.columns([3, 2])
left.markdown(f'<div class="card"><span class="pill ok">Analysis complete</span><div class="verdict-title" '
              f'style="color:{RED if res["is_fake"] else INK}">{title}</div><div class="muted">{sub}</div>'
              f'<div class="muted" style="margin-top:.6rem">{name} · {fmt_t(res["duration"])} · '
              f'{len(res["p_windows"])} clips · {res["seconds_taken"]:.1f}s</div></div>', unsafe_allow_html=True)
right.markdown(f'<div class="card"><div class="kpi">{ring(p)}<div><div class="muted">Deepfake probability</div>'
               f'<div style="font-weight:700;color:{risk_color(p)};font-size:1.2rem">{risk_word(p)}</div>'
               f'<div class="muted" style="margin-top:.5rem">Confidence</div>'
               f'<div style="font-weight:700;font-size:1.2rem">{res["confidence"] * 100:.1f}%</div></div></div></div>',
               unsafe_allow_html=True)

st.audio(wav_bytes(wave), format="audio/wav")

pw = res["p_windows"]
worst = int(np.argmax(pw))
ind = inference.signal_indicators(wave)
st.markdown(
    f'<div class="insights"><div class="insight"><b>{int(round(res["share_flagged"] * len(pw)))} of {len(pw)} clips flagged</b>'
    f'<span>Clips with probability above {thr:.0%}.</span></div>'
    f'<div class="insight"><b>Most suspicious: {fmt_t(res["starts"][worst])}</b>'
    f'<span>{pw[worst] * 100:.1f}% deepfake probability in that 2-second clip.</span></div>'
    f'<div class="insight"><b>Signal check</b><span>Loudness {ind["loudness_dbfs"]:.0f} dBFS · silence {ind["silence_share"]:.0%} · '
    f'energy above 4 kHz {ind["high_freq_share"]:.0%}</span></div></div>', unsafe_allow_html=True)
st.write("")

tab1, tab2, tab3, tab4 = st.tabs(["Waveform and clips", "Spectrogram", "Clip by clip", "Robustness lab"])
n_clips = len(pw)
if st.session_state.get("last_key") != (key, hop):      # new audio or new step size: start from clip 1
    st.session_state.pop("sel", None)
    st.session_state["last_key"] = (key, hop)
sel = min(st.session_state.get("sel", 0), n_clips - 1)

with tab3:
    if n_clips > 1:
        sel = st.select_slider("Choose a clip", options=list(range(n_clips)), value=sel,
                               format_func=lambda i: f"{fmt_t(res['starts'][i])} – {fmt_t(res['starts'][i] + res['win_s'])}",
                               key="sel")
    st.plotly_chart(clip_bar_figure(res, sel), config={"displayModeBar": False})
    s0 = int(res["starts"][sel] * C.SR)
    clip = audio_io.fix_length(wave[s0: s0 + int(res["win_s"] * C.SR)])
    a, b = st.columns([3, 2])
    a.plotly_chart(spectrogram_figure(clip, f"Selected clip {fmt_t(res['starts'][sel])}", 240), config={"displayModeBar": False})
    b.markdown(f'<div class="card"><div class="muted">Selected clip</div><div style="font-size:1.6rem;font-weight:800;'
               f'color:{risk_color(pw[sel])}">{pw[sel] * 100:.1f}%</div><div class="muted">deepfake probability · '
               f'{risk_word(pw[sel])}</div></div>', unsafe_allow_html=True)
    b.audio(wav_bytes(clip), format="audio/wav")
    table = pd.DataFrame({"Clip": range(1, n_clips + 1), "Start": [fmt_t(s) for s in res["starts"]],
                          "End": [fmt_t(s + res["win_s"]) for s in res["starts"]],
                          "Deepfake probability %": np.round(pw * 100, 1),
                          "Verdict": np.where(pw >= thr, "Flagged", "Real")})
    st.dataframe(table, hide_index=True)

with tab1:
    st.plotly_chart(waveform_figure(wave, res, sel), config={"displayModeBar": False})
    st.caption("Top: waveform. Bottom: one coloured block per analysed clip (green = likely real, red = likely AI). "
               "Hover a block for details. The clip chosen in the “Clip by clip” tab is outlined.")

with tab2:
    st.plotly_chart(spectrogram_figure(wave[: C.SR * 30], "Log-Mel spectrogram (first 30 seconds)"),
                    config={"displayModeBar": False})
    st.caption("Brighter colours mean more energy. This is what the model actually sees.")

with tab4:
    st.write("How stable is the verdict when this recording is compressed or noisy? The same audio is degraded and analysed again.")
    if st.button("Run robustness check"):
        rng = np.random.default_rng(0)
        rows = []
        for cname, cond in C.TEST_CONDITIONS.items():
            try:
                w2 = compression.degrade(wave, cond, rng)
                r2 = inference.analyze(w2, get_bundle(model_name), hop_s=hop, threshold=thr)
                rows.append({"Condition": cname.replace("_", " "), "Deepfake probability %": round(100 * r2["p_overall"], 1)})
            except Exception as e:
                rows.append({"Condition": cname, "Deepfake probability %": np.nan})
        st.session_state.robust = (key, model_name, pd.DataFrame(rows))
    rb = st.session_state.get("robust")
    if rb and rb[0] == key and rb[1] == model_name:
        d = rb[2]
        fig = go.Figure(go.Bar(x=d["Condition"], y=d["Deepfake probability %"],
                               marker_color=[risk_color(v / 100) if v == v else "#ccc" for v in d["Deepfake probability %"]]))
        fig.add_hline(y=thr * 100, line_dash="dot", line_color=MUTED)
        fig.update_layout(height=280, yaxis=dict(range=[0, 100], title="Deepfake probability %"),
                          margin=dict(l=0, r=0, t=10, b=0), plot_bgcolor="white", paper_bgcolor="white")
        st.plotly_chart(fig, config={"displayModeBar": False})
        spread = float(d["Deepfake probability %"].max() - d["Deepfake probability %"].min())
        st.info(f"The probability varies by {spread:.0f} percentage points across conditions. A robust model keeps the same verdict.")

report = {"file": name, "model": res["model"], "deepfake_probability": round(p, 4), "verdict": title,
          "threshold": thr, "clips": [{"start_s": float(s), "end_s": float(s + res["win_s"]), "probability": round(float(v), 4)}
                                      for s, v in zip(res["starts"], pw)],
          "note": "Statistical estimate, not proof."}
d1, d2, _ = st.columns([1, 1, 3])
d1.download_button("Download report (JSON)", json.dumps(report, indent=1), file_name="voicetrust_report.json", mime="application/json")
d2.download_button("Download clips (CSV)", table.to_csv(index=False), file_name="voicetrust_clips.csv", mime="text/csv")
