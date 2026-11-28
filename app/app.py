import datetime
import hashlib
import importlib.util
import os
import tempfile

import joblib
import librosa
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch

# ==============================================================================
# CONFIG & PATHS
# ==============================================================================
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(BASE_DIR, "src")
RES_DIR = os.path.join(BASE_DIR, "results")
HISTORY_CSV = os.path.join(RES_DIR, "app_test_history.csv")

SR = 16000
DURATION = 3.0
NUM_SAMPLES = int(SR * DURATION)

st.set_page_config(
    page_title="Voice Deepfake Detector — RawBoost & Stacked Fusion",
    page_icon="🎙️",
    layout="wide",
)


def load_module_from_path(mod_name, file_path):
    """Import a training script directly from its file path to reuse exact preprocessing/models."""
    spec = importlib.util.spec_from_file_location(mod_name, file_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def safe_logit(p, eps=1e-6):
    """Convert probability to clipped log-odds for stacked meta-classifier."""
    p_c = float(np.clip(p, eps, 1.0 - eps))
    return float(np.log(p_c / (1.0 - p_c)))


def normalize_wave(y):
    """Zero-mean, unit-variance normalization matching training."""
    y = np.asarray(y, dtype=np.float32)
    mean = float(np.mean(y))
    std = float(np.std(y))
    y = (y - mean) / std if std > 1e-6 else (y - mean)
    return np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def get_windows(y, multi_window=False):
    """Return either a single 3s center crop or overlapping 3s windows (1.5s hop)."""
    n = len(y)
    if n <= NUM_SAMPLES:
        padded = np.zeros(NUM_SAMPLES, dtype=np.float32)
        padded[:n] = y
        return [normalize_wave(padded)]

    if not multi_window:
        start = (n - NUM_SAMPLES) // 2
        return [normalize_wave(y[start : start + NUM_SAMPLES])]

    hop = NUM_SAMPLES // 2
    windows = []
    for start in range(0, n - NUM_SAMPLES + 1, hop):
        windows.append(normalize_wave(y[start : start + NUM_SAMPLES]))
    if (n - NUM_SAMPLES) % hop != 0:
        windows.append(normalize_wave(y[-NUM_SAMPLES:]))
    return windows


@st.cache_resource
def load_all_models():
    """Load M1 (MFCC), M2-RB (SmallCNN2D + RawBoost), M3-RB (RawNet-Lite + RawBoost), and Stacked Fusion."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mod_mfcc = load_module_from_path("mod_mfcc", os.path.join(SRC_DIR, "02_train_mfcc.py"))
    mod_cnn = load_module_from_path("mod_cnn", os.path.join(SRC_DIR, "03_train_cnn.py"))
    mod_raw = load_module_from_path("mod_raw", os.path.join(SRC_DIR, "04_train_rawnet.py"))

    # Method 1: MFCC + LogReg
    m1_bundle = joblib.load(os.path.join(RES_DIR, "method1_mfcc", "model.joblib"))

    # Method 2: Prefer RawBoost checkpoint, fall back to baseline
    m2_rb_path = os.path.join(RES_DIR, "method2_cnn2d_rawboost", "model.pt")
    m2_base_path = os.path.join(RES_DIR, "method2_cnn2d", "model.pt")
    m2_path = m2_rb_path if os.path.exists(m2_rb_path) else m2_base_path
    m2_is_rb = os.path.exists(m2_rb_path)

    ckpt2 = torch.load(m2_path, map_location=device, weights_only=True)
    m2 = mod_cnn.SmallCNN2D().to(device)
    m2.load_state_dict(ckpt2["model_state"])
    m2.eval()

    # Method 3: Prefer RawBoost checkpoint, fall back to baseline
    m3_rb_path = os.path.join(RES_DIR, "method3_rawnet_rawboost", "model.pt")
    m3_base_path = os.path.join(RES_DIR, "method3_rawnet", "model.pt")
    m3_path = m3_rb_path if os.path.exists(m3_rb_path) else m3_base_path
    m3_is_rb = os.path.exists(m3_rb_path)

    ckpt3 = torch.load(m3_path, map_location=device, weights_only=True)
    m3 = mod_raw.RawNetLite().to(device)
    m3.load_state_dict(ckpt3["model_state"])
    m3.eval()

    # Stacked Fusion bundle (prefer RawBoost bundle, fall back to baseline)
    stack_rb_path = os.path.join(RES_DIR, "fusion_adaptation_rawboost", "stacked_fusion_rawboost.joblib")
    stack_base_path = os.path.join(RES_DIR, "fusion_adaptation", "stacked_fusion.joblib")
    stack_bundle = None
    if os.path.exists(stack_rb_path):
        stack_bundle = joblib.load(stack_rb_path)
    elif os.path.exists(stack_base_path):
        stack_bundle = joblib.load(stack_base_path)

    return {
        "device": device,
        "mod_mfcc": mod_mfcc,
        "mod_cnn": mod_cnn,
        "mod_raw": mod_raw,
        "m1_bundle": m1_bundle,
        "m1_th": float(m1_bundle["threshold"]),
        "m2": m2,
        "m2_th": float(ckpt2["threshold"]),
        "m2_is_rb": m2_is_rb,
        "m3": m3,
        "m3_th": float(ckpt3["threshold"]),
        "m3_is_rb": m3_is_rb,
        "stack_bundle": stack_bundle,
    }


def predict_audio(file_path, bundle, multi_window=False):
    """Run M1, M2-RB, M3-RB, and all ensemble modes on a single audio file."""
    y_full, _ = librosa.load(file_path, sr=SR, mono=True)
    duration_sec = float(len(y_full) / SR)
    windows = get_windows(y_full, multi_window=multi_window)

    # Method 1: MFCC (40-D) on full clip
    mfcc = librosa.feature.mfcc(y=y_full, sr=SR, n_mfcc=20)
    feat1 = np.concatenate([np.mean(mfcc, axis=1), np.std(mfcc, axis=1)]).reshape(1, -1)
    p1 = float(bundle["m1_bundle"]["model"].predict_proba(bundle["m1_bundle"]["scaler"].transform(feat1))[0, 1])

    device = bundle["device"]
    mod_cnn = bundle["mod_cnn"]

    # Method 2 & Method 3 across windows
    p2_list, p3_list = [], []
    with torch.no_grad():
        for w in windows:
            spec = mod_cnn.wave_to_logmel(w)
            x2 = torch.from_numpy(spec[None, None, :, :]).float().to(device)
            p2_list.append(float(torch.sigmoid(bundle["m2"](x2)).item()))

            x3 = torch.from_numpy(w[None, None, :]).float().to(device)
            p3_list.append(float(torch.sigmoid(bundle["m3"](x3)).item()))

    p2 = float(np.mean(p2_list))
    p3 = float(np.mean(p3_list))

    th1, th2, th3 = bundle["m1_th"], bundle["m2_th"], bundle["m3_th"]
    v1 = int(p1 >= th1)
    v2 = int(p2 >= th2)
    v3 = int(p3 >= th3)

    # Ensemble scores
    p_dl_avg = 0.5 * (p2 + p3)
    th_dl_avg = 0.5 * (th2 + th3)

    p_all_avg = (p1 + p2 + p3) / 3.0
    th_all_avg = (th1 + th2 + th3) / 3.0

    vote_sum = v1 + v2 + v3
    p_vote = vote_sum / 3.0
    th_vote = 0.5

    results = {
        "duration_sec": duration_sec,
        "num_windows": len(windows),
        "M1: MFCC + LogReg": {"prob": p1, "th": th1, "pred": v1},
        "M2-RB: SmallCNN2D (+RawBoost)": {"prob": p2, "th": th2, "pred": v2},
        "M3-RB: RawNet-Lite (+RawBoost)": {"prob": p3, "th": th3, "pred": v3},
        "Simple Average (All 3 Models)": {"prob": p_all_avg, "th": th_all_avg, "pred": int(p_all_avg >= th_all_avg)},
        "Deep Learning Average (M2-RB + M3-RB)": {"prob": p_dl_avg, "th": th_dl_avg, "pred": int(p_dl_avg >= th_dl_avg)},
        "Majority Vote (2 of 3)": {"prob": p_vote, "th": th_vote, "pred": int(vote_sum >= 2)},
    }

    sb = bundle["stack_bundle"]
    if sb is not None:
        z1, z2, z3 = safe_logit(p1), safe_logit(p2), safe_logit(p3)
        p_stack_all = float(sb["meta_all"].predict_proba(np.array([[z1, z2, z3]]))[0, 1])
        th_stack_all = float(sb["th_stack_all"])
        results["Stacked Fusion (M1 + M2-RB + M3-RB)"] = {
            "prob": p_stack_all,
            "th": th_stack_all,
            "pred": int(p_stack_all >= th_stack_all),
        }

        p_stack_dl = float(sb["meta_dl"].predict_proba(np.array([[z2, z3]]))[0, 1])
        th_stack_dl = float(sb["th_stack_dl"])
        results["Stacked Fusion (M2-RB + M3-RB)"] = {
            "prob": p_stack_dl,
            "th": th_stack_dl,
            "pred": int(p_stack_dl >= th_stack_dl),
        }

    return results


def plot_classification_distributions(comp_df):
    """Plot Real vs. Fake probability distribution and threshold for each classifier in progression order."""
    labels = comp_df["Detector"].tolist()
    fake_pcts = comp_df["Fake Prob (%)"].to_numpy(dtype=float)
    real_pcts = 100.0 - fake_pcts
    thresholds = comp_df["Threshold (%)"].to_numpy(dtype=float)
    verdicts = comp_df["Verdict"].tolist()

    y_pos = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9.5, max(4.2, 0.58 * len(labels))), dpi=150)

    # Stacked horizontal bars: Fake (%) on left, Real (%) on right
    ax.barh(y_pos, fake_pcts, height=0.58, color="#EF4444", alpha=0.88, label="Fake Probability (%)")
    ax.barh(y_pos, real_pcts, left=fake_pcts, height=0.58, color="#10B981", alpha=0.82, label="Real Probability (%)")

    # Mark each classifier's calibrated decision threshold on its own bar
    for i, (f_pct, r_pct, th, verdict) in enumerate(zip(fake_pcts, real_pcts, thresholds, verdicts)):
        ax.plot(
            [th, th],
            [i - 0.34, i + 0.34],
            color="#111827",
            linewidth=2.2,
            linestyle="--",
            label="Decision Threshold" if i == 0 else None,
        )
        # Annotate Fake % / Real % cleanly
        if f_pct >= 14:
            ax.text(f_pct / 2.0, i, f"{f_pct:.1f}%", va="center", ha="center", color="white", fontsize=8.5, fontweight="bold")
        if r_pct >= 14:
            ax.text(f_pct + r_pct / 2.0, i, f"{r_pct:.1f}%", va="center", ha="center", color="white", fontsize=8.5, fontweight="bold")
        ax.text(101.5, i, verdict, va="center", ha="left", fontsize=8.5, fontweight="bold",
                color="#DC2626" if verdict == "FAKE" else "#059669")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()  # Top-to-bottom progression: M1 -> M2-RB -> M3-RB -> Ensembles -> Stacked
    ax.set_xlim(0, 112)
    ax.set_xlabel("Class Probability Distribution (%)")
    ax.set_title("Real vs. Fake Probability Distribution by Classifier (Progression Order)", fontsize=10.5, fontweight="bold")
    ax.grid(axis="x", linestyle=":", alpha=0.4)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, -0.22), ncol=3, frameon=False, fontsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    return fig


def log_test_result(audio_hash, source_name, primary_mode, res):
    """Append unique inference run to results/app_test_history.csv."""
    key = f"{audio_hash}_{primary_mode}_{res['num_windows']}"
    if st.session_state.get("last_logged_key") == key:
        return

    os.makedirs(RES_DIR, exist_ok=True)
    primary = res[primary_mode]
    row = {
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "audio_name": source_name,
        "duration_sec": round(res["duration_sec"], 2),
        "windows": res["num_windows"],
        "primary_detector": primary_mode,
        "primary_prob_fake": round(primary["prob"], 4),
        "primary_threshold": round(primary["th"], 4),
        "primary_verdict": "FAKE" if primary["pred"] == 1 else "REAL",
        "m1_prob": round(res["M1: MFCC + LogReg"]["prob"], 4),
        "m2_rb_prob": round(res["M2-RB: SmallCNN2D (+RawBoost)"]["prob"], 4),
        "m3_rb_prob": round(res["M3-RB: RawNet-Lite (+RawBoost)"]["prob"], 4),
        "stacked_dl_prob": round(res.get("Stacked Fusion (M2-RB + M3-RB)", {}).get("prob", float("nan")), 4),
    }
    df_new = pd.DataFrame([row])
    if os.path.exists(HISTORY_CSV):
        df_new.to_csv(HISTORY_CSV, mode="a", header=False, index=False)
    else:
        df_new.to_csv(HISTORY_CSV, mode="w", header=True, index=False)
    st.session_state["last_logged_key"] = key


# ==============================================================================
# UI LAYOUT
# ==============================================================================
bundle = load_all_models()

st.title("🎙️ Voice Deepfake Detection Benchmark")
st.caption(
    "From-scratch 16 kHz multi-representation detector — MFCC + LogReg, SmallCNN2D (+RawBoost), "
    "RawNet-Lite (+RawBoost), and Validation-Fitted Stacked Fusion."
)

# Progression order: M1 -> M2-RB -> M3-RB -> Simple Avg -> DL Avg -> Majority Vote -> Stacked
detector_options = [
    "M1: MFCC + LogReg",
    "M2-RB: SmallCNN2D (+RawBoost)",
    "M3-RB: RawNet-Lite (+RawBoost)",
    "Simple Average (All 3 Models)",
    "Deep Learning Average (M2-RB + M3-RB)",
    "Majority Vote (2 of 3)",
]
if bundle["stack_bundle"] is not None:
    detector_options.extend([
        "Stacked Fusion (M1 + M2-RB + M3-RB)",
        "Stacked Fusion (M2-RB + M3-RB)",
    ])

default_detector = (
    "Stacked Fusion (M2-RB + M3-RB)"
    if bundle["stack_bundle"] is not None
    else "M2-RB: SmallCNN2D (+RawBoost)"
)
default_idx = detector_options.index(default_detector)

# Sidebar controls
with st.sidebar:
    st.header("Detector Settings")

    primary_mode = st.selectbox(
        "Primary Detector",
        options=detector_options,
        index=default_idx,
        help="Stacked Fusion (M2-RB + M3-RB) achieved our lowest held-out EER (7.81%) and highest unseen AUC (0.9598). M2-RB is our best single model (92.47% test accuracy).",
    )

    multi_window = st.checkbox(
        "Multi-window sliding inference (3s overlapping)",
        value=False,
        help="Averages predictions across overlapping 3-second windows (1.5s hop) for clips longer than 3s. Unchecked = exact 3s center crop matching offline benchmarks.",
    )

    st.divider()
    st.subheader("Loaded Checkpoints")
    st.markdown(f"- **Device:** `{bundle['device']}`")
    st.markdown(f"- **M2 (`SmallCNN2D`):** `{'RawBoost + mu-law' if bundle['m2_is_rb'] else 'Baseline'}` (th={bundle['m2_th']:.3f})")
    st.markdown(f"- **M3 (`RawNet-Lite`):** `{'RawBoost + mu-law' if bundle['m3_is_rb'] else 'Baseline'}` (th={bundle['m3_th']:.3f})")
    st.markdown(f"- **Stacked Meta-Model:** `{'Loaded' if bundle['stack_bundle'] is not None else 'Not found'}`")

    st.divider()
    st.subheader("Test History Log")
    if os.path.exists(HISTORY_CSV):
        hist_df = pd.read_csv(HISTORY_CSV)
        st.caption(f"{len(hist_df)} logged tests in `results/app_test_history.csv`")
        st.download_button(
            "Download History CSV",
            data=hist_df.to_csv(index=False).encode("utf-8"),
            file_name="app_test_history.csv",
            mime="text/csv",
            use_container_width=True,
        )
    else:
        st.caption("No tests logged yet.")

# Input tabs
tab_upload, tab_mic = st.tabs(["📁 Upload Audio File", "🎤 Record Live Microphone"])

audio_bytes = None
audio_name = None

with tab_upload:
    uploaded = st.file_uploader(
        "Upload a voice clip (.wav, .mp3, .flac, .ogg, .m4a)",
        type=["wav", "mp3", "flac", "ogg", "m4a"],
    )
    if uploaded is not None:
        audio_bytes = uploaded.getvalue()
        audio_name = uploaded.name

with tab_mic:
    recorded = st.audio_input("Record at least 3 seconds of clear speech")
    if recorded is not None:
        audio_bytes = recorded.getvalue()
        audio_name = f"mic_recording_{datetime.datetime.now().strftime('%H%M%S')}.wav"

if audio_bytes is not None:
    st.audio(audio_bytes)
    suffix = os.path.splitext(audio_name)[1] if audio_name and "." in audio_name else ".wav"
    audio_hash = hashlib.md5(audio_bytes).hexdigest()[:12]

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    try:
        with st.spinner("Analyzing audio across all models..."):
            res = predict_audio(tmp_path, bundle, multi_window=multi_window)
        log_test_result(audio_hash, audio_name, primary_mode, res)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    primary = res[primary_mode]
    is_fake = primary["pred"] == 1
    prob_fake = primary["prob"]
    th = primary["th"]

    if is_fake:
        st.error(f"### 🚨 DEEPFAKE DETECTED  —  ({primary_mode})")
    else:
        st.success(f"### ✅ LIKELY REAL VOICE  —  ({primary_mode})")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Fake Probability", f"{prob_fake * 100:.1f}%")
    c2.metric("Decision Threshold", f"{th * 100:.1f}%")
    c3.metric("Audio Duration", f"{res['duration_sec']:.2f} s")
    c4.metric("Windows Analyzed", f"{res['num_windows']}")

    # Side-by-side comparison expander (in strict progression order)
    with st.expander("🔍 Compare All Models & Ensembles (Progression Order)", expanded=True):
        rows = []
        for name in detector_options:
            if name in res:
                item = res[name]
                fake_p = round(item["prob"] * 100.0, 2)
                rows.append({
                    "Detector": name,
                    "Fake Prob (%)": fake_p,
                    "Real Prob (%)": round(100.0 - fake_p, 2),
                    "Threshold (%)": round(item["th"] * 100.0, 2),
                    "Verdict": "FAKE" if item["pred"] == 1 else "REAL",
                })
        comp_df = pd.DataFrame(rows)
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        fig = plot_classification_distributions(comp_df)
        st.pyplot(fig)
        plt.close(fig)

    if os.path.exists(HISTORY_CSV):
        with st.expander("📜 Recent Logged Tests"):
            st.dataframe(pd.read_csv(HISTORY_CSV).tail(10), use_container_width=True, hide_index=True)