import hashlib
import importlib.util
import os
import tempfile
from datetime import datetime
import joblib
import librosa
import numpy as np
import pandas as pd
import streamlit as st
import torch

BASE_DIR = r"C:\Users\Admin\Desktop\DL_Final"
SRC_DIR = os.path.join(BASE_DIR, "src")
RES_DIR = os.path.join(BASE_DIR, "results")
COMP_DIR = os.path.join(RES_DIR, "comparison")
HISTORY_CSV = os.path.join(RES_DIR, "app_test_history.csv")

DETECTOR_OPTIONS = [
    "Method 3: RawNet-Lite (1D+BiGRU)",
    "Method 2: 2D CNN (Log-Mel)",
    "Method 1: MFCC (40-D) + LogReg",
    "Average (All 3 Models)",
    "Deep Learning Average (Method 2 + Method 3)",
    "Majority Vote (2 of 3 Models)",
]


def load_module(name, path):
    """Import a training script by file path to reuse exact model and preprocessing code."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@st.cache_resource
def load_all_models():
    """Load Method 1, Method 2, and Method 3 artifacts once into memory."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mod_mfcc = load_module("mod_mfcc", os.path.join(SRC_DIR, "02_train_mfcc.py"))
    mod_cnn = load_module("mod_cnn", os.path.join(SRC_DIR, "03_train_cnn.py"))
    mod_raw = load_module("mod_raw", os.path.join(SRC_DIR, "04_train_rawnet.py"))

    m1_bundle = joblib.load(os.path.join(RES_DIR, "method1_mfcc", "model.joblib"))

    ckpt2 = torch.load(os.path.join(RES_DIR, "method2_cnn2d", "model.pt"), map_location=device, weights_only=True)
    m2_model = mod_cnn.SmallCNN2D().to(device)
    m2_model.load_state_dict(ckpt2["model_state"])
    m2_model.eval()

    ckpt3 = torch.load(os.path.join(RES_DIR, "method3_rawnet", "model.pt"), map_location=device, weights_only=True)
    m3_model = mod_raw.RawNetLite().to(device)
    m3_model.load_state_dict(ckpt3["model_state"])
    m3_model.eval()

    return {
        "device": device,
        "mod_mfcc": mod_mfcc,
        "mod_cnn": mod_cnn,
        "mod_raw": mod_raw,
        "m1": m1_bundle,
        "m2": {"model": m2_model, "threshold": float(ckpt2["threshold"])},
        "m3": {"model": m3_model, "threshold": float(ckpt3["threshold"])},
    }


def predict_all_methods(audio_path, models):
    """Run Method 1, Method 2, Method 3, and ensemble combinations on the same audio file."""
    device = models["device"]
    results = {}

    # Method 1: 40-D MFCC + Logistic Regression
    feat1 = models["mod_mfcc"].extract_mfcc_40(audio_path).reshape(1, -1)
    p1 = float(models["m1"]["model"].predict_proba(models["m1"]["scaler"].transform(feat1))[0, 1])
    th1 = float(models["m1"]["threshold"])
    results["m1"] = {
        "name": "Method 1: MFCC (40-D) + LogReg",
        "input": "16 kHz MFCC Stats",
        "prob_fake": p1,
        "threshold": th1,
        "verdict": "FAKE" if p1 >= th1 else "REAL",
    }

    # Method 2: 2D CNN on 3s Log-Mel Spectrogram
    y2 = models["mod_cnn"].load_fixed_wave(audio_path, random_crop=False)
    spec2 = models["mod_cnn"].wave_to_logmel(y2)[None, None, :, :]
    x2 = torch.from_numpy(spec2).float().to(device)
    with torch.no_grad():
        p2 = float(torch.sigmoid(models["m2"]["model"](x2)).item())
    th2 = models["m2"]["threshold"]
    results["m2"] = {
        "name": "Method 2: 2D CNN (Log-Mel)",
        "input": "3s 16 kHz Log-Mel",
        "prob_fake": p2,
        "threshold": th2,
        "verdict": "FAKE" if p2 >= th2 else "REAL",
    }

    # Method 3: RawNet-Lite on 3s Raw 1D Waveform
    y3 = models["mod_raw"].load_fixed_wave(audio_path, random_crop=False)
    x3 = torch.from_numpy(y3[None, None, :]).float().to(device)
    with torch.no_grad():
        p3 = float(torch.sigmoid(models["m3"]["model"](x3)).item())
    th3 = models["m3"]["threshold"]
    results["m3"] = {
        "name": "Method 3: RawNet-Lite (1D+BiGRU)",
        "input": "3s 16 kHz Raw Wave",
        "prob_fake": p3,
        "threshold": th3,
        "verdict": "FAKE" if p3 >= th3 else "REAL",
    }

    # Ensemble 1: Simple Average of All 3 Models
    p_avg3 = float(np.mean([p1, p2, p3]))
    th_avg3 = float(np.mean([th1, th2, th3]))
    results["avg3"] = {
        "name": "Average (All 3 Models)",
        "input": "Mean of M1, M2, M3",
        "prob_fake": p_avg3,
        "threshold": th_avg3,
        "verdict": "FAKE" if p_avg3 >= th_avg3 else "REAL",
    }

    # Ensemble 2: Deep Learning Average (Method 2 + Method 3)
    p_dl = float(np.mean([p2, p3]))
    th_dl = float(np.mean([th2, th3]))
    results["avg_dl"] = {
        "name": "Deep Learning Average (Method 2 + Method 3)",
        "input": "Mean of M2 & M3",
        "prob_fake": p_dl,
        "threshold": th_dl,
        "verdict": "FAKE" if p_dl >= th_dl else "REAL",
    }

    # Ensemble 3: Majority Vote (at least 2 of 3 models say FAKE)
    fake_votes = sum(1 for k in ("m1", "m2", "m3") if results[k]["verdict"] == "FAKE")
    results["vote"] = {
        "name": "Majority Vote (2 of 3 Models)",
        "input": f"{fake_votes}/3 models voted FAKE",
        "prob_fake": p_avg3,
        "threshold": th_avg3,
        "verdict": "FAKE" if fake_votes >= 2 else "REAL",
        "votes": fake_votes,
    }

    return results


def get_selected_result(preds, choice):
    """Map the dropdown label to its corresponding prediction dictionary."""
    mapping = {
        "Method 3: RawNet-Lite (1D+BiGRU)": preds["m3"],
        "Method 2: 2D CNN (Log-Mel)": preds["m2"],
        "Method 1: MFCC (40-D) + LogReg": preds["m1"],
        "Average (All 3 Models)": preds["avg3"],
        "Deep Learning Average (Method 2 + Method 3)": preds["avg_dl"],
        "Majority Vote (2 of 3 Models)": preds["vote"],
    }
    return mapping[choice]


def log_test_result(source_name, duration_sec, clip_hash, primary_choice, preds):
    """Append a single test run with all model scores and verdicts to results/app_test_history.csv."""
    os.makedirs(RES_DIR, exist_ok=True)
    primary = get_selected_result(preds, primary_choice)

    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source": source_name,
        "duration_sec": round(float(duration_sec), 2),
        "clip_hash": clip_hash[:10],
        "primary_detector": primary_choice,
        "primary_verdict": primary["verdict"],
        "primary_prob_fake_%": round(primary["prob_fake"] * 100.0, 2),
        "m1_prob_%": round(preds["m1"]["prob_fake"] * 100.0, 2),
        "m1_th": round(preds["m1"]["threshold"], 4),
        "m1_verdict": preds["m1"]["verdict"],
        "m2_prob_%": round(preds["m2"]["prob_fake"] * 100.0, 2),
        "m2_th": round(preds["m2"]["threshold"], 4),
        "m2_verdict": preds["m2"]["verdict"],
        "m3_prob_%": round(preds["m3"]["prob_fake"] * 100.0, 2),
        "m3_th": round(preds["m3"]["threshold"], 4),
        "m3_verdict": preds["m3"]["verdict"],
        "avg3_prob_%": round(preds["avg3"]["prob_fake"] * 100.0, 2),
        "avg3_verdict": preds["avg3"]["verdict"],
        "avg_dl_prob_%": round(preds["avg_dl"]["prob_fake"] * 100.0, 2),
        "avg_dl_verdict": preds["avg_dl"]["verdict"],
        "vote_fake_count": preds["vote"]["votes"],
        "vote_verdict": preds["vote"]["verdict"],
    }

    df_new = pd.DataFrame([row])
    if os.path.exists(HISTORY_CSV):
        df_new.to_csv(HISTORY_CSV, mode="a", header=False, index=False)
    else:
        df_new.to_csv(HISTORY_CSV, index=False)


def main():
    st.set_page_config(page_title="Voice Deepfake Detector", layout="centered")
    st.title("Voice Deepfake Detection")

    # Let user pick which detector/ensemble acts as the primary verdict
    primary_choice = st.selectbox("Primary Detector", DETECTOR_OPTIONS, index=0)
    st.caption(f"Active primary detector: **{primary_choice}** | Standardized at 16 kHz")

    models = load_all_models()

    tab_upload, tab_mic = st.tabs(["Upload Audio", "Record Microphone"])
    audio_bytes = None
    source_name = None
    suffix = ".wav"

    with tab_upload:
        uploaded = st.file_uploader("Upload a voice clip", type=["wav", "mp3", "flac", "ogg", "m4a"])
        if uploaded is not None:
            audio_bytes = uploaded.read()
            source_name = f"Upload: {uploaded.name}"
            _, ext = os.path.splitext(uploaded.name)
            suffix = ext if ext else ".wav"

    with tab_mic:
        recorded = st.audio_input("Record a short 3+ second clip")
        if recorded is not None:
            audio_bytes = recorded.read()
            source_name = "Microphone Recording"
            suffix = ".wav"

    if audio_bytes is not None:
        st.audio(audio_bytes)
        clip_hash = hashlib.md5(audio_bytes).hexdigest()

        # Re-run inference only when a new audio clip is provided
        if st.session_state.get("last_clip_hash") != clip_hash:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(audio_bytes)
                tmp_path = tmp.name

            try:
                with st.spinner("Analyzing audio across all 3 models..."):
                    duration_sec = librosa.get_duration(path=tmp_path)
                    preds = predict_all_methods(tmp_path, models)
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

            st.session_state["last_clip_hash"] = clip_hash
            st.session_state["last_preds"] = preds
            st.session_state["last_duration"] = duration_sec
            log_test_result(source_name, duration_sec, clip_hash, primary_choice, preds)
            st.toast("Test saved to results/app_test_history.csv")

        preds = st.session_state["last_preds"]
        primary = get_selected_result(preds, primary_choice)

        # Primary Output
        st.subheader(f"Primary Result — {primary['name']}")
        if primary["verdict"] == "FAKE":
            st.error("**Verdict: FAKE (AI-Generated / Cloned)**")
        else:
            st.success("**Verdict: REAL (Authentic Human Voice)**")

        c1, c2, c3 = st.columns(3)
        c1.metric("Fake Probability", f"{primary['prob_fake'] * 100:.1f}%")
        c2.metric("Real Probability", f"{(1.0 - primary['prob_fake']) * 100:.1f}%")
        if primary_choice == "Majority Vote (2 of 3 Models)":
            c3.metric("Fake Votes", f"{primary['votes']} / 3")
        else:
            c3.metric("Decision Threshold", f"{primary['threshold']:.3f}")
        st.progress(min(max(primary["prob_fake"], 0.0), 1.0))

        # Expandable Dropdown: Compare All 3 Methods + Ensembles on This Clip
        with st.expander("Compare All 3 Methods & Ensembles on This Clip", expanded=False):
            comp_rows = []
            for key in ("m1", "m2", "m3", "avg3", "avg_dl", "vote"):
                r = preds[key]
                comp_rows.append({
                    "Method": r["name"],
                    "Input": r["input"],
                    "Fake Prob (%)": round(r["prob_fake"] * 100.0, 2),
                    "Threshold": round(r["threshold"], 4),
                    "Verdict": r["verdict"],
                })
            df_live = pd.DataFrame(comp_rows)
            st.dataframe(df_live, use_container_width=True, hide_index=True)
            st.bar_chart(df_live.iloc[:3].set_index("Method")["Fake Prob (%)"])

    st.divider()

    # Expandable Dropdown: Saved Live Test History
    with st.expander("Saved Test History (results/app_test_history.csv)", expanded=False):
        if os.path.exists(HISTORY_CSV):
            df_hist = pd.read_csv(HISTORY_CSV)
            st.dataframe(df_hist.iloc[::-1], use_container_width=True, hide_index=True)
            col_dl, col_clr = st.columns([1, 1])
            with col_dl:
                st.download_button(
                    "Download History CSV",
                    data=df_hist.to_csv(index=False).encode("utf-8"),
                    file_name="app_test_history.csv",
                    mime="text/csv",
                )
            with col_clr:
                if st.button("Clear Saved History"):
                    os.remove(HISTORY_CSV)
                    st.session_state.pop("last_clip_hash", None)
                    st.rerun()
        else:
            st.info("No tests recorded yet. Upload or record an audio clip above.")

    # Expandable Dropdown: Saved Offline Benchmark Results & Charts
    with st.expander("Offline 3-Method Benchmark Results (Test & Unseen DeepVoice)", expanded=False):
        csv_path = os.path.join(COMP_DIR, "final_comparison.csv")
        if os.path.exists(csv_path):
            st.dataframe(pd.read_csv(csv_path), use_container_width=True, hide_index=True)
        bar_img = os.path.join(COMP_DIR, "model_comparison_bars.png")
        roc_img = os.path.join(COMP_DIR, "roc_curves_test.png")
        if os.path.exists(bar_img):
            st.image(bar_img, caption="3-Method Comparison Across Audio Representations", use_container_width=True)
        if os.path.exists(roc_img):
            st.image(roc_img, caption="Held-Out Test ROC Curves", use_container_width=True)


if __name__ == "__main__":
    main()