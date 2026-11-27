import importlib.util
import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve
from torch.utils.data import DataLoader

BASE_DIR = r"C:\Users\Admin\Desktop\DL_Final"
SPLITS_DIR = os.path.join(BASE_DIR, "splits")
RES_DIR = os.path.join(BASE_DIR, "results")
OUT_DIR = os.path.join(RES_DIR, "comparison")


def load_module_from_path(mod_name, file_path):
    """Load a Python file by path without requiring package __init__.py files."""
    spec = importlib.util.spec_from_file_location(mod_name, file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compute_eer(y_true, y_prob):
    """Compute Equal Error Rate (lower is better)."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[idx] + fnr[idx]) / 2.0)


def split_metrics(y_true, probs, th):
    """Compute accuracy, F1, AUC, EER, real catch rate, and fake catch rate."""
    preds = (probs >= th).astype(int)
    real_m = y_true == 0
    fake_m = y_true == 1
    return {
        "acc": float(accuracy_score(y_true, preds) * 100.0),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "auc": float(roc_auc_score(y_true, probs)) if len(np.unique(y_true)) == 2 else float("nan"),
        "eer": float(compute_eer(y_true, probs) * 100.0) if len(np.unique(y_true)) == 2 else float("nan"),
        "real_caught": float((preds[real_m] == 0).mean() * 100.0) if np.any(real_m) else float("nan"),
        "fake_caught": float((preds[fake_m] == 1).mean() * 100.0) if np.any(fake_m) else float("nan"),
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    test_df = pd.read_csv(os.path.join(SPLITS_DIR, "test.csv"))
    dv_path = os.path.join(SPLITS_DIR, "deepvoice_unseen.csv")
    has_dv = os.path.exists(dv_path)
    dv_df = pd.read_csv(dv_path) if has_dv else pd.DataFrame()

    mod_mfcc = load_module_from_path("mod_mfcc", os.path.join(BASE_DIR, "src", "02_train_mfcc.py"))
    mod_cnn = load_module_from_path("mod_cnn", os.path.join(BASE_DIR, "src", "03_train_cnn.py"))
    mod_raw = load_module_from_path("mod_raw", os.path.join(BASE_DIR, "src", "04_train_rawnet.py"))

    rows = []
    roc_curves = []

    # 1. Method 1: MFCC + Logistic Regression
    m1_bundle = joblib.load(os.path.join(RES_DIR, "method1_mfcc", "model.joblib"))
    th1 = float(m1_bundle["threshold"])
    X1_te, y1_te, _ = mod_mfcc.extract_features_df(test_df, "m1_test")
    p1_te = m1_bundle["model"].predict_proba(m1_bundle["scaler"].transform(X1_te))[:, 1]
    s1_te = split_metrics(y1_te, p1_te, th1)
    fpr1, tpr1, _ = roc_curve(y1_te, p1_te)
    roc_curves.append(("Method 1: MFCC + LogReg", fpr1, tpr1, s1_te["auc"]))

    if has_dv and len(dv_df) > 0:
        X1_dv, y1_dv, _ = mod_mfcc.extract_features_df(dv_df, "m1_deepvoice")
        p1_dv = m1_bundle["model"].predict_proba(m1_bundle["scaler"].transform(X1_dv))[:, 1]
        s1_dv = split_metrics(y1_dv, p1_dv, th1)
    else:
        s1_dv = {"acc": np.nan, "auc": np.nan, "fake_caught": np.nan}

    rows.append({
        "Method": "Method 1: MFCC (40-D) + LogReg",
        "Input": "16kHz MFCC Stats",
        "Threshold": round(th1, 4),
        "Test_Acc_%": round(s1_te["acc"], 2),
        "Test_AUC": round(s1_te["auc"], 4),
        "Test_EER_%": round(s1_te["eer"], 2),
        "Test_Real_Caught_%": round(s1_te["real_caught"], 1),
        "Test_Fake_Caught_%": round(s1_te["fake_caught"], 1),
        "DeepVoice_Acc_%": round(s1_dv["acc"], 2),
        "DeepVoice_AUC": round(s1_dv["auc"], 4),
        "DeepVoice_Fake_Caught_%": round(s1_dv["fake_caught"], 1),
    })

    # 2. Method 2: 2D CNN on Log-Mel Spectrograms
    ckpt2 = torch.load(os.path.join(RES_DIR, "method2_cnn2d", "model.pt"), map_location=device, weights_only=True)
    m2 = mod_cnn.SmallCNN2D().to(device)
    m2.load_state_dict(ckpt2["model_state"])
    th2 = float(ckpt2["threshold"])

    ds2_te = mod_cnn.SpectrogramDataset(os.path.join(SPLITS_DIR, "test.csv"), augment=False)
    ld2_te = DataLoader(ds2_te, batch_size=64, shuffle=False, num_workers=0, pin_memory=use_amp)
    p2_te = mod_cnn.predict_probs(m2, ld2_te, device, use_amp)
    s2_te = split_metrics(ds2_te.df["label"].to_numpy(dtype=int), p2_te, th2)
    fpr2, tpr2, _ = roc_curve(ds2_te.df["label"].to_numpy(dtype=int), p2_te)
    roc_curves.append(("Method 2: 2D CNN (Log-Mel)", fpr2, tpr2, s2_te["auc"]))

    if has_dv and len(dv_df) > 0:
        ds2_dv = mod_cnn.SpectrogramDataset(dv_path, augment=False)
        ld2_dv = DataLoader(ds2_dv, batch_size=64, shuffle=False, num_workers=0, pin_memory=use_amp)
        p2_dv = mod_cnn.predict_probs(m2, ld2_dv, device, use_amp)
        s2_dv = split_metrics(ds2_dv.df["label"].to_numpy(dtype=int), p2_dv, th2)
    else:
        s2_dv = {"acc": np.nan, "auc": np.nan, "fake_caught": np.nan}

    rows.append({
        "Method": "Method 2: 2D CNN (Log-Mel)",
        "Input": "3s 16kHz Log-Mel",
        "Threshold": round(th2, 4),
        "Test_Acc_%": round(s2_te["acc"], 2),
        "Test_AUC": round(s2_te["auc"], 4),
        "Test_EER_%": round(s2_te["eer"], 2),
        "Test_Real_Caught_%": round(s2_te["real_caught"], 1),
        "Test_Fake_Caught_%": round(s2_te["fake_caught"], 1),
        "DeepVoice_Acc_%": round(s2_dv["acc"], 2),
        "DeepVoice_AUC": round(s2_dv["auc"], 4),
        "DeepVoice_Fake_Caught_%": round(s2_dv["fake_caught"], 1),
    })

    # 3. Method 3: RawNet-Lite on Raw Waveforms
    ckpt3 = torch.load(os.path.join(RES_DIR, "method3_rawnet", "model.pt"), map_location=device, weights_only=True)
    m3 = mod_raw.RawNetLite().to(device)
    m3.load_state_dict(ckpt3["model_state"])
    th3 = float(ckpt3["threshold"])

    ds3_te = mod_raw.RawWaveDataset(os.path.join(SPLITS_DIR, "test.csv"), augment=False)
    ld3_te = DataLoader(ds3_te, batch_size=64, shuffle=False, num_workers=0, pin_memory=use_amp)
    p3_te = mod_raw.predict_probs(m3, ld3_te, device, use_amp)
    s3_te = split_metrics(ds3_te.df["label"].to_numpy(dtype=int), p3_te, th3)
    fpr3, tpr3, _ = roc_curve(ds3_te.df["label"].to_numpy(dtype=int), p3_te)
    roc_curves.append(("Method 3: RawNet-Lite (1D+BiGRU)", fpr3, tpr3, s3_te["auc"]))

    if has_dv and len(dv_df) > 0:
        ds3_dv = mod_raw.RawWaveDataset(dv_path, augment=False)
        ld3_dv = DataLoader(ds3_dv, batch_size=64, shuffle=False, num_workers=0, pin_memory=use_amp)
        p3_dv = mod_raw.predict_probs(m3, ld3_dv, device, use_amp)
        s3_dv = split_metrics(ds3_dv.df["label"].to_numpy(dtype=int), p3_dv, th3)
    else:
        s3_dv = {"acc": np.nan, "auc": np.nan, "fake_caught": np.nan}

    rows.append({
        "Method": "Method 3: RawNet-Lite (1D+BiGRU)",
        "Input": "3s 16kHz Raw Wave",
        "Threshold": round(th3, 4),
        "Test_Acc_%": round(s3_te["acc"], 2),
        "Test_AUC": round(s3_te["auc"], 4),
        "Test_EER_%": round(s3_te["eer"], 2),
        "Test_Real_Caught_%": round(s3_te["real_caught"], 1),
        "Test_Fake_Caught_%": round(s3_te["fake_caught"], 1),
        "DeepVoice_Acc_%": round(s3_dv["acc"], 2),
        "DeepVoice_AUC": round(s3_dv["auc"], 4),
        "DeepVoice_Fake_Caught_%": round(s3_dv["fake_caught"], 1),
    })

    comp_df = pd.DataFrame(rows)
    csv_path = os.path.join(OUT_DIR, "final_comparison.csv")
    comp_df.to_csv(csv_path, index=False)

    txt_path = os.path.join(OUT_DIR, "comparison_summary.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("=== 3-METHOD COMPARISON (UNIFIED 16 kHz MODERN SPLIT) ===\n\n")
        f.write(comp_df.to_string(index=False) + "\n")

    # Bar chart comparing Held-Out Test Acc, Fake Caught %, and Unseen DeepVoice AUC
    labels = ["MFCC + LogReg", "2D CNN (Log-Mel)", "RawNet-Lite (1D)"]
    test_accs = [r["Test_Acc_%"] for r in rows]
    fake_caughts = [r["Test_Fake_Caught_%"] for r in rows]
    dv_aucs_pct = [r["DeepVoice_AUC"] * 100.0 for r in rows]

    x = np.arange(len(labels))
    w = 0.25
    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=200)
    b1 = ax.bar(x - w, test_accs, width=w, label="Held-Out Test Acc (%)")
    b2 = ax.bar(x, fake_caughts, width=w, label="Test Fake Caught (%)")
    b3 = ax.bar(x + w, dv_aucs_pct, width=w, label="Unseen DeepVoice AUC (x100)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=8)

    ax.set_ylim(0, 112)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Score (% / AUC x100)")
    ax.set_title("3-Method Comparison Across Audio Representations")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "model_comparison_bars.png"), dpi=200)
    plt.close(fig)

    # ROC curves on Held-Out Test set
    fig, ax = plt.subplots(figsize=(6.0, 5.0), dpi=200)
    for name, fpr, tpr, auc_val in roc_curves:
        ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC={auc_val:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", lw=1, label="Random (AUC=0.5000)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Held-Out Test ROC Curves")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "roc_curves_test.png"), dpi=200)
    plt.close(fig)

    print(comp_df.to_string(index=False))
    print(f"\nSaved comparison files to: {OUT_DIR}")


if __name__ == "__main__":
    main()