import os
import time
import joblib
import librosa
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

SR = 16000
N_MFCC = 20
SPLITS_DIR = r"C:\Users\Admin\Desktop\DL_Final\splits"
OUT_DIR = r"C:\Users\Admin\Desktop\DL_Final\results\method1_mfcc"


def compute_eer(y_true, y_prob):
    """Compute Equal Error Rate (lower is better; 0.50 is random guessing)."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[idx] + fnr[idx]) / 2.0)


def extract_mfcc_40(audio_path, sr=SR, n_mfcc=N_MFCC):
    """Load audio at 16 kHz mono and return 40 numbers: mean & std of 20 MFCCs."""
    try:
        y, _ = librosa.load(audio_path, sr=sr, mono=True)
        if y is None or len(y) == 0:
            return np.zeros(n_mfcc * 2, dtype=np.float32)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
        mu = np.mean(mfcc, axis=1)
        sd = np.std(mfcc, axis=1)
        feat = np.concatenate([mu, sd]).astype(np.float32)
        return np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)
    except Exception as exc:
        print(f"[WARN] Failed on {audio_path}: {exc}")
        return np.zeros(n_mfcc * 2, dtype=np.float32)


def extract_features_df(df, name):
    """Extract the 40-D MFCC feature matrix for every row in a split DataFrame."""
    t0 = time.time()
    feats = []
    valid_mask = []
    total = len(df)
    for i, row in df.iterrows():
        p = row["path"]
        exists = os.path.exists(p)
        valid_mask.append(exists)
        if exists:
            feats.append(extract_mfcc_40(p))
        else:
            feats.append(np.zeros(N_MFCC * 2, dtype=np.float32))
        if (len(feats)) % 2500 == 0 or len(feats) == total:
            print(f"  [{name}] {len(feats)}/{total} ({time.time() - t0:.1f}s)")
    X = np.vstack(feats)
    y = df["label"].to_numpy(dtype=int)
    sources = df["source"].to_numpy(dtype=str)
    mask = np.array(valid_mask, dtype=bool)
    if not np.all(mask):
        print(f"  [WARN] {name}: skipped {(~mask).sum()} missing files.")
    return X[mask], y[mask], sources[mask]


def find_best_threshold(y_true, y_prob):
    """Pick the probability cutoff on validation data that maximizes F1 score."""
    best_th = 0.5
    best_f1 = -1.0
    for th in np.linspace(0.15, 0.85, 141):
        preds = (y_prob >= th).astype(int)
        score = f1_score(y_true, preds, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_th = float(th)
    return best_th


def evaluate_split(clf, scaler, X, y, sources, th, split_label):
    """Compute overall and per-source metrics at the calibrated threshold."""
    probs = clf.predict_proba(scaler.transform(X))[:, 1]
    preds = (probs >= th).astype(int)

    acc = accuracy_score(y, preds)
    f1 = f1_score(y, preds, zero_division=0)
    auc = roc_auc_score(y, probs) if len(np.unique(y)) == 2 else float("nan")
    eer = compute_eer(y, probs) if len(np.unique(y)) == 2 else float("nan")

    real_mask = y == 0
    fake_mask = y == 1
    real_caught = float((preds[real_mask] == 0).mean() * 100.0) if np.any(real_mask) else float("nan")
    fake_caught = float((preds[fake_mask] == 1).mean() * 100.0) if np.any(fake_mask) else float("nan")

    lines = [
        f"--- {split_label} (n={len(y)}) ---",
        f"Accuracy: {acc * 100:.2f}% | F1: {f1:.4f} | AUC: {auc:.4f} | EER: {eer * 100:.2f}%",
        f"Real caught: {real_caught:.1f}% | Fake caught: {fake_caught:.1f}%",
    ]
    for src in sorted(np.unique(sources)):
        m = sources == src
        s_acc = accuracy_score(y[m], preds[m]) * 100.0
        s_f1 = f1_score(y[m], preds[m], zero_division=0)
        lines.append(f"  Source [{src}]: n={int(m.sum())} | Acc={s_acc:.1f}% | F1={s_f1:.3f}")
    return "\n".join(lines), probs, preds


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    train_df = pd.read_csv(os.path.join(SPLITS_DIR, "train.csv"))
    val_df = pd.read_csv(os.path.join(SPLITS_DIR, "val.csv"))
    test_df = pd.read_csv(os.path.join(SPLITS_DIR, "test.csv"))

    print("Extracting 40-D MFCC features (16 kHz)...")
    X_tr, y_tr, src_tr = extract_features_df(train_df, "train")
    X_va, y_va, src_va = extract_features_df(val_df, "val")
    X_te, y_te, src_te = extract_features_df(test_df, "test")

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_va_s = scaler.transform(X_va)

    print("Training Method 1 (MFCC + Logistic Regression)...")
    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_tr_s, y_tr)

    val_probs = clf.predict_proba(X_va_s)[:, 1]
    best_th = find_best_threshold(y_va, val_probs)
    print(f"Calibrated threshold on val: {best_th:.4f}")

    val_report, _, _ = evaluate_split(clf, scaler, X_va, y_va, src_va, best_th, "VALIDATION")
    test_report, te_probs, te_preds = evaluate_split(clf, scaler, X_te, y_te, src_te, best_th, "HELD-OUT TEST")

    unseen_report = "--- UNSEEN DEEP-VOICE: not found ---"
    dv_path = os.path.join(SPLITS_DIR, "deepvoice_unseen.csv")
    if os.path.exists(dv_path):
        dv_df = pd.read_csv(dv_path)
        if len(dv_df) > 0:
            X_dv, y_dv, src_dv = extract_features_df(dv_df, "deepvoice_unseen")
            unseen_report, _, _ = evaluate_split(clf, scaler, X_dv, y_dv, src_dv, best_th, "UNSEEN DEEP-VOICE")

    full_summary = "\n".join([
        "=== METHOD 1: MFCC (40-D) + LOGISTIC REGRESSION ===",
        f"Sampling rate: {SR} Hz | Features: 20 MFCC means + 20 MFCC stds",
        f"Calibrated threshold: {best_th:.4f}",
        "",
        val_report,
        "",
        test_report,
        "",
        unseen_report,
    ])

    summary_path = os.path.join(OUT_DIR, "summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(full_summary + "\n")

    # Save 2x2 confusion matrix for held-out test set
    cm = confusion_matrix(y_te, te_preds, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5.5, 4.5), dpi=200)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Real (0)", "Fake (1)"])
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Method 1 (MFCC + LogReg) Test | Acc={accuracy_score(y_te, te_preds)*100:.1f}%")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "confusion_matrix.png"), dpi=200)
    plt.close(fig)

    # Save predictions and model bundle
    pd.DataFrame({"source": src_te, "y_true": y_te, "prob_fake": te_probs, "y_pred": te_preds}).to_csv(
        os.path.join(OUT_DIR, "test_predictions.csv"), index=False
    )
    joblib.dump({"scaler": scaler, "model": clf, "threshold": best_th, "sr": SR, "n_mfcc": N_MFCC}, os.path.join(OUT_DIR, "model.joblib"))

    print("\n" + full_summary)
    print(f"\nSaved outputs to: {OUT_DIR}")


if __name__ == "__main__":
    main()