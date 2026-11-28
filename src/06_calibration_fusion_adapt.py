import importlib.util
import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from torch.utils.data import DataLoader

BASE_DIR = r"C:\Users\Admin\Desktop\DL_Final"
SPLITS_DIR = os.path.join(BASE_DIR, "splits")
RES_DIR = os.path.join(BASE_DIR, "results")
OUT_DIR = os.path.join(RES_DIR, "fusion_adaptation")
SEED = 42


def load_module_from_path(mod_name, file_path):
    """Import a Python script directly from its file path."""
    spec = importlib.util.spec_from_file_location(mod_name, file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def safe_logit(p, eps=1e-6):
    """Convert probabilities to clipped log-odds for stable Platt scaling."""
    p_clip = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p_clip / (1.0 - p_clip))


def compute_eer_and_th(y_true, y_prob):
    """Compute Equal Error Rate and its corresponding threshold."""
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    eer = float((fpr[idx] + fnr[idx]) / 2.0)
    return eer, float(thresholds[idx])


def find_best_f1_threshold(y_true, y_prob):
    """Find threshold maximizing F1 score on validation data."""
    best_th, best_f1 = 0.5, -1.0
    for th in np.linspace(0.05, 0.95, 181):
        score = f1_score(y_true, (y_prob >= th).astype(int), zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_th = float(th)
    return best_th


def unsupervised_gmm_threshold(scores):
    """Fit a 2-component 1D GMM on unlabeled scores and return the decision boundary."""
    s = np.asarray(scores, dtype=np.float64).reshape(-1, 1)
    gmm = GaussianMixture(n_components=2, covariance_type="full", random_state=SEED, n_init=5)
    gmm.fit(s)
    means = gmm.means_.ravel()
    low_idx, high_idx = int(np.argmin(means)), int(np.argmax(means))
    grid = np.linspace(means[low_idx], means[high_idx], 2000).reshape(-1, 1)
    post_high = gmm.predict_proba(grid)[:, high_idx]
    idx = int(np.argmin(np.abs(post_high - 0.5)))
    return float(grid[idx, 0])


def unsupervised_otsu_threshold(scores):
    """Compute 1D Otsu threshold maximizing between-class variance on unlabeled scores."""
    s = np.asarray(scores, dtype=np.float64)
    lo, hi = float(np.min(s)), float(np.max(s))
    if hi - lo < 1e-8:
        return 0.5
    best_th, best_var = 0.5 * (lo + hi), -1.0
    for th in np.linspace(lo + 1e-4, hi - 1e-4, 250):
        c0 = s[s < th]
        c1 = s[s >= th]
        if len(c0) == 0 or len(c1) == 0:
            continue
        w0 = len(c0) / len(s)
        w1 = 1.0 - w0
        var = w0 * w1 * (np.mean(c0) - np.mean(c1)) ** 2
        if var > best_var:
            best_var = var
            best_th = float(th)
    return best_th


def eval_scores(y_true, probs, th):
    """Compute accuracy, F1, AUC, EER, real catch rate, and fake catch rate."""
    preds = (probs >= th).astype(int)
    real_m = y_true == 0
    fake_m = y_true == 1
    auc = float(roc_auc_score(y_true, probs)) if len(np.unique(y_true)) == 2 else float("nan")
    eer, _ = compute_eer_and_th(y_true, probs) if len(np.unique(y_true)) == 2 else (float("nan"), 0.5)
    return {
        "th": float(th),
        "acc": float(accuracy_score(y_true, preds) * 100.0),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "auc": auc,
        "eer": float(eer * 100.0),
        "real_pct": float((preds[real_m] == 0).mean() * 100.0) if np.any(real_m) else float("nan"),
        "fake_pct": float((preds[fake_m] == 1).mean() * 100.0) if np.any(fake_m) else float("nan"),
    }


def collect_base_probs(split_csv, tag, mod_mfcc, mod_cnn, mod_raw, m1, m2, m3, device, use_amp):
    """Run M1, M2, and M3 inference on a split CSV and return labels + probability matrix."""
    df = pd.read_csv(split_csv)
    X1, y, _ = mod_mfcc.extract_features_df(df, f"m1_{tag}")
    p1 = m1["model"].predict_proba(m1["scaler"].transform(X1))[:, 1]

    ds2 = mod_cnn.SpectrogramDataset(split_csv, augment=False)
    ld2 = DataLoader(ds2, batch_size=64, shuffle=False, num_workers=0, pin_memory=use_amp)
    p2 = mod_cnn.predict_probs(m2, ld2, device, use_amp)

    ds3 = mod_raw.RawWaveDataset(split_csv, augment=False)
    ld3 = DataLoader(ds3, batch_size=64, shuffle=False, num_workers=0, pin_memory=use_amp)
    p3 = mod_raw.predict_probs(m3, ld3, device, use_amp)

    return y, np.column_stack([p1, p2, p3])


def fit_platt_calibrator(val_probs, y_val):
    """Fit 1D Platt scaling (logistic regression on log-odds) on validation scores."""
    lr = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
    lr.fit(safe_logit(val_probs).reshape(-1, 1), y_val)
    return lr


def apply_platt(cal, probs):
    """Apply fitted Platt calibrator to raw probabilities."""
    return cal.predict_proba(safe_logit(probs).reshape(-1, 1))[:, 1]


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"Running Step 1 (Calibration + Stacking + Unsupervised Adaptation) on: {device}")

    mod_mfcc = load_module_from_path("mod_mfcc", os.path.join(BASE_DIR, "src", "02_train_mfcc.py"))
    mod_cnn = load_module_from_path("mod_cnn", os.path.join(BASE_DIR, "src", "03_train_cnn.py"))
    mod_raw = load_module_from_path("mod_raw", os.path.join(BASE_DIR, "src", "04_train_rawnet.py"))

    # Load saved base models
    m1_bundle = joblib.load(os.path.join(RES_DIR, "method1_mfcc", "model.joblib"))
    th1 = float(m1_bundle["threshold"])

    ckpt2 = torch.load(os.path.join(RES_DIR, "method2_cnn2d", "model.pt"), map_location=device, weights_only=True)
    m2 = mod_cnn.SmallCNN2D().to(device)
    m2.load_state_dict(ckpt2["model_state"])
    th2 = float(ckpt2["threshold"])

    ckpt3 = torch.load(os.path.join(RES_DIR, "method3_rawnet", "model.pt"), map_location=device, weights_only=True)
    m3 = mod_raw.RawNetLite().to(device)
    m3.load_state_dict(ckpt3["model_state"])
    th3 = float(ckpt3["threshold"])

    val_csv = os.path.join(SPLITS_DIR, "val.csv")
    test_csv = os.path.join(SPLITS_DIR, "test.csv")
    dv_csv = os.path.join(SPLITS_DIR, "deepvoice_unseen.csv")

    print("Collecting base model probabilities on val, test, and unseen deep_voice...")
    y_val, P_val = collect_base_probs(val_csv, "val", mod_mfcc, mod_cnn, mod_raw, m1_bundle, m2, m3, device, use_amp)
    y_test, P_test = collect_base_probs(test_csv, "test", mod_mfcc, mod_cnn, mod_raw, m1_bundle, m2, m3, device, use_amp)
    y_dv, P_dv = collect_base_probs(dv_csv, "dv", mod_mfcc, mod_cnn, mod_raw, m1_bundle, m2, m3, device, use_amp)

    # 1. Per-model Platt & Isotonic calibration fitted strictly on val
    platt_cals = [fit_platt_calibrator(P_val[:, i], y_val) for i in range(3)]
    P_val_platt = np.column_stack([apply_platt(platt_cals[i], P_val[:, i]) for i in range(3)])
    P_test_platt = np.column_stack([apply_platt(platt_cals[i], P_test[:, i]) for i in range(3)])
    P_dv_platt = np.column_stack([apply_platt(platt_cals[i], P_dv[:, i]) for i in range(3)])

    iso_cals = [IsotonicRegression(out_of_bounds="clip").fit(P_val[:, i], y_val) for i in range(3)]
    P_val_iso = np.column_stack([iso_cals[i].transform(P_val[:, i]) for i in range(3)])
    P_test_iso = np.column_stack([iso_cals[i].transform(P_test[:, i]) for i in range(3)])
    P_dv_iso = np.column_stack([iso_cals[i].transform(P_dv[:, i]) for i in range(3)])

    # 2. Ensembles & Stacked Generalization (fitted strictly on val)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    # Stacked LogReg on raw logits (M1, M2, M3)
    X_val_stack = safe_logit(P_val)
    X_test_stack = safe_logit(P_test)
    X_dv_stack = safe_logit(P_dv)

    meta_all = LogisticRegression(C=0.5, max_iter=1000, random_state=SEED)
    oof_stack_all = cross_val_predict(meta_all, X_val_stack, y_val, cv=cv, method="predict_proba")[:, 1]
    th_stack_all = find_best_f1_threshold(y_val, oof_stack_all)
    meta_all.fit(X_val_stack, y_val)
    p_test_stack_all = meta_all.predict_proba(X_test_stack)[:, 1]
    p_dv_stack_all = meta_all.predict_proba(X_dv_stack)[:, 1]

    # Stacked LogReg on DL models only (M2 + M3)
    meta_dl = LogisticRegression(C=0.5, max_iter=1000, random_state=SEED)
    oof_stack_dl = cross_val_predict(meta_dl, X_val_stack[:, 1:], y_val, cv=cv, method="predict_proba")[:, 1]
    th_stack_dl = find_best_f1_threshold(y_val, oof_stack_dl)
    meta_dl.fit(X_val_stack[:, 1:], y_val)
    p_test_stack_dl = meta_dl.predict_proba(X_test_stack[:, 1:])[:, 1]
    p_dv_stack_dl = meta_dl.predict_proba(X_dv_stack[:, 1:])[:, 1]

    # Calibrated averages
    p_val_avg_platt = np.mean(P_val_platt, axis=1)
    th_avg_platt = find_best_f1_threshold(y_val, p_val_avg_platt)
    p_test_avg_platt = np.mean(P_test_platt, axis=1)
    p_dv_avg_platt = np.mean(P_dv_platt, axis=1)

    p_val_dl_platt = np.mean(P_val_platt[:, 1:], axis=1)
    th_dl_platt = find_best_f1_threshold(y_val, p_val_dl_platt)
    p_test_dl_platt = np.mean(P_test_platt[:, 1:], axis=1)
    p_dv_dl_platt = np.mean(P_dv_platt[:, 1:], axis=1)

    p_val_dl_iso = np.mean(P_val_iso[:, 1:], axis=1)
    th_dl_iso = find_best_f1_threshold(y_val, p_val_dl_iso)
    p_test_dl_iso = np.mean(P_test_iso[:, 1:], axis=1)
    p_dv_dl_iso = np.mean(P_dv_iso[:, 1:], axis=1)

    # Collect all systems to evaluate
    systems = [
        ("M1: MFCC + LogReg (Raw)", th1, P_test[:, 0], P_dv[:, 0]),
        ("M2: SmallCNN2D (Raw)", th2, P_test[:, 1], P_dv[:, 1]),
        ("M3: RawNet-Lite (Raw)", th3, P_test[:, 2], P_dv[:, 2]),
        ("M2: SmallCNN2D (Platt Cal)", find_best_f1_threshold(y_val, P_val_platt[:, 1]), P_test_platt[:, 1], P_dv_platt[:, 1]),
        ("Avg All 3 (Platt Cal)", th_avg_platt, p_test_avg_platt, p_dv_avg_platt),
        ("Avg M2+M3 (Platt Cal)", th_dl_platt, p_test_dl_platt, p_dv_dl_platt),
        ("Avg M2+M3 (Isotonic Cal)", th_dl_iso, p_test_dl_iso, p_dv_dl_iso),
        ("Stacked LogReg (M1+M2+M3)", th_stack_all, p_test_stack_all, p_dv_stack_all),
        ("Stacked LogReg (M2+M3)", th_stack_dl, p_test_stack_dl, p_dv_stack_dl),
    ]

    rows = []
    for name, fixed_th, p_te, p_dv in systems:
        m_te = eval_scores(y_test, p_te, fixed_th)
        m_dv_fixed = eval_scores(y_dv, p_dv, fixed_th)

        # Unsupervised threshold adaptation on unlabeled deep_voice scores (in logit space for GMM, prob space for Otsu)
        th_gmm_logit = unsupervised_gmm_threshold(safe_logit(p_dv))
        th_gmm = float(1.0 / (1.0 + np.exp(-th_gmm_logit)))
        m_dv_gmm = eval_scores(y_dv, p_dv, th_gmm)

        th_otsu = unsupervised_otsu_threshold(p_dv)
        m_dv_otsu = eval_scores(y_dv, p_dv, th_otsu)

        # Oracle EER ceiling (reference only — uses labels, NOT unsupervised)
        _, th_oracle = compute_eer_and_th(y_dv, p_dv)
        m_dv_oracle = eval_scores(y_dv, p_dv, th_oracle)

        rows.append({
            "System": name,
            "Val_Th": round(fixed_th, 3),
            "Test_Acc%": round(m_te["acc"], 2),
            "Test_AUC": round(m_te["auc"], 4),
            "Test_EER%": round(m_te["eer"], 2),
            "DV_AUC": round(m_dv_fixed["auc"], 4),
            "DV_Fixed_Acc%": round(m_dv_fixed["acc"], 2),
            "DV_GMM_Th": round(th_gmm, 3),
            "DV_GMM_Acc%": round(m_dv_gmm["acc"], 2),
            "DV_GMM_R/F%": f"{m_dv_gmm['real_pct']:.0f}/{m_dv_gmm['fake_pct']:.0f}",
            "DV_Otsu_Th": round(th_otsu, 3),
            "DV_Otsu_Acc%": round(m_dv_otsu["acc"], 2),
            "DV_Otsu_R/F%": f"{m_dv_otsu['real_pct']:.0f}/{m_dv_otsu['fake_pct']:.0f}",
            "DV_OracleEER_Acc%": round(m_dv_oracle["acc"], 2),
        })

    res_df = pd.DataFrame(rows)
    res_df.to_csv(os.path.join(OUT_DIR, "fusion_comparison.csv"), index=False)

    # Save stacking/calibration bundle for optional use in Streamlit
    joblib.dump({
        "platt_cals": platt_cals,
        "meta_all": meta_all,
        "th_stack_all": th_stack_all,
        "meta_dl": meta_dl,
        "th_stack_dl": th_stack_dl,
        "meta_all_weights": meta_all.coef_.ravel().tolist(),
        "meta_dl_weights": meta_dl.coef_.ravel().tolist(),
    }, os.path.join(OUT_DIR, "stacked_fusion.joblib"))

    # Plot DeepVoice score distribution for M2 (highest AUC) and Stacked (M2+M3)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=200)
    plot_items = [
        (axes[0], "Method 2: SmallCNN2D (Raw)", P_dv[:, 1], th2),
        (axes[1], "Stacked LogReg (M2 + M3)", p_dv_stack_dl, th_stack_dl),
    ]
    for ax, title, scores, f_th in plot_items:
        g_th = float(1.0 / (1.0 + np.exp(-unsupervised_gmm_threshold(safe_logit(scores)))))
        o_th = unsupervised_otsu_threshold(scores)
        ax.hist(scores[y_dv == 0], bins=15, range=(0, 1), alpha=0.65, label="Real (n=8)", color="#2563EB")
        ax.hist(scores[y_dv == 1], bins=15, range=(0, 1), alpha=0.55, label="Fake (n=56)", color="#DC2626")
        ax.axvline(f_th, color="black", linestyle="--", lw=1.8, label=f"Fixed Val Th ({f_th:.2f})")
        ax.axvline(g_th, color="#059669", linestyle="-", lw=2.0, label=f"Unsup GMM Th ({g_th:.2f})")
        ax.axvline(o_th, color="#D97706", linestyle=":", lw=2.0, label=f"Unsup Otsu Th ({o_th:.2f})")
        ax.set_title(f"{title} | AUC={roc_auc_score(y_dv, scores):.4f}")
        ax.set_xlabel("Predicted Fake Probability")
        ax.set_ylabel("Clip Count")
        ax.legend(fontsize=7.5)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "deepvoice_score_distributions.png"), dpi=200)
    plt.close(fig)

    summary_text = (
        "=== STEP 1: CALIBRATION, STACKING & UNSUPERVISED THRESHOLD ADAPTATION ===\n"
        f"Stacked (M1+M2+M3) LogReg weights (M1, M2, M3): {[round(w, 3) for w in meta_all.coef_.ravel()]}\n"
        f"Stacked (M2+M3)    LogReg weights (M2, M3)    : {[round(w, 3) for w in meta_dl.coef_.ravel()]}\n\n"
        + res_df.to_string(index=False)
        + "\n\nNote: DV_GMM and DV_Otsu thresholds use ONLY unlabeled deep_voice scores (zero labels)."
        + "\n      DV_OracleEER_Acc% is a labeled upper-bound reference only."
    )
    with open(os.path.join(OUT_DIR, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(summary_text + "\n")

    print("\n" + summary_text)
    print(f"\nSaved all outputs to: {OUT_DIR}")


if __name__ == "__main__":
    main()