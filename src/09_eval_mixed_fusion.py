import importlib.util
import os
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from torch.utils.data import DataLoader

BASE_DIR = r"C:\Users\Admin\Desktop\DL_Final"
SPLITS_DIR = os.path.join(BASE_DIR, "splits")
RES_DIR = os.path.join(BASE_DIR, "results")
OUT_DIR = os.path.join(RES_DIR, "fusion_mixed_ablation")
SEED = 42


def load_module_from_path(mod_name, file_path):
    spec = importlib.util.spec_from_file_location(mod_name, file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def safe_logit(p, eps=1e-6):
    p_clip = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p_clip / (1.0 - p_clip))


def compute_eer_and_th(y_true, y_prob):
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    eer = float((fpr[idx] + fnr[idx]) / 2.0)
    return eer, float(thresholds[idx])


def find_best_f1_threshold(y_true, y_prob):
    best_th, best_f1 = 0.5, -1.0
    for th in np.linspace(0.05, 0.95, 181):
        score = f1_score(y_true, (y_prob >= th).astype(int), zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_th = float(th)
    return best_th


def unsupervised_gmm_threshold(scores):
    s = np.asarray(scores, dtype=np.float64).reshape(-1, 1)
    gmm = GaussianMixture(n_components=2, covariance_type="full", random_state=SEED, n_init=10)
    gmm.fit(s)
    means = gmm.means_.ravel()
    low_idx, high_idx = int(np.argmin(means)), int(np.argmax(means))
    grid = np.linspace(means[low_idx], means[high_idx], 2000).reshape(-1, 1)
    post_high = gmm.predict_proba(grid)[:, high_idx]
    idx = int(np.argmin(np.abs(post_high - 0.5)))
    return float(grid[idx, 0])


def fit_platt(val_probs, y_val):
    lr = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
    lr.fit(safe_logit(val_probs).reshape(-1, 1), y_val)
    return lr


def apply_platt(cal, probs):
    return cal.predict_proba(safe_logit(probs).reshape(-1, 1))[:, 1]


def fit_stack(P_val_sub, y_val, P_test_sub, P_dv_sub):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    X_val = safe_logit(P_val_sub)
    X_test = safe_logit(P_test_sub)
    X_dv = safe_logit(P_dv_sub)

    meta = LogisticRegression(C=0.5, max_iter=1000, random_state=SEED)
    oof = cross_val_predict(meta, X_val, y_val, cv=cv, method="predict_proba")[:, 1]
    th = find_best_f1_threshold(y_val, oof)
    meta.fit(X_val, y_val)
    p_test = meta.predict_proba(X_test)[:, 1]
    p_dv = meta.predict_proba(X_dv)[:, 1]
    return meta, th, p_test, p_dv


def eval_scores(y_true, probs, th):
    preds = (probs >= th).astype(int)
    real_m = y_true == 0
    fake_m = y_true == 1
    auc = float(roc_auc_score(y_true, probs)) if len(np.unique(y_true)) == 2 else float("nan")
    eer, _ = compute_eer_and_th(y_true, probs) if len(np.unique(y_true)) == 2 else (float("nan"), 0.5)
    return {
        "acc": float(accuracy_score(y_true, preds) * 100.0),
        "auc": auc,
        "eer": float(eer * 100.0),
        "real_pct": float((preds[real_m] == 0).mean() * 100.0) if np.any(real_m) else float("nan"),
        "fake_pct": float((preds[fake_m] == 1).mean() * 100.0) if np.any(fake_m) else float("nan"),
        "preds": preds,
    }


def collect_all_probs(split_csv, tag, mod_mfcc, mod_cnn, mod_raw, m1, m2_rb, m3_og, m3_rb, device, use_amp):
    df = pd.read_csv(split_csv)
    X1, y, _ = mod_mfcc.extract_features_df(df, f"m1_{tag}")
    p1 = m1["model"].predict_proba(m1["scaler"].transform(X1))[:, 1]

    ds2 = mod_cnn.SpectrogramDataset(split_csv, augment=False)
    ld2 = DataLoader(ds2, batch_size=64, shuffle=False, num_workers=0, pin_memory=use_amp)
    p2_rb = mod_cnn.predict_probs(m2_rb, ld2, device, use_amp)

    ds3 = mod_raw.RawWaveDataset(split_csv, augment=False)
    ld3 = DataLoader(ds3, batch_size=64, shuffle=False, num_workers=0, pin_memory=use_amp)
    p3_og = mod_raw.predict_probs(m3_og, ld3, device, use_amp)
    p3_rb = mod_raw.predict_probs(m3_rb, ld3, device, use_amp)

    sources = ds2.df["source"].to_numpy(dtype=str)
    # Columns: [0: M1, 1: M2-RB, 2: M3-OG, 3: M3-RB]
    return y, sources, np.column_stack([p1, p2_rb, p3_og, p3_rb])


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"Running Mixed Fusion Ablation on: {device}")

    mod_mfcc = load_module_from_path("mod_mfcc", os.path.join(BASE_DIR, "src", "02_train_mfcc.py"))
    mod_cnn = load_module_from_path("mod_cnn", os.path.join(BASE_DIR, "src", "03_train_cnn.py"))
    mod_raw = load_module_from_path("mod_raw", os.path.join(BASE_DIR, "src", "04_train_rawnet.py"))

    m1_bundle = joblib.load(os.path.join(RES_DIR, "method1_mfcc", "model.joblib"))

    m2_rb = mod_cnn.SmallCNN2D().to(device)
    ckpt2 = torch.load(os.path.join(RES_DIR, "method2_cnn2d_rawboost", "model.pt"), map_location=device, weights_only=True)
    m2_rb.load_state_dict(ckpt2["model_state"])

    m3_og = mod_raw.RawNetLite().to(device)
    ckpt3_og = torch.load(os.path.join(RES_DIR, "method3_rawnet", "model.pt"), map_location=device, weights_only=True)
    m3_og.load_state_dict(ckpt3_og["model_state"])

    m3_rb = mod_raw.RawNetLite().to(device)
    ckpt3_rb = torch.load(os.path.join(RES_DIR, "method3_rawnet_rawboost", "model.pt"), map_location=device, weights_only=True)
    m3_rb.load_state_dict(ckpt3_rb["model_state"])

    val_csv = os.path.join(SPLITS_DIR, "val.csv")
    test_csv = os.path.join(SPLITS_DIR, "test.csv")
    dv_csv = os.path.join(SPLITS_DIR, "deepvoice_unseen.csv")

    print("Collecting probabilities on val, test, and unseen deep_voice...")
    y_val, _, P_val = collect_all_probs(val_csv, "val", mod_mfcc, mod_cnn, mod_raw, m1_bundle, m2_rb, m3_og, m3_rb, device, use_amp)
    y_test, src_test, P_test = collect_all_probs(test_csv, "test", mod_mfcc, mod_cnn, mod_raw, m1_bundle, m2_rb, m3_og, m3_rb, device, use_amp)
    y_dv, _, P_dv = collect_all_probs(dv_csv, "dv", mod_mfcc, mod_cnn, mod_raw, m1_bundle, m2_rb, m3_og, m3_rb, device, use_amp)

    # Platt calibration per model
    platt_cals = [fit_platt(P_val[:, i], y_val) for i in range(4)]
    P_val_pl = np.column_stack([apply_platt(platt_cals[i], P_val[:, i]) for i in range(4)])
    P_test_pl = np.column_stack([apply_platt(platt_cals[i], P_test[:, i]) for i in range(4)])
    P_dv_pl = np.column_stack([apply_platt(platt_cals[i], P_dv[:, i]) for i in range(4)])

    # Mixed Stacks: [M2-RB, M3-OG] and [M1, M2-RB, M3-OG]
    meta_mix_dl, th_mix_dl, p_te_mix_dl, p_dv_mix_dl = fit_stack(P_val[:, [1, 2]], y_val, P_test[:, [1, 2]], P_dv[:, [1, 2]])
    meta_mix_all, th_mix_all, p_te_mix_all, p_dv_mix_all = fit_stack(P_val[:, [0, 1, 2]], y_val, P_test[:, [0, 1, 2]], P_dv[:, [0, 1, 2]])

    # Mixed Platt Averages
    th_avg_mix_dl = find_best_f1_threshold(y_val, np.mean(P_val_pl[:, [1, 2]], axis=1))
    p_te_avg_mix_dl = np.mean(P_test_pl[:, [1, 2]], axis=1)
    p_dv_avg_mix_dl = np.mean(P_dv_pl[:, [1, 2]], axis=1)

    th_avg_mix_all = find_best_f1_threshold(y_val, np.mean(P_val_pl[:, [0, 1, 2]], axis=1))
    p_te_avg_mix_all = np.mean(P_test_pl[:, [0, 1, 2]], axis=1)
    p_dv_avg_mix_all = np.mean(P_dv_pl[:, [0, 1, 2]], axis=1)

    # Reference Pure-RawBoost Stacks: [M2-RB, M3-RB] and [M1, M2-RB, M3-RB]
    meta_rb_dl, th_rb_dl, p_te_rb_dl, p_dv_rb_dl = fit_stack(P_val[:, [1, 3]], y_val, P_test[:, [1, 3]], P_dv[:, [1, 3]])
    meta_rb_all, th_rb_all, p_te_rb_all, p_dv_rb_all = fit_stack(P_val[:, [0, 1, 3]], y_val, P_test[:, [0, 1, 3]], P_dv[:, [0, 1, 3]])

    systems = [
        ("Avg (M2-RB + M3-OG) [Platt]", th_avg_mix_dl, p_te_avg_mix_dl, p_dv_avg_mix_dl),
        ("Avg (M1 + M2-RB + M3-OG) [Platt]", th_avg_mix_all, p_te_avg_mix_all, p_dv_avg_mix_all),
        ("Stacked (M2-RB + M3-OG)", th_mix_dl, p_te_mix_dl, p_dv_mix_dl),
        ("Stacked (M1 + M2-RB + M3-OG)", th_mix_all, p_te_mix_all, p_dv_mix_all),
        ("Stacked (M2-RB + M3-RB) [Ref]", th_rb_dl, p_te_rb_dl, p_dv_rb_dl),
        ("Stacked (M1 + M2-RB + M3-RB) [Ref]", th_rb_all, p_te_rb_all, p_dv_rb_all),
    ]

    rows = []
    for name, fixed_th, p_te, p_dv in systems:
        m_te = eval_scores(y_test, p_te, fixed_th)
        m_dv_fixed = eval_scores(y_dv, p_dv, fixed_th)

        th_gmm_logit = unsupervised_gmm_threshold(safe_logit(p_dv))
        th_gmm = float(1.0 / (1.0 + np.exp(-th_gmm_logit)))
        m_dv_gmm = eval_scores(y_dv, p_dv, th_gmm)

        # Per-source test accuracies
        preds_te = m_te["preds"]
        itw_acc = accuracy_score(y_test[src_test == "in_the_wild"], preds_te[src_test == "in_the_wild"]) * 100.0
        ad_acc = accuracy_score(y_test[src_test == "adarsh_deepfake"], preds_te[src_test == "adarsh_deepfake"]) * 100.0
        el_acc = accuracy_score(y_test[src_test == "elevenlabs_respeech"], preds_te[src_test == "elevenlabs_respeech"]) * 100.0

        rows.append({
            "System": name,
            "Val_Th": round(fixed_th, 3),
            "Test_Acc%": round(m_te["acc"], 2),
            "Test_AUC": round(m_te["auc"], 4),
            "Test_EER%": round(m_te["eer"], 2),
            "ITW%": round(itw_acc, 1),
            "Adarsh%": round(ad_acc, 1),
            "11Labs%": round(el_acc, 1),
            "DV_AUC": round(m_dv_fixed["auc"], 4),
            "DV_EER%": round(m_dv_fixed["eer"], 2),
            "DV_Fixed%": round(m_dv_fixed["acc"], 2),
            "DV_GMM%": round(m_dv_gmm["acc"], 2),
            "DV_GMM_R/F%": f"{m_dv_gmm['real_pct']:.0f}/{m_dv_gmm['fake_pct']:.0f}",
        })

    res_df = pd.DataFrame(rows)
    res_df.to_csv(os.path.join(OUT_DIR, "mixed_fusion_comparison.csv"), index=False)

    joblib.dump({
        "meta_mix_dl": meta_mix_dl,
        "th_mix_dl": th_mix_dl,
        "meta_mix_all": meta_mix_all,
        "th_mix_all": th_mix_all,
    }, os.path.join(OUT_DIR, "stacked_mixed.joblib"))

    w_mix_dl = [round(float(w), 3) for w in meta_mix_dl.coef_.ravel()]
    w_mix_all = [round(float(w), 3) for w in meta_mix_all.coef_.ravel()]
    summary = (
        "=== MIXED FUSION ABLATION (M2-RB + M3-OG vs. PURE RAWBOOST) ===\n"
        f"Stacked (M2-RB + M3-OG)      weights (M2-RB, M3-OG)     : {w_mix_dl}\n"
        f"Stacked (M1 + M2-RB + M3-OG) weights (M1, M2-RB, M3-OG) : {w_mix_all}\n\n"
        + res_df.to_string(index=False)
    )
    with open(os.path.join(OUT_DIR, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(summary + "\n")

    print("\n" + summary)
    print(f"\nSaved to: {OUT_DIR}")


if __name__ == "__main__":
    main()