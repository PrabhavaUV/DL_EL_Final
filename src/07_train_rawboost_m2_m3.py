import argparse
import importlib.util
import os
import time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score, roc_auc_score, roc_curve
from torch.utils.data import DataLoader, Dataset

from rawboost_aug import apply_rawboost_mulaw

SEED = 42
SR = 16000
DURATION = 3.0
NUM_SAMPLES = int(SR * DURATION)

BASE_DIR = r"C:\Users\Admin\Desktop\DL_Final"
SPLITS_DIR = os.path.join(BASE_DIR, "splits")
RES_DIR = os.path.join(BASE_DIR, "results")


def seed_everything(seed=SEED):
    """Fix random seeds across NumPy and PyTorch."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_module(name, path):
    """Import a training script by path to reuse exact model definitions."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class RawBoostSpectrogramDataset(Dataset):
    """3s log-mel spectrogram dataset with RawBoost + mu-law + SpecAugment."""

    def __init__(self, csv_path, mod_cnn, augment=False):
        df = pd.read_csv(csv_path)
        self.df = df[df["path"].apply(lambda p: os.path.exists(str(p)))].reset_index(drop=True)
        self.mod_cnn = mod_cnn
        self.augment = augment

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        y = self.mod_cnn.load_fixed_wave(str(row["path"]), random_crop=self.augment)
        if self.augment:
            y = apply_rawboost_mulaw(y, sr=SR)
        spec = self.mod_cnn.wave_to_logmel(y)[None, :, :]
        if self.augment and hasattr(self.mod_cnn, "spec_augment"):
            spec = self.mod_cnn.spec_augment(spec)
        x = torch.from_numpy(spec).float()
        target = torch.tensor(float(row["label"]), dtype=torch.float32)
        return x, target


class RawBoostWaveDataset(Dataset):
    """3s raw 1D waveform dataset with RawBoost + mu-law augmentation."""

    def __init__(self, csv_path, mod_raw, augment=False):
        df = pd.read_csv(csv_path)
        self.df = df[df["path"].apply(lambda p: os.path.exists(str(p)))].reset_index(drop=True)
        self.mod_raw = mod_raw
        self.augment = augment

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        y = self.mod_raw.load_fixed_wave(str(row["path"]), random_crop=self.augment)
        if self.augment:
            y = apply_rawboost_mulaw(y, sr=SR)
        x = torch.from_numpy(y[None, :]).float()
        target = torch.tensor(float(row["label"]), dtype=torch.float32)
        return x, target


def train_and_eval(tag, model, criterion, lr, epochs, batch_size, train_ds, val_ds, test_ds, dv_ds, out_dir, mod_ref, device, use_amp):
    """Train a model with AMP, save best val-AUC checkpoint, and evaluate on val, test, and deep_voice."""
    os.makedirs(out_dir, exist_ok=True)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=use_amp)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0, pin_memory=use_amp)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0, pin_memory=use_amp)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n=== Training {tag} (params={n_params:,}, epochs={epochs}, lr={lr}) ===")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_auc = -1.0
    best_path = os.path.join(out_dir, "model.pt")
    history = []

    y_va = val_ds.df["label"].to_numpy(dtype=int)
    src_va = val_ds.df["source"].to_numpy(dtype=str)

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        running_loss, correct_tr, total_tr = 0.0, 0, 0

        for x, target in train_loader:
            x = x.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)

            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, target)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item()) * len(target)
            preds_tr = (torch.sigmoid(logits.detach()) >= 0.5).long()
            correct_tr += int((preds_tr == target.long()).sum().item())
            total_tr += int(len(target))

        scheduler.step()
        tr_loss = running_loss / max(1, total_tr)
        tr_acc = correct_tr / max(1, total_tr)

        va_probs = mod_ref.predict_probs(model, val_loader, device, use_amp)
        va_auc = roc_auc_score(y_va, va_probs)
        va_eer = mod_ref.compute_eer(y_va, va_probs)
        va_th = mod_ref.find_best_threshold(y_va, va_probs)
        va_acc = accuracy_score(y_va, (va_probs >= va_th).astype(int))
        dt = time.time() - t0

        history.append({"epoch": ep, "train_loss": tr_loss, "train_acc": tr_acc, "val_auc": va_auc, "val_eer": va_eer, "val_acc": va_acc, "val_th": va_th, "sec": dt})
        print(f"Ep {ep:02d}/{epochs} | loss {tr_loss:.4f} | tr_acc {tr_acc*100:.1f}% | val_AUC {va_auc:.4f} | val_EER {va_eer*100:.1f}% | val_Acc {va_acc*100:.1f}% | th {va_th:.3f} | {dt:.1f}s")

        if va_auc > best_val_auc:
            best_val_auc = va_auc
            torch.save({"model_state": model.state_dict(), "threshold": va_th, "sr": SR, "num_samples": NUM_SAMPLES, "val_auc": va_auc, "params": n_params}, best_path)

    pd.DataFrame(history).to_csv(os.path.join(out_dir, "history.csv"), index=False)

    ckpt = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state"])
    best_th = float(ckpt["threshold"])

    va_probs = mod_ref.predict_probs(model, val_loader, device, use_amp)
    val_report, _ = mod_ref.summarize_eval(y_va, src_va, va_probs, best_th, "VALIDATION")

    y_te = test_ds.df["label"].to_numpy(dtype=int)
    src_te = test_ds.df["source"].to_numpy(dtype=str)
    te_probs = mod_ref.predict_probs(model, test_loader, device, use_amp)
    test_report, te_preds = mod_ref.summarize_eval(y_te, src_te, te_probs, best_th, "HELD-OUT TEST")

    unseen_report = "--- UNSEEN DEEP-VOICE: not found ---"
    if dv_ds is not None and len(dv_ds) > 0:
        dv_loader = DataLoader(dv_ds, batch_size=64, shuffle=False, num_workers=0, pin_memory=use_amp)
        dv_probs = mod_ref.predict_probs(model, dv_loader, device, use_amp)
        y_dv = dv_ds.df["label"].to_numpy(dtype=int)
        src_dv = dv_ds.df["source"].to_numpy(dtype=str)
        unseen_report, _ = mod_ref.summarize_eval(y_dv, src_dv, dv_probs, best_th, "UNSEEN DEEP-VOICE")

    full_summary = "\n".join([
        f"=== {tag} ===",
        f"Sampling rate: {SR} Hz | Clip length: {DURATION:.1f}s ({NUM_SAMPLES} samples) | Aug: RawBoost + mu-law",
        f"Calibrated threshold: {best_th:.4f} | Params: {n_params:,}",
        "",
        val_report,
        "",
        test_report,
        "",
        unseen_report,
    ])
    with open(os.path.join(out_dir, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(full_summary + "\n")

    cm = confusion_matrix(y_te, te_preds, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5.5, 4.5), dpi=200)
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Real (0)", "Fake (1)"]).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"{tag} Test | Acc={accuracy_score(y_te, te_preds)*100:.1f}%")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "confusion_matrix.png"), dpi=200)
    plt.close(fig)

    pd.DataFrame({"source": src_te, "y_true": y_te, "prob_fake": te_probs, "y_pred": te_preds}).to_csv(
        os.path.join(out_dir, "test_predictions.csv"), index=False
    )

    print("\n" + full_summary)
    print(f"Saved outputs to: {out_dir}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["m2", "m3", "both"], default="both")
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()

    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"Step 2 (RawBoost + mu-law Retraining) on: {device} (AMP={use_amp})")

    train_csv = os.path.join(SPLITS_DIR, "train.csv")
    val_csv = os.path.join(SPLITS_DIR, "val.csv")
    test_csv = os.path.join(SPLITS_DIR, "test.csv")
    dv_csv = os.path.join(SPLITS_DIR, "deepvoice_unseen.csv")

    if args.model in ("m2", "both"):
        mod_cnn = load_module("mod_cnn", os.path.join(BASE_DIR, "src", "03_train_cnn.py"))
        tr_ds = RawBoostSpectrogramDataset(train_csv, mod_cnn, augment=True)
        va_ds = RawBoostSpectrogramDataset(val_csv, mod_cnn, augment=False)
        te_ds = RawBoostSpectrogramDataset(test_csv, mod_cnn, augment=False)
        dv_ds = RawBoostSpectrogramDataset(dv_csv, mod_cnn, augment=False) if os.path.exists(dv_csv) else None

        m2 = mod_cnn.SmallCNN2D().to(device)
        train_and_eval(
            tag="METHOD 2 (RAWBOOST + MU-LAW): 2D CNN (LOG-MEL)",
            model=m2,
            criterion=nn.BCEWithLogitsLoss(),
            lr=1e-3,
            epochs=args.epochs,
            batch_size=32,
            train_ds=tr_ds,
            val_ds=va_ds,
            test_ds=te_ds,
            dv_ds=dv_ds,
            out_dir=os.path.join(RES_DIR, "method2_cnn2d_rawboost"),
            mod_ref=mod_cnn,
            device=device,
            use_amp=use_amp,
        )

    if args.model in ("m3", "both"):
        mod_raw = load_module("mod_raw", os.path.join(BASE_DIR, "src", "04_train_rawnet.py"))
        tr_ds = RawBoostWaveDataset(train_csv, mod_raw, augment=True)
        va_ds = RawBoostWaveDataset(val_csv, mod_raw, augment=False)
        te_ds = RawBoostWaveDataset(test_csv, mod_raw, augment=False)
        dv_ds = RawBoostWaveDataset(dv_csv, mod_raw, augment=False) if os.path.exists(dv_csv) else None

        m3 = mod_raw.RawNetLite().to(device)
        train_and_eval(
            tag="METHOD 3 (RAWBOOST + MU-LAW): RAWNET-LITE (1D+BIGRU)",
            model=m3,
            criterion=mod_raw.FocalLoss(gamma=2.0),
            lr=8e-4,
            epochs=args.epochs,
            batch_size=32,
            train_ds=tr_ds,
            val_ds=va_ds,
            test_ds=te_ds,
            dv_ds=dv_ds,
            out_dir=os.path.join(RES_DIR, "method3_rawnet_rawboost"),
            mod_ref=mod_raw,
            device=device,
            use_amp=use_amp,
        )


if __name__ == "__main__":
    main()