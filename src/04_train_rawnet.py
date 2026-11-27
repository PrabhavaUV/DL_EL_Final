import os
import time
import librosa
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader, Dataset

SEED = 42
SR = 16000
DURATION = 3.0
NUM_SAMPLES = int(SR * DURATION)  # 48,000 raw amplitude samples at 16 kHz

SPLITS_DIR = r"C:\Users\Admin\Desktop\DL_Final\splits"
OUT_DIR = r"C:\Users\Admin\Desktop\DL_Final\results\method3_rawnet"


def seed_everything(seed=SEED):
    """Fix random seeds across Python, NumPy, and PyTorch."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_eer(y_true, y_prob):
    """Compute Equal Error Rate (lower is better; 0.50 is random guessing)."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[idx] + fnr[idx]) / 2.0)


def load_fixed_wave(path, sr=SR, num_samples=NUM_SAMPLES, random_crop=False):
    """Load audio at 16 kHz mono, normalize amplitude, and return 48,000 samples."""
    try:
        y, orig_sr = sf.read(path, dtype="float32", always_2d=False)
    except Exception:
        y, orig_sr = librosa.load(path, sr=sr, mono=True)
        orig_sr = sr

    if y is None or len(y) == 0:
        return np.zeros(num_samples, dtype=np.float32)
    if y.ndim > 1:
        y = np.mean(y, axis=1)
    if orig_sr != sr:
        y = librosa.resample(y, orig_sr=orig_sr, target_sr=sr)

    y = np.asarray(y, dtype=np.float32)
    if len(y) > num_samples:
        start = int(np.random.randint(0, len(y) - num_samples + 1)) if random_crop else (len(y) - num_samples) // 2
        y = y[start : start + num_samples]
    elif len(y) < num_samples:
        y = np.pad(y, (0, num_samples - len(y)), mode="constant")

    # Zero-mean unit-variance normalization prevents volume-level cheating
    mean = float(np.mean(y))
    std = float(np.std(y))
    if std > 1e-6:
        y = (y - mean) / std
    else:
        y = y - mean
    return np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)


def augment_wave(y):
    """Apply light gain, Gaussian noise, and random time masking to raw waveforms."""
    out = y.copy()
    if np.random.rand() < 0.5:
        out = out * float(np.random.uniform(0.75, 1.25))
    if np.random.rand() < 0.4:
        noise = np.random.randn(len(out)).astype(np.float32) * float(np.random.uniform(0.01, 0.05))
        out = out + noise
    if np.random.rand() < 0.35:
        mask_len = int(np.random.randint(800, 4800))  # 0.05s to 0.30s dropout
        start = int(np.random.randint(0, len(out) - mask_len))
        out[start : start + mask_len] = 0.0
    return out


class RawWaveDataset(Dataset):
    """On-the-fly 3-second raw 1D waveform dataset from a split CSV."""

    def __init__(self, csv_path, augment=False):
        df = pd.read_csv(csv_path)
        valid_rows = [row for _, row in df.iterrows() if os.path.exists(str(row["path"]))]
        if len(valid_rows) < len(df):
            print(f"[WARN] {csv_path}: skipped {len(df) - len(valid_rows)} missing files.")
        self.df = pd.DataFrame(valid_rows).reset_index(drop=True)
        self.augment = augment

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        y = load_fixed_wave(str(row["path"]), random_crop=self.augment)
        if self.augment:
            y = augment_wave(y)
        x = torch.from_numpy(y[None, :]).float()  # [1, 48000]
        target = torch.tensor(float(row["label"]), dtype=torch.float32)
        return x, target


class ResBlock1D(nn.Module):
    """1D Residual CNN block with skip connection and temporal max pooling."""

    def __init__(self, in_ch, out_ch, kernel_size=3, pool_size=3):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.act = nn.LeakyReLU(0.2, inplace=True)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=kernel_size, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.shortcut = (
            nn.Sequential(nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False), nn.BatchNorm1d(out_ch))
            if in_ch != out_ch
            else nn.Identity()
        )
        self.pool = nn.MaxPool1d(kernel_size=pool_size)

    def forward(self, x):
        residual = self.shortcut(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.act(out + residual)
        return self.pool(out)


class RawNetLite(nn.Module):
    """End-to-end 1D Residual CNN + Bidirectional GRU on raw waveforms."""

    def __init__(self, gru_hidden=64, dropout=0.3):
        super().__init__()
        # Strided stem turns raw waveform into learnable filterbank frames
        self.stem = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=63, stride=4, padding=31, bias=False),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.2, inplace=True),
            nn.MaxPool1d(kernel_size=4),
        )
        # 4 residual blocks compress 3,000 frames down to ~37 time steps
        self.block1 = ResBlock1D(32, 32, kernel_size=3, pool_size=3)
        self.block2 = ResBlock1D(32, 64, kernel_size=3, pool_size=3)
        self.block3 = ResBlock1D(64, 64, kernel_size=3, pool_size=3)
        self.block4 = ResBlock1D(64, 128, kernel_size=3, pool_size=3)

        # BiGRU reads frame sequence forward and backward
        self.bigru = nn.GRU(
            input_size=128,
            hidden_size=gru_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(gru_hidden * 4, 64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        h = self.stem(x)
        h = self.block1(h)
        h = self.block2(h)
        h = self.block3(h)
        h = self.block4(h)  # [B, 128, T]
        h = h.transpose(1, 2)  # [B, T, 128]
        seq, _ = self.bigru(h)  # [B, T, 128]
        # Combine mean and max pooling across time
        avg_p = torch.mean(seq, dim=1)
        max_p = torch.amax(seq, dim=1)
        feat = torch.cat([avg_p, max_p], dim=1)  # [B, 256]
        return self.head(feat).squeeze(-1)


class FocalLoss(nn.Module):
    """Binary focal loss focusing training on harder borderline examples."""

    def __init__(self, gamma=2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        pt = targets * probs + (1.0 - targets) * (1.0 - probs)
        loss = ((1.0 - pt) ** self.gamma) * bce
        return loss.mean()


def find_best_threshold(y_true, y_prob):
    """Pick validation threshold maximizing F1 score."""
    best_th = 0.5
    best_f1 = -1.0
    for th in np.linspace(0.15, 0.85, 141):
        preds = (y_prob >= th).astype(int)
        score = f1_score(y_true, preds, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_th = float(th)
    return best_th


@torch.no_grad()
def predict_probs(model, loader, device, use_amp):
    """Run inference over a DataLoader and return fake probabilities."""
    model.eval()
    all_probs = []
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            probs = torch.sigmoid(model(x))
        all_probs.append(probs.float().cpu().numpy())
    return np.concatenate(all_probs) if all_probs else np.array([], dtype=np.float32)


def summarize_eval(y, sources, probs, th, split_label):
    """Format overall and per-source accuracy, F1, AUC, and EER."""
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
    return "\n".join(lines), preds


def main():
    seed_everything(SEED)
    os.makedirs(OUT_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"Method 3 (RawNet-Lite) running on: {device} (AMP={use_amp})")

    train_ds = RawWaveDataset(os.path.join(SPLITS_DIR, "train.csv"), augment=True)
    val_ds = RawWaveDataset(os.path.join(SPLITS_DIR, "val.csv"), augment=False)
    test_ds = RawWaveDataset(os.path.join(SPLITS_DIR, "test.csv"), augment=False)

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0, pin_memory=use_amp)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0, pin_memory=use_amp)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0, pin_memory=use_amp)

    model = RawNetLite().to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {n_params:,}")

    epochs = 12
    criterion = FocalLoss(gamma=2.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_auc = -1.0
    best_model_path = os.path.join(OUT_DIR, "model.pt")
    history = []

    y_va = val_ds.df["label"].to_numpy(dtype=int)
    src_va = val_ds.df["source"].to_numpy(dtype=str)

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        correct_tr = 0
        total_tr = 0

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

        va_probs = predict_probs(model, val_loader, device, use_amp)
        va_auc = roc_auc_score(y_va, va_probs)
        va_eer = compute_eer(y_va, va_probs)
        va_th = find_best_threshold(y_va, va_probs)
        va_acc = accuracy_score(y_va, (va_probs >= va_th).astype(int))
        dt = time.time() - t0

        history.append({
            "epoch": ep,
            "train_loss": tr_loss,
            "train_acc": tr_acc,
            "val_auc": va_auc,
            "val_eer": va_eer,
            "val_acc": va_acc,
            "val_th": va_th,
            "sec": dt,
        })
        print(
            f"Ep {ep:02d}/{epochs} | loss {tr_loss:.4f} | tr_acc {tr_acc*100:.1f}% | "
            f"val_AUC {va_auc:.4f} | val_EER {va_eer*100:.1f}% | val_Acc {va_acc*100:.1f}% | th {va_th:.3f} | {dt:.1f}s"
        )

        if va_auc > best_val_auc:
            best_val_auc = va_auc
            torch.save({
                "model_state": model.state_dict(),
                "threshold": va_th,
                "sr": SR,
                "num_samples": NUM_SAMPLES,
                "val_auc": va_auc,
                "params": n_params,
            }, best_model_path)

    pd.DataFrame(history).to_csv(os.path.join(OUT_DIR, "history.csv"), index=False)

    # Load best checkpoint and evaluate on val, held-out test, and unseen DEEP-VOICE
    ckpt = torch.load(best_model_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state"])
    best_th = float(ckpt["threshold"])

    va_probs = predict_probs(model, val_loader, device, use_amp)
    val_report, _ = summarize_eval(y_va, src_va, va_probs, best_th, "VALIDATION")

    y_te = test_ds.df["label"].to_numpy(dtype=int)
    src_te = test_ds.df["source"].to_numpy(dtype=str)
    te_probs = predict_probs(model, test_loader, device, use_amp)
    test_report, te_preds = summarize_eval(y_te, src_te, te_probs, best_th, "HELD-OUT TEST")

    unseen_report = "--- UNSEEN DEEP-VOICE: not found ---"
    dv_path = os.path.join(SPLITS_DIR, "deepvoice_unseen.csv")
    if os.path.exists(dv_path):
        dv_ds = RawWaveDataset(dv_path, augment=False)
        if len(dv_ds) > 0:
            dv_loader = DataLoader(dv_ds, batch_size=64, shuffle=False, num_workers=0, pin_memory=use_amp)
            dv_probs = predict_probs(model, dv_loader, device, use_amp)
            y_dv = dv_ds.df["label"].to_numpy(dtype=int)
            src_dv = dv_ds.df["source"].to_numpy(dtype=str)
            unseen_report, _ = summarize_eval(y_dv, src_dv, dv_probs, best_th, "UNSEEN DEEP-VOICE")

    full_summary = "\n".join([
        "=== METHOD 3: RAWNET-LITE (1D RESNET + BIGRU ON RAW WAVEFORMS) ===",
        f"Sampling rate: {SR} Hz | Clip length: {DURATION:.1f}s ({NUM_SAMPLES} raw samples)",
        f"Calibrated threshold: {best_th:.4f} | Params: {n_params:,}",
        "",
        val_report,
        "",
        test_report,
        "",
        unseen_report,
    ])

    with open(os.path.join(OUT_DIR, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(full_summary + "\n")

    cm = confusion_matrix(y_te, te_preds, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5.5, 4.5), dpi=200)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Real (0)", "Fake (1)"])
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Method 3 (RawNet-Lite) Test | Acc={accuracy_score(y_te, te_preds)*100:.1f}%")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "confusion_matrix.png"), dpi=200)
    plt.close(fig)

    pd.DataFrame({"source": src_te, "y_true": y_te, "prob_fake": te_probs, "y_pred": te_preds}).to_csv(
        os.path.join(OUT_DIR, "test_predictions.csv"), index=False
    )

    print("\n" + full_summary)
    print(f"\nSaved outputs to: {OUT_DIR}")


if __name__ == "__main__":
    main()