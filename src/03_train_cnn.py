import os
import time
import librosa
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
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
NUM_SAMPLES = int(SR * DURATION)  # 48,000 samples at 16 kHz
N_MELS = 128
N_FFT = 1024
HOP_LENGTH = 256  # -> (128, 188) log-mel spectrogram per 3s clip

SPLITS_DIR = r"C:\Users\Admin\Desktop\DL_Final\splits"
OUT_DIR = r"C:\Users\Admin\Desktop\DL_Final\results\method2_cnn2d"


def seed_everything(seed=SEED):
    """Keep random seeds fixed across Python, NumPy, and PyTorch."""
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
    """Load audio at 16 kHz mono and return a fixed-length 3-second waveform."""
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
    return y


def wave_to_logmel(y, sr=SR, n_mels=N_MELS, n_fft=N_FFT, hop_length=HOP_LENGTH):
    """Convert a 3-second waveform into a per-clip normalized log-mel spectrogram."""
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels, n_fft=n_fft, hop_length=hop_length)
    log_mel = librosa.power_to_db(mel, ref=np.max).astype(np.float32)
    mean = float(np.mean(log_mel))
    std = float(np.std(log_mel))
    if std > 1e-6:
        log_mel = (log_mel - mean) / std
    else:
        log_mel = log_mel - mean
    return np.nan_to_num(log_mel, nan=0.0, posinf=0.0, neginf=0.0)


def spec_augment(spec):
    """Apply light time and frequency masking during training to reduce overfitting."""
    # spec shape: [1, n_mels, time_frames]
    out = spec.copy()
    _, n_mels, n_frames = out.shape
    fill_val = float(np.mean(out))

    # Mask 1 or 2 frequency bands
    for _ in range(2):
        f_w = int(np.random.randint(2, 10))
        if n_mels > f_w:
            f0 = int(np.random.randint(0, n_mels - f_w))
            out[:, f0 : f0 + f_w, :] = fill_val

    # Mask 1 or 2 time slices
    for _ in range(2):
        t_w = int(np.random.randint(3, 16))
        if n_frames > t_w:
            t0 = int(np.random.randint(0, n_frames - t_w))
            out[:, :, t0 : t0 + t_w] = fill_val

    return out


class SpectrogramDataset(Dataset):
    """On-the-fly 3-second log-mel dataset built from a split CSV."""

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

        # Light waveform gain/noise jitter before spectrogram creation
        if self.augment:
            if np.random.rand() < 0.5:
                y = np.clip(y * float(np.random.uniform(0.7, 1.3)), -1.0, 1.0)
            if np.random.rand() < 0.35:
                noise = np.random.randn(len(y)).astype(np.float32) * float(np.random.uniform(0.001, 0.01))
                y = np.clip(y + noise, -1.0, 1.0)

        spec = wave_to_logmel(y)[None, :, :]  # [1, 128, T]
        if self.augment:
            spec = spec_augment(spec)

        x = torch.from_numpy(spec).float()
        target = torch.tensor(float(row["label"]), dtype=torch.float32)
        return x, target


class SmallCNN2D(nn.Module):
    """4-block 2D CNN for spectrogram deepfake classification."""

    def __init__(self, channels=(16, 32, 64, 128), dropout=0.3):
        super().__init__()
        blocks = []
        in_ch = 1
        for out_ch in channels:
            blocks.append(
                nn.Sequential(
                    nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(out_ch),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(kernel_size=2),
                )
            )
            in_ch = out_ch
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(in_ch, 1),
        )

    def forward(self, x):
        h = self.features(x)
        h = self.pool(h)
        return self.classifier(h).squeeze(-1)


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


@torch.no_grad()
def predict_probs(model, loader, device, use_amp):
    """Run inference over a DataLoader and return predicted fake probabilities."""
    model.eval()
    all_probs = []
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(x)
            probs = torch.sigmoid(logits)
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
    print(f"Method 2 (2D CNN) running on: {device} (AMP={use_amp})")

    train_ds = SpectrogramDataset(os.path.join(SPLITS_DIR, "train.csv"), augment=True)
    val_ds = SpectrogramDataset(os.path.join(SPLITS_DIR, "val.csv"), augment=False)
    test_ds = SpectrogramDataset(os.path.join(SPLITS_DIR, "test.csv"), augment=False)

    # num_workers=0 is safest on Windows with librosa/soundfile
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0, pin_memory=use_amp)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0, pin_memory=use_amp)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0, pin_memory=use_amp)

    model = SmallCNN2D().to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {n_params:,}")

    epochs = 12
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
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
                "n_mels": N_MELS,
                "n_fft": N_FFT,
                "hop_length": HOP_LENGTH,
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
        dv_ds = SpectrogramDataset(dv_path, augment=False)
        if len(dv_ds) > 0:
            dv_loader = DataLoader(dv_ds, batch_size=64, shuffle=False, num_workers=0, pin_memory=use_amp)
            dv_probs = predict_probs(model, dv_loader, device, use_amp)
            y_dv = dv_ds.df["label"].to_numpy(dtype=int)
            src_dv = dv_ds.df["source"].to_numpy(dtype=str)
            unseen_report, _ = summarize_eval(y_dv, src_dv, dv_probs, best_th, "UNSEEN DEEP-VOICE")

    full_summary = "\n".join([
        "=== METHOD 2: 2D CNN (LOG-MEL SPECTROGRAM) ===",
        f"Sampling rate: {SR} Hz | Clip length: {DURATION:.1f}s ({NUM_SAMPLES} samples) | Mel: {N_MELS} bins",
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
    ax.set_title(f"Method 2 (2D CNN) Test | Acc={accuracy_score(y_te, te_preds)*100:.1f}%")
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