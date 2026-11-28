import numpy as np
from scipy.signal import butter, lfilter


def _bandpass(y, sr, low_hz, high_hz, order=4):
    """Apply a Butterworth bandpass filter to simulate microphone/channel coloration."""
    nyq = 0.5 * sr
    low = max(low_hz / nyq, 1e-4)
    high = min(high_hz / nyq, 0.999)
    if low >= high:
        return y
    b, a = butter(order, [low, high], btype="band")
    return lfilter(b, a, y).astype(np.float32)


def rawboost_lnl(y, sr=16000):
    """Linear & nonlinear convolutive distortion (RawBoost Algo 1 approximation)."""
    out = y.copy()
    # Random channel bandpass coloration
    low = float(np.random.uniform(60.0, 400.0))
    high = float(np.random.uniform(3200.0, 7600.0))
    out = _bandpass(out, sr, low, high, order=3)
    # Mild nonlinear harmonic distortion (soft saturation)
    drive = float(np.random.uniform(1.1, 2.2))
    out = np.tanh(drive * out) / np.tanh(drive)
    return out.astype(np.float32)


def rawboost_isd(y):
    """Impulsive signal-dependent noise (RawBoost Algo 2)."""
    out = y.copy()
    n = len(out)
    n_imp = max(1, int(n * float(np.random.uniform(0.001, 0.01))))
    idx = np.random.randint(0, n, size=n_imp)
    scale = float(np.random.uniform(0.15, 0.6))
    out[idx] += out[idx] * np.random.uniform(-scale, scale, size=n_imp).astype(np.float32)
    return out


def rawboost_ssi(y, sr=16000):
    """Stationary signal-independent colored additive noise (RawBoost Algo 3)."""
    noise = np.random.randn(len(y)).astype(np.float32)
    low = float(np.random.uniform(100.0, 800.0))
    high = float(np.random.uniform(2500.0, 7500.0))
    noise = _bandpass(noise, sr, low, high, order=2)

    sig_pow = float(np.mean(y ** 2)) + 1e-8
    noise_pow = float(np.mean(noise ** 2)) + 1e-8
    snr_db = float(np.random.uniform(10.0, 28.0))
    target_noise_pow = sig_pow / (10.0 ** (snr_db / 10.0))
    noise = noise * np.sqrt(target_noise_pow / noise_pow)
    return (y + noise).astype(np.float32)


def mulaw_codec(y, mu=255):
    """Simulate G.711 mu-law quantization/compression artifacts."""
    peak = float(np.max(np.abs(y))) + 1e-8
    x = np.clip(y / peak, -1.0, 1.0)
    # Compand -> quantize to 8-bit levels -> expand
    comp = np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu)
    q = np.round((comp + 1.0) * 0.5 * mu) / (0.5 * mu) - 1.0
    exp = np.sign(q) * ((1.0 + mu) ** np.abs(q) - 1.0) / mu
    return (exp * peak).astype(np.float32)


def apply_rawboost_mulaw(y, sr=16000):
    """Apply a random combination of RawBoost (LnL, ISD, SSI), mu-law codec, and time masking."""
    out = y.astype(np.float32, copy=True)

    # Random gain jitter
    if np.random.rand() < 0.5:
        out = out * float(np.random.uniform(0.75, 1.25))

    # RawBoost Algo 1 (convolutive/nonlinear channel)
    if np.random.rand() < 0.45:
        out = rawboost_lnl(out, sr=sr)

    # RawBoost Algo 2 (impulsive signal-dependent noise)
    if np.random.rand() < 0.35:
        out = rawboost_isd(out)

    # RawBoost Algo 3 (colored additive noise)
    if np.random.rand() < 0.45:
        out = rawboost_ssi(out, sr=sr)

    # Mu-law codec + optional telephony bandpass (300-3400 Hz)
    if np.random.rand() < 0.40:
        if np.random.rand() < 0.5:
            out = _bandpass(out, sr, 300.0, 3400.0, order=4)
        out = mulaw_codec(out, mu=int(np.random.choice([127, 255])))

    # Light random time dropout (0.05s - 0.25s)
    if np.random.rand() < 0.30:
        mask_len = int(np.random.randint(800, 4000))
        start = int(np.random.randint(0, max(1, len(out) - mask_len)))
        out[start : start + mask_len] = 0.0

    # Re-normalize to zero-mean unit-variance after augmentations
    mean = float(np.mean(out))
    std = float(np.std(out))
    out = (out - mean) / std if std > 1e-6 else (out - mean)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)