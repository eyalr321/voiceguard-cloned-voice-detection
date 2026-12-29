"""Audio preprocessing and the phone-line simulation (the same steps as the stage 3 notebook)."""
import numpy as np
import librosa
from scipy.signal import butter, resample_poly, sosfiltfilt

SR = 16000
CLIP = 4 * SR                       # models see 4 s
KEEP = 6 * SR                       # at most 6 s are kept per clip
_SOS = butter(6, [300, 3400], btype="bandpass", fs=SR, output="sos")


def peak(y, p=0.9):
    return (y / (np.max(np.abs(y)) + 1e-9) * p).astype(np.float32)


def level(y, target=0.05):
    """Scale to a fixed RMS so loudness carries no label information."""
    return (y * target / (np.sqrt(np.mean(y ** 2)) + 1e-9)).clip(-1, 1).astype(np.float32)


def mulaw(x, mu=255):
    """8-bit G.711 mu-law quantisation."""
    x = np.clip(x, -1, 1)
    c = np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu)
    q = np.round((c + 1) / 2 * mu) / mu * 2 - 1
    return np.sign(q) * ((1 + mu) ** np.abs(q) - 1) / mu


def phone(y, rng):
    """Clean 16 kHz -> 300-3400 Hz, 8 kHz, mu-law, noise at 10-20 dB SNR -> 16 kHz, same length."""
    z = mulaw(peak(resample_poly(sosfiltfilt(_SOS, y), 1, 2), 0.7))
    snr, power = rng.uniform(10, 20), np.mean(z ** 2) + 1e-12
    z = z + rng.normal(0, np.sqrt(power / 10 ** (snr / 10)), len(z))
    return peak(resample_poly(z, 2, 1)[: len(y)])


def preprocess(path):
    """Load, trim silence, level and cut. Also returns the raw statistics used by the S0 shortcut check."""
    y, _ = librosa.load(path, sr=SR, mono=True)
    trimmed, idx = librosa.effects.trim(y, top_db=30)
    if len(trimmed) < SR // 2:
        trimmed = y
    raw = {"dur": len(y) / SR, "rms": float(np.sqrt(np.mean(y ** 2))), "sil": idx[0] / SR}
    return level(trimmed[:KEEP]), raw


def fit_length(y, n=CLIP, rng=None):
    """Repeat-pad short clips; centre crop, or a random crop when rng is given."""
    if len(y) < n:
        y = np.tile(y, int(np.ceil(n / len(y))))
    start = (len(y) - n) // 2 if rng is None else rng.integers(0, len(y) - n + 1)
    return np.asarray(y[start : start + n], dtype=np.float32)
