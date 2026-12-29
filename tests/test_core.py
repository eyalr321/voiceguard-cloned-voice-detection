import numpy as np

from src.audio import CLIP, SR, fit_length, level, phone
from src.metrics import bootstrap_eer, eer, recall_at_fa


def test_eer_bounds():
    y = np.r_[np.zeros(50), np.ones(50)]
    assert eer(y, y) == 0
    assert eer(y, -y) == 1
    assert recall_at_fa(y, y) == 1


def test_phone_keeps_length_and_band():
    rng = np.random.default_rng(0)
    x = level(rng.normal(size=3 * SR).astype(np.float32))
    z = phone(x, rng)
    spec = np.abs(np.fft.rfft(z)) ** 2
    f = np.fft.rfftfreq(len(z), 1 / SR)
    assert len(z) == len(x)
    assert spec[f > 4500].sum() < 0.01 * spec.sum()


def test_fit_length():
    assert len(fit_length(np.ones(SR, np.float32))) == CLIP
    assert len(fit_length(np.ones(6 * SR, np.float32), rng=np.random.default_rng(0))) == CLIP


def test_speaker_bootstrap_runs():
    rng = np.random.default_rng(0)
    y = np.tile([0, 1], 60)
    lo, hi = bootstrap_eer(y, y + rng.normal(size=120), np.repeat(np.arange(6), 20), n=50)
    assert 0 <= lo <= hi <= 1
