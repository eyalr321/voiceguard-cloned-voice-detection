"""Detection metrics. Fake = positive class (1); a higher score means more likely synthetic."""
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def eer(y, s):
    fpr, tpr, _ = roc_curve(y, s)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return float((fpr[i] + fnr[i]) / 2)


def min_dcf(y, s, p=0.05, c_miss=1.0, c_fa=10.0):
    """ASVspoof 5 costs: miss = real speech flagged, false alarm = synthetic speech passed."""
    y, s = np.asarray(y), np.asarray(s)
    real, fake = s[y == 0], s[y == 1]
    th = np.r_[-np.inf, np.unique(s), np.inf]
    miss = np.array([(real >= t).mean() for t in th])
    fa = np.array([(fake < t).mean() for t in th])
    return float((c_miss * (1 - p) * miss + c_fa * p * fa).min() / min(c_miss * (1 - p), c_fa * p))


def recall_at_fa(y, s, fa=0.01):
    y, s = np.asarray(y), np.asarray(s)
    return float((s[y == 1] > np.quantile(s[y == 0], 1 - fa)).mean())


def bootstrap_eer(y, s, groups=None, n=500, seed=42):
    """95% interval. With groups (speakers), whole speakers are resampled instead of clips."""
    y, s, rng, out = np.asarray(y), np.asarray(s), np.random.default_rng(seed), []
    if groups is not None:
        groups = np.asarray(groups)
        members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    for _ in range(n):
        if groups is None:
            i = rng.integers(0, len(y), len(y))
        else:
            i = np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
        if 0 < y[i].sum() < len(i):
            out.append(eer(y[i], s[i]))
    return [round(float(np.percentile(out, q)), 3) for q in (2.5, 97.5)]


def summary(y, s, speakers=None):
    out = {"n_real": int((np.asarray(y) == 0).sum()), "n_fake": int(np.asarray(y).sum()), "eer": round(eer(y, s), 3),
           "ci_clips": bootstrap_eer(y, s), "min_dcf": round(min_dcf(y, s), 3), "auc": round(float(roc_auc_score(y, s)), 3),
           "recall_at_1pct_fa": round(recall_at_fa(y, s), 3)}
    if speakers is not None:
        out["ci_speakers"] = bootstrap_eer(y, s, speakers)
    return out
