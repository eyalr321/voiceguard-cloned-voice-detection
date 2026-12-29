"""Fuse speaker verification with the detector's log-odds instead of its probability.

python -m src.fusion --trials path/to/trials_stage4.csv --out results/fusion_logodds.csv
This was decided after seeing the stage 4 test results, so it is an exploratory check, not a confirmed gain.
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .metrics import eer


def fuse(t, transform):
    t = t.copy()
    t["cm_real"] = -transform(t.cm.astype(float))
    dv = (t.lang == "en") & (t.split == "val")
    z = pd.DataFrame({c: (t[c] - t.loc[dv, c].mean()) / (t.loc[dv, c].std() + 1e-9) for c in ("asv", "cm_real")})
    lr = LogisticRegression(class_weight="balanced", max_iter=1000).fit(z[dv], (t.kind[dv] == "target").astype(int))
    t["verification"], t["average"], t["logistic"] = z.asv, z.mean(axis=1), lr.decision_function(z)
    rows = []
    for (lang, cond), g in t[t.split == "test"].groupby(["lang", "cond"]):
        bad = (g.kind != "target").astype(int)
        rows.append({"test": f"{lang.upper()} {cond}", **{c: round(eer(bad, -g[c]), 3) for c in ("verification", "average", "logistic")}})
    return pd.DataFrame(rows)


def log_odds(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--trials", required=True)
    a.add_argument("--out", default="results/fusion_logodds.csv")
    a = a.parse_args()
    t = pd.read_csv(a.trials)
    r = pd.concat([fuse(t, lambda p: p).assign(detector_score="probability"), fuse(t, log_odds).assign(detector_score="log-odds")])
    r.to_csv(a.out, index=False); print(r.to_string(index=False))
