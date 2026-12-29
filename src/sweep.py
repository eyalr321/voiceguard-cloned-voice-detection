"""Hyperparameter search on the validation speakers, then repeated runs of the winner on the test set.

python -m src.sweep --config configs/sweep_cnn.yaml --out results/sweep
Finished runs are skipped, so an interrupted search can be started again.
"""
import argparse
import itertools
import json
import os

import pandas as pd
import yaml

from .evaluate import evaluate
from .train import load_config, train


def run(cfg, data, out, test):
    if not os.path.exists(f"{out}/run.json"):
        print("run", out, flush=True)
        train(cfg, data, out, test)
    return json.load(open(f"{out}/run.json"))["val_eer"]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--config", required=True)
    a.add_argument("--data", default="data/processed")
    a.add_argument("--out", default="results/sweep")
    a = a.parse_args()
    s = yaml.safe_load(open(a.config))
    base, rows = load_config(s["base"]), []
    for values in itertools.product(*s["grid"].values()):
        over = dict(zip(s["grid"], values))
        name = "_".join(f"{k}{v:g}" for k, v in over.items())
        rows.append({**over, "val_eer": run({**base, **over}, a.data, f"{a.out}/{base['model']}/search_{name}", False)})
    t = pd.DataFrame(rows).sort_values("val_eer", kind="stable")
    t.to_csv(f"{a.out}/{base['model']}_search.csv", index=False)
    best = {k: float(t.iloc[0][k]) for k in s["grid"]}                      # chosen on validation only
    print(t.to_string(index=False)); print("chosen:", best)
    rows = []
    for seed in s["seeds"]:
        out = f"{a.out}/{base['model']}/final_s{seed}"
        run({**base, **best, "seed": seed}, a.data, out, True)
        rows.append(evaluate(f"{out}/test_scores.csv").assign(seed=seed))
    r = pd.concat(rows)
    r.to_csv(f"{a.out}/{base['model']}_seeds.csv", index=False)
    m = r.groupby("test").agg(eer_mean=("eer", "mean"), eer_sd=("eer", "std"), auc_mean=("auc", "mean"), recall_mean=("recall_at_1pct_fa", "mean"), runs=("seed", "size"))
    m.round(3).to_csv(f"{a.out}/{base['model']}_summary.csv"); print(m.round(3).to_string())


if __name__ == "__main__":
    main()
