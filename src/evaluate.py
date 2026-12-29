"""Recompute the result table from one or more saved score files.

python -m src.evaluate results/runs/*/test_scores.csv
"""
import sys

import pandas as pd

from .metrics import summary


def evaluate(path):
    d, rows = pd.read_csv(path), []
    for (lang, cond), g in d.groupby(["lang", "cond"]):
        rows.append({"test": f"{'In-the-Wild' if lang == 'en' else 'Hebrew kNN-VC'} {cond}", **summary(g.y, g.score, g.speaker)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(p); print(evaluate(p).to_string(index=False))
