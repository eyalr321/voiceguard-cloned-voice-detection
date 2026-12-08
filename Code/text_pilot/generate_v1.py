"""VoiceGuard-Text v1: same train and test rows as v0, new template-disjoint validation pool.

Usage: python generate.py && python generate_v1.py  -> data_v1.csv
Every v0 validation row keeps its language, label and scenario, but its text is rebuilt
from validation-only templates (templates_val.py: core 3 + ask 2), with the same noise
procedure as generate.py. Train (cores 0-1, ask 0) and test (core 2, ask 1) are unchanged.
"""
import random
import re

import pandas as pd

from generate import P_ASR, P_CLOSE, P_EMPTY, P_FILLER, P_OPEN, P_PRESSURE, PUNCT, fill
from templates import T
from templates_val import V

SEED = 7
VAL_HARD = {"bank_service", "supplier_order"}


def make_val_call(lang, scenario, label, rng):
    t, (core, ask) = T[lang], V[lang][scenario]
    parts = []
    if rng.random() < P_OPEN:
        parts.append(rng.choice(t["open"]))
    parts.append(core)
    pressure = rng.random() < P_PRESSURE[label]
    if pressure:
        p = rng.choice(t["pressure"])
        parts += [p, ask] if rng.random() < 0.5 else [ask, p]
    else:
        parts.append(ask)
    if rng.random() < P_CLOSE:
        parts.append(rng.choice(t["close"]))
    text = fill(" ".join(parts), t["slots"], rng)
    if rng.random() < P_FILLER:
        words = text.split()
        for _ in range(rng.randint(1, 2)):
            words.insert(rng.randint(0, len(words)), rng.choice(t["filler"]) + ",")
        text = " ".join(words)
    asr = rng.random() < P_ASR
    if asr:
        text = re.sub(r"\s+", " ", text.lower().translate(str.maketrans("", "", PUNCT))).strip()
    if rng.random() < P_EMPTY:
        text = ""
    return text, pressure, asr


def main():
    rng = random.Random(SEED)
    df = pd.read_csv("data.csv", keep_default_na=False)
    for i in df.index[df.split == "val"]:
        r = df.loc[i]
        text, pressure, asr = make_val_call(r.lang, r.scenario, r.label, rng)
        df.loc[i, ["text", "template", "hard", "pressure", "asr"]] = [
            text, f"{r.scenario}#3", int(r.scenario in VAL_HARD), int(pressure), int(asr)]
    df.to_csv("data_v1.csv", index=False)
    print("wrote", len(df), "rows;", (df.split == "val").sum(), "validation rows rebuilt")


if __name__ == "__main__":
    main()
