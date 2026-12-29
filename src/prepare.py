"""Build data/processed from In-the-Wild (and, optionally, the Hebrew test clips of stage 1).

python -m src.prepare --itw data/raw/itw --hebrew path/to/audio_v1/metadata.csv --out data/processed
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

from .audio import level, phone, preprocess


def split_speakers(speakers, rng, share=(0.70, 0.15)):
    s = sorted(speakers)
    rng.shuffle(s)
    a = int(round(len(s) * share[0]))
    b = a + int(round(len(s) * share[1]))
    return {**{x: "train" for x in s[:a]}, **{x: "val" for x in s[a:b]}, **{x: "test" for x in s[b:]}}


def read_itw(root, cap, seed):
    path = glob.glob(f"{root}/**/meta.csv", recursive=True)[0]
    m = pd.read_csv(path).rename(columns=str.lower)
    m["y"] = m.label.astype(str).str.lower().str.contains("spoof|fake").astype(int)
    both = m.groupby("speaker").y.nunique()
    split = split_speakers(both[both == 2].index, np.random.default_rng(seed))      # only speakers with real and fake audio
    m = m[m.speaker.isin(split)].copy()
    m["split"] = m.speaker.map(split)
    parts = [g.sample(min(len(g), cap), random_state=seed) for _, g in m.groupby(["speaker", "y"])]
    m = pd.concat(parts, ignore_index=True)
    return pd.DataFrame({"path": os.path.dirname(path) + "/" + m.file, "lang": "en", "split": m.split, "speaker": m.speaker,
                         "generator": "itw", "y": m.y})


def read_hebrew(path):
    m = pd.read_csv(path)
    m = m[(m.role == "eval") & (m.lang == "he")]
    return pd.DataFrame({"path": m.path_clean, "lang": "he", "split": "test", "speaker": m.speaker, "generator": m.generator,
                         "y": (m.label == "fake").astype(int)})


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--itw", required=True)
    a.add_argument("--hebrew", default="")
    a.add_argument("--out", default="data/processed")
    a.add_argument("--cap", type=int, default=50, help="max clips per speaker and label")
    a.add_argument("--seed", type=int, default=42)
    a = a.parse_args()
    clips = read_itw(a.itw, a.cap, a.seed)
    if a.hebrew:
        clips = pd.concat([clips, read_hebrew(a.hebrew)], ignore_index=True)
    assert clips.groupby("speaker").split.nunique().max() == 1, "a speaker is in two splits"
    os.makedirs(a.out, exist_ok=True)
    rng, rows, start = np.random.default_rng(a.seed), [], 0
    with open(f"{a.out}/audio.i16", "wb") as f:
        for r in clips.to_dict("records"):
            clean, raw = preprocess(r["path"])
            for cond, x in (("clean", clean), ("phone", level(phone(clean, rng)))):
                f.write((x * 32767).astype(np.int16).tobytes())
                rows.append({**r, "cond": cond, "start": start, "n": len(x), **raw})
                start += len(x)
    d = pd.DataFrame(rows)
    d.to_csv(f"{a.out}/index.csv", index=False)
    print(d.groupby(["lang", "split", "cond", "y"]).size().unstack())


if __name__ == "__main__":
    main()
