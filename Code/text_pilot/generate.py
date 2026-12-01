"""Generate VoiceGuard-Text v0: synthetic caller-side call transcripts in 5 languages.

Usage: python generate.py  -> writes data.csv
Every call is labelled by design (scam/legit, scenario, language, hard case).
The test pool uses held-out templates (core sentence 2 and ask sentence 1 of
each scenario), so no test template sentence appears in train or validation.
"""
import csv
import random
import re
import string

from templates import T, SCAM, LEGIT, HARD_LEGIT, LANGS

SEED = 42
PER_LANG = 1700
SCAM_SHARE = 0.35
TEST_SHARE = 0.20      # share of calls built from held-out templates
VAL_SHARE = 0.15       # share of the remaining pool used for validation
P_OPEN, P_CLOSE = 0.7, 0.6
P_PRESSURE = {"scam": 0.55, "legit": 0.06}
P_FILLER, P_ASR, P_EMPTY = 0.4, 0.5, 0.01

PUNCT = string.punctuation + "¿¡«»…،؟"


def fill(text, slots, rng):
    return re.sub(r"\{(\w+)\}", lambda m: rng.choice(slots[m.group(1)]), text)


def make_call(lang, scenario, label, core_idx, rng):
    # held-out template: core 2 with ask 1; training templates: core 0/1 with ask 0
    t = T[lang]
    parts = []
    if rng.random() < P_OPEN:
        parts.append(rng.choice(t["open"]))
    parts.append(t[scenario]["core"][core_idx])
    pressure = rng.random() < P_PRESSURE[label]
    ask = t[scenario]["ask"][1 if core_idx == 2 else 0]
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
    if asr:  # ASR style: lower case, no punctuation
        text = text.lower().translate(str.maketrans("", "", PUNCT))
        text = re.sub(r"\s+", " ", text).strip()
    if rng.random() < P_EMPTY:
        text = ""
    return text, pressure, asr


def main():
    rng = random.Random(SEED)
    rows = []
    for lang in LANGS:
        n_scam = round(PER_LANG * SCAM_SHARE)
        labels = ["scam"] * n_scam + ["legit"] * (PER_LANG - n_scam)
        rng.shuffle(labels)
        n_test = round(PER_LANG * TEST_SHARE)
        pools = ["test"] * n_test + ["trainpool"] * (PER_LANG - n_test)
        rng.shuffle(pools)
        for label, pool in zip(labels, pools):
            scenario = rng.choice(SCAM if label == "scam" else LEGIT)
            core = 2 if pool == "test" else rng.choice([0, 1])
            if pool == "trainpool":
                pool = "val" if rng.random() < VAL_SHARE else "train"
            text, pressure, asr = make_call(lang, scenario, label, core, rng)
            hard = int(label == "legit" and core in HARD_LEGIT.get(scenario, []))
            rows.append({"id": f"vgt-{len(rows):05d}", "lang": lang, "text": text, "label": label,
                         "scenario": scenario, "template": f"{scenario}#{core}", "hard": hard,
                         "pressure": int(pressure), "asr": int(asr), "split": pool})
    with open("data.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows")


if __name__ == "__main__":
    main()
