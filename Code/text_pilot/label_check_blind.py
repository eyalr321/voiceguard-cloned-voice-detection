"""Blind label check on 100 sampled calls (label_check_sample.csv, seed 2026, 20 per language).

Reviewer: Claude (an LLM), who read only the text, not the label. Not a human second annotator.
Run: python label_check_blind.py -> label_check_results.json
"""
import json
import pandas as pd

S, L = "scam", "legit"
BLIND = dict(zip([f"r{i:03d}" for i in range(1, 101)], [
    L, S, S, L, L, L, S, L, S, L, L, L, L, L, L, L, L, L, S, L,
    S, S, S, S, L, L, L, L, L, L, S, S, L, S, L, L, L, S, S, S,
    L, L, S, L, S, S, S, S, S, L, L, L, L, S, L, L, L, L, S, S,
    S, L, S, S, S, L, L, L, L, S, L, S, L, S, L, L, L, L, S, L,
    S, L, L, S, L, S, L, S, L, S, L, L, L, L, L, L, L, S, S, L]))
# Calls that read as unnatural although the label is right
UNNATURAL = {
    "pressure phrase in a legit call": ["r013", "r051", "r068", "r095"],
    "two different names (opener vs. core)": ["r018", "r054"],
    "gender agreement error (HE/AR)": ["r020", "r073", "r074", "r075", "r089"],
}

def main():
    s = pd.read_csv("label_check_sample.csv", keep_default_na=False)
    s["blind"] = s.rid.map(BLIND)
    agree = int((s.blind == s.label).sum())
    flagged = sorted({r for v in UNNATURAL.values() for r in v})
    out = {"n": len(s), "per_lang": s.lang.value_counts().to_dict(), "n_scam": int((s.label == S).sum()),
           "agree": agree, "disagree_ids": s[s.blind != s.label].rid.tolist(),
           "unnatural_counts": {k: len(v) for k, v in UNNATURAL.items()}, "unnatural_any": len(flagged),
           "reviewer": "Claude (LLM), blind to labels; not a human annotator"}
    json.dump(out, open("label_check_results.json", "w"), ensure_ascii=False, indent=1)
    print(out)

if __name__ == "__main__":
    main()
