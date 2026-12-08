"""VoiceGuard-Text v1 experiments: answers to the mid-term review.

Usage: python generate.py && python generate_v1.py && python experiments_v1.py -> results_v1.json
Train (5,562) and test (1,676) rows are identical to v0; only validation is new and
template-disjoint. Adds: threshold calibration on the clean validation set, bootstrap CIs,
weighted vs unweighted training, digit-shortcut mitigation, near-duplicate check,
language x scenario breakdowns and duplicate reconciliation.
"""
import json
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.metrics.pairwise import linear_kernel

import random
from experiments import LANGS, kw_groups, metrics, tfidf_lr
from templates import T
from templates_val import AMOUNT

SEED = 42
N_BOOT = 1000
GRID = np.round(np.arange(0.05, 0.96, 0.01), 2)


def fit(kind, tr, weighted=True):
    vec, clf = tfidf_lr(kind)
    if not weighted:
        clf.set_params(class_weight=None)
    clf.fit(vec.fit_transform(tr.text), tr.y)
    return lambda texts: clf.predict_proba(vec.transform(texts))[:, 1]


def best_thr(y, s):
    return float(max(GRID, key=lambda t: (f1_score(y, (s >= t).astype(int)), -abs(t - 0.5))))


def boot_ci(y, p, fn, rng):
    y, p, n = np.asarray(y), np.asarray(p), len(y)
    vals = []
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        vals.append(fn(y[i], p[i]))
    return [round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3)]


def prf(y, p):
    return {"precision": round(precision_score(y, p, zero_division=0), 3), "recall": round(recall_score(y, p), 3),
            "f1": round(f1_score(y, p), 3)}


def has_digit(s):
    return bool(re.search(r"\d", s))


def main():
    rng = np.random.default_rng(SEED)
    v0 = pd.read_csv("data.csv", keep_default_na=False)
    df = pd.read_csv("data_v1.csv", keep_default_na=False)
    for d in (v0, df):
        d["y"] = (d.label == "scam").astype(int)
    R = {}

    # ---------- same cleaning as v0 ----------
    tr = df[(df.split == "train") & (df.text != "")].drop_duplicates("text")
    va = df[(df.split == "val") & (df.text != "")]
    te0 = df[df.split == "test"]
    te_ne = te0[te0.text != ""]
    te = te_ne[~te_ne.text.isin(set(tr.text))].copy()
    va_v0 = v0[(v0.split == "val") & (v0.text != "")]
    R["flow"] = {"train": len(tr), "train_scam": int(tr.y.sum()), "val": len(va), "val_scam": int(va.y.sum()),
                 "val_empty": int(((df.split == "val") & (df.text == "")).sum()),
                 "test": len(te), "test_scam": int(te.y.sum()),
                 "shares": {k: round(n / (len(tr) + len(va) + len(te)), 3) for k, n in
                            [("train", len(tr)), ("val", len(va)), ("test", len(te))]},
                 "val_shares_train_text": int(va.text.isin(set(tr.text)).sum()),
                 "val_shares_test_text": int(va.text.isin(set(te.text)).sum())}

    # ---------- duplicate reconciliation (v0, as on slides 7 and 10) ----------
    ne = v0[v0.text != ""]
    first = ~ne.duplicated("text", keep="first")
    dup = ne[~first]
    # where does each duplicate sit relative to its first copy?
    first_split = ne[first].set_index("text").split
    pair = dup.split + "->" + dup.text.map(first_split)
    R["duplicates_v0"] = {"all_non_empty": len(ne), "exact_duplicates_total": len(dup),
                          "by_pool": pair.value_counts().to_dict(),
                          "removed_from_train": int(((v0.split == "train") & (v0.text != "")).sum() - len(tr)),
                          "test_rows_equal_to_train": len(te_ne) - len(te)}

    # ---------- near duplicates (char 2-5 TF-IDF cosine, fit on train) ----------
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True).fit(tr.text)
    Xtr = vec.transform(tr.text)
    nd = {}
    for name, d in [("val_v0", va_v0), ("val_v1", va), ("test", te)]:
        sim = linear_kernel(vec.transform(d.text), Xtr).max(1)
        nd[name] = {"mean_max_cos": round(float(sim.mean()), 3), "share_ge_0.9": round(float((sim >= 0.9).mean()), 3),
                    "share_ge_0.8": round(float((sim >= 0.8).mean()), 3)}
        if name == "test":
            te["maxsim"] = sim
    nd["test_by_lang_mean"] = te.groupby("lang").maxsim.mean().round(3).to_dict()
    R["near_duplicates"] = nd

    # ---------- B1 k and thresholds: old (v0) vs new (v1) validation ----------
    R["B1_k"] = {nm: max([1, 2, 3], key=lambda k: f1_score(v.y, (kw_groups(v.text) >= k).astype(int)))
                 for nm, v in [("val_v0", va_v0), ("val_v1", va)]}
    g = kw_groups(te.text)
    R["B1_test_at_k"] = {f"k={k}": prf(te.y, (g >= k).astype(int)) for k in (1, 2, 3)}

    thr, models = {}, {}
    for name, kind in [("B3", "word"), ("B4", "char")]:
        f = fit(kind, tr)
        models[name] = f
        st, s0, s1 = f(te.text), f(va_v0.text), f(va.text)
        te[f"s_{name}"] = st
        row = {"test_at_0.5": prf(te.y, (st >= 0.5).astype(int))}
        for vn, vv, sv in [("val_v0", va_v0, s0), ("val_v1", va, s1)]:
            t = best_thr(vv.y, sv)
            row[vn] = {"threshold": t, "val_f1": round(f1_score(vv.y, (sv >= t).astype(int)), 3),
                       "val_f1_at_0.5": round(f1_score(vv.y, (sv >= 0.5).astype(int)), 3),
                       "test": prf(te.y, (st >= t).astype(int))}
        thr[name] = row
    R["thresholds"] = thr

    # ---------- primary operating point: B4 at the clean-validation threshold ----------
    t4 = thr["B4"]["val_v1"]["threshold"]
    te["p4"] = (te.s_B4 >= t4).astype(int)
    te["p4_05"] = (te.s_B4 >= 0.5).astype(int)
    te["p3"] = (te.s_B3 >= 0.5).astype(int)
    R["operating_point"] = {"threshold": t4, **prf(te.y, te.p4), "cm": confusion_matrix(te.y, te.p4).tolist()}

    # ---------- bootstrap 95% CIs ----------
    ci = {}
    for name, p in [("B3@0.5", te.p3), ("B4@0.5", te.p4_05), ("B4@op", te.p4)]:
        ci[name] = {"f1": round(f1_score(te.y, p), 3), "f1_ci": boot_ci(te.y, p, f1_score, rng),
                    "recall": round(recall_score(te.y, p), 3), "recall_ci": boot_ci(te.y, p, recall_score, rng)}
    per_lang = {}
    for l in LANGS:
        d = te[te.lang == l]
        per_lang[l] = {"n": len(d), "n_scam": int(d.y.sum()),
                       "B3_f1": round(f1_score(d.y, d.p3), 3), "B3_ci": boot_ci(d.y, d.p3, f1_score, rng),
                       "B4_f1": round(f1_score(d.y, d.p4_05), 3), "B4_ci": boot_ci(d.y, d.p4_05, f1_score, rng)}
    R["bootstrap"] = {"overall": ci, "per_lang": per_lang}

    # ---------- weighted vs unweighted ----------
    wu = {}
    for name, kind in [("B3", "word"), ("B4", "char")]:
        for w in (True, False):
            s = fit(kind, tr, weighted=w)(te.text)
            wu[f"{name}_{'weighted' if w else 'unweighted'}"] = prf(te.y, (s >= 0.5).astype(int))
    R["class_weight"] = wu

    # ---------- language x scenario: test counts and B4 misses ----------
    sc = te[te.y == 1]
    R["miss_lang_x_scenario"] = {
        "n_scam": sc.groupby(["scenario", "lang"]).size().unstack(fill_value=0).to_dict("index"),
        "missed_at_0.5": sc[sc.p4_05 == 0].groupby(["scenario", "lang"]).size().unstack(fill_value=0).to_dict("index")}
    R["group_n"] = {s: {"n": int((te.scenario == s).sum()),
                        "B3_acc": round(float((te[te.scenario == s].p3 == te[te.scenario == s].y).mean()), 3),
                        "B4_acc": round(float((te[te.scenario == s].p4_05 == te[te.scenario == s].y).mean()), 3)}
                    for s in sorted(te.scenario.unique())}
    R["dist_scenario_x_lang_final"] = pd.concat([tr, va, te]).groupby(["scenario", "lang"]).size() \
        .unstack(fill_value=0).to_dict("index")
    R["digits"] = {"scam_with_digit": round(float(pd.concat([tr, te])[lambda d: d.y == 1].text.map(has_digit).mean()), 3),
                   "legit_with_digit": round(float(pd.concat([tr, te])[lambda d: d.y == 0].text.map(has_digit).mean()), 3)}

    # ---------- unseen language: per scenario + digit-shortcut mitigation ----------
    def augment(d):
        """Add a legit sentence with an amount to half of the legit training calls."""
        r = random.Random(SEED)
        d = d.copy()
        for i in d.index[d.y == 0]:
            if r.random() < 0.5:
                l = d.at[i, "lang"]
                s = re.sub(r"\{(\w+)\}", lambda m: r.choice(T[l]["slots"][m.group(1)]), AMOUNT[l])
                d.at[i, "text"] = d.at[i, "text"] + " " + s
        return d

    un = {}
    for l in LANGS:
        tel = te[te.lang == l]
        row = {"n": len(tel), "n_scam": int(tel.y.sum()),
               "scam_no_digit": int(((tel.y == 1) & ~tel.text.map(has_digit)).sum())}
        for tag, trl in [("base", tr[tr.lang != l]), ("digits_balanced", augment(tr[tr.lang != l]))]:
            s = fit("char", trl)(tel.text)
            p = (s >= 0.5).astype(int)
            nod = (tel.y == 1) & ~tel.text.map(has_digit)
            row[tag] = {**prf(tel.y, p), "recall_scam_no_digit": round(float(p[nod.values].mean()), 3) if nod.any() else None,
                        "recall_by_scenario": {s_: round(float(p[(tel.scenario == s_).values & (tel.y == 1).values].mean()), 3)
                                               for s_ in sorted(tel[tel.y == 1].scenario.unique())}}
        un[l] = row
    R["unseen_v1"] = un
    # in-language effect of the augmentation
    s = fit("char", augment(tr))(te.text)
    R["digits_balanced_in_language_B4"] = prf(te.y, (s >= 0.5).astype(int))

    # ---------- length-matched test subset: equal scam/legit per (language, word count) ----------
    te["n"] = te.text.str.split().str.len()
    trn = tr.assign(n=tr.text.str.split().str.len())
    s2 = LogisticRegression(class_weight="balanced").fit(trn[["n"]], trn.y).predict_proba(te[["n"]])[:, 1]
    te["s2"] = s2
    keep, r = [], np.random.default_rng(SEED)
    for _, g in te.groupby(["lang", "n"]):
        a, b = g[g.y == 1], g[g.y == 0]
        k = min(len(a), len(b))
        if k:
            keep += list(r.choice(a.index, k, replace=False)) + list(r.choice(b.index, k, replace=False))
    m = te.loc[keep]
    R["length_matched_test"] = {"n": len(m), "n_scam": int(m.y.sum()),
                                "B2_f1": round(f1_score(m.y, m.s2 >= 0.5), 3), "B2_auc": round(roc_auc_score(m.y, m.s2), 3),
                                "B4_f1": round(f1_score(m.y, m.s_B4 >= 0.5), 3), "B4_auc": round(roc_auc_score(m.y, m.s_B4), 3)}

    with open("results_v1.json", "w", encoding="utf-8") as f:
        json.dump(R, f, ensure_ascii=False, indent=1, default=int)
    print(json.dumps(R, ensure_ascii=False, indent=1, default=int)[:6000])


if __name__ == "__main__":
    main()
