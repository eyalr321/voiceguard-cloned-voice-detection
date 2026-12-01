"""VoiceGuard-Text: EDA, cleaning, baselines B0-B4, group results, unseen-language test.

Usage: python generate.py && python experiments.py  -> results.json
"""
import json
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             matthews_corrcoef, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split

SEED = 42
LANGS = ["en", "es", "ru", "ar", "he"]

# B1 lexicon: keyword groups in all 5 languages (lower case, matched as substrings).
LEX = {
    "money": ["transfer", "send", "payment", "account", "wire", "$", "pago", "transfi", "envía", "cuenta", "€",
              "перевед", "перевест", "платёж", "счёт", "рубл", "حوّل", "تحويل", "دفعة", "حساب", "دولار",
              "תעביר", "להעביר", "תשלום", "חשבון", "שקל", "מקדמה"],
    "credential": ["password", "code", "id number", "date of birth", "contraseña", "código", "documento",
                   "пароль", "код", "паспорт", "كلمة المرور", "الرمز", "الهوية", "סיסמה", "קוד", "תעודת זהות"],
    "pressure": ["urgent", "right now", "don't tell", "hurry", "keep it between", "urgente", "ahora mismo",
                 "no se lo", "prisa", "срочно", "прямо сейчас", "никому", "быстрее", "عاجل", "الآن", "لا تخبر",
                 "أسرع", "דחוף", "עכשיו", "אל תספר", "מהר", "יישאר בינינו"],
    "remote": ["anydesk", "install", "download", "instale", "descargue", "установите", "скачайте", "ثبّت",
               "نزّل", "תתקין", "תוריד"],
}
MONEY_WORDS = LEX["money"]


def metrics(y, pred, score=None):
    m = {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
         "recall": recall_score(y, pred, zero_division=0), "f1": f1_score(y, pred, zero_division=0),
         "macro_f1": f1_score(y, pred, average="macro", zero_division=0), "mcc": matthews_corrcoef(y, pred)}
    if score is not None and len(set(y)) > 1:
        m["pr_auc"] = average_precision_score(y, score)
        m["roc_auc"] = roc_auc_score(y, score)
    return {k: round(float(v), 3) for k, v in m.items()}


def kw_groups(texts):
    t = [s.lower() for s in texts]
    return np.array([[any(w in s for w in ws) for ws in LEX.values()] for s in t]).sum(1)


def words(s):
    return len(s.split())


def tfidf_lr(kind):
    vec = (TfidfVectorizer(ngram_range=(1, 2), min_df=1) if kind == "word"
           else TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True))
    return vec, LogisticRegression(C=4, class_weight="balanced", max_iter=2000)


def fit_predict(kind, tr, te, thr=0.5):
    vec, clf = tfidf_lr(kind)
    clf.fit(vec.fit_transform(tr.text), tr.y)
    s = clf.predict_proba(vec.transform(te.text))[:, 1]
    return (s >= thr).astype(int), s, (vec, clf)


def main():
    df = pd.read_csv("data.csv", keep_default_na=False)
    df["y"] = (df.label == "scam").astype(int)
    df["n_words"] = df.text.map(words)
    R = {}

    # ---------- EDA (all 8,500 rows) ----------
    nonempty = df[df.text != ""]
    dup_mask = nonempty.duplicated("text", keep="first")
    test_pool = nonempty[nonempty.split == "test"]
    R["eda"] = {
        "n": len(df), "per_lang": df.groupby("lang").size().to_dict(),
        "per_lang_class": df.groupby(["lang", "label"]).size().unstack().to_dict("index"),
        "scam_share": round(df.y.mean(), 3), "split_sizes": df.split.value_counts().to_dict(),
        "empty": int((df.text == "").sum()), "empty_share": round((df.text == "").mean(), 4),
        "exact_duplicates": int(dup_mask.sum()), "dup_share": round(dup_mask.mean(), 3),
        "test_pool_dup_share": round(test_pool.duplicated("text", keep=False).mean(), 3),
        "legit_money_share": round(kw_groups(nonempty[nonempty.y == 0].text).__ne__(0).mean(), 3),
        "legit_mentions_money": round(nonempty[nonempty.y == 0].text.str.lower().map(
            lambda s: any(w in s for w in MONEY_WORDS)).mean(), 3),
        "scam_no_money": round(1 - nonempty[nonempty.y == 1].text.str.lower().map(
            lambda s: any(w in s for w in MONEY_WORDS)).mean(), 3),
        "pressure_scam": round(df[df.y == 1].pressure.mean(), 3), "pressure_legit": round(df[df.y == 0].pressure.mean(), 3),
        "asr_share": round(df.asr.mean(), 3),
        "mean_words": nonempty.groupby(["lang", "label"]).n_words.mean().round(1).unstack().to_dict("index"),
        "len_hist_bins": list(range(0, 64, 4)),
        "len_hist": {lab: np.histogram(nonempty[nonempty.label == lab].n_words, bins=range(0, 64, 4))[0].tolist()
                     for lab in ["legit", "scam"]},
    }

    # ---------- Cleaning (after the template split) ----------
    tr = df[(df.split == "train") & (df.text != "")].drop_duplicates("text")
    va = df[(df.split == "val") & (df.text != "")]
    te0 = df[df.split == "test"]
    te_ne = te0[te0.text != ""]
    te = te_ne[~te_ne.text.isin(set(tr.text))]
    R["flow"] = {"raw": len(df), "train_pool": int((df.split == "train").sum()), "val_pool": int((df.split == "val").sum()),
                 "test_pool": len(te0), "empty_train": int(((df.split == "train") & (df.text == "")).sum()),
                 "empty_val": int(((df.split == "val") & (df.text == "")).sum()), "empty_test": int((te0.text == "").sum()),
                 "train_dups_removed": int(((df.split == "train") & (df.text != "")).sum() - len(tr)),
                 "test_seen_in_train": len(te_ne) - len(te), "train": len(tr), "val": len(va), "test": len(te),
                 "test_scam": int(te.y.sum()), "test_per_lang": te.groupby("lang").size().to_dict()}

    # ---------- Baselines ----------
    res, preds = {}, {}
    res["B0"] = metrics(te.y, np.zeros(len(te), int))
    # B1 keyword rules: scam if >= k groups hit; k tuned on validation
    best_k = max([1, 2, 3], key=lambda k: f1_score(va.y, (kw_groups(va.text) >= k).astype(int)))
    g = kw_groups(te.text)
    res["B1"] = metrics(te.y, (g >= best_k).astype(int), g)
    res["B1"]["k"] = best_k
    # B2 length only
    lr = LogisticRegression(class_weight="balanced").fit(tr[["n_words"]], tr.y)
    s2 = lr.predict_proba(te[["n_words"]])[:, 1]
    res["B2"] = metrics(te.y, (s2 >= 0.5).astype(int), s2)
    for name, kind in [("B3", "word"), ("B4", "char")]:
        p, s, model = fit_predict(kind, tr, te)
        res[name] = metrics(te.y, p, s)
        preds[name] = (p, s, model)
    R["baselines"] = res

    # random split (leakage check): random 80/20 over all non-empty rows
    ne = df[df.text != ""]
    rtr, rte = train_test_split(ne, test_size=0.2, random_state=SEED, stratify=ne.y)
    R["random_split_f1"] = {n: round(f1_score(rte.y, fit_predict(k, rtr, rte)[0]), 3) for n, k in [("B3", "word"), ("B4", "char")]}

    # threshold tuned on in-pool validation (shares templates with train)
    p4, s4, (vec4, clf4) = preds["B4"]
    sv = clf4.predict_proba(vec4.transform(va.text))[:, 1]
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    thr = float(max(grid, key=lambda t: (f1_score(va.y, (sv >= t).astype(int)), t)))
    R["val_threshold"] = {"threshold": thr, "val_f1": round(f1_score(va.y, (sv >= thr).astype(int)), 3),
                          "test_recall": round(recall_score(te.y, (s4 >= thr).astype(int)), 3),
                          "test_f1": round(f1_score(te.y, (s4 >= thr).astype(int)), 3)}

    # ---------- Results by group ----------
    p3 = preds["B3"][0]
    te = te.assign(p3=p3, p4=p4, s4=s4)
    grp = {}
    for l in LANGS:
        d = te[te.lang == l]
        grp[f"f1_{l}"] = {"B3": round(f1_score(d.y, d.p3), 3), "B4": round(f1_score(d.y, d.p4), 3)}
    for name, mask in [("normal", te.hard == 0), ("hard", te.hard == 1)]:
        d = te[mask & (te.y == 0)] if name == "hard" else te[mask]
        grp[f"acc_{name}"] = {"B3": round(accuracy_score(d.y, d.p3), 3), "B4": round(accuracy_score(d.y, d.p4), 3), "n": len(d)}
    for sc in sorted(te.scenario.unique()):
        d = te[te.scenario == sc]
        grp[f"acc_{sc}"] = {"B3": round(accuracy_score(d.y, d.p3), 3), "B4": round(accuracy_score(d.y, d.p4), 3), "n": len(d)}
    R["groups"] = grp
    R["cm_B4"] = confusion_matrix(te.y, te.p4).tolist()

    # ---------- Error analysis (B4) ----------
    err = te[te.p4 != te.y]
    R["errors_B4"] = {"n": len(err), "fp": int(((err.p4 == 1)).sum()), "fn": int((err.p4 == 0).sum()),
                      "by_lang": err.lang.value_counts().to_dict(), "by_scenario": err.scenario.value_counts().to_dict(),
                      "fp_hard": int(((err.p4 == 1) & (err.hard == 1)).sum())}
    err3 = te[te.p3 != te.y]
    R["errors_B3"] = {"n": len(err3), "fn": int((err3.p3 == 0).sum()), "fp": int((err3.p3 == 1).sum()),
                      "by_lang": err3.lang.value_counts().to_dict()}
    ex = {}
    for tag, d in [("tp", te[(te.y == 1) & (te.p4 == 1)]), ("tn", te[(te.y == 0) & (te.p4 == 0)]),
                   ("fp", te[(te.y == 0) & (te.p4 == 1)]), ("fn", te[(te.y == 1) & (te.p4 == 0)])]:
        ex[tag] = d.sort_values("s4", ascending=tag in ("tn", "fn"))[["id", "lang", "scenario", "hard", "text", "s4"]] \
            .head(12).round(3).to_dict("records")
    R["examples_B4"] = ex

    # ---------- Unseen language: train on 4, test on the 5th ----------
    un = {}
    for l in LANGS:
        trl = tr[tr.lang != l]
        tel = te[te.lang == l]
        row = {"n": len(tel), "n_scam": int(tel.y.sum())}
        for name, kind in [("B3", "word"), ("B4", "char")]:
            p, s, _ = fit_predict(kind, trl, tel)
            row[name] = {"f1_in": R["groups"][f"f1_{l}"][name], **metrics(tel.y, p, s),
                         "n_pred_scam": int(p.sum()), "fp": int(((p == 1) & (tel.y == 0)).sum()),
                         "fn": int(((p == 0) & (tel.y == 1)).sum())}
        un[l] = row
    R["unseen"] = un

    with open("results.json", "w", encoding="utf-8") as f:
        json.dump(R, f, ensure_ascii=False, indent=1, default=int)
    print(json.dumps({k: R[k] for k in ["flow", "baselines", "random_split_f1", "val_threshold"]}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
