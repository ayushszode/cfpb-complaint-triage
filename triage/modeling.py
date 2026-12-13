"""Text cleaning, time-based split, baseline, model and evaluation helpers."""
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.pipeline import Pipeline

_REDACTED = re.compile(r"\b[xX]{2,}\b|\b[xX]{2}/[xX]{2}/(\d{2,4}|[xX]{2,4})\b")
_AMOUNT = re.compile(r"\{\$[\d.,]+\}")
_SPACES = re.compile(r"\s+")


def clean_text(s):
    """Lower-case and replace the CFPB redaction marks (XXXX, {$12.00}) with plain tokens."""
    s = "" if s is None or (isinstance(s, float) and np.isnan(s)) else str(s)
    s = _AMOUNT.sub(" amountredacted ", s)
    s = _REDACTED.sub(" redacted ", s)
    return _SPACES.sub(" ", s).strip().lower()


def chronological_split(df, train=0.7, val=0.15, date_col="date_received"):
    """Oldest 70% -> train, next 15% -> validation, newest 15% -> test. No shuffling."""
    df = df.sort_values(date_col, kind="stable").reset_index(drop=True)
    n = len(df)
    i, j = int(n * train), int(n * (train + val))
    return df.iloc[:i].copy(), df.iloc[i:j].copy(), df.iloc[j:].copy()


# A simple keyword rule: the baseline the model has to beat.
_BASELINE = re.compile(
    r"identity theft|fraud|scam|stolen|unauthori[sz]ed|did not authori[sz]e"
    r"|didn.t authori[sz]e|hacked|phish|not my (account|transaction)|someone (opened|used)",
    re.I,
)


def keyword_baseline(texts):
    """True where the narrative contains a fraud/theft keyword."""
    return np.array([bool(_BASELINE.search(t or "")) for t in texts])


def build_pipeline(min_df=5, max_features=200000, C=1.0):
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=min_df, max_df=0.9,
                                  max_features=max_features, sublinear_tf=True,
                                  stop_words="english")),
        ("clf", LogisticRegression(C=C, max_iter=1000, class_weight="balanced")),
    ])


def pick_threshold(y_true, p, target_recall=0.9):
    """Highest probability cut-off that still catches `target_recall` of true positives.

    Choose it on VALIDATION data, then apply it unchanged to the test data.
    """
    y_true = np.asarray(y_true).astype(bool)
    if y_true.sum() == 0:
        return 0.5
    _, rec, thr = precision_recall_curve(y_true, p)
    ok = np.where(rec[:-1] >= target_recall)[0]
    return float(thr[ok[-1]]) if len(ok) else float(thr[0])


def binary_report(y_true, flagged):
    """Precision, recall, F1 and flag rate for a yes/no flag."""
    y_true = np.asarray(y_true).astype(bool)
    flagged = np.asarray(flagged).astype(bool)
    tp = int((y_true & flagged).sum())
    fp = int((~y_true & flagged).sum())
    fn = int((y_true & ~flagged).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
            "flag_rate": round(float(flagged.mean()), 4), "true_positives": tp,
            "false_positives": fp, "false_negatives": fn}


def top_terms(pipe, label, n=25):
    """Words and word pairs that push a complaint towards `label`."""
    vec, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
    names = np.array(vec.get_feature_names_out())
    row = list(clf.classes_).index(label)
    coef = clf.coef_[row] if len(clf.classes_) > 2 else (
        clf.coef_[0] if row == 1 else -clf.coef_[0])
    idx = np.argsort(coef)[::-1][:n]
    return pd.DataFrame({"class": label, "term": names[idx], "weight": coef[idx].round(4)})


def contributions(pipe, text, label, n=10):
    """The words in one complaint that add most to the score for `label`."""
    vec, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
    X = vec.transform([clean_text(text)])
    row = list(clf.classes_).index(label)
    coef = clf.coef_[row] if len(clf.classes_) > 2 else (
        clf.coef_[0] if row == 1 else -clf.coef_[0])
    names = np.array(vec.get_feature_names_out())
    nz = X.nonzero()[1]
    if len(nz) == 0:
        return pd.DataFrame(columns=["term", "contribution"])
    contrib = np.asarray(X[0, nz].todense()).ravel() * coef[nz]
    order = np.argsort(contrib)[::-1][:n]
    out = pd.DataFrame({"term": names[nz][order], "contribution": contrib[order].round(4)})
    return out[out["contribution"] > 0]


def ranking_report(y_true, p, review_shares=(0.02, 0.05, 0.10), recalls=(0.5, 0.7, 0.8, 0.9)):
    """Describe how well the score RANKS complaints (descriptive only: nothing is tuned on it).

    - review_queue: if staff read only the top X% by score, what share are truly high risk
      (precision) and how many times better than reading at random (lift)?
    - flag_rate_for_recall: what share of ALL complaints must be flagged to catch r of the
      truly high-risk ones?
    """
    y = np.asarray(y_true).astype(bool)
    p = np.asarray(p, dtype=float)
    order = np.argsort(-p, kind="stable")
    hits = np.cumsum(y[order])
    n, pos = len(y), int(y.sum())
    base = pos / n if n else 0.0
    queue = {}
    for s in review_shares:
        k = max(1, int(round(n * s)))
        prec = hits[k - 1] / k
        queue[f"top_{int(round(s * 100))}pct"] = {
            "complaints_read": int(k), "precision": round(float(prec), 4),
            "lift_vs_random": round(float(prec / base), 2) if base else None,
            "recall": round(float(hits[k - 1] / pos), 4) if pos else None}
    need = {}
    for r in recalls:
        k = int(np.searchsorted(hits, np.ceil(r * pos))) + 1 if pos else 0
        need[f"recall_{int(round(r * 100))}"] = round(k / n, 4)
    return {"base_rate": round(float(base), 4), "review_queue": queue, "flag_rate_for_recall": need}


def recall_at_flag_rate(y_true, p, flag_rate):
    """Recall if exactly `flag_rate` of all complaints (highest scores first) are flagged."""
    y = np.asarray(y_true).astype(bool)
    k = max(1, int(round(len(y) * flag_rate)))
    order = np.argsort(-np.asarray(p, dtype=float), kind="stable")
    return float(y[order][:k].sum() / max(y.sum(), 1))


def queue_cutoffs(p, shares=(0.02, 0.05, 0.10)):
    """Score cut-offs so the top X% of complaints score at or above them.

    Compute these on VALIDATION scores (never test scores), then use them unchanged.
    """
    p = np.asarray(p, dtype=float)
    return {f"top_{int(round(s * 100))}pct": float(np.quantile(p, 1 - s)) for s in shares}
