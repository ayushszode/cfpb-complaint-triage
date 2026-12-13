"""Step 3: train, evaluate honestly, and export results.

What it does
  1. Splits by DATE: oldest 70% train, next 15% validation, newest 15% test.
  2. Compares a keyword baseline with TF-IDF + logistic regression for the risk group.
  3. Picks the flagging cut-off on VALIDATION data so that about 90% of high-risk
     complaints are caught, then applies it unchanged to TEST data.
  4. Trains a second model for the product group.
  5. Saves metrics, top words, error examples, models and files for Power BI.

Run:
  python 03_train.py --labelled out/labelled.csv.gz --out-dir out --models-dir models
"""
import argparse
import json
import os

import joblib
import pandas as pd
import sklearn
from sklearn.metrics import (average_precision_score, classification_report,
                             confusion_matrix, f1_score)

from triage.modeling import (binary_report, build_pipeline, chronological_split,
                             clean_text, keyword_baseline, pick_threshold, queue_cutoffs, ranking_report,
                             recall_at_flag_rate, top_terms)

SNIP = 300


def share(df, col):
    return df[col].value_counts(normalize=True).round(4).to_dict()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labelled", default="out/labelled.csv.gz")
    ap.add_argument("--out-dir", default="out")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--min-df", type=int, default=5)
    ap.add_argument("--target-recall", type=float, default=0.90)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--C", type=float, default=1.0,
                    help="logistic regression strength (pick it on VALIDATION data only)")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    os.makedirs(a.models_dir, exist_ok=True)

    df = pd.read_csv(a.labelled, dtype=str)
    df["date_received"] = pd.to_datetime(df["date_received"], errors="coerce")
    df = df.dropna(subset=["date_received"])
    df = df.dropna(subset=["narrative", "risk_group", "product_group"]).copy()
    df["text"] = df["narrative"].map(clean_text)

    train, val, test = chronological_split(df)
    for name, part in (("train", train), ("validation", val), ("test", test)):
        print(f"{name:10s} {len(part):>7,} rows  "
              f"{part['date_received'].min().date()} to {part['date_received'].max().date()}")
    if "high" not in set(train["risk_group"]):
        raise SystemExit("No high-risk complaints in the training data. Check the mapping.")

    # ---- risk model -------------------------------------------------------------
    risk = build_pipeline(min_df=a.min_df, C=a.C).fit(train["text"], train["risk_group"])
    classes = list(risk.named_steps["clf"].classes_)
    hi = classes.index("high")
    p_val = risk.predict_proba(val["text"])[:, hi]
    threshold = pick_threshold(val["risk_group"] == "high", p_val, a.target_recall)

    p_test = risk.predict_proba(test["text"])[:, hi]
    pred_test = risk.predict(test["text"])
    y_high = test["risk_group"] == "high"
    flagged = p_test >= threshold
    base_flag = keyword_baseline(test["text"])

    rank = ranking_report(y_high, p_test)
    base_rate_flag = float(base_flag.mean())
    rank["keyword_rule"] = {"flag_rate": round(base_rate_flag, 4),
                            "recall": round(float((base_flag & y_high).sum() / max(y_high.sum(), 1)), 4)}
    rank["model_recall_at_same_flag_rate_as_keyword_rule"] = round(
        recall_at_flag_rate(y_high, p_test, base_rate_flag), 4)

    metrics = {
        "settings": {"min_df": a.min_df, "C": a.C, "target_recall": a.target_recall, "seed": a.seed},
        "rows": {"train": len(train), "validation": len(val), "test": len(test)},
        "date_ranges": {n: [str(p["date_received"].min().date()), str(p["date_received"].max().date())]
                        for n, p in (("train", train), ("validation", val), ("test", test))},
        "ranking_test": rank,
        "risk_share": {"train": share(train, "risk_group"), "test": share(test, "risk_group")},
        "threshold": {"value": round(threshold, 4), "chosen_on": "validation",
                      "target_recall": a.target_recall},
        "risk_multiclass_test": {
            "macro_f1": round(f1_score(test["risk_group"], pred_test, average="macro"), 4),
            "report": classification_report(test["risk_group"], pred_test, output_dict=True,
                                            zero_division=0)},
        "high_risk_test": {
            "keyword_baseline": binary_report(y_high, base_flag),
            "model_at_argmax": binary_report(y_high, pred_test == "high"),
            "model_at_tuned_threshold": binary_report(y_high, flagged),
            "pr_auc_model": round(float(average_precision_score(y_high, p_test)), 4),
        },
    }
    cm = pd.DataFrame(confusion_matrix(test["risk_group"], pred_test, labels=["low", "medium", "high"]),
                      index=["true_low", "true_medium", "true_high"],
                      columns=["pred_low", "pred_medium", "pred_high"])
    cm.to_csv(os.path.join(a.out_dir, "confusion_risk_test.csv"))

    # ---- product model ----------------------------------------------------------
    prod = build_pipeline(min_df=a.min_df, C=a.C).fit(train["text"], train["product_group"])
    pred_prod = prod.predict(test["text"])
    metrics["product_group_test"] = {
        "accuracy": round(float((pred_prod == test["product_group"]).mean()), 4),
        "macro_f1": round(f1_score(test["product_group"], pred_prod, average="macro"), 4),
        "report": classification_report(test["product_group"], pred_prod, output_dict=True,
                                        zero_division=0)}

    # ---- save models and metrics ---------------------------------------------------
    joblib.dump(risk, os.path.join(a.models_dir, "risk_model.joblib"))
    joblib.dump(prod, os.path.join(a.models_dir, "product_model.joblib"))
    with open(os.path.join(a.models_dir, "threshold.json"), "w") as f:
        json.dump({"threshold": threshold, "target_recall": a.target_recall,
                   "classes": classes,
                   "queue_cutoffs": queue_cutoffs(p_val), "queue_cutoffs_chosen_on": "validation",
                   "sklearn_version": sklearn.__version__}, f, indent=2)
    with open(os.path.join(a.out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    terms = pd.concat([top_terms(risk, c, 25) for c in classes])
    terms.to_csv(os.path.join(a.out_dir, "top_terms_risk.csv"), index=False)

    # ---- error examples (read these before writing any claims) --------------------------
    t = test.assign(p_high=p_test, flagged=flagged)
    t["snippet"] = t["narrative"].str.replace(r"\s+", " ", regex=True).str[:SNIP]
    missed = t[(t["risk_group"] == "high") & ~t["flagged"]].sample(frac=1, random_state=a.seed).head(40)
    alarms = t[(t["risk_group"] != "high") & t["flagged"]].sample(frac=1, random_state=a.seed).head(40)
    errs = pd.concat([missed.assign(error_type="missed_high_risk"),
                      alarms.assign(error_type="false_alarm")])
    errs[["error_type", "p_high", "risk_group", "issue", "snippet"]].to_csv(
        os.path.join(a.out_dir, "error_examples.csv"), index=False)

    # ---- files for Power BI ---------------------------------------------------------------
    # Assign the split by complaint ID so this file matches metrics.json exactly
    # (comparing dates would move rows that share the cut-off day into the wrong split).
    assert df["complaint_id"].is_unique, "complaint_id must be unique"
    df["split"] = "train"
    df.loc[df["complaint_id"].isin(set(val["complaint_id"])), "split"] = "validation"
    df.loc[df["complaint_id"].isin(set(test["complaint_id"])), "split"] = "test"
    assert (df["split"].value_counts().reindex(["train", "validation", "test"]).tolist()
            == [len(train), len(val), len(test)])
    p_all = risk.predict_proba(df["text"])[:, hi]
    out = pd.DataFrame({
        "complaint_id": df["complaint_id"], "date_received": df["date_received"].dt.date,
        "month": df["date_received"].dt.to_period("M").dt.to_timestamp().dt.date,
        "split": df["split"], "product": df["product"], "product_group": df["product_group"],
        "issue": df["issue"], "sub_issue": df["sub_issue"],
        "risk_true": df["risk_group"], "risk_pred": risk.predict(df["text"]),
        "p_high": p_all.round(4), "flagged": (p_all >= threshold).astype(int),
        "baseline_flag": keyword_baseline(df["text"]).astype(int),
        "narrative_snippet": df["narrative"].str.replace(r"\s+", " ", regex=True).str[:SNIP],
    })
    out.to_csv(os.path.join(a.out_dir, "scored_complaints.csv"), index=False)
    # Small file (1,000 highest-scoring TEST complaints) so the app's Review queue works without the big file.
    (out[out["split"] == "test"].sort_values("p_high", ascending=False).head(1000)
        [["complaint_id", "date_received", "split", "product_group", "issue", "risk_true",
          "p_high", "flagged", "narrative_snippet"]]
        .to_csv(os.path.join(a.out_dir, "review_queue_test.csv"), index=False))
    monthly = (out.assign(true_high=(out["risk_true"] == "high").astype(int),
                          caught=((out["risk_true"] == "high") & (out["flagged"] == 1)).astype(int))
                  .groupby(["month", "split", "product_group"], as_index=False)
                  .agg(complaints=("complaint_id", "count"), flagged=("flagged", "sum"),
                       true_high=("true_high", "sum"), caught=("caught", "sum")))
    monthly.to_csv(os.path.join(a.out_dir, "monthly_summary.csv"), index=False)

    h = metrics["high_risk_test"]
    print("\nHIGH-RISK RESULTS ON TEST DATA (never used for training or the cut-off)")
    for k in ("keyword_baseline", "model_at_argmax", "model_at_tuned_threshold"):
        r = h[k]
        print(f"  {k:26s} recall {r['recall']:.3f}  precision {r['precision']:.3f}  "
              f"flag rate {r['flag_rate']:.3f}")
    print(f"  PR-AUC (model): {h['pr_auc_model']}   cut-off: {threshold:.3f}")
    print(f"  Risk macro-F1: {metrics['risk_multiclass_test']['macro_f1']}   "
          f"Product macro-F1: {metrics['product_group_test']['macro_f1']}")
    print(f"\nSaved results to {a.out_dir}/ and models to {a.models_dir}/")


if __name__ == "__main__":
    main()
