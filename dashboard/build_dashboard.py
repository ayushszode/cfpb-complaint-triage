"""Build dashboard/index.html from the result files (no model or raw data needed).

Run from the repo root:   python dashboard/build_dashboard.py
Reads:  out/metrics.json, out/monthly_summary.csv, out/prepare.log
Writes: dashboard/index.html  (one self-contained page, no internet needed)
"""
import calendar
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
metrics = json.loads((ROOT / "out/metrics.json").read_text())
monthly = pd.read_csv(ROOT / "out/monthly_summary.csv", parse_dates=["month"])
log = (ROOT / "out/prepare.log").read_text()
with_text = int(re.search(r"with text: ([\d,]+)", log).group(1).replace(",", ""))

rank = metrics["ranking_test"]
rows = metrics["rows"]
t0, t1 = [pd.Timestamp(x) for x in metrics["date_ranges"]["test"]]


def nice(ts):
    return f"{ts.day} {calendar.month_abbr[ts.month]}"


# The metrics file stores 4-decimal rounded rates. Rebuild each rate from whole counts so that
# rounding again for display cannot shift a digit (for example 78.947% must show as 78.9%).
n_test = rows["test"]
tuned = metrics["high_risk_test"]["model_at_tuned_threshold"]
pos = tuned["true_positives"] + tuned["false_negatives"]


def exact(rate, denom):
    return round(rate * denom) / denom


queue = []
for key in ("top_2pct", "top_5pct", "top_10pct"):
    r = rank["review_queue"][key]
    queue.append({"label": "Top " + key.split("_")[1].replace("pct", "%"), "read": r["complaints_read"],
                  "precision": exact(r["precision"], r["complaints_read"]), "lift": r["lift_vs_random"],
                  "recall": exact(r["recall"], pos)})

cost = [{"recall": int(k.split("_")[1]) / 100, "flag_rate": exact(v, n_test)} for k, v in rank["flag_rate_for_recall"].items()]

by_month = monthly.groupby("month")[["complaints", "true_high"]].sum().reset_index()
months = [{"short": f"{calendar.month_abbr[m.month]} {str(m.year)[2:]}", "long": f"{calendar.month_name[m.month]} {m.year}",
           "n": int(c), "high": int(h), "share": h / c} for m, c, h in zip(by_month["month"], by_month["complaints"], by_month["true_high"])]

test = monthly[monthly["split"] == "test"].groupby("product_group")[["complaints", "flagged", "true_high"]].sum()
products = [{"name": n, "n": int(r.complaints), "high": int(r.true_high), "flagged": int(r.flagged)}
            for n, r in test.sort_values("complaints", ascending=False).iterrows()]

data = {
    "sample_n": sum(rows.values()), "with_text": with_text,
    "label_share": float(monthly["true_high"].sum() / monthly["complaints"].sum()),
    "test_n": rows["test"], "test_range": f"{nice(t0)} to {nice(t1)} {t1.year}",
    "base_rate": pos / n_test, "review_queue": queue, "cost": cost,
    "train_share": metrics["risk_share"]["train"]["high"], "test_share": metrics["risk_share"]["test"]["high"],
    "keyword": {"flag_rate": exact(rank["keyword_rule"]["flag_rate"], n_test), "recall": exact(rank["keyword_rule"]["recall"], pos)},
    "same_rate_recall": exact(rank["model_recall_at_same_flag_rate_as_keyword_rule"], pos),
    "months": months, "products": products,
}
html = (ROOT / "dashboard/template.html").read_text().replace("/*DATA*/null", json.dumps(data))
(ROOT / "dashboard/index.html").write_text(html)
print(f"Wrote dashboard/index.html ({len(html):,} bytes), test rows {data['test_n']:,}, months {len(months)}")
