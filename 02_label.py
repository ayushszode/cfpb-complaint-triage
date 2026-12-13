"""Step 2: add the risk_group and product_group labels.

Run:
  python 02_label.py --input out/sample.csv.gz --mapping out/issue_mapping_template.csv
The mapping file is optional. Rows you filled in (high / medium / low) override the
default keyword rules in triage/labels.py; blank rows use the default rules.
"""
import argparse
import os

import pandas as pd

from triage.labels import add_labels, load_mapping


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="out/sample.csv.gz")
    ap.add_argument("--mapping", default=None)
    ap.add_argument("--out", default="out/labelled.csv.gz")
    a = ap.parse_args()

    df = pd.read_csv(a.input, dtype=str)
    # Parse the date explicitly and keep it as plain YYYY-MM-DD text in the output.
    # (parse_dates together with dtype=str wrote raw numbers on some pandas versions.)
    df["date_received"] = pd.to_datetime(df["date_received"], errors="coerce")
    df = df.dropna(subset=["date_received"])
    mapping = load_mapping(a.mapping) if a.mapping and os.path.exists(a.mapping) else None
    print(f"Mapping overrides loaded: {len(mapping) if mapping else 0}")
    df = add_labels(df, mapping)
    df["date_received"] = df["date_received"].dt.strftime("%Y-%m-%d")
    df.to_csv(a.out, index=False, compression="gzip")

    print(f"\nSaved {len(df):,} labelled complaints to {a.out}\n")
    print("Risk groups:")
    print(df["risk_group"].value_counts().to_string())
    print("\nProduct groups:")
    print(df["product_group"].value_counts().to_string())
    print("\nTop 15 issues in the HIGH group (check these make sense):")
    print(df[df["risk_group"] == "high"]["issue"].value_counts().head(15).to_string())


if __name__ == "__main__":
    main()
