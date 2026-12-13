"""Step 1: turn the big CFPB complaints CSV file(s) into a small, clean sample.

What it does
  1. Reads each CSV in chunks (the full file is several GB).
  2. Keeps only complaints that have a consumer narrative (text).
  3. Randomly keeps a fraction of them, then trims to the sample size you ask for.
  4. Saves the sample and a mapping template listing every (Product, Issue) pair,
     so you can review which pairs count as high, medium or low risk.

Run (one file or several, e.g. archive exports):
  python 01_prepare.py --input complaints.csv --out-dir out --sample 50000
  python 01_prepare.py --input export1.csv export2.csv export3.csv --out-dir out
"""
import argparse
import os
import sys

import pandas as pd

WANTED = {
    "complaint id": "complaint_id",
    "date received": "date_received",
    "product": "product",
    "sub-product": "sub_product",
    "issue": "issue",
    "sub-issue": "sub_issue",
    "consumer complaint narrative": "narrative",
}
MIN_CHARS = 50


def read_filtered(path, keep_frac, seed, chunk_size):
    header = pd.read_csv(path, nrows=0)
    lookup = {c.strip().lower(): c for c in header.columns}
    missing = [k for k in WANTED if k not in lookup]
    if missing:
        sys.exit(f"{path}: columns not found: {missing}\nFound: {list(header.columns)}")
    usecols = [lookup[k] for k in WANTED]
    rename = {lookup[k]: v for k, v in WANTED.items()}
    kept, seen, with_text = [], 0, 0
    for i, chunk in enumerate(pd.read_csv(path, usecols=usecols, chunksize=chunk_size,
                                          dtype=str, low_memory=False)):
        chunk = chunk.rename(columns=rename)
        seen += len(chunk)
        chunk = chunk[chunk["narrative"].fillna("").str.len() >= MIN_CHARS]
        with_text += len(chunk)
        if keep_frac < 1:
            chunk = chunk.sample(frac=keep_frac, random_state=seed + i)
        kept.append(chunk)
        print(f"{os.path.basename(path)} chunk {i + 1}: {seen:,} rows read, "
              f"{with_text:,} with text", flush=True)
    return pd.concat(kept, ignore_index=True), seen, with_text


def to_date(s):
    try:
        return pd.to_datetime(s, errors="coerce", format="mixed")
    except (TypeError, ValueError):
        return pd.to_datetime(s, errors="coerce")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", nargs="+", required=True, help="one or more CFPB CSV files")
    ap.add_argument("--out-dir", default="out")
    ap.add_argument("--sample", type=int, default=50000, help="rows in the final sample")
    ap.add_argument("--keep-frac", type=float, default=0.1,
                    help="share of text-bearing rows kept while reading (saves memory)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--chunk", type=int, default=200000)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    parts, total_seen, total_text = [], 0, 0
    for k, path in enumerate(a.input):
        df, seen, with_text = read_filtered(path, a.keep_frac, a.seed + 1000 * k, a.chunk)
        parts.append(df)
        total_seen += seen
        total_text += with_text

    df = pd.concat(parts, ignore_index=True).drop_duplicates(subset="complaint_id")
    if len(df) > a.sample:
        df = df.sample(n=a.sample, random_state=a.seed)
    df["date_received"] = to_date(df["date_received"])
    df = df.dropna(subset=["date_received", "product", "issue"])
    df = df.sort_values("date_received").reset_index(drop=True)

    sample_path = os.path.join(a.out_dir, "sample.csv.gz")
    df.to_csv(sample_path, index=False, compression="gzip")

    tmpl = (df.groupby(["product", "issue"]).size().reset_index(name="count")
              .sort_values("count", ascending=False))
    tmpl["risk_group"] = ""
    tmpl_path = os.path.join(a.out_dir, "issue_mapping_template.csv")
    tmpl.to_csv(tmpl_path, index=False)

    print("\nDone.")
    print(f"Rows in file(s): {total_seen:,}; with text: {total_text:,}")
    print(f"Sample: {len(df):,} rows, {df['date_received'].min().date()} "
          f"to {df['date_received'].max().date()}")
    print(f"Products: {df['product'].nunique()}, issues: {df['issue'].nunique()}")
    print(f"Saved: {sample_path}\nSaved: {tmpl_path}")


if __name__ == "__main__":
    main()
