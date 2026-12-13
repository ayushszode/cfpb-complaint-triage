"""Runs steps 1, 2 and 3 on made-up data to prove the whole chain works."""
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

from tests.synthetic import make_cfpb_csv

ROOT = Path(__file__).resolve().parent.parent


def run(*args):
    r = subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


def test_full_pipeline(tmp_path):
    csv = make_cfpb_csv(tmp_path / "fake.csv", n=4000)
    out, models = tmp_path / "out", tmp_path / "models"
    run("01_prepare.py", "--input", csv, "--out-dir", out, "--sample", 2500, "--keep-frac", 1, "--chunk", 1000)
    run("02_label.py", "--input", out / "sample.csv.gz", "--mapping", out / "issue_mapping_template.csv",
        "--out", out / "labelled.csv.gz")
    run("03_train.py", "--labelled", out / "labelled.csv.gz", "--out-dir", out,
        "--models-dir", models, "--min-df", 2)

    m = json.loads((out / "metrics.json").read_text())
    assert m["rows"]["train"] > m["rows"]["test"] > 0
    tr_end = pd.Timestamp(m["date_ranges"]["train"][1])
    te_start = pd.Timestamp(m["date_ranges"]["test"][0])
    assert tr_end <= te_start                                   # test is later than train
    hi = m["high_risk_test"]["model_at_tuned_threshold"]
    assert hi["recall"] > 0.5                                   # the easy made-up data is learnable
    for name in ("scored_complaints.csv", "monthly_summary.csv", "error_examples.csv",
                 "top_terms_risk.csv", "confusion_risk_test.csv"):
        assert (out / name).exists(), name
    assert (models / "risk_model.joblib").exists() and (models / "threshold.json").exists()

    scored = pd.read_csv(out / "scored_complaints.csv")
    assert set(scored["split"]) == {"train", "validation", "test"}
    assert scored["p_high"].between(0, 1).all()
