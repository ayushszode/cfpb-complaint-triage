import numpy as np
import pandas as pd
import pytest

from triage.labels import add_labels, label_risk, load_mapping, product_group
from triage.modeling import (binary_report, chronological_split, clean_text,
                             keyword_baseline, pick_threshold)


def test_risk_rules():
    assert label_risk("Fraud or scam") == "high"
    assert label_risk("Unauthorized transactions or other transaction problem") == "high"
    assert label_risk("Incorrect information on your report") == "medium"
    assert label_risk("Getting a credit card") == "low"


def test_mapping_overrides_rules(tmp_path):
    f = tmp_path / "m.csv"
    f.write_text("product,issue,count,risk_group\nDebt collection,Fraud or scam,5,low\n"
                 "Mortgage,Closing on a mortgage,3,\n")
    m = load_mapping(f)
    assert label_risk("Fraud or scam", mapping=m, product="Debt collection") == "low"
    assert label_risk("Fraud or scam", mapping=m, product="Credit card") == "high"
    assert ("Mortgage", "Closing on a mortgage") not in m      # blank rows are ignored


def test_bad_mapping_value_rejected(tmp_path):
    f = tmp_path / "m.csv"
    f.write_text("product,issue,count,risk_group\nA,B,1,urgent\n")
    with pytest.raises(ValueError):
        load_mapping(f)


def test_product_groups():
    assert product_group("Credit card or prepaid card") == "cards"
    assert product_group("Student loan") == "loans"
    assert product_group("Credit reporting, credit repair services, or other personal consumer reports") == "credit_reporting"
    assert product_group("Something new") == "other"


def test_add_labels_columns():
    df = pd.DataFrame({"product": ["Mortgage"], "issue": ["Fraud or scam"], "sub_issue": [None]})
    out = add_labels(df)
    assert out.loc[0, "risk_group"] == "high" and out.loc[0, "product_group"] == "mortgage"


def test_clean_text_removes_redaction_marks():
    s = clean_text("I paid {$250.00} on XX/XX/2019 to XXXX bank.")
    assert "xxxx" not in s and "{$" not in s and "redacted" in s


def test_split_is_chronological_and_not_overlapping():
    rng = np.random.default_rng(1)
    d = pd.DataFrame({"date_received": pd.to_datetime("2020-01-01") + pd.to_timedelta(rng.integers(0, 900, 1000), unit="D")})
    tr, va, te = chronological_split(d)
    assert tr["date_received"].max() <= va["date_received"].min()
    assert va["date_received"].max() <= te["date_received"].min()
    assert len(tr) + len(va) + len(te) == 1000


def test_threshold_reaches_target_recall():
    rng = np.random.default_rng(2)
    y = rng.random(2000) < 0.2
    p = np.clip(y * 0.5 + rng.random(2000) * 0.5, 0, 1)
    thr = pick_threshold(y, p, 0.9)
    assert (p[y] >= thr).mean() >= 0.9


def test_keyword_baseline_and_report():
    flags = keyword_baseline(["someone stole it: identity theft", "fee on my statement"])
    assert list(flags) == [True, False]
    r = binary_report([True, True, False, False], [True, False, True, False])
    assert r["precision"] == 0.5 and r["recall"] == 0.5
