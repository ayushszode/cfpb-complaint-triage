"""Rules checked against real CFPB issue / sub-issue wording."""
from triage.labels import label_risk


def test_credit_report_mixup_is_not_high():
    assert label_risk("Incorrect information on your report", "Information belongs to someone else") == "medium"


def test_real_fraud_is_high():
    assert label_risk("Fraud or scam", "") == "high"
    assert label_risk("Attempts to collect debt not owed", "Debt was result of identity theft") == "high"
    assert label_risk("Getting a credit card", "Card opened as result of identity theft or fraud") == "high"
    assert label_risk("Unauthorized transactions or other transaction problem", "") == "high"
    assert label_risk("Received a loan you didn't apply for", "") == "high"


def test_protection_service_billing_is_medium():
    assert label_risk("Credit monitoring or identity theft protection services",
                      "Problem canceling credit monitoring or identify theft protection service") == "medium"
    assert label_risk("Identity theft protection or other monitoring services", "Billing dispute for services") == "medium"


def test_mapping_still_overrides():
    m = {("P", "Fraud or scam"): "low"}
    assert label_risk("Fraud or scam", "", m, "P") == "low"
