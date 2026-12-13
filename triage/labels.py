"""Label rules for the complaint triage project.

Two labels are built for every complaint:

  risk_group     high / medium / low   (how urgently a person should look at it)
  product_group  credit_reporting, debt_collection, cards, bank_accounts, ...

IMPORTANT: these labels are OUR definitions, built from the Product / Issue / Sub-issue
fields the consumer picked on the CFPB form. They are a proxy for urgency, not a legal
finding. You can override any (product, issue) pair in issue_mapping_template.csv.
"""
import re

import pandas as pd

RISK_LEVELS = ["low", "medium", "high"]

# High: fraud, theft and unauthorised activity.
# Deliberately NOT here: "Information belongs to someone else" (a credit-report mix-up,
# the single biggest sub-issue in the data). It is an accuracy problem, so it is medium.
_HIGH = re.compile(
    r"fraud|scam|identity theft|identity thief|unauthori[sz]ed|stolen|theft|phish|hack"
    r"|impersonat|not my (account|transaction)"
    r"|did not authori[sz]e|didn.t authori[sz]e"
    r"|(did not|didn.t) (apply|open)",
    re.I,
)
# Paid identity-theft / credit-monitoring products: the complaint is about billing,
# cancelling or advertising, not about a fraud happening to the person. Medium.
_PROTECTION_SERVICE = re.compile(r"monitoring|protection", re.I)
# Medium: disputes, errors, billing, collection pressure, access problems.
_MEDIUM = re.compile(
    r"dispute|incorrect|error|billing|charged|fee|interest rate|late|payment|struggl"
    r"|hardship|threat|harass|false statement|repeated|collect|closing|blocked|frozen"
    r"|denied|unable|investigation|improper|wrong|delay|not (receiv|credit)",
    re.I,
)


def label_risk(issue, sub_issue="", mapping=None, product=""):
    """Return high / medium / low for one complaint's issue fields."""
    if mapping is not None:
        hit = mapping.get((str(product), str(issue)))
        if hit in RISK_LEVELS:
            return hit
    text = f"{issue} {sub_issue}"
    if _PROTECTION_SERVICE.search(str(issue)):
        return "medium"
    if _HIGH.search(text):
        return "high"
    if _MEDIUM.search(text):
        return "medium"
    return "low"


def product_group(product):
    p = str(product).lower()
    if "credit report" in p or "credit repair" in p or "consumer report" in p:
        return "credit_reporting"
    if "debt collection" in p:
        return "debt_collection"
    if "credit card" in p or "prepaid" in p:
        return "cards"
    if "checking" in p or "savings" in p or "bank account" in p:
        return "bank_accounts"
    if "mortgage" in p:
        return "mortgage"
    if "money transfer" in p or "virtual currency" in p or "money service" in p:
        return "money_transfer"
    if "loan" in p or "lease" in p:
        return "loans"
    return "other"


def load_mapping(path):
    """Read issue_mapping_template.csv -> {(product, issue): risk_group} for filled rows."""
    m = pd.read_csv(path, dtype=str).fillna("")
    m["risk_group"] = m["risk_group"].str.strip().str.lower()
    bad = sorted(set(m["risk_group"]) - set(RISK_LEVELS) - {""})
    if bad:
        raise ValueError(f"risk_group must be high, medium or low. Found: {bad}")
    m = m[m["risk_group"] != ""]
    return {(r.product, r.issue): r.risk_group for r in m.itertuples()}


def add_labels(df, mapping=None):
    """Add risk_group and product_group columns to a complaints DataFrame."""
    df = df.copy()
    for c in ("product", "issue", "sub_issue"):
        df[c] = df[c].fillna("").astype(str)
    combos = df[["product", "issue", "sub_issue"]].drop_duplicates().copy()
    combos["risk_group"] = [
        label_risk(i, s, mapping, p)
        for p, i, s in zip(combos["product"], combos["issue"], combos["sub_issue"])
    ]
    df = df.merge(combos, on=["product", "issue", "sub_issue"], how="left")
    df["product_group"] = df["product"].map(product_group)
    return df
