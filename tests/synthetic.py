"""Made-up data in the CFPB file layout. Used only to test that the code runs.

The numbers it produces mean nothing about real complaints.
"""
import numpy as np
import pandas as pd

FRAUD = "someone opened account in my name identity stolen fraud scam unauthorized transaction never applied".split()
BILL = "charged fee twice statement dispute incorrect amount late payment error balance".split()
OTHER = "question information address website rate update copy letter form phone call".split()
NOISE = "the bank company told me they said then because still have been when please".split()

ISSUES = {
    "high": [("Credit card or prepaid card", "Fraud or scam"),
             ("Checking or savings account", "Unauthorized transactions or other transaction problem")],
    "medium": [("Credit reporting, credit repair services, or other personal consumer reports",
                "Incorrect information on your report"),
               ("Debt collection", "Attempts to collect debt not owed")],
    "low": [("Mortgage", "Applying for a mortgage or refinancing"),
            ("Checking or savings account", "Managing an account")],
}
WORDS = {"high": FRAUD, "medium": BILL, "low": OTHER}


def make_cfpb_csv(path, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    levels = rng.choice(["high", "medium", "low"], size=n, p=[0.15, 0.35, 0.5])
    rows = []
    for k, lvl in enumerate(levels):
        product, issue = ISSUES[lvl][rng.integers(len(ISSUES[lvl]))]
        words = list(rng.choice(WORDS[lvl], 8)) + list(rng.choice(NOISE, 12))
        if rng.random() < 0.2:                       # some overlap so it is not trivial
            words += list(rng.choice(WORDS[rng.choice(["high", "medium", "low"])], 4))
        rng.shuffle(words)
        text = "I am writing because " + " ".join(words) + " XXXX {$25.00} please help me with this."
        date = pd.Timestamp("2019-01-01") + pd.Timedelta(days=int(rng.integers(0, 1800)))
        rows.append({"Date received": date.strftime("%Y-%m-%d"), "Product": product,
                     "Sub-product": "n/a", "Issue": issue, "Sub-issue": "n/a",
                     "Consumer complaint narrative": text if rng.random() > 0.2 else "",
                     "Company": "Test Bank", "Complaint ID": str(1000000 + k)})
    pd.DataFrame(rows).to_csv(path, index=False)
    return path
