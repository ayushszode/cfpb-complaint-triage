"""Streamlit app: complaint triage.   Run:  streamlit run app.py"""
import json
import os

import joblib
import pandas as pd
import streamlit as st

from triage.modeling import clean_text, contributions

MODELS = "models"
OUT = "out"

st.set_page_config(page_title="Complaint triage", layout="wide")
st.title("Complaint triage")
st.caption("Ranks consumer financial complaints so a person can review the riskiest first. "
           "It is a triage aid, not a legal decision.")


@st.cache_resource
def load_models():
    risk = joblib.load(os.path.join(MODELS, "risk_model.joblib"))
    prod = joblib.load(os.path.join(MODELS, "product_model.joblib"))
    with open(os.path.join(MODELS, "threshold.json")) as f:
        meta = json.load(f)
    return risk, prod, meta


@st.cache_data
def load_test_results():
    """Test-set results from 03_train.py, used to explain what each priority tier means."""
    path = os.path.join(OUT, "metrics.json")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f).get("ranking_test", {}).get("review_queue", {})


def priority(p_high, meta):
    """Turn a score into a review tier. Cut-offs were chosen on validation data."""
    cuts = meta.get("queue_cutoffs", {})
    for key, label in (("top_2pct", "Top 2%"), ("top_5pct", "Top 5%"), ("top_10pct", "Top 10%")):
        if key in cuts and p_high >= cuts[key]:
            return label, key
    if p_high >= meta["threshold"]:
        return "Low priority", None
    return "Not flagged", None


@st.cache_data
def load_scored():
    """Full scored file if present, otherwise the small review-queue file that ships with the repo."""
    for name in ("scored_complaints.csv", "review_queue_test.csv"):
        path = os.path.join(OUT, name)
        if os.path.exists(path):
            return pd.read_csv(path, parse_dates=["date_received"])
    return None


if not os.path.exists(os.path.join(MODELS, "risk_model.joblib")):
    st.error("No trained model found. Run 03_train.py first.")
    st.stop()

try:
    risk, prod, meta = load_models()
except Exception as err:  # most often: scikit-learn version differs from the one used to train
    st.error("The saved model could not be loaded. Retrain it (about 2 minutes) with: "
             "python 03_train.py --labelled out/labelled.csv.gz --out-dir out --models-dir models")
    st.caption(f"Details: {type(err).__name__}: {err}")
    st.stop()
classes = list(meta["classes"])

tab1, tab2, tab3 = st.tabs(["Rate a complaint", "Review queue", "How it works and limits"])

with tab1:
    examples = {
        "Pick an example": "",
        "Account opened in my name": "Someone opened a credit card in my name. I never applied and "
                                     "I only found out when a collector called me about the debt.",
        "Fee dispute": "I was charged a late fee on my statement even though I paid on time. "
                       "I have asked the bank twice to correct the amount.",
        "General question": "I would like to know how to update my address and what documents "
                            "I need to send to your office.",
    }
    choice = st.selectbox("Example", list(examples))
    text = st.text_area("Complaint text", value=examples[choice], height=180,
                        placeholder="Paste a consumer complaint here")
    if st.button("Rate complaint") and text.strip():
        cleaned = clean_text(text)
        probs = dict(zip(classes, risk.predict_proba([cleaned])[0]))
        p_high = probs["high"]
        tier, tier_key = priority(p_high, meta)
        c1, c2, c3 = st.columns(3)
        c1.metric("High-risk score", f"{p_high:.2f}")
        c2.metric("Review priority", tier)
        c3.metric("Likely product group", prod.predict([cleaned])[0].replace("_", " "))
        st.write("Score by group:",
                 {k: round(float(v), 3) for k, v in probs.items()})
        results = load_test_results().get(tier_key) if tier_key else None
        if results:
            st.caption(f"On the test set, complaints in the {tier.lower()} by score were truly high risk "
                       f"{results['precision'] * 100:.0f}% of the time "
                       f"({results['lift_vs_random']:.1f} times better than reading at random).")
        elif tier == "Low priority":
            st.caption(f"Above the cut-off that catches about {int(meta['target_recall'] * 100)}% of "
                       "high-risk complaints, but outside the top 10%. Most complaints at this level "
                       "are not high risk.")
        else:
            st.caption("Below the flag cut-off.")
        st.caption("The score ranks complaints for a person to review. It is not a decision.")
        st.subheader("Words that raised the high-risk score")
        words = contributions(risk, text, "high")
        if len(words):
            st.bar_chart(words.set_index("term"))
        else:
            st.write("No words in this text pushed the score towards high risk.")

with tab2:
    scored = load_scored()
    if scored is None:
        st.info("Run 03_train.py to create out/review_queue_test.csv.")
    else:
        view = scored[scored["split"] == "test"]
        groups = sorted(view["product_group"].unique())
        pick = st.multiselect("Product group", groups, default=groups)
        only_flagged = st.checkbox("Flagged only", value=True)
        view = view[view["product_group"].isin(pick)]
        if only_flagged:
            view = view[view["flagged"] == 1]
        view = view.sort_values("p_high", ascending=False).head(200)
        st.write(f"Showing the {len(view)} highest-scoring test complaints.")
        st.dataframe(view[["p_high", "product_group", "issue", "risk_true", "narrative_snippet"]],
                     hide_index=True)

with tab3:
    st.markdown(
        """
**Data:** public CFPB Consumer Complaint Database (US). Only complaints where the consumer
chose to share their text are used.

**Labels:** the risk group (high, medium, low) is *our definition*, built from the product and
issue fields the consumer selected. It is a proxy for urgency, not a legal finding.

**Model:** TF-IDF word features with logistic regression, compared with a simple keyword rule.
Trained on earlier complaints and tested on later ones. The flag cut-off is chosen on
validation data and then applied unchanged to the test data.

**Limits:** US data, not UK regulation. The text has redaction marks. Results depend on how the
labels were defined. A person should check every flagged complaint.
        """
    )
