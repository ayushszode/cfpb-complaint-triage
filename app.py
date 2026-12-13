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
def load_scored():
    path = os.path.join(OUT, "scored_complaints.csv")
    return pd.read_csv(path, parse_dates=["date_received"]) if os.path.exists(path) else None


if not os.path.exists(os.path.join(MODELS, "risk_model.joblib")):
    st.error("No trained model found. Run 03_train.py first.")
    st.stop()

risk, prod, meta = load_models()
classes = list(meta["classes"])
threshold = meta["threshold"]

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
        flagged = p_high >= threshold
        c1, c2, c3 = st.columns(3)
        c1.metric("High-risk score", f"{p_high:.2f}")
        c2.metric("Flag for review", "Yes" if flagged else "No")
        c3.metric("Likely product group", prod.predict([cleaned])[0].replace("_", " "))
        st.write("Score by group:",
                 {k: round(float(v), 3) for k, v in probs.items()})
        st.caption(f"Flag cut-off: {threshold:.2f} (chosen on validation data to catch about "
                   f"{int(meta['target_recall'] * 100)}% of high-risk complaints).")
        st.subheader("Words that raised the high-risk score")
        words = contributions(risk, text, "high")
        if len(words):
            st.bar_chart(words.set_index("term"))
        else:
            st.write("No words in this text pushed the score towards high risk.")

with tab2:
    scored = load_scored()
    if scored is None:
        st.info("Run 03_train.py to create out/scored_complaints.csv.")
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
                     use_container_width=True, hide_index=True)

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
