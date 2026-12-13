"""Streamlit app: complaint triage.   Run:  streamlit run app.py"""
import json
import os

import joblib
import pandas as pd
import streamlit as st

from triage.modeling import clean_text, contributions

MODELS = "models"
OUT = "out"

st.set_page_config(page_title="Complaint triage", page_icon="📬", layout="wide")

LOGO = (
    '<svg width="60" height="60" viewBox="0 0 60 60" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<rect x="3" y="6" width="42" height="32" rx="9" fill="#1f6feb"/>'
    '<path d="M13 37 L13 49 L27 37 Z" fill="#1f6feb"/>'
    '<rect x="12" y="15" width="26" height="4" rx="2" fill="#fff"/>'
    '<rect x="12" y="23" width="19" height="4" rx="2" fill="#fff" opacity=".8"/>'
    '<rect x="12" y="31" width="11" height="4" rx="2" fill="#fff" opacity=".6"/>'
    '<circle cx="44" cy="39" r="9.5" fill="#fff" stroke="#14213d" stroke-width="3.2"/>'
    '<line x1="51" y1="46" x2="57" y2="52" stroke="#14213d" stroke-width="3.8" stroke-linecap="round"/>'
    '</svg>'
)
st.markdown(
    f'<div style="display:flex;align-items:center;gap:16px;margin-bottom:4px">{LOGO}'
    '<div><div style="font-size:2.3rem;font-weight:800;line-height:1.1;color:#14213d">Complaint triage</div>'
    '<div style="color:#4a5b78;font-size:1.02rem;margin-top:4px">Read the urgent ones first.</div></div></div>',
    unsafe_allow_html=True,
)
st.write(
    "People write to financial regulators about money problems every day. Some of those letters describe "
    "fraud or identity theft and should not wait in the pile. This demo shows how a text model can help a "
    "person decide **what to read first**. It never decides anything by itself."
)
s1, s2, s3 = st.columns(3)
for col, num, head, body in (
    (s1, "1", "Pick or paste a complaint", "Use an example, or paste your own text (no real personal details)."),
    (s2, "2", "See its review priority", "The model scores how much it looks like a fraud or identity-theft complaint."),
    (s3, "3", "A person decides", "The score only orders the pile. Every flagged complaint still needs a human."),
):
    with col:
        with st.container(border=True):
            st.markdown(f"**{num}. {head}**")
            st.caption(body)

# Plain-English meaning and colour for each review tier (label text always shown, not colour alone).
TIERS = {
    "top_2pct": ("Read this one first", "#b42318", "#fdecea"),
    "top_5pct": ("Read soon", "#b54708", "#fef3e2"),
    "top_10pct": ("Worth a look", "#8a6a00", "#fdf6d8"),
    "low": ("Can wait", "#3b5b8a", "#e8f0fb"),
    "none": ("Routine", "#2f6b4f", "#e6f4ec"),
}


def tier_card(label, key, p_high):
    """A coloured card that says in plain words what the tier means."""
    words, ink, bg = TIERS[key if key in TIERS else "none"]
    st.markdown(
        f'<div style="border-left:6px solid {ink};background:{bg};border-radius:10px;padding:14px 18px;margin:6px 0 12px">'
        f'<div style="font-size:.78rem;letter-spacing:.08em;text-transform:uppercase;color:{ink};font-weight:700">'
        f'Review priority: {label}</div>'
        f'<div style="font-size:1.45rem;font-weight:800;color:#14213d">{words}</div>'
        f'<div style="color:#4a5b78;font-size:.9rem">High-risk score {p_high:.2f}</div></div>',
        unsafe_allow_html=True,
    )


def plain(text):
    """Escape characters Streamlit would read as formatting (for example $ becomes maths)."""
    for ch in "\\`*_{}[]()#+!$<>|~":
        text = text.replace(ch, "\\" + ch)
    return text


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
        return "Low priority", "low"
    return "Not flagged", "none"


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
    choice = st.selectbox("Try an example", list(examples))
    text = st.text_area("Complaint text", value=examples[choice], height=180,
                        placeholder="Paste a consumer complaint here")
    if st.button("Rate complaint", type="primary") and text.strip():
        cleaned = clean_text(text)
        probs = dict(zip(classes, risk.predict_proba([cleaned])[0]))
        p_high = probs["high"]
        tier, tier_key = priority(p_high, meta)
        tier_card(tier, tier_key, p_high)
        c1, c2 = st.columns(2)
        c1.metric("Likely product group", prod.predict([cleaned])[0].replace("_", " "))
        c2.metric("High-risk score (0 to 1)", f"{p_high:.2f}")
        with st.expander("Score for each risk group"):
            st.write({k: round(float(v), 3) for k, v in probs.items()})
        results = load_test_results().get(tier_key) if tier_key in ("top_2pct", "top_5pct", "top_10pct") else None
        if results:
            st.caption(f"On the test set, complaints in the {tier.lower()} by score were truly high risk "
                       f"{results['precision'] * 100:.0f}% of the time "
                       f"({results['lift_vs_random']:.1f} times better than reading at random).")
        elif tier_key == "low":
            st.caption(f"Above the cut-off that catches about {int(meta['target_recall'] * 100)}% of "
                       "high-risk complaints, but outside the top 10%. Most complaints at this level "
                       "are not high risk.")
        else:
            st.caption("Below the flag cut-off.")
        st.caption("The score ranks complaints for a person to review. It is not a decision.")
        st.subheader("Which words pushed the score up")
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
        st.write(f"Showing the {len(view)} highest-scoring test complaints. "
                 "These are real public complaints from the part of the data the model never trained on.")
        st.markdown("#### The first five a reviewer would open")
        for _, row in view.head(5).iterrows():
            with st.container(border=True):
                st.markdown(f"**{plain(str(row['product_group']).replace('_', ' ').title())}: {plain(str(row['issue']))}**")
                st.caption(f"Score {row['p_high']:.2f}. Category the consumer chose: {row['risk_true']} risk.")
                st.markdown(plain(str(row["narrative_snippet"])))
        st.markdown("#### Full list")
        st.dataframe(view[["p_high", "product_group", "issue", "risk_true", "narrative_snippet"]],
                     hide_index=True)
        st.caption("risk_true is our label, built from the category the consumer picked. It is a proxy, "
                   "not a finding that fraud happened.")

with tab3:
    a, b = st.columns(2)
    with a:
        with st.container(border=True):
            st.markdown("**Where the data comes from**")
            st.write("The public Consumer Complaint Database of the US Consumer Financial Protection Bureau. "
                     "Only complaints where the consumer chose to share their text are used.")
        with st.container(border=True):
            st.markdown("**How the model reads a complaint**")
            st.write("It counts words and short phrases (TF-IDF) and weighs them with logistic regression, "
                     "compared against a simple keyword rule. It is trained on earlier complaints and tested "
                     "on later ones.")
    with b:
        with st.container(border=True):
            st.markdown("**What “high risk” means here**")
            st.write("Our own definition: fraud, scam, identity theft or unauthorised activity, taken from the "
                     "product and issue the consumer selected. It is a stand-in for urgency, not a legal finding.")
        with st.container(border=True):
            st.markdown("**What it cannot do**")
            st.write("It is a ranking aid, not a fraud detector. Data is US, not UK regulation. Texts have "
                     "redaction marks, and results depend on how the labels were defined. A person should check "
                     "every flagged complaint.")

st.divider()
st.caption(
    "Data: public CFPB Consumer Complaint Database (consumerfinance.gov). An independent portfolio project by "
    "Ayush Zode, not affiliated with or endorsed by the CFPB. Demo only: not for real complaints. "
    "[Code on GitHub](https://github.com/ayushszode/cfpb-complaint-triage)"
)
