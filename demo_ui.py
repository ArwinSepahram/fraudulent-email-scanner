# Author: Arwin Sepahram 
#Date last edited: August 1
import re
import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODEL_PATH = "FINAL_tfidf_logreg.joblib"
model = joblib.load(MODEL_PATH)

st.title("Fraudulent-E-Mail / SMS Detector")
st.write("Enter any text message below and press **Detect**.")

@st.cache_data(show_spinner=False)
def make_flags(txt: str) -> dict[str, int]:
    return {
        "url":   int(bool(re.search(r"http[s]?://|www\.", txt, re.I))),
        "email": int(bool(re.search(r"@\w+\.", txt))),
        "phone": int(bool(re.search(r"\d{3}[-.\s]?\d{3}[-.\s]?\d{4}", txt)))
    }

msg = st.text_area("Message", height=150, placeholder="Paste e-mail or SMS here…")
if st.button("Detect") and msg.strip():
    flags = make_flags(msg)
    row   = pd.DataFrame([{"text": msg, **flags}])

    proba = model.predict_proba(row)[0]
    pred  = model.classes_[np.argmax(proba)]
    conf  = proba.max()

    # display results
    max_idx = proba.argmax()
    max_p   = proba[max_idx]
    col1, col2 = st.columns([2, 1])
    
    if max_p < 0.50:
        # sort classes by prob descending
        top2 = sorted(zip(model.classes_, proba), key=lambda t: t[1], reverse=True)[:2]
        st.warning("Low model confidence; showing two best guesses:")
        for cls, p in top2:
            st.write(f"- **{cls}**  ->  {p:.2f}")
    else:
        col1, col2 = st.columns([2, 1])
        with col1:
            st.subheader(f"Prediction:  **{pred.upper()}**")
        with col2:
            st.metric(label="Confidence", value=f"{conf:.2f}")

    st.write("---")

    st.markdown("**Detected structural flags**")
    st.json(flags)
