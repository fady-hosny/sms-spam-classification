"""SMS spam classifier demo.

Type a message, press Classify, and see the label the model predicts, the
probability it assigns to each class, and the cleaned text it actually used.

Run locally with:  streamlit run app/app.py
"""

import sys
from pathlib import Path

import joblib
import streamlit as st

# The app lives in app/, so make the helper module importable however it is launched.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from spam_text import clean_text, ensure_nltk_data  # noqa: E402

MODEL_PATH = Path(__file__).resolve().parent / "spam_model.joblib"

st.set_page_config(page_title="SMS Spam Classifier", page_icon="✉️", layout="centered")


@st.cache_resource
def load_artifact(path: Path):
    """Load the fitted vectorizer and classifier once per app process."""
    ensure_nltk_data()
    return joblib.load(path)


artifact = load_artifact(MODEL_PATH)
vectorizer = artifact["vectorizer"]
model = artifact["model"]
meta = artifact["meta"]

st.title("SMS Spam Classifier")
st.write(
    "TF-IDF + Multinomial Naive Bayes, trained on the SMS Spam Collection "
    f"({meta['train_messages']:,} training messages)."
)
st.markdown(
    '<p dir="rtl" style="text-align: right; font-size: 0.9rem; color: #666;">'
    "اكتب رسالة SMS واضغط صنّف — هتعرف إذا كانت سبام ولا رسالة عادية."
    "</p>",
    unsafe_allow_html=True,
)

message = st.text_area(
    "Message / الرسالة",
    height=120,
    placeholder="e.g. Congratulations! You have won a £1000 cash prize. Call 09061701461 now to claim.",
)

if st.button("Classify / صنّف", type="primary"):
    raw = message.strip()

    if not raw:
        st.info("Type a message first. / اكتب رسالة الأول.")
    else:
        cleaned = clean_text(raw)

        if not cleaned.strip():
            st.warning(
                "Nothing to classify: after cleaning, only punctuation, digits or "
                "common words were left. / مفيش كلام يتصنّف بعد التنظيف."
            )
        else:
            features = vectorizer.transform([cleaned])

            if features.nnz == 0:
                st.warning(
                    "None of these words appear in the training data, so the model has "
                    "nothing to go on. / الكلام ده ما ظهرش في بيانات التدريب، فالموديل "
                    "مالوش أساس يحكم."
                )
                st.code(cleaned, language=None)
            else:
                probabilities = model.predict_proba(features)[0]
                classes = list(model.classes_)
                p_spam = float(probabilities[classes.index("spam")])
                p_ham = float(probabilities[classes.index("ham")])

                if p_spam >= 0.5:
                    st.error(f"SPAM — {p_spam:.1%}")
                    st.caption("سبام")
                else:
                    st.success(f"HAM — {p_ham:.1%}")
                    st.caption("رسالة عادية")

                col_spam, col_ham = st.columns(2)
                col_spam.metric("P(spam)", f"{p_spam:.2%}")
                col_ham.metric("P(ham)", f"{p_ham:.2%}")

                st.write("**Cleaned text the model saw**")
                st.code(cleaned, language=None)

st.divider()
st.caption(
    f"Held-out test set ({meta['test_messages']:,} messages, spam as the positive class): "
    f"accuracy {meta['metrics']['accuracy']:.4f}, precision {meta['metrics']['precision']:.4f}, "
    f"recall {meta['metrics']['recall']:.4f}, F1 {meta['metrics']['f1']:.4f}. "
    "The training messages are English and date from before 2011, so a modern or "
    "non-English message may be classified badly."
)
