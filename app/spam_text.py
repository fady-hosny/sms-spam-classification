"""Text cleaning for the SMS spam demo.

The function below is a byte-for-byte copy of the `clean_text` cell in
notebooks/sms_spam_classification.ipynb. The saved model only knows about text
that went through this exact cleaning, so keep the two in sync.
"""

import re
import string

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

_lemmatizer = WordNetLemmatizer()
_stop_words = None
_punctuation_table = str.maketrans("", "", string.punctuation)

NLTK_PACKAGES = ("stopwords", "wordnet", "omw-1.4")


def ensure_nltk_data():
    """Download the NLTK packages the cleaner needs (no-op once they exist)."""
    for resource in NLTK_PACKAGES:
        try:
            nltk.data.find(f"corpora/{resource}")
        except LookupError:
            nltk.download(resource, quiet=True)


def _stop_words_set():
    global _stop_words
    if _stop_words is None:
        ensure_nltk_data()
        _stop_words = set(stopwords.words("english"))
    return _stop_words


def clean_text(text):
    """Lower-case, mask links/emails/numbers, remove punctuation, stopwords and lemmatise."""
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " url ", text)
    text = re.sub(r"\S+@\S+", " email ", text)
    text = re.sub(r"\d+", " number ", text)
    text = text.translate(_punctuation_table)

    stop_words = _stop_words_set()
    tokens = text.split()
    tokens = [lemmatizer_lemma(token) for token in tokens if token not in stop_words]
    return " ".join(tokens)


def lemmatizer_lemma(token):
    return _lemmatizer.lemmatize(token)
