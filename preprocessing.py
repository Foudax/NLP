
"""Text cleaning shared by the training notebook and Streamlit app."""
from __future__ import annotations

import html
import re
from functools import lru_cache

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import RegexpTokenizer

_NEGATIONS = {"not", "no", "nor", "never", "cannot"}
_TOKENIZER = RegexpTokenizer(r"[a-z]+")
_LEMMATIZER = WordNetLemmatizer()
_STOP_WORDS = None


def ensure_nltk_resources() -> None:
    """Download the small NLTK resources needed for preprocessing once."""
    resources = [
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
    ]
    for resource_path, package in resources:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            nltk.download(package, quiet=True)


def _get_stop_words():
    global _STOP_WORDS
    if _STOP_WORDS is None:
        ensure_nltk_resources()
        _STOP_WORDS = set(stopwords.words("english")) - _NEGATIONS
        _STOP_WORDS.discard("cannot")
    return _STOP_WORDS


@lru_cache(maxsize=100_000)
def preprocess_text(text: str) -> str:
    """Clean one tweet for the RNN/LSTM branch (not for BERT)."""
    if not isinstance(text, str):
        text = "" if text is None else str(text)

    text = html.unescape(text).lower()

    # Expand contractions when the optional package is installed.
    try:
        import contractions
        text = contractions.fix(text)
    except Exception:
        pass

    # Convert emojis to readable words before removing punctuation.
    try:
        import emoji
        text = emoji.demojize(text, delimiters=(" ", " "))
    except Exception:
        pass

    text = re.sub(r"<[^>]+>", " ", text)                 # HTML tags
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)   # URLs
    text = re.sub(r"@\w+", " ", text)                    # user mentions
    text = re.sub(r"#([a-z0-9_]+)", r"\1", text)         # keep hashtag word
    text = re.sub(r"[^a-z\s]", " ", text)                # numbers/punctuation
    text = re.sub(r"\s+", " ", text).strip()

    tokens = _TOKENIZER.tokenize(text)
    stops = _get_stop_words()
    tokens = [
        _LEMMATIZER.lemmatize(token)
        for token in tokens
        if token not in stops or token in _NEGATIONS
    ]
    return " ".join(tokens)
