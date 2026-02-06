import unicodedata
import re

# Optional translation support (fails gracefully)
try:
    from deep_translator import GoogleTranslator
    HAS_TRANSLATOR = True
except ImportError:
    HAS_TRANSLATOR = False


def normalize_text(text):
    """
    Canonical text normalization.
    Removes accents, enforces ASCII + UPPER.
    """
    if not isinstance(text, str):
        text = str(text) if text is not None else ""

    text = unicodedata.normalize("NFD", text)
    text = text.encode("ascii", "ignore").decode("utf-8")
    return text.strip().upper()


def clean_text(text):
    """
    Minimal cleaning aligned with FAISS corpus.
    """
    return normalize_text(text)


def calculate_lexical_score(query_text, candidate_text):
    """
    Jaccard similarity over normalized tokens.
    """
    q_tokens = set(normalize_text(query_text).split())
    c_tokens = set(normalize_text(candidate_text).split())

    if not q_tokens:
        return 0.0

    return len(q_tokens & c_tokens) / len(q_tokens)


def contains_chinese(text):
    """
    Detects CJK characters.
    """
    if not isinstance(text, str):
        return False
    return bool(re.search(r"[\u4e00-\u9fff]", text))


def translate_if_needed(text):
    """
    Translates to English only if CJK characters are detected.
    Fails silently.
    """
    if not text or not isinstance(text, str):
        return text

    if not HAS_TRANSLATOR:
        return text

    if contains_chinese(text):
        try:
            return GoogleTranslator(source="auto", target="en").translate(text)
        except Exception:
            return text

    return text


def prepare_text_for_embedding(text):
    """
    FINAL entry point for model input.
    Translation → normalization.
    """
    text = translate_if_needed(text)
    return clean_text(text)





