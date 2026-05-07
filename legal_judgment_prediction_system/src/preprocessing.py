# ============================================================
# Legal Judgment Prediction System
# Module: src/preprocessing.py
# Purpose: Clean and normalise raw legal case text before
#          embedding generation or model training.
# ============================================================

"""
Preprocessing pipeline for legal case text.

Steps applied in order
──────────────────────
1.  Drop rows with missing case_text or label
2.  Remove duplicate cases (by case_id or exact text match)
3.  Lowercase
4.  Remove URLs, email addresses
5.  Remove special characters / punctuation (keep letters & spaces)
6.  Tokenise
7.  Remove English stopwords + domain-specific legal stopwords
8.  Lemmatise tokens (WordNetLemmatizer)
9.  Reconstruct cleaned text
10. Drop rows whose cleaned text is too short (< min_text_length chars)
"""

import re
import sys
import os
from pathlib import Path
from typing import Optional

import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Project imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import PATHS, PREPROCESS
from src.logger import logger

# ── NLTK one-time downloads ───────────────────────────────────
def _download_nltk_resources() -> None:
    """Download required NLTK corpora if not already present."""
    if os.getenv("NLTK_AUTO_DOWNLOAD", "false").lower() != "true":
        return

    resources = [
        ("corpora/stopwords",      "stopwords"),
        ("corpora/wordnet",        "wordnet"),
        ("corpora/omw-1.4",        "omw-1.4"),
        ("tokenizers/punkt",       "punkt"),
        ("tokenizers/punkt_tab",   "punkt_tab"),
    ]
    for check_path, pkg_id in resources:
        try:
            nltk.data.find(check_path)
        except LookupError:
            try:
                logger.info(f"Downloading NLTK resource: {pkg_id}")
                nltk.download(pkg_id, quiet=True)
            except Exception as exc:
                logger.warning(f"Skipping NLTK download for {pkg_id}: {exc}")

_download_nltk_resources()

# ── Module-level singletons (created once) ───────────────────
_lemmatizer = WordNetLemmatizer()
def _load_stop_words() -> set[str]:
    """Load stopwords with a safe fallback for restricted environments."""
    try:
        english_stopwords = set(stopwords.words("english"))
    except (LookupError, PermissionError, OSError) as exc:
        logger.warning(f"Falling back to built-in stopwords: {exc}")
        english_stopwords = {
            "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
            "has", "he", "in", "is", "it", "its", "of", "on", "that", "the",
            "to", "was", "were", "will", "with",
        }
    return english_stopwords | set(PREPROCESS.legal_stopwords)


_stop_words: set = _load_stop_words()


# ─────────────────────────────────────────────────────────────
# Private helpers
# ─────────────────────────────────────────────────────────────

def _remove_urls(text: str) -> str:
    """Strip http/https URLs and bare www addresses."""
    return re.sub(r"https?://\S+|www\.\S+", " ", text)


def _remove_emails(text: str) -> str:
    """Strip email addresses."""
    return re.sub(r"\S+@\S+", " ", text)


def _remove_special_chars(text: str) -> str:
    """Keep only alphabetic characters and whitespace."""
    return re.sub(r"[^a-zA-Z\s]", " ", text)


def _collapse_whitespace(text: str) -> str:
    """Replace multiple consecutive spaces / newlines with a single space."""
    return re.sub(r"\s+", " ", text).strip()


def _tokenise(text: str) -> list[str]:
    """Simple whitespace tokenisation (fast; NLTK punkt optional)."""
    return text.split()


def _remove_stopwords(tokens: list[str]) -> list[str]:
    """Remove English and legal-domain stopwords."""
    return [t for t in tokens if t not in _stop_words]


def _lemmatise(tokens: list[str]) -> list[str]:
    """Lemmatise each token to its base form."""
    return [_lemmatizer.lemmatize(t) for t in tokens]


# ─────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────

def clean_text(
    text: str,
    remove_stopwords: bool = PREPROCESS.remove_stopwords,
    lemmatize: bool = PREPROCESS.lemmatize,
) -> str:
    """
    Apply the full cleaning pipeline to a single text string.

    Parameters
    ----------
    text : str
        Raw legal case text.
    remove_stopwords : bool
        Whether to strip stopwords (default from config).
    lemmatize : bool
        Whether to apply lemmatisation (default from config).

    Returns
    -------
    str
        Cleaned, normalised text.
    """
    if not isinstance(text, str) or not text.strip():
        return ""

    text = text.lower()
    text = _remove_urls(text)
    text = _remove_emails(text)
    text = _remove_special_chars(text)
    text = _collapse_whitespace(text)

    tokens = _tokenise(text)

    if remove_stopwords:
        tokens = _remove_stopwords(tokens)

    if lemmatize:
        tokens = _lemmatise(tokens)

    return " ".join(tokens)


def preprocess_dataframe(
    df: pd.DataFrame,
    text_col: str = "case_text",
    label_col: str = "label",
    id_col: str = "case_id",
) -> pd.DataFrame:
    """
    Clean an entire DataFrame of legal cases.

    Steps
    -----
    - Drop rows missing text or label
    - Deduplicate by case_id (keep first) then by exact text (keep first)
    - Apply clean_text() to each row
    - Drop rows whose cleaned text is below the minimum length threshold

    Parameters
    ----------
    df : pd.DataFrame
        Raw DataFrame loaded from cases.csv.
    text_col : str
        Name of the column containing case text.
    label_col : str
        Name of the target label column.
    id_col : str
        Name of the case identifier column.

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame with an added `cleaned_text` column.
    """
    original_len = len(df)
    logger.info(f"Starting preprocessing — {original_len} rows loaded")

    # 1. Drop rows with missing critical fields
    df = df.dropna(subset=[text_col, label_col]).copy()
    logger.debug(f"After dropping nulls: {len(df)} rows")

    # 2. Remove duplicate case_ids (keep first occurrence)
    if id_col in df.columns:
        before = len(df)
        df = df.drop_duplicates(subset=[id_col], keep="first")
        logger.debug(f"Removed {before - len(df)} duplicate case IDs")

    # 3. Remove rows with identical raw text
    before = len(df)
    df = df.drop_duplicates(subset=[text_col], keep="first")
    logger.debug(f"Removed {before - len(df)} duplicate texts")

    # 4. Apply cleaning pipeline
    logger.info("Applying text cleaning pipeline …")
    df["cleaned_text"] = df[text_col].apply(clean_text)

    # 5. Drop rows whose cleaned text is too short
    min_len = PREPROCESS.min_text_length
    before = len(df)
    df = df[df["cleaned_text"].str.len() >= min_len]
    logger.debug(f"Removed {before - len(df)} rows below min_text_length={min_len}")

    # 6. Normalise label strings to lowercase, strip whitespace
    df[label_col] = df[label_col].str.strip().str.lower()

    df = df.reset_index(drop=True)
    logger.success(
        f"Preprocessing complete — {original_len} → {len(df)} rows kept"
    )
    return df


def load_and_preprocess(
    csv_path: Optional[Path] = None,
    save: bool = True,
) -> pd.DataFrame:
    """
    Convenience function: load cases.csv, preprocess, optionally save result.

    Parameters
    ----------
    csv_path : Path, optional
        Override the default data path from config.
    save : bool
        If True, write the processed DataFrame to data/processed_cases.csv.

    Returns
    -------
    pd.DataFrame
        Fully cleaned DataFrame.
    """
    path = csv_path or PATHS.cases_csv
    logger.info(f"Loading dataset from {path}")
    df = pd.read_csv(path)

    df = preprocess_dataframe(df)

    if save:
        out = PATHS.processed_csv
        df.to_csv(out, index=False)
        logger.info(f"Processed dataset saved → {out}")

    return df


# ─────────────────────────────────────────────────────────────
# CLI entrypoint
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df = load_and_preprocess()
    print(df[["case_id", "label", "cleaned_text"]].head())
    print(f"\nLabel distribution:\n{df['label'].value_counts()}")
