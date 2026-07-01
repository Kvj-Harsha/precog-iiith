"""
preprocessing.py

Utilities for cleaning Project Gutenberg books and preparing
a paragraph-level corpus for downstream NLP experiments.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import List, Dict, Optional

import spacy


# ---------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------

def load_book(path: str | Path) -> str:
    """
    Load a UTF-8 encoded text file.

    Parameters
    ----------
    path : str | Path
        Path to Gutenberg text file.

    Returns
    -------
    str
        Raw text.
    """
    path = Path(path)

    with open(path, "r", encoding="utf-8") as f:
        return f.read()


# ---------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------

def remove_gutenberg_metadata(text: str) -> str:
    """
    Remove Project Gutenberg header and footer.

    Everything before the START marker and after the END marker
    is discarded.
    """

    start_pattern = r"\*\*\*\s*START OF THE PROJECT GUTENBERG.*?\*\*\*"
    end_pattern = r"\*\*\*\s*END OF THE PROJECT GUTENBERG.*?\*\*\*"

    start = re.search(start_pattern, text, flags=re.IGNORECASE | re.DOTALL)
    end = re.search(end_pattern, text, flags=re.IGNORECASE | re.DOTALL)

    if start:
        text = text[start.end():]

    if end:
        text = text[:end.start()]

    return text.strip()


def normalize_unicode(text: str) -> str:
    """
    Normalize unicode characters.
    """

    text = unicodedata.normalize("NFKC", text)

    replacements = {
        "“": '"',
        "”": '"',
        "‘": "'",
        "’": "'",
        "—": "-",
        "–": "-",
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    return text


def normalize_whitespace(text: str) -> str:
    """
    Normalize whitespace while preserving paragraph breaks.
    """

    # Remove carriage returns
    text = text.replace("\r", "")

    # Remove trailing spaces
    text = re.sub(r"[ \t]+", " ", text)

    # Remove spaces before newline
    text = re.sub(r" *\n", "\n", text)

    # Collapse 3+ newlines into 2
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def remove_structural_noise(text: str) -> str:
    """
    Strip chapter headings, illustration captions, and other
    non-prose lines that survive the header/footer strip.
    """

    lines = text.split("\n")
    cleaned = []

    chapter_pattern = re.compile(r"^\s*(chapter|book|part)\s+[\divxlc]+\.?\s*$", re.IGNORECASE)
    illustration_pattern = re.compile(r"^\s*\[illustration.*?\]\s*$", re.IGNORECASE)
    allcaps_short_pattern = re.compile(r"^[A-Z\s.,;:'\"-]{1,60}$")

    for line in lines:
        stripped = line.strip()

        if not stripped:
            cleaned.append(line)
            continue

        if chapter_pattern.match(stripped):
            continue
        if illustration_pattern.match(stripped):
            continue
        # All-caps lines under ~8 words are almost always headings/captions,
        # not prose (prose lines this short and all-caps are vanishingly rare).
        if allcaps_short_pattern.match(stripped) and len(stripped.split()) <= 8:
            continue

        cleaned.append(line)

    return "\n".join(cleaned)


# ---------------------------------------------------------------------
# Paragraph Extraction
# ---------------------------------------------------------------------

def split_into_paragraphs(text: str) -> List[str]:
    """
    Split cleaned text into paragraphs.
    """

    paragraphs = text.split("\n\n")

    paragraphs = [
        p.strip()
        for p in paragraphs
        if p.strip()
    ]

    return paragraphs


def filter_paragraphs(
    paragraphs: List[str],
    min_words: int = 80,
    max_words: int = 250,
) -> List[str]:
    """
    Keep only paragraphs within a reasonable length.
    """

    filtered = []

    for p in paragraphs:

        n_words = len(p.split())

        if min_words <= n_words <= max_words:
            filtered.append(p)

    return filtered


# ---------------------------------------------------------------------
# Dialogue Ratio
# ---------------------------------------------------------------------

_QUOTED_SPAN = re.compile(r'"([^"]*)"')


def dialogue_ratio(paragraph: str) -> float:
    """
    Fraction of words in a paragraph that fall inside double-quoted
    spans. Dialogue has different stylometric properties (shorter
    sentences, contractions, interjections) than narration, so this
    is tracked as metadata rather than silently dropped.
    """

    total_words = len(paragraph.split())

    if total_words == 0:
        return 0.0

    quoted_words = sum(
        len(span.split())
        for span in _QUOTED_SPAN.findall(paragraph)
    )

    return min(quoted_words / total_words, 1.0)


def filter_by_dialogue_ratio(
    paragraphs: List[str],
    max_ratio: float = 0.5,
) -> List[str]:
    """
    Drop paragraphs that are mostly dialogue (default: >50% of words
    inside quotes), since these are a stylometric confound rather
    than representative narrative prose.
    """

    return [p for p in paragraphs if dialogue_ratio(p) <= max_ratio]


# ---------------------------------------------------------------------
# Proper Noun Masking
# ---------------------------------------------------------------------

_NLP: Optional[spacy.language.Language] = None


def _get_nlp() -> spacy.language.Language:
    global _NLP
    if _NLP is None:
        _NLP = spacy.load("en_core_web_sm", disable=["lemmatizer"])
    return _NLP


def mask_proper_nouns(
    paragraphs: List[str],
    labels: tuple[str, ...] = ("PERSON", "GPE", "LOC", "FAC", "ORG"),
) -> List[str]:
    """
    Replace named entities (character names, places) with generic
    placeholder tokens, e.g. "Mr. Pickwick" -> "[PERSON]".

    Produces a parallel masked corpus. The intent is to check whether
    a downstream classifier's accuracy drops once plot-specific proper
    nouns are removed: a large drop indicates the model was keying off
    character/place names rather than genuine stylistic signal.
    """

    nlp = _get_nlp()
    masked = []

    for doc in nlp.pipe(paragraphs):
        text = doc.text
        # Replace longest spans first so overlapping multi-token
        # entities aren't partially overwritten.
        spans = sorted(doc.ents, key=lambda e: e.start_char, reverse=True)

        for ent in spans:
            if ent.label_ in labels:
                text = text[:ent.start_char] + f"[{ent.label_}]" + text[ent.end_char:]

        masked.append(text)

    return masked


# ---------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------

def corpus_statistics(paragraphs: List[str]) -> Dict:
    """
    Compute simple corpus statistics.
    """

    lengths = [len(p.split()) for p in paragraphs]

    return {
        "num_paragraphs": len(paragraphs),
        "total_words": sum(lengths),
        "avg_words_per_paragraph": (
            sum(lengths) / len(lengths)
            if lengths
            else 0
        ),
        "min_words": min(lengths) if lengths else 0,
        "max_words": max(lengths) if lengths else 0,
    }


# ---------------------------------------------------------------------
# Complete Pipeline
# ---------------------------------------------------------------------

def clean_book(
    path: str | Path,
    max_dialogue_ratio: float = 0.5,
    mask_entities: bool = False,
) -> Dict:
    """
    Complete preprocessing pipeline.

    Parameters
    ----------
    max_dialogue_ratio : float
        Paragraphs with a higher fraction of quoted words than this
        are dropped (see `filter_by_dialogue_ratio`).
    mask_entities : bool
        If True, also returns a parallel proper-noun-masked version
        of the paragraphs (see `mask_proper_nouns`) for leakage testing.

    Returns
    -------
    dict
        {
            "text": ...,
            "paragraphs": ...,
            "paragraphs_masked": ... (only if mask_entities=True),
            "stats": ...
        }
    """

    text = load_book(path)

    text = remove_gutenberg_metadata(text)
    text = remove_structural_noise(text)
    text = normalize_unicode(text)
    text = normalize_whitespace(text)

    paragraphs = split_into_paragraphs(text)
    paragraphs = filter_paragraphs(paragraphs)
    paragraphs = filter_by_dialogue_ratio(paragraphs, max_ratio=max_dialogue_ratio)

    stats = corpus_statistics(paragraphs)

    result = {
        "text": text,
        "paragraphs": paragraphs,
        "stats": stats,
    }

    if mask_entities:
        result["paragraphs_masked"] = mask_proper_nouns(paragraphs)

    return result