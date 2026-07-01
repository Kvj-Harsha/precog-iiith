"""
build_corpus.py

Runs the cleaning pipeline over the raw Gutenberg sources and writes
a single tidy dataframe of human (Class 1) paragraphs with metadata
(author, source novel, dialogue ratio, word count) to
corpus/processed/human_corpus.csv.
"""

from pathlib import Path

import pandas as pd

from preprocessing import clean_book, dialogue_ratio, mask_proper_nouns

RAW_DIR = Path(__file__).resolve().parent.parent / "corpus" / "raw"
PROCESSED_DIR = Path(__file__).resolve().parent.parent / "corpus" / "processed"

SOURCES = [
    ("doyle_white_company.txt", "Arthur Conan Doyle", "The White Company"),
    ("doyle_sir_nigel.txt", "Arthur Conan Doyle", "Sir Nigel"),
    ("strang_flying_boat.txt", "Herbert Strang", "The Flying Boat"),
    ("strang_drake_spanish_main.txt", "Herbert Strang", "With Drake on the Spanish Main"),
]


def build() -> pd.DataFrame:
    rows = []

    for filename, author, title in SOURCES:
        result = clean_book(RAW_DIR / filename)
        paragraphs = result["paragraphs"]
        masked = mask_proper_nouns(paragraphs)

        for para, para_masked in zip(paragraphs, masked):
            rows.append({
                "text": para,
                "text_masked": para_masked,
                "author": author,
                "source_title": title,
                "word_count": len(para.split()),
                "dialogue_ratio": dialogue_ratio(para),
                "label": "HUMAN",
            })

    return pd.DataFrame(rows)


def dataset_card(df: pd.DataFrame) -> str:
    lines = ["# Human Corpus (Class 1) — Dataset Card", ""]

    for author in df["author"].unique():
        sub = df[df["author"] == author]
        lines.append(f"## {author}")
        lines.append(f"- Paragraphs: {len(sub)}")
        lines.append(f"- Total words: {sub['word_count'].sum()}")
        lines.append(f"- Mean words/paragraph: {sub['word_count'].mean():.1f}")
        lines.append(f"- Mean dialogue ratio: {sub['dialogue_ratio'].mean():.3f}")
        for title in sub["source_title"].unique():
            n = len(sub[sub["source_title"] == title])
            lines.append(f"  - {title}: {n} paragraphs")
        lines.append("")

    return "\n".join(lines)


if __name__ == "__main__":
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    df = build()
    df.to_csv(PROCESSED_DIR / "human_corpus.csv", index=False)

    card = dataset_card(df)
    (PROCESSED_DIR / "human_corpus_card.md").write_text(card, encoding="utf-8")

    print(card)
