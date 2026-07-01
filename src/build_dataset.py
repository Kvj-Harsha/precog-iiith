"""
build_dataset.py

Consolidates human_corpus.csv + all generation_cache JSONL files into
a single final_dataset.csv for downstream tasks (Task 2 classifiers,
Task 3 explainability, Task 4 adversarial attack).

Run after generation is complete (or at any point for a partial view).

Output columns:
  id, text, text_masked (human only), author, label_class,
  class_label, topic_id, topic_label, source_title,
  word_count, dialogue_ratio, model, generation_backend,
  temperature, split (train/val/test)
"""

import json
import random
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "corpus" / "processed"
CACHE_DIR = PROCESSED / "generation_cache"


# ---------------------------------------------------------------------------
# Label map (for classifier targets)
# ---------------------------------------------------------------------------

# 3-class problem (main task)
LABEL3 = {
    "HUMAN":        0,
    "class2":       1,   # generic AI
    "class3_weak":  2,   # style-imitated AI (weak)
    "class3_strong": 2,  # style-imitated AI (strong) — same super-class
}

# 4-class ablation (weak vs strong as separate classes)
LABEL4 = {
    "HUMAN":        0,
    "class2":       1,
    "class3_weak":  2,
    "class3_strong": 3,
}


def _class_label(row) -> str:
    author_tag = "doyle" if "doyle" in str(row.get("author", "")).lower() else "strang"
    lc = row.get("label_class", "")
    if lc == "HUMAN":         return f"C1_{author_tag}"
    if lc == "class2":        return f"C2_{author_tag}"
    if lc == "class3_weak":   return f"C3w_{author_tag}"
    if lc == "class3_strong": return f"C3s_{author_tag}"
    return "unknown"


def load_human(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["label_class"] = "HUMAN"
    df["model"] = None
    df["generation_backend"] = None
    df["temperature"] = None
    df["topic_id"] = None
    df["topic_label"] = None
    return df


def load_generated(cache_dir: Path) -> pd.DataFrame:
    records = []
    for jf in sorted(cache_dir.glob("*.jsonl")):
        with open(jf, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame(records)
    df["text_masked"] = None
    df["source_title"] = None
    df["dialogue_ratio"] = None
    df["label"] = None
    return df


def build(seed: int = 42) -> pd.DataFrame:
    human = load_human(PROCESSED / "human_corpus.csv")
    gen = load_generated(CACHE_DIR)

    # Align columns across human and generated
    all_cols = [
        "text", "text_masked", "author", "label_class",
        "source_title", "word_count", "dialogue_ratio",
        "topic_id", "topic_label",
        "model", "generation_backend", "temperature",
    ]
    human_aligned = human.reindex(columns=all_cols)
    gen_aligned = gen.reindex(columns=all_cols) if not gen.empty else pd.DataFrame(columns=all_cols)

    df = pd.concat([human_aligned, gen_aligned], ignore_index=True)
    df.insert(0, "id", range(len(df)))

    df["class_label"] = df.apply(_class_label, axis=1)
    df["label3"] = df["label_class"].map(LABEL3)
    df["label4"] = df["label_class"].map(LABEL4)

    # Train/val/test split (70/15/15) stratified on label3
    df["split"] = "train"
    idx = df.index.tolist()
    train_idx, tmp_idx = train_test_split(
        idx, test_size=0.30, random_state=seed, stratify=df.loc[idx, "label3"]
    )
    val_idx, test_idx = train_test_split(
        tmp_idx, test_size=0.50, random_state=seed, stratify=df.loc[tmp_idx, "label3"]
    )
    df.loc[val_idx, "split"] = "val"
    df.loc[test_idx, "split"] = "test"

    return df


def main() -> None:
    print("Building final dataset ...")
    df = build()

    out = PROCESSED / "final_dataset.csv"
    df.to_csv(out, index=False)

    total = len(df)
    print(f"\nFinal dataset: {total} rows -> {out}")
    print("\nClass distribution:")
    print(df["class_label"].value_counts().to_string())
    print("\nSplit distribution:")
    print(df.groupby(["split", "label_class"]).size().to_string())

    # Also emit a quick stats card
    card = PROCESSED / "dataset_card.md"
    with open(card, "w", encoding="utf-8") as f:
        f.write("# Final Dataset Card\n\n")
        f.write(f"Total paragraphs: **{total}**\n\n")
        f.write("## Class distribution\n\n")
        f.write(df["class_label"].value_counts().to_markdown() + "\n\n")
        f.write("## Split distribution\n\n")
        f.write(df.groupby(["split", "label3"]).size().reset_index(name="n").to_markdown(index=False))
        f.write("\n\n## Column descriptions\n\n")
        f.write("| Column | Description |\n|---|---|\n")
        for col, desc in {
            "id": "Sequential row index",
            "text": "Raw paragraph text",
            "text_masked": "NER-masked text (HUMAN only; None for AI)",
            "author": "Author name",
            "label_class": "HUMAN / class2 / class3_weak / class3_strong",
            "class_label": "Compact label: C1_doyle, C2_strang, etc.",
            "label3": "3-class target (0=human, 1=generic AI, 2=imitated AI)",
            "label4": "4-class ablation target (splits C3 weak vs strong)",
            "source_title": "Book title (HUMAN only)",
            "word_count": "Word count of paragraph",
            "dialogue_ratio": "Fraction of words inside quotes (HUMAN only)",
            "topic_id": "BERTopic cluster id (AI only)",
            "topic_label": "Human-readable topic label (AI only)",
            "model": "Generation model id (AI only)",
            "generation_backend": "local_ollama / gemini_api (AI only)",
            "temperature": "Sampling temperature used (AI only)",
            "split": "train / val / test (stratified on label3)",
        }.items():
            f.write(f"| `{col}` | {desc} |\n")
    print(f"Dataset card -> {card}")


if __name__ == "__main__":
    main()
