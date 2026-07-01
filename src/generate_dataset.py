"""
generate_dataset.py

Generates Class 2 (generic AI) and Class 3 (style-imitated AI, split
into weak/name-drop and strong/few-shot variants) paragraphs via a
local Gemma 3 model (served by Ollama), conditioned on the abstract
per-author themes from topic_extraction.py.

NOTE ON DEVIATION FROM TASK SPEC: the task asks for the Gemini API.
The actual Gemini API free tier caps gemini-2.5-flash at 20 requests/
day per project, which makes generating ~2000 paragraphs impossible
within a reasonable timeframe without enabling billing. We switched to
gemma3:4b (Google's open-weight Gemini sibling) running locally via
Ollama, which has no such quota. This is documented as a methodology
note in the writeup, not hidden.

Resumable: every generation is appended to a JSONL cache immediately,
so an interrupted run (crash, OOM) can pick up where it left off.
"""

import json
import random
import time
from pathlib import Path

import ollama
import pandas as pd

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "corpus" / "processed"
CACHE_DIR = PROCESSED_DIR / "generation_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

MODEL = "gemma3:4b"
GENERATION_BACKEND = "local_ollama"
TEMPERATURE = 1.0
MAX_RETRIES = 5
RETRY_WAIT_SECONDS = 5.0  # for transient local server hiccups, not quota

PER_AUTHOR_TARGETS = {
    "class2": 500,
    "class3_weak": 250,
    "class3_strong": 250,
}


# ---------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------

def prompt_class2(topic_label: str) -> str:
    return (
        f"Write a single paragraph, between 100 and 200 words, exploring the theme: "
        f'"{topic_label}". Write in clear, well-organized, modern prose. Do not write '
        f"in the style of any particular author. Output only the paragraph itself, with "
        f"no title, heading, or commentary."
    )


def prompt_class3_weak(topic_label: str, author_name: str) -> str:
    return (
        f"Write a single paragraph, between 100 and 200 words, exploring the theme: "
        f'"{topic_label}". Write it in the distinctive literary style of {author_name}. '
        f"Output only the paragraph itself, with no title, heading, or commentary."
    )


def prompt_class3_strong(topic_label: str, author_name: str, exemplars: list[str]) -> str:
    exemplar_block = "\n\n".join(f"Example {i+1}:\n{ex}" for i, ex in enumerate(exemplars))
    return (
        f"Here are {len(exemplars)} example paragraphs written by {author_name}:\n\n"
        f"{exemplar_block}\n\n"
        f"Study the sentence rhythm, vocabulary, punctuation, and narrative voice in these "
        f"examples. Now write a NEW single paragraph, between 100 and 200 words, exploring "
        f'the theme: "{topic_label}", in exactly this same style. Do not reuse sentences or '
        f"specific plot details from the examples. Output only the new paragraph, with no "
        f"title, heading, or commentary."
    )


# ---------------------------------------------------------------------
# Generation with retry (local server hiccups only, no quota concerns)
# ---------------------------------------------------------------------

def generate_one(prompt: str) -> str:
    for attempt in range(MAX_RETRIES):
        try:
            resp = ollama.generate(
                model=MODEL,
                prompt=prompt,
                options={"temperature": TEMPERATURE},
            )
            return resp["response"].strip()
        except Exception as e:
            print(f"  generation error ({e}), retrying in {RETRY_WAIT_SECONDS:.0f}s (attempt {attempt+1})")
            time.sleep(RETRY_WAIT_SECONDS)
    raise RuntimeError("Max retries exceeded")


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def load_topics(slug: str) -> pd.DataFrame:
    return pd.read_csv(PROCESSED_DIR / f"topics_{slug}.csv")


def pick_exemplars(human_corpus: pd.DataFrame, author: str, n: int = 3, seed: int = 42) -> list[str]:
    pool = human_corpus[
        (human_corpus["author"] == author)
        & (human_corpus["dialogue_ratio"] < 0.1)
        & (human_corpus["word_count"].between(120, 200))
    ]
    sample = pool.sample(n=n, random_state=seed)
    return sample["text_masked"].tolist()


def topic_schedule(topics: pd.DataFrame, total: int) -> list[dict]:
    """Round-robin assignment of `total` generations across topics, as evenly as possible."""
    n_topics = len(topics)
    base = total // n_topics
    remainder = total % n_topics

    schedule = []
    for i, row in enumerate(topics.itertuples()):
        count = base + (1 if i < remainder else 0)
        schedule.extend([{"topic_id": row.topic_id, "label": row.label}] * count)

    random.Random(42).shuffle(schedule)
    return schedule


def cache_path(author_slug: str, gen_class: str) -> Path:
    return CACHE_DIR / f"{author_slug}_{gen_class}.jsonl"


def already_done(path: Path) -> int:
    if not path.exists():
        return 0
    with open(path, "r", encoding="utf-8") as f:
        return sum(1 for _ in f)


def run_class(
    author: str,
    author_slug: str,
    gen_class: str,
    schedule: list[dict],
    prompt_fn,
    limit: int | None = None,
) -> None:
    path = cache_path(author_slug, gen_class)
    done = already_done(path)
    todo = schedule[done:]

    if limit is not None:
        todo = todo[:limit]

    print(f"[{author_slug}/{gen_class}] {done} cached, generating {len(todo)} more")

    with open(path, "a", encoding="utf-8") as f:
        for i, item in enumerate(todo):
            prompt = prompt_fn(item["label"])
            text = generate_one(prompt)

            record = {
                "author": author,
                "label_class": gen_class,
                "topic_id": item["topic_id"],
                "topic_label": item["label"],
                "model": MODEL,
                "generation_backend": GENERATION_BACKEND,
                "temperature": TEMPERATURE,
                "text": text,
                "word_count": len(text.split()),
            }
            f.write(json.dumps(record) + "\n")
            f.flush()

            print(f"  [{done+i+1}] ({record['word_count']}w) {item['label'][:40]}")


def run_class3_strong(
    author: str,
    author_slug: str,
    schedule: list[dict],
    exemplars: list[str],
    limit: int | None = None,
) -> None:
    path = cache_path(author_slug, "class3_strong")
    done = already_done(path)
    todo = schedule[done:]

    if limit is not None:
        todo = todo[:limit]

    print(f"[{author_slug}/class3_strong] {done} cached, generating {len(todo)} more")

    with open(path, "a", encoding="utf-8") as f:
        for i, item in enumerate(todo):
            prompt = prompt_class3_strong(item["label"], author, exemplars)
            text = generate_one(prompt)

            record = {
                "author": author,
                "label_class": "class3_strong",
                "topic_id": item["topic_id"],
                "topic_label": item["label"],
                "model": MODEL,
                "generation_backend": GENERATION_BACKEND,
                "temperature": TEMPERATURE,
                "text": text,
                "word_count": len(text.split()),
            }
            f.write(json.dumps(record) + "\n")
            f.flush()

            print(f"  [{done+i+1}] ({record['word_count']}w) {item['label'][:40]}")


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

AUTHORS = [
    ("Arthur Conan Doyle", "arthur_conan_doyle"),
    ("Herbert Strang", "herbert_strang"),
]


def main(limit_per_class: int | None = None) -> None:
    human_corpus = pd.read_csv(PROCESSED_DIR / "human_corpus.csv")

    for author, slug in AUTHORS:
        topics = load_topics(slug)

        c2_schedule = topic_schedule(topics, PER_AUTHOR_TARGETS["class2"])
        c3w_schedule = topic_schedule(topics, PER_AUTHOR_TARGETS["class3_weak"])
        c3s_schedule = topic_schedule(topics, PER_AUTHOR_TARGETS["class3_strong"])

        run_class(author, slug, "class2", c2_schedule, prompt_class2, limit=limit_per_class)
        run_class(
            author, slug, "class3_weak", c3w_schedule,
            lambda label, a=author: prompt_class3_weak(label, a),
            limit=limit_per_class,
        )

        exemplars = pick_exemplars(human_corpus, author)
        run_class3_strong(author, slug, c3s_schedule, exemplars, limit=limit_per_class)


if __name__ == "__main__":
    import sys
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    main(limit_per_class=limit)
