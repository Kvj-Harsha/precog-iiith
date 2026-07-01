"""
topic_extraction.py

Extracts 5-10 core topics per author using BERTopic (sentence-BERT
embeddings + UMAP + HDBSCAN + c-TF-IDF labeling), run separately for
each author so Class 2/3 generation can be conditioned on that
author's own thematic content.
"""

from pathlib import Path

import pandas as pd
from bertopic import BERTopic
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "corpus" / "processed"
TARGET_N_TOPICS = 8


def extract_topics(paragraphs: list[str], n_topics: int = TARGET_N_TOPICS) -> pd.DataFrame:
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = embedder.encode(paragraphs, show_progress_bar=False)

    mask_tokens = ["person", "gpe", "org", "loc", "fac"]
    stop_words = list(CountVectorizer(stop_words="english").get_stop_words()) + mask_tokens

    vectorizer = CountVectorizer(stop_words=stop_words, ngram_range=(1, 2), min_df=2)

    topic_model = BERTopic(
        embedding_model=embedder,
        vectorizer_model=vectorizer,
        nr_topics=n_topics + 1,  # +1 to account for the outlier topic (-1)
        min_topic_size=15,
        calculate_probabilities=False,
        verbose=False,
    )
    topics, _ = topic_model.fit_transform(paragraphs, embeddings)

    info = topic_model.get_topic_info()
    info = info[info["Topic"] != -1].reset_index(drop=True)

    rows = []
    for _, row in info.iterrows():
        keywords = [w for w, _ in topic_model.get_topic(row["Topic"])][:10]
        rows.append({
            "topic_id": row["Topic"],
            "count": row["Count"],
            "keywords": ", ".join(keywords),
            "representative_doc": topic_model.get_representative_docs(row["Topic"])[0],
        })

    return pd.DataFrame(rows)


if __name__ == "__main__":
    human_corpus = pd.read_csv(PROCESSED_DIR / "human_corpus.csv")

    for author in human_corpus["author"].unique():
        paras = human_corpus[human_corpus["author"] == author]["text_masked"].tolist()
        topics_df = extract_topics(paras)

        slug = author.lower().replace(" ", "_")
        out_path = PROCESSED_DIR / f"topics_{slug}.csv"
        topics_df.to_csv(out_path, index=False)

        print(f"\n=== {author} ({len(paras)} paragraphs) ===")
        print(topics_df[["topic_id", "count", "keywords"]].to_string(index=False))
