"""
stylometry.py

Task 1: Stylometric fingerprinting across C1 (human), C2 (generic AI),
C3_weak (name-drop imitation), and C3_strong (few-shot imitation).

Features:
  Lexical   — TTR, STTR (window=100), hapax ratio, mean word length
  Syntactic — mean/std sentence length, POS ratios (NOUN/VERB/ADJ/ADV/PROPN),
              mean dependency tree depth per sentence
  Punctuation — density, comma/semicolon/colon/dash/excl/quest rates per sentence
  Readability — Flesch-Kincaid Grade and Reading Ease (via textstat)

Works on partial data: loads whatever JSONL cache exists, so it can be
re-run incrementally while generation is still in progress.
"""

import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import spacy
import textstat

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "corpus" / "processed"
CACHE_DIR = PROCESSED / "generation_cache"
FIGURES_DIR = ROOT / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Class taxonomy
# ---------------------------------------------------------------------------
CLASS_ORDER = [
    "C1_doyle", "C2_doyle", "C3w_doyle", "C3s_doyle",
    "C1_strang", "C2_strang", "C3w_strang", "C3s_strang",
]

CLASS_PALETTE = {
    "C1_doyle":  "#1f4e79",
    "C2_doyle":  "#2e75b6",
    "C3w_doyle": "#9dc3e6",
    "C3s_doyle": "#bdd7ee",
    "C1_strang":  "#843c0c",
    "C2_strang":  "#c55a11",
    "C3w_strang": "#f4b183",
    "C3s_strang": "#fce4d6",
}

CLASS_LABELS_PRETTY = {
    "C1_doyle":  "C1 Doyle (human)",
    "C2_doyle":  "C2 Doyle (generic AI)",
    "C3w_doyle": "C3w Doyle (name-drop)",
    "C3s_doyle": "C3s Doyle (few-shot)",
    "C1_strang":  "C1 Strang (human)",
    "C2_strang":  "C2 Strang (generic AI)",
    "C3w_strang": "C3w Strang (name-drop)",
    "C3s_strang": "C3s Strang (few-shot)",
}

FEATURE_META = {
    "ttr":           "Type-Token Ratio",
    "sttr":          "Standardized TTR (w=100)",
    "hapax_ratio":   "Hapax Legomena Ratio",
    "mean_word_len": "Mean Word Length (chars)",
    "mean_sent_len": "Mean Sentence Length (words)",
    "std_sent_len":  "Sentence Length Std Dev",
    "pos_noun":      "NOUN ratio",
    "pos_verb":      "VERB ratio",
    "pos_adj":       "ADJ ratio",
    "pos_adv":       "ADV ratio",
    "pos_propn":     "PROPN ratio",
    "mean_dep_depth":"Mean Dep. Tree Depth",
    "punct_density": "Punctuation Density",
    "comma_rate":    "Commas / Sentence",
    "semicolon_rate":"Semicolons / Sentence",
    "colon_rate":    "Colons / Sentence",
    "dash_rate":     "Dashes / Sentence",
    "excl_rate":     "Exclamations / Sentence",
    "quest_rate":    "Questions / Sentence",
    "fk_grade":      "Flesch-Kincaid Grade",
    "fk_ease":       "Flesch Reading Ease",
}


# ---------------------------------------------------------------------------
# Feature extraction helpers
# ---------------------------------------------------------------------------

def _token_depth(token) -> int:
    d, t = 0, token
    while t.head != t:
        d += 1
        t = t.head
    return d


def extract_features(text: str, doc) -> dict:
    tokens = [t for t in doc if not t.is_space]
    words = [t for t in tokens if t.is_alpha]
    word_texts = [t.lower_ for t in words]
    sents = list(doc.sents)

    total_tokens = max(len(tokens), 1)
    total_words = max(len(words), 1)
    n_sents = max(len(sents), 1)

    # Lexical
    freq = Counter(word_texts)
    ttr = len(freq) / total_words

    window = 100
    sttr_vals = [
        len(set(word_texts[i:i + window])) / window
        for i in range(0, len(word_texts) - window + 1, window)
    ]
    sttr = float(np.mean(sttr_vals)) if sttr_vals else ttr

    hapax_ratio = sum(1 for v in freq.values() if v == 1) / total_words
    mean_word_len = float(np.mean([len(w) for w in word_texts])) if word_texts else 0.0

    # Syntactic
    sent_lens = [len([t for t in s if t.is_alpha]) for s in sents]
    mean_sent_len = float(np.mean(sent_lens)) if sent_lens else 0.0
    std_sent_len = float(np.std(sent_lens)) if len(sent_lens) > 1 else 0.0

    pos_counts = Counter(t.pos_ for t in tokens)
    def _pr(tag): return pos_counts.get(tag, 0) / total_tokens

    sent_depths = []
    for s in sents:
        depths = [_token_depth(t) for t in s]
        sent_depths.append(max(depths) if depths else 0)
    mean_dep_depth = float(np.mean(sent_depths)) if sent_depths else 0.0

    # Punctuation
    punct_texts = [t.text for t in tokens if t.is_punct]
    punct_density = len(punct_texts) / total_tokens
    comma_rate      = punct_texts.count(",")  / n_sents
    semicolon_rate  = punct_texts.count(";")  / n_sents
    colon_rate      = punct_texts.count(":")  / n_sents
    dash_rate       = (punct_texts.count("—") + punct_texts.count("–")
                       + punct_texts.count("--")) / n_sents
    excl_rate       = punct_texts.count("!")  / n_sents
    quest_rate      = punct_texts.count("?")  / n_sents

    # Readability (textstat uses the raw text)
    fk_grade = textstat.flesch_kincaid_grade(text)
    fk_ease  = textstat.flesch_reading_ease(text)

    return {
        "ttr":           ttr,
        "sttr":          sttr,
        "hapax_ratio":   hapax_ratio,
        "mean_word_len": mean_word_len,
        "mean_sent_len": mean_sent_len,
        "std_sent_len":  std_sent_len,
        "pos_noun":      _pr("NOUN"),
        "pos_verb":      _pr("VERB"),
        "pos_adj":       _pr("ADJ"),
        "pos_adv":       _pr("ADV"),
        "pos_propn":     _pr("PROPN"),
        "mean_dep_depth": mean_dep_depth,
        "punct_density": punct_density,
        "comma_rate":    comma_rate,
        "semicolon_rate": semicolon_rate,
        "colon_rate":    colon_rate,
        "dash_rate":     dash_rate,
        "excl_rate":     excl_rate,
        "quest_rate":    quest_rate,
        "fk_grade":      fk_grade,
        "fk_ease":       fk_ease,
    }


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _class_label(row) -> str:
    author_tag = "doyle" if "doyle" in row["author"].lower() else "strang"
    lc = row["label_class"]
    if lc == "HUMAN":         return f"C1_{author_tag}"
    if lc == "class2":        return f"C2_{author_tag}"
    if lc == "class3_weak":   return f"C3w_{author_tag}"
    if lc == "class3_strong": return f"C3s_{author_tag}"
    return "unknown"


def load_all_data() -> pd.DataFrame:
    human = pd.read_csv(PROCESSED / "human_corpus.csv")
    human["label_class"] = "HUMAN"

    gen_records = []
    for jf in sorted(CACHE_DIR.glob("*.jsonl")):
        with open(jf, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        gen_records.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass

    if gen_records:
        gen_df = pd.DataFrame(gen_records)
    else:
        gen_df = pd.DataFrame(columns=["author", "label_class", "text", "word_count"])

    keep = ["text", "author", "label_class", "word_count"]
    df = pd.concat(
        [human[keep], gen_df[keep] if not gen_df.empty else pd.DataFrame(columns=keep)],
        ignore_index=True,
    )
    df["class_label"] = df.apply(_class_label, axis=1)
    counts = df["class_label"].value_counts().to_dict()
    print(f"Loaded {len(df)} paragraphs: {counts}")
    return df


# ---------------------------------------------------------------------------
# Feature computation
# ---------------------------------------------------------------------------

def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    nlp = spacy.load("en_core_web_sm", disable=["lemmatizer"])
    texts = df["text"].fillna("").tolist()
    n = len(texts)
    print(f"Extracting features from {n} paragraphs …")

    all_feats = []
    for i, doc in enumerate(nlp.pipe(texts, batch_size=64)):
        all_feats.append(extract_features(texts[i], doc))
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{n}")

    feat_df = pd.DataFrame(all_feats)
    return pd.concat([df.reset_index(drop=True), feat_df], axis=1)


# ---------------------------------------------------------------------------
# Visualizations
# ---------------------------------------------------------------------------

def _present_classes(feat_df: pd.DataFrame) -> list[str]:
    existing = set(feat_df["class_label"].unique())
    return [c for c in CLASS_ORDER if c in existing]


def plot_boxplots(feat_df: pd.DataFrame) -> None:
    features = list(FEATURE_META.keys())
    present = _present_classes(feat_df)
    ncols, nrows = 4, (len(features) + 3) // 4

    fig, axes = plt.subplots(nrows, ncols, figsize=(22, nrows * 4))
    axes = axes.flatten()

    for i, feat in enumerate(features):
        ax = axes[i]
        data = [feat_df[feat_df["class_label"] == c][feat].dropna().values for c in present]
        colors = [CLASS_PALETTE.get(c, "#aaa") for c in present]
        bp = ax.boxplot(data, patch_artist=True, showfliers=False, widths=0.6,
                        medianprops={"color": "black", "linewidth": 1.5})
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.85)
        ax.set_xticks(range(1, len(present) + 1))
        ax.set_xticklabels(
            [CLASS_LABELS_PRETTY.get(c, c) for c in present],
            rotation=40, ha="right", fontsize=7,
        )
        ax.set_title(FEATURE_META[feat], fontsize=9, fontweight="bold")
        ax.grid(axis="y", alpha=0.3, linestyle="--")

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.suptitle("Stylometric Feature Distributions by Class", fontsize=14,
                 fontweight="bold", y=1.005)
    plt.tight_layout()
    out = FIGURES_DIR / "stylometry_boxplots.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


def plot_punctuation_heatmap(feat_df: pd.DataFrame) -> None:
    punct_feats = [
        "punct_density", "comma_rate", "semicolon_rate",
        "colon_rate", "dash_rate", "excl_rate", "quest_rate",
    ]
    present = _present_classes(feat_df)
    matrix = feat_df.groupby("class_label")[punct_feats].mean().loc[present]
    matrix.columns = [FEATURE_META[f] for f in punct_feats]

    z = (matrix - matrix.mean()) / (matrix.std() + 1e-9)

    fig, axes = plt.subplots(1, 2, figsize=(18, len(present) * 0.7 + 2))

    sns.heatmap(
        matrix, ax=axes[0], cmap="YlOrRd", annot=True, fmt=".3f",
        linewidths=0.5, cbar_kws={"shrink": 0.8},
    )
    axes[0].set_title("Raw Mean Values", fontsize=11)

    sns.heatmap(
        z, ax=axes[1], cmap="RdBu_r", center=0, annot=True, fmt=".2f",
        linewidths=0.5, cbar_kws={"shrink": 0.8},
    )
    axes[1].set_title("Z-Score Normalized (column-wise)", fontsize=11)

    for ax in axes:
        ax.set_yticklabels(
            [CLASS_LABELS_PRETTY.get(c, c) for c in present],
            rotation=0, fontsize=8,
        )

    plt.suptitle("Punctuation Profile by Class", fontsize=13, fontweight="bold")
    plt.tight_layout()
    out = FIGURES_DIR / "punctuation_heatmap.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


def plot_radar(feat_df: pd.DataFrame) -> None:
    radar_feats = [
        "ttr", "mean_word_len", "mean_sent_len", "std_sent_len",
        "pos_adj", "pos_propn", "mean_dep_depth", "punct_density",
        "comma_rate", "fk_grade",
    ]
    labels = [FEATURE_META[f] for f in radar_feats]
    present = _present_classes(feat_df)
    N = len(radar_feats)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw={"polar": True})

    for cls in present:
        sub = feat_df[feat_df["class_label"] == cls][radar_feats]
        vals = []
        for f in radar_feats:
            col = feat_df[f]
            mn, mx = col.min(), col.max()
            vals.append((sub[f].mean() - mn) / (mx - mn + 1e-9))
        vals += vals[:1]
        color = CLASS_PALETTE.get(cls, "#999")
        ax.plot(angles, vals, label=CLASS_LABELS_PRETTY.get(cls, cls),
                color=color, linewidth=2)
        ax.fill(angles, vals, alpha=0.07, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, size=8)
    ax.set_yticklabels([])
    ax.set_title("Stylometric Fingerprint (min-max normalized per feature)",
                 size=12, fontweight="bold", pad=25)
    ax.legend(loc="upper right", bbox_to_anchor=(1.4, 1.15), fontsize=8)

    plt.tight_layout()
    out = FIGURES_DIR / "stylometric_radar.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


def plot_feature_correlation(feat_df: pd.DataFrame) -> None:
    features = list(FEATURE_META.keys())
    corr = feat_df[features].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(
        corr, mask=mask, cmap="coolwarm", center=0, vmin=-1, vmax=1,
        annot=True, fmt=".2f", linewidths=0.3, ax=ax,
        annot_kws={"size": 6},
        xticklabels=[FEATURE_META[f] for f in features],
        yticklabels=[FEATURE_META[f] for f in features],
    )
    ax.set_title("Feature Correlation Matrix", fontsize=13, fontweight="bold")
    plt.tight_layout()
    out = FIGURES_DIR / "feature_correlation.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


def save_summary_table(feat_df: pd.DataFrame) -> None:
    features = list(FEATURE_META.keys())
    present = _present_classes(feat_df)
    rows = []
    for cls in present:
        sub = feat_df[feat_df["class_label"] == cls]
        row = {"class": cls, "n": len(sub)}
        for f in features:
            row[f"{f}_mean"] = round(sub[f].mean(), 4)
            row[f"{f}_std"]  = round(sub[f].std(), 4)
        rows.append(row)
    summary = pd.DataFrame(rows)
    out = PROCESSED / "stylometry_summary.csv"
    summary.to_csv(out, index=False)
    print(f"Saved summary table: {out}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    df = load_all_data()

    feat_df = compute_features(df)

    feat_path = PROCESSED / "stylometry_features.csv"
    feat_df.to_csv(feat_path, index=False)
    print(f"Feature matrix saved: {feat_path}")

    plot_boxplots(feat_df)
    plot_punctuation_heatmap(feat_df)
    plot_radar(feat_df)
    plot_feature_correlation(feat_df)
    save_summary_table(feat_df)

    print(f"\nTask 1 complete. Figures saved to: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
