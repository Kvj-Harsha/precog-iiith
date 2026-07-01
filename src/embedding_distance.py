"""
embedding_distance.py

Proves C2 vs C3 distinction by measuring semantic distance to the human centroid.

Approach:
  1. Embed all paragraphs with sentence-BERT (all-MiniLM-L6-v2)
  2. Compute per-author C1 (human) centroid in embedding space
  3. Measure cosine distance of each C2 / C3w / C3s paragraph from its author's centroid
  4. Run Mann-Whitney U + Cohen's d on these distances
  5. Show which stylometric features most separate C2 from C3 (drill-down from existing CSVs)

If imitation worked: distance(C3 -> C1) < distance(C2 -> C1)

Outputs:
  - results/statistical_tests/embedding_distances.csv
  - results/statistical_tests/c2_vs_c3_feature_drill.csv
  - figures/embedding_distance_boxplot.png
  - figures/embedding_distance_umap.png
  - figures/c2_vs_c3_feature_drill.png
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from scipy.spatial.distance import cosine
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "corpus" / "processed"
RESULTS_DIR = ROOT / "results" / "statistical_tests"
FIGURES_DIR = ROOT / "figures"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_META = {
    "ttr":            "TTR",
    "sttr":           "STTR (w=100)",
    "hapax_ratio":    "Hapax Ratio",
    "mean_word_len":  "Mean Word Length",
    "mean_sent_len":  "Mean Sent Length",
    "std_sent_len":   "Sent Length StdDev",
    "pos_noun":       "NOUN ratio",
    "pos_verb":       "VERB ratio",
    "pos_adj":        "ADJ ratio",
    "pos_adv":        "ADV ratio",
    "pos_propn":      "PROPN ratio",
    "mean_dep_depth": "Dep Tree Depth",
    "punct_density":  "Punct Density",
    "comma_rate":     "Comma rate",
    "semicolon_rate": "Semicolon rate",
    "colon_rate":     "Colon rate",
    "dash_rate":      "Dash rate",
    "excl_rate":      "Excl rate",
    "quest_rate":     "Quest rate",
    "fk_grade":       "FK Grade",
    "fk_ease":        "FK Ease",
}

CLASS_PALETTE = {
    "C1":  "#1a5276",
    "C2":  "#e74c3c",
    "C3w": "#e67e22",
    "C3s": "#27ae60",
}

N_TOTAL_TESTS = 588   # same Bonferroni pool as main analysis
ALPHA_BONF = 0.05 / N_TOTAL_TESTS


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def cohens_d(a, b):
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return np.nan
    pooled = np.sqrt(((na - 1) * a.std(ddof=1)**2 + (nb - 1) * b.std(ddof=1)**2) / (na + nb - 2))
    return (a.mean() - b.mean()) / pooled if pooled > 0 else 0.0


def rank_biserial(U, n1, n2):
    return 1.0 - (2.0 * U) / (n1 * n2)


# ---------------------------------------------------------------------------
# Part 1: Embedding distance to human centroid
# ---------------------------------------------------------------------------

def compute_embedding_distances(feat_df: pd.DataFrame) -> pd.DataFrame:
    print("Loading sentence-BERT model...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    authors = ["doyle", "strang"]
    rows = []

    for author in authors:
        print(f"\nProcessing author: {author}")

        c1 = feat_df[feat_df["class_label"] == f"C1_{author}"]["text"].tolist()
        c2 = feat_df[feat_df["class_label"] == f"C2_{author}"]["text"].tolist()
        c3w = feat_df[feat_df["class_label"] == f"C3w_{author}"]["text"].tolist()
        c3s = feat_df[feat_df["class_label"] == f"C3s_{author}"]["text"].tolist()

        all_texts = c1 + c2 + c3w + c3s
        print(f"  Embedding {len(all_texts)} paragraphs...")
        all_embs = model.encode(all_texts, batch_size=64, show_progress_bar=True,
                                normalize_embeddings=True)

        n1, n2, n3w, n3s = len(c1), len(c2), len(c3w), len(c3s)
        e_c1  = all_embs[:n1]
        e_c2  = all_embs[n1:n1+n2]
        e_c3w = all_embs[n1+n2:n1+n2+n3w]
        e_c3s = all_embs[n1+n2+n3w:]

        centroid = e_c1.mean(axis=0)
        # Embeddings are normalized, centroid may not be unit-norm — normalize it
        centroid = centroid / (np.linalg.norm(centroid) + 1e-9)

        for emb, label, cls in [
            (e_c1,  f"C1_{author}",  "C1"),
            (e_c2,  f"C2_{author}",  "C2"),
            (e_c3w, f"C3w_{author}", "C3w"),
            (e_c3s, f"C3s_{author}", "C3s"),
        ]:
            for e in emb:
                dist = cosine(e, centroid)   # 0 = identical, 2 = opposite
                rows.append({
                    "author":      author,
                    "class_label": label,
                    "class_type":  cls,
                    "cosine_dist": dist,
                })

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "embedding_distances.csv", index=False)
    print(f"\nSaved: {RESULTS_DIR / 'embedding_distances.csv'}")
    return df


def plot_distance_boxplot(dist_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)

    for ax, author in zip(axes, ["doyle", "strang"]):
        sub = dist_df[dist_df["author"] == author]
        order = ["C1", "C2", "C3w", "C3s"]
        data   = [sub[sub["class_type"] == c]["cosine_dist"].values for c in order]
        colors = [CLASS_PALETTE[c] for c in order]
        labels = ["C1 Human", "C2 Generic AI", "C3w Name-drop", "C3s Few-shot"]

        bp = ax.boxplot(data, patch_artist=True, showfliers=False, widths=0.55,
                        medianprops={"color": "black", "linewidth": 2})
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.85)

        # Annotate means
        for i, d in enumerate(data):
            ax.text(i + 1, np.median(d) + 0.004, f"med={np.median(d):.3f}",
                    ha="center", va="bottom", fontsize=7, color="black")

        ax.set_xticks(range(1, 5))
        ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=9)
        ax.set_ylabel("Cosine distance from C1 centroid" if author == "doyle" else "",
                      fontsize=10)
        ax.set_title(f"Author: {author.capitalize()}", fontsize=11, fontweight="bold")
        ax.grid(axis="y", alpha=0.3, linestyle="--")

    fig.suptitle(
        "Semantic Distance to Human Centroid (sentence-BERT)\n"
        "Lower = closer to human style. C3 should be closer than C2 if imitation worked.",
        fontsize=12, fontweight="bold",
    )
    plt.tight_layout()
    out = FIGURES_DIR / "embedding_distance_boxplot.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


def stats_on_distances(dist_df: pd.DataFrame) -> None:
    print("\n" + "=" * 65)
    print("DISTANCE TO HUMAN CENTROID — Mann-Whitney U (Bonferroni corrected)")
    print("=" * 65)
    print(f"{'Pair':<30}  {'p (corr)':>12}  {'Cohen d':>9}  {'Sig?':>5}")
    print("-" * 65)

    comparisons = [
        ("C2", "C3w", "C2 vs C3w (generic vs name-drop)"),
        ("C2", "C3s", "C2 vs C3s (generic vs few-shot)"),
        ("C3w", "C3s", "C3w vs C3s (name-drop vs few-shot)"),
        ("C1", "C2",  "C1 vs C2  (human vs generic)"),
        ("C1", "C3s", "C1 vs C3s (human vs few-shot)"),
    ]

    rows = []
    for a, b, label in comparisons:
        xa = dist_df[dist_df["class_type"] == a]["cosine_dist"].values
        xb = dist_df[dist_df["class_type"] == b]["cosine_dist"].values
        U, p = stats.mannwhitneyu(xa, xb, alternative="two-sided")
        p_corr = min(p * N_TOTAL_TESTS, 1.0)
        d = cohens_d(xa, xb)
        rb = rank_biserial(U, len(xa), len(xb))
        sig = "YES" if p_corr < 0.05 else "no"
        print(f"  {label:<30}  {p_corr:>12.2e}  {d:>9.3f}  {sig:>5}")
        rows.append({"pair": label, "p_bonf": p_corr, "cohens_d": d,
                     "rank_biserial": rb, "significant": p_corr < 0.05})

    pd.DataFrame(rows).to_csv(RESULTS_DIR / "distance_stats.csv", index=False)


# ---------------------------------------------------------------------------
# Part 2: Per-feature drill-down for C2 vs C3 pairs only
# ---------------------------------------------------------------------------

def c2_vs_c3_feature_drill(feat_df: pd.DataFrame) -> None:
    """
    For C2 vs C3w and C2 vs C3s (per author): compute Cohen's d per feature,
    rank by |d|, show which features actually separate generic from imitated AI.
    """
    pairs = [
        ("C2_doyle",  "C3w_doyle",  "C2 vs C3w (Doyle)"),
        ("C2_doyle",  "C3s_doyle",  "C2 vs C3s (Doyle)"),
        ("C2_strang", "C3w_strang", "C2 vs C3w (Strang)"),
        ("C2_strang", "C3s_strang", "C2 vs C3s (Strang)"),
    ]

    features = list(FEATURE_META.keys())
    results = []

    for a, b, label in pairs:
        xa_df = feat_df[feat_df["class_label"] == a]
        xb_df = feat_df[feat_df["class_label"] == b]
        for feat in features:
            xa = xa_df[feat].dropna().values
            xb = xb_df[feat].dropna().values
            if len(xa) < 2 or len(xb) < 2:
                continue
            U, p = stats.mannwhitneyu(xa, xb, alternative="two-sided")
            p_corr = min(p * N_TOTAL_TESTS, 1.0)
            d = cohens_d(xa, xb)
            results.append({
                "pair":         label,
                "feature":      feat,
                "feature_name": FEATURE_META[feat],
                "mean_a":       xa.mean(),
                "mean_b":       xb.mean(),
                "cohens_d":     d,
                "abs_d":        abs(d),
                "p_bonf":       p_corr,
                "significant":  p_corr < 0.05,
            })

    df = pd.DataFrame(results)
    df.to_csv(RESULTS_DIR / "c2_vs_c3_feature_drill.csv", index=False)

    # Plot: top features that separate C2 from C3, averaged across pairs
    avg = (df.groupby("feature_name")["abs_d"]
             .mean()
             .sort_values(ascending=False)
             .reset_index())
    avg.columns = ["feature_name", "mean_abs_d"]

    sig_features = set(df[df["significant"]]["feature_name"])

    fig, ax = plt.subplots(figsize=(10, 7))
    colors = ["#c0392b" if f in sig_features else "#95a5a6"
              for f in avg["feature_name"]]
    ax.barh(avg["feature_name"], avg["mean_abs_d"], color=colors, edgecolor="white")
    ax.axvline(0.8, color="#c0392b", linestyle="--", linewidth=1, label="large effect (d=0.8)")
    ax.axvline(0.5, color="#e67e22", linestyle="--", linewidth=1, label="medium effect (d=0.5)")
    ax.axvline(0.2, color="#27ae60", linestyle="--", linewidth=1, label="small effect (d=0.2)")
    ax.set_xlabel("Mean |Cohen's d| across C2 vs C3w / C3s pairs", fontsize=11)
    ax.set_title(
        "Which Features Separate Generic AI (C2) from Imitated AI (C3)?\n"
        "Red = Bonferroni-significant in at least one pair",
        fontsize=11, fontweight="bold",
    )
    ax.legend(fontsize=9)
    ax.invert_yaxis()
    plt.tight_layout()
    out = FIGURES_DIR / "c2_vs_c3_feature_drill.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")

    print("\n" + "=" * 65)
    print("TOP FEATURES SEPARATING C2 (generic) FROM C3 (imitated)")
    print("=" * 65)
    for _, row in avg.head(10).iterrows():
        sig = "*" if row["feature_name"] in sig_features else " "
        print(f"  {sig} {row['feature_name']:<25}  mean|d| = {row['mean_abs_d']:.3f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    feat_df = pd.read_csv(PROCESSED / "stylometry_features.csv")
    present_classes = feat_df["class_label"].unique()
    print(f"Loaded stylometry features: {len(feat_df)} rows, classes: {sorted(present_classes)}")

    # Part 1: embedding distances
    dist_df = compute_embedding_distances(feat_df)
    plot_distance_boxplot(dist_df)
    stats_on_distances(dist_df)

    # Part 2: feature-level drill-down for C2 vs C3
    c2_vs_c3_feature_drill(feat_df)

    print(f"\nAll outputs saved to {RESULTS_DIR} and {FIGURES_DIR}")


if __name__ == "__main__":
    main()
