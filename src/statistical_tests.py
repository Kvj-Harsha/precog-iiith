"""
statistical_tests.py

Formal statistical proof that the 4 classes are mathematically distinct.

Tests:
  - Kruskal-Wallis H (global: are any classes different on this feature?)
  - Mann-Whitney U (pairwise: are class A and class B different?)
  - Bonferroni correction (21 features x 28 pairs = 588 tests)
  - Effect sizes: Cohen's d + rank-biserial r

Outputs:
  - results/statistical_tests/kruskal_wallis.csv
  - results/statistical_tests/mann_whitney_pvalues.csv      (corrected)
  - results/statistical_tests/mann_whitney_cohens_d.csv
  - results/statistical_tests/mann_whitney_rankbiserial.csv
  - figures/stat_effect_size_heatmap.png
  - figures/stat_significance_heatmap.png
  - figures/stat_kruskal_wallis.png
"""

from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "corpus" / "processed"
FIGURES_DIR = ROOT / "figures"
RESULTS_DIR = ROOT / "results" / "statistical_tests"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CLASS_ORDER = [
    "C1_doyle", "C2_doyle", "C3w_doyle", "C3s_doyle",
    "C1_strang", "C2_strang", "C3w_strang", "C3s_strang",
]

CLASS_LABELS_PRETTY = {
    "C1_doyle":   "C1 Doyle",
    "C2_doyle":   "C2 Doyle",
    "C3w_doyle":  "C3w Doyle",
    "C3s_doyle":  "C3s Doyle",
    "C1_strang":  "C1 Strang",
    "C2_strang":  "C2 Strang",
    "C3w_strang": "C3w Strang",
    "C3s_strang": "C3s Strang",
}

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

FEATURES = list(FEATURE_META.keys())
N_FEATURES = len(FEATURES)
N_PAIRS = 28          # C(8,2)
N_TOTAL_TESTS = N_FEATURES * N_PAIRS   # 588
ALPHA = 0.05
ALPHA_BONF = ALPHA / N_TOTAL_TESTS


# ---------------------------------------------------------------------------
# Effect size helpers
# ---------------------------------------------------------------------------

def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """Pooled-std Cohen's d."""
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return np.nan
    pooled_std = np.sqrt(((na - 1) * a.std(ddof=1)**2 + (nb - 1) * b.std(ddof=1)**2)
                         / (na + nb - 2))
    if pooled_std == 0:
        return 0.0
    return (a.mean() - b.mean()) / pooled_std


def rank_biserial_r(U: float, n1: int, n2: int) -> float:
    """Rank-biserial correlation from Mann-Whitney U statistic."""
    return 1.0 - (2.0 * U) / (n1 * n2)


def effect_label(d: float) -> str:
    """Cohen's d interpretation."""
    ad = abs(d)
    if ad < 0.2:  return "negligible"
    if ad < 0.5:  return "small"
    if ad < 0.8:  return "medium"
    return "large"


# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------

def load() -> pd.DataFrame:
    feat_df = pd.read_csv(PROCESSED / "stylometry_features.csv")
    present = [c for c in CLASS_ORDER if c in feat_df["class_label"].unique()]
    feat_df = feat_df[feat_df["class_label"].isin(present)].copy()
    print(f"Loaded {len(feat_df)} rows, {feat_df['class_label'].nunique()} classes")
    return feat_df


# ---------------------------------------------------------------------------
# Kruskal-Wallis (global, one per feature)
# ---------------------------------------------------------------------------

def run_kruskal_wallis(feat_df: pd.DataFrame) -> pd.DataFrame:
    present = [c for c in CLASS_ORDER if c in feat_df["class_label"].unique()]
    rows = []
    for feat in FEATURES:
        groups = [feat_df[feat_df["class_label"] == c][feat].dropna().values
                  for c in present]
        groups = [g for g in groups if len(g) >= 2]
        H, p = stats.kruskal(*groups)
        rows.append({
            "feature":      feat,
            "feature_name": FEATURE_META[feat],
            "H_statistic":  round(H, 4),
            "p_value":      p,
            "significant":  p < ALPHA,
        })
    df = pd.DataFrame(rows).sort_values("H_statistic", ascending=False)
    out = RESULTS_DIR / "kruskal_wallis.csv"
    df.to_csv(out, index=False)
    print(f"Saved: {out}")
    return df


# ---------------------------------------------------------------------------
# Pairwise Mann-Whitney U
# ---------------------------------------------------------------------------

def run_mann_whitney(feat_df: pd.DataFrame):
    present = [c for c in CLASS_ORDER if c in feat_df["class_label"].unique()]
    pairs = list(combinations(present, 2))

    pair_labels = [f"{a} vs {b}" for a, b in pairs]
    feat_labels = [FEATURE_META[f] for f in FEATURES]

    p_mat     = pd.DataFrame(index=feat_labels, columns=pair_labels, dtype=float)
    d_mat     = pd.DataFrame(index=feat_labels, columns=pair_labels, dtype=float)
    rb_mat    = pd.DataFrame(index=feat_labels, columns=pair_labels, dtype=float)
    sig_mat   = pd.DataFrame(index=feat_labels, columns=pair_labels, dtype=bool)

    for feat in FEATURES:
        fname = FEATURE_META[feat]
        for a, b in pairs:
            col = f"{a} vs {b}"
            xa = feat_df[feat_df["class_label"] == a][feat].dropna().values
            xb = feat_df[feat_df["class_label"] == b][feat].dropna().values

            if len(xa) < 2 or len(xb) < 2:
                p_mat.loc[fname, col]   = np.nan
                d_mat.loc[fname, col]   = np.nan
                rb_mat.loc[fname, col]  = np.nan
                sig_mat.loc[fname, col] = False
                continue

            U, p = stats.mannwhitneyu(xa, xb, alternative="two-sided")
            p_corr = min(p * N_TOTAL_TESTS, 1.0)   # Bonferroni
            d = cohens_d(xa, xb)
            rb = rank_biserial_r(U, len(xa), len(xb))

            p_mat.loc[fname, col]   = round(p_corr, 6)
            d_mat.loc[fname, col]   = round(d, 4)
            rb_mat.loc[fname, col]  = round(rb, 4)
            sig_mat.loc[fname, col] = p_corr < ALPHA

    p_mat.to_csv(RESULTS_DIR  / "mann_whitney_pvalues_bonf.csv")
    d_mat.to_csv(RESULTS_DIR  / "mann_whitney_cohens_d.csv")
    rb_mat.to_csv(RESULTS_DIR / "mann_whitney_rankbiserial.csv")
    print(f"Saved pairwise tables to {RESULTS_DIR}")
    return p_mat, d_mat, rb_mat, sig_mat, pairs, present


# ---------------------------------------------------------------------------
# Visualizations
# ---------------------------------------------------------------------------

def plot_kruskal(kw_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#c0392b" if s else "#95a5a6" for s in kw_df["significant"]]
    bars = ax.barh(kw_df["feature_name"], kw_df["H_statistic"], color=colors, edgecolor="white")
    ax.axvline(0, color="black", linewidth=0.5)
    ax.set_xlabel("Kruskal-Wallis H statistic (larger = more separation)", fontsize=11)
    ax.set_title("Global Class Separation per Feature\n(red = significant after Bonferroni, α=0.05/588)",
                 fontsize=12, fontweight="bold")

    # significance threshold line annotation
    ax.annotate("← significant", xy=(0, 0), xytext=(5, -0.8),
                textcoords="offset points", fontsize=8, color="#c0392b")

    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(color="#c0392b", label="p < 0.05 (Bonferroni)"),
        Patch(color="#95a5a6", label="not significant"),
    ], fontsize=9)

    plt.tight_layout()
    out = FIGURES_DIR / "stat_kruskal_wallis.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


def plot_effect_heatmap(d_mat: pd.DataFrame, sig_mat: pd.DataFrame) -> None:
    abs_d = d_mat.abs().astype(float)

    fig, ax = plt.subplots(figsize=(20, 8))
    sns.heatmap(
        abs_d, ax=ax, cmap="YlOrRd", vmin=0, vmax=2.5,
        linewidths=0.3, cbar_kws={"label": "|Cohen's d|", "shrink": 0.6},
        annot=abs_d.round(2), fmt="", annot_kws={"size": 6},
    )

    # Overlay asterisks for Bonferroni-significant cells
    for i, feat in enumerate(abs_d.index):
        for j, col in enumerate(abs_d.columns):
            if sig_mat.loc[feat, col]:
                ax.text(j + 0.5, i + 0.85, "*", ha="center", va="center",
                        fontsize=9, color="black", fontweight="bold")

    ax.set_title(
        "Pairwise Effect Size |Cohen's d| — all 21 features × 28 class pairs\n"
        "* = Bonferroni-significant (alpha = 0.05 / 588 ~ 8.5e-5)",
        fontsize=11, fontweight="bold",
    )
    ax.set_xlabel("Class pair", fontsize=10)
    ax.set_ylabel("Feature", fontsize=10)
    ax.tick_params(axis="x", rotation=45, labelsize=7)
    ax.tick_params(axis="y", labelsize=8)

    plt.tight_layout()
    out = FIGURES_DIR / "stat_effect_size_heatmap.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


def plot_significance_summary(sig_mat: pd.DataFrame, d_mat: pd.DataFrame,
                               pairs: list, present: list) -> None:
    """
    For each class pair: how many of the 21 features are Bonferroni-significant?
    Bar chart + scatter of mean |d| per pair.
    """
    pair_labels = [f"{a} vs {b}" for a, b in pairs]
    n_sig   = sig_mat.sum(axis=0)           # count significant features per pair
    mean_d  = d_mat.abs().mean(axis=0)      # mean |d| per pair

    fig, axes = plt.subplots(2, 1, figsize=(16, 9), sharex=True)

    # Top: count of significant features
    colors = []
    for a, b in pairs:
        if "C1" in a and "C1" in b:    colors.append("#2c7bb6")   # human-human
        elif "C1" in a or "C1" in b:   colors.append("#d7191c")   # human-AI
        else:                           colors.append("#fdae61")   # AI-AI

    axes[0].bar(pair_labels, n_sig.values, color=colors, edgecolor="white")
    axes[0].axhline(21, color="black", linestyle="--", linewidth=0.8, label="all 21 features")
    axes[0].set_ylabel("# significant features\n(out of 21)", fontsize=10)
    axes[0].set_title("Bonferroni-corrected Mann-Whitney U — pairwise class distinctness",
                       fontsize=12, fontweight="bold")
    axes[0].legend(fontsize=9)
    axes[0].set_ylim(0, 23)

    # Bottom: mean |Cohen's d|
    axes[1].bar(pair_labels, mean_d.values, color=colors, edgecolor="white")
    axes[1].axhline(0.8, color="#c0392b", linestyle="--", linewidth=0.8, label="large effect (d=0.8)")
    axes[1].axhline(0.5, color="#e67e22", linestyle="--", linewidth=0.8, label="medium effect (d=0.5)")
    axes[1].axhline(0.2, color="#27ae60", linestyle="--", linewidth=0.8, label="small effect (d=0.2)")
    axes[1].set_ylabel("Mean |Cohen's d|\nacross 21 features", fontsize=10)
    axes[1].set_xlabel("Class pair", fontsize=10)
    axes[1].legend(fontsize=9)
    axes[1].tick_params(axis="x", rotation=45, labelsize=7)

    from matplotlib.patches import Patch
    fig.legend(handles=[
        Patch(color="#2c7bb6", label="Human vs Human"),
        Patch(color="#d7191c", label="Human vs AI"),
        Patch(color="#fdae61", label="AI vs AI"),
    ], loc="lower right", fontsize=9, bbox_to_anchor=(0.99, 0.01))

    plt.tight_layout()
    out = FIGURES_DIR / "stat_significance_summary.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


# ---------------------------------------------------------------------------
# Console summary
# ---------------------------------------------------------------------------

def print_summary(kw_df: pd.DataFrame, sig_mat: pd.DataFrame,
                  d_mat: pd.DataFrame, pairs: list) -> None:
    print("\n" + "=" * 60)
    print("KRUSKAL-WALLIS (global, per feature)")
    print("=" * 60)
    n_sig = (kw_df["significant"]).sum()
    print(f"  Significant features (p<0.05): {n_sig} / {len(kw_df)}")
    top3 = kw_df.head(3)
    for _, r in top3.iterrows():
        print(f"  H={r['H_statistic']:.1f}  {r['feature_name']}")

    print("\n" + "=" * 60)
    print("MANN-WHITNEY U (pairwise, Bonferroni corrected)")
    print("=" * 60)
    pair_labels = [f"{a} vs {b}" for a, b in pairs]
    for col, (a, b) in zip(pair_labels, pairs):
        n = sig_mat[col].sum()
        md = d_mat[col].abs().mean()
        tag = "Human-Human" if ("C1" in a and "C1" in b) else \
              ("Human-AI" if ("C1" in a or "C1" in b) else "AI-AI")
        print(f"  [{tag:12s}] {a:12s} vs {b:12s}  "
              f"sig={n:2d}/21  mean|d|={md:.3f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    feat_df = load()

    print(f"\nBonferroni threshold: alpha = 0.05 / {N_TOTAL_TESTS} = {ALPHA_BONF:.2e}\n")

    kw_df = run_kruskal_wallis(feat_df)
    p_mat, d_mat, rb_mat, sig_mat, pairs, present = run_mann_whitney(feat_df)

    print_summary(kw_df, sig_mat, d_mat, pairs)

    plot_kruskal(kw_df)
    plot_effect_heatmap(d_mat, sig_mat)
    plot_significance_summary(sig_mat, d_mat, pairs, present)

    print(f"\nAll outputs saved to {RESULTS_DIR} and {FIGURES_DIR}")


if __name__ == "__main__":
    main()
