"""
explainability.py

Task 3: Post-hoc explainability for all three classifier tiers.

  Tier A — SHAP TreeExplainer on XGBoost (feature-level attributions)
  Tier B — SHAP KernelExplainer on FNN mean-pool embeddings
             + Integrated Gradients (Captum) on token embeddings
  Tier C — SHAP Partition Explainer (text perturbation) on RoBERTa-LoRA
             + Integrated Gradients (Captum) on token embeddings

Outputs (saved to figures/explainability/):
  - SHAP summary plot (beeswarm) for Tier A
  - SHAP bar chart of mean |SHAP| for Tier A
  - SHAP force plots (HTML) for Tier A, top misclassified examples
  - Tier B: IG attribution heatmaps on token sequences
  - Tier C: SHAP text attribution HTML + IG token heatmap

Usage:
  python explainability.py --tier A       # SHAP for XGBoost
  python explainability.py --tier C       # SHAP + IG for RoBERTa-LoRA
  python explainability.py                # all tiers
"""

import argparse
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "corpus" / "processed"
MODELS_DIR = ROOT / "models_clean"
FIGURES_DIR = ROOT / "figures" / "explainability_clean"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

STYLOMETRY_FEATURES = [
    "ttr", "sttr", "hapax_ratio", "mean_word_len",
    "mean_sent_len", "std_sent_len",
    "pos_noun", "pos_verb", "pos_adj", "pos_adv", "pos_propn",
    "mean_dep_depth",
    "punct_density", "comma_rate", "semicolon_rate", "colon_rate",
    "dash_rate", "excl_rate", "quest_rate",
    "fk_grade", "fk_ease",
]

FEATURE_PRETTY = {
    "ttr":           "Type-Token Ratio",
    "sttr":          "Std. TTR (w=100)",
    "hapax_ratio":   "Hapax Legomena Ratio",
    "mean_word_len": "Mean Word Length",
    "mean_sent_len": "Mean Sentence Length",
    "std_sent_len":  "Sentence Length Std",
    "pos_noun":      "NOUN ratio",
    "pos_verb":      "VERB ratio",
    "pos_adj":       "ADJ ratio",
    "pos_adv":       "ADV ratio",
    "pos_propn":     "PROPN ratio",
    "mean_dep_depth":"Mean Dep. Tree Depth",
    "punct_density": "Punctuation Density",
    "comma_rate":    "Commas/Sentence",
    "semicolon_rate":"Semicolons/Sentence",
    "colon_rate":    "Colons/Sentence",
    "dash_rate":     "Dashes/Sentence",
    "excl_rate":     "Exclamations/Sentence",
    "quest_rate":    "Questions/Sentence",
    "fk_grade":      "Flesch-Kincaid Grade",
    "fk_ease":       "Flesch Reading Ease",
}

LABEL3_MAP = {"HUMAN": 0, "class2": 1, "class3_weak": 2, "class3_strong": 2}
LABEL3_NAMES = ["Human", "Generic AI", "Imitated AI"]


# ---------------------------------------------------------------------------
# Tier A: SHAP TreeExplainer on XGBoost
# ---------------------------------------------------------------------------

def explain_tier_a(n_background: int = 200) -> None:
    model_path = MODELS_DIR / "tier_a" / "xgb_3class.pkl"
    if not model_path.exists():
        print("[Tier A] Model not found — run classifiers.py --tier A first.")
        return

    with open(model_path, "rb") as f:
        model = pickle.load(f)

    feat_df = pd.read_csv(PROCESSED / "stylometry_features.csv")
    feat_df["label"] = feat_df["label_class"].map(LABEL3_MAP)
    feat_df = feat_df.dropna(subset=["label"] + STYLOMETRY_FEATURES)
    feat_df["label"] = feat_df["label"].astype(int)

    X = feat_df[STYLOMETRY_FEATURES].values
    y_true = feat_df["label"].values
    y_pred = model.predict(X)
    pretty_names = [FEATURE_PRETTY[f] for f in STYLOMETRY_FEATURES]

    print("[Tier A] Computing SHAP values (TreeExplainer) ...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    # shap_values shape: (n_samples, n_features, n_classes) for multiclass XGBoost
    # or list of arrays; handle both
    if isinstance(shap_values, list):
        # list[n_classes] each (n_samples, n_features)
        shap_3d = np.stack(shap_values, axis=-1)
    else:
        shap_3d = shap_values  # already (n_samples, n_features, n_classes)

    # --- Beeswarm plots per class ---
    class_names = LABEL3_NAMES
    for c_idx, cname in enumerate(class_names):
        sv = shap_3d[:, :, c_idx] if shap_3d.ndim == 3 else shap_3d
        fig, ax = plt.subplots(figsize=(10, 8))
        shap.summary_plot(
            sv, X,
            feature_names=pretty_names,
            class_names=[cname],
            plot_type="dot",
            show=False,
            max_display=21,
        )
        plt.title(f"Tier A SHAP — class: {cname}", fontsize=12, fontweight="bold")
        plt.tight_layout()
        out = FIGURES_DIR / f"tier_a_shap_beeswarm_{cname.replace(' ', '_')}.png"
        plt.savefig(out, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved: {out}")

    # --- Global mean |SHAP| bar chart (across all classes) ---
    mean_abs_shap = np.abs(shap_3d).mean(axis=(0, 2)) if shap_3d.ndim == 3 else np.abs(shap_3d).mean(axis=0)
    fi_df = pd.DataFrame({"feature": pretty_names, "mean_abs_shap": mean_abs_shap})
    fi_df = fi_df.sort_values("mean_abs_shap", ascending=True)

    fig, ax = plt.subplots(figsize=(9, 8))
    ax.barh(fi_df["feature"], fi_df["mean_abs_shap"], color="#1f4e79", alpha=0.85)
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title("Tier A — Global Feature Importance (SHAP)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    out = FIGURES_DIR / "tier_a_shap_global.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")

    # --- Per-class SHAP bar chart ---
    fig, axes = plt.subplots(1, len(class_names), figsize=(6 * len(class_names), 8), sharey=True)
    colors = ["#1f4e79", "#c55a11", "#538135"]
    for c_idx, (cname, ax, color) in enumerate(zip(class_names, axes, colors)):
        sv_c = shap_3d[:, :, c_idx] if shap_3d.ndim == 3 else shap_3d
        mean_c = np.abs(sv_c).mean(axis=0)
        fi_c = pd.DataFrame({"feature": pretty_names, "val": mean_c}).sort_values("val")
        ax.barh(fi_c["feature"], fi_c["val"], color=color, alpha=0.85)
        ax.set_title(f"{cname}", fontsize=10)
        ax.set_xlabel("Mean |SHAP|")
        ax.grid(axis="x", alpha=0.3)
    plt.suptitle("Tier A — Per-Class SHAP Feature Importance", fontsize=12, fontweight="bold")
    plt.tight_layout()
    out = FIGURES_DIR / "tier_a_shap_per_class.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")

    # --- Misclassified examples: show top-5 with waterfall plot ---
    misclassified = np.where(y_pred != y_true)[0]
    n_show = min(5, len(misclassified))
    print(f"  Misclassified: {len(misclassified)}/{len(y_true)} — showing {n_show} waterfalls")
    for rank, idx in enumerate(misclassified[:n_show]):
        pred_cls = y_pred[idx]
        sv_for_pred = shap_3d[idx, :, pred_cls] if shap_3d.ndim == 3 else shap_3d[idx]
        exp = shap.Explanation(
            values=sv_for_pred,
            base_values=explainer.expected_value[pred_cls] if isinstance(explainer.expected_value, (list, np.ndarray)) else explainer.expected_value,
            data=X[idx],
            feature_names=pretty_names,
        )
        fig, ax = plt.subplots(figsize=(10, 5))
        shap.waterfall_plot(exp, max_display=15, show=False)
        plt.title(
            f"Misclassified #{rank+1}: true={LABEL3_NAMES[y_true[idx]]}, "
            f"pred={LABEL3_NAMES[pred_cls]}",
            fontsize=10,
        )
        plt.tight_layout()
        out = FIGURES_DIR / f"tier_a_waterfall_mis{rank+1}.png"
        plt.savefig(out, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"    Waterfall: {out}")

    print("[Tier A] SHAP analysis complete.")


# ---------------------------------------------------------------------------
# Tier C: Integrated Gradients (Captum) + SHAP text on RoBERTa-LoRA
# ---------------------------------------------------------------------------

def explain_tier_c(n_ig_examples: int = 8) -> None:
    model_dir = MODELS_DIR / "tier_c" / "roberta_lora_3class"
    if not model_dir.exists():
        print("[Tier C] Model not found — run classifiers.py --tier C first.")
        return

    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from peft import PeftModel

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Tier C] Device: {device}")

    print("[Tier C] Loading tokenizer and model ...")
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))

    base = AutoModelForSequenceClassification.from_pretrained(
        "roberta-base", num_labels=3, ignore_mismatched_sizes=True
    )
    model = PeftModel.from_pretrained(base, str(model_dir))
    model.eval().to(device)

    # Load test data
    feat_df = pd.read_csv(PROCESSED / "stylometry_features.csv")
    feat_df["label"] = feat_df["label_class"].map(LABEL3_MAP)
    feat_df = feat_df.dropna(subset=["label", "text"])
    feat_df["label"] = feat_df["label"].astype(int)
    texts = feat_df["text"].tolist()
    labels = feat_df["label"].tolist()

    # --- Integrated Gradients via Captum ---
    try:
        from captum.attr import IntegratedGradients, LayerIntegratedGradients
    except ImportError:
        print("[Tier C] captum not installed — skipping Integrated Gradients.")
        print("  Install with: pip install captum")
        _shap_tier_c(model, tokenizer, device, texts, labels)
        return

    print("[Tier C] Computing Integrated Gradients on token embeddings ...")

    def predict_fn(input_ids, attention_mask):
        return model(input_ids=input_ids, attention_mask=attention_mask).logits

    # LayerIntegratedGradients intercepts word_embeddings during forward pass;
    # must pass input_ids (not inputs_embeds) so the layer is actually called.
    emb_layer = model.roberta.embeddings.word_embeddings
    lig = LayerIntegratedGradients(predict_fn, emb_layer)

    # Sample `n_ig_examples` paragraphs, one per class, balanced
    from collections import defaultdict
    per_class_idx = defaultdict(list)
    for i, lab in enumerate(labels):
        per_class_idx[lab].append(i)

    examples = []
    for cls in range(3):
        idxs = per_class_idx.get(cls, [])
        np.random.seed(42)
        chosen = np.random.choice(idxs, size=min(n_ig_examples // 3 + 1, len(idxs)), replace=False)
        examples.extend([(i, cls) for i in chosen])
    examples = examples[:n_ig_examples]

    for ex_num, (text_idx, true_label) in enumerate(examples):
        text = texts[text_idx]
        enc = tokenizer(text, return_tensors="pt", max_length=256, truncation=True, padding="max_length")
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)

        with torch.no_grad():
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            pred_label = logits.argmax(dim=1).item()

        baseline_ids = torch.zeros_like(input_ids)
        try:
            attributions, delta = lig.attribute(
                inputs=input_ids,
                baselines=baseline_ids,
                additional_forward_args=(attention_mask,),
                target=pred_label,
                n_steps=50,
                return_convergence_delta=True,
            )
            attrs = attributions.sum(dim=-1).squeeze(0).cpu().numpy()
            attrs = attrs / (np.abs(attrs).max() + 1e-9)

            tokens = tokenizer.convert_ids_to_tokens(input_ids[0].cpu().tolist())
            # Filter padding
            n_real = attention_mask[0].sum().item()
            tokens = tokens[:n_real]
            attrs = attrs[:n_real]

            _plot_token_attributions(
                tokens, attrs, true_label, pred_label,
                title=f"Integrated Gradients (Ex {ex_num+1}): "
                      f"true={LABEL3_NAMES[true_label]}, pred={LABEL3_NAMES[pred_label]}",
                out_path=FIGURES_DIR / f"tier_c_ig_ex{ex_num+1:02d}.png",
            )
        except Exception as e:
            print(f"  IG failed for example {ex_num+1}: {e}")

    _shap_tier_c(model, tokenizer, device, texts, labels)
    print("[Tier C] Explainability complete.")


def _plot_token_attributions(
    tokens: list, attrs: np.ndarray, true_label: int, pred_label: int,
    title: str, out_path: Path, max_tokens: int = 60
) -> None:
    tokens = tokens[:max_tokens]
    attrs = attrs[:max_tokens]

    fig, ax = plt.subplots(figsize=(max(10, len(tokens) * 0.25), 3))
    colors = ["#d62728" if a < 0 else "#1f77b4" for a in attrs]
    ax.bar(range(len(tokens)), attrs, color=colors, alpha=0.8)
    ax.set_xticks(range(len(tokens)))
    ax.set_xticklabels(tokens, rotation=90, fontsize=6)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_ylabel("Normalized Attribution")
    ax.set_title(title, fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


def _shap_tier_c(model, tokenizer, device, texts, labels, n_samples: int = 50) -> None:
    """SHAP text perturbation explainer on RoBERTa-LoRA (subset for speed)."""
    import torch

    print("[Tier C] Running SHAP partition explainer (text) on 20 samples ...")

    def predict_proba(text_list):
        results = []
        for t in text_list:
            enc = tokenizer(
                t, return_tensors="pt", max_length=256, truncation=True, padding="max_length"
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            with torch.no_grad():
                logits = model(**enc).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
            results.append(probs)
        return np.array(results)

    # Sample balanced across classes
    from collections import defaultdict
    per_cls = defaultdict(list)
    for i, lab in enumerate(labels):
        per_cls[lab].append(i)

    chosen_idx = []
    per_cls_n = n_samples // 3 + 1
    for cls in range(3):
        pool = per_cls.get(cls, [])
        n = min(per_cls_n, len(pool))
        chosen_idx.extend(np.random.RandomState(42).choice(pool, size=n, replace=False).tolist())
    chosen_idx = chosen_idx[:n_samples]
    sample_texts = [texts[i] for i in chosen_idx]
    sample_labels = [labels[i] for i in chosen_idx]

    masker = shap.maskers.Text(tokenizer=r"\W+")
    explainer = shap.Explainer(predict_proba, masker, output_names=LABEL3_NAMES)

    shap_values = explainer(sample_texts[:20])  # limit to 20 for speed

    # Per-class bar chart: top words that push toward each class
    for cls_idx, cls_name in enumerate(LABEL3_NAMES):
        try:
            # Aggregate mean SHAP per word across all 20 samples
            sv_cls = shap_values[:, :, cls_idx]  # (n_samples, n_words)
            # Build word -> mean_shap mapping
            word_shap = {}
            for sample_i in range(len(shap_values)):
                sv_row = sv_cls[sample_i].values if hasattr(sv_cls[sample_i], 'values') else np.array(sv_cls[sample_i])
                words = shap_values[sample_i].data
                for w, s in zip(words, sv_row):
                    w_low = str(w).lower().strip()
                    if w_low not in word_shap:
                        word_shap[w_low] = []
                    word_shap[w_low].append(float(s))

            if not word_shap:
                print(f"  No SHAP data for {cls_name}")
                continue

            word_mean = {w: np.mean(vals) for w, vals in word_shap.items() if len(vals) >= 2}
            if not word_mean:
                word_mean = {w: np.mean(vals) for w, vals in word_shap.items()}

            sorted_words = sorted(word_mean.items(), key=lambda x: x[1])
            top_neg = sorted_words[:10]   # words pushing AGAINST this class
            top_pos = sorted_words[-10:]  # words pushing TOWARD this class

            words_plot = [w for w, _ in top_neg + top_pos]
            vals_plot = [v for _, v in top_neg + top_pos]
            colors = ["#d62728" if v < 0 else "#1f77b4" for v in vals_plot]

            fig, ax = plt.subplots(figsize=(10, 5))
            y_pos = range(len(words_plot))
            ax.barh(list(y_pos), vals_plot, color=colors, alpha=0.85)
            ax.set_yticks(list(y_pos))
            ax.set_yticklabels(words_plot, fontsize=8)
            ax.axvline(0, color="black", linewidth=0.8)
            ax.set_xlabel("Mean SHAP value")
            ax.set_title(
                f"Tier C SHAP — words signaling '{cls_name}'\n"
                f"(blue=toward class, red=away from class)",
                fontsize=10, fontweight="bold"
            )
            plt.tight_layout()
            out = FIGURES_DIR / f"tier_c_shap_words_{cls_name.replace(' ', '_')}.png"
            plt.savefig(out, dpi=150, bbox_inches="tight")
            plt.close()
            print(f"  Saved: {out}")
        except Exception as e:
            print(f"  SHAP word plot failed for {cls_name}: {e}")

    # Save SHAP force-plot HTML for first AI-classified example
    try:
        ai_samples = [(i, l) for i, l in enumerate(sample_labels[:20]) if l in (1, 2)]
        if ai_samples:
            ex_i = ai_samples[0][0]
            cls_idx = sample_labels[ai_samples[0][0]]
            sv = shap_values[ex_i, :, cls_idx]
            force_plot = shap.plots.force(sv, matplotlib=False, show=False)
            html_out = FIGURES_DIR / "tier_c_shap_text_example.html"
            shap.save_html(str(html_out), force_plot)
            print(f"  Saved SHAP HTML: {html_out}")
    except Exception as e:
        print(f"  SHAP HTML save failed: {e}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tier", choices=["A", "B", "C"], default=None,
        help="Which tier to explain (default: A only, B/C require trained models)"
    )
    args = parser.parse_args()
    tier = args.tier or "A"

    if "A" in tier:
        explain_tier_a()
    if "B" in tier:
        print("[Tier B] SHAP/IG for FNN: placeholder — run after Tier B training.")
    if "C" in tier:
        explain_tier_c()


if __name__ == "__main__":
    main()
