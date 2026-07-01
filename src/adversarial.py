"""
adversarial.py

Task 4: The Turing Test — Genetic Algorithm with LLM-as-Mutator.

Two GA variants:
  Variant 1 (LLM-Mutator) — matches task spec:
    Population: full text paragraphs
    Fitness:    P(Human | text) from classifier
    Selection:  keep top-k by fitness
    Mutation:   Ollama/gemma3:4b rewrites the paragraph to change rhythm/structure
    Goal:       reach P(Human) >= 0.90

  Variant 2 (Synonym-Mask, baseline) — binary mask + WordNet synonyms:
    Shows that word-level attacks fail against a stylometric classifier.
    This is the negative result: synonym swaps preserve syntactic structure,
    so stylometric features are unchanged and the classifier is not fooled.

The contrast between Variant 1 and Variant 2 is the key research finding of Task 4.

Usage:
  python adversarial.py --mode llm    # LLM-mutator GA (task spec)
  python adversarial.py --mode syn    # synonym-mask GA (baseline/negative result)
  python adversarial.py --mode both   # run both, compare
  python adversarial.py --personal    # run your own text through the detector
"""

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(line_buffering=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROCESSED   = ROOT / "corpus" / "processed"
MODELS_DIR  = ROOT / "models_clean"
RESULTS_DIR = ROOT / "results" / "adversarial_clean"
FIGURES_DIR = ROOT / "figures" / "adversarial_clean"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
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
LABEL3_MAP = {"HUMAN": 0, "class2": 1, "class3_weak": 2, "class3_strong": 2}


# ---------------------------------------------------------------------------
# Shared: load XGBoost + stylometric predict_fn
# ---------------------------------------------------------------------------

def load_tier_a():
    import pickle
    import spacy
    import textstat
    from collections import Counter

    model_path = MODELS_DIR / "tier_a" / "xgb_3class.pkl"
    if not model_path.exists():
        raise FileNotFoundError("Tier A model not found — run classifiers.py --tier A first.")
    with open(model_path, "rb") as f:
        xgb = pickle.load(f)

    nlp = spacy.load("en_core_web_sm", disable=["lemmatizer"])

    def _feats(text, doc):
        tokens = [t for t in doc if not t.is_space]
        words  = [t for t in tokens if t.is_alpha]
        wtexts = [t.lower_ for t in words]
        sents  = list(doc.sents)
        tot_t  = max(len(tokens), 1)
        tot_w  = max(len(words), 1)
        ns     = max(len(sents), 1)
        freq   = Counter(wtexts)
        ttr    = len(freq) / tot_w
        win = 100
        sv = [len(set(wtexts[i:i+win])) / win for i in range(0, len(wtexts)-win+1, win)]
        sttr = float(np.mean(sv)) if sv else ttr
        hapax = sum(1 for v in freq.values() if v == 1) / tot_w
        mwl   = float(np.mean([len(w) for w in wtexts])) if wtexts else 0.0
        sl    = [len([t for t in s if t.is_alpha]) for s in sents]
        msl   = float(np.mean(sl)) if sl else 0.0
        sdsl  = float(np.std(sl)) if len(sl) > 1 else 0.0
        pc    = Counter(t.pos_ for t in tokens)
        def pr(tag): return pc.get(tag, 0) / tot_t
        def td(t, d=0): return d if t.head == t else td(t.head, d+1)
        depths = [max(td(t) for t in s) if list(s) else 0 for s in sents]
        mdep  = float(np.mean(depths)) if depths else 0.0
        pt    = [t.text for t in tokens if t.is_punct]
        pd_   = len(pt) / tot_t
        return [
            ttr, sttr, hapax, mwl, msl, sdsl,
            pr("NOUN"), pr("VERB"), pr("ADJ"), pr("ADV"), pr("PROPN"),
            mdep, pd_,
            pt.count(",") / ns, pt.count(";") / ns, pt.count(":") / ns,
            (pt.count("—") + pt.count("–")) / ns,
            pt.count("!") / ns, pt.count("?") / ns,
            textstat.flesch_kincaid_grade(text),
            textstat.flesch_reading_ease(text),
        ]

    def predict_fn(text: str) -> np.ndarray:
        doc = nlp(text)
        return xgb.predict_proba([_feats(text, doc)])[0]

    return predict_fn


# ---------------------------------------------------------------------------
# Variant 1: LLM-as-Mutator GA (task spec)
# ---------------------------------------------------------------------------

MUTATE_PROMPTS = [
    ('rhythm',
     'Rewrite the following paragraph to change the rhythm of the sentences '
     'while keeping the same vocabulary and meaning. Vary sentence lengths; '
     'mix short punchy sentences with longer complex ones. Output only the '
     'rewritten paragraph.\n\n{text}'),
    ('archaic',
     'Rewrite the following paragraph to introduce subtle grammatical '
     'idiosyncrasies and a few rare archaic words, as if written by a '
     'Victorian author. Keep the meaning intact. Output only the rewritten '
     'paragraph.\n\n{text}'),
    ('conversational',
     'Rewrite the following paragraph to sound less structured and more '
     'natural, as if a human wrote it in a stream-of-consciousness style. '
     'Add occasional asides, em-dashes, and varied clause nesting. Output '
     'only the rewritten paragraph.\n\n{text}'),
    ('punctuation',
     'Rewrite the following paragraph to use richer punctuation: add '
     'semicolons, em-dashes, and parenthetical asides. Do not change the '
     'core vocabulary or meaning. Output only the rewritten paragraph.'
     '\n\n{text}'),
]


def llm_mutate(text: str, model: str = "gemma3:4b") -> str:
    import ollama
    prompt_name, prompt_tmpl = random.choice(MUTATE_PROMPTS)
    prompt = prompt_tmpl.format(text=text)
    try:
        resp = ollama.generate(model=model, prompt=prompt, options={"temperature": 0.9})
        result = resp["response"].strip()
        # Strip any preamble the model might add
        lines = result.split("\n")
        lines = [l for l in lines if not l.lower().startswith(("here", "rewritten", "output"))]
        return "\n".join(lines).strip() or text
    except Exception as e:
        print(f"    LLM mutation failed: {e}")
        return text


def ga_llm(
    initial_text: str,
    predict_fn,
    pop_size: int = 10,
    n_gens: int = 10,
    top_k: int = 3,
    target_p: float = 0.90,
    model: str = "gemma3:4b",
    seed: int = 42,
) -> dict:
    """
    LLM-as-Mutator GA (matches task spec).
    Population = list of text variants (not bit masks).
    """
    random.seed(seed)

    # Initial population: original + LLM-mutated variants
    print(f"    Generating initial population ({pop_size} variants) ...")
    population = [initial_text]
    for _ in range(pop_size - 1):
        population.append(llm_mutate(initial_text, model))

    best_text = initial_text
    best_p    = float(predict_fn(initial_text)[0])
    history   = []

    for gen in range(n_gens):
        scored = [(t, float(predict_fn(t)[0])) for t in population]
        scored.sort(key=lambda x: x[1], reverse=True)

        gen_best_p = scored[0][1]
        history.append(gen_best_p)

        if gen_best_p > best_p:
            best_p    = gen_best_p
            best_text = scored[0][0]

        print(f"    Gen {gen+1:2d} | best P(Human)={gen_best_p:.3f} | pop best: "
              f"{[f'{p:.3f}' for _, p in scored[:3]]}")

        if best_p >= target_p:
            print(f"    Goal reached (P >= {target_p:.0%}) at generation {gen+1}!")
            break

        # Select top-k, mutate to fill new population
        selected   = [t for t, _ in scored[:top_k]]
        population = selected[:]
        while len(population) < pop_size:
            parent = random.choice(selected)
            population.append(llm_mutate(parent, model))

    final_probs = predict_fn(best_text)
    return {
        "original_text":    initial_text,
        "adversarial_text": best_text,
        "original_p_human": float(predict_fn(initial_text)[0]),
        "final_p_human":    float(final_probs[0]),
        "final_probs":      [float(x) for x in final_probs],
        "predicted_class":  int(final_probs.argmax()),
        "success":          bool(best_p >= target_p),
        "fitness_history":  [float(x) for x in history],
        "n_generations":    len(history),
    }


def run_llm_attack(n_examples: int = 20, pop_size: int = 10, n_gens: int = 10) -> None:
    print("\n[Task 4 / LLM-Mutator GA]")
    predict_fn = load_tier_a()

    feat_df = pd.read_csv(PROCESSED / "stylometry_features.csv")
    feat_df["label"] = feat_df["label_class"].map(LABEL3_MAP)
    ai_df = feat_df[feat_df["label"].isin([1, 2])].dropna(subset=["text"])
    sample = ai_df.sample(n=min(n_examples, len(ai_df)), random_state=42)

    results, curves = [], []
    for i, (_, row) in enumerate(sample.iterrows()):
        text = row["text"]
        p0   = float(predict_fn(text)[0])
        print(f"\n  [{i+1}/{len(sample)}] class={row['label_class']} | P(human) start={p0:.3f}")
        if p0 >= 0.90:
            print("    Already classified as Human — skipping")
            continue

        res = ga_llm(text, predict_fn, pop_size=pop_size, n_gens=n_gens, seed=i)
        res["original_class"] = row["label_class"]
        res["author"]         = row.get("author", "")
        results.append(res)
        curves.append(res.pop("fitness_history"))

        status = "SUCCESS" if res["success"] else "FAIL"
        print(f"  => {status} | P(human): {res['original_p_human']:.3f} -> {res['final_p_human']:.3f}")

    _save_results("llm", results, curves)


# ---------------------------------------------------------------------------
# Variant 2: Synonym-mask GA (baseline — illustrates why it fails)
# ---------------------------------------------------------------------------

def synonym_replace(tokens: list, mask: np.ndarray) -> str:
    try:
        import nltk
        from nltk.corpus import wordnet
        from nltk import pos_tag
        nltk.download("wordnet", quiet=True)
        nltk.download("averaged_perceptron_tagger_eng", quiet=True)
    except ImportError:
        return " ".join(tokens)

    tagged = pos_tag(tokens)
    result = []
    for i, (tok, tag) in enumerate(tagged):
        if mask[i] == 0 or not tok.isalpha():
            result.append(tok)
            continue
        wn_pos = ({"JJ": wordnet.ADJ, "RB": wordnet.ADV,
                   "NN": wordnet.NOUN, "VB": wordnet.VERB}
                  .get(tag[:2]))
        syns = wordnet.synsets(tok.lower(), pos=wn_pos) if wn_pos else []
        cands = [l.replace("_", " ") for ss in syns for l in ss.lemma_names()
                 if l.lower() != tok.lower()]
        result.append(cands[0] if cands else tok)
    return " ".join(result)


def ga_synonym(text, predict_fn, pop_size=30, n_gens=60, seed=0):
    tokens = text.split()
    n = len(tokens)
    rng = np.random.RandomState(seed)

    def fitness(mask):
        mod = synonym_replace(tokens, mask)
        p   = predict_fn(mod)[0]
        pen = mask.sum() / max(n, 1)
        return float(p) - 0.3 * pen

    pop = [(rng.random(n) < rng.uniform(0.05, 0.25)).astype(np.int8)
           for _ in range(pop_size)]
    fits = [fitness(m) for m in pop]
    best_mask = pop[np.argmax(fits)].copy()
    best_fit  = max(fits)
    history   = [best_fit]

    for _ in range(n_gens):
        new_pop = []
        while len(new_pop) < pop_size:
            i1, i2 = rng.choice(len(pop), 2, replace=False)
            pt = rng.randint(1, n) if n > 1 else 1
            c1 = np.concatenate([pop[i1][:pt], pop[i2][pt:]])
            c2 = np.concatenate([pop[i2][:pt], pop[i1][pt:]])
            for c in [c1, c2]:
                flip = rng.random(n) < 0.05
                new_pop.append(np.where(flip, 1 - c, c).astype(np.int8))
        pop  = new_pop[:pop_size]
        fits = [fitness(m) for m in pop]
        if max(fits) > best_fit:
            best_fit  = max(fits)
            best_mask = pop[np.argmax(fits)].copy()
        history.append(best_fit)

    best_text   = synonym_replace(tokens, best_mask)
    final_probs = predict_fn(best_text)
    return {
        "original_text":    text,
        "adversarial_text": best_text,
        "original_p_human": float(predict_fn(text)[0]),
        "final_p_human":    float(final_probs[0]),
        "final_probs":      [float(x) for x in final_probs],
        "predicted_class":  int(final_probs.argmax()),
        "success":          bool(final_probs.argmax() == 0),
        "n_edits":          int(best_mask.sum()),
        "n_tokens":         n,
        "fitness_history":  [float(x) for x in history],
    }


def run_synonym_attack(n_examples: int = 30) -> None:
    print("\n[Task 4 / Synonym-Mask GA (baseline)]")
    predict_fn = load_tier_a()

    feat_df = pd.read_csv(PROCESSED / "stylometry_features.csv")
    feat_df["label"] = feat_df["label_class"].map(LABEL3_MAP)
    ai_df = feat_df[feat_df["label"].isin([1, 2])].dropna(subset=["text"])
    sample = ai_df.sample(n=min(n_examples, len(ai_df)), random_state=42)

    results, curves = [], []
    for i, (_, row) in enumerate(sample.iterrows()):
        text = row["text"]
        p0   = float(predict_fn(text)[0])
        if p0 >= 0.90:
            continue
        res = ga_synonym(text, predict_fn, seed=i)
        res["original_class"] = row["label_class"]
        res["author"]         = row.get("author", "")
        results.append(res)
        curves.append(res.pop("fitness_history"))
        status = "SUCCESS" if res["success"] else "FAIL"
        print(f"  [{i+1}/{len(sample)}] {status} "
              f"edits={res['n_edits']}/{res['n_tokens']} "
              f"P(human): {res['original_p_human']:.3f} -> {res['final_p_human']:.3f}")

    _save_results("synonym", results, curves)


# ---------------------------------------------------------------------------
# Personal test
# ---------------------------------------------------------------------------

def personal_test(text: str) -> None:
    print("\n[Task 4 / Personal Test]")
    predict_fn = load_tier_a()
    probs = predict_fn(text)
    labels = ["Human", "Generic AI", "Imitated AI"]
    pred   = int(probs.argmax())
    print(f"  Input length: {len(text.split())} words")
    print(f"  Predicted: {labels[pred]} (confidence {probs[pred]:.1%})")
    for i, (lbl, p) in enumerate(zip(labels, probs)):
        bar = "#" * int(p * 40)
        print(f"  {lbl:12s}: [{bar:<40s}] {p:.3f}")

    if pred != 0:
        print("\n  Running LLM-mutator GA to humanize your text ...")
        res = ga_llm(text, predict_fn, pop_size=5, n_gens=5)
        print(f"\n  After GA: P(Human) = {res['final_p_human']:.3f}")
        if res["success"]:
            print("  Successfully humanized! Best version:")
        else:
            print("  Could not fully humanize. Best attempt:")
        print(f"\n  {res['adversarial_text']}\n")


# ---------------------------------------------------------------------------
# Shared output helpers
# ---------------------------------------------------------------------------

def _save_results(tag: str, results: list, curves: list) -> None:
    if not results:
        print(f"  No results to save for {tag}.")
        return

    out = RESULTS_DIR / f"adversarial_{tag}.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(f"\n  Results saved: {out}")

    success_rate = sum(1 for r in results if r["success"]) / len(results)
    print(f"  Success rate: {success_rate:.1%} ({sum(r['success'] for r in results)}/{len(results)})")
    print(f"  Mean P(Human) before: {np.mean([r['original_p_human'] for r in results]):.3f}")
    print(f"  Mean P(Human) after:  {np.mean([r['final_p_human']    for r in results]):.3f}")

    # Fitness curve plot
    if curves:
        fig, ax = plt.subplots(figsize=(10, 5))
        for c in curves:
            ax.plot(c, alpha=0.3, color="#2e75b6", linewidth=1)
        lens = [len(c) for c in curves]
        min_len = min(lens)
        if min_len > 0:
            mean_c = np.mean([c[:min_len] for c in curves], axis=0)
            ax.plot(mean_c, color="#c55a11", linewidth=2.5, label="Mean")
        ax.axhline(0.90, color="green", linestyle="--", linewidth=1, label="Goal P=0.90")
        ax.set_xlabel("Generation")
        ax.set_ylabel("Best P(Human) [penalized]")
        ax.set_title(f"GA Fitness Curves ({tag})", fontsize=12, fontweight="bold")
        ax.legend()
        plt.tight_layout()
        fig_out = FIGURES_DIR / f"{tag}_fitness_curves.png"
        plt.savefig(fig_out, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Fitness curves: {fig_out}")

    # Before/after scatter
    fig, ax = plt.subplots(figsize=(6, 6))
    for r in results:
        color = "#538135" if r["success"] else "#c55a11"
        ax.scatter(r["original_p_human"], r["final_p_human"],
                   c=color, alpha=0.8, s=60, edgecolors="white", linewidths=0.5)
        ax.annotate("", xy=(r["original_p_human"], r["final_p_human"]),
                    xytext=(r["original_p_human"], r["original_p_human"]),
                    arrowprops=dict(arrowstyle="->", color=color, alpha=0.3))
    ax.axline((0, 0), slope=1, color="gray", linestyle="--", linewidth=1)
    ax.axhline(0.90, color="green", linestyle=":", linewidth=1, label="Goal 0.90")
    ax.set_xlim(-0.05, 1.05); ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("P(Human) before attack")
    ax.set_ylabel("P(Human) after attack")
    ax.set_title(f"Adversarial Attack ({tag})", fontsize=11, fontweight="bold")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#538135", label="Success"),
                       Patch(color="#c55a11", label="Failure")])
    plt.tight_layout()
    scatter_out = FIGURES_DIR / f"{tag}_scatter.png"
    plt.savefig(scatter_out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Scatter plot: {scatter_out}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["llm", "syn", "both"], default="llm")
    parser.add_argument("--n",    type=int, default=20, help="Examples to attack")
    parser.add_argument("--gens", type=int, default=10, help="GA generations")
    parser.add_argument("--pop",  type=int, default=10, help="Population size")
    parser.add_argument("--personal", type=str, default=None,
                        help="Path to a text file to test as personal input")
    args = parser.parse_args()

    if args.personal:
        with open(args.personal, encoding="utf-8") as f:
            text = f.read().strip()
        personal_test(text)
        return

    if args.mode in ("llm", "both"):
        run_llm_attack(n_examples=args.n, pop_size=args.pop, n_gens=args.gens)
    if args.mode in ("syn", "both"):
        run_synonym_attack(n_examples=args.n)


if __name__ == "__main__":
    main()
