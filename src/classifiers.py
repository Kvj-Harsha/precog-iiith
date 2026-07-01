"""
classifiers.py

Task 2: Three-tier authorship/origin classifier.

  Tier A — XGBoost on Task-1 stylometric features (21 hand-crafted features)
  Tier B — Feed-forward neural network on averaged FastText word embeddings
  Tier C — RoBERTa-base fine-tuned with LoRA (PEFT)

Each tier:
  - Trains on the 3-class problem: 0=HUMAN, 1=generic-AI, 2=style-imitated-AI
  - Also trains the 4-class ablation: 0=HUMAN, 1=generic-AI,
    2=style-imitated-weak, 3=style-imitated-strong
  - Reports accuracy, macro-F1, per-class F1, confusion matrix
  - Saves model artefacts under models/<tier>/

Usage:
  python classifiers.py --tier A          # Tier A only
  python classifiers.py --tier B          # Tier B only
  python classifiers.py --tier C          # Tier C only (needs GPU or long CPU run)
  python classifiers.py                   # all tiers

Prerequisite: run stylometry.py (produces stylometry_features.csv)
              and build_dataset.py (produces final_dataset.csv).
              Tier A works with stylometry_features.csv alone.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(line_buffering=True)

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "corpus" / "processed"
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "figures"
MODELS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(exist_ok=True)

STYLOMETRY_FEATURES = [
    "ttr", "sttr", "hapax_ratio", "mean_word_len",
    "mean_sent_len", "std_sent_len",
    "pos_noun", "pos_verb", "pos_adj", "pos_adv", "pos_propn",
    "mean_dep_depth",
    "punct_density", "comma_rate", "semicolon_rate", "colon_rate",
    "dash_rate", "excl_rate", "quest_rate",
    "fk_grade", "fk_ease",
]

LABEL3_MAP = {
    "HUMAN": 0, "class2": 1, "class3_weak": 2, "class3_strong": 2,
}
LABEL4_MAP = {
    "HUMAN": 0, "class2": 1, "class3_weak": 2, "class3_strong": 3,
}
LABEL3_NAMES = ["Human", "Generic AI", "Imitated AI"]
LABEL4_NAMES = ["Human", "Generic AI", "Imitated AI (weak)", "Imitated AI (strong)"]


# ---------------------------------------------------------------------------
# Shared utilities
# ---------------------------------------------------------------------------

def _split(df, label_col, test_size=0.15, val_size=0.15, seed=42,
           min_class_size: int = 10):
    """Stratified 70/15/15 split. Falls back to non-stratified when any class
    has fewer than `min_class_size` samples (raises ValueError otherwise)."""
    from sklearn.model_selection import train_test_split
    idx = df.index.tolist()
    y = df[label_col]
    min_count = y.value_counts().min()
    stratify = y.loc[idx] if min_count >= min_class_size else None
    if stratify is None:
        print(f"  Warning: min class count={min_count} < {min_class_size}; "
              "using non-stratified split")
    train_idx, tmp_idx = train_test_split(
        idx, test_size=test_size + val_size, random_state=seed, stratify=stratify
    )
    stratify2 = y.loc[tmp_idx] if stratify is not None else None
    val_idx, test_idx = train_test_split(
        tmp_idx, test_size=0.5, random_state=seed, stratify=stratify2
    )
    return train_idx, val_idx, test_idx


def _class_weights(y_train):
    from sklearn.utils.class_weight import compute_class_weight
    classes = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=classes, y=y_train)
    return dict(zip(classes, weights))


def _report(name: str, y_true, y_pred, label_names: list, out_dir: Path) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import (
        accuracy_score, classification_report, confusion_matrix, f1_score,
    )

    acc = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)

    # Only pass label_names for classes that actually appear in the test data
    present_labels = sorted(set(y_true) | set(y_pred))
    present_names = [label_names[i] for i in present_labels if i < len(label_names)]
    report = classification_report(
        y_true, y_pred, labels=present_labels,
        target_names=present_names, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=present_labels)

    print(f"\n{'='*60}")
    print(f"{name}")
    print(f"  Accuracy : {acc:.4f}")
    print(f"  F1 Macro : {f1_macro:.4f}")
    print(classification_report(
        y_true, y_pred, labels=present_labels,
        target_names=present_names, zero_division=0
    ))

    # Confusion matrix plot
    fig, ax = plt.subplots(figsize=(max(5, len(present_names) * 1.5),
                                    max(4, len(present_names) * 1.3)))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", ax=ax,
        xticklabels=present_names, yticklabels=present_names,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"{name} — Confusion Matrix")
    plt.tight_layout()
    slug = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
    cm_path = FIGURES_DIR / f"cm_{slug}.png"
    plt.savefig(cm_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Confusion matrix: {cm_path}")

    metrics = {"accuracy": acc, "f1_macro": f1_macro, "report": report}
    return metrics


def _save_metrics(metrics: dict, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)


# ---------------------------------------------------------------------------
# Tier A: XGBoost on stylometric features
# ---------------------------------------------------------------------------

def _load_stylo_data(n_classes: int):
    path = PROCESSED / "stylometry_features.csv"
    if not path.exists():
        raise FileNotFoundError(
            "stylometry_features.csv not found — run stylometry.py first."
        )
    df = pd.read_csv(path)
    label_map = LABEL3_MAP if n_classes == 3 else LABEL4_MAP
    df["label"] = df["label_class"].map(label_map)
    df = df.dropna(subset=["label"] + STYLOMETRY_FEATURES)
    df["label"] = df["label"].astype(int)
    return df


def run_tier_a() -> None:
    import pickle
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from xgboost import XGBClassifier

    out_dir = MODELS_DIR / "tier_a"
    out_dir.mkdir(exist_ok=True)

    for n_classes, label_names in [(3, LABEL3_NAMES), (4, LABEL4_NAMES)]:
        tag = f"{n_classes}class"
        print(f"\n[Tier A / {tag}]")

        df = _load_stylo_data(n_classes)
        if df["label"].nunique() < n_classes:
            print(f"  Only {df['label'].nunique()} classes present — skipping {tag}")
            continue

        train_idx, val_idx, test_idx = _split(df, "label")
        X_train = df.loc[train_idx, STYLOMETRY_FEATURES].values
        y_train = df.loc[train_idx, "label"].values
        X_val   = df.loc[val_idx,   STYLOMETRY_FEATURES].values
        y_val   = df.loc[val_idx,   "label"].values
        X_test  = df.loc[test_idx,  STYLOMETRY_FEATURES].values
        y_test  = df.loc[test_idx,  "label"].values

        cw = _class_weights(y_train)
        sample_weight = np.array([cw[y] for y in y_train])

        model = XGBClassifier(
            n_estimators=400,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="multi:softprob",
            num_class=n_classes,
            eval_metric="mlogloss",
            random_state=42,
            n_jobs=-1,
            verbosity=0,
        )
        model.fit(
            X_train, y_train,
            sample_weight=sample_weight,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )

        y_pred = model.predict(X_test)
        metrics = _report(f"Tier A ({tag})", y_test, y_pred, label_names, out_dir)

        # Feature importance plot
        importances = model.feature_importances_
        fi_df = pd.DataFrame({"feature": STYLOMETRY_FEATURES, "importance": importances})
        fi_df = fi_df.sort_values("importance", ascending=True)

        fig, ax = plt.subplots(figsize=(8, 8))
        ax.barh(fi_df["feature"], fi_df["importance"], color="#2e75b6")
        ax.set_xlabel("XGBoost Feature Importance (gain)")
        ax.set_title(f"Tier A {tag} — Feature Importance")
        plt.tight_layout()
        fi_path = FIGURES_DIR / f"tier_a_{tag}_feature_importance.png"
        plt.savefig(fi_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Feature importance: {fi_path}")

        model_path = out_dir / f"xgb_{tag}.pkl"
        with open(model_path, "wb") as f:
            pickle.dump(model, f)
        print(f"  Model saved: {model_path}")

        _save_metrics(metrics, out_dir / f"metrics_{tag}.json")


# ---------------------------------------------------------------------------
# Tier B: FNN on FastText / word2vec mean embeddings
# ---------------------------------------------------------------------------

def _mean_embed(texts: list[str], model) -> np.ndarray:
    import re
    vecs = []
    for text in texts:
        words = re.findall(r"[a-z']+", text.lower())
        word_vecs = [model[w] for w in words if w in model]
        vecs.append(np.mean(word_vecs, axis=0) if word_vecs else np.zeros(model.vector_size))
    return np.array(vecs)


def run_tier_b() -> None:
    import pickle
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    import gensim.downloader as gensim_api

    out_dir = MODELS_DIR / "tier_b"
    out_dir.mkdir(exist_ok=True)

    print("\n[Tier B] Loading FastText embeddings (fasttext-wiki-news-subwords-300) …")
    print("  (First run downloads ~1GB; subsequent runs use cache.)")
    wv = gensim_api.load("fasttext-wiki-news-subwords-300")
    embed_dim = wv.vector_size
    print(f"  Loaded: dim={embed_dim}, vocab={len(wv.key_to_index):,}")

    dataset_path = PROCESSED / "final_dataset.csv"
    stylo_path = PROCESSED / "stylometry_features.csv"
    if dataset_path.exists():
        df = pd.read_csv(dataset_path)
    elif stylo_path.exists():
        df = pd.read_csv(stylo_path)
    else:
        raise FileNotFoundError("Need final_dataset.csv or stylometry_features.csv")

    for n_classes, label_names in [(3, LABEL3_NAMES), (4, LABEL4_NAMES)]:
        tag = f"{n_classes}class"
        print(f"\n[Tier B / {tag}]")

        label_map = LABEL3_MAP if n_classes == 3 else LABEL4_MAP
        df["label"] = df["label_class"].map(label_map).astype("Int64")
        sub = df.dropna(subset=["label", "text"]).copy()
        sub["label"] = sub["label"].astype(int)

        if sub["label"].nunique() < n_classes:
            print(f"  Only {sub['label'].nunique()} classes present — skipping {tag}")
            continue

        train_idx, val_idx, test_idx = _split(sub, "label")

        print("  Computing mean FastText embeddings …")
        X_train = _mean_embed(sub.loc[train_idx, "text"].tolist(), wv)
        X_val   = _mean_embed(sub.loc[val_idx,   "text"].tolist(), wv)
        X_test  = _mean_embed(sub.loc[test_idx,  "text"].tolist(), wv)
        y_train = sub.loc[train_idx, "label"].values
        y_val   = sub.loc[val_idx,   "label"].values
        y_test  = sub.loc[test_idx,  "label"].values

        cw = _class_weights(y_train)
        class_weight_tensor = torch.tensor(
            [cw[i] for i in range(n_classes)], dtype=torch.float32
        )

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"  Device: {device}")

        def make_loader(X, y, shuffle=True):
            ds = TensorDataset(
                torch.tensor(X, dtype=torch.float32),
                torch.tensor(y, dtype=torch.long),
            )
            return DataLoader(ds, batch_size=64, shuffle=shuffle)

        train_loader = make_loader(X_train, y_train, shuffle=True)
        val_loader   = make_loader(X_val,   y_val,   shuffle=False)
        test_loader  = make_loader(X_test,  y_test,  shuffle=False)

        class FNN(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(embed_dim, 512),
                    nn.BatchNorm1d(512),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(512, 256),
                    nn.BatchNorm1d(256),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(256, 128),
                    nn.ReLU(),
                    nn.Linear(128, n_classes),
                )
            def forward(self, x):
                return self.net(x)

        model = FNN().to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weight_tensor.to(device))
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=5, factor=0.5, verbose=False
        )

        best_val_f1, best_state = 0.0, None
        from sklearn.metrics import f1_score

        for epoch in range(1, 51):
            model.train()
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                loss = criterion(model(xb), yb)
                loss.backward()
                optimizer.step()

            model.eval()
            val_preds, val_true = [], []
            with torch.no_grad():
                for xb, yb in val_loader:
                    val_preds.extend(model(xb.to(device)).argmax(1).cpu().tolist())
                    val_true.extend(yb.tolist())
            val_f1 = f1_score(val_true, val_preds, average="macro")
            scheduler.step(1 - val_f1)

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

            if epoch % 10 == 0:
                print(f"    Epoch {epoch:3d} | val F1-macro: {val_f1:.4f}")

        model.load_state_dict(best_state)
        model.eval()
        test_preds, test_true = [], []
        with torch.no_grad():
            for xb, yb in test_loader:
                test_preds.extend(model(xb.to(device)).argmax(1).cpu().tolist())
                test_true.extend(yb.tolist())

        metrics = _report(f"Tier B ({tag})", test_true, test_preds, label_names, out_dir)

        torch.save(best_state, out_dir / f"fnn_{tag}.pt")
        _save_metrics(metrics, out_dir / f"metrics_{tag}.json")
        print(f"  Model saved: {out_dir / f'fnn_{tag}.pt'}")


# ---------------------------------------------------------------------------
# Tier C: RoBERTa-base + LoRA (PEFT)
# ---------------------------------------------------------------------------

def run_tier_c() -> None:
    import torch
    from torch.utils.data import DataLoader, Dataset as TorchDataset
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from peft import LoraConfig, TaskType, get_peft_model
    from sklearn.metrics import f1_score

    out_dir = MODELS_DIR / "tier_c"
    out_dir.mkdir(exist_ok=True)

    MODEL_NAME = "roberta-base"
    MAX_LEN = 256
    BATCH_SIZE = 16
    EPOCHS = 5
    LR = 2e-4

    # LoRA config: target the attention projection layers
    LORA_CFG = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=16,
        lora_alpha=32,
        lora_dropout=0.1,
        bias="none",
        target_modules=["query", "value"],
    )

    dataset_path = PROCESSED / "final_dataset.csv"
    stylo_path   = PROCESSED / "stylometry_features.csv"
    if dataset_path.exists():
        df = pd.read_csv(dataset_path)
    elif stylo_path.exists():
        df = pd.read_csv(stylo_path)
    else:
        raise FileNotFoundError("Need final_dataset.csv or stylometry_features.csv")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    class TextDataset(TorchDataset):
        def __init__(self, texts, labels):
            self.enc = tokenizer(
                list(texts), max_length=MAX_LEN, padding="max_length",
                truncation=True, return_tensors="pt",
            )
            self.labels = torch.tensor(labels, dtype=torch.long)
        def __len__(self):
            return len(self.labels)
        def __getitem__(self, i):
            return {k: v[i] for k, v in self.enc.items()}, self.labels[i]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[Tier C] Device: {device}")

    for n_classes, label_names in [(3, LABEL3_NAMES), (4, LABEL4_NAMES)]:
        tag = f"{n_classes}class"
        print(f"\n[Tier C / {tag}] {MODEL_NAME} + LoRA")

        label_map = LABEL3_MAP if n_classes == 3 else LABEL4_MAP
        df["label"] = df["label_class"].map(label_map).astype("Int64")
        sub = df.dropna(subset=["label", "text"]).copy()
        sub["label"] = sub["label"].astype(int)

        if sub["label"].nunique() < n_classes:
            print(f"  Only {sub['label'].nunique()} classes present — skipping {tag}")
            continue

        train_idx, val_idx, test_idx = _split(sub, "label")

        cw = _class_weights(sub.loc[train_idx, "label"].values)
        class_weight_tensor = torch.tensor(
            [cw[i] for i in range(n_classes)], dtype=torch.float32
        ).to(device)

        def make_loader(idx, shuffle=True):
            ds = TextDataset(
                sub.loc[idx, "text"].values,
                sub.loc[idx, "label"].values,
            )
            return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle, num_workers=0)

        train_loader = make_loader(train_idx, shuffle=True)
        val_loader   = make_loader(val_idx,   shuffle=False)
        test_loader  = make_loader(test_idx,  shuffle=False)

        base_model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_NAME, num_labels=n_classes, ignore_mismatched_sizes=True
        )
        model = get_peft_model(base_model, LORA_CFG)
        model.to(device)

        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        n_total = sum(p.numel() for p in model.parameters())
        print(f"  Trainable params: {n_train:,} / {n_total:,} ({100*n_train/n_total:.2f}%)")

        import torch.nn as nn
        criterion = nn.CrossEntropyLoss(weight=class_weight_tensor)
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.01
        )
        from transformers import get_linear_schedule_with_warmup
        total_steps = len(train_loader) * EPOCHS
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=total_steps // 10, num_training_steps=total_steps
        )

        best_val_f1, best_state = 0.0, None
        for epoch in range(1, EPOCHS + 1):
            model.train()
            total_loss = 0.0
            for batch_enc, labels in train_loader:
                batch_enc = {k: v.to(device) for k, v in batch_enc.items()}
                labels = labels.to(device)
                optimizer.zero_grad()
                out = model(**batch_enc)
                loss = criterion(out.logits, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                total_loss += loss.item()

            model.eval()
            val_preds, val_true = [], []
            with torch.no_grad():
                for batch_enc, labels in val_loader:
                    batch_enc = {k: v.to(device) for k, v in batch_enc.items()}
                    val_preds.extend(model(**batch_enc).logits.argmax(1).cpu().tolist())
                    val_true.extend(labels.tolist())
            val_f1 = f1_score(val_true, val_preds, average="macro")
            print(f"  Epoch {epoch}/{EPOCHS} | loss {total_loss/len(train_loader):.4f} | val F1: {val_f1:.4f}")

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

        model.load_state_dict(best_state)
        model.eval()
        test_preds, test_true = [], []
        with torch.no_grad():
            for batch_enc, labels in test_loader:
                batch_enc = {k: v.to(device) for k, v in batch_enc.items()}
                test_preds.extend(model(**batch_enc).logits.argmax(1).cpu().tolist())
                test_true.extend(labels.tolist())

        metrics = _report(f"Tier C LoRA ({tag})", test_true, test_preds, label_names, out_dir)

        model.save_pretrained(str(out_dir / f"roberta_lora_{tag}"))
        tokenizer.save_pretrained(str(out_dir / f"roberta_lora_{tag}"))
        _save_metrics(metrics, out_dir / f"metrics_{tag}.json")
        print(f"  Model saved: {out_dir / f'roberta_lora_{tag}'}/")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tier", choices=["A", "B", "C"], default=None,
        help="Which tier to run (default: all)"
    )
    args = parser.parse_args()

    run = args.tier or "ABC"
    if "A" in run:
        run_tier_a()
    if "B" in run:
        run_tier_b()
    if "C" in run:
        run_tier_c()


if __name__ == "__main__":
    main()
