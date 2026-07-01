"""
classifiers_clean.py

Task 2 — re-training with correct book-level split (no leakage).

Split strategy:
  Human (C1): BOOK-level assignment
    Train books : The White Company (Doyle) + With Drake on the Spanish Main (Strang)
    Val books   : 18% of train books, paragraph-level within those books
    Test books  : Sir Nigel (Doyle) + The Flying Boat (Strang)  ← completely unseen

  AI (C2/C3): paragraph-level 70/15/15 (no book structure)

Both train/test intersections verified = 0 before training begins.

Usage:
  python classifiers_clean.py --tier A
  python classifiers_clean.py --tier B
  python classifiers_clean.py --tier C
  python classifiers_clean.py          # all tiers
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.stdout.reconfigure(line_buffering=True)

ROOT      = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "corpus" / "processed"
MODELS_DIR  = ROOT / "models_clean"
FIGURES_DIR = ROOT / "figures"
RESULTS_DIR = ROOT / "results" / "clean_split"
MODELS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

STYLOMETRY_FEATURES = [
    "ttr", "sttr", "hapax_ratio", "mean_word_len",
    "mean_sent_len", "std_sent_len",
    "pos_noun", "pos_verb", "pos_adj", "pos_adv", "pos_propn",
    "mean_dep_depth",
    "punct_density", "comma_rate", "semicolon_rate", "colon_rate",
    "dash_rate", "excl_rate", "quest_rate",
    "fk_grade", "fk_ease",
]

TRAIN_BOOKS = {"The White Company", "With Drake on the Spanish Main"}
TEST_BOOKS  = {"Sir Nigel", "The Flying Boat"}

LABEL3_MAP   = {"HUMAN": 0, "class2": 1, "class3_weak": 2, "class3_strong": 2}
LABEL4_MAP   = {"HUMAN": 0, "class2": 1, "class3_weak": 2, "class3_strong": 3}
LABEL3_NAMES = ["Human", "Generic AI", "Imitated AI"]
LABEL4_NAMES = ["Human", "Generic AI", "Imitated AI (weak)", "Imitated AI (strong)"]


# ---------------------------------------------------------------------------
# Book-level split (the correct way)
# ---------------------------------------------------------------------------

def book_level_split(df: pd.DataFrame, label_col: str, seed: int = 42):
    """
    Human rows: assigned by book — no book appears in both train and test.
    AI rows   : paragraph-level 70/15/15.

    Returns train_idx, val_idx, test_idx (DataFrame index values).
    """
    human = df[df["label_class"] == "HUMAN"].copy()
    ai    = df[df["label_class"] != "HUMAN"].copy()

    # ── Human: hard book assignment ──────────────────────────────────────
    h_train_pool = human[human["source_title"].isin(TRAIN_BOOKS)]
    h_test       = human[human["source_title"].isin(TEST_BOOKS)]

    # Val carved from training books (paragraph-level within train books)
    stratify_col = h_train_pool["source_title"] if h_train_pool["source_title"].nunique() > 1 else None
    h_train, h_val = train_test_split(
        h_train_pool, test_size=0.18, random_state=seed, stratify=stratify_col
    )

    # ── AI: paragraph-level 70/15/15 ─────────────────────────────────────
    y_ai = df.loc[ai.index, label_col]
    ai_train, ai_tmp = train_test_split(ai.index.tolist(), test_size=0.30,
                                        random_state=seed, stratify=y_ai)
    y_ai_tmp = df.loc[ai_tmp, label_col]
    ai_val, ai_test  = train_test_split(ai_tmp, test_size=0.50,
                                        random_state=seed, stratify=y_ai_tmp)

    train_idx = list(h_train.index) + list(ai_train)
    val_idx   = list(h_val.index)   + list(ai_val)
    test_idx  = list(h_test.index)  + list(ai_test)

    # ── Intersection check (must be 0) ───────────────────────────────────
    tr_set = set(df.loc[train_idx, "text"].dropna())
    te_set = set(df.loc[test_idx,  "text"].dropna())
    inter  = len(tr_set & te_set)
    print(f"  [split check] Train/Test text intersection: {inter}  (must be 0)")
    assert inter == 0, "LEAKAGE DETECTED — aborting"

    print(f"  Train: {len(train_idx)} | Val: {len(val_idx)} | Test: {len(test_idx)}")
    print(f"  Human train books : {sorted(TRAIN_BOOKS)}")
    print(f"  Human test books  : {sorted(TEST_BOOKS)}")

    tc = df.loc[test_idx, label_col].value_counts().sort_index().to_dict()
    print(f"  Test class distribution: {tc}")

    return train_idx, val_idx, test_idx


# ---------------------------------------------------------------------------
# Shared utilities (same as classifiers.py)
# ---------------------------------------------------------------------------

def _class_weights(y_train):
    from sklearn.utils.class_weight import compute_class_weight
    classes = np.unique(y_train)
    w = compute_class_weight("balanced", classes=classes, y=y_train)
    return dict(zip(classes, w))


def _report(name, y_true, y_pred, label_names, tag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

    acc      = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    present  = sorted(set(y_true) | set(y_pred))
    pnames   = [label_names[i] for i in present if i < len(label_names)]
    cm       = confusion_matrix(y_true, y_pred, labels=present)

    print(f"\n{'='*60}")
    print(f"{name}  [CLEAN SPLIT]")
    print(f"  Accuracy : {acc:.4f}")
    print(f"  F1 Macro : {f1_macro:.4f}")
    print(classification_report(y_true, y_pred, labels=present,
                                 target_names=pnames, zero_division=0))

    fig, ax = plt.subplots(figsize=(max(5, len(pnames)*1.5), max(4, len(pnames)*1.3)))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=pnames, yticklabels=pnames)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"{name} [clean split] — Confusion Matrix")
    plt.tight_layout()
    slug = name.lower().replace(" ", "_").replace("(","").replace(")","")
    cm_path = FIGURES_DIR / f"clean_{slug}.png"
    plt.savefig(cm_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  CM saved: {cm_path}")

    metrics = {"accuracy": acc, "f1_macro": f1_macro,
               "report": classification_report(y_true, y_pred, labels=present,
                                               target_names=pnames,
                                               output_dict=True, zero_division=0)}
    with open(RESULTS_DIR / f"metrics_{tag}.json", "w") as f:
        json.dump(metrics, f, indent=2)
    return metrics


# ---------------------------------------------------------------------------
# Tier A: XGBoost on stylometric features
# ---------------------------------------------------------------------------

def run_tier_a():
    import pickle
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from xgboost import XGBClassifier

    out_dir = MODELS_DIR / "tier_a"
    out_dir.mkdir(exist_ok=True)

    for n_classes, label_names in [(3, LABEL3_NAMES), (4, LABEL4_NAMES)]:
        tag = f"tier_a_{n_classes}class"
        print(f"\n[Tier A / {n_classes}class — clean split]")

        df = pd.read_csv(PROCESSED / "stylometry_features.csv")
        label_map = LABEL3_MAP if n_classes == 3 else LABEL4_MAP
        df["label"] = df["label_class"].map(label_map)
        # source_title not in stylometry CSV — join from final_dataset
        meta = pd.read_csv(PROCESSED / "final_dataset.csv")[["text", "source_title"]]
        df = df.merge(meta, on="text", how="left")
        df["source_title"] = df["source_title"].fillna("__AI__")
        df = df.dropna(subset=["label"] + STYLOMETRY_FEATURES)
        df["label"] = df["label"].astype(int)

        if df["label"].nunique() < n_classes:
            print(f"  Only {df['label'].nunique()} classes — skipping")
            continue

        train_idx, val_idx, test_idx = book_level_split(df, "label")

        X_tr = df.loc[train_idx, STYLOMETRY_FEATURES].values
        y_tr = df.loc[train_idx, "label"].values
        X_va = df.loc[val_idx,   STYLOMETRY_FEATURES].values
        y_va = df.loc[val_idx,   "label"].values
        X_te = df.loc[test_idx,  STYLOMETRY_FEATURES].values
        y_te = df.loc[test_idx,  "label"].values

        cw = _class_weights(y_tr)
        sw = np.array([cw[y] for y in y_tr])

        model = XGBClassifier(
            n_estimators=400, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            objective="multi:softprob", num_class=n_classes,
            eval_metric="mlogloss", random_state=42, n_jobs=-1, verbosity=0,
        )
        model.fit(X_tr, y_tr, sample_weight=sw,
                  eval_set=[(X_va, y_va)], verbose=False)

        y_pred = model.predict(X_te)
        _report(f"Tier A ({n_classes}class)", y_te, y_pred, label_names, tag)

        # Feature importance
        fi_df = pd.DataFrame({"feature": STYLOMETRY_FEATURES,
                               "importance": model.feature_importances_})
        fi_df = fi_df.sort_values("importance", ascending=True)
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.barh(fi_df["feature"], fi_df["importance"], color="#2e75b6")
        ax.set_xlabel("XGBoost Feature Importance (gain)")
        ax.set_title(f"Tier A {n_classes}class [clean] — Feature Importance")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / f"clean_tier_a_{n_classes}class_fi.png", dpi=150, bbox_inches="tight")
        plt.close()

        with open(out_dir / f"xgb_{n_classes}class.pkl", "wb") as f:
            pickle.dump(model, f)
        print(f"  Model saved.")


# ---------------------------------------------------------------------------
# Tier B: FNN + FastText
# ---------------------------------------------------------------------------

def _mean_embed(texts, model):
    import re
    vecs = []
    for text in texts:
        words = re.findall(r"[a-z']+", text.lower())
        wv = [model[w] for w in words if w in model]
        vecs.append(np.mean(wv, axis=0) if wv else np.zeros(model.vector_size))
    return np.array(vecs)


def run_tier_b():
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    import gensim.downloader as gensim_api
    from sklearn.metrics import f1_score

    out_dir = MODELS_DIR / "tier_b"
    out_dir.mkdir(exist_ok=True)

    print("\n[Tier B] Loading FastText embeddings...")
    wv = gensim_api.load("fasttext-wiki-news-subwords-300")
    embed_dim = wv.vector_size

    df = pd.read_csv(PROCESSED / "final_dataset.csv")
    df["source_title"] = df["source_title"].fillna("__AI__")

    for n_classes, label_names in [(3, LABEL3_NAMES), (4, LABEL4_NAMES)]:
        tag = f"tier_b_{n_classes}class"
        print(f"\n[Tier B / {n_classes}class — clean split]")

        label_map = LABEL3_MAP if n_classes == 3 else LABEL4_MAP
        df["label"] = df["label_class"].map(label_map).astype("Int64")
        sub = df.dropna(subset=["label", "text"]).copy()
        sub["label"] = sub["label"].astype(int)

        if sub["label"].nunique() < n_classes:
            print(f"  Only {sub['label'].nunique()} classes — skipping")
            continue

        train_idx, val_idx, test_idx = book_level_split(sub, "label")

        print("  Computing FastText embeddings...")
        X_tr = _mean_embed(sub.loc[train_idx, "text"].tolist(), wv)
        X_va = _mean_embed(sub.loc[val_idx,   "text"].tolist(), wv)
        X_te = _mean_embed(sub.loc[test_idx,  "text"].tolist(), wv)
        y_tr = sub.loc[train_idx, "label"].values
        y_va = sub.loc[val_idx,   "label"].values
        y_te = sub.loc[test_idx,  "label"].values

        cw = _class_weights(y_tr)
        cw_tensor = torch.tensor([cw[i] for i in range(n_classes)], dtype=torch.float32)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"  Device: {device}")

        def make_loader(X, y, shuffle=True):
            ds = TensorDataset(torch.tensor(X, dtype=torch.float32),
                               torch.tensor(y, dtype=torch.long))
            return DataLoader(ds, batch_size=64, shuffle=shuffle)

        train_loader = make_loader(X_tr, y_tr, True)
        val_loader   = make_loader(X_va, y_va, False)
        test_loader  = make_loader(X_te, y_te, False)

        class FNN(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(embed_dim, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.3),
                    nn.Linear(512, 256),       nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
                    nn.Linear(256, 128),        nn.ReLU(),
                    nn.Linear(128, n_classes),
                )
            def forward(self, x): return self.net(x)

        model = FNN().to(device)
        criterion = nn.CrossEntropyLoss(weight=cw_tensor.to(device))
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=5, factor=0.5)

        best_val_f1, best_state = 0.0, None
        for epoch in range(1, 51):
            model.train()
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                criterion(model(xb), yb).backward()
                optimizer.step()

            model.eval()
            preds, trues = [], []
            with torch.no_grad():
                for xb, yb in val_loader:
                    preds.extend(model(xb.to(device)).argmax(1).cpu().tolist())
                    trues.extend(yb.tolist())
            vf1 = f1_score(trues, preds, average="macro")
            scheduler.step(1 - vf1)
            if vf1 > best_val_f1:
                best_val_f1 = vf1
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            if epoch % 10 == 0:
                print(f"    Epoch {epoch:3d} | val F1: {vf1:.4f}")

        model.load_state_dict(best_state)
        model.eval()
        preds, trues = [], []
        with torch.no_grad():
            for xb, yb in test_loader:
                preds.extend(model(xb.to(device)).argmax(1).cpu().tolist())
                trues.extend(yb.tolist())

        _report(f"Tier B ({n_classes}class)", trues, preds, label_names, tag)
        torch.save(best_state, out_dir / f"fnn_{n_classes}class.pt")
        print("  Model saved.")


# ---------------------------------------------------------------------------
# Tier C: RoBERTa-base + LoRA
# ---------------------------------------------------------------------------

def run_tier_c():
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset as TorchDS
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from transformers import get_linear_schedule_with_warmup
    from peft import LoraConfig, TaskType, get_peft_model
    from sklearn.metrics import f1_score

    out_dir = MODELS_DIR / "tier_c"
    out_dir.mkdir(exist_ok=True)

    MODEL_NAME = "roberta-base"
    MAX_LEN, BATCH, EPOCHS, LR = 256, 16, 5, 2e-4
    LORA_CFG = LoraConfig(task_type=TaskType.SEQ_CLS, r=16, lora_alpha=32,
                           lora_dropout=0.1, bias="none",
                           target_modules=["query", "value"])

    df = pd.read_csv(PROCESSED / "final_dataset.csv")
    df["source_title"] = df["source_title"].fillna("__AI__")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[Tier C] Device: {device}")

    class TextDS(TorchDS):
        def __init__(self, texts, labels):
            self.enc = tokenizer(list(texts), max_length=MAX_LEN, padding="max_length",
                                 truncation=True, return_tensors="pt")
            self.labels = torch.tensor(labels, dtype=torch.long)
        def __len__(self): return len(self.labels)
        def __getitem__(self, i):
            return {k: v[i] for k, v in self.enc.items()}, self.labels[i]

    for n_classes, label_names in [(3, LABEL3_NAMES), (4, LABEL4_NAMES)]:
        tag = f"tier_c_{n_classes}class"
        print(f"\n[Tier C / {n_classes}class — clean split]")

        label_map = LABEL3_MAP if n_classes == 3 else LABEL4_MAP
        df["label"] = df["label_class"].map(label_map).astype("Int64")
        sub = df.dropna(subset=["label", "text"]).copy()
        sub["label"] = sub["label"].astype(int)

        if sub["label"].nunique() < n_classes:
            print(f"  Only {sub['label'].nunique()} classes — skipping")
            continue

        train_idx, val_idx, test_idx = book_level_split(sub, "label")

        cw = _class_weights(sub.loc[train_idx, "label"].values)
        cw_tensor = torch.tensor([cw[i] for i in range(n_classes)],
                                  dtype=torch.float32).to(device)

        def make_loader(idx, shuffle=True):
            ds = TextDS(sub.loc[idx, "text"].values, sub.loc[idx, "label"].values)
            return DataLoader(ds, batch_size=BATCH, shuffle=shuffle, num_workers=0)

        train_loader = make_loader(train_idx, True)
        val_loader   = make_loader(val_idx,   False)
        test_loader  = make_loader(test_idx,  False)

        base = AutoModelForSequenceClassification.from_pretrained(
            MODEL_NAME, num_labels=n_classes, ignore_mismatched_sizes=True)
        model = get_peft_model(base, LORA_CFG).to(device)
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        n_total = sum(p.numel() for p in model.parameters())
        print(f"  Trainable: {n_train:,} / {n_total:,} ({100*n_train/n_total:.2f}%)")

        criterion = nn.CrossEntropyLoss(weight=cw_tensor)
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.01)
        total_steps = len(train_loader) * EPOCHS
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=total_steps//10, num_training_steps=total_steps)

        best_val_f1, best_state = 0.0, None
        for epoch in range(1, EPOCHS + 1):
            model.train()
            total_loss = 0.0
            for enc, labels in train_loader:
                enc = {k: v.to(device) for k, v in enc.items()}
                labels = labels.to(device)
                optimizer.zero_grad()
                loss = criterion(model(**enc).logits, labels)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step(); scheduler.step()
                total_loss += loss.item()

            model.eval()
            preds, trues = [], []
            with torch.no_grad():
                for enc, labels in val_loader:
                    enc = {k: v.to(device) for k, v in enc.items()}
                    preds.extend(model(**enc).logits.argmax(1).cpu().tolist())
                    trues.extend(labels.tolist())
            vf1 = f1_score(trues, preds, average="macro")
            print(f"  Epoch {epoch}/{EPOCHS} | loss {total_loss/len(train_loader):.4f} | val F1: {vf1:.4f}")
            if vf1 > best_val_f1:
                best_val_f1 = vf1
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

        model.load_state_dict(best_state)
        model.eval()
        preds, trues = [], []
        with torch.no_grad():
            for enc, labels in test_loader:
                enc = {k: v.to(device) for k, v in enc.items()}
                preds.extend(model(**enc).logits.argmax(1).cpu().tolist())
                trues.extend(labels.tolist())

        _report(f"Tier C LoRA ({n_classes}class)", trues, preds, label_names, tag)
        model.save_pretrained(str(out_dir / f"roberta_lora_{n_classes}class"))
        tokenizer.save_pretrained(str(out_dir / f"roberta_lora_{n_classes}class"))
        print("  Model saved.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", choices=["A", "B", "C"], default=None)
    args = parser.parse_args()
    run = args.tier or "ABC"
    if "A" in run: run_tier_a()
    if "B" in run: run_tier_b()
    if "C" in run: run_tier_c()


if __name__ == "__main__":
    main()
