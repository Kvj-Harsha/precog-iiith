# The Ghost in the Machine
**PRECOG IIITH 2026 — NLP Task Submission**  
**Author:** K V Jaya Harsha | Final Year CSE, IIIT Raichur | `cs23b1034@iiitr.ac.in`

---

## What this project does

Distinguishes authentic Victorian prose from AI-generated text across four granularity levels:

| Class | Label | Description |
|-------|-------|-------------|
| C1 | Human | Authentic text from Doyle & Strang |
| C2 | Generic AI | gemma3:4b with topic-only prompt |
| C3-weak | Imitated AI | gemma3:4b with author name-drop |
| C3-strong | Imitated AI | gemma3:4b with 3-exemplar few-shot |

A three-tier cascade (XGBoost → FNN+FastText → RoBERTa+LoRA) achieves up to **99.8% macro-F1** on a book-disjoint clean split.

---

## Directory structure

```
precog-iiith/
├── corpus/
│   ├── raw/                    # Gutenberg .txt files (not in git, download separately)
│   └── processed/
│       ├── human_corpus.csv    # 1,259 human paragraphs (4 books)
│       ├── final_dataset.csv   # 3,259 paragraphs (all 4 classes)
│       └── stylometry_features.csv
├── src/
│   ├── build_corpus.py         # Task 0: download & preprocess Gutenberg books
│   ├── preprocessing.py        # Shared preprocessing pipeline
│   ├── topic_extraction.py     # Task 0: BERTopic topic extraction
│   ├── generate_dataset.py     # Task 0: AI text generation via Ollama
│   ├── stylometry.py           # Task 1: extract 21 stylometric features
│   ├── statistical_tests.py    # Task 1: Kruskal-Wallis, Mann-Whitney, effect sizes
│   ├── embedding_distance.py   # Task 1: sentence-BERT cosine distance analysis
│   ├── classifiers_clean.py    # Task 2: three-tier cascade (clean book-level split)
│   ├── explainability.py       # Task 3: SHAP + Captum Integrated Gradients
│   └── adversarial.py          # Task 4: LLM-Mutator GA + Synonym-Mask GA
├── notebooks/
│   └── 01_data_pipeline.ipynb  # Master notebook — all tasks logged with outputs
├── models_clean/               # Trained model files (not in git — see note below)
│   ├── tier_a/                 # XGBoost .pkl files
│   ├── tier_b/                 # FNN .pt files
│   └── tier_c/                 # RoBERTa+LoRA adapter weights
├── results/
│   ├── clean_split/            # Per-tier JSON metrics (clean split)
│   ├── statistical_tests/      # Kruskal-Wallis, Mann-Whitney CSVs
│   └── adversarial_clean/      # GA result JSONL files
├── figures/                    # All generated plots
│   ├── explainability_clean/   # SHAP + IG figures (Task 3)
│   └── adversarial_clean/      # GA fitness curves (Task 4)
├── report/
│   ├── main.tex                # LaTeX report source
│   ├── references.bib          # BibTeX bibliography (16 references)
│   └── main.pdf                # Compiled PDF report
├── .env                        # GEMINI_API_KEY (not in git — never commit)
├── .gitignore
└── README.md
```

---

## Setup

### Prerequisites
- Python 3.10+
- CUDA-capable GPU (tested: RTX 4050, CUDA 12.4) — Tier C requires GPU
- [Ollama](https://ollama.com) with `gemma3:4b` pulled: `ollama pull gemma3:4b`
- MiKTeX or TeX Live (for PDF compilation only)

### Install dependencies

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux/Mac

pip install pandas numpy scikit-learn xgboost spacy textstat
pip install "torch==2.6.0+cu124" "torchvision==0.21.0+cu124" \
    --index-url https://download.pytorch.org/whl/cu124 --no-deps
pip install transformers peft gensim sentence-transformers
pip install shap captum bertopic umap-learn hdbscan
pip install matplotlib seaborn textstat
python -m spacy download en_core_web_sm
```

> **Important:** Always install `torch` with `--no-deps` and the CUDA index URL.  
> Installing `gensim` or `peft` without `--no-deps` silently downgrades torch to CPU-only.

### Environment variables

Create `.env` in the project root (this file is gitignored):
```
GEMINI_API_KEY=your_key_here
```

---

## Running the pipeline

Run tasks in order. Each task saves outputs that the next task consumes.

```bash
# Task 0 — Build corpus and generate AI text
python src/build_corpus.py
python src/topic_extraction.py
python src/generate_dataset.py

# Task 1 — Stylometric analysis
python src/stylometry.py
python src/statistical_tests.py
python src/embedding_distance.py

# Task 2 — Train classifiers (clean book-level split)
python src/classifiers_clean.py --tier A
python src/classifiers_clean.py --tier B
python src/classifiers_clean.py --tier C

# Task 3 — Explainability
python src/explainability.py

# Task 4 — Adversarial attacks
python src/adversarial.py --mode both

# Task 4 — Personal text test
python src/adversarial.py --personal my_text.txt

# Compile PDF report
cd report && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

---

## Key results

| Tier | Model | 3-class F1 | 4-class F1 |
|------|-------|-----------|-----------|
| A | XGBoost (stylometric) | 95.7% | 92.4% |
| B | FNN + FastText | 99.8% | 98.6% |
| C | RoBERTa + LoRA | **100%** | **99.3%** |

Adversarial robustness:
- LLM-Mutator GA: **95% evasion success** (19/20 examples)
- Synonym-Mask GA: **0% success** (0/20 examples)

---

## Data leakage note

The naive stratified paragraph-level split assigned paragraphs from the same book to both train and test — a **book-level leakage**. We discovered and fixed this by enforcing a book-disjoint split:

- **Train books:** *The White Company*, *With Drake on the Spanish Main*
- **Test books:** *Sir Nigel*, *The Flying Boat*

All reported metrics are from this clean split. See `src/classifiers_clean.py` for the implementation.

---

## Model files

Model binaries are excluded from the repository (large files). To reproduce:
1. Run the pipeline commands above in order.
2. Models are saved to `models_clean/tier_{a,b,c}/`.

The FastText model (`cc.en.300.bin`, ~2GB) is downloaded automatically by `classifiers_clean.py --tier B` on first run via `gensim.downloader`.

---

## Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| torch | 2.6.0+cu124 | GPU training (Tier B, C) |
| transformers | 4.x | RoBERTa (Tier C) |
| peft | latest | LoRA fine-tuning |
| xgboost | latest | Tier A classifier |
| gensim | latest | FastText embeddings (Tier B) |
| spacy | latest | POS tagging, NER masking |
| shap | latest | Tier A explainability |
| captum | latest | Tier C Integrated Gradients |
| bertopic | latest | Topic extraction (Task 0) |
| sentence-transformers | latest | Embedding distance (Task 1) |
| textstat | latest | Readability features |
| ollama | (server) | gemma3:4b generation + mutation |
