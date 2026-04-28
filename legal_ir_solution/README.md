# Swiss Legal Citation Retrieval — Top-1% Solution

Hybrid BM25 + dense retrieval pipeline with cross-encoder reranking for the
Kaggle "LLM Agentic Legal Information Retrieval" competition.

## Architecture

```
English Query
    │
    ├─► [Helsinki EN→DE translation]
    │         │
    │         └─► BM25 (German tokenized)──────────────────┐
    │                                                        │
    └─► [BGE-M3 multilingual encoder]──► FAISS IVF ─────────┤
                                                             │
                                         [RRF fusion top-150]
                                                             │
                                    [bge-reranker-v2-m3 top-50]
                                                             │
                               [Threshold + Co-occurrence boost]
                                                             │
                                       Final citation set (variable N)
```

## Setup

```bash
cd legal_ir_solution
pip install -r requirements.txt
```

## Data

Place all Kaggle data files in `data/`:

```
data/
  laws_de.csv
  court_considerations.csv   # large; start without if slow to download
  train.csv
  val.csv
  test.csv
```

## Models Required

Download and cache these before running (or they download automatically on first run):

| Model | Size | Purpose |
|-------|------|---------|
| `BAAI/bge-m3` | ~570MB | Primary embedder (dense) |
| `BAAI/bge-reranker-v2-m3` | ~570MB | Cross-encoder reranker |
| `Helsinki-NLP/opus-mt-en-de` | ~300MB | EN→DE query translation for BM25 |
| `intfloat/multilingual-e5-large` | ~560MB | Backup embedder |

## Exact Run Commands

### Step 0: Download all models (run once, ~10–30 min)
```bash
python scripts/00_download_models.py

# Faster option — skip translation model (dense still works cross-lingually):
python scripts/00_download_models.py --skip-translation

# Verify each model loads correctly after downloading:
python scripts/00_download_models.py --verify
```
This downloads all weights into `models/` and **auto-updates `configs/default.yaml`**
to point at the local paths — no manual editing needed.

### Step 1: Prepare data and build co-occurrence graph
```bash
python scripts/01_prepare_data.py
```

### Step 2: Build BM25 index
```bash
python scripts/02_build_bm25.py
```

### Step 3: Build dense FAISS index  (requires GPU recommended)
```bash
python scripts/03_build_dense.py
```
> For CPU-only: edit `configs/default.yaml` → set `dense.device: cpu`
> For laws-only (no court file yet): works automatically.

### Step 4: Validate and tune hyperparameters
```bash
python scripts/04_validate.py
```
Prints Macro F1 on val.csv and sweeps threshold/max_citations grid.

```bash
# Quick validate without reranker (faster):
python scripts/04_validate.py --no-reranker

# Fixed params, no sweep:
python scripts/04_validate.py --no-sweep --threshold 0.82 --max-citations 10

# BM25 only (debug retrieval):
python scripts/04_validate.py --mode bm25 --no-reranker

# Full debug output:
python scripts/04_validate.py --debug
```

### Step 5: Predict on test set
```bash
python scripts/05_predict_test.py --threshold 0.82 --max-citations 10
```

### Step 6: Generate submission.csv
```bash
python scripts/06_make_submission.py
```

## Hyperparameters to Tune First

Run `04_validate.py` and examine the sweep table. Priority order:

1. **`threshold_ratio`** (0.65–0.93) — biggest F1 lever; controls set size
2. **`max_citations`** (5–15) — upper cap per query
3. **`reranker.top_k`** (30–75) — how many candidates the reranker sees
4. **`rrf_k`** (30–90) — RRF smoothing constant
5. **`cooccurrence_min_count`** (2–5) — how strict the co-occurrence boost is

After tuning on val, edit `configs/default.yaml` with best values before predicting test.

## Failure Modes and Fixes

| Symptom | Cause | Fix |
|---------|-------|-----|
| F1 near 0 | OOV citations predicted | Check `validate_predictions_against_vocab` ran |
| Recall@50 < 0.4 | Dense index not trained | Re-run `03_build_dense.py --force` |
| Low precision | threshold_ratio too low | Increase to 0.85–0.90 |
| Low recall | threshold_ratio too high | Decrease to 0.70–0.75 |
| OOM on encoding | corpus too large for GPU RAM | Reduce `dense.batch_size` to 16 |
| BM25 worse than dense | No translation | Ensure `use_translation: true` in config |
| Slow court encoding | ~millions of rows | Use `index_type: ivf` (default), let it run overnight |
| Co-occurrence hurts | train/test distribution mismatch | Set `cooccurrence_boost: false` |

## Configuration

Edit `configs/default.yaml` to switch modes:

```yaml
retrieval:
  mode: hybrid       # bm25 | dense | hybrid

dense:
  model: BAAI/bge-m3           # or intfloat/multilingual-e5-large
  device: cpu                  # or cuda

reranker:
  enabled: true                # set false for fast baseline

selection:
  cooccurrence_boost: true     # set false to disable
```

## Expected Performance

| Pipeline | Val Macro F1 |
|----------|-------------|
| Dense only (no reranker) | ~0.20–0.30 |
| Hybrid BM25+Dense | ~0.25–0.35 |
| + Reranker | ~0.35–0.45 |
| + Co-occurrence | +0.02–0.05 |
| + Threshold tuning | +0.02–0.04 |

*(Actual numbers depend on GPU, models, and corpus completeness)*

## Project Structure

```
legal_ir_solution/
  configs/default.yaml    ← all hyperparameters
  data/                   ← place CSVs here
  artifacts/              ← auto-created; indexes, caches
  src/
    utils.py              ← logging, caching, config
    load_data.py          ← corpus loading with chunking
    metrics.py            ← Macro F1 computation
    preprocess.py         ← tokenization, translation, expansion
    bm25_index.py         ← BM25 build + search
    dense_index.py        ← BGE-M3/E5 encoding + FAISS
    retrieve.py           ← RRF fusion
    rerank.py             ← cross-encoder reranker
    cooccurrence.py       ← citation co-occurrence graph
    select.py             ← threshold + boost + vocab guard
    tune.py               ← hyperparameter sweeps
    predict.py            ← full pipeline orchestration
  scripts/
    01_prepare_data.py
    02_build_bm25.py
    03_build_dense.py
    04_validate.py
    05_predict_test.py
    06_make_submission.py
```
