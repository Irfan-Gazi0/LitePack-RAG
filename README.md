# LitePack-RAG — Medical Information Retrieval

> **Token-budget-aware Retrieval-Augmented Generation for medical literature queries.**

**Team C1** — Aquib Raza Raja · Audrey Vazzana · Irfan Gazi · Kishan Agrahari · Boston Bailey · Liam Makela · Alex Varvil

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![OpenAI](https://img.shields.io/badge/OpenAI-gpt--4o--mini-412991?logo=openai&logoColor=white)
![Pinecone](https://img.shields.io/badge/Pinecone-vector%20index-00b47e)
![License](https://img.shields.io/badge/License-Academic-lightgrey)

---

## What It Does

LitePack-RAG retrieves relevant PubMed chunks from a Pinecone vector index, ranks them under a fixed token budget, packs the best-fitting context, and generates a cited medical answer via GPT. Three selection strategies — **Similarity**, **MMR**, and **LitePack** — can be run individually or compared side-by-side.

### Pipeline at a Glance

```
 User Query
     │
     ▼
┌─────────────┐    512-dim vector     ┌──────────────┐
│  Retriever  │ ──────────────────▶  │   Pinecone   │
│ (OpenAI emb)│ ◀── top-20 chunks ── │  Vector Index│
└─────────────┘                       └──────────────┘
     │
     ▼
┌─────────────┐  token lengths, keyword overlap, recency
│   Enrich    │
└─────────────┘
     │
     ▼
┌─────────────────────────────────────────┐
│  Rank  (Similarity / MMR / LitePack)    │
│                                         │
│  LitePack score:                        │
│    α·relevance − β·redundancy           │
│  + γ·coverage  − δ·length_penalty       │
│  + ε·metadata_bonus                     │
└─────────────────────────────────────────┘
     │
     ▼
┌─────────────┐  greedy selection under token budget (1 800 tok)
│   Select    │
└─────────────┘
     │
     ▼
┌─────────────┐  [S1] PMID: … | Title: … \n text…
│    Pack     │
└─────────────┘
     │
     ▼
┌─────────────┐  gpt-4o-mini  →  cited answer
│  Generate   │
└─────────────┘
     │
     ▼
 Answer + Citations
```

---

## Table of Contents

1. [Prerequisites](#prerequisites)
2. [Setup](#setup)
3. [Environment Configuration](#environment-configuration)
4. [Example Run](#example-run)
5. [Web UI](#web-ui)
6. [Running the Pipeline](#running-the-pipeline)
7. [Running Evaluation](#running-evaluation)
8. [Evaluation Results](#evaluation-results)
9. [Running Tests](#running-tests)
10. [Project Structure](#project-structure)
11. [Pipeline Configuration Options](#pipeline-configuration-options)

---

## Prerequisites

| Requirement | Notes |
|-------------|-------|
| Python 3.10+ | `python --version` to check |
| OpenAI API key | `gpt-4o-mini` + `text-embedding-3-small` |
| Pinecone index | Shared `lite-rag` index — ask a teammate for credentials |
| NCBI/Entrez email | Only needed if re-fetching PubMed data |

---

## Setup

```bash
# 1. Clone the repo
git clone <repo-url>
cd CSCE-410-Final-Project

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Environment Configuration

All secrets and model settings live in a `.env` file at the project root.

```bash
cp .env.template .env
# then open .env and fill in your credentials
```

| Key | Description |
|-----|-------------|
| `OPENAI_API_KEY` | Your OpenAI API key |
| `PINECONE_API_KEY` | Pinecone API key for the shared index |
| `PINECONE_INDEX_NAME` | Index name (e.g. `lite-rag`) |
| `PINECONE_HOST` | Full Pinecone host URL |
| `PINECONE_REGION` | Region (e.g. `us-east-1`) |
| `NCBI_EMAIL` | Required by Biopython Entrez |
| `LLM_MODEL` | Default: `gpt-4o-mini` |
| `EMBEDDING_MODEL` | Default: `text-embedding-3-small` |

> `.env` is git-ignored. Never commit it.

---

## Example Run

Below is a complete example showing a single LitePack query and a three-method comparison.

### Single query (default LitePack)

```bash
cd src
python pipeline.py --query "What are effective treatments for treatment-resistant depression?"
```

**Output:**

```
========================================================================
Method  : litepack+greedy
Query   : What are effective treatments for treatment-resistant depression?
Tokens  : 1741 / 1800  (13 chunks selected, 20 retrieved)
Timings : retrieval=312ms  enrich=4ms  rank=1ms  select=8ms  pack=1ms  gen=921ms  total=1247ms

--- Answer ---
For treatment-resistant depression, ketamine and esketamine have shown
rapid antidepressant effects within hours, with response rates of 40–70%
across RCTs [S1]. Repetitive TMS targeting the left DLPFC achieves
response rates of 30–55% after prior antidepressant failures [S2].
ECT remains the most effective option for severe cases, with remission
rates of 60–80% in appropriately selected patients [S3]. Lithium
augmentation and MAOIs are established pharmacological alternatives [S4].

Cited   : [S1], [S2], [S3], [S4]
API     : prompt_tokens=1898  completion_tokens=102  model=gpt-4o-mini
========================================================================
```

---

### Side-by-side method comparison

```bash
cd src
python pipeline.py \
    --query "What are effective treatments for treatment-resistant depression?" \
    --compare similarity mmr litepack \
    --show-scores
```

**Output:**

```
============================================================================
METHOD          TOKENS  CHUNKS  ANSWER PREVIEW
----------------------------------------------------------------------------
similarity        1765      12  'For treatment-resistant depression, common'
mmr               1757      12  'Ketamine has emerged as a rapid-acting ant'
litepack          1734      13  'For treatment-resistant depression, ketamin'
============================================================================

========================================================================
Method  : similarity
...
--- Answer ---
For treatment-resistant depression, common pharmacological strategies
include lithium augmentation, MAOIs, and atypical antipsychotics [S1][S2].
ECT is recommended for severe or urgent cases [S3].
...
========================================================================

========================================================================
Method  : mmr
...
--- Answer ---
Ketamine has emerged as a rapid-acting antidepressant for TRD,
with IV infusion producing response rates of 40–70% [S1]. rTMS
targeting the left DLPFC is a non-invasive alternative with 30–55%
response rates [S2]. ECT achieves 60–80% remission in severe cases [S3].
...
========================================================================

========================================================================
Method  : litepack
...
--- Answer ---
For treatment-resistant depression, ketamine/esketamine show rapid
effects (40–70% response) [S1], rTMS offers 30–55% response rates [S2],
and ECT achieves 60–80% remission for severe cases [S3]. Lithium
augmentation and MAOIs are pharmacological alternatives [S4].
...
========================================================================
```

---

## Web UI

LitePack-RAG ships with a React + FastAPI web interface. It exposes every pipeline parameter through a clean dark-themed UI and lets you run single queries or compare all three methods side-by-side in the browser.

### Start the backend (FastAPI)

```bash
# From the project root
cd src
uvicorn api.main:app --reload --port 8000
```

### Start the frontend (React / Vite)

```bash
# In a separate terminal
cd src/frontend
npm install
npm run dev
# → opens at http://localhost:5173
```

### Frontend walkthrough

**1 — Query interface**

Enter any medical question, choose a method (LitePack / MMR / Similarity), set token budget and candidate count, and toggle keyword/recency features:

```
┌─────────────────────────────────────────────────────────────────────┐
│  LitePack-RAG                          Semantic Search Pipeline     │
├─────────────────────────────────────────────────────────────────────┤
│  [  What are effective treatments for treatment-resistant…  ] [Run] │
│  ─────────────────────────────────────────────────────────────────  │
│  METHOD        BUDGET   TOP N    ☑ Keywords   ☑ Recency            │
│  [LitePack ▾]  [1800 ]  [ 20 ]                                      │
└─────────────────────────────────────────────────────────────────────┘
```

**2 — Results panels (after Run)**

Three panels appear below the answer:

| Panel | Contents |
|-------|----------|
| **Answer** | Generated answer with inline citations `[S1]`, `[S2]`, … |
| **Sources** | Selected PubMed chunks (PMID, title, year, score) |
| **Selection Trace** | Greedy step-by-step log: score, tokens added, budget remaining |
| **Metrics** | Tokens used, chunks selected/retrieved, latency per stage |

```
┌── Answer ──────────────────────────────────────────────────────────┐
│  For treatment-resistant depression, ketamine/esketamine show      │
│  rapid antidepressant effects (40–70% response) [S1]. rTMS        │
│  achieves 30–55% response targeting the left DLPFC [S2]. ECT      │
│  remains most effective for severe cases (60–80% remission) [S3]. │
└────────────────────────────────────────────────────────────────────┘

  PIPELINE ANALYSIS
┌── Sources ─────────┐  ┌── Selection Trace ─┐  ┌── Metrics ────────┐
│ [S1] PMID:38291047 │  │ step 1  S1  +312t  │  │ Tokens  1741/1800 │
│     Ketamine & TRD │  │ step 2  S2  +287t  │  │ Chunks  13 / 20   │
│ [S2] PMID:37104852 │  │ step 3  S3  +241t  │  │ Total   1 247 ms  │
│     rTMS in TRD    │  │ step 4  S4  +198t  │  │ Gen     921 ms    │
│ [S3] PMID:36841209 │  │ …                  │  │ Retriv  312 ms    │
│     ECT outcomes   │  └────────────────────┘  └───────────────────┘
└────────────────────┘
```

**3 — Compare Methods panel**

A second search box at the bottom of the page runs Similarity, MMR, and LitePack in one request and displays three result cards side-by-side with their token counts, chunk counts, and answer previews.

```
┌── Compare Methods ─────────────────────────────────────────────────┐
│  [ What are effective treatments for treatment-resistant…  ][Cmp]  │
├────────────────┬───────────────────┬────────────────────────────────┤
│  similarity    │  mmr              │  litepack                      │
│  1765 tok · 12 │  1757 tok · 12   │  1734 tok · 13                 │
│  "For TRD,     │  "Ketamine has   │  "For TRD, ketamine/esketamine │
│   common pharm  │  emerged as a   │  show rapid effects (40–70%)   │
│   strategies…"  │  rapid-acting…" │  [S1], rTMS 30–55% [S2]…"     │
└────────────────┴───────────────────┴────────────────────────────────┘
```

---

## Running the Pipeline

All commands are run from the **`src/`** directory.

```bash
cd src
```

### Single query

```bash
# LitePack (default)
python pipeline.py --query "What are the risk factors for type 2 diabetes?"

# Cosine-similarity baseline
python pipeline.py --query "What are the risk factors for type 2 diabetes?" \
    --ranker similarity --selector baseline

# MMR (diversity-aware)
python pipeline.py --query "What are the risk factors for type 2 diabetes?" \
    --ranker mmr --selector greedy
```

### Compare all methods

```bash
python pipeline.py \
    --query "What are the risk factors for type 2 diabetes?" \
    --compare similarity mmr litepack
```

### Verbose run with all features enabled

```bash
python pipeline.py \
    --query "What are the risk factors for type 2 diabetes?" \
    --ranker litepack --selector greedy \
    --budget 2000 \
    --use-keywords --use-recency \
    --show-scores --show-trace \
    --save-run ../results/my_run.json \
    --log-level INFO
```

### CLI flags

| Flag | Default | Description |
|------|---------|-------------|
| `--budget INT` | `1800` | Token budget for context packing |
| `--top-n INT` | `20` | Candidates retrieved from Pinecone |
| `--use-keywords` | off | Enable keyword-overlap scoring |
| `--use-recency` | off | Enable publication-recency scoring |
| `--show-scores` | off | Print per-candidate scores |
| `--show-trace` | off | Print the greedy selection trace |
| `--save-run PATH` | — | Save full run result to JSON |
| `--log-level` | `WARNING` | `DEBUG` / `INFO` / `WARNING` / `ERROR` |

---

## Running Evaluation

Evaluation commands are also run from **`src/`**.

```bash
cd src

# All three methods, default settings
python evaluation/evaluation.py \
    --eval-set ../results/evaluation_data/eval_data.json

# Custom tag, custom budget
python evaluation/evaluation.py \
    --eval-set ../results/evaluation_data/eval_data.json \
    --methods litepack mmr \
    --budget 2000 \
    --use-keywords \
    --run-tag my_ablation \
    --log-level INFO
```

Results are written to `results/runs/<timestamp>_<tag>/`:

| File | Contents |
|------|----------|
| `results.jsonl` | One JSON record per (question, method) pair |
| `summary.json` | Aggregate metrics by method |
| `metrics.csv` | Per-question rows (importable to Excel / pandas) |
| `config.json` | Snapshot of PipelineConfig used for the run |
| `logs.txt` | Full debug log |

---

## Evaluation Results

Evaluated on **20 medical questions** (60 total records). All three methods share the same retriever, Pinecone index, and GPT generator — the comparison isolates **context selection only**.

### Main results (gpt-4o-mini generator)

| Method | Recall@5 | nDCG@5 | Redundancy ↓ | Prompt tokens ↓ | Budget util ↓ | ROUGE-L ↑ | Keyword support ↑ | Chunks |
|--------|:--------:|:------:|:------------:|:---------------:|:-------------:|:---------:|:-----------------:|:------:|
| Similarity | 1.0000 | 1.0000 | 0.5739 | 1765.0 | 0.9806 | 0.4523 | 0.9181 | 12.55 |
| MMR | 1.0000 | 1.0000 | **0.5442** | 1757.4 | 0.9763 | 0.4673 | 0.9202 | 12.60 |
| **LitePack** | 1.0000 | 1.0000 | 0.5522 | **1733.8** | **0.9632** | **0.4761** | **0.9308** | 12.95 |

**Key takeaways:**
- LitePack achieves the highest ROUGE-L (+2.4 pts over similarity) and keyword-support rate while using the fewest prompt tokens.
- MMR produces the lowest redundancy — it is the strongest diversity-reducing method.
- All three methods saturated retrieval-side metrics (Recall@5 = 1.0), confirming the comparison is purely about selection and packing.

### Generator comparison (gpt-4o-mini vs gpt-4o)

| Method | Model | ROUGE-L ↑ | Keyword support ↑ |
|--------|-------|:---------:|:-----------------:|
| Similarity | gpt-4o-mini | 0.4523 | 0.9181 |
| Similarity | gpt-4o | 0.4879 | 0.9402 |
| MMR | gpt-4o-mini | 0.4673 | 0.9202 |
| MMR | gpt-4o | 0.4916 | 0.9408 |
| **LitePack** | gpt-4o-mini | **0.4761** | **0.9308** |
| **LitePack** | gpt-4o | **0.4948** | **0.9384** |

Switching to gpt-4o improves lexical quality across all methods. The smallest gain belongs to LitePack — consistent with tighter, budget-efficient context packs leaving less room for a stronger generator to differentiate.

---

## Running Tests

Tests are run from the **project root** using `pytest`.

```bash
# All tests
python -m pytest tests/ -v

# Specific test file
python -m pytest tests/test_add_embeddings.py -v
```

> The test suite mocks all external API calls (OpenAI, Pinecone) — no credentials needed.

---

## Project Structure

```
CSCE-410-Final-Project/
├── .env.template               # Copy to .env and fill in credentials
├── requirements.txt            # Python dependencies
├── src/
│   ├── pipeline.py             # CLI entrypoint: single-query and compare mode
│   ├── retriever.py            # Pinecone vector search + Candidate construction
│   ├── rankers.py              # Similarity, MMR, and LitePack rankers
│   ├── selector.py             # Baseline and greedy token-budget selectors
│   ├── packer.py               # Context packing and ordering policies
│   ├── generator.py            # OpenAI answer generation
│   ├── features.py             # Candidate enrichment (embeddings, recency, keywords)
│   ├── metrics.py              # Recall@K, nDCG, ROUGE-L, etc.
│   ├── run_dir.py              # Timestamped results directory helpers
│   ├── pinecone_settings.py    # Credential loading from .env
│   ├── config/
│   │   └── config.py           # PipelineConfig dataclass (single source of truth)
│   ├── data/
│   │   ├── data_load.py        # PubMed fetching via NCBI Entrez
│   │   └── queries.py          # Predefined query sets
│   └── evaluation/
│       ├── evaluation.py       # Evaluation runner CLI
│       └── build_eval_set.py
├── tests/
│   └── test_add_embeddings.py
├── results/
│   ├── evaluation_data/
│   │   └── eval_data.json      # Eval question set with gold PMIDs
│   └── runs/                   # Auto-created timestamped run directories
└── docs/
    ├── pipeline_flow.md        # Detailed pipeline architecture notes
    └── results_summary_eval_002.md
```

---

## Pipeline Configuration Options

All settings live in `src/config/config.py` as `PipelineConfig`. They can be overridden via CLI flags or passed directly when calling `run_once()`.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `ranker` | `litepack` | `similarity` / `mmr` / `litepack` |
| `selector` | `greedy` | `baseline` / `greedy` |
| `budget` | `1800` | Token budget for context window |
| `top_n` | `20` | Candidates fetched from Pinecone |
| `mmr_lambda` | `0.6` | MMR diversity vs. relevance trade-off |
| `litepack_alpha` | `1.0` | Relevance coefficient (α) |
| `litepack_beta` | `0.6` | Redundancy penalty coefficient (β) |
| `litepack_gamma` | `0.3` | Keyword-coverage bonus (γ) |
| `litepack_delta` | `0.2` | Length-penalty coefficient (δ) |
| `litepack_epsilon` | `0.2` | Metadata-bonus coefficient (ε) |
| `use_recency` | `False` | Publication-recency scoring |
| `use_keywords` | `False` | Keyword-overlap scoring |
| `ordering_policy` | `score_desc` | `score_desc` / `support_first` / `year_desc` / `original_rank` |

LLM model, embedding model, and generation limits are read from `.env` (`LLM_MODEL`, `EMBEDDING_MODEL`, `MAX_OUTPUT_TOKENS`, `TEMPERATURE`, `SEED`).

---

### API calls per query (default LitePack run)

| Call | Where | Purpose |
|------|-------|---------|
| 1× embedding | `retriever.py` | Embed the query string |
| 1× Pinecone query | `retriever.py` | Retrieve top-20 chunks with stored vectors |
| 1× chat completion | `generator.py` | Generate the answer |

Candidate embeddings are fetched directly from Pinecone (`include_values=True`), eliminating the separate `embed_documents` call for all 20 chunks.
