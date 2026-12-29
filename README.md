# Harbourview University RAG from Scratch

A clean, framework-free Retrieval-Augmented Generation (RAG) application built from scratch in Python. It loads **Markdown**, **TXT**, and **text-based PDFs** (via `pypdf`), cleans messy PDF formatting (headers, footers, extra whitespace, hyphenated line breaks), chunks text with sentence/word-aware overlap while preserving page metadata, retrieves the most relevant chunks, answers strictly from retrieved context via **Groq**, cites exact source files/pages/chunk IDs, and refuses with *"I don't know based on the provided documents."* when evidence is missing.

No LangChain, LlamaIndex, OCR engine, or external vector database is used in the pipeline.

---

## Features

- **12 public sample documents** for fictional *Harbourview University*: 10 Markdown policy docs + 2 text-extractable messy PDFs (`46` total chunks).
- **PDF cleaning (`pypdf` only):** strips repeated running headers/footers, `Page X of Y` lines, separator noise, excess whitespace, and rejoins hyphenated line wraps. Pages without selectable text are skipped with a clear warning.
- **Sentence/word-aware chunking with overlap:** preserves clean boundaries and stores `source`, `page`, `chunk_id`, and `text`.
- **Three retrievers implemented from scratch:** `dense` (MiniLM cosine similarity — **default, best Recall@5**), `hybrid` (Dense + BM25 Reciprocal Rank Fusion — best MRR), and `bm25` (pure-Python Okapi BM25 diagnostic).
- **Grounded answers & exact citations:** requests strict JSON (`answer` + `citations`) from Groq (`openai/gpt-oss-120b`), validates every cited `chunk_id` against retrieved chunks, and never fabricates citations.
- **Refusal handling:** refuses before the LLM call when similarity is below `SIMILARITY_THRESHOLD`, and after the LLM call if context is insufficient or zero valid citations remain.
- **Assignment 06 Evaluation:** 30-question `golden.json` with exact `expected_chunk_ids` covering **all 5 question types**, reproducible `eval.py --golden golden.json`, and an honest v0 vs v1 report in [REPORT.md](REPORT.md).
- **Cost tracking:** `cost_check.py` records real API token usage × Groq pricing across 10 representative questions.
- **Simple web UI (`app.py`)** built with Streamlit, plus a minimal CLI (`ask.py`).

---

## Project Structure

```text
Assignment-05/
├── documents/
│   ├── 01_attendance_policy.md ... 10_graduation_requirements.md
│   ├── 11_campus_services_addendum.pdf      # Messy 3-page text PDF
│   └── 12_parking_and_shuttle_notice.pdf    # 2-page text PDF notice
├── rag.py               # Core RAG pipeline (cleaning, PDF loading, chunking, indexing, retrieval, LLM, cost)
├── ask.py               # CLI entry point
├── app.py               # Minimal Streamlit web UI
├── eval.py              # Assignment 06: v0 (dense) vs v1 (hybrid RRF) Recall@5 evaluator
├── cost_check.py        # Measures real token usage & average cost over 10 questions
├── golden.json          # 30 golden questions with expected_chunk_ids across all 5 types
├── eval_results.json    # Latest measured output from eval.py
├── cost_results.json    # Latest measured output from cost_check.py
├── index.json           # Saved chunks, metadata, and normalized embeddings
├── REPORT.md            # One-page Assignment 06 evaluation report (v0 vs v1)
├── examples.md          # Sample CLI outputs with verified citations (incl. PDFs & refusal)
├── .env.example         # Safe configuration template (no secrets)
├── pyproject.toml / uv.lock / requirements.txt
└── README.md
```

---

## Assignment 06 — Retrieval Eval (v0 vs v1)

Run reproducibly with:

```bash
uv run eval.py --golden golden.json
```

**Golden set (`golden.json`):** `30` questions (`25` answerable + `5` `must_refuse`), every answerable question verified against exact `expected_chunk_ids` in `index.json`: `direct` (10), `exact_term` (5), `paraphrase` (5), `multi_part` (5), `must_refuse` (5).

**One clear change:** **v0** = `dense` cosine similarity (`all-MiniLM-L6-v2`) → **v1** = `hybrid` (`dense` + pure-Python Okapi `bm25` via Reciprocal Rank Fusion, `RRF_K = 60`). All other settings (`index.json`, `46` chunks, `800`/`150`, `k=5`) stayed identical.

| Run | All-Chunk Hits | Recall@5 | MRR |
|---|---:|---:|---:|
| **v0 (`dense`, default)** | 24/25 | **98.0%** | 0.8667 |
| **v1 (`hybrid` RRF)** | 24/25 | **96.0%** | **0.9000** |
| `bm25` (diagnostic) | 24/25 | 96.0% | 0.9000 |

- **What improved in v1:** `multi_part` Recall@5 rose `90.0% → 100.0%` (`Q22` fixed from `0.50 → 1.00`, rank `2 → 1`), and overall MRR rose `0.8667 → 0.9000`.
- **What regressed in v1:** `paraphrase` Recall@5 fell `100.0% → 80.0%` (`Q18`: un-stopworded BM25 diluted RRF ranking and pushed `03_examinations_and_retakes-03` out of top 5).
- **Decision:** Because `v0 (dense)` achieved higher **Recall@5** (`98.0%` vs `96.0%`), `dense` remains the default until BM25 stopword filtering is tested in a future single-change run (`v2`). Full details and failure analysis are in [REPORT.md](REPORT.md) and [eval_results.json](eval_results.json).

---

## Quick Start

### 1. Install dependencies

```bash
uv sync
```

*(Alternative with pip: `python -m venv .venv`, activate it, then `pip install -r requirements.txt`.)*

### 2. Configure environment variables

Copy `.env.example` to `.env` and add your Groq API key ([console.groq.com/keys](https://console.groq.com/keys)):

```env
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=openai/gpt-oss-120b
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
RETRIEVER=dense
TOP_K=5
CHUNK_SIZE=800
CHUNK_OVERLAP=150
SIMILARITY_THRESHOLD=0.25
INPUT_PRICE_PER_M=0.33
CACHED_INPUT_PRICE_PER_M=0.17
OUTPUT_PRICE_PER_M=0.71
```

> **Security:** `.env` is ignored by Git (`.gitignore`). Never commit API keys or private documents.

### 3. Rebuild index (optional — `index.json` is included)

```bash
uv run ask.py --rebuild
```

### 4. Ask a question (CLI)

```bash
uv run ask.py "What is the parking permit fee for student cars on campus?"
```

Optional flags: `--k 5`, `--retriever dense|hybrid|bm25`.

### 5. Run evaluation

```bash
uv run eval.py --golden golden.json
```

### 6. Run the web UI (Streamlit)

```bash
uv run streamlit run app.py
```

---

## Design Decisions

| Setting | Value | Rationale |
|---|---|---|
| Chunk size | `800` chars | Focused passages (~120–150 words) with full rule context |
| Chunk overlap | `150` chars | Preserves conditions/tables across chunk edges; snaps to sentence/word boundaries |
| Default retriever | `dense` (v0) | Highest strict chunk-level Recall@5 (`98.0%` vs `96.0%` for `hybrid` RRF) |
| Top-k | `5` | Enough context for multi-part questions without sending the full corpus |
| Refusal gate | `0.25` | Pre-filters unrelated queries; LLM also refuses insufficient context |
| PDF extraction | `pypdf` only | Pure-Python selectable-text PDF extraction with no OCR dependencies |

---

## Cost per Answer

Measured with `uv run cost_check.py` over 10 representative questions using **`openai/gpt-oss-120b`** pricing from [groq.com/pricing](https://groq.com/pricing) (`$0.33/1M` input, `$0.17/1M` cached input, `$0.71/1M` output):

- **Average tokens:** `1,249.9` input (`179.2` cached) + `212.0` output = `1,461.9` total
- **Total cost (10 questions):** `$0.005343` USD
- **Average cost per answer:** **`$0.000534` USD** (~**`$0.53` per 1,000 answers**)
- Full report saved in [cost_results.json](cost_results.json).

---

## Limitations

- Selectable-text PDFs only (`pypdf`); image-only/scanned PDFs are skipped with a warning.
- BM25 currently lacks stopword removal, which caused `Q18` regression in `v1 (hybrid)`.
- `golden.json` covers 25 answerable questions across 46 chunks; each question shifts Recall@5 by `4.0 pp` (or `2.0 pp` per chunk on 2-chunk `multi_part` items).
- `index.json` stores extracted text alongside embeddings — only commit it for non-private documents.
