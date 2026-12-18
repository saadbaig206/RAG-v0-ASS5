# RAG v0 over University Documents

**Assignment 5 — Week 5 | Agentic AI Developer (IEC)**

A Retrieval-Augmented Generation (RAG) pipeline built directly in Python (no LangChain, LlamaIndex, or other RAG frameworks) over 10 university policy documents. It loads, chunks with overlap, embeds once to disk, retrieves the top 5 chunks via cosine similarity, and answers using **Groq** with structured JSON output and verified source citations.

## 1. Features

- Loads PDF, TXT, and Markdown files from `documents/` (10 Harbourview University policy documents included).
- Splits documents into **800-character chunks** with **150-character overlap** (33 total chunks).
- Generates local embeddings once during indexing with `sentence-transformers/all-MiniLM-L6-v2` and saves vectors in `rag_index.json`.
- Embeds only the user's question at query time and retrieves the **top 5** chunks using cosine similarity.
- Sends only the retrieved top-5 chunks to Groq (`openai/gpt-oss-120b` by default) via the OpenAI-compatible Chat Completions API.
- Requests **structured JSON output** (`answer` and `citations`) and validates every cited `(source, chunk_id)` against the retrieved chunks.
- Prints **only the real answer and its supporting citation(s)** in the terminal.
- Logs the full details of every query (timestamp, question, answer, refusal flag/reason, model settings, similarity scores, cited chunk text, and all top-5 retrieved chunks) to **`answers_log.json`**.
- Refuses with `"I don't know. The provided documents do not contain enough information."` when similarity is below the threshold or the retrieved chunks do not support an answer.
```
## 3. Document sources

The `documents/` folder contains **10 sample university policy documents** (Markdown) for the fictional **Harbourview University**, covering common undergraduate academic and campus policies. They contain no private or confidential information and are safe to commit publicly.

| File | Policy Area | Owner |
|---|---|---|
| `01_attendance_policy.md` | Minimum attendance, lateness, excused absences, condonation, labs | Office of the Registrar |
| `02_grading_and_gpa.md` | Grade scale, SGPA/CGPA, academic standing, Dean's List, appeals | Office of the Registrar |
| `03_examinations_and_retakes.md` | Exam structure, conduct, missed exams, retakes, re-checking | Controller of Examinations |
| `04_academic_integrity.md` | Plagiarism, AI tool rules, similarity checks, penalties | Academic Integrity Committee |
| `05_tuition_fees_and_refunds.md` | Fee structure, deadlines, installments, withdrawal refunds | Finance Office |
| `06_scholarships_and_financial_aid.md` | Merit scholarships, need-based aid, discounts, work-study | Office of Financial Aid |
| `07_hostel_rules.md` | Eligibility, charges, timings, visitors, prohibited items | Directorate of Student Housing |
| `08_library_rules.md` | Opening hours, borrowing limits, fines, digital resources, study rooms | University Library |
| `09_course_registration_and_withdrawal.md` | Registration, credit limits, prerequisites, add/drop, freeze | Office of the Registrar |
| `10_graduation_requirements.md` | Degree credits, duration, honors, convocation, clearance | Office of the Registrar |

## 4. Requirements

- Python 3.11 or newer
- [`uv`](https://docs.astral.sh/uv/)
- A **Groq API key** (`GROQ_API_KEY`)
- Internet access for the Groq API (and the first download of the local embedding model)

## 5. Setup

### Install dependencies

From the repository root:

```bash
uv sync
```

(Or with pip in a virtual environment: `pip install -r requirements.txt`.)

### Configure environment variables

Create a `.env` file in the repository root (already listed in `.gitignore` — never commit it):

```env
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=openai/gpt-oss-120b
SIMILARITY_THRESHOLD=0.25
```

- `GROQ_API_KEY` is required.
- `GROQ_MODEL` is optional (defaults to `openai/gpt-oss-120b`).
- `SIMILARITY_THRESHOLD` is optional (defaults to `0.25`).
- `EMBEDDING_MODEL` is optional (defaults to `sentence-transformers/all-MiniLM-L6-v2`).

The client uses Groq's OpenAI-compatible endpoint at `https://api.groq.com/openai/v1` with `response_format={"type": "json_object"}`.

## 6. How to run

### Ask a question

`rag_index.json` is already included for the 10 sample documents, so you can ask immediately:

```bash
uv run ask.py "What is the minimum attendance requirement?"
```

### Terminal output vs. `answers_log.json`

The **terminal** shows only the real answer and its supporting citation(s):

```text
Answer: 50%
Citations:
- 05_tuition_fees_and_refunds.md (05_tuition_fees_and_refunds-0003)
```

For unsupported questions, it prints:

```text
Answer: I don't know. The provided documents do not contain enough information.
Citations: None
```

Every run also appends a complete record to **`answers_log.json`**, including:

- `timestamp`, `question`, `answer`, `refused`, and `refusal_reason`
- `model`, `embedding_model`, `chunk_size`, `chunk_overlap`, `top_k`, `similarity_threshold`, `best_similarity`
- `citations`: only the validated supporting chunks (`source`, `chunk_id`, `similarity`, `text`)
- `retrieved_chunks`: all top-5 retrieved chunks (`source`, `chunk_id`, `similarity`, `text`)

### Rebuild the index

If you add, edit, or remove documents in `documents/`, rebuild `rag_index.json`:

```bash
uv run ask.py --rebuild
```

You can also rebuild and ask in one command:

```bash
uv run ask.py --rebuild "What is the tuition refund percentage if a student withdraws during week 2?"
```

## 7. Chunking and retrieval settings

| Setting | Value | Why |
|---|---|---|
| Chunk size | **800 characters** | Small enough to keep each retrieved passage focused on one policy section or table (~120–150 words), while large enough to preserve full rules and context. |
| Chunk overlap | **150 characters** | Prevents sentences, conditions, or table entries from being split cleanly apart at chunk boundaries. Across the 10 documents this produces 33 chunks. |
| Top k | **5** | Gives the LLM enough context to answer multi-part questions without flooding the prompt or sending the entire corpus. |
| Similarity metric | **Cosine similarity** | Computed as a dot product over L2-normalized vectors from `all-MiniLM-L6-v2`. |
| Refusal threshold | **0.25** | Filters out clearly unrelated queries before calling Groq; queries above 0.25 are still refused by the LLM if the retrieved chunks lack evidence (see Example 5 in `examples.md`). |

## 8. Examples

See [examples.md](examples.md) for five tested questions run against this pipeline (four answered with verified cited chunk text, plus one correct refusal on campus parking fees). Full logged records are in [answers_log.json](answers_log.json).

## 9. Security

- `.env` is excluded via `.gitignore`. **Never commit `.env` or any API key.**
- Never commit private or confidential documents.
- `rag_index.json` contains extracted document text alongside embeddings, so only commit it when the source documents are safe to share.

## 10. Limitations

- First run downloads `sentence-transformers/all-MiniLM-L6-v2` if not already cached locally.
- Scanned/image-only PDFs are not OCR'd (`pypdf` extracts selectable text only).
- Chunk size (800 / 150 overlap) and `SIMILARITY_THRESHOLD` (0.25) are initial v0 values intended for later evaluation and tuning.
- Even with validated chunk IDs, citations should be spot-checked against the logged chunk text.

## 11. Assignment checklist

- [x] At least 10 documents in `documents/` (10 Harbourview University policy Markdown files)
- [x] `ask.py` at repo root, runnable with `uv run ask.py "your question"`
- [x] Own pipeline (no RAG framework): load, chunk with overlap, embed once, save vectors, cosine search top 5, answer
- [x] Structured JSON output (`answer` + validated `citations` with `source` and `chunk_id`)
- [x] Only the real answer and its citation(s) shown in the terminal; full details saved to `answers_log.json`
- [x] Correct refusal when documents do not cover the question
- [x] `examples.md` with 5 tested questions, answers, verified cited chunks, and 1 refusal
- [x] `README.md` documents how to run, chunk size & rationale, and document sources
- [x] `.env` in `.gitignore` and no API key committed to Git

## 12. References

- [Groq API Documentation](https://console.groq.com/docs/overview)
- [Sentence Transformers Documentation](https://www.sbert.net/)
- [uv Documentation](https://docs.astral.sh/uv/)
- [pypdf Documentation](https://pypdf.readthedocs.io/)
