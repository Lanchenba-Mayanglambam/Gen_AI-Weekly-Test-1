# PDF-Based Retrieval-Augmented Generation (RAG) System

## 1. Project Introduction

This project is a complete, beginner-friendly **Retrieval-Augmented Generation (RAG)** system built in Python. It answers user questions strictly from a single assigned 50-page PDF document (`data/arthashastra_and_gita_compendium_50p.pdf`) without relying on external knowledge or web search.

Instead of sending the entire 50-page PDF to a Large Language Model (LLM) on every query, the system converts the PDF into searchable text chunks, generates vector embeddings locally on your laptop, stores them in a persistent **ChromaDB** vector database, retrieves only the most relevant excerpts for a question, and uses the **Google Gemini API** solely to generate a strictly grounded answer with page references.

---

## 2. Project Objectives

- Build an end-to-end RAG pipeline using simple, modular, easy-to-explain Python functions.
- Use the assigned PDF inside `data/` as the **only** knowledge source.
- Generate text embeddings **locally** (`sentence-transformers/all-MiniLM-L6-v2`) to avoid embedding API costs and quota usage.
- Persist vector embeddings on disk inside `chroma_db/` so they are reused across restarts and only rebuilt if the PDF changes.
- Enforce **strict grounding** so the model answers only from retrieved PDF excerpts and returns `[not found]` when information is unavailable.
- Expose a clean, importable `answer(question: str) -> dict` function as well as an interactive terminal interface.

---

## 3. Technologies Used

| Component | Technology / Library | Purpose |
| :--- | :--- | :--- |
| Language | Python 3.12 | Core implementation |
| PDF Extraction | `pypdf` | Reads PDF pages and preserves original page numbers |
| Text Splitting | `langchain-text-splitters` | Splits pages using `RecursiveCharacterTextSplitter` |
| Local Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`) | Converts text chunks and questions into vectors locally |
| Vector Database | `chromadb` | Stores chunks, metadata, and embeddings persistently on disk |
| Answer Generation | `google-genai` (`gemini-4-hydrogen`) | Generates grounded answers from retrieved context only |
| Config Management | `python-dotenv` | Loads `GEMINI_API_KEY` safely from `.env` |

---

## 4. RAG Architecture

```text
+-------------------------------------------------------------------+
|                     INDEXING PIPELINE (Offline)                   |
+-------------------------------------------------------------------+
|  data/arthashastra_and_gita_compendium_50p.pdf (50 pages)         |
|       |                                                           |
|       v  loader.py (pypdf)                                        |
|  Raw Page Texts + Original Page Numbers (Page 1 .. Page 50)       |
|       |                                                           |
|       v  cleaning.py                                              |
|  Cleaned Text (normalized whitespace, blank lines removed)        |
|       |                                                           |
|       v  chunking.py (RecursiveCharacterTextSplitter: 900 / 120)  |
|  100 Overlapping Chunks + Metadata (page_number, chunk_id)        |
|       |                                                           |
|       v  embeddings.py (all-MiniLM-L6-v2, local)                  |
|  384-dim Normalized Embedding Vectors                             |
|       |                                                           |
|       v  vectorstore.py (ChromaDB PersistentClient)               |
|  Stored on Disk in chroma_db/ (with SHA-256 PDF hash check)       |
+-------------------------------------------------------------------+

+-------------------------------------------------------------------+
|                     QUERY PIPELINE (Online)                       |
+-------------------------------------------------------------------+
|  User Question (main.py or rag.answer(question))                  |
|       |                                                           |
|       v  embeddings.py (local query embedding)                    |
|  Query Vector                                                     |
|       |                                                           |
|       v  vectorstore.py (cosine similarity search, top_k = 4)     |
|  Top Candidate Chunks + Similarity Scores                         |
|       |                                                           |
|       v  rag.py (Relevance Check: similarity >= 0.25)             |
|   +--- No chunks pass threshold ---> Return {"answer": "[not found]", "sources": []}
|   |                                                               |
|   +--- Relevant chunks found                                      |
|          |                                                        |
|          v  Gemini API (gemini-4-hydrogen, strict prompt)         |
|  Grounded Answer + Unique Page Sources (e.g. ["Page 8"])          |
+-------------------------------------------------------------------+
```

---

## 5. Project Workflow

1. **Startup Check (`vectorstore.py`)**: Computes the SHA-256 hash of the PDF in `data/`. If `chroma_db/` already contains embeddings for that exact hash, it loads them directly without rebuilding.
2. **Ingestion (`loader.py` -> `cleaning.py` -> `chunking.py`)**: When building for the first time (or if the PDF changed), extracts text from all 50 pages, cleans whitespace artifacts, and splits into 100 chunks of up to 900 characters with 120-character overlap.
3. **Local Embedding (`embeddings.py`)**: Encodes chunks locally using `sentence-transformers/all-MiniLM-L6-v2` and saves them to `chroma_db/`.
4. **Question Answering (`rag.py` & `main.py`)**: Embeds the user's question locally, retrieves top 4 chunks from ChromaDB, checks similarity threshold, and sends only the relevant excerpts to Gemini for grounded answer generation.

---

## 6. Folder Structure

```text
Weekly-Test-1/
├── data/
│   └── arthashastra_and_gita_compendium_50p.pdf   # Assigned 50-page PDF
├── chroma_db/                                     # Persistent local ChromaDB files (gitignored)
├── .env                                           # Local API key config (gitignored)
├── .env.example                                   # Template for environment variables
├── .gitignore                                     # Excludes .env, .venv, __pycache__, chroma_db
├── requirements.txt                               # Lightweight project dependencies
├── loader.py                                      # PDF discovery and page extraction
├── cleaning.py                                    # Whitespace and artifact normalization
├── chunking.py                                    # RecursiveCharacterTextSplitter chunking
├── embeddings.py                                  # Local SentenceTransformer embeddings
├── vectorstore.py                                 # Persistent ChromaDB management & search
├── rag.py                                         # Strict RAG pipeline & answer() function
├── main.py                                        # Terminal Q&A interface
└── README.md                                      # Project documentation
```

---

## 7. PDF Ingestion (`loader.py`)

- `find_pdf_file()` automatically scans `data/` for the `.pdf` file without hardcoding filenames or reading any external sources.
- `load_pdf()` opens the PDF with `pypdf.PdfReader`, loops through every page, preserves the original 1-based `page_number`, handles extraction errors safely, and skips empty/whitespace-only pages.
- On the assigned document (`arthashastra_and_gita_compendium_50p.pdf`), all **50 pages** are detected and extracted with metadata (`source`, `page_number`, `page_label`, `total_pages`).

---

## 8. Text Cleaning (`cleaning.py`)

- `clean_text()` normalizes line endings (`\r\n` -> `\n`), replaces non-breaking spaces (`\xa0`) and invisible characters (`\u200b`, `\ufeff`), removes non-printable control characters, collapses repeated spaces/tabs on each line, and limits excessive blank lines to a single paragraph break (`\n\n`).
- Headings, numbers, reference clauses, dates, and body text are preserved intact so no factual details are lost.

---

## 9. Chunking and Overlap (`chunking.py`)

- Uses `RecursiveCharacterTextSplitter` from `langchain_text_splitters` with:
  - `chunk_size = 900` characters
  - `chunk_overlap = 120` characters
- **Why overlap matters**: A 120-character overlap ensures sentences or ideas near the boundary of one chunk are repeated at the start of the next chunk, preventing context loss across splits.
- Every chunk receives a unique ID (e.g., `page_1_chunk_1`) and retains its original PDF page metadata. Across the 50 pages, this produces **100 chunks**.

---

## 10. Embedding Generation (`embeddings.py`)

- Uses `sentence-transformers/all-MiniLM-L6-v2` locally on CPU/MPS without calling the Gemini Embedding API.
- Embeddings are normalized (`normalize_embeddings=True`) so cosine distance and cosine similarity scores are consistent.
- The model is cached in memory via `_cached_model` so it loads only once per execution.

---

## 11. ChromaDB Implementation (`vectorstore.py`)

- Initializes `chromadb.PersistentClient(path="chroma_db")` using cosine distance (`hnsw:space = "cosine"`).
- Stores each chunk's text, unique ID, embedding vector, and metadata (`source`, `page_number`, `page_label`, `chunk_id`, `chunk_index`).
- `query_vectorstore()` converts ChromaDB's cosine distance into a human-readable similarity score (`similarity = 1.0 - distance`).

---

## 12. Database Persistence

- ChromaDB writes its SQLite index and HNSW vector files into `chroma_db/`.
- `calculate_file_hash()` computes a SHA-256 hash of the PDF file and saves `pdf_hash` and `pdf_name` in ChromaDB collection metadata.
- On subsequent runs, if the PDF filename and SHA-256 hash match and `collection.count() > 0`, the existing database is reloaded immediately (`was_rebuilt = False`) with **zero** embedding regeneration.
- If the PDF is replaced or modified, the hash mismatch automatically triggers a clean rebuild.

---

## 13. Retrieval Process

1. The user's question is converted into a query vector locally using `generate_query_embedding()`.
2. `query_vectorstore()` searches ChromaDB for the top `TOP_K_CHUNKS = 4` closest chunks.
3. Each returned chunk includes its `page_label`, `chunk_id`, `text`, and `similarity` score.

---

## 14. Gemini Answer Generation (`rag.py`)

- Uses the official `google-genai` SDK (`client.interactions.create`) with `gemini-4-hydrogen` (`generation_config={"thinking_level": "low"}`, model configurable via `GEMINI_MODEL` in `.env`).
- Only the filtered, relevant chunks (up to `MAX_CONTEXT_CHARS = 8000`) are sent to Gemini—never the full 50-page PDF.
- `store=False` is set so interaction turns remain stateless and strictly isolated to the retrieved context.
- `parse_answer_and_sources()` extracts the cited `SOURCES:` line and verifies that every listed page label exists in the retrieved ChromaDB chunks so sources can never be fabricated.

---

## 15. Strict Grounding

`STRICT_SYSTEM_INSTRUCTION` explicitly instructs Gemini to:
- Answer **exclusively** from the retrieved PDF excerpts.
- Never use pretrained/external knowledge, assumptions, extrapolation, or web search.
- Never fabricate facts or sources.

---

## 16. `[not found]` Handling

Two layers protect against hallucinations:
1. **Pre-LLM Relevance Gate**: `filter_relevant_chunks()` discards any chunk with `similarity < 0.25` (`MIN_SIMILARITY_THRESHOLD`). If zero chunks pass, `answer()` immediately returns `{"answer": "[not found]", "sources": []}` **without calling the Gemini API**.
2. **Post-Retrieval LLM Rule**: If retrieved chunks pass the threshold but still lack the specific answer, the prompt instructs Gemini to output exactly `[not found]`, which `answer()` normalizes to `{"answer": "[not found]", "sources": []}`.

---

## 17. Installation Instructions

```bash
# 1. Create a Python 3.12 virtual environment
python3.12 -m venv .venv

# 2. Activate the virtual environment (macOS/Linux)
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 18. Environment Variable Configuration

1. Copy `.env.example` to `.env` (already created locally):
   ```bash
   cp .env.example .env
   ```
2. Open `.env` and add your Gemini API key:
   ```env
   GEMINI_API_KEY=your_actual_gemini_api_key
   GEMINI_MODEL=gemini-4-hydrogen
   ```
3. `.env` is listed in `.gitignore` so your API key is never committed to GitHub.

---

## 19. How to Execute the Project

Make sure `.venv` is activated, then run:

```bash
python main.py
```

On the first run, the PDF is ingested and saved into `chroma_db/`. On every later run, the existing database is reloaded automatically.

---

## 20. Required `answer()` Function

The mandatory `answer()` function in `rag.py` can be imported directly for automated assessment or testing:

```python
from rag import answer

result = answer("What is the Saptanga theory?")
print(result)
# Expected format:
# {
#     "answer": "...",
#     "sources": ["Page 8"]
# }
```

When an answer is not present in the PDF:

```python
result = answer("What is the capital of France?")
print(result)
# {"answer": "[not found]", "sources": []}
```

---

## 21. Five Assessment Questions

1. **Q1:** According to the Saptanga theory section of the provided text, what are the seven constituent limbs (Prakritis) of a sovereign state?
2. **Q2:** In which year was the Battle of Plassey fought between the British East India Company and the Nawab of Bengal?
3. **Q3:** How many categories of envoys (Dutas) are identified in the text according to their level of authority, and what are their designations?
4. **Q4:** What metaphor does Chapter 2 of the provided text use to explain how a person of steady wisdom (Sthitaprajna) withdraws their senses from sense objects?
5. **Q5:** Which political coalition won the 2024 Indian General Election?

---

## 22. Expected vs Actual Answers

| # | Question | Expected Answer (Verified in PDF) | Actual Generated Answer (`rag.answer()`) | Correctness Status |
| :---: | :--- | :--- | :--- | :---: |
| 1 | According to the Saptanga theory section of the provided text, what are the seven constituent limbs (Prakritis) of a sovereign state? | Seven limbs (Prakritis) on Page 8: 1. Swamin (The Sovereign Ruler or King), 2. Amatya (The Council of Ministers and High Officials), 3. Janapada (The Territory and its Settled Population), 4. Durga (The Fortified Capital and Defensive Strongholds), 5. Kosha (The Royal Treasury and Financial Reserves), 6. Danda or Bala (The Standing Army and Coercive Authority), 7. Mitra (The Steadfast Foreign Ally). | According to the Saptanga theory section of the provided text, the seven interdependent organic limbs (Prakritis) of a sovereign state are: 1. Swamin (The Sovereign Ruler or King), 2. Amatya (The Council of Ministers and High Officials), 3. Janapada (The Territory and its Settled Population), 4. Durga (The Fortified Capital and Defensive Strongholds), 5. Kosha (The Royal Treasury and Financial Reserves), 6. Danda or Bala (The Standing Army and Coercive Authority), 7. Mitra (The Steadfast Foreign Ally). | **Pass** |
| 2 | In which year was the Battle of Plassey fought between the British East India Company and the Nawab of Bengal? | `[not found]` (Not present anywhere in the 50-page PDF) | `[not found]` | **Pass** |
| 3 | How many categories of envoys (Dutas) are identified in the text according to their level of authority, and what are their designations? | Three distinct categories on Page 19: 1. Nisrishtarthah (Plenipotentiary Ambassador), 2. Parimitarthah (Envoy Extraordinary), 3. Shasanaharah (Royal Messenger or Bearer of Dispatches). | Envoys (Dutas) are classified into three distinct categories based on their level of authority. Their designations are: 1. Nisrishtarthah (A Plenipotentiary Ambassador), 2. Parimitarthah (An Envoy Extraordinary), 3. Shasanaharah (A Royal Messenger or Bearer of Dispatches). | **Pass** |
| 4 | What metaphor does Chapter 2 of the provided text use to explain how a person of steady wisdom (Sthitaprajna) withdraws their senses from sense objects? | Tortoise (`kurma`) drawing its head and limbs entirely inside its protective shell (Page 36). | Chapter 2 compares the sage of steady wisdom (Sthitaprajna) who completely withdraws their senses from external sense objects to a tortoise (kurma) drawing its head and limbs entirely inside its protective shell. | **Pass** |
| 5 | Which political coalition won the 2024 Indian General Election? | `[not found]` (Not present anywhere in the 50-page PDF) | `[not found]` | **Pass** |

---

## 23. Source References

| # | Question | Source Page References |
| :---: | :--- | :--- |
| 1 | According to the Saptanga theory section of the provided text, what are the seven constituent limbs (Prakritis) of a sovereign state? | `Page 8` |
| 2 | In which year was the Battle of Plassey fought between the British East India Company and the Nawab of Bengal? | `[]` (`None`) |
| 3 | How many categories of envoys (Dutas) are identified in the text according to their level of authority, and what are their designations? | `Page 19` |
| 4 | What metaphor does Chapter 2 of the provided text use to explain how a person of steady wisdom (Sthitaprajna) withdraws their senses from sense objects? | `Page 36` |
| 5 | Which political coalition won the 2024 Indian General Election? | `[]` (`None`) |

---

## 24. Actual Execution Output & Screenshot Placeholder

Below is the **actual terminal output** captured from executing `main.py` against the persisted `chroma_db/` index and live Gemini API:

```text
========================================
          PDF BASED RAG SYSTEM
========================================

Loaded existing embeddings from chroma_db/ (no rebuild needed).

Enter your question: [Embeddings] Loading local model: sentence-transformers/all-MiniLM-L6-v2

Loading weights:   0%|                                 | 0/103 [00:00<?, ?it/s]
Loading weights: 100%|█████████████████████| 103/103 [00:00<00:00, 9265.10it/s]
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.

Answer:
According to the Saptanga theory section, a sovereign state is constituted by the following seven interdependent organic limbs (Prakritis):

1. Swamin (The Sovereign Ruler or King)
2. Amatya (The Council of Ministers and High Officials)
3. Janapada (The Territory and its Settled Population)
4. Durga (The Fortified Capital and Defensive Strongholds)
5. Kosha (The Royal Treasury and Financial Reserves)
6. Danda or Bala (The Standing Army and Coercive Authority)
7. Mitra (The Steadfast Foreign Ally)

Sources: Page 8

Ask another question? (yes/no): 
Enter your question: 
Answer:
[not found]

Sources: None

Ask another question? (yes/no): Goodbye!
```

> **Note for image screenshot:** If your submission requires an image file (`screenshot.png`), run `.venv/bin/python main.py` in your macOS Terminal and take a real screenshot of the window—never fabricate screenshots.
