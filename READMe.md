```md
# RAG System with FAISS and Groq

A complete **Retrieval-Augmented Generation (RAG) system** combining document processing, vector embeddings, and LLM intelligence for intelligent Q&A.

**Key Features:**
- 📄 Character-based document chunking (2000 chars default)
- 🔍 FAISS vector database for fast similarity search
- 🤖 Groq LLM integration with dual-model strategy
- ✉️ Automated email delivery of responses
- 📊 Excel corpus support (Q&A pairs)
- 📈 Similarity threshold with intelligent fallback

---

## 📋 Table of Contents

- [Quick Start](#-quick-start)
- [Features](#-features)
- [Architecture](#-architecture)
- [Installation](#-installation)
- [Configuration](#-configuration)
- [Project Structure](#-project-structure)
- [Usage](#-usage)
- [How It Works](#-how-it-works)
- [Similarity Logic](#-similarity-threshold-logic)
- [Email Format](#-email-format)
- [Troubleshooting](#-troubleshooting)
- [Dependencies](#-dependencies)
- [Concepts](#-key-concepts)

---

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Create .env file with API keys
cp .env.example .env

# 3. Run the system (auto-builds index if missing)
python main.py

# 4. Enter your question when prompted
```

---

## ✨ Features

### 1. **Character-Based Chunking**
- Text split by **character count** (default: 2000 chars)
- Preserves semantic boundaries better than fixed tokens
- Configurable chunk size via CLI arguments

### 2. **Excel Corpus Support**
- Load Q&A pairs from `qa_corpus.xlsx`
- Columns: `Questions` | `Answers`
- Automatically combines and chunks text

### 3. **FAISS Vector Database**
- Fast L2 distance-based similarity search
- Pre-computed embeddings via `all-MiniLM-L6-v2`
- Persistent storage (`faiss_index` + `chunks.pkl`)

### 4. **Dual LLM Strategy (Groq)**

| Scenario | Model | Purpose |
|----------|-------|---------|
| **High Similarity** (≥ threshold) | `llama-3.1-8b-instant` | RAG with retrieved context |
| **Low Similarity** (< threshold) | `openai/gpt-oss-120b` | Tool-calling / Fallback |

### 5. **Email Integration**
- Automatic email delivery after each query
- HTML + plaintext formatting
- Error alerts via `send_error_email()`

### 6. **Comprehensive Logging**
- Index building progress
- Embedding statistics
- Search scores
- Response generation details

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      USER QUERY                             │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
        ┌──────────────────────────────────┐
        │  Embed Query (SentenceTransformer)│
        └──────────────────┬───────────────┘
                           │
                           ▼
        ┌──────────────────────────────────┐
        │  Search FAISS Index (top-k=3)     │
        └──────────────────┬───────────────┘
                           │
                           ▼
        ┌──────────────────────────────────┐
        │  Calculate Similarity Score      │
        └──────────────┬───────────────────┘
                       │
        ┌──────────────┴───────────────┐
        │                              │
        ▼                              ▼
    [Score ≥ 0.7]               [Score < 0.7]
        │                            │
        ▼                            ▼
    RAG Model                   Tool-Calling Model
    (llama-3.1-8b)          (openai/gpt-oss-120b)
        │                            │
        └──────────────┬─────────────┘
                       │
                       ▼
        ┌──────────────────────────────────┐
        │   Send Email Response (Always)   │
        └──────────────────────────────────┘
```

---

## 📦 Installation

### Prerequisites
- Python 3.8+
- Groq API key
- Gmail account (or SMTP credentials) for email sending

### Step 1: Project Files

Ensure these files exist in your project directory:

```

project/
├── main.py
├── rag_system.py
├── document_processor.py
├── vector_store.py
├── groq_client.py
├── email_sender.py
├── qa_corpus.xlsx
├── requirements.txt
├── .env
└── README.md

````

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
````

If you don’t have a `requirements.txt`, the core dependencies are:

```bash
pip install pandas numpy faiss-cpu sentence-transformers groq python-dotenv openpyxl
```

---

## ⚙️ Configuration

### 1) Create a `.env` file

Create a `.env` file in the project root:

```env
# Groq API
GROQ_API_KEY=your_groq_api_key_here

# Email (SMTP)
SMTP_SERVER=smtp.gmail.com
SMTP_PORT=587
EMAIL_SENDER=your_email@gmail.com
EMAIL_PASSWORD=your_app_password_here
EMAIL_RECEIVER=receiver_email@example.com
```

> Note: In your code, `SIMILARITY_THRESHOLD` and `CHUNK_SIZE` are primarily controlled via CLI args (in `main.py`) and constructor defaults (in `RAGSystem`). They are not currently read from `.env` inside the logic, unless you add that.

### 2) Groq API Key

1. Go to Groq Console
2. Create an API key
3. Add it to `.env` as `GROQ_API_KEY`

### 3) Gmail App Password (recommended)

1. Enable 2FA for your Google account
2. Generate an App Password for Mail
3. Use the App Password in `EMAIL_PASSWORD`

---

## 🚀 Usage

### Option A: Run Single Question Mode (Auto-build index if missing)

```bash
python main.py
```

This will:

* Load `.env`
* Initialize `RAGSystem`
* Try to load the FAISS index
* If missing, it automatically builds the index (embeddings + FAISS)
* Prompts for **one question**
* Runs retrieval + generation
* **Always sends email** with the final output

### Option B: Run with Custom Arguments

```bash
python main.py --corpus qa_corpus.xlsx --threshold 0.7 --chunk-size 2000 --top-k 3
```

Arguments:

* `--corpus`: Excel file path (default: `qa_corpus.xlsx`)
* `--threshold`: similarity threshold (default: `0.7`)
* `--chunk-size`: chunk size in characters (default: `2000`)
* `--top-k`: number of retrieved chunks (default: `3`)

---

## 📁 Project Structure

```
project/
│
├── main.py                   # Simplified entry point (single question, auto-build index)
├── rag_system.py             # Core RAG orchestration (indexing + query pipeline)
├── document_processor.py     # Excel loading + chunking by characters
├── vector_store.py           # Embeddings + FAISS index + save/load
├── groq_client.py            # Groq API integration (RAG + fallback + tool-calling)
├── email_sender.py           # Email sending (plain + HTML) + error emails
│
├── qa_corpus.xlsx            # Knowledge base (Q&A pairs)
├── requirements.txt          # Python dependencies
├── .env                      # Secrets/config (not committed)
│
└── Generated files:
    ├── faiss_index           # FAISS vector index file
    └── chunks.pkl            # Pickled chunk metadata
```

---

## 🔧 How It Works

### 1) Document Processing (`document_processor.py`)

* Loads `qa_corpus.xlsx`
* Validates columns: `Questions`, `Answers`
* Combines each Q&A pair into:

```
Question: <question text>

Answer: <answer text>
```

* Chunks combined text by **character count** (`chunk_size`)
* Stores metadata per chunk:

  * `source_question`
  * `qa_pair_id`
  * `chunk_id`
  * `total_chunks`

### 2) Vector Indexing (`vector_store.py`)

* Uses SentenceTransformers:

  * model: `all-MiniLM-L6-v2`
* Embeds chunk texts
* Stores in FAISS:

  * `faiss.IndexFlatL2(dimension)`
* Persists:

  * `faiss_index`
  * `chunks.pkl`

### 3) Retrieval + Similarity Scoring

* Embeds user query
* Searches FAISS for top-k nearest neighbors
* Converts L2 distances into a normalized similarity score:

> Smaller distance → higher similarity
> Similarity is computed as: `1 - (distance / max_distance)`

### 4) Response Generation (`groq_client.py`)

#### RAG Mode (High Similarity)

* Uses `llama-3.1-8b-instant`
* Builds a context prompt using retrieved chunks:

```
Context 1:
...

Context 2:
...

Question: ...
Answer:
```

#### Tool-Calling / Fallback Mode (Low Similarity)

* Uses `openai/gpt-oss-120b`
* In `main.py`, low similarity triggers:

  * `generate_response_with_tool_calling(query, tools=[])`
* In `rag_system.py`, low similarity triggers:

  * `generate_fallback_response(query, model="openai/gpt-oss-120b")`


### 5) Email Delivery (`email_sender.py`)

Each query sends an email containing:

* Timestamp
* Method used (RAG / ToolCalling / Fallback)
* Similarity score (if available)
* Query
* Response
* HTML formatted block for readability

Errors can also be emailed via `send_error_email()`.

---

## 🎯 Similarity Threshold Logic

Default threshold: `0.7`

* **Score >= threshold**

  * Uses RAG model: `llama-3.1-8b-instant`
  * Context: retrieved chunks from your corpus

* **Score < threshold**

  * Uses `openai/gpt-oss-120b`
  * Typically for out-of-domain queries or weak matches

Tuning:

* Higher threshold (0.8–0.9): stricter, more fallback usage
* Lower threshold (0.5–0.6): more RAG usage, possibly more hallucination risk if retrieval is weak

---

## 📧 Email Format

Subject:

* `RAG System Response - <method>`

Body includes:

* Timestamp
* Response method
* Similarity score (if available)
* Query
* Response
* Footer indicating automated message

---

## 🛠 Troubleshooting

### 1) `GROQ_API_KEY not found`

Make sure `.env` contains:

```env
GROQ_API_KEY=...
```

and that `load_dotenv()` runs before `GroqClient()` initializes.

### 2) Email not sending

* Verify `.env` has:

  * `EMAIL_SENDER`, `EMAIL_PASSWORD`, `EMAIL_RECEIVER`
* For Gmail, use an **App Password**
* SMTP defaults:

  * server: `smtp.gmail.com`
  * port: `587`

### 3) `faiss_index` / `chunks.pkl` missing

Run:

```bash
python main.py
```

It will auto-build the index if missing.

### 4) Excel column error

Your Excel must contain exact column names:

* `Questions`
* `Answers`

---

## 📌 Example Output

```
============================================================
Method: RAG (llama-3.1-8b-instant)
Similarity Score: 0.8532
============================================================
<model response here>
============================================================

✓ Response sent via email
```

```
```
