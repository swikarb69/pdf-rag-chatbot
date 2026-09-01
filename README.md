<div align="center">

# 🧠 DocMind
### PDF Intelligence Platform

**Upload PDFs. Ask anything. Get cited answers — instantly.**

[![Live Demo](https://img.shields.io/badge/🚀%20Live%20Demo-DocMind-4f8aff?style=for-the-badge)](https://swikarb69-pdf-chatbot.streamlit.app/)
[![GitHub](https://img.shields.io/badge/GitHub-swikarb69-181717?style=for-the-badge&logo=github)](https://github.com/swikarb69/pdf-rag-chatbot)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)
[![License](https://img.shields.io/badge/License-MIT-34d399?style=for-the-badge)](LICENSE)

<br/>

> A production-ready **Retrieval-Augmented Generation (RAG)** pipeline that lets you chat with your PDFs using Gemini 2.5 Flash, semantic search, and an adaptive FAISS vector database.

<br/>

[**🌐 Try it Live →**](https://swikarb69-pdf-chatbot.streamlit.app/)

</div>

---

## ✨ Features

| | Feature | Description |
|---|---|---|
| 📄 | **Multi-PDF Upload** | Process multiple documents simultaneously with robust text extraction |
| 🧩 | **Recursive Boundary Chunking** | Smart text splitting preserving paragraph, sentence, and word boundaries |
| ⚡ | **Concurrent Batch Embeddings** | Multi-threaded embedding generation with progress bar tracking |
| 🧠 | **Adaptive FAISS Index** | IndexFlatIP for exact search (<100 vectors) & IndexHNSWFlat (>=100 vectors) |
| 💬 | **Conversational Chat** | Natural language Q&A with direct O(1) source index citations |
| 📝 | **AI Summary** | One-click executive summary of any document |
| 🔑 | **Keyword Extraction** | Automatic top-keyword detection with stopword filtering |
| 💾 | **Persistent Caching** | Index, embeddings, and chat history saved to disk with SHA-256 validation |
| 🔄 | **API Retry Logic** | Exponential backoff for 429 rate limit and 503/529 server overload errors |
| 📥 | **Export Chat** | Download full conversation as `.txt` |
| 🎛️ | **Runtime Config** | Adjust Top-K, chunk size & overlap live from the sidebar |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│                      PDF Upload                         │
└─────────────────────┬───────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────┐
│              Text Extraction  (pypdf)                   │
└─────────────────────┬───────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────┐
│         Recursive Boundary Text Splitter                │
└─────────────────────┬───────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────┐
│    Concurrent Batch Embeddings (gemini-embedding-001)   │
└─────────────────────┬───────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────┐
│    Adaptive FAISS Vector Index (L2-Normalized Vectors) │
│    ├── IndexFlatIP (< 100 vectors)                      │
│    └── IndexHNSWFlat (>= 100 vectors)                   │
└──────┬──────────────────────────────────────────────────┘
       │
       │   User Question
       │        │
       │        ▼
       │   Normalize Query Vector
       │        │
       │        ▼
       └──► Top-K Retrieval + Direct 0-Based Indices
                │
                ▼
       ┌─────────────────┐
       │ Gemini 2.5 Flash│  ◄── RAG prompt with context
       └────────┬────────┘
                │
                ▼
       Answer + Direct O(1) Source Citations
```

---

## 📁 Project Structure

```
pdf-rag-chatbot/
│
├── 📄 app.py                  # Main Streamlit application with batch embedding UI
│
├── 📂 utils/
│   ├── chatbot.py             # Gemini 2.5 Flash generation + backoff retry logic
│   ├── embeddings.py          # gemini-embedding-001 batch wrapper (ThreadPoolExecutor)
│   ├── pdf_loader.py          # PDF text extraction (list accumulation & validation)
│   ├── retriever.py           # FAISS query normalization & direct index retrieval
│   ├── text_splitter.py       # Recursive boundary-aware text chunking
│   └── vector_store.py        # Adaptive Flat / HNSW FAISS index builder
│
├── 📂 data/                   # Auto-created at runtime (gitignored)
│   ├── faiss_index.index      # Persisted FAISS index
│   ├── chunks.pkl             # Persisted text chunks
│   ├── metadata.pkl           # Per-document metadata
│   ├── chat_history.json      # Persisted conversation
│   └── embeddings.pkl         # Persisted embeddings cache with SHA-256 hash
│
├── 📄 requirements.txt
├── 📄 .env.example
└── 📄 .gitignore
```

---

## 🚀 Getting Started

### 1. Clone the repo

```bash
git clone https://github.com/swikarb69/pdf-rag-chatbot.git
cd pdf-rag-chatbot
```

### 2. Create a virtual environment

```bash
conda create -n pdf-rag python=3.11
conda activate pdf-rag
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set up your API key

```bash
cp .env.example .env
```

Edit `.env` and paste your [Google AI Studio](https://aistudio.google.com/app/apikey) key:

```env
GOOGLE_API_KEY=your_key_here
```

### 5. Run the app

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## ⚙️ Configuration

All settings are adjustable **live from the sidebar** — no code changes needed:

| Setting | Default | Range | Description |
|---|---|---|---|
| Top-K Chunks | 3 | 1 – 8 | Chunks retrieved per question |
| Chunk Size | 1000 | 400 – 2000 | Characters per chunk |
| Chunk Overlap | 200 | 0 – 400 | Overlap between chunks |

---

## 🔧 Tech Stack

| Layer | Technology |
|---|---|
| LLM | Gemini 2.5 Flash (`google-genai`) |
| Embeddings | `gemini-embedding-001` · 3072 dimensions |
| Vector Store | Adaptive FAISS (`IndexFlatIP` & `IndexHNSWFlat`) |
| PDF Parsing | `pypdf` |
| Frontend | Streamlit |
| Persistence | `pickle` + `json` |

---

## 📌 Notes

- `data/` is gitignored — the FAISS index, embeddings cache, and chat history are local only
- On app restart, the index and chat history auto-restore from disk — no need to re-upload
- Gemini API calls use **exponential backoff** (2s → 4s → 8s → 16s) for rate limit (429) and server overload (503/529) errors
- Python 3.11 recommended — 3.12+ may have FAISS compatibility issues

---

## 👤 Author

**Swikar Bhattarai**
- GitHub: [@swikarb69](https://github.com/swikarb69)
- LinkedIn: [Swikar Bhattarai](https://linkedin.com/in/swikar-bhattarai-11178b240)

---

## 📄 License

MIT — free to use, modify, and distribute with attribution.