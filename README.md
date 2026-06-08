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

> A production-ready **Retrieval-Augmented Generation (RAG)** pipeline that lets you chat with your PDFs using Gemini 2.5 Flash, semantic search, and a FAISS vector database.

<br/>

[**🌐 Try it Live →**](https://swikarb69-pdf-chatbot.streamlit.app/)

</div>

---

## ✨ Features

| | Feature | Description |
|---|---|---|
| 📄 | **Multi-PDF Upload** | Process multiple documents simultaneously |
| 🧠 | **FAISS Vector Index** | Lightning-fast semantic search across your corpus |
| 💬 | **Conversational Chat** | Natural language Q&A with source citations |
| 📝 | **AI Summary** | One-click executive summary of any document |
| 🔑 | **Keyword Extraction** | Automatic top-keyword detection with stopword filtering |
| 💾 | **Persistent Storage** | Index & chat history saved to disk — survives restarts |
| ⚡ | **Retry Logic** | Exponential backoff for Gemini API rate limits |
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
│         Sliding-Window Chunking  (1000 chars)           │
└─────────────────────┬───────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────┐
│       Embeddings  (gemini-embedding-001 · 3072D)        │
└─────────────────────┬───────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────┐
│        FAISS Index  ◄── saved to data/ on disk          │
└──────┬──────────────────────────────────────────────────┘
       │
       │   User Question
       │        │
       │        ▼
       │   Embed Question
       │        │
       │        ▼
       └──► Retrieve Top-K Chunks
                │
                ▼
       ┌─────────────────┐
       │ Gemini 2.5 Flash│  ◄── RAG prompt with context
       └────────┬────────┘
                │
                ▼
       Answer + Source Citations
```

---

## 📁 Project Structure

```
pdf-rag-chatbot/
│
├── 📄 app.py                  # Main Streamlit application
│
├── 📂 utils/
│   ├── chatbot.py             # Gemini generation + retry logic
│   ├── embeddings.py          # gemini-embedding-001 wrapper
│   ├── pdf_loader.py          # PDF text extraction (pypdf)
│   ├── retriever.py           # FAISS nearest-neighbour retrieval
│   ├── text_splitter.py       # Sliding-window chunking
│   └── vector_store.py        # FAISS index creation
│
├── 📂 data/                   # Auto-created at runtime (gitignored)
│   ├── faiss_index.index      # Persisted FAISS index
│   ├── chunks.pkl             # Persisted text chunks
│   ├── metadata.pkl           # Per-document metadata
│   └── chat_history.json      # Persisted conversation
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
| Vector Store | FAISS (`faiss-cpu`) |
| PDF Parsing | `pypdf` |
| Frontend | Streamlit |
| Persistence | `pickle` + `json` |

---

## 📌 Notes

- `data/` is gitignored — the FAISS index and chat history are local only
- On app restart, the index and chat history auto-restore from disk — no need to re-upload
- Gemini API calls use **exponential backoff** (2s → 4s → 8s → 16s) for 503 overload errors
- Python 3.11 recommended — 3.12+ may have FAISS compatibility issues

---

## 👤 Author

**Swikar Bhattarai**
- GitHub: [@swikarb69](https://github.com/swikarb69)
- LinkedIn: [Swikar Bhattarai](https://linkedin.com/in/swikar-bhattarai-11178b240)

---

## 📄 License

MIT — free to use, modify, and distribute with attribution.