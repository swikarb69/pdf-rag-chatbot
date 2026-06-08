# 🧠 DocMind — PDF Intelligence Platform

A production-ready **Retrieval-Augmented Generation (RAG)** chatbot that lets you upload PDFs and ask questions in natural language. Built with Gemini 2.5 Flash, FAISS, and Streamlit.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35%2B-red)
![License](https://img.shields.io/badge/License-MIT-green)

---

## ✨ Features

- 📄 **Multi-PDF upload** — process multiple documents at once
- 🧠 **FAISS vector index** — fast semantic search over your documents
- 💬 **Conversational chat** — ask anything, get cited answers
- 📝 **AI summary** — one-click executive summary of any document
- 🔑 **Keyword extraction** — automatic top-keyword detection
- 💾 **Persistent storage** — index and chat history saved to disk, survives restarts
- ⚡ **Retry logic** — graceful handling of Gemini API rate limits
- 📥 **Export chat** — download your conversation as a `.txt` file

---

## 🏗️ Architecture

```
PDF Upload
    │
    ▼
Text Extraction (pypdf)
    │
    ▼
Text Chunking (sliding window)
    │
    ▼
Embeddings (gemini-embedding-001)
    │
    ▼
FAISS Index ◄──── saved to data/faiss_index.index
    │
    ▼
User Question ──► Embed Question ──► Retrieve Top-K Chunks
                                              │
                                              ▼
                                    Gemini 2.5 Flash (RAG)
                                              │
                                              ▼
                                         Answer + Citations
```

---

## 📁 Project Structure

```
pdf-rag-chatbot/
│
├── app.py                  # Main Streamlit application
│
├── utils/
│   ├── chatbot.py          # Gemini generation with retry logic
│   ├── embeddings.py       # Gemini embedding-001
│   ├── pdf_loader.py       # PDF text extraction
│   ├── retriever.py        # FAISS nearest-neighbour retrieval
│   ├── text_splitter.py    # Sliding-window chunking
│   └── vector_store.py     # FAISS index creation
│
├── data/                   # Auto-created at runtime (gitignored)
│   ├── faiss_index.index
│   ├── chunks.pkl
│   ├── metadata.pkl
│   └── chat_history.json
│
├── requirements.txt
├── .env.example
└── .gitignore
```

---

## 🚀 Getting Started

### 1. Clone the repo

```bash
git clone https://github.com/your-username/pdf-rag-chatbot.git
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

Edit `.env` and add your [Google AI Studio](https://aistudio.google.com/app/apikey) key:

```
GOOGLE_API_KEY=your_key_here
```

### 5. Run the app

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## ⚙️ Configuration

All retrieval settings are adjustable in the sidebar at runtime — no code changes needed:

| Setting | Default | Description |
|---|---|---|
| Top-K Chunks | 3 | Number of chunks retrieved per question |
| Chunk Size | 1000 | Characters per chunk |
| Chunk Overlap | 200 | Overlap between consecutive chunks |

---

## 🔧 Tech Stack

| Component | Technology |
|---|---|
| LLM | Gemini 2.5 Flash (`google-genai`) |
| Embeddings | `gemini-embedding-001` (3072D) |
| Vector Store | FAISS (`faiss-cpu`) |
| PDF Parsing | `pypdf` |
| Frontend | Streamlit |

---

## 📌 Notes

- The `data/` folder is gitignored — the FAISS index and chat history live locally only
- On first run with existing `data/` files, the index and chat history are automatically restored
- Gemini API calls include exponential backoff retry (up to 4 attempts) for 503 errors

---

## 📄 License

MIT