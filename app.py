import streamlit as st
import json
import datetime
import io
import re
import pickle
import hashlib
import faiss
from pathlib import Path
from collections import Counter

from utils.pdf_loader import extract_text_from_pdf
from utils.text_splitter import chunk_text
from utils.embeddings import get_embedding, get_embeddings_batch
from utils.vector_store import create_faiss_index
from utils.retriever import retrieve_chunks
from utils.chatbot import ask_gemini


# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────

st.set_page_config(
    page_title="DocMind · PDF Intelligence",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Mono:wght@400;500&family=DM+Sans:wght@300;400;500&display=swap');

/* ── Root Variables ── */
:root {
    --bg:        #0a0d14;
    --surface:   #111520;
    --card:      #161b2e;
    --border:    #1e2540;
    --accent:    #4f8aff;
    --accent2:   #a78bfa;
    --success:   #34d399;
    --warn:      #fbbf24;
    --danger:    #f87171;
    --text:      #e2e8f0;
    --muted:     #64748b;
    --tag-bg:    #1e2540;
}

/* ── Global Reset ── */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: var(--bg);
    color: var(--text);
}

.stApp { background-color: var(--bg); }

.block-container {
    max-width: 1300px;
    padding: 2rem 2rem 4rem;
}

/* ── Hide Streamlit Branding ── */
#MainMenu, footer, header { visibility: hidden; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background-color: var(--surface);
    border-right: 1px solid var(--border);
}

[data-testid="stSidebar"] .block-container {
    padding: 1.5rem 1rem;
}

/* ── Headings ── */
h1, h2, h3, h4 {
    font-family: 'Syne', sans-serif !important;
    letter-spacing: -0.02em;
}

/* ── Hero Banner ── */
.hero {
    background: linear-gradient(135deg, #0d1224 0%, #111827 50%, #0d1224 100%);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 2.5rem 3rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}

.hero::before {
    content: '';
    position: absolute;
    top: -60px; right: -60px;
    width: 220px; height: 220px;
    background: radial-gradient(circle, rgba(79,138,255,0.12) 0%, transparent 70%);
    border-radius: 50%;
}

.hero::after {
    content: '';
    position: absolute;
    bottom: -40px; left: 10%;
    width: 160px; height: 160px;
    background: radial-gradient(circle, rgba(167,139,250,0.08) 0%, transparent 70%);
    border-radius: 50%;
}

.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: 2.4rem;
    font-weight: 800;
    background: linear-gradient(135deg, #fff 30%, #4f8aff 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0 0 0.5rem 0;
    line-height: 1.15;
}

.hero-sub {
    color: var(--muted);
    font-size: 1rem;
    font-weight: 300;
    margin: 0 0 1.5rem 0;
}

.badge-row { display: flex; gap: 0.5rem; flex-wrap: wrap; }

.badge {
    background: var(--tag-bg);
    border: 1px solid var(--border);
    color: var(--accent);
    font-family: 'DM Mono', monospace;
    font-size: 0.72rem;
    padding: 0.25rem 0.75rem;
    border-radius: 999px;
}

/* ── Metric Cards ── */
.metric-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
    gap: 1rem;
    margin-bottom: 1.5rem;
}

.metric-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    position: relative;
    overflow: hidden;
}

.metric-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, var(--accent), var(--accent2));
}

.metric-value {
    font-family: 'Syne', sans-serif;
    font-size: 1.8rem;
    font-weight: 700;
    color: #fff;
    line-height: 1;
    margin-bottom: 0.3rem;
}

.metric-label {
    font-size: 0.78rem;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.08em;
}

/* ── Section Headers ── */
.section-header {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    margin: 2rem 0 1rem;
}

.section-header h3 {
    font-family: 'Syne', sans-serif;
    font-size: 1rem;
    font-weight: 700;
    color: #fff;
    margin: 0;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}

.section-line {
    flex: 1;
    height: 1px;
    background: var(--border);
}

/* ── Keyword Pills ── */
.kw-container { display: flex; flex-wrap: wrap; gap: 0.4rem; margin-bottom: 1rem; }

.kw-pill {
    background: var(--tag-bg);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 0.3rem 0.7rem;
    font-family: 'DM Mono', monospace;
    font-size: 0.75rem;
    color: var(--accent2);
}

/* ── Chat Messages ── */
.chat-container {
    display: flex;
    flex-direction: column;
    gap: 1rem;
    max-height: 520px;
    overflow-y: auto;
    padding-right: 0.5rem;
    margin-bottom: 1rem;
}

.chat-container::-webkit-scrollbar { width: 4px; }
.chat-container::-webkit-scrollbar-track { background: transparent; }
.chat-container::-webkit-scrollbar-thumb { background: var(--border); border-radius: 4px; }

.chat-bubble {
    display: flex;
    gap: 0.75rem;
    align-items: flex-start;
}

.chat-bubble.user { flex-direction: row-reverse; }

.avatar {
    width: 32px; height: 32px;
    border-radius: 8px;
    display: flex; align-items: center; justify-content: center;
    font-size: 0.85rem;
    flex-shrink: 0;
}

.avatar.user-av { background: linear-gradient(135deg, #4f8aff, #a78bfa); }
.avatar.bot-av  { background: linear-gradient(135deg, #1e2540, #2a3352); border: 1px solid var(--border); }

.bubble-content {
    max-width: 78%;
    padding: 0.85rem 1.1rem;
    border-radius: 12px;
    font-size: 0.92rem;
    line-height: 1.6;
}

.bubble-content.user {
    background: linear-gradient(135deg, rgba(79,138,255,0.15), rgba(167,139,250,0.1));
    border: 1px solid rgba(79,138,255,0.25);
    color: var(--text);
    border-bottom-right-radius: 4px;
}

.bubble-content.bot {
    background: var(--card);
    border: 1px solid var(--border);
    color: var(--text);
    border-bottom-left-radius: 4px;
}

.bubble-meta {
    font-size: 0.68rem;
    color: var(--muted);
    margin-top: 0.35rem;
    font-family: 'DM Mono', monospace;
}

/* ── Source Citation ── */
.source-tag {
    display: inline-block;
    background: rgba(79,138,255,0.1);
    border: 1px solid rgba(79,138,255,0.3);
    color: var(--accent);
    font-family: 'DM Mono', monospace;
    font-size: 0.68rem;
    padding: 0.15rem 0.5rem;
    border-radius: 4px;
    margin: 0.5rem 0.25rem 0 0;
}

/* ── Chunk Card ── */
.chunk-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.75rem;
    font-family: 'DM Mono', monospace;
    font-size: 0.78rem;
    color: var(--muted);
    line-height: 1.6;
}

.chunk-card .chunk-header {
    font-family: 'DM Sans', sans-serif;
    font-size: 0.8rem;
    font-weight: 600;
    color: var(--accent);
    margin-bottom: 0.5rem;
    letter-spacing: 0.04em;
}

/* ── Summary Box ── */
.summary-box {
    background: linear-gradient(135deg, rgba(52,211,153,0.05), rgba(79,138,255,0.05));
    border: 1px solid rgba(52,211,153,0.2);
    border-radius: 12px;
    padding: 1.5rem 1.8rem;
    color: var(--text);
    line-height: 1.75;
    font-size: 0.93rem;
}

/* ── File Pill ── */
.file-pill {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 0.6rem 1rem;
    display: flex;
    align-items: center;
    gap: 0.6rem;
    margin-bottom: 0.5rem;
    font-size: 0.85rem;
}

.file-pill-name { font-weight: 500; color: var(--text); }
.file-pill-size { font-size: 0.75rem; color: var(--muted); font-family: 'DM Mono', monospace; }

/* ── Info Panel ── */
.info-panel {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    font-size: 0.85rem;
    color: var(--muted);
    text-align: center;
    margin: 1rem 0;
}

/* ── Buttons ── */
.stButton > button {
    border-radius: 8px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 500 !important;
    height: 2.6rem !important;
    border: 1px solid var(--border) !important;
    background: var(--card) !important;
    color: var(--text) !important;
    transition: all 0.2s ease !important;
}

.stButton > button:hover {
    border-color: var(--accent) !important;
    color: var(--accent) !important;
    background: rgba(79,138,255,0.06) !important;
}

/* ── Inputs ── */
.stTextInput > div > div > input,
.stTextArea > div > div > textarea {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text) !important;
    font-family: 'DM Sans', sans-serif !important;
}

.stTextInput > div > div > input:focus,
.stTextArea > div > div > textarea:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 2px rgba(79,138,255,0.15) !important;
}

/* ── Progress Bar ── */
.stProgress > div > div > div {
    background: linear-gradient(90deg, var(--accent), var(--accent2)) !important;
    border-radius: 4px !important;
}

/* ── Expander ── */
.streamlit-expanderHeader {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text) !important;
    font-family: 'DM Sans', sans-serif !important;
}

/* ── Divider ── */
hr {
    border-color: var(--border) !important;
    margin: 1.5rem 0 !important;
}

/* ── Download Button ── */
.stDownloadButton > button {
    border-radius: 8px !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 0.82rem !important;
    border: 1px solid var(--border) !important;
    background: transparent !important;
    color: var(--muted) !important;
}

.stDownloadButton > button:hover {
    border-color: var(--success) !important;
    color: var(--success) !important;
}

/* ── Sidebar Labels ── */
.sidebar-label {
    font-family: 'Syne', sans-serif;
    font-size: 0.75rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: var(--muted);
    margin: 1.5rem 0 0.5rem;
}

.sidebar-logo {
    font-family: 'Syne', sans-serif;
    font-size: 1.3rem;
    font-weight: 800;
    background: linear-gradient(135deg, #fff 30%, #4f8aff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0.25rem;
}

.sidebar-tagline {
    font-size: 0.75rem;
    color: var(--muted);
    margin-bottom: 1.5rem;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# DISK PERSISTENCE  (data/ folder)
# ─────────────────────────────────────────────

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

INDEX_PATH    = DATA_DIR / "faiss_index.index"
CHUNKS_PATH   = DATA_DIR / "chunks.pkl"
METADATA_PATH = DATA_DIR / "metadata.pkl"
HISTORY_PATH  = DATA_DIR / "chat_history.json"
EMBED_PATH    = DATA_DIR / "embeddings.pkl"


def compute_corpus_hash(chunks: list, chunk_size: int, overlap: int) -> str:
    """Compute a deterministic SHA-256 hash for document content and chunk config."""
    hasher = hashlib.sha256()
    hasher.update(str(chunk_size).encode("utf-8"))
    hasher.update(str(overlap).encode("utf-8"))
    hasher.update("gemini-embedding-001".encode("utf-8"))
    for chunk in chunks:
        hasher.update(chunk.encode("utf-8"))
    return hasher.hexdigest()


def save_index(index, chunks, metadata):
    try:
        faiss.write_index(index, str(INDEX_PATH))
        with open(CHUNKS_PATH,   "wb") as f: pickle.dump(chunks,   f)
        with open(METADATA_PATH, "wb") as f: pickle.dump(metadata, f)
    except Exception as e:
        st.warning(f"Could not persist FAISS index: {e}")


def save_embeddings(embeddings: list, corpus_hash: str):
    try:
        data = {"embeddings": embeddings, "hash": corpus_hash}
        with open(EMBED_PATH, "wb") as f:
            pickle.dump(data, f)
    except Exception as e:
        st.warning(f"Could not persist embeddings cache: {e}")


def load_embeddings_from_disk(expected_hash: str):
    if EMBED_PATH.exists():
        try:
            with open(EMBED_PATH, "rb") as f:
                data = pickle.load(f)
                if isinstance(data, dict) and data.get("hash") == expected_hash:
                    return data.get("embeddings")
        except Exception:
            pass
    return None


def load_index_from_disk():
    """Return (index, chunks, metadata) from disk, or (None, None, None)."""
    if INDEX_PATH.exists() and CHUNKS_PATH.exists() and METADATA_PATH.exists():
        try:
            index = faiss.read_index(str(INDEX_PATH))
            with open(CHUNKS_PATH,   "rb") as f: chunks   = pickle.load(f)
            with open(METADATA_PATH, "rb") as f: metadata = pickle.load(f)
            return index, chunks, metadata
        except Exception:
            pass
    return None, None, None


def save_chat_history(history):
    try:
        with open(HISTORY_PATH, "w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=2)
    except Exception as e:
        st.warning(f"Could not save chat history: {e}")


def load_chat_history_from_disk():
    if HISTORY_PATH.exists():
        try:
            with open(HISTORY_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return []


# ─────────────────────────────────────────────
# SESSION STATE INIT
# ─────────────────────────────────────────────

defaults = {
    "index": None,
    "chunks": None,
    "metadata": [],      # [{filename, pages, chars, chunks}]
    "chat_history": [],  # [{role, content, sources, timestamp}]
    "all_text": "",
    "all_chunks": [],
}

for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ── Auto-load from disk on first run ──
if "disk_loaded" not in st.session_state:
    disk_index, disk_chunks, disk_metadata = load_index_from_disk()
    if disk_index is not None:
        st.session_state.index    = disk_index
        st.session_state.chunks   = disk_chunks
        st.session_state.metadata = disk_metadata
        st.session_state.all_chunks = disk_chunks

    disk_history = load_chat_history_from_disk()
    if disk_history:
        st.session_state.chat_history = disk_history

    st.session_state["disk_loaded"] = True


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

STOPWORDS = {
    "the","a","an","and","or","but","in","on","at","to","for","of","with",
    "is","was","are","were","be","been","being","have","has","had","do",
    "does","did","will","would","could","should","may","might","this","that",
    "these","those","i","we","you","he","she","it","they","from","by","as",
    "not","also","which","about","up","if","than","so","its","into","such",
    "more","their","there","all","our","can","been","only","other","any",
    "each","much","very","just","over","after","where","when","then","both",
}

def extract_keywords(text, n=20):
    words = re.findall(r'\b[a-zA-Z]{4,}\b', text.lower())
    filtered = [w for w in words if w not in STOPWORDS]
    return [word for word, _ in Counter(filtered).most_common(n)]


def format_timestamp(ts: str) -> str:
    return ts[11:16] if len(ts) > 10 else ts


def get_summary(text: str) -> str:
    snippet = text[:6000]
    return ask_gemini(
        "Provide a concise executive summary (4–6 sentences) of the document covering its main topic, key findings, and purpose.",
        snippet
    )


def export_chat_history() -> bytes:
    lines = []
    for msg in st.session_state.chat_history:
        role = "You" if msg["role"] == "user" else "DocMind"
        ts   = format_timestamp(msg.get("timestamp", ""))
        lines.append(f"[{ts}] {role}: {msg['content']}")
        if msg.get("sources"):
            lines.append(f"  Sources: {', '.join(msg['sources'])}")
        lines.append("")
    return "\n".join(lines).encode("utf-8")


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────

with st.sidebar:
    st.markdown('<div class="sidebar-logo">Swikarb69</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-logo">Presents</div>', unsafe_allow_html=True)
    st.markdown('''
        <div style="display:flex; align-items:center; gap:0.5rem; margin-bottom:0.1rem;">
            <svg width="28" height="28" viewBox="0 0 100 100" xmlns="http://www.w3.org/2000/svg">
                <defs>
                    <linearGradient id="brainGrad" x1="0%" y1="0%" x2="100%" y2="100%">
                        <stop offset="0%" style="stop-color:#4f8aff"/>
                        <stop offset="50%" style="stop-color:#a78bfa"/>
                        <stop offset="100%" style="stop-color:#34d399"/>
                    </linearGradient>
                </defs>
                <text y="78" font-size="80" fill="url(#brainGrad)">🧠</text>
            </svg>
            <span class="sidebar-logo" style="margin:0;">DocMind</span>
        </div>
    ''', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-tagline">PDF Intelligence · RAG Pipeline</div>', unsafe_allow_html=True)

    uploaded_files = st.file_uploader(
        "Upload one or more PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed"
    )

    st.markdown('<div class="sidebar-label">⚙️ Retrieval Settings</div>', unsafe_allow_html=True)

    top_k = st.slider("Top-K Chunks", min_value=1, max_value=8, value=3, help="Number of chunks retrieved per question")

    chunk_size = st.slider("Chunk Size", min_value=400, max_value=2000, value=1000, step=100)

    overlap = st.slider("Chunk Overlap", min_value=0, max_value=400, value=200, step=50)

    st.markdown("---")

    if st.session_state.chat_history:
        st.download_button(
            label="⬇ Export Chat History",
            data=export_chat_history(),
            file_name=f"docmind_chat_{datetime.datetime.now().strftime('%Y%m%d_%H%M')}.txt",
            mime="text/plain",
        )
        if st.button("🗑 Clear Chat"):
            st.session_state.chat_history = []
            save_chat_history([])
            st.rerun()

    st.markdown("---")

    st.markdown("""
    <div style="font-size:0.72rem; color: #475569; line-height:1.7;">
    <strong style="color:#64748b;">Stack</strong><br>
    Gemini 2.5 Flash · gemini-embedding-001<br>
    FAISS · pypdf · Streamlit<br><br>
    <strong style="color:#64748b;">Pipeline</strong><br>
    PDF → Chunks → Embeddings<br>→ FAISS Index → RAG → Answer
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
# HERO
# ─────────────────────────────────────────────

st.markdown("""
<div class="hero">
    <p class="hero-title">PDF Intelligence Platform</p>
    <p class="hero-sub">Upload PDFs · Build a knowledge base · Ask anything in natural language</p>
    <div class="badge-row">
        <span class="badge">Gemini 2.5 Flash</span>
        <span class="badge">FAISS Vector DB</span>
        <span class="badge">RAG Pipeline</span>
        <span class="badge">Semantic Search</span>
        <span class="badge">Multi-PDF</span>
    </div>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# NO FILES STATE
# ─────────────────────────────────────────────

if not uploaded_files:
    st.markdown("""
    <div class="info-panel">
        <div style="font-size:2.5rem; margin-bottom:0.75rem;">📄</div>
        <div style="font-size:1rem; color:#94a3b8; font-weight:500; margin-bottom:0.4rem;">No documents loaded</div>
        <div style="font-size:0.85rem;">Upload one or more PDFs from the sidebar to get started.</div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()


# ─────────────────────────────────────────────
# PROCESS UPLOADED FILES
# ─────────────────────────────────────────────

# Check if files changed
file_names = sorted([f.name for f in uploaded_files])
cached_names = sorted([m["filename"] for m in st.session_state.metadata])

if file_names != cached_names:
    st.session_state.index    = None
    st.session_state.chunks   = None
    st.session_state.metadata = []
    st.session_state.all_text = ""
    st.session_state.all_chunks = []

    combined_text   = ""
    combined_chunks = []
    metadata_list   = []

    for f in uploaded_files:
        try:
            raw_text = extract_text_from_pdf(f)
        except Exception as e:
            st.error(f"Error processing file {f.name}: {e}")
            continue

        doc_chunks = chunk_text(raw_text, chunk_size=chunk_size, overlap=overlap)

        metadata_list.append({
            "filename": f.name,
            "chars":    len(raw_text),
            "chunks":   len(doc_chunks),
        })

        combined_text   += raw_text + "\n\n"
        combined_chunks += doc_chunks

    st.session_state.all_text   = combined_text
    st.session_state.all_chunks = combined_chunks
    st.session_state.metadata   = metadata_list


all_text   = st.session_state.all_text
all_chunks = st.session_state.all_chunks
metadata   = st.session_state.metadata


# ─────────────────────────────────────────────
# DOCUMENT OVERVIEW
# ─────────────────────────────────────────────

st.markdown("""
<div class="section-header">
    <h3>📂 Loaded Documents</h3>
    <div class="section-line"></div>
</div>
""", unsafe_allow_html=True)

for m in metadata:
    st.markdown(f"""
    <div class="file-pill">
        <span>📄</span>
        <span class="file-pill-name">{m['filename']}</span>
        <span class="file-pill-size">{m['chars']:,} chars · {m['chunks']} chunks</span>
    </div>
    """, unsafe_allow_html=True)

st.markdown("""
<div class="section-header" style="margin-top:1.5rem;">
    <h3>📊 Corpus Statistics</h3>
    <div class="section-line"></div>
</div>
""", unsafe_allow_html=True)

total_chars  = sum(m["chars"]  for m in metadata)
total_chunks = sum(m["chunks"] for m in metadata)

st.markdown(f"""
<div class="metric-grid">
    <div class="metric-card">
        <div class="metric-value">{len(metadata)}</div>
        <div class="metric-label">Documents</div>
    </div>
    <div class="metric-card">
        <div class="metric-value">{total_chars:,}</div>
        <div class="metric-label">Total Characters</div>
    </div>
    <div class="metric-card">
        <div class="metric-value">{total_chunks}</div>
        <div class="metric-label">Total Chunks</div>
    </div>
    <div class="metric-card">
        <div class="metric-value">3072</div>
        <div class="metric-label">Embedding Dims</div>
    </div>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# KEYWORDS
# ─────────────────────────────────────────────

keywords = extract_keywords(all_text)
if keywords:
    st.markdown("""
    <div class="section-header">
        <h3>🔑 Top Keywords</h3>
        <div class="section-line"></div>
    </div>
    """, unsafe_allow_html=True)

    kw_html = '<div class="kw-container">' + \
              "".join(f'<span class="kw-pill">{kw}</span>' for kw in keywords) + \
              '</div>'
    st.markdown(kw_html, unsafe_allow_html=True)


# ─────────────────────────────────────────────
# DOCUMENT PREVIEW & SUMMARY
# ─────────────────────────────────────────────

col_prev, col_sum = st.columns(2)

with col_prev:
    with st.expander("📄 Raw Text Preview"):
        st.text_area("Extracted Text", all_text[:15000], height=300, label_visibility="collapsed")

with col_sum:
    with st.expander("📝 AI Summary"):
        if st.button("Generate Summary"):
            with st.spinner("Summarising…"):
                try:
                    summary = get_summary(all_text)
                    st.session_state["summary"] = summary
                except Exception as e:
                    st.error(f"Failed to generate summary: {e}")

        if "summary" in st.session_state:
            st.markdown(f'<div class="summary-box">{st.session_state["summary"]}</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="info-panel">Click <strong>Generate Summary</strong> to get an AI-generated overview.</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────
# CHUNK PREVIEW
# ─────────────────────────────────────────────

with st.expander(f"🧩 Chunk Preview  ({total_chunks} total)"):
    preview_n = min(4, len(all_chunks))
    for i in range(preview_n):
        st.markdown(f"""
        <div class="chunk-card">
            <div class="chunk-header">Chunk {i+1} &nbsp;·&nbsp; {len(all_chunks[i])} chars</div>
            {all_chunks[i][:600]}{'…' if len(all_chunks[i]) > 600 else ''}
        </div>
        """, unsafe_allow_html=True)
    if total_chunks > preview_n:
        st.markdown(f'<div class="info-panel">Showing {preview_n} of {total_chunks} chunks.</div>', unsafe_allow_html=True)


st.markdown("---")


# ─────────────────────────────────────────────
# BUILD VECTOR INDEX
# ─────────────────────────────────────────────

st.markdown("""
<div class="section-header">
    <h3>🧠 Knowledge Base</h3>
    <div class="section-line"></div>
</div>
""", unsafe_allow_html=True)

if st.session_state.index is None:
    st.markdown('<div class="info-panel">The FAISS index has not been built yet. Click the button below to generate embeddings.</div>', unsafe_allow_html=True)

    if st.button("⚡ Generate Embeddings & Build FAISS Index", use_container_width=True):
        with st.spinner("Generating embeddings — this may take a moment…"):
            progress = st.progress(0.0)

            def p_callback(completed, total):
                if total > 0:
                    progress.progress(completed / total)

            try:
                corpus_hash = compute_corpus_hash(all_chunks, chunk_size, overlap)
                cached_embeds = load_embeddings_from_disk(corpus_hash)

                if cached_embeds is not None:
                    embeddings = cached_embeds
                    progress.progress(1.0)
                else:
                    embeddings = get_embeddings_batch(all_chunks, progress_callback=p_callback)
                    save_embeddings(embeddings, corpus_hash)

                index = create_faiss_index(embeddings)
                st.session_state.index  = index
                st.session_state.chunks = all_chunks

                # Persist index to disk
                save_index(index, all_chunks, metadata)
                st.success(f"✅ FAISS Index built · {len(all_chunks)} vectors · {len(embeddings[0])}D")
            except Exception as e:
                st.error(f"Failed to build knowledge base: {e}")

        st.rerun()

else:
    n_vecs = st.session_state.index.ntotal
    st.markdown(f"""
    <div class="metric-grid">
        <div class="metric-card">
            <div class="metric-value" style="color:#34d399;">✓</div>
            <div class="metric-label">Index Status</div>
        </div>
        <div class="metric-card">
            <div class="metric-value">{n_vecs}</div>
            <div class="metric-label">Vectors Stored</div>
        </div>
        <div class="metric-card">
            <div class="metric-value">{top_k}</div>
            <div class="metric-label">Top-K Retrieval</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if st.button("🔄 Rebuild Index", use_container_width=False):
        st.session_state.index  = None
        st.session_state.chunks = None
        # Remove stale disk files so they don't auto-reload
        for p in [INDEX_PATH, CHUNKS_PATH, METADATA_PATH, EMBED_PATH]:
            if p.exists(): p.unlink()
        st.rerun()


st.markdown("---")


# ─────────────────────────────────────────────
# CHAT SECTION
# ─────────────────────────────────────────────

st.markdown("""
<div class="section-header">
    <h3>💬 Chat with your Documents</h3>
    <div class="section-line"></div>
</div>
""", unsafe_allow_html=True)

if st.session_state.index is None:
    st.markdown('<div class="info-panel">Build the knowledge base first to start chatting.</div>', unsafe_allow_html=True)
    st.stop()

# ── Render chat history ──
if st.session_state.chat_history:
    chat_html = '<div class="chat-container">'

    for msg in st.session_state.chat_history:
        ts      = format_timestamp(msg.get("timestamp", ""))
        role    = msg["role"]
        content = msg["content"]
        sources = msg.get("sources", [])

        if role == "user":
            chat_html += f"""
            <div class="chat-bubble user">
                <div class="avatar user-av">👤</div>
                <div>
                    <div class="bubble-content user">{content}</div>
                    <div class="bubble-meta" style="text-align:right;">{ts}</div>
                </div>
            </div>"""
        else:
            source_tags = "".join(f'<span class="source-tag">chunk {s}</span>' for s in sources)
            chat_html += f"""
            <div class="chat-bubble">
                <div class="avatar bot-av">🧠</div>
                <div>
                    <div class="bubble-content bot">{content}</div>
                    {f'<div>{source_tags}</div>' if source_tags else ''}
                    <div class="bubble-meta">{ts}</div>
                </div>
            </div>"""

    chat_html += '</div>'
    st.markdown(chat_html, unsafe_allow_html=True)

# ── Input ──
question = st.text_input(
    "Ask a question about your documents",
    placeholder="e.g. What are the key conclusions? / Summarise section 3 / What methodology was used?",
    label_visibility="collapsed"
)

col_ask, col_clear = st.columns([4, 1])

with col_ask:
    ask_btn = st.button("🚀 Ask", use_container_width=True)

with col_clear:
    if st.button("🗑 Clear", use_container_width=True):
        st.session_state.chat_history = []
        save_chat_history([])
        st.rerun()

if ask_btn and question.strip():
    ts_now = datetime.datetime.now().isoformat()

    # Store user message
    st.session_state.chat_history.append({
        "role":      "user",
        "content":   question,
        "sources":   [],
        "timestamp": ts_now,
    })

    with st.spinner("Searching knowledge base…"):
        try:
            q_embedding = get_embedding(question)

            relevant_chunks, chunk_indices = retrieve_chunks(
                q_embedding,
                st.session_state.index,
                st.session_state.chunks,
                k=top_k
            )

            # Direct O(1) index lookup for 1-based display citations
            display_citations = [str(i + 1) for i in chunk_indices]

            context = "\n\n".join(relevant_chunks)
            if context.strip():
                answer = ask_gemini(question, context)
            else:
                answer = "I could not find relevant information in the uploaded documents."
                display_citations = []
        except Exception as e:
            answer = f"⚠️ Unable to answer: {e}"
            display_citations = []

    ts_reply = datetime.datetime.now().isoformat()

    st.session_state.chat_history.append({
        "role":      "assistant",
        "content":   answer,
        "sources":   display_citations,
        "timestamp": ts_reply,
    })

    # ── Persist chat to disk ──
    save_chat_history(st.session_state.chat_history)

    st.rerun()

# ── Retrieved context expander (last query) ──
last_bot_msgs = [m for m in st.session_state.chat_history if m["role"] == "assistant"]
if last_bot_msgs:
    sources = last_bot_msgs[-1].get("sources", [])
    if sources and st.session_state.chunks:
        with st.expander("🔍 Retrieved Context (last answer)"):
            for s in sources:
                try:
                    idx   = int(s) - 1
                    chunk = st.session_state.chunks[idx]
                    st.markdown(f"""
                    <div class="chunk-card">
                        <div class="chunk-header">Chunk {s} &nbsp;·&nbsp; {len(chunk)} chars</div>
                        {chunk[:800]}{'…' if len(chunk) > 800 else ''}
                    </div>
                    """, unsafe_allow_html=True)
                except (IndexError, ValueError):
                    pass