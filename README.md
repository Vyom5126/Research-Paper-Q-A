# 📄Research Paper Q&A = Multi-PDF RAG with Citations

A conversational AI assistant that lets you upload research papers (PDFs) and ask questions across all of them with **page-level citations** and **conversation memory**.

Built with LangChain, FAISS, Groq (Llama 3.1), and Streamlit.

---

## Features

- **Multi-PDF ingestion** — Upload one or more research papers at once
- **Semantic search** — FAISS vector store with HuggingFace embeddings (`all-MiniLM-L6-v2`)
- **Page-level citations** — Every answer includes the paper title and exact page number it came from
- **Conversation memory** — Ask follow-up questions naturally; the chain remembers prior context
- **Clean Streamlit UI** — Sidebar for setup, chat-style interface for Q&A

---

## Architecture

```
PDF Files
   │
   ▼
pypdf (per-page extraction)
   │
   ▼
RecursiveCharacterTextSplitter  (chunk_size=1000, overlap=150)
   │
   ▼
HuggingFaceEmbeddings  →  FAISS vector store
                                 │
                           Retriever (top-k=4)
                                 │
                     ConversationalRetrievalChain
                                 │
                          ChatGroq / Llama 3.1
                                 │
                         Answer + Source Docs
                                 │
                        Streamlit chat UI
```

---

## Quickstart

### 1. Clone & create a virtual environment

```bash
git clone https://github.com/Vyom5126/Research-Paper-Q-A.git
cd <repo-name>

python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Set up your API key

Get a **free** Groq API key at <https://console.groq.com/keys>, then:

```bash
cp .env.example .env
```

Open `.env` and paste your key:

```
GROQ_API_KEY=your_groq_api_key_here
```

### 4. Run the app

```bash
streamlit run app.py
```

Open <http://localhost:8501> in your browser.

---

## Usage

1. Paste your Groq API key in the sidebar (or set it in `.env` — it auto-loads)
2. Upload one or more PDF research papers
3. Click **Build index** - the app embeds the papers locally using a HuggingFace model
4. Ask questions in the chat. Example prompts:
   - *"What attention mechanism is proposed in the Transformer paper?"*
   - *"How does BERT differ from GPT in its training objective?"*
   - *"Which paper introduced dense passage retrieval for open-domain QA?"*
5. Expand **Sources** under any answer to see the exact paper and page cited
6. Ask follow-up questions freely - the chain retains conversation history
7. Click **Clear conversation** to reset the chat without rebuilding the index

---

##  Project Structure

```
.
├── app.py                  # Streamlit UI
├── rag_pipeline.py         # Core RAG logic (loading, chunking, embedding, QA chain)
├── requirements.txt        # Python dependencies
├── .env.example            # Template for environment variables
├── .gitignore
├── Papers/                 # (optional) local PDFs for testing
└── notebooks/
    ├── single_pdf_rag.ipynb    # Exploratory notebook — single PDF
    ├── multi_pdf_rag.ipynb     # Exploratory notebook — multi PDF
    └── citations.ipynb         # Exploratory notebook — citation formatting
```

---

##  Configuration

Key parameters are defined at the top of [`rag_pipeline.py`](rag_pipeline.py):

| Parameter | Default | Description |
|-----------|---------|-------------|
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | HuggingFace embedding model |
| `GROQ_MODEL` | `llama-3.1-8b-instant` | Groq LLM |
| `CHUNK_SIZE` | `1000` | Characters per chunk |
| `CHUNK_OVERLAP` | `150` | Overlap between chunks |
| `RETRIEVER_K` | `4` | Top-k chunks retrieved per query |

---

## Tech Stack

| Layer | Library |
|---|---|
| UI | [Streamlit](https://streamlit.io/) |
| Orchestration | [LangChain](https://python.langchain.com/) |
| LLM | [Groq — Llama 3.1 8B Instant](https://groq.com/) |
| Embeddings | [HuggingFace — all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) |
| Vector store | [FAISS](https://github.com/facebookresearch/faiss) |
| PDF parsing | [pypdf](https://pypdf.readthedocs.io/) |

---

