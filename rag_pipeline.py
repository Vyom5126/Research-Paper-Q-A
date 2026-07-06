
import os

os.environ["USE_TF"] = "0"
os.environ["TRANSFORMERS_NO_TF"] = "1"

from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_classic.chains import ConversationalRetrievalChain
from langchain_classic.memory import ConversationBufferMemory

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GROQ_MODEL = "llama-3.1-8b-instant" 
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
RETRIEVER_K = 4


def load_pdf(file, paper_title: str) -> list[Document]:
    #Load a single PDF into a list of per-page Documents tagged with metadata.
    reader = PdfReader(file)
    return [
        Document(
            page_content=page.extract_text() or "",
            metadata={"paper_title": paper_title, "page": i},
        )
        for i, page in enumerate(reader.pages)
    ]


def build_vectorstore(papers: list[tuple], progress_callback=None) -> FAISS:
    #Build a merged FAISS vector store from multiple papers.
    all_docs = []
    for file, paper_title in papers:
        docs = load_pdf(file, paper_title)
        all_docs.extend(docs)
        if progress_callback:
            progress_callback(f"Loaded '{paper_title}' ({len(docs)} pages)")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(all_docs)
    if progress_callback:
        progress_callback(f"Split into {len(chunks)} chunks total")

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vectorstore = FAISS.from_documents(chunks, embeddings)
    if progress_callback:
        progress_callback("Vector store built")

    return vectorstore


def build_qa_chain(vectorstore: FAISS, groq_api_key: str) -> ConversationalRetrievalChain:
    #Build a conversational retrieval chain with memory (Day 5), returning sources.
    llm = ChatGroq(model=GROQ_MODEL, temperature=0, api_key=groq_api_key)
    retriever = vectorstore.as_retriever(search_kwargs={"k": RETRIEVER_K})

    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="answer",
    )

    return ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        return_source_documents=True,
    )


def format_sources(source_documents, excerpt_len: int = 180) -> list[dict]:
    #Turn raw source_documents into deduped, human-readable citations
    seen = {}
    for doc in source_documents:
        title = doc.metadata.get("paper_title", "Unknown paper")
        page = doc.metadata.get("page", 0)
        key = (title, page)
        if key not in seen:
            excerpt = " ".join(doc.page_content.split())[:excerpt_len].strip()
            if len(doc.page_content) > excerpt_len:
                excerpt += "..."
            seen[key] = excerpt

    citations = []
    for (title, page), excerpt in sorted(seen.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        citations.append({
            "paper_title": title,
            "page": page + 1,  
            "excerpt": excerpt,
        })
    return citations
