import os

import streamlit as st
from dotenv import load_dotenv

from rag_pipeline import build_vectorstore, build_qa_chain, format_sources

load_dotenv()

st.set_page_config(page_title="Paper Q&A", page_icon="📄", layout="wide")
st.title("📄 Research Paper Q&A")
st.caption("Upload one or more PDFs, ask questions, and get answers with page-level citations.")

if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None
if "messages" not in st.session_state:
    st.session_state.messages = []  

# Sidebar: API key + PDF upload
with st.sidebar:
    st.header("Setup")

    groq_api_key = st.text_input(
        "Groq API key",
        value=os.getenv("GROQ_API_KEY", ""),
        type="password",
        help="Get a free key at https://console.groq.com/keys",
    )

    uploaded_files = st.file_uploader(
        "Upload PDF papers",
        type="pdf",
        accept_multiple_files=True,
    )

    if st.button("Build index", type="primary", disabled=not (uploaded_files and groq_api_key)):
        status_box = st.empty()

        def progress(msg: str):
            status_box.info(msg)

        # Use each file's name (without extension) as its paper title.
        papers = [(f, f.name.rsplit(".", 1)[0]) for f in uploaded_files]

        with st.spinner("Building vector store... this can take a minute on first run."):
            vectorstore = build_vectorstore(papers, progress_callback=progress)
            st.session_state.qa_chain = build_qa_chain(vectorstore, groq_api_key)
            st.session_state.messages = []  # fresh chat for a fresh index

        status_box.success(f"Ready! Indexed {len(papers)} paper(s).")

    if st.session_state.qa_chain and st.button("Clear conversation"):
        st.session_state.messages = []
        st.session_state.qa_chain.memory.clear()
        st.rerun()

# Main chat area
if not st.session_state.qa_chain:
    st.info("Upload PDFs and click **Build index** in the sidebar to get started.")
else:
    # Replay chat history on every rerun 
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                with st.expander("Sources"):
                    for citation in message["sources"]:
                        st.markdown(
                            f"**{citation['paper_title']}**, page {citation['page']}  \n"
                            f"> {citation['excerpt']}"
                        )

    question = st.chat_input("Ask a question about your papers...")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                # ConversationalRetrievalChain 
                result = st.session_state.qa_chain.invoke({"question": question})
                answer = result["answer"]
                citations = format_sources(result["source_documents"])

            st.markdown(answer)
            if citations:
                with st.expander("Sources"):
                    for citation in citations:
                        st.markdown(
                            f"**{citation['paper_title']}**, page {citation['page']}  \n"
                            f"> {citation['excerpt']}"
                        )

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "sources": citations,
        })
