import streamlit as st
from modules.loader import load_pdfs_from_folder
from modules.text_splitter import split_text
from modules.embeddings_store import build_faiss_index
from modules.qa_chain import load_models, load_vectorstore, ask_question
from modules.utils import load_config
import os, shutil

# Load config
config = load_config()

st.title("📘 ProjectInsight-RAG (Local Flan-T5 RAG)")
st.write("Upload PDFs, ask questions, and get locally generated answers — no API keys!")

UPLOAD_DIR = "data/uploads"
VECTOR_DIR = config["vector_store_path"]
os.makedirs(UPLOAD_DIR, exist_ok=True)

# File uploader
uploaded_files = st.file_uploader("Upload PDF(s)", type=["pdf"], accept_multiple_files=True)

if uploaded_files:
    for f in uploaded_files:
        file_path = os.path.join(UPLOAD_DIR, f.name)
        with open(file_path, "wb") as out:
            out.write(f.read())
    st.success("✅ Files uploaded successfully!")

if st.button("Build Knowledge Base"):
    st.write("🔍 Processing PDFs...")
    pdf_texts = load_pdfs_from_folder(UPLOAD_DIR)

    st.write("✂ Splitting text into chunks...")
    docs = {file: split_text(text, config["chunk_size"], config["chunk_overlap"]) for file, text in pdf_texts.items()}

    st.write("🧠 Building FAISS index...")
    build_faiss_index(docs, config["embedding_model"], VECTOR_DIR)
    st.success("✅ Knowledge base built successfully!")

st.divider()

query = st.text_input("Ask a question about your uploaded PDFs:")

if query:
    st.write("💡 Thinking...")
    embedder, tokenizer, model = load_models(config["embedding_model"], config["generation_model"])
    index, metadata = load_vectorstore(VECTOR_DIR)
    answer = ask_question(query, embedder, tokenizer, model, index, metadata)
    st.success(f"*Answer:* {answer}")