import streamlit as st
import os
from PyPDF2 import PdfReader
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain.llms import Ollama
from langchain.chains.question_answering import load_qa_chain

# -----------------------------
# Function to extract text from PDF
# -----------------------------
def extract_text_from_pdf(pdf_path):
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        try:
            page_text = page.extract_text()
            if page_text and isinstance(page_text, str):
                text += page_text + "\n"
        except Exception as e:
            print(f"⚠️ Could not extract text from page: {e}")
    return text.strip()

# -----------------------------
# Function to create FAISS vector store
# -----------------------------
def create_faiss_vector_store(text, path="faiss_index"):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_text(text)

    # Ensure all are clean strings and remove empties
    chunks = [str(chunk).strip() for chunk in chunks if isinstance(chunk, str) and chunk.strip()]

    if not chunks:
        raise ValueError("❌ No valid text extracted from the uploaded PDFs!")

    st.write(f"✅ Total chunks created: {len(chunks)}")  # Debug info
    st.write(f"📖 Sample chunks: {chunks[:2]}")          # Show sample chunks

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_store = FAISS.from_texts(chunks, embedding=embeddings)
    vector_store.save_local(path)

# -----------------------------
# Load FAISS vector store
# -----------------------------
def load_faiss_vector_store(path="faiss_index"):
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_store = FAISS.load_local(path, embeddings, allow_dangerous_deserialization=True)
    return vector_store

# -----------------------------
# Build QA Chain
# -----------------------------
def build_qa_chain(vector_store_path="faiss_index"):
    vector_store = load_faiss_vector_store(vector_store_path)
    retriever = vector_store.as_retriever()
    llm = Ollama(model="llama2:7b")
    qa_chain = load_qa_chain(llm, chain_type="stuff")
    qa_chain = RetrievalQA(retriever=retriever, combine_documents_chain=qa_chain)
    return qa_chain

# -----------------------------
# Streamlit App
# -----------------------------
st.title("📚 RAG Chatbot with FAISS and Llama2:7b")
st.write("Upload up to 50 PDF files and ask questions based on their combined content.")

# Allow multiple file uploads (up to 50)
uploaded_files = st.file_uploader("Upload PDF files", type="pdf", accept_multiple_files=True)

if uploaded_files:
    os.makedirs("uploaded", exist_ok=True)
    all_text = ""

    # Limit to 50 files max
    for uploaded_file in uploaded_files[:50]:
        pdf_path = f"uploaded/{uploaded_file.name}"
        with open(pdf_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        # Extract text from each PDF
        text = extract_text_from_pdf(pdf_path)
        if text.strip():
            all_text += text + "\n"  # keep separation between PDFs
        else:
            st.warning(f"⚠️ No readable text found in {uploaded_file.name}")

    if all_text.strip():
        st.info("Creating FAISS vector store from uploaded PDFs...")
        create_faiss_vector_store(all_text)

        st.info("Initializing chatbot...")
        qa_chain = build_qa_chain()
        st.success("✅ Chatbot is ready!")

        # Question input
        question = st.text_input("Ask a question about the uploaded PDFs:")
        if question:
            st.info("Querying the documents...")
            answer = qa_chain.run(question)
            st.success(f"Answer: {answer}")
    else:
        st.error("❌ No text could be extracted from the uploaded PDFs. Please try different files.")
