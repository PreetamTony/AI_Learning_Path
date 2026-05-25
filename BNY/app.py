import os
from pathlib import Path
from dotenv import load_dotenv
import streamlit as st
import fitz
import pytesseract
import cv2
import re
import json
import hashlib
import sqlite3
import requests
import numpy as np
from PIL import Image
from sentence_transformers import SentenceTransformer

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
API_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

@st.cache_resource(show_spinner="Loading embedding model…")
def load_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")


def init_db():
    conn = sqlite3.connect("documents.db")
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS invoices (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            file_hash TEXT UNIQUE,
            date TEXT,
            amount TEXT,
            organization TEXT,
            summary TEXT
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS loans (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            file_hash TEXT UNIQUE,
            applicant_name TEXT,
            loan_amount TEXT,
            loan_reason TEXT,
            summary TEXT
        )
    """)
    conn.commit()
    conn.close()

def generate_file_hash(text):
    return hashlib.sha256(text.encode()).hexdigest()



def extract_text_from_pdf(pdf_path):
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text("text") + "\n"
    return text.strip()

def extract_text_from_scanned_pdf(pdf_path):
    doc = fitz.open(pdf_path)
    full_text = ""
    for page_num in range(len(doc)):
        pix = doc[page_num].get_pixmap()
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        img = img.convert("L")
        text = pytesseract.image_to_string(img)
        full_text += text + "\n"
    return full_text.strip()



def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list:
    """Split text into overlapping fixed-size character chunks."""
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def build_rag_index(text: str):
    """
    Embed all chunks with sentence-transformers.
    Returns (embeddings_matrix [float32], chunks_list).
    No external vector DB needed — retrieval uses cosine similarity in numpy.
    """
    embedder = load_embedder()
    chunks = chunk_text(text)
    embeddings = embedder.encode(chunks, convert_to_numpy=True, show_progress_bar=False)
    
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1e-9, norms)   # avoid div-by-zero
    embeddings = (embeddings / norms).astype("float32")
    return embeddings, chunks


def retrieve_chunks(query: str, embeddings: np.ndarray, chunks: list, top_k: int = 3) -> str:
    """
    Embed query, compute cosine similarity against all chunk embeddings,
    and return the top-k most relevant chunks as a single context string.
    """
    embedder = load_embedder()
    q_vec = embedder.encode([query], convert_to_numpy=True).astype("float32")
    q_norm = np.linalg.norm(q_vec)
    if q_norm > 0:
        q_vec = q_vec / q_norm

    
    scores = embeddings.dot(q_vec[0])          
    top_indices = np.argsort(scores)[::-1][:top_k]

    retrieved = [chunks[i] for i in top_indices if i < len(chunks)]
    return "\n\n---\n\n".join(retrieved)


def rag_answer(query: str, embeddings: np.ndarray, chunks: list) -> str:
    """
    Full RAG: retrieve relevant chunks → send only those to Groq.
    """
    context = retrieve_chunks(query, embeddings, chunks)

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }
    messages = [
        {
            "role": "system",
            "content": (
                "You are a document assistant. Answer the user's question "
                "using ONLY the document excerpts provided below. "
                "If the answer is not in the excerpts, say so.\n\n"
                f"Document excerpts:\n{context}"
            ),
        },
        {"role": "user", "content": query},
    ]
    data = {
        "model": GROQ_MODEL,
        "messages": messages,
        "temperature": 0.3,
        "max_tokens": 600,
    }

    resp = requests.post(API_URL, headers=headers, json=data)
    if resp.status_code == 200:
        return resp.json().get("choices", [{}])[0].get("message", {}).get("content", "No answer generated.")
    else:
        return f"Error: {resp.status_code}, {resp.text}"



def extract_invoice_details(text):
    details = {}
    date_pattern = r'\b(?:\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|\d{4}-\d{2}-\d{2})\b'
    details["Dates"] = re.findall(date_pattern, text) or "Not found"

    money_pattern = r'₹?\$?\d{1,3}(?:,?\d{3})*(?:\.\d{2})?'
    details["Amount"] = re.findall(money_pattern, text) or "Not found"

    org_pattern = r'\b(?:[A-Z][a-zA-Z0-9&., ]* (?:Bank|Ltd|Corp|Company|LLC|Inc|Finance|Credit|Services))\b'
    details["Organizations"] = list(set(re.findall(org_pattern, text))) or "Not found"

    return details

def extract_loan_details(text):
    details = {}
    name_pattern = r'^[A-Z][a-z]+\s[A-Z][a-z]+'
    name_match = re.search(name_pattern, text)
    details["Applicant Name"] = name_match.group() if name_match else "Not found"

    money_pattern = r'₹?\$?\d{1,3}(?:,?\d{3})*(?:\.\d{2})?'
    details["Loan Amount"] = re.findall(money_pattern, text) or "Not found"

    reason_keywords = ["home", "education", "business", "medical", "vehicle", "personal"]
    for word in reason_keywords:
        if word in text.lower():
            details["Loan Reason"] = word.capitalize()
            break
    else:
        details["Loan Reason"] = "Not found"

    return details



def summarize_text(text, prompt_type):
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }
    if prompt_type == "invoice":
        prompt = f"Summarize this invoice, highlighting key details:\n\n{text}"
    else:
        prompt = f"Summarize this loan application, explaining the reason and key details:\n\n{text}"

    data = {
        "model": GROQ_MODEL,
        "messages": [
            {"role": "system", "content": "You are an AI summarizing documents."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.7,
        "max_tokens": 500,
    }
    response = requests.post(API_URL, headers=headers, json=data)
    if response.status_code == 200:
        return response.json().get("choices", [{}])[0].get("message", {}).get("content", "No summary generated.")
    else:
        return f"Error: {response.status_code}, {response.text}"



def store_invoice(file_hash, details, summary):
    conn = sqlite3.connect("documents.db")
    c = conn.cursor()
    try:
        c.execute(
            "INSERT INTO invoices (file_hash, date, amount, organization, summary) VALUES (?, ?, ?, ?, ?)",
            (file_hash, str(details["Dates"]), str(details["Amount"]), str(details["Organizations"]), summary),
        )
        conn.commit()
        st.success("✅ Invoice saved to database!")
    except sqlite3.IntegrityError:
        st.warning("⚠ Duplicate invoice detected! Not saving to database.")
    conn.close()

def store_loan(file_hash, details, summary):
    conn = sqlite3.connect("documents.db")
    c = conn.cursor()
    try:
        c.execute(
            "INSERT INTO loans (file_hash, applicant_name, loan_amount, loan_reason, summary) VALUES (?, ?, ?, ?, ?)",
            (file_hash, details["Applicant Name"], str(details["Loan Amount"]), details["Loan Reason"], summary),
        )
        conn.commit()
        st.success("✅ Loan application saved to database!")
    except sqlite3.IntegrityError:
        st.warning("⚠ Duplicate loan detected! Not saving to database.")
    conn.close()



st.sidebar.title("Document Summarization 📄")
option = st.sidebar.radio("Choose Document Type:", ["Invoice Summarization", "Loan Application Summarization"])
st.title(option)

st.sidebar.markdown("""
### 📌 About This App  
This tool extracts and summarizes key details from **invoices** and **loan applications** using **AI-powered text extraction** and **RAG-based Q&A**.  

✅ Supports **scanned & digital PDFs**  
✅ Uses **OCR for text extraction**  
✅ Stores **document data in a database**  
✅ Powered by **Groq AI for summarization**  
✅ **RAG chatbot** — answers grounded in document chunks  

🔍 **Select a document type** to get started!
""")

init_db()

uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])
summary = ""

if uploaded_file:
    file_path = "uploaded_file.pdf"
    with open(file_path, "wb") as f:
        f.write(uploaded_file.read())

    st.info("🔍 Extracting text…")
    text = extract_text_from_pdf(file_path) or extract_text_from_scanned_pdf(file_path)

    if text:
        st.success("✅ Text extracted successfully!")
        st.text_area("Extracted Text:", text, height=250)

        file_hash = generate_file_hash(text)
        if st.session_state.get("rag_hash") != file_hash:
            with st.spinner("🔧 Building RAG index…"):
                rag_embeddings, rag_chunks = build_rag_index(text)
            st.session_state["rag_embeddings"] = rag_embeddings
            st.session_state["rag_chunks"] = rag_chunks
            st.session_state["rag_hash"] = file_hash
            st.success(f"✅ RAG index built — {len(rag_chunks)} chunks indexed.")

        if option == "Invoice Summarization":
            details = extract_invoice_details(text)
            summary = summarize_text(text, "invoice")
            store_invoice(file_hash, details, summary)
        else:
            details = extract_loan_details(text)
            summary = summarize_text(text, "loan")
            store_loan(file_hash, details, summary)

        st.subheader("📋 Summary")
        st.write(summary)

        st.session_state["summary"] = summary


if st.session_state.get("rag_embeddings") is not None:
    st.subheader("💬 Ask the Document (RAG)")
    st.caption("Answers are grounded in the most relevant excerpts retrieved from the document — not the full text.")

    user_input = st.chat_input("Ask a question about the document…")
    if user_input:
        with st.spinner("🔍 Retrieving relevant chunks and generating answer…"):
            answer = rag_answer(
                user_input,
                st.session_state["rag_embeddings"],
                st.session_state["rag_chunks"],
            )
        st.chat_message("user").write(user_input)
        st.chat_message("assistant").write(answer)