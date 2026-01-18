import streamlit as st
import pdfplumber
import numpy as np
import faiss
import ollama
from sentence_transformers import SentenceTransformer
import tempfile
import os

st.set_page_config(page_title="AI Resume Ranker", layout="wide")

st.title("🤖 AI Resume Screening & Ranking System")
st.write("Upload Job Description and multiple CVs to get ranked candidates using Transformers + FAISS + LLaMA")

# Load model once
@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_model()

# Upload files
jd_file = st.file_uploader("Upload Job Description (PDF)", type=["pdf"])
cv_files = st.file_uploader("Upload CVs (Multiple PDFs)", type=["pdf"], accept_multiple_files=True)

TOP_K = st.slider("How many top candidates?", 1, 10, 5)

def read_pdf(file):
    text = ""
    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            text += page.extract_text() or ""
    return text

if st.button("🔍 Analyze & Rank"):
    if jd_file and cv_files:
        with st.spinner("Reading documents..."):
            jd_text = read_pdf(jd_file)

            cv_texts = []
            cv_names = []
            for cv in cv_files:
                cv_texts.append(read_pdf(cv))
                cv_names.append(cv.name)

        with st.spinner("Creating embeddings (Transformer Encoder)..."):
            cv_vectors = model.encode(cv_texts)
            jd_vector = model.encode([jd_text])

        with st.spinner("Searching with FAISS (Vector DB)..."):
            dim = cv_vectors.shape[1]
            index = faiss.IndexFlatL2(dim)
            index.add(np.array(cv_vectors))

            D, I = index.search(np.array(jd_vector), TOP_K)

            top_cv_texts = [cv_texts[i] for i in I[0]]
            top_cv_names = [cv_names[i] for i in I[0]]

        st.subheader("📊 Top Candidates (FAISS Ranking with Distance Score)")
        for i, idx in enumerate(I[0]):
            st.write(
                f"**Rank {i+1}:** {cv_names[idx]}  |  "
                f"**Distance Score:** {D[0][i]:.4f}"
            )
            
        with st.spinner("Re-ranking & Explaining using LLaMA (Reasoning Engine)..."):
            prompt = f"""
You are an HR expert. The resumes are already ranked by semantic similarity.

Job Description:
{jd_text}

Resumes (in ranked order, do NOT change the order):
"""
            
            for i, resume in enumerate(top_cv_texts):
                prompt += f"\nRank {i+1} Resume ({top_cv_names[i]}):\n{resume[:1500]}\n"

            prompt += "\nExplain why each resume has this rank. Do not change the order."

            response = ollama.chat(
                model="llama3",
                messages=[{"role": "user", "content": prompt}]
            )

            explanation = response["message"]["content"]
            print(explanation)
        st.subheader("🧠 LLaMA Reasoning & Explanation")
        st.markdown(explanation)

    else:
        st.warning("Please upload both Job Description and at least one CV.")
