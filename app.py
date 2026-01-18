import os
import pdfplumber
import numpy as np
import faiss
import ollama
from sentence_transformers import SentenceTransformer

# -----------------------------
# Step 1: Load embedding model
# -----------------------------
model = SentenceTransformer("all-MiniLM-L6-v2")

# -----------------------------
# Step 2: Read CV PDFs
# -----------------------------
cv_texts = []
cv_names = []

for file in os.listdir("CVs"):
    if file.endswith(".pdf"):
        with pdfplumber.open(os.path.join("CVs", file)) as pdf:
            text = ""
            for page in pdf.pages:
                text += page.extract_text() or ""
        cv_texts.append(text)
        cv_names.append(file)

# -----------------------------
# Step 3: Read JD PDF
# -----------------------------
with pdfplumber.open(os.path.join("JD", "JD-data Science.pdf")) as pdf:
    jd_text = ""
    for page in pdf.pages:
        jd_text += page.extract_text() or ""

# -----------------------------
# Step 4: Create embeddings (Encoder)
# -----------------------------
cv_vectors = model.encode(cv_texts)
jd_vector = model.encode([jd_text])

# -----------------------------
# Step 5: Store in FAISS and get Top-K
# -----------------------------
dim = cv_vectors.shape[1]
index = faiss.IndexFlatL2(dim)
index.add(np.array(cv_vectors))

TOP_K = 5
D, I = index.search(np.array(jd_vector), TOP_K)

top_cv_texts = [cv_texts[i] for i in I[0]]
top_cv_names = [cv_names[i] for i in I[0]]

print("\nTop CVs from FAISS:")
for i, name in enumerate(top_cv_names):
    print(f"{i+1}. {name}")

# -----------------------------
# Step 6: Re-rank with LLaMA (Explain Only, No Reorder)
# -----------------------------
def rerank_with_llama(jd, resumes, names):
    prompt = f"""
You are an HR expert. The resumes are already ranked by relevance using semantic search.

Job Description:
{jd}

Resumes (in ranked order, do NOT change the order):
"""

    for i, resume in enumerate(resumes):
        prompt += f"\nRank {i+1} Resume ({names[i]}):\n{resume[:1500]}\n"

    prompt += "\nExplain why each resume has this rank. Do not change the order."

    response = ollama.chat(
        model="llama3",
        messages=[{"role": "user", "content": prompt}]
    )

    return response["message"]["content"]

final_result = rerank_with_llama(jd_text, top_cv_texts, top_cv_names)

print("\nLLaMA Final Ranking & Reasoning:\n")
print(final_result)
