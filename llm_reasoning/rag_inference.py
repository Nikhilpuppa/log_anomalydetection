import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import google.generativeai as genai
import os

# ============================================================
# CONFIGURE GOOGLE GEMINI
# ============================================================
genai.configure(api_key=os.environ.get("GOOGLE_API_KEY"))

llm = genai.GenerativeModel("models/gemini-flash-lite-latest")


# ============================================================
# PATHS
# ============================================================
FAISS_INDEX_FILE = r"C:\Users\chand\OneDrive\Desktop\log_anomaly\retrieval\log_faiss.index"
DOCUMENTS_FILE = r"C:\Users\chand\OneDrive\Desktop\log_anomaly\knowledge_base\log_documents.txt"
PROMPT_FILE = r"C:\Users\chand\OneDrive\Desktop\log_anomaly\llm_reasoning\prompt_template.txt"

# ============================================================
# LOAD LOG DOCUMENTS
# ============================================================
with open(DOCUMENTS_FILE, "r", encoding="utf-8") as f:
    documents = [line.strip() for line in f if line.strip()]

print(f"[INFO] Loaded {len(documents)} log documents")

# ============================================================
# LOAD FAISS INDEX
# ============================================================
index = faiss.read_index(FAISS_INDEX_FILE)
print(f"[INFO] FAISS index loaded with {index.ntotal} vectors")

# ============================================================
# LOAD EMBEDDING MODEL
# ============================================================
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

# ============================================================
# LOAD PROMPT TEMPLATE
# ============================================================
with open(PROMPT_FILE, "r", encoding="utf-8") as f:
    prompt_template = f.read()

# ============================================================
# QUERY LOG (CHANGE THIS TO TEST)
# ============================================================
query_log = (
    "Service: su(pam_unix)[3154] "
    "Log message: user closed a session"
)

print("\n[QUERY LOG]")
print(query_log)

# ============================================================
# CREATE QUERY EMBEDDING
# ============================================================
query_embedding = embed_model.encode([query_log], convert_to_numpy=True)
faiss.normalize_L2(query_embedding)

# ============================================================
# RETRIEVE TOP-K SIMILAR LOGS
# ============================================================
TOP_K = 5
scores, indices = index.search(query_embedding, TOP_K)

retrieved_logs = []
for idx, score in zip(indices[0], scores[0]):
    retrieved_logs.append(f"(score={score:.3f}) {documents[idx]}")

retrieved_text = "\n".join(
    [f"{i+1}. {log}" for i, log in enumerate(retrieved_logs)]
)

# ============================================================
# BUILD FINAL PROMPT
# ============================================================
final_prompt = prompt_template.format(
    QUERY_LOG=query_log,
    RETRIEVED_LOGS=retrieved_text
)

# ============================================================
# CALL GEMINI LLM
# ============================================================
response = llm.generate_content(
    final_prompt,
    generation_config={
        "temperature": 0.2,
        "max_output_tokens": 200
    }
)

# ============================================================
# OUTPUT
# ============================================================
print("\n===== RETRIEVED LOG CONTEXT =====\n")
print(retrieved_text)

print("\n===== LLM RESPONSE =====\n")
print(response.text)
