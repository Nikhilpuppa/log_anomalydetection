import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# --------------------------------
# PATHS
# --------------------------------
FAISS_INDEX_FILE = r"C:\Users\chand\OneDrive\Desktop\log_anomaly\retrieval\log_faiss.index"
DOCUMENTS_FILE = r"C:\Users\chand\OneDrive\Desktop\log_anomaly\knowledge_base\log_documents.txt"

# --------------------------------
# LOAD DOCUMENTS
# --------------------------------
with open(DOCUMENTS_FILE, "r", encoding="utf-8") as f:
    documents = [line.strip() for line in f if line.strip()]

print(f"Loaded {len(documents)} documents")

# --------------------------------
# LOAD FAISS INDEX
# --------------------------------
index = faiss.read_index(FAISS_INDEX_FILE)
print("FAISS index loaded")
print("Total vectors in index:", index.ntotal)

# --------------------------------
# LOAD EMBEDDING MODEL
# --------------------------------
model = SentenceTransformer("all-MiniLM-L6-v2")

# --------------------------------
# QUERY LOG (YOU CAN CHANGE THIS)
# --------------------------------
query_text = (
    "Service: su(pam_unix)[3154] "
    "Log message: user closed a session"
)

# --------------------------------
# CREATE QUERY EMBEDDING
# --------------------------------
query_embedding = model.encode([query_text], convert_to_numpy=True)

# Normalize for cosine similarity
faiss.normalize_L2(query_embedding)

# --------------------------------
# SEARCH FAISS
# --------------------------------
TOP_K = 5
scores, indices = index.search(query_embedding, TOP_K)

# --------------------------------
# DISPLAY RESULTS
# --------------------------------
print("\n===== RETRIEVAL RESULTS =====\n")

for rank, (idx, score) in enumerate(zip(indices[0], scores[0]), start=1):
    print(f"Rank {rank}")
    print(f"Similarity score: {score:.4f}")
    print(f"Document: {documents[idx]}")
    print("-" * 50)
