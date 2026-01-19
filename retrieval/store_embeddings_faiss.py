import faiss
import numpy as np

# -----------------------------
# INPUT / OUTPUT PATHS
# -----------------------------
EMBEDDINGS_FILE = r"C:\Users\chand\OneDrive\Desktop\log_anomaly\knowledge_base\log_embeddings.npy"
FAISS_INDEX_FILE = r"C:\Users\chand\OneDrive\Desktop\log_anomaly\retrieval\log_faiss.index"


# -----------------------------
# LOAD EMBEDDINGS
# -----------------------------
embeddings = np.load(EMBEDDINGS_FILE)


print("Loaded embeddings with shape:", embeddings.shape)

# -----------------------------
# FAISS INDEX CREATION
# -----------------------------
dimension = embeddings.shape[1]

# Use cosine similarity → normalize vectors
faiss.normalize_L2(embeddings)

# IndexFlatIP = Inner Product (used for cosine similarity)
index = faiss.IndexFlatIP(dimension)

# Add vectors to index
index.add(embeddings)

print("Total vectors stored in FAISS index:", index.ntotal)

# -----------------------------
# SAVE FAISS INDEX
# -----------------------------
faiss.write_index(index, FAISS_INDEX_FILE)

print(f"✅ FAISS index saved to {FAISS_INDEX_FILE}")
