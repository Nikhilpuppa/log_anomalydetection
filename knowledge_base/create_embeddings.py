from sentence_transformers import SentenceTransformer
import numpy as np

# -----------------------------
# INPUT / OUTPUT PATHS
# -----------------------------
INPUT_TXT = "log_documents.txt"
OUTPUT_EMB = "log_embeddings.npy"

# -----------------------------
# LOAD DOCUMENTS
# -----------------------------
with open(INPUT_TXT, "r", encoding="utf-8") as f:
    documents = [line.strip() for line in f if line.strip()]

print(f"Loaded {len(documents)} documents")

# -----------------------------
# LOAD EMBEDDING MODEL
# -----------------------------
model = SentenceTransformer("all-MiniLM-L6-v2")

# -----------------------------
# CREATE EMBEDDINGS
# -----------------------------
embeddings = model.encode(
    documents,
    show_progress_bar=True,
    convert_to_numpy=True
)

# -----------------------------
# SAVE EMBEDDINGS
# -----------------------------
np.save(OUTPUT_EMB, embeddings)

print(f"✅ Embeddings created with shape {embeddings.shape}")
print(f"✅ Saved embeddings to {OUTPUT_EMB}")
