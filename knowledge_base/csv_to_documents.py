import pandas as pd

# -----------------------------
# INPUT / OUTPUT PATHS
# -----------------------------
INPUT_CSV = r"C:\Users\chand\OneDrive\Desktop\log_anomaly\preprocessing\linux_logs_with_anomalies.csv"
OUTPUT_TXT = "log_documents.txt"

# -----------------------------
# LOAD CSV
# -----------------------------
df = pd.read_csv(INPUT_CSV)

documents = []

# -----------------------------
# CREATE TEXT DOCUMENTS
# -----------------------------
for _, row in df.iterrows():
    label = "Anomalous" if row["final_anomaly"] else "Normal"

    doc = (
        f"Service: {row['service']}\n"
        f"Log message: {row['normalized_message']}\n"
        f"Anomaly label: {label}"
    )

    documents.append(doc)

# -----------------------------
# SAVE DOCUMENTS
# -----------------------------
with open(OUTPUT_TXT, "w", encoding="utf-8") as f:
    for doc in documents:
        f.write(doc.replace("\n", " ") + "\n")

print(f"✅ Created {len(documents)} documents and saved to {OUTPUT_TXT}")
