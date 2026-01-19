import pandas as pd
import matplotlib.pyplot as plt

# --------------------------------
# 1. LOAD PARSED LOGS
# --------------------------------
INPUT_FILE = r"C:\Users\chand\OneDrive\Desktop\log_anomaly\preprocessing\parsed_linux_logs.csv"
OUTPUT_FILE = "linux_logs_with_anomalies.csv"

df = pd.read_csv(INPUT_FILE)

# --------------------------------
# 2. RULE-BASED ANOMALY DETECTION
# --------------------------------
error_keywords = [
    "error", "fail", "failure", "denied",
    "panic", "crash", "critical", "timeout",
    "segfault", "killed"
]

def rule_based_anomaly(message):
    message = str(message).lower()
    return any(keyword in message for keyword in error_keywords)

df["rule_anomaly"] = df["normalized_message"].apply(rule_based_anomaly)

# --------------------------------
# 3. FREQUENCY-BASED ANOMALY DETECTION
# --------------------------------
template_counts = df["normalized_message"].value_counts()

# Threshold: templates occurring less than N times
RARE_THRESHOLD = 5
rare_templates = template_counts[template_counts < RARE_THRESHOLD].index

df["rare_template_anomaly"] = df["normalized_message"].isin(rare_templates)

# --------------------------------
# 4. FINAL ANOMALY FLAG
# --------------------------------
df["final_anomaly"] = df["rule_anomaly"] | df["rare_template_anomaly"]

# --------------------------------
# 5. SAVE RESULTS
# --------------------------------
df.to_csv(OUTPUT_FILE, index=False)

# --------------------------------
# 6. PRINT STATISTICS
# --------------------------------
total_logs = len(df)
anomalies = df["final_anomaly"].sum()
normal_logs = total_logs - anomalies

print("===== ANOMALY DETECTION SUMMARY =====")
print(f"Total log entries      : {total_logs}")
print(f"Anomalous log entries  : {anomalies}")
print(f"Normal log entries     : {normal_logs}")
print("====================================")

# --------------------------------
# 7. OPTIONAL: VISUALIZATION
# --------------------------------
plt.figure(figsize=(6,4))
df["final_anomaly"].value_counts().plot(kind="bar")
plt.xticks([0,1], ["Normal", "Anomalous"], rotation=0)
plt.title("Normal vs Anomalous Linux Logs")
plt.ylabel("Count")
plt.tight_layout()
plt.show()
