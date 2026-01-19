import re
import pandas as pd

# -----------------------------
# 1. INPUT LOG FILE
# -----------------------------
LOG_FILE = "C:\\Users\\chand\\OneDrive\\Desktop\\log_anomaly\\dataset\\Linux.log"

OUTPUT_FILE = "parsed_linux_logs.csv"

# -----------------------------
# 2. REGEX FOR LINUX LOG FORMAT
# -----------------------------
log_pattern = re.compile(
    r'^(?P<month>\w+)\s+'
    r'(?P<day>\d+)\s+'
    r'(?P<time>[\d:]+)\s+'
    r'(?P<host>\S+)\s+'
    r'(?P<service>[^:]+):\s+'
    r'(?P<message>.+)$'
)

# -----------------------------
# 3. NORMALIZATION FUNCTION
# -----------------------------
def normalize_message(message):
    message = re.sub(r'\b\d+\.\d+\.\d+\.\d+\b', '<IP>', message)   # IP addresses
    message = re.sub(r'\b\d+\b', '<*>', message)                  # Numbers
    message = re.sub(r'0x[0-9a-fA-F]+', '<HEX>', message)          # Hex values
    return message

# -----------------------------
# 4. PARSE LOG FILE
# -----------------------------
parsed_logs = []

with open(LOG_FILE, "r", encoding="utf-8", errors="ignore") as file:
    for line in file:
        line = line.strip()
        match = log_pattern.match(line)

        if match:
            data = match.groupdict()
            data["normalized_message"] = normalize_message(data["message"])
            parsed_logs.append(data)

# -----------------------------
# 5. CREATE DATAFRAME
# -----------------------------
df = pd.DataFrame(parsed_logs)

# -----------------------------
# 6. EXTRACT LOG TEMPLATES
# -----------------------------
template_counts = (
    df["normalized_message"]
    .value_counts()
    .reset_index()
    .rename(columns={
        "index": "log_template",
        "normalized_message": "frequency"
    })
)

# -----------------------------
# 7. SAVE OUTPUT
# -----------------------------
df.to_csv(OUTPUT_FILE, index=False)
template_counts.to_csv("log_templates.csv", index=False)

# -----------------------------
# 8. BASIC STATS (PRINT)
# -----------------------------
print("Parsing completed successfully!\n")
print("Total parsed log lines:", len(df))
print("\nTop 5 log templates:")
print(template_counts.head())
