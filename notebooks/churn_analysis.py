
from pathlib import Path
import pandas as pd

# 1. Locate the project directory
ROOT_DIR = Path(__file__).resolve().parent.parent

# 2. Dataset and output paths
DATA_PATH = ROOT_DIR / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
OUTPUT_DIR = ROOT_DIR / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_PATH = OUTPUT_DIR / "day1_eda_summary.txt"

# 3. Load dataset
df = pd.read_csv(DATA_PATH)

# 4. Basic information
print("\n========== DATASET OVERVIEW ==========")

print("Shape:", df.shape)
print("Number of rows:", df.shape[0])
print("Number of columns:", df.shape[1])
# 5. Display first five records
print("\n========== FIRST FIVE RECORDS ==========")
print(df.head())

# 6. Display column information
print("\n========== DATASET INFORMATION ==========")
df.info()

# 7. Statistical summary
print("\n========== STATISTICAL SUMMARY ==========")
# 10. Target variable distribution
print("\n========== CHURN DISTRIBUTION ==========")
print(df["Churn"].value_counts())

# 11. Unique values in categorical columns
print("\n========== UNIQUE VALUES ==========")

for column in df.columns:
    if df[column].dtype == "object":
            print(f"{column}: {df[column].nunique()} unique values")

# 12. Inspect TotalCharges
print("\n========== TOTAL CHARGES ==========")
print("Original dtype:", df["TotalCharges"].dtype)

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
    )

print("New dtype:", df["TotalCharges"].dtype)
print("Missing TotalCharges:", df["TotalCharges"].isnull().sum())

# 13. Save EDA summary to output folder
eda_summary_lines = [
    "========== DAY 1 EDA SUMMARY ==========",
    f"Shape: {df.shape}",
    f"Rows: {df.shape[0]}",
    f"Columns: {df.shape[1]}",
    f"Duplicate rows: {df.duplicated().sum()}",
    f"Missing TotalCharges after numeric conversion: {df['TotalCharges'].isnull().sum()}",
    "",
    "Churn Distribution:",
    df["Churn"].value_counts().to_string(),
    "",
    "Categorical Unique Value Counts:",
    *[
        f"- {column}: {df[column].nunique()} unique values"
        for column in df.columns
        if df[column].dtype == "object"
    ],
]
OUTPUT_PATH.write_text("\n".join(eda_summary_lines), encoding="utf-8")
print("EDA summary saved:", OUTPUT_PATH)

print("\nEDA COMPLETED SUCCESSFULLY!")