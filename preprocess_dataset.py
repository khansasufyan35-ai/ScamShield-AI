import pandas as pd
import numpy as np
from scipy.io import arff
import os

# Project dataset path
file_path = "data/phishing+websites/Training Dataset.arff"

# Load ARFF dataset
data, metadata = arff.loadarff(file_path)

df = pd.DataFrame(data)

# Convert byte values into normal strings
for col in df.columns:
    df[col] = df[col].apply(
        lambda x: x.decode("utf-8")
        if isinstance(x, bytes) else x
    )

print("\n========== DATA PREPROCESSING ==========")

# Original dataset information
print("\nOriginal Shape:", df.shape)

# Convert all columns into numeric format
for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum().sum())

# Remove duplicate records
before = len(df)

df = df.drop_duplicates().copy()

after = len(df)

print("\nDuplicate Rows Removed:", before - after)

# Check missing values after conversion
print("\nMissing Values After Conversion:")
print(df.isnull().sum().sum())

# Remove invalid rows if any
df = df.dropna().copy()

# Check class distribution
print("\nClass Distribution:")
print(df["Result"].value_counts())

# Separate features and target
X = df.drop("Result", axis=1)
y = df["Result"]

print("\nFeature Shape:", X.shape)
print("Target Shape:", y.shape)

# Save cleaned dataset
os.makedirs("data/processed", exist_ok=True)

df.to_csv(
    "data/processed/cleaned_phishing_dataset.csv",
    index=False
)

print("\nCleaned Dataset Shape:", df.shape)

print("\nCleaned Dataset Saved Successfully!")

print("\n========== PREPROCESSING COMPLETED ==========")