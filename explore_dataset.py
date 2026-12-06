
import pandas as pd
from scipy.io import arff

# Load original ARFF dataset
file_path = "data/phishing+websites/Training Dataset.arff"

data, metadata = arff.loadarff(file_path)

# Convert into Pandas DataFrame
df = pd.DataFrame(data)

# Decode byte values
for column in df.select_dtypes(include=["object"]).columns:
    df[column] = df[column].apply(
        lambda x: x.decode("utf-8") if isinstance(x, bytes) else x
    )

# Dataset information
print("\n========== DATASET INFORMATION ==========")

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nFirst 5 Rows:")
print(df.head())

print("\nData Types:")
print(df.dtypes)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())

print("\nDataset Loaded Successfully!")
# Additional Dataset Analysis

print("\n========== DATASET VERIFICATION ==========")

# Dataset dimensions
print("\nTotal Rows and Columns:")
print(df.shape)

# Target column distribution
print("\nPhishing vs Legitimate Distribution:")
print(df["Result"].value_counts())

# Target percentages
print("\nClass Percentages:")
print(df["Result"].value_counts(normalize=True) * 100)

# Duplicate investigation
print("\nDuplicate Rows:")
print(df.duplicated().sum())

# Show first duplicate records
print("\nDuplicate Records Sample:")
print(df[df.duplicated()].head())

print("\nVerification Completed!")