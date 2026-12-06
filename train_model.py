# ==========================================
#       SCAMSHIELD AI MODEL TRAINING
# ==========================================

import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

print("\n==========================================")
print("       SCAMSHIELD AI MODEL TRAINING")
print("==========================================")

# Step 1: Automatically locate dataset

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = "cleaned_phishing_dataset.csv"

matches = list(BASE_DIR.rglob(DATA_FILE))

if not matches:
    raise FileNotFoundError(
        "Dataset not found! Please check cleaned_phishing_dataset.csv"
    )

DATA_PATH = matches[0]

print("\nDataset Found:", DATA_PATH)

# Step 2: Load dataset

df = pd.read_csv(DATA_PATH)

print("\nDataset Loaded Successfully!")
print("Dataset Shape:", df.shape)

# Step 3: Separate features and target

X = df.drop("Result", axis=1)
y = df["Result"]

# Step 4: Convert data into numeric format

X = X.apply(pd.to_numeric, errors="coerce")
y = pd.to_numeric(y, errors="coerce")

# Remove invalid rows if any

valid_rows = X.notna().all(axis=1) & y.notna()

X = X.loc[valid_rows]
y = y.loc[valid_rows]

# Step 5: Train Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))

# Step 6: Create AI Model

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    max_depth=15,
    class_weight="balanced"
)

# Step 7: Train Model

print("\nTraining AI Model...")

model.fit(X_train, y_train)

print("Model Training Completed!")

# Step 8: Predictions

y_pred = model.predict(X_test)

# Step 9: Evaluation

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(
    y_test, y_pred, pos_label=-1, zero_division=0
)
recall = recall_score(
    y_test, y_pred, pos_label=-1, zero_division=0
)
f1 = f1_score(
    y_test, y_pred, pos_label=-1, zero_division=0
)

print("\n==========================================")
print("          MODEL EVALUATION")
print("==========================================")

print(f"\nAccuracy  : {accuracy * 100:.2f}%")
print(f"Precision : {precision * 100:.2f}%")
print(f"Recall    : {recall * 100:.2f}%")
print(f"F1 Score  : {f1 * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Step 10: Save trained model

MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

joblib.dump(model, MODEL_DIR / "scamshield_model.pkl")

# Save feature names for future predictions

joblib.dump(
    list(X.columns),
    MODEL_DIR / "feature_names.pkl"
)

print("\n==========================================")
print("       MODEL SAVED SUCCESSFULLY!")
print("==========================================")

print("\nSaved Location:", MODEL_DIR)
print("\nSCAMSHIELD AI TRAINING COMPLETED!")