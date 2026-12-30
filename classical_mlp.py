
import pandas as pd
import numpy as np
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# Create results folder
os.makedirs("results", exist_ok=True)

# Load dataset
train = pd.read_csv("UNSW_NB15_training-set.csv")
test = pd.read_csv("UNSW_NB15_testing-set.csv")

# Split training data into training and validation
train_data, val_data = train_test_split(
    train,
    test_size=0.20,
    random_state=42,
    stratify=train["label"]
)

# Separate features and labels
X_train = train_data.drop(columns=["id", "attack_cat", "label"])
y_train = train_data["label"]

X_val = val_data.drop(columns=["id", "attack_cat", "label"])
y_val = val_data["label"]

X_test = test.drop(columns=["id", "attack_cat", "label"])
y_test = test["label"]

# Identify columns
categorical_cols = ["proto", "service", "state"]
numerical_cols = [
    col for col in X_train.columns
    if col not in categorical_cols
]

# Preprocessing
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numerical_cols),
    ("cat", categorical_pipeline, categorical_cols)
])

# Transform data
X_train = preprocessor.fit_transform(X_train)
X_val = preprocessor.transform(X_val)
X_test = preprocessor.transform(X_test)

# Train MLP
model = MLPClassifier(
    hidden_layer_sizes=(64, 32),
    activation="relu",
    solver="adam",
    max_iter=30,
    random_state=42,
    early_stopping=True,
    validation_fraction=0.1
)

print("Training Classical MLP...")
model.fit(X_train, y_train)

# Predict on test data
y_pred = model.predict(X_test)

# Calculate metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

tn, fp, fn, tp = confusion_matrix(
    y_test, y_pred, labels=[0, 1]
).ravel()

far = fp / (fp + tn) if (fp + tn) else 0

# Display results
print("\n===== CLASSICAL MLP RESULTS =====")
print(f"Accuracy : {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall   : {recall * 100:.2f}%")
print(f"F1 Score : {f1 * 100:.2f}%")
print(f"FAR      : {far * 100:.2f}%")

# Save results
results = pd.DataFrame([{
    "Model": "Classical MLP (Ideal)",
    "Accuracy": accuracy * 100,
    "Precision": precision * 100,
    "Recall": recall * 100,
    "F1": f1 * 100,
    "FAR": far * 100
}])

results.to_csv("results/classical_mlp_results.csv", index=False)

print("\nResults saved to results/classical_mlp_results.csv")
