
import os
import numpy as np
import pandas as pd
import torch
import pennylane as qml

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix
)

# Reproducibility
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

# Configuration
N_QUBITS = 4
N_LAYERS = 2
NOISE_LEVEL = 0.05
TRAIN_LIMIT = 500
TEST_LIMIT = 200
EPOCHS = 3
BATCH_SIZE = 32

os.makedirs("results", exist_ok=True)

# Load data
train = pd.read_csv("UNSW_NB15_training-set.csv")
test = pd.read_csv("UNSW_NB15_testing-set.csv")

# Create stratified training and validation split
train_data, val_data = train_test_split(
    train, test_size=0.20,
    random_state=SEED, stratify=train["label"]
)

# Use a reproducible stratified subset for the initial prototype
train_data = train_data.groupby("label", group_keys=False).sample(
    n=TRAIN_LIMIT // 2, random_state=SEED
)

test_data = test.groupby("label", group_keys=False).sample(
    n=TEST_LIMIT // 2, random_state=SEED
)

X_train = train_data.drop(columns=["id", "attack_cat", "label"])
y_train = train_data["label"].to_numpy()

X_test = test_data.drop(columns=["id", "attack_cat", "label"])
y_test = test_data["label"].to_numpy()

# Preprocessing: fit only on training data
cat_cols = ["proto", "service", "state"]
num_cols = [c for c in X_train.columns if c not in cat_cols]

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, num_cols),
    ("cat", categorical_pipeline, cat_cols)
])

X_train = preprocessor.fit_transform(X_train)
X_test = preprocessor.transform(X_test)

# PCA: reduce 192 features to 4 components
pca = PCA(n_components=N_QUBITS, random_state=SEED)

X_train = pca.fit_transform(X_train)
X_test = pca.transform(X_test)

# Scale PCA outputs to rotation angles
angle_scaler = StandardScaler()
X_train = angle_scaler.fit_transform(X_train)
X_test = angle_scaler.transform(X_test)

X_train = np.clip(X_train, -np.pi, np.pi)
X_test = np.clip(X_test, -np.pi, np.pi)

print("PCA explained variance:",
      round(pca.explained_variance_ratio_.sum() * 100, 2), "%")

# Convert to tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32)

X_test = torch.tensor(X_test, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.float32)

# Quantum simulator
dev = qml.device("default.mixed", wires=N_QUBITS)

@qml.qnode(dev, interface="torch", diff_method="backprop")
def quantum_circuit(inputs, weights):
    # Angle encoding
    for i in range(N_QUBITS):
        qml.RY(inputs[i], wires=i)

    # Variational layers
    for layer in range(N_LAYERS):
        for i in range(N_QUBITS):
            qml.RY(weights[layer, i, 0], wires=i)
            qml.RZ(weights[layer, i, 1], wires=i)

        # Ring entanglement
        for i in range(N_QUBITS):
            qml.CNOT(wires=[i, (i + 1) % N_QUBITS])

    # Optional depolarizing noise
    if NOISE_LEVEL > 0:
        for i in range(N_QUBITS):
            qml.DepolarizingChannel(NOISE_LEVEL, wires=i)

    return qml.expval(qml.PauliZ(0))

# Trainable circuit parameters
weights = torch.nn.Parameter(
    0.01 * torch.randn(N_LAYERS, N_QUBITS, 2)
)

optimizer = torch.optim.Adam([weights], lr=0.03)
loss_function = torch.nn.BCEWithLogitsLoss()

# Convert quantum expectation to binary classification logit
def predict_logit(x):
    expectation = quantum_circuit(x, weights)
    return -2.0 * expectation
# Measure quantum circuit resources
dummy_inputs = torch.zeros(N_QUBITS)
dummy_weights = torch.zeros(N_LAYERS, N_QUBITS, 2)

specs = qml.specs(quantum_circuit)(
    dummy_inputs, dummy_weights
)

print("\n===== QUANTUM CIRCUIT RESOURCES =====")
print("Circuit depth:", specs["resources"].depth)
print("Gate types:", specs["resources"].gate_types)
print("Total gates:", specs["resources"].num_gates)

# Training
print("\nTraining Standard VQC...")

for epoch in range(EPOCHS):
    permutation = torch.randperm(len(X_train))
    total_loss = 0

    for start in range(0, len(X_train), BATCH_SIZE):
        indices = permutation[start:start + BATCH_SIZE]

        optimizer.zero_grad()

        logits = torch.stack([
            predict_logit(X_train[i]) for i in indices
        ])

        loss = loss_function(logits, y_train[indices])
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(
        f"Epoch {epoch + 1}/{EPOCHS}, "
        f"Loss: {total_loss:.4f}"
    )

# Evaluation
print("\nEvaluating Standard VQC...")

with torch.no_grad():
    logits = torch.stack([
        predict_logit(x) for x in X_test
    ])

    probabilities = torch.sigmoid(logits)
    predictions = (probabilities >= 0.5).int().numpy()

y_true = y_test.numpy().astype(int)

accuracy = accuracy_score(y_true, predictions)
precision = precision_score(y_true, predictions, zero_division=0)
recall = recall_score(y_true, predictions, zero_division=0)
f1 = f1_score(y_true, predictions, zero_division=0)

tn, fp, fn, tp = confusion_matrix(
    y_true, predictions, labels=[0, 1]
).ravel()

far = fp / (fp + tn) if (fp + tn) else 0

print("\n===== STANDARD VQC RESULTS =====")
print(f"Noise level: {NOISE_LEVEL}")
print(f"Accuracy : {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall   : {recall * 100:.2f}%")
print(f"F1 Score : {f1 * 100:.2f}%")
print(f"FAR      : {far * 100:.2f}%")

# Save experiment results
results = pd.DataFrame([{
    "Model": "Standard VQC",
    "Noise Level": NOISE_LEVEL,
    "Qubits": N_QUBITS,
    "PCA Components": N_QUBITS,
    "Training Samples": len(X_train),
    "Testing Samples": len(X_test),
    "PCA Variance (%)": pca.explained_variance_ratio_.sum() * 100,
    "Accuracy": accuracy * 100,
    "Precision": precision * 100,
    "Recall": recall * 100,
    "F1": f1 * 100,
    "FAR": far * 100
}])

results.to_csv(
    "results/standard_vqc_p005.csv", index=False
)

print("\nResults saved to results/standard_vqc_p005.csv")
