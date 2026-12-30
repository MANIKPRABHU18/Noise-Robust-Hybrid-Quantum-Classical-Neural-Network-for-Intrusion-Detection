
import pandas as pd
from sklearn.model_selection import train_test_split

# Load official dataset files
train = pd.read_csv("UNSW_NB15_training-set.csv")
test = pd.read_csv("UNSW_NB15_testing-set.csv")

# Display dataset dimensions
print("========== DATASET INFORMATION ==========")
print("Training shape:", train.shape)
print("Testing shape:", test.shape)

# Display class distribution
print("\n========== TRAINING CLASS COUNTS ==========")
print(train["label"].value_counts().sort_index())

print("\n========== TESTING CLASS COUNTS ==========")
print(test["label"].value_counts().sort_index())

# Create stratified 80:20 training-validation split
train_part, validation_part = train_test_split(
    train,
    test_size=0.20,
    random_state=42,
    stratify=train["label"]
)

# Function to display partition counts
def show_counts(name, data):
    normal = (data["label"] == 0).sum()
    attack = (data["label"] == 1).sum()

    print(f"\n{name}")
    print("Total flows:", len(data))
    print("Normal flows:", normal)
    print("Attack flows:", attack)

show_counts("TRAINING PARTITION", train_part)
show_counts("VALIDATION PARTITION", validation_part)
show_counts("TESTING PARTITION", test)

# Check missing values
print("\nTotal missing values in training:", train.isnull().sum().sum())
print("Total missing values in testing:", test.isnull().sum().sum())

# Display columns
print("\nDataset columns:")
print(train.columns.tolist())
