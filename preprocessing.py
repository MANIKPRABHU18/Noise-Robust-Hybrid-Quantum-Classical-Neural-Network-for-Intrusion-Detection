
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# Load datasets
train = pd.read_csv("UNSW_NB15_training-set.csv")
test = pd.read_csv("UNSW_NB15_testing-set.csv")

# Separate training and validation
train_data, val_data = train_test_split(
    train,
    test_size=0.20,
    random_state=42,
    stratify=train["label"]
)

# Remove unnecessary columns
X_train = train_data.drop(columns=["id", "attack_cat", "label"])
X_val = val_data.drop(columns=["id", "attack_cat", "label"])
X_test = test.drop(columns=["id", "attack_cat", "label"])

# Identify categorical and numerical columns
categorical_cols = ["proto", "service", "state"]
numerical_cols = [
    col for col in X_train.columns
    if col not in categorical_cols
]

# Preprocessing pipelines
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

# Fit only on training data
X_train_encoded = preprocessor.fit_transform(X_train)

# Transform validation and testing data
X_val_encoded = preprocessor.transform(X_val)
X_test_encoded = preprocessor.transform(X_test)

# Display dimensions
print("TRAINING encoded shape:", X_train_encoded.shape)
print("VALIDATION encoded shape:", X_val_encoded.shape)
print("TESTING encoded shape:", X_test_encoded.shape)

print("\nEncoded feature dimension:",
      X_train_encoded.shape[1])
