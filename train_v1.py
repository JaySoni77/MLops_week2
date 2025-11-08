# train.py
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import joblib

# ===== Configuration =====
DATA_PATH = "data/iris_1.csv"          # Input dataset path
MODEL_DIR = "models"                 # Folder to store trained model
MODEL_PATH = os.path.join(MODEL_DIR, "decision_tree_model.pkl")


def load_data(path):
    """Load dataset from CSV file."""
    print(f"📂 Loading data from {path} ...")
    data = pd.read_csv(path)
    return data


def train_model(data):
    """Train Decision Tree classifier on the data."""
    print("🧠 Training model ...")
    # Assuming last column is the target
    X = data.iloc[:, :-1]
    y = data.iloc[:, -1]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = DecisionTreeClassifier(random_state=42)
    model.fit(X_train, y_train)

    # Evaluate
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"✅ Model trained successfully. Accuracy: {acc:.3f}")

    return model


def save_model(model, path):
    """Save trained model to file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)
    print(f"💾 Model saved at: {path}")


if __name__ == "__main__":
    data = load_data(DATA_PATH)
    model = train_model(data)
    save_model(model, MODEL_PATH)
