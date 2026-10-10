import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR / "data" / "raw" /
    "WA_Fn-UseC_-Telco-Customer-Churn.csv"
)
MODEL_PATH = BASE_DIR / "models" / "logistic_regression_model.pkl"


def evaluate_model():
    # Load data and saved model
    df = pd.read_csv(DATA_PATH)
    model = joblib.load(MODEL_PATH)

    # Prepare dataset
    df = df.drop(columns=["customerID"])
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"], errors="coerce"
    )
    df = df.dropna()
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    X = pd.get_dummies(
        df.drop(columns=["Churn"]),
        drop_first=True,
        dtype=int
    )
    y = df["Churn"]

    # Create test set
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Match the model's expected columns
    model_columns = joblib.load(
        BASE_DIR / "models" / "model_columns.pkl"
    )
    X_test = X_test.reindex(columns=model_columns, fill_value=0)

    # Predictions
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    # Results
    print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("ROC-AUC:", round(roc_auc_score(y_test, y_prob), 4))


if __name__ == "__main__":
    evaluate_model()