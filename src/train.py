import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR / "data" / "raw" /
    "WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

MODEL_PATH = BASE_DIR / "models" / "logistic_regression_model.pkl"
COLUMNS_PATH = BASE_DIR / "models" / "model_columns.pkl"


def train_model():
    # Load dataset
    df = pd.read_csv(DATA_PATH)

    # Remove customer ID
    df = df.drop(columns=["customerID"])

    # Clean TotalCharges
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"], errors="coerce"
    )

    df = df.dropna()

    # Encode target
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    # Separate features and target
    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    # Encode categorical features
    X = pd.get_dummies(X, drop_first=True, dtype=int)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Build model pipeline
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=3000))
    ])

    # Tune hyperparameters
    param_grid = {
        "model__C": [0.01, 0.1, 1, 10],
        "model__solver": ["lbfgs"]
    }

    grid_search = GridSearchCV(
        pipeline,
        param_grid,
        cv=5,
        scoring="accuracy",
        n_jobs=-1
    )

    grid_search.fit(X_train, y_train)

    # Save model and feature columns
    joblib.dump(grid_search.best_estimator_, MODEL_PATH)
    joblib.dump(X_train.columns.tolist(), COLUMNS_PATH)

    print("Training complete.")
    print("Best parameters:", grid_search.best_params_)
    print("Best CV accuracy:", grid_search.best_score_)


if __name__ == "__main__":
    train_model()