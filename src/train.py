import time
from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from db import db_cursor

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_PATH = MODEL_DIR / "phishing_rf_model.joblib"
MODEL_NAME = "RandomForestClassifier_v1"


def fetch_training_dataframe() -> tuple[pd.DataFrame, pd.Series, float]:
    start_time = time.perf_counter()
    query = """
        SELECT record_id, target_is_phishing, features_json
        FROM url_records
        ORDER BY record_id;
    """
    with db_cursor(commit=False) as cur:
        cur.execute(query)
        records = cur.fetchall()

    query_seconds = time.perf_counter() - start_time
    if not records:
        raise ValueError("No records found in url_records. Run src/load_data.py first.")

    feature_rows = []
    targets = []
    for _, target_val, features_json in records:
        feat_dict = features_json if isinstance(features_json, dict) else {}
        feature_rows.append(feat_dict)
        targets.append(int(target_val))

    X = pd.DataFrame(feature_rows)
    y = pd.Series(targets, name="target_is_phishing")
    return X, y, query_seconds


def prepare_features(df: pd.DataFrame, expected_columns: list[str] | None = None) -> pd.DataFrame:
    X = df.copy()
    for col in X.columns:
        try:
            X[col] = pd.to_numeric(X[col])
        except (ValueError, TypeError):
            pass

    non_numeric_cols = X.select_dtypes(exclude=["number", "bool"]).columns.tolist()
    for col in non_numeric_cols:
        X[col] = X[col].astype("category").cat.codes

    X = X.apply(pd.to_numeric, errors="coerce").fillna(0.0)

    if expected_columns is not None:
        X = X.reindex(columns=expected_columns, fill_value=0.0)

    return X


def train_and_evaluate() -> dict[str, float]:
    train_start = time.perf_counter()
    raw_X, y, query_seconds = fetch_training_dataframe()
    X = prepare_features(raw_X)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=150,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    total_seconds = time.perf_counter() - train_start

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
        "db_query_sec": float(query_seconds),
        "total_pipeline_sec": float(total_seconds),
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": pipeline,
            "feature_columns": list(X.columns),
            "model_name": MODEL_NAME,
            "metrics": metrics,
        },
        MODEL_PATH,
    )

    print("Training complete. Metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")
    print(f"Saved model to: {MODEL_PATH}")
    return metrics


if __name__ == "__main__":
    train_and_evaluate()