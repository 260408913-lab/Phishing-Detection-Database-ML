import json
from pathlib import Path
import pandas as pd
from psycopg2.extras import execute_batch
from db import db_cursor

CSV_PATH = Path(__file__).resolve().parent.parent / "data" / "dataset_phishing.csv"


def normalize_target(raw_value) -> tuple[str, int]:
    text = str(raw_value).strip().lower()
    if text in {"1", "phishing", "true", "yes", "malicious"}:
        return "phishing", 1
    if text in {"0", "legitimate", "benign", "false", "no", "safe"}:
        return "legitimate", 0
    raise ValueError(f"Unrecognized target label: {raw_value}")


def load_csv_to_postgres(csv_path: Path = CSV_PATH) -> int:
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found at: {csv_path}")

    df = pd.read_csv(csv_path)

    url_col = next((c for c in ["url", "URL", "domain", "Domain"] if c in df.columns), None)
    target_col = next(
        (c for c in ["status", "label", "Label", "target", "Target", "class"] if c in df.columns),
        None,
    )
    if target_col is None:
        raise KeyError("Could not find a target/status/label column in the CSV.")

    feature_cols = [c for c in df.columns if c not in {url_col, target_col}]

    rows_to_insert = []
    for _, row in df.iterrows():
        status_label, target_is_phishing = normalize_target(row[target_col])
        url_text = str(row[url_col]) if url_col and pd.notna(row[url_col]) else None

        features = {
            col: (None if pd.isna(row[col]) else row[col].item() if hasattr(row[col], "item") else row[col])
            for col in feature_cols
        }

        rows_to_insert.append(
            (url_text, status_label, target_is_phishing, json.dumps(features))
        )

    insert_sql = """
        INSERT INTO url_records (url_text, status_label, target_is_phishing, features_json)
        VALUES (%s, %s, %s, %s::jsonb)
    """

    with db_cursor(commit=True) as cur:
        cur.execute("TRUNCATE TABLE phishing_predictions, url_records RESTART IDENTITY;")
        execute_batch(cur, insert_sql, rows_to_insert, page_size=500)

    print(f"Loaded {len(rows_to_insert)} records into url_records.")
    return len(rows_to_insert)


if __name__ == "__main__":
    load_csv_to_postgres()