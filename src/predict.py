from pathlib import Path
import joblib
import pandas as pd
from psycopg2.extras import execute_batch
from db import db_cursor
from train import MODEL_PATH, prepare_features


def load_saved_model(model_path: Path = MODEL_PATH) -> dict:
    if not model_path.exists():
        raise FileNotFoundError(f"Trained model not found at {model_path}. Run src/train.py first.")
    return joblib.load(model_path)


def run_predictions_and_save(limit: int | None = None) -> int:
    bundle = load_saved_model()
    pipeline = bundle["pipeline"]
    feature_columns = bundle["feature_columns"]
    model_name = bundle.get("model_name", "RandomForestClassifier_v1")

    sql = """
        SELECT record_id, features_json
        FROM url_records
        ORDER BY record_id
    """
    params = []
    if limit is not None:
        sql += " LIMIT %s"
        params.append(limit)
    sql += ";"

    with db_cursor(commit=False) as cur:
        cur.execute(sql, params)
        rows = cur.fetchall()

    if not rows:
        return 0

    record_ids = [r[0] for r in rows]
    raw_df = pd.DataFrame([r[1] if isinstance(r[1], dict) else {} for r in rows])
    X = prepare_features(raw_df, expected_columns=feature_columns)

    preds = pipeline.predict(X)
    probs = pipeline.predict_proba(X)[:, 1]

    records_to_save = []
    for rec_id, pred_val, prob_val in zip(record_ids, preds, probs):
        pred_int = int(pred_val)
        pred_label = "phishing" if pred_int == 1 else "legitimate"
        records_to_save.append(
            (int(rec_id), pred_label, pred_int, float(prob_val), model_name)
        )

    upsert_sql = """
        INSERT INTO phishing_predictions (
            record_id,
            predicted_label,
            predicted_is_phishing,
            phishing_probability,
            model_name
        )
        VALUES (%s, %s, %s, %s, %s)
        ON CONFLICT (record_id) DO UPDATE SET
            predicted_label = EXCLUDED.predicted_label,
            predicted_is_phishing = EXCLUDED.predicted_is_phishing,
            phishing_probability = EXCLUDED.phishing_probability,
            model_name = EXCLUDED.model_name,
            predicted_at = CURRENT_TIMESTAMP;
    """

    with db_cursor(commit=True) as cur:
        execute_batch(cur, upsert_sql, records_to_save, page_size=500)

    print(f"Saved {len(records_to_save)} predictions to phishing_predictions.")
    return len(records_to_save)


def fetch_joined_results(limit: int = 100) -> pd.DataFrame:
    query = """
        SELECT
            u.record_id,
            u.url_text,
            u.status_label AS actual_label,
            p.predicted_label,
            ROUND(p.phishing_probability::numeric, 4) AS phishing_probability,
            p.model_name,
            p.predicted_at
        FROM url_records u
        LEFT JOIN phishing_predictions p ON u.record_id = p.record_id
        ORDER BY u.record_id DESC
        LIMIT %s;
    """
    with db_cursor(commit=False) as cur:
        cur.execute(query, (limit,))
        cols = [desc[0] for desc in cur.description]
        data = cur.fetchall()

    return pd.DataFrame(data, columns=cols)


if __name__ == "__main__":
    run_predictions_and_save()