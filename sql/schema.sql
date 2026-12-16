CREATE TABLE IF NOT EXISTS url_records (
    record_id SERIAL PRIMARY KEY,
    url_text TEXT,
    status_label VARCHAR(32) NOT NULL,
    target_is_phishing SMALLINT NOT NULL CHECK (target_is_phishing IN (0, 1)),
    features_json JSONB NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_url_records_target
    ON url_records (target_is_phishing);

CREATE TABLE IF NOT EXISTS phishing_predictions (
    prediction_id SERIAL PRIMARY KEY,
    record_id INTEGER NOT NULL UNIQUE REFERENCES url_records(record_id) ON DELETE CASCADE,
    predicted_label VARCHAR(32) NOT NULL,
    predicted_is_phishing SMALLINT NOT NULL CHECK (predicted_is_phishing IN (0, 1)),
    phishing_probability DOUBLE PRECISION NOT NULL,
    model_name VARCHAR(64) NOT NULL,
    predicted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_predictions_record_id
    ON phishing_predictions (record_id);