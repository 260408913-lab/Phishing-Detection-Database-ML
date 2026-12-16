import pandas as pd
import streamlit as st
from db import db_cursor
from predict import fetch_joined_results, run_predictions_and_save
from train import train_and_evaluate

st.set_page_config(page_title="Phishing Detection — DB & ML", layout="wide")
st.title("Phishing Detection with PostgreSQL & Machine Learning")
st.caption("Two-way integration: query from PostgreSQL, train/predict in Python, write results back to PostgreSQL.")

with db_cursor(commit=False) as cur:
    cur.execute("SELECT COUNT(*) FROM url_records;")
    total_records = cur.fetchone()[0]
    cur.execute("SELECT COUNT(*) FROM phishing_predictions;")
    total_predictions = cur.fetchone()[0]

col1, col2 = st.columns(2)
col1.metric("URL Records in DB", total_records)
col2.metric("Saved Predictions in DB", total_predictions)

st.divider()

action_col1, action_col2 = st.columns(2)

with action_col1:
    if st.button("Train / Retrain Model From DB", type="primary"):
        with st.spinner("Querying PostgreSQL and training model..."):
            metrics = train_and_evaluate()
        st.success("Model trained and saved.")
        st.json(metrics)

with action_col2:
    batch_size = st.number_input("Records to score & save back", min_value=10, max_value=10000, value=200, step=10)
    if st.button("Run Predictions & Save to DB"):
        with st.spinner("Scoring records and writing predictions to PostgreSQL..."):
            count = run_predictions_and_save(limit=int(batch_size))
        st.success(f"Updated {count} predictions in phishing_predictions.")

st.divider()
st.subheader("Stored Predictions (Queried From PostgreSQL)")
results_df = fetch_joined_results(limit=100)
st.dataframe(results_df, use_container_width=True)