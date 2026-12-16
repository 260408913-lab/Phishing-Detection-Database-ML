# Phishing Detection — Database and Machine Learning Integration

A database-integrated machine learning application built with **PostgreSQL**, **Python**, **scikit-learn**, and **Streamlit**.

## Project Structure
- `sql/schema.sql`: PostgreSQL tables (`url_records`, `phishing_predictions`) and indexes
- `src/db.py`: Database connection and transaction context manager
- `src/load_data.py`: One-time import of dataset rows into PostgreSQL
- `src/train.py`: Queries records from PostgreSQL, preprocesses features, trains a Random Forest classifier, and logs evaluation metrics
- `src/predict.py`: Scores records queried from PostgreSQL and upserts predictions back into `phishing_predictions`
- `src/app.py`: Streamlit interface for triggering training/scoring and viewing persisted predictions