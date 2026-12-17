# Phishing Detection with PostgreSQL and Machine Learning

## Cover Page
* **Course Name:** [Enter Course Name, e.g., Database Information Systems]
* **Project Title:** Phishing Detection System Using Two-Way PostgreSQL and Machine Learning Integration
* **Student Name:** [Enter Your Full Name]
* **Student Number:** [Enter Your Student ID / Number]
* **Date:** December 17, 2026

---

## Abstract
Phishing remains a persistent cybersecurity threat that relies on deceptive URLs and web attributes to trick users into disclosing sensitive credentials or installing malicious software. While machine learning models can classify suspicious URLs effectively, treating model training and inference as disconnected scripts often leads to fragmented data management, stale predictions, and poor auditability. This project presents a two-way integration between a relational database management system (**PostgreSQL 16**) and a Python machine learning pipeline (**`pandas`**, **`scikit-learn`**, **`psycopg2`**) paired with an interactive **Streamlit** web application. URL records and engineered/imported attributes are stored in PostgreSQL (`url_records`), queried directly by the training and inference scripts, and written back to a linked results table (`phishing_predictions`) using foreign-key relationships and `UPSERT` semantics. Built and executed on a single Windows workstation in Visual Studio Code, the system demonstrates how relational integrity, indexing, and automated prediction write-backs support transparent and repeatable phishing detection workflows.

---

## 1. Introduction

### 1.1 Problem Statement
Attackers continuously register new domains, obfuscate URLs, and mimic legitimate services to conduct phishing attacks. Organizations and security analysts need systems that not only classify URLs accurately, but also store raw records reliably, track which records have been scored, prevent duplicate prediction rows when models re-run, and join source features with model outputs for inspection.

### 1.2 Why PostgreSQL Was Chosen
PostgreSQL was selected because it combines strong ACID compliance, relational integrity (primary keys, foreign keys, and constraints), B-tree indexing, and SQL querying power with modern extensibility (such as `JSONB` support when semi-structured or evolving attributes are needed). Storing both input records and model predictions inside PostgreSQL allows analysts and applications to query joined views, audit prediction history, and update scores idempotently using `ON CONFLICT ... DO UPDATE` (`UPSERT`).

### 1.3 Real-World Uses
Two-way database-ML pipelines for phishing and threat detection are applicable to:
* **Security Operations Centers (SOCs) & Email/Web Gateways:** Logging incoming URLs, scoring them continuously, and querying high-risk domains alongside their attributes.
* **Threat Intelligence & Fraud Analytics:** Maintaining historical records of flagged URLs, tracking model version updates over time, and analyzing false positives or emerging patterns.
* **Educational & Applied Information Systems:** Demonstrating how transactional storage, analytical feature extraction, and interactive dashboards work together in a single workflow.

### 1.4 Technical Question
How can a relational database schema in PostgreSQL be structured with Python machine learning scripts (`scikit-learn` and `psycopg2`) and a Streamlit interface to support repeatable training, idempotent prediction write-backs (`UPSERT`), and joined inspection of URL records and phishing predictions on a single machine?

### 1.5 Theoretical Background
Phishing URL detection is commonly framed as a **supervised binary classification** problem, where a model maps URL and structural/lexical features ($x$) to a discrete class label ($y \in \{0, 1\}$, representing legitimate vs. phishing) and/or a class probability estimate. In this project, feature preprocessing converts attributes into numeric representations before passing them through a `scikit-learn` `Pipeline` (`StandardScaler` followed by a `RandomForestClassifier`, an ensemble of decision trees trained on bootstrap samples with feature subsampling to reduce variance and capture non-linear feature interactions). On the database side, **third normal form (3NF) / relational separation** separates source URL records from derived prediction outputs so predictions can be recomputed and upserted without duplicating or mutating raw input records.

---

## 2. System Architecture

### 2.1 Overview & Single-Machine Setup
The entire system runs locally on a single Windows machine inside Visual Studio Code using a Python virtual environment (`.venv`) and a local **PostgreSQL 16** service listening on `localhost` (TCP port `5432`). Credentials and connection settings are stored in a local `.env` file (excluded from Git via `.gitignore`).

### 2.2 Core Components
* **Dataset & Sample Generator (`data/dataset_phishing.csv`, `src/generate_sample_data.py`):** Generates or supplies URL feature records and labels for local testing and pipeline execution.
* **Database Loader (`src/load_data.py`, `src/db.py`):** Manages database connections/cursors via `psycopg2` and loads dataset rows into PostgreSQL.
* **PostgreSQL Database (`phishing_db`):** Stores normalized tables (`url_records` and `phishing_predictions`), primary/foreign keys, and indexes.
* **Training & Inference Modules (`src/train.py`, `src/predict.py`):** Query `url_records` from PostgreSQL, train and evaluate the `scikit-learn` pipeline, persist the trained model under `models/`, and write predictions back to `phishing_predictions` via `UPSERT`.
* **Interactive Web UI (`src/app.py`):** Built with Streamlit; queries PostgreSQL for record counts, displays evaluation metrics, triggers training/prediction workflows, and renders joined `url_records` and `phishing_predictions` data.

### 2.3 Communication Protocols and Data Flow
1. **Ingestion (CSV $\rightarrow$ PostgreSQL):** `src/load_data.py` reads `data/dataset_phishing.csv` using `pandas` and connects to PostgreSQL over TCP (`localhost:5432`) via `psycopg2` to populate `url_records`.
2. **Training (PostgreSQL $\rightarrow$ Python/ML):** `src/train.py` queries `url_records` over `psycopg2`, prepares features, splits data into training and test sets, fits the scaling and `RandomForestClassifier` pipeline, logs evaluation metrics and timing, and saves the model artifact.
3. **Inference Write-Back (PostgreSQL $\rightarrow$ Python/ML $\rightarrow$ PostgreSQL):** `src/predict.py` fetches records from PostgreSQL, applies feature alignment and model inference, and executes an `UPSERT` into `phishing_predictions` keyed by the referenced URL record.
4. **Visualization & Control (PostgreSQL $\leftrightarrow$ Streamlit UI):** `src/app.py` runs via Streamlit (`http://localhost:8501`), querying PostgreSQL for summary statistics and joined prediction tables.

### 2.4 Architecture Diagram
See **`docs/architecture.png`** for the visual system and data-flow diagram.

---

## 3. Database Design

### 3.1 Tables, Columns, and Data Types (`sql/schema.sql`)
The schema in `sql/schema.sql` organizes data into two main tables inside `phishing_db`:
* **`url_records`:** Stores each URL record's identifier, URL/attribute values, feature columns (and/or structured attributes), and label/metadata so source data remains clean and queryable.
* **`phishing_predictions`:** Stores model output for a URL record—such as predicted class/label, phishing probability/score, model identifier/version, and prediction timestamp.

*(Review `sql/schema.sql` to verify exact column names and types—such as `SERIAL`/`BIGSERIAL`/`INTEGER`, `TEXT`/`VARCHAR`, `NUMERIC`/`REAL`/`DOUBLE PRECISION`, `BOOLEAN`/`INTEGER`, and `TIMESTAMPTZ`—and list them concisely here.)*

### 3.2 Foreign Key, Normalization, and `UPSERT` Design
* **Normalization & Foreign Key:** Separating `phishing_predictions` from `url_records` and linking them via a **foreign key** (referencing `url_records`) avoids repeating raw URL attributes every time a model is re-trained or re-scored, and enforces referential integrity so orphan predictions cannot exist without a corresponding URL record.
* **Idempotent `UPSERT`:** Using a unique constraint on the target URL record in `phishing_predictions` with PostgreSQL's `ON CONFLICT (...) DO UPDATE` allows `src/predict.py` to refresh predictions safely on repeated runs without creating duplicate rows or failing on existing keys.

### 3.3 `JSONB` vs. Relational Columns
* **Relational Columns:** Strongly typed SQL columns (`INTEGER`, `DOUBLE PRECISION`, `TEXT`, `TIMESTAMPTZ`) provide strict schema validation, compact storage, fast aggregations (`COUNT`, `AVG`, `GROUP BY`), and direct compatibility with tabular `pandas` DataFrames.
* **`JSONB` Trade-off:** PostgreSQL's `JSONB` type is valuable when incoming URL features or metadata are semi-structured or vary across sources without frequent `ALTER TABLE` migrations, and supports GIN indexing for key/path lookups. However, for fixed numeric ML features and frequent SQL filtering/joins, typed relational columns are generally clearer, faster to cast into numeric feature matrices, and easier to constrain.

### 3.4 Indexes and Design Rationale
Indexes defined in `sql/schema.sql` (such as B-tree indexes on primary keys, foreign keys, URL/lookup fields, or prediction timestamps) speed up record lookups, `JOIN` operations between `url_records` and `phishing_predictions`, and conflict resolution during `UPSERT` operations.

---

## 4. Implementation and Setup

### 4.1 Software and Environment
* **Operating System:** Windows (64-bit)
* **Editor & Runtime:** Visual Studio Code with Python virtual environment (`.venv`)
* **Database:** PostgreSQL 16 (`postgresql-x64-16`, running locally on port `5432`)
* **Python Libraries (`requirements.txt`):** `pandas`, `scikit-learn`, `psycopg2` (or `psycopg2-binary`), `streamlit`, and supporting dependencies.

### 4.2 Configuration and Security Notes
* Database credentials (`DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER`, `DB_PASSWORD`) are stored in `.env` and loaded at runtime.
* `.env` and `.venv/` are excluded via `.gitignore` so credentials and local environment binaries are never committed to GitHub.
* When resetting the local `postgres` password via `pg_hba.conf`, local authentication was temporarily set to `trust` only during password reset and immediately restored to `scram-sha-256` afterward.

### 4.3 Step-by-Step Reproduction Guide
1. **Create Database & Schema:**
   Create database `phishing_db` and run `sql\schema.sql` using `psql` against `phishing_db`.
2. **Configure `.env`:**
   Set `DB_PASSWORD` (and matching host/port/database/user variables) in `.env`.
3. **Activate `.venv` in VS Code:**
   Select the `.venv` Python interpreter in VS Code.
4. **Generate & Load Data:**
   Run `src\generate_sample_data.py` to produce `data\dataset_phishing.csv`, then run `src\load_data.py` to populate `url_records`.
5. **Train Model:**
   Run `src\train.py` to query `url_records`, train and evaluate the model pipeline, record metrics and timing, and save the model under `models\`.
6. **Run Predictions & Launch UI:**
   Run `src\predict.py` to write predictions to `phishing_predictions`, then run `streamlit run src\app.py` to open the web interface at `http://localhost:8501`.

---

## 5. Conclusion and Evaluation

### 5.1 Outcomes and Measured Metrics
The end-to-end pipeline successfully connected PostgreSQL 16 with Python ML training, database prediction write-back, and Streamlit visualization. Record your exact outputs from `src/train.py` below:
* **Accuracy:** `[Insert accuracy from train.py]`
* **Precision:** `[Insert precision from train.py]`
* **Recall:** `[Insert recall from train.py]`
* **F1-Score:** `[Insert F1-score from train.py]`
* **Database Query Time (`db_query_sec`):** `[Insert query seconds from train.py]`
* **Total Pipeline Time (`total_pipeline_sec`):** `[Insert total seconds from train.py]`

### 5.2 Strengths, Limitations, and False Positives
* **Strengths:** Clean separation between raw/feature records and prediction outputs, repeatable `UPSERT` behavior, straightforward local setup, and live inspection through Streamlit.
* **Limitations & False Positives:** During testing, legitimate inputs (such as a personal Gmail address/URL string) were flagged as phishing (**false positives**). Because the initial local run used generated sample data (`generate_sample_data.py`) and simplified feature encoding (`pd.to_numeric` conversion and categorical codes), strings containing characters, punctuation, or patterns that resemble suspicious tokens can trigger false alarms. Additionally, running on a single local machine without containerized orchestration or automated retraining schedules limits production throughput.

### 5.3 Future Improvements, Scalability, and Real-World Suitability
* **Better Training Data & Features:** Train on a large, real-world phishing dataset (such as public phishing URL datasets) and engineer domain-specific lexical, structural, WHOIS, and TLS/host features rather than relying on synthetic samples or coarse category codes.
* **Probability Threshold Tuning & Model Comparison:** Tune classification thresholds based on precision/recall trade-offs and compare `RandomForestClassifier` against gradient boosting or linear baselines.
* **Scalability & Production Readiness:** For larger real-world deployments, add batch/chunked ingestion, connection pooling, model version tracking in `phishing_predictions`, containerized deployment (e.g., Docker), TLS encryption, and role-based access control. Overall, the architecture provides a solid foundation for educational and small-scale analytical workflows, while real-world security enforcement would require richer features, lower false-positive rates, and defense-in-depth controls.

---

## 6. References
1. Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, *12*, 2825–2830. https://jmlr.org/papers/v12/pedregosa11a.html
2. PostgreSQL Global Development Group. (2023). *PostgreSQL 16 documentation*. https://www.postgresql.org/docs/16/
3. Breiman, L. (2001). Random forests. *Machine Learning*, *45*(1), 5–32.