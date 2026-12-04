# MailGuard NLP — Real-Time Gmail Spam Filter & Auto-Deleter

**MailGuard NLP** is an end-to-end, containerized email classification and automation service built with **Python**, **scikit-learn**, **FastAPI**, and **Docker Compose**. It scores incoming Gmail messages in real time over IMAP, explains the top spam triggers behind each decision, and automatically routes or deletes spam using a 3-tier confidence policy—without relying on external LLM APIs or OAuth browser flows.

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Machine Learning & NLP** | `scikit-learn` (`FeatureUnion`, `TfidfVectorizer`, `LogisticRegression`, `MultinomialNB`), `pandas`, `numpy`, `joblib` |
| **Backend & Web UI** | `FastAPI`, `Uvicorn`, `Pydantic`, HTML/JavaScript dashboard |
| **Email Automation** | Python `imaplib` + `email` worker, optional `n8n` workflow (`n8n_gmail_nlp_filter.json`) |
| **Infrastructure** | `Docker`, `Docker Compose`, `.env` configuration, CSV-backed logging & feedback persistence |

---

## System Architecture

1. **Ingestion (`gmail_worker.py` or `n8n_gmail_nlp_filter.json`)**: Polls Gmail `INBOX` via `IMAP4_SSL` for `UNSEEN` messages, decodes MIME headers and plain-text bodies, and sends `{subject, body, sender}` to the inference API.
2. **Inference (`api.py`)**: Scores the email using the pre-trained `spam_filter_pipeline.joblib`, extracts the top 5 word n-gram spam triggers, logs the prediction to `filter_logs.csv`, and returns an action (`delete`, `review`, or `keep`).
3. **Automated Routing**:
   - `delete` (`>= 0.90`): Moves high-confidence spam to `[Gmail]/Trash` and flags it `\Deleted`.
   - `review` (`0.60 – 0.89`): Moves borderline messages to `[Gmail]/Spam` for manual inspection.
   - `keep` (`< 0.60`): Leaves legitimate emails untouched in `INBOX`.
4. **Continuous Retraining (`POST /feedback` + `train_model.py`)**: Stores user corrections (`ham` / `spam`) in `feedback.csv` and merges them into subsequent training runs.

---

## Key Engineering Highlights

- **Hybrid Feature Engineering (`FeatureUnion`)**: Combines three parallel feature branches in `train_model.py`:
  - **Word TF-IDF (`1–2` n-grams)**: Uses `sublinear_tf=True`, `max_df=0.95`, and custom stopwords extended with SMS/chat slang (`u`, `ur`, `im`, `dont`, etc.).
  - **Character TF-IDF (`3–5` char_wb n-grams)**: Captures obfuscated spam terms and spelling variations (capped at `15,000` features).
  - **Behavioral Signals (`TextStatsExtractor` + `StandardScaler`)**: Extracts 5 numeric features—character length, uppercase ratio, digit count, `!` count, and URL count.
- **Signal-Preserving Normalization**: `clean_text()` replaces URLs (`urltoken`), emails (`emailtoken`), currency amounts (`moneytoken`), and 6+ digit numbers (`phonetoken`) before stripping punctuation so high-signal spam patterns remain intact.
- **Class-Imbalance & False-Positive Control**: Trains `LogisticRegression(class_weight="balanced", solver="liblinear")` alongside a `MultinomialNB` baseline on a 75/25 stratified split, paired with a conservative `0.90` auto-delete threshold to protect legitimate mail.
- **Prediction Explainability**: `get_top_triggers()` multiplies each message's word TF-IDF vector by the learned classifier coefficients to surface the exact terms driving a spam verdict.

---

## Project Structure

| File | Responsibility |
| :--- | :--- |
| `train_model.py` | Data loading (`spam_dataset.csv` + `feedback.csv`), text normalization, `FeatureUnion` pipeline training, evaluation, and `joblib` export. |
| `api.py` | FastAPI application (`v1.1.0`) serving `/predict`, `/logs`, `/feedback`, `/health`, and the live HTML/JS testing dashboard at `/`. |
| `gmail_worker.py` | Standalone IMAP polling daemon that authenticates via App Password and executes `delete` / `review` folder actions. |
| `spam_dataset.csv` | Starter labeled dataset containing `135` messages (`75` ham, `60` spam). |
| `Dockerfile` & `docker-compose.yml` | Builds the `python:3.11-slim` image, trains the model at build time, and orchestrates `nlp-api` and `gmail-worker` with mounted CSV volumes. |
| `n8n_gmail_nlp_filter.json` | Optional n8n workflow for 15-minute inbox polling and weekly Sunday `SPAM` cleanup. |
| `.env.example` & `requirements.txt` | Environment configuration template and pinned minimum Python dependencies. |

---

## Quick Start

### 1. Configure Environment

```bash
cp .env.example .env
```

Set `GMAIL_USER` and `GMAIL_APP_PASSWORD` (16-character Google App Password) in `.env`, along with optional thresholds (`DELETE_THRESHOLD=0.90`, `REVIEW_THRESHOLD=0.60`, `CHECK_INTERVAL_SECONDS=60`).

### 2. Run with Docker Compose

```bash
docker compose up --build
```

### 3. Or Run Locally

```bash
pip install -r requirements.txt
python train_model.py --data spam_dataset.csv
uvicorn api:app --host 0.0.0.0 --port 8000 &
NLP_API_URL=http://localhost:8000/predict python gmail_worker.py
```

Open `http://localhost:8000/` to test emails interactively and view live filter logs.

---

## API Reference

| Endpoint | Method | Purpose |
| :--- | :--- | :--- |
| `/` | `GET` | Interactive web dashboard for testing messages and viewing the last 10 logs. |
| `/health` | `GET` | Service and model readiness check (`{"status": "ok", "model_loaded": true}`). |
| `/predict` | `POST` | Classifies `{subject, body, sender}` and returns `{label, spam_probability, action, top_triggers}`. |
| `/logs` | `GET` | Returns prediction history from `filter_logs.csv`. |
| `/feedback` | `POST` | Appends `{label, message}` (`ham` \| `spam`) to `feedback.csv` for retraining. |

---

## Retraining with Feedback

```bash
python train_model.py --data spam_dataset.csv --feedback feedback.csv --out spam_filter_pipeline.joblib
```

---

## Planned Improvements

- Expand training benchmarks to large public email/SMS corpora (e.g., Enron-Spam) and publish cross-validated precision, recall, and ROC-AUC metrics.
- Add automated `pytest` coverage for `clean_text()`, `TextStatsExtractor`, and FastAPI `/predict` and `/feedback` endpoints.

---

## Author & Credits

Built and maintained by **Minhajul Khan** ([mkt9319@gmail.com](mailto:mkt9319@gmail.com)).