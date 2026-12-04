# MailGuard NLP

**MailGuard NLP** is a self-hosted, real-time Gmail spam filtering and auto-deletion system powered by **scikit-learn**, **FastAPI**, and **Python IMAP**—with Docker Compose deployment and an optional n8n workflow.

Instead of relying on external LLM APIs, MailGuard NLP combines word and character TF-IDF n-grams with behavioral text signals in a unified `scikit-learn` pipeline to score incoming emails, explain top spam triggers, and automatically route or delete high-confidence spam.

## Key Features

* **Hybrid NLP Pipeline (`FeatureUnion`)**: Combines word n-grams `(1, 2)`, character n-grams `(3, 5)`, and 5 engineered behavioral features (character length, uppercase ratio, digit count, exclamation count, and URL count) with a balanced Logistic Regression classifier.

* **Smart Text Normalization**: Preserves spam signals by replacing URLs (`urltoken`), emails (`emailtoken`), currency values (`moneytoken`), and phone/long numbers (`phonetoken`) before stripping punctuation.

* **3-Tier Confidence Routing**:

  * **Delete (`>= 0.90`)**: Moves high-confidence spam directly to `[Gmail]/Trash`.

  * **Review (`0.60 – 0.89`)**: Moves suspicious emails to `[Gmail]/Spam` for manual review.

  * **Keep (`< 0.60`)**: Leaves legitimate (`ham`) emails untouched in `INBOX`.

* **Explainable Predictions**: Returns the top 5 word n-gram triggers pushing each prediction toward spam.

* **FastAPI Service & Live Dashboard**: Includes a built-in web UI at `http://localhost:8000/` to test messages interactively and inspect recent filter logs.

* **Feedback Loop for Retraining**: Collects user corrections (`ham` / `spam`) via `POST /feedback` into `feedback.csv`, which automatically merges into training when re-running `train_model.py`.

* **Zero-OAuth IMAP Worker + Optional n8n Workflow**: Polls unread Gmail messages using a standard Gmail App Password (`gmail_worker.py`), or integrates with `n8n_gmail_nlp_filter.json`.

## Project Structure

| File | Description | 
| ----- | ----- | 
| `train_model.py` | Preprocesses data, trains a `MultinomialNB` baseline and the hybrid `FeatureUnion` + `LogisticRegression` pipeline, and exports `spam_filter_pipeline.joblib`. | 
| `api.py` | FastAPI service exposing `/predict`, `/logs`, `/feedback`, `/health`, and the web dashboard at `/`. | 
| `gmail_worker.py` | Background IMAP worker that polls `INBOX` for `UNSEEN` emails, scores them via `api.py`, and moves spam to Trash or Spam. | 
| `spam_dataset.csv` | Starter labeled dataset (135 messages: 75 `ham`, 60 `spam`). | 
| `requirements.txt` | Python dependencies (`scikit-learn`, `pandas`, `numpy`, `joblib`, `fastapi`, `uvicorn`, `pydantic`). | 
| `Dockerfile` | Builds the `python:3.11-slim` image and trains the model at build time. | 
| `docker-compose.yml` | Orchestrates the `nlp-api` and `gmail-worker` containers with persistent CSV volumes. | 
| `.env.example` | Environment variable template for Gmail credentials, polling interval, and score thresholds. | 
| `n8n_gmail_nlp_filter.json` | Optional n8n workflow for 15-minute inbox polling and weekly Sunday cleanup of the `SPAM` label. | 

## Quick Start

### 1. Configure Environment Variables

Copy `.env.example` to `.env` and add your Gmail address and 16-character Google App Password (generated under **Google Account → Security → 2-Step Verification → App passwords**):

```
cp .env.example .env

```

```
GMAIL_USER=your.email@gmail.com
GMAIL_APP_PASSWORD=xxxx-xxxx-xxxx-xxxx
CHECK_INTERVAL_SECONDS=60
DELETE_THRESHOLD=0.90
REVIEW_THRESHOLD=0.60

```

### 2. Run with Docker Compose (Recommended)

```
docker compose up --build

```

This starts both `nlp-api` (port `8000`) and `gmail-worker`, and mounts `feedback.csv` and `filter_logs.csv` for persistence.

### 3. Or Run Locally Without Docker

```
pip install -r requirements.txt
python train_model.py --data spam_dataset.csv
uvicorn api:app --host 0.0.0.0 --port 8000 &
NLP_API_URL=http://localhost:8000/predict python gmail_worker.py

```

Open `http://localhost:8000/` in your browser to test emails and monitor live filter logs.

## API Reference

| Endpoint | Method | Description | 
| ----- | ----- | ----- | 
| `/` | `GET` | Interactive web dashboard for testing messages and viewing recent logs. | 
| `/health` | `GET` | Health check returning `{"status": "ok", "model_loaded": true}`. | 
| `/predict` | `POST` | Classifies `{ "subject": "...", "body": "...", "sender": "..." }` and returns `label`, `spam_probability`, `action`, and `top_triggers`. | 
| `/logs` | `GET` | Returns recorded prediction logs from `filter_logs.csv`. | 
| `/feedback` | `POST` | Saves `{ "label": "ham" | "spam", "message": "..." }` to `feedback.csv` for future retraining. | 

### Example Prediction Request

```
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "subject": "URGENT: Claim your $1,000 prize!",
    "body": "Click http://bit.ly/win-now to verify your account immediately.",
    "sender": "promo@example.com"
  }'

```

## Retraining with User Feedback

As you submit corrections through `POST /feedback`, they are stored in `feedback.csv`. To retrain the pipeline with both `spam_dataset.csv` and your feedback data:

```
python train_model.py --data spam_dataset.csv --feedback feedback.csv --out spam_filter_pipeline.joblib

```

## Optional: n8n Integration

If you prefer visual workflow automation over `gmail_worker.py`, import `n8n_gmail_nlp_filter.json` into n8n. The workflow:

1. Polls unread `INBOX` emails every 15 minutes.

2. Sends each email to `http://nlp-api:8000/predict` (use `http://localhost:8000/predict` if running n8n outside Docker).

3. Routes `delete` actions to Gmail delete and `review` actions to the `SPAM` label.

4. Runs a weekly Sunday cleanup to purge messages in `SPAM`.


## Author & Credits

Built and maintained by **Minhajul Khan** ([mkt9319@gmail.com](mailto:mkt9319@gmail.com)).