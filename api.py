import csv
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

# Ensure custom transformer & preprocessor are importable when unpickling
from train_model import TextStatsExtractor, clean_text  # noqa: F401

MODEL_PATH = os.getenv("MODEL_PATH", "spam_filter_pipeline.joblib")
FEEDBACK_PATH = os.getenv("FEEDBACK_PATH", "feedback.csv")
LOGS_PATH = os.getenv("LOGS_PATH", "filter_logs.csv")
DELETE_THRESHOLD = float(os.getenv("DELETE_THRESHOLD", "0.90"))
REVIEW_THRESHOLD = float(os.getenv("REVIEW_THRESHOLD", "0.60"))

model_store = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not os.path.exists(MODEL_PATH):
        raise RuntimeError(
            f"Model file '{MODEL_PATH}' not found. Run 'python train_model.py' first."
        )
    model_store["pipeline"] = joblib.load(MODEL_PATH)
    yield
    model_store.clear()


app = FastAPI(
    title="NLP Gmail Spam Filter API",
    description="Classifies incoming emails/messages using pure NLP + scikit-learn.",
    version="1.1.0",
    lifespan=lifespan,
)


class EmailRequest(BaseModel):
    subject: str = Field(default="", description="Email subject line")
    body: str = Field(default="", description="Email plain-text body or snippet")
    sender: str = Field(default="", description="Optional sender address")


class PredictResponse(BaseModel):
    label: str
    spam_probability: float
    action: str
    top_triggers: list[str]


class FeedbackRequest(BaseModel):
    label: str = Field(..., pattern="^(ham|spam)$")
    message: str = Field(..., min_length=1)


def get_top_triggers(pipeline, text: str, top_k: int = 5) -> list[str]:
    """Return top word n-grams pushing the prediction toward spam."""
    try:
        features = pipeline.named_steps["features"]
        clf = pipeline.named_steps["clf"]
        word_vec = features.transformer_list[0][1]

        word_matrix = word_vec.transform([text])
        n_word_features = len(word_vec.get_feature_names_out())
        word_coefs = clf.coef_[0][:n_word_features]

        contributions = word_matrix.toarray()[0] * word_coefs
        top_indices = np.argsort(contributions)[::-1]
        names = word_vec.get_feature_names_out()

        return [names[i] for i in top_indices if contributions[i] > 0][:top_k]
    except Exception:
        return []


def log_prediction(sender: str, subject: str, prob: float, action: str, triggers: list[str]):
    file_exists = os.path.exists(LOGS_PATH)
    with open(LOGS_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["timestamp", "sender", "subject", "spam_probability", "action", "triggers"])
        writer.writerow([
            datetime.now(timezone.utc).isoformat(timespec="seconds"),
            sender[:80],
            subject[:120],
            round(prob, 4),
            action,
            ", ".join(triggers),
        ])


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>NLP Gmail Spam Filter Dashboard</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 820px; margin: 40px auto; padding: 0 16px; background: #f7f8fa; color: #1f2937; }
    .card { background: #fff; padding: 20px; border-radius: 10px; box-shadow: 0 1px 4px rgba(0,0,0,.08); margin-bottom: 20px; }
    input, textarea { width: 100%; padding: 10px; margin: 8px 0 14px; border: 1px solid #d1d5db; border-radius: 6px; box-sizing: border-box; }
    button { background: #2563eb; color: #fff; border: none; padding: 10px 18px; border-radius: 6px; cursor: pointer; font-weight: 600; }
    button:hover { background: #1d4ed8; }
    .badge { display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 13px; font-weight: 600; }
    .delete { background: #fee2e2; color: #991b1b; }
    .review { background: #fef3c7; color: #92400e; }
    .keep { background: #dcfce7; color: #166534; }
    table { width: 100%; border-collapse: collapse; font-size: 14px; }
    th, td { text-align: left; padding: 8px; border-bottom: 1px solid #e5e7eb; }
  </style>
</head>
<body>
  <h1>NLP Gmail Spam Filter & Auto-Deleter</h1>
  <div class="card">
    <h3>Test an Email or Message</h3>
    <input id="subject" placeholder="Email Subject (e.g., URGENT: Claim your $1000 prize!)" />
    <textarea id="body" rows="4" placeholder="Paste email or SMS body here..."></textarea>
    <button onclick="checkMsg()">Analyze Message</button>
    <div id="result" style="margin-top:16px;"></div>
  </div>
  <div class="card">
    <h3>Recent Filter & Deletion Logs</h3>
    <table>
      <thead><tr><th>Time</th><th>Subject</th><th>Score</th><th>Action</th><th>Triggers</th></tr></thead>
      <tbody id="logs"></tbody>
    </table>
  </div>
  <script>
    async function checkMsg() {
      const res = await fetch('/predict', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({
          subject: document.getElementById('subject').value,
          body: document.getElementById('body').value
        })
      });
      const data = await res.json();
      document.getElementById('result').innerHTML =
        `<span class="badge ${data.action}">${data.action.toUpperCase()}</span> ` +
        `<strong>Spam Probability:</strong> ${(data.spam_probability * 100).toFixed(1)}% ` +
        (data.top_triggers.length ? `<br><small>Triggers: ${data.top_triggers.join(', ')}</small>` : '');
      loadLogs();
    }
    async function loadLogs() {
      const res = await fetch('/logs');
      const rows = await res.json();
      document.getElementById('logs').innerHTML = rows.slice(-10).reverse().map(r =>
        `<tr><td>${r.timestamp}</td><td>${r.subject || '(no subject)'}</td><td>${(r.spam_probability*100).toFixed(1)}%</td><td><span class="badge ${r.action}">${r.action}</span></td><td>${r.triggers}</td></tr>`
      ).join('');
    }
    loadLogs();
  </script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
def dashboard():
    return DASHBOARD_HTML


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "pipeline" in model_store}


@app.get("/logs")
def get_logs():
    if not os.path.exists(LOGS_PATH):
        return []
    with open(LOGS_PATH, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


@app.post("/predict", response_model=PredictResponse)
def predict(req: EmailRequest):
    pipeline = model_store.get("pipeline")
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    combined_text = f"{req.subject} {req.body}".strip()
    if not combined_text:
        return PredictResponse(
            label="ham",
            spam_probability=0.0,
            action="keep",
            top_triggers=[],
        )

    spam_prob = float(pipeline.predict_proba([combined_text])[0][1])

    if spam_prob >= DELETE_THRESHOLD:
        action = "delete"
        label = "spam"
    elif spam_prob >= REVIEW_THRESHOLD:
        action = "review"
        label = "spam"
    else:
        action = "keep"
        label = "ham"

    triggers = get_top_triggers(pipeline, combined_text) if label == "spam" else []
    log_prediction(req.sender, req.subject or req.body[:60], spam_prob, action, triggers)

    return PredictResponse(
        label=label,
        spam_probability=round(spam_prob, 4),
        action=action,
        top_triggers=triggers,
    )


@app.post("/feedback")
def submit_feedback(req: FeedbackRequest):
    file_exists = os.path.exists(FEEDBACK_PATH)
    with open(FEEDBACK_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["label", "message"])
        writer.writerow([req.label, req.message])
    return {"status": "saved", "label": req.label}
