import email
from email.header import decode_header
import imaplib
import json
import os
import time
import urllib.request

IMAP_HOST = os.getenv("IMAP_HOST", "imap.gmail.com")
GMAIL_USER = os.getenv("GMAIL_USER", "")
GMAIL_APP_PASSWORD = os.getenv("GMAIL_APP_PASSWORD", "")
API_URL = os.getenv("NLP_API_URL", "http://nlp-api:8000/predict")
CHECK_INTERVAL = int(os.getenv("CHECK_INTERVAL_SECONDS", "60"))


def decode_mime_header(value: str | None) -> str:
    if not value:
        return ""
    parts = decode_header(value)
    decoded = []
    for part, charset in parts:
        if isinstance(part, bytes):
            decoded.append(part.decode(charset or "utf-8", errors="replace"))
        else:
            decoded.append(part)
    return "".join(decoded)


def extract_body(msg: email.message.Message) -> str:
    if msg.is_multipart():
        for part in msg.walk():
            ctype = part.get_content_type()
            disp = str(part.get("Content-Disposition", ""))
            if ctype == "text/plain" and "attachment" not in disp:
                payload = part.get_payload(decode=True)
                if payload:
                    charset = part.get_content_charset() or "utf-8"
                    return payload.decode(charset, errors="replace")
        return ""
    payload = msg.get_payload(decode=True)
    if not payload:
        return ""
    charset = msg.get_content_charset() or "utf-8"
    return payload.decode(charset, errors="replace")


def call_nlp_api(subject: str, body: str, sender: str) -> dict:
    data = json.dumps({"subject": subject, "body": body, "sender": sender}).encode("utf-8")
    req = urllib.request.Request(
        API_URL,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def process_inbox():
    if not GMAIL_USER or not GMAIL_APP_PASSWORD or "your.email@gmail.com" in GMAIL_USER:
        print("[Worker] Waiting for GMAIL_USER and GMAIL_APP_PASSWORD in .env...")
        return

    with imaplib.IMAP4_SSL(IMAP_HOST) as mail:
        mail.login(GMAIL_USER, GMAIL_APP_PASSWORD)
        mail.select("INBOX")

        status, messages = mail.search(None, "UNSEEN")
        if status != "OK" or not messages[0]:
            print("[Worker] No unread emails.")
            return

        msg_ids = messages[0].split()
        print(f"[Worker] Checking {len(msg_ids)} unread email(s)...")

        for msg_id in msg_ids:
            _, msg_data = mail.fetch(msg_id, "(RFC822)")
            raw_email = msg_data[0][1]
            msg = email.message_from_bytes(raw_email)

            subject = decode_mime_header(msg.get("Subject"))
            sender = decode_mime_header(msg.get("From"))
            body = extract_body(msg)[:4000]

            result = call_nlp_api(subject, body, sender)
            action = result.get("action", "keep")
            prob = result.get("spam_probability", 0.0)

            print(f"[Worker] '{subject[:50]}' -> {action.upper()} ({prob*100:.1f}%)")

            if action == "delete":
                # Move to Trash / delete from INBOX
                mail.copy(msg_id, "[Gmail]/Trash")
                mail.store(msg_id, "+FLAGS", "\\Deleted")
            elif action == "review":
                # Move suspicious email to Spam folder
                mail.copy(msg_id, "[Gmail]/Spam")
                mail.store(msg_id, "+FLAGS", "\\Deleted")

        mail.expunge()


def main():
    print(f"[Worker] Started Gmail NLP Filter Worker (API: {API_URL})")
    while True:
        try:
            process_inbox()
        except Exception as exc:
            print(f"[Worker] Error: {exc}")
        time.sleep(CHECK_INTERVAL)


if __name__ == "__main__":
    main()