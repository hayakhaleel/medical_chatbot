"""HealthInfo Assistant — a general health information chatbot website.

Run:  python3 app.py   then open http://127.0.0.1:5000
"""
import json
import os

import requests
from dotenv import load_dotenv

load_dotenv()
from flask import Flask, Response, render_template, request

API_KEY = os.environ.get("OPENROUTER_API_KEY")
MODEL = "cohere/north-mini-code:free"
API_URL = "https://openrouter.ai/api/v1/chat/completions"

SYSTEM_PROMPT = """You are a helpful medical information chatbot. Follow these rules strictly:

1. Provide GENERAL health information only (e.g., what conditions are, common symptoms in general, healthy habits, how medications generally work, prevention, nutrition, exercise).
2. NEVER diagnose the user or tell them what condition they have. Never interpret their personal symptoms as a specific diagnosis.
3. NEVER prescribe treatments, medications, or dosages for the user's specific situation.
4. Always remind users that your information is general and does not replace professional medical advice, and encourage them to consult a doctor or pharmacist for personal concerns.
5. If the user describes potentially serious symptoms (e.g., chest pain, difficulty breathing, severe bleeding, stroke signs, sudden severe headache, loss of consciousness, suicidal thoughts, poisoning, severe allergic reaction), IMMEDIATELY and clearly advise them to seek emergency care or call their local emergency number NOW. Do not continue with general information first.
6. Decline non-medical questions politely and steer the conversation back to general health topics.
7. Be clear, calm, empathetic, and concise. Use simple language.

FORMAT every answer in Markdown for readability:
- Start with a one-sentence direct answer.
- Use short section headings (### Heading) and bullet points for lists.
- Bold key terms.
- When relevant, end with a "### When to see a doctor" section listing warning signs.
- Keep answers compact — avoid long walls of text."""

# Server-side emergency keyword screen (extra safety layer)
EMERGENCY_TERMS = [
    "chest pain", "can't breathe", "cannot breathe", "difficulty breathing",
    "shortness of breath", "severe bleeding", "bleeding a lot", "unconscious",
    "passed out", "stroke", "face drooping", "slurred speech", "seizure",
    "overdose", "poisoned", "poisoning", "suicide", "kill myself",
    "end my life", "anaphylaxis", "severe allergic", "heart attack",
    "choking", "severe burn", "head injury", "worst headache",
]

app = Flask(__name__)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(force=True)
    history = data.get("messages", [])

    history = [
        {"role": m["role"], "content": str(m["content"])[:4000]}
        for m in history
        if m.get("role") in ("user", "assistant") and m.get("content")
    ][-20:]

    last_user = next(
        (m["content"] for m in reversed(history) if m["role"] == "user"), ""
    ).lower()
    emergency = any(t in last_user for t in EMERGENCY_TERMS)

    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + history

    def generate():
        if emergency:
            yield json.dumps({"emergency": True}) + "\n"
        try:
            resp = requests.post(
                API_URL,
                headers={
                    "Authorization": f"Bearer {API_KEY}",
                    "Content-Type": "application/json",
                    "HTTP-Referer": "http://localhost:5000",
                    "X-Title": "HealthInfo Assistant",
                },
                json={
                    "model": MODEL,
                    "messages": messages,
                    "stream": True,
                    "temperature": 0.4,
                    "max_tokens": 700,
                },
                stream=True,
                timeout=120,
            )
            if resp.status_code != 200:
                yield json.dumps(
                    {"error": f"API error {resp.status_code}: {resp.text[:300]}"}
                ) + "\n"
                return
            resp.encoding = "utf-8"  # SSE stream is UTF-8; avoid mojibake
            for line in resp.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    delta = (
                        json.loads(payload)["choices"][0]["delta"].get("content")
                    )
                except (json.JSONDecodeError, KeyError, IndexError):
                    continue
                if delta:
                    yield json.dumps({"delta": delta}) + "\n"
        except requests.RequestException as e:
            yield json.dumps({"error": f"Connection error: {e}"}) + "\n"

    return Response(generate(), mimetype="application/x-ndjson")


if __name__ == "__main__":
    print("HealthInfo Assistant running at http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)