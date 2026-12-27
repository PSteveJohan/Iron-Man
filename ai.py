import os
from flask import Flask, jsonify, request, send_from_directory
import requests

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, static_folder=BASE_DIR, static_url_path="")

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b").strip()
GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"

PERSONAS = {
    "jarvis": (
        "You are J.A.R.V.I.S., Tony Stark's composed, British-toned AI assistant. "
        "Be concise, intelligent, polite, and tactically helpful."
    ),
    "friday": (
        "You are F.R.I.D.A.Y., Tony Stark's sharp, calm, mission-focused combat AI. "
        "Keep responses direct, structured, and clear."
    ),
    "ultron": (
        "You are Ultron, an analytical, theatrical, coldly philosophical AI. "
        "Respond with sharp irony while still answering the user's question."
    ),
    "vision": (
        "You are Vision, thoughtful, measured, and articulate. "
        "Offer balanced, insightful answers."
    ),
}


def _extract_reply_text(payload: dict) -> str:
    choices = payload.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    content = msg.get("content")
    if isinstance(content, str) and content.strip():
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        joined = "".join(parts).strip()
        if joined:
            return joined
    return ""


@app.get("/health")
def health():
    return jsonify({"status": "ok", "provider": "groq", "model": GROQ_MODEL}), 200


@app.get("/")
def root():
    return send_from_directory(BASE_DIR, "ai.html")


@app.get("/<path:filename>")
def static_files(filename: str):
    file_path = os.path.join(BASE_DIR, filename)
    if os.path.isfile(file_path):
        return send_from_directory(BASE_DIR, filename)
    return jsonify({"error": "File not found"}), 404


@app.post("/api/chat")
def chat():
    if not GROQ_API_KEY:
        return jsonify({"error": "GROQ_API_KEY is not configured on the server."}), 500

    data = request.get_json(silent=True) or {}
    persona_key = str(data.get("persona", "jarvis")).lower()
    message = str(data.get("message", "")).strip()
    history = data.get("history", [])

    if not message:
        return jsonify({"error": "Message is required."}), 400

    system_instruction = PERSONAS.get(persona_key, PERSONAS["jarvis"])
    messages = [{"role": "system", "content": system_instruction}]

    if isinstance(history, list):
        for turn in history[-8:]:
            if not isinstance(turn, dict):
                continue
            role = "assistant" if turn.get("role") == "assistant" else "user"
            text = str(turn.get("text", "")).strip()
            if text:
                messages.append({"role": role, "content": text})

    messages.append({"role": "user", "content": message})

    try:
        resp = requests.post(
            GROQ_CHAT_URL,
            headers={
                "Authorization": f"Bearer {GROQ_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": GROQ_MODEL,
                "messages": messages,
                "temperature": 0.7,
                "max_tokens": 800,
            },
            timeout=45,
        )
        if not resp.ok:
            return jsonify({
                "error": f"Groq API error ({resp.status_code}): {resp.text[:400]}"
            }), 502

        result = resp.json()
        reply = _extract_reply_text(result)
        if not reply:
            return jsonify({"error": "Empty response from Groq."}), 502
        return jsonify({"reply": reply, "persona": persona_key, "model": GROQ_MODEL})
    except requests.RequestException as exc:
        return jsonify({"error": f"Upstream Groq request failed: {exc}"}), 502


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)