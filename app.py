import json
import re
import threading
from collections import OrderedDict

from flask import Flask, Response, jsonify, render_template, request, stream_with_context

import config
from annotation_renderer import AnnotationRenderer
from context_window import ContextWindowBuilder
from llm_processor import LLMProcessor, ollama_status, warm_up_ollama
from preprocessing import MessagePreprocessor

app = Flask(__name__)

preprocessor = MessagePreprocessor()
annotation_renderer = AnnotationRenderer()

# Each browser tab is its own conversation. Old sessions are dropped beyond this limit.
MAX_SESSIONS = 50
MAX_MESSAGE_LENGTH = 4000
SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9-]{8,64}$")


class ChatSession:
    """One conversation: its message history and the terms already explained."""

    def __init__(self):
        self.context = ContextWindowBuilder()
        self.llm = LLMProcessor()
        # Messages of one conversation must be analyzed one at a time, in order.
        self.lock = threading.Lock()


_sessions: "OrderedDict[str, ChatSession]" = OrderedDict()
_sessions_lock = threading.Lock()

_warm_up_thread = None
_warm_up_lock = threading.Lock()


def get_session(session_id: str) -> ChatSession:
    with _sessions_lock:
        session = _sessions.get(session_id)
        if session is None:
            session = _sessions[session_id] = ChatSession()
            while len(_sessions) > MAX_SESSIONS:
                _sessions.popitem(last=False)  # least recently used
        else:
            _sessions.move_to_end(session_id)
        return session


def _bad_request(message: str):
    return jsonify({"error": message}), 400


def _session_id_from(data: dict):
    session_id = data.get("session_id")
    if isinstance(session_id, str) and SESSION_ID_PATTERN.match(session_id):
        return session_id
    return None


def _uses_ollama() -> bool:
    """True if the local model is the main one. As a fallback after a cloud model it is
    not loaded in advance, so it does not take memory while the cloud model answers."""
    return bool(config.LLM_PROVIDERS) and config.LLM_PROVIDERS[0] == "ollama"


def _main_model():
    if _uses_ollama():
        return config.OLLAMA_MODEL
    if config.LLM_PROVIDERS and config.LLM_PROVIDERS[0] == "gemini":
        return config.GEMINI_MODEL
    return None


def _warming_up() -> bool:
    return _warm_up_thread is not None and _warm_up_thread.is_alive()


def _model_state() -> str:
    """State shown in the chat header (see templates/index.html)."""
    if not _uses_ollama():
        return "cloud"
    state = ollama_status()
    # The model is in memory before warm-up has finished reading the prompt.
    if state in ("not_loaded", "ready") and _warming_up():
        return "loading"
    return state


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/status", methods=["GET"])
def status():
    return jsonify({
        "state": _model_state(),
        "model": _main_model(),
        "providers": config.LLM_PROVIDERS,
    })


@app.route("/warmup", methods=["POST"])
def warmup():
    """Start loading the local model in the background, so the first message is fast."""
    global _warm_up_thread
    if _uses_ollama() and ollama_status() == "not_loaded":
        with _warm_up_lock:
            if not _warming_up():
                _warm_up_thread = threading.Thread(target=warm_up_ollama, daemon=True)
                _warm_up_thread.start()
    return status()


@app.route("/reset", methods=["POST"])
def reset():
    session_id = _session_id_from(request.get_json(silent=True) or {})
    if session_id is None:
        return _bad_request("A valid session_id is required.")
    with _sessions_lock:
        _sessions.pop(session_id, None)
    return jsonify({"status": "ok"})


def _parse_message_request():
    """Returns (session_id, sender, message, None) or (None, None, None, error response)."""
    data = request.get_json(silent=True) or {}
    session_id = _session_id_from(data)
    sender = data.get("sender")
    message = data.get("message")

    if session_id is None:
        return None, None, None, _bad_request("A valid session_id is required.")
    if not isinstance(sender, str) or not sender.strip():
        return None, None, None, _bad_request("sender must be a non-empty string.")
    if not isinstance(message, str) or not message.strip():
        return None, None, None, _bad_request("message must be a non-empty string.")
    if len(message) > MAX_MESSAGE_LENGTH:
        return None, None, None, _bad_request(f"message is longer than {MAX_MESSAGE_LENGTH} characters.")
    return session_id, sender, message, None


def _start_analysis(session: ChatSession, sender: str, message: str) -> list:
    """Add the message to the history and return the context to analyze.

    The caller must hold session.lock.
    """
    processed = preprocessor.process(message)
    # Build the context from earlier messages only, then add this one to the history.
    context = session.context.build_context(processed, sender)
    session.context.add_message(sender, message)
    return context


def _final_payload(llm_result: dict, provider) -> dict:
    return {
        "annotation": annotation_renderer.render(llm_result),
        # "unavailable" means no provider answered, so the annotation is empty.
        # Other values: a provider name, "router" (small talk) or "cache".
        "status": "ok" if provider else "unavailable",
        "provider": provider,
    }


@app.route("/send", methods=["POST"])
def send():
    session_id, sender, message, error = _parse_message_request()
    if error:
        return error
    session = get_session(session_id)
    with session.lock:
        context = _start_analysis(session, sender, message)
        llm_result = session.llm.analyze(context)
        provider = session.llm.last_provider
    return jsonify(_final_payload(llm_result, provider))


@app.route("/send_stream", methods=["POST"])
def send_stream():
    """Like /send, but streams the answer as it is written.

    Response: one JSON object per line. {"type": "partial", "question_answer": ...,
    "complex_content_answer": ...} while the local model writes (a preview), then
    {"type": "final", ...} with the same fields as /send.
    """
    session_id, sender, message, error = _parse_message_request()
    if error:
        return error
    session = get_session(session_id)

    def events():
        with session.lock:
            context = _start_analysis(session, sender, message)
            llm_result = None
            for kind, payload in session.llm.analyze_stream(context):
                if kind == "partial":
                    yield json.dumps({"type": "partial", **payload}, ensure_ascii=False) + "\n"
                else:
                    llm_result = payload
            provider = session.llm.last_provider
        final = {"type": "final", **_final_payload(llm_result, provider)}
        yield json.dumps(final, ensure_ascii=False) + "\n"

    return Response(stream_with_context(events()), mimetype="application/x-ndjson")


if __name__ == "__main__":
    # Only this computer can reach the app. Debug mode is off unless FLASK_DEBUG=1.
    app.run(host="127.0.0.1", port=5000, debug=config.FLASK_DEBUG, threaded=True)
