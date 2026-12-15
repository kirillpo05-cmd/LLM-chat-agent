import json
import uuid

import pytest

import app as chat_app
import llm_processor


@pytest.fixture
def client():
    chat_app._sessions.clear()
    return chat_app.app.test_client()


@pytest.fixture
def fake_model(monkeypatch, reply):
    """Replace the local model: answers with the given reply and records the prompts."""
    prompts = []
    answer = {"value": reply(has_question=True, question_type="knowledge", question_answer="Canberra.")}

    def fake_call(self, system_prompt, user_prompt):
        prompts.append(user_prompt)
        return dict(answer["value"]) if answer["value"] is not None else None

    monkeypatch.setattr(llm_processor.LLMProcessor, "_call_ollama", fake_call)
    monkeypatch.setattr(llm_processor, "LLM_PROVIDERS", ["ollama"])  # read by new sessions
    monkeypatch.setattr(chat_app.config, "LLM_PROVIDERS", ["ollama"])
    return {"prompts": prompts, "answer": answer}


def send(client, message, session_id, sender="User A"):
    return client.post("/send", json={"session_id": session_id, "sender": sender, "message": message})


def new_session():
    return str(uuid.uuid4())


def test_send_returns_annotation(client, fake_model):
    response = send(client, "What is the capital of Australia?", new_session())
    data = response.get_json()
    assert response.status_code == 200
    assert data["status"] == "ok"
    assert data["annotation"]["question_answer"] == "Canberra."


def test_send_reports_unavailable_model(client, fake_model):
    fake_model["answer"]["value"] = None
    data = send(client, "Hello?", new_session()).get_json()
    assert data["status"] == "unavailable"
    assert data["annotation"]["question"] is False


def test_current_message_is_sent_once(client, fake_model):
    session = new_session()
    send(client, "First message", session)
    send(client, "Second message", session, sender="User B")
    prompt = fake_model["prompts"][-1]
    assert prompt.count("Second message") == 1
    assert "User A: First message" in prompt


def test_sessions_do_not_share_history(client, fake_model):
    send(client, "Secret plan for tab one", new_session())
    send(client, "Hello from tab two", new_session())
    assert "Secret plan" not in fake_model["prompts"][-1]


def test_reset_clears_only_its_session(client, fake_model):
    first, second = new_session(), new_session()
    send(client, "Kept message", first)
    send(client, "Dropped message", second)
    client.post("/reset", json={"session_id": second})
    send(client, "Next", first)
    send(client, "Next", second)
    assert "Kept message" in fake_model["prompts"][-2]
    assert "Dropped message" not in fake_model["prompts"][-1]


@pytest.mark.parametrize("payload", [
    {},
    {"sender": "User A", "message": "Hi"},  # no session
    {"session_id": "bad id!", "sender": "User A", "message": "Hi"},
    {"session_id": str(uuid.uuid4()), "sender": "User A", "message": "   "},
    {"session_id": str(uuid.uuid4()), "sender": "", "message": "Hi"},
    {"session_id": str(uuid.uuid4()), "sender": "User A", "message": "x" * 5000},
])
def test_bad_requests_are_rejected(client, fake_model, payload):
    assert client.post("/send", json=payload).status_code == 400


def test_old_sessions_are_dropped(client, fake_model, monkeypatch):
    monkeypatch.setattr(chat_app, "MAX_SESSIONS", 3)
    ids = [new_session() for _ in range(5)]
    for session_id in ids:
        send(client, "Hi", session_id)
    assert list(chat_app._sessions) == ids[-3:]


@pytest.mark.parametrize("state", ["unavailable", "missing", "ready", "not_loaded"])
def test_status_reports_ollama_state(client, monkeypatch, state):
    monkeypatch.setattr(chat_app.config, "LLM_PROVIDERS", ["ollama"])
    monkeypatch.setattr(chat_app, "ollama_status", lambda: state)
    assert client.get("/status").get_json()["state"] == state


def test_status_for_cloud_only(client, monkeypatch):
    monkeypatch.setattr(chat_app.config, "LLM_PROVIDERS", ["openrouter"])
    data = client.get("/status").get_json()
    assert data["state"] == "cloud" and data["model"] is None


def test_warmup_loads_model_once(client, monkeypatch):
    calls = []
    monkeypatch.setattr(chat_app.config, "LLM_PROVIDERS", ["ollama"])
    monkeypatch.setattr(chat_app, "ollama_status", lambda: "not_loaded")
    monkeypatch.setattr(chat_app, "warm_up_ollama", lambda: calls.append(1))
    monkeypatch.setattr(chat_app, "_warm_up_thread", None)
    client.post("/warmup")
    chat_app._warm_up_thread.join(timeout=2)
    assert calls == [1]


def test_ollama_status_when_not_running():
    # Network is blocked in tests, which looks like Ollama not running.
    assert llm_processor.ollama_status() == "unavailable"


def test_ollama_status_detects_model(monkeypatch):
    class Response:
        def __init__(self, data):
            self._data = data

        def raise_for_status(self):
            pass

        def json(self):
            return self._data

    model = llm_processor.OLLAMA_MODEL
    pages = {"/api/tags": {"models": [{"name": model}]}, "/api/ps": {"models": []}}
    monkeypatch.setattr(llm_processor.requests, "get", lambda url, timeout: Response(pages[url[url.index("/api"):]]))
    assert llm_processor.ollama_status() == "not_loaded"
    pages["/api/ps"] = {"models": [{"name": model}]}
    assert llm_processor.ollama_status() == "ready"
    pages["/api/tags"] = {"models": [{"name": "other:1b"}]}
    assert llm_processor.ollama_status() == "missing"


def read_stream(response):
    return [json.loads(line) for line in response.get_data(as_text=True).splitlines() if line.strip()]


def test_send_stream_ends_with_final(client, fake_model, monkeypatch):
    def fake_stream(self, system_prompt, user_prompt):
        fake_model["prompts"].append(user_prompt)
        yield "partial", {"question_answer": "Canb"}
        return dict(fake_model["answer"]["value"])

    monkeypatch.setattr(llm_processor.LLMProcessor, "_stream_ollama", fake_stream)
    events = read_stream(client.post("/send_stream", json={
        "session_id": new_session(), "sender": "User A", "message": "What is the capital of Australia?"}))
    assert events[0] == {"type": "partial", "question_answer": "Canb"}
    assert events[-1]["type"] == "final" and events[-1]["status"] == "ok"
    assert events[-1]["annotation"]["question_answer"] == "Canberra."


def test_send_stream_rejects_bad_request(client):
    assert client.post("/send_stream", json={"message": "hi"}).status_code == 400


def test_small_talk_needs_no_model(client, fake_model):
    data = send(client, "спасибо", new_session()).get_json()
    assert data["provider"] == "router" and data["status"] == "ok"
    assert fake_model["prompts"] == []


def test_status_when_gemini_comes_first(client, monkeypatch):
    monkeypatch.setattr(chat_app.config, "LLM_PROVIDERS", ["gemini", "ollama"])
    monkeypatch.setattr(chat_app.config, "GEMINI_MODEL", "gemini-test")
    monkeypatch.setattr(chat_app, "ollama_status", lambda: pytest.fail("the local fallback must not be checked"))
    data = client.get("/status").get_json()
    assert data["state"] == "cloud" and data["model"] == "gemini-test"
    # The fallback model is not loaded in advance.
    assert client.post("/warmup").get_json()["state"] == "cloud"
