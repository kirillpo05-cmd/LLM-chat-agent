import json

import llm_processor
from llm_processor import LLMProcessor


class FakeResponse:
    def __init__(self, status, payload=None):
        self.status_code = status
        self._payload = payload

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests
            raise requests.HTTPError(response=self)


def answer(**fields):
    base = {"language": "English", "has_question": True, "question_type": "knowledge",
            "question_answer": "Canberra.", "has_complex_content": False, "complex_content_answer": "",
            "explained_terms": []}
    base.update(fields)
    return base


def gemini_processor(monkeypatch, response, calls=None):
    def fake_post(url, headers=None, json=None, timeout=None):
        if calls is not None:
            calls.append({"url": url, "headers": headers, "body": json})
        return response
    monkeypatch.setattr(llm_processor.requests, "post", fake_post)
    processor = LLMProcessor()
    processor._providers = ["gemini"]
    processor._gemini_api_key = "test-key"
    processor._gemini_model = "gemini-test"
    return processor


def test_gemini_answer_is_used_and_key_stays_out_of_the_url(monkeypatch):
    payload = {"candidates": [{"content": {"parts": [
        {"text": "thinking...", "thought": True},
        {"text": json.dumps(answer())},
    ]}}]}
    calls = []
    processor = gemini_processor(monkeypatch, FakeResponse(200, payload), calls)
    result = processor.analyze([{"sender": "User A", "message": "What is the capital of Australia?"}])
    assert processor.last_provider == "gemini"
    assert result["question_answer"] == "Canberra."
    assert "test-key" not in calls[0]["url"] and "gemini-test" in calls[0]["url"]
    assert calls[0]["headers"]["x-goog-api-key"] == "test-key"
    assert calls[0]["body"]["generationConfig"]["responseMimeType"] == "application/json"


def test_gemini_rate_limit_is_reported(monkeypatch):
    processor = gemini_processor(monkeypatch, FakeResponse(429))
    processor.analyze([{"sender": "User A", "message": "What is the capital of Australia?"}])
    assert processor.last_provider is None
    assert processor.last_error == "rate limit"


def test_gemini_without_key_is_skipped(monkeypatch):
    processor = gemini_processor(monkeypatch, FakeResponse(200, {}))
    processor._gemini_api_key = None
    processor.analyze([{"sender": "User A", "message": "What is the capital of Australia?"}])
    assert processor.last_error == "no GEMINI_API_KEY"


def test_busy_model_is_retried_once(monkeypatch):
    monkeypatch.setattr(llm_processor.time, "sleep", lambda s: None)
    replies = [FakeResponse(503), FakeResponse(200, {"candidates": [{"content": {"parts": [{"text": json.dumps(answer())}]}}]})]
    monkeypatch.setattr(llm_processor.requests, "post", lambda *a, **k: replies.pop(0))
    processor = LLMProcessor()
    processor._providers = ["gemini"]
    processor._gemini_api_key = "test-key"
    processor.analyze([{"sender": "User A", "message": "What is the capital of Australia?"}])
    assert processor.last_provider == "gemini"
