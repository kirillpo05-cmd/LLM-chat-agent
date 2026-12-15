import json

import llm_processor
from llm_processor import LLMProcessor, RESULT_CACHE, partial_fields


class FakeStream:
    """Stands in for Ollama's streamed /api/chat response."""

    def __init__(self, text, pieces=8):
        size = max(1, len(text) // pieces)
        chunks = [text[i:i + size] for i in range(0, len(text), size)]
        self.lines = [json.dumps({"message": {"content": c}, "done": False}).encode() for c in chunks]
        self.lines.append(json.dumps({"message": {"content": ""}, "done": True}).encode())

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def raise_for_status(self):
        pass

    def iter_lines(self):
        return iter(self.lines)


def reply_json(**fields):
    base = {
        "language": "English", "has_question": False, "question_type": "none", "question_answer": "",
        "has_complex_content": False, "complex_content_answer": "", "explained_terms": [],
    }
    base.update(fields)
    return json.dumps(base, ensure_ascii=False)


def stream_events(monkeypatch, text, message="Tell me about Kafka and when we meet", history=()):
    monkeypatch.setattr(llm_processor.requests, "post", lambda *a, **k: FakeStream(text))
    processor = LLMProcessor()
    processor._providers = ["ollama"]
    context = [{"sender": s, "message": m} for s, m in history] + [{"sender": "User A", "message": message}]
    return processor, list(processor.analyze_stream(context))


def test_partial_fields_from_unfinished_json():
    text = reply_json(has_question=True, question_type="personal", question_answer='Says "hi" to you')
    cut = text.index('hi\\"') + 2  # right after: Says \"hi
    assert partial_fields(text[:cut]) == {"question_answer": 'Says "hi'}
    assert partial_fields(text) == {"question_answer": 'Says "hi" to you'}


def test_partial_fields_hides_definition_question():
    text = reply_json(has_question=True, question_type="definition", question_answer="Used for...",
                      has_complex_content=True, complex_content_answer="gRPC is a protocol.")
    assert partial_fields(text) == {"complex_content_answer": "gRPC is a protocol."}


def test_partial_fields_survives_cut_escape():
    text = reply_json(has_complex_content=True, complex_content_answer="Café is a place")
    escaped = json.dumps(json.loads(text), ensure_ascii=True)  # contains \\u00e9
    cut = escaped[:escaped.index("\\u00e9") + 3]
    assert partial_fields(cut) == {"complex_content_answer": "Caf"}


def test_stream_yields_growing_previews_then_final(monkeypatch):
    text = reply_json(has_question=True, question_type="personal",
                      question_answer="The sender wants to know when you meet.",
                      has_complex_content=True, complex_content_answer="Kafka is a system for passing messages.",
                      explained_terms=["Kafka"])
    processor, events = stream_events(monkeypatch, text)
    partials = [p for kind, p in events if kind == "partial"]
    kind, final = events[-1]
    assert kind == "final" and processor.last_provider == "ollama"
    assert len(partials) >= 2
    assert final["complex_content_answer"] == "Kafka is a system for passing messages."
    assert partials[-1]["complex_content_answer"] == final["complex_content_answer"]


def test_broken_stream_falls_back_to_empty_result(monkeypatch):
    processor, events = stream_events(monkeypatch, '{"has_question": tr')
    assert events[-1][0] == "final"
    assert processor.last_provider is None


def test_small_talk_skips_the_model(monkeypatch):
    processor, events = stream_events(monkeypatch, "not used", message="Спасибо большое")
    assert events == [("final", processor._default_output)]
    assert processor.last_provider == "router"


def test_definition_is_answered_from_cache(monkeypatch):
    text = reply_json(has_question=True, question_type="definition", question_answer="Used between services.",
                      has_complex_content=True, complex_content_answer="gRPC is a protocol.", explained_terms=["gRPC"])
    stream_events(monkeypatch, text, message="What is gRPC?")
    assert len(RESULT_CACHE) == 1

    # Another conversation asks the same: no model call at all.
    def no_call(*args, **kwargs):
        raise AssertionError("the model must not be called")
    monkeypatch.setattr(llm_processor.requests, "post", no_call)
    processor = LLMProcessor()
    processor._providers = ["ollama"]
    result = processor.analyze([{"sender": "User B", "message": "what is grpc"}])
    assert processor.last_provider == "cache"
    assert result["complex_content_answer"] == "gRPC is a protocol."


def test_cached_definition_of_known_term_answers_with_definition(monkeypatch):
    text = reply_json(has_question=True, question_type="definition", question_answer="Used between services.",
                      has_complex_content=True, complex_content_answer="gRPC is a protocol.", explained_terms=["gRPC"])
    processor, _ = stream_events(monkeypatch, text, message="What is gRPC?")
    # Same conversation asks again: the term is known, so only the question block, with the definition.
    again = processor.analyze([{"sender": "User A", "message": "What is gRPC?"},
                               {"sender": "User B", "message": "What is gRPC?"}])
    assert processor.last_provider == "cache"
    assert not again["has_complex_content"]
    assert again["question_answer"] == "gRPC is a protocol."
