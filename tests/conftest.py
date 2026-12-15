import os
import sys

import pytest

# Make the project modules importable from the tests folder.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def llm_reply(**fields):
    """A model reply as LLMProcessor expects it; unspecified fields are empty."""
    reply = {
        "language": "English",
        "has_question": False,
        "question_type": "none",
        "question_answer": "",
        "has_complex_content": False,
        "complex_content_answer": "",
        "explained_terms": [],
    }
    reply.update(fields)
    return reply


@pytest.fixture
def reply():
    return llm_reply


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Tests never call a real model: any HTTP request fails."""
    import requests

    def blocked(*args, **kwargs):
        raise requests.ConnectionError("network is disabled in tests")

    monkeypatch.setattr(requests, "get", blocked)
    monkeypatch.setattr(requests, "post", blocked)


@pytest.fixture(autouse=True)
def empty_result_cache():
    """The result cache is shared across conversations; tests must not share it."""
    from llm_processor import RESULT_CACHE

    RESULT_CACHE.clear()
    yield
    RESULT_CACHE.clear()
