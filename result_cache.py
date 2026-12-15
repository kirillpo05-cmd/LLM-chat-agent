"""Cache of LLM results for messages whose answer does not depend on the conversation.

Only two kinds of results are stored, and only when every explained term appears
literally in the message:
- "What is X?" questions (question_type "definition");
- statements that only contain new terms ("We migrated the queue to Kafka").
Everything else, e.g. "What is that?" or "How far did you run?", depends on the
history and always goes to the LLM.

A hit skips the LLM entirely: instant instead of ~10 s with the local model.
"""
import copy
import re
import threading
from collections import OrderedDict

MAX_ENTRIES = 500


def cache_key(message: str) -> str:
    """Same key for "What is gRPC?", "what is grpc ?" and "What is  gRPC"."""
    text = re.sub(r"\s+", " ", message.strip().lower())
    return re.sub(r"[\s.,!?;:]+$", "", text)


def is_cacheable(message: str, result: dict) -> bool:
    terms = result.get("explained_terms")
    if not result.get("has_complex_content") or not isinstance(terms, list) or not terms:
        return False
    text = message.lower()
    if not all(isinstance(term, str) and term.lower() in text for term in terms):
        return False
    if result.get("has_question"):
        return result.get("question_type") == "definition"
    return True


class ResultCache:
    """Thread-safe LRU cache shared by all conversations."""

    def __init__(self, max_entries: int = MAX_ENTRIES):
        self._entries: "OrderedDict[str, dict]" = OrderedDict()
        self._lock = threading.Lock()
        self._max_entries = max_entries
        self.hits = 0
        self.misses = 0

    def get(self, message: str):
        key = cache_key(message)
        with self._lock:
            result = self._entries.get(key)
            if result is None:
                self.misses += 1
                return None
            self._entries.move_to_end(key)
            self.hits += 1
            return copy.deepcopy(result)

    def put(self, message: str, result: dict) -> bool:
        """Store the result if it is safe to reuse. Returns True if stored."""
        if not is_cacheable(message, result):
            return False
        with self._lock:
            self._entries[cache_key(message)] = copy.deepcopy(result)
            self._entries.move_to_end(cache_key(message))
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)
        return True

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self.hits = 0
            self.misses = 0

    def __len__(self) -> int:
        return len(self._entries)
