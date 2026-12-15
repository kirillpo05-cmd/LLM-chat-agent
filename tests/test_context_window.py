from config import MAX_HISTORY_LENGTH
from context_window import ContextWindowBuilder


def test_current_message_is_last_with_its_sender():
    builder = ContextWindowBuilder()
    builder.add_message("User A", "Hello")
    context = builder.build_context("how are you", "User B")
    assert context == [
        {"sender": "User A", "message": "Hello"},
        {"sender": "User B", "message": "how are you"},
    ]


def test_history_is_bounded():
    builder = ContextWindowBuilder()
    for i in range(MAX_HISTORY_LENGTH + 5):
        builder.add_message("User A", f"message {i}")
    context = builder.build_context("now")
    assert len(context) == MAX_HISTORY_LENGTH + 1
    assert context[0]["message"] == "message 5"


def test_reset_clears_history():
    builder = ContextWindowBuilder()
    builder.add_message("User A", "Hello")
    builder.reset()
    assert builder.build_context("now") == [{"sender": "current", "message": "now"}]
