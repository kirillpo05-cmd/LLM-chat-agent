from collections import deque

from config import MAX_HISTORY_LENGTH


class ContextWindowBuilder:
    """Manages the recent-message history and builds the context window for the LLM.

    Recent messages are stored in a bounded deque (maxlen=MAX_HISTORY_LENGTH), which
    automatically discards the oldest entry when a new one overflows the limit.
    When building the context, the preprocessed current message is appended at the
    end of the list — LLMs attend best to information at the beginning or end of
    the input.
    """

    def __init__(self):
        # Bounded history: oldest entries are dropped automatically on overflow.
        self._history: deque = deque(maxlen=MAX_HISTORY_LENGTH)

    def reset(self) -> None:
        self._history.clear()

    def add_message(self, sender: str, message: str) -> None:
        # Store the raw message; preprocessing happens only for the current message.
        self._history.append({"sender": sender, "message": message})

    def build_context(self, processed_message: str, sender: str = "current") -> list:
        # Chronological history (oldest first), with the current preprocessed
        # message appended at the end.
        context = list(self._history)
        context.append({"sender": sender, "message": processed_message})
        return context


if __name__ == "__main__":
    from pprint import pprint

    builder = ContextWindowBuilder()
    builder.add_message("User A", "Hey, how are you?")
    builder.add_message("User B", "I am fine thanks, and you?")
    builder.add_message("User A", "Doing well. Working on a Python project.")
    builder.add_message("User B", "Nice! What kind of project?")
    builder.add_message("User A", "Can you explain what REST API means?")

    context = builder.build_context("explain REST API means")
    print(f"MAX_HISTORY_LENGTH = {MAX_HISTORY_LENGTH}")
    print(f"Context length: {len(context)}")
    pprint(context)
