import sys

# Verify correct virtual environment is active
try:
    import nltk
    import flask
    import groq
except ImportError as e:
    print("ERROR: Wrong virtual environment is active!")
    print(f"Missing module: {e}")
    print()
    print("Please run these commands:")
    print(r"  cd 'your path\LLM AGENT ASSISTED CHAT MESSENGER\llm_chat_messenger'")
    print(r"  .\venv\Scripts\activate")
    print(r"  pip install -r requirements.txt")
    print(r"  python demo.py")
    sys.exit(1)

from preprocessing import MessagePreprocessor
from context_window import ContextWindowBuilder
from llm_processor import LLMProcessor


BANNER = """
   LLM AGENT ASSISTED CHAT MESSENGER
"""

SEPARATOR = "-" 


def build_annotation(llm_result: dict) -> str:
    """Combine LLM result fields into a single annotation string."""
    has_q = llm_result.get("has_question", False)
    has_c = llm_result.get("has_complex_content", False)
    q_ans = llm_result.get("question_answer", "")
    c_ans = llm_result.get("complex_content_answer", "")

    if has_q and has_c:
        return q_ans + "\n     " + c_ans
    if has_q:
        return q_ans
    if has_c:
        return c_ans
    return ""


def main():
    print(BANNER)
    print("System ready. Starting conversation...\n")
    print("Tip: type 'quit' to exit\n")

    preprocessor = MessagePreprocessor()
    context_builder = ContextWindowBuilder()
    llm_processor = LLMProcessor()

    senders = ["User A", "User B"]
    turn = 0

    while True:
        sender = senders[turn % 2]

        print(SEPARATOR)
        print(f"Type your message as {sender} (or 'quit' to exit):")
        message = input("> ").strip()

        if message.lower() in ("quit", "exit"):
            print("\nGoodbye!")
            break

        if not message:
            # Empty input — re-prompt without switching sender.
            continue

        # Step 1: echo the message.
        print(f"\n[{sender}]: {message}")

        # Step 2: run preprocessing + context building.
        processed = preprocessor.process(message)
        context_builder.add_message(sender, message)
        context = context_builder.build_context(processed)

        # Step 3: call the LLM with a waiting indicator.
        print("  ⏳ Analyzing...", end="\r", flush=True)
        try:
            llm_result = llm_processor.analyze(context)
        except Exception:
            print("  ⚠️  LLM unavailable, skipping annotation")
            turn += 1
            print()
            continue

        # Clear the "Analyzing..." line.
        print(" " * 30, end="\r")

        # Step 4 & 5: build and print annotation.
        annotation = build_annotation(llm_result)
        if annotation:
            print(f"  💬 ANNOTATION: {annotation}")
        else:
            print("  [no annotation]")

        print()
        turn += 1


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nGoodbye!")
