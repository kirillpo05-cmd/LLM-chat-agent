"""Build the annotation set from the draft files in annotation/source/.

    python annotation/build.py

Writes:
- annotation/messages.json          messages to label: id, language, message, history (no labels)
- annotation/draft_categories.json  what each message was written to test (not shown to annotators)
- annotation/annotate.html          the labeling page, with the messages inside; works offline,
                                     so it can be sent to the second annotator as one file
"""
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
LANGUAGES = ("en", "ru", "lv")
SHUFFLE_SEED = 7  # every annotator sees the same order


def parse_line(line: str):
    category, *parts = line.split("|")
    *history, message = parts
    entries = []
    for item in history:
        speaker, text = item.split(":", 1)
        entries.append({"sender": f"User {speaker.strip()}", "message": text.strip()})
    # The current message comes from the other person than the last history message.
    sender = "User A" if entries and entries[-1]["sender"] == "User B" else ("User B" if entries else "User A")
    return category.strip(), {"history": entries, "sender": sender, "message": message.strip()}


def load_messages():
    messages, categories = [], {}
    for language in LANGUAGES:
        lines = (HERE / "source" / f"{language}.txt").read_text(encoding="utf-8").splitlines()
        number = 0
        for line in lines:
            if not line.strip() or line.startswith("#"):
                continue
            number += 1
            category, item = parse_line(line)
            message_id = f"{language}-{number:03d}"
            messages.append({"id": message_id, "language": language, **item})
            categories[message_id] = category
    texts = [(m["language"], m["message"], json.dumps(m["history"])) for m in messages]
    duplicates = {t for t in texts if texts.count(t) > 1}
    if duplicates:
        raise SystemExit(f"Duplicate messages: {sorted(duplicates)[:5]}")
    return messages, categories


def main():
    messages, categories = load_messages()
    order = list(range(len(messages)))
    random.Random(SHUFFLE_SEED).shuffle(order)
    shuffled = [messages[i] for i in order]

    (HERE / "messages.json").write_text(json.dumps(messages, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (HERE / "draft_categories.json").write_text(json.dumps(categories, indent=2) + "\n", encoding="utf-8")

    template = (HERE / "annotate_template.html").read_text(encoding="utf-8")
    data = json.dumps(shuffled, ensure_ascii=False).replace("</", "<\\/")
    (HERE / "annotate.html").write_text(template.replace("/*MESSAGES*/[]", data), encoding="utf-8")

    counts = {lang: sum(m["language"] == lang for m in messages) for lang in LANGUAGES}
    print(f"{len(messages)} messages {counts}; wrote messages.json, draft_categories.json, annotate.html")


if __name__ == "__main__":
    main()
