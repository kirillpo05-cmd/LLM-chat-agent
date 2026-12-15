import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "annotation"))

import agreement  # noqa: E402
import build  # noqa: E402


def test_history_line_is_parsed_and_sender_alternates():
    category, item = build.parse_line("fu|A: I ran 13 km|B: Wow|How long did it take?")
    assert category == "fu"
    assert item["history"] == [{"sender": "User A", "message": "I ran 13 km"},
                               {"sender": "User B", "message": "Wow"}]
    assert item["sender"] == "User A"
    assert build.parse_line("q|Why?")[1] == {"history": [], "sender": "User A", "message": "Why?"}
    assert build.parse_line("fu|A: We moved|Why?")[1]["sender"] == "User B"


def test_draft_set_is_balanced_and_has_no_labels():
    messages, categories = build.load_messages()
    assert len(messages) >= 600
    for language in ("en", "ru", "lv"):
        assert sum(m["language"] == language for m in messages) >= 190
    assert all(set(m) == {"id", "language", "history", "sender", "message"} for m in messages)
    assert set(categories) == {m["id"] for m in messages}


def labels_file(tmp_path, name, labels):
    path = tmp_path / f"labels_{name}.json"
    path.write_text(json.dumps({"annotator": name, "labels": labels}), encoding="utf-8")
    return path


MESSAGES = [
    {"id": f"en-{i}", "language": "en", "history": [], "message": f"message {i}"} for i in range(1, 5)
]


def test_kappa_and_raw_agreement():
    first = {"1": {"question": True}, "2": {"question": True}, "3": {"question": False}, "4": {"question": False}}
    second = {"1": {"question": True}, "2": {"question": False}, "3": {"question": False}, "4": {"question": False}}
    kappa, raw = agreement.agreement(first, second, ["1", "2", "3", "4"], "question")
    assert raw == 0.75
    assert math.isclose(kappa, 0.5)


def test_kappa_is_undefined_when_everyone_says_no():
    same = {"1": {"question": False}, "2": {"question": False}}
    kappa, raw = agreement.agreement(same, same, ["1", "2"], "question")
    assert math.isnan(kappa) and raw == 1.0


def test_unfinished_labels_are_ignored(tmp_path):
    path = labels_file(tmp_path, "anna", {"en-1": {"question": True, "complex": False}, "en-2": {"question": True}})
    name, labels = agreement.load_labels(path)
    assert name == "anna" and list(labels) == ["en-1"]


def test_gold_uses_agreement_and_resolved_decisions():
    first = {"en-1": {"question": True, "complex": False}, "en-2": {"question": True, "complex": True},
             "en-3": {"question": False, "complex": False}}
    second = {"en-1": {"question": True, "complex": False}, "en-2": {"question": False, "complex": True},
              "en-3": {"question": True, "complex": False}}
    ids = ["en-1", "en-2", "en-3"]
    found = agreement.disagreements(("anna", "kirill"), first, second, MESSAGES, ids)
    assert [d["id"] for d in found] == ["en-2", "en-3"]
    assert found[0]["question"] is None and found[0]["complex"] is True

    gold, left_out = agreement.build_gold(first, second, MESSAGES, ids, {"en-2": {"question": False}})
    assert [(g["id"], g["has_question"], g["has_complex_content"]) for g in gold] == [
        ("en-1", True, False), ("en-2", False, True)]
    assert left_out == 1
