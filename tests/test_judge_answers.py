import json

import pytest

import judge_answers as j


def test_notes_are_taken_from_both_fields():
    rows = [{"message": "What is gRPC?", "question_answer": "", "complex_content_answer": "gRPC is a protocol."},
            {"message": "why?", "question_answer": "Because of pay.", "complex_content_answer": ""}]
    notes = j.notes_from(rows, {"why?": [{"sender": "User A", "message": "I quit"}]})
    assert [(n["kind"], n["message"]) for n in notes] == [("term", "What is gRPC?"), ("question", "why?")]
    assert notes[1]["history"][0]["message"] == "I quit"


def test_verdict_must_have_all_checks():
    good = json.dumps({"correct": True, "on_point": True, "language": True, "clear": False, "reason": "long"})
    assert j.parse_verdict(good)["clear"] is False
    assert j.parse_verdict('{"correct": true}') is None
    assert j.parse_verdict("not json") is None
    assert j.parse_verdict(None) is None


def test_summary_and_human_agreement():
    ok = {c: True for c in j.CRITERIA}
    wrong = dict(ok, correct=False)
    judged = [{"verdict": ok, "human_ok": True}, {"verdict": wrong, "human_ok": True}, {"verdict": None}]
    summary = j.summarize(judged)
    assert summary["judged"] == 2 and summary["correct"] == 0.5 and summary["all_ok"] == 0.5
    assert j.agreement(judged) == {"checked": 2, "agree": 0.5}


def test_paid_judge_needs_flag(monkeypatch, tmp_path):
    monkeypatch.setattr("sys.argv", ["judge_answers.py", "x.json", "--judge", "openrouter:some/model"])
    with pytest.raises(SystemExit, match="--allow-paid"):
        j.main()
