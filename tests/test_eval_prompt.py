import json

import eval_prompt


def test_baseline_and_set_are_consistent():
    with open(eval_prompt.SET_PATH, encoding="utf-8") as f:
        cases = json.load(f)
    with open(eval_prompt.BASELINE_PATH, encoding="utf-8") as f:
        baseline = json.load(f)
    assert len(cases) == len({c["id"] for c in cases}) >= 30
    assert {c["language"] for c in cases} == {"en", "ru", "lv"}
    assert {"f1_question", "f1_complex", "tolerance"} <= set(baseline)


def test_one_new_mistake_fails_the_check():
    baseline = {"f1_question": 0.976, "f1_complex": 0.973, "tolerance": 0.02}
    assert eval_prompt.check({"f1_question": 0.976, "f1_complex": 0.973, "failed": 0}, baseline) == []
    assert eval_prompt.check({"f1_question": 0.976, "f1_complex": 0.944, "failed": 0}, baseline)
    assert eval_prompt.check({"f1_question": 0.976, "f1_complex": 0.973, "failed": 3}, baseline)


def test_report_lists_wrong_decisions():
    rows = [{"id": "ml-35", "message": "А зачем?", "answered": True,
             "expected": [True, False], "predicted": [True, True]}]
    report = eval_prompt.markdown_report({"f1_question": 1, "f1_complex": 0.9, "failed": 0},
                                         {"f1_question": 1, "f1_complex": 1}, ["drop"], rows)
    assert "**Failed:** drop" in report and "ml-35" in report
