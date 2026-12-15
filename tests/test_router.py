import json

import pytest

from router import is_small_talk


@pytest.mark.parametrize("message", [
    "ok", "Thanks a lot!", "lol", "See you tomorrow", "👍", "...",
    "ок", "Спасибо большое", "Ладно, договорились", "Ага, понял", "Спокойной ночи",
    "Paldies!", "Labi, sapratu", "Uz redzēšanos",
])
def test_small_talk_is_skipped(message):
    assert is_small_talk(message)


@pytest.mark.parametrize("message", [
    "why?", "А зачем?", "Хорошо, а ты?",          # question mark
    "Okay, see you at 5",                          # digits
    "Not sure", "We use Kafka", "ok Kubernetes",    # a word outside the list
    "Ты придёшь вечером", "Kad būs sapulce",       # questions without "?"
    "thanks thanks thanks thanks thanks thanks",   # too long
    "", "   ",
])
def test_everything_else_goes_to_the_llm(message):
    assert not is_small_talk(message)


def test_no_message_needing_annotation_is_skipped():
    with open("dataset_multilingual.json", encoding="utf-8") as f:
        cases = json.load(f)
    with open("dataset_200_with answers.json", encoding="utf-8") as f:
        cases += json.load(f)
    wrongly_skipped = [
        case["message"] for case in cases
        if (case["has_question"] or case["has_complex_content"]) and is_small_talk(case["message"])
    ]
    assert wrongly_skipped == []
