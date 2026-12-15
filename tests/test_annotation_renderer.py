from annotation_renderer import AnnotationRenderer


def test_shows_both_blocks_when_they_differ(reply):
    result = AnnotationRenderer().render(reply(
        has_question=True, question_type="personal",
        question_answer="The sender wants to know when the meeting starts.",
        has_complex_content=True, complex_content_answer="Docker runs apps in containers.",
    ))
    assert result["question"] and result["complex_content"]


def test_definition_question_shows_one_block(reply):
    result = AnnotationRenderer().render(reply(
        has_question=True, question_type="definition",
        question_answer="It is used to protect your data.",
        has_complex_content=True, complex_content_answer="A VPN is an encrypted connection.",
    ))
    assert not result["question"]
    assert result["complex_content"]


def test_near_identical_texts_show_one_block(reply):
    text = "Kubernetes is a system for managing containers."
    result = AnnotationRenderer().render(reply(
        has_question=True, question_type="knowledge", question_answer=text,
        has_complex_content=True, complex_content_answer=text + " It is open source.",
    ))
    assert not result["question"]


def test_repeated_definition_question_keeps_the_answer(reply):
    # The term was explained before, so only the question block carries the answer.
    result = AnnotationRenderer().render(reply(
        has_question=True, question_type="definition",
        question_answer="A VPN is an encrypted connection.",
    ))
    assert result["question"]
    assert result["question_answer"] == "A VPN is an encrypted connection."


def test_terms_are_passed_for_highlighting(reply):
    result = AnnotationRenderer().render(reply(
        has_complex_content=True, complex_content_answer="Kafka passes messages.", explained_terms=["Kafka", " ", 5],
    ))
    assert result["terms"] == ["Kafka"]


def test_no_terms_without_explanation(reply):
    assert AnnotationRenderer().render(reply(explained_terms=["Kafka"]))["terms"] == []
