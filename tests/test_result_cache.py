from result_cache import ResultCache, cache_key, is_cacheable


def definition(term="gRPC"):
    return {
        "has_question": True, "question_type": "definition", "question_answer": "Used between services.",
        "has_complex_content": True, "complex_content_answer": f"{term} is a protocol.", "explained_terms": [term],
    }


def test_key_ignores_case_spaces_and_end_punctuation():
    assert cache_key("What is gRPC?") == cache_key("  what is  grpc ?") == cache_key("What is gRPC")


def test_definition_question_is_cacheable():
    assert is_cacheable("What is gRPC?", definition())


def test_statement_with_terms_is_cacheable():
    result = {"has_question": False, "has_complex_content": True, "explained_terms": ["Kafka"]}
    assert is_cacheable("We migrated the queue to Kafka", result)


def test_term_not_in_message_is_not_cacheable():
    # "What is that?" depends on the history: the term comes from an earlier message.
    assert not is_cacheable("What is that?", definition("beef stroganoff"))


def test_history_dependent_questions_are_not_cacheable():
    result = dict(definition(), question_type="history")
    assert not is_cacheable("What is gRPC?", result)
    no_terms = {"has_question": True, "question_type": "knowledge", "has_complex_content": False, "explained_terms": []}
    assert not is_cacheable("How far did you run?", no_terms)


def test_get_returns_a_copy():
    cache = ResultCache()
    cache.put("What is gRPC?", definition())
    first = cache.get("what is grpc")
    first["question_answer"] = "changed"
    assert cache.get("What is gRPC?")["question_answer"] == "Used between services."
    assert cache.hits == 2


def test_oldest_entries_are_dropped():
    cache = ResultCache(max_entries=2)
    for term in ("gRPC", "Kafka", "Redis"):
        cache.put(f"What is {term}?", definition(term))
    assert len(cache) == 2
    assert cache.get("What is gRPC?") is None
