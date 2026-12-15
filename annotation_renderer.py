from difflib import SequenceMatcher

# Texts at least this similar (0-1) are treated as duplicates.
DUPLICATE_THRESHOLD = 0.8


class AnnotationRenderer:
    """Constructs the annotation payload from LLM output."""

    def _is_duplicate(self, llm_result: dict) -> bool:
        """True if the question block would only repeat the term explanation."""
        question_answer = llm_result.get("question_answer") or ""
        explanation = llm_result.get("complex_content_answer") or ""
        if not llm_result.get("has_complex_content") or not explanation:
            return False
        if llm_result.get("question_type") == "definition":
            return True
        similarity = SequenceMatcher(None, question_answer.lower(), explanation.lower()).ratio()
        return similarity >= DUPLICATE_THRESHOLD

    def render(self, llm_result: dict) -> dict:
        show_question = llm_result.get("has_question", False) and not self._is_duplicate(llm_result)
        return {
            "question": show_question,
            "question_answer": llm_result.get("question_answer", ""),
            "complex_content": llm_result.get("has_complex_content", False),
            "complex_content_answer": llm_result.get("complex_content_answer", ""),
        }
