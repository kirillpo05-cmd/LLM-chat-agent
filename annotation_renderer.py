class AnnotationRenderer:
    """Constructs the annotation payload from LLM output."""

    def render(self, llm_result: dict) -> dict:
        return {
            "question": llm_result.get("has_question", False),
            "question_answer": llm_result.get("question_answer", ""),
            "complex_content": llm_result.get("has_complex_content", False),
            "complex_content_answer": llm_result.get("complex_content_answer", ""),
        }
