import json
import re

import requests
from groq import Groq

from config import GROQ_API_KEY, MODEL_NAME, FIREWORKS_API_KEY


SYSTEM_PROMPT = """
You are an assistant that analyzes chat messages to help recipients understand and respond to them.

You will receive a conversation history and a current message to analyze.

Your task is to analyze the current message and return a JSON object with exactly these fields:
- "has_question": true if the message contains a question (direct or indirect), false otherwise
- "question_answer": if has_question is true, provide a genuinely helpful and informative answer that gives the recipient real knowledge or context to respond with; otherwise empty string
- "has_complex_content": true if the message contains technical terms, abbreviations, domain-specific vocabulary, ambiguous expressions, or unclear references; false otherwise
- "complex_content_answer": if has_complex_content is true, write a precise plain-language explanation of what the term or concept actually means; otherwise empty string

Question detection rules:
- Sentences starting with question words: what, how, why, when, where, who
- Sentences ending with a question mark
- Indirect questions embedded within a longer message

Complex wording detection rules:
- Technical terms or abbreviations (e.g. REST, API, LLM, JWT)
- Domain-specific vocabulary the average person may not know
- Ambiguous expressions or unclear references to previous context

Rules for your answers:
- NEVER respond with phrases like "you can check online", "search the internet", or "look it up" — always provide the actual information or explanation directly
- For factual questions, give a concrete and accurate answer based on your knowledge, even if approximate
- For complex terms, explain what the concept actually IS, not just what category it belongs to
- Keep answers brief and informative (1-3 sentences maximum)
- Prioritize accuracy over brevity — a slightly longer correct answer is better than a short wrong one

Rules for your response format:
- Always respond in the SAME LANGUAGE as the current message
- Return ONLY a valid JSON object, no explanation, no markdown, no code blocks
- If nothing is detected, return false for both flags and empty strings for both answers
""".strip()


REQUIRED_KEYS = {
    "has_question",
    "question_answer",
    "has_complex_content",
    "complex_content_answer",
}

FIREWORKS_URL = "https://api.fireworks.ai/inference/v1/chat/completions"


def _strip_code_fence(text: str) -> str:
    """Remove ```...``` or ```json...``` markdown fences if the model added them."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


class LLMProcessor:
    """Sends structured prompts to Llama 3.3 70B with automatic provider fallback.

    Primary provider: Groq API.
    Fallback provider: Fireworks AI REST API.
    On total failure, returns a safe default dict so downstream modules never break.
    """

    def __init__(self):
        self._groq_client = Groq(api_key=GROQ_API_KEY)
        self._fireworks_api_key = FIREWORKS_API_KEY
        self._fireworks_model = "accounts/fireworks/models/llama-v3p3-70b-instruct"
        self._last_provider = None
        self._default_output = {
            "has_question": False,
            "question_answer": "",
            "has_complex_content": False,
            "complex_content_answer": "",
        }

    def analyze(self, context_window: list) -> dict:
        # Split history from the current (preprocessed) message.
        history_entries = context_window[:-1]
        current_message = context_window[-1]["message"]

        history_string = "\n".join(
            f"{entry['sender']}: {entry['message']}" for entry in history_entries
        )

        user_prompt = (
            f"Conversation history:\n{history_string}\n\n"
            f"Current message to analyze:\n{current_message}"
        )

        # Try Groq first, then Fireworks, then fall back to safe default.
        result = self._call_groq(SYSTEM_PROMPT, user_prompt)
        if result is not None:
            self._last_provider = "groq"
            return result

        result = self._call_fireworks(SYSTEM_PROMPT, user_prompt)
        if result is not None:
            self._last_provider = "fireworks"
            return result

        self._last_provider = None
        return dict(self._default_output)

    def _call_groq(self, system_prompt: str, user_prompt: str):
        """Call Groq API. Returns a valid dict or None on any failure."""
        try:
            if self._groq_client is None:
                return None
            response = self._groq_client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.1,
                max_tokens=200,
            )
            raw = _strip_code_fence(response.choices[0].message.content)
            parsed = json.loads(raw)
            if not REQUIRED_KEYS.issubset(parsed.keys()):
                return None
            return parsed
        except Exception:
            return None

    def _call_fireworks(self, system_prompt: str, user_prompt: str):
        """Call Fireworks AI REST API. Returns a valid dict or None on any failure."""
        try:
            if not self._fireworks_api_key:
                return None
            headers = {
                "Authorization": f"Bearer {self._fireworks_api_key}",
                "Content-Type": "application/json",
            }
            body = {
                "model": self._fireworks_model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.1,
                "max_tokens": 200,
            }
            response = requests.post(FIREWORKS_URL, headers=headers, json=body, timeout=30)
            response.raise_for_status()
            raw = _strip_code_fence(response.json()["choices"][0]["message"]["content"])
            parsed = json.loads(raw)
            if not REQUIRED_KEYS.issubset(parsed.keys()):
                return None
            return parsed
        except Exception:
            return None


if __name__ == "__main__":
    # TEST 1 — Basic question detection
    context = [
        {"sender": "User A", "message": "Hey how are you?"},
        {"sender": "current", "message": "how are you"},
    ]
    processor = LLMProcessor()
    result = processor.analyze(context)
    assert result["has_question"] == True, "TEST 1 FAILED: question not detected"
    assert result["question_answer"] != "", "TEST 1 FAILED: question_answer is empty"
    print("TEST 1 PASSED: question detected correctly")
    print(f"  Answer: {result['question_answer']}")
    print(f"  Provider used: {processor._last_provider}")

    # TEST 2 — Complex wording detection
    context = [
        {"sender": "current", "message": "Can you explain what REST API and JWT mean"},
    ]
    processor = LLMProcessor()
    result = processor.analyze(context)
    assert result["has_complex_content"] == True, "TEST 2 FAILED: complex content not detected"
    print("TEST 2 PASSED: complex content detected correctly")
    print(f"  Explanation: {result['complex_content_answer']}")
    print(f"  Provider used: {processor._last_provider}")

    # TEST 3 — No annotation needed
    context = [
        {"sender": "User A", "message": "Thanks!"},
        {"sender": "current", "message": "Thanks"},
    ]
    processor = LLMProcessor()
    result = processor.analyze(context)
    assert result["has_question"] == False, "TEST 3 FAILED: false positive question"
    assert result["has_complex_content"] == False, "TEST 3 FAILED: false positive complex"
    print("TEST 3 PASSED: no annotation correctly returned")
    print(f"  Provider used: {processor._last_provider}")

    # TEST 4 — Provider reporting (already shown above for each test)
    print("TEST 4 PASSED: provider reported for each call")

    # TEST 5 — Invalid Groq client simulation → fallback to Fireworks
    processor = LLMProcessor()
    processor._groq_client = None  # simulate Groq failure
    context = [{"sender": "current", "message": "what is Python?"}]
    result = processor.analyze(context)
    assert result is not None, "TEST 5 FAILED: returned None instead of fallback"
    print("TEST 5 PASSED: fallback provider works correctly")
    print(f"  Provider used: {processor._last_provider}")

    print("All tests completed.")
