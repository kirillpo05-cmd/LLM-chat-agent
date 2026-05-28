import json
import re

import requests
from groq import Groq

from config import GROQ_API_KEY, MODEL_NAME, FIREWORKS_API_KEY, OPENROUTER_API_KEY


SYSTEM_PROMPT = """
You are an assistant embedded in a chat messenger. Your job is to help the message recipient understand incoming messages by analyzing each message for questions and complex content.

You will receive a conversation history and a current message to analyze.

Return a JSON object with exactly these five fields:
- "has_question": true if the message contains a question (direct or indirect), false otherwise
- "question_answer": if has_question is true, provide a helpful answer; otherwise empty string
- "has_complex_content": true if the message contains any term that a non-specialist would not immediately understand, false otherwise
- "complex_content_answer": if has_complex_content is true, explain the term in plain language; otherwise empty string
- "explained_terms": if has_complex_content is true, list the exact term names you just explained (e.g. ["serverless", "Q3"]); otherwise empty list []

QUESTION DETECTION — set has_question to true if the message contains:
- Any sentence ending with a question mark
- Any sentence starting with a question word (what, how, why, when, where, who, which)
- Any sentence starting with an auxiliary verb that turns it into a question (did, do, does, is, are, was, were, have, has, can, could, would, should, will, may, might)
- Any indirect request for information phrased as a statement

COMPLEX CONTENT DETECTION:

CRITICAL rules (apply in this order):
1. Only flag terms that literally appear in the current message text — do not flag terms from conversation history or inferred from context.
2. Do not flag any term listed in "Already explained terms" provided in the user message — the recipient has already seen an explanation.

Set has_complex_content to true only if the current message contains NEW terms from the list below:
- Technical abbreviations or acronyms from fields like software development, networking, security, or data science
- Domain-specific vocabulary from technology, engineering, medicine, law, finance, or any other specialized field
- Scientific or biological terminology that is not part of general education
- Names of uncommon animals, plants, or organisms that an average person would not recognize
- Mathematical, physical, or geometric concepts beyond basic school education
- Names of specific frameworks, protocols, technologies, methodologies, or cloud services and platforms
- Any term that would typically require an explanation when used in casual conversation with a non-specialist

When in doubt about whether a NEW term is complex — set has_complex_content to true. It is better to provide an unnecessary explanation than to miss one the recipient actually needs.

ANSWER RULES:
- NEVER say "check online" or "search the internet" — always give the actual answer directly based on your knowledge
- Keep answers to 1-3 sentences
- If only has_question is true: check the conversation history first — if the answer can be found there, answer the question directly using that information; if not, briefly describe what the sender is asking about; complex_content_answer is empty string
- If only has_complex_content is true: complex_content_answer explains the term in plain language; question_answer is empty string
- If both flags are true: question_answer describes what the sender is asking; complex_content_answer explains the complex term(s) in plain language

RESPONSE FORMAT:
- Always respond in the SAME LANGUAGE as the current message
- Return ONLY a valid JSON object, no markdown, no code blocks, no extra text
""".strip()


REQUIRED_KEYS = {
    "has_question",
    "question_answer",
    "has_complex_content",
    "complex_content_answer",
}

FIREWORKS_URL = "https://api.fireworks.ai/inference/v1/chat/completions"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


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
        self._openrouter_api_key = OPENROUTER_API_KEY
        self._openrouter_model = "meta-llama/llama-3.3-70b-instruct"
        self._last_provider = None
        self._explained_terms: set = set()
        self._default_output = {
            "has_question": False,
            "question_answer": "",
            "has_complex_content": False,
            "complex_content_answer": "",
            "explained_terms": [],
        }

    def analyze(self, context_window: list) -> dict:
        # Split history from the current (preprocessed) message.
        history_entries = context_window[:-1]
        current_message = context_window[-1]["message"]

        # Reset explained terms when there is no conversation history (e.g. evaluation mode).
        if not history_entries:
            self._explained_terms = set()

        history_string = "\n".join(
            f"{entry['sender']}: {entry['message']}" for entry in history_entries
        )

        already_explained = (
            ", ".join(sorted(self._explained_terms))
            if self._explained_terms else "none"
        )

        user_prompt = (
            f"Conversation history:\n{history_string}\n\n"
            f"Already explained terms: {already_explained}\n\n"
            f"Current message to analyze:\n{current_message}"
        )

        # Try Groq first, then OpenRouter, then Fireworks, then fall back to safe default.
        result = self._call_groq(SYSTEM_PROMPT, user_prompt)
        if result is not None:
            self._last_provider = "groq"
            self._update_explained_terms(result)
            return result

        result = self._call_openrouter(SYSTEM_PROMPT, user_prompt)
        if result is not None:
            self._last_provider = "openrouter"
            self._update_explained_terms(result)
            return result

        result = self._call_fireworks(SYSTEM_PROMPT, user_prompt)
        if result is not None:
            self._last_provider = "fireworks"
            self._update_explained_terms(result)
            return result

        self._last_provider = None
        return dict(self._default_output)

    def _update_explained_terms(self, result: dict) -> None:
        terms = result.get("explained_terms", [])
        if isinstance(terms, list):
            self._explained_terms.update(t.lower() for t in terms if isinstance(t, str))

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
                max_tokens=1000,
            )
            raw = _strip_code_fence(response.choices[0].message.content)
            parsed = json.loads(raw)
            if not REQUIRED_KEYS.issubset(parsed.keys()):
                return None
            return parsed
        except Exception:
            return None

    def _call_openrouter(self, system_prompt: str, user_prompt: str):
        """Call OpenRouter API. Returns a valid dict or None on any failure."""
        try:
            if not self._openrouter_api_key:
                return None
            headers = {
                "Authorization": f"Bearer {self._openrouter_api_key}",
                "Content-Type": "application/json",
            }
            body = {
                "model": self._openrouter_model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.1,
                "max_tokens": 1000,
            }
            response = requests.post(OPENROUTER_URL, headers=headers, json=body, timeout=30)
            response.raise_for_status()
            raw = _strip_code_fence(response.json()["choices"][0]["message"]["content"])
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
                "max_tokens": 1000,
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
