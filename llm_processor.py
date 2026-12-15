import json
from pathlib import Path
import logging
import re
import time
import unicodedata
from collections import Counter

import requests
from groq import Groq

from config import (
    FIREWORKS_API_KEY,
    GROQ_API_KEY,
    GEMINI_API_KEY,
    GEMINI_MODEL,
    LLM_PROVIDERS,
    MODEL_NAME,
    OLLAMA_KEEP_ALIVE,
    OLLAMA_MODEL,
    OLLAMA_URL,
    OPENROUTER_API_KEY,
    RESULT_CACHE_ENABLED,
    ROUTER_ENABLED,
)
from result_cache import ResultCache
from router import is_small_talk

logger = logging.getLogger(__name__)


PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "system_prompt.md"

# The prompt lives in its own file, so that a change to it is easy to review and
# triggers the prompt regression check in CI (.github/workflows/prompt-regression.yml).
SYSTEM_PROMPT = PROMPT_PATH.read_text(encoding="utf-8").strip()


REQUIRED_KEYS = {
    "has_question",
    "question_answer",
    "has_complex_content",
    "complex_content_answer",
}

FIREWORKS_URL = "https://api.fireworks.ai/inference/v1/chat/completions"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


LANGUAGE_REMINDER = (
    "\n\nYour previous answer used the wrong language. Write question_answer and "
    "complex_content_answer in the same language as the current message."
)


def _dominant_script(text: str):
    """Writing system of most words, e.g. "LATIN" or "CYRILLIC".

    Technical terms are usually written in Latin letters even in other languages,
    so a non-Latin script wins once it has two words or a third of all words
    ("Мы используем AWS Lambda, Kafka и gRPC" is Cyrillic). Returns None when there
    are too few letters to judge.
    """
    words = re.findall(r"[^\W\d_]+", text)
    if sum(len(word) for word in words) < 3:
        return None
    scripts = Counter(unicodedata.name(word[0], "UNKNOWN").split(" ")[0] for word in words)
    non_latin = [
        script for script, count in scripts.items()
        if script != "LATIN" and (count >= 2 or count * 3 >= len(words))
    ]
    candidates = non_latin or list(scripts)
    return max(candidates, key=lambda script: scripts[script])


# Same options for warm-up and chat: a different context size makes Ollama reload the model.
# A fixed seed makes answers repeatable, so the prompt regression check in CI is stable.
OLLAMA_OPTIONS = {"temperature": 0.1, "num_ctx": 8192, "seed": 42}


# Shared by all conversations.
RESULT_CACHE = ResultCache()

# Fields shown while the local model is still writing.
_STREAMED_FIELDS = ("question_answer", "complex_content_answer")


def _partial_string(text: str, field: str):
    """Value of a string field in unfinished JSON, or None if it has not started."""
    match = re.search(r'"' + field + r'"\s*:\s*"((?:[^"\\]|\\.)*)(\\?)', text)
    if match is None:
        return None
    value = match.group(1)
    for cut in range(0, 7):  # an escape such as \u00e9 may be cut off at the end
        try:
            return json.loads('"' + value[:len(value) - cut] + '"')
        except ValueError:
            continue
    return None


def _partial_flag(text: str, field: str):
    match = re.search(r'"' + field + r'"\s*:\s*(true|false)', text)
    return None if match is None else match.group(1) == "true"


def partial_fields(text: str) -> dict:
    """Answer texts that can already be shown from unfinished JSON.

    The question text is held back for "definition" questions, because the final
    annotation then shows only the term explanation (see annotation_renderer.py).
    """
    shown = {}
    question_type = re.search(r'"question_type"\s*:\s*"(\w+)"', text)
    if _partial_flag(text, "has_question") and question_type and question_type.group(1) != "definition":
        value = _partial_string(text, "question_answer")
        if value:
            shown["question_answer"] = value
    if _partial_flag(text, "has_complex_content"):
        value = _partial_string(text, "complex_content_answer")
        if value:
            shown["complex_content_answer"] = value
    return shown


def _ollama_base_url() -> str:
    return OLLAMA_URL.rstrip("/")


def _ollama_has_model(models: list) -> bool:
    """True if Ollama's model list contains OLLAMA_MODEL ("name" or "name:latest")."""
    wanted = {OLLAMA_MODEL, OLLAMA_MODEL + ":latest"}
    return any(m.get("name") in wanted or m.get("model") in wanted for m in models)


def ollama_status(timeout: float = 2.0) -> str:
    """State of the local model.

    "unavailable": Ollama is not running; "missing": the model is not downloaded;
    "not_loaded": downloaded but not in memory; "ready": loaded in memory.
    """
    try:
        tags = requests.get(_ollama_base_url() + "/api/tags", timeout=timeout)
        tags.raise_for_status()
        if not _ollama_has_model(tags.json().get("models", [])):
            return "missing"
        running = requests.get(_ollama_base_url() + "/api/ps", timeout=timeout)
        running.raise_for_status()
    except Exception:
        return "unavailable"
    return "ready" if _ollama_has_model(running.json().get("models", [])) else "not_loaded"


def warm_up_ollama() -> bool:
    """Load the model and read the system prompt, so the first message is not slow.

    Ollama keeps the processed system prompt cached, so later messages only pay for
    their own text. Returns True on success.
    """
    body = {
        "model": OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "ok"},
        ],
        "stream": False,
        "think": False,
        "options": {**OLLAMA_OPTIONS, "num_predict": 1},  # the answer itself is not needed
    }
    if OLLAMA_KEEP_ALIVE:
        body["keep_alive"] = OLLAMA_KEEP_ALIVE
    try:
        response = requests.post(_ollama_base_url() + "/api/chat", json=body, timeout=300)
        response.raise_for_status()
        return True
    except Exception:
        logger.warning("Could not load the Ollama model %s", OLLAMA_MODEL)
        return False


_WORD = re.compile(r"[^\W_]+", re.UNICODE)


def _term_in_text(term: str, text: str) -> bool:
    """True if every word of the term appears in the text, allowing other word endings.

    Endings change in Russian and Latvian: the term "микросервисная архитектура"
    is in "переходим на микросервисную архитектуру".
    """
    words = _WORD.findall(text.lower())
    for part in _WORD.findall(term.lower()):
        # Keep about 60% of a long word, so "идемпотентность" matches "идемпотентный".
        stem = part if len(part) <= 4 else part[:max(4, round(len(part) * 0.6))]
        if not any(word.startswith(stem) for word in words):
            return False
    return bool(_WORD.findall(term))


def _strip_code_fence(text: str) -> str:
    """Remove ```...``` or ```json...``` markdown fences if the model added them."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


class LLMProcessor:
    """Sends structured prompts to an LLM, trying providers in order.

    Providers: Ollama (local model), OpenRouter, Groq, Fireworks AI. The order comes
    from LLM_PROVIDERS in config.py.
    On total failure, returns a safe default dict so downstream modules never break.
    """

    def __init__(self):
        self._groq_client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None
        self._fireworks_api_key = FIREWORKS_API_KEY
        self._fireworks_model = "accounts/fireworks/models/llama-v3p3-70b-instruct"
        self._openrouter_api_key = OPENROUTER_API_KEY
        self._openrouter_model = "meta-llama/llama-3.3-70b-instruct"
        self._gemini_api_key = GEMINI_API_KEY
        self._gemini_model = GEMINI_MODEL
        # Why the last Gemini call failed, e.g. "rate limit" (shown in logs and benchmarks).
        self.last_error = None
        self._ollama_url = _ollama_base_url() + "/api/chat"
        self._ollama_model = OLLAMA_MODEL
        self._providers = list(LLM_PROVIDERS)
        self._last_provider = None
        self.last_cost = None  # USD of the last OpenRouter call, if it reported one
        self._explained_terms: dict = {}  # lowercased term -> explanation shown
        self._default_output = {
            "has_question": False,
            "question_answer": "",
            "has_complex_content": False,
            "complex_content_answer": "",
            "explained_terms": [],
        }

    @property
    def last_provider(self):
        """Provider that answered the last call, or None if every provider failed."""
        return self._last_provider

    @property
    def providers(self) -> list:
        return list(self._providers)

    def reset(self) -> None:
        """Forget which terms were explained (start of a new conversation)."""
        self._explained_terms = {}

    def analyze(self, context_window: list) -> dict:
        """Analyze the last message of the context window and return the result."""
        result = dict(self._default_output)
        for kind, payload in self.analyze_stream(context_window, stream=False):
            if kind == "final":
                result = payload
        return result

    def analyze_stream(self, context_window: list, stream: bool = True):
        """Like analyze(), but yields ("partial", texts) while the local model writes.

        Always ends with ("final", result). Partial texts are a preview: the final
        result may differ (language retry, repeated explanation dropped).
        """
        # Split history from the current (preprocessed) message.
        history_entries = context_window[:-1]
        current_message = context_window[-1]["message"]
        current_sender = context_window[-1]["sender"]

        # Reset explained terms when there is no conversation history (e.g. evaluation mode).
        if not history_entries:
            self._explained_terms = {}

        # Nothing to analyze, or small talk: no LLM call.
        if not current_message.strip() or (ROUTER_ENABLED and is_small_talk(current_message)):
            self._last_provider = "router"
            yield "final", dict(self._default_output)
            return

        if RESULT_CACHE_ENABLED:
            cached = RESULT_CACHE.get(current_message)
            if cached is not None:
                self._last_provider = "cache"
                self._finish(cached)
                yield "final", cached
                return

        # Drop angle brackets so a message cannot fake the prompt's tags.
        history_string = "\n".join(
            re.sub(r"[<>]", "", f"{entry['sender']}: {entry['message']}")
            for entry in history_entries
        ) or "(empty)"

        already_explained = self._format_explained_terms()

        user_prompt = (
            f"<history>\n{history_string}\n</history>\n\n"
            f"<already_explained>\n{already_explained}\n</already_explained>\n\n"
            f"<current_message sender=\"{current_sender}\">\n{current_message}\n</current_message>\n\n"
            "Analyze the current message. Write both texts in its language. Return only the JSON object."
        )

        # Writing system the answer must use. A short message ("mTLS?") says little,
        # so the recent history decides then.
        expected_script = _dominant_script(current_message)
        if sum(char.isalpha() for char in current_message) < 8:
            recent = " ".join(entry["message"] for entry in history_entries[-3:])
            expected_script = _dominant_script(recent + " " + current_message) or expected_script

        callers = {
            "ollama": self._call_ollama,
            "openrouter": self._call_openrouter,
            "gemini": self._call_gemini,
            "groq": self._call_groq,
            "fireworks": self._call_fireworks,
        }
        for provider in self._providers:
            call = callers.get(provider)
            if call is None:
                logger.warning("Unknown LLM provider %r is skipped", provider)
                continue
            if provider == "ollama" and stream:
                result = yield from self._stream_ollama(SYSTEM_PROMPT, user_prompt)
            else:
                result = call(SYSTEM_PROMPT, user_prompt)
            if result is not None and self._wrong_script_fields(result, expected_script):
                logger.warning("LLM provider %s answered in the wrong language; retrying", provider)
                retry = call(SYSTEM_PROMPT, user_prompt + LANGUAGE_REMINDER)
                if retry is not None:
                    result = retry
                self._drop_wrong_script_fields(result, expected_script)
            if result is not None:
                self._last_provider = provider
                history_text = " ".join(entry["message"] for entry in history_entries)
                self._drop_terms_not_in_message(result, current_message, history_text)
                if RESULT_CACHE_ENABLED:
                    RESULT_CACHE.put(current_message, result)
                self._finish(result)
                yield "final", result
                return
            logger.warning("LLM provider %s failed", provider)

        # Every provider failed: return a safe empty result.
        self._last_provider = None
        yield "final", dict(self._default_output)

    def _finish(self, result: dict) -> None:
        """Adjust a result to this conversation and remember its explained terms."""
        self._drop_repeated_explanation(result)
        self._update_explained_terms(result)

    @staticmethod
    def _drop_terms_not_in_message(result: dict, message: str, history: str) -> None:
        """Do not explain a term that is only in the history.

        The prompt says so, but a small model sometimes does it ("А зачем?" after a
        message about Kubernetes). A term found in neither place is kept: the model
        may have written it in another language or form than the message.
        """
        terms = result.get("explained_terms")
        if not result.get("has_complex_content") or not isinstance(terms, list) or not terms:
            return
        kept = [
            t for t in terms
            if isinstance(t, str) and (_term_in_text(t, message) or not _term_in_text(t, history))
        ]
        if kept:
            result["explained_terms"] = kept
            return
        result["has_complex_content"] = False
        result["complex_content_answer"] = ""
        result["explained_terms"] = []

    @staticmethod
    def _wrong_script_fields(result: dict, expected_script) -> list:
        """Answer fields written in another writing system than the message."""
        if expected_script is None:
            return []
        wrong = []
        for field in ("question_answer", "complex_content_answer"):
            script = _dominant_script(str(result.get(field) or ""))
            if script is not None and script != expected_script:
                wrong.append(field)
        return wrong

    def _drop_wrong_script_fields(self, result: dict, expected_script) -> None:
        """Hide answers still in the wrong language rather than show them."""
        for field in self._wrong_script_fields(result, expected_script):
            logger.warning("Dropping %s: still in the wrong language", field)
            result[field] = ""
            if field == "complex_content_answer":
                result["has_complex_content"] = False
                result["explained_terms"] = []

    def _drop_repeated_explanation(self, result: dict) -> None:
        """Clear the explanation if every term in it was already explained."""
        terms = result.get("explained_terms")
        if not isinstance(terms, list) or not terms:
            return
        if all(isinstance(t, str) and t.lower() in self._explained_terms for t in terms):
            # "What is X?" about a known term: answer with the definition itself.
            if result.get("has_question") and result.get("question_type") == "definition":
                result["question_answer"] = result.get("complex_content_answer", "")
            result["has_complex_content"] = False
            result["complex_content_answer"] = ""
            result["explained_terms"] = []

    def _update_explained_terms(self, result: dict) -> None:
        terms = result.get("explained_terms", [])
        explanation = result.get("complex_content_answer", "")
        if isinstance(terms, list):
            for term in terms:
                if isinstance(term, str):
                    self._explained_terms.setdefault(term.lower(), explanation)

    def _format_explained_terms(self) -> str:
        """List explained terms, one line per explanation ("term, term: explanation")."""
        terms_by_explanation = {}
        for term, explanation in self._explained_terms.items():
            terms_by_explanation.setdefault(explanation, []).append(term)
        lines = [
            re.sub(r"[<>]", "", f"{', '.join(terms)}: {explanation}")
            for explanation, terms in terms_by_explanation.items()
        ]
        return "\n".join(lines) or "(none)"

    def _ollama_body(self, system_prompt: str, user_prompt: str, stream: bool) -> dict:
        body = {
            "model": self._ollama_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": stream,
            "think": False,  # skip the model's long reasoning; it only adds delay
            "format": "json",
            "options": OLLAMA_OPTIONS,
        }
        if OLLAMA_KEEP_ALIVE:
            body["keep_alive"] = OLLAMA_KEEP_ALIVE
        return body

    def _stream_ollama(self, system_prompt: str, user_prompt: str):
        """Generator: yields ("partial", texts) as the model writes; returns the parsed dict or None."""
        text = ""
        shown = {}
        try:
            with requests.post(
                self._ollama_url,
                json=self._ollama_body(system_prompt, user_prompt, stream=True),
                stream=True,
                timeout=180,
            ) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if not line:
                        continue
                    chunk = json.loads(line)
                    text += chunk.get("message", {}).get("content", "")
                    fields = partial_fields(text)
                    if fields != shown:
                        shown = fields
                        yield "partial", dict(fields)
                    if chunk.get("done"):
                        break
            parsed = json.loads(_strip_code_fence(text))
        except Exception:
            return None
        if not isinstance(parsed, dict) or not REQUIRED_KEYS.issubset(parsed.keys()):
            return None
        return parsed

    def _call_ollama(self, system_prompt: str, user_prompt: str):
        """Call the local Ollama server. Returns a valid dict or None on any failure."""
        try:
            body = self._ollama_body(system_prompt, user_prompt, stream=False)
            # A local model on a small GPU is slow, especially on its first (loading) call.
            response = requests.post(self._ollama_url, json=body, timeout=180)
            response.raise_for_status()
            raw = _strip_code_fence(response.json()["message"]["content"])
            parsed = json.loads(raw)
            if not REQUIRED_KEYS.issubset(parsed.keys()):
                return None
            return parsed
        except Exception:
            return None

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
                "usage": {"include": True},  # report the cost of the call
            }
            response = requests.post(OPENROUTER_URL, headers=headers, json=body, timeout=30)
            response.raise_for_status()
            data = response.json()
            self.last_cost = data.get("usage", {}).get("cost")
            raw = _strip_code_fence(data["choices"][0]["message"]["content"])
            parsed = json.loads(raw)
            if not REQUIRED_KEYS.issubset(parsed.keys()):
                return None
            return parsed
        except Exception:
            return None

    def _call_gemini(self, system_prompt: str, user_prompt: str):
        """Call the Google Gemini API. Returns a valid dict or None on any failure."""
        self.last_error = None
        if not self._gemini_api_key:
            self.last_error = "no GEMINI_API_KEY"
            return None
        body = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0.1,
                "maxOutputTokens": 1000,
                "responseMimeType": "application/json",
            },
        }
        try:
            for attempt in range(2):
                response = requests.post(
                    GEMINI_URL.format(model=self._gemini_model),
                    # The key goes in a header, not in the URL, so it does not end up in logs.
                    headers={"x-goog-api-key": self._gemini_api_key, "Content-Type": "application/json"},
                    json=body,
                    timeout=30,
                )
                # 503: the model is busy for a moment; one quick retry usually helps.
                if response.status_code != 503 or attempt == 1:
                    break
                time.sleep(2)
            if response.status_code == 429:
                self.last_error = "rate limit"
                logger.warning("Gemini rate limit reached (requests per minute or per day)")
                return None
            response.raise_for_status()
            parts = response.json()["candidates"][0]["content"]["parts"]
            # Thinking models may return their reasoning as separate parts; skip those.
            raw = "".join(p.get("text", "") for p in parts if not p.get("thought"))
            parsed = json.loads(_strip_code_fence(raw))
            if not isinstance(parsed, dict) or not REQUIRED_KEYS.issubset(parsed.keys()):
                self.last_error = "invalid answer"
                return None
            return parsed
        except requests.HTTPError as error:
            self.last_error = f"HTTP {error.response.status_code}"
            return None
        except Exception as error:
            self.last_error = type(error).__name__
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
