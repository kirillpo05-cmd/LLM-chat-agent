import os
import warnings

from dotenv import load_dotenv

load_dotenv()

MAX_HISTORY_LENGTH = 20
MODEL_NAME = "llama-3.3-70b-versatile"
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
FIREWORKS_API_KEY = os.getenv("FIREWORKS_API_KEY")
OPENROUTER_API_KEY = os.getenv("LLM_ASSISTED_CHAT_MESSENGER") or os.getenv("OPENROUTER_API_KEY")

# Google Gemini API (key from Google AI Studio). Its free tier allows a limited number
# of requests per minute and per day; the limits of a project are shown in AI Studio.
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
# Fast (about 3 s), no reasoning delay, about 500 free requests a day.
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")

# Local model served by Ollama (free, runs on this computer).
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")
# How long Ollama keeps the model in memory after the last request, e.g. "10m" or "1h".
# Empty means Ollama's own default (5 minutes).
OLLAMA_KEEP_ALIVE = os.getenv("OLLAMA_KEEP_ALIVE", "").strip() or None

# Skip the LLM for small talk such as "ok" or "спасибо" (see router.py).
ROUTER_ENABLED = os.getenv("ROUTER_ENABLED", "1").strip().lower() not in ("0", "false", "no")
# Reuse results for "What is X?" questions across conversations (see result_cache.py).
RESULT_CACHE_ENABLED = os.getenv("RESULT_CACHE_ENABLED", "1").strip().lower() not in ("0", "false", "no")

# Flask debug mode. Off by default: the debugger can run any code on this computer.
FLASK_DEBUG = os.getenv("FLASK_DEBUG", "").strip().lower() in ("1", "true", "yes")

# Providers tried in this order, comma-separated. Only Ollama by default, so nothing
# is paid for. Add paid fallbacks explicitly, e.g. "ollama,openrouter,groq,fireworks".
LLM_PROVIDERS = [
    name.strip().lower()
    for name in os.getenv("LLM_PROVIDERS", "ollama").split(",")
    if name.strip()
]

_paid_providers = set(LLM_PROVIDERS) - {"ollama"}
if _paid_providers and not (GROQ_API_KEY or FIREWORKS_API_KEY or OPENROUTER_API_KEY or GEMINI_API_KEY):
    warnings.warn(
        "No API key is set (GROQ_API_KEY, FIREWORKS_API_KEY, LLM_ASSISTED_CHAT_MESSENGER, GEMINI_API_KEY). "
        "Only Ollama can be used.",
        UserWarning,
        stacklevel=2,
    )
