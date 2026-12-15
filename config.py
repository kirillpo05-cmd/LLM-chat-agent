import os
import warnings

from dotenv import load_dotenv

load_dotenv()

MAX_HISTORY_LENGTH = 20
MODEL_NAME = "llama-3.3-70b-versatile"
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
FIREWORKS_API_KEY = os.getenv("FIREWORKS_API_KEY")
OPENROUTER_API_KEY = os.getenv("LLM_ASSISTED_CHAT_MESSENGER") or os.getenv("OPENROUTER_API_KEY")

# Local model served by Ollama (free, runs on this computer).
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")

# Providers tried in this order, comma-separated. Only Ollama by default, so nothing
# is paid for. Add paid fallbacks explicitly, e.g. "ollama,openrouter,groq,fireworks".
LLM_PROVIDERS = [
    name.strip().lower()
    for name in os.getenv("LLM_PROVIDERS", "ollama").split(",")
    if name.strip()
]

_paid_providers = set(LLM_PROVIDERS) - {"ollama"}
if _paid_providers and not (GROQ_API_KEY or FIREWORKS_API_KEY or OPENROUTER_API_KEY):
    warnings.warn(
        "No API key is set (GROQ_API_KEY, FIREWORKS_API_KEY, LLM_ASSISTED_CHAT_MESSENGER). "
        "Only Ollama can be used.",
        UserWarning,
        stacklevel=2,
    )
