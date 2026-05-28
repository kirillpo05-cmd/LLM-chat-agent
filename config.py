import os
import warnings

from dotenv import load_dotenv

load_dotenv()

MAX_HISTORY_LENGTH = 20
MODEL_NAME = "llama-3.3-70b-versatile"
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
FIREWORKS_API_KEY = os.getenv("FIREWORKS_API_KEY")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

if not GROQ_API_KEY and not FIREWORKS_API_KEY and not OPENROUTER_API_KEY:
    warnings.warn(
        "No API key is set (GROQ_API_KEY, FIREWORKS_API_KEY, OPENROUTER_API_KEY). "
        "LLM analysis will fall back to the default empty result.",
        UserWarning,
        stacklevel=2,
    )
