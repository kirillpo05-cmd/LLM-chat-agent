import os
import warnings

from dotenv import load_dotenv

load_dotenv()

MAX_HISTORY_LENGTH = 10
MODEL_NAME = "llama-3.3-70b-versatile"
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
FIREWORKS_API_KEY = os.getenv("FIREWORKS_API_KEY")

if not GROQ_API_KEY and not FIREWORKS_API_KEY:
    warnings.warn(
        "Neither GROQ_API_KEY nor FIREWORKS_API_KEY is set. "
        "LLM analysis will fall back to the default empty result.",
        UserWarning,
        stacklevel=2,
    )
