import re
import unicodedata

import nltk
from nltk.tokenize import word_tokenize


def _ensure_nltk_data():
    """Download required NLTK data only if it isn't already present."""
    resources = {
        "tokenizers/punkt": "punkt",
        "tokenizers/punkt_tab": "punkt_tab",
    }
    for path, package in resources.items():
        try:
            nltk.data.find(path)
        except (LookupError, OSError):
            nltk.download(package, quiet=True)


_ensure_nltk_data()


# Letters repeated 3+ times (Heyyyy). "www" and Roman numerals (VIII) are matched
# first, without a group, so they are left untouched. Digits are never collapsed.
_REPEATED_LETTERS = re.compile(r"\b(?:www|[IVXLCDM]+)\b|([^\W\d_])\1{2,}")

# Besides letters and digits, keep symbols that carry meaning (C++, 50%, $5, R&D).
_ALLOWED_SYMBOLS = set(".,?!:;'+-#%$€£/&@_=()")

# Pieces that NLTK splits off contractions (don't > do + n't).
_CONTRACTIONS = {"n't", "'s", "'re", "'ve", "'ll", "'d", "'m"}


def _is_allowed(char: str) -> bool:
    # Unicode categories: L = letters, M = combining marks, N = digits (any language).
    return char in _ALLOWED_SYMBOLS or unicodedata.category(char)[0] in "LMN"


class MessagePreprocessor:
    """Handles message preprocessing: normalization, tokenization, and character filtering.

    Three steps:
      1. Normalization — applied to the raw string before tokenization:
         - Repeated letters collapsed (Heyyyy > Hey); numbers stay unchanged
         - Repeated punctuation collapsed (!!!  > !)
      2. Tokenization — split the normalized string into tokens via NLTK word_tokenize.
      3. Character filtering — keep letters and digits of any language, basic
         punctuation, and meaningful symbols; drop the rest (e.g. emojis).
    """

    def process(self, message: str) -> str:
        # Step 1: normalization on the raw string.
        normalized = unicodedata.normalize("NFC", message).replace("’", "'")
        # 1a: collapse letters repeated more than twice (Heyyyy > Hey, sooo > so)
        normalized = _REPEATED_LETTERS.sub(lambda m: m.group(1) or m.group(0), normalized)
        # 1b: collapse repeated sentence punctuation (!!! > !, ?? > ?) and any other
        # symbol repeated more than twice (&&& > &), so that C++ and :: survive.
        normalized = re.sub(r"([.,?!;])\1+", r"\1", normalized)
        normalized = re.sub(r"([^\w\s])\1{2,}", r"\1", normalized)

        # Step 2: tokenize the normalized string.
        tokens = word_tokenize(normalized)

        # Step 3: filter each token — keep only allowed characters.
        cleaned = []
        for token in tokens:
            if token in ("``", "''"):  # NLTK's replacement for double quotes
                continue
            token = "".join(char for char in token if _is_allowed(char))
            if not token:
                continue
            if cleaned and token.lower() in _CONTRACTIONS:
                cleaned[-1] += token
            else:
                cleaned.append(token)

        return " ".join(cleaned)


if __name__ == "__main__":
    pre = MessagePreprocessor()
    examples = [
        "Sooooo tired today &&& cannot focus on anything",
        "What is the best way to learn Python??",
        "Hello world!!! This is a TEST message #123",
        "Heyyyy!!! What is the bessst way to learn Python?? I am really confused...",
        "It costs 1000 euros, don't use C++",
        "Что такое микросервисы???",
    ]
    for msg in examples:
        print(f"INPUT:  {msg!r}")
        print(f"OUTPUT: {pre.process(msg)!r}")
        print()
