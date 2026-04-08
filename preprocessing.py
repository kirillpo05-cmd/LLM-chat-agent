import re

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


class MessagePreprocessor:
    """Handles message preprocessing: normalization, tokenization, and character filtering.

    Three steps:
      1. Normalization — applied to the raw string before tokenization:
         - Repeated letters/digits collapsed (Heyyyy > Hey)
         - Repeated punctuation collapsed (!!!  > !)
      2. Tokenization — split the normalized string into tokens via NLTK word_tokenize.
      3. Character filtering — remove tokens that contain only disallowed characters;
         keep only letters, digits, and basic punctuation . , ? ! : ;
    """

    def process(self, message: str) -> str:
        # Step 1: normalization on the raw string.
        # 1a: collapse letters/digits repeated more than twice (Heyyyy > Hey, sooo > so)
        normalized = re.sub(r'([a-zA-Z0-9])\1{2,}', r'\1', message)
        # 1b: collapse punctuation repeated more than once (!!!>!, ??>?)
        normalized = re.sub(r'([^\w\s])\1+', r'\1', normalized)

        # Step 2: tokenize the normalized string.
        tokens = word_tokenize(normalized)

        # Step 3: filter each token — keep only allowed characters.
        cleaned = []
        for token in tokens:
            token = re.sub(r'[^a-zA-Z0-9.,?!:;]', '', token)
            if token:
                cleaned.append(token)

        return ' '.join(cleaned).strip()


if __name__ == "__main__":
    pre = MessagePreprocessor()
    examples = [
        "Sooooo tired today &&& cannot focus on anything",
        "What is the best way to learn Python??",
        "Hello world!!! This is a TEST message #123",
        "Heyyyy!!! What is the bessst way to learn Python?? I am really confused...",
    ]
    for msg in examples:
        print(f"INPUT:  {msg!r}")
        print(f"OUTPUT: {pre.process(msg)!r}")
        print()
