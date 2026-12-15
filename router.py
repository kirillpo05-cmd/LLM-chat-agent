"""Pre-filter that skips the LLM for messages that obviously need no annotation.

A message is skipped only if every word in it is small talk from the list below
("ok", "thanks", "спасибо", "paldies", ...), it has no question mark and no digits,
and it is short. Anything else goes to the LLM. The list is deliberately small: a
wrongly skipped message loses an annotation, while an extra LLM call only costs time.

A TF-IDF + SVM router (the baseline classifier) was measured as an alternative and
rejected: trained on English data, it scores Russian and Latvian questions like "ok"
(see evaluate_router.py).
"""
import re

MAX_WORDS = 5

# Lowercase words and short phrases that carry no question and no special term.
SMALL_TALK = {
    # English
    "ok", "okay", "k", "kk", "okey", "fine", "sure", "yes", "yeah", "yep", "yup", "no",
    "nope", "nah", "thanks", "thank", "you", "thx", "ty", "lol", "haha", "hahaha",
    "hehe", "cool", "nice", "great", "good", "awesome", "perfect", "alright", "right",
    "got", "it", "see", "later", "soon", "tomorrow", "bye", "goodbye", "night", "morning",
    "hi", "hello", "hey", "np", "problem", "welcome", "too", "same", "agreed", "deal",
    "done", "understood", "noted", "please", "wow", "oh", "ah", "hmm", "a", "lot", "so", "much",
    "very", "talk", "and", "the", "sounds", "me", "all", "ttyl", "brb", "omg",
    # Russian
    "ок", "окей", "ага", "угу", "да", "нет", "спасибо", "спс", "благодарю", "пожалуйста",
    "хорошо", "ладно", "понял", "поняла", "понятно", "ясно", "отлично", "супер", "класс",
    "круто", "норм", "нормально", "пока", "привет", "здравствуй", "здравствуйте", "добрый",
    "день", "вечер", "утро", "доброе", "спокойной", "ночи", "до", "завтра", "встречи",
    "скорого", "увидимся", "договорились", "конечно", "давай", "хаха", "ахах", "лол",
    "ого", "вау", "большое", "тебе", "тоже", "и", "очень", "всё", "все", "так", "ну",
    # Latvian
    "labi", "jā", "ja", "nē", "ne", "paldies", "liels", "lūdzu", "sveiki", "sveiks",
    "čau", "cau", "atā", "ata", "uz", "redzēšanos", "tiekamies", "rīt", "sapratu",
    "skaidrs", "lieliski", "super", "forši", "protams", "norunāts", "arlabunakti",
    "labrīt", "labdien", "labvakar", "tev", "arī", "ļoti", "nu",
}

_WORD = re.compile(r"[^\W\d_]+")


def is_small_talk(message: str) -> bool:
    """True if the message needs no annotation and the LLM can be skipped."""
    text = message.strip().lower().replace("ё", "е") if message else ""
    if not text or "?" in text or any(char.isdigit() for char in text):
        return False
    words = _WORD.findall(text)
    if not words:
        # Only emojis or punctuation.
        return True
    if len(words) > MAX_WORDS:
        return False
    vocabulary = {word.replace("ё", "е") for word in SMALL_TALK}
    return all(word in vocabulary for word in words)
