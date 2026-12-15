import pytest

from preprocessing import MessagePreprocessor


@pytest.mark.parametrize("message, expected", [
    ("It costs 1000 euros", "It costs 1000 euros"),
    ("Is it ready by 2000?", "Is it ready by 2000 ?"),
    ("Heyyyy!!! sooo tired", "Hey ! so tired"),
    ("Что такоеееее микросервисы???", "Что такое микросервисы ?"),
    ("Kas ir mākoņdatošana?", "Kas ir mākoņdatošana ?"),
    ("don't use C++", "don't use C++"),
    ("I’m sure it's 50%", "I'm sure it's 50 %"),
    ("Henry VIII, www.site.com", "Henry VIII , www.site.com"),
    ('say "hi"', "say hi"),
    ("😀😀", ""),
    ("", ""),
])
def test_process(message, expected):
    assert MessagePreprocessor().process(message) == expected
