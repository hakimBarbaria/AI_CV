import pytest

from fer_ce.data.rafce_labels import CLASS_NAMES
from fer_ce.models.label_parser import UNKNOWN, parse_label, parse_response, split_response


@pytest.mark.parametrize("name", CLASS_NAMES)
def test_exact_class_name_roundtrip(name):
    assert parse_label(name) == name
    assert parse_label(f"Emotion: {name}\nExplanation: wide eyes and open mouth.") == name
    assert parse_label(name.lower() + ".") == name


def test_every_class_has_unique_emotion_pair():
    from fer_ce.models.label_parser import class_emotions

    assert len({frozenset(class_emotions(c)) for c in CLASS_NAMES}) == len(CLASS_NAMES)


def test_free_text_variants():
    assert parse_label("The person looks happy and surprised.") == "Happily surprised"
    assert parse_label("Surprised and happy") == "Happily surprised"
    assert parse_label("a mix of sadness and fear") == "Sadly fearful"
    assert parse_label("Emotion: angry and disgusted") == "Angrily disgusted"


def test_explanation_does_not_leak_into_label():
    text = "Emotion: Sadly angry\nExplanation: the mouth looks happy and the eyes surprised."
    assert parse_label(text) == "Sadly angry"


def test_unknown_when_missing_or_single_emotion():
    assert parse_label("") == UNKNOWN
    assert parse_label(None) == UNKNOWN
    assert parse_label("a man standing outside") == UNKNOWN
    assert parse_label("Emotion: happy") == UNKNOWN
    assert parse_label("Emotion: happy and sad and fear") == "Happily sad"


def test_split_response():
    label, expl = split_response("Emotion: Happily sad\nExplanation: raised cheeks.")
    assert label == "Happily sad"
    assert expl == "raised cheeks."
    assert parse_response("Emotion: Happily sad\nExplanation: raised cheeks.") == (
        "Happily sad",
        "raised cheeks.",
    )
