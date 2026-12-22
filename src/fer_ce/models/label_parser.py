import re

from fer_ce.data.rafce_labels import CLASS_NAMES

UNKNOWN = "unknown"

EMOTION_PATTERNS = {
    "happy": r"happ(?:y|ily|iness)|joy\w*|cheerful\w*",
    "sad": r"sad(?:ly|ness)?|sorrow\w*",
    "fear": r"fear\w*|afraid|scared|frighten\w*|terrif\w*",
    "anger": r"angry|angrily|anger|furious\w*",
    "surprise": r"surpris\w*|astonish\w*|shock\w*",
    "disgust": r"disgust\w*",
}
EMOTION_REGEX = {k: re.compile(rf"\b(?:{v})\b") for k, v in EMOTION_PATTERNS.items()}

STEM_BY_WORD = {
    "happily": "happy",
    "sadly": "sad",
    "fearfully": "fear",
    "angrily": "anger",
    "disgustedly": "disgust",
    "surprised": "surprise",
    "fearful": "fear",
    "angry": "anger",
    "disgusted": "disgust",
    "sad": "sad",
    "happy": "happy",
}

EMOTION_LINE = re.compile(r"emotion\s*[:\-]\s*(.+)", re.IGNORECASE)
EXPLANATION_SPLIT = re.compile(
    r"(?:^|\n|\.\s+)\s*(?:explanation|reason|because|cues?|facial cues?)\s*[:\-]?",
    re.IGNORECASE,
)


def class_emotions(class_name):
    first, second = class_name.lower().split()
    return STEM_BY_WORD[first], STEM_BY_WORD[second]


def split_response(text):
    """Split a model answer into (label_text, explanation)."""
    text = (text or "").strip()
    explanation = ""
    match = re.search(r"explanation\s*[:\-]\s*", text, re.IGNORECASE)
    if match:
        explanation = text[match.end():].strip()
        head = text[: match.start()].strip()
    else:
        head = text
    emotion = EMOTION_LINE.search(head)
    if emotion:
        head = emotion.group(1).strip().splitlines()[0]
    elif not match:
        # free text: keep the first sentence as the label part, the rest as explanation
        parts = re.split(r"(?<=[.!?])\s+", head, maxsplit=1)
        head = parts[0]
        explanation = parts[1].strip() if len(parts) > 1 else ""
    return head, explanation


def find_emotions(text):
    """Emotion stems mentioned in text, ordered by first occurrence."""
    found = []
    lowered = text.lower()
    for stem, regex in EMOTION_REGEX.items():
        m = regex.search(lowered)
        if m:
            found.append((m.start(), stem))
    return [stem for _, stem in sorted(found)]


def parse_label(text, class_names=None):
    """Return one of the class names, or "unknown" if no valid label is found."""
    class_names = list(class_names or CLASS_NAMES)
    head, _ = split_response(text)
    lowered = head.lower()

    for name in sorted(class_names, key=len, reverse=True):
        if name.lower() in lowered:
            return name

    emotions = find_emotions(head)
    if len(emotions) < 2:
        return UNKNOWN
    first_two = emotions[:2]
    ordered = {class_emotions(c): c for c in class_names}
    if tuple(first_two) in ordered:
        return ordered[tuple(first_two)]
    # the model may have swapped the two emotions ("surprised and happy")
    swapped = tuple(reversed(first_two))
    if swapped in ordered:
        return ordered[swapped]
    return UNKNOWN


def parse_response(text, class_names=None):
    """Return (label, explanation) from a raw generation."""
    label = parse_label(text, class_names)
    _, explanation = split_response(text)
    return label, explanation
