from fer_ce.data.rafce_labels import CLASS_NAMES

# Facial Action Units -> (face region, short description). Used to build the
# supervised explanation target for LoRA fine-tuning from the RAF-CE AU labels.
AU_CUES = {
    1: ("eyebrows", "raised inner eyebrows"),
    2: ("eyebrows", "raised outer eyebrows"),
    4: ("eyebrows", "lowered and drawn-together eyebrows"),
    5: ("eyes", "widened upper eyelids"),
    6: ("eyes", "raised cheeks and narrowed eyes"),
    7: ("eyes", "tightened eyelids"),
    9: ("nose", "wrinkled nose"),
    10: ("mouth", "raised upper lip"),
    12: ("mouth", "raised lip corners"),
    15: ("mouth", "lowered lip corners"),
    16: ("mouth", "lowered lower lip"),
    17: ("mouth", "raised chin and pushed-up lower lip"),
    20: ("mouth", "horizontally stretched lips"),
    23: ("mouth", "tightened lips"),
    24: ("mouth", "pressed lips"),
    25: ("mouth", "parted lips"),
    26: ("mouth", "dropped jaw"),
    27: ("mouth", "stretched open mouth"),
}

OUTPUT_FORMAT = "Emotion: <one of the classes>\nExplanation: <facial cues>"

PROMPTS = {
    "direct": (
        "Which compound facial expression does this person show? "
        "Choose exactly one of: {classes}. Answer with the class name only."
    ),
    "classify_explain": (
        "Describe the emotional state of this person and explain which facial cues "
        "contribute to it (e.g., eyebrows, eyes, mouth, muscle tension). "
        "The emotion must be exactly one of: {classes}. "
        "Answer in this format:\n" + OUTPUT_FORMAT
    ),
    "cues_first": (
        "Look carefully at the eyebrows, eyes, nose and mouth of this person, then "
        "name the compound emotion they express. "
        "Possible emotions: {classes}. "
        "Answer in this format:\n" + OUTPUT_FORMAT
    ),
}


def build_prompt(name="classify_explain", class_names=None):
    if name not in PROMPTS:
        raise KeyError(f"Unknown prompt {name!r}, available: {sorted(PROMPTS)}")
    classes = ", ".join(class_names or CLASS_NAMES)
    return PROMPTS[name].format(classes=classes)


def aus_to_cues(active_aus):
    """Group active AU numbers into {region: [descriptions]} (known AUs only)."""
    cues = {}
    for number in sorted(active_aus):
        if number in AU_CUES:
            region, text = AU_CUES[number]
            cues.setdefault(region, []).append(text)
    return cues


def build_explanation(active_aus):
    cues = aus_to_cues(active_aus)
    if not cues:
        return "No clear facial action units are visible."
    parts = [f"{region}: {', '.join(texts)}" for region, texts in cues.items()]
    return "Visible cues - " + "; ".join(parts) + "."


def build_target(label, active_aus=None, with_explanation=True):
    """Supervised answer used for LoRA fine-tuning."""
    answer = f"Emotion: {label}"
    if with_explanation:
        answer += f"\nExplanation: {build_explanation(active_aus or [])}"
    return answer
