"""Reference explanations built from the RAF-CE Action Unit annotations.

Two kinds of references, because they answer two different questions:

- "template": the exact text used by fer_ce.prompts.templates.build_explanation
  (Idriss) as the LoRA training target. BLEU/ROUGE against it measures how well
  a model reproduces the AU-based target. LoRA models are trained on this text,
  so their scores are expected to be much higher than zero-shot ones: this is
  a property of the setup, not a sign of better explanations.
- "natural": several plain-English paraphrases written from the AUs with the
  FACS table below. They are fairer to zero-shot models, which do not know the
  template format.

The FACS table also gives the face regions of each AU, in the region names of
fer_ce.xai.face_regions, for the image <-> text alignment of the XAI analysis.
"""
from pathlib import Path

import pandas as pd

# AU -> (face regions, natural phrases). Phrases are cycled across references.
FACS = {
    1: (("eyebrows",), ("raised inner eyebrows", "inner brows pulled up", "lifted inner corners of the eyebrows")),
    2: (("eyebrows",), ("raised outer eyebrows", "outer brows lifted", "arched eyebrows")),
    4: (("eyebrows",), ("lowered and knitted eyebrows", "frowning brows", "eyebrows drawn together")),
    5: (("eyes",), ("widened eyes", "raised upper eyelids", "wide open eyes")),
    6: (("cheeks", "eyes"), ("raised cheeks", "cheeks pushed up toward the eyes", "squinting eyes from raised cheeks")),
    7: (("eyes",), ("tightened eyelids", "narrowed eyes", "tense lower eyelids")),
    9: (("nose",), ("a wrinkled nose", "wrinkles on the nose", "a scrunched nose")),
    10: (("mouth",), ("a raised upper lip", "upper lip pulled up", "a lifted upper lip")),
    11: (("cheeks",), ("deepened nasolabial folds", "pronounced folds beside the nose", "deeper smile lines")),
    12: (("mouth",), ("raised lip corners", "a smile", "mouth corners pulled up")),
    13: (("mouth", "cheeks"), ("sharply pulled lip corners", "puffed cheeks at the mouth corners", "tight upward lip corners")),
    14: (("mouth",), ("dimpled mouth corners", "tightened mouth corners", "dimples at the lip corners")),
    15: (("mouth",), ("lowered lip corners", "mouth corners pulled down", "a downturned mouth")),
    16: (("mouth",), ("a lowered lower lip", "lower lip pulled down", "a dropped lower lip")),
    17: (("chin",), ("a raised chin", "chin pushed up", "a wrinkled chin")),
    18: (("mouth",), ("puckered lips", "pouting lips", "lips pushed forward")),
    20: (("mouth",), ("horizontally stretched lips", "lips stretched sideways", "tense stretched lips")),
    22: (("mouth",), ("funneled lips", "lips shaped into a funnel", "flared lips")),
    23: (("mouth",), ("tightened lips", "tense narrowed lips", "lips held tight")),
    24: (("mouth",), ("pressed lips", "lips pressed together", "firmly closed lips")),
    25: (("mouth",), ("parted lips", "slightly open lips", "lips apart")),
    26: (("mouth", "chin"), ("a dropped jaw", "an open jaw", "a lowered jaw")),
    27: (("mouth",), ("a stretched open mouth", "a wide open mouth", "a mouth stretched open")),
    28: (("mouth",), ("sucked-in lips", "lips drawn inward", "lips pulled into the mouth")),
    43: (("eyes",), ("closed eyes", "shut eyes", "eyes closed")),
    45: (("eyes",), ("blinking eyes", "a blink", "briefly closed eyes")),
}

# Prototypical AUs of each compound class. First 12 classes: Du, Tao & Martinez,
# "Compound facial expressions of emotion", PNAS 2014 (Table 1). The last two are
# not in Du et al.: approximated as the union of the basic-emotion prototypes.
CLASS_PROTOTYPE_AUS = {
    "Happily surprised": (1, 2, 12, 25),
    "Happily disgusted": (10, 12, 25),
    "Sadly fearful": (1, 4, 20, 25),
    "Sadly angry": (4, 15),
    "Sadly surprised": (1, 4, 25, 26),
    "Sadly disgusted": (4, 10),
    "Fearfully angry": (4, 20, 25),
    "Fearfully surprised": (1, 2, 5, 20, 25),
    "Fearfully disgusted": (1, 4, 10, 20, 25),
    "Angrily surprised": (4, 25, 26),
    "Angrily disgusted": (4, 10, 17),
    "Disgustedly surprised": (1, 2, 5, 10),
    "Happily fearful": (1, 2, 5, 12, 20, 25),
    "Happily sad": (1, 4, 6, 12, 15),
}

EMOTION_NOUNS = {
    "happily": "happiness",
    "sadly": "sadness",
    "fearfully": "fear",
    "angrily": "anger",
    "disgustedly": "disgust",
    "surprised": "surprise",
    "disgusted": "disgust",
    "fearful": "fear",
    "angry": "anger",
    "sad": "sadness",
}

_TEMPLATES_NO_LABEL = (
    "The face shows {cues}.",
    "Visible facial cues include {cues}.",
    "{Cues} can be seen on the face.",
)
_TEMPLATES_LABEL = (
    "The person looks {label}: the face shows {cues}.",
    "{Cues} on the face indicate a mixture of {emo1} and {emo2}.",
    "The expression is {label}, with {cues}.",
)
_NO_CUE_NO_LABEL = "No clear facial action is visible."
_NO_CUE_LABEL = "The person looks {label}, although no clear facial action is visible."


def aus_from_row(row, au_prefix="AU"):
    """Active AU numbers of one split-CSV row (columns AU1 ... AU43 set to 1)."""
    active = set()
    for column, value in row.items():
        column = str(column)
        if column.startswith(au_prefix) and column[len(au_prefix):].isdigit():
            if pd.notna(value) and float(value) > 0:
                active.add(int(column[len(au_prefix):]))
    return active


def known_aus(aus):
    return sorted(a for a in aus if a in FACS)


def au_regions(aus):
    """Face regions moved by a set of AUs."""
    regions = set()
    for au in aus:
        if au in FACS:
            regions.update(FACS[au][0])
    return regions


def class_regions(label):
    """Regions expected for a compound class from its prototype AUs."""
    return au_regions(CLASS_PROTOTYPE_AUS.get(label, ()))


def class_emotions(label):
    words = label.lower().split()
    return tuple(EMOTION_NOUNS.get(w, w) for w in words[:2])


def join_cues(phrases):
    if not phrases:
        return ""
    if len(phrases) == 1:
        return phrases[0]
    return ", ".join(phrases[:-1]) + " and " + phrases[-1]


def cue_phrases(aus, variant=0):
    """One phrase per known AU, `variant` selects the paraphrase."""
    return [FACS[a][1][variant % len(FACS[a][1])] for a in known_aus(aus)]


def natural_references(label, aus, n=3, include_label=False):
    """`n` deterministic plain-English references for one image."""
    refs = []
    emo1, emo2 = class_emotions(label) if label else ("", "")
    for i in range(n):
        cues = join_cues(cue_phrases(aus, i))
        if not cues:
            text = _NO_CUE_LABEL if include_label else _NO_CUE_NO_LABEL
        else:
            templates = _TEMPLATES_LABEL if include_label else _TEMPLATES_NO_LABEL
            text = templates[i % len(templates)]
        text = text.format(
            cues=cues,
            Cues=cues[:1].upper() + cues[1:],
            label=(label or "").lower(),
            emo1=emo1,
            emo2=emo2,
        )
        refs.append(text)
    return refs


def template_reference(aus):
    """AU-based LoRA target of fer_ce.prompts.templates (Vision-LLM part).

    Imported lazily: the module comes with the Vision-LLM branch.
    """
    try:
        from fer_ce.prompts.templates import build_explanation
    except ImportError as exc:
        raise ImportError(
            "fer_ce.prompts.templates is missing: merge the Vision-LLM branch into main"
        ) from exc
    return build_explanation(sorted(aus))


def template_available():
    try:
        import fer_ce.prompts.templates  # noqa: F401
    except ImportError:
        return False
    return True


def build_reference_table(split_csv, au_prefix="AU", num_natural=3, include_label=False):
    """One row per image: image_id, label, aus, ref_template, ref_natural_1..n.

    The table is derived from RAF-CE annotations: keep it out of git
    (write it under outputs/, see data/README.md).
    """
    df = pd.read_csv(split_csv, dtype={"image_id": str})
    use_template = template_available()
    rows = []
    for _, row in df.iterrows():
        aus = aus_from_row(row, au_prefix)
        label = str(row["label"])
        record = {
            "image_id": str(row["image_id"]),
            "label": label,
            "aus": "+".join(str(a) for a in sorted(aus)),
            "num_known_aus": len(known_aus(aus)),
            "ref_template": template_reference(aus) if use_template else "",
        }
        for i, text in enumerate(natural_references(label, aus, num_natural, include_label), 1):
            record[f"ref_natural_{i}"] = text
        rows.append(record)
    return pd.DataFrame(rows)


def save_reference_table(table, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return Path(path)


def parse_aus(value):
    """'1+4+25' -> {1, 4, 25} (format of the `aus` column of the reference table)."""
    if value is None or (isinstance(value, float) and pd.isna(value)) or str(value).strip() == "":
        return set()
    return {int(v) for v in str(value).split("+") if v.strip().isdigit()}
