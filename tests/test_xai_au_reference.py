import pandas as pd
import pytest

from fer_ce.data.rafce_labels import CLASS_NAMES
from fer_ce.xai.au_reference import (
    CLASS_PROTOTYPE_AUS,
    FACS,
    au_regions,
    aus_from_row,
    build_reference_table,
    class_emotions,
    class_regions,
    join_cues,
    natural_references,
    parse_aus,
    template_available,
    template_reference,
)
from fer_ce.xai.face_regions import REGIONS


def test_facs_regions_exist_in_face_regions():
    for au, (regions, phrases) in FACS.items():
        assert set(regions) <= set(REGIONS), au
        assert len(phrases) == 3


def test_every_class_has_a_prototype():
    assert set(CLASS_PROTOTYPE_AUS) == set(CLASS_NAMES)
    assert class_regions("Happily surprised") == {"eyebrows", "mouth"}
    assert "nose" not in class_regions("Sadly angry")


def test_aus_from_row_reads_indicator_columns():
    row = pd.Series({"image_id": "0001", "AU1": 1, "AU4": 0, "AU12": 1.0, "AU25": None, "au_raw": "1+12"})
    assert aus_from_row(row) == {1, 12}


def test_au_regions_and_emotions():
    assert au_regions({6, 12, 99}) == {"cheeks", "eyes", "mouth"}
    assert class_emotions("Happily surprised") == ("happiness", "surprise")
    assert class_emotions("Disgustedly surprised") == ("disgust", "surprise")


def test_join_cues():
    assert join_cues(["a"]) == "a"
    assert join_cues(["a", "b", "c"]) == "a, b and c"


def test_natural_references_are_deterministic_and_varied():
    refs = natural_references("Happily surprised", {1, 2, 12, 25}, n=3)
    assert refs == natural_references("Happily surprised", {1, 2, 12, 25}, n=3)
    assert len(set(refs)) == 3
    assert "raised inner eyebrows" in refs[0]
    assert all("happ" not in r.lower() for r in refs)


def test_natural_references_with_label():
    refs = natural_references("Sadly angry", {4, 15}, n=3, include_label=True)
    assert "sadly angry" in refs[0]
    assert "sadness and anger" in refs[1]


def test_reference_without_known_aus():
    assert natural_references("Sadly angry", set(), n=1) == ["No clear facial action is visible."]
    assert natural_references("Sadly angry", {99}, n=1) == ["No clear facial action is visible."]


def test_parse_aus():
    assert parse_aus("1+4+25") == {1, 4, 25}
    assert parse_aus("") == set()
    assert parse_aus(float("nan")) == set()


def test_build_reference_table(tmp_path):
    csv = tmp_path / "test.csv"
    pd.DataFrame(
        [
            {"image_id": "0001", "label": "Happily surprised", "AU1": 1, "AU2": 1, "AU12": 1, "AU25": 1},
            {"image_id": "0002", "label": "Sadly angry", "AU1": 0, "AU2": 0, "AU12": 0, "AU25": 0},
        ]
    ).to_csv(csv, index=False)
    table = build_reference_table(csv, num_natural=2)
    assert table["image_id"].tolist() == ["0001", "0002"]
    assert table.loc[0, "aus"] == "1+2+12+25"
    assert {"ref_natural_1", "ref_natural_2"} <= set(table.columns)
    assert table.loc[1, "num_known_aus"] == 0


def test_template_reference_matches_vision_llm_target():
    if not template_available():
        pytest.skip("fer_ce.prompts.templates not merged yet")
    from fer_ce.prompts.templates import build_explanation

    assert template_reference({12, 1}) == build_explanation([1, 12])
