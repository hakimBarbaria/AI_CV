import pytest

from fer_ce.data.rafce_labels import (
    CLASS_NAMES,
    load_rafce_annotations,
    parse_au_string,
)


def write(path, lines):
    path.write_text("\r\n".join(lines), encoding="utf-8")


def test_parse_au_string_variants():
    assert parse_au_string("1+4+25") == {1, 4, 25}
    assert parse_au_string("L12+24") == {12, 24}
    assert parse_au_string("null") == set()
    assert parse_au_string("t23+AD19+BL18+L12L") == {23, 19, 18, 12}


def test_parse_au_string_rejects_garbage():
    with pytest.raises(ValueError):
        parse_au_string("smile")


def test_load_annotations(tmp_path):
    emo = tmp_path / "emo.txt"
    au = tmp_path / "au.txt"
    part = tmp_path / "part.txt"
    write(emo, ["0001.jpg 0", "0002.jpg 13", "0003.jpg 5"])
    write(au, ["0001.jpg 1+4", "0002.jpg null", "0003.jpg L12+24"])
    write(part, ["0001.jpg 0", "0002.jpg 2", "0003.jpg 1"])

    df = load_rafce_annotations(emo, au, part)

    assert len(df) == 3
    assert df.loc[0, "label"] == CLASS_NAMES[0]
    assert df.loc[1, "label"] == "Happily sad"
    assert df["split"].tolist() == ["train", "val", "test"]
    assert df.loc[0, "AU1"] == 1 and df.loc[0, "AU4"] == 1 and df.loc[0, "AU12"] == 0
    assert df.loc[1, [c for c in df.columns if c.startswith("AU")]].sum() == 0
    assert df.loc[2, "AU12"] == 1 and df.loc[2, "AU24"] == 1


def test_mismatched_files_raise(tmp_path):
    emo = tmp_path / "emo.txt"
    au = tmp_path / "au.txt"
    part = tmp_path / "part.txt"
    write(emo, ["0001.jpg 0"])
    write(au, ["0001.jpg null"])
    write(part, ["0002.jpg 0"])
    with pytest.raises(ValueError):
        load_rafce_annotations(emo, au, part)
