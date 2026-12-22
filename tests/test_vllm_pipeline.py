import pandas as pd
import pytest
from PIL import Image

from fer_ce.data.rafce_labels import CLASS_NAMES
from fer_ce.prompts.templates import (
    PROMPTS,
    aus_to_cues,
    build_explanation,
    build_prompt,
    build_target,
)
from fer_ce.training import train_vllm_lora as t


def test_prompts_list_all_classes():
    for name in PROMPTS:
        prompt = build_prompt(name)
        assert all(c in prompt for c in CLASS_NAMES)
    with pytest.raises(KeyError):
        build_prompt("nope")


def test_au_explanations():
    assert aus_to_cues({4, 25, 99}) == {
        "eyebrows": ["lowered and drawn-together eyebrows"],
        "mouth": ["parted lips"],
    }
    assert "eyebrows" in build_explanation([4])
    assert build_explanation([]).startswith("No clear")
    target = build_target("Sadly angry", [4, 7])
    assert target.startswith("Emotion: Sadly angry\nExplanation:")
    assert build_target("Sadly angry", with_explanation=False) == "Emotion: Sadly angry"


class FakeLLM:
    def predict(self, images, prompt, class_names=None):
        return [
            {"label": CLASS_NAMES[0], "explanation": "wide eyes", "raw": "Emotion: x"}
            for _ in images
        ]


def test_generate_predictions_and_metrics(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    splits = tmp_path / "data" / "splits"
    splits.mkdir(parents=True)
    rows = []
    for i in range(4):
        Image.new("RGB", (8, 8)).save(tmp_path / f"{i}.png")
        label = CLASS_NAMES[i % 2]
        rows.append({"image_id": str(i), "image_path": f"{i}.png", "label": label,
                     "label_id": i % 2, "AU4": 1, "AU25": 0})
    pd.DataFrame(rows).to_csv(splits / "test.csv", index=False)
    data_cfg = {"paths": {"splits_dir": "data/splits"}, "columns": {"au_prefix": "AU"}}

    dataset, subset = t.make_dataset(data_cfg, CLASS_NAMES, "test", limit=3)
    assert len(subset) == 3
    assert t.active_au_numbers(dataset, dataset[0]["aus"]) == [4]

    df = t.generate_predictions(FakeLLM(), t.make_loader(subset, 2), "p", CLASS_NAMES)
    assert list(df.columns[:4]) == ["image_id", "true_label", "pred_label", "explanation"]
    assert len(df) == 3

    logger = t.get_logger("test_vllm")
    metrics = t.evaluate_and_save(df, CLASS_NAMES, "fake", {"prompt": "p"}, logger)
    assert metrics["type"] == "vision_llm" and metrics["num_invalid_predictions"] == 0
    assert (tmp_path / "results" / "metrics" / "fake.json").exists()
    assert (tmp_path / "results" / "predictions" / "fake.csv").exists()
