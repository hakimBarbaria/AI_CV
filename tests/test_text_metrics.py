import pandas as pd
import pytest

pytest.importorskip("sacrebleu")
pytest.importorskip("rouge_score")

from fer_ce.evaluation.text_metrics import (  # noqa: E402
    RougeMax,
    available_reference_sets,
    corpus_bleu,
    evaluate_explanations,
    evaluate_predictions_file,
    sentence_bleu,
    summary_row,
)


def make_refs():
    return pd.DataFrame(
        {
            "image_id": ["1", "2", "3"],
            "label": ["Happily surprised", "Sadly angry", "Sadly angry"],
            "ref_template": [
                "Visible cues - eyebrows: raised inner eyebrows; mouth: raised lip corners.",
                "Visible cues - eyebrows: lowered eyebrows; mouth: lowered lip corners.",
                "Visible cues - eyebrows: lowered eyebrows; mouth: lowered lip corners.",
            ],
            "ref_natural_1": [
                "The face shows raised inner eyebrows and raised lip corners.",
                "The face shows frowning brows and lowered lip corners.",
                "The face shows frowning brows and lowered lip corners.",
            ],
            "ref_natural_2": [
                "Visible facial cues include inner brows pulled up and a smile.",
                "Visible facial cues include eyebrows drawn together and a downturned mouth.",
                "Visible facial cues include eyebrows drawn together and a downturned mouth.",
            ],
        }
    )


def make_preds():
    return pd.DataFrame(
        {
            "image_id": ["1", "2", "3", "999"],
            "true_label": ["Happily surprised", "Sadly angry", "Sadly angry", "Sadly angry"],
            "pred_label": ["Happily surprised", "Sadly angry", "Happily sad", "unknown"],
            "explanation": [
                "The face shows raised inner eyebrows and raised lip corners.",
                "frowning brows and a downturned mouth",
                "",
                "whatever",
            ],
        }
    )


def test_identical_text_gets_top_scores():
    text = "The face shows raised inner eyebrows and raised lip corners."
    assert sentence_bleu(text, [text]) == pytest.approx(100.0)
    assert RougeMax()(text, ["unrelated words here", text])["rougeL"] == pytest.approx(1.0)


def test_empty_hypothesis_scores_zero():
    assert sentence_bleu("", ["some reference"]) == 0.0
    assert RougeMax()("", ["some reference"])["rouge1"] == 0.0


def test_corpus_bleu_handles_uneven_reference_counts():
    score = corpus_bleu(["a smile and raised brows", "lowered brows"], [["a smile and raised brows"], ["lowered brows", "frown"]])
    assert score == pytest.approx(100.0)


def test_available_reference_sets():
    refs = make_refs()
    assert available_reference_sets(refs) == ["template", "natural"]
    refs["ref_template"] = ""
    assert available_reference_sets(refs) == ["natural"]


def test_evaluate_explanations_summary():
    samples, summary = evaluate_explanations(make_preds(), make_refs())
    assert summary["num_samples"] == 3
    assert summary["unmatched_predictions"] == 1
    assert summary["empty_explanations"] == 1
    assert summary["has_explanations"]
    assert samples.loc[0, "natural_bleu"] == pytest.approx(100.0)
    assert samples.loc[2, "natural_rougeL"] == 0.0
    assert summary["natural"]["rougeL"] > summary["template"]["rougeL"]
    assert set(summary["by_correctness"]) == {"correct", "wrong"}
    assert set(summary["per_class"]) == {"Happily surprised", "Sadly angry"}
    row = summary_row({**summary, "model": "m"})
    assert row["model"] == "m" and "template_bleu" in row and "natural_rouge2" in row


def test_evaluate_predictions_file_keeps_string_ids(tmp_path):
    preds = make_preds()
    preds["image_id"] = ["0001", "0002", "0003", "0999"]
    refs = make_refs()
    refs["image_id"] = ["0001", "0002", "0003"]
    path = tmp_path / "blip2_zeroshot_classify_explain.csv"
    preds.to_csv(path, index=False)
    samples, summary = evaluate_predictions_file(path, refs)
    assert summary["model"] == "blip2_zeroshot_classify_explain"
    assert summary["num_samples"] == 3
    assert samples["image_id"].tolist() == ["0001", "0002", "0003"]


def test_missing_columns_raise(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"image_id": ["1"], "pred_label": ["x"]}).to_csv(path, index=False)
    with pytest.raises(ValueError):
        evaluate_predictions_file(path, make_refs())
