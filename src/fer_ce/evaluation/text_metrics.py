"""BLEU and ROUGE of generated explanations against AU-based references.

Inputs:
- a predictions CSV of results/predictions/ (columns image_id, true_label,
  pred_label, explanation; raw_output is optional);
- the reference table of fer_ce.xai.au_reference.build_reference_table.

Scores are computed against two reference sets ("template" and "natural", see
au_reference) and reported overall, per true class and for correct versus
wrong predictions. BLEU: sacrebleu (corpus BLEU and smoothed sentence BLEU,
0-100). ROUGE: rouge-score F1 (rouge1, rouge2, rougeL, 0-1), best match over
the references of an image.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROUGE_TYPES = ("rouge1", "rouge2", "rougeL")


def clean(text):
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    return " ".join(str(text).split())


def reference_columns(ref_df, ref_set):
    if ref_set == "template":
        return ["ref_template"]
    if ref_set == "natural":
        return sorted(
            (c for c in ref_df.columns if c.startswith("ref_natural_")),
            key=lambda c: int(c.rsplit("_", 1)[1]),
        )
    raise ValueError(f"Unknown reference set {ref_set!r}")


def available_reference_sets(ref_df):
    sets = []
    if "ref_template" in ref_df.columns and ref_df["ref_template"].fillna("").str.strip().ne("").any():
        sets.append("template")
    if reference_columns(ref_df, "natural"):
        sets.append("natural")
    return sets


def corpus_bleu(hypotheses, references, lowercase=True):
    """hypotheses: list of str; references: list (per image) of lists of str."""
    import sacrebleu

    if not hypotheses:
        return 0.0
    n_refs = max(len(r) for r in references)
    streams = [[refs[k] if k < len(refs) else refs[0] for refs in references] for k in range(n_refs)]
    return float(sacrebleu.corpus_bleu(hypotheses, streams, lowercase=lowercase).score)


def sentence_bleu(hypothesis, references, lowercase=True):
    import sacrebleu

    if not hypothesis:
        return 0.0
    return float(sacrebleu.sentence_bleu(hypothesis, references, lowercase=lowercase).score)


class RougeMax:
    """ROUGE F1, best value over several references."""

    def __init__(self, use_stemmer=True):
        from rouge_score import rouge_scorer

        self.scorer = rouge_scorer.RougeScorer(list(ROUGE_TYPES), use_stemmer=use_stemmer)

    def __call__(self, hypothesis, references):
        best = {k: 0.0 for k in ROUGE_TYPES}
        if not hypothesis:
            return best
        for ref in references:
            scores = self.scorer.score(ref, hypothesis)
            for k in ROUGE_TYPES:
                best[k] = max(best[k], float(scores[k].fmeasure))
        return best


def load_predictions(path):
    df = pd.read_csv(path, dtype={"image_id": str})
    missing = {"image_id", "true_label", "pred_label", "explanation"} - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    df["explanation"] = df["explanation"].map(clean)
    return df


def merge_with_references(pred_df, ref_df):
    merged = pred_df.merge(
        ref_df.drop(columns=["label"], errors="ignore"), on="image_id", how="inner"
    )
    return merged, len(pred_df) - len(merged)


def score_samples(merged, ref_sets, lowercase=True, use_stemmer=True):
    """Per-sample sentence BLEU and ROUGE for each reference set."""
    rouge = RougeMax(use_stemmer)
    out = merged[["image_id", "true_label", "pred_label", "explanation"]].copy()
    out["correct"] = (merged["true_label"] == merged["pred_label"]).astype(int)
    out["empty"] = (merged["explanation"] == "").astype(int)
    out["length"] = merged["explanation"].str.split().str.len().fillna(0).astype(int)
    for ref_set in ref_sets:
        cols = reference_columns(merged, ref_set)
        bleu, r1, r2, rl = [], [], [], []
        for _, row in merged.iterrows():
            refs = [clean(row[c]) for c in cols if clean(row[c])]
            hyp = row["explanation"]
            if not refs:
                bleu.append(np.nan)
                r1.append(np.nan)
                r2.append(np.nan)
                rl.append(np.nan)
                continue
            bleu.append(sentence_bleu(hyp, refs, lowercase))
            rouge_scores = rouge(hyp, refs)
            r1.append(rouge_scores["rouge1"])
            r2.append(rouge_scores["rouge2"])
            rl.append(rouge_scores["rougeL"])
        out[f"{ref_set}_bleu"] = bleu
        out[f"{ref_set}_rouge1"] = r1
        out[f"{ref_set}_rouge2"] = r2
        out[f"{ref_set}_rougeL"] = rl
    return out


def _summary(samples, merged, ref_sets, lowercase):
    summary = {
        "num_samples": int(len(samples)),
        "empty_explanations": int(samples["empty"].sum()) if len(samples) else 0,
        "mean_length": float(samples["length"].mean()) if len(samples) else 0.0,
    }
    for ref_set in ref_sets:
        cols = reference_columns(merged, ref_set)
        keep = [i for i, (_, row) in enumerate(merged.iterrows()) if any(clean(row[c]) for c in cols)]
        hyps = [merged["explanation"].iloc[i] for i in keep]
        refs = [[clean(merged[c].iloc[i]) for c in cols if clean(merged[c].iloc[i])] for i in keep]
        summary[ref_set] = {
            "corpus_bleu": corpus_bleu(hyps, refs, lowercase),
            "sentence_bleu": float(np.nanmean(samples[f"{ref_set}_bleu"])) if keep else 0.0,
            **{
                k: float(np.nanmean(samples[f"{ref_set}_{k}"])) if keep else 0.0
                for k in ROUGE_TYPES
            },
        }
    return summary


def evaluate_explanations(pred_df, ref_df, ref_sets=None, lowercase=True, use_stemmer=True):
    """Return (per-sample DataFrame, summary dict)."""
    ref_sets = list(ref_sets or available_reference_sets(ref_df))
    merged, unmatched = merge_with_references(pred_df, ref_df)
    samples = score_samples(merged, ref_sets, lowercase, use_stemmer)

    summary = _summary(samples, merged, ref_sets, lowercase)
    summary["unmatched_predictions"] = int(unmatched)
    summary["reference_sets"] = ref_sets
    summary["has_explanations"] = bool(len(samples) and samples["empty"].mean() < 1.0)

    summary["by_correctness"] = {}
    for flag, name in ((1, "correct"), (0, "wrong")):
        mask = (samples["correct"] == flag).to_numpy()
        if mask.any():
            summary["by_correctness"][name] = _summary(
                samples[mask], merged[mask], ref_sets, lowercase
            )

    summary["per_class"] = {}
    for label in sorted(samples["true_label"].unique()):
        mask = (samples["true_label"] == label).to_numpy()
        summary["per_class"][label] = _summary(samples[mask], merged[mask], ref_sets, lowercase)
    return samples, summary


def evaluate_predictions_file(pred_csv, ref_df, ref_sets=None, lowercase=True, use_stemmer=True):
    pred_df = load_predictions(pred_csv)
    samples, summary = evaluate_explanations(pred_df, ref_df, ref_sets, lowercase, use_stemmer)
    summary["model"] = Path(pred_csv).stem
    summary["predictions_file"] = Path(pred_csv).as_posix()
    return samples, summary


def summary_row(summary):
    """Flat row for the comparison table of all models."""
    row = {
        "model": summary.get("model", ""),
        "num_samples": summary["num_samples"],
        "empty_explanations": summary["empty_explanations"],
        "mean_length": round(summary["mean_length"], 2),
    }
    for ref_set in summary["reference_sets"]:
        scores = summary[ref_set]
        row[f"{ref_set}_bleu"] = round(scores["corpus_bleu"], 2)
        for k in ROUGE_TYPES:
            row[f"{ref_set}_{k}"] = round(scores[k], 4)
    return row
