# FER-CE : Vision-LLM pour la reconnaissance des expressions composees

Equipe : Hakim, Idriss, Azer

## Installation

```
pip install -r requirements.txt
pip install -e .
```

Placer les fichiers RAF-CE comme indique dans `data/README.md`, puis :

## Pipeline

```
python scripts/prepare_data.py
python scripts/train.py --config configs/baselines/resnet50.yaml
python scripts/train.py --config configs/baselines/vit_b16.yaml
python scripts/train.py --config configs/baselines/swin_t.yaml
python scripts/train.py --config configs/baselines/clip_probe.yaml
python scripts/train.py --config configs/vllm/clip_zeroshot.yaml
python scripts/train.py --config configs/vllm/blip2_zeroshot.yaml
python scripts/train.py --config configs/vllm/blip2_lora.yaml
python scripts/train.py --config configs/vllm/qwen_vl_zeroshot.yaml
python scripts/train.py --config configs/vllm/qwen_vl_lora.yaml
python scripts/train.py --config configs/vllm/llava_zeroshot.yaml
python scripts/train.py --config configs/vllm/llava_lora.yaml
python scripts/evaluate.py --predictions results/predictions/<modele>.csv --type vision_llm
python scripts/benchmark.py
pytest
```

## Vision-LLM (Idriss)

Code : `src/fer_ce/models/vllm_wrapper.py` (interface commune BLIP-2 / LLaVA / Qwen2-VL), `lora.py` (LoRA / QLoRA 4-bit), `label_parser.py` (extrait l'une des 14 classes du texte genere), `prompts/templates.py` (prompts + cibles d'entrainement), `training/train_vllm_lora.py`.

- `vllm_zeroshot` : evalue chaque prompt de `prompts:` (`direct`, `classify_explain`, `cues_first`) sur le test. Sorties `results/predictions/<nom>_<prompt>.csv`, ce qui donne la comparaison de prompts.
- `vllm_lora` : fine-tuning LoRA (4-bit par defaut) sur train, selection de l'epoch par perte de validation, adaptateur dans `checkpoints/<nom>/adapter/`, puis evaluation sur test. La cible d'entrainement est `Emotion: <classe>` + `Explanation:` construite a partir des AU RAF-CE (table AU -> zone dans `prompts/templates.py`).
- Une generation sans classe valide est comptee `unknown` (donc fausse) et apparait dans `invalid_predictions`.
- Les CSV de predictions ont une colonne en plus, `raw_output` (texte brut du modele).
- GPU : prevoir Kaggle / Colab (T4 16 Go suffit pour BLIP-2 et Qwen2-VL-2B en 4-bit ; LLaVA-7B est plus juste, garder `batch_size: 2`). Pour un test rapide, ajouter `max_train_samples`, `max_val_samples` (dans `train:`) et `max_test_samples` (dans `eval:`).

## Format commun des predictions

`results/predictions/<modele>.csv` avec les colonnes `image_id, true_label, pred_label, explanation`.

## Resultats

Voir `results/benchmark.md`.
