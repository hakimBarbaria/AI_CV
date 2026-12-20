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
python scripts/evaluate.py --predictions results/predictions/<modele>.csv --type vision_llm
python scripts/benchmark.py
pytest
```

## Format commun des predictions

`results/predictions/<modele>.csv` avec les colonnes `image_id, true_label, pred_label, explanation`.

## Resultats

Voir `results/benchmark.md`.
