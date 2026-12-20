# Donnees RAF-CE

Le dataset est sous licence de recherche non commerciale : ne jamais publier les images ni les donnees derivees (splits, images recadrees) sur GitHub, Kaggle public ou ailleurs. Git ne suit que ce fichier et `data/splits/classes.json`.

## Fichiers a placer

1. Fichiers de labels (telechargeables sur http://whdeng.cn/RAF/model4.html), dans `data/raw/` :
   - `RAFCE_emolabel.txt`
   - `RAFCE_AUlabel.txt`
   - `RAFCE_partition.txt`
2. Images (mot de passe obtenu par email aupres des auteurs), dans `data/raw/images/`

## Preparation

```
python scripts/prepare_data.py
```

Le split est celui des auteurs (0 = train, 1 = test, 2 = validation), il est donc identique pour toute l'equipe sans partager de fichier.

Sorties :

- `data/processed/` : visages recadres 224x224
- `data/splits/train.csv`, `val.csv`, `test.csv`, `classes.json`
- `results/figures/class_distribution.png`, `results/stats/dataset_summary.json`

Colonnes des CSV : `image_id, image_path, label, label_id, split, face_detected, au_raw, AU1 ... AU43`
(les colonnes `AU*` sont des indicateurs 0/1, `au_raw` garde l'annotation d'origine avec les cotes L/R/B/T).

## Classes (ordre officiel)

0 Happily surprised, 1 Happily disgusted, 2 Sadly fearful, 3 Sadly angry, 4 Sadly surprised, 5 Sadly disgusted, 6 Fearfully angry, 7 Fearfully surprised, 8 Fearfully disgusted, 9 Angrily surprised, 10 Angrily disgusted, 11 Disgustedly surprised, 12 Happily fearful, 13 Happily sad
