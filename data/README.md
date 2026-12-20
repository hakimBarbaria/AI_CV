# Donnees RAF-CE

Le dataset n'est pas versionne (licence). Seuls `data/splits/` et ce fichier sont suivis par Git.

1. Demander l'acces sur http://whdeng.cn/RAF/model4.html
2. Placer les images dans `data/raw/` et le fichier d'annotations dans `data/raw/annotations.csv`
3. Verifier dans `configs/data.yaml` les noms de colonnes (`image`, `label`, prefixe des colonnes AU)
4. Lancer `python scripts/prepare_data.py`

Sorties :

- `data/processed/` : visages recadres et normalises
- `data/splits/train.csv`, `val.csv`, `test.csv`, `classes.json` : split fixe partage par toute l'equipe
- `results/figures/class_distribution.png`, `results/stats/dataset_summary.json`

Format des CSV de split : `image_id, image_path, label, face_detected, AU*`
