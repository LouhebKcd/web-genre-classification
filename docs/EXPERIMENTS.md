# Experiments Guide

Cette page regroupe les commandes les plus utiles pour rerun les expériences principales sans avoir à fouiller tous les scripts.

## 1. Extraire les features structurelles

### KI-04

```bash
python features/features_struct_ki04.py \
  --labels data/ki04/labels.csv \
  --out outputs/ki04/features_struct.csv
```

### PaGA-12

```bash
python features/features_struct_paga12.py \
  --labels data/paga12/labels.csv \
  --out outputs/paga12/features_struct.csv
```

## 2. Baselines texte

### HTML brut avec boilerplate conservé

```bash
python models/tfidf_char_svm.py \
  --labels data/ki04/labels.csv \
  --root data/ki04 \
  --out outputs/ki04_text_baseline \
  --mode html_text_only
```

### Texte nettoyé sans `script` / `style` / `noscript`

```bash
python models/tfidf_char_svm.py \
  --labels data/paga12/labels.csv \
  --root data/paga12 \
  --out outputs/paga12_char_svm_no_js_css \
  --mode html_text_no_js_css
```

### Split par domaine

```bash
python models/tfidf_char_svm.py \
  --labels data/paga12/labels.csv \
  --root data/paga12 \
  --out outputs/paga12_char_svm_domain \
  --mode html_text_only \
  --split domain \
  --url_col url
```

## 3. Baseline structure seule

```bash
python models/struct_only_from_csv.py \
  --labels data/ki04/labels.csv \
  --features_csv outputs/ki04/features_struct.csv \
  --out outputs/ki04_struct_only_no_url \
  --drop_url_like
```

## 4. Fusion texte + structure

### Fusion précoce

```bash
python models/tfidf_char_struct_svm.py \
  --labels data/ki04/labels.csv \
  --root data/ki04 \
  --struct outputs/ki04/features_struct.csv \
  --out outputs/ki04_char_struct_svm \
  --mode html_text_only
```

### Late fusion

```bash
python models/late_fusion_text_struct.py \
  --labels data/ki04/labels.csv \
  --root data/ki04 \
  --struct outputs/ki04/features_struct.csv \
  --out outputs/ki04_late_fusion_html_raw \
  --mode html_text_only \
  --alpha 0.7
```

### Stacking

```bash
python models/stacking_text_struct.py \
  --labels data/ki04/labels.csv \
  --root data/ki04 \
  --features_csv outputs/ki04/features_struct.csv \
  --out outputs/ki04_stacking_text_struct \
  --drop_url_like
```

### Stacking calibré

```bash
python models/stacking_text_struct_calibrated.py \
  --labels data/paga12/labels.csv \
  --root data/paga12 \
  --features_csv outputs/paga12/features_struct.csv \
  --out outputs/paga12_stacking_calibrated \
  --text_mode html_text_no_js_css \
  --drop_url_like
```

## 5. Modèles HTML-aware

### MarkupLM

```bash
python models/markuplm_webgenre.py --dataset ki04 --epochs 3 --batch_size 4 --max_length 512
python models/markuplm_webgenre.py --dataset paga12 --epochs 3 --batch_size 4 --max_length 512
```

### MarkupLM + features DOM

```bash
python models/markuplm_struct_webgenre.py --dataset ki04 --epochs 3 --batch_size 4 --max_length 512
```

### Recherche d'hyperparamètres MarkupLM

```bash
python models/markuplm_hparam_search.py --dataset ki04 --epochs 3
```

### GNN sur DOM

```bash
python models/gnn_dom_webgenre.py --dataset ki04
python models/gnn_dom_struct_webgenre.py --dataset paga12 --struct outputs/paga12/features_struct.csv
```

## 6. Outils d'analyse

Comparer deux fichiers de prédictions pour obtenir le delta de F1 par classe:

```bash
python tools/compare_preds_f1.py \
  --base outputs/paga12_text_baseline/preds_char_svm.csv \
  --new outputs/paga12_stacking_calibrated/preds_stacking_calibrated.csv \
  --out outputs/paga12_analysis_stacking_calibrated \
  --anchor paga12_html
```

Compléter les URLs manquantes de KI-04 à partir des commentaires HTML:

```bash
python tools/ki04_add_urls.py
```
