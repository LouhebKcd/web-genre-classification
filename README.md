# Classification du genre de pages Web

Code et artefacts d'un projet de recherche sur la classification du genre de pages Web, centré sur une question simple: où se trouve le signal de genre, dans le texte extrait, dans le boilerplate, dans la structure DOM, ou dans la combinaison des deux ?

Le papier associé est disponible à la racine: [`Classification du genre de pages web.pdf`](./Classification%20du%20genre%20de%20pages%20web.pdf).

## Ce que montre le projet

- Le boilerplate n'est pas toujours du bruit: sur ce sujet, conserver du HTML brut peut aider la classification.
- Un nettoyage ciblé (`script` / `style` / `noscript`) améliore la robustesse sans forcément supprimer tout le signal utile.
- Les mini-features DOM seules restent informatives, mais la meilleure performance vient de la fusion texte + structure.
- Le stacking calibré exploite mieux la complémentarité des deux canaux que la fusion précoce ou la moyenne pondérée.

## Jeux de données

| Dataset | Pages | Classes | Localisation attendue |
| --- | ---: | ---: | --- |
| KI-04 | 1239 | 8 | `data/ki04/labels.csv` + `data/ki04/ki04_html/` |
| PaGA-12 | 1639 | 26 | `data/paga12/labels.csv` + `data/paga12/paga12_html/` |

Les labels sont conservés dans le dépôt, mais les dumps HTML bruts et les sorties d'entraînement lourdes sont ignorés pour garder un repo publiable.

## Structure du dépôt

```text
.
├── data/                   # labels et emplacements des corpus
├── features/               # extraction de mini-features DOM
├── models/                 # baselines texte, structure, fusion, GNN, MarkupLM
├── tools/                  # scripts d'analyse et de préparation
├── docs/                   # documentation de repo et résultats
└── Classification du genre de pages web.pdf
```

Un guide plus détaillé se trouve dans [`docs/REPOSITORY_MAP.md`](docs/REPOSITORY_MAP.md).

## Installation

Pour les expériences classiques (TF-IDF, SVM, régression logistique):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Pour les expériences profondes (MarkupLM, GNN DOM):

```bash
pip install -r requirements-dl.txt
```

Note: `torch-geometric` dépend de la plateforme et du stack CUDA. Selon la machine, il peut être nécessaire d'ajuster son installation.

## Reproduire le pipeline principal

1. Extraire les features DOM:

```bash
python features/features_struct_ki04.py
python features/features_struct_paga12.py
```

2. Lancer un baseline texte:

```bash
python models/tfidf_char_svm.py \
  --labels data/ki04/labels.csv \
  --root data/ki04 \
  --out outputs/ki04_text_baseline \
  --mode html_text_only
```

3. Lancer le stacking calibré:

```bash
python models/stacking_text_struct_calibrated.py \
  --labels data/ki04/labels.csv \
  --root data/ki04 \
  --features_csv outputs/ki04/features_struct.csv \
  --out outputs/ki04_stacking_calibrated \
  --text_mode html_text_only \
  --drop_url_like
```

Des commandes supplémentaires, y compris pour PaGA-12, MarkupLM et les outils d'analyse, sont listées dans [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

## Résultats clés

Ces chiffres proviennent des sorties déjà présentes dans `outputs/` et servent de snapshot de référence.

| Dataset | Modèle | Macro-F1 | Accuracy |
| --- | --- | ---: | ---: |
| KI-04 | TF-IDF char SVM sur HTML brut (`html_text_only`) | 0.861 | 0.859 |
| KI-04 | Late fusion texte + structure | 0.864 | 0.863 |
| KI-04 | Stacking calibré texte + structure | 0.968 | 0.968 |
| KI-04 | Meilleur run MarkupLM observé | 0.903 | 0.895 |
| PaGA-12 | TF-IDF char SVM nettoyé (`html_text_no_js_css`) | 0.532 | 0.570 |
| PaGA-12 | Stacking calibré texte + structure | 0.689 | 0.710 |
| PaGA-12 | Meilleur run MarkupLM observé | 0.331 | 0.442 |

Le détail des sources et une lecture plus commentée sont disponibles dans [`docs/RESULTS.md`](docs/RESULTS.md).

## Scripts les plus importants

- `features/features_struct_ki04.py` et `features/features_struct_paga12.py`: extraction des mini-features DOM interprétables.
- `models/tfidf_char_svm.py`: baseline texte principal avec plusieurs modes de représentation HTML.
- `models/struct_only_from_csv.py`: baseline structure seule.
- `models/late_fusion_text_struct.py`: fusion tardive simple entre texte et structure.
- `models/stacking_text_struct.py`: stacking texte + structure.
- `models/stacking_text_struct_calibrated.py`: meilleure variante classique, avec calibration du canal texte.
- `models/markuplm_webgenre.py` et `models/gnn_dom_webgenre.py`: variantes HTML-aware plus ambitieuses.

## Publication GitHub

Le dépôt contient maintenant:

- un `README` orienté portfolio et reproductibilité ;
- des templates GitHub pour issues et PR ;
- une documentation d'expériences et de structure ;
- une configuration d'ignore pour éviter de publier `venv/`, `outputs/` et les dumps HTML bruts ;
- un workflow GitHub Actions minimal pour vérifier la syntaxe Python.

## Limites actuelles

- Les corpus bruts ne sont pas redistribués ici.
- Les scripts de recherche restent des scripts CLI, pas une librairie Python empaquetée.
- Les expériences profondes peuvent demander des ajustements machine spécifiques.
