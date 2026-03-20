# Repository Map

## Core folders

- `data/`: labels CSV and expected dataset layout.
- `features/`: structural feature extraction scripts and shared helpers.
- `models/`: all learning pipelines, from classical baselines to deep models.
- `tools/`: dataset preparation helpers and evaluation utilities.
- `docs/`: project-level documentation for GitHub publication.

## Recommended reading order

1. `README.md`
2. `docs/EXPERIMENTS.md`
3. `features/features_struct_ki04.py`
4. `models/tfidf_char_svm.py`
5. `models/stacking_text_struct_calibrated.py`

## Model families

- `tfidf_char_svm.py`: text-only baseline with several HTML projections.
- `tfidf_char_struct_svm.py`: early fusion baseline.
- `late_fusion_text_struct.py`: weighted late fusion.
- `stacking_text_struct.py`: stacking without text calibration.
- `stacking_text_struct_calibrated.py`: stacking with calibrated text probabilities.
- `struct_only_from_csv.py`: structural baseline from precomputed DOM features.
- `markuplm_*.py`: HTML-aware transformer experiments.
- `gnn_dom_*.py`: graph neural networks over DOM trees.

## Feature extraction

- `features/features_struct_ki04.py`: KI-04 wrapper with extended heuristic features.
- `features/features_struct_paga12.py`: PaGA-12 wrapper with URL-aware structural features.
- `features/structural_features.py`: shared implementation used by both wrappers.

## Utilities

- `tools/compare_preds_f1.py`: class-by-class comparison between two prediction files.
- `tools/ki04_add_urls.py`: repair or enrich KI-04 URLs from HTML comments.

## Large local artifacts

- `outputs/` can easily reach tens of gigabytes.
- `venv/` is local-only and should never be published.
- Raw HTML dumps stay local unless you explicitly decide to redistribute them.
