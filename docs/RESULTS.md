# Results Snapshot

Les chiffres ci-dessous sont dérivés des sorties déjà présentes dans `outputs/`. Ils servent de repère rapide pour le dépôt GitHub, pas de remplacement du papier.

## KI-04

| Modèle | Macro-F1 | Accuracy | Source locale |
| --- | ---: | ---: | --- |
| TF-IDF char SVM, `html_text_only` | 0.861 | 0.859 | `outputs/ki04_text_baseline/preds_char_svm.csv` |
| Late fusion texte + structure | 0.864 | 0.863 | `outputs/ki04_late_fusion_html_raw/preds_late_fusion.csv` |
| Stacking texte + structure | 0.848 | 0.847 | `outputs/ki04_stacking_text_struct/metrics_stacking.json` |
| Stacking calibré texte + structure | 0.968 | 0.968 | `outputs/ki04_stacking_calibrated/metrics_stacking_calibrated.json` |
| Structure seule | 0.584 | 0.581 | `outputs/ki04_struct_only_no_url/metrics_struct_only.json` |
| Meilleur MarkupLM observé | 0.903 | 0.895 | `outputs/ki04_markuplm_lr3e-05_wd0.0_bs4_ep3/eval_results.json` |

Lecture rapide:

- Le texte brut avec boilerplate fait déjà une très bonne base.
- La structure seule capte un signal réel mais reste loin du texte.
- Le stacking calibré apporte le gain principal sur ce corpus.

## PaGA-12

| Modèle | Macro-F1 | Accuracy | Source locale |
| --- | ---: | ---: | --- |
| TF-IDF char SVM, `html_text_no_js_css` | 0.532 | 0.570 | `outputs/paga12_char_svm_no_js_css/preds_char_svm.csv` |
| Stacking texte + structure | 0.624 | 0.637 | `outputs/paga12_stacking_text_struct/metrics_stacking.json` |
| Stacking calibré texte + structure | 0.689 | 0.710 | `outputs/paga12_stacking_calibrated/metrics_stacking_calibrated.json` |
| Structure seule | 0.298 | 0.335 | `outputs/paga12_struct_only_no_url/metrics_struct_only.json` |
| Meilleur MarkupLM observé | 0.331 | 0.442 | `outputs/paga12_markuplm/eval_results.json` |

Lecture rapide:

- PaGA-12 est nettement plus difficile que KI-04.
- Le nettoyage ciblé du HTML aide davantage sur ce corpus.
- La fusion texte + structure reste le meilleur compromis parmi les scripts classiques présents ici.

## Remarques de reproductibilité

- Les scores sont ceux des sorties locales existantes, pas un rerun lancé pendant cette remise en forme.
- Les splits sont majoritairement fixes via `seed=42`, ce qui facilite la comparaison entre variantes.
