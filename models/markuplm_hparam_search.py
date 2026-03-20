#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
markuplm_hparam_search.py

Recherche d'hyperparamètres pour MarkupLM sur KI-04 ou PaGA-12.

Exemples d'utilisation :

  # Dry-run (affiche les commandes sans les lancer)
  python models/markuplm_hparam_search.py --dataset ki04 --dry_run

  # Recherche réelle sur KI-04
  python models/markuplm_hparam_search.py --dataset ki04 --epochs 3

  # Recherche réelle sur PaGA-12
  python models/markuplm_hparam_search.py --dataset paga12 --epochs 3
"""

import argparse
import itertools
import json
import subprocess
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dataset",
        choices=["ki04", "paga12"],
        required=True,
        help="Corpus à utiliser : ki04 ou paga12",
    )
    ap.add_argument(
        "--epochs",
        type=int,
        default=3,
        help="Nombre d'epochs pour chaque run MarkupLM",
    )
    ap.add_argument(
        "--max_length",
        type=int,
        default=512,
        help="Longueur maximale de séquence (tokens) pour MarkupLM",
    )
    ap.add_argument(
        "--dry_run",
        action="store_true",
        help="Affiche les commandes sans les exécuter",
    )
    args = ap.parse_args()

    # === Grille d'hyperparamètres ===
    # Tu peux réduire ou agrandir cette grille selon le temps / ressources.
        # === Grille d'hyperparamètres ===
    if args.dataset == "paga12":
        # PaGA-12 est plus lourd → batch plus petit
        learning_rates = [2e-5, 3e-5, 5e-5]
        weight_decays = [0.0, 0.01]
        batch_sizes = [4]
    else:
        # KI-04 supporte davantage
        learning_rates = [2e-5, 3e-5, 5e-5]
        weight_decays = [0.0, 0.01]
        batch_sizes = [4, 8]


    results = []

    for lr, wd, bs in itertools.product(learning_rates, weight_decays, batch_sizes):
        out_dir = Path(
            f"outputs/{args.dataset}_markuplm_lr{lr:.0e}_wd{wd}_bs{bs}_ep{args.epochs}"
        )

        cmd = [
            "python",
            "models/markuplm_webgenre.py",   # script de fine-tuning
            "--dataset", args.dataset,
            "--epochs", str(args.epochs),
            "--batch_size", str(bs),
            "--max_length", str(args.max_length),
            "--learning_rate", str(lr),
            "--weight_decay", str(wd),
            "--out", str(out_dir),
        ]

        print("\n======================================")
        print("Commande :", " ".join(cmd))
        print("Output dir :", out_dir)

        if args.dry_run:
            # On n'exécute rien, juste affichage
            continue

        out_dir.mkdir(parents=True, exist_ok=True)

        # Lancer l'entraînement MarkupLM
        ret = subprocess.run(cmd)
        if ret.returncode != 0:
            print("[WARN] Entraînement échoué, on passe à la config suivante.")
            continue

        # Charger les métriques dans eval_results.json
        metrics_path = out_dir / "eval_results.json"
        if not metrics_path.exists():
            print(f"[WARN] Pas de eval_results.json dans {metrics_path}, on ignore cette config.")
            continue

        with open(metrics_path, "r") as f:
            metrics = json.load(f)

        acc = metrics.get("eval_accuracy", None)
        f1 = metrics.get("eval_f1_macro", None)

        if acc is None or f1 is None:
            print(f"[WARN] eval_accuracy / eval_f1_macro manquants dans {metrics_path}")
            continue

        print(f"[RESULT] lr={lr}, wd={wd}, bs={bs} -> acc={acc:.4f}, f1_macro={f1:.4f}")

        results.append({
            "lr": lr,
            "weight_decay": wd,
            "batch_size": bs,
            "epochs": args.epochs,
            "accuracy": acc,
            "f1_macro": f1,
            "out_dir": str(out_dir),
        })

    # === Résumé global ===
    if not results:
        print("\n[ERR] Aucun résultat exploitable (pas de eval_results.json trouvés).")
        return

    # Trier par F1 macro décroissant
    results.sort(key=lambda r: r["f1_macro"], reverse=True)

    print("\n================= RÉSUMÉ =================")
    for r in results:
        print(
            f"lr={r['lr']}, wd={r['weight_decay']}, bs={r['batch_size']}, "
            f"f1_macro={r['f1_macro']:.4f}, acc={r['accuracy']:.4f}, out={r['out_dir']}"
        )

    best = results[0]
    print("\n>>> MEILLEURE CONFIG <<<")
    print(
        f"lr={best['lr']}, wd={best['weight_decay']}, bs={best['batch_size']}, "
        f"epochs={best['epochs']}, f1_macro={best['f1_macro']:.4f}, "
        f"acc={best['accuracy']:.4f}, out={best['out_dir']}"
    )


if __name__ == "__main__":
    main()
