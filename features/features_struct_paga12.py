#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Extract PaGA-12 structural features, including URL-aware indicators."""

import argparse
from pathlib import Path

from structural_features import build_feature_table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", default="data/paga12/labels.csv", help="CSV des labels PaGA-12")
    parser.add_argument(
        "--out",
        default="outputs/paga12/features_struct.csv",
        help="Chemin du CSV de sortie",
    )
    parser.add_argument(
        "--base_dir",
        default=None,
        help="Base de résolution des chemins HTML. Par défaut: dossier parent de labels.csv",
    )
    args = parser.parse_args()

    labels_path = Path(args.labels)
    out_path = Path(args.out)
    base_dir = Path(args.base_dir) if args.base_dir else None

    table = build_feature_table(
        labels_path=labels_path,
        out_path=out_path,
        include_url_features=True,
        include_extended_features=False,
        base_dir=base_dir,
    )
    print(f"OK -> {out_path} | {table.shape[0]} lignes, {table.shape[1]} colonnes")


if __name__ == "__main__":
    main()
