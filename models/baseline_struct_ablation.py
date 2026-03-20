#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
baseline_struct_ablation.py

Analyse d'ablation des mini-features structurelles :
- On groupe les colonnes de features en familles (counts, ratios, url, flags)
  en fonction de leur nom.
- On entraîne un modèle structurel (StandardScaler + LogisticRegression)
  pour chaque famille de features séparément, et on compare les performances.

Usage typique :
  KI-04 :
    python models/baseline_struct_ablation.py \
      --labels data/ki04/labels.csv \
      --struct outputs/ki04/features_struct.csv

  PaGA-12 :
    python models/baseline_struct_ablation.py \
      --labels data/paga12/labels.csv \
      --struct outputs/paga12/features_struct.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score


def guess_feature_groups(df_feats: pd.DataFrame) -> dict:
    """
    Heuristiques simples pour regrouper les colonnes de features structurelles
    en familles : counts, ratios, url, flags, autres.
    On se base uniquement sur le nom de la colonne.
    """
    groups = {
        "counts": [],
        "ratios": [],
        "url": [],
        "flags": [],
        "other": [],
    }

    for col in df_feats.columns:
        name = col.lower()

        # on saute les colonnes évidentes à ne pas utiliser
        if name in {"filepath", "url", "urlid", "genreid", "genrename"}:
            continue

        if not pd.api.types.is_numeric_dtype(df_feats[col]):
            continue

        if any(k in name for k in ["ratio", "density", "prop", "pct"]):
            groups["ratios"].append(col)
        elif any(name.startswith(p) for p in ["count_", "nb_", "n_", "num_"]):
            groups["counts"].append(col)
        elif "url" in name or "path" in name:
            groups["url"].append(col)
        elif name.startswith("is_") or name.endswith("_flag"):
            groups["flags"].append(col)
        else:
            groups["other"].append(col)

    return groups


def run_group_model(df: pd.DataFrame, feature_cols: list, desc: str, seed: int = 42):
    """
    Entraîne un modèle structurel (LogReg + StandardScaler) sur un sous-ensemble
    de colonnes de features, et affiche le rapport de classification.
    """
    if not feature_cols:
        print(f"\n[INFO] Groupe {desc} vide, aucune colonne correspondante.\n")
        return

    X = df[feature_cols].to_numpy()
    y = df["genrename"].to_numpy()

    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )

    scaler = StandardScaler(with_mean=False)
    Xtr_scaled = scaler.fit_transform(csr_matrix(Xtr))
    Xte_scaled = scaler.transform(csr_matrix(Xte))

    clf = LogisticRegression(
        max_iter=2000,
        multi_class="ovr",
        class_weight="balanced"
    )
    clf.fit(Xtr_scaled, ytr)
    y_pred = clf.predict(Xte_scaled)

    macro_f1 = f1_score(yte, y_pred, average="macro")
    print(f"\n=== Groupe {desc} ===")
    print(f"Colonnes utilisées ({len(feature_cols)}): {feature_cols}")
    print(f"F1 macro = {macro_f1:.3f}")
    print()
    print("Classification report :")
    print()
    print(classification_report(yte, y_pred, digits=3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True, help="labels.csv (contient genrename, filepath)")
    ap.add_argument("--struct", required=True, help="CSV des features structurelles (outputs/.../features_struct.csv)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    labels_path = Path(args.labels)
    struct_path = Path(args.struct)

    df_labels = pd.read_csv(labels_path)
    if not {"genrename", "filepath"}.issubset(df_labels.columns):
        raise SystemExit("labels.csv doit contenir au moins genrename et filepath")

    df_feats = pd.read_csv(struct_path)
    if "filepath" not in df_feats.columns:
        raise SystemExit("Le CSV de features doit contenir une colonne 'filepath'")

    df_feats["filepath"] = df_feats["filepath"].astype(str)
    df_labels["filepath"] = df_labels["filepath"].astype(str)

    # jointure pour aligner labels et features
    df = df_labels.merge(df_feats, on="filepath", how="inner")

    # remettre une seule colonne 'genrename'
    if "genrename_x" in df.columns:
        df["genrename"] = df["genrename_x"]
    elif "genrename_y" in df.columns:
        df["genrename"] = df["genrename_y"]
    elif "genrename" not in df.columns:
        raise SystemExit("Impossible de trouver la colonne genrename après la jointure")

    print(f"[INFO] Jointure labels/features : {df.shape[0]} lignes")

    # on enlève les colonnes non-feature évidentes pour la détection de groupes
    non_feat_cols = {"filepath", "genrename", "genreid", "url", "urlid"}

    feat_df = df.drop(columns=[c for c in df.columns if c in non_feat_cols], errors="ignore")

    groups = guess_feature_groups(feat_df)

    print("\n[INFO] Groupes de features détectés :")
    for g, cols in groups.items():
        print(f"  - {g}: {len(cols)} colonnes")

    # lancer un modèle par groupe
    for gname in ["counts", "ratios", "url", "flags", "other"]:
        cols = groups[gname]
        run_group_model(df, cols, desc=gname, seed=args.seed)


if __name__ == "__main__":
    from sklearn.metrics import classification_report
    main()
