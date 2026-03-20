#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
struct_only_from_csv.py
Train/test sur mini-features DOM (features_struct.csv) + LogisticRegression.

Robuste:
- détecte automatiquement la colonne label dans labels.csv
- gère les collisions de colonnes au merge (suffixes _x/_y)
- merge par filepath
- drop url-like optionnel
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score


URL_LIKE_PATTERNS = (
    "url", "uri", "domain", "host", "hostname", "site", "source", "src",
    "urlid", "tld", "pathseg", "segment", "slug"
)

LABEL_CANDIDATES = (
    "genrename", "genre", "label", "class", "category", "target", "y"
)

def drop_url_like_columns(df: pd.DataFrame) -> pd.DataFrame:
    to_drop = []
    for c in df.columns:
        cl = c.lower()
        if any(p in cl for p in URL_LIKE_PATTERNS):
            to_drop.append(c)
    return df.drop(columns=to_drop, errors="ignore")

def detect_label_col(labels_df: pd.DataFrame, user_label_col: str | None) -> str:
    if user_label_col:
        if user_label_col not in labels_df.columns:
            raise SystemExit(
                f"--label_col '{user_label_col}' introuvable. Colonnes labels.csv: {list(labels_df.columns)}"
            )
        return user_label_col

    # automatique
    for c in LABEL_CANDIDATES:
        if c in labels_df.columns:
            return c

    raise SystemExit(
        "Impossible de détecter la colonne label dans labels.csv. "
        f"Colonnes disponibles: {list(labels_df.columns)}. "
        "Passe --label_col NOM_DE_COLONNE."
    )

def pick_merged_label_column(df_merged: pd.DataFrame, base_name: str) -> str:
    """
    Après merge, la colonne peut être:
    - base_name
    - base_name_x / base_name_y
    On choisit la colonne la plus plausible (priorité: base_name, puis _y, puis _x).
    """
    if base_name in df_merged.columns:
        return base_name
    if f"{base_name}_y" in df_merged.columns:
        return f"{base_name}_y"
    if f"{base_name}_x" in df_merged.columns:
        return f"{base_name}_x"

    # fallback: tenter genrename_y etc si on a détecté un autre nom
    cands = [c for c in df_merged.columns if c.lower() in LABEL_CANDIDATES or c.lower().endswith(("_x", "_y"))]
    raise SystemExit(
        f"Colonne label '{base_name}' absente après merge. Colonnes merged: {list(df_merged.columns)}. "
        f"Candidats potentiels: {cands}. "
        "Passe --label_col explicitement si nécessaire."
    )

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True, help="labels.csv avec filepath + colonne label")
    ap.add_argument("--features_csv", required=True, help="features_struct.csv avec filepath")
    ap.add_argument("--out", required=True, help="Dossier de sortie")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test_size", type=float, default=0.2)

    ap.add_argument("--label_col", default=None, help="Nom explicite de la colonne label dans labels.csv")
    ap.add_argument("--drop_url_like", action="store_true", help="Supprime colonnes type url/domain/host/urlid...")
    ap.add_argument("--balanced", action="store_true", help="class_weight='balanced'")
    ap.add_argument("--max_iter", type=int, default=5000)

    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    labels = pd.read_csv(args.labels)
    feats = pd.read_csv(args.features_csv)

    if "filepath" not in labels.columns:
        raise SystemExit(f"labels.csv doit contenir 'filepath'. Colonnes: {list(labels.columns)}")
    if "filepath" not in feats.columns:
        raise SystemExit(f"features_csv doit contenir 'filepath'. Colonnes: {list(feats.columns)}")

    label_col = detect_label_col(labels, args.label_col)

    # merge (évite de perdre des lignes sans features)
    # suffixes pour collisions
    df = feats.merge(labels[["filepath", label_col]], on="filepath", how="inner", suffixes=("_x", "_y"))
    if df.empty:
        raise SystemExit("Merge vide: aucun filepath commun entre labels.csv et features_struct.csv")

    merged_label_col = pick_merged_label_column(df, label_col)
    y = df[merged_label_col].astype(str).values

    # X = features uniquement
    X = df.drop(columns=[merged_label_col], errors="ignore")

    # drop filepath + non-numeric
    X = X.drop(columns=["filepath"], errors="ignore")

    if args.drop_url_like:
        X = drop_url_like_columns(X)

    # numeric only, NaN/inf safe
    X = X.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    idx = np.arange(len(df))
    tr_idx, te_idx = train_test_split(
        idx, test_size=args.test_size, random_state=args.seed, stratify=y
    )

    Xtr, Xte = X.iloc[tr_idx].values, X.iloc[te_idx].values
    ytr, yte = y[tr_idx], y[te_idx]
    fp_te = df.iloc[te_idx]["filepath"].values

    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(Xtr)
    Xte_s = scaler.transform(Xte)

    class_weight = "balanced" if args.balanced else None
    clf = LogisticRegression(max_iter=args.max_iter, class_weight=class_weight)
    clf.fit(Xtr_s, ytr)
    ypred = clf.predict(Xte_s)

    acc = accuracy_score(yte, ypred)
    f1m = f1_score(yte, ypred, average="macro")

    print("\n=== STRUCT-ONLY (mini-features DOM) ===")
    print(f"Label col labels.csv : {label_col}")
    print(f"Label col merged     : {merged_label_col}")
    print(f"n_features (num)     : {X.shape[1]}")
    print(f"Accuracy: {acc:.3f}")
    print(f"Macro-F1 : {f1m:.3f}\n")
    print(classification_report(yte, ypred, digits=3, zero_division=0))

    # outputs
    pd.DataFrame({"filepath": fp_te, "y_true": yte, "y_pred": ypred}).to_csv(
        out_dir / "preds_struct_only.csv", index=False
    )

    labels_sorted = sorted(pd.unique(y))
    cm = confusion_matrix(yte, ypred, labels=labels_sorted)
    pd.DataFrame(cm, index=labels_sorted, columns=labels_sorted).to_csv(
        out_dir / "confusion_matrix_struct_only.csv", index=True
    )

    metrics = {
        "accuracy": float(acc),
        "macro_f1": float(f1m),
        "n_test": int(len(yte)),
        "seed": int(args.seed),
        "test_size": float(args.test_size),
        "balanced": bool(args.balanced),
        "drop_url_like": bool(args.drop_url_like),
        "label_col_labels": label_col,
        "label_col_merged": merged_label_col,
        "n_features_numeric": int(X.shape[1]),
    }
    (out_dir / "metrics_struct_only.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"\n[OK] Écrit → {out_dir/'preds_struct_only.csv'}")
    print(f"[OK] Écrit → {out_dir/'confusion_matrix_struct_only.csv'}")
    print(f"[OK] Écrit → {out_dir/'metrics_struct_only.json'}")

if __name__ == "__main__":
    main()
