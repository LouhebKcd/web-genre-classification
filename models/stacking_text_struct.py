#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stacking texte + features DOM (late fusion calibrée via meta-classifieur).

Base models:
  - Texte: TF-IDF char (3-5) + LinearSVC
  - Structure: StandardScaler + LogisticRegression (multinomial)

Meta model:
  - LogisticRegression (multinomial) sur concat([scores_texte], [probas_struct])

Entrées:
  --labels : CSV avec genrename, filepath (et éventuellement url/urlid)
  --root   : racine data (ex: data/ki04, data/paga12)
  --features_csv : outputs/.../features_struct.csv (doit contenir filepath + genrename + colonnes numériques)
Sorties:
  --out : dossier avec preds, confusion matrix, metrics txt

Notes:
  - Par défaut, on DROP les colonnes URL-ish (urlid, url_has_*) car peu transférables.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score

from text_representations import extract_representation


def build_texts(df: pd.DataFrame, root: Path) -> list[str]:
    texts = []
    for fp in df["filepath"].astype(str).tolist():
        html_path = root / fp
        if html_path.exists():
            texts.append(extract_representation(html_path, "html_text_no_js_css"))
        else:
            texts.append("")
    return texts


def load_and_align(labels_csv: Path, features_csv: Path) -> pd.DataFrame:
    """
    Aligne labels et features sur 'filepath'.
    On conserve genrename depuis labels (source de vérité).
    """
    lab = pd.read_csv(labels_csv)
    feat = pd.read_csv(features_csv)

    if "filepath" not in lab.columns or "genrename" not in lab.columns:
        raise ValueError("labels.csv doit contenir au moins: filepath, genrename")

    if "filepath" not in feat.columns:
        raise ValueError("features_csv doit contenir une colonne filepath")

    # merge sur filepath
    df = lab[["filepath", "genrename"]].merge(feat, on="filepath", how="inner", suffixes=("", "_feat"))

    # éviter doublons genrename venant des features
    if "genrename_feat" in df.columns:
        df = df.drop(columns=["genrename_feat"])

    if df.shape[0] == 0:
        raise ValueError("Merge labels/features vide: vérifiez que les 'filepath' matchent exactement.")

    return df


def select_numeric_features(df: pd.DataFrame, drop_url_like: bool = True) -> tuple[pd.DataFrame, list[str]]:
    """
    Garde uniquement les colonnes numériques (features), exclut filepath/genrename.
    Option drop_url_like retire urlid + url_has_* + colonnes commençant par 'url_'.
    """
    drop_cols = {"filepath", "genrename"}
    cols = [c for c in df.columns if c not in drop_cols]

    # garder numériques
    X = df[cols].select_dtypes(include=[np.number]).copy()

    if drop_url_like:
        drop = []
        for c in X.columns:
            if c == "urlid" or c.startswith("url_") or c.startswith("urlid_") or c.startswith("urlHas") or c.startswith("urlhas"):
                drop.append(c)
        if drop:
            X = X.drop(columns=drop)

    return X, list(X.columns)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--features_csv", required=True)
    ap.add_argument("--out", required=True)

    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test_size", type=float, default=0.2)
    ap.add_argument("--folds", type=int, default=5)

    ap.add_argument("--min_df", type=int, default=2)
    ap.add_argument("--max_features", type=int, default=200_000)

    ap.add_argument("--drop_url_like", action="store_true", help="Drop url/urlid/url_has_* features")
    ap.add_argument("--keep_url_like", action="store_true", help="Keep url/urlid/url_has_* features")

    args = ap.parse_args()

    labels_csv = Path(args.labels)
    features_csv = Path(args.features_csv)
    root = Path(args.root)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    drop_url_like = True
    if args.keep_url_like:
        drop_url_like = False
    if args.drop_url_like:
        drop_url_like = True

    # ----- Load & align
    df = load_and_align(labels_csv, features_csv)
    y = df["genrename"].values

    # ----- Split (simple random split, stable)
    idx = np.arange(len(df))
    tr_idx, te_idx = train_test_split(
        idx, test_size=args.test_size, random_state=args.seed, stratify=y
    )

    df_tr = df.iloc[tr_idx].reset_index(drop=True)
    df_te = df.iloc[te_idx].reset_index(drop=True)

    y_tr = df_tr["genrename"].values
    y_te = df_te["genrename"].values

    # ----- Build text
    Xtr_text = build_texts(df_tr, root)
    Xte_text = build_texts(df_te, root)

    # ----- Build structural numeric matrix
    Xtr_num, num_cols = select_numeric_features(df_tr, drop_url_like=drop_url_like)
    Xte_num, _ = select_numeric_features(df_te, drop_url_like=drop_url_like)

    # ----- Base models
    text_clf = Pipeline([
        ("tfidf", TfidfVectorizer(
            analyzer="char",
            ngram_range=(3, 5),
            min_df=args.min_df,
            max_features=args.max_features,
            lowercase=True,
            strip_accents="unicode",
            norm="l2",
        )),
        ("svm", LinearSVC(C=0.5, max_iter=10000, dual=True)),
    ])

    struct_clf = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(
            max_iter=4000,
            solver="lbfgs",
            multi_class="multinomial",
        )),
    ])

    labels_sorted = sorted(df["genrename"].unique().tolist())
    n_classes = len(labels_sorted)

    # ----- OOF for meta-train
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)

    oof_text = np.zeros((len(df_tr), n_classes), dtype=np.float32)
    oof_struct = np.zeros((len(df_tr), n_classes), dtype=np.float32)

    # mapping label -> column index for consistent class order
    # For LinearSVC/LogReg, classes_ order comes from fit; we align by labels_sorted.
    lab2i = {lab: i for i, lab in enumerate(labels_sorted)}

    for fold, (i_tr, i_va) in enumerate(skf.split(np.zeros(len(df_tr)), y_tr), start=1):
        Xtr_text_f = [Xtr_text[i] for i in i_tr]
        Xva_text_f = [Xtr_text[i] for i in i_va]
        ytr_f = y_tr[i_tr]

        Xtr_num_f = Xtr_num.iloc[i_tr].values
        Xva_num_f = Xtr_num.iloc[i_va].values

        # fit text
        text_clf.fit(Xtr_text_f, ytr_f)
        scores_text = text_clf.named_steps["svm"].decision_function(
            text_clf.named_steps["tfidf"].transform(Xva_text_f)
        )

        # fit struct
        struct_clf.fit(Xtr_num_f, ytr_f)
        prob_struct = struct_clf.predict_proba(Xva_num_f)

        # align columns
        # LinearSVC: decision_function shape (n_samples, n_classes)
        # LogisticRegression: predict_proba shape (n_samples, n_classes)
        # Need to map their class order to labels_sorted
        cls_text = text_clf.named_steps["svm"].classes_
        cls_struct = struct_clf.named_steps["lr"].classes_

        aligned_text = np.zeros((len(i_va), n_classes), dtype=np.float32)
        aligned_struct = np.zeros((len(i_va), n_classes), dtype=np.float32)

        for j, c in enumerate(cls_text):
            aligned_text[:, lab2i[c]] = scores_text[:, j]
        for j, c in enumerate(cls_struct):
            aligned_struct[:, lab2i[c]] = prob_struct[:, j]

        oof_text[i_va] = aligned_text
        oof_struct[i_va] = aligned_struct

    X_meta_tr = np.hstack([oof_text, oof_struct])

    meta_clf = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(
            max_iter=4000,
            solver="lbfgs",
            multi_class="multinomial",
        )),
    ])
    meta_clf.fit(X_meta_tr, y_tr)

    # ----- Fit base models on full train, then meta on test
    text_clf.fit(Xtr_text, y_tr)
    struct_clf.fit(Xtr_num.values, y_tr)

    scores_text_te = text_clf.named_steps["svm"].decision_function(
        text_clf.named_steps["tfidf"].transform(Xte_text)
    )
    prob_struct_te = struct_clf.predict_proba(Xte_num.values)

    # align
    cls_text = text_clf.named_steps["svm"].classes_
    cls_struct = struct_clf.named_steps["lr"].classes_

    aligned_text_te = np.zeros((len(df_te), n_classes), dtype=np.float32)
    aligned_struct_te = np.zeros((len(df_te), n_classes), dtype=np.float32)

    for j, c in enumerate(cls_text):
        aligned_text_te[:, lab2i[c]] = scores_text_te[:, j]
    for j, c in enumerate(cls_struct):
        aligned_struct_te[:, lab2i[c]] = prob_struct_te[:, j]

    X_meta_te = np.hstack([aligned_text_te, aligned_struct_te])
    y_pred = meta_clf.predict(X_meta_te)

    # ----- Metrics
    acc = accuracy_score(y_te, y_pred)
    macro_f1 = f1_score(y_te, y_pred, average="macro")

    print("\n=== STACKING (texte + struct) ===")
    print(f"Accuracy: {acc:.3f}")
    print(f"Macro-F1 : {macro_f1:.3f}\n")
    print(classification_report(y_te, y_pred, digits=3, zero_division=0))

    # ----- Save outputs
    pred_df = pd.DataFrame({
        "filepath": df_te["filepath"].astype(str).values,
        "y_true": y_te,
        "y_pred": y_pred
    })
    pred_df.to_csv(out_dir / "preds_stacking.csv", index=False)

    cm = confusion_matrix(y_te, y_pred, labels=labels_sorted)
    pd.DataFrame(cm, index=labels_sorted, columns=labels_sorted).to_csv(out_dir / "confusion_matrix_stacking.csv", index=True)

    with open(out_dir / "metrics_stacking.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "accuracy": float(acc),
                "macro_f1": float(macro_f1),
                "n_test": int(len(df_te)),
                "n_train": int(len(df_tr)),
                "drop_url_like": bool(drop_url_like),
                "text_mode": "html_text_no_js_css",
                "num_features_used": int(len(num_cols)),
                "num_cols_used": num_cols,
                "classes": labels_sorted,
            },
            f,
            ensure_ascii=False,
            indent=2
        )

    print(f"[OK] Ecrit -> {out_dir/'preds_stacking.csv'}")
    print(f"[OK] Ecrit -> {out_dir/'confusion_matrix_stacking.csv'}")
    print(f"[OK] Ecrit -> {out_dir/'metrics_stacking.json'}")


if __name__ == "__main__":
    main()
