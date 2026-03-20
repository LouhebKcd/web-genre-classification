#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stacking texte + structure avec calibration du canal texte.

- Texte: TF-IDF char (3-5) + LinearSVC puis CalibratedClassifierCV
- Structure: StandardScaler + LogisticRegression
- Meta: LogisticRegression sur concat(probas_texte, probas_struct)
- OOF (StratifiedKFold) pour construire les meta-features sans fuite
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from text_representations import extract_representation


_URL_LIKE_PAT = re.compile(
    r"(?:^|_)(url|urlid|domain|host|hostname|site|tld)(?:_|$)",
    re.IGNORECASE,
)


def is_url_like(column: str) -> bool:
    return bool(_URL_LIKE_PAT.search(column))


def load_labels_and_features(labels_path: Path, features_path: Path) -> pd.DataFrame:
    labels_df = pd.read_csv(labels_path)
    if not {"genrename", "filepath"}.issubset(labels_df.columns):
        raise SystemExit("labels.csv doit contenir: genrename, filepath")

    feats_df = pd.read_csv(features_path)
    if "genrename" in feats_df.columns:
        feats_df = feats_df.drop(columns=["genrename"])
    if "filepath" not in feats_df.columns:
        raise SystemExit("features_csv doit contenir une colonne 'filepath' pour merger.")

    merged = labels_df.merge(feats_df, on="filepath", how="inner")
    if len(merged) != len(labels_df):
        print(f"[WARN] Merge labels/features: {len(labels_df)} labels -> {len(merged)} lignes après merge.")
    return merged


def select_numeric_struct_features(df: pd.DataFrame, drop_url_like: bool) -> tuple[np.ndarray, list[str]]:
    ignore_cols = {"genrename", "filepath"}
    num_cols = [
        column
        for column in df.columns
        if column not in ignore_cols and pd.api.types.is_numeric_dtype(df[column])
    ]

    if drop_url_like:
        num_cols = [column for column in num_cols if not is_url_like(column)]

    if not num_cols:
        raise SystemExit("Aucune feature numerique utilisable apres filtrage.")

    return df[num_cols].to_numpy(dtype=np.float32), num_cols


def build_text_corpus(root: Path, filepaths: list[str], mode: str) -> list[str]:
    texts = []
    for rel_fp in filepaths:
        html_path = root / rel_fp
        texts.append(extract_representation(html_path, mode) if html_path.exists() else "")
    return texts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", required=True, help="labels.csv (colonnes: genrename, filepath)")
    parser.add_argument("--root", required=True, help="Racine dataset")
    parser.add_argument("--features_csv", required=True, help="features_struct.csv")
    parser.add_argument("--out", required=True, help="Dossier de sortie")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--n_folds", type=int, default=5, help="Nombre de folds OOF")
    parser.add_argument(
        "--text_mode",
        choices=["trafilatura", "html_text_only", "html_text_no_js_css"],
        default="html_text_only",
    )
    parser.add_argument("--min_df", type=int, default=2)
    parser.add_argument("--max_features", type=int, default=200_000)
    parser.add_argument("--svm_C", type=float, default=0.5)
    parser.add_argument("--calib_method", choices=["sigmoid", "isotonic"], default="sigmoid")
    parser.add_argument("--calib_cv", type=int, default=3, help="CV interne pour la calibration")
    parser.add_argument("--drop_url_like", action="store_true", help="Retire les colonnes url-like")
    parser.add_argument("--balanced", action="store_true", help="Active class_weight='balanced'")
    args = parser.parse_args()

    labels_path = Path(args.labels)
    root = Path(args.root)
    features_path = Path(args.features_csv)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_labels_and_features(labels_path, features_path)
    y = df["genrename"].values
    X_struct, num_cols = select_numeric_struct_features(df, drop_url_like=args.drop_url_like)
    texts = build_text_corpus(root, df["filepath"].astype(str).tolist(), args.text_mode)

    idx = np.arange(len(df))
    tr_idx, te_idx = train_test_split(
        idx,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=y,
    )

    X_text_tr = [texts[i] for i in tr_idx]
    X_text_te = [texts[i] for i in te_idx]
    X_struct_tr = X_struct[tr_idx]
    X_struct_te = X_struct[te_idx]
    y_tr = y[tr_idx]
    y_te = y[te_idx]
    fp_te = df.iloc[te_idx]["filepath"].tolist()
    classes = np.unique(y_tr)

    text_base = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="char",
                    ngram_range=(3, 5),
                    min_df=args.min_df,
                    max_features=args.max_features,
                    lowercase=True,
                    strip_accents="unicode",
                    norm="l2",
                ),
            ),
            ("svm", LinearSVC(C=args.svm_C, max_iter=10000, dual=True)),
        ]
    )

    text_model = CalibratedClassifierCV(
        estimator=text_base,
        method=args.calib_method,
        cv=args.calib_cv,
    )
    struct_model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "lr",
                LogisticRegression(
                    max_iter=4000,
                    class_weight=("balanced" if args.balanced else None),
                    n_jobs=None,
                ),
            ),
        ]
    )
    meta_model = LogisticRegression(
        max_iter=4000,
        class_weight=("balanced" if args.balanced else None),
        n_jobs=None,
    )

    skf = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
    oof_text = np.zeros((len(tr_idx), len(classes)), dtype=np.float32)
    oof_struct = np.zeros((len(tr_idx), len(classes)), dtype=np.float32)
    tr_idx_arr = np.array(tr_idx)

    for fold, (a, b) in enumerate(skf.split(np.zeros(len(tr_idx)), y_tr), start=1):
        tr_a = tr_idx_arr[a]
        tr_b = tr_idx_arr[b]

        X_text_a = [texts[i] for i in tr_a]
        X_text_b = [texts[i] for i in tr_b]
        X_struct_a = X_struct[tr_a]
        X_struct_b = X_struct[tr_b]
        y_a = y[tr_a]

        text_model.fit(X_text_a, y_a)
        struct_model.fit(X_struct_a, y_a)

        oof_text[b, :] = text_model.predict_proba(X_text_b)
        oof_struct[b, :] = struct_model.predict_proba(X_struct_b)
        print(f"[OOF] fold {fold}/{args.n_folds} done.")

    X_meta_tr = np.hstack([oof_text, oof_struct])

    text_model.fit(X_text_tr, y_tr)
    struct_model.fit(X_struct_tr, y_tr)
    p_text_te = text_model.predict_proba(X_text_te)
    p_struct_te = struct_model.predict_proba(X_struct_te)
    X_meta_te = np.hstack([p_text_te, p_struct_te])

    meta_model.fit(X_meta_tr, y_tr)
    y_pred = meta_model.predict(X_meta_te)

    acc = accuracy_score(y_te, y_pred)
    macro_f1 = f1_score(y_te, y_pred, average="macro")

    print("\n=== STACKING CALIBRATED (texte + struct) ===")
    print(f"Text mode           : {args.text_mode}")
    print(f"drop_url_like       : {bool(args.drop_url_like)}")
    print(f"balanced            : {bool(args.balanced)}")
    print(f"n_struct_features   : {len(num_cols)}")
    print(f"Accuracy            : {acc:.3f}")
    print(f"Macro-F1            : {macro_f1:.3f}\n")
    print(classification_report(y_te, y_pred, digits=3, zero_division=0))

    pred_df = pd.DataFrame({"filepath": fp_te, "y_true": y_te, "y_pred": y_pred})
    pred_df.to_csv(out_dir / "preds_stacking_calibrated.csv", index=False)

    labels_sorted = sorted(np.unique(y))
    cm = confusion_matrix(y_te, y_pred, labels=labels_sorted)
    pd.DataFrame(cm, index=labels_sorted, columns=labels_sorted).to_csv(
        out_dir / "confusion_matrix_stacking_calibrated.csv",
        index=True,
    )

    metrics = {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "text_mode": args.text_mode,
        "drop_url_like": bool(args.drop_url_like),
        "balanced": bool(args.balanced),
        "n_struct_features": int(len(num_cols)),
        "n_folds_oof": int(args.n_folds),
        "calib_method": args.calib_method,
        "calib_cv": int(args.calib_cv),
    }
    (out_dir / "metrics_stacking_calibrated.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"[OK] Ecrit -> {out_dir/'preds_stacking_calibrated.csv'}")
    print(f"[OK] Ecrit -> {out_dir/'confusion_matrix_stacking_calibrated.csv'}")
    print(f"[OK] Ecrit -> {out_dir/'metrics_stacking_calibrated.json'}")


if __name__ == "__main__":
    main()
