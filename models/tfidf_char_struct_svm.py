#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Early-fusion baseline: TF-IDF char features concatenated with DOM mini-features."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from text_representations import extract_representation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", required=True, help="labels.csv (contient genrename, filepath)")
    parser.add_argument("--root", required=True, help="Racine contenant les HTML")
    parser.add_argument("--struct", required=True, help="CSV des features structurelles")
    parser.add_argument("--out", required=True, help="Dossier de sortie")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min_df", type=int, default=2)
    parser.add_argument("--max_features", type=int, default=200_000)
    parser.add_argument(
        "--mode",
        choices=["trafilatura", "html_text_only", "html_text_no_js_css"],
        default="trafilatura",
        help="Representation textuelle derivee du HTML",
    )
    args = parser.parse_args()

    labels_path = Path(args.labels)
    root = Path(args.root)
    struct_path = Path(args.struct)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(labels_path)
    if not {"genrename", "filepath"}.issubset(df.columns):
        raise SystemExit("labels.csv doit contenir genrename et filepath")

    sf = pd.read_csv(struct_path)
    non_num_cols = {"filepath", "url", "urlid", "genreid", "genrename"}
    num_cols = [
        column
        for column in sf.columns
        if column not in non_num_cols
        and pd.api.types.is_numeric_dtype(sf[column])
        and not column.lower().startswith("urlid")
    ]
    if not num_cols:
        raise SystemExit("aucune colonne numerique trouvee dans le CSV de features")

    sf["filepath"] = sf["filepath"].astype(str)
    feat_map = {row["filepath"]: row[num_cols].values.astype(float) for _, row in sf.iterrows()}
    feat_dim = len(num_cols)

    texts, y, filepaths, Xnum = [], [], [], []
    for _, row in df.iterrows():
        fp_rel = str(row["filepath"])
        fp = root / fp_rel
        filepaths.append(fp_rel)
        texts.append(extract_representation(fp, args.mode) if fp.exists() else "")
        y.append(row["genrename"])
        Xnum.append(feat_map.get(fp_rel, np.zeros(feat_dim, dtype=float)))

    Xnum = np.vstack(Xnum)

    Xtr_texts, Xte_texts, y_tr, y_te, fp_tr, fp_te, Xnum_tr, Xnum_te = train_test_split(
        texts,
        y,
        filepaths,
        Xnum,
        test_size=0.2,
        random_state=args.seed,
        stratify=y,
    )

    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        min_df=args.min_df,
        max_features=args.max_features,
        lowercase=True,
        strip_accents="unicode",
        norm="l2",
    )
    Xtr_tfidf = vectorizer.fit_transform(Xtr_texts)
    Xte_tfidf = vectorizer.transform(Xte_texts)

    scaler = StandardScaler(with_mean=False)
    Xtr_num_scaled = scaler.fit_transform(csr_matrix(Xnum_tr))
    Xte_num_scaled = scaler.transform(csr_matrix(Xnum_te))

    Xtr = hstack([Xtr_tfidf, Xtr_num_scaled], format="csr")
    Xte = hstack([Xte_tfidf, Xte_num_scaled], format="csr")

    clf = LinearSVC(C=0.5, max_iter=10000, dual=True)
    clf.fit(Xtr, y_tr)

    y_pred = clf.predict(Xte)
    acc = accuracy_score(y_te, y_pred)
    macro_f1 = f1_score(y_te, y_pred, average="macro")

    print("\n=== Classification report (TF-IDF char + mini-features) ===")
    print(classification_report(y_te, y_pred, digits=3, zero_division=0))

    pd.DataFrame({"filepath": fp_te, "y_true": y_te, "y_pred": y_pred}).to_csv(
        out_dir / "preds_char_struct_svm.csv",
        index=False,
    )

    labels = sorted(set(y_tr))
    cm = confusion_matrix(y_te, y_pred, labels=labels)
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(
        out_dir / "confusion_matrix_char_struct_svm.csv",
        index=True,
    )

    metrics = {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "mode": args.mode,
        "n_struct_features": int(feat_dim),
        "n_train": int(len(y_tr)),
        "n_test": int(len(y_te)),
    }
    (out_dir / "metrics_char_struct_svm.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    print(f"[OK] Ecrit -> {out_dir/'preds_char_struct_svm.csv'}")
    print(f"[OK] Ecrit -> {out_dir/'confusion_matrix_char_struct_svm.csv'}")
    print(f"[OK] Ecrit -> {out_dir/'metrics_char_struct_svm.json'}")
    print(f"[OK] Fusion : TF-IDF {Xtr_tfidf.shape[1]} dims + Struct {feat_dim} dims = {Xtr.shape[1]} dims")


if __name__ == "__main__":
    main()
