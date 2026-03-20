#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Text-only baselines for KI-04 and PaGA-12 using HTML-derived representations."""

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.svm import LinearSVC

from text_representations import extract_representation, split_indices


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", required=True, help="Chemin vers labels.csv (genrename, filepath)")
    parser.add_argument("--root", required=True, help="Racine contenant les fichiers HTML")
    parser.add_argument("--out", required=True, help="Dossier de sortie")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min_df", type=int, default=2)
    parser.add_argument("--max_features", type=int, default=200_000)
    parser.add_argument(
        "--mode",
        choices=[
            "trafilatura",
            "html_text_only",
            "html_text_no_js_css",
            "tag_ngrams",
            "tag_struct_char",
        ],
        default="trafilatura",
        help="Representation derivee du HTML",
    )
    parser.add_argument(
        "--split",
        choices=["random", "domain"],
        default="random",
        help="Split stratifie ou groupe par domaine",
    )
    parser.add_argument(
        "--url_col",
        default="url",
        help="Nom de la colonne URL utilisee si --split domain",
    )
    args = parser.parse_args()

    labels_path = Path(args.labels)
    root = Path(args.root)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(labels_path)
    if not {"genrename", "filepath"}.issubset(df.columns):
        raise SystemExit("labels.csv doit contenir au moins les colonnes: genrename, filepath")

    texts = []
    filepaths = []
    for _, row in df.iterrows():
        fp_rel = str(row["filepath"])
        fp = root / fp_rel
        filepaths.append(fp_rel)
        texts.append(extract_representation(fp, args.mode) if fp.exists() else "")

    y_all = df["genrename"].values
    train_idx, test_idx = split_indices(
        df,
        y=y_all,
        split=args.split,
        test_size=0.2,
        seed=args.seed,
        url_col=args.url_col,
    )

    X_train = [texts[i] for i in train_idx]
    X_test = [texts[i] for i in test_idx]
    y_train = y_all[train_idx]
    y_test = y_all[test_idx]
    fp_test = [filepaths[i] for i in test_idx]

    if args.mode == "tag_ngrams":
        vectorizer = TfidfVectorizer(
            analyzer="word",
            ngram_range=(2, 5),
            min_df=args.min_df,
            max_features=args.max_features,
            lowercase=False,
            norm="l2",
        )
    else:
        vectorizer = TfidfVectorizer(
            analyzer="char",
            ngram_range=(3, 5),
            min_df=args.min_df,
            max_features=args.max_features,
            lowercase=True,
            strip_accents="unicode",
            norm="l2",
        )

    Xtr = vectorizer.fit_transform(X_train)
    Xte = vectorizer.transform(X_test)

    clf = LinearSVC(C=0.5, max_iter=10000, dual=True)
    clf.fit(Xtr, y_train)

    y_pred = clf.predict(Xte)
    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")

    print("\n=== Classification report ===")
    print(classification_report(y_test, y_pred, digits=3, zero_division=0))

    pred_df = pd.DataFrame({"filepath": fp_test, "y_true": y_test, "y_pred": y_pred})
    pred_df.to_csv(out_dir / "preds_char_svm.csv", index=False)

    labels = sorted(df["genrename"].unique())
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(
        out_dir / "confusion_matrix_char_svm.csv",
        index=True,
    )

    metrics = {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "mode": args.mode,
        "split": args.split,
        "seed": int(args.seed),
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
    }
    (out_dir / "metrics_char_svm.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    print(f"[OK] Ecrit -> {out_dir/'preds_char_svm.csv'}")
    print(f"[OK] Ecrit -> {out_dir/'confusion_matrix_char_svm.csv'}")
    print(f"[OK] Ecrit -> {out_dir/'metrics_char_svm.json'}")


if __name__ == "__main__":
    main()
