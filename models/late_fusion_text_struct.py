#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Late fusion between a text baseline and a structural baseline."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from text_representations import extract_representation


def softmax(x: np.ndarray, axis: int = 1) -> np.ndarray:
    """Stable softmax used to convert decision scores into pseudo-probabilities."""
    x = x.astype(float)
    x = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", required=True, help="labels.csv (contient genrename, filepath)")
    parser.add_argument("--root", required=True, help="Racine contenant les HTML")
    parser.add_argument("--struct", required=True, help="CSV des features structurelles")
    parser.add_argument("--out", required=True, help="Dossier de sortie")
    parser.add_argument(
        "--mode",
        choices=["trafilatura", "html_text_only", "html_text_no_js_css"],
        default="html_text_only",
        help="Representation textuelle derivee du HTML",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min_df", type=int, default=2)
    parser.add_argument("--max_features", type=int, default=200_000)
    parser.add_argument("--alpha", type=float, default=0.7, help="Poids du modele texte dans la fusion")
    args = parser.parse_args()

    labels_path = Path(args.labels)
    root = Path(args.root)
    struct_path = Path(args.struct)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(labels_path)
    if not {"genrename", "filepath"}.issubset(df.columns):
        raise SystemExit("labels.csv doit contenir au moins genrename et filepath")

    sf = pd.read_csv(struct_path)
    if "filepath" not in sf.columns:
        raise SystemExit("Le CSV de features doit contenir une colonne 'filepath' pour l'alignement")

    sf["filepath"] = sf["filepath"].astype(str)
    non_num = {"filepath", "url", "urlid", "genreid", "genrename"}
    num_cols = [
        column
        for column in sf.columns
        if column not in non_num and pd.api.types.is_numeric_dtype(sf[column])
    ]
    if not num_cols:
        raise SystemExit("Aucune colonne numerique trouvee dans le CSV de features")

    feat_dim = len(num_cols)
    feat_map = {
        row["filepath"]: row[num_cols].values.astype(float)
        for _, row in sf.iterrows()
    }

    texts, y, filepaths, Xnum = [], [], [], []
    for _, row in df.iterrows():
        fp_rel = str(row["filepath"])
        fp = root / fp_rel
        filepaths.append(fp_rel)
        texts.append(extract_representation(fp, args.mode) if fp.exists() else "")
        y.append(row["genrename"])
        Xnum.append(feat_map.get(fp_rel, np.zeros(feat_dim, dtype=float)))

    Xnum = np.vstack(Xnum)
    y = np.array(y)

    Xtr_texts, Xte_texts, Xtr_num, Xte_num, y_tr, y_te, fp_tr, fp_te = train_test_split(
        texts,
        Xnum,
        y,
        filepaths,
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

    clf_text = LinearSVC(C=0.5, max_iter=10000, dual=True)
    clf_text.fit(Xtr_tfidf, y_tr)
    y_pred_text = clf_text.predict(Xte_tfidf)
    scores_text = clf_text.decision_function(Xte_tfidf)
    if scores_text.ndim == 1:
        scores_text = scores_text[:, None]
    proba_text = softmax(scores_text, axis=1)

    scaler = StandardScaler(with_mean=False)
    Xtr_num_scaled = scaler.fit_transform(csr_matrix(Xtr_num))
    Xte_num_scaled = scaler.transform(csr_matrix(Xte_num))

    clf_struct = LogisticRegression(
        max_iter=2000,
        multi_class="ovr",
        class_weight="balanced",
    )
    clf_struct.fit(Xtr_num_scaled, y_tr)
    y_pred_struct = clf_struct.predict(Xte_num_scaled)
    proba_struct_raw = clf_struct.predict_proba(Xte_num_scaled)

    classes_text = clf_text.classes_
    class_to_idx_struct = {label: index for index, label in enumerate(clf_struct.classes_)}
    proba_struct = np.zeros_like(proba_text)
    for j, label in enumerate(classes_text):
        if label in class_to_idx_struct:
            proba_struct[:, j] = proba_struct_raw[:, class_to_idx_struct[label]]

    proba_fused = args.alpha * proba_text + (1.0 - args.alpha) * proba_struct
    y_pred_fused = classes_text[np.argmax(proba_fused, axis=1)]

    macro_f1_text = f1_score(y_te, y_pred_text, average="macro")
    macro_f1_struct = f1_score(y_te, y_pred_struct, average="macro")
    macro_f1_fused = f1_score(y_te, y_pred_fused, average="macro")
    acc_fused = accuracy_score(y_te, y_pred_fused)

    print(f"\n=== Modele texte seul (mode: {args.mode}) ===")
    print(classification_report(y_te, y_pred_text, digits=3, zero_division=0))

    print("\n=== Modele structure seul ===")
    print(classification_report(y_te, y_pred_struct, digits=3, zero_division=0))

    print(f"\n=== Late fusion (alpha = {args.alpha:.2f}) ===")
    print(classification_report(y_te, y_pred_fused, digits=3, zero_division=0))

    out_pred = pd.DataFrame(
        {
            "filepath": fp_te,
            "y_true": y_te,
            "y_pred_text": y_pred_text,
            "y_pred_struct": y_pred_struct,
            "y_pred_fused": y_pred_fused,
        }
    )
    out_pred.to_csv(out_dir / "preds_late_fusion.csv", index=False)

    labels = sorted(np.unique(y_te))
    cm_fused = confusion_matrix(y_te, y_pred_fused, labels=labels)
    pd.DataFrame(cm_fused, index=labels, columns=labels).to_csv(
        out_dir / "confusion_matrix_late_fusion.csv",
        index=True,
    )

    metrics = {
        "accuracy_fused": float(acc_fused),
        "macro_f1_text": float(macro_f1_text),
        "macro_f1_struct": float(macro_f1_struct),
        "macro_f1_fused": float(macro_f1_fused),
        "alpha": float(args.alpha),
        "mode": args.mode,
        "n_struct_features": int(feat_dim),
        "n_test": int(len(y_te)),
    }
    (out_dir / "metrics_late_fusion.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    print(f"\n[OK] Ecrit -> {out_dir/'preds_late_fusion.csv'}")
    print(f"[OK] Ecrit -> {out_dir/'confusion_matrix_late_fusion.csv'}")
    print(f"[OK] Ecrit -> {out_dir/'metrics_late_fusion.json'}")


if __name__ == "__main__":
    main()
