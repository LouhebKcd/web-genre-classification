#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
compare_preds_f1.py
Compare deux fichiers preds CSV et calcule F1 par classe + delta.
Robuste aux différences de format de filepath (préfixes root, chemins absolus, etc.)
en normalisant via un "anchor" (ex: paga12_html, ki04_html).

Usage:
  python tools/compare_preds_f1.py \
    --base outputs/paga12_text_baseline/preds_char_svm.csv \
    --new  outputs/paga12_stacking_text_struct/preds_stacking.csv \
    --out  outputs/paga12_analysis_stacking \
    --anchor paga12_html
"""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import precision_recall_fscore_support


def normalize_fp(fp: str, anchor: str | None) -> str:
    """
    Normalise un filepath pour matcher entre scripts:
    - convertit en posix
    - si anchor est présent dans le chemin, coupe tout avant anchor/
      ex: /home/.../data/paga12/paga12_html/x.html -> paga12_html/x.html
    - sinon, retire préfixes usuels "./" et "data/"
    """
    s = str(fp).replace("\\", "/").strip()

    # retirer ./ au début
    while s.startswith("./"):
        s = s[2:]

    if anchor:
        idx = s.find(anchor + "/")
        if idx != -1:
            return s[idx:]  # anchor/...
        # cas où le chemin finit par anchor (rare)
        idx2 = s.find("/" + anchor + "/")
        if idx2 != -1:
            return s[idx2 + 1:]

    # fallback: enlever prefix data/ si présent
    if s.startswith("data/"):
        s = s[len("data/"):]

    return s


def f1_by_class(y_true, y_pred, labels):
    p, r, f1, s = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    return pd.DataFrame({
        "label": labels,
        "precision": p,
        "recall": r,
        "f1": f1,
        "support": s
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="CSV baseline (filepath,y_true,y_pred)")
    ap.add_argument("--new", required=True, help="CSV nouveau (filepath,y_true,y_pred)")
    ap.add_argument("--out", required=True, help="Dossier de sortie")
    ap.add_argument("--anchor", default=None, help="Anchor commun: paga12_html ou ki04_html")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    b = pd.read_csv(args.base)
    n = pd.read_csv(args.new)

    for df in (b, n):
        if not {"filepath", "y_true", "y_pred"}.issubset(df.columns):
            raise SystemExit("Chaque CSV doit contenir: filepath, y_true, y_pred")

    # normalisation filepath
    b = b.copy()
    n = n.copy()
    b["fp_norm"] = b["filepath"].map(lambda x: normalize_fp(x, args.anchor))
    n["fp_norm"] = n["filepath"].map(lambda x: normalize_fp(x, args.anchor))

    b = b.drop_duplicates("fp_norm")
    n = n.drop_duplicates("fp_norm")

    common = sorted(set(b["fp_norm"]).intersection(set(n["fp_norm"])))
    if len(common) == 0:
        # debug utile
        print("[DEBUG] Exemples baseline fp_norm:", b["fp_norm"].head(5).tolist())
        print("[DEBUG] Exemples new fp_norm     :", n["fp_norm"].head(5).tolist())
        raise SystemExit("Aucun fp_norm commun entre les deux fichiers preds. Essaye --anchor paga12_html ou ki04_html.")

    b2 = b[b["fp_norm"].isin(common)].copy().sort_values("fp_norm")
    n2 = n[n["fp_norm"].isin(common)].copy().sort_values("fp_norm")

    y_true = b2["y_true"].values
    y_pred_base = b2["y_pred"].values
    y_pred_new = n2["y_pred"].values

    labels = sorted(pd.unique(pd.Series(list(y_true) + list(y_pred_base) + list(y_pred_new))))

    df_base = f1_by_class(y_true, y_pred_base, labels).rename(
        columns={"precision":"precision_base","recall":"recall_base","f1":"f1_base"}
    )
    df_new = f1_by_class(y_true, y_pred_new, labels).rename(
        columns={"precision":"precision_new","recall":"recall_new","f1":"f1_new"}
    )

    df = df_base.merge(df_new[["label","precision_new","recall_new","f1_new"]], on="label", how="left")
    df["delta_f1"] = df["f1_new"] - df["f1_base"]
    df = df.sort_values("delta_f1", ascending=False)

    df.to_csv(out_dir / "delta_f1_by_class.csv", index=False)

    # LaTeX table top gains
    top = df.head(10).copy()
    top["f1_base"] = top["f1_base"].map(lambda x: f"{x:.3f}")
    top["f1_new"]  = top["f1_new"].map(lambda x: f"{x:.3f}")
    top["delta_f1"]= top["delta_f1"].map(lambda x: f"{x:+.3f}")

    tex = []
    tex.append(r"\begin{table}[h]")
    tex.append(r"\centering")
    tex.append(r"\caption{Plus fortes améliorations de F1 par classe (baseline $\rightarrow$ stacking).}")
    tex.append(r"\label{tab:delta_f1_top}")
    tex.append(r"\begin{tabular}{lccc}")
    tex.append(r"\hline")
    tex.append(r"Classe & F1 baseline & F1 stacking & $\Delta$ F1 \\")
    tex.append(r"\hline")
    for _, row in top.iterrows():
        tex.append(f"{row['label']} & {row['f1_base']} & {row['f1_new']} & {row['delta_f1']} \\\\")
    tex.append(r"\hline")
    tex.append(r"\end{tabular}")
    tex.append(r"\end{table}")

    (out_dir / "delta_f1_by_class.tex").write_text("\n".join(tex), encoding="utf-8")

    print(f"[OK] Intersection pages: {len(common)}")
    print("[TOP +ΔF1]")
    print(df[["label","f1_base","f1_new","delta_f1"]].head(10).to_string(index=False))
    print("\n[TOP -ΔF1]")
    print(df[["label","f1_base","f1_new","delta_f1"]].tail(10).to_string(index=False))

    print(f"\n[OK] Écrit → {out_dir/'delta_f1_by_class.csv'}")
    print(f"[OK] Écrit → {out_dir/'delta_f1_by_class.tex'}")


if __name__ == "__main__":
    main()
