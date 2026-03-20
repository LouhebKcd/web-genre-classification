#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
markuplm_webgenre.py

Fine-tuning de MarkupLM pour la classification de genre sur KI-04 ou PaGA-12.

Utilisation typique :

  # KI-04
  python models/markuplm_webgenre.py \
    --dataset ki04 \
    --epochs 3 \
    --batch_size 4 \
    --max_length 512

  # PaGA-12
  python models/markuplm_webgenre.py \
    --dataset paga12 \
    --epochs 3 \
    --batch_size 4 \
    --max_length 512

On peut surcharger labels/root/out et les hyperparamètres :
  --learning_rate, --weight_decay, --out
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

from transformers import (
    MarkupLMProcessor,
    MarkupLMForSequenceClassification,
    TrainingArguments,
    Trainer,
)


def read_html(path: Path) -> str:
    """Lit le HTML brut (sans nettoyage) pour profiter du texte + structure."""
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return path.read_text(encoding="latin-1", errors="ignore")


class WebGenreDataset(torch.utils.data.Dataset):
    def __init__(self, html_strings, labels, processor, max_length: int = 512):
        self.html_strings = list(html_strings)
        self.labels = list(labels)
        self.processor = processor
        self.max_length = max_length

    def __len__(self):
        return len(self.html_strings)

    def __getitem__(self, idx):
        html = self.html_strings[idx]
        label = int(self.labels[idx])

        enc = self.processor(
            html,
            return_tensors="pt",
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
        )
        # on enlève la dim batch (1, L) -> (L,)
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(label, dtype=torch.long)
        return item


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    macro_f1 = f1_score(labels, preds, average="macro")
    return {
        "accuracy": acc,
        "f1_macro": macro_f1,
    }


def resolve_paths(args):
    """
    Choisit labels/root/out en fonction de --dataset,
    avec possibilité de surcharger via les arguments explicites.
    """
    if args.dataset == "ki04":
        default_labels = Path("data/ki04/labels.csv")
        default_root = Path("data/ki04")
        default_out = Path("outputs/ki04_markuplm")
    elif args.dataset == "paga12":
        default_labels = Path("data/paga12/labels.csv")
        default_root = Path("data/paga12")
        default_out = Path("outputs/paga12_markuplm")
    else:
        raise SystemExit(f"Dataset inconnu: {args.dataset}")

    labels_path = Path(args.labels) if args.labels else default_labels
    root = Path(args.root) if args.root else default_root
    out_dir = Path(args.out) if args.out else default_out

    return labels_path, root, out_dir


def main():
    ap = argparse.ArgumentParser()

    # Dataset & chemins
    ap.add_argument(
        "--dataset",
        choices=["ki04", "paga12"],
        required=True,
        help="Choix du corpus : ki04 ou paga12",
    )
    ap.add_argument("--labels", help="Chemin vers labels.csv (optionnel, sinon par défaut selon dataset)")
    ap.add_argument("--root",   help="Racine des fichiers HTML (optionnel, sinon par défaut)")
    ap.add_argument("--out",    type=str, default=None, help="Dossier de sortie (optionnel, sinon par défaut)")

    # Modèle & entraînement
    ap.add_argument("--model_name", default="microsoft/markuplm-base",
                    help="Nom du modèle MarkupLM pré-entraîné (HF Hub)")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--max_length", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)

    # Hyperparamètres tunables
    ap.add_argument("--learning_rate", type=float, default=2e-5)
    ap.add_argument("--weight_decay", type=float, default=0.01)

    args = ap.parse_args()

    # Résolution des chemins
    labels_path, root, out_dir = resolve_paths(args)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Dataset : {args.dataset}")
    print(f"[INFO] labels : {labels_path}")
    print(f"[INFO] root   : {root}")
    print(f"[INFO] out    : {out_dir}")

    # ---------- Charger labels ----------
    df = pd.read_csv(labels_path)
    if not {"genrename", "filepath"}.issubset(df.columns):
        raise SystemExit("labels.csv doit contenir au moins genrename et filepath")

    # ---------- Lire le HTML brut ----------
    df["filepath"] = df["filepath"].astype(str)
    html_list = []
    for fp_rel in df["filepath"]:
        fp = root / fp_rel
        if fp.exists():
            html_list.append(read_html(fp))
        else:
            html_list.append("<html></html>")
    df["html"] = html_list

    # ---------- Encoder les labels en ids ----------
    label_names = sorted(df["genrename"].unique())
    label2id = {name: i for i, name in enumerate(label_names)}
    id2label = {i: name for name, i in label2id.items()}

    df["label_id"] = df["genrename"].map(label2id)

    # ---------- Split train / test ----------
    train_df, test_df = train_test_split(
        df,
        test_size=0.2,
        random_state=args.seed,
        stratify=df["label_id"],
    )

    print(f"[INFO] Train size: {len(train_df)}, Test size: {len(test_df)}")
    print(f"[INFO] Genres ({len(label_names)}): {label_names}")

    # ---------- Charger processor + modèle MarkupLM ----------
    processor = MarkupLMProcessor.from_pretrained(args.model_name)
    model = MarkupLMForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(label_names),
        id2label=id2label,
        label2id=label2id,
    )

    # ---------- Construire datasets ----------
    train_dataset = WebGenreDataset(
        html_strings=train_df["html"].tolist(),
        labels=train_df["label_id"].tolist(),
        processor=processor,
        max_length=args.max_length,
    )
    test_dataset = WebGenreDataset(
        html_strings=test_df["html"].tolist(),
        labels=test_df["label_id"].tolist(),
        processor=processor,
        max_length=args.max_length,
    )

    # ---------- Arguments d'entraînement ----------
    training_args = TrainingArguments(
        output_dir=str(out_dir),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        tokenizer=processor,  # FutureWarning ok, mais ça marche
        compute_metrics=compute_metrics,
    )

    # ---------- Entraînement ----------
    trainer.train()

    # ---------- Évaluation finale ----------
    metrics = trainer.evaluate()
    print("\n=== MarkupLM web genre : résultats finaux ===")
    print(metrics)

    # Sauvegarde des métriques pour la recherche d'hyperparamètres
    with open(out_dir / "eval_results.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # ---------- Sauvegarde du modèle ----------
    trainer.save_model(out_dir)
    processor.save_pretrained(out_dir)
    print(f"[OK] Modèle + processor sauvegardés dans {out_dir}")


if __name__ == "__main__":
    main()
