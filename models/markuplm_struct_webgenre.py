#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
markuplm_struct_webgenre.py

Fine-tuning d'un modèle multimodal HTML-only :
  MarkupLM (texte + structure DOM implicite) + mini-features DOM globales
  (features_struct.csv) pour la classification de genre (KI-04 / PaGA-12).

Idée :
  - On encode le HTML brut avec MarkupLM -> vecteur [CLS] de taille 768.
  - On récupère pour chaque page ses mini-features DOM (features_struct.csv).
  - On concatène [CLS ; features_struct] et on envoie dans une tête de classification.

Utilisation typique :

  # KI-04
  python models/markuplm_struct_webgenre.py \
    --dataset ki04 \
    --epochs 3 \
    --batch_size 4 \
    --max_length 512

  # PaGA-12
  python models/markuplm_struct_webgenre.py \
    --dataset paga12 \
    --epochs 3 \
    --batch_size 2 \
    --max_length 512
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset as TorchDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

from transformers import (
    MarkupLMProcessor,
    MarkupLMModel,
    TrainingArguments,
    Trainer,
)


# =========================
# Utils
# =========================

def read_html(path: Path) -> str:
    """Lit le HTML brut (sans nettoyage) pour profiter du texte + structure."""
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return path.read_text(encoding="latin-1", errors="ignore")


class WebGenreMarkupLMStructDataset(TorchDataset):
    """
    Dataset :
      - html_strings : HTML brut
      - struct_feats : vecteurs de mini-features DOM (numpy -> tensor float32)
      - labels      : ids de genres
    """

    def __init__(
        self,
        html_strings,
        struct_feats,
        labels,
        processor: MarkupLMProcessor,
        max_length: int = 512,
    ):
        self.html_strings = list(html_strings)
        self.struct_feats = [np.asarray(v, dtype=np.float32) for v in struct_feats]
        self.labels = list(labels)
        self.processor = processor
        self.max_length = max_length

    def __len__(self):
        return len(self.html_strings)

    def __getitem__(self, idx):
        html = self.html_strings[idx]
        struct_vec = self.struct_feats[idx]
        label = int(self.labels[idx])

        enc = self.processor(
            html,
            return_tensors="pt",
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}

        item["struct_feats"] = torch.from_numpy(struct_vec)  # (D_struct,)
        item["labels"] = torch.tensor(label, dtype=torch.long)
        return item


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    macro_f1 = f1_score(labels, preds, average="macro")
    return {"accuracy": acc, "f1_macro": macro_f1}


def resolve_paths(args):
    """Choix des chemins par défaut selon le dataset."""
    if args.dataset == "ki04":
        default_labels = Path("data/ki04/labels.csv")
        default_root = Path("data/ki04")
        default_struct = Path("outputs/ki04/features_struct.csv")
        default_out = Path("outputs/ki04_markuplm_struct")
    elif args.dataset == "paga12":
        default_labels = Path("data/paga12/labels.csv")
        default_root = Path("data/paga12")
        default_struct = Path("outputs/paga12/features_struct.csv")
        default_out = Path("outputs/paga12_markuplm_struct")
    else:
        raise SystemExit(f"Dataset inconnu: {args.dataset}")

    labels_path = Path(args.labels) if args.labels else default_labels
    root = Path(args.root) if args.root else default_root
    struct_path = Path(args.struct) if args.struct else default_struct
    out_dir = Path(args.out) if args.out else default_out

    return labels_path, root, struct_path, out_dir


# =========================
# Modèle : MarkupLM + struct_feats
# =========================

class MarkupLMWithStruct(nn.Module):
    """
    - Encodage HTML : MarkupLMModel
    - Concat [CLS_html ; struct_feats] -> Linear -> num_labels
    """

    def __init__(
        self,
        model_name: str,
        struct_dim: int,
        num_labels: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.markuplm = MarkupLMModel.from_pretrained(model_name)
        hidden_size = self.markuplm.config.hidden_size  # 768 pour markuplm-base

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size + struct_dim, num_labels)

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        struct_feats=None,
        labels=None,
        **kwargs,
    ):
        outputs = self.markuplm(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        # [CLS] = premier token
        cls_html = outputs.last_hidden_state[:, 0, :]  # (B, H_html)

        # struct_feats : (B, D_struct)
        if struct_feats is None:
            raise ValueError("struct_feats manquant dans le batch")

        h = torch.cat([cls_html, struct_feats], dim=-1)
        h = self.dropout(h)
        logits = self.classifier(h)

        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits, labels)

        return {"loss": loss, "logits": logits}


# =========================
# Data collator
# =========================

class StructDataCollator:
    """
    Batch simple : on empile tout, on suppose max_length fixé, donc pas besoin de padding dynamique.
    """

    def __call__(self, features):
        batch = {}

        # input_ids, attention_mask, token_type_ids, struct_feats, labels
        keys = features[0].keys()
        for k in keys:
            vals = [f[k] for f in features]
            if k == "labels":
                batch[k] = torch.stack(vals, dim=0)
            else:
                batch[k] = torch.stack(vals, dim=0)

        # Trainer passera ce dict tel quel au modèle
        return batch


# =========================
# main
# =========================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["ki04", "paga12"], required=True,
                    help="Choix du corpus : ki04 ou paga12")
    ap.add_argument("--labels", help="Chemin vers labels.csv (optionnel)")
    ap.add_argument("--root", help="Racine des fichiers HTML (optionnel)")
    ap.add_argument("--struct", help="Chemin vers features_struct.csv (optionnel)")
    ap.add_argument("--out", help="Dossier de sortie du modèle (optionnel)")
    ap.add_argument("--model_name", default="microsoft/markuplm-base",
                    help="Nom du modèle MarkupLM pré-entraîné")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--max_length", type=int, default=512)
    ap.add_argument("--learning_rate", type=float, default=2e-5)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    # Seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    labels_path, root, struct_path, out_dir = resolve_paths(args)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Dataset : {args.dataset}")
    print(f"[INFO] labels  : {labels_path}")
    print(f"[INFO] root    : {root}")
    print(f"[INFO] struct  : {struct_path}")
    print(f"[INFO] out     : {out_dir}")

    # ---------- Charger labels ----------
    df = pd.read_csv(labels_path)
    if not {"genrename", "filepath"}.issubset(df.columns):
        raise SystemExit("labels.csv doit contenir au moins genrename et filepath")

    df["filepath"] = df["filepath"].astype(str)

    # ---------- Lire HTML ----------
    html_list = []
    for fp_rel in df["filepath"]:
        fp = root / fp_rel
        if fp.exists():
            html_list.append(read_html(fp))
        else:
            html_list.append("<html></html>")
    df["html"] = html_list

    # ---------- Charger features_struct.csv et aligner ----------
    sf = pd.read_csv(struct_path)
    if "filepath" not in sf.columns:
        raise SystemExit("features_struct.csv doit contenir une colonne 'filepath'")

    sf["filepath"] = sf["filepath"].astype(str)

    # garder seulement colonnes numériques utiles
    non_num_cols = {"filepath", "urlid", "urlid_x", "urlid_y", "url", "genreid", "genrename"}
    num_cols = [c for c in sf.columns
                if c not in non_num_cols and pd.api.types.is_numeric_dtype(sf[c])]
    if not num_cols:
        raise SystemExit("Aucune colonne numérique trouvée dans features_struct.csv")

    print(f"[INFO] Features structurelles utilisées ({len(num_cols)} colonnes) :")
    print("       " + ", ".join(num_cols))

    # jointure labels / features sur filepath
    merged = df.merge(sf[["filepath"] + num_cols], on="filepath", how="left")
    # les pages sans features -> vecteur zeros
    struct_mat = merged[num_cols].to_numpy(dtype=np.float32)
    struct_nan = np.isnan(struct_mat)
    if struct_nan.any():
        struct_mat[struct_nan] = 0.0

    merged["struct_vec"] = list(struct_mat)

    # ---------- Encoder labels ----------
    label_names = sorted(merged["genrename"].unique())
    label2id = {name: i for i, name in enumerate(label_names)}
    id2label = {i: name for name, i in label2id.items()}

    merged["label_id"] = merged["genrename"].map(label2id)

    # ---------- Split train / test ----------
    train_df, test_df = train_test_split(
        merged,
        test_size=0.2,
        random_state=args.seed,
        stratify=merged["label_id"],
    )

    print(f"[INFO] Train size: {len(train_df)}, Test size: {len(test_df)}")
    print(f"[INFO] Genres ({len(label_names)}): {label_names}")

    # ---------- Processor MarkupLM ----------
    processor = MarkupLMProcessor.from_pretrained(args.model_name)

    # ---------- Datasets ----------
    train_dataset = WebGenreMarkupLMStructDataset(
        html_strings=train_df["html"].tolist(),
        struct_feats=train_df["struct_vec"].tolist(),
        labels=train_df["label_id"].tolist(),
        processor=processor,
        max_length=args.max_length,
    )
    test_dataset = WebGenreMarkupLMStructDataset(
        html_strings=test_df["html"].tolist(),
        struct_feats=test_df["struct_vec"].tolist(),
        labels=test_df["label_id"].tolist(),
        processor=processor,
        max_length=args.max_length,
    )

    struct_dim = len(num_cols)
    num_labels = len(label_names)

    # ---------- Modèle ----------
    model = MarkupLMWithStruct(
        model_name=args.model_name,
        struct_dim=struct_dim,
        num_labels=num_labels,
        dropout=0.1,
    )

    # ---------- TrainingArguments ----------
    training_args = TrainingArguments(
        output_dir=str(out_dir),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        logging_steps=50,
        save_total_limit=2,
        fp16=torch.cuda.is_available(),
    )

    # ---------- Trainer ----------
    data_collator = StructDataCollator()

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    # ---------- Entraînement ----------
    trainer.train()

    # ---------- Évaluation finale ----------
    metrics = trainer.evaluate()
    print("\n=== MarkupLM + struct_feats : résultats finaux ===")
    print(metrics)

    # ---------- Sauvegarde ----------
    trainer.save_model(out_dir)
    processor.save_pretrained(out_dir / "processor")
    print(f"[OK] Modèle + processor sauvegardés dans {out_dir}")


if __name__ == "__main__":
    main()
