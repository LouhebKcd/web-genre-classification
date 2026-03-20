#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gnn_dom_webgenre.py

GNN sur l'arbre DOM pour la classification de genre (KI-04 / PaGA-12).

Utilisation typique :

  # KI-04
  python models/gnn_dom_webgenre.py --dataset ki04

  # PaGA-12
  python models/gnn_dom_webgenre.py --dataset paga12

Arguments utiles :
  --epochs, --batch_size, --max_nodes, --hidden_dim, etc.
"""

import argparse
from pathlib import Path
import re
from collections import Counter

import numpy as np
import pandas as pd
from bs4 import BeautifulSoup

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score

from torch_geometric.data import Data, Dataset
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, global_mean_pool


# -----------------------------
# Utilitaires HTML -> graphe
# -----------------------------

TAG_WHITELIST = [
    "html", "head", "body",
    "div", "section", "article", "nav", "header", "footer",
    "p", "span", "a", "ul", "ol", "li",
    "table", "tr", "td",
    "form", "input", "button", "label", "textarea", "select",
    "img", "video", "audio",
    "h1", "h2", "h3", "h4", "h5", "h6",
]


def read_html(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return path.read_text(encoding="latin-1", errors="ignore")


def node_features_from_tag(tag, depth: int) -> dict:
    """Construit un petit vecteur de features pour un noeud DOM."""
    # type de balise
    name = tag.name if tag.name is not None else "text"
    if name not in TAG_WHITELIST:
        name = "other"

    text = tag.get_text(separator=" ", strip=True) if hasattr(tag, "get_text") else ""
    n_chars = len(text)
    n_words = len(text.split()) if text else 0
    n_children = len(getattr(tag, "contents", []))

    return {
        "tag_name": name,
        "depth": depth,
        "n_chars": n_chars,
        "n_words": n_words,
        "n_children": n_children,
    }


def build_dom_graph(html: str, max_nodes: int = 500):
    """
    Parse le HTML, construit un graphe DOM simplifié :
      - noeuds : balises DOM (filtrées) + quelques text nodes implicites
      - arêtes : parent <-> enfant
    Retourne (node_dicts, edge_index_np) ou (None, None) si échec.
    """
    try:
        soup = BeautifulSoup(html, "lxml")
    except Exception:
        return None, None

    # On part de <body> si possible
    root = soup.body if soup.body is not None else soup

    node_dicts = []
    edges = []
    stack = [(root, 0, -1)]  # (node, depth, parent_idx)

    while stack and len(node_dicts) < max_nodes:
        node, depth, parent_idx = stack.pop()
        if not hasattr(node, "name"):
            continue

        feat = node_features_from_tag(node, depth)
        cur_idx = len(node_dicts)
        node_dicts.append(feat)

        if parent_idx >= 0:
            edges.append((parent_idx, cur_idx))
            edges.append((cur_idx, parent_idx))

        # enfants
        children = [c for c in node.contents if getattr(c, "name", None) is not None]
        for child in children:
            stack.append((child, depth + 1, cur_idx))

    if len(node_dicts) == 0:
        return None, None

    if len(edges) == 0:
        # graphe isolé, on met un self-loop
        edges = [(0, 0)]

    edge_index = np.array(edges).T  # shape (2, E)
    return node_dicts, edge_index


# -----------------------------
# Dataset PyG
# -----------------------------

class WebGenreDomDataset(Dataset):
    def __init__(self, labels_path: Path, html_root: Path,
                 label2id: dict, max_nodes: int = 500, transform=None):
        super().__init__(None, transform=transform)
        self.labels_df = pd.read_csv(labels_path)
        if not {"genrename", "filepath"}.issubset(self.labels_df.columns):
            raise ValueError("labels.csv doit contenir genrename et filepath")

        self.html_root = html_root
        self.label2id = label2id
        self.max_nodes = max_nodes

        # construire vocab de tags
        tags = set(TAG_WHITELIST + ["other", "text"])
        self.tag2idx = {t: i for i, t in enumerate(sorted(tags))}
        self.num_tag_types = len(self.tag2idx)

        self._data_list = self._build_all_graphs()

    def _build_all_graphs(self):
        data_list = []
        skipped = 0

        for _, row in self.labels_df.iterrows():
            genrename = row["genrename"]
            fp_rel = str(row["filepath"])
            fp = self.html_root / fp_rel

            if not fp.exists():
                skipped += 1
                continue

            html = read_html(fp)
            node_dicts, edge_index_np = build_dom_graph(html, max_nodes=self.max_nodes)
            if node_dicts is None:
                skipped += 1
                continue

            # convertir node_dicts -> X tensor
            X = self._node_dicts_to_tensor(node_dicts)  # (N, F)
            edge_index = torch.tensor(edge_index_np, dtype=torch.long)

            y = torch.tensor([self.label2id[genrename]], dtype=torch.long)
            data = Data(x=X, edge_index=edge_index, y=y)
            data_list.append(data)

        print(f"[INFO] Graphs construits: {len(data_list)}, pages ignorées: {skipped}")
        return data_list

    def _node_dicts_to_tensor(self, node_dicts):
        N = len(node_dicts)
        F = self.num_tag_types + 3  # one-hot tag + depth + n_chars + n_children (on simplifie)
        X = np.zeros((N, F), dtype=np.float32)

        for i, d in enumerate(node_dicts):
            tag = d["tag_name"]
            tag_idx = self.tag2idx.get(tag, self.tag2idx["other"])
            X[i, tag_idx] = 1.0

            depth = float(d["depth"])
            n_chars = float(d["n_chars"])
            n_children = float(d["n_children"])

            X[i, self.num_tag_types + 0] = depth
            X[i, self.num_tag_types + 1] = n_chars
            X[i, self.num_tag_types + 2] = n_children

        # normalisation grossière des colonnes numériques
        if N > 0:
            X[:, self.num_tag_types + 0] /= (X[:, self.num_tag_types + 0].max() + 1e-6)
            X[:, self.num_tag_types + 1] /= (X[:, self.num_tag_types + 1].max() + 1e-6)
            X[:, self.num_tag_types + 2] /= (X[:, self.num_tag_types + 2].max() + 1e-6)

        return torch.from_numpy(X)

    def len(self):
        return len(self._data_list)

    def get(self, idx):
        return self._data_list[idx]


# -----------------------------
# Modèle GCN simple
# -----------------------------

class DomGCN(nn.Module):
    def __init__(self, in_dim, hidden_dim, num_classes, dropout=0.5):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.lin = nn.Linear(hidden_dim, num_classes)
        self.dropout = dropout

    def forward(self, x, edge_index, batch):
        # 2 couches GCN + global pooling
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        x = self.conv2(x, edge_index)
        x = F.relu(x)

        x = global_mean_pool(x, batch)  # (batch_size, hidden_dim)
        x = self.lin(x)
        return x


# -----------------------------
# Utils
# -----------------------------

def resolve_paths(args):
    if args.dataset == "ki04":
        default_labels = Path("data/ki04/labels.csv")
        default_root = Path("data/ki04")
    elif args.dataset == "paga12":
        default_labels = Path("data/paga12/labels.csv")
        default_root = Path("data/paga12")
    else:
        raise SystemExit(f"Dataset inconnu: {args.dataset}")

    labels_path = Path(args.labels) if args.labels else default_labels
    root = Path(args.root) if args.root else default_root
    return labels_path, root


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        out = model(batch.x, batch.edge_index, batch.batch)
        loss = F.cross_entropy(out, batch.y.view(-1))
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item()) * batch.num_graphs
    return total_loss / len(loader.dataset)


def eval_model(model, loader, device, label_names):
    model.eval()
    all_true, all_pred = [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            out = model(batch.x, batch.edge_index, batch.batch)
            pred = out.argmax(dim=-1).cpu().numpy()
            y = batch.y.view(-1).cpu().numpy()
            all_true.extend(y)
            all_pred.extend(pred)

    acc = accuracy_score(all_true, all_pred)
    macro_f1 = f1_score(all_true, all_pred, average="macro")
    return acc, macro_f1


# -----------------------------
# main
# -----------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["ki04", "paga12"], required=True)
    ap.add_argument("--labels", help="Chemin vers labels.csv (optionnel)")
    ap.add_argument("--root", help="Racine des fichiers HTML (optionnel)")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--hidden_dim", type=int, default=64)
    ap.add_argument("--max_nodes", type=int, default=500)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    labels_path, html_root = resolve_paths(args)
    df = pd.read_csv(labels_path)
    if not {"genrename", "filepath"}.issubset(df.columns):
        raise SystemExit("labels.csv doit contenir genrename et filepath")

    label_names = sorted(df["genrename"].unique())
    label2id = {name: i for i, name in enumerate(label_names)}
    print(f"[INFO] Dataset: {args.dataset}, genres = {len(label_names)}")

    # Dataset complet (on découpera ensuite en train/test)
    full_dataset = WebGenreDomDataset(
        labels_path=labels_path,
        html_root=html_root,
        label2id=label2id,
        max_nodes=args.max_nodes,
    )

    # Split train/test en indices
    indices = np.arange(len(full_dataset))
    y_all = [full_dataset[i].y.item() for i in indices]
    train_idx, test_idx = train_test_split(
        indices,
        test_size=0.2,
        random_state=args.seed,
        stratify=y_all,
    )

    train_subset = [full_dataset[i] for i in train_idx]
    test_subset = [full_dataset[i] for i in test_idx]

    train_loader = DataLoader(train_subset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_subset, batch_size=args.batch_size, shuffle=False)

    in_dim = full_dataset[0].x.size(1)
    num_classes = len(label_names)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = DomGCN(in_dim=in_dim, hidden_dim=args.hidden_dim, num_classes=num_classes)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    print(f"[INFO] in_dim={in_dim}, hidden_dim={args.hidden_dim}, num_classes={num_classes}")
    print(f"[INFO] Train graphs={len(train_subset)}, Test graphs={len(test_subset)}")

    for epoch in range(1, args.epochs + 1):
        loss = train_one_epoch(model, train_loader, optimizer, device)
        acc, macro_f1 = eval_model(model, test_loader, device, label_names)
        print(f"[Epoch {epoch:02d}] loss={loss:.4f}, acc={acc:.3f}, f1_macro={macro_f1:.3f}")

    print("[DONE] Entraînement GNN DOM terminé.")


if __name__ == "__main__":
    main()
