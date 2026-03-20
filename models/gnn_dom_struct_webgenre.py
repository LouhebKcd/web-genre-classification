#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gnn_dom_struct_webgenre.py

GNN sur l'arbre DOM + mini-features DOM globales (features_struct.csv)
pour la classification de genre (KI-04 / PaGA-12).

Utilisation :

  # KI-04
  python models/gnn_dom_struct_webgenre.py --dataset ki04 \
      --struct outputs/ki04/features_struct.csv

  # PaGA-12
  python models/gnn_dom_struct_webgenre.py --dataset paga12 \
      --struct outputs/paga12/features_struct.csv
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from bs4 import BeautifulSoup

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

from torch_geometric.data import Data, Dataset
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, global_mean_pool


# =========================
# HTML -> graphe DOM
# =========================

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
    name = tag.name if tag.name is not None else "text"
    if name not in TAG_WHITELIST:
        name = "other"

    text = tag.get_text(separator=" ", strip=True) if hasattr(tag, "get_text") else ""
    n_chars = len(text)
    n_children = len(getattr(tag, "contents", []))

    return {
        "tag_name": name,
        "depth": depth,
        "n_chars": n_chars,
        "n_children": n_children,
    }


def build_dom_graph(html: str, max_nodes: int = 500):
    try:
        soup = BeautifulSoup(html, "lxml")
    except Exception:
        return None, None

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

        children = [c for c in node.contents if getattr(c, "name", None) is not None]
        for child in children:
            stack.append((child, depth + 1, cur_idx))

    if len(node_dicts) == 0:
        return None, None

    if len(edges) == 0:
        edges = [(0, 0)]

    edge_index = np.array(edges).T  # (2, E)
    return node_dicts, edge_index


# =========================
# Dataset PyG avec global_x
# =========================

class WebGenreDomStructDataset(Dataset):
    def __init__(self, labels_path: Path, html_root: Path,
                 struct_path: Path, label2id: dict,
                 max_nodes: int = 500):
        super().__init__(None)
        self.labels_df = pd.read_csv(labels_path)
        if not {"genrename", "filepath"}.issubset(self.labels_df.columns):
            raise ValueError("labels.csv doit contenir genrename et filepath")

        self.html_root = html_root
        self.label2id = label2id
        self.max_nodes = max_nodes

        # charger features_struct.csv
        sf = pd.read_csv(struct_path)
        if "filepath" not in sf.columns:
            raise ValueError("features_struct.csv doit contenir une colonne 'filepath'")

        sf["filepath"] = sf["filepath"].astype(str)

        non_num_cols = {"filepath", "urlid", "urlid_x", "urlid_y",
                        "url", "genreid", "genrename"}
        num_cols = [c for c in sf.columns
                    if c not in non_num_cols and pd.api.types.is_numeric_dtype(sf[c])]
        if not num_cols:
            raise ValueError("Aucune colonne numérique trouvée dans le CSV de features")

        self.struct_cols = num_cols
        self.struct_dim = len(num_cols)

        # map filepath -> vecteur global
        self.feat_map = {
            row["filepath"]: row[num_cols].values.astype(np.float32)
            for _, row in sf.iterrows()
        }

        # vocab de tags DOM
        tags = set(TAG_WHITELIST + ["other", "text"])
        self.tag2idx = {t: i for i, t in enumerate(sorted(tags))}
        self.num_tag_types = len(self.tag2idx)

        # construire les Data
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

            X = self._node_dicts_to_tensor(node_dicts)
            edge_index = torch.tensor(edge_index_np, dtype=torch.long)
            y = torch.tensor([self.label2id[genrename]], dtype=torch.long)

            # features globales
            vec = self.feat_map.get(fp_rel)
            if vec is None:
                vec = np.zeros(self.struct_dim, dtype=np.float32)
            global_x = torch.from_numpy(vec)

            data = Data(x=X, edge_index=edge_index, y=y)
            data.global_x = global_x  # (struct_dim,)
            data_list.append(data)

        print(f"[INFO] Graphs construits: {len(data_list)}, pages ignorées: {skipped}")
        return data_list

    def _node_dicts_to_tensor(self, node_dicts):
        N = len(node_dicts)
        F = self.num_tag_types + 3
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

        # normalisation simple
        for k in range(3):
            col = self.num_tag_types + k
            maxv = X[:, col].max()
            if maxv > 0:
                X[:, col] /= maxv

        return torch.from_numpy(X)

    def len(self):
        return len(self._data_list)

    def get(self, idx):
        return self._data_list[idx]


# =========================
# Modèle : GCN + global_x
# =========================

class DomGCNWithGlobal(nn.Module):
    def __init__(self, in_dim, hidden_dim, global_dim, num_classes, dropout=0.5):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.dropout = dropout

        self.lin = nn.Linear(hidden_dim + global_dim, num_classes)

    def forward(self, x, edge_index, batch, global_x):
        # GCN sur le graphe
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        x = self.conv2(x, edge_index)
        x = F.relu(x)

        # pooling global sur les noeuds
        x_graph = global_mean_pool(x, batch)  # (B, hidden_dim)

        # concat avec features globales (déjà (B, global_dim))
        h = torch.cat([x_graph, global_x], dim=-1)
        out = self.lin(h)
        return out


# =========================
# Training / Eval
# =========================

def resolve_paths(args):
    if args.dataset == "ki04":
        default_labels = Path("data/ki04/labels.csv")
        default_root = Path("data/ki04")
        default_struct = Path("outputs/ki04/features_struct.csv")
    elif args.dataset == "paga12":
        default_labels = Path("data/paga12/labels.csv")
        default_root = Path("data/paga12")
        default_struct = Path("outputs/paga12/features_struct.csv")
    else:
        raise SystemExit(f"Dataset inconnu: {args.dataset}")

    labels_path = Path(args.labels) if args.labels else default_labels
    root = Path(args.root) if args.root else default_root
    struct_path = Path(args.struct) if args.struct else default_struct
    return labels_path, root, struct_path


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0
    n_graphs = 0

    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()

        # batch.global_x est 1D (B * global_dim), on le reshape en (B, global_dim)
        global_x = batch.global_x.to(device)
        B = batch.num_graphs
        global_dim = global_x.numel() // B
        global_x = global_x.view(B, global_dim)

        out = model(batch.x, batch.edge_index, batch.batch, global_x)
        loss = F.cross_entropy(out, batch.y.view(-1))
        loss.backward()
        optimizer.step()

        total_loss += float(loss.item()) * batch.num_graphs
        n_graphs += batch.num_graphs

    return total_loss / max(n_graphs, 1)



def eval_model(model, loader, device):
    model.eval()
    all_true, all_pred = [], []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)

            global_x = batch.global_x.to(device)
            B = batch.num_graphs
            global_dim = global_x.numel() // B
            global_x = global_x.view(B, global_dim)

            out = model(batch.x, batch.edge_index, batch.batch, global_x)
            pred = out.argmax(dim=-1).cpu().numpy()
            y = batch.y.view(-1).cpu().numpy()
            all_true.extend(y)
            all_pred.extend(pred)

    acc = accuracy_score(all_true, all_pred)
    macro_f1 = f1_score(all_true, all_pred, average="macro")
    return acc, macro_f1



# =========================
# main
# =========================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["ki04", "paga12"], required=True)
    ap.add_argument("--labels", help="Chemin vers labels.csv (optionnel)")
    ap.add_argument("--root", help="Racine des HTML (optionnel)")
    ap.add_argument("--struct", help="features_struct.csv (optionnel)")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--hidden_dim", type=int, default=64)
    ap.add_argument("--max_nodes", type=int, default=500)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    labels_path, html_root, struct_path = resolve_paths(args)

    df = pd.read_csv(labels_path)
    if not {"genrename", "filepath"}.issubset(df.columns):
        raise SystemExit("labels.csv doit contenir genrename et filepath")

    label_names = sorted(df["genrename"].unique())
    label2id = {name: i for i, name in enumerate(label_names)}
    print(f"[INFO] Dataset: {args.dataset}, genres = {len(label_names)}")

    full_dataset = WebGenreDomStructDataset(
        labels_path=labels_path,
        html_root=html_root,
        struct_path=struct_path,
        label2id=label2id,
        max_nodes=args.max_nodes,
    )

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
    global_dim = full_dataset[0].global_x.size(0)
    num_classes = len(label_names)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = DomGCNWithGlobal(
        in_dim=in_dim,
        hidden_dim=args.hidden_dim,
        global_dim=global_dim,
        num_classes=num_classes,
        dropout=0.5,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    print(f"[INFO] in_dim={in_dim}, global_dim={global_dim}, hidden_dim={args.hidden_dim}, num_classes={num_classes}")
    print(f"[INFO] Train graphs={len(train_subset)}, Test graphs={len(test_subset)}")

    for epoch in range(1, args.epochs + 1):
        loss = train_one_epoch(model, train_loader, optimizer, device)
        acc, macro_f1 = eval_model(model, test_loader, device)
        print(f"[Epoch {epoch:02d}] loss={loss:.4f}, acc={acc:.3f}, f1_macro={macro_f1:.3f}")

    print("[DONE] Entraînement GNN DOM + struct terminé.")


if __name__ == "__main__":
    main()
