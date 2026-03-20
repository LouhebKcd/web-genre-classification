#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Fill missing KI-04 URLs from HTML comments and normalize existing values."""

from __future__ import annotations

import argparse
import csv
import html
import re
from pathlib import Path


URL_LINE_RE = re.compile(r"URL\s*:\s*(\S+)", re.I)
VALID_URL_RE = re.compile(r"^(https?://|www\.)", re.I)


def clean_url(value: str) -> str:
    if not value:
        return ""

    cleaned = html.unescape(value.strip()).strip(' "\'\t<>')
    if cleaned.lower().startswith("www."):
        cleaned = "http://" + cleaned

    return cleaned if VALID_URL_RE.match(cleaned) else ""


def extract_url_from_html(html_path: Path) -> str:
    try:
        head = html_path.read_text(encoding="utf-8", errors="ignore")[:4096]
    except Exception:
        return ""

    for match in re.finditer(r"<!--(.*?)-->", head, re.S):
        nested = URL_LINE_RE.search(match.group(1))
        if nested:
            return clean_url(nested.group(1))

    fallback = URL_LINE_RE.search(head)
    return clean_url(fallback.group(1)) if fallback else ""


def load_rows(labels_in: Path) -> list[dict]:
    with labels_in.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def save_rows(labels_out: Path, rows: list[dict]) -> None:
    with labels_out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["urlid", "url", "genreid", "genrename", "filepath"],
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data/ki04", help="Racine du corpus KI-04")
    parser.add_argument("--labels-in", default=None, help="CSV source. Par défaut: <root>/labels.csv")
    parser.add_argument(
        "--labels-out",
        default=None,
        help="CSV cible. Par défaut: <root>/labels_with_url.csv",
    )
    parser.add_argument(
        "--html-dir",
        default=None,
        help="Base de résolution des fichiers HTML. Par défaut: <root>",
    )
    args = parser.parse_args()

    root = Path(args.root)
    labels_in = Path(args.labels_in) if args.labels_in else root / "labels.csv"
    labels_out = Path(args.labels_out) if args.labels_out else root / "labels_with_url.csv"
    html_dir = Path(args.html_dir) if args.html_dir else root

    rows = load_rows(labels_in)
    filled_before = sum(1 for row in rows if clean_url(row.get("url", "")))
    fixed = 0
    added = 0

    for row in rows:
        current = clean_url(row.get("url", ""))
        if not current:
            html_path = (html_dir / row["filepath"]).resolve()
            current = extract_url_from_html(html_path)
            if current:
                row["url"] = current
                added += 1
            else:
                row["url"] = ""
        elif current != row.get("url", ""):
            row["url"] = current
            fixed += 1

    save_rows(labels_out, rows)
    print(f"Avant : {filled_before} URLs valides")
    print(f"Nettoyees : {fixed} | Ajoutees depuis HTML : {added}")
    print(f"Ecrit -> {labels_out}")


if __name__ == "__main__":
    main()
