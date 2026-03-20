#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Shared HTML representation helpers for the classical baselines."""

from __future__ import annotations

import re
import warnings
from pathlib import Path
from urllib.parse import urlparse

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
from sklearn.model_selection import GroupShuffleSplit, train_test_split

try:
    import trafilatura
except ModuleNotFoundError:  # pragma: no cover - depends on the local environment
    trafilatura = None


warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)


def read_file_any_encoding(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return path.read_bytes().decode("latin-1", errors="ignore")


def make_html_soup(raw: str) -> BeautifulSoup:
    try:
        return BeautifulSoup(raw, "lxml")
    except Exception:
        return BeautifulSoup(raw, "html.parser")


def read_text_trafilatura(path: Path) -> str:
    raw = read_file_any_encoding(path)
    text = None if trafilatura is None else trafilatura.extract(raw, include_comments=False, include_links=False)
    if not text:
        text = re.sub(r"<[^>]+>", " ", raw)
    return re.sub(r"\s+", " ", text).strip()


def read_text_strip_tags(path: Path) -> str:
    raw = read_file_any_encoding(path)
    text = re.sub(r"<[^>]+>", " ", raw)
    return re.sub(r"\s+", " ", text).strip()


def read_text_no_js_css(path: Path) -> str:
    raw = read_file_any_encoding(path)
    soup = make_html_soup(raw)
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    text = soup.get_text(" ", strip=True)
    return re.sub(r"\s+", " ", text).strip()


def read_tag_sequence(path: Path) -> str:
    raw = read_file_any_encoding(path)
    soup = make_html_soup(raw)
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    return " ".join(element.name for element in soup.find_all(True))


def read_tag_struct_sequence(path: Path, max_nodes: int = 5000) -> str:
    raw = read_file_any_encoding(path)
    soup = make_html_soup(raw)
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    tokens = []
    for count, element in enumerate(soup.find_all(True), start=1):
        depth = 0
        parent = element.parent
        while parent is not None and getattr(parent, "name", None) is not None:
            depth += 1
            parent = parent.parent
            if depth >= 12:
                break

        depth_bucket = depth if depth < 10 else 10
        token_parts = [element.name, f"d{depth_bucket}"]

        if element.name == "a" and element.has_attr("href"):
            token_parts.append("href")
        if element.name == "img" and element.has_attr("src"):
            token_parts.append("src")
        if element.name == "form":
            token_parts.append("form")
        if element.name == "input":
            input_type = (element.get("type") or "").lower()
            if input_type in {"submit", "button", "search", "password", "email"}:
                token_parts.append(input_type)

        tokens.append(":".join(token_parts))
        if count >= max_nodes:
            break

    return " ".join(tokens)


def extract_representation(path: Path, mode: str) -> str:
    if mode == "trafilatura":
        return read_text_trafilatura(path)
    if mode == "html_text_only":
        return read_text_strip_tags(path)
    if mode == "html_text_no_js_css":
        return read_text_no_js_css(path)
    if mode == "tag_ngrams":
        return read_tag_sequence(path)
    if mode == "tag_struct_char":
        return read_tag_struct_sequence(path)
    raise ValueError(f"Mode de representation inconnu: {mode}")


def hostname_from_url(url: str) -> str:
    try:
        return (urlparse(str(url)).hostname or "").lower()
    except Exception:
        return ""


def split_indices(
    df,
    y,
    split: str = "random",
    test_size: float = 0.2,
    seed: int = 42,
    url_col: str = "url",
):
    """Return train/test indices using a stratified or domain-grouped split."""
    if split == "random":
        indices = list(range(len(df)))
        return train_test_split(indices, test_size=test_size, random_state=seed, stratify=y)

    if split == "domain":
        if url_col not in df.columns:
            raise ValueError(
                f"split=domain demande une colonne '{url_col}' dans labels.csv. "
                f"Colonnes disponibles: {list(df.columns)}"
            )
        groups = df[url_col].map(hostname_from_url).values
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        return next(splitter.split(df, y=y, groups=groups))

    raise ValueError("split doit etre 'random' ou 'domain'")
