#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Shared DOM feature extraction helpers for KI-04 and PaGA-12."""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning


warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)


PRICE_RE = re.compile(r"(€|\bEUR\b|\d{1,3}(?:[.,]\d{3})*[.,]\d{2})", re.I)
DOWNLOAD_EXT_RE = re.compile(r"\.(pdf|zip|exe|mp3|mp4|apk)(?:\?|#|$)", re.I)
CART_RE = re.compile(r"(warenkorb|add\s*to\s*cart|panier|basket)", re.I)
FAQ_RE = re.compile(r"(faq|frage|antwort|questions?\s*fr[eé]quen|help)", re.I)
SEARCH_TOKEN_RE = re.compile(r"search", re.I)

EXT_PDF_RE = re.compile(r"\.pdf(?:\?|#|$)", re.I)
EXT_ZIP_RE = re.compile(r"\.(zip|rar|7z)(?:\?|#|$)", re.I)
EXT_AUDIO_RE = re.compile(r"\.(mp3|wav|ogg)(?:\?|#|$)", re.I)
EXT_VIDEO_RE = re.compile(r"\.(mp4|webm|avi|mkv)(?:\?|#|$)", re.I)
EXT_DOC_RE = re.compile(r"\.(docx?|pptx?|xlsx?)(?:\?|#|$)", re.I)
EXT_IMG_RE = re.compile(r"\.(jpe?g|png|gif|webp)(?:\?|#|$)", re.I)

DATE_WORD_RE = re.compile(r"(20\d{2}|19\d{2}|heute|gestern|aktualisiert|stand\s*:)", re.I)
COMMENTS_WORD_RE = re.compile(r"(kommentar|kommentare|comments|antworten)", re.I)
INTERVIEW_WORD_RE = re.compile(r"\bInterview\b", re.I)
GALLERY_WORD_RE = re.compile(r"(gallery|galerie|slideshow|lightbox|carousel)", re.I)

ORG_WORD_RE = re.compile(
    r"(company|unternehmen|firma|inc\.|ltd\.|gmbh|ag|university|department|press|kontakt|impressum|about\s+us|team)",
    re.I,
)
ADDRESS_RE = re.compile(
    r"\b\d{1,5}\s+[A-Za-zÀ-ÖØ-öø-ÿ'’-]{3,}\s+(street|straße|strasse|road|rd\.|avenue|ave\.|boulevard|blvd\.|weg|allee)\b",
    re.I,
)
PHONE_RE = re.compile(r"\+?\d[\d\-\s()]{6,}")
FREEMAIL_RE = re.compile(r"@[a-z0-9.-]*(gmail|yahoo|hotmail|wanadoo|free|orange)\.[a-z]{2,}", re.I)
DOWNLOAD_WORD_RE = re.compile(r"(download|mirror|setup|installer|version|release|tar\.gz|source\s*code)", re.I)
INDEX_OF_RE = re.compile(r"\bindex of\s*/", re.I)
FTP_RE = re.compile(r"^ftp://", re.I)
ML_HEADER_RE = re.compile(r"\b(From:|Subject:|Date:|Message-ID:)\b")
REPLY_WORD_RE = re.compile(r"\b(reply|antwort|thread|post)\b", re.I)
QA_LINE_RE = re.compile(r"^\s*(Q:|A:|Frage:|Antwort:)\b", re.I | re.M)

DOMAIN_RE = re.compile(r"^(?:https?://)?([^/]+)", re.I)
QPARAM_RE = re.compile(r"[?&]q=", re.I)
URL_FLAGS = {
    "forum": re.compile(r"forum|thread", re.I),
    "blog": re.compile(r"\bblog\b", re.I),
    "news": re.compile(r"\bnews\b|artikel", re.I),
    "shop": re.compile(r"shop|produkt|product", re.I),
    "download": re.compile(r"download", re.I),
    "faq": re.compile(r"\bf(aq|aqs)\b|frage|antwort", re.I),
    "lexikon": re.compile(r"lexikon|wiki", re.I),
    "sitemap": re.compile(r"sitemap|site-?map", re.I),
}


def read_file_any_encoding(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return path.read_bytes().decode("latin-1", errors="ignore")


def make_soup(raw: str) -> BeautifulSoup:
    head = raw.lstrip()[:200].lower()
    looks_xml = head.startswith("<?xml") or head.startswith("<rss") or head.startswith("<feed")
    if looks_xml:
        return BeautifulSoup(raw, features="xml")

    try:
        return BeautifulSoup(raw, "lxml")
    except Exception:
        return BeautifulSoup(raw, "html.parser")


def visible_text_from_raw(raw: str) -> str:
    soup = make_soup(raw)
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    return soup.get_text(" ", strip=True)


def chars_in_links(soup: BeautifulSoup) -> int:
    return sum(len(anchor.get_text(" ", strip=True)) for anchor in soup.find_all("a"))


def has_search_form(soup: BeautifulSoup) -> int:
    for form in soup.find_all("form"):
        method = (form.get("method") or "").lower()
        action = form.get("action") or ""
        form_id = form.get("id") or ""
        if method in {"", "get"} and (
            SEARCH_TOKEN_RE.search(action) or SEARCH_TOKEN_RE.search(form_id)
        ):
            return 1

        for field in form.find_all(["input", "textarea"]):
            name = (field.get("name") or "").lower()
            if name in {"q", "query", "suche", "recherche"}:
                return 1

    return 0


def page_domain_from_url(url: str | None) -> str | None:
    if not url:
        return None

    match = DOMAIN_RE.match(url)
    if not match:
        return None

    return (match.group(1) or "").lower() or None


def count_external_links(soup: BeautifulSoup, page_url: str | None) -> int:
    page_domain = page_domain_from_url(page_url)
    count = 0

    for anchor in soup.find_all("a"):
        href = anchor.get("href") or ""
        if page_domain and href.startswith("http"):
            match = DOMAIN_RE.match(href)
            if match and (match.group(1) or "").lower() != page_domain:
                count += 1
        elif not page_domain and (href.startswith("http://") or href.startswith("https://")):
            count += 1

    return count


def extract_structural_features(
    html_path: Path,
    url: str | None = None,
    include_url_features: bool = False,
    include_extended_features: bool = False,
) -> dict:
    raw = read_file_any_encoding(html_path)
    soup = make_soup(raw)
    txt = visible_text_from_raw(raw)

    n_text_chars = len(txt)
    n_chars_total = len(raw)
    n_a = len(soup.find_all("a"))
    n_p = len(soup.find_all("p"))
    n_img = len(soup.find_all("img"))
    n_li = len(soup.find_all("li"))
    n_ul = len(soup.find_all("ul"))
    n_ol = len(soup.find_all("ol"))
    n_tbl = len(soup.find_all("table"))
    n_ifr = len(soup.find_all("iframe"))
    n_scr = len(soup.find_all("script"))
    n_sty = len(soup.find_all("style"))
    n_frm = len(soup.find_all("form"))
    n_inp = len(soup.find_all("input"))
    n_btn = len(soup.find_all("button"))
    n_h = [len(soup.find_all(f"h{i}")) for i in range(1, 7)]
    li_per_ul = (n_li / max(1, n_ul)) if n_ul else 0

    link_density = chars_in_links(soup) / max(1, n_text_chars)
    anchor_per_p = n_a / max(1, n_p)
    media_ratio = n_img / max(1, n_p)
    form_input_ratio = n_inp / max(1, n_text_chars)
    header_ratio = sum(n_h) / max(1, n_p)

    n_pdf = 0
    n_zipc = 0
    n_aud = 0
    n_vid = 0
    n_docx = 0
    n_img_links = 0
    n_ftp_links = 0

    for anchor in soup.find_all("a"):
        href = anchor.get("href") or ""
        if EXT_PDF_RE.search(href):
            n_pdf += 1
        if EXT_ZIP_RE.search(href):
            n_zipc += 1
        if EXT_AUDIO_RE.search(href):
            n_aud += 1
        if EXT_VIDEO_RE.search(href):
            n_vid += 1
        if EXT_DOC_RE.search(href):
            n_docx += 1
        if EXT_IMG_RE.search(href):
            n_img_links += 1
        if FTP_RE.search(href):
            n_ftp_links += 1

    ext_link_ratio = count_external_links(soup, page_url=url) / max(1, n_a)

    feats = {
        "n_chars_total": n_chars_total,
        "n_text_chars": n_text_chars,
        "n_a": n_a,
        "n_p": n_p,
        "n_img": n_img,
        "n_li": n_li,
        "n_ul": n_ul,
        "n_ol": n_ol,
        "li_per_ul": li_per_ul,
        "n_table": n_tbl,
        "n_iframe": n_ifr,
        "n_script": n_scr,
        "n_style": n_sty,
        "n_form": n_frm,
        "n_input": n_inp,
        "n_button": n_btn,
        "n_h1": n_h[0],
        "n_h2": n_h[1],
        "n_h3": n_h[2],
        "n_h4": n_h[3],
        "n_h5": n_h[4],
        "n_h6": n_h[5],
        "link_density": link_density,
        "anchor_per_p": anchor_per_p,
        "media_ratio": media_ratio,
        "form_input_ratio": form_input_ratio,
        "header_ratio": header_ratio,
        "has_price": int(bool(PRICE_RE.search(txt))),
        "has_download_ext": int(
            any(DOWNLOAD_EXT_RE.search(anchor.get("href") or "") for anchor in soup.find_all("a"))
        ),
        "has_cart_word": int(bool(CART_RE.search(txt))),
        "has_faq_word": int(bool(FAQ_RE.search(txt))),
        "has_search_form": has_search_form(soup),
        "n_pdf": n_pdf,
        "n_zip": n_zipc,
        "n_audio": n_aud,
        "n_video": n_vid,
        "n_doc": n_docx,
        "n_video_tag": len(soup.find_all("video")),
        "n_audio_tag": len(soup.find_all("audio")),
        "n_embed": len(soup.find_all("embed")),
        "n_object": len(soup.find_all("object")),
        "ext_link_ratio": ext_link_ratio,
        "has_date_word": int(bool(DATE_WORD_RE.search(txt))),
        "is_short_text": int(n_text_chars < 2000),
        "has_comments_word": int(bool(COMMENTS_WORD_RE.search(txt))),
        "has_interview_word": int(bool(INTERVIEW_WORD_RE.search(txt))),
        "has_dl_tag": int(bool(soup.find("dl"))),
    }

    if include_extended_features:
        feats.update(
            {
                "n_img_links": n_img_links,
                "has_gallery_word": int(bool(GALLERY_WORD_RE.search(txt))),
                "figure_count": len(soup.find_all("figure")),
                "has_org_word": int(bool(ORG_WORD_RE.search(txt))),
                "has_address_like": int(bool(ADDRESS_RE.search(txt))),
                "has_phone_like": int(bool(PHONE_RE.search(txt))),
                "has_freemail": int(bool(FREEMAIL_RE.search(raw))),
                "n_ftp_links": n_ftp_links,
                "has_index_of": int(bool(INDEX_OF_RE.search(txt))),
                "has_download_word": int(bool(DOWNLOAD_WORD_RE.search(txt))),
                "ml_headers_count": len(ML_HEADER_RE.findall(txt)),
                "has_reply_word": int(bool(REPLY_WORD_RE.search(txt))),
                "qa_markers": len(QA_LINE_RE.findall(txt)),
            }
        )

    if include_url_features:
        normalized_url = url or ""
        feats["url_has_qparam"] = int(bool(QPARAM_RE.search(normalized_url)))
        feats["url_n_segments"] = normalized_url.count("/")
        for name, pattern in URL_FLAGS.items():
            feats[f"url_has_{name}"] = int(bool(pattern.search(normalized_url)))

    return feats


def resolve_html_path(base_dir: Path, filepath: str) -> Path:
    path = Path(filepath)
    return path if path.is_absolute() else (base_dir / path)


def build_feature_table(
    labels_path: Path,
    out_path: Path,
    include_url_features: bool = False,
    include_extended_features: bool = False,
    base_dir: Path | None = None,
    url_col: str = "url",
) -> pd.DataFrame:
    labels_df = pd.read_csv(labels_path)
    base_dir = base_dir or labels_path.parent.resolve()

    rows = []
    for _, row in labels_df.iterrows():
        html_path = resolve_html_path(base_dir, str(row["filepath"]))
        if not html_path.exists():
            raise FileNotFoundError(f"HTML introuvable: {html_path}")

        features = extract_structural_features(
            html_path=html_path,
            url=(row.get(url_col) if include_url_features else None),
            include_url_features=include_url_features,
            include_extended_features=include_extended_features,
        )

        for column in ("urlid", "genrename", "filepath"):
            if column in row.index:
                features[column] = row[column]

        rows.append(features)

    table = pd.DataFrame(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_path, index=False)
    return table
