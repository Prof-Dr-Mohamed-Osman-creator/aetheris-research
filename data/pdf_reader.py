"""PDF tables and text for the official-table importer and the bulletin extractor (v2.5).

Statistical bulletins are mostly published as PDF. A PDF made from a spreadsheet or a word processor keeps its text, and
its tables can be read back cell by cell (pdfplumber: ruled tables first, then tables aligned on text). A scanned PDF is
a picture of a page and has no text: it is reported as such, because reading it needs OCR.

Arabic in PDFs: many PDF writers store Arabic in visual order (the letters of each word left to right as drawn) and in
"presentation forms" (one code for each shape of a letter). Both are undone here: NFKC folds the shapes back to letters,
and a cell whose words look reversed (the article «ال» at the end of words, «ة» at the start) is turned round, keeping
numbers and Latin runs as they are.
"""
from __future__ import annotations

import io
import re
import unicodedata

import numpy as np
import pandas as pd

MAX_PAGES = 300
_AR = re.compile(r"[؀-ۿ]")
_RUN = re.compile(r"[؀-ۿ\sً-ٟ]+|[^؀-ۿ\s]+|\s+")


def _lib():
    try:
        import pdfplumber
    except ImportError as e:  # pragma: no cover - the library is in requirements.txt
        raise ValueError("Reading PDF needs the pdfplumber library on the server; save the table as Excel meanwhile.") from e
    return pdfplumber


def _looks_reversed(text: str) -> bool:
    words = [w for w in re.findall(r"[؀-ۿ]+", text) if len(w) >= 3]
    if not words:
        return False
    fwd = sum(w.startswith("ال") for w in words) + sum(w.endswith(("ة", "ات", "ين", "ون")) for w in words)
    rev = sum(w.endswith("لا") for w in words) + sum(w.startswith(("ة", "تا", "ني", "نو")) for w in words)
    return rev > fwd


def _turn(text: str) -> str:
    """Reverse a visual-order line: the order of runs and the letters of Arabic runs; numbers and Latin stay as written."""
    runs = _RUN.findall(text)
    out = [r[::-1] if _AR.search(r) else r for r in reversed(runs)]
    return re.sub(r"\s+", " ", "".join(out)).strip()


def fix_arabic(text, reverse: bool | None = None) -> str:
    """NFKC (presentation forms → letters) and, when the words look reversed (or `reverse` says so), logical order."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    s = unicodedata.normalize("NFKC", str(text)).replace("‏", "").replace("‎", "")
    if not _AR.search(s):
        return s.strip()
    if reverse is None:
        reverse = _looks_reversed(s)
    return _turn(s) if reverse else re.sub(r"\s+", " ", s).strip()


def _doc_reversed(cells: list[str]) -> bool:
    """One decision for the whole document (single cells are too short to judge alone)."""
    return _looks_reversed(" ".join(c for c in cells if c))


def _is_num(c) -> bool:
    return bool(c) and bool(re.fullmatch(r"[\s\d.,()%\-–*]+", str(c).translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))))


def _rtl_table(rows: list[list]) -> bool:
    """Arabic labels in the last column and numbers in the first: the table is laid out right to left."""
    body = [r for r in rows if any(r)]
    if len(body) < 2 or len(body[0]) < 2:
        return False
    first = [r[0] for r in body if r[0]]
    last = [r[-1] for r in body if r[-1]]
    ar_last = sum(bool(_AR.search(str(c))) for c in last)
    ar_first = sum(bool(_AR.search(str(c))) for c in first)
    num_first = sum(_is_num(c) for c in first)
    return ar_last > ar_first and ar_last >= len(body) / 2 and num_first >= len(first) / 2


def _above(page, bbox, gap: float = 70.0) -> list[str]:
    """The (at most three) lines of text printed just above a table."""
    top = bbox[1]
    if top <= 2:
        return []
    try:
        txt = page.crop((0, max(0.0, top - gap), page.width, max(0.0, top - 0.5))).extract_text() or ""
    except Exception:  # noqa: BLE001 - a crop outside the page
        return []
    return [ln.strip() for ln in txt.splitlines() if ln.strip()][-3:]


def _open(raw: bytes):
    pdfplumber = _lib()
    try:
        return pdfplumber.open(io.BytesIO(raw))
    except Exception as e:  # noqa: BLE001 - damaged, encrypted
        raise ValueError(f"The PDF could not be opened ({type(e).__name__}); if it is password-protected, save an unprotected copy.") from e


def read_pdf(raw: bytes) -> dict:
    """{"tables": {"p3 · t1": DataFrame}, "pages": [text of each page], "scanned": bool, "n_pages": int}."""
    tables, pages, cells = {}, [], []
    with _open(raw) as pdf:
        n = len(pdf.pages)
        raw_tables = []
        for i, page in enumerate(pdf.pages[:MAX_PAGES], start=1):
            txt = page.extract_text() or ""
            pages.append(txt)
            found = [(tb.bbox, tb.extract()) for tb in (page.find_tables() or [])]
            if not found:
                loose = page.find_tables({"vertical_strategy": "text", "horizontal_strategy": "text"}) or []
                found = [(tb.bbox, tb.extract()) for tb in loose]
                found = [(b, t) for b, t in found if len(t) >= 3 and max((len(r) for r in t), default=0) >= 2]
            for k, (bbox, t) in enumerate(found, start=1):
                above = _above(page, bbox)
                if above:                          # the title and unit printed just above the table
                    t = [[line] for line in above] + t
                raw_tables.append((f"p{i} · t{k}", t))
                cells += [str(c) for r in t for c in r if c]
    rev = _doc_reversed(cells + pages)
    for name, t in raw_tables:
        width = max(len(r) for r in t)
        rows = [[fix_arabic(c, rev) if c not in (None, "") else None for c in r] + [None] * (width - len(r)) for r in t]
        if _rtl_table(rows):                      # a right-to-left table read left to right: columns back in reading order
            rows = [r[::-1] for r in rows]
        df = pd.DataFrame(rows, dtype=object).replace(r"^\s*$", np.nan, regex=True).dropna(how="all").dropna(axis=1, how="all")
        if not df.empty:
            df = df.reset_index(drop=True)
            df.columns = range(df.shape[1])
            tables[name] = df
    pages = ["\n".join(fix_arabic(line, rev) for line in p.splitlines()) for p in pages]
    scanned = not any(p.strip() for p in pages)
    return {"tables": tables, "pages": pages, "scanned": scanned, "n_pages": n}


def pdf_tables(raw: bytes) -> dict[str, pd.DataFrame]:
    """The tables of a PDF, as the importer reads sheets."""
    r = read_pdf(raw)
    if r["scanned"]:
        raise ValueError("This PDF is a scanned image with no text layer: it needs OCR. Ask the publisher for the Excel file, or type the table.")
    if not r["tables"]:
        raise ValueError("No table was found in this PDF. Try the bulletin extractor, which also reads the text of the pages.")
    return r["tables"]
