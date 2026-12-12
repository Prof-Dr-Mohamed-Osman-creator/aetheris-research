"""Bulletin extractor (v2.5): pull the indicators a researcher asks for out of several statistical bulletins (PDF, Excel,
CSV) into one panel, with the source of every value.

Two ways:

* **With the AI assistant** (any provider the researcher set up): the bulletins are cut into numbered passages (each table
  of each file, and the text of each PDF page); the passages that share most words with the request are sent with the
  request; the model returns each value with the passage it came from. Nothing it returns is trusted as is: a value is
  kept only if that number is printed in the passage it cites, otherwise it is listed as "not found in the source".
  What the model could not find is listed too. Values are never filled in.
* **By words, without AI**: every table is read by the official-table importer and the rows whose indicator, country or
  region contain the words are kept. Exact and fully traceable, but it only sees tables, not sentences.

Either way the result is a long table (indicator, place, period, value, unit, source) that the researcher reviews
before it is saved or merged into the Data Basket.
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from data import importer as I
from data.hub import countries as C

MAX_FILES = 12
BUDGET = 60_000                 # characters of passages sent to the model in one request
_TABLE_ROWS = 120               # rows of one table kept in its passage
_PAGE_CHARS = 3_500
_NUM = re.compile(r"\(?-?\d[\d٬,.]*\d\)?%?|\(?-?\d\)?%?")


# ====================================================================================== reading
def load(files) -> list[dict]:
    """files: [(name, bytes)] → [{name, tables {label: raw df}, pages [text], scanned, error}]."""
    docs = []
    for name, raw in list(files)[:MAX_FILES]:
        d = {"name": name, "tables": {}, "pages": [], "scanned": False, "error": ""}
        try:
            if name.lower().endswith(".pdf"):
                from data.pdf_reader import read_pdf
                r = read_pdf(raw)
                d.update(tables=r["tables"], pages=r["pages"], scanned=r["scanned"])
            else:
                d["tables"] = I.read_tables(raw, name)
        except ValueError as e:
            d["error"] = str(e)
        docs.append(d)
    return docs


def _table_text(df: pd.DataFrame) -> str:
    rows = []
    for i, r in df.head(_TABLE_ROWS).iterrows():
        cells = [I.clean_text(c) for c in r.tolist()]
        if any(cells):
            rows.append(f"r{i + 1}\t" + "\t".join(cells))
    return "\n".join(rows)


def passages(docs) -> list[dict]:
    """Numbered passages: every table, and the text of every PDF page (long pages split)."""
    out = []
    for d in docs:
        for label, df in d["tables"].items():
            out.append({"id": f"P{len(out) + 1}", "file": d["name"], "where": label, "kind": "table", "text": _table_text(df)})
        for p, txt in enumerate(d["pages"], start=1):
            txt = txt.strip()
            for k in range(0, len(txt), _PAGE_CHARS):
                part = txt[k:k + _PAGE_CHARS]
                if _NUM.search(part):
                    out.append({"id": f"P{len(out) + 1}", "file": d["name"], "where": f"page {p}", "kind": "text", "text": part})
    return out


def _norm(s: str) -> str:
    s = I.clean_text(s).lower()
    s = re.sub(r"[ً-ٟـ]", "", s)
    s = s.translate(str.maketrans("أإآٱةىؤئ", "اااايهوي"))
    return s


def _words(s: str) -> set:
    ws = set()
    for w in re.findall(r"[a-z؀-ۿ]{3,}|\d{4}", _norm(s)):
        ws.add(w[2:] if w.startswith("ال") and len(w) > 4 else w)
    return ws


def rank(ps: list[dict], request: str, budget: int = BUDGET) -> list[dict]:
    """The passages that share most words with the request, up to the budget (in the files' order)."""
    want = _words(request)
    scored = []
    for i, p in enumerate(ps):
        have = _words(p["text"] + " " + p["where"])
        scored.append((len(want & have), i))
    if any(sc for sc, _ in scored):              # passages sharing no word (not even a year) with the request are left out
        scored = [t for t in scored if t[0]]
    keep, used = [], 0
    for score, i in sorted(scored, key=lambda t: (-t[0], t[1])):
        n = len(ps[i]["text"]) + 40
        if used + n > budget:
            continue
        keep.append(i)
        used += n
    return [ps[i] for i in sorted(keep)]


# ====================================================================================== the model
SYSTEM = ("You extract statistics from official bulletins for a researcher. Use ONLY the numbered passages given. Never "
          "estimate, compute, convert or complete a value: copy each number exactly as printed. Every value must carry the id "
          "of the passage it was printed in and a short exact excerpt around it. When a requested value is not printed in the "
          "passages, put it under \"missing\". Reply with JSON only, no prose, in this form:\n"
          '{"items": [{"indicator": "", "place": "", "period": "", "value": "", "unit": "", "source": "P3", "evidence": ""}], '
          '"missing": [{"indicator": "", "place": "", "period": "", "reason": ""}]}\n'
          "Write place names and indicator names as the bulletin writes them. A period is a year (2021), a fiscal year "
          "(2020/2021), a quarter (2021 Q1) or a month (2021-03).")


def build_prompt(request: str, ps: list[dict]) -> str:
    body = "\n\n".join(f"[{p['id']}] {p['file']} · {p['where']}\n{p['text']}" for p in ps)
    return f"REQUEST:\n{request.strip()}\n\nPASSAGES:\n{body}"


def parse_reply(text: str) -> dict:
    """The JSON of the reply, tolerating code fences and text around it."""
    t = (text or "").strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", t, re.S)
    if m:
        t = m.group(1)
    else:
        a, b = t.find("{"), t.rfind("}")
        t = t[a:b + 1] if a >= 0 and b > a else ""
    try:
        js = json.loads(t)
    except (json.JSONDecodeError, ValueError):
        raise ValueError("The assistant's reply was not the expected list of values; try again or use the extraction by words.")
    items = js.get("items") if isinstance(js, dict) else None
    missing = js.get("missing") if isinstance(js, dict) else None
    return {"items": [i for i in (items or []) if isinstance(i, dict)], "missing": [m for m in (missing or []) if isinstance(m, dict)]}


def _numbers(text: str) -> list[float]:
    out = []
    for tok in _NUM.findall(I.clean_text(text)):
        x = I.to_number(tok.strip())
        if not np.isnan(x):
            out.append(x)
    return out


def _same(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))


def verify(items: list[dict], ps: list[dict]) -> list[dict]:
    """Keep the model's values only where the cited passage prints that number."""
    by_id = {p["id"]: p for p in ps}
    rows = []
    for it in items:
        raw_val = I.clean_text(it.get("value", ""))
        x = I.to_number(raw_val)
        src = by_id.get(str(it.get("source", "")).strip().strip("[]"))
        ok = bool(src) and not np.isnan(x) and any(_same(x, y) for y in _numbers(src["text"]))
        rows.append({"indicator": I.clean_text(it.get("indicator", "")), "place": I.clean_text(it.get("place", "")),
                     "period": I.clean_text(it.get("period", "")), "value": x, "value_as_printed": raw_val,
                     "unit": I.clean_text(it.get("unit", "")),
                     "source_note": f"{src['file']} · {src['where']}" if src else "",
                     "evidence": I.clean_text(it.get("evidence", ""))[:200],
                     "status": "verified" if ok else "not found in the source"})
    return rows


def extract_ai(docs, request: str, llm) -> dict:
    ps = passages(docs)
    if not ps:
        raise ValueError("No readable text or tables in these files.")
    sent = rank(ps, request)
    reply = llm.complete(SYSTEM, [{"role": "user", "content": build_prompt(request, sent)}], max_tokens=4000, temperature=0.0)
    js = parse_reply(reply)
    rows = verify(js["items"], ps)
    return {"rows": rows, "missing": js["missing"], "passages_sent": len(sent), "passages": len(ps)}


# ====================================================================================== without the model
def extract_words(docs, words: str, places=(), start=None, end=None) -> dict:
    """Rows of every table whose indicator, country or region contain all the words (one group per line or comma)."""
    groups = [g for g in (re.split(r"[\n,،;]+", words or "")) if g.strip()]
    if not groups:
        raise ValueError("Enter at least one indicator word.")
    want_places = {_norm(p) for p in places if p}
    want_iso = {C.to_iso3(p) for p in places if C.to_iso3(p)}
    rows, skipped = [], []
    for d in docs:
        for label, raw in d["tables"].items():
            try:
                long, _ = I.build(raw, I.analyse(raw))
            except Exception as e:  # noqa: BLE001 - a table the importer cannot lay out
                skipped.append(f"{d['name']} · {label}: {type(e).__name__}")
                continue
            if long.empty:
                continue
            hay = (long["indicator"].map(str) + " " + long["region"].map(str) + " " + long["country_name"].map(str)).map(_words)
            keep = np.zeros(len(long), bool)
            for g in groups:
                gw = _words(g)
                keep |= np.array([gw <= h for h in hay]) if gw else False
            sub = long[keep]
            if want_places or want_iso:
                pl = (sub["region"].map(str) + "|" + sub["country_name"].map(str)).map(_norm)
                sub = sub[sub["country"].isin(want_iso) | pl.map(lambda s: any(w and w in s for w in want_places))]
            if start:
                sub = sub[sub["year"] >= int(start)]
            if end:
                sub = sub[sub["year"] <= int(end)]
            for _, r in sub.iterrows():
                rows.append({"indicator": r["indicator"], "place": r["region"] or r["country_name"] or r["country"], "period": r["period"],
                             "value": r["value"], "value_as_printed": "", "unit": r["unit"], "source_note": f"{d['name']} · {label}",
                             "evidence": "", "status": "verified"})
    return {"rows": rows, "missing": [], "skipped": skipped}


# ====================================================================================== to a panel
def _period(v):
    t = I.clean_text(v)
    m = re.fullmatch(r"(\d{4})[-/.](\d{1,2})", t)
    if m and 1 <= int(m.group(2)) <= 12:
        y, mo = int(m.group(1)), int(m.group(2))
        return {"label": f"{y}-{mo:02d}", "year": y, "freq": "M", "date": pd.Timestamp(y, mo, 1), "provisional": False}
    return I.parse_period(t)


def to_long(rows: list[dict], only_verified: bool = True) -> pd.DataFrame:
    """The importer's long layout (country, region, indicator, unit, period, year, freq, date, value, provisional) + source."""
    out = []
    for r in rows:
        if only_verified and r.get("status") != "verified":
            continue
        if r.get("value") is None or (isinstance(r["value"], float) and np.isnan(r["value"])):
            continue
        p = _period(r.get("period", ""))
        if not p:
            continue
        place = r.get("place", "")
        iso = C.to_iso3(place) if place else ""
        out.append({"country": iso, "country_name": C.name(iso) if iso else "", "region": "" if iso else place,
                    "indicator": r.get("indicator") or "value", "unit": r.get("unit", ""), "period": p["label"], "year": p["year"],
                    "freq": p["freq"], "date": p["date"], "value": float(r["value"]), "provisional": bool(p.get("provisional")),
                    "source_note": r.get("source_note", "")})
    cols = ["country", "country_name", "region", "indicator", "unit", "period", "year", "freq", "date", "value", "provisional", "source_note"]
    df = pd.DataFrame(out, columns=cols)
    return df.drop_duplicates(subset=["country", "region", "indicator", "unit", "period"], keep="first").reset_index(drop=True)


def sources_table(long: pd.DataFrame) -> pd.DataFrame:
    """One row per value with where it was printed: kept with the dataset so each value can be traced."""
    if long.empty:
        return long
    return long[["indicator", "country", "region", "period", "value", "source_note"]].copy()
