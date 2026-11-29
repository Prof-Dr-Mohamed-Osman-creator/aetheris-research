"""FRED (Federal Reserve Bank of St. Louis — 800,000+ US and international series) and Our World in Data (CO₂,
greenhouse gases, energy — curated from the Global Carbon Project, Energy Institute, EIA, Ember and others) in the
Data Hub's tidy layout."""
from __future__ import annotations

import io
import os

import pandas as pd

from data.engines import fred as _fred
from data.hub import core

# ---------------------------------------------------------------------------------------------- FRED
FRED_NAME = ("FRED — 800,000+ US & international series (St. Louis Fed)", "FRED — أكثر من 800 ألف سلسلة أمريكية ودولية")
FRED_KEY = "FRED_API_KEY (optional, only for searching; downloads need no key)"


def _fred_key():
    k = os.environ.get("FRED_API_KEY")
    if not k:
        try:
            import streamlit as st
            k = st.session_state.get("fred_key") or st.secrets.get("FRED_API_KEY")
        except Exception:  # noqa: BLE001
            k = None
    return k


def fred_search(q: str, limit: int = 100) -> pd.DataFrame:
    key = _fred_key()
    if not key:
        hits = [(k, v) for k, v in _fred.SERIES.items() if all(w in (k + " " + str(v)).lower() for w in q.lower().split())] if hasattr(_fred, "SERIES") else []
        return pd.DataFrame({"source": "fred", "id": [k for k, _ in hits], "name": [v[0] if isinstance(v, tuple) else str(v) for _, v in hits],
                             "dataset": "FRED (curated list; add a free key to search all series)", "freq": "", "unit": "", "note": "", "dataset_id": ""})
    js = core.http_get("https://api.stlouisfed.org/fred/series/search", {"search_text": q, "api_key": key, "file_type": "json", "limit": limit})
    s = js.get("seriess", [])
    return pd.DataFrame({"source": "fred", "id": [x["id"] for x in s], "name": [x["title"] for x in s], "dataset": "FRED",
                         "freq": [x.get("frequency_short", "") for x in s], "unit": [x.get("units_short", "") for x in s],
                         "note": [f"{x.get('observation_start', '')} → {x.get('observation_end', '')}" for x in s], "dataset_id": ""})


def fred_fetch(series_ids, start=None, end=None) -> tuple[pd.DataFrame, core.Fetch]:
    series_ids = [series_ids] if isinstance(series_ids, str) else list(series_ids)
    out = []
    for sid in series_ids:
        d = _fred.fetch_series(sid, str(start) if start else None, str(end) if end else None)
        d = d.rename(columns={d.columns[0]: "period", d.columns[-1]: "value"}) if "value" not in d else d
        dcol = next(c for c in d.columns if "date" in c.lower() or c == "period")
        vcol = [c for c in d.columns if c != dcol][-1]
        out.append(pd.DataFrame({"source": "FRED", "dataset": "FRED", "series_id": sid, "indicator": sid, "unit": "", "country": "",
                                 "country_name": "", "period": pd.to_datetime(d[dcol]).dt.strftime("%Y-%m-%d"), "value": d[vcol]}))
    df = core.tidy(pd.concat(out, ignore_index=True)) if out else core.tidy([])
    # infer frequency from spacing
    for sid, g in df.groupby("series_id"):
        gap = g["date"].diff().dt.days.median()
        fq = "D" if gap <= 3 else "W" if gap <= 8 else "M" if gap <= 31 else "Q" if gap <= 92 else "A"
        df.loc[g.index, "freq"] = fq
    cite = core.apa("Federal Reserve Bank of St. Louis", pd.Timestamp.today().year, "FRED, Federal Reserve Economic Data: " + ", ".join(series_ids),
                    "https://fred.stlouisfed.org")
    return df, core.Fetch("fred", "FRED", {"series_ids": series_ids, "start": start, "end": end}, cite, url="https://fred.stlouisfed.org")


# ---------------------------------------------------------------------------------------------- Our World in Data
OWID = {"co2": ("https://raw.githubusercontent.com/owid/co2-data/master/owid-co2-data.csv",
                "https://raw.githubusercontent.com/owid/co2-data/master/owid-co2-codebook.csv", "CO₂ and greenhouse gas emissions"),
        "energy": ("https://raw.githubusercontent.com/owid/energy-data/master/owid-energy-data.csv",
                   "https://raw.githubusercontent.com/owid/energy-data/master/owid-energy-codebook.csv", "Energy")}
OWID_NAME = ("Our World in Data — CO₂, greenhouse gases & energy (GCP, Energy Institute, EIA, Ember)", "عالمنا في بيانات — ثاني أكسيد الكربون وغازات الدفيئة والطاقة")
_OWID_CACHE: dict = {}


def owid_table(which: str) -> pd.DataFrame:
    if which not in _OWID_CACHE:
        _OWID_CACHE[which] = pd.read_csv(io.StringIO(core.http_get(OWID[which][0], expect="text", timeout=180)))
    return _OWID_CACHE[which]


def owid_codebook(which: str) -> pd.DataFrame:
    return pd.read_csv(io.StringIO(core.disk_cache(f"owid_cb_{which}", lambda: core.http_get(OWID[which][1], expect="text"))))


def owid_search(q: str, limit: int = 200) -> pd.DataFrame:
    rows = []
    for w in OWID:
        try:
            cb = owid_codebook(w)
        except Exception:  # noqa: BLE001
            continue
        hay = (cb["column"].astype(str) + " " + cb["description"].astype(str)).str.lower()
        m = pd.Series(True, index=cb.index)
        for t in q.lower().split():
            m &= hay.str.contains(t, regex=False)
        for _, r in cb[m].head(limit).iterrows():
            rows.append({"source": "owid", "id": f"{w}:{r['column']}", "name": str(r["description"])[:160], "dataset": OWID[w][2], "freq": "A",
                         "unit": str(r.get("unit", "")), "note": str(r.get("source", ""))[:200], "dataset_id": w})
    return pd.DataFrame(rows)


def owid_fetch(variables, countries=(), start=None, end=None) -> tuple[pd.DataFrame, core.Fetch]:
    """variables: 'co2:co2_per_capita', 'energy:renewables_share_energy', …"""
    variables = [variables] if isinstance(variables, str) else list(variables)
    out, sources = [], set()
    for v in variables:
        w, col = v.split(":", 1)
        t = owid_table(w)
        cb = owid_codebook(w).set_index("column")
        d = t[["country", "year", "iso_code", col]].dropna(subset=[col])
        if countries:
            d = d[d["iso_code"].isin(countries)]
        if start:
            d = d[d["year"] >= int(start)]
        if end:
            d = d[d["year"] <= int(end)]
        desc = str(cb.loc[col, "description"]) if col in cb.index else col
        sources.add(str(cb.loc[col, "source"])[:200] if col in cb.index and "source" in cb.columns else "")
        out.append(pd.DataFrame({"source": "Our World in Data", "dataset": OWID[w][2], "series_id": col, "indicator": desc[:120], "unit": str(cb.loc[col, "unit"]) if col in cb.index and "unit" in cb.columns else "",
                                 "country": d["iso_code"].fillna("").where(d["iso_code"].fillna("").str.len() == 3, ""), "country_name": d["country"],
                                 "period": d["year"].astype(int).astype(str), "value": d[col]}))
    df = core.tidy(pd.concat(out, ignore_index=True)) if out else core.tidy([])
    cite = core.apa("Our World in Data", pd.Timestamp.today().year, "CO₂ and greenhouse gas emissions / Energy data (" + "; ".join(sorted(s for s in sources if s))[:300] + ")",
                    "https://github.com/owid/co2-data", publisher="Global Change Data Lab")
    return df, core.Fetch("owid", "OWID", {"variables": variables, "countries": list(countries), "start": start, "end": end}, cite, url="https://ourworldindata.org")


def probe_fred() -> str:
    df, _ = fred_fetch(["GDP"], "2015-01-01", "2016-12-31")
    return f"{len(df)} observations (US GDP)"


def probe_owid() -> str:
    df, _ = owid_fetch(["co2:co2_per_capita"], ["EGY", "DEU"], 2015, 2020)
    return f"{len(df)} observations (CO₂ per capita)"
