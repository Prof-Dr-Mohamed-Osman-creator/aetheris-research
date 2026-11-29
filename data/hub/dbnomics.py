"""DBnomics — one open API over 80+ official providers and about a billion series: IMF (IFS, DOT, BOP, WEO, PCPS
commodity prices…), OECD, Eurostat, ECB, BIS, ILO, WTO, FAO-linked series, UNCTAD, the World Bank, the Fed, and many
national statistical offices and central banks (INSEE, Bundesbank, Bank of Japan, Statistics Canada, ABS, BCB, Banxico,
…), at daily, monthly, quarterly and annual frequencies. No key needed. https://db.nomics.world/docs/
"""
from __future__ import annotations

import json

import pandas as pd

from data.hub import core
from data.hub import countries as C

BASE = "https://api.db.nomics.world/v22"
NAME = ("DBnomics — 80+ providers (IMF, OECD, Eurostat, ECB, BIS, ILO, WTO, national offices)", "DBnomics — أكثر من 80 مصدراً (صندوق النقد، OECD، Eurostat، المركزي الأوروبي، BIS، العمل الدولية، التجارة العالمية، الأجهزة الوطنية)")
KEY = None
DOMAINS = ("economy", "trade", "finance", "prices", "labour", "agriculture", "energy")
FREQ = {"annual": "A", "quarterly": "Q", "monthly": "M", "daily": "D", "weekly": "W", "bi-annual": "S", "semi-annual": "S", "business": "B"}
_COUNTRY_DIMS = ("REF_AREA", "ref_area", "geo", "GEO", "COUNTRY", "country", "LOCATION", "weo-country", "Country", "REPORTER", "reporter",
                 "AREA", "area", "COUNTERPART_AREA")


def providers() -> pd.DataFrame:
    js = core.disk_cache("dbn_providers", lambda: core.http_get(f"{BASE}/providers"))
    return pd.DataFrame([{"code": d["code"], "name": d.get("name", ""), "region": d.get("region", ""), "website": d.get("website", "")}
                         for d in js["providers"]["docs"]])


def datasets(provider: str) -> pd.DataFrame:
    docs, offset = [], 0
    while True:                                   # the API serves at most 500 per page
        js = core.http_get(f"{BASE}/datasets/{provider}", {"limit": 500, "offset": offset})
        page = js.get("datasets", {}).get("docs", [])
        docs += page
        offset += len(page)
        if not page or offset >= js.get("datasets", {}).get("num_found", 0) or offset >= 5000:
            break
    return pd.DataFrame([{"code": d["code"], "name": d.get("name", ""), "nb_series": d.get("nb_series", "")} for d in docs])


def search(q: str, limit: int = 100) -> pd.DataFrame:
    js = core.http_get(f"{BASE}/search", {"q": q, "limit": limit})
    docs = js.get("results", {}).get("docs", [])
    return pd.DataFrame({"source": "dbnomics", "id": [f"{d['provider_code']}/{d['code']}" for d in docs],
                         "name": [d.get("name", "") for d in docs], "dataset": [d.get("provider_name", d["provider_code"]) for d in docs],
                         "freq": "", "unit": "", "note": [f"{d.get('nb_series', '')} series" for d in docs],
                         "dataset_id": [f"{d['provider_code']}/{d['code']}" for d in docs]})


def dimensions(provider: str, dataset: str) -> dict:
    """{dimension: {code: label}} and the dimension order of a dataset."""
    js = core.http_get(f"{BASE}/datasets/{provider}/{dataset}")
    if "dataset" in js:
        d = js["dataset"]
    else:
        ds = js.get("datasets", {})
        d = ds["docs"][0] if "docs" in ds else ds.get(f"{provider}/{dataset}") or next(iter(ds.values()))
    return {"order": d.get("dimensions_codes_order", []), "labels": d.get("dimensions_labels", {}),
            "values": d.get("dimensions_values_labels", {})}


def _country(dims: dict) -> str:
    for k in _COUNTRY_DIMS:
        if k in dims:
            iso = C.to_iso3(dims[k])
            if iso:
                return iso
    return ""


def _parse(docs, provider_name="") -> list:
    out = []
    for d in docs:
        dims = d.get("dimensions") or {}
        iso = _country(dims)
        fq = FREQ.get(str(d.get("@frequency", "")).lower(), "")
        # the series identity without its country, so one indicator for many countries forms one panel column
        rest = [str(v) for k, v in dims.items() if k not in _COUNTRY_DIMS]
        sid = f"{d.get('provider_code', '')}/{d.get('dataset_code', '')}/" + (".".join(rest) if iso and rest else str(d.get("series_code", "")))
        for p, v in zip(d.get("period", []), d.get("value", [])):
            out.append({"source": "DBnomics/" + d.get("provider_code", ""), "dataset": d.get("dataset_name") or d.get("dataset_code", ""),
                        "series_id": sid, "indicator": d.get("series_name", sid), "unit": dims.get("UNIT") or dims.get("unit") or "",
                        "country": iso, "country_name": "", "freq": fq, "period": p, "value": None if v in ("NA", None) else v})
    return out


def fetch_series(series_ids, start=None, end=None) -> tuple[pd.DataFrame, core.Fetch]:
    """series_ids: 'PROVIDER/DATASET/SERIES' codes (as shown on db.nomics.world)."""
    series_ids = [series_ids] if isinstance(series_ids, str) else list(series_ids)
    out = []
    for i in range(0, len(series_ids), 50):
        js = core.http_get(f"{BASE}/series", {"series_ids": ",".join(series_ids[i:i + 50]), "observations": 1, "format": "json"})
        out += _parse(js.get("series", {}).get("docs", []))
    return _finish(out, start, end, {"series_ids": series_ids}, ", ".join(series_ids[:5]))


def fetch_dataset(provider: str, dataset: str, dims: dict | None = None, start=None, end=None, max_series: int = 2000) -> tuple[pd.DataFrame, core.Fetch]:
    """All series of a dataset matching a dimension filter, e.g. dims = {"geo": ["FR", "DE"], "unit": ["CP_MEUR"]}."""
    out, offset = [], 0
    while True:
        params = {"observations": 1, "limit": 500, "offset": offset, "format": "json"}
        if dims:
            params["dimensions"] = json.dumps(dims)
        js = core.http_get(f"{BASE}/series/{provider}/{dataset}", params)
        docs = js.get("series", {}).get("docs", [])
        out += _parse(docs)
        found = js.get("series", {}).get("num_found", 0)
        offset += len(docs)
        if not docs or offset >= min(found, max_series):
            break
    return _finish(out, start, end, {"provider": provider, "dataset": dataset, "dims": dims}, f"{provider}/{dataset}")


def _finish(out, start, end, params, label):
    df = core.tidy(out)
    if start:
        df = df[df["date"] >= pd.Timestamp(str(start)[:4] + "-01-01")]
    if end:
        df = df[df["date"] <= pd.Timestamp(str(end)[:4] + "-12-31")]
    provs = sorted({s.split("/")[1] for s in df["source"]}) if len(df) else []
    cite = core.apa("DBnomics", pd.Timestamp.today().year, f"Series {label} (original providers: {', '.join(provs) or 'see series codes'})",
                    "https://db.nomics.world", publisher="CEPREMAP")
    return df.reset_index(drop=True), core.Fetch("dbnomics", label, params, cite, url=BASE)


def probe() -> str:
    df, _ = fetch_series(["IMF/WEO:latest/USA.NGDP_RPCH.pcent_change"])
    return f"{len(df)} observations (IMF WEO via DBnomics)"
