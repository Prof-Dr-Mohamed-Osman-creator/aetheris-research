"""World Bank Indicators API v2 — every database the API serves (World Development Indicators, Worldwide Governance
Indicators, International Debt Statistics, Global Economic Monitor (monthly / quarterly), Doing Business, Education,
Gender, Health, Jobs, Africa Development Indicators, Global Financial Development, Sustainable Energy for All,
Poverty and Equity, Statistical Capacity, Subnational, …) — about 29,000 series for 217 economies and 40+ aggregates.
No key needed. https://datahelpdesk.worldbank.org/knowledgebase/articles/889392
"""
from __future__ import annotations

import pandas as pd

from data.hub import core

BASE = "https://api.worldbank.org/v2"
NAME = ("World Bank — all databases (WDI, WGI, IDS, GEM, …)", "البنك الدولي — كل قواعد البيانات (WDI وWGI وIDS وGEM …)")
KEY = None
DOMAINS = ("economy", "development", "trade", "finance", "agriculture", "environment", "social", "governance")


# The API sometimes answers 503 or hangs for a minute (seen live, Dec 2026): shorter waits, more spaced retries.
TIMEOUT, RETRIES = 15, 2


def _get(url, params):
    return core.http_get(url, params, timeout=TIMEOUT, retries=RETRIES)


def _pages(url, params):
    params = dict(params, format="json", per_page=params.get("per_page", 20000))
    js = _get(url, params)
    if not isinstance(js, list) or len(js) < 2:
        msg = js[0]["message"][0]["value"] if isinstance(js, list) and js and "message" in js[0] else str(js)[:200]
        raise core.HubError(f"World Bank API: {msg}")
    meta, rows = js[0], js[1] or []
    for p in range(2, int(meta.get("pages", 1)) + 1):
        more = _get(url, dict(params, page=p))
        rows += more[1] or []
    return rows


def sources() -> pd.DataFrame:
    rows = core.disk_cache("wb_sources", lambda: _pages(f"{BASE}/sources", {"per_page": 200}))
    return pd.DataFrame([{"id": r["id"], "code": r.get("code", ""), "name": r["name"], "last updated": r.get("lastupdated", "")} for r in rows])


def catalogue() -> pd.DataFrame:
    """Every indicator with its database (cached for a week)."""
    def make():
        return [{"id": r["id"], "name": r["name"], "unit": r.get("unit") or "", "source_id": (r.get("source") or {}).get("id", ""),
                 "source": (r.get("source") or {}).get("value", ""), "note": (r.get("sourceNote") or "")[:400],
                 "organization": (r.get("sourceOrganization") or "")[:200]}
                for r in _pages(f"{BASE}/indicator", {"per_page": 30000})]
    return pd.DataFrame(core.disk_cache("wb_catalogue", make))


def search(q: str, limit: int = 200) -> pd.DataFrame:
    cat = catalogue()
    words = [w for w in q.lower().split() if w]
    m = pd.Series(True, index=cat.index)
    hay = (cat["id"] + " " + cat["name"] + " " + cat["source"]).str.lower()
    for w in words:
        m &= hay.str.contains(w, regex=False)
    out = cat[m].head(limit)
    return pd.DataFrame({"source": "worldbank", "id": out["id"], "name": out["name"], "dataset": out["source"], "freq": "",
                         "unit": out["unit"], "note": out["note"], "dataset_id": out["source_id"]})


def country_meta() -> pd.DataFrame:
    rows = core.disk_cache("wb_countries", lambda: _pages(f"{BASE}/country", {"per_page": 400}))
    return pd.DataFrame([{"iso3": r["id"], "iso2": r.get("iso2Code", ""), "name": r["name"], "region": (r.get("region") or {}).get("value", ""),
                          "income": (r.get("incomeLevel") or {}).get("value", ""), "lending": (r.get("lendingType") or {}).get("value", ""),
                          "aggregate": (r.get("region") or {}).get("value", "") == "Aggregates", "capital": r.get("capitalCity", ""),
                          "longitude": r.get("longitude", ""), "latitude": r.get("latitude", "")} for r in rows])


def _date_param(start, end, freq):
    if start is None and end is None:
        return None
    s, e = str(start or 1960), str(end or 2100)
    if freq == "M":
        return f"{s[:4]}M{s[5:7] or '01'}:{e[:4]}M{e[5:7] or '12'}"
    if freq == "Q":
        return f"{s[:4]}Q1:{e[:4]}Q4"
    return f"{s[:4]}:{e[:4]}"


def fetch(indicators, countries=("all",), start=None, end=None, source_id: str | None = None, freq: str = "A") -> tuple[pd.DataFrame, core.Fetch]:
    """indicators: list of codes; countries: ISO3 codes or 'all'; source_id: database id (2 = WDI, 3 = WGI, 6 = IDS,
    15 = Global Economic Monitor, …; inferred from the catalogue when omitted)."""
    indicators = [indicators] if isinstance(indicators, str) else list(indicators)
    countries = list(countries) or ["all"]
    chunks = [countries[i:i + 60] for i in range(0, len(countries), 60)] if countries != ["all"] else [["all"]]
    out, via = [], []
    names = {}
    down = False                                  # once the API is found unavailable, go straight to the mirror
    for ind in indicators:
        sid = source_id
        if sid is None and not down:
            try:
                cat = catalogue()
                hit = cat[cat["id"] == ind]
                sid = str(hit["source_id"].iat[0]) if len(hit) else None
            except Exception as e:  # noqa: BLE001
                sid, down = None, _unavailable(e)
        params = {}
        if sid:
            params["source"] = sid
        dp = _date_param(start, end, freq)
        if dp:
            params["date"] = dp
        try:
            if down:
                raise core.HubError("Could not reach the provider: the World Bank API is unavailable")
            rows = []
            for ch in chunks:
                rows += _pages(f"{BASE}/country/{';'.join(ch)}/indicator/{ind}", params)
        except core.HubError as e:
            if not _unavailable(e):
                raise
            down = True
            if not (freq == "A" and sid in (None, "2")):
                raise core.HubError(f"The World Bank API is not answering ({e}). Try again in a few minutes.") from e
            out += _via_dbnomics(ind, countries, start, end)          # same WDI series, mirrored by DBnomics
            names.setdefault(ind, ind)
            via.append(ind)
            continue
        for r in rows:
            iso3 = r.get("countryiso3code") or ""
            names[ind] = (r.get("indicator") or {}).get("value", ind)
            out.append({"source": "World Bank", "dataset": f"WB source {sid}" if sid else "WDI", "series_id": ind,
                        "indicator": names[ind], "unit": r.get("unit") or "", "country": iso3,
                        "country_name": (r.get("country") or {}).get("value", ""), "period": r.get("date"), "value": r.get("value"),
                        "aggregate": not bool(iso3) or len(iso3) != 3})
    df = core.tidy(out)
    cite = core.apa("World Bank", pd.Timestamp.today().year, "World Development Indicators and related databases: " + "; ".join(names.get(i, i) for i in indicators),
                    "https://data.worldbank.org", publisher="The World Bank Group")
    if via:
        cite += (" Retrieved through the DBnomics mirror (CEPREMAP, https://db.nomics.world) because the World Bank API was "
                 "unavailable: " + ", ".join(via) + ".")
        df.attrs["note"] = ("The World Bank API did not answer, so " + ", ".join(via) + " came from the DBnomics copy of WDI "
                            "(same series; it may lag the latest World Bank update by a few weeks).")
    return df, core.Fetch("worldbank", "World Bank Indicators API", {"indicators": indicators, "countries": countries, "start": start, "end": end,
                                                                    "source_id": source_id, "freq": freq}, cite, url=BASE)


def _unavailable(e: Exception) -> bool:
    m = str(e)
    return any(t in m for t in ("Provider error 5", "Could not reach", "did not return JSON", "Read timed out", "timed out"))


def _via_dbnomics(ind: str, countries, start, end) -> list:
    """WDI series from DBnomics (WB/WDI, codes A-<indicator>-<ISO3>), relabelled so they join World Bank data unchanged."""
    from data.hub import dbnomics
    cs = [c for c in countries if c != "all"]
    if not cs:
        raise core.HubError("The World Bank API is not answering, and the DBnomics copy needs a list of countries (not 'all').")
    df, _ = dbnomics.fetch_series([f"WB/WDI/A-{ind}-{c}" for c in cs], start, end)
    if df.empty:
        raise core.HubError(f"The World Bank API is not answering and DBnomics has no copy of {ind}. Try again in a few minutes.")
    rows = df.to_dict("records")
    for r in rows:
        r.update(source="World Bank (via DBnomics)", dataset="WDI (DBnomics mirror)", series_id=ind, freq="A",
                 period=str(r.get("period"))[:4], country_name="")
    return [{k: r.get(k) for k in ("source", "dataset", "series_id", "indicator", "unit", "country", "country_name", "period", "value")}
            | {"aggregate": False} for r in rows]


def probe() -> str:
    df, f = fetch(["NY.GDP.MKTP.CD"], ["USA", "EGY"], 2020, 2021)
    via = " — World Bank API down, served by the DBnomics copy" if "DBnomics mirror" in f.citation else ""
    return f"{len(df)} observations (GDP, USA & Egypt, 2020–21){via}"
