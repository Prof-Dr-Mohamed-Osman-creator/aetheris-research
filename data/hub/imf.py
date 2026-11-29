"""IMF DataMapper API — World Economic Outlook (with projections to five years ahead), Fiscal Monitor, Regional Economic
Outlooks, Global Debt Database, Financial Soundness and more: about 130 annual indicators for 190+ economies and
country groups. No key needed. (Monthly / quarterly IMF databases — IFS, Direction of Trade, Balance of Payments,
Primary Commodity Prices — are available through the DBnomics connector.) https://www.imf.org/external/datamapper/api/help
"""
from __future__ import annotations

import pandas as pd

from data.hub import core

BASE = "https://www.imf.org/external/datamapper/api/v1"
NAME = ("IMF — World Economic Outlook & DataMapper (with projections)", "صندوق النقد الدولي — آفاق الاقتصاد العالمي (مع التوقعات)")
KEY = None
DOMAINS = ("economy", "finance", "fiscal")


def catalogue() -> pd.DataFrame:
    js = core.disk_cache("imf_indicators", lambda: core.http_get(f"{BASE}/indicators"))
    rows = [{"id": k, "name": v.get("label", k), "unit": v.get("unit", ""), "dataset": v.get("dataset", ""), "note": (v.get("description") or "")[:400],
             "source_name": v.get("source", "")} for k, v in (js.get("indicators") or {}).items() if k]
    return pd.DataFrame(rows)


def search(q: str, limit: int = 200) -> pd.DataFrame:
    cat = catalogue()
    hay = (cat["id"] + " " + cat["name"] + " " + cat["dataset"]).str.lower()
    m = pd.Series(True, index=cat.index)
    for w in q.lower().split():
        m &= hay.str.contains(w, regex=False)
    out = cat[m].head(limit)
    return pd.DataFrame({"source": "imf", "id": out["id"], "name": out["name"], "dataset": out["dataset"], "freq": "A", "unit": out["unit"],
                         "note": out["note"], "dataset_id": out["dataset"]})


def fetch(indicators, countries=(), start=None, end=None) -> tuple[pd.DataFrame, core.Fetch]:
    indicators = [indicators] if isinstance(indicators, str) else list(indicators)
    cat = catalogue().set_index("id")
    out = []
    for ind in indicators:
        # a long country path (or one non-member such as Western Sahara) makes DataMapper answer 404:
        # few countries go in the path, otherwise the indicator is fetched for everyone and filtered here
        few = countries and len(countries) <= 8
        path = f"{BASE}/{ind}" + ("/" + "/".join(countries) if few else "")
        params = {"periods": ",".join(str(y) for y in range(int(start), int(end) + 1))} if start and end else None
        try:
            js = core.http_get(path, params)
        except core.HubError:
            if not few:
                raise
            js = core.http_get(f"{BASE}/{ind}", params)
        vals = (js.get("values") or {}).get(ind, {})
        if countries:
            keep = set(countries)
            vals = {c: v for c, v in vals.items() if c in keep}
        lab = cat.loc[ind, "name"] if ind in cat.index else ind
        unit = cat.loc[ind, "unit"] if ind in cat.index else ""
        for c, series in vals.items():
            for y, v in (series or {}).items():
                out.append({"source": "IMF", "dataset": "IMF DataMapper", "series_id": ind, "indicator": lab, "unit": unit,
                            "country": c if len(c) == 3 else "", "country_name": "" if len(c) == 3 else c, "period": y, "value": v,
                            "projection": int(y) > pd.Timestamp.today().year - 1})
    df = core.tidy(out)
    if start or end:
        df = df[(df["date"].dt.year >= int(start or 0)) & (df["date"].dt.year <= int(end or 9999))]
    cite = core.apa("International Monetary Fund", pd.Timestamp.today().year, "IMF DataMapper / World Economic Outlook database: " + ", ".join(indicators),
                    "https://www.imf.org/external/datamapper")
    return df.reset_index(drop=True), core.Fetch("imf", "IMF DataMapper", {"indicators": indicators, "countries": list(countries), "start": start, "end": end},
                                                 cite, url=BASE)


def probe() -> str:
    df, _ = fetch(["NGDP_RPCH"], ["USA"], 2020, 2025)
    return f"{len(df)} observations (real GDP growth, USA)"
