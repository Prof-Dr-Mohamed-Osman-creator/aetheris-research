"""UN SDG Global Database (v2.4.1) — every Sustainable Development Goal indicator series compiled by the UN Statistics
Division from the custodian agencies (FAO, WHO, ILO, UNESCO, UNICEF, World Bank …), for all countries and regions, with
their disaggregations (sex, age, location, …). Public JSON API, no key: https://unstats.un.org/SDGAPI/swagger/
"""
from __future__ import annotations

import pandas as pd

from data.hub import core
from data.hub import countries as C

NAME = ("UN SDG Global Database — all SDG indicators", "قاعدة بيانات أهداف التنمية المستدامة للأمم المتحدة — كل المؤشرات")
BASE = "https://unstats.un.org/SDGAPI/v1/sdg"
SITE = "https://unstats.un.org/sdgs/dataportal"
GOALS = {str(i): n for i, n in enumerate([
    "", "No poverty", "Zero hunger", "Good health", "Quality education", "Gender equality", "Clean water & sanitation",
    "Clean energy", "Decent work & growth", "Industry & infrastructure", "Reduced inequalities", "Sustainable cities",
    "Responsible consumption", "Climate action", "Life below water", "Life on land", "Peace & institutions", "Partnerships"]) if i}
# disaggregation codes that mean "everyone" — used by the 'totals only' option
TOTALS = {"ALLAGE", "BOTHSEX", "_T", "ALL", "ALLAREA", "_Z", "NOT_APPLICABLE", "ALL_INCOME", "TOTAL", "_X", "NA", ""}


def series_list() -> pd.DataFrame:
    """Catalogue of the current release: code, description, goal, target, indicator."""
    js = core.disk_cache("sdg_series", lambda: core.http_get(f"{BASE}/Series/List", {"allreleases": "false"}, timeout=90), 7)
    rows = []
    for s in js or []:
        rows.append({"code": s.get("code", ""), "description": s.get("description", ""),
                     "goal": ",".join(map(str, s.get("goal") or [])), "target": ",".join(map(str, s.get("target") or [])),
                     "indicator": ",".join(map(str, s.get("indicator") or [])), "release": s.get("release", "")})
    return pd.DataFrame(rows)


def search(q: str) -> pd.DataFrame:
    cat = series_list()
    hay = (cat["code"] + " " + cat["description"] + " " + cat["indicator"]).str.lower()
    hit = cat[[all(w in h for w in q.lower().split()) for h in hay]]
    return pd.DataFrame({"source": "sdg", "id": hit["code"], "name": hit["description"], "dataset": "UN SDG Global Database",
                         "freq": "A", "unit": "", "note": "SDG " + hit["indicator"]})


def _m49(countries) -> list[str]:
    out = []
    for c in countries:
        m = C.m49(C.to_iso3(c) or c)
        if m and str(m).strip().isdigit():
            out.append(str(int(m)))
    return out


def parse(js: dict, totals_only: bool = False) -> pd.DataFrame:
    """One page of Series/Data → tidy rows. Disaggregations become part of the series id so they never collide."""
    rows, names = [], {}
    for d in (js or {}).get("data", []) or []:
        dims = {k: str(v) for k, v in (d.get("dimensions") or {}).items() if v not in (None, "")}
        if totals_only and any(v not in TOTALS for k, v in dims.items() if k not in ("Reporting Type", "Nature", "Units")):
            continue
        tags = [f"{k}={v}" for k, v in sorted(dims.items()) if k not in ("Reporting Type",)]
        attrs = d.get("attributes") or {}
        m49 = str(d.get("geoAreaCode", "")).strip()
        iso = C.iso3_from_m49(m49) if m49.isdigit() else ""
        rows.append({"_code": d.get("series", ""), "_tags": tags, "series_id": d.get("series", ""), "indicator": d.get("seriesDescription", ""),
                     "unit": attrs.get("Units", ""), "country": iso, "country_name": d.get("geoAreaName", ""),
                     "period": str(int(float(d["timePeriodStart"]))) if d.get("timePeriodStart") not in (None, "") else "",
                     "value": d.get("value"), "sdg_indicator": ",".join(map(str, d.get("indicator") or [])),
                     "nature": attrs.get("Nature", ""), "m49": m49})
        names[d.get("series", "")] = d.get("seriesDescription", "")
    return pd.DataFrame(rows)


def fetch(series, countries=(), start=None, end=None, totals_only: bool = True, regions: bool = False) -> tuple[pd.DataFrame, core.Fetch]:
    params = [("seriesCode", s) for s in series] + [("areaCode", a) for a in _m49(countries)]
    if regions:
        params += [("areaCode", a) for a in ("1", "2", "9", "19", "142", "150")]     # World and the continents
    frames, page, pages = [], 1, 1
    while page <= pages and page <= 40:
        js = core.http_get(f"{BASE}/Series/Data", params + [("page", page), ("pageSize", 5000)], timeout=120)
        pages = int(js.get("totalPages") or 1)
        frames.append(parse(js, totals_only))
        page += 1
    raw = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if not raw.empty:
        y = pd.to_numeric(raw["period"], errors="coerce")
        raw = raw[(y >= int(start or 0)) & (y <= int(end or 9999))].reset_index(drop=True)
        raw = core.simplify_breakdowns(raw, names=dict(zip(raw["_code"], raw["indicator"])))
    df = core.tidy(raw, source="UN SDG Global Database", dataset="SDG", freq="A")
    cite = core.apa("United Nations Statistics Division", pd.Timestamp.today().year, "Global SDG Indicators Database: " + ", ".join(series), SITE)
    return df, core.Fetch("sdg", "SDG", {"series": list(series), "countries": list(countries), "start": start, "end": end,
                                          "totals_only": totals_only}, cite, url=f"{BASE}/Series/Data")


def probe() -> str:
    df, _ = fetch(["SI_POV_DAY1"], ["EGY", "IND"], 2010, 2030)
    return f"{len(df)} observations (extreme poverty)"
