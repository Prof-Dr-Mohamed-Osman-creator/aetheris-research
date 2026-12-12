"""WHO Global Health Observatory (v2.4.1) — 2,000+ health indicators for every WHO member state: life expectancy,
mortality, nutrition and stunting, NCD risk factors, health spending and workforce, UHC coverage, environment and health.
Public OData API, no key: https://www.who.int/data/gho/info/gho-odata-api
"""
from __future__ import annotations

import pandas as pd

from data.hub import core

NAME = ("WHO Global Health Observatory — health indicators", "المرصد الصحي العالمي لمنظمة الصحة — المؤشرات الصحية")
BASE = "https://ghoapi.azureedge.net/api"
SITE = "https://www.who.int/data/gho"
POPULAR = {
    "WHOSIS_000001": "Life expectancy at birth (years)", "WHOSIS_000015": "Life expectancy at age 60 (years)",
    "WHOSIS_000002": "Healthy life expectancy (HALE) at birth (years)", "MDG_0000000001": "Infant mortality rate (per 1000 live births)",
    "MDG_0000000007": "Under-five mortality rate (per 1000 live births)", "NUTSTUNTINGPREV": "Stunting prevalence among children under 5 (%)",
    "NCD_BMI_30A": "Prevalence of obesity among adults (%)", "NCD_DIABETES_PREVALENCE_AGESTD": "Diabetes prevalence (age-standardised)",
    "GHED_CHEGDP_SHA2011": "Current health expenditure (% of GDP)", "GHED_OOPSCHE_SHA2011": "Out-of-pocket spending (% of current health expenditure)",
    "UHC_INDEX_REPORTED": "UHC service coverage index", "HWF_0001": "Medical doctors (per 10 000)",
    "WSH_SANITATION_SAFELY_MANAGED": "Safely managed sanitation (%)", "AIR_41": "Deaths attributable to air pollution (per 100 000)",
    "SA_0000001688": "Alcohol consumption per capita (litres)", "M_Est_tob_curr_std": "Tobacco use, age-standardised (%)",
}


def indicators() -> pd.DataFrame:
    js = core.disk_cache("who_gho_ind", lambda: core.http_get(f"{BASE}/Indicator", timeout=90), 14)
    return pd.DataFrame([{"code": r.get("IndicatorCode", ""), "name": r.get("IndicatorName", "")} for r in (js or {}).get("value", [])])


def search(q: str) -> pd.DataFrame:
    cat = indicators()
    hay = (cat["code"] + " " + cat["name"]).str.lower()
    hit = cat[[all(w in h for w in q.lower().split()) for h in hay]]
    return pd.DataFrame({"source": "who", "id": hit["code"], "name": hit["name"], "dataset": "WHO GHO", "freq": "A", "unit": "", "note": ""})


def _dim(v) -> str:
    s = str(v or "")
    for p in ("SEX_", "AGEGROUP_", "RESIDENCEAREATYPE_", "WEALTHQUINTILE_"):
        s = s.replace(p, "")
    return s


def parse(js: dict, code: str, name: str = "", both_sexes_only: bool = False) -> pd.DataFrame:
    rows = []
    for r in (js or {}).get("value", []) or []:
        if str(r.get("SpatialDimType", "COUNTRY")).upper() != "COUNTRY":
            continue
        dims = [_dim(r.get(k)) for k in ("Dim1", "Dim2", "Dim3") if r.get(k)]
        if both_sexes_only and r.get("Dim1Type") == "SEX" and _dim(r.get("Dim1")) not in ("BTSX", ""):
            continue
        rows.append({"_code": code, "_tags": dims, "series_id": code, "indicator": name or code,
                     "country": str(r.get("SpatialDim", "")), "period": str(r.get("TimeDim", "")), "value": r.get("NumericValue"),
                     "low": r.get("Low"), "high": r.get("High")})
    return core.simplify_breakdowns(pd.DataFrame(rows), names={code: name or code}) if rows else pd.DataFrame()


def fetch(codes, countries=(), start=None, end=None, both_sexes_only: bool = True) -> tuple[pd.DataFrame, core.Fetch]:
    names = dict(zip(*[indicators()[c] for c in ("code", "name")])) if not set(codes) <= set(POPULAR) else POPULAR
    flt = ["SpatialDimType eq 'COUNTRY'"]
    if countries:
        flt.append("(" + " or ".join(f"SpatialDim eq '{c}'" for c in countries) + ")")
    if start:
        flt.append(f"TimeDim ge {int(start)}")
    if end:
        flt.append(f"TimeDim le {int(end)}")
    frames = []
    for code in codes:
        js = core.http_get(f"{BASE}/{code}", {"$filter": " and ".join(flt)}, timeout=120)
        frames.append(parse(js, code, names.get(code, code), both_sexes_only))
    df = core.tidy(pd.concat(frames, ignore_index=True) if frames else [], source="WHO GHO", dataset="Global Health Observatory", freq="A")
    cite = core.apa("World Health Organization", pd.Timestamp.today().year, "Global Health Observatory data repository: " + ", ".join(codes), SITE)
    return df, core.Fetch("who", "GHO", {"codes": list(codes), "countries": list(countries), "start": start, "end": end}, cite, url=BASE)


def probe() -> str:
    df, _ = fetch(["WHOSIS_000001"], ["EGY", "DEU"], 2015, 2025)
    return f"{len(df)} observations (life expectancy)"
