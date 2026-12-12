"""Global reference files (v2.4.1) that researchers in every country cite, read from their official public downloads:

* World Bank Commodity Price Data ("Pink Sheet") — monthly (since 1960) and annual nominal prices of ~70 commodities
  (energy, food, fertilisers, metals) and the price indices; the standard source for terms-of-trade and commodity shocks.
* Penn World Table 11.0 (Groningen Growth and Development Centre) — PPP real GDP, capital, human capital, TFP and labour
  share for 185 countries since 1950; the standard panel for growth and productivity research.
* Our World in Data Grapher — any of the ~5,000 OWID charts (health, education, poverty, demography, energy, food,
  democracy…) by its slug or address, through OWID's public chart API.

The layouts of these files are parsed defensively (by patterns, not fixed cell positions) so a new release still reads.
"""
from __future__ import annotations

import io
import json
import re

import numpy as np
import pandas as pd

from data.hub import core
from data.hub import countries as C

# ============================================================================== World Bank Pink Sheet
PINK_NAME = ("World Bank Pink Sheet — commodity prices (monthly & annual)", "أسعار السلع الأولية للبنك الدولي (Pink Sheet) — شهري وسنوي")
PINK_SITE = "https://www.worldbank.org/en/research/commodity-markets"
PINK_FILES = {
    "M": "https://thedocs.worldbank.org/en/doc/74e8be41ceb20fa0da750cda2f6b9e4e-0050012026/related/CMO-Historical-Data-Monthly.xlsx",
    "A": "https://thedocs.worldbank.org/en/doc/74e8be41ceb20fa0da750cda2f6b9e4e-0050012026/related/CMO-Historical-Data-Annual.xlsx",
}
_PERIOD = {"M": re.compile(r"^\s*(\d{4})M(\d{2})\s*$"), "A": re.compile(r"^\s*(\d{4})(?:\.0)?\s*$")}


def _sid(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")[:60]


def parse_pink_sheet(raw: pd.DataFrame, freq: str) -> pd.DataFrame:
    """One sheet read with header=None → tidy rows. Data rows are those whose first cell is a period (1960M01 / 1960);
    the header is the last text row above them that names commodities, and a row of '($/bbl)' style cells gives units."""
    pat = _PERIOD[freq]
    first = raw.iloc[:, 0].map(lambda v: "" if pd.isna(v) else str(v))
    data_idx = [i for i, v in first.items() if pat.match(v)]
    if not data_idx:
        raise core.HubError("The Pink Sheet layout was not recognised (no period rows).")
    top = data_idx[0]
    head = raw.iloc[:top]
    units, names = {}, {}
    for _, row in head.iterrows():
        cells = row.iloc[1:]
        txt = cells.dropna().map(str).str.strip()
        if txt.empty:
            continue
        if (txt.str.startswith("(")).mean() > 0.5:
            units = {j: str(v).strip().strip("()") for j, v in cells.items() if pd.notna(v)}
        elif not txt.str.match(r"^\(").any() and len(txt) >= 3:
            names = {j: str(v).replace("\n", " ").replace("*", "").strip() for j, v in cells.items() if pd.notna(v) and str(v).strip()}
    if not names:
        raise core.HubError("The Pink Sheet layout was not recognised (no commodity names).")
    body = raw.loc[data_idx]
    rows = []
    for j, nm in names.items():
        vals = pd.to_numeric(body[j].replace({"…": np.nan, "..": np.nan}), errors="coerce")
        for per, v in zip(body.iloc[:, 0].map(str), vals):
            if pd.isna(v):
                continue
            m = pat.match(per)
            period = f"{m.group(1)}-{m.group(2)}" if freq == "M" else m.group(1)
            rows.append({"series_id": _sid(nm), "indicator": nm, "unit": units.get(j, ""), "country": "WLD",
                         "country_name": "World", "period": period, "value": v})
    return pd.DataFrame(rows)


def pink_table(freq: str = "M", sheet: str = "prices") -> pd.DataFrame:
    path = core.download(PINK_FILES[freq], f"pink_{freq}.xlsx", max_age_days=10, max_mb=40)
    xl = pd.ExcelFile(path)
    want = "Monthly Prices" if freq == "M" else "Annual Prices (Nominal)"
    if sheet == "indices":
        want = "Monthly Indices" if freq == "M" else "Annual Indices (Nominal)"
    name = next((s for s in xl.sheet_names if s.strip().lower() == want.lower()), None) or \
        next((s for s in xl.sheet_names if want.split()[1].lower() in s.lower() and (sheet != "indices" or "ind" in s.lower())), xl.sheet_names[0])
    return parse_pink_sheet(pd.read_excel(xl, sheet_name=name, header=None), freq)


def pink_list(freq: str = "M", sheet: str = "prices") -> pd.DataFrame:
    t = pink_table(freq, sheet)
    return t.groupby(["series_id", "indicator", "unit"], as_index=False)["period"].agg(["min", "max"]).reset_index(drop=True)


def pink_fetch(items, freq: str = "M", start=None, end=None, sheet: str = "prices") -> tuple[pd.DataFrame, core.Fetch]:
    t = pink_table(freq, sheet)
    t = t[t["series_id"].isin(items)] if items else t
    y = t["period"].str[:4].astype(int)
    t = t[(y >= int(start or 0)) & (y <= int(end or 9999))]
    df = core.tidy(t, source="World Bank Pink Sheet", dataset="Commodity Price Data", freq=freq)
    cite = core.apa("World Bank", pd.Timestamp.today().year, "Commodity price data (The Pink Sheet)", PINK_SITE)
    return df, core.Fetch("pink", "CMO", {"items": list(items), "freq": freq, "start": start, "end": end, "sheet": sheet}, cite, url=PINK_FILES[freq])


def probe_pink() -> str:
    lst = pink_list("A")
    return f"{len(lst)} commodity series"


# ============================================================================== Penn World Table
PWT_NAME = ("Penn World Table 11.0 — growth & productivity panel (GGDC)", "جدول بن العالمي 11.0 — بيانات النمو والإنتاجية (GGDC)")
PWT_SITE = "https://www.rug.nl/ggdc/productivity/pwt/"
PWT_FILE = "https://dataverse.nl/api/access/datafile/554105"
PWT_DOI = "https://doi.org/10.34894/FABVLR"
PWT_VARS = {
    "rgdpe": ("Expenditure-side real GDP at chained PPPs", "mil. 2021US$"), "rgdpo": ("Output-side real GDP at chained PPPs", "mil. 2021US$"),
    "pop": ("Population", "millions"), "emp": ("Persons engaged", "millions"), "avh": ("Average annual hours worked", "hours"),
    "hc": ("Human capital index (years of schooling & returns)", "index"), "ccon": ("Real consumption of households and government", "mil. 2021US$"),
    "cda": ("Real domestic absorption", "mil. 2021US$"), "cgdpe": ("Expenditure-side real GDP at current PPPs", "mil. 2021US$"),
    "cgdpo": ("Output-side real GDP at current PPPs", "mil. 2021US$"), "cn": ("Capital stock at current PPPs", "mil. 2021US$"),
    "ck": ("Capital services levels at current PPPs (USA=1)", "index"), "ctfp": ("TFP level at current PPPs (USA=1)", "index"),
    "cwtfp": ("Welfare-relevant TFP levels at current PPPs (USA=1)", "index"), "rgdpna": ("Real GDP at constant national prices", "mil. 2021US$"),
    "rconna": ("Real consumption at constant national prices", "mil. 2021US$"), "rdana": ("Real domestic absorption at constant national prices", "mil. 2021US$"),
    "rnna": ("Capital stock at constant national prices", "mil. 2021US$"), "rkna": ("Capital services at constant national prices", "index 2021=1"),
    "rtfpna": ("TFP at constant national prices", "index 2021=1"), "rwtfpna": ("Welfare-relevant TFP at constant national prices", "index 2021=1"),
    "labsh": ("Share of labour compensation in GDP", "share"), "irr": ("Real internal rate of return", "rate"),
    "delta": ("Average depreciation rate of the capital stock", "rate"), "xr": ("Exchange rate, national currency/USD", "LCU per USD"),
    "pl_con": ("Price level of CCON (PPP/XR), USA=1", "index"), "pl_gdpo": ("Price level of CGDPo (PPP/XR), USA=1", "index"),
    "csh_c": ("Share of household consumption at current PPPs", "share"), "csh_i": ("Share of gross capital formation at current PPPs", "share"),
    "csh_g": ("Share of government consumption at current PPPs", "share"), "csh_x": ("Share of merchandise exports at current PPPs", "share"),
    "csh_m": ("Share of merchandise imports at current PPPs", "share"), "csh_r": ("Share of residual trade and GDP discrepancy", "share"),
}
_PWT_ID = {"countrycode", "country", "currency_unit", "year", "i_cig", "i_xm", "i_xr", "i_outlier", "i_irr", "cor_exp", "statcap"}


def parse_pwt(raw: pd.DataFrame) -> pd.DataFrame:
    """The PWT 'Data' sheet (one row per country-year, one column per variable) → tidy rows for every numeric variable."""
    cols = {c.lower(): c for c in raw.columns}
    if "countrycode" not in cols or "year" not in cols:
        raise core.HubError("The Penn World Table layout was not recognised (no countrycode/year).")
    raw = raw.rename(columns={v: k for k, v in cols.items()})
    var = [c for c in raw.columns if c not in _PWT_ID and pd.api.types.is_numeric_dtype(raw[c])]
    long = raw.melt(id_vars=["countrycode", "country", "year"] if "country" in raw else ["countrycode", "year"], value_vars=var,
                    var_name="series_id", value_name="value").dropna(subset=["value"])
    long["indicator"] = long["series_id"].map(lambda v: PWT_VARS.get(v, (v, ""))[0])
    long["unit"] = long["series_id"].map(lambda v: PWT_VARS.get(v, ("", ""))[1])
    long["period"] = long["year"].astype(int).astype(str)
    return long.rename(columns={"countrycode": "country", "country": "country_name"}).drop(columns=["year"])


_PWT_CACHE: dict = {}


def pwt_table() -> pd.DataFrame:
    if "t" not in _PWT_CACHE:
        path = core.download(PWT_FILE, "pwt110.xlsx", max_age_days=90, max_mb=80)
        xl = pd.ExcelFile(path)
        sheet = next((s for s in xl.sheet_names if s.strip().lower() == "data"), xl.sheet_names[-1])
        _PWT_CACHE["t"] = parse_pwt(pd.read_excel(xl, sheet_name=sheet))
    return _PWT_CACHE["t"]


def pwt_fetch(variables, countries=(), start=None, end=None) -> tuple[pd.DataFrame, core.Fetch]:
    t = pwt_table()
    t = t[t["series_id"].isin(variables)]
    if countries:
        t = t[t["country"].isin(countries)]
    y = t["period"].astype(int)
    t = t[(y >= int(start or 0)) & (y <= int(end or 9999))]
    df = core.tidy(t, source="Penn World Table 11.0", dataset="PWT 11.0", freq="A")
    cite = ("Feenstra, R. C., Inklaar, R., & Timmer, M. P. (2015). The next generation of the Penn World Table. "
            f"American Economic Review, 105(10), 3150–3182. Data: Penn World Table version 11.0, {PWT_DOI}")
    return df, core.Fetch("pwt", "PWT 11.0", {"variables": list(variables), "countries": list(countries), "start": start, "end": end}, cite, url=PWT_DOI)


def probe_pwt() -> str:
    t = pwt_table()
    return f"{t['country'].nunique()} countries, {t['series_id'].nunique()} variables"


# ============================================================================== OWID Grapher (any chart)
GRAPHER_NAME = ("Our World in Data — any chart (health, education, poverty, demography, democracy…)", "عالمنا في بيانات — أي مخطط (صحة، تعليم، فقر، سكان، ديمقراطية…)")
GRAPHER = "https://ourworldindata.org/grapher"
GRAPHER_POPULAR = {
    "life-expectancy": "Life expectancy", "share-of-population-in-extreme-poverty": "Share in extreme poverty",
    "gdp-per-capita-maddison-project-database": "GDP per capita (Maddison Project)", "population": "Population",
    "fertility-rate-with-projections": "Fertility rate", "child-mortality": "Child mortality",
    "mean-years-of-schooling-long-run": "Mean years of schooling", "learning-outcomes-vs-gdp-per-capita": "Learning outcomes",
    "share-of-the-population-with-access-to-electricity": "Access to electricity", "prevalence-of-undernourishment": "Undernourishment",
    "economic-inequality-gini-index": "Gini index", "human-development-index": "Human Development Index",
    "electoral-democracy-index": "Electoral democracy index (V-Dem)", "corruption-perception-index": "Corruption Perceptions Index",
    "annual-co2-emissions-per-country": "Annual CO₂ emissions", "share-electricity-renewables": "Share of electricity from renewables",
    "crop-yields": "Crop yields", "urban-population-share": "Urban population share", "military-spending-as-a-share-of-gdp-sipri": "Military spending (% of GDP)",
    "internet-users-by-world-region": "Internet users",
}


def slug_of(text: str) -> str:
    """A slug or any grapher address (…/grapher/<slug>?tab=chart) → the slug."""
    s = str(text).strip()
    m = re.search(r"/grapher/([A-Za-z0-9\-]+)", s)
    s = m.group(1) if m else s.split("?")[0].strip("/")
    if not re.fullmatch(r"[A-Za-z0-9\-]{2,120}", s):
        raise core.HubError("That does not look like an Our World in Data chart name or address.")
    return s.lower()


def parse_grapher(csv_text: str, meta: dict | None, slug: str) -> pd.DataFrame:
    df = pd.read_csv(io.StringIO(csv_text))
    low = {c.lower(): c for c in df.columns}
    if "entity" not in low or not ({"year", "day"} & set(low)):
        raise core.HubError("The chart's data did not have the expected Entity / Code / Year columns.")
    time_col = low.get("year") or low.get("day")
    idc = [low["entity"], time_col] + ([low["code"]] if "code" in low else [])
    var = [c for c in df.columns if c not in idc and pd.api.types.is_numeric_dtype(df[c])]
    cols_meta = (meta or {}).get("columns", {}) or {}
    title = (meta or {}).get("chart", {}).get("title", "") or slug
    long = df.melt(id_vars=idc, value_vars=var, var_name="series_id", value_name="value").dropna(subset=["value"])
    code = long[low["code"]].fillna("").astype(str) if "code" in low else ""
    long["country"] = np.where(pd.Series(code).str.fullmatch(r"[A-Z]{3}"), code, "") if "code" in low else ""
    long["country_name"] = long[low["entity"]].astype(str)
    long["period"] = long[time_col].astype(str).str.replace(r"\.0$", "", regex=True)
    long["indicator"] = long["series_id"].map(lambda c: (cols_meta.get(c, {}) or {}).get("titleLong") or (cols_meta.get(c, {}) or {}).get("titleShort") or (title if len(var) == 1 else c))
    long["unit"] = long["series_id"].map(lambda c: (cols_meta.get(c, {}) or {}).get("unit", ""))
    long["series_id"] = slug + ":" + long["series_id"].astype(str)
    return long[["series_id", "indicator", "unit", "country", "country_name", "period", "value"]]


def grapher_fetch(slugs, countries=(), start=None, end=None, aggregates: bool = False) -> tuple[pd.DataFrame, core.Fetch]:
    frames, cites = [], []
    for raw in slugs:
        slug = slug_of(raw)
        q = {"v": "1", "csvType": "full", "useColumnShortNames": "true"}
        txt = core.http_get(f"{GRAPHER}/{slug}.csv", q, expect="text", timeout=120)
        try:
            meta = core.http_get(f"{GRAPHER}/{slug}.metadata.json", q, timeout=60)
        except core.HubError:
            meta = {}
        frames.append(parse_grapher(txt, meta, slug))
        cites.append(((meta or {}).get("chart", {}) or {}).get("citation") or slug)
    t = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if not aggregates and not t.empty:
        t = t[t["country"] != ""]
    if countries and not t.empty:
        t = t[t["country"].isin(countries)]
    if not t.empty:
        y = pd.to_numeric(t["period"].str[:4], errors="coerce")
        t = t[(y >= int(start or 0)) & (y <= int(end or 9999))]
    freq = "D" if not t.empty and t["period"].str.contains("-").any() else "A"
    df = core.tidy(t, source="Our World in Data", dataset="OWID Grapher", freq=freq)
    cite = core.apa("Our World in Data", pd.Timestamp.today().year, "; ".join(map(str, cites))[:400], GRAPHER, publisher="Global Change Data Lab")
    return df, core.Fetch("grapher", "OWID Grapher", {"slugs": [slug_of(s) for s in slugs], "countries": list(countries), "start": start,
                                                      "end": end, "aggregates": aggregates}, cite, url=GRAPHER)


def probe_grapher() -> str:
    df, _ = grapher_fetch(["life-expectancy"], ["EGY", "BRA"], 2000, 2030)
    return f"{len(df)} observations (life expectancy)"
