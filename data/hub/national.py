"""National statistics offices with public APIs (v2.4.2): Statistics Canada (Web Data Service, by vector), Brazil's IBGE
(SIDRA aggregate tables, for Brazil or its states), the US Bureau of Labor Statistics (prices, employment, wages,
productivity) and the UK Office for National Statistics (every published time series, by CDID).

No keys are needed. BLS answers 25 requests a day and 10 years per request without a key; a free BLS_API_KEY in the
app's Secrets raises this to 500 requests and 20 years. Formats follow each office's published API documentation:
https://www.statcan.gc.ca/en/developers/wds/user-guide · https://servicodados.ibge.gov.br/api/docs/agregados?versao=3 ·
https://www.bls.gov/developers/api_signature_v2.htm · https://developer.ons.gov.uk
"""
from __future__ import annotations

import os
import re
from datetime import date

import numpy as np
import pandas as pd

from data.hub import core

THIS_YEAR = date.today().year


def _secret(name: str) -> str | None:
    k = os.environ.get(name)
    if not k:
        try:
            import streamlit as st
            k = st.secrets.get(name)
        except Exception:  # noqa: BLE001 - no secrets file outside the hosted app
            k = None
    return k or None


def _years(df: pd.DataFrame, start, end) -> pd.DataFrame:
    if df.empty:
        return df
    y = pd.to_datetime(df["date"]).dt.year
    keep = pd.Series(True, index=df.index)
    if start:
        keep &= y >= int(start)
    if end:
        keep &= y <= int(end)
    return df[keep].reset_index(drop=True)


def _freq_from_dates(dates: pd.Series) -> str:
    d = pd.to_datetime(dates).dropna().sort_values().drop_duplicates()
    if d.empty:
        return ""
    if (d.dt.month == 1).all() and (d.dt.day == 1).all():
        return "A"
    if len(d) > 1 and (d.diff().dt.days.dropna() <= 8).mean() > 0.5:
        return "D"
    if (d.dt.day == 1).all() and ((d.dt.month - 1) % 3 == 0).all() and len(set(d.dt.month)) > 1:
        return "Q"
    return "M"


# ====================================================================================== Statistics Canada
STATCAN_NAME = ("Statistics Canada — every table, by vector (Web Data Service)", "هيئة الإحصاء الكندية — كل الجداول حسب رقم السلسلة")
STATCAN_SITE = "https://www150.statcan.gc.ca/n1/en/type/data"
STATCAN_BASE = "https://www150.statcan.gc.ca/t1/wds/rest"
STATCAN_POPULAR = {"v41690973": "Consumer Price Index, all-items (2002=100)", "v65201210": "GDP at basic prices, all industries (chained 2017 $)",
                   "v2062815": "Unemployment rate, 15 years and over (%)", "v62305752": "GDP at market prices, expenditure-based (chained 2017 $)",
                   "v1": "Population estimates, Canada (quarterly)", "v39079": "Bank rate (%)"}
_SCALAR = {0: "", 1: "tens", 2: "hundreds", 3: "thousands", 4: "tens of thousands", 5: "hundreds of thousands", 6: "millions",
           7: "tens of millions", 8: "hundreds of millions", 9: "billions"}


def statcan_vector(v) -> int:
    m = re.fullmatch(r"\s*[vV]?(\d{1,12})\s*", str(v))
    if not m:
        raise core.HubError(f"'{v}' is not a Statistics Canada vector (e.g. v41690973).")
    return int(m[1])


def parse_statcan(data_js: list, info_js: list | None = None) -> pd.DataFrame:
    info = {}
    for it in info_js or []:
        o = it.get("object") or {}
        if it.get("status") == "SUCCESS" and o.get("vectorId") is not None:
            info[int(o["vectorId"])] = o
    rows = []
    for it in data_js or []:
        o = it.get("object") or {}
        if it.get("status") != "SUCCESS" or not o:
            continue
        vid = int(o["vectorId"])
        meta = info.get(vid, {})
        title = meta.get("SeriesTitleEn") or STATCAN_POPULAR.get(f"v{vid}") or f"Vector v{vid}"
        for p in o.get("vectorDataPoint") or []:
            unit = _SCALAR.get(p.get("scalarFactorCode", meta.get("scalarFactorCode", 0)), "")
            rows.append({"series_id": f"v{vid}", "indicator": f"{title} (table {o.get('productId', '')})".replace(" (table )", ""),
                         "unit": unit, "date": pd.to_datetime(p.get("refPer"), errors="coerce"), "value": p.get("value")})
    df = pd.DataFrame(rows)
    if df.empty:
        return core.tidy([])
    for sid, g in df.groupby("series_id"):
        df.loc[g.index, "freq"] = _freq_from_dates(g["date"])
    df["period"] = [core.format_period(t, f) if pd.notna(t) else "" for t, f in zip(df["date"], df["freq"])]
    return core.tidy(df, source="Statistics Canada", dataset="Statistics Canada tables (WDS)", country="CAN", country_name="Canada")


def statcan_fetch(vectors, start=None, end=None, latest: int | None = None) -> tuple[pd.DataFrame, core.Fetch]:
    ids = [statcan_vector(v) for v in vectors]
    if not ids:
        raise core.HubError("Enter at least one vector number.")
    n = latest or max(12, (THIS_YEAR - int(start or 1990) + 1) * 12 + 12)
    data = core.http_post(f"{STATCAN_BASE}/getDataFromVectorsAndLatestNPeriods", json_body=[{"vectorId": i, "latestN": n} for i in ids],
                          timeout=90)
    try:
        info = core.http_post(f"{STATCAN_BASE}/getSeriesInfoFromVector", json_body=[{"vectorId": i} for i in ids], timeout=60)
    except core.HubError:
        info = []
    bad = [f"v{it.get('object', {}).get('vectorId', '?')}" for it in data if isinstance(it, dict) and it.get("status") != "SUCCESS"]
    df = _years(parse_statcan(data, info), start, end)
    if df.empty and bad:
        raise core.HubError(f"Statistics Canada did not find these vectors: {', '.join(bad)}.")
    cite = core.apa("Statistics Canada", THIS_YEAR, f"Data tables, vectors {', '.join('v' + str(i) for i in ids)}", STATCAN_SITE)
    return df, core.Fetch("Statistics Canada", "WDS", {"vectors": [f"v{i}" for i in ids], "start": start, "end": end}, cite,
                          url=f"{STATCAN_BASE}/getDataFromVectorsAndLatestNPeriods")


def probe_statcan() -> str:
    df, _ = statcan_fetch(["v41690973"], THIS_YEAR - 2, THIS_YEAR)
    return f"{len(df)} observations (CPI, v41690973)"


# ====================================================================================== IBGE (Brazil)
IBGE_NAME = ("IBGE Brazil — SIDRA aggregate tables (Brazil and its states)", "المعهد البرازيلي للجغرافيا والإحصاء — جداول SIDRA (البرازيل وولاياتها)")
IBGE_SITE = "https://sidra.ibge.gov.br"
IBGE_BASE = "https://servicodados.ibge.gov.br/api/v3/agregados"
IBGE_POPULAR = {"1737/63": "IPCA consumer prices — monthly change (%)", "1737/2266": "IPCA consumer prices — index (Dec 1993 = 100)",
                "5932/6561": "GDP at market prices — change vs previous quarter, seasonally adjusted (%)",
                "6381/4099": "Unemployment rate, PNAD Contínua (%)", "6579/9324": "Resident population estimate",
                "5938/37": "GDP of the states at current prices (R$ thousand)"}
IBGE_LEVELS = {"N1": ("Brazil", "البرازيل"), "N2": ("Major regions", "الأقاليم الكبرى"), "N3": ("States", "الولايات")}
_MISSING = {"-", "--", "...", "..", "X", "x", "", None}


def ibge_ref(code: str) -> tuple[int, int]:
    m = re.fullmatch(r"\s*(\d{1,6})\s*[/:.\-]\s*(\d{1,8})\s*", str(code))
    if not m:
        raise core.HubError(f"'{code}' is not an IBGE table/variable pair (e.g. 1737/63).")
    return int(m[1]), int(m[2])


def _ibge_periods(freq: str, start, end) -> str:
    a, b = int(start or 1990), int(end or THIS_YEAR)
    if freq.startswith("mens"):
        return f"{a}01-{b}12"
    if freq.startswith("trim"):
        return f"{a}01-{b}04"
    return f"{a}-{b}"


def _ibge_date(p: str, freq: str):
    p = str(p)
    if len(p) == 4:
        return pd.Timestamp(int(p), 1, 1), "A"
    if len(p) == 6 and freq.startswith("trim"):
        return pd.Timestamp(int(p[:4]), 3 * int(p[4:]) - 2, 1), "Q"
    if len(p) == 6:
        return pd.Timestamp(int(p[:4]), int(p[4:]), 1), "M"
    return pd.NaT, ""


def parse_ibge(js: list, table: int, freq: str = "anual", table_name: str = "") -> pd.DataFrame:
    rows = []
    for var in js or []:
        name, unit, vid = var.get("variavel", ""), var.get("unidade", ""), var.get("id", "")
        for res in var.get("resultados") or []:
            cats = []
            for cl in res.get("classificacoes") or []:
                cats += [str(v) for v in (cl.get("categoria") or {}).values()]
            label = name + (f" [{'; '.join(cats)}]" if cats else "")
            cat_ids = "".join(f".{k}" for cl in res.get("classificacoes") or [] for k in (cl.get("categoria") or {}))
            for s in res.get("series") or []:
                loc = s.get("localidade") or {}
                level = (loc.get("nivel") or {}).get("id", "N1")
                for per, v in (s.get("serie") or {}).items():
                    d, f = _ibge_date(per, freq)
                    rows.append({"series_id": f"{table}/{vid}{cat_ids}", "indicator": label, "unit": unit,
                                 "country": "BRA", "country_name": "Brazil" if level == "N1" else loc.get("nome", ""),
                                 "date": d, "freq": f, "period": core.format_period(d, f) if pd.notna(d) else str(per),
                                 "value": np.nan if v in _MISSING else pd.to_numeric(str(v).replace(",", "."), errors="coerce")})
    if not rows:
        return core.tidy([])
    return core.tidy(rows, source="IBGE", dataset=table_name or f"SIDRA table {table}")


def ibge_fetch(codes, level: str = "N1", start=None, end=None) -> tuple[pd.DataFrame, core.Fetch]:
    """codes: 'table/variable' pairs (several variables of one table may be given as separate pairs)."""
    if level not in IBGE_LEVELS:
        raise core.HubError("Level must be N1 (Brazil), N2 (major regions) or N3 (states).")
    pairs = [ibge_ref(c) for c in codes]
    if not pairs:
        raise core.HubError("Enter at least one table/variable pair.")
    out, urls = [], []
    for table in dict.fromkeys(t for t, _ in pairs):
        meta = core.http_get(f"{IBGE_BASE}/{table}/metadados", timeout=60)
        freq = str((meta.get("periodicidade") or {}).get("frequencia", "anual")).lower()
        vars_ = "|".join(str(v) for t, v in pairs if t == table)
        url = f"{IBGE_BASE}/{table}/periodos/{_ibge_periods(freq, start, end)}/variaveis/{vars_}"
        js = core.http_get(url, {"localidades": f"{level}[all]"}, timeout=120)
        out.append(parse_ibge(js, table, freq, meta.get("nome", "")))
        urls.append(url)
    df = _years(pd.concat(out, ignore_index=True), start, end) if out else core.tidy([])
    cite = core.apa("Instituto Brasileiro de Geografia e Estatística", THIS_YEAR,
                    f"SIDRA aggregate tables {', '.join(f'{t}/{v}' for t, v in pairs)}", IBGE_SITE)
    return df, core.Fetch("IBGE", "SIDRA", {"codes": [f"{t}/{v}" for t, v in pairs], "level": level, "start": start, "end": end}, cite,
                          url=urls[0] if urls else IBGE_BASE)


def probe_ibge() -> str:
    df, _ = ibge_fetch(["1737/63"], "N1", THIS_YEAR - 1, THIS_YEAR)
    return f"{len(df)} observations (IPCA, table 1737)"


# ====================================================================================== BLS (United States)
BLS_NAME = ("US Bureau of Labor Statistics — prices, jobs, wages, productivity", "مكتب إحصاءات العمل الأمريكي — الأسعار والوظائف والأجور والإنتاجية")
BLS_SITE = "https://www.bls.gov/data/"
BLS_KEY = "BLS_API_KEY (optional: 500 requests a day and 20 years per request instead of 25 and 10)"
BLS_POPULAR = {"CUUR0000SA0": "CPI-U, all items, US city average (1982-84=100)", "CUSR0000SA0L1E": "CPI-U, all items less food and energy, SA",
               "LNS14000000": "Unemployment rate, SA (%)", "CES0000000001": "All employees, total nonfarm, SA (thousands)",
               "CES0500000003": "Average hourly earnings, total private, SA ($)", "LNS11300000": "Labor force participation rate, SA (%)",
               "WPSFD4": "PPI final demand, SA", "PRS85006092": "Nonfarm business labor productivity, % change (quarterly, annual rate)",
               "CIU1010000000000I": "Employment Cost Index, total compensation, civilian (index)", "EIUIR": "Import price index, all imports"}


def _bls_period(year: str, per: str):
    y = int(year)
    if per.startswith("M") and per != "M13":
        return pd.Timestamp(y, int(per[1:]), 1), "M"
    if per.startswith("Q") and per[1:].isdigit() and 1 <= int(per[1:]) <= 4:
        return pd.Timestamp(y, 3 * int(per[1:]) - 2, 1), "Q"
    if per.startswith("S") and per[1:] in ("01", "02"):
        return pd.Timestamp(y, 1 if per == "S01" else 7, 1), "S"
    if per in ("A01", "M13"):
        return pd.Timestamp(y, 1, 1), "A"
    return pd.NaT, ""


def parse_bls(js: dict, annual_averages: bool = False) -> pd.DataFrame:
    if js.get("status") not in ("REQUEST_SUCCEEDED", None):
        raise core.HubError("BLS: " + "; ".join(js.get("message") or [str(js.get("status"))]))
    rows = []
    for s in (js.get("Results") or {}).get("series") or []:
        sid = s.get("seriesID", "")
        for o in s.get("data") or []:
            if o.get("period") == "M13" and not annual_averages:
                continue
            d, f = _bls_period(o.get("year", "0"), o.get("period", ""))
            if pd.isna(d):
                continue
            v = o.get("value")
            rows.append({"series_id": sid, "indicator": BLS_POPULAR.get(sid, f"BLS series {sid}"), "date": d, "freq": f,
                         "period": core.format_period(d, f), "value": np.nan if v in ("-", "", None) else v})
    if not rows:
        return core.tidy([])
    return core.tidy(rows, source="BLS", dataset="BLS Public Data API", country="USA", country_name="United States")


def bls_fetch(series, start=None, end=None) -> tuple[pd.DataFrame, core.Fetch]:
    ids = [str(s).strip().upper() for s in series if str(s).strip()]
    if not ids:
        raise core.HubError("Enter at least one BLS series ID.")
    key = _secret("BLS_API_KEY")
    span, cap = (20, 50) if key else (10, 25)
    url = f"https://api.bls.gov/publicAPI/{'v2' if key else 'v1'}/timeseries/data/"
    a, b = int(start or THIS_YEAR - 9), int(end or THIS_YEAR)
    out = []
    for i in range(0, len(ids), cap):
        for y0 in range(a, b + 1, span):
            body = {"seriesid": ids[i:i + cap], "startyear": str(y0), "endyear": str(min(b, y0 + span - 1))}
            if key:
                body["registrationkey"] = key
            out.append(parse_bls(core.http_post(url, json_body=body, headers={"Content-Type": "application/json"}, timeout=90)))
    df = pd.concat(out, ignore_index=True) if out else core.tidy([])
    df = df.drop_duplicates(["series_id", "date"]).reset_index(drop=True)
    cite = core.apa("U.S. Bureau of Labor Statistics", THIS_YEAR, f"Public Data API, series {', '.join(ids)}", BLS_SITE)
    return df, core.Fetch("BLS", "Public Data API", {"series": ids, "start": start, "end": end}, cite, url=url)


def probe_bls() -> str:
    df, _ = bls_fetch(["CUUR0000SA0"], THIS_YEAR - 1, THIS_YEAR)
    return f"{len(df)} observations (CPI-U)"


# ====================================================================================== ONS (United Kingdom)
ONS_NAME = ("UK Office for National Statistics — every time series, by CDID", "مكتب الإحصاءات الوطنية البريطاني — كل السلاسل الزمنية برمزها")
ONS_SITE = "https://www.ons.gov.uk"
ONS_BASE = "https://api.beta.ons.gov.uk/v1"
ONS_POPULAR = {"ABMI": "GDP, chained volume measures, SA (£m)", "IHYQ": "GDP quarter-on-quarter growth, CVM SA (%)",
               "D7G7": "CPI annual rate, all items (%)", "L55O": "CPIH annual rate (%)", "MGSX": "Unemployment rate, aged 16+, SA (%)",
               "LF24": "Employment rate, aged 16-64, SA (%)", "KAB9": "Average weekly earnings, total pay, whole economy (£)",
               "J5EK": "Retail sales index, volume, SA", "K222": "Index of production, SA", "BKTL": "Trade balance in goods and services (£m)"}
_ONS_MONTHS = {m: i + 1 for i, m in enumerate(["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"])}


def ons_uri(cdid: str) -> str:
    """'D7G7' or 'D7G7/MM23' → the series' URI on ons.gov.uk (found through the v1 search API)."""
    m = re.fullmatch(r"\s*([A-Za-z0-9]{4})\s*(?:[/:]\s*([A-Za-z0-9]{2,8}))?\s*", str(cdid))
    if not m:
        raise core.HubError(f"'{cdid}' is not an ONS series code (four characters, e.g. D7G7, optionally with its dataset: D7G7/MM23).")
    code, ds = m[1].lower(), (m[2] or "").lower()
    js = core.http_get(f"{ONS_BASE}/search", {"content_type": "timeseries", "cdids": code}, timeout=60)
    uris = [it.get("uri", "") for it in js.get("items") or [] if "/timeseries/" in it.get("uri", "")]
    if ds:
        uris = [u for u in uris if u.rstrip("/").endswith(f"/{ds}")] or uris
    if not uris:
        raise core.HubError(f"The ONS has no time series with the code {m[1].upper()}.")
    return uris[0]


def parse_ons(js: dict, freq: str = "auto") -> pd.DataFrame:
    desc = js.get("description") or {}
    cdid = (desc.get("cdid") or "").upper()
    title = desc.get("title") or ONS_POPULAR.get(cdid, cdid)
    unit = desc.get("unit") or ""
    sets = {"A": js.get("years") or [], "Q": js.get("quarters") or [], "M": js.get("months") or []}
    if freq == "auto":
        freq = next((f for f in ("M", "Q", "A") if sets[f]), "A")
    rows = []
    for o in sets.get(freq, []):
        try:
            y = int(o.get("year") or str(o.get("date", ""))[:4])
        except ValueError:
            continue
        if freq == "A":
            d = pd.Timestamp(y, 1, 1)
        elif freq == "Q":
            q = re.search(r"Q([1-4])", str(o.get("quarter") or o.get("date", "")))
            if not q:
                continue
            d = pd.Timestamp(y, 3 * int(q[1]) - 2, 1)
        else:
            mo = str(o.get("month") or str(o.get("date", ""))[5:])[:3].upper()
            if mo not in _ONS_MONTHS:
                continue
            d = pd.Timestamp(y, _ONS_MONTHS[mo], 1)
        v = o.get("value")
        rows.append({"series_id": cdid + (f"/{desc.get('datasetId')}" if desc.get("datasetId") else ""), "indicator": title, "unit": unit,
                     "date": d, "freq": freq, "period": core.format_period(d, freq),
                     "value": np.nan if v in ("", None, "-") else str(v).replace(",", "")})
    if not rows:
        return core.tidy([])
    return core.tidy(rows, source="ONS", dataset="ONS time series", country="GBR", country_name="United Kingdom")


def ons_fetch(cdids, freq: str = "auto", start=None, end=None) -> tuple[pd.DataFrame, core.Fetch]:
    codes = [c for c in cdids if str(c).strip()]
    if not codes:
        raise core.HubError("Enter at least one ONS series code (CDID).")
    out, urls = [], []
    for c in codes:
        uri = ons_uri(c)
        out.append(parse_ons(core.http_get(f"{ONS_BASE}/data", {"uri": uri}, timeout=90), freq))
        urls.append(ONS_SITE + uri)
    df = _years(pd.concat(out, ignore_index=True), start, end)
    cite = core.apa("Office for National Statistics", THIS_YEAR, f"Time series {', '.join(str(c).upper() for c in codes)}", ONS_SITE)
    return df, core.Fetch("ONS", "time series", {"cdids": [str(c).upper() for c in codes], "freq": freq, "start": start, "end": end}, cite,
                          url=urls[0])


def probe_ons() -> str:
    df, _ = ons_fetch(["D7G7"], "M", THIS_YEAR - 1, THIS_YEAR)
    return f"{len(df)} observations (CPI annual rate, D7G7)"
