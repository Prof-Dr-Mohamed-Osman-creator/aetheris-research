"""International trade: UN Comtrade (bilateral merchandise and services trade by HS / SITC / BEC product, annual and
monthly, every reporting country since 1962), WITS (World Bank: trade indicators and tariffs — applied, MFN,
preferential), and an importer for files exported from ITC Trade Map.

Trade Map (trademap.org) has no public API and its terms do not allow automated downloads, so the platform reads the
Excel / text files a user exports from Trade Map; the same underlying data (UN Comtrade + national sources) can be
pulled directly through the Comtrade connector.
"""
from __future__ import annotations

import io
import os
import re

import numpy as np
import pandas as pd

from data.hub import core
from data.hub import countries as C

COMTRADE = "https://comtradeapi.un.org"
WITS = "https://wits.worldbank.org/API/V1/SDMX/V21"
NAME = ("Trade: UN Comtrade · WITS (tariffs) · Trade Map files", "التجارة: UN Comtrade · WITS (التعريفات) · ملفات Trade Map")
KEY = "COMTRADE_API_KEY (optional: without it, the public preview returns up to 500 records per query)"
DOMAINS = ("trade",)
FLOWS = {"X": ("Exports", "الصادرات"), "M": ("Imports", "الواردات"), "RX": ("Re-exports", "إعادة التصدير"), "RM": ("Re-imports", "إعادة الاستيراد")}
_HS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hs_codes.csv")


def hs_codes(level: int | None = None) -> pd.DataFrame:
    """HS 2-digit chapters and 4-digit headings (descriptions in English)."""
    d = pd.read_csv(_HS, dtype=str)
    return d if level is None else d[d["level"] == str(level)].reset_index(drop=True)


def search(q: str, limit: int = 200) -> pd.DataFrame:
    d = hs_codes()
    m = pd.Series(True, index=d.index)
    for w in q.lower().split():
        m &= (d["hscode"] + " " + d["description"]).str.lower().str.contains(w, regex=False)
    d = d[m].head(limit)
    return pd.DataFrame({"source": "comtrade", "id": "HS " + d["hscode"], "name": d["description"], "dataset": "UN Comtrade (HS)",
                         "freq": "A/M", "unit": "US$", "note": "HS level " + d["level"], "dataset_id": d["hscode"]})


# ---------------------------------------------------------------------------------------------- Comtrade
def _key():
    k = os.environ.get("COMTRADE_API_KEY")
    if not k:
        try:
            import streamlit as st
            k = st.session_state.get("comtrade_key") or st.secrets.get("COMTRADE_API_KEY")
        except Exception:  # noqa: BLE001
            k = None
    return k or None


def comtrade(reporters, partners=("WLD",), products=("TOTAL",), years=(2022,), flow: str = "X", freq: str = "A",
             classification: str = "HS", api_key: str | None = None, months=None) -> tuple[pd.DataFrame, core.Fetch]:
    """Merchandise trade. reporters / partners: ISO3 codes ('WLD' = world); products: HS codes or 'TOTAL', 'AG2' (all
    chapters), 'AG4', 'AG6'; years: list; freq 'A' or 'M' (months as 1–12 when monthly)."""
    key = api_key or _key()
    rc = ",".join(C.m49(r).lstrip("0") or "0" for r in reporters)
    pc = ",".join("0" if p in ("WLD", "World", "0") else (C.m49(p).lstrip("0") or "0") for p in partners)
    if freq == "M":
        per = ",".join(f"{y}{m:02d}" for y in years for m in (months or range(1, 13)))
    else:
        per = ",".join(str(y) for y in years)
    params = {"reporterCode": rc, "partnerCode": pc, "period": per, "cmdCode": ",".join(products), "flowCode": flow,
              "includeDesc": "true"}
    if key:
        url = f"{COMTRADE}/data/v1/get/C/{freq}/{classification}"
        js = core.http_get(url, params, headers={"Ocp-Apim-Subscription-Key": key}, timeout=120)
    else:
        url = f"{COMTRADE}/public/v1/preview/C/{freq}/{classification}"
        js = core.http_get(url, params, timeout=120)
    if js.get("error"):
        raise core.HubError(f"UN Comtrade: {js['error']}")
    rows = js.get("data") or []
    df = comtrade_to_tidy(rows)
    cite = core.apa("United Nations", pd.Timestamp.today().year, "UN Comtrade Database: merchandise trade by commodity", "https://comtradeplus.un.org",
                    publisher="United Nations Statistics Division")
    meta = {"reporters": list(reporters), "partners": list(partners), "products": list(products), "years": list(years), "flow": flow, "freq": freq,
            "truncated (no key, 500-record preview)": (not key) and len(rows) >= 500}
    return df, core.Fetch("comtrade", "UN Comtrade", meta, cite, url=url)


def comtrade_to_tidy(rows: list) -> pd.DataFrame:
    out = []
    for r in rows:
        iso = r.get("reporterISO") or C.iso3_from_m49(r.get("reporterCode"))
        partner = r.get("partnerISO") or ("WLD" if str(r.get("partnerCode")) == "0" else C.iso3_from_m49(r.get("partnerCode")))
        period = str(r.get("period") or r.get("refYear"))
        if len(period) == 6:
            period = f"{period[:4]}-{period[4:]}"
        flow = r.get("flowCode", "")
        cmd = str(r.get("cmdCode", ""))
        out.append({"source": "UN Comtrade", "dataset": "Comtrade " + str(r.get("classificationCode", "HS")),
                    "series_id": f"{flow}.{cmd}.{partner}", "indicator": f"{FLOWS.get(flow, (flow,))[0]} — {r.get('cmdDesc') or cmd}"
                    + (f" → {r.get('partnerDesc') or partner}" if partner != "WLD" else " (world)"),
                    "unit": "US$", "country": iso if iso and iso != "W00" else "", "country_name": r.get("reporterDesc", ""), "period": period,
                    "value": r.get("primaryValue"), "partner": partner, "partner_name": r.get("partnerDesc", ""), "product": cmd,
                    "product_name": r.get("cmdDesc", ""), "flow": flow, "net_weight_kg": r.get("netWgt"), "quantity": r.get("qty"),
                    "quantity_unit": r.get("qtyUnitAbbr", "")})
    return core.tidy(out)


# ---------------------------------------------------------------------------------------------- WITS
WITS_INDICATORS = {
    "tradestats-trade": {"XPRT-TRD-VL": "Exports (US$ thousand)", "MPRT-TRD-VL": "Imports (US$ thousand)",
                         "XPRT-PRTNR-SHR": "Export partner share (%)", "MPRT-PRTNR-SHR": "Import partner share (%)",
                         "XPRT-PRDCT-SHR": "Export product share (%)", "MPRT-PRDCT-SHR": "Import product share (%)",
                         "NMBR-XPRT-PRDCT": "Number of exported products", "NMBR-XPRT-PRTNR": "Number of export partners"},
    "tradestats-tariff": {"AHS-SMPL-AVRG": "Applied tariff, simple average (%)", "AHS-WGHTD-AVRG": "Applied tariff, weighted average (%)",
                          "MFN-SMPL-AVRG": "MFN tariff, simple average (%)", "MFN-WGHTD-AVRG": "MFN tariff, weighted average (%)",
                          "AHS-DTY-FR-SHR": "Duty-free imports share (%)", "AHS-MAX-RT": "Maximum applied tariff (%)"},
}


def wits(datasource: str, reporter: str, years, partner: str = "wld", product: str = "all", indicator: str = "XPRT-TRD-VL") -> tuple[pd.DataFrame, core.Fetch]:
    """WITS trade statistics and tariffs (SDMX). reporter / partner: ISO3 or 'wld'; product: 'all', 'Total', a WITS
    product group (e.g. 'Food', 'Fuels', 'Manufactures', '01-05_Animal') or an HS code."""
    from data.hub import sdmx
    frames = []
    for y in years:
        url = f"{WITS}/datasource/{datasource}/reporter/{reporter.lower()}/year/{y}/partner/{partner.lower()}/product/{product}/indicator/{indicator}"
        js = core.http_get(url, {"format": "JSON"}, timeout=120)
        raw = sdmx.parse_sdmx_json(js)
        frames.append(raw)
    raw = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if raw.empty:
        return core.tidy([]), None
    lab = WITS_INDICATORS.get(datasource, {}).get(indicator, indicator)
    out = pd.DataFrame({"source": "WITS", "dataset": datasource, "series_id": indicator + "." + raw.get("PARTNER", pd.Series("", index=raw.index)).astype(str)
                        + "." + raw.get("PRODUCTCODE", pd.Series("", index=raw.index)).astype(str),
                        "indicator": lab, "unit": "", "country": raw.get("REPORTER", reporter).map(lambda c: C.to_iso3(c) or "") if "REPORTER" in raw else C.to_iso3(reporter),
                        "country_name": "", "period": raw.get("TIME_PERIOD"), "value": raw["OBS_VALUE"],
                        "partner": raw.get("PARTNER", ""), "product": raw.get("PRODUCTCODE", "")})
    cite = core.apa("World Bank", pd.Timestamp.today().year, f"World Integrated Trade Solution (WITS): {lab}", "https://wits.worldbank.org")
    return core.tidy(out), core.Fetch("wits", datasource, {"reporter": reporter, "years": list(years), "partner": partner, "product": product,
                                                          "indicator": indicator}, cite, url=WITS)


# ---------------------------------------------------------------------------------------------- Trade Map
_VAL = re.compile(r"(?i)(?:(exported|imported|export|import|trade balance)\w*\s+)?(?:value|quantity)?\s*(?:in\s+)?((?:19|20)\d{2}(?:[-\s]?(?:M|Q)?\d{1,2})?)")


def _ragged(data: bytes, sep: str) -> pd.DataFrame:
    """Delimited text whose title lines have fewer fields than the table (Trade Map text exports)."""
    for enc in ("utf-8-sig", "utf-16", "cp1252", "latin-1"):
        try:
            txt = data.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    import csv
    rows = list(csv.reader(io.StringIO(txt), delimiter=sep))
    width = max((len(r) for r in rows), default=0)
    if width < 2:
        raise ValueError("not delimited")
    return pd.DataFrame([r + [""] * (width - len(r)) for r in rows], dtype=str)


def _read_any(data: bytes, name: str) -> list[pd.DataFrame]:
    """Trade Map exports are .xls (often HTML or tab-separated text inside), .xlsx or .txt."""
    tries = []
    bio = io.BytesIO(data)
    if name.lower().endswith((".xlsx", ".xlsm")):
        tries.append(lambda: list(pd.read_excel(bio, header=None, sheet_name=None).values()))
    tries += [lambda: list(pd.read_excel(io.BytesIO(data), header=None, sheet_name=None).values()),
              lambda: pd.read_html(io.BytesIO(data), header=None),
              lambda: [_ragged(data, "\t")], lambda: [_ragged(data, ";")], lambda: [_ragged(data, ",")]]
    for t in tries:
        try:
            out = [f for f in t() if f is not None and f.shape[1] >= 2]
            if out:
                return out
        except Exception:  # noqa: BLE001
            continue
    raise core.HubError("Could not read the file. Export from Trade Map as Excel or text (tab-delimited).")


def read_trademap(data: bytes, name: str = "trademap.xls", reporter: str | None = None) -> tuple[pd.DataFrame, core.Fetch]:
    """Parse a Trade Map export (products × years, partners × years, or time series) into the tidy layout."""
    sheets = _read_any(data, name)
    best = None
    for raw in sheets:
        raw = raw.astype(str).replace({"nan": "", "None": ""})
        title = " ".join(raw.iloc[:6].fillna("").astype(str).values.ravel())
        hdr = None
        for i in range(min(40, len(raw))):
            cells = [str(c) for c in raw.iloc[i].tolist()]
            if sum(bool(_VAL.search(c) and re.search(r"(?:19|20)\d{2}", c)) for c in cells) >= 1 and \
               any(re.search(r"(?i)code|label|product|importers|exporters|partner|countr", c) for c in cells):
                hdr = i
                break
        if hdr is None:
            continue
        df = raw.iloc[hdr + 1:].copy()
        df.columns = [str(c).strip() for c in raw.iloc[hdr]]
        best = (df, title)
        break
    if best is None:
        raise core.HubError("No Trade Map table found (expected columns like 'Exported value in 2021').")
    df, title = best
    unit = "US$ thousand"
    m = re.search(r"(?i)unit\s*:\s*([^\n|]+?)(?:\s{2,}|$)", title)
    if m:
        unit = m.group(1).strip()
    label_cols = [c for c in df.columns if re.search(r"(?i)code|label|importers|exporters|partner|countr|product", c) and not re.search(r"(?:19|20)\d{2}", c)]
    val_cols = [c for c in df.columns if re.search(r"(?:19|20)\d{2}", c)]
    code_col = next((c for c in label_cols if re.search(r"(?i)code", c)), None)
    prod_col = next((c for c in label_cols if re.search(r"(?i)product label|label", c)), None)
    part_col = next((c for c in label_cols if re.search(r"(?i)importers|exporters|partner|countr", c)), None)
    rows = []
    flow_default = "X" if re.search(r"(?i)export", title + " ".join(val_cols)) else ("M" if re.search(r"(?i)import", title + " ".join(val_cols)) else "")
    for _, r in df.iterrows():
        partner_name = str(r.get(part_col, "")).strip() if part_col else ""
        prod = str(r.get(code_col, "")).strip().lstrip("'") if code_col else ""
        pname = str(r.get(prod_col, "")).strip() if prod_col else ""
        if not (partner_name or prod or pname):
            continue
        for c in val_cols:
            mm = re.search(r"((?:19|20)\d{2})(?:[-\s]?(M|Q)?(\d{1,2}))?", c)
            period = mm.group(1) + (f"-{mm.group(2) or 'M'}{int(mm.group(3)):02d}".replace("-M", "-") if mm.group(3) else "")
            flow = "X" if re.search(r"(?i)export", c) else ("M" if re.search(r"(?i)import", c) else flow_default)
            kind = "quantity" if re.search(r"(?i)quantit", c) else ("balance" if re.search(r"(?i)balance", c) else "value")
            v = str(r[c]).replace(",", "").replace(" ", "").strip()
            val = pd.to_numeric(v, errors="coerce")
            iso = C.to_iso3(partner_name) if partner_name else ""
            rows.append({"source": "ITC Trade Map (file)", "dataset": "Trade Map export", "series_id": f"{flow}.{kind}.{prod or pname}.{iso or partner_name}",
                         "indicator": f"{FLOWS.get(flow, (flow or 'Trade',))[0]} {kind} — {pname or prod or 'all products'}" + (f" — {partner_name}" if partner_name else ""),
                         "unit": unit if kind == "value" else "", "country": (reporter or "") if partner_name else (reporter or ""),
                         "country_name": "", "period": period, "value": val, "partner": iso or ("WLD" if re.match(r"(?i)world", partner_name) else ""),
                         "partner_name": partner_name, "product": prod, "product_name": pname, "flow": flow})
    out = core.tidy(rows)
    out = out[out["value"].notna()].reset_index(drop=True)
    cite = core.apa("International Trade Centre", pd.Timestamp.today().year, "Trade Map: trade statistics for international business development",
                    "https://www.trademap.org", publisher="ITC, calculations based on UN COMTRADE and national statistics")
    return out, core.Fetch("trademap", "Trade Map file", {"file": name, "reporter": reporter}, cite, url="https://www.trademap.org")


def probe() -> str:
    df, f = comtrade(["EGY"], ["WLD"], ["TOTAL"], [2022], "X")
    return f"{len(df)} records (Egypt total exports 2022" + (", preview mode)" if not _key() else ")")


def probe_wits() -> str:
    df, _ = wits("tradestats-trade", "usa", [2020], "wld", "Total", "XPRT-TRD-VL")
    return f"{len(df)} observations (US exports, WITS)"


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan
