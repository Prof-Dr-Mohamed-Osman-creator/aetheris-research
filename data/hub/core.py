"""Aetheris Data Hub — common layer for every international data connector (v1.14).

Every connector returns a *tidy* table with the same columns, so data from the World Bank, the IMF, the OECD, Eurostat,
DBnomics, FRED, UN Comtrade or a Trade Map file can be stacked, harmonised and turned into a panel in one step:

    source · dataset · series_id · indicator · unit · country (ISO3) · country_name · freq (A/Q/M/W/D) · period · date · value

plus free-form extra columns (partner, product, flow, …). Dates are parsed from every period notation the providers use
(2020, 2020-Q1, 2020Q1, 2020-01, 2020M01, 2020-W05, 2020-01-31, 2020S1), and each fetch carries an APA citation that
travels with the dataset into the Report Studio.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

TIDY = ["source", "dataset", "series_id", "indicator", "unit", "country", "country_name", "freq", "period", "date", "value"]
UA = "AetherisResearch/1.14 (+https://aetheris-research.streamlit.app; academic research platform)"
FREQ_LABEL = {"A": ("Annual", "سنوي"), "S": ("Semi-annual", "نصف سنوي"), "Q": ("Quarterly", "ربع سنوي"), "M": ("Monthly", "شهري"),
              "W": ("Weekly", "أسبوعي"), "D": ("Daily", "يومي"), "B": ("Business daily", "أيام العمل")}


class HubError(RuntimeError):
    """A provider error with a message the user can act on."""


# ====================================================================================== HTTP
def http_get(url: str, params: dict | None = None, headers: dict | None = None, timeout: int = 60, retries: int = 2,
             expect: str = "json"):
    """GET with a polite user agent, retries on 429/5xx and clear errors. expect: json | text | bytes."""
    import requests
    h = {"User-Agent": UA, "Accept-Encoding": "gzip, deflate"}
    h.update(headers or {})
    last = None
    for k in range(retries + 1):
        try:
            r = requests.get(url, params=params, headers=h, timeout=timeout)
        except requests.RequestException as e:          # network error
            last = e
            time.sleep(1.5 * (k + 1))
            continue
        if r.status_code in (429, 500, 502, 503, 504) and k < retries:
            time.sleep(2.0 * (k + 1))
            continue
        if r.status_code == 404:
            raise HubError(f"Not found at the provider (404): {r.url[:200]}")
        if r.status_code in (401, 403):
            raise HubError(f"Access refused by the provider ({r.status_code}). A (free) API key may be required.")
        if r.status_code >= 400:
            raise HubError(f"Provider error {r.status_code}: {r.text[:300]}")
        if expect == "json":
            try:
                return r.json()
            except ValueError as e:
                raise HubError(f"The provider did not return JSON: {r.text[:200]}") from e
        return r.content if expect == "bytes" else r.text
    raise HubError(f"Could not reach the provider: {last}")


def http_post(url: str, data: dict | None = None, json_body=None, headers: dict | None = None, timeout: int = 60):
    import requests
    h = {"User-Agent": UA}
    h.update(headers or {})
    try:
        r = requests.post(url, data=data, json=json_body, headers=h, timeout=timeout)
    except requests.RequestException as e:
        raise HubError(f"Could not reach the provider: {e}") from e
    if r.status_code in (400, 401, 403):
        raise HubError(f"Refused by the provider ({r.status_code}): check the account or key.")
    if r.status_code >= 400:
        raise HubError(f"Provider error {r.status_code}: {r.text[:300]}")
    return r.json()


def download(url: str, name: str, max_age_days: float = 30.0, max_mb: float = 600.0) -> str:
    """Stream a (large) file to the disk cache once and return its path; re-used for max_age_days."""
    import requests
    os.makedirs(_CACHE_DIR, exist_ok=True)
    path = os.path.join(_CACHE_DIR, name)
    if os.path.exists(path) and (time.time() - os.path.getmtime(path)) < max_age_days * 86400 and os.path.getsize(path) > 0:
        return path
    tmp = path + ".part"
    try:
        with requests.get(url, headers={"User-Agent": UA}, stream=True, timeout=300) as r:
            if r.status_code == 404:
                raise HubError(f"Not found at the provider (404): {url[:200]}")
            if r.status_code >= 400:
                raise HubError(f"Provider error {r.status_code} for {url[:200]}")
            got = 0
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
                    got += len(chunk)
                    if got > max_mb * 1e6:
                        raise HubError(f"The file is larger than {max_mb:.0f} MB; narrow the request at the provider instead.")
    except requests.RequestException as e:
        raise HubError(f"Could not reach the provider: {e}") from e
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    os.replace(tmp, path)
    return path


def cache_path(name: str) -> str:
    os.makedirs(_CACHE_DIR, exist_ok=True)
    return os.path.join(_CACHE_DIR, name)


# ====================================================================================== periods
_Q = re.compile(r"^(\d{4})[-\s]?Q([1-4])$", re.I)
_M = re.compile(r"^(\d{4})[-M]?(\d{2})$", re.I)
_W = re.compile(r"^(\d{4})-?W(\d{1,2})$", re.I)
_S = re.compile(r"^(\d{4})-?[SH]([12])$", re.I)
_Y = re.compile(r"^(\d{4})(?:-A1|A)?$")


def parse_period(p) -> tuple[pd.Timestamp | None, str]:
    """Period string → (timestamp at the start of the period, frequency code)."""
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return None, ""
    if isinstance(p, (pd.Timestamp, date)):
        return pd.Timestamp(p), "D"
    s = str(p).strip()
    if isinstance(p, (int, np.integer)) or _Y.match(s):
        return pd.Timestamp(int(s[:4]), 1, 1), "A"
    m = _Q.match(s)
    if m:
        return pd.Timestamp(int(m[1]), 3 * int(m[2]) - 2, 1), "Q"
    m = _S.match(s)
    if m:
        return pd.Timestamp(int(m[1]), 6 * int(m[2]) - 5, 1), "S"
    m = _W.match(s)
    if m:
        return pd.Timestamp(date.fromisocalendar(int(m[1]), max(1, int(m[2])), 1)), "W"
    m = _M.match(s)
    if m and 1 <= int(m[2]) <= 12 and len(s) in (6, 7):
        return pd.Timestamp(int(m[1]), int(m[2]), 1), "M"
    try:
        return pd.Timestamp(s), "D"
    except (ValueError, TypeError):
        return None, ""


def add_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Fill `date` and `freq` from `period` where missing."""
    if df.empty:
        return df
    parsed = df["period"].map(parse_period)
    if "date" not in df or df["date"].isna().all():
        df["date"] = [p[0] for p in parsed]
    fq = [p[1] for p in parsed]
    if "freq" not in df:
        df["freq"] = fq
    else:
        df["freq"] = [f if isinstance(f, str) and f else g for f, g in zip(df["freq"], fq)]
    df["date"] = pd.to_datetime(df["date"])
    return df


def tidy(rows, **const) -> pd.DataFrame:
    """Rows (list of dicts / DataFrame) + constants → a TIDY frame with parsed dates and numeric values."""
    df = pd.DataFrame(rows) if not isinstance(rows, pd.DataFrame) else rows.copy()
    for k, v in const.items():
        df[k] = v
    for c in TIDY:
        if c not in df:
            df[c] = np.nan if c in ("value", "date") else ""
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = add_dates(df)
    from data.hub import countries as C
    miss = df["country_name"].astype(str).isin(["", "nan", "None"]) & df["country"].astype(str).ne("")
    if miss.any():
        df.loc[miss, "country_name"] = df.loc[miss, "country"].map(lambda c: C.name(c, "en") or c)
    extra = [c for c in df.columns if c not in TIDY]
    return df[TIDY + extra].sort_values(["series_id", "country", "date"]).reset_index(drop=True)


# ====================================================================================== reshaping
def to_wide(df: pd.DataFrame, label: str = "series_id", index=("country", "country_name", "date")) -> pd.DataFrame:
    """Tidy → wide: one row per country × period, one column per series (the panel layout used by every wing); the
    column → indicator description map is in labels(df)."""
    if df.empty:
        return df
    d = df.copy()
    d["_col"] = d[label].where(d[label].astype(str).str.len() > 0, d["series_id"]).astype(str)
    idx = [i for i in index if i in d]
    w = d.pivot_table(index=idx, columns="_col", values="value", aggfunc="first").reset_index()
    w.columns.name = None
    if "date" in w:
        fq = df["freq"].mode().iat[0] if df["freq"].astype(str).str.len().gt(0).any() else ""
        if fq == "A":
            w.insert(w.columns.get_loc("date") + 1, "year", w["date"].dt.year)
        elif fq == "Q":
            w.insert(w.columns.get_loc("date") + 1, "quarter", w["date"].dt.to_period("Q").astype(str))
    return w


def labels(df: pd.DataFrame) -> dict:
    """{series_id: 'indicator (unit)'} for the variables of a wide table."""
    d = df.drop_duplicates("series_id")
    return {r.series_id: (r.indicator + (f" ({r.unit})" if r.unit else "")) for r in d.itertuples()}


def convert_frequency(df: pd.DataFrame, target: str, how: str = "mean") -> pd.DataFrame:
    """Aggregate (D/W/M/Q → lower frequency) a tidy frame by series and country.
    how: mean (rates, indices), sum (flows), last (stocks, end-of-period prices), first. Disaggregation to a higher
    frequency is done by linear interpolation of the period means (Denton-type benchmarking is in the forecasting wing)."""
    rule = {"A": "YS", "Q": "QS", "M": "MS", "W": "W-MON", "D": "D"}[target]
    order = "DWMQSA"
    out = []
    keys = [c for c in ("source", "dataset", "series_id", "indicator", "unit", "country", "country_name") if c in df]
    for k, g in df.groupby(keys, dropna=False):
        s = g.set_index("date")["value"].sort_index()
        src = g["freq"].iloc[0] or "A"
        if order.find(src) <= order.find(target) or src == target:
            r = getattr(s.resample(rule), how)()
            if how == "sum":
                cnt = s.resample(rule).count()
                r = r.where(cnt > 0)
        else:                                            # disaggregate
            r = s.resample(rule).asfreq().interpolate("time")
        r = r.dropna()
        o = pd.DataFrame({"date": r.index, "value": r.values})
        for kk, vv in zip(keys, k if isinstance(k, tuple) else (k,)):
            o[kk] = vv
        o["freq"] = target
        o["period"] = o["date"].map(lambda t: format_period(t, target))
        out.append(o)
    return tidy(pd.concat(out, ignore_index=True)) if out else df.iloc[0:0]


def format_period(t: pd.Timestamp, f: str) -> str:
    return {"A": f"{t.year}", "Q": f"{t.year}-Q{(t.month - 1) // 3 + 1}", "M": f"{t.year}-{t.month:02d}", "S": f"{t.year}-S{(t.month - 1) // 6 + 1}"}.get(
        f, t.strftime("%Y-%m-%d"))


def quality_report(df: pd.DataFrame) -> pd.DataFrame:
    """Coverage, first/last period, gaps and outliers (|robust z| > 5) per series × country."""
    rows = []
    for (sid, c), g in df.groupby(["series_id", "country"], dropna=False):
        g = g.sort_values("date")
        v = g["value"]
        med = v.median()
        mad = (v - med).abs().median() * 1.4826
        z = (v - med) / mad if mad and np.isfinite(mad) else v * 0
        fq = g["freq"].iloc[0]
        expected = None
        if len(g) > 1 and fq in ("A", "Q", "M"):
            step = {"A": 12, "Q": 3, "M": 1}[fq]
            span = (g["date"].iloc[-1].year - g["date"].iloc[0].year) * 12 + g["date"].iloc[-1].month - g["date"].iloc[0].month
            expected = span // step + 1
        rows.append({"series_id": sid, "indicator": g["indicator"].iloc[0], "country": c, "freq": fq, "first": g["period"].iloc[0],
                     "last": g["period"].iloc[-1], "observations": int(v.notna().sum()),
                     "missing in span": (expected - int(v.notna().sum())) if expected else np.nan,
                     "outliers (|z|>5)": int((np.abs(z) > 5).sum())})
    return pd.DataFrame(rows)


# ====================================================================================== citations & specs
@dataclass
class Fetch:
    """What was fetched, so a dataset can be refreshed from its source and cited."""
    source: str
    dataset: str
    params: dict
    citation: str
    retrieved: str = field(default_factory=lambda: date.today().isoformat())
    url: str = ""

    def to_json(self) -> str:
        return json.dumps(self.__dict__, ensure_ascii=False, default=str)


def apa(author: str, year: str | int, title: str, url: str, retrieved: str | None = None, publisher: str | None = None) -> str:
    r = retrieved or date.today().isoformat()
    pub = f" {publisher}." if publisher and publisher != author else ""
    return f"{author}. ({year}). {title} [Data set].{pub} Retrieved {r}, from {url}"


# ====================================================================================== cache (per process)
_CACHE_DIR = os.environ.get("AETHERIS_DATA_CACHE", os.path.join(os.path.expanduser("~"), ".cache", "aetheris_data"))


def disk_cache(name: str, maker, max_age_days: float = 7.0):
    """Cache a JSON-serialisable catalogue on disk (catalogues are large and change slowly)."""
    os.makedirs(_CACHE_DIR, exist_ok=True)
    p = os.path.join(_CACHE_DIR, name + ".json")
    if os.path.exists(p) and (time.time() - os.path.getmtime(p)) < max_age_days * 86400:
        try:
            return json.load(open(p, encoding="utf-8"))
        except Exception:  # noqa: BLE001
            pass
    obj = maker()
    try:
        json.dump(obj, open(p, "w", encoding="utf-8"), ensure_ascii=False)
    except Exception:  # noqa: BLE001
        pass
    return obj


def simplify_breakdowns(df: pd.DataFrame, code_col: str = "_code", tags_col: str = "_tags", names: dict | None = None) -> pd.DataFrame:
    """Series ids like CODE[BTSX|YEARSUNDER5|TOTL]: drop the breakdown parts that are the same in every row of a code,
    so a column reads MDG_0000000007 (or MDG_0000000007[Q1] when only the wealth quintile varies). v2.4.1."""
    if df.empty or code_col not in df:
        return df
    out = df.copy()
    sid, ind = [], []
    for code, g in out.groupby(code_col, sort=False):
        parts = g[tags_col].map(lambda t: list(t) if isinstance(t, (list, tuple)) else [])
        width = max((len(p) for p in parts), default=0)
        keep = [j for j in range(width) if parts.map(lambda p: p[j] if j < len(p) else "").nunique() > 1]
        label = (names or {}).get(code, code)
        for i, p in parts.items():
            tag = "|".join(p[j] for j in keep if j < len(p))
            sid.append((i, code + (f"[{tag}]" if tag else "")))
            ind.append((i, label + (f" [{tag}]" if tag else "")))
    out.loc[[i for i, _ in sid], "series_id"] = [v for _, v in sid]
    out.loc[[i for i, _ in ind], "indicator"] = [v for _, v in ind]
    return out.drop(columns=[code_col, tags_col])
