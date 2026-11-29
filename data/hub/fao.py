"""FAOSTAT — food and agriculture statistics for 245+ countries and territories since 1961 (v1.14 phase 2).

Two routes to the same data:
* bulk files (no account): FAO publishes every domain as a normalised CSV inside a zip
  (https://bulks-faostat.fao.org/production/…, listed in datasets_E.json). The zip is downloaded once, converted to a
  compact Parquet file (codes + values) and a small label table, and every later query reads only the rows it needs.
* the FAOSTAT API (free account): https://faostatservices.fao.org/api/v1 with a bearer token from POST /auth/login
  (username / password form) — used for the largest domains (bilateral trade matrix, …) and when the researcher has
  credentials in Streamlit Secrets (FAOSTAT_USER / FAOSTAT_PASSWORD) or for this session.

Bulk columns (normalised files): Area Code, Area Code (M49), Area, Item Code, [Item Code (CPC)], Item, Element Code,
Element, Year Code, Year, [Months Code, Months], Unit, Value, Flag, [Note]. M49 codes are written with a leading
apostrophe ("'076"). Area codes ≥ 5000 are FAO regional aggregates.
"""
from __future__ import annotations

import io
import os
import re
import zipfile

import numpy as np
import pandas as pd

from data.hub import core
from data.hub import countries as C

BULK = "https://bulks-faostat.fao.org/production"
API = "https://faostatservices.fao.org/api/v1"
SITE = "https://www.fao.org/faostat/en/#data"
BULK_MAX_MB = 130          # larger domains (trade matrix, …) go through the API
CORE_DOMAINS = ["QCL", "QI", "QV", "PP", "CP", "RL", "RFN", "RP", "RFB", "EI", "ET", "GT", "GCE", "EM", "FBS", "SCL",
                "TCL", "OA", "MK", "IG", "CS", "FS", "LC", "EK", "ES"]
_MONTHS = {m: i for i, m in enumerate(["January", "February", "March", "April", "May", "June", "July", "August",
                                         "September", "October", "November", "December"], 1)}


# ---------------------------------------------------------------------------------------------- catalogue
def catalogue() -> pd.DataFrame:
    js = core.disk_cache("fao_datasets", lambda: core.http_get(f"{BULK}/datasets_E.json"), max_age_days=3)
    ds = js["Datasets"]["Dataset"] if isinstance(js, dict) and "Datasets" in js else js
    rows = []
    for d in ds:
        size = str(d.get("FileSize", "0")).upper()
        mb = float(re.sub(r"[^\d.]", "", size) or 0) / (1024 if "KB" in size else 1)
        rows.append({"code": d["DatasetCode"], "name": d.get("DatasetName", ""), "updated": str(d.get("DateUpdate", ""))[:10],
                     "rows": d.get("FileRows", ""), "mb": round(mb, 1), "url": d.get("FileLocation", ""),
                     "description": d.get("DatasetDescription", ""), "topic": d.get("Topic", "")})
    df = pd.DataFrame(rows)
    df["core"] = df["code"].isin(CORE_DOMAINS)
    return df.sort_values(["core", "name"], ascending=[False, True]).reset_index(drop=True)


def search(q: str) -> pd.DataFrame:
    cat = catalogue()
    hay = (cat["code"] + " " + cat["name"] + " " + cat["description"]).str.lower()
    m = pd.Series(True, index=cat.index)
    for w in q.lower().split():
        m &= hay.str.contains(w, regex=False)
    return pd.DataFrame({"source": "fao", "id": cat.loc[m, "code"], "name": cat.loc[m, "name"], "dataset": "FAOSTAT",
                         "unit": "", "note": cat.loc[m, "updated"].map(lambda u: f"updated {u}")})


# ---------------------------------------------------------------------------------------------- bulk → parquet
def _read_member(raw: zipfile.ZipFile) -> tuple[str, str]:
    names = [n for n in raw.namelist() if n.lower().endswith(".csv")]
    main = [n for n in names if "all_data" in n.lower() and "normalized" in n.lower()] or \
           [n for n in names if not re.search(r"flag|areacode|itemcode|elements|symbol", n.lower())] or names
    with raw.open(main[0]) as f:
        head = f.read(1 << 20)
    try:
        head.decode("utf-8")
        enc = "utf-8"
    except UnicodeDecodeError:
        enc = "latin-1"
    return main[0], enc


def _m49(v) -> str:
    return str(v).strip().lstrip("'").zfill(3) if str(v).strip() not in ("", "nan") else ""


def prepare(code: str, progress=None) -> str:
    """Download and convert one domain; returns the parquet path (cached for 30 days)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    out = core.cache_path(f"fao_{code}.parquet")
    lab = core.cache_path(f"fao_{code}_labels.parquet")
    if os.path.exists(out) and os.path.exists(lab) and (pd.Timestamp.now().timestamp() - os.path.getmtime(out)) < 30 * 86400:
        return out
    cat = catalogue().set_index("code")
    if code not in cat.index:
        raise core.HubError(f"Unknown FAOSTAT domain {code}")
    if cat.loc[code, "mb"] > BULK_MAX_MB:
        raise core.HubError(f"FAOSTAT {code} is {cat.loc[code, 'mb']:.0f} MB: use the FAOSTAT API route (free account) for this domain.")
    if progress:
        progress(0.05, f"Downloading FAOSTAT {code} ({cat.loc[code, 'mb']:.0f} MB, once)…")
    zpath = core.download(cat.loc[code, "url"], f"fao_{code}.zip", max_age_days=30, max_mb=BULK_MAX_MB * 1.2)
    labels: dict = {}
    writer = None
    try:
        with zipfile.ZipFile(zpath) as z:
            member, enc = _read_member(z)
            with z.open(member) as f:
                reader = pd.read_csv(io.TextIOWrapper(f, encoding=enc), dtype=str, chunksize=200_000, keep_default_na=False)
                for i, ch in enumerate(reader):
                    if progress:
                        progress(min(0.1 + 0.04 * i, 0.9), f"Converting FAOSTAT {code}… {(i + 1) * 200_000:,} rows")
                    ch.columns = [c.strip() for c in ch.columns]
                    t = _chunk(ch, labels)
                    tab = pa.Table.from_pandas(t, preserve_index=False)
                    if writer is None:
                        writer = pq.ParquetWriter(out + ".part", tab.schema, compression="zstd")
                    writer.write_table(tab.cast(writer.schema))
    finally:
        if writer is not None:
            writer.close()
    if writer is None:
        raise core.HubError(f"FAOSTAT {code}: the bulk file has no data rows")
    os.replace(out + ".part", out)
    pd.DataFrame([{"kind": k[0], "code": k[1], "label": v} for k, v in labels.items()]).to_parquet(lab, index=False)
    try:
        os.remove(zpath)                                        # keep only the compact copy
    except OSError:
        pass
    return out


def _chunk(ch: pd.DataFrame, labels: dict) -> pd.DataFrame:
    col = {c.lower(): c for c in ch.columns}

    def g(*names):
        for n in names:
            if n.lower() in col:
                return ch[col[n.lower()]]
        return pd.Series([""] * len(ch), index=ch.index)

    area, item, elem = g("Area Code"), g("Item Code"), g("Element Code")
    m49 = g("Area Code (M49)", "M49 Code").map(_m49)
    for kind, codes, names in (("area", area, g("Area")), ("item", item, g("Item")), ("element", elem, g("Element"))):
        for c, n in zip(codes.unique(), pd.Series(names.values, index=codes.values).groupby(level=0).first().reindex(codes.unique())):
            labels.setdefault((kind, str(c)), str(n))
    unit = g("Unit")
    for (e, i, u) in pd.DataFrame({"e": elem, "i": item, "u": unit}).drop_duplicates().itertuples(index=False):
        labels.setdefault(("unit", f"{i}|{e}"), u)
    for a, m in pd.DataFrame({"a": area, "m": m49}).drop_duplicates().itertuples(index=False):
        labels.setdefault(("m49", str(a)), m)
    year = g("Year")
    months = g("Months")
    mcode = months.map(lambda m: _MONTHS.get(str(m).strip(), 0))
    return pd.DataFrame({
        "area": pd.to_numeric(area, errors="coerce").fillna(-1).astype("int32"),
        "item": item.astype(str),
        "element": pd.to_numeric(elem, errors="coerce").fillna(-1).astype("int32"),
        "year": year.astype(str).str[:9],
        "month": mcode.astype("int8"),
        "value": pd.to_numeric(g("Value"), errors="coerce").astype("float64"),
        "flag": g("Flag").astype(str)})


def labels(code: str) -> pd.DataFrame:
    prepare(code)
    return pd.read_parquet(core.cache_path(f"fao_{code}_labels.parquet"))


def dimensions(code: str) -> dict:
    """{'item': {code: label}, 'element': {...}, 'area': {...}, 'unit': {'item|element': unit}, 'm49': {...}}."""
    lab = labels(code)
    return {k: dict(zip(g["code"].astype(str), g["label"].astype(str))) for k, g in lab.groupby("kind")}


def area_iso3(dims: dict) -> dict:
    """FAO area code → ISO3 (via M49, then the name); '' for regional aggregates."""
    out = {}
    for a, name in dims.get("area", {}).items():
        iso = ""
        try:
            if int(a) < 5000:
                iso = C.iso3_from_m49(dims.get("m49", {}).get(a, "")) or C.to_iso3(name)
        except ValueError:
            pass
        out[a] = iso or ""
    return out


def fetch_bulk(code: str, items=None, elements=None, countries=None, start=None, end=None, aggregates: bool = False,
               progress=None) -> tuple[pd.DataFrame, core.Fetch]:
    import pyarrow.parquet as pq
    path = prepare(code, progress)
    dims = dimensions(code)
    iso = area_iso3(dims)
    filters = []
    if items:
        filters.append(("item", "in", [str(i) for i in items]))
    if elements:
        filters.append(("element", "in", [int(e) for e in elements]))
    if countries:
        want = set(countries)
        areas = [int(a) for a, i in iso.items() if i in want]
        if aggregates:
            areas += [int(a) for a in iso if not iso[a] and int(a) >= 5000]
        filters.append(("area", "in", areas or [-99]))
    elif not aggregates:
        filters.append(("area", "<", 5000))
    t = pq.read_table(path, filters=filters or None).to_pandas()
    y = pd.to_numeric(t["year"].str[:4], errors="coerce")
    if start:
        t = t[y >= int(start)]
    if end:
        t = t[y.loc[t.index] <= int(end)]
    if t.empty:
        return core.tidy([]), None
    cat = catalogue().set_index("code")
    dname = cat.loc[code, "name"] if code in cat.index else code
    monthly = (t["month"] > 0).any()
    a = t["area"].astype(str)
    d = pd.DataFrame({
        "source": "FAOSTAT", "dataset": dname,
        "series_id": code + "_" + t["item"] + "_" + t["element"].astype(str),
        "indicator": t["item"].map(dims.get("item", {})).fillna(t["item"]) + " — " + t["element"].astype(str).map(dims.get("element", {})).fillna(""),
        "unit": (t["item"] + "|" + t["element"].astype(str)).map(dims.get("unit", {})).fillna(""),
        "country": a.map(iso).fillna(""), "country_name": a.map(dims.get("area", {})).fillna(a),
        "period": np.where(t["month"] > 0, t["year"].str[:4] + "-" + t["month"].astype(int).astype(str).str.zfill(2), t["year"].str[:4]) if monthly else t["year"].str[:4],
        "value": t["value"].values, "flag": t["flag"].values, "fao_area": a.values, "item_code": t["item"].values,
        "element_code": t["element"].values})
    df = core.tidy(d)
    cite = core.apa("Food and Agriculture Organization of the United Nations", pd.Timestamp.today().year,
                    f"FAOSTAT: {dname} [{code}]", SITE)
    return df, core.Fetch("fao", code, {"items": list(items or []), "elements": list(elements or []), "countries": list(countries or []),
                                        "start": start, "end": end, "route": "bulk"}, cite, url=cat.loc[code, "url"] if code in cat.index else BULK)


# ---------------------------------------------------------------------------------------------- API (account)
def credentials():
    import streamlit as st
    u = st.session_state.get("fao_user") or os.environ.get("FAOSTAT_USER", "")
    p = st.session_state.get("fao_password") or os.environ.get("FAOSTAT_PASSWORD", "")
    if not (u and p):
        try:
            u = u or st.secrets.get("FAOSTAT_USER", "")
            p = p or st.secrets.get("FAOSTAT_PASSWORD", "")
        except Exception:  # noqa: BLE001
            pass
    return u, p


_TOKEN: dict = {}


def token() -> str:
    import time
    u, p = credentials()
    if not (u and p):
        raise core.HubError("The FAOSTAT API needs a free FAOSTAT account (username and password).")
    t = _TOKEN.get(u)
    if t and t[1] > time.time() + 60:
        return t[0]
    js = core.http_post(f"{API}/auth/login", data={"username": u, "password": p})
    res = js.get("AuthenticationResult") or {}
    if not res.get("AccessToken"):
        raise core.HubError("FAOSTAT login returned no token.")
    _TOKEN[u] = (res["AccessToken"], time.time() + float(res.get("ExpiresIn", 3600)))
    return res["AccessToken"]


def _api(path: str, params: dict | None = None):
    return core.http_get(f"{API}/en{path}", params, headers={"Authorization": f"Bearer {token()}", "Accept": "application/json"}, timeout=180)


def api_codes(code: str, dim: str) -> dict:
    js = _api(f"/codes/{dim}/{code}")
    rows = js.get("data", []) if isinstance(js, dict) else js
    return {str(r["code"]): r.get("label", "") for r in rows if isinstance(r, dict) and "code" in r}


def fetch_api(code: str, items=None, elements=None, countries=None, start=None, end=None) -> tuple[pd.DataFrame, core.Fetch]:
    """FAOSTAT API query (filter codes for elements — the codes listed by /codes/element/{domain})."""
    areas = api_codes(code, "area")
    want = set(countries or [])
    acodes = [a for a, n in areas.items() if C.to_iso3(n.split(">")[0].strip()) in want] if want else []
    params = {"show_codes": "true", "show_unit": "true", "show_flags": "true", "null_values": "false", "output_type": "objects",
              "area_cs": "ISO3"}
    if acodes:
        params["area"] = ",".join(acodes)
    if items:
        params["item"] = ",".join(map(str, items))
    if elements:
        params["element"] = ",".join(map(str, elements))
    if start or end:
        params["year"] = ",".join(str(y) for y in range(int(start or 1961), int(end or pd.Timestamp.today().year) + 1))
    js = _api(f"/data/{code}/", params)
    rows = js.get("data", []) if isinstance(js, dict) else js
    out = []
    for r in rows:
        k = {c.lower(): v for c, v in r.items()}
        a_iso = str(k.get("area code (iso3)", "") or "")
        name = str(k.get("area", ""))
        mon = _MONTHS.get(str(k.get("months", "")).strip(), 0)
        yr = str(k.get("year", ""))[:4]
        out.append({"source": "FAOSTAT", "dataset": code,
                    "series_id": f"{code}_{k.get('item code', k.get('item', ''))}_{k.get('element code', k.get('element', ''))}",
                    "indicator": f"{k.get('item', '')} — {k.get('element', '')}", "unit": k.get("unit", ""),
                    "country": a_iso if len(a_iso) == 3 else C.to_iso3(name), "country_name": name,
                    "period": f"{yr}-{mon:02d}" if mon else yr, "value": k.get("value"), "flag": k.get("flag", "")})
    df = core.tidy(out)
    cite = core.apa("Food and Agriculture Organization of the United Nations", pd.Timestamp.today().year, f"FAOSTAT [{code}]", SITE)
    return df, core.Fetch("fao", code, {"items": list(items or []), "elements": list(elements or []), "countries": list(countries or []),
                                        "start": start, "end": end, "route": "api"}, cite, url=f"{API}/en/data/{code}")


def probe() -> str:
    cat = catalogue()
    return f"{len(cat)} FAOSTAT domains listed (bulk catalogue)"


def is_ready(code: str) -> bool:
    return os.path.exists(core.cache_path(f"fao_{code}.parquet")) and os.path.exists(core.cache_path(f"fao_{code}_labels.parquet"))
