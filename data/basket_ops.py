"""Data Basket operations (v2.4.1) — pure, testable functions behind the basket page.

Everything a researcher does between fetching data and estimating a model:

* **key detection and harmonisation** — find the country and time columns of any table (World Bank panel, a survey file
  with Arabic country names, a governorate-year sheet) and turn them into comparable keys: ISO3 codes from names, ISO2,
  M49 or ISO3; calendar years / quarters / months from dates, periods or plain years;
* **smart merge** with a diagnostic report (rows matched, keys present on one side only, duplicated keys that would
  multiply rows) — and merging several datasets in one step;
* **append** (stack datasets that share columns, with a source column), **reshape** long ↔ wide, **filter**, **select /
  rename** columns;
* **derived variables** computed within each panel unit when there is one: logs, differences, growth rates, log
  differences, lags, leads, ratios (per capita, shares), index numbers (base period = 100) and standardised scores;
* **project files** — the whole basket (data + citations + variable labels + fetch specifications) saved to one .zip and
  loaded back later, with no executable content (Parquet or CSV plus JSON, never pickle);
* **workbook export** of every dataset with its variables and sources.
"""
from __future__ import annotations

import io
import json
import re
import zipfile
from datetime import date

import numpy as np
import pandas as pd

from data.hub import countries as C

PROJECT_FORMAT = "aetheris-basket"
PROJECT_VERSION = 1
MAX_PROJECT_MB = 200          # uncompressed size accepted when loading a project file
MAX_DATASETS = 50

_COUNTRY_NAMES = ("iso3", "country_code", "countrycode", "country", "iso", "iso_code", "iso2", "m49", "reporter", "economy",
                  "country_name", "countryname", "nation", "state", "دولة", "الدولة", "البلد", "رمز_الدولة")
_TIME_NAMES = ("year", "date", "period", "time", "yr", "quarter", "month", "سنة", "السنة", "العام", "التاريخ", "الفترة")


# ====================================================================================== key detection
def _norm(s) -> str:
    return re.sub(r"[\s\-\.]+", "_", str(s).strip().lower())


def _country_share(s: pd.Series, n: int = 200) -> float:
    """Share of the (first n distinct) values that are recognised as a country."""
    vals = pd.Series(s.dropna().astype(str).str.strip().unique()[:n])
    vals = vals[vals.str.len() > 0]
    if vals.empty:
        return 0.0
    return float(vals.map(lambda v: bool(C.to_iso3(v))).mean())


def _is_year_like(s: pd.Series) -> bool:
    nn = s.dropna()
    v = pd.to_numeric(nn, errors="coerce").dropna()
    if len(v) == 0 or len(v) < 0.95 * len(nn):            # '2020' among '2020-Q3' values is a period, not a year column
        return False
    return bool(((v % 1 == 0) & v.between(1800, 2200)).mean() > 0.95)


def detect_keys(df: pd.DataFrame) -> dict:
    """{'country': column or None, 'time': column or None} — by name first, then by content."""
    cols = list(df.columns)
    normed = {c: _norm(c) for c in cols}
    country = time = None
    # names, in priority order (an ISO3 column beats a name column)
    for want in _COUNTRY_NAMES:
        hit = [c for c in cols if normed[c] == want]
        if hit and _country_share(df[hit[0]]) >= 0.5:
            country = hit[0]
            break
    if country is None:
        for c in cols:
            if (df[c].dtype == object or pd.api.types.is_string_dtype(df[c])) and _country_share(df[c]) >= 0.7:
                country = c
                break
    for want in _TIME_NAMES:
        hit = [c for c in cols if normed[c] == want]
        if hit:
            time = hit[0]
            break
    if time is None:
        for c in cols:
            if pd.api.types.is_datetime64_any_dtype(df[c]) or _is_year_like(df[c]):
                time = c
                break
    # a wide hub table has both `date` and `year`: the plain year is the friendlier key
    if time == "date" and "year" in cols:
        time = "year"
    return {"country": country, "time": time}


# ====================================================================================== harmonisation
def harmonise_country(s: pd.Series) -> pd.Series:
    """Names (English or Arabic), ISO2, M49 or ISO3 → ISO3; unrecognised values (regions, aggregates, governorates) are
    kept as they are, so a sub-national key still merges with itself."""
    cache: dict = {}

    def one(v):
        if pd.isna(v):
            return v
        k = str(v).strip()
        if k not in cache:
            cache[k] = C.to_iso3(k) or k
        return cache[k]
    return s.map(one)


def harmonise_time(s: pd.Series, freq: str = "A") -> pd.Series:
    """Dates, periods ('2020', '2020-Q3', '2020M11', '2020-01-31') or plain years → a comparable key at frequency
    `freq`: A → int year, Q → '2020Q3', M → '2020-11'."""
    from data.hub.core import parse_period
    if pd.api.types.is_datetime64_any_dtype(s):
        ts = pd.to_datetime(s)
    elif _is_year_like(s):
        ts = pd.to_datetime(pd.to_numeric(s, errors="coerce").astype("Int64").astype(str), format="%Y", errors="coerce")
    else:
        ts = pd.to_datetime(s.map(lambda v: parse_period(v)[0]), errors="coerce")
    if freq == "A":
        return ts.dt.year.astype("Int64")
    if freq == "Q":
        return ts.dt.to_period("Q").astype(str).where(ts.notna())
    return ts.dt.to_period("M").astype(str).where(ts.notna())


def _keyed(df: pd.DataFrame, country: str | None, time: str | None, freq: str) -> tuple[pd.DataFrame, list[str]]:
    d = df.copy()
    keys = []
    if country:
        d["_k_country"] = harmonise_country(d[country])
        keys.append("_k_country")
    if time:
        d["_k_time"] = harmonise_time(d[time], freq)
        keys.append("_k_time")
    return d, keys


# ====================================================================================== merge
def merge_report(left: pd.DataFrame, right: pd.DataFrame, lk: list[str], rk: list[str], how: str = "left") -> tuple[pd.DataFrame, dict]:
    """Merge on explicit key columns and report what happened. Keys are compared as text after trimming unless both sides
    are numeric. Columns of the right table that clash with the left get the suffix _2."""
    if len(lk) != len(rk) or not lk:
        raise ValueError("Choose the same number of key columns on both sides.")
    L, R = left.copy(), right.copy()
    lkeys, rkeys = [f"_m{i}" for i in range(len(lk))], [f"_m{i}" for i in range(len(rk))]
    for i, (a, b) in enumerate(zip(lk, rk)):
        la, rb = L[a], R[b]
        if not (pd.api.types.is_numeric_dtype(la) and pd.api.types.is_numeric_dtype(rb)):
            la, rb = la.astype(str).str.strip(), rb.astype(str).str.strip()
        L[lkeys[i]], R[rkeys[i]] = la, rb
    R = R.drop(columns=[b for b in rk if b in R.columns])  # the left table's key columns stay; right ones are redundant
    dup_l = int(L.duplicated(lkeys).sum())
    dup_r = int(R.duplicated(rkeys).sum())
    lk_set = set(map(tuple, L[lkeys].astype(str).values))
    rk_set = set(map(tuple, R[rkeys].astype(str).values))
    merged = L.merge(R, on=lkeys, how=how, suffixes=("", "_2"), indicator=True)
    report = {
        "rows_left": len(L), "rows_right": len(R), "rows_out": len(merged),
        "matched": int((merged["_merge"] == "both").sum()),
        "left_only": int((merged["_merge"] == "left_only").sum()),
        "right_only": int((merged["_merge"] == "right_only").sum()),
        "keys_left_only": sorted(lk_set - rk_set)[:50], "keys_right_only": sorted(rk_set - lk_set)[:50],
        "dup_left": dup_l, "dup_right": dup_r, "many_to_many": dup_l > 0 and dup_r > 0,
    }
    # restore readable key columns for rows coming only from the right table
    for i, a in enumerate(lk):
        if a in merged:
            merged[a] = merged[a].where(merged[a].notna(), merged[lkeys[i]])
    merged = merged.drop(columns=lkeys + ["_merge"])
    return merged, report


def smart_merge(left: pd.DataFrame, right: pd.DataFrame, how: str = "left", freq: str = "A",
                left_keys: dict | None = None, right_keys: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Merge two tables on country and/or time after harmonising both (ISO3 codes; years / quarters / months). The key
    columns are detected when not given. The right table's own key columns are dropped from the result."""
    lk = left_keys or detect_keys(left)
    rk = right_keys or detect_keys(right)
    use_c = bool(lk.get("country") and rk.get("country"))
    use_t = bool(lk.get("time") and rk.get("time"))
    if not (use_c or use_t):
        raise ValueError("No common country or time column was found: choose the key columns by hand.")
    L, keys = _keyed(left, lk["country"] if use_c else None, lk["time"] if use_t else None, freq)
    R, _ = _keyed(right, rk["country"] if use_c else None, rk["time"] if use_t else None, freq)
    drop_r = [c for c in (rk.get("country") if use_c else None, rk.get("time") if use_t else None) if c]
    # a wide hub table also carries country_name / date / year / quarter: keep them from the left side only
    drop_r += [c for c in ("country_name", "date", "year", "quarter", "country") if c in R.columns and c in L.columns]
    R = R.drop(columns=list(dict.fromkeys(c for c in drop_r if c in R.columns)))
    merged, rep = merge_report(L, R, keys, keys, how)
    if use_c and lk["country"] in merged:
        merged[lk["country"]] = merged[lk["country"]].where(merged[lk["country"]].notna(), merged.get("_k_country"))
    if use_t and lk["time"] in merged and "_k_time" in merged:
        merged[lk["time"]] = merged[lk["time"]].where(merged[lk["time"]].notna(), merged["_k_time"])
    merged = merged.drop(columns=[k for k in keys if k in merged])
    rep.update(keys_used={"left": {k: v for k, v in lk.items() if v}, "right": {k: v for k, v in rk.items() if v},
                          "country": use_c, "time": use_t, "freq": freq})
    return merged, rep


def merge_many(frames: list[pd.DataFrame], how: str = "outer", freq: str = "A") -> tuple[pd.DataFrame, list[dict]]:
    """Smart-merge a list of tables left to right; returns the result and one report per step."""
    if len(frames) < 2:
        raise ValueError("Choose at least two datasets.")
    out, reps = frames[0], []
    for f in frames[1:]:
        out, r = smart_merge(out, f, how=how, freq=freq)
        reps.append(r)
    return out, reps


# ====================================================================================== append / reshape / filter
def append(frames: dict[str, pd.DataFrame], source_col: str | None = "dataset") -> pd.DataFrame:
    """Stack datasets (union of columns, missing cells left empty), recording where each row came from."""
    parts = []
    for name, f in frames.items():
        g = f.copy()
        if source_col:
            g.insert(0, source_col, name)
        parts.append(g)
    return pd.concat(parts, ignore_index=True, sort=False)


def to_long(df: pd.DataFrame, id_cols: list[str], value_cols: list[str] | None = None,
            var_name: str = "variable", value_name: str = "value") -> pd.DataFrame:
    value_cols = value_cols or [c for c in df.columns if c not in id_cols]
    return df.melt(id_vars=id_cols, value_vars=value_cols, var_name=var_name, value_name=value_name)


def to_wide(df: pd.DataFrame, index: list[str], columns: str, values: str, agg: str = "first") -> pd.DataFrame:
    w = df.pivot_table(index=index, columns=columns, values=values, aggfunc=agg).reset_index()
    w.columns = [str(c) for c in w.columns]
    return w


_OPS = {"==", "!=", ">", ">=", "<", "<=", "in", "not in", "contains", "is missing", "not missing", "between"}


def filter_rows(df: pd.DataFrame, col: str, op: str, value=None) -> pd.DataFrame:
    """Keep the rows that satisfy one condition. `value` is a scalar, a list (in / not in) or a (lo, hi) pair (between)."""
    if op not in _OPS:
        raise ValueError(f"Unknown condition {op}")
    s = df[col]
    if op == "is missing":
        m = s.isna()
    elif op == "not missing":
        m = s.notna()
    elif op in ("in", "not in"):
        vals = [str(v) for v in (value if isinstance(value, (list, tuple, set)) else [value])]
        m = s.astype(str).isin(vals)
        m = ~m if op == "not in" else m
    elif op == "contains":
        m = s.astype(str).str.contains(str(value), case=False, regex=False, na=False)
    elif op == "between":
        lo, hi = value
        m = pd.to_numeric(s, errors="coerce").between(float(lo), float(hi))
    else:
        v = value
        if pd.api.types.is_numeric_dtype(s):
            v = float(value)
        m = {"==": s == v, "!=": s != v, ">": s > v, ">=": s >= v, "<": s < v, "<=": s <= v}[op]
    return df[m.fillna(False).astype(bool)].reset_index(drop=True)


def select_rename(df: pd.DataFrame, keep: list[str], rename: dict | None = None) -> pd.DataFrame:
    out = df[[c for c in keep if c in df.columns]].copy()
    rename = {k: v.strip() for k, v in (rename or {}).items() if v and v.strip() and k in out.columns}
    if len(set(rename.values()) | (set(out.columns) - set(rename))) < len(out.columns):
        raise ValueError("Two columns would get the same name.")
    return out.rename(columns=rename)


# ====================================================================================== derived variables
DERIVE = {
    "log": ("Natural log ln(x)", "اللوغاريتم الطبيعي ln(x)"),
    "log1p": ("ln(1 + x) (keeps zeros)", "ln(1 + x) (يحتفظ بالأصفار)"),
    "diff": ("First difference Δx", "الفرق الأول Δx"),
    "growth": ("Growth rate % (x_t / x_{t-1} − 1)", "معدل النمو % (x_t / x_{t-1} − 1)"),
    "dlog": ("Log difference Δln(x) × 100", "فرق اللوغاريتم Δln(x) × 100"),
    "lag": ("Lag x_{t-k}", "إبطاء x_{t-k}"),
    "lead": ("Lead x_{t+k}", "تقديم x_{t+k}"),
    "ratio": ("Ratio x / y (per capita, shares)", "النسبة x / y (نصيب الفرد، الحصص)"),
    "index": ("Index, base period = 100", "رقم قياسي، فترة الأساس = 100"),
    "zscore": ("Standardised score (x − mean) / sd", "الدرجة المعيارية (x − المتوسط) / الانحراف"),
}


def derive(df: pd.DataFrame, op: str, col: str, name: str | None = None, unit: str | None = None, time: str | None = None,
           other: str | None = None, k: int = 1, base=None, scale: float = 1.0) -> pd.DataFrame:
    """Add one derived variable. Time operations (diff, growth, dlog, lag, lead, index) are computed within each panel
    unit after sorting by time, so the first period of one country never borrows the last period of another."""
    if op not in DERIVE:
        raise ValueError(f"Unknown operation {op}")
    d = df.copy()
    x = pd.to_numeric(d[col], errors="coerce")
    name = name or f"{op}_{col}" + (f"_{other}" if op == "ratio" and other else "") + (f"_{k}" if op in ("lag", "lead") and k != 1 else "")
    if name in d.columns:
        raise ValueError(f"A column named '{name}' already exists.")
    order = d.index
    if op in ("diff", "growth", "dlog", "lag", "lead", "index"):
        if not time:
            raise ValueError("Choose the time column for this operation.")
        d = d.sort_values(([unit] if unit else []) + [time], kind="mergesort")
        x = pd.to_numeric(d[col], errors="coerce")
        g = x.groupby(d[unit], sort=False) if unit else None
        sh = (lambda s, n: g.shift(n)) if unit else (lambda s, n: s.shift(n))
        if op == "diff":
            v = x - sh(x, k)
        elif op == "growth":
            prev = sh(x, k)
            v = (x / prev.where(prev != 0) - 1) * 100
        elif op == "dlog":
            lx = np.log(x.where(x > 0))
            v = (lx - (lx.groupby(d[unit], sort=False).shift(k) if unit else lx.shift(k))) * 100
        elif op == "lag":
            v = sh(x, k)
        elif op == "lead":
            v = sh(x, -k)
        else:  # index
            if base is None:
                raise ValueError("Choose the base period.")
            at_base = d[time].astype(str) == str(base)
            b = x.where(at_base)
            bvals = b.groupby(d[unit], sort=False).transform("first") if unit else pd.Series(b.dropna().iloc[0] if b.notna().any() else np.nan, index=x.index)
            v = x / bvals.where(bvals != 0) * 100
        d[name] = v
        d = d.loc[order]
    elif op == "log":
        d[name] = np.log(x.where(x > 0))
    elif op == "log1p":
        d[name] = np.log1p(x.where(x > -1))
    elif op == "ratio":
        if not other:
            raise ValueError("Choose the denominator column.")
        y = pd.to_numeric(d[other], errors="coerce")
        d[name] = x / y.where(y != 0) * scale
    else:  # zscore
        if unit:
            gx = x.groupby(d[unit])
            d[name] = (x - gx.transform("mean")) / gx.transform("std")
        else:
            d[name] = (x - x.mean()) / x.std()
    return d


# ====================================================================================== project files
def _json_safe(o):
    if isinstance(o, dict):
        return {str(k): _json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [_json_safe(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (pd.Timestamp, date)):
        return o.isoformat()
    if o is None or isinstance(o, (str, int, float, bool)):
        return o
    return str(o)


def _to_bytes(df: pd.DataFrame) -> tuple[bytes, str]:
    d = df.copy()
    d.columns = [str(c) for c in d.columns]
    try:
        buf = io.BytesIO()
        d.to_parquet(buf, index=False)
        return buf.getvalue(), "parquet"
    except Exception:  # noqa: BLE001 - pyarrow missing or an exotic dtype: CSV keeps the values
        return d.to_csv(index=False).encode("utf-8"), "csv"


def save_project(datasets: dict, active: str | None = None, title: str = "") -> bytes:
    """datasets: {name: {"df": DataFrame, "source": str, "meta": dict}} → a .zip with a manifest, one data file per dataset
    (Parquet, or CSV when Parquet is unavailable) and no executable content."""
    buf = io.BytesIO()
    manifest = {"format": PROJECT_FORMAT, "version": PROJECT_VERSION, "saved": date.today().isoformat(), "title": title,
                "active": active, "datasets": []}
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for i, (name, entry) in enumerate(datasets.items()):
            raw, kind = _to_bytes(entry["df"])
            fname = f"data/{i:03d}.{kind}"
            z.writestr(fname, raw)
            manifest["datasets"].append({"name": name, "file": fname, "kind": kind, "source": entry.get("source", ""),
                                         "rows": int(entry["df"].shape[0]), "columns": int(entry["df"].shape[1]),
                                         "meta": _json_safe(entry.get("meta") or {})})
        z.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=1))
    return buf.getvalue()


def load_project(raw: bytes) -> tuple[dict, str | None, dict]:
    """A project .zip → ({name: {"df", "source", "meta"}}, active name, manifest). Rejects files that are not basket
    projects, that hold too many datasets or that would expand beyond MAX_PROJECT_MB."""
    try:
        z = zipfile.ZipFile(io.BytesIO(raw))
    except zipfile.BadZipFile as e:
        raise ValueError("This is not an Aetheris basket file (.zip).") from e
    with z:
        if sum(i.file_size for i in z.infolist()) > MAX_PROJECT_MB * 1024 * 1024:
            raise ValueError(f"The project expands beyond {MAX_PROJECT_MB} MB.")
        try:
            manifest = json.loads(z.read("manifest.json").decode("utf-8"))
        except KeyError as e:
            raise ValueError("This is not an Aetheris basket file: manifest.json is missing.") from e
        if manifest.get("format") != PROJECT_FORMAT:
            raise ValueError("This is not an Aetheris basket file.")
        if int(manifest.get("version", 0)) > PROJECT_VERSION:
            raise ValueError("This basket was saved by a newer version of the platform.")
        items = manifest.get("datasets", [])
        if len(items) > MAX_DATASETS:
            raise ValueError(f"A basket holds at most {MAX_DATASETS} datasets.")
        out = {}
        names = set(z.namelist())
        for it in items:
            f, kind = str(it.get("file", "")), it.get("kind")
            if f not in names or kind not in ("parquet", "csv") or not re.fullmatch(r"data/\d{3}\.(parquet|csv)", f):
                raise ValueError(f"Damaged entry in the basket file: {it.get('name')}")
            b = z.read(f)
            df = pd.read_parquet(io.BytesIO(b)) if kind == "parquet" else pd.read_csv(io.BytesIO(b))
            out[str(it["name"])] = {"df": df, "source": str(it.get("source", "")), "meta": it.get("meta") or {}}
    active = manifest.get("active") if manifest.get("active") in out else (next(iter(out)) if out else None)
    return out, active, manifest


# ====================================================================================== workbook
def _sheet(name: str, used: set) -> str:
    s = re.sub(r"[\[\]\:\*\?\/\\]", "_", str(name))[:28] or "data"
    base, i = s, 2
    while s.lower() in used:
        s = f"{base[:25]}_{i}"
        i += 1
    used.add(s.lower())
    return s


def basket_workbook(datasets: dict) -> bytes:
    """Every dataset on its own sheet, plus a contents sheet (rows, columns, source) and a sources sheet with every
    citation and variable label."""
    buf = io.BytesIO()
    used: set = {"contents", "sources", "variables"}
    contents, cites, labels = [], [], []
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        sheets = []
        for name, e in datasets.items():
            sh = _sheet(name, used)
            sheets.append((sh, name, e))
            contents.append({"sheet": sh, "dataset": name, "rows": e["df"].shape[0], "columns": e["df"].shape[1], "source": e.get("source", "")})
            meta = e.get("meta") or {}
            cites += [{"dataset": name, "citation": c} for c in meta.get("citations", [])]
            labels += [{"dataset": name, "variable": k, "description": v} for k, v in (meta.get("labels") or {}).items()]
        pd.DataFrame(contents).to_excel(xw, sheet_name="contents", index=False)
        for sh, _name, e in sheets:
            d = e["df"].copy()
            for c in d.columns:
                if isinstance(d[c].dtype, pd.DatetimeTZDtype):
                    d[c] = d[c].dt.tz_localize(None)
            d.to_excel(xw, sheet_name=sh, index=False)
        pd.DataFrame(labels or [{"dataset": "", "variable": "", "description": ""}]).to_excel(xw, sheet_name="variables", index=False)
        pd.DataFrame(cites or [{"dataset": "", "citation": ""}]).to_excel(xw, sheet_name="sources", index=False)
    return buf.getvalue()


# ====================================================================================== profile
def profile(df: pd.DataFrame) -> pd.DataFrame:
    """One row per column: type, non-missing count, missing %, distinct values, min / max (numeric) and an example."""
    rows = []
    for c in df.columns:
        s = df[c]
        num = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
        rows.append({"column": str(c), "type": "number" if num else ("date" if pd.api.types.is_datetime64_any_dtype(s) else "text"),
                     "non-missing": int(s.notna().sum()), "missing %": round(100 * s.isna().mean(), 1), "distinct": int(s.nunique()),
                     "min": s.min() if num and s.notna().any() else None, "max": s.max() if num and s.notna().any() else None,
                     "example": str(s.dropna().iloc[0])[:40] if s.notna().any() else ""})
    return pd.DataFrame(rows)
