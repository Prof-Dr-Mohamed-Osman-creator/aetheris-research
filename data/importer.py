"""Smart importer for official tables (v2.4.2) — pure, testable functions behind the basket's import page.

National statistics offices, ministries and central banks publish most of their data as spreadsheets made for reading,
not for analysis: a title and a unit above the table, one or two header rows (often merged cells), years or fiscal years
across the columns, footnotes and the source below, Arabic-Indic digits, thousands separators, '..' or '-' for missing
values and footnote marks on the numbers. This module turns such a sheet — as published, for any country and in Arabic
or English — into an analysis-ready table:

* reads CSV / TSV / TXT (UTF-8 or Windows-1256) and every sheet of an Excel workbook (.xlsx, .xls);
* finds the title lines, the header row(s), the end of the data and the notes / source lines below it;
* reads the period of each header: years, '2019م', 'عام 2019', fiscal years ('2019/2020', '2019/20'), quarters
  ('Q1 2020', 'الربع الأول 2020'), months (English and Arabic month names), and marks provisional figures;
* tells the layout apart — periods across the columns (wide), a period column (long), periods in the rows with countries
  across the columns — and the role of each label column (country, governorate / region, indicator, unit);
* matches country names (English and Arabic, official long forms) to ISO3 codes and keeps what does not match as written;
* cleans every value (Arabic digits, separators, negative numbers in brackets, '%', footnote marks, missing-value marks),
  keeps the values as published (no rescaling) and records the unit;
* returns a long table and a panel (unit × period, one column per indicator) with a report of what was read.
"""
from __future__ import annotations

import csv
import io
import re
import unicodedata

import numpy as np
import pandas as pd

from data.hub import countries as C

MAX_MB = 50
MAX_ROWS = 200_000
SCAN_ROWS = 40                  # rows searched for the header

_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "0123456789" * 2)
MISSING = {"", "-", "--", "–", "—", "..", "...", "…", ".", "n.a", "n.a.", "na", "n/a", "nan", "none", "null", "x", "*", ":", "(x)",
           "غ.م", "غ م", "غير متاح", "غير متوفر", "لا يوجد", "لايوجد", "-*", "(-)", "…."}
_NOTE_START = re.compile(r"^\s*(\*|\(\d+\)|\d+\)|source|sources|note|notes|المصدر|المصادر|مصدر|ملاحظة|ملاحظات|ملحوظة|تنويه|"
                         r"\(\*\)|footnote|n\.b|\.\.\s*=|-\s*=)", re.I)
_PROVISIONAL = re.compile(r"(\*+|\(\s*[pe]\s*\)|\bprov|\bprel|\bestim|أولي|مبدئي|تقديري|مؤقت|متوقع|مستهدف|\(\s*[أم]\s*\))", re.I)
_UNIT_WORDS = re.compile(r"(مليون|مليار|ألف|الف|جنيه|دولار|ريال|درهم|دينار|ليرة|يورو|نسبة|%|٪|طن|كجم|كيلو|هكتار|فدان|نسمة|فرد|"
                         r"بالمائة|في المائة|ميجاوات|كيلووات|برميل|متر|million|billion|thousand|bn|mn|us\$|\$|egp|sar|usd|eur|"
                         r"percent|per cent|tons?|tonnes?|kg|hectares?|persons?|people|index|mw|gwh|barrels?)", re.I)
_UNIT_PREFIX = re.compile(r"^\s*(unit|units|الوحدة|وحدة القياس|القيمة|القيم|الأرقام|value|values|figures)\s*[:：]?\s*", re.I)
_SUB_HINT = re.compile(r"(محافظ|governorate|province|state|region|إقليم|اقليم|ولاية|منطقة|مدينة|city|district|مركز|county|"
                       r"departamento|municipal|emirate|إمارة|امارة|wilaya)", re.I)
_UNIT_COL = re.compile(r"^(unit|units|الوحدة|وحدة القياس|وحدة)$", re.I)
_TOTAL = re.compile(r"^(total|grand total|الإجمالي|الاجمالي|الجملة|المجموع|إجمالي|اجمالي|الجمهورية|إجمالي الجمهورية|جملة)$", re.I)

_AR_MONTHS = {"يناير": 1, "فبراير": 2, "مارس": 3, "أبريل": 4, "ابريل": 4, "إبريل": 4, "مايو": 5, "يونيو": 6, "يونية": 6, "يوليو": 7,
              "يولية": 7, "أغسطس": 8, "اغسطس": 8, "سبتمبر": 9, "أكتوبر": 10, "اكتوبر": 10, "نوفمبر": 11, "ديسمبر": 12,
              "كانون الثاني": 1, "شباط": 2, "آذار": 3, "اذار": 3, "نيسان": 4, "أيار": 5, "ايار": 5, "حزيران": 6, "تموز": 7, "آب": 8,
              "اب": 8, "أيلول": 9, "ايلول": 9, "تشرين الأول": 10, "تشرين الاول": 10, "تشرين الثاني": 11, "كانون الأول": 12, "كانون الاول": 12,
              "جانفي": 1, "فيفري": 2, "أفريل": 4, "افريل": 4, "ماي": 5, "جوان": 6, "جويلية": 7, "أوت": 8, "اوت": 8}
_EN_MONTHS = {m: i + 1 for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}
_AR_QUARTERS = {"الأول": 1, "الاول": 1, "الثاني": 2, "الثالث": 3, "الرابع": 4}

ROLES = ("country", "region", "indicator", "unit", "ignore")


# ====================================================================================== reading
def _decode(raw: bytes) -> str:
    for enc in ("utf-8-sig", "cp1256", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def read_tables(raw: bytes, filename: str) -> dict[str, pd.DataFrame]:
    """Every sheet of the file, as published: no header, every cell as read (object dtype)."""
    if len(raw) > MAX_MB * 1024 * 1024:
        raise ValueError(f"The file is larger than {MAX_MB} MB.")
    ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    if ext in ("xlsx", "xlsm", "xls"):
        try:
            sheets = pd.read_excel(io.BytesIO(raw), sheet_name=None, header=None, dtype=object,
                                   engine="xlrd" if ext == "xls" else "openpyxl")
        except Exception as e:  # noqa: BLE001 - a damaged or protected workbook
            raise ValueError(f"The workbook could not be read ({type(e).__name__}): save it again as .xlsx and retry.") from e
    elif ext in ("csv", "tsv", "txt", ""):
        text = _decode(raw)
        sample = text[:8192]
        if ext == "tsv":
            sep = "\t"
        else:
            try:
                sep = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
            except csv.Error:
                sep = ","
        rows = list(csv.reader(io.StringIO(text), delimiter=sep))
        width = max((len(r) for r in rows), default=0)
        sheets = {"data": pd.DataFrame([r + [None] * (width - len(r)) for r in rows], dtype=object)}
    elif ext == "pdf":
        from data.pdf_reader import pdf_tables
        sheets = pdf_tables(raw)
    else:
        raise ValueError("Upload an Excel (.xlsx, .xls), PDF or text (.csv, .tsv, .txt) file.")
    out = {}
    for name, df in sheets.items():
        df = df.replace(r"^\s*$", np.nan, regex=True).dropna(how="all").dropna(axis=1, how="all")
        if not df.empty:
            df = df.head(MAX_ROWS).reset_index(drop=True)
            df.columns = range(df.shape[1])
            out[str(name)] = df
    if not out:
        raise ValueError("The file has no data.")
    return out


# ====================================================================================== cells
def clean_text(v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    s = unicodedata.normalize("NFKC", str(v)).translate(_DIGITS).replace("‏", "").replace("‎", "")
    return re.sub(r"\s+", " ", s).strip()


def to_number(v) -> float:
    """A published cell → float (NaN for missing-value marks and text)."""
    if v is None or isinstance(v, bool):
        return np.nan
    if isinstance(v, (int, float, np.integer, np.floating)):
        return float(v)
    s = clean_text(v).replace("٬", ",").replace("٫", ".").replace(" ", "").replace(" ", "")
    if s.lower() in MISSING:
        return np.nan
    neg = False
    if re.fullmatch(r"\(.*\)", s):
        neg, s = True, s[1:-1]
    s = re.sub(r"(\*+|\(\d\)|[a-zA-Z]{1,2}|[¹²³⁴⁵⁶⁷⁸⁹⁰]+|[%٪])$", "", s)           # footnote marks, %, 'p' / 'e' flags
    s = re.sub(r"^[%٪]", "", s)
    if re.fullmatch(r"[-+−]?\d{1,3}(,\d{3})+(\.\d+)?", s):
        s = s.replace(",", "")
    elif re.fullmatch(r"[-+−]?\d{1,3}(\.\d{3})+,\d+", s):           # 1.234,5 (European)
        s = s.replace(".", "").replace(",", ".")
    elif re.fullmatch(r"[-+−]?\d+,\d+", s):
        s = s.replace(",", ".")
    s = s.replace("−", "-")
    try:
        x = float(s)
    except ValueError:
        return np.nan
    return -x if neg else x


def parse_period(v, fiscal: str = "end"):
    """A header or cell → {'label', 'year', 'freq', 'date', 'provisional'} or None.
    freq: A (year), FY (fiscal year; `year` is its ending year unless fiscal='start'), Q, M."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, pd.Timestamp) or hasattr(v, "year") and hasattr(v, "month") and not isinstance(v, (int, float)):
        ts = pd.Timestamp(v)
        return {"label": f"{ts.year}-{ts.month:02d}", "year": ts.year, "freq": "M", "date": ts.to_period("M").to_timestamp(),
                "provisional": False}
    if isinstance(v, (int, float, np.integer, np.floating)):
        if float(v).is_integer() and 1800 <= v <= 2200:
            y = int(v)
            return {"label": str(y), "year": y, "freq": "A", "date": pd.Timestamp(y, 1, 1), "provisional": False}
        return None
    raw = clean_text(v)
    if not raw or len(raw) > 40:
        return None
    prov = bool(_PROVISIONAL.search(raw))
    s = _PROVISIONAL.sub(" ", raw)
    s = re.sub(r"\(\s*\d\s*\)|[¹²³⁴⁵⁶⁷⁸⁹⁰]", " ", s)
    fy = bool(re.search(r"(fiscal|\bfy|مالي|مالية)", s, re.I))
    s = re.sub(r"(fiscal year|السنة المالية|العام المالي|\bfy|\byear\b|\byr\b|\bسنة\b|\bالسنة\b|\bالعام\b|\bعام\b)", " ", s, flags=re.I)
    s = re.sub(r"(?<=\d)\s*[مه]\b", " ", s)                              # 2019م / 1440هـ marks
    s = re.sub(r"\s+", " ", s).strip(" .:-")
    m = re.fullmatch(r"(\d{4})", s)
    if m and 1800 <= int(m[1]) <= 2200:
        y = int(m[1])
        return {"label": f"FY{y}" if fy else str(y), "year": y, "freq": "FY" if fy else "A", "date": pd.Timestamp(y, 1, 1),
                "provisional": prov}
    m = re.fullmatch(r"(\d{4})\s*[/\\\-–]\s*(\d{2}|\d{4})", s)
    if m:
        a, b = int(m[1]), int(m[2])
        b = (a // 100) * 100 + b if b < 100 else b
        if b == a + 1 or (b % 100 == 0 and a % 100 == 99):
            y = b if fiscal == "end" else a
            return {"label": f"{a}/{b}", "year": y, "freq": "FY", "date": pd.Timestamp(y, 1, 1), "provisional": prov}
        return None
    m = re.fullmatch(r"(\d{4})\s*[-\s]?\s*[qQ]\s*([1-4])", s) or re.fullmatch(r"[qQ]\s*([1-4])\s*[-\s/]?\s*(\d{4})", s)
    if m:
        y, q = (int(m[1]), int(m[2])) if len(m[1]) == 4 else (int(m[2]), int(m[1]))
        return {"label": f"{y}Q{q}", "year": y, "freq": "Q", "date": pd.Timestamp(y, 3 * q - 2, 1), "provisional": prov}
    m = re.fullmatch(r"(?:الربع|ربع)\s+(\S+)\s*(?:من|لعام|عام)?\s*(\d{4})", s)
    if m and m[1] in _AR_QUARTERS:
        y, q = int(m[2]), _AR_QUARTERS[m[1]]
        return {"label": f"{y}Q{q}", "year": y, "freq": "Q", "date": pd.Timestamp(y, 3 * q - 2, 1), "provisional": prov}
    m = re.fullmatch(r"(\d{4})\s*[-/mM]\s*(\d{1,2})", s)
    if m and 1 <= int(m[2]) <= 12:
        y, mo = int(m[1]), int(m[2])
        return {"label": f"{y}-{mo:02d}", "year": y, "freq": "M", "date": pd.Timestamp(y, mo, 1), "provisional": prov}
    m = re.fullmatch(r"([A-Za-z]{3,9})\.?\s*[-\s/]?\s*(\d{4})", s)
    if m and m[1][:3].lower() in _EN_MONTHS:
        y, mo = int(m[2]), _EN_MONTHS[m[1][:3].lower()]
        return {"label": f"{y}-{mo:02d}", "year": y, "freq": "M", "date": pd.Timestamp(y, mo, 1), "provisional": prov}
    m = re.fullmatch(r"(\D+?)\s*(\d{4})", s)
    if m and m[1].strip(" -/") in _AR_MONTHS:
        y, mo = int(m[2]), _AR_MONTHS[m[1].strip(" -/")]
        return {"label": f"{y}-{mo:02d}", "year": y, "freq": "M", "date": pd.Timestamp(y, mo, 1), "provisional": prov}
    return None


def unit_from(text: str) -> str:
    """The unit written in a title, a note or a column / row label: '(بالمليون جنيه)', 'Unit: US$ million', 'GDP (%)'."""
    t = clean_text(text)
    if not t:
        return ""
    m = _UNIT_PREFIX.match(t)
    if m and _UNIT_WORDS.search(t[m.end():]):
        return t[m.end():].strip(" ()[]:")[:60]
    for part in reversed(re.findall(r"[(\[]([^()\[\]]{1,60})[)\]]", t)):
        if _UNIT_WORDS.search(part):
            return part.strip()
    return ""


_TABLE_NO = re.compile(r"^\s*(جدول|الجدول|table|tab\.|شكل|figure)\s*(رقم|no\.?|number)?\s*[(\[]?\s*[\w\-.\/]*\d[\w\-.\/]*\s*[)\]]?\s*[:.\-–]?\s*", re.I)


def title_name(t: str) -> str:
    """A title line as a variable name: no table number, no unit."""
    t = clean_text(t)
    if _UNIT_PREFIX.match(t) and unit_from(t):
        return ""
    return re.sub(r"^[(\[]\s*[)\]]$", "", _strip_unit(_TABLE_NO.sub("", t)).strip(" :.-–")).strip()


def _strip_unit(label: str) -> str:
    u = unit_from(label)
    return re.sub(r"\s*[(\[]\s*" + re.escape(u) + r"\s*[)\]]\s*", " ", label).strip() if u else label


# ====================================================================================== analysis
def _row_kinds(raw: pd.DataFrame) -> list[dict]:
    kinds = []
    for _, row in raw.iterrows():
        cells = [v for v in row.tolist() if clean_text(v)]
        nums = [v for v in cells if not np.isnan(to_number(v)) and parse_period(v) is None]
        per = [v for v in cells if parse_period(v) is not None]
        kinds.append({"n": len(cells), "num": len(nums), "per": len(per), "text": len(cells) - len(nums) - len(per),
                      "first": clean_text(cells[0]) if cells else ""})
    return kinds


def analyse(raw: pd.DataFrame, fiscal: str = "end") -> dict:
    """Find the table inside a sheet and propose how to read it. Returns a plan (see `build`)."""
    kinds = _row_kinds(raw)
    n = len(kinds)
    # first data row: the first row (after a possible header) with numbers in at least two cells, or one number next to a label
    first_data = None
    for i in range(min(n, SCAN_ROWS + 20)):
        k = kinds[i]
        if (k["num"] >= 2 or (k["num"] >= 1 and k["n"] >= 2)) and i > 0:
            first_data = i
            break
    if first_data is None:          # a long table whose first rows are already data (e.g. year + values, no header)
        first_data = next((i for i, k in enumerate(kinds) if k["n"] >= 2), 0)
    # header block: the consecutive multi-cell non-data rows just above the first data row (at most two)
    header_rows, top = 0, first_data
    j = first_data - 1
    while j >= 0 and header_rows < 2 and kinds[j]["n"] >= 2 and kinds[j]["num"] == 0:
        header_rows += 1
        top = j
        j -= 1
    if header_rows == 0 and first_data > 0 and kinds[first_data - 1]["n"] >= 1 and kinds[first_data - 1]["num"] == 0:
        header_rows, top = 1, first_data - 1        # a single-label header row (e.g. only the period columns are labelled)
    # rows of a period-only line that sit between a label header and the data belong to the header too
    title = [kinds[i]["first"] for i in range(top) if kinds[i]["n"] >= 1]
    # end of data: first row (after the data starts) that is a note, or two empty-of-numbers rows in a row
    end = n
    for i in range(first_data, n):
        k = kinds[i]
        if k["num"] == 0 and k["n"] <= 2 and _NOTE_START.match(k["first"]):
            end = i
            break
    notes = [kinds[i]["first"] for i in range(end, n) if kinds[i]["n"] >= 1]
    unit = next((u for u in (unit_from(t) for t in title + notes) if u), "")
    source = next((t for t in notes if re.match(r"^\s*(source|sources|المصدر|المصادر|مصدر)", t, re.I)), "")
    plan = {"header_row": top, "header_rows": header_rows, "data_end": end, "title": title, "notes": notes, "unit": unit,
            "source": re.sub(r"^\s*(source|sources|المصدر|المصادر|مصدر)\s*[:：\-]?\s*", "", source, flags=re.I), "fiscal": fiscal}
    plan.update(_layout(raw, plan))
    return plan


def _columns(raw: pd.DataFrame, plan: dict) -> list[tuple[str, str]]:
    """(top, sub) label of each column; merged top cells are carried to the right."""
    h, k = plan["header_row"], plan["header_rows"]
    if k == 0:
        return [(f"column {i + 1}", "") for i in range(raw.shape[1])]
    top = [clean_text(v) for v in raw.iloc[h].tolist()]
    if k == 1:
        return [(t, "") for t in top]
    sub = [clean_text(v) for v in raw.iloc[h + 1].tolist()]
    filled, last = [], ""
    for i, t in enumerate(top):
        last = t or (last if sub[i] else "")
        filled.append(last)
    return list(zip(filled, sub))


def _body(raw: pd.DataFrame, plan: dict) -> pd.DataFrame:
    return raw.iloc[plan["header_row"] + plan["header_rows"]:plan["data_end"]].reset_index(drop=True)


def _col_period(col: tuple[str, str], fiscal: str):
    return parse_period(col[0], fiscal) or parse_period(col[1], fiscal)


def _layout(raw: pd.DataFrame, plan: dict) -> dict:
    cols = _columns(raw, plan)
    body = _body(raw, plan)
    fiscal = plan.get("fiscal", "end")
    periods = [_col_period(c, fiscal) for c in cols]
    roles: dict[int, str] = {}
    if sum(p is not None for p in periods) >= 2:
        layout = "wide"
        label_cols = [i for i, p in enumerate(periods) if p is None]
        time_col = None
    else:
        layout = "long"
        time_col = None
        for i in range(body.shape[1]):
            vals = body.iloc[:, i].dropna()
            if len(vals) and np.mean([parse_period(v, fiscal) is not None for v in vals]) >= 0.8:
                time_col = i
                break
        label_cols = [i for i in range(body.shape[1]) if i != time_col and _numeric_share(body.iloc[:, i]) < 0.6]
    for i in label_cols:
        vals = body.iloc[:, i].map(clean_text)
        vals = vals[vals != ""]
        name = " ".join(cols[i]).strip()
        if vals.empty:
            roles[i] = "ignore"
        elif _UNIT_COL.match(name):
            roles[i] = "unit"
        elif vals.drop_duplicates().map(lambda v: bool(C.to_iso3(v)) or bool(_TOTAL.match(v))).mean() >= 0.6:
            roles[i] = "country"
        elif "country" not in roles.values() and _SUB_HINT.search(name):
            roles[i] = "region"
        else:
            roles[i] = "indicator"
    # periods in the rows and countries across the columns: one indicator, one column per country
    across = False
    if layout == "long" and time_col is not None:
        vcols = [i for i in range(body.shape[1]) if i != time_col and i not in label_cols]
        heads = [" ".join(cols[i]).strip() for i in vcols]
        across = bool(heads) and np.mean([bool(C.to_iso3(h)) for h in heads]) >= 0.6
    return {"layout": layout, "time_col": time_col, "roles": roles, "countries_across": across,
            "columns": [" | ".join(x for x in c if x) or f"column {i + 1}" for i, c in enumerate(cols)]}


def relayout(raw: pd.DataFrame, plan: dict) -> dict:
    """The plan after the user corrected the header row(s) or the end of the data: layout and roles found again."""
    return dict(plan, **_layout(raw, plan))


def has_fiscal(raw: pd.DataFrame, plan: dict) -> bool:
    """Does the table use fiscal years (2019/2020)? Then the user chooses which calendar year they stand for."""
    if plan["layout"] == "wide":
        return any((_col_period(c, "end") or {}).get("freq") == "FY" for c in _columns(raw, plan))
    tc = plan.get("time_col")
    return tc is not None and _body(raw, plan).iloc[:, tc].map(lambda v: (parse_period(v) or {}).get("freq") == "FY").any()


def _numeric_share(s: pd.Series) -> float:
    vals = s.map(clean_text)
    vals = vals[(vals != "") & ~vals.str.lower().isin(MISSING)]
    return float(vals.map(lambda v: not np.isnan(to_number(v))).mean()) if len(vals) else 0.0


# ====================================================================================== build
def build(raw: pd.DataFrame, plan: dict, country: str | None = None, indicator: str | None = None,
          unit: str | None = None) -> tuple[pd.DataFrame, dict]:
    """Read the table with a plan (from `analyse`, possibly corrected by the user) → (long table, report).

    country: ISO3 of the country the table is about when it has no country column (a national table, or one by
    governorate). indicator: the variable's name when the table has no indicator column (default: the first title line).
    unit: overrides the unit found in the title / notes. Long columns: country, country_name, region, indicator, unit,
    period, year, freq, date, value, provisional."""
    fiscal = plan.get("fiscal", "end")
    cols = _columns(raw, plan)
    body = _body(raw, plan)
    roles = {int(k): v for k, v in plan.get("roles", {}).items()}
    unit = unit if unit is not None else plan.get("unit", "")
    title_ind = indicator or next((n for n in map(title_name, plan.get("title", [])) if n), "") or "value"
    label_of = {i: [c for c in cols[i] if c] for i in range(len(cols))}

    rows = []
    bad = []
    skipped = 0
    if plan["layout"] == "wide":
        pcols = [(i, _col_period(c, fiscal)) for i, c in enumerate(cols)]
        pcols = [(i, p) for i, p in pcols if p is not None]
        for _, r in body.iterrows():
            ids = {role: [] for role in ROLES}
            for i, role in roles.items():
                t = clean_text(r.iloc[i]) if i < len(r) else ""
                if t:
                    ids[role].append(t)
            got = False
            for i, p in pcols:
                v = r.iloc[i]
                x = to_number(v)
                if np.isnan(x):
                    t = clean_text(v)
                    if t and t.lower() not in MISSING:
                        bad.append(t)
                    continue
                got = True
                sub = [c for c in cols[i] if c and parse_period(c, fiscal) is None]
                rows.append(_row(ids, sub, p, x, title_ind, unit, prov_cell=bool(_PROVISIONAL.search(clean_text(v)))))
            skipped += not got
    else:
        tc = plan.get("time_col")
        if tc is None:
            raise ValueError("No period was found in the header or in a column: check the header row.")
        label_cols = [i for i in roles]
        vcols = [i for i in range(body.shape[1]) if i != tc and i not in label_cols]
        across = plan.get("countries_across", False)
        for _, r in body.iterrows():
            p = parse_period(r.iloc[tc], fiscal)
            if p is None:
                skipped += 1
                continue
            ids = {role: [] for role in ROLES}
            for i, role in roles.items():
                t = clean_text(r.iloc[i])
                if t:
                    ids[role].append(t)
            for i in vcols:
                v = r.iloc[i]
                x = to_number(v)
                if np.isnan(x):
                    t = clean_text(v)
                    if t and t.lower() not in MISSING:
                        bad.append(t)
                    continue
                head = " ".join(label_of[i]).strip() or f"column {i + 1}"
                if across:
                    ids2 = {**ids, "country": [head]}
                    rows.append(_row(ids2, [], p, x, title_ind, unit))
                else:
                    rows.append(_row(ids, [head], p, x, None if ids["indicator"] else "", unit))
    if not rows:
        raise ValueError("No numbers were found under the header: check the header row and the end of the data.")
    df = pd.DataFrame(rows)
    # country codes: matched names → ISO3; national / sub-national tables take the chosen country
    if df["country"].astype(str).str.len().gt(0).any():
        iso = df["country"].map(lambda v: C.to_iso3(v) or "")
        unmatched = sorted(set(df.loc[iso.eq("") & df["country"].ne(""), "country"]))
        df["country_name"] = [C.name(i, "en") if i else raw for i, raw in zip(iso, df["country"])]
        df["country"] = iso.where(iso.ne(""), df["country"])
    else:
        unmatched = []
        df["country"] = country or ""
        df["country_name"] = C.name(country, "en") if country else ""
    df.loc[df["country_name"].eq("") & df["country"].ne(""), "country_name"] = df["country"].map(lambda c: C.name(c, "en") or c)
    df = df[["country", "country_name", "region", "indicator", "unit", "period", "year", "freq", "date", "value", "provisional"]]
    dup = int(df.duplicated(["country", "region", "indicator", "period"]).sum())
    freqs = sorted(set(df["freq"]))
    rep = {"layout": plan["layout"] + (" (countries across)" if plan.get("countries_across") else ""),
           "header_row": plan["header_row"] + 1, "header_rows": plan["header_rows"], "rows_read": len(body), "rows_skipped": skipped,
           "observations": len(df), "indicators": df["indicator"].nunique(), "units": df[["country", "region"]].drop_duplicates().shape[0],
           "periods": f"{df.loc[df['date'].idxmin(), 'period']} → {df.loc[df['date'].idxmax(), 'period']}", "freq": freqs,
           "unit": unit, "unmatched_countries": unmatched, "text_cells": sorted(set(bad))[:20], "text_cells_n": len(bad),
           "provisional": int(df["provisional"].sum()), "duplicates": dup, "fiscal": fiscal if "FY" in freqs else ""}
    return df.reset_index(drop=True), rep


def _row(ids: dict, sub: list, p: dict, x: float, title_ind: str | None, unit: str, prov_cell: bool = False) -> dict:
    parts = ids["indicator"] + sub
    ind = " — ".join(parts) if parts else (title_ind or "value")
    u = ", ".join(ids["unit"]) or unit_from(ind) or unit
    return {"country": ids["country"][0] if ids["country"] else "", "region": " — ".join(ids["region"]),
            "indicator": _strip_unit(ind) or ind, "unit": u, "period": p["label"], "year": p["year"], "freq": p["freq"],
            "date": p["date"], "value": x, "provisional": bool(p["provisional"] or prov_cell)}


# ====================================================================================== outputs
def panel(long: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Long → panel: one row per unit × period, one column per indicator. Returns (panel, {column: 'indicator (unit)'}).
    Annual and fiscal-year data get a `year` column (and `period` for fiscal-year labels); quarterly and monthly data
    get `period` and `date`."""
    d = long.copy()
    d["colname"] = d["indicator"].map(lambda s: re.sub(r"\s+", " ", str(s)).strip()[:80] or "value")
    labels = {r.colname: r.indicator + (f" ({r.unit})" if r.unit else "") for r in d.drop_duplicates("colname").itertuples()}
    annual = set(d["freq"]) <= {"A", "FY"}
    idx = ["country", "country_name"] + (["region"] if d["region"].astype(str).str.len().gt(0).any() else [])
    idx += (["period", "year"] if "FY" in set(d["freq"]) else ["year"]) if annual else ["period", "date"]
    w = d.pivot_table(index=idx, columns="colname", values="value", aggfunc="first", sort=False).reset_index()
    w.columns.name = None
    order = [c for c in dict.fromkeys(d["colname"]) if c in w.columns]
    w = w[idx + order]
    first_seen = {c: {v: k for k, v in enumerate(dict.fromkeys(d[c]))} for c in ("country", "region") if c in idx}
    keys = [w[c].map(first_seen[c]) for c in first_seen] + [w[c] for c in ("year", "date") if c in w]
    w = w.iloc[np.lexsort([k.to_numpy() for k in reversed(keys)])].reset_index(drop=True)
    if "year" in w:
        w["year"] = w["year"].astype(int)
    return w, labels


def citation(publisher: str, title: str, year: str, url: str = "", retrieved: str | None = None) -> str:
    """APA reference for an official table."""
    from datetime import date
    r = retrieved or date.today().isoformat()
    tail = f" Retrieved {r}, from {url}" if url else f" Retrieved {r}."
    return f"{publisher or 'Unknown publisher'}. ({year or 'n.d.'}). {title or 'Statistical table'} [Data set].{tail}"
