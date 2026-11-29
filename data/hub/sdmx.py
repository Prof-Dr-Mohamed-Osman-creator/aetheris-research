"""SDMX 2.1 REST client for the official statistical agencies that publish through SDMX: the OECD (all OECD.Stat data —
national accounts, prices, trade in value added, agriculture outlook, environment, education, health…), Eurostat
(every Eurostat dataset, EU + candidate countries, at annual to daily frequency), the European Central Bank (exchange
rates, interest rates, money, banking, balance of payments), the Bank for International Settlements (policy rates,
credit, debt securities, property prices, effective exchange rates), the ILO (ILOSTAT labour statistics for every
country), the IMF SDMX service, UNICEF and the FAO statistical working system. No keys needed.

Data are requested as SDMX-CSV (with SDMX-JSON as fallback) and parsed into the Data Hub's tidy layout; dataflow lists
come from the SDMX-ML structure messages. https://sdmx.org/?page_id=5008
"""
from __future__ import annotations

import io
import re
import xml.etree.ElementTree as ET

import pandas as pd

from data.hub import core
from data.hub import countries as C

PROVIDERS = {
    "OECD": dict(name=("OECD (OECD.Stat / Data Explorer)", "منظمة التعاون الاقتصادي والتنمية"), base="https://sdmx.oecd.org/public/rest",
                 agency="all", fmt=None, author="OECD", url="https://data-explorer.oecd.org"),
    "ESTAT": dict(name=("Eurostat (European statistics)", "يوروستات (الإحصاءات الأوروبية)"), base="https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1",
                  agency="ESTAT", fmt="SDMX-CSV", author="Eurostat", url="https://ec.europa.eu/eurostat/data/database"),
    "ECB": dict(name=("European Central Bank (Data Portal)", "البنك المركزي الأوروبي"), base="https://data-api.ecb.europa.eu/service",
                agency="ECB", fmt="csvdata", author="European Central Bank", url="https://data.ecb.europa.eu"),
    "BIS": dict(name=("Bank for International Settlements", "بنك التسويات الدولية"), base="https://stats.bis.org/api/v1",
                agency="BIS", fmt="csv", author="Bank for International Settlements", url="https://data.bis.org"),
    "ILO": dict(name=("ILO — ILOSTAT labour statistics", "منظمة العمل الدولية — ILOSTAT"), base="https://sdmx.ilo.org/rest",
                agency="ILO", fmt="csv", author="International Labour Organization", url="https://ilostat.ilo.org"),
    "IMF": dict(name=("IMF SDMX service (IFS, BOP, DOTS, …)", "خدمة SDMX لصندوق النقد الدولي"), base="https://api.imf.org/external/sdmx/2.1",
                agency="IMF.STA", fmt=None, author="International Monetary Fund", url="https://data.imf.org"),
    "UNICEF": dict(name=("UNICEF data warehouse", "مستودع بيانات اليونيسف"), base="https://sdmx.data.unicef.org/ws/public/sdmxapi/rest",
                   agency="UNICEF", fmt="csv", author="UNICEF", url="https://data.unicef.org"),
}
NAME = ("SDMX agencies: OECD · Eurostat · ECB · BIS · ILO · IMF · UNICEF", "وكالات SDMX: OECD · يوروستات · المركزي الأوروبي · BIS · العمل الدولية · صندوق النقد · اليونيسف")
KEY = None
DOMAINS = ("economy", "finance", "prices", "labour", "trade", "agriculture", "environment", "social")
CSV_ACCEPT = "application/vnd.sdmx.data+csv;version=1.0.0"
_AREA = ("REF_AREA", "GEO", "geo", "LOCATION", "COUNTRY", "REF_AREA_CODE", "AREA", "COU", "REPORTER")
_FREQ = {"A": "A", "Q": "Q", "M": "M", "D": "D", "W": "W", "S": "S", "B": "D", "H": "S"}


# ---------------------------------------------------------------------------------------------- structures
def parse_dataflows(xml_text: str) -> pd.DataFrame:
    root = ET.fromstring(xml_text.encode() if isinstance(xml_text, str) else xml_text)
    rows = []
    for el in root.iter():
        if el.tag.endswith("}Dataflow") or el.tag == "Dataflow":
            name_en, name_any = "", ""
            for ch in el:
                if ch.tag.endswith("}Name"):
                    lang = ch.attrib.get("{http://www.w3.org/XML/1998/namespace}lang", "")
                    name_any = name_any or (ch.text or "")
                    if lang == "en":
                        name_en = ch.text or ""
            rows.append({"id": el.attrib.get("id", ""), "agency": el.attrib.get("agencyID", ""), "version": el.attrib.get("version", ""),
                         "name": name_en or name_any})
    return pd.DataFrame(rows)


def dataflows(provider: str) -> pd.DataFrame:
    p = PROVIDERS[provider]

    def make():
        txt = core.http_get(f"{p['base']}/dataflow/{p['agency']}", headers={"Accept": "application/xml"}, expect="text", timeout=120)
        return parse_dataflows(txt).to_dict("records")
    return pd.DataFrame(core.disk_cache(f"sdmx_flows_{provider}", make))


def search(q: str, providers=None, limit: int = 200) -> pd.DataFrame:
    out = []
    for prov in providers or PROVIDERS:
        try:
            f = dataflows(prov)
        except Exception:  # noqa: BLE001
            continue
        hay = (f["id"] + " " + f["name"]).str.lower()
        m = pd.Series(True, index=f.index)
        for w in q.lower().split():
            m &= hay.str.contains(w, regex=False)
        for _, r in f[m].head(limit).iterrows():
            out.append({"source": f"sdmx:{prov}", "id": flow_ref(prov, r), "name": r["name"], "dataset": PROVIDERS[prov]["name"][0],
                        "freq": "", "unit": "", "note": f"agency {r['agency']}", "dataset_id": r["id"]})
    return pd.DataFrame(out)


def flow_ref(provider: str, row) -> str:
    """How the provider expects the flow in a data URL."""
    if provider in ("OECD", "IMF", "ILO", "UNICEF"):
        return f"{row['agency']},{row['id']},{row['version']}"
    return row["id"]


# ---------------------------------------------------------------------------------------------- data
def parse_csv(text: str) -> pd.DataFrame:
    df = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
    # "CODE: Label" columns (csvfilewithlabels) → keep the code part of the header
    df.columns = [c.split(":")[0].strip() for c in df.columns]
    return df


def parse_sdmx_json(js: dict) -> pd.DataFrame:
    """SDMX-JSON 1.0 data message → long table of dimension codes, TIME_PERIOD and OBS_VALUE."""
    data = js.get("data", js)
    struct = data.get("structure") or js.get("structure")
    sdims = struct["dimensions"].get("series", [])
    odims = struct["dimensions"].get("observation", [])
    rows = []
    for ds in data.get("dataSets", []):
        if "series" in ds:
            for skey, s in ds["series"].items():
                sidx = [int(i) for i in skey.split(":")] if skey else []
                base = {d["id"]: d["values"][i]["id"] for d, i in zip(sdims, sidx)}
                for okey, ov in (s.get("observations") or {}).items():
                    oidx = [int(i) for i in okey.split(":")]
                    r = dict(base)
                    r.update({d["id"]: d["values"][i]["id"] for d, i in zip(odims, oidx)})
                    r["OBS_VALUE"] = ov[0] if ov else None
                    rows.append(r)
        elif "observations" in ds:
            for okey, ov in ds["observations"].items():
                oidx = [int(i) for i in okey.split(":")]
                r = {d["id"]: d["values"][i]["id"] for d, i in zip(odims, oidx)}
                r["OBS_VALUE"] = ov[0] if ov else None
                rows.append(r)
    return pd.DataFrame(rows)


def to_tidy(raw: pd.DataFrame, provider: str, flow: str, flow_name: str = "") -> pd.DataFrame:
    if raw.empty:
        return core.tidy([])
    tcol = next((c for c in raw.columns if c.upper() in ("TIME_PERIOD", "TIME", "PERIOD")), None)
    vcol = next((c for c in raw.columns if c.upper() in ("OBS_VALUE", "VALUE")), None)
    if tcol is None or vcol is None:
        raise core.HubError("Unexpected SDMX response (no TIME_PERIOD / OBS_VALUE).")
    acol = next((c for c in raw.columns if c in _AREA or c.upper() in _AREA), None)
    skip = {tcol, vcol, "DATAFLOW", "STRUCTURE", "STRUCTURE_ID", "ACTION", "OBS_STATUS", "OBS_FLAG", "CONF_STATUS", "UNIT_MULT",
            "DECIMALS", "OBS_CONF", "OBS_PRE_BREAK", "COMMENT_OBS", "TITLE", "TITLE_COMPL", "COLLECTION", "TIME_FORMAT", "BREAKS", "COMMENT_TS"}
    dims = [c for c in raw.columns if c not in skip and c != acol and not c.lower().startswith("unnamed")]
    key_dims = [d for d in dims if raw[d].nunique() > 1 or d.upper() in ("FREQ", "UNIT_MEASURE", "UNIT", "MEASURE", "INDICATOR")]
    sid = raw[key_dims].astype(str).agg(".".join, axis=1) if key_dims else pd.Series("", index=raw.index)
    area = raw[acol].astype(str) if acol else pd.Series("", index=raw.index)
    iso = area.map(lambda a: C.to_iso3(a) if len(a) in (2, 3) else "")
    unit_col = next((c for c in raw.columns if c.upper() in ("UNIT_MEASURE", "UNIT")), None)
    fcol = next((c for c in raw.columns if c.upper() == "FREQ"), None)
    df = pd.DataFrame({"source": f"SDMX/{provider}", "dataset": flow_name or flow, "series_id": flow + ":" + sid,
                       "indicator": (flow_name or flow) + " — " + sid, "unit": raw[unit_col] if unit_col else "",
                       "country": iso, "country_name": area.where(iso == "", ""),
                       "freq": raw[fcol].map(lambda f: _FREQ.get(str(f), "")) if fcol else "", "period": raw[tcol],
                       "value": pd.to_numeric(raw[vcol].replace({"NaN": None, "": None}), errors="coerce")})
    for d in key_dims:
        df[d] = raw[d].values
    return core.tidy(df)


def fetch(provider: str, flow: str, key: str = "all", start=None, end=None, flow_name: str = "") -> tuple[pd.DataFrame, core.Fetch]:
    """flow: the provider's dataflow reference (e.g. ESTAT 'nama_10_gdp', ECB 'EXR', OECD 'OECD.SDD.NAD,DSD_NAMAIN1@DF_QNA,1.0');
    key: dot-separated dimension filter as in the provider's Data Explorer (empty positions = all; '+' = several)."""
    p = PROVIDERS[provider]
    url = f"{p['base']}/data/{flow}/{key or 'all'}"
    if provider == "BIS":
        url += "/all"
    params = {}
    if start:
        params["startPeriod"] = str(start)
    if end:
        params["endPeriod"] = str(end)
    if p["fmt"]:
        params["format"] = p["fmt"]
    if provider == "OECD":
        params["dimensionAtObservation"] = "AllDimensions"
    try:
        # ECB negotiates the format through ?format=csvdata and answers 406 to an SDMX-CSV Accept header
        txt = core.http_get(url, params, headers={"Accept": "*/*" if p["fmt"] else CSV_ACCEPT}, expect="text", timeout=120)
        if txt.lstrip().startswith("<"):
            raise core.HubError("XML returned")
        raw = parse_csv(txt)
    except core.HubError:
        jp = {k: v for k, v in params.items() if k != "format"}
        if provider == "ECB":
            jp["format"] = "jsondata"
        js = core.http_get(url, jp, headers={"Accept": "*/*" if provider == "ECB" else "application/vnd.sdmx.data+json;version=1.0.0"}, timeout=120)
        raw = parse_sdmx_json(js)
    df = to_tidy(raw, provider, flow.split(",")[1] if "," in flow else flow, flow_name)
    cite = core.apa(p["author"], pd.Timestamp.today().year, f"{flow_name or flow} (SDMX dataflow {flow}, key {key or 'all'})", p["url"])
    return df, core.Fetch(f"sdmx:{provider}", flow, {"provider": provider, "flow": flow, "key": key, "start": start, "end": end}, cite, url=url)


def probe(provider: str = "ECB") -> str:
    tests = {"ECB": ("EXR", "A.USD.EUR.SP00.A"), "ESTAT": ("nama_10_gdp", "A.CP_MEUR.B1GQ.DE+FR"), "BIS": ("WS_CBPOL", "M.US"),
             "OECD": ("OECD.SDD.NAD,DSD_NAMAIN1@DF_QNA,1.1", "Q.Y.USA.S1..B1GQ._Z...USD_PPP.LR.LA.T0102"), "ILO": ("ILO,DF_UNE_DEAP_SEX_AGE_RT,1.0", "USA.A..SEX_T.AGE_YTHADULT_YGE15"),
             "IMF": ("IMF.STA,ER", "JPN.USD_XDC.PA_RT.M"), "UNICEF": ("UNICEF,CME,1.0", "EGY.CME_MRY0T4._T")}
    flow, key = tests[provider]
    df, _ = fetch(provider, flow, key, 2018, 2020)
    return f"{len(df)} observations ({flow})"


def key_from_choices(order: list, choices: dict) -> str:
    """Build an SDMX key from {dimension: [codes]} in the dimension order."""
    return ".".join("+".join(choices.get(d, [])) for d in order)


_SAFE = re.compile(r"^[A-Za-z0-9_@.,+\-]*$")


def safe(s: str) -> str:
    if not _SAFE.match(s or ""):
        raise core.HubError("Only letters, digits and _ @ . , + - are allowed in a flow or key.")
    return s
