"""Specialised international organisations: WTO, UNCTAD, ILO, UNIDO, UNESCO, UNDP, CEPII, ND-GAIN and Freedom House
through their DBnomics mirrors (one open, key-less API that the platform already uses and that answers on the deployed
app), and the World Inequality Database (WID.world) through the WID series that Our World in Data republishes.

Why mirrors: UNCTADstat's own API and the WTO Timeseries API both sit behind subscription keys, and WID's API is not
documented for outside use. The mirrors carry the organisations' own series codes, so each value can still be traced to
its publisher; the citation names the organisation first and the mirror second.

What this adds over the general DBnomics page: a short list of organisations with a plain description of what each
publishes, a keyword filter over their datasets, and the platform's own country picker (groups, Arabic names) mapped
automatically onto each dataset's country dimension, whatever coding it uses (ISO2, ISO3, UN M49 numbers or names).
"""
from __future__ import annotations

import pandas as pd

from data.hub import core
from data.hub import countries as C
from data.hub import dbnomics, global_files

NAME = ("Specialised international organisations — WTO, UNCTAD, ILO, UNIDO, UNESCO, UNDP, WID…",
        "المنظمات الدولية المتخصصة — التجارة العالمية والأونكتاد والعمل الدولية واليونيدو واليونسكو وUNDP وWID…")
SITE = "https://db.nomics.world"

ORGS = {
    "WTO": dict(author="World Trade Organization", site="https://stats.wto.org",
                about=("Merchandise and services trade, tariffs and trade-policy indicators.",
                       "تجارة السلع والخدمات والتعريفات الجمركية ومؤشرات السياسة التجارية.")),
    "UNCTAD": dict(author="United Nations Conference on Trade and Development", site="https://unctadstat.unctad.org",
                   about=("Trade, foreign direct investment, maritime transport, commodities and development indicators.",
                          "التجارة والاستثمار الأجنبي المباشر والنقل البحري والسلع الأولية ومؤشرات التنمية.")),
    "ILO": dict(author="International Labour Organization", site="https://ilostat.ilo.org",
                about=("Employment, unemployment, wages, labour productivity and working conditions.",
                       "التشغيل والبطالة والأجور وإنتاجية العمل وظروف العمل.")),
    "UNIDO": dict(author="United Nations Industrial Development Organization", site="https://stat.unido.org",
                  about=("Manufacturing value added, industrial output and competitiveness.",
                         "القيمة المضافة الصناعية والإنتاج الصناعي والتنافسية.")),
    "UNESCO": dict(author="UNESCO Institute for Statistics", site="https://uis.unesco.org",
                   about=("Education, science, research and development, culture.", "التعليم والعلوم والبحث والتطوير والثقافة.")),
    "UNDP": dict(author="United Nations Development Programme", site="https://hdr.undp.org",
                 about=("Human Development Index and its components, gender and inequality indices.",
                        "دليل التنمية البشرية ومكوّناته، ومؤشرات النوع الاجتماعي وعدم المساواة.")),
    "CEPII": dict(author="CEPII", site="https://www.cepii.fr",
                  about=("Research databases on trade and the world economy (e.g. exchange-rate misalignments).",
                         "قواعد بيانات بحثية عن التجارة والاقتصاد العالمي (مثل انحرافات أسعار الصرف).")),
    "ND_GAIN": dict(author="Notre Dame Global Adaptation Initiative", site="https://gain.nd.edu",
                    about=("Climate vulnerability and readiness to adapt, by country.", "الهشاشة المناخية والجاهزية للتكيّف حسب الدولة.")),
    "FH": dict(author="Freedom House", site="https://freedomhouse.org",
               about=("Political rights and civil liberties scores.", "درجات الحقوق السياسية والحريات المدنية.")),
}

WID_AUTHOR = "World Inequality Database (WID.world)"
WID_SITE = "https://wid.world"
WID_CHARTS = {
    "income-share-top-1-before-tax-wid": ("Income share of the richest 1% (before tax)", "حصة أغنى 1% من الدخل (قبل الضرائب)"),
    "income-share-top-10-before-tax-wid": ("Income share of the richest 10% (before tax)", "حصة أغنى 10% من الدخل (قبل الضرائب)"),
    "palma-ratio-wid": ("Palma ratio: top 10% vs bottom 40% (before tax)", "نسبة بالما: أغنى 10% إلى أفقر 40% (قبل الضرائب)"),
    "income-share-distribution-before-tax-wid": ("Income shares of the richest and poorer groups (before tax)",
                                                  "حصص الدخل للفئات الأغنى والأفقر (قبل الضرائب)"),
}

# country dimensions, most specific first (the reporter, not the partner, is the country of a series)
_AREA_ORDER = ("REF_AREA", "ref_area", "REPORTER", "reporter", "geo", "GEO", "COUNTRY", "country", "Country", "LOCATION",
               "weo-country", "AREA", "area")


def find_datasets(org: str, query: str = "") -> pd.DataFrame:
    """The organisation's datasets, filtered so that every word of the query appears in the code or the name."""
    if org not in ORGS:
        raise core.HubError(f"Unknown organisation {org!r}.")
    ds = dbnomics.datasets(org)
    if ds.empty:
        return ds
    words = [w.lower() for w in str(query).split() if w.strip()]
    if words:
        text = (ds["code"].map(str) + " " + ds["name"].map(str)).str.lower()
        ds = ds[[all(w in t for w in words) for t in text]]
    return ds.reset_index(drop=True)


def area_dim(dims: dict) -> str:
    present = [d for d in dims.get("order", []) if dims.get("values", {}).get(d)] or list(dims.get("values", {}))
    for k in _AREA_ORDER:
        if k in present:
            return k
    return ""


def _code_iso3(code, label) -> str:
    return C.to_iso3(str(code)) or (C.iso3_from_name(str(label)) if label else "")


def area_values(dims: dict, iso3s) -> tuple[str, list, list]:
    """(dimension, its codes for the chosen countries, the countries the dataset does not have)."""
    dim = area_dim(dims)
    if not dim:
        return "", [], list(iso3s)
    vals = dims["values"].get(dim, {})
    by_iso = {}
    for code, lab in vals.items():
        iso = _code_iso3(code, lab)
        if iso and iso not in by_iso:
            by_iso[iso] = code
    want = [c for c in iso3s if c]
    return dim, [by_iso[c] for c in want if c in by_iso], [c for c in want if c not in by_iso]


def fetch(org: str, dataset: str, dims: dict | None = None, countries=(), start=None, end=None) -> tuple[pd.DataFrame, core.Fetch]:
    """A dataset of one organisation, filtered by its own dimensions and by ISO3 countries mapped onto its country dimension."""
    if org not in ORGS:
        raise core.HubError(f"Unknown organisation {org!r}.")
    filt = {k: list(v) for k, v in (dims or {}).items() if v}
    missing = []
    if countries:
        meta = dbnomics.dimensions(org, dataset)
        dim, codes, missing = area_values(meta, countries)
        if dim and not codes:
            raise core.HubError(f"{org}/{dataset} has none of the chosen countries ({', '.join(countries)}).")
        if dim:
            filt[dim] = codes
    df, f = dbnomics.fetch_dataset(org, dataset, filt or None, start, end)
    if df.empty:
        raise core.HubError(f"{org}/{dataset} returned no observations for this selection.")
    o = ORGS[org]
    df["source"] = org
    title = str(df["dataset"].iat[0]) or dataset
    cite = core.apa(o["author"], pd.Timestamp.today().year, f"{title} [{org}/{dataset}]. Retrieved through DBnomics (CEPREMAP, https://db.nomics.world)",
                    o["site"])
    params = {"org": org, "dataset": dataset, "dims": dims or {}, "countries": list(countries), "start": start, "end": end}
    out = core.Fetch("spec", f"{org}/{dataset}", params, cite, url=o["site"])
    if missing:
        out.params["missing_countries"] = missing
    return df, out


def wid_fetch(charts, countries=(), start=None, end=None) -> tuple[pd.DataFrame, core.Fetch]:
    """WID.world series as republished by Our World in Data (same values, one CSV per chart)."""
    charts = [charts] if isinstance(charts, str) else list(charts)
    if not charts:
        raise core.HubError("Choose at least one WID indicator.")
    df, f = global_files.grapher_fetch(charts, countries, start, end)
    df["source"] = "WID.world"
    df["dataset"] = "World Inequality Database"
    cite = core.apa(WID_AUTHOR, pd.Timestamp.today().year, "; ".join(WID_CHARTS.get(c, (c,))[0] for c in charts)
                    + ". Republished by Our World in Data (https://ourworldindata.org)", WID_SITE)
    return df, core.Fetch("wid", "WID.world", {"charts": charts, "countries": list(countries), "start": start, "end": end}, cite, url=WID_SITE)


def probe() -> str:
    ds = find_datasets("WTO")
    return f"{len(ds)} WTO datasets listed (via DBnomics)"


def probe_wid() -> str:
    df, _ = wid_fetch(["palma-ratio-wid"], ["USA"])
    return f"{len(df)} observations (WID Palma ratio, USA)"
