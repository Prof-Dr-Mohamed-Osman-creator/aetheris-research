"""Country reference table for every connector: ISO 3166 alpha-3 / alpha-2, UN M49 numeric codes (used by UN Comtrade),
English and Arabic names (Unicode CLDR), UN regions and sub-regions, LDC / LLDC / SIDS groups and currencies — for all
249 economies and territories, plus name matching for files that only carry country names."""
from __future__ import annotations

import json
import os
import re
import unicodedata

_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "countries.json")
_T: dict = {}

GROUPS = {
    "all": ("All countries", "كل الدول"),
    "Africa": ("Africa", "أفريقيا"), "Americas": ("Americas", "الأمريكتان"), "Asia": ("Asia", "آسيا"),
    "Europe": ("Europe", "أوروبا"), "Oceania": ("Oceania", "أوقيانوسيا"),
    "ldc": ("Least developed countries", "أقل البلدان نمواً"), "lldc": ("Landlocked developing countries", "البلدان النامية غير الساحلية"),
    "sids": ("Small island developing states", "الدول الجزرية الصغيرة النامية"),
    "G7": ("G7", "مجموعة السبع"), "G20": ("G20 members", "أعضاء مجموعة العشرين"), "BRICS": ("BRICS+", "بريكس+"),
    "EU27": ("European Union (27)", "الاتحاد الأوروبي (27)"), "OECD": ("OECD members", "أعضاء منظمة التعاون الاقتصادي"),
    "ARAB": ("Arab League", "جامعة الدول العربية"), "GCC": ("Gulf Cooperation Council", "مجلس التعاون الخليجي"),
    "ASEAN": ("ASEAN", "آسيان"), "MENA": ("Middle East & North Africa", "الشرق الأوسط وشمال أفريقيا"),
    "SSA": ("Sub-Saharan Africa", "أفريقيا جنوب الصحراء"), "LAC": ("Latin America & Caribbean", "أمريكا اللاتينية والكاريبي"),
}
_FIXED = {
    "G7": "CAN FRA DEU ITA JPN GBR USA", "G20": "ARG AUS BRA CAN CHN FRA DEU IND IDN ITA JPN KOR MEX RUS SAU ZAF TUR GBR USA",
    "BRICS": "BRA RUS IND CHN ZAF EGY ETH IRN ARE IDN",
    "EU27": "AUT BEL BGR HRV CYP CZE DNK EST FIN FRA DEU GRC HUN IRL ITA LVA LTU LUX MLT NLD POL PRT ROU SVK SVN ESP SWE",
    "OECD": "AUS AUT BEL CAN CHL COL CRI CZE DNK EST FIN FRA DEU GRC HUN ISL IRL ISR ITA JPN KOR LVA LTU LUX MEX NLD NZL NOR POL PRT SVK SVN ESP SWE CHE TUR GBR USA",
    "ARAB": "DZA BHR COM DJI EGY IRQ JOR KWT LBN LBY MRT MAR OMN PSE QAT SAU SOM SDN SYR TUN ARE YEM",
    "GCC": "BHR KWT OMN QAT SAU ARE", "ASEAN": "BRN KHM IDN LAO MYS MMR PHL SGP THA VNM",
    "MENA": "DZA BHR DJI EGY IRN IRQ ISR JOR KWT LBN LBY MLT MAR OMN PSE QAT SAU SYR TUN ARE YEM",
}


def table() -> list[dict]:
    if not _T:
        _T["rows"] = json.load(open(_PATH, encoding="utf-8"))["countries"]
        _T["by3"] = {r["iso3"]: r for r in _T["rows"]}
        _T["by2"] = {r["iso2"]: r for r in _T["rows"] if r["iso2"]}
        _T["bym49"] = {int(r["m49"]): r for r in _T["rows"] if r["m49"]}
        names = {}
        for r in _T["rows"]:
            for n in (r["name_en"], r["name_ar"]):
                names[_norm(n)] = r["iso3"]
        names.update({_norm(k): v for k, v in _ALIASES.items()})
        _T["names"] = names
    return _T["rows"]


_ALIASES = {"United States of America": "USA", "USA": "USA", "UK": "GBR", "United Kingdom of Great Britain and Northern Ireland": "GBR",
            "Russian Federation": "RUS", "Korea, Rep.": "KOR", "Republic of Korea": "KOR", "Korea, Republic of": "KOR",
            "Korea, Dem. People's Rep.": "PRK", "Iran, Islamic Rep.": "IRN", "Iran (Islamic Republic of)": "IRN",
            "Egypt, Arab Rep.": "EGY", "Viet Nam": "VNM", "Turkiye": "TUR", "Türkiye": "TUR", "Turkey": "TUR",
            "Czechia": "CZE", "Czech Republic": "CZE", "Slovak Republic": "SVK", "Syrian Arab Republic": "SYR",
            "Yemen, Rep.": "YEM", "Venezuela, RB": "VEN", "Venezuela (Bolivarian Republic of)": "VEN", "Bolivia (Plurinational State of)": "BOL",
            "Tanzania, United Republic of": "TZA", "United Republic of Tanzania": "TZA", "Congo, Dem. Rep.": "COD",
            "Democratic Republic of the Congo": "COD", "Congo, Rep.": "COG", "Lao PDR": "LAO", "Lao People's Democratic Republic": "LAO",
            "Hong Kong SAR, China": "HKG", "China, Hong Kong SAR": "HKG", "Macao SAR, China": "MAC", "Taipei, Chinese": "TWN",
            "Other Asia, nes": "TWN", "Gambia, The": "GMB", "Bahamas, The": "BHS", "Micronesia, Fed. Sts.": "FSM",
            "Kyrgyz Republic": "KGZ", "Cote d'Ivoire": "CIV", "Côte d'Ivoire": "CIV", "Moldova, Republic of": "MDA",
            "Republic of Moldova": "MDA", "State of Palestine": "PSE", "West Bank and Gaza": "PSE", "Netherlands (Kingdom of the)": "NLD",
            "Saint Kitts and Nevis": "KNA", "St. Lucia": "LCA", "St. Vincent and the Grenadines": "VCT", "Cabo Verde": "CPV",
            "Eswatini": "SWZ", "North Macedonia": "MKD", "Brunei Darussalam": "BRN", "Curacao": "CUW"}


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode() or str(s)
    return re.sub(r"[^a-z0-9؀-ۿ]+", "", s.lower())


def get(iso3: str) -> dict | None:
    table()
    return _T["by3"].get(str(iso3).upper())


def name(iso3: str, lang: str = "en") -> str:
    r = get(iso3)
    return (r["name_ar"] if lang == "ar" else r["name_en"]) if r else ""


def iso3_from_iso2(c: str) -> str:
    table()
    c = str(c).upper()
    c = {"UK": "GB", "EL": "GR"}.get(c, c)                   # Eurostat uses EL (Greece) and UK
    r = _T["by2"].get(c)
    return r["iso3"] if r else ""


def iso3_from_m49(code) -> str:
    table()
    try:
        r = _T["bym49"].get(int(code))
    except (TypeError, ValueError):
        return ""
    return r["iso3"] if r else ""


def m49(iso3: str) -> str:
    r = get(iso3)
    return r["m49"] if r else ""


def iso3_from_name(n: str) -> str:
    table()
    return _T["names"].get(_norm(n), "")


def to_iso3(code_or_name) -> str:
    """Any of ISO3, ISO2, M49 or a country name → ISO3 ('' when unknown, e.g. an aggregate)."""
    s = str(code_or_name).strip()
    if len(s) == 3 and s.isalpha() and get(s):
        return s.upper()
    if len(s) == 2 and s.isalpha():
        return iso3_from_iso2(s)
    if s.isdigit():
        return iso3_from_m49(s)
    return iso3_from_name(s)


def members(group: str) -> list[str]:
    rows = table()
    if group == "all":
        return [r["iso3"] for r in rows if r["independent"] == "Yes"]
    if group in ("Africa", "Americas", "Asia", "Europe", "Oceania"):
        return [r["iso3"] for r in rows if r["region"] == group and r["independent"] == "Yes"]
    if group in ("ldc", "lldc", "sids"):
        return [r["iso3"] for r in rows if r[group]]
    if group == "SSA":
        return [r["iso3"] for r in rows if r["subregion"] == "Sub-Saharan Africa" and r["independent"] == "Yes"]
    if group == "LAC":
        return [r["iso3"] for r in rows if r["subregion"] == "Latin America and the Caribbean" and r["independent"] == "Yes"]
    return _FIXED[group].split()


def options(lang: str = "en") -> dict:
    """{ISO3: display name} sorted by name in the language."""
    rows = sorted(table(), key=lambda r: r["name_ar"] if lang == "ar" else r["name_en"])
    return {r["iso3"]: (r["name_ar"] if lang == "ar" else r["name_en"]) for r in rows}
