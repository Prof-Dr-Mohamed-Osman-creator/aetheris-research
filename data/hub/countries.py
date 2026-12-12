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
        names.update({_norm(k): v for k, v in _ALIASES_AR.items()})
        names.pop("", None)
        _T["names"] = names
        _T["names_noal"] = {_drop_al(k): v for k, v in list(_ALIASES_AR.items()) +
                            [(r["name_ar"], r["iso3"]) for r in _T["rows"]] if _drop_al(k)}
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
            "Eswatini": "SWZ", "North Macedonia": "MKD", "Brunei Darussalam": "BRN", "Curacao": "CUW",
            "United States": "USA", "U.S.": "USA", "U.S.A.": "USA", "United Kingdom": "GBR", "Great Britain": "GBR", "Britain": "GBR",
            "South Korea": "KOR", "North Korea": "PRK", "Russia": "RUS", "Egypt, Arab Republic of": "EGY", "Arab Republic of Egypt": "EGY",
            "Kingdom of Saudi Arabia": "SAU", "KSA": "SAU", "UAE": "ARE", "Ivory Coast": "CIV", "Swaziland": "SWZ", "Burma": "MMR",
            "Macedonia": "MKD", "Holland": "NLD", "The Netherlands": "NLD", "Palestinian Territories": "PSE", "Vietnam": "VNM",
            "Laos": "LAO", "Iran": "IRN", "Syria": "SYR", "Bolivia": "BOL", "Venezuela": "VEN", "Tanzania": "TZA", "Moldova": "MDA",
            "Cape Verde": "CPV", "East Timor": "TLS", "Timor-Leste": "TLS", "Hong Kong": "HKG", "Macau": "MAC", "Taiwan": "TWN"}

# Arabic names as national statistics offices, ministries and central banks write them (official long forms, short
# forms, older spellings). Matched after removing diacritics, alef / taa marbuta / yaa variants and the article.
_ALIASES_AR = {"جمهورية مصر العربية": "EGY", "ج م ع": "EGY", "السعودية": "SAU", "المملكة العربية السعودية": "SAU",
               "الإمارات": "ARE", "الامارات العربية": "ARE", "دولة الإمارات العربية المتحدة": "ARE", "الكويت": "KWT", "دولة الكويت": "KWT",
               "قطر": "QAT", "دولة قطر": "QAT", "البحرين": "BHR", "مملكة البحرين": "BHR", "عمان": "OMN", "سلطنة عمان": "OMN",
               "اليمن": "YEM", "الجمهورية اليمنية": "YEM", "الأردن": "JOR", "المملكة الأردنية الهاشمية": "JOR", "سوريا": "SYR",
               "سورية": "SYR", "الجمهورية العربية السورية": "SYR", "لبنان": "LBN", "الجمهورية اللبنانية": "LBN", "العراق": "IRQ",
               "جمهورية العراق": "IRQ", "فلسطين": "PSE", "دولة فلسطين": "PSE", "ليبيا": "LBY", "دولة ليبيا": "LBY", "تونس": "TUN",
               "الجمهورية التونسية": "TUN", "الجزائر": "DZA", "الجمهورية الجزائرية الديمقراطية الشعبية": "DZA", "المغرب": "MAR",
               "المملكة المغربية": "MAR", "موريتانيا": "MRT", "الجمهورية الإسلامية الموريتانية": "MRT", "السودان": "SDN",
               "جمهورية السودان": "SDN", "جنوب السودان": "SSD", "الصومال": "SOM", "جيبوتي": "DJI", "جزر القمر": "COM",
               "الولايات المتحدة": "USA", "الولايات المتحدة الأمريكية": "USA", "أمريكا": "USA", "امريكا": "USA",
               "المملكة المتحدة": "GBR", "بريطانيا": "GBR", "بريطانيا العظمى": "GBR", "إنجلترا": "GBR", "ألمانيا": "DEU", "المانيا": "DEU",
               "فرنسا": "FRA", "إيطاليا": "ITA", "ايطاليا": "ITA", "إسبانيا": "ESP", "اسبانيا": "ESP", "هولندا": "NLD", "بلجيكا": "BEL",
               "سويسرا": "CHE", "السويد": "SWE", "النرويج": "NOR", "الدنمارك": "DNK", "اليونان": "GRC", "البرتغال": "PRT",
               "روسيا": "RUS", "روسيا الاتحادية": "RUS", "تركيا": "TUR", "إيران": "IRN", "ايران": "IRN", "الصين": "CHN",
               "جمهورية الصين الشعبية": "CHN", "اليابان": "JPN", "الهند": "IND", "باكستان": "PAK", "كوريا الجنوبية": "KOR",
               "كوريا الشمالية": "PRK", "إندونيسيا": "IDN", "اندونيسيا": "IDN", "ماليزيا": "MYS", "سنغافورة": "SGP", "تايلاند": "THA",
               "فيتنام": "VNM", "بنغلاديش": "BGD", "أفغانستان": "AFG", "كندا": "CAN", "المكسيك": "MEX", "البرازيل": "BRA",
               "الأرجنتين": "ARG", "تشيلي": "CHL", "أستراليا": "AUS", "استراليا": "AUS", "نيوزيلندا": "NZL", "جنوب أفريقيا": "ZAF",
               "جنوب افريقيا": "ZAF", "نيجيريا": "NGA", "إثيوبيا": "ETH", "اثيوبيا": "ETH", "كينيا": "KEN", "إسرائيل": "ISR",
               "قبرص": "CYP", "مالطا": "MLT", "أوكرانيا": "UKR", "بولندا": "POL", "النمسا": "AUT", "أيرلندا": "IRL", "ايرلندا": "IRL",
               "فنلندا": "FIN", "المجر": "HUN", "رومانيا": "ROU", "التشيك": "CZE", "تشاد": "TCD", "النيجر": "NER", "مالي": "MLI",
               "السنغال": "SEN", "إريتريا": "ERI", "اريتريا": "ERI", "أوغندا": "UGA", "تنزانيا": "TZA", "غانا": "GHA"}


_AR = re.compile(r"[\u0600-\u06FF]")
_AR_FOLD = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ة": "ه", "ى": "ي", "ؤ": "و", "ئ": "ي", "ـ": None})
_TASHKEEL = re.compile(r"[\u064B-\u0652\u0670]")


def _norm(s: str) -> str:
    """Matching key: Latin names lose accents, case and punctuation; Arabic names lose diacritics, tatweel and the
    alef / taa marbuta / yaa spelling variants (so 'عُمان' = 'عمان', 'سورية' = 'سوريه' = 'سوريا' via the aliases)."""
    s = str(s).strip()
    if _AR.search(s):
        s = _TASHKEEL.sub("", s).translate(_AR_FOLD)
        return re.sub(r"[^0-9\u0600-\u06FF]+", "", s)
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def _drop_al(s: str) -> str:
    """Arabic key without the definite article on each word ('الجمهورية العربية السورية' → 'جمهورية عربية سورية')."""
    return _norm(" ".join(w[2:] if w.startswith("ال") and len(w) > 3 else w for w in str(s).split()))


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
    k = _norm(n)
    if not k:
        return ""
    hit = _T["names"].get(k, "")
    if not hit and _AR.search(str(n)):
        hit = _T["names_noal"].get(_drop_al(n), "")
    return hit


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
