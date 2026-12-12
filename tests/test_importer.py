"""v2.4.2 smart importer for official tables (statistics offices, ministries, central banks): reading Excel / CSV as
published, cell cleaning (Arabic digits, separators, brackets, missing marks), period parsing (years, fiscal years,
quarters, months in English and Arabic), header / unit / source / end-of-table detection, layouts and label roles,
the panel output, Arabic country names, and the basket's import page (render, save, merge with a match report)."""
import io
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data import importer as I  # noqa: E402
from data.hub import countries as C  # noqa: E402


def _xlsx(rows, sheets=None) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf) as w:
        for name, r in (sheets or {"Sheet1": rows}).items():
            pd.DataFrame(r).to_excel(w, sheet_name=name, header=False, index=False)
    return buf.getvalue()


CAPMAS = [["جدول (3-1) عدد السكان حسب المحافظات", None, None, None], ["(بالألف نسمة)", None, None, None],
          ["المحافظة", "٢٠١٩/٢٠٢٠", "2020/21", "2021/2022*"], ["القاهرة", "9,540", "9,720", "9,900"], ["الجيزة", "8,900", "..", "9,250"],
          ["الإسكندرية", "5,380", "5,450", "5,500"], ["الإجمالي", "100,000", "101,500", "103,000"], [None, None, None, None],
          ["المصدر: الجهاز المركزي للتعبئة العامة والإحصاء", None, None, None], ["* بيانات أولية", None, None, None]]


# ---------------------------------------------------------------------------------------------- cells
@pytest.mark.parametrize("cell,expected", [("1,234.5", 1234.5), ("(12)", -12.0), ("٣٤٫٥", 34.5), ("12.5%", 12.5), ("1.234,5", 1234.5),
                                           ("45*", 45.0), ("12,5", 12.5), ("٬١٢٣", np.nan), (7, 7.0), ("−3.2", -3.2)])
def test_to_number(cell, expected):
    got = I.to_number(cell)
    assert (np.isnan(got) and np.isnan(expected)) or got == pytest.approx(expected)


@pytest.mark.parametrize("cell", ["..", "-", "—", "n.a.", "غ.م", "غير متاح", "", None, "x", "text"])
def test_missing_marks(cell):
    assert np.isnan(I.to_number(cell))


@pytest.mark.parametrize("cell,label,year,freq", [
    ("2019م", "2019", 2019, "A"), ("عام 2020", "2020", 2020, "A"), (2019.0, "2019", 2019, "A"), ("٢٠١٨", "2018", 2018, "A"),
    ("2019/20", "2019/2020", 2020, "FY"), ("2020-21", "2020/2021", 2021, "FY"), ("FY2021", "FY2021", 2021, "FY"),
    ("Q3 2021", "2021Q3", 2021, "Q"), ("2021-Q1", "2021Q1", 2021, "Q"), ("الربع الثاني 2022", "2022Q2", 2022, "Q"),
    ("يناير 2023", "2023-01", 2023, "M"), ("Mar-2024", "2024-03", 2024, "M"), ("كانون الثاني 2020", "2020-01", 2020, "M")])
def test_parse_period(cell, label, year, freq):
    p = I.parse_period(cell)
    assert (p["label"], p["year"], p["freq"]) == (label, year, freq)


def test_parse_period_rejects_and_flags():
    assert I.parse_period("123") is None and I.parse_period("Cairo") is None and I.parse_period("2019/2025") is None
    assert I.parse_period("2021 (p)")["provisional"] and I.parse_period("2021*")["provisional"]
    assert I.parse_period("2019/2020", fiscal="start")["year"] == 2019


def test_units():
    assert I.unit_from("(بالألف نسمة)") == "بالألف نسمة"
    assert I.unit_from("Unit: US$ million") == "US$ million"
    assert I.unit_from("GDP growth (annual %)") == "annual %"
    assert I.unit_from("Table 3 (continued)") == ""
    assert I.title_name("جدول (3-1) عدد السكان حسب المحافظات") == "عدد السكان حسب المحافظات"
    assert I.title_name("Table 5. GDP growth (annual %)") == "GDP growth"


# ---------------------------------------------------------------------------------------------- countries
@pytest.mark.parametrize("name,iso", [("جمهورية مصر العربية", "EGY"), ("مصر", "EGY"), ("السعودية", "SAU"), ("الإمارات العربية المتحدة", "ARE"),
                                      ("الولايات المتحدة الأمريكية", "USA"), ("United States", "USA"), ("عُمان", "OMN"),
                                      ("الجمهورية العربية السورية", "SYR"), ("جمهوريه مصر العربيه", "EGY"), ("Korea, Rep.", "KOR"),
                                      ("القاهرة", ""), ("World", ""), ("العالم", ""), ("   ", "")])
def test_arabic_country_names(name, iso):
    """Multi-word Arabic names used to collapse to an empty key and all match one wrong country."""
    assert C.to_iso3(name) == iso


# ---------------------------------------------------------------------------------------------- tables
def test_capmas_style_sheet():
    raw = I.read_tables(_xlsx(CAPMAS), "t.xlsx")["Sheet1"]
    plan = I.analyse(raw)
    assert (plan["header_row"], plan["header_rows"], plan["layout"]) == (2, 1, "wide")
    assert plan["unit"] == "بالألف نسمة" and plan["source"] == "الجهاز المركزي للتعبئة العامة والإحصاء"
    assert plan["roles"] == {0: "region"} and I.has_fiscal(raw, plan)
    long, rep = I.build(raw, plan, country="EGY")
    assert rep["observations"] == 11 and rep["provisional"] == 4 and rep["units"] == 4 and rep["periods"] == "2019/2020 → 2021/2022"
    assert set(long["country"]) == {"EGY"} and long["indicator"].iat[0] == "عدد السكان حسب المحافظات"
    w, labels = I.panel(long)
    assert list(w.columns) == ["country", "country_name", "region", "period", "year", "عدد السكان حسب المحافظات"]
    assert w["region"].iat[0] == "القاهرة" and w["year"].iat[0] == 2020 and w.iloc[0, -1] == 9540
    assert labels["عدد السكان حسب المحافظات"].endswith("(بالألف نسمة)")


def test_countries_in_rows_csv():
    text = "Table 5. GDP growth (annual %)\nCountry,2018,2019,2020\nEgypt,5.3,5.6,3.6\nالسعودية,2.5,0.3,-4.1\nWorld,3.2,2.6,-3.1\nSource: IMF\n"
    raw = I.read_tables(text.encode("cp1256"), "g.csv")["data"]
    plan = I.analyse(raw)
    assert plan["roles"] == {0: "country"} and plan["source"] == "IMF"
    long, rep = I.build(raw, plan)
    assert rep["unmatched_countries"] == ["World"]
    w, labels = I.panel(long)
    assert list(w["country"].unique()) == ["EGY", "SAU", "World"] and list(w.columns) == ["country", "country_name", "year", "GDP growth"]
    assert w.loc[w["country"] == "SAU", "country_name"].iat[0] == "Saudi Arabia"


def test_long_table_years_in_rows():
    text = "البيان,,\nالسنة,الناتج المحلي (مليون جنيه),الصادرات (مليون دولار)\n2018,100,20\n2019,110,22\n2020,120,\n"
    raw = I.read_tables(text.encode(), "a.csv")["data"]
    plan = I.analyse(raw)
    assert plan["layout"] == "long" and plan["time_col"] == 0
    long, _ = I.build(raw, plan, country="EGY")
    w, labels = I.panel(long)
    assert list(w.columns) == ["country", "country_name", "year", "الناتج المحلي", "الصادرات"]
    assert labels == {"الناتج المحلي": "الناتج المحلي (مليون جنيه)", "الصادرات": "الصادرات (مليون دولار)"}


def test_countries_across_columns():
    raw = I.read_tables(b"Inflation (%)\nYear,Egypt,Jordan,Morocco\n2020,5.0,0.4,0.7\n2021,5.2,1.3,1.4\n", "b.csv")["data"]
    plan = I.analyse(raw)
    assert plan["countries_across"]
    w, labels = I.panel(I.build(raw, plan)[0])
    assert list(w["country"].unique()) == ["EGY", "JOR", "MAR"] and labels == {"Inflation": "Inflation (%)"}


def test_two_row_header_and_quarters():
    rows = [["Population by governorate and sex", None, None, None, None], ["Governorate", "2020", None, "2021", None],
            [None, "Male", "Female", "Male", "Female"], ["Cairo", 1, 2, 3, 4], ["Giza", 5, 6, 7, 8]]
    raw = I.read_tables(_xlsx(rows), "x.xlsx")["Sheet1"]
    plan = I.analyse(raw)
    assert plan["header_rows"] == 2 and plan["columns"][1] == "2020 | Male" and plan["roles"] == {0: "region"}
    w, _ = I.panel(I.build(raw, plan, country="EGY")[0])
    assert list(w.columns) == ["country", "country_name", "region", "year", "Male", "Female"] and w["Female"].tolist() == [2, 4, 6, 8]
    q = I.read_tables("المؤشر,الربع الأول 2023,الربع الثاني 2023\nالبطالة (%),7.0,7.1\n".encode(), "q.csv")["data"]
    w, labels = I.panel(I.build(q, I.analyse(q), country="EGY")[0])
    assert list(w.columns) == ["country", "country_name", "period", "date", "البطالة"] and w["period"].tolist() == ["2023Q1", "2023Q2"]


def test_indicators_in_rows_and_text_cells():
    text = "البيان,2020,2021\nالناتج المحلي الإجمالي (مليار جنيه),5000,6000\nمعدل التضخم (%),5.1,غير متاح\nملاحظة: بيانات تقديرية,,\n"
    raw = I.read_tables(text.encode(), "c.csv")["data"]
    plan = I.analyse(raw)
    assert plan["roles"] == {0: "indicator"} and plan["data_end"] == 3
    long, rep = I.build(raw, plan, country="EGY")
    assert rep["indicators"] == 2 and rep["text_cells_n"] == 0
    assert long.loc[long["indicator"] == "معدل التضخم", "unit"].iat[0] == "%"


def test_multi_sheet_workbook_and_bad_files():
    t = I.read_tables(_xlsx(None, {"2020": CAPMAS, "empty": [[None]], "notes": [["only text"]]}), "w.xlsx")
    assert list(t) == ["2020", "notes"]
    with pytest.raises(ValueError):
        I.read_tables(b"%PDF-1.4", "t.pdf")
    with pytest.raises(ValueError):
        I.read_tables(b"not a workbook", "t.xlsx")
    raw = I.read_tables(b"title only\nnothing here\n", "e.csv")["data"]
    with pytest.raises(ValueError):
        I.build(raw, I.analyse(raw))


def test_import_merges_with_world_bank_panel():
    from data import basket_ops as B
    wb = pd.DataFrame({"country": ["EGY", "EGY", "SAU"], "country_name": ["Egypt", "Egypt", "Saudi Arabia"], "year": [2019, 2020, 2020],
                       "NY.GDP.MKTP.CD": [1.0, 2.0, 3.0]})
    raw = I.read_tables("الدولة,2019,2020\nجمهورية مصر العربية,10,11\nالمملكة العربية السعودية,,12\n".encode(), "m.csv")["data"]
    w, _ = I.panel(I.build(raw, I.analyse(raw), indicator="الاستثمار")[0])
    merged, rep = B.smart_merge(wb, w, how="left")
    assert rep["matched"] == 3 and merged["الاستثمار"].tolist() == [10, 11, 12]


# ---------------------------------------------------------------------------------------------- the page
def _src(rows=CAPMAS):
    return {"_bk_im_src": ("capmas.xlsx", _xlsx(rows))}


@pytest.mark.parametrize("lang", ["en", "ar"])
def test_import_page_renders(lang):
    from tests.strict_render import assert_renders
    wb = pd.DataFrame({"country": ["EGY"], "year": [2020], "x": [1.0]})
    state = {"aetheris_datasets": {"WB": {"df": wb, "source": "global", "meta": {"citations": ["c"], "labels": {}}}},
             "aetheris_active_name": "WB", "aetheris_memory": wb}
    at = assert_renders(lang, label=f"import/{lang}", nav="data_hub", bk_page="import", **state, **_src())
    assert any("2019/2020" in str(df.value.to_string()) for df in at.dataframe)


def test_import_from_empty_basket_saves_dataset():
    from tests.strict_render import run_page
    at, why = run_page("en", nav="data_hub", bk_im_0_ctry="EGY", **_src())
    assert not why, why
    at.button(key="bk_im_sv").click().run()
    assert not at.exception
    ds = at.session_state["aetheris_datasets"]
    (name, entry), = ds.items()
    assert name == "عدد السكان حسب المحافظات" and entry["source"] == "import"
    assert entry["df"]["country"].eq("EGY").all() and "region" in entry["df"]
    assert "الجهاز المركزي للتعبئة العامة والإحصاء" in entry["meta"]["citations"][0]


def test_import_merge_into_basket():
    from tests.strict_render import run_page
    wb = pd.DataFrame({"country": ["EGY", "EGY"], "country_name": ["Egypt"] * 2, "year": [2020, 2021], "NY.GDP.MKTP.CD": [1.0, 2.0]})
    state = {"aetheris_datasets": {"WB": {"df": wb, "source": "global", "meta": {"citations": ["c"], "labels": {}}}},
             "aetheris_active_name": "WB", "aetheris_memory": wb}
    rows = [["Investment (EGP bn)", None, None], ["Country", "2020", "2021"], ["Egypt", "10", "11"]]
    at, why = run_page("en", nav="data_hub", bk_page="import", bk_im_act="merge", **state, **_src(rows))
    assert not why, why
    at.button(key="bk_im_msv").click().run()
    assert not at.exception
    name = at.session_state["aetheris_active_name"]
    df = at.session_state["aetheris_datasets"][name]["df"]
    assert df["Investment"].tolist() == [10, 11]
    assert at.session_state["aetheris_datasets"][name]["meta"]["citations"][0] == "c"
