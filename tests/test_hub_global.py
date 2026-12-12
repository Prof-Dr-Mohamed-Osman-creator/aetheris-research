"""v2.4.1 Data Hub sources for every country: UN SDG database, WHO GHO, World Bank Pink Sheet, Penn World Table and any
Our World in Data chart. Responses follow each provider's public format (network mocked); the live services are checked
from the platform's 'Connection test' page."""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.hub import core, global_files as G, health, registry, replay, sdg  # noqa: E402


@pytest.fixture
def routes(monkeypatch, tmp_path):
    monkeypatch.setattr(core, "_CACHE_DIR", str(tmp_path))
    r, calls = {}, []

    def fake(url, params=None, headers=None, timeout=60, retries=2, expect="json"):
        calls.append((url, params))
        for k, v in r.items():
            if k in url:
                return v(url, params) if callable(v) else v
        raise core.HubError(f"unexpected URL {url}")
    monkeypatch.setattr(core, "http_get", fake)
    r["_calls"] = calls
    return r


# ------------------------------------------------------------------------------------------------ UN SDG
SDG_PAGE = {"totalElements": 4, "totalPages": 1, "pageNumber": 1, "data": [
    {"series": "SI_POV_DAY1", "seriesDescription": "Proportion of population below international poverty line (%)", "indicator": ["1.1.1"],
     "geoAreaCode": "818", "geoAreaName": "Egypt", "timePeriodStart": 2019.0, "value": "1.5",
     "attributes": {"Units": "PERCENT", "Nature": "C"}, "dimensions": {"Age": "ALLAGE", "Sex": "BOTHSEX", "Location": "ALLAREA", "Reporting Type": "G"}},
    {"series": "SI_POV_DAY1", "seriesDescription": "Proportion of population below international poverty line (%)", "indicator": ["1.1.1"],
     "geoAreaCode": "818", "geoAreaName": "Egypt", "timePeriodStart": 2019.0, "value": "2.0",
     "attributes": {"Units": "PERCENT"}, "dimensions": {"Age": "ALLAGE", "Sex": "FEMALE", "Location": "ALLAREA", "Reporting Type": "G"}},
    {"series": "SI_POV_DAY1", "seriesDescription": "Proportion of population below international poverty line (%)", "indicator": ["1.1.1"],
     "geoAreaCode": "356", "geoAreaName": "India", "timePeriodStart": 2021.0, "value": "12.9",
     "attributes": {"Units": "PERCENT"}, "dimensions": {"Age": "ALLAGE", "Sex": "BOTHSEX", "Location": "ALLAREA", "Reporting Type": "G"}},
    {"series": "SI_POV_DAY1", "seriesDescription": "Proportion of population below international poverty line (%)", "indicator": ["1.1.1"],
     "geoAreaCode": "1", "geoAreaName": "World", "timePeriodStart": 2019.0, "value": "8.9",
     "attributes": {"Units": "PERCENT"}, "dimensions": {"Age": "ALLAGE", "Sex": "BOTHSEX", "Location": "ALLAREA", "Reporting Type": "G"}},
]}
SDG_LIST = [{"goal": ["1"], "target": ["1.1"], "indicator": ["1.1.1"], "release": "2026.Q2.G.01", "code": "SI_POV_DAY1",
             "description": "Proportion of population below international poverty line (%)"},
            {"goal": ["2"], "target": ["2.2"], "indicator": ["2.2.1"], "release": "2026.Q2.G.01", "code": "SH_STA_STNT",
             "description": "Proportion of children moderately or severely stunted (%)"}]


def test_sdg_parse_fetch_and_search(routes):
    routes["Series/Data"] = SDG_PAGE
    routes["Series/List"] = SDG_LIST
    df, f = sdg.fetch(["SI_POV_DAY1"], ["Egypt", "IND"], 2015, 2025, totals_only=True, regions=True)
    params = routes["_calls"][0][1]
    assert ("areaCode", "818") in params and ("areaCode", "356") in params and ("seriesCode", "SI_POV_DAY1") in params
    egy = df[df["country"] == "EGY"]
    assert len(egy) == 1 and egy["value"].iloc[0] == 1.5 and egy["unit"].iloc[0] == "PERCENT"   # female row dropped (totals only)
    assert set(df["country"]) == {"EGY", "IND", ""} and "United Nations" in f.citation and df["period"].iloc[0] == "2019"
    full, _ = sdg.fetch(["SI_POV_DAY1"], ["EGY"], totals_only=False)
    assert full["series_id"].nunique() == 2                              # each breakdown is its own series
    hits = sdg.search("stunted children")
    assert list(hits["id"]) == ["SH_STA_STNT"]


def test_sdg_paging(routes):
    pages = []

    def pager(url, params):
        p = dict(params)["page"]
        pages.append(p)
        return {**SDG_PAGE, "totalPages": 3, "data": SDG_PAGE["data"][:1]}
    routes["Series/Data"] = pager
    sdg.fetch(["SI_POV_DAY1"], ["EGY"])
    assert pages == [1, 2, 3]


# ------------------------------------------------------------------------------------------------ WHO GHO
WHO = {"value": [
    {"IndicatorCode": "WHOSIS_000001", "SpatialDimType": "COUNTRY", "SpatialDim": "EGY", "TimeDim": 2019, "Dim1Type": "SEX", "Dim1": "SEX_BTSX",
     "NumericValue": 71.8, "Low": None, "High": None},
    {"IndicatorCode": "WHOSIS_000001", "SpatialDimType": "COUNTRY", "SpatialDim": "EGY", "TimeDim": 2019, "Dim1Type": "SEX", "Dim1": "SEX_FMLE",
     "NumericValue": 74.1},
    {"IndicatorCode": "WHOSIS_000001", "SpatialDimType": "REGION", "SpatialDim": "EMR", "TimeDim": 2019, "Dim1Type": "SEX", "Dim1": "SEX_BTSX",
     "NumericValue": 69.7},
    {"IndicatorCode": "WHOSIS_000001", "SpatialDimType": "COUNTRY", "SpatialDim": "DEU", "TimeDim": 2019, "Dim1Type": "SEX", "Dim1": "SEX_BTSX",
     "NumericValue": 81.7},
]}


def test_who_fetch_filter_and_parse(routes):
    routes["ghoapi.azureedge.net/api/WHOSIS_000001"] = WHO
    df, f = health.fetch(["WHOSIS_000001"], ["EGY", "DEU"], 2015, 2020)
    flt = routes["_calls"][0][1]["$filter"]
    assert "SpatialDim eq 'EGY'" in flt and "TimeDim ge 2015" in flt and "TimeDim le 2020" in flt
    assert sorted(df["country"]) == ["DEU", "EGY"] and df.loc[df["country"] == "EGY", "value"].iloc[0] == 71.8
    assert df["indicator"].iloc[0].startswith("Life expectancy") and "World Health Organization" in f.citation
    both, _ = health.fetch(["WHOSIS_000001"], ["EGY"], both_sexes_only=False)
    assert both["series_id"].nunique() == 2 and "WHOSIS_000001[FMLE]" in set(both["series_id"])


def test_who_search(routes):
    routes["/api/Indicator"] = {"value": [{"IndicatorCode": "NCD_BMI_30A", "IndicatorName": "Prevalence of obesity among adults"},
                                          {"IndicatorCode": "WHOSIS_000001", "IndicatorName": "Life expectancy at birth (years)"}]}
    assert list(health.search("obesity adults")["id"]) == ["NCD_BMI_30A"]


# ------------------------------------------------------------------------------------------------ Pink Sheet
def _pink_sheet(freq="M"):
    rows = [["World Bank Commodity Price Data (The Pink Sheet)", None, None, None],
            ["Updated on December 2, 2026", None, None, None],
            [None, None, None, None],
            [None, "Crude oil, average", "Wheat, US HRW", "Gold"],
            [None, "($/bbl)", "($/mt)", "($/troy oz)"]]
    if freq == "M":
        rows += [["1960M01", 1.63, 63.4, 35.27], ["1960M02", 1.63, "…", 35.27], ["2026M10", 66.1, 245.3, 3990.0]]
    else:
        rows += [[1960, 1.63, 60.0, 35.27], [2025, 69.0, 240.0, 3400.0]]
    rows += [[None, None, None, None], ["Note: prices are nominal", None, None, None]]
    return pd.DataFrame(rows)


def test_pink_sheet_parser():
    t = G.parse_pink_sheet(_pink_sheet("M"), "M")
    assert set(t["series_id"]) == {"crude_oil_average", "wheat_us_hrw", "gold"}
    assert t.loc[t["series_id"] == "gold", "unit"].iloc[0] == "$/troy oz" and "2026-10" in set(t["period"])
    assert len(t[t["series_id"] == "wheat_us_hrw"]) == 2                    # the '…' cell is missing, not zero
    a = G.parse_pink_sheet(_pink_sheet("A"), "A")
    assert set(a["period"]) == {"1960", "2025"}
    with pytest.raises(core.HubError):
        G.parse_pink_sheet(pd.DataFrame([["no data here", 1]]), "M")


def test_pink_fetch_from_file(monkeypatch, tmp_path):
    path = tmp_path / "pink.xlsx"
    with pd.ExcelWriter(path) as w:
        pd.DataFrame([["x"]]).to_excel(w, sheet_name="AFOSHEET", header=False, index=False)
        _pink_sheet("M").to_excel(w, sheet_name="Monthly Prices", header=False, index=False)
    monkeypatch.setattr(core, "download", lambda url, name, **k: str(path))
    df, f = G.pink_fetch(["crude_oil_average", "gold"], "M", 2000, 2026)
    assert set(df["series_id"]) == {"crude_oil_average", "gold"} and df["date"].iloc[0] == pd.Timestamp("2026-10-01")
    assert (df["freq"] == "M").all() and "World Bank" in f.citation


# ------------------------------------------------------------------------------------------------ PWT
def test_pwt_parse_and_fetch(monkeypatch, tmp_path):
    raw = pd.DataFrame({"countrycode": ["EGY", "EGY", "DEU"], "country": ["Egypt", "Egypt", "Germany"], "currency_unit": ["Pound", "Pound", "Euro"],
                        "year": [2018, 2019, 2019], "rgdpna": [1.0e6, 1.05e6, 4.4e6], "pop": [98.4, 100.4, 83.1], "hc": [2.4, 2.41, np.nan],
                        "i_outlier": [0, 0, 0]})
    path = tmp_path / "pwt.xlsx"
    with pd.ExcelWriter(path) as w:
        pd.DataFrame({"Info": ["Penn World Table 11.0"]}).to_excel(w, sheet_name="Info", index=False)
        raw.to_excel(w, sheet_name="Data", index=False)
    monkeypatch.setattr(core, "download", lambda url, name, **k: str(path))
    G._PWT_CACHE.clear()
    df, f = G.pwt_fetch(["rgdpna", "hc"], ["EGY"], 2019, 2019)
    assert set(df["series_id"]) == {"rgdpna", "hc"} and len(df) == 2 and df["country_name"].iloc[0] == "Egypt"
    assert "Feenstra" in f.citation and "10.34894/FABVLR" in f.citation
    assert "i_outlier" not in set(G.pwt_table()["series_id"])
    G._PWT_CACHE.clear()
    with pytest.raises(core.HubError):
        G.parse_pwt(pd.DataFrame({"a": [1]}))


# ------------------------------------------------------------------------------------------------ OWID grapher
CSV = "Entity,Code,Year,life_expectancy_0\nEgypt,EGY,2000,68.6\nEgypt,EGY,2021,70.2\nWorld,OWID_WRL,2021,71.0\nAfrica,,2021,61.7\nBrazil,BRA,2021,72.8\n"
META = {"chart": {"title": "Life expectancy", "citation": "UN WPP (2024); HMD (2024)"},
        "columns": {"life_expectancy_0": {"titleShort": "Life expectancy at birth", "titleLong": "Period life expectancy at birth", "unit": "years"}}}


def test_grapher_slug_and_fetch(routes):
    assert G.slug_of("https://ourworldindata.org/grapher/life-expectancy?tab=chart&country=EGY") == "life-expectancy"
    assert G.slug_of("Life-Expectancy") == "life-expectancy"
    with pytest.raises(core.HubError):
        G.slug_of("../../etc/passwd; rm")
    routes["life-expectancy.csv"] = CSV
    routes["life-expectancy.metadata.json"] = META
    df, f = G.grapher_fetch(["life-expectancy"], [], 1990, 2030)
    assert set(df["country"]) == {"EGY", "BRA"}                               # aggregates dropped by default
    assert df["unit"].iloc[0] == "years" and df["indicator"].iloc[0] == "Period life expectancy at birth"
    assert df["series_id"].iloc[0] == "life-expectancy:life_expectancy_0" and "UN WPP" in f.citation
    agg, _ = G.grapher_fetch(["life-expectancy"], [], aggregates=True)
    assert {"World", "Africa"} <= set(agg["country_name"])
    egy, _ = G.grapher_fetch(["life-expectancy"], ["EGY"], 2010, 2030)
    assert list(egy["value"]) == [70.2]


def test_grapher_without_metadata(routes):
    routes["life-expectancy.csv"] = CSV
    df, _ = G.grapher_fetch(["life-expectancy"], ["BRA"])
    assert df["indicator"].iloc[0] == "life-expectancy" and len(df) == 1


# ------------------------------------------------------------------------------------------------ wiring
def test_registered_everywhere():
    for k in ("sdg", "who", "pink", "pwt", "grapher"):
        assert k in registry.SOURCES and callable(registry.SOURCES[k]["probe"]) and k in replay.FETCHERS
    assert callable(registry.SOURCES["sdg"]["search"]) and callable(registry.SOURCES["who"]["search"])


def test_replay_extends_new_sources(routes):
    routes["ghoapi.azureedge.net/api/WHOSIS_000001"] = WHO
    df, meta = replay.run("who", {"codes": ["WHOSIS_000001"], "countries": ["EGY"], "start": 2015, "end": 2020})
    assert meta["replay"]["kind"] == "who" and replay.extend_args("who", meta["replay"]["args"])["end"] >= 2026


@pytest.mark.parametrize("page", ["sdg", "who", "pink", "pwt", "grapher"])
@pytest.mark.parametrize("lang", ["en", "ar"])
def test_new_pages_render(page, lang, routes):
    from tests.strict_render import assert_renders
    routes["Series/List"] = SDG_LIST
    routes["/api/Indicator"] = {"value": []}
    assert_renders(lang, label=f"hub/{page}/{lang}", nav="data_hub", hub_page=page)


def test_grapher_fetch_button_end_to_end(routes):
    from tests.strict_render import run_page
    routes["life-expectancy.csv"] = CSV
    routes["life-expectancy.metadata.json"] = META
    at, why = run_page("en", nav="data_hub", hub_page="grapher", gr_pop=["life-expectancy"], gr_c=["EGY", "BRA"])
    assert not why
    at.button(key="gr_go").click().run()
    res = at.session_state["_hub_gr"] if "_hub_gr" in at.session_state else None
    assert res is not None and set(res[0]["country"]) <= {"EGY", "BRA"} and not at.exception


def test_breakdown_ids_are_readable(routes):
    """Breakdown parts that never vary are dropped from the column name (live report: MDG_0000000007[BTSX|YEARSUNDER5|TOTL])."""
    rows = [{"SpatialDimType": "COUNTRY", "SpatialDim": c, "TimeDim": 2020, "Dim1Type": "SEX", "Dim1": "SEX_BTSX", "Dim2": "AGEGROUP_YEARSUNDER5",
             "Dim3": q, "NumericValue": v} for c in ("EGY", "BRA") for q, v in (("TOTL", 20.0), ("WEALTHQUINTILE_WQ1", 30.0))]
    routes["ghoapi.azureedge.net/api/MDG_0000000007"] = {"value": rows}
    df, _ = health.fetch(["MDG_0000000007"], ["EGY", "BRA"])
    assert set(df["series_id"]) == {"MDG_0000000007[TOTL]", "MDG_0000000007[WQ1]"}
    assert any(i.startswith("Under-five mortality rate") and i.endswith("[WQ1]") for i in df["indicator"])
    routes["ghoapi.azureedge.net/api/MDG_0000000007"] = {"value": [r for r in rows if r["Dim3"] == "TOTL"]}
    df2, _ = health.fetch(["MDG_0000000007"], ["EGY", "BRA"])
    assert set(df2["series_id"]) == {"MDG_0000000007"}
    routes["Series/Data"] = SDG_PAGE
    s, _ = sdg.fetch(["SI_POV_DAY1"], ["EGY"], totals_only=False)
    assert set(s["series_id"]) == {"SI_POV_DAY1[Sex=BOTHSEX]", "SI_POV_DAY1[Sex=FEMALE]"}
