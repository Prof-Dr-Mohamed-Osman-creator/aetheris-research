"""v1.14 Data Hub: the common layer and every connector's parser, with responses in each provider's documented format
(the network is mocked; the platform's 'Connection test' page checks the live services)."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.hub import core, countries as C, dbnomics, imf, sdmx, trade, worldbank  # noqa: E402


@pytest.fixture
def mock_http(monkeypatch, tmp_path):
    monkeypatch.setenv("AETHERIS_DATA_CACHE", str(tmp_path))
    monkeypatch.setattr(core, "_CACHE_DIR", str(tmp_path))
    routes = {}

    def fake(url, params=None, headers=None, timeout=60, retries=2, expect="json"):
        for k, v in routes.items():
            if k in url:
                val = v(url, params or {}) if callable(v) else v
                return val
        raise AssertionError(f"unexpected URL {url}")
    monkeypatch.setattr(core, "http_get", fake)
    return routes


# ---------------------------------------------------------------------------------------------- core
def test_countries_and_periods():
    assert C.to_iso3("Egypt, Arab Rep.") == "EGY" and C.to_iso3("EL") == "GRC" and C.to_iso3("818") == "EGY"
    assert C.to_iso3("ألمانيا") == "DEU" and C.to_iso3("Türkiye") == "TUR" and C.to_iso3("Euro area") == ""
    assert C.name("JPN", "ar") == "اليابان" and len(C.members("all")) >= 190 and len(C.members("EU27")) == 27
    assert core.parse_period("2020-Q3")[0] == pd.Timestamp("2020-07-01") and core.parse_period("2020M11") == (pd.Timestamp("2020-11-01"), "M")
    assert core.parse_period("2019")[1] == "A" and core.parse_period("2020-W01")[1] == "W" and core.parse_period("2020-S2")[0].month == 7


def test_frequency_conversion_and_wide():
    d = pd.DataFrame({"series_id": "X", "indicator": "x", "country": "USA", "period": pd.date_range("2020-01-01", periods=24, freq="MS").strftime("%Y-%m"),
                      "value": np.arange(24.0)})
    t = core.tidy(d, source="t")
    q = core.convert_frequency(t, "Q", "mean")
    assert list(q["value"][:2]) == [1.0, 4.0] and q["freq"].iat[0] == "Q" and q["period"].iat[0] == "2020-Q1"
    a = core.convert_frequency(t, "A", "sum")
    assert list(a["value"]) == [sum(range(12)), sum(range(12, 24))]
    w = core.to_wide(t.assign(country="USA"))
    assert "X" in w.columns and len(w) == 24
    assert core.quality_report(t)["missing in span"].iat[0] == 0


# ---------------------------------------------------------------------------------------------- World Bank
WB_DATA = [{"page": 1, "pages": 1, "per_page": 20000, "total": 3, "sourceid": "2"},
           [{"indicator": {"id": "NY.GDP.MKTP.CD", "value": "GDP (current US$)"}, "country": {"id": "EG", "value": "Egypt, Arab Rep."},
             "countryiso3code": "EGY", "date": "2021", "value": 4.2e11, "unit": "", "obs_status": "", "decimal": 0},
            {"indicator": {"id": "NY.GDP.MKTP.CD", "value": "GDP (current US$)"}, "country": {"id": "EG", "value": "Egypt, Arab Rep."},
             "countryiso3code": "EGY", "date": "2020", "value": 3.8e11, "unit": "", "obs_status": "", "decimal": 0},
            {"indicator": {"id": "NY.GDP.MKTP.CD", "value": "GDP (current US$)"}, "country": {"id": "1W", "value": "World"},
             "countryiso3code": "WLD", "date": "2020", "value": 8.5e13, "unit": "", "obs_status": "", "decimal": 0}]]


def test_worldbank(mock_http):
    mock_http["/indicator?"] = None
    mock_http["api.worldbank.org/v2/indicator"] = [{"page": 1, "pages": 1}, [{"id": "NY.GDP.MKTP.CD", "name": "GDP (current US$)", "unit": "",
                                                                             "source": {"id": "2", "value": "World Development Indicators"}, "sourceNote": "GDP…",
                                                                             "sourceOrganization": "WB"}]]
    mock_http["/country/"] = lambda url, p: WB_DATA
    assert worldbank.search("gdp current")["id"].iat[0] == "NY.GDP.MKTP.CD"
    df, f = worldbank.fetch(["NY.GDP.MKTP.CD"], ["EGY"], 2020, 2021)
    assert len(df) == 3 and set(df["country"]) == {"EGY", "WLD"} and df["freq"].iat[0] == "A"
    assert "World Bank" in f.citation and f.params["source_id"] is None


def test_worldbank_monthly_dates():
    assert worldbank._date_param("2019-03", "2020-11", "M") == "2019M03:2020M11"
    assert core.parse_period("2019M03")[0] == pd.Timestamp("2019-03-01")


# ---------------------------------------------------------------------------------------------- IMF
def test_imf(mock_http):
    mock_http["datamapper/api/v1/indicators"] = {"indicators": {"NGDP_RPCH": {"label": "Real GDP growth", "unit": "Annual percent change",
                                                                             "dataset": "WEO", "description": "…", "source": "WEO"}}}
    mock_http["datamapper/api/v1/NGDP_RPCH"] = {"values": {"NGDP_RPCH": {"USA": {"2022": 2.5, "2023": 2.9, "2030": 2.1}, "EGY": {"2022": 6.7}}}}
    df, f = imf.fetch(["NGDP_RPCH"], ["USA", "EGY"], 2022, 2030)
    assert len(df) == 4 and df.loc[df["period"] == "2030", "projection"].all()
    assert imf.search("real gdp")["id"].tolist() == ["NGDP_RPCH"]
    # a whole region (incl. non-members such as Western Sahara) is fetched for all countries and filtered locally
    seen = []
    mock_http["datamapper/api/v1/NGDP_RPCH"] = lambda url, p: seen.append(url) or {"values": {"NGDP_RPCH": {"EGY": {"2022": 6.7}, "USA": {"2022": 2.5}}}}
    df, _ = imf.fetch(["NGDP_RPCH"], C.members("Africa"), 2022, 2022)
    assert seen[-1].endswith("/NGDP_RPCH") and df["country"].tolist() == ["EGY"]


def test_dbnomics_paging_limit(mock_http):
    calls = []
    mock_http["/v22/datasets/IMF"] = lambda url, p: calls.append(p) or {"datasets": {"docs": [{"code": f"D{p['offset'] + i}"} for i in range(500 if p["offset"] < 500 else 120)],
                                                                         "num_found": 620}}
    ds = dbnomics.datasets("IMF")
    assert len(ds) == 620 and all(c["limit"] <= 500 for c in calls)


# ---------------------------------------------------------------------------------------------- DBnomics
def test_dbnomics(mock_http):
    doc = {"provider_code": "IMF", "dataset_code": "IFS", "dataset_name": "International Financial Statistics", "series_code": "M.EG.PCPI_IX",
           "series_name": "Monthly – Egypt – CPI", "@frequency": "monthly", "period": ["2020-01", "2020-02", "2020-03"],
           "value": [100.0, "NA", 102.5], "dimensions": {"FREQ": "M", "REF_AREA": "EG", "INDICATOR": "PCPI_IX"}}
    mock_http["/v22/series"] = {"series": {"docs": [doc], "num_found": 1}}
    df, f = dbnomics.fetch_series(["IMF/IFS/M.EG.PCPI_IX"])
    assert len(df) == 3 and df["country"].iat[0] == "EGY" and df["freq"].iat[0] == "M" and np.isnan(df["value"].iat[1])
    assert df["series_id"].iat[0] == "IMF/IFS/M.PCPI_IX" and "DBnomics" in f.citation and "IMF" in f.citation


# ---------------------------------------------------------------------------------------------- SDMX
SDMX_CSV = """DATAFLOW,FREQ,UNIT,NA_ITEM,GEO,TIME_PERIOD,OBS_VALUE,OBS_FLAG
ESTAT:NAMA_10_GDP(1.0),A,CP_MEUR,B1GQ,DE,2020,3405430.0,
ESTAT:NAMA_10_GDP(1.0),A,CP_MEUR,B1GQ,DE,2021,3617450.0,
ESTAT:NAMA_10_GDP(1.0),A,CP_MEUR,B1GQ,EL,2021,181500.0,p
"""
SDMX_JSON = {"data": {"dataSets": [{"series": {"0:0:0": {"observations": {"0": [1.18], "1": [1.13]}}}}],
                      "structure": {"dimensions": {"series": [{"id": "FREQ", "values": [{"id": "A"}]}, {"id": "CURRENCY", "values": [{"id": "USD"}]},
                                                              {"id": "REF_AREA", "values": [{"id": "U2"}]}],
                                                   "observation": [{"id": "TIME_PERIOD", "values": [{"id": "2021"}, {"id": "2022"}]}]}}}}
FLOWS_XML = """<?xml version="1.0"?><mes:Structure xmlns:mes="http://www.sdmx.org/resources/sdmxml/schemas/v2_1/message"
 xmlns:str="http://www.sdmx.org/resources/sdmxml/schemas/v2_1/structure" xmlns:com="http://www.sdmx.org/resources/sdmxml/schemas/v2_1/common">
<mes:Structures><str:Dataflows><str:Dataflow id="nama_10_gdp" agencyID="ESTAT" version="1.0"><com:Name xml:lang="de">BIP</com:Name>
<com:Name xml:lang="en">GDP and main components</com:Name></str:Dataflow></str:Dataflows></mes:Structures></mes:Structure>"""


def test_sdmx(mock_http):
    mock_http["/dataflow/"] = FLOWS_XML
    mock_http["/data/nama_10_gdp"] = SDMX_CSV
    flows = sdmx.search("gdp main", ["ESTAT"])
    assert flows["id"].iat[0] == "nama_10_gdp" and flows["name"].iat[0] == "GDP and main components"
    df, f = sdmx.fetch("ESTAT", "nama_10_gdp", "A.CP_MEUR.B1GQ.DE+EL", 2020, 2021, "GDP")
    assert len(df) == 3 and set(df["country"]) == {"DEU", "GRC"} and df["freq"].iat[0] == "A"
    assert df["series_id"].nunique() == 1                                     # one indicator, two countries → one panel column
    raw = sdmx.parse_sdmx_json(SDMX_JSON)
    assert list(raw["OBS_VALUE"]) == [1.18, 1.13] and set(raw["TIME_PERIOD"]) == {"2021", "2022"}
    t = sdmx.to_tidy(raw, "ECB", "EXR")
    assert t["country"].iat[0] == "" and len(t) == 2                          # U2 (euro area) is an aggregate, not a country


# ---------------------------------------------------------------------------------------------- trade
def test_comtrade(mock_http):
    mock_http["comtradeapi"] = {"count": 2, "data": [
        {"refYear": 2022, "period": "2022", "reporterCode": 818, "reporterISO": "EGY", "reporterDesc": "Egypt", "flowCode": "X", "partnerCode": 0,
         "partnerISO": "W00", "partnerDesc": "World", "cmdCode": "TOTAL", "cmdDesc": "All Commodities", "primaryValue": 5.1e10, "netWgt": None,
         "qty": None, "classificationCode": "H6"},
        {"refYear": 2022, "period": "202203", "reporterCode": 818, "reporterISO": "EGY", "reporterDesc": "Egypt", "flowCode": "X", "partnerCode": 276,
         "partnerISO": "DEU", "partnerDesc": "Germany", "cmdCode": "08", "cmdDesc": "Edible fruit and nuts", "primaryValue": 1.2e7, "netWgt": 9e6,
         "qty": 9e6, "qtyUnitAbbr": "kg", "classificationCode": "H6"}], "error": ""}
    df, f = trade.comtrade(["EGY"], ["WLD", "DEU"], ["TOTAL", "08"], [2022])
    assert len(df) == 2 and set(df["partner"]) == {"W00", "DEU"} and df["country"].iat[0] == "EGY"
    assert df.loc[df["partner"] == "DEU", "period"].iat[0] == "2022-03" and "UN Comtrade" in f.citation
    assert trade.search("edible fruit")["id"].str.startswith("HS 08").any()


def test_trademap_file():
    txt = ("List of importing markets for the product exported by Egypt\tProduct : TOTAL All products\n"
           "Unit : US Dollar thousand\n\n"
           "Importers\tExported value in 2020\tExported value in 2021\tExported value in 2022\n"
           "World\t26,815,123\t40,692,018\t51,618,345\n"
           "Italy\t1,500,000\t2,600,000\t3,900,000\n"
           "Türkiye\t1,000,000\t2,000,000\t3,000,000\n")
    df, f = trade.read_trademap(txt.encode(), "export.txt", reporter="EGY")
    assert len(df) == 9 and set(df["partner"]) == {"WLD", "ITA", "TUR"} and set(df["period"]) == {"2020", "2021", "2022"}
    assert df.loc[(df["partner"] == "ITA") & (df["period"] == "2022"), "value"].iat[0] == 3_900_000 and df["unit"].iat[0] == "US Dollar thousand"
    assert (df["flow"] == "X").all() and "Trade Map" in f.citation


def test_trademap_products_layout():
    txt = ("Code\tProduct label\tImported value in 2021-M01\tImported value in 2021-M02\n"
           "'1001\tWheat and meslin\t300\t250\n'0402\tMilk and cream, concentrated\t40\t55\n")
    df, _ = trade.read_trademap(txt.encode(), "x.txt", reporter="EGY")
    assert set(df["product"]) == {"1001", "0402"} and set(df["period"]) == {"2021-01", "2021-02"} and (df["flow"] == "M").all()
    assert df["freq"].iat[0] == "M"
