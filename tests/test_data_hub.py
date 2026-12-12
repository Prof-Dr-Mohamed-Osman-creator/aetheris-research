"""v1.14 Data Hub: the common layer and every connector's parser, with responses in each provider's documented format
(the network is mocked; the platform's 'Connection test' page checks the live services)."""
import json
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


# ---------------------------------------------------------------------------------------------- v1.14 phase 2
# Real provider snapshots (FAOSTAT bulk files and catalogue, CCKP JSON, Ember CSV; CC BY 4.0), cut by the
# environment-dashboard project (github.com/abhartia/environment-dashboard, accessed 2026-10).
FX = os.path.join(os.path.dirname(__file__), "fixtures", "v114")


def _fao_zip(tmp_path, csv_name, member):
    import zipfile
    zp = tmp_path / (member + ".zip")
    with zipfile.ZipFile(zp, "w") as z:
        z.write(os.path.join(FX, csv_name), member)
    return str(zp)


def test_fao_bulk(mock_http, tmp_path, monkeypatch):
    from data.hub import fao
    mock_http["datasets_E.json"] = json.load(open(os.path.join(FX, "fao_datasets.json")))
    zips = {"GT": _fao_zip(tmp_path, "fao_emissions_brazil.csv", "Emissions_Totals_E_All_Data_(Normalized).csv"),
            "RL": _fao_zip(tmp_path, "fao_landuse.csv", "Inputs_LandUse_E_All_Data_(Normalized).csv")}
    monkeypatch.setattr(core, "download", lambda url, name, **k: zips[name.split("_")[1].split(".")[0]])
    cat = fao.catalogue()
    assert {"GT", "RL", "QCL"} <= set(cat["code"]) and cat.set_index("code").loc["QCL", "mb"] > 20
    assert "QCL" in set(fao.search("crops livestock")["id"])
    df, f = fao.fetch_bulk("GT", countries=["BRA"], start=2000, end=2010)
    assert len(df) == 11 and set(df["country"]) == {"BRA"} and df["unit"].iat[0] == "kt" and df["freq"].iat[0] == "A"
    assert df["indicator"].iat[0] == "Agrifood systems — Emissions (CO2eq) (AR5)" and "FAOSTAT" in f.citation
    assert abs(df.loc[df["period"] == "2000", "value"].iat[0] - float(pd.read_csv(os.path.join(FX, "fao_emissions_brazil.csv"))
                                                                      .query("Year == 2000")["Value"].iat[0])) < 1e-6
    # regional aggregates (World = 5000) only on request
    assert fao.fetch_bulk("RL", start=1961, end=1962)[0].empty
    w, _ = fao.fetch_bulk("RL", items=["6610"], elements=["5110"], aggregates=True, start=1961, end=1962)
    assert len(w) == 2 and w["country_name"].iat[0] == "World" and w["value"].iat[0] == 4518546.2
    dims = fao.dimensions("RL")
    assert dims["item"]["6620"] == "Cropland" and dims["unit"]["6610|5110"] == "1000 ha"


def test_cckp(mock_http):
    from data.hub import climate
    era5 = json.load(open(os.path.join(FX, "cckp_era5_tas_global.json")))
    sub = json.load(open(os.path.join(FX, "cckp_cmip6_hd35_subnat.json")))
    seen = []

    def route(url, p):
        seen.append(url)
        if "1950-2025" in url and url.endswith("/EGY"):
            return {"metadata": era5["metadata"], "data": {"EGY": {k: v + 9 for k, v in era5["data"]["GLOBAL"].items()}}}
        if "all_countries_subnationals" in url and "2015-2100" in url:
            return sub
        raise core.HubError("Not found at the provider (404)")
    mock_http["cckpapi.worldbank.org"] = route
    df, f = climate.cckp_fetch(["tas"], ["EGY"], collection="era5", start=2000, end=2025)
    assert len(df) == 26 and df["period"].iat[0] == "2000" and df["unit"].iat[0] == "°C" and df["country"].iat[0] == "EGY"
    assert "1950-2025" in f.url and "Climate Change Knowledge Portal" in f.citation
    giza = "EGY.4076561520"
    assert climate.region_options("EGY")[giza] == "Giza" and len(climate.region_options("EGY")) == 27
    regs = list(climate.region_options("EGY"))
    d2, _ = climate.cckp_fetch(["hd35"], regions_codes=regs, collection="cmip6", scenario="ssp245", statistic="median")
    assert len(d2) == 27 and set(d2["country"]) == {"EGY"} and "Giza" in set(d2["region_name"]) and d2["period"].iat[0] == "2040"
    # vintages are tried newest first: the 2025 vintage answers for ERA5, so no older URL was requested
    assert not any("1950-2024" in u for u in seen)


def test_power_and_openmeteo(mock_http):
    from data.hub import climate
    mock_http["power.larc.nasa.gov"] = {"header": {"fill_value": -999.0}, "parameters": {"T2M": {"units": "C", "longname": "Temperature at 2 Meters"}},
                                        "properties": {"parameter": {"T2M": {"202001": 14.1, "202002": -999.0, "202013": 22.0}}}}
    df, _ = climate.power_fetch([{"name": "Cairo", "lat": 30.0, "lon": 31.2}], ["T2M"], 2020, 2020)
    assert len(df) == 2 and df["period"].tolist() == ["2020-01", "2020-02"] and np.isnan(df["value"].iat[1]) and df["unit"].iat[0] == "C"
    mock_http["archive-api.open-meteo.com"] = [{"daily_units": {"precipitation_sum": "mm"}, "daily": {"time": ["2024-01-01", "2024-01-02"], "precipitation_sum": [0.0, 1.5]}},
                                               {"daily_units": {"precipitation_sum": "mm"}, "daily": {"time": ["2024-01-01", "2024-01-02"], "precipitation_sum": [3.0, None]}}]
    pts = climate.parse_points("Cairo, 30.04, 31.24\nAswan; 24.09; 32.90")
    assert [p["name"] for p in pts] == ["Cairo", "Aswan"]
    h, _ = climate.openmeteo_history(pts, ["precipitation_sum"], "2024-01-01", "2024-01-02")
    assert len(h) == 4 and h["freq"].iat[0] == "D" and h.groupby("country_name")["value"].sum()["Aswan"] == 3.0
    mock_http["climate-api.open-meteo.com"] = {"daily_units": {"temperature_2m_mean_MRI_AGCM3_2_S": "°C"},
                                               "daily": {"time": ["2050-07-01"], "temperature_2m_mean_MRI_AGCM3_2_S": [31.0], "temperature_2m_mean_EC_Earth3P_HR": [30.0]}}
    c, _ = climate.openmeteo_climate(pts[:1], ["temperature_2m_mean"], "2050-07-01", "2050-07-01", ["MRI_AGCM3_2_S", "EC_Earth3P_HR"])
    assert set(c["model"]) == {"MRI_AGCM3_2_S", "EC_Earth3P_HR"} and len(c) == 2


def test_ember(monkeypatch):
    from data.hub import energy
    monkeypatch.setattr(core, "download", lambda url, name, **k: os.path.join(FX, "ember_yearly.csv" if "yearly" in url else "ember_monthly.csv"))
    df, f = energy.fetch(["Generation (TWh)", "Share of generation (%)"], ["Hydro", "Coal"], ["ZWE"], 2020, 2020)
    v = df.set_index("series_id")["value"]
    assert len(df) == 4 and v["Generation_—_Hydro"] == 3.81 and v["Share_of_generation_—_Coal"] == 40.835 and set(df["country"]) == {"ZWE"}
    m, _ = energy.fetch(["Generation (TWh)"], ["Solar"], freq="M", start=2019, end=2019)
    assert len(m) and m["freq"].iat[0] == "M" and "Ember" in f.citation


def test_worldbank_falls_back_to_dbnomics_when_down(mock_http, monkeypatch):
    """Live report (Dec 2026): the World Bank API answered 503 after a minute. WDI series then come from DBnomics."""
    import time as _t
    monkeypatch.setattr(_t, "sleep", lambda s: None)

    def down(url, p):
        raise core.HubError("Provider error 503: The service is unavailable.")
    mock_http["api.worldbank.org"] = down
    asked = []

    def mirror(url, p):
        asked.append(p["series_ids"])
        docs = [{"provider_code": "WB", "dataset_code": "WDI", "dataset_name": "World Development Indicators",
                 "series_code": f"A-NY.GDP.MKTP.CD-{c}", "series_name": f"GDP (current US$) – {c}", "@frequency": "annual",
                 "period": ["2020", "2021"], "value": [v, v * 1.1], "dimensions": {"frequency": "A", "indicator": "NY.GDP.MKTP.CD", "country": c}}
                for c, v in (("EGY", 3.8e11), ("USA", 2.1e13))]
        return {"series": {"docs": docs, "num_found": 2}}
    mock_http["/v22/series"] = mirror
    df, f = worldbank.fetch(["NY.GDP.MKTP.CD"], ["EGY", "USA"], 2020, 2021)
    assert asked == ["WB/WDI/A-NY.GDP.MKTP.CD-EGY,WB/WDI/A-NY.GDP.MKTP.CD-USA"]
    assert len(df) == 4 and set(df["series_id"]) == {"NY.GDP.MKTP.CD"} and set(df["country"]) == {"EGY", "USA"}
    assert (df["source"] == "World Bank (via DBnomics)").all() and "DBnomics mirror" in f.citation
    assert "DBnomics" in worldbank.probe()


def test_worldbank_other_errors_are_not_hidden(mock_http):
    def missing(url, p):
        raise core.HubError("Not found at the provider (404): bad code")
    mock_http["api.worldbank.org"] = missing
    with pytest.raises(core.HubError, match="404"):
        worldbank.fetch(["NOT.A.CODE"], ["EGY"], 2020, 2021, source_id="2")
