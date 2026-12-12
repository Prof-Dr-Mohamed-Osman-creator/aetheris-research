"""v2.4.2 national statistics offices with public APIs: Statistics Canada (WDS vectors), IBGE (SIDRA aggregates), BLS
(Public Data API, key-less v1 and keyed v2, year chunks) and ONS (CDID search + data) — parsers, fetchers with the
network mocked, registration, replay, and the Data Hub page in English and Arabic."""
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.hub import core, national, registry, replay  # noqa: E402


@pytest.fixture
def net(monkeypatch, tmp_path):
    monkeypatch.setattr(core, "_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("BLS_API_KEY", raising=False)
    r, calls = {}, []

    def get(url, params=None, headers=None, timeout=60, retries=2, expect="json"):
        calls.append(("GET", url, params))
        for k, v in r.items():
            if k in url:
                return v(url, params) if callable(v) else v
        raise core.HubError(f"unexpected URL {url}")

    def post(url, data=None, json_body=None, headers=None, timeout=60):
        calls.append(("POST", url, json_body))
        for k, v in r.items():
            if k in url:
                return v(url, json_body) if callable(v) else v
        raise core.HubError(f"unexpected URL {url}")
    monkeypatch.setattr(core, "http_get", get)
    monkeypatch.setattr(core, "http_post", post)
    r["_calls"] = calls
    return r


# ---------------------------------------------------------------------------------------------- Statistics Canada
SC_DATA = [{"status": "SUCCESS", "object": {"responseStatusCode": 0, "productId": 18100004, "coordinate": "2.2.0", "vectorId": 41690973,
            "vectorDataPoint": [{"refPer": "2023-11-01", "value": 158.8, "scalarFactorCode": 0}, {"refPer": "2023-12-01", "value": "158.3",
                                                                                                    "scalarFactorCode": 0}]}},
           {"status": "SUCCESS", "object": {"vectorId": 1, "productId": 17100009, "vectorDataPoint": [
               {"refPer": "2023-01-01", "value": 39.0, "scalarFactorCode": 6}, {"refPer": "2023-04-01", "value": 39.2, "scalarFactorCode": 6},
               {"refPer": "2023-07-01", "value": 39.4, "scalarFactorCode": 6}]}},
           {"status": "FAILED", "object": {"vectorId": 999}}]
SC_INFO = [{"status": "SUCCESS", "object": {"vectorId": 41690973, "SeriesTitleEn": "Canada;All-items", "scalarFactorCode": 0}}]


def test_statcan(net):
    net["getDataFromVectorsAndLatestNPeriods"] = SC_DATA
    net["getSeriesInfoFromVector"] = SC_INFO
    df, f = national.statcan_fetch(["v41690973", "1", "V999"], 2023, 2023)
    assert set(df["country"]) == {"CAN"} and set(df["series_id"]) == {"v41690973", "v1"}
    cpi = df[df["series_id"] == "v41690973"]
    assert cpi["freq"].iat[0] == "M" and cpi["value"].tolist() == [158.8, 158.3] and cpi["indicator"].iat[0].startswith("Canada;All-items")
    pop = df[df["series_id"] == "v1"]
    assert pop["freq"].iat[0] == "Q" and pop["unit"].iat[0] == "millions" and pop["period"].tolist() == ["2023-Q1", "2023-Q2", "2023-Q3"]
    body = [c for c in net["_calls"] if "LatestN" in c[1]][0][2]
    assert body[0] == {"vectorId": 41690973, "latestN": (national.THIS_YEAR - 2023 + 1) * 12 + 12} and f.params["vectors"] == ["v41690973", "v1", "v999"]
    with pytest.raises(core.HubError):
        national.statcan_vector("CPI")
    net["getDataFromVectorsAndLatestNPeriods"] = [SC_DATA[2]]
    with pytest.raises(core.HubError, match="v999"):
        national.statcan_fetch(["v999"], 2023, 2023)


# ---------------------------------------------------------------------------------------------- IBGE
IBGE_META = {"id": 1737, "nome": "IPCA - Série histórica", "periodicidade": {"frequencia": "mensal", "inicio": 197912, "fim": 202412}}
IBGE_DATA = [{"id": "63", "variavel": "IPCA - Variação mensal", "unidade": "%", "resultados": [
    {"classificacoes": [], "series": [{"localidade": {"id": "1", "nivel": {"id": "N1", "nome": "Brasil"}, "nome": "Brasil"},
                                       "serie": {"202401": "0.42", "202402": "0.83", "202403": "-"}}]}]}]
IBGE_STATES = [{"id": "37", "variavel": "PIB", "unidade": "Mil Reais", "resultados": [
    {"classificacoes": [{"id": "1", "nome": "Setor", "categoria": {"10": "Total"}}],
     "series": [{"localidade": {"id": "35", "nivel": {"id": "N3"}, "nome": "São Paulo"}, "serie": {"2020": "2377639000"}},
                {"localidade": {"id": "33", "nivel": {"id": "N3"}, "nome": "Rio de Janeiro"}, "serie": {"2020": "753824000"}}]}]}]


def test_ibge(net):
    net["1737/metadados"] = IBGE_META
    net["1737/periodos"] = IBGE_DATA
    df, f = national.ibge_fetch(["1737/63"], "N1", 2024, 2024)
    url, params = [(c[1], c[2]) for c in net["_calls"] if "periodos" in c[1]][0]
    assert url.endswith("/1737/periodos/202401-202412/variaveis/63") and params == {"localidades": "N1[all]"}
    assert df["value"].tolist()[:2] == [0.42, 0.83] and df["value"].isna().sum() == 1
    assert df["freq"].iat[0] == "M" and df["period"].iat[0] == "2024-01" and set(df["country"]) == {"BRA"}
    net["5938/metadados"] = {"nome": "PIB dos Estados", "periodicidade": {"frequencia": "anual"}}
    net["5938/periodos"] = IBGE_STATES
    st, _ = national.ibge_fetch(["5938/37"], "N3", 2020, 2020)
    assert set(st["country_name"]) == {"São Paulo", "Rio de Janeiro"} and st["indicator"].iat[0] == "PIB [Total]"
    assert st["series_id"].iat[0] == "5938/37.10"
    q = national.parse_ibge([{"id": "1", "variavel": "v", "unidade": "", "resultados": [{"series": [{"localidade": {"nivel": {"id": "N1"}},
                             "serie": {"202303": "1"}}]}]}], 5932, "trimestral")
    assert q["period"].iat[0] == "2023-Q3"
    with pytest.raises(core.HubError):
        national.ibge_ref("IPCA")


# ---------------------------------------------------------------------------------------------- BLS
def _bls(url, body):
    y0, y1 = int(body["startyear"]), int(body["endyear"])
    return {"status": "REQUEST_SUCCEEDED", "Results": {"series": [{"seriesID": s, "data": [
        {"year": str(y), "period": p, "periodName": "", "value": "1.5", "footnotes": [{}]} for y in range(y0, y1 + 1) for p in ("M01", "M13")]}
        for s in body["seriesid"]]}}


def test_bls_chunks_and_keys(net, monkeypatch):
    net["api.bls.gov"] = _bls
    df, f = national.bls_fetch(["cuur0000sa0"], 2000, 2024)
    posts = [c for c in net["_calls"] if c[0] == "POST"]
    assert all("/v1/" in c[1] for c in posts) and [(c[2]["startyear"], c[2]["endyear"]) for c in posts] == [("2000", "2009"), ("2010", "2019"), ("2020", "2024")]
    assert len(df) == 25 and set(df["freq"]) == {"M"} and df["series_id"].iat[0] == "CUUR0000SA0" and set(df["country"]) == {"USA"}
    monkeypatch.setenv("BLS_API_KEY", "test-key")
    net["_calls"].clear()
    national.bls_fetch(["CUUR0000SA0"], 2000, 2024)
    posts = [c for c in net["_calls"] if c[0] == "POST"]
    assert len(posts) == 2 and "/v2/" in posts[0][1] and posts[0][2]["registrationkey"] == "test-key"
    net["api.bls.gov"] = {"status": "REQUEST_NOT_PROCESSED", "message": ["daily threshold reached"]}
    with pytest.raises(core.HubError, match="threshold"):
        national.bls_fetch(["CUUR0000SA0"], 2020, 2021)
    assert national._bls_period("2020", "Q03")[1] == "Q" and national._bls_period("2020", "A01")[1] == "A"


# ---------------------------------------------------------------------------------------------- ONS
ONS_SEARCH = {"items": [{"uri": "/economy/inflationandpriceindices/timeseries/d7g7/mm23", "cdid": "D7G7"},
                        {"uri": "/economy/inflationandpriceindices/timeseries/d7g7/mm22"}]}
ONS_DATA = {"description": {"title": "CPI ANNUAL RATE 00: ALL ITEMS 2015=100", "unit": "%", "cdid": "D7G7", "datasetId": "MM23"},
            "years": [{"date": "2023", "year": "2023", "value": "7.3"}],
            "quarters": [{"date": "2023 Q4", "year": "2023", "quarter": "Q4", "value": "4.2"}],
            "months": [{"date": "2023 NOV", "year": "2023", "month": "November", "value": "3.9"},
                       {"date": "2023 DEC", "year": "2023", "month": "December", "value": "4.0"}]}


def test_ons(net):
    net["/v1/search"] = ONS_SEARCH
    net["/v1/data"] = ONS_DATA
    df, f = national.ons_fetch(["d7g7/mm22"], "auto", 2023, 2023)
    data_call = [c for c in net["_calls"] if "/v1/data" in c[1]][0]
    assert data_call[2] == {"uri": "/economy/inflationandpriceindices/timeseries/d7g7/mm22"}
    assert df["freq"].iat[0] == "M" and df["period"].tolist() == ["2023-11", "2023-12"] and df["value"].tolist() == [3.9, 4.0]
    assert df["series_id"].iat[0] == "D7G7/MM23" and df["unit"].iat[0] == "%" and set(df["country"]) == {"GBR"}
    q, _ = national.ons_fetch(["D7G7"], "Q", 2023, 2023)
    assert q["period"].tolist() == ["2023-Q4"]
    net["/v1/search"] = {"items": []}
    with pytest.raises(core.HubError, match="no time series"):
        national.ons_fetch(["ZZZZ"])
    with pytest.raises(core.HubError):
        national.ons_uri("toolongcode")


# ---------------------------------------------------------------------------------------------- wiring and page
def test_registered_and_replayable():
    for k in ("statcan", "ibge", "bls", "ons"):
        assert k in registry.SOURCES and callable(registry.SOURCES[k]["probe"]) and k in replay.FETCHERS


@pytest.mark.parametrize("office", ["statcan", "ibge", "bls", "ons"])
@pytest.mark.parametrize("lang", ["en", "ar"])
def test_national_page_renders(office, lang):
    from tests.strict_render import assert_renders
    assert_renders(lang, label=f"hub/nat/{office}/{lang}", nav="data_hub", hub_page="nat", nat_o=office)


def test_national_fetch_button_end_to_end(net):
    from tests.strict_render import run_page
    net["/v1/search"] = ONS_SEARCH
    net["/v1/data"] = ONS_DATA
    at, why = run_page("en", nav="data_hub", hub_page="nat", nat_o="ons", nat_on_pop=["D7G7"], nat_on_y0=2020)
    assert not why, why
    at.button(key="nat_on_go").click().run()
    assert not at.exception
    df, fetches = at.session_state["_hub_nat_ons"]
    assert set(df["country"]) == {"GBR"} and fetches[0]["replay"]["kind"] == "ons"
