"""v2.4.2 specialised international organisations (WTO, UNCTAD, ILO… via DBnomics, WID via Our World in Data): dataset search,
mapping the platform's ISO3 countries onto each dataset's own country coding, citations naming the organisation, replay,
and the Data Hub page in English and Arabic — with the network mocked."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.hub import core, registry, replay, specialised as S  # noqa: E402

DATASETS = {"datasets": {"num_found": 3, "docs": [{"code": "TP_A_0010", "name": "Simple average MFN applied tariff - all products", "nb_series": 180},
                                                   {"code": "ITS_MTV_AX", "name": "Merchandise exports by product group - annual", "nb_series": 9000},
                                                   {"code": "ITS_CS_AX6", "name": "Commercial services exports - annual", "nb_series": 4000}]}}
DIMS = {"dataset": {"code": "TP_A_0010", "dimensions_codes_order": ["freq", "REPORTER", "PARTNER", "indicator"],
                    "dimensions_labels": {"REPORTER": "Reporting economy", "indicator": "Indicator"},
                    "dimensions_values_labels": {"freq": {"A": "Annual"}, "REPORTER": {"818": "Egypt", "076": "Brazil", "000": "World"},
                                                 "PARTNER": {"000": "World"}, "indicator": {"TP_A_0010": "Simple average MFN applied tariff"}}}}


def _series(url, params):
    dims = json.loads(params.get("dimensions", "{}"))
    docs = [{"provider_code": "WTO", "dataset_code": "TP_A_0010", "dataset_name": "Simple average MFN applied tariff", "series_code": f"A.{r}.000",
             "series_name": f"Tariff – {r}", "@frequency": "annual", "dimensions": {"freq": "A", "REPORTER": r, "PARTNER": "000", "indicator": "TP_A_0010"},
             "period": ["2019", "2020", "2021"], "value": [16.5, "NA", 17.0]} for r in dims.get("REPORTER", ["818"])]
    return {"series": {"num_found": len(docs), "docs": docs}}


@pytest.fixture
def net(monkeypatch, tmp_path):
    monkeypatch.setattr(core, "_CACHE_DIR", str(tmp_path))
    r, calls = {}, []

    def get(url, params=None, headers=None, timeout=60, retries=2, expect="json"):
        calls.append((url, params))
        for k in sorted(r, key=len, reverse=True):
            if url.endswith(k) or k in url:
                v = r[k]
                return v(url, params or {}) if callable(v) else v
        raise core.HubError(f"unexpected URL {url}")
    monkeypatch.setattr(core, "http_get", get)
    r["_calls"] = calls
    return r


def test_find_datasets(net):
    net["/datasets/WTO"] = DATASETS
    assert len(S.find_datasets("WTO")) == 3
    assert list(S.find_datasets("WTO", "Exports annual")["code"]) == ["ITS_MTV_AX", "ITS_CS_AX6"]
    assert list(S.find_datasets("WTO", "tariff")["code"]) == ["TP_A_0010"]
    with pytest.raises(core.HubError):
        S.find_datasets("NOPE")


def test_area_mapping_handles_m49_iso2_and_names():
    d = DIMS["dataset"]
    dims = {"order": d["dimensions_codes_order"], "labels": d["dimensions_labels"], "values": d["dimensions_values_labels"]}
    assert S.area_dim(dims) == "REPORTER"                      # the reporter, not the partner
    assert S.area_values(dims, ["EGY", "BRA", "DEU"]) == ("REPORTER", ["818", "076"], ["DEU"])
    by_name = {"order": ["geo"], "labels": {}, "values": {"geo": {"X1": "Egypt", "FR": "France"}}}
    assert S.area_values(by_name, ["EGY", "FRA"]) == ("geo", ["X1", "FR"], [])
    assert S.area_values({"order": ["unit"], "values": {"unit": {"a": "b"}}}, ["EGY"]) == ("", [], ["EGY"])


def test_fetch_maps_countries_and_cites_the_organisation(net):
    net["/datasets/WTO/TP_A_0010"] = DIMS
    net["/series/WTO/TP_A_0010"] = _series
    df, f = S.fetch("WTO", "TP_A_0010", {"indicator": ["TP_A_0010"]}, ["EGY", "BRA", "DEU"], 2019, 2021)
    sent = json.loads([p for u, p in net["_calls"] if "/series/" in u][0]["dimensions"])
    assert sent == {"indicator": ["TP_A_0010"], "REPORTER": ["818", "076"]}
    assert set(df["country"]) == {"EGY", "BRA"} and set(df["source"]) == {"WTO"} and df["value"].isna().sum() == 2
    assert f.citation.startswith("World Trade Organization") and "DBnomics" in f.citation and f.params["missing_countries"] == ["DEU"]
    with pytest.raises(core.HubError, match="none of the chosen"):
        S.fetch("WTO", "TP_A_0010", countries=["DEU"])


CSV = "Entity,Code,Year,p99p100_share\nUnited States,USA,1980,10.7\nUnited States,USA,2022,20.7\nEgypt,EGY,2022,18.9\nWorld,OWID_WRL,2022,20.0\n"


def test_wid_through_owid(net):
    net["palma-ratio-wid.csv"] = CSV
    net["palma-ratio-wid.metadata.json"] = {"chart": {"citation": "WID (2026)"}, "columns": {"p99p100_share": {"titleShort": "Palma", "unit": ""}}}
    df, f = S.wid_fetch(["palma-ratio-wid"], ["USA"], 2000, 2030)
    assert df["value"].tolist() == [20.7] and set(df["source"]) == {"WID.world"}
    assert f.citation.startswith("World Inequality Database") and "Our World in Data" in f.citation
    with pytest.raises(core.HubError):
        S.wid_fetch([])


def test_registered_and_replayable(net):
    assert {"spec", "wid"} <= set(registry.SOURCES) and {"spec", "wid"} <= set(replay.FETCHERS)
    net["/datasets/WTO/TP_A_0010"] = DIMS
    net["/series/WTO/TP_A_0010"] = _series
    df, rec = replay.run("spec", {"org": "WTO", "dataset": "TP_A_0010", "countries": ["EGY"], "start": 2019, "end": 2021})
    assert rec["replay"]["kind"] == "spec" and set(df["country"]) == {"EGY"}


@pytest.mark.parametrize("org", ["WTO", "WID"])
@pytest.mark.parametrize("lang", ["en", "ar"])
def test_page_renders(net, org, lang):
    from tests.strict_render import assert_renders
    net["/datasets/WTO/TP_A_0010"] = DIMS
    net["/datasets/WTO"] = DATASETS
    assert_renders(lang, label=f"hub/spec/{org}/{lang}", nav="data_hub", hub_page="spec", sp_o=org)


def test_page_fetch_end_to_end(net):
    from tests.strict_render import run_page
    net["/datasets/WTO/TP_A_0010"] = DIMS
    net["/datasets/WTO"] = DATASETS
    net["/series/WTO/TP_A_0010"] = _series
    at, why = run_page("en", nav="data_hub", hub_page="spec", sp_o="WTO", sp_q_WTO="tariff", sp_c=["EGY", "DEU"])
    assert not why, why
    at.button(key="sp_go").click().run()
    assert not at.exception
    df, fetches = at.session_state["_hub_sp"]
    assert set(df["country"]) == {"EGY"} and fetches[0]["replay"]["kind"] == "spec"
    assert any("DEU" in w.value for w in at.warning)
