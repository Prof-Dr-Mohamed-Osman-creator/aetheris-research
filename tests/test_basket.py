"""v2.4.1 Data Basket: key detection and harmonisation, smart merge with its report, append, reshape, filters, derived
variables within panel units, project files (round trip and rejection of foreign files), workbook export and the replay
of hub fetches (network mocked)."""
import io
import json
import os
import sys
import zipfile
from datetime import date

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data import basket_ops as B  # noqa: E402
from data.hub import core, replay  # noqa: E402


@pytest.fixture
def wb_wide():
    """The panel layout the Data Hub saves: country, country_name, date, year, one column per indicator."""
    rows = []
    for c, n in (("EGY", "Egypt, Arab Rep."), ("DEU", "Germany"), ("BRA", "Brazil")):
        for y in range(2015, 2021):
            rows.append({"country": c, "country_name": n, "date": pd.Timestamp(y, 1, 1), "year": y,
                         "NY.GDP.PCAP.KD": 1000.0 * (1 + 0.1 * (y - 2015)) * (3 if c == "DEU" else 1), "SP.POP.TOTL": 1e6 * (y - 2010)})
    return pd.DataFrame(rows)


@pytest.fixture
def survey():
    """A researcher's own file: Arabic country names, a year column, and one country the hub table lacks."""
    return pd.DataFrame({"الدولة": ["مصر", "مصر", "ألمانيا", "ألمانيا", "اليابان"], "السنة": [2018, 2019, 2018, 2019, 2019],
                         "yield": [6.5, 6.7, 7.9, 8.1, 5.0]})


# ---------------------------------------------------------------------------------------------- keys
def test_detect_keys(wb_wide, survey):
    assert B.detect_keys(wb_wide) == {"country": "country", "time": "year"}
    assert B.detect_keys(survey) == {"country": "الدولة", "time": "السنة"}
    by_content = pd.DataFrame({"place": ["France", "Kenya", "Peru"], "when": [2001, 2002, 2003], "v": [1, 2, 3]})
    assert B.detect_keys(by_content) == {"country": "place", "time": "when"}
    assert B.detect_keys(pd.DataFrame({"a": [1.5, 2.5], "b": ["x", "y"]})) == {"country": None, "time": None}


def test_harmonise_country_and_time():
    s = pd.Series(["Egypt, Arab Rep.", "مصر", "EG", "818", "EGY", "World", "Giza", None])
    out = B.harmonise_country(s).tolist()
    assert out[:5] == ["EGY"] * 5 and out[5] == "World" and out[6] == "Giza" and pd.isna(out[7])
    t = pd.Series(["2020", "2020-Q3", "2020M11", "2021-01-31"])
    assert B.harmonise_time(t, "A").tolist() == [2020, 2020, 2020, 2021]
    assert B.harmonise_time(t, "Q").tolist() == ["2020Q1", "2020Q3", "2020Q4", "2021Q1"]
    assert B.harmonise_time(pd.Series([2019, 2020]), "A").tolist() == [2019, 2020]
    assert B.harmonise_time(pd.Series(pd.to_datetime(["2020-05-17"])), "M").tolist() == ["2020-05"]


# ---------------------------------------------------------------------------------------------- merge
def test_smart_merge_arabic_names_with_world_bank(survey, wb_wide):
    m, rep = B.smart_merge(survey, wb_wide, how="left")
    assert len(m) == 5 and rep["matched"] == 4 and rep["left_only"] == 1
    assert ("JPN", "2019") in rep["keys_left_only"]
    egy18 = m[(m["الدولة"] == "مصر") & (m["السنة"] == 2018)].iloc[0]
    assert egy18["NY.GDP.PCAP.KD"] == pytest.approx(1300.0)
    # the right table's own keys are not duplicated in the result
    assert "country" not in m.columns and "year" not in m.columns and not any(c.startswith("_k_") or c.startswith("_m") for c in m.columns)


def test_smart_merge_outer_keeps_right_only_keys(survey, wb_wide):
    m, rep = B.smart_merge(survey, wb_wide, how="outer")
    assert rep["right_only"] == len(wb_wide) - 4
    bra = m[m["الدولة"] == "BRA"]
    assert len(bra) == 6 and bra["السنة"].notna().all()


def test_merge_report_detects_many_to_many():
    a = pd.DataFrame({"k": [1, 1, 2], "x": [1, 2, 3]})
    b = pd.DataFrame({"k": [1, 1, 3], "y": [4, 5, 6]})
    m, rep = B.merge_report(a, b, ["k"], ["k"], "inner")
    assert rep["many_to_many"] and len(m) == 4 and rep["dup_left"] == 1 and rep["dup_right"] == 1


def test_merge_many_and_quarterly(wb_wide):
    co2 = wb_wide[["country", "year"]].assign(co2=np.arange(len(wb_wide), dtype=float))
    pop = wb_wide[["country_name", "year", "SP.POP.TOTL"]].rename(columns={"SP.POP.TOTL": "pop2"})
    out, reps = B.merge_many([wb_wide, co2, pop], how="inner")
    assert len(out) == len(wb_wide) and len(reps) == 2 and all(r["matched"] == len(wb_wide) for r in reps)
    assert (out["pop2"] == out["SP.POP.TOTL"]).all()
    q1 = pd.DataFrame({"iso3": ["USA"] * 4, "period": ["2020-Q1", "2020-Q2", "2020-Q3", "2020-Q4"], "v": [1, 2, 3, 4]})
    q2 = pd.DataFrame({"iso3": ["USA"] * 2, "date": pd.to_datetime(["2020-02-15", "2020-08-01"]), "w": [10, 30]})
    out, rep = B.smart_merge(q1, q2, how="left", freq="Q")
    assert out["w"].tolist()[:3] == [10, None, 30] or (out["w"].iloc[0] == 10 and pd.isna(out["w"].iloc[1]) and out["w"].iloc[2] == 30)


def test_smart_merge_needs_keys():
    with pytest.raises(ValueError):
        B.smart_merge(pd.DataFrame({"a": [1.5]}), pd.DataFrame({"b": [2.5]}))


# ---------------------------------------------------------------------------------------------- append / reshape / filter
def test_append_reshape_filter(wb_wide):
    a = wb_wide.head(2)[["country", "year", "SP.POP.TOTL"]]
    b = wb_wide.tail(2)[["country", "year", "NY.GDP.PCAP.KD"]]
    s = B.append({"A": a, "B": b})
    assert len(s) == 4 and list(s["dataset"]) == ["A", "A", "B", "B"] and s["SP.POP.TOTL"].isna().sum() == 2
    long = B.to_long(wb_wide, ["country", "year"], ["NY.GDP.PCAP.KD", "SP.POP.TOTL"])
    assert len(long) == 2 * len(wb_wide) and set(long["variable"]) == {"NY.GDP.PCAP.KD", "SP.POP.TOTL"}
    back = B.to_wide(long, ["country", "year"], "variable", "value")
    assert len(back) == len(wb_wide) and "SP.POP.TOTL" in back.columns
    f = B.filter_rows(wb_wide, "country", "in", ["EGY", "BRA"])
    f = B.filter_rows(f, "year", ">=", "2018")
    f = B.filter_rows(f, "NY.GDP.PCAP.KD", "between", (0, 1450))
    assert set(f["country"]) == {"EGY", "BRA"} and f["year"].min() == 2018 and f["NY.GDP.PCAP.KD"].max() <= 1450
    assert len(B.filter_rows(wb_wide, "country_name", "contains", "arab")) == 6
    r = B.select_rename(wb_wide, ["country", "year", "SP.POP.TOTL"], {"SP.POP.TOTL": "population"})
    assert list(r.columns) == ["country", "year", "population"]
    with pytest.raises(ValueError):
        B.select_rename(wb_wide, ["country", "year"], {"year": "country"})


# ---------------------------------------------------------------------------------------------- derived variables
def test_derive_within_units(wb_wide):
    d = wb_wide.sample(frac=1, random_state=3)       # shuffled rows: the panel order must not matter
    g = B.derive(d, "growth", "NY.GDP.PCAP.KD", unit="country", time="year")
    egy = g[g["country"] == "EGY"].sort_values("year")
    assert pd.isna(egy["growth_NY.GDP.PCAP.KD"].iloc[0])                     # no borrowing from another country
    assert egy["growth_NY.GDP.PCAP.KD"].iloc[1] == pytest.approx(10.0)
    assert list(g.index) == list(d.index)                                     # original row order kept
    lag = B.derive(d, "lag", "SP.POP.TOTL", unit="country", time="year", k=2)
    deu = lag[lag["country"] == "DEU"].sort_values("year")
    assert deu["lag_SP.POP.TOTL_2"].isna().sum() == 2 and deu["lag_SP.POP.TOTL_2"].iloc[2] == deu["SP.POP.TOTL"].iloc[0]
    idx = B.derive(d, "index", "NY.GDP.PCAP.KD", unit="country", time="year", base=2015)
    assert (idx.loc[idx["year"] == 2015, "index_NY.GDP.PCAP.KD"] == 100).all()
    pc = B.derive(d, "ratio", "NY.GDP.PCAP.KD", other="SP.POP.TOTL", scale=1e6)
    assert pc["ratio_NY.GDP.PCAP.KD_SP.POP.TOTL"].notna().all()
    lg = B.derive(d, "log", "NY.GDP.PCAP.KD")
    assert np.allclose(np.exp(lg["log_NY.GDP.PCAP.KD"]), d["NY.GDP.PCAP.KD"])
    dl = B.derive(d, "dlog", "NY.GDP.PCAP.KD", unit="country", time="year")
    assert dl[(dl["country"] == "EGY") & (dl["year"] == 2016)]["dlog_NY.GDP.PCAP.KD"].iloc[0] == pytest.approx(100 * np.log(1.1))
    z = B.derive(d, "zscore", "NY.GDP.PCAP.KD", unit="country")
    assert z.groupby("country")["zscore_NY.GDP.PCAP.KD"].mean().abs().max() < 1e-9
    with pytest.raises(ValueError):
        B.derive(d, "growth", "NY.GDP.PCAP.KD")                              # needs a time column
    with pytest.raises(ValueError):
        B.derive(g, "growth", "NY.GDP.PCAP.KD", unit="country", time="year")  # name already used


# ---------------------------------------------------------------------------------------------- project files
def test_project_round_trip(wb_wide, survey):
    meta = {"citations": ["World Bank (2026). WDI."], "labels": {"SP.POP.TOTL": "Population"}, "fetches": [{"replay": {"kind": "wb", "args": {"end": 2020}}}],
            "retrieved": date(2026, 12, 12), "n": np.int64(3)}
    ds = {"WB": {"df": wb_wide, "source": "global: worldbank", "meta": meta}, "مسح": {"df": survey, "source": "upload", "meta": {}}}
    raw = B.save_project(ds, active="مسح")
    out, active, man = B.load_project(raw)
    assert active == "مسح" and list(out) == ["WB", "مسح"] and man["format"] == B.PROJECT_FORMAT
    pd.testing.assert_frame_equal(out["WB"]["df"], wb_wide, check_dtype=False)
    pd.testing.assert_frame_equal(out["مسح"]["df"], survey, check_dtype=False)
    assert out["WB"]["meta"]["citations"] == meta["citations"] and out["WB"]["meta"]["retrieved"] == "2026-12-12"
    assert out["WB"]["meta"]["n"] == 3
    with zipfile.ZipFile(io.BytesIO(raw)) as z:                               # nothing executable inside
        assert all(n == "manifest.json" or n.endswith((".parquet", ".csv")) for n in z.namelist())


def _zip(files: dict) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for k, v in files.items():
            z.writestr(k, v)
    return buf.getvalue()


def test_project_rejects_foreign_files():
    with pytest.raises(ValueError):
        B.load_project(b"not a zip")
    with pytest.raises(ValueError):
        B.load_project(_zip({"readme.txt": "hi"}))
    with pytest.raises(ValueError):
        B.load_project(_zip({"manifest.json": json.dumps({"format": "other"})}))
    bad = {"format": B.PROJECT_FORMAT, "version": 1, "datasets": [{"name": "x", "file": "../../etc/passwd", "kind": "csv"}]}
    with pytest.raises(ValueError):
        B.load_project(_zip({"manifest.json": json.dumps(bad), "../../etc/passwd": "a"}))
    pkl = {"format": B.PROJECT_FORMAT, "version": 1, "datasets": [{"name": "x", "file": "data/000.pkl", "kind": "pickle"}]}
    with pytest.raises(ValueError):
        B.load_project(_zip({"manifest.json": json.dumps(pkl), "data/000.pkl": b"\x80\x04"}))
    newer = {"format": B.PROJECT_FORMAT, "version": 99, "datasets": []}
    with pytest.raises(ValueError):
        B.load_project(_zip({"manifest.json": json.dumps(newer)}))


def test_workbook(wb_wide, survey):
    ds = {"World Bank: GDP/pop?": {"df": wb_wide, "source": "global", "meta": {"citations": ["c1"], "labels": {"a": "b"}}},
          "مسح": {"df": survey, "source": "upload", "meta": {}}}
    xl = pd.read_excel(io.BytesIO(B.basket_workbook(ds)), sheet_name=None)
    assert {"contents", "sources", "variables"} <= set(xl) and len(xl) == 5
    assert xl["contents"]["rows"].tolist() == [len(wb_wide), len(survey)] and xl["sources"]["citation"].tolist() == ["c1"]


def test_profile(survey):
    p = B.profile(survey.assign(gap=[1.0, None, 3.0, None, 5.0]))
    row = p.set_index("column").loc["gap"]
    assert row["type"] == "number" and row["missing %"] == 40.0 and row["min"] == 1.0


# ---------------------------------------------------------------------------------------------- replay
def test_extend_args():
    t = date(2026, 12, 12)
    assert replay.extend_args("wb", {"countries": ["EGY"], "start": 2000, "end": 2015}, t)["end"] == 2026
    assert replay.extend_args("fred", {"start": "2000-01-01", "end": "2010-12-31"}, t)["end"] == "2026-12-12"
    assert replay.extend_args("comtrade", {"years": [2019, 2020]}, t)["years"] == list(range(2019, 2026))
    assert replay.extend_args("om_clim", {"end": "2030-01-01"}, t)["end"] == "2030-01-01"     # projections keep their window


def test_replay_rebuild(monkeypatch):
    calls = []

    def fake(indicators, countries, start, end, freq="A", source=None):
        calls.append((start, end))
        rows = [{"series_id": i, "indicator": i, "country": c, "period": str(y), "value": float(y)} for i in indicators for c in countries
                for y in range(start, end + 1)]
        return core.tidy(rows, source="worldbank", freq="A"), core.Fetch("worldbank", "WDI", {}, "World Bank (2026).")
    monkeypatch.setitem(replay.FETCHERS, "wb", fake)
    df, rec = replay.run("wb", {"indicators": ["X"], "countries": ["EGY", "DEU"], "start": 2018, "end": 2020})
    meta = {"fetches": [rec], "layout": "wide", "frequency": "keep"}
    assert replay.replayable(meta) and not replay.replayable({"fetches": [{"citation": "x"}]}) and not replay.replayable({})
    out, recs = replay.rebuild(meta)
    assert len(out) == 6 and "X" in out.columns and "year" in out.columns and recs[0]["replay"]["kind"] == "wb"
    out2, _ = replay.rebuild(meta, extend=True)
    assert calls[-1][1] == date.today().year and len(out2) == 2 * (date.today().year - 2018 + 1)


# ---------------------------------------------------------------------------------------------- the page
_TOOLS = ["lib", "import", "bulletins", "merge", "append", "reshape", "filter", "derive", "refresh", "file"]


def _state(wb, sv):
    return {"aetheris_datasets": {"WB panel": {"df": wb, "source": "global: worldbank", "meta": {"citations": ["c"], "labels": {}}},
                                  "Survey": {"df": sv, "source": "upload", "meta": {}}},
            "aetheris_active_name": "WB panel", "aetheris_memory": wb}


@pytest.mark.parametrize("tool", _TOOLS)
@pytest.mark.parametrize("lang", ["en", "ar"])
def test_each_basket_tool_renders(tool, lang, wb_wide, survey):
    from tests.strict_render import assert_renders
    at = assert_renders(lang, label=f"{tool}/{lang}", nav="data_hub", bk_page=tool, **_state(wb_wide, survey))
    assert at.radio(key="bk_page").value == tool


def test_empty_basket_renders():
    from tests.strict_render import assert_renders
    assert_renders("ar", label="empty", nav="data_hub")


def test_smart_merge_button_end_to_end(wb_wide, survey):
    from tests.strict_render import run_page
    at, why = run_page("en", nav="data_hub", bk_page="merge", bk_mg_sel=["Survey", "WB panel"], **_state(wb_wide, survey))
    assert not why, why
    at.button(key="bk_mg_go").click().run()
    assert not at.exception
    out, reps, sel = at.session_state["_bk_mg_res"]
    assert sel == ["Survey", "WB panel"] and reps[0]["matched"] == 4
    at.button(key="bk_mg_sv").click().run()
    assert "Survey + WB panel" in at.session_state["aetheris_datasets"]
    assert at.session_state["aetheris_active_name"] == "Survey + WB panel"
    meta = at.session_state["aetheris_datasets"]["Survey + WB panel"]["meta"]
    assert meta["citations"] == ["c"] and meta["derived_from"] == ["Survey", "WB panel"] and meta["recipe"]


def test_derive_and_append_buttons(wb_wide, survey):
    from tests.strict_render import run_page
    at, why = run_page("en", nav="data_hub", bk_page="derive", bk_dv_op="growth", bk_dv_cols=["NY.GDP.PCAP.KD"], **_state(wb_wide, survey))
    assert not why, why
    at.button(key="bk_dv_go").click().run()
    out = at.session_state["_bk_dv_res"][0]
    assert "growth_NY.GDP.PCAP.KD" in out.columns and out["growth_NY.GDP.PCAP.KD"].notna().sum() == 15
    at.session_state["bk_page"] = "append"
    at.run()
    at.button(key="bk_ap_go").click().run()
    assert len(at.session_state["_bk_ap_res"][0]) == len(wb_wide) + len(survey)
