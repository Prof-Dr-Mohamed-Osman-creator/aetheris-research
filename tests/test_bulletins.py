"""v2.5 PDF tables and the bulletin extractor: PDF tables read cell by cell (Arabic stored in visual order and right-to-left
tables turned back), the title above a table kept, scanned PDFs reported, the importer reading PDF, passages and ranking,
the assistant's reply checked against the cited passage (a value not printed there is never kept), extraction by words
without AI, the panel with a source per value, and the Data Basket pages in English and Arabic."""
import json
import os
import re
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data import bulletins as BL, importer as I, pdf_reader as P  # noqa: E402

fpdf = pytest.importorskip("fpdf")
pytest.importorskip("pdfplumber")
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
needs_font = pytest.mark.skipif(not os.path.exists(FONT), reason="DejaVu font not installed")


def _visual(s):
    runs = re.findall(r"[؀-ۿ ]+|[^؀-ۿ ]+", s)
    return "".join(r[::-1] if re.search(r"[؀-ۿ]", r) else r for r in reversed(runs))


def _pdf(rows, title, rtl=False, text_only=False):
    pdf = fpdf.FPDF()
    pdf.add_page()
    pdf.add_font("dj", "", FONT)
    pdf.add_font("dj", "B", FONT.replace("Sans.ttf", "Sans-Bold.ttf"))
    pdf.set_font("dj", size=10)
    pdf.cell(0, 8, _visual(title) if rtl else title, new_x="LMARGIN", new_y="NEXT")
    if text_only:
        for line in rows:
            pdf.cell(0, 8, line, new_x="LMARGIN", new_y="NEXT")
    else:
        with pdf.table() as t:
            for r in rows:
                row = t.row()
                for c in (list(reversed(r)) if rtl else r):
                    row.cell(_visual(c) if rtl else c)
    return bytes(pdf.output())


EN = [["Country", "2020", "2021", "2022"], ["Egypt", "5.0", "5.2", "13.9"], ["Brazil", "3.2", "8.3", "9.3"]]
AR = [["المحافظة", "2020", "2021", "2022"], ["القاهرة", "1,200", "1,350", "1,500"], ["الجيزة", "800", "870", "910"],
      ["الإسكندرية", "600", "640", "700"]]


# ---------------------------------------------------------------------------------------------- Arabic text
def test_fix_arabic_visual_order():
    logical = "عدد المنشآت الصناعية 2021"
    assert P.fix_arabic(_visual(logical)) == logical
    assert P.fix_arabic(logical) == logical                         # already in reading order: untouched
    assert P.fix_arabic("ﺎﻟﻨﺎﺗﺚ") .isascii() is False   # presentation forms folded by NFKC
    assert P.fix_arabic(None) == "" and P.fix_arabic("GDP 2021") == "GDP 2021"


# ---------------------------------------------------------------------------------------------- PDF reading
@needs_font
def test_pdf_tables_english_with_title():
    r = P.read_pdf(_pdf(EN, "Table 2. Inflation rate (%)"))
    assert not r["scanned"] and list(r["tables"]) == ["p1 · t1"]
    raw = r["tables"]["p1 · t1"]
    assert raw.iat[0, 0] == "Table 2. Inflation rate (%)" and raw.iloc[2].tolist() == ["Egypt", "5.0", "5.2", "13.9"]
    plan = I.analyse(raw)
    long, rep = I.build(raw, plan)
    egy = long[long["country"] == "EGY"]
    assert egy["value"].tolist() == [5.0, 5.2, 13.9] and egy["indicator"].iat[0] == "Inflation rate" and egy["unit"].iat[0] == "%"


@needs_font
def test_pdf_arabic_rtl_table_turned_back():
    raw = I.read_tables(_pdf(AR, "جدول (5) عدد المنشآت الصناعية", rtl=True), "bulletin.pdf")["p1 · t1"]
    assert raw.iloc[1].dropna().tolist()[0] == "المحافظة"
    long, _ = I.build(raw, I.analyse(raw))
    cai = long[long["region"] == "القاهرة"]
    assert cai["value"].tolist() == [1200.0, 1350.0, 1500.0] and cai["indicator"].iat[0] == "عدد المنشآت الصناعية"


@needs_font
def test_pdf_without_tables_or_text():
    with pytest.raises(ValueError, match="No table"):
        P.pdf_tables(_pdf(["Inflation reached 13.9 percent in 2022."], "Monthly bulletin", text_only=True))
    blank = fpdf.FPDF()
    blank.add_page()
    with pytest.raises(ValueError, match="scanned"):
        P.pdf_tables(bytes(blank.output()))
    with pytest.raises(ValueError, match="could not be opened"):
        P.read_pdf(b"not a pdf")


# ---------------------------------------------------------------------------------------------- the extractor
@pytest.fixture
def docs():
    if not os.path.exists(FONT):
        pytest.skip("DejaVu font not installed")
    return BL.load([("inflation.pdf", _pdf(EN, "Table 2. Inflation rate (%)")),
                    ("industry.pdf", _pdf(AR, "جدول (5) عدد المنشآت الصناعية", rtl=True)),
                    ("note.pdf", _pdf(["Unemployment was 7.4 percent in 2021 in Egypt."], "Labour market note", text_only=True)),
                    ("bad.pdf", b"junk")])


def test_load_and_passages(docs):
    assert [bool(d["error"]) for d in docs] == [False, False, False, True]
    ps = BL.passages(docs)
    kinds = {(p["file"], p["kind"]) for p in ps}
    assert ("inflation.pdf", "table") in kinds and ("note.pdf", "text") in kinds
    assert all(p["id"] == f"P{i + 1}" for i, p in enumerate(ps))
    top = BL.rank(ps, "عدد المنشآت الصناعية في القاهرة", budget=len(ps[0]["text"]) + 200)
    assert top and all(p["file"] == "industry.pdf" for p in top)


class FakeLLM:
    available = True

    def __init__(self, reply):
        self.reply, self.seen = reply, None

    def complete(self, system, messages, max_tokens=1500, temperature=0.2):
        self.seen = (system, messages)
        return self.reply(messages[0]["content"]) if callable(self.reply) else self.reply


def _reply(prompt):
    pid = {f: re.search(rf"\[(P\d+)\] {re.escape(f)} · ([^\n]+)", prompt).group(1) for f in ("inflation.pdf", "note.pdf", "industry.pdf")}
    items = [{"indicator": "Inflation rate", "place": "Egypt", "period": "2022", "value": "13.9", "unit": "%", "source": pid["inflation.pdf"],
              "evidence": "Egypt 5.0 5.2 13.9"},
             {"indicator": "Unemployment rate", "place": "Egypt", "period": "2021", "value": "7.4", "unit": "%", "source": pid["note.pdf"],
              "evidence": "Unemployment was 7.4 percent"},
             {"indicator": "Inflation rate", "place": "Egypt", "period": "2023", "value": "33.9", "unit": "%", "source": pid["inflation.pdf"]},
             {"indicator": "عدد المنشآت الصناعية", "place": "الجيزة", "period": "2021", "value": "870", "source": pid["industry.pdf"]}]
    return "Here you go:\n```json\n" + json.dumps({"items": items, "missing": [{"indicator": "Unemployment rate", "place": "Egypt",
                                                                                 "period": "2022", "reason": "not printed"}]}) + "\n```"


def test_extract_ai_keeps_only_values_printed_in_the_cited_passage(docs):
    llm = FakeLLM(_reply)
    res = BL.extract_ai(docs, "Inflation and unemployment for Egypt 2021-2023, and industrial establishments in Giza", llm)
    st = {(r["period"], r["value_as_printed"]): r["status"] for r in res["rows"]}
    assert st[("2022", "13.9")] == st[("2021", "7.4")] == st[("2021", "870")] == "verified"
    assert st[("2023", "33.9")] == "not found in the source"            # invented: never kept
    assert res["missing"][0]["period"] == "2022" and llm.seen[1][0]["content"].startswith("REQUEST:")
    long = BL.to_long(res["rows"])
    assert len(long) == 3 and "2023" not in set(long["period"])
    egy = long[long["country"] == "EGY"].set_index("indicator")
    assert egy.loc["Inflation rate", "source_note"] == "inflation.pdf · p1 · t1" and egy.loc["Unemployment rate", "source_note"] == "note.pdf · page 1"
    assert long[long["region"] == "الجيزة"]["value"].tolist() == [870.0]
    wide, labels = I.panel(long.drop(columns=["source_note"]))
    assert {"Inflation rate", "Unemployment rate"} <= set(wide.columns)


def test_reply_parsing_and_bad_citations():
    assert BL.parse_reply('{"items": [{"value": "1"}], "missing": []}')["items"] == [{"value": "1"}]
    with pytest.raises(ValueError):
        BL.parse_reply("I could not find anything.")
    ps = [{"id": "P1", "file": "f.pdf", "where": "page 1", "kind": "text", "text": "GDP grew by 4,2% in 2021 (provisional) and fell (1.5) in 2020"}]
    rows = BL.verify([{"value": "4.2", "source": "P1"}, {"value": "-1.5", "source": "P1"}, {"value": "4.2", "source": "P7"},
                      {"value": "n/a", "source": "P1"}], ps)
    assert [r["status"] for r in rows] == ["verified", "verified", "not found in the source", "not found in the source"]


def test_extract_words_without_ai(docs):
    res = BL.extract_words(docs, "المنشآت الصناعية\ninflation", ["القاهرة", "Egypt"], 2021, 2022)
    got = {(r["place"], r["period"], r["value"]) for r in res["rows"]}
    assert ("القاهرة", "2021", 1350.0) in got and ("Egypt", "2022", 13.9) in got and not any(p == "الجيزة" for p, _, _ in got)
    assert all(r["source_note"] for r in res["rows"])
    with pytest.raises(ValueError):
        BL.extract_words(docs, "  ")


def test_to_long_periods_and_duplicates():
    rows = [{"indicator": "CPI", "place": "Egypt", "period": "2021-03", "value": 1.0, "status": "verified", "source_note": "a"},
            {"indicator": "CPI", "place": "Egypt", "period": "2021-03", "value": 2.0, "status": "verified", "source_note": "b"},
            {"indicator": "CPI", "place": "Egypt", "period": "sometime", "value": 3.0, "status": "verified"},
            {"indicator": "CPI", "place": "Egypt", "period": "2021-04", "value": 4.0, "status": "not found in the source"}]
    long = BL.to_long(rows)
    assert long[["period", "freq", "value", "source_note"]].values.tolist() == [["2021-03", "M", 1.0, "a"]]


# ---------------------------------------------------------------------------------------------- pages
def _src():
    return {"_bk_bl_src": [("inflation.pdf", _pdf(EN, "Table 2. Inflation rate (%)")),
                           ("industry.pdf", _pdf(AR, "جدول (5) عدد المنشآت الصناعية", rtl=True))]}


@needs_font
@pytest.mark.parametrize("lang", ["en", "ar"])
def test_bulletin_page_renders(lang):
    from tests.strict_render import assert_renders
    assert_renders(lang, label=f"bulletins-empty/{lang}", nav="data_hub", bk_empty_tool="bulletins")
    assert_renders(lang, label=f"bulletins/{lang}", nav="data_hub", bk_empty_tool="bulletins", bk_bl_mode="words", **_src())


@needs_font
def test_bulletin_words_end_to_end_saves_with_sources():
    from tests.strict_render import run_page
    at, why = run_page("en", nav="data_hub", bk_empty_tool="bulletins", bk_bl_mode="words", bk_bl_words="Inflation", **_src())
    assert not why, why
    at.button(key="bk_bl_go2").click().run()
    assert not at.exception
    assert at.session_state["_bk_bl_res"]["rows"]
    at.button(key="bk_bl_sv").click().run()
    assert not at.exception
    (name, entry), = at.session_state["aetheris_datasets"].items()
    assert set(entry["df"]["country"]) == {"EGY", "BRA"} and entry["source"] == "bulletins"
    assert entry["meta"]["value_sources"][0]["source_note"] == "inflation.pdf · p1 · t1"


@needs_font
def test_bulletin_ai_end_to_end(monkeypatch):
    import analytics.ai_settings_ui as ui
    from tests.strict_render import run_page

    def reply(prompt):
        pid = re.search(r"\[(P\d+)\] inflation\.pdf", prompt).group(1)
        return json.dumps({"items": [{"indicator": "Inflation rate", "place": "Brazil", "period": "2021", "value": "8.3", "source": pid},
                                     {"indicator": "Inflation rate", "place": "Brazil", "period": "2019", "value": "4.1", "source": pid}],
                           "missing": []})
    monkeypatch.setattr(ui, "settings_panel", lambda key="ai", expanded=None: FakeLLM(reply))
    at, why = run_page("en", nav="data_hub", bk_empty_tool="bulletins", bk_bl_mode="ai", bk_bl_req="Inflation in Brazil 2019-2021", **_src())
    assert not why, why
    at.button(key="bk_bl_go").click().run()
    assert not at.exception
    rows = at.session_state["_bk_bl_res"]["rows"]
    assert [r["status"] for r in rows] == ["verified", "not found in the source"]
    assert any("not printed in the passage" in w.value for w in at.warning)


@needs_font
def test_import_page_reads_a_pdf():
    from tests.strict_render import run_page
    at, why = run_page("en", nav="data_hub", _bk_im_src=("bulletin.pdf", _pdf(EN, "Table 2. Inflation rate (%)")))
    assert not why, why
    at.button(key="bk_im_sv").click().run()
    (name, entry), = at.session_state["aetheris_datasets"].items()
    assert set(entry["df"]["country"]) == {"EGY", "BRA"}
