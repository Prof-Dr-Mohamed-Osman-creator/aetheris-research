"""Data Hub — global data (v1.14): unified search and one tab per source, all feeding the Data Basket in one tidy
layout with citations, frequency conversion, panel layout and a quality report."""
from __future__ import annotations

import json
import re
from datetime import date

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.memory import set_memory
from core.utils import csv_download, excel_download, guard, is_ar, tr
from data.hub import core
from data.hub import countries as C
from data.hub import climate, dbnomics, energy, fao, global_files, health, imf, national, others, registry, replay, sdg, sdmx, specialised, trade, worldbank

THIS_YEAR = date.today().year


def _t(pair):
    return pair[1] if is_ar() else pair[0]


def _lang():
    return "ar" if is_ar() else "en"


# ---------------------------------------------------------------------------------------------- cached runner
@st.cache_data(ttl=86400, show_spinner=False, max_entries=60)
def _run(kind: str, args_json: str):
    """Cached connector call; the fetch record carries its replay spec so the basket can refresh the dataset later."""
    return replay.run(kind, json.loads(args_json))


def _replay_runner(kind: str, args: dict):
    return _run(kind, json.dumps(args, default=str, sort_keys=True))


def _go(kind: str, slot: str, **args):
    try:
        with st.spinner(tr("Fetching from the source…", "جارٍ الجلب من المصدر…")):
            df, f = _run(kind, json.dumps(args, default=str, sort_keys=True))
    except Exception as e:  # noqa: BLE001
        st.error(tr(f"The source returned an error: {e}", f"أعاد المصدر خطأً: {e}"))
        return
    if df is None or df.empty:
        st.warning(tr("No observations for this selection.", "لا توجد مشاهدات لهذا الاختيار."))
        return
    if f and "DBnomics mirror" in str((f.get("citation") if isinstance(f, dict) else getattr(f, "citation", "")) or ""):
        st.info(tr("The World Bank API did not answer, so these series came from the DBnomics copy of the World Development "
                   "Indicators (the same data; it can lag the newest World Bank update by a few weeks). The citation says so.",
                   "لم يستجب موقع البنك الدولي، فجُلبت هذه السلاسل من نسخة DBnomics لمؤشرات التنمية العالمية (البيانات نفسها، وقد "
                   "تتأخر أسابيع عن آخر تحديث للبنك). والتوثيق يذكر ذلك."))
    st.session_state[f"_hub_{slot}"] = (df, [f] if f else [])


# ---------------------------------------------------------------------------------------------- shared widgets
def countries_picker(key: str, default=("USA", "CHN", "DEU", "IND", "BRA", "EGY", "NGA", "SAU")) -> list:
    opts = C.options(_lang())
    c1, c2 = st.columns([1.2, 3])
    mode = c1.selectbox(tr("Countries", "الدول"), ["pick"] + list(C.GROUPS), key=f"{key}_grp",
                        format_func=lambda g: tr("Choose countries…", "اختر الدول…") if g == "pick" else _t(C.GROUPS[g]))
    if mode == "pick":
        sel = c2.multiselect(tr("Countries / economies", "الدول / الاقتصادات"), list(opts), [d for d in default if d in opts], key=f"{key}_c",
                             format_func=lambda c: f"{opts[c]} ({c})")
    else:
        sel = C.members(mode)
        extra = c2.multiselect(tr("Add other countries", "أضف دولاً أخرى"), [c for c in opts if c not in sel], key=f"{key}_cx",
                               format_func=lambda c: f"{opts[c]} ({c})")
        sel = sorted(set(sel) | set(extra))
        c2.caption(tr(f"{len(sel)} countries", f"{len(sel)} دولة"))
    return sel


def years_picker(key: str, lo: int = 1960, hi: int | None = None, default=(2000, None)) -> tuple:
    """Two year boxes (from / to) instead of a range slider: exact years are typed or stepped, and the two ends can
    never be read the wrong way round (the slider's end labels could appear swapped on the hosted app)."""
    hi = hi or THIS_YEAR
    d1, d2 = max(lo, min(hi, default[0])), max(lo, min(hi, default[1] or THIS_YEAR))
    c1, c2, c3 = st.columns([1, 1, 2])
    y0 = int(c1.number_input(tr("From year", "من سنة"), lo, hi, d1, 1, key=f"{key}_y0"))
    y1 = int(c2.number_input(tr("To year", "إلى سنة"), lo, hi, d2, 1, key=f"{key}_y1"))
    if y0 > y1:
        y0, y1 = y1, y0
        c3.caption(tr(f"Read as {y0}–{y1}.", f"تُقرأ الفترة {y0}–{y1}."))
    else:
        c3.caption(tr(f"Available: {lo}–{hi}", f"المتاح: {lo}–{hi}"))
    return y0, y1


def show_result(key: str, default_name: str):
    res = st.session_state.get(f"_hub_{key}")
    if not res:
        return
    df, fetches = res
    st.markdown("---")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(tr("Observations", "المشاهدات"), f"{len(df):,}")
    m2.metric(tr("Series", "السلاسل"), df["series_id"].nunique())
    m3.metric(tr("Countries", "الدول"), df["country"].replace("", pd.NA).nunique())
    m4.metric(tr("Span", "المدى"), f"{df['period'].iloc[df['date'].argmin()]} → {df['period'].iloc[df['date'].argmax()]}" if df["date"].notna().any() else "—")
    if any(f and f.get("params", {}).get("truncated (no key, 500-record preview)") for f in fetches):
        st.warning(tr("UN Comtrade preview mode returns at most 500 records: add your free Comtrade key in the Trade tab for complete data.",
                      "وضع المعاينة في UN Comtrade يعيد 500 سجل كحد أقصى: أضف مفتاح Comtrade المجاني في تبويب التجارة لبيانات كاملة."))
    c1, c2, c3 = st.columns(3)
    layout = c1.radio(tr("Layout", "الشكل"), ["wide", "long"], horizontal=True, key=f"res_{key}_lay",
                      format_func=lambda x: tr("Panel (country × period, one column per variable)", "بانل (دولة × فترة، عمود لكل متغير)") if x == "wide"
                      else tr("Long (one row per observation)", "طويل (صف لكل مشاهدة)"))
    freqs = sorted(set(df["freq"]) - {""})
    tgt = c2.selectbox(tr("Frequency", "التكرار"), ["keep", "A", "Q", "M"], key=f"res_{key}_fq",
                       format_func=lambda f: tr(f"As published ({', '.join(freqs)})", f"كما نُشرت ({'، '.join(freqs)})") if f == "keep" else _t(core.FREQ_LABEL[f]))
    how = c3.selectbox(tr("Aggregation", "طريقة التجميع"), ["mean", "sum", "last", "first"], key=f"res_{key}_how",
                       format_func=lambda h: {"mean": tr("mean (rates, indices)", "المتوسط (المعدلات والأرقام القياسية)"), "sum": tr("sum (flows)", "المجموع (التدفقات)"),
                                              "last": tr("end of period (stocks, prices)", "آخر الفترة (الأرصدة والأسعار)"), "first": tr("first", "أول الفترة")}[h])
    d = df if tgt == "keep" else core.convert_frequency(df, tgt, how)
    out = core.to_wide(d) if layout == "wide" else d
    st.dataframe(out.head(300), width="stretch", hide_index=True)
    labels = core.labels(d)
    with st.expander(tr("📖 Variables and sources", "📖 المتغيرات والمصادر"), expanded=False):
        st.dataframe(pd.DataFrame({"variable": list(labels), "description": list(labels.values())}), width="stretch", hide_index=True)
        for f in fetches:
            if f:
                st.markdown(f"- {f['citation']}")
    with st.expander(tr("🩺 Data quality: coverage, gaps, outliers", "🩺 جودة البيانات: التغطية والفجوات والقيم الشاذة"), expanded=False):
        q = core.quality_report(d)
        st.dataframe(q, width="stretch", hide_index=True)
        gaps, outl = int(q["missing in span"].fillna(0).sum()), int(q["outliers (|z|>5)"].sum())
        st.caption(tr(f"{gaps} missing periods inside the series' spans and {outl} extreme values (|robust z| > 5). Treat them in the Descriptive wing (imputation, winsorising) before estimation.",
                      f"{gaps} فترة مفقودة داخل مدى السلاسل و{outl} قيمة متطرفة (|z المتين| > 5). عالجها في جناح الإحصاء الوصفي (التعويض أو التشذيب) قبل التقدير."))
    with st.expander(tr("📈 Quick chart", "📈 رسم سريع"), expanded=True):
        sids = list(labels)
        sid = st.selectbox(tr("Series", "السلسلة"), sids, key=f"res_{key}_chs", format_func=lambda s: labels[s][:110])
        g = d[d["series_id"] == sid]
        fig = go.Figure()
        for c, gg in list(g.groupby("country_name" if g["country_name"].astype(str).str.len().gt(0).any() else "country"))[:12]:
            fig.add_trace(go.Scatter(x=gg["date"], y=gg["value"], mode="lines", name=str(c) or "—"))
        fig.update_layout(height=360, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h"))
        st.plotly_chart(fig, key=f"res_{key}_chart")
    c1, c2 = st.columns([3, 1])
    name = c1.text_input(tr("Dataset name", "اسم مجموعة البيانات"), default_name, key=f"res_{key}_name")
    c2.write("")
    if c2.button(tr("💾 Add to the Data Basket", "💾 أضف إلى سلة البيانات"), type="primary", key=f"res_{key}_save"):
        meta = {"citations": [f["citation"] for f in fetches if f], "labels": labels, "fetches": fetches, "layout": layout,
                "frequency": tgt, "aggregation": how, "retrieved": date.today().isoformat()}
        set_memory(out.reset_index(drop=True), source="global: " + ", ".join(sorted({f["source"] for f in fetches if f})), name=name, meta=meta)
        st.success(tr(f"Saved as '{name}' and activated for every analysis wing; its sources will be cited in reports.",
                      f"حُفظت باسم «{name}» وأصبحت البيانات النشطة لكل أجنحة التحليل، وستُذكر مصادرها في التقارير."))
    c1, c2 = st.columns(2)
    with c1:
        csv_download(out, f"{name}.csv", key=f"res_{key}_csv")
    with c2:
        excel_download({"data": out, "variables": pd.DataFrame({"variable": list(labels), "description": list(labels.values())}),
                        "sources": pd.DataFrame({"citation": [f["citation"] for f in fetches if f]})}, f"{name}.xlsx", key=f"res_{key}_xl")


# ---------------------------------------------------------------------------------------------- main
def render_global_data():
    st.caption("🌍 " + tr("International data for every country: development, macroeconomics, prices, finance, labour, trade, agriculture, energy and "
                         "carbon — from the World Bank, the IMF, the OECD, Eurostat, the ECB, the BIS, the ILO, UNICEF, UN Comtrade, WITS, FRED, "
                         "Our World in Data, the UN SDG database, the WHO, the Pink Sheet, the Penn World Table and 80+ providers through DBnomics. Everything arrives in one layout, with its citation.",
                         "بيانات دولية لكل دول العالم: التنمية والاقتصاد الكلي والأسعار والمالية والعمل والتجارة والزراعة والطاقة والكربون — من البنك الدولي وصندوق "
                         "النقد الدولي وOECD ويوروستات والمركزي الأوروبي وبنك التسويات الدولية ومنظمة العمل الدولية واليونيسف وUN Comtrade وWITS وFRED "
                         "وعالمنا في بيانات وقاعدة أهداف التنمية المستدامة ومنظمة الصحة العالمية وأسعار السلع للبنك الدولي وجدول بن العالمي وأكثر من 80 مصدراً عبر DBnomics. وتصل كلها بشكل موحد ومع توثيقها."))
    pages = {"search": tr("🔎 Search all sources", "🔎 بحث في كل المصادر"), "wb": tr("🏦 World Bank", "🏦 البنك الدولي"), "imf": tr("💱 IMF", "💱 صندوق النقد"),
             "dbn": tr("🌐 DBnomics (80+ providers)", "🌐 DBnomics (أكثر من 80 مصدراً)"),
             "sdmx": tr("📊 OECD · Eurostat · ECB · BIS · ILO · UNICEF", "📊 OECD · يوروستات · المركزي الأوروبي · BIS · العمل الدولية · اليونيسف"),
             "trade": tr("🚢 Trade (Comtrade · WITS · Trade Map)", "🚢 التجارة (Comtrade · WITS · Trade Map)"),
             "fao": tr("🌾 FAOSTAT (agriculture & food)", "🌾 FAOSTAT (الزراعة والغذاء)"), "climate": tr("🌦️ Climate (countries · regions · points)", "🌦️ المناخ (دول · أقاليم · نقاط)"),
             "owid": tr("🌱 Carbon & energy", "🌱 الكربون والطاقة"), "ember": tr("⚡ Electricity (Ember)", "⚡ الكهرباء (Ember)"),
             "sdg": tr("🎯 UN SDG indicators", "🎯 مؤشرات التنمية المستدامة"), "who": tr("🩺 Health (WHO)", "🩺 الصحة (منظمة الصحة)"),
             "pink": tr("🛢️ Commodity prices", "🛢️ أسعار السلع الأولية"), "pwt": tr("📈 Penn World Table", "📈 جدول بن العالمي"),
             "grapher": tr("🗺️ Our World in Data charts", "🗺️ مخططات عالمنا في بيانات"),
             "nat": tr("🏛️ National statistics offices", "🏛️ مكاتب الإحصاء الوطنية"),
             "spec": tr("🌍 Specialised organisations (WTO · UNCTAD · ILO · WID…)", "🌍 المنظمات المتخصصة (التجارة العالمية · الأونكتاد · العمل الدولية · WID…)"),
             "fred": "🇺🇸 FRED", "test": tr("🩺 Connection test", "🩺 اختبار الاتصال")}
    # one source at a time (tabs would query every catalogue on each page load)
    page = st.radio(tr("Source", "المصدر"), list(pages), horizontal=True, key="hub_page", format_func=lambda k: pages[k], label_visibility="collapsed")
    fn = {"search": _search, "wb": _worldbank, "imf": _imf, "dbn": _dbnomics, "sdmx": _sdmx, "trade": _trade, "fao": _fao, "climate": _climate,
          "owid": _owid, "ember": _ember, "sdg": _sdg, "who": _who, "pink": _pink, "pwt": _pwt, "grapher": _grapher,
          "nat": _national, "spec": _specialised, "fred": _fred, "test": _test}[page]
    with guard():
        fn()


def _search():
    c1, c2 = st.columns([3, 2])
    q = c1.text_input(tr("What are you looking for?", "عمّ تبحث؟"), placeholder=tr("e.g. wheat yield, inflation, unemployment youth, CO2 per capita",
                                                                                    "مثال: wheat yield، inflation، unemployment youth، CO2 per capita"), key="hs_q")
    srcs = c2.multiselect(tr("Sources", "المصادر"), [k for k, v in registry.SOURCES.items() if v["search"]],
                          ["worldbank", "imf", "dbnomics", "fao", "owid", "comtrade", "sdg", "who"], key="hs_src", format_func=lambda k: _t(registry.SOURCES[k]["name"])[:40])
    st.caption(tr("Search terms are matched in English (the language of the international catalogues).",
                  "تُطابق كلمات البحث بالإنجليزية (لغة الفهارس الدولية)."))
    if st.button(tr("🔎 Search", "🔎 بحث"), type="primary", key="hs_go") and q.strip():
        with st.spinner(tr("Searching the catalogues…", "جارٍ البحث في الفهارس…")):
            st.session_state["_hub_hits"] = registry.unified_search(q.strip(), srcs)
    hits = st.session_state.get("_hub_hits")
    if hits is None:
        return
    for k, e in hits.attrs.get("errors", {}).items():
        st.caption(f"⚠️ {k}: {e}")
    if hits.empty:
        st.info(tr("Nothing found — try other English keywords.", "لم يُعثر على شيء — جرّب كلمات إنجليزية أخرى."))
        return
    show = hits[["source", "id", "name", "dataset", "unit", "note"]]
    ev = st.dataframe(show, width="stretch", hide_index=True, on_select="rerun", selection_mode="multi-row", key="hs_tab")
    rows = ev.selection.rows if ev and hasattr(ev, "selection") else []
    st.caption(tr(f"{len(hits)} results. Select rows to fetch them.", f"{len(hits)} نتيجة. اختر صفوفاً لجلبها."))
    if not rows:
        return
    sel = hits.iloc[rows]
    direct = sel[sel["source"].isin(["worldbank", "imf", "owid", "fred", "comtrade", "sdg", "who"])]
    other = sel[~sel.index.isin(direct.index)]
    for _, r in other.iterrows():
        st.info(tr(f"'{r['name']}' is a {r['source']} dataset: open the corresponding tab and choose its dimensions (code: {r['id']}).",
                   f"«{r['name']}» مجموعة بيانات من {r['source']}: افتح التبويب المناظر واختر أبعادها (الرمز: {r['id']})."))
        if r["source"] == "fao":
            st.session_state["fao_dom"] = r["id"]
        elif r["source"] == "cckp":
            st.session_state["cc_vars"] = [r["id"]]
        if r["source"] == "dbnomics":
            st.session_state["dbn_prefill"] = r["id"]
        elif str(r["source"]).startswith("sdmx:"):
            st.session_state["sdmx_prefill"] = (r["source"].split(":")[1], r["id"], r["name"])
    if direct.empty:
        return
    cs = countries_picker("hs")
    yr = years_picker("hs", 1960, THIS_YEAR + 5)
    if st.button(tr("⬇️ Fetch the selected series", "⬇️ اجلب السلاسل المختارة"), key="hs_fetch"):
        frames, fetches = [], []
        for src, g in direct.groupby("source"):
            ids = list(g["id"])
            args = {"worldbank": ("wb", dict(indicators=ids, countries=cs, start=yr[0], end=yr[1])),
                    "imf": ("imf", dict(indicators=ids, countries=cs, start=yr[0], end=yr[1])),
                    "owid": ("owid", dict(variables=ids, countries=cs, start=yr[0], end=yr[1])),
                    "sdg": ("sdg", dict(series=ids, countries=cs, start=yr[0], end=yr[1])),
                    "who": ("who", dict(codes=ids, countries=cs, start=yr[0], end=yr[1])),
                    "fred": ("fred", dict(series_ids=ids, start=f"{yr[0]}-01-01", end=f"{yr[1]}-12-31")),
                    "comtrade": ("comtrade", dict(reporters=cs[:5], partners=["WLD"], products=[i.replace("HS ", "") for i in ids],
                                                  years=list(range(max(yr[0], yr[1] - 4), yr[1] + 1)), flow="X"))}[src]
            try:
                with st.spinner(src):
                    df, f = _run(args[0], json.dumps(args[1], default=str, sort_keys=True))
                frames.append(df)
                fetches.append(f)
            except Exception as e:  # noqa: BLE001
                st.warning(f"{src}: {e}")
        if frames:
            st.session_state["_hub_hs"] = (pd.concat(frames, ignore_index=True), fetches)
    show_result("hs", "global data")


def _worldbank():
    try:
        srcs = worldbank.sources()
    except Exception as e:  # noqa: BLE001
        st.error(tr(f"World Bank API unavailable: {e}", f"واجهة البنك الدولي غير متاحة: {e}"))
        return
    c1, c2 = st.columns([2, 1])
    sid = c1.selectbox(tr("Database", "قاعدة البيانات"), list(srcs["id"]), list(srcs["id"]).index("2") if "2" in list(srcs["id"]) else 0, key="wb_src",
                       format_func=lambda i: f"{srcs.set_index('id').loc[i, 'name']} ({i})")
    freq = c2.selectbox(tr("Frequency", "التكرار"), ["A", "Q", "M"], key="wb_fq", format_func=lambda f: _t(core.FREQ_LABEL[f]))
    cat = worldbank.catalogue()
    cat = cat[cat["source_id"].astype(str) == str(sid)]
    q = st.text_input(tr("Filter indicators (English keywords or code)", "صفِّ المؤشرات (كلمات إنجليزية أو الرمز)"), key="wb_q")
    if q:
        hay = (cat["id"] + " " + cat["name"]).str.lower()
        for w in q.lower().split():
            cat = cat[hay.loc[cat.index].str.contains(w, regex=False)]
    from data.engines import worldbank as wb_old
    quick = [c for c in wb_old.INDICATORS if c in set(cat["id"])] if sid == "2" and not q else []
    pool = list(dict.fromkeys(quick + list(cat["id"][:3000])))
    names = dict(zip(cat["id"], cat["name"]))
    names.update({c: _t(wb_old.INDICATORS[c][:2]) for c in quick})
    inds = st.multiselect(tr(f"Indicators ({len(cat):,} in this database)", f"المؤشرات ({len(cat):,} في هذه القاعدة)"), pool, quick[:2], key="wb_inds",
                          format_func=lambda c: f"{names.get(c, c)} — {c}")
    cs = countries_picker("wb")
    yr = years_picker("wb", 1960, THIS_YEAR)
    if st.button(tr("⬇️ Fetch", "⬇️ اجلب"), type="primary", key="wb_go", disabled=not inds or not cs):
        _go("wb", "wb", indicators=inds, countries=cs, start=yr[0], end=yr[1], source_id=str(sid), freq=freq)
    show_result("wb", "World Bank data")


def _imf():
    try:
        cat = imf.catalogue()
    except Exception as e:  # noqa: BLE001
        st.error(tr(f"IMF DataMapper is unavailable right now: {e}", f"واجهة صندوق النقد غير متاحة حالياً: {e}"))
        return
    dsets = sorted(cat["dataset"].unique())
    d = st.selectbox(tr("Database", "قاعدة البيانات"), ["all"] + dsets, key="imf_ds", format_func=lambda x: tr("All", "الكل") if x == "all" else x)
    c = cat if d == "all" else cat[cat["dataset"] == d]
    inds = st.multiselect(tr("Indicators", "المؤشرات"), list(c["id"]), [i for i in ("NGDP_RPCH", "PCPIPCH") if i in set(c["id"])], key="imf_inds",
                          format_func=lambda i: f"{c.set_index('id').loc[i, 'name']} — {i}")
    cs = countries_picker("imf")
    yr = years_picker("imf", 1980, THIS_YEAR + 5, (2000, THIS_YEAR + 5))
    st.caption(tr("WEO values after the latest actual year are IMF projections (column 'projection').",
                  "قيم آفاق الاقتصاد العالمي بعد آخر سنة فعلية هي توقعات الصندوق (العمود projection)."))
    if st.button(tr("⬇️ Fetch", "⬇️ اجلب"), type="primary", key="imf_go", disabled=not inds):
        _go("imf", "imf", indicators=inds, countries=cs, start=yr[0], end=yr[1])
    show_result("imf", "IMF data")


def _dbnomics():
    st.caption(tr("DBnomics gathers 80+ official providers (IMF IFS/DOT/BOP and commodity prices, OECD, Eurostat, ECB, BIS, ILO, WTO, UNCTAD, central banks "
                  "and national statistical offices) at daily to annual frequency.",
                  "يجمع DBnomics أكثر من 80 مصدراً رسمياً (إحصاءات صندوق النقد المالية والتجارة وميزان المدفوعات وأسعار السلع، وOECD ويوروستات والمركزي "
                  "الأوروبي وBIS والعمل الدولية والتجارة العالمية والأونكتاد والبنوك المركزية والأجهزة الإحصائية الوطنية) بتكرار من يومي إلى سنوي."))
    mode = st.radio(tr("Mode", "الطريقة"), ["browse", "ids"], horizontal=True, key="dbn_mode",
                    format_func=lambda m: tr("Browse provider → dataset → dimensions", "تصفّح: المصدر ← المجموعة ← الأبعاد") if m == "browse" else tr("Series codes", "رموز السلاسل"))
    yr = years_picker("dbn", 1950, THIS_YEAR, (2000, THIS_YEAR))
    if mode == "ids":
        ids = st.text_area(tr("Series codes, one per line (as on db.nomics.world)", "رموز السلاسل، رمز في كل سطر (كما في db.nomics.world)"),
                           "IMF/PCPS/M.W00.PWHEAMT.USD\nIMF/IFS/M.EG.PCPI_IX", key="dbn_ids")
        if st.button(tr("⬇️ Fetch", "⬇️ اجلب"), type="primary", key="dbn_go1"):
            _go("dbn_series", "dbn", series_ids=[s.strip() for s in ids.splitlines() if s.strip()], start=yr[0], end=yr[1])
        show_result("dbn", "DBnomics data")
        return
    try:
        prov = dbnomics.providers()
    except Exception as e:  # noqa: BLE001
        st.error(tr(f"DBnomics is unavailable right now: {e}", f"DBnomics غير متاح حالياً: {e}"))
        return
    pre = st.session_state.get("dbn_prefill", "")
    pcodes = list(prov["code"])
    p0 = pre.split("/")[0] if pre else "IMF"
    p = st.selectbox(tr("Provider", "المصدر"), pcodes, pcodes.index(p0) if p0 in pcodes else 0, key="dbn_p",
                     format_func=lambda c: f"{c} — {prov.set_index('code').loc[c, 'name']}")
    ds = dbnomics.datasets(p)
    dcodes = list(ds["code"])
    d0 = pre.split("/")[1] if pre and pre.startswith(p + "/") else (dcodes[0] if dcodes else "")
    d = st.selectbox(tr("Dataset", "مجموعة البيانات"), dcodes, dcodes.index(d0) if d0 in dcodes else 0, key="dbn_d",
                     format_func=lambda c: f"{c} — {ds.set_index('code').loc[c, 'name']}")
    if not d:
        return
    dims = dbnomics.dimensions(p, d)
    choice = {}
    cols = st.columns(3)
    for i, dim in enumerate(dims["order"]):
        vals = dims["values"].get(dim, {})
        if not vals:
            continue
        lab = dims["labels"].get(dim, dim)
        opts = list(vals)
        is_area = dim in dbnomics._COUNTRY_DIMS
        default = [o for o in opts if C.to_iso3(o) in ("USA", "DEU", "CHN", "EGY")][:4] if is_area else opts[:1]
        sel = cols[i % 3].multiselect(lab, opts, default, key=f"dbn_dim_{p}_{d}_{dim}", format_func=lambda o, v=vals: f"{v.get(o, o)} ({o})")
        if sel:
            choice[dim] = sel
    if st.button(tr("⬇️ Fetch", "⬇️ اجلب"), type="primary", key="dbn_go2"):
        _go("dbn_dataset", "dbn", provider=p, dataset=d, dims=choice, start=yr[0], end=yr[1])
    show_result("dbn", f"{p} {d}")


def _sdmx():
    pre = st.session_state.get("sdmx_prefill")
    provs = list(sdmx.PROVIDERS)
    c1, c2 = st.columns([1, 2])
    p = c1.selectbox(tr("Agency", "الجهة"), provs, provs.index(pre[0]) if pre and pre[0] in provs else 1, key="sdmx_p",
                     format_func=lambda k: _t(sdmx.PROVIDERS[k]["name"]))
    try:
        flows = sdmx.dataflows(p)
    except Exception as e:  # noqa: BLE001
        st.error(tr(f"Could not list the datasets: {e}", f"تعذّر سرد مجموعات البيانات: {e}"))
        return
    q = c2.text_input(tr("Filter datasets (English)", "صفِّ مجموعات البيانات (بالإنجليزية)"), key="sdmx_q")
    f = flows
    if q:
        hay = (f["id"] + " " + f["name"]).str.lower()
        for w in q.lower().split():
            f = f[hay.loc[f.index].str.contains(w, regex=False)]
    refs = [sdmx.flow_ref(p, r) for _, r in f.iterrows()][:3000]
    nm = {sdmx.flow_ref(p, r): r["name"] for _, r in f.iterrows()}
    i0 = refs.index(pre[1]) if pre and pre[1] in refs else 0
    flow = st.selectbox(tr(f"Dataset ({len(f):,})", f"مجموعة البيانات ({len(f):,})"), refs, i0 if refs else None, key="sdmx_flow",
                        format_func=lambda r: f"{nm.get(r, r)} — {r}")
    key = st.text_input(tr("Series key (dimension codes separated by '.', '+' for several, empty = all)",
                           "مفتاح السلسلة (رموز الأبعاد مفصولة بنقطة، و+ لعدة قيم، والفراغ = الكل)"), key="sdmx_key",
                        help=tr("Copy the key from the agency's data explorer (e.g. Eurostat 'A.CP_MEUR.B1GQ.DE+FR', ECB EXR 'D.USD.EUR.SP00.A'). An empty key may return a very large table.",
                                "انسخ المفتاح من مستكشف بيانات الجهة (مثل يوروستات 'A.CP_MEUR.B1GQ.DE+FR'، والمركزي الأوروبي 'D.USD.EUR.SP00.A'). المفتاح الفارغ قد يعيد جدولاً كبيراً جداً."))
    yr = years_picker("sdmx", 1950, THIS_YEAR, (2010, THIS_YEAR))
    if st.button(tr("⬇️ Fetch", "⬇️ اجلب"), type="primary", key="sdmx_go", disabled=not flow):
        try:
            sdmx.safe(flow)
            sdmx.safe(key)
        except core.HubError as e:
            st.error(str(e))
            return
        _go("sdmx", "sdmx", provider=p, flow=flow, key=key or "all", start=yr[0], end=yr[1], flow_name=nm.get(flow, ""))
    show_result("sdmx", f"{p} {flow}")


def _trade():
    sub = st.tabs(["UN Comtrade", tr("WITS: trade indicators & tariffs", "WITS: مؤشرات التجارة والتعريفات"), tr("Trade Map file", "ملف Trade Map")])
    with sub[0], guard():
        st.caption(tr("Bilateral merchandise trade by HS product for every reporting country. Without a key the public preview returns up to 500 records; "
                      "a free key (comtradedeveloper.un.org) gives full queries. The key is kept for this session only.",
                      "التجارة السلعية الثنائية حسب منتجات النظام المنسق لكل الدول المبلِّغة. دون مفتاح تعيد المعاينة العامة 500 سجل كحد أقصى، والمفتاح المجاني "
                      "(comtradedeveloper.un.org) يتيح استعلامات كاملة. ويُحفظ المفتاح لهذه الجلسة فقط."))
        k = st.text_input(tr("Comtrade key (optional)", "مفتاح Comtrade (اختياري)"), type="password", key="comtrade_key_in")
        if k:
            st.session_state["comtrade_key"] = k
        rep = countries_picker("ct", ("EGY",))
        opts = C.options(_lang())
        partners = st.multiselect(tr("Partners", "الشركاء"), ["WLD"] + list(opts), ["WLD"], key="ct_par",
                                  format_func=lambda c: tr("World", "العالم") if c == "WLD" else opts[c])
        hs = trade.hs_codes()
        pcodes = ["TOTAL", "AG2", "AG4"] + list(hs["hscode"])
        hsn = dict(zip(hs["hscode"], hs["description"]))
        hsn.update({"TOTAL": tr("All products", "كل المنتجات"), "AG2": tr("All HS chapters (2-digit)", "كل فصول النظام المنسق (رقمان)"),
                    "AG4": tr("All HS headings (4-digit)", "كل البنود (4 أرقام)")})
        prods = st.multiselect(tr("Products (HS)", "المنتجات (النظام المنسق)"), pcodes, ["TOTAL"], key="ct_prod", format_func=lambda c: f"{c} — {hsn.get(c, '')}"[:110])
        c1, c2, c3 = st.columns(3)
        flow = c1.selectbox(tr("Flow", "الاتجاه"), list(trade.FLOWS), key="ct_flow", format_func=lambda f: _t(trade.FLOWS[f]))
        fq = c2.selectbox(tr("Frequency", "التكرار"), ["A", "M"], key="ct_fq", format_func=lambda f: _t(core.FREQ_LABEL[f]))
        yr = c3.slider(tr("Years", "السنوات"), 1990, THIS_YEAR, (THIS_YEAR - 6, THIS_YEAR - 1), key="ct_yr")
        if st.button(tr("⬇️ Fetch", "⬇️ اجلب"), type="primary", key="ct_go", disabled=not rep or not prods):
            _go("comtrade", "ct", reporters=rep, partners=partners or ["WLD"], products=prods, years=list(range(yr[0], yr[1] + 1)), flow=flow, freq=fq)
        show_result("ct", "Comtrade trade")
    with sub[1], guard():
        c1, c2 = st.columns(2)
        dsrc = c1.selectbox(tr("Data", "البيانات"), list(trade.WITS_INDICATORS), key="wi_ds")
        ind = c2.selectbox(tr("Indicator", "المؤشر"), list(trade.WITS_INDICATORS[dsrc]), key="wi_ind", format_func=lambda i: trade.WITS_INDICATORS[dsrc][i])
        opts = C.options(_lang())
        c1, c2, c3 = st.columns(3)
        rep = c1.selectbox(tr("Reporter", "الدولة المبلِّغة"), list(opts), list(opts).index("EGY"), key="wi_rep", format_func=lambda c: opts[c])
        par = c2.selectbox(tr("Partner", "الشريك"), ["wld"] + list(opts), key="wi_par", format_func=lambda c: tr("World", "العالم") if c == "wld" else opts[c])
        prod = c3.text_input(tr("Product (all, Total, a WITS group or an HS code)", "المنتج (all أو Total أو مجموعة WITS أو رمز HS)"), "Total", key="wi_prod")
        yr = st.slider(tr("Years", "السنوات"), 1990, THIS_YEAR, (THIS_YEAR - 6, THIS_YEAR - 2), key="wi_yr")
        if st.button(tr("⬇️ Fetch", "⬇️ اجلب"), type="primary", key="wi_go"):
            _go("wits", "wi", datasource=dsrc, reporter=rep, years=list(range(yr[0], yr[1] + 1)), partner=par, product=prod, indicator=ind)
        show_result("wi", "WITS")
    with sub[2], guard():
        st.info(tr("Trade Map (ITC) has no public API and does not allow automated downloads. Export a table from trademap.org (Excel or text) and upload it "
                   "here: the platform reads products × years, partners × years and monthly / quarterly layouts.",
                   "لا تملك Trade Map (مركز التجارة الدولية) واجهة برمجية عامة ولا تسمح بالتحميل الآلي. صدِّر الجدول من trademap.org (Excel أو نص) وارفعه هنا: "
                   "تقرأ المنصة جداول المنتجات × السنوات، والشركاء × السنوات، والجداول الشهرية والربعية."))
        opts = C.options(_lang())
        rep = st.selectbox(tr("Reporting country of the file", "الدولة صاحبة الملف"), list(opts), list(opts).index("EGY"), key="tm_rep", format_func=lambda c: opts[c])
        fs = st.file_uploader(tr("Trade Map export(s)", "ملفات Trade Map المصدَّرة"), type=["xls", "xlsx", "txt", "csv", "tsv"], accept_multiple_files=True, key="tm_files")
        if fs and st.button(tr("📥 Read the files", "📥 اقرأ الملفات"), type="primary", key="tm_go"):
            frames, fetches = [], []
            for f in fs:
                try:
                    df, ft = trade.read_trademap(f.getvalue(), f.name, rep)
                    frames.append(df)
                    fetches.append(ft.__dict__)
                except Exception as e:  # noqa: BLE001
                    st.warning(f"{f.name}: {e}")
            if frames:
                st.session_state["_hub_tm"] = (pd.concat(frames, ignore_index=True), fetches)
        show_result("tm", "Trade Map")


def _owid():
    st.caption(tr("CO₂ and greenhouse-gas emissions (Global Carbon Project, national inventories), energy mix and intensity (Energy Institute, EIA, Ember) "
                  "for every country since the 1750s–1960s, curated by Our World in Data.",
                  "انبعاثات ثاني أكسيد الكربون وغازات الدفيئة (مشروع الكربون العالمي والجرد الوطني)، ومزيج الطاقة وكثافتها (معهد الطاقة وEIA وEmber) لكل الدول "
                  "منذ القرن الثامن عشر إلى ستينيات القرن العشرين، بتنقيح عالمنا في بيانات."))
    w = st.radio(tr("Database", "قاعدة البيانات"), list(others.OWID), horizontal=True, key="ow_w", format_func=lambda k: others.OWID[k][2])
    cb = others.owid_codebook(w)
    cb = cb[~cb["column"].isin(["country", "year", "iso_code"])].assign(description=lambda d: d["description"].fillna("").astype(str))
    defaults = {"co2": ["co2", "co2_per_capita", "co2_per_gdp"], "energy": ["renewables_share_energy", "fossil_share_energy", "energy_per_gdp"]}[w]
    v = st.multiselect(tr("Variables", "المتغيرات"), list(cb["column"]), [d for d in defaults if d in set(cb["column"])], key="ow_v",
                       format_func=lambda c: f"{c} — {str(cb.set_index('column').loc[c, 'description'] or '')[:90]}")
    cs = countries_picker("ow")
    yr = years_picker("ow", 1750, THIS_YEAR, (1990, THIS_YEAR))
    if st.button(tr("⬇️ Fetch", "⬇️ اجلب"), type="primary", key="ow_go", disabled=not v):
        _go("owid", "ow", variables=[f"{w}:{x}" for x in v], countries=cs, start=yr[0], end=yr[1])
    show_result("ow", f"OWID {w}")


def _fred():
    k = st.text_input(tr("FRED key (optional — only to search all 800,000 series)", "مفتاح FRED (اختياري — للبحث في كل السلاسل فقط)"), type="password", key="fred_key_in")
    if k:
        st.session_state["fred_key"] = k
    q = st.text_input(tr("Search FRED", "ابحث في FRED"), key="fred_q")
    pool = []
    if q:
        try:
            hits = others.fred_search(q)
            pool = list(hits["id"])
            st.dataframe(hits[["id", "name", "freq", "unit", "note"]].head(50), width="stretch", hide_index=True)
        except Exception as e:  # noqa: BLE001
            st.warning(str(e))
    from data.engines import fred as fred_old
    ids = st.multiselect(tr("Series", "السلاسل"), list(dict.fromkeys(pool + list(fred_old.SERIES))), ["GDPC1", "CPIAUCSL"] if "GDPC1" in fred_old.SERIES else [],
                         key="fred_ids", format_func=lambda s: f"{s} — {_t(fred_old.SERIES[s][:2])}" if s in fred_old.SERIES else s, accept_new_options=True)
    yr = years_picker("fred", 1947, THIS_YEAR, (2000, THIS_YEAR))
    if st.button(tr("⬇️ Fetch", "⬇️ اجلب"), type="primary", key="fred_go", disabled=not ids):
        _go("fred", "fred", series_ids=ids, start=f"{yr[0]}-01-01", end=f"{yr[1]}-12-31")
    show_result("fred", "FRED data")


def _test():
    st.caption(tr("Runs a small real query against every source from the server and reports what works. Use it after deployment or when a source fails.",
                  "يرسل استعلاماً حقيقياً صغيراً إلى كل مصدر من الخادم ويبيّن ما يعمل. استخدمه بعد النشر أو عند تعطل أحد المصادر."))
    if st.button(tr("🩺 Test every source", "🩺 اختبر كل المصادر"), type="primary", key="ct_test"):
        with st.spinner(tr("Testing…", "جارٍ الاختبار…")):
            st.session_state["_hub_test"] = registry.connection_test()
    t = st.session_state.get("_hub_test")
    if t is not None:
        t = t.assign(name=[_t(registry.SOURCES[s]["name"]) for s in t["source"]])
        st.dataframe(t[["status", "name", "seconds", "result"]], width="stretch", hide_index=True)
        ok = int((t["status"] == "✅ OK").sum())
        st.caption(tr(f"{ok} of {len(t)} sources answered.", f"استجاب {ok} من {len(t)} مصدراً."))


# ---------------------------------------------------------------------------------------------- v1.14 phase 2
def _fao():
    st.caption(tr("FAOSTAT: production, yields, area, prices, trade, food balances, land use, inputs, emissions and food security for 245+ "
                  "countries and territories since 1961. Without an account the platform reads FAO's public bulk files (each domain is downloaded "
                  "once and kept in a compact copy); with a free FAOSTAT account it can also query the API (needed for the largest domains).",
                  "FAOSTAT: الإنتاج والإنتاجية والمساحات والأسعار والتجارة وموازين الغذاء واستخدام الأراضي والمدخلات والانبعاثات والأمن الغذائي لأكثر "
                  "من 245 دولة وإقليماً منذ 1961. دون حساب تقرأ المنصة ملفات الفاو العامة الكاملة (يُنزَّل كل مجال مرة واحدة ويُحفظ بنسخة مضغوطة)، "
                  "ومع حساب FAOSTAT المجاني يمكنها أيضاً الاستعلام عبر الواجهة البرمجية (لازم لأكبر المجالات)."))
    try:
        cat = fao.catalogue()
    except Exception as e:  # noqa: BLE001
        st.error(tr(f"FAOSTAT catalogue unavailable: {e}", f"فهرس FAOSTAT غير متاح: {e}"))
        return
    codes = list(cat["code"])
    meta = cat.set_index("code")
    c1, c2 = st.columns([3, 1])
    if st.session_state.get("fao_dom") not in codes:
        st.session_state["fao_dom"] = "QCL" if "QCL" in codes else codes[0]
    dom = c1.selectbox(tr("Domain", "المجال"), codes, key="fao_dom",
                       format_func=lambda c: f"{meta.loc[c, 'name']} [{c}] · {meta.loc[c, 'mb']:.0f} MB · {meta.loc[c, 'updated']}")
    route = c2.radio(tr("Route", "الطريقة"), ["bulk", "api"], key="fao_route",
                     format_func=lambda r: tr("Bulk files (no account)", "الملفات الكاملة (دون حساب)") if r == "bulk" else tr("API (FAOSTAT account)", "الواجهة البرمجية (حساب)"))
    with st.expander(tr("About this domain", "عن هذا المجال"), expanded=False):
        st.write(meta.loc[dom, "description"] or "—")
        st.caption(meta.loc[dom, "topic"] or "")
    if route == "api":
        c1, c2 = st.columns(2)
        u = c1.text_input(tr("FAOSTAT account e-mail", "بريد حساب FAOSTAT"), key="fao_user_in")
        p = c2.text_input(tr("Password (kept for this session only)", "كلمة المرور (تُحفظ لهذه الجلسة فقط)"), type="password", key="fao_pw_in")
        if u and p:
            st.session_state["fao_user"], st.session_state["fao_password"] = u, p
        st.caption(tr("Create a free account at fao.org/faostat. Element codes for the API are FAOSTAT filter codes (e.g. production 2510).",
                      "أنشئ حساباً مجانياً على fao.org/faostat. رموز العناصر في الواجهة البرمجية هي رموز التصفية (مثل الإنتاج 2510)."))
        if not all(fao.credentials()):
            return
        try:
            items = fao.api_codes(dom, "item")
            elems = fao.api_codes(dom, "element")
        except Exception as e:  # noqa: BLE001
            st.error(str(e))
            return
    else:
        if meta.loc[dom, "mb"] > fao.BULK_MAX_MB:
            st.warning(tr(f"This domain's bulk file is {meta.loc[dom, 'mb']:.0f} MB — too large for the hosted server: use the API route.",
                          f"ملف هذا المجال {meta.loc[dom, 'mb']:.0f} ميغابايت — أكبر من طاقة الخادم: استخدم طريقة الواجهة البرمجية."))
            return
        if not fao.is_ready(dom):
            st.info(tr(f"The domain is downloaded from FAO once ({meta.loc[dom, 'mb']:.0f} MB) and converted; later queries are instant.",
                       f"يُنزَّل المجال من الفاو مرة واحدة ({meta.loc[dom, 'mb']:.0f} ميغابايت) ويُحوَّل؛ والاستعلامات اللاحقة فورية."))
            if st.button(tr("⬇️ Load this domain", "⬇️ حمّل هذا المجال"), type="primary", key="fao_prep"):
                bar = st.progress(0.0)
                try:
                    fao.prepare(dom, lambda f, m: bar.progress(f, text=m))
                    bar.progress(1.0, text=tr("Ready", "جاهز"))
                    st.rerun()
                except Exception as e:  # noqa: BLE001
                    st.error(str(e))
            return
        dims = fao.dimensions(dom)
        items, elems = dims.get("item", {}), dims.get("element", {})
    defaults = {"QCL": (["15", "56", "44", "181"], ["5312", "5412", "5510"]), "PP": (["15", "56"], ["5532"]), "RL": (["6620"], ["5110"])}
    di, de = defaults.get(dom, ([], []))
    c1, c2 = st.columns(2)
    sel_i = c1.multiselect(tr(f"Items ({len(items):,})", f"البنود ({len(items):,})"), list(items), [i for i in di if i in items] or list(items)[:1], key=f"fao_it_{dom}_{route}",
                           format_func=lambda i: f"{items[i]} ({i})")
    sel_e = c2.multiselect(tr(f"Elements ({len(elems):,})", f"العناصر ({len(elems):,})"), list(elems), [e for e in de if e in elems] or list(elems)[:1], key=f"fao_el_{dom}_{route}",
                           format_func=lambda e: f"{elems[e]} ({e})")
    cs = countries_picker("fao")
    agg = st.checkbox(tr("Include FAO regional aggregates (World, Africa, …)", "ضمِّن المجاميع الإقليمية للفاو (العالم، أفريقيا، …)"), key="fao_agg") if route == "bulk" else False
    yr = years_picker("fao", 1961, THIS_YEAR, (1990, THIS_YEAR))
    if st.button(tr("⬇️ Fetch", "⬇️ اجلب"), type="primary", key="fao_go", disabled=not sel_i or not sel_e):
        if route == "bulk":
            _go("fao_bulk", "fao", code=dom, items=sel_i, elements=sel_e, countries=cs, start=yr[0], end=yr[1], aggregates=agg)
        else:
            _go("fao_api", "fao", code=dom, items=sel_i, elements=sel_e, countries=cs, start=yr[0], end=yr[1])
    show_result("fao", f"FAOSTAT {dom}")


def points_picker(key: str) -> list:
    mode = st.radio(tr("Locations", "المواقع"), ["typed", "capitals"], horizontal=True, key=f"{key}_pm",
                    format_func=lambda m: tr("Coordinates (name, latitude, longitude)", "إحداثيات (الاسم، خط العرض، خط الطول)") if m == "typed"
                    else tr("Capital cities of chosen countries", "عواصم دول مختارة"))
    if mode == "typed":
        txt = st.text_area(tr("One location per line — decimal degrees", "موقع في كل سطر — بالدرجات العشرية"),
                           "Cairo, 30.04, 31.24\nAswan, 24.09, 32.90\nNew Valley (Kharga), 25.45, 30.55", key=f"{key}_pts", height=110)
        try:
            return climate.parse_points(txt)
        except core.HubError as e:
            st.error(str(e))
            return []
    try:
        caps = climate.capitals()
    except Exception as e:  # noqa: BLE001
        st.error(tr(f"Capital coordinates unavailable (World Bank API): {e}", f"إحداثيات العواصم غير متاحة (واجهة البنك الدولي): {e}"))
        return []
    cs = countries_picker(key)
    c = caps[caps["country"].isin(cs)]
    st.caption(", ".join(c["name"].head(12)) + (" …" if len(c) > 12 else ""))
    return [{"name": r["name"], "lat": r["lat"], "lon": r["lon"], "country": r["country"]} for _, r in c.iterrows()]


def _climate():
    sub = st.tabs([tr("🗺️ Countries & regions (World Bank CCKP)", "🗺️ الدول والأقاليم (بوابة البنك الدولي)"), tr("🛰️ NASA POWER (points)", "🛰️ NASA POWER (نقاط)"),
                   tr("🌡️ Daily weather since 1940 (ERA5)", "🌡️ الطقس اليومي منذ 1940 (ERA5)"), tr("🔮 Daily projections to 2050 (CMIP6)", "🔮 التوقعات اليومية حتى 2050 (CMIP6)")])
    with sub[0], guard():
        st.caption(tr("Area-weighted climate series for every country and for first-level administrative regions (governorates, provinces, states): "
                      "ERA5 reanalysis (1950–present), CRU TS observations (since 1901) and the CMIP6 multi-model ensemble under SSP scenarios to 2100.",
                      "سلاسل مناخية مرجّحة بالمساحة لكل دولة ولأقاليم المستوى الإداري الأول (المحافظات والولايات): إعادة التحليل ERA5 (من 1950)، ورصد CRU "
                      "(منذ 1901)، ومتوسط نماذج CMIP6 وفق سيناريوهات SSP حتى 2100."))
        c1, c2, c3 = st.columns(3)
        coll = c1.selectbox(tr("Dataset", "مجموعة البيانات"), list(climate.CCKP_COLLECTIONS), key="cc_coll", format_func=lambda k: climate.CCKP_COLLECTIONS[k][0])
        aggr = c2.selectbox(tr("Time step", "الخطوة الزمنية"), ["annual", "monthly"], key="cc_agg",
                            format_func=lambda a: tr("Annual", "سنوي") if a == "annual" else tr("Monthly", "شهري"))
        level = c3.radio(tr("Level", "المستوى"), ["country", "region"], horizontal=True, key="cc_lvl",
                         format_func=lambda x: tr("Countries", "دول") if x == "country" else tr("Regions of a country", "أقاليم دولة"))
        scen, stat = "historical", "mean"
        if coll == "cmip6":
            c1, c2 = st.columns(2)
            scen = c1.selectbox(tr("Scenario", "السيناريو"), climate.CCKP_COLLECTIONS["cmip6"][3], 1, key="cc_scen", format_func=lambda s: climate.SSP_LABEL[s])
            stat = c2.selectbox(tr("Ensemble statistic", "إحصاء المجموعة"), ["median", "p10", "p90"], key="cc_stat",
                                format_func=lambda s: {"median": tr("Median", "الوسيط"), "p10": tr("10th percentile", "المئين العاشر"), "p90": tr("90th percentile", "المئين التسعون")}[s])
        st.session_state.setdefault("cc_vars", ["tas", "pr"])
        vs = st.multiselect(tr("Variables", "المتغيرات"), list(climate.CCKP_VARS), key="cc_vars",
                            format_func=lambda v: f"{_t(climate.CCKP_VARS[v][:2])} ({climate.CCKP_VARS[v][2]})")
        regs, cs = [], []
        if level == "region":
            opts = C.options(_lang())
            ctry = st.selectbox(tr("Country", "الدولة"), list(opts), list(opts).index("EGY"), key="cc_ctry", format_func=lambda c: opts[c])
            ro = climate.region_options(ctry)
            regs = st.multiselect(tr(f"Regions ({len(ro)})", f"الأقاليم ({len(ro)})"), list(ro), list(ro), key=f"cc_regs_{ctry}", format_func=lambda r: ro[r])
        else:
            cs = countries_picker("cc")
        lo, hi = (2015, 2100) if coll == "cmip6" and scen != "historical" else ((1950, 2014) if coll == "cmip6" else ((1901, THIS_YEAR) if coll == "cru" else (1950, THIS_YEAR)))
        yr = years_picker(f"cc_{coll}_{scen == 'historical'}", lo, hi, (max(lo, 1990 if coll != "cmip6" else lo), hi))
        if st.button(tr("⬇️ Fetch", "⬇️ اجلب"), type="primary", key="cc_go", disabled=not vs or not (cs or regs)):
            _go("cckp", "cc", variables=vs, countries=cs, regions_codes=regs, collection=coll, scenario=scen, statistic=stat, aggregation=aggr,
                start=yr[0], end=yr[1])
        show_result("cc", f"CCKP {coll}")
    with sub[1], guard():
        st.caption(tr("NASA POWER: daily or monthly agro-climatology at any point on Earth since 1981 (MERRA-2 meteorology, CERES solar) — "
                      "temperature, rainfall, humidity, wind, radiation and soil wetness.",
                      "NASA POWER: مناخ زراعي يومي أو شهري لأي نقطة على الأرض منذ 1981 (أرصاد MERRA-2 وإشعاع CERES) — الحرارة والمطر والرطوبة "
                      "والرياح والإشعاع ورطوبة التربة."))
        pts = points_picker("pw")
        c1, c2 = st.columns([3, 1])
        ps = c1.multiselect(tr("Parameters", "المعاملات"), list(climate.POWER_PARAMS), ["T2M", "T2M_MAX", "T2M_MIN", "PRECTOTCORR", "RH2M"], key="pw_par",
                            format_func=lambda p: f"{_t(climate.POWER_PARAMS[p])} ({p})")
        fq = c2.selectbox(tr("Frequency", "التكرار"), ["M", "D"], key="pw_fq", format_func=lambda f: _t(core.FREQ_LABEL[f]))
        yr = years_picker("pw", 1981, THIS_YEAR - 1, (2000, THIS_YEAR - 1))
        if st.button(tr("⬇️ Fetch", "⬇️ اجلب"), type="primary", key="pw_go", disabled=not pts or not ps):
            _go("power", "pw", points=pts, parameters=ps, start=yr[0], end=yr[1], freq=fq)
        show_result("pw", "NASA POWER")
    with sub[2], guard():
        st.caption(tr("Open-Meteo historical weather: daily ERA5 / ERA5-Land values since 1940 at any point, including FAO-56 reference "
                      "evapotranspiration (ET₀). Aggregate to monthly or annual in the result panel (sum for rainfall and ET₀, mean for temperature).",
                      "الطقس التاريخي من Open-Meteo: قيم يومية من ERA5 / ERA5-Land منذ 1940 لأي نقطة، ومنها البخر-نتح المرجعي ET₀ (فاو-56). "
                      "جمِّعها شهرياً أو سنوياً من لوحة النتائج (المجموع للمطر وET₀، والمتوسط للحرارة)."))
        pts = points_picker("oh")
        vs = st.multiselect(tr("Variables", "المتغيرات"), list(climate.OM_DAILY), ["temperature_2m_mean", "precipitation_sum", "et0_fao_evapotranspiration"],
                            key="oh_vars", format_func=lambda v: _t(climate.OM_DAILY[v]))
        c1, c2 = st.columns(2)
        d1 = c1.date_input(tr("From", "من"), date(2015, 1, 1), min_value=date(1940, 1, 1), max_value=date.today(), key="oh_d1")
        d2 = c2.date_input(tr("To", "إلى"), date(THIS_YEAR - 1, 12, 31), min_value=date(1940, 1, 1), max_value=date.today(), key="oh_d2")
        if st.button(tr("⬇️ Fetch", "⬇️ اجلب"), type="primary", key="oh_go", disabled=not pts or not vs):
            _go("om_hist", "oh", points=pts, variables=vs, start=str(d1), end=str(d2))
        show_result("oh", "ERA5 daily")
    with sub[3], guard():
        st.caption(tr("Open-Meteo climate-change API: daily CMIP6 HighResMIP simulations (1950–2050) from up to seven high-resolution models, downscaled "
                      "to 10 km. Compare models and average them for an ensemble estimate.",
                      "واجهة تغيّر المناخ من Open-Meteo: محاكاة يومية من CMIP6 HighResMIP (1950–2050) لما يصل إلى سبعة نماذج عالية الدقة، مصغَّرة إلى "
                      "10 كم. قارن النماذج وخذ متوسطها لتقدير جماعي."))
        pts = points_picker("oc")
        c1, c2 = st.columns(2)
        vs = c1.multiselect(tr("Variables", "المتغيرات"), list(climate.OM_CLIMATE_DAILY), ["temperature_2m_mean", "precipitation_sum"], key="oc_vars",
                            format_func=lambda v: _t(climate.OM_CLIMATE_DAILY[v]))
        ms = c2.multiselect(tr("Models", "النماذج"), climate.OM_MODELS, climate.OM_MODELS[:3], key="oc_mod")
        yr = st.slider(tr("Years", "السنوات"), 1950, 2050, (2025, 2050), key="oc_yr")
        if st.button(tr("⬇️ Fetch", "⬇️ اجلب"), type="primary", key="oc_go", disabled=not pts or not vs or not ms):
            _go("om_clim", "oc", points=pts, variables=vs, start=f"{yr[0]}-01-01", end=f"{yr[1]}-12-31", models=ms)
        show_result("oc", "CMIP6 daily")


def _ember():
    st.caption(tr("Ember: electricity generation by source, capacity, demand, imports, power-sector emissions and carbon intensity for 200+ countries and "
                  "regions — yearly since 2000, monthly since 2019.",
                  "Ember: توليد الكهرباء حسب المصدر والقدرة المركبة والطلب والواردات وانبعاثات قطاع الكهرباء وكثافته الكربونية لأكثر من 200 دولة "
                  "ومنطقة — سنوياً منذ 2000 وشهرياً منذ 2019."))
    c1, c2 = st.columns([1, 3])
    fq = c1.selectbox(tr("Frequency", "التكرار"), ["A", "M"], key="em_fq", format_func=lambda f: _t(core.FREQ_LABEL[f]))
    ms = c2.multiselect(tr("Measures", "المقاييس"), list(energy.METRICS), ["Generation (TWh)", "Share of generation (%)", "Emissions intensity (gCO2e/kWh)"],
                        key="em_m", format_func=lambda m: f"{_t(energy.METRICS[m][:2])} ({energy.METRICS[m][2]})")
    src = st.multiselect(tr("Sources", "المصادر"), energy.SOURCES, ["Total generation", "Fossil", "Renewables", "Solar", "Wind"], key="em_src")
    cs = countries_picker("em")
    reg = st.checkbox(tr("Include regions (World, EU, Africa, …)", "ضمِّن المناطق (العالم، الاتحاد الأوروبي، أفريقيا، …)"), key="em_reg")
    yr = years_picker("em", 2000, THIS_YEAR, (2000, THIS_YEAR))
    if st.button(tr("⬇️ Fetch", "⬇️ اجلب"), type="primary", key="em_go", disabled=not ms or not src):
        _go("ember", "em", metrics=ms, sources=src, countries=cs, start=yr[0], end=yr[1], freq=fq, regions=reg)
    show_result("em", "Ember electricity")


# ---------------------------------------------------------------------------------------------- v2.4.1 sources
def _sdg():
    st.caption(tr("UN SDG Global Database: every indicator of the 17 Sustainable Development Goals (poverty, hunger, health, education, gender, "
                  "water, energy, work, inequality, cities, climate, institutions…) compiled by the UN from the custodian agencies, for every country.",
                  "قاعدة بيانات أهداف التنمية المستدامة للأمم المتحدة: كل مؤشرات الأهداف السبعة عشر (الفقر والجوع والصحة والتعليم والمساواة بين الجنسين "
                  "والمياه والطاقة والعمل وعدم المساواة والمدن والمناخ والمؤسسات…) تجمعها الأمم المتحدة من الوكالات المسؤولة، لكل الدول."))
    c1, c2 = st.columns([1, 3])
    goal = c1.selectbox(tr("Goal", "الهدف"), [""] + list(sdg.GOALS), key="sdg_goal",
                        format_func=lambda g: tr("All goals", "كل الأهداف") if not g else f"{g}. {sdg.GOALS[g]}")
    q = c2.text_input(tr("Filter series (English keywords)", "تصفية السلاسل (كلمات إنجليزية)"), key="sdg_q", placeholder="poverty, stunting, electricity…")
    try:
        cat = sdg.series_list()
    except core.HubError as e:
        st.warning(tr(f"Could not load the SDG catalogue: {e}", f"تعذّر تحميل فهرس أهداف التنمية: {e}"))
        cat = pd.DataFrame(columns=["code", "description", "goal", "indicator"])
    if goal:
        cat = cat[cat["goal"].astype(str).str.split(",").map(lambda g: goal in g)]
    if q.strip():
        hay = (cat["code"] + " " + cat["description"]).str.lower()
        cat = cat[[all(w in h for w in q.lower().split()) for h in hay]]
    opts = dict(zip(cat["code"], cat["indicator"].astype(str) + " · " + cat["description"].astype(str)))
    ser = st.multiselect(tr("Series", "السلاسل"), list(opts), key="sdg_ser", format_func=lambda c: f"{c} — {opts.get(c, c)[:110]}")
    cs = countries_picker("sdg")
    c3, c4 = st.columns(2)
    tot = c3.checkbox(tr("Totals only (no breakdown by sex, age, location…)", "الإجماليات فقط (دون تفصيل حسب الجنس والعمر والمكان…)"), True, key="sdg_tot")
    reg = c4.checkbox(tr("Add World and continents", "أضف العالم والقارات"), key="sdg_reg")
    yr = years_picker("sdg", 2000, THIS_YEAR, (2000, THIS_YEAR))
    if st.button(tr("⬇️ Fetch", "⬇️ اجلب"), type="primary", key="sdg_go", disabled=not ser):
        _go("sdg", "sdg", series=ser, countries=cs, start=yr[0], end=yr[1], totals_only=tot, regions=reg)
    show_result("sdg", "UN SDG indicators")


def _who():
    st.caption(tr("WHO Global Health Observatory: 2,000+ health indicators for every member state — life expectancy, mortality, nutrition, "
                  "risk factors, health spending and workforce, universal health coverage, environment and health.",
                  "المرصد الصحي العالمي لمنظمة الصحة العالمية: أكثر من 2000 مؤشر صحي لكل الدول الأعضاء — متوسط العمر والوفيات والتغذية وعوامل الخطر "
                  "والإنفاق الصحي والقوى العاملة الصحية والتغطية الصحية الشاملة والبيئة والصحة."))
    pop = st.multiselect(tr("Common indicators", "مؤشرات شائعة"), list(health.POPULAR), ["WHOSIS_000001", "MDG_0000000007"], key="who_pop",
                         format_func=lambda c: health.POPULAR[c])
    more = st.text_input(tr("Other indicator codes (comma-separated, from the search tab or the GHO site)",
                            "رموز مؤشرات أخرى (مفصولة بفواصل، من تبويب البحث أو موقع المرصد)"), key="who_more")
    codes = pop + [c.strip() for c in more.split(",") if c.strip()]
    cs = countries_picker("who")
    both = st.checkbox(tr("Both sexes only", "الجنسان معاً فقط"), True, key="who_both")
    yr = years_picker("who", 1990, THIS_YEAR, (2000, THIS_YEAR))
    if st.button(tr("⬇️ Fetch", "⬇️ اجلب"), type="primary", key="who_go", disabled=not codes):
        _go("who", "who", codes=codes, countries=cs, start=yr[0], end=yr[1], both_sexes_only=both)
    show_result("who", "WHO health")


_PINK_COMMON = ["crude_oil_average", "crude_oil_brent", "natural_gas_europe", "coal_australian", "wheat_us_hrw", "maize", "rice_thai_5",
                "soybeans", "sugar_world", "coffee_arabica", "palm_oil", "urea", "dap", "copper", "aluminum", "gold", "iron_ore_cfr_spot"]


def _pink():
    st.caption(tr("World Bank Commodity Price Data (the Pink Sheet): nominal prices of ~70 commodities — energy, grains, oils, beverages, "
                  "fertilisers, metals — and the World Bank price indices, monthly since 1960 and annual. World prices apply to every country.",
                  "بيانات أسعار السلع الأولية للبنك الدولي (Pink Sheet): الأسعار الاسمية لنحو 70 سلعة — الطاقة والحبوب والزيوت والمشروبات والأسمدة "
                  "والمعادن — ومؤشرات أسعار البنك الدولي، شهرياً منذ 1960 وسنوياً. الأسعار عالمية وتصلح لدراسة أي دولة."))
    c1, c2 = st.columns(2)
    fq = c1.selectbox(tr("Frequency", "التكرار"), ["M", "A"], key="pk_fq", format_func=lambda f: _t(core.FREQ_LABEL[f]))
    sh = c2.selectbox(tr("Table", "الجدول"), ["prices", "indices"], key="pk_sh",
                      format_func=lambda s: tr("Prices", "الأسعار") if s == "prices" else tr("Price indices", "مؤشرات الأسعار"))
    if st.button(tr("📋 Load the commodity list", "📋 حمّل قائمة السلع"), key="pk_list"):
        with st.spinner(tr("Downloading the Pink Sheet…", "جارٍ تنزيل ملف الأسعار…")):
            st.session_state["_pk_list"] = global_files.pink_list(fq, sh)
    lst = st.session_state.get("_pk_list")
    if lst is None:
        st.info(tr("Load the list to choose commodities.", "حمّل القائمة لاختيار السلع."))
        return
    opts = dict(zip(lst["series_id"], lst["indicator"] + " (" + lst["unit"] + ")"))
    default = [c for c in _PINK_COMMON if c in opts][:6]
    items = st.multiselect(tr("Commodities", "السلع"), list(opts), default, key="pk_items", format_func=lambda c: opts.get(c, c))
    yr = years_picker("pk", 1960, THIS_YEAR, (2000, THIS_YEAR))
    if st.button(tr("⬇️ Fetch", "⬇️ اجلب"), type="primary", key="pk_go", disabled=not items):
        _go("pink", "pk", items=items, freq=fq, start=yr[0], end=yr[1], sheet=sh)
    show_result("pk", "Commodity prices")


def _pwt():
    st.caption(tr("Penn World Table 11.0 (Groningen Growth and Development Centre): real GDP at PPP, population, employment, hours, human capital, "
                  "capital stock, TFP, labour share and price levels for 185 countries since 1950 — the standard panel for growth research.",
                  "جدول بن العالمي 11.0 (مركز جرونينجن للنمو والتنمية): الناتج الحقيقي بتعادل القوة الشرائية والسكان والتشغيل وساعات العمل ورأس المال "
                  "البشري ورصيد رأس المال والإنتاجية الكلية ونصيب العمل ومستويات الأسعار لـ185 دولة منذ 1950 — البيانات المعيارية لأبحاث النمو."))
    vs = st.multiselect(tr("Variables", "المتغيرات"), list(global_files.PWT_VARS), ["rgdpna", "pop", "emp", "hc", "rnna", "rtfpna", "labsh"], key="pwt_v",
                        format_func=lambda v: f"{v} — {global_files.PWT_VARS[v][0]}")
    cs = countries_picker("pwt")
    yr = years_picker("pwt", 1950, 2023, (1970, 2023))
    st.caption(tr("The first request downloads the whole table once (about 10 MB); later ones read it from the cache.",
                  "الطلب الأول ينزّل الجدول كاملاً مرة واحدة (نحو 10 ميجابايت)، وما بعده يُقرأ من الذاكرة المؤقتة."))
    if st.button(tr("⬇️ Fetch", "⬇️ اجلب"), type="primary", key="pwt_go", disabled=not vs):
        _go("pwt", "pwt", variables=vs, countries=cs, start=yr[0], end=yr[1])
    show_result("pwt", "Penn World Table")


_OFFICES = {"statcan": ("🇨🇦 Statistics Canada", "🇨🇦 هيئة الإحصاء الكندية"), "ibge": ("🇧🇷 IBGE (Brazil)", "🇧🇷 الإحصاء البرازيلي IBGE"),
            "bls": ("🇺🇸 BLS (United States)", "🇺🇸 مكتب إحصاءات العمل الأمريكي"), "ons": ("🇬🇧 ONS (United Kingdom)", "🇬🇧 الإحصاء البريطاني ONS")}


def _codes(popular: dict, key: str, label: tuple, default: list, help_en: str, help_ar: str) -> list:
    sel = st.multiselect(tr("Popular series", "سلاسل شائعة"), list(popular), default, key=f"{key}_pop", format_func=lambda c: f"{c} — {popular[c]}")
    extra = st.text_input(tr(*label), key=f"{key}_more", help=tr(help_en, help_ar))
    return list(dict.fromkeys(sel + [c.strip() for c in re.split(r"[,\s;،]+", extra) if c.strip()]))


def _national():
    st.caption(tr("Official series straight from national statistics offices that publish an open API. For any other country's office — "
                  "including those that publish only Excel tables, such as CAPMAS — use «📥 Import an official table» in the Data Basket; "
                  "many national series are also in DBnomics.",
                  "سلاسل رسمية مباشرة من مكاتب الإحصاء الوطنية التي تتيح واجهة برمجية مفتوحة. ولأي مكتب إحصاء آخر — ومنها التي تنشر جداول Excel "
                  "فقط مثل الجهاز المركزي للتعبئة العامة والإحصاء — استخدم «📥 استيراد جدول رسمي» في سلة البيانات، وكثير من السلاسل الوطنية موجود "
                  "أيضاً في DBnomics."))
    o = st.radio(tr("Office", "المكتب"), list(_OFFICES), horizontal=True, key="nat_o", format_func=lambda k: tr(*_OFFICES[k]))
    if o == "statcan":
        st.caption(tr("Every Statistics Canada table is made of numbered series (vectors). Find a vector on the table's page (Add/Remove data → "
                      "Display options → Vector identifier) and enter it here.",
                      "كل جدول في هيئة الإحصاء الكندية مكوّن من سلاسل مرقّمة (vectors). تجد رقم السلسلة في صفحة الجدول (Add/Remove data ← "
                      "Display options ← Vector identifier) وتكتبه هنا."))
        codes = _codes(national.STATCAN_POPULAR, "nat_sc", ("More vectors (e.g. v41690973)", "سلاسل أخرى (مثل v41690973)"), ["v41690973", "v2062815"],
                       "Separate several vectors with commas.", "افصل بين عدة سلاسل بفواصل.")
        yr = years_picker("nat_sc", 1914, THIS_YEAR, (2000, THIS_YEAR))
        if st.button(tr("⬇️ Fetch", "⬇️ اجلب"), type="primary", key="nat_sc_go", disabled=not codes):
            _go("statcan", "nat_statcan", vectors=codes, start=yr[0], end=yr[1])
    elif o == "ibge":
        st.caption(tr("A SIDRA series is a table number and a variable number (e.g. 1737/63 = IPCA monthly change). Both are shown on the table's "
                      "page at sidra.ibge.gov.br.", "سلسلة SIDRA هي رقم جدول ورقم متغير (مثل 1737/63 = التغير الشهري لمؤشر IPCA)، ويظهر الرقمان "
                      "في صفحة الجدول على sidra.ibge.gov.br."))
        codes = _codes(national.IBGE_POPULAR, "nat_ib", ("More table/variable pairs (e.g. 1737/63)", "أزواج جدول/متغير أخرى (مثل 1737/63)"),
                       ["1737/63"], "Separate several pairs with commas.", "افصل بين عدة أزواج بفواصل.")
        lvl = st.selectbox(tr("Geography", "المستوى الجغرافي"), list(national.IBGE_LEVELS), key="nat_ib_lvl", format_func=lambda k: _t(national.IBGE_LEVELS[k]))
        yr = years_picker("nat_ib", 1980, THIS_YEAR, (2015, THIS_YEAR))
        if st.button(tr("⬇️ Fetch", "⬇️ اجلب"), type="primary", key="nat_ib_go", disabled=not codes):
            _go("ibge", "nat_ibge", codes=codes, level=lvl, start=yr[0], end=yr[1])
    elif o == "bls":
        st.caption(tr("BLS series IDs are shown on every BLS data page (e.g. CUUR0000SA0 = CPI-U). Without a key BLS answers 25 requests a day "
                      "and 10 years per request; the platform splits longer periods. A free BLS_API_KEY in Secrets raises the limits.",
                      "رموز سلاسل BLS مكتوبة في كل صفحة بيانات لديه (مثل CUUR0000SA0 = مؤشر أسعار المستهلك). بلا مفتاح يجيب BLS على 25 طلباً يومياً "
                      "و10 سنوات للطلب، والمنصة تقسم الفترات الأطول. مفتاح BLS_API_KEY المجاني في Secrets يرفع الحدود."))
        codes = _codes(national.BLS_POPULAR, "nat_bl", ("More series IDs", "رموز سلاسل أخرى"), ["CUUR0000SA0", "LNS14000000"],
                       "Separate several IDs with commas.", "افصل بين عدة رموز بفواصل.")
        yr = years_picker("nat_bl", 1913, THIS_YEAR, (THIS_YEAR - 9, THIS_YEAR))
        if st.button(tr("⬇️ Fetch", "⬇️ اجلب"), type="primary", key="nat_bl_go", disabled=not codes):
            _go("bls", "nat_bls", series=codes, start=yr[0], end=yr[1])
    else:
        st.caption(tr("Every ONS time series has a four-character code (CDID) shown on its page, e.g. D7G7 = CPI annual rate. Add the dataset "
                      "after a slash when a code is published in several datasets (D7G7/MM23).",
                      "لكل سلسلة زمنية في ONS رمز من أربعة أحرف (CDID) يظهر في صفحتها، مثل D7G7 = المعدل السنوي للتضخم. أضف مجموعة البيانات بعد "
                      "شرطة مائلة إن نُشر الرمز في أكثر من مجموعة (D7G7/MM23)."))
        codes = _codes(national.ONS_POPULAR, "nat_on", ("More CDIDs", "رموز CDID أخرى"), ["D7G7", "MGSX"],
                       "Separate several codes with commas.", "افصل بين عدة رموز بفواصل.")
        fq = st.selectbox(tr("Frequency", "التكرار"), ["auto", "A", "Q", "M"], key="nat_on_fq",
                          format_func=lambda f: tr("Highest available", "أعلى تكرار متاح") if f == "auto" else _t(core.FREQ_LABEL[f]))
        yr = years_picker("nat_on", 1850, THIS_YEAR, (2000, THIS_YEAR))
        if st.button(tr("⬇️ Fetch", "⬇️ اجلب"), type="primary", key="nat_on_go", disabled=not codes):
            _go("ons", "nat_ons", cdids=codes, freq=fq, start=yr[0], end=yr[1])
    show_result(f"nat_{o}", tr(*_OFFICES[o]).split(" ", 1)[1])


def _specialised():
    st.caption(tr("Data published by specialised international organisations, fetched through DBnomics, which keeps each organisation's own series "
                  "codes (UNCTADstat and the WTO's own APIs need subscription keys). Pick an organisation, find a dataset by keyword, choose countries "
                  "with the usual picker and any other dimension. Inequality series come from WID.world as republished by Our World in Data.",
                  "بيانات تنشرها المنظمات الدولية المتخصصة، تُجلب عبر DBnomics الذي يحتفظ برموز السلاسل الأصلية لكل منظمة (فواجهتا الأونكتاد "
                  "ومنظمة التجارة العالمية الرسميتان تتطلبان مفتاح اشتراك). اختر المنظمة، وابحث عن مجموعة البيانات بكلمة، واختر الدول من القائمة "
                  "المعتادة وأي بُعد آخر. أما سلاسل عدم المساواة فمن WID.world كما يعيد نشرها موقع عالمنا في بيانات."))
    orgs = list(specialised.ORGS) + ["WID"]
    org = st.radio(tr("Organisation", "المنظمة"), orgs, horizontal=True, key="sp_o")
    if org == "WID":
        st.caption(tr("World Inequality Database: distributional national accounts by Piketty, Saez, Zucman, Chancel and co-authors.",
                      "قاعدة بيانات عدم المساواة العالمية: الحسابات القومية التوزيعية لبيكيتي وسايز وزوكمان وشانسل وزملائهم."))
        charts = st.multiselect(tr("Indicators", "المؤشرات"), list(specialised.WID_CHARTS), ["income-share-top-1-before-tax-wid"], key="sp_wid",
                                format_func=lambda c: _t(specialised.WID_CHARTS[c]))
        cs = countries_picker("sp_wid")
        yr = years_picker("sp_wid", 1900, THIS_YEAR, (1980, THIS_YEAR))
        if st.button(tr("⬇️ Fetch", "⬇️ اجلب"), type="primary", key="sp_wid_go", disabled=not charts):
            _go("wid", "sp_wid", charts=charts, countries=cs, start=yr[0], end=yr[1])
        show_result("sp_wid", "WID inequality")
        return
    o = specialised.ORGS[org]
    st.caption(f"{_t(o['about'])} · {o['site']}")
    q = st.text_input(tr("Find a dataset (keywords in English)", "ابحث عن مجموعة بيانات (كلمات بالإنجليزية)"), key=f"sp_q_{org}",
                      placeholder="tariff, export, FDI, unemployment…")
    try:
        ds = specialised.find_datasets(org, q)
    except Exception as e:  # noqa: BLE001
        st.error(tr(f"The dataset list is unavailable right now: {e}", f"قائمة مجموعات البيانات غير متاحة حالياً: {e}"))
        return
    if ds.empty:
        st.info(tr("No dataset matches these words.", "لا توجد مجموعة بيانات تطابق هذه الكلمات."))
        return
    names = ds.set_index("code")["name"].to_dict()
    d = st.selectbox(tr(f"Dataset ({len(ds)})", f"مجموعة البيانات ({len(ds)})"), list(names), key=f"sp_d_{org}",
                     format_func=lambda c: f"{c} — {names[c]}")
    try:
        dims = dbnomics.dimensions(org, d)
    except Exception as e:  # noqa: BLE001
        st.error(tr(f"Could not read this dataset's dimensions: {e}", f"تعذّر قراءة أبعاد مجموعة البيانات: {e}"))
        return
    area = specialised.area_dim(dims)
    cs = countries_picker("sp") if area else []
    if not area:
        st.caption(tr("This dataset has no country dimension.", "لا يوجد بُعد للدول في مجموعة البيانات هذه."))
    choice = {}
    others_ = [k for k in dims["order"] if k != area and dims["values"].get(k)]
    cols = st.columns(3)
    for i, dim in enumerate(others_):
        vals = dims["values"][dim]
        sel = cols[i % 3].multiselect(dims["labels"].get(dim, dim), list(vals), list(vals)[:1], key=f"sp_dim_{org}_{d}_{dim}",
                                      format_func=lambda c, v=vals: f"{v.get(c, c)} ({c})")
        if sel:
            choice[dim] = sel
    yr = years_picker("sp", 1950, THIS_YEAR, (2000, THIS_YEAR))
    if st.button(tr("⬇️ Fetch", "⬇️ اجلب"), type="primary", key="sp_go"):
        _go("spec", "sp", org=org, dataset=d, dims=choice, countries=cs, start=yr[0], end=yr[1])
    res = st.session_state.get("_hub_sp")
    miss = (res[1][0] or {}).get("params", {}).get("missing_countries") if res and res[1] else None
    if miss:
        st.warning(tr(f"Not in this dataset: {', '.join(miss)}", f"غير موجودة في مجموعة البيانات هذه: {'، '.join(miss)}"))
    show_result("sp", f"{org} {d}")


def _grapher():
    st.caption(tr("Our World in Data: any of its ~5,000 charts — health, education, poverty and inequality, demography, food, energy, democracy, "
                  "conflict… Pick a common chart or paste a chart's address (ourworldindata.org/grapher/…).",
                  "عالمنا في بيانات: أي مخطط من نحو 5000 مخطط — الصحة والتعليم والفقر وعدم المساواة والسكان والغذاء والطاقة والديمقراطية والنزاعات… "
                  "اختر مخططاً شائعاً أو الصق عنوان المخطط (ourworldindata.org/grapher/…)."))
    pop = st.multiselect(tr("Common charts", "مخططات شائعة"), list(global_files.GRAPHER_POPULAR), ["life-expectancy"], key="gr_pop",
                         format_func=lambda s: global_files.GRAPHER_POPULAR[s])
    more = st.text_area(tr("Other charts: names or addresses, one per line", "مخططات أخرى: الاسم أو العنوان، واحد في كل سطر"), key="gr_more", height=80)
    slugs = pop + [x.strip() for x in more.splitlines() if x.strip()]
    cs = countries_picker("gr")
    agg = st.checkbox(tr("Include regions and income groups", "ضمِّن الأقاليم ومجموعات الدخل"), key="gr_agg")
    yr = years_picker("gr", 1800, THIS_YEAR + 100, (1990, THIS_YEAR))
    if st.button(tr("⬇️ Fetch", "⬇️ اجلب"), type="primary", key="gr_go", disabled=not slugs):
        try:
            slugs = [global_files.slug_of(x) for x in slugs]
        except core.HubError as e:
            st.error(str(e))
            return
        _go("grapher", "gr", slugs=slugs, countries=cs, start=yr[0], end=yr[1], aggregates=agg)
    show_result("gr", "Our World in Data")
