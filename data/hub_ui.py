"""Data Hub — global data (v1.14): unified search and one tab per source, all feeding the Data Basket in one tidy
layout with citations, frequency conversion, panel layout and a quality report."""
from __future__ import annotations

import json
from datetime import date

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.memory import set_memory
from core.utils import csv_download, excel_download, guard, is_ar, tr
from data.hub import core
from data.hub import countries as C
from data.hub import dbnomics, imf, others, registry, sdmx, trade, worldbank

THIS_YEAR = date.today().year


def _t(pair):
    return pair[1] if is_ar() else pair[0]


def _lang():
    return "ar" if is_ar() else "en"


# ---------------------------------------------------------------------------------------------- cached runner
@st.cache_data(ttl=86400, show_spinner=False, max_entries=60)
def _run(kind: str, args_json: str):
    a = json.loads(args_json)
    fn = {"wb": worldbank.fetch, "imf": imf.fetch, "dbn_series": dbnomics.fetch_series, "dbn_dataset": dbnomics.fetch_dataset,
          "sdmx": sdmx.fetch, "fred": others.fred_fetch, "owid": others.owid_fetch, "comtrade": trade.comtrade, "wits": trade.wits}[kind]
    df, f = fn(**a)
    return df, (f.__dict__ if f else None)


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
    hi = hi or THIS_YEAR
    d1, d2 = default[0], min(hi, default[1] or THIS_YEAR)
    return st.slider(tr("Period", "الفترة"), lo, hi, (max(lo, d1), min(hi, d2)), key=f"{key}_yr")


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
                "frequency": tgt, "retrieved": date.today().isoformat()}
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
                         "Our World in Data and 80+ providers through DBnomics. Everything arrives in one layout, with its citation.",
                         "بيانات دولية لكل دول العالم: التنمية والاقتصاد الكلي والأسعار والمالية والعمل والتجارة والزراعة والطاقة والكربون — من البنك الدولي وصندوق "
                         "النقد الدولي وOECD ويوروستات والمركزي الأوروبي وبنك التسويات الدولية ومنظمة العمل الدولية واليونيسف وUN Comtrade وWITS وFRED "
                         "وعالمنا في بيانات وأكثر من 80 مصدراً عبر DBnomics. وتصل كلها بشكل موحد ومع توثيقها."))
    pages = {"search": tr("🔎 Search all sources", "🔎 بحث في كل المصادر"), "wb": tr("🏦 World Bank", "🏦 البنك الدولي"), "imf": tr("💱 IMF", "💱 صندوق النقد"),
             "dbn": tr("🌐 DBnomics (80+ providers)", "🌐 DBnomics (أكثر من 80 مصدراً)"),
             "sdmx": tr("📊 OECD · Eurostat · ECB · BIS · ILO · UNICEF", "📊 OECD · يوروستات · المركزي الأوروبي · BIS · العمل الدولية · اليونيسف"),
             "trade": tr("🚢 Trade (Comtrade · WITS · Trade Map)", "🚢 التجارة (Comtrade · WITS · Trade Map)"), "owid": tr("🌱 Carbon & energy", "🌱 الكربون والطاقة"),
             "fred": "🇺🇸 FRED", "test": tr("🩺 Connection test", "🩺 اختبار الاتصال")}
    # one source at a time (tabs would query every catalogue on each page load)
    page = st.radio(tr("Source", "المصدر"), list(pages), horizontal=True, key="hub_page", format_func=lambda k: pages[k], label_visibility="collapsed")
    fn = {"search": _search, "wb": _worldbank, "imf": _imf, "dbn": _dbnomics, "sdmx": _sdmx, "trade": _trade, "owid": _owid, "fred": _fred, "test": _test}[page]
    with guard():
        fn()


def _search():
    c1, c2 = st.columns([3, 2])
    q = c1.text_input(tr("What are you looking for?", "عمّ تبحث؟"), placeholder=tr("e.g. wheat yield, inflation, unemployment youth, CO2 per capita",
                                                                                    "مثال: wheat yield، inflation، unemployment youth، CO2 per capita"), key="hs_q")
    srcs = c2.multiselect(tr("Sources", "المصادر"), [k for k, v in registry.SOURCES.items() if v["search"]],
                          ["worldbank", "imf", "dbnomics", "owid", "comtrade"], key="hs_src", format_func=lambda k: _t(registry.SOURCES[k]["name"])[:40])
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
    direct = sel[sel["source"].isin(["worldbank", "imf", "owid", "fred", "comtrade"])]
    other = sel[~sel.index.isin(direct.index)]
    for _, r in other.iterrows():
        st.info(tr(f"'{r['name']}' is a {r['source']} dataset: open the corresponding tab and choose its dimensions (code: {r['id']}).",
                   f"«{r['name']}» مجموعة بيانات من {r['source']}: افتح التبويب المناظر واختر أبعادها (الرمز: {r['id']})."))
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
