"""Integrated assessment models tab (v1.13, Catalogue §2.6): DICE-2016R2, RICE-2010 and PAGE09."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analytics import charts as ch
from analytics import iam
from analytics import page09 as pg
from analytics import reg_report as rp
from analytics import rice
from analytics import ts_ui as tu
from analytics import v113_report as vr
from core.utils import guard, tr, is_ar, insight, excel_download

PAL = ch.PALETTES["academic"]
_code, _lang = tu._code, tu._lang
tu._AR_COLS.update({
    "Scenario": "السيناريو", "Welfare": "الرفاه", "SCC 2020 ($/tCO₂)": "تكلفة الكربون 2020 (دولار/طن)", "Peak temperature (°C)": "ذروة الحرارة (°م)",
    "Year of peak": "سنة الذروة", "T 2030 (°C)": "الحرارة 2030 (°م)", "T 2050 (°C)": "الحرارة 2050 (°م)", "T 2100 (°C)": "الحرارة 2100 (°م)",
    "Emissions 2030": "الانبعاثات 2030", "Emissions 2050": "الانبعاثات 2050", "Emissions 2100": "الانبعاثات 2100",
    "Carbon price 2030": "سعر الكربون 2030", "Carbon price 2050": "سعر الكربون 2050", "Carbon price 2100": "سعر الكربون 2100",
    "PV damages 2015–2300 @3% (tril. $)": "القيمة الحالية للأضرار 2015–2300 بخصم 3% (تريليون $)",
    "PV abatement 2015–2300 @3% (tril. $)": "القيمة الحالية لتكاليف الخفض 2015–2300 بخصم 3% (تريليون $)",
    "Parameter": "المعلمة", "Value": "القيمة", "SCC 2020": "تكلفة الكربون 2020", "T 2100": "الحرارة 2100", "Peak T": "ذروة الحرارة",
    "μ 2050": "μ 2050", "Year μ ≥ 1": "سنة بلوغ μ = 1", "ECS": "حساسية المناخ", "Damages 2100 (%)": "الأضرار 2100 (%)", "Variable": "المتغير",
    "T 2105 (°C)": "الحرارة 2105 (°م)", "Peak T (°C)": "ذروة الحرارة (°م)", "Sea-level rise 2105 (m)": "ارتفاع البحر 2105 (م)",
    "Emissions 2055 (GtC)": "الانبعاثات 2055 (جيجا طن كربون)", "World damages 2105 (% GDP)": "الأضرار العالمية 2105 (% من الناتج)",
    "Region": "الإقليم", "Damages 2105 base (% GDP)": "الأضرار 2105 أساس (% من الناتج)", "Damages 2105 with price (% GDP)": "الأضرار 2105 مع السعر (% من الناتج)",
    "Abatement cost 2025 with price (% GDP)": "تكلفة الخفض 2025 مع السعر (% من الناتج)", "SCC share (base, $/tCO₂)": "حصة تكلفة الكربون (أساس، دولار/طن)",
    "Year": "السنة", "T policy A (°C)": "الحرارة — السياسة أ (°م)", "T policy B (°C)": "الحرارة — السياسة ب (°م)", "Sea level A (m)": "مستوى البحر أ (م)",
    "Sea level B (m)": "مستوى البحر ب (م)", "CO₂ A (ppm)": "CO₂ أ (جزء في المليون)", "CO₂ B (ppm)": "CO₂ ب (جزء في المليون)",
    "SCC contribution ($/tCO₂)": "الإسهام في تكلفة الكربون (دولار/طن)", "Model": "النموذج", "Emission year": "سنة الانبعاث",
    "SCC ($/tCO₂)": "تكلفة الكربون (دولار/طن CO₂)", "Price base": "أساس الأسعار", "Discounting": "الخصم", "SCC": "تكلفة الكربون",
    "Total effect ($ trillion)": "الأثر الكلي (تريليون $)", "T 2200": "الحرارة 2200", "ρ": "ρ"})


def _t(pair):
    return pair[1] if is_ar() else pair[0]


def _chart(fig, key, name):
    st.plotly_chart(fig, config=ch.plotly_export_config("png", 3, name), key=key)


def _table(df, digits=3):
    st.dataframe(tu._disp(df).round(digits), width="stretch", hide_index=True)


def _finish(kind, key, sheets, title, tables=(), code_kw=None, meth_kw=None):
    txt, refs = vr.methodology(kind, _lang(), **(meth_kw or {}))
    with st.expander(tr("📝 Methodology paragraph & references", "📝 فقرة المنهجية والمراجع"), expanded=False):
        st.text_area("m", txt, height=170, key=f"{key}_meth", label_visibility="collapsed")
        st.markdown("\n".join(f"- {x}" for x in refs))
    c1, c2 = st.columns(2)
    with c1:
        excel_download({k: v for k, v in sheets.items() if isinstance(v, pd.DataFrame)}, f"{key}.xlsx", key=f"{key}_xl")
    with c2:
        items = [("h", tr("Methodology", "المنهجية")), ("p", txt)] + [("table", t_.round(4).astype(str)) for t_ in tables] + [("bullets", refs)]
        st.download_button(tr("⬇️ Word report", "⬇️ تقرير Word"), rp.to_docx(items, title, is_ar()), f"{key}.docx", key=f"{key}_docx")
    _code(vr.code(kind, **(code_kw or {})), f"{key}_code")


# ------------------------------------------------------------------ cached solvers
@st.cache_resource(show_spinner=False)
def _dice_default():
    return iam.default_solution()


def _pkey(p: dict) -> tuple:
    return tuple(sorted((k, float(v)) for k, v in p.items() if isinstance(v, (int, float))))


@st.cache_data(show_spinner=False, max_entries=40)
def _dice_run(key: str, pk: tuple, price0: float, growth: float, neg_from):
    p = dict(iam.DICE2016R2, **{k: v for k, v in pk})
    p["T"] = int(p["T"])
    p["tstep"] = int(p["tstep"])
    p["start"] = int(p["start"])
    p["tnopol"] = int(p["tnopol"])
    ref = _dice_default()
    return iam.run_scenario(key, p, price0, growth, warm=ref, neg_from=neg_from)


@st.cache_data(show_spinner=False, max_entries=10)
def _dice_sens(pk: tuple):
    p = dict(iam.DICE2016R2, **{k: v for k, v in pk})
    for k in ("T", "tstep", "start", "tnopol"):
        p[k] = int(p[k])
    return iam.sensitivity(p)


@st.cache_data(show_spinner=False, max_entries=6)
def _dice_mc(n: int, seed: int):
    return iam.monte_carlo(n, seed=seed)


@st.cache_resource(show_spinner=False)
def _rice_base():
    return rice.base()


@st.cache_resource(show_spinner=False)
def _rice_opt():
    return rice.optimise()


# ------------------------------------------------------------------ main
def render_iam():
    st.caption("🌍 " + tr("Integrated assessment models couple the economy, emissions, the carbon cycle, climate and damages to evaluate climate policy "
                         "and compute the social cost of carbon. The three models below are the ones behind most published SCC estimates.",
                         "تربط نماذج التقييم المتكامل الاقتصاد والانبعاثات ودورة الكربون والمناخ والأضرار لتقييم سياسات المناخ وحساب التكلفة الاجتماعية "
                         "للكربون. والنماذج الثلاثة أدناه هي التي تقوم عليها معظم التقديرات المنشورة لهذه التكلفة."))
    sub = st.tabs([tr("🌐 DICE-2016R2 (global)", "🌐 DICE-2016R2 (عالمي)"), tr("🗺️ RICE-2010 (12 regions)", "🗺️ RICE-2010 (12 إقليماً)"),
                   tr("🎲 PAGE09 (uncertainty)", "🎲 PAGE09 (عدم اليقين)"), tr("⚖️ Compare SCC", "⚖️ مقارنة تكلفة الكربون")])
    with sub[0], guard():
        _dice()
    with sub[1], guard():
        _rice()
    with sub[2], guard():
        _page()
    with sub[3], guard():
        _compare()


def _dice_params(guided: bool) -> tuple:
    p = dict(iam.DICE2016R2)
    neg_from = None
    if guided:
        st.caption(tr("Guided mode uses the published DICE-2016R2 calibration. Switch to expert mode to change any assumption.",
                      "يستخدم النمط الموجّه معايرة DICE-2016R2 المنشورة. انتقل إلى نمط الخبير لتغيير أي افتراض."))
        return p, neg_from
    a, b, c, d = st.columns(4)
    p["t2xco2"] = a.slider(_t(iam.PARAM_LABELS["t2xco2"]), 1.5, 6.0, 3.1, 0.1, key="dc_ecs")
    p["a2"] = b.select_slider(_t(iam.PARAM_LABELS["a2"]), [0.00118, 0.00181, 0.00227, 0.00350, 0.00454, 0.00744], 0.00227, key="dc_a2",
                              format_func=lambda v: {0.00744: "0.00744 (Howard–Sterner)", 0.00227: "0.00227 (DICE-2016R2)"}.get(v, str(v)))
    p["prstp"] = c.slider(_t(iam.PARAM_LABELS["prstp"]), 0.001, 0.03, 0.015, 0.001, format="%.3f", key="dc_rho")
    p["elasmu"] = d.slider(_t(iam.PARAM_LABELS["elasmu"]), 1.001, 3.0, 1.45, 0.05, key="dc_eta")
    a, b, c, d = st.columns(4)
    p["pback"] = a.slider(_t(iam.PARAM_LABELS["pback"]), 200.0, 1200.0, 550.0, 25.0, key="dc_pb")
    p["ga0"] = b.slider(_t(iam.PARAM_LABELS["ga0"]), 0.03, 0.12, 0.076, 0.002, format="%.3f", key="dc_ga0")
    p["popasym"] = c.slider(_t(iam.PARAM_LABELS["popasym"]), 8000.0, 15000.0, 11500.0, 250.0, key="dc_pop")
    p["limmiu"] = d.slider(_t(iam.PARAM_LABELS["limmiu"]), 1.0, 1.5, 1.2, 0.05, key="dc_lim")
    nf = st.select_slider(tr("Negative emissions (μ > 1) allowed from", "السماح بالانبعاثات السالبة (μ > 1) ابتداءً من"),
                          [2030, 2040, 2050, 2075, 2100, 2160], 2160, key="dc_neg")
    neg_from = None if nf == 2160 else int(nf)
    return p, neg_from


def _dice():
    mode = st.radio(tr("Mode", "النمط"), ["guided", "expert"], horizontal=True, key="dc_mode",
                    format_func=lambda m: tr("🧭 Guided", "🧭 موجّه") if m == "guided" else tr("🛠️ Expert", "🛠️ خبير"))
    p, neg_from = _dice_params(mode == "guided")
    c1, c2, c3 = st.columns([2, 1, 1])
    keys = c1.multiselect(tr("Scenarios", "السيناريوهات"), list(iam.SCENARIOS), ["opt", "bau", "tax"], key="dc_sc", format_func=lambda k: _t(iam.SCENARIOS[k]))
    price0 = c2.number_input(tr("Carbon price 2020 ($/tCO₂)", "سعر الكربون 2020 (دولار/طن CO₂)"), 0.0, 500.0, 50.0, 5.0, key="dc_p0")
    growth = c3.number_input(tr("Price growth (%/yr)", "نمو السعر (%/سنة)"), 0.0, 10.0, 3.0, 0.5, key="dc_pg") / 100
    if any(k in keys for k in ("t2", "t15")):
        st.caption(tr("Temperature-limit scenarios use an exact-penalty continuation and take about a minute. In DICE-2016R2, 1.5 °C (and usually 2 °C) "
                      "are only reachable if negative emissions start well before 2160 — set this in expert mode.",
                      "تستخدم سيناريوهات حد الحرارة طريقة الجزاء المتدرج وتستغرق نحو دقيقة. وفي DICE-2016R2 لا يمكن بلوغ 1.5 °م (وغالباً 2 °م) إلا إذا "
                      "بدأت الانبعاثات السالبة قبل 2160 بكثير — اضبط ذلك في نمط الخبير."))
    if not st.button(tr("▶️ Solve DICE", "▶️ حلّ نموذج DICE"), type="primary", key="dc_run") and "_v113_dice" not in st.session_state:
        st.caption(tr("The optimal path is solved over 189 controls with exact gradients (≈20 s the first time, then cached).",
                      "يُحل المسار الأمثل على 189 متغير تحكم بمشتقات دقيقة (نحو 20 ثانية في المرة الأولى، ثم يُحفظ)."))
        return
    if st.session_state.get("dc_run"):
        res = {}
        bar = st.progress(0.0)
        with st.spinner(tr("Solving…", "جارٍ الحل…")):
            for i, k in enumerate(keys):
                bar.progress(i / max(1, len(keys)), text=_t(iam.SCENARIOS[k]))
                res[k] = _dice_run(k, _pkey(p), float(price0), float(growth), neg_from)
        bar.empty()
        st.session_state["_v113_dice"] = (res, p)
    res, p = st.session_state["_v113_dice"]
    if not res:
        return
    comp = iam.compare(res, _lang())
    st.markdown("**" + tr("Scenario comparison (journal table)", "مقارنة السيناريوهات (جدول المجلات)") + "**")
    _table(comp, 2)
    for k, r in res.items():
        if r.info.get("target") is not None and not r.info.get("target met"):
            st.warning(tr(f"{_t(iam.SCENARIOS[k])}: the target is not reachable under the model's constraints; the closest path peaks at {r.info['max TATM']:.2f} °C. "
                          "Allow negative emissions earlier (expert mode).",
                          f"{_t(iam.SCENARIOS[k])}: لا يمكن بلوغ الهدف بقيود النموذج؛ وأقرب مسار يبلغ ذروته {r.info['max TATM']:.2f} °م. اسمح بالانبعاثات السالبة مبكراً (نمط الخبير)."))
        if not r.info.get("converged", True):
            st.warning(f"{_t(iam.SCENARIOS[k])}: {r.info.get('message')}")
    insight(vr.interpret_dice(res, _lang()))
    yr_max = 2200
    figs = [("TATM", tr("Atmospheric temperature (°C above 1900)", "حرارة الغلاف الجوي (°م فوق 1900)"), "dc_T"),
            ("E", tr("CO₂ emissions (GtCO₂/yr)", "انبعاثات CO₂ (جيجا طن/سنة)"), "dc_E"),
            ("CPRICE", tr("Carbon price ($/tCO₂, 2010$)", "سعر الكربون (دولار/طن CO₂، بأسعار 2010)"), "dc_P"),
            ("MIU", tr("Emission-control rate μ", "معدل التحكم في الانبعاثات μ"), "dc_M"),
            ("DAMFRAC", tr("Damages (share of gross output)", "الأضرار (نسبة من الناتج الإجمالي)"), "dc_D"),
            ("CPC", tr("Consumption per capita (000 $)", "الاستهلاك للفرد (ألف دولار)"), "dc_C")]
    cols = st.columns(2)
    for j, (var, lab, key) in enumerate(figs):
        fig = go.Figure()
        for i, (k, r) in enumerate(res.items()):
            d = r.paths[r.paths["Year"] <= yr_max]
            fig.add_trace(go.Scatter(x=d["Year"], y=d[var], name=_t(iam.SCENARIOS[k]), line=dict(color=PAL[i % len(PAL)], width=2.2)))
        if var == "TATM":
            for lv in (1.5, 2.0):
                fig.add_hline(y=lv, line=dict(color="#999", dash="dot", width=1))
        ch.style_academic(fig, height=320, y_title=lab, legend="bottom", rtl=is_ar())
        with cols[j % 2]:
            _chart(fig, key, f"dice_{var.lower()}")
    o = res.get("opt")
    if o is not None and o.scc is not None:
        d = o.paths.set_index("Year")
        scc = o.scc[o.scc.index <= 2100]
        fig = go.Figure([go.Bar(x=scc.index, y=scc.values, name=tr("SCC (shadow price)", "تكلفة الكربون (سعر الظل)"), marker_color=PAL[0]),
                         go.Scatter(x=d.index[d.index <= 2100], y=d["CPRICE"][d.index <= 2100], name=tr("Optimal carbon price", "سعر الكربون الأمثل"),
                                    line=dict(color=PAL[1], width=2.4))])
        ch.style_academic(fig, height=330, y_title="$/tCO₂ (2010$)", legend="bottom", rtl=is_ar())
        _chart(fig, "dc_scc", "dice_scc")
        st.caption(tr("At the optimum the carbon price equals the SCC until the backstop is reached (μ = 1): a Pigouvian tax.",
                      "عند الأمثلية يساوي سعر الكربون التكلفة الاجتماعية حتى بلوغ تقنية الإحلال (μ = 1): ضريبة بيجو."))
        with st.expander(tr("🔎 SCC by the pulse method and alternative discounting", "🔎 التكلفة الاجتماعية بطريقة النبضة وبخصم بديل"), expanded=False):
            a, b, c = st.columns(3)
            yr = a.selectbox(tr("Emission year", "سنة الانبعاث"), [2020, 2025, 2030, 2050], key="dc_py")
            rho = b.select_slider(tr("Pure time preference ρ", "التفضيل الزمني الصرف ρ"), [0.0, 0.001, 0.005, 0.01, 0.015, 0.02, 0.03], p["prstp"], key="dc_prho")
            eta = c.select_slider(tr("η", "η"), [0.0, 1.0, 1.45, 1.5, 2.0], p["elasmu"], key="dc_peta")
            sp_ = iam.scc_pulse(o.paths, o.params, yr, rho, eta)
            st.metric(tr("SCC (pulse, Ramsey discounting)", "التكلفة الاجتماعية (نبضة، خصم رامزي)"), f"${sp_['SCC']:.1f} / tCO₂")
            grid = pd.DataFrame([{"ρ": rr, "η": ee, "SCC": iam.scc_pulse(o.paths, o.params, yr, rr, ee)["SCC"]} for rr in (0.001, 0.015, 0.03) for ee in (1.0, 1.45, 2.0)])
            _table(grid.pivot(index="ρ", columns="η", values="SCC").reset_index(), 1)
    with st.expander(tr("📈 Sensitivity analysis (re-solves the optimum)", "📈 تحليل الحساسية (يعيد حل الأمثلية)"), expanded=False):
        if st.button(tr("Run sensitivity", "شغّل تحليل الحساسية"), key="dc_sens_go"):
            with st.spinner("…"):
                st.session_state["_v113_dsens"] = _dice_sens(_pkey(p))
        sens = st.session_state.get("_v113_dsens")
        if sens is not None:
            _table(sens, 3)
            base = sens.loc[(sens["Parameter"] == "t2xco2") & (sens["Value"] == p["t2xco2"]), "SCC 2020"]
            ref = float(base.iloc[0]) if len(base) else float(sens["SCC 2020"].median())
            tor = sens.groupby("Parameter")["SCC 2020"].agg(["min", "max"]).reset_index()
            fig = go.Figure([go.Bar(y=tor["Parameter"], x=tor["max"] - ref, base=ref, orientation="h", marker_color=PAL[1], name="↑"),
                             go.Bar(y=tor["Parameter"], x=tor["min"] - ref, base=ref, orientation="h", marker_color=PAL[0], name="↓")])
            fig.update_layout(barmode="overlay")
            ch.style_academic(fig, height=320, x_title="SCC 2020 ($/tCO₂)", legend="none", rtl=is_ar())
            _chart(fig, "dc_tor", "dice_tornado")
            insight(tr("The tornado chart ranks the assumptions by how much they move the 2020 SCC: discounting and the damage coefficient usually dominate.",
                       "يرتّب مخطط الإعصار الافتراضات حسب أثرها في التكلفة الاجتماعية لعام 2020: وعادةً ما يهيمن الخصم ومعامل الضرر."))
    with st.expander(tr("🎲 Monte Carlo (climate sensitivity, damages, productivity)", "🎲 مونت كارلو (حساسية المناخ والأضرار والإنتاجية)"), expanded=False):
        n = st.slider(tr("Draws", "عدد السحبات"), 10, 100, 20, 10, key="dc_mcn")
        if st.button(tr("Run Monte Carlo", "شغّل مونت كارلو"), key="dc_mc_go"):
            with st.spinner("…"):
                st.session_state["_v113_dmc"] = _dice_mc(int(n), 1)
        mc = st.session_state.get("_v113_dmc")
        if mc is not None:
            _table(mc.describe(percentiles=[0.05, 0.5, 0.95]).T.reset_index().rename(columns={"index": "Variable"}), 3)
            fig = go.Figure(go.Histogram(x=mc["SCC 2020"], marker_color=PAL[0], nbinsx=20))
            ch.style_academic(fig, height=300, x_title="SCC 2020 ($/tCO₂)", legend="none", rtl=is_ar())
            _chart(fig, "dc_mch", "dice_mc")
    sheets = {"Comparison": comp} | {f"Paths {k}"[:31]: r.paths for k, r in res.items()}
    if o is not None and o.scc is not None:
        sheets["SCC optimal"] = o.scc.reset_index().rename(columns={"index": "Year"})
    _finish("dice", "dc", sheets, "DICE-2016R2", [comp], dict(t2xco2=p["t2xco2"], a2=p["a2"], prstp=p["prstp"]), dict(prstp=p["prstp"], elasmu=p["elasmu"]))


def _rice():
    b = _rice_base()
    R = b.out["regional"]["C"].columns
    lab = (lambda r: rice.REGION_AR.get(r, r)) if is_ar() else (lambda r: r)
    c1, c2, c3 = st.columns(3)
    price = c1.number_input(tr("Carbon price 2015 ($/tCO₂)", "سعر الكربون 2015 (دولار/طن CO₂)"), 0.0, 300.0, 40.0, 5.0, key="rice_p")
    growth = c2.number_input(tr("Growth (%/yr)", "النمو (%/سنة)"), 0.0, 8.0, 3.0, 0.5, key="rice_g") / 100
    coal = c3.multiselect(tr("Coalition (empty = all regions)", "التحالف (فارغ = كل الأقاليم)"), list(R), [], key="rice_c", format_func=lab)
    do_opt = st.checkbox(tr("Also solve the cooperative optimum (≈10 s)", "احسب أيضاً الأمثل التعاوني (نحو 10 ثوانٍ)"), False, key="rice_opt")
    pol = rice.uniform_price(price, growth, coal or None)
    res = {"base": b, "price": pol}
    if do_opt:
        with st.spinner("…"):
            res["opt"] = _rice_opt()
    names = {"base": tr("Base case", "الحالة الأساسية"), "price": tr("Carbon price", "سعر الكربون"), "opt": tr("Cooperative optimum", "الأمثل التعاوني")}
    rows = []
    for k, r in res.items():
        g = r.glob
        rows.append({"Scenario": names[k], "Welfare": r.welfare, "T 2105 (°C)": g.loc[2105, "TATM"], "Peak T (°C)": g["TATM"].max(),
                     "Sea-level rise 2105 (m)": g.loc[2105, "TOTALSLR"], "Emissions 2055 (GtC)": g.loc[2055, "E"],
                     "World damages 2105 (% GDP)": 100 * (r.reg("DAMAGES").loc[2105].sum() / r.reg("YGROSS").loc[2105].sum())})
    tab = pd.DataFrame(rows)
    _table(tab, 3)
    fig = go.Figure()
    for i, (k, r) in enumerate(res.items()):
        g = r.glob[r.glob.index <= 2205]
        fig.add_trace(go.Scatter(x=g.index, y=g["TATM"], name=names[k], line=dict(color=PAL[i], width=2.3)))
    ch.style_academic(fig, height=320, y_title=tr("Temperature (°C)", "الحرارة (°م)"), legend="bottom", rtl=is_ar())
    _chart(fig, "rice_T", "rice_temperature")
    # regional damages and SCC
    s_b = rice.scc(b)
    yrs = 2105
    dmg = pd.DataFrame({"Region": [lab(r) for r in R], "Damages 2105 base (% GDP)": 100 * b.reg("DAMFRAC").loc[yrs].to_numpy() / (1 + b.reg("DAMFRAC").loc[yrs].to_numpy() ** 10),
                        "Damages 2105 with price (% GDP)": 100 * pol.reg("DAMFRAC").loc[yrs].to_numpy() / (1 + pol.reg("DAMFRAC").loc[yrs].to_numpy() ** 10),
                        "Abatement cost 2025 with price (% GDP)": 100 * (pol.reg("ABATECOST").loc[2025] / pol.reg("YGROSS").loc[2025]).to_numpy(),
                        "SCC share (base, $/tCO₂)": s_b["regional"].to_numpy()})
    st.markdown("**" + tr(f"Regional damages and social cost of carbon (world SCC 2015 = ${s_b['world']:.1f}/tCO₂, 2005$)",
                         f"الأضرار الإقليمية والتكلفة الاجتماعية للكربون (التكلفة العالمية 2015 = {s_b['world']:.1f} دولار/طن CO₂ بأسعار 2005)") + "**")
    _table(dmg, 3)
    fig = go.Figure(go.Bar(x=dmg["Region"], y=dmg["SCC share (base, $/tCO₂)"], marker_color=PAL[2]))
    ch.style_academic(fig, height=320, y_title="$/tCO₂", legend="none", rtl=is_ar())
    _chart(fig, "rice_scc", "rice_regional_scc")
    top = dmg.sort_values("Damages 2105 base (% GDP)", ascending=False).iloc[0]
    insight(tr(f"Damages are unevenly distributed: by 2105 the hardest-hit region in the base case is <b>{top.Region}</b> ({top['Damages 2105 base (% GDP)']:.1f}% of GDP). "
               f"A ${price:.0f}/tCO₂ price rising {100 * growth:.1f}% a year {'in the coalition only' if coal else 'everywhere'} brings warming in 2105 to "
               f"{pol.glob.loc[2105, 'TATM']:.2f} °C (base {b.glob.loc[2105, 'TATM']:.2f} °C). The regional SCC shows who bears the damage of one more tonne — "
               "the basis of burden-sharing debates.",
               f"الأضرار موزعة بشكل غير متكافئ: بحلول 2105 يكون الإقليم الأشد تضرراً في الحالة الأساسية <b>{top.Region}</b> ({top['Damages 2105 base (% GDP)']:.1f}% من الناتج). "
               f"ويؤدي سعر {price:.0f} دولاراً للطن يرتفع {100 * growth:.1f}% سنوياً {'في دول التحالف فقط' if coal else 'في كل الأقاليم'} إلى احترار قدره "
               f"{pol.glob.loc[2105, 'TATM']:.2f} °م عام 2105 (مقابل {b.glob.loc[2105, 'TATM']:.2f} °م في الأساس). وتوضح التكلفة الإقليمية من يتحمل ضرر الطن الإضافي — "
               "وهي أساس نقاشات تقاسم الأعباء."))
    _finish("rice", "rc", {"Scenarios": tab, "Regional": dmg, "Global base": b.glob.reset_index(), "Global price": pol.glob.reset_index()},
            "RICE-2010", [tab, dmg])


def _page():
    c1, c2, c3 = st.columns(3)
    yr = c1.selectbox(tr("SCC emission year", "سنة الانبعاث للتكلفة"), [2010, 2020, 2030, 2040, 2050], 1, key="pg_y")
    eta = c2.slider(tr("η (utility convexity)", "η (تحدب المنفعة)"), 0.5, 2.0, 1.1666666667, 0.05, key="pg_eta")
    ptp = c3.slider(tr("Pure time preference (%/yr)", "التفضيل الزمني الصرف (%/سنة)"), 0.1, 3.0, 1.0333333333, 0.05, key="pg_ptp")
    c1, c2 = st.columns(2)
    tcr = c1.slider(tr("Transient climate response (°C)", "استجابة المناخ العابرة (°م)"), 1.0, 2.8, 1.7, 0.05, key="pg_tcr")
    eq = c2.checkbox(tr("Equity weighting", "ترجيح المساواة"), True, key="pg_eq")
    prm = {"emuc": eta, "ptp": ptp, "tcr": tcr, "equity": 1.0 if eq else 0.0}
    A = pg.run(policy="policy-a", params=prm)
    B = pg.run(policy="policy-b", params=prm)
    sa = pg.scc(yr, "policy-a", prm)
    sb = pg.scc(yr, "policy-b", prm)
    m1, m2, m3 = st.columns(3)
    m1.metric(tr(f"SCC {yr} — policy A", f"تكلفة الكربون {yr} — السياسة أ"), f"${sa['SCC']:.1f}/tCO₂")
    m2.metric(tr(f"SCC {yr} — policy B", f"تكلفة الكربون {yr} — السياسة ب"), f"${sb['SCC']:.1f}/tCO₂")
    m3.metric(tr("Net benefit of policy B ($ trillion, discounted)", "صافي منفعة السياسة ب (تريليون دولار، مخصوم)"), f"{(A.te - B.te) / 1e6:,.1f}")
    yrs = pg.YEARS.astype(int)
    tab = pd.DataFrame({"Year": yrs, "T policy A (°C)": A.out["rt_g"], "T policy B (°C)": B.out["rt_g"], "Sea level A (m)": A.out["s"],
                        "Sea level B (m)": B.out["s"], "CO₂ A (ppm)": A.out["c_co2"] / 1000, "CO₂ B (ppm)": B.out["c_co2"] / 1000})
    _table(tab, 3)
    fig = go.Figure([go.Scatter(x=yrs, y=A.out["rt_g"], name=_t(pg.POLICIES["policy-a"]), line=dict(color=PAL[1], width=2.4)),
                     go.Scatter(x=yrs, y=B.out["rt_g"], name=_t(pg.POLICIES["policy-b"]), line=dict(color=PAL[0], width=2.4))])
    ch.style_academic(fig, height=320, y_title=tr("Global temperature (°C)", "الحرارة العالمية (°م)"), legend="bottom", rtl=is_ar())
    _chart(fig, "pg_T", "page_temperature")
    # impacts by type (undiscounted, policy A, 2100)
    i = 7
    pop = A.out["pop"][i]
    kinds = {"Economic": A.out["market_pc"][i], "Non-economic": A.out["nonmarket_pc"][i], "Sea level": A.out["slr_pc"][i],
             "Discontinuity": A.out["dis_pc"][i], "Adaptation costs": A.out["act_pc"][i], "Abatement costs": A.out["tct_pc"][i]}
    labs = {"Economic": tr("Economic", "اقتصادية"), "Non-economic": tr("Non-economic", "غير اقتصادية"), "Sea level": tr("Sea level", "مستوى البحر"),
            "Discontinuity": tr("Discontinuity", "انقطاع واسع"), "Adaptation costs": tr("Adaptation costs", "تكاليف التكيف"), "Abatement costs": tr("Abatement costs", "تكاليف الخفض")}
    regs = [_t(pg.REGION_LABELS[r]) for r in pg.REGIONS]
    fig = go.Figure([go.Bar(x=regs, y=100 * v * pop / A.out["gdp"][i], name=labs[k], marker_color=PAL[j % len(PAL)]) for j, (k, v) in enumerate(kinds.items())])
    fig.update_layout(barmode="stack")
    ch.style_academic(fig, height=360, y_title=tr("% of GDP in 2100 (policy A)", "% من الناتج عام 2100 (السياسة أ)"), legend="bottom", rtl=is_ar())
    _chart(fig, "pg_imp", "page_impacts")
    reg_scc = pd.DataFrame({"Region": regs, "SCC contribution ($/tCO₂)": sa["by region"].to_numpy()})
    insight(tr(f"PAGE09 gives an SCC of ${sa['SCC']:.0f}/tCO₂ for {yr} emissions under business as usual. With equity weighting, damages in poorer regions "
               f"count more: Africa & the Middle East and India & South-East Asia contribute {100 * (sa['by region']['Africa'] + sa['by region']['SEAsia']) / sa['SCC']:.0f}% of it. "
               "PAGE's mean SCC is pulled up by the discontinuity risk and the right-skewed climate response — the Monte Carlo below shows the full distribution.",
               f"يعطي PAGE09 تكلفة اجتماعية قدرها {sa['SCC']:.0f} دولاراً للطن لانبعاثات {yr} في سيناريو استمرار الوضع الراهن. ومع ترجيح المساواة تُحتسب الأضرار في "
               f"الأقاليم الأفقر بوزن أكبر: إذ تسهم أفريقيا والشرق الأوسط والهند وجنوب شرق آسيا بنحو {100 * (sa['by region']['Africa'] + sa['by region']['SEAsia']) / sa['SCC']:.0f}% منها. "
               "ويرتفع متوسط التكلفة في PAGE بسبب خطر الانقطاع الواسع والتوزيع الملتوي لاستجابة المناخ — ومحاكاة مونت كارلو أدناه تعرض التوزيع كاملاً."))
    _table(reg_scc, 2)
    with st.expander(tr("🎲 Monte Carlo over PAGE09's triangular distributions", "🎲 مونت كارلو على التوزيعات المثلثية لنموذج PAGE09"), expanded=False):
        n = st.slider(tr("Draws", "عدد السحبات"), 100, 5000, 500, 100, key="pg_n")
        pol = st.radio(tr("Policy", "السياسة"), list(pg.POLICIES), horizontal=True, key="pg_mcp", format_func=lambda k: _t(pg.POLICIES[k]))
        if st.button(tr("Run Monte Carlo", "شغّل مونت كارلو"), key="pg_mc_go"):
            bar = st.progress(0.0)
            st.session_state["_v113_pmc"] = pg.monte_carlo(int(n), pol, yr, progress=lambda f, m: bar.progress(min(f, 1.0), text=m))
            bar.empty()
        mc = st.session_state.get("_v113_pmc")
        if mc is not None:
            q = mc["SCC"].quantile([0.05, 0.25, 0.5, 0.75, 0.95])
            st.markdown(tr(f"SCC: mean **${mc['SCC'].mean():.0f}**, median **${q[0.5]:.0f}**, 90% range **${q[0.05]:.0f}–{q[0.95]:.0f}**/tCO₂.",
                           f"التكلفة: المتوسط **{mc['SCC'].mean():.0f}** والوسيط **{q[0.5]:.0f}** ومدى 90% **{q[0.05]:.0f}–{q[0.95]:.0f}** دولاراً للطن."))
            fig = go.Figure(go.Histogram(x=mc["SCC"].clip(upper=mc["SCC"].quantile(0.99)), nbinsx=40, marker_color=PAL[0]))
            ch.style_academic(fig, height=300, x_title="SCC ($/tCO₂)", legend="none", rtl=is_ar())
            _chart(fig, "pg_mch", "page_mc")
            cor = mc.drop(columns=["SCC"]).corrwith(mc["SCC"], method="spearman").sort_values()
            fig = go.Figure(go.Bar(x=cor.values, y=cor.index, orientation="h", marker_color=PAL[1]))
            ch.style_academic(fig, height=300, x_title=tr("Rank correlation with SCC", "الارتباط الرتبي مع التكلفة"), legend="none", rtl=is_ar())
            _chart(fig, "pg_mcc", "page_mc_drivers")
    _finish("page", "pg", {"Paths": tab, "Regional SCC": reg_scc, "SCC by period": sa["by period"].reset_index()}, "PAGE09", [tab, reg_scc])


def _compare():
    if not st.session_state.get("_v113_cmp") and not st.button(tr("▶️ Compute the SCC in all three models", "▶️ احسب تكلفة الكربون في النماذج الثلاثة"),
                                                               type="primary", key="cmp_go"):
        st.caption(tr("Solves DICE (≈20 s the first time), runs RICE and PAGE, and puts their SCC side by side.",
                      "يحل DICE (نحو 20 ثانية في المرة الأولى) ويشغّل RICE وPAGE ويضع تكلفة الكربون فيها جنباً إلى جنب."))
        return
    st.session_state["_v113_cmp"] = True
    o = _dice_default()
    b = _rice_base()
    rows = [{"Model": "DICE-2016R2 (optimal)", "Emission year": 2020, "SCC ($/tCO₂)": o.scc.get(2020), "Price base": "2010 US$",
             "Discounting": "ρ = 1.5%, η = 1.45 (Ramsey)"},
            {"Model": "DICE-2016R2 (pulse, ρ = 3%, η = 0)", "Emission year": 2020, "SCC ($/tCO₂)": iam.scc_pulse(o.paths, o.params, 2020, 0.03, 0.0)["SCC"],
             "Price base": "2010 US$", "Discounting": tr("constant 3%", "ثابت 3%")},
            {"Model": "RICE-2010 (base)", "Emission year": 2015, "SCC ($/tCO₂)": rice.scc(b)["world"], "Price base": "2005 US$", "Discounting": "ρ = 1.5%, η = 1.5"},
            {"Model": "PAGE09 (policy A)", "Emission year": 2020, "SCC ($/tCO₂)": pg.scc(2020)["SCC"], "Price base": "2005 US$",
             "Discounting": tr("ρ = 1.03%, η = 1.17, equity-weighted", "ρ = 1.03% وη = 1.17 مع ترجيح المساواة")},
            {"Model": "PAGE09 (ρ = 3%, η = 0, no equity weights)", "Emission year": 2020, "SCC ($/tCO₂)": pg.scc(2020, params={"emuc": 0.0, "ptp": 3.0, "equity": 0.0})["SCC"],
             "Price base": "2005 US$", "Discounting": tr("constant 3%", "ثابت 3%")}]
    tab = pd.DataFrame(rows)
    _table(tab, 1)
    fig = go.Figure(go.Bar(x=tab["Model"], y=tab["SCC ($/tCO₂)"], marker_color=[PAL[0], PAL[0], PAL[2], PAL[1], PAL[1]]))
    ch.style_academic(fig, height=340, y_title="$/tCO₂", legend="none", rtl=is_ar())
    _chart(fig, "cmp_scc", "scc_comparison")
    insight(tr("The models differ less in their climate science than in their damage functions and discounting: PAGE's equity weighting and "
               "discontinuity risk raise its SCC, while DICE's quadratic damages keep it lower. Report the SCC with its discounting assumptions "
               "and, ideally, a range across models (as the US Interagency Working Group does).",
               "لا تختلف النماذج كثيراً في علم المناخ بقدر اختلافها في دوال الضرر والخصم: فترجيح المساواة وخطر الانقطاع يرفعان التكلفة في PAGE، بينما "
               "تُبقيها الأضرار التربيعية في DICE أقل. اعرض التكلفة الاجتماعية مع افتراضات الخصم، ويُفضّل عرض مدى عبر النماذج (كما يفعل فريق العمل "
               "الحكومي الأمريكي)."))
    excel_download({"SCC comparison": tab}, "scc_comparison.xlsx", key="cmp_xl")
