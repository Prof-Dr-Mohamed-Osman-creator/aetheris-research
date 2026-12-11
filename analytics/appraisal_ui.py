# ==========================================
# Aetheris Research - Project Appraisal & Finance (UI) — v2.1, Catalogue §6
# ==========================================
"""The appraisal wing. It needs no uploaded dataset: a cash flow is typed, not loaded."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analytics import appraisal as apr
from analytics import appraisal_report as aprr
from analytics import charts as ch
from analytics.doe_ui import PAL, _chart, _lang, _table
from analytics import reg_report as rp
from core.utils import excel_download, guard, insight, is_ar, tr


def _flat(t):
    out = pd.DataFrame(t).copy()
    if not isinstance(out.index, pd.RangeIndex):
        out = out.reset_index()
    for c in out.columns:
        if out[c].map(lambda v: isinstance(v, (list, tuple, np.ndarray, dict))).any():
            out[c] = out[c].map(lambda v: ", ".join(map(str, np.ravel(v)))
                                if isinstance(v, (list, tuple, np.ndarray)) else str(v))
    for c in out.select_dtypes("number").columns:
        out[c] = out[c].astype(float).round(6)
    return out


def _teach(heading: str, body: str):
    st.info(f"**{heading}**\n\n{body}")


def _notes(items):
    for n in items:
        st.info(n)
    return " ".join(items)


def _methodology(topic, **kw):
    kw.pop("tag", "")
    meth, refs = aprr.methodology(topic, _lang(), **kw)
    with st.expander(tr("📝 Methodology paragraph & references", "📝 فقرة المنهجية والمراجع")):
        st.markdown(meth)
        st.markdown("**" + tr("References", "المراجع") + "**")
        for r in refs:
            st.markdown(f"- {r}")
    return meth, refs


def _codes(topic, key):
    with st.expander(tr("💻 Reproduction code", "💻 كود إعادة الإنتاج")):
        bank = aprr.code(topic)
        tabs = st.tabs(list(bank))
        for tab, (lang, src) in zip(tabs, bank.items()):
            with tab:
                st.code(src, language={"Python": "python", "R": "r",
                                       "Stata": "stata"}.get(lang, "text"))


def _exports(sheets: dict, fname: str, key: str, meth: str, refs: list, interp: str,
             title: str):
    c1, c2 = st.columns(2)
    with c1:
        excel_download({k: _flat(v) for k, v in sheets.items()}, f"{fname}.xlsx",
                       key=f"{key}_xl")
    with c2:
        sec = [("h", tr("Methodology", "المنهجية")), ("p", meth)]
        for nm, t in sheets.items():
            sec += [("h", nm), ("table", _flat(t))]
        sec += [("h", tr("Interpretation", "التفسير")),
                ("bullets", [x.strip() for x in interp.split(". ") if x.strip()]),
                ("h", tr("References", "المراجع")), ("bullets", list(refs))]
        st.download_button(tr("⬇️ Word report", "⬇️ تقرير Word"),
                           rp.to_docx(sec, title, is_ar()), f"{fname}.docx", key=f"{key}_doc")


# ==========================================================
# the demonstration cash flow: an orchard, which is the shape that breaks the measures
# ==========================================================
def _demo_flow(years: int = 12) -> pd.DataFrame:
    """An orchard: heavy establishment, a barren period, then yield — and a replanting outlay.

    Chosen because it is the shape an agricultural appraisal actually meets and because it is
    exactly the shape that gives the internal rate of return trouble: the later outlay puts a
    second sign change into the stream, which is the condition for multiple rates of return.
    """
    n = int(years)
    b = np.zeros(n)
    c = np.zeros(n)
    c[0] = 42_000.0                                        # land preparation and planting
    c[1] = 12_000.0
    for t in range(2, n):
        c[t] = 7_500.0                                     # upkeep, labour, inputs
    for t in range(3, n):
        b[t] = min(9_000.0 + 5_500.0 * (t - 3), 34_000.0)   # yield building to a plateau
    mid = n // 2 + 1
    c[mid] += 26_000.0                                     # mid-life replanting: the second sign change
    return pd.DataFrame({"year": np.arange(n), "benefits": b, "costs": c,
                         "investment": np.where(np.arange(n) == 0, 42_000.0,
                                                np.where(np.arange(n) == mid, 26_000.0, 0.0))})


def _flow_editor(key: str, years: int = 12):
    st.caption(tr("Edit the cash flow directly. The default is an orchard — heavy "
                  "establishment, a barren period, then yield, with a mid-life replanting "
                  "outlay that puts a second sign change into the stream.",
                  "حرّر التدفّق النقدي مباشرةً. والافتراضي بستان — تأسيسٌ ثقيل، ثم فترةٌ بلا "
                  "إنتاج، ثم عائد، مع إنفاق إعادة غرسٍ في منتصف العمر يُدخل تغيُّراً ثانياً في "
                  "الإشارة."))
    if f"{key}_df" not in st.session_state:
        st.session_state[f"{key}_df"] = _demo_flow(years)
    df = st.data_editor(st.session_state[f"{key}_df"], num_rows="dynamic", key=f"{key}_ed",
                        use_container_width=True, height=300)
    df = pd.DataFrame(df).dropna(how="all")
    for c in ("benefits", "costs", "investment"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
    return df.reset_index(drop=True)


def _rate_picker(key: str, default: float = 10.0):
    c1, c2 = st.columns(2)
    r = c1.slider(tr("Discount rate %", "معدّل الخصم %"), 0.0, 40.0, float(default), 0.5,
                  key=f"{key}_r") / 100.0
    timing = c2.radio(tr("Flows fall at", "التدفّقات تقع في"), ["end", "mid"],
                      horizontal=True, key=f"{key}_t", format_func=lambda s: {
                          "end": tr("end of period", "نهاية الفترة"),
                          "mid": tr("mid-period", "منتصف الفترة")}[s])
    return r, timing


# ==========================================================
# the wing
# ==========================================================
def render_appraisal():
    st.caption("💡 " + tr(
        "Whether a project is worth doing — and what the usual answer leaves out. Every "
        "measure here rests on a convention that is defensible and rarely stated, so each one "
        "is shown with the convention attached and checked against a second route.",
        "هل المشروع يستحقّ التنفيذ — وما يُغفله الجواب المعتاد. كل مقياسٍ هنا يقوم على اصطلاحٍ "
        "مُدافَعٍ عنه ونادراً ما يُذكَر، فيُعرَض كلٌّ منها باصطلاحه ومُتحقَّقاً منه بطريقٍ ثانٍ."))
    guided = st.toggle(tr("🎓 Guided mode", "🎓 الوضع المُرشِد"), value=True, key="ap_mode")
    tabs = st.tabs([tr("💰 The measures", "💰 المقاييس"),
                    tr("⚖️ Ratios & payback", "⚖️ النسب والاسترداد"),
                    tr("🏁 Ranking projects", "🏁 ترتيب المشروعات"),
                    tr("🎲 Risk", "🎲 المخاطر"),
                    tr("🌍 Economic prices", "🌍 الأسعار الاقتصادية"),
                    tr("🏦 Loans", "🏦 القروض")])
    for tab, fn in zip(tabs, (_tab_measures, _tab_ratio, _tab_rank, _tab_risk,
                              _tab_economic, _tab_loan)):
        with tab:
            with guard():
                fn(guided)


# ---------------------------------------------------------------- the measures
def _tab_measures(guided):
    if guided:
        _teach(tr("The rate of return is a polynomial root, and polynomials have several",
                  "معدّل العائد جذرُ كثيرة حدود، ولكثيرات الحدود جذورٌ عديدة"),
               tr("Net present value of a cash flow at rate r is a polynomial in 1/(1+r). Its "
                  "roots are the rates of return — plural, because a polynomial of degree n has "
                  "n of them. A spreadsheet's IRR function returns the first one its search "
                  "finds and reports it as *the* rate of return, with no indication that there "
                  "might be others.\n\nFor a simple invest-then-earn project there is only one "
                  "and this never matters. For any project with a later outlay — replanting, a "
                  "mid-life overhaul, decommissioning — there can be two or more, and which one "
                  "a spreadsheet shows you depends on its starting guess. This page solves the "
                  "polynomial in full, refines every root by bisection as an independent check, "
                  "and when there is more than one says plainly that the measure does not apply.",
                  "صافي القيمة الحالية لتدفّقٍ عند معدّل r هو كثيرة حدودٍ في 1/(1+r). وجذورها "
                  "هي معدّلات العائد — بالجمع، لأن كثيرة حدودٍ من الدرجة n لها n جذراً. ودالّة "
                  "IRR في جدول الحسابات تُعيد أول جذرٍ يجده بحثها وتُسمّيه «معدّل العائد» دون "
                  "أيّ إشارةٍ إلى احتمال وجود غيره.\n\nوفي مشروعٍ بسيطٍ (استثمارٌ ثم عائد) "
                  "يوجد جذرٌ واحدٌ ولا يُهمّ هذا أبداً. أما أيّ مشروعٍ فيه إنفاقٌ لاحق — إعادة "
                  "غرس، أو تجديدٌ في منتصف العمر، أو إزالةٌ في النهاية — فقد يكون له جذران أو "
                  "أكثر، وأيّها يُظهره الجدول يعتمد على نقطة بدايته. وهذه الصفحة تحلّ كثيرة "
                  "الحدود كاملةً، وتُحسّن كل جذرٍ بالتنصيف كفحصٍ مستقل، وتقول صريحاً عند وجود "
                  "أكثر من جذرٍ إن المقياس لا ينطبق."))
    df = _flow_editor("ap_m")
    if df.empty or "benefits" not in df.columns or "costs" not in df.columns:
        st.warning(tr("The cash flow needs benefits and costs columns.",
                      "يحتاج التدفّق إلى عمودَي المنافع والتكاليف."))
        return
    rate, timing = _rate_picker("ap_m")
    net = (df["benefits"] - df["costs"]).to_numpy(float)
    c1, c2 = st.columns(2)
    fin = c1.slider(tr("Finance rate % (modified return)", "معدّل التمويل % (العائد المُعدَّل)"),
                    0.0, 30.0, 10.0, 0.5, key="ap_m_fin") / 100.0
    rei = c2.slider(tr("Reinvestment rate %", "معدّل إعادة الاستثمار %"), 0.0, 30.0, 8.0, 0.5,
                    key="ap_m_rei") / 100.0
    v = apr.npv(net, rate, timing)
    rr = apr.irr(net, timing)
    mr = apr.mirr(net, fin, rei, timing)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(tr("Net present value", "صافي القيمة الحالية"), f"{v:,.0f}",
              delta=tr("worth doing", "يستحقّ") if v > 0 else tr("not worth doing", "لا يستحقّ"),
              delta_color="normal" if v > 0 else "inverse")
    m2.metric(tr("Rates of return found", "معدّلات العائد الموجودة"),
              f"{len(rr['rates'])}",
              delta=tr("sign changes: ", "تغيُّرات الإشارة: ") + str(rr["sign changes"]),
              delta_color="off")
    m3.metric(tr("Internal rate of return", "معدّل العائد الداخلي"),
              f"{rr['rates'][0]:.2%}" if len(rr["rates"]) == 1 else
              (tr("ambiguous", "ملتبس") if len(rr["rates"]) > 1 else tr("none", "لا يوجد")),
              delta=tr("not a property of this project", "ليس خاصّيةً لهذا المشروع")
              if len(rr["rates"]) != 1 else None,
              delta_color="inverse" if len(rr["rates"]) != 1 else "off")
    m4.metric(tr("Modified rate of return", "معدّل العائد المُعدَّل"),
              f"{mr['mirr']:.2%}" if np.isfinite(mr["mirr"]) else "—",
              delta=tr("unique by construction", "وحيدٌ بحكم البناء"), delta_color="off")
    _npv_curve_chart(net, rate, rr, timing)
    _table(_flat(pd.DataFrame({"year": df.get("year", np.arange(len(net))), "net flow": net,
                               "discount factor": apr.discount_factors(len(net), rate, timing),
                               "present value": net * apr.discount_factors(len(net), rate,
                                                                           timing)})))
    if rr["rates"]:
        _table(_flat(pd.DataFrame({"rate of return": rr["rates"],
                                   "NPV at that rate": rr["residuals"]})))
    note = _notes(list(rr["note"]) + list(mr["note"]))
    insight(note)
    meth, refs = _methodology("measures", rate=rate, periods=len(net), npv=v,
                              rates=len(rr["rates"]),
                              irr=rr["rates"][0] if rr["rates"] else float("nan"),
                              mirr=mr["mirr"], timing=timing, changes=rr["sign changes"])
    _codes("measures", "ap_m")
    _exports({tr("cash flow", "التدفّق"): df,
              tr("rates of return", "معدّلات العائد"):
                  pd.DataFrame({"rate": rr["rates"], "residual": rr["residuals"]})},
             "appraisal_measures", "ap_m", meth, refs, note,
             tr("The appraisal measures", "مقاييس التقييم"))


def _npv_curve_chart(net, rate, rr, timing):
    curve = apr.npv_curve(net, -0.5, 1.5, 400, timing)
    fig = go.Figure()
    fig.add_scatter(x=curve["discount rate"], y=curve["NPV"], mode="lines",
                    line=dict(width=2.6, color=PAL[0]), name="NPV")
    fig.add_hline(y=0, line_color="black", line_width=1)
    fig.add_vline(x=float(rate), line_dash="dot", line_color=PAL[3],
                  annotation_text=tr("your rate", "معدّلك"))
    for r0 in rr["rates"]:
        fig.add_scatter(x=[r0], y=[0.0], mode="markers",
                        marker=dict(size=13, symbol="x", color="red", line=dict(width=2)),
                        name=f"IRR {r0:.2%}")
    ch.style_academic(fig, tr("Net present value against the discount rate — every crossing of "
                              "zero is a rate of return",
                              "صافي القيمة الحالية أمام معدّل الخصم — وكل عبورٍ للصفر معدّل عائد"),
                      x_title=tr("discount rate", "معدّل الخصم"),
                      y_title=tr("net present value", "صافي القيمة الحالية"), rtl=is_ar())
    _chart(fig, "ap_m_fig", "npv_curve")


# ---------------------------------------------------------------- ratios and payback
def _tab_ratio(guided):
    if guided:
        _teach(tr("A ratio can be moved without changing the project",
                  "النسبة تتحرّك دون أن يتغيّر المشروع"),
               tr("The benefit-cost ratio depends on whether a cost sits in the denominator or "
                  "is netted against benefits in the numerator. Both conventions are in the "
                  "textbooks, they give different numbers, and they can rank two projects in "
                  "opposite orders. Net present value is identical under both — which is the "
                  "strongest practical argument for deciding on it.\n\nWorse: reclassify one "
                  "item and the ratio moves. A maintenance saving counted as a benefit raises "
                  "the numerator; counted as a cost reduction it lowers the denominator. Two "
                  "ratios, one unchanged project.\n\nPayback has a different defect that "
                  "discounting does not touch: it discards everything after the cutoff. A "
                  "project that pays back on its last day and then runs profitably for twenty "
                  "years scores the same as one that stops there.",
                  "نسبة المنافع إلى التكاليف تعتمد على ما إذا كانت التكلفة في المقام أو مخصومةً "
                  "من المنافع في البسط. والاصطلاحان في الكتب، ويُعطيان رقمين مختلفين، وقد "
                  "يُرتّبان مشروعين ترتيبين متعاكسين. وصافي القيمة الحالية واحدٌ في الحالتين — "
                  "وهذه أقوى حجّةٍ عملية لبناء القرار عليه.\n\nوالأسوأ: أعد تصنيف بندٍ واحدٍ "
                  "فتتحرّك النسبة. فوفرُ صيانةٍ يُحسَب منفعةً يرفع البسط، ويُحسَب خفضَ تكلفةٍ "
                  "يُنزل المقام. نسبتان لمشروعٍ واحدٍ لم يتغيّر.\n\nولفترة الاسترداد عيبٌ آخر "
                  "لا يمسّه الخصم: تتجاهل كل ما يأتي بعد نقطة القطع. فمشروعٌ يسترد في يومه "
                  "الأخير ثم يعمل بربحٍ عشرين سنةً يُسجّل ما يُسجّله مشروعٌ يتوقّف عندها."))
    df = _flow_editor("ap_b")
    if df.empty:
        return
    rate, timing = _rate_picker("ap_b")
    b = df["benefits"].to_numpy(float)
    c = df["costs"].to_numpy(float)
    inv = df["investment"].to_numpy(float) if "investment" in df.columns else None
    r = apr.benefit_cost(b, c, rate, timing, investment=inv)
    p = apr.payback(b - c, rate, timing)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(tr("Gross ratio", "النسبة الإجمالية"), f"{r['gross ratio']:.4f}")
    m2.metric(tr("Net ratio", "النسبة الصافية"),
              f"{r['net ratio']:.4f}" if "net ratio" in r else "—",
              delta=f"{r['net ratio'] - r['gross ratio']:+.4f}" if "net ratio" in r else None,
              delta_color="off")
    m3.metric(tr("Net present value", "صافي القيمة الحالية"), f"{r['npv']:,.0f}",
              delta=tr("identical under both conventions", "واحدٌ في الاصطلاحين"),
              delta_color="off")
    m4.metric(tr("Discounted payback", "الاسترداد المخصوم"),
              f"{p['discounted payback']:.2f}" if np.isfinite(p.get("discounted payback",
                                                                    np.nan)) else "—",
              delta=f"{p['payback']:.2f} " + tr("undiscounted", "غير مخصوم")
              if np.isfinite(p.get("payback", np.nan)) else None, delta_color="off")
    _payback_chart(b - c, rate, timing)
    _table(_flat(pd.DataFrame([
        {tr("item", "البند"): tr("PV of benefits", "القيمة الحالية للمنافع"),
         tr("value", "القيمة"): r["pv benefits"]},
        {tr("item", "البند"): tr("PV of costs", "القيمة الحالية للتكاليف"),
         tr("value", "القيمة"): r["pv costs"]},
        {tr("item", "البند"): tr("PV of investment", "القيمة الحالية للاستثمار"),
         tr("value", "القيمة"): r.get("pv investment", np.nan)},
        {tr("item", "البند"): tr("PV of operating costs", "القيمة الحالية لتكاليف التشغيل"),
         tr("value", "القيمة"): r.get("pv operating costs", np.nan)}])))
    note = _notes(list(r["note"]) + list(p["note"]))
    insight(note)
    meth, refs = _methodology("ratio", gross=r["gross ratio"],
                              net=r.get("net ratio", float("nan")), npv=r["npv"], rate=rate,
                              payback=p.get("payback", float("nan")),
                              dpayback=p.get("discounted payback", float("nan")))
    _codes("ratio", "ap_b")
    _exports({tr("cash flow", "التدفّق"): df}, "appraisal_ratios", "ap_b", meth, refs, note,
             tr("Ratios and payback", "النسب والاسترداد"))


def _payback_chart(net, rate, timing):
    d0 = apr.discount_factors(len(net), 0.0, timing)
    d1 = apr.discount_factors(len(net), rate, timing)
    x = np.arange(len(net))
    fig = go.Figure()
    fig.add_scatter(x=x, y=np.cumsum(net * d0), mode="lines+markers",
                    line=dict(width=2.2, color=PAL[2]), name=tr("undiscounted", "غير مخصوم"))
    fig.add_scatter(x=x, y=np.cumsum(net * d1), mode="lines+markers",
                    line=dict(width=2.6, color=PAL[0]), name=tr("discounted", "مخصوم"))
    fig.add_hline(y=0, line_color="black", line_width=1)
    ch.style_academic(fig, tr("Cumulative flow — payback is where it crosses zero, and "
                              "everything after that is ignored by the measure",
                              "التدفّق التراكمي — والاسترداد حيث يعبر الصفر، وكل ما بعده "
                              "يتجاهله المقياس"),
                      x_title=tr("period", "الفترة"),
                      y_title=tr("cumulative present value", "القيمة الحالية التراكمية"),
                      rtl=is_ar())
    _chart(fig, "ap_b_fig", "payback")


# ---------------------------------------------------------------- ranking
_RANK_DEMO = pd.DataFrame({
    "project": ["orchard (large, slow)", "greenhouse (small, fast)", "pump rehabilitation",
                "storage shed"],
    "year 0": [-42000.0, -6000.0, -15000.0, -9000.0],
    "year 1": [-12000.0, 4200.0, 5200.0, 2600.0],
    "year 2": [1500.0, 4200.0, 5200.0, 2600.0],
    "year 3": [9000.0, 4200.0, 5200.0, 2600.0],
    "year 4": [16500.0, 0.0, 5200.0, 2600.0],
    "year 5": [24000.0, 0.0, 5200.0, 2600.0],
})


def _tab_rank(guided):
    if guided:
        _teach(tr("A percentage cannot see scale",
                  "النسبة المئوية لا ترى الحجم"),
               tr("Rank projects by net present value and by rate of return and the two orders "
                  "often differ. That is not a rounding artefact: a rate of return is a "
                  "percentage, so a 60% return on a hundred beats a 20% return on ten thousand "
                  "on that measure and loses on every other. It is also blind to the shape of "
                  "the stream, so two projects of the same size can swap places whenever their "
                  "timing differs.\n\nWhen the rankings disagree, net present value answers the "
                  "question a decision actually asks — how much better off does this leave "
                  "me — and the rate of return does not. The one exception is genuine capital "
                  "rationing, where the right measure is value per unit of the scarce resource.",
                  "رتِّب المشروعات بصافي القيمة الحالية وبمعدّل العائد فيختلف الترتيبان كثيراً. "
                  "وهذا ليس أثر تقريب: فمعدّل العائد نسبةٌ مئوية، فعائد 60% على مئةٍ يتفوّق على "
                  "عائد 20% على عشرة آلافٍ بذلك المقياس ويخسر بكل مقياسٍ آخر. وهو أعمى أيضاً "
                  "عن شكل التدفّق، فمشروعان بالحجم نفسه قد يتبادلان المواقع بمجرّد اختلاف "
                  "التوقيت.\n\nوحين يتعارض الترتيبان، يُجيب صافي القيمة الحالية السؤال الذي "
                  "يطرحه القرار فعلاً — كم يجعلني هذا أفضل حالاً — ولا يُجيبه معدّل العائد. "
                  "والاستثناء الوحيد تقنين رأس المال الحقيقي، وفيه المقياس الصحيح هو القيمة "
                  "لكل وحدةٍ من المورد النادر."))
    st.caption(tr("Each row is a project and each column a period. Edit freely.",
                  "كل صفٍّ مشروع وكل عمودٍ فترة. حرّر بحرّية."))
    if "ap_k_df" not in st.session_state:
        st.session_state["ap_k_df"] = _RANK_DEMO.copy()
    ed = st.data_editor(st.session_state["ap_k_df"], num_rows="dynamic", key="ap_k_ed",
                        use_container_width=True)
    ed = pd.DataFrame(ed).dropna(how="all")
    if ed.empty or "project" not in ed.columns:
        st.warning(tr("Give at least one project with a name.",
                      "أدخل مشروعاً واحداً على الأقل باسمه."))
        return
    rate, timing = _rate_picker("ap_k")
    use_budget = st.toggle(tr("Capital is rationed", "رأس المال مُقنَّن"), value=False,
                           key="ap_k_use")
    budget = None
    if use_budget:
        budget = st.number_input(tr("Budget (present value of outlays)",
                                    "السقف (القيمة الحالية للإنفاق)"),
                                 1000.0, 1e9, 30000.0, 1000.0, key="ap_k_bud")
    cols = [c for c in ed.columns if c != "project"]
    projects = {}
    for _, row in ed.iterrows():
        f = pd.to_numeric(row[cols], errors="coerce").fillna(0.0).to_numpy(float)
        if np.any(np.abs(f) > 0):
            projects[str(row["project"])] = f
    if not projects:
        st.warning(tr("Every project has an all-zero cash flow.",
                      "كل المشروعات تدفّقاتها أصفار."))
        return
    r = apr.rank(projects, rate, budget, timing)
    t = r["table"]
    both = t.dropna(subset=["IRR"])
    conflict = bool(len(both) >= 2 and (both["rank by NPV"].to_numpy()
                                        != both["rank by IRR"].to_numpy()).any())
    m1, m2, m3 = st.columns(3)
    m1.metric(tr("Best by net present value", "الأفضل بصافي القيمة الحالية"),
              str(t.loc[t["NPV"].idxmax(), "project"]))
    m2.metric(tr("Best by rate of return", "الأفضل بمعدّل العائد"),
              str(both.loc[both["IRR"].idxmax(), "project"]) if len(both) else "—")
    m3.metric(tr("The measures", "المقياسان"),
              tr("disagree", "يتعارضان") if conflict else tr("agree", "يتّفقان"),
              delta=tr("rank on value", "رتّب بالقيمة") if conflict else None,
              delta_color="inverse" if conflict else "off")
    _rank_chart(t)
    _table(_flat(t))
    note = _notes(r["note"])
    insight(note)
    meth, refs = _methodology(
        "rank", projects=len(projects), conflict=conflict,
        best_npv=str(t.loc[t["NPV"].idxmax(), "project"]),
        best_irr=str(both.loc[both["IRR"].idxmax(), "project"]) if len(both) else "",
        ambiguous=int((t["rates of return found"] != 1).sum()), budget=budget)
    _codes("rank", "ap_k")
    _exports({tr("ranking", "الترتيب"): t}, "project_ranking", "ap_k", meth, refs, note,
             tr("Projects ranked three ways", "ترتيب المشروعات بثلاثة مقاييس"))


def _rank_chart(t):
    fig = ch.make_subplots(specs=[[{"secondary_y": True}]]) if hasattr(ch, "make_subplots") \
        else go.Figure()
    fig.add_bar(x=t["project"].astype(str), y=t["NPV"].astype(float), marker_color=PAL[0],
                name=tr("net present value", "صافي القيمة الحالية"))
    fig.add_scatter(x=t["project"].astype(str), y=t["IRR"].astype(float) * 100.0,
                    mode="markers", marker=dict(size=14, symbol="diamond", color=PAL[3]),
                    name=tr("rate of return %", "معدّل العائد %"), yaxis="y2")
    fig.update_layout(yaxis2=dict(title=tr("rate of return %", "معدّل العائد %"),
                                  overlaying="y", side="right"))
    ch.style_academic(fig, tr("Value on the bars, rate of return on the diamonds — when their "
                              "orders differ, the bars are the ones that answer the question",
                              "القيمة في الأعمدة والعائد في المعيّنات — وحين يختلف ترتيبهما "
                              "فالأعمدة هي التي تُجيب السؤال"),
                      x_title=tr("project", "المشروع"), rtl=is_ar())
    _chart(fig, "ap_k_fig", "ranking")


# ---------------------------------------------------------------- risk
def _tab_risk(guided):
    if guided:
        _teach(tr("The number a decision needs is the probability of loss",
                  "الرقم الذي يَلزم القرار هو احتمال الخسارة"),
               tr("A single net present value says nothing about how likely it is to be wrong. "
                  "Two projects with the same expected value and a 5% and a 35% chance of loss "
                  "are entirely different propositions, and no point estimate separates "
                  "them.\n\nThree tools, in increasing order of usefulness. Sensitivity ranks "
                  "the drivers by elasticity, which says where another pound of data collection "
                  "buys the most. Switching values say how far each driver must move before the "
                  "project fails — better, because they need no judgement about what counts as "
                  "a plausible shock. And simulation gives the distribution, which is the only "
                  "one of the three that answers the question.\n\nOne warning about the "
                  "correlation. The variance of net present value is sd²(PVB² + PVC² − "
                  "2ρ·PVB·PVC), so a *positive* correlation between the two multipliers reduces "
                  "the spread, because the errors offset. The damaging case — costs overrunning "
                  "while benefits fall short, both from the same original optimism — is a "
                  "*negative* correlation here. The obvious-sounding claim is the wrong way "
                  "round.",
                  "صافي قيمةٍ حالية واحد لا يقول شيئاً عن احتمال خطئه. فمشروعان بالقيمة "
                  "المتوقّعة ذاتها واحتمالَي خسارةٍ 5% و35% عرضان مختلفان تماماً، ولا يُفرّق "
                  "بينهما أيّ تقديرٍ نقطي.\n\nوثلاث أدوات بترتيبٍ تصاعديٍّ في النفع. الحساسية "
                  "تُرتّب المحرّكات بالمرونة، فتقول حيث يشتري جنيهُ جمعِ البيانات التالي أكثر "
                  "ما يشتري. وقِيَم التحوّل تقول كم يلزم أن يتحرّك كل محرّكٍ حتى يفشل المشروع — "
                  "وهي أفضل، لأنها لا تحتاج حكماً على ما هو «صدمةٌ معقولة». والمحاكاة تُعطي "
                  "التوزيع، وهي وحدها من الثلاث تُجيب السؤال.\n\nوتحذيرٌ عن الارتباط: تباين "
                  "صافي القيمة الحالية هو sd²(PVB² + PVC² − 2ρ·PVB·PVC)، فالارتباط **الموجب** "
                  "بين المُضاعِفين يُقلّل التشتّت لأن الخطأين يتقاصّان. والحالة المؤذية — "
                  "تجاوزٌ في الكلفة مع نقصٍ في المنافع، وكلاهما من التفاؤل الأصلي نفسه — هي "
                  "ارتباطٌ **سالب** هنا. فالقول البديهي مقلوب."))
    df = _flow_editor("ap_r")
    if df.empty:
        return
    rate, timing = _rate_picker("ap_r")
    b = df["benefits"].to_numpy(float)
    c = df["costs"].to_numpy(float)
    sens = apr.sensitivity(b, c, rate, timing)
    sw = apr.switching_values(b, c, rate, timing)
    st.markdown("#### " + tr("Where the risk is", "حيث تكون المخاطرة"))
    m1, m2 = st.columns(2)
    m1.metric(tr("Most sensitive driver", "أكثر المحرّكات حساسية"),
              str(sens["elasticities"].iloc[0]["driver"]),
              delta=f"ε = {float(sens['elasticities'].iloc[0]['elasticity of NPV']):,.3f}",
              delta_color="off")
    if len(sw["table"]):
        tight = sw["table"].loc[sw["table"]["proportional change needed"].abs().idxmin()]
        m2.metric(tr("Tightest margin", "أضيق هامش"), str(tight["driver"]),
                  delta=f"{float(tight['proportional change needed']):+.1%}",
                  delta_color="inverse" if abs(float(tight["proportional change needed"])) < 0.15
                  else "off")
    _spider_chart(sens)
    _table(_flat(sens["elasticities"].drop(columns=["|elasticity|"], errors="ignore")))
    _table(_flat(sw["table"]))
    st.markdown("#### " + tr("How much risk there is", "كم تبلغ المخاطرة"))
    c1, c2, c3, c4 = st.columns(4)
    bsd = c1.slider(tr("Benefit uncertainty (sd)", "عدم يقين المنافع"), 0.0, 0.5, 0.15, 0.01,
                    key="ap_r_bsd")
    csd = c2.slider(tr("Cost uncertainty (sd)", "عدم يقين الكلف"), 0.0, 0.5, 0.15, 0.01,
                    key="ap_r_csd")
    dp = c3.slider(tr("Chance of a one-period delay", "احتمال تأخّرٍ فترة"), 0.0, 1.0, 0.3,
                   0.05, key="ap_r_dp")
    rho = c4.slider(tr("Correlation (negative is the realistic case)",
                       "الارتباط (السالب هو الواقعي)"), -0.9, 0.9, -0.5, 0.1, key="ap_r_rho")
    draws = st.select_slider(tr("Draws", "السحبات"), [5000, 20000, 50000, 100000],
                             value=20000, key="ap_r_n")
    rk = apr.risk(b, c, rate, timing, draws=int(draws), benefit_sd=float(bsd),
                  cost_sd=float(csd), delay_p=float(dp), correlation=float(rho), seed=1)
    k1, k2, k3 = st.columns(3)
    k1.metric(tr("Probability of loss", "احتمال الخسارة"), f"{rk['probability of loss']:.1%}",
              delta=tr("the figure a decision needs", "الرقم الذي يَلزم القرار"),
              delta_color="inverse" if rk["probability of loss"] > 0.2 else "off")
    k2.metric(tr("Expected NPV", "القيمة المتوقّعة"), f"{rk['values'].mean():,.0f}",
              delta=f"{rk['values'].mean() - rk['base']:+,.0f} "
                    + tr("vs base", "عن الأساس"), delta_color="off")
    k3.metric(tr("Convergence check", "فحص التقارب"), f"{rk['convergence ratio']:.3f}",
              delta=tr("1.414 expected", "المتوقّع 1.414"), delta_color="off")
    _risk_chart(rk)
    _table(_flat(rk["table"]))
    note = _notes(list(sens["note"]) + list(sw["note"]) + list(rk["note"]))
    insight(note)
    el0 = sens["elasticities"].iloc[0]
    tight = (sw["table"].loc[sw["table"]["proportional change needed"].abs().idxmin()]
             if len(sw["table"]) else None)
    meth, refs = _methodology(
        "risk", draws=int(draws), p_loss=rk["probability of loss"], base=rk["base"],
        mean=float(rk["values"].mean()), p5=float(rk["percentiles"][0]),
        p95=float(rk["percentiles"][4]), correlation=float(rho),
        ratio=rk["convergence ratio"], driver=str(el0["driver"]),
        elasticity=float(el0["elasticity of NPV"]),
        switching=float(tight["proportional change needed"]) if tight is not None
        else float("nan"),
        switching_driver=str(tight["driver"]) if tight is not None else "")
    _codes("risk", "ap_r")
    _exports({tr("elasticities", "المرونات"): sens["elasticities"],
              tr("switching values", "قِيَم التحوّل"): sw["table"],
              tr("risk", "المخاطر"): rk["table"]},
             "appraisal_risk", "ap_r", meth, refs, note,
             tr("Sensitivity, switching values and risk", "الحساسية وقِيَم التحوّل والمخاطر"))


def _spider_chart(sens):
    cur = sens["curves"]
    fig = go.Figure()
    for i, d in enumerate(sorted(cur["driver"].unique())):
        sl = cur[cur["driver"] == d]
        fig.add_scatter(x=sl["multiplier"].astype(float), y=sl["NPV"].astype(float),
                        mode="lines", line=dict(width=2.4, color=PAL[i % len(PAL)]),
                        name=str(d))
    fig.add_hline(y=0, line_color="black", line_width=1)
    fig.add_vline(x=1.0, line_dash="dot", line_color="grey")
    ch.style_academic(fig, tr("A spider diagram — the steepest line is the driver that matters, "
                              "and where a line crosses zero is its switching value",
                              "مخطّط العنكبوت — والخطّ الأحدّ ميلاً هو المحرّك المُهمّ، وحيث "
                              "يعبر خطٌّ الصفر تكون قيمة تحوّله"),
                      x_title=tr("multiplier on the driver", "مُضاعِف المحرّك"),
                      y_title=tr("net present value", "صافي القيمة الحالية"), rtl=is_ar())
    _chart(fig, "ap_r_fig1", "spider")


def _risk_chart(rk):
    v = np.asarray(rk["values"], float)
    fig = go.Figure()
    fig.add_histogram(x=v, nbinsx=70, marker_color=PAL[0], opacity=0.85,
                      name=tr("net present value", "صافي القيمة الحالية"))
    fig.add_vline(x=0.0, line_color="red", line_width=2,
                  annotation_text=tr("break-even", "التعادل"))
    fig.add_vline(x=float(rk["base"]), line_dash="dot", line_color="black",
                  annotation_text=tr("base case", "الحالة الأساسية"))
    ch.style_academic(fig, tr(f"The distribution of net present value — "
                              f"{rk['probability of loss']:.1%} of it lies below zero",
                              f"توزيع صافي القيمة الحالية — و{rk['probability of loss']:.1%} "
                              f"منه تحت الصفر"),
                      x_title=tr("net present value", "صافي القيمة الحالية"),
                      y_title=tr("draws", "السحبات"), rtl=is_ar())
    _chart(fig, "ap_r_fig2", "npv_distribution")


# ---------------------------------------------------------------- economic prices
_ECON_DEMO = pd.DataFrame({
    "item": ["imported pump and pipes", "unskilled labour", "land (own)", "fertiliser (taxed)",
             "diesel (subsidised)", "crop output (exported)"],
    "financial": [-50000.0, -30000.0, -12000.0, -18000.0, -9000.0, 140000.0],
    "conversion factor": [0.80, 0.55, 1.00, 0.72, 1.35, 1.05],
    "traded": [True, False, False, True, True, True],
})


def _tab_economic(guided):
    if guided:
        _teach(tr("The conversion factors are the appraisal, not an annex to it",
                  "مُعامِلات التحويل هي التقييم نفسه لا ملحقاً له"),
               tr("A financial appraisal asks whether the owner gains. An economic appraisal "
                  "asks whether the country does, and the two differ wherever a market price is "
                  "not the social opportunity cost. A tariff raises the financial cost of an "
                  "imported pump above what the economy gives up for it. A minimum wage in a "
                  "labour-surplus region raises the financial cost of labour above the value of "
                  "the worker's time elsewhere. A subsidy on diesel makes it look cheaper than "
                  "it is, so its factor is above one.\n\nThis is bookkeeping, not statistics, so "
                  "every factor is on the page and you can change one and see the consequence. "
                  "Set them all to one and the economic figure must equal the financial one "
                  "exactly — which is the check that the conversion does only what it claims.\n\n"
                  "Two things are routinely got wrong. Taxes and subsidies are transfers within "
                  "the economy, not resource costs, so they are removed and not merely "
                  "re-priced. And the standard conversion factor applies to non-traded items "
                  "only: traded items are valued at border prices converted at the official "
                  "rate, and applying the shadow rate to them as well cancels the correction.",
                  "التقييم المالي يسأل هل يكسب المالك. والاقتصادي يسأل هل يكسب البلد، "
                  "ويفترقان حيث لا يكون سعر السوق كلفةَ الفرصة الاجتماعية. فالرسم الجمركي يرفع "
                  "الكلفة المالية لمضخّةٍ مستوردة فوق ما يتخلّى عنه الاقتصاد مقابلها. والحدّ "
                  "الأدنى للأجر في منطقةٍ فائضة العمل يرفع كلفة العمل المالية فوق قيمة وقت "
                  "العامل في مكانٍ آخر. وإعانةُ الديزل تُظهره أرخص مما هو، فمُعامِله فوق "
                  "الواحد.\n\nوهذا قيدٌ محاسبي لا إحصاء، فكل مُعامِلٍ على الصفحة ويمكنك تغيير "
                  "واحدٍ ورؤية الأثر. واضبطها كلّها على الواحد فيجب أن يساوي الرقم الاقتصادي "
                  "المالي بالضبط — وهو فحص أن التحويل لا يفعل إلا ما يدّعيه.\n\nوأمران "
                  "يُخطأ فيهما دائماً. الضرائب والإعانات تحويلاتٌ داخل الاقتصاد لا كلفةَ "
                  "موارد، فتُحذَف ولا يُكتفى بإعادة تسعيرها. ومُعامِل التحويل القياسي للبنود "
                  "غير المتداولة وحدها: فالمتداولة تُقيَّم بالأسعار الحدودية مُحوَّلةً بالسعر "
                  "الرسمي، وتطبيق السعر الظلّي عليها أيضاً يُلغي التصحيح."))
    if "ap_e_df" not in st.session_state:
        st.session_state["ap_e_df"] = _ECON_DEMO.copy()
    ed = st.data_editor(st.session_state["ap_e_df"], num_rows="dynamic", key="ap_e_ed",
                        use_container_width=True)
    ed = pd.DataFrame(ed).dropna(subset=["item"])
    if ed.empty:
        st.warning(tr("Add at least one item.", "أضف بنداً واحداً على الأقل."))
        return
    ed["financial"] = pd.to_numeric(ed["financial"], errors="coerce").fillna(0.0)
    ed["conversion factor"] = pd.to_numeric(ed["conversion factor"],
                                            errors="coerce").fillna(1.0).clip(lower=0.0)
    c1, c2 = st.columns(2)
    all_one = c1.toggle(tr("Set every factor to one (the self-check)",
                           "اضبط كل مُعامِلٍ على الواحد (الفحص الذاتي)"), value=False,
                        key="ap_e_one")
    scf = c2.slider(tr("Standard conversion factor (non-traded items)",
                       "مُعامِل التحويل القياسي (غير المتداولة)"), 0.5, 1.5, 0.93, 0.01,
                    key="ap_e_scf")
    items = ed.copy()
    if all_one:
        items["conversion factor"] = 1.0
    r = apr.economic(items, 0.0, standard_conversion_factor=float(scf))
    m1, m2, m3 = st.columns(3)
    m1.metric(tr("Financial", "مالي"), f"{r['financial total']:,.0f}")
    m2.metric(tr("Economic", "اقتصادي"), f"{r['economic total']:,.0f}",
              delta=f"{r['adjustment']:+,.0f}", delta_color="off")
    m3.metric(tr("Self-check (all factors = 1)", "الفحص الذاتي (كل المُعامِلات = ١)"),
              tr("exact", "مطابق") if all_one and abs(r["adjustment"]) < 1e-9
              else (tr("failed", "أخفق") if all_one else tr("not run", "لم يُجرَ")),
              delta_color="off" if (not all_one or abs(r["adjustment"]) < 1e-9) else "inverse")
    _econ_chart(r["table"])
    _table(_flat(r["table"]))
    st.markdown("#### " + tr("The two prices behind the factors",
                             "السعران الكامنان وراء المُعامِلات"))
    w1, w2, w3, w4 = st.columns(4)
    mw = w1.number_input(tr("Market wage", "الأجر السوقي"), 1.0, 1e6, 100.0, key="ap_e_mw")
    ur = w2.slider(tr("Unemployment", "البطالة"), 0.0, 0.6, 0.25, 0.01, key="ap_e_ur")
    rs = w3.slider(tr("Reservation wage, share of market", "أجر التحفّظ، نسبةً للسوقي"),
                   0.0, 1.0, 0.5, 0.05, key="ap_e_rs")
    sf = w4.slider(tr("Seasonal factor (peak labour)", "مُعامِل الموسم (عمل الذروة)"),
                   0.5, 2.0, 1.0, 0.05, key="ap_e_sf")
    sw = apr.shadow_wage(float(mw), float(ur), float(rs), float(sf))
    x1, x2, x3, x4, x5 = st.columns(5)
    oer = x1.number_input(tr("Official rate", "السعر الرسمي"), 0.01, 1e5, 30.0, key="ap_e_oer")
    du = x2.number_input(tr("Import duties", "الرسوم"), 0.0, 1e12, 8000.0, key="ap_e_du")
    su = x3.number_input(tr("Export subsidies", "الإعانات"), 0.0, 1e12, 1000.0, key="ap_e_su")
    im = x4.number_input(tr("Imports", "الواردات"), 1.0, 1e12, 60000.0, key="ap_e_im")
    ex = x5.number_input(tr("Exports", "الصادرات"), 0.0, 1e12, 40000.0, key="ap_e_ex")
    fx = apr.shadow_exchange_rate(float(oer), float(du), float(su), float(im), float(ex))
    p1, p2, p3 = st.columns(3)
    p1.metric(tr("Shadow wage", "أجر الظلّ"), f"{sw['shadow wage']:,.2f}",
              delta=f"cf {sw['conversion factor']:.4f}", delta_color="off")
    p2.metric(tr("Shadow exchange rate", "سعر الصرف الظلّي"),
              f"{fx['shadow exchange rate']:,.4f}", delta=f"{fx['premium']:+.2%}",
              delta_color="off")
    p3.metric(tr("Standard conversion factor", "مُعامِل التحويل القياسي"),
              f"{fx['standard conversion factor']:.4f}",
              delta=tr("the reciprocal", "المقلوب"), delta_color="off")
    note = _notes(list(r["note"]) + list(sw["note"]) + list(fx["note"]))
    insight(note)
    big = r["table"].assign(a=r["table"]["adjustment"].abs()).sort_values("a",
                                                                          ascending=False)
    meth, refs = _methodology(
        "economic", financial=r["financial total"], economic=r["economic total"],
        adjustment=r["adjustment"], biggest=str(big.iloc[0]["item"]),
        factor=float(big.iloc[0]["conversion factor"]), scf=float(scf),
        shadow_wage=sw["shadow wage"], market_wage=float(mw),
        ser=fx["shadow exchange rate"], oer=float(oer), premium=fx["premium"])
    _codes("economic", "ap_e")
    _exports({tr("items", "البنود"): r["table"]}, "economic_prices", "ap_e", meth, refs, note,
             tr("Financial prices converted to economic ones",
                "تحويل الأسعار المالية إلى اقتصادية"))


def _econ_chart(t):
    fig = go.Figure()
    fig.add_bar(y=t["item"].astype(str), x=t["financial"].astype(float), orientation="h",
                marker_color=PAL[2], name=tr("financial", "مالي"))
    fig.add_bar(y=t["item"].astype(str), x=t["economic"].astype(float), orientation="h",
                marker_color=PAL[0], name=tr("economic", "اقتصادي"))
    fig.update_layout(barmode="group")
    ch.style_academic(fig, tr("Each item at its financial and its economic price",
                              "كل بندٍ بسعره المالي وسعره الاقتصادي"),
                      x_title=tr("value", "القيمة"), rtl=is_ar())
    _chart(fig, "ap_e_fig", "economic_prices")


# ---------------------------------------------------------------- loans
def _tab_loan(guided):
    if guided:
        _teach(tr("A schedule can close at exactly zero and still be mispriced",
                  "الجدول قد يُقفل على صفرٍ تماماً ويكون مُسعَّراً خطأً"),
               tr("Four identities must hold on any amortisation schedule: the balance closes at "
                  "zero, the principal repaid sums to what was owed, interest in each period is "
                  "the rate times the opening balance, and the present value of the payments at "
                  "the loan rate equals the sum borrowed. Only the last one catches a schedule "
                  "that is genuinely mispriced — the others can all hold while the instalment "
                  "is wrong — so it is the one worth checking and the one usually omitted. All "
                  "four are reported here.\n\nTwo things borrowers are routinely surprised by. "
                  "The first instalment of a level loan is mostly interest, so an early "
                  "repayment saves much less than expected: at the start, most of what has been "
                  "paid did not reduce the debt. And interest capitalised during a grace period "
                  "means repaying a larger loan than was taken — which is the usual arrangement "
                  "for an agricultural loan, and the expensive one.",
                  "أربع متطابقاتٍ يجب أن تصحّ في أيّ جدول استهلاك: أن يُقفل الرصيد على صفر، "
                  "وأن يساوي مجموع الأصل المسدَّد ما كان مستحقّاً، وأن تساوي الفائدة في كل "
                  "فترةٍ المعدّلَ في الرصيد الافتتاحي، وأن تساوي القيمة الحالية للأقساط بمعدّل "
                  "القرض المبلغَ المستلف. والأخيرة وحدها تكشف جدولاً مُسعَّراً خطأً فعلاً — "
                  "فالثلاث الأخرى قد تصحّ كلّها والقسط خاطئ — فهي التي تستحقّ الفحص وهي التي "
                  "تُحذَف عادةً. والأربع مُبلَّغةٌ هنا.\n\nوأمران يُفاجئان المقترضين دائماً. "
                  "القسط الأول في القرض المتساوي معظمه فائدة، فالسداد المبكّر يوفّر أقلّ "
                  "بكثيرٍ مما يُتوقَّع: ففي البداية معظم ما دُفع لم يُنقِص الدَّين. وفائدةُ "
                  "السماح المُرسمَلة تعني سداد قرضٍ أكبر من المستلف — وهو الترتيب المعتاد "
                  "للقرض الزراعي، وهو المُكلِّف."))
    c1, c2, c3 = st.columns(3)
    P = c1.number_input(tr("Principal", "الأصل"), 100.0, 1e9, 100_000.0, 1000.0,
                        key="ap_l_p")
    nom = c2.slider(tr("Nominal rate % a year", "المعدّل الاسمي % سنوياً"), 0.0, 40.0, 9.0,
                    0.25, key="ap_l_r")
    n = c3.slider(tr("Periods", "الفترات"), 2, 40, 10, key="ap_l_n")
    c4, c5, c6 = st.columns(3)
    kind = c4.selectbox(tr("Repayment form", "صيغة السداد"),
                        ["level", "equal_principal", "interest_only"], key="ap_l_k",
                        format_func=lambda k: {
                            "level": tr("Level instalment", "قسطٌ متساوٍ"),
                            "equal_principal": tr("Equal principal", "أصلٌ متساوٍ"),
                            "interest_only": tr("Interest only", "فائدةٌ فقط")}[k])
    grace = c5.slider(tr("Grace periods", "فترات السماح"), 0, max(int(n) - 1, 0), 0,
                      key="ap_l_g")
    comp = c6.selectbox(tr("Compounding a year", "التركيب سنوياً"), [1, 2, 4, 12, 365],
                        index=0, key="ap_l_c")
    c7, c8 = st.columns(2)
    cap = c7.toggle(tr("Capitalise interest during grace", "رسملة فائدة السماح"), value=True,
                    key="ap_l_cap")
    bull = c8.slider(tr("Balloon: share of principal deferred to the end",
                        "دفعة أخيرة: نسبة الأصل المُؤجَّلة"), 0.0, 0.8, 0.0, 0.05,
                     key="ap_l_b")
    eff = apr.effective_rate(float(nom) / 100.0, int(comp))
    rate = eff["effective"] if int(comp) > 1 else float(nom) / 100.0
    a = apr.amortise(float(P), float(rate), int(n), kind=kind, grace=int(grace),
                     balloon=float(bull), capitalise_grace=bool(cap))
    cmp_ = apr.compare_schedules(float(P), float(rate), int(n), grace=int(grace))
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(tr("Instalment", "القسط"), f"{a['instalment']:,.2f}")
    m2.metric(tr("Total interest", "مجموع الفائدة"), f"{a['total interest']:,.2f}",
              delta=f"{a['total interest'] / float(P):.1%} " + tr("of principal", "من الأصل"),
              delta_color="off")
    m3.metric(tr("Effective rate", "المعدّل الفعلي"), f"{eff['effective']:.4%}",
              delta=f"{tr('nominal', 'اسمي')} {float(nom) / 100:.2%}", delta_color="off")
    m4.metric(tr("All four identities", "المتطابقات الأربع"),
              tr("hold", "تصحّ") if a["all identities hold"] else tr("FAILED", "أخفقت"),
              delta=tr("including the present-value check",
                       "ومنها فحص القيمة الحالية") if a["all identities hold"] else None,
              delta_color="off" if a["all identities hold"] else "inverse")
    _loan_chart(a["schedule"])
    _table(_flat(a["schedule"]))
    _table(_flat(a["checks"]))
    _table(_flat(cmp_["table"]))
    rep = a["schedule"][a["schedule"]["stage"] == "repayment"]
    share = (float(rep["interest"].iloc[0]) / float(rep["payment"].iloc[0])
             if len(rep) and float(rep["payment"].iloc[0]) else float("nan"))
    note = _notes(list(a["note"]) + list(cmp_["note"]) + list(eff["note"]))
    insight(note)
    meth, refs = _methodology("loan", principal=float(P), rate=float(rate), periods=int(n),
                              kind=kind, instalment=a["instalment"],
                              total_interest=a["total interest"], grace=int(grace),
                              balance_after_grace=a["balance after grace"],
                              capitalise=bool(cap), checks_pass=a["all identities hold"],
                              first_interest_share=share, effective=eff["effective"],
                              compounds=int(comp))
    _codes("loan", "ap_l")
    _exports({tr("schedule", "الجدول"): a["schedule"],
              tr("identity checks", "فحوص المتطابقات"): a["checks"],
              tr("forms compared", "مقارنة الصيغ"): cmp_["table"]},
             "loan_schedule", "ap_l", meth, refs, note,
             tr("A repayment schedule and its identities", "جدول سدادٍ ومتطابقاته"))


def _loan_chart(s):
    rep = s[s["stage"] == "repayment"]
    fig = go.Figure()
    fig.add_bar(x=rep["period"].astype(int), y=rep["interest"].astype(float),
                marker_color=PAL[3], name=tr("interest", "فائدة"))
    fig.add_bar(x=rep["period"].astype(int), y=rep["principal"].astype(float),
                marker_color=PAL[0], name=tr("principal", "أصل"))
    fig.update_layout(barmode="stack")
    ch.style_academic(fig, tr("Each instalment split — the early ones are mostly interest, "
                              "which is why early repayment saves less than expected",
                              "تقسيم كل قسط — فالأوائل معظمها فائدة، ولهذا يوفّر السداد "
                              "المبكّر أقلّ من المتوقَّع"),
                      x_title=tr("period", "الفترة"), y_title=tr("payment", "الدفعة"),
                      rtl=is_ar())
    _chart(fig, "ap_l_fig", "amortisation")
