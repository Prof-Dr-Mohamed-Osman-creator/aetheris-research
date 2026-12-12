# ==========================================
# Aetheris Research - Agricultural Markets & Farm Economics (UI) — v2.4, Catalogue §2.10 + §2.13
# ==========================================
"""The agricultural markets wing: transmission, integration, margins, seasonality, budgets."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analytics import agmarkets as ag
from analytics import agmarkets_report as agr
from analytics import farmecon as fe
from analytics import reg_report as rp
from analytics.doe_ui import PAL, _chart, _lang, _table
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
    meth, refs = agr.methodology(topic, _lang(), **kw)
    with st.expander(tr("📝 Methodology paragraph & references", "📝 فقرة المنهجية والمراجع")):
        st.markdown(meth)
        st.markdown("**" + tr("References", "المراجع") + "**")
        for r in refs:
            st.markdown(f"- {r}")
    return meth, refs


def _codes(topic, key):
    with st.expander(tr("💻 Reproduction code", "💻 كود إعادة الإنتاج")):
        bank = agr.code(topic)
        for tab, (lang, src) in zip(st.tabs(list(bank)), bank.items()):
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
# shared data
# ==========================================================
def _price_pair(key: str):
    """The farm/retail pair, from a demonstration or typed in."""
    which = st.selectbox(
        tr("Series", "السلسلة"), ["prices", "prices_shortrun"], index=0, key=f"{key}_src",
        format_func=lambda k: tr("Long-run asymmetry (margins sticky downwards)",
                                 "عدم تماثلٍ طويل الأجل (هوامش لزجة هبوطاً)")
        if k == "prices" else tr("Short-run asymmetry (rises pass faster than falls)",
                                 "عدم تماثلٍ قصير الأجل (الارتفاعات أسرع من الانخفاضات)"))
    d = fe.demo(which)
    return np.asarray(d["farm"], dtype=float), np.asarray(d["retail"], dtype=float), d


def _lags_pick(key, default=1, hi=6):
    return st.slider(tr("Lags in the dynamics", "الإبطاءات في الديناميكا"), 1, hi,
                     int(default), key=f"{key}_lags")


# ==========================================================
# tab 1 — price transmission
# ==========================================================
def _tab_transmission(expert: bool):
    st.subheader(tr("Price transmission and asymmetry",
                    "انتقال الأسعار وعدم التماثل"))
    if not expert:
        _teach(tr("Asymmetry is two claims, not one", "عدم التماثل دعويان لا دعوى واحدة"),
               tr("The **short-run** claim asks whether a rise in the farm price passes "
                  "through as fast as a fall, within the period. The **long-run** claim asks "
                  "whether a gap above the long-run relation closes as fast as a gap below it. "
                  "They are different questions, they can point in opposite directions in the "
                  "same series, and a paper reporting 'asymmetric price transmission' without "
                  "saying which is reporting an ambiguity.",
                  "الدعوى **قصيرة الأجل** تسأل: هل يمرّ ارتفاع سعر المزرعة بالسرعة التي يمرّ "
                  "بها الانخفاض، داخل الفترة؟ والدعوى **طويلة الأجل** تسأل: هل تُغلَق الفجوة "
                  "فوق العلاقة طويلة الأجل بالسرعة التي تُغلَق بها الفجوة تحتها؟ وهما سؤالان "
                  "مختلفان، وقد يتّجهان عكسياً في السلسلة نفسها، وبحثٌ يُبلِّغ عن «انتقال "
                  "أسعارٍ غير متماثل» دون بيان أيّهما يُبلِّغ عن إبهام."))
    farm, retail, d = _price_pair("tr")
    k = _lags_pick("tr")
    with guard():
        ec = ag.error_correction_asymmetry(retail, farm, ("retail", "farm"), lags=k)
        lr = ec["long run"]
        h = ag.houck(retail, farm, ("retail", "farm"))
        w = ag.wolffram(retail, farm, ("retail", "farm"))
        eg = ag.engle_granger(lr["residuals"], lags=k)
        cointegrated = bool(eg["t"] < -3.0)

        c = st.columns(4)
        c[0].metric(tr("Long-run slope", "الميل طويل الأجل"), f"{lr['beta'][1]:.4f}",
                    delta=tr("= 1 rejected", "رفض الوحدة") if lr["slope p"] < 0.05
                    else tr("= 1 not rejected", "لا يُرفَض الواحد"), delta_color="off")
        c[1].metric(tr("Short-run symmetry p", "ق.احتمالية التماثل قصير الأجل"),
                    f"{ec['short run p']:.4f}")
        c[2].metric(tr("Long-run symmetry p", "ق.احتمالية التماثل طويل الأجل"),
                    f"{ec['long run p']:.4f}")
        c[3].metric(tr("Houck decomposition gap", "فجوة تفكيك هوك"),
                    f"{h['decomposition gap']:.1e}")

        _price_chart(farm, retail, lr)
        st.markdown("#### " + tr("Error-correction form (the valid one)",
                                 "صيغة تصحيح الخطأ (الصحيحة)"))
        _table(_flat(ec["coefficients"]))
        _asym_chart(ec)
        st.markdown("#### " + tr("Houck and Wolffram, for comparison",
                                 "هوك وولفرام، للمقارنة"))
        cc = st.columns(2)
        with cc[0]:
            st.caption("Houck (1977)")
            _table(_flat(h["coefficients"]))
        with cc[1]:
            st.caption("Wolffram (1971)")
            _table(_flat(w["coefficients"]))
        if cointegrated:
            st.warning(tr(
                "These prices are cointegrated (Engle-Granger t = "
                f"{eg['t']:.3f}), so **Houck's and Wolffram's models are misspecified here**: "
                "they contain no error-correction term, so the adjustment is an omitted "
                "regressor and β⁺ and β⁻ absorb it. Report the error-correction form above.",
                "هذان السعران متكاملان مشتركاً (إحصاء إنغل-غرينجر = "
                f"{eg['t']:.3f})، فـ**نموذجا هوك وولفرام مُخطَّآن هنا**: لا يضمّان حدّ تصحيحٍ "
                "للخطأ، فالتكيُّف متغيّرٌ مُهمَل وβ⁺ وβ⁻ تمتصّانه. فانقل صيغة تصحيح الخطأ "
                "أعلاه."))
        notes = _notes(lr["note"] + ec["note"] + h["note"][-1:] + w["note"][-1:]
                       + d.get("note", []))
        meth, refs = _methodology(
            "transmission", n=ec["n"], slope=float(lr["beta"][1]), slope_p=lr["slope p"],
            r2=lr["r2"], beta_pos=ec["beta_pos"], beta_neg=ec["beta_neg"],
            sr_p=ec["short run p"], theta_pos=ec["theta_pos"], theta_neg=ec["theta_neg"],
            lr_p=ec["long run p"], hl_above=ec["half lives"]["gap above"],
            hl_below=ec["half lives"]["gap below"], houck_pos=h["beta_pos"],
            houck_neg=h["beta_neg"], houck_p=h["p"], decomp_gap=h["decomposition gap"],
            cointegrated=cointegrated, names=("retail", "farm"))
        insight(notes)
        _codes("transmission", "tr")
        _exports({tr("Error correction", "تصحيح الخطأ"): ec["coefficients"],
                  tr("Houck", "هوك"): h["coefficients"],
                  tr("Wolffram", "ولفرام"): w["coefficients"]},
                 "transmission", "tr", meth, refs, notes,
                 tr("Price transmission and asymmetry", "انتقال الأسعار وعدم التماثل"))


def _price_chart(farm, retail, lr):
    t = np.arange(farm.size)
    fig = go.Figure()
    fig.add_scatter(x=t, y=retail, name=tr("retail", "التجزئة"),
                    line=dict(color=PAL[0], width=2))
    fig.add_scatter(x=t, y=farm, name=tr("farm", "المزرعة"),
                    line=dict(color=PAL[3], width=2))
    fig.add_scatter(x=t, y=lr["beta"][0] + lr["beta"][1] * farm,
                    name=tr("long-run relation", "العلاقة طويلة الأجل"),
                    line=dict(color="#888", width=1.4, dash="dot"))
    fig.update_layout(title=tr("The two prices and the relation between them",
                               "السعران والعلاقة بينهما"),
                      xaxis_title=tr("period", "الفترة"), template="plotly_white",
                      height=380, margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", y=1.12))
    _chart(fig, "ag_tr_px", "ag_prices")


def _asym_chart(ec):
    cc = st.columns(2)
    with cc[0]:
        fig = go.Figure()
        fig.add_bar(x=[tr("rise", "ارتفاع"), tr("fall", "انخفاض")],
                    y=[ec["beta_pos"], ec["beta_neg"]], marker_color=[PAL[0], PAL[3]],
                    text=[f"{ec['beta_pos']:.4f}", f"{ec['beta_neg']:.4f}"],
                    textposition="outside")
        fig.update_layout(title=tr(f"Short run (p = {ec['short run p']:.4f})",
                                   f"قصير الأجل (p = {ec['short run p']:.4f})"),
                          yaxis_title=tr("pass-through within the period",
                                         "الانتقال داخل الفترة"),
                          template="plotly_white", height=330, showlegend=False,
                          margin=dict(l=10, r=10, t=50, b=10))
        _chart(fig, "ag_tr_sr", "ag_short_run")
    with cc[1]:
        fig = go.Figure()
        fig.add_bar(x=[tr("gap above", "فجوة فوق"), tr("gap below", "فجوة تحت")],
                    y=[ec["theta_pos"], ec["theta_neg"]], marker_color=[PAL[0], PAL[3]],
                    text=[f"{ec['theta_pos']:.4f}", f"{ec['theta_neg']:.4f}"],
                    textposition="outside")
        fig.update_layout(title=tr(f"Long run (p = {ec['long run p']:.4f})",
                                   f"طويل الأجل (p = {ec['long run p']:.4f})"),
                          yaxis_title=tr("speed of adjustment", "سرعة التكيُّف"),
                          template="plotly_white", height=330, showlegend=False,
                          margin=dict(l=10, r=10, t=50, b=10))
        _chart(fig, "ag_tr_lr", "ag_long_run")


# ==========================================================
# tab 2 — threshold cointegration
# ==========================================================
def _tab_threshold(expert: bool):
    st.subheader(tr("Threshold cointegration (Enders-Siklos)",
                    "التكامل المشترك العتبي (إندرز-سيكلوس)"))
    if not expert:
        _teach(tr("The p-value you must not read from the F table",
                  "القيمة الاحتمالية التي لا تُقرأ من جدول F"),
               tr("The threshold is chosen by minimising the residuals of the very regression "
                  "whose coefficients are then tested, so the search picks the split that makes "
                  "the two regimes look most different and the symmetry test over-rejects. "
                  "Measured on symmetric simulated data the F table rejects about 16% of the "
                  "time at a nominal 5%, and the over-rejection does not shrink as the sample "
                  "grows. Both p-values are shown; the bootstrapped one is the one to report.",
                  "العتبة تُختار بتصغير بواقي الانحدار نفسه الذي تُختبَر معاملاته، فيختار "
                  "البحث القسمة التي تُظهر النظامين أشدّ اختلافاً ويُفرط اختبار التماثل في "
                  "الرفض. والمقيس على بياناتٍ متماثلةٍ مُصنَّعة أن جدول F يرفض نحو 16% عند "
                  "مستوى 5% اسمياً، ولا ينقص الإفراط بزيادة حجم العيّنة. والقيمتان معروضتان، "
                  "والمُمهَّدة هي ما يُنقَل."))
    farm, retail, d = _price_pair("th")
    c1, c2, c3 = st.columns(3)
    kind = c1.radio(tr("Form", "الصيغة"), ["tar", "mtar"], horizontal=True, key="ag_th_kind",
                    format_func=lambda k: tr("TAR (level of the deviation)",
                                             "TAR (مستوى الانحراف)") if k == "tar"
                    else tr("M-TAR (change in the deviation)", "M-TAR (تغيُّر الانحراف)"))
    k = c2.slider(tr("Lags", "الإبطاءات"), 1, 6, 1, key="ag_th_lags")
    trim = c3.slider(tr("Trim", "القصّ"), 0.05, 0.40, 0.15, 0.05, key="ag_th_trim")
    reps = st.select_slider(tr("Bootstrap draws", "سحبات التمهيد"),
                            options=[99, 199, 299, 499], value=199, key="ag_th_reps")
    with guard():
        lr = ag.long_run_relation(retail, farm, ("retail", "farm"))
        t = ag.threshold_ec(lr["residuals"], kind=kind, lags=k, trim=trim)
        single = ag.threshold_single_regime(lr["residuals"], lags=k)
        eg = ag.engle_granger(lr["residuals"], lags=k)
        phi = ag.threshold_bootstrap(lr["residuals"], kind=kind, lags=k, trim=trim, reps=reps)
        sym = ag.symmetry_bootstrap(lr["residuals"], kind=kind, lags=k, trim=trim, reps=reps)

        c = st.columns(4)
        c[0].metric(tr("Threshold τ", "العتبة τ"), f"{t['tau']:.4f}",
                    delta=f"{t['n high']}/{t['n low']}", delta_color="off")
        c[1].metric("ρ₁ / ρ₂", f"{t['rho1']:.4f} / {t['rho2']:.4f}")
        c[2].metric(tr("Φ test p (bootstrapped)", "ق.احتمالية Φ (مُمهَّدة)"),
                    f"{phi['p']:.4f}", delta=f"cv₅ {phi['critical values']['5%']:.3f}",
                    delta_color="off")
        c[3].metric(tr("Symmetry p (bootstrapped)", "ق.احتمالية التماثل (مُمهَّدة)"),
                    f"{sym['p']:.4f}",
                    delta=tr(f"F table said {sym['naive p']:.4f}",
                             f"جدول F قال {sym['naive p']:.4f}"), delta_color="off")
        _profile_chart(t)
        _table(_flat(t["coefficients"]))
        st.markdown("#### " + tr("Checks", "الفحوص"))
        ck = st.columns(2)
        ck[0].metric(tr("Single regime vs Engle-Granger ρ", "نظامٌ واحد أمام ρ إنغل-غرينجر"),
                     f"{abs(single['rho'] - eg['rho']):.2e}")
        ck[1].metric(tr("Reported SSR vs profile minimum", "البواقي أمام أدنى المقطع"),
                     f"{abs(t['ssr'] - float(t['profile']['SSR'].min())):.2e}")
        if expert:
            with st.expander(tr("The bootstrap distributions", "توزيعا التمهيد")):
                _boot_chart(phi, sym)
        notes = _notes(t["note"] + phi["note"] + sym["note"] + d.get("note", []))
        meth, refs = _methodology(
            "threshold", kind=kind, tau=t["tau"], rho1=t["rho1"], rho2=t["rho2"],
            phi=phi["statistic"], phi_p=phi["p"], cv5=phi["critical values"]["5%"],
            sym_F=t["symmetry F"], naive_p=t["symmetry p"], boot_p=sym["p"],
            flat=t["profile flatness"], n_high=t["n high"], n_low=t["n low"], n=t["n"],
            reps=phi["reps"], hl_above=t["half lives"]["above τ"],
            hl_below=t["half lives"]["below τ"])
        insight(notes)
        _codes("threshold", "th")
        _exports({tr("Coefficients", "المعاملات"): t["coefficients"],
                  tr("Search profile", "مقطع البحث"): t["profile"]},
                 "threshold", "th", meth, refs, notes,
                 tr("Threshold cointegration", "التكامل المشترك العتبي"))


def _profile_chart(t):
    p = t["profile"]
    fig = go.Figure()
    fig.add_scatter(x=p["threshold"], y=p["SSR"], mode="lines",
                    line=dict(color=PAL[0], width=2), name="SSR")
    fig.add_vline(x=t["tau"], line_dash="dash", line_color=PAL[3],
                  annotation_text=f"τ = {t['tau']:.4f}")
    flat = t["profile flatness"]
    fig.update_layout(
        title=tr(f"The search profile — varies by {100 * flat:.3f}% across the range"
                 + (" (nearly flat: the threshold is not identified)" if flat < 0.01 else ""),
                 f"مقطع البحث — يتباين {100 * flat:.3f}% على المدى"
                 + (" (مسطَّحٌ تقريباً: العتبة غير مُحدَّدة)" if flat < 0.01 else "")),
        xaxis_title=tr("candidate threshold", "العتبة المرشّحة"),
        yaxis_title=tr("sum of squared residuals", "مجموع مربّعات البواقي"),
        template="plotly_white", height=360, showlegend=False,
        margin=dict(l=10, r=10, t=60, b=10))
    _chart(fig, "ag_th_prof", "ag_threshold_profile")


def _boot_chart(phi, sym):
    cc = st.columns(2)
    for col, r, lab, key in ((cc[0], phi, tr("Φ test", "اختبار Φ"), "phi"),
                             (cc[1], sym, tr("symmetry test", "اختبار التماثل"), "sym")):
        with col:
            fig = go.Figure()
            fig.add_histogram(x=r["draws"], nbinsx=40, marker_color=PAL[0],
                              name=tr("under the null", "تحت الصفرية"))
            fig.add_vline(x=r["statistic"], line_color=PAL[3], line_width=2,
                          annotation_text=tr("observed", "المُشاهَد"))
            fig.add_vline(x=r["critical values"]["5%"], line_dash="dot", line_color="#555",
                          annotation_text="5%")
            fig.update_layout(title=lab + f" (p = {r['p']:.4f})", template="plotly_white",
                              height=320, showlegend=False,
                              margin=dict(l=10, r=10, t=50, b=10))
            _chart(fig, f"ag_th_boot_{key}", f"ag_bootstrap_{key}")


# ==========================================================
# tab 3 — market integration
# ==========================================================
def _tab_integration(expert: bool):
    st.subheader(tr("Market integration and the law of one price",
                    "تكامل الأسواق وقانون السعر الواحد"))
    if not expert:
        _teach(tr("Cointegration is not the law of one price",
                  "التكامل المشترك ليس قانون السعر الواحد"),
               tr("Cointegration says a long-run relation exists. The law of one price says its "
                  "slope is one — a move at one end arrives whole at the other. Evidence for "
                  "the first is routinely reported as evidence for the second. The half-life is "
                  "what makes the difference measurable: one month means arbitrage works, two "
                  "years means separate markets sharing a trend.",
                  "التكامل المشترك يقول إن علاقةً طويلة الأجل موجودة. وقانون السعر الواحد "
                  "يقول إن ميلها واحد — فحركةٌ في طرفٍ تصل كاملةً إلى الآخر. ويُنقَل الدليل "
                  "على الأول دليلاً على الثاني باستمرار. وعمر النصف هو ما يجعل الفرق قابلاً "
                  "للقياس: شهرٌ يعني أن المراجحة تعمل، وسنتان تعنيان سوقين منفصلتين تتقاسمان "
                  "اتجاهاً."))
    nmk = st.slider(tr("Markets", "الأسواق"), 2, 5, 4, key="ag_in_n")
    spread = st.slider(tr("How far the peripheral markets drift from the centre",
                          "كم تبتعد الأسواق الطرفية عن المركز"),
                       0.0, 0.9, 0.35, 0.05, key="ag_in_spread")
    cost = st.slider(tr("Transfer cost assumed (for the parity bounds model)",
                        "كلفة النقل المفترضة (لنموذج حدود التعادل)"),
                     0.0, 20.0, 8.0, 0.5, key="ag_in_cost")
    with guard():
        rng = np.random.default_rng(11)
        d = fe.demo("prices")
        centre = np.asarray(d["farm"], dtype=float)
        n = centre.size
        cols = {tr("central market", "السوق المركزية"): centre}
        for j in range(1, nmk):
            rho = 0.55 + 0.35 * spread * (j / max(nmk - 1, 1))
            dev = np.zeros(n)
            for i in range(1, n):
                dev[i] = rho * dev[i - 1] + rng.normal(0, 2.5)
            cols[tr(f"market {j + 1}", f"سوق {j + 1}")] = centre + 6.0 * j + dev
        frame = pd.DataFrame(cols)
        it = ag.integration(frame, reference=list(cols)[0], lags=1)
        c = st.columns(4)
        c[0].metric(tr("Pairs", "الأزواج"), f"{len(it['table'])}")
        c[1].metric(tr("Median half-life, vs reference", "وسيط عمر النصف، مع المرجع"),
                    f"{it['median half life (reference)']:.2f}")
        c[2].metric(tr("Median half-life, among the rest", "وسيط عمر النصف، بين الباقي"),
                    f"{it['median half life (other)']:.2f}"
                    if np.isfinite(it["median half life (other)"]) else "—")
        lop = int((it["table"]["slope p (= 1)"] > 0.05).sum())
        c[3].metric(tr("Pairs with slope = 1", "أزواجٌ ميلها واحد"),
                    f"{lop}/{len(it['table'])}")
        _table(_flat(it["table"]))
        _hl_chart(it)
        st.markdown("#### " + tr("Parity bounds: how often trade actually happens",
                                 "حدود التعادل: كم مرّةً تحدث التجارة فعلاً"))
        pb = ag.parity_bounds(frame.iloc[:, 0].to_numpy(float),
                              frame.iloc[:, 1].to_numpy(float), cost,
                              (str(frame.columns[0]), str(frame.columns[1])))
        pc = st.columns(3)
        pc[0].metric(tr("At parity", "عند التعادل"), f"{pb['probabilities'][0]:.1%}")
        pc[1].metric(tr("Below parity", "تحت التعادل"), f"{pb['probabilities'][1]:.1%}")
        pc[2].metric(tr("Above parity", "فوق التعادل"), f"{pb['probabilities'][2]:.1%}",
                     delta=tr("identified", "مُعرَّف") if pb["identified"]
                     else tr("weakly identified", "ضعيف التعريف"),
                     delta_color="normal" if pb["identified"] else "inverse")
        _table(_flat(pb["table"]))
        _parity_chart(pb)
        notes = _notes(it["note"] + pb["note"])
        meth, refs = _methodology(
            "integration", markets=len(it["markets"]), pairs=len(it["table"]),
            reference=it["reference"], hl_ref=it["median half life (reference)"],
            hl_other=it["median half life (other)"], lop_pairs=lop,
            at_parity=pb["probabilities"][0], below=pb["probabilities"][1],
            above=pb["probabilities"][2], sigma_v=pb["sigma_v"], sigma_u=pb["sigma_u"],
            identified=pb["identified"])
        insight(notes)
        _codes("integration", "in")
        _exports({tr("Integration", "التكامل"): it["table"],
                  tr("Parity bounds", "حدود التعادل"): pb["table"]},
                 "integration", "in", meth, refs, notes,
                 tr("Market integration", "تكامل الأسواق"))


def _hl_chart(it):
    t = it["table"].copy()
    t["pair"] = t["market"].astype(str) + " – " + t["against"].astype(str)
    t = t[np.isfinite(t["half life"])]
    if t.empty:
        st.info(tr("No pair has a defined half-life: adjustment is not monotone in any of them.",
                   "لا زوج له عمر نصفٍ مُعرَّف: فالتكيُّف ليس رِتيباً في أيٍّ منها."))
        return
    fig = go.Figure(go.Bar(
        y=list(t["pair"]), x=t["half life"], orientation="h",
        marker_color=[PAL[3] if w else PAL[0] for w in t["with reference"]],
        text=[f"{v:.2f}" for v in t["half life"]], textposition="outside"))
    fig.update_layout(
        title=tr("Half-life of a price gap — red bars involve the reference market",
                 "عمر نصف فجوة السعر — الأعمدة الحمراء تضمّ السوق المرجعية"),
        xaxis_title=tr("periods", "الفترات"), template="plotly_white",
        height=110 + 38 * len(t), margin=dict(l=10, r=70, t=50, b=10),
        yaxis=dict(autorange="reversed"), showlegend=False)
    _chart(fig, "ag_in_hl", "ag_half_lives")


def _parity_chart(pb):
    r = np.asarray(pb["margin"], dtype=float)
    fig = go.Figure()
    fig.add_histogram(x=r, nbinsx=40, marker_color=PAL[0],
                      name=tr("arbitrage margin", "هامش المراجحة"))
    fig.add_vline(x=0.0, line_color=PAL[3], line_width=2,
                  annotation_text=tr("parity", "التعادل"))
    fig.update_layout(
        title=tr("The arbitrage margin: at parity, below it, or a profit left on the table",
                 "هامش المراجحة: عند التعادل، أو تحته، أو ربحٌ متروك"),
        xaxis_title=tr("p₂ − p₁ − transfer cost", "p₂ − p₁ − كلفة النقل"),
        template="plotly_white", height=350, showlegend=False,
        margin=dict(l=10, r=10, t=50, b=10))
    _chart(fig, "ag_in_pb", "ag_parity_bounds")


# ==========================================================
# tab 4 — marketing margins
# ==========================================================
def _tab_margins(expert: bool):
    st.subheader(tr("Marketing margins and the farmer's share",
                    "الهوامش التسويقية ونصيب المنتج"))
    if not expert:
        _teach(tr("Which margin model holds decides who bears a shock",
                  "أيُّ نموذجٍ للهامش يصحّ يُقرِّر مَن يحمل الصدمة"),
               tr("Under a constant **absolute** margin the chain takes a fixed amount, so the "
                  "farmer absorbs every proportional move in the retail price. Under a constant "
                  "**percentage** margin the two share it in fixed proportion. That is the "
                  "policy content of the table, and it is not visible in the average share — "
                  "which is the figure usually quoted.",
                  "تحت هامشٍ **مطلقٍ** ثابت تأخذ السلسلة مقداراً ثابتاً، فيمتصّ المنتجُ كل "
                  "حركةٍ نسبية في سعر التجزئة. وتحت هامشٍ **نسبيٍّ** ثابت يقتسمانها بنسبٍ "
                  "ثابتة. وذلك هو المضمون السياسيّ للجدول، ولا يَظهر في متوسّط النصيب — وهو "
                  "الرقم الذي يُنقَل عادةً."))
    farm, retail, d = _price_pair("mg")
    with guard():
        m = ag.margins(retail, farm, ("retail", "farm"))
        c = st.columns(4)
        c[0].metric(tr("Farmer's share", "نصيب المنتج"), f"{m['share'].mean():.2%}")
        c[1].metric(tr("Margin, % of retail", "الهامش، % من التجزئة"),
                    f"{100 * m['relative'].mean():.2f}%")
        c[2].metric(tr("Best margin model", "أفضل نموذج"), m["best model"].split(" (")[0])
        c[3].metric(tr("Identity gap", "فجوة المتطابقة"), f"{m['identity gap']:.1e}")
        _table(_flat(m["summary"]))
        _margin_chart(m, farm, retail)
        st.markdown("#### " + tr("Which model fits", "أيّ نموذجٍ يُطابق"))
        _table(_flat(m["models"]))
        _table(_flat(m["mixed"]))
        notes = _notes(m["note"])
        meth, refs = _methodology(
            "margins", share=float(m["share"].mean()), share_min=float(m["share"].min()),
            share_max=float(m["share"].max()), margin=float(m["margin"].mean()),
            rel=100 * float(m["relative"].mean()),
            markup=100 * float(np.nanmean(m["markup"])), identity_gap=m["identity gap"],
            best=m["best model"], const=float(m["mixed"]["coefficient"].iloc[0]),
            slope=float(m["mixed"]["coefficient"].iloc[1]),
            p_const=float(m["mixed"]["p"].iloc[0]), p_slope=float(m["mixed"]["p"].iloc[1]),
            negative=m["negative periods"], n=int(len(m["table"])),
            names=("retail", "farm"))
        insight(notes)
        _codes("margins", "mg")
        _exports({tr("Summary", "الموجز"): m["summary"],
                  tr("Models", "النماذج"): m["models"],
                  tr("Series", "السلسلة"): m["table"]},
                 "margins", "mg", meth, refs, notes,
                 tr("Marketing margins", "الهوامش التسويقية"))


def _margin_chart(m, farm, retail):
    cc = st.columns(2)
    t = np.arange(len(retail))
    with cc[0]:
        fig = go.Figure()
        fig.add_scatter(x=t, y=farm, name=tr("farm price", "سعر المزرعة"),
                        stackgroup="one", line=dict(width=0.5, color=PAL[3]))
        fig.add_scatter(x=t, y=m["margin"], name=tr("margin", "الهامش"),
                        stackgroup="one", line=dict(width=0.5, color=PAL[0]))
        fig.update_layout(title=tr("The retail price, split", "سعر التجزئة، مقسوماً"),
                          template="plotly_white", height=340,
                          margin=dict(l=10, r=10, t=50, b=10),
                          legend=dict(orientation="h", y=1.14))
        _chart(fig, "ag_mg_stack", "ag_margin_split")
    with cc[1]:
        fig = go.Figure()
        fig.add_scatter(x=retail, y=m["margin"], mode="markers",
                        marker=dict(size=6, color=PAL[0], opacity=0.65),
                        name=tr("observed", "المُشاهَد"))
        xs = np.linspace(float(retail.min()), float(retail.max()), 50)
        b = m["mixed"]["coefficient"].to_numpy(float)
        fig.add_scatter(x=xs, y=b[0] + b[1] * xs, mode="lines",
                        line=dict(color=PAL[3], width=2),
                        name=tr("mixed model", "النموذج المختلط"))
        fig.update_layout(title=tr("Does the margin move with the retail price?",
                                   "هل يتحرّك الهامش مع سعر التجزئة؟"),
                          xaxis_title=tr("retail price", "سعر التجزئة"),
                          yaxis_title=tr("margin", "الهامش"),
                          template="plotly_white", height=340,
                          margin=dict(l=10, r=10, t=50, b=10),
                          legend=dict(orientation="h", y=1.14))
        _chart(fig, "ag_mg_sc", "ag_margin_model")


# ==========================================================
# tab 5 — seasonality
# ==========================================================
def _tab_seasonality(expert: bool):
    st.subheader(tr("Seasonal price indices", "الأرقام القياسية الموسمية للأسعار"))
    if not expert:
        _teach(tr("Two tests people assume rather than run",
                  "اختباران يُفترضان ولا يُجريان"),
               tr("**Stable seasonality** asks whether there is a seasonal pattern at all, or "
                  "whether the apparent one is within what the irregular component would "
                  "produce anyway. **Moving seasonality** asks whether the pattern is the same "
                  "every year — because when it is not, a single set of indices is an average "
                  "of changing patterns and deseasonalising with it leaves structure behind.",
                  "**الموسمية المستقرّة** تسأل: هل يوجد نمطٌ موسميٌّ أصلاً، أم أن الظاهر "
                  "داخل ما يُنتجه العارضُ وحده؟ و**الموسمية المتحرّكة** تسأل: هل النمط نفسه "
                  "كل سنة؟ — فحين لا يكون، تكون مجموعةٌ واحدة من الأرقام وسطَ أنماطٍ متغيّرة، "
                  "وإزالةُ الموسمية بها تُبقي بنيةً وراءها."))
    which = st.radio(tr("Series", "السلسلة"), ["farm", "retail"], horizontal=True,
                     key="ag_se_which",
                     format_func=lambda k: tr("farm price", "سعر المزرعة") if k == "farm"
                     else tr("retail price", "سعر التجزئة"))
    period = st.selectbox(tr("Period", "الدورة"), [12, 4, 6], index=0, key="ag_se_period",
                          format_func=lambda s: tr(f"{s} (monthly)", f"{s} (شهري)") if s == 12
                          else tr(f"{s} (quarterly)", f"{s} (ربعي)") if s == 4
                          else tr(f"{s} (bimonthly)", f"{s} (كل شهرين)"))
    robust = st.checkbox(tr("Average the ratios by median (robust to one shocked year)",
                            "متوسِّط النسب بالوسيط (حصينٌ لسنةٍ مصدومة)"),
                         value=False, key="ag_se_robust")
    farm, retail, d = _price_pair("se")
    y = farm if which == "farm" else retail
    with guard():
        MONTHS = (["January", "February", "March", "April", "May", "June", "July", "August",
                   "September", "October", "November", "December"] if not is_ar() else
                  ["يناير", "فبراير", "مارس", "أبريل", "مايو", "يونيو", "يوليو", "أغسطس",
                   "سبتمبر", "أكتوبر", "نوفمبر", "ديسمبر"])
        labels = MONTHS if period == 12 else None
        r = ag.seasonal_index(y, period=period, robust=robust, labels=labels)
        c = st.columns(4)
        c[0].metric(tr("Peak", "القمّة"), str(r["peak"]),
                    delta=f"{100 * r['index'].max():.1f}", delta_color="off")
        c[1].metric(tr("Trough", "الحدّ الأدنى"), str(r["trough"]),
                    delta=f"{100 * r['index'].min():.1f}", delta_color="off")
        c[2].metric(tr("Stable seasonality p", "ق.احتمالية الموسمية المستقرّة"),
                    f"{r['stable p']:.2e}")
        c[3].metric(tr("Moving seasonality p", "ق.احتمالية الموسمية المتحرّكة"),
                    f"{r['moving p']:.4f}" if np.isfinite(r["moving p"]) else "—")
        _season_chart(r, y)
        _table(_flat(r["table"]))
        notes = _notes(r["note"] + d.get("note", []))
        meth, refs = _methodology(
            "seasonality", period=period, peak=str(r["peak"]), trough=str(r["trough"]),
            peak_val=100 * float(r["index"].max()), trough_val=100 * float(r["index"].min()),
            swing=100 * float(r["index"].max() - r["index"].min()),
            norm_gap=r["normalisation gap"], stable_F=r["stable F"], stable_p=r["stable p"],
            moving_F=r["moving F"], moving_p=r["moving p"], robust=robust)
        insight(notes)
        _codes("seasonality", "se")
        _exports({tr("Indices", "الأرقام"): r["table"]}, "seasonality", "se", meth, refs,
                 notes, tr("Seasonal indices", "الأرقام القياسية الموسمية"))


def _season_chart(r, y):
    cc = st.columns(2)
    with cc[0]:
        idx = 100 * np.asarray(r["index"], dtype=float)
        fig = go.Figure(go.Bar(
            x=list(r["labels"]), y=idx - 100,
            marker_color=[PAL[0] if v >= 100 else PAL[3] for v in idx],
            text=[f"{v:.1f}" for v in idx], textposition="outside"))
        fig.add_hline(y=0.0, line_color="#666")
        fig.update_layout(title=tr("Deviation from the annual average",
                                   "الانحراف عن المتوسّط السنوي"),
                          yaxis_title=tr("index − 100", "الرقم − 100"),
                          template="plotly_white", height=360, showlegend=False,
                          margin=dict(l=10, r=10, t=50, b=10))
        _chart(fig, "ag_se_idx", "ag_seasonal_index")
    with cc[1]:
        t = np.arange(len(y))
        fig = go.Figure()
        fig.add_scatter(x=t, y=y, name=tr("series", "السلسلة"),
                        line=dict(color=PAL[0], width=1.4))
        fig.add_scatter(x=t, y=r["moving average"], name=tr("centred moving average",
                                                            "المتوسّط المتحرّك المركزي"),
                        line=dict(color=PAL[3], width=2))
        fig.add_scatter(x=t, y=r["deseasonalised"], name=tr("deseasonalised", "منزوع الموسمية"),
                        line=dict(color="#888", width=1.2, dash="dot"))
        fig.update_layout(title=tr("What the moving average removes",
                                   "ما يُزيله المتوسّط المتحرّك"),
                          template="plotly_white", height=360,
                          margin=dict(l=10, r=10, t=50, b=10),
                          legend=dict(orientation="h", y=1.14))
        _chart(fig, "ag_se_ts", "ag_deseasonalised")


# ==========================================================
# tab 6 — parity prices and terms of trade
# ==========================================================
def _tab_parity(expert: bool):
    st.subheader(tr("Terms of trade and parity prices",
                    "معدّلات التبادل وأسعار التعادل"))
    if not expert:
        _teach(tr("Why a rise in received prices can be a fall in the terms of trade",
                  "لماذا يكون ارتفاع الأسعار المتلقّاة هبوطاً في معدّل التبادل"),
               tr("The terms of trade are the index of prices farmers **receive** divided by "
                  "the index of prices they **pay**. Both can rise while the ratio falls, and "
                  "that is the usual case. Both indices are fixed-basket, so the measure holds "
                  "the composition of what farmers sell and buy at its base-period shape — over "
                  "a decade the comparison is with a farm that no longer exists, which is why "
                  "the base period belongs in any sentence quoting the result.",
                  "معدّل التبادل هو رقم الأسعار التي **يتلقّاها** المزارعون مقسوماً على رقم "
                  "الأسعار التي **يدفعونها**. وقد يرتفعان معاً وتهبط النسبة، وهي الحالة "
                  "المعتادة. والرقمان كلاهما ثابتُ السلّة، فيُثبِّت المقياس تركيبَ ما يبيعه "
                  "المزارعون ويشترونه على شكله في فترة الأساس — وعلى عقدٍ تكون المقارنة مع "
                  "مزرعةٍ لم تَعُد قائمة، ولذلك تخصّ فترةُ الأساس أيّ جملةٍ تنقل النتيجة."))
    c1, c2, c3 = st.columns(3)
    gr = c1.slider(tr("Prices received grow by, % a year", "نموّ الأسعار المتلقّاة، % سنوياً"),
                   -5.0, 25.0, 7.0, 0.5, key="ag_pa_rec")
    gp = c2.slider(tr("Prices paid grow by, % a year", "نموّ الأسعار المدفوعة، % سنوياً"),
                   -5.0, 25.0, 10.5, 0.5, key="ag_pa_paid")
    yrs = c3.slider(tr("Years", "السنوات"), 5, 30, 15, key="ag_pa_years")
    base = st.slider(tr("Base year (index = 100)", "سنة الأساس (الرقم = 100)"),
                     0, int(yrs) - 1, 0, key="ag_pa_base")
    bp = st.number_input(tr("Base-period price of the commodity (for the parity price)",
                            "سعر السلعة في فترة الأساس (لسعر التعادل)"),
                         min_value=0.0, value=1150.0, step=50.0, key="ag_pa_bp")
    with guard():
        rng = np.random.default_rng(5)
        t = np.arange(int(yrs))
        rec = 100 * (1 + gr / 100) ** t * (1 + rng.normal(0, 0.012, t.size))
        paid = 100 * (1 + gp / 100) ** t * (1 + rng.normal(0, 0.009, t.size))
        labels = [str(1996 + int(i)) for i in t]
        r = ag.parity(rec, paid, base=int(base), labels=labels,
                      base_price=float(bp) if bp > 0 else None)
        tot = np.asarray(r["terms of trade"], dtype=float)
        c = st.columns(4)
        c[0].metric(tr("Terms of trade, latest", "معدّل التبادل، الأخير"),
                    f"{tot[-1]:.2f}",
                    delta=f"{tot[-1] - 100:+.2f}",
                    delta_color="normal" if tot[-1] >= 100 else "inverse")
        c[1].metric(tr("Received, change", "المتلقّاة، التغيُّر"),
                    f"{r['received index'][-1] - 100:+.2f}%")
        c[2].metric(tr("Paid, change", "المدفوعة، التغيُّر"),
                    f"{r['paid index'][-1] - 100:+.2f}%")
        c[3].metric(tr("Base reads", "الأساس يقرأ"), f"{tot[int(base)]:.6f}")
        _parity_ts_chart(r, labels, int(base))
        _table(_flat(r["table"]))
        notes = _notes(r["note"])
        worst = labels[int(np.argmin(tot))]
        meth, refs = _methodology(
            "parity", base_label=labels[int(base)], tot_end=float(tot[-1]),
            tot_min=float(tot.min()), worst=worst,
            rec_change=float(r["received index"][-1] - 100),
            paid_change=float(r["paid index"][-1] - 100),
            parity_price=float(r["table"]["parity price"].iloc[-1])
            if "parity price" in r["table"].columns else float("nan"),
            actual_pct=float(r["table"]["actual / parity %"].iloc[-1])
            if "actual / parity %" in r["table"].columns else float("nan"),
            has_parity="parity price" in r["table"].columns)
        insight(notes)
        _codes("parity", "pa")
        _exports({tr("Terms of trade", "معدّل التبادل"): r["table"]}, "parity", "pa",
                 meth, refs, notes, tr("Terms of trade", "معدّلات التبادل"))


def _parity_ts_chart(r, labels, base):
    fig = go.Figure()
    fig.add_scatter(x=labels, y=r["received index"], name=tr("prices received", "المتلقّاة"),
                    line=dict(color=PAL[0], width=2))
    fig.add_scatter(x=labels, y=r["paid index"], name=tr("prices paid", "المدفوعة"),
                    line=dict(color=PAL[3], width=2))
    fig.add_scatter(x=labels, y=r["terms of trade"], name=tr("terms of trade", "معدّل التبادل"),
                    line=dict(color="#222", width=2.4), yaxis="y2")
    fig.add_hline(y=100, line_dash="dot", line_color="#888")
    fig.update_layout(
        title=tr("Both indices can rise while the ratio between them falls",
                 "قد يرتفع الرقمان وتهبط النسبة بينهما"),
        yaxis_title=tr("index, base = 100", "الرقم، الأساس = 100"),
        yaxis2=dict(overlaying="y", side="right",
                    title=tr("terms of trade", "معدّل التبادل")),
        template="plotly_white", height=400, margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(orientation="h", y=1.12))
    _chart(fig, "ag_pa_ts", "ag_terms_of_trade")


# ==========================================================
# tab 7 — instability
# ==========================================================
def _tab_instability(expert: bool):
    st.subheader(tr("Instability indices", "مؤشّرات عدم الاستقرار"))
    if not expert:
        _teach(tr("A coefficient of variation on a trending series measures the trend",
                  "معامل الاختلاف على سلسلةٍ ذات اتجاه يقيس الاتجاه"),
               tr("A series growing steadily at 6% a year has a large coefficient of variation "
                  "and is perfectly stable. Quoting that CV as instability is among the "
                  "commonest errors in the applied literature. Cuddy-Della Valle removes the "
                  "trend first; Coppock works on growth rates, so a constant growth rate "
                  "contributes exactly zero. The gap between CV and the corrected index is the "
                  "part of the headline figure that was trend.",
                  "سلسلةٌ تنمو باطّرادٍ 6% سنوياً معامل اختلافها كبير وهي مستقرّةٌ تماماً. "
                  "ونقلُ ذلك المعامل عدمَ استقرارٍ من أشيع أخطاء المراجع التطبيقية. "
                  "فكادي-ديلا فالي يُزيل الاتجاه أولاً، وكوبوك يعمل على معدّلات النموّ فمعدّلٌ "
                  "ثابتٌ يُسهم بصفرٍ بالضبط. والفجوةُ بين المعامل والمؤشّر المُصحَّح هي الجزءُ "
                  "الذي كان اتجاهاً من الرقم المنشور."))
    trend = st.radio(tr("Trend to remove", "الاتجاه المُزال"),
                     ["linear", "exponential", "quadratic"], horizontal=True,
                     key="ag_is_trend",
                     format_func=lambda k: tr("linear", "خطّي") if k == "linear"
                     else tr("exponential (log-linear)", "أسّي (لوغاريتمي-خطّي)")
                     if k == "exponential" else tr("quadratic", "تربيعي"))
    with guard():
        d = fe.demo("wheat")
        frame = d["frame"]
        st.caption(tr("Edit the series or paste your own; the index is recomputed.",
                      "عدِّل السلسلة أو الصق سلسلتك؛ يُعاد حساب المؤشّر."))
        if "ag_is_df" not in st.session_state:
            st.session_state["ag_is_df"] = frame
        grid = st.data_editor(st.session_state["ag_is_df"], key="ag_is_ed",
                              use_container_width=True, height=260)
        grid = pd.DataFrame(grid).apply(pd.to_numeric, errors="coerce")
        pan = fe.instability_panel(grid, trend=trend)
        col = st.selectbox(tr("Series to detail", "سلسلةٌ للتفصيل"), list(pan["table"].index),
                           index=0, key="ag_is_col")
        r = fe.instability(grid[col].dropna().to_numpy(float), trend=trend)
        c = st.columns(4)
        c[0].metric(tr("Coefficient of variation", "معامل الاختلاف"), f"{r['cv']:.4f}%")
        c[1].metric(tr("Cuddy-Della Valle", "كادي-ديلا فالي"), f"{r['cdvi']:.4f}%",
                    delta=f"{r['cdvi'] - r['cv']:+.4f}", delta_color="off")
        c[2].metric(tr("Coppock", "كوبوك"),
                    f"{r['coppock']:.4f}%" if np.isfinite(r["coppock"]) else "—")
        c[3].metric(tr("Trend growth", "نموّ الاتجاه"),
                    f"{r['growth']:.2f}%" if np.isfinite(r["growth"]) else "—",
                    delta=tr(r["band"], {"low": "منخفض", "moderate": "متوسّط",
                                         "high": "مرتفع"}[r["band"]]), delta_color="off")
        _instab_chart(pan, r, grid[col].dropna(), col)
        _table(_flat(pan["table"]))
        _table(_flat(r["table"]))
        notes = _notes(r["note"] + pan["note"] + d.get("note", []))
        meth, refs = _methodology(
            "instability", n=r["n"], cv=r["cv"], cdvi=r["cdvi"], coppock=r["coppock"],
            adj_r2=r["adj r2"], growth=r["growth"], band=r["band"], trend=trend,
            changed=", ".join(pan["changed"]), n_changed=len(pan["changed"]),
            n_series=len(pan["table"]),
            worst=str(pan["table"]["Cuddy-Della Valle %"].idxmax()))
        insight(notes)
        _codes("instability", "is")
        _exports({tr("All series", "كل السلاسل"): pan["table"],
                  tr("Detail", "التفصيل"): r["table"]}, "instability", "is", meth, refs,
                 notes, tr("Instability indices", "مؤشّرات عدم الاستقرار"))


def _instab_chart(pan, r, series, col):
    cc = st.columns(2)
    with cc[0]:
        t = pan["table"]
        fig = go.Figure()
        fig.add_bar(y=list(t.index), x=t["CV %"], orientation="h",
                    name=tr("CV (trend included)", "معامل الاختلاف (بالاتجاه)"),
                    marker_color=PAL[1], opacity=0.55)
        fig.add_bar(y=list(t.index), x=t["Cuddy-Della Valle %"], orientation="h",
                    name=tr("Cuddy-Della Valle", "كادي-ديلا فالي"), marker_color=PAL[0])
        fig.update_layout(barmode="overlay",
                          title=tr("How much of the CV was trend",
                                   "كم كان من المعامل اتجاهاً"),
                          xaxis_title="%", template="plotly_white",
                          height=120 + 46 * len(t), margin=dict(l=10, r=10, t=50, b=10),
                          legend=dict(orientation="h", y=1.1),
                          yaxis=dict(autorange="reversed"))
        _chart(fig, "ag_is_bar", "ag_instability")
    with cc[1]:
        x = list(series.index)
        fig = go.Figure()
        fig.add_scatter(x=x, y=series.to_numpy(float), mode="lines+markers",
                        name=str(col), line=dict(color=PAL[0], width=2))
        fig.add_scatter(x=x, y=r["fitted"] if r["trend"] not in ("exponential", "log-linear",
                                                                 "loglinear")
                        else np.exp(r["fitted"]),
                        mode="lines", name=tr("trend", "الاتجاه"),
                        line=dict(color=PAL[3], width=2, dash="dash"))
        fig.update_layout(title=tr("The series and the trend removed from it",
                                   "السلسلة والاتجاه المُزال منها"),
                          template="plotly_white", height=120 + 46 * len(pan["table"]),
                          margin=dict(l=10, r=10, t=50, b=10),
                          legend=dict(orientation="h", y=1.1))
        _chart(fig, "ag_is_ts", "ag_instability_series")


# ==========================================================
# tab 8 — farm budgets
# ==========================================================
def _tab_budget(expert: bool):
    st.subheader(tr("Enterprise budgets and gross margins",
                    "الميزانيات المزرعية والهوامش الإجمالية"))
    if not expert:
        _teach(tr("Two break-evens, two questions",
                  "تعادلان، وسؤالان"),
               tr("The gross margin is gross output less **variable** costs, and it decides "
                  "whether to plant this crop this season — fixed costs are paid either way. "
                  "The net margin takes fixed costs off too, and it decides whether the farm is "
                  "viable. A cost in the wrong category changes one answer without changing the "
                  "other, and land rent or depreciation among the variable costs is the "
                  "commonest fault in a published budget.",
                  "الهامش الإجماليّ هو الإنتاج الإجماليّ ناقص التكاليف **المتغيّرة**، وهو "
                  "يُقرِّر زراعة هذا المحصول هذا الموسم — فالثابتة تُدفَع على أيّ حال. "
                  "والهامشُ الصافي يخصم الثابتة أيضاً، وهو يُقرِّر جدوى المزرعة. وتكلفةٌ في "
                  "الفئة الخطأ تُغيّر أحد الجوابين دون الآخر، وإيجارُ الأرض أو الإهلاك بين "
                  "التكاليف المتغيّرة أشيعُ خطأٍ في ميزانيةٍ منشورة."))
    d = fe.demo("budget")
    c1, c2, c3 = st.columns(3)
    y = c1.number_input(tr("Yield per unit", "الغلّة لكل وحدة"), min_value=0.0,
                        value=float(d["yield"]), step=0.5, key="ag_bu_y")
    p = c2.number_input(tr("Price per unit of yield", "السعر لكل وحدة غلّة"), min_value=0.0,
                        value=float(d["price"]), step=25.0, key="ag_bu_p")
    area = c3.number_input(tr("Area", "المساحة"), min_value=0.1, value=float(d["area"]),
                           step=0.5, key="ag_bu_a")
    byp = st.number_input(tr("By-product revenue per unit", "إيراد المنتج الثانوي لكل وحدة"),
                          min_value=0.0, value=float(d["byproduct"]), step=100.0,
                          key="ag_bu_b")
    cc = st.columns(2)
    with cc[0]:
        st.caption(tr("**Variable** costs — paid because this crop is grown",
                      "التكاليف **المتغيّرة** — تُدفَع لأن هذا المحصول يُزرَع"))
        if "ag_bu_vc" not in st.session_state:
            st.session_state["ag_bu_vc"] = pd.DataFrame(
                {tr("cost", "التكلفة"): list(d["variable"].values())},
                index=list(d["variable"]))
        vgrid = st.data_editor(st.session_state["ag_bu_vc"], key="ag_bu_ved",
                               use_container_width=True, num_rows="dynamic")
    with cc[1]:
        st.caption(tr("**Fixed** costs — paid regardless (rent, depreciation belong here)",
                      "التكاليف **الثابتة** — تُدفَع على أيّ حال (الإيجار والإهلاك هنا)"))
        if "ag_bu_fc" not in st.session_state:
            st.session_state["ag_bu_fc"] = pd.DataFrame(
                {tr("cost", "التكلفة"): list(d["fixed"].values())}, index=list(d["fixed"]))
        fgrid = st.data_editor(st.session_state["ag_bu_fc"], key="ag_bu_fed",
                               use_container_width=True, num_rows="dynamic")
    swing = st.slider(tr("Sensitivity range", "مدى الحساسية"), 0.05, 0.50, 0.25, 0.05,
                      key="ag_bu_sw")
    with guard():
        vc = {str(i): float(pd.to_numeric(v, errors="coerce") or 0.0)
              for i, v in zip(pd.DataFrame(vgrid).index,
                              pd.DataFrame(vgrid).iloc[:, 0])}
        fc = {str(i): float(pd.to_numeric(v, errors="coerce") or 0.0)
              for i, v in zip(pd.DataFrame(fgrid).index,
                              pd.DataFrame(fgrid).iloc[:, 0])}
        b = fe.budget(y, p, vc, fc, area=area, byproduct=byp, unit=d["unit"])
        s = fe.budget_sensitivity(b, swing=swing)
        c = st.columns(4)
        c[0].metric(tr("Gross margin", "الهامش الإجمالي"), f"{b['gross margin']:,.2f}")
        c[1].metric(tr("Net margin", "الهامش الصافي"), f"{b['net margin']:,.2f}")
        c[2].metric(tr("Break-even yield (total cost)", "غلّة التعادل (الكلّية)"),
                    f"{b['break-even yield (total)']:,.3f}")
        c[3].metric(tr("Substitution check", "فحص التعويض"), f"{b['substitution check']:.1e}")
        _table(_flat(b["statement"]), digits=2)
        _budget_chart(b, s)
        _table(_flat(b["ratios"]))
        _table(_flat(s["elasticities"]))
        if expert:
            with st.expander(tr("Partial budgeting", "الميزنة الجزئية")):
                _partial_budget_block()
        notes = _notes(b["note"] + s["note"] + d.get("note", []))
        meth, refs = _methodology(
            "budget", unit=d["unit"], area=area, gross=b["gross output"],
            tvc=b["total variable cost"], tfc=b["total fixed cost"], gm=b["gross margin"],
            nm=b["net margin"], be_yv=b["break-even yield (variable)"],
            be_yt=b["break-even yield (total)"], be_pv=b["break-even price (variable)"],
            be_pt=b["break-even price (total)"], check=b["substitution check"],
            yield_=y, bcr=float(b["ratios"].loc["benefit-cost ratio", "value"]),
            top_driver=s["ranking"][0],
            top_el=float(s["elasticities"].iloc[:, 0].loc[s["ranking"][0]]),
            yp_gap=s["yield price gap"])
        insight(notes)
        _codes("budget", "bu")
        _exports({tr("Budget", "الميزانية"): b["statement"],
                  tr("Ratios", "النسب"): b["ratios"],
                  tr("Sensitivity", "الحساسية"): s["table"]},
                 "budget", "bu", meth, refs, notes,
                 tr("Enterprise budget", "الميزانية المزرعية"))


def _partial_budget_block():
    c = st.columns(4)
    ar = c[0].number_input(tr("Added returns", "إيرادات مُضافة"), min_value=0.0, value=4200.0,
                           step=100.0, key="ag_pb_ar")
    rc = c[1].number_input(tr("Reduced costs", "تكاليف مُخفَّضة"), min_value=0.0, value=800.0,
                           step=100.0, key="ag_pb_rc")
    ac = c[2].number_input(tr("Added costs", "تكاليف مُضافة"), min_value=0.0, value=2100.0,
                           step=100.0, key="ag_pb_ac")
    rr = c[3].number_input(tr("Reduced returns", "إيرادات مُخفَّضة"), min_value=0.0,
                           value=350.0, step=100.0, key="ag_pb_rr")
    pb = fe.partial_budget(ar, rc, ac, rr)
    st.metric(tr("Net change", "التغيُّر الصافي"), f"{pb['net']:+,.2f}",
              delta=tr(f"gains ÷ losses = {pb['ratio']:.3f}",
                       f"المكاسب ÷ الخسائر = {pb['ratio']:.3f}"), delta_color="off")
    _table(_flat(pb["table"]), digits=2)
    _notes(pb["note"])


def _budget_chart(b, s):
    cc = st.columns(2)
    with cc[0]:
        vc = b["variable costs"]
        fc = b["fixed costs"]
        fig = go.Figure()
        fig.add_bar(x=[tr("gross output", "الإنتاج الإجمالي")], y=[b["gross output"]],
                    marker_color=PAL[0], name=tr("output", "الإنتاج"))
        for i, (k, v) in enumerate(list(vc.items())):
            fig.add_bar(x=[tr("variable cost", "تكلفة متغيّرة")], y=[v],
                        marker_color=PAL[(i % 3) + 1], name=str(k))
        for i, (k, v) in enumerate(list(fc.items())):
            fig.add_bar(x=[tr("fixed cost", "تكلفة ثابتة")], y=[v],
                        marker_color=["#9aa5b1", "#7b8794", "#616e7c"][i % 3], name=str(k))
        fig.update_layout(barmode="stack",
                          title=tr("Where the money goes", "إلى أين يذهب المال"),
                          template="plotly_white", height=400,
                          margin=dict(l=10, r=10, t=50, b=10),
                          legend=dict(orientation="h", y=-0.2, font=dict(size=9)))
        _chart(fig, "ag_bu_stack", "ag_budget_split")
    with cc[1]:
        t = s["table"]
        fig = go.Figure()
        for i, c in enumerate(t.columns):
            fig.add_scatter(x=list(t.index), y=t[c], mode="lines+markers", name=str(c),
                            line=dict(color=PAL[i % len(PAL)], width=2))
        fig.add_hline(y=0.0, line_dash="dot", line_color="#666",
                      annotation_text=tr("break-even", "التعادل"))
        fig.update_layout(title=tr("The yield and price lines coincide exactly — output is "
                                   "their product",
                                   "خطّا الغلّة والسعر يتطابقان تماماً — فالناتج حاصلُ ضربهما"),
                          yaxis_title=tr("net margin", "الهامش الصافي"),
                          template="plotly_white", height=400,
                          margin=dict(l=10, r=10, t=60, b=10),
                          legend=dict(orientation="h", y=1.1))
        _chart(fig, "ag_bu_sens", "ag_budget_sensitivity")


# ==========================================================
# the wing
# ==========================================================
def render_agmarkets():
    st.title("🌾 " + tr("Agricultural Markets & Farm Economics",
                        "الأسواق الزراعية واقتصاد المزرعة"))
    st.caption(tr("How a price at one end of a chain reaches the other, and what the farm keeps.",
                  "كيف يصل سعرٌ من طرف السلسلة إلى طرفها الآخر، وما تبقيه المزرعة."))
    expert = st.toggle(tr("Expert mode", "وضع الخبير"), value=False, key="ag_expert",
                       help=tr("Hides the explanations and shows the bootstrap distributions "
                               "and partial budgeting.",
                               "يُخفي الشروح ويُظهر توزيعات التمهيد والميزنة الجزئية."))
    tabs = st.tabs([
        tr("Price transmission", "انتقال الأسعار"),
        tr("Threshold cointegration", "التكامل العتبي"),
        tr("Market integration", "تكامل الأسواق"),
        tr("Marketing margins", "الهوامش التسويقية"),
        tr("Seasonality", "الموسمية"),
        tr("Terms of trade", "معدّل التبادل"),
        tr("Instability", "عدم الاستقرار"),
        tr("Farm budgets", "الميزانيات المزرعية"),
    ])
    for tab, fn in zip(tabs, (_tab_transmission, _tab_threshold, _tab_integration,
                              _tab_margins, _tab_seasonality, _tab_parity,
                              _tab_instability, _tab_budget)):
        with tab:
            fn(expert)
