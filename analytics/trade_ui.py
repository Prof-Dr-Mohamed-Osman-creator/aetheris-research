# ==========================================
# Aetheris Research - International Trade & Open Economy (UI) — v2.5, Catalogue §2.4
# ==========================================
"""The trade wing: gravity, revealed advantage, concentration and the open economy."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analytics import gravity as gv
from analytics import openecon as oe
from analytics import reg_report as rp
from analytics import trade_report as tdr
from analytics import tradeindex as ti
from analytics.doe_ui import PAL, _chart, _lang, _table
from core.utils import excel_download, guard, insight, is_ar, tr

SECTORS_EN = ["cereals", "fruit & vegetables", "cotton & textiles", "processed food",
              "chemicals", "machinery", "petroleum", "other manufactures"]
SECTORS_AR = ["الحبوب", "الفاكهة والخضر", "القطن والمنسوجات", "الأغذية المصنّعة",
              "الكيماويات", "الآلات", "البترول", "مصنوعات أخرى"]


def _sectors():
    return SECTORS_AR if is_ar() else SECTORS_EN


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
    meth, refs = tdr.methodology(topic, _lang(), **kw)
    with st.expander(tr("📝 Methodology paragraph & references", "📝 فقرة المنهجية والمراجع")):
        st.markdown(meth)
        st.markdown("**" + tr("References", "المراجع") + "**")
        for r in refs:
            st.markdown(f"- {r}")
    return meth, refs


def _codes(topic, key):
    with st.expander(tr("💻 Reproduction code", "💻 كود إعادة الإنتاج")):
        bank = tdr.code(topic)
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
def _basket(key: str):
    """A country's exports, imports and the world's, by sector — editable."""
    nm = _sectors()
    if f"{key}_b" not in st.session_state:
        st.session_state[f"{key}_b"] = pd.DataFrame({
            tr("exports", "الصادرات"): [1850., 2400., 1320., 980., 540., 310., 2100., 620.],
            tr("imports", "الواردات"): [3100., 410., 760., 1240., 1890., 3400., 450., 1580.],
            tr("world exports", "صادرات العالم"):
                [142000., 98000., 61000., 155000., 310000., 980000., 420000., 540000.],
            tr("world imports", "واردات العالم"):
                [139000., 96000., 60000., 152000., 305000., 965000., 415000., 532000.],
        }, index=nm)
    st.caption(tr("Edit the basket or paste your own; every index is recomputed.",
                  "عدِّل السلّة أو الصق سلّتك؛ تُعاد كل المؤشّرات."))
    g = st.data_editor(st.session_state[f"{key}_b"], key=f"{key}_ed",
                       use_container_width=True, height=330)
    g = pd.DataFrame(g).apply(pd.to_numeric, errors="coerce").fillna(0.0)
    return (g.iloc[:, 0].to_numpy(float), g.iloc[:, 1].to_numpy(float),
            g.iloc[:, 2].to_numpy(float), g.iloc[:, 3].to_numpy(float),
            [str(i) for i in g.index])


# ==========================================================
# tab 1 — the gravity model
# ==========================================================
def _tab_gravity(expert: bool):
    st.subheader(tr("The gravity model (PPML with multilateral fixed effects)",
                    "نموذج الجاذبية (PPML بآثارٍ ثابتةٍ متعدّدة الأطراف)"))
    if not expert:
        _teach(tr("Three things that went wrong for thirty years",
                  "ثلاثة أشياء كانت تُفعَل خطأً ثلاثين سنة"),
               tr("**Logs are biased, not just inefficient**: trade data are heteroskedastic "
                  "and E[ln y] ≠ ln E[y], so the log-linear model estimates a different "
                  "parameter from the one it claims to. **Logs drop the zeros**, and a pair "
                  "that trades nothing is the strongest evidence about trade costs in the "
                  "sample. And **gravity needs exporter-time and importer-time fixed effects**, "
                  "because the structural derivation puts a multilateral resistance term in the "
                  "equation and the fixed effects stand in for it.",
                  "**اللوغاريتم منحازٌ لا غير كفؤ فقط**: فبيانات التجارة غير متجانسة التباين "
                  "وE[ln y] ≠ ln E[y]، فالنموذج اللوغاريتمي يُقدِّر معلمةً غير التي يدّعيها. "
                  "و**اللوغاريتم يُسقِط الأصفار**، وزوجٌ لا يتبادل شيئاً هو أقوى دليلٍ في "
                  "العيّنة على تكاليف التجارة. و**الجاذبية تحتاج آثاراً ثابتةً للمُصدِّر-الزمن "
                  "والمُستورِد-الزمن**، لأن الاستنباط البنائي يضع حدَّ مقاومةٍ متعدّدة الأطراف "
                  "في المعادلة والآثار الثابتة تقوم مقامه."))
    c1, c2 = st.columns(2)
    kind = c1.selectbox(tr("Data", "البيانات"), ["panel", "heteroskedastic"], index=0,
                        key="gv_kind",
                        format_func=lambda k: tr("Gravity panel (Poisson noise)",
                                                 "لوحة جاذبية (ضجيج بواسون)") if k == "panel"
                        else tr("Heteroskedastic (the log model is biased)",
                                "غير متجانسة التباين (النموذج اللوغاريتمي منحاز)"))
    nc = c2.slider(tr("Countries", "البلدان"), 10, 30, 22, key="gv_nc")
    ny = st.slider(tr("Years", "السنوات"), 2, 8, 5, key="gv_ny")
    fe_choice = st.multiselect(
        tr("Fixed effects", "الآثار الثابتة"),
        ["exporter_year", "importer_year", "pair"],
        default=["exporter_year", "importer_year"], key="gv_fe",
        format_func=lambda k: {"exporter_year": tr("exporter × year", "المُصدِّر × السنة"),
                               "importer_year": tr("importer × year", "المُستورِد × السنة"),
                               "pair": tr("country pair", "زوج البلدان")}[k])
    clus = st.checkbox(tr("Cluster the standard errors on the pair",
                          "جمِّع الأخطاء المعيارية على الزوج"), value=True, key="gv_cl")
    with guard():
        d = gv.demo(kind, n_countries=nc, n_years=ny)
        data = d["data"]
        xs = ["ldist", "rta", "border"]
        if "pair" in fe_choice:
            # A pair fixed effect absorbs everything constant within the pair, so distance and
            # contiguity are not estimable alongside it — not imprecise, absent. The engine
            # refuses them by name; here they are dropped and the reason is shown, because the
            # point of offering the option is to make the identification visible.
            keep = [v for v in xs
                    if data.groupby("pair")[v].nunique(dropna=False).gt(1).any()]
            dropped = [v for v in xs if v not in keep]
            if dropped:
                st.warning(tr(
                    f"**{', '.join(dropped)} dropped.** A pair fixed effect absorbs every "
                    f"characteristic that is constant within the pair, so these coefficients "
                    f"are not estimable at all alongside it. With pair effects the agreement "
                    f"effect is identified from the "
                    f"{int(data.groupby('pair')['rta'].nunique().gt(1).sum())} pairs whose "
                    f"agreement switched on during the panel, and from nothing else.",
                    f"**أُسقِط {', '.join(dropped)}.** فالأثر الثابت للزوج يمتصّ كل خاصّيةٍ "
                    f"ثابتةٍ داخل الزوج، فهذه المعاملات غير قابلةٍ للتقدير أصلاً بوجوده. "
                    f"وبآثار الزوج يُحدَّد أثرُ الاتفاقية من "
                    f"{int(data.groupby('pair')['rta'].nunique().gt(1).sum())} زوجاً دخلت "
                    f"اتفاقيتها حيّز النفاذ خلال اللوحة، ومن لا شيءٍ غيرها."))
            xs = keep or ["rta"]
        r = gv.ppml(data, "trade", xs, fe_choice,
                    cluster="pair" if clus else None)
        c = st.columns(4)
        c[0].metric(tr("Observations", "المشاهدات"), f"{r['n']:,}")
        c[1].metric(tr("Zero flows kept", "التدفّقات الصفرية المُبقاة"),
                    f"{r['zeros']:,}", delta=f"{100 * r['zeros'] / r['n']:.1f}%",
                    delta_color="off")
        worst_add = max(r["adding up"].values()) if r["adding up"] else r["total gap"]
        c[2].metric(tr("Adding-up gap (exact property)", "فجوة الجمع (خاصّية تامّة)"),
                    f"{worst_add:.2e}")
        c[3].metric(tr("Iterations", "التكرارات"), f"{r['iterations']}",
                    delta=tr("converged", "تقارب") if r["converged"]
                    else tr("did NOT converge", "لم يتقارب"),
                    delta_color="normal" if r["converged"] else "inverse")
        _table(_flat(r["table"]))
        _gravity_chart(r, d)
        if expert:
            with st.expander(tr("Trade effects and the distance elasticity",
                                "آثار التجارة ومرونة المسافة")):
                notes_x = []
                if "rta" in r["names"]:
                    notes_x += gv.trade_effect(r, "rta")["note"]
                if "ldist" in r["names"]:
                    notes_x += gv.distance_elasticity(r, "ldist")["note"]
                _notes(notes_x)
        notes = _notes(r["note"] + d["note"])
        rta_i = r["names"].index("rta") if "rta" in r["names"] else None
        meth, refs = _methodology(
            "gravity", n=r["n"], k=r["k"], fe=", ".join(r["fe"]) or "none",
            nfe=len(r["fe"]), iters=r["iterations"], converged=r["converged"],
            zeros=r["zeros"], zero_pct=100 * r["zeros"] / max(r["n"], 1),
            adding=worst_add, clusters=r["clusters"], cluster=r["cluster"] or "",
            ldist=float(r["beta"][r["names"].index("ldist")])
            if "ldist" in r["names"] else float("nan"),
            ldist_se=float(r["se"][r["names"].index("ldist")])
            if "ldist" in r["names"] else float("nan"),
            rta=float(r["beta"][rta_i]) if rta_i is not None else float("nan"),
            rta_effect=100 * np.expm1(r["beta"][rta_i]) if rta_i is not None
            else float("nan"), absorb=r["absorb passes"])
        insight(notes)
        _codes("gravity", "gv")
        _exports({tr("Coefficients", "المعاملات"): r["table"]}, "gravity", "gv", meth, refs,
                 notes, tr("The gravity model", "نموذج الجاذبية"))


def _gravity_chart(r, d):
    cc = st.columns(2)
    truth = d.get("truth", {})
    with cc[0]:
        fig = go.Figure()
        b = np.asarray(r["beta"], dtype=float)
        se = np.asarray(r["se"], dtype=float)
        fig.add_bar(x=list(r["names"]), y=b, marker_color=PAL[0],
                    error_y=dict(type="data", array=1.96 * se, visible=True,
                                 color="#444", thickness=1.4),
                    name=tr("PPML estimate", "تقدير PPML"))
        if truth:
            fig.add_scatter(x=list(r["names"]),
                            y=[truth.get(n, np.nan) for n in r["names"]],
                            mode="markers", marker=dict(symbol="diamond", size=14,
                                                        color=PAL[3]),
                            name=tr("value used to generate the data",
                                    "القيمة المُستخدَمة في توليد البيانات"))
        fig.add_hline(y=0.0, line_color="#888")
        fig.update_layout(title=tr("Estimates against the coefficients that generated the data",
                                   "التقديرات أمام المعاملات التي ولّدت البيانات"),
                          template="plotly_white", height=380,
                          margin=dict(l=10, r=10, t=50, b=10),
                          legend=dict(orientation="h", y=1.14))
        _chart(fig, "gv_coef", "trade_gravity_coefficients")
    with cc[1]:
        y = np.asarray(r["y"], dtype=float)
        mu = np.asarray(r["fitted"], dtype=float)
        fig = go.Figure()
        fig.add_scatter(x=mu, y=y, mode="markers",
                        marker=dict(size=4, color=PAL[0], opacity=0.35),
                        name=tr("observations", "المشاهدات"))
        zm = y <= 0
        if zm.any():
            fig.add_scatter(x=mu[zm], y=y[zm], mode="markers",
                            marker=dict(size=6, color=PAL[3], opacity=0.8),
                            name=tr("zero flows (a log model deletes these)",
                                    "تدفّقات صفرية (يحذفها النموذج اللوغاريتمي)"))
        lim = float(max(mu.max(), y.max())) if y.size else 1.0
        fig.add_scatter(x=[0, lim], y=[0, lim], mode="lines",
                        line=dict(color="#888", dash="dot"), showlegend=False)
        fig.update_layout(title=tr("Fitted against actual, with the zeros marked",
                                   "المُقدَّر أمام الفعلي، والأصفار مُعلَّمة"),
                          xaxis_title=tr("fitted", "المُقدَّر"),
                          yaxis_title=tr("actual", "الفعلي"),
                          template="plotly_white", height=380,
                          margin=dict(l=10, r=10, t=50, b=10),
                          legend=dict(orientation="h", y=1.14))
        _chart(fig, "gv_fit", "trade_gravity_fit")


# ==========================================================
# tab 2 — PPML against the log-linear model
# ==========================================================
def _tab_comparison(expert: bool):
    st.subheader(tr("PPML against the log-linear model", "PPML أمام النموذج اللوغاريتمي"))
    if not expert:
        _teach(tr("The comparison is the argument", "المقارنة هي الحجّة"),
               tr("Running both on the same data shows two things at once: how many "
                  "observations the log specification deletes, and how far its coefficients "
                  "move. Neither is visible from a paper that reports only one of them. On the "
                  "heteroskedastic data the log model's bias can be worked out in advance from "
                  "the generating process, so this tab checks a prediction rather than "
                  "displaying two numbers.",
                  "تقديرُ النموذجين على البيانات نفسها يُظهر شيئين معاً: كم مشاهدةً يحذف "
                  "النموذج اللوغاريتمي، وكم تتحرّك معاملاته. ولا يَظهر أيٌّ منهما في بحثٍ "
                  "يَنقل أحدهما وحده. وعلى البيانات غير متجانسة التباين يمكن استنباط انحياز "
                  "النموذج اللوغاريتمي سلفاً من المولِّد، فيفحص هذا التبويب تنبّؤاً لا "
                  "يعرض رقمين."))
    kind = st.radio(tr("Data", "البيانات"), ["heteroskedastic", "panel"], horizontal=True,
                    key="cm_kind",
                    format_func=lambda k: tr("Heteroskedastic (bias derivable in advance)",
                                             "غير متجانسة (الانحياز مُستنبَطٌ سلفاً)")
                    if k == "heteroskedastic" else tr("Gravity panel with zeros",
                                                      "لوحة جاذبية بأصفار"))
    with guard():
        d = gv.demo(kind, n_countries=20, n_years=4)
        r = gv.compare(d["data"], "trade", ["ldist", "rta", "border"],
                       ["exporter_year", "importer_year"], cluster="pair")
        t = r["table"]
        c = st.columns(4)
        c[0].metric(tr("PPML observations", "مشاهدات PPML"), f"{r['ppml']['n']:,}")
        c[1].metric(tr("Log model observations", "مشاهدات اللوغاريتمي"),
                    f"{r['ols']['n']:,}",
                    delta=tr(f"−{r['ols']['dropped']:,} dropped",
                             f"−{r['ols']['dropped']:,} مُسقَطة"), delta_color="inverse")
        worst = t["difference in PPML s.e."].abs().idxmax()
        c[2].metric(tr("Largest disagreement", "أكبر اختلاف"), str(worst))
        c[3].metric(tr("Gap, in PPML standard errors", "الفارق بالأخطاء المعيارية"),
                    f"{abs(float(t.loc[worst, 'difference in PPML s.e.'])):.2f}")
        _table(_flat(t))
        _compare_chart(t, d)
        notes = _notes(r["note"] + d["note"])
        meth, refs = _methodology(
            "comparison", ppml=float(t.loc[worst, "PPML"]),
            ols=float(t.loc[worst, "log-linear OLS"]),
            diff=float(t.loc[worst, "difference"]),
            diff_se=float(t.loc[worst, "difference in PPML s.e."]), worst=str(worst),
            dropped=r["ols"]["dropped"], n_ppml=r["ppml"]["n"], n_ols=r["ols"]["n"],
            predicted=-0.055, has_prediction=kind == "heteroskedastic")
        insight(notes)
        _codes("comparison", "cm")
        _exports({tr("Comparison", "المقارنة"): t}, "ppml_vs_ols", "cm", meth, refs, notes,
                 tr("PPML against log-linear OLS", "PPML أمام المربّعات الصغرى اللوغاريتمية"))


def _compare_chart(t, d):
    truth = d.get("truth", {})
    fig = go.Figure()
    fig.add_bar(x=list(t.index), y=t["PPML"], name="PPML", marker_color=PAL[0],
                error_y=dict(type="data", array=1.96 * t["PPML s.e."], visible=True,
                             color="#444", thickness=1.3))
    fig.add_bar(x=list(t.index), y=t["log-linear OLS"],
                name=tr("log-linear OLS", "المربّعات الصغرى اللوغاريتمية"),
                marker_color=PAL[1],
                error_y=dict(type="data", array=1.96 * t["OLS s.e."], visible=True,
                             color="#444", thickness=1.3))
    if truth:
        fig.add_scatter(x=list(t.index), y=[truth.get(n, np.nan) for n in t.index],
                        mode="markers",
                        marker=dict(symbol="diamond", size=15, color=PAL[3]),
                        name=tr("the value that generated the data",
                                "القيمة التي ولّدت البيانات"))
    fig.add_hline(y=0.0, line_color="#888")
    fig.update_layout(barmode="group",
                      title=tr("The same data, two estimators, and the truth",
                               "البيانات نفسها، مُقدِّران، والحقيقة"),
                      template="plotly_white", height=420,
                      margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", y=1.12))
    _chart(fig, "cm_bar", "trade_ppml_vs_ols")


# ==========================================================
# tab 3 — revealed comparative advantage
# ==========================================================
def _tab_advantage(expert: bool):
    st.subheader(tr("Revealed comparative advantage", "الميزة النسبية الظاهرة"))
    if not expert:
        _teach(tr("What the index does and does not reveal",
                  "ما يكشفه المؤشّر وما لا يكشفه"),
               tr("Balassa's index compares a sector's share of a country's exports with its "
                  "share of world exports. A value above one says the country exports more of "
                  "that sector than the world average. **It is revealed specialisation, not "
                  "comparative advantage** — comparative advantage is about autarky prices and "
                  "no observed flow can reveal those. A high index is equally consistent with "
                  "genuine productivity, with an export subsidy, with a quota on a competitor "
                  "and with the exchange rate.",
                  "يقارن مؤشّر بالاسا نصيبَ قطاعٍ من صادرات البلد بنصيبه من صادرات العالم. "
                  "وقيمةٌ فوق الواحد تعني أن البلد يُصدِّر من ذلك القطاع أكثر من متوسّط العالم. "
                  "**وهو تخصُّصٌ ظاهرٌ لا ميزةٌ نسبية** — فالميزة النسبية عن أسعار الاكتفاء "
                  "الذاتي ولا يكشف تلك الأسعارَ تدفُّقٌ مُشاهَد. وارتفاعُ المؤشّر يتّسق تماماً "
                  "مع إنتاجيةٍ حقيقية، ومع دعمِ صادرات، ومع حصّةٍ على منافس، ومع سعر الصرف."))
    e, m, we, wm = _basket("adv")[:4]
    nm = [str(i) for i in st.session_state["adv_b"].index]
    with guard():
        r = ti.rca(e, we, labels=nm)
        lf = ti.lafay(e, m, labels=nm)
        vr = ti.vollrath(e, m, we, wm, labels=nm)
        c = st.columns(4)
        c[0].metric(tr("Sectors with Balassa > 1", "قطاعات بالاسا > 1"),
                    f"{r['specialised']}")
        top = r["table"].index[int(np.argmax(r["balassa"]))]
        c[1].metric(tr("Strongest sector", "أقوى قطاع"), str(top))
        c[2].metric(tr("RSCA stays inside [−1, 1]", "RSCA داخل [−1، 1]"),
                    f"{r['rsca bound']:.7f}")
        c[3].metric(tr("Lafay sums to zero", "لافاي يجمع إلى صفر"),
                    f"{abs(float(lf['sum'])):.2e}")
        tabs = st.tabs([tr("Balassa & RSCA", "بالاسا وRSCA"),
                        tr("Lafay (net trade)", "لافاي (التجارة الصافية)"),
                        tr("Vollrath", "فولراث")])
        with tabs[0]:
            _table(_flat(r["table"]))
        with tabs[1]:
            _table(_flat(lf["table"]))
        with tabs[2]:
            _table(_flat(vr["table"]))
        _advantage_chart(r, lf)
        notes = _notes(r["note"] + lf["note"] + vr["note"])
        meth, refs = _methodology(
            "advantage", n=len(nm), specialised=r["specialised"], top=str(top),
            top_value=float(np.max(r["balassa"])), bound=r["rsca bound"],
            lafay_sum=float(lf["sum"]), overall=lf["overall balance"],
            rta_top=str(vr["table"].index[int(np.nanargmax(vr["rta"]))]))
        insight(notes)
        _codes("advantage", "adv")
        _exports({tr("Balassa & RSCA", "بالاسا وRSCA"): r["table"],
                  tr("Lafay", "لافاي"): lf["table"], tr("Vollrath", "فولراث"): vr["table"]},
                 "revealed_advantage", "adv", meth, refs, notes,
                 tr("Revealed comparative advantage", "الميزة النسبية الظاهرة"))


def _advantage_chart(r, lf):
    cc = st.columns(2)
    nm = list(r["table"].index)
    with cc[0]:
        rsca = np.asarray(r["rsca"], dtype=float)
        order = np.argsort(rsca)
        fig = go.Figure()
        fig.add_bar(x=rsca[order], y=[nm[i] for i in order], orientation="h",
                    marker_color=[PAL[0] if v > 0 else PAL[3] for v in rsca[order]])
        fig.add_vline(x=0.0, line_color="#444")
        fig.update_layout(title=tr("RSCA — symmetric about zero, bounded in [−1, 1]",
                                   "RSCA — متناظرٌ حول الصفر ومحصورٌ في [−1، 1]"),
                          xaxis_range=[-1.05, 1.05], template="plotly_white", height=420,
                          margin=dict(l=10, r=10, t=50, b=10), showlegend=False)
        _chart(fig, "adv_rsca", "trade_rsca")
    with cc[1]:
        fig = go.Figure()
        fig.add_scatter(x=np.asarray(r["balassa"], dtype=float),
                        y=np.asarray(lf["index"], dtype=float), mode="markers+text",
                        text=nm, textposition="top center",
                        marker=dict(size=12, color=PAL[0]), showlegend=False)
        fig.add_vline(x=1.0, line_color="#888", line_dash="dot")
        fig.add_hline(y=0.0, line_color="#888", line_dash="dot")
        fig.update_layout(title=tr("Gross advantage against net: where they disagree",
                                   "الميزة الإجمالية أمام الصافية: حيث يختلفان"),
                          xaxis_title=tr("Balassa (gross exports)", "بالاسا (صادرات إجمالية)"),
                          yaxis_title=tr("Lafay (net trade)", "لافاي (تجارة صافية)"),
                          template="plotly_white", height=420,
                          margin=dict(l=10, r=10, t=50, b=10))
        _chart(fig, "adv_scatter", "trade_gross_vs_net")
    st.caption(tr("A sector in the lower-right quadrant has a Balassa index above one while "
                  "its net trade is in deficit — heavy two-way trade, which the gross index "
                  "cannot see and the Lafay index can.",
                  "قطاعٌ في الربع الأيمن الأسفل مؤشّرُ بالاسا فيه فوق الواحد وتجارتُه الصافية "
                  "في عجز — تجارةٌ ثنائيةٌ كثيفة لا يراها المؤشّر الإجمالي ويراها لافاي."))


# ==========================================================
# tab 4 — intra-industry trade
# ==========================================================
def _tab_iit(expert: bool):
    st.subheader(tr("Intra-industry trade", "التجارة البينية"))
    if not expert:
        _teach(tr("Two-way trade, and the growth in it",
                  "التجارة ثنائية الاتجاه، والنموّ فيها"),
               tr("The Grubel-Lloyd index asks how much of a sector's trade is two-way. "
                  "A country importing and exporting equal amounts of machinery scores 1; one "
                  "that only exports scores 0. The **aggregate is the trade-weighted mean** of "
                  "the sector indices, not the simple mean — a common slip that overweights "
                  "small sectors. Brülhart's marginal index asks the question that matters for "
                  "adjustment: of the trade that appeared between two dates, how much was "
                  "two-way?",
                  "يسأل مؤشّر غروبل-لويد كم من تجارة القطاع ثنائية الاتجاه. فبلدٌ يستورد "
                  "ويُصدِّر كمياتٍ متساوية من الآلات يحصل على 1، ومن يُصدِّر فقط يحصل على 0. "
                  "و**الكلّي هو المتوسّط الموزون بالتجارة** لا المتوسّط البسيط — وهي زلّةٌ "
                  "شائعة تُثقِل القطاعات الصغيرة. ويسأل مؤشّر برولهارت الحدّي السؤالَ الذي "
                  "يَهُمّ للتكيُّف: من التجارة التي ظهرت بين تاريخين، كم كانت ثنائية الاتجاه؟"))
    e, m, we, wm = _basket("iit")[:4]
    nm = [str(i) for i in st.session_state["iit_b"].index]
    growth = st.slider(tr("Export growth over the period (%)", "نموّ الصادرات خلال الفترة (%)"),
                       -20, 120, 45, key="iit_g") / 100.0
    oneway = st.slider(tr("Share of the growth that is one-way (%)",
                          "نصيب النموّ أحاديّ الاتجاه (%)"), 0, 100, 70, key="iit_ow") / 100.0
    with guard():
        gl = ti.grubel_lloyd(e, m, labels=nm)
        rg = np.random.default_rng(11)
        e1 = e * (1 + growth)
        m1 = m * (1 + growth * (1 - oneway) * (0.6 + 0.8 * rg.random(len(m))))
        mg = ti.marginal_iit(e, m, e1, m1, labels=nm)
        sim = ti.export_similarity(e, we, labels=nm)
        c = st.columns(4)
        c[0].metric(tr("Aggregate (trade-weighted)", "الكلّي (موزون بالتجارة)"),
                    f"{gl['aggregate']:.4f}")
        c[1].metric(tr("Unweighted mean", "المتوسّط غير الموزون"),
                    f"{gl['unweighted mean']:.4f}",
                    delta=f"{gl['unweighted mean'] - gl['aggregate']:+.4f}", delta_color="off")
        c[2].metric(tr("Marginal IIT", "التجارة البينية الحدّية"), f"{mg['aggregate']:.4f}")
        c[3].metric(tr("Bound violation", "خرق الحدّ"), f"{gl['bound violation']:.2e}")
        tabs = st.tabs([tr("Grubel-Lloyd", "غروبل-لويد"),
                        tr("Marginal (Brülhart)", "الحدّية (برولهارت)")])
        with tabs[0]:
            _table(_flat(gl["table"]))
        with tabs[1]:
            _table(_flat(mg["table"]))
        _iit_chart(gl, mg)
        notes = _notes(gl["note"] + mg["note"] + sim["note"])
        meth, refs = _methodology(
            "iit", aggregate=gl["aggregate"], unweighted=gl["unweighted mean"],
            bound=max(gl["bound violation"], mg["bound violation"]),
            marginal=mg["aggregate"], static_end=mg["static end"],
            top=str(gl["table"].index[int(np.argmax(gl["gl"]))]), sectors=len(nm),
            similarity=sim["index"], has_marginal=True)
        insight(notes)
        _codes("iit", "iit")
        _exports({tr("Grubel-Lloyd", "غروبل-لويد"): gl["table"],
                  tr("Marginal", "الحدّية"): mg["table"]},
                 "intra_industry_trade", "iit", meth, refs, notes,
                 tr("Intra-industry trade", "التجارة البينية"))


def _iit_chart(gl, mg):
    nm = list(gl["table"].index)
    fig = go.Figure()
    fig.add_bar(x=nm, y=np.asarray(gl["gl"], dtype=float),
                name=tr("static (Grubel-Lloyd)", "ساكن (غروبل-لويد)"), marker_color=PAL[0])
    fig.add_bar(x=nm, y=np.asarray(mg["marginal"], dtype=float),
                name=tr("marginal (Brülhart)", "حدّي (برولهارت)"), marker_color=PAL[1])
    fig.add_hline(y=float(gl["aggregate"]), line_color=PAL[3], line_dash="dash",
                  annotation_text=tr("aggregate, trade-weighted", "الكلّي الموزون بالتجارة"))
    fig.update_layout(barmode="group", yaxis_range=[0, 1.02],
                      title=tr("The stock of two-way trade against the growth in it",
                               "مخزون التجارة ثنائية الاتجاه أمام النموّ فيها"),
                      template="plotly_white", height=430,
                      margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", y=1.12))
    _chart(fig, "iit_bar", "trade_intra_industry")
    st.caption(tr("A sector where the static index is high and the marginal index is low is "
                  "one whose two-way trade is a legacy: all of its recent growth is one-way, "
                  "and adjustment costs follow the growth rather than the stock.",
                  "قطاعٌ مؤشّرُه الساكن مرتفع والحدّيُّ منخفض تجارتُه الثنائية إرثٌ: فكلُّ "
                  "نموّه الأخير أحاديّ الاتجاه، وتكاليفُ التكيُّف تتبع النموّ لا المخزون."))


# ==========================================================
# tab 5 — concentration and constant market share
# ==========================================================
def _tab_concentration(expert: bool):
    st.subheader(tr("Export concentration & constant market share",
                    "تركيز الصادرات وحصّة السوق الثابتة"))
    if not expert:
        _teach(tr("Report the number equivalent, not the index",
                  "انقل المكافئ العدديّ لا المؤشّر"),
               tr("A Herfindahl index of 0.18 means nothing to a reader; '1/0.18 = 5.6 equally "
                  "sized sectors' means something immediately. The index is bounded below by "
                  "1/n, so comparing raw indices across classifications with different sector "
                  "counts measures the classification as much as the economy — the normalised "
                  "Gini-Hirschman rescales that bound to zero.",
                  "مؤشّرُ هيرفندال قدره 0.18 لا يعني شيئاً للقارئ، و«1/0.18 = 5.6 قطاعاً "
                  "متساوياً» يعني شيئاً فوراً. والمؤشّر محصورٌ من أسفل بـ1/n، فمقارنةُ المؤشّرات "
                  "الخام بين تصنيفاتٍ مختلفة العدد تقيس التصنيفَ بقدر ما تقيس الاقتصاد — "
                  "وجيني-هيرشمان المُنسَّب يُعيد قياس ذلك الحدّ إلى الصفر."))
    e, m, we, wm = _basket("conc")[:4]
    nm = [str(i) for i in st.session_state["conc_b"].index]
    st.markdown("**" + tr("Constant market share: the change to be decomposed",
                          "حصّة السوق الثابتة: التغيُّر المُفكَّك") + "**")
    c1, c2 = st.columns(2)
    own = c1.slider(tr("This country's export growth (%)", "نموّ صادرات هذا البلد (%)"),
                    -30, 120, 38, key="cs_own") / 100.0
    world = c2.slider(tr("World export growth (%)", "نموّ صادرات العالم (%)"),
                      -20, 80, 22, key="cs_world") / 100.0
    with guard():
        r = ti.concentration(e, labels=nm)
        rg = np.random.default_rng(19)
        tilt = 0.5 + 1.0 * rg.random(len(e))
        c0 = e.copy()
        c1v = e * (1 + own) * tilt / np.average(tilt, weights=e)
        w0 = we.copy()
        w1 = we * (1 + world) * (0.7 + 0.6 * rg.random(len(we)))
        w1 = w1 * ((1 + world) * w0.sum() / w1.sum())
        cms = ti.constant_market_share(c0, c1v, w0, w1, labels=nm)
        c = st.columns(4)
        c[0].metric("HHI", f"{r['hhi']:.6f}")
        c[1].metric(tr("As concentrated as", "تركيزٌ يعادل"),
                    tr(f"{r['number equivalent']:.2f} equal sectors",
                       f"{r['number equivalent']:.2f} قطاعاً متساوياً"))
        c[2].metric(tr("Top three share", "نصيب أعلى ثلاثة"), f"{r['top3']:.1f}%")
        c[3].metric(tr("CMS identity gap", "فجوة متطابقة CMS"), f"{cms['identity gap']:.2e}")
        tabs = st.tabs([tr("Concentration", "التركيز"),
                        tr("Constant market share", "حصّة السوق الثابتة")])
        with tabs[0]:
            _table(_flat(r["table"]))
        with tabs[1]:
            _table(_flat(cms["summary"]))
            _table(_flat(cms["by sector"]))
        _conc_chart(r, cms)
        notes = _notes(r["note"] + cms["note"])
        bys = cms["by sector"]
        rescol = [c for c in bys.columns if "competitiveness" in str(c)
                  or "تنافسية" in str(c)]
        rescol = rescol[0] if rescol else bys.columns[-1]
        meth, refs = _methodology(
            "concentration", hhi=r["hhi"], number_eq=r["number equivalent"], n=r["n"],
            effective=r["effective sectors"], top3=r["top3"],
            biggest=str(r["table"].index[int(np.argmax(r["shares"]))]),
            gh_norm=r["gini hirschman normalised"], world_rate=cms["world rate"],
            world_growth=cms["world growth"], composition=cms["composition"],
            competitiveness=cms["competitiveness"], total=cms["total change"],
            identity_gap=cms["identity gap"],
            best_sector=str(bys[rescol].idxmax()), worst_sector=str(bys[rescol].idxmin()),
            has_cms=True)
        insight(notes)
        _codes("concentration", "conc")
        _exports({tr("Concentration", "التركيز"): r["table"],
                  tr("CMS summary", "ملخّص CMS"): cms["summary"],
                  tr("CMS by sector", "CMS حسب القطاع"): cms["by sector"]},
                 "concentration_cms", "conc", meth, refs, notes,
                 tr("Concentration and constant market share",
                    "التركيز وحصّة السوق الثابتة"))


def _conc_chart(r, cms):
    cc = st.columns(2)
    nm = list(r["table"].index)
    with cc[0]:
        s = np.asarray(r["shares"], dtype=float)
        order = np.argsort(s)[::-1]
        cum = np.cumsum(s[order])
        fig = go.Figure()
        fig.add_bar(x=[nm[i] for i in order], y=100 * s[order], marker_color=PAL[0],
                    name=tr("share %", "النصيب %"))
        fig.add_scatter(x=[nm[i] for i in order], y=100 * cum, mode="lines+markers",
                        line=dict(color=PAL[3], width=2), yaxis="y2",
                        name=tr("cumulative %", "التراكمي %"))
        fig.add_hline(y=100 / len(s), line_color="#888", line_dash="dot",
                      annotation_text=tr("equal shares", "أنصبة متساوية"))
        fig.update_layout(title=tr("Export shares, and how fast they accumulate",
                                   "أنصبة الصادرات وسرعةُ تراكمها"),
                          yaxis2=dict(overlaying="y", side="right", range=[0, 105],
                                      showgrid=False),
                          template="plotly_white", height=410,
                          margin=dict(l=10, r=10, t=50, b=10),
                          legend=dict(orientation="h", y=1.14))
        _chart(fig, "conc_share", "trade_export_shares")
    with cc[1]:
        parts = [cms["world growth"], cms["composition"], cms["competitiveness"]]
        labs = [tr("world growth", "نموّ العالم"), tr("composition", "التركيب"),
                tr("residual ('competitiveness')", "البقيّة («تنافسية»)")]
        fig = go.Figure(go.Waterfall(
            orientation="v", measure=["relative", "relative", "relative", "total"],
            x=labs + [tr("total change", "التغيُّر الكلّي")],
            y=parts + [0.0],
            increasing=dict(marker=dict(color=PAL[0])),
            decreasing=dict(marker=dict(color=PAL[3])),
            totals=dict(marker=dict(color=PAL[1]))))
        fig.update_layout(title=tr("The decomposition is an identity: the parts sum exactly",
                                   "التفكيك متطابقة: الأجزاء تجتمع بالضبط"),
                          template="plotly_white", height=410,
                          margin=dict(l=10, r=10, t=50, b=10), showlegend=False)
        _chart(fig, "conc_cms", "trade_cms_waterfall")
    st.caption(tr("The third bar is a residual. An exchange-rate movement, a quality change, a "
                  "new barrier and a measurement error all land in it, so calling it "
                  "competitiveness names it rather than measuring it.",
                  "العمود الثالث بقيّة. فحركةُ سعر صرف، وتغيُّرُ جودة، وحاجزٌ جديد، وخطأُ قياس "
                  "كلُّها تحلّ فيه، فتسميتُه «تنافسية» تسميةٌ لا قياس."))


# ==========================================================
# tab 6 — trade elasticities and the J-curve
# ==========================================================
def _tab_elasticities(expert: bool):
    st.subheader(tr("Trade elasticities, Marshall-Lerner and the J-curve",
                    "مرونات التجارة وشرط مارشال-ليرنر ومنحنى J"))
    if not expert:
        _teach(tr("The condition depends on where the balance starts",
                  "الشرط يعتمد على أين يبدأ الميزان"),
               tr("The textbook Marshall-Lerner condition — the two elasticities summing above "
                  "one — assumes trade starts **balanced**. Away from balance, differentiating "
                  "the balance gives ε_x + (M/X)(ε_m − 1) > 0, and the correction always goes "
                  "against the deficit country, which is the country most likely to be "
                  "devaluing. This tab reports both forms and flags where they disagree.",
                  "الصيغة المدرسية لشرط مارشال-ليرنر — جمعُ المرونتين فوق الواحد — تفترض أن "
                  "التجارة تبدأ **متوازنة**. وبعيداً عن التوازن يُعطي اشتقاقُ الميزان "
                  "ε_x + (M/X)(ε_m − 1) > 0، والتصحيح يسير دائماً ضدّ بلد العجز، وهو البلد "
                  "الأرجح أن يُخفِّض. ويَنقل هذا التبويب الصيغتين ويُعلِّم حيث تختلفان."))
    c1, c2 = st.columns(2)
    em = c1.slider(tr("Import demand elasticity (long run)", "مرونة الطلب على الواردات (طويلة)"),
                   -3.0, -0.05, -0.90, 0.05, key="ml_em")
    ex = c2.slider(tr("Export demand elasticity (long run)", "مرونة الطلب على الصادرات (طويلة)"),
                   -3.0, -0.05, -0.80, 0.05, key="ml_ex")
    c3, c4 = st.columns(2)
    X0 = c3.number_input(tr("Exports at the start", "الصادرات في البداية"),
                         1.0, 1e6, 850.0, key="ml_x")
    M0 = c4.number_input(tr("Imports at the start", "الواردات في البداية"),
                         1.0, 1e6, 1000.0, key="ml_m")
    st.markdown("**" + tr("Short-run elasticities (these decide whether it dips)",
                          "المرونات قصيرة الأجل (هي التي تُقرِّر هل يهبط)") + "**")
    c5, c6, c7 = st.columns(3)
    ems = c5.slider(tr("Imports, short run", "الواردات، قصيرة"), -2.0, -0.02, -0.20, 0.02,
                    key="jc_ems")
    exs = c6.slider(tr("Exports, short run", "الصادرات، قصيرة"), -2.0, -0.02, -0.20, 0.02,
                    key="jc_exs")
    dev = c7.slider(tr("Devaluation (%)", "التخفيض (%)"), 1, 50, 10, key="jc_dev") / 100.0
    with guard():
        d = oe.demo("imports")
        td = oe.trade_demand(d["quantity"], d["price"], d["income"], lags=d["lags"])
        ml = oe.marshall_lerner(em, ex, X0, M0)
        jc = oe.j_curve(ems, exs, em, ex, devaluation=dev, exports=X0, imports=M0)
        c = st.columns(4)
        c[0].metric(tr("Textbook |ε_m| + |ε_x|", "المدرسي |ε_m| + |ε_x|"),
                    f"{ml['sum']:.4f}",
                    delta=tr("> 1 satisfied", "> 1 مُستوفاة") if ml["textbook"]
                    else tr("> 1 not satisfied", "> 1 غير مُستوفاة"),
                    delta_color="normal" if ml["textbook"] else "inverse")
        c[1].metric(tr("For this balance", "لهذا الميزان"), f"{ml['lhs']:+.4f}",
                    delta=tr("improves", "يُحسِّن") if ml["holds"]
                    else tr("worsens", "يُسوِّئ"),
                    delta_color="normal" if ml["holds"] else "inverse")
        c[2].metric(tr("Dips first?", "يهبط أوّلاً؟"),
                    tr("yes", "نعم") if jc["dips"] else tr("no", "لا"),
                    delta=tr(f"trough at t = {jc['trough']}", f"القاع عند t = {jc['trough']}")
                    if jc["dips"] else None, delta_color="off")
        c[3].metric(tr("Recovers?", "يتعافى؟"),
                    tr("yes", "نعم") if jc["recovers"] else tr("no", "لا"),
                    delta=(tr(f"crosses at t = {jc['crossing']}",
                              f"يعبر عند t = {jc['crossing']}")
                           if jc["crossing"] is not None else None), delta_color="off")
        if ml["textbook"] != ml["holds"]:
            st.warning(tr("**The two forms disagree here.** The textbook condition says one "
                          "thing and the condition for this actual balance says the other. The "
                          "second is the one that applies.",
                          "**الصيغتان تختلفان هنا.** فالشرط المدرسي يقول شيئاً وشرطُ هذا "
                          "الميزان الفعلي يقول غيره. والثاني هو الذي ينطبق."))
        tabs = st.tabs([tr("Estimated elasticities", "المرونات المُقدَّرة"),
                        tr("The J-curve path", "مسار منحنى J")])
        with tabs[0]:
            _table(_flat(td["table"]))
        with tabs[1]:
            _table(_flat(jc["table"]))
        _jcurve_chart(jc, ml)
        notes = _notes(td["note"] + ml["note"] + jc["note"] + d["note"])
        meth, refs = _methodology(
            "elasticities", eps=td["price elasticity"], eta=td["income elasticity"],
            eps_se=td["price se"], eta_se=td["income se"], n=td["n"], lags=td["lags"],
            sum_abs=ml["sum"], textbook=ml["textbook"], holds=ml["holds"], lhs=ml["lhs"],
            required=ml["required import elasticity"], ratio=ml["import ratio"],
            dips=jc["dips"], trough=jc["trough"], recovers=jc["recovers"],
            crossing=jc["crossing"], has_jcurve=True)
        insight(notes)
        _codes("elasticities", "ml")
        _exports({tr("Elasticities", "المرونات"): td["table"],
                  tr("J-curve", "منحنى J"): jc["table"]},
                 "trade_elasticities", "ml", meth, refs, notes,
                 tr("Trade elasticities and the J-curve", "مرونات التجارة ومنحنى J"))


def _jcurve_chart(jc, ml):
    bal = np.asarray(jc["balance"], dtype=float)
    fig = go.Figure()
    fig.add_scatter(x=list(range(len(bal))), y=bal, mode="lines+markers",
                    line=dict(color=PAL[0], width=2.5),
                    name=tr("trade balance", "الميزان التجاري"))
    fig.add_hline(y=float(jc["start"]), line_color="#888", line_dash="dash",
                  annotation_text=tr("balance before the devaluation",
                                     "الميزان قبل التخفيض"))
    if jc["dips"]:
        fig.add_scatter(x=[jc["trough"]], y=[float(bal[jc["trough"]])], mode="markers",
                        marker=dict(symbol="triangle-down", size=16, color=PAL[3]),
                        name=tr("trough", "القاع"))
    if jc["crossing"] is not None:
        fig.add_vline(x=jc["crossing"], line_color=PAL[1], line_dash="dot",
                      annotation_text=tr("back above the start", "فوق البداية ثانيةً"))
    fig.update_layout(title=tr("The J-curve is a lag structure, not a law",
                               "منحنى J بنيةُ إبطاءٍ لا قانون"),
                      xaxis_title=tr("periods after the devaluation", "الفترات بعد التخفيض"),
                      template="plotly_white", height=420,
                      margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", y=1.13))
    _chart(fig, "jc_path", "trade_j_curve")
    if jc["dips"] and not jc["recovers"]:
        st.warning(tr("**This is the left half of a J and nothing more**: the balance worsens "
                      "and stays worse, because the long-run elasticities do not satisfy the "
                      "condition. The devaluation is contractionary with no offsetting "
                      "improvement.",
                      "**هذا نصف J الأيسر لا أكثر**: فالميزان يسوء ويبقى سيّئاً، لأن المرونات "
                      "طويلة الأجل لا تستوفي الشرط. والتخفيض انقباضيٌّ دون تحسُّنٍ مُقابل."))


# ==========================================================
# tab 7 — exchange-rate pass-through
# ==========================================================
def _tab_passthrough(expert: bool):
    st.subheader(tr("Exchange-rate pass-through", "انتقال أثر سعر الصرف"))
    if not expert:
        _teach(tr("Incomplete pass-through is evidence, not error",
                  "الانتقال غير التامّ دليلٌ لا خطأ"),
               tr("Exporters price to the destination market, so part of a currency movement is "
                  "absorbed in their margins rather than passed to the buyer. A long-run "
                  "coefficient well below one says that absorption is happening (Krugman 1987). "
                  "The impact and long-run figures are different numbers and a paper reporting "
                  "one has chosen one without saying so.",
                  "المُصدِّرون يُسعِّرون للسوق المقصودة، فيُمتَصّ جزءٌ من حركة العملة في "
                  "هوامشهم بدل أن يَصل المشتري. ومعاملٌ طويل الأجل دون الواحد بكثير يقول إن ذلك "
                  "الامتصاص يحدث (كروغمان 1987). والأثرُ الآنيُّ وطويلُ الأجل رقمان مختلفان، "
                  "وبحثٌ يَنقل أحدهما قد اختار دون أن يقول."))
    target = st.select_slider(
        tr("Pass-through used to generate the series", "الانتقال المُستخدَم في توليد السلسلة"),
        options=[1.00, 0.65, 0.40], value=0.65, key="pt_target",
        format_func=lambda v: tr(f"{v:.2f} — complete" if v >= 0.999 else
                                 (f"{v:.2f} — partial" if v > 0.5 else f"{v:.2f} — heavily "
                                                                       "absorbed"),
                                 f"{v:.2f} — تامّ" if v >= 0.999 else
                                 (f"{v:.2f} — جزئي" if v > 0.5 else f"{v:.2f} — ممتصٌّ بشدّة")))
    with guard():
        d = oe.demo("passthrough", pass_through=target)
        r = oe.pass_through(d["import price"], d["exchange rate"], lags=1)
        c = st.columns(4)
        c[0].metric(tr("Long-run pass-through", "الانتقال طويل الأجل"),
                    f"{r['long run']:.4f}",
                    delta=tr(f"generated with {target:.2f}", f"مولَّدة بـ{target:.2f}"),
                    delta_color="off")
        c[1].metric(tr("Impact pass-through", "الانتقال الآنيّ"), f"{r['impact']:.4f}")
        c[2].metric(tr("Error correction", "تصحيح الخطأ"), f"{r['error correction']:+.4f}",
                    delta=(tr(f"half-life {r['half life']:.1f} periods",
                              f"عمر النصف {r['half life']:.1f} فترة")
                           if np.isfinite(r["half life"]) else
                           tr("the gap does not close", "الفجوة لا تُغلَق")),
                    delta_color="off")
        c[3].metric(tr("Complete pass-through (= 1)", "الانتقال التامّ (= 1)"),
                    tr("not rejected", "غير مرفوض") if r["p (complete)"] > 0.05
                    else tr("rejected", "مرفوض"),
                    delta=f"p = {r['p (complete)']:.4f}", delta_color="off")
        tabs = st.tabs([tr("Long run", "الأجل الطويل"), tr("Short run", "الأجل القصير")])
        with tabs[0]:
            _table(_flat(r["long run table"]))
        with tabs[1]:
            _table(_flat(r["short run table"]))
        _pt_chart(r, d, target)
        notes = _notes(r["note"] + d["note"])
        meth, refs = _methodology(
            "passthrough", long_run=r["long run"], impact=r["impact"],
            ect=r["error correction"], half=r["half life"],
            p_complete=r["p (complete)"], n=r["n"])
        insight(notes)
        _codes("passthrough", "pt")
        _exports({tr("Long run", "الأجل الطويل"): r["long run table"],
                  tr("Short run", "الأجل القصير"): r["short run table"]},
                 "pass_through", "pt", meth, refs, notes,
                 tr("Exchange-rate pass-through", "انتقال أثر سعر الصرف"))


def _pt_chart(r, d, target):
    cc = st.columns(2)
    with cc[0]:
        e = np.asarray(d["exchange rate"], dtype=float)
        p = np.asarray(d["import price"], dtype=float)
        fig = go.Figure()
        fig.add_scatter(x=list(range(len(e))), y=100 * e / e[0], mode="lines",
                        line=dict(color=PAL[1], width=2),
                        name=tr("exchange rate (index)", "سعر الصرف (رقم قياسي)"))
        fig.add_scatter(x=list(range(len(p))), y=100 * p / p[0], mode="lines",
                        line=dict(color=PAL[0], width=2.5),
                        name=tr("import price (index)", "سعر الواردات (رقم قياسي)"))
        fig.update_layout(title=tr("The currency moves and the price follows — partly",
                                   "العملة تتحرّك والسعر يتبع — جزئياً"),
                          template="plotly_white", height=400,
                          margin=dict(l=10, r=10, t=50, b=10),
                          legend=dict(orientation="h", y=1.13))
        _chart(fig, "pt_series", "trade_passthrough_series")
    with cc[1]:
        steps = np.arange(0, 13)
        ect = float(r["error correction"])
        imp = float(r["impact"])
        lr = float(r["long run"])
        if -1 < ect < 0:
            cum = lr + (imp - lr) * (1 + ect) ** steps
        else:
            cum = np.full(steps.shape, imp, dtype=float)
        fig = go.Figure()
        fig.add_scatter(x=steps, y=cum, mode="lines+markers",
                        line=dict(color=PAL[0], width=2.5),
                        name=tr("cumulative pass-through", "الانتقال التراكمي"))
        fig.add_hline(y=lr, line_color=PAL[3], line_dash="dash",
                      annotation_text=tr("long run", "الأجل الطويل"))
        fig.add_hline(y=1.0, line_color="#888", line_dash="dot",
                      annotation_text=tr("complete pass-through", "الانتقال التامّ"))
        fig.update_layout(title=tr("From impact to long run, period by period",
                                   "من الأثر الآنيّ إلى الأجل الطويل، فترةً فترة"),
                          xaxis_title=tr("periods", "الفترات"),
                          template="plotly_white", height=400,
                          margin=dict(l=10, r=10, t=50, b=10),
                          legend=dict(orientation="h", y=1.13))
        _chart(fig, "pt_cum", "trade_passthrough_cumulative")


# ==========================================================
# tab 8 — the open economy
# ==========================================================
def _tab_openmacro(expert: bool):
    st.subheader(tr("The open economy: overshooting, Mundell-Fleming, the trilemma",
                    "الاقتصاد المفتوح: التجاوز، ماندل-فليمنغ، الثلاثية"))
    if not expert:
        _teach(tr("Why the currency overshoots", "لماذا تتجاوز العملة"),
               tr("Not because markets panic. Uncovered interest parity requires an expected "
                  "**appreciation** while the domestic interest rate sits below the world rate, "
                  "and the only way to expect an appreciation is to have already depreciated too "
                  "far. The overshoot is the amount by which the one flexible price moves on "
                  "behalf of all the sticky ones.",
                  "ليس لأن الأسواق تذعر. فتكافؤ الفائدة غير المُغطّى يقتضي **ارتفاعاً** "
                  "متوقَّعاً بينما الفائدة المحلية دون العالمية، والسبيلُ الوحيد لتوقُّع ارتفاعٍ "
                  "أن تكون قد انخفضت أكثر من اللازم. والتجاوز هو المقدار الذي يتحرّكه السعرُ "
                  "المرن الوحيد نيابةً عن كل الأسعار اللزجة."))
    c1, c2 = st.columns(2)
    shock = c1.slider(tr("Monetary expansion (%)", "التوسُّع النقدي (%)"), 1, 40, 10,
                      key="db_m") / 100.0
    theta = c2.slider(tr("Price flexibility θ (1 = fully flexible)",
                         "مرونة الأسعار θ (1 = مرنة تماماً)"), 0.05, 1.0, 0.75, 0.05,
                      key="db_th")
    c3, c4 = st.columns(2)
    lam = c3.slider(tr("Demand sensitivity to competitiveness λ",
                       "حساسية الطلب للتنافسية λ"), 0.1, 2.0, 0.60, 0.05, key="db_lam")
    sigma = c4.slider(tr("Interest sensitivity of money demand σ",
                         "حساسية طلب النقد للفائدة σ"), 0.05, 2.0, 0.50, 0.05, key="db_sg")
    with guard():
        r = oe.dornbusch(shock, theta=theta, lam=lam, sigma=sigma)
        c = st.columns(4)
        c[0].metric(tr("Depreciation on impact", "الانخفاض على الأثر"),
                    f"{100 * r['impact']:.2f}%")
        c[1].metric(tr("Long run (= the money shock)", "الأجل الطويل (= الصدمة النقدية)"),
                    f"{100 * r['long run']:.2f}%",
                    delta=tr("neutrality", "الحياد"), delta_color="off")
        c[2].metric(tr("Overshoot factor 1 + η", "معامل التجاوز 1 + η"),
                    f"{r['overshoot factor']:.4f}")
        c[3].metric(tr("Both differential equations satisfied",
                       "المعادلتان التفاضليتان مُستوفاتان"),
                    f"{max(r['price equation residual'], r['parity equation residual']):.2e}")
        _table(_flat(r["table"]))
        _dornbusch_chart(r)
        st.markdown("---")
        st.markdown("**" + tr("Mundell-Fleming and the impossible trinity",
                              "ماندل-فليمنغ والثلاثية المستحيلة") + "**")
        c5, c6, c7 = st.columns(3)
        regime = c5.selectbox(tr("Exchange-rate regime", "نظام سعر الصرف"),
                              ["float", "fixed"], key="mf_r",
                              format_func=lambda v: tr("floating", "تعويم") if v == "float"
                              else tr("fixed", "ثابت"))
        mf_shock = c6.selectbox(tr("Policy", "السياسة"), ["monetary", "fiscal"], key="mf_s",
                                format_func=lambda v: tr("monetary", "نقدية")
                                if v == "monetary" else tr("fiscal", "مالية"))
        mob = c7.slider(tr("Capital mobility", "حركية رأس المال"), 0.0, 1.0, 1.0, 0.05,
                        key="mf_k")
        mf = oe.mundell_fleming(regime, mf_shock,
                                capital_mobility="perfect" if mob > 0.5 else "imperfect")
        # The third corner is not a free choice: with a fixed rate and free capital, arbitrage
        # pins the interest rate to the world rate and there is no monetary policy left. So it
        # is derived from the other two rather than set, which is the trilemma itself.
        fixed, free = regime == "fixed", mob > 0.5
        tri = oe.trilemma(fixed, free, not (fixed and free))
        cc = st.columns(2)
        cc[0].metric(tr("Output effect", "أثر الناتج"),
                     tr("powerful", "فعّالة") if mf["output effect (direction)"] > 0.2
                     else tr("impotent", "عديمة الأثر"),
                     delta=f"{mf['output effect (direction)']:+.2f}", delta_color="off")
        given = ", ".join(tri["given up"]) if tri["given up"] else ""
        cc[1].metric(tr("Trilemma: corners held", "الثلاثية: أركانٌ محقَّقة"),
                     f"{tri['count']} / 3",
                     delta=tr(f"given up: {given}", f"المُتخلّى عنه: {given}") if given
                     else tr("nothing given up", "لا شيء مُتخلّى عنه"), delta_color="off")
        hov = None
        if expert:
            st.markdown("---")
            st.markdown("**" + tr("Heckscher-Ohlin-Vanek: the factor content of trade",
                                  "هيكشر-أولين-فانيك: المحتوى العاملي للتجارة") + "**")
            hd = oe.demo("hov")
            hov = oe.factor_content(hd["A"], hd["exports"], hd["imports"], hd["endowment"],
                                    factor_names=hd["factors"],
                                    sector_names=hd["sectors"])
            h1, h2 = st.columns(2)
            h1.metric(tr("Sign test", "اختبار الإشارة"),
                      f"{hov['sign test']} / {len(hov['factors'])}")
            h2.metric(tr("Net content as a share of the endowment",
                         "المحتوى الصافي كنصيبٍ من الوقف"),
                      f"{100 * hov['missing trade ratio']:.2f}%",
                      delta=tr("HOV predicts tens of percent",
                               "يتنبّأ HOV بعشرات المئة"), delta_color="inverse")
            _table(_flat(hov["table"]))
        notes = _notes(r["note"] + mf["note"] + tri["note"] + (hov["note"] if hov else []))
        meth, refs = _methodology(
            "openmacro", shock=shock, impact=r["impact"], long_run=r["long run"],
            eta=r["overshoot %"] / 100.0, factor=r["overshoot factor"],
            rate=r["convergence rate"], half=r["half life"], quad=r["quadratic residual"],
            cond_p=r["price equation residual"], cond_e=r["parity equation residual"],
            theta=theta, lam=lam, sigma=sigma,
            regime=tr("floating", "تعويم") if regime == "float" else tr("fixed", "ثابت"),
            mf_shock=tr("monetary", "نقدية") if mf_shock == "monetary"
            else tr("fiscal", "مالية"), effect=mf["output effect (direction)"],
            corner=tri["corner"], count=tri["count"], given_up=given,
            sign_test=hov["sign test"] if hov else 0,
            factors=len(hov["factors"]) if hov else 0,
            missing=hov["missing trade ratio"] if hov else float("nan"),
            has_hov=hov is not None)
        insight(notes)
        _codes("openmacro", "om")
        sheets = {tr("Overshooting", "التجاوز"): r["table"]}
        if hov:
            sheets[tr("Factor content", "المحتوى العاملي")] = hov["table"]
        _exports(sheets, "open_economy", "om", meth, refs, notes,
                 tr("The open economy", "الاقتصاد المفتوح"))


def _dornbusch_chart(r):
    cc = st.columns(2)
    t = np.asarray(r["table"].index, dtype=float)
    e = np.asarray(r["path"], dtype=float)
    p = np.asarray(r["prices"], dtype=float)
    with cc[0]:
        fig = go.Figure()
        fig.add_scatter(x=t, y=100 * e, mode="lines", line=dict(color=PAL[0], width=2.5),
                        name=tr("exchange rate", "سعر الصرف"))
        fig.add_scatter(x=t, y=100 * p, mode="lines", line=dict(color=PAL[1], width=2.5),
                        name=tr("price level", "مستوى الأسعار"))
        fig.add_hline(y=100 * float(r["long run"]), line_color="#888", line_dash="dash",
                      annotation_text=tr("long run (both)", "الأجل الطويل (كلاهما)"))
        fig.add_annotation(x=float(t[0]), y=100 * float(r["impact"]), ax=40, ay=-30,
                           text=tr("overshoot", "التجاوز"), showarrow=True,
                           arrowcolor=PAL[3])
        fig.update_layout(title=tr("The currency jumps past its long-run value, then comes back",
                                   "العملة تقفز متجاوزةً قيمتَها طويلة الأجل ثم تعود"),
                          xaxis_title=tr("time", "الزمن"),
                          yaxis_title=tr("% above the starting level", "% فوق المستوى الابتدائي"),
                          template="plotly_white", height=410,
                          margin=dict(l=10, r=10, t=50, b=10),
                          legend=dict(orientation="h", y=1.13))
        _chart(fig, "db_path", "trade_dornbusch_path")
    with cc[1]:
        real = np.asarray(r["real"], dtype=float)
        fig = go.Figure()
        fig.add_scatter(x=t, y=100 * real, mode="lines", line=dict(color=PAL[2], width=2.5),
                        name=tr("real exchange rate", "سعر الصرف الحقيقي"), fill="tozeroy")
        fig.add_hline(y=0.0, line_color="#888")
        fig.update_layout(title=tr("The real depreciation, which is the whole effect and is "
                                   "temporary",
                                   "الانخفاض الحقيقي، وهو كلُّ الأثر وهو مؤقَّت"),
                          xaxis_title=tr("time", "الزمن"),
                          template="plotly_white", height=410,
                          margin=dict(l=10, r=10, t=50, b=10), showlegend=False)
        _chart(fig, "db_real", "trade_dornbusch_real")


# ==========================================================
# entry point
# ==========================================================
def render_trade():
    st.title(tr("🚢 International Trade & the Open Economy",
                "🚢 التجارة الدولية والاقتصاد المفتوح"))
    st.caption(tr("Gravity by PPML, revealed advantage, intra-industry trade, concentration, "
                  "trade elasticities, pass-through and open-economy macro.",
                  "الجاذبية بـPPML، والميزة الظاهرة، والتجارة البينية، والتركيز، ومرونات "
                  "التجارة، والانتقال، واقتصاد كلّي مفتوح."))
    expert = st.toggle(tr("Expert mode", "وضع الخبير"), value=False, key="trade_expert",
                       help=tr("Adds the factor-content test, trade effects and the extra "
                               "diagnostics.",
                               "يضيف اختبار المحتوى العاملي وآثار التجارة والتشخيصات الإضافية."))
    names = [tr("Gravity (PPML)", "الجاذبية (PPML)"),
             tr("PPML vs logs", "PPML أمام اللوغاريتم"),
             tr("Revealed advantage", "الميزة الظاهرة"),
             tr("Intra-industry", "التجارة البينية"),
             tr("Concentration & CMS", "التركيز وCMS"),
             tr("Elasticities & J-curve", "المرونات ومنحنى J"),
             tr("Pass-through", "الانتقال"),
             tr("Open economy", "الاقتصاد المفتوح")]
    for tab, fn in zip(st.tabs(names),
                       (_tab_gravity, _tab_comparison, _tab_advantage, _tab_iit,
                        _tab_concentration, _tab_elasticities, _tab_passthrough,
                        _tab_openmacro)):
        with tab:
            fn(expert)
