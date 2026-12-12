# ==========================================
# Aetheris Research - Input-Output & Social Accounting (UI) — v2.3, Catalogue §2.2
# ==========================================
"""The input-output wing. A flow matrix is typed or loaded; everything else follows from it."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analytics import iotable as io
from analytics import iotable_report as ior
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
    meth, refs = ior.methodology(topic, _lang(), **kw)
    with st.expander(tr("📝 Methodology paragraph & references", "📝 فقرة المنهجية والمراجع")):
        st.markdown(meth)
        st.markdown("**" + tr("References", "المراجع") + "**")
        for r in refs:
            st.markdown(f"- {r}")
    return meth, refs


def _codes(topic, key):
    with st.expander(tr("💻 Reproduction code", "💻 كود إعادة الإنتاج")):
        bank = ior.code(topic)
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


def _heat(M, labels, title, name, key, cols=None, fmt=".3f"):
    fig = go.Figure(go.Heatmap(
        z=np.asarray(M, dtype=float), x=list(cols if cols is not None else labels),
        y=list(labels), colorscale="Blues", colorbar=dict(title=""),
        hovertemplate="%{y} → %{x}: %{z:.6f}<extra></extra>",
        text=np.round(np.asarray(M, dtype=float), 3), texttemplate="%{text:" + fmt + "}",
        textfont=dict(size=10)))
    fig.update_layout(title=title, template="plotly_white", height=420,
                      xaxis=dict(side="bottom"), yaxis=dict(autorange="reversed"),
                      margin=dict(l=10, r=10, t=50, b=10))
    _chart(fig, key, name)


# ==========================================================
# the data editors
# ==========================================================
def _io_editor(key: str, kind: str = "agriculture"):
    """The flow matrix and final demand, as one editable grid."""
    d = io.demo(kind)
    nm = list(d["names"])
    # NB: the marker key must not collide with any widget key. The selectbox that chooses the
    # table already owns f"{key}_kind", and writing to a widget's own state raises.
    mark = f"{key}__loaded"
    if f"{key}_z" not in st.session_state or st.session_state.get(mark) != kind:
        st.session_state[mark] = kind
        grid = pd.DataFrame(d["Z"], index=nm, columns=nm)
        grid[tr("final demand", "الطلب النهائي")] = d["final"]
        st.session_state[f"{key}_z"] = grid
    st.caption(tr("Rows sell, columns buy. The last column is final demand; gross output is "
                  "the row total and is computed, not typed.",
                  "الصفوف تبيع والأعمدة تشتري. والعمود الأخير هو الطلب النهائي، والإنتاج "
                  "الإجمالي هو مجموع الصفّ ويُحسَب ولا يُكتَب."))
    grid = st.data_editor(st.session_state[f"{key}_z"], key=f"{key}_ed",
                          use_container_width=True)
    grid = pd.DataFrame(grid).apply(pd.to_numeric, errors="coerce").fillna(0.0)
    names = [str(i) for i in grid.index]
    Z = grid.iloc[:, :len(names)].to_numpy(float)
    f = grid.iloc[:, len(names)].to_numpy(float)
    return Z, f, names, d


def _sam_editor(key: str, raw: bool = False):
    d = io.demo_sam(raw=raw)
    nm = list(d["names"])
    tag = f"{key}_{'raw' if raw else 'bal'}"
    if f"{tag}_t" not in st.session_state:
        st.session_state[f"{tag}_t"] = pd.DataFrame(np.asarray(d["T"], dtype=float),
                                                    index=nm, columns=nm)
    st.caption(tr("Rows receive, columns pay. Every row total must equal its column total.",
                  "الصفوف تقبض والأعمدة تدفع. ولا بدّ أن يساوي مجموع كل صفٍّ مجموع عموده."))
    grid = st.data_editor(st.session_state[f"{tag}_t"], key=f"{tag}_ed",
                          use_container_width=True)
    grid = pd.DataFrame(grid).apply(pd.to_numeric, errors="coerce").fillna(0.0)
    return grid.to_numpy(float), [str(i) for i in grid.index], d


# ==========================================================
# tab 1 — the table and the Leontief inverse
# ==========================================================
def _tab_table(expert: bool):
    st.subheader(tr("The table and the Leontief inverse",
                    "الجدول ومعكوس ليونتيف"))
    if not expert:
        _teach(tr("What this does", "ما يفعله هذا التبويب"),
               tr("An input-output table is an accounting identity before it is a model: every "
                  "sector's output is bought either by another sector or by final demand. One "
                  "assumption is laid on top — that a sector buys inputs in fixed proportion to "
                  "what it produces — and everything else in this wing follows from it. The "
                  "inverse (I−A)⁻¹ is a sum, I + A + A² + …, whose terms are the rounds of the "
                  "supply chain.",
                  "جدول المدخلات والمخرجات متطابقةٌ محاسبية قبل أن يكون نموذجاً: إنتاج كل "
                  "قطاعٍ يُشترى إمّا من قطاعٍ آخر وإمّا من الطلب النهائي. ثم يُضاف افتراضٌ "
                  "واحد — أن القطاع يشتري مستلزماته بنسبٍ ثابتة مما يُنتج — وكل ما في هذا "
                  "الجناح ينشأ عنه. والمعكوس (I−A)⁻¹ مجموعٌ، I + A + A² + …، حدودُه دورات "
                  "سلسلة التوريد."))
    kind = st.selectbox(tr("Table", "الجدول"),
                        ["agriculture", "miller_blair"], index=0, key="io_t_kind",
                        format_func=lambda k: tr("Agricultural economy (4 sectors)",
                                                 "اقتصادٌ زراعي (٤ قطاعات)") if k == "agriculture"
                        else tr("Canonical textbook table (2 sectors)",
                                "الجدول المدرسي المرجعي (قطاعان)"))
    Z, f, names, d = _io_editor("io_t", kind)
    with guard():
        tb = io.table(Z, final=f, names=names)
        A = io.coefficients(tb["Z"], tb["output"])
        lt = io.leontief(A)
        rep = io.reproduce(Z, final=f, names=names)
        B = io.allocation(tb["Z"], tb["output"])
        gh = io.ghosh(B)
        gi = io.ghosh_identity(lt["L"], gh["G"], tb["output"])

        st.markdown("#### " + tr("The table as given", "الجدول كما أُدخل"))
        _table(_flat(tb["table"]), digits=2)

        c = st.columns(4)
        c[0].metric(tr("Sectors", "القطاعات"), f"{tb['n']}")
        c[1].metric(tr("Spectral radius of A", "أكبر قيمة ذاتية لـA"),
                    f"{lt['viability']['spectral radius']:.6f}",
                    delta=tr("productive", "قادرٌ على الفائض")
                    if lt["viability"]["productive"] else tr("not productive", "غير قادر"),
                    delta_color="normal" if lt["viability"]["productive"] else "inverse")
        c[2].metric(tr("Inverse vs power series", "المعكوس أمام المتسلسلة"),
                    f"{lt['gap']:.2e}")
        c[3].metric(tr("Rounds for 90%", "دورات لـ90%"), f"{lt['rounds for 90%']}")

        st.markdown("#### " + tr("Technical coefficients and the inverse",
                                 "المعاملات الفنية والمعكوس"))
        cc = st.columns(2)
        with cc[0]:
            _heat(A, names, tr("A — input per unit of output", "A — مستلزم لكل وحدة إنتاج"),
                  "io_A", "io_t_A")
        with cc[1]:
            _heat(lt["L"], names, tr("(I−A)⁻¹ — total requirement",
                                     "(I−A)⁻¹ — الاحتياج الكلّي"), "io_L", "io_t_L")

        st.markdown("#### " + tr("The supply chain, round by round",
                                 "سلسلة التوريد، دورةً بعد دورة"))
        _round_chart(lt)

        st.markdown("#### " + tr("Checks", "الفحوص"))
        ck = st.columns(3)
        ck[0].metric(tr("Reproduces own output", "يُعيد إنتاج الجدول"),
                     f"{rep['gap']:.2e}")
        ck[1].metric(tr("Row-normalised error", "خطأ التنسيب للصفوف"),
                     f"{rep['row normalised gap']:,.4f}")
        ck[2].metric(tr("Ghosh identity", "متطابقة غوش"), f"{gi['gap']:.2e}")

        if expert:
            with st.expander(tr("The supply-driven (Ghosh) inverse",
                                "المعكوس المدفوع بالعرض (غوش)")):
                _heat(gh["G"], names, "G = (I−B)⁻¹", "io_G", "io_t_G")
                _notes(gh["note"][:1] + gi["note"])

        notes = _notes(tb["note"] + lt["note"] + rep["note"] + d.get("note", []))
        meth, refs = _methodology(
            "leontief", sectors=tb["n"], rho=lt["viability"]["spectral radius"],
            rounds=lt["rounds for 90%"], gap=lt["gap"], row_gap=tb["row gap"],
            col_gap=tb["column gap"], largest_mult=float(lt["L"].sum(axis=0).max()),
            wrong_gap=rep["row normalised gap"])
        insight(notes)
        _codes("leontief", "io_t")
        _exports({tr("Table", "الجدول"): tb["table"],
                  tr("Coefficients", "المعاملات"): pd.DataFrame(A, index=names, columns=names),
                  tr("Inverse", "المعكوس"): pd.DataFrame(lt["L"], index=names, columns=names)},
                 "leontief", "io_t", meth, refs, notes,
                 tr("Input-Output: the Leontief model", "المدخلات والمخرجات: نموذج ليونتيف"))


def _round_chart(lt):
    contrib = list(lt["round contributions"])[:12]
    fig = go.Figure()
    fig.add_bar(x=[str(i) for i in range(len(contrib))], y=contrib,
                marker_color=PAL[0], name=tr("round", "الدورة"))
    cum = np.cumsum(lt["round contributions"])
    cum = 100 * cum / cum[-1]
    fig.add_scatter(x=[str(i) for i in range(len(contrib))], y=cum[:len(contrib)],
                    yaxis="y2", mode="lines+markers", line=dict(color=PAL[3], width=2),
                    name=tr("cumulative %", "التراكمي %"))
    fig.update_layout(
        title=tr("Each term of I + A + A² + … is a round of the supply chain",
                 "كل حدٍّ من I + A + A² + … دورةٌ من سلسلة التوريد"),
        xaxis_title=tr("round", "الدورة"), yaxis_title=tr("requirement", "الاحتياج"),
        yaxis2=dict(overlaying="y", side="right", range=[0, 105], title="%"),
        template="plotly_white", height=360, margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(orientation="h", y=1.12))
    _chart(fig, "io_t_rounds", "io_rounds")


# ==========================================================
# tab 2 — multipliers
# ==========================================================
def _tab_multipliers(expert: bool):
    st.subheader(tr("Output, income and employment multipliers",
                    "مضاعفات الإنتاج والدخل والتوظيف"))
    if not expert:
        _teach(tr("Type I and Type II", "النوع الأول والثاني"),
               tr("A Type I multiplier counts the output generated through the supply chain. A "
                  "Type II multiplier also lets the income earned be spent, adding an induced "
                  "round. Type II is larger than Type I **by construction** — adding a spending "
                  "channel cannot lower a multiplier — so the increase measures the consumption "
                  "coefficients you supply, and is not evidence that household effects are "
                  "large.",
                  "مضاعف النوع الأول يَعُدّ الإنتاج المُولَّد عبر سلسلة التوريد. ومضاعف النوع "
                  "الثاني يُتيح إنفاق الدخل المُكتسَب أيضاً فيُضيف دورةً مُستحَثّة. والنوع "
                  "الثاني أكبر من الأول **بالبناء** — فإضافة قناة إنفاقٍ لا تُخفِّض مضاعفاً — "
                  "فالارتفاع يقيس معاملات الاستهلاك التي تُدخلها، وليس دليلاً على كبر آثار "
                  "الأُسر."))
    Z, f, names, d = _io_editor("io_m", "agriculture")
    n = len(names)
    inc = d.get("income", np.full(n, 0.25))[:n]
    emp = d.get("employment", np.full(n, 0.01))[:n]
    con = d.get("consumption", np.full(n, 0.2))[:n]
    st.markdown("#### " + tr("Coefficients", "المعاملات"))
    coef = pd.DataFrame({
        tr("income per unit output", "الدخل لكل وحدة إنتاج"): np.asarray(inc, dtype=float),
        tr("jobs per unit output", "الوظائف لكل وحدة إنتاج"): np.asarray(emp, dtype=float),
        tr("consumption per unit income", "الاستهلاك لكل وحدة دخل"):
            np.asarray(con, dtype=float)}, index=names)
    coef = pd.DataFrame(st.data_editor(coef, key="io_m_coef", use_container_width=True)
                        ).apply(pd.to_numeric, errors="coerce").fillna(0.0)
    use2 = st.checkbox(tr("Close the model with respect to households (Type II)",
                          "أغلق النموذج على الأُسر (النوع الثاني)"), value=True,
                       key="io_m_t2")
    with guard():
        tb = io.table(Z, final=f, names=names)
        A = io.coefficients(tb["Z"], tb["output"])
        m = io.multipliers(A, income=coef.iloc[:, 0].to_numpy(float),
                           employment=coef.iloc[:, 1].to_numpy(float),
                           consumption=coef.iloc[:, 2].to_numpy(float) if use2 else None,
                           names=names)
        t = m["table"]
        c = st.columns(3)
        c[0].metric(tr("Largest output multiplier", "أكبر مضاعف إنتاج"),
                    f"{float(m['output'].max()):.4f}",
                    delta=names[int(np.argmax(m["output"]))], delta_color="off")
        c[1].metric(tr("Smallest", "أصغرها"), f"{float(m['output'].min()):.4f}",
                    delta=names[int(np.argmin(m["output"]))], delta_color="off")
        c[2].metric(tr("Inverse vs simulated shock", "المعكوس أمام الحقن المُحاكى"),
                    f"{m['simulation gap']:.2e}")
        _table(_flat(t))
        _mult_chart(t, names, use2)
        notes = _notes(m["note"])
        has2 = "output (Type II)" in t.columns
        meth, refs = _methodology(
            "multipliers", sectors=n, max_output=float(m["output"].max()),
            min_output=float(m["output"].min()), best=names[int(np.argmax(m["output"]))],
            sim_gap=m["simulation gap"], has_type2=has2,
            type2_min=float(t["Type II / Type I"].min()) if has2 else float("nan"),
            type2_max=float(t["Type II / Type I"].max()) if has2 else float("nan"))
        insight(notes)
        _codes("multipliers", "io_m")
        _exports({tr("Multipliers", "المضاعفات"): t, tr("Coefficients", "المعاملات"): coef},
                 "multipliers", "io_m", meth, refs, notes,
                 tr("Input-Output: multipliers", "المدخلات والمخرجات: المضاعفات"))


def _mult_chart(t, names, use2):
    fig = go.Figure()
    fig.add_bar(y=names, x=t["output (Type I)"], orientation="h", name=tr("Type I", "النوع الأول"),
                marker_color=PAL[0])
    if "output (Type II)" in t.columns:
        fig.add_bar(y=names, x=t["output (Type II)"] - t["output (Type I)"], orientation="h",
                    name=tr("induced (Type II − I)", "المُستحَثّ (الثاني − الأول)"),
                    marker_color=PAL[2])
    fig.add_vline(x=1.0, line_dash="dot", line_color="#888",
                  annotation_text=tr("own output", "إنتاج القطاع نفسه"))
    fig.update_layout(barmode="stack",
                      title=tr("Output generated per unit of final demand",
                               "الإنتاج المُولَّد لكل وحدة طلبٍ نهائي"),
                      xaxis_title=tr("multiplier", "المضاعف"), template="plotly_white",
                      height=90 + 55 * len(names), margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", y=1.1),
                      yaxis=dict(autorange="reversed"))
    _chart(fig, "io_m_bar", "io_multipliers")


# ==========================================================
# tab 3 — linkages, key sectors and extraction
# ==========================================================
def _tab_linkages(expert: bool):
    st.subheader(tr("Linkages, key sectors and hypothetical extraction",
                    "الروابط والقطاعات الرائدة والاستخلاص الافتراضي"))
    if not expert:
        _teach(tr("The forward measure most software gets wrong",
                  "المقياس الأمامي الذي تُخطئه معظم البرامج"),
               tr("Backward linkage is the column sums of (I−A)⁻¹. Forward linkage is still "
                  "widely computed as the **row** sums of the same matrix, which adds "
                  "coefficients each normalised by a different sector's output — terms that are "
                  "not commensurable. A row of the Ghosh inverse normalises every term by the "
                  "same output, which is what a row measure needs, and remeasuring one sector "
                  "leaves it exactly unchanged while moving the L-based measure by multiples. "
                  "The same rescaling moves the backward measure too, so units are an "
                  "illustration rather than the argument; what makes the backward measure safe "
                  "is that real tables are in value terms. Both forward measures are shown, and "
                  "the classification that changes between them is named.",
                  "الرابطة الخلفية مجاميع أعمدة (I−A)⁻¹. أما الأمامية فما زالت تُحسَب على "
                  "نطاقٍ واسع من مجاميع **صفوف** المصفوفة نفسها، وهي تجمع معاملاتٍ كلٌّ "
                  "مُنسَّبٌ إلى إنتاج قطاعٍ مختلف — حدودٌ غير متجانسة. وصفّ معكوس غوش "
                  "يُنسِّب كل حدٍّ إلى الإنتاج نفسه، وهو ما يحتاجه مقياسٌ صفّي، وإعادة قياس "
                  "قطاعٍ تتركه دون تغيُّرٍ بالضبط بينما تُحرّك المقياس المبنيّ على L "
                  "أضعافاً. والتحجيم نفسه يُحرّك المقياس الخلفيّ أيضاً، فالوحدات إيضاحٌ لا "
                  "حجّة؛ وإنما ينجو الخلفيّ لأن الجداول الحقيقية بالقيمة. والمقياسان "
                  "الأماميان معروضان، والتصنيف الذي يتغيّر بينهما مُسمّى."))
    Z, f, names, d = _io_editor("io_l", "agriculture")
    with guard():
        tb = io.table(Z, final=f, names=names)
        A = io.coefficients(tb["Z"], tb["output"])
        lk = io.linkages(A, x=tb["output"], names=names)
        ex = io.extraction(Z, final=f, names=names)
        t = lk["table"]
        c = st.columns(4)
        nk = sum(k == "key" for k in lk["classification"])
        c[0].metric(tr("Key sectors", "القطاعات الرائدة"), f"{nk}")
        c[1].metric(tr("Classifications changed by the wrong measure",
                       "تصنيفاتٌ يُغيّرها المقياس الخاطئ"), f"{len(lk['changed'])}",
                    delta=", ".join(lk["changed"]) or tr("none", "لا شيء"), delta_color="off")
        worst = ex["table"].index[0]
        c[2].metric(tr("Costliest to remove", "أغلى ما يُزال"), str(worst))
        c[3].metric(tr("Output lost", "الإنتاج المفقود"),
                    f"{float(ex['table']['loss %'].iloc[0]):.2f}%")
        _quadrant_chart(lk, names)
        _table(_flat(t))
        st.markdown("#### " + tr("Hypothetical extraction", "الاستخلاص الافتراضي"))
        _table(_flat(ex["table"]), digits=2)
        _extract_chart(ex)
        notes = _notes(lk["note"] + ex["note"])
        meth, refs = _methodology(
            "linkages", sectors=tb["n"], key=nk,
            backward_only=sum(k == "backward-oriented" for k in lk["classification"]),
            forward_only=sum(k == "forward-oriented" for k in lk["classification"]),
            weak=sum(k == "weakly linked" for k in lk["classification"]),
            changed=", ".join(lk["changed"]), n_changed=len(lk["changed"]),
            mean_gap=float(max(abs(lk["backward"].mean() - 1), abs(lk["forward"].mean() - 1))),
            worst_extract=str(worst),
            extract_loss=float(ex["table"]["total loss"].iloc[0]),
            extract_pct=float(ex["table"]["loss %"].iloc[0]),
            halves_gap=float(ex["table"]["halves minus whole"].abs().max()))
        insight(notes)
        _codes("linkages", "io_l")
        _exports({tr("Linkages", "الروابط"): t, tr("Extraction", "الاستخلاص"): ex["table"]},
                 "linkages", "io_l", meth, refs, notes,
                 tr("Input-Output: linkages and key sectors",
                    "المدخلات والمخرجات: الروابط والقطاعات الرائدة"))


def _quadrant_chart(lk, names):
    bl, fl, flw = lk["backward"], lk["forward"], lk["forward from L"]
    colour = {"key": PAL[3], "backward-oriented": PAL[0], "forward-oriented": PAL[2],
              "weakly linked": "#9aa5b1"}
    fig = go.Figure()
    for cls in ("key", "backward-oriented", "forward-oriented", "weakly linked"):
        idx = [i for i, k in enumerate(lk["classification"]) if k == cls]
        if not idx:
            continue
        fig.add_scatter(x=[bl[i] for i in idx], y=[fl[i] for i in idx], mode="markers+text",
                        text=[names[i] for i in idx], textposition="top center",
                        marker=dict(size=15, color=colour[cls],
                                    line=dict(width=1, color="#fff")),
                        name=tr(cls, {"key": "رائد", "backward-oriented": "خلفيّ التوجّه",
                                      "forward-oriented": "أماميّ التوجّه",
                                      "weakly linked": "ضعيف الترابط"}[cls]))
    changed = set(lk["changed"])
    idx = [i for i, nm in enumerate(names) if nm in changed]
    if idx:
        fig.add_scatter(x=[bl[i] for i in idx], y=[flw[i] for i in idx], mode="markers",
                        marker=dict(size=13, color="rgba(0,0,0,0)", symbol="x",
                                    line=dict(width=2, color=PAL[1])),
                        name=tr("same sector, forward from L (wrong measure)",
                                "القطاع نفسه، أماميّاً من L (المقياس الخاطئ)"))
        for i in idx:
            fig.add_annotation(x=bl[i], y=flw[i], ax=bl[i], ay=fl[i], xref="x", yref="y",
                               axref="x", ayref="y", showarrow=True, arrowhead=2,
                               arrowwidth=1.2, arrowcolor=PAL[1], opacity=0.7)
    fig.add_vline(x=1.0, line_dash="dash", line_color="#666")
    fig.add_hline(y=1.0, line_dash="dash", line_color="#666")
    fig.update_layout(
        title=tr("Rasmussen's classification: above average on both is a key sector",
                 "تصنيف راسموسن: فوق المتوسّط في الاثنين قطاعٌ رائد"),
        xaxis_title=tr("backward linkage (normalised)", "الرابطة الخلفية (مُنسَّبة)"),
        yaxis_title=tr("forward linkage (normalised)", "الرابطة الأمامية (مُنسَّبة)"),
        template="plotly_white", height=470, margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(orientation="h", y=-0.18))
    _chart(fig, "io_l_quad", "io_key_sectors")


def _extract_chart(ex):
    t = ex["table"]
    fig = go.Figure()
    fig.add_bar(x=list(t.index), y=t["own output %"], name=tr("own output %", "إنتاجه %"),
                marker_color=PAL[0])
    fig.add_bar(x=list(t.index), y=t["loss %"] - t["own output %"],
                name=tr("the rest of the economy", "بقيّة الاقتصاد"), marker_color=PAL[3])
    fig.update_layout(barmode="stack",
                      title=tr("Removing a sector costs more than its own output",
                               "إزالة قطاعٍ تُكلّف أكثر من إنتاجه"),
                      yaxis_title=tr("% of total output", "% من الإنتاج الكلّي"),
                      template="plotly_white", height=380,
                      margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", y=1.12))
    _chart(fig, "io_l_ext", "io_extraction")


# ==========================================================
# tab 4 — footprints and multi-regional tables
# ==========================================================
def _tab_footprint(expert: bool):
    st.subheader(tr("Footprints: emissions and water embodied in demand",
                    "البصمات: الانبعاثات والمياه المُجسَّدة في الطلب"))
    if not expert:
        _teach(tr("Why a footprint differs from an inventory",
                  "لماذا تختلف البصمة عن الجرد"),
               tr("A production inventory says where emissions are released. A footprint says "
                  "whose final demand released them. The two sum to the same global total — the "
                  "same emissions allocated twice over — so a target set on one and measured on "
                  "the other can be met without any emissions falling anywhere. Conservation is "
                  "the check: embodied must equal direct, or something has been double counted.",
                  "الجرد الإنتاجي يقول أين تُطلَق الانبعاثات. والبصمة تقول طلبُ مَن أطلقها. "
                  "وهما يجتمعان إلى المجموع العالمي نفسه — الانبعاثات نفسها مُخصَّصةً مرّتين — "
                  "فهدفٌ يُوضَع على أحدهما ويُقاس على الآخر يمكن أن يُستوفى دون أن تنخفض "
                  "الانبعاثات في أيّ مكان. والحفظ هو الفحص: المُجسَّد يساوي المباشر، وإلا "
                  "فثمّة حسبةٌ مزدوجة."))
    Z, f, names, d = _io_editor("io_f", "agriculture")
    n = len(names)
    which = st.radio(tr("Intensity", "الكثافة"), ["emissions", "water"], horizontal=True,
                     key="io_f_which",
                     format_func=lambda k: tr("Emissions (tCO₂e per unit)",
                                              "الانبعاثات (طن مكافئ لكل وحدة)")
                     if k == "emissions" else tr("Water (m³ per unit)", "المياه (م³ لكل وحدة)"))
    unit = "tCO₂e" if which == "emissions" else "m³"
    base = d.get(which, np.full(n, 0.5))[:n]
    e = pd.DataFrame({tr("intensity per unit output", "الكثافة لكل وحدة إنتاج"):
                      np.asarray(base, dtype=float)}, index=names)
    e = pd.DataFrame(st.data_editor(e, key="io_f_e", use_container_width=True)
                     ).apply(pd.to_numeric, errors="coerce").fillna(0.0)
    with guard():
        tb = io.table(Z, final=f, names=names)
        A = io.coefficients(tb["Z"], tb["output"])
        fp = io.footprint(A, e.iloc[:, 0].to_numpy(float), tb["final"], labels=names,
                          unit=unit)
        c = st.columns(3)
        c[0].metric(tr("Direct total", "المجموع المباشر"), f"{fp['total direct']:,.3f} {unit}")
        c[1].metric(tr("Embodied total", "المجموع المُجسَّد"),
                    f"{fp['total embodied']:,.3f} {unit}")
        c[2].metric(tr("Conservation gap", "فجوة الحفظ"), f"{fp['gap']:.2e}")
        _table(_flat(fp["table"]))
        _fp_chart(fp, names, unit)
        _heat(fp["matrix"].to_numpy(float), names,
              tr(f"Row emits, column demanded it ({unit})",
                 f"الصفّ يُصدِر، والعمود طلبها ({unit})"), "io_fp_mat", "io_f_mat", fmt=".1f")
        notes = _notes(fp["note"])
        worst = names[int(fp["table"]["trade balance"].abs().to_numpy().argmax())]
        meth, refs = _methodology(
            "footprint", unit=unit, total_direct=fp["total direct"],
            total_embodied=fp["total embodied"], gap=fp["gap"], worst=worst,
            worst_gap=float(fp["table"]["trade balance"].abs().max()), has_groups=False)
        insight(notes)
        _codes("footprint", "io_f")
        _exports({tr("Footprint", "البصمة"): fp["table"],
                  tr("Embodied matrix", "مصفوفة التجسيد"): fp["matrix"]},
                 "footprint", "io_f", meth, refs, notes,
                 tr("Input-Output: footprints", "المدخلات والمخرجات: البصمات"))


def _fp_chart(fp, names, unit):
    t = fp["table"]
    fig = go.Figure()
    fig.add_bar(x=names, y=t["emitted (production)"],
                name=tr("production-based (where released)",
                        "إنتاجيّ (حيث تُطلَق)"), marker_color=PAL[0])
    fig.add_bar(x=names, y=t["embodied in own final demand"],
                name=tr("consumption-based (who demanded)", "استهلاكيّ (مَن طلبها)"),
                marker_color=PAL[3])
    fig.update_layout(barmode="group",
                      title=tr(f"The same {unit}, allocated two ways",
                               f"نفس {unit}، مُخصَّصةً بطريقتين"),
                      yaxis_title=unit, template="plotly_white", height=390,
                      margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", y=1.12))
    _chart(fig, "io_f_bar", "io_footprint")


# ==========================================================
# tab 5 — multi-regional
# ==========================================================
def _tab_mrio(expert: bool):
    st.subheader(tr("Multi-regional tables and interregional feedback",
                    "الجداول متعدّدة الأقاليم والتغذية الراجعة بينها"))
    if not expert:
        _teach(tr("What a second region buys you", "ما يُضيفه إقليمٌ ثان"),
               tr("A single-region table has to assume away every part of a supply chain that "
                  "crosses a border. A multi-regional table follows it, and the chain can leave "
                  "a region and come back. The difference between the full multiplier and the "
                  "one computed on a region alone is the interregional feedback — and it is the "
                  "figure that says whether building the larger table was worth it.",
                  "الجدول أحاديّ الإقليم مضطرٌّ إلى افتراض عدم كل جزءٍ من سلسلة التوريد يعبُر "
                  "حدّاً. والجدول متعدّد الأقاليم يتتبّعه، فتستطيع السلسلة أن تخرج من إقليمٍ "
                  "وتعود. والفارق بين المضاعف الكامل والمحسوب على الإقليم وحده هو التغذية "
                  "الراجعة بين الأقاليم — وهو الرقم الذي يقول إن كان بناء الجدول الأكبر "
                  "يستحقّ."))
    R = st.slider(tr("Regions", "الأقاليم"), 2, 3, 2, key="io_r_R")
    share = st.slider(tr("Share of intermediate purchases sourced from the other region(s)",
                         "نصيب المشتريات الوسيطة من الإقليم الآخر"),
                      0.0, 0.45, 0.18, 0.01, key="io_r_share")
    Z, f, names, d = _io_editor("io_r", "agriculture")
    with guard():
        n = len(names)
        # split the single-region table into R regions: each keeps (1-share) at home and sends
        # the rest to the others, in equal parts.
        home = (1.0 - share) * Z / R
        away = share * Z / (R * max(R - 1, 1))
        blocks = [[home if r == s else away for s in range(R)] for r in range(R)]
        fin = [[f / R if r == s else np.zeros(n) for s in range(R)] for r in range(R)]
        fb = io.feedback(blocks, fin, regions=[f"{tr('region', 'إقليم')} {r + 1}"
                                               for r in range(R)], sectors=names)
        m = fb["mrio"]
        c = st.columns(3)
        c[0].metric(tr("Table size", "حجم الجدول"), f"{R * n}×{R * n}")
        c[1].metric(tr("Flows crossing a border", "التدفّقات العابرة للحدّ"),
                    f"{100 * m['interregional share']:.2f}%")
        c[2].metric(tr("Mean feedback", "وسط التغذية الراجعة"),
                    f"{float(fb['table']['feedback %'].mean()):.2f}%")
        _table(_flat(fb["table"]))
        _fb_chart(fb)
        notes = _notes(m["note"][-1:] + fb["note"])
        meth, refs = _methodology(
            "footprint", unit="tCO₂e", regions=R, interregional=m["interregional share"],
            feedback_mean=float(fb["table"]["feedback %"].mean()), has_groups=False,
            total_direct=float("nan"), total_embodied=float("nan"), gap=float("nan"),
            worst=names[0], worst_gap=float("nan"))
        insight(notes)
        _codes("footprint", "io_r")
        _exports({tr("Feedback", "التغذية الراجعة"): fb["table"]}, "mrio", "io_r", meth, refs,
                 notes, tr("Input-Output: multi-regional", "المدخلات والمخرجات: متعدّد الأقاليم"))


def _fb_chart(fb):
    t = fb["table"]
    fig = go.Figure()
    fig.add_bar(x=list(t.index), y=t["intraregional only"],
                name=tr("region alone", "الإقليم وحده"), marker_color=PAL[0])
    fig.add_bar(x=list(t.index), y=t["interregional feedback"],
                name=tr("feedback through the rest", "التغذية الراجعة من البقيّة"),
                marker_color=PAL[2])
    fig.update_layout(barmode="stack",
                      title=tr("What the chain picks up by leaving the region and returning",
                               "ما تكتسبه السلسلة بخروجها من الإقليم وعودتها"),
                      yaxis_title=tr("output multiplier", "مضاعف الإنتاج"),
                      template="plotly_white", height=400,
                      margin=dict(l=10, r=10, t=50, b=60),
                      legend=dict(orientation="h", y=1.12))
    _chart(fig, "io_r_bar", "io_feedback")


# ==========================================================
# tab 6 — the social accounting matrix
# ==========================================================
def _tab_sam(expert: bool):
    st.subheader(tr("Social accounting matrix and its multipliers",
                    "مصفوفة الحسابات الاجتماعية ومضاعفاتها"))
    if not expert:
        _teach(tr("What a SAM adds to an input-output table",
                  "ما يُضيفه SAM على جدول المدخلات والمخرجات"),
               tr("An input-output table stops at production. A SAM carries the circuit all the "
                  "way round: production pays factors, factors pay households, households buy "
                  "production. That closed loop is usually the largest of the three effects in "
                  "the Pyatt-Round decomposition, and it is the amount by which an input-output "
                  "multiplier computed on the same data understates the answer.",
                  "جدول المدخلات والمخرجات يتوقّف عند الإنتاج. وSAM يُكمل الدائرة: الإنتاج "
                  "يدفع لعوامل الإنتاج، والعوامل تدفع للأُسر، والأُسر تشتري الإنتاج. وتلك "
                  "الحلقة المغلقة أكبر الآثار الثلاثة عادةً في تفكيك بيات-راوند، وهي المقدار "
                  "الذي يُقلّل به مضاعف المدخلات والمخرجات المحسوب على البيانات نفسها."))
    T, names, d = _sam_editor("io_s")
    allacc = list(names)
    endo = st.multiselect(tr("Endogenous accounts", "الحسابات الداخلية"), allacc,
                          default=[a for a in d["endogenous"] if a in allacc], key="io_s_endo")
    with guard():
        if not endo:
            st.warning(tr("At least one account must be endogenous.",
                          "لا بدّ من حسابٍ داخليٍّ واحد على الأقل."))
            return
        use_blocks = st.checkbox(tr("Decompose by blocks (Pyatt-Round)",
                                    "فكِّك بالكُتل (بيات-راوند)"), value=True, key="io_s_bl")
        blocks = [[a for a in b if a in endo] for b in d["blocks"]] if use_blocks else None
        if blocks is not None:
            placed = {a for b in blocks for a in b}
            leftover = [a for a in endo if a not in placed]
            if leftover:
                blocks = [b for b in blocks if b] + [leftover]
            blocks = [b for b in blocks if b]
            if len(blocks) < 2:
                blocks = None
                st.info(tr("A decomposition needs at least two non-empty blocks; showing the "
                           "total multiplier only.",
                           "التفكيك يحتاج كتلتين غير فارغتين على الأقل؛ فيُعرَض المضاعف "
                           "الكلّي وحده."))
        r = io.sam_multipliers(T, names, endo, blocks=blocks)
        s = r["sam"]
        c = st.columns(4)
        c[0].metric(tr("Accounts", "الحسابات"), f"{s['k']}")
        c[1].metric(tr("Endogenous", "داخلية"), f"{len(s['endogenous'])}")
        c[2].metric(tr("Worst imbalance", "أسوأ عدم توازن"), f"{s['imbalance']:.2e}",
                    delta=tr("balanced", "موازنة") if s["balanced"]
                    else tr("does not balance", "غير موازنة"),
                    delta_color="normal" if s["balanced"] else "inverse")
        c[3].metric(tr("Largest column sum", "أكبر مجموع عمود"),
                    f"{float(r['M'].sum(axis=0).max()):.4f}")
        st.markdown("#### " + tr("Account balance", "توازن الحسابات"))
        _table(_flat(s["balance"]), digits=3)
        st.markdown("#### " + tr("The multiplier matrix", "مصفوفة المضاعفات"))
        _heat(r["M"], r["names"], tr("an injection into the column raises the row's receipts",
                                     "حقنٌ في العمود يرفع مقبوضات الصفّ"),
              "io_sam_M", "io_s_M")
        _table(_flat(r["table"]))
        dec = r["decomposition"]
        if dec:
            st.markdown("#### " + tr("Pyatt-Round decomposition", "تفكيك بيات-راوند"))
            cc = st.columns(2)
            cc[0].metric(tr("M₃·M₂·M₁ vs M", "M₃·M₂·M₁ أمام M"),
                         f"{dec['multiplicative gap']:.2e}")
            cc[1].metric(tr("Additive sum vs M", "المجموع الجمعيّ أمام M"),
                         f"{dec['additive gap']:.2e}")
            _dec_chart(dec)
            _table(_flat(dec["shares"].to_frame()), digits=3)
        notes = _notes(s["note"] + r["note"] + d.get("note", []))
        meth, refs = _methodology(
            "sam", accounts=s["k"], endogenous=len(s["endogenous"]),
            exogenous=len(s["exogenous"]), imbalance=s["imbalance"], balanced=s["balanced"],
            largest=float(r["M"].sum(axis=0).max()),
            largest_account=r["names"][int(np.argmax(r["M"].sum(axis=0)))],
            mult_gap=dec["multiplicative gap"] if dec else float("nan"),
            add_gap=dec["additive gap"] if dec else float("nan"),
            closed=float(dec["shares"]["closed loop"]) if dec else float("nan"),
            open_loop=float(dec["shares"]["open loop"]) if dec else float("nan"),
            transfer=float(dec["shares"]["transfer"]) if dec else float("nan"))
        insight(notes)
        _codes("sam", "io_s")
        sheets = {tr("Balance", "التوازن"): s["balance"],
                  tr("Multipliers", "المضاعفات"): r["table"]}
        if dec:
            sheets[tr("Decomposition", "التفكيك")] = dec["shares"].to_frame()
        _exports(sheets, "sam", "io_s", meth, refs, notes,
                 tr("Social accounting matrix", "مصفوفة الحسابات الاجتماعية"))


def _dec_chart(dec):
    sh = dec["shares"]
    labels = {"own (identity)": tr("own (identity)", "ذاتيّ (الوحدة)"),
              "transfer": tr("transfer (within a block)", "تحويل (داخل كتلة)"),
              "open loop": tr("open loop (between blocks)", "حلقة مفتوحة (بين الكُتل)"),
              "closed loop": tr("closed loop (the full circuit)", "حلقة مغلقة (الدائرة كلّها)")}
    fig = go.Figure(go.Bar(
        x=[float(sh[k]) for k in sh.index], y=[labels.get(k, k) for k in sh.index],
        orientation="h", marker_color=[PAL[1], PAL[0], PAL[2], PAL[3]],
        text=[f"{float(sh[k]):.2f}%" for k in sh.index], textposition="outside"))
    fig.update_layout(
        title=tr("Where the influence travels — the closed loop is what a SAM adds",
                 "أين يسير التأثير — الحلقة المغلقة هي ما يُضيفه SAM"),
        xaxis_title=tr("share of total influence %", "نصيبٌ من التأثير الكلّي %"),
        template="plotly_white", height=330, margin=dict(l=10, r=60, t=50, b=10),
        yaxis=dict(autorange="reversed"), showlegend=False)
    _chart(fig, "io_s_dec", "io_pyatt_round")


# ==========================================================
# tab 7 — structural path analysis
# ==========================================================
def _tab_paths(expert: bool):
    st.subheader(tr("Structural path analysis", "تحليل المسار البنائي"))
    if not expert:
        _teach(tr("A multiplier says how much; the paths say through what",
                  "المضاعف يقول كم، والمسارات تقول عبر ماذا"),
               tr("Every elementary path — a route visiting no account twice — carries part of "
                  "the total influence, and Coates' gain formula makes the split exact: the "
                  "path influences sum to the multiplier itself. So a policy aimed at one chain "
                  "can be checked against the share that chain actually carries, rather than "
                  "against the multiplier as a whole.",
                  "كل مسارٍ أوّليّ — طريقٌ لا يزور حساباً مرّتين — يحمل جزءاً من التأثير "
                  "الكلّي، وصيغة الكسب لكوتس تجعل القسمة تامّةً: تأثيرات المسارات تجتمع إلى "
                  "المضاعف نفسه. فسياسةٌ تستهدف سلسلةً واحدة يمكن مقابلتها بالنصيب الذي "
                  "تحمله تلك السلسلة فعلاً، لا بالمضاعف كلّه."))
    src = st.radio(tr("Analyse", "حلّل"), ["io", "sam"], horizontal=True, key="io_p_src",
                   format_func=lambda k: tr("the input-output table", "جدول المدخلات والمخرجات")
                   if k == "io" else tr("the social accounting matrix",
                                        "مصفوفة الحسابات الاجتماعية"))
    with guard():
        if src == "io":
            Z, f, names, _ = _io_editor("io_p", "agriculture")
            tb = io.table(Z, final=f, names=names)
            A = io.coefficients(tb["Z"], tb["output"])
            labels = names
        else:
            T, names, d = _sam_editor("io_p_s")
            endo = [a for a in d["endogenous"] if a in names]
            r = io.sam_multipliers(T, names, endo)
            A, labels = r["S"], r["names"]
        c1, c2 = st.columns(2)
        j = c1.selectbox(tr("From (the injection)", "من (الحقن)"), labels, index=0,
                         key="io_p_j")
        i = c2.selectbox(tr("To (the account affected)", "إلى (الحساب المتأثّر)"), labels,
                         index=min(1, len(labels) - 1), key="io_p_i")
        maxlen = st.slider(tr("Longest path to enumerate", "أطول مسارٍ يُعَدّ"),
                           1, len(labels), len(labels), key="io_p_len")
        r = io.paths(A, j, i, names=labels, max_length=maxlen, top=20)
        if r["paths"] == 0:
            _notes(r["note"])
            return
        c = st.columns(3)
        c[0].metric(tr("Elementary paths", "المسارات الأوّلية"), f"{r['paths']}")
        c[1].metric(tr("Σ paths vs the inverse", "مجموع المسارات أمام المعكوس"),
                    f"{r['gap']:.2e}", delta=f"{r['total']:.6f}", delta_color="off")
        c[2].metric(tr("Paths carrying 80%", "مسارات تحمل 80%"), f"{r['paths for 80%']}")
        _table(_flat(r["table"]))
        _path_chart(r)
        notes = _notes(r["note"])
        meth, refs = _methodology(
            "paths", source=str(j), target=str(i), n_paths=r["paths"], total=r["total"],
            accounted=r["accounted"], gap=r["gap"],
            top_path=str(r["all"].loc[0, "path"]),
            top_share=float(r["all"].loc[0, "share %"]), paths80=r["paths for 80%"],
            max_mult=float(r["all"]["path multiplier"].max()))
        insight(notes)
        _codes("paths", "io_p")
        _exports({tr("Paths", "المسارات"): r["all"].drop(columns=["nodes"])}, "paths", "io_p",
                 meth, refs, notes, tr("Structural path analysis", "تحليل المسار البنائي"))


def _path_chart(r):
    t = r["all"].head(12)
    fig = go.Figure(go.Bar(
        x=t["total influence"].to_numpy(float), y=list(t["path"]), orientation="h",
        marker_color=PAL[0], text=[f"{v:.2f}%" for v in t["share %"]],
        textposition="outside"))
    fig.update_layout(
        title=tr("The strongest chains, and the share each carries",
                 "أقوى السلاسل، ونصيب كلٍّ منها"),
        xaxis_title=tr("total influence", "التأثير الكلّي"), template="plotly_white",
        height=120 + 34 * len(t), margin=dict(l=10, r=70, t=50, b=10),
        yaxis=dict(autorange="reversed"), showlegend=False)
    _chart(fig, "io_p_bar", "io_paths")


# ==========================================================
# tab 8 — balancing and updating
# ==========================================================
def _tab_balance(expert: bool):
    st.subheader(tr("Balancing and updating a table (RAS)",
                    "موازنة الجدول وتحديثه (RAS)"))
    if not expert:
        _teach(tr("What RAS keeps and what it does not",
                  "ما تحفظه RAS وما لا تحفظه"),
               tr("RAS scales a matrix to new row and column totals. It preserves the zero "
                  "pattern — it cannot invent a transaction the original says does not happen — "
                  "but it preserves no individual coefficient. So a technical coefficient taken "
                  "from a RAS-updated table is an assumption, not an observation, and that is "
                  "worth saying in a paper that uses one.",
                  "RAS تُقيس مصفوفةً إلى مجاميع صفوفٍ وأعمدةٍ جديدة. تحفظ نمط الأصفار — فلا "
                  "تستطيع اختراع معاملةٍ قال الأصل إنها لا تحدث — ولا تحفظ أيّ معاملٍ بعينه. "
                  "فمعاملٌ فنيٌّ مأخوذٌ من جدولٍ محدَّثٍ بـRAS افتراضٌ لا مشاهدة، وذلك يستحقّ "
                  "القول في بحثٍ يستخدمه."))
    T, names, d = _sam_editor("io_b", raw=True)
    with guard():
        r = io.balance_sam(T, names)
        c = st.columns(4)
        c[0].metric(tr("Imbalance before", "عدم التوازن قبل"),
                    f"{r['imbalance before']:,.4f}")
        c[1].metric(tr("After", "بعد"), f"{r['imbalance after']:.2e}")
        c[2].metric(tr("Iterations", "التكرارات"), f"{r['iterations']}")
        c[3].metric(tr("Zero pattern kept", "نمط الأصفار محفوظ"),
                    tr("yes", "نعم") if r["zeros preserved"] else tr("no", "لا"))
        before = pd.DataFrame({tr("receipts", "المقبوضات"): T.sum(axis=1),
                               tr("outlays", "المدفوعات"): T.sum(axis=0),
                               tr("imbalance", "عدم التوازن"): T.sum(axis=1) - T.sum(axis=0)},
                              index=names)
        _table(_flat(before), digits=3)
        _ras_chart(r, T, names)
        st.markdown("#### " + tr("The balanced matrix", "المصفوفة الموازنة"))
        _table(_flat(pd.DataFrame(r["raw"], index=names, columns=names)), digits=2)
        notes = _notes(r["note"])
        meth, refs = _methodology(
            "balance", iterations=r["iterations"], row_err=r["row error"],
            col_err=r["column error"], zeros=r["zeros preserved"], moved=r["largest move"],
            before=r["imbalance before"], after=r["imbalance after"])
        insight(notes)
        _codes("balance", "io_b")
        _exports({tr("Before", "قبل"): before,
                  tr("Balanced", "موازنة"): pd.DataFrame(r["raw"], index=names,
                                                         columns=names)},
                 "ras", "io_b", meth, refs, notes,
                 tr("Balancing a table with RAS", "موازنة جدولٍ بـRAS"))


def _ras_chart(r, T, names):
    cc = st.columns(2)
    with cc[0]:
        h = [v for v in r["history"] if np.isfinite(v) and v > 0]
        fig = go.Figure(go.Scatter(y=h, mode="lines", line=dict(color=PAL[0], width=2)))
        fig.update_layout(title=tr("Worst remaining discrepancy, by iteration",
                                   "أسوأ فارقٍ باقٍ، بالتكرارة"),
                          yaxis_type="log", xaxis_title=tr("iteration", "التكرارة"),
                          template="plotly_white", height=340,
                          margin=dict(l=10, r=10, t=50, b=10))
        _chart(fig, "io_b_hist", "io_ras_history")
    with cc[1]:
        diff = np.asarray(r["raw"], dtype=float) - np.asarray(T, dtype=float)
        fig = go.Figure(go.Heatmap(z=diff, x=names, y=names, colorscale="RdBu", zmid=0,
                                   hovertemplate="%{y} → %{x}: %{z:+.3f}<extra></extra>"))
        fig.update_layout(title=tr("How far each cell moved", "كم تحرّكت كل خليّة"),
                          template="plotly_white", height=340,
                          yaxis=dict(autorange="reversed"),
                          margin=dict(l=10, r=10, t=50, b=10))
        _chart(fig, "io_b_diff", "io_ras_change")


# ==========================================================
# tab 9 — decomposition over time
# ==========================================================
def _tab_decompose(expert: bool):
    st.subheader(tr("Why output changed: technology or demand",
                    "لماذا تغيّر الإنتاج: التقانة أم الطلب"))
    if not expert:
        _teach(tr("Two exact answers that disagree", "جوابان تامّان يختلفان"),
               tr("With two tables the change in output splits into a technology effect and a "
                  "demand effect. There are two ways to do it and both are exact identities, so "
                  "neither can be rejected on the arithmetic — they differ because the "
                  "interaction between the two changes belongs to neither and must be charged "
                  "to one. The spread between them is the precision of the method, and it is "
                  "the figure most often left out.",
                  "بجدولين ينقسم تغيُّر الإنتاج إلى أثر تقانةٍ وأثر طلب. وهناك طريقان وكلاهما "
                  "متطابقةٌ تامّة، فلا يُرفَض أحدهما على الحساب — ويختلفان لأن التفاعل بين "
                  "التغيُّرين لا ينتمي لأيٍّ منهما ولا بدّ أن يُحمَّل على أحدهما. والفارق "
                  "بينهما هو دقّة المنهج، وهو الرقم الأكثر إغفالاً."))
    Z, f, names, d = _io_editor("io_d", "agriculture")
    c1, c2 = st.columns(2)
    tech = c1.slider(tr("Technology: intermediate inputs change by", "التقانة: تتغيّر المستلزمات"),
                     -0.30, 0.30, 0.06, 0.01, key="io_d_tech")
    dem = c2.slider(tr("Final demand changes by", "يتغيّر الطلب النهائي"),
                    -0.30, 0.40, 0.12, 0.01, key="io_d_dem")
    skew = st.slider(tr("Make the changes uneven across sectors",
                        "اجعل التغيُّرات متفاوتةً بين القطاعات"),
                     0.0, 1.0, 0.6, 0.05, key="io_d_skew")
    with guard():
        n = len(names)
        w = 1.0 + skew * np.linspace(-0.8, 0.8, n)
        Z1 = Z * (1.0 + tech * w[None, :])
        f1 = f * (1.0 + dem * w)
        r = io.decompose(Z, f, Z1, f1, names=names)
        c = st.columns(4)
        c[0].metric(tr("Total change", "التغيُّر الكلّي"), f"{float(r['change'].sum()):+,.2f}")
        c[1].metric(tr("Technology", "التقانة"), f"{float(r['technology'].sum()):+,.2f}")
        c[2].metric(tr("Demand", "الطلب"), f"{float(r['demand'].sum()):+,.2f}")
        c[3].metric(tr("Spread between the two forms", "الفارق بين الصورتين"),
                    f"{r['spread']:,.4f}")
        _table(_flat(r["table"]), digits=3)
        _dec_time_chart(r, names)
        notes = _notes(r["note"])
        tot = float(r["change"].sum())
        meth, refs = _methodology(
            "decompose", total=tot, tech=float(r["technology"].sum()),
            dem=float(r["demand"].sum()),
            tech_share=100.0 * float(r["technology"].sum()) / tot if abs(tot) > 1e-12
            else float("nan"),
            gap_a=r["gap A"], gap_b=r["gap B"], gap_avg=r["gap average"], spread=r["spread"])
        insight(notes)
        _codes("decompose", "io_d")
        _exports({tr("Decomposition", "التفكيك"): r["table"]}, "sda", "io_d", meth, refs,
                 notes, tr("Structural decomposition", "التفكيك الهيكلي"))


def _dec_time_chart(r, names):
    t = r["table"]
    fig = go.Figure()
    fig.add_bar(x=names, y=t["technology effect"], name=tr("technology", "التقانة"),
                marker_color=PAL[0],
                error_y=dict(type="data", array=t["spread between forms"] / 2,
                             visible=True, color="#555", thickness=1.4))
    fig.add_bar(x=names, y=t["demand effect"], name=tr("demand", "الطلب"),
                marker_color=PAL[3])
    fig.add_scatter(x=names, y=t["change"], mode="markers",
                    marker=dict(symbol="diamond", size=12, color="#222"),
                    name=tr("total change", "التغيُّر الكلّي"))
    fig.update_layout(barmode="relative",
                      title=tr("The bars sum to the diamond exactly; the whiskers are how far "
                               "the two decompositions disagree",
                               "الأعمدة تجتمع إلى المعين بالضبط، والشوارب هي اختلاف "
                               "التفكيكين"),
                      yaxis_title=tr("change in output", "تغيُّر الإنتاج"),
                      template="plotly_white", height=420,
                      margin=dict(l=10, r=10, t=70, b=10),
                      legend=dict(orientation="h", y=1.1))
    _chart(fig, "io_d_bar", "io_sda")


# ==========================================================
# the wing
# ==========================================================
def render_iotable():
    st.title("🔗 " + tr("Input-Output & Social Accounting",
                        "المدخلات والمخرجات والمحاسبة الاجتماعية"))
    st.caption(tr("What one sector needs from every other, and what follows from that.",
                  "ما يحتاجه قطاعٌ من كل قطاعٍ آخر، وما يتبع ذلك."))
    expert = st.toggle(tr("Expert mode", "وضع الخبير"), value=False, key="io_expert",
                       help=tr("Hides the explanations and shows the supply-driven inverse.",
                               "يُخفي الشروح ويُظهر المعكوس المدفوع بالعرض."))
    tabs = st.tabs([
        tr("Table & inverse", "الجدول والمعكوس"),
        tr("Multipliers", "المضاعفات"),
        tr("Linkages & key sectors", "الروابط والقطاعات الرائدة"),
        tr("Footprints", "البصمات"),
        tr("Multi-regional", "متعدّد الأقاليم"),
        tr("SAM", "مصفوفة الحسابات"),
        tr("Structural paths", "المسارات البنائية"),
        tr("Balancing (RAS)", "الموازنة (RAS)"),
        tr("Decomposition", "التفكيك الزمني"),
    ])
    for tab, fn in zip(tabs, (_tab_table, _tab_multipliers, _tab_linkages, _tab_footprint,
                              _tab_mrio, _tab_sam, _tab_paths, _tab_balance,
                              _tab_decompose)):
        with tab:
            fn(expert)
