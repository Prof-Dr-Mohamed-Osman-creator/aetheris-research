# ==========================================
# Aetheris Research - v1.15.1 wing tabs: response surface, screening, stability, incomplete blocks
# ==========================================
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analytics import charts as ch
from analytics import doe
from analytics import doe2_report as d2r
from analytics import gxe, ibd
from analytics import reg_report as rp
from analytics import rsm
from analytics.doe_ui import _cat_cols, _chart, _fp, _lang, _num_cols, _t, _table, PAL
from core.memory import active_name, get_memory, has_data, set_memory
from core.utils import csv_download, excel_download, guard, insight, is_ar, tr
from analytics import ts_ui as tu

_code = tu._code
tu._AR_COLS.update({"Term": "الحد", "Coefficient": "المعامل", "Std. error": "الخطأ المعياري", "Estimate": "التقدير",
                    "Effect": "الأثر", "Aliased with": "متداخل مع", "Order": "الرتبة", "Contribution %": "الإسهام %",
                    "|t| (Lenth)": "|t| (Lenth)", "Margin of error (ME)": "هامش الخطأ", "Simultaneous (SME)": "هامش الخطأ المتزامن",
                    "Factor": "العامل", "Delta (mean)": "المدى (المتوسط)", "Delta (S/N)": "المدى (إشارة/ضوضاء)", "Rank": "الرتبة",
                    "Genotype": "التركيب الوراثي", "b": "معامل الانحدار b", "SE(b)": "الخطأ المعياري لـ b",
                    "t (b=1)": "t (b=1)", "p (b=1)": "p (b=1)", "S²d": "انحراف الانحدار S²d", "F (S²d=0)": "F (S²d=0)",
                    "p (S²d=0)": "p (S²d=0)", "R²": "R²", "Stability": "الثبات", "Wricke ecovalence (W²)": "القيمة البيئية W²",
                    "% of G×E": "% من التفاعل", "Shukla σ²": "تباين شوكلا σ²", "Plaisted & Peterson θ": "θ لبلايستد وبيترسون",
                    "Shukla F": "F شوكلا", "Rank (Shukla)": "الرتبة (شوكلا)", "PC": "المحور", "Cumulative %": "التراكمي %",
                    "ASV": "قيمة ثبات AMMI", "rASV": "رتبة ASV", "rYield": "رتبة المحصول", "YSI": "دليل المحصول والثبات",
                    "Rank (YSI)": "الرتبة (YSI)", "AEC performance": "الأداء على محور البيئة المتوسطة",
                    "AEC instability": "عدم الثبات حول المحور", "Mean rank": "متوسط الرتبة", "Kang rank-sum": "مجموع رتب كانغ",
                    "Rank (S¹)": "الرتبة (S¹)", "Rank (Kang)": "الرتبة (كانغ)", "Statistic": "الإحصاءة", "Value": "القيمة",
                    "Treatment": "المعاملة", "Adjusted mean": "المتوسط المعدَّل", "Unadjusted mean": "المتوسط غير المعدَّل",
                    "Q": "المجموع المعدَّل Q", "Groups": "المجموعات", "Comparison": "المقارنة", "SED": "الخطأ المعياري للفرق",
                    "LSD (5%)": "أقل فرق معنوي (5%)", "kind": "النوع", "run": "المعاملة", "type": "النوع", "block": "القطاع",
                    "distance": "المسافة", "predicted": "القيمة المتوقعة", "Source": "مصدر التباين", "df": "درجات الحرية",
                    "SS": "مجموع المربعات", "MS": "متوسط المربعات", "F": "F", "p-value": "القيمة الاحتمالية",
                    "Mean": "المتوسط", "n": "ن", "SE": "الخطأ المعياري", "replication": "المكرر", "unit": "الوحدة",
                    "plot": "رقم القطعة", "treatment": "المعاملة", "Environment": "البيئة"})
tu._AR_VALS.update({"Model": "النموذج", "Linear": "الحدود الخطية", "Interaction": "حدود التفاعل", "Quadratic": "الحدود التربيعية",
                    "Blocks": "القطاعات", "Residual": "البواقي", "Lack of fit": "عدم المطابقة", "Pure error": "الخطأ الصرف",
                    "Total": "الكلي", "GEN": "تركيب وراثي", "ENV": "بيئة", "check": "شاهد", "new": "جديد",
                    "Σ Z¹": "مجموع Z¹", "Σ Z²": "مجموع Z²",
                    "stable, above average (widely adapted)": "ثابت وفوق المتوسط (واسع التأقلم)",
                    "stable, below average": "ثابت لكن دون المتوسط",
                    "unpredictable (deviations from regression)": "غير متوقع (انحرافات عن الانحدار)",
                    "responsive to favourable environments (b > 1)": "مستجيب للبيئات الجيدة (b > 1)",
                    "suited to poor environments (b < 1)": "ملائم للبيئات الفقيرة (b < 1)",
                    "Two check treatments": "شاهدان", "Two new entries in the same block": "سلالتان جديدتان في القطاع نفسه",
                    "Two new entries in different blocks": "سلالتان جديدتان في قطاعين مختلفين",
                    "A new entry and a check": "سلالة جديدة وشاهد",
                    "Two treatments in the same block": "معاملتان في القطاع نفسه",
                    "Two treatments in different blocks": "معاملتان في قطاعين مختلفين",
                    "Average over all pairs": "المتوسط على كل الأزواج",
                    "Blocks (unadjusted)": "القطاعات (غير معدَّلة)", "Blocks (adjusted)": "القطاعات (معدَّلة)",
                    "Residual (intra-block error)": "الخطأ داخل القطاعات", "Residual (from the checks)": "الخطأ (من الشواهد)",
                    "  Checks": "  الشواهد", "  New entries": "  السلالات الجديدة", "  Checks vs new entries": "  الشواهد مقابل الجديدة",
                    "Environments (E)": "البيئات", "Genotypes (G)": "التراكيب الوراثية", "G × E": "التفاعل",
                    "  AMMI residual": "  بواقي AMMI", "Pooled error": "الخطأ المجمع",
                    "Environments + (G × E)": "البيئات + التفاعل", "  Environments (linear)": "  البيئات (خطي)",
                    "  G × E (linear) — heterogeneity of regressions": "  التفاعل (خطي) — عدم تجانس الانحدارات",
                    "  Pooled deviations": "  الانحرافات المجمعة", "factorial": "عاملية", "axial": "محورية", "centre": "مركزية",
                    "design": "تصميم", "screening": "فرز"})


BOOKKEEPING = ("run", "plot", "order", "std", "stdorder", "runorder", "unit", "id", "no", "number", "seq")


def _design_columns(df):
    """Split the numeric columns of a design into likely factors (few distinct levels, not bookkeeping) and responses."""
    num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    keep = [c for c in num if str(c).strip().lower() not in BOOKKEEPING]
    coded = [c for c in keep if str(c).lower().startswith("x") and str(c)[1:].isdigit()]
    if coded:
        facs = sorted(coded, key=lambda c: int(str(c)[1:]))
    else:
        facs = [c for c in keep if df[c].nunique() <= max(7, len(df) // 4)]
    # a column that is a perfect linear function of a factor is that factor in natural units, not a response
    dup = set()
    for c in keep:
        if c in facs:
            continue
        for f in facs:
            try:
                if abs(float(df[[c, f]].astype(float).corr().iloc[0, 1])) > 0.9999:
                    dup.add(c)
                    break
            except Exception:  # noqa: BLE001
                pass
    return [c for c in keep if c not in dup], facs, bool(coded)


def _prefer(cols, exact=(), contains=()):
    """Index of the first column whose name matches one of the preferred names exactly, then by substring."""
    low = [str(c).lower() for c in cols]
    for want in exact:
        if want in low:
            return low.index(want)
    for want in contains:
        for i, c in enumerate(low):
            if want in c:
                return i
    return 0


def _demo(fn, name, key, label):
    import data.samples as smp
    if st.button(label, key=key, width="stretch"):
        set_memory(getattr(smp, fn)(), source="demo (synthetic)", name=name)
        st.rerun()


_MSG_AR = {
    "An augmented design needs at least two checks grown in at least two blocks, so that the block effects and the "
    "error can be estimated from them.":
        "يحتاج التصميم المعزز إلى شاهدين على الأقل مزروعين في قطاعين على الأقل، حتى يمكن تقدير آثار القطاعات والخطأ منهما.",
    "The checks give no usable error estimate: make sure every check appears in every block.":
        "لا تعطي الشواهد تقديراً صالحاً للخطأ: تأكد من ظهور كل شاهد في كل قطاع.",
    "The genotype × environment table still holds missing or infinite values.":
        "ما زال جدول التركيب الوراثي × البيئة يحتوي قيماً مفقودة أو غير منتهية.",
}


def _msg(ex) -> str:
    """Engine messages are written in English; translate the ones the researcher can act on."""
    t = str(ex)
    if not is_ar():
        return t
    if t in _MSG_AR:
        return _MSG_AR[t]
    import re as _re
    m = _re.match(r"A stability analysis needs at least (\d+) genotypes and (\d+) environments with data "
                  r"\(this table has (\d+) × (\d+)\)\.", t)
    if m:
        return (f"يحتاج تحليل الثبات إلى {m.group(1)} تراكيب وراثية و{m.group(2)} بيئات على الأقل فيها بيانات "
                f"(هذا الجدول {m.group(3)} × {m.group(4)}).")
    return t


def _warn_demo():
    st.caption(tr("⚠️ Simulated data for training only — never cite as real statistics.",
                  "⚠️ بيانات محاكاة للتدريب فقط — لا تُستشهد بها كإحصاءات حقيقية."))


def _need(fn, name, label, extra=None):
    st.info(tr("Load your data (Data Hub), or try the demo:", "حمِّل بياناتك (مركز البيانات)، أو جرّب البيانات التجريبية:"))
    c = st.columns(2 if extra else 1)
    with c[0]:
        _demo(fn, name, f"d2_{fn}", label)
    if extra:
        with c[1]:
            _demo(extra[0], extra[1], f"d2_{extra[0]}", extra[2])
    _warn_demo()


# ==========================================================  response surface
def render_rsm(guided: bool):
    sub = st.tabs([tr("🏗️ Build a design", "🏗️ بناء تصميم"), tr("📈 Fit & optimise", "📈 التقدير والأمثلة")])
    with sub[0], guard():
        _rsm_build(guided)
    with sub[1], guard():
        _rsm_fit(guided)


def _rsm_build(guided):
    if guided:
        st.caption("ℹ️ " + tr("A response surface design estimates curvature, so it needs at least three levels of each factor. "
                              "Use a central composite design when you can run points outside the factorial corners (α > 1), "
                              "and a Box-Behnken design when extreme corner combinations are impossible or unsafe.",
                              "يقدِّر تصميم سطح الاستجابة الانحناء، فيحتاج ثلاثة مستويات على الأقل لكل عامل. استخدم التصميم المركب "
                              "المركزي إذا أمكن تنفيذ نقاط خارج أركان التصميم العاملي (α > 1)، وتصميم بوكس-بنكن إذا تعذّرت التوليفات "
                              "الركنية المتطرفة أو كانت خطرة."))
    c1, c2, c3 = st.columns([1.4, 1, 1])
    kind = c1.selectbox(tr("Design", "التصميم"), ["ccd", "bb"], key="rs_kind",
                        format_func=lambda x: tr("Central composite (CCD)", "مركب مركزي (CCD)") if x == "ccd" else tr("Box-Behnken", "بوكس-بنكن"))
    k = c2.number_input(tr("Factors", "عدد العوامل"), 2, 7 if kind == "bb" else 6, 3, key="rs_k")
    ctr = c3.number_input(tr("Centre points", "النقاط المركزية"), 1, 12, 6 if kind == "ccd" else 3, key="rs_ctr")
    atype = "rotatable"
    if kind == "ccd":
        atype = st.radio(tr("Axial distance α", "المسافة المحورية α"), ["rotatable", "face", "spherical"], horizontal=True, key="rs_a",
                         format_func=lambda a: {"rotatable": tr("Rotatable (equal precision in every direction)", "دوّار (دقة متساوية في كل الاتجاهات)"),
                                                "face": tr("Face-centred, α = 1 (no point outside the factorial range)", "وجوه مركزية، α = 1 (لا نقطة خارج مدى العوامل)"),
                                                "spherical": tr("Spherical, α = √k", "كروي، α = √k")}[a])
    st.markdown("**" + tr("Factors and their low / high levels", "العوامل ومستوياتها الدنيا والعليا") + "**")
    names, lohi = [], []
    for i in range(int(k)):
        c1, c2, c3 = st.columns([2, 1, 1])
        names.append(c1.text_input(tr(f"Name of factor {i + 1}", f"اسم العامل {i + 1}"), f"X{i + 1}", key=f"rs_n{i}"))
        lohi.append((c2.number_input(tr("Low (−1)", "الأدنى (−1)"), value=0.0, key=f"rs_lo{i}"),
                     c3.number_input(tr("High (+1)", "الأعلى (+1)"), value=10.0, key=f"rs_hi{i}")))
    if len({n.strip() for n in names}) < len(names) or any(a == b for a, b in lohi):
        st.warning(tr("Give each factor a different name and two different levels.", "أعطِ كل عامل اسماً مختلفاً ومستويين مختلفين."))
        return
    try:
        d = rsm.ccd(int(k), int(ctr), atype, names=names, lo_hi=lohi, seed=int(st.session_state.get("rs_seed", 7))) if kind == "ccd" \
            else rsm.box_behnken(int(k), int(ctr), names=names, lo_hi=lohi, seed=int(st.session_state.get("rs_seed", 7)))
    except Exception as e:  # noqa: BLE001
        st.error(str(e))
        return
    st.number_input(tr("Random seed", "الرقم البذري"), 1, 999999, 7, key="rs_seed")
    cols = st.columns(len(d.info))
    for c, (kk, v) in zip(cols, d.info.items()):
        c.metric(kk, f"{v:.4g}" if isinstance(v, float) else str(v))
    _table(d.book, 4)
    c1, c2 = st.columns(2)
    with c1:
        csv_download(d.book, "design.csv", key="rs_csv")
    with c2:
        excel_download({"design": d.book}, "design.xlsx", key="rs_xl")
    if int(k) >= 2:
        b = d.book
        fig = go.Figure(go.Scatter(x=b["x1"], y=b["x2"], mode="markers",
                                   marker=dict(size=12, color=[{"factorial": PAL[0], "axial": PAL[1], "centre": PAL[2], "design": PAL[0]}.get(t, PAL[3]) for t in b["type"]]),
                                   text=b["type"]))
        ch.style_academic(fig, height=380, x_title="x1", y_title="x2", legend="none", rtl=is_ar())
        fig.update_yaxes(scaleanchor="x", scaleratio=1)
        _chart(fig, "rs_pts", "design_points")
    st.caption(tr("Run the design, record the response(s) in new columns, then load the file in the Data Hub and open «Fit & optimise».",
                  "نفِّذ التصميم وسجِّل الاستجابة أو الاستجابات في أعمدة جديدة، ثم حمّل الملف في مركز البيانات وافتح «التقدير والأمثلة»."))


def _rsm_fit(guided):
    if not has_data():
        _need("rsm_extraction_demo", "Demo – CCD extraction optimisation (synthetic)", tr("🧪 Demo: extraction optimisation (CCD)", "🧪 تجريبي: أمثلة الاستخلاص (CCD)"))
        return
    df = get_memory()
    st.caption(tr(f"Active dataset: **{active_name()}** — {df.shape[0]} rows × {df.shape[1]} columns",
                  f"البيانات النشطة: **{active_name()}** — {df.shape[0]} صف × {df.shape[1]} عمود"))
    with st.expander(tr("🧪 Demo experiment", "🧪 تجربة تجريبية"), expanded=False):
        _demo("rsm_extraction_demo", "Demo – CCD extraction optimisation (synthetic)", "d2_rsm2",
              tr("🧪 Extraction optimisation (CCD, 2 responses)", "🧪 أمثلة الاستخلاص (CCD، استجابتان)"))
        _warn_demo()
    num, guess_f, is_coded = _design_columns(df)
    if len(guess_f) < 2:
        guess_f = num[:2]
    guess_y = [c for c in num if c not in guess_f][:2]
    c1, c2 = st.columns([2, 1])
    facs = c1.multiselect(tr("Factors (the variables you controlled)", "العوامل (المتغيرات التي تحكمت فيها)"), num, guess_f, key="rf_f")
    resp = c2.multiselect(tr("Response(s)", "الاستجابة أو الاستجابات"), [c for c in num if c not in facs],
                          [c for c in guess_y if c not in facs], key="rf_y")
    if len(facs) < 2 or not resp:
        st.info(tr("Choose at least two factors and one response.", "اختر عاملين على الأقل واستجابة واحدة."))
        return
    c1, c2, c3 = st.columns(3)
    order = c1.radio(tr("Model", "النموذج"), [2, 1], horizontal=True, key="rf_o",
                     format_func=lambda o: tr("Second order (curvature)", "الدرجة الثانية (الانحناء)") if o == 2 else tr("First order (screening)", "الدرجة الأولى (الفرز)"))
    st.session_state.setdefault("rf_c", bool(is_coded) or all(abs(float(df[f].max())) <= 3 and abs(float(df[f].min())) <= 3 for f in facs))
    coded = c2.radio(tr("Factor values in the data are", "قيم العوامل في البيانات"), [True, False], horizontal=True, key="rf_c",
                     format_func=lambda c: tr("coded (−1 … +1)", "مرمَّزة (−1 … +1)") if c else tr("natural units", "بوحداتها الطبيعية"))
    cats = [c for c in _cat_cols(df) if c not in facs + resp]
    blk = c3.selectbox(tr("Block (optional)", "القطاع (اختياري)"), [None] + cats, key="rf_b",
                       format_func=lambda c: tr("— none —", "— لا يوجد —") if c is None else c)
    lohi = None
    if not coded:
        lohi = [(float(df[f].min()), float(df[f].max())) for f in facs]
        with st.expander(tr("Coding of the factors", "ترميز العوامل"), expanded=False):
            st.caption(tr("Each factor is coded to −1 … +1 from the low and high levels below; change them if your design "
                          "used axial points outside this range.",
                          "يُرمَّز كل عامل إلى −1 … +1 من المستويين أدناه؛ غيّرهما إذا كان تصميمك يحتوي نقاطاً محورية خارج هذا المدى."))
            lohi = [(st.number_input(f"{f} −1", value=float(np.quantile(df[f], 0.25)) if False else float(df[f].min()), key=f"rf_lo_{f}"),
                     st.number_input(f"{f} +1", value=float(df[f].max()), key=f"rf_hi_{f}")) for f in facs]
    surfaces = {}
    for yv in resp:
        try:
            surfaces[yv] = rsm.fit_surface(df, yv, facs, int(order), block=blk, coded=bool(coded), lo_hi=lohi)
        except Exception as e:  # noqa: BLE001
            st.error(f"{yv}: {e}")
    if not surfaces:
        return
    main = st.selectbox(tr("Response to display", "الاستجابة المعروضة"), list(surfaces), key="rf_main")
    s = surfaces[main]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("R²", f"{s.r2:.4f}")
    m2.metric(tr("Adjusted R²", "R² المعدَّل"), f"{s.r2adj:.4f}")
    m3.metric(tr("Predicted R²", "R² التنبؤي"), f"{s.r2pred:.4f}")
    m4.metric("RMSE", f"{s.rmse:.4g}")
    st.markdown("#### " + tr("Analysis of variance", "تحليل التباين"))
    _table(s.anova, 4)
    st.markdown("#### " + tr("Coefficients (coded units)", "المعاملات (بالوحدات المرمَّزة)"))
    _table(s.coef, 5)
    cn = None
    if int(order) == 2:
        try:
            cn = rsm.canonical(s)
        except Exception as e:  # noqa: BLE001
            st.warning(str(e))
    if cn:
        st.markdown("#### " + tr("Canonical analysis", "التحليل القانوني"))
        c1, c2 = st.columns([1, 1])
        with c1:
            pt = pd.DataFrame({tr("Factor", "العامل"): list(cn["stationary_coded"]),
                               tr("Coded", "مرمَّز"): list(cn["stationary_coded"].values()),
                               tr("Natural", "طبيعي"): [cn["stationary_natural"].get(f, np.nan) for f in cn["stationary_coded"]]})
            _table(pt, 4)
            st.caption(tr(f"Nature of the surface: **{cn['nature']}** · predicted response {cn['predicted']:.4g}"
                          + ("" if cn["in_region"] else " · the stationary point lies outside the experimental region"),
                          f"طبيعة السطح: **{cn['nature_ar']}** · الاستجابة المتوقعة {cn['predicted']:.4g}"
                          + ("" if cn["in_region"] else " · النقطة الثابتة خارج منطقة التجربة")))
        with c2:
            ev = pd.DataFrame({tr("Axis", "المحور"): cn["eigenvectors"].columns, tr("Eigenvalue", "القيمة الذاتية"): cn["eigenvalues"]})
            _table(ev, 4)
            _table(cn["eigenvectors"].reset_index().rename(columns={"index": tr("Factor", "العامل")}), 4)
    st.markdown("#### " + tr("Response surface", "سطح الاستجابة"))
    c1, c2, c3 = st.columns(3)
    fi = c1.selectbox(tr("Horizontal axis", "المحور الأفقي"), facs, key="rf_i")
    fj = c2.selectbox(tr("Vertical axis", "المحور الرأسي"), [f for f in facs if f != fi], key="rf_j")
    view = c3.radio(tr("View", "العرض"), ["contour", "surface"], horizontal=True, key="rf_v",
                    format_func=lambda v: tr("Contour", "خطوط كنتور") if v == "contour" else tr("3-D surface", "سطح ثلاثي الأبعاد"))
    hold = {}
    rest = [f for f in facs if f not in (fi, fj)]
    if rest:
        cols = st.columns(len(rest))
        for c, f in zip(cols, rest):
            hold[f] = c.slider(tr(f"{f} held at (coded)", f"{f} مثبَّت عند (مرمَّز)"), -2.0, 2.0,
                               float(cn["stationary_coded"][f]) if cn and cn["in_region"] else 0.0, 0.1, key=f"rf_h_{f}")
    gx, gy, Z = rsm.predict_grid(s, facs.index(fi), facs.index(fj), hold)
    if view == "contour":
        fig = go.Figure(go.Contour(x=gx, y=gy, z=Z, colorscale="Viridis", contours=dict(showlabels=True)))
        pts = s.data
        fig.add_trace(go.Scatter(x=pts[fi] if not coded else s.centers[fi][0] + pts[fi] * s.centers[fi][1],
                                 y=pts[fj] if not coded else s.centers[fj][0] + pts[fj] * s.centers[fj][1],
                                 mode="markers", marker=dict(color="white", size=7, line=dict(color="black", width=1)),
                                 name=tr("design points", "نقاط التصميم")))
    else:
        fig = go.Figure(go.Surface(x=gx, y=gy, z=Z, colorscale="Viridis"))
        fig.update_layout(scene=dict(xaxis_title=fi, yaxis_title=fj, zaxis_title=main))
    ch.style_academic(fig, height=520, x_title=fi, y_title=fj, legend="none", rtl=is_ar())
    _chart(fig, "rf_surf", "response_surface")
    if int(order) == 1 or (cn and (cn["nature"] == "saddle point" or not cn["in_region"])):
        st.markdown("#### " + tr("Path towards the optimum", "المسار نحو المثلى"))
        path = rsm.steepest(s, np.arange(0, 3.5, 0.5)) if int(order) == 1 else rsm.canonical_path(s, np.arange(0, 3.5, 0.5))
        _table(path, 4)
        st.caption(tr("Run a few confirmation points along this path before fixing the recommended conditions.",
                      "نفِّذ بضع نقاط تأكيدية على هذا المسار قبل تثبيت الظروف الموصى بها."))
    if len(surfaces) > 1:
        st.markdown("#### " + tr("Optimising several responses together", "أمثلة عدة استجابات معاً"))
        goals = []
        for yv in surfaces:
            c1, c2, c3, c4 = st.columns([1, 1, 1, 1])
            g = c1.selectbox(tr(f"Goal for {yv}", f"الهدف لـ {yv}"), ["max", "min", "target"], key=f"rf_g_{yv}",
                             format_func=lambda x: {"max": tr("maximise", "تعظيم"), "min": tr("minimise", "تصغير"), "target": tr("hit a target", "بلوغ قيمة")}[x])
            lo = c2.number_input(tr("Lowest acceptable", "أدنى مقبول"), value=float(df[yv].min()), key=f"rf_lo2_{yv}")
            hi = c3.number_input(tr("Highest acceptable", "أعلى مقبول"), value=float(df[yv].max()), key=f"rf_hi2_{yv}")
            tgt = c4.number_input(tr("Target", "القيمة المستهدفة"), value=float(df[yv].mean()), key=f"rf_t_{yv}") if g == "target" else None
            goals.append({"goal": g, "low": lo, "high": hi, "target": tgt})
        span = st.slider(tr("Search region (coded units)", "منطقة البحث (وحدات مرمَّزة)"), 0.5, 2.0, 1.0, 0.1, key="rf_span")
        best = rsm.optimise(list(surfaces.values()), goals, span=span)
        c1, c2 = st.columns([1, 1])
        with c1:
            _table(pd.DataFrame({tr("Factor", "العامل"): list(best["coded"]), tr("Coded", "مرمَّز"): list(best["coded"].values()),
                                 tr("Natural", "طبيعي"): [best["natural"][f] for f in best["coded"]]}), 4)
        with c2:
            _table(pd.DataFrame([{tr("Response", "الاستجابة"): k, tr("Predicted", "المتوقع"): v["predicted"],
                                  tr("Desirability", "الاستصواب"): v["desirability"]} for k, v in best["responses"].items()]), 4)
        st.success(tr(f"Overall desirability D = {best['D']:.4f} (1 is ideal, 0 means at least one response is unacceptable).",
                      f"الاستصواب الكلي D = {best['D']:.4f} (الواحد مثالي، والصفر يعني أن استجابة واحدة على الأقل غير مقبولة)."))
    txt = d2r.interpret_rsm(s, cn, _lang())
    insight(txt.replace("\n", "<br>"))
    meth, refs = d2r.methodology("rsm", _lang(), design="central composite", order=int(order), factors=facs,
                                 responses=list(surfaces), alpha_type="rotatable", desirability=len(surfaces) > 1)
    _meth_block(meth, refs, "rf")
    sheets = {"ANOVA": s.anova, "Coefficients": s.coef}
    if cn:
        sheets["Canonical"] = pd.DataFrame({"Factor": list(cn["stationary_coded"]), "Coded": list(cn["stationary_coded"].values()),
                                            "Natural": [cn["stationary_natural"].get(f, np.nan) for f in cn["stationary_coded"]]})
    _exports(sheets, "response_surface", "rf", meth, refs, txt, tr("Response surface analysis", "تحليل سطح الاستجابة"))
    _code(d2r.code("rsm", factors=facs, y=main, order=int(order)), "rf_code")


def _meth_block(meth, refs, key):
    with st.expander(tr("📝 Methodology paragraph & references", "📝 فقرة المنهجية والمراجع"), expanded=False):
        st.text_area("m", meth, height=170, key=f"{key}_meth", label_visibility="collapsed")
        st.markdown("\n".join(f"- {x}" for x in refs))


def _exports(sheets, fname, key, meth, refs, interp, title):
    c1, c2 = st.columns(2)
    with c1:
        excel_download(sheets, f"{fname}.xlsx", key=f"{key}_xl")
    with c2:
        sec = [("h", tr("Methodology", "المنهجية")), ("p", meth)]
        for nm, t in sheets.items():
            sec += [("h", nm), ("table", _fmt(t))]
        sec += [("h", tr("Interpretation", "التفسير")), ("bullets", [x.lstrip("• ") for x in interp.split("\n") if x.strip()]),
                ("h", tr("References", "المراجع")), ("bullets", refs)]
        st.download_button(tr("⬇️ Word report", "⬇️ تقرير Word"), rp.to_docx(sec, title, is_ar()), f"{fname}.docx", key=f"{key}_docx")


def _fmt(t):
    out = t.copy()
    for c in out.columns:
        if c == "p-value":
            out[c] = out[c].map(lambda v: _fp(v) if isinstance(v, (float, np.floating)) else v)
        elif pd.api.types.is_float_dtype(out[c]):
            out[c] = out[c].map(lambda v: "" if pd.isna(v) else f"{v:.4f}")
    return out.astype(str).replace("nan", "")


# ==========================================================  screening
def render_screening(guided: bool):
    sub = st.tabs([tr("🏗️ Build a design", "🏗️ بناء تصميم"), tr("🔍 Analyse the effects", "🔍 تحليل الآثار"),
                   tr("🎯 Taguchi", "🎯 تاغوتشي")])
    with sub[0], guard():
        _screen_build(guided)
    with sub[1], guard():
        _screen_fit(guided)
    with sub[2], guard():
        _taguchi(guided)


def _screen_build(guided):
    if guided:
        st.caption("ℹ️ " + tr("Screening designs find the few factors that matter among many, with as few runs as possible. "
                              "In a resolution IV design main effects are clear of two-factor interactions; in resolution III "
                              "they are not, so follow it with a confirmation or fold-over run.",
                              "تهدف تصاميم الفرز إلى تحديد العوامل القليلة المؤثرة بين كثير منها بأقل عدد من المعاملات. في تصاميم "
                              "الرتبة الرابعة تكون الآثار الرئيسية خالية من التداخل مع التفاعلات الثنائية، وفي الرتبة الثالثة لا "
                              "تكون كذلك، فاتبعها بتجربة تأكيدية أو بتصميم مطوي."))
    c1, c2 = st.columns([1.4, 1])
    kind = c1.selectbox(tr("Design", "التصميم"), ["frac", "pb"], key="sc_kind",
                        format_func=lambda x: tr("Fractional factorial 2^(k−p)", "عاملي جزئي 2^(k−p)") if x == "frac" else tr("Plackett-Burman", "بلاكيت-بيرمان"))
    if kind == "frac":
        k = c2.number_input(tr("Factors", "عدد العوامل"), 3, 11, 7, key="sc_k")
        opts = sorted({p for (kk, p) in rsm.GENERATORS if kk == int(k)})
        if not opts:
            st.warning(tr("No tabulated fraction for this number of factors — use a full factorial or Plackett-Burman.",
                          "لا يوجد كسر مجدول لهذا العدد من العوامل — استخدم تصميماً عاملياً كاملاً أو بلاكيت-بيرمان."))
            return
        p = st.select_slider(tr("Fraction 1/2^p", "الكسر 1/2^p"), opts, value=max(opts), key="sc_p",
                             format_func=lambda p_: f"1/{2 ** p_} → {2 ** (int(k) - p_)} " + tr("runs", "معاملة"))
        ctr = st.number_input(tr("Centre points (to test curvature)", "نقاط مركزية (لاختبار الانحناء)"), 0, 10, 0, key="sc_c")
        d = rsm.frac_factorial(int(k), int(p), center=int(ctr), randomize=True, seed=11)
        c1, c2, c3 = st.columns(3)
        c1.metric(tr("Runs", "المعاملات"), d.info["runs"])
        c2.metric(tr("Resolution", "الرتبة"), "I" * d.info["resolution"] if d.info["resolution"] < 4 else ("IV" if d.info["resolution"] == 4 else "V+"))
        c3.metric(tr("Fraction", "الكسر"), d.info["fraction"])
        st.caption(tr("Generators: ", "المولِّدات: ") + ", ".join(d.info["generators"]))
        st.caption(d.info["defining relation"])
        if d.alias is not None:
            with st.expander(tr("Alias structure", "هيكل التداخل"), expanded=guided):
                _table(d.alias, 0)
    else:
        n = c2.selectbox(tr("Runs", "عدد المعاملات"), [12, 20, 24], key="sc_n")
        k = st.number_input(tr("Factors", "عدد العوامل"), 2, int(n) - 1, min(11, int(n) - 1), key="sc_pbk")
        d = rsm.plackett_burman(int(n), int(k), seed=11)
        st.caption(tr("Main effects are orthogonal; each is partially aliased with several two-factor interactions.",
                      "الآثار الرئيسية متعامدة، ويتداخل كل منها جزئياً مع عدة تفاعلات ثنائية."))
    _table(d.book, 2)
    c1, c2 = st.columns(2)
    with c1:
        csv_download(d.book, "screening_design.csv", key="sc_csv")
    with c2:
        excel_download({"design": d.book}, "screening_design.xlsx", key="sc_xl")


def _screen_fit(guided):
    if not has_data():
        _need("screening_demo", "Demo – 2^(7-4) screening (synthetic)", tr("🧪 Demo: screening seven factors", "🧪 تجريبي: فرز سبعة عوامل"))
        return
    df = get_memory()
    num, _, _ = _design_columns(df)
    num = num or [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    twolev = [c for c in num if df[c].nunique() == 2]
    c1, c2 = st.columns([2, 1])
    facs = c1.multiselect(tr("Two-level factors", "العوامل ثنائية المستوى"), num, twolev[:11], key="sf_f")
    rest = [c for c in num if c not in facs]
    y = c2.selectbox(tr("Response", "الاستجابة"), rest, _prefer(rest, (), ("yield", "response", "y")), key="sf_y")
    if len(facs) < 2 or not y:
        st.info(tr("Choose at least two two-level factors and a response.", "اختر عاملين ثنائيي المستوى على الأقل واستجابة."))
        return
    order = st.radio(tr("Effects up to", "الآثار حتى"), [1, 2, 3], horizontal=True, key="sf_o",
                     format_func=lambda o: {1: tr("main effects", "الآثار الرئيسية"), 2: tr("two-factor interactions", "التفاعلات الثنائية"),
                                            3: tr("three-factor interactions", "التفاعلات الثلاثية")}[o])
    n_terms = sum(len(list(__import__("itertools").combinations(facs, r))) for r in range(1, int(order) + 1))
    if n_terms >= len(df):
        st.warning(tr(f"{n_terms} effects cannot be estimated from {len(df)} runs — lower the order.",
                      f"لا يمكن تقدير {n_terms} أثراً من {len(df)} معاملة — اخفض الرتبة."))
        return
    eff = rsm.effects(df, y, facs, int(order))
    c1, c2 = st.columns([1, 1])
    with c1:
        _table(eff, 4)
        st.caption(tr(f"Lenth's margin of error = {eff['Margin of error (ME)'].iloc[0]:.4g} · simultaneous = {eff['Simultaneous (SME)'].iloc[0]:.4g}",
                      f"هامش الخطأ لـ Lenth = {eff['Margin of error (ME)'].iloc[0]:.4g} · المتزامن = {eff['Simultaneous (SME)'].iloc[0]:.4g}"))
    with c2:
        hn = rsm.half_normal(eff)
        sig = hn["|Estimate|"] >= hn["Margin of error (ME)"]
        fig = go.Figure(go.Scatter(x=hn["Half-normal quantile"], y=hn["|Estimate|"], mode="markers+text",
                                   text=[t if s else "" for t, s in zip(hn["Effect"], sig)], textposition="top left",
                                   marker=dict(size=10, color=[PAL[1] if s else PAL[0] for s in sig])))
        ch.style_academic(fig, height=380, x_title=tr("Half-normal quantile", "كمية نصف طبيعية"),
                          y_title=tr("|Effect|", "القيمة المطلقة للأثر"), legend="none", rtl=is_ar())
        _chart(fig, "sf_hn", "half_normal")
    srt = eff.sort_values("Contribution %", ascending=False).head(15)
    fig = go.Figure(go.Bar(x=srt["Estimate"].abs(), y=srt["Effect"], orientation="h", marker_color=PAL[0]))
    fig.add_vline(x=float(eff["Margin of error (ME)"].iloc[0]), line=dict(dash="dash", color=PAL[1]))
    ch.style_academic(fig, height=420, x_title=tr("|Effect|", "القيمة المطلقة للأثر"), y_title="", legend="none", rtl=is_ar())
    fig.update_yaxes(autorange="reversed")
    _chart(fig, "sf_par", "pareto_effects")
    act = eff[eff["Estimate"].abs() >= eff["Margin of error (ME)"]]["Effect"].tolist()
    insight(tr(f"Active effects (beyond Lenth's margin of error): {', '.join(act) or 'none'}. "
               "Carry these factors forward to a response surface design and drop the rest.",
               f"الآثار الفعّالة (التي تتجاوز هامش خطأ Lenth): {'، '.join(act) if act else 'لا يوجد'}. "
               "انقل هذه العوامل إلى تصميم سطح استجابة واستبعد الباقي."))
    meth, refs = d2r.methodology("screening", _lang(), k=len(facs), p=max(len(facs) - int(np.log2(max(len(df), 2))), 1),
                                 res=4, runs=len(df))
    _meth_block(meth, refs, "sf")
    _exports({"Effects": eff}, "screening_analysis", "sf", meth, refs,
             tr("Active effects: ", "الآثار الفعّالة: ") + (", ".join(act) or "—"), tr("Screening analysis", "تحليل الفرز"))
    _code(d2r.code("screening", factors=facs, y=y), "sf_code")


def _taguchi(guided):
    st.caption(tr("Taguchi arrays study several factors at two or three levels in very few runs, and judge a setting by its "
                  "signal-to-noise ratio as well as its mean.",
                  "تدرس مصفوفات تاغوتشي عدة عوامل بمستويين أو ثلاثة في عدد قليل جداً من المعاملات، وتحكم على الضبط بنسبة الإشارة "
                  "إلى الضوضاء إلى جانب المتوسط."))
    arr = st.selectbox(tr("Orthogonal array", "المصفوفة المتعامدة"), list(rsm.TAGUCHI), 4, key="tg_a")
    spec = rsm.TAGUCHI[arr]
    st.caption(tr(f"{spec['runs']} runs · {len(spec['levels'])} columns · levels {sorted(set(spec['levels']))}",
                  f"{spec['runs']} معاملة · {len(spec['levels'])} عمود · المستويات {sorted(set(spec['levels']))}"))
    if not has_data():
        _table(rsm.taguchi_array(arr).book, 0)
        csv_download(rsm.taguchi_array(arr).book, "taguchi_array.csv", key="tg_csv")
        _need("taguchi_demo", "Demo – Taguchi L9 seed priming (synthetic)", tr("🧪 Demo: Taguchi L9 seed priming", "🧪 تجريبي: تاغوتشي L9 لتنشيط البذور"))
        return
    df = get_memory()
    with st.expander(tr("🧪 Demo experiment", "🧪 تجربة تجريبية"), expanded=False):
        _demo("taguchi_demo", "Demo – Taguchi L9 seed priming (synthetic)", "d2_tg2", tr("🧪 Taguchi L9 seed priming", "🧪 تاغوتشي L9 لتنشيط البذور"))
        _warn_demo()
    cats = _cat_cols(df, 6)
    num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    c1, c2 = st.columns([2, 1])
    facs = c1.multiselect(tr("Factor columns", "أعمدة العوامل"), list(df.columns), [c for c in cats if df[c].nunique() <= 3][:4], key="tg_f")
    reps = c2.multiselect(tr("Response column(s) — several if the run was repeated", "أعمدة الاستجابة — عدة أعمدة إن كُررت المعاملة"),
                          num, [c for c in num if c not in facs and "germination" in c.lower()][:3] or [c for c in num if c not in facs][:1], key="tg_r")
    kind = st.radio(tr("Quality characteristic", "خاصية الجودة"), list(rsm.SN), horizontal=True, key="tg_k", format_func=lambda s: _t(rsm.SN[s]))
    tgt = st.number_input(tr("Target value", "القيمة المستهدفة"), value=float(df[reps[0]].mean()) if reps else 0.0, key="tg_t") if kind == "nominal" else None
    if not facs or not reps:
        return
    out = rsm.taguchi_analysis(df, reps[0], facs, kind, tgt, rep_cols=reps)
    st.markdown("#### " + tr("Response table", "جدول الاستجابة"))
    _table(out["response_table"], 4)
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure()
        for i, f in enumerate(facs):
            m = out["means"][f]
            fig.add_trace(go.Scatter(x=[f"{f}={lv}" for lv in m.index], y=m.values, mode="lines+markers", name=f, line=dict(color=PAL[i % len(PAL)])))
        ch.style_academic(fig, height=360, x_title=tr("Factor level", "مستوى العامل"), y_title=tr("Mean response", "متوسط الاستجابة"),
                          legend="bottom", rtl=is_ar())
        _chart(fig, "tg_mean", "taguchi_means")
    with c2:
        if out["sn"]:
            fig = go.Figure()
            for i, f in enumerate(facs):
                m = out["sn"][f]
                fig.add_trace(go.Scatter(x=[f"{f}={lv}" for lv in m.index], y=m.values, mode="lines+markers", name=f, line=dict(color=PAL[i % len(PAL)])))
            ch.style_academic(fig, height=360, x_title=tr("Factor level", "مستوى العامل"), y_title=tr("S/N ratio (dB)", "نسبة الإشارة إلى الضوضاء (dB)"),
                              legend="bottom", rtl=is_ar())
            _chart(fig, "tg_sn", "taguchi_sn")
        else:
            st.info(tr("Give at least two response columns (repeated measurements of each run) to obtain signal-to-noise ratios.",
                       "أعطِ عمودي استجابة على الأقل (قياسات مكررة لكل معاملة) للحصول على نسب الإشارة إلى الضوضاء."))
    best = " · ".join(f"{f} = {v}" for f, v in out["optimal"].items())
    st.success(tr(f"Optimal combination: {best} — predicted response {out['predicted_optimum']:.4g} (grand mean {out['grand_mean']:.4g}).",
                  f"التركيب الأمثل: {best} — الاستجابة المتوقعة {out['predicted_optimum']:.4g} (المتوسط العام {out['grand_mean']:.4g})."))
    insight(tr("Rank 1 is the factor with the widest spread between its level means, so it controls the response most; "
               "confirm the predicted optimum with a verification run before adopting it.",
               "العامل صاحب الرتبة الأولى هو الأوسع مدى بين متوسطات مستوياته، فهو الأكثر تحكماً في الاستجابة؛ وأكِّد المثلى "
               "المتوقعة بتجربة تحقق قبل اعتمادها."))
    meth, refs = d2r.methodology("taguchi", _lang(), array=arr.split(" ")[0], sn=kind)
    _meth_block(meth, refs, "tg")
    _exports({"Response table": out["response_table"]}, "taguchi_analysis", "tg", meth, refs, best, tr("Taguchi analysis", "تحليل تاغوتشي"))
    _code(d2r.code("taguchi", factors=facs, y=reps[0]), "tg_code")


# ==========================================================  stability across environments
def render_stability(guided: bool):
    if not has_data():
        _need("stability_demo", "Demo – 12 wheat genotypes × 8 environments (synthetic)",
              tr("🧪 Demo: 12 genotypes × 8 environments", "🧪 تجريبي: 12 تركيباً × 8 بيئات"))
        return
    df = get_memory()
    st.caption(tr(f"Active dataset: **{active_name()}** — {df.shape[0]} rows × {df.shape[1]} columns",
                  f"البيانات النشطة: **{active_name()}** — {df.shape[0]} صف × {df.shape[1]} عمود"))
    with st.expander(tr("🧪 Demo trial", "🧪 تجربة تجريبية"), expanded=False):
        _demo("stability_demo", "Demo – 12 wheat genotypes × 8 environments (synthetic)", "d2_st2",
              tr("🧪 12 genotypes × 8 environments", "🧪 12 تركيباً × 8 بيئات"))
        _warn_demo()
    if guided:
        st.caption("ℹ️ " + tr("A genotype is stable when its performance follows the environments predictably. Eberhart & Russell "
                              "look for a high mean with b = 1 and no deviation from regression; AMMI and GGE show the same "
                              "information as a biplot, and tell you which genotype wins where.",
                              "التركيب الوراثي ثابت إذا تبع أداؤه البيئات على نحو يمكن التنبؤ به. يبحث إبرهارت وراسل عن متوسط "
                              "مرتفع مع b = 1 وانعدام الانحراف عن الانحدار؛ ويعرض AMMI وGGE المعلومات نفسها في مخطط ثنائي، "
                              "ويبيّنان أي تركيب يتفوق في أي بيئة."))
    cats = _cat_cols(df, 200)
    num = _num_cols(df) or [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    c1, c2, c3, c4 = st.columns(4)
    y = c1.selectbox(tr("Trait", "الصفة"), num, key="gx_y")
    g = c2.selectbox(tr("Genotype / treatment", "التركيب الوراثي / المعاملة"), cats,
                     _prefer(cats, ("genotype", "variety", "line", "entry", "cultivar", "treatment"), ("genotype", "variety", "line")), key="gx_g")
    envs = [c for c in cats if c != g]
    e = c3.selectbox(tr("Environment", "البيئة"), envs,
                     _prefer(envs, ("environment", "env", "location", "site", "year", "season"), ("environment", "location", "site")), key="gx_e")
    reps_opts = [None] + [c for c in cats if c not in (g, e)]
    rep = c4.selectbox(tr("Replicate / block (optional)", "المكرر / القطاع (اختياري)"), reps_opts,
                       _prefer(reps_opts[1:], ("block", "rep", "replicate", "replication"), ("block", "rep")) + 1 if len(reps_opts) > 1 else 0,
                       key="gx_r", format_func=lambda c: tr("— none —", "— لا يوجد —") if c is None else c)
    raw = gxe.gxe_table(df, g, e, y)
    try:
        means = gxe.check_table(raw)
    except ValueError as ex:
        st.warning(_msg(ex) + tr("  Choose the columns that identify the genotype and the environment of each plot.",
                                 "  اختر العمودين اللذين يحددان التركيب الوراثي والبيئة لكل قطعة."))
        return
    if raw.isna().any().any():
        st.caption(tr(f"{int(raw.isna().sum().sum())} genotype × environment cells were empty and were filled from the "
                      "additive model before the analysis.",
                      f"كانت {int(raw.isna().sum().sum())} خلية من خلايا التركيب × البيئة فارغة، ومُلئت من النموذج الجمعي قبل التحليل."))
    mse, dfe, reps = 0.0, 0, 1
    if rep:
        mse, dfe = gxe.pooled_error(df, g, e, y, rep)
        reps = int(df.groupby([g, e])[y].size().median())
        st.caption(tr(f"Pooled error mean square = {mse:.5g} on {dfe} degrees of freedom · {reps} replicates per environment",
                      f"متوسط مربعات الخطأ المجمع = {mse:.5g} بـ {dfe} درجة حرية · {reps} مكررات في كل بيئة"))
    for _k in ("_gx_er", "_gx_vm", "_gx_ammi", "_gx_gge", "_gx_np"):
        st.session_state.pop(_k, None)
    sub = st.tabs([tr("📉 Eberhart & Russell", "📉 إبرهارت وراسل"), tr("📊 Stability variances", "📊 تباينات الثبات"),
                   tr("🧬 AMMI", "🧬 AMMI"), tr("🗺️ GGE biplot", "🗺️ مخطط GGE"), tr("🔢 Non-parametric", "🔢 لامعلمي"),
                   tr("🏁 Overall ranking", "🏁 الترتيب الإجمالي")])
    with sub[0], guard():
        er = gxe.eberhart_russell(means, reps, mse)
        st.markdown("#### " + tr("Joint regression analysis of variance", "تحليل التباين للانحدار المشترك"))
        _table(er.anova[~er.anova["Source"].str.startswith("    ")], 4)
        with st.expander(tr("Deviations of each genotype", "انحرافات كل تركيب وراثي"), expanded=False):
            _table(er.anova[er.anova["Source"].str.startswith("    ")], 4)
        st.caption(tr("Degrees of freedom follow Eberhart & Russell (1966); agricolae splits only the interaction, so its "
                      "pooled-deviation df is (g−1)(e−2). The sums of squares are identical.",
                      "تتبع درجات الحرية إبرهارت وراسل (1966)؛ أما agricolae فتجزّئ التفاعل وحده فتكون درجات حرية الانحرافات "
                      "المجمعة لديها (g−1)(e−2). ومجاميع المربعات متطابقة."))
        st.markdown("#### " + tr("Stability parameters", "معالم الثبات"))
        _table(er.table, 4)
        c1, c2 = st.columns([1.3, 1])
        with c1:
            fig = go.Figure()
            idx = er.env_index.sort_values()
            for i, gn in enumerate(means.index):
                row = er.table[er.table["Genotype"] == gn].iloc[0]
                fig.add_trace(go.Scatter(x=idx.values, y=row["Mean"] + row["b"] * idx.values, mode="lines",
                                         name=str(gn), line=dict(color=PAL[i % len(PAL)], width=2)))
            fig.add_trace(go.Scatter(x=idx.values, y=means.to_numpy().mean() + idx.values, mode="lines",
                                     name=tr("b = 1 (average)", "b = 1 (المتوسط)"), line=dict(color="#888", dash="dash", width=3)))
            ch.style_academic(fig, height=460, x_title=tr("Environmental index", "الدليل البيئي"), y_title=y, legend="bottom", rtl=is_ar())
            _chart(fig, "gx_reg", "eberhart_regressions")
        with c2:
            t = er.table
            fig = go.Figure(go.Scatter(x=t["b"], y=t["Mean"], mode="markers+text", text=t["Genotype"], textposition="top center",
                                       marker=dict(size=11, color=PAL[0])))
            fig.add_vline(x=1, line=dict(dash="dash", color="#888"))
            fig.add_hline(y=float(t["Mean"].mean()), line=dict(dash="dash", color="#888"))
            ch.style_academic(fig, height=460, x_title=tr("Regression coefficient b", "معامل الانحدار b"), y_title=tr("Mean", "المتوسط"),
                              legend="none", rtl=is_ar())
            _chart(fig, "gx_fw", "finlay_wilkinson")
        insight(d2r.interpret_stability(er, 0.05, _lang()).replace("\n", "<br>"))
        st.session_state["_gx_er"] = er
    with sub[1], guard():
        vm = gxe.variance_measures(means, reps, mse)
        _table(vm, 4)
        fig = go.Figure(go.Bar(x=vm["Genotype"].astype(str), y=vm["% of G×E"], marker_color=PAL[0]))
        ch.style_academic(fig, height=380, x_title=tr("Genotype", "التركيب الوراثي"),
                          y_title=tr("% of the interaction sum of squares", "% من مجموع مربعات التفاعل"), legend="none", rtl=is_ar())
        _chart(fig, "gx_eco", "ecovalence")
        insight(tr("Wricke's ecovalence splits the interaction among the genotypes: a small share means the genotype "
                   "contributes little to the interaction and therefore behaves consistently. Shukla's stability variance "
                   "ranks them identically and can be tested against the pooled error.",
                   "تقسم القيمة البيئية لفريكه التفاعل بين التراكيب الوراثية: فالنصيب الصغير يعني أن التركيب يسهم قليلاً في "
                   "التفاعل ومن ثم يسلك سلوكاً متسقاً. ويرتبها تباين الثبات لشوكلا الترتيب نفسه ويمكن اختباره مقابل الخطأ المجمع."))
        st.session_state["_gx_vm"] = vm
    with sub[2], guard():
        a = gxe.ammi(means, reps, mse, dfe)
        st.markdown("#### " + tr("AMMI analysis of variance", "تحليل تباين AMMI"))
        _table(a.anova, 4)
        _table(a.pcs, 4)
        c1, c2 = st.columns(2)
        axis = c1.selectbox(tr("Biplot", "المخطط الثنائي"), ["ammi1", "ammi2"], key="gx_ax",
                            format_func=lambda x: tr("AMMI1: mean vs IPCA1", "AMMI1: المتوسط مقابل المحور الأول") if x == "ammi1"
                            else tr("AMMI2: IPCA1 vs IPCA2", "AMMI2: المحور الأول مقابل الثاني"))
        sc = a.scores
        gsc, esc = sc[sc["type"] == "GEN"], sc[sc["type"] == "ENV"]
        fig = go.Figure()
        if axis == "ammi1":
            fig.add_trace(go.Scatter(x=gsc["Mean"], y=gsc["PC1"], mode="markers+text", text=gsc.index, textposition="top center",
                                     marker=dict(size=11, color=PAL[0]), name=tr("Genotypes", "التراكيب")))
            fig.add_trace(go.Scatter(x=esc["Mean"], y=esc["PC1"], mode="markers+text", text=esc.index, textposition="bottom center",
                                     marker=dict(size=13, color=PAL[1], symbol="diamond"), name=tr("Environments", "البيئات")))
            fig.add_hline(y=0, line=dict(color="#888", dash="dash"))
            fig.add_vline(x=float(means.to_numpy().mean()), line=dict(color="#888", dash="dash"))
            xt, yt = y, f"IPCA1 ({a.pcs['% of G×E'].iloc[0]:.1f}%)"
        else:
            if "PC2" not in gsc:
                gsc, esc = gsc.assign(PC2=0.0), esc.assign(PC2=0.0)
            for nm, d_, col, sym in ((tr("Genotypes", "التراكيب"), gsc, PAL[0], "circle"), (tr("Environments", "البيئات"), esc, PAL[1], "diamond")):
                fig.add_trace(go.Scatter(x=d_["PC1"], y=d_["PC2"], mode="markers+text", text=d_.index, textposition="top center",
                                         marker=dict(size=11, color=col, symbol=sym), name=nm))
            for _, r in esc.iterrows():
                fig.add_shape(type="line", x0=0, y0=0, x1=r["PC1"], y1=r["PC2"], line=dict(color=PAL[1], width=1))
            fig.add_hline(y=0, line=dict(color="#888", dash="dash"))
            fig.add_vline(x=0, line=dict(color="#888", dash="dash"))
            xt = f"IPCA1 ({a.pcs['% of G×E'].iloc[0]:.1f}%)"
            yt = f"IPCA2 ({a.pcs['% of G×E'].iloc[1]:.1f}%)" if len(a.pcs) > 1 else "IPCA2"
        ch.style_academic(fig, height=540, x_title=xt, y_title=yt, legend="bottom", rtl=is_ar())
        _chart(fig, "gx_ammi", "ammi_biplot")
        c2.caption(tr("Genotypes near the horizontal line (IPCA1 ≈ 0) interact little with the environments; those far "
                      "from it are specifically adapted.",
                      "التراكيب القريبة من الخط الأفقي (المحور الأول ≈ صفر) قليلة التفاعل مع البيئات، والبعيدة عنه متأقلمة تأقلماً نوعياً."))
        st.markdown("#### " + tr("AMMI stability value and yield-stability index", "قيمة ثبات AMMI ودليل المحصول والثبات"))
        _table(a.index, 4)
        insight(tr(f"The first axis explains {a.pcs['% of G×E'].iloc[0]:.1f}% of the interaction and the first two "
                   f"{a.pcs['Cumulative %'].iloc[min(1, len(a.pcs) - 1)]:.1f}%. The yield-stability index adds the rank of the "
                   "mean to the rank of the AMMI stability value, so the lowest YSI combines yield with stability: "
                   + ", ".join(map(str, a.index.nsmallest(3, "YSI")["Genotype"])) + ".",
                   f"يفسّر المحور الأول {a.pcs['% of G×E'].iloc[0]:.1f}% من التفاعل، والمحوران الأولان "
                   f"{a.pcs['Cumulative %'].iloc[min(1, len(a.pcs) - 1)]:.1f}%. ويجمع دليل المحصول والثبات رتبة المتوسط إلى "
                   "رتبة قيمة ثبات AMMI، فأقل قيمة له تجمع المحصول بالثبات: "
                   + "، ".join(map(str, a.index.nsmallest(3, "YSI")["Genotype"])) + "."))
        st.session_state["_gx_ammi"] = a
    with sub[3], guard():
        c1, c2 = st.columns(2)
        svp = c1.radio(tr("Scaling", "التحجيم"), ["symmetric", "genotype", "environment"], horizontal=True, key="gx_svp",
                       format_func=lambda s: {"symmetric": tr("Symmetric", "متماثل"), "genotype": tr("Entry view (compare genotypes)", "عرض السلالات (مقارنة التراكيب)"),
                                              "environment": tr("Tester view (compare environments)", "عرض البيئات (مقارنة البيئات)")}[s])
        view = c2.radio(tr("View", "العرض"), ["which", "mean"], horizontal=True, key="gx_gv",
                        format_func=lambda v: tr("Which-won-where polygon", "مضلّع «من فاز أين»") if v == "which" else tr("Mean vs stability", "المتوسط مقابل الثبات"))
        gg = gxe.gge(means, svp=svp)
        sc = gg["scores"]
        gsc, esc = sc[sc["type"] == "GEN"], sc[sc["type"] == "ENV"]
        fig = go.Figure()
        if "PC2" not in gsc:
            gsc, esc = gsc.assign(PC2=0.0), esc.assign(PC2=0.0)
        fig.add_trace(go.Scatter(x=gsc["PC1"], y=gsc["PC2"], mode="markers+text", text=gsc.index, textposition="top center",
                                 marker=dict(size=10, color=PAL[0]), name=tr("Genotypes", "التراكيب")))
        fig.add_trace(go.Scatter(x=esc["PC1"], y=esc["PC2"], mode="markers+text", text=esc.index, textposition="bottom center",
                                 marker=dict(size=13, color=PAL[1], symbol="diamond"), name=tr("Environments", "البيئات")))
        for _, r in esc.iterrows():
            fig.add_shape(type="line", x0=0, y0=0, x1=r["PC1"], y1=r["PC2"], line=dict(color=PAL[1], width=1))
        if view == "which":
            poly = gg["polygon"]
            px = [gsc.loc[p, "PC1"] for p in poly] + [gsc.loc[poly[0], "PC1"]]
            py = [gsc.loc[p, "PC2"] for p in poly] + [gsc.loc[poly[0], "PC2"]]
            fig.add_trace(go.Scatter(x=px, y=py, mode="lines", line=dict(color=PAL[2], width=2), name=tr("Polygon", "المضلّع")))
        else:
            aec = gg["aec"]
            fig.add_trace(go.Scatter(x=[-2 * aec[0], 2 * aec[0]], y=[-2 * aec[1], 2 * aec[1]], mode="lines",
                                     line=dict(color=PAL[3], width=2, dash="dot"), name=tr("Average environment axis", "محور البيئة المتوسطة")))
        fig.add_hline(y=0, line=dict(color="#888", dash="dash"))
        fig.add_vline(x=0, line=dict(color="#888", dash="dash"))
        ch.style_academic(fig, height=560, x_title=f"PC1 ({gg['variance'].iloc[0]:.1f}%)",
                          y_title=f"PC2 ({gg['variance'].iloc[1]:.1f}%)" if len(gg["variance"]) > 1 else "PC2", legend="bottom", rtl=is_ar())
        fig.update_yaxes(scaleanchor="x", scaleratio=1)
        _chart(fig, "gx_gge", "gge_biplot")
        win = pd.DataFrame({tr("Environment", "البيئة"): list(gg["winners"]), tr("Winning genotype", "التركيب الفائز"): list(gg["winners"].values())})
        c1, c2 = st.columns([1, 1.2])
        with c1:
            _table(win, 0)
        with c2:
            _table(gg["ranking"], 4)
        groups = {}
        for env, w in gg["winners"].items():
            groups.setdefault(w, []).append(env)
        mega = "; ".join(f"{w}: {', '.join(map(str, v))}" for w, v in groups.items())
        insight(tr(f"The two axes hold {gg['variance'].iloc[:2].sum():.1f}% of the genotype plus interaction variation. "
                   f"Winners by environment group — {mega}. More than one winner suggests separate mega-environments, "
                   "which argues for recommending different cultivars by region rather than one for all.",
                   f"يحمل المحوران {gg['variance'].iloc[:2].sum():.1f}% من تباين التركيب الوراثي والتفاعل. "
                   f"الفائزون حسب مجموعات البيئات — {mega}. ووجود أكثر من فائز يشير إلى بيئات كبرى منفصلة، مما يرجّح "
                   "التوصية بأصناف مختلفة حسب المنطقة بدل صنف واحد للجميع."))
        st.session_state["_gx_gge"] = gg
    with sub[4], guard():
        npar = gxe.nonparametric(means)
        _table(npar["table"], 4)
        _table(npar["tests"], 4)
        st.caption(tr("S¹ and S² measure how much a genotype's rank moves across environments; the Z statistics test "
                      "whether that movement exceeds chance. Kang's rank-sum adds the yield rank to the stability rank.",
                      "يقيس S¹ وS² مقدار تغيّر رتبة التركيب الوراثي بين البيئات؛ وتختبر إحصاءات Z ما إذا كان ذلك التغيّر "
                      "يتجاوز الصدفة. ويضيف مجموع رتب كانغ رتبة المحصول إلى رتبة الثبات."))
        st.session_state["_gx_np"] = npar
    with sub[5], guard():
        parts = []
        if "_gx_ammi" in st.session_state:
            parts.append((st.session_state["_gx_ammi"].index, ["Mean", "ASV", "YSI"]))
        if "_gx_vm" in st.session_state:
            parts.append((st.session_state["_gx_vm"], ["Shukla σ²"]))
        if "_gx_er" in st.session_state:
            parts.append((st.session_state["_gx_er"].table, ["b", "S²d"]))
        if "_gx_np" in st.session_state:
            parts.append((st.session_state["_gx_np"]["table"], ["S¹", "Kang rank-sum"]))
        if not parts:
            st.info(tr("Open the other tabs first so their measures can be combined here.", "افتح التبويبات الأخرى أولاً لتُجمع مقاييسها هنا."))
            return
        cons = gxe.consensus(*parts)
        _table(cons, 4)
        st.success(tr(f"Most consistent across the measures: {', '.join(map(str, cons['Genotype'].head(3)))}.",
                      f"الأكثر اتساقاً عبر المقاييس: {'، '.join(map(str, cons['Genotype'].head(3)))}."))
        meth, refs = d2r.methodology("stability", _lang(), methods=("eberhart", "shukla", "ammi", "gge", "nonpar"),
                                     n_gen=means.shape[0], n_env=means.shape[1])
        _meth_block(meth, refs, "gx")
        sheets = {"GxE means": means.reset_index()}
        if "_gx_er" in st.session_state:
            sheets["Eberhart-Russell"] = st.session_state["_gx_er"].table
            sheets["Joint regression ANOVA"] = st.session_state["_gx_er"].anova
        if "_gx_vm" in st.session_state:
            sheets["Stability variances"] = st.session_state["_gx_vm"]
        if "_gx_ammi" in st.session_state:
            sheets["AMMI ANOVA"] = st.session_state["_gx_ammi"].anova
            sheets["AMMI axes"] = st.session_state["_gx_ammi"].pcs
            sheets["AMMI scores"] = st.session_state["_gx_ammi"].scores.reset_index()
            sheets["AMMI index"] = st.session_state["_gx_ammi"].index
        if "_gx_np" in st.session_state:
            sheets["Non-parametric"] = st.session_state["_gx_np"]["table"]
        sheets["Consensus"] = cons
        _exports(sheets, "stability_analysis", "gx", meth, refs,
                 d2r.interpret_stability(st.session_state["_gx_er"], 0.05, _lang()) if "_gx_er" in st.session_state else "",
                 tr("Stability analysis", "تحليل الثبات"))
        _code(d2r.code("stability", y=y, gen=g, env=e, rep=rep or "block", reps=reps), "gx_code")


# ==========================================================  incomplete blocks
def render_ibd(guided: bool):
    sub = st.tabs([tr("🏗️ Build a design", "🏗️ بناء تصميم"), tr("📊 Analyse", "📊 التحليل"),
                   tr("🌱 Augmented nursery", "🌱 المشتل المعزز")])
    with sub[0], guard():
        _ibd_build(guided)
    with sub[1], guard():
        _ibd_fit(guided)
    with sub[2], guard():
        _augmented(guided)


def _ibd_build(guided):
    if guided:
        st.caption("ℹ️ " + tr("When a complete block would be too large to stay uniform — many varieties in one field — put the "
                              "entries in small incomplete blocks instead. A balanced design compares every pair with the same "
                              "precision; a lattice or α-design needs far fewer plots and is resolvable, so whole replicates can "
                              "be dropped or managed separately.",
                              "عندما يكون القطاع الكامل أكبر من أن يبقى متجانساً — كثير من الأصناف في حقل واحد — وزِّع السلالات "
                              "في قطاعات صغيرة غير كاملة. التصميم المتوازن يقارن كل زوج بالدقة نفسها، أما التصميم الشبكي أو "
                              "تصميم ألفا فيحتاج قطعاً أقل بكثير وهو قابل للتجزئة، فيمكن استبعاد مكررات كاملة أو إدارتها منفصلة."))
    c1, c2 = st.columns([1.4, 1])
    kind = c1.selectbox(tr("Design", "التصميم"), ["alpha", "lattice", "bib"], key="ib_kind", format_func=lambda k: _t(ibd.DESIGNS[k]))
    nt = c2.number_input(tr("Number of entries", "عدد السلالات"), 4, 400, 24, key="ib_t")
    names = [x.strip() for x in st.text_area(tr("Entry names (one per line; leave empty for G1…Gn)", "أسماء السلالات (اسم في كل سطر؛ اتركه فارغاً لـ G1…Gn)"),
                                             "", key="ib_names").splitlines() if x.strip()]
    if not names:
        names = [f"G{i + 1}" for i in range(int(nt))]
    names = names[:int(nt)] + [f"G{i + 1}" for i in range(len(names), int(nt))]
    c1, c2, c3 = st.columns(3)
    k = c1.number_input(tr("Block size", "حجم القطاع"), 2, 20, 4, key="ib_k")
    r = c2.number_input(tr("Replicates", "المكررات"), 2, 10, 3, key="ib_r")
    seed = c3.number_input(tr("Random seed", "الرقم البذري"), 1, 999999, 12, key="ib_seed")
    try:
        if kind == "bib":
            d = ibd.design_bib(names, int(k), int(seed))
        elif kind == "lattice":
            d = ibd.design_lattice(names, int(r), int(seed))
        else:
            d = ibd.design_alpha(names, int(k), int(r), int(seed))
    except Exception as ex:  # noqa: BLE001
        st.error(_msg(ex))
        return
    p = d["parameters"]
    cols = st.columns(min(len(p), 6))
    for c, (kk, v) in zip(cols, list(p.items())[:6]):
        c.metric(kk, f"{v:.4g}" if isinstance(v, float) else str(v))
    if kind == "bib":
        st.caption(tr(f"Every pair of entries appears together in {p['lambda']} blocks; the efficiency relative to complete "
                      f"blocks is {p['E']:.3f}, so {100 * (1 - p['E']):.0f}% of the information on treatment differences is "
                      "recovered by the smaller, more uniform blocks.",
                      f"يظهر كل زوج من السلالات معاً في {p['lambda']} قطاعاً؛ والكفاءة نسبةً إلى القطاعات الكاملة {p['E']:.3f}، "
                      f"فيُعوَّض ما نسبته {100 * (1 - p['E']):.0f}% بالقطاعات الأصغر الأكثر تجانساً."))
    _table(d["book"], 0)
    c1, c2 = st.columns(2)
    with c1:
        csv_download(d["book"], "incomplete_block_design.csv", key="ib_csv")
    with c2:
        excel_download({"field book": d["book"], "concurrence": d["concurrence"].reset_index()}, "incomplete_block_design.xlsx", key="ib_xl")
    with st.expander(tr("How often does each pair meet? (concurrence matrix)", "كم مرة يلتقي كل زوج؟ (مصفوفة التلاقي)"), expanded=False):
        st.dataframe(d["concurrence"], width="stretch")


def _ibd_fit(guided):
    if not has_data():
        _need("alpha_trial_demo", "Demo – α-design barley trial (synthetic)", tr("🧪 Demo: α-design barley trial", "🧪 تجريبي: تجربة شعير بتصميم ألفا"))
        return
    df = get_memory()
    with st.expander(tr("🧪 Demo trial", "🧪 تجربة تجريبية"), expanded=False):
        _demo("alpha_trial_demo", "Demo – α-design barley trial (synthetic)", "d2_ib2", tr("🧪 α-design barley trial", "🧪 تجربة شعير بتصميم ألفا"))
        _warn_demo()
    cats = _cat_cols(df, 400)
    num = _num_cols(df) or [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    c1, c2, c3, c4 = st.columns(4)
    y = c1.selectbox(tr("Trait", "الصفة"), num, key="if_y")
    blk = c2.selectbox(tr("Incomplete block", "القطاع غير الكامل"), cats, _prefer(cats, ("block",), ("block",)), key="if_b")
    trts_opts = [c for c in cats if c != blk]
    trt = c3.selectbox(tr("Entry / treatment", "السلالة / المعاملة"), trts_opts,
                       _prefer(trts_opts, ("line", "entry", "treatment", "genotype", "variety"), ("line", "entry", "genotype")), key="if_t")
    repc = c4.selectbox(tr("Replicate (optional)", "المكرر (اختياري)"), [None] + [c for c in cats if c not in (blk, trt)], key="if_r",
                        format_func=lambda c: tr("— none —", "— لا يوجد —") if c is None else c)
    method = st.selectbox(tr("Mean separation", "مقارنة المتوسطات"), [m for m in doe.METHODS if m != "dunnett"], key="if_m",
                          format_func=lambda m: _t(doe.METHODS[m]))
    try:
        m = ibd.analyse(df, blk, trt, y, method=method, replication=repc)
    except Exception as ex:  # noqa: BLE001
        st.error(_msg(ex))
        return
    p = m.parameters
    cols = st.columns(6)
    for c, kk in zip(cols, ["treatments", "blocks", "block size", "replicates", "lambda", "efficiency"]):
        v = p[kk]
        c.metric(kk, f"{v:.3f}" if isinstance(v, float) else str(v))
    st.caption(tr(f"Grand mean {m.grand:.4g} · CV {m.cv:.2f}% · error mean square {m.mse:.5g} on {m.dfe} df"
                  + ("" if p["balanced"] else " · the design is not balanced, so pairs are compared with different precision"),
                  f"المتوسط العام {m.grand:.4g} · معامل الاختلاف {m.cv:.2f}% · متوسط مربعات الخطأ {m.mse:.5g} بـ {m.dfe} درجة حرية"
                  + ("" if p["balanced"] else " · التصميم غير متوازن، فتُقارن الأزواج بدقة مختلفة")))
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**" + tr("Treatments adjusted for blocks", "المعاملات معدَّلة للقطاعات") + "**")
        _table(m.anova_trt, 4)
    with c2:
        st.markdown("**" + tr("Blocks adjusted for treatments", "القطاعات معدَّلة للمعاملات") + "**")
        _table(m.anova_block, 4)
    st.markdown("#### " + tr("Adjusted means", "المتوسطات المعدَّلة"))
    _table(m.means, 4)
    _table(m.sed, 4)
    top = m.means.head(25)
    fig = go.Figure(go.Bar(x=top["Treatment"].astype(str), y=top["Adjusted mean"], marker_color=PAL[0],
                           error_y=dict(type="data", array=top["SE"], color="#444"), text=top["Groups"], textposition="outside", cliponaxis=False))
    ch.style_academic(fig, height=420, x_title=trt, y_title=tr("Adjusted mean ± SE", "المتوسط المعدَّل ± الخطأ المعياري"), legend="none", rtl=is_ar())
    _chart(fig, "if_bar", "adjusted_means")
    shift = (m.means["Adjusted mean"] - m.means["Unadjusted mean"]).abs()
    pct = 100 * shift.max() / m.grand if m.grand else float("nan")
    insight(tr(f"Adjusting for the incomplete blocks moved the means by up to {shift.max():.4g} "
               f"({pct:.1f}% of the mean) and changed the ranking of "
               f"{int((m.means['Adjusted mean'].rank() != m.means['Unadjusted mean'].rank()).sum())} entries. "
               f"The efficiency factor {p['efficiency']:.3f} is the share of the information on treatment differences that "
               "the smaller blocks retain; the gain comes from their greater uniformity.",
               f"نقل التعديل للقطاعات غير الكاملة المتوسطات بما يصل إلى {shift.max():.4g} "
               f"({pct:.1f}% من المتوسط) وغيّر ترتيب "
               f"{int((m.means['Adjusted mean'].rank() != m.means['Unadjusted mean'].rank()).sum())} سلالة. "
               f"ومعامل الكفاءة {p['efficiency']:.3f} هو نصيب المعلومات عن فروق المعاملات الذي تحتفظ به القطاعات الأصغر؛ "
               "والمكسب يأتي من زيادة تجانسها."))
    meth, refs = d2r.methodology("ibd", _lang(), design="bib" if p["balanced"] else "alpha", t=p["treatments"], k=p["block size"],
                                 r=p["replicates"], b=p["blocks"], lam=p["lambda"] if p["balanced"] else None, E=p["efficiency"])
    _meth_block(meth, refs, "if")
    _exports({"ANOVA (trt adjusted)": m.anova_trt, "ANOVA (blocks adjusted)": m.anova_block, "Adjusted means": m.means,
              "Standard errors": m.sed}, "incomplete_block_analysis", "if", meth, refs,
             tr("Efficiency ", "الكفاءة ") + f"{p['efficiency']:.3f}", tr("Incomplete block analysis", "تحليل القطاعات غير الكاملة"))
    _code(d2r.code("ibd", block=blk, trt=trt, y=y), "if_code")


def _augmented(guided):
    if guided:
        st.caption("ℹ️ " + tr("In an early-generation nursery there is not enough seed to replicate every new line. A few check "
                              "cultivars are grown in every block instead: they carry the block effects and the error, and the "
                              "new lines are adjusted accordingly.",
                              "في مشاتل الأجيال المبكرة لا تكفي التقاوي لتكرار كل سلالة جديدة. فتُزرع بضعة أصناف شاهدة في كل "
                              "قطاع بدلاً من ذلك: فهي تحمل آثار القطاعات والخطأ، وتُعدَّل السلالات الجديدة تبعاً لها."))
    with st.expander(tr("🏗️ Build a nursery layout", "🏗️ بناء مخطط المشتل"), expanded=not has_data()):
        c1, c2, c3 = st.columns(3)
        chk = [x.strip() for x in c1.text_input(tr("Check cultivars (comma-separated)", "الأصناف الشاهدة (مفصولة بفواصل)"),
                                                "Giza 168, Misr 2, Sakha 95", key="ag_c").split(",") if x.strip()]
        nnew = c2.number_input(tr("New entries", "السلالات الجديدة"), 2, 2000, 30, key="ag_n")
        nb = c3.number_input(tr("Blocks", "القطاعات"), 2, 50, 5, key="ag_b")
        if len(chk) >= 2:
            d = ibd.design_augmented(chk, [f"NL-{i + 1:02d}" for i in range(int(nnew))], int(nb), seed=int(st.session_state.get("ag_s", 4)))
            st.caption(tr(f"{len(d['book'])} plots: {len(chk)} checks × {nb} blocks + {nnew} new entries · error df = "
                          f"{(int(nb) - 1) * (len(chk) - 1)}",
                          f"{len(d['book'])} قطعة: {len(chk)} شواهد × {nb} قطاعاً + {nnew} سلالة جديدة · درجات حرية الخطأ = "
                          f"{(int(nb) - 1) * (len(chk) - 1)}"))
            if (int(nb) - 1) * (len(chk) - 1) < 10:
                st.warning(tr("Fewer than 10 error degrees of freedom: add a check or a block for a reliable error estimate.",
                              "أقل من 10 درجات حرية للخطأ: أضف شاهداً أو قطاعاً لتقدير موثوق للخطأ."))
            _table(d["book"], 0)
            csv_download(d["book"], "augmented_design.csv", key="ag_csv")
    if not has_data():
        _need("augmented_nursery_demo", "Demo – augmented nursery (synthetic)", tr("🧪 Demo: augmented nursery", "🧪 تجريبي: مشتل معزز"))
        return
    df = get_memory()
    with st.expander(tr("🧪 Demo trial", "🧪 تجربة تجريبية"), expanded=False):
        _demo("augmented_nursery_demo", "Demo – augmented nursery (synthetic)", "d2_ag2", tr("🧪 Augmented nursery", "🧪 مشتل معزز"))
        _warn_demo()
    cats = _cat_cols(df, 400)
    num = _num_cols(df) or [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    c1, c2, c3 = st.columns(3)
    y = c1.selectbox(tr("Trait", "الصفة"), num, key="ag_y")
    blk = c2.selectbox(tr("Block", "القطاع"), cats, _prefer(cats, ("block",), ("block",)), key="ag_bk")
    trts_opts = [c for c in cats if c != blk]
    trt = c3.selectbox(tr("Entry", "السلالة"), trts_opts,
                       _prefer(trts_opts, ("entry", "treatment", "line", "genotype", "variety"), ("entry", "line", "genotype")), key="ag_t")
    counts = df.groupby(trt)[y].size()
    guess = sorted(counts[counts == counts.max()].index.astype(str)) if counts.max() > 1 else []
    checks = st.multiselect(tr("Check cultivars (replicated in every block)", "الأصناف الشاهدة (مكررة في كل قطاع)"),
                            sorted(df[trt].astype(str).unique()), guess, key="ag_ck")
    if len(checks) < 2:
        st.info(tr("Choose at least two checks (the entries that appear in every block).", "اختر شاهدين على الأقل (السلالات التي تظهر في كل قطاع)."))
        return
    try:
        a = ibd.analyse_augmented(df, blk, trt, y, checks, method=st.session_state.get("ag_m", "lsd"))
    except Exception as ex:  # noqa: BLE001
        st.error(_msg(ex))
        return
    p = a["parameters"]
    cols = st.columns(5)
    for c, kk in zip(cols, list(p)):
        c.metric(kk, str(p[kk]))
    st.caption(tr(f"Error mean square {a['mse']:.5g} on {a['dfe']} degrees of freedom (from the checks) · CV {a['cv']:.2f}%",
                  f"متوسط مربعات الخطأ {a['mse']:.5g} بـ {a['dfe']} درجة حرية (من الشواهد) · معامل الاختلاف {a['cv']:.2f}%"))
    st.markdown("#### " + tr("Analysis of variance", "تحليل التباين"))
    _table(a["anova"], 4)
    st.markdown("#### " + tr("Standard errors of a difference", "الأخطاء المعيارية للفروق"))
    _table(a["sed"], 4)
    st.markdown("#### " + tr("Adjusted means", "المتوسطات المعدَّلة"))
    _table(a["means"], 4)
    top = a["means"].head(30)
    fig = go.Figure(go.Bar(x=top[trt].astype(str), y=top["Adjusted mean"],
                           marker_color=[PAL[1] if k == "check" else PAL[0] for k in top["kind"]],
                           text=top["Groups"], textposition="outside", cliponaxis=False))
    best_chk = a["means"][a["means"]["kind"] == "check"]["Adjusted mean"].max()
    fig.add_hline(y=best_chk, line=dict(dash="dash", color=PAL[1]))
    ch.style_academic(fig, height=440, x_title=trt, y_title=tr("Adjusted mean", "المتوسط المعدَّل"), legend="none", rtl=is_ar())
    _chart(fig, "ag_bar", "augmented_means")
    sel = a["means"][(a["means"]["kind"] == "new") & (a["means"]["Adjusted mean"] > best_chk)]
    lsd = float(a["sed"].set_index("Comparison").loc["A new entry and a check", "LSD (5%)"])
    sig = a["means"][(a["means"]["kind"] == "new") & (a["means"]["Adjusted mean"] > best_chk + lsd)]
    insight(tr(f"{len(sel)} new entries out of {p['new entries']} exceed the best check ({best_chk:.4g}), and "
               f"{len(sig)} exceed it by more than the least significant difference ({lsd:.4g}): "
               + (", ".join(map(str, sig[trt].head(10))) or "none") + ". Because each new entry is grown once, these are "
               "candidates for a replicated trial next season rather than final conclusions.",
               f"تتجاوز {len(sel)} سلالة جديدة من {p['new entries']} أفضل شاهد ({best_chk:.4g})، وتتجاوزه "
               f"{len(sig)} بأكثر من أقل فرق معنوي ({lsd:.4g}): "
               + ("، ".join(map(str, sig[trt].head(10))) or "لا يوجد") + ". ولأن كل سلالة جديدة زُرعت مرة واحدة، فهذه "
               "مرشحات لتجربة مكررة في الموسم القادم لا نتائج نهائية."))
    meth, refs = d2r.methodology("augmented", _lang(), checks=p["checks"], new=p["new entries"], blocks=p["blocks"])
    _meth_block(meth, refs, "ag")
    _exports({"ANOVA": a["anova"], "Adjusted means": a["means"], "Standard errors": a["sed"]}, "augmented_analysis", "ag",
             meth, refs, tr("Selected entries: ", "السلالات المختارة: ") + (", ".join(map(str, sig[trt].head(10))) or "—"),
             tr("Augmented design analysis", "تحليل التصميم المعزز"))
    _code(d2r.code("augmented", block=blk, trt=trt, y=y), "ag_code")
