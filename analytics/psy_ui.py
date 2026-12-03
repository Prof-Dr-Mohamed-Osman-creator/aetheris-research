# ==========================================
# Aetheris Research - v1.16 Social & Psychological Statistics wing
# ==========================================
"""Reliability, judges' agreement, validity, item analysis, item response theory and norms."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analytics import cfa as cfa_mod
from analytics import charts as ch
from analytics import cluster as clu
from analytics import factor as fct
from analytics import fa_report as far
from analytics import items as itm
from analytics import mediation as medi
from analytics import psy_report as pyr
from analytics import psychometrics as ps
from analytics import ts_ui as tu
from analytics.doe_ui import _chart, _fp, _lang, _table, PAL
from core.memory import get_memory, has_data, set_memory
from core.utils import csv_download, excel_download, guard, insight, is_ar, is_text, tr

_code = tu._code
tu._AR_COLS.update({
    "Item": "الفقرة", "raw_alpha": "ألفا الخام", "std.alpha": "ألفا المعيارية", "G6(smc)": "λ6 لجتمان",
    "average_r": "متوسط الارتباط البيني", "S/N": "إشارة/ضوضاء", "ase": "الخطأ المعياري لألفا", "median_r": "وسيط الارتباط",
    "alpha se": "الخطأ المعياري لألفا", "var.r": "تباين الارتباطات", "med.r": "وسيط الارتباطات",
    "raw.r": "ارتباط الفقرة بالكلية", "std.r": "الارتباط المعياري", "r.cor": "الارتباط المصحَّح بالثبات",
    "r.drop": "الارتباط المصحَّح (بدون الفقرة)", "r.corrected.std": "الارتباط المصحَّح المعياري",
    "mean": "المتوسط", "sd": "الانحراف المعياري", "n": "ن", "Statistic": "الإحصاءة", "Value": "القيمة",
    "Dimension": "البُعد", "items": "عدد الفقرات", "Cronbach α": "ألفا كرونباخ", "CR": "الثبات المركَّب",
    "AVE": "متوسط التباين المستخلَص", "√AVE": "جذر متوسط التباين", "AVE ≥ 0.50": "AVE ≥ 0.50",
    "CR ≥ 0.70": "CR ≥ 0.70", "judges": "عدد المحكّمين", "essential": "عدد من قدَّروها أساسية", "CVR": "نسبة صدق المحتوى",
    "I-CVI": "مؤشر صدق المحتوى للفقرة", "modified κ": "كابا المعدَّلة", "Aiken V": "معامل V لأيكن",
    "mean rating": "متوسط التقدير", "V lower": "الحد الأدنى لـ V", "V upper": "الحد الأعلى لـ V",
    "keep (CVR)": "مقبولة (CVR)", "κ rating": "تقدير كابا", "r with dimension": "الارتباط بالبُعد",
    "p (dimension)": "القيمة الاحتمالية (البُعد)", "r with total": "الارتباط بالدرجة الكلية",
    "p (total)": "القيمة الاحتمالية (الكلية)", "decision": "القرار", "upper mean": "متوسط الفئة العليا",
    "lower mean": "متوسط الفئة الدنيا", "difference": "الفرق", "t": "t", "df": "درجات الحرية",
    "p-value": "القيمة الاحتمالية", "Cohen d": "معامل d لكوهين", "discriminates": "تميِّز",
    "type": "النوع", "ICC": "معامل الارتباط داخل الفئة", "F": "F", "df1": "درجات الحرية 1", "df2": "درجات الحرية 2",
    "p": "القيمة الاحتمالية", "lower": "الحد الأدنى", "upper": "الحد الأعلى", "Category": "الفئة",
    "proportion": "النسبة", "kappa": "كابا", "z": "z", "Total": "الدرجة الكلية",
    "difficulty": "معامل الصعوبة", "difficulty (upper)": "الصعوبة (الفئة العليا)",
    "difficulty (lower)": "الصعوبة (الفئة الدنيا)", "discrimination (D)": "معامل التمييز D",
    "r (point-biserial)": "الارتباط النقطي الثنائي", "r (biserial)": "الارتباط الثنائي",
    "difficulty corrected for guessing": "الصعوبة مصحَّحة من التخمين", "difficulty verdict": "تقدير الصعوبة",
    "discrimination verdict": "تقدير التمييز", "Option": "البديل", "correct": "صحيح", "chosen": "عدد من اختاره",
    "upper group": "الفئة العليا", "lower group": "الفئة الدنيا", "D": "D", "verdict": "الحكم",
    "a (discrimination)": "معلَم التمييز a", "b (difficulty)": "معلَم الصعوبة b", "c (guessing)": "معلَم التخمين c",
    "information at b": "المعلومات عند b", "infit MSQ": "متوسط المربعات الداخلي", "outfit MSQ": "متوسط المربعات الخارجي",
    "infit t": "t الداخلي", "outfit t": "t الخارجي", "fit": "المطابقة", "theta": "القدرة θ",
    "raw": "الدرجة الخام", "T": "الدرجة التائية", "percentile rank": "الرتبة المئينية",
    "normalized z": "الدرجة الزائية المعدَّلة", "normalized T": "التائية المعدَّلة", "stanine": "الدرجة التساعية",
    "decile": "العشير", "IQ scale (100, 15)": "مقياس الذكاء (100، 15)", "standard (500, 100)": "معياري (500، 100)",
    "frequency": "التكرار", "cumulative %": "التكراري %", "Level": "المستوى", "from": "من", "to": "إلى", "%": "%",
    "test information": "معلومات الاختبار", "SE": "الخطأ المعياري", "reliability": "الثبات",
    "Variable": "المتغيّر", "KMO": "مؤشر كايزر-ماير-أولكِن", "adequacy": "درجة الملاءمة",
    "Component": "المكوّن", "eigenvalue (PC)": "الجذر الكامن (مكوّنات)", "eigenvalue (FA)": "الجذر الكامن (عوامل)",
    "proportion": "النسبة", "cumulative": "التراكمي", "Rule": "المحك", "Suggests": "يقترح",
    "communality": "الاشتراك", "uniqueness": "التفرّد", "complexity": "التعقيد", "primary": "العامل الأول",
    "SS loadings": "مجموع مربعات التشبّعات", "Proportion Var": "نسبة التباين", "Cumulative Var": "التباين التراكمي",
    "Proportion Explained": "نسبة المفسَّر", "Cumulative Proportion": "النسبة التراكمية",
    "secondary": "العامل الثاني", "loading": "التشبّع", "second loading": "التشبّع الثاني", "issue": "الإشكال",
    "Index": "المؤشر", "Criterion": "المحك", "Verdict": "الحكم", "lhs": "الطرف الأيسر", "op": "العلاقة",
    "rhs": "الطرف الأيمن", "est": "التقدير", "std.all": "المعياري", "mi": "مؤشر التعديل",
    "epc": "التغيّر المتوقع", "std.epc": "التغيّر المتوقع المعياري", "R²": "معامل التحديد",
    "Factor": "العامل", "indicators": "عدد المؤشرات", "min loading": "أدنى تشبّع", "max loading": "أعلى تشبّع",
    "Cluster": "العنقود", "within SS": "مجموع المربعات داخل العنقود", "average silhouette": "متوسط السيلويت",
    "silhouette": "عرض السيلويت", "neighbour": "أقرب عنقود", "quality": "الجودة", "Case": "الحالة",
    "k": "عدد العناقيد", "between / total": "بين العناقيد / الكلي", "Calinski-Harabasz": "تشالينسكي-هارباز",
    "Davies-Bouldin": "ديفيز-بولدِن", "change in within SS": "التغيّر في مجموع المربعات",
    "η²": "مربع إيتا", "step": "الخطوة", "height": "ارتفاع الاندماج", "cluster size": "حجم العنقود",
    "change in height": "التغيّر في الارتفاع", "clusters": "عدد العناقيد",
    "gap to the next merge": "الفجوة إلى الاندماج التالي", "Predictor": "المتنبِّئ", "b": "المعامل",
    "Outcome": "المتغيّر التابع", "Mediator": "الوسيط", "a": "المسار a",
    "indirect (a·b)": "الأثر غير المباشر (a·b)", "boot SE": "الخطأ المعياري بإعادة المعاينة",
    "BC lower": "الحد الأدنى المصحَّح", "BC upper": "الحد الأعلى المصحَّح", "significant": "دالّ",
    "Sobel z": "z لسوبل", "Sobel p": "p لسوبل", "proportion mediated": "نسبة الأثر الممرَّر",
    "Contrast": "المقارنة", "estimate": "التقدير", "Path": "المسار", "indirect": "الأثر غير المباشر",
    "Moderator": "المعدِّل", "slope": "الميل", "conditional indirect": "الأثر غير المباشر الشرطي",
    "Segment": "القطاع", "Model": "الأنموذج", "npar": "عدد المعالم",
})
tu._AR_VALS.update({
    "keep": "مقبولة", "review": "للمراجعة", "revise": "تحتاج تعديلاً", "drop": "تُحذف",
    "drop (negative discrimination)": "تُحذف (تمييز سالب)", "key": "المفتاح", "working": "فعّال",
    "dead distractor": "مشتِّت غير فعّال", "attracts the strong group": "يجذب الفئة العليا",
    "very hard": "صعبة جداً", "hard": "صعبة", "moderate": "متوسطة", "easy": "سهلة", "very easy": "سهلة جداً",
    "excellent": "ممتاز", "good": "جيد", "marginal": "حدّي", "poor": "ضعيف", "underfit": "مطابقة ضعيفة",
    "overfit": "مطابقة مفرطة", "ICC1": "ICC(1,1)", "ICC2": "ICC(2,1)", "ICC3": "ICC(3,1)",
    "ICC1k": "ICC(1,k)", "ICC2k": "ICC(2,k)", "ICC3k": "ICC(3,k)",
    "Guttman λ1": "λ1 لجتمان", "Guttman λ2": "λ2 لجتمان", "Guttman λ3 (Cronbach α)": "λ3 لجتمان (ألفا كرونباخ)",
    "Guttman λ4 (maximum split half)": "λ4 لجتمان (أعلى تجزئة نصفية)", "Guttman λ5": "λ5 لجتمان",
    "Guttman λ6 (smc)": "λ6 لجتمان", "Average split half": "متوسط التجزئة النصفية",
    "Minimum split half (β)": "أدنى تجزئة نصفية (β)", "very low": "منخفض جداً", "low": "منخفض",
    "average": "متوسط", "high": "مرتفع", "very high": "مرتفع جداً",
    "marvellous": "ممتاز جداً", "meritorious": "ممتاز", "middling": "متوسط", "mediocre": "ضعيف",
    "miserable": "ضعيف جداً", "unacceptable": "غير مقبول", "cross-loads": "تشبّع مزدوج",
    "loads on no factor": "لا يتشبّع بأي عامل", "strong": "قوية", "reasonable": "معقولة",
    "weak": "ضعيفة", "no structure": "غير متمايزة", "acceptable": "مقبول",
})


# ---------------------------------------------------------- helpers
def _likert_cols(df, max_levels: int = 12):
    """Columns that look like scale items: numeric, few distinct values, no missing-only."""
    out = []
    for c in df.columns:
        if pd.api.types.is_numeric_dtype(df[c]):
            nu = df[c].nunique(dropna=True)
            if 2 <= nu <= max_levels:
                out.append(c)
    return out


def _binary_cols(df):
    out = []
    for c in df.columns:
        if pd.api.types.is_numeric_dtype(df[c]):
            v = set(pd.unique(df[c].dropna().to_numpy(float)))
            if v and v <= {0.0, 1.0}:
                out.append(c)
    return out


def _num_any(df):
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]


def _prefix_groups(cols) -> dict:
    """Group item names by their letter prefix, so Q1..Q5 / A1..A5 become candidate dimensions."""
    import re
    g: dict[str, list] = {}
    for c in cols:
        m = re.match(r"^([A-Za-z_؀-ۿ]+)", str(c))
        g.setdefault(m.group(1) if m else "items", []).append(c)
    return {k: v for k, v in g.items() if len(v) >= 2}


_LAST = [""]          # the interpretation of the page being rendered, for the Word report


def _insight(text: str):
    _LAST[0] = text
    insight(text)


def _need(msg_en, msg_ar):
    st.info(tr(msg_en, msg_ar))
    st.stop()


def _demo(fn, name, key, label):
    import data.samples as smp
    if st.button(label, key=key, width="stretch"):
        set_memory(getattr(smp, fn)(), source="demo (synthetic)", name=name)
        st.rerun()


def _data_or_demo(demos):
    if has_data():
        return get_memory()
    st.info(tr("Load a questionnaire or a test, or try one of these demonstration datasets.",
               "حمِّل استبانة أو اختباراً، أو جرِّب إحدى مجموعات البيانات التوضيحية."))
    cols = st.columns(len(demos))
    for col, (fn, name, key, label) in zip(cols, demos):
        with col:
            _demo(fn, name, key, label)
    st.stop()


def _methodology(kind, **kw):
    """Show the methodology paragraph and its references, and return them for the Word report."""
    text, refs = pyr.methodology(kind, _lang(), **kw)
    with st.expander(tr("📝 Methodology paragraph & references", "📝 فقرة المنهجية والمراجع")):
        st.text_area("m", text, height=190, key=f"psy_meth_{kind}", label_visibility="collapsed")
        st.markdown("**" + tr("References", "المراجع") + "**")
        for r in refs:
            st.markdown(f"- {r}")
    return text, refs


def _exports(sheets: dict, fname: str, key: str, meth: str, refs: list, interp: str, title: str):
    """Excel workbook and a Word report; building the report also registers the analysis in the Report Studio."""
    c1, c2 = st.columns(2)
    with c1:
        excel_download(sheets, f"{fname}.xlsx", key=f"{key}_xl")
    with c2:
        sec = [("h", tr("Methodology", "المنهجية")), ("p", meth)]
        for nm, t in sheets.items():
            sec += [("h", nm), ("table", _fmt(t))]
        sec += [("h", tr("Interpretation", "التفسير")),
                ("bullets", [x.lstrip("• ") for x in interp.split("\n") if x.strip()]),
                ("h", tr("References", "المراجع")), ("bullets", list(refs))]
        from analytics import reg_report as rp
        st.download_button(tr("⬇️ Word report", "⬇️ تقرير Word"), rp.to_docx(sec, title, is_ar()),
                           f"{fname}.docx", key=f"{key}_docx")


def _fmt(t):
    """Round a table for the Word report, leaving text columns alone."""
    out = pd.DataFrame(t).copy()
    if not isinstance(out.index, pd.RangeIndex):
        out = out.reset_index()
    for c in out.select_dtypes("number").columns:
        out[c] = out[c].astype(float).round(4)
    return out


def _bar(df, x, y, title, name, key, colour=0, hline=None, hlabel=""):
    fig = go.Figure(go.Bar(x=df[x].astype(str), y=df[y], marker_color=PAL[colour % len(PAL)],
                           text=[f"{v:.3f}" for v in df[y]], textposition="outside",
                           hovertemplate="%{x}: %{y:.4f}<extra></extra>"))
    if hline is not None:
        fig.add_hline(y=hline, line_dash="dash", line_color="#b00",
                      annotation_text=hlabel or f"{hline:.2f}", annotation_position="top left")
    ch.style_academic(fig, title, x_title="", y_title="", rtl=is_ar())
    _chart(fig, key, name)


# ==========================================================================================  the wing
def render_psychometrics():
    st.caption("💡 " + tr(
        "Build and validate a questionnaire or a test: reliability (Cronbach's alpha with alpha-if-deleted, McDonald's "
        "omega, split half, Guttman's lambdas, KR-20/21, test-retest, the intraclass correlation and the standard "
        "error of measurement), the agreement of judges (Cohen's and Fleiss' kappa, Krippendorff's alpha, Kendall's "
        "W), content validity (Lawshe's CVR with its exact critical values, the CVI family, Aiken's V), construct "
        "and criterion validity (item-dimension correlations, the extreme-groups test, AVE, CR, Fornell-Larcker, "
        "HTMT, concurrent and predictive correlations corrected for attenuation), item analysis with distractors, "
        "item response theory (Rasch, 2PL, 3PL with item and test information), norm tables, factor analysis "
        "(principal components, exploratory analysis with KMO, Bartlett, parallel analysis and every standard "
        "rotation, and confirmatory analysis with the fit indices a journal expects), cluster analysis (k-means, "
        "k-medoids, seven hierarchical linkages, silhouettes and validity indices), and the PROCESS family: "
        "mediation with bootstrap intervals, moderation with simple slopes and Johnson-Neyman, and moderated "
        "mediation.",
        "ابنِ استبانتك أو اختبارك وتحقَّق منهما: الثبات (ألفا كرونباخ مع «ألفا إذا حُذفت الفقرة»، وأوميجا ماكدونالد، "
        "والتجزئة النصفية، ومعاملات لامبدا لجتمان، وKR-20 وKR-21، وإعادة الاختبار، ومعامل الارتباط داخل الفئة، "
        "والخطأ المعياري للقياس)، واتفاق المحكّمين (كابا كوهين وفليس، وألفا كريبندورف، ومعامل كندال)، وصدق المحتوى "
        "(نسبة لوشي بقيمها الحرجة الدقيقة، ومؤشرات CVI، ومعامل أيكن V)، وصدق البناء والمحك (ارتباط الفقرة بالبُعد، "
        "والمقارنة الطرفية، وAVE وCR وفورنل-لاركر وHTMT، والصدق التلازمي والتنبؤي مع تصحيح التخفيف)، وتحليل الفقرات "
        "والبدائل، ونظرية الاستجابة للفقرة (راش و2PL و3PL مع دالّات المعلومات)، وجداول المعايير، والتحليل "
        "العاملي (المكونات الرئيسية، والاستكشافي بمؤشر كايزر واختبار بارتلت والتحليل الموازي وكل التدويرات "
        "المعتادة، والتوكيدي بمؤشرات المطابقة التي تطلبها الدوريات)، والتحليل العنقودي (المتوسطات k والأوساط "
        "والطرق الهرمية السبع والسيلويت ومؤشرات الصدق)، وعائلة PROCESS: الوساطة بفترات إعادة المعاينة، "
        "والتعديل بالميول البسيطة وطريقة جونسون-نيومان، والوساطة المعدَّلة."))
    guided = st.radio(tr("Mode", "الوضع"), ["guided", "expert"], horizontal=True, key="psy_mode",
                      format_func=lambda m: tr("🧭 Guided (explanations)", "🧭 موجَّه (مع الشرح)") if m == "guided"
                      else tr("🎛️ Expert (all options)", "🎛️ خبير (كل الخيارات)")) == "guided"
    pages = ["reliability", "judges", "validity", "items", "irt", "norms", "factor", "cluster", "process"]
    labels = {"reliability": tr("🔁 Reliability", "🔁 الثبات"),
              "judges": tr("👥 Judges & agreement", "👥 المحكّمون والاتفاق"),
              "validity": tr("🎯 Validity", "🎯 الصدق"),
              "items": tr("📋 Item analysis", "📋 تحليل الفقرات"),
              "irt": tr("📈 Item response theory", "📈 نظرية الاستجابة للفقرة"),
              "norms": tr("📐 Norms & cut scores", "📐 المعايير ودرجات القطع"),
              "factor": tr("🧩 Factor analysis", "🧩 التحليل العاملي"),
              "cluster": tr("🧬 Cluster analysis", "🧬 التحليل العنقودي"),
              "process": tr("🔀 Mediation & moderation", "🔀 الوساطة والتعديل")}
    page = st.radio(tr("Analysis", "التحليل"), pages, horizontal=True, key="psy_page",
                    format_func=lambda p: labels[p], label_visibility="collapsed")
    with guard():
        {"reliability": _reliability, "judges": _judges, "validity": _validity,
         "items": _items, "irt": _irt, "norms": _norms,
         "factor": _factor, "cluster": _cluster, "process": _process}[page](guided)


# ---------------------------------------------------------- reliability
def _reliability(guided):
    df = _data_or_demo([("attitude_scale_demo", "Attitude scale (demo)", "psy_d1",
                         tr("📋 Attitude scale (30 items, 2 dimensions)", "📋 مقياس اتجاهات (30 فقرة، بُعدان)")),
                        ("achievement_test_demo", "Achievement test (demo)", "psy_d2",
                         tr("✏️ Achievement test (30 items, 0/1)", "✏️ اختبار تحصيلي (30 فقرة، 0/1)")),
                        ("raters_demo", "Judges' ratings (demo)", "psy_d3",
                         tr("👥 Judges' ratings (40 items × 8 judges)", "👥 تقديرات محكّمين (40 فقرة × 8 محكّمين)"))])
    cand = _likert_cols(df) or _num_any(df)
    if len(cand) < 2:
        _need("This dataset has no scale items: at least two numeric item columns are needed.",
              "لا تحتوي هذه البيانات فقرات مقياس: يلزم عمودان رقميان على الأقل للفقرات.")
    if guided:
        st.markdown("#### " + tr("1. Which columns are the items of the scale?", "١. أي الأعمدة فقرات المقياس؟"))
    groups = _prefix_groups(cand)
    default = max(groups.values(), key=len) if groups else cand
    cols = st.multiselect(tr("Items", "الفقرات"), cand, default=default, key="rel_items")
    if len(cols) < 2:
        _need("Select at least two items.", "اختر فقرتين على الأقل.")
    c1, c2, c3 = st.columns(3)
    rev = c1.multiselect(tr("Reverse-worded items", "الفقرات السالبة (العكسية)"), cols,
                         default=[c for c in ps.suggest_reversals(df[cols]) if c in cols], key="rel_rev",
                         help=tr("Recoded as (minimum + maximum) − x before the analysis.",
                                 "تُعاد ترميزها على صورة (الأدنى + الأعلى) − س قبل التحليل."))
    lo = c2.number_input(tr("Scale minimum", "أدنى درجة في المقياس"), value=float(np.nanmin(df[cols].to_numpy(float))), key="rel_lo")
    hi = c3.number_input(tr("Scale maximum", "أعلى درجة في المقياس"), value=float(np.nanmax(df[cols].to_numpy(float))), key="rel_hi")
    d = ps.reverse_items(df[cols], rev, lo, hi) if rev else df[cols]
    dicho = set(np.unique(d.to_numpy(float)[~np.isnan(d.to_numpy(float))])) <= {0.0, 1.0}

    a = ps.cronbach(d)
    om = ps.omega(d)
    st.markdown("#### " + tr("Internal consistency", "الاتساق الداخلي"))
    m = st.columns(5)
    m[0].metric(tr("Cronbach α", "ألفا كرونباخ"), f"{a.total['raw_alpha'].iloc[0]:.3f}",
                help=tr("95% CI " + f"[{a.ci[0]:.3f}, {a.ci[1]:.3f}]", "فترة ثقة 95% " + f"[{a.ci[0]:.3f}، {a.ci[1]:.3f}]"))
    m[1].metric(tr("Standardized α", "ألفا المعيارية"), f"{a.total['std.alpha'].iloc[0]:.3f}")
    m[2].metric(tr("McDonald ω", "أوميجا ماكدونالد"), f"{om['omega_total']:.3f}")
    m[3].metric(tr("Guttman λ6", "λ6 لجتمان"), f"{a.total['G6(smc)'].iloc[0]:.3f}")
    m[4].metric(tr("Items · n", "الفقرات · ن"), f"{a.k} · {a.n}")
    sem = ps.sem_measurement(float(a.scores.std(ddof=1)), float(a.total["raw_alpha"].iloc[0]))
    st.caption(tr(f"Standard error of measurement = {sem['SEM']:.2f} score points; a person's true score lies within "
                  f"±{sem['confidence band (±)']:.2f} of the observed score with 95% confidence, and a change of "
                  f"{sem['minimal detectable change']:.2f} points is the smallest that can be called real.",
                  f"الخطأ المعياري للقياس = {sem['SEM']:.2f} من درجات المقياس؛ فالدرجة الحقيقية تقع داخل "
                  f"±{sem['confidence band (±)']:.2f} من الدرجة الملاحظة بثقة 95%، وأصغر تغيّر يمكن اعتباره حقيقياً "
                  f"هو {sem['minimal detectable change']:.2f} درجة."))

    st.markdown("##### " + tr("Item-total statistics and alpha if the item is deleted",
                              "إحصاءات الفقرة والدرجة الكلية، وألفا في حالة حذف الفقرة"))
    tab = a.items[["Item", "n", "mean", "sd", "raw.r", "r.drop", "r.cor"]].merge(
        a.drop[["Item", "raw_alpha", "average_r"]], on="Item")
    tab = tab.rename(columns={"raw_alpha": "α if deleted"})
    tu._AR_COLS["α if deleted"] = "ألفا بعد الحذف"
    _table(tab)
    weak = tab.loc[tab["r.drop"] < 0.30, "Item"].tolist()
    if weak:
        st.warning(tr(f"Items with a corrected item-total correlation below 0.30: {', '.join(map(str, weak))}.",
                      f"فقرات ارتباطها المصحَّح بالدرجة الكلية أقل من 0.30: {'، '.join(map(str, weak))}."))
    _bar(tab.assign(**{"α if deleted": tab["α if deleted"]}), "Item", "α if deleted",
         tr("Alpha if the item is deleted", "ألفا في حالة حذف الفقرة"), "alpha_if_deleted", "rel_bar1",
         hline=float(a.total["raw_alpha"].iloc[0]), hlabel=tr("α of the whole scale", "ألفا المقياس كاملاً"))
    _bar(tab, "Item", "r.drop", tr("Corrected item-total correlation", "ارتباط الفقرة بالدرجة الكلية (مصحَّح)"),
         "item_total_r", "rel_bar2", colour=1, hline=0.30, hlabel="0.30")

    with st.expander(tr("Guttman's lambdas and the split halves", "معاملات لامبدا لجتمان والتجزئة النصفية")):
        g = ps.guttman(d)
        _table(g)
        sh = ps.split_half(d)
        st.caption(tr((f"All {sh['possible_splits']:,} split halves were evaluated"
                       if sh["exhaustive"] else
                       f"{sh['n_splits']:,} split halves were sampled at random out of the "
                       f"{sh['possible_splits']:,} possible ones")
                      + "; each is corrected by the Spearman-Brown formula. The lambda family is computed on the "
                        "correlation matrix, as psych::splitHalf does.",
                      (f"حُسبت كل التجزئات النصفية الممكنة وعددها {sh['possible_splits']:,}"
                       if sh["exhaustive"] else
                       f"سُحبت {sh['n_splits']:,} تجزئة نصفية عشوائياً من بين {sh['possible_splits']:,} تجزئة ممكنة")
                      + "، وكل منها مصحَّحة بمعادلة سبيرمان-براون. وتُحسب معاملات لامبدا على مصفوفة الارتباطات، "
                        "كما تفعل دالة splitHalf في حزمة psych."))
        if guided:
            need = ps.length_needed(float(a.total["raw_alpha"].iloc[0]), 0.80)
            if np.isfinite(need) and need > 1:
                st.info(tr(f"To reach α = 0.80 the scale would need to be about {need:.1f} times longer "
                           f"(≈ {int(np.ceil(need * a.k))} items of the same quality).",
                           f"للوصول إلى ألفا = 0.80 يحتاج المقياس إلى نحو {need:.1f} ضعف طوله الحالي "
                           f"(نحو {int(np.ceil(need * a.k))} فقرة من المستوى نفسه)."))

    if dicho:
        with st.expander(tr("Kuder-Richardson (right/wrong items)", "معاملا كيودر-ريتشاردسون (فقرات صحيح/خطأ)")):
            kr = ps.kr20_21(d)
            k1, k2, k3 = st.columns(3)
            k1.metric("KR-20", f"{kr['KR-20']:.3f}")
            k2.metric("KR-21", f"{kr['KR-21']:.3f}")
            k3.metric(tr("SEM", "الخطأ المعياري للقياس"), f"{kr['sem']:.2f}")
            st.caption(tr("KR-20 is coefficient alpha for items scored 0 or 1; KR-21 is its short form, which assumes "
                          "the items are equally difficult and is therefore a little lower.",
                          "معامل KR-20 هو ألفا نفسه عندما تُصحَّح الفقرات صفراً أو واحداً؛ وKR-21 صورته المختصرة التي "
                          "تفترض تساوي صعوبة الفقرات ولذلك تكون قيمته أقل قليلاً."))

    # dimensions
    if len(groups) > 1:
        with st.expander(tr("Reliability of each dimension", "ثبات كل بُعد على حدة"), expanded=len(groups) > 1):
            dims = {k: [c for c in v if c in cols] for k, v in groups.items()}
            dims = {k: v for k, v in dims.items() if len(v) >= 2}
            rows = []
            for name, its in dims.items():
                aa = ps.cronbach(d[its])
                oo = ps.omega(d[its])
                rows.append({"Dimension": name, "items": len(its), "n": aa.n,
                             "Cronbach α": float(aa.total["raw_alpha"].iloc[0]),
                             "α lower": aa.ci[0], "α upper": aa.ci[1], "McDonald ω": oo["omega_total"],
                             "mean": float(d[its].sum(axis=1).mean()), "sd": float(d[its].sum(axis=1).std(ddof=1))})
            tu._AR_COLS.update({"α lower": "الحد الأدنى لألفا", "α upper": "الحد الأعلى لألفا", "McDonald ω": "أوميجا"})
            _table(pd.DataFrame(rows))

    # rater reliability
    with st.expander(tr("If the columns are raters: the intraclass correlation",
                        "إذا كانت الأعمدة محكّمين: معامل الارتباط داخل الفئة")):
        ic = ps.icc_table(d)
        _table(ic)
        st.caption(tr("ICC(1,1) treats the raters as a random sample and each case as rated by different raters; "
                      "ICC(2,1) has the same raters rate every case, as a random sample of raters; ICC(3,1) treats "
                      "those raters as the only ones of interest. The k forms apply to the mean of the k raters. "
                      "Koo and Li (2016): below 0.50 poor, 0.50–0.75 moderate, 0.75–0.90 good, above 0.90 excellent.",
                      "يعامل ICC(1,1) المحكّمين كعيّنة عشوائية وكل حالة كأنها قُدِّرت بمحكّمين مختلفين؛ ويفترض "
                      "ICC(2,1) أن المحكّمين أنفسهم قدَّروا كل الحالات وأنهم عيّنة عشوائية؛ ويعامل ICC(3,1) هؤلاء "
                      "المحكّمين وحدهم موضع الاهتمام. وصور k تخصّ متوسط المحكّمين الـk. وبحسب كو ولي (2016): أقل من "
                      "0.50 ضعيف، و0.50–0.75 متوسط، و0.75–0.90 جيد، وأكثر من 0.90 ممتاز."))

    txt = pyr.interpret_reliability(a, om["omega_total"], _lang())
    insight(txt)
    measures = ["Cronbach's alpha", "McDonald's omega", "split-half", "Guttman lambda"] + (["KR-20"] if dicho else [])
    meth, refs = _methodology("reliability", k=a.k, n=a.n, dims=len(groups), measures=measures,
                              scale="binary" if dicho else "Likert")
    _exports({tr("Reliability", "الثبات"): a.total, tr("Items", "الفقرات"): tab,
              tr("Guttman", "جتمان"): ps.guttman(d)}, "aetheris_reliability", "rel", meth, refs, txt,
             tr("Reliability of the scale", "ثبات المقياس"))
    _code(pyr.code("reliability", items=cols), "rel_code")


# ---------------------------------------------------------- judges & agreement
def _judges(guided):
    df = _data_or_demo([("raters_demo", "Judges' ratings (demo)", "psy_j1",
                         tr("👥 Judges' ratings (40 items × 8 judges)", "👥 تقديرات محكّمين (40 فقرة × 8 محكّمين)")),
                        ("content_validity_demo", "Content validity panel (demo)", "psy_j2",
                         tr("📝 Content validity panel (25 items × 9 judges)", "📝 لجنة صدق محتوى (25 فقرة × 9 محكّمين)"))])
    cand = _num_any(df)
    if len(cand) < 2:
        _need("At least two rater columns are needed.", "يلزم عمودان على الأقل لتقديرات المحكّمين.")
    if guided:
        st.info(tr("Each **row** is one case (an item, a pupil, a radiograph…) and each **column** one judge.",
                   "كل **صف** حالة واحدة (فقرة أو تلميذ أو صورة…) وكل **عمود** محكّم واحد."))
    cols = st.multiselect(tr("Judges", "المحكّمون"), cand, default=cand, key="jg_cols")
    if len(cols) < 2:
        _need("Select at least two judges.", "اختر محكّمين اثنين على الأقل.")
    J = df[cols].dropna()
    ordered = st.checkbox(tr("The rating categories are ordered (a relevance or severity scale)",
                             "فئات التقدير مرتَّبة (مقياس صلة أو شدّة)"), value=True, key="jg_ord")

    st.markdown("#### " + tr("Agreement among the judges", "الاتفاق بين المحكّمين"))
    ag = ps.percent_agreement(J)
    ag1 = ps.percent_agreement(J, tolerance=1)
    fl = ps.fleiss_kappa(J)
    kr = ps.krippendorff_alpha(J, level="ordinal" if ordered else "nominal")
    kw = ps.kendall_w(J)
    m = st.columns(5)
    m[0].metric(tr("Exact agreement", "الاتفاق التام"), f"{ag['agreement %']:.1f}%")
    m[1].metric(tr("Within 1 category", "اتفاق بفارق فئة"), f"{ag1['agreement %']:.1f}%")
    m[2].metric(tr("Fleiss κ", "كابا فليس"), f"{fl['kappa']:.3f}", help=f"p = {_fp(fl['p'])}")
    m[3].metric(tr("Krippendorff α", "ألفا كريبندورف"), f"{kr['alpha']:.3f}")
    m[4].metric(tr("Kendall W", "معامل كندال W"), f"{kw['W']:.3f}", help=f"p = {_fp(kw['p'])}")

    rows = [{"Statistic": tr("Percent agreement", "نسبة الاتفاق"), "Value": ag["agreement %"] / 100, "p-value": np.nan},
            {"Statistic": tr("Fleiss κ", "كابا فليس"), "Value": fl["kappa"], "p-value": fl["p"]},
            {"Statistic": tr("Fleiss κ (exact)", "كابا فليس (الصيغة الدقيقة)"),
             "Value": ps.fleiss_kappa(J, exact=True)["kappa"], "p-value": np.nan},
            {"Statistic": tr("Krippendorff α (nominal)", "ألفا كريبندورف (اسمي)"),
             "Value": ps.krippendorff_alpha(J, level="nominal")["alpha"], "p-value": np.nan},
            {"Statistic": tr("Krippendorff α (ordinal)", "ألفا كريبندورف (رتبي)"),
             "Value": ps.krippendorff_alpha(J, level="ordinal")["alpha"], "p-value": np.nan},
            {"Statistic": tr("Krippendorff α (interval)", "ألفا كريبندورف (فتري)"),
             "Value": ps.krippendorff_alpha(J, level="interval")["alpha"], "p-value": np.nan},
            {"Statistic": tr("Kendall W", "معامل كندال W"), "Value": kw["W"], "p-value": kw["p"]},
            {"Statistic": tr("ICC(2,1) — single rater", "ICC(2,1) — محكّم واحد"),
             "Value": float(ps.icc_table(J).set_index("type").loc["ICC2", "ICC"]), "p-value": np.nan},
            {"Statistic": tr("ICC(2,k) — mean of the judges", "ICC(2,k) — متوسط المحكّمين"),
             "Value": float(ps.icc_table(J).set_index("type").loc["ICC2k", "ICC"]), "p-value": np.nan}]
    _table(pd.DataFrame(rows), digits=4)

    with st.expander(tr("Two judges at a time: Cohen's kappa", "محكّمان في كل مرة: كابا كوهين"), expanded=len(cols) == 2):
        c1, c2 = st.columns(2)
        j1 = c1.selectbox(tr("First judge", "المحكّم الأول"), cols, index=0, key="jg_a")
        j2 = c2.selectbox(tr("Second judge", "المحكّم الثاني"), cols, index=min(1, len(cols) - 1), key="jg_b")
        if j1 != j2:
            wk = ["unweighted"] + (["linear", "quadratic"] if ordered else [])
            kk = [ps.cohen_kappa(J[j1], J[j2], weights=w) for w in wk]
            _table(pd.DataFrame([{"Statistic": {"unweighted": tr("Cohen κ", "كابا كوهين"),
                                                "linear": tr("Weighted κ (linear)", "كابا الموزونة (خطية)"),
                                                "quadratic": tr("Weighted κ (quadratic)", "كابا الموزونة (تربيعية)")}[w],
                                  "Value": k["kappa"], "SE": k["se"], "z": k["z"], "p-value": k["p"],
                                  "Lower": k["CI"][0], "Upper": k["CI"][1]} for w, k in zip(wk, kk)]))
            st.markdown("**" + tr("Cross-tabulation of the two judges", "جدول تقاطع تقديرات المحكّمين") + "**")
            _table(kk[0]["table"].reset_index().rename(columns={"index": tr("Judge 1", "المحكّم 1")}), digits=0)
        if len(cols) > 2:
            st.markdown("**" + tr("Every pair of judges", "كل زوج من المحكّمين") + "**")
            from itertools import combinations
            pr = [{"Comparison": f"{a} ↔ {b}", "Value": ps.cohen_kappa(J[a], J[b])["kappa"],
                   "p-value": ps.cohen_kappa(J[a], J[b])["p"]} for a, b in combinations(cols, 2)]
            pair = pd.DataFrame(pr).sort_values("Value", ascending=False)
            _table(pair)
            low = pair.loc[pair["Value"] < 0.40, "Comparison"].tolist()
            if low:
                st.warning(tr(f"Pairs agreeing only slightly (κ < 0.40): {', '.join(low[:6])}"
                              + ("…" if len(low) > 6 else ""),
                              f"أزواج اتفاقها ضعيف (كابا < 0.40): {'، '.join(low[:6])}" + ("…" if len(low) > 6 else "")))

    _bar(pd.DataFrame({"Judge": cols, "mean": [float(J[c].mean()) for c in cols]}), "Judge", "mean",
         tr("Mean rating of each judge (severity)", "متوسط تقدير كل محكّم (مدى التشدد)"), "judge_means", "jg_bar",
         colour=2, hline=float(J.to_numpy(float).mean()), hlabel=tr("overall mean", "المتوسط العام"))

    txt = pyr.interpret_agreement(fl, "fleiss", _lang())
    insight(txt)
    meth, refs = _methodology("agreement", raters=len(cols), subjects=len(J),
                              categories=int(np.unique(J.to_numpy().ravel()).size), ordered=ordered)
    _exports({tr("Agreement", "الاتفاق"): pd.DataFrame(rows)}, "aetheris_agreement", "jg", meth, refs, txt,
             tr("Agreement among the judges", "الاتفاق بين المحكّمين"))
    _code(pyr.code("agreement", items=cols), "jg_code")


# ---------------------------------------------------------- validity
def _validity(guided):
    df = _data_or_demo([("attitude_scale_demo", "Attitude scale (demo)", "psy_v1",
                         tr("📋 Attitude scale with a criterion", "📋 مقياس اتجاهات مع محك")),
                        ("content_validity_demo", "Content validity panel (demo)", "psy_v2",
                         tr("📝 Content validity panel", "📝 لجنة صدق محتوى"))])
    kind = st.selectbox(tr("Type of validity", "نوع الصدق"),
                        ["content", "internal", "extreme", "criterion", "convergent"],
                        format_func=lambda k: {"content": tr("Judges (content validity: CVR, CVI, Aiken V)",
                                                             "المحكّمون (صدق المحتوى: CVR وCVI ومعامل أيكن)"),
                                               "internal": tr("Internal consistency (item ↔ dimension ↔ total)",
                                                              "الاتساق الداخلي (الفقرة ↔ البُعد ↔ الكلية)"),
                                               "extreme": tr("Discrimination by extreme groups (27%)",
                                                             "التمييز بالمقارنة الطرفية (27%)"),
                                               "criterion": tr("Criterion: concurrent or predictive",
                                                               "المحك: التلازمي أو التنبؤي"),
                                               "convergent": tr("Convergent & discriminant (AVE, CR, Fornell-Larcker, HTMT)",
                                                                "التقاربي والتمييزي (AVE وCR وفورنل-لاركر وHTMT)")}[k],
                        key="val_kind")
    if kind == "content":
        _content_validity(df, guided)
    elif kind == "internal":
        _internal_validity(df, guided)
    elif kind == "extreme":
        _extreme_validity(df, guided)
    elif kind == "criterion":
        _criterion_validity(df, guided)
    else:
        _convergent_validity(df, guided)


def _content_validity(df, guided):
    if guided:
        st.info(tr("Each **row** is one item of the draft instrument and each **column** one expert's rating of its "
                   "relevance. Name the item column if you have one.",
                   "كل **صف** فقرة من فقرات الأداة في صورتها الأولية، وكل **عمود** تقدير محكّم لمدى صلتها. "
                   "وحدِّد عمود أسماء الفقرات إن وُجد."))
    txt = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    c1, c2, c3, c4 = st.columns(4)
    label = c1.selectbox(tr("Item names (optional)", "أسماء الفقرات (اختياري)"), ["—"] + txt, key="cv_lab")
    smin = int(c2.number_input(tr("Lowest rating", "أدنى تقدير"), value=1, step=1, key="cv_min"))
    smax = int(c3.number_input(tr("Highest rating", "أعلى تقدير"), value=4, step=1, key="cv_max"))
    rmin = int(c4.number_input(tr("“Essential” from", "«أساسية» من تقدير"), value=max(smax - 1, smin + 1), step=1, key="cv_rel",
                               help=tr("Ratings of this value and above count as essential / relevant.",
                                       "تُحسب التقديرات من هذه القيمة وما فوقها فقرةً أساسية أو ذات صلة.")))
    jcols = st.multiselect(tr("Judges", "المحكّمون"), _num_any(df),
                           default=[c for c in _num_any(df) if df[c].dropna().between(smin, smax).all()],
                           key="cv_judges")
    if len(jcols) < 3:
        _need("A content-validity panel needs at least three judges.", "تحتاج لجنة صدق المحتوى إلى ثلاثة محكّمين على الأقل.")
    R = df[jcols].copy()
    R.index = df[label].astype(str) if label != "—" else [f"{tr('Item', 'الفقرة')} {i + 1}" for i in range(len(df))]
    out = ps.content_validity(R, relevance_min=rmin, scale_max=smax, scale_min=smin)
    sc = out["scale"]
    m = st.columns(5)
    m[0].metric(tr("Judges", "المحكّمون"), int(sc["judges"]))
    m[1].metric(tr("Critical CVR", "القيمة الحرجة لـ CVR"), f"{sc['critical CVR']:.3f}")
    m[2].metric("S-CVI/Ave", f"{sc['CVI (S-CVI/Ave)']:.3f}")
    m[3].metric("S-CVI/UA", f"{sc['S-CVI/UA']:.3f}")
    m[4].metric(tr("Items retained", "الفقرات المقبولة"), f"{int(sc['items retained'])}/{int(sc['items'])}")
    st.caption(tr(f"The critical content validity ratio for {int(sc['judges'])} judges is {sc['critical CVR']:.3f} "
                  "(exact binomial, one-tailed, α = 0.05; Ayre & Scally, 2014).",
                  f"القيمة الحرجة لنسبة صدق المحتوى عند {int(sc['judges'])} محكّمين هي {sc['critical CVR']:.3f} "
                  "(اختبار حدّي دقيق أحادي الطرف، α = 0.05؛ آير وسكالي، 2014)."))
    items = out["items"]
    _table(items[["Item", "essential", "CVR", "I-CVI", "modified κ", "κ rating", "Aiken V", "V lower", "V upper",
                  "mean rating", "keep (CVR)"]])
    drop = items.loc[~items["keep (CVR)"], "Item"].tolist()
    if drop:
        st.warning(tr(f"Below the critical ratio, so to be revised or deleted: {', '.join(map(str, drop))}.",
                      f"دون القيمة الحرجة، فتُعدَّل أو تُحذف: {'، '.join(map(str, drop))}."))
    _bar(items.sort_values("CVR"), "Item", "CVR", tr("Content validity ratio per item", "نسبة صدق المحتوى لكل فقرة"),
         "cvr", "cv_bar", hline=sc["critical CVR"], hlabel=tr("critical value", "القيمة الحرجة"))
    _bar(items.sort_values("Aiken V"), "Item", "Aiken V", tr("Aiken's V per item", "معامل V لأيكن لكل فقرة"),
         "aiken_v", "cv_bar2", colour=1, hline=0.70, hlabel="0.70")
    with st.expander(tr("Agreement among the judges on the whole panel", "اتفاق المحكّمين على اللجنة كاملة")):
        fl = ps.fleiss_kappa(R)
        kr = ps.krippendorff_alpha(R, level="ordinal")
        kd = ps.kendall_w(R)
        _table(pd.DataFrame([{"Statistic": tr("Fleiss κ", "كابا فليس"), "Value": fl["kappa"], "p-value": fl["p"]},
                             {"Statistic": tr("Krippendorff α (ordinal)", "ألفا كريبندورف (رتبي)"),
                              "Value": kr["alpha"], "p-value": np.nan},
                             {"Statistic": tr("Kendall W", "معامل كندال W"), "Value": kd["W"], "p-value": kd["p"]},
                             {"Statistic": tr("Percent agreement", "نسبة الاتفاق"),
                              "Value": ps.percent_agreement(R)["agreement %"] / 100, "p-value": np.nan}]))
    txt = pyr.interpret_content(out, _lang())
    insight(txt)
    meth, refs = _methodology("content", judges=int(sc["judges"]), items=int(sc["items"]), scale_max=smax)
    _exports({tr("Items", "الفقرات"): items, tr("Scale", "المقياس"): pd.DataFrame([sc])},
             "aetheris_content_validity", "cv", meth, refs, txt, tr("Content validity", "صدق المحتوى"))
    _code(pyr.code("content", items=jcols), "cv_code")


def _internal_validity(df, guided):
    cand = _likert_cols(df) or _num_any(df)
    groups = _prefix_groups(cand)
    if not groups:
        _need("Name the items so that the dimension shows in the name (A1, A2 … B1, B2 …), or use the convergent "
              "validity page where the dimensions are chosen by hand.",
              "سمِّ الفقرات بحيث يظهر البُعد في الاسم (A1 وA2 … B1 وB2 …)، أو استخدم صفحة الصدق التقاربي حيث "
              "تُختار الأبعاد يدوياً.")
    pick = st.multiselect(tr("Dimensions", "الأبعاد"), list(groups), default=list(groups), key="iv_dims")
    dims = {k: groups[k] for k in pick}
    if not dims:
        _need("Select at least one dimension.", "اختر بُعداً واحداً على الأقل.")
    corrected = st.checkbox(tr("Correct for the item's own contribution to the total",
                               "تصحيح الارتباط من إسهام الفقرة نفسها في المجموع"), value=True, key="iv_corr")
    out = ps.item_dimension(df, dims, corrected)
    _table(out[["Dimension", "Item", "mean", "sd", "r with dimension", "p (dimension)", "r with total",
                "p (total)", "decision"]])
    weak = out.loc[out["r with dimension"] < 0.30, "Item"].tolist()
    if weak:
        st.warning(tr(f"Items correlating below 0.30 with their own dimension: {', '.join(map(str, weak))}.",
                      f"فقرات ارتباطها ببُعدها أقل من 0.30: {'، '.join(map(str, weak))}."))
    st.markdown("##### " + tr("Correlations between the dimensions and the total",
                              "ارتباطات الأبعاد بعضها ببعض وبالدرجة الكلية"))
    dm = ps.dimension_matrix(df, dims, corrected)
    _table(dm.reset_index().rename(columns={"index": tr("Dimension", "البُعد")}))
    fig = go.Figure(go.Heatmap(z=dm.to_numpy(float), x=list(dm.columns), y=list(dm.index), colorscale="RdBu",
                               zmid=0, zmin=-1, zmax=1, text=np.round(dm.to_numpy(float), 2),
                               texttemplate="%{text}", colorbar=dict(title="r")))
    ch.style_academic(fig, tr("Dimension correlation matrix", "مصفوفة ارتباطات الأبعاد"), legend="none", rtl=is_ar())
    _chart(fig, "iv_heat", "dimension_correlations")
    fig2 = go.Figure()
    for i, dim in enumerate(dims):
        sub = out[out["Dimension"] == dim]
        fig2.add_trace(go.Bar(name=str(dim), x=sub["Item"].astype(str), y=sub["r with dimension"],
                              marker_color=PAL[i % len(PAL)]))
    fig2.add_hline(y=0.30, line_dash="dash", line_color="#b00", annotation_text="0.30")
    ch.style_academic(fig2, tr("Item correlation with its own dimension", "ارتباط الفقرة ببُعدها"), rtl=is_ar())
    _chart(fig2, "iv_bar", "item_dimension_r")
    n = int(df[[c for v in dims.values() for c in v]].dropna().shape[0])
    _insight(tr(f"Every item correlates with its own dimension between {out['r with dimension'].min():.3f} and "
               f"{out['r with dimension'].max():.3f}; {int((out['r with dimension'] >= 0.30).sum())} of "
               f"{len(out)} items reach the conventional 0.30. The dimensions correlate with the total between "
               f"{dm['Total'].min():.3f} and {dm['Total'].max():.3f}, which is the evidence that they belong to one "
               "instrument while remaining distinguishable from one another.",
               f"تراوح ارتباط الفقرة ببُعدها بين {out['r with dimension'].min():.3f} و{out['r with dimension'].max():.3f}، "
               f"وبلغت {int((out['r with dimension'] >= 0.30).sum())} فقرة من {len(out)} الحدَّ المتعارف عليه 0.30. "
               f"وتراوح ارتباط الأبعاد بالدرجة الكلية بين {dm['Total'].min():.3f} و{dm['Total'].max():.3f}، وهو الدليل "
               "على أنها تنتمي إلى أداة واحدة مع بقائها متمايزة بعضها عن بعض."))
    meth, refs = _methodology("validity", kinds=("internal",), n=n, dims=len(dims))
    _exports({tr("Items", "الفقرات"): out, tr("Dimensions", "الأبعاد"): dm.reset_index()},
             "aetheris_internal_validity", "iv", meth, refs, _LAST[0],
             tr("Internal consistency validity", "صدق الاتساق الداخلي"))
    _code(pyr.code("reliability", items=[c for v in dims.values() for c in v]), "iv_code")


def _extreme_validity(df, guided):
    cand = _likert_cols(df) or _num_any(df)
    groups = _prefix_groups(cand)
    default = max(groups.values(), key=len) if groups else cand
    cols = st.multiselect(tr("Items", "الفقرات"), cand, default=default, key="eg_items")
    if len(cols) < 2:
        _need("Select at least two items.", "اختر فقرتين على الأقل.")
    c1, c2 = st.columns(2)
    pct = c2.slider(tr("Size of each extreme group (%)", "حجم كل فئة طرفية (%)"), 10, 50, 27, key="eg_pct") / 100
    tot = c1.selectbox(tr("Rank the respondents by", "رتِّب المشاركين حسب"),
                       ["__sum__"] + _num_any(df), key="eg_tot",
                       format_func=lambda c: tr("the total of the selected items", "مجموع الفقرات المختارة")
                       if c == "__sum__" else str(c))
    out = ps.extreme_groups(df, cols, pct, None if tot == "__sum__" else tot)
    st.caption(tr(f"{out.attrs['group size']} respondents in each extreme group, out of {out.attrs['n']}. "
                  "The 27% split gives the most powerful comparison when the ranking variable is normally distributed "
                  "(Kelley, 1939).",
                  f"{out.attrs['group size']} مشاركاً في كل فئة طرفية من أصل {out.attrs['n']}. "
                  "ونسبة 27% تعطي أقوى مقارنة عندما يكون متغيّر الترتيب موزَّعاً اعتدالياً (كيلي، 1939)."))
    _table(out)
    bad = out.loc[~out["discriminates"], "Item"].tolist()
    if bad:
        st.warning(tr(f"Items that do not discriminate between the extreme groups: {', '.join(map(str, bad))}.",
                      f"فقرات لا تميّز بين الفئتين الطرفيتين: {'، '.join(map(str, bad))}."))
    fig = go.Figure()
    fig.add_trace(go.Bar(name=tr("Upper group", "الفئة العليا"), x=out["Item"].astype(str), y=out["upper mean"],
                         marker_color=PAL[0]))
    fig.add_trace(go.Bar(name=tr("Lower group", "الفئة الدنيا"), x=out["Item"].astype(str), y=out["lower mean"],
                         marker_color=PAL[3 % len(PAL)]))
    ch.style_academic(fig, tr("Item means in the two extreme groups", "متوسطات الفقرات في الفئتين الطرفيتين"), rtl=is_ar())
    _chart(fig, "eg_bar", "extreme_groups")
    _bar(out, "Item", "Cohen d", tr("Effect size of the discrimination", "حجم أثر التمييز"), "extreme_d", "eg_bar2",
         colour=2, hline=0.80, hlabel="0.80")
    _insight(tr(f"{int(out['discriminates'].sum())} of {len(out)} items discriminate significantly between the top and "
               f"bottom {pct:.0%} of the distribution (p ≤ 0.05), with effect sizes from {out['Cohen d'].min():.2f} to "
               f"{out['Cohen d'].max():.2f}. " +
               (f"{', '.join(map(str, bad))} do not and should be revised or deleted." if bad
                else "Every item discriminates, which supports the discriminating power of the instrument as a whole."),
               f"تميّز {int(out['discriminates'].sum())} فقرة من {len(out)} تمييزاً دالًّا بين أعلى {pct:.0%} وأدنى "
               f"{pct:.0%} من التوزيع (p ≤ 0.05)، وتراوحت أحجام الأثر بين {out['Cohen d'].min():.2f} و"
               f"{out['Cohen d'].max():.2f}. " +
               (f"ولا تميّز الفقرات: {'، '.join(map(str, bad))}، فتحتاج تعديلاً أو حذفاً." if bad
                else "وكل الفقرات مميِّزة، وهو ما يدعم القدرة التمييزية للأداة كلها.")))
    meth, refs = _methodology("validity", kinds=("extreme",), n=out.attrs["n"])
    _exports({tr("Extreme groups", "المقارنة الطرفية"): out}, "aetheris_extreme_groups", "eg", meth, refs,
             _LAST[0], tr("Discrimination by extreme groups", "التمييز بالمقارنة الطرفية"))
    _code(pyr.code("items", items=cols), "eg_code")


def _criterion_validity(df, guided):
    cand = _likert_cols(df) or _num_any(df)
    groups = _prefix_groups(cand)
    c1, c2 = st.columns(2)
    default = max(groups.values(), key=len) if groups else cand
    cols = c1.multiselect(tr("Items of the scale", "فقرات المقياس"), cand, default=default, key="cr_items")
    others = [c for c in _num_any(df) if c not in cols]
    if not others:
        _need("The dataset needs an external criterion column (a grade, an expert rating, a later outcome…) that is "
              "not one of the items.", "تحتاج البيانات عموداً للمحك الخارجي (درجة أو تقدير خبير أو نتيجة لاحقة…) "
                                       "لا يكون من فقرات المقياس.")
    crit = c2.selectbox(tr("External criterion", "المحك الخارجي"), others, key="cr_crit")
    if len(cols) < 1:
        _need("Select the items of the scale.", "اختر فقرات المقياس.")
    kind = st.radio(tr("Timing of the criterion", "زمن المحك"), ["concurrent", "predictive"], horizontal=True, key="cr_kind",
                    format_func=lambda k: tr("Concurrent (measured at the same time)", "تلازمي (قيس في الوقت نفسه)")
                    if k == "concurrent" else tr("Predictive (measured later)", "تنبؤي (قيس لاحقاً)"))
    rel_s = float(ps.cronbach(df[cols]).total["raw_alpha"].iloc[0]) if len(cols) > 1 else np.nan
    c1, c2 = st.columns(2)
    use_corr = c1.checkbox(tr("Correct for attenuation (unreliability of the measures)",
                              "تصحيح أثر التخفيف (عدم ثبات المقياسين)"), value=len(cols) > 1, key="cr_att")
    rel_c = c2.number_input(tr("Reliability of the criterion", "ثبات المحك"), 0.10, 1.0, 0.90, 0.01, key="cr_relc") \
        if use_corr else None
    out = ps.criterion_validity(df, cols, crit, rel_s if use_corr and np.isfinite(rel_s) else None, rel_c)
    m = st.columns(5)
    m[0].metric("r", f"{out['r']:.3f}", help=f"p = {_fp(out['p'])}")
    m[1].metric(tr("95% CI", "فترة ثقة 95%"), f"[{out['CI'][0]:.2f}, {out['CI'][1]:.2f}]")
    m[2].metric("R²", f"{out['R²']:.3f}")
    m[3].metric(tr("Spearman ρ", "رو سبيرمان"), f"{out['rho']:.3f}")
    key = "corrected for attenuation" if "corrected for attenuation" in out else "corrected for attenuation (scale only)"
    m[4].metric(tr("Corrected", "المصحَّح"), f"{out[key]:.3f}" if key in out else "—")
    rows = [{"Statistic": tr("Pearson r", "ارتباط بيرسون"), "Value": out["r"], "p-value": out["p"]},
            {"Statistic": tr("Lower 95%", "الحد الأدنى 95%"), "Value": out["CI"][0], "p-value": np.nan},
            {"Statistic": tr("Upper 95%", "الحد الأعلى 95%"), "Value": out["CI"][1], "p-value": np.nan},
            {"Statistic": tr("Spearman ρ", "رو سبيرمان"), "Value": out["rho"], "p-value": out["p_rho"]},
            {"Statistic": tr("Coefficient of determination R²", "معامل التحديد R²"), "Value": out["R²"], "p-value": np.nan},
            {"Statistic": tr("Standard error of estimate", "الخطأ المعياري للتقدير"),
             "Value": out["standard error of estimate"], "p-value": np.nan}]
    if key in out:
        rows.append({"Statistic": tr("Corrected for attenuation", "مصحَّح من أثر التخفيف"), "Value": out[key], "p-value": np.nan})
    _table(pd.DataFrame(rows))
    score = df[cols].sum(axis=1) if len(cols) > 1 else df[cols[0]]
    d = pd.DataFrame({"score": score, crit: df[crit]}).dropna()
    fig = go.Figure(go.Scatter(x=d["score"], y=d[crit], mode="markers",
                               marker=dict(color=PAL[0], size=8, opacity=0.75), name=tr("Cases", "الحالات")))
    if len(d) > 2:
        b, a0 = np.polyfit(d["score"], d[crit], 1)
        xs = np.linspace(d["score"].min(), d["score"].max(), 50)
        fig.add_trace(go.Scatter(x=xs, y=a0 + b * xs, mode="lines", line=dict(color="#b00", width=2),
                                 name=tr("Regression line", "خط الانحدار")))
    ch.style_academic(fig, tr(f"Scale score against {crit}", f"درجة المقياس في مقابل {crit}"),
                      x_title=tr("Scale score", "درجة المقياس"), y_title=str(crit), rtl=is_ar())
    _chart(fig, "cr_sc", "criterion_validity")
    txt = pyr.interpret_validity(out, _lang())
    insight(txt)
    meth, refs = _methodology("validity", kinds=("criterion",), n=out["n"],
                              criterion=f"{crit} ({'measured at the same time' if kind == 'concurrent' else 'measured later'})")
    _exports({tr("Criterion validity", "صدق المحك"): pd.DataFrame(rows)}, "aetheris_criterion_validity", "cr",
             meth, refs, txt, tr("Criterion validity", "صدق المحك"))
    _code(pyr.code("reliability", items=cols), "cr_code")


def _convergent_validity(df, guided):
    cand = _likert_cols(df) or _num_any(df)
    groups = _prefix_groups(cand)
    if guided:
        st.info(tr("Convergent validity asks whether the items of a dimension share enough variance (AVE ≥ 0.50, "
                   "CR ≥ 0.70); discriminant validity asks whether the dimensions are distinguishable "
                   "(Fornell-Larcker and HTMT < 0.85).",
                   "يسأل الصدق التقاربي: هل تتقاسم فقرات البُعد قدراً كافياً من التباين (AVE ≥ 0.50 وCR ≥ 0.70)؟ "
                   "ويسأل الصدق التمييزي: هل الأبعاد متمايزة (محك فورنل-لاركر وHTMT < 0.85)؟"))
    n_dims = st.number_input(tr("Number of dimensions", "عدد الأبعاد"), 2, 10, max(min(len(groups), 6), 2), key="cd_n")
    keys = list(groups)
    dims = {}
    cols_ui = st.columns(min(int(n_dims), 3))
    for i in range(int(n_dims)):
        with cols_ui[i % len(cols_ui)]:
            name = st.text_input(tr(f"Name of dimension {i + 1}", f"اسم البُعد {i + 1}"),
                                 value=keys[i] if i < len(keys) else f"D{i + 1}", key=f"cd_nm{i}")
            its = st.multiselect(name or f"D{i + 1}", cand,
                                 default=groups[keys[i]] if i < len(keys) else [], key=f"cd_it{i}")
            if len(its) >= 2:
                dims[name or f"D{i + 1}"] = its
    if len(dims) < 2:
        _need("Give at least two dimensions of two items each.", "حدِّد بُعدين على الأقل، في كل منهما فقرتان على الأقل.")
    out = ps.convergent_discriminant(df, dims)
    st.markdown("##### " + tr("Convergent validity", "الصدق التقاربي"))
    _table(out["summary"])
    bad = out["summary"].loc[~out["summary"]["AVE ≥ 0.50"], "Dimension"].tolist()
    if bad:
        st.warning(tr(f"Average variance extracted below 0.50 for: {', '.join(map(str, bad))}.",
                      f"متوسط التباين المستخلَص أقل من 0.50 في: {'، '.join(map(str, bad))}."))
    st.markdown("##### " + tr("Discriminant validity — Fornell-Larcker (√AVE on the diagonal)",
                              "الصدق التمييزي — محك فورنل-لاركر (جذر AVE على القطر)"))
    _table(out["fornell_larcker"].reset_index().rename(columns={"index": tr("Dimension", "البُعد")}))
    st.caption(tr("The criterion holds when the diagonal value of a dimension exceeds its correlation with every "
                  "other dimension.", "يتحقق المحك عندما تتجاوز القيمة القطرية للبُعد ارتباطه بكل بُعد آخر.")
               + " " + (tr("✅ The criterion holds.", "✅ المحك متحقق.") if out["fornell_larcker_ok"]
                        else tr("⚠️ The criterion does not hold for at least one pair.", "⚠️ المحك غير متحقق في زوج واحد على الأقل.")))
    st.markdown("##### " + tr("Discriminant validity — HTMT ratio", "الصدق التمييزي — نسبة HTMT"))
    ht = out["htmt"]
    _table(ht.reset_index().rename(columns={"index": tr("Dimension", "البُعد")}))
    off = ht.to_numpy(float)[np.triu_indices(len(ht), 1)]
    st.caption(tr(f"The largest ratio is {np.nanmax(off):.3f}; values below 0.85 support discriminant validity "
                  "(Henseler, Ringle & Sarstedt, 2015).",
                  f"أكبر نسبة {np.nanmax(off):.3f}؛ والقيم دون 0.85 تدعم الصدق التمييزي (هنسلر ورينغل وسارستيدت، 2015)."))
    fig = go.Figure(go.Heatmap(z=ht.to_numpy(float), x=list(ht.columns), y=list(ht.index), colorscale="Reds",
                               zmin=0, zmax=1, text=np.round(ht.to_numpy(float), 2), texttemplate="%{text}",
                               colorbar=dict(title="HTMT")))
    ch.style_academic(fig, tr("HTMT matrix", "مصفوفة HTMT"), legend="none", rtl=is_ar())
    _chart(fig, "cd_heat", "htmt")
    s = out["summary"]
    _insight(tr(f"Average variance extracted runs from {s['AVE'].min():.3f} to {s['AVE'].max():.3f} and composite "
               f"reliability from {s['CR'].min():.3f} to {s['CR'].max():.3f}; "
               f"{int(s['AVE ≥ 0.50'].sum())} of {len(s)} dimensions reach the 0.50 threshold for convergent validity "
               f"and {int(s['CR ≥ 0.70'].sum())} reach 0.70 for composite reliability. "
               + ("The Fornell-Larcker criterion holds and " if out["fornell_larcker_ok"] else
                  "The Fornell-Larcker criterion fails for at least one pair, and ")
               + (f"the largest HTMT ratio is {np.nanmax(off):.3f}, below the 0.85 limit, so the dimensions are "
                  "empirically distinguishable." if np.nanmax(off) < 0.85 else
                  f"the largest HTMT ratio is {np.nanmax(off):.3f}, above the 0.85 limit, so at least two dimensions "
                  "are measuring much the same thing."),
               f"تراوح متوسط التباين المستخلَص بين {s['AVE'].min():.3f} و{s['AVE'].max():.3f}، والثبات المركَّب بين "
               f"{s['CR'].min():.3f} و{s['CR'].max():.3f}؛ وبلغت {int(s['AVE ≥ 0.50'].sum())} من {len(s)} أبعاد حدَّ "
               f"0.50 للصدق التقاربي، و{int(s['CR ≥ 0.70'].sum())} حدَّ 0.70 للثبات المركَّب. "
               + ("ومحك فورنل-لاركر متحقق، و" if out["fornell_larcker_ok"] else
                  "ومحك فورنل-لاركر غير متحقق في زوج واحد على الأقل، و")
               + (f"أكبر نسبة HTMT {np.nanmax(off):.3f} وهي دون حدّ 0.85، فالأبعاد متمايزة تجريبياً."
                  if np.nanmax(off) < 0.85 else
                  f"أكبر نسبة HTMT {np.nanmax(off):.3f} وهي فوق حدّ 0.85، فهناك بُعدان على الأقل يقيسان الشيء نفسه تقريباً.")))
    meth, refs = _methodology("validity", kinds=("convergent",),
                              n=int(df[[c for v in dims.values() for c in v]].dropna().shape[0]), dims=len(dims))
    _exports({tr("Convergent", "التقاربي"): out["summary"],
              tr("Fornell-Larcker", "فورنل-لاركر"): out["fornell_larcker"].reset_index(),
              "HTMT": ht.reset_index()}, "aetheris_convergent_validity", "cd", meth, refs, _LAST[0],
             tr("Convergent and discriminant validity", "الصدق التقاربي والتمييزي"))
    _code(pyr.code("reliability", items=[c for v in dims.values() for c in v]), "cd_code")


# ---------------------------------------------------------- item analysis
def _items(guided):
    df = _data_or_demo([("achievement_test_demo", "Achievement test (demo)", "psy_i1",
                         tr("✏️ Achievement test (30 items, 0/1)", "✏️ اختبار تحصيلي (30 فقرة، 0/1)")),
                        ("mcq_responses_demo", "Multiple-choice responses (demo)", "psy_i2",
                         tr("🔤 Multiple-choice answers (20 items, A–D)", "🔤 إجابات اختيار من متعدد (20 فقرة، أ–د)")),
                        ("attitude_scale_demo", "Attitude scale (demo)", "psy_i3",
                         tr("📋 Attitude scale (graded items)", "📋 مقياس اتجاهات (فقرات متدرّجة)"))])
    letters = [c for c in df.columns if is_text(df[c]) and df[c].dropna().astype(str).str.len().le(3).all()
               and 2 <= df[c].nunique() <= 8]
    mode = st.radio(tr("The responses are", "الاستجابات"), ["scored", "options"], horizontal=True, key="ia_mode",
                    format_func=lambda m: tr("already scored (0/1 or graded)", "مصحَّحة بالفعل (0/1 أو متدرّجة)")
                    if m == "scored" else tr("the chosen options (A, B, C, D)", "البدائل المختارة (أ، ب، ج، د)"),
                    index=0 if not letters or _binary_cols(df) else 1)
    if mode == "options":
        if not letters:
            _need("No option columns found: the responses should be single letters or short codes.",
                  "لم تُعثر على أعمدة بدائل: ينبغي أن تكون الاستجابات حروفاً مفردة أو رموزاً قصيرة.")
        cols = st.multiselect(tr("Items", "الفقرات"), letters, default=letters, key="ia_opt")
        if not cols:
            _need("Select the items.", "اختر الفقرات.")
        st.markdown("##### " + tr("Answer key", "مفتاح التصحيح"))
        opts = sorted({str(v) for c in cols for v in df[c].dropna().unique()})
        guess = {c: df[c].mode().iloc[0] for c in cols}
        key = {}
        grid = st.columns(min(len(cols), 6))
        for i, c in enumerate(cols):
            with grid[i % len(grid)]:
                key[c] = st.selectbox(str(c), opts, index=opts.index(str(guess[c])) if str(guess[c]) in opts else 0,
                                      key=f"ia_k{c}")
        scored = pd.DataFrame({c: (df[c].astype(str) == str(key[c])).astype(int) for c in cols})
        n_opt = len(opts)
    else:
        cand = _binary_cols(df) or _likert_cols(df) or _num_any(df)
        groups = _prefix_groups(cand)
        default = max(groups.values(), key=len) if groups else cand
        cols = st.multiselect(tr("Items", "الفقرات"), cand, default=default, key="ia_sc")
        if len(cols) < 2:
            _need("Select at least two items.", "اختر فقرتين على الأقل.")
        scored = df[cols]
        key = None
        n_opt = None
    if scored.shape[1] < 2:
        _need("Item analysis needs at least two items.", "يحتاج تحليل الفقرات إلى فقرتين على الأقل.")
    c1, c2, c3 = st.columns(3)
    pct = c1.slider(tr("Size of each extreme group (%)", "حجم كل فئة طرفية (%)"), 10, 50, 27, key="ia_pct") / 100
    opt_n = c2.number_input(tr("Number of options (for the guessing correction)", "عدد البدائل (لتصحيح التخمين)"),
                            0, 10, int(n_opt or 0), key="ia_nopt")
    mx = c3.number_input(tr("Maximum score of an item", "الدرجة العظمى للفقرة"),
                         value=float(scored.to_numpy(float).max()), key="ia_max")
    out = itm.item_analysis(scored, pct=pct, options=int(opt_n) or None, max_score=mx)
    st.caption(tr(f"{out.attrs['n']} cases, {out.attrs['items']} items, {out.attrs['group size']} in each extreme group.",
                  f"{out.attrs['n']} حالة، و{out.attrs['items']} فقرة، و{out.attrs['group size']} في كل فئة طرفية."))
    m = st.columns(5)
    m[0].metric(tr("Mean difficulty", "متوسط الصعوبة"), f"{out['difficulty'].mean():.3f}")
    m[1].metric(tr("Mean discrimination", "متوسط التمييز"), f"{out['discrimination (D)'].mean():.3f}")
    m[2].metric(tr("Keep", "مقبولة"), int((out["decision"] == "keep").sum()))
    m[3].metric(tr("Revise", "للتعديل"), int((out["decision"] == "revise").sum()))
    m[4].metric(tr("Drop", "للحذف"), int(out["decision"].str.startswith("drop").sum()))
    show = [c for c in ["Item", "n", "mean", "sd", "difficulty", "difficulty corrected for guessing",
                        "difficulty (upper)", "difficulty (lower)", "discrimination (D)", "r (point-biserial)",
                        "r (biserial)", "difficulty verdict", "discrimination verdict", "decision"] if c in out]
    _table(out[show])
    fig = go.Figure(go.Scatter(x=out["difficulty"], y=out["discrimination (D)"], mode="markers+text",
                               text=out["Item"].astype(str), textposition="top center",
                               marker=dict(size=11, color=out["r (point-biserial)"], colorscale="Viridis",
                                           showscale=True, colorbar=dict(title=tr("r", "r")))))
    fig.add_hline(y=0.30, line_dash="dash", line_color="#b00", annotation_text="D = 0.30")
    fig.add_vrect(x0=0.20, x1=0.90, fillcolor="#2e7d32", opacity=0.07, line_width=0,
                  annotation_text=tr("usable difficulty", "مدى الصعوبة المفيد"), annotation_position="top left")
    ch.style_academic(fig, tr("Difficulty against discrimination", "الصعوبة في مقابل التمييز"),
                      x_title=tr("Difficulty", "معامل الصعوبة"), y_title=tr("Discrimination (D)", "معامل التمييز D"),
                      legend="none", rtl=is_ar())
    _chart(fig, "ia_scatter", "difficulty_discrimination")
    _bar(out.sort_values("difficulty"), "Item", "difficulty", tr("Item difficulty", "معامل صعوبة الفقرة"),
         "difficulty", "ia_b1", hline=0.50, hlabel="0.50")
    _bar(out.sort_values("discrimination (D)"), "Item", "discrimination (D)",
         tr("Item discrimination", "معامل تمييز الفقرة"), "discrimination", "ia_b2", colour=1, hline=0.30, hlabel="0.30")
    if key:
        with st.expander(tr("Distractor analysis", "تحليل البدائل المشتِّتة"), expanded=True):
            da = itm.distractor_analysis(df, key, pct)
            _table(da)
            dead = da.loc[da["verdict"] == "dead distractor"]
            if len(dead):
                st.warning(tr(f"{len(dead)} distractors were chosen by fewer than 2% of the examinees and should be "
                              "rewritten.", f"{len(dead)} بديلاً مشتِّتاً اختاره أقل من 2% من الممتحَنين، فتحتاج إلى "
                                            "إعادة صياغة."))
            att = da.loc[da["verdict"] == "attracts the strong group"]
            if len(att):
                st.warning(tr(f"{len(att)} distractors attracted the stronger group more than the weaker one — check "
                              "the key and the wording.",
                              f"{len(att)} بديلاً مشتِّتاً جذب الفئة العليا أكثر من الدنيا — راجع المفتاح والصياغة."))
            csv_download(da, "aetheris_distractors.csv", key="ia_csv")
    sv = scored.to_numpy(float)
    if set(np.unique(sv[~np.isnan(sv)])) <= {0.0, 1.0}:
        with st.expander(tr("Reliability of the test", "ثبات الاختبار")):
            kr = ps.kr20_21(scored)
            k1, k2, k3 = st.columns(3)
            k1.metric("KR-20", f"{kr['KR-20']:.3f}")
            k2.metric("KR-21", f"{kr['KR-21']:.3f}")
            k3.metric(tr("SEM", "الخطأ المعياري للقياس"), f"{kr['sem']:.2f}")
    txt = pyr.interpret_items(out, _lang())
    insight(txt)
    meth, refs = _methodology("items", k=out.attrs["items"], n=out.attrs["n"], binary=out.attrs["binary"],
                              options=int(opt_n) or None, pct=pct)
    _exports({tr("Item analysis", "تحليل الفقرات"): out}, "aetheris_item_analysis", "ia", meth, refs, txt,
             tr("Item analysis", "تحليل الفقرات"))
    _code(pyr.code("items", items=list(cols)), "ia_code")


# ---------------------------------------------------------- IRT
def _irt(guided):
    df = _data_or_demo([("achievement_test_demo", "Achievement test (demo)", "psy_r1",
                         tr("✏️ Achievement test (30 items, 0/1)", "✏️ اختبار تحصيلي (30 فقرة، 0/1)")),
                        ("mcq_responses_demo", "Multiple-choice responses (demo)", "psy_r2",
                         tr("🔤 Multiple-choice answers", "🔤 إجابات اختيار من متعدد"))])
    cand = _binary_cols(df)
    if len(cand) < 3:
        _need("Item response theory here needs at least three items scored 0 or 1. Score the multiple-choice answers "
              "on the item-analysis page first.",
              "تحتاج نظرية الاستجابة للفقرة هنا إلى ثلاث فقرات على الأقل مصحَّحة صفراً أو واحداً. صحِّح إجابات "
              "الاختيار من متعدد في صفحة تحليل الفقرات أولاً.")
    c1, c2, c3 = st.columns(3)
    cols = c1.multiselect(tr("Items", "الفقرات"), cand, default=cand[:20], key="rt_items")
    model = c2.selectbox(tr("Model", "الأنموذج"), ["1PL", "2PL", "3PL"], index=1, key="rt_model",
                         format_func=lambda m: {"1PL": tr("1PL — Rasch (one common discrimination)",
                                                          "أحادي المَعلَم — راش (تمييز واحد مشترك)"),
                                                "2PL": tr("2PL — difficulty and discrimination",
                                                          "ثنائي المَعلَم — الصعوبة والتمييز"),
                                                "3PL": tr("3PL — with a guessing parameter",
                                                          "ثلاثي المَعلَم — مع معلَم التخمين")}[m])
    nq = c3.select_slider(tr("Quadrature points", "عقد التكامل"), [21, 31, 41, 61], value=41, key="rt_nq",
                          help=tr("21 reproduces the R package ltm exactly; more points integrate the likelihood "
                                  "more accurately.",
                                  "عدد 21 يطابق حزمة ltm في R تماماً؛ وزيادة العقد تجعل تكامل دالة الإمكان أدقّ."))
    if len(cols) < 3:
        _need("Select at least three items.", "اختر ثلاث فقرات على الأقل.")
    if not st.button(tr("▶️ Fit the model", "▶️ قدِّر الأنموذج"), key="rt_run", width="stretch",
                     type="primary"):
        st.caption(tr("Estimation runs an EM algorithm over the quadrature, so it is started by the button.",
                      "يستخدم التقدير خوارزمية التوقع والتعظيم على عقد التكامل، فيُبدأ بالزر."))
        st.stop()
    with st.spinner(tr("Estimating…", "جارٍ التقدير…")):
        f = _fit_irt(df[cols], model, int(nq))
    if f["dropped"]:
        st.warning(tr(f"Dropped because every examinee answered them the same way: {', '.join(map(str, f['dropped']))}.",
                      f"حُذفت لأن جميع الممتحَنين أجابوا عنها إجابة واحدة: {'، '.join(map(str, f['dropped']))}."))
    m = st.columns(5)
    m[0].metric(tr("Items · n", "الفقرات · ن"), f"{f['k']} · {f['n']}")
    m[1].metric(tr("Log-likelihood", "لوغاريتم الإمكان"), f"{f['logLik']:.1f}")
    m[2].metric("AIC", f"{f['AIC']:.1f}")
    m[3].metric("BIC", f"{f['BIC']:.1f}")
    m[4].metric(tr("Person separation", "فصل الأفراد"), f"{f['separation']:.2f}")
    items = f["items"]
    _table(items)
    mis = items.loc[(items["infit MSQ"] > 1.3) | (items["infit MSQ"] < 0.7), "Item"].tolist()
    if mis:
        st.warning(tr(f"Items whose infit mean square falls outside 0.7–1.3: {', '.join(map(str, mis))}.",
                      f"فقرات متوسط مربعاتها الداخلي خارج المدى 0.7–1.3: {'، '.join(map(str, mis))}."))

    curves = itm.icc_curves(items)
    fig = go.Figure()
    for i, c in enumerate(items["Item"].astype(str)):
        fig.add_trace(go.Scatter(x=curves["theta"], y=curves[c], mode="lines", name=str(c),
                                 line=dict(width=1.8, color=PAL[i % len(PAL)])))
    ch.style_academic(fig, tr("Item characteristic curves", "منحنيات خصائص الفقرات"),
                      x_title=tr("Ability (θ)", "القدرة (θ)"), y_title=tr("P(correct)", "احتمال الإجابة الصحيحة"),
                      legend="right", rtl=is_ar())
    _chart(fig, "rt_icc", "item_characteristic_curves")

    info = itm.information_curve(items)
    from plotly.subplots import make_subplots
    fig2 = make_subplots(specs=[[{"secondary_y": True}]])
    fig2.add_trace(go.Scatter(x=info["theta"], y=info["test information"], mode="lines",
                              name=tr("Test information", "معلومات الاختبار"), line=dict(color=PAL[0], width=3)),
                   secondary_y=False)
    fig2.add_trace(go.Scatter(x=info["theta"], y=info["SE"], mode="lines", name=tr("Standard error", "الخطأ المعياري"),
                              line=dict(color="#b00", width=2, dash="dash")), secondary_y=True)
    fig2.update_yaxes(title_text=tr("Standard error", "الخطأ المعياري"), secondary_y=True)
    ch.style_academic(fig2, tr("Test information and the standard error of measurement",
                               "دالة معلومات الاختبار والخطأ المعياري للقياس"),
                      x_title=tr("Ability (θ)", "القدرة (θ)"), y_title=tr("Information", "المعلومات"), rtl=is_ar())
    _chart(fig2, "rt_info", "test_information")
    peak = float(info.loc[info["test information"].idxmax(), "theta"])
    st.caption(tr(f"The test is most informative at θ = {peak:.2f}, where the standard error of measurement is "
                  f"{float(info['SE'].min()):.3f}.",
                  f"يبلغ الاختبار أقصى معلوماته عند θ = {peak:.2f}، وعندها يكون الخطأ المعياري للقياس "
                  f"{float(info['SE'].min()):.3f}."))

    with st.expander(tr("Person-item map and the ability estimates", "خريطة الأفراد والفقرات وتقديرات القدرة")):
        th = f["theta"]
        fig3 = go.Figure()
        fig3.add_trace(go.Histogram(x=th, nbinsx=30, marker_color=PAL[0], opacity=0.75,
                                    name=tr("Examinees", "الممتحَنون")))
        for b in items["b (difficulty)"]:
            fig3.add_vline(x=float(b), line_color="#b00", line_width=1, opacity=0.6)
        ch.style_academic(fig3, tr("Distribution of ability with the item difficulties (red)",
                                   "توزيع القدرة مع معالم صعوبة الفقرات (بالأحمر)"),
                          x_title=tr("Ability (θ)", "القدرة (θ)"), y_title=tr("Examinees", "عدد الممتحَنين"),
                          legend="none", rtl=is_ar())
        _chart(fig3, "rt_wright", "person_item_map")
        est = pd.DataFrame({tr("Case", "الحالة"): np.arange(1, len(th) + 1), "theta": th.to_numpy(),
                            "SE": f["theta_se"].to_numpy(), "theta_ml": f["theta_ml"].to_numpy(),
                            tr("Raw score", "الدرجة الخام"): df[cols].dropna().sum(axis=1).to_numpy()})
        tu._AR_COLS["theta_ml"] = "القدرة (الإمكان الأعظم)"
        _table(est.head(50))
        csv_download(est, "aetheris_irt_abilities.csv", key="rt_csv")
    txt = pyr.interpret_irt(f, _lang())
    insight(txt)
    meth, refs = _methodology("irt", model=model, k=f["k"], n=f["n"], n_quad=int(nq))
    _exports({tr("Items", "الفقرات"): items, tr("Information", "المعلومات"): info.round(4)},
             "aetheris_irt", "rt", meth, refs, txt,
             tr(f"Item response theory ({model})", f"نظرية الاستجابة للفقرة ({model})"))
    _code(pyr.code("irt", items=cols, model=model), "rt_code")


@st.cache_data(show_spinner=False)
def _fit_irt(d: pd.DataFrame, model: str, nq: int):
    return itm.irt_fit(d, model=model, n_quad=nq)


# ---------------------------------------------------------- norms
def _norms(guided):
    df = _data_or_demo([("achievement_test_demo", "Achievement test (demo)", "psy_n1",
                         tr("✏️ Achievement test (30 items)", "✏️ اختبار تحصيلي (30 فقرة)")),
                        ("attitude_scale_demo", "Attitude scale (demo)", "psy_n2",
                         tr("📋 Attitude scale (30 items)", "📋 مقياس اتجاهات (30 فقرة)"))])
    cand = _num_any(df)
    mode = st.radio(tr("The score to norm", "الدرجة المراد تقنينها"), ["sum", "column"], horizontal=True, key="nm_mode",
                    format_func=lambda m: tr("the total of the items", "مجموع الفقرات") if m == "sum"
                    else tr("an existing column", "عمود جاهز"))
    if mode == "sum":
        groups = _prefix_groups(_likert_cols(df) or cand)
        default = max(groups.values(), key=len) if groups else cand
        cols = st.multiselect(tr("Items", "الفقرات"), cand, default=default, key="nm_items")
        if not cols:
            _need("Select the items.", "اختر الفقرات.")
        score = df[cols].apply(pd.to_numeric, errors="coerce").dropna().sum(axis=1)
        name = tr("Total score", "الدرجة الكلية")
    else:
        col = st.selectbox(tr("Column", "العمود"), cand, key="nm_col")
        score = pd.to_numeric(df[col], errors="coerce").dropna()
        name = str(col)
        cols = [col]
    group = st.selectbox(tr("Separate norms by (optional)", "معايير منفصلة حسب (اختياري)"),
                         ["—"] + [c for c in df.columns if 2 <= df[c].nunique() <= 12 and c not in cols], key="nm_grp")
    m = st.columns(5)
    m[0].metric(tr("n", "ن"), len(score))
    m[1].metric(tr("Mean", "المتوسط"), f"{score.mean():.2f}")
    m[2].metric(tr("SD", "الانحراف المعياري"), f"{score.std(ddof=1):.2f}")
    m[3].metric(tr("Skewness", "الالتواء"), f"{score.skew():.3f}")
    m[4].metric(tr("Kurtosis", "التفلطح"), f"{score.kurtosis():.3f}")
    from scipy import stats as sps
    if 8 <= len(score) <= 5000:
        W, pW = sps.shapiro(score)
        st.caption(tr(f"Shapiro-Wilk W = {W:.4f}, p = {_fp(pW)}. "
                      + ("The distribution does not depart significantly from normality, so the linear z and T scores "
                         "can be used directly." if pW > 0.05 else
                         "The distribution departs from normality, so the normalized (area) transformation is the "
                         "safer basis for the derived scores."),
                      f"اختبار شابيرو-ويلك W = {W:.4f}، وp = {_fp(pW)}. "
                      + ("ولا يختلف التوزيع اختلافاً دالًّا عن الاعتدالية، فيمكن استخدام الدرجات الزائية والتائية "
                         "الخطية مباشرة." if pW > 0.05 else
                         "ويختلف التوزيع عن الاعتدالية، فالتحويل المعدَّل اعتدالياً أسلم أساساً للدرجات المشتقة.")))
    st.markdown("##### " + tr("Conversion table", "جدول التحويل"))
    t = itm.norm_table(score)
    _table(t, height=400)
    csv_download(t, "aetheris_norms.csv", key="nm_csv")
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=score, nbinsx=min(30, int(score.nunique())), marker_color=PAL[0],
                               opacity=0.8, name=tr("Observed", "الملاحظ")))
    xs = np.linspace(score.min(), score.max(), 120)
    pdf = sps.norm.pdf(xs, score.mean(), score.std(ddof=1)) * len(score) * (score.max() - score.min()) / min(30, max(int(score.nunique()), 1))
    fig.add_trace(go.Scatter(x=xs, y=pdf, mode="lines", line=dict(color="#b00", width=2),
                             name=tr("Normal curve", "المنحنى الاعتدالي")))
    ch.style_academic(fig, tr(f"Distribution of {name}", f"توزيع {name}"), x_title=name,
                      y_title=tr("Frequency", "التكرار"), rtl=is_ar())
    _chart(fig, "nm_hist", "score_distribution")
    fig2 = go.Figure(go.Scatter(x=t["raw"], y=t["percentile rank"], mode="lines+markers",
                                line=dict(color=PAL[1 % len(PAL)], width=2.5), marker=dict(size=6)))
    ch.style_academic(fig2, tr("Percentile curve", "منحنى الرتب المئينية"), x_title=name,
                      y_title=tr("Percentile rank", "الرتبة المئينية"), legend="none", rtl=is_ar())
    _chart(fig2, "nm_pct", "percentile_curve")
    st.markdown("##### " + tr("Performance levels and cut scores", "مستويات الأداء ودرجات القطع"))
    c1, c2 = st.columns(2)
    method = c1.radio(tr("Cut scores by", "تحديد درجات القطع بـ"), ["sd", "percentile"], horizontal=True, key="nm_cut",
                      format_func=lambda m: tr("standard deviations from the mean", "الانحرافات المعيارية عن المتوسط")
                      if m == "sd" else tr("percentiles", "المئينات"))
    nlev = c2.select_slider(tr("Number of levels", "عدد المستويات"), [3, 5], value=5, key="nm_lev")
    labels = ([tr("low", "منخفض"), tr("average", "متوسط"), tr("high", "مرتفع")] if nlev == 3 else
              [tr("very low", "منخفض جداً"), tr("low", "منخفض"), tr("average", "متوسط"),
               tr("high", "مرتفع"), tr("very high", "مرتفع جداً")])
    cuts = ([-0.5, 0.5] if nlev == 3 else [-1.5, -0.5, 0.5, 1.5]) if method == "sd" else \
           ([33.3, 66.7] if nlev == 3 else [10, 25, 75, 90])
    cs = itm.cut_scores(score, labels, cuts, method)
    _table(cs)
    if group != "—":
        st.markdown("##### " + tr("Norms by group", "المعايير حسب المجموعة"))
        g = df.loc[score.index, group]
        rows = []
        for lev, idx in g.groupby(g).groups.items():
            s = score.loc[list(idx)]
            if len(s) >= 5:
                rows.append({tr("Group", "المجموعة"): str(lev), "n": len(s), "mean": float(s.mean()),
                             "sd": float(s.std(ddof=1)),
                             tr("P25", "المئين 25"): float(np.percentile(s, 25)),
                             tr("P50", "المئين 50"): float(np.percentile(s, 50)),
                             tr("P75", "المئين 75"): float(np.percentile(s, 75))})
        if rows:
            _table(pd.DataFrame(rows))
            st.caption(tr("Separate norms are reported for groups of at least five cases; a group whose mean differs "
                          "markedly from the others needs its own table rather than the pooled one.",
                          "تُثبت معايير منفصلة للمجموعات التي بلغ عددها خمس حالات على الأقل؛ والمجموعة التي يختلف "
                          "متوسطها اختلافاً واضحاً عن غيرها تحتاج جدولاً خاصاً بها لا الجدول المجمَّع."))
    nrm = itm.norms(score)
    _insight(tr(f"The standardisation sample of {len(score)} cases has a mean of {score.mean():.2f} and a standard "
               f"deviation of {score.std(ddof=1):.2f}. A raw score of {t['raw'].iloc[len(t) // 2]:.0f} corresponds to "
               f"a T score of {t['T'].iloc[len(t) // 2]:.1f} and a percentile rank of "
               f"{t['percentile rank'].iloc[len(t) // 2]:.1f}. The cut scores divide the sample into "
               f"{len(cs)} levels holding {', '.join(f'{v:.1f}%' for v in cs['%'])} of the cases respectively.",
               f"بلغ متوسط عيّنة التقنين المكوَّنة من {len(score)} حالة {score.mean():.2f} وانحرافها المعياري "
               f"{score.std(ddof=1):.2f}. وتقابل الدرجة الخام {t['raw'].iloc[len(t) // 2]:.0f} درجةً تائية "
               f"{t['T'].iloc[len(t) // 2]:.1f} ورتبةً مئينية {t['percentile rank'].iloc[len(t) // 2]:.1f}. "
               f"وتقسم درجات القطع العيّنة إلى {len(cs)} مستويات تضم "
               f"{'، '.join(f'{v:.1f}%' for v in cs['%'])} من الحالات على التوالي."))
    meth, refs = _methodology("norms", n=len(score))
    _exports({tr("Norm table", "جدول المعايير"): t, tr("Cut scores", "درجات القطع"): cs,
              tr("Cases", "الحالات"): nrm.reset_index(drop=True).head(200)}, "aetheris_norms", "nm", meth, refs,
             _LAST[0], tr("Norms and cut scores", "المعايير ودرجات القطع"))
    _code(pyr.code("norms", items=list(cols)), "nm_code")


# ==========================================================================  v1.16.1 factor analysis
def _factor(guided):
    df = _data_or_demo([("factor_structure_demo", "Questionnaire structure (demo)", "psy_f1",
                         tr("🧩 18 items, 3 factors", "🧩 18 فقرة، 3 عوامل")),
                        ("attitude_scale_demo", "Attitude scale (demo)", "psy_f2",
                         tr("📋 Attitude scale (30 items)", "📋 مقياس اتجاهات (30 فقرة)")),
                        ("segmentation_demo", "Farm segmentation (demo)", "psy_f3",
                         tr("🚜 Farm variables (6 numeric)", "🚜 متغيّرات حيازات (6 رقمية)"))])
    step = st.selectbox(tr("Step", "الخطوة"), ["check", "pca", "efa", "cfa"],
                        format_func=lambda k: {"check": tr("1 · Is the data factorable, and how many factors?",
                                                           "١ · هل البيانات قابلة للتحليل العاملي، وكم عدد العوامل؟"),
                                               "pca": tr("2a · Principal components", "٢أ · المكونات الرئيسية"),
                                               "efa": tr("2b · Exploratory factor analysis",
                                                         "٢ب · التحليل العاملي الاستكشافي"),
                                               "cfa": tr("3 · Confirmatory factor analysis",
                                                         "٣ · التحليل العاملي التوكيدي")}[k], key="fa_step")
    cand = _likert_cols(df, 15) or _num_any(df)
    groups = _prefix_groups(cand)
    default = [c for v in groups.values() for c in v] if groups else cand
    cols = st.multiselect(tr("Variables", "المتغيّرات"), cand, default=default[:40], key="fa_cols")
    if len(cols) < 3:
        _need("Factor analysis needs at least three variables.", "يحتاج التحليل العاملي إلى ثلاثة متغيّرات على الأقل.")
    if step == "check":
        _fa_check(df, cols, guided)
    elif step in ("pca", "efa"):
        _fa_extract(df, cols, guided, step)
    else:
        _fa_confirm(df, cols, guided, groups)


def _fa_check(df, cols, guided):
    k = fct.kmo(df, cols)
    b = fct.bartlett_sphericity(df, cols)
    m = st.columns(4)
    m[0].metric(tr("KMO", "مؤشر كايزر-ماير-أولكِن"), f"{k['KMO']:.3f}", help=tr(k["adequacy"], ""))
    m[1].metric(tr("Bartlett χ²", "مربع كاي لبارتلت"), f"{b['chi2']:.1f}", help=f"df = {int(b['df'])}")
    m[2].metric(tr("p-value", "القيمة الاحتمالية"), _fp(b["p"]))
    m[3].metric(tr("Cases", "عدد الحالات"), k["n"])
    ok_kmo, ok_b = k["KMO"] >= 0.60, b["p"] < 0.05
    if ok_kmo and ok_b:
        st.success(tr(f"The data are factorable: the sampling adequacy is {tr(k['adequacy'], '')} ("
                      f"{k['KMO']:.3f}) and the correlation matrix differs from an identity matrix.",
                      f"البيانات قابلة للتحليل العاملي: ملاءمة العيّنة {tu._AR_VALS.get(k['adequacy'], k['adequacy'])} "
                      f"({k['KMO']:.3f})، ومصفوفة الارتباطات تختلف عن مصفوفة الوحدة."))
    else:
        st.warning(tr("The data are not well suited to factoring: "
                      + ("the Kaiser-Meyer-Olkin measure is below 0.60. " if not ok_kmo else "")
                      + ("Bartlett's test is not significant, so the correlations may be no stronger than "
                         "chance. " if not ok_b else "")
                      + "Consider dropping the items with the lowest individual measures, or collecting more cases.",
                      "البيانات غير ملائمة للتحليل العاملي: "
                      + ("مؤشر كايزر-ماير-أولكِن أقل من 0.60. " if not ok_kmo else "")
                      + ("واختبار بارتلت غير دالّ، فقد لا تزيد الارتباطات على ما تحدثه المصادفة. " if not ok_b else "")
                      + "ويمكن حذف الفقرات الأدنى في مؤشرها الفردي أو زيادة عدد الحالات."))
    st.markdown("##### " + tr("Sampling adequacy item by item", "ملاءمة العيّنة فقرةً فقرة"))
    _table(k["items"])
    low = k["items"].loc[k["items"]["KMO"] < 0.50, "Variable"].tolist()
    if low:
        st.warning(tr(f"Below 0.50, so candidates for removal: {', '.join(map(str, low))}.",
                      f"أقل من 0.50، فهي مرشَّحة للحذف: {'، '.join(map(str, low))}."))
    _bar(k["items"], "Variable", "KMO", tr("Sampling adequacy of each variable", "ملاءمة العيّنة لكل متغيّر"),
         "kmo_items", "fa_kmo", hline=0.50, hlabel="0.50")

    st.markdown("##### " + tr("How many factors?", "كم عدد العوامل؟"))
    n_iter = st.slider(tr("Parallel-analysis replications", "عدد تكرارات التحليل الموازي"), 50, 1000, 200,
                       step=50, key="fa_iter")
    hm = _how_many(df[cols], int(n_iter))
    _table(hm)
    st.caption(tr(f"Most of the rules point to {hm.attrs['modal']} factors. Parallel analysis and the minimum "
                  "average partial are the most accurate of these rules; the eigenvalue-greater-than-one rule "
                  "is known to overestimate, and the scree plot is read by eye.",
                  f"تتفق أغلب المحكّات على {hm.attrs['modal']} عوامل. والتحليل الموازي ومحك أدنى متوسط للارتباط "
                  "الجزئي أدقّ هذه المحكّات؛ أما محك الجذر الكامن الأكبر من واحد فمعروف بمبالغته، ومنحنى الحدّ "
                  "الفاصل يُقرأ بالعين."))
    pa = hm.attrs["parallel"]["table"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=pa["Component"], y=pa["eigenvalue (PC)"], mode="lines+markers",
                             name=tr("Observed (components)", "الملاحظ (مكوّنات)"),
                             line=dict(color=PAL[0], width=3)))
    fig.add_trace(go.Scatter(x=pa["Component"], y=pa["eigenvalue (FA)"], mode="lines+markers",
                             name=tr("Observed (factors)", "الملاحظ (عوامل)"),
                             line=dict(color=PAL[1 % len(PAL)], width=2, dash="dot")))
    for c, lab, colour in (("simulated PC (q95)", tr("Random data (95th percentile)", "بيانات عشوائية (المئين 95)"), "#b00"),
                           ("resampled PC (q95)", tr("Resampled data (95th percentile)", "بيانات معاد معاينتها (المئين 95)"), "#777")):
        if c in pa:
            fig.add_trace(go.Scatter(x=pa["Component"], y=pa[c], mode="lines", name=lab,
                                     line=dict(color=colour, width=2, dash="dash")))
    fig.add_hline(y=1.0, line_dash="dot", line_color="#999", annotation_text=tr("eigenvalue = 1", "جذر كامن = 1"))
    ch.style_academic(fig, tr("Scree plot with parallel analysis", "منحنى الحدّ الفاصل مع التحليل الموازي"),
                      x_title=tr("Component", "المكوّن"), y_title=tr("Eigenvalue", "الجذر الكامن"), rtl=is_ar())
    _chart(fig, "fa_scree", "scree_parallel")
    with st.expander(tr("Eigenvalues and Velicer's minimum average partial", "الجذور الكامنة ومحك فيليسر")):
        _table(pa)
        _table(hm.attrs["map"]["table"])
    bp = "< 0.001" if b["p"] < 0.001 else f"= {b['p']:.3f}"
    txt = tr(f"The Kaiser-Meyer-Olkin measure is {k['KMO']:.3f} ({k['adequacy']}) and Bartlett's test of "
             f"sphericity gives χ²({int(b['df'])}) = {b['chi2']:.1f}, p {bp}"
             f", so the {len(cols)} variables share enough variance to be factored. The rules for the number of "
             f"factors mostly point to {hm.attrs['modal']}: parallel analysis gives "
             f"{hm.attrs['parallel']['n_factors']} factors and {hm.attrs['parallel']['n_components']} components, "
             f"the minimum average partial {hm.attrs['map']['n_factors']}, and the eigenvalue rule "
             f"{hm.attrs['scree']['kaiser']}.",
             f"بلغ مؤشر كايزر-ماير-أولكِن {k['KMO']:.3f} "
             f"({tu._AR_VALS.get(k['adequacy'], k['adequacy'])})، واختبار بارتلت للكُرَوية "
             f"مربع كاي({int(b['df'])}) = {b['chi2']:.1f}، وp {bp}"
             f"، فالمتغيّرات الـ{len(cols)} تتقاسم تبايناً يكفي للتحليل العاملي. وتتفق أغلب محكّات عدد العوامل "
             f"على {hm.attrs['modal']}: فالتحليل الموازي يعطي {hm.attrs['parallel']['n_factors']} عوامل و"
             f"{hm.attrs['parallel']['n_components']} مكوّنات، ومحك أدنى متوسط للارتباط الجزئي "
             f"{hm.attrs['map']['n_factors']}، ومحك الجذر الكامن {hm.attrs['scree']['kaiser']}.")
    _insight(txt)
    meth, refs = _methodology2("efa", n=k["n"], p=len(cols), k=hm.attrs["modal"], kmo_v=k["KMO"],
                               bart_p=b["p"], variance=0.0, method="minimum residual", rotation="oblimin")
    _exports({tr("Sampling adequacy", "ملاءمة العيّنة"): k["items"],
              tr("Eigenvalues", "الجذور الكامنة"): pa, tr("How many factors", "عدد العوامل"): hm},
             "aetheris_factorability", "fac", meth, refs, txt,
             tr("Factorability and the number of factors", "قابلية التحليل العاملي وعدد العوامل"))
    _code(far.code("efa", items=cols, k=hm.attrs["modal"]), "fa_code")


@st.cache_data(show_spinner=False)
def _how_many(d: pd.DataFrame, n_iter: int):
    return fct.how_many_factors(d, n_iter=n_iter)


def _methodology2(kind, **kw):
    """The same expander as the reliability pages, but drawing on the v1.16.1 reference list."""
    text, refs = far.methodology(kind, _lang(), **kw)
    with st.expander(tr("📝 Methodology paragraph & references", "📝 فقرة المنهجية والمراجع")):
        st.text_area("m", text, height=200, key=f"fa_meth_{kind}", label_visibility="collapsed")
        st.markdown("**" + tr("References", "المراجع") + "**")
        for r in refs:
            st.markdown(f"- {r}")
    return text, refs


def _fa_extract(df, cols, guided, kind):
    c1, c2, c3, c4 = st.columns(4)
    k = int(c1.number_input(tr("Number of factors", "عدد العوامل"), 1, max(len(cols) - 1, 1),
                            min(3, max(len(cols) - 1, 1)), key="fa_k"))
    if kind == "efa":
        method = c2.selectbox(tr("Extraction", "الاستخلاص"), ["minres", "ml", "pa"], key="fa_fm",
                              format_func=lambda m: {"minres": tr("Minimum residuals", "أدنى البواقي"),
                                                     "ml": tr("Maximum likelihood", "الإمكان الأعظم"),
                                                     "pa": tr("Principal axis", "المحاور الرئيسية")}[m])
        rots = ["oblimin", "promax", "varimax", "quartimax", "geomin", "bentler", "equamax", "none"]
    else:
        method = "pca"
        rots = ["varimax", "promax", "oblimin", "quartimax", "equamax", "none"]
    rotation = c3.selectbox(tr("Rotation", "التدوير"), rots, key="fa_rot")
    cutoff = c4.slider(tr("Hide loadings below", "إخفاء التشبّعات دون"), 0.0, 0.6, 0.30, 0.05, key="fa_cut")
    try:
        f = _fit_factor(df[cols], k, kind, method, rotation)
    except ValueError as ex:
        _need(str(ex), str(ex))
        return
    var = float(f.variance.loc["Cumulative Var"].iloc[-1])
    m = st.columns(5)
    m[0].metric(tr("Factors", "العوامل"), f.n_factors)
    m[1].metric(tr("Variance explained", "التباين المفسَّر"), f"{100 * var:.1f}%")
    m[2].metric(tr("Mean communality", "متوسط الاشتراك"), f"{f.communality.mean():.3f}")
    m[3].metric("RMSR", f"{f.fit['rms']:.4f}")
    if np.isfinite(f.fit.get("TLI", np.nan)):
        m[4].metric("TLI", f"{f.fit['TLI']:.3f}", help=f"RMSEA = {f.fit.get('RMSEA', float('nan')):.3f}")
    else:
        m[4].metric(tr("Cases", "الحالات"), f.n)
    st.markdown("##### " + tr("Rotated loading matrix", "مصفوفة التشبّعات المدوَّرة"))
    lt = fct.loading_table(f, cutoff)
    _table(lt, height=min(60 + 32 * len(lt), 620))
    st.caption(tr(f"Loadings below {cutoff:.2f} are blank; the items are grouped by the factor they load on "
                  "most. 'Complexity' is how many factors an item effectively belongs to — one is ideal.",
                  f"حُجبت التشبّعات دون {cutoff:.2f}، ورُتِّبت الفقرات حسب العامل الذي تتشبّع به أكثر. "
                  "و«التعقيد» هو عدد العوامل التي تنتمي إليها الفقرة فعلياً، والمثالي أن يكون واحداً."))
    _table(f.variance.reset_index().rename(columns={"index": tr("Statistic", "الإحصاءة")}))
    cross = fct.cross_loadings(f, cutoff)
    if len(cross):
        st.warning(tr(f"{len(cross)} items load on more than one factor or on none.",
                      f"{len(cross)} فقرة تتشبّع بأكثر من عامل أو لا تتشبّع بأيٍّ منها."))
        _table(cross)
    fig = go.Figure(go.Heatmap(z=f.loadings.to_numpy(float), x=list(f.loadings.columns),
                               y=[str(i) for i in f.loadings.index], colorscale="RdBu", zmid=0, zmin=-1, zmax=1,
                               text=np.round(f.loadings.to_numpy(float), 2), texttemplate="%{text}",
                               colorbar=dict(title=tr("loading", "التشبّع"))))
    fig.update_layout(height=max(320, 26 * len(f.loadings)))
    ch.style_academic(fig, tr("Loading matrix", "مصفوفة التشبّعات"), legend="none", rtl=is_ar())
    _chart(fig, "fa_heat", "loading_matrix")
    if f.n_factors >= 2:
        fig2 = go.Figure(go.Scatter(x=f.loadings.iloc[:, 0], y=f.loadings.iloc[:, 1], mode="markers+text",
                                    text=[str(i) for i in f.loadings.index], textposition="top center",
                                    marker=dict(size=10, color=PAL[0])))
        fig2.add_hline(y=0, line_color="#999", line_width=1)
        fig2.add_vline(x=0, line_color="#999", line_width=1)
        ch.style_academic(fig2, tr("Loading plot of the first two factors", "مخطط تشبّعات العاملين الأولين"),
                          x_title=str(f.loadings.columns[0]), y_title=str(f.loadings.columns[1]),
                          legend="none", rtl=is_ar())
        _chart(fig2, "fa_load2", "loading_plot")
    if f.phi is not None:
        st.markdown("##### " + tr("Factor correlations", "ارتباطات العوامل"))
        _table(f.phi.reset_index().rename(columns={"index": tr("Factor", "العامل")}))
    with st.expander(tr("Communalities, uniqueness and the residual matrix", "الاشتراكات والتفرّد ومصفوفة البواقي")):
        _table(pd.DataFrame({"Variable": f.communality.index, "communality": f.communality.to_numpy(),
                             "uniqueness": f.uniqueness.to_numpy(), "complexity": f.complexity.to_numpy()}))
        res = f.residual.to_numpy(float)
        off = res[np.tril_indices(len(res), -1)]
        st.caption(tr(f"{int((np.abs(off) > 0.05).sum())} of {len(off)} residual correlations exceed 0.05 in "
                      f"absolute value ({100 * float((np.abs(off) > 0.05).mean()):.1f}%); below about 50% is "
                      "usually taken as adequate.",
                      f"{int((np.abs(off) > 0.05).sum())} من {len(off)} ارتباطاً بقياً يتجاوز 0.05 بالقيمة "
                      f"المطلقة ({100 * float((np.abs(off) > 0.05).mean()):.1f}%)، وما دون 50% يُعدّ مقبولاً عادةً."))
        _table(f.residual.round(3).reset_index().rename(columns={"index": ""}))
    if f.scores is not None:
        with st.expander(tr("Factor scores", "درجات العوامل")):
            _table(f.scores.head(50).round(4).reset_index(drop=True))
            csv_download(f.scores.round(6), "aetheris_factor_scores.csv", key="fa_scores")
    txt = far.interpret_factors(f, cross, _lang(), kind)
    _insight(txt)
    kmo_v = fct.kmo(df, cols)["KMO"]
    bart = fct.bartlett_sphericity(df, cols)["p"]
    phi_max = float(np.abs(f.phi.to_numpy(float)[np.triu_indices(f.n_factors, 1)]).max()) if f.phi is not None else np.nan
    meth, refs = _methodology2(kind, n=f.n, p=len(cols), k=f.n_factors, method=f.method, rotation=rotation,
                               kmo_v=kmo_v, bart_p=bart, variance=var, cutoff=cutoff, phi_max=phi_max,
                               dropped=list(cross["Item"]) if len(cross) else ())
    sheets = {tr("Loadings", "التشبّعات"): lt.reset_index().rename(columns={"index": "Item"}),
              tr("Variance", "التباين"): f.variance.reset_index(),
              tr("Communalities", "الاشتراكات"): pd.DataFrame({"Variable": f.communality.index,
                                                               "communality": f.communality.to_numpy(),
                                                               "uniqueness": f.uniqueness.to_numpy()})}
    if f.phi is not None:
        sheets[tr("Factor correlations", "ارتباطات العوامل")] = f.phi.reset_index()
    _exports(sheets, f"aetheris_{kind}", f"fa_{kind}", meth, refs, txt,
             tr("Principal components", "المكونات الرئيسية") if kind == "pca"
             else tr("Exploratory factor analysis", "التحليل العاملي الاستكشافي"))
    _code(far.code(kind, items=cols, k=f.n_factors, rotation=rotation, method=f.method), f"fa_code_{kind}")


@st.cache_data(show_spinner=False)
def _fit_factor(d: pd.DataFrame, k: int, kind: str, method: str, rotation: str):
    if kind == "pca":
        return fct.pca(d, n_factors=k, rotation=rotation)
    return fct.efa(d, n_factors=k, method=method, rotation=rotation)


def _fa_confirm(df, cols, guided, groups):
    if guided:
        st.info(tr("Write the model the way lavaan writes it: one line per factor, `Factor =~ item1 + item2 + "
                   "item3`. Add `item1 ~~ item2` on its own line to let two residuals correlate.",
                   "اكتب الأنموذج كما تكتبه حزمة lavaan: سطر لكل عامل، `العامل =~ فقرة1 + فقرة2 + فقرة3`. "
                   "وأضف `فقرة1 ~~ فقرة2` في سطر مستقل للسماح بترابط بواقي فقرتين."))
    groups = {k: [c for c in v if c in cols] for k, v in groups.items()}
    groups = {k: v for k, v in groups.items() if len(v) >= 2}
    default = cfa_mod.model_from_dimensions(groups) if groups else \
        f"F1 =~ {' + '.join(map(str, cols[:max(len(cols) // 2, 2)]))}\n" \
        f"F2 =~ {' + '.join(map(str, cols[max(len(cols) // 2, 2):]))}"
    model = st.text_area(tr("Measurement model", "أنموذج القياس"), default, height=140, key="cfa_model")
    c1, c2 = st.columns(2)
    std_lv = c1.checkbox(tr("Fix the factor variances to one (instead of the first loading)",
                            "تثبيت تباينات العوامل عند واحد (بدلاً من أول تشبّع)"), value=False, key="cfa_std")
    show_mi = c2.checkbox(tr("Show modification indices", "عرض مؤشرات التعديل"), value=True, key="cfa_mi")
    if not st.button(tr("▶️ Fit the model", "▶️ قدِّر الأنموذج"), key="cfa_run", width="stretch", type="primary"):
        st.caption(tr("Fitting maximises the likelihood over the covariance structure, so it is started by the "
                      "button.", "يعظّم التقدير دالة الإمكان على بنية التغاير، فيُبدأ بالزر."))
        st.stop()
    try:
        with st.spinner(tr("Estimating…", "جارٍ التقدير…")):
            c = _fit_cfa(df, model, std_lv)
    except ValueError as ex:
        st.error(str(ex))
        st.stop()
    for nt in c.note:
        st.warning(nt)
    m = c.measures
    g = st.columns(6)
    g[0].metric("χ²/df", f"{m['chisq/df']:.2f}", help=f"χ² = {m['chisq']:.2f}, df = {int(m['df'])}")
    g[1].metric("CFI", f"{m['cfi']:.3f}")
    g[2].metric("TLI", f"{m['tli']:.3f}")
    g[3].metric("RMSEA", f"{m['rmsea']:.3f}", help=f"90% CI {m['rmsea.ci.lower']:.3f}–{m['rmsea.ci.upper']:.3f}")
    g[4].metric("SRMR", f"{m['srmr']:.3f}")
    g[5].metric(tr("Cases", "الحالات"), c.n)
    st.markdown("##### " + tr("Fit indices", "مؤشرات المطابقة"))
    _table(c.fit)
    poor = c.fit.loc[c.fit["Verdict"] == "poor", "Index"].tolist()
    if poor:
        st.warning(tr(f"Below the conventional thresholds: {', '.join(poor)}.",
                      f"دون الحدود المتعارف عليها: {'، '.join(poor)}."))
    else:
        st.success(tr("Every index meets its conventional threshold.", "كل المؤشرات تجتاز حدودها المتعارف عليها."))
    st.markdown("##### " + tr("Loadings", "التشبّعات"))
    lo = c.loadings[["lhs", "rhs", "est", "se", "z", "p-value", "std.all"]].rename(
        columns={"lhs": tr("Factor", "العامل"), "rhs": tr("Item", "الفقرة")})
    _table(lo, height=min(60 + 30 * len(lo), 560))
    weak = c.loadings.loc[c.loadings["std.all"].abs() < 0.50, "rhs"].tolist()
    if weak:
        st.warning(tr(f"Standardised loadings below 0.50: {', '.join(map(str, weak))}.",
                      f"تشبّعات معيارية أقل من 0.50: {'، '.join(map(str, weak))}."))
    fig = go.Figure(go.Bar(x=c.loadings["rhs"].astype(str), y=c.loadings["std.all"], marker_color=PAL[0],
                           text=[f"{v:.2f}" for v in c.loadings["std.all"]], textposition="outside",
                           customdata=c.loadings["lhs"], hovertemplate="%{x} → %{customdata}: %{y:.3f}<extra></extra>"))
    fig.add_hline(y=0.50, line_dash="dash", line_color="#b00", annotation_text="0.50")
    fig.add_hline(y=0.70, line_dash="dot", line_color="#2e7d32", annotation_text="0.70")
    ch.style_academic(fig, tr("Standardised loadings", "التشبّعات المعيارية"), legend="none", rtl=is_ar())
    _chart(fig, "cfa_load", "cfa_loadings")
    st.markdown("##### " + tr("Reliability and convergent validity of each factor",
                              "ثبات كل عامل وصدقه التقاربي"))
    _table(c.reliability)
    st.markdown("##### " + tr("Factor correlations", "ارتباطات العوامل"))
    _table(c.factor_corr.reset_index().rename(columns={"index": tr("Factor", "العامل")}))
    fc = c.factor_corr.to_numpy(float)
    if len(fc) > 1:
        sq = np.sqrt(c.reliability.set_index("Factor").loc[list(c.factor_corr.columns), "AVE"].to_numpy())
        bad = [(c.factor_corr.index[i], c.factor_corr.columns[j])
               for i in range(len(fc)) for j in range(i + 1, len(fc)) if abs(fc[i, j]) >= min(sq[i], sq[j])]
        st.caption(tr("Discriminant validity holds when the correlation between two factors is smaller than the "
                      "square root of the average variance extracted of each of them. "
                      + ("✅ It holds for every pair." if not bad else
                         "⚠️ It fails for: " + ", ".join(f"{a}–{b}" for a, b in bad) + "."),
                      "يتحقق الصدق التمييزي إذا كان الارتباط بين عاملين أصغر من الجذر التربيعي لمتوسط التباين "
                      "المستخلَص لكل منهما. "
                      + ("✅ وهو متحقق في كل الأزواج." if not bad else
                         "⚠️ وهو غير متحقق في: " + "، ".join(f"{a}–{b}" for a, b in bad) + ".")))
    with st.expander(tr("Residual covariances and standardised residuals", "تغايرات البواقي والبواقي المعيارية")):
        _table(c.standardized_residuals.round(3).reset_index().rename(columns={"index": ""}))
        sr = c.standardized_residuals.to_numpy(float)
        big = np.abs(sr[np.tril_indices(len(sr), -1)]) > 0.10
        st.caption(tr(f"{int(big.sum())} standardised residuals exceed 0.10; residuals above that often point "
                      "to a pair of items the model treats as independent when their wording overlaps.",
                      f"{int(big.sum())} من البواقي المعيارية تتجاوز 0.10، وما فوق ذلك يشير غالباً إلى زوج من "
                      "الفقرات يعامله الأنموذج كأنهما مستقلتان مع تشابه صياغتهما."))
    if show_mi and len(c.modification):
        with st.expander(tr("Modification indices", "مؤشرات التعديل"), expanded=True):
            mi = c.modification.head(15)
            _table(mi)
            st.caption(tr("A modification index is how much the chi-square would fall if that one parameter "
                          "were freed, and the expected parameter change is the value it would take. Indices "
                          "above about 10 are worth a look — but only a change the theory can justify should be "
                          "made, since respecifying from the data turns a test into a description of the sample.",
                          "مؤشر التعديل هو مقدار انخفاض مربع كاي إذا حُرِّر ذلك المَعلَم وحده، والتغيّر المتوقع "
                          "هو القيمة التي سيأخذها. والمؤشرات التي تفوق 10 تقريباً تستحق النظر — ولا يُجرى إلا "
                          "التعديل الذي تسنده النظرية، لأن إعادة التوصيف من البيانات تحوّل الاختبار إلى وصف "
                          "للعيّنة."))
    if c.scores is not None:
        with st.expander(tr("Factor scores", "درجات العوامل")):
            _table(c.scores.head(50).round(4).reset_index(drop=True))
            csv_download(c.scores.round(6), "aetheris_cfa_scores.csv", key="cfa_scores")
    txt = far.interpret_cfa(c, _lang())
    _insight(txt)
    meth, refs = _methodology2("cfa", n=c.n, p=len(c.loadings["rhs"].unique()),
                               k=len(c.factor_corr), std_lv=std_lv, chisq=m["chisq"], dof=m["df"],
                               cfi=m["cfi"], tli=m["tli"], rmsea=m["rmsea"], srmr=m["srmr"])
    _exports({tr("Fit", "المطابقة"): c.fit, tr("Loadings", "التشبّعات"): lo,
              tr("Reliability", "الثبات"): c.reliability,
              tr("Factor correlations", "ارتباطات العوامل"): c.factor_corr.reset_index(),
              tr("Modification", "التعديل"): c.modification.head(20)},
             "aetheris_cfa", "cfa", meth, refs, txt,
             tr("Confirmatory factor analysis", "التحليل العاملي التوكيدي"))
    _code(far.code("cfa", items=cols, model=model), "cfa_code")


@st.cache_data(show_spinner=False)
def _fit_cfa(d: pd.DataFrame, model: str, std_lv: bool):
    return cfa_mod.cfa(d, model, std_lv=std_lv)


# ==========================================================================  v1.16.1 cluster analysis
def _cluster(guided):
    df = _data_or_demo([("segmentation_demo", "Farm segmentation (demo)", "psy_c1",
                         tr("🚜 Farm segmentation (4 segments)", "🚜 تصنيف حيازات (4 قطاعات)")),
                        ("factor_structure_demo", "Questionnaire (demo)", "psy_c2",
                         tr("🧩 Questionnaire responses", "🧩 استجابات استبانة")),
                        ("attitude_scale_demo", "Attitude scale (demo)", "psy_c3",
                         tr("📋 Attitude scale", "📋 مقياس اتجاهات"))])
    cand = _num_any(df)
    if len(cand) < 2:
        _need("Cluster analysis needs at least two numeric variables.",
              "يحتاج التحليل العنقودي إلى متغيّرين رقميين على الأقل.")
    cols = st.multiselect(tr("Variables to cluster on", "المتغيّرات التي يقوم عليها التصنيف"), cand,
                          default=cand[:8], key="cl_cols")
    if len(cols) < 2:
        _need("Select at least two variables.", "اختر متغيّرين على الأقل.")
    c1, c2, c3, c4 = st.columns(4)
    method = c1.selectbox(tr("Method", "الطريقة"), ["kmeans", "hierarchical", "kmedoids"], key="cl_method",
                          format_func=lambda m: {"kmeans": tr("k-means", "المتوسطات k"),
                                                 "hierarchical": tr("Hierarchical", "هرمي"),
                                                 "kmedoids": tr("k-medoids (PAM)", "الأوساط k (PAM)")}[m])
    k = int(c2.number_input(tr("Number of clusters", "عدد العناقيد"), 2, min(12, len(df) - 1), 3, key="cl_k"))
    link = c3.selectbox(tr("Linkage", "طريقة الربط"),
                        ["ward", "complete", "average", "single", "centroid", "median", "mcquitty"],
                        key="cl_link", disabled=(method != "hierarchical"))
    standardize = c4.checkbox(tr("Standardise the variables", "تقييس المتغيّرات"), value=True, key="cl_std",
                              help=tr("Otherwise a variable measured in large units dominates the distance.",
                                      "وإلا هيمن المتغيّر ذو الوحدات الكبيرة على المسافة."))
    labelled = [c for c in df.columns if 2 <= df[c].nunique() <= 15 and c not in cols]
    known = st.selectbox(tr("Compare the clusters with a known grouping (optional)",
                            "مقارنة العناقيد بتصنيف معروف (اختياري)"), ["—"] + labelled, key="cl_known")

    st.markdown("##### " + tr("How many clusters?", "كم عدد العناقيد؟"))
    hm = _how_many_clusters(df[cols], int(min(10, len(df) - 1)), standardize, method, link)
    _table(hm["table"])
    st.caption(tr("Indices: " + ", ".join(f"{a} → {b}" for a, b in hm["best"].items())
                  + f". Most point to {hm['modal']} clusters.",
                  "المؤشرات: " + "، ".join(f"{a} → {b}" for a, b in hm["best"].items())
                  + f". وتتفق أغلبها على {hm['modal']} عناقيد."))
    t = hm["table"]
    from plotly.subplots import make_subplots
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=t["k"], y=t["within SS"], mode="lines+markers",
                             name=tr("Within SS", "مجموع المربعات"), line=dict(color=PAL[0], width=3)),
                  secondary_y=False)
    fig.add_trace(go.Scatter(x=t["k"], y=t["average silhouette"], mode="lines+markers",
                             name=tr("Average silhouette", "متوسط السيلويت"),
                             line=dict(color="#b00", width=2, dash="dash")), secondary_y=True)
    fig.update_yaxes(title_text=tr("Silhouette", "السيلويت"), secondary_y=True)
    fig.add_vline(x=k, line_dash="dot", line_color="#2e7d32",
                  annotation_text=tr(f"chosen k = {k}", f"العدد المختار = {k}"))
    ch.style_academic(fig, tr("The elbow and the silhouette", "الانكسار ومتوسط السيلويت"),
                      x_title=tr("Number of clusters", "عدد العناقيد"), y_title=tr("Within SS", "مجموع المربعات"),
                      rtl=is_ar())
    _chart(fig, "cl_elbow", "cluster_elbow")

    c = _fit_cluster(df[cols], cols, k, method, link, standardize)
    st.markdown("##### " + tr("The clusters", "العناقيد"))
    m = st.columns(5)
    m[0].metric(tr("Clusters", "العناقيد"), c.k)
    m[1].metric(tr("Average silhouette", "متوسط السيلويت"), f"{c.quality['average silhouette']:.3f}",
                help=tr(clu.silhouette_label(c.quality["average silhouette"]), ""))
    m[2].metric(tr("Between / total SS", "بين العناقيد / الكلي"), f"{100 * c.quality['between / total']:.1f}%")
    m[3].metric("Calinski-Harabasz", f"{c.quality['Calinski-Harabasz']:.1f}")
    m[4].metric(tr("Negative silhouettes", "سيلويت سالب"), c.quality["negative silhouettes"])
    _table(c.sizes)
    st.markdown("##### " + tr("Cluster means in the original units", "متوسطات العناقيد بالوحدات الأصلية"))
    _table(c.centres_raw.reset_index().rename(columns={"index": tr("Cluster", "العنقود")}))
    st.markdown("##### " + tr("What separates the clusters", "ما يفرّق بين العناقيد"))
    _table(c.anova)
    fig2 = go.Figure()
    for i, cl_name in enumerate(c.profile.index):
        fig2.add_trace(go.Scatter(x=list(c.profile.columns), y=c.profile.loc[cl_name], mode="lines+markers",
                                  name=str(cl_name), line=dict(color=PAL[i % len(PAL)], width=2.5)))
    fig2.add_hline(y=0, line_color="#999", line_width=1)
    ch.style_academic(fig2, tr("Cluster profile (standard deviations from the overall mean)",
                               "ملامح العناقيد (انحرافات معيارية عن المتوسط العام)"),
                      x_title="", y_title=tr("z score", "الدرجة الزائية"), rtl=is_ar())
    _chart(fig2, "cl_prof", "cluster_profile")
    sil = c.silhouette.sort_values(["Cluster", "silhouette"], ascending=[True, False]).reset_index(drop=True)
    fig3 = go.Figure()
    for i, cl_name in enumerate(sorted(sil["Cluster"].unique())):
        sub = sil[sil["Cluster"] == cl_name]
        fig3.add_trace(go.Bar(x=list(range(len(sub))), y=sub["silhouette"], name=str(cl_name),
                              marker_color=PAL[i % len(PAL)]))
    fig3.add_hline(y=c.quality["average silhouette"], line_dash="dash", line_color="#b00",
                   annotation_text=tr("average", "المتوسط"))
    ch.style_academic(fig3, tr("Silhouette width of every case", "عرض السيلويت لكل حالة"),
                      x_title=tr("Cases, ordered within each cluster", "الحالات مرتَّبة داخل كل عنقود"),
                      y_title=tr("Silhouette", "السيلويت"), rtl=is_ar())
    fig3.update_layout(barmode="relative", bargap=0)
    _chart(fig3, "cl_sil", "silhouette")
    if len(cols) >= 2:
        pc = fct.pca(df[cols], n_factors=2, rotation="none", scores=True)
        sc = pc.scores.copy()
        sc["cluster"] = c.labels.reindex(sc.index).to_numpy()
        fig4 = go.Figure()
        for i, cl_name in enumerate(sorted(sc["cluster"].dropna().unique())):
            sub = sc[sc["cluster"] == cl_name]
            fig4.add_trace(go.Scatter(x=sub["F1"], y=sub["F2"], mode="markers", name=str(cl_name),
                                      marker=dict(size=9, color=PAL[i % len(PAL)], opacity=0.8)))
        v = pc.variance.loc["Proportion Var"]
        ch.style_academic(fig4, tr("The clusters on the first two principal components",
                                   "العناقيد على أول مكوّنين رئيسيين"),
                          x_title=f"PC1 ({100 * v.iloc[0]:.1f}%)", y_title=f"PC2 ({100 * v.iloc[1]:.1f}%)",
                          rtl=is_ar())
        _chart(fig4, "cl_pca", "cluster_map")
    if method == "hierarchical":
        with st.expander(tr("Dendrogram and the merge table", "شجرة التصنيف وجدول الاندماج"), expanded=True):
            dd = clu.dendrogram_data(c.extra["linkage"], list(df[cols].dropna().index),
                                     truncate=min(30, c.n) if c.n > 40 else None)
            fig5 = go.Figure()
            for xs, ys in zip(dd["icoord"], dd["dcoord"]):
                fig5.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=PAL[0], width=1.4),
                                          showlegend=False, hoverinfo="skip"))
            cuts = np.sort(c.extra["linkage"][:, 2])[::-1]
            if len(cuts) >= k:
                h = float((cuts[k - 2] + cuts[k - 1]) / 2) if k >= 2 else float(cuts[0])
                fig5.add_hline(y=h, line_dash="dash", line_color="#b00",
                               annotation_text=tr(f"cut for {k} clusters", f"القطع عند {k} عناقيد"))
            ch.style_academic(fig5, tr(f"Dendrogram ({link} linkage)", f"شجرة التصنيف (ربط {link})"),
                              x_title="", y_title=tr("Merge height", "ارتفاع الاندماج"), legend="none", rtl=is_ar())
            fig5.update_xaxes(showticklabels=False)
            _chart(fig5, "cl_dend", "dendrogram")
            st.caption(tr(f"The cophenetic correlation is {c.extra['cophenetic']:.3f}: how faithfully the tree "
                          "reproduces the original distances. Above 0.75 is usually taken as a good fit.",
                          f"بلغ معامل الارتباط الكوفينيتي {c.extra['cophenetic']:.3f}، وهو مدى أمانة الشجرة في "
                          "تمثيل المسافات الأصلية. وما فوق 0.75 يُعدّ مطابقة جيدة عادةً."))
            _table(c.extra["merge"].tail(15))
    kn = None
    if known != "—":
        st.markdown("##### " + tr("Against the known grouping", "في مقابل التصنيف المعروف"))
        kn = clu.against_known(c.labels, df.loc[c.labels.index, known])
        _table(kn["table"].reset_index().rename(columns={kn["table"].index.name or "index": tr("Cluster", "العنقود")}))
        kc = st.columns(3)
        kc[0].metric(tr("Adjusted Rand", "راند المعدَّل"), f"{kn['adjusted Rand']:.3f}")
        kc[1].metric(tr("Cramér V", "معامل كرامر"), f"{kn['Cramer V']:.3f}")
        kc[2].metric(tr("χ² p-value", "القيمة الاحتمالية"), _fp(kn["p"]))
        st.caption(tr("The adjusted Rand index is 1 when the two partitions agree completely and about 0 when "
                      "they agree no more than chance.",
                      "يبلغ معامل راند المعدَّل 1 عند التطابق التام بين التقسيمين، ويقترب من الصفر عندما لا "
                      "يزيد اتفاقهما على ما تحدثه المصادفة."))
    with st.expander(tr("Cluster membership of every case", "انتماء كل حالة")):
        out = df.loc[c.labels.index, cols].copy()
        out.insert(0, tr("Cluster", "العنقود"), c.labels)
        out[tr("silhouette", "السيلويت")] = c.silhouette["silhouette"].to_numpy()
        _table(out.head(60), height=400)
        csv_download(out, "aetheris_clusters.csv", key="cl_csv")
    txt = far.interpret_cluster(c, kn, _lang())
    _insight(txt)
    meth, refs = _methodology2("cluster", n=c.n, p=len(cols), k=c.k, method=c.method,
                               standardize=standardize, sil=c.quality["average silhouette"],
                               ch=c.quality["Calinski-Harabasz"], between=c.quality["between / total"],
                               linkage=link)
    sheets = {tr("Clusters", "العناقيد"): c.sizes,
              tr("Centres", "المراكز"): c.centres_raw.reset_index(),
              tr("Differences", "الفروق"): c.anova,
              tr("How many", "عدد العناقيد"): hm["table"]}
    if kn is not None:
        sheets[tr("Against known", "مقابل المعروف")] = kn["table"].reset_index()
    _exports(sheets, "aetheris_cluster", "cl", meth, refs, txt, tr("Cluster analysis", "التحليل العنقودي"))
    _code(far.code("cluster", items=cols, k=k, method=method, linkage=link), "cl_code")


@st.cache_data(show_spinner=False)
def _how_many_clusters(d: pd.DataFrame, k_max: int, standardize: bool, method: str, link: str):
    return clu.how_many_clusters(d, k_max=k_max, standardize=standardize,
                                 method=("kmeans" if method != "hierarchical" else "hierarchical"),
                                 linkage_method=link)


@st.cache_data(show_spinner=False)
def _fit_cluster(d: pd.DataFrame, cols, k: int, method: str, link: str, standardize: bool):
    if method == "kmeans":
        return clu.kmeans(d, k=k, standardize=standardize)
    if method == "kmedoids":
        return clu.kmedoids(d, k=k, standardize=standardize)
    return clu.hierarchical(d, k=k, method=link, standardize=standardize)


# ==========================================================================  v1.16.1 mediation & moderation
def _process(guided):
    df = _data_or_demo([("process_demo", "Conditional process (demo)", "psy_p1",
                         tr("🔀 Training → efficacy → adoption", "🔀 تدريب ← كفاءة ← تبنّي")),
                        ("attitude_scale_demo", "Attitude scale (demo)", "psy_p2",
                         tr("📋 Attitude scale with criteria", "📋 مقياس اتجاهات مع محكّات")),
                        ("segmentation_demo", "Farm variables (demo)", "psy_p3",
                         tr("🚜 Farm variables", "🚜 متغيّرات حيازات"))])
    cand = _num_any(df)
    if len(cand) < 3:
        _need("At least three numeric variables are needed: a predictor, a mediator or moderator, and an outcome.",
              "يلزم ثلاثة متغيّرات رقمية على الأقل: متنبِّئ، ووسيط أو معدِّل، ومتغيّر تابع.")
    kind = st.selectbox(tr("Model", "الأنموذج"), ["mediation", "moderation", "modmed"], key="pr_kind",
                        format_func=lambda m: {"mediation": tr("Mediation — X → M → Y", "الوساطة — X ← M ← Y"),
                                               "moderation": tr("Moderation — does the effect depend on W?",
                                                                "التعديل — هل يتوقف الأثر على W؟"),
                                               "modmed": tr("Moderated mediation — a conditional indirect effect",
                                                            "الوساطة المعدَّلة — أثر غير مباشر شرطي")}[m])
    if guided:
        st.info({"mediation": tr("Mediation asks **why**: does X act on Y through M?",
                                 "تسأل الوساطة **لماذا**: هل يعمل X في Y من خلال M؟"),
                 "moderation": tr("Moderation asks **when**: does the effect of X on Y depend on W?",
                                  "يسأل التعديل **متى**: هل يتوقف أثر X في Y على W؟"),
                 "modmed": tr("Moderated mediation asks **for whom**: is the indirect effect through M stronger "
                              "at some values of W than others?",
                              "تسأل الوساطة المعدَّلة **لمن**: هل الأثر غير المباشر عبر M أقوى عند بعض قيم W؟")}[kind])
    if kind == "mediation":
        _mediation_page(df, cand, guided)
    elif kind == "moderation":
        _moderation_page(df, cand, guided)
    else:
        _modmed_page(df, cand, guided)


def _pick(container, label, options, key, index=0, exclude=()):
    opts = [c for c in options if c not in exclude]
    if not opts:
        _need("Not enough distinct numeric variables for this model.",
              "لا توجد متغيّرات رقمية مختلفة بما يكفي لهذا الأنموذج.")
    return container.selectbox(label, opts, index=min(index, len(opts) - 1), key=key)


def _mediation_page(df, cand, guided):
    c1, c2, c3 = st.columns(3)
    x = _pick(c1, tr("Predictor (X)", "المتنبِّئ (X)"), cand, "md_x", 0)
    y = _pick(c3, tr("Outcome (Y)", "المتغيّر التابع (Y)"), cand, "md_y", len(cand) - 1, exclude=(x,))
    med = c2.multiselect(tr("Mediator(s) (M)", "الوسيط أو الوسائط (M)"),
                         [c for c in cand if c not in (x, y)],
                         default=[c for c in cand if c not in (x, y)][:1], key="md_m")
    if not med:
        _need("Select at least one mediator.", "اختر وسيطاً واحداً على الأقل.")
    c1, c2, c3, c4 = st.columns(4)
    cov = c1.multiselect(tr("Covariates", "المتغيّرات المضبوطة"),
                         [c for c in cand if c not in [x, y] + med], key="md_cov")
    serial = c2.checkbox(tr("Treat the mediators as a chain (serial)", "معاملة الوسائط كسلسلة (متسلسلة)"),
                         value=False, key="md_ser", disabled=len(med) < 2)
    n_boot = int(c3.select_slider(tr("Bootstrap samples", "عيّنات إعادة المعاينة"),
                                  [500, 1000, 2000, 5000, 10000], value=5000, key="md_boot"))
    conf = c4.select_slider(tr("Confidence", "مستوى الثقة"), [0.90, 0.95, 0.99], value=0.95, key="md_conf")
    if not st.button(tr("▶️ Run the bootstrap", "▶️ نفِّذ إعادة المعاينة"), key="md_run", width="stretch",
                     type="primary"):
        st.caption(tr(f"{n_boot} resamples are drawn, so the analysis is started by the button.",
                      f"تُسحب {n_boot} عيّنة، فيُبدأ التحليل بالزر."))
        st.stop()
    with st.spinner(tr("Resampling…", "جارٍ إعادة المعاينة…")):
        r = _run_mediation(df, x, tuple(med), y, tuple(cov), n_boot, conf, serial and len(med) > 1)
    s_ = r["summary"]
    m = st.columns(5)
    m[0].metric(tr("Total effect (c)", "الأثر الكلي (c)"), f"{s_['total effect (c)']:.4f}",
                help=f"p = {_fp(s_['total p'])}")
    m[1].metric(tr("Direct effect (c′)", "الأثر المباشر (c′)"), f"{s_['direct effect (c\')']:.4f}",
                help=f"p = {_fp(s_['direct p'])}")
    m[2].metric(tr("Indirect effect", "الأثر غير المباشر"), f"{s_['total indirect']:.4f}")
    m[3].metric(tr(f"{int(100 * conf)}% interval", f"فترة {int(100 * conf)}%"),
                f"[{s_['indirect lower']:.3f}, {s_['indirect upper']:.3f}]")
    m[4].metric(tr("Cases", "الحالات"), s_["n"])
    sig = not (s_["indirect lower"] <= 0 <= s_["indirect upper"])
    (st.success if sig else st.info)(
        tr("The bootstrap interval of the indirect effect excludes zero, so mediation is supported."
           if sig else "The bootstrap interval of the indirect effect includes zero, so mediation is not supported.",
           "لا تشمل فترة إعادة المعاينة للأثر غير المباشر الصفر، فالوساطة متحققة."
           if sig else "تشمل فترة إعادة المعاينة للأثر غير المباشر الصفر، فالوساطة غير متحققة."))
    st.markdown("##### " + tr("The indirect effect", "الأثر غير المباشر"))
    _table(r["indirect"])
    if len(r["contrasts"]):
        st.markdown("##### " + tr("Contrasts between the mediators", "المقارنات بين الوسائط"))
        _table(r["contrasts"])
        st.caption(tr("A contrast whose interval excludes zero means one mediator carries significantly more of "
                      "the effect than the other.",
                      "المقارنة التي لا تشمل فترتها الصفر تعني أن أحد الوسيطين ينقل من الأثر قدراً أكبر دالًّا "
                      "من الآخر."))
    st.markdown("##### " + tr("The regression models", "أنموذجا الانحدار"))
    t1, t2, t3 = st.tabs([tr("Mediator(s)", "الوسائط"), tr("Outcome", "المتغيّر التابع"),
                          tr("Total effect", "الأثر الكلي")])
    with t1:
        _table(r["models"]["mediators"])
    with t2:
        _table(r["models"]["outcome"])
    with t3:
        _table(r["models"]["total"])
    boot = r["boot"]
    tot = boot.sum(axis=1)
    fig = go.Figure(go.Histogram(x=tot, nbinsx=60, marker_color=PAL[0], opacity=0.85,
                                 name=tr("Bootstrap estimates", "تقديرات إعادة المعاينة")))
    for v, lab, colour in ((s_["indirect lower"], tr("lower", "الحد الأدنى"), "#b00"),
                           (s_["indirect upper"], tr("upper", "الحد الأعلى"), "#b00"),
                           (s_["total indirect"], tr("estimate", "التقدير"), "#2e7d32")):
        fig.add_vline(x=v, line_dash="dash" if colour == "#b00" else "solid", line_color=colour,
                      annotation_text=lab)
    fig.add_vline(x=0, line_color="#999", line_width=1)
    ch.style_academic(fig, tr("Bootstrap distribution of the indirect effect",
                              "التوزيع الاحتمالي للأثر غير المباشر بإعادة المعاينة"),
                      x_title=tr("Indirect effect", "الأثر غير المباشر"), y_title=tr("Frequency", "التكرار"),
                      legend="none", rtl=is_ar())
    _chart(fig, "md_bootfig", "bootstrap_indirect")
    eff = pd.DataFrame({"Effect": [tr("Total (c)", "الكلي (c)"), tr("Direct (c′)", "المباشر (c′)"),
                                   tr("Indirect (a·b)", "غير المباشر (a·b)")],
                        "value": [s_["total effect (c)"], s_["direct effect (c')"], s_["total indirect"]]})
    _bar(eff, "Effect", "value", tr("Decomposition of the total effect", "تفكيك الأثر الكلي"),
         "effects", "md_bar", colour=1, hline=0.0, hlabel="0")
    txt = far.interpret_mediation(r, _lang())
    _insight(txt)
    meth, refs = _methodology2("mediation", n=s_["n"], x=x, m=med[0] if len(med) == 1 else med, y=y,
                               mediators=med, covariates=cov, n_boot=n_boot, conf=conf, kind=r["kind"])
    _exports({tr("Indirect", "غير المباشر"): r["indirect"],
              tr("Summary", "الملخص"): pd.DataFrame([{k: v for k, v in s_.items()
                                                      if not isinstance(v, (list, tuple))}]),
              tr("Outcome model", "أنموذج التابع"): r["models"]["outcome"],
              tr("Mediator models", "أنموذج الوسائط"): r["models"]["mediators"]},
             "aetheris_mediation", "md", meth, refs, txt, tr("Mediation analysis", "تحليل الوساطة"))
    _code(far.code("mediation", items=cand[:3], x=x, m=med[0] if len(med) == 1 else med, y=y), "md_code")


@st.cache_data(show_spinner=False)
def _run_mediation(d: pd.DataFrame, x, m, y, cov, n_boot, conf, serial):
    return medi.mediate(d, x, list(m), y, covariates=list(cov), n_boot=n_boot, conf=conf, serial=serial)


def _moderation_page(df, cand, guided):
    c1, c2, c3 = st.columns(3)
    x = _pick(c1, tr("Predictor (X)", "المتنبِّئ (X)"), cand, "mo_x", 0)
    w = _pick(c2, tr("Moderator (W)", "المعدِّل (W)"), cand, "mo_w", 1, exclude=(x,))
    y = _pick(c3, tr("Outcome (Y)", "المتغيّر التابع (Y)"), cand, "mo_y", len(cand) - 1, exclude=(x, w))
    c1, c2, c3 = st.columns(3)
    cov = c1.multiselect(tr("Covariates", "المتغيّرات المضبوطة"),
                         [c for c in cand if c not in (x, w, y)], key="mo_cov")
    hc3 = c2.checkbox(tr("Robust standard errors (HC3)", "أخطاء معيارية حصينة (HC3)"), value=False, key="mo_hc3")
    conf = c3.select_slider(tr("Confidence", "مستوى الثقة"), [0.90, 0.95, 0.99], value=0.95, key="mo_conf")
    r = medi.moderate(df, x, w, y, covariates=cov, conf=conf, hc3=hc3)
    s_ = r["summary"]
    m = st.columns(5)
    m[0].metric(tr("Interaction b", "معامل التفاعل"), f"{s_['interaction b']:.4f}",
                help=f"SE = {s_['interaction SE']:.4f}")
    m[1].metric("t", f"{s_['interaction t']:.3f}")
    m[2].metric(tr("p-value", "القيمة الاحتمالية"), _fp(s_["interaction p"]))
    m[3].metric("ΔR²", f"{s_['ΔR²']:.4f}", help=f"R² = {s_['R²']:.4f}")
    m[4].metric(tr("Cases", "الحالات"), s_["n"])
    sig = s_["interaction p"] < 0.05
    (st.success if sig else st.info)(
        tr(f"The product term is significant, so the effect of {x} on {y} depends on {w}." if sig else
           f"The product term is not significant, so there is no evidence that the effect of {x} on {y} "
           f"depends on {w}.",
           f"حدّ التفاعل دالّ، فأثر {x} في {y} يتوقف على {w}." if sig else
           f"حدّ التفاعل غير دالّ، فلا دليل على أن أثر {x} في {y} يتوقف على {w}."))
    st.markdown("##### " + tr("The regression with the product term", "الانحدار مع حدّ التفاعل"))
    _table(r["model"])
    st.markdown("##### " + tr("Simple slopes", "الميول البسيطة"))
    _table(r["slopes"])
    st.caption(tr(f"Each row is the effect of {x} on {y} at that value of {w}; the predictors are centred, so "
                  f"the coefficient of {x} in the table above is its effect at the mean of {w}.",
                  f"كل صف هو أثر {x} في {y} عند تلك القيمة من {w}؛ والمتغيّران مُركِزان، فمعامل {x} في الجدول "
                  f"أعلاه هو أثره عند متوسط {w}."))
    sp = medi.simple_slopes_plot_data(df, x, w, y, r)
    fig = go.Figure()
    for i, lab in enumerate(r["slopes"]["Moderator"]):
        sub = sp[sp["Moderator"] == lab]
        fig.add_trace(go.Scatter(x=sub[x], y=sub["predicted " + y], mode="lines", name=str(lab),
                                 line=dict(color=PAL[i % len(PAL)], width=3)))
    d0 = df[[x, y]].dropna()
    fig.add_trace(go.Scatter(x=d0[x], y=d0[y], mode="markers", name=tr("Cases", "الحالات"),
                             marker=dict(size=6, color="#bbb", opacity=0.55)))
    ch.style_academic(fig, tr(f"The effect of {x} on {y} at three values of {w}",
                              f"أثر {x} في {y} عند ثلاث قيم من {w}"), x_title=str(x), y_title=str(y), rtl=is_ar())
    _chart(fig, "mo_slopes", "simple_slopes")
    jn = r["johnson_neyman"]
    st.markdown("##### " + tr("Johnson-Neyman region of significance", "منطقة الدلالة بطريقة جونسون-نيومان"))
    cur = r["slope_curve"]
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=cur["w"], y=cur["upper"], mode="lines", line=dict(width=0), showlegend=False,
                              hoverinfo="skip"))
    fig2.add_trace(go.Scatter(x=cur["w"], y=cur["lower"], mode="lines", line=dict(width=0), fill="tonexty",
                              fillcolor="rgba(120,120,120,0.22)",
                              name=tr(f"{int(100 * conf)}% interval", f"فترة {int(100 * conf)}%")))
    fig2.add_trace(go.Scatter(x=cur["w"], y=cur["slope"], mode="lines", line=dict(color=PAL[0], width=3),
                              name=tr(f"Slope of {x}", f"ميل {x}")))
    fig2.add_hline(y=0, line_color="#b00", line_width=1.5)
    for bnd in jn.get("boundaries in range", []):
        fig2.add_vline(x=bnd, line_dash="dash", line_color="#2e7d32", annotation_text=f"{bnd:.3g}")
    ch.style_academic(fig2, tr(f"The slope of {x} across the range of {w}", f"ميل {x} على مدى {w}"),
                      x_title=str(w), y_title=tr(f"Slope of {x}", f"ميل {x}"), rtl=is_ar())
    _chart(fig2, "mo_jn", "johnson_neyman")
    if jn.get("boundaries in range"):
        st.caption(tr(f"The effect of {x} is significant {jn['significant region']} on {w} "
                      f"(the boundaries inside the observed range are "
                      f"{', '.join(f'{b:.4g}' for b in jn['boundaries in range'])}).",
                      f"أثر {x} دالٌّ {jn['significant region']} من قيم {w} "
                      f"(والحدود الواقعة داخل المدى الملاحظ: "
                      f"{'، '.join(f'{b:.4g}' for b in jn['boundaries in range'])})."))
    else:
        st.caption(tr("The Johnson-Neyman boundaries fall outside the observed range of the moderator, so the "
                      "effect does not change its significance anywhere in the data.",
                      "تقع حدود جونسون-نيومان خارج المدى الملاحظ للمعدِّل، فلا تتغيّر دلالة الأثر في أي موضع "
                      "من البيانات."))
    txt = far.interpret_moderation(r, _lang())
    _insight(txt)
    meth, refs = _methodology2("moderation", n=s_["n"], x=x, w=w, y=y, covariates=cov, conf=conf)
    _exports({tr("Model", "الأنموذج"): r["model"], tr("Simple slopes", "الميول البسيطة"): r["slopes"],
              tr("Slope curve", "منحنى الميل"): r["slope_curve"].round(5)},
             "aetheris_moderation", "mo", meth, refs, txt, tr("Moderation analysis", "تحليل التعديل"))
    _code(far.code("moderation", items=cand[:3], x=x, w=w, y=y), "mo_code")


def _modmed_page(df, cand, guided):
    c1, c2, c3, c4 = st.columns(4)
    x = _pick(c1, tr("Predictor (X)", "المتنبِّئ (X)"), cand, "mm_x", 0)
    m = _pick(c2, tr("Mediator (M)", "الوسيط (M)"), cand, "mm_m", 1, exclude=(x,))
    w = _pick(c3, tr("Moderator (W)", "المعدِّل (W)"), cand, "mm_w", 2, exclude=(x, m))
    y = _pick(c4, tr("Outcome (Y)", "المتغيّر التابع (Y)"), cand, "mm_y", len(cand) - 1, exclude=(x, m, w))
    c1, c2, c3 = st.columns(3)
    path = c1.selectbox(tr("What does the moderator act on?", "على ماذا يعمل المعدِّل؟"), ["a", "b", "both"],
                        key="mm_path",
                        format_func=lambda p: {"a": tr("X → M (Hayes model 7)", "X ← M (أنموذج هايز 7)"),
                                               "b": tr("M → Y (Hayes model 14)", "M ← Y (أنموذج هايز 14)"),
                                               "both": tr("both paths (Hayes model 58)",
                                                          "المسارين كليهما (أنموذج هايز 58)")}[p])
    cov = c2.multiselect(tr("Covariates", "المتغيّرات المضبوطة"),
                         [c for c in cand if c not in (x, m, w, y)], key="mm_cov")
    n_boot = int(c3.select_slider(tr("Bootstrap samples", "عيّنات إعادة المعاينة"),
                                  [500, 1000, 2000, 5000], value=2000, key="mm_boot"))
    if not st.button(tr("▶️ Run the bootstrap", "▶️ نفِّذ إعادة المعاينة"), key="mm_run", width="stretch",
                     type="primary"):
        st.caption(tr("The conditional indirect effects are bootstrapped, so the analysis is started by the button.",
                      "تُقدَّر الآثار غير المباشرة الشرطية بإعادة المعاينة، فيُبدأ التحليل بالزر."))
        st.stop()
    with st.spinner(tr("Resampling…", "جارٍ إعادة المعاينة…")):
        r = _run_modmed(df, x, m, y, w, path, tuple(cov), n_boot)
    idx = r["index"]
    g = st.columns(4)
    g[0].metric(tr("Index of moderated mediation", "مؤشر الوساطة المعدَّلة"),
                f"{idx['index of moderated mediation']:.4f}")
    g[1].metric(tr("95% interval", "فترة 95%"), f"[{idx['lower']:.3f}, {idx['upper']:.3f}]")
    g[2].metric(tr("Significant", "دالّ"), tr("yes", "نعم") if idx["significant"] else tr("no", "لا"))
    g[3].metric(tr("Cases", "الحالات"), r["summary"]["n"])
    (st.success if idx["significant"] else st.info)(
        tr("The index of moderated mediation excludes zero, so the indirect effect genuinely differs across "
           "values of the moderator." if idx["significant"] else
           "The index of moderated mediation includes zero, so the indirect effect does not differ "
           "significantly across values of the moderator.",
           "لا يشمل مؤشر الوساطة المعدَّلة الصفر، فالأثر غير المباشر يختلف فعلاً باختلاف قيم المعدِّل."
           if idx["significant"] else
           "يشمل مؤشر الوساطة المعدَّلة الصفر، فالأثر غير المباشر لا يختلف اختلافاً دالًّا باختلاف قيم المعدِّل."))
    st.markdown("##### " + tr("Conditional indirect effects", "الآثار غير المباشرة الشرطية"))
    _table(r["conditional"])
    cond = r["conditional"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=cond[f"{w} value"], y=cond["conditional indirect"], mode="lines+markers",
                             line=dict(color=PAL[0], width=3), name=tr("Indirect effect", "الأثر غير المباشر"),
                             error_y=dict(type="data", symmetric=False,
                                          array=cond["upper"] - cond["conditional indirect"],
                                          arrayminus=cond["conditional indirect"] - cond["lower"])))
    fig.add_hline(y=0, line_color="#b00", line_width=1.5)
    ch.style_academic(fig, tr(f"The indirect effect through {m} at values of {w}",
                              f"الأثر غير المباشر عبر {m} عند قيم {w}"),
                      x_title=str(w), y_title=tr("Conditional indirect effect", "الأثر غير المباشر الشرطي"),
                      rtl=is_ar())
    _chart(fig, "mm_cond", "conditional_indirect")
    txt = tr(f"The index of moderated mediation is {idx['index of moderated mediation']:.4f} with a bootstrap "
             f"interval of [{idx['lower']:.4f}, {idx['upper']:.4f}] from {r['summary']['bootstrap samples']} "
             f"resamples, "
             + ("which excludes zero: the strength of the indirect effect through " + str(m) +
                " really does depend on " + str(w) + ". " if idx["significant"] else
                "which includes zero, so there is no evidence that the indirect effect depends on "
                + str(w) + ". ")
             + "The conditional indirect effect runs from "
             + f"{cond['conditional indirect'].iloc[0]:.4f} at the low value of {w} to "
             + f"{cond['conditional indirect'].iloc[-1]:.4f} at the high value, and is significant at "
             + f"{int(cond['significant'].sum())} of the {len(cond)} values examined.",
             f"بلغ مؤشر الوساطة المعدَّلة {idx['index of moderated mediation']:.4f}، وفترة إعادة المعاينة له "
             f"[{idx['lower']:.4f}، {idx['upper']:.4f}] بناءً على {r['summary']['bootstrap samples']} عيّنة، "
             + (f"وهي لا تشمل الصفر: فقوة الأثر غير المباشر عبر {m} تتوقف فعلاً على {w}. " if idx["significant"]
                else f"وهي تشمل الصفر، فلا دليل على أن الأثر غير المباشر يتوقف على {w}. ")
             + f"ويتراوح الأثر غير المباشر الشرطي بين {cond['conditional indirect'].iloc[0]:.4f} عند القيمة "
               f"المنخفضة من {w} و{cond['conditional indirect'].iloc[-1]:.4f} عند القيمة المرتفعة، وهو دالٌّ "
               f"عند {int(cond['significant'].sum())} من {len(cond)} قيم فُحصت.")
    _insight(txt)
    meth, refs = _methodology2("mediation", n=r["summary"]["n"], x=x, m=m, y=y, mediators=[m],
                               covariates=cov, n_boot=n_boot, conf=0.95, kind="moderated")
    _exports({tr("Conditional", "الشرطي"): cond, tr("Index", "المؤشر"): pd.DataFrame([idx])},
             "aetheris_moderated_mediation", "mm", meth, refs, txt,
             tr("Moderated mediation", "الوساطة المعدَّلة"))
    _code(far.code("mediation", items=cand[:3], x=x, m=m, y=y), "mm_code")


@st.cache_data(show_spinner=False)
def _run_modmed(d: pd.DataFrame, x, m, y, w, path, cov, n_boot):
    return medi.moderated_mediation(d, x, m, y, w, path=path, covariates=list(cov), n_boot=n_boot)
