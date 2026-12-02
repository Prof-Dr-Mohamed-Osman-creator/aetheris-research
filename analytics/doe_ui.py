# ==========================================
# Aetheris Research - Design & Analysis of Experiments wing (UI) — v1.15
# ==========================================
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

from analytics import charts as ch
from analytics import doe
from analytics import doe_report as dr
from analytics import reg_report as rp
from analytics import ts_ui as tu
from core.memory import active_name, get_memory, has_data, set_memory
from core.utils import csv_download, excel_download, guard, insight, is_ar, tr

PAL = ch.PALETTES["academic"]
_disp, _code = tu._disp, tu._code
tu._AR_COLS.update({"Source": "مصدر التباين", "df": "درجات الحرية", "SS": "مجموع المربعات", "MS": "متوسط المربعات", "F": "F",
                    "p-value": "القيمة الاحتمالية", "Sig.": "المعنوية", "Partial η²": "مربع إيتا الجزئي", "Treatment": "المعاملة", "Mean": "المتوسط",
                    "n": "ن", "SE": "الخطأ المعياري", "Groups": "المجموعات", "Comparison": "المقارنة", "Difference": "الفرق", "Test": "الاختبار",
                    "Statistic": "الإحصاءة", "H0": "الفرض العدمي", "Contrast": "المقارنة المتعامدة", "Estimate": "التقدير",
                    "% of effect SS": "% من مجموع مربعات الأثر", "SED": "الخطأ المعياري للفرق", "LSD (5%)": "أقل فرق معنوي (5%)",
                    "t (5%)": "t (5%)", "Environment": "البيئة", "MSE": "متوسط مربعات الخطأ", "CV %": "معامل الاختلاف %",
                    "Replicates": "عدد المكررات", "Error df": "درجات حرية الخطأ", "Detectable difference (%)": "الفرق القابل للكشف (%)",
                    "Power": "القوة", "Adequate": "كافٍ", "Lower": "الحد الأدنى", "Upper": "الحد الأعلى", "t": "t", "plot": "رقم القطعة",
                    "block": "القطاع", "row": "الصف", "col": "العمود", "treatment": "المعاملة", "main": "القطعة الرئيسية", "sub": "القطعة الشقية"})
tu._AR_VALS.update({"Residual": "الخطأ التجريبي", "Total": "الكلي", "Block": "القطاعات", "Row": "الصفوف", "Column": "الأعمدة",
                    "Error (a)": "الخطأ (أ)", "Error (b)": "الخطأ (ب)", "Block(Env)": "القطاعات داخل البيئات",
                    "Linear": "خطي", "Quadratic": "تربيعي", "Cubic": "تكعيبي", "Quartic": "رباعي", "ns": "غ.م",
                    "Shapiro-Wilk (residuals)": "شابيرو-ويلك (البواقي)", "Bartlett (homogeneity of variances)": "بارتلت (تجانس التباين)",
                    "Levene / Brown-Forsythe (residuals)": "ليفين / براون-فورسايث (البواقي)",
                    "Tukey one-degree-of-freedom non-additivity": "توكي لعدم الجمعية (درجة حرية واحدة)",
                    "residuals are normal": "البواقي طبيعية", "equal variances": "التباينات متساوية",
                    "block and treatment effects are additive": "أثرا القطاعات والمعاملات جمعيان",
                    "Two main-plot means": "متوسطا قطعتين رئيسيتين", "Two sub-plot means": "متوسطا قطعتين شقيتين",
                    "Two sub-plot means at the same main-plot level": "متوسطا قطعتين شقيتين عند مستوى رئيسي واحد",
                    "Two main-plot means at the same or different sub-plot levels": "متوسطا قطعتين رئيسيتين عند مستوى شقي واحد أو مختلف"})

DEMOS = [("doe_crd_demo", ("🪴 CRD: biofertilizers (pots)", "🪴 CRD: الأسمدة الحيوية (أصص)"), "crd", "Demo – CRD biofertilizer pots (synthetic)"),
         ("doe_rcbd_demo", ("🌾 RCBD: nitrogen rates", "🌾 RCBD: معدلات النيتروجين"), "rcbd", "Demo – RCBD nitrogen rates (synthetic)"),
         ("doe_latin_demo", ("🔲 Latin square: irrigation", "🔲 مربع لاتيني: فترات الري"), "latin", "Demo – Latin square irrigation (synthetic)"),
         ("doe_factorial_demo", ("✖️ Factorial: variety × N", "✖️ عاملية: الصنف × النيتروجين"), "fact_rcbd", "Demo – factorial variety × N (synthetic)"),
         ("doe_split_demo", ("🧩 Split plot: irrigation / cultivar", "🧩 قطع منشقة: الري / الصنف"), "split_rcbd", "Demo – split plot irrigation × cultivar (synthetic)"),
         ("doe_strip_demo", ("➕ Strip plot: tillage × sowing", "➕ شرائح متعامدة: الحرث × الزراعة"), "strip", "Demo – strip plot tillage × sowing (synthetic)"),
         ("doe_multienv_demo", ("🌍 Multi-location barley trial", "🌍 تجربة شعير متعددة المواقع"), "combined", "Demo – multi-environment barley trial (synthetic)")]
DEMO_DESIGN = {nm: dz for _, _, dz, nm in DEMOS}


def _t(pair):
    return pair[1] if is_ar() else pair[0]


def _lang():
    return "ar" if is_ar() else "en"


def _chart(fig, key, name):
    st.plotly_chart(fig, config=ch.plotly_export_config("png", 3, name), key=key)


def _fp(p):
    return "" if p is None or not np.isfinite(p) else ("< 0.001" if p < 0.001 else f"{p:.4f}")


def _table(df, digits=4, height=None):
    show = df.copy()
    for c in show.columns:
        if str(c) == "p-value":
            show[c] = show[c].map(lambda v: _fp(v) if isinstance(v, (float, np.floating)) else v)
    show = _disp(show)
    for c in show.select_dtypes("number").columns:          # empty cells blank (Streamlit would print "None")
        is_int = pd.api.types.is_integer_dtype(show[c]) or str(c) in ("df", "درجات الحرية", "n", "ن", "plot", "رقم القطعة")
        show[c] = show[c].map(lambda v, i=is_int: "" if pd.isna(v) else (f"{v:.0f}" if i else f"{v:.{digits}f}"))
    show = show.astype(object).where(show.notna(), "")
    kw = {"height": 35 * (len(show) + 1) + 3} if len(show) <= 20 else {}
    st.dataframe(show, width="stretch", hide_index=True, **kw)


def _explain(guided, en, ar):
    if guided:
        st.caption("ℹ️ " + tr(en, ar))


def _demo_buttons(key):
    import data.samples as smp
    cols = st.columns(4)
    for i, (fn, lab, dz, nm) in enumerate(DEMOS):
        with cols[i % 4]:
            if st.button(_t(lab), key=f"{key}_{fn}", width="stretch"):
                set_memory(getattr(smp, fn)(), source="demo (synthetic)", name=nm)
                st.session_state["doe_design"] = dz
                st.rerun()
    st.caption(tr("⚠️ Simulated data for training only — never cite as real statistics.",
                  "⚠️ بيانات محاكاة للتدريب فقط — لا تُستشهد بها كإحصاءات حقيقية."))


def _cat_cols(df, max_levels=60):
    out = []
    for c in df.columns:
        nu = df[c].nunique()
        if 2 <= nu <= max_levels and nu < len(df):
            out.append(c)
    return out


def _num_cols(df):
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() > 6]


_HINTS = {"block": ("block", "rep", "replicate", "bloc"), "rep": ("rep", "replicate", "pot"), "row": ("row",), "column": ("col",),
          "env": ("environment", "env", "location", "site", "season"), "main": ("irrig", "main", "tillage", "date"),
          "sub": ("cultivar", "variety", "genotype", "sub"), "horizontal": ("tillage", "horiz"), "vertical": ("sow", "vert", "date"),
          "treatment": ("treat", "trt", "genotype", "variety", "irrigation", "n_rate", "dose"), "A": ("variety", "cultivar", "a"),
          "B": ("n_", "rate", "dose", "b"), "subsub": ("c",), "B_in_A": ("dam", "nested")}


def _guess(cols, role, used):
    for h in _HINTS.get(role.rstrip("?"), ()):
        for c in cols:
            if c not in used and h in c.lower():
                return c
    rest = [c for c in cols if c not in used]
    return rest[0] if rest else None


# ==========================================================
def render_doe():
    st.caption("💡 " + tr("Plan, randomize and analyse designed experiments — CRD, RCBD, Latin square, factorial, split plot, split-split plot, "
                         "strip plot, nested and multi-location trials — with the correct error terms, mean separation letters (LSD, Tukey, "
                         "Duncan, SNK, Scheffé, Dunnett), contrasts and trends, assumption checks, thesis tables and R / Python / Stata code. "
                         "It also covers response surfaces, screening and Taguchi designs, the stability of varieties across "
                         "environments (Eberhart-Russell, Shukla, AMMI, GGE) and incomplete block and augmented designs.",
                         "خطِّط للتجارب العاملية والحقلية ووزِّعها عشوائياً وحلِّلها — العشوائي الكامل، والقطاعات العشوائية الكاملة، والمربع اللاتيني، "
                         "والعاملية، والقطع المنشقة والمنشقة مرتين، والشرائح المتعامدة، والمتداخلة، والتجارب متعددة المواقع — بالأخطاء التجريبية الصحيحة، "
                         "وحروف مقارنة المتوسطات (LSD وتوكي ودنكن وSNK وشيفيه ودانيت)، والمقارنات المتعامدة والاتجاهات، والتحقق من الافتراضات، "
                         "وجداول الرسائل العلمية، وكود R وPython وStata. ويضم كذلك سطح الاستجابة وتصاميم الفرز وتاغوتشي، "
                         "وتحليل ثبات الأصناف عبر البيئات (إبرهارت-راسل وشوكلا وAMMI وGGE)، والقطاعات غير الكاملة والتصميم المعزز."))
    guided = st.radio(tr("Mode", "الوضع"), ["guided", "expert"], horizontal=True, key="doe_mode",
                      format_func=lambda m: tr("🧭 Guided (explanations)", "🧭 موجَّه (مع الشرح)") if m == "guided" else tr("🎛️ Expert (all options)", "🎛️ خبير (كل الخيارات)")) == "guided"
    tabs = st.tabs([tr("🧭 Design advisor", "🧭 مستشار التصميم"), tr("🗂️ Plan & randomize", "🗂️ التخطيط والتوزيع العشوائي"),
                    tr("📊 Analyse an experiment", "📊 تحليل تجربة"), tr("🌍 Combined analysis (locations / seasons)", "🌍 التحليل التجميعي (مواقع / مواسم)"),
                    tr("📈 Response surface", "📈 سطح الاستجابة"), tr("🔍 Screening & Taguchi", "🔍 الفرز وتاغوتشي"),
                    tr("🧬 Stability across environments", "🧬 الثبات عبر البيئات"), tr("🧩 Incomplete blocks", "🧩 القطاعات غير الكاملة")])
    with tabs[0], guard():
        _advisor(guided)
    with tabs[1], guard():
        _plan(guided)
    with tabs[2], guard():
        _analyse(guided)
    with tabs[3], guard():
        _combined(guided)
    from analytics import doe2_ui as d2
    with tabs[4], guard():
        d2.render_rsm(guided)
    with tabs[5], guard():
        d2.render_screening(guided)
    with tabs[6], guard():
        d2.render_stability(guided)
    with tabs[7], guard():
        d2.render_ibd(guided)


# ---------------------------------------------------------- advisor
def _advisor(guided):
    st.markdown("#### " + tr("Which design suits my experiment?", "أي تصميم يناسب تجربتي؟"))
    c1, c2 = st.columns(2)
    nf = c1.radio(tr("Number of factors studied", "عدد العوامل المدروسة"), [1, 2, 3], horizontal=True, key="adv_nf")
    grad = c2.radio(tr("Heterogeneity of the experimental units (soil, light, slope…)", "تجانس الوحدات التجريبية (التربة، الإضاءة، الانحدار…)"),
                    ["none", "one", "two"], key="adv_g",
                    format_func=lambda g: {"none": tr("Homogeneous (lab, greenhouse, pots)", "متجانسة (معمل، صوبة، أصص)"),
                                           "one": tr("A gradient in one direction", "اختلاف في اتجاه واحد"),
                                           "two": tr("Gradients in two directions", "اختلاف في اتجاهين")}[g])
    big = strips = False
    if nf >= 2:
        c1, c2 = st.columns(2)
        big = c1.checkbox(tr("One factor needs large plots (irrigation, tillage, sowing date…) or is applied after the other",
                             "أحد العوامل يحتاج قطعاً كبيرة (الري، الحرث، ميعاد الزراعة…) أو يُضاف بعد الآخر"), key="adv_big")
        strips = c2.checkbox(tr("Both factors need large plots in strips (e.g. tillage × irrigation)", "كلا العاملين يحتاج شرائح كبيرة (مثل الحرث × الري)"), key="adv_strip")
    c1, c2 = st.columns(2)
    envs = c1.checkbox(tr("The same trial is repeated over locations or seasons", "التجربة نفسها مكررة في عدة مواقع أو مواسم"), key="adv_env")
    nested = c2.checkbox(tr("Levels of one factor exist only within another (e.g. dams within sires, trees within orchards)",
                            "مستويات أحد العوامل موجودة داخل الآخر فقط (مثل الأمهات داخل الآباء، والأشجار داخل البساتين)"), key="adv_nest")
    d = doe.advise(nf, grad, big, strips, envs, nested)
    why = {
        "crd": ("Homogeneous units: complete randomization gives the most error degrees of freedom.", "وحدات متجانسة: التوزيع العشوائي الكامل يعطي أكبر درجات حرية للخطأ."),
        "rcbd": ("Group the units into blocks across the gradient so each block holds every treatment; block differences are removed from the error.",
                 "جمِّع الوحدات في قطاعات عمودية على اتجاه الاختلاف بحيث يضم كل قطاع كل المعاملات؛ فتُستبعد فروق القطاعات من الخطأ."),
        "latin": ("Rows and columns remove two gradients; needs as many replicates as treatments (best for 4–8 treatments).",
                  "تستبعد الصفوف والأعمدة اتجاهين للاختلاف؛ ويحتاج مكررات بعدد المعاملات (الأنسب 4–8 معاملات)."),
        "fact_crd": ("All combinations of the factor levels let you estimate main effects and interactions.", "كل توليفات مستويات العوامل تتيح تقدير الآثار الرئيسية والتفاعلات."),
        "fact_rcbd": ("Factorial combinations in blocks: main effects and interactions with block control.", "توليفات عاملية في قطاعات: الآثار الرئيسية والتفاعلات مع ضبط القطاعات."),
        "split_rcbd": ("The large-plot factor goes in main plots (less precise, error a), the other in sub-plots (more precise, error b) — put the factor you care most about in the sub-plots.",
                       "يوضع العامل ذو القطع الكبيرة في القطع الرئيسية (دقة أقل، الخطأ أ) والآخر في القطع الشقية (دقة أعلى، الخطأ ب) — ضع العامل الأهم لك في القطع الشقية."),
        "split_crd": ("Split plot with main plots completely randomized (homogeneous conditions).", "قطع منشقة بقطع رئيسية عشوائية كاملة (ظروف متجانسة)."),
        "splitsplit": ("Three plot sizes for three factors, with three error terms.", "ثلاثة أحجام للقطع لثلاثة عوامل، بثلاثة أخطاء تجريبية."),
        "strip": ("Both factors in strips at right angles: the interaction is estimated most precisely (error c).", "كلا العاملين في شرائح متعامدة: يُقدَّر التفاعل بأعلى دقة (الخطأ ج)."),
        "nested": ("Hierarchical sampling: the upper factor is tested against the variation of the nested units.", "معاينة هرمية: يُختبر العامل الأعلى مقابل تباين الوحدات المتداخلة."),
        "combined": ("Analyse each environment, test the homogeneity of their errors (Bartlett), then the combined ANOVA with the treatment × environment interaction.",
                     "حلِّل كل بيئة، واختبر تجانس أخطائها (بارتلت)، ثم التحليل التجميعي مع تفاعل المعاملات × البيئات."),
    }[d]
    st.success("✅ " + tr("Recommended: ", "التصميم المقترح: ") + _t(doe.DESIGNS[d]))
    insight(tr(why[0], why[1]))
    if st.button(tr("Use this design in the analysis tab", "استخدم هذا التصميم في تبويب التحليل"), key="adv_use"):
        st.session_state["doe_design"] = d
        st.toast(tr("Design selected — open «Analyse an experiment».", "اختير التصميم — افتح «تحليل تجربة»."))


# ---------------------------------------------------------- plan
def _plan(guided):
    st.markdown("#### " + tr("Randomized field plan", "مخطط الحقل والتوزيع العشوائي"))
    _explain(guided, "List your treatments, choose the design and the number of replicates; the platform randomizes them and gives the field book "
                     "to take to the field. Keep the seed to reproduce the same plan.",
             "اكتب معاملاتك واختر التصميم وعدد المكررات؛ توزعها المنصة عشوائياً وتعطيك سجل الحقل. احتفظ بالرقم البذري لإعادة إنتاج المخطط نفسه.")
    c1, c2, c3 = st.columns([1.4, 1, 1])
    des = c1.selectbox(tr("Design", "التصميم"), ["crd", "rcbd", "latin", "fact_rcbd", "split_rcbd", "strip"], 1, key="pl_d", format_func=lambda k: _t(doe.DESIGNS[k]))
    reps = c2.number_input(tr("Replicates / blocks", "المكررات / القطاعات"), 2, 20, 4, key="pl_r")
    seed = c3.number_input(tr("Random seed", "الرقم البذري"), 1, 999999, 2026, key="pl_s")
    lab_a = tr("Factor A / main-plot / horizontal levels", "مستويات العامل A / القطع الرئيسية / الأفقي") if des in ("fact_rcbd", "split_rcbd", "strip") else tr("Treatments", "المعاملات")
    ta = [x.strip() for x in st.text_input(lab_a + tr(" (comma-separated)", " (مفصولة بفواصل)"), "T1, T2, T3, T4, T5", key="pl_a").split(",") if x.strip()]
    tb = []
    if des in ("fact_rcbd", "split_rcbd", "strip"):
        tb = [x.strip() for x in st.text_input(tr("Factor B / sub-plot / vertical levels (comma-separated)", "مستويات العامل B / القطع الشقية / الرأسي (مفصولة بفواصل)"),
                                               "V1, V2, V3", key="pl_b").split(",") if x.strip()]
    if len(ta) < 2 or (des in ("fact_rcbd", "split_rcbd", "strip") and len(tb) < 2):
        st.info(tr("Enter at least two levels for each factor.", "أدخل مستويين على الأقل لكل عامل."))
        return
    fb = doe.randomize(des, ta, int(reps) if des != "latin" else len(ta), int(seed), factor_b=tb or None)
    if "F1" in fb:
        fb = fb.rename(columns={"F1": "A", "F2": "B"})
    if des == "latin":
        st.caption(tr(f"A Latin square uses {len(ta)} rows × {len(ta)} columns (replicates = number of treatments).",
                      f"يستخدم المربع اللاتيني {len(ta)} صفوف × {len(ta)} أعمدة (المكررات = عدد المعاملات)."))
    lab_col = "treatment" if "treatment" in fb else ("A" if "A" in fb else "main")
    fb["label"] = fb[lab_col].astype(str) + (("·" + fb["B"].astype(str)) if "B" in fb else (("·" + fb["sub"].astype(str)) if "sub" in fb else ""))
    levels = sorted(fb[lab_col].astype(str).unique())
    color = fb[lab_col].astype(str).map({v: i for i, v in enumerate(levels)})
    fig = go.Figure(go.Heatmap(x=fb["col"], y=fb["row"], z=color, text=fb["label"] + "<br>" + fb["plot"].astype(str), texttemplate="%{text}",
                               colorscale="Viridis", showscale=False, xgap=3, ygap=3, hoverinfo="text"))
    fig.update_yaxes(autorange="reversed", title=tr("Row / block", "الصف / القطاع"))
    fig.update_xaxes(title=tr("Column", "العمود"))
    fig.update_layout(height=max(260, 70 * fb["row"].nunique() + 80), margin=dict(l=40, r=10, t=30, b=40))
    _chart(fig, "pl_fig", "field_layout")
    _table(fb.drop(columns=["label"]), 0)
    c1, c2 = st.columns(2)
    with c1:
        csv_download(fb.drop(columns=["label"]), "field_book.csv", key="pl_csv")
    with c2:
        excel_download({"field book": fb.drop(columns=["label"])}, "field_book.xlsx", key="pl_xl")
    st.markdown("#### " + tr("How many replicates do I need?", "كم مكرراً أحتاج؟"))
    _explain(guided, "Give the expected coefficient of variation of your trait (field yield is often 8–15%) and the smallest difference between two "
                     "treatment means worth detecting (in % of the mean).",
             "أدخل معامل الاختلاف المتوقع للصفة (المحصول الحقلي غالباً 8–15%) وأصغر فرق بين متوسطي معاملتين يستحق الكشف (% من المتوسط).")
    c1, c2, c3, c4, c5 = st.columns(5)
    cv = c1.number_input(tr("Expected CV (%)", "معامل الاختلاف المتوقع (%)"), 1.0, 60.0, 10.0, key="pl_cv")
    dd = c2.number_input(tr("Difference to detect (%)", "الفرق المطلوب كشفه (%)"), 1.0, 100.0, 15.0, key="pl_dd")
    nt = c3.number_input(tr("Treatments", "عدد المعاملات"), 2, 100, max(2, len(ta) * max(1, len(tb))), key="pl_nt")
    al = c4.selectbox("α", [0.05, 0.01], key="pl_al")
    pw = c5.selectbox(tr("Power", "القوة"), [0.8, 0.9], key="pl_pw")
    rr = doe.replications_needed(cv, dd, int(nt), al, pw, "rcbd" if des != "crd" else "crd")
    need = rr[rr["Adequate"]]
    if len(need):
        st.success(tr(f"About {int(need['Replicates'].iloc[0])} replicates are needed to detect a {dd:g}% difference with {100 * pw:.0f}% power (CV = {cv:g}%).",
                      f"تحتاج نحو {int(need['Replicates'].iloc[0])} مكررات لكشف فرق {dd:g}% بقوة {100 * pw:.0f}% (معامل الاختلاف = {cv:g}%)."))
    else:
        st.warning(tr("Even 30 replicates are not enough: reduce the CV (better control) or accept a larger difference.",
                      "حتى 30 مكرراً لا تكفي: خفِّض معامل الاختلاف (ضبط أفضل) أو اقبل فرقاً أكبر."))
    fig = go.Figure(go.Scatter(x=rr["Replicates"], y=rr["Power"], mode="lines+markers", line=dict(color=PAL[0])))
    fig.add_hline(y=pw, line=dict(dash="dash", color="#999"))
    ch.style_academic(fig, height=300, x_title=tr("Replicates", "المكررات"), y_title=tr("Power", "القوة"), legend="none", rtl=is_ar())
    _chart(fig, "pl_pow", "replicates_power")


# ---------------------------------------------------------- analyse
def _roles(df, design, key):
    cats = _cat_cols(df)
    used, f = [], {}
    roles = doe.ROLES[design]
    cols = st.columns(len(roles) + 1)
    num = _num_cols(df) or [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    y = cols[0].selectbox(tr("Response (trait)", "المتغير التابع (الصفة)"), num, key=f"{key}_y")
    for i, role in enumerate(roles):
        opt = role.endswith("?")
        choices = ([None] if opt else []) + [c for c in cats if c != y]
        g = _guess([c for c in cats if c != y], role, used) if not opt else None
        idx = choices.index(g) if g in choices else 0
        v = cols[i + 1].selectbox(_t(doe.ROLE_LABEL[role]), choices, idx, key=f"{key}_{design}_{role}",
                                  format_func=lambda c: tr("— none —", "— لا يوجد —") if c is None else c)
        if v:
            used.append(v)
        f[role.rstrip("?")] = v
    vals = [v for v in f.values() if v]
    if len(set(vals)) < len(vals):
        st.warning(tr("Each role needs a different column.", "يحتاج كل دور عموداً مختلفاً."))
        return y, None
    return y, f


def _transform(df, y, how):
    d = df.copy()
    v = pd.to_numeric(d[y], errors="coerce")
    if how == "sqrt":
        d[y] = np.sqrt(v + 0.5)
    elif how == "log":
        d[y] = np.log(v + 1)
    elif how == "arcsine":
        p = v / 100 if v.max() > 1 else v
        d[y] = np.degrees(np.arcsin(np.sqrt(p.clip(0, 1))))
    return d


def _effects(a):
    return [t.name for t in a.terms if not t.is_error and t.name not in ("Block", "Row", "Column") and t.name in a.effect_error]


def _letters_chart(sep, title, key):
    mt = sep["means"]
    fig = go.Figure(go.Bar(x=mt["Treatment"].astype(str), y=mt["Mean"], marker_color=PAL[0], error_y=dict(type="data", array=mt["SE"], color="#444"),
                           text=mt["Groups"], textposition="outside", cliponaxis=False))
    ch.style_academic(fig, height=400, x_title=title, y_title=tr("Mean ± SE", "المتوسط ± الخطأ المعياري"), legend="none", rtl=is_ar())
    fig.update_yaxes(range=[0, float((mt["Mean"] + mt["SE"]).max()) * 1.15])
    _chart(fig, key, "means_letters")


def _analyse(guided):
    if not has_data():
        st.info(tr("Load your experiment (Data Hub) — one row per plot with columns for the treatment factors, blocks and traits — or try a demo:",
                   "حمِّل بيانات تجربتك (مركز البيانات) — صف لكل قطعة تجريبية مع أعمدة للعوامل والقطاعات والصفات — أو جرّب بيانات تجريبية:"))
        _demo_buttons("dz0")
        return
    df = get_memory()
    st.caption(tr(f"Active dataset: **{active_name()}** — {df.shape[0]} rows × {df.shape[1]} columns",
                  f"البيانات النشطة: **{active_name()}** — {df.shape[0]} صف × {df.shape[1]} عمود"))
    with st.expander(tr("🧪 Demo experiments for training", "🧪 تجارب تجريبية للتدريب"), expanded=False):
        _demo_buttons("dz1")
    keys = [k for k in doe.DESIGNS if k != "combined"]
    st.session_state.setdefault("doe_design", DEMO_DESIGN.get(active_name(), "rcbd"))
    if st.session_state["doe_design"] not in keys:
        st.session_state["doe_design"] = "rcbd"
    c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
    design = c1.selectbox(tr("Experimental design", "التصميم التجريبي"), keys, key="doe_design", format_func=lambda k: _t(doe.DESIGNS[k]))
    method = c2.selectbox(tr("Mean separation", "مقارنة المتوسطات"), [m for m in doe.METHODS], key="doe_meth", format_func=lambda m: _t(doe.METHODS[m]))
    alpha = c3.selectbox(tr("Significance level", "مستوى المعنوية"), [0.05, 0.01], key="doe_alpha")
    trans = c4.selectbox(tr("Transformation", "التحويل"), ["none", "sqrt", "log", "arcsine"], key="doe_tr",
                         format_func=lambda t: {"none": tr("None", "بدون"), "sqrt": tr("Square root (counts)", "الجذر التربيعي (الأعداد)"),
                                                "log": tr("Logarithm", "اللوغاريتم"), "arcsine": tr("Arcsine (percentages)", "الزاوية (النسب المئوية)")}[t])
    _explain(guided, "Map each column to its role. Mean separation: LSD for planned comparisons of a few treatments, Duncan or Tukey for all pairs "
                     "(Tukey is the most conservative), Dunnett to compare every treatment with a control.",
             "حدِّد دور كل عمود. مقارنة المتوسطات: LSD للمقارنات المخططة بين معاملات قليلة، ودنكن أو توكي لكل الأزواج (توكي أكثرها تحفظاً)، "
             "ودانيت لمقارنة كل معاملة بالشاهد.")
    y, f = _roles(df, design, "dz")
    if not f or not y or any(v is None for k, v in f.items() if k != "C"):
        return
    cov = None
    if not guided and design in ("crd", "rcbd", "fact_crd", "fact_rcbd"):
        cov = st.selectbox(tr("Covariate (ANCOVA, optional)", "متغير مصاحب (تحليل التغاير، اختياري)"), [None] + [c for c in _num_cols(df) if c != y],
                           key="dz_cov", format_func=lambda c: tr("— none —", "— لا يوجد —") if c is None else c)
    d = _transform(df, y, trans)
    a = doe.analyse(d, y, design, {k: v for k, v in f.items() if v}, covariate=cov)
    if a.table["df"].iloc[-2] <= 0:
        st.error(tr("No degrees of freedom are left for the error: check the roles (each plot must be one row).",
                    "لا توجد درجات حرية للخطأ: راجع أدوار الأعمدة (كل قطعة تجريبية صف واحد)."))
        return
    st.markdown("#### " + tr("Analysis of variance", "جدول تحليل التباين"))
    _table(a.table, 4)
    cvs = a.cv()
    st.caption(" · ".join(f"CV ({k}) = {v:.2f}%" for k, v in cvs.items()) + f" · {tr('Grand mean', 'المتوسط العام')} = {a.mean:.4f} · N = {a.n}" +
               ("" if a.balanced else tr(" · unbalanced data (sequential SS)", " · بيانات غير متوازنة (مجاميع مربعات متتابعة)")))
    if design in ("split_rcbd", "splitsplit"):
        st.caption(tr("Blocks are tested against error (a) (Gomez & Gomez 1984); agricolae's sp.plot tests them against error (b).",
                      "تُختبر القطاعات مقابل الخطأ (أ) (Gomez & Gomez 1984)؛ بينما تختبرها دالة sp.plot في agricolae مقابل الخطأ (ب)."))
    asum = doe.assumptions(a)
    with st.expander(tr("✅ Assumptions and residual plots", "✅ الافتراضات ورسوم البواقي"), expanded=guided):
        _table(asum, 4)
        c1, c2 = st.columns(2)
        with c1:
            fig = go.Figure(go.Scatter(x=a.fitted, y=a.resid, mode="markers", marker=dict(color=PAL[0])))
            fig.add_hline(y=0, line=dict(color="#999", dash="dash"))
            ch.style_academic(fig, height=320, x_title=tr("Fitted", "القيم المقدرة"), y_title=tr("Residual", "البواقي"), legend="none", rtl=is_ar())
            _chart(fig, "dz_rf", "residuals_fitted")
        with c2:
            (osm, osr), (sl, ic, _) = stats.probplot(a.resid)
            fig = go.Figure([go.Scatter(x=osm, y=osr, mode="markers", marker=dict(color=PAL[1])),
                             go.Scatter(x=osm, y=sl * np.asarray(osm) + ic, mode="lines", line=dict(color="#999"))])
            ch.style_academic(fig, height=320, x_title=tr("Theoretical quantiles", "الكميات النظرية"), y_title=tr("Residual quantiles", "كميات البواقي"),
                              legend="none", rtl=is_ar())
            _chart(fig, "dz_qq", "residuals_qq")
        if (asum["p-value"] <= alpha).any() and design in ("crd", "rcbd"):
            npt = _nonparametric(a, design)
            if npt:
                st.info(npt)
    effs = _effects(a)
    st.markdown("#### " + tr("Mean separation", "مقارنة المتوسطات"))
    seps = {}
    tested = a.table.set_index("Source")
    show = st.multiselect(tr("Effects", "الآثار"), effs, [e for e in effs if np.isfinite(tested.loc[e, "p-value"]) and tested.loc[e, "p-value"] <= alpha] or effs[:1],
                          key=f"dz_eff_{design}")
    control = None
    if method == "dunnett" and show:
        levs = doe.levels(a.data[next(t.cols for t in a.terms if t.name == show[0])[0]])
        control = st.selectbox(tr("Control level", "مستوى الشاهد"), levs, key="dz_ctrl")
    for e in show:
        s = doe.effect_means(a, e, method, alpha, control)
        seps[e] = s
        st.markdown(f"**{e}** — " + tr(f"error used: {s['error']} (MS = {s['mse']:.5g}, df = {int(s['df'])})",
                                        f"الخطأ المستخدم: {_disp(pd.DataFrame({'x': [s['error']]}))['x'].iat[0]} (متوسط المربعات = {s['mse']:.5g}، د.ح = {int(s['df'])})"))
        c1, c2 = st.columns([1, 1.2])
        with c1:
            _table(s["means"], 4)
            crit = s["critical"]
            if method in ("duncan", "snk") and isinstance(s["msd"], np.ndarray):
                st.caption(tr("Critical ranges (p = 2…k): ", "المدى الحرج (p = 2…k): ") + ", ".join(f"{v:.4f}" for v in s["msd"]))
            elif np.isfinite(s.get("msd", np.nan)):
                st.caption(tr(f"Critical value = {float(crit):.4f} · minimum significant difference = {s['msd']:.4f}",
                              f"القيمة الحرجة = {float(crit):.4f} · أقل فرق معنوي = {s['msd']:.4f}"))
            if method == "dunnett":
                _table(s["pairs"], 4)
        with c2:
            if method != "dunnett":
                _letters_chart(s, e, f"dz_bar_{e}")
        if method != "dunnett":
            with st.expander(tr("All pairwise comparisons", "كل المقارنات الثنائية"), expanded=False):
                _table(s["pairs"], 4)
    twoway = None
    fac2 = [t.name for t in a.terms if not t.is_error and t.name.count(":") == 1 and t.name in a.effect_error]
    if fac2 and method != "dunnett":
        st.markdown("#### " + tr("Interaction", "التفاعل"))
        it = st.selectbox(tr("Two-factor interaction", "التفاعل الثنائي"), fac2, key="dz_it")
        A, B = it.split(":")
        twoway = doe.two_way_table(a, A, B, method, alpha, tr("Mean", "متوسط"))
        st.caption(tr("Thesis table: combination means with letters (comparisons of all combinations), marginal means with their own letters.",
                      "جدول الرسالة: متوسطات التوليفات بحروفها (مقارنة كل التوليفات)، والمتوسطات الهامشية بحروفها."))
        _table(twoway, 3)
        cm = a.data.groupby([A, B])[a.y].mean().reset_index()
        fig = go.Figure()
        for i, lev in enumerate(doe.levels(cm[B])):
            g = cm[cm[B] == lev].set_index(A).loc[[x for x in doe.levels(a.data[A]) if x in set(cm[A])]].reset_index()
            fig.add_trace(go.Scatter(x=g[A].astype(str), y=g[a.y], mode="lines+markers", name=f"{B} = {lev}", line=dict(color=PAL[i % len(PAL)])))
        ch.style_academic(fig, height=380, x_title=A, y_title=a.y, legend="bottom", rtl=is_ar())
        _chart(fig, "dz_int", "interaction_plot")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**" + tr(f"Effect of {B} within each level of {A}", f"أثر {B} داخل كل مستوى من {A}") + "**")
            _table(doe.simple_effects(a, A, B, tr("level", "مستوى")), 4)
        with c2:
            st.markdown("**" + tr(f"Effect of {A} within each level of {B}", f"أثر {A} داخل كل مستوى من {B}") + "**")
            _table(doe.simple_effects(a, B, A, tr("level", "مستوى")), 4)
        if design in ("split_rcbd", "split_crd"):
            st.markdown("**" + tr("Standard errors of differences for the split plot (Gomez & Gomez 1984)", "الأخطاء المعيارية للفروق في القطع المنشقة (Gomez & Gomez 1984)") + "**")
            _table(doe.split_plot_sed(a), 4)
            _explain(guided, "Main-plot means at the same or different sub-plot levels combine both errors with a weighted t (Cochran-Cox).",
                     "مقارنة القطع الرئيسية عند مستوى شقي واحد أو مختلف تجمع الخطأين بقيمة t موزونة (كوكران-كوكس).")
    trend_tab = None
    numeric_effs = [e for e in effs if ":" not in e and pd.to_numeric(a.data[next(t.cols for t in a.terms if t.name == e)[0]], errors="coerce").notna().all()
                    and a.data[next(t.cols for t in a.terms if t.name == e)[0]].nunique() >= 3]
    with st.expander(tr("📈 Orthogonal contrasts and trends", "📈 المقارنات المتعامدة والاتجاهات"), expanded=bool(numeric_effs)):
        if numeric_effs:
            ne = st.selectbox(tr("Quantitative factor (rates, doses)", "عامل كمي (معدلات، جرعات)"), numeric_effs, key="dz_tr_e")
            trend_tab = doe.trend(a, ne)
            _table(trend_tab, 4)
            sig = trend_tab[trend_tab["p-value"] <= alpha]["Contrast"].tolist()
            insight(tr(f"Significant components of the {ne} response: {', '.join(sig) or 'none'}. A significant quadratic term means a peak or plateau "
                       "— estimate the optimum rate in the Applied Economics lab (yield response).",
                       f"المكونات المعنوية لاستجابة {ne}: {'، '.join(_disp(pd.DataFrame({'x': sig}))['x']) if sig else 'لا يوجد'}. الحد التربيعي المعنوي يعني "
                       "قمة أو هضبة — قدِّر المعدل الأمثل في مختبر الاقتصاد التطبيقي (استجابة المحصول)."))
        ce = st.selectbox(tr("Custom contrast on", "مقارنة مخصصة على"), [e for e in effs if e in a.effect_error], key="dz_ce")
        levs = doe.levels(doe._labels(a.data, next(t.cols for t in a.terms if t.name == ce)))
        st.caption(tr("Levels in order: ", "المستويات بالترتيب: ") + " | ".join(map(str, levs)))
        txt = st.text_input(tr("Coefficients (one per level, summing to 0), e.g. 4,-1,-1,-1,-1", "المعاملات (واحد لكل مستوى، مجموعها صفر)، مثل 4,-1,-1,-1,-1"),
                            key="dz_cc")
        if txt:
            try:
                cf = [float(x) for x in txt.replace("،", ",").split(",")]
                if len(cf) != len(levs) or abs(sum(cf)) > 1e-9:
                    st.warning(tr("Give one coefficient per level, summing to zero.", "أعطِ معاملاً لكل مستوى، مجموعها صفر."))
                else:
                    _table(doe.contrasts(a, ce, {txt: cf}), 4)
            except ValueError:
                st.warning(tr("Use numbers separated by commas.", "استخدم أرقاماً مفصولة بفواصل."))
    text = dr.interpret(a, seps, alpha, asum, _lang())
    insight(text.replace("\n", "<br>"))
    txt, refs = dr.methodology(design, method, alpha, trans, _lang())
    with st.expander(tr("📝 Methodology paragraph & references", "📝 فقرة المنهجية والمراجع"), expanded=False):
        st.text_area("m", txt, height=170, key="dz_meth", label_visibility="collapsed")
        st.markdown("\n".join(f"- {x}" for x in refs))
    sheets = {"ANOVA": a.table, "Assumptions": asum}
    for e, s in seps.items():
        sheets[f"Means {e}"[:31]] = s["means"]
    if twoway is not None:
        sheets["Two-way table"] = twoway
    if trend_tab is not None:
        sheets["Trend"] = trend_tab
    c1, c2 = st.columns(2)
    with c1:
        excel_download(sheets, "experiment_analysis.xlsx", key="dz_xl")
    with c2:
        sec = [("h", tr("Methodology", "المنهجية")), ("p", txt), ("h", tr("Analysis of variance", "تحليل التباين")), ("table", _fmt(a.table))]
        for e, s in seps.items():
            sec += [("h", tr(f"Means of {e}", f"متوسطات {e}")), ("table", _fmt(s["means"]))]
        if twoway is not None:
            sec += [("h", tr("Two-way table", "الجدول الثنائي")), ("table", twoway.astype(str))]
        sec += [("h", tr("Interpretation", "التفسير")), ("bullets", [x.lstrip("• ") for x in text.split("\n")]), ("h", tr("References", "المراجع")), ("bullets", refs)]
        st.download_button(tr("⬇️ Word report", "⬇️ تقرير Word"), rp.to_docx(sec, tr("Analysis of the experiment", "تحليل التجربة"), is_ar()),
                           "experiment_analysis.docx", key="dz_docx")
    _code(dr.code(design, y, {k: v for k, v in f.items() if v}, method), "dz_code")


def _fmt(t):
    out = t.copy()
    for c in out.columns:
        if c == "p-value":
            out[c] = out[c].map(lambda v: _fp(v) if isinstance(v, (float, np.floating)) else v)
        elif pd.api.types.is_float_dtype(out[c]):
            out[c] = out[c].map(lambda v: "" if pd.isna(v) else f"{v:.4f}")
    return out.astype(str).replace("nan", "")


def _nonparametric(a, design):
    from analytics import inferential as inf
    if design == "crd":
        T = a.factors["treatment"]
        groups = [g[a.y].to_numpy(float) for _, g in a.data.groupby(T)]
        if len(groups) < 3 or min(len(x) for x in groups) < 2:
            return None
        res = inf.kruskal_wallis(groups)
        return tr(f"Non-parametric alternative (Kruskal-Wallis): H = {res.statistic:.3f}, p = {_fp(res.p)}.",
                  f"البديل اللامعلمي (كروسكال-واليس): H = {res.statistic:.3f}، p = {_fp(res.p)}.")
    if design == "rcbd":
        piv = a.data.pivot_table(index=a.factors["block"], columns=a.factors["treatment"], values=a.y)
        if piv.isna().any().any() or piv.shape[1] < 3 or piv.shape[0] < 2:
            return None
        res = inf.friedman(piv)
        return tr(f"Non-parametric alternative (Friedman): χ² = {res.statistic:.3f}, p = {_fp(res.p)}.",
                  f"البديل اللامعلمي (فريدمان): كاي² = {res.statistic:.3f}، p = {_fp(res.p)}.")
    return None


# ---------------------------------------------------------- combined analysis
def _combined(guided):
    if not has_data():
        st.info(tr("Load a multi-location / multi-season trial, or try the demo:", "حمِّل تجربة متعددة المواقع / المواسم، أو جرّب البيانات التجريبية:"))
        _demo_buttons("dc0")
        return
    df = get_memory()
    _explain(guided, "Use one row per plot with an environment column (location, season or location × season), a block column and the treatment. "
                     "The analysis runs each environment separately, tests the homogeneity of their errors, then combines them.",
             "استخدم صفاً لكل قطعة مع عمود للبيئة (الموقع أو الموسم أو الموقع × الموسم) وعمود للقطاع وعمود للمعاملة. يحلل البرنامج كل بيئة منفردة "
             "ويختبر تجانس أخطائها ثم يجمعها.")
    y, f = _roles(df, "combined", "dc")
    if not f or any(v is None for v in f.values()):
        return
    c1, c2, c3 = st.columns(3)
    rnd = c1.radio(tr("Environments are", "البيئات"), ["random", "fixed"], horizontal=True, key="dc_rnd",
                   format_func=lambda r: tr("random (a sample of sites/years)", "عشوائية (عينة من المواقع/السنوات)") if r == "random" else tr("fixed (these sites only)", "ثابتة (هذه المواقع فقط)"))
    method = c2.selectbox(tr("Mean separation", "مقارنة المتوسطات"), [m for m in doe.METHODS if m != "dunnett"], key="dc_meth", format_func=lambda m: _t(doe.METHODS[m]))
    alpha = c3.selectbox(tr("Significance level", "مستوى المعنوية"), [0.05, 0.01], key="dc_alpha")
    E, R, T = f["env"], f["block"], f["treatment"]
    h = doe.env_homogeneity(df, y, E, R, T)
    st.markdown("#### " + tr("Separate analyses per environment", "التحليلات المنفردة لكل بيئة"))
    _table(h["table"], 4)
    ok = h["p-value"] > alpha
    st.caption(tr(f"Bartlett's test of error homogeneity: χ² = {h['bartlett']:.3f}, p = {_fp(h['p-value'])}; largest / smallest MSE = {h['ratio']:.2f}.",
                  f"اختبار بارتلت لتجانس الأخطاء: كاي² = {h['bartlett']:.3f}، p = {_fp(h['p-value'])}؛ نسبة أكبر إلى أصغر متوسط مربعات خطأ = {h['ratio']:.2f}."))
    (st.success if ok else st.warning)(tr("Error variances are homogeneous: the combined analysis is valid." if ok else
                                          "Error variances are heterogeneous: interpret the combined F tests with caution (or analyse environments separately / weight by 1/MSE).",
                                          "تباينات الخطأ متجانسة: التحليل التجميعي صالح." if ok else
                                          "تباينات الخطأ غير متجانسة: فسِّر اختبارات F التجميعية بحذر (أو حلِّل البيئات منفردة / رجِّح بمقلوب متوسط مربعات الخطأ)."))
    a = doe.analyse(df, y, "combined", f, env_random=(rnd == "random"))
    st.markdown("#### " + tr("Combined analysis of variance", "تحليل التباين التجميعي"))
    _table(a.table, 4)
    st.caption(f"CV = {100 * np.sqrt(a.errors['Residual'][0]) / a.mean:.2f}% · " +
               tr(f"{T} tested against {'the ' + E + ' × ' + T + ' interaction' if rnd == 'random' else 'the pooled error'}.",
                  f"اختُبرت {T} مقابل {'تفاعل ' + E + ' × ' + T if rnd == 'random' else 'الخطأ المجمع'}."))
    s = doe.effect_means(a, T, method, alpha)
    c1, c2 = st.columns([1, 1.2])
    with c1:
        st.markdown("**" + tr(f"{T} means over all environments", f"متوسطات {T} عبر كل البيئات") + "**")
        _table(s["means"], 4)
    with c2:
        _letters_chart(s, T, "dc_bar")
    st.markdown("#### " + tr(f"{T} × {E} means", f"متوسطات {T} × {E}"))
    piv = df.pivot_table(index=T, columns=E, values=y, aggfunc="mean")
    piv[tr("Mean", "المتوسط")] = piv.mean(1)
    st.dataframe(piv.round(3), width="stretch")
    fig = go.Figure()
    for i, (g, row) in enumerate(piv.drop(columns=piv.columns[-1]).iterrows()):
        fig.add_trace(go.Scatter(x=[str(c) for c in row.index], y=row.values, mode="lines+markers", name=str(g), line=dict(color=PAL[i % len(PAL)])))
    ch.style_academic(fig, height=400, x_title=E, y_title=y, legend="bottom", rtl=is_ar())
    _chart(fig, "dc_gxe", "gxe_plot")
    gxe = a.table.set_index("Source").loc[f"{E}:{T}"]
    insight(tr(f"The {T} × {E} interaction is " + ("significant" if gxe["p-value"] <= alpha else "not significant") + f" (p = {_fp(gxe['p-value'])}): " +
               ("rankings change across environments — recommend genotypes per environment or study stability (AMMI / GGE, next release)."
                if gxe["p-value"] <= alpha else "the ranking of the treatments is consistent, so the overall means can be recommended."),
               f"تفاعل {T} × {E} " + ("معنوي" if gxe["p-value"] <= alpha else "غير معنوي") + f" (p = {_fp(gxe['p-value'])}): " +
               ("يتغير ترتيب المعاملات بين البيئات — أوصِ بأصناف لكل بيئة أو ادرس الثبات (AMMI / GGE، الإصدار القادم)."
                if gxe["p-value"] <= alpha else "ترتيب المعاملات ثابت، فيمكن التوصية بالمتوسطات العامة.")))
    txt, refs = dr.methodology("combined", method, alpha, "none", _lang())
    with st.expander(tr("📝 Methodology paragraph & references", "📝 فقرة المنهجية والمراجع"), expanded=False):
        st.text_area("m", txt, height=150, key="dc_meth_t", label_visibility="collapsed")
        st.markdown("\n".join(f"- {x}" for x in refs))
    excel_download({"Per environment": h["table"], "Combined ANOVA": a.table, "Means": s["means"], "GxE means": piv.reset_index()}, "combined_analysis.xlsx", key="dc_xl")
    _code(dr.code("combined", y, f, method), "dc_code")
