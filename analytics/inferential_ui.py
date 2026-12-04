# ==========================================
# Aetheris Research - Inferential Statistics Wing (UI)
# ==========================================

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analytics import charts as ch
from analytics import descriptive as ds
from analytics import inferential as inf
from analytics import manova as mvn
from analytics import plssem as pls
from analytics import power as pw
from analytics import sem as smd
from analytics import sem_report as smr
from core.memory import get_memory, has_data, active_name
from core.utils import guard, tr, is_ar, insight, csv_download

ITEM_AR = {"Test": "الاختبار", "Statistic": "الإحصاءة", "df": "درجات الحرية", "p-value": "القيمة الاحتمالية p",
           "Alternative": "الفرض البديل", "Estimate": "التقدير", "N": "حجم العينة"}
ALT = {"two-sided": ("Two-sided (≠)", "ذو طرفين (≠)"), "greater": ("One-sided (>)", "طرف واحد (>)"),
       "less": ("One-sided (<)", "طرف واحد (<)")}


# ==========================================================
# Shared helpers
# ==========================================================
def _lang():
    return "ar" if is_ar() else "en"


def _settings(key: str, alternative: bool = True):
    c1, c2 = st.columns(2)
    with c1:
        alpha = st.select_slider(tr("Significance level α", "مستوى المعنوية α"), [0.01, 0.05, 0.10], 0.05,
                                 key=f"{key}_alpha")
    alt = "two-sided"
    if alternative:
        with c2:
            alt = st.selectbox(tr("Alternative hypothesis", "الفرض البديل"), list(ALT), key=f"{key}_alt",
                               format_func=lambda a: ALT[a][1 if is_ar() else 0])
    return alpha, alt


def show_result(res: inf.TestResult, alpha: float, key: str, context: str = ""):
    lang = _lang()
    frame = res.to_frame()
    if lang == "ar":
        frame["Item"] = frame["Item"].map(lambda i: ITEM_AR.get(i, i))
        frame.loc[0, "Value"] = res.test_ar
        frame.columns = ["البند", "القيمة"]
    st.dataframe(frame, width="stretch", hide_index=True)
    insight(res.interpret(alpha, lang, context))
    st.caption(tr("APA-style report (copy into your paper):", "صيغة التقرير بنمط APA (انسخها إلى بحثك):"))
    st.code(res.apa(), language=None)
    csv_download(frame, f"{key}_result.csv", key=f"{key}_dl")


def _group_data(df, key, min_levels=2, max_levels=None):
    """Pick a numeric outcome and a grouping factor; return (outcome, factor, levels, list of arrays)."""
    num, cat = ds.analysis_columns(df), ds.categorical_columns(df)
    if not num or not cat:
        st.info(tr("Needs a numeric outcome and a categorical grouping variable.",
                   "يتطلب متغيراً تابعاً رقمياً ومتغيراً نوعياً للتجميع."))
        return None
    c1, c2 = st.columns(2)
    with c1:
        y = st.selectbox(tr("Outcome (numeric)", "المتغير التابع (رقمي)"), num, key=f"{key}_y")
    with c2:
        g = st.selectbox(tr("Grouping factor", "متغير التجميع (العامل)"), [c for c in cat if c != y], key=f"{key}_g")
    if g is None:
        return None
    levels = sorted(df[g].dropna().astype(str).unique().tolist())
    default = levels[:max_levels] if max_levels else levels
    chosen = st.multiselect(tr("Groups to compare", "المجموعات المراد مقارنتها"), levels, default=default,
                            key=f"{key}_lv", max_selections=max_levels)
    if len(chosen) < min_levels:
        st.warning(tr(f"Select at least {min_levels} groups.", f"اختر {min_levels} مجموعات على الأقل."))
        return None
    gs = df[g].astype(str)
    arrays = [pd.to_numeric(df.loc[gs == lv, y], errors="coerce").dropna().to_numpy(float) for lv in chosen]
    if any(a.size < 2 for a in arrays):
        st.warning(tr("Each group needs at least 2 observations.", "كل مجموعة تحتاج مشاهدتين على الأقل."))
        return None
    return y, g, chosen, arrays


def _group_summary(names, arrays):
    rows = []
    for n, a in zip(names, arrays):
        m, lo, hi = inf.ci_mean(a)
        rows.append({tr("Group", "المجموعة"): n, "n": a.size, tr("Mean", "المتوسط"): m,
                     tr("SD", "الانحراف المعياري"): a.std(ddof=1), tr("Median", "الوسيط"): np.median(a),
                     tr("95% CI low", "حد الثقة الأدنى"): lo, tr("95% CI high", "حد الثقة الأعلى"): hi})
    st.dataframe(pd.DataFrame(rows).round(4), width="stretch", hide_index=True)


def _assumptions(arrays, names, alpha):
    a = inf.check_assumptions(arrays, alpha)
    rows = [{tr("Group", "المجموعة"): n, "Shapiro-Wilk p": p,
             tr("Normal?", "طبيعي؟"): "—" if pd.isna(p) else ("✅" if p > alpha else "❌")}
            for n, p in zip(names, a["normality_p"])]
    with st.expander(tr("🩺 Assumption checks", "🩺 فحص الافتراضات"), expanded=False):
        st.dataframe(pd.DataFrame(rows).round(4), width="stretch", hide_index=True)
        st.write(f"Levene p = {a['levene_p']:.4f} · Brown-Forsythe p = {a['brown_forsythe_p']:.4f}")
        st.caption(tr("Normality matters less when every group has n ≥ 30 (central limit theorem). "
                      "Brown-Forsythe is the robust test of equal variances.",
                      "تقل أهمية شرط الطبيعية عندما يكون حجم كل مجموعة 30 أو أكثر (نظرية النهاية المركزية). "
                      "واختبار براون-فورسايث هو الاختبار المتين لتجانس التباين."))
    return a


def _means_plot(names, arrays, title, letters=None, key: str = "means"):
    """Mean ± 95% CI with raw points — the figure reviewers expect next to ANOVA/t-test results."""
    fig = go.Figure()
    pal = ch.PALETTES["academic"]
    for i, (n, a) in enumerate(zip(names, arrays)):
        jitter = np.random.default_rng(i).uniform(-0.12, 0.12, a.size)
        fig.add_trace(go.Scatter(x=np.full(a.size, i) + jitter, y=a, mode="markers", showlegend=False,
                                 marker=dict(color=pal[i % len(pal)], size=5, opacity=0.35)))
        m, lo, hi = inf.ci_mean(a)
        fig.add_trace(go.Scatter(x=[i], y=[m], mode="markers", showlegend=False,
                                 marker=dict(color="#111", size=11, symbol="diamond"),
                                 error_y=dict(type="data", symmetric=False, array=[hi - m], arrayminus=[m - lo],
                                              thickness=2, width=10, color="#111")))
        if letters:
            fig.add_annotation(x=i, y=max(a.max(), hi), text=f"<b>{letters.get(n, '')}</b>", showarrow=False,
                               yshift=16, font=dict(size=15))
    fig.update_xaxes(tickvals=list(range(len(names))), ticktext=names)
    ch.style_academic(fig, title=title, y_title=None, height=440, legend="none", rtl=is_ar())
    st.plotly_chart(fig, config=ch.plotly_export_config("png", 3, "means_ci"), key=f"{key}_means_chart")
    st.caption(tr("◆ mean with 95% confidence interval; dots = observations.",
                  "◆ المتوسط مع فترة الثقة 95%؛ والنقاط هي المشاهدات الفعلية."))


# ==========================================================
# Main entry
# ==========================================================
def render_inferential():
    data_ok = has_data()
    df = get_memory() if data_ok else None
    if data_ok:
        st.caption(tr(f"Active dataset: **{active_name()}** — {df.shape[0]} rows",
                      f"البيانات النشطة: **{active_name()}** — {df.shape[0]} صف"))
    else:
        st.info(tr("No data loaded — the Power & sample-size tools work without data. "
                   "Load data (or the demo dataset on Home) for the other tools.",
                   "لا توجد بيانات محمّلة، لكن أدوات القوة وحجم العينة تعمل بدونها. "
                   "حمّل بيانات (أو البيانات التجريبية من الصفحة الرئيسية) لاستخدام بقية الأدوات."))

    labels = [tr("🧭 Test Advisor", "🧭 مستشار الاختبارات"), tr("📏 One sample", "📏 عينة واحدة"),
              tr("⚖️ Two groups", "⚖️ مجموعتان"), tr("📊 Several groups (ANOVA)", "📊 عدة مجموعات (ANOVA)"),
              tr("🔗 Association", "🔗 العلاقة والاستقلال"), tr("🎯 Confidence intervals", "🎯 فترات الثقة"),
              tr("⚡ Power & sample size", "⚡ القوة وحجم العينة"),
              tr("🧬 MANOVA & MANCOVA", "🧬 تحليل التباين والتغاير المتعدد"),
              tr("🕸️ SEM & path analysis", "🕸️ المعادلات البنائية وتحليل المسار")]
    tabs = st.tabs(labels)
    with tabs[6], guard():
        _power_tab()
    if not data_ok:
        return
    with tabs[7], guard():
        _manova_tab(df)
    with tabs[8], guard():
        _sem_tab(df)
    with tabs[0], guard():
        _advisor_tab(df)
    with tabs[1], guard():
        _one_sample_tab(df)
    with tabs[2], guard():
        _two_groups_tab(df)
    with tabs[3], guard():
        _k_groups_tab(df)
    with tabs[4], guard():
        _association_tab(df)
    with tabs[5], guard():
        _ci_tab(df)


# ==========================================================
# 0. Test Advisor
# ==========================================================
def _advisor_tab(df):
    lang = _lang()
    st.markdown(tr("Answer three questions; the advisor checks the assumptions on **your data** and runs the right test.",
                   "أجب عن ثلاثة أسئلة، وسيفحص المستشار الافتراضات على **بياناتك** ثم يطبّق الاختبار المناسب."))
    goal = st.radio(tr("1. What is your research question?", "1. ما سؤالك البحثي؟"),
                    ["compare", "relationship", "one_sample"], key="adv_goal",
                    format_func=lambda g: {
                        "compare": tr("Are there differences between groups / conditions?", "هل توجد فروق بين مجموعات أو حالات؟"),
                        "relationship": tr("Is there a relationship between two variables?", "هل توجد علاقة بين متغيرين؟"),
                        "one_sample": tr("Does my sample differ from a known / target value?", "هل تختلف عينتي عن قيمة معلومة أو مستهدفة؟"),
                    }[g])
    alpha = st.select_slider(tr("Significance level α", "مستوى المعنوية α"), [0.01, 0.05, 0.10], 0.05, key="adv_alpha")
    num, cat = ds.analysis_columns(df), ds.categorical_columns(df)

    if goal == "one_sample":
        y = st.selectbox(tr("2. Variable", "2. المتغير"), num, key="adv_os_y")
        mu = st.number_input(tr("3. Test value (μ₀)", "3. القيمة المرجعية (μ₀)"), value=0.0, key="adv_os_mu", format="%.4f")
        x = pd.to_numeric(df[y], errors="coerce").dropna()
        a = inf.check_assumptions([x], alpha)
        key, en, ar = inf.recommend("one_sample", normal=a["normal"], large=a["large_samples"])
        _advisor_verdict(en, ar, a)
        res = inf.one_sample_t(x, mu) if key == "t1" else inf.wilcoxon_one_sample(x, mu)
        show_result(res, alpha, "adv")
        return

    if goal == "relationship":
        kind = st.radio(tr("2. Type of variables", "2. نوع المتغيرين"), ["numeric", "categorical"], horizontal=True,
                        key="adv_rel_kind", format_func=lambda k: tr("Both numeric / ordinal", "رقميان أو ترتيبيان")
                        if k == "numeric" else tr("Both categorical", "نوعيان"))
        if kind == "categorical":
            if len(cat) < 2:
                st.info(tr("Need two categorical variables.", "يلزم متغيران نوعيان."))
                return
            c1, c2 = st.columns(2)
            a_ = c1.selectbox(tr("3. Variable A", "3. المتغير الأول"), cat, key="adv_ca")
            b_ = c2.selectbox(tr("Variable B", "المتغير الثاني"), [c for c in cat if c != a_], key="adv_cb")
            _advisor_verdict("Two categorical variables → χ² test of independence.",
                             "متغيران نوعيان، لذا نستخدم اختبار كاي² للاستقلال.", None)
            res, ct, resid = inf.chi2_independence(df, a_, b_)
            st.dataframe(ct, width="stretch")
            show_result(res, alpha, "adv")
            return
        c1, c2 = st.columns(2)
        x_ = c1.selectbox(tr("3. Variable X", "3. المتغير X"), num, key="adv_rx")
        y_ = c2.selectbox(tr("Variable Y", "المتغير Y"), [c for c in num if c != x_], key="adv_ry")
        pair = df[[x_, y_]].apply(pd.to_numeric, errors="coerce").dropna()
        a = inf.check_assumptions([pair[x_], pair[y_]], alpha)
        key, en, ar = inf.recommend("relationship", outcome="numeric", normal=a["normal"], large=a["large_samples"])
        _advisor_verdict(en, ar, a)
        res = inf.correlation_test(pair[x_], pair[y_], "pearson" if key == "pearson" else "spearman")
        show_result(res, alpha, "adv")
        return

    # compare
    design = st.radio(tr("2. Design", "2. تصميم الدراسة"), ["independent", "paired"], horizontal=True, key="adv_design",
                      format_func=lambda d: tr("Independent groups (different units)", "مجموعات مستقلة (وحدات مختلفة)")
                      if d == "independent" else tr("Repeated / paired (same units measured more than once)",
                                                     "قياسات متكررة أو مرتبطة (نفس الوحدات قيست أكثر من مرة)"))
    if design == "paired":
        cols = st.multiselect(tr("3. Columns holding the repeated measurements (2 or more)",
                                 "3. الأعمدة التي تحتوي القياسات المتكررة (2 أو أكثر)"), num, default=num[:2], key="adv_pcols")
        if len(cols) < 2:
            return
        wide = df[cols].apply(pd.to_numeric, errors="coerce").dropna()
        diffs = [wide[cols[0]] - wide[cols[1]]] if len(cols) == 2 else [wide[c] for c in cols]
        a = inf.check_assumptions(diffs, alpha)
        key, en, ar = inf.recommend("compare", len(cols), True, "numeric", a["normal"], True, a["large_samples"])
        _advisor_verdict(en, ar, a)
        res = {"tpaired": lambda: inf.t_paired(wide[cols[0]], wide[cols[1]]),
               "wilcoxon_paired": lambda: inf.wilcoxon_paired(wide[cols[0]], wide[cols[1]]),
               "rm_anova": lambda: inf.rm_anova(wide), "friedman": lambda: inf.friedman(wide)}[key]()
        show_result(res, alpha, "adv")
        return

    picked = _group_data(df, "adv")
    if not picked:
        return
    y, g, names, arrays = picked
    a = _assumptions(arrays, names, alpha)
    key, en, ar = inf.recommend("compare", len(arrays), False, "numeric", a["normal"], a["equal_var"], a["large_samples"])
    _advisor_verdict(en, ar, a)
    _group_summary(names, arrays)
    runners = {
        "t_student": lambda: inf.t_independent(*arrays, equal_var=True),
        "t_welch": lambda: inf.t_independent(*arrays, equal_var=False),
        "mwu": lambda: inf.mann_whitney(*arrays),
        "anova": lambda: inf.anova_oneway(arrays),
        "welch_anova": lambda: inf.welch_anova(arrays),
        "kruskal": lambda: inf.kruskal_wallis(arrays),
    }
    res = runners[key]()
    show_result(res, alpha, "adv", context=f"{y} ~ {g}")
    if len(arrays) > 2 and res.p < alpha:
        st.markdown("**" + tr("Post-hoc comparisons", "المقارنات البعدية") + "**")
        ph = {"anova": lambda: inf.posthoc_tukey(arrays, names),
              "welch_anova": lambda: inf.posthoc_games_howell(arrays, names),
              "kruskal": lambda: inf.posthoc_dunn(arrays, names, "holm")}[key]()
        st.dataframe(ph.round(4), width="stretch", hide_index=True)
        letters = inf.compact_letters(ph, names, [np.median(x) if key == "kruskal" else x.mean() for x in arrays], alpha)
        _means_plot(names, arrays, f"{y} — {g}", letters, key="adv_ph")
    else:
        _means_plot(names, arrays, f"{y} — {g}", key="adv")


def _advisor_verdict(en, ar, a):
    msg = tr(f"✅ Recommended: {en}", f"✅ الاختبار المقترح: {ar}")
    if a is not None:
        norm = tr("normality satisfied", "شرط الطبيعية متحقق") if a["normal"] else (
            tr("normality not satisfied but n ≥ 30 in every group", "شرط الطبيعية غير متحقق لكن n ≥ 30 في كل مجموعة")
            if a["large_samples"] else tr("normality not satisfied", "شرط الطبيعية غير متحقق"))
        msg += f"  \n<small>{norm}" + (
            "" if pd.isna(a.get("brown_forsythe_p", np.nan)) else
            f" · {tr('equal variances', 'تجانس التباين')}: {'✅' if a['equal_var'] else '❌'} "
            f"(Brown-Forsythe p = {a['brown_forsythe_p']:.3f})") + "</small>"
    insight(msg)


# ==========================================================
# 1. One sample
# ==========================================================
def _one_sample_tab(df):
    test = st.selectbox(tr("Test", "الاختبار"), ["t", "wilcoxon", "sign", "prop", "gof", "var"], key="os_test",
                        format_func=lambda k: {
                            "t": tr("One-sample t-test (mean)", "اختبار t لعينة واحدة (المتوسط)"),
                            "wilcoxon": tr("Wilcoxon signed-rank (median, non-parametric)", "ويلكوكسون للرتب (الوسيط، لامعلمي)"),
                            "sign": tr("Sign test (median, minimal assumptions)", "اختبار الإشارة (الوسيط، أقل الافتراضات)"),
                            "prop": tr("Binomial test for a proportion", "اختبار ذي الحدين لنسبة"),
                            "gof": tr("χ² goodness of fit (distribution of categories)", "كاي² لجودة التوفيق (توزيع الفئات)"),
                            "var": tr("χ² test for a variance", "اختبار كاي² للتباين"),
                        }[k])
    alpha, alt = _settings("os", alternative=test not in ("gof",))
    num, cat = ds.analysis_columns(df), ds.categorical_columns(df)
    if test in ("t", "wilcoxon", "sign", "var"):
        y = st.selectbox(tr("Variable", "المتغير"), num, key="os_y")
        label = tr("Hypothesised variance σ₀²", "التباين المفترض σ₀²") if test == "var" else tr("Test value (μ₀)", "القيمة المرجعية (μ₀)")
        mu = st.number_input(label, value=1.0 if test == "var" else 0.0, key=f"os_mu_{test}", format="%.4f")
        x = df[y]
        res = {"t": lambda: inf.one_sample_t(x, mu, alt), "wilcoxon": lambda: inf.wilcoxon_one_sample(x, mu, alt),
               "sign": lambda: inf.sign_test(x, mu, alt), "var": lambda: inf.variance_test_one(x, mu, alt)}[test]()
        show_result(res, alpha, "os")
    elif test == "prop":
        if not cat:
            st.info(tr("No categorical variable.", "لا يوجد متغير نوعي."))
            return
        v = st.selectbox(tr("Variable", "المتغير"), cat, key="os_pv")
        lv = st.selectbox(tr("'Success' category", "فئة «النجاح»"), sorted(df[v].dropna().astype(str).unique()), key="os_plv")
        p0 = st.number_input(tr("Hypothesised proportion p₀", "النسبة المفترضة p₀"), 0.0, 1.0, 0.5, key="os_p0")
        s = df[v].dropna().astype(str)
        show_result(inf.one_proportion(int((s == lv).sum()), int(s.size), p0, alt), alpha, "os")
    else:
        if not cat:
            st.info(tr("No categorical variable.", "لا يوجد متغير نوعي."))
            return
        v = st.selectbox(tr("Variable", "المتغير"), cat, key="os_gv")
        counts = df[v].dropna().astype(str).value_counts().sort_index()
        st.caption(tr("Expected proportions (default: equal). Edit the 'expected' column:",
                      "النسب المتوقعة (الافتراضي: متساوية). عدّل عمود «المتوقع»:"))
        exp_df = pd.DataFrame({"category": counts.index, "observed": counts.values,
                               "expected": np.round(1 / len(counts), 4)})
        edited = st.data_editor(exp_df, disabled=["category", "observed"], key="os_gof_ed", hide_index=True) \
            if hasattr(st, "data_editor") else exp_df
        show_result(inf.chi2_goodness_of_fit(edited["observed"], edited["expected"]), alpha, "os")


# ==========================================================
# 2. Two groups
# ==========================================================
def _two_groups_tab(df):
    design = st.radio(tr("Design", "التصميم"), ["independent", "paired"], horizontal=True, key="tg_design",
                      format_func=lambda d: tr("Independent samples", "عينتان مستقلتان") if d == "independent"
                      else tr("Paired / related samples", "عينتان مرتبطتان (مزدوجتان)"))
    alpha, alt = _settings("tg")
    if design == "independent":
        picked = _group_data(df, "tg", 2, 2)
        if not picked:
            return
        y, g, names, (x1, x2) = picked
        _assumptions([x1, x2], names, alpha)
        _group_summary(names, [x1, x2])
        test = st.selectbox(tr("Test", "الاختبار"), ["welch", "student", "mwu", "ks", "var"], key="tg_test",
                            format_func=lambda k: {
                                "welch": tr("Welch's t-test (recommended default)", "اختبار ويلش t (الخيار الافتراضي الموصى به)"),
                                "student": tr("Student's t-test (equal variances)", "اختبار ستودنت t (تباينات متساوية)"),
                                "mwu": tr("Mann-Whitney U (non-parametric)", "مان-ويتني U (لامعلمي)"),
                                "ks": tr("Kolmogorov-Smirnov (whole distribution)", "كولموجوروف-سميرنوف (كامل التوزيع)"),
                                "var": tr("Tests of equal variances", "اختبارات تجانس التباين"),
                            }[k])
        if test == "var":
            vt = inf.variance_tests([x1, x2])
            vt = vt.drop(columns="Test") if is_ar() else vt.drop(columns="Test (AR)")
            st.dataframe(vt.round(4), width="stretch", hide_index=True)
        else:
            res = {"welch": lambda: inf.t_independent(x1, x2, False, alt),
                   "student": lambda: inf.t_independent(x1, x2, True, alt),
                   "mwu": lambda: inf.mann_whitney(x1, x2, alt), "ks": lambda: inf.ks_two_sample(x1, x2)}[test]()
            show_result(res, alpha, "tg", context=f"{names[0]} vs {names[1]}")
        _means_plot(names, [x1, x2], f"{y} — {g}", key="tg_ind")
        return

    num, cat = ds.analysis_columns(df), ds.categorical_columns(df)
    kind = st.radio(tr("Measurement", "نوع القياس"), ["numeric", "binary"], horizontal=True, key="tg_pkind",
                    format_func=lambda k: tr("Numeric (before / after)", "رقمي (قبل / بعد)") if k == "numeric"
                    else tr("Binary (yes / no)", "ثنائي (نعم / لا)"))
    pool = num if kind == "numeric" else cat
    if len(pool) < 2:
        st.info(tr("Need two columns of this type.", "يلزم عمودان من هذا النوع."))
        return
    c1, c2 = st.columns(2)
    a = c1.selectbox(tr("Measurement 1 (e.g. before)", "القياس الأول (مثلاً: قبل)"), pool, key="tg_pa")
    b = c2.selectbox(tr("Measurement 2 (e.g. after)", "القياس الثاني (مثلاً: بعد)"), [c for c in pool if c != a], key="tg_pb")
    if kind == "binary":
        show_result(inf.mcnemar(df[a], df[b]), alpha, "tg")
        return
    test = st.selectbox(tr("Test", "الاختبار"), ["t", "wilcoxon", "sign"], key="tg_ptest",
                        format_func=lambda k: {"t": tr("Paired t-test", "اختبار t للعينات المرتبطة"),
                                               "wilcoxon": tr("Wilcoxon signed-rank", "ويلكوكسون للرتب ذات الإشارة"),
                                               "sign": tr("Sign test", "اختبار الإشارة")}[k])
    pair = df[[a, b]].apply(pd.to_numeric, errors="coerce").dropna()
    _assumptions([pair[a] - pair[b]], [tr("Differences", "الفروق")], alpha)
    res = {"t": lambda: inf.t_paired(pair[a], pair[b], alt),
           "wilcoxon": lambda: inf.wilcoxon_paired(pair[a], pair[b], alt),
           "sign": lambda: inf.sign_test(pair[a] - pair[b], 0.0, alt)}[test]()
    show_result(res, alpha, "tg", context=f"{a} vs {b}")
    _means_plot([a, b], [pair[a].to_numpy(), pair[b].to_numpy()], f"{a} vs {b}", key="tg_paired")


# ==========================================================
# 3. Several groups
# ==========================================================
def _k_groups_tab(df):
    design = st.radio(tr("Design", "التصميم"), ["oneway", "twoway", "repeated"], horizontal=True, key="kg_design",
                      format_func=lambda d: {"oneway": tr("One factor", "عامل واحد"),
                                             "twoway": tr("Two factors (factorial)", "عاملان (تجربة عاملية)"),
                                             "repeated": tr("Repeated measures / blocks", "قياسات متكررة / قطاعات")}[d])
    alpha = st.select_slider(tr("Significance level α", "مستوى المعنوية α"), [0.01, 0.05, 0.10], 0.05, key="kg_alpha")

    if design == "oneway":
        picked = _group_data(df, "kg", 2)
        if not picked:
            return
        y, g, names, arrays = picked
        a = _assumptions(arrays, names, alpha)
        _group_summary(names, arrays)
        test = st.selectbox(tr("Omnibus test", "الاختبار الكلي"), ["anova", "welch", "kruskal", "median"],
                            index=0 if a["equal_var"] else 1, key="kg_test",
                            format_func=lambda k: {
                                "anova": tr("One-way ANOVA (equal variances)", "ANOVA أحادي (تباينات متساوية)"),
                                "welch": tr("Welch's ANOVA (unequal variances)", "ANOVA لويلش (تباينات غير متساوية)"),
                                "kruskal": tr("Kruskal-Wallis (non-parametric)", "كروسكال-واليس (لامعلمي)"),
                                "median": tr("Mood's median test", "اختبار الوسيط لمود")}[k])
        res = {"anova": lambda: inf.anova_oneway(arrays), "welch": lambda: inf.welch_anova(arrays),
               "kruskal": lambda: inf.kruskal_wallis(arrays), "median": lambda: inf.mood_median(arrays)}[test]()
        show_result(res, alpha, "kg", context=f"{y} ~ {g}")

        st.markdown("#### " + tr("Post-hoc multiple comparisons", "المقارنات البعدية المتعددة"))
        default_ph = {"anova": "tukey", "welch": "games", "kruskal": "dunn", "median": "dunn"}[test]
        opts = ["tukey", "games", "bonf_t", "dunn"]
        c1, c2 = st.columns(2)
        ph_kind = c1.selectbox(tr("Method", "الطريقة"), opts, index=opts.index(default_ph), key="kg_ph",
                               format_func=lambda k: {"tukey": "Tukey HSD", "games": "Games-Howell",
                                                      "bonf_t": tr("Pairwise t-tests (adjusted)", "اختبارات t ثنائية (مصححة)"),
                                                      "dunn": tr("Dunn (after Kruskal-Wallis)", "دن (بعد كروسكال-واليس)")}[k])
        adj = c2.selectbox(tr("p-value adjustment", "تصحيح القيم الاحتمالية"), list(inf.ADJUST_METHODS), key="kg_adj",
                           format_func=lambda m: inf.ADJUST_METHODS[m][1 if is_ar() else 0],
                           disabled=ph_kind in ("tukey", "games"))
        ph = {"tukey": lambda: inf.posthoc_tukey(arrays, names), "games": lambda: inf.posthoc_games_howell(arrays, names),
              "bonf_t": lambda: inf.posthoc_pairwise_t(arrays, names, adj),
              "dunn": lambda: inf.posthoc_dunn(arrays, names, adj)}[ph_kind]()
        ph["Sig."] = ph["p-adj"].map(inf.significance_marker)
        st.dataframe(ph.round(4), width="stretch", hide_index=True)
        csv_download(ph.round(4), "posthoc.csv", key="kg_ph_dl")
        centre = [np.median(x) for x in arrays] if ph_kind == "dunn" else [x.mean() for x in arrays]
        letters = inf.compact_letters(ph, names, centre, alpha)
        st.markdown(tr("**Compact letter display** (groups sharing a letter do not differ significantly): ",
                       "**الحروف الدالة** (المجموعات التي تشترك في حرف لا تختلف معنوياً): ")
                    + " · ".join(f"{n}: **{letters[n]}**" for n in names))
        _means_plot(names, arrays, f"{y} — {g}", letters, key="kg_oneway")
        return

    if design == "twoway":
        num, cat = ds.analysis_columns(df), ds.categorical_columns(df)
        if len(cat) < 2:
            st.info(tr("Needs two categorical factors.", "يتطلب عاملين نوعيين."))
            return
        c1, c2, c3 = st.columns(3)
        y = c1.selectbox(tr("Outcome", "المتغير التابع"), num, key="kg2_y")
        fa = c2.selectbox(tr("Factor A", "العامل A"), cat, key="kg2_a")
        fb = c3.selectbox(tr("Factor B", "العامل B"), [c for c in cat if c != fa], key="kg2_b")
        c1, c2 = st.columns(2)
        inter = c1.checkbox(tr("Include interaction A × B", "تضمين التفاعل A × B"), True, key="kg2_int")
        sst = c2.radio(tr("Sums of squares", "نوع مجموع المربعات"), [3, 2], horizontal=True, key="kg2_ss",
                       format_func=lambda t: tr("Type III (SPSS default)", "النوع الثالث (افتراضي SPSS)") if t == 3
                       else tr("Type II", "النوع الثاني"))
        table = inf.anova_twoway(df, y, fa, fb, inter, sst)
        st.dataframe(table.round(4), width="stretch", hide_index=True)
        csv_download(table.round(5), "two_way_anova.csv", key="kg2_dl")
        for _, r in table.dropna(subset=["F"]).iterrows():
            sig = r["p-value"] < alpha
            mag = inf.effect_magnitude(r["partial η²"], "eta2", _lang())
            insight(tr(f"<b>{r['Source']}</b>: F({r['df']:.0f}, {table.iloc[-1]['df']:.0f}) = {r['F']:.2f}, "
                       f"{inf.fmt_p(r['p-value'])}, partial η² = {r['partial η²']:.3f} ({mag}) — "
                       f"{'significant' if sig else 'not significant'}.",
                       f"<b>{r['Source']}</b>: F({r['df']:.0f}, {table.iloc[-1]['df']:.0f}) = {r['F']:.2f}، "
                       f"{inf.fmt_p(r['p-value'])}، مربع إيتا الجزئي = {r['partial η²']:.3f} (أثر {mag}) — "
                       f"{'دال' if sig else 'غير دال'} إحصائياً."))
        if inter and table.iloc[2]["p-value"] < alpha:
            st.warning(tr("The interaction is significant: interpret main effects with care, and compare simple effects.",
                          "التفاعل دال إحصائياً، لذا يجب تفسير الآثار الرئيسية بحذر ودراسة الآثار البسيطة."))
        means = df.groupby([fa, fb])[y].mean().reset_index()
        fig, _ = ch.build_chart("line", means.assign(**{fa: means[fa].astype(str)}), x=fa, y=y, color=fb, agg="mean")
        ch.style_academic(fig, title=tr("Interaction plot (cell means)", "رسم التفاعل (متوسطات الخلايا)"),
                          x_title=fa, y_title=y, height=430, rtl=is_ar())
        st.plotly_chart(fig, config=ch.plotly_export_config("png", 3, "interaction_plot"), key="kg2_interaction_chart")
        return

    # repeated measures
    num = ds.analysis_columns(df)
    kind = st.radio(tr("Outcome type", "نوع المتغير"), ["numeric", "binary"], horizontal=True, key="kg_rm_kind",
                    format_func=lambda k: tr("Numeric", "رقمي") if k == "numeric" else tr("Binary 0/1", "ثنائي 0/1"))
    cols = st.multiselect(tr("Columns = conditions / time points (each row = one subject)",
                             "الأعمدة = الحالات أو الفترات الزمنية (كل صف = وحدة واحدة)"), num, default=num[:3], key="kg_rm_cols")
    if len(cols) < 2:
        return
    wide = df[cols]
    if kind == "binary":
        show_result(inf.cochran_q(wide), alpha, "kg_rm")
        return
    test = st.radio(tr("Test", "الاختبار"), ["rm", "friedman"], horizontal=True, key="kg_rm_test",
                    format_func=lambda k: tr("Repeated-measures ANOVA", "ANOVA للقياسات المتكررة") if k == "rm"
                    else tr("Friedman (non-parametric)", "فريدمان (لامعلمي)"))
    show_result(inf.rm_anova(wide) if test == "rm" else inf.friedman(wide), alpha, "kg_rm")
    clean = wide.apply(pd.to_numeric, errors="coerce").dropna()
    _means_plot(cols, [clean[c].to_numpy() for c in cols], tr("Means across conditions", "المتوسطات عبر الحالات"), key="kg_rm")


# ==========================================================
# 4. Association
# ==========================================================
def _association_tab(df):
    kind = st.radio(tr("Analysis", "التحليل"), ["corr", "partial", "chi2"], horizontal=True, key="as_kind",
                    format_func=lambda k: {"corr": tr("Correlation test", "اختبار الارتباط"),
                                           "partial": tr("Partial correlation", "الارتباط الجزئي"),
                                           "chi2": tr("χ² independence / Fisher", "كاي² للاستقلال / فيشر")}[k])
    alpha, alt = _settings("as", alternative=kind == "corr")
    num, cat = ds.analysis_columns(df), ds.categorical_columns(df)
    if kind in ("corr", "partial"):
        c1, c2, c3 = st.columns(3)
        x = c1.selectbox("X", num, key="as_x")
        y = c2.selectbox("Y", [c for c in num if c != x], key="as_y")
        method = c3.selectbox(tr("Method", "الطريقة"), ["pearson", "spearman", "kendall"] if kind == "corr"
                              else ["pearson", "spearman"], key=f"as_m_{kind}")
        if kind == "corr":
            res = inf.correlation_test(df[x], df[y], method, alt)
        else:
            cov = st.multiselect(tr("Control variables", "متغيرات الضبط (المراد عزل أثرها)"),
                                 [c for c in num if c not in (x, y)], key="as_cov")
            if not cov:
                st.info(tr("Choose at least one control variable.", "اختر متغير ضبط واحداً على الأقل."))
                return
            try:
                res = inf.partial_correlation(df, x, y, cov, method)
            except ValueError as e:
                st.error(str(e))
                return
        show_result(res, alpha, "as", context=f"{x} — {y}")
        fig, _ = ch.build_chart("scatter", df, x=x, y=y)
        ch.style_academic(fig, title=f"{y} vs {x}", x_title=x, y_title=y, height=420, legend="none", rtl=is_ar())
        st.plotly_chart(fig, config=ch.plotly_export_config("png", 3, "scatter"), key="as_scatter_chart")
        return
    if len(cat) < 2:
        st.info(tr("Need two categorical variables.", "يلزم متغيران نوعيان."))
        return
    c1, c2 = st.columns(2)
    a = c1.selectbox(tr("Rows", "الصفوف"), cat, key="as_a")
    b = c2.selectbox(tr("Columns", "الأعمدة"), [c for c in cat if c != a], key="as_b")
    try:
        res, ct, resid = inf.chi2_independence(df, a, b)
    except ValueError as e:
        st.error(str(e))
        return
    st.markdown("**" + tr("Contingency table", "جدول التوافق") + "**")
    st.dataframe(ct, width="stretch")
    show_result(res, alpha, "as")
    st.markdown("**" + tr("Adjusted standardised residuals", "البواقي المعيارية المعدّلة") + "**")
    st.dataframe(resid.round(2).style.map(lambda v: "background-color:#fde2e1" if v > 1.96 else
                                          ("background-color:#dfe9f6" if v < -1.96 else "")), width="stretch")
    st.caption(tr("Cells with |residual| > 1.96 (shaded) drive the association: red = more than expected, blue = fewer.",
                  "الخلايا التي تزيد قيمة باقيها المطلق على 1.96 (المظللة) هي مصدر العلاقة: الأحمر أكثر من المتوقع والأزرق أقل."))


# ==========================================================
# 5. Confidence intervals
# ==========================================================
def _ci_tab(df):
    num, cat = ds.analysis_columns(df), ds.categorical_columns(df)
    conf = st.select_slider(tr("Confidence level", "مستوى الثقة"), [0.90, 0.95, 0.99], 0.95, key="ci_conf",
                            format_func=lambda c: f"{c:.0%}")
    kind = st.radio(tr("Parameter", "المعلمة"), ["mean", "variance", "prop", "boot"], horizontal=True, key="ci_kind",
                    format_func=lambda k: {"mean": tr("Mean (t)", "المتوسط (t)"), "variance": tr("Variance (χ²)", "التباين (كاي²)"),
                                           "prop": tr("Proportion", "النسبة"),
                                           "boot": tr("Bootstrap (any statistic)", "البوتستراب (لأي إحصاءة)")}[k])
    if kind == "prop":
        if not cat:
            st.info(tr("No categorical variable.", "لا يوجد متغير نوعي."))
            return
        v = st.selectbox(tr("Variable", "المتغير"), cat, key="ci_pv")
        s = df[v].dropna().astype(str)
        rows = []
        for lv, k in s.value_counts().items():
            w = inf.proportion_ci(int(k), s.size, conf, "wilson")
            e = inf.proportion_ci(int(k), s.size, conf, "exact")
            rows.append({tr("Category", "الفئة"): lv, "n": int(k), tr("Proportion", "النسبة"): k / s.size,
                         "Wilson low": w[0], "Wilson high": w[1], "Clopper-Pearson low": e[0], "Clopper-Pearson high": e[1]})
        st.dataframe(pd.DataFrame(rows).round(4), width="stretch", hide_index=True)
        st.caption(tr("Wilson interval is recommended; Clopper-Pearson is the exact (conservative) interval.",
                      "يُوصى بفترة ويلسون، أما كلوبر-بيرسون فهي الفترة الدقيقة (المتحفظة)."))
        return
    cols = st.multiselect(tr("Variables", "المتغيرات"), num, default=[c for c in num if c not in ds.time_columns(df)][:4],
                          key="ci_cols")
    rows = []
    if kind == "boot":
        c1, c2 = st.columns(2)
        stat = c1.selectbox(tr("Statistic", "الإحصاءة"), list(inf.BOOT_STATS), key="ci_bstat",
                            format_func=lambda k: inf.BOOT_STATS[k][2 if is_ar() else 1])
        B = c2.select_slider(tr("Resamples", "عدد إعادات المعاينة"), [1000, 2000, 5000, 10000], 2000, key="ci_B")
    for c in cols:
        x = df[c]
        if kind == "mean":
            est, lo, hi = inf.ci_mean(x, conf)
        elif kind == "variance":
            est, lo, hi = inf.ci_variance(x, conf)
        else:
            est, lo, hi, se = inf.bootstrap_ci(x, stat, conf, B)
        rows.append({tr("Variable", "المتغير"): c, tr("Estimate", "التقدير"): est,
                     tr("Lower", "الحد الأدنى"): lo, tr("Upper", "الحد الأعلى"): hi})
    if rows:
        out = pd.DataFrame(rows).round(4)
        st.dataframe(out, width="stretch", hide_index=True)
        csv_download(out, "confidence_intervals.csv", key="ci_dl")
    if kind == "boot":
        st.caption(tr("BCa bootstrap (bias-corrected & accelerated, Efron 1987) — valid without normality.",
                      "بوتستراب BCa (مصحح التحيز والمعجّل، Efron 1987)، وهو صالح دون افتراض الطبيعية."))


# ==========================================================
# 6. Power & sample size (no data needed)
# ==========================================================
def _power_tab():
    st.markdown(tr("Plan your study **before** collecting data, or justify your sample size to reviewers.",
                   "خطّط لدراستك **قبل** جمع البيانات، أو برّر حجم عينتك أمام المحكّمين."))
    design = st.selectbox(tr("Design", "التصميم"), ["t2", "t1", "anova", "corr", "prop2", "chi2", "survey"], key="pw_design",
                          format_func=lambda k: {
                              "t2": tr("Two independent groups (t-test)", "مجموعتان مستقلتان (اختبار t)"),
                              "t1": tr("Paired / one-sample (t-test)", "عينات مرتبطة / عينة واحدة (اختبار t)"),
                              "anova": tr("Several groups (one-way ANOVA)", "عدة مجموعات (ANOVA أحادي)"),
                              "corr": tr("Correlation", "الارتباط"),
                              "prop2": tr("Two proportions", "نسبتان"),
                              "chi2": tr("χ² test (contingency table)", "اختبار كاي² (جدول توافق)"),
                              "survey": tr("Survey / questionnaire sample size", "حجم عينة الاستبيان أو المسح الميداني"),
                          }[k])
    if design == "survey":
        _survey_size()
        return
    mode = st.radio(tr("Calculate", "المطلوب حسابه"), ["n", "power"], horizontal=True, key="pw_mode",
                    format_func=lambda m: tr("Required sample size", "حجم العينة اللازم") if m == "n"
                    else tr("Power of a given sample", "قوة الاختبار لعينة معلومة"))
    c1, c2, c3 = st.columns(3)
    alpha = c1.select_slider("α", [0.01, 0.05, 0.10], 0.05, key="pw_alpha")
    target = c2.select_slider(tr("Target power", "القوة المستهدفة"), [0.80, 0.85, 0.90, 0.95], 0.80, key="pw_target")
    alt = c3.selectbox(tr("Tails", "الأطراف"), ["two-sided", "greater"], key="pw_alt",
                       format_func=lambda a: tr("Two-sided", "طرفان") if a == "two-sided" else tr("One-sided", "طرف واحد"))

    if design in ("t2", "t1"):
        eff = st.select_slider(tr("Effect size d (Cohen: 0.2 small, 0.5 medium, 0.8 large)",
                                  "حجم الأثر d (كوهين: 0.2 صغير، 0.5 متوسط، 0.8 كبير)"),
                               [round(v, 2) for v in np.arange(0.1, 1.55, 0.05)], 0.5, key="pw_d")
        kind = "two" if design == "t2" else "one"
        fn = lambda n: pw.power_t(eff, n, alpha, kind, alt)  # noqa: E731
        unit = tr("per group", "لكل مجموعة") if design == "t2" else tr("pairs / subjects", "زوجاً / وحدة")
        curve_fn = lambda n, e: pw.power_t(e, n, alpha, kind, alt)  # noqa: E731
        effects = [0.2, 0.5, 0.8]
    elif design == "anova":
        k = st.number_input(tr("Number of groups k", "عدد المجموعات k"), 2, 20, 3, key="pw_k")
        eff = st.select_slider(tr("Effect size f (0.10 small, 0.25 medium, 0.40 large)",
                                  "حجم الأثر f (0.10 صغير، 0.25 متوسط، 0.40 كبير)"),
                               [round(v, 2) for v in np.arange(0.05, 0.81, 0.05)], 0.25, key="pw_f")
        fn = lambda n: pw.power_anova(eff, k, n, alpha)  # noqa: E731
        unit = tr("per group", "لكل مجموعة")
        curve_fn = lambda n, e: pw.power_anova(e, k, n, alpha)  # noqa: E731
        effects = [0.10, 0.25, 0.40]
    elif design == "corr":
        eff = st.select_slider(tr("Expected correlation r (0.1 small, 0.3 medium, 0.5 large)",
                                  "معامل الارتباط المتوقع r (0.1 صغير، 0.3 متوسط، 0.5 كبير)"),
                               [round(v, 2) for v in np.arange(0.05, 0.91, 0.05)], 0.3, key="pw_r")
        fn = lambda n: pw.power_correlation(eff, n, alpha, alt)  # noqa: E731
        unit = tr("observations", "مشاهدة")
        curve_fn = lambda n, e: pw.power_correlation(e, n, alpha, alt)  # noqa: E731
        effects = [0.1, 0.3, 0.5]
    elif design == "prop2":
        c1, c2 = st.columns(2)
        p1 = c1.number_input(tr("Expected proportion, group 1", "النسبة المتوقعة في المجموعة 1"), 0.01, 0.99, 0.30, key="pw_p1")
        p2 = c2.number_input(tr("Expected proportion, group 2", "النسبة المتوقعة في المجموعة 2"), 0.01, 0.99, 0.45, key="pw_p2")
        eff = abs(2 * np.arcsin(np.sqrt(p1)) - 2 * np.arcsin(np.sqrt(p2)))
        fn = lambda n: pw.power_two_proportions(p1, p2, n, alpha, alt)  # noqa: E731
        unit = tr("per group", "لكل مجموعة")
        curve_fn = None
        effects = []
    else:
        c1, c2 = st.columns(2)
        eff = c1.select_slider(tr("Effect size w (0.1 small, 0.3 medium, 0.5 large)",
                                  "حجم الأثر w (0.1 صغير، 0.3 متوسط، 0.5 كبير)"),
                               [round(v, 2) for v in np.arange(0.05, 0.81, 0.05)], 0.3, key="pw_w")
        dfc = c2.number_input(tr("Degrees of freedom (r−1)(c−1)", "درجات الحرية (r−1)(c−1)"), 1, 50, 1, key="pw_df")
        fn = lambda n: pw.power_chi2(eff, n, dfc, alpha)  # noqa: E731
        unit = tr("total observations", "مشاهدة إجمالاً")
        curve_fn = lambda n, e: pw.power_chi2(e, n, dfc, alpha)  # noqa: E731
        effects = [0.1, 0.3, 0.5]

    if mode == "n":
        n = pw.solve_n(fn, target)
        st.metric(tr("Required sample size", "حجم العينة اللازم"), f"{n:,} {unit}")
        insight(tr(f"To detect an effect of {eff:.2f} with {target:.0%} power at α = {alpha} ({alt}), "
                   f"you need <b>{n:,} {unit}</b>. Add 10–20% for expected non-response or attrition.",
                   f"لاكتشاف أثر قدره {eff:.2f} بقوة {target:.0%} عند مستوى معنوية {alpha}، "
                   f"تحتاج إلى <b>{n:,} {unit}</b>. أضف 10–20% تحسباً لعدم الاستجابة أو التسرب."))
    else:
        n_in = st.number_input(tr("Sample size", "حجم العينة") + f" ({unit})", 3, 1_000_000, 30, key="pw_nin")
        power = fn(n_in)
        st.metric(tr("Statistical power", "قوة الاختبار"), f"{power:.1%}")
        insight(tr(f"With n = {n_in} {unit}, the probability of detecting the effect is {power:.1%}"
                   + (" — adequate (≥ 80%)." if power >= 0.8 else " — below the conventional 80%; consider a larger sample."),
                   f"مع n = {n_in} {unit}، احتمال اكتشاف الأثر {power:.1%}"
                   + (" وهي قوة كافية (≥ 80%)." if power >= 0.8 else " وهي أقل من 80% المتعارف عليها، لذا يُنصح بزيادة حجم العينة.")))

    if curve_fn:
        ns = np.unique(np.round(np.geomspace(5, 1000, 60)).astype(int))
        fig = go.Figure()
        for i, e in enumerate(effects):
            fig.add_trace(go.Scatter(x=ns, y=[curve_fn(n, e) for n in ns], mode="lines", name=f"{e}",
                                     line=dict(color=ch.PALETTES["academic"][i], width=2.5)))
        fig.add_hline(y=target, line_dash="dot", line_color="#888")
        fig.update_xaxes(type="log")
        fig.update_yaxes(range=[0, 1], tickformat=".0%")
        ch.style_academic(fig, title=tr("Power curves by effect size", "منحنيات القوة حسب حجم الأثر"),
                          x_title=tr("Sample size", "حجم العينة") + f" ({unit})", y_title=tr("Power", "القوة"),
                          height=420, rtl=is_ar())
        st.plotly_chart(fig, config=ch.plotly_export_config("png", 3, "power_curve"), key="pw_power_curve")
    st.caption(tr("Exact non-central t / F / χ² computations (results match G*Power).",
                  "الحسابات دقيقة باستخدام توزيعات t وF وكاي² غير المركزية، والنتائج مطابقة لبرنامج G*Power."))


def _survey_size():
    method = st.radio(tr("Method", "الطريقة"), ["cochran", "yamane", "mean"], horizontal=True, key="sv_m",
                      format_func=lambda m: {"cochran": tr("Cochran (proportion)", "كوكران (للنسب)"),
                                             "yamane": tr("Yamane / Slovin", "يامان / سلوفين"),
                                             "mean": tr("Estimate a mean", "لتقدير متوسط")}[m])
    c1, c2, c3 = st.columns(3)
    margin = c1.number_input(tr("Margin of error e", "هامش الخطأ e"), 0.005, 0.5, 0.05, step=0.005, format="%.3f", key="sv_e")
    conf = c2.select_slider(tr("Confidence", "مستوى الثقة"), [0.90, 0.95, 0.99], 0.95, key="sv_conf",
                            format_func=lambda c: f"{c:.0%}")
    N = c3.number_input(tr("Population size N (0 = unknown / very large)", "حجم المجتمع N (صفر = غير معروف أو كبير جداً)"),
                        0, 100_000_000, 0, key="sv_N")
    if method == "cochran":
        c1, c2, c3 = st.columns(3)
        p = c1.number_input(tr("Expected proportion p (0.5 = most conservative)", "النسبة المتوقعة p (0.5 = الأكثر تحفظاً)"),
                            0.01, 0.99, 0.5, key="sv_p")
        deff = c2.number_input(tr("Design effect (cluster sampling > 1)", "أثر التصميم (العينات العنقودية > 1)"),
                               1.0, 5.0, 1.0, step=0.1, key="sv_deff")
        rr = c3.number_input(tr("Expected response rate", "معدل الاستجابة المتوقع"), 0.1, 1.0, 1.0, step=0.05, key="sv_rr")
        res = pw.cochran_sample_size(p, margin, conf, N or None, deff, rr)
        st.metric(tr("Recommended sample size", "حجم العينة الموصى به"), f"{res['Recommended n']:,}")
        st.write(tr(f"Questionnaires to distribute (allowing for non-response): **{res['n to contact (non-response)']:,}**",
                    f"عدد الاستمارات الواجب توزيعها (مع مراعاة عدم الاستجابة): **{res['n to contact (non-response)']:,}**"))
        st.latex(r"n_0=\frac{z^2\,p(1-p)}{e^2},\qquad n=\frac{n_0}{1+\frac{n_0-1}{N}}")
    elif method == "yamane":
        if not N:
            st.warning(tr("Yamane's formula needs the population size N.", "تتطلب معادلة يامان معرفة حجم المجتمع N."))
            return
        st.metric(tr("Sample size", "حجم العينة"), f"{pw.yamane_sample_size(int(N), margin):,}")
        st.latex(r"n=\frac{N}{1+N e^2}")
        st.caption(tr("Yamane assumes p = 0.5 and 95% confidence; Cochran is more general and preferred by reviewers.",
                      "تفترض معادلة يامان أن p = 0.5 ومستوى ثقة 95%، أما معادلة كوكران فأعم ويفضلها المحكّمون."))
    else:
        sd = st.number_input(tr("Expected standard deviation (pilot study / literature)",
                                "الانحراف المعياري المتوقع (من دراسة استطلاعية أو دراسات سابقة)"), 0.0001, 1e9, 10.0, key="sv_sd")
        e_abs = st.number_input(tr("Margin of error (same units as the variable)", "هامش الخطأ (بنفس وحدة المتغير)"),
                                0.0001, 1e9, 2.0, key="sv_eabs")
        st.metric(tr("Sample size", "حجم العينة"), f"{pw.mean_sample_size(sd, e_abs, conf, N or None):,}")
        st.latex(r"n=\left(\frac{z\,\sigma}{e}\right)^2")


# ==========================================================
# 7. MANOVA & MANCOVA  (v1.17)
# ==========================================================
AR_MV = {"Effect": "الأثر", "Test": "المحك", "Statistic": "الإحصاءة", "F": "F", "df1": "درجات الحرية 1",
         "df2": "درجات الحرية 2", "p-value": "القيمة الاحتمالية", "partial η²": "مربع إيتا الجزئي",
         "significant": "دالّ", "Outcome": "المتغيّر التابع", "SS": "مجموع المربعات", "df": "درجات الحرية",
         "MS": "متوسط المربعات", "η²": "مربع إيتا", "ω²": "مربع أوميجا", "p (adjusted)": "ق. احتمالية مصححة",
         "Factor": "العامل", "Level": "المستوى", "n": "ن", "mean": "المتوسط", "sd": "الانحراف المعياري",
         "se": "الخطأ المعياري", "Comparison": "المقارنة", "difference": "الفرق", "SE": "الخطأ المعياري",
         "q": "q", "p (Tukey)": "ق. احتمالية (توكي)", "lower": "الحد الأدنى", "upper": "الحد الأعلى",
         "Cohen d": "معامل d لكوهين", "Hedges g": "معامل g لهيدجز", "magnitude": "الحجم",
         "Function": "الدالة", "eigenvalue": "الجذر الكامن", "proportion": "النسبة", "cumulative": "التراكمي",
         "canonical r": "الارتباط الكانوني", "Wilks λ": "لامبدا ويلكس", "χ²": "مربع كاي",
         "Case": "الحالة", "Mahalanobis D²": "مسافة ماهالانوبيس D²", "outlier": "قيمة شاذة",
         "normal": "اعتدالي", "Variable": "المتغيّر", "Levene W (median)": "ليفين W (الوسيط)",
         "p (Levene)": "ق. احتمالية (ليفين)", "Levene W (mean)": "ليفين W (المتوسط)",
         "p (Levene, mean)": "ق. احتمالية (ليفين، المتوسط)", "Bartlett": "بارتلت",
         "p (Bartlett)": "ق. احتمالية (بارتلت)", "min p (Shapiro)": "أدنى ق. احتمالية (شابيرو)",
         "equal variances": "تساوي التباينات"}


def _mvtable(t, digits: int = 4, height=None):
    d = pd.DataFrame(t).copy()
    if not isinstance(d.index, pd.RangeIndex):
        d = d.reset_index()
    if is_ar():
        d = d.rename(columns={c: AR_MV.get(c, c) for c in d.columns})
    for c in d.select_dtypes("number").columns:
        d[c] = d[c].astype(float).round(digits)
    st.dataframe(d, width="stretch", hide_index=True, **({"height": int(height)} if height else {}))


def _manova_tab(df):
    num = ds.analysis_columns(df)
    cat = [c for c in ds.categorical_columns(df) if 2 <= df[c].nunique() <= 10]
    if len(num) < 2 or not cat:
        st.info(tr("MANOVA needs at least two numeric outcomes and one grouping variable with 2–10 levels.",
                   "يحتاج تحليل التباين المتعدد إلى متغيّرين رقميين على الأقل ومتغيّر تجميع من ٢ إلى ١٠ مستويات."))
        return
    st.caption("💡 " + tr(
        "Several outcomes tested together, not one at a time: Pillai, Wilks, Hotelling-Lawley and Roy with "
        "type II or III sums of squares and products, Box's M, Levene, Mardia's tests, Mahalanobis outliers, "
        "the univariate follow-ups with a multiplicity correction, Tukey contrasts, effect sizes and the "
        "canonical discriminant functions.",
        "اختبار عدة متغيّرات تابعة معاً لا واحداً واحداً: محكّات بيلاي وويلكس وهوتلنج-لولي وروي بمجاميع مربعات "
        "من النوع الثاني أو الثالث، واختبار بوكس M، وليفين، واختبارا ماردِيا، وقيم ماهالانوبيس الشاذة، "
        "والمتابعات الأحادية بتصحيح التعدد، ومقارنات توكي، وأحجام الأثر، والدوال التمييزية الكانونية."))
    c1, c2 = st.columns(2)
    dvs = c1.multiselect(tr("Dependent variables", "المتغيّرات التابعة"), num, default=num[:min(3, len(num))],
                         key="mv_dvs")
    free = [c for c in cat if c not in dvs] or cat
    factors = c2.multiselect(tr("Grouping factors", "عوامل التجميع"), free,
                             default=[c for c in free if c not in dvs][:1], key="mv_factors")
    c1, c2, c3, c4 = st.columns(4)
    covs = c1.multiselect(tr("Covariates (MANCOVA)", "المتغيّرات المضبوطة (MANCOVA)"),
                          [c for c in num if c not in dvs], key="mv_covs")
    ss = c2.radio(tr("Sums of squares", "مجاميع المربعات"), ["III", "II"], horizontal=True, key="mv_ss")
    order = int(c3.number_input(tr("Highest interaction", "أعلى تفاعل"), 1, 3,
                                min(2, max(len(factors), 1)), key="mv_order"))
    adjust = c4.selectbox(tr("Multiplicity correction", "تصحيح التعدد"), ["bonferroni", "holm", "fdr"],
                          key="mv_adj")
    if len(dvs) < 2 or not factors:
        st.info(tr("Select at least two outcomes and one factor.", "اختر متغيّرين تابعين على الأقل وعاملاً واحداً."))
        return
    try:
        m = mvn.manova(df, dvs, factors, covariates=covs, ss_type=ss, order=order, adjust=adjust)
    except ValueError as ex:
        st.warning(str(ex))
        return
    for nt in m.note:
        st.info(nt)
    primary = st.radio(tr("Primary criterion", "المحك الأساسي"),
                       ["Pillai", "Wilks", "Hotelling-Lawley", "Roy"], horizontal=True, key="mv_test",
                       help=tr("Pillai's trace is the most robust when the covariance matrices differ or the "
                               "cells are unequal (Olson, 1976).",
                               "أثر بيلاي أكثر المحكّات حصانةً عند اختلاف مصفوفات التغاير أو عدم تساوي "
                               "الخلايا (أولسون، 1976)."))
    head = m.multivariate[m.multivariate["Test"] == primary]
    cols = st.columns(min(len(head), 4) or 1)
    for col, (_, r) in zip(cols, head.iterrows()):
        col.metric(str(r["Effect"]), f"{r['F']:.3f}",
                   help=tr(f"{primary} = {r['Statistic']:.4f}, p = {r['p-value']:.4g}, "
                           f"partial η² = {r['partial η²']:.3f}",
                           f"{primary} = {r['Statistic']:.4f}، p = {r['p-value']:.4g}، "
                           f"مربع إيتا الجزئي = {r['partial η²']:.3f}"))
    st.markdown("##### " + tr("Multivariate tests", "الاختبارات المتعددة"))
    show = m.multivariate.drop(columns=["eigenvalues"], errors="ignore")
    _mvtable(show[show["Test"] == primary] if st.checkbox(
        tr("Show the primary criterion only", "عرض المحك الأساسي فقط"), value=False, key="mv_only") else show)
    sig = head[head["p-value"] < 0.05]["Effect"].tolist()
    if sig:
        st.success(tr(f"The multivariate effect is significant for: {', '.join(map(str, sig))}. The univariate "
                      "follow-ups below are therefore legitimate.",
                      f"الأثر المتعدد دالٌّ لـ: {'، '.join(map(str, sig))}. فالمتابعات الأحادية أدناه مشروعة."))
    else:
        st.warning(tr("No multivariate effect is significant, so the univariate tests below should be read as "
                      "description only, not as hypothesis tests.",
                      "لا يوجد أثر متعدد دالّ، فتُقرأ الاختبارات الأحادية أدناه وصفاً لا اختباراً للفروض."))
    st.markdown("##### " + tr("Univariate follow-ups", "المتابعات الأحادية"))
    _mvtable(m.univariate, height=min(60 + 32 * len(m.univariate), 420))
    st.markdown("##### " + tr("Group means", "متوسطات المجموعات"))
    _mvtable(m.means)
    _mv_profile(m, dvs, factors)
    with st.expander(tr("Assumptions", "الافتراضات"), expanded=True):
        b = m.box_m
        cc = st.columns(4)
        cc[0].metric(tr("Box's M χ²", "مربع كاي لبوكس M"), f"{b['chi2']:.2f}",
                     help=f"df = {int(b['df'])}, M = {b['M']:.2f}")
        cc[1].metric(tr("p (Box's M)", "ق. احتمالية (بوكس M)"), f"{b['p']:.4g}")
        norm = m.normality
        if len(norm):
            cc[2].metric(tr("Mardia skewness p", "ق. احتمالية التواء ماردِيا"),
                         f"{norm['p-value'].iloc[0]:.4g}")
            cc[3].metric(tr("Mardia kurtosis p", "ق. احتمالية تفلطح ماردِيا"),
                         f"{norm['p-value'].iloc[1]:.4g}")
        st.caption(tr("Box's M tests whether the groups share one covariance matrix. It is sensitive, so a "
                      "significant result with roughly equal cell sizes is usually tolerated — but then "
                      "Pillai's trace is the criterion to report.",
                      "يختبر بوكس M تساوي مصفوفات التغاير بين المجموعات، وهو اختبار حسّاس، فتُتجاوز دلالته "
                      "عادةً إذا تقاربت أحجام الخلايا — ويكون أثر بيلاي هو المحك الذي يُعرض."))
        _mvtable(m.assumptions)
        _mvtable(m.normality)
        out = m.outliers
        n_out = int(out["outlier"].sum()) if len(out) else 0
        st.caption(tr(f"{n_out} cases exceed the χ² cut-off of {out.attrs.get('critical', float('nan')):.2f} "
                      f"on Mahalanobis distance (α = {out.attrs.get('alpha', 0.001)}).",
                      f"{n_out} حالة تتجاوز القيمة الحرجة {out.attrs.get('critical', float('nan')):.2f} "
                      f"لمسافة ماهالانوبيس (α = {out.attrs.get('alpha', 0.001)})."))
        if n_out:
            _mvtable(out.head(15))
    if len(m.contrasts):
        with st.expander(tr("Pairwise comparisons (Tukey) and effect sizes", "المقارنات الزوجية (توكي) وأحجام الأثر")):
            _mvtable(m.contrasts, height=min(60 + 32 * len(m.contrasts), 400))
            _mvtable(m.effects, height=min(60 + 32 * len(m.effects), 320))
    if m.discriminant:
        with st.expander(tr("Canonical discriminant functions", "الدوال التمييزية الكانونية"), expanded=True):
            dd = m.discriminant
            _mvtable(dd["functions"])
            st.caption(tr("Each function is a weighted combination of the outcomes that separates the groups. "
                          "Read the structure matrix — the correlation of each outcome with the function — "
                          "rather than the coefficients, which are unstable when the outcomes are correlated.",
                          "كل دالة تأليفٌ موزون من المتغيّرات التابعة يفرّق بين المجموعات. وتُقرأ مصفوفة "
                          "البناء — ارتباط كل متغيّر تابع بالدالة — لا المعاملات، لأن المعاملات غير مستقرة "
                          "عند ترابط المتغيّرات التابعة."))
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**" + tr("Structure matrix", "مصفوفة البناء") + "**")
                _mvtable(dd["structure"])
            with c2:
                st.markdown("**" + tr("Standardised coefficients", "المعاملات المعيارية") + "**")
                _mvtable(dd["standardised coefficients"])
            _mv_territory(dd, m, factors, df)
    txt = smr.interpret_manova(m, primary, _lang())
    insight(txt)
    lv_ok = bool(m.assumptions["equal variances"].all()) if len(m.assumptions) else True
    meth, refs = smr.methodology("manova", _lang(), n=m.n, dvs=dvs, factors=factors, covariates=covs,
                                 ss_type=ss, box_p=m.box_m["p"], levene_ok=lv_ok, adjust=adjust)
    with st.expander(tr("📝 Methodology paragraph & references", "📝 فقرة المنهجية والمراجع")):
        st.text_area("m", meth, height=220, key="mv_meth", label_visibility="collapsed")
        st.markdown("**" + tr("References", "المراجع") + "**")
        for rr in refs:
            st.markdown(f"- {rr}")
    sheets = {tr("Multivariate", "المتعدد"): show, tr("Univariate", "الأحادي"): m.univariate,
              tr("Means", "المتوسطات"): m.means, tr("Assumptions", "الافتراضات"): m.assumptions}
    if len(m.contrasts):
        sheets[tr("Contrasts", "المقارنات")] = m.contrasts
    if m.discriminant:
        sheets[tr("Discriminant", "التمييزي")] = m.discriminant["functions"]
    _mv_exports(sheets, "aetheris_manova", "mv", meth, refs, txt,
                tr("Multivariate analysis of variance", "تحليل التباين المتعدد"))
    _mv_code(smr.code("manova", dvs=dvs, factors=factors, covariates=covs), "mv_code")


def _mv_profile(m, dvs, factors):
    """A profile plot: the standardised mean of every outcome at every level of the first factor."""
    f = factors[0]
    means = m.means[m.means["Factor"] == f]
    pal = ch.PALETTES["academic"]
    gm = means.groupby("Outcome")["mean"].mean()
    gs = means.groupby("Outcome")["mean"].std(ddof=0).replace(0, 1)
    fig = go.Figure()
    for i, lv in enumerate(means["Level"].unique()):
        sub = means[means["Level"] == lv]
        z = [(float(r["mean"]) - float(gm[r["Outcome"]])) / float(gs[r["Outcome"]]) for _, r in sub.iterrows()]
        fig.add_trace(go.Scatter(x=sub["Outcome"], y=z, mode="lines+markers", name=str(lv),
                                 line=dict(color=pal[i % len(pal)], width=2.5)))
    fig.add_hline(y=0, line_color="#999", line_width=1)
    ch.style_academic(fig, tr(f"Profile of the outcomes across {f}", f"ملامح المتغيّرات التابعة عبر {f}"),
                      x_title="", y_title=tr("standardised mean", "المتوسط المعياري"), rtl=is_ar())
    st.plotly_chart(fig, config=ch.plotly_export_config("png", 3, "manova_profile"), key="mv_profile_chart")


def _mv_territory(dd, m, factors, df):
    """The cases on the first two discriminant functions, coloured by group, with the group centroids."""
    sc = dd["scores"]
    if sc.shape[1] < 2:
        st.caption(tr("Only one discriminant function exists, so there is no territorial map to draw.",
                      "لا توجد إلا دالة تمييزية واحدة، فلا خريطة إقليمية تُرسم."))
        return
    f = factors[0]
    lab = df.loc[sc.index, f].astype(str)
    pal = ch.PALETTES["academic"]
    fig = go.Figure()
    for i, lv in enumerate(dd["centroids"].index):
        sub = sc[lab.to_numpy() == str(lv)]
        fig.add_trace(go.Scatter(x=sub.iloc[:, 0], y=sub.iloc[:, 1], mode="markers", name=str(lv),
                                 marker=dict(size=7, color=pal[i % len(pal)], opacity=0.65)))
        fig.add_trace(go.Scatter(x=[float(dd["centroids"].iloc[i, 0])], y=[float(dd["centroids"].iloc[i, 1])],
                                 mode="markers+text", text=[str(lv)], textposition="top center",
                                 marker=dict(size=16, symbol="x-thin", line=dict(width=3, color=pal[i % len(pal)])),
                                 showlegend=False, hoverinfo="skip"))
    ch.style_academic(fig, tr("The groups on the first two discriminant functions",
                              "المجموعات على أول دالتين تمييزيتين"),
                      x_title="F1", y_title="F2", rtl=is_ar())
    st.plotly_chart(fig, config=ch.plotly_export_config("png", 3, "discriminant_map"), key="mv_disc_chart")


def _mv_exports(sheets: dict, fname: str, key: str, meth: str, refs: list, interp: str, title: str):
    from core.utils import excel_download
    c1, c2 = st.columns(2)
    with c1:
        excel_download(sheets, f"{fname}.xlsx", key=f"{key}_xl")
    with c2:
        sec = [("h", tr("Methodology", "المنهجية")), ("p", meth)]
        for nm, t in sheets.items():
            tt = pd.DataFrame(t).copy()
            if not isinstance(tt.index, pd.RangeIndex):
                tt = tt.reset_index()
            for c in tt.select_dtypes("number").columns:
                tt[c] = tt[c].astype(float).round(4)
            sec += [("h", nm), ("table", tt)]
        sec += [("h", tr("Interpretation", "التفسير")), ("bullets", [interp]),
                ("h", tr("References", "المراجع")), ("bullets", list(refs))]
        from analytics import reg_report as rp
        st.download_button(tr("⬇️ Word report", "⬇️ تقرير Word"), rp.to_docx(sec, title, is_ar()),
                           f"{fname}.docx", key=f"{key}_docx")


def _mv_code(snips: dict, key: str):
    with st.expander(tr("💻 Reproduce this in R, Python or Stata", "💻 إعادة التنفيذ في R أو Python أو Stata")):
        tabs = st.tabs(["R", "Python", "Stata"])
        for tab, lang in zip(tabs, ("R", "Python", "Stata")):
            with tab:
                st.code(snips[lang], language="r" if lang == "R" else "python")


# ==========================================================
# 8. SEM, path analysis & PLS-SEM  (v1.17)
# ==========================================================
AR_SEM = {"adjusted R²": "معامل التحديد المعدّل", "Predictor": "المتغيّر المستقل",
          "concern": "تحذير", "omission distance": "مسافة الحجب", "predictors": "المتغيّرات المستقلة",
          "√AVE": "جذر التباين المستخلَص", "Latent": "المتغيّر الكامن", "indicators": "المؤشرات",
          "CR": "الثبات المركَّب", "min loading": "أدنى تشبّع", "max loading": "أعلى تشبّع",
          "std.epc": "التغيّر المعياري المتوقع", "Criterion": "المحك", "std total": "الكلي المعياري",
          "std indirect": "غير المباشر المعياري", "std direct": "المباشر المعياري",
          "z (total)": "z (كلي)", "z (indirect)": "z (غير مباشر)","lhs": "الطرف الأيسر", "op": "العامل", "rhs": "الطرف الأيمن", "label": "التسمية",
          "est": "التقدير", "se": "الخطأ المعياري", "z": "z", "p-value": "القيمة الاحتمالية",
          "std.lv": "معياري (الكامن)", "std.all": "معياري تام", "lower": "الحد الأدنى",
          "upper": "الحد الأعلى", "free": "حر", "part": "الجزء", "Index": "المؤشر", "Value": "القيمة",
          "Threshold": "المحك", "Verdict": "الحكم", "Variable": "المتغيّر", "kind": "النوع",
          "variance": "التباين", "residual": "البواقي", "R²": "معامل التحديد", "From": "من", "To": "إلى",
          "direct": "مباشر", "indirect": "غير مباشر", "total": "كلي", "SE (direct)": "خطأ (مباشر)",
          "SE (indirect)": "خطأ (غير مباشر)", "SE (total)": "خطأ (كلي)", "p (indirect)": "ق. احتمالية (غير مباشر)",
          "p (total)": "ق. احتمالية (كلي)", "mi": "مؤشر التعديل", "epc": "التغيّر المتوقع",
          "sepc.lv": "التغيّر المعياري (كامن)", "sepc.all": "التغيّر المعياري التام",
          "Parameter": "المعلمة", "expression": "الصيغة", "Construct": "البناء", "alpha": "ألفا",
          "rhoA": "rho_A", "rhoC": "rho_c", "AVE": "التباين المستخلَص", "beta": "بيتا", "f²": "f²",
          "effect size": "حجم الأثر", "Indicator": "المؤشر", "loading": "التشبّع", "weight": "الوزن",
          "communality": "الشيوع", "VIF": "معامل تضخم التباين", "Item": "الفقرة", "boot SE": "خطأ الإعادة",
          "boot mean": "متوسط الإعادة", "t": "t", "Reliability (ω)": "الثبات (ω)",
          "adj. R²": "معامل التحديد المعدّل", "mode": "النمط"}

_SEM_EXAMPLE = """# measurement: a latent variable =~ its indicators
Support =~ sup1 + sup2 + sup3 + sup4
Efficacy =~ eff1 + eff2 + eff3 + eff4
Knowledge =~ kno1 + kno2 + kno3 + kno4
Adoption =~ ado1 + ado2 + ado3 + ado4
# structure: an outcome ~ its predictors (label a path with a*)
Efficacy ~ a*Support
Knowledge ~ b*Support + c*Efficacy
Adoption ~ d*Support + e*Efficacy + f*Knowledge
# a residual covariance
kno3 ~~ kno4
# a function of the parameters
ind := a*c*f
tot := d + a*e + b*f + a*c*f"""


def _semtable(t, digits: int = 4, height=None, key=None):
    d = pd.DataFrame(t).copy()
    if not isinstance(d.index, pd.RangeIndex):
        d = d.reset_index()
    if is_ar():
        d = d.rename(columns={c: AR_SEM.get(c, c) for c in d.columns})
    for c in d.select_dtypes("number").columns:
        d[c] = d[c].astype(float).round(digits)
    st.dataframe(d, width="stretch", hide_index=True, **({"height": int(height)} if height else {}))


@st.cache_data(show_spinner=False, max_entries=6)
def _fit_sem(df, model, std_lv, conf, n_boot, seed, fix_x):
    return smd.sem(df, model, std_lv=std_lv, scores=True, conf=conf, n_boot=n_boot, seed=seed, fix_x=fix_x)


@st.cache_data(show_spinner=False, max_entries=6)
def _fit_pls(df, mm, structure, modes, scheme, n_boot, blindfold, seed):
    return pls.estimate(df, mm, structure, modes=modes, inner_weights=scheme, n_boot=n_boot,
                        blindfold=blindfold, seed=seed, f_squared=True)


def _sem_tab(df):
    num = ds.analysis_columns(df)
    if len(num) < 4:
        st.info(tr("Structural equation modelling needs at least four numeric variables.",
                   "تحتاج نمذجة المعادلات البنائية إلى أربعة متغيّرات رقمية على الأقل."))
        return
    kind = st.radio(tr("Approach", "المنهج"), ["sem", "path", "pls"], horizontal=True, key="sem_kind",
                    format_func=lambda k: {
                        "sem": tr("🕸️ Latent SEM (maximum likelihood)", "🕸️ المعادلات البنائية الكامنة (الإمكان الأعظم)"),
                        "path": tr("➡️ Path analysis (observed variables)", "➡️ تحليل المسار (متغيّرات مقيسة)"),
                        "pls": tr("🔶 PLS-SEM (partial least squares)", "🔶 PLS-SEM (المربعات الصغرى الجزئية)"),
                    }[k])
    if kind == "pls":
        _pls_page(df, num)
    else:
        _ml_page(df, num, kind)


# ---------------------------------------------------------------- maximum-likelihood SEM and path analysis
def _ml_page(df, num, kind):
    if kind == "sem":
        st.caption("💡 " + tr(
            "Measurement and structure estimated together, so the structural coefficients are corrected for "
            "the unreliability of the indicators. Fit indices, standard errors from the expected information "
            "matrix, standardised solutions, the decomposition of direct, indirect and total effects, "
            "modification indices, defined parameters and bootstrap intervals.",
            "يُقدَّر الجزءان القياسي والبنائي معاً، فتكون المعاملات البنائية مصحَّحة من أثر عدم ثبات المؤشرات. "
            "مؤشرات المطابقة، وأخطاء معيارية من مصفوفة المعلومات المتوقعة، وحلول معيارية، وتفكيك الآثار "
            "المباشرة وغير المباشرة والكلية، ومؤشرات التعديل، ومعلمات معرَّفة، وفترات إعادة المعاينة."))
    else:
        st.caption("💡 " + tr(
            "A causal structure among observed variables, estimated on the covariance matrix. Path analysis "
            "assumes the variables carry no measurement error — where you have several indicators of a "
            "construct, the latent form above is the better model.",
            "بنية سببية بين متغيّرات مقيسة، تُقدَّر على مصفوفة التغاير. ويفترض تحليل المسار أن المتغيّرات خالية "
            "من خطأ القياس — فإذا كان لديك عدة مؤشرات للبناء فالصورة الكامنة أعلاه أفضل."))
    with st.expander(tr("📐 Model syntax", "📐 صيغة الأنموذج"), expanded=False):
        st.markdown(tr(
            "- `F =~ x1 + x2 + x3` — the latent variable **F** is measured by these indicators\n"
            "- `y ~ x1 + x2` — **y** is regressed on these predictors\n"
            "- `x1 ~~ x2` — their residuals are allowed to covary\n"
            "- `name := a*b` — a function of labelled parameters (an indirect effect)\n"
            "- `y ~ a*x` — give the path the label **a**; `y ~ 0.8*x` fixes it at 0.8\n"
            "- lines beginning with `#` are comments",
            "- `F =~ x1 + x2 + x3` — المتغيّر الكامن **F** تقيسه هذه المؤشرات\n"
            "- `y ~ x1 + x2` — انحدار **y** على هذه المتغيّرات المستقلة\n"
            "- `x1 ~~ x2` — السماح بتغاير بواقيهما\n"
            "- `name := a*b` — صيغة من معلمات مسمّاة (أثر غير مباشر)\n"
            "- `y ~ a*x` — تسمية المسار **a**؛ و`y ~ 0.8*x` تثبّته عند 0.8\n"
            "- السطور التي تبدأ بـ `#` تعليقات"))
    default = _SEM_EXAMPLE if kind == "sem" else "\n".join(
        [f"{num[1]} ~ {num[0]}", f"{num[2]} ~ {num[0]} + {num[1]}"]
        + ([f"{num[3]} ~ {num[0]} + {num[1]} + {num[2]}"] if len(num) > 3 else []))
    if kind == "sem" and not all(c in df.columns for c in ("sup1", "eff1", "kno1", "ado1")):
        default = "\n".join([f"F1 =~ {' + '.join(num[:3])}",
                             f"F2 =~ {' + '.join(num[3:6])}" if len(num) >= 6 else "",
                             "F2 ~ F1" if len(num) >= 6 else ""]).strip()
    model = st.text_area(tr("Model", "الأنموذج"), value=default, height=240, key=f"sem_model_{kind}")
    c1, c2, c3, c4 = st.columns(4)
    std_lv = c1.checkbox(tr("Standardise the latent variables", "تعيير المتغيّرات الكامنة"), value=False,
                         key="sem_stdlv",
                         help=tr("Fix every latent variance to 1 instead of the first loading.",
                                 "تثبيت تباين كل متغيّر كامن عند 1 بدلاً من أول تشبّع."),
                         disabled=(kind == "path"))
    fix_x = c2.checkbox(tr("Treat exogenous variables as fixed", "اعتبار المتغيّرات الخارجية ثابتة"),
                        value=False, key="sem_fixx")
    conf = float(c3.slider(tr("Confidence level", "مستوى الثقة"), 0.80, 0.99, 0.95, 0.01, key="sem_conf"))
    n_boot = int(c4.number_input(tr("Bootstrap samples (0 = none)", "عيّنات إعادة المعاينة (0 = بلا)"),
                                 0, 10000, 0, step=500, key="sem_boot",
                                 help=tr("Percentile intervals for the indirect effects, whose sampling "
                                         "distribution is skewed. Slow: start with 1000.",
                                         "فترات مئينية للآثار غير المباشرة، وتوزيعها الاحتمالي ملتوٍ. "
                                         "وهي بطيئة: ابدأ بـ 1000.")))
    if not st.button(tr("▶️ Estimate the model", "▶️ تقدير الأنموذج"), key=f"sem_run_{kind}", type="primary"):
        st.info(tr("Edit the model, then press Estimate.", "عدّل الأنموذج ثم اضغط «تقدير»."))
        return
    with st.spinner(tr("Estimating…", "جارٍ التقدير…")):
        try:
            f = _fit_sem(df, model, std_lv and kind == "sem", conf, n_boot, 20250, fix_x)
        except (ValueError, KeyError, np.linalg.LinAlgError) as ex:
            st.error(tr(f"The model could not be estimated: {ex}", f"لم يتسنَّ تقدير الأنموذج: {ex}"))
            return
    for nt in getattr(f, "note", []) or []:
        st.info(nt)
    m = f.measures
    saturated = m["df"] <= 0
    cc = st.columns(5)
    cc[0].metric("χ² / df", "—" if saturated else f"{m['chisq/df']:.2f}",
                 help=f"χ² = {m['chisq']:.3f}, df = {int(m['df'])}, p = {m['pvalue']:.4g}")
    cc[1].metric("CFI", "—" if saturated else f"{m['cfi']:.3f}")
    cc[2].metric("TLI", "—" if saturated else f"{m['tli']:.3f}")
    cc[3].metric("RMSEA", "—" if saturated else f"{m['rmsea']:.3f}",
                 help=f"90% CI {m['rmsea.ci.lower']:.3f} – {m['rmsea.ci.upper']:.3f}")
    cc[4].metric("SRMR", f"{m['srmr']:.3f}")
    if saturated:
        st.info(tr("The model is just-identified (df = 0): it reproduces the covariance matrix exactly, so the "
                   "fit indices carry no information about it. The coefficients and the decomposition of "
                   "effects are what the analysis gives you.",
                   "الأنموذج محدَّد تماماً (درجات الحرية = 0): فهو يعيد إنتاج مصفوفة التغاير بالضبط، ولا تحمل "
                   "مؤشرات المطابقة معلومةً عنه. وما يقدّمه التحليل هو المعاملات وتفكيك الآثار."))
    else:
        st.markdown("##### " + tr("Fit indices", "مؤشرات المطابقة"))
        _semtable(f.fit, height=min(60 + 32 * len(f.fit), 430))
        _sem_fit_chart(f)
    st.markdown("##### " + tr("Parameter estimates", "تقديرات المعلمات"))
    pars = _with_part(f.parameters)
    avail = [x for x in ("structural", "loading", "covariance", "variance", "intercept")
             if x in set(pars["part"])]
    part = st.multiselect(tr("Show", "اعرض"), avail,
                          default=[x for x in ("structural", "loading") if x in avail] or avail[:1],
                          key="sem_parts",
                          format_func=lambda x: {"structural": tr("structural paths", "المسارات البنائية"),
                                                 "loading": tr("loadings", "التشبّعات"),
                                                 "covariance": tr("covariances", "التغايرات"),
                                                 "variance": tr("variances", "التباينات"),
                                                 "intercept": tr("intercepts", "الثوابت")}.get(x, x))
    _semtable(pars[pars["part"].isin(part)] if part else pars,
              height=min(60 + 32 * len(pars), 430))
    if len(f.defined):
        st.markdown("##### " + tr("Defined parameters", "المعلمات المعرَّفة"))
        _semtable(f.defined)
        st.caption(tr("The standard errors come from the delta method; where you asked for bootstrap samples "
                      "the percentile interval is given beside them, and it is the one to report for a "
                      "product of coefficients.",
                      "الأخطاء المعيارية بطريقة دلتا؛ وإذا طلبت إعادة المعاينة عُرضت الفترة المئينية إلى "
                      "جانبها، وهي التي تُعرض في حالة حاصل ضرب المعاملات."))
    if len(f.r2):
        st.markdown("##### " + tr("Explained variance", "التباين المفسَّر"))
        r2 = f.r2[f.r2["kind"] != "indicator"] if st.checkbox(
            tr("Hide the indicators", "إخفاء المؤشرات"), value=True, key="sem_r2hide") else f.r2
        _semtable(r2, height=min(60 + 32 * len(r2), 400))
        _sem_r2_chart(r2)
    if len(f.effects):
        st.markdown("##### " + tr("Direct, indirect and total effects", "الآثار المباشرة وغير المباشرة والكلية"))
        _semtable(f.effects, height=min(60 + 32 * len(f.effects), 400))
        st.caption(tr("The total effect is the direct path plus every route through the intervening variables; "
                      "a direct effect that is not significant while the indirect one is signals full "
                      "mediation.",
                      "الأثر الكلي هو المسار المباشر مضافاً إليه كل الطرق التي تمرّ بالمتغيّرات الوسيطة؛ "
                      "وإذا لم يكن المباشر دالًّا وكان غير المباشر دالًّا فتلك وساطة تامة."))
        _sem_effects_chart(f)
    _sem_diagram(f)
    if len(f.reliability):
        with st.expander(tr("Reliability of the latent variables", "ثبات المتغيّرات الكامنة")):
            _semtable(f.reliability)
            st.caption(tr("ω is the proportion of the composite's variance that the latent variable accounts "
                          "for, computed from this model's loadings and residuals.",
                          "معامل ω هو نسبة تباين الدرجة المركّبة التي يفسّرها المتغيّر الكامن، محسوبةً من "
                          "تشبّعات هذا الأنموذج وبواقيه."))
    if len(f.modification) and not saturated:
        with st.expander(tr("Modification indices", "مؤشرات التعديل")):
            st.warning(tr("Each index is the drop in χ² expected if that one constraint were freed. Free a "
                          "parameter only where theory can justify it: fitting a model to its own residuals "
                          "turns a test of the hypothesis into a description of this sample.",
                          "كل مؤشر هو الانخفاض المتوقع في مربع كاي لو حُرِّر ذلك القيد وحده. ولا تحرّر معلمةً "
                          "إلا إذا سندتها النظرية: فمطابقة الأنموذج على بواقيه تحوّل اختبار الفرض إلى وصف "
                          "لهذه العيّنة."))
            _semtable(f.modification.head(25), height=min(60 + 32 * min(len(f.modification), 25), 400))
    if f.scores is not None and len(f.scores):
        with st.expander(tr("Factor scores (regression method)", "درجات العوامل (طريقة الانحدار)")):
            _semtable(f.scores.head(20), height=400)
            csv_download(f.scores, "aetheris_sem_scores.csv", key="sem_scores_dl")
    txt = smr.interpret_sem(f, _lang(), kind)
    insight(txt)
    observed = list(f.residuals.index)
    kw = dict(n=f.n, p=len(observed), latent=len(f.latent), paths=int((pars["part"] == "structural").sum()),
              std_lv=std_lv, boot=n_boot, nodes=len(observed), saturated=saturated, model=model)
    meth, refs = smr.methodology("sem" if kind == "sem" else "path", _lang(), **kw)
    with st.expander(tr("📝 Methodology paragraph & references", "📝 فقرة المنهجية والمراجع")):
        st.text_area("m", meth, height=240, key=f"sem_meth_{kind}", label_visibility="collapsed")
        st.markdown("**" + tr("References", "المراجع") + "**")
        for rr in refs:
            st.markdown(f"- {rr}")
    sheets = {tr("Fit", "المطابقة"): f.fit, tr("Parameters", "المعلمات"): f.parameters,
              tr("R²", "معامل التحديد"): f.r2, tr("Effects", "الآثار"): f.effects}
    if len(f.defined):
        sheets[tr("Defined", "المعرَّفة")] = f.defined
    if len(f.reliability):
        sheets[tr("Reliability", "الثبات")] = f.reliability
    if len(f.modification):
        sheets[tr("Modification", "التعديل")] = f.modification.head(50)
    _mv_exports(sheets, f"aetheris_{kind}", f"sem_{kind}", meth, refs, txt,
                tr("Structural equation model", "أنموذج المعادلات البنائية") if kind == "sem"
                else tr("Path analysis", "تحليل المسار"))
    _mv_code(smr.code("sem" if kind == "sem" else "path", model=model), f"sem_code_{kind}")


def _sem_fit_chart(f):
    """Each index against its threshold, so the reader sees at a glance which ones fall short."""
    want = ["CFI", "TLI", "NFI", "GFI", "AGFI", "RMSEA", "SRMR"]
    d = f.fit[f.fit["Index"].isin(want)].copy()
    if not len(d):
        return
    pal = ch.PALETTES["academic"]
    colour = {"good": pal[0], "acceptable": pal[2], "poor": "#c0392b"}
    fig = go.Figure()
    fig.add_trace(go.Bar(x=d["Index"], y=d["Value"].astype(float),
                         marker_color=[colour.get(v, pal[1]) for v in d["Verdict"]],
                         text=[f"{v:.3f}" for v in d["Value"].astype(float)], textposition="outside",
                         name=tr("Value", "القيمة")))
    for _, r in d.iterrows():
        thr = pd.to_numeric(pd.Series([str(r["Criterion"]).strip("≥≤<>~ ")]), errors="coerce").iloc[0]
        if np.isfinite(thr):
            fig.add_shape(type="line", x0=r["Index"], x1=r["Index"], y0=thr, y1=thr, xref="x", yref="y",
                          line=dict(color="#333", width=2, dash="dash"))
    ch.style_academic(fig, tr("Fit indices against their thresholds", "مؤشرات المطابقة في مقابل محكّاتها"),
                      x_title="", y_title=tr("value", "القيمة"), rtl=is_ar())
    st.plotly_chart(fig, config=ch.plotly_export_config("png", 3, "sem_fit"), key="sem_fit_chart")


def _sem_r2_chart(r2):
    pal = ch.PALETTES["academic"]
    fig = go.Figure(go.Bar(x=r2["R²"].astype(float), y=r2["Variable"], orientation="h",
                           marker_color=pal[0], text=[f"{100 * v:.1f}%" for v in r2["R²"].astype(float)],
                           textposition="outside"))
    fig.update_xaxes(range=[0, 1.05], tickformat=".0%")
    ch.style_academic(fig, tr("Variance explained in each endogenous variable",
                              "التباين المفسَّر في كل متغيّر داخلي"),
                      x_title=tr("R²", "معامل التحديد"), y_title="", rtl=is_ar())
    st.plotly_chart(fig, config=ch.plotly_export_config("png", 3, "sem_r2"), key="sem_r2_chart")


def _sem_effects_chart(f):
    e = f.effects[(f.effects["indirect"].abs() > 1e-10)].copy()
    if not len(e):
        return
    e["pair"] = e["From"].astype(str) + " → " + e["To"].astype(str)
    pal = ch.PALETTES["academic"]
    fig = go.Figure()
    fig.add_trace(go.Bar(y=e["pair"], x=e["direct"].astype(float), orientation="h",
                         name=tr("direct", "مباشر"), marker_color=pal[0]))
    fig.add_trace(go.Bar(y=e["pair"], x=e["indirect"].astype(float), orientation="h",
                         name=tr("indirect", "غير مباشر"), marker_color=pal[2]))
    fig.update_layout(barmode="relative")
    ch.style_academic(fig, tr("How each total effect divides", "كيف ينقسم كل أثر كلي"),
                      x_title=tr("effect", "الأثر"), y_title="", rtl=is_ar())
    st.plotly_chart(fig, config=ch.plotly_export_config("png", 3, "sem_effects"), key="sem_eff_chart")


def _sem_diagram(f):
    """A readable path diagram: latents as circles on the left, indicators as boxes, structural arrows labelled."""
    lat = list(f.latent)
    obs = [x for x in f.residuals.index if x not in set(lat)]
    if not lat and not obs:
        return
    with st.expander(tr("🖼️ Path diagram", "🖼️ مخطط المسار"), expanded=bool(lat)):
        pal = ch.PALETTES["academic"]
        pos, fig = {}, go.Figure()
        struct = _with_part(f.parameters)
        struct = struct[(struct["part"] == "structural") & struct["free"]]
        nodes = lat if lat else obs
        for i, nm in enumerate(nodes):                                       # latents along a circle-free column
            pos[nm] = (0.0, -i * 1.0)
        deps = {r["lhs"] for _, r in struct.iterrows()}
        exo = [n for n in nodes if n not in deps]
        endo = [n for n in nodes if n in deps]
        for i, nm in enumerate(exo):
            pos[nm] = (0.0, -i * 1.2)
        for i, nm in enumerate(endo):
            pos[nm] = (1.6 + 1.6 * (i % 2), -0.6 - 1.2 * i)
        for _, r in struct.iterrows():
            a, b = pos.get(r["rhs"]), pos.get(r["lhs"])
            if a is None or b is None:
                continue
            fig.add_annotation(x=b[0], y=b[1], ax=a[0], ay=a[1], xref="x", yref="y", axref="x", ayref="y",
                               showarrow=True, arrowhead=3, arrowsize=1.3, arrowwidth=2,
                               arrowcolor="#c0392b" if r["p-value"] >= 0.05 else pal[0])
            fig.add_annotation(x=(a[0] + b[0]) / 2, y=(a[1] + b[1]) / 2 + 0.14,
                               text=f"<b>{float(r['std.all']):.2f}</b>"
                                    + ("" if r["p-value"] < 0.05 else " <i>ns</i>"),
                               showarrow=False, font=dict(size=12))
        for nm, (x, y) in pos.items():
            fig.add_trace(go.Scatter(x=[x], y=[y], mode="markers+text", text=[nm], textposition="middle center",
                                     marker=dict(size=74, color="#eef3f9", line=dict(width=2, color=pal[0]),
                                                 symbol="circle" if nm in lat else "square"),
                                     showlegend=False, hoverinfo="text",
                                     hovertext=f"R² = {_r2_of(f, nm)}"))
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1)
        ch.style_academic(fig, tr("Standardised structural coefficients (ns = not significant)",
                                  "المعاملات البنائية المعيارية (ns = غير دالّ)"),
                          x_title="", y_title="", rtl=False)
        fig.update_layout(height=120 + 130 * max(len(exo), len(endo), 2))
        st.plotly_chart(fig, config=ch.plotly_export_config("png", 3, "sem_diagram"), key="sem_diag_chart")
        st.caption(tr("Circles are latent variables, squares observed ones. Only the structural part is drawn; "
                      "the loadings are in the parameter table above.",
                      "الدوائر متغيّرات كامنة والمربعات متغيّرات مقيسة. ولم يُرسم إلا الجزء البنائي؛ "
                      "والتشبّعات في جدول المعلمات أعلاه."))


def _with_part(pars):
    """Label every parameter by the part of the model it belongs to, from its operator."""
    d = pars.copy()
    same = d["lhs"].astype(str) == d["rhs"].astype(str)
    d["part"] = np.select(
        [d["op"] == "=~", d["op"] == "~", (d["op"] == "~~") & same, d["op"] == "~~", d["op"] == "~1"],
        ["loading", "structural", "variance", "covariance", "intercept"], default="other")
    return d


def _r2_of(f, name):
    r = f.r2[f.r2["Variable"] == name]
    return f"{float(r['R²'].iloc[0]):.3f}" if len(r) else "—"


# ---------------------------------------------------------------- PLS-SEM
def _pls_page(df, num):
    st.caption("💡 " + tr(
        "Composite-based estimation by Wold's algorithm: no distributional assumption, a small sample is "
        "enough and formative measurement is allowed. The measurement model is assessed first (loadings, "
        "alpha, rho_A, rho_c, AVE, Fornell-Larcker, HTMT), then the structural model (paths, f², R², Q²), "
        "with bootstrap intervals for inference.",
        "تقدير قائم على الدرجات المركّبة بخوارزمية وولد: لا يفترض توزيعاً معيناً، وتكفيه عيّنة صغيرة، "
        "ويسمح بالقياس التكويني. ويُقدَّر أنموذج القياس أولاً (التشبّعات وألفا وrho_A وrho_c والتباين "
        "المستخلَص وفورنل-لاركر وHTMT)، ثم الأنموذج البنائي (المسارات وf² ومعامل التحديد وQ²)، "
        "مع فترات إعادة المعاينة للاستدلال."))
    st.markdown("##### " + tr("1. Measurement model", "1. أنموذج القياس"))
    st.caption(tr("Name each construct and pick its indicators. Indicators sharing a prefix are grouped for "
                  "you as a starting point.",
                  "سمِّ كل بناء واختر مؤشراته. والمؤشرات التي تشترك في بادئة مجمَّعة لك بداية."))
    groups = _prefix_blocks(num)
    k = int(st.number_input(tr("How many constructs?", "كم عدد البناءات؟"), 2, 8,
                            min(max(len(groups), 2), 4), key="pls_k"))
    mm, modes, taken = {}, {}, set()
    cols = st.columns(2)
    names = list(groups.keys())
    for i in range(k):
        with cols[i % 2]:
            dn = names[i] if i < len(names) else f"C{i + 1}"
            nm = st.text_input(tr(f"Construct {i + 1}", f"البناء {i + 1}"), value=dn, key=f"pls_n{i}")
            items = st.multiselect(tr("Indicators", "المؤشرات"), num,
                                   default=[c for c in groups.get(dn, []) if c not in taken][:6],
                                   key=f"pls_i{i}")
            modes[nm] = "B" if st.checkbox(tr("Formative (Mode B)", "تكويني (النمط B)"), value=False,
                                           key=f"pls_m{i}",
                                           help=tr("Mode B weights the indicators by regression: for a "
                                                   "construct built from facets that need not correlate.",
                                                   "يوزن النمط B المؤشرات بالانحدار: لبناءٍ مؤلَّف من أوجه "
                                                   "لا يلزم أن ترتبط.")) else "A"
            if nm and items:
                mm[nm] = items
                taken.update(items)
    if len(mm) < 2:
        st.info(tr("Define at least two constructs with indicators.", "عرِّف بناءين على الأقل بمؤشراتهما."))
        return
    st.markdown("##### " + tr("2. Structural model", "2. الأنموذج البنائي"))
    cons = list(mm.keys())
    structure = {}
    cols = st.columns(2)
    for i, c in enumerate(cons):
        with cols[i % 2]:
            pre = st.multiselect(tr(f"{c} ← predictors", f"{c} ← المتغيّرات المستقلة"),
                                 [x for x in cons if x != c],
                                 default=[cons[i - 1]] if i > 0 else [], key=f"pls_s{i}")
            if pre:
                structure[c] = pre
    if not structure:
        st.info(tr("Draw at least one structural path.", "ارسم مساراً بنائياً واحداً على الأقل."))
        return
    c1, c2, c3, c4 = st.columns(4)
    scheme = c1.selectbox(tr("Inner weighting", "الأوزان الداخلية"), ["path", "factorial", "centroid"],
                          key="pls_scheme")
    n_boot = int(c2.number_input(tr("Bootstrap samples", "عيّنات إعادة المعاينة"), 0, 10000, 0, step=500,
                                 key="pls_boot"))
    blind = int(c3.number_input(tr("Blindfolding omission distance (0 = skip Q²)",
                                   "مسافة حجب التعمية (0 = بلا Q²)"), 0, 12, 7, key="pls_blind"))
    c4.checkbox(tr("Report standardised paths", "عرض المسارات المعيارية"), value=True,
                              key="pls_std", disabled=True,
                              help=tr("PLS-SEM always works on standardised composites.",
                                      "تعمل هذه الطريقة دائماً على درجات مركّبة معيارية."))
    if not st.button(tr("▶️ Estimate the model", "▶️ تقدير الأنموذج"), key="pls_run", type="primary"):
        st.info(tr("Set up the model, then press Estimate.", "اضبط الأنموذج ثم اضغط «تقدير»."))
        return
    with st.spinner(tr("Running the algorithm…", "جارٍ تنفيذ الخوارزمية…")):
        try:
            g = _fit_pls(df, mm, structure, modes, scheme, n_boot, blind, 20250)
        except (ValueError, KeyError, np.linalg.LinAlgError) as ex:
            st.error(tr(f"The model could not be estimated: {ex}", f"لم يتسنَّ تقدير الأنموذج: {ex}"))
            return
    cc = st.columns(4)
    cc[0].metric(tr("Iterations", "عدد الدورات"), g.iterations,
                 help=tr("Wold's algorithm stops when the outer weights stop moving.",
                         "تتوقف خوارزمية وولد عند استقرار الأوزان الخارجية."))
    cc[1].metric("SRMR", f"{g.fit['SRMR']:.4f}", help=tr("≤ 0.08 is the usual limit", "الحد المعتاد ≤ 0.08"))
    cc[2].metric(tr("Max HTMT", "أقصى HTMT"), f"{g.discriminant['max htmt']:.3f}"
                 if np.isfinite(g.discriminant.get("max htmt", np.nan)) else "—")
    cc[3].metric(tr("Mean R²", "متوسط معامل التحديد"), f"{g.r2['R²'].mean():.3f}")
    st.markdown("##### " + tr("Measurement model", "أنموذج القياس"))
    st.caption(tr("A reflective loading of 0.70 or more, rho_c of 0.70 or more and AVE of 0.50 or more are "
                  "the conventional limits; for a formative construct the weight and the VIF are what matter.",
                  "الحدود المتعارفة: تشبّع انعكاسي ≥ 0.70، وrho_c ≥ 0.70، وتباين مستخلَص ≥ 0.50؛ أما البناء "
                  "التكويني فالمهم فيه الوزن ومعامل تضخم التباين."))
    _semtable(_pls_outer(g), height=min(60 + 32 * len(g.loadings), 420))
    _semtable(g.reliability)
    _pls_rel_chart(g)
    with st.expander(tr("Discriminant validity", "الصدق التمييزي"), expanded=True):
        d = g.discriminant
        st.markdown("**" + tr("HTMT ratios (0.85 is the upper limit)", "نسب HTMT (الحد الأعلى 0.85)") + "**")
        _semtable(d["htmt"], 3)
        st.markdown("**" + tr("Fornell-Larcker (√AVE on the diagonal)", "فورنل-لاركر (الجذر على القطر)") + "**")
        _semtable(d["fornell_larcker"], 3)
        ok = d.get("htmt_ok") and d.get("fornell_larcker_ok")
        (st.success if ok else st.warning)(tr(
            "Both criteria are met." if ok else "At least one criterion is not met: the constructs overlap "
                                                "more than the model assumes.",
            "المحكّان متحققان." if ok else "محكٌّ واحد على الأقل غير متحقق: فالبناءات متداخلة أكثر مما "
                                           "يفترضه الأنموذج."))
    st.markdown("##### " + tr("Structural model", "الأنموذج البنائي"))
    _semtable(g.paths)
    _semtable(g.r2)
    if len(g.effects):
        st.markdown("**" + tr("Total effects", "الآثار الكلية") + "**")
        _semtable(g.effects)
    _pls_path_chart(g)
    with st.expander(tr("Collinearity and predictive relevance", "الخطّية المتعددة والقدرة التنبؤية")):
        st.markdown("**" + tr("Among the predictors of each construct", "بين متغيّرات كل بناء") + "**")
        _semtable(g.vif_structural)
        st.caption(tr("A VIF of 5 or more among the predictors of one construct makes its path coefficients "
                      "unstable and hard to interpret.",
                      "معامل تضخم تباين 5 أو أكثر بين متغيّرات بناءٍ واحد يجعل معاملات مساره غير مستقرة "
                      "وصعبة التفسير."))
        st.markdown("**" + tr("Among the indicators of each construct", "بين مؤشرات كل بناء") + "**")
        _semtable(g.vif, height=min(60 + 32 * len(g.vif), 320))
        st.caption(tr("For a formative construct this matters most: collinear indicators make its weights "
                      "unstable.",
                      "وهذا أهم ما يكون في البناء التكويني: فالمؤشرات المتداخلة تجعل أوزانه غير مستقرة."))
        if g.fit.get("Q²"):
            dists = g.fit.get("omission distance", {})
            q = pd.DataFrame({"Construct": list(g.fit["Q²"]), "Q²": list(g.fit["Q²"].values()),
                              "omission distance": [dists.get(k, blind) for k in g.fit["Q²"]]})
            _semtable(q)
            st.caption(tr("Q² above zero means the model predicts cases it did not see while estimating. The "
                          "omission distance is adjusted where the one you chose would divide the number of "
                          "indicators and leave a round with nothing to predict from.",
                          "قيمة Q² الموجبة تعني أن الأنموذج يتنبأ بحالات لم يرها في التقدير. وتُعدَّل مسافة "
                          "الحجب إذا كانت المسافة المختارة تقسم عدد المؤشرات فتترك دورةً بلا ما يُتنبأ منه."))
    if g.boot is not None and len(g.boot):
        with st.expander(tr("Bootstrap results", "نتائج إعادة المعاينة"), expanded=True):
            _semtable(g.boot, height=min(60 + 32 * len(g.boot), 420))
            st.caption(tr("PLS-SEM has no closed-form standard errors, so these percentile intervals are the "
                          "basis for every significance claim.",
                          "لا تعطي هذه الطريقة أخطاءً معيارية بصيغة مغلقة، فهذه الفترات المئينية هي أساس كل "
                          "حكم بالدلالة."))
    if g.scores is not None and len(g.scores):
        with st.expander(tr("Construct scores", "درجات البناءات")):
            _semtable(g.scores.head(20), height=380)
            csv_download(g.scores, "aetheris_pls_scores.csv", key="pls_scores_dl")
    txt = smr.interpret_pls(g, _lang())
    insight(txt)
    meth, refs = smr.methodology("plssem", _lang(), n=g.n, constructs=len(mm),
                                 items=sum(len(v) for v in mm.values()),
                                 paths=sum(len(v) for v in structure.values()), scheme=scheme, modes=modes,
                                 n_boot=n_boot)
    with st.expander(tr("📝 Methodology paragraph & references", "📝 فقرة المنهجية والمراجع")):
        st.text_area("m", meth, height=240, key="pls_meth", label_visibility="collapsed")
        st.markdown("**" + tr("References", "المراجع") + "**")
        for rr in refs:
            st.markdown(f"- {rr}")
    sheets = {tr("Loadings", "التشبّعات"): g.loadings, tr("Reliability", "الثبات"): g.reliability,
              tr("HTMT", "HTMT"): g.discriminant["htmt"],
              tr("Fornell-Larcker", "فورنل-لاركر"): g.discriminant["fornell_larcker"],
              tr("Paths", "المسارات"): g.paths, tr("R²", "معامل التحديد"): g.r2,
              tr("Total effects", "الآثار الكلية"): g.effects, tr("VIF", "تضخم التباين"): g.vif}
    if g.boot is not None and len(g.boot):
        sheets[tr("Bootstrap", "إعادة المعاينة")] = g.boot
    _mv_exports(sheets, "aetheris_plssem", "pls", meth, refs, txt, tr("PLS-SEM", "نمذجة PLS-SEM"))
    _mv_code(smr.code("plssem", measurement=mm, structure=structure), "pls_code")


def _pls_outer(g) -> pd.DataFrame:
    """The outer model as one readable table: each indicator with the construct it belongs to, its loading,
    its weight and the share of its variance the construct accounts for."""
    rows = []
    for con in g.loadings.columns:
        for item in g.loadings.index:
            lo = float(g.loadings.loc[item, con])
            if abs(lo) < 1e-12:
                continue
            rows.append({"Indicator": item, "Construct": con, "loading": lo,
                         "weight": float(g.weights.loc[item, con]), "communality": lo ** 2})
    return pd.DataFrame(rows)


def _prefix_blocks(cols, min_size: int = 2) -> dict:
    """Group column names by their leading letters, so an instrument's blocks are offered ready-made."""
    out = {}
    for c in cols:
        pre = "".join(ch_ for ch_ in str(c) if not ch_.isdigit()).rstrip("_- ").strip()
        if len(pre) >= 2:
            out.setdefault(pre, []).append(c)
    return {k: v for k, v in out.items() if len(v) >= min_size}


def _pls_rel_chart(g):
    pal = ch.PALETTES["academic"]
    rel = g.reliability
    fig = go.Figure()
    for i, col in enumerate(["alpha", "rhoA", "rhoC", "AVE"]):
        fig.add_trace(go.Bar(x=rel["Construct"], y=rel[col].astype(float), name=col,
                             marker_color=pal[i % len(pal)]))
    fig.add_hline(y=0.70, line_dash="dash", line_color="#333",
                  annotation_text=tr("0.70 reliability", "0.70 للثبات"))
    fig.add_hline(y=0.50, line_dash="dot", line_color="#777",
                  annotation_text=tr("0.50 AVE", "0.50 للتباين المستخلَص"))
    ch.style_academic(fig, tr("Reliability and convergent validity by construct",
                              "الثبات والصدق التقاربي لكل بناء"),
                      x_title="", y_title="", rtl=is_ar())
    st.plotly_chart(fig, config=ch.plotly_export_config("png", 3, "pls_reliability"), key="pls_rel_chart")


def _pls_path_chart(g):
    pal = ch.PALETTES["academic"]
    p = g.paths.copy()
    p["pair"] = p["From"].astype(str) + " → " + p["To"].astype(str)
    sig = ("p-value" in p.columns)
    fig = go.Figure(go.Bar(y=p["pair"], x=p["beta"].astype(float), orientation="h",
                           marker_color=[pal[0] if (not sig or v < 0.05) else "#c0392b"
                                         for v in (p["p-value"] if sig else p["beta"] * 0)],
                           text=[f"{v:.3f}" for v in p["beta"].astype(float)], textposition="outside"))
    ch.style_academic(fig, tr("Standardised path coefficients", "معاملات المسار المعيارية"),
                      x_title="β", y_title="", rtl=is_ar())
    st.plotly_chart(fig, config=ch.plotly_export_config("png", 3, "pls_paths"), key="pls_path_chart")
