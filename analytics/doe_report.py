# ==========================================
# Aetheris Research - Design of experiments: methodology, references, interpretation, code (v1.15)
# ==========================================
from __future__ import annotations


from analytics import doe

REFS = {
    "fisher": "Fisher, R. A. (1935). The Design of Experiments. Oliver & Boyd.",
    "cc": "Cochran, W. G. & Cox, G. M. (1957). Experimental Designs (2nd ed.). Wiley.",
    "gomez": "Gomez, K. A. & Gomez, A. A. (1984). Statistical Procedures for Agricultural Research (2nd ed.). Wiley.",
    "std": "Steel, R. G. D., Torrie, J. H. & Dickey, D. A. (1997). Principles and Procedures of Statistics: A Biometrical Approach (3rd ed.). McGraw-Hill.",
    "montgomery": "Montgomery, D. C. (2017). Design and Analysis of Experiments (9th ed.). Wiley.",
    "duncan": "Duncan, D. B. (1955). Multiple range and multiple F tests. Biometrics, 11(1), 1–42.",
    "tukey": "Tukey, J. W. (1949). Comparing individual means in the analysis of variance. Biometrics, 5(2), 99–114.",
    "kramer": "Kramer, C. Y. (1956). Extension of multiple range tests to group means with unequal numbers of replications. Biometrics, 12(3), 307–310.",
    "nonadd": "Tukey, J. W. (1949). One degree of freedom for non-additivity. Biometrics, 5(3), 232–242.",
    "keuls": "Keuls, M. (1952). The use of the studentized range in connection with an analysis of variance. Euphytica, 1(2), 112–122.",
    "scheffe": "Scheffé, H. (1953). A method for judging all contrasts in the analysis of variance. Biometrika, 40(1–2), 87–110.",
    "dunnett": "Dunnett, C. W. (1955). A multiple comparison procedure for comparing several treatments with a control. Journal of the American Statistical Association, 50(272), 1096–1121.",
    "bartlett": "Bartlett, M. S. (1937). Properties of sufficiency and statistical tests. Proceedings of the Royal Society of London A, 160(901), 268–282.",
    "bf": "Brown, M. B. & Forsythe, A. B. (1974). Robust tests for the equality of variances. Journal of the American Statistical Association, 69(346), 364–367.",
    "sw": "Shapiro, S. S. & Wilk, M. B. (1965). An analysis of variance test for normality (complete samples). Biometrika, 52(3–4), 591–611.",
    "mcintosh": "McIntosh, M. S. (1983). Analysis of combined experiments. Agronomy Journal, 75(1), 153–155.",
    "agricolae": "de Mendiburu, F. (2026). agricolae: Statistical Procedures for Agricultural Research (R package version 1.3-8).",
    "snedecor": "Snedecor, G. W. & Cochran, W. G. (1989). Statistical Methods (8th ed.). Iowa State University Press.",
}

DESIGN_TEXT = {
    "crd": ("a completely randomized design (CRD), in which the treatments were allocated to the experimental units entirely at random; "
            "model y_ij = μ + τ_i + ε_ij",
            "التصميم العشوائي الكامل (CRD) الذي توزَّع فيه المعاملات على الوحدات التجريبية عشوائياً تماماً؛ والنموذج y_ij = μ + τ_i + ε_ij"),
    "rcbd": ("a randomized complete block design (RCBD), with every treatment once in each block and randomization within blocks; "
             "model y_ij = μ + ρ_j + τ_i + ε_ij",
             "تصميم القطاعات العشوائية الكاملة (RCBD) بظهور كل معاملة مرة في كل قطاع والتوزيع العشوائي داخل القطاعات؛ والنموذج y_ij = μ + ρ_j + τ_i + ε_ij"),
    "latin": ("a Latin square design controlling two directions of field heterogeneity (rows and columns); model y_ijk = μ + ρ_i + γ_j + τ_k + ε_ijk",
              "تصميم المربع اللاتيني الذي يضبط اتجاهين لاختلاف التربة (الصفوف والأعمدة)؛ والنموذج y_ijk = μ + ρ_i + γ_j + τ_k + ε_ijk"),
    "fact_crd": ("a factorial arrangement of the treatments in a completely randomized design; model y = μ + main effects + all interactions + ε",
                 "ترتيب عاملي للمعاملات في تصميم عشوائي كامل؛ والنموذج y = μ + الآثار الرئيسية + كل التفاعلات + ε"),
    "fact_rcbd": ("a factorial arrangement of the treatments in a randomized complete block design; model y = μ + blocks + main effects + interactions + ε",
                  "ترتيب عاملي للمعاملات في تصميم القطاعات العشوائية الكاملة؛ والنموذج y = μ + القطاعات + الآثار الرئيسية + التفاعلات + ε"),
    "split_rcbd": ("a split-plot design in randomized complete blocks: main-plot treatments randomized to the main plots of each block, "
                   "sub-plot treatments randomized within each main plot. Main-plot effects were tested against error (a) (blocks × main plots), "
                   "sub-plot effects and the interaction against error (b)",
                   "تصميم القطع المنشقة في قطاعات عشوائية كاملة: توزَّع معاملات القطع الرئيسية عشوائياً على القطع الرئيسية في كل قطاع، ومعاملات القطع "
                   "الشقية عشوائياً داخل كل قطعة رئيسية. واختُبرت آثار القطع الرئيسية مقابل الخطأ (أ) (القطاعات × القطع الرئيسية)، وآثار القطع الشقية "
                   "والتفاعل مقابل الخطأ (ب)"),
    "split_crd": ("a split-plot design with completely randomized main plots; main-plot effects were tested against error (a) (replicates within "
                  "main-plot treatments), sub-plot effects and the interaction against error (b)",
                  "تصميم القطع المنشقة بقطع رئيسية عشوائية كاملة؛ واختُبرت آثار القطع الرئيسية مقابل الخطأ (أ) (المكررات داخل معاملات القطع الرئيسية)، "
                  "وآثار القطع الشقية والتفاعل مقابل الخطأ (ب)"),
    "splitsplit": ("a split-split-plot design in randomized complete blocks with three error strata: error (a) for the main-plot factor, error (b) "
                   "for the sub-plot factor and its interaction with the main plot, error (c) for the sub-sub-plot factor and its interactions",
                   "تصميم القطع المنشقة مرتين في قطاعات عشوائية كاملة بثلاثة أخطاء: الخطأ (أ) لعامل القطع الرئيسية، والخطأ (ب) لعامل القطع الشقية "
                   "وتفاعله مع الرئيسية، والخطأ (ج) لعامل القطع تحت الشقية وتفاعلاته"),
    "strip": ("a strip-plot (split-block) design: the horizontal factor in strips across each block, the vertical factor in strips at right "
              "angles; horizontal effects were tested against error (a), vertical effects against error (b) and the interaction against error (c)",
              "تصميم الشرائح المتعامدة: العامل الأفقي في شرائح عبر كل قطاع والعامل الرأسي في شرائح متعامدة عليها؛ واختُبرت الآثار الأفقية مقابل الخطأ "
              "(أ)، والرأسية مقابل الخطأ (ب)، والتفاعل مقابل الخطأ (ج)"),
    "nested": ("a nested (hierarchical) design in which the levels of the second factor occur within a single level of the first; the first factor "
               "was tested against the nested factor (random sub-units) and the nested factor against the residual",
               "تصميم متداخل (هرمي) تظهر فيه مستويات العامل الثاني داخل مستوى واحد من الأول؛ واختُبر العامل الأول مقابل العامل المتداخل (وحدات فرعية "
               "عشوائية) والعامل المتداخل مقابل البواقي"),
    "combined": ("a randomized complete block design repeated over environments (locations / seasons) and analysed jointly (McIntosh 1983): "
                 "environments were tested against blocks within environments, treatments against the treatment × environment interaction "
                 "(environments random) and the interaction against the pooled error, after Bartlett's test of the homogeneity of the "
                 "error variances of the separate analyses",
                 "تصميم قطاعات عشوائية كاملة مكرر عبر البيئات (المواقع / المواسم) ومحلل تجميعياً (McIntosh 1983): اختُبرت البيئات مقابل القطاعات داخل "
                 "البيئات، والمعاملات مقابل تفاعل المعاملات × البيئات (البيئات عشوائية)، والتفاعل مقابل الخطأ المجمع، بعد اختبار بارتلت لتجانس تباينات "
                 "الخطأ في التحليلات المنفردة"),
}
METHOD_TEXT = {
    "lsd": ("Fisher's least significant difference (LSD)", "اختبار أقل فرق معنوي (LSD) لفيشر", ("fisher",)),
    "bonferroni": ("the LSD test with Bonferroni-adjusted p-values", "اختبار LSD مع تعديل بونفيروني للقيم الاحتمالية", ("fisher",)),
    "tukey": ("Tukey's honestly significant difference (Tukey-Kramer for unequal replication)", "اختبار توكي للفرق الحقيقي المعنوي (توكي-كرامر عند عدم تساوي المكررات)", ("tukey", "kramer")),
    "duncan": ("Duncan's new multiple range test", "اختبار دنكن الجديد متعدد المدى", ("duncan",)),
    "snk": ("the Student-Newman-Keuls test", "اختبار ستيودنت-نيومان-كولز", ("keuls",)),
    "scheffe": ("Scheffé's test", "اختبار شيفيه", ("scheffe",)),
    "dunnett": ("Dunnett's test against the control", "اختبار دانيت للمقارنة بالشاهد", ("dunnett",)),
}


def methodology(design: str, method: str, alpha: float = 0.05, transform: str = "none", lang: str = "en") -> tuple[str, list]:
    de, da = DESIGN_TEXT[design]
    me, ma, mrefs = METHOD_TEXT.get(method, METHOD_TEXT["lsd"])
    tr_en = {"none": "", "sqrt": " Counts were square-root transformed (√(y + 0.5)) before analysis.",
             "log": " The response was log-transformed (ln(y + 1)) before analysis.",
             "arcsine": " Percentages were arcsine-square-root (angular) transformed before analysis."}[transform]
    tr_ar = {"none": "", "sqrt": " وحُوِّلت الأعداد بالجذر التربيعي (√(y + 0.5)) قبل التحليل.", "log": " وحُوِّل المتغير لوغاريتمياً (ln(y + 1)) قبل التحليل.",
             "arcsine": " وحُوِّلت النسب المئوية بتحويل الزاوية (arcsin √p) قبل التحليل."}[transform]
    en = (f"The experiment was laid out in {de}. Data were subjected to analysis of variance (sequential sums of squares in design order), "
          f"and the coefficient of variation was computed for each error stratum. Treatment means were separated with {me} at the "
          f"{100 * alpha:g}% level; means sharing a letter do not differ significantly. The normality of the residuals was checked with the "
          f"Shapiro-Wilk test and the homogeneity of variances with Bartlett's and the Brown-Forsythe (Levene) tests" +
          (", and the additivity of block and treatment effects with Tukey's one-degree-of-freedom test" if design == "rcbd" else "") +
          f".{tr_en} Computations followed Gomez & Gomez (1984) and Steel, Torrie & Dickey (1997) and were verified against the R package agricolae.")
    ar = (f"نُفِّذت التجربة في {da}. وأُخضعت البيانات لتحليل التباين (مجاميع المربعات المتتابعة بترتيب التصميم)، وحُسب معامل الاختلاف لكل مستوى "
          f"من مستويات الخطأ. وقورنت متوسطات المعاملات باستخدام {ma} عند مستوى معنوية {100 * alpha:g}%؛ والمتوسطات التي تشترك في حرف لا تختلف "
          f"معنوياً. وتُحقِّق من طبيعية البواقي باختبار شابيرو-ويلك، ومن تجانس التباين باختباري بارتلت وبراون-فورسايث (ليفين)" +
          ("، ومن جمعية أثري القطاعات والمعاملات باختبار توكي ذي درجة الحرية الواحدة" if design == "rcbd" else "") +
          f".{tr_ar} واتُّبعت في الحسابات منهجية Gomez & Gomez (1984) وSteel وTorrie وDickey (1997) وتحقَّق منها مقابل حزمة agricolae في R.")
    keys = ["fisher", "cc", "gomez", "std", "montgomery"] + list(mrefs) + ["sw", "bartlett", "bf", "agricolae"]
    if design == "rcbd":
        keys.append("nonadd")
    if design == "combined":
        keys.append("mcintosh")
    return (ar if lang == "ar" else en), [REFS[k] for k in dict.fromkeys(keys)]


def _p(p):
    return "< 0.001" if p < 0.001 else f"= {p:.3f}"


def interpret(a: doe.Anova, seps: dict, alpha: float = 0.05, assumptions=None, lang: str = "en") -> str:
    """Plain-language reading of the ANOVA, CVs, mean separation and assumptions."""
    out = []
    t = a.table
    tested = t[t["F"].notna()]
    for _, r in tested.iterrows():
        src = r["Source"]
        if src in ("Block", "Row", "Column") or src.startswith("Block"):
            continue
        sig = r["p-value"] <= alpha
        if lang == "ar":
            out.append(f"• {src}: F({int(r['df'])}) = {r['F']:.2f}، p {_p(r['p-value'])} — " + ("أثر معنوي." if sig else "أثر غير معنوي."))
        else:
            out.append(f"• {src}: F({int(r['df'])}) = {r['F']:.2f}, p {_p(r['p-value'])} — " + ("significant effect." if sig else "not significant."))
    inter = tested[tested["Source"].str.contains(":") & ~tested["Source"].str.startswith("Block")]
    if len(inter) and (inter["p-value"] <= alpha).any():
        nm = inter.loc[inter["p-value"].idxmin(), "Source"]
        out.append(f"• التفاعل {nm} معنوي: يختلف أثر أحد العاملين باختلاف مستوى الآخر، فتُفسَّر متوسطات التوليفات (الجدول الثنائي) لا المتوسطات الرئيسية وحدها."
                   if lang == "ar" else
                   f"• The {nm} interaction is significant: the effect of one factor depends on the level of the other, so interpret the "
                   "combination means (two-way table) rather than the main-effect means alone.")
    for k, cv in a.cv().items():
        q = ("ممتاز" if cv < 10 else ("مقبول" if cv < 20 else "مرتفع — راجع الدقة التجريبية")) if lang == "ar" else \
            ("good precision" if cv < 10 else ("acceptable" if cv < 20 else "high — check experimental precision"))
        out.append(f"• معامل الاختلاف ({k}) = {cv:.1f}% ({q})." if lang == "ar" else f"• CV ({k}) = {cv:.1f}% ({q}).")
    for eff, s in seps.items():
        mt = s["means"]
        if s["method"] == "dunnett" or mt.empty:
            continue
        top = mt.iloc[0]
        same = mt[mt["Groups"].map(lambda g: bool(set(str(g)) & set(str(top["Groups"]))))]["Treatment"].tolist()
        if lang == "ar":
            out.append(f"• أعلى متوسط لـ {eff}: {top['Treatment']} ({top['Mean']:.3f} {top['Groups']})" +
                       (f"، ولا يختلف معنوياً عن: {', '.join(map(str, same[1:]))}." if len(same) > 1 else "، ويتفوق معنوياً على بقية المستويات."))
        else:
            out.append(f"• Highest mean for {eff}: {top['Treatment']} ({top['Mean']:.3f} {top['Groups']})" +
                       (f", not significantly different from: {', '.join(map(str, same[1:]))}." if len(same) > 1 else ", significantly above all other levels."))
    if assumptions is not None and len(assumptions):
        bad = assumptions[assumptions["p-value"] <= alpha]["Test"].tolist()
        if bad:
            out.append("• لم يتحقق الافتراض: " + "، ".join(bad) + " — جرّب تحويل البيانات أو البديل اللامعلمي." if lang == "ar" else
                       "• Assumption not met: " + ", ".join(bad) + " — consider a transformation or the non-parametric alternative.")
        else:
            out.append("• تحققت افتراضات تحليل التباين (الطبيعية وتجانس التباين" + ("والجمعية" if a.design == "rcbd" else "") + ")." if lang == "ar" else
                       "• The ANOVA assumptions hold (normality, homogeneity of variances" + (", additivity" if a.design == "rcbd" else "") + ").")
    if not a.balanced:
        out.append("• البيانات غير متوازنة: مجاميع المربعات متتابعة (النوع الأول) وتعتمد على ترتيب الحدود." if lang == "ar" else
                   "• The data are unbalanced: sums of squares are sequential (type I) and depend on the order of terms.")
    return "\n".join(out)


# --------------------------------------------------------------------------------------------- code
def _f(x):
    return f"`{x}`" if any(ch in x for ch in " -()%/") else x


def code(design: str, y: str, f: dict, method: str = "lsd", file_name: str = "your_data.csv") -> dict:
    g = f.get
    rfun = {"lsd": "LSD.test(m, '{t}')", "bonferroni": "LSD.test(m, '{t}', p.adj = 'bonferroni')", "tukey": "HSD.test(m, '{t}')",
            "duncan": "duncan.test(m, '{t}')", "snk": "SNK.test(m, '{t}')", "scheffe": "scheffe.test(m, '{t}')", "dunnett": None}[method]
    r = ["library(agricolae)", f"d <- read.csv('{file_name}', stringsAsFactors = TRUE)"]
    for c in f.values():
        if c:
            r.append(f"d${c} <- factor(d${c})")
    py = ["import pandas as pd, statsmodels.api as sm, statsmodels.formula.api as smf",
          "from statsmodels.stats.multicomp import pairwise_tukeyhsd", f"d = pd.read_csv('{file_name}')"]
    stt = [f'import delimited "{file_name}", clear varnames(1)']
    Q = lambda c: f"Q('{c}')"
    if design in ("crd", "rcbd", "latin", "fact_crd", "fact_rcbd"):
        fac = [x for x in (g("treatment"), g("A"), g("B"), g("C")) if x]
        blocks = {"rcbd": [g("block")], "fact_rcbd": [g("block")], "latin": [g("row"), g("column")]}.get(design, [])
        rhs = " + ".join([_f(b) for b in blocks] + ["*".join(_f(x) for x in fac)])
        r += [f"m <- aov({_f(y)} ~ {rhs}, data = d)", "summary(m); cv.model(m)"]
        if rfun:
            r.append("out <- " + rfun.format(t=fac[0] if len(fac) == 1 else "', '".join(fac)) + "; out$groups")
        else:
            r += ["library(multcomp)", f"summary(glht(m, linfct = mcp({fac[0]} = 'Dunnett')))"]
        if design == "rcbd":
            r.append(f"nonadditivity(d${y}, d${g('block')}, d${fac[0]}, df.residual(m), deviance(m) / df.residual(m))")
        pr = " + ".join([f"C({Q(b)})" for b in blocks] + ["*".join(f"C({Q(x)})" for x in fac)])
        py += [f"m = smf.ols(\"{Q(y)} ~ {pr}\", data=d).fit()", "print(sm.stats.anova_lm(m, typ=1))",
               f"print(pairwise_tukeyhsd(d['{y}'], d['{fac[0]}']))"]
        stt += ["anova " + y + " " + " ".join(blocks + ["##".join(fac)]), f"pwcompare {fac[0]}, mcompare(tukey) effects"]
    elif design in ("split_rcbd", "split_crd"):
        R, M, S = (g("block") or g("rep")), g("main"), g("sub")
        if design == "split_rcbd":
            r += [f"s <- with(d, sp.plot({R}, {M}, {S}, {_f(y)}))",
                  f"with(d, LSD.test({_f(y)}, {M}, s$gl.a, s$Ea, console = TRUE))", f"with(d, LSD.test({_f(y)}, {S}, s$gl.b, s$Eb, console = TRUE))",
                  f"m <- aov({_f(y)} ~ {R} + {M} * {S} + Error({R}/{M}), data = d); summary(m)"]
            stt += [f"anova {y} {R} {M} / {R}#{M} {S} {M}#{S}"]
        else:
            r += [f"m <- aov({_f(y)} ~ {M} * {S} + Error({M}:{R}), data = d); summary(m)"]
            stt += [f"anova {y} {M} / {R}|{M} {S} {M}#{S}"]
        py += [f"full = smf.ols(\"{Q(y)} ~ C({Q(R)}) + C({Q(M)}) + C({Q(R)}):C({Q(M)}) + C({Q(S)}) + C({Q(M)}):C({Q(S)})\", data=d).fit()",
               "t = sm.stats.anova_lm(full, typ=1); print(t)",
               "# test the main-plot factor against error (a) = blocks × main plots:",
               f"Ea = t.loc[\"C({Q(R)}):C({Q(M)})\", 'mean_sq']; F_main = t.loc[\"C({Q(M)})\", 'mean_sq'] / Ea; print('F main =', F_main)"]
    elif design == "splitsplit":
        R, M, S, SS = g("block"), g("main"), g("sub"), g("subsub")
        r += [f"s <- with(d, ssp.plot({R}, {M}, {S}, {SS}, {_f(y)}))", f"m <- aov({_f(y)} ~ {R} + {M}*{S}*{SS} + Error({R}/{M}/{S}), data = d); summary(m)"]
        stt += [f"anova {y} {R} {M} / {R}#{M} {S} {M}#{S} / {R}#{M}#{S} {SS} {M}#{SS} {S}#{SS} {M}#{S}#{SS}"]
        py += ["# fit the full model with C(block):C(main) and C(block):C(main):C(sub) as error terms, then form F ratios as in the table"]
    elif design == "strip":
        R, H, V = g("block"), g("horizontal"), g("vertical")
        r += [f"s <- with(d, strip.plot({R}, {H}, {V}, {_f(y)}))", f"m <- aov({_f(y)} ~ {R} + {H} * {V} + Error({R}/({H} * {V})), data = d); summary(m)"]
        stt += [f"anova {y} {R} {H} / {R}#{H} {V} / {R}#{V} {H}#{V}"]
        py += ["# error (a) = block × horizontal, error (b) = block × vertical, error (c) = residual"]
    elif design == "nested":
        A_, B_ = g("A"), g("B_in_A")
        r += [f"m <- aov({_f(y)} ~ {A_} + Error({A_}:{B_}), data = d); summary(m)"]
        stt += [f"anova {y} {A_} / {B_}|{A_} /"]
        py += [f"m = smf.ols(\"{Q(y)} ~ C({Q(A_)}) + C({Q(A_)}):C({Q(B_)})\", data=d).fit(); t = sm.stats.anova_lm(m, typ=1); print(t)"]
    elif design == "combined":
        E, R, T = g("env"), g("block"), g("treatment")
        r += [f"m <- aov({_f(y)} ~ {E} + {E}:{R} + {T} + {E}:{T}, data = d); t <- summary(m)[[1]]; t",
              f"# genotypes against G×E: F = t['{T}', 'Mean Sq'] / t['{E}:{T}', 'Mean Sq']",
              "# Bartlett's test of the homogeneity of the error variances of the separate analyses",
              f"fits <- lapply(split(d, d${E}), function(g) aov({_f(y)} ~ {R} + {T}, data = droplevels(g)))",
              "ms <- sapply(fits, function(m) deviance(m) / df.residual(m)); dfe <- sapply(fits, df.residual); N <- sum(dfe); k <- length(ms)",
              "chi <- (N * log(sum(dfe * ms) / N) - sum(dfe * log(ms))) / (1 + (sum(1 / dfe) - 1 / N) / (3 * (k - 1)))",
              "c(chi2 = chi, p = pchisq(chi, k - 1, lower.tail = FALSE))"]
        stt += [f"anova {y} {E} / {R}|{E} {T} {E}#{T}"]
        py += [f"m = smf.ols(\"{Q(y)} ~ C({Q(E)}) + C({Q(E)}):C({Q(R)}) + C({Q(T)}) + C({Q(E)}):C({Q(T)})\", data=d).fit(); print(sm.stats.anova_lm(m, typ=1))"]
    return {"R": "\n".join(r), "Python": "\n".join(py), "Stata": "\n".join(stt)}
