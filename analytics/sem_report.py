# ==========================================
# Aetheris Research - v1.17 methodology, references, interpretation and code
# ==========================================
"""Reporting for structural equation modelling, path analysis, PLS-SEM, MANOVA and MANCOVA."""
from __future__ import annotations

import numpy as np

REFS = {
    "wright": "Wright, S. (1934). The method of path coefficients. Annals of Mathematical Statistics, 5(3), 161–215.",
    "joreskog70": "Jöreskog, K. G. (1970). A general method for analysis of covariance structures. Biometrika, 57(2), 239–251.",
    "bollen": "Bollen, K. A. (1989). Structural Equations with Latent Variables. Wiley.",
    "kline": "Kline, R. B. (2023). Principles and Practice of Structural Equation Modeling (5th ed.). Guilford Press.",
    "byrne": "Byrne, B. M. (2016). Structural Equation Modeling with AMOS (3rd ed.). Routledge.",
    "huhentler": "Hu, L. & Bentler, P. M. (1999). Cutoff criteria for fit indexes in covariance structure analysis. Structural Equation Modeling, 6(1), 1–55.",
    "browne93": "Browne, M. W. & Cudeck, R. (1993). Alternative ways of assessing model fit. In K. A. Bollen & J. S. Long (Eds.), Testing Structural Equation Models (pp. 136–162). Sage.",
    "bentler90": "Bentler, P. M. (1990). Comparative fit indexes in structural models. Psychological Bulletin, 107(2), 238–246.",
    "satorra": "Satorra, A. & Bentler, P. M. (2001). A scaled difference chi-square test statistic for moment structure analysis. Psychometrika, 66(4), 507–514.",
    "sorbom": "Sörbom, D. (1989). Model modification. Psychometrika, 54(3), 371–384.",
    "rosseel": "Rosseel, Y. (2012). lavaan: an R package for structural equation modeling. Journal of Statistical Software, 48(2), 1–36.",
    "sobel": "Sobel, M. E. (1982). Asymptotic confidence intervals for indirect effects in structural equation models. Sociological Methodology, 13, 290–312.",
    "preacher": "Preacher, K. J. & Hayes, A. F. (2008). Asymptotic and resampling strategies for assessing and comparing indirect effects in multiple mediator models. Behavior Research Methods, 40(3), 879–891.",
    "maccallum": "MacCallum, R. C., Browne, M. W. & Sugawara, H. M. (1996). Power analysis and determination of sample size for covariance structure modeling. Psychological Methods, 1(2), 130–149.",
    "wold": "Wold, H. (1982). Soft modelling: the basic design and some extensions. In K. G. Jöreskog & H. Wold (Eds.), Systems Under Indirect Observation (Vol. 2, pp. 1–54). North-Holland.",
    "lohmoller": "Lohmöller, J.-B. (1989). Latent Variable Path Modeling with Partial Least Squares. Physica-Verlag.",
    "hair22": "Hair, J. F., Hult, G. T. M., Ringle, C. M. & Sarstedt, M. (2022). A Primer on Partial Least Squares Structural Equation Modeling (3rd ed.). Sage.",
    "henseler15": "Henseler, J., Ringle, C. M. & Sarstedt, M. (2015). A new criterion for assessing discriminant validity in variance-based structural equation modeling. Journal of the Academy of Marketing Science, 43(1), 115–135.",
    "henseler09": "Henseler, J., Ringle, C. M. & Sinkovics, R. R. (2009). The use of partial least squares path modeling in international marketing. Advances in International Marketing, 20, 277–319.",
    "dijkstra": "Dijkstra, T. K. & Henseler, J. (2015). Consistent partial least squares path modeling. MIS Quarterly, 39(2), 297–316.",
    "fornell": "Fornell, C. & Larcker, D. F. (1981). Evaluating structural equation models with unobservable variables and measurement error. Journal of Marketing Research, 18(1), 39–50.",
    "stone": "Stone, M. (1974). Cross-validatory choice and assessment of statistical predictions. Journal of the Royal Statistical Society, Series B, 36(2), 111–147.",
    "geisser": "Geisser, S. (1974). A predictive approach to the random effect model. Biometrika, 61(1), 101–107.",
    "shmueli": "Shmueli, G., Sarstedt, M., Hair, J. F. et al. (2019). Predictive model assessment in PLS-SEM. European Journal of Marketing, 53(11), 2322–2347.",
    "ray": "Ray, S., Danks, N. P. & Calero Valdez, A. (2022). seminr: Building and Estimating Structural Equation Models (R package).",
    "wilks": "Wilks, S. S. (1932). Certain generalizations in the analysis of variance. Biometrika, 24(3–4), 471–494.",
    "pillai": "Pillai, K. C. S. (1955). Some new test criteria in multivariate analysis. Annals of Mathematical Statistics, 26(1), 117–121.",
    "hotelling": "Hotelling, H. (1951). A generalized T test and measure of multivariate dispersion. Proceedings of the Second Berkeley Symposium, 23–41.",
    "roy": "Roy, S. N. (1953). On a heuristic method of test construction and its use in multivariate analysis. Annals of Mathematical Statistics, 24(2), 220–238.",
    "rao": "Rao, C. R. (1951). An asymptotic expansion of the distribution of Wilks' criterion. Bulletin of the International Statistical Institute, 33, 177–180.",
    "box": "Box, G. E. P. (1949). A general distribution theory for a class of likelihood criteria. Biometrika, 36(3–4), 317–346.",
    "mardia": "Mardia, K. V. (1970). Measures of multivariate skewness and kurtosis with applications. Biometrika, 57(3), 519–530.",
    "henze": "Henze, N. & Zirkler, B. (1990). A class of invariant consistent tests for multivariate normality. Communications in Statistics, 19(10), 3595–3617.",
    "tabachnick": "Tabachnick, B. G. & Fidell, L. S. (2019). Using Multivariate Statistics (7th ed.). Pearson.",
    "stevens": "Stevens, J. P. (2009). Applied Multivariate Statistics for the Social Sciences (5th ed.). Routledge.",
    "huberty": "Huberty, C. J. & Olejnik, S. (2006). Applied MANOVA and Discriminant Analysis (2nd ed.). Wiley.",
    "olson": "Olson, C. L. (1976). On choosing a test statistic in multivariate analysis of variance. Psychological Bulletin, 83(4), 579–586.",
    "fox": "Fox, J. & Weisberg, S. (2019). An R Companion to Applied Regression (3rd ed.). Sage.",
    "friendly": "Friendly, M. (2010). HE plots for repeated measures designs. Journal of Statistical Software, 37(4), 1–40.",
    "cohen": "Cohen, J. (1988). Statistical Power Analysis for the Behavioral Sciences (2nd ed.). Erlbaum.",
}


def methodology(topic: str, lang: str = "en", **kw) -> tuple[str, list]:
    """The first parameter is named `topic`, not `kind`, so a reporter below may take a `kind` of
    its own (a dynamic-programming variant, a location model) without colliding with it. That
    collision is silent in the worst way: Streamlit's guard turns the TypeError into a warning and
    the page renders empty.
    """
    return {"sem": _sem, "path": _path, "plssem": _pls, "manova": _manova,
            "discriminant": _disc}[topic](lang, **kw)


def _p(p, lang="en"):
    if not np.isfinite(p):
        return "—"
    return ("p < 0.001" if p < 0.001 else f"p = {p:.3f}")


# --------------------------------------------------------------------------------------------- methodology
def _sem(lang, n=0, p=0, latent=0, paths=0, std_lv=False, chisq=0.0, dof=0, cfi=0.0, tli=0.0, rmsea=0.0,
         srmr=0.0, boot=0, **kw):
    en = (f"The hypothesised model, with {latent} latent variables measured by {p} indicators and {paths} "
          f"structural paths, was estimated on {n} cases by maximum likelihood on the covariance matrix. "
          + ("The variance of every latent variable was fixed to one, so that all loadings are free and the "
             "latent variables are on a standardised scale. " if std_lv else
             "The first loading of each latent variable was fixed to one to set its scale. ")
          + "The measurement and structural parts were estimated simultaneously, so that the structural "
            "coefficients are corrected for the unreliability of the indicators — the reason a latent model is "
            "preferred to a regression on composite scores. Fit was judged on several indices rather than the "
            "chi-square alone, which rejects even a well-fitting model in a large sample: the comparative fit "
            "index and the Tucker-Lewis index against the independence model, the root mean square error of "
            "approximation with its 90% confidence interval and its test of close fit, and the standardised "
            "root mean square residual, against the thresholds of Hu and Bentler (1999). The direct, indirect "
            "and total effect of every variable on every other was read off (I − B)⁻¹, and the standard error "
            "of each was obtained by the delta method"
          + (f"; the indirect effects were also given percentile intervals from {boot} bootstrap samples, "
             "because the sampling distribution of a product of coefficients is skewed. " if boot else
             ". The modification indices were inspected, but no respecification was made that theory could not "
             "justify, since fitting a model to its own residuals turns a test of the hypothesis into a "
             "description of the sample. "))
    ar = (f"قُدِّر الأنموذج المفترض، وفيه {latent} متغيّراً كامناً تقيسها {p} مؤشراً و{paths} مساراً بنائياً، "
          f"على {n} حالة بطريقة الإمكان الأعظم على مصفوفة التغاير. "
          + ("وثُبِّت تباين كل متغيّر كامن عند واحد، فصارت كل التشبّعات حرة والمتغيّرات الكامنة على مقياس "
             "معياري. " if std_lv else "وثُبِّت أول تشبّع في كل متغيّر كامن عند واحد لتحديد مقياسه. ")
          + "وقُدِّر الجزءان القياسي والبنائي في الوقت نفسه، فتكون المعاملات البنائية مصحَّحة من أثر عدم ثبات "
            "المؤشرات، وهو سبب تفضيل الأنموذج الكامن على انحدارٍ على درجات مركّبة. وحُكم على المطابقة بعدة "
            "مؤشرات لا بمربع كاي وحده لأنه يرفض حتى الأنموذج الجيد في العيّنات الكبيرة: مؤشر المطابقة المقارن "
            "ومؤشر تاكر-لويس في مقابل أنموذج الاستقلال، وجذر متوسط مربعات خطأ التقريب بفترة ثقته عند 90% "
            "واختبار المطابقة القريبة، وجذر متوسط مربعات البواقي المعياري، في مقابل محكّات هيو وبنتلر (1999). "
            "وقُرئ الأثر المباشر وغير المباشر والكلي لكل متغيّر في كل متغيّر آخر من المصفوفة (I − B)⁻¹، "
            "وحُسب الخطأ المعياري لكل منها بطريقة دلتا"
          + (f"؛ وأُضيفت للآثار غير المباشرة فتراتٌ مئينية من {boot} عيّنة إعادة معاينة، لأن التوزيع الاحتمالي "
             "لحاصل ضرب معاملين ملتوٍ. " if boot else
             ". وفُحصت مؤشرات التعديل، ولم يُجرَ أي تعديل لا تسنده النظرية، لأن مطابقة الأنموذج على بواقيه "
             "تحوّل اختبار الفرض إلى وصف للعيّنة. "))
    return (ar if lang == "ar" else en), [REFS[x] for x in ("joreskog70", "bollen", "kline", "huhentler",
                                                            "browne93", "bentler90", "sorbom", "rosseel",
                                                            "sobel", "preacher")]


def _path(lang, n=0, nodes=0, paths=0, saturated=False, **kw):
    en = (f"The hypothesised causal structure among the {nodes} observed variables, with {paths} directed "
          f"paths, was estimated as a path model on {n} cases by maximum likelihood on the covariance matrix. "
          + ("The model is just-identified, so it reproduces the covariance matrix exactly and the fit indices "
             "carry no information; the coefficients and the decomposition of effects are what the analysis "
             "provides. " if saturated else
             "Because the model is over-identified it can be tested: the chi-square compares the covariance "
             "matrix it implies with the observed one, and the fit indices are reported alongside. ")
          + "Path analysis assumes that the variables are measured without error, which a latent model does "
            "not; where an indicator set is available the latent form is preferable. Each coefficient is the "
            "effect of one variable on another holding the other variables in that equation constant, and the "
            "total effect is the sum of the direct path and every route through the intervening variables.")
    ar = (f"قُدِّرت البنية السببية المفترضة بين المتغيّرات المقيسة الـ{nodes}، وفيها {paths} مساراً موجَّهاً، "
          f"أنموذجَ مسارٍ على {n} حالة بطريقة الإمكان الأعظم على مصفوفة التغاير. "
          + ("والأنموذج محدَّد تماماً، فهو يعيد إنتاج مصفوفة التغاير بالضبط ولا تحمل مؤشرات المطابقة معلومةً "
             "عنه؛ وما يقدّمه التحليل هو المعاملات وتفكيك الآثار. " if saturated else
             "ولأن الأنموذج زائد التحديد فهو قابل للاختبار: يقارن مربع كاي مصفوفة التغاير التي يفترضها "
             "بالمصفوفة الملاحظة، وتُعرض مؤشرات المطابقة إلى جانبه. ")
          + "ويفترض تحليل المسار أن المتغيّرات مقيسة دون خطأ، وهو ما لا يفترضه الأنموذج الكامن؛ فإذا توافرت "
            "مؤشرات للقياس كانت الصورة الكامنة أفضل. وكل معامل هو أثر متغيّر في آخر مع تثبيت بقية متغيّرات "
            "المعادلة، والأثر الكلي مجموع المسار المباشر وكل الطرق التي تمرّ بالمتغيّرات الوسيطة.")
    return (ar if lang == "ar" else en), [REFS[x] for x in ("wright", "bollen", "kline", "rosseel", "sobel")]


def _pls(lang, n=0, constructs=0, items=0, paths=0, scheme="path", modes=None, n_boot=0, **kw):
    formative = sum(1 for v in (modes or {}).values() if v == "B")
    en = (f"The model, with {constructs} constructs measured by {items} indicators and {paths} structural "
          f"paths, was estimated on {n} cases by partial least squares path modelling. PLS-SEM was chosen "
          "rather than covariance-based estimation because it makes no distributional assumption, works in a "
          "small sample and accommodates formative measurement"
          + (f" — {formative} of the constructs here are formative. " if formative else ". ")
          + f"The composite scores were obtained by Wold's algorithm with the {scheme}-weighting inner scheme, "
            "the outer weights being re-estimated by correlation for the reflective constructs and by "
            "regression for the formative ones until they stopped moving. "
            "The measurement model was assessed first: indicator reliability from the outer loadings, internal "
            "consistency from Cronbach's alpha, rho_A and the composite reliability rho_c, convergent validity "
            "from the average variance extracted, and discriminant validity from the Fornell-Larcker criterion "
            "and the heterotrait-monotrait ratio, for which 0.85 is the upper limit. Only then was the "
            "structural model examined: the path coefficients, their f² effect sizes, the R² of each endogenous "
            "construct and the Q² from blindfolding. "
          + (f"Significance rests on {n_boot} bootstrap samples, since PLS-SEM has no closed-form standard "
             "errors; the percentile intervals are reported. " if n_boot else
             "Bootstrapping is needed for inference, since PLS-SEM has no closed-form standard errors. "))
    ar = (f"قُدِّر الأنموذج، وفيه {constructs} بناءً تقيسها {items} مؤشراً و{paths} مساراً بنائياً، على {n} "
          "حالة بنمذجة المسار بالمربعات الصغرى الجزئية. واختيرت هذه الطريقة بدلاً من التقدير القائم على "
          "التغاير لأنها لا تفترض توزيعاً معيناً وتعمل في العيّنات الصغيرة وتستوعب القياس التكويني"
          + (f" — و{formative} من البناءات هنا تكويني. " if formative else ". ")
          + f"وحُسبت الدرجات المركّبة بخوارزمية وولد بنظام الأوزان الداخلية «{scheme}»، مع إعادة تقدير الأوزان "
            "الخارجية بالارتباط للبناءات الانعكاسية وبالانحدار للتكوينية حتى تستقر. "
            "وقُدِّر أنموذج القياس أولاً: ثبات المؤشر من التشبّعات الخارجية، والاتساق الداخلي من ألفا كرونباخ "
            "ومعامل rho_A والثبات المركَّب rho_c، والصدق التقاربي من متوسط التباين المستخلَص، والصدق التمييزي "
            "من محك فورنل-لاركر ونسبة HTMT التي حدّها الأعلى 0.85. ولم يُفحص الأنموذج البنائي إلا بعد ذلك: "
            "معاملات المسار، وأحجام أثرها f²، ومعامل التحديد لكل بناء داخلي، ومعامل Q² بطريقة التعمية. "
          + (f"ويستند الاستدلال إلى {n_boot} عيّنة إعادة معاينة، لأن هذه الطريقة لا تعطي أخطاءً معيارية "
             "بصيغة مغلقة؛ وتُعرض الفترات المئينية. " if n_boot else
             "ولا بد من إعادة المعاينة للاستدلال، لأن هذه الطريقة لا تعطي أخطاءً معيارية بصيغة مغلقة. "))
    keys = ["wold", "lohmoller", "hair22", "henseler09", "henseler15", "dijkstra", "fornell", "stone",
            "geisser", "ray"]
    return (ar if lang == "ar" else en), [REFS[x] for x in keys]


def _manova(lang, n=0, dvs=(), factors=(), covariates=(), ss_type="III", box_p=np.nan, levene_ok=True,
            mardia_ok=True, adjust="bonferroni", **kw):
    p = len(dvs)
    cov = len(covariates)
    en = (f"The {p} outcomes ({', '.join(map(str, dvs))}) were tested together across "
          f"{' and '.join(map(str, factors))} on {n} cases by multivariate analysis of "
          + ("covariance, with " + ", ".join(map(str, covariates)) + " partialled out of both the outcomes and "
             "the effects. " if cov else "variance. ")
          + "A multivariate test was used rather than one analysis of variance per outcome because the outcomes "
            "are correlated: testing them separately inflates the family-wise error rate and ignores the "
            "information in their correlations. "
          + f"The sums of squares and products are type {ss_type}, each effect being adjusted for "
          + ("every other effect in the model (with sum-to-zero contrasts, so that the test of a main effect "
             "is meaningful in the presence of its interactions). " if ss_type == "III" else
             "the effects that do not contain it. ")
          + "All four criteria are reported — Pillai's trace, Wilks' lambda, the Hotelling-Lawley trace and "
            "Roy's largest root — with Pillai's trace taken as the primary test because it is the most robust "
            "to departures from the assumptions (Olson, 1976). "
          + "The assumptions were checked beforehand: Box's M for the equality of the covariance matrices "
          + (f"(significant at {_p(box_p)}, so Pillai's trace is relied on and the cells were kept as equal in "
             "size as the data allowed), " if np.isfinite(box_p) and box_p < 0.001 else
             f"({_p(box_p)}), ")
          + ("Levene's test on every outcome, " if levene_ok else
             "Levene's test, which was significant for at least one outcome, ")
          + "Mardia's tests of multivariate skewness and kurtosis, and the Mahalanobis distances for "
            "multivariate outliers. "
          + f"A significant multivariate effect was followed by the univariate analyses with a "
            f"{adjust} correction, and by the discriminant functions, which show which combination of the "
            "outcomes separates the groups.")
    ar = (f"اختُبرت المتغيّرات التابعة الـ{p} ({'، '.join(map(str, dvs))}) معاً عبر "
          f"{' و'.join(map(str, factors))} على {n} حالة بتحليل "
          + ("التغاير المتعدد، مع عزل أثر " + "، ".join(map(str, covariates)) + " من المتغيّرات التابعة ومن "
             "الآثار معاً. " if cov else "التباين المتعدد. ")
          + "واستُخدم الاختبار المتعدد بدلاً من تحليل تباين لكل متغيّر على حدة لأن المتغيّرات التابعة مترابطة: "
            "فاختبارها منفردةً يضخّم معدّل الخطأ الكلي ويهمل المعلومة الكامنة في ارتباطاتها. "
          + f"ومجاميع المربعات والحواصل من النوع {ss_type}، فكل أثر مصحَّح "
          + ("بكل الآثار الأخرى في الأنموذج (بترميز مجموعه صفر، حتى يكون اختبار الأثر الرئيسي ذا معنى في وجود "
             "تفاعلاته). " if ss_type == "III" else "بالآثار التي لا تحتويه. ")
          + "وتُعرض المحكّات الأربعة جميعاً — أثر بيلاي، ولامبدا ويلكس، وأثر هوتلنج-لولي، وأكبر جذر لروي — "
            "ويُتَّخذ أثر بيلاي الاختبارَ الأساسي لأنه أكثرها حصانةً عند الخروج على الافتراضات (أولسون، 1976). "
          + "وفُحصت الافتراضات قبل ذلك: اختبار بوكس M لتساوي مصفوفات التغاير "
          + (f"(دالٌّ عند {_p(box_p)}، فاعتُمد أثر بيلاي وحُفظ تقارب أحجام الخلايا بقدر ما سمحت البيانات)، "
             if np.isfinite(box_p) and box_p < 0.001 else f"({_p(box_p)})، ")
          + ("واختبار ليفين لكل متغيّر تابع، " if levene_ok else
             "واختبار ليفين الذي جاء دالًّا في متغيّر تابع واحد على الأقل، ")
          + "واختبارا ماردِيا للالتواء والتفلطح المتعددين، ومسافات ماهالانوبيس للكشف عن القيم الشاذة المتعددة. "
          + f"وأُتبع الأثر المتعدد الدالّ بالتحليلات الأحادية بتصحيح {adjust}، وبالدوال التمييزية التي تبيّن "
            "أي تأليفٍ من المتغيّرات التابعة يفرّق بين المجموعات.")
    keys = ["wilks", "pillai", "hotelling", "roy", "rao", "box", "mardia", "olson", "tabachnick", "stevens", "fox"]
    return (ar if lang == "ar" else en), [REFS[x] for x in keys]


def _disc(lang, n=0, dvs=(), groups=0, functions=0, **kw):
    en = (f"The {functions} canonical discriminant function"
          + ("s were" if functions != 1 else " was")
          + f" derived from the {len(dvs)} outcomes to describe how the {groups} groups differ, on {n} cases. "
            "A descriptive discriminant analysis is the proper follow-up to a significant multivariate test: it "
            "says which weighted combination of the outcomes separates the groups and how much of that "
            "separation each function accounts for, where separate univariate tests cannot. The structure "
            "matrix — the correlation of each outcome with each function — is interpreted rather than the "
            "standardised coefficients, because the coefficients are unstable when the outcomes are "
            "correlated. The group centroids on the functions show the direction of the differences.")
    ar = (f"استُخلصت {functions} دالة تمييزية كانونية من المتغيّرات التابعة الـ{len(dvs)} لوصف اختلاف "
          f"المجموعات الـ{groups}، على {n} حالة. والتحليل التمييزي الوصفي هو المتابعة الصحيحة لاختبار متعدد "
          "دالّ: فهو يبيّن أي تأليفٍ موزون من المتغيّرات التابعة يفرّق بين المجموعات، وكم تفسّر كل دالة من هذا "
          "التفريق، وهو ما لا تستطيعه الاختبارات الأحادية المنفردة. وتُفسَّر مصفوفة البناء — ارتباط كل متغيّر "
          "تابع بكل دالة — لا المعاملات المعيارية، لأن المعاملات غير مستقرة عند ترابط المتغيّرات التابعة. "
          "وتبيّن مراكز المجموعات على الدوال اتجاه الفروق.")
    return (ar if lang == "ar" else en), [REFS[x] for x in ("huberty", "tabachnick", "stevens", "wilks")]


# --------------------------------------------------------------------------------------------- interpretation
def interpret_sem(f, lang="en", kind="sem") -> str:
    m = f.measures
    poor = [r["Index"] for _, r in f.fit.iterrows() if r["Verdict"] == "poor"]
    sig = f.paths[f.paths["free"] & (f.paths["p-value"] < 0.05)] if len(f.paths) else f.paths
    ns = f.paths[f.paths["free"] & (f.paths["p-value"] >= 0.05)] if len(f.paths) else f.paths
    r2 = f.r2[f.r2["kind"] != "indicator"] if len(f.r2) else f.r2
    ind = f.effects[f.effects["indirect"].abs() > 1e-10] if len(f.effects) else f.effects
    if lang == "ar":
        s = ""
        if m["df"] > 0:
            s += (f"بلغ مربع كاي {m['chisq']:.2f} بدرجات حرية {int(m['df'])} و{_p(m['pvalue'])}، "
                  f"ونسبته إلى درجات الحرية {m['chisq/df']:.2f}. وبلغ مؤشر المطابقة المقارن {m['cfi']:.3f}، "
                  f"ومؤشر تاكر-لويس {m['tli']:.3f}، وجذر متوسط مربعات خطأ التقريب {m['rmsea']:.3f} "
                  f"(فترة 90%: {m['rmsea.ci.lower']:.3f}–{m['rmsea.ci.upper']:.3f})، وجذر متوسط مربعات "
                  f"البواقي المعياري {m['srmr']:.3f}. ")
            s += ("ومطابقة الأنموذج للبيانات جيدة. " if not poor else
                  f"ولا تبلغ المؤشرات الآتية حدودها: {'، '.join(poor)}. ")
        else:
            s += "والأنموذج محدَّد تماماً (درجات الحرية صفر)، فلا تحمل مؤشرات المطابقة معلومةً عنه. "
        if len(sig):
            s += ("والمسارات الدالّة: " + "، و".join(
                f"{r['rhs']} → {r['lhs']} (β = {r['std.all']:.3f}، {_p(r['p-value'])})"
                for _, r in sig.iterrows()) + ". ")
        if len(ns):
            s += ("ولم تبلغ الدلالة المسارات: " + "، ".join(
                f"{r['rhs']} → {r['lhs']}" for _, r in ns.iterrows()) + ". ")
        if len(r2):
            s += ("ويفسّر الأنموذج " + "، و".join(
                f"{100 * r['R²']:.1f}% من تباين {r['Variable']}" for _, r in r2.iterrows()) + ". ")
        if len(ind):
            top = ind.loc[ind["indirect"].abs().idxmax()]
            s += (f"وأقوى أثر غير مباشر من {top['From']} إلى {top['To']} ويبلغ {top['indirect']:.4f} "
                  f"({_p(top.get('p (indirect)', np.nan))})، في مقابل أثر مباشر {top['direct']:.4f} "
                  f"وأثر كلي {top['total']:.4f}. ")
        return s
    s = ""
    if m["df"] > 0:
        s += (f"The chi-square is {m['chisq']:.2f} on {int(m['df'])} degrees of freedom, {_p(m['pvalue'])}, a "
              f"ratio of {m['chisq/df']:.2f}. The comparative fit index is {m['cfi']:.3f}, the Tucker-Lewis "
              f"index {m['tli']:.3f}, the error of approximation {m['rmsea']:.3f} (90% CI "
              f"{m['rmsea.ci.lower']:.3f}–{m['rmsea.ci.upper']:.3f}) and the standardised residual "
              f"{m['srmr']:.3f}. ")
        s += ("The model fits the data well. " if not poor else
              f"These indices fall short of their thresholds: {', '.join(poor)}. ")
    else:
        s += "The model is just-identified (zero degrees of freedom), so the fit indices say nothing about it. "
    if len(sig):
        s += ("Significant paths: " + ", ".join(
            f"{r['rhs']} → {r['lhs']} (β = {r['std.all']:.3f}, {_p(r['p-value'])})"
            for _, r in sig.iterrows()) + ". ")
    if len(ns):
        s += ("Not significant: " + ", ".join(f"{r['rhs']} → {r['lhs']}" for _, r in ns.iterrows()) + ". ")
    if len(r2):
        s += ("The model accounts for " + ", ".join(
            f"{100 * r['R²']:.1f}% of the variance in {r['Variable']}" for _, r in r2.iterrows()) + ". ")
    if len(ind):
        top = ind.loc[ind["indirect"].abs().idxmax()]
        s += (f"The largest indirect effect runs from {top['From']} to {top['To']} and is {top['indirect']:.4f} "
              f"({_p(top.get('p (indirect)', np.nan))}), against a direct effect of {top['direct']:.4f} and a "
              f"total of {top['total']:.4f}. ")
    return s


def interpret_pls(f, lang="en") -> str:
    rel = f.reliability
    bad = rel.loc[(rel["rhoC"] < 0.70) | (rel["AVE"] < 0.50), "Construct"].tolist()
    r2 = f.r2
    strong = f.paths.loc[f.paths["beta"].abs().idxmax()] if len(f.paths) else None
    disc = f.discriminant
    if lang == "ar":
        s = (f"تقارب الحل بعد {f.iterations} دورة على {f.n} حالة. وتراوح الثبات المركَّب rho_c بين "
             f"{rel['rhoC'].min():.3f} و{rel['rhoC'].max():.3f}، ومتوسط التباين المستخلَص بين "
             f"{rel['AVE'].min():.3f} و{rel['AVE'].max():.3f}، وألفا كرونباخ بين {rel['alpha'].min():.3f} "
             f"و{rel['alpha'].max():.3f}. ")
        s += ("وكلها تجتاز حدَّي 0.70 و0.50. " if not bad else
              f"ولا تجتاز الحدود البناءات: {'، '.join(map(str, bad))}. ")
        s += (f"وأكبر نسبة HTMT {disc['max htmt']:.3f}" if np.isfinite(disc.get("max htmt", np.nan)) else "")
        s += ("، وهي دون 0.85 فالصدق التمييزي متحقق" if disc.get("htmt_ok") else
              "، وهي فوق 0.85 فالصدق التمييزي غير متحقق في زوج واحد على الأقل")
        s += ("، ومحك فورنل-لاركر متحقق. " if disc.get("fornell_larcker_ok") else
              "، ومحك فورنل-لاركر غير متحقق. ")
        if strong is not None:
            s += (f"وأقوى مسار من {strong['From']} إلى {strong['To']} ويبلغ {strong['beta']:.3f} "
                  f"(f² = {strong.get('f²', float('nan')):.3f}). ")
        s += ("ويفسّر الأنموذج " + "، و".join(
            f"{100 * r['R²']:.1f}% من تباين {r['Construct']}" for _, r in r2.iterrows()) + ". ")
        if f.fit.get("Q²"):
            s += ("ومعامل Q² بالتعمية: " + "، ".join(
                f"{k} = {v:.3f}" for k, v in f.fit["Q²"].items() if np.isfinite(v))
                + "، والقيم الموجبة تدلّ على قدرة تنبؤية خارج العيّنة. ")
        s += f"وبلغ جذر متوسط مربعات البواقي المعياري {f.fit['SRMR']:.3f}."
        return s
    s = (f"The algorithm converged in {f.iterations} iterations on {f.n} cases. Composite reliability runs from "
         f"{rel['rhoC'].min():.3f} to {rel['rhoC'].max():.3f}, average variance extracted from "
         f"{rel['AVE'].min():.3f} to {rel['AVE'].max():.3f} and Cronbach's alpha from {rel['alpha'].min():.3f} "
         f"to {rel['alpha'].max():.3f}. ")
    s += ("All clear the 0.70 and 0.50 thresholds. " if not bad else
          f"These constructs do not clear them: {', '.join(map(str, bad))}. ")
    if np.isfinite(disc.get("max htmt", np.nan)):
        s += f"The largest HTMT ratio is {disc['max htmt']:.3f}"
        s += (", below 0.85, so discriminant validity holds" if disc.get("htmt_ok") else
              ", above 0.85, so discriminant validity fails for at least one pair")
        s += (", and the Fornell-Larcker criterion holds. " if disc.get("fornell_larcker_ok") else
              ", and the Fornell-Larcker criterion fails. ")
    if strong is not None:
        s += (f"The strongest path runs from {strong['From']} to {strong['To']} at {strong['beta']:.3f} "
              f"(f² = {strong.get('f²', float('nan')):.3f}). ")
    s += ("The model accounts for " + ", ".join(
        f"{100 * r['R²']:.1f}% of the variance in {r['Construct']}" for _, r in r2.iterrows()) + ". ")
    if f.fit.get("Q²"):
        s += ("Blindfolding gives Q² of " + ", ".join(
            f"{v:.3f} for {k}" for k, v in f.fit["Q²"].items() if np.isfinite(v))
            + "; positive values indicate out-of-sample predictive relevance. ")
    s += f"The standardised root mean square residual is {f.fit['SRMR']:.3f}."
    return s


def interpret_manova(m, test: str = "Pillai", lang="en") -> str:
    mv = m.multivariate[m.multivariate["Test"] == test]
    sig = mv[mv["p-value"] < 0.05]
    ns = mv[mv["p-value"] >= 0.05]
    box = m.box_m
    uni = m.univariate
    if lang == "ar":
        s = (f"أُجري تحليل التباين المتعدد على {m.n} حالة و{len(m.dvs)} متغيّراً تابعاً"
             + (f" مع ضبط {'، '.join(map(str, m.covariates))}" if m.covariates else "") + ". ")
        for _, r in mv.iterrows():
            s += (f"وبلغ أثر بيلاي للأثر «{r['Effect']}» {r['Statistic']:.4f}، "
                  f"وF({r['df1']:.0f}، {r['df2']:.0f}) = {r['F']:.3f}، و{_p(r['p-value'])}، "
                  f"ومربع إيتا الجزئي {r['partial η²']:.3f}. ")
        if len(sig):
            s += (f"فالأثر المتعدد دالٌّ لـ{'، و'.join(sig['Effect'])}. ")
        if len(ns):
            s += f"وغير دالٍّ لـ{'، و'.join(ns['Effect'])}. "
        s += (f"واختبار بوكس M: مربع كاي({int(box['df'])}) = {box['chi2']:.2f}، {_p(box['p'])}"
              + ("، فتساوي مصفوفات التغاير غير متحقق ويُعتمد أثر بيلاي لحصانته. "
                 if box["p"] < 0.05 else "، فافتراض تساوي مصفوفات التغاير متحقق. "))
        if len(sig) and len(uni):
            for eff in sig["Effect"]:
                sub = uni[(uni["Effect"] == eff) & (uni["significant"])]
                if len(sub):
                    s += (f"وبالمتابعة الأحادية للأثر «{eff}» ظهر الفرق دالًّا في: " + "، و".join(
                        f"{r['Outcome']} (F = {r['F']:.2f}، {_p(r['p (adjusted)'])}، "
                        f"مربع إيتا الجزئي {r['partial η²']:.3f})" for _, r in sub.iterrows()) + ". ")
                else:
                    s += f"ولم يظهر أي متغيّر تابع فرقاً دالًّا بعد التصحيح في الأثر «{eff}». "
        if m.discriminant:
            fn = m.discriminant["functions"]
            s += (f"وأسهمت الدالة التمييزية الأولى بـ{100 * fn['proportion'].iloc[0]:.1f}% من التفريق "
                  f"(ارتباط كانوني {fn['canonical r'].iloc[0]:.3f}). ")
        return s
    s = (f"A multivariate analysis of variance was run on {m.n} cases and {len(m.dvs)} outcomes"
         + (f", controlling for {', '.join(map(str, m.covariates))}" if m.covariates else "") + ". ")
    for _, r in mv.iterrows():
        s += (f"For {r['Effect']}, Pillai's trace is {r['Statistic']:.4f}, F({r['df1']:.0f}, "
              f"{r['df2']:.0f}) = {r['F']:.3f}, {_p(r['p-value'])}, partial η² = {r['partial η²']:.3f}. ")
    if len(sig):
        s += f"The multivariate effect is significant for {', '.join(sig['Effect'])}. "
    if len(ns):
        s += f"It is not significant for {', '.join(ns['Effect'])}. "
    s += (f"Box's M gives χ²({int(box['df'])}) = {box['chi2']:.2f}, {_p(box['p'])}"
          + ", so the covariance matrices differ and Pillai's trace is relied on for its robustness. "
          if box["p"] < 0.05 else ", so the covariance matrices may be taken as equal. ")
    if len(sig) and len(uni):
        for eff in sig["Effect"]:
            sub = uni[(uni["Effect"] == eff) & (uni["significant"])]
            if len(sub):
                s += (f"The univariate follow-up for {eff} is significant for " + ", ".join(
                    f"{r['Outcome']} (F = {r['F']:.2f}, {_p(r['p (adjusted)'])}, partial η² = "
                    f"{r['partial η²']:.3f})" for _, r in sub.iterrows()) + ". ")
            else:
                s += f"No single outcome differs significantly for {eff} once the correction is applied. "
    if m.discriminant:
        fn = m.discriminant["functions"]
        s += (f"The first discriminant function accounts for {100 * fn['proportion'].iloc[0]:.1f}% of the "
              f"separation (canonical r = {fn['canonical r'].iloc[0]:.3f}). ")
    return s


# --------------------------------------------------------------------------------------------- code
def code(kind: str, **kw) -> dict:
    fn = kw.get("file", "your_data.csv")
    if kind in ("sem", "path"):
        model = kw.get("model", "F =~ q1 + q2 + q3")
        r = ["library(lavaan)", f"d <- read.csv('{fn}')", "model <- '", model, "'",
             "fit <- sem(model, data = d)",
             "summary(fit, fit.measures = TRUE, standardized = TRUE, rsquare = TRUE)",
             "fitMeasures(fit, c('chisq','df','pvalue','cfi','tli','rmsea','rmsea.ci.lower',",
             "                   'rmsea.ci.upper','srmr','aic','bic'))",
             "parameterEstimates(fit, standardized = TRUE)", "modindices(fit, sort = TRUE)",
             "# bootstrap the indirect effects:",
             "fit_b <- sem(model, data = d, se = 'bootstrap', bootstrap = 5000)",
             "parameterEstimates(fit_b, boot.ci.type = 'perc')",
             "library(semPlot); semPaths(fit, 'std', layout = 'tree2')"]
        py = ["import pandas as pd", "from analytics import sem as sm", f"d = pd.read_csv('{fn}')",
              "model = '''", model, "'''", "f = sm.sem(d, model, n_boot=0)",
              "print(f.fit); print(f.paths); print(f.r2)", "print(f.effects)", "print(f.defined)",
              "print(f.modification.head(10))",
              "# percentile intervals for the indirect effects:",
              "f_b = sm.sem(d, model, n_boot=2000)", "print(f_b.effects)"]
        stt = [f'import delimited "{fn}", clear', "* the model in Stata's sem syntax:",
               "sem (" + model.split("\n")[0].replace("=~", "->").strip() + "), standardized",
               "estat gof, stats(all)", "estat teffects", "estat mindices", "estat eqgof"]
    elif kind == "plssem":
        mm = kw.get("measurement", {"F": ["q1", "q2", "q3"]})
        sm_ = kw.get("structure", {})
        r = ["library(seminr)", f"d <- read.csv('{fn}')", "mm <- constructs("]
        r += [f"  composite('{k}', c({', '.join(repr(c) for c in v)}))," for k, v in mm.items()]
        r += [")", "sm <- relationships("]
        r += [f"  paths(from = '{x}', to = '{y}')," for y, xs in sm_.items() for x in xs]
        r += [")", "m <- estimate_pls(data = d, measurement_model = mm, structural_model = sm)",
              "summary(m)", "b <- bootstrap_model(m, nboot = 5000)", "summary(b)",
              "plot(m)"]
        py = ["import pandas as pd", "from analytics import plssem as pl", f"d = pd.read_csv('{fn}')",
              f"mm = {mm!r}", f"sm = {sm_!r}",
              "f = pl.estimate(d, mm, sm, n_boot=5000)",
              "print(f.reliability); print(f.discriminant['htmt'])",
              "print(f.paths); print(f.r2); print(f.effects)", "print(f.fit)", "print(f.boot)"]
        stt = [f'import delimited "{fn}", clear',
               "* Stata has no native PLS-SEM; the usual routes are:",
               "* 1) the plssem package:  ssc install plssem",
               "plssem (" + " ".join(f"{k} > {' '.join(map(str, v))}" for k, v in mm.items()) + ") ///",
               "    (" + " ".join(f"{x} -> {y}" for y, xs in sm_.items() for x in xs) + "), boot(5000)",
               "estat total", "estat indirect"]
    else:                                                        # manova / mancova / discriminant
        dvs = list(kw.get("dvs", ["y1", "y2"]))
        factors = list(kw.get("factors", ["group"]))
        cov = list(kw.get("covariates", []))
        rhs = " * ".join(factors) + ("" if not cov else " + " + " + ".join(cov))
        r = ["library(car); library(heplots)", f"d <- read.csv('{fn}')",
             "options(contrasts = c('contr.sum', 'contr.poly'))   # needed for a type III test",
             f"fit <- lm(cbind({', '.join(dvs)}) ~ {rhs}, data = d)",
             "Anova(fit, type = 'III')                            # Pillai by default",
             "summary(Anova(fit, type = 'III'), test = 'Wilks')",
             f"boxM(d[, c({', '.join(repr(v) for v in dvs)})], d${factors[0]})",
             f"leveneTest({dvs[0]} ~ {factors[0]}, data = d)",
             "library(MVN); mvn(d[, c(" + ", ".join(repr(v) for v in dvs) + ")], mvnTest = 'mardia')",
             "# univariate follow-ups and discriminant functions:",
             f"summary(aov(cbind({', '.join(dvs)}) ~ {rhs}, data = d))",
             f"library(candisc); candisc(lm(cbind({', '.join(dvs)}) ~ {factors[0]}, data = d))"]
        py = ["import pandas as pd", "from analytics import manova as mv", f"d = pd.read_csv('{fn}')",
              f"m = mv.manova(d, {dvs!r}, {factors!r}" + (f", covariates={cov!r}" if cov else "")
              + ", ss_type='III')",
              "print(m.multivariate); print(m.univariate)", "print(m.box_m); print(m.assumptions)",
              "print(m.normality); print(m.outliers.head())",
              "print(m.discriminant['functions']); print(m.discriminant['structure'])",
              "print(m.contrasts); print(m.effects)"]
        stt = [f'import delimited "{fn}", clear',
               f"manova {' '.join(dvs)} = {' '.join(factors)}"
               + (f", c({' '.join(cov)})" if cov else ""),
               "mvtest means " + " ".join(dvs) + ", by(" + factors[0] + ")",
               "mvtest covariances " + " ".join(dvs) + ", by(" + factors[0] + ")   /* Box's M */",
               "mvtest normality " + " ".join(dvs) + ", stats(all)",
               f"candisc {' '.join(dvs)}, group({factors[0]})",
               "* univariate follow-ups:", f"foreach y of varlist {' '.join(dvs)} {{",
               f"    anova `y' {' '.join(factors)}", "}"]
    return {"R": "\n".join(x for x in r if x), "Python": "\n".join(py), "Stata": "\n".join(stt)}
