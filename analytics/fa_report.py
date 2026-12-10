# ==========================================
# Aetheris Research - v1.16.1 methodology, references, interpretation and code
# ==========================================
"""Reporting for the factor, cluster and mediation pages of the social and psychological statistics wing."""
from __future__ import annotations

import numpy as np

REFS = {
    "spearman04": "Spearman, C. (1904). General intelligence, objectively determined and measured. American Journal of Psychology, 15(2), 201–292.",
    "thurstone": "Thurstone, L. L. (1947). Multiple-Factor Analysis. University of Chicago Press.",
    "hotelling": "Hotelling, H. (1933). Analysis of a complex of statistical variables into principal components. Journal of Educational Psychology, 24(6), 417–441.",
    "kaiser58": "Kaiser, H. F. (1958). The varimax criterion for analytic rotation in factor analysis. Psychometrika, 23(3), 187–200.",
    "kaiser60": "Kaiser, H. F. (1960). The application of electronic computers to factor analysis. Educational and Psychological Measurement, 20(1), 141–151.",
    "kaiserrice": "Kaiser, H. F. & Rice, J. (1974). Little Jiffy, Mark IV. Educational and Psychological Measurement, 34(1), 111–117.",
    "bartlett50": "Bartlett, M. S. (1950). Tests of significance in factor analysis. British Journal of Psychology (Statistical Section), 3(2), 77–85.",
    "horn": "Horn, J. L. (1965). A rationale and test for the number of factors in factor analysis. Psychometrika, 30(2), 179–185.",
    "cattell": "Cattell, R. B. (1966). The scree test for the number of factors. Multivariate Behavioral Research, 1(2), 245–276.",
    "velicer": "Velicer, W. F. (1976). Determining the number of components from the matrix of partial correlations. Psychometrika, 41(3), 321–327.",
    "zwick": "Zwick, W. R. & Velicer, W. F. (1986). Comparison of five rules for determining the number of components to retain. Psychological Bulletin, 99(3), 432–442.",
    "jennrich01": "Jennrich, R. I. (2001). A simple general procedure for orthogonal rotation. Psychometrika, 66(2), 289–306.",
    "jennrich02": "Jennrich, R. I. (2002). A simple general method for oblique rotation. Psychometrika, 67(1), 7–19.",
    "hendrickson": "Hendrickson, A. E. & White, P. O. (1964). Promax: a quick method for rotation to oblique simple structure. British Journal of Statistical Psychology, 17(1), 65–70.",
    "crawford": "Crawford, C. B. & Ferguson, G. A. (1970). A general rotation criterion and its use in orthogonal rotation. Psychometrika, 35(3), 321–332.",
    "browne01": "Browne, M. W. (2001). An overview of analytic rotation in exploratory factor analysis. Multivariate Behavioral Research, 36(1), 111–150.",
    "fabrigar": "Fabrigar, L. R., Wegener, D. T., MacCallum, R. C. & Strahan, E. J. (1999). Evaluating the use of exploratory factor analysis in psychological research. Psychological Methods, 4(3), 272–299.",
    "costello": "Costello, A. B. & Osborne, J. W. (2005). Best practices in exploratory factor analysis. Practical Assessment, Research & Evaluation, 10(7), 1–9.",
    "worthington": "Worthington, R. L. & Whittaker, T. A. (2006). Scale development research: a content analysis and recommendations for best practices. The Counseling Psychologist, 34(6), 806–838.",
    "joreskog": "Jöreskog, K. G. (1969). A general approach to confirmatory maximum likelihood factor analysis. Psychometrika, 34(2), 183–202.",
    "bollen": "Bollen, K. A. (1989). Structural Equations with Latent Variables. Wiley.",
    "brown15": "Brown, T. A. (2015). Confirmatory Factor Analysis for Applied Research (2nd ed.). Guilford Press.",
    "kline": "Kline, R. B. (2023). Principles and Practice of Structural Equation Modeling (5th ed.). Guilford Press.",
    "huhentler": "Hu, L. & Bentler, P. M. (1999). Cutoff criteria for fit indexes in covariance structure analysis. Structural Equation Modeling, 6(1), 1–55.",
    "browne93": "Browne, M. W. & Cudeck, R. (1993). Alternative ways of assessing model fit. In K. A. Bollen & J. S. Long (Eds.), Testing Structural Equation Models (pp. 136–162). Sage.",
    "bentler90": "Bentler, P. M. (1990). Comparative fit indexes in structural models. Psychological Bulletin, 107(2), 238–246.",
    "tuckerlewis": "Tucker, L. R. & Lewis, C. (1973). A reliability coefficient for maximum likelihood factor analysis. Psychometrika, 38(1), 1–10.",
    "sorbom": "Sörbom, D. (1989). Model modification. Psychometrika, 54(3), 371–384.",
    "rosseel": "Rosseel, Y. (2012). lavaan: an R package for structural equation modeling. Journal of Statistical Software, 48(2), 1–36.",
    "ward": "Ward, J. H. (1963). Hierarchical grouping to optimize an objective function. Journal of the American Statistical Association, 58(301), 236–244.",
    "macqueen": "MacQueen, J. (1967). Some methods for classification and analysis of multivariate observations. Proceedings of the Fifth Berkeley Symposium, 1, 281–297.",
    "hartigan": "Hartigan, J. A. & Wong, M. A. (1979). A k-means clustering algorithm. Journal of the Royal Statistical Society, Series C, 28(1), 100–108.",
    "kaufman": "Kaufman, L. & Rousseeuw, P. J. (1990). Finding Groups in Data: An Introduction to Cluster Analysis. Wiley.",
    "rousseeuw": "Rousseeuw, P. J. (1987). Silhouettes: a graphical aid to the interpretation and validation of cluster analysis. Journal of Computational and Applied Mathematics, 20, 53–65.",
    "calinski": "Caliński, T. & Harabasz, J. (1974). A dendrite method for cluster analysis. Communications in Statistics, 3(1), 1–27.",
    "daviesbouldin": "Davies, D. L. & Bouldin, D. W. (1979). A cluster separation measure. IEEE Transactions on Pattern Analysis and Machine Intelligence, 1(2), 224–227.",
    "milligan": "Milligan, G. W. & Cooper, M. C. (1985). An examination of procedures for determining the number of clusters in a data set. Psychometrika, 50(2), 159–179.",
    "hubert": "Hubert, L. & Arabie, P. (1985). Comparing partitions. Journal of Classification, 2(1), 193–218.",
    "everitt": "Everitt, B. S., Landau, S., Leese, M. & Stahl, D. (2011). Cluster Analysis (5th ed.). Wiley.",
    "baronkenny": "Baron, R. M. & Kenny, D. A. (1986). The moderator-mediator variable distinction in social psychological research. Journal of Personality and Social Psychology, 51(6), 1173–1182.",
    "sobel": "Sobel, M. E. (1982). Asymptotic confidence intervals for indirect effects in structural equation models. Sociological Methodology, 13, 290–312.",
    "preacher04": "Preacher, K. J. & Hayes, A. F. (2004). SPSS and SAS procedures for estimating indirect effects in simple mediation models. Behavior Research Methods, 36(4), 717–731.",
    "preacher08": "Preacher, K. J. & Hayes, A. F. (2008). Asymptotic and resampling strategies for assessing and comparing indirect effects in multiple mediator models. Behavior Research Methods, 40(3), 879–891.",
    "hayes22": "Hayes, A. F. (2022). Introduction to Mediation, Moderation, and Conditional Process Analysis (3rd ed.). Guilford Press.",
    "zhao": "Zhao, X., Lynch, J. G. & Chen, Q. (2010). Reconsidering Baron and Kenny: myths and truths about mediation analysis. Journal of Consumer Research, 37(2), 197–206.",
    "rucker": "Rucker, D. D., Preacher, K. J., Tormala, Z. L. & Petty, R. E. (2011). Mediation analysis in social psychology: current practices and new recommendations. Social and Personality Psychology Compass, 5(6), 359–371.",
    "aiken": "Aiken, L. S. & West, S. G. (1991). Multiple Regression: Testing and Interpreting Interactions. Sage.",
    "johnsonneyman": "Johnson, P. O. & Neyman, J. (1936). Tests of certain linear hypotheses and their application to some educational problems. Statistical Research Memoirs, 1, 57–93.",
    "hayesmatthes": "Hayes, A. F. & Matthes, J. (2009). Computational procedures for probing interactions in OLS and logistic regression. Behavior Research Methods, 41(3), 924–936.",
    "efron": "Efron, B. (1987). Better bootstrap confidence intervals. Journal of the American Statistical Association, 82(397), 171–185.",
    "mackinnon": "MacKinnon, D. P., Lockwood, C. M. & Williams, J. (2004). Confidence limits for the indirect effect. Multivariate Behavioral Research, 39(1), 99–128.",
    "psych": "Revelle, W. (2024). psych: Procedures for Psychological, Psychometric, and Personality Research (R package version 2.4.1). Northwestern University.",
    "gpa": "Bernaards, C. A. & Jennrich, R. I. (2005). Gradient projection algorithms and software for arbitrary rotation criteria in factor analysis. Educational and Psychological Measurement, 65(5), 676–696.",
}


def methodology(topic: str, lang: str = "en", **kw) -> tuple[str, list]:
    """The first parameter is named `topic`, not `kind`, so a reporter below may take a `kind` of
    its own (a dynamic-programming variant, a location model) without colliding with it. That
    collision is silent in the worst way: Streamlit's guard turns the TypeError into a warning and
    the page renders empty.
    """
    return {"pca": _pca, "efa": _efa, "cfa": _cfa, "cluster": _cluster,
            "mediation": _mediation, "moderation": _moderation}[topic](lang, **kw)


# --------------------------------------------------------------------------------------------- methodology
def _suitability(lang, kmo_v, bart_p, n, p):
    if lang == "ar":
        return (f"وقبل الاستخلاص فُحصت ملاءمة البيانات للتحليل العاملي: بلغ مؤشر كايزر-ماير-أولكِن "
                f"{kmo_v:.3f}، واختبار بارتلت للكُرَوية دالٌّ عند {_ar_p(bart_p)}، وهو ما يعني أن مصفوفة "
                f"الارتباطات تختلف عن مصفوفة الوحدة وأن بين المتغيّرات تبايناً مشتركاً يكفي للاستخلاص "
                f"(ن = {n}، عدد المتغيّرات = {p}). ")
    return (f"The data were first checked for factorability: the Kaiser-Meyer-Olkin measure of sampling "
            f"adequacy is {kmo_v:.3f} and Bartlett's test of sphericity is significant at p {_en_p(bart_p)}, so "
            f"the correlation matrix differs from an identity matrix and the variables share enough variance to "
            f"be factored (n = {n}, {p} variables). ")


def _ar_p(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def _en_p(p):
    return "< 0.001" if p < 0.001 else f"= {p:.3f}"


def _pca(lang, n=0, p=0, k=0, rotation="varimax", kmo_v=np.nan, bart_p=np.nan, variance=0.0, rules=None, **kw):
    rot_en = {"none": "no rotation", "varimax": "varimax rotation", "quartimax": "quartimax rotation",
              "equamax": "equamax rotation", "promax": "promax rotation", "oblimin": "oblimin rotation"}.get(rotation, f"{rotation} rotation")
    rot_ar = {"none": "دون تدوير", "varimax": "بتدوير فاريماكس", "quartimax": "بتدوير كوارتيماكس",
              "equamax": "بتدوير إيكواماكس", "promax": "بتدوير بروماكس", "oblimin": "بتدوير أوبليمِن"}.get(rotation, f"بتدوير {rotation}")
    en = (f"The {p} variables were reduced by principal components analysis on the responses of {n} cases. "
          + _suitability("en", kmo_v, bart_p, n, p)
          + f"{k} components were retained and rotated to simple structure by {rot_en}; together they account "
            f"for {100 * variance:.1f}% of the total variance. The number retained was decided by taking "
            "several rules together rather than any one of them: eigenvalues greater than one, the scree plot, "
            "Horn's parallel analysis against the eigenvalues of random data of the same size, and Velicer's "
            "minimum average partial. Principal components analysis is a reduction of the observed variables "
            "rather than a model of latent causes, so the components are reported as composites and no "
            "communality is estimated before extraction.")
    ar = (f"اختُصرت المتغيّرات الـ{p} بتحليل المكونات الرئيسية على استجابات {n} حالة. "
          + _suitability("ar", kmo_v, bart_p, n, p)
          + f"وأُبقي على {k} مكوّناً ودُوِّرت إلى بنية بسيطة {rot_ar}، وهي تفسّر مجتمعةً "
            f"{100 * variance:.1f}% من التباين الكلي. وقد استُند في تحديد عدد المكوّنات إلى عدة محكّات مجتمعة "
            "لا إلى محكٍّ واحد: الجذور الكامنة الأكبر من واحد، ومنحنى الحدّ الفاصل (سكري)، والتحليل الموازي "
            "لهورن في مقابل جذور بيانات عشوائية بالحجم نفسه، ومحك فيليسر لأدنى متوسط للارتباط الجزئي. "
            "وتحليل المكونات الرئيسية اختصارٌ للمتغيّرات المقيسة لا أنموذجٌ لعوامل كامنة مسبِّبة، فتُعرض "
            "المكوّنات مركّباتٍ ولا يُقدَّر لها اشتراك قبل الاستخلاص.")
    return (ar if lang == "ar" else en), [REFS[x] for x in ("hotelling", "kaiser58", "kaiserrice", "bartlett50",
                                                            "horn", "cattell", "velicer", "psych")]


def _efa(lang, n=0, p=0, k=0, method="minres", rotation="oblimin", kmo_v=np.nan, bart_p=np.nan,
         variance=0.0, cutoff=0.30, dropped=(), phi_max=np.nan, **kw):
    m_en = {"minimum residual": "minimum residuals", "maximum likelihood": "maximum likelihood",
            "principal axis": "iterated principal axis"}.get(method, method)
    m_ar = {"minimum residual": "أدنى البواقي", "maximum likelihood": "الإمكان الأعظم",
            "principal axis": "المحاور الرئيسية المكرَّرة"}.get(method, method)
    oblique = rotation in ("oblimin", "quartimin", "promax", "geomin", "bentler")
    en = (f"The structure underlying the {p} items was examined by exploratory factor analysis on {n} cases. "
          + _suitability("en", kmo_v, bart_p, n, p)
          + f"The factors were extracted by {m_en} and rotated by {rotation}, "
          + ("an oblique rotation, because the factors of one instrument are expected to correlate; the factor "
             f"correlations are reported, the largest being {phi_max:.2f}. "
             if oblique else "an orthogonal rotation, so the factors are uncorrelated by construction. ")
          + f"{k} factors were retained, accounting for {100 * variance:.1f}% of the variance, the number being "
            "decided by parallel analysis, the scree plot, the minimum average partial and the interpretability "
            f"of the solution taken together. Loadings below {cutoff:.2f} are suppressed in the table. "
          + (f"The following items were dropped because they loaded on no factor or on more than one: "
             f"{', '.join(map(str, dropped))}. " if len(dropped) else "")
          + "Common-factor analysis rather than principal components was used because the aim is to model the "
            "shared variance that the latent factors explain, not to summarise the observed variables.")
    ar = (f"فُحصت البنية الكامنة وراء الفقرات الـ{p} بالتحليل العاملي الاستكشافي على {n} حالة. "
          + _suitability("ar", kmo_v, bart_p, n, p)
          + f"واستُخلصت العوامل بطريقة {m_ar} ودُوِّرت بطريقة {rotation}، "
          + (f"وهو تدوير مائل لأن عوامل الأداة الواحدة يُتوقَّع أن تترابط؛ وتُعرض معاملات الارتباط بين العوامل "
             f"وأكبرها {phi_max:.2f}. " if oblique else "وهو تدوير متعامد، فالعوامل غير مترابطة بحكم البناء. ")
          + f"وأُبقي على {k} عوامل تفسّر {100 * variance:.1f}% من التباين، واستُند في تحديد عددها إلى التحليل "
            "الموازي ومنحنى الحدّ الفاصل ومحك أدنى متوسط للارتباط الجزئي وقابلية الحل للتفسير مجتمعةً. "
            f"وحُجبت في الجدول التشبّعات التي تقلّ عن {cutoff:.2f}. "
          + (f"وحُذفت الفقرات الآتية لأنها لم تتشبّع بأي عامل أو تشبّعت بأكثر من عامل: "
             f"{'، '.join(map(str, dropped))}. " if len(dropped) else "")
          + "واستُخدم التحليل العاملي للعوامل المشتركة لا تحليل المكونات الرئيسية، لأن الغرض نمذجة التباين "
            "المشترك الذي تفسّره العوامل الكامنة لا اختصار المتغيّرات المقيسة.")
    keys = ["spearman04", "thurstone", "fabrigar", "costello", "worthington", "horn", "velicer", "psych", "gpa"]
    keys += ["jennrich02", "browne01"] if oblique else ["kaiser58", "jennrich01"]
    if rotation == "promax":
        keys.append("hendrickson")
    return (ar if lang == "ar" else en), [REFS[x] for x in dict.fromkeys(keys)]


def _cfa(lang, n=0, p=0, k=0, std_lv=False, chisq=0.0, dof=0, cfi=0.0, tli=0.0, rmsea=0.0, srmr=0.0,
         est="maximum likelihood", **kw):
    en = (f"The measurement model of {k} factors and {p} indicators was tested by confirmatory factor analysis "
          f"on {n} cases, fitted to the covariance matrix by {est}. "
          + ("The latent variances were fixed to one, so that every loading is free and the factors are on a "
             "standardised scale. " if std_lv else
             "The first loading of each factor was fixed to one to set the scale of the latent variable. ")
          + "Model fit was judged on several indices rather than the chi-square alone, which is sensitive to "
            "sample size: the comparative fit index and the Tucker-Lewis index against the independence model, "
            "the root mean square error of approximation with its 90% confidence interval, and the standardised "
            "root mean square residual. The thresholds of Hu and Bentler (1999) were applied — a comparative "
            "fit index and Tucker-Lewis index of 0.95 or above, an error of approximation of 0.06 or below and "
            "a standardised residual of 0.08 or below indicate close fit. Convergent validity was read from the "
            "standardised loadings, the composite reliability and the average variance extracted of each "
            "factor, and the modification indices were inspected for any pair of residuals whose covariance the "
            "model wrongly fixes at zero.")
    ar = (f"اختُبر أنموذج القياس المكوَّن من {k} عوامل و{p} مؤشراً بالتحليل العاملي التوكيدي على {n} حالة، "
          f"مقدَّراً على مصفوفة التغاير بطريقة الإمكان الأعظم. "
          + ("وثُبِّتت تباينات المتغيّرات الكامنة عند واحد، فصارت كل التشبّعات حرة والعوامل على مقياس معياري. "
             if std_lv else
             "وثُبِّت أول تشبّع في كل عامل عند واحد لتحديد مقياس المتغيّر الكامن. ")
          + "وحُكم على مطابقة الأنموذج بعدة مؤشرات لا بمربع كاي وحده لحساسيته لحجم العيّنة: مؤشر المطابقة "
            "المقارن ومؤشر تاكر-لويس في مقابل أنموذج الاستقلال، وجذر متوسط مربعات خطأ التقريب مع فترة ثقته "
            "عند 90%، وجذر متوسط مربعات البواقي المعياري. واعتُمدت محكّات هيو وبنتلر (1999): مؤشر مطابقة "
            "مقارن ومؤشر تاكر-لويس يبلغان 0.95 أو أكثر، وخطأ تقريب 0.06 أو أقل، وبواقٍ معيارية 0.08 أو أقل "
            "تدلّ على مطابقة جيدة. وقُرئ الصدق التقاربي من التشبّعات المعيارية والثبات المركَّب ومتوسط التباين "
            "المستخلَص لكل عامل، وفُحصت مؤشرات التعديل للكشف عن أي زوج من البواقي يثبّت الأنموذج تغايره عند "
            "الصفر خطأً.")
    return (ar if lang == "ar" else en), [REFS[x] for x in ("joreskog", "bollen", "brown15", "kline",
                                                            "huhentler", "browne93", "bentler90",
                                                            "tuckerlewis", "sorbom", "rosseel")]


def _cluster(lang, n=0, p=0, k=0, method="k-means", standardize=True, sil=np.nan, ch=np.nan,
             between=np.nan, rules=None, linkage="ward", metric="euclidean", **kw):
    m_en = ("k-means partitioning" if "k-means" in method and "medoid" not in method else
            "partitioning around medoids" if "medoid" in method else
            f"hierarchical agglomeration with {linkage} linkage")
    m_ar = ("التجميع بطريقة المتوسطات k" if "k-means" in method and "medoid" not in method else
            "التجميع حول الأوساط (PAM)" if "medoid" in method else
            f"التجميع الهرمي التجميعي بطريقة {linkage}")
    en = (f"The {n} cases were grouped on {p} variables by {m_en}"
          + (", after standardising every variable to a mean of zero and a standard deviation of one so that "
             "none dominates the distance through its units. " if standardize else
             ", on the variables in their original units. ")
          + f"The number of clusters was set to {k}, chosen by taking several criteria together: the elbow in "
            "the within-cluster sum of squares, the average silhouette width, the Caliński-Harabasz index and "
            "the Davies-Bouldin index. "
          + f"The retained solution has an average silhouette width of {sil:.3f} and a Caliński-Harabasz index "
            f"of {ch:.1f}, and the clusters account for {100 * between:.1f}% of the total sum of squares. "
          + "Each cluster is described by the means of the original variables, by a one-way analysis of "
            "variance of every variable across the clusters, and by the silhouette width of each case, which "
            "shows how well that case sits in its own cluster rather than the nearest other one.")
    ar = (f"صُنِّفت الحالات الـ{n} على {p} متغيّراً بـ{m_ar}"
          + ("، بعد تقييس كل متغيّر إلى متوسط صفر وانحراف معياري واحد حتى لا يهيمن متغيّر على المسافة بسبب "
             "وحدته. " if standardize else "، على المتغيّرات بوحداتها الأصلية. "))
    ar += (f"وحُدِّد عدد العناقيد بـ{k}، اختياراً بمحكّات مجتمعة: انكسار منحنى مجموع المربعات داخل العنقود، "
           "ومتوسط عرض السيلويت، ومؤشر تشالينسكي-هارباز، ومؤشر ديفيز-بولدِن. "
           f"وبلغ متوسط عرض السيلويت في الحل المعتمد {sil:.3f}، ومؤشر تشالينسكي-هارباز {ch:.1f}، "
           f"وتفسّر العناقيد {100 * between:.1f}% من مجموع المربعات الكلي. "
           "ويُوصف كل عنقود بمتوسطات المتغيّرات بوحداتها الأصلية، وبتحليل تباين أحادي لكل متغيّر بين "
           "العناقيد، وبعرض السيلويت لكل حالة الذي يبيّن مدى انتمائها إلى عنقودها لا إلى أقرب عنقود آخر.")
    keys = ["kaufman", "everitt", "rousseeuw", "calinski", "daviesbouldin", "milligan"]
    keys += ["macqueen", "hartigan"] if "k-means" in method else ["ward"] if "hierarchical" in method else []
    return (ar if lang == "ar" else en), [REFS[x] for x in dict.fromkeys(keys)]


def _mediation(lang, n=0, x="X", m="M", y="Y", n_boot=5000, conf=0.95, kind="simple", covariates=(),
               mediators=(), **kw):
    many = len(mediators) > 1
    cov_en = (f" The analysis controlled for {', '.join(map(str, covariates))}." if len(covariates) else "")
    cov_ar = (f" وضُبطت في التحليل المتغيّرات: {'، '.join(map(str, covariates))}." if len(covariates) else "")
    en = (f"Whether {m if isinstance(m, str) else ', '.join(map(str, mediators))} carries the effect of {x} on "
          f"{y} was tested on {n} cases by the approach of Preacher and Hayes, which the PROCESS macro "
          "implements. Two ordinary least squares models were estimated — the mediator on the predictor (path "
          "a) and the outcome on both the predictor and the mediator (paths b and c') — and the indirect effect "
          "was taken as the product a·b. "
          + ("Because there is more than one mediator, the specific indirect effect through each of them is "
             "reported together with the total indirect effect and the pairwise contrasts, each mediator being "
             "controlled for the others. " if many else "")
          + f"Inference rests on {n_boot} bootstrap resamples: the percentile and bias-corrected "
            f"{int(conf * 100)}% intervals of the indirect effect are reported, and the effect is taken as "
            "established when the interval excludes zero. The bootstrap is used rather than the causal-steps "
            "rules of Baron and Kenny or the Sobel test, because the sampling distribution of a product is "
            "skewed and the normal-theory test is the least powerful of the available tests; the Sobel "
            "statistic is reported only for comparison with the older literature. A significant indirect "
            "effect is evidence of mediation whether or not the total effect is significant." + cov_en)
    ar = (f"اختُبر ما إذا كان {m if isinstance(m, str) else '، '.join(map(str, mediators))} ينقل أثر {x} في "
          f"{y} على {n} حالة بأسلوب بريتشر وهايز الذي تنفّذه أداة PROCESS. وقُدِّر أنموذجان بالمربعات "
          "الصغرى: الوسيط على المتغيّر المستقل (المسار a)، والمتغيّر التابع على المستقل والوسيط معاً "
          "(المساران b وc')، واتُّخذ الأثر غير المباشر حاصل ضرب a في b. "
          + ("ولأن الوسائط أكثر من واحد يُعرض الأثر غير المباشر النوعي عبر كل وسيط إلى جانب الأثر غير المباشر "
             "الكلي والمقارنات الزوجية، مع ضبط كل وسيط بالوسائط الأخرى. " if many else "")
          + f"ويستند الاستدلال إلى {n_boot} عيّنة إعادة معاينة (bootstrap): تُعرض الفترتان المئينية والمصحَّحة "
            f"من التحيّز عند {int(conf * 100)}% للأثر غير المباشر، ويُعدّ الأثر متحققاً إذا لم تشمل الفترة "
            "الصفر. واستُخدمت إعادة المعاينة بدلاً من خطوات بارون وكيني السببية أو اختبار سوبل، لأن التوزيع "
            "الاحتمالي لحاصل الضرب ملتوٍ واختبار التوزيع الاعتدالي أقلّ الاختبارات قدرةً؛ ولا تُعرض إحصاءة "
            "سوبل إلا للمقارنة بالأدبيات الأقدم. ودلالة الأثر غير المباشر دليلٌ على الوساطة سواء كان الأثر "
            "الكلي دالًّا أم لا." + cov_ar)
    keys = ["baronkenny", "sobel", "preacher04", "hayes22", "zhao", "mackinnon", "efron"]
    if many:
        keys.insert(3, "preacher08")
    if kind == "serial":
        keys.append("rucker")
    return (ar if lang == "ar" else en), [REFS[x] for x in dict.fromkeys(keys)]


def _moderation(lang, n=0, x="X", w="W", y="Y", covariates=(), conf=0.95, jn=True, **kw):
    cov_en = (f" The analysis controlled for {', '.join(map(str, covariates))}." if len(covariates) else "")
    cov_ar = (f" وضُبطت في التحليل المتغيّرات: {'، '.join(map(str, covariates))}." if len(covariates) else "")
    en = (f"Whether the effect of {x} on {y} depends on {w} was tested on {n} cases by hierarchical regression. "
          f"Both predictors were mean-centred before their product was formed, so that the coefficient of {x} "
          f"is its effect at the mean of {w} and the product term is not collinear with its components. "
          "Moderation is established by the coefficient of the product term and by the increase in R² it "
          "produces over the model without it. The effect of the predictor was then probed by simple slopes one "
          f"standard deviation below the mean of {w}, at the mean and one above (Aiken & West, 1991), "
          + ("and by the Johnson-Neyman technique, which gives the whole range of the moderator over which the "
             f"effect of {x} is significant rather than only these three points." if jn else "each tested "
             "against zero.")
          + cov_en)
    ar = (f"اختُبر ما إذا كان أثر {x} في {y} يتوقف على {w} على {n} حالة بالانحدار المتعدد الهرمي. وقد مُركِز "
          f"المتغيّران حول متوسطيهما قبل تكوين حاصل ضربهما، فيكون معامل {x} أثره عند متوسط {w} ولا يكون حدّ "
          "التفاعل مرتبطاً خطياً بمكوّنيه. وتتحقق الموازنة (التعديل) بدلالة معامل حدّ التفاعل وبمقدار الزيادة "
          "في معامل التحديد التي يُحدثها على الأنموذج دونه. ثم استُقصي أثر المتغيّر المستقل بالميول البسيطة "
          f"عند انحراف معياري دون متوسط {w}، وعند المتوسط، وعند انحراف معياري فوقه (أيكن وويست، 1991)، "
          + (f"وبطريقة جونسون-نيومان التي تعطي كامل المدى من قيم المعدِّل الذي يكون فيه أثر {x} دالًّا، لا "
             "هذه النقاط الثلاث وحدها." if jn else "واختُبر كل منها في مقابل الصفر.") + cov_ar)
    keys = ["aiken", "hayes22"] + (["johnsonneyman", "hayesmatthes"] if jn else [])
    return (ar if lang == "ar" else en), [REFS[x] for x in keys]


# --------------------------------------------------------------------------------------------- interpretation
def interpret_factors(f, cross=None, lang="en", kind="efa") -> str:
    var = float(f.variance.loc["Cumulative Var"].iloc[-1])
    strong = int((f.loadings.abs() >= 0.50).any(axis=1).sum())
    low = f.communality[f.communality < 0.30]
    phi = None
    if f.phi is not None:
        off = f.phi.to_numpy(float)[np.triu_indices(f.n_factors, 1)]
        phi = (float(np.abs(off).min()), float(np.abs(off).max()))
    name = "components" if kind == "pca" else "factors"
    name_ar = "مكوّنات" if kind == "pca" else "عوامل"
    if lang == "ar":
        s = (f"استُخلص {f.n_factors} {name_ar} من {len(f.loadings)} متغيّراً على {f.n} حالة، تفسّر مجتمعةً "
             f"{100 * var:.1f}% من التباين الكلي، ويتوزع ذلك على: "
             + "، و".join(f"{nm} ({100 * v:.1f}%)" for nm, v in
                          zip(f.variance.columns, f.variance.loc["Proportion Var"])) + ". ")
        s += f"وتشبّعت {strong} من {len(f.loadings)} فقرة تشبّعاً يبلغ 0.50 أو أكثر بعاملٍ واحد على الأقل. "
        if len(low):
            s += (f"وانخفض الاشتراك عن 0.30 في: {'، '.join(map(str, low.index))}، فنصيب هذه الفقرات من "
                  "التباين المشترك ضعيف وتستحق المراجعة. ")
        else:
            s += "ولم ينخفض الاشتراك عن 0.30 في أي فقرة. "
        if phi:
            s += (f"وتراوحت الارتباطات بين العوامل بين {phi[0]:.2f} و{phi[1]:.2f}؛ "
                  + ("وهي مرتفعة إلى حدٍّ يثير السؤال عن تمايز العوامل. " if phi[1] > 0.85 else
                     "وهي تؤكد أن التدوير المائل كان الاختيار المناسب مع بقاء العوامل متمايزة. "
                     if phi[1] > 0.30 else "وضعفها يعني أن تدويراً متعامداً كان سيكفي. "))
        if cross is not None and len(cross):
            s += (f"وتحتاج {len(cross)} فقرة إلى مراجعة: "
                  + "، ".join(f"«{r['Item']}»" for _, r in cross.head(6).iterrows())
                  + ("…" if len(cross) > 6 else "")
                  + " إمّا لتشبّعها بأكثر من عامل أو لعدم تشبّعها بأيٍّ منها. ")
        else:
            s += "ولا توجد فقرة تتشبّع بأكثر من عامل أو لا تتشبّع بأيٍّ منها، فالبنية بسيطة وواضحة. "
        return s
    s = (f"{f.n_factors} {name} were extracted from {len(f.loadings)} variables on {f.n} cases, accounting "
         f"together for {100 * var:.1f}% of the variance: "
         + ", ".join(f"{nm} {100 * v:.1f}%" for nm, v in zip(f.variance.columns, f.variance.loc["Proportion Var"]))
         + ". ")
    s += f"{strong} of the {len(f.loadings)} items load at 0.50 or above on at least one {name[:-1]}. "
    if len(low):
        s += (f"Communality falls below 0.30 for {', '.join(map(str, low.index))}, so those items share little "
              "variance with the rest and deserve review. ")
    else:
        s += "No item has a communality below 0.30. "
    if phi:
        s += (f"The factors correlate between {phi[0]:.2f} and {phi[1]:.2f}, "
              + ("high enough to question whether they are distinguishable. " if phi[1] > 0.85 else
                 "which confirms that an oblique rotation was the right choice while leaving the factors "
                 "distinct. " if phi[1] > 0.30 else "low enough that an orthogonal rotation would have done. "))
    if cross is not None and len(cross):
        s += (f"{len(cross)} items need attention — "
              + ", ".join(str(r["Item"]) for _, r in cross.head(6).iterrows())
              + ("…" if len(cross) > 6 else "")
              + " — because they load on more than one factor or on none. ")
    else:
        s += "No item cross-loads or fails to load, so the structure is simple and clear. "
    return s


def interpret_cfa(c, lang="en") -> str:
    m = c.measures
    poor = [r["Index"] for _, r in c.fit.iterrows() if r["Verdict"] == "poor"]
    rel = c.reliability
    bad_load = c.loadings[(c.loadings["op"] == "=~") & (c.loadings["std.all"].abs() < 0.50)]
    top = c.modification.head(1)
    if lang == "ar":
        s = (f"بلغ مربع كاي {m['chisq']:.2f} بدرجات حرية {int(m['df'])} و{_ar_p(m['pvalue'])}، "
             f"ونسبة مربع كاي إلى درجات الحرية {m['chisq/df']:.2f}. وبلغ مؤشر المطابقة المقارن "
             f"{m['cfi']:.3f}، ومؤشر تاكر-لويس {m['tli']:.3f}، وجذر متوسط مربعات خطأ التقريب "
             f"{m['rmsea']:.3f} (فترة ثقة 90%: {m['rmsea.ci.lower']:.3f}–{m['rmsea.ci.upper']:.3f})، "
             f"وجذر متوسط مربعات البواقي المعياري {m['srmr']:.3f}. ")
        s += ("ومطابقة الأنموذج للبيانات جيدة بمحكّات هيو وبنتلر. " if not poor else
              f"ولا تبلغ المؤشرات الآتية حدودها المتعارف عليها: {'، '.join(poor)}. ")
        s += (f"وتراوح الثبات المركَّب للعوامل بين {rel['CR'].min():.3f} و{rel['CR'].max():.3f}، "
              f"ومتوسط التباين المستخلَص بين {rel['AVE'].min():.3f} و{rel['AVE'].max():.3f}"
              + ("، وكلها تجتاز حدَّي 0.70 و0.50. " if bool(rel['CR ≥ 0.70'].all() and rel['AVE ≥ 0.50'].all())
                 else "، ولا تجتاز كلها حدَّي 0.70 و0.50. "))
        if len(bad_load):
            s += (f"وانخفض التشبّع المعياري عن 0.50 في: "
                  f"{'، '.join(bad_load['rhs'].astype(str).head(5))}. ")
        if len(top) and float(top['mi'].iloc[0]) > 10:
            r = top.iloc[0]
            s += (f"وأكبر مؤشر تعديل ({float(r['mi']):.1f}) يخص {r['lhs']} {r['op']} {r['rhs']}؛ ولا يُؤخذ به "
                  "إلا إذا كان له ما يسنده نظرياً، فتعديل الأنموذج على أساس البيانات وحدها يجعله وصفاً "
                  "للعيّنة لا اختباراً للفرض.")
        return s
    s = (f"The chi-square is {m['chisq']:.2f} on {int(m['df'])} degrees of freedom, p {_en_p(m['pvalue'])}, a "
         f"ratio of {m['chisq/df']:.2f}. The comparative fit index is {m['cfi']:.3f}, the Tucker-Lewis index "
         f"{m['tli']:.3f}, the error of approximation {m['rmsea']:.3f} (90% CI {m['rmsea.ci.lower']:.3f} to "
         f"{m['rmsea.ci.upper']:.3f}) and the standardised residual {m['srmr']:.3f}. ")
    s += ("The model fits closely by the Hu and Bentler criteria. " if not poor else
          f"These indices fall short of their conventional thresholds: {', '.join(poor)}. ")
    s += (f"Composite reliability runs from {rel['CR'].min():.3f} to {rel['CR'].max():.3f} and average variance "
          f"extracted from {rel['AVE'].min():.3f} to {rel['AVE'].max():.3f}"
          + (", all clearing 0.70 and 0.50. " if bool(rel["CR ≥ 0.70"].all() and rel["AVE ≥ 0.50"].all())
             else ", not all of which clear 0.70 and 0.50. "))
    if len(bad_load):
        s += f"Standardised loadings fall below 0.50 for {', '.join(bad_load['rhs'].astype(str).head(5))}. "
    if len(top) and float(top["mi"].iloc[0]) > 10:
        r = top.iloc[0]
        s += (f"The largest modification index ({float(r['mi']):.1f}) is for {r['lhs']} {r['op']} {r['rhs']}; it "
              "should be acted on only where theory supports it, since respecifying a model from the data alone "
              "turns a test of the hypothesis into a description of the sample.")
    return s


def interpret_cluster(c, known=None, lang="en") -> str:
    from analytics.cluster import silhouette_label
    q = c.quality
    big = c.sizes.loc[c.sizes["n"].idxmax()]
    small = c.sizes.loc[c.sizes["n"].idxmin()]
    top = c.anova.head(3)
    neg = q["negative silhouettes"]
    if lang == "ar":
        s = (f"قُسِّمت {c.n} حالة إلى {c.k} عناقيد بطريقة {c.method}. وتراوح حجم العنقود بين "
             f"{int(small['n'])} حالة ({small['Cluster']}) و{int(big['n'])} حالة ({big['Cluster']}). "
             f"وتفسّر العناقيد {100 * q['between / total']:.1f}% من مجموع المربعات الكلي، وبلغ متوسط عرض "
             f"السيلويت {q['average silhouette']:.3f} وهو بنية "
             + {"strong": "قوية", "reasonable": "معقولة", "weak": "ضعيفة",
                "no structure": "غير متمايزة"}[silhouette_label(q["average silhouette"])]
             + f"، ومؤشر تشالينسكي-هارباز {q['Calinski-Harabasz']:.1f}. ")
        s += ("وأقوى ما يميّز العناقيد: " + "، و".join(
            f"{r['Variable']} (F = {r['F']:.1f}، η² = {r['η²']:.2f})" for _, r in top.iterrows()) + ". ")
        s += (f"ووقعت {neg} حالة بعرض سيلويت سالب، أي أنها أقرب إلى عنقود آخر من عنقودها، فتستحق المراجعة. "
              if neg else "ولم تقع أي حالة بعرض سيلويت سالب، فكل حالة أقرب إلى عنقودها من أي عنقود آخر. ")
        if known is not None:
            s += (f"وبمقارنة التقسيم بالتصنيف المعروف بلغ معامل راند المعدَّل {known['adjusted Rand']:.3f} "
                  f"ومعامل كرامر {known['Cramer V']:.3f} ({_ar_p(known['p'])}).")
        return s
    s = (f"{c.n} cases were split into {c.k} clusters by {c.method}. Cluster size runs from {int(small['n'])} "
         f"({small['Cluster']}) to {int(big['n'])} ({big['Cluster']}). The clusters account for "
         f"{100 * q['between / total']:.1f}% of the total sum of squares; the average silhouette width is "
         f"{q['average silhouette']:.3f}, which is {silhouette_label(q['average silhouette'])} structure, and "
         f"the Caliński-Harabasz index is {q['Calinski-Harabasz']:.1f}. ")
    s += ("The clusters differ most on " + ", ".join(
        f"{r['Variable']} (F = {r['F']:.1f}, η² = {r['η²']:.2f})" for _, r in top.iterrows()) + ". ")
    s += (f"{neg} cases have a negative silhouette width, meaning they sit closer to another cluster than to "
          "their own and should be looked at. " if neg else
          "No case has a negative silhouette width, so every case sits closer to its own cluster than to any "
          "other. ")
    if known is not None:
        s += (f"Against the known grouping the adjusted Rand index is {known['adjusted Rand']:.3f} and Cramér's "
              f"V is {known['Cramer V']:.3f} (p {_en_p(known['p'])}).")
    return s


def interpret_mediation(res, lang="en") -> str:
    s_ = res["summary"]
    ind = res["indirect"]
    tot, dir_ = s_["total effect (c)"], s_["direct effect (c')"]
    lo, hi = s_["indirect lower"], s_["indirect upper"]
    sig = not (lo <= 0 <= hi)
    full = sig and s_["direct p"] > 0.05
    if lang == "ar":
        s = (f"بلغ الأثر الكلي لـ{s_['x']} في {s_['y']} {tot:.4f} ({_ar_p(s_['total p'])})، والأثر المباشر "
             f"بعد إدخال الوسيط {dir_:.4f} ({_ar_p(s_['direct p'])}). وبلغ الأثر غير المباشر "
             f"{s_['total indirect']:.4f}، وفترة إعادة المعاينة عند {int(100 * s_['confidence'])}% "
             f"[{lo:.4f}، {hi:.4f}] بناءً على {s_['bootstrap samples']} عيّنة. ")
        s += ("ولأن الفترة لا تشمل الصفر فالأثر غير المباشر متحقق" if sig else
              "ولأن الفترة تشمل الصفر فلا دليل على أثر غير مباشر")
        if sig:
            s += ("، وانعدام دلالة الأثر المباشر يعني وساطة تامة من حيث الدلالة الإحصائية؛ "
                  "والأدقّ وصفها بأنها وساطة غير مباشرة فحسب، لأن عدم الدلالة ليس إثباتاً لانعدام الأثر. "
                  if full else "، مع بقاء الأثر المباشر دالًّا، فالوساطة جزئية. ")
            s += (f"ويمرّ {100 * abs(s_['proportion mediated']):.1f}% من الأثر الكلي عبر الوسيط. "
                  if np.isfinite(s_["proportion mediated"]) and 0 < s_["proportion mediated"] <= 1.5 else "")
        else:
            s += ". "
        if len(ind) > 1:
            best = ind.loc[ind["indirect (a·b)"].abs().idxmax()]
            s += (f"وأقوى مسار غير مباشر عبر «{best['Mediator']}» ({best['indirect (a·b)']:.4f}، "
                  f"[{best['lower']:.4f}، {best['upper']:.4f}]). ")
            n_sig = int(ind["significant"].sum())
            s += f"ومن {len(ind)} وسيطاً كان {n_sig} منها ذا أثر غير مباشر دالٍّ. "
        return s
    s = (f"The total effect of {s_['x']} on {s_['y']} is {tot:.4f} (p {_en_p(s_['total p'])}) and the direct "
         f"effect once the mediator is entered is {dir_:.4f} (p {_en_p(s_['direct p'])}). The indirect effect "
         f"is {s_['total indirect']:.4f} with a {int(100 * s_['confidence'])}% bootstrap interval of "
         f"[{lo:.4f}, {hi:.4f}] from {s_['bootstrap samples']} resamples. ")
    s += ("The interval excludes zero, so the indirect effect is established" if sig else
          "The interval includes zero, so there is no evidence of an indirect effect")
    if sig:
        s += (", and with the direct effect no longer significant the mediation is complete in the statistical "
              "sense; it is safer to call it indirect-only mediation, since a non-significant direct effect is "
              "not proof that none exists. " if full else
              ", while the direct effect remains significant, so the mediation is partial. ")
        s += (f"{100 * abs(s_['proportion mediated']):.1f}% of the total effect passes through the mediator. "
              if np.isfinite(s_["proportion mediated"]) and 0 < s_["proportion mediated"] <= 1.5 else "")
    else:
        s += ". "
    if len(ind) > 1:
        best = ind.loc[ind["indirect (a·b)"].abs().idxmax()]
        s += (f"The strongest indirect path runs through {best['Mediator']} ({best['indirect (a·b)']:.4f}, "
              f"[{best['lower']:.4f}, {best['upper']:.4f}]). ")
        s += f"{int(ind['significant'].sum())} of the {len(ind)} mediators carry a significant indirect effect. "
    return s


def interpret_moderation(res, lang="en") -> str:
    s_ = res["summary"]
    sl = res["slopes"]
    jn = res.get("johnson_neyman", {})
    sig = s_["interaction p"] < 0.05
    if lang == "ar":
        s = (f"بلغ معامل حدّ التفاعل بين {s_['x']} و{s_['w']} {s_['interaction b']:.4f} "
             f"(خطأ معياري {s_['interaction SE']:.4f}، t = {s_['interaction t']:.3f}، "
             f"{_ar_p(s_['interaction p'])})، وزاد معامل التحديد بمقدار {s_['ΔR²']:.4f} ليبلغ "
             f"{s_['R²']:.4f} ({_ar_p(s_['p (F change)'])}). ")
        s += (f"فأثر {s_['x']} في {s_['y']} يتوقف على {s_['w']}. " if sig else
              f"فلا دليل على أن أثر {s_['x']} في {s_['y']} يتوقف على {s_['w']}. ")
        s += ("وبلغ ميل " + s_["x"] + " " + "، و".join(
            f"{r['slope of ' + s_['x']]:.4f} عند {r['Moderator']} ({_ar_p(r['p-value'])})"
            for _, r in sl.iterrows()) + ". ")
        if jn.get("boundaries in range"):
            s += (f"وتحدِّد طريقة جونسون-نيومان أن الأثر دالٌّ "
                  f"{'خارج' if jn.get('inside') else 'داخل'} المدى "
                  f"{'، '.join(f'{b:.4g}' for b in jn['boundaries'])} من قيم {s_['w']}. ")
        elif jn.get("boundaries"):
            s += (f"وتقع حدود جونسون-نيومان خارج مدى {s_['w']} الملاحظ، فالأثر "
                  + ("دالٌّ عند كل القيم الملاحظة للمعدِّل. " if bool(sl["significant"].all())
                     else "غير دالٍّ عند كل القيم الملاحظة للمعدِّل. "))
        return s
    s = (f"The product of {s_['x']} and {s_['w']} has a coefficient of {s_['interaction b']:.4f} (SE "
         f"{s_['interaction SE']:.4f}, t = {s_['interaction t']:.3f}, p {_en_p(s_['interaction p'])}), and "
         f"raises R² by {s_['ΔR²']:.4f} to {s_['R²']:.4f} (p {_en_p(s_['p (F change)'])}). ")
    s += (f"The effect of {s_['x']} on {s_['y']} therefore depends on {s_['w']}. " if sig else
          f"There is no evidence that the effect of {s_['x']} on {s_['y']} depends on {s_['w']}. ")
    s += (f"The slope of {s_['x']} is " + ", ".join(
        f"{r['slope of ' + s_['x']]:.4f} at {r['Moderator']} (p {_en_p(r['p-value'])})"
        for _, r in sl.iterrows()) + ". ")
    if jn.get("boundaries in range"):
        s += (f"The Johnson-Neyman technique puts the region of significance "
              f"{'outside' if jn.get('inside') else 'inside'} the boundaries "
              f"{', '.join(f'{b:.4g}' for b in jn['boundaries'])} of {s_['w']}. ")
    elif jn.get("boundaries"):
        s += (f"The Johnson-Neyman boundaries fall outside the observed range of {s_['w']}, so the effect is "
              + ("significant at every observed value of the moderator. " if bool(sl["significant"].all())
                 else "not significant at any observed value of the moderator. "))
    return s


# --------------------------------------------------------------------------------------------- code
def code(kind: str, **kw) -> dict:
    fn = kw.get("file", "your_data.csv")
    items = list(kw.get("items", ["Q1", "Q2", "Q3"]))
    il = ", ".join(f"'{c}'" for c in items)
    rl = ", ".join(f'"{c}"' for c in items)
    k = kw.get("k", 3)
    if kind in ("pca", "efa"):
        rot = kw.get("rotation", "oblimin")
        fm = {"minimum residual": "minres", "maximum likelihood": "ml", "principal axis": "pa"}.get(
            kw.get("method", "minres"), "minres")
        r = ["library(psych)", f"d <- read.csv('{fn}')", f"x <- d[, c({rl})]",
             "KMO(x); cortest.bartlett(x)              # is the matrix factorable?",
             "fa.parallel(x, fa = 'both')              # how many factors?", "VSS(x, n = 6)$map",
             (f"f <- principal(x, nfactors = {k}, rotate = '{rot}')" if kind == "pca"
              else f"f <- fa(x, nfactors = {k}, rotate = '{rot}', fm = '{fm}')"),
             "print(f, cut = 0.30, sort = TRUE)", "f$Vaccounted; f$communality; f$residual",
             "if (!is.null(f$Phi)) f$Phi                # factor correlations, for an oblique rotation"]
        py = ["import pandas as pd", "from analytics import factor as fc", f"d = pd.read_csv('{fn}')",
              f"cols = [{il}]", "print(fc.kmo(d, cols)['KMO']); print(fc.bartlett_sphericity(d, cols))",
              "print(fc.how_many_factors(d, cols))",
              (f"f = fc.pca(d, cols, n_factors={k}, rotation='{rot}')" if kind == "pca"
               else f"f = fc.efa(d, cols, n_factors={k}, method='{fm}', rotation='{rot}')"),
              "print(fc.loading_table(f, cutoff=0.30))", "print(f.variance); print(f.phi)",
              "print(fc.cross_loadings(f))"]
        stt = [f'import delimited "{fn}", clear',
               ("pca " + " ".join(items) + f", components({k})" if kind == "pca"
                else "factor " + " ".join(items) + f", factors({k}) ipf"),
               "estat kmo", f"rotate, {'varimax' if rot in ('varimax','none') else 'oblique oblimin'}",
               "estat common", "screeplot", "predict f1 f2 f3"]
    elif kind == "cfa":
        model = kw.get("model", "F1 =~ q1 + q2 + q3")
        r = ["library(lavaan)", f"d <- read.csv('{fn}')", "model <- '", model, "'",
             "fit <- cfa(model, data = d)", "summary(fit, fit.measures = TRUE, standardized = TRUE)",
             "fitMeasures(fit, c('chisq','df','pvalue','cfi','tli','rmsea','rmsea.ci.lower',",
             "                   'rmsea.ci.upper','srmr','gfi','aic','bic'))",
             "modindices(fit, sort = TRUE, maximum.number = 10)",
             "library(semTools); reliability(fit)       # composite reliability and AVE"]
        py = ["import pandas as pd", "from analytics import cfa as cf", f"d = pd.read_csv('{fn}')",
              "model = '''", model, "'''", "f = cf.cfa(d, model)", "print(f.fit)",
              "print(f.loadings); print(f.reliability)", "print(f.factor_corr)",
              "print(f.modification.head(10))"]
        stt = [f'import delimited "{fn}", clear',
               "sem (" + model.split("=~")[0].strip() + " -> " + " ".join(items) + "), standardized",
               "estat gof, stats(all)", "estat eqgof", "estat mindices"]
    elif kind == "cluster":
        method = kw.get("method", "kmeans")
        link = kw.get("linkage", "ward.D2")
        r = ["library(cluster); library(fpc)", f"d <- read.csv('{fn}')", f"z <- scale(d[, c({rl})])",
             "# how many clusters?",
             "sapply(2:10, function(k) mean(silhouette(kmeans(z, k, nstart = 50)$cluster, dist(z))[, 3]))",
             (f"cl <- kmeans(z, centers = {k}, nstart = 50); cl$cluster" if method == "kmeans"
              else f"hc <- hclust(dist(z), method = '{link}'); cl <- cutree(hc, {k}); plot(hc)"
              if method == "hierarchical" else f"pm <- pam(z, {k}); cl <- pm$clustering"),
             "cluster.stats(dist(z), cl)$ch            # Calinski-Harabasz",
             "plot(silhouette(cl, dist(z)))",
             "aggregate(d[, c(" + rl + ")], by = list(cluster = cl), FUN = mean)"]
        py = ["import pandas as pd", "from analytics import cluster as cl", f"d = pd.read_csv('{fn}')",
              f"cols = [{il}]", "print(cl.how_many_clusters(d, cols, k_max=10)['best'])",
              (f"c = cl.kmeans(d, cols, k={k})" if method == "kmeans"
               else f"c = cl.hierarchical(d, cols, k={k}, method='{link.replace('.D2','')}')"
               if method == "hierarchical" else f"c = cl.kmedoids(d, cols, k={k})"),
              "print(c.sizes); print(c.centres_raw); print(c.anova)", "print(c.quality)",
              "print(c.silhouette.groupby('Cluster')['silhouette'].mean())"]
        stt = [f'import delimited "{fn}", clear',
               ("cluster kmeans " + " ".join(items) + f", k({k}) measure(L2) start(krandom(1)) name(km)"
                if method == "kmeans" else
                "cluster wardslinkage " + " ".join(items) + ", measure(L2) name(hc)"),
               f"cluster generate g = groups({k}), name(" + ("km" if method == "kmeans" else "hc") + ")",
               "cluster stop, rule(calinski)", "table g, statistic(mean " + " ".join(items) + ")"]
    elif kind == "mediation":
        x, m, y = kw.get("x", "X"), kw.get("m", "M"), kw.get("y", "Y")
        ms = m if isinstance(m, str) else " + ".join(m)
        r = ["library(lavaan)", f"d <- read.csv('{fn}')", "model <- '",
             f"  {m if isinstance(m, str) else m[0]} ~ a*{x}",
             f"  {y} ~ cp*{x} + b*{m if isinstance(m, str) else m[0]}",
             "  indirect := a*b", "  total := cp + a*b", "'",
             "fit <- sem(model, data = d, se = 'bootstrap', bootstrap = 5000)",
             "parameterEstimates(fit, boot.ci.type = 'perc')",
             "# or with the mediation package:",
             f"library(mediation); mediate(lm({ms} ~ {x}, d), lm({y} ~ {x} + {ms}, d),",
             f"        treat = '{x}', mediator = '{ms}', boot = TRUE, sims = 5000)"]
        py = ["import pandas as pd", "from analytics import mediation as md", f"d = pd.read_csv('{fn}')",
              f"r = md.mediate(d, '{x}', {repr(m)}, '{y}', n_boot=5000)",
              "print(r['indirect']); print(r['summary'])", "print(r['models']['outcome'])",
              "# contrasts between mediators, when there is more than one:", "print(r['contrasts'])"]
        stt = [f'import delimited "{fn}", clear',
               f"sem ({m if isinstance(m, str) else m[0]} <- {x}) ({y} <- {x} {m if isinstance(m, str) else m[0]})",
               f"nlcom _b[{m if isinstance(m, str) else m[0]}:{x}]*_b[{y}:{m if isinstance(m, str) else m[0]}]",
               "* bootstrap the indirect effect:",
               f"bootstrap ind = (_b[{m if isinstance(m, str) else m[0]}:{x}]*_b[{y}:{m if isinstance(m, str) else m[0]}]), reps(5000): ///",
               f"    sem ({m if isinstance(m, str) else m[0]} <- {x}) ({y} <- {x} {m if isinstance(m, str) else m[0]})",
               "estat bootstrap, percentile bc"]
    else:                                                        # moderation
        x, w, y = kw.get("x", "X"), kw.get("w", "W"), kw.get("y", "Y")
        r = [f"d <- read.csv('{fn}')", f"d$xc <- scale(d${x}, scale = FALSE)",
             f"d$wc <- scale(d${w}, scale = FALSE)",
             f"m <- lm({y} ~ xc * wc, data = d); summary(m)",
             f"m0 <- lm({y} ~ xc + wc, data = d); anova(m0, m)   # the change in R squared",
             "library(interactions)",
             "sim_slopes(m, pred = xc, modx = wc, jnplot = TRUE)   # simple slopes and Johnson-Neyman",
             "interact_plot(m, pred = xc, modx = wc, interval = TRUE)"]
        py = ["import pandas as pd", "from analytics import mediation as md", f"d = pd.read_csv('{fn}')",
              f"r = md.moderate(d, '{x}', '{w}', '{y}')",
              "print(r['model']); print(r['slopes'])", "print(r['summary'])",
              "print(r['johnson_neyman'])",
              f"print(md.simple_slopes_plot_data(d, '{x}', '{w}', '{y}', r))"]
        stt = [f'import delimited "{fn}", clear', f"center {x} {w}, prefix(c_)",
               f"regress {y} c_{x}##c.c_{w}", f"margins, dydx(c_{x}) at(c_{w} = (-1 0 1))",
               "marginsplot", "* Johnson-Neyman needs a user command:", "* ssc install moderate"]
    return {"R": "\n".join(x for x in r if x), "Python": "\n".join(py), "Stata": "\n".join(stt)}
