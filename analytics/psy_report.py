# ==========================================
# Aetheris Research - v1.16 methodology, references, interpretation and code
# ==========================================
"""Reporting for the social and psychological statistics wing: reliability, judges' agreement, validity,
item analysis, item response theory and norms."""
from __future__ import annotations

import numpy as np

REFS = {
    "cronbach": "Cronbach, L. J. (1951). Coefficient alpha and the internal structure of tests. Psychometrika, 16(3), 297–334.",
    "guttman": "Guttman, L. (1945). A basis for analyzing test-retest reliability. Psychometrika, 10(4), 255–282.",
    "feldt": "Feldt, L. S., Woodruff, D. J. & Salih, F. A. (1987). Statistical inference for coefficient alpha. Applied Psychological Measurement, 11(1), 93–103.",
    "mcdonald": "McDonald, R. P. (1999). Test Theory: A Unified Treatment. Erlbaum.",
    "revelle": "Revelle, W. & Zinbarg, R. E. (2009). Coefficients alpha, beta, omega and the glb: comments on Sijtsma. Psychometrika, 74(1), 145–154.",
    "dunn": "Dunn, T. J., Baguley, T. & Brunsden, V. (2014). From alpha to omega: a practical solution to the pervasive problem of internal consistency estimation. British Journal of Psychology, 105(3), 399–412.",
    "kr": "Kuder, G. F. & Richardson, M. W. (1937). The theory of the estimation of test reliability. Psychometrika, 2(3), 151–160.",
    "spearman": "Spearman, C. (1910). Correlation calculated from faulty data. British Journal of Psychology, 3(3), 271–295.",
    "brown": "Brown, W. (1910). Some experimental results in the correlation of mental abilities. British Journal of Psychology, 3(3), 296–322.",
    "shrout": "Shrout, P. E. & Fleiss, J. L. (1979). Intraclass correlations: uses in assessing rater reliability. Psychological Bulletin, 86(2), 420–428.",
    "mcgraw": "McGraw, K. O. & Wong, S. P. (1996). Forming inferences about some intraclass correlation coefficients. Psychological Methods, 1(1), 30–46.",
    "koo": "Koo, T. K. & Li, M. Y. (2016). A guideline of selecting and reporting intraclass correlation coefficients for reliability research. Journal of Chiropractic Medicine, 15(2), 155–163.",
    "cohen": "Cohen, J. (1960). A coefficient of agreement for nominal scales. Educational and Psychological Measurement, 20(1), 37–46.",
    "cohenw": "Cohen, J. (1968). Weighted kappa: nominal scale agreement with provision for scaled disagreement or partial credit. Psychological Bulletin, 70(4), 213–220.",
    "fleiss": "Fleiss, J. L. (1971). Measuring nominal scale agreement among many raters. Psychological Bulletin, 76(5), 378–382.",
    "landis": "Landis, J. R. & Koch, G. G. (1977). The measurement of observer agreement for categorical data. Biometrics, 33(1), 159–174.",
    "kripp": "Krippendorff, K. (2011). Computing Krippendorff's Alpha-Reliability. Departmental Papers, Annenberg School for Communication, University of Pennsylvania.",
    "kripp04": "Krippendorff, K. (2004). Content Analysis: An Introduction to Its Methodology (2nd ed.). Sage.",
    "kendall": "Kendall, M. G. & Babington Smith, B. (1939). The problem of m rankings. Annals of Mathematical Statistics, 10(3), 275–287.",
    "lawshe": "Lawshe, C. H. (1975). A quantitative approach to content validity. Personnel Psychology, 28(4), 563–575.",
    "ayre": "Ayre, C. & Scally, A. J. (2014). Critical values for Lawshe's content validity ratio: revisiting the original methods of calculation. Measurement and Evaluation in Counseling and Development, 47(1), 79–86.",
    "lynn": "Lynn, M. R. (1986). Determination and quantification of content validity. Nursing Research, 35(6), 382–385.",
    "polit": "Polit, D. F. & Beck, C. T. (2006). The content validity index: are you sure you know what's being reported? Research in Nursing & Health, 29(5), 489–497.",
    "polit07": "Polit, D. F., Beck, C. T. & Owen, S. V. (2007). Is the CVI an acceptable indicator of content validity? Research in Nursing & Health, 30(4), 459–467.",
    "aiken": "Aiken, L. R. (1985). Three coefficients for analyzing the reliability and validity of ratings. Educational and Psychological Measurement, 45(1), 131–142.",
    "penfield": "Penfield, R. D. & Giacobbi, P. R. (2004). Applying a score confidence interval to Aiken's item content-relevance index. Measurement in Physical Education and Exercise Science, 8(4), 213–225.",
    "campbell": "Campbell, D. T. & Fiske, D. W. (1959). Convergent and discriminant validation by the multitrait-multimethod matrix. Psychological Bulletin, 56(2), 81–105.",
    "fornell": "Fornell, C. & Larcker, D. F. (1981). Evaluating structural equation models with unobservable variables and measurement error. Journal of Marketing Research, 18(1), 39–50.",
    "henseler": "Henseler, J., Ringle, C. M. & Sarstedt, M. (2015). A new criterion for assessing discriminant validity in variance-based structural equation modeling. Journal of the Academy of Marketing Science, 43(1), 115–135.",
    "hair": "Hair, J. F., Hult, G. T. M., Ringle, C. M. & Sarstedt, M. (2022). A Primer on Partial Least Squares Structural Equation Modeling (3rd ed.). Sage.",
    "nunnally": "Nunnally, J. C. & Bernstein, I. H. (1994). Psychometric Theory (3rd ed.). McGraw-Hill.",
    "crocker": "Crocker, L. & Algina, J. (1986). Introduction to Classical and Modern Test Theory. Holt, Rinehart & Winston.",
    "kelley": "Kelley, T. L. (1939). The selection of upper and lower groups for the validation of test items. Journal of Educational Psychology, 30(1), 17–24.",
    "ebel": "Ebel, R. L. & Frisbie, D. A. (1991). Essentials of Educational Measurement (5th ed.). Prentice Hall.",
    "lordnovick": "Lord, F. M. & Novick, M. R. (1968). Statistical Theories of Mental Test Scores. Addison-Wesley.",
    "rasch": "Rasch, G. (1960). Probabilistic Models for Some Intelligence and Attainment Tests. Danish Institute for Educational Research.",
    "birnbaum": "Birnbaum, A. (1968). Some latent trait models and their use in inferring an examinee's ability. In F. M. Lord & M. R. Novick, Statistical Theories of Mental Test Scores (pp. 397–479). Addison-Wesley.",
    "bock": "Bock, R. D. & Aitkin, M. (1981). Marginal maximum likelihood estimation of item parameters: application of an EM algorithm. Psychometrika, 46(4), 443–459.",
    "wright": "Wright, B. D. & Masters, G. N. (1982). Rating Scale Analysis. MESA Press.",
    "embretson": "Embretson, S. E. & Reise, S. P. (2000). Item Response Theory for Psychologists. Erlbaum.",
    "hambleton": "Hambleton, R. K., Swaminathan, H. & Rogers, H. J. (1991). Fundamentals of Item Response Theory. Sage.",
    "angoff": "Angoff, W. H. (1971). Scales, norms and equivalent scores. In R. L. Thorndike (Ed.), Educational Measurement (2nd ed., pp. 508–600). American Council on Education.",
    "psych": "Revelle, W. (2024). psych: Procedures for Psychological, Psychometric, and Personality Research (R package version 2.4.1). Northwestern University.",
    "irr": "Gamer, M., Lemon, J. & Singh, I. F. P. (2019). irr: Various Coefficients of Interrater Reliability and Agreement (R package version 0.84.1).",
    "ltm": "Rizopoulos, D. (2006). ltm: an R package for latent variable modeling and item response theory analyses. Journal of Statistical Software, 17(5), 1–25.",
    "apa": "American Educational Research Association, American Psychological Association & National Council on Measurement in Education (2014). Standards for Educational and Psychological Testing. AERA.",
}


def methodology(topic: str, lang: str = "en", **kw) -> tuple[str, list]:
    """The first parameter is named `topic`, not `kind`, so a reporter below may take a `kind` of
    its own without colliding with it. That collision is silent in the worst way: Streamlit's
    guard turns the TypeError into a warning and the page renders empty.
    """
    f = {"reliability": _reliability, "agreement": _agreement, "content": _content, "validity": _validity,
         "items": _items, "irt": _irt, "norms": _norms}[topic]
    return f(lang, **kw)


# --------------------------------------------------------------------------------------------- methodology
def _reliability(lang, k=0, n=0, dims=0, measures=(), scale="Likert", **kw):
    m = ", ".join(measures) if measures else "Cronbach's alpha"
    en = (f"The internal consistency of the {k}-item {scale} scale was examined on the responses of {n} participants. "
          f"Reliability was estimated by {m}. Coefficient alpha was accompanied by its asymptotic standard error and "
          "by Feldt's confidence interval, and by the alpha-if-item-deleted table, so that any item whose removal "
          "would raise the coefficient could be identified. The corrected item-total correlation (the correlation of "
          "each item with the sum of the remaining items) was used as the criterion for retaining an item, the "
          "conventional minimum being 0.30. "
          + (f"Reliability was estimated separately for each of the {dims} dimensions of the scale, since alpha "
             "assumes a single underlying factor and is a lower bound to reliability when that assumption fails. "
             if dims > 1 else "")
          + "McDonald's omega was reported alongside alpha because omega does not require the items to be equally "
            "related to the common factor, and the standard error of measurement was derived from the reliability "
            "estimate to express the precision of an individual score in the units of the scale. Coefficients of "
            "0.70 or above were taken as acceptable for research purposes and 0.80 or above as good, following "
            "Nunnally and Bernstein (1994).")
    ar = (f"فُحص الاتساق الداخلي للمقياس المكوَّن من {k} فقرة على استجابات {n} مشاركاً، وقُدِّر الثبات بـ{_ar_measures(measures)}. "
          "وقد أُرفق بمعامل ألفا خطؤه المعياري وفترة الثقة بطريقة فيلدت، وجدول «ألفا في حالة حذف الفقرة» لتحديد أي فقرة "
          "يرفع حذفها قيمة المعامل. واستُخدم معامل ارتباط الفقرة بالدرجة الكلية المصحَّح (ارتباط الفقرة بمجموع الفقرات "
          "الباقية) معياراً للإبقاء على الفقرة، وحدُّه الأدنى المتعارف عليه 0.30. "
          + (f"وقُدِّر الثبات لكل بُعد من أبعاد المقياس الـ{dims} على حدة، لأن معامل ألفا يفترض وجود عامل كامن واحد "
             "ويكون حدًّا أدنى للثبات إذا لم يتحقق هذا الافتراض. " if dims > 1 else "")
          + "وأُضيف معامل أوميجا لماكدونالد إلى جانب ألفا لأنه لا يشترط تساوي ارتباطات الفقرات بالعامل المشترك، "
            "واشتُقَّ الخطأ المعياري للقياس من تقدير الثبات للتعبير عن دقة الدرجة الفردية بوحدات المقياس نفسه. "
            "وعُدَّت القيم التي تبلغ 0.70 أو أكثر مقبولة لأغراض البحث، و0.80 أو أكثر جيدة، وفقاً لنانلي وبرنشتاين (1994).")
    refs = [REFS[x] for x in ("cronbach", "guttman", "feldt", "mcdonald", "dunn", "nunnally", "psych")]
    return (ar if lang == "ar" else en), refs


def _ar_measures(ms):
    lab = {"Cronbach's alpha": "معامل ألفا كرونباخ", "McDonald's omega": "معامل أوميجا ماكدونالد",
           "split-half": "التجزئة النصفية", "Guttman lambda": "معاملات لامبدا لجتمان",
           "KR-20": "معامل كيودر-ريتشاردسون 20", "KR-21": "معامل كيودر-ريتشاردسون 21",
           "test-retest": "إعادة تطبيق الاختبار", "ICC": "معامل الارتباط داخل الفئة"}
    return "، و".join(lab.get(m, m) for m in ms) if ms else "معامل ألفا كرونباخ"


def _agreement(lang, raters=0, subjects=0, categories=0, measure="kappa", ordered=False, **kw):
    en = (f"Agreement among the {raters} raters who classified the {subjects} cases into {categories} categories was "
          f"assessed by {'Cohen\'s kappa' if raters == 2 else 'Fleiss\' kappa'}, which corrects the observed "
          "proportion of agreement for the agreement expected by chance. "
          + ("Because the categories are ordered, weighted kappa was also computed, with linear and with quadratic "
             "weights, so that disagreements between adjacent categories count less than disagreements between "
             "distant ones. " if ordered else "")
          + "Krippendorff's alpha was reported as well, since it accommodates any number of raters, missing "
            "judgements and any level of measurement, and Kendall's coefficient of concordance was used to express "
            "the consistency of the raters' rank orderings. The benchmarks of Landis and Koch (1977) were used to "
            "describe the strength of agreement, and the simple percentage of agreement was reported for "
            "transparency although it is not corrected for chance.")
    ar = (f"قُدِّر مدى الاتفاق بين المحكّمين الـ{raters} الذين صنّفوا {subjects} حالة إلى {categories} فئة بمعامل "
          f"{'كابا لكوهين' if raters == 2 else 'كابا لفليس'}، وهو يصحِّح نسبة الاتفاق الملاحظة بمقدار الاتفاق المتوقع "
          "حدوثه بالمصادفة. "
          + ("ولأن الفئات مرتَّبة حُسب كذلك معامل كابا الموزون بأوزان خطية وأخرى تربيعية، حتى يكون وزن الاختلاف بين "
             "فئتين متجاورتين أقل من وزن الاختلاف بين فئتين متباعدتين. " if ordered else "")
          + "وأُضيف معامل ألفا لكريبندورف لأنه يستوعب أي عدد من المحكّمين والتقديرات الناقصة وأي مستوى للقياس، "
            "واستُخدم معامل كندال للتوافق للتعبير عن اتساق ترتيب المحكّمين. واعتُمدت محكّات لانديس وكوخ (1977) في "
            "وصف قوة الاتفاق، وأُثبتت النسبة المئوية البسيطة للاتفاق للشفافية مع أنها غير مصحَّحة للمصادفة.")
    keys = ["cohen", "fleiss", "landis", "kripp", "kendall", "irr"] + (["cohenw"] if ordered else [])
    return (ar if lang == "ar" else en), [REFS[x] for x in keys]


def _content(lang, judges=0, items=0, scale_max=4, **kw):
    en = (f"The content validity of the {items} items was judged by a panel of {judges} subject-matter experts, each "
          f"rating every item on a {scale_max}-point relevance scale. Lawshe's content validity ratio was computed "
          "for each item and compared with the critical value for a panel of this size, taken from the exact "
          "binomial probabilities of Ayre and Scally (2014) for a one-tailed test at the 5% level. The item-level "
          "content validity index (the proportion of experts rating an item in the two highest categories) was "
          "computed together with the scale-level index in both its averaging and its universal-agreement form, and "
          "the modified kappa was reported to adjust the index for chance agreement (Polit, Beck & Owen, 2007). "
          "Aiken's V was computed as a third coefficient, with its score confidence interval, because it uses the "
          "full range of the rating scale rather than a dichotomy. Items falling below the critical content validity "
          "ratio were revised or deleted, and the experts' written comments were used in the revision.")
    ar = (f"حُكم على صدق محتوى الفقرات الـ{items} بواسطة لجنة من {judges} محكّماً من المتخصصين، قدَّر كل منهم كل فقرة "
          f"على مقياس صلة متدرّج من {scale_max} درجات. وحُسبت نسبة صدق المحتوى لـلوشي لكل فقرة وقُورنت بالقيمة الحرجة "
          "للجنة بهذا الحجم، المأخوذة من الاحتمالات الحدّية الدقيقة لآير وسكالي (2014) لاختبار أحادي الطرف عند مستوى "
          "دلالة 5%. وحُسب مؤشر صدق المحتوى على مستوى الفقرة (نسبة المحكّمين الذين قدَّروا الفقرة في أعلى فئتين) مع "
          "المؤشر على مستوى المقياس بصورتيه: المتوسط والاتفاق التام، وأُثبت معامل كابا المعدَّل لتصحيح المؤشر من "
          "الاتفاق العشوائي (بوليت وبيك وأوين، 2007). وحُسب معامل V لأيكن معاملاً ثالثاً مع فترة الثقة الخاصة به، "
          "لأنه يستفيد من مدى مقياس التقدير كاملاً لا من تحويله إلى ثنائي. وقد عُدِّلت الفقرات التي انخفضت نسبة صدق "
          "محتواها عن القيمة الحرجة أو حُذفت، واستُعين بملاحظات المحكّمين المكتوبة في التعديل.")
    return (ar if lang == "ar" else en), [REFS[x] for x in ("lawshe", "ayre", "lynn", "polit", "polit07", "aiken", "penfield")]


def _validity(lang, kinds=(), n=0, criterion="", dims=0, **kw):
    bits_en, bits_ar = [], []
    if "internal" in kinds:
        bits_en.append("Internal-consistency validity was examined from the correlation of every item with the total "
                       "score of its own dimension and with the total score of the scale, each corrected for the "
                       "contribution of the item itself, and from the correlations of the dimension scores with one "
                       "another and with the total.")
        bits_ar.append("فُحص صدق الاتساق الداخلي من ارتباط كل فقرة بالدرجة الكلية لبُعدها وبالدرجة الكلية للمقياس، "
                       "مصحَّحاً من أثر الفقرة نفسها، ومن ارتباطات درجات الأبعاد بعضها ببعض وبالدرجة الكلية.")
    if "extreme" in kinds:
        bits_en.append("Discrimination was tested by the extreme-groups method: the respondents were ranked by total "
                       "score, the upper and lower 27% were contrasted on every item by an independent-samples t "
                       "test, and Cohen's d was computed as the effect size. The 27% split maximises the power of "
                       "the comparison for a normally distributed criterion (Kelley, 1939).")
        bits_ar.append("اختُبرت القدرة التمييزية بطريقة المقارنة الطرفية: رُتِّب المشاركون حسب الدرجة الكلية، "
                       "وقُورنت الإرباعية العليا بالدنيا (27% من كل طرف) في كل فقرة باختبار «ت» لمجموعتين مستقلتين، "
                       "وحُسب معامل d لكوهين مقياساً لحجم الأثر. ونسبة 27% تعطي أقصى قدرة للمقارنة عندما يكون "
                       "المحك موزَّعاً اعتدالياً (كيلي، 1939).")
    if "criterion" in kinds:
        bits_en.append(f"Criterion-related validity was established against {criterion or 'an external criterion'} by "
                       "the Pearson correlation of the scale score with the criterion, reported with its confidence "
                       "interval and with the coefficient corrected for attenuation due to the unreliability of both "
                       "measures.")
        bits_ar.append(f"وتحقَّق الصدق المرتبط بالمحك في مقابل {criterion or 'محك خارجي'} بحساب معامل ارتباط بيرسون "
                       "بين درجة المقياس والمحك، مع فترة الثقة، ومع المعامل المصحَّح من أثر التخفيف الناشئ عن عدم "
                       "ثبات المقياسين.")
    if "convergent" in kinds:
        bits_en.append(f"Convergent and discriminant validity of the {dims} dimensions were examined through the "
                       "average variance extracted and the composite reliability of each dimension, the "
                       "Fornell-Larcker criterion (the square root of the average variance extracted of a dimension "
                       "exceeding its correlation with every other dimension) and the heterotrait-monotrait ratio of "
                       "correlations, for which 0.85 was taken as the upper limit.")
        bits_ar.append(f"وفُحص الصدق التقاربي والتمييزي للأبعاد الـ{dims} من خلال متوسط التباين المستخلَص والثبات "
                       "المركَّب لكل بُعد، ومحك فورنل ولاركر (أن يتجاوز الجذر التربيعي لمتوسط التباين المستخلَص للبُعد "
                       "ارتباطَه بكل بُعد آخر)، ونسبة الارتباطات بين السمات المختلفة إلى الارتباطات داخل السمة "
                       "(HTMT) التي اتُّخذ 0.85 حدًّا أعلى لها.")
    en = f"Validity was examined on the responses of {n} participants. " + " ".join(bits_en)
    ar = f"فُحص الصدق على استجابات {n} مشاركاً. " + " ".join(bits_ar)
    keys = ["nunnally", "crocker", "apa"] + (["kelley"] if "extreme" in kinds else []) + \
           (["campbell", "fornell", "henseler", "hair"] if "convergent" in kinds else []) + \
           (["spearman"] if "criterion" in kinds else [])
    return (ar if lang == "ar" else en), [REFS[x] for x in dict.fromkeys(keys)]


def _items(lang, k=0, n=0, binary=True, options=None, pct=0.27, **kw):
    en = (f"The {k} items were analysed on the responses of {n} examinees. "
          + ("The difficulty of each item was taken as the proportion of examinees answering it correctly, and its "
             "discrimination as the difference between that proportion in the upper and in the lower "
             f"{pct:.0%} of the distribution of total scores, together with the point-biserial and biserial "
             "correlations between the item and the total score of the remaining items. "
             if binary else
             "The difficulty of each item was taken as its mean divided by the maximum attainable score, and its "
             f"discrimination as the difference between the mean of the upper and the lower {pct:.0%} of the "
             "distribution of total scores, together with the correlation between the item and the total score of "
             "the remaining items. ")
          + (f"The {options} options of every item were examined separately to identify distractors that no examinee "
             "chose and distractors that attracted the stronger examinees. " if options else "")
          + "Items with a discrimination index of 0.30 or above and a difficulty between 0.20 and 0.90 were "
            "retained, those with an index between 0.20 and 0.30 were revised, and those with a lower or a negative "
            "index were deleted, following Ebel and Frisbie (1991).")
    ar = (f"حُلِّلت الفقرات الـ{k} على استجابات {n} ممتحَناً. "
          + ("واتُّخذ معامل صعوبة الفقرة نسبةَ من أجابوا عنها إجابة صحيحة، ومعامل تمييزها فرقَ هذه النسبة بين "
             f"الإرباعية العليا والدنيا ({pct:.0%} من كل طرف) من توزيع الدرجات الكلية، مع معاملي الارتباط "
             "النقطي الثنائي والثنائي بين الفقرة والدرجة الكلية للفقرات الباقية. "
             if binary else
             "واتُّخذ معامل صعوبة الفقرة متوسطَها مقسوماً على الدرجة العظمى الممكنة، ومعامل تمييزها فرقَ المتوسط بين "
             f"الإرباعية العليا والدنيا ({pct:.0%} من كل طرف) من توزيع الدرجات الكلية، مع معامل الارتباط بين "
             "الفقرة والدرجة الكلية للفقرات الباقية. ")
          + (f"وفُحصت بدائل كل فقرة الـ{options} فحصاً منفرداً للكشف عن البدائل المشتِّتة التي لم يخترها أحد وتلك التي "
             "جذبت الممتحَنين الأقوى. " if options else "")
          + "وأُبقيت الفقرات التي بلغ معامل تمييزها 0.30 أو أكثر وتراوح معامل صعوبتها بين 0.20 و0.90، وعُدِّلت التي "
            "تراوح معامل تمييزها بين 0.20 و0.30، وحُذفت التي انخفض معاملها عن ذلك أو كان سالباً، وفقاً لإيبل "
            "وفريزبي (1991).")
    return (ar if lang == "ar" else en), [REFS[x] for x in ("crocker", "ebel", "lordnovick", "kelley")]


def _irt(lang, model="2PL", k=0, n=0, n_quad=41, **kw):
    name = {"1PL": "one-parameter logistic (Rasch)", "2PL": "two-parameter logistic", "3PL": "three-parameter logistic"}[model]
    name_ar = {"1PL": "اللوجستي أحادي المَعلَم (أنموذج راش)", "2PL": "اللوجستي ثنائي المَعلَم",
               "3PL": "اللوجستي ثلاثي المَعلَم"}[model]
    en = (f"The {k} items were calibrated with the {name} model of item response theory on the responses of {n} "
          f"examinees. The item parameters were estimated by marginal maximum likelihood with an EM algorithm "
          f"(Bock & Aitkin, 1981), the latent ability being integrated out over {n_quad} Gauss-Hermite quadrature "
          "points against a standard normal distribution. "
          + ("The model constrains the discrimination parameter to be the same for every item, so that the raw score "
             "is a sufficient statistic for ability. " if model == "1PL" else
             "The discrimination parameter was free to vary across items. " if model == "2PL" else
             "A lower asymptote was estimated for every item to represent the probability of a correct answer by "
             "guessing. ")
          + "Ability was estimated by the expected a posteriori method, with its posterior standard deviation as the "
            "standard error, and the item and test information functions were computed to show where on the ability "
            "scale the test measures most precisely. The fit of every item to the model was assessed by the infit "
            "and outfit mean-square statistics, values between 0.7 and 1.3 being taken as acceptable (Wright & "
            "Masters, 1982).")
    ar = (f"عُيِّرت الفقرات الـ{k} بأنموذج {name_ar} من نظرية الاستجابة للفقرة على استجابات {n} ممتحَناً. وقُدِّرت "
          f"معالم الفقرات بطريقة الإمكان الأعظم الهامشي بخوارزمية التوقع والتعظيم (بوك وأيتكن، 1981)، مع تكامل السمة "
          f"الكامنة على {n_quad} عقدة تكامل من نوع جاوس-هيرميت في مقابل توزيع اعتدالي معياري. "
          + ("ويقيّد الأنموذج معلَم التمييز ليكون واحداً في كل الفقرات، فتصبح الدرجة الخام إحصاءة كافية لتقدير القدرة. "
             if model == "1PL" else
             "وتُرك معلَم التمييز حرًّا ليختلف من فقرة إلى أخرى. " if model == "2PL" else
             "وقُدِّر حدٌّ أدنى لكل فقرة يمثّل احتمال الإجابة الصحيحة بالتخمين. ")
          + "وقُدِّرت القدرة بطريقة التوقع البعدي، واتُّخذ الانحراف المعياري البعدي خطأً معيارياً لها، وحُسبت دالّتا "
            "معلومات الفقرة والاختبار لبيان المواضع التي يقيس فيها الاختبار قياساً أدقّ على متّصل القدرة. وقُدِّرت "
            "مطابقة كل فقرة للأنموذج بإحصاءتي متوسط المربعات الداخلي والخارجي، وعُدَّت القيم بين 0.7 و1.3 مقبولة "
            "(رايت وماسترز، 1982).")
    keys = ["rasch" if model == "1PL" else "birnbaum", "bock", "embretson", "hambleton", "wright", "ltm"]
    return (ar if lang == "ar" else en), [REFS[x] for x in dict.fromkeys(keys)]


def _norms(lang, n=0, scales=(), **kw):
    en = (f"Norms were derived from the {n} cases of the standardisation sample. Raw scores were converted to "
          "standard scores (z), to T scores with a mean of 50 and a standard deviation of 10, to percentile ranks "
          "computed with the usual correction for the interval occupied by the score itself, and to stanines. The "
          "percentile ranks were also transformed back to a normalised standard score, so that the derived scale is "
          "normal in shape even when the raw distribution is not, and cut scores were set at the points dividing "
          "the distribution into performance levels. A conversion table for every attainable raw score accompanies "
          "the analysis, as the Standards for Educational and Psychological Testing require of any test that "
          "reports normative scores.")
    ar = (f"اشتُقَّت المعايير من {n} حالة في عيّنة التقنين. وحُوِّلت الدرجات الخام إلى درجات معيارية زائية، وإلى درجات "
          "تائية متوسطها 50 وانحرافها المعياري 10، وإلى رتب مئينية حُسبت بالتصحيح المعتاد للمدى الذي تشغله الدرجة "
          "نفسها، وإلى درجات تساعية. وحُوِّلت الرتب المئينية كذلك إلى درجات معيارية مُعدَّلة اعتدالياً، حتى يكون "
          "المقياس المشتق اعتدالي الشكل وإن لم يكن التوزيع الخام كذلك، وحُدِّدت درجات القطع عند النقاط التي تقسّم "
          "التوزيع إلى مستويات أداء. ويُرفَق بالتحليل جدول تحويل لكل درجة خام ممكنة، وفقاً لما تقتضيه «معايير "
          "الاختبارات التربوية والنفسية» من كل اختبار يُعلن درجات معيارية.")
    return (ar if lang == "ar" else en), [REFS[x] for x in ("angoff", "crocker", "apa")]


# --------------------------------------------------------------------------------------------- interpretation
def interpret_reliability(a, omega_t=None, lang="en", target=0.70) -> str:
    raw = float(a.total["raw_alpha"].iloc[0])
    lo, hi = a.ci
    worst = a.items.loc[a.items["r.drop"].idxmin()]
    best_drop = a.drop.loc[a.drop["raw_alpha"].idxmax()]
    gain = float(best_drop["raw_alpha"]) - raw
    lab_en = ("excellent" if raw >= 0.90 else "good" if raw >= 0.80 else "acceptable" if raw >= 0.70
              else "questionable" if raw >= 0.60 else "poor")
    lab_ar = {"excellent": "ممتاز", "good": "جيد", "acceptable": "مقبول", "questionable": "مشكوك فيه", "poor": "ضعيف"}[lab_en]
    if lang == "ar":
        s = (f"بلغ معامل ألفا كرونباخ {raw:.3f} لـ{a.k} فقرة و{a.n} مستجيباً، وفترة الثقة 95% له "
             f"[{lo:.3f}، {hi:.3f}]، وهو مستوى {lab_ar} من الاتساق الداخلي")
        s += (f" يتجاوز الحد المتعارف عليه ({target:.2f}). " if raw >= target
              else f" لا يبلغ الحد المتعارف عليه ({target:.2f})، ويحتاج المقياس إلى مراجعة فقراته أو زيادة عددها. ")
        if omega_t is not None:
            s += f"وبلغ معامل أوميجا {omega_t:.3f}، "
            s += ("وهو قريب من ألفا، ما يدعم افتراض تساوي ارتباطات الفقرات بالعامل المشترك. "
                  if abs(omega_t - raw) < 0.05 else
                  "وتباعده عن ألفا يشير إلى أن ارتباطات الفقرات بالعامل المشترك غير متساوية، فأوميجا هو التقدير الأدق هنا. ")
        s += (f"وأدنى ارتباط مصحَّح بالدرجة الكلية كان للفقرة «{worst['Item']}» ({worst['r.drop']:.3f})")
        s += (" وهو أقل من 0.30، فتستحق هذه الفقرة المراجعة. " if worst["r.drop"] < 0.30
              else " وهو فوق 0.30، فلا توجد فقرة ضعيفة الارتباط بالمقياس. ")
        if gain > 0.01:
            s += (f"ويرفع حذف الفقرة «{best_drop['Item']}» المعامل إلى {float(best_drop['raw_alpha']):.3f} "
                  f"(بزيادة {gain:.3f})، ويبقى القرار النهائي في حذفها مشروطاً بأهميتها في تمثيل المحتوى.")
        else:
            s += "ولا يرفع حذف أي فقرة المعامل زيادةً ذات شأن، فبنية المقياس متماسكة."
        return s
    s = (f"Coefficient alpha is {raw:.3f} for {a.k} items and {a.n} respondents, with a 95% confidence interval of "
         f"[{lo:.3f}, {hi:.3f}] — {lab_en} internal consistency")
    s += (f", above the conventional minimum of {target:.2f}. " if raw >= target
          else f", below the conventional minimum of {target:.2f}; the scale needs its items revised or lengthened. ")
    if omega_t is not None:
        s += f"Omega is {omega_t:.3f}, "
        s += ("close to alpha, which supports the assumption that the items relate equally to the common factor. "
              if abs(omega_t - raw) < 0.05 else
              "far enough from alpha to show that the items do not relate equally to the common factor, so omega is "
              "the better estimate here. ")
    s += f"The lowest corrected item-total correlation belongs to {worst['Item']} ({worst['r.drop']:.3f})"
    s += (", under 0.30, so that item deserves review. " if worst["r.drop"] < 0.30
          else ", above 0.30, so no item is weakly related to the scale. ")
    if gain > 0.01:
        s += (f"Deleting {best_drop['Item']} would raise the coefficient to {float(best_drop['raw_alpha']):.3f} "
              f"(a gain of {gain:.3f}); whether to delete it also depends on how far it is needed to cover the content.")
    else:
        s += "No deletion would raise the coefficient appreciably, so the scale holds together as it stands."
    return s


def interpret_agreement(res, kind="fleiss", lang="en") -> str:
    k = float(res["kappa"]) if "kappa" in res else float(res.get("alpha", np.nan))
    lab = res.get("interpretation", "")
    lab_ar = {"poor": "ضعيف جداً", "slight": "ضعيف", "fair": "مقبول", "moderate": "متوسط",
              "substantial": "كبير", "almost perfect": "شبه تام", "acceptable": "مقبول",
              "tentative": "مبدئي", "unacceptable": "غير مقبول"}.get(lab, lab)
    p = res.get("p", np.nan)
    if lang == "ar":
        s = f"بلغ معامل الاتفاق {k:.3f}، وهو مستوى {lab_ar} من الاتفاق بعد تصحيح أثر المصادفة"
        if np.isfinite(p):
            s += (f"، وهو دالٌّ إحصائياً (p = {p:.4f})" if p < 0.05 else f"، وهو غير دالٍّ إحصائياً (p = {p:.4f})")
        s += ". "
        if "observed agreement" in res:
            s += (f"وكانت نسبة الاتفاق الملاحظة {float(res['observed agreement']):.3f} والمتوقعة بالمصادفة "
                  f"{float(res['expected agreement']):.3f}. ")
        s += ("والاتفاق عند هذا المستوى يكفي للاعتماد على تقديرات المحكّمين. " if k >= 0.60 else
              "ويستحسن عند هذا المستوى تدريب المحكّمين وتوضيح تعريفات الفئات قبل التطبيق النهائي. ")
        return s
    s = f"Agreement is {k:.3f} — {lab} agreement once chance is taken out"
    if np.isfinite(p):
        s += f", {'statistically significant' if p < 0.05 else 'not statistically significant'} (p = {p:.4f})"
    s += ". "
    if "observed agreement" in res:
        s += (f"Observed agreement was {float(res['observed agreement']):.3f} against "
              f"{float(res['expected agreement']):.3f} expected by chance. ")
    s += ("Agreement at this level is adequate for relying on the raters' judgements. " if k >= 0.60 else
          "At this level the raters should be trained and the category definitions sharpened before the final "
          "administration. ")
    return s


def interpret_content(out, lang="en") -> str:
    items, scale = out["items"], out["scale"]
    drop = items.loc[~items["keep (CVR)"], "Item"].tolist()
    if lang == "ar":
        s = (f"حكم {int(scale['judges'])} محكّماً على {int(scale['items'])} فقرة. وبلغت القيمة الحرجة لنسبة صدق "
             f"المحتوى {scale['critical CVR']:.3f} للجنة بهذا الحجم (اختبار حدّي دقيق أحادي الطرف، α = 0.05)، "
             f"ومتوسط مؤشر صدق المحتوى على مستوى المقياس (S-CVI/Ave) {scale['CVI (S-CVI/Ave)']:.3f}، "
             f"ونسبة الفقرات التي اتفق عليها المحكّمون جميعاً {scale['S-CVI/UA']:.3f}، ومتوسط معامل V لأيكن "
             f"{scale['Aiken V (mean)']:.3f}. ")
        s += (f"واجتازت {int(scale['items retained'])} فقرة من {int(scale['items'])} القيمة الحرجة" +
              (f"، ولم تجتزها الفقرات: {'، '.join(map(str, drop))}، فتحتاج إلى تعديل أو حذف." if drop else
               "، فجميع الفقرات مقبولة من حيث صدق المحتوى."))
        if scale["CVI (S-CVI/Ave)"] >= 0.90:
            s += " ومتوسط مؤشر صدق المحتوى عند هذا المستوى (0.90 أو أكثر) يُعدّ ممتازاً وفقاً لـبوليت وبيك (2006)."
        elif scale["CVI (S-CVI/Ave)"] >= 0.80:
            s += " ومتوسط مؤشر صدق المحتوى عند هذا المستوى (0.80 أو أكثر) يُعدّ مقبولاً."
        return s
    s = (f"{int(scale['judges'])} experts judged {int(scale['items'])} items. The critical content validity ratio "
         f"for a panel of this size is {scale['critical CVR']:.3f} (exact binomial, one-tailed, α = 0.05); the "
         f"scale-level index averages {scale['CVI (S-CVI/Ave)']:.3f}, {scale['S-CVI/UA']:.3f} of the items had "
         f"universal agreement, and Aiken's V averages {scale['Aiken V (mean)']:.3f}. ")
    s += (f"{int(scale['items retained'])} of {int(scale['items'])} items clear the critical value" +
          (f"; {', '.join(map(str, drop))} do not and need revision or deletion." if drop else
           ", so every item is acceptable on content grounds."))
    if scale["CVI (S-CVI/Ave)"] >= 0.90:
        s += " An average index of 0.90 or above is excellent by the standard of Polit and Beck (2006)."
    elif scale["CVI (S-CVI/Ave)"] >= 0.80:
        s += " An average index of 0.80 or above is acceptable."
    return s


def interpret_items(out, lang="en") -> str:
    n_keep = int((out["decision"] == "keep").sum())
    n_rev = int((out["decision"] == "revise").sum())
    n_drop = int(out["decision"].str.startswith("drop").sum())
    easy = out.loc[out["difficulty"].idxmax()]
    hard = out.loc[out["difficulty"].idxmin()]
    best = out.loc[out["discrimination (D)"].idxmax()]
    neg = out.loc[out["discrimination (D)"] < 0, "Item"].tolist()
    if lang == "ar":
        s = (f"حُلِّلت {len(out)} فقرة على {out.attrs['n']} حالة، وحجم كل مجموعة طرفية {out.attrs['group size']}. "
             f"وتراوح معامل الصعوبة بين {hard['difficulty']:.3f} للفقرة «{hard['Item']}» (الأصعب) "
             f"و{easy['difficulty']:.3f} للفقرة «{easy['Item']}» (الأسهل)، ومتوسطه {out['difficulty'].mean():.3f}. "
             f"وأعلى معامل تمييز كان للفقرة «{best['Item']}» ({best['discrimination (D)']:.3f}). ")
        s += f"وبحسب محكّات إيبل وفريزبي: {n_keep} فقرة مقبولة، و{n_rev} تحتاج تعديلاً، و{n_drop} تستحق الحذف. "
        if neg:
            s += (f"ومعامل التمييز سالب في الفقرات: {'، '.join(map(str, neg))}، وهو ما يعني أن الضعفاء أجابوا عنها "
                  "أفضل من الأقوياء، فيلزم مراجعة مفتاح التصحيح أو صياغة الفقرة. ")
        return s
    s = (f"{len(out)} items were analysed on {out.attrs['n']} cases, with {out.attrs['group size']} in each extreme "
         f"group. Difficulty runs from {hard['difficulty']:.3f} for {hard['Item']} (the hardest) to "
         f"{easy['difficulty']:.3f} for {easy['Item']} (the easiest), averaging {out['difficulty'].mean():.3f}. "
         f"{best['Item']} discriminates best ({best['discrimination (D)']:.3f}). ")
    s += f"By the Ebel-Frisbie cut-offs, {n_keep} items are acceptable, {n_rev} need revision and {n_drop} should go. "
    if neg:
        s += (f"Discrimination is negative for {', '.join(map(str, neg))}: the weaker group did better than the "
              "stronger one, so the key or the wording needs checking. ")
    return s


def interpret_irt(f, lang="en") -> str:
    items = f["items"]
    b = items["b (difficulty)"]
    a = items["a (discrimination)"]
    mis = items.loc[(items["infit MSQ"] > 1.3) | (items["infit MSQ"] < 0.7), "Item"].tolist()
    if lang == "ar":
        s = (f"عُيِّرت {f['k']} فقرة بأنموذج {f['model']} على {f['n']} حالة، وتقارب التقدير بعد {f['iterations']} "
             f"دورة (لوغاريتم الإمكان = {f['logLik']:.2f}، AIC = {f['AIC']:.1f}، BIC = {f['BIC']:.1f}). "
             f"وتراوح معلَم الصعوبة بين {b.min():.2f} و{b.max():.2f} (المتوسط {b.mean():.2f})، "
             f"ومعلَم التمييز بين {a.min():.2f} و{a.max():.2f}. ")
        s += (f"ومؤشر فصل الأفراد {f['separation']:.2f}، " +
              ("وهو يكفي للتمييز بين مستويات القدرة. " if f["separation"] >= 2 else
               "وهو منخفض، فالاختبار يفرّق بين عدد محدود من مستويات القدرة ويحتاج فقرات أكثر أو أدقّ. "))
        s += (f"ولا تطابق الأنموذجَ الفقرات: {'، '.join(map(str, mis))} (متوسط مربعات داخلي خارج المدى 0.7–1.3). "
              if mis else "وجميع الفقرات تطابق الأنموذج (متوسط المربعات الداخلي بين 0.7 و1.3). ")
        return s
    s = (f"{f['k']} items were calibrated with the {f['model']} model on {f['n']} cases; estimation converged in "
         f"{f['iterations']} cycles (log-likelihood {f['logLik']:.2f}, AIC {f['AIC']:.1f}, BIC {f['BIC']:.1f}). "
         f"Difficulty runs from {b.min():.2f} to {b.max():.2f} (mean {b.mean():.2f}) and discrimination from "
         f"{a.min():.2f} to {a.max():.2f}. ")
    s += (f"Person separation is {f['separation']:.2f}, " +
          ("enough to distinguish levels of ability. " if f["separation"] >= 2 else
           "low, so the test separates only a few levels of ability and needs more or sharper items. "))
    s += (f"{', '.join(map(str, mis))} do not fit the model (infit outside 0.7–1.3). " if mis else
          "Every item fits the model (infit between 0.7 and 1.3). ")
    return s


def interpret_validity(out, lang="en") -> str:
    if lang == "ar":
        s = (f"بلغ معامل الارتباط بالمحك {out['r']:.3f} (ن = {out['n']}، p = {out['p']:.4f})، وفترة الثقة 95% "
             f"[{out['CI'][0]:.3f}، {out['CI'][1]:.3f}]، ويفسّر {100 * out['R²']:.1f}% من تباين المحك. ")
        if "corrected for attenuation" in out:
            s += f"ويبلغ المعامل بعد تصحيح أثر التخفيف {out['corrected for attenuation']:.3f}. "
        s += ("والارتباط دالٌّ وبقوة كافية لاعتماد المقياس مؤشراً على المحك. " if out["p"] < 0.05 and abs(out["r"]) >= 0.30
              else "والارتباط غير كافٍ لاعتماد المقياس مؤشراً على هذا المحك وحده. ")
        return s
    s = (f"The correlation with the criterion is {out['r']:.3f} (n = {out['n']}, p = {out['p']:.4f}), 95% CI "
         f"[{out['CI'][0]:.3f}, {out['CI'][1]:.3f}], accounting for {100 * out['R²']:.1f}% of the criterion's "
         "variance. ")
    if "corrected for attenuation" in out:
        s += f"Corrected for attenuation the coefficient is {out['corrected for attenuation']:.3f}. "
    s += ("The correlation is significant and large enough to use the scale as an indicator of the criterion. "
          if out["p"] < 0.05 and abs(out["r"]) >= 0.30 else
          "The correlation is not strong enough to use the scale as an indicator of this criterion on its own. ")
    return s


# --------------------------------------------------------------------------------------------- code
def code(kind: str, **kw) -> dict:
    fn = kw.get("file", "your_data.csv")
    items = kw.get("items", ["Q1", "Q2", "Q3"])
    il = ", ".join(f"'{c}'" for c in items)
    rl = ", ".join(f'"{c}"' for c in items)
    if kind == "reliability":
        r = ["library(psych)", f"d <- read.csv('{fn}')", f"x <- d[, c({rl})]",
             "alpha(x)                 # alpha, alpha if deleted, item statistics",
             "alpha.ci(alpha(x)$total$raw_alpha, n.obs = nrow(x), n.var = ncol(x))",
             "splitHalf(x)             # Guttman lambdas and the split halves",
             "omega(x, nfactors = 1)   # McDonald's omega", "ICC(x)                   # if the columns are raters"]
        py = ["import pandas as pd", "from analytics import psychometrics as ps", f"d = pd.read_csv('{fn}')",
              f"a = ps.cronbach(d, [{il}])", "print(a.total); print(a.drop); print(a.items)",
              "print('95% CI', a.ci)", f"print(ps.omega(d, [{il}]))", f"print(ps.guttman(d, [{il}]))"]
        stt = [f'import delimited "{fn}", clear', f"alpha {' '.join(items)}, item std asis",
               "* omega is not built in; use -alphawgt- or the SEM builder:",
               f"sem (F -> {' '.join(items)}), standardized", "estat eqgof"]
    elif kind == "agreement":
        r = ["library(irr)", f"d <- read.csv('{fn}')", f"x <- d[, c({rl})]",
             "agree(x); agree(x, tolerance = 1)", "kappa2(x[, 1:2]); kappa2(x[, 1:2], weight = 'squared')",
             "kappam.fleiss(x, detail = TRUE)", "kripp.alpha(t(as.matrix(x)), method = 'ordinal')",
             "kendall(x, correct = TRUE)", "icc(x, model = 'twoway', type = 'agreement', unit = 'single')"]
        py = ["import pandas as pd", "from analytics import psychometrics as ps", f"d = pd.read_csv('{fn}')",
              f"x = d[[{il}]]", "print(ps.percent_agreement(x))", "print(ps.fleiss_kappa(x))",
              "print(ps.krippendorff_alpha(x, level='ordinal'))", "print(ps.kendall_w(x))",
              "print(ps.icc_table(x))"]
        stt = [f'import delimited "{fn}", clear', "kap " + " ".join(items[:2]),
               "kap " + " ".join(items[:2]) + ", wgt(w2)", "* several raters:", "kappa " + " ".join(items),
               "icc value id rater   /* after reshaping to long */"]
    elif kind == "content":
        r = ["# judges in the columns, items in the rows", f"j <- read.csv('{fn}', row.names = 1)",
             "n <- ncol(j); ne <- rowSums(j >= 3)", "cvr <- (ne - n/2)/(n/2)",
             "crit <- min((0:n)[sapply(0:n, function(x) 1 - pbinom(x - 1, n, 0.5)) <= 0.05])",
             "data.frame(cvr, icvi = ne/n, keep = cvr >= (crit - n/2)/(n/2))",
             "library(irr); kappam.fleiss(j); kripp.alpha(t(as.matrix(j)), 'ordinal')"]
        py = ["import pandas as pd", "from analytics import psychometrics as ps",
              f"j = pd.read_csv('{fn}', index_col=0)        # rows = items, columns = judges",
              "out = ps.content_validity(j, scale_max=4, relevance_min=3)",
              "print(out['items']); print(out['scale'])", "print('critical CVR', ps.cvr_critical(j.shape[1]))"]
        stt = [f'import delimited "{fn}", clear', "* Stata has no CVR command; compute it directly:",
               "egen ne = anycount(" + " ".join(items) + "), values(3 4)",
               f"gen cvr = (ne - {len(items)}/2)/({len(items)}/2)", "list cvr"]
    elif kind == "items":
        r = ["library(psych)", f"d <- read.csv('{fn}')", f"x <- d[, c({rl})]",
             "tot <- rowSums(x); g <- round(0.27 * nrow(x))",
             "o <- order(tot); lo <- o[1:g]; hi <- o[(nrow(x)-g+1):nrow(x)]",
             "data.frame(p = colMeans(x), D = colMeans(x[hi,]) - colMeans(x[lo,]),",
             "           rpb = sapply(seq_along(x), function(j) cor(x[,j], tot - x[,j])))",
             "alpha(x)$item.stats   # item-total statistics"]
        py = ["import pandas as pd", "from analytics import items as it", f"d = pd.read_csv('{fn}')",
              f"out = it.item_analysis(d, [{il}], pct=0.27, options=4)", "print(out)",
              "# multiple-choice options:", "# print(it.distractor_analysis(raw, {'Q1': 'A', 'Q2': 'C'}))"]
        stt = [f'import delimited "{fn}", clear', f"egen tot = rowtotal({' '.join(items)})",
               "xtile grp = tot, nq(4)", f"foreach v of varlist {' '.join(items)} {{",
               "    ttest `v', by(grp) /* after keeping the extreme quartiles */", "}"]
    elif kind == "irt":
        model = kw.get("model", "2PL")
        r = ["library(ltm)", f"d <- read.csv('{fn}')", f"x <- d[, c({rl})]",
             ("m <- rasch(x)" if model == "1PL" else "m <- ltm(x ~ z1)" if model == "2PL" else "m <- tpm(x)"),
             "coef(m, IRT = TRUE)        # difficulty and discrimination",
             "factor.scores(m)           # ability estimates", "plot(m, type = 'ICC'); plot(m, type = 'IIC')",
             "item.fit(m); person.fit(m)", "# or, with the mirt package:",
             f"library(mirt); m2 <- mirt(x, 1, itemtype = '{ '2PL' if model != '1PL' else 'Rasch' }')"]
        py = ["import pandas as pd", "from analytics import items as it", f"d = pd.read_csv('{fn}')",
              f"f = it.irt_fit(d, [{il}], model='{model}', n_quad=41)",
              "print(f['items'])            # a, b, fit statistics",
              "print(f['theta'].head())     # ability estimates (EAP)",
              "info = it.information_curve(f['items'])   # test information and the standard error",
              "curves = it.icc_curves(f['items'])        # item characteristic curves"]
        stt = [f'import delimited "{fn}", clear',
               ("irt 1pl " if model == "1PL" else "irt 2pl ") + " ".join(items),
               "estat report, sort(b)", "irtgraph icc, blocation", "irtgraph tif, se"]
    else:                                                        # norms
        r = [f"d <- read.csv('{fn}')", "tot <- rowSums(d[, sapply(d, is.numeric)])",
             "z <- scale(tot); T <- 50 + 10 * z",
             "pr <- 100 * (rank(tot, ties.method = 'average') - 0.5) / length(tot)",
             "stan <- pmin(pmax(round(5 + 2 * qnorm(pr/100)), 1), 9)",
             "data.frame(raw = tot, z, T, pr, stan)"]
        py = ["import pandas as pd", "from analytics import items as it", f"d = pd.read_csv('{fn}')",
              "tot = d.select_dtypes('number').sum(axis=1)", "print(it.norms(tot))",
              "print(it.norm_table(tot))", "print(it.cut_scores(tot, method='sd'))"]
        stt = [f'import delimited "{fn}", clear', f"egen tot = rowtotal({' '.join(items)})",
               "egen z = std(tot)", "gen T = 50 + 10*z", "cumul tot, gen(pr) equal", "replace pr = 100*pr"]
    return {"R": "\n".join(x for x in r if x), "Python": "\n".join(py), "Stata": "\n".join(stt)}
