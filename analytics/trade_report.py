# ==========================================
# Aetheris Research - v2.5 methodology, references and code for international trade
# ==========================================
"""Reporting for gravity, revealed advantage, concentration and the open economy."""
from __future__ import annotations

import numpy as np

REFS = {
    # ----------------------------------------------------------- gravity
    "sst": "Santos Silva, J. M. C. & Tenreyro, S. (2006). The log of gravity. Review of "
           "Economics and Statistics, 88(4), 641–658.",
    "sst2011": "Santos Silva, J. M. C. & Tenreyro, S. (2011). Further simulation evidence on "
               "the performance of the Poisson pseudo-maximum likelihood estimator. Economics "
               "Letters, 112(2), 220–222.",
    "anderson_wincoop": "Anderson, J. E. & van Wincoop, E. (2003). Gravity with gravitas: a "
                        "solution to the border puzzle. American Economic Review, 93(1), "
                        "170–192.",
    "baldwin_taglioni": "Baldwin, R. & Taglioni, D. (2006). Gravity for dummies and dummies "
                        "for gravity equations. NBER Working Paper 12516.",
    "head_mayer": "Head, K. & Mayer, T. (2014). Gravity equations: workhorse, toolkit, and "
                  "cookbook. In Handbook of International Economics, Vol. 4. Elsevier.",
    "yotov": "Yotov, Y. V., Piermartini, R., Monteiro, J.-A. & Larch, M. (2016). An Advanced "
             "Guide to Trade Policy Analysis: The Structural Gravity Model. UNCTAD & WTO.",
    "cgz": "Correia, S., Guimarães, P. & Zylkin, T. (2020). Fast Poisson estimation with "
           "high-dimensional fixed effects. Stata Journal, 20(1), 95–115.",
    "guimaraes_portugal": "Guimarães, P. & Portugal, P. (2010). A simple feasible procedure to "
                          "fit models with high-dimensional fixed effects. Stata Journal, "
                          "10(4), 628–649.",
    "disdier_head": "Disdier, A.-C. & Head, K. (2008). The puzzling persistence of the distance "
                    "effect on bilateral trade. Review of Economics and Statistics, 90(1), "
                    "37–48.",
    "tinbergen": "Tinbergen, J. (1962). Shaping the World Economy: Suggestions for an "
                 "International Economic Policy. Twentieth Century Fund.",
    "egger_staub": "Egger, P. H. & Staub, K. E. (2016). GLM estimation of trade gravity models "
                   "with fixed effects. Empirical Economics, 50(1), 137–175.",
    "weidner_zylkin": "Weidner, M. & Zylkin, T. (2021). Bias and consistency in three-way "
                      "gravity models. Journal of International Economics, 132, 103513.",
    # ----------------------------------------------------------- revealed advantage
    "balassa": "Balassa, B. (1965). Trade liberalisation and 'revealed' comparative advantage. "
               "Manchester School, 33(2), 99–123.",
    "laursen": "Laursen, K. (2015). Revealed comparative advantage and the alternatives as "
               "measures of international specialization. Eurasian Business Review, 5(1), "
               "99–115.",
    "lafay": "Lafay, G. (1992). The measurement of revealed comparative advantages. In M. G. "
             "Dagenais & P.-A. Muet (eds.), International Trade Modelling. Chapman & Hall.",
    "vollrath": "Vollrath, T. L. (1991). A theoretical evaluation of alternative trade "
                "intensity measures of revealed comparative advantage. Weltwirtschaftliches "
                "Archiv, 127(2), 265–280.",
    "yeats": "Yeats, A. J. (1985). On the appropriate interpretation of the revealed "
             "comparative advantage index. Weltwirtschaftliches Archiv, 121(1), 61–73.",
    "hidalgo_hausmann": "Hidalgo, C. A. & Hausmann, R. (2009). The building blocks of economic "
                        "complexity. PNAS, 106(26), 10570–10575.",
    # ----------------------------------------------------------- intra-industry trade
    "grubel_lloyd": "Grubel, H. G. & Lloyd, P. J. (1975). Intra-Industry Trade: The Theory and "
                    "Measurement of International Trade in Differentiated Products. Macmillan.",
    "brulhart": "Brülhart, M. (1994). Marginal intra-industry trade: measurement and relevance "
                "for the pattern of industrial adjustment. Weltwirtschaftliches Archiv, 130(3), "
                "600–613.",
    "greenaway": "Greenaway, D., Hine, R. & Milner, C. (1995). Vertical and horizontal "
                 "intra-industry trade: a cross-industry analysis for the United Kingdom. "
                 "Economic Journal, 105(433), 1505–1518.",
    "finger_kreinin": "Finger, J. M. & Kreinin, M. E. (1979). A measure of 'export similarity' "
                      "and its possible uses. Economic Journal, 89(356), 905–912.",
    # ----------------------------------------------------------- concentration and CMS
    "hirschman": "Hirschman, A. O. (1945). National Power and the Structure of Foreign Trade. "
                 "University of California Press.",
    "unctad_conc": "UNCTAD (2021). Handbook of Statistics: Concentration and Diversification "
                   "Indices of Merchandise Trade. United Nations.",
    "richardson": "Richardson, J. D. (1971). Constant-market-shares analysis of export growth. "
                  "Journal of International Economics, 1(2), 227–239.",
    "leamer_stern": "Leamer, E. E. & Stern, R. M. (1970). Quantitative International Economics. "
                    "Allyn and Bacon.",
    "imbs_wacziarg": "Imbs, J. & Wacziarg, R. (2003). Stages of diversification. American "
                     "Economic Review, 93(1), 63–86.",
    # ----------------------------------------------------------- elasticities and the J-curve
    "marshall": "Marshall, A. (1923). Money, Credit and Commerce. Macmillan.",
    "lerner": "Lerner, A. P. (1944). The Economics of Control. Macmillan.",
    "robinson": "Robinson, J. (1947). Essays in the Theory of Employment (2nd ed.). Blackwell.",
    "magee": "Magee, S. P. (1973). Currency contracts, pass-through, and devaluation. Brookings "
             "Papers on Economic Activity, 1973(1), 303–325.",
    "rose_yellen": "Rose, A. K. & Yellen, J. L. (1989). Is there a J-curve? Journal of Monetary "
                   "Economics, 24(1), 53–68.",
    "bahmani": "Bahmani-Oskooee, M. & Ratha, A. (2004). The J-curve: a literature review. "
               "Applied Economics, 36(13), 1377–1398.",
    "goldstein_khan": "Goldstein, M. & Khan, M. S. (1985). Income and price effects in foreign "
                      "trade. In Handbook of International Economics, Vol. 2. Elsevier.",
    # ----------------------------------------------------------- pass-through
    "campa_goldberg": "Campa, J. M. & Goldberg, L. S. (2005). Exchange rate pass-through into "
                      "import prices. Review of Economics and Statistics, 87(4), 679–690.",
    "burstein_gopinath": "Burstein, A. & Gopinath, G. (2014). International prices and exchange "
                         "rates. In Handbook of International Economics, Vol. 4. Elsevier.",
    "krugman_ptm": "Krugman, P. (1987). Pricing to market when the exchange rate changes. In "
                   "S. W. Arndt & J. D. Richardson (eds.), Real-Financial Linkages among Open "
                   "Economies. MIT Press.",
    # ----------------------------------------------------------- open macro
    "dornbusch": "Dornbusch, R. (1976). Expectations and exchange rate dynamics. Journal of "
                 "Political Economy, 84(6), 1161–1176.",
    "mundell": "Mundell, R. A. (1963). Capital mobility and stabilization policy under fixed "
               "and flexible exchange rates. Canadian Journal of Economics and Political "
               "Science, 29(4), 475–485.",
    "fleming": "Fleming, J. M. (1962). Domestic financial policies under fixed and under "
               "floating exchange rates. IMF Staff Papers, 9(3), 369–380.",
    "obstfeld_taylor": "Obstfeld, M. & Taylor, A. M. (2004). Global Capital Markets: "
                       "Integration, Crisis, and Growth. Cambridge University Press.",
    "rey": "Rey, H. (2015). Dilemma not trilemma: the global financial cycle and monetary "
           "policy independence. NBER Working Paper 21162.",
    "rogoff": "Rogoff, K. (2002). Dornbusch's overshooting model after twenty-five years. IMF "
              "Staff Papers, 49(Special Issue), 1–34.",
    # ----------------------------------------------------------- Heckscher-Ohlin
    "vanek": "Vanek, J. (1968). The factor proportions theory: the n-factor case. Kyklos, "
             "21(4), 749–756.",
    "leontief1953": "Leontief, W. (1953). Domestic production and foreign trade: the American "
                    "capital position re-examined. Proceedings of the American Philosophical "
                    "Society, 97(4), 332–349.",
    "trefler": "Trefler, D. (1995). The case of the missing trade and other mysteries. American "
               "Economic Review, 85(5), 1029–1046.",
    "davis_weinstein": "Davis, D. R. & Weinstein, D. E. (2001). An account of global factor "
                       "trade. American Economic Review, 91(5), 1423–1453.",
}


def _n(v, d=4):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return "—"
    return "—" if not np.isfinite(f) else f"{f:,.{d}f}"


def _i(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return "—"
    return "—" if not np.isfinite(f) else f"{int(round(f)):,d}"


def _p(v, d=2):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return "—"
    return "—" if not np.isfinite(f) else f"{f:,.{d}f}%"


def _e(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return "—"
    return "—" if not np.isfinite(f) else f"{f:.3e}"


def methodology(topic: str, lang: str = "en", **kw) -> tuple[str, list]:
    lang = "ar" if str(lang).lower().startswith("ar") else "en"
    return {"gravity": _gravity, "comparison": _comparison, "advantage": _advantage,
            "iit": _iit, "concentration": _concentration, "elasticities": _elasticities,
            "passthrough": _passthrough, "openmacro": _openmacro}[topic](lang, **kw)


def _gravity(lang, n=0, k=0, fe="", nfe=0, iters=0, converged=True, zeros=0,
             zero_pct=float("nan"), adding=float("nan"), clusters=0, cluster="",
             ldist=float("nan"), ldist_se=float("nan"), rta=float("nan"),
             rta_effect=float("nan"), absorb=0, **kw):
    r = [REFS["sst"], REFS["anderson_wincoop"], REFS["baldwin_taglioni"], REFS["head_mayer"],
         REFS["yotov"], REFS["cgz"], REFS["guimaraes_portugal"], REFS["disdier_head"],
         REFS["tinbergen"], REFS["weidner_zylkin"]]
    if lang == "ar":
        t = (f"قُدِّر نموذج الجاذبية بأرجحية بواسون الزائفة العظمى (PPML) على {_i(n)} مشاهدة "
             f"بـ{_i(k)} متغيّراً مفسِّراً و{_i(nfe)} مجموعةً من الآثار الثابتة ({fe})، "
             f"وتقارب في {_i(iters)} تكرارة"
             + (f" باستيعابٍ بلغ {_i(absorb)} مرورَ إسقاطٍ متبادل." if nfe else ".") + "\n\n"
             "**وثلاثة أشياء كانت تُفعَل خطأً ثلاثين سنة، وقد استقرّت الآن**، فيعاملها "
             "المحرّك كمستقرّة لا كخيارات:\n\n"
             "الأول: **أخذُ لوغاريتم التجارة وتقدير المربّعات الصغرى منحازٌ لا غير كفؤ "
             "فحسب.** فبيانات التجارة غير متجانسة التباين، وE[ln y] ≠ ln E[y] حين يعتمد "
             "التباين على المتغيّرات المفسِّرة — فالنموذج اللوغاريتمي يُقدِّر معلمةً أخرى "
             "غير التي يدّعيها (سانتوس سيلفا وتنريرو 2006). والانحياز لا ينقص بزيادة "
             "العيّنة.\n\n"
             "والثاني: **أخذُ اللوغاريتم يُسقِط الأصفار، والأصفار معلومة.** وهنا "
             f"{_i(zeros)} من {_i(n)} مشاهدة ({_p(zero_pct)}) تدفّقُها صفر، وكلّها داخلة في "
             "هذا التقدير. وزوجٌ لا يتبادل شيئاً هو أقوى دليلٍ في العيّنة على ارتفاع تكاليف "
             "التجارة بينهما، فحذفُه ليس فعلاً محايداً.\n\n"
             "والثالث: **الجاذبية تحتاج آثاراً ثابتةً للمُصدِّر-الزمن والمُستورِد-الزمن، لا "
             "متغيّراتٍ صوَرية للبلدان.** فالاستنباط البنائي يُضع حدَّ مقاومةٍ متعدّدة "
             "الأطراف في المعادلة، والآثار الثابتة هي ما يقوم مقامه؛ وبدونها تنحاز المعاملات "
             "بالحدّ المُهمَل — وهو ما يسمّيه بولدوين وتاليوني «خطأ الميدالية الذهبية».\n\n"
             "**وخاصّية الجمع تصحّ بالضبط**، وهي الفحص الذي يُعتدّ به هنا: فالشرط الأول "
             "لبواسون لأيّ أثرٍ ثابت هو أن تجتمع التدفّقات المُقدَّرة إلى الفعلية داخل كل "
             f"مستوىً منه، وأسوأ فارقٍ نسبيٍّ على كل المستويات {_e(adding)}. وهي متطابقةٌ لا "
             "مقياسُ جودةِ مطابقة: تصحّ أو لم ينتهِ التقدير.\n\n"
             f"ومرونة المسافة {_n(ldist)} (خطأ معياري {_n(ldist_se)})"
             + (f"، ومعامل اتفاقية التجارة {_n(rta)} أي **{_p(rta_effect)} تجارة** "
                "(exp(β) − 1، لا β نفسه — وهنا يُنقَل معاملٌ قدره 0.4 بأنه 40% والجواب "
                f"{_p(100 * np.expm1(0.4))})." if np.isfinite(rta) else "."))
        if clusters:
            t += (f"\n\nوالأخطاء المعيارية مُجمَّعة على {cluster} ({_i(clusters)} مجموعة). "
                  "وذلك هو الزوج عادةً في الجاذبية، لأن أخطاء الزوج مترابطة زمنياً؛ والبديل "
                  "غير المُجمَّع يُقلّلها عادةً بأكثر من الضعف، فيحوّل معاملاً لا يُميَّز عن "
                  "الصفر إلى معاملٍ يبدو مميَّزاً.")
        if not converged:
            t += ("\n\n**ولم يتقارب التقدير**، فكل رقمٍ أعلاه حالةُ تقديرٍ لم ينتهِ ولا "
                  "يصحّ نقلُ شيءٍ منه.")
        return (t, r)
    t = (f"The gravity model was estimated by Poisson pseudo-maximum likelihood on {_i(n)} "
         f"observations with {_i(k)} covariates and {_i(nfe)} sets of fixed effects ({fe}), "
         f"converging in {_i(iters)} iterations"
         + (f" with the absorption taking up to {_i(absorb)} alternating-projection passes."
            if nfe else ".") + "\n\n"
         "**Three things went wrong in applied gravity work for thirty years and all three are "
         "now settled**, so they are treated here as settled rather than as options.\n\n"
         "First: **taking logs of trade and running OLS is biased, not merely inefficient.** "
         "Trade data are heteroskedastic, and E[ln y] ≠ ln E[y] when the variance depends on "
         "the covariates — so the log-linear model estimates a different parameter from the one "
         "it claims to (Santos Silva & Tenreyro 2006). The bias does not shrink with the "
         "sample.\n\n"
         "Second: **taking logs drops the zeros, and the zeros are information.** Here "
         f"{_i(zeros)} of {_i(n)} observations ({_p(zero_pct)}) are zero flows, and all of them "
         "are in this estimation. A pair that trades nothing is the strongest evidence in the "
         "sample about how high trade costs between them are, so deleting it is not a neutral "
         "act.\n\n"
         "Third: **gravity needs exporter-time and importer-time fixed effects, not country "
         "dummies.** The structural derivation places a multilateral resistance term in the "
         "equation and the fixed effects are what stand in for it; without them the "
         "coefficients are biased by the omitted term, which Baldwin and Taglioni call the "
         "'gold medal mistake'.\n\n"
         "**The adding-up property holds exactly**, which is the check that matters here: "
         "Poisson's first-order condition for a fixed effect is that fitted flows sum to actual "
         "flows within every level of it, and the worst relative discrepancy across all levels "
         f"is {_e(adding)}. That is an identity rather than a goodness-of-fit measure — it "
         "either holds or the estimation has not finished.\n\n"
         f"The distance elasticity is {_n(ldist)} (s.e. {_n(ldist_se)})"
         + (f", and the trade-agreement coefficient {_n(rta)}, which is **{_p(rta_effect)} "
            "trade** — exp(β) − 1 rather than β itself, which is where a coefficient of 0.4 "
            f"gets reported as 40% when the answer is {_p(100 * np.expm1(0.4))}."
            if np.isfinite(rta) else "."))
    if clusters:
        t += (f"\n\nStandard errors are clustered on {cluster} ({_i(clusters)} clusters). For "
              "gravity that is normally the country pair, because errors within a pair are "
              "correlated over time; the unclustered alternative routinely understates them by "
              "more than a factor of two, which turns a coefficient that is not "
              "distinguishable from zero into one that appears to be.")
    if not converged:
        t += ("\n\n**The estimation did not converge**, so every figure above is the state of "
              "an unfinished estimation and none of it should be reported.")
    return (t, r)


def _comparison(lang, ppml=float("nan"), ols=float("nan"), diff=float("nan"),
                diff_se=float("nan"), worst="", dropped=0, n_ppml=0, n_ols=0,
                predicted=float("nan"), has_prediction=False, **kw):
    r = [REFS["sst"], REFS["sst2011"], REFS["head_mayer"], REFS["egger_staub"],
         REFS["yotov"]]
    if lang == "ar":
        t = (f"قُدِّر النموذجان على البيانات نفسها. فـPPML يستخدم {_i(n_ppml)} مشاهدة "
             f"والنموذج اللوغاريتمي {_i(n_ols)}، **وقد أسقط {_i(dropped)}** — كل زوجٍ لا "
             "يتبادل شيئاً.\n\n"
             f"وأكبر اختلافٍ على **{worst}**: {_n(ppml)} في PPML مقابل {_n(ols)} في المربّعات "
             f"الصغرى اللوغاريتمية، بفارقٍ قدره {_n(abs(diff_se), 2)} خطأً معيارياً من أخطاء "
             "PPML.\n\n"
             "**والنموذجان غير قابلين للمقارنة بجودة المطابقة** — فأحدهما يُنمذج مستوى "
             "التجارة والآخر لوغاريتمَها — فالمقارنة عن المعاملات والعيّنة لا عن معامل "
             "التحديد. وحيث يختلفان يكون PPML هو المُقدِّر الذي له إثباتُ اتّساقٍ تحت عدم "
             "تجانس التباين، والنموذج اللوغاريتمي هو الذي احتاج إلى حذف الأصفار ليعمل "
             "أصلاً.")
        if has_prediction:
            t += ("\n\n**وهنا الانحياز قابلٌ للاستنباط سلفاً.** فالبيانات مُصنَّعةٌ بخطأٍ "
                  "ضربيٍّ تباينُه يعتمد على المتغيّر الصوَري، فيكون E[ln ε|x] = −σ²/2 "
                  "مختلفاً بين المجموعتين، والمعامل اللوغاريتمي ينبغي أن يخرج عند "
                  f"{_n(predicted, 3)} بدل قيمته الحقيقية. فالمقارنة تفحص تنبّؤاً لا تعرض "
                  "رقمين.")
        return (t, r)
    t = (f"Both models were estimated on the same data. PPML uses {_i(n_ppml)} observations and "
         f"the log-linear model {_i(n_ols)}, **having dropped {_i(dropped)}** — every pair that "
         "trades nothing.\n\n"
         f"The largest disagreement is on **{worst}**: {_n(ppml)} under PPML against {_n(ols)} "
         f"under log-linear OLS, a gap of {_n(abs(diff_se), 2)} PPML standard errors.\n\n"
         "**The two are not comparable on fit** — one models the level of trade and the other "
         "its logarithm — so the comparison is about the coefficients and the sample rather "
         "than about R². Where they disagree, PPML is the estimator with the consistency proof "
         "under heteroskedasticity, and the log-linear model is the one that needed to delete "
         "the zeros to run at all.")
    if has_prediction:
        t += ("\n\n**Here the bias is derivable in advance.** The data are generated with a "
              "multiplicative error whose variance depends on the dummy, so E[ln ε|x] = −σ²/2 "
              "differs between the two groups and the log-linear coefficient should come out "
              f"at {_n(predicted, 3)} instead of its true value. The comparison is therefore "
              "checking a prediction rather than displaying two numbers.")
    return (t, r)


def _advantage(lang, sectors=0, specialised=0, top="", top_rca=float("nan"),
               rsca_bound=float("nan"), lafay_sum=float("nan"), lafay_top="",
               vollrath_defined=0, **kw):
    r = [REFS["balassa"], REFS["laursen"], REFS["lafay"], REFS["vollrath"], REFS["yeats"],
         REFS["hidalgo_hausmann"]]
    if lang == "ar":
        return (f"من {_i(sectors)} قطاعاً يتجاوز {_i(specialised)} قطاعاً الواحدَ في مؤشّر "
                f"بالاسا، وأقواها **{top}** عند {_n(top_rca)} — أي أن صادرات هذا البلد "
                f"مُركَّزةٌ فيه {_n(top_rca, 2)} ضعفَ تركيز صادرات العالم.\n\n"
                "**وهذا تخصُّصٌ مُستبان لا ميزةٌ نسبية.** فالميزة النسبية قولٌ عن أسعار "
                "الاكتفاء الذاتي، ولا يستطيع أيُّ تدفّقٍ مُشاهَدٍ أن يُستبينها. ومؤشّرٌ "
                "مرتفع يتوافق بالقدر نفسه مع إنتاجيةٍ حقيقية، ومع دعمٍ للتصدير، ومع حصّةٍ "
                "على منافس، ومع سعر صرف — فالمؤشّر يَحصُر التفسيرات ولا يختار بينها. وكانت "
                "ورقة بالاسا نفسها (1965) أوضحَ في هذا من كثيرٍ مما تبعها.\n\n"
                "**ومتوسِّط RSCA لا بالاسا.** فبالاسا يمتدّ من الصفر إلى ما لا نهاية "
                "وحياديّتُه عند الواحد، فالمسافات عن الحياد غير متكافئة على الجانبين: 0.5 "
                "و2.0 متساويان نسبةً، و0.5 و1.5 ليسا كذلك. فمتوسّطُ مؤشّرات بالاسا الخام، "
                "أو انحدارٌ أحدُها متغيّرُه التابع، حسابٌ على مقياسٍ غير صالح. وRSCA مُسقَطٌ "
                f"على [−1، 1] بالبناء، مُتحقَّقاً عند أقصى قيمةٍ مطلقة {_n(rsca_bound, 6)}."
                f"\n\nومؤشّر لافاي يجتمع إلى {_e(lafay_sum)} على القطاعات، وهو صفرٌ بدقّة "
                "الآلة كما يجب: فلا يمكن لبلدٍ أن تكون له ميزةٌ صافية إجمالاً، إنما نمطٌ بين "
                f"القطاعات. وأقوى تخصُّصٍ صافٍ في {lafay_top}. وخلافاً لبالاسا يستخدم لافاي "
                "طرفَي الحساب، فلا يُنسَب إلى قطاعٍ تجارتُه ثنائيةٌ كثيفة ميزةٌ لا يملكها — "
                "وذلك يَهُمّ في القطاعات نفسها التي تكون فيها التجارة البينية أكبر.\n\n"
                f"ومؤشّر فولراث مُعرَّفٌ في {_i(vollrath_defined)} قطاعاً؛ وما بقي لا تجارة "
                "فيه على أحد الطرفين فلا يوجد لوغاريتم نسبة. ويُعرَض غيرَ مُعرَّفٍ لا صفراً، "
                "لأن الصفر هو القيمة الحيادية فيُقرأ «لا ميزة» بدل «لا معلومة».", r)
    return (f"Of {_i(sectors)} sectors, {_i(specialised)} have a Balassa index above one, and "
            f"the strongest is **{top}** at {_n(top_rca)} — this country's exports are "
            f"{_n(top_rca, 2)} times as concentrated in it as the world's are.\n\n"
            "**This is revealed specialisation, not comparative advantage.** Comparative "
            "advantage is a statement about autarky prices, and no observed trade flow can "
            "reveal those. A high index is equally consistent with genuine productivity, with "
            "an export subsidy, with a quota on a competitor, and with an exchange rate — the "
            "index bounds the explanations and does not choose between them. Balassa's own 1965 "
            "paper was clearer about this than much of the literature that followed it.\n\n"
            "**Average the RSCA, not the Balassa index.** Balassa runs from zero to infinity "
            "with neutrality at one, so distances from neutrality are not comparable on the two "
            "sides: 0.5 and 2.0 are equally far in ratio terms while 0.5 and 1.5 are not. A "
            "mean of raw Balassa indices, or a regression with one as the dependent variable, "
            "is arithmetic on an unsuitable scale. RSCA maps onto [−1, 1] by construction, "
            f"verified at a maximum absolute value of {_n(rsca_bound, 6)}.\n\n"
            f"The Lafay index sums to {_e(lafay_sum)} across sectors, which is zero to machine "
            "precision as it must be: a country cannot have a net advantage overall, only a "
            f"pattern across sectors. The strongest net specialisation is {lafay_top}. Unlike "
            "Balassa's index, Lafay uses both sides of the account, so a sector with heavy "
            "two-way trade is not credited with an advantage it does not have — which matters "
            "most in exactly the sectors where intra-industry trade is largest.\n\n"
            f"Vollrath's index is defined for {_i(vollrath_defined)} sectors; the rest have no "
            "trade on one side, where a log ratio does not exist. It is reported as undefined "
            "rather than as zero, because zero is the neutral value and would read as 'no "
            "advantage' instead of 'no information'.", r)


def _iit(lang, aggregate=float("nan"), unweighted=float("nan"), bound=float("nan"),
         marginal=float("nan"), static_end=float("nan"), top="", sectors=0,
         similarity=float("nan"), has_marginal=False, **kw):
    r = [REFS["grubel_lloyd"], REFS["brulhart"], REFS["greenaway"], REFS["finger_kreinin"]]
    if lang == "ar":
        t = (f"التجارة البينية الكلّية **{_n(aggregate)}** على المؤشّر الموزون بالتجارة — أي "
             f"أن {_p(100 * aggregate)} من تجارة هذا البلد في هذه القطاعات ثنائية الاتجاه — "
             f"مقابل متوسّطٍ غير موزون قدره {_n(unweighted)} على {_i(sectors)} قطاعاً.\n\n"
             "**والكلّي هو المتوسّط الموزون بالتجارة لا المتوسّط البسيط** لمؤشّرات القطاعات، "
             "لأن قطاعاً تجارتُه أكبر يُسهم بتجارةٍ ثنائيةٍ أكثر. ونقلُ المتوسّط البسيط نصيبَ "
             "البلد من التجارة البينية زلّةٌ شائعة تُثقِل القطاعات الصغيرة حيث يكون المؤشّر "
             "أكثرَ ضجيجاً.\n\n"
             f"وكل مؤشّرٍ يقع في [0، 1] بالبناء، مُتحقَّقاً عند أسوأ خرقٍ قدره {_e(bound)}. "
             "وقيمةٌ خارج الحدّ تعني أن الصادرات والواردات جاءت من تعريفَي تدفّقٍ مختلفين — "
             "وأحدُهما على ظهر السفينة والآخر يضمّ الشحن هو السبب المعتاد، وهو يُضخِّم "
             f"الواردات بهامش الشحن تقريباً. وأعلى القطاعات {top}.")
        if has_marginal:
            t += ("\n\n**والتجارة البينية الحدّية هي السؤال الذي يَهُمّ للتكيُّف**: من "
                  "التجارة التي ظهرت بين التاريخين، كم كانت ثنائية الاتجاه؟ والمقيس "
                  f"{_n(marginal)} مقابل مؤشّر غروبل-لويد الساكن {_n(static_end)} في النهاية. "
                  "وبلدٌ قد يكون مؤشّرُه الساكن مرتفعاً ومستقرّاً وكلُّ **نموّه** أحاديّ "
                  "الاتجاه، وتكاليفُ التكيُّف تتبع النموّ لا المخزون (برولهارت 1994).")
        if np.isfinite(similarity):
            t += (f"\n\nومؤشّر فينغر-كرينين للتشابه {_n(similarity)}: فـ{_p(100 * similarity)} "
                  "من سلّتَي التصدير متداخلة. وهو محصورٌ في [0، 1] ومتناظر، وهو ما ليست عليه "
                  "مقارنةُ ترتيبات بالاسا. ومؤشّرٌ مرتفع يعني أن البلدين يتنافسان في أسواقٍ "
                  "ثالثة، وهي الحالة التي تُنشئ فيها اتفاقيةٌ بينهما تجارةً جديدةً قليلة.")
        return (t, r)
    t = (f"Aggregate intra-industry trade is **{_n(aggregate)}** on the trade-weighted index — "
         f"{_p(100 * aggregate)} of this country's trade in these sectors is two-way — against "
         f"an unweighted mean of {_n(unweighted)} across {_i(sectors)} sectors.\n\n"
         "**The aggregate is the trade-weighted mean and not the simple mean** of the sector "
         "indices, because a sector with more trade contributes more two-way trade. Reporting "
         "the simple mean as the country's intra-industry share is a common slip and it "
         "overweights the small sectors, where the index is noisiest.\n\n"
         "Every index lies in [0, 1] by construction, verified at a worst violation of "
         f"{_e(bound)}. A value outside the bound means the exports and imports came from "
         "different flow definitions — one free-on-board and the other including freight is the "
         "usual cause, and it inflates imports by roughly the freight margin. The highest "
         f"sector is {top}.")
    if has_marginal:
        t += ("\n\n**Marginal intra-industry trade is the question that matters for "
              "adjustment**: of the trade that appeared between two dates, how much of it was "
              f"two-way? Measured at {_n(marginal)} against a static Grubel-Lloyd index of "
              f"{_n(static_end)} at the end. A country can have a high and stable static index "
              "while all of its **growth** is one-way, and adjustment costs follow the growth "
              "rather than the stock (Brülhart 1994).")
    if np.isfinite(similarity):
        t += (f"\n\nThe Finger-Kreinin similarity index is {_n(similarity)}: "
              f"{_p(100 * similarity)} of the two export baskets overlap. It is bounded in "
              "[0, 1] and symmetric, which comparing RCA rankings is not. A high index means "
              "the two countries compete in third markets, which is the case where an "
              "agreement between them creates little new trade.")
    return (t, r)


def _concentration(lang, hhi=float("nan"), number_eq=float("nan"), n=0,
                   effective=float("nan"), top3=float("nan"), biggest="",
                   gh_norm=float("nan"), world_rate=float("nan"),
                   world_growth=float("nan"), composition=float("nan"),
                   competitiveness=float("nan"), total=float("nan"),
                   identity_gap=float("nan"), best_sector="", worst_sector="",
                   has_cms=False, **kw):
    r = [REFS["hirschman"], REFS["unctad_conc"], REFS["imbs_wacziarg"], REFS["richardson"],
         REFS["leamer_stern"]]
    if lang == "ar":
        t = (f"مؤشّر هيرفندال {_n(hhi, 6)}، وهو تركيزُ **{_n(number_eq, 2)} قطاعاً متساوياً** "
             f"من {_i(n)}. والمكافئ العدديّ هو الصيغة التي تُنقَل: فمؤشّرٌ قدره {_n(hhi, 3)} "
             f"لا يعني شيئاً للقارئ، و«{_n(number_eq, 1)} قطاعاً متساوياً» يعني شيئاً "
             "فوراً.\n\n"
             f"وأكبر قطاعٍ {biggest}، وأعلى ثلاثة تمثّل {_p(top3)}. وتُعطي الإنتروبيا عدداً "
             f"فعّالاً قدره {_n(effective, 2)} قطاعاً، أعلى من مكافئ هيرفندال لأن الإنتروبيا "
             "تُثقِل القطاعات الصغيرة أكثر — وهو الخيار الصحيح حين يكون الهمّ اتّساعَ قاعدة "
             "التصدير، والخطأ حين يكون التعرُّضَ لسلعةٍ واحدة.\n\n"
             f"ومؤشّر هيرفندال محصورٌ من أسفل بـ1/n = {_n(1.0 / n if n else float('nan'), 6)} "
             "وهي حالة التنويع التامّ، وجيني-هيرشمان المُنسَّب يُعيد قياس ذلك الحدّ إلى الصفر "
             f"({_n(gh_norm, 4)}) فيمكن مقارنة بلدين تصنيفُهما مختلف. ومقارنةُ المؤشّرات "
             "الخام بين تصنيفاتٍ مختلفة العدد تقيس التصنيفَ بقدر ما تقيس الاقتصاد.")
        if has_cms:
            t += ("\n\n**وتفكيك حصّة السوق الثابتة متطابقةٌ لا نموذج.** فقد تغيّرت الصادرات "
                  f"بمقدار {_n(total, 2)}، يُنسِب التفكيك منها {_n(world_growth, 2)} إلى نموّ "
                  f"العالم بنسبة {_p(100 * world_rate)}، و{_n(composition, 2)} إلى تركيب "
                  "السلع — أي أن تكون في قطاعاتٍ تنمو أسرعَ أو أبطأَ من متوسّط العالم — "
                  f"و{_n(competitiveness, 2)} إلى البقيّة. **والأجزاء الثلاثة تجتمع إلى "
                  f"التغيُّر المُشاهَد بالضبط**، مُتحقَّقاً عند {_e(identity_gap)}، وذلك هو "
                  "الشيء الوحيد القابل للفحص فيه.\n\n"
                  "**والحدّ الثالث بقيّةٌ، وتسميتُه «تنافسية» تسميةٌ لا قياس.** فحركةُ سعر "
                  "صرفٍ، وتغيُّرُ جودة، وحاجزٌ تجاريٌّ جديد، وخطأُ قياس — كلُّها تحلّ في "
                  "المكان نفسه. وقد أثبت ريتشاردسون (1971) أيضاً أن التفكيك غير وحيد: فترتيبُ "
                  "الحدود يُغيّر أحجامها، فترتيبٌ واحدٌ يُنقَل دون ذلك التحفُّظ يبدو أقطعَ "
                  f"مما هو. وأكبر أثرٍ إيجابيٍّ للبقيّة في {best_sector} وأكبر سالبٍ في "
                  f"{worst_sector}، وهما حيث يتركّز ما لا يستطيع التفكيك تفسيره.")
        return (t, r)
    t = (f"The Herfindahl index is {_n(hhi, 6)}, which is the same concentration as "
         f"**{_n(number_eq, 2)} equally sized sectors** out of {_i(n)}. The number equivalent is "
         f"the version to report: an index of {_n(hhi, 3)} means nothing to a reader and "
         f"'{_n(number_eq, 1)} equal sectors' means something immediately.\n\n"
         f"The largest sector is {biggest} and the top three account for {_p(top3)}. Entropy "
         f"gives an effective count of {_n(effective, 2)} sectors, higher than the Herfindahl "
         "equivalent because entropy gives more weight to the small sectors — the right choice "
         "when the concern is the breadth of the export base and the wrong one when it is "
         "exposure to a single commodity.\n\n"
         "The Herfindahl index is bounded below by 1/n = "
         f"{_n(1.0 / n if n else float('nan'), 6)}, the perfectly diversified case, and the "
         f"normalised Gini-Hirschman rescales that bound to zero ({_n(gh_norm, 4)}) so two "
         "countries with different classifications can be compared. Comparing raw indices "
         "across classifications with different sector counts measures the classification as "
         "much as the economy.")
    if has_cms:
        t += ("\n\n**A constant-market-share decomposition is an identity, not a model.** "
              f"Exports changed by {_n(total, 2)}, of which {_n(world_growth, 2)} is attributed "
              f"to world growth of {_p(100 * world_rate)}, {_n(composition, 2)} to the commodity "
              "composition — being in sectors growing faster or slower than the world average — "
              f"and {_n(competitiveness, 2)} to the residual. **The three parts sum to the "
              f"observed change exactly**, verified at {_e(identity_gap)}, and that is the only "
              "thing about the decomposition that can be checked.\n\n"
              "**The third term is a residual, and calling it competitiveness names it rather "
              "than measuring it.** An exchange-rate movement, a change in quality, a new trade "
              "barrier and a measurement error all land in the same place. Richardson (1971) "
              "also showed the decomposition is not unique — the order in which the terms are "
              "taken changes their size — so a single ordering reported without that caveat "
              "looks more determinate than it is. The largest positive residual is in "
              f"{best_sector} and the largest negative in {worst_sector}, which is where to look "
              "for the explanation the decomposition cannot supply.")
    return (t, r)


def _elasticities(lang, eps=float("nan"), eta=float("nan"), eps_se=float("nan"),
                  eta_se=float("nan"), n=0, lags=0, sum_abs=float("nan"),
                  textbook=True, holds=True, lhs=float("nan"), required=float("nan"),
                  ratio=float("nan"), dips=True, trough=0, recovers=True,
                  crossing=None, has_jcurve=False, **kw):
    r = [REFS["marshall"], REFS["lerner"], REFS["robinson"], REFS["rose_yellen"],
         REFS["bahmani"], REFS["goldstein_khan"], REFS["magee"]]
    if lang == "ar":
        t = (f"قُدِّرت دالّة الطلب على {_i(n)} مشاهدة"
             + (f" بـ{_i(lags)} إبطاءً، فالمرونتان أدناه هما قيمتاهما طويلتا الأجل."
                if lags else " دون إبطاءات، فالمرونتان أدناه مرونتا أثرٍ آنيّ وقد يختلف الأجل "
                             "الطويل.") + "\n\n"
             f"ومرونة السعر **{_n(eps)}** (خطأ معياري {_n(eps_se)}) ومرونة الدخل "
             f"**{_n(eta)}** (خطأ معياري {_n(eta_se)}).\n\n"
             "**وشرط مارشال-ليرنر شرطٌ لا نتيجة.** فالصيغة المدرسية |ε_m| + |ε_x| = "
             f"{_n(sum_abs)} > 1 **{'مُستوفاة' if textbook else 'غير مُستوفاة'}**، وهي تفترض "
             f"أن التجارة تبدأ متوازنة. والواردات هنا {_n(ratio)} ضعفَ الصادرات، فالشرط "
             f"الصحيح لهذا الموضع ε_x + (M/X)(ε_m − 1) > 0 يساوي {_n(lhs)}، فالتخفيض "
             f"**{'يُحسِّن' if holds else 'يُسوِّئ'}** الميزان. ومرونة الواردات المطلوبة "
             f"{_n(required)}."
             + ("\n\n**والصيغتان تختلفان هنا**، والثانية هي التي تنطبق. والتصحيح يسير دائماً "
                "ضدّ بلد العجز، وهو البلد الأرجح أن يُخفِّض."
                if textbook != holds else
                "\n\nوالصيغتان تتّفقان هنا، وليس بالضرورة أن تتّفقا: فكلّما ابتعدت التجارة "
                "عن التوازن ابتعد الحدُّ المطلوب عن الحدّ المدرسي."))
        if has_jcurve:
            t += ("\n\n**ومنحنى J بنيةُ إبطاءٍ لا قانون.** فالميزان "
                  + (f"يهبط إلى أدناه في الفترة {_i(trough)} ثم "
                     + ("يتجاوز مستواه الابتدائي في الفترة " + _i(crossing) + "."
                        if crossing is not None else "لا يعود إلى مستواه الابتدائي أبداً.")
                     if dips else "يرتفع من البداية دون هبوط.")
                  + " والشكل يتبع الشرطَين: مارشال-ليرنر على المرونات قصيرة الأجل يُفسِّر "
                    "الهبوطَ أو غيابَه، وعلى طويلة الأجل يُفسِّر التعافي أو غيابَه."
                  + ("\n\n**وهذا ليس منحنى J بل نصفُه الأيسر**: الميزان يسوء ويبقى سيّئاً، "
                     "لأن المرونات طويلة الأجل لا تستوفي الشرط. والتخفيض هنا انقباضيٌّ دون "
                     "تحسُّنٍ مُقابل، وهي الحالة التي تُقرأ أدبيات منحنى J أحياناً كأنها "
                     "تستبعدها وهي لا تستبعدها." if dips and not recovers else ""))
        return (t, r)
    t = (f"The demand function was estimated on {_i(n)} observations"
         + (f" with {_i(lags)} lags, so the elasticities below are long-run values."
            if lags else " with no lags, so the elasticities below are impact elasticities and "
                         "the long run may differ.") + "\n\n"
         f"The price elasticity is **{_n(eps)}** (s.e. {_n(eps_se)}) and the income elasticity "
         f"**{_n(eta)}** (s.e. {_n(eta_se)}).\n\n"
         "**Marshall-Lerner is a condition, not a conclusion.** The textbook form "
         f"|ε_m| + |ε_x| = {_n(sum_abs)} > 1 is "
         f"**{'satisfied' if textbook else 'not satisfied'}**, and it assumes trade starts "
         f"balanced. Imports here are {_n(ratio)} times exports, so the condition that applies "
         f"is ε_x + (M/X)(ε_m − 1) > 0, which evaluates to {_n(lhs)} — a devaluation "
         f"**{'improves' if holds else 'worsens'}** the balance. The required import elasticity "
         f"is {_n(required)}."
         + ("\n\n**The two forms disagree here**, and the second is the one that applies. The "
            "correction always goes against the deficit country, which is the country most "
            "likely to be devaluing."
            if textbook != holds else
            "\n\nBoth forms agree here. They need not: the further trade is from balance, the "
            "further the required elasticity sits from the textbook threshold."))
    if has_jcurve:
        t += ("\n\n**The J-curve is a lag structure, not a law.** The balance "
              + (f"falls to its lowest at period {_i(trough)} and then "
                 + (f"crosses back above its starting level at period {_i(crossing)}."
                    if crossing is not None else "never returns to its starting level.")
                 if dips else "rises from the start with no dip at all.")
              + " The shape follows from the two conditions: Marshall-Lerner on the short-run "
                "elasticities explains the dip or its absence, and on the long-run elasticities "
                "the recovery or its absence."
              + ("\n\n**This is not a J-curve — it is the left half of one.** The balance "
                 "worsens and stays worse, because the long-run elasticities do not satisfy the "
                 "condition. A devaluation here is contractionary with no offsetting "
                 "improvement, which is the case the J-curve literature is sometimes read as "
                 "ruling out and does not." if dips and not recovers else ""))
    return (t, r)


def _passthrough(lang, long_run=float("nan"), impact=float("nan"), ect=float("nan"),
                 half=float("nan"), p_complete=float("nan"), n=0, **kw):
    r = [REFS["campa_goldberg"], REFS["burstein_gopinath"], REFS["krugman_ptm"],
         REFS["magee"]]
    if lang == "ar":
        return (f"قُدِّر انتقالُ أثر سعر الصرف على {_i(n)} مشاهدة. و**الانتقال طويل الأجل "
                f"{_n(long_run)}**: فانخفاضٌ 1% في العملة يرفع أسعار الواردات بنسبة "
                f"{_n(long_run)}% متى تمّ التكيُّف. والانتقالُ التامّ — معاملٌ قدره واحد — "
                f"**{'غير مرفوض' if np.isfinite(p_complete) and p_complete > 0.05 else 'مرفوض'}** "
                f"(p = {_n(p_complete)}).\n\n"
                f"و**الانتقال الآنيّ {_n(impact)}**، وهو النصيب الواصل داخل الفترة، ومعامل "
                f"تصحيح الخطأ {_n(ect)}"
                + (f" — أي عمرُ نصفٍ قدره {_n(half, 2)} فترة للفجوة الباقية."
                   if np.isfinite(half) else
                   "، وهو ليس سرعةَ تكيُّف: فعند الصفر أو فوقه لا تُغلَق الفجوة.")
                + " والفرق بين الآنيّ وطويل الأجل هو كلّ مضمون التمييز، وبحثٌ يُبلِّغ عن رقمٍ "
                  "واحد قد اختار أحدهما دون أن يقول.\n\n"
                "**والانتقالُ غير التامّ هو النتيجة المعتادة وهو دليلٌ لا خطأ**: فالمُصدِّرون "
                "يُسعِّرون للسوق المقصودة، فيُمتَصّ جزءٌ من حركة العملة في هوامشهم بدل أن "
                "يَصل المشتري. ومعاملٌ دون الواحد بكثير يقول إن ذلك الامتصاص يحدث، لا إن "
                "البيانات سيّئة (كروغمان 1987).\n\n"
                "والصياغة هي نفسها صيغةُ تصحيح الخطأ المستخدمة لسعرٍ من المزرعة إلى التجزئة، "
                "وتحمل التمييز نفسه: فعدم التماثل قصير الأجل وطويلُه دعويان مختلفتان، "
                "و«الانتقال غير متماثل» وحدَه إبهام.", r)
    return (f"Exchange-rate pass-through was estimated on {_i(n)} observations. **Long-run "
            f"pass-through is {_n(long_run)}**: a 1% depreciation raises import prices by "
            f"{_n(long_run)}% once adjustment is complete. Complete pass-through — a coefficient "
            "of one — is "
            f"**{'not rejected' if np.isfinite(p_complete) and p_complete > 0.05 else 'rejected'}** "
            f"(p = {_n(p_complete)}).\n\n"
            f"**Impact pass-through is {_n(impact)}**, the share arriving within the period, and "
            f"the error-correction coefficient is {_n(ect)}"
            + (f" — a half-life of {_n(half, 2)} periods for the remaining gap."
               if np.isfinite(half) else
               ", which is not a speed of adjustment: at or above zero the gap does not close.")
            + " The difference between impact and long-run pass-through is the whole content of "
              "the distinction, and a paper reporting one figure has chosen one without saying "
              "so.\n\n"
            "**Incomplete pass-through is the normal finding and it is evidence rather than "
            "error**: exporters price to the destination market, so part of a currency movement "
            "is absorbed in their margins rather than passed to the buyer. A coefficient well "
            "below one says that absorption is happening, not that the data are poor "
            "(Krugman 1987).\n\n"
            "The specification is the same error-correction form used for a farm-to-retail "
            "price and carries the same distinction: the short-run and long-run asymmetries are "
            "different claims, and 'pass-through is asymmetric' on its own is an ambiguity.", r)


def _openmacro(lang, shock=float("nan"), impact=float("nan"), long_run=float("nan"),
               eta=float("nan"), factor=float("nan"), rate=float("nan"),
               half=float("nan"), quad=float("nan"), cond_p=float("nan"),
               cond_e=float("nan"), theta=float("nan"), lam=float("nan"),
               sigma=float("nan"), regime="", mf_shock="", effect=float("nan"),
               corner="", count=0, given_up="", sign_test=0, factors=0,
               missing=float("nan"), has_hov=False, **kw):
    r = [REFS["dornbusch"], REFS["rogoff"], REFS["mundell"], REFS["fleming"],
         REFS["obstfeld_taylor"], REFS["rey"], REFS["vanek"], REFS["leontief1953"],
         REFS["trefler"], REFS["davis_weinstein"]]
    if lang == "ar":
        t = (f"**تجاوزُ دورنبوش (1976).** فتوسُّعٌ نقديٌّ قدره {_p(100 * shock)} يُخفِّض "
             f"العملة {_p(100 * impact)} **على الأثر** و{_p(100 * long_run)} في الأجل الطويل — "
             f"بتجاوزٍ قدره {_p(100 * eta)} من الحركة طويلة الأجل. والرقمُ طويل الأجل هو "
             "الصدمةُ النقدية نفسها، وذلك هو الحياد: فالأسعار تمتصّ التوسُّع كلَّه في النهاية "
             "ولا يتغيّر شيءٌ حقيقي.\n\n"
             f"ومعامل التجاوز 1 + η = {_n(factor)}، حيث η يحلّ θλσ·η² + θλσ·η = 1 عند "
             f"θλσ = {_n(theta * lam * sigma if np.isfinite(theta) else float('nan'))}. "
             f"والمتطابقة التربيعية تصحّ عند {_e(quad)}. وη يزداد بزيادة لزوجة الأسعار (θλ "
             "أصغر) وبنقص حساسية طلب النقد للفائدة (σ أصغر) — فالتجاوز يقيس كم يُجبَر السعرُ "
             "المرن الوحيد على الحركة نيابةً عن كل الأسعار اللزجة.\n\n"
             "**والمسار يستوفي معادلتَي النموذج التفاضليتين كلتيهما**، وهو الفحص الذي "
             f"يُعتدّ به: فـṗ − θλ(e − p) لا يتجاوز {_e(cond_p)} على المسار، وė − (p − m)/σ "
             f"لا يتجاوز {_e(cond_e)}، بالمشتقّات التحليلية الدقيقة لا بفروقٍ منتهية. وهما "
             "شرطان مستقلّان، فمسارٌ يستوفي أحدهما دون الآخر يُكتشَف — وقد اُكتُشفت بهما "
             "النسخةُ الأولى من هذه الدالّة، إذ استخدمت صيغةً للتجاوز ليست حلّ النظام. "
             f"والتقارب عند {_n(rate)} في الفترة، أي عمرُ نصفٍ قدره {_n(half, 2)} فترة.\n\n"
             "**والآليّة تُلخَّص خطأً كثيراً**: فالعملة لا تتجاوز لأن الأسواق تذعر. تتجاوز "
             "لأن تكافؤ الفائدة غير المُغطّى يقتضي ارتفاعاً متوقَّعاً بينما الفائدة المحلية "
             "دون العالمية، والسبيلُ الوحيد لتوقُّع ارتفاعٍ أن تكون قد انخفضت أكثر من "
             "اللازم.\n\n"
             f"**وماندل-فليمنغ: الانعكاس.** فتحت نظام {regime} تكون سياسةُ {mf_shock} "
             f"{'فعّالة' if effect and effect > 0.2 else 'عديمة الأثر'}. والنتيجةُ التي "
             "تُنقَل هي الانعكاس: **السياسة المالية فعّالةٌ تحت سعرٍ ثابت وعديمةُ الأثر تحت "
             "التعويم، والنقدية بالعكس.** والإشارات حصينة والمقادير ليست كذلك، فهي تعتمد على "
             "مرونات الفائدة والتجارة.\n\n"
             f"**والثلاثية المستحيلة قيدٌ حسابيّ**: {_i(count)} من الثلاثة محقَّقة"
             + (f"، والمُتخلّى عنه: {given_up}." if given_up else ".")
             + (f" وهذا هو {corner}." if corner else ""))
        if has_hov:
            t += ("\n\n**واختبار هيكشر-أولين-فانيك** حيث تلتقي النظرية بالبيانات بصعوبة. "
                  f"فاختبار الإشارة يمرّ في {_i(sign_test)} من {_i(factors)} عوامل: ينبغي أن "
                  "يكون البلد مُصدِّراً صافياً لخدمات العوامل التي يَغنى بها نسبياً. "
                  "**واختبار المقدار هو الذي يُخفق، ويُخفق في كل مكان**: فالمحتوى العامليّ "
                  f"الصافي يبلغ وسطياً {_p(100 * missing, 4)} من الوقف، حيث يضعه تنبّؤ "
                  "هيكشر-أولين-فانيك بتقاناتٍ متماثلة في العشرات من المئة. وهذه هي «التجارة "
                  "المفقودة» عند تريفلر (1995)، ظاهرةً منذ ليونتييف (1953): الإشارات صحيحةٌ "
                  "غالباً والمقادير خاطئةٌ بمرتبةٍ عشرية. وبحثٌ يُبلِّغ عن اختبار الإشارة "
                  "وحده يُبلِّغ عن النصف الذي ينجح.")
        return (t, r)
    t = (f"**Dornbusch overshooting (1976).** A monetary expansion of {_p(100 * shock)} "
         f"depreciates the currency by {_p(100 * impact)} **on impact** and {_p(100 * long_run)} "
         f"in the long run — an overshoot of {_p(100 * eta)} of the long-run move. The long-run "
         "figure is the money shock itself, which is neutrality: in the end prices absorb the "
         "whole expansion and nothing real changes.\n\n"
         f"The overshoot factor is 1 + η = {_n(factor)}, where η solves θλσ·η² + θλσ·η = 1 with "
         f"θλσ = {_n(theta * lam * sigma if np.isfinite(theta) else float('nan'))}. The "
         f"quadratic is satisfied to {_e(quad)}. η grows as prices become stickier (smaller θλ) "
         "and as money demand becomes less interest-sensitive (smaller σ) — so the overshoot "
         "measures how far the one flexible price is forced to move on behalf of all the sticky "
         "ones.\n\n"
         "**The path satisfies both of the model's differential equations**, which is the check "
         f"that matters: ṗ − θλ(e − p) is at most {_e(cond_p)} along the path and ė − (p − m)/σ "
         f"at most {_e(cond_e)}, using the exact analytic derivatives rather than finite "
         "differences. Those are two independent conditions, so a path satisfying one and not "
         "the other would be caught — and the first version of this function was caught exactly "
         "that way, having used a formula for the overshoot that was not the solution to the "
         f"system. Convergence is at {_n(rate)} per period, a half-life of {_n(half, 2)} "
         "periods.\n\n"
         "**The mechanism is often summarised wrongly**: the currency does not overshoot "
         "because markets panic. It overshoots because uncovered interest parity requires an "
         "expected appreciation while the domestic interest rate is below the world rate, and "
         "the only way to expect an appreciation is to have already depreciated too far.\n\n"
         f"**Mundell-Fleming: the reversal.** Under a {regime} regime, {mf_shock} policy is "
         f"{'powerful' if effect and effect > 0.2 else 'impotent'}. The result that gets quoted "
         "is the reversal itself: **fiscal policy is powerful under a fixed rate and impotent "
         "under a float, and monetary policy is the reverse.** The signs are robust and the "
         "magnitudes are not, since they depend on the interest and trade elasticities.\n\n"
         f"**The impossible trinity is an arithmetic constraint**: {_i(count)} of the three are "
         "held"
         + (f", giving up {given_up}." if given_up else ".")
         + (f" This is {corner}." if corner else ""))
    if has_hov:
        t += ("\n\n**The Heckscher-Ohlin-Vanek test**, where the theory meets the data badly. "
              f"The sign test passes for {_i(sign_test)} of {_i(factors)} factors: a country "
              "should be a net exporter of the services of the factors it is relatively well "
              "endowed with. **The magnitude test is the one that fails, and it fails "
              f"everywhere**: the net factor content averages {_p(100 * missing, 4)} of the "
              "endowment, where the HOV prediction with identical technologies would put it in "
              "the tens of percent. This is Trefler's (1995) missing trade, visible since "
              "Leontief (1953): the signs are often right and the magnitudes out by an order of "
              "magnitude. A paper reporting the sign test alone is reporting the half that "
              "works.")
    return (t, r)


# ==========================================================
# code for the reader
# ==========================================================
_PY = {
    "gravity": '''import numpy as np
import pandas as pd

# A gravity panel: one row per exporter-importer-year, trade in LEVELS with the zeros kept.
d = pd.read_csv("gravity.csv")
d["ext"] = d["exporter"] + "_" + d["year"].astype(str)   # exporter-time
d["imt"] = d["importer"] + "_" + d["year"].astype(str)   # importer-time

y = d["trade"].to_numpy(float)
X = d[["ldist", "rta", "border"]].to_numpy(float)
groups = [pd.factorize(d[c])[0] for c in ("ext", "imt")]

def absorb(M, groups, w, iters=2000, tol=1e-12):
    """Weighted alternating projections: remove every fixed effect from every column."""
    A = np.atleast_2d(M.copy().astype(float))
    if A.shape[0] != len(w):
        A = A.T
    sums = [np.maximum(np.bincount(g, weights=w, minlength=g.max()+1), 1e-300)
            for g in groups]
    for _ in range(iters):
        before = A.copy()
        for g, sw in zip(groups, sums):
            for j in range(A.shape[1]):
                A[:, j] -= (np.bincount(g, weights=w*A[:, j], minlength=len(sw)) / sw)[g]
        if np.abs(A - before).max() < tol:
            break
    return A

# IRLS for Poisson with the fixed effects absorbed at every step.
eta = np.full(len(y), np.log(max(y.mean(), 1e-8)))
mu = np.exp(eta)
beta = np.zeros(X.shape[1])
for it in range(200):
    w = np.maximum(mu, 1e-12)
    z = eta + (y - mu) / w
    Xa = absorb(X, groups, w)
    za = absorb(z.reshape(-1, 1), groups, w).ravel()
    beta_new = np.linalg.solve(Xa.T @ (Xa * w[:, None]), Xa.T @ (w * za))
    resid = z - X @ beta_new
    alpha = resid - absorb(resid.reshape(-1, 1), groups, w).ravel()
    eta = np.clip(X @ beta_new + alpha, -700, 700)
    mu = np.exp(eta)
    if np.abs(beta_new - beta).max() < 1e-10:
        beta = beta_new
        break
    beta = beta_new
print("coefficients:", dict(zip(["ldist", "rta", "border"], beta.round(4))))

# THE CHECK THAT MATTERS. Poisson's first-order condition for a fixed effect is that fitted
# flows sum to actual flows within EVERY level of it. This is an identity, not a diagnostic:
# it either holds to machine precision or the estimation has not converged.
for name, g in zip(("ext", "imt"), groups):
    gy = np.bincount(g, weights=y)
    gm = np.bincount(g, weights=mu)
    print(f"{name}: worst relative adding-up gap {np.abs(gy-gm).max()/max(gy.max(),1):.3e}")

# And the second check: absorbing the fixed effects must give the same answer as including
# them as dummies. For a problem small enough to do both, it does -- to about 2e-15.
''',
    "comparison": '''import numpy as np
import pandas as pd

# Why PPML rather than logs, demonstrated rather than asserted.
# DGP: E[y|x] = exp(1 + 0.5*x1 + 0.5*x2), with a multiplicative error whose VARIANCE depends
# on x2. The mean is unaffected -- E[eps|x] = 1 -- so PPML stays consistent. But
# E[ln eps|x] = -sigma^2/2 differs between the two groups, so the LOG model is biased, and
# THE BIAS IS DERIVABLE IN ADVANCE:
#     log-linear slope on x2  =  0.5 + (-1.0^2/2) - (-0.3^2/2)  =  0.045
for n in (4000, 16000, 64000):
    bp, bo = [], []
    for s in range(10):
        rg = np.random.default_rng(400 + s)
        x1 = rg.normal(0, 1, n)
        x2 = rg.binomial(1, 0.5, n)
        mu = np.exp(1 + 0.5*x1 + 0.5*x2)
        sig = 0.3 + 0.7*x2
        y = mu * np.exp(sig*rg.normal(0, 1, n) - sig**2/2)
        X = np.column_stack([np.ones(n), x1, x2])

        # PPML by IRLS
        eta = np.full(n, np.log(y.mean()))
        for _ in range(100):
            m_ = np.exp(eta)
            w = np.maximum(m_, 1e-12)
            z = eta + (y - m_)/w
            b = np.linalg.solve(X.T @ (X*w[:, None]), X.T @ (w*z))
            new = np.clip(X @ b, -700, 700)
            if np.abs(new - eta).max() < 1e-11:
                eta = new
                break
            eta = new
        bp.append(b[2])

        # log-linear OLS, which has to drop any zeros as well
        k = y > 0
        bo.append(np.linalg.lstsq(X[k], np.log(y[k]), rcond=None)[0][2])
    print(f"n={n:6d}  PPML {np.mean(bp):+.4f} (true +0.5000)  "
          f"OLS-log {np.mean(bo):+.4f} (predicted +0.0450)")
# The log model converges on 0.045 -- the number worked out by hand from the DGP, not 0.5.
# The bias does not shrink with the sample, which is what distinguishes it from inefficiency.
''',
    "advantage": '''import numpy as np

exports = np.array([...])        # a country's exports by sector
world = np.array([...])          # world exports by the same sectors
imports = np.array([...])

s_c = exports / exports.sum()
s_w = world / world.sum()
balassa = s_c / s_w
rsca = (balassa - 1) / (balassa + 1)     # mapped onto [-1, 1], symmetric about zero

print("sectors with Balassa > 1:", int((balassa > 1).sum()))
print("RSCA stays inside [-1, 1]:", np.abs(rsca).max() < 1)

# AVERAGE THE RSCA, NOT BALASSA. Balassa runs from 0 to infinity with neutrality at 1, so
# distances from neutrality are not comparable on the two sides: 0.5 and 2.0 are equally far
# in ratio terms while 0.5 and 1.5 are not. A mean of raw Balassa indices, or a regression
# with one as the dependent variable, is arithmetic on an unsuitable scale.
print("mean RSCA:", rsca.mean(), " (meaningful)")
print("mean Balassa:", balassa.mean(), " (not)")

# Lafay: built on NET trade, so a sector with heavy two-way trade is not credited with an
# advantage it does not have. It sums to zero across sectors by construction.
total = exports.sum() + imports.sum()
bal = np.where(exports + imports > 0, (exports - imports)/(exports + imports), 0)
overall = (exports.sum() - imports.sum()) / total
lafay = 100 * (bal - overall) * (exports + imports) / total
print("Lafay sums to:", lafay.sum(), " (must be 0 to machine precision)")

# And the caveat that belongs with the number rather than in a footnote: this is REVEALED
# SPECIALISATION, not comparative advantage. Comparative advantage is about autarky prices
# and no observed flow can reveal those. A high index is equally consistent with genuine
# productivity, with an export subsidy, with a quota on a competitor, and with the exchange
# rate -- it bounds the explanations and does not choose between them.
''',
    "iit": '''import numpy as np

exports = np.array([...])
imports = np.array([...])

gl = 1 - np.abs(exports - imports) / (exports + imports)
print("every index in [0, 1]:", (gl >= 0).all() and (gl <= 1).all())
# A value outside the bound means the two sides came from different flow definitions --
# one free-on-board and the other including freight is the usual cause.

# THE AGGREGATE IS THE TRADE-WEIGHTED MEAN, not the simple mean of the sector indices,
# because a sector with more trade contributes more two-way trade. Reporting the simple mean
# as the country's intra-industry share overweights the small sectors, where it is noisiest.
w = (exports + imports) / (exports + imports).sum()
print(f"weighted {np.sum(gl*w):.4f}   unweighted {gl.mean():.4f}")

# Brülhart's marginal index: of the trade that APPEARED between two dates, how much was
# two-way? A country can have a high and stable static index while all of its growth is
# one-way -- and adjustment costs follow the growth, not the stock.
e0, m0, e1, m1 = (np.array([...]) for _ in range(4))
de, dm = e1 - e0, m1 - m0
den = np.abs(de) + np.abs(dm)
a = np.where(den > 0, 1 - np.abs(de - dm)/np.where(den > 0, den, 1), np.nan)
wm = den / den.sum()
print(f"marginal IIT {np.nansum(a*wm):.4f}  vs static at the end "
      f"{np.sum((1 - np.abs(e1-m1)/(e1+m1)) * ((e1+m1)/(e1+m1).sum())):.4f}")
''',
    "concentration": '''import numpy as np

exports = np.array([...])        # by sector
s = exports / exports.sum()
n = len(s)

hhi = (s**2).sum()
print(f"HHI {hhi:.6f}  =  as concentrated as {1/hhi:.2f} EQUAL sectors out of {n}")
# Report the number equivalent. An HHI of 0.18 means nothing to a reader; "as concentrated
# as 5.6 equal sectors" means something immediately.
print(f"bounded below by 1/n = {1/n:.6f}, the perfectly diversified case")

entropy = -np.sum(np.where(s > 0, s*np.log(np.where(s > 0, s, 1)), 0))
print(f"effective sectors from entropy {np.exp(entropy):.2f}  (weights the small ones more)")
print(f"top 3 share {100*np.sort(s)[::-1][:3].sum():.2f}%")

# Constant market share: WHY exports changed. It is an IDENTITY, so the three parts sum to
# the observed change exactly -- and that is the only thing about it that can be checked.
c0, c1, w0, w1 = (np.array([...]) for _ in range(4))
r = w1.sum()/w0.sum() - 1                         # world growth
ri = np.where(w0 > 0, w1/np.where(w0 > 0, w0, 1) - 1, 0)
world_growth = r * c0.sum()
composition = ((ri - r) * c0).sum()
competitiveness = (c1.sum() - c0.sum()) - world_growth - composition
print(f"world {world_growth:+.2f}  composition {composition:+.2f}  "
      f"residual {competitiveness:+.2f}")
print("identity gap:",
      abs((c1.sum()-c0.sum()) - (world_growth+composition+competitiveness)))
# THE THIRD TERM IS A RESIDUAL. Calling it competitiveness names it rather than measuring
# it: an exchange-rate movement, a quality change, a new barrier and a measurement error all
# land in the same place. Richardson (1971) also showed the decomposition is not unique.
''',
    "elasticities": '''import numpy as np

# Import demand in logs: ln Q = a + eps*ln(relative price) + eta*ln(income)
Q, P, Y = (np.array([...]) for _ in range(3))
X = np.column_stack([np.ones(len(Q)), np.log(P), np.log(Y)])
b = np.linalg.lstsq(X, np.log(Q), rcond=None)[0]
eps_m, eta_m = b[1], b[2]
print(f"price elasticity {eps_m:+.4f}   income elasticity {eta_m:+.4f}")
# A POSITIVE price elasticity of demand is not a finding: it means the specification is
# wrong or prices and quantities are determined together, which they are.

eps_x = -1.1    # the export side, estimated the same way
X_, M_ = 850.0, 1000.0     # the actual starting trade position

# MARSHALL-LERNER IS A CONDITION, NOT A CONCLUSION -- and the textbook form assumes trade
# starts BALANCED. Away from balance, differentiating B = Px*X - e*Pm*M gives
#     sign(dB/de) > 0   <=>   |eps_x| + (M/X)(|eps_m| - 1) > 0
em, ex = abs(eps_m), abs(eps_x)
print(f"textbook |em|+|ex| = {em+ex:.4f} > 1 ?  {em+ex > 1}")
lhs = ex + (M_/X_)*(em - 1)
print(f"for THIS balance: {lhs:+.4f} > 0 ?  {lhs > 0}")
# The correction always goes AGAINST the deficit country -- the one most likely to devalue.

# The J-curve: a lag structure, not a law. Elasticities move from short-run to long-run
# values, so prices adjust at once and quantities take time.
em_s, ex_s, em_l, ex_l, d, speed = 0.2, 0.2, 0.9, 0.8, 0.10, 0.35
w = 1 - (1 - speed)**np.arange(25)
X_t = X_ * (1 + d)**(ex_s + w*(ex_l - ex_s))
M_t = M_ * (1 + d)**(1 - (em_s + w*(em_l - em_s)))
B = X_t - M_t
print(f"dips: {B.min() < X_ - M_}   trough at period {B.argmin()}   "
      f"recovers: {B[-1] > X_ - M_}")
# Whether it dips is Marshall-Lerner on the SHORT-run elasticities; whether it recovers is
# the same condition on the LONG-run ones. Both are inputs, not assumptions.
''',
    "passthrough": '''import numpy as np
from scipy import stats

import_price, exchange_rate = np.array([...]), np.array([...])
lp, le = np.log(import_price), np.log(exchange_rate)

# Long-run pass-through: the cointegrating slope.
X = np.column_stack([np.ones(len(lp)), le])
b = np.linalg.lstsq(X, lp, rcond=None)[0]
ect = lp - X @ b
e = ect
dfr = len(lp) - 2
se = np.sqrt((e @ e / dfr) * np.linalg.pinv(X.T @ X)[1, 1])
t = (b[1] - 1) / se
print(f"long-run pass-through {b[1]:.4f}")
print(f"complete pass-through (= 1) rejected? p = {2*stats.t.sf(abs(t), dfr):.4f}")

# Impact pass-through and the speed of adjustment, from the error-correction form.
dp, de = np.diff(lp), np.diff(le)
k = 1
Z = np.column_stack([np.ones(len(dp)-k), de[k:], ect[k:-1], dp[k-1:-1]])
c = np.linalg.lstsq(Z, dp[k:], rcond=None)[0]
print(f"impact pass-through {c[1]:.4f}   error correction {c[2]:+.4f}")
if -1 < c[2] < 0:
    print(f"half-life of the remaining gap: {np.log(0.5)/np.log(1+c[2]):.2f} periods")

# INCOMPLETE PASS-THROUGH IS THE NORMAL FINDING AND IT IS EVIDENCE, NOT ERROR: exporters
# price to the destination market, so part of a currency movement is absorbed in their
# margins rather than passed to the buyer (Krugman 1987). A coefficient well below one says
# that absorption is happening, not that the data are poor.
''',
    "openmacro": '''import numpy as np

# DORNBUSCH OVERSHOOTING, with the saddle path SOLVED rather than quoted.
#   money market     m - p = phi*y - sigma*i
#   interest parity  E[e_dot] = i - i*
#   price adjustment p_dot = theta*lam*(e - p)
# On the stable arm e - m = -eta*(p - m) with eta > 0, and substituting gives
#   theta*lam*sigma*eta^2 + theta*lam*sigma*eta - 1 = 0
m, theta, lam, sigma = 0.10, 0.75, 0.60, 0.50
a = theta * lam * sigma
eta = (-a + np.sqrt(a*a + 4*a)) / (2*a)
print(f"quadratic residual: {abs(a*eta**2 + a*eta - 1):.3e}")
print(f"overshoot factor 1 + eta = {1+eta:.4f}")
print(f"impact {100*m*(1+eta):.2f}%   long run {100*m:.2f}%  (neutrality)")

rate = theta * lam * (1 + eta)
t = np.linspace(0, 40, 2001)
decay = np.exp(-rate * t)
p = m * (1 - decay)
e = m + eta * m * decay

# THE CHECK: the path must satisfy BOTH of the model's equations. Use the EXACT derivatives
# of the closed form -- a finite-difference check returns about 1e-4 of its own
# discretisation error at any practical spacing, which would mask a real fault that size.
dp_exact = m * rate * decay
de_exact = -eta * m * rate * decay
print(f"p_dot - theta*lam*(e-p): {np.abs(dp_exact - theta*lam*(e-p)).max():.3e}")
print(f"e_dot - (p-m)/sigma:     {np.abs(de_exact - (p-m)/sigma).max():.3e}")
# Two independent conditions, so a path satisfying one and not the other is caught. A
# formula of 1 + 1/(theta*lam*sigma) gives 5.44 here where the saddle path gives 2.67, and
# it fails exactly this check.

# THE TRILEMMA is arithmetic, not a diagram: at most two of a fixed rate, free capital and
# an independent monetary policy. With free capital and a fixed rate, arbitrage pins the
# interest rate to the world rate and there is no monetary policy left.
for cfg in [(True, True, False), (True, False, True), (False, True, True)]:
    print(f"fixed={cfg[0]} free capital={cfg[1]} independent policy={cfg[2]}: feasible")
print("all three: impossible")

# HECKSCHER-OHLIN-VANEK: the factor content of net trade is A(X - M).
A = np.array([[2.5, 0.8, 1.4], [0.4, 2.2, 1.1]])    # factors x sectors
X_, M_, V = np.array([400., 120., 260.]), np.array([150., 380., 240.]), np.array([3000., 2400.])
content = A @ (X_ - M_)
abundance = (V/V.sum()) / (V/V.sum()).mean()
print("sign test passes for", int(((content > 0) == (abundance > 1)).sum()), "of", len(V))
print(f"net content as a share of endowment: {100*np.abs(content/V).mean():.2f}%")
# THE SIGN TEST OFTEN PASSES AND THE MAGNITUDE TEST FAILS EVERYWHERE -- Trefler's (1995)
# missing trade, visible since Leontief (1953). A paper reporting the sign test alone is
# reporting the half that works.
''',
}

_R = {
    "gravity": '''library(fixest)
d <- read.csv("gravity.csv")
d$ext <- paste(d$exporter, d$year); d$imt <- paste(d$importer, d$year)

# PPML with high-dimensional fixed effects, clustered on the pair.
m <- fepois(trade ~ ldist + rta + border | ext + imt, data = d, cluster = ~pair)
summary(m)

# THE CHECK: Poisson's first-order condition is that fitted flows sum to actual flows within
# every level of every fixed effect. An identity, not a diagnostic.
d$mu <- predict(m, type = "response")
for (v in c("ext", "imt")) {
  gy <- tapply(d$trade, d[[v]], sum); gm <- tapply(d$mu, d[[v]], sum)
  cat(v, "worst relative adding-up gap:", max(abs(gy-gm))/max(gy), "\\n")
}
cat("zeros kept:", sum(d$trade == 0), "of", nrow(d), "\\n")
''',
    "comparison": '''library(fixest)
d <- read.csv("gravity.csv")
d$ext <- paste(d$exporter, d$year); d$imt <- paste(d$importer, d$year)
ppml <- fepois(trade ~ ldist + rta | ext + imt, data = d, cluster = ~pair)
ols  <- feols(log(trade) ~ ldist + rta | ext + imt, data = d[d$trade > 0, ],
              cluster = ~pair)
etable(ppml, ols)
cat("the log model dropped", sum(d$trade == 0), "zero flows\\n")
# The two are NOT comparable on fit -- one models the level and the other the log. The
# comparison is about the coefficients and the sample.
''',
    "advantage": '''exports <- c(...); world <- c(...); imports <- c(...)
balassa <- (exports/sum(exports)) / (world/sum(world))
rsca <- (balassa - 1)/(balassa + 1)
cat("RSCA inside [-1,1]:", max(abs(rsca)) < 1, "\\n")
cat("mean RSCA", mean(rsca), "(meaningful) vs mean Balassa", mean(balassa), "(not)\\n")
tot <- sum(exports) + sum(imports)
bal <- ifelse(exports + imports > 0, (exports - imports)/(exports + imports), 0)
lafay <- 100 * (bal - (sum(exports)-sum(imports))/tot) * (exports + imports)/tot
cat("Lafay sums to", sum(lafay), "(must be 0)\\n")
''',
    "iit": '''exports <- c(...); imports <- c(...)
gl <- 1 - abs(exports - imports)/(exports + imports)
stopifnot(all(gl >= 0 & gl <= 1))
w <- (exports + imports)/sum(exports + imports)
cat("weighted", sum(gl*w), " unweighted", mean(gl), "\\n")
# The aggregate is the TRADE-WEIGHTED mean, not the simple mean of the sector indices.
''',
    "concentration": '''exports <- c(...)
s <- exports/sum(exports); n <- length(s)
hhi <- sum(s^2)
cat(sprintf("HHI %.6f = as concentrated as %.2f equal sectors of %d\\n", hhi, 1/hhi, n))
cat("bounded below by 1/n =", 1/n, "\\n")
ent <- -sum(ifelse(s > 0, s*log(s), 0))
cat("effective sectors from entropy:", exp(ent), "\\n")

c0 <- c(...); c1 <- c(...); w0 <- c(...); w1 <- c(...)
r <- sum(w1)/sum(w0) - 1
ri <- ifelse(w0 > 0, w1/w0 - 1, 0)
wg <- r*sum(c0); comp <- sum((ri - r)*c0)
res <- (sum(c1) - sum(c0)) - wg - comp
cat(sprintf("world %+.2f  composition %+.2f  residual %+.2f  gap %.2e\\n",
            wg, comp, res, abs((sum(c1)-sum(c0)) - (wg+comp+res))))
''',
    "elasticities": '''Q <- c(...); P <- c(...); Y <- c(...)
m <- lm(log(Q) ~ log(P) + log(Y))
eps_m <- coef(m)[2]; eta_m <- coef(m)[3]
print(summary(m))
eps_x <- -1.1; X_ <- 850; M_ <- 1000
em <- abs(eps_m); ex <- abs(eps_x)
cat("textbook:", em + ex > 1, "\\n")
cat("for this balance:", ex + (M_/X_)*(em - 1) > 0, "\\n")
# The correction always goes AGAINST the deficit country.
''',
    "passthrough": '''import_price <- c(...); exchange_rate <- c(...)
lp <- log(import_price); le <- log(exchange_rate)
lr <- lm(lp ~ le)
cat("long-run pass-through", coef(lr)[2], "\\n")
print(car::linearHypothesis(lr, "le = 1"))     # complete pass-through
ect <- resid(lr); dp <- diff(lp); de <- diff(le); k <- 1
n <- length(dp)
sr <- lm(dp[(k+1):n] ~ de[(k+1):n] + ect[(k+1):(length(ect)-1)] + dp[k:(n-1)])
print(summary(sr))
''',
    "openmacro": '''m <- 0.10; theta <- 0.75; lam <- 0.60; sigma <- 0.50
a <- theta*lam*sigma
eta <- (-a + sqrt(a^2 + 4*a))/(2*a)
cat("quadratic residual:", abs(a*eta^2 + a*eta - 1), "\\n")
cat("overshoot factor 1+eta =", 1+eta, "\\n")
rate <- theta*lam*(1+eta)
t <- seq(0, 40, length.out = 2001)
decay <- exp(-rate*t); p <- m*(1-decay); e <- m + eta*m*decay
cat("p_dot - theta*lam*(e-p):", max(abs(m*rate*decay - theta*lam*(e-p))), "\\n")
cat("e_dot - (p-m)/sigma:    ", max(abs(-eta*m*rate*decay - (p-m)/sigma)), "\\n")

A <- matrix(c(2.5,0.4, 0.8,2.2, 1.4,1.1), nrow = 2)
X_ <- c(400,120,260); M_ <- c(150,380,240); V <- c(3000,2400)
content <- A %*% (X_ - M_)
ab <- (V/sum(V))/mean(V/sum(V))
cat("sign test:", sum((content > 0) == (ab > 1)), "of", length(V), "\\n")
cat("net content as a share of endowment:", 100*mean(abs(content/V)), "%\\n")
''',
}

_STATA = {
    "gravity": '''* PPML with high-dimensional fixed effects (Correia, Guimaraes & Zylkin).
ssc install ppmlhdfe, replace
egen ext = group(exporter year)
egen imt = group(importer year)
egen prs = group(exporter importer)
ppmlhdfe trade ldist rta border, absorb(ext imt) cluster(prs) d

* THE CHECK: fitted flows must sum to actual flows within every level of every fixed effect.
predict mu, mu
foreach v in ext imt {
    bysort `v': egen double sy = total(trade)
    bysort `v': egen double sm = total(mu)
    quietly summarize sy
    local scale = r(max)
    generate double gap_`v' = abs(sy - sm)/`scale'
    quietly summarize gap_`v'
    display "`v' worst relative adding-up gap: " r(max)
    drop sy sm
}
count if trade == 0
display "zeros kept: " r(N)
''',
    "comparison": '''egen ext = group(exporter year)
egen imt = group(importer year)
egen prs = group(exporter importer)
ppmlhdfe trade ldist rta, absorb(ext imt) cluster(prs)
estimates store ppml
generate double ltrade = ln(trade)
reghdfe ltrade ldist rta, absorb(ext imt) cluster(prs)
estimates store ols
estimates table ppml ols, b(%9.4f) se
count if trade == 0
display "the log model dropped " r(N) " zero flows"
* Not comparable on fit -- one models the level and the other the log.
''',
    "advantage": '''* exports, world and imports by sector, one observation per sector.
quietly summarize exports
local ex = r(sum)
quietly summarize world
local wd = r(sum)
generate double balassa = (exports/`ex')/(world/`wd')
generate double rsca = (balassa - 1)/(balassa + 1)
quietly summarize rsca
display "RSCA inside [-1,1]: " (abs(r(min)) < 1 & abs(r(max)) < 1)
quietly summarize imports
local im = r(sum)
local tot = `ex' + `im'
generate double bal = cond(exports+imports>0, (exports-imports)/(exports+imports), 0)
generate double lafay = 100*(bal - (`ex'-`im')/`tot')*(exports+imports)/`tot'
quietly summarize lafay
display "Lafay sums to " r(sum) " (must be 0)"
''',
    "iit": '''generate double gl = 1 - abs(exports - imports)/(exports + imports)
quietly summarize gl
assert r(min) >= 0 & r(max) <= 1
generate double tt = exports + imports
quietly summarize tt
local T = r(sum)
generate double w = tt/`T'
generate double glw = gl*w
quietly summarize glw
display "weighted " r(sum)
quietly summarize gl
display "unweighted " r(mean)
* The aggregate is the TRADE-WEIGHTED mean.
''',
    "concentration": '''quietly summarize exports
local tot = r(sum)
local n = r(N)
generate double s = exports/`tot'
generate double s2 = s^2
quietly summarize s2
local hhi = r(sum)
display "HHI " %9.6f `hhi' " = as concentrated as " %6.2f 1/`hhi' " equal sectors of " `n'
display "bounded below by 1/n = " %9.6f 1/`n'
generate double sl = cond(s>0, s*ln(s), 0)
quietly summarize sl
display "effective sectors from entropy: " %6.2f exp(-r(sum))

* Constant market share: an identity, so the parts sum to the observed change exactly.
quietly summarize w0
local W0 = r(sum)
quietly summarize w1
local W1 = r(sum)
local r = `W1'/`W0' - 1
generate double ri = cond(w0>0, w1/w0 - 1, 0)
quietly summarize c0
local C0 = r(sum)
generate double comp = (ri - `r')*c0
quietly summarize comp
local composition = r(sum)
quietly summarize c1
local C1 = r(sum)
local world = `r'*`C0'
local resid = (`C1' - `C0') - `world' - `composition'
display "world " %9.2f `world' "  composition " %9.2f `composition' "  residual " %9.2f `resid'
''',
    "elasticities": '''generate double lq = ln(Q)
generate double lp = ln(P)
generate double ly = ln(Y)
regress lq lp ly
local eps_m = _b[lp]
* A POSITIVE price elasticity of demand is not a finding: it is a misspecification or
* simultaneity, because import prices and quantities are determined together.
local eps_x = -1.1
local X_ = 850
local M_ = 1000
local em = abs(`eps_m')
local ex = abs(`eps_x')
display "textbook |em|+|ex| = " %6.4f `em'+`ex' " > 1 ? " (`em'+`ex' > 1)
display "for this balance: " %+7.4f `ex' + (`M_'/`X_')*(`em' - 1) " > 0 ? " ///
        (`ex' + (`M_'/`X_')*(`em' - 1) > 0)
* The correction always goes AGAINST the deficit country.
''',
    "passthrough": '''tsset t
generate double lp = ln(import_price)
generate double le = ln(exchange_rate)
regress lp le
display "long-run pass-through " %6.4f _b[le]
test le = 1                      // complete pass-through
predict ect, resid
regress D.lp D.le L.ect LD.lp
display "impact " %6.4f _b[D.le] "   error correction " %+7.4f _b[L.ect]
* Incomplete pass-through is the NORMAL finding and it is evidence of pricing to market,
* not a sign that the data are poor.
''',
    "openmacro": '''mata:
    m = 0.10; theta = 0.75; lam = 0.60; sigma = 0.50
    a = theta*lam*sigma
    eta = (-a + sqrt(a^2 + 4*a))/(2*a)
    abs(a*eta^2 + a*eta - 1)              // the quadratic residual
    1 + eta                               // the overshoot factor
    rate = theta*lam*(1 + eta)
    t = rangen(0, 40, 2001)
    decay = exp(-rate :* t)
    p = m :* (1 :- decay)
    e = m :+ eta*m :* decay
    // the path must satisfy BOTH equations, with the EXACT derivatives
    max(abs(m*rate :* decay - theta*lam :* (e - p)))
    max(abs(-eta*m*rate :* decay - (p :- m) :/ sigma))

    A = (2.5, 0.8, 1.4 \\ 0.4, 2.2, 1.1)
    X = (400 \\ 120 \\ 260); M = (150 \\ 380 \\ 240); V = (3000 \\ 2400)
    content = A * (X - M)
    ab = (V :/ sum(V)) :/ mean(V :/ sum(V))
    sum((content :> 0) :== (ab :> 1))     // the sign test
    100*mean(abs(content :/ V))           // the missing-trade magnitude
end
''',
}


def code(topic: str = "gravity") -> dict:
    """Python, R and Stata for the model on screen, keyed by language as the UI expects."""
    key = str(topic)
    out = {}
    for label, bank, mark in (("Python", _PY, "#"), ("R", _R, "#"), ("Stata", _STATA, "*")):
        if key in bank:
            out[label] = bank[key]
            continue
        nearest = next((k for k in ("gravity", "advantage", "elasticities", "openmacro")
                        if k in bank), None)
        out[label] = (f"{mark} No {label} example is written for '{topic}'; the nearest one "
                      f"follows.\n" + bank[nearest]) if nearest else ""
    return out
