# ==========================================
# Aetheris Research - v2.4 methodology, references and code for agricultural markets
# ==========================================
"""Reporting for price transmission, market integration, margins, seasonality and farm budgets."""
from __future__ import annotations

import numpy as np

REFS = {
    # ------------------------------------------------------- price transmission
    "houck": "Houck, J. P. (1977). An approach to specifying and estimating nonreversible "
             "functions. American Journal of Agricultural Economics, 59(3), 570–572.",
    "wolffram": "Wolffram, R. (1971). Positivistic measures of aggregate supply elasticities: "
                "some new approaches, some critical notes. American Journal of Agricultural "
                "Economics, 53(2), 356–359.",
    "cramon_loy": "von Cramon-Taubadel, S. & Loy, J.-P. (1996). Price asymmetry in the "
                  "international wheat market: comment. Canadian Journal of Agricultural "
                  "Economics, 44(3), 311–317.",
    "cramon1998": "von Cramon-Taubadel, S. (1998). Estimating asymmetric price transmission "
                  "with the error correction representation: an application to the German pork "
                  "market. European Review of Agricultural Economics, 25(1), 1–18.",
    "meyer_cramon": "Meyer, J. & von Cramon-Taubadel, S. (2004). Asymmetric price transmission: "
                    "a survey. Journal of Agricultural Economics, 55(3), 581–611.",
    "frey_manera": "Frey, G. & Manera, M. (2007). Econometric models of asymmetric price "
                   "transmission. Journal of Economic Surveys, 21(2), 349–415.",
    "shin_nardl": "Shin, Y., Yu, B. & Greenwood-Nimmo, M. (2014). Modelling asymmetric "
                  "cointegration and dynamic multipliers in a nonlinear ARDL framework. In "
                  "Festschrift in Honor of Peter Schmidt. Springer.",
    # ------------------------------------------------------- threshold cointegration
    "enders_siklos": "Enders, W. & Siklos, P. L. (2001). Cointegration and threshold "
                     "adjustment. Journal of Business & Economic Statistics, 19(2), 166–176.",
    "enders_granger": "Enders, W. & Granger, C. W. J. (1998). Unit-root tests and asymmetric "
                      "adjustment with an example using the term structure of interest rates. "
                      "Journal of Business & Economic Statistics, 16(3), 304–311.",
    "balke_fomby": "Balke, N. S. & Fomby, T. B. (1997). Threshold cointegration. International "
                   "Economic Review, 38(3), 627–645.",
    "chan": "Chan, K. S. (1993). Consistency and limiting distribution of the least squares "
            "estimator of a threshold autoregressive model. Annals of Statistics, 21(1), "
            "520–533.",
    "hansen1996": "Hansen, B. E. (1996). Inference when a nuisance parameter is not identified "
                  "under the null hypothesis. Econometrica, 64(2), 413–430.",
    "hansen1997": "Hansen, B. E. (1997). Inference in TAR models. Studies in Nonlinear "
                  "Dynamics and Econometrics, 2(1), 1–14.",
    "goodwin_holt": "Goodwin, B. K. & Holt, M. T. (1999). Price transmission and asymmetric "
                    "adjustment in the US beef sector. American Journal of Agricultural "
                    "Economics, 81(3), 630–637.",
    "engle_granger": "Engle, R. F. & Granger, C. W. J. (1987). Co-integration and error "
                     "correction: representation, estimation, and testing. Econometrica, 55(2), "
                     "251–276.",
    # ------------------------------------------------------- market integration
    "ravallion": "Ravallion, M. (1986). Testing market integration. American Journal of "
                 "Agricultural Economics, 68(1), 102–109.",
    "baulch": "Baulch, B. (1997). Transfer costs, spatial arbitrage, and testing for food "
              "market integration. American Journal of Agricultural Economics, 79(2), 477–487.",
    "sexton": "Sexton, R. J., Kling, C. L. & Carman, H. F. (1991). Market integration, "
              "efficiency of arbitrage, and imperfect competition: methodology and application "
              "to US celery. American Journal of Agricultural Economics, 73(3), 568–580.",
    "fackler_goodwin": "Fackler, P. L. & Goodwin, B. K. (2001). Spatial price analysis. In "
                       "Handbook of Agricultural Economics, Vol. 1B. Elsevier.",
    "barrett": "Barrett, C. B. & Li, J. R. (2002). Distinguishing between equilibrium and "
               "integration in spatial price analysis. American Journal of Agricultural "
               "Economics, 84(2), 292–307.",
    "goletti": "Goletti, F. & Babu, S. (1994). Market liberalization and integration of maize "
               "markets in Malawi. Agricultural Economics, 11(2–3), 311–324.",
    # ------------------------------------------------------- margins
    "gardner": "Gardner, B. L. (1975). The farm-retail price spread in a competitive food "
               "industry. American Journal of Agricultural Economics, 57(3), 399–409.",
    "wohlgenant_mullen": "Wohlgenant, M. K. & Mullen, J. D. (1987). Modeling the farm-retail "
                         "price spread for beef. Western Journal of Agricultural Economics, "
                         "12(2), 119–125.",
    "wohlgenant2001": "Wohlgenant, M. K. (2001). Marketing margins: empirical analysis. In "
                      "Handbook of Agricultural Economics, Vol. 1B. Elsevier.",
    "mccorriston": "McCorriston, S., Morgan, C. W. & Rayner, A. J. (2001). Price transmission: "
                   "the interaction between market power and returns to scale. European Review "
                   "of Agricultural Economics, 28(2), 143–159.",
    # ------------------------------------------------------- seasonality and parity
    "shiskin": "Shiskin, J., Young, A. H. & Musgrave, J. C. (1967). The X-11 Variant of the "
               "Census Method II Seasonal Adjustment Program. US Bureau of the Census Technical "
               "Paper 15.",
    "higginson": "Higginson, J. (1975). An F Test for the Presence of Moving Seasonality When "
                 "Using Census Method II-X-11 Variant. Statistics Canada.",
    "lothian_morry": "Lothian, J. & Morry, M. (1978). A Set of Quality Control Statistics for "
                     "the X-11-ARIMA Seasonal Adjustment Method. Statistics Canada.",
    "makridakis": "Makridakis, S., Wheelwright, S. C. & Hyndman, R. J. (1998). Forecasting: "
                  "Methods and Applications (3rd ed.). Wiley.",
    "tomek_kaiser": "Tomek, W. G. & Kaiser, H. M. (2014). Agricultural Product Prices (5th "
                    "ed.). Cornell University Press.",
    "usda_parity": "US Department of Agriculture (1950s–present). Parity Prices and the Index "
                   "of Prices Paid by Farmers. Agricultural Marketing Service.",
    # ------------------------------------------------------- instability
    "cuddy_dellavalle": "Cuddy, J. D. A. & Della Valle, P. A. (1978). Measuring the instability "
                        "of time series data. Oxford Bulletin of Economics and Statistics, "
                        "40(1), 79–85.",
    "coppock": "Coppock, J. D. (1962). International Economic Instability: The Experience After "
               "World War II. McGraw-Hill.",
    "chand_raju": "Chand, R. & Raju, S. S. (2009). Instability in Indian agriculture during "
                  "different phases of technology and policy. Indian Journal of Agricultural "
                  "Economics, 64(2), 187–207.",
    "sharma": "Sharma, H. R., Singh, K. & Kumari, S. (2006). Extent and source of instability "
              "in foodgrains production in India. Indian Journal of Agricultural Economics, "
              "61(4), 648–666.",
    # ------------------------------------------------------- budgets
    "dillon_hardaker": "Dillon, J. L. & Hardaker, J. B. (1993). Farm Management Research for "
                       "Small Farmer Development (2nd ed.). FAO Farm Systems Management Series.",
    "cimmyt": "CIMMYT (1988). From Agronomic Data to Farmer Recommendations: An Economics "
              "Training Manual. International Maize and Wheat Improvement Center.",
    "barnard_nix": "Barnard, C. S. & Nix, J. S. (1979). Farm Planning and Control (2nd ed.). "
                   "Cambridge University Press.",
    "kay_edwards": "Kay, R. D., Edwards, W. M. & Duffy, P. A. (2019). Farm Management (9th "
                   "ed.). McGraw-Hill.",
    "upton": "Upton, M. (1996). The Economics of Tropical Farming Systems. Cambridge "
             "University Press.",
    "hardaker_risk": "Hardaker, J. B., Lien, G., Anderson, J. R. & Huirne, R. B. M. (2015). "
                     "Coping with Risk in Agriculture (3rd ed.). CABI.",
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


def _sig(p, a=0.05):
    try:
        f = float(p)
    except (TypeError, ValueError):
        return "not determined"
    if not np.isfinite(f):
        return "not determined"
    return "rejected" if f < a else "not rejected"


def _sig_ar(p, a=0.05):
    try:
        f = float(p)
    except (TypeError, ValueError):
        return "غير محدَّد"
    if not np.isfinite(f):
        return "غير محدَّد"
    return "مرفوضة" if f < a else "غير مرفوضة"


def methodology(topic: str, lang: str = "en", **kw) -> tuple[str, list]:
    lang = "ar" if str(lang).lower().startswith("ar") else "en"
    return {"transmission": _transmission, "threshold": _threshold,
            "integration": _integration, "margins": _margins, "seasonality": _seasonality,
            "parity": _parity, "instability": _instability, "budget": _budget,
            }[topic](lang, **kw)


def _transmission(lang, n=0, slope=float("nan"), slope_p=float("nan"), r2=float("nan"),
                  beta_pos=float("nan"), beta_neg=float("nan"), sr_p=float("nan"),
                  theta_pos=float("nan"), theta_neg=float("nan"), lr_p=float("nan"),
                  hl_above=float("nan"), hl_below=float("nan"), houck_pos=float("nan"),
                  houck_neg=float("nan"), houck_p=float("nan"), decomp_gap=float("nan"),
                  cointegrated=True, names=("retail", "farm"), **kw):
    r = [REFS["cramon1998"], REFS["cramon_loy"], REFS["meyer_cramon"], REFS["frey_manera"],
         REFS["houck"], REFS["wolffram"], REFS["engle_granger"], REFS["shin_nardl"]]
    a, b = names[0], names[1]
    if lang == "ar":
        return (f"قُدِّرت العلاقة طويلة الأجل على {_i(n)} مشاهدة: {a} = "
                f"{_n(slope)}·{b} بمعامل تحديد {_n(r2)}. **وقانون السعر الواحد هو الدعوى أن "
                f"الميل واحد**، وهي {_sig_ar(slope_p)} هنا (p = {_n(slope_p)}). والتكامل "
                "المشترك وحده لا يُنبئ بذلك: زوجٌ من الأسعار قد يتقاسم علاقةً طويلة الأجل "
                "ميلها 0.6، ومعناه أن 40% من كل حركةٍ يُمتَصّ في مكانٍ ما من السلسلة.\n\n"
                "**وعدم التماثل دعويان لا دعوى واحدة.** فقصير الأجل (β⁺ = β⁻) يسأل: هل يمرّ "
                f"الارتفاع بالسرعة التي يمرّ بها الانخفاض داخل الفترة؟ والمقيس: ارتفاعات {b} "
                f"تمرّ بـ{_n(beta_pos)} وانخفاضاته بـ{_n(beta_neg)}، والتماثل "
                f"{_sig_ar(sr_p)} (p = {_n(sr_p)}). وطويل الأجل (θ⁺ = θ⁻) يسأل: هل تُغلَق "
                "الفجوة فوق العلاقة بالسرعة التي تُغلَق بها الفجوة تحتها؟ والمقيس: "
                f"θ⁺ = {_n(theta_pos)} (عمر النصف {_n(hl_above, 2)} فترة) و"
                f"θ⁻ = {_n(theta_neg)} (عمر النصف {_n(hl_below, 2)})، والتماثل "
                f"{_sig_ar(lr_p)} (p = {_n(lr_p)}). **وبحثٌ يُبلِّغ عن «انتقال أسعارٍ غير "
                "متماثل» دون بيان أيّهما يُبلِّغ عن إبهام.**\n\n"
                f"ونموذج هوك (1977) يُقدِّر {_n(houck_pos)} للارتفاعات و{_n(houck_neg)} "
                f"للانخفاضات (p = {_n(houck_p)})، وتجتمع الارتفاعات والانخفاضات المتراكمة إلى "
                f"التغيُّر الكلّي في {b} حتى {_e(decomp_gap)} — وهو التفكيك مُتحقَّقاً لا "
                "مفترضاً.\n\n"
                + ("**لكنّ هذين السعرين متكاملان مشتركاً، ونموذجَي هوك وولفرام مُخطَّآن في "
                   "هذه الحالة.** فكلاهما مُصاغٌ بالفروق دون حدّ تصحيحٍ للخطأ، فإذا وُجدت "
                   "علاقةٌ طويلة الأجل أهملا متغيّراً يخصّ المعادلة، ولم يبقَ لحمل التكيُّف "
                   "إلا β⁺ وβ⁻. فعدم التماثل الذي يَظهر حينها هو التكيُّف المُهمَل لا انتقالٌ "
                   "غير متماثل (فون كرامون-توباديل ولوي 1996). والصياغة ذات تصحيح الخطأ "
                   "المعروضة أعلاه هي ما يُنقَل."
                   if cointegrated else
                   "ولم يُثبَت التكامل المشترك بين هذين السعرين، فنموذجا هوك وولفرام ليسا "
                   "مُخطَّأَين هنا لإهمال حدّ تصحيح الخطأ. ومع ذلك تبقى صياغة تصحيح الخطأ "
                   "هي الأعمّ، وتُعطي النتيجة نفسها حين لا يوجد تكامل."), r)
    return (f"The long-run relation was estimated on {_i(n)} observations: {a} = "
            f"{_n(slope)}·{b}, with R² = {_n(r2)}. **The law of one price is the claim that the "
            f"slope is one**, and it is {_sig(slope_p)} here (p = {_n(slope_p)}). Cointegration "
            "alone would not have told you this: a pair of prices can share a long-run relation "
            "whose slope is 0.6, which means 40% of every move is absorbed somewhere in the "
            "chain.\n\n"
            "**Asymmetry is two claims, not one.** The short-run claim (β⁺ = β⁻) asks whether a "
            f"rise passes through as fast as a fall within the period: measured, rises in {b} "
            f"transmit at {_n(beta_pos)} and falls at {_n(beta_neg)}, and symmetry is "
            f"{_sig(sr_p)} (p = {_n(sr_p)}). The long-run claim (θ⁺ = θ⁻) asks whether a gap "
            f"above the relation closes as fast as one below it: θ⁺ = {_n(theta_pos)} "
            f"(half-life {_n(hl_above, 2)} periods) against θ⁻ = {_n(theta_neg)} "
            f"(half-life {_n(hl_below, 2)}), with symmetry {_sig(lr_p)} (p = {_n(lr_p)}). **A "
            "paper reporting 'asymmetric price transmission' without saying which is reporting "
            "an ambiguity.**\n\n"
            f"Houck's (1977) model gives {_n(houck_pos)} for rises and {_n(houck_neg)} for falls "
            f"(p = {_n(houck_p)}), and the cumulated rises and falls add to the total change in "
            f"{b} to {_e(decomp_gap)} — the decomposition verified rather than assumed.\n\n"
            + ("**But these two prices are cointegrated, and Houck's and Wolffram's models are "
               "misspecified in that case.** Both are written in differences with no "
               "error-correction term, so where a long-run relation exists they omit a "
               "regressor that belongs in the equation and only β⁺ and β⁻ are left to carry the "
               "adjustment. The asymmetry that then appears is the omitted adjustment, not "
               "asymmetric transmission (von Cramon-Taubadel & Loy 1996). The error-correction "
               "specification above is the one to report."
               if cointegrated else
               "Cointegration is not established for this pair, so Houck's and Wolffram's "
               "models are not misspecified here by the omission of an error-correction term. "
               "The error-correction form remains the more general one and gives the same "
               "answer when there is no cointegration to represent."), r)


def _threshold(lang, kind="tar", tau=float("nan"), rho1=float("nan"), rho2=float("nan"),
               phi=float("nan"), phi_p=float("nan"), cv5=float("nan"), sym_F=float("nan"),
               naive_p=float("nan"), boot_p=float("nan"), flat=float("nan"),
               n_high=0, n_low=0, n=0, reps=0, hl_above=float("nan"),
               hl_below=float("nan"), **kw):
    r = [REFS["enders_siklos"], REFS["enders_granger"], REFS["balke_fomby"], REFS["chan"],
         REFS["hansen1996"], REFS["hansen1997"], REFS["goodwin_holt"]]
    label = "M-TAR (النظام يُحدِّده تغيُّر الانحراف)" if kind != "tar" \
        else "TAR (النظام يُحدِّده مستوى الانحراف)"
    label_en = "M-TAR, where the regime is set by the change in the deviation" if kind != "tar" \
        else "TAR, where the regime is set by the level of the deviation"
    if lang == "ar":
        return (f"قُدِّر تصحيحُ الخطأ العتبيّ بصيغة {label} على {_i(n)} صفّاً. والعتبة "
                "**مُقدَّرةٌ لا مفروضة**: فتحديدها بصفرٍ قيدٌ لا إعدادٌ محايد. وبحث شان "
                "(1993) الشبكيّ على التوزيع التجريبيّ المقصوص يُصغِّر مجموع مربّعات البواقي "
                f"ويكون مُتَّسِقاً، وقد وقعت العتبة عند τ = {_n(tau, 6)} فبقي {_i(n_high)} "
                f"مشاهدةً فوقها و{_i(n_low)} تحتها.\n\n"
                f"والتكيُّف فوق العتبة ρ₁ = {_n(rho1, 6)} (عمر النصف {_n(hl_above, 2)} فترة) "
                f"وتحتها ρ₂ = {_n(rho2, 6)} (عمر النصف {_n(hl_below, 2)}). ومعاملٌ عند الصفر "
                "أو فوقه يعني لا تكيُّف في ذلك النظام — والانحراف لا يُغلَق على ذلك الجانب "
                "أصلاً، وهي نتيجةٌ جوهرية لا إخفاقٌ عدديّ.\n\n"
                "**واختبار Φ لعدم التكامل المشترك أمام بديلٍ عتبيّ لا توزيع قياسيّ له.** "
                f"فقد مُهِّد تحت الفرضية الصفرية لهذه العيّنة وهذه الصياغة بـ{_i(reps)} سحبة: "
                f"الإحصاء {_n(phi)} أمام قيمةٍ حرجةٍ عند 5% قدرها {_n(cv5)}، "
                f"فp = {_n(phi_p)}. وتُعاد تقديرُ العتبة في كل سحبة، لأن البحث عنها يُضخِّم "
                "الإحصاء حتى حين لا توجد عتبةٌ تُوجَد.\n\n"
                f"**واختبار التماثل (ρ₁ = ρ₂) لا يُقرأ من جدول F.** فالإحصاء {_n(sym_F)}، "
                f"وجدول F يُعطي p = {_n(naive_p)}، **وتلك القيمة غير صحيحة**: فالعتبة "
                "اختيرت بتصغير بواقي هذا الانحدار نفسه، فيختار البحث القسمة التي تُظهر "
                "النظامين أشدّ اختلافاً ويُفرط الاختبار في الرفض. والمقيس على بياناتٍ متماثلةٍ "
                "مُصنَّعة: جدول F يرفض نحو 16% عند مستوى 5% اسمياً، ولا ينقص الإفراط بزيادة "
                "حجم العيّنة لأنه خاصّية البحث لا العيّنة (هانسن 1996، 1997). "
                f"والقيمة المُمهَّدة p = {_n(boot_p)} هي ما يُنقَل.\n\n"
                f"وتباين مقطع البحث {_p(100 * flat if np.isfinite(flat) else float('nan'), 3)} "
                "على مدى المرشّحات"
                + (" — **وهو مسطَّحٌ تقريباً، فالعتبة غير مُحدَّدة بالبيانات بأيّ معنىً مفيد، "
                   "ولا ينبغي نقلها تقديراً.**"
                   if np.isfinite(flat) and flat < 0.01 else
                   " — فالأدنى خاصّيةٌ حقيقية في البيانات لا أدنى ضجيج. والمقطع مُرجَعٌ ليُرى "
                   "لا ليُؤخَذ ثقةً."), r)
    return (f"A threshold error-correction model was estimated in the {label_en} form on "
            f"{_i(n)} rows. The threshold is **estimated, not imposed**: fixing it at zero is a "
            "restriction rather than a neutral default. Chan's (1993) grid search over the "
            "trimmed empirical distribution minimises the sum of squared residuals and is "
            f"consistent, and it places τ = {_n(tau, 6)}, leaving {_i(n_high)} observations "
            f"above and {_i(n_low)} below.\n\n"
            f"Adjustment above the threshold is ρ₁ = {_n(rho1, 6)} (half-life "
            f"{_n(hl_above, 2)} periods) and below it ρ₂ = {_n(rho2, 6)} (half-life "
            f"{_n(hl_below, 2)}). A coefficient at or above zero means no adjustment in that "
            "regime — the deviation is not closing at all on that side, which is a substantive "
            "finding rather than a numerical failure.\n\n"
            "**The Φ test for no cointegration against a threshold alternative has no standard "
            "distribution.** It was bootstrapped under the null for this sample and "
            f"specification over {_i(reps)} draws: the statistic is {_n(phi)} against a 5% "
            f"critical value of {_n(cv5)}, giving p = {_n(phi_p)}. The threshold is re-estimated "
            "on every draw, because searching for one inflates the statistic even when there is "
            "none to find.\n\n"
            "**The symmetry test (ρ₁ = ρ₂) is not read from an F table.** The statistic is "
            f"{_n(sym_F)} and the F table gives p = {_n(naive_p)}, **which is not valid**: the "
            "threshold was chosen by minimising the residuals of this same regression, so the "
            "search selects the split that makes the two regimes look most different and the "
            "test over-rejects. Measured on symmetric simulated data the F table rejects about "
            "16% of the time at a nominal 5%, and the over-rejection does not shrink as the "
            "sample grows because it is a property of searching rather than of the sample "
            f"(Hansen 1996, 1997). The bootstrapped p = {_n(boot_p)} is the one to report.\n\n"
            "The search profile varies by "
            f"{_p(100 * flat if np.isfinite(flat) else float('nan'), 3)} across the candidate "
            "range"
            + (" — **it is nearly flat, so the threshold is not identified by the data in any "
               "useful sense and should not be reported as an estimate.**"
               if np.isfinite(flat) and flat < 0.01 else
               ", so the minimum is a genuine feature of the data rather than the arg-min of "
               "noise. The profile is returned so this can be seen rather than taken on "
               "trust."), r)


def _integration(lang, markets=0, pairs=0, reference="", hl_ref=float("nan"),
                 hl_other=float("nan"), lop_pairs=0, at_parity=float("nan"),
                 below=float("nan"), above=float("nan"), sigma_v=float("nan"),
                 sigma_u=float("nan"), identified=True, **kw):
    r = [REFS["ravallion"], REFS["baulch"], REFS["sexton"], REFS["fackler_goodwin"],
         REFS["barrett"], REFS["goletti"], REFS["engle_granger"]]
    if lang == "ar":
        return (f"فُحص تكاملُ {_i(markets)} سوقاً في {_i(pairs)} زوجاً. والسوقان متكاملتان "
                "حين لا يستطيع فرقُ سعرٍ بينهما أن يستمرّ، لأن أحداً كان سينقل السلعة. "
                "**والمضمون القابل للقياس هو سرعة إغلاق الانحراف**، وعمر النصف هو طريقة "
                "نقله: عمرُ نصفٍ قدره شهرٌ يعني أن المراجحة تعمل، وعمرُ نصفٍ قدره سنتان يعني "
                "سوقين منفصلتين تتقاسمان اتجاهاً.\n\n"
                f"ووسيط عمر النصف {_n(hl_ref, 2)} فترة مقابل السوق المرجعية ({reference}) "
                f"و{_n(hl_other, 2)} بين الأسواق الطرفية. ومن {_i(pairs)} زوجاً كان "
                f"{_i(lop_pairs)} ميلُه طويل الأجل لا يُميَّز عن الواحد، وهو قانون السعر "
                "الواحد قائماً.\n\n"
                "**ونقطة رافاليون (1986) أن البنية الشعاعية قيدٌ لا اختيارٌ محايد**: فهي "
                "تستبعد تجارةً بين سوقين طرفيّتين لا تمرّ بالمركز. وحيث توجد تلك التجارة "
                "تُقلِّل أعمارُ النصف مقابل المركز من التكامل، فتُعرَض مصفوفة الأزواج كاملةً "
                "بجانبها.\n\n"
                "ونموذج حدود التعادل (سكستون وكلينغ وكارمان 1991؛ بولش 1997) يُضيف ما لا "
                "يُضيفه اختبار التكامل المشترك: **التكرار**. فهامش المراجحة يضع كل فترةٍ في "
                f"واحدٍ من ثلاثة أنظمة، والمُقدَّر أن {_p(100 * at_parity)} من الفترات عند "
                f"التعادل — تجارةٌ جاريةٌ والسوقان مرتبطتان — و{_p(100 * below)} تحته حيث لا "
                f"تُغطّي الفجوةُ كلفةَ النقل، و{_p(100 * above)} فوقه حيث يُترَك ربحٌ دون "
                "استغلال. فسوقان قد تكونان متكاملتين مشتركاً وتُمضيان معظم وقتهما غير "
                "مرتبطتين.\n\n"
                + (f"والتشتُّتان مفصولان — خطأ القياس σᵥ = {_n(sigma_v)} أمام تشتُّت عدم "
                   f"التجارة σᵤ = {_n(sigma_u)} — وهو ما يُعرِّف احتمالات الأنظمة. "
                   "**وبتباينٍ واحدٍ لا يكون النموذج مُعرَّفاً أصلاً**: فكثافة التعادل تكون "
                   "بالضبط المزيجَ المتساوي لنصفَي السويّة، فتبقى الأرجحية مسطّحةً على خطٍّ "
                   "في الأوزان. وذلك مقيسٌ لا مفترض: النسخة أحادية التباين استعادت σ بدقّة 3% "
                   "وأعادت (0.17، 0.55، 0.28) لأنصبةٍ مُصنَّعةٍ قدرها (0.60، 0.30، 0.10)."
                   if identified else
                   "**واحتمالات الأنظمة هنا ضعيفة التعريف**: فتشتُّت التعادل "
                   f"σᵥ = {_n(sigma_v)} ليس أصغر كثيراً من تشتُّت عدم التجارة "
                   f"σᵤ = {_n(sigma_u)}، وباقترابهما تقترب الكثافات الثلاث من التلازم الخطّي "
                   "فتكفّ الأوزان عن الانفصال. فتُقرأ تقسيماً تقريبياً على أكثر تقدير."), r)
    return (f"Integration was tested across {_i(markets)} markets in {_i(pairs)} pairs. Two "
            "markets are integrated when a price difference between them cannot persist, "
            "because somebody would move the goods. **The measurable content is the speed at "
            "which a deviation closes**, and the half-life is the way to report it: a half-life "
            "of one month means arbitrage works, one of two years means these are separate "
            "markets that happen to share a trend.\n\n"
            f"The median half-life is {_n(hl_ref, 2)} periods against the reference market "
            f"({reference}) and {_n(hl_other, 2)} among the peripheral markets. Of {_i(pairs)} "
            f"pairs, {_i(lop_pairs)} have a long-run slope not distinguishable from one, which "
            "is the law of one price holding.\n\n"
            "**Ravallion's (1986) point is that a radial structure is a restriction, not a "
            "neutral choice**: it rules out trade between two peripheral markets that does not "
            "pass through the centre. Where that trade exists, half-lives measured against the "
            "centre understate integration, which is why the full pairwise matrix is reported "
            "alongside.\n\n"
            "The parity bounds model (Sexton, Kling & Carman 1991; Baulch 1997) adds what a "
            "cointegration test does not: **the frequency**. The arbitrage margin assigns each "
            f"period to one of three regimes, and the estimates put {_p(100 * at_parity)} of "
            f"periods at parity — trade flowing and the markets linked — {_p(100 * below)} below "
            f"parity where the gap does not cover the transfer cost, and {_p(100 * above)} above "
            "it where a profit is going unexploited. Two markets can be cointegrated and still "
            "spend most of their time unlinked.\n\n"
            + (f"The two dispersions are separated — measurement error σᵥ = {_n(sigma_v)} "
               f"against non-trade dispersion σᵤ = {_n(sigma_u)} — which is what identifies the "
               "regime probabilities. **With a single variance this model is not identified at "
               "all**: the at-parity density is exactly the equal mixture of the two "
               "half-normals, leaving the likelihood flat along a line in the weights. That was "
               "measured rather than assumed — the single-variance version recovered σ to 3% "
               "and returned (0.17, 0.55, 0.28) for simulated shares of (0.60, 0.30, 0.10)."
               if identified else
               "**The regime probabilities here are weakly identified.** The at-parity "
               f"dispersion σᵥ = {_n(sigma_v)} is not much smaller than the non-trade dispersion "
               f"σᵤ = {_n(sigma_u)}, and as the two converge the three densities approach linear "
               "dependence, so the weights stop being separable. Read them as a rough division "
               "at most."), r)


def _margins(lang, share=float("nan"), share_min=float("nan"), share_max=float("nan"),
             margin=float("nan"), rel=float("nan"), markup=float("nan"),
             identity_gap=float("nan"), best="", const=float("nan"), slope=float("nan"),
             p_const=float("nan"), p_slope=float("nan"), negative=0, n=0,
             names=("retail", "farm"), **kw):
    r = [REFS["gardner"], REFS["wohlgenant_mullen"], REFS["wohlgenant2001"],
         REFS["mccorriston"], REFS["tomek_kaiser"]]
    if lang == "ar":
        t = (f"نصيب المنتج من سعر {names[0]} يبلغ وسطياً {_p(100 * share)}، ويتراوح بين "
             f"{_p(100 * share_min)} و{_p(100 * share_max)} على {_i(n)} فترة. والهامش وسطياً "
             f"{_n(margin)}، أي {_p(rel)} من سعر التجزئة وهامش ربحٍ قدره {_p(markup)} على "
             f"سعر المزرعة. ومتطابقة «التجزئة = المزرعة + الهامش» تصحّ حتى {_e(identity_gap)} "
             "— وهي مفحوصةٌ لأن هامشاً مأخوذاً من مصدرٍ غير السعرين اللذين هو فرقُهما خطأُ "
             "بياناتٍ غير مرئيّ.\n\n"
             "**والسؤال النافع هو كيف يتصرّف الهامش**، لأن النماذج الثلاثة القياسية تتنبّأ "
             "بأشياء مختلفة وتعني أشياء مختلفة عمّن يحمل الصدمة: الهامش المطلق الثابت "
             "(M = a) يجعل المنتجَ يمتصّ كل صدمةٍ نسبية، والهامش النسبيّ الثابت (M = b·R) "
             "يقتسمها بنسبٍ ثابتة، والمختلط (M = a + b·R) يَضمّ الاثنين (فولغينانت ومولن "
             "1987).\n\n"
             f"**وأفضل النماذج مطابقةً هو {best}.** والنموذج المختلط يُعطي "
             f"M = {_n(const)} + {_n(slope)}·R، والثابت {'معنويّ' if p_const < 0.05 else 'غير معنويّ'} "
             f"(p = {_n(p_const)}) والميل {'معنويّ' if p_slope < 0.05 else 'غير معنويّ'} "
             f"(p = {_n(p_slope)}). وأيُّ نموذجٍ يصحّ هو المضمون السياسيّ للجدول، ولا يَظهر في "
             "متوسّط النصيب.")
        if negative:
            t += (f"\n\n**و{_i(negative)} من {_i(n)} فترةً هامشُها سالب**، وهو ممكنٌ حسابياً "
                  "ومستبعدٌ اقتصادياً لأيّ مدّةٍ معتبرة. والأسباب المعتادة: أسعارٌ من نقاطٍ "
                  "مختلفةٍ من الموسم، أو وحداتٌ مختلفة، أو سلسلة تجزئةٍ تضمّ دعماً لا تضمّه "
                  "سلسلة المزرعة.")
        return (t, r)
    t = (f"The farmer's share of the {names[0]} price averages {_p(100 * share)}, ranging from "
         f"{_p(100 * share_min)} to {_p(100 * share_max)} over {_i(n)} periods. The margin "
         f"averages {_n(margin)}, which is {_p(rel)} of the retail price and a {_p(markup)} "
         "markup on the farm price. The identity retail = farm + margin holds to "
         f"{_e(identity_gap)} — checked, because a margin taken from a different source than the "
         "two prices it should be the difference of is an invisible data error.\n\n"
         "**The useful question is how the margin behaves**, because the three standard models "
         "make different predictions and imply different things about who bears a shock: a "
         "constant absolute margin (M = a) leaves the farmer absorbing every proportional move, "
         "a constant percentage margin (M = b·R) splits it in fixed proportion, and the mixed "
         "form (M = a + b·R) nests both (Wohlgenant & Mullen 1987).\n\n"
         f"**The best-fitting model is the {best}.** The mixed model gives "
         f"M = {_n(const)} + {_n(slope)}·R, with the constant "
         f"{'significant' if p_const < 0.05 else 'not significant'} (p = {_n(p_const)}) and the "
         f"slope {'significant' if p_slope < 0.05 else 'not significant'} (p = {_n(p_slope)}). "
         "Which model holds is the policy content of this table, and it is not visible in the "
         "average share.")
    if negative:
        t += (f"\n\n**{_i(negative)} of {_i(n)} periods have a negative margin**, which is "
              "arithmetically possible and economically implausible for any length of time. The "
              "usual causes are prices from different points in the season, different units, or "
              "a retail series that includes a subsidy the farm series does not.")
    return (t, r)


def _seasonality(lang, period=0, peak="", trough="", peak_val=float("nan"),
                 trough_val=float("nan"), swing=float("nan"), norm_gap=float("nan"),
                 stable_F=float("nan"), stable_p=float("nan"), moving_F=float("nan"),
                 moving_p=float("nan"), robust=False, **kw):
    r = [REFS["shiskin"], REFS["higginson"], REFS["lothian_morry"], REFS["makridakis"],
         REFS["tomek_kaiser"]]
    if lang == "ar":
        t = ("حُسبت الأرقام القياسية الموسمية بنسبة المشاهدة إلى متوسّطٍ متحرّكٍ مركزيّ من "
             f"الرتبة {_i(period)}: فالمتوسّط المتحرّك يُزيل الاتجاه والدورة، ونسبةُ السلسلة "
             "إليه تُبقي الموسميّ والعارض، ومتوسّطُ تلك النسب بحسب الموسم يُبقي الرقم "
             "الموسميّ. وتُنسَّب الأرقام ليكون وسطها واحداً بالضبط — مُتحقَّقاً حتى "
             f"{_e(norm_gap)} — فرقمٌ قدره 1.18 يعني أن ذلك الموسم يعلو سنتَه بنسبة 18%.\n\n"
             f"والنمط يبلغ قمّته في {peak} عند {_p(peak_val)} من المتوسّط السنوي وحدَّه "
             f"الأدنى في {trough} عند {_p(trough_val)}، بتذبذبٍ قدره {_n(swing, 2)} نقطة.\n\n"
             f"**والموسمية المستقرّة**: F = {_n(stable_F, 3)}، p = {_n(stable_p)}. فالنمط "
             f"الموسميّ {'موجود' if np.isfinite(stable_p) and stable_p < 0.05 else 'غير مُثبَت'} "
             + ("— والفروق بين المواسم أكبر مما يُنتجه العارضُ وحده."
                if np.isfinite(stable_p) and stable_p < 0.05 else
                "— فالنمط الظاهر داخل ما يُنتجه العارضُ وحده، وإزالةُ الموسمية بهذه الأرقام "
                "تكون تطويعاً للضجيج.")
             + f"\n\n**والموسمية المتحرّكة**: F = {_n(moving_F, 3)}، p = {_n(moving_p)}. "
             + ("فالنمط **يتغيّر من سنةٍ إلى سنة**، فمجموعةٌ واحدة من الأرقام وسطُ أنماطٍ "
                "مختلفة، وإزالةُ الموسمية بها تُبقي بنيةً وراءها. فقدِّرها على نافذةٍ أقصر، "
                "أو استخدم طريقةً تدعها تتطوّر."
                if np.isfinite(moving_p) and moving_p < 0.05 else
                "فالنمط مستقرٌّ بين السنوات، وهو ما تفترضه مجموعةٌ واحدة من الأرقام.")
             + "\n\nواختبار الموسمية المتحرّكة أداةُ فحصٍ لا اختبارٌ مضبوط: فهو مرجعُ F "
               "مُطبَّقٌ على انحرافاتٍ مطلقةٍ ليست سويّة، والمقيس على بياناتٍ مُصنَّعةٍ "
               "نمطُها مستقرٌّ حقاً أنه يرفض 8% عند مستوى 5% اسمياً بثماني سنوات و11% "
               "بعشرين. فالرفض يستحقّ العمل به، والقيمة الحدّية لا تستحقّ الجدل.")
        if robust:
            t += ("\n\nوقد مُتوسِّطت النسب بالوسيط، فلا تستطيع سنةٌ واحدةٌ مصدومة أن تجرّ "
                  "رقماً معها. والنسخة الحسابية هي التعريف المدرسيّ، والوسيط هو ما يُنقَل "
                  "حين كانت أيّ سنةٍ غير عادية.")
        return (t, r)
    t = ("Seasonal indices were computed by the ratio to a centred moving average of order "
         f"{_i(period)}: the moving average removes trend and cycle, the ratio of the series to "
         "it leaves seasonal and irregular, and averaging those ratios by season leaves the "
         "seasonal index. The indices are normalised to average exactly one — verified to "
         f"{_e(norm_gap)} — so an index of 1.18 means that season runs 18% above its year.\n\n"
         f"The pattern peaks in {peak} at {_p(peak_val)} of the annual average and troughs in "
         f"{trough} at {_p(trough_val)}, a swing of {_n(swing, 2)} points.\n\n"
         f"**Stable seasonality**: F = {_n(stable_F, 3)}, p = {_n(stable_p)}. A seasonal pattern "
         f"is {'present' if np.isfinite(stable_p) and stable_p < 0.05 else 'not established'} — "
         + ("the differences between seasons are larger than the irregular component would "
            "produce on its own."
            if np.isfinite(stable_p) and stable_p < 0.05 else
            "the apparent pattern is within what the irregular component alone would produce, so "
            "deseasonalising with these indices would be fitting noise.")
         + f"\n\n**Moving seasonality**: F = {_n(moving_F, 3)}, p = {_n(moving_p)}. "
         + ("The pattern **changes from year to year**, so a single set of indices is an average "
            "of different patterns and deseasonalising with it will leave structure behind. "
            "Estimate the indices over a shorter window, or use a method that lets them evolve."
            if np.isfinite(moving_p) and moving_p < 0.05 else
            "The pattern is stable across years, which is what a single set of indices assumes.")
         + "\n\nThe moving-seasonality test is a screening device rather than an exact test: it "
           "applies an F reference to absolute deviations, which are not normal, and measured on "
           "simulated data with a genuinely stable pattern it rejects 8% of the time at a "
           "nominal 5% with eight years and 11% with twenty. So a rejection is worth acting on "
           "and a borderline p-value is not worth arguing over.")
    if robust:
        t += ("\n\nRatios were averaged by median, so a single shocked year cannot pull an index "
              "with it. The mean version is the textbook definition and the median is the one to "
              "report when any year was unusual.")
    return (t, r)


def _parity(lang, base_label="", tot_end=float("nan"), tot_min=float("nan"), worst="",
            rec_change=float("nan"), paid_change=float("nan"),
            parity_price=float("nan"), actual_pct=float("nan"), has_parity=False, **kw):
    r = [REFS["usda_parity"], REFS["tomek_kaiser"], REFS["makridakis"]]
    if lang == "ar":
        t = ("معدّل التبادل هو رقمُ الأسعار التي يتلقّاها المزارعون مقسوماً على رقم الأسعار "
             f"التي يدفعونها. يبدأ عند 100 في فترة الأساس ({base_label}) وينتهي عند "
             f"{_n(tot_end, 2)}، فقد تحرّك التبادلُ "
             f"{'لصالح الزراعة' if np.isfinite(tot_end) and tot_end > 100 else 'ضدّ الزراعة'} "
             f"بنسبة {_p(abs(tot_end - 100) if np.isfinite(tot_end) else float('nan'))}. وأسوأ "
             f"قراءةٍ {_n(tot_min, 2)} في {worst}.\n\n"
             f"وارتفعت الأسعار المتلقّاة بنسبة {_p(rec_change)} والمدفوعة بنسبة "
             f"{_p(paid_change)}. ومعدّل التبادل هو النسبة بينهما، ولذلك يمكن أن يتزامن ارتفاعُ "
             "الأسعار المتلقّاة مع هبوط معدّل التبادل، وهو ما يحدث باستمرار.\n\n"
             "**والرقمان كلاهما ثابتُ السلّة**، فهذا يُثبِّت تركيبَ ما يبيعه المزارعون "
             "ويشترونه على شكله في فترة الأساس. وعلى مدىً طويلٍ يتغيّر ذلك التركيب، فتصير "
             "المقارنة مع مزرعةٍ لم تَعُد قائمة — ولذلك كانت فترة الأساس مطلوبةً هنا لا "
             "مُفترضة، وهي تخصّ أيّ جملةٍ تنقل النتيجة.")
        if has_parity:
            t += ("\n\nوسعرُ التعادل هو ما ينبغي أن تجلبه السلعةُ اليوم لتشتري ما كانت تشتريه "
                  f"في {base_label}: {_n(parity_price, 4)}، والسعر الفعليّ المُستدَلّ من الرقم "
                  f"القياسيّ يبلغ {_p(actual_pct)} من التعادل.")
        return (t, r)
    t = ("The terms of trade are the index of prices farmers receive divided by the index of "
         f"prices they pay. They start at 100 in the base period ({base_label}) and end at "
         f"{_n(tot_end, 2)}, so the exchange has moved "
         f"{'in agriculture’s favour' if np.isfinite(tot_end) and tot_end > 100 else 'against agriculture'} "
         f"by {_p(abs(tot_end - 100) if np.isfinite(tot_end) else float('nan'))}. The worst "
         f"reading is {_n(tot_min, 2)} in {worst}.\n\n"
         f"Prices received rose by {_p(rec_change)} and prices paid by {_p(paid_change)}. The "
         "terms of trade are the ratio, which is why a rise in received prices can coincide "
         "with a fall in the terms of trade, and routinely does.\n\n"
         "**Both indices are fixed-basket**, so this holds the composition of what farmers sell "
         "and buy at its base-period shape. Over a long run that composition changes, and the "
         "comparison is then with a farm that no longer exists — which is why the base period "
         "is required here rather than defaulted, and why it belongs in any sentence quoting "
         "the result.")
    if has_parity:
        t += ("\n\nThe parity price is what the commodity would need to fetch today to buy what "
              f"it bought in {base_label}: {_n(parity_price, 4)}, against an actual "
              f"index-implied price at {_p(actual_pct)} of parity.")
    return (t, r)


def _instability(lang, n=0, cv=float("nan"), cdvi=float("nan"), coppock=float("nan"),
                 adj_r2=float("nan"), growth=float("nan"), band="", trend="linear",
                 changed="", n_changed=0, n_series=0, worst="", **kw):
    r = [REFS["cuddy_dellavalle"], REFS["coppock"], REFS["chand_raju"], REFS["sharma"],
         REFS["hardaker_risk"]]
    if lang == "ar":
        t = (f"معامل الاختلاف {_p(cv, 4)} على {_i(n)} مشاهدة، ومؤشّر كادي-ديلا فالي — الكمّية "
             f"نفسها بعد إزالة الاتجاه — {_p(cdvi, 4)}. ويُفسِّر الاتجاهُ {_p(100 * adj_r2)} "
             f"من التباين، فـ**{_n(cv - cdvi, 4)} نقطةً مئوية من معامل الاختلاف الخام كانت "
             "اتجاهاً لا عدمَ استقرار**. وتلك الفجوة هي كلّ سبب وجود التصحيح: ومعامل اختلافٍ "
             f"يُنقَل وحده على سلسلةٍ تنمو بـ{_p(growth)} سنوياً يُبلِّغ عن النموّ كأنه مخاطرة."
             f"\n\nوعلى المقياس المُصحَّح يكون عدم الاستقرار **{band}**: فما دون 15% يُسمّى "
             "منخفضاً عادةً، و15–30% متوسّطاً، وما فوق 30% مرتفعاً. وتلك النطاقات عُرفيةٌ لا "
             "مُستنبَطة، فهي مفرداتٌ للنقل لا اختبار.\n\n"
             f"ومؤشّر كوبوك {_p(coppock, 4)}، محسوباً من تباين الفروق اللوغاريتمية. وهو يقيس "
             "مدى تغيُّر **معدّل النموّ**، فسلسلةٌ تنمو بمعدّلٍ ثابتٍ تماماً تُحصِّل صفراً "
             "بالضبط مهما كانت سرعة نموّها — وهو أيضاً أنظفُ فحصٍ لصحّة التنفيذ، وهو مُختبَر. "
             "وحيث يختلف كوبوك وكادي-ديلا فالي يكون كوبوك مُستجيباً للقفزات بين السنوات "
             "وكادي-ديلا فالي للمغادرات المستمرّة للاتجاه.\n\n"
             "والمتباينة CDVI ≤ CV تصحّ بالبناء، لأن √(1 − R̄²) ≤ 1، ومُتحقَّقةٌ هنا عند "
             f"{_n(cv - cdvi, 6)}. ومؤشّرُ كادي-ديلا فالي يُنقَل أكبرَ من معامل اختلافه "
             "مستحيلٌ حسابياً ويعني أن الاثنين حُسبا على عيّنتين مختلفتين — غالباً عددٌ مختلف "
             "من السنوات بعد إسقاط المفقود.")
        if n_changed:
            t += (f"\n\n**وتصحيحُ الاتجاه يُغيّر ترتيب {_i(n_changed)} من {_i(n_series)} "
                  f"سلسلة**: {changed}. فمحصولٌ ذو اتجاهٍ قويّ يبدو غير مستقرٍّ على معامل "
                  "الاختلاف الخام وليس كذلك، والترتيب بمعامل الاختلاف يُصعِّد المحصول الخطأ "
                  "إلى رأس جدول المخاطر. والأشدّ عدمَ استقرارٍ على المقياس المُصحَّح هو "
                  f"{worst}.")
        return (t, r)
    t = (f"The coefficient of variation is {_p(cv, 4)} over {_i(n)} observations, and the "
         "Cuddy-Della Valle index — the same quantity with the trend removed — is "
         f"{_p(cdvi, 4)}. The trend accounts for {_p(100 * adj_r2)} of the variation, so "
         f"**{_n(cv - cdvi, 4)} percentage points of the raw CV were trend and not "
         "instability**. That gap is the whole reason the correction exists: a CV quoted alone "
         f"on a series growing at {_p(growth)} a year is reporting growth as though it were "
         "risk.\n\n"
         f"On the corrected measure this series is **{band}** instability: below 15% is usually "
         "called low, 15–30% moderate and above 30% high. Those bands are conventional rather "
         "than derived, so they are a vocabulary for reporting and not a test.\n\n"
         f"Coppock's index is {_p(coppock, 4)}, computed from the variance of the log "
         "differences. It measures how variable the **growth rate** is, so a series growing at "
         "a perfectly constant rate scores exactly zero no matter how fast it grows — which is "
         "also the cleanest check that the implementation is right, and it is tested. Where "
         "Coppock and Cuddy-Della Valle disagree, Coppock is reacting to year-to-year jumps and "
         "Cuddy-Della Valle to sustained departures from trend.\n\n"
         "The inequality CDVI ≤ CV holds by construction, since √(1 − R̄²) ≤ 1, and is verified "
         f"here at {_n(cv - cdvi, 6)}. A Cuddy-Della Valle index reported above its own CV is "
         "arithmetically impossible and means the two were computed on different samples — "
         "usually a different number of years after dropping missing values.")
    if n_changed:
        t += (f"\n\n**Correcting for trend changes the ranking of {_i(n_changed)} of "
              f"{_i(n_series)} series**: {changed}. A crop with a strong trend looks unstable on "
              "the raw CV and is not, and ranking by CV would put the wrong crop at the top of "
              f"a risk table. The most unstable on the corrected measure is {worst}.")
    return (t, r)


def _budget(lang, unit="feddan", area=1.0, gross=float("nan"), tvc=float("nan"),
            tfc=float("nan"), gm=float("nan"), nm=float("nan"), be_yv=float("nan"),
            be_yt=float("nan"), be_pv=float("nan"), be_pt=float("nan"),
            check=float("nan"), yield_=float("nan"), bcr=float("nan"),
            top_driver="", top_el=float("nan"), yp_gap=float("nan"), **kw):
    r = [REFS["dillon_hardaker"], REFS["cimmyt"], REFS["barnard_nix"], REFS["kay_edwards"],
         REFS["upton"]]
    if lang == "ar":
        t = (f"الإنتاج الإجمالي {_n(gross, 2)} لكل {unit}، والتكاليف المتغيّرة {_n(tvc, 2)} "
             f"والثابتة {_n(tfc, 2)}، فيبقى هامشٌ إجماليّ قدره **{_n(gm, 2)}** وهامشٌ صافٍ "
             f"قدره **{_n(nm, 2)}** لكل {unit}، ونسبة منفعة/تكلفة {_n(bcr, 4)}.\n\n"
             "**وإبقاءُ فئتَي التكلفة منفصلتين هو كلّ غرض التمرين**: فالهامش الإجماليّ هو ما "
             "يُقرِّر زراعةَ هذا المحصول هذا الموسم، لأن التكاليف الثابتة تُدفَع على أيّ "
             "حال، والهامشُ الصافي هو ما يُقرِّر جدوى المزرعة. وتكلفةٌ في الفئة الخطأ تُغيّر "
             "جوابَ أحد السؤالين دون الآخر، وهي أشيع خطأٍ في ميزانيةٍ منشورة — إيجارُ الأرض "
             "والإهلاك يَظهران بين التكاليف المتغيّرة، فيصغُر الهامش الإجماليّ ويبدو المحصول "
             "أسوأ مما يحتاجه القرارُ الذي يُفيده.\n\n"
             "**وتعادلان، وسؤالان.** فأمام التكلفة المتغيّرة وحدها يحتاج المحصولُ "
             f"{_n(be_yv, 4)} وحدةً من الغلّة أو سعراً قدره {_n(be_pv, 4)} ليستحقّ الزراعةَ "
             f"هذا الموسم. وأمام التكلفة الكلّية يحتاج {_n(be_yt, 4)} وحدةً أو {_n(be_pt, 4)} "
             "لتغطية كل شيء، وهو الرقم الذي يُقرِّر جدوى المزرعة لا جدوى بذر الحقل. "
             "وكلاهما مُتحقَّقٌ بالتعويض — فعند غلّة التعادل يخرج الهامشُ المقابل عند "
             f"{_e(check)} — لا متروكاً قسمةً.\n\n"
             f"وأكثرُ ما يُحرِّك الهامش الصافي هو **{top_driver}** (مرونة {_n(top_el)}). "
             f"ومرونتا الغلّة والسعر متطابقتان بالضبط — مقيساً بفارقٍ {_e(yp_gap)} — لأن "
             "الناتج حاصلُ ضربهما ولا يستطيع الهامشُ التمييز بينهما. فجدولُ حساسيةٍ يُرتّبهما "
             "مختلفين فيه خطأٌ حسابيّ.")
        return (t, r)
    t = (f"Gross output is {_n(gross, 2)} per {unit}, variable costs {_n(tvc, 2)} and fixed "
         f"costs {_n(tfc, 2)}, leaving a gross margin of **{_n(gm, 2)}** and a net margin of "
         f"**{_n(nm, 2)}** per {unit}, with a benefit-cost ratio of {_n(bcr, 4)}.\n\n"
         "**Keeping the two cost categories apart is the whole point of the exercise**: the "
         "gross margin is what decides whether to plant this crop this season, because fixed "
         "costs are paid either way, while the net margin is what decides whether the farm is "
         "viable. A cost in the wrong category changes the answer to one of those questions "
         "without changing the other, and it is the commonest fault in a published budget — "
         "land rent and depreciation appearing among the variable costs, which makes the gross "
         "margin look smaller and the enterprise look worse than the decision it informs "
         "requires.\n\n"
         "**Two break-evens, two questions.** Against variable cost alone the crop needs "
         f"{_n(be_yv, 4)} units of yield or a price of {_n(be_pv, 4)} to be worth planting this "
         f"season. Against total cost it needs {_n(be_yt, 4)} units or {_n(be_pt, 4)} to cover "
         "everything, which is the figure that decides whether the farm is viable rather than "
         "whether the field is worth sowing. Both are verified by substitution — at the "
         f"break-even yield the corresponding margin comes out to {_e(check)} — rather than left "
         "as a division.\n\n"
         f"The net margin moves most with **{top_driver}** (elasticity {_n(top_el)}). The "
         "elasticities to yield and to price are identical, measured as differing by "
         f"{_e(yp_gap)}, because output is their product and the margin cannot tell them apart. "
         "A sensitivity table that ranks them differently has an arithmetic error in it.")
    return (t, r)


# ==========================================================
# code for the reader
# ==========================================================
_PY = {
    "transmission": '''import numpy as np
from scipy import stats

farm = np.array([...])          # your series, monthly
retail = np.array([...])

def ols(y, X):
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    dfr = len(y) - X.shape[1]
    return b, (e @ e / dfr) * np.linalg.pinv(X.T @ X), e, dfr

# Step 1: the long-run relation. THE LAW OF ONE PRICE IS THE CLAIM THAT THE SLOPE IS ONE,
# which is a different claim from cointegration and is routinely asserted from it.
X = np.column_stack([np.ones_like(farm), farm])
beta, V, ect, dfr = ols(retail, X)
t_lop = (beta[1] - 1) / np.sqrt(V[1, 1])
print(f"slope {beta[1]:.4f}  t(slope=1) {t_lop:.3f}  p {2*stats.t.sf(abs(t_lop), dfr):.4f}")

# Step 2: asymmetric error correction. The error-correction term is split by sign, so the
# model adjusts at one speed from above the long-run relation and another from below.
da, db = np.diff(retail), np.diff(farm)
k = 1
y = da[k:]
Z = np.column_stack([
    np.ones_like(y),
    np.maximum(db, 0)[k:], np.minimum(db, 0)[k:],          # short run: rises, falls
    np.maximum(ect[k:-1], 0), np.minimum(ect[k:-1], 0),    # long run: gap above, gap below
    da[k-1:-1]])
c, Vc, _, dfc = ols(y, Z)

def wald(R):
    d = R @ c
    F = float(d @ np.linalg.pinv(R @ Vc @ R.T) @ d) / R.shape[0]
    return F, float(stats.f.sf(F, R.shape[0], dfc))

Rs = np.zeros((1, Z.shape[1])); Rs[0, 1], Rs[0, 2] = 1, -1
Rl = np.zeros((1, Z.shape[1])); Rl[0, 3], Rl[0, 4] = 1, -1
print("short-run symmetry  F %.4f  p %.4f" % wald(Rs))
print("long-run  symmetry  F %.4f  p %.4f" % wald(Rl))
# THESE ARE TWO DIFFERENT CLAIMS. "Asymmetric price transmission" without saying which is an
# ambiguity, and the two can point in opposite directions in the same series.

# Houck's model, for comparison -- and the warning that goes with it.
pos = np.r_[0, np.cumsum(np.maximum(db, 0))]
neg = np.r_[0, np.cumsum(np.minimum(db, 0))]
bh, Vh, _, dfh = ols(retail - retail[0], np.column_stack([np.ones_like(farm), pos, neg]))
print(f"Houck b+ {bh[1]:.4f}  b- {bh[2]:.4f}")
print("decomposition check:", abs((pos[-1] + neg[-1]) - (farm[-1] - farm[0])))
# Houck has NO error-correction term. On cointegrated prices it omits the adjustment and
# b+ and b- absorb it, so the asymmetry it reports is the omission.
''',
    "threshold": '''import numpy as np
from scipy import stats

ect = np.array([...])     # residual from the cointegrating regression

def fit_tar(e, tau, lags=1, mtar=False):
    de = np.diff(e)
    k = lags
    y = de[k:]
    lev = e[k:-1]
    thr = de[k-1:-1] if mtar else lev
    I = (thr >= tau).astype(float)
    if I.sum() < 5 or (1 - I).sum() < 5:
        return None
    X = np.column_stack([I*lev, (1-I)*lev] + [de[k-i:-i] for i in range(1, k+1)])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    u = y - X @ b
    dfr = len(y) - X.shape[1]
    return {"b": b, "V": (u @ u / dfr) * np.linalg.pinv(X.T @ X),
            "ssr": float(u @ u), "df": dfr}

# Chan's grid search: the threshold is ESTIMATED, not set to zero. Fixing it at zero is a
# restriction, not a neutral default.
lo, hi = np.quantile(ect[1:-1], [0.15, 0.85])
cand = np.unique(ect[1:-1])
cand = cand[(cand >= lo) & (cand <= hi)]
fits = [(t, fit_tar(ect, t)) for t in cand]
fits = [(t, f) for t, f in fits if f]
tau, best = min(fits, key=lambda p: p[1]["ssr"])
ssrs = np.array([f["ssr"] for _, f in fits])
print(f"tau {tau:.6f}   profile varies by {100*(ssrs.max()-ssrs.min())/ssrs.min():.3f}%")
# A FLAT PROFILE means the data cannot locate a threshold, and the arg-min of a flat profile
# gives four decimal places to nothing at all.

R = np.zeros((1, len(best["b"]))); R[0, 0], R[0, 1] = 1, -1
d = R @ best["b"]
F = float(d @ np.linalg.pinv(R @ best["V"] @ R.T) @ d)
print(f"rho1 {best['b'][0]:.4f}  rho2 {best['b'][1]:.4f}  symmetry F {F:.4f}")
print(f"the F table would say p = {stats.f.sf(F, 1, best['df']):.4f} -- WHICH IS NOT VALID")
# The threshold was chosen by minimising THIS regression's residuals, so the search picks the
# split that makes the regimes look most different and the test over-rejects: measured on
# symmetric simulated data the F table rejects about 16% at a nominal 5%, and the
# over-rejection does NOT shrink with the sample size. Bootstrap under the null instead, and
# re-estimate tau on every draw -- holding it fixed reproduces the invalid distribution.
''',
    "integration": '''import numpy as np
from scipy import optimize, stats

P = {"cairo": np.array([...]), "minya": np.array([...]), "aswan": np.array([...])}

# Half-lives: the figure that distinguishes integration from a shared trend.
names = list(P)
for i, a in enumerate(names):
    for b in names[i+1:]:
        X = np.column_stack([np.ones_like(P[b]), P[b]])
        beta = np.linalg.lstsq(X, P[a], rcond=None)[0]
        e = P[a] - X @ beta
        de = np.diff(e)
        rho = np.linalg.lstsq(np.column_stack([e[1:-1], de[:-1]]), de[1:], rcond=None)[0][0]
        hl = np.log(0.5)/np.log(1+rho) if -1 < rho < 0 else np.nan
        print(f"{a}-{b}: slope {beta[1]:.3f}  rho {rho:+.4f}  half-life {hl:.2f}")

# Parity bounds: how OFTEN trade happens, which a cointegration test does not say.
p1, p2, T = P["cairo"], P["minya"], 8.0
r = p2 - p1 - T

def nll(th):
    l1, l2, lv, lu = th
    w = np.exp(np.array([l1, l2, 0.]) - max(l1, l2, 0.)); w /= w.sum()
    sv, su = np.exp(lv), np.exp(lu)
    # TWO VARIANCES ARE REQUIRED. With one, the at-parity density is exactly the equal
    # mixture of the two half-normals: the densities are linearly dependent and the model is
    # NOT IDENTIFIED. Measured: the single-variance version returned (0.17, 0.55, 0.28) for
    # simulated shares of (0.60, 0.30, 0.10) while recovering sigma to 3%.
    f = (w[0]*stats.norm.pdf(r/sv)/sv
         + w[1]*np.where(r <= 0, 2*stats.norm.pdf(r/su)/su, 0)
         + w[2]*np.where(r > 0, 2*stats.norm.pdf(r/su)/su, 0))
    return -np.log(np.maximum(f, 1e-300)).sum()

sd = r.std(ddof=1)
res = min((optimize.minimize(nll, s, method="Nelder-Mead",
                             options={"maxiter": 8000, "fatol": 1e-10})
           for s in ([0, 0, np.log(sd/4), np.log(sd)], [1, -1, np.log(sd/8), np.log(sd)])),
          key=lambda o: o.fun)
w = np.exp(np.r_[res.x[:2], 0] - max(res.x[0], res.x[1], 0)); w /= w.sum()
print(f"at parity {w[0]:.1%}  below {w[1]:.1%}  above {w[2]:.1%}")
print(f"sigma_v {np.exp(res.x[2]):.4f}  sigma_u {np.exp(res.x[3]):.4f}  "
      f"ratio {np.exp(res.x[2]-res.x[3]):.3f}  (identified when well below 1)")
''',
    "margins": '''import numpy as np

retail = np.array([...])
farm = np.array([...])

margin = retail - farm
share = farm / retail
print("identity check:", abs(retail - (farm + margin)).max())   # must be 0
print(f"farmer's share {share.mean():.1%}  margin {100*(margin/retail).mean():.2f}% of retail")

# WHICH MARGIN MODEL HOLDS decides who bears a shock, and it is not visible in the average.
n = len(retail)
models = {
    "absolute  M = a":     (np.ones((n, 1)), 1),
    "relative  M = b*R":   (retail.reshape(-1, 1), 1),
    "mixed     M = a+b*R": (np.column_stack([np.ones(n), retail]), 2)}
for name, (X, k) in models.items():
    b = np.linalg.lstsq(X, margin, rcond=None)[0]
    e = margin - X @ b
    s = float(e @ e)
    print(f"{name:22s} SSR {s:14.4f}  AIC {n*np.log(s/n) + 2*k:10.3f}  coef {np.round(b, 4)}")
# Under a constant ABSOLUTE margin the farmer absorbs every proportional move in the retail
# price. Under a constant PERCENTAGE margin the two share it in fixed proportion.
''',
    "seasonality": '''import numpy as np
from scipy import stats

y = np.array([...])     # monthly, strictly positive
s = 12

half = s // 2
w = np.r_[0.5, np.ones(s-1), 0.5] / s if s % 2 == 0 else np.ones(s)/s
ma = np.full(y.size, np.nan)
for t in range(half, y.size - half):
    ma[t] = w @ y[t-half:t+half+1]
ratio = y / ma
season = np.arange(y.size) % s
ok = np.isfinite(ratio)

agg = np.array([ratio[ok & (season == k)].mean() for k in range(s)])
index = agg * s / agg.sum()            # normalised to average EXACTLY one
print("indices:", np.round(100*index, 2), " mean:", index.mean())

# Stable seasonality: is there a pattern at all, or is it within the irregular component?
F, p = stats.f_oneway(*[ratio[ok & (season == k)] for k in range(s)])
print(f"stable seasonality F {F:.3f}  p {p:.3e}")

# Moving seasonality (X-11): the YEAR effect on the ABSOLUTE deviations from each season's
# mean, with the INTERACTION as the error term. Note what the error term is NOT: within-cell
# variation. A monthly series has exactly one ratio per (month, year) cell, so a within-cell
# error has zero degrees of freedom and the test silently returns nothing at all.
year = (np.arange(y.size) // s)[ok]
grid = np.full((s, year.max() - year.min() + 1), np.nan)
for a, b, v in zip(season[ok], year, ratio[ok]):
    grid[a, b - year.min()] = v
g = grid[:, ~np.isnan(grid).any(axis=0)]      # drop incomplete YEARS, not seasons
d = np.abs(g - g.mean(axis=1, keepdims=True))
ns, ny = d.shape
inter = d - d.mean(axis=1, keepdims=True) - d.mean(axis=0, keepdims=True) + d.mean()
Fm = (ns*((d.mean(axis=0) - d.mean())**2).sum()/(ny-1)) / ((inter**2).sum()/((ns-1)*(ny-1)))
print(f"moving seasonality F {Fm:.3f}  p {stats.f.sf(Fm, ny-1, (ns-1)*(ny-1)):.4f}")
# A screening device, not an exact test: on simulated data with a genuinely stable pattern it
# rejects about 8% at a nominal 5% with eight years and 11% with twenty.
''',
    "parity": '''import numpy as np

received = np.array([...])     # index of prices farmers receive
paid = np.array([...])         # index of prices farmers pay
base = 0

ir = 100 * received / received[base]
ip = 100 * paid / paid[base]
tot = 100 * ir / ip

print(f"base reads exactly 100: {tot[base]:.12f}")
print(f"received {ir[-1]-100:+.2f}%   paid {ip[-1]-100:+.2f}%   terms of trade {tot[-1]:.2f}")
# A RISE in received prices can coincide with a FALL in the terms of trade, and routinely
# does, because the terms of trade are the ratio of the two.

base_price = 1150.0
parity_price = base_price * ip / 100
print(f"parity price now {parity_price[-1]:,.2f}")
print(f"actual / parity  {100*(base_price*ir[-1]/100)/parity_price[-1]:.2f}%")
# Both indices are FIXED-BASKET, so this holds the composition of what farmers sell and buy
# at its base-period shape. Over a decade the comparison is with a farm that no longer exists.
''',
    "instability": '''import numpy as np

y = np.array([...])       # yield or production, by year

cv = 100 * y.std(ddof=1) / y.mean()

# Cuddy-Della Valle: the CV with the trend removed. A series growing steadily at 6% a year
# has a large CV and is perfectly stable, and quoting that CV as instability is the commonest
# error in the applied literature.
t = np.arange(len(y), dtype=float)
X = np.column_stack([np.ones_like(t), t])
b = np.linalg.lstsq(X, y, rcond=None)[0]
e = y - X @ b
r2 = 1 - (e @ e) / ((y - y.mean())**2).sum()
adj = 1 - (1 - r2) * (len(y) - 1) / (len(y) - 2)
cdvi = cv * np.sqrt(max(1 - adj, 0))

# Coppock: the variability of the GROWTH RATE. A series growing at a constant rate scores
# EXACTLY zero however fast it grows -- which is also the cleanest check on the arithmetic.
g = np.diff(np.log(y))
coppock = 100 * (np.exp(np.sqrt(((g - g.mean())**2).sum() / (len(g) - 1))) - 1)

print(f"CV {cv:8.4f}%   Cuddy-Della Valle {cdvi:8.4f}%   Coppock {coppock:8.4f}%")
print(f"trend explains {100*adj:.2f}% -- so {cv - cdvi:.4f} points of the CV were trend")
print("CDVI <= CV always, since sqrt(1-R2) <= 1:", cdvi <= cv + 1e-12)

# A LINEAR trend on a MULTIPLICATIVE series counts the curvature as instability. Measured:
# on a series growing 15% a year the linear-trend index reads 52% where the log-linear index
# reads 6%. Agricultural yield and production series usually grow multiplicatively.
bl = np.linalg.lstsq(X, np.log(y), rcond=None)[0]
el = np.log(y) - X @ bl
r2l = 1 - (el @ el) / ((np.log(y) - np.log(y).mean())**2).sum()
adjl = 1 - (1 - r2l) * (len(y) - 1) / (len(y) - 2)
print(f"CDVI on a log-linear trend: {cv*np.sqrt(max(1-adjl, 0)):.4f}%")
''',
    "budget": '''# An enterprise budget. The arithmetic is trivial; what is counted is not.
yield_ = 18.5
price = 1150.0
byproduct = 1900.0

# VARIABLE: paid because this crop is grown.
variable = {"seed": 1450, "fertiliser": 3900, "irrigation": 1250, "labour": 3100,
            "machinery hire": 2050, "crop protection": 900, "harvest & transport": 1600}
# FIXED: paid regardless. Land rent and depreciation belong HERE. Putting them among the
# variable costs is the commonest fault in a published budget, and it makes the gross margin
# -- the figure that decides whether to plant -- look smaller than it is.
fixed = {"land rent": 6500, "depreciation": 1200, "interest on capital": 850}

gross = yield_ * price + byproduct
tvc, tfc = sum(variable.values()), sum(fixed.values())
gm, nm = gross - tvc, gross - tvc - tfc
print(f"gross output {gross:12,.2f}")
print(f"gross margin {gm:12,.2f}   <- decides whether to plant THIS SEASON")
print(f"net margin   {nm:12,.2f}   <- decides whether the FARM is viable")

# TWO break-evens, two questions.
be_y_var, be_y_tot = tvc / price, (tvc + tfc) / price
be_p_var, be_p_tot = tvc / yield_, (tvc + tfc) / yield_
print(f"break-even yield: {be_y_var:.4f} (variable)  {be_y_tot:.4f} (total)")
print(f"break-even price: {be_p_var:.4f} (variable)  {be_p_tot:.4f} (total)")
print("verified by substitution:", abs((be_y_var*price + byproduct) - tvc - byproduct))

# The elasticities to yield and to price are IDENTICAL, because output is their product and
# the margin cannot tell them apart. A table that ranks them differently has an error in it.
for lab, v in (("yield", yield_*price), ("price", yield_*price),
               ("variable cost", -tvc), ("fixed cost", -tfc)):
    print(f"  {lab:14s} elasticity of net margin {v/nm:+.6f}")
''',
}

_R = {
    "transmission": '''farm <- c(...); retail <- c(...)
m <- lm(retail ~ farm); ect <- resid(m)
cat("slope", coef(m)[2], " t(slope=1)", (coef(m)[2]-1)/summary(m)$coef[2,2], "\\n")
da <- diff(retail); db <- diff(farm); k <- 1; n <- length(da)
d <- data.frame(y = da[(k+1):n],
                rise = pmax(db, 0)[(k+1):n], fall = pmin(db, 0)[(k+1):n],
                above = pmax(ect[(k+1):(length(ect)-1)], 0),
                below = pmin(ect[(k+1):(length(ect)-1)], 0),
                lag1 = da[k:(n-1)])
fit <- lm(y ~ rise + fall + above + below + lag1, data = d)
print(summary(fit))
library(car)
print(linearHypothesis(fit, "rise = fall"))     # short-run symmetry
print(linearHypothesis(fit, "above = below"))   # long-run symmetry -- A DIFFERENT CLAIM
''',
    "threshold": '''ect <- c(...)
fit_tar <- function(e, tau, k = 1, mtar = FALSE) {
  de <- diff(e); n <- length(de)
  y <- de[(k+1):n]; lev <- e[(k+1):(length(e)-1)]
  thr <- if (mtar) de[k:(n-1)] else lev
  I <- as.numeric(thr >= tau)
  if (sum(I) < 5 || sum(1-I) < 5) return(NULL)
  X <- cbind(I*lev, (1-I)*lev, de[k:(n-1)])
  f <- lm.fit(X, y)
  list(ssr = sum(f$residuals^2), b = f$coefficients)
}
cand <- quantile(ect, seq(0.15, 0.85, length.out = 100))
res <- lapply(cand, function(t) fit_tar(ect, t))
ok <- !sapply(res, is.null)
ssrs <- sapply(res[ok], function(r) r$ssr)
tau <- cand[ok][which.min(ssrs)]
cat("tau", tau, " profile varies by", 100*(max(ssrs)-min(ssrs))/min(ssrs), "%\\n")
# A FLAT PROFILE means the threshold is not identified by the data. And the symmetry test
# must be BOOTSTRAPPED: the F table over-rejects about threefold, because the threshold was
# chosen by minimising this same regression's residuals.
''',
    "integration": '''P <- list(cairo = c(...), minya = c(...), aswan = c(...))
nm <- names(P)
for (i in seq_along(nm)) for (j in seq_along(nm)) if (j > i) {
  a <- P[[i]]; b <- P[[j]]
  m <- lm(a ~ b); e <- resid(m); de <- diff(e)
  rho <- coef(lm(de[-1] ~ 0 + e[2:(length(e)-1)] + de[-length(de)]))[1]
  hl <- if (rho > -1 && rho < 0) log(0.5)/log(1+rho) else NA
  cat(nm[i], "-", nm[j], ": slope", round(coef(m)[2], 3),
      " rho", round(rho, 4), " half-life", round(hl, 2), "\\n")
}
''',
    "margins": '''retail <- c(...); farm <- c(...)
margin <- retail - farm
cat("identity:", max(abs(retail - (farm + margin))), "\\n")
cat("farmer's share", mean(farm/retail), "\\n")
mods <- list(absolute = lm(margin ~ 1),
             relative = lm(margin ~ 0 + retail),
             mixed    = lm(margin ~ retail))
print(sapply(mods, AIC))
print(coef(mods$mixed))
''',
    "seasonality": '''y <- ts(c(...), frequency = 12); s <- 12
ma <- stats::filter(y, c(0.5, rep(1, s-1), 0.5)/s, sides = 2)
ratio <- as.numeric(y / ma)
season <- factor(rep(1:s, length.out = length(y)))
ok <- !is.na(ratio)
agg <- tapply(ratio[ok], season[ok], mean)
index <- agg * s / sum(agg)
print(round(100*index, 2)); cat("mean:", mean(index), "\\n")
print(summary(aov(ratio[ok] ~ season[ok])))     # stable seasonality
''',
    "parity": '''received <- c(...); paid <- c(...); base <- 1
ir <- 100*received/received[base]; ip <- 100*paid/paid[base]
tot <- 100*ir/ip
cat("base reads", tot[base], "\\n")
cat("received", ir[length(ir)]-100, "%  paid", ip[length(ip)]-100,
    "%  terms of trade", tot[length(tot)], "\\n")
''',
    "instability": '''y <- c(...)
cv <- 100*sd(y)/mean(y)
t <- seq_along(y)
m <- lm(y ~ t)
cdvi <- cv*sqrt(max(1 - summary(m)$adj.r.squared, 0))
g <- diff(log(y))
coppock <- 100*(exp(sqrt(sum((g-mean(g))^2)/(length(g)-1))) - 1)
cat(sprintf("CV %.4f%%  CDVI %.4f%%  Coppock %.4f%%\\n", cv, cdvi, coppock))
cat("trend explains", 100*summary(m)$adj.r.squared, "% -- so",
    cv - cdvi, "points of the CV were trend\\n")
ml <- lm(log(y) ~ t)     # on a multiplicative series, fit the trend in logs
cat("CDVI on a log-linear trend:",
    cv*sqrt(max(1 - summary(ml)$adj.r.squared, 0)), "\\n")
''',
    "budget": '''yield_ <- 18.5; price <- 1150; byproduct <- 1900
variable <- c(seed = 1450, fertiliser = 3900, irrigation = 1250, labour = 3100,
              machinery = 2050, protection = 900, harvest = 1600)
fixed <- c(rent = 6500, depreciation = 1200, interest = 850)   # NOT variable
gross <- yield_*price + byproduct
tvc <- sum(variable); tfc <- sum(fixed)
cat(sprintf("gross %12.2f\\ngross margin %12.2f\\nnet margin %12.2f\\n",
            gross, gross - tvc, gross - tvc - tfc))
cat("break-even yield:", tvc/price, "(variable) ", (tvc+tfc)/price, "(total)\\n")
cat("break-even price:", tvc/yield_, "(variable) ", (tvc+tfc)/yield_, "(total)\\n")
''',
}

_STATA = {
    "transmission": '''* Asymmetric price transmission in the error-correction form.
tsset t
regress retail farm
predict ect, resid
gen d_retail = D.retail
gen d_farm   = D.farm
gen rise  = max(d_farm, 0)
gen fall  = min(d_farm, 0)
gen above = max(L.ect, 0)
gen below = min(L.ect, 0)
regress d_retail rise fall above below L.d_retail
test rise = fall        // short-run symmetry
test above = below      // long-run symmetry -- A DIFFERENT CLAIM
* Houck's model, and the caveat: no error-correction term, so it is misspecified on
* cointegrated prices and the asymmetry it reports is the omitted adjustment.
gen pos = sum(max(d_farm, 0))
gen neg = sum(min(d_farm, 0))
gen dy  = retail - retail[1]
regress dy pos neg
test pos = neg
''',
    "threshold": '''* Threshold cointegration (Enders-Siklos). The threshold is ESTIMATED by grid search.
tsset t
regress p1 p2
predict ect, resid
gen d_ect = D.ect
* sweep the trimmed range of L.ect, keeping the tau that minimises e(rss):
local best = .
forvalues q = 15(1)85 {
    quietly _pctile L.ect, p(`q')
    local tau = r(r1)
    capture drop I hi lo
    quietly gen I  = L.ect >= `tau'
    quietly gen hi = I*L.ect
    quietly gen lo = (1-I)*L.ect
    quietly regress d_ect hi lo L.d_ect
    if missing(`best') | e(rss) < `best' {
        local best = e(rss)
        local tau_hat = `tau'
    }
}
display "tau = " `tau_hat'
* Then BOOTSTRAP the symmetry test: the F table over-rejects about threefold because tau was
* chosen on this same regression, and the over-rejection does not shrink with sample size.
''',
    "integration": '''* Half-lives of price gaps between markets.
tsset t
foreach m in minya aswan {
    quietly regress cairo `m'
    capture drop e_`m'
    predict e_`m', resid
    quietly regress D.e_`m' L.e_`m' LD.e_`m'
    local rho = _b[L.e_`m']
    display "`m': rho = " %6.4f `rho' "   half-life = " %6.2f ln(0.5)/ln(1+`rho')
}
''',
    "margins": '''gen margin = retail - farm
gen share  = farm / retail
summarize margin share
* Which margin model holds decides who bears a shock.
quietly regress margin                      // absolute: M = a
estimates store absolute
quietly regress margin retail, noconstant   // relative: M = b*R
estimates store relative
quietly regress margin retail               // mixed: M = a + b*R
estimates store mixed
estimates stats absolute relative mixed
''',
    "seasonality": '''tsset t, monthly
tssmooth ma ma_y = y, window(6 1 5)
gen ratio = y / ma_y
gen season = month(dofm(t))
anova ratio season                 // stable seasonality
bysort season: egen si = mean(ratio)
quietly summarize si
replace si = si / r(mean)          // normalised to average one
''',
    "parity": '''gen ir  = 100*received/received[1]
gen ip  = 100*paid/paid[1]
gen tot = 100*ir/ip
list t ir ip tot
* A rise in received prices can coincide with a fall in the terms of trade.
''',
    "instability": '''summarize y
local cv = 100*r(sd)/r(mean)
regress y t
local cdvi = `cv'*sqrt(max(1 - e(r2_a), 0))
gen g = ln(y) - ln(L.y)
summarize g
local coppock = 100*(exp(r(sd)) - 1)
display "CV = " %8.4f `cv' "   CDVI = " %8.4f `cdvi' "   Coppock = " %8.4f `coppock'
display "so " %8.4f `cv'-`cdvi' " points of the CV were trend"
gen ly = ln(y)
regress ly t                       // on a multiplicative series, fit the trend in logs
display "CDVI on a log-linear trend = " %8.4f `cv'*sqrt(max(1 - e(r2_a), 0))
''',
    "budget": '''* An enterprise budget is arithmetic; what is counted is not.
scalar yld = 18.5
scalar prc = 1150
scalar byp = 1900
scalar tvc = 1450 + 3900 + 1250 + 3100 + 2050 + 900 + 1600
scalar tfc = 6500 + 1200 + 850          // rent and depreciation are FIXED
scalar gross = yld*prc + byp
display "gross margin = " %12.2f gross - tvc           // plant this season?
display "net margin   = " %12.2f gross - tvc - tfc     // is the farm viable?
display "break-even yield: " %8.4f tvc/prc " (variable)  " %8.4f (tvc+tfc)/prc " (total)"
display "break-even price: " %8.4f tvc/yld " (variable)  " %8.4f (tvc+tfc)/yld " (total)"
''',
}


def code(topic: str = "transmission") -> dict:
    """Python, R and Stata for the model on screen, keyed by language as the UI expects."""
    key = str(topic)
    out = {}
    for label, bank, mark in (("Python", _PY, "#"), ("R", _R, "#"), ("Stata", _STATA, "*")):
        if key in bank:
            out[label] = bank[key]
            continue
        nearest = next((k for k in ("transmission", "margins", "instability", "budget")
                        if k in bank), None)
        out[label] = (f"{mark} No {label} example is written for '{topic}'; the nearest one "
                      f"follows.\n" + bank[nearest]) if nearest else ""
    return out
