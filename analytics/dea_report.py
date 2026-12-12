# ==========================================
# Aetheris Research - v2.0.4 methodology, references, interpretation and code for efficiency
# ==========================================
"""Reporting for data envelopment analysis, productivity indices and efficiency determinants."""
from __future__ import annotations

import numpy as np

REFS = {
    # ------------------------------------------------------------------------ the foundations
    "farrell": "Farrell, M. J. (1957). The measurement of productive efficiency. Journal of the "
               "Royal Statistical Society A, 120(3), 253–290.",
    "debreu": "Debreu, G. (1951). The coefficient of resource utilization. Econometrica, 19(3), "
              "273–292.",
    "koopmans": "Koopmans, T. C. (1951). Analysis of production as an efficient combination of "
                "activities. In T. C. Koopmans (Ed.), Activity Analysis of Production and "
                "Allocation (pp. 33–97). Wiley.",
    "shephard": "Shephard, R. W. (1970). Theory of Cost and Production Functions. Princeton "
                "University Press.",
    "charnes78": "Charnes, A., Cooper, W. W. & Rhodes, E. (1978). Measuring the efficiency of "
                 "decision making units. European Journal of Operational Research, 2(6), 429–444.",
    "banker84": "Banker, R. D., Charnes, A. & Cooper, W. W. (1984). Some models for estimating "
                "technical and scale inefficiencies in data envelopment analysis. Management "
                "Science, 30(9), 1078–1092.",
    "charnes_cc": "Charnes, A. & Cooper, W. W. (1962). Programming with linear fractional "
                  "functionals. Naval Research Logistics Quarterly, 9(3–4), 181–186.",
    "cooper_book": "Cooper, W. W., Seiford, L. M. & Tone, K. (2007). Data Envelopment Analysis: A "
                   "Comprehensive Text with Models, Applications, References and DEA-Solver "
                   "Software (2nd ed.). Springer.",
    "coelli": "Coelli, T. J., Rao, D. S. P., O'Donnell, C. J. & Battese, G. E. (2005). An "
              "Introduction to Efficiency and Productivity Analysis (2nd ed.). Springer.",
    "fried": "Fried, H. O., Lovell, C. A. K. & Schmidt, S. S. (Eds.) (2008). The Measurement of "
             "Productive Efficiency and Productivity Growth. Oxford University Press.",
    "bogetoft": "Bogetoft, P. & Otto, L. (2011). Benchmarking with DEA, SFA, and R. Springer.",
    "thanassoulis": "Thanassoulis, E. (2001). Introduction to the Theory and Application of Data "
                    "Envelopment Analysis. Kluwer.",
    "zhu": "Zhu, J. (2014). Quantitative Models for Performance Evaluation and Benchmarking "
           "(3rd ed.). Springer.",
    # ------------------------------------------------------------------------ scale and returns
    "banker84b": "Banker, R. D. (1984). Estimating most productive scale size using data "
                 "envelopment analysis. European Journal of Operational Research, 17(1), 35–44.",
    "banker_thrall": "Banker, R. D. & Thrall, R. M. (1992). Estimation of returns to scale using "
                     "data envelopment analysis. European Journal of Operational Research, 62(1), "
                     "74–84.",
    "fare_scale": "Färe, R., Grosskopf, S. & Lovell, C. A. K. (1985). The Measurement of Efficiency "
                  "of Production. Kluwer-Nijhoff.",
    # ------------------------------------------------------------------------ non-radial
    "tone01": "Tone, K. (2001). A slacks-based measure of efficiency in data envelopment analysis. "
              "European Journal of Operational Research, 130(3), 498–509.",
    "tone02": "Tone, K. (2002). A slacks-based measure of super-efficiency in data envelopment "
              "analysis. European Journal of Operational Research, 143(1), 32–41.",
    "pastor": "Pastor, J. T., Ruiz, J. L. & Sirvent, I. (1999). An enhanced DEA Russell graph "
              "efficiency measure. European Journal of Operational Research, 115(3), 596–607.",
    "cooper_sbm": "Cooper, W. W., Seiford, L. M. & Zhu, J. (Eds.) (2011). Handbook on Data "
                  "Envelopment Analysis (2nd ed.). Springer.",
    # ------------------------------------------------------------------------ ranking
    "andersen": "Andersen, P. & Petersen, N. C. (1993). A procedure for ranking efficient units in "
                "data envelopment analysis. Management Science, 39(10), 1261–1264.",
    "thrall": "Thrall, R. M. (1996). Duality, classification and slacks in DEA. Annals of "
              "Operations Research, 66(1), 109–138.",
    "seiford_zhu": "Seiford, L. M. & Zhu, J. (1999). Infeasibility of super-efficiency data "
                   "envelopment analysis models. INFOR, 37(2), 174–187.",
    "sexton": "Sexton, T. R., Silkman, R. H. & Hogan, A. J. (1986). Data envelopment analysis: "
              "critique and extensions. New Directions for Program Evaluation, 1986(32), 73–105.",
    "doyle_green": "Doyle, J. & Green, R. (1994). Efficiency and cross-efficiency in DEA: "
                   "derivations, meanings and uses. Journal of the Operational Research Society, "
                   "45(5), 567–578.",
    "liang": "Liang, L., Wu, J., Cook, W. D. & Zhu, J. (2008). Alternative secondary goals in DEA "
             "cross-efficiency evaluation. International Journal of Production Economics, 113(2), "
             "1025–1030.",
    "allen": "Allen, R., Athanassopoulos, A., Dyson, R. G. & Thanassoulis, E. (1997). Weights "
             "restrictions and value judgements in DEA. Annals of Operations Research, 73, 13–34.",
    "dyson": "Dyson, R. G., Allen, R., Camanho, A. S., Podinovski, V. V., Sarrico, C. S. & Shale, "
             "E. A. (2001). Pitfalls and protocols in DEA. European Journal of Operational "
             "Research, 132(2), 245–259.",
    "golany": "Golany, B. & Roll, Y. (1989). An application procedure for DEA. Omega, 17(3), "
              "237–250.",
    # ------------------------------------------------------------------------ undesirable outputs
    "chung": "Chung, Y. H., Färe, R. & Grosskopf, S. (1997). Productivity and undesirable outputs: "
             "a directional distance function approach. Journal of Environmental Management, 51(3), "
             "229–240.",
    "chambers": "Chambers, R. G., Chung, Y. & Färe, R. (1998). Profit, directional distance "
                "functions, and Nerlovian efficiency. Journal of Optimization Theory and "
                "Applications, 98(2), 351–364.",
    "fare_bad": "Färe, R., Grosskopf, S., Lovell, C. A. K. & Pasurka, C. (1989). Multilateral "
                "productivity comparisons when some outputs are undesirable. Review of Economics "
                "and Statistics, 71(1), 90–98.",
    "seiford_bad": "Seiford, L. M. & Zhu, J. (2002). Modeling undesirable factors in efficiency "
                   "evaluation. European Journal of Operational Research, 142(1), 16–20.",
    # ------------------------------------------------------------------------ economic efficiency
    "fare_cost": "Färe, R., Grosskopf, S. & Lovell, C. A. K. (1994). Production Frontiers. "
                 "Cambridge University Press.",
    "kumbhakar": "Kumbhakar, S. C. & Lovell, C. A. K. (2000). Stochastic Frontier Analysis. "
                 "Cambridge University Press.",
    "aigner": "Aigner, D., Lovell, C. A. K. & Schmidt, P. (1977). Formulation and estimation of "
              "stochastic frontier production function models. Journal of Econometrics, 6(1), "
              "21–37.",
    # ------------------------------------------------------------------------ productivity
    "malmquist53": "Malmquist, S. (1953). Index numbers and indifference surfaces. Trabajos de "
                   "Estadística, 4(2), 209–242.",
    "caves": "Caves, D. W., Christensen, L. R. & Diewert, W. E. (1982). The economic theory of "
             "index numbers and the measurement of input, output and productivity. Econometrica, "
             "50(6), 1393–1414.",
    "fgnz": "Färe, R., Grosskopf, S., Norris, M. & Zhang, Z. (1994). Productivity growth, technical "
            "progress, and efficiency change in industrialized countries. American Economic "
            "Review, 84(1), 66–83.",
    "ray_desli": "Ray, S. C. & Desli, E. (1997). Productivity growth, technical progress, and "
                 "efficiency change in industrialized countries: comment. American Economic "
                 "Review, 87(5), 1033–1039.",
    "grifell": "Grifell-Tatjé, E. & Lovell, C. A. K. (1995). A note on the Malmquist productivity "
               "index. Economics Letters, 47(2), 169–175.",
    "odonnell": "O'Donnell, C. J. (2012). An aggregate quantity framework for measuring and "
                "decomposing productivity change. Journal of Productivity Analysis, 38(3), "
                "255–272.",
    "charnes_window": "Charnes, A., Clark, C. T., Cooper, W. W. & Golany, B. (1984). A "
                      "developmental study of data envelopment analysis in measuring the "
                      "efficiency of maintenance units in the US Air Forces. Annals of Operations "
                      "Research, 2(1), 95–112.",
    # ------------------------------------------------------------------------ network
    "fare_network": "Färe, R. & Grosskopf, S. (2000). Network DEA. Socio-Economic Planning "
                    "Sciences, 34(1), 35–49.",
    "tone_network": "Tone, K. & Tsutsui, M. (2009). Network DEA: a slacks-based measure approach. "
                    "European Journal of Operational Research, 197(1), 243–252.",
    "kao": "Kao, C. & Hwang, S.-N. (2008). Efficiency decomposition in two-stage data envelopment "
           "analysis. European Journal of Operational Research, 185(1), 418–429.",
    # ------------------------------------------------------------------------ inference
    "simar_wilson98": "Simar, L. & Wilson, P. W. (1998). Sensitivity analysis of efficiency scores: "
                      "how to bootstrap in nonparametric frontier models. Management Science, "
                      "44(1), 49–61.",
    "simar_wilson00": "Simar, L. & Wilson, P. W. (2000). A general methodology for bootstrapping in "
                      "nonparametric frontier models. Journal of Applied Statistics, 27(6), "
                      "779–802.",
    "simar_wilson07": "Simar, L. & Wilson, P. W. (2007). Estimation and inference in two-stage, "
                      "semi-parametric models of production processes. Journal of Econometrics, "
                      "136(1), 31–64.",
    "simar_wilson11": "Simar, L. & Wilson, P. W. (2011). Two-stage DEA: caveats. Journal of "
                      "Productivity Analysis, 36(2), 205–218.",
    "banker_natarajan": "Banker, R. D. & Natarajan, R. (2008). Evaluating contextual variables "
                        "affecting productivity using data envelopment analysis. Operations "
                        "Research, 56(1), 48–58.",
    "efron": "Efron, B. & Tibshirani, R. J. (1993). An Introduction to the Bootstrap. Chapman & "
             "Hall.",
    "silverman": "Silverman, B. W. (1986). Density Estimation for Statistics and Data Analysis. "
                 "Chapman & Hall.",
    "kneip": "Kneip, A., Simar, L. & Wilson, P. W. (2008). Asymptotics and consistent bootstraps "
             "for DEA estimators in nonparametric frontier models. Econometric Theory, 24(6), "
             "1663–1697.",
    # ------------------------------------------------------------------------ composite indices
    "cherchye": "Cherchye, L., Moesen, W., Rogge, N. & Van Puyenbroeck, T. (2007). An introduction "
                "to 'benefit of the doubt' composite indicators. Social Indicators Research, 82(1), "
                "111–145.",
    "melyn": "Melyn, W. & Moesen, W. (1991). Towards a Synthetic Indicator of Macroeconomic "
             "Performance. Katholieke Universiteit Leuven.",
    "oecd": "OECD & JRC (2008). Handbook on Constructing Composite Indicators: Methodology and User "
            "Guide. OECD Publishing.",
    # ------------------------------------------------------------------------ agriculture
    "bravo": "Bravo-Ureta, B. E. & Pinheiro, A. E. (1993). Efficiency analysis of developing "
             "country agriculture: a review of the frontier function literature. Agricultural and "
             "Resource Economics Review, 22(1), 88–101.",
    "battese": "Battese, G. E. & Coelli, T. J. (1995). A model for technical inefficiency effects "
               "in a stochastic frontier production function for panel data. Empirical Economics, "
               "20(2), 325–332.",
    "ali_byerlee": "Ali, M. & Byerlee, D. (1991). Economic efficiency of small farmers in a "
                   "changing world: a survey of recent evidence. Journal of International "
                   "Development, 3(1), 1–27.",
    "fried_ag": "Fried, H. O., Lovell, C. A. K., Schmidt, S. S. & Yaisawarng, S. (2002). "
                "Accounting for environmental effects and statistical noise in data envelopment "
                "analysis. Journal of Productivity Analysis, 17(1), 157–174.",
}


def methodology(topic: str, lang: str = "en", **kw) -> tuple[str, list]:
    """The first parameter is named `topic`, not `kind`, so a reporter below may take a `kind` of
    its own (a dynamic-programming variant, a location model) without colliding with it. That
    collision is silent in the worst way: Streamlit's guard turns the TypeError into a warning and
    the page renders empty.
    """
    return {"radial": _radial, "scale": _scale, "sbm": _sbm, "super": _super, "cross": _cross,
            "directional": _dir, "economic": _econ, "malmquist": _malm, "window": _win,
            "network": _net, "bootstrap": _boot, "determinants": _det, "composite": _comp,
            "compare": _cmp}[topic](lang, **kw)


def _n(x) -> str:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    if np.isnan(x):
        return "—"
    if not np.isfinite(x):
        return "∞" if x > 0 else "−∞"
    return str(int(round(x))) if abs(x - round(x)) < 1e-9 else f"{x:,.4g}"


def _pct(x) -> str:
    try:
        return f"{100 * float(x):.1f}%"
    except (TypeError, ValueError):
        return str(x)


def _radial(lang, n=0, m=0, s=0, rts="vrs", orientation="input", efficient=0, weak=0, mean=0.0,
            enough=True, need=0, dual_gap=None, zero_weights=0, **kw):
    vrs = str(rts).lower() in ("vrs", "bcc")
    o_in = str(orientation).lower().startswith("i")
    en = (f"Efficiency was measured for {n} units against {m} input(s) and {s} output(s) by data "
          f"envelopment analysis under {'variable' if vrs else 'constant'} returns to scale, "
          f"{'input' if o_in else 'output'}-oriented. "
          f"{efficient} unit(s) are fully efficient and the mean score is {_n(mean)}. "
          + ("The input orientation asks by what common proportion every input could be cut while "
             "holding output — the right question when output is contracted by quota, contract or "
             "demand and only the inputs are the manager's to choose. "
             if o_in else
             "The output orientation asks by what common proportion output could be raised on the "
             "inputs already committed — the right question when the inputs are fixed for the "
             "season and only the yield is in play. ")
          + ("Variable returns to scale compare each unit with others of a similar size, so a small "
             "unit is not condemned for failing to match the productivity of a large one. "
             if vrs else
             "Constant returns to scale compare every unit with the best ratio in the sample "
             "whatever its size, so a unit can score badly purely for being too small or too large "
             "to be at the best scale. ")
          + "The frontier is built from the units in this sample and from nothing else. A score of "
            "1 therefore says that no observed unit, and no weighted combination of them, "
            "dominates this one — not that the unit could not do better. That is the whole meaning "
            "of DEA, and reading a 1 as 'optimal' rather than 'not dominated here' is the error "
            "the method invites most. "
          + (f"{weak} unit(s) reach a score of 1 while still carrying slack. These are only weakly "
             "efficient: a radial measure scales every input together, so waste confined to one of "
             "them is invisible to it. The second phase of the programme exposes exactly that, and "
             "the slacks-based model scores such units below 1. " if weak else
             "No unit reaches a score of 1 with slack left over, so radial efficiency and strong "
             "efficiency coincide in this sample and the radial score can be read at face value. ")
          + (f"The envelopment and multiplier forms agree to {_n(dual_gap)}; they are duals, so "
             "their agreement checks the arithmetic of the formulation rather than offering a "
             "second opinion on it. " if dual_gap is not None else "")
          + (f"{zero_weights} unit(s) reached their score while placing zero weight on at least one "
             "variable — that is, by having the model disregard it. DEA permits this by design, "
             "and it is the usual reason a weak unit appears strong. Weight restrictions or "
             "cross-efficiency are the standard remedies. " if zero_weights else "")
          + ("" if enough else
             f"There are {n} units for {m + s} variables, against a usual minimum of {need}. Below "
             "that threshold the method runs out of room to discriminate: units become efficient by "
             "being unusual rather than by being good, and the share on the frontier is inflated. "
             "The scores here describe this sample; they are not a ranking.")
          + "The frontier has no standard error of its own in this model, so a difference of a few "
            "hundredths between two units should not be read as a real difference. The bootstrap "
            "gives the interval that settles it.")
    ar = (f"قيست الكفاءة لـ{n} وحدة في مقابل {m} مُدخَلاً و{s} مُخرَجاً بتحليل مغلف البيانات في ظل "
          f"عوائد حجم {'متغيرة' if vrs else 'ثابتة'}، بتوجيه {'المدخلات' if o_in else 'المخرجات'}. "
          f"و{efficient} وحدة كفؤة تماماً، ومتوسط الدرجة {_n(mean)}. "
          + ("ويسأل توجيه المدخلات: بأي نسبةٍ مشتركة يمكن خفض كل مُدخَل مع تثبيت المُخرَج — وهو "
             "السؤال الصحيح حين يكون المُخرَج مقيَّداً بحصةٍ أو تعاقدٍ أو طلب، ولا يملك المدير إلا "
             "المدخلات. "
             if o_in else
             "ويسأل توجيه المخرجات: بأي نسبةٍ مشتركة يمكن رفع المُخرَج بالمدخلات الملتزَم بها "
             "أصلاً — وهو السؤال الصحيح حين تكون المدخلات ثابتةً للموسم ولا يبقى إلا الغلّة. ")
          + ("وعوائد الحجم المتغيرة تقارن كل وحدة بأخرياتٍ قريبةٍ منها حجماً، فلا تُدان وحدةٌ صغيرة "
             "لعجزها عن مجاراة إنتاجية الكبيرة. "
             if vrs else
             "وعوائد الحجم الثابتة تقارن كل وحدة بأفضل نسبةٍ في العينة أيّاً كان حجمها، فقد تسوء "
             "درجة وحدةٍ لمجرد أنها أصغر أو أكبر من الحجم الأمثل. ")
          + "والحدّ مبنيٌّ من وحدات هذه العينة ولا شيء غيرها. فالدرجة 1 تعني أن لا وحدةً مرصودة ولا "
            "توليفةً موزونة منها تسيطر على هذه الوحدة — لا أنها بلغت أقصى ما يمكن. وهذا هو معنى "
            "التحليل كله، وقراءة الواحد على أنه «الأمثل» بدل «غير مُسيطَر عليه هنا» هي أكثر "
            "الأخطاء التي تستدرج إليها الطريقة. "
          + (f"و{weak} وحدة تبلغ الدرجة 1 ومعها فائضٌ باقٍ. وهذه كفؤة ضعيفاً فحسب: فالقياس الشعاعي "
             "يُغيّر كل المدخلات معاً، فالهدر المحصور في واحدٍ منها لا يراه. والمرحلة الثانية من "
             "البرنامج تكشف ذلك بالضبط، والنموذج المعتمد على الفوائض يعطيها أقلّ من 1. " if weak else
             "ولا وحدة تبلغ 1 ومعها فائض، فتتطابق الكفاءة الشعاعية والكفاءة القوية في هذه العينة "
             "وتُقرأ الدرجة الشعاعية كما هي. ")
          + (f"وتتفق صيغة التغليف وصيغة المضاعِفات حتى {_n(dual_gap)}؛ وهما ثنويّتان، فاتفاقهما يفحص "
             "حساب الصياغة لا أن يقدّم رأياً ثانياً فيها. " if dual_gap is not None else "")
          + (f"و{zero_weights} وحدة بلغت درجتها بوزنٍ صفري على متغيرٍ واحد على الأقل — أي بإهمال "
             "النموذج له. والتحليل يُجيز ذلك بتصميمه، وهو السبب المعتاد في ظهور وحدةٍ ضعيفة قوية. "
             "وقيود الأوزان أو الكفاءة التقاطعية هما العلاجان المعتادان. " if zero_weights else "")
          + ("" if enough else
             f"وهناك {n} وحدة في مقابل {m + s} متغيراً، والحدّ الأدنى المعتاد {need}. ودون تلك "
             "العتبة تنفد قدرة الطريقة على التمييز: فتصير الوحدة كفؤةً لأنها غير مألوفة لا لأنها "
             "جيدة، وتتضخم نسبة من هم على الحدّ. والدرجات هنا تصف هذه العينة ولا تُعدّ ترتيباً.")
          + "وليس للحدّ خطأ معياري خاص به في هذا النموذج، فلا ينبغي قراءة فرقٍ من أجزاء المئة بين "
            "وحدتين على أنه فرقٌ حقيقي. والبوتستراب يعطي المجال الذي يحسم ذلك.")
    return (ar if lang == "ar" else en), [REFS["farrell"], REFS["charnes78"], REFS["banker84"],
                                          REFS["cooper_book"], REFS["dyson"]]


def _scale(lang, mean_crs=0.0, mean_vrs=0.0, mean_se=0.0, irs=0, drs=0, crs_n=0, **kw):
    en = (f"Technical efficiency averages {_n(mean_crs)} under constant returns. It factorises "
          f"exactly into pure technical efficiency of {_n(mean_vrs)} and scale efficiency of "
          f"{_n(mean_se)}: CRS = VRS × SE, an identity rather than an approximation, so the two "
          "losses account for the whole gap by construction. "
          "The split is what makes the result actionable. Pure technical efficiency is management: "
          "the same output from fewer inputs, at whatever size the unit happens to be. Scale "
          "efficiency is size itself: the unit may be run impeccably and still be too small or too "
          "large to reach the productivity the technology allows. "
          f"{crs_n} unit(s) operate at the most productive scale, {irs} face increasing returns and "
          f"are too small, and {drs} face decreasing returns and are too large. "
          "The direction is settled by the non-increasing-returns score, which is the standard test "
          "and not a judgement: where it equals the constant-returns score the unit is on the "
          "decreasing side, otherwise the increasing side. "
          "A unit facing increasing returns cannot act on advice to manage better, because its "
          "problem is not management. Telling a two-feddan holding to raise its productivity to the "
          "level of a thirty-feddan one is asking it to stop being what it is — and land, water "
          "quota, capital and family labour are fixed in the short run, which is why scale "
          "inefficiency persists for years without anyone behaving irrationally. "
          "Where scale is genuinely fixed, the variable-returns score is the fair measure of "
          "performance and the constant-returns score is not.")
    ar = (f"متوسط الكفاءة الفنية {_n(mean_crs)} في ظل العوائد الثابتة. وهي تتحلل بالضبط إلى كفاءة "
          f"فنية خالصة {_n(mean_vrs)} وكفاءة حجم {_n(mean_se)}: فالعلاقة CRS = VRS × SE متطابقة لا "
          "تقريب، فيستغرق الفقدان معاً الفجوة كلها ببنائهما. "
          "والتفريق هو ما يجعل النتيجة قابلةً للعمل بها. فالكفاءة الفنية الخالصة إدارة: المُخرَج "
          "نفسه بمدخلاتٍ أقل، عند أي حجمٍ كانت عليه الوحدة. وكفاءة الحجم هي الحجم نفسه: فقد تُدار "
          "الوحدة إدارةً لا تُعاب وتبقى أصغر أو أكبر من أن تبلغ الإنتاجية التي تسمح بها التقانة. "
          f"و{crs_n} وحدة تعمل عند الحجم الأكثر إنتاجية، و{irs} تواجه عوائد متزايدة فهي أصغر مما "
          f"ينبغي، و{drs} تواجه عوائد متناقصة فهي أكبر مما ينبغي. "
          "وتحسم الاتجاهَ درجةُ العوائد غير المتزايدة، وهي الاختبار القياسي لا حكماً تقديرياً: فحيث "
          "تساوي درجةَ العوائد الثابتة تكون الوحدة في الجانب المتناقص، وإلا ففي المتزايد. "
          "والوحدة التي تواجه عوائد متزايدة لا تستطيع العمل بمشورةٍ تقول «أحسِن الإدارة»، لأن "
          "مشكلتها ليست الإدارة. ومطالبة حيازةٍ من فدّانين برفع إنتاجيتها إلى مستوى حيازةٍ من ثلاثين "
          "فدّاناً مطالبةٌ لها بأن تكفّ عن كونها ما هي — والأرض وحصة المياه ورأس المال والعمل "
          "العائلي ثوابت في المدى القصير، ولهذا تستمر عدم كفاءة الحجم سنوات دون أن يتصرف أحدٌ بلا "
          "عقلانية. "
          "وحيث يكون الحجم ثابتاً فعلاً تكون درجة العوائد المتغيرة هي القياس العادل للأداء، ودرجة "
          "العوائد الثابتة ليست كذلك.")
    return (ar if lang == "ar" else en), [REFS["banker84"], REFS["banker84b"],
                                          REFS["banker_thrall"], REFS["coelli"]]


def _sbm(lang, mean_sbm=0.0, mean_radial=0.0, hidden=0, n=0, **kw):
    en = (f"The slacks-based measure averages {_n(mean_sbm)} against a radial mean of "
          f"{_n(mean_radial)}. It is never the higher of the two, because it counts the slacks the "
          "radial measure steps over. "
          "The radial measure has one blind spot and it is structural: it scales every input by the "
          "same factor, so it can only see waste that is spread evenly across them. A unit that "
          "uses exactly the right land and twice the water it needs cannot be improved "
          "proportionally — cutting both would take its land below what the frontier requires — so "
          "the radial model scores it 1 and calls it efficient. The waste is real and the measure "
          "cannot represent it. "
          f"{hidden} of {n} unit(s) are in exactly that position here. "
          "The slacks-based measure counts every excess input and every missing output directly, so "
          "a unit scores 1 only when nothing at all can be improved. That is Koopmans efficiency, "
          "the stricter and older definition, and the radial score is a relaxation of it. "
          "The programme is a ratio of mean input excess to mean output shortfall, which is not "
          "linear; the Charnes-Cooper substitution turns it into a linear programme whose optimum "
          "is exact. The score is therefore solved, not searched for, and does not depend on a "
          "starting point. It is also units-invariant: measuring an input in tonnes rather than "
          "kilograms leaves it unchanged, which a plain sum of slacks would not survive.")
    ar = (f"متوسط القياس المعتمد على الفوائض {_n(mean_sbm)} في مقابل متوسطٍ شعاعي {_n(mean_radial)}. "
          "وهو لا يكون الأعلى أبداً، لأنه يعدّ الفوائض التي يتخطاها القياس الشعاعي. "
          "وللقياس الشعاعي نقطة عمياء واحدة وهي بنيوية: فهو يضرب كل مُدخَل في المعامل نفسه، فلا يرى "
          "إلا الهدر الموزَّع بالتساوي عليها. فالوحدة التي تستخدم الأرض الصحيحة تماماً وضعف ما "
          "تحتاجه من المياه لا يمكن تحسينها تناسبياً — إذ خفضهما معاً يُنزل أرضها دون ما يتطلبه "
          "الحدّ — فيعطيها النموذج الشعاعي 1 ويسمّيها كفؤة. والهدر حقيقي والقياس عاجز عن تمثيله. "
          f"و{hidden} من {n} وحدة في هذا الوضع بالضبط هنا. "
          "والقياس المعتمد على الفوائض يعدّ كل مُدخَلٍ زائد وكل مُخرَجٍ ناقص مباشرةً، فلا تبلغ الوحدة "
          "1 إلا إذا لم يبقَ شيء قابل للتحسين البتة. وتلك كفاءة كوبمانز، وهي التعريف الأقدم والأشد، "
          "والدرجة الشعاعية تخفيفٌ له. "
          "والبرنامج نسبةُ متوسط فائض المدخلات إلى متوسط نقص المخرجات، وهي غير خطية؛ وتحويل "
          "تشارنز-كوبر يجعلها برنامجاً خطياً حلّه الأمثل دقيق. فالدرجة محلولة لا مبحوث عنها، ولا "
          "تعتمد على نقطة بداية. وهي كذلك ثابتة أمام تغيير الوحدات: فقياس مُدخَلٍ بالأطنان بدل "
          "الكيلوجرامات لا يغيّرها، وهو ما لا ينجو منه مجموع الفوائض البسيط.")
    return (ar if lang == "ar" else en), [REFS["tone01"], REFS["koopmans"], REFS["charnes_cc"],
                                          REFS["pastor"]]


def _super(lang, tied=0, infeasible=0, top=None, top_score=None, **kw):
    en = (f"Ordinary DEA leaves {tied} unit(s) tied at 1, which no ranking can use. Super-efficiency "
          "scores each unit against the frontier built without it, so an efficient unit can exceed "
          "1 and the excess says how far its inputs could rise before another unit would overtake "
          "it. "
          + (f"The highest is {top} at {_n(top_score)}. " if top else "")
          + (f"{infeasible} unit(s) have no feasible score. Under variable returns that happens "
             "when a unit is extreme in some direction: remove it and there is nothing left to "
             "compare against. Infeasibility means the unit is unusual, not that it is infinitely "
             "efficient, and it must not be placed first by default. " if infeasible else
             "Every unit has a feasible score, which is not guaranteed: under variable returns an "
             "extreme unit can leave nothing to compare against once it is removed. ")
          + "The measure ranks; it does not measure. The distance above 1 has no reading as output "
            "forgone or cost saved, so only the ordering should be taken from it. "
          + "It is also sensitive to outliers by construction, and this is the caution that "
            "matters: a unit is rewarded precisely for being unlike the others, so a mistyped input "
            "produces a spectacular score rather than an obvious error. Any unit far above 1 should "
            "be checked against its raw data before it is reported, and cross-efficiency is the "
            "steadier alternative where the ranking carries weight.")
    ar = (f"يترك التحليل المعتاد {tied} وحدة متعادلة عند 1، ولا ينتفع ترتيبٌ بذلك. والكفاءة الفائقة "
          "تُقيّم كل وحدة في مقابل حدٍّ مبنيٍّ بدونها، فتستطيع الوحدة الكفؤة تجاوز 1، ويقول الفائض كم "
          "يمكن أن ترتفع مدخلاتها قبل أن تسبقها أخرى. "
          + (f"وأعلاها {top} عند {_n(top_score)}. " if top else "")
          + (f"و{infeasible} وحدة بلا درجة ممكنة. ويقع ذلك في ظل العوائد المتغيرة حين تكون الوحدة "
             "متطرفةً في اتجاهٍ ما: فإذا حُذفت لم يبقَ ما يُقارَن بها. وعدم الإمكان يعني أن الوحدة "
             "غير مألوفة لا أنها لانهائية الكفاءة، فلا توضع أولاً تلقائياً. " if infeasible else
             "ولكل وحدة درجة ممكنة، وهذا غير مضمون: ففي ظل العوائد المتغيرة قد لا تترك وحدةٌ "
             "متطرفة ما يُقارَن بها بعد حذفها. ")
          + "والمقياس يرتّب ولا يقيس. فالمسافة فوق 1 لا تُقرأ مُخرَجاً ضائعاً ولا كلفةً موفَّرة، فلا "
            "يُؤخذ منها إلا الترتيب. "
          + "وهو كذلك حساس للقيم الشاذة ببنائه، وهذا هو التحذير المهم: فالوحدة تُكافأ تحديداً على "
            "كونها غير شبيهةٍ بالبقية، فالمُدخَل المكتوب خطأً يُنتج درجةً باهرة لا خطأً ظاهراً. "
            "فكل وحدة تعلو 1 كثيراً ينبغي مراجعتها في بياناتها الخام قبل إعلانها، والكفاءة "
            "التقاطعية هي البديل الأثبت حيث يكون للترتيب وزن.")
    return (ar if lang == "ar" else en), [REFS["andersen"], REFS["seiford_zhu"], REFS["thrall"],
                                          REFS["zhu"]]


def _cross(lang, tied=0, n=0, mean_cross=0.0, mode="benevolent", maverick=None, **kw):
    agg = str(mode).lower().startswith("a")
    en = (f"Self-appraisal leaves {tied} of {n} unit(s) at 1; the cross-efficiency average separates "
          f"all of them, with a mean of {_n(mean_cross)}. "
          "DEA is generous because every unit picks the weights that flatter it most: a unit can "
          "reach 1 by putting all the weight on the one thing it happens to do well and none on "
          "the rest. Cross efficiency asks how the unit looks under *every other unit's* chosen "
          "weights as well, and averages. That is much harder to engineer, and it breaks the ties "
          "without the instability of super-efficiency. "
          "Cross efficiency is always at or below self-appraisal, since a unit's own weights are "
          "the kindest available to it. The gap between the two is the maverick index: a large "
          "value marks a unit that looks good only under its own weighting. "
          + (f"The most extreme here is {maverick}. " if maverick else "")
          + "Such a unit is a poor benchmark, however high its own score, and that is worth knowing "
            "before a target is set from it. "
          + "The optimal weights are rarely unique, so a secondary objective has to settle them or "
            "the answer would depend on the solver. The {'aggressive' if agg else 'benevolent'} "
            "choice was used here: " + ("aggressive weights keep the unit's own score and then "
                                        "minimise the others', benevolent weights maximise them. "
                                        if agg else
                                        "benevolent weights keep the unit's own score and then "
                                        "maximise the others', aggressive weights minimise them. ")
          + "The two bracket the result, and running both is the honest practice — where they give "
            "different orderings, the ranking is an artefact of that choice and should not be "
            "presented as a finding.")
    ar = (f"يترك التقييم الذاتي {tied} من {n} وحدة عند 1؛ ومتوسط الكفاءة التقاطعية يفصل بينها كلها، "
          f"بمتوسطٍ قدره {_n(mean_cross)}. "
          "والتحليل متساهل لأن كل وحدة تختار الأوزان الأكثر تملُّقاً لها: فقد تبلغ 1 بوضع الوزن كله "
          "على الشيء الوحيد الذي تُجيده ولا شيء على الباقي. والكفاءة التقاطعية تسأل كيف تبدو "
          "الوحدة بأوزان **كل وحدة أخرى** أيضاً، ثم تتوسّط. وهذا أصعب كثيراً على التدبير، ويفكّ "
          "التعادل بلا اضطراب الكفاءة الفائقة. "
          "والكفاءة التقاطعية عند التقييم الذاتي أو دونه دائماً، إذ إن أوزان الوحدة نفسها أرأف ما "
          "تجد. والفجوة بينهما هي مؤشر التفرّد: فقيمته الكبيرة تعلّم وحدةً لا تبدو حسنةً إلا بوزنها "
          "الخاص. "
          + (f"وأشدّها هنا {maverick}. " if maverick else "")
          + "ومثل هذه الوحدة مرجعٌ رديء مهما علت درجتها، ويجدر معرفة ذلك قبل اشتقاق هدفٍ منها. "
          + "والأوزان المثلى نادراً ما تكون وحيدة، فلا بد من هدفٍ ثانوي يحسمها وإلا اعتمد الجواب "
            f"على الحلّال. والخيار المستخدَم هنا {'عدواني' if agg else 'خيّر'}: "
          + ("فالأوزان العدوانية تُبقي درجة الوحدة نفسها ثم تُدنّي درجات الأخريات، والخيّرة "
             "تُعظّمها. " if agg else
             "فالأوزان الخيّرة تُبقي درجة الوحدة نفسها ثم تُعظّم درجات الأخريات، والعدوانية "
             "تُدنّيها. ")
          + "والاثنان يحصران النتيجة، وتشغيلهما معاً هو الممارسة الصادقة — فحيث يعطيان ترتيبَين "
            "مختلفَين يكون الترتيب أثراً لذلك الخيار ولا يُقدَّم نتيجةً.")
    return (ar if lang == "ar" else en), [REFS["sexton"], REFS["doyle_green"], REFS["liang"],
                                          REFS["allen"]]


def _dir(lang, n=0, frontier=0, mean_beta=0.0, shift=None, bad_names=None, **kw):
    joined = "، ".join(map(str, bad_names or [])) if lang == "ar" else \
        ", ".join(map(str, bad_names or []))
    bads = joined or ("المُخرَج غير المرغوب" if lang == "ar" else "the undesirable output")
    en = (f"{frontier} of {n} unit(s) sit on the environmental frontier and the mean directional "
          f"inefficiency is {_n(mean_beta)}: that is the common proportion by which the good output "
          f"could rise and {bads} fall at the same time. β = 0 is efficient, and the measure has no "
          "upper bound. "
          "The modelling decision that matters is disposability. Treating an undesirable output as "
          "an ordinary input is the common shortcut and it gives the wrong answer, because it "
          "implies the bad output can be cut while the good one is held — free abatement. It "
          "cannot: the two are produced together, and reducing emissions costs output. The "
          "directional model holds the undesirable output *weakly* disposable, which is the formal "
          "statement of exactly that: reduction is possible, and it is not free. "
          + (f"Ignoring the undesirable output entirely would move the mean score by {_n(shift)}. "
             "That difference is the whole content of the environmental adjustment, and quoting it "
             "is more useful than presenting the adjusted score on its own. "
             if shift is not None else "")
          + "The direction vector is a choice and the score depends on it. Expanding the good "
            "output and contracting the bad in equal proportion is the conventional default and it "
            "embeds a judgement: that a one percent cut in emissions is worth a one percent rise "
            "in output. Where a shadow price or a policy target implies another trade-off, the "
            "direction should be set to match it, and the default should not be left unexamined "
            "merely because it is the default.")
    ar = (f"تقع {frontier} من {n} وحدة على الحدّ البيئي، ومتوسط عدم الكفاءة الاتجاهية {_n(mean_beta)}: "
          f"وهي النسبة المشتركة التي يمكن بها رفع المُخرَج المرغوب وخفض {bads} في آنٍ واحد. "
          "وβ = 0 كفاءة، وليس للمقياس حدٌّ أعلى. "
          "وقرار النمذجة المهم هو قابلية التخلص. فمعاملة المُخرَج غير المرغوب كمُدخَلٍ عادي هو "
          "الاختصار الشائع وهو يعطي جواباً خاطئاً، لأنه يفترض إمكان خفض المُخرَج السيئ مع تثبيت "
          "الجيد — أي خفضاً مجانياً. وهذا متعذّر: فالاثنان يُنتجان معاً، وخفض الانبعاث يكلّف "
          "مُخرَجاً. والنموذج الاتجاهي يجعل المُخرَج غير المرغوب قابلاً للتخلص **ضعيفاً**، وهي "
          "الصياغة الصورية لذلك بالضبط: الخفض ممكن وليس مجانياً. "
          + (f"وإهمال المُخرَج غير المرغوب كلياً يُزيح متوسط الدرجة بمقدار {_n(shift)}. وهذا الفرق "
             "هو مضمون التعديل البيئي كله، وذكره أنفع من عرض الدرجة المعدَّلة وحدها. "
             if shift is not None else "")
          + "ومتجه الاتجاه اختيار، والدرجة تعتمد عليه. وتوسيع المُخرَج الجيد وتقليص السيئ بنسبةٍ "
            "واحدة هو الافتراضي المتعارف عليه، وهو يُضمِر حكماً: أن خفض الانبعاث واحداً بالمئة يعادل "
            "رفع المُخرَج واحداً بالمئة. وحيث يقتضي سعرٌ ظلّي أو هدفٌ سياساتي مقايضةً أخرى ينبغي ضبط "
            "الاتجاه عليها، ولا يُترك الافتراضي بلا فحصٍ لمجرد كونه الافتراضي.")
    return (ar if lang == "ar" else en), [REFS["chung"], REFS["chambers"], REFS["fare_bad"],
                                          REFS["seiford_bad"]]


def _econ(lang, mean_ce=None, mean_te=None, mean_ae=None, mean_re=None, overspend=None, **kw):
    if mean_ce is None and mean_re is None:      # the general statement, when no run is attached
        en = ("Economic efficiency asks a question technical efficiency cannot: not whether the "
              "unit is wasting quantities, but whether it is buying the right mix given what "
              "things cost. Cost efficiency is the ratio of the least cost at which this output "
              "could have been produced, at these prices, to the cost actually incurred; revenue "
              "efficiency is its mirror on the output side. Each factorises into a technical part "
              "and an allocative residual, and the identity CE = TE × AE is definitional rather "
              "than estimated. ")
        ar = ("تسأل الكفاءة الاقتصادية سؤالاً لا تبلغه الكفاءة الفنية: لا هل تُهدر الوحدة كمّيات، "
              "بل هل تشتري التوليفة الصحيحة بالنظر إلى أثمان الأشياء. فكفاءة التكلفة نسبةُ أقلّ "
              "كلفةٍ كان يمكن بها إنتاج هذا المُخرَج، بهذه الأسعار، إلى الكلفة المتحمَّلة فعلاً؛ "
              "وكفاءة الإيراد مرآتها في جانب المخرجات. وكلٌّ منهما تتحلل إلى جزءٍ فنيٍّ وبواقٍ "
              "تخصيصي، والمتطابقة CE = TE × AE تعريفية لا مقدَّرة. ")
    else:
        en = ""
        ar = ""
    if mean_ce is not None:
        en += (f"Mean cost efficiency is {_n(mean_ce)}, which factorises into technical efficiency "
               f"of {_n(mean_te)} and allocative efficiency of {_n(mean_ae)}. The identity "
               "CE = TE × AE is definitional, so the allocative part is computed as the residual "
               "and the three can never disagree. "
               "The split decides what the recommendation should say. The technical part is waste: "
               "the same output could come from fewer inputs, and that answers to management. The "
               "allocative part is the wrong mix for the prices actually faced: nothing is wasted, "
               "but a unit is using hired labour where machinery is cheaper, or water where "
               "fertiliser would go further. That answers to prices, credit and availability, not "
               "to effort. A farm can be technically perfect and allocatively poor, and telling it "
               "to work harder would be advice aimed at the wrong problem. "
               + (f"The average overspend is {_n(overspend)}. " if overspend is not None else ""))
        ar += (f"متوسط كفاءة التكلفة {_n(mean_ce)}، وهي تتحلل إلى كفاءة فنية {_n(mean_te)} وكفاءة "
               f"تخصيصية {_n(mean_ae)}. والمتطابقة CE = TE × AE تعريفية، فيُحسب الجزء التخصيصي "
               "بالطرح ولا يمكن للثلاثة أن تتخالف. "
               "والتفريق يحدد ما ينبغي أن تقوله التوصية. فالجزء الفني هدر: المُخرَج نفسه كان يمكن "
               "بمدخلاتٍ أقل، وذلك شأن الإدارة. والجزء التخصيصي توليفةٌ خاطئة للأسعار المواجَهة "
               "فعلاً: لا شيء مُهدَر، لكن الوحدة تستخدم عمالةً مأجورة حيث الآلة أرخص، أو مياهاً حيث "
               "السماد أجدى. وذلك شأن الأسعار والائتمان والإتاحة لا شأن الجهد. فقد تكون المزرعة "
               "كاملة فنياً ضعيفة تخصيصياً، ومطالبتها بمزيد من الجهد مشورةٌ موجَّهة إلى المشكلة "
               "الخطأ. "
               + (f"ومتوسط الإنفاق الزائد {_n(overspend)}. " if overspend is not None else ""))
    if mean_re is not None:
        en += (f"Mean revenue efficiency is {_n(mean_re)}. The allocative part on this side is the "
               "output mix: a unit can produce as much as its inputs technically allow and still "
               "be selling the wrong combination for the prices on offer. ")
        ar += (f"ومتوسط كفاءة الإيراد {_n(mean_re)}. والجزء التخصيصي في هذا الجانب هو توليفة "
               "المخرجات: فقد تنتج الوحدة كل ما تسمح به مدخلاتها فنياً وتبيع مع ذلك التوليفة "
               "الخطأ للأسعار المعروضة. ")
    en += ("Prices are taken as known and constant within a unit. Where they vary by quality, "
           "season or buyer — which is the normal case in agriculture — that measurement error "
           "enters cost efficiency and is absorbed almost entirely by the allocative residual. The "
           "technical component is the more robust of the two for that reason, and where price data "
           "are weak it is the one to lead with.")
    ar += ("والأسعار مأخوذة معلومةً وثابتةً داخل الوحدة. وحيث تتباين بالجودة أو الموسم أو المشتري — "
           "وهي الحالة المعتادة في الزراعة — يدخل خطأ القياس ذاك في كفاءة التكلفة ويمتصّه البواقي "
           "التخصيصي كلّه تقريباً. ولهذا يكون المكوّن الفني أمتن الاثنين، وحيث تضعف بيانات الأسعار "
           "يكون هو ما يُقدَّم أولاً.")
    return (ar if lang == "ar" else en), [REFS["farrell"], REFS["fare_cost"], REFS["coelli"],
                                          REFS["cooper_book"]]


def _malm(lang, mean_m=1.0, mean_ec=1.0, mean_tc=1.0, grew=0.0, periods=0, dropped=0, **kw):
    en = (f"Total factor productivity changed by a factor of {_n(mean_m)} a period "
          f"({_pct(mean_m - 1)} a period), and {_pct(grew)} of the unit-periods improved. "
          f"The change splits into catching up with the frontier ({_n(mean_ec)}) and the frontier "
          f"itself moving ({_n(mean_tc)}). "
          + ("Most of the growth is units closing the gap to the best performers. That is "
             "diffusion: it is real growth, but it is bounded — once the gap is closed it stops, "
             "and it cannot be the basis of a long-run projection."
             if mean_ec > mean_tc else
             "Most of the growth is the frontier itself moving out, which is innovation and does "
             "not exhaust itself in the same way. It also means the laggards are not catching up, "
             "so the spread between units is widening even as the average improves.") + " "
          + "Under variable returns the catching-up term splits again, into pure efficiency change "
            "and scale change — worth separating, because a unit can raise its measured "
            "productivity purely by growing into a better size while managing no better than "
            "before. "
          + "Four distance functions are needed for each unit and each pair of periods, two of "
            "them mixed: this period's data against last period's technology and the reverse. The "
            "mixed ones can be infeasible under variable returns, which is why the index is "
            "conventionally computed under constant returns, and that convention is followed here "
            "with the variable-returns components reported beside it rather than instead of it. "
          + "The averages are geometric, as a ratio index requires. The arithmetic mean of 1.25 "
            "and 0.8 is 1.025, implying growth where a rise of a quarter followed by a fall of a "
            "fifth leaves output exactly where it began; the geometric mean correctly returns 1. "
          + f"The comparisons are chained across {periods} periods, so the index is not transitive: "
            "comparing the first period with the last directly need not equal the product of the "
            "steps between them. Where a transitive comparison is needed, a common base period or "
            "the Färe-Primont index is the fix. "
          + (f"{dropped} unit(s) are missing from at least one period and were dropped from that "
             "comparison. An unbalanced panel changes which units define the frontier from period "
             "to period, so consecutive comparisons are made against different reference sets and "
             "part of the measured change belongs to the sample rather than to the farms."
             if dropped else
             "The panel is balanced, so the same units define the frontier throughout and the "
             "comparison is not contaminated by changes in the sample."))
    ar = (f"تغيّرت إنتاجية العوامل الكلية بمعامل {_n(mean_m)} في الفترة ({_pct(mean_m - 1)} في "
          f"الفترة)، وتحسّنت {_pct(grew)} من حالات الوحدة-الفترة. "
          f"وينقسم التغير إلى اللحاق بالحدّ ({_n(mean_ec)}) وإزاحة الحدّ نفسه ({_n(mean_tc)}). "
          + ("ومعظم النمو وحداتٌ تُغلق الفجوة مع الأفضل. وذلك انتشار: نموٌّ حقيقي لكنه محدود — "
             "فمتى أُغلقت الفجوة توقف، ولا يصلح أساساً لإسقاطٍ طويل الأجل."
             if mean_ec > mean_tc else
             "ومعظم النمو إزاحة الحدّ نفسه إلى الخارج، وذلك ابتكار لا ينفد بالطريقة نفسها. وهو "
             "يعني أيضاً أن المتأخرين لا يلحقون، فتتسع المسافة بين الوحدات مع تحسّن المتوسط.") + " "
          + "وفي ظل العوائد المتغيرة ينقسم حدّ اللحاق مرةً أخرى إلى تغيّرٍ فنيٍّ خالص وتغيّرٍ في "
            "الحجم — ويجدر فصلهما، لأن الوحدة قد ترفع إنتاجيتها المقيسة بمجرد نموّها إلى حجمٍ أفضل "
            "دون أن تُحسِن الإدارة عمّا كانت. "
          + "وتلزم أربع دوال مسافة لكل وحدة ولكل زوج فترات، اثنتان منها مختلطتان: بيانات هذه "
            "الفترة في مقابل تقانة الفترة الماضية والعكس. والمختلطتان قد تتعذران في ظل العوائد "
            "المتغيرة، ولهذا يُحسب المؤشر اصطلاحاً في ظل العوائد الثابتة، وهو الاصطلاح المتَّبع "
            "هنا مع عرض مكوّنات العوائد المتغيرة بجانبه لا بدلاً منه. "
          + "والمتوسطات هندسية، كما يقتضي مؤشرٌ نسبي. فالمتوسط الحسابي لـ1.25 و0.8 هو 1.025، "
            "فيُوحي بنموٍّ حيث يترك ارتفاعٌ بالربع يتبعه انخفاضٌ بالخُمس المُخرَجَ حيث بدأ تماماً؛ "
            "والمتوسط الهندسي يعيد 1 على الصواب. "
          + f"والمقارنات متسلسلة عبر {periods} فترة، فالمؤشر غير متعدٍّ: فمقارنة الفترة الأولى "
            "بالأخيرة مباشرةً لا تلزم مساواتها حاصلَ ضرب الخطوات بينهما. وحيث تلزم مقارنة متعدّية "
            "تكون فترة أساسٍ مشتركة أو مؤشر Färe-Primont هي العلاج. "
          + (f"و{dropped} وحدة غائبة عن فترةٍ واحدة على الأقل فحُذفت من تلك المقارنة. واللوحة غير "
             "المتوازنة تُغيّر الوحدات التي تحدّد الحدّ من فترةٍ لأخرى، فتُجرى المقارنات المتتالية "
             "في مقابل مجموعات مرجعية مختلفة ويعود جزءٌ من التغير المقيس إلى العينة لا إلى المزارع."
             if dropped else
             "واللوحة متوازنة، فالوحدات نفسها تحدّد الحدّ طوال الفترة ولا تلوّث المقارنةَ تغيّراتُ "
             "العينة."))
    return (ar if lang == "ar" else en), [REFS["malmquist53"], REFS["caves"], REFS["fgnz"],
                                          REFS["ray_desli"]]


def _win(lang, periods=0, windows=0, width=3, max_spread=None, who=None, **kw):
    en = (f"{periods} periods were covered by {windows} overlapping windows of {width}, so each "
          f"unit-year receives up to {width} scores rather than one. "
          "The reason is sample size. A single year rarely holds enough units to discriminate, and "
          "a frontier estimated from a handful of observations puts most of them on it. Pooling "
          "consecutive periods treats a unit in one year and the same unit in the next as separate "
          "observations, which multiplies the sample and lets a slow change in performance become "
          "visible. "
          "The price is an assumption: the technology does not move within a window. A wider window "
          "discriminates better and is less plausible, and the two cannot be improved together. "
          + (f"The widest spread for a single unit-year is {_n(max_spread)}"
             + (f", for {who}" if who else "") + ". " if max_spread is not None else "")
          + "The spread across the windows a unit-year appears in is the diagnostic for that "
            "assumption, and it is the real output of the method. A tight spread means the score "
            "is stable whichever neighbours it is compared against. A wide one means the score "
            "depends on the window and should be reported as a range, not as a number — and if "
            "many units show a wide spread, the window is too wide for the pace of technical "
            "change in this sector. "
          + "A unit's own past is treated as a competitor, which is what buys the discrimination "
            "and is also the thing to defend. Over three or four seasons it is reasonable. Over a "
            "decade of mechanisation or a change of variety it is not, and the fix is a narrower "
            "window or the Malmquist index, which is built for exactly that comparison.")
    ar = (f"غُطّيت {periods} فترة بـ{windows} نافذة متداخلة عرضها {width}، فتنال كل وحدة-سنة حتى "
          f"{width} درجات بدل واحدة. "
          "والسبب حجم العينة. فالسنة الواحدة نادراً ما تضم وحداتٍ تكفي للتمييز، والحدّ المقدَّر من "
          "حفنة مشاهدات يضع معظمها عليه. وتجميع الفترات المتتالية يعامل الوحدة في سنةٍ والوحدة "
          "نفسها في التالية كمشاهدتين منفصلتين، فيتضاعف حجم العينة ويظهر التغير البطيء في الأداء. "
          "والثمن افتراض: ألّا تتحرك التقانة داخل النافذة. والنافذة الأوسع تميّز أفضل وتقلّ "
          "معقوليتها، ولا يمكن تحسين الاثنين معاً. "
          + (f"وأوسع تشتُّتٍ لوحدة-سنةٍ واحدة {_n(max_spread)}" + (f"، لـ{who}" if who else "")
             + ". " if max_spread is not None else "")
          + "والتشتُّت عبر النوافذ التي تظهر فيها الوحدة-السنة هو مقياس ذلك الافتراض، وهو الناتج "
            "الحقيقي للطريقة. فالتشتُّت الضيق يعني درجةً مستقرة أيّاً كان الجيران المقارَن بهم. "
            "والواسع يعني درجةً تعتمد على النافذة فتُعرض مجالاً لا رقماً — وإن اتسع التشتُّت عند "
            "وحداتٍ كثيرة كانت النافذة أوسع من وتيرة التغير التقني في هذا القطاع. "
          + "ويُعامَل ماضي الوحدة نفسها كمنافس، وهو ما يشتري التمييز وهو أيضاً ما يلزم الدفاع عنه. "
            "فعلى ثلاثة مواسم أو أربعة يكون معقولاً. وعلى عقدٍ من المَكننة أو تغيّرٍ في الصنف لا "
            "يكون، والعلاج نافذة أضيق أو مؤشر مالمكويست المبنيّ لتلك المقارنة بالذات.")
    return (ar if lang == "ar" else en), [REFS["charnes_window"], REFS["cooper_book"],
                                          REFS["thanassoulis"]]


def _net(lang, mean1=0.0, mean2=0.0, mean_sys=0.0, mean_black=0.0, weak1=0, weak2=0, **kw):
    en = (f"Mean efficiency is {_n(mean1)} in the first stage and {_n(mean2)} in the second, and "
          f"the system score is {_n(mean_sys)}. The black-box model, which ignores the inside of "
          f"the unit, gives {_n(mean_black)}. "
          "That difference is the whole argument for the harder model. A black box lets a strong "
          "first stage cover for a weak second: a cooperative that grows well and sells badly, and "
          "one that grows badly and sells well, can receive the same score, and nothing in it says "
          "which problem to fix. The network model will not average them, because the intermediate "
          "product has to be the first stage's output *and* the second's input at the same time — "
          "which is precisely what running two separate analyses fails to impose. "
          f"The binding stage is the first for {weak1} unit(s) and the second for {weak2}. Those "
          "two groups need different interventions, and a single score cannot tell them apart. "
          "The system score cannot exceed either stage score, and the gap to the black box is the "
          "cost of the link between them. "
          "The decomposition is not unique, and this is the honest caveat: several ways of "
          "allocating the system inefficiency between the stages are in use, and they do not "
          "always agree on which stage is worse. Where the two stages' scores are close, the "
          "attribution should be treated as indicative rather than settled.")
    ar = (f"متوسط الكفاءة {_n(mean1)} في المرحلة الأولى و{_n(mean2)} في الثانية، ودرجة النظام "
          f"{_n(mean_sys)}. ونموذج الصندوق الأسود، الذي يتجاهل داخل الوحدة، يعطي {_n(mean_black)}. "
          "وذلك الفرق هو حجة النموذج الأصعب كلها. فالصندوق الأسود يترك مرحلةً أولى قوية تستر ثانيةً "
          "ضعيفة: فالجمعية التي تُحسِن الزراعة وتُسيء البيع، والتي تُسيء الزراعة وتُحسِن البيع، قد "
          "تنالان الدرجة نفسها، وليس فيها ما يقول أي المشكلتين تُعالَج. والنموذج الشبكي لا يتوسّط "
          "بينهما، لأن المُنتَج الوسيط يجب أن يكون مُخرَج المرحلة الأولى **ومُدخَل** الثانية في آنٍ "
          "واحد — وهو بالضبط ما يُخفق تشغيل تحليلَين منفصلَين في فرضه. "
          f"والمرحلة المقيِّدة هي الأولى لـ{weak1} وحدة والثانية لـ{weak2}. والمجموعتان تحتاجان "
          "تدخّلَين مختلفَين، ولا تستطيع درجةٌ واحدة التمييز بينهما. "
          "ولا تستطيع درجة النظام تجاوز أيٍّ من درجتَي المرحلتين، والفجوة عن الصندوق الأسود هي كلفة "
          "الرابط بينهما. "
          "والتجزئة غير وحيدة، وهذا هو التحفُّظ الصادق: فطرائق عدة لتوزيع عدم كفاءة النظام بين "
          "المرحلتين مستعمَلة، ولا تتفق دائماً على أي المرحلتين أسوأ. وحيث تتقارب درجتا المرحلتين "
          "تُعامَل النسبة استدلالاً لا حسماً.")
    return (ar if lang == "ar" else en), [REFS["fare_network"], REFS["kao"], REFS["tone_network"],
                                          REFS["cooper_sbm"]]


def _boot(lang, mean_bias=0.0, mean_score=0.0, share_worth=0.0, overlap=0, runs=2000,
          bandwidth=0.0, **kw):
    rel = 100 * mean_bias / max(mean_score, 1e-9)
    en = (f"The mean upward bias is {_n(mean_bias)}, so the raw scores overstate efficiency by "
          f"about {rel:.1f}% on average. "
          "The bias is not a defect of this sample: it is built into the estimator. The frontier is "
          "constructed from the observed units, so it can only lie at or below the true one, and "
          "every score measured against it is therefore too generous. The bias grows with the "
          "number of variables and shrinks with the number of units, which is why it is largest in "
          "exactly the small, many-variable samples that applied work usually has. "
          f"The smoothed homogeneous bootstrap resamples the efficiencies with a reflection at 1 — "
          "a plain resample could never produce a score beyond the observed best and would "
          "understate the bias — then rebuilds a pseudo-frontier and re-scores each unit against "
          f"it, {runs} times, with a bandwidth of {_n(bandwidth)}. The bandwidth is reported "
          "because it matters: too small and the pseudo-frontier simply reproduces the sample, too "
          "large and it smooths the frontier away. "
          f"The correction is worth making for {_pct(share_worth)} of units by Simar and Wilson's "
          "own rule, a ratio of bias to standard error above about 0.25. Below that the correction "
          "injects more variance than the bias it removes, and the uncorrected score is the better "
          "estimate even though it is known to be biased — which is the uncomfortable but correct "
          "conclusion. "
          f"The intervals overlap for {overlap} pairs of units. That is the most useful thing the "
          "bootstrap produces, and it is a negative result: any league table drawn from the point "
          "scores is reading differences the data cannot support. A rank is defensible only "
          "between units whose intervals do not overlap.")
    ar = (f"متوسط التحيز الصاعد {_n(mean_bias)}، فالدرجات الخام تبالغ في الكفاءة بنحو {rel:.1f}% في "
          "المتوسط. "
          "والتحيز ليس عيباً في هذه العينة: إنه مبنيٌّ في المقدِّر نفسه. فالحدّ مُنشأ من الوحدات "
          "المرصودة، فلا يمكن أن يقع إلا عند الحدّ الحقيقي أو دونه، فكل درجة تُقاس عليه متساهلة. "
          "والتحيز ينمو بعدد المتغيرات ويتقلص بعدد الوحدات، ولهذا يكون أكبر ما يكون في العينات "
          "الصغيرة كثيرة المتغيرات التي عليها العمل التطبيقي عادةً. "
          f"ويعيد البوتستراب المتجانس المنعَّم سحب الكفاءات بانعكاسٍ عند 1 — فإعادة السحب المجردة لا "
          "تنتج درجةً تتجاوز الأفضل المرصود فتُقلّل التحيز — ثم يعيد بناء حدٍّ زائف ويعيد تقييم كل "
          f"وحدة في مقابله، {runs} مرة، بعرض نطاقٍ {_n(bandwidth)}. وعرض النطاق مُعلَن لأنه مهم: "
          "فالصغير جداً يجعل الحدّ الزائف يعيد إنتاج العينة، والكبير جداً يطمس الحدّ. "
          f"والتصحيح يستحق الإجراء لـ{_pct(share_worth)} من الوحدات بقاعدة سيمار وويلسون نفسها، أي "
          "نسبة التحيز إلى الخطأ المعياري فوق 0.25 تقريباً. ودون ذلك يحقن التصحيح تبايناً أكثر من "
          "التحيز الذي يزيله، وتكون الدرجة غير المصحَّحة هي التقدير الأفضل رغم العلم بتحيزها — وهي "
          "النتيجة المزعجة والصحيحة. "
          f"وتتداخل المجالات في {overlap} زوجاً من الوحدات. وهذا أنفع ما يُنتجه البوتستراب، وهو "
          "نتيجة سالبة: فأي جدول ترتيبٍ يُشتق من الدرجات النقطية يقرأ فروقاً لا تحتملها البيانات. "
          "والترتيب لا يُدافَع عنه إلا بين وحدتين لا تتداخل مجالاتهما.")
    return (ar if lang == "ar" else en), [REFS["simar_wilson98"], REFS["simar_wilson00"],
                                          REFS["kneip"], REFS["silverman"]]


def _det(lang, n=0, runs=1000, sigma=0.0, inflation=None, significant=None, **kw):
    sig = ", ".join(map(str, significant or []))
    en = ("The model explains *inefficiency*, not efficiency, so a negative coefficient means the "
          "variable raises efficiency. That sign convention is reversed from what most readers "
          "expect, so it is stated plainly and marked in the table. "
          + (f"The variables with a coefficient distinguishable from zero are {sig}. " if sig else
             "No coefficient is distinguishable from zero at conventional levels. ")
          + f"The estimate comes from a truncated regression on {n} units with σ = {_n(sigma)}, and "
            f"the standard errors from {runs} bootstrap replications rather than from the "
            "likelihood. "
          + (f"The bootstrap errors are on average {_n(inflation)}× the naive ones. "
             + ("That gap is the whole reason for the procedure: the conventional errors would "
                "have overstated how confident one could be about these determinants."
                if (inflation or 0) > 1.1 else
                "They are close here, which happens when the frontier is well determined — but it "
                "cannot be assumed in advance, only checked, as it was.") + " "
             if inflation is not None else "")
          + "Two things are wrong with the usual way of doing this, and the procedure answers "
            "both. First, Tobit is the common choice and it is misspecified: efficiency is not "
            "censored at 1, because a unit on the frontier genuinely has an efficiency of 1 and "
            "there is no latent value above it being cut off. Second, and more serious, the scores "
            "are not independent observations — every one of them is measured against the same "
            "estimated frontier, so a unit that helps define it appears in the measurement of all "
            "the others. Conventional standard errors ignore that dependence and are too small "
            "whatever the model. "
          + "Even with the right estimator, this remains a correlation between a characteristic "
            "and an estimated score. A farm with more schooling is not a randomly assigned farm, "
            "and whatever led to the schooling may also lead to the efficiency. The coefficient "
            "describes an association in this sample and should be worded that way.")
    ar = ("يفسّر النموذج **عدم الكفاءة** لا الكفاءة، فالمعامل السالب يعني أن المتغير يرفع الكفاءة. "
          "وهذا الاصطلاح معكوسٌ عمّا يتوقعه أكثر القراء، فيُذكر صراحةً ويُعلَّم في الجدول. "
          + (f"والمتغيرات التي يتمايز معاملها عن الصفر هي {sig}. " if sig else
             "ولا يتمايز أي معامل عن الصفر عند المستويات المعتادة. ")
          + f"والتقدير من انحدارٍ مبتور على {n} وحدة بـσ = {_n(sigma)}، والأخطاء المعيارية من "
            f"{runs} تكرار بوتستراب لا من دالة الإمكان. "
          + (f"وأخطاء البوتستراب في المتوسط {_n(inflation)} ضعف الساذجة. "
             + ("وتلك الفجوة هي سبب الإجراء كله: فالأخطاء المعتادة كانت ستبالغ في الثقة بهذه "
                "المحددات."
                if (inflation or 0) > 1.1 else
                "وهما متقاربتان هنا، وذلك يحدث حين يكون الحدّ محدَّداً جيداً — لكنه لا يُفترض مسبقاً "
                "بل يُفحص، كما فُحص.") + " "
             if inflation is not None else "")
          + "وأمران خاطئان في الطريقة المعتادة، والإجراء يعالجهما معاً. الأول أن توبيت هو الخيار "
            "الشائع وهو خاطئ الصياغة: فالكفاءة ليست مبتورة عند 1، لأن الوحدة على الحدّ كفاءتها 1 "
            "حقاً ولا قيمة كامنة فوقها تُقتطع. والثاني، وهو أخطر، أن الدرجات ليست مشاهدات مستقلة — "
            "فكلٌّ منها مقيسٌ على الحدّ المقدَّر نفسه، فالوحدة التي تُسهم في تحديده تدخل في قياس كل "
            "الأخريات. والأخطاء المعيارية المعتادة تتجاهل ذلك الاعتماد فتأتي أصغر مما ينبغي أيّاً "
            "كان النموذج. "
          + "وحتى بالمقدِّر الصحيح يبقى هذا ارتباطاً بين خاصيةٍ ودرجةٍ مقدَّرة. فالمزرعة الأعلى "
            "تعليماً ليست مزرعةً مخصَّصة عشوائياً، وما أدى إلى التعليم قد يؤدي إلى الكفاءة أيضاً. "
            "والمعامل يصف اقتراناً في هذه العينة وينبغي أن يُصاغ كذلك.")
    return (ar if lang == "ar" else en), [REFS["simar_wilson07"], REFS["simar_wilson11"],
                                          REFS["banker_natarajan"], REFS["battese"]]


def _comp(lang, n=0, at_top=0, ignored=0, bounded=False, **kw):
    en = (f"{at_top} of {n} unit(s) reach the maximum of 1, meaning no weighting of these "
          "indicators would place another unit above them. "
          "A composite index normally needs weights, and whoever sets them decides the ranking — "
          "which is why the weighting is the first thing challenged and the hardest to defend. The "
          "benefit-of-the-doubt model declines to choose: it is DEA with a single dummy input, so "
          "each unit is given whatever weights show it at its best, subject only to those weights "
          "leaving no unit above 1. A unit that scores badly then cannot object that the weighting "
          "was unfair to it, because no weighting would have served it better. That is the one "
          "argument about weights a composite index can actually win. "
          + (f"{ignored} unit(s) scored while giving at least one indicator a weight share of zero "
             "— having the model disregard it entirely. That is the model working as designed and "
             "it is also its weakness: an indicator everyone ignores plays no part in the index "
             "whatever its importance. " if ignored and not bounded else "")
          + ("Bounds on the weight shares were imposed, so every indicator must count for "
             "something. That removes the zero-weight problem and costs the 'no weighting would "
             "have been kinder' argument, since the bounds are themselves a value judgement — a "
             "defensible trade, but a trade." if bounded else
             "No bounds were placed on the weight shares. Setting a lower bound forces every "
             "indicator to count, at the cost of the argument above, and is the usual response "
             "when an indicator that matters is being ignored.")
          + " Each unit is scored with its own weights, so the index is not a common yardstick: "
            "two units with the same score may have earned it on entirely different indicators, "
            "and the weight shares are what show that. The scores are comparable as a ranking, not "
            "as a measure of the same thing.")
    ar = (f"تبلغ {at_top} من {n} وحدة الحدّ الأقصى 1، أي أن لا ترجيحٍ لهذه المؤشرات يضع وحدةً أخرى "
          "فوقها. "
          "والمؤشر المركّب يحتاج أوزاناً عادةً، ومن يضعها يقرّر الترتيب — ولهذا يكون الترجيح أول ما "
          "يُعترض عليه وأصعب ما يُدافَع عنه. ونموذج «منح الشك» يرفض الاختيار: فهو تحليل مغلف "
          "البيانات بمُدخَلٍ صوري واحد، فتُمنح كل وحدة الأوزان التي تُظهرها في أحسن حال، بشرطٍ واحد "
          "هو ألّا ترفع تلك الأوزان أي وحدة فوق 1. فالوحدة التي تسوء درجتها لا تستطيع الاعتراض بأن "
          "الترجيح ظلمها، إذ لا ترجيح كان ليخدمها أكثر. وتلك هي الحجة الوحيدة في شأن الأوزان التي "
          "يستطيع مؤشرٌ مركّب كسبها. "
          + (f"و{ignored} وحدة سجّلت درجتها بوزنٍ صفري لمؤشرٍ واحد على الأقل — أي بإهمال النموذج له "
             "كلياً. وذلك هو النموذج يعمل بتصميمه، وهو أيضاً ضعفه: فالمؤشر الذي يُهمله الجميع لا "
             "يؤدي دوراً في المؤشر المركّب مهما كانت أهميته. " if ignored and not bounded else "")
          + ("وقد فُرضت حدود على أنصبة الأوزان، فيجب أن يُحسَب لكل مؤشر شيء. وذلك يزيل مشكلة الوزن "
             "الصفري ويكلّف حجة «لا ترجيح كان ليكون أرأف»، إذ إن الحدود نفسها حكم قيمي — مقايضة "
             "قابلة للدفاع، لكنها مقايضة." if bounded else
             "ولم تُفرض حدود على أنصبة الأوزان. ووضع حدٍّ أدنى يُلزم كل مؤشر بأن يُحسَب، بكلفة "
             "الحجة أعلاه، وهو الاستجابة المعتادة حين يُهمَل مؤشرٌ ذو أهمية.")
          + " وتُقيَّم كل وحدة بأوزانها هي، فالمؤشر ليس مسطرةً مشتركة: فقد تنال وحدتان الدرجة نفسها "
            "باستحقاقها على مؤشرات مختلفة تماماً، وأنصبة الأوزان هي ما يُظهر ذلك. والدرجات قابلة "
            "للمقارنة ترتيباً لا قياساً للشيء نفسه.")
    return (ar if lang == "ar" else en), [REFS["cherchye"], REFS["melyn"], REFS["oecd"],
                                          REFS["charnes78"]]


def _cmp(lang, rho=None, mean_dea=0.0, mean_sfa=0.0, **kw):
    agree = (rho or 0) > 0.8
    en = ((f"The rank correlation between the two methods is {_n(rho)}. "
           + ("They agree on the ordering, which is the strongest thing that can be said for a "
              "ranking: it does not depend on which of the two methods was chosen."
              if agree else
              "They disagree substantially on the ordering. That means the result rests on the "
              "assumption about noise rather than on the data, and both sets of scores should be "
              "reported rather than one.")
           if rho is not None else
           "The stochastic frontier could not be estimated on this sample, so only the DEA scores "
           "are shown — reported rather than filled in with a fallback.") + " "
          + (f"The mean DEA score is {_n(mean_dea)} against {_n(mean_sfa)} for the stochastic "
             "frontier. " if rho is not None else "")
          + "The two methods differ on one question: what to do with the part of the shortfall "
            "that is not the unit's fault. DEA charges all of it to inefficiency, so bad weather, "
            "a mismeasured input and genuine waste are counted the same. The stochastic frontier "
            "splits it, attributing part to noise — but only by assuming a distribution for the "
            "inefficiency and another for the noise, neither of which the data identify without "
            "that assumption. "
          + "Neither is right in general. DEA needs no functional form and no distribution, and "
            "pays for it by treating every deviation as waste. SFA tolerates noise and pays for it "
            "with assumptions that cannot be tested from the inside. In agriculture, where weather "
            "makes a season's output partly a lottery, the case for SFA is strong; where the data "
            "are administrative and clean, the case for DEA is. Running both and reporting the "
            "rank correlation is the practice that neither method can object to.")
    ar = ((f"معامل ارتباط الرتب بين الطريقتين {_n(rho)}. "
           + ("وهما متفقتان على الترتيب، وهذا أقوى ما يمكن قوله عن ترتيب: أنه لا يعتمد على أيٍّ من "
              "الطريقتين اختيرت."
              if agree else
              "وهما مختلفتان اختلافاً جوهرياً على الترتيب. ويعني ذلك أن النتيجة قائمة على الافتراض "
              "المتعلق بالضوضاء لا على البيانات، وينبغي عرض مجموعتَي الدرجات لا واحدة.")
           if rho is not None else
           "تعذّر تقدير الحدّ العشوائي على هذه العينة، فتُعرض درجات التحليل وحدها — معلَنةً لا "
           "مملوءةً ببديل.") + " "
          + (f"ومتوسط درجة التحليل {_n(mean_dea)} في مقابل {_n(mean_sfa)} للحدّ العشوائي. "
             if rho is not None else "")
          + "وتختلف الطريقتان في سؤال واحد: ماذا يُفعل بالجزء من النقص الذي لا ذنب للوحدة فيه. "
            "فالتحليل يحمّله كله على عدم الكفاءة، فيُحسَب سوء الطقس والمُدخَل المقيس خطأً والهدر "
            "الحقيقي سواءً. والحدّ العشوائي يفصله فينسب جزءاً إلى الضوضاء — لكن بافتراض توزيعٍ لعدم "
            "الكفاءة وآخر للضوضاء، ولا تحدّد البيانات أيّاً منهما بغير ذلك الافتراض. "
          + "ولا واحدة منهما صحيحة على الإطلاق. فالتحليل لا يحتاج صيغةً دالية ولا توزيعاً، ويدفع "
            "ثمن ذلك بمعاملة كل انحراف هدراً. والحدّ العشوائي يحتمل الضوضاء ويدفع ثمنها بافتراضاتٍ "
            "لا تُختبر من داخله. وفي الزراعة، حيث يجعل الطقس مُخرَج الموسم قرعةً جزئياً، تقوى حجة "
            "الحدّ العشوائي؛ وحيث تكون البيانات إدارية ونظيفة تقوى حجة التحليل. وتشغيلهما معاً "
            "وعرض ارتباط الرتب ممارسةٌ لا تستطيع أيٌّ منهما الاعتراض عليها.")
    return (ar if lang == "ar" else en), [REFS["aigner"], REFS["kumbhakar"], REFS["coelli"],
                                          REFS["bravo"]]


def code(kind: str, **kw) -> dict:
    """Python, R and Stata for the model on screen, with an honest note on what each can do."""
    if kind in ("radial", "scale"):
        py = ["from analytics import dea",
              "from data import samples as smp",
              "df = smp.dea_farms_demo()",
              'ins = ["area (feddan)", "water (000 m3)", "fertiliser (t)"]',
              'outs = ["crop output (t)", "livestock revenue (000 LE)"]',
              'e = dea.efficiency(df, ins, outs, unit="farm", rts="vrs", orientation="input")',
              'print(e["table"])        # scores, peers, slacks, weak vs strong efficiency',
              'print(e["targets"])      # where each unit would have to be',
              's = dea.scale(df, ins, outs, unit="farm")',
              'print(s["table"])        # CRS = VRS x scale efficiency, and the RTS verdict',
              'for n in e["note"] + s["note"]:',
              "    print('*', n)"]
        r = ["# Benchmarking is the standard package; the LP is also short enough to write by hand,",
             "# and writing it once is the only way to see what the second phase actually does.",
             "# install.packages('Benchmarking')",
             "library(Benchmarking)",
             "X <- as.matrix(df[, c('area', 'water', 'fertiliser')])",
             "Y <- as.matrix(df[, c('crop', 'livestock')])",
             "crs <- dea(X, Y, RTS = 'crs', ORIENTATION = 'in')",
             "vrs <- dea(X, Y, RTS = 'vrs', ORIENTATION = 'in')",
             "nirs <- dea(X, Y, RTS = 'drs', ORIENTATION = 'in')   # 'drs' here means non-increasing",
             "se <- eff(crs) / eff(vrs)                 # scale efficiency",
             "rts <- ifelse(abs(se - 1) < 1e-6, 'CRS',",
             "              ifelse(abs(eff(nirs) - eff(crs)) < 1e-6, 'DRS', 'IRS'))",
             "data.frame(crs = eff(crs), vrs = eff(vrs), se = se, rts = rts)",
             "peers(vrs); lambda(vrs)                   # who each unit is benchmarked against",
             "slack(X, Y, vrs)                          # the SECOND phase: without it a unit with",
             "                                          # positive slack is reported as efficient",
             "# by hand with lpSolve, to see the programme itself:",
             "# min theta s.t. X'lambda <= theta*x0 ; Y'lambda >= y0 ; sum(lambda) = 1 (vrs)"]
        stt = ["* Stata has no official DEA command; -dea- on SSC is the usual one and it is a",
               "* wrapper around a linear programme you can equally write in Mata.",
               "ssc install dea",
               "dea area water fertiliser = crop livestock, rts(vrs) ort(in)",
               "dea area water fertiliser = crop livestock, rts(crs) ort(in)",
               "* scale efficiency is the ratio of the two, computed by hand:",
               "* gen se = crs_eff / vrs_eff",
               "",
               "* the programme in Mata, which is what any wrapper is doing:",
               "mata:",
               "X = st_data(., (\"area\", \"water\", \"fertiliser\"))",
               "Y = st_data(., (\"crop\", \"livestock\"))",
               "n = rows(X); m = cols(X); s = cols(Y)",
               "th = J(n, 1, .)",
               "for (o = 1; o <= n; o++) {",
               "    S = LinearProgram()",
               "    S.setMaxOrMin(\"min\")",
               "    // variables: theta, lambda(1..n)",
               "    S.setCoefficients((1, J(1, n, 0)))",
               "    S.setInequalityConstraints((-X[o, .]' , X') , J(m, 1, 0))",
               "    S.setEqualityConstraints((0, J(1, n, 1)), 1)     // vrs",
               "    S.optimize()",
               "    th[o] = S.value()",
               "}",
               "th'",
               "end",
               "* Whichever route, run the second phase. A score of 1 with positive slack is only",
               "* WEAK efficiency, and -dea- reports it as efficiency without further comment."]
    elif kind == "sbm":
        py = ["from analytics import dea",
              'r = dea.sbm(df, ins, outs, unit="farm", rts="vrs", oriented="non-oriented")',
              'print(r["table"])        # SBM beside the radial score, and every slack',
              "# the units where the two disagree are exactly the weakly efficient ones:",
              'print(r["table"].query("`radial efficiency` > 0.999 and `SBM efficiency` < 0.999)")']
        r = ["library(Benchmarking)",
             "# Benchmarking has no SBM; the ratio programme is linearised by Charnes-Cooper and",
             "# solved with lpSolve. The substitution t*lambda = Lambda is the whole trick.",
             "library(lpSolve)",
             "sbm_one <- function(X, Y, o) {",
             "  n <- nrow(X); m <- ncol(X); s <- ncol(Y)",
             "  x0 <- X[o, ]; y0 <- Y[o, ]",
             "  # variables: t, Lambda(n), s_minus(m), s_plus(s)",
             "  obj <- c(1, rep(0, n), -1 / (m * x0), rep(0, s))",
             "  A <- rbind(c(1, rep(0, n), rep(0, m), 1 / (s * y0)),",
             "             cbind(-x0, t(X), diag(m), matrix(0, m, s)),",
             "             cbind(-y0, t(Y), matrix(0, s, m), -diag(s)))",
             "  b <- c(1, rep(0, m), rep(0, s))",
             "  lp('min', obj, A, rep('=', length(b)), b)$objval",
             "}",
             "sapply(seq_len(nrow(X)), function(o) sbm_one(X, Y, o))"]
        stt = ["* No Stata command computes SBM. The linearised programme in Mata is the route,",
               "* and it is worth writing because the Charnes-Cooper substitution IS the method.",
               "mata:",
               "// variables: t, Lambda(1..n), s_minus(1..m), s_plus(1..s)",
               "// min  t - (1/m) sum(s_minus / x0)",
               "// s.t. t + (1/s) sum(s_plus / y0) = 1",
               "//      X'Lambda + s_minus = t*x0",
               "//      Y'Lambda - s_plus  = t*y0",
               "//      sum(Lambda) = t              (variable returns)",
               "// recover the slacks by dividing the solution by t.",
               "end",
               "* The score is units-invariant: change an input from kilograms to tonnes and it",
               "* does not move. A plain sum of slacks would, which is why SBM divides by x0."]
    elif kind in ("super", "cross"):
        py = ["from analytics import dea",
              's = dea.super_efficiency(df, ins, outs, unit="farm", rts="crs")',
              'print(s["table"])        # above 1 for efficient units; watch the infeasible column',
              'c = dea.cross_efficiency(df, ins, outs, unit="farm", mode="benevolent")',
              'print(c["table"])        # self-appraisal, the cross average and the maverick index',
              'print(c["matrix"])       # who rates whom, in full',
              "# run the other secondary goal and compare the orderings before reporting a rank:",
              'a = dea.cross_efficiency(df, ins, outs, unit="farm", mode="aggressive")']
        r = ["library(Benchmarking)",
             "# super-efficiency drops the unit from its own reference set",
             "sup <- sdea(X, Y, RTS = 'crs', ORIENTATION = 'in')",
             "data.frame(eff = eff(dea(X, Y, RTS='crs')), super = eff(sup))",
             "# NA in `sup` is infeasibility, not perfection: under vrs an extreme unit can leave",
             "# nothing to compare against once removed. Never rank an NA first.",
             "",
             "# cross-efficiency has no Benchmarking function; it is a short loop over the",
             "# multiplier problems, with a secondary goal to pin the non-unique weights",
             "library(lpSolve)",
             "# for each o: maximise u'y_o subject to v'x_o = 1 and u'Y - v'X <= 0,",
             "# then re-solve holding that score and optimising the others' sum (benevolent",
             "# maximises it, aggressive minimises it); score everyone with the resulting weights",
             "# and average down the columns."]
        stt = ["* -dea- on SSC does not do super-efficiency or cross-efficiency. Both are short",
               "* in Mata once the basic programme is written.",
               "mata:",
               "// super-efficiency: run the same LP for unit o but delete column o from the",
               "// reference matrices. An infeasible LP means the unit is extreme, NOT perfect.",
               "// cross-efficiency: solve the multiplier form for each unit, keep the weights,",
               "// then compute E[o, j] = (u_o'y_j) / (v_o'x_j) for every j and average over o.",
               "end",
               "* Report the maverick index (self minus cross, over cross). A large value marks a",
               "* unit that looks good only under its own weights, and it is a poor benchmark",
               "* however high it scores."]
    elif kind == "directional":
        py = ["from analytics import dea",
              'd = dea.directional(df, ins, good=["crop output (t)"], bad=["co2 (t)"],',
              '                    unit="farm", rts="vrs")',
              'print(d["table"])        # beta, the implied cut in the bad output, and the score',
              "# the last column of the note says how much the environmental adjustment moved",
              "# the mean score: that difference is the whole content of the adjustment",
              'for n in d["note"]: print("*", n)']
        r = ["# Benchmarking's dea.direct() does directional distances",
             "library(Benchmarking)",
             "# good output expanded, bad output contracted, inputs held",
             "dd <- dea.direct(X = X, Y = cbind(good, bad), DIRECT = cbind(good, -bad),",
             "                 RTS = 'vrs', ORIENTATION = 'graph')",
             "eff(dd)",
             "# weak disposability of the bad output is the assumption that matters: it is",
             "# imposed as an EQUALITY on the bad output, not an inequality. Treating the bad",
             "# output as an ordinary input instead assumes abatement is free and will overstate",
             "# how much of it is available.",
             "# the direction vector is a value judgement: (good, -bad) says a 1% cut in the bad",
             "# output is worth a 1% rise in the good one. Set it to a shadow price if you have one."]
        stt = ["* Nothing in Stata does directional distance functions. The programme in Mata:",
               "mata:",
               "// max beta",
               "// s.t.  X'lambda <= x0",
               "//       Y'lambda >= y0 + beta*y0          (good output expands)",
               "//       B'lambda  = b0 - beta*b0          (bad output contracts; EQUALITY)",
               "//       sum(lambda) = 1                   (variable returns)",
               "end",
               "* beta = 0 is efficient and there is no upper bound, so it is not a ratio and",
               "* must not be averaged as though it were one."]
    elif kind == "economic":
        py = ["from analytics import dea",
              'e = dea.economic(df, ins, outs,',
              '                 input_prices=["price of land", "price of water",',
              '                               "price of fertiliser"],',
              '                 unit="farm", rts="vrs")',
              'print(e["cost"])         # CE, TE, AE and the cost-minimising input levels',
              "# the identity CE = TE x AE is definitional, so AE is the residual and the three",
              "# can never disagree; check it rather than trusting it:",
              'c = e["cost"]',
              'assert (c["cost efficiency"] - c["technical efficiency"]',
              '        * c["allocative efficiency"]).abs().max() < 1e-12']
        r = ["library(Benchmarking)",
             "W <- as.matrix(df[, c('p_land', 'p_water', 'p_fert')])",
             "ce <- cost.opt(XREF = X, YREF = Y, W = W, YOBS = Y, RTS = 'vrs')",
             "cost_min <- rowSums(ce$xopt * W)",
             "cost_act <- rowSums(X * W)",
             "CE <- cost_min / cost_act",
             "TE <- eff(dea(X, Y, RTS = 'vrs', ORIENTATION = 'in'))",
             "AE <- CE / TE                      # the residual, by definition",
             "data.frame(CE, TE, AE)",
             "# revenue.opt() and profit.opt() are the mirrors on the output and both sides.",
             "# Prices are assumed known and constant within a unit; where they vary by quality",
             "# or buyer, that error lands almost entirely in AE, so TE is the firmer of the two."]
        stt = ["* The cost-minimising programme is one more LP: minimise w0'x over the technology,",
               "* holding this unit's output. -dea- on SSC does not do it; Mata does.",
               "mata:",
               "// min w0'x  s.t.  X'lambda <= x ; Y'lambda >= y0 ; sum(lambda) = 1 ; x, lambda >= 0",
               "// note x is a VARIABLE here, not the unit's observed input: that is what",
               "// distinguishes cost efficiency from technical efficiency.",
               "end",
               "* Always report the split. A unit that is technically perfect and allocatively",
               "* poor needs a different intervention from one that is the other way round, and",
               "* cost efficiency alone cannot tell them apart."]
    elif kind in ("malmquist", "window"):
        py = ["from analytics import dea",
              "from data import samples as smp",
              "p = smp.dea_panel_demo()",
              'm = dea.malmquist(p, unit="farm", time="season",',
              '                  inputs=["area (feddan)", "water (000 m3)", "fertiliser (t)"],',
              '                  outputs=["crop output (t)"])',
              'print(m["table"])        # M, EC, TC and, under VRS, PEC and SEC',
              'print(m["by period"])    # the geometric mean for each pair of seasons',
              'w = dea.window(p, "farm", "season", inputs, outputs, width=3)',
              'print(w["summary"])      # each unit-year scored in every window it appears in']
        r = ["library(Benchmarking)",
             "# malmq() takes two periods at a time; loop over consecutive pairs",
             "res <- malmq(X0 = X_t, Y0 = Y_t, X1 = X_t1, Y1 = Y_t1, RTS = 'crs')",
             "res$m        # the Malmquist index",
             "res$ec       # efficiency change (catching up)",
             "res$tc       # technical change (the frontier moving)",
             "# the four distance functions by hand, which is the clearest way to see it:",
             "# D_aa <- eff(dea(X_t,  Y_t,  RTS='crs', ORIENTATION='out'))",
             "# D_bb <- eff(dea(X_t1, Y_t1, RTS='crs', ORIENTATION='out'))",
             "# D_ab <- eff(dea(X_t1, Y_t1, XREF=X_t,  YREF=Y_t,  ORIENTATION='out'))",
             "# D_ba <- eff(dea(X_t,  Y_t,  XREF=X_t1, YREF=Y_t1, ORIENTATION='out'))",
             "# EC <- D_bb / D_aa ;  TC <- sqrt((D_ab/D_bb) * (D_aa/D_ba)) ;  M <- EC * TC",
             "# Average geometrically: exp(mean(log(m))). The arithmetic mean of a ratio index",
             "# reports growth where a rise of a quarter and a fall of a fifth cancel exactly."]
        stt = ["* -malmq- and -malmq2- exist on SSC; both wrap the same four distance functions.",
               "ssc install malmq",
               "malmq y1 y2 = x1 x2, period(year) id(farm)",
               "",
               "* by hand, the four distances are four runs of the basic programme with the",
               "* reference technology swapped. Watch the convention: the output distance",
               "* function D is the RECIPROCAL of the radial expansion phi, and keeping the",
               "* textbook formula while reporting phi inverts technical change.",
               "* Average with exp(mean(ln m)), never with mean(m)."]
    elif kind == "network":
        py = ["from analytics import dea",
              "from data import samples as smp",
              "c = smp.dea_network_demo()",
              'n = dea.network(c, inputs=["land (feddan)", "labour (days)", "capital (000 LE)"],',
              '                intermediates=["collected (t)"], outputs=["revenue (000 LE)"],',
              '                unit="cooperative", rts="crs")',
              'print(n["table"])        # each stage, the system, and what the black box hides']
        r = ["# no CRAN package does network DEA directly; the programme is one LP with two",
             "# lambda vectors tied together through the intermediate product",
             "library(lpSolve)",
             "# variables: theta, lambda1(n), lambda2(n)",
             "#   X'lambda1 <= theta * x0          (stage 1 inputs)",
             "#   Y'lambda2 >= y0                  (stage 2 outputs)",
             "#   Z'lambda1  = Z'lambda2           (the link: THIS is what makes it a network)",
             "#   sum(lambda1) = sum(lambda2) = 1  (variable returns)",
             "# Running two separate DEAs instead omits the link, and the link is the model."]
        stt = ["* Nothing in Stata. The LP above transfers directly to Mata's LinearProgram().",
               "mata:",
               "// the equality Z'lambda1 = Z'lambda2 is the whole difference between a network",
               "// model and two separate analyses. Without it a strong first stage is free to",
               "// cover for a weak second, which is exactly what the black box does.",
               "end",
               "* Report which stage binds for each unit. Two cooperatives with the same overall",
               "* score can need opposite interventions."]
    elif kind in ("bootstrap", "determinants"):
        py = ["from analytics import dea",
              'b = dea.bootstrap(df, ins, outs, unit="farm", rts="vrs", runs=2000, seed=1)',
              'print(b["table"])        # bias, corrected score, interval, and |bias|/s.e.',
              "# the second stage, on the scores:",
              'd2 = df.assign(eff=b["table"]["bias-corrected"].to_numpy())',
              'r = dea.determinants(d2, "eff",',
              '                     ["schooling (years)", "distance to market (km)"],',
              "                     runs=1000, seed=2)",
              'print(r["table"])        # a NEGATIVE coefficient raises efficiency']
        r = ["# rDEA and FEAR both implement Simar-Wilson; boot + Benchmarking also suffice",
             "# install.packages('rDEA')",
             "library(rDEA)",
             "bc <- dea.robust(X = X, Y = Y, model = 'input', RTS = 'variable', B = 2000)",
             "data.frame(raw = bc$theta, corrected = bc$theta_hat_hat,",
             "           lo = bc$theta_ci_low, hi = bc$theta_ci_high)",
             "# the second stage, done properly: truncated regression, bootstrap errors",
             "library(truncreg)",
             "fit <- truncreg(inefficiency ~ schooling + distance, point = 0, direction = 'left')",
             "summary(fit)",
             "# or dea.env.robust() in rDEA, which runs the whole Simar-Wilson algorithm 2",
             "# Do NOT use tobit: efficiency is not censored at 1. A unit on the frontier has an",
             "# efficiency of 1, and there is no latent value above it being cut off."]
        stt = ["* No Stata command bootstraps DEA. -truncreg- does the second stage, but the",
               "* standard errors it reports are wrong here, because the scores are not",
               "* independent: every one is measured against the same estimated frontier.",
               "truncreg inefficiency schooling distance, ll(0)",
               "",
               "* the Simar-Wilson errors need a bootstrap that respects that dependence:",
               "bootstrap, reps(1000) seed(1): truncreg inefficiency schooling distance, ll(0)",
               "",
               "* and NOT this, however common it is in the literature:",
               "* tobit efficiency schooling distance, ul(1)",
               "* Efficiency is not censored at 1; a frontier unit genuinely has efficiency 1."]
    else:  # composite indicators and the DEA-SFA comparison
        py = ["from analytics import dea",
              'c = dea.composite(df, ["yield", "water efficiency", "income"], unit="governorate")',
              'print(c["table"])        # the index and the weight share each indicator received',
              "# a lower bound stops an indicator being ignored entirely:",
              'cb = dea.composite(df, [...], unit="governorate", weights_lower=0.15)',
              "# and DEA beside a stochastic frontier:",
              'cmp = dea.compare_sfa(df, ins, ["crop output (t)"], unit="farm")',
              'print(cmp["spearman"])   # if the two orderings agree, the choice does not matter']
        r = ["# benefit of the doubt is DEA with a single dummy input equal to 1",
             "library(Benchmarking)",
             "X1 <- matrix(1, nrow = nrow(Ind), ncol = 1)",
             "bod <- dea(X1, Ind, RTS = 'crs', ORIENTATION = 'out')",
             "1 / eff(bod)                       # the composite index on (0, 1]",
             "# weight restrictions, if an indicator is being ignored:",
             "# dea() takes no bounds directly; impose them in the multiplier LP with lpSolve.",
             "",
             "# the stochastic frontier for the comparison:",
             "library(frontier)",
             "sfa_fit <- sfa(log(y) ~ log(x1) + log(x2), data = df)",
             "cor(eff(dea(X, Y, RTS='vrs', ORIENTATION='out')), efficiencies(sfa_fit),",
             "    method = 'spearman')"]
        stt = ["* benefit of the doubt is the ordinary programme with a single input of 1:",
               "ssc install dea",
               "gen one = 1",
               "dea one = indicator1 indicator2 indicator3, rts(crs) ort(out)",
               "",
               "* the stochastic frontier for the comparison is native:",
               "frontier lny lnx1 lnx2, distribution(hnormal)",
               "predict te, te",
               "spearman dea_score te",
               "* A high rank correlation is the strongest thing that can be said for a ranking:",
               "* that it does not depend on which of the two methods was chosen."]
    return {"Python": "\n".join(py), "R": "\n".join(r), "Stata": "\n".join(stt)}
