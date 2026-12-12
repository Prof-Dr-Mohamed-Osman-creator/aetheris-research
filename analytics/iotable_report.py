# ==========================================
# Aetheris Research - v2.3 methodology, references and code for input-output and SAM
# ==========================================
"""Reporting for input-output analysis: Leontief, multipliers, linkages, footprints, SAM."""
from __future__ import annotations

import numpy as np

REFS = {
    # ------------------------------------------------------------- the foundations
    "leontief1936": "Leontief, W. (1936). Quantitative input and output relations in the "
                    "economic system of the United States. Review of Economics and Statistics, "
                    "18(3), 105–125.",
    "leontief1941": "Leontief, W. (1941). The Structure of American Economy, 1919–1929. Harvard "
                    "University Press.",
    "leontief1986": "Leontief, W. (1986). Input-Output Economics (2nd ed.). Oxford University "
                    "Press.",
    "miller_blair": "Miller, R. E. & Blair, P. D. (2009). Input-Output Analysis: Foundations and "
                    "Extensions (2nd ed.). Cambridge University Press.",
    "hawkins_simon": "Hawkins, D. & Simon, H. A. (1949). Note: some conditions of macroeconomic "
                     "stability. Econometrica, 17(3/4), 245–248.",
    "ten_raa": "ten Raa, T. (2005). The Economics of Input-Output Analysis. Cambridge "
               "University Press.",
    # ------------------------------------------------------------- the supply-driven model
    "ghosh": "Ghosh, A. (1958). Input-output approach in an allocation system. Economica, "
             "25(97), 58–64.",
    "oosterhaven1988": "Oosterhaven, J. (1988). On the plausibility of the supply-driven "
                       "input-output model. Journal of Regional Science, 28(2), 203–217.",
    "oosterhaven1996": "Oosterhaven, J. (1996). Leontief versus Ghoshian price and quantity "
                       "models. Southern Economic Journal, 62(3), 750–759.",
    "dietzenbacher1997": "Dietzenbacher, E. (1997). In vindication of the Ghosh model: a "
                         "reinterpretation as a price model. Journal of Regional Science, 37(4), "
                         "629–651.",
    # ------------------------------------------------------------- linkages and key sectors
    "chenery_watanabe": "Chenery, H. B. & Watanabe, T. (1958). International comparisons of the "
                        "structure of production. Econometrica, 26(4), 487–521.",
    "rasmussen": "Rasmussen, P. N. (1956). Studies in Inter-Sectoral Relations. Einar Harcks.",
    "hirschman": "Hirschman, A. O. (1958). The Strategy of Economic Development. Yale "
                 "University Press.",
    "dietzenbacher1992": "Dietzenbacher, E. (1992). The measurement of interindustry linkages: "
                         "key sectors in the Netherlands. Economic Modelling, 9(4), 419–437.",
    "cella": "Cella, G. (1984). The input-output measurement of interindustry linkages. Oxford "
             "Bulletin of Economics and Statistics, 46(1), 73–84.",
    "dietzenbacher_linden": "Dietzenbacher, E. & van der Linden, J. A. (1997). Sectoral and "
                            "spatial linkages in the EC production structure. Journal of "
                            "Regional Science, 37(2), 235–257.",
    "temurshoev": "Temurshoev, U. & Oosterhaven, J. (2014). Analytical and empirical comparison "
                  "of policy-relevant key sector measures. Spatial Economic Analysis, 9(3), "
                  "284–308.",
    # ------------------------------------------------------------- regional and multi-regional
    "isard": "Isard, W. (1951). Interregional and regional input-output analysis: a model of a "
             "space-economy. Review of Economics and Statistics, 33(4), 318–328.",
    "leontief_strout": "Leontief, W. & Strout, A. (1963). Multiregional input-output analysis. "
                       "In T. Barna (ed.), Structural Interdependence and Economic Development. "
                       "Macmillan.",
    "miller1966": "Miller, R. E. (1966). Interregional feedback effects in input-output models: "
                  "some preliminary results. Papers of the Regional Science Association, 17, "
                  "105–125.",
    "round1985": "Round, J. I. (1985). Decomposing multipliers for economic systems involving "
                 "regional and world trade. Economic Journal, 95(378), 383–399.",
    "timmer_wiod": "Timmer, M. P., Dietzenbacher, E., Los, B., Stehrer, R. & de Vries, G. J. "
                   "(2015). An illustrated user guide to the World Input-Output Database. Review "
                   "of International Economics, 23(3), 575–605.",
    "lenzen_eora": "Lenzen, M., Moran, D., Kanemoto, K. & Geschke, A. (2013). Building Eora: a "
                   "global multi-region input-output database at high country and sector "
                   "resolution. Economic Systems Research, 25(1), 20–49.",
    # ------------------------------------------------------------- footprints
    "wiedmann2007": "Wiedmann, T., Lenzen, M., Turner, K. & Barrett, J. (2007). Examining the "
                    "global environmental impact of regional consumption activities. Ecological "
                    "Economics, 61(1), 15–26.",
    "hertwich_peters": "Hertwich, E. G. & Peters, G. P. (2009). Carbon footprint of nations: a "
                       "global, trade-linked analysis. Environmental Science & Technology, "
                       "43(16), 6414–6420.",
    "peters2008": "Peters, G. P. (2008). From production-based to consumption-based national "
                  "emission inventories. Ecological Economics, 65(1), 13–23.",
    "davis_caldeira": "Davis, S. J. & Caldeira, K. (2010). Consumption-based accounting of CO₂ "
                      "emissions. PNAS, 107(12), 5687–5692.",
    "hoekstra_water": "Hoekstra, A. Y. & Chapagain, A. K. (2007). Water footprints of nations: "
                      "water use by people as a function of their consumption pattern. Water "
                      "Resources Management, 21(1), 35–48.",
    "leontief1970": "Leontief, W. (1970). Environmental repercussions and the economic "
                    "structure: an input-output approach. Review of Economics and Statistics, "
                    "52(3), 262–271.",
    # ------------------------------------------------------------- social accounting
    "pyatt_round": "Pyatt, G. & Round, J. I. (1979). Accounting and fixed-price multipliers in a "
                   "social accounting matrix framework. Economic Journal, 89(356), 850–873.",
    "stone1985": "Stone, R. (1985). The disaggregation of the household sector in the national "
                 "accounts. In G. Pyatt & J. I. Round (eds.), Social Accounting Matrices: A "
                 "Basis for Planning. World Bank.",
    "pyatt_thorbecke": "Pyatt, G. & Thorbecke, E. (1976). Planning Techniques for a Better "
                       "Future. International Labour Office.",
    "defourny_thorbecke": "Defourny, J. & Thorbecke, E. (1984). Structural path analysis and "
                          "multiplier decomposition within a social accounting matrix "
                          "framework. Economic Journal, 94(373), 111–136.",
    "round2003": "Round, J. I. (2003). Social accounting matrices and SAM-based multiplier "
                 "analysis. In F. Bourguignon & L. A. Pereira da Silva (eds.), The Impact of "
                 "Economic Policies on Poverty and Income Distribution. World Bank.",
    "thorbecke2000": "Thorbecke, E. (2000). The use of social accounting matrices in modeling. "
                     "26th General Conference of the International Association for Research in "
                     "Income and Wealth.",
    "breisinger": "Breisinger, C., Thomas, M. & Thurlow, J. (2009). Social Accounting Matrices "
                  "and Multiplier Analysis: An Introduction with Exercises. IFPRI Food Security "
                  "in Practice 5.",
    "coates": "Coates, C. L. (1959). Flow-graph solutions of linear algebraic equations. IRE "
              "Transactions on Circuit Theory, 6(2), 170–187.",
    "mason": "Mason, S. J. (1956). Feedback theory: further properties of signal flow graphs. "
             "Proceedings of the IRE, 44(7), 920–926.",
    # ------------------------------------------------------------- decomposition over time
    "dietzenbacher_los": "Dietzenbacher, E. & Los, B. (1998). Structural decomposition "
                         "techniques: sense and sensitivity. Economic Systems Research, 10(4), "
                         "307–323.",
    "rose_casler": "Rose, A. & Casler, S. (1996). Input-output structural decomposition "
                   "analysis: a critical appraisal. Economic Systems Research, 8(1), 33–62.",
    "hoekstra_bergh": "Hoekstra, R. & van den Bergh, J. C. J. M. (2003). Comparing structural "
                      "decomposition analysis and index. Energy Economics, 25(1), 39–64.",
    # ------------------------------------------------------------- balancing and updating
    "stone1961": "Stone, R. (1961). Input-Output and National Accounts. OECD.",
    "bacharach": "Bacharach, M. (1970). Biproportional Matrices and Input-Output Change. "
                 "Cambridge University Press.",
    "lahr_mesnard": "Lahr, M. L. & de Mesnard, L. (2004). Biproportional techniques in "
                    "input-output analysis: table updating and structural analysis. Economic "
                    "Systems Research, 16(2), 115–134.",
    "junius_oosterhaven": "Junius, T. & Oosterhaven, J. (2003). The solution of updating or "
                          "regionalizing a matrix with both positive and negative entries. "
                          "Economic Systems Research, 15(1), 87–96.",
    "robinson": "Robinson, S., Cattaneo, A. & El-Said, M. (2001). Updating and estimating a "
                "social accounting matrix using cross entropy methods. Economic Systems "
                "Research, 13(1), 47–64.",
    # ------------------------------------------------------------- the manuals
    "un_handbook": "United Nations (2018). Handbook on Supply, Use and Input-Output Tables with "
                   "Extensions and Applications. Studies in Methods Series F No. 74 Rev. 1.",
    "sna2008": "European Commission, IMF, OECD, UN & World Bank (2009). System of National "
               "Accounts 2008. United Nations.",
    "eurostat_io": "Eurostat (2008). Eurostat Manual of Supply, Use and Input-Output Tables. "
                   "European Commission.",
}


def _n(v, d=6):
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
    return {"leontief": _leontief, "multipliers": _multipliers, "linkages": _linkages,
            "footprint": _footprint, "sam": _sam, "paths": _paths,
            "balance": _balance, "decompose": _decompose}[topic](lang, **kw)


def _leontief(lang, sectors=0, rho=float("nan"), rounds=0, gap=float("nan"),
              row_gap=float("nan"), col_gap=float("nan"), largest_mult=float("nan"),
              wrong_gap=float("nan"), **kw):
    r = [REFS["leontief1936"], REFS["leontief1941"], REFS["miller_blair"],
         REFS["hawkins_simon"], REFS["un_handbook"], REFS["ten_raa"]]
    if lang == "ar":
        return (f"بُني نموذج ليونتيف على جدولٍ من {_i(sectors)} قطاعاً. والجدول متطابقةٌ "
                f"محاسبية قبل أن يكون نموذجاً: إنتاج كل قطاع يُشترى إمّا من قطاعٍ آخر وإمّا "
                f"من الطلب النهائي، ونفقته تُدفع إمّا لقطاعٍ آخر وإمّا للقيمة المضافة. "
                f"والمتطابقتان مفحوصتان هنا لا مفترضتان: الصفوف تتوازن حتى {_e(row_gap)} "
                f"والأعمدة حتى {_e(col_gap)}.\n\n"
                f"ثم يُضاف افتراضٌ واحد فوق المتطابقة: أن القطاع يشتري مستلزماته بنسبٍ ثابتة "
                f"مما يُنتج، فتكون معاملاته الفنية A = Z·diag(x)⁻¹. ومن هذا الافتراض وحده "
                f"ينشأ كل جهاز المضاعفات والروابط والبصمات — فهو افتراضٌ قويّ، والجهاز "
                f"يُنقَل عنه كثيراً دون ذكره: لا بدائل بين المستلزمات، ولا وفورات حجم، ولا "
                f"تغيُّر في التقانة مع حجم الإنتاج.\n\n"
                f"**ومعكوس ليونتيف مجموعٌ لا معكوسٌ فقط.** فـ(I−A)⁻¹ = I + A + A² + … ولكل "
                f"حدٍّ معنى: الوحدة هي الشراء المباشر، وA ما يشتريه مورّدوك، وA² ما يشتريه "
                f"مورّدوهم. ولا تتقارب المتسلسلة إلا إذا كان الاقتصاد قادراً على إنتاج فائض "
                f"(شرط هوكنز-سايمون)، وأكبر قيمةٍ ذاتية لـA هنا {_n(rho)}. "
                f"وقد حُسب المعكوس بحلّ نظامٍ خطّي ثم قُوبل بمجموع المتسلسلة المقطوعة، "
                f"فاتّفقا حتى {_e(gap)}. وتُفسِّر أوّل {_i(rounds)} دورةٍ من سلسلة التوريد "
                f"90% من الاحتياج الكلّي، وهو قولٌ عن طول السلاسل في هذا الاقتصاد.\n\n"
                f"وأكبر مضاعف إنتاجٍ هنا {_n(largest_mult)}. والفحص الختامي أن يُعيد النموذج "
                f"إنتاج الجدول الذي بُني منه: إذا أُدخل الطلب النهائي للجدول نفسه وجب أن "
                f"يخرج إنتاجه القائم. وهذا يصحّ بالبناء، ولذلك يستحقّ الفحص — فهو الاختبار "
                f"الوحيد الذي يكشف مصفوفةً منقولة أو معاملاتٍ مُنسَّبةً إلى الصفوف بدل "
                f"الأعمدة، وهو الخطأ الأشيع لأن كلا الاتجاهين يُنتج معاملاتٍ تبدو معقولةً "
                f"بين الصفر والواحد. والتنسيب الخاطئ يُخطئ إنتاج الجدول نفسه بمقدار "
                f"{_n(wrong_gap, 4)} مقابل {_e(gap)} للتنسيب الصحيح.", r)
    return (f"The Leontief model is built on a table of {_i(sectors)} sectors. The table is an "
            f"accounting identity before it is a model: every sector's output is bought either "
            f"by another sector or by final demand, and every sector's outlay is paid either to "
            f"another sector or to value added. Both identities are checked here rather than "
            f"assumed — the rows balance to {_e(row_gap)} and the columns to {_e(col_gap)}.\n\n"
            f"One assumption is then laid on top of the identity: that a sector buys inputs in "
            f"fixed proportion to what it produces, giving the technical coefficients "
            f"A = Z·diag(x)⁻¹. From that single assumption the whole apparatus of multipliers, "
            f"linkages and footprints follows — so it is a strong assumption, and the apparatus "
            f"is often quoted without it. It rules out substitution between inputs, economies of "
            f"scale, and any change in technique as output changes.\n\n"
            f"**The Leontief inverse is a sum, not just an inverse.** (I−A)⁻¹ = I + A + A² + … "
            f"and each term means something: the identity is the direct purchase, A is what your "
            f"suppliers buy, A² what their suppliers buy. The series converges only when the "
            f"economy can produce a surplus (the Hawkins-Simon condition), and the largest "
            f"eigenvalue of A here is {_n(rho)}. The inverse was computed by solving a linear "
            f"system and then compared with the truncated series, and the two agree to "
            f"{_e(gap)}. The first {_i(rounds)} rounds of the supply chain account for 90% of "
            f"the total requirement, which is one way of saying how long the chains in this "
            f"economy are.\n\n"
            f"The largest output multiplier is {_n(largest_mult)}. The closing check is that the "
            f"model reproduces the table it was built from: feed in the table's own final demand "
            f"and the table's own gross output must come back. This holds by construction, which "
            f"is exactly why it is worth checking — it is the one test that catches a transposed "
            f"flow matrix or coefficients normalised by rows instead of columns, the commonest "
            f"such error because both directions produce plausible-looking coefficients between "
            f"zero and one. Normalising the wrong way misses the table's own output by "
            f"{_n(wrong_gap, 4)}, against {_e(gap)} for the correct normalisation.", r)


def _multipliers(lang, sectors=0, max_output=float("nan"), min_output=float("nan"),
                 best="", sim_gap=float("nan"), type2_min=float("nan"),
                 type2_max=float("nan"), has_type2=False, income=float("nan"),
                 employment=float("nan"), **kw):
    r = [REFS["miller_blair"], REFS["leontief1986"], REFS["round2003"], REFS["un_handbook"]]
    if lang == "ar":
        t = (f"مضاعف الإنتاج لقطاعٍ ما هو مجموع عموده في معكوس ليونتيف: الإنتاج الكلّي، في "
             f"كل القطاعات، الذي تُولّده وحدةٌ واحدة من الطلب النهائي على ذلك القطاع. وأكبر "
             f"مضاعفٍ هنا {_n(max_output)} في {best}: فمن تلك الوحدة تكون وحدةٌ إنتاج القطاع "
             f"نفسه و{_n(max_output - 1 if np.isfinite(max_output) else float('nan'))} "
             f"مسحوبةٌ من مورّديه ومورّديهم. وأصغرها {_n(min_output)}.\n\n"
             f"ومضاعفٌ دون 1.2 تقريباً يعني أن القطاع يشتري معظم مستلزماته من خارج هذا "
             f"الجدول — من الواردات أو من المستلزمات الأوّلية — وهي حقيقةٌ عن **حدود الجدول** "
             f"بقدر ما هي عن القطاع. فمضاعفٌ صغير في جدولٍ وطنيٍّ مفتوحٍ على التجارة لا يعني "
             f"ضعف الترابط، بل أن الترابط يقع خارج الحدّ المرسوم.\n\n"
             f"وقد فُحص كل مضاعفٍ بطريقٍ مستقلّ: أُدخلت وحدةٌ من الطلب النهائي ثم نُشرت دورةً "
             f"بعد دورة حتى تلاشى الفارق، وقُوبل الإنتاج المتراكم بالمضاعف المقروء من "
             f"المعكوس — فاتّفقا حتى {_e(sim_gap)}، والطريقان لا يتقاسمان شيئاً من الكود بعد "
             f"مصفوفة المعاملات.")
        if has_type2:
            t += (f"\n\nوإغلاق النموذج على الأُسر يرفع كل مضاعف إنتاجٍ بمعاملٍ بين "
                  f"{_n(type2_min)} و{_n(type2_max)}. **وهذا الارتفاع حسابٌ لا دليل**: فإضافة "
                  f"قناة إنفاقٍ لا يمكن أن تُخفِّض مضاعفاً. وما يقيسه هو معاملات الاستهلاك "
                  f"المُدخَلة — فمضاعف النوع الثاني دعوىً عن دالّة الاستهلاك، ولا يصحّ نقله "
                  f"دون نقلها معه. ولهذا كانت تلك المعاملات مُدخَلاً لا إعداداً.")
        else:
            t += ("\n\nويحتاج مضاعف النوع الثاني إلى الدخل لكل وحدة إنتاج **و**الاستهلاك لكل "
                  "وحدة دخلٍ أُسريّ، لأن إغلاق النموذج يستلزم شِقَّي حساب الأُسر كليهما. "
                  "فالمعروض هنا هو النوع الأول وحده.")
        return (t, r)
    t = (f"The output multiplier for a sector is the column sum of the Leontief inverse: the "
         f"total output, across all sectors, generated by one unit of final demand for that "
         f"sector. The largest here is {_n(max_output)}, in {best} — of which one unit is the "
         f"sector's own production and "
         f"{_n(max_output - 1 if np.isfinite(max_output) else float('nan'))} is drawn from its "
         f"suppliers and theirs. The smallest is {_n(min_output)}.\n\n"
         f"A multiplier below about 1.2 says the sector buys most of its inputs outside this "
         f"table — from imports or from primary inputs — and that is a fact about **the table's "
         f"boundary** as much as about the sector. A small multiplier in a national table of an "
         f"open economy does not mean weak integration; it means the integration lies outside "
         f"the line that was drawn.\n\n"
         f"Every multiplier was checked by an independent route: one unit of final demand was "
         f"injected and propagated round by round until the increment vanished, and the "
         f"accumulated output compared with the multiplier read off the inverse. They agree to "
         f"{_e(sim_gap)}, and the two routes share no code beyond the coefficient matrix.")
    if has_type2:
        t += (f"\n\nClosing the model with respect to households raises every output multiplier, "
              f"by a factor of between {_n(type2_min)} and {_n(type2_max)}. **That increase is "
              f"arithmetic, not evidence**: adding a spending channel cannot lower a multiplier. "
              f"What it measures is the consumption coefficients supplied — so a Type II "
              f"multiplier is a claim about the consumption function and should not be quoted "
              f"without it. That is why those coefficients are an input here and not a setting.")
    else:
        t += ("\n\nA Type II multiplier needs both income per unit of output **and** consumption "
              "per unit of household income, because closing the model requires both halves of "
              "the household account. Only Type I is reported here.")
    return (t, r)


def _linkages(lang, sectors=0, key=0, backward_only=0, forward_only=0, weak=0,
              changed="", n_changed=0, mean_gap=float("nan"), worst_extract="",
              extract_loss=float("nan"), extract_pct=float("nan"),
              halves_gap=float("nan"), **kw):
    r = [REFS["chenery_watanabe"], REFS["rasmussen"], REFS["hirschman"],
         REFS["dietzenbacher1992"], REFS["cella"], REFS["dietzenbacher_linden"],
         REFS["temurshoev"], REFS["ghosh"], REFS["oosterhaven1988"]]
    if lang == "ar":
        t = (f"الرابطة الخلفية تسأل كم يسحب القطاع من بقيّة الاقتصاد، والأمامية كم تسحب "
             f"البقيّة منه. والمقاييس الأربعة في المراجع: الخلفية المباشرة (تشينري-واتانابي) "
             f"مجاميع أعمدة A، والخلفية الكلّية (راسموسن) مجاميع أعمدة L مُنسَّبةً إلى وسطٍ "
             f"واحد، والأمامية المباشرة مجاميع صفوف **B** مصفوفة التوزيع، والأمامية الكلّية "
             f"مجاميع صفوف **G** معكوس غوش مُنسَّبةً.\n\n"
             f"والمقياس الرابع هو حيث تفترق الممارسة عن النظرية. فمجاميع صفوف L ما زالت "
             f"تُنشَر رابطةً أماميةً على نطاقٍ واسع، وهي تجمع معاملاتٍ كلٌّ منها مُنسَّبٌ "
             f"إلى **إنتاج قطاعٍ مختلف**، فالحدود المجموعة غير متجانسة؛ أما صفّ G فيُنسِّب "
             f"كل حدٍّ إلى الإنتاج نفسه، وهو ما يحتاجه مقياسٌ صفّي. والنتيجة القابلة للقياس "
             f"أن إعادة قياس إنتاج قطاعٍ واحد تترك مصفوفة التوزيع — ومعها الرابطة الأمامية "
             f"الغوشية — دون تغيُّرٍ بالضبط، بينما تُحرّك المقياس المبنيّ على L أضعافاً. "
             f"ودقّةٌ واجبة، فالحجّة سهلة المبالغة: التحجيم نفسه يُحرّك المقياس **الخلفيّ** "
             f"بالقدر ذاته، فليس ثبات الوحدات هو ما يفصل الخلفيّ عن الأماميّ. وإنما ينجو "
             f"الخلفيّ عملياً لأن الجداول الحقيقية بالقيمة، فكل القطاعات بوحدةٍ واحدة "
             f"أصلاً. والمقياسان الأماميان محسوبان هنا كلاهما.\n\n"
             f"والروابط المُنسَّبة متوسّطها واحدٌ بالبناء — مقيساً هنا على بُعد {_e(mean_gap)} "
             f"من الواحد — فالقيمة فوق الواحد تعني فوق المتوسّط، والمقارنة مع **هذا الاقتصاد** "
             f"لا مع مرجعٍ خارجي. ومن {_i(sectors)} قطاعاً صُنِّف {_i(key)} قطاعاً رائداً "
             f"و{_i(backward_only)} خلفيّ التوجّه و{_i(forward_only)} أماميّ التوجّه "
             f"و{_i(weak)} ضعيف الترابط.")
        if n_changed:
            t += (f"\n\n**وقياس الرابطة الأمامية من معكوس ليونتيف بدل معكوس غوش يُغيّر تصنيف "
                  f"{_i(n_changed)} قطاعاً: {changed}.** وهذا أثرٌ عمليٌّ لا نظريّ: سياسةٌ "
                  f"تستهدف «القطاعات الرائدة» قد تستهدف قطاعاتٍ مختلفة بحسب أيّ المعكوسين "
                  f"استُخدم، والمعكوس الصحيح للسؤال الأمامي هو معكوس غوش.")
        else:
            t += ("\n\nوعلى هذا الجدول يتصادف أن المقياسين الأماميين يُعطيان التصنيف نفسه. "
                  "وليست نتيجةً عامّة — تعتمد على تفاوت أحجام القطاعات — فيبقى المقياس "
                  "الغوشيّ هو ما يُنقَل.")
        t += (f"\n\nوالاستخلاص الافتراضي يسأل سؤالاً لا تُجيبه المضاعفات: كم من الإنتاج "
              f"يختفي إذا أُزيل القطاع كلّه؟ تُصفَّر صفوفه وأعمدته — فلا يشتري ولا يبيع — "
              f"ويُعاد حلّ النموذج. وإزالة {worst_extract} تُكلّف {_n(extract_loss, 2)} من "
              f"الإنتاج الكلّي، {_p(extract_pct)} منه. فقطاعٌ قد يكون مضاعفه صغيراً ويستحيل "
              f"مع ذلك الاستغناء عنه.\n\n"
              f"والشِقّان الخلفيّ والأماميّ لا يجتمعان إلى الكلّ: تبلغ الفجوة "
              f"{_n(halves_gap, 4)}. وهي التغذية الراجعة بين القناتين، تُحسَب مرّةً في "
              f"الاستخلاص الكامل ومرّتين لو جُمع الشِقّان — ولذلك يُعرَضان منفصلين ولا "
              f"يُجمعان أبداً.")
        return (t, r)
    t = (f"Backward linkage asks how much a sector draws from the rest of the economy; forward "
         f"linkage asks how much the rest draws from it. The four measures in the literature are "
         f"direct backward (Chenery-Watanabe), the column sums of A; total backward (Rasmussen), "
         f"the column sums of L normalised to a mean of one; direct forward, the row sums of "
         f"**B**, the allocation matrix; and total forward, the normalised row sums of **G**, the "
         f"Ghosh inverse.\n\n"
         f"The fourth is where practice and theory part company. Row sums of L are still widely "
         f"reported as forward linkage, and they add coefficients each normalised by a "
         f"**different sector's output**, so the terms being summed are not commensurable; a "
         f"row of G normalises every term by the same output, which is what a row measure "
         f"needs. The measurable consequence is that remeasuring one sector's output leaves the "
         f"allocation matrix, and so the Ghosh forward linkage, exactly unchanged while moving "
         f"the L-based measure by multiples. One precision, since the argument is easy to "
         f"overstate: the same rescaling moves the **backward** measure by just as much, so "
         f"units-invariance is not what separates backward from forward. What makes the backward "
         f"measure safe in practice is that real tables are in value terms, where every sector "
         f"already shares a unit. Both forward measures are computed here.\n\n"
         f"The normalised linkages average exactly one by construction, measured here at "
         f"{_e(mean_gap)} from one, so a value above one means above average and the comparison "
         f"is with **this economy** rather than an outside benchmark. Of {_i(sectors)} sectors, "
         f"{_i(key)} classify as key, {_i(backward_only)} as backward-oriented, "
         f"{_i(forward_only)} as forward-oriented and {_i(weak)} as weakly linked.")
    if n_changed:
        t += (f"\n\n**Measuring forward linkage from the Leontief inverse instead of the Ghosh "
              f"inverse changes the classification of {_i(n_changed)} sectors: {changed}.** That "
              f"is a practical consequence and not a theoretical one: a policy aimed at the key "
              f"sectors would aim at different sectors depending on which inverse was used, and "
              f"the inverse that answers the forward question is Ghosh's.")
    else:
        t += ("\n\nOn this table the two forward measures happen to agree on the classification. "
              "That is not a general result — it depends on how uneven the sector outputs are — "
              "so the Ghosh-based measure remains the one to quote.")
    t += (f"\n\nHypothetical extraction answers a question the multipliers do not: how much "
          f"output disappears if a sector is removed altogether? Its rows and columns are zeroed "
          f"— it neither buys nor sells — and the model re-solved. Removing {worst_extract} costs "
          f"{_n(extract_loss, 2)} of total output, {_p(extract_pct)} of it. A sector can have a "
          f"small multiplier and still be impossible to do without.\n\n"
          f"The backward and forward halves do not add to the whole: the gap reaches "
          f"{_n(halves_gap, 4)}. That is the feedback between the two channels, counted once in "
          f"the full extraction and twice if the halves are summed — which is why they are "
          f"reported separately and never added.")
    return (t, r)


def _footprint(lang, unit="tCO₂e", total_direct=float("nan"), total_embodied=float("nan"),
               gap=float("nan"), worst="", worst_gap=float("nan"), has_groups=False,
               group_total_gap=float("nan"), worst_group="", worst_group_gap=float("nan"),
               importer=True, regions=0, interregional=float("nan"),
               feedback_mean=float("nan"), **kw):
    r = [REFS["leontief1970"], REFS["wiedmann2007"], REFS["peters2008"],
         REFS["hertwich_peters"], REFS["davis_caldeira"], REFS["hoekstra_water"],
         REFS["timmer_wiod"], REFS["lenzen_eora"], REFS["isard"], REFS["miller1966"]]
    if lang == "ar":
        t = (f"البصمة تُعيد تخصيص الأثر من حيث يقع إلى من طلبه. فبكثافةٍ e لكل وحدة إنتاج "
             f"وطلبٍ نهائيّ f يكون المجموع المُجسَّد e′Lf، وتقول المصفوفة diag(e)·L·diag(f) "
             f"أيّ قطاعٍ يُصدِر (الصفوف) بسبب أيّ طلبٍ نهائيّ (الأعمدة).\n\n"
             f"والمتطابقة التي تجعل هذا موثوقاً هي **الحفظ**: إذا كان f هو الطلب النهائي "
             f"للجدول نفسه وجب أن يساوي e′Lf مقدار e′x المقيس مباشرةً. والمقيس هنا: "
             f"{_n(total_direct, 4)} مباشرةً مقابل {_n(total_embodied, 4)} مُجسَّداً من "
             f"{unit}، باتّفاقٍ حتى {_e(gap)}. ومجموعٌ مُجسَّدٌ يفوق المباشر يعني حسبةً "
             f"مزدوجةً في السلسلة، وأقلّ منه يعني سلسلةً مقطوعة.\n\n"
             f"والصفوف والأعمدة تُجيبان سؤالين مختلفين: الصفُّ يقول أين تُطلَق، والعمود يقول "
             f"طلبُ مَن أطلقها. وأكبر فارقٍ بينهما في {worst}، بمقدار "
             f"{_n(worst_gap, 4)} — وذلك الفارق هو مضمون البصمة كلّه، ولا يستطيع جردٌ "
             f"إنتاجيٌّ أن يُظهره.")
        if has_groups:
            t += (f"\n\nوالحسابان الإنتاجيّ والاستهلاكيّ يجتمعان إلى المجموع العالميّ نفسه "
                  f"حتى {_e(group_total_gap)} — ولا بدّ، لأن الانبعاثات نفسها تُخصَّص مرّتين، "
                  f"مرّةً للمُصدِر ومرّةً للمشتري النهائي. وأكبر فارقٍ في {worst_group}: "
                  f"{_n(worst_group_gap, 4)} {unit}، فهو مستورِدٌ صافٍ"
                  f"{'' if importer else ' — بل مُصدِّرٌ صافٍ'} للانبعاثات المُجسَّدة. "
                  f"**وهدفٌ يُوضَع على أحد الحسابين ويُقاس على الآخر يمكن أن يُستوفى دون أن "
                  f"تنخفض الانبعاثات في أيّ مكان** — وهي النقطة التي من أجلها وُضع المنهج.")
        if np.isfinite(interregional):
            t += (f"\n\nوالجدول متعدّد الأقاليم يضمّ {_i(regions)} أقاليم، "
                  f"و{_p(100 * interregional)} من التدفّقات الوسيطة تعبُر حدّاً إقليمياً — "
                  f"وهو كلّ سبب بناء الجدول هكذا: الجزء من كل سلسلةٍ الذي يُضطرّ جدولٌ "
                  f"أحاديّ الإقليم إلى افتراض عدمه. والتغذية الراجعة بين الأقاليم تُضيف "
                  f"{_p(feedback_mean)} وسطياً إلى المضاعفات، وذلك الرقم هو الجواب عمّا إذا "
                  f"كان هذا الجدول يستحقّ أن يكون متعدّد الأقاليم.")
        return (t, r)
    t = (f"A footprint reallocates an impact from where it occurs to whoever demanded it. With e "
         f"the intensity per unit of output and f final demand, the embodied total is e′Lf, and "
         f"the matrix diag(e)·L·diag(f) says which sector emits (rows) on account of which final "
         f"demand (columns).\n\n"
         f"The identity that makes this trustworthy is **conservation**: when f is the table's "
         f"own final demand, e′Lf must equal e′x, the directly measured total. Measured here: "
         f"{_n(total_direct, 4)} direct against {_n(total_embodied, 4)} embodied {unit}, "
         f"agreeing to {_e(gap)}. An embodied total above the direct total would mean double "
         f"counting along the chain; below it would mean a chain truncated.\n\n"
         f"The rows and the columns answer different questions. A row says where the {unit} are "
         f"released; a column says whose final demand released them. The two differ most for "
         f"{worst}, by {_n(worst_gap, 4)} — and that difference is the entire content of a "
         f"footprint, which a production inventory cannot show.")
    if has_groups:
        t += (f"\n\nThe production-based and consumption-based accounts sum to the same global "
              f"total to {_e(group_total_gap)} — they must, because the same emissions are being "
              f"allocated twice over, once to the emitter and once to the final buyer. "
              f"{worst_group} shows the largest difference, {_n(worst_group_gap, 4)} {unit}, "
              f"making it a net {'importer' if importer else 'exporter'} of embodied emissions. "
              f"**A target set on one account and measured on the other can be met without any "
              f"emissions falling anywhere** — which is the point the method exists to make.")
    if np.isfinite(interregional):
        t += (f"\n\nThe multi-regional table covers {_i(regions)} regions, and "
              f"{_p(100 * interregional)} of intermediate flows cross a regional border — which "
              f"is the whole reason for building it this way: it is the part of every supply "
              f"chain a single-region table has to assume away. Interregional feedback adds "
              f"{_p(feedback_mean)} to the multipliers on average, and that figure is the answer "
              f"to whether this table needed to be multi-regional.")
    return (t, r)


def _sam(lang, accounts=0, endogenous=0, exogenous=0, imbalance=float("nan"),
         balanced=True, mult_gap=float("nan"), add_gap=float("nan"),
         closed=float("nan"), open_loop=float("nan"), transfer=float("nan"),
         largest=float("nan"), largest_account="", **kw):
    r = [REFS["pyatt_round"], REFS["stone1985"], REFS["pyatt_thorbecke"], REFS["round2003"],
         REFS["thorbecke2000"], REFS["breisinger"], REFS["sna2008"]]
    if lang == "ar":
        t = (f"مصفوفة الحسابات الاجتماعية تُسجّل كل دفعةٍ في الاقتصاد مقبوضاً لحسابٍ ومدفوعاً "
             f"من آخر، فـ**كل مجموع صفٍّ لا بدّ أن يساوي مجموع عموده**. وهذا هو كل مضمون "
             f"كلمة «محاسبية» في الاسم. والمقيس هنا: أسوأ فارقٍ {_n(imbalance, 4)}، "
             f"فالمصفوفة {'موازنةٌ' if balanced else '**غير موازنة**'}.\n\n"
             f"و{_i(endogenous)} من {_i(accounts)} حساباً داخليّ و{_i(exogenous)} خارجيّ. "
             f"**وهذا التقسيم هو الافتراض المركزي في أيّ مضاعف SAM**: الحساب الداخلي يستجيب "
             f"للحقن والخارجي لا يستجيب. ونقل الحكومة من الخارجي إلى الداخلي يُكبِّر "
             f"المضاعفات، والرقم وحده لا يُنبئ بأيّ تقسيمٍ استُخدم — ولذلك يُذكَر مع كل "
             f"نتيجةٍ هنا.\n\n"
             f"وأكبر مجموعِ عمودٍ في مصفوفة المضاعفات {_n(largest)} في {largest_account}: هو "
             f"الدخل الكلّي المُولَّد لكل وحدةٍ تُحقَن هناك.\n\n"
             f"وتفكيك بيات-راوند (1979) يقسم المضاعف إلى ثلاثة آثار، وكلا صورتَي القسمة "
             f"متطابقةٌ تامّةٌ لا تقريب: الضربية M = M₃M₂M₁، والجمعية "
             f"M = I + (M₁−I) + (M₂−I)M₁ + (M₃−I)M₂M₁. فـM₁ **أثر التحويل** داخل كُتلةٍ "
             f"واحدة، وM₂ **الحلقة المفتوحة** تمرّ من كتلةٍ إلى أخرى دون عودة، وM₃ **الحلقة "
             f"المغلقة** تدور الدائرة كلّها — الإنتاج يدفع لعوامل الإنتاج، والعوامل تدفع "
             f"للأُسر، والأُسر تشتري الإنتاج — فتعود. والثالث هو ما يُميّز مضاعف SAM عن "
             f"مضاعف المدخلات والمخرجات.\n\n"
             f"والضربية تُعيد إنتاج M حتى {_e(mult_gap)} والجمعية حتى {_e(add_gap)}. وهما "
             f"متطابقتان، فهذان الرقمان حسابٌ مُتحقَّقٌ لا حُسن مطابقة — وتفكيكٌ لا يجتمع إلى "
             f"ما يُفكِّكه ليس تفكيكاً. ومن مجموع التأثير في المصفوفة {_p(closed)} **حلقةٌ "
             f"مغلقة** و{_p(open_loop)} حلقةٌ مفتوحة و{_p(transfer)} يدور داخل كتلة. "
             f"والحلقة المغلقة هي ما يُضيفه SAM على جدول المدخلات والمخرجات، فحين تهيمن يكون "
             f"مضاعف المدخلات والمخرجات المحسوب على البيانات نفسها مُقلِّلاً بنحو ذلك "
             f"القدر.")
        return (t, r)
    return (f"A social accounting matrix records every payment in an economy as a receipt by one "
         f"account and an outlay by another, so **every row sum must equal the corresponding "
         f"column sum**. That is the entire content of the word 'accounting' in the name. "
         f"Measured here: the worst discrepancy is {_n(imbalance, 4)}, so the matrix "
         f"{'balances' if balanced else '**does not balance**'}.\n\n"
         f"{_i(endogenous)} of {_i(accounts)} accounts are endogenous and {_i(exogenous)} "
         f"exogenous. **That split is the central assumption of any SAM multiplier**: an "
         f"endogenous account responds to an injection and an exogenous one does not. Moving "
         f"government from exogenous to endogenous makes the multipliers larger, and the number "
         f"alone cannot tell you which split was used — which is why it is reported with every "
         f"result here.\n\n"
         f"The largest column sum of the multiplier matrix is {_n(largest)}, in "
         f"{largest_account}: the total income generated per unit injected there.\n\n"
         f"The Pyatt-Round (1979) decomposition splits the multiplier into three effects, and "
         f"both forms of the split are exact identities rather than approximations: "
         f"multiplicative, M = M₃M₂M₁, and additive, "
         f"M = I + (M₁−I) + (M₂−I)M₁ + (M₃−I)M₂M₁. M₁ is the **transfer** effect, influence "
         f"circulating inside one block; M₂ the **open loop**, influence passing between blocks "
         f"without returning; M₃ the **closed loop**, influence going round the whole circuit — "
         f"production pays factors, factors pay households, households buy production — and "
         f"coming back. The third is what distinguishes a SAM multiplier from an input-output "
         f"one.\n\n"
         f"The multiplicative form reproduces M to {_e(mult_gap)} and the additive form to "
         f"{_e(add_gap)}. Both are identities, so these are the arithmetic verified and not a "
         f"goodness of fit — a decomposition that did not sum to the matrix it decomposes would "
         f"not be one. Of the total influence in the matrix, {_p(closed)} is **closed-loop**, "
         f"{_p(open_loop)} open-loop and {_p(transfer)} circulates within a block. The closed "
         f"loop is what a SAM adds to an input-output table, and when it dominates, an "
         f"input-output multiplier computed on the same data understates the effect by roughly "
         f"that much.", r)


def _paths(lang, source="", target="", n_paths=0, total=float("nan"),
           accounted=float("nan"), gap=float("nan"), top_path="", top_share=float("nan"),
           paths80=0, max_mult=float("nan"), **kw):
    r = [REFS["defourny_thorbecke"], REFS["coates"], REFS["mason"], REFS["round2003"],
         REFS["pyatt_round"]]
    if lang == "ar":
        return (f"المسار الأوّليّ طريقٌ لا يزور حساباً مرّتين. والتأثير السائر فيه هو حاصل "
                f"ضرب المعاملات على أقواسه، مضروباً في **مضاعف المسار** الذي يُحاسب كل "
                f"دائرةٍ بين الحسابات التي لا يمسّها المسار. وصيغة الكسب لكوتس (1959) تجعل "
                f"هذا تامّاً:\n\n"
                f"L[i,j] = Σ على المسارات الأوّلية من j إلى i من (حاصل ضرب الأقواس) × "
                f"det(I − A مقصورةً على الحسابات خارج المسار) ÷ det(I − A)\n\n"
                f"فتجتمع تأثيرات المسارات إلى التأثير الكلّي بالضبط، وذلك المجموع هو الفحص "
                f"المذكور هنا. ويسير {_i(n_paths)} مساراً أوّلياً من {source} إلى {target}، "
                f"وتجتمع تأثيراتها إلى {_n(accounted, 8)} مقابل {_n(total, 8)} في معكوس "
                f"ليونتيف — باتّفاقٍ حتى {_e(gap)}. فالمسارات تُفسِّر المضاعف كلّه لا جزءاً "
                f"منه.\n\n"
                f"**والقيمة العملية أن المضاعف يقول كم، والمسارات تقول عبر ماذا.** فأكبر "
                f"{_i(paths80)} مساراً يحمل 80% من التأثير، وأقواها {top_path} بنسبة "
                f"{_p(top_share)}. وسياسةٌ تستهدف سلسلةً تحمل 3% من الأثر لن تُنتج المضاعف "
                f"الذي اُستُشهد به لتبريرها. ومضاعف مسارٍ فوق الواحد يعني أن الحسابات خارج "
                f"المسار تُغذّيه راجعةً، وأكبرها هنا {_n(max_mult, 4)}.", r)
    return (f"An elementary path is a route that visits no account twice. The influence "
            f"travelling along it is the product of the coefficients on its arcs, multiplied by "
            f"a **path multiplier** that accounts for every circuit among the accounts the path "
            f"does not touch. Coates' (1959) gain formula makes this exact:\n\n"
            f"L[i,j] = Σ over elementary paths from j to i of (∏ arcs) · "
            f"det(I − A restricted to the accounts off the path) ÷ det(I − A)\n\n"
            f"so the path influences sum to the total influence exactly, and that sum is the "
            f"check reported here. {_i(n_paths)} elementary paths run from {source} to "
            f"{target}, and their influences sum to {_n(accounted, 8)} against {_n(total, 8)} in "
            f"the Leontief inverse — agreeing to {_e(gap)}. The paths therefore account for the "
            f"whole of the multiplier and not a part of it.\n\n"
            f"**The practical value is that a multiplier says how large an effect is while the "
            f"paths say through what.** The largest {_i(paths80)} paths carry 80% of the "
            f"influence, the strongest being {top_path} at {_p(top_share)}. A policy aimed at a "
            f"chain carrying 3% of the effect will not produce the multiplier that was quoted to "
            f"justify it. A path multiplier above one means the accounts off the path feed "
            f"influence back into it; the largest here is {_n(max_mult, 4)}.", r)


def _balance(lang, iterations=0, row_err=float("nan"), col_err=float("nan"),
             zeros=True, moved=float("nan"), before=float("nan"), after=float("nan"),
             **kw):
    r = [REFS["stone1961"], REFS["bacharach"], REFS["lahr_mesnard"],
         REFS["junius_oosterhaven"], REFS["robinson"], REFS["un_handbook"]]
    if lang == "ar":
        return (f"RAS طريقةٌ لعملين. الأول **الموازنة**: مصفوفةٌ مُجمَّعةٌ من الحسابات "
                f"القومية ومسحٍ للأُسر وجدولٍ للتجارة لا تُحقّق تساوي مجاميع الصفوف "
                f"والأعمدة، فتُصالحها RAS. والثاني **التحديث**: جدولٌ من سنة تعدادٍ، "
                f"مُقاساً إلى مجاميع هذا العام المعروفة، بدل جدولٍ لم يبنه أحد بعد.\n\n"
                f"وما تحفظه RAS وما لا تحفظه يستحقّ الدقّة. تحفظ **نمط الإشارة** — فالخليّة "
                f"الصفرية تبقى صفراً، ولهذا لا تستطيع اختراع معاملةٍ قال الأصل إنها لا تحدث — "
                f"وتحفظ البنية التناسبية الثنائية. و**لا تحفظ أيّ معامل بعينه**، فمعاملٌ "
                f"فنيٌّ مأخوذٌ من جدولٍ محدَّثٍ بـRAS افتراضٌ لا مشاهدة.\n\n"
                f"وقد تقاربت في {_i(iterations)} تكرارة: مجاميع الصفوف تطابق أهدافها حتى "
                f"{_e(row_err)} والأعمدة حتى {_e(col_err)}، ونمط الأصفار "
                f"{'محفوظ' if zeros else '**غير محفوظ**'}، وأكبر خليّةٍ تحرّكت بمقدار "
                f"{_n(moved, 4)}. وكان أسوأ عدم توازنٍ {_n(before, 4)} قبل الموازنة و"
                f"{_e(after)} بعدها.\n\n"
                f"وهدف كل حسابٍ هو منتصف مقبوضاته ومدفوعاته، فيُقسَم التعديل بالتساوي بدل "
                f"معاملة أحد الطرفين صحيحاً — ولا توجد في الجدول نفسه معلومةٌ تقول أيّهما "
                f"الصحيح. وتوزّع RAS الفارق تناسبياً ثنائياً لأنه تعديل **أقلّ المعلومات**، "
                f"لا لأن الاقتصاد تعدّل كذلك.", r)
    return (f"RAS does two jobs. The first is **balancing**: a matrix assembled from national "
            f"accounts, a household survey and a trade table will not satisfy row sums equal "
            f"column sums, and RAS reconciles it. The second is **updating**: a table from a "
            f"census year, scaled to this year's known totals, in place of a table nobody has "
            f"built yet.\n\n"
            f"What RAS preserves and what it does not is worth being exact about. It preserves "
            f"the **sign pattern** — a zero cell stays zero, which is why it cannot invent a "
            f"transaction the original said does not happen — and it preserves the "
            f"biproportional structure. It does **not** preserve any individual coefficient, so "
            f"a technical coefficient quoted from a RAS-updated table is an assumption and not "
            f"an observation.\n\n"
            f"It converged in {_i(iterations)} iterations: row totals match their targets to "
            f"{_e(row_err)} and column totals to {_e(col_err)}, the zero pattern is "
            f"{'preserved' if zeros else '**not preserved**'}, and the largest single cell moved "
            f"by {_n(moved, 4)}. The worst imbalance was {_n(before, 4)} before balancing and "
            f"{_e(after)} after.\n\n"
            f"Each account's target is the midpoint of its own receipts and outlays, which "
            f"splits the adjustment evenly rather than treating one side as correct — there is "
            f"no information in the table itself to say which side is. RAS distributes the "
            f"discrepancy biproportionally because that is the **least-information** adjustment, "
            f"not because the economy adjusted that way.", r)


def _decompose(lang, total=float("nan"), tech=float("nan"), dem=float("nan"),
               tech_share=float("nan"), gap_a=float("nan"), gap_b=float("nan"),
               gap_avg=float("nan"), spread=float("nan"), **kw):
    r = [REFS["dietzenbacher_los"], REFS["rose_casler"], REFS["hoekstra_bergh"],
         REFS["miller_blair"]]
    if lang == "ar":
        return (f"بجدولين يتفكّك Δx = L₁f₁ − L₀f₀ إلى أثر تقانةٍ وأثر طلب. وهناك طريقان "
                f"للقسمة وكلاهما تامّ: ΔL·f₀ + L₁·Δf، وΔL·f₁ + L₀·Δf. فكلٌّ متطابقة، فلا "
                f"يُرفَض أحدهما على الحساب، ويُعطيان جوابين مختلفين لأن **التفاعل** بين "
                f"التغيُّرين لا بدّ أن يُحمَّل على أحد الأثرين.\n\n"
                f"وقد تغيّر الإنتاج الكلّي بمقدار {_n(total, 2)}، يُنسِب التفكيك الوسطيّ منه "
                f"{_n(tech, 2)} إلى تغيُّر التقانة و{_n(dem, 2)} إلى تغيُّر الطلب النهائي — "
                f"{_p(tech_share)} و{_p(100 - tech_share if np.isfinite(tech_share) else float('nan'))} "
                f"على الترتيب.\n\n"
                f"والصورتان القطبيتان تُعيدان إنتاج التغيُّر الكلّي بالضبط ({_e(gap_a)} و"
                f"{_e(gap_b)})، وكذلك وسطهما ({_e(gap_avg)}): فهي متطابقات. لكنهما "
                f"تختلفان بينهما بما يصل إلى {_n(spread, 4)} في أثر التقانة لقطاعٍ واحد. "
                f"**وذلك الفارق هو دقّة هذا المنهج**، وهو الرقم الأكثر إغفالاً حين يُنقَل "
                f"تفكيك. وقد أثبت ديتسنباخر ولوس (1998) أن لـk عاملاً !k صورةً، وأوصيا "
                f"بالوسط؛ ولعاملين يكون وسط القطبيتين هو الخيار القياسي.", r)
    return (f"With two tables, Δx = L₁f₁ − L₀f₀ splits into a technology effect and a demand "
            f"effect. There are two ways to split it and both are exact: ΔL·f₀ + L₁·Δf, and "
            f"ΔL·f₁ + L₀·Δf. Each is an identity, so neither can be rejected on the arithmetic, "
            f"and they give different answers because the **interaction** between the two "
            f"changes must be charged to one effect or the other.\n\n"
            f"Total output changed by {_n(total, 2)}, of which the average decomposition "
            f"attributes {_n(tech, 2)} to changing technology and {_n(dem, 2)} to changing final "
            f"demand — {_p(tech_share)} and "
            f"{_p(100 - tech_share if np.isfinite(tech_share) else float('nan'))} "
            f"respectively.\n\n"
            f"Both polar forms reproduce the total change exactly ({_e(gap_a)} and {_e(gap_b)}), "
            f"as does their average ({_e(gap_avg)}): they are identities. But they disagree with "
            f"each other by up to {_n(spread, 4)} on the technology effect for a single sector. "
            f"**That spread is the precision of this method**, and it is the figure most often "
            f"left out when a decomposition is reported. Dietzenbacher and Los (1998) show that "
            f"with k factors there are k! such forms and recommend the average; for two factors "
            f"the average of the two polar forms is the standard choice.", r)


# ==========================================================
# code for the reader
# ==========================================================
_PY = {
    "leontief": '''import numpy as np

# The canonical two-sector table (Miller & Blair, Input-Output Analysis).
Z = np.array([[150.0, 500.0], [200.0, 100.0]])
f = np.array([350.0, 1700.0])
x = Z.sum(axis=1) + f                      # the row identity: output = sales + final demand

A = Z / x[None, :]                         # technical coefficients: NORMALISE BY COLUMNS
I = np.eye(len(x))

# Does the economy produce a surplus? Without this the inverse is arithmetic with no meaning.
rho = np.max(np.abs(np.linalg.eigvals(A)))
assert rho < 1, f"not productive: spectral radius {rho:.4f}"

L = np.linalg.solve(I - A, I)              # the Leontief inverse

# The independent check: the inverse IS the sum I + A + A^2 + ...
S, term = I.copy(), I.copy()
for _ in range(200):
    term = term @ A
    S = S + term
print("solve vs power series:", np.abs(L - S).max())      # ~1e-16

# The closing check: the model must reproduce the table it was built from.
print("reproduces own output:", np.abs(L @ f - x).max())   # ~1e-13

# The error this catches: normalising by rows instead of columns gives plausible-looking
# coefficients and a completely wrong answer.
A_wrong = Z / x[:, None]
print("row-normalised misses output by:", np.abs(np.linalg.solve(I - A_wrong, f) - x).max())
''',
    "multipliers": '''import numpy as np

Z = np.array([[150.0, 500.0], [200.0, 100.0]])
f = np.array([350.0, 1700.0])
x = Z.sum(axis=1) + f
A = Z / x[None, :]
I = np.eye(len(x))
L = np.linalg.solve(I - A, I)

out1 = L.sum(axis=0)                        # Type I output multipliers = column sums of L
print("Type I:", out1)

# The independent route: inject one unit and propagate the rounds to convergence.
for j in range(len(x)):
    d = np.zeros(len(x)); d[j] = 1.0
    acc, cur = d.copy(), d.copy()
    for _ in range(5000):
        cur = A @ cur
        acc = acc + cur
        if np.abs(cur).max() < 1e-15:
            break
    print(f"  sector {j}: inverse {out1[j]:.10f}  simulated {acc.sum():.10f}")

# Type II: close the model with respect to households.
h = np.array([0.30, 0.25])                  # income per unit of output
c = np.array([0.55, 0.40])                  # consumption per unit of household income
n = len(x)
Ac = np.zeros((n + 1, n + 1))
Ac[:n, :n], Ac[:n, n], Ac[n, :n] = A, c, h
Lc = np.linalg.solve(np.eye(n + 1) - Ac, np.eye(n + 1))
out2 = Lc[:n, :n].sum(axis=0)
print("Type II:", out2, "| ratio:", out2 / out1)
# The ratio is arithmetic, not evidence: adding a spending channel cannot lower a multiplier.
''',
    "linkages": '''import numpy as np

Z = np.array([[220.0, 310.0, 480.0, 30.0], [40.0, 95.0, 520.0, 25.0],
              [55.0, 180.0, 210.0, 45.0], [180.0, 140.0, 250.0, 110.0]])
f = np.array([650.0, 420.0, 1310.0, 445.0])
x = Z.sum(axis=1) + f
I = np.eye(len(x))

A = Z / x[None, :]                          # technical coefficients
B = Z / x[:, None]                          # allocation coefficients
L = np.linalg.solve(I - A, I)               # Leontief (demand-driven)
G = np.linalg.solve(I - B, I)               # Ghosh (supply-driven)

# The relation between them, proved rather than asserted.
print("G vs diag(x)^-1 L diag(x):", np.abs(G - (L * x[None, :]) / x[:, None]).max())

bl = L.sum(axis=0); bl /= bl.mean()         # normalised backward linkage
fl = G.sum(axis=1); fl /= fl.mean()         # normalised forward linkage -- from G, not L
fl_wrong = L.sum(axis=1); fl_wrong /= fl_wrong.mean()

for i in range(len(x)):
    cls = "key" if bl[i] > 1 and fl[i] > 1 else "backward" if bl[i] > 1 else \\
        "forward" if fl[i] > 1 else "weak"
    alt = "key" if bl[i] > 1 and fl_wrong[i] > 1 else "backward" if bl[i] > 1 else \\
        "forward" if fl_wrong[i] > 1 else "weak"
    flag = "  <-- classification changes" if cls != alt else ""
    print(f"sector {i}: BL {bl[i]:.4f}  FL(G) {fl[i]:.4f}  FL(L) {fl_wrong[i]:.4f}  "
          f"{cls:9s}{flag}")
# Row sums of L add coefficients with different sectors' outputs in their denominators, so
# that measure changes if a sector is remeasured in different units.
''',
    "footprint": '''import numpy as np

Z = np.array([[220.0, 310.0, 480.0, 30.0], [40.0, 95.0, 520.0, 25.0],
              [55.0, 180.0, 210.0, 45.0], [180.0, 140.0, 250.0, 110.0]])
f = np.array([650.0, 420.0, 1310.0, 445.0])
x = Z.sum(axis=1) + f
A = Z / x[None, :]
L = np.linalg.solve(np.eye(len(x)) - A, np.eye(len(x)))

e = np.array([0.62, 1.85, 0.44, 0.27])      # emissions per unit of output

direct = e * (L @ f)                        # emitted by each sector
embodied = (e[:, None] * L) * f[None, :]    # row = emitter, column = final demand

# CONSERVATION: every unit emitted is embodied in exactly one unit of final demand.
print(f"direct {direct.sum():.6f}  embodied {embodied.sum():.6f}  "
      f"gap {abs(direct.sum() - embodied.sum()):.3e}")

for i in range(len(x)):
    print(f"sector {i}: emits {direct[i]:9.3f}   embodied in its own final demand "
          f"{embodied[:, i].sum():9.3f}   balance {embodied[:, i].sum() - direct[i]:+9.3f}")
# A row says where emissions are released; a column says whose demand released them. The gap
# between the two is the entire content of a footprint.
''',
    "sam": '''import numpy as np

# A small SAM: activities (0-2), factors (3-4), institutions (5-6), rest of world (7).
T = np.array([
    [199.6, 220.8, 321.5,   0.0,   0.0, 120.5, 19.8, 167.8],
    [ 50.3,  88.0, 455.5,   0.0,   0.0, 125.0, 12.8,  98.4],
    [ 71.9, 183.4, 193.8,   0.0,   0.0, 740.6, 85.5, 379.7],
    [257.4, 112.6, 190.0,   0.0,   0.0,   0.0,  0.0,   0.0],
    [201.3, 140.1, 238.6,   0.0,   0.0,   0.0,  0.0,   0.0],
    [  0.0,   0.0,   0.0, 560.0, 481.4,   0.0, 88.3,  40.3],
    [ 33.9,  21.6,  49.5,   0.0,  98.6,  77.7,  0.0,  16.3],
    [235.7,  63.4, 206.2,   0.0,   0.0, 106.2, 91.0,   0.0]])

print("worst imbalance:", np.abs(T.sum(axis=1) - T.sum(axis=0)).max())

endo = list(range(7))                       # rest of world exogenous
y = T.sum(axis=0)
S = (T / y[None, :])[np.ix_(endo, endo)]
n = len(endo)
M = np.linalg.solve(np.eye(n) - S, np.eye(n))

# Pyatt-Round: split the endogenous accounts into blocks and decompose.
blocks = [[0, 1, 2], [3, 4], [5, 6]]
Sd = np.zeros_like(S)
for b in blocks:
    Sd[np.ix_(b, b)] = S[np.ix_(b, b)]
So = S - Sd
M1 = np.linalg.solve(np.eye(n) - Sd, np.eye(n))          # transfer
Astar = M1 @ So
M2 = np.eye(n) + Astar + Astar @ Astar                   # open loop
M3 = np.linalg.solve(np.eye(n) - Astar @ Astar @ Astar, np.eye(n))   # closed loop

print("multiplicative M3 M2 M1 vs M:", np.abs(M3 @ M2 @ M1 - M).max())
parts = [np.eye(n), M1 - np.eye(n), (M2 - np.eye(n)) @ M1, (M3 - np.eye(n)) @ M2 @ M1]
print("additive sum vs M:", np.abs(sum(parts) - M).max())
sh = [np.abs(p).sum() for p in parts]
print("shares %:", [round(100 * v / sum(sh), 2) for v in sh])
# Both are identities. A decomposition that did not sum to the matrix would not be one.
''',
    "paths": '''import numpy as np

# Which chains carry the influence, by Coates' gain formula -- exact, not approximate.
A = np.array([[0.15, 0.25, 0.05], [0.20, 0.05, 0.30], [0.10, 0.18, 0.08]])
n = len(A)
I = np.eye(n)
L = np.linalg.solve(I - A, I)
det_full = np.linalg.det(I - A)

def elementary(j, i):
    """Every path from j to i visiting no node twice, with its influence."""
    out = []
    def walk(cur, chain, prod):
        if cur == i and len(chain) > 1:
            off = [q for q in range(n) if q not in chain]
            sub = np.linalg.det(I[np.ix_(off, off)] - A[np.ix_(off, off)]) if off else 1.0
            out.append((chain[:], prod, sub / det_full, prod * sub / det_full))
            return
        for q in range(n):
            if q not in chain and A[q, cur] != 0:
                walk(q, chain + [q], prod * A[q, cur])
    walk(j, [j], 1.0)
    if i == j:
        off = [q for q in range(n) if q != j]
        sub = np.linalg.det(I[np.ix_(off, off)] - A[np.ix_(off, off)]) if off else 1.0
        out.append(([j], 1.0, sub / det_full, sub / det_full))
    return out

for j in range(n):
    for i in range(n):
        ps = elementary(j, i)
        tot = sum(p[3] for p in ps)
        print(f"{j} -> {i}: {len(ps):2d} paths, sum {tot:.10f}, L[i,j] {L[i, j]:.10f}, "
              f"gap {abs(tot - L[i, j]):.2e}")
# The paths account for the WHOLE multiplier, which is what makes the decomposition useful:
# a multiplier says how large an effect is, the paths say through what.
''',
    "balance": '''import numpy as np

# A draft SAM that does not balance -- the realistic starting point.
T = np.array([
    [180.0, 260.0, 430.0,   0.0,   0.0, 150.0,  20.0, 210.0],
    [ 35.0,  80.0, 470.0,   0.0,   0.0, 120.0,  10.0,  95.0],
    [ 45.0, 150.0, 180.0,   0.0,   0.0, 640.0,  60.0, 330.0],
    [210.0, 120.0, 230.0,   0.0,   0.0,   0.0,   0.0,   0.0],
    [165.0, 150.0, 290.0,   0.0,   0.0,   0.0,   0.0,   0.0],
    [  0.0,   0.0,   0.0, 560.0, 480.0,   0.0, 115.0,  65.0],
    [ 30.0,  25.0,  65.0,   0.0,  75.0,  95.0,   0.0,  20.0],
    [185.0,  65.0, 240.0,   0.0,   0.0, 115.0,  80.0,   0.0]])
r, c = T.sum(axis=1), T.sum(axis=0)
print("worst imbalance before:", np.abs(r - c).max())

# Targets: the midpoint of each account's own receipts and outlays. They are consistent by
# construction, since the two grand totals are the same number.
t = 0.5 * (r + c)

X = T.copy()
for it in range(5000):
    rs = X.sum(axis=1)
    X = X * np.where(rs > 1e-12, t / np.where(rs > 1e-12, rs, 1), 1)[:, None]
    cs = X.sum(axis=0)
    X = X * np.where(cs > 1e-12, t / np.where(cs > 1e-12, cs, 1), 1)[None, :]
    if max(np.abs(X.sum(axis=1) - t).max(), np.abs(X.sum(axis=0) - t).max()) < 1e-12:
        break
print(f"converged in {it + 1} iterations; imbalance after: "
      f"{np.abs(X.sum(axis=1) - X.sum(axis=0)).max():.3e}")
print("zero pattern preserved:", np.all((T == 0) == (X == 0)))
print("largest cell moved:", np.abs(X - T).max())
# RAS preserves the zero pattern -- it cannot invent a transaction the original ruled out --
# but it preserves no individual coefficient, so an updated coefficient is an assumption.
''',
    "decompose": '''import numpy as np

def inverse(Z, f):
    x = Z.sum(axis=1) + f
    A = Z / x[None, :]
    return np.linalg.solve(np.eye(len(x)) - A, np.eye(len(x))), x

Z0 = np.array([[220.0, 310.0], [40.0, 95.0]]);  f0 = np.array([650.0, 420.0])
Z1 = np.array([[240.0, 290.0], [55.0, 120.0]]); f1 = np.array([720.0, 500.0])
L0, x0 = inverse(Z0, f0)
L1, x1 = inverse(Z1, f1)

dL, df, dx = L1 - L0, f1 - f0, x1 - x0

# Two polar forms. BOTH are exact identities -- neither can be rejected on the arithmetic.
a_tech, a_dem = dL @ f0, L1 @ df
b_tech, b_dem = dL @ f1, L0 @ df
print("polar A reproduces dx:", np.abs(a_tech + a_dem - dx).max())
print("polar B reproduces dx:", np.abs(b_tech + b_dem - dx).max())

tech, dem = 0.5 * (a_tech + b_tech), 0.5 * (a_dem + b_dem)
print("average reproduces dx:", np.abs(tech + dem - dx).max())
print(f"technology {tech.sum():+.2f}  demand {dem.sum():+.2f}  total {dx.sum():+.2f}")

# THE FIGURE USUALLY LEFT OUT: how far the two forms disagree. That is the precision of
# the method, and it is the interaction term that belongs to neither effect.
print("spread between the forms:", np.abs(a_tech - b_tech).max())
''',
}

_R = {
    "leontief": '''Z <- matrix(c(150, 200, 500, 100), nrow = 2)
f <- c(350, 1700)
x <- rowSums(Z) + f
A <- Z / rep(x, each = nrow(Z))          # normalise by COLUMNS
I <- diag(nrow(Z))

rho <- max(Mod(eigen(A)$values))
stopifnot(rho < 1)                        # productive, or the inverse has no meaning

L <- solve(I - A)
S <- I; term <- I
for (k in 1:200) { term <- term %*% A; S <- S + term }
cat("solve vs power series:", max(abs(L - S)), "\\n")
cat("reproduces own output:", max(abs(L %*% f - x)), "\\n")
''',
    "multipliers": '''Z <- matrix(c(150, 200, 500, 100), nrow = 2)
f <- c(350, 1700); x <- rowSums(Z) + f
A <- Z / rep(x, each = nrow(Z)); I <- diag(nrow(Z))
L <- solve(I - A)
out1 <- colSums(L)
cat("Type I:", out1, "\\n")

# Type II: close with respect to households.
h <- c(0.30, 0.25); cc <- c(0.55, 0.40); n <- nrow(A)
Ac <- matrix(0, n + 1, n + 1)
Ac[1:n, 1:n] <- A; Ac[1:n, n + 1] <- cc; Ac[n + 1, 1:n] <- h
Lc <- solve(diag(n + 1) - Ac)
out2 <- colSums(Lc[1:n, 1:n])
cat("Type II:", out2, "| ratio:", out2 / out1, "\\n")
''',
    "linkages": '''Z <- matrix(c(220, 40, 55, 180, 310, 95, 180, 140,
              480, 520, 210, 250, 30, 25, 45, 110), nrow = 4)
f <- c(650, 420, 1310, 445); x <- rowSums(Z) + f; I <- diag(4)
A <- Z / rep(x, each = 4)                 # technical
B <- Z / x                                # allocation (divides by rows)
L <- solve(I - A); G <- solve(I - B)
cat("G identity:", max(abs(G - (L * rep(x, each = 4)) / x)), "\\n")
bl <- colSums(L); bl <- bl / mean(bl)
fl <- rowSums(G); fl <- fl / mean(fl)     # from G, not L
flw <- rowSums(L); flw <- flw / mean(flw)
print(data.frame(backward = bl, forward_G = fl, forward_L = flw))
''',
    "footprint": '''Z <- matrix(c(220, 40, 55, 180, 310, 95, 180, 140,
              480, 520, 210, 250, 30, 25, 45, 110), nrow = 4)
f <- c(650, 420, 1310, 445); x <- rowSums(Z) + f
A <- Z / rep(x, each = 4); L <- solve(diag(4) - A)
e <- c(0.62, 1.85, 0.44, 0.27)
direct <- e * as.vector(L %*% f)
embodied <- (e * L) * rep(f, each = 4)
cat("direct", sum(direct), " embodied", sum(embodied),
    " gap", abs(sum(direct) - sum(embodied)), "\\n")
print(data.frame(emitted = direct, embodied = colSums(embodied),
                 balance = colSums(embodied) - direct))
''',
    "sam": '''T <- matrix(c(199.6, 50.3, 71.9, 257.4, 201.3, 0, 33.9, 235.7,
              220.8, 88.0, 183.4, 112.6, 140.1, 0, 21.6, 63.4,
              321.5, 455.5, 193.8, 190.0, 238.6, 0, 49.5, 206.2,
              0, 0, 0, 0, 0, 560.0, 0, 0,
              0, 0, 0, 0, 0, 481.4, 98.6, 0,
              120.5, 125.0, 740.6, 0, 0, 0, 77.7, 106.2,
              19.8, 12.8, 85.5, 0, 0, 88.3, 0, 91.0,
              167.8, 98.4, 379.7, 0, 0, 40.3, 16.3, 0), nrow = 8)
cat("imbalance:", max(abs(rowSums(T) - colSums(T))), "\\n")
endo <- 1:7; y <- colSums(T)
S <- (T / rep(y, each = 8))[endo, endo]; n <- length(endo)
M <- solve(diag(n) - S)
blocks <- list(1:3, 4:5, 6:7)
Sd <- matrix(0, n, n)
for (b in blocks) Sd[b, b] <- S[b, b]
M1 <- solve(diag(n) - Sd); As <- M1 %*% (S - Sd)
M2 <- diag(n) + As + As %*% As
M3 <- solve(diag(n) - As %*% As %*% As)
cat("multiplicative:", max(abs(M3 %*% M2 %*% M1 - M)), "\\n")
''',
    "paths": '''A <- matrix(c(0.15, 0.20, 0.10, 0.25, 0.05, 0.18, 0.05, 0.30, 0.08), nrow = 3)
n <- 3; I <- diag(n); L <- solve(I - A); dfull <- det(I - A)

paths <- function(j, i) {
  out <- list()
  walk <- function(cur, chain, prod) {
    if (cur == i && length(chain) > 1) {
      off <- setdiff(1:n, chain)
      sub <- if (length(off)) det(I[off, off, drop = FALSE] - A[off, off, drop = FALSE]) else 1
      out[[length(out) + 1]] <<- prod * sub / dfull
      return(invisible())
    }
    for (q in 1:n) if (!(q %in% chain) && A[q, cur] != 0)
      walk(q, c(chain, q), prod * A[q, cur])
  }
  walk(j, j, 1)
  if (i == j) {
    off <- setdiff(1:n, j)
    out[[length(out) + 1]] <- det(I[off, off] - A[off, off]) / dfull
  }
  unlist(out)
}
for (j in 1:n) for (i in 1:n) {
  p <- paths(j, i)
  cat(j, "->", i, ":", length(p), "paths, sum", sum(p), "L", L[i, j],
      "gap", abs(sum(p) - L[i, j]), "\\n")
}
''',
    "balance": '''T <- matrix(c(180, 35, 45, 210, 165, 0, 30, 185,
              260, 80, 150, 120, 150, 0, 25, 65,
              430, 470, 180, 230, 290, 0, 65, 240,
              0, 0, 0, 0, 0, 560, 0, 0,
              0, 0, 0, 0, 0, 480, 75, 0,
              150, 120, 640, 0, 0, 0, 95, 115,
              20, 10, 60, 0, 0, 115, 0, 80,
              210, 95, 330, 0, 0, 65, 20, 0), nrow = 8)
r <- rowSums(T); c0 <- colSums(T)
cat("before:", max(abs(r - c0)), "\\n")
tg <- 0.5 * (r + c0)                      # midpoint targets, consistent by construction
X <- T
for (it in 1:5000) {
  rs <- rowSums(X); X <- X * ifelse(rs > 1e-12, tg / rs, 1)
  cs <- colSums(X); X <- sweep(X, 2, ifelse(cs > 1e-12, tg / cs, 1), "*")
  if (max(abs(rowSums(X) - tg), abs(colSums(X) - tg)) < 1e-12) break
}
cat("iterations", it, " after:", max(abs(rowSums(X) - colSums(X))),
    " zeros kept:", all((T == 0) == (X == 0)), "\\n")
''',
    "decompose": '''inv <- function(Z, f) {
  x <- rowSums(Z) + f
  A <- Z / rep(x, each = nrow(Z))
  list(L = solve(diag(nrow(Z)) - A), x = x)
}
Z0 <- matrix(c(220, 40, 310, 95), nrow = 2);  f0 <- c(650, 420)
Z1 <- matrix(c(240, 55, 290, 120), nrow = 2); f1 <- c(720, 500)
p0 <- inv(Z0, f0); p1 <- inv(Z1, f1)
dL <- p1$L - p0$L; df <- f1 - f0; dx <- p1$x - p0$x
aT <- dL %*% f0; aD <- p1$L %*% df
bT <- dL %*% f1; bD <- p0$L %*% df
cat("polar A:", max(abs(aT + aD - dx)), " polar B:", max(abs(bT + bD - dx)), "\\n")
cat("technology", sum(0.5 * (aT + bT)), " demand", sum(0.5 * (aD + bD)), "\\n")
cat("spread between the forms:", max(abs(aT - bT)), "\\n")
''',
}

_STATA = {
    "leontief": '''* Stata is not built for matrix-heavy input-output work; Mata is the right tool inside it.
mata:
    Z = (150, 500 \\ 200, 100)
    f = (350 \\ 1700)
    x = rowsum(Z) + f
    A = Z :/ x'                         // normalise by COLUMNS
    I = I(rows(Z))
    rho = max(abs(Re(eigenvalues(A))))
    rho                                  // must be below one
    L = luinv(I - A)
    S = I; term = I
    for (k = 1; k <= 200; k++) { term = term * A; S = S + term }
    max(abs(L - S))                      // solve vs power series
    max(abs(L * f - x))                  // reproduces own output
end
''',
    "multipliers": '''mata:
    Z = (150, 500 \\ 200, 100); f = (350 \\ 1700)
    x = rowsum(Z) + f; A = Z :/ x'; n = rows(A)
    L = luinv(I(n) - A)
    out1 = colsum(L)
    out1

    h = (0.30, 0.25); c = (0.55 \\ 0.40)
    Ac = J(n + 1, n + 1, 0)
    Ac[1..n, 1..n] = A; Ac[1..n, n + 1] = c; Ac[n + 1, 1..n] = h
    Lc = luinv(I(n + 1) - Ac)
    out2 = colsum(Lc[1..n, 1..n])
    out2 \\ (out2 :/ out1)
end
''',
    "linkages": '''mata:
    Z = (220, 310, 480, 30 \\ 40, 95, 520, 25 \\ 55, 180, 210, 45 \\ 180, 140, 250, 110)
    f = (650 \\ 420 \\ 1310 \\ 445)
    x = rowsum(Z) + f; I = I(4)
    A = Z :/ x'                          // technical
    B = Z :/ x                           // allocation
    L = luinv(I - A); G = luinv(I - B)
    max(abs(G - (L :* x') :/ x))         // the identity between the two inverses
    bl = colsum(L)'; bl = bl :/ mean(bl)
    fl = rowsum(G);  fl = fl :/ mean(fl)
    flw = rowsum(L); flw = flw :/ mean(flw)
    bl, fl, flw
end
''',
    "footprint": '''mata:
    Z = (220, 310, 480, 30 \\ 40, 95, 520, 25 \\ 55, 180, 210, 45 \\ 180, 140, 250, 110)
    f = (650 \\ 420 \\ 1310 \\ 445)
    x = rowsum(Z) + f
    A = Z :/ x'; L = luinv(I(4) - A)
    e = (0.62 \\ 1.85 \\ 0.44 \\ 0.27)
    direct = e :* (L * f)
    embodied = (e :* L) :* f'
    sum(direct), sum(embodied), abs(sum(direct) - sum(embodied))
    direct, colsum(embodied)'
end
''',
    "sam": '''mata:
    T = (199.6, 220.8, 321.5, 0, 0, 120.5, 19.8, 167.8 \\
         50.3, 88.0, 455.5, 0, 0, 125.0, 12.8, 98.4 \\
         71.9, 183.4, 193.8, 0, 0, 740.6, 85.5, 379.7 \\
         257.4, 112.6, 190.0, 0, 0, 0, 0, 0 \\
         201.3, 140.1, 238.6, 0, 0, 0, 0, 0 \\
         0, 0, 0, 560.0, 481.4, 0, 88.3, 40.3 \\
         33.9, 21.6, 49.5, 0, 98.6, 77.7, 0, 16.3 \\
         235.7, 63.4, 206.2, 0, 0, 106.2, 91.0, 0)
    max(abs(rowsum(T) - colsum(T)'))
    y = colsum(T); S = (T :/ y)[1..7, 1..7]; n = 7
    M = luinv(I(n) - S)
    Sd = J(n, n, 0)
    Sd[1..3, 1..3] = S[1..3, 1..3]; Sd[4..5, 4..5] = S[4..5, 4..5]
    Sd[6..7, 6..7] = S[6..7, 6..7]
    M1 = luinv(I(n) - Sd); As = M1 * (S - Sd)
    M2 = I(n) + As + As * As
    M3 = luinv(I(n) - As * As * As)
    max(abs(M3 * M2 * M1 - M))
end
''',
    "paths": '''* Recursive path enumeration is awkward in Mata; the order-by-order decomposition of the
* same quantity is the practical Stata route, and it sums to the inverse exactly as well.
mata:
    A = (0.15, 0.25, 0.05 \\ 0.20, 0.05, 0.30 \\ 0.10, 0.18, 0.08)
    n = 3; I = I(n); L = luinv(I - A)
    S = I; term = I
    for (k = 1; k <= 300; k++) { term = term * A; S = S + term }
    max(abs(L - S))                      // the series accounts for all of it
    // the k-th term is the influence travelling along chains of exactly k arcs
    term = I
    for (k = 1; k <= 4; k++) { term = term * A; printf("order %f: %f\\n", k, term[1, 2]) }
end
''',
    "balance": '''mata:
    T = (180, 260, 430, 0, 0, 150, 20, 210 \\
         35, 80, 470, 0, 0, 120, 10, 95 \\
         45, 150, 180, 0, 0, 640, 60, 330 \\
         210, 120, 230, 0, 0, 0, 0, 0 \\
         165, 150, 290, 0, 0, 0, 0, 0 \\
         0, 0, 0, 560, 480, 0, 115, 65 \\
         30, 25, 65, 0, 75, 95, 0, 20 \\
         185, 65, 240, 0, 0, 115, 80, 0)
    r = rowsum(T); c = colsum(T)'
    max(abs(r - c))
    tg = 0.5 * (r + c)
    X = T
    for (it = 1; it <= 5000; it++) {
        rs = rowsum(X); X = X :* editvalue(tg :/ rs, ., 1)
        cs = colsum(X)'; X = X :* editvalue(tg :/ cs, ., 1)'
        if (max((max(abs(rowsum(X) - tg)), max(abs(colsum(X)' - tg)))) < 1e-12) break
    }
    it, max(abs(rowsum(X) - colsum(X)'))
end
''',
    "decompose": '''mata:
    real matrix leo(real matrix Z, real colvector f) {
        real colvector x
        x = rowsum(Z) + f
        return(luinv(I(rows(Z)) - Z :/ x'))
    }
    Z0 = (220, 310 \\ 40, 95);  f0 = (650 \\ 420)
    Z1 = (240, 290 \\ 55, 120); f1 = (720 \\ 500)
    L0 = leo(Z0, f0); L1 = leo(Z1, f1)
    x0 = rowsum(Z0) + f0; x1 = rowsum(Z1) + f1
    dL = L1 - L0; df = f1 - f0; dx = x1 - x0
    aT = dL * f0; aD = L1 * df
    bT = dL * f1; bD = L0 * df
    max(abs(aT + aD - dx)), max(abs(bT + bD - dx))
    sum(0.5 * (aT + bT)), sum(0.5 * (aD + bD))
    max(abs(aT - bT))                    // the spread: the precision of the method
end
''',
}


def code(topic: str = "leontief") -> dict:
    """Python, R and Stata for the model on screen, keyed by language as the UI expects."""
    key = str(topic)
    out = {}
    for label, bank, mark in (("Python", _PY, "#"), ("R", _R, "#"), ("Stata", _STATA, "*")):
        if key in bank:
            out[label] = bank[key]
            continue
        nearest = next((k for k in ("leontief", "multipliers", "linkages", "sam") if k in bank),
                       None)
        out[label] = (f"{mark} No {label} example is written for '{topic}'; the nearest one "
                      f"follows.\n" + bank[nearest]) if nearest else ""
    return out
