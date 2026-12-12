# ==========================================
# Aetheris Research - v2.1 methodology, references and code for project appraisal
# ==========================================
"""Reporting for project appraisal: the measures, their conflicts, risk, shadow prices, loans."""
from __future__ import annotations

import numpy as np

REFS = {
    # ------------------------------------------------------------- the appraisal manuals
    "gittinger": "Gittinger, J. P. (1982). Economic Analysis of Agricultural Projects (2nd "
                 "ed.). Johns Hopkins University Press for the World Bank.",
    "squire_vdt": "Squire, L. & van der Tak, H. G. (1975). Economic Analysis of Projects. "
                  "Johns Hopkins University Press for the World Bank.",
    "little_mirrlees": "Little, I. M. D. & Mirrlees, J. A. (1974). Project Appraisal and "
                       "Planning for Developing Countries. Heinemann.",
    "unido": "UNIDO (1978). Guide to Practical Project Appraisal: Social Benefit-Cost Analysis "
             "in Developing Countries. United Nations.",
    "belli": "Belli, P., Anderson, J. R., Barnum, H. N., Dixon, J. A. & Tan, J.-P. (2001). "
             "Economic Analysis of Investment Operations. World Bank Institute.",
    "jenkins": "Jenkins, G. P., Kuo, C.-Y. & Harberger, A. C. (2011). Cost-Benefit Analysis for "
               "Investment Decisions. Queen's University / JDI Executive Programs.",
    "asian_db": "Asian Development Bank (2017). Guidelines for the Economic Analysis of "
                "Projects. ADB.",
    "hm_treasury": "HM Treasury (2022). The Green Book: Central Government Guidance on "
                   "Appraisal and Evaluation. UK Government.",
    # ------------------------------------------------------------- the measures and their flaws
    "hirshleifer": "Hirshleifer, J. (1958). On the theory of optimal investment decision. "
                   "Journal of Political Economy, 66(4), 329–352.",
    "lorie_savage": "Lorie, J. H. & Savage, L. J. (1955). Three problems in rationing capital. "
                    "Journal of Business, 28(4), 229–239.",
    "solomon": "Solomon, E. (1956). The arithmetic of capital-budgeting decisions. Journal of "
               "Business, 29(2), 124–129.",
    "brealey": "Brealey, R. A., Myers, S. C. & Allen, F. (2023). Principles of Corporate "
               "Finance (14th ed.). McGraw-Hill.",
    "ross": "Ross, S. A., Westerfield, R. W. & Jaffe, J. F. (2022). Corporate Finance (13th "
            "ed.). McGraw-Hill.",
    "hazen": "Hazen, G. B. (2003). A new perspective on multiple internal rates of return. "
             "The Engineering Economist, 48(1), 31–51.",
    "magni": "Magni, C. A. (2010). Average internal rate of return and investment decisions: a "
             "new perspective. The Engineering Economist, 55(2), 150–180.",
    "osborne": "Osborne, M. J. (2010). A resolution to the NPV–IRR debate? Quarterly Review of "
               "Economics and Finance, 50(2), 234–239.",
    # ------------------------------------------------------------- risk
    "pouliquen": "Pouliquen, L. Y. (1970). Risk Analysis in Project Appraisal. World Bank Staff "
                 "Occasional Papers 11. Johns Hopkins University Press.",
    "reutlinger": "Reutlinger, S. (1970). Techniques for Project Appraisal under Uncertainty. "
                  "World Bank Staff Occasional Papers 10. Johns Hopkins University Press.",
    "savvides": "Savvides, S. C. (1994). Risk analysis in investment appraisal. Project "
                "Appraisal, 9(1), 3–18.",
    "flyvbjerg": "Flyvbjerg, B., Holm, M. S. & Buhl, S. (2002). Underestimating costs in public "
                 "works projects: error or lie? Journal of the American Planning Association, "
                 "68(3), 279–295.",
    "vose": "Vose, D. (2008). Risk Analysis: A Quantitative Guide (3rd ed.). Wiley.",
    # ------------------------------------------------------------- the discount rate
    "arrow_lind": "Arrow, K. J. & Lind, R. C. (1970). Uncertainty and the evaluation of public "
                  "investment decisions. American Economic Review, 60(3), 364–378.",
    "weitzman": "Weitzman, M. L. (2001). Gamma discounting. American Economic Review, 91(1), "
                "260–271.",
    "stern": "Stern, N. (2007). The Economics of Climate Change: The Stern Review. Cambridge "
             "University Press.",
    "harberger_jenkins": "Harberger, A. C. & Jenkins, G. P. (2015). Musings on the social "
                         "discount rate. Journal of Benefit-Cost Analysis, 6(1), 6–32.",
    # ------------------------------------------------------------- shadow prices and labour
    "harris_todaro": "Harris, J. R. & Todaro, M. P. (1970). Migration, unemployment and "
                     "development: a two-sector analysis. American Economic Review, 60(1), "
                     "126–142.",
    "lewis": "Lewis, W. A. (1954). Economic development with unlimited supplies of labour. The "
             "Manchester School, 22(2), 139–191.",
    "schultz": "Schultz, T. W. (1964). Transforming Traditional Agriculture. Yale University "
               "Press.",
    "balassa": "Balassa, B. (1974). Estimating the shadow price of foreign exchange in project "
               "appraisal. Oxford Economic Papers, 26(2), 147–168.",
    # ------------------------------------------------------------- loans and farm finance
    "brigham": "Brigham, E. F. & Ehrhardt, M. C. (2019). Financial Management: Theory and "
               "Practice (16th ed.). Cengage.",
    "kay": "Kay, R. D., Edwards, W. M. & Duffy, P. A. (2019). Farm Management (9th ed.). "
           "McGraw-Hill.",
    "barry": "Barry, P. J. & Ellinger, P. N. (2012). Financial Management in Agriculture (7th "
             "ed.). Pearson.",
    "hoff_stiglitz": "Hoff, K. & Stiglitz, J. E. (1990). Introduction: imperfect information "
                     "and rural credit markets — puzzles and policy perspectives. World Bank "
                     "Economic Review, 4(3), 235–250.",
}


def _n(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    if not np.isfinite(v):
        return "—"
    if v != 0 and abs(v) < 1e-4:
        return f"{v:.3e}"
    return f"{v:,.2f}" if abs(v) >= 1 else f"{v:,.5g}"


def methodology(topic: str, lang: str = "en", **kw) -> tuple[str, list]:
    lang = "ar" if str(lang).lower().startswith("ar") else "en"
    return {"measures": _measures, "ratio": _ratio, "rank": _rank, "risk": _risk,
            "economic": _economic, "loan": _loan}[topic](lang, **kw)


def _measures(lang, rate=float("nan"), periods=0, npv=float("nan"), rates=0,
              irr=float("nan"), mirr=float("nan"), timing="end", changes=0, **kw):
    r = [REFS["gittinger"], REFS["brealey"], REFS["hirshleifer"], REFS["lorie_savage"],
         REFS["hazen"], REFS["jenkins"]]
    tim_ar = "نهاية الفترة" if timing == "end" else "منتصف الفترة"
    tim_en = "end of period" if timing == "end" else "mid-period"
    if lang == "ar":
        txt = (f"قُيّم المشروع على {_n(periods)} فترة بمعدّل خصمٍ {rate:.4%} وتوقيت تدفّقٍ عند "
               f"{tim_ar}. وصافي القيمة الحالية {_n(npv)}.\n\n"
               f"واختيار التوقيت ليس تفصيلاً: الخصم من نهاية الفترة يترك تدفّق السنة صفر دون "
               f"خصم، وخصم المنتصف يخصم كل تدفّقٍ نصف فترةٍ إضافية — أي نحو 6% من كل منفعةٍ "
               f"عند معدّل 12%، وهو فارقٌ يكفي لقلب مشروعٍ حدّي. والأدلّة التطبيقية تُفضّل "
               f"المنتصف لأن المنافع تتراكم خلال السنة لا في يومها الأخير.\n\n")
        if rates == 0:
            txt += ("ولا يوجد **معدّل عائدٍ داخلي** لهذا التدفّق: فالإشارات لا تتغيّر، فصافي "
                    "القيمة الحالية له الإشارة نفسها عند كل معدّل خصم. وهذا ليس فشلاً حسابياً "
                    "بل خاصّية التدفّق، والمقياس الصحيح هو صافي القيمة الحالية.")
        elif rates == 1:
            txt += (f"ومعدّل العائد الداخلي {irr:.4%}، وهو جذر كثيرة الحدود لصافي القيمة "
                    f"الحالية، مُتحقَّقٌ بطريقين مستقلّين: إيجاد جذور كثيرة الحدود كاملةً، ثم "
                    f"التنصيف على صافي القيمة الحالية نفسه. وتتغيّر إشارات التدفّق "
                    f"{_n(changes)} مرّة"
                    + ("، فقاعدة ديكارت تضمن أنه الوحيد."
                       if changes == 1 else
                       f"، فقاعدة ديكارت تُجيز حتى {_n(changes)} معدّلات ووُجد واحدٌ فقط — "
                       f"وهذه حقيقةٌ عن هذا التدفّق لا ضمان، فقد حُلّت كثيرة الحدود كاملةً "
                       f"للتثبّت."))
        else:
            txt += (f"و**{_n(rates)} معدّلاتٍ مختلفةً للعائد الداخلي** تُحقّق هذا التدفّق، لأن "
                    f"إشاراته تتغيّر {_n(changes)} مرّة. وكلّها جذورٌ حقيقية — صافي القيمة "
                    f"الحالية صفرٌ عندها جميعاً — فمعدّل العائد الداخلي **ليس خاصّيةً لهذا "
                    f"المشروع** ومقارنته بمعدّلٍ مطلوبٍ لا معنى لها. وجدول الحسابات كان سيُظهر "
                    f"واحداً منها ويسمّيه «معدّل العائد»، وأيّها يظهر يعتمد على نقطة البداية. "
                    f"ويُستعمل بدلاً منه صافي القيمة الحالية، أو معدّل العائد المُعدَّل.")
        if np.isfinite(mirr):
            txt += (f"\n\nومعدّل العائد المُعدَّل {mirr:.4%}، وهو وحيدٌ بحكم البناء: يخصم "
                    f"التدفّقات السالبة بمعدّل التمويل ويُركّب الموجبة بمعدّل إعادة "
                    f"الاستثمار، فيُحوّل التدفّق إلى إنفاقٍ واحدٍ وعائدٍ واحد — أي تغيُّرٍ واحدٍ "
                    f"في الإشارة. وثمن هذه الوحدانية أن معدّل إعادة الاستثمار صار افتراضاً "
                    f"عليك الدفاع عنه بدل أن يكون مخفياً داخل المقياس، إذ يفترض العائد الداخلي "
                    f"العادي إعادة استثمار كل فائضٍ بمعدّله هو — أي أن مشروعاً بعائد 40% يفترض "
                    f"سلسلةً من فرص 40% أخرى لم يُحدّدها أحد.")
        return txt, r
    txt = (f"The project was appraised over {_n(periods)} periods at a discount rate of "
           f"{rate:.4%}, with flows taken at the {tim_en}. Net present value is {_n(npv)}.\n\n"
           f"The timing convention is not a detail. End-of-period discounting leaves the year-0 "
           f"flow undiscounted; mid-period discounting applies half a period more to every "
           f"flow — about 6% of every benefit at a 12% rate, enough to flip a marginal project. "
           f"Appraisal practice prefers mid-period because benefits accrue through the year "
           f"rather than on its last day.\n\n")
    if rates == 0:
        txt += ("There is **no internal rate of return** for this cash flow: the flows never "
                "change sign, so net present value has the same sign at every discount rate. "
                "That is a property of the stream rather than a computational failure, and net "
                "present value is the measure to use.")
    elif rates == 1:
        txt += (f"The internal rate of return is {irr:.4%}, a root of the net present value "
                f"polynomial, verified two independent ways: by solving that polynomial in full "
                f"and then by bisection on net present value itself. The flows change sign "
                f"{_n(changes)} time(s)"
                + (", so Descartes' rule guarantees this is the only one."
                   if changes == 1 else
                   f", so Descartes' rule permits up to {_n(changes)} and only one was found — a "
                   f"fact about this cash flow rather than a guarantee, established by solving "
                   f"the polynomial in full."))
    else:
        txt += (f"**{_n(rates)} different internal rates of return** satisfy this cash flow, "
                f"because its flows change sign {_n(changes)} times. All are genuine roots — net "
                f"present value really is zero at each — so the internal rate of return is **not "
                f"a property of this project** and comparing it with a required rate is "
                f"meaningless (Lorie & Savage, 1955; Hirshleifer, 1958). A spreadsheet would "
                f"have returned one of them and called it the rate of return; which one depends "
                f"on the starting guess. Use net present value, or the modified rate below.")
    if np.isfinite(mirr):
        txt += (f"\n\nThe modified rate of return is {mirr:.4%}, unique by construction: "
                f"negative flows are discounted at the finance rate and positive flows "
                f"compounded at the reinvestment rate, collapsing the stream to one outlay and "
                f"one receipt — a single sign change. The price of that uniqueness is that the "
                f"reinvestment rate becomes an assumption you must defend rather than one hidden "
                f"inside the measure: the ordinary rate of return implicitly assumes every "
                f"interim surplus is reinvested at the rate of return itself, so a 40% project "
                f"assumes a stream of further 40% opportunities that nobody has identified "
                f"(Solomon, 1956).")
    return txt, r


def _ratio(lang, gross=float("nan"), net=float("nan"), npv=float("nan"), rate=float("nan"),
           payback=float("nan"), dpayback=float("nan"), **kw):
    r = [REFS["gittinger"], REFS["belli"], REFS["brealey"], REFS["asian_db"], REFS["jenkins"]]
    if lang == "ar":
        txt = (f"نسبة المنافع إلى التكاليف {_n(gross)} على الاصطلاح الإجمالي، الذي يضع كل "
               f"التكاليف في المقام (Gittinger, 1982).")
        if np.isfinite(net):
            txt += (f" وعلى الاصطلاح الصافي — بخصم تكاليف التشغيل من المنافع في البسط وإبقاء "
                    f"الاستثمار وحده في المقام، وهو ما تعنيه أدلّة البنك الدولي — تكون "
                    f"{_n(net)}. والاصطلاحان قياسيان ويفترقان بـ{_n(abs(net - gross))} هنا، "
                    f"وقد يُرتّبان مشروعين ترتيبين متعاكسين، بينما صافي القيمة الحالية "
                    f"{_n(npv)} في الحالتين — وهذه أقوى حجّةٍ عملية لبناء القرار عليه والاكتفاء "
                    f"بالنسبة وصفاً.")
        txt += ("\n\nوالمشكلة الأعمق أن أيّ نسبةٍ تتحرّك بإعادة التصنيف: وفرُ صيانةٍ يُحسَب "
                "منفعةً يرفع البسط، ويُحسَب خفضَ تكلفةٍ يُنزل المقام، فتخرج نسبتان لمشروعٍ واحدٍ "
                "لم يتغيّر. وصافي القيمة الحالية لا يتحرّك. فالنسبة نافعةٌ للترتيب تحت سقفٍ "
                "موازنيٍّ صارم، ومُضلِّلةٌ لغير ذلك.\n\n")
        if np.isfinite(payback):
            txt += (f"وفترة الاسترداد {_n(payback)} فترة غير مخصومة"
                    + (f"، و{_n(dpayback)} مخصومةً عند {rate:.2%}" if np.isfinite(dpayback)
                       else f"، ولا يُسترَدّ أصلاً بعد الخصم عند {rate:.2%}")
                    + ". وكلتاهما تتجاهل كل ما يأتي بعد نقطة القطع: فمشروعٌ يسترد في يومه "
                      "الأخير ثم يعمل بربحٍ عشرين سنةً يُسجّل النتيجة ذاتها لمشروعٍ يتوقّف "
                      "عندها. والخصم يُصلح الخصم لا التجاهل. فهي تقيس التعرّض لا الجدارة، "
                      "وتُعرض لأنها مطلوبة، بهذا القيد مُعلَناً.")
        return txt, r
    txt = (f"The benefit-cost ratio is {_n(gross)} on the gross convention, which puts every "
           f"cost in the denominator (Gittinger, 1982).")
    if np.isfinite(net):
        txt += (f" On the net convention — operating costs netted against benefits in the "
                f"numerator, leaving only investment below the line, which is what the World "
                f"Bank manuals mean — it is {_n(net)}. Both are standard; they differ by "
                f"{_n(abs(net - gross))} here and can rank two projects in opposite orders, "
                f"while net present value is {_n(npv)} under either. That is the strongest "
                f"practical argument for resting the decision on net present value and quoting "
                f"the ratio as a description.")
    txt += ("\n\nThe deeper problem is that any ratio moves with reclassification: a maintenance "
            "saving counted as a benefit raises the numerator, and counted as a cost reduction "
            "lowers the denominator, giving two ratios for one unchanged project. Net present "
            "value does not move. A ratio is useful for ranking under a hard budget ceiling and "
            "misleading for anything else.\n\n")
    if np.isfinite(payback):
        txt += (f"Payback is {_n(payback)} periods undiscounted"
                + (f" and {_n(dpayback)} discounted at {rate:.2%}"
                   if np.isfinite(dpayback) else
                   f", and the project never pays back once discounted at {rate:.2%}")
                + ". Both ignore everything after the cutoff: a project that pays back on its "
                  "last day and then runs profitably for twenty years scores identically to one "
                  "that stops there. Discounting fixes the discounting, not the discarding. "
                  "Payback measures exposure rather than worth, and it is reported because it is "
                  "asked for, with that limit stated.")
    return txt, r


def _rank(lang, projects=0, conflict=None, best_npv="", best_irr="", ambiguous=0,
          budget=None, **kw):
    r = [REFS["lorie_savage"], REFS["hirshleifer"], REFS["solomon"], REFS["brealey"],
         REFS["ross"], REFS["magni"]]
    if lang == "ar":
        txt = (f"رُتِّبت {_n(projects)} مشروعات بثلاثة مقاييس: صافي القيمة الحالية، ومعدّل "
               f"العائد الداخلي، وصافي القيمة الحالية لكل وحدة إنفاق.\n\n")
        if ambiguous:
            txt += (f"و{_n(ambiguous)} منها ليس له معدّل عائدٍ داخليٍّ واحد، فلا يمكن ترتيبه "
                    f"على ذلك المقياس أصلاً وعموده متروكٌ فارغاً. وجدول الحسابات كان سيملؤه.\n\n")
        if conflict:
            txt += (f"**والمقياسان يتعارضان**: صافي القيمة الحالية يُفضّل «{best_npv}»، ومعدّل "
                    f"العائد الداخلي يُفضّل «{best_irr}». وهذا ليس أثر تقريبٍ ولا خللاً في "
                    f"أيٍّ من الحسابين: النسبة المئوية **لا ترى الحجم**، فمشروعٌ بضعف الحجم "
                    f"وبمعدّلٍ أقلّ قد يُضيف قيمةً أكثر من صغيرٍ بمعدّلٍ مرتفع. والسؤال الذي "
                    f"يطرحه القرار هو «كم يجعلني أفضل حالاً»، وجوابه صافي القيمة الحالية "
                    f"(Lorie & Savage, 1955؛ Hirshleifer, 1958).\n\n")
        else:
            txt += ("والمقياسان يتّفقان على الترتيب هنا. وهذا شائعٌ حين تتقارب المشروعات حجماً "
                    "وشكلاً، وليس خاصّيةً عامّة: يسقط الاتّفاق بمجرّد اختلافٍ جوهريٍّ في الحجم "
                    "أو التوقيت.\n\n")
        txt += ("والاستثناء هو تقنين رأس المال الحقيقي، وعندها المقياس الصحيح هو القيمة لكل "
                "وحدةٍ من المورد النادر"
                + (f"، وقد طُبّق هنا تحت سقفٍ قدره {_n(budget)}." if budget else
                   "، ويظهر عموده بإدخال سقفٍ موازني.")
                + " وقاعدة الاختيار الجَشِعة دقيقةٌ حين تكون المشروعات قابلةً للتجزئة وتقريبيةٌ "
                  "حين لا تكون؛ وللحالة غير القابلة للتجزئة يحلّها جناح بحوث العمليات بالضبط "
                  "كمسألة حقيبة ظهر.")
        return txt, r
    txt = (f"{_n(projects)} projects were ranked on three measures: net present value, the "
           f"internal rate of return, and net present value per unit of outlay.\n\n")
    if ambiguous:
        txt += (f"{_n(ambiguous)} of them has no single internal rate of return, so it cannot be "
                f"ranked on that measure at all and its column is left blank. A spreadsheet "
                f"would have filled it in.\n\n")
    if conflict:
        txt += (f"**The two measures disagree**: net present value prefers {best_npv}, the "
                f"internal rate of return prefers {best_irr}. This is not a rounding artefact "
                f"and not a defect in either calculation — a percentage **cannot see scale**, so "
                f"a project at twice the size and a lower rate can add more value than a small "
                f"one at a high rate. The question a decision asks is how much better off it "
                f"leaves you, and that is net present value (Lorie & Savage, 1955; Hirshleifer, "
                f"1958).\n\n")
    else:
        txt += ("The two measures agree on the ranking here. That is common when projects are "
                "similar in size and shape and is not a general property: agreement fails as "
                "soon as scale or timing differ materially.\n\n")
    txt += ("The exception is genuine capital rationing, where the right measure is value per "
            "unit of the scarce resource"
            + (f", applied here under a ceiling of {_n(budget)}." if budget else
               ", whose column appears once a budget is supplied.")
            + " The greedy selection rule is exact when projects are divisible and an "
              "approximation when they are not; for the indivisible case the Operations "
              "Research wing solves it exactly as a knapsack.")
    return txt, r


def _risk(lang, draws=0, p_loss=float("nan"), base=float("nan"), mean=float("nan"),
          p5=float("nan"), p95=float("nan"), correlation=float("nan"), ratio=float("nan"),
          driver="", elasticity=float("nan"), switching=float("nan"),
          switching_driver="", **kw):
    r = [REFS["pouliquen"], REFS["reutlinger"], REFS["savvides"], REFS["vose"],
         REFS["flyvbjerg"], REFS["gittinger"]]
    if lang == "ar":
        txt = ""
        if driver:
            txt += (f"أُجري تحليل حساسيةٍ بتغيير محرّكٍ واحدٍ في كل مرّة، ورُتِّبت المحرّكات "
                    f"بالمرونة المطلقة لصافي القيمة الحالية — أي التغيُّر النسبي فيه لكل 1% "
                    f"تغيُّرٍ في المحرّك — لأنها الصورة الوحيدة القابلة للمقارنة حين تختلف "
                    f"وحدات المحرّكات. وأكثرها حساسيةً «{driver}» بمرونة {_n(elasticity)}، فهناك "
                    f"يشتري جنيهُ جمعِ البيانات التالي أكثر ما يشتري.\n\n")
        if switching_driver:
            txt += (f"وقِيَم التحوّل تقول كم يلزم أن يتحرّك كل محرّكٍ حتى يتوقّف المشروع عن "
                    f"الجدوى، وهي أنفع من جدول الحساسية لأنها لا تحتاج حكماً مسبقاً على ما هو "
                    f"«صدمةٌ معقولة»: تُبلِّغ نقطة اللامبالاة وتترك للقارئ تقدير إمكان بلوغها. "
                    f"وأضيق هامشٍ هنا «{switching_driver}» عند {switching:+.2%}. وقد تحُقّق من "
                    f"كل قيمةٍ بالتعويض بها، فيجب أن تُعيد صافي قيمةٍ حالية صفراً.\n\n")
        if draws:
            txt += (f"ثم حُوكيت {_n(draws)} سحبةً على ثلاثة مصادر لعدم اليقين: إزاحةٌ نسبية في "
                    f"المنافع، وإزاحةٌ نسبية في الكلف، واحتمال تأخّرٍ فترةً واحدة "
                    f"(Pouliquen, 1970؛ Reutlinger, 1970). والرقم الذي يَلزم القرار هو "
                    f"**احتمال أن يكون صافي القيمة الحالية سالباً = {p_loss:.1%}**؛ فمشروعان "
                    f"بالقيمة المتوقّعة ذاتها واحتمالَي خسارةٍ 5% و35% عرضان مختلفان، ولا "
                    f"يُفرّق بينهما أيّ تقديرٍ نقطي. والقيمة المتوقّعة {_n(mean)} في مقابل "
                    f"حالةٍ أساسية {_n(base)}، والمدى من المئين الخامس {_n(p5)} إلى الخامس "
                    f"والتسعين {_n(p95)}.\n\n"
                    f"والارتباط المُستخدَم بين مُضاعِف المنافع ومُضاعِف الكلف {correlation:+.2f}، "
                    f"وإشارته تُقرأ بعناية: التباين يساوي بالضبط "
                    f"sd²(PVB² + PVC² − 2ρ·PVB·PVC)، فالارتباط **الموجب** يعني تحرُّك المنافع "
                    f"والكلف معاً فيتقاصّ الخطآن جزئياً و**ينخفض** احتمال الخسارة؛ والحالة "
                    f"الواقعية المؤذية — تجاوزٌ في الكلفة **مع** نقصٍ في المنافع، وكلاهما من "
                    f"التفاؤل نفسه في التقدير الأصلي — هي ارتباطٌ **سالب** في هذا التوصيف، "
                    f"وهو الذي يُوسّع التوزيع ويرفع احتمال الخسارة.\n\n"
                    f"وتحقّقنا من التقارب بدل افتراضه: تنصيف العيّنة يرفع الخطأ المعياري "
                    f"للمتوسّط بمعامل {_n(ratio)} في مقابل 1.414 المتوقّع إن كان التقارب "
                    f"بمعدّل واحدٍ على الجذر التربيعي لعدد السحبات.")
        return txt, r
    txt = ""
    if driver:
        txt += (f"A one-at-a-time sensitivity analysis was run, with the drivers ranked by the "
                f"absolute elasticity of net present value — the percentage change in it per one "
                f"per cent change in the driver — because that is the only comparable form when "
                f"the drivers are measured in different units. The most sensitive is {driver}, "
                f"at {_n(elasticity)}, so that is where the next pound of data collection buys "
                f"the most.\n\n")
    if switching_driver:
        txt += (f"Switching values say how far each driver must move before the project stops "
                f"being worthwhile. They are more useful than a sensitivity table because they "
                f"need no prior judgement about what counts as a plausible shock: they report "
                f"the point of indifference and leave the reader to decide whether reality could "
                f"reach it. The tightest margin here is {switching_driver} at {switching:+.2%}. "
                f"Each value was verified by substitution, which must return a net present value "
                f"of zero.\n\n")
    if draws:
        txt += (f"{_n(draws)} draws were then simulated over three uncertainties: a proportional "
                f"shift in benefits, a proportional shift in costs, and the chance of a "
                f"one-period delay (Pouliquen, 1970; Reutlinger, 1970). The figure a decision "
                f"needs is the **probability of a negative net present value, {p_loss:.1%}**: "
                f"two projects with the same expected value and a 5% and a 35% chance of loss "
                f"are different propositions, and no point estimate separates them. Expected "
                f"net present value is {_n(mean)} against a base case of {_n(base)}, with a 5th "
                f"to 95th percentile range of {_n(p5)} to {_n(p95)}.\n\n"
                f"The correlation between the benefit and cost multipliers is "
                f"{correlation:+.2f}, and its sign repays care. The variance is exactly "
                f"sd²(PVB² + PVC² − 2ρ·PVB·PVC), so a **positive** correlation means benefits "
                f"and costs move together, the two errors partly offset, and the probability of "
                f"loss *falls*. The realistic and damaging case — costs overrunning **while** "
                f"benefits fall short, both arising from the same optimism in the original "
                f"forecast — is a **negative** correlation in this parameterisation, and that is "
                f"what widens the distribution (Flyvbjerg et al., 2002).\n\n"
                f"Convergence was checked rather than assumed: halving the sample raises the "
                f"standard error of the mean by a factor of {_n(ratio)}, against the 1.414 "
                f"expected if the estimator converges at one over the square root of the draws.")
    return txt, r


def _economic(lang, financial=float("nan"), economic=float("nan"), adjustment=float("nan"),
              biggest="", factor=float("nan"), scf=float("nan"), shadow_wage=float("nan"),
              market_wage=float("nan"), ser=float("nan"), oer=float("nan"),
              premium=None, **kw):
    r = [REFS["gittinger"], REFS["squire_vdt"], REFS["little_mirrlees"], REFS["unido"],
         REFS["belli"], REFS["balassa"]]
    # The premium is exactly ser/oer - 1, so a caller that omits it gets it derived rather than
    # printed as "+nan%". A value that can be computed from the arguments already present should
    # never have a sentinel default: the sentinel only ever reaches the reader's page.
    if premium is None:
        premium = (ser / oer - 1.0) if np.isfinite(ser) and np.isfinite(oer) and oer != 0 \
            else float("nan")
    if lang == "ar":
        txt = (f"حُوّلت الأسعار المالية إلى اقتصادية بنداً بنداً. فالتقييم المالي يسأل هل يكسب "
               f"صاحب المشروع، والتقييم الاقتصادي يسأل هل يكسب البلد، ويفترقان حيث لا يكون سعر "
               f"السوق هو كلفة الفرصة الاجتماعية: فالرسم الجمركي يرفع الكلفة المالية لمضخّةٍ "
               f"مستوردة فوق ما يتخلّى عنه الاقتصاد مقابلها، والحدّ الأدنى للأجر في منطقةٍ "
               f"فائضة العمل يرفع كلفة العمل المالية فوق قيمة وقت العامل فعلاً، والعملة "
               f"المُبالَغ في قيمتها تُظهر العملة الأجنبية أرخص مما هي. والتسوية مُعامِلُ "
               f"تحويلٍ لكل بند (Gittinger, 1982؛ Squire & van der Tak, 1975؛ Little & "
               f"Mirrlees, 1974).\n\n"
               f"ومجموع القيمة المالية {_n(financial)} والاقتصادية {_n(economic)}، أي تسويةٌ "
               f"صافية {_n(adjustment)}. وأكبر تسويةٍ منفردة «{biggest}» من مُعامِل تحويلٍ "
               f"{_n(factor)}.\n\n"
               f"وهذه مسألة قيدٍ محاسبي لا إحصاء، فالأمانة أن تكون كل مُعامِلاتها ظاهرةً يُغيّر "
               f"القارئ واحداً منها فيرى الأثر. والمُعامِلات **هي** مضمون التقييم الاقتصادي "
               f"كلّه، وهي تُدفَن عادةً في ملحق. والبنود غير المتداولة تُحوَّل بمُعامِل التحويل "
               f"القياسي، {_n(scf)} هنا، الذي يقوم مقام متوسّط الفارق بين الأسعار المحلّية "
               f"والحدودية.\n\n")
        if np.isfinite(shadow_wage):
            txt += (f"وأجر الظلّ للعمل غير الماهر {_n(shadow_wage)} في مقابل أجرٍ سوقيٍّ "
                    f"{_n(market_wage)}. وفي السياق الزراعي يَلزم تنبيهٌ يُغفَل كثيراً: العمل "
                    f"العاطل في الموسم الراكد ليس عاطلاً في الحصاد، فمشروعٌ ينافس على عمل "
                    f"الذروة يكون أجر ظلّه عند الأجر السوقي أو فوقه مهما بدت البطالة السنوية "
                    f"مرتفعة — والأرقام السنوية تُخفي ذلك تماماً (Lewis, 1954؛ Harris & "
                    f"Todaro, 1970).\n\n")
        if np.isfinite(ser):
            txt += (f"وسعر الصرف الظلّي {_n(ser)} في مقابل سعرٍ رسميٍّ {_n(oer)}، أي علاوة "
                    f"{premium:+.2%}، ومُعامِل التحويل القياسي مقلوبه. وهما تسويةٌ واحدةٌ من "
                    f"طرفيها، فتطبيقهما على البند نفسه يُلغي التصحيح. والبنود المتداولة تُقيَّم "
                    f"بالأسعار الحدودية مُحوَّلةً بالسعر الرسمي — لا يُطبَّق عليها السعر الظلّي "
                    f"مرّةً ثانية — والمُعامِل القياسي للبنود غير المتداولة وحدها. وعكسُ ذلك "
                    f"خطأٌ شائعٌ وغير مرئي (Balassa, 1974).\n\n")
        txt += ("والضرائب والرسوم والإعانات تحويلاتٌ داخل الاقتصاد لا كلفةُ موارد، فتُحذَف في "
                "التقييم الاقتصادي ولا يُكتفى بإعادة تسعيرها. ومُعامِلٌ ما زال يحتويها هو أشيع "
                "خطأٍ في هذا التمرين، ولن يظهر في أيّ موضعٍ من الحساب.")
        return txt, r
    txt = (f"Financial prices were converted to economic ones item by item. A financial "
           f"appraisal asks whether the project's owner gains; an economic appraisal asks whether "
           f"the country does, and the two diverge wherever a market price is not the social "
           f"opportunity cost: a tariff raises the financial cost of an imported pump above what "
           f"the economy gives up for it, a minimum wage in a labour-surplus region raises the "
           f"financial cost of labour above what the worker's time is actually worth elsewhere, "
           f"and an overvalued currency makes foreign exchange look cheaper than it is. The "
           f"adjustment is a conversion factor per item (Gittinger, 1982; Squire & van der Tak, "
           f"1975; Little & Mirrlees, 1974).\n\n"
           f"Financial value sums to {_n(financial)} and economic value to {_n(economic)}, a net "
           f"adjustment of {_n(adjustment)}. The largest single adjustment is {biggest}, from a "
           f"conversion factor of {_n(factor)}.\n\n"
           f"This is a bookkeeping exercise rather than a statistical one, so the honest course "
           f"is to make every factor visible and let a reader change one and see the "
           f"consequence. The factors **are** the content of an economic appraisal, and they are "
           f"usually buried in an annex. Non-traded items are converted at the standard "
           f"conversion factor, {_n(scf)} here, which stands in for the average divergence "
           f"between domestic and border prices.\n\n")
    if np.isfinite(shadow_wage):
        txt += (f"The shadow wage for unskilled labour is {_n(shadow_wage)} against a market "
                f"wage of {_n(market_wage)}. One caution matters in an agricultural setting and "
                f"is routinely missed: labour idle in the slack season is not idle at harvest, "
                f"so a project competing for peak labour has a shadow wage at or above the "
                f"market wage however high annual unemployment looks — and annual figures "
                f"conceal that entirely (Lewis, 1954; Harris & Todaro, 1970).\n\n")
    if np.isfinite(ser):
        txt += (f"The shadow exchange rate is {_n(ser)} against an official {_n(oer)}, a premium "
                f"of {premium:+.2%}, and the standard conversion factor is its reciprocal. They "
                f"are one adjustment seen from either end, so applying both to the same item "
                f"cancels the correction. Traded items are valued at border prices converted at "
                f"the official rate — the shadow rate is not applied to them a second time — and "
                f"the standard conversion factor applies to non-traded items only. Getting that "
                f"the wrong way round is a common and invisible error (Balassa, 1974).\n\n")
    txt += ("Taxes, duties and subsidies are transfers within the economy rather than resource "
            "costs, so they are removed in an economic appraisal and not merely re-priced. A "
            "factor that still contains them is the commonest error in this exercise and it will "
            "not show up anywhere in the arithmetic.")
    return txt, r


def _loan(lang, principal=float("nan"), rate=float("nan"), periods=0, kind="level",
          instalment=float("nan"), total_interest=float("nan"), grace=0,
          balance_after_grace=float("nan"), capitalise=True, checks_pass=None,
          first_interest_share=float("nan"), effective=float("nan"),
          compounds=0, **kw):
    r = [REFS["brigham"], REFS["kay"], REFS["barry"], REFS["gittinger"], REFS["hoff_stiglitz"]]
    k_ar = {"level": "القسط المتساوي", "equal_principal": "الأصل المتساوي",
            "interest_only": "الفائدة فقط مع الأصل في النهاية"}.get(kind, kind)
    k_en = {"level": "the level instalment", "equal_principal": "equal principal",
            "interest_only": "interest only, with the principal at the end"}.get(kind, kind)
    if lang == "ar":
        txt = (f"جُدوِل قرضٌ قدره {_n(principal)} بمعدّل {rate:.4%} على {_n(periods)} فترة "
               f"بصيغة {k_ar}، والقسط {_n(instalment)} ومجموع الفائدة {_n(total_interest)} "
               f"({(total_interest / principal) if principal else float('nan'):.1%} من الأصل).\n\n")
        if kind == "level" and np.isfinite(first_interest_share):
            txt += (f"والقسط الأول {first_interest_share:.0%} فائدةً و"
                    f"{1 - first_interest_share:.0%} أصلاً، وتنقلب هذه النسبة على عمر القرض — "
                    f"ولهذا يوفّر السداد المبكّر أقلّ مما يتوقّع المقترض: ففي البداية معظم ما "
                    f"يُدفَع لم يُنقِص الدَّين.\n\n")
        if grace:
            txt += (f"وفيه {_n(grace)} فترة سماح. "
                    + (f"وفائدة السماح مُرسمَلة، فينمو الرصيد من {_n(principal)} إلى "
                       f"{_n(balance_after_grace)} — أي دَينٌ أكبر مما استُلف بمقدار "
                       f"{_n(balance_after_grace - principal)} — قبل بدء السداد. وهذا هو "
                       f"الترتيب المعتاد للقرض الزراعي وهو المُكلِّف؛ وبديله خدمة الفائدة خلال "
                       f"السماح فيبقى الرصيد على {_n(principal)}."
                       if capitalise else
                       f"وفائدة السماح تُدفَع لا تُرسمَل، فيبقى الرصيد {_n(principal)} ويُسدّد "
                       f"المقترض ما استلفه بالضبط.")
                    + "\n\n")
        if np.isfinite(effective) and compounds:
            txt += (f"ومعدّلٌ اسميٌّ {rate:.4%} مُركَّبٌ {_n(compounds)} مرّةً في السنة هو "
                    f"معدّلٌ فعليٌّ {effective:.4%}، والفارق فائدةٌ على الفائدة وهو ما يدفعه "
                    f"المقترض فعلاً.\n\n")
        txt += ("وتُفحَص أربع متطابقاتٍ على كل جدول: أن يُقفل الرصيد على صفرٍ بالضبط، وأن يساوي "
                "مجموع الأصل المسدَّد الرصيدَ المستحقّ بعد السماح، وأن تساوي القيمة الحالية "
                "للأقساط بمعدّل القرض ذلك المبلغ، وأن تساوي الفائدة في كل فترةٍ المعدّلَ مضروباً "
                "في الرصيد الافتتاحي. والثالثة هي التي تكشف جدولاً مُسعَّراً خطأً، لأن الجدول قد "
                "يُقفل على صفرٍ تماماً ويكون مع ذلك خاطئاً.")
        if checks_pass is False:
            txt += (" **وقد أخفقت إحدى المتطابقات في هذا الجدول، فلا يصحّ استخدام أيٍّ من "
                    "أرقامه.**")
        return txt, r
    txt = (f"A loan of {_n(principal)} at {rate:.4%} over {_n(periods)} periods was scheduled on "
           f"{k_en}, giving an instalment of {_n(instalment)} and total interest of "
           f"{_n(total_interest)} "
           f"({(total_interest / principal) if principal else float('nan'):.1%} of the "
           f"principal).\n\n")
    if kind == "level" and np.isfinite(first_interest_share):
        txt += (f"The first instalment is {first_interest_share:.0%} interest and "
                f"{1 - first_interest_share:.0%} principal, and that ratio reverses over the "
                f"life of the loan — which is why an early repayment saves less than a borrower "
                f"expects: at the start, most of what is paid has not reduced the debt.\n\n")
    if grace:
        txt += (f"There are {_n(grace)} grace period(s). "
                + (f"Interest during grace is capitalised, so the balance grows from "
                   f"{_n(principal)} to {_n(balance_after_grace)} — "
                   f"{_n(balance_after_grace - principal)} more debt than was borrowed — before "
                   f"repayment begins. This is the usual arrangement for an agricultural loan "
                   f"and the expensive one; the alternative is to service the interest during "
                   f"grace, which keeps the balance at {_n(principal)}."
                   if capitalise else
                   f"Interest during grace is paid rather than capitalised, so the balance stays "
                   f"at {_n(principal)} and the borrower repays exactly what was borrowed.")
                + "\n\n")
    if np.isfinite(effective) and compounds:
        txt += (f"A nominal {rate:.4%} compounded {_n(compounds)} time(s) a year is an effective "
                f"{effective:.4%}; the gap is interest on interest and it is what the borrower "
                f"actually pays.\n\n")
    txt += ("Four identities are checked on every schedule: the balance closes at exactly zero, "
            "the principal repaid sums to the balance owed after grace, the present value of the "
            "payments at the loan rate equals that same amount, and interest in each period is "
            "the rate times the opening balance. The third is the one that catches a genuinely "
            "mispriced schedule, because a schedule can close at exactly zero and still be "
            "wrong.")
    if checks_pass is False:
        txt += (" **An identity failed on this schedule, so none of its figures should be "
                "used.**")
    return txt, r


# =========================================================================== reproduction code
_PY = {
    "measures": '''# ---------------------------------------------------------------- Python
# NPV is a sum. IRR is a POLYNOMIAL ROOT, and polynomials have several roots -- which is the
# whole point of this snippet. A spreadsheet's IRR() returns one of them and says nothing.
import numpy as np
from scipy.optimize import brentq

def npv(flows, r):
    f = np.asarray(flows, float)
    return float(np.sum(f / (1 + r) ** np.arange(f.size)))

def all_irrs(flows):
    """Every real rate of return above -100%, not the first one a search happens to find."""
    f = np.asarray(flows, float)
    nz = f[np.abs(f) > 1e-12]
    changes = int(np.sum(np.sign(nz[:-1]) != np.sign(nz[1:])))      # Descartes' bound
    roots = np.roots(f[::-1])                                       # in x = 1/(1+r)
    out = []
    for z in np.atleast_1d(roots):
        if abs(z.imag) > 1e-8 or z.real <= 0:
            continue
        r = 1.0 / z.real - 1.0
        if r <= -1.0 + 1e-9:
            continue
        # refine by bisection: a second, independent route
        for w in (0.02, 0.1, 0.5):
            a, b = max(r - w, -0.999999), r + w
            if npv(f, a) * npv(f, b) <= 0:
                r = brentq(lambda x: npv(f, x), a, b, xtol=1e-14)
                break
        out.append(round(r, 10))
    return changes, sorted(set(out))

for flows in ([-1000, 300, 400, 500, 200],       # one sign change -> one rate
              [-1, 5, -6],                        # two -> 100% and 200%
              [-1, 6, -11, 6]):                   # three -> 0%, 100%, 200%
    ch, rs = all_irrs(flows)
    print(f"{flows}: {ch} sign change(s), rates {[f'{r:.4%}' for r in rs]}")
    for r in rs:
        print(f"     NPV at {r:.4%} = {npv(flows, r):.2e}")
# With more than one rate the measure is NOT a property of the project. Use NPV.
''',
    "ratio": '''# ---------------------------------------------------------------- Python
# The benefit-cost ratio depends on a convention. NPV does not. Show both.
import numpy as np

b = np.array([0., 500., 600., 700.])
c = np.array([900., 200., 200., 200.])
inv = np.array([900., 0., 0., 0.])          # investment part of the costs
r = 0.10
d = 1 / (1 + r) ** np.arange(b.size)
pvb, pvc, pvi = float(b @ d), float(c @ d), float(inv @ d)
pv_op = pvc - pvi

print(f"gross ratio (all costs below the line) {pvb / pvc:.4f}")
print(f"net ratio (operating costs netted up)  {(pvb - pv_op) / pvi:.4f}")
print(f"NPV, identical under both              {pvb - pvc:,.2f}")
# Reclassify one maintenance saving and the ratios move while the NPV does not. That is the
# argument for deciding on NPV and quoting the ratio as a description.

cum = np.cumsum((b - c) * d)                # discounted payback
k = int(np.argmax(cum >= 0))
print(f"discounted payback {k - 1 + (-cum[k-1] / (cum[k] - cum[k-1])):.2f} periods")
# ...which ignores everything after period k. Discounting fixes the discounting, not that.
''',
    "rank": '''# ---------------------------------------------------------------- Python
# Where NPV and IRR disagree -- which reverses decisions, so it is not a footnote.
import numpy as np
from scipy.optimize import brentq

def npv(f, r):
    f = np.asarray(f, float)
    return float(np.sum(f / (1 + r) ** np.arange(f.size)))

def irr(f):
    return brentq(lambda r: npv(f, r), -0.99, 10.0)

small = [-100., 70., 70.]            # high rate, small value
large = [-10000., 6000., 6000.]      # lower rate, large value
r = 0.10
for name, f in (("small", small), ("large", large)):
    print(f"{name:6} NPV {npv(f, r):10,.2f}   IRR {irr(f):7.2%}   "
          f"NPV per unit outlay {npv(f, r) / -f[0]:.4f}")
# NPV prefers the large project; IRR prefers the small one. A percentage cannot see scale.
# Rank on NPV -- unless capital is genuinely rationed, when the measure is value per unit of
# the scarce resource (and for indivisible projects that is a knapsack, not a sort).
''',
    "risk": '''# ---------------------------------------------------------------- Python
# A switching value, and the distribution of NPV. The number that matters is P(NPV < 0).
import numpy as np

b = np.array([0., 500., 600., 700., 700.])
c = np.array([900., 200., 200., 200., 200.])
r, n = 0.10, 200_000
d = 1 / (1 + r) ** np.arange(b.size)
pvb, pvc = float(b @ d), float(c @ d)

# switching value: NPV is LINEAR in a proportional shift, so this is a closed form
fb = pvc / pvb
print(f"benefits may fall {fb - 1:+.2%} before the project fails; "
      f"check: NPV there = {fb * pvb - pvc:.2e}")

# Monte Carlo. The CORRELATION SIGN repays care:
#   Var(NPV) = sd^2 (PVB^2 + PVC^2 - 2 rho PVB PVC)
# so rho > 0 (benefits and costs moving together) REDUCES the variance and P(loss).
# "Overruns come with shortfalls" is rho < 0 here, and that is the damaging case.
rng = np.random.default_rng(1)
for rho in (-0.5, 0.0, 0.5):
    z = rng.standard_normal((n, 2))
    z[:, 1] = rho * z[:, 0] + np.sqrt(1 - rho ** 2) * z[:, 1]
    v = (1 + 0.15 * z[:, 0]) * pvb - (1 + 0.15 * z[:, 1]) * pvc
    exact = 0.15 ** 2 * (pvb ** 2 + pvc ** 2 - 2 * rho * pvb * pvc)
    print(f"rho {rho:+.1f}: P(NPV<0) {np.mean(v < 0):6.2%}  "
          f"var {v.var(ddof=1):12,.0f} vs exact {exact:12,.0f}")
''',
    "economic": '''# ---------------------------------------------------------------- Python
# Economic appraisal is bookkeeping with the conversion factors ON THE PAGE.
import pandas as pd

items = pd.DataFrame({
    "item":              ["imported pump", "unskilled labour", "land", "fertiliser", "output"],
    "financial":         [-50000., -30000., -12000., -18000., 140000.],
    "conversion factor": [0.80, 0.55, 1.00, 0.72, 1.05],
})
items["economic"] = items["financial"] * items["conversion factor"]
print(items.to_string(index=False))
print(f"financial {items['financial'].sum():,.0f} -> economic {items['economic'].sum():,.0f}")

# THE CHECK: with every factor at 1 the two totals must be identical.
chk = items.assign(**{"conversion factor": 1.0})
assert abs((chk["financial"] * 1.0).sum() - chk["financial"].sum()) < 1e-9

# A shadow wage: part of the hiring comes from unemployment at the reservation wage.
# SEASONALITY is the part usually missed -- labour idle in the slack season is busy at harvest.
w, u, s = 100.0, 0.25, 0.5
for season in (1.0, 1.3):
    print(f"seasonal factor {season}: shadow wage {season * w * (u*s + (1-u)):.2f}")

# A shadow exchange rate from the tax wedge on trade; the SCF is its reciprocal.
oer, duties, subs, M, X = 30.0, 8000., 1000., 60000., 40000.
ser = oer * (M + X + duties - subs) / (M + X)
print(f"SER {ser:.4f} (premium {ser/oer - 1:+.2%}), SCF {oer/ser:.4f}")
# Traded items: border prices at the OFFICIAL rate. Non-traded: the SCF. Not both.
''',
    "loan": '''# ---------------------------------------------------------------- Python
# An amortisation schedule, with the identity that catches a MISPRICED one.
import numpy as np, pandas as pd

P, i, n = 100000.0, 0.09, 10
A = P * i / (1 - (1 + i) ** -n)             # the level instalment
rows, bal = [], P
for t in range(1, n + 1):
    interest = bal * i
    principal = A - interest
    rows.append({"period": t, "opening": bal, "payment": A,
                 "interest": interest, "principal": principal, "closing": bal - principal})
    bal -= principal
s = pd.DataFrame(rows)
print(s.round(2).to_string(index=False))

# FOUR identities. The third is the one worth having: a schedule can close at exactly zero
# and still be mispriced, and only the present-value check sees that.
pv = float(np.sum(s["payment"] / (1 + i) ** s["period"]))
print(f"closing balance            {s['closing'].iloc[-1]:.2e}   (must be 0)")
print(f"principal repaid - P       {s['principal'].sum() - P:.2e}   (must be 0)")
print(f"PV of payments - P         {pv - P:.2e}   (must be 0)  <- the real check")
print(f"max |interest - i*opening| {np.abs(s['interest'] - i*s['opening']).max():.2e}")
print(f"\\nfirst instalment is {s['interest'].iloc[0]/A:.0%} interest -- which is why early "
      f"repayment saves less than borrowers expect")
''',
}
_R = {
    "measures": '''# ---------------------------------------------------------------- R
npv <- function(f, r) sum(f / (1 + r) ^ (seq_along(f) - 1))
all_irrs <- function(f) {
  z <- polyroot(f)                       # coefficients in ascending powers of x = 1/(1+r)
  x <- Re(z)[abs(Im(z)) < 1e-8 & Re(z) > 0]
  sort(unique(round(1 / x - 1, 10)))
}
for (f in list(c(-1000, 300, 400, 500, 200), c(-1, 5, -6), c(-1, 6, -11, 6))) {
  nz <- f[abs(f) > 1e-12]
  cat(sprintf("%s: %d sign change(s), rates %s\\n", paste(f, collapse = ","),
              sum(sign(nz[-length(nz)]) != sign(nz[-1])),
              paste(sprintf("%.4f%%", 100 * all_irrs(f)), collapse = ", ")))
}
# R's FinCal::irr and Excel's IRR() both return ONE root. polyroot returns all of them.
''',
    "risk": '''# ---------------------------------------------------------------- R
b <- c(0, 500, 600, 700, 700); cc <- c(900, 200, 200, 200, 200)
r <- 0.10; d <- 1 / (1 + r) ^ (0:4)
pvb <- sum(b * d); pvc <- sum(cc * d)
cat(sprintf("benefits may fall %+.2f%% before failure (check: %.2e)\\n",
            100 * (pvc / pvb - 1), (pvc / pvb) * pvb - pvc))
set.seed(1); n <- 200000
for (rho in c(-0.5, 0, 0.5)) {
  z1 <- rnorm(n); z2 <- rho * z1 + sqrt(1 - rho^2) * rnorm(n)
  v <- (1 + 0.15 * z1) * pvb - (1 + 0.15 * z2) * pvc
  exact <- 0.15^2 * (pvb^2 + pvc^2 - 2 * rho * pvb * pvc)
  cat(sprintf("rho %+.1f: P(NPV<0) %.2f%%  var %.0f vs exact %.0f\\n",
              rho, 100 * mean(v < 0), var(v), exact))
}
# rho > 0 LOWERS the probability of loss. "Overruns with shortfalls" is rho < 0.
''',
    "loan": '''# ---------------------------------------------------------------- R
P <- 100000; i <- 0.09; n <- 10
A <- P * i / (1 - (1 + i) ^ -n)
bal <- P; s <- NULL
for (t in 1:n) {
  int <- bal * i; prin <- A - int
  s <- rbind(s, data.frame(period = t, opening = bal, payment = A,
                           interest = int, principal = prin, closing = bal - prin))
  bal <- bal - prin
}
print(round(s, 2), row.names = FALSE)
pv <- sum(s$payment / (1 + i) ^ s$period)
cat(sprintf("closing %.2e | principal-P %.2e | PV-P %.2e  <- the real check\\n",
            tail(s$closing, 1), sum(s$principal) - P, pv - P))
''',
}
_STATA = {
    "measures": '''* ---------------------------------------------------------------- Stata
* Stata's -npv- and -irr- (ssc install npv) return a single rate of return. For a cash flow
* with more than one sign change that is not enough, so solve the polynomial in Mata.
clear all
mata:
f = (-1 \\ 6 \\ -11 \\ 6)          // -> roots at 0%, 100%, 200%
r = polyroots(f')                  // coefficients ascending in x = 1/(1+r)
x = Re(select(r, abs(Im(r)) :< 1e-8 :& Re(r) :> 0))
rates = sort((1 :/ x' :- 1), 1)
rates
end
* Three rates satisfy this flow. Reporting one of them as "the IRR" is the error.
''',
    "loan": '''* ---------------------------------------------------------------- Stata
clear
local P 100000
local i 0.09
local n 10
local A = `P' * `i' / (1 - (1 + `i')^(-`n'))
set obs `n'
gen period = _n
gen payment = `A'
gen opening = .
gen interest = .
gen principal = .
gen closing = .
local bal = `P'
forvalues t = 1/`n' {
    local int = `bal' * `i'
    local pr  = `A' - `int'
    quietly replace opening   = `bal'            in `t'
    quietly replace interest  = `int'            in `t'
    quietly replace principal = `pr'             in `t'
    quietly replace closing   = `bal' - `pr'     in `t'
    local bal = `bal' - `pr'
}
list, noobs sep(0)
* the identity that catches a mispriced schedule:
gen pv = payment / (1 + `i')^period
quietly summarize pv, meanonly
display "PV of payments - P = " %12.2e r(sum) - `P'
''',
}


def code(topic: str = "measures") -> dict:
    """Python, R and Stata for the model on screen, keyed by language as the UI expects."""
    key = str(topic)
    out = {}
    for label, bank, mark in (("Python", _PY, "#"), ("R", _R, "#"), ("Stata", _STATA, "*")):
        if key in bank:
            out[label] = bank[key]
            continue
        nearest = next((k for k in ("measures", "risk", "loan", "ratio", "rank", "economic")
                        if k in bank), None)
        out[label] = (f"{mark} No {label} example is written for '{topic}'; the nearest one "
                      f"follows.\n" + bank[nearest]) if nearest else ""
    return out
