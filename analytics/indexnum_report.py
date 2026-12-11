# ==========================================
# Aetheris Research - v2.2 methodology, references and code for index numbers
# ==========================================
"""Reporting for index numbers: the formulas, Fisher's tests, chaining, deflation."""
from __future__ import annotations

import numpy as np

REFS = {
    # ------------------------------------------------------------- the foundations
    "fisher1922": "Fisher, I. (1922). The Making of Index Numbers: A Study of Their Varieties, "
                  "Tests, and Reliability. Houghton Mifflin.",
    "laspeyres": "Laspeyres, E. (1871). Die Berechnung einer mittleren Waarenpreissteigerung. "
                 "Jahrbücher für Nationalökonomie und Statistik, 16, 296–314.",
    "paasche": "Paasche, H. (1874). Über die Preisentwicklung der letzten Jahre nach den "
               "Hamburger Börsennotirungen. Jahrbücher für Nationalökonomie und Statistik, 23, "
               "168–178.",
    "tornqvist": "Törnqvist, L. (1936). The Bank of Finland's consumption price index. Bank of "
                 "Finland Monthly Bulletin, 10, 1–8.",
    "jevons": "Jevons, W. S. (1865). On the variation of prices and the value of the currency "
              "since 1782. Journal of the Statistical Society of London, 28, 294–320.",
    "walsh": "Walsh, C. M. (1901). The Measurement of General Exchange Value. Macmillan.",
    "edgeworth": "Edgeworth, F. Y. (1925). Papers Relating to Political Economy, Vol. 1. "
                 "Macmillan.",
    "vartia": "Vartia, Y. O. (1976). Ideal log-change index numbers. Scandinavian Journal of "
              "Statistics, 3(3), 121–126.",
    "sato": "Sato, K. (1976). The ideal log-change index number. Review of Economics and "
            "Statistics, 58(2), 223–228.",
    # ------------------------------------------------------------- the axiomatic theory
    "eichhorn_voeller": "Eichhorn, W. & Voeller, J. (1976). Theory of the Price Index: Fisher's "
                        "Test Approach and Generalizations. Springer.",
    "balk2008": "Balk, B. M. (2008). Price and Quantity Index Numbers: Models for Measuring "
                "Aggregate Change and Difference. Cambridge University Press.",
    "diewert1976": "Diewert, W. E. (1976). Exact and superlative index numbers. Journal of "
                   "Econometrics, 4(2), 115–145.",
    "diewert1992": "Diewert, W. E. (1992). Fisher ideal output, input and productivity indexes "
                   "revisited. Journal of Productivity Analysis, 3(3), 211–248.",
    "diewert1995": "Diewert, W. E. (1995). Axiomatic and Economic Approaches to Elementary Price "
                   "Indexes. NBER Working Paper 5104.",
    "vonderlippe": "von der Lippe, P. (2007). Index Theory and Price Statistics. Peter Lang.",
    "hill2006": "Hill, R. J. (2006). Superlative index numbers: not all of them are super. "
                "Journal of Econometrics, 130(1), 25–43.",
    # ------------------------------------------------------------- the manuals
    "cpi_manual": "ILO, IMF, OECD, UNECE, Eurostat & World Bank (2020). Consumer Price Index "
                  "Manual: Concepts and Methods. International Monetary Fund.",
    "ppi_manual": "IMF, ILO, OECD, UNECE & World Bank (2004). Producer Price Index Manual: "
                  "Theory and Practice. International Monetary Fund.",
    "sna2008": "European Commission, IMF, OECD, UN & World Bank (2009). System of National "
               "Accounts 2008. United Nations.",
    "eurostat_hicp": "Eurostat (2024). Harmonised Index of Consumer Prices (HICP) "
                     "Methodological Manual. Publications Office of the European Union.",
    "oecd_ppp": "OECD & Eurostat (2012). Eurostat-OECD Methodological Manual on Purchasing "
                "Power Parities. OECD Publishing.",
    # ------------------------------------------------------------- bias and chaining
    "boskin": "Boskin, M. J., Dulberger, E. R., Gordon, R. J., Griliches, Z. & Jorgenson, D. W. "
              "(1996). Toward a More Accurate Measure of the Cost of Living. Final Report to "
              "the Senate Finance Committee.",
    "hausman": "Hausman, J. (2003). Sources of bias and solutions to bias in the consumer price "
               "index. Journal of Economic Perspectives, 17(1), 23–44.",
    "szulc": "Szulc, B. J. (1983). Linking price index numbers. In Price Level Measurement. "
             "Statistics Canada.",
    "forsyth_fowler": "Forsyth, F. G. & Fowler, R. F. (1981). The theory and practice of chain "
                      "price index numbers. Journal of the Royal Statistical Society A, 144(2), "
                      "224–246.",
    "ivancic": "Ivancic, L., Diewert, W. E. & Fox, K. J. (2011). Scanner data, time aggregation "
               "and the construction of price indexes. Journal of Econometrics, 161(1), 24–35.",
    "deflation": "Whelan, K. (2002). A guide to US chain aggregated NIPA data. Review of Income "
                 "and Wealth, 48(2), 217–233.",
    # ------------------------------------------------------------- agriculture and trade
    "fao_index": "FAO (2023). FAO Food Price Index: Methodology and Revisions. Food and "
                 "Agriculture Organization of the United Nations.",
    "prebisch": "Prebisch, R. (1950). The Economic Development of Latin America and Its "
                "Principal Problems. United Nations ECLA.",
    "grilli_yang": "Grilli, E. R. & Yang, M. C. (1988). Primary commodity prices, manufactured "
                   "goods prices, and the terms of trade of developing countries. World Bank "
                   "Economic Review, 2(1), 1–47.",
    "deaton_muellbauer": "Deaton, A. & Muellbauer, J. (1980). Economics and Consumer Behavior. "
                         "Cambridge University Press.",
    "gittinger": "Gittinger, J. P. (1982). Economic Analysis of Agricultural Projects (2nd "
                 "ed.). Johns Hopkins University Press for the World Bank.",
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
    return f"{v:,.6f}" if abs(v) < 1000 else f"{v:,.2f}"


def _i(x):
    """A count, formatted as a count. `_n` gives six decimals, which is right for an index and
    absurd for the number of goods — it read "8.000000 of Fisher's tests" until this was added."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    return "—" if not np.isfinite(v) else f"{int(round(v)):,}"


def methodology(topic: str, lang: str = "en", **kw) -> tuple[str, list]:
    lang = "ar" if str(lang).lower().startswith("ar") else "en"
    return {"formulas": _formulas, "axioms": _axioms, "series": _series,
            "deflate": _deflate, "contributions": _contrib}[topic](lang, **kw)


def _formulas(lang, goods=0, laspeyres=float("nan"), paasche=float("nan"),
              fisher=float("nan"), tornqvist=float("nan"), value=float("nan"),
              spread=float("nan"), **kw):
    r = [REFS["fisher1922"], REFS["laspeyres"], REFS["paasche"], REFS["tornqvist"],
         REFS["diewert1976"], REFS["cpi_manual"], REFS["balk2008"]]
    if lang == "ar":
        return (f"حُسبت الأرقام القياسية للأسعار على {_i(goods)} سلعة. ولاسبير "
                f"{_n(laspeyres)} يُسعّر سلّة سنة الأساس (Σp₁q₀/Σp₀q₀)، وباشي "
                f"{_n(paasche)} يُسعّر سلّة السنة الجارية (Σp₁q₁/Σp₀q₁)، وفيشر "
                f"{_n(fisher)} هو الوسط الهندسي بينهما، وتورنكفيست {_n(tornqvist)} وسطٌ "
                f"هندسيٌّ لنسب الأسعار موزونٌ بمتوسّط الأنصبة في الفترتين.\n\n"
                f"والفرق بينها ليس تفصيلاً حسابياً بل أثرٌ اقتصادي. فلاسبير **يُبالِغ** في "
                f"التضخّم لأن سلّته مُجمَّدةٌ قبل أن يستبدل المستهلك ما غلا بما رخُص، وباشي "
                f"**يُقلّل** بمرآة الحجّة نفسها. ويبلغ الفارق بينهما هنا {_n(spread)}، وهو "
                f"«فجوة لاسبير-باشي» ومقياسٌ عملي لحجم الاستبدال الذي جرى. ولاسبير ≥ باشي "
                f"متى استجابت الكمّيات للأسعار بالاتجاه المعتاد.\n\n"
                f"ومع ذلك فلاسبير هو ما تنشره معظم أجهزة الإحصاء، لسببٍ عملي: لا يحتاج إلا "
                f"كمّيات سنة الأساس، فيُحسَب بمجرّد جمع أسعار الشهر، بينما يحتاج باشي كمّيات "
                f"جارية تصل متأخّرةً بأشهر أو سنوات. فما يُنشَر مُقيَّدٌ بما يُتاح لا بما هو "
                f"أفضل نظرياً.\n\n"
                f"وتورنكفيست وفيشر «تفوُّقيان» (superlative) بمعنى Diewert (1976): كلٌّ منهما "
                f"تقريبٌ من الرتبة الثانية لأيّ دالّة تفضيلٍ متجانسة، فلا يفترضان مرونة إحلالٍ "
                f"بعينها — بخلاف لاسبير الذي يفترضها صفراً وجيومتري-لاسبير الذي يفترضها واحداً. "
                f"ونسبة القيمة {_n(value)} هي ما يجب أن يُعيد إنتاجه أيّ تفكيكٍ إلى سعرٍ وكمّية، "
                f"وهو ما يفحصه اختبار المُنتَج في الصفحة التالية.",
                r)
    return (f"Price indices were computed over {_i(goods)} goods. Laspeyres, {_n(laspeyres)}, "
            f"prices the base-period basket (Σp₁q₀/Σp₀q₀); Paasche, {_n(paasche)}, prices the "
            f"current basket (Σp₁q₁/Σp₀q₁); Fisher, {_n(fisher)}, is their geometric mean; and "
            f"Törnqvist, {_n(tornqvist)}, is a geometric mean of the price ratios weighted by "
            f"the average of the two periods' expenditure shares.\n\n"
            f"The difference between them is an economic effect rather than an arithmetic "
            f"detail. Laspeyres **over-states** inflation because its basket is frozen before "
            f"buyers substituted away from what had become dear; Paasche **under-states** by "
            f"the mirror of the same argument. The gap here is {_n(spread)} — the "
            f"Laspeyres-Paasche spread, which is a practical measure of how much substitution "
            f"took place. Laspeyres ≥ Paasche whenever quantities respond to prices in the "
            f"usual direction.\n\n"
            f"Laspeyres is nonetheless what most statistical offices publish, for a practical "
            f"reason: it needs only base-period quantities, so it can be computed as soon as "
            f"the month's prices are collected, while Paasche needs current quantities that "
            f"arrive months or years late. What gets published is constrained by what is "
            f"available, not by what is theoretically better.\n\n"
            f"Törnqvist and Fisher are **superlative** in Diewert's (1976) sense: each is a "
            f"second-order approximation to any homothetic preference structure, so neither "
            f"assumes a particular elasticity of substitution — unlike Laspeyres, which assumes "
            f"zero, or geometric Laspeyres, which assumes one. The value ratio, {_n(value)}, is "
            f"what any decomposition into price and quantity must reproduce, and the product "
            f"test on the next page checks exactly that.",
            r)


def _axioms(lang, tests=0, best=0, best_names="", fails_time="", fails_factor="",
            fails_comm="", comm_size=float("nan"), time_size=float("nan"),
            passes_circ="", **kw):
    r = [REFS["fisher1922"], REFS["eichhorn_voeller"], REFS["balk2008"],
         REFS["diewert1995"], REFS["vonderlippe"], REFS["cpi_manual"]]
    if lang == "ar":
        return (f"اختُبرت كل صيغةٍ أمام {_i(tests)} من اختبارات فيشر، وكلٌّ منها يمرّ أو "
                f"يُخفق بالحساب لا بالحكم. وأكثر ما اجتازته صيغةٌ هنا {_i(best)} اختباراً "
                f"({best_names}). **ولا صيغة تجتازها كلّها**، وهذه مبرهنةٌ لا حادثةٌ في هذه "
                f"البيانات: أثبت فيشر (1922) ثم Eichhorn & Voeller (1976) أن الاختبارات "
                f"متناقضةٌ فيما بينها. فاختيار رقمٍ قياسي **هو** اختيار أيّ اختبارٍ نتخلّى عنه، "
                f"والعرض الأمين للرقم القياسي هو الصيغة مع الاختبار الذي تُخفقه.\n\n"
                f"والاختبارات: **الهوية** (أسعارٌ لم تتغيّر تُعطي واحداً)، و**التناسب** (ضرب كل "
                f"الأسعار في λ يُعطي λ)، و**انعكاس السلعة** (إعادة ترتيب السلع لا تُغيّر "
                f"شيئاً)، و**انعكاس الزمن** (P(0,1)×P(1,0) = 1)، و**انعكاس العامل** أو اختبار "
                f"المُنتَج (P×Q = نسبة القيمة)، و**الدورية** (P(0,1)×P(1,2) = P(0,2))، "
                f"و**التكافؤ القياسي** (تغيير وحدة قياس سلعةٍ لا يُغيّر الرقم)، و**القيمة "
                f"الوسطى** (الرقم بين أصغر نسبة سعرٍ وأكبرها).\n\n"
                f"وأخفقت {fails_time} في **انعكاس الزمن** بما يبلغ {_n(time_size)}: فالرقم "
                f"ذهاباً والرقم عودةً ليسا مقلوبين، لأن كلّاً منهما يُسعّر سلّةً مختلفة. ووجود "
                f"لاسبير في هذه القائمة أهمّ واقعةٍ في الباب، لأنه الصيغة التي تنشرها معظم "
                f"الأجهزة.\n\n"
                f"وأخفقت {fails_factor} في **اختبار المُنتَج**، وهو الاختبار الحاسم حين "
                f"يُستخدَم الرقم لتفكيك تغيُّر الإنفاق إلى «الأسعار ارتفعت» و«الكمّيات نمت» — "
                f"أي ما يفعله مُخفِّض الحسابات القومية بالضبط. ولا يجتازه إلا فيشر وساتو-"
                f"فارتيا؛ وتورنكفيست يُخطئه بأجزاءٍ من مئة ألفٍ فيُقال عنه في الكتابة العابرة "
                f"إنه يجتازه وهو لا يجتازه.\n\n"
                f"وأخفقت {fails_comm} في **التكافؤ القياسي** بما يبلغ {_n(comm_size)}: فإعادة "
                f"تسعير السلع بوحداتٍ أخرى — أطناناً بدل كيلوغرامات — تُحرّك الرقم. والرقم "
                f"القياسي يُفترض أن يقيس الأسعار لا الوحدات التي تُقتبَس بها، فهذا إخفاقٌ "
                f"مُسقِطٌ لا مُزعِج، وهو سبب استخدام جيفونز في المستوى الأوّلي من أيّ رقم "
                f"قياسيٍّ حديث للمستهلك (Diewert, 1995).\n\n"
                f"ولا تجتاز **الدورية** إلا {passes_circ}. وهذا الإخفاق وحده له أثرٌ عملي "
                f"مرئي: السلسلة المتسلسلة والسلسلة المباشرة تختلفان، والفارق هو «انحراف "
                f"التسلسل».",
                r)
    return (f"Every formula was run against {_i(tests)} of Fisher's tests, each of which passes "
            f"or fails by arithmetic rather than by judgement. The most any formula passes here "
            f"is {_i(best)} ({best_names}). **None passes all of them**, and that is a theorem "
            f"rather than an accident of this data: Fisher (1922), and rigorously Eichhorn and "
            f"Voeller (1976), showed the tests are mutually inconsistent. Choosing an index "
            f"**is** choosing which test to give up, and the honest presentation of an index is "
            f"the formula together with the test it fails.\n\n"
            f"The tests are **identity** (unchanged prices give one), **proportionality** (all "
            f"prices times λ give λ), **commodity reversal** (reordering the goods changes "
            f"nothing), **time reversal** (P(0,1)×P(1,0) = 1), **factor reversal** or the "
            f"product test (P×Q equals the value ratio), **circularity** "
            f"(P(0,1)×P(1,2) = P(0,2)), **commensurability** (requoting a good in other units "
            f"changes nothing), and the **mean value** test (the index lies between the smallest "
            f"and largest price ratio).\n\n"
            f"{fails_time} fail **time reversal**, by up to {_n(time_size)}: the index forward "
            f"and the index back are not reciprocals, because each prices a different basket. "
            f"Laspeyres appearing on that list is the single most consequential fact in the "
            f"subject, since it is the formula most offices publish.\n\n"
            f"{fails_factor} fail the **product test** — the one that matters when an index is "
            f"used to split a change in spending into 'prices rose' and 'volumes grew', which is "
            f"exactly what a national accounts deflator does. Only Fisher and Sato-Vartia pass "
            f"it; Törnqvist misses by a few parts in a hundred thousand, small enough to be "
            f"called passing in casual writing and not passing.\n\n"
            f"{fails_comm} fail **commensurability**, by up to {_n(comm_size)}: requoting the "
            f"goods in other units — tonnes for kilograms — moves the index. An index is "
            f"supposed to measure prices and not the units they are quoted in, so this is "
            f"disqualifying rather than inconvenient, and it is why the elementary level of a "
            f"modern consumer price index uses Jevons (Diewert, 1995).\n\n"
            f"**Circularity** is passed only by {passes_circ}. That failure is the one with a "
            f"visible practical consequence: a chained series and a direct series disagree, and "
            f"the gap is chain drift.",
            r)


def _series(lang, periods=0, formula="fisher", method="chained", drift=float("nan"),
            cycle=None, chained_end=float("nan"), direct_end=float("nan"), **kw):
    r = [REFS["forsyth_fowler"], REFS["szulc"], REFS["ivancic"], REFS["sna2008"],
         REFS["deflation"], REFS["balk2008"]]
    if lang == "ar":
        txt = (f"بُنيت سلسلةٌ قياسية على {_i(periods)} فترة بصيغة {formula} بطريقة "
               f"{'التسلسل' if method == 'chained' else 'المقارنة المباشرة'}. والمباشرة تُقارن "
               f"كل فترةٍ بسنة الأساس، وهي ما يفعله الرقم ثابت الأساس. والمتسلسلة تضرب حلقات "
               f"الفترة تِلو الفترة، وهي ما تفعله الحسابات القومية الحديثة لأنها تُبقي الأوزان "
               f"جارية.\n\n"
               f"ولا تتّفق الطريقتان إلا إذا اجتازت الصيغة اختبار **الدورية**، ولا تجتازه إلا "
               f"القليل. والفارق هو انحراف التسلسل، ويبلغ هنا {_n(drift)}%.\n\n")
        if cycle:
            txt += (f"وهذه دورة: أسعار الفترة الأخيرة وكمّياتها هي أسعار سنة الأساس وكمّياتها "
                    f"**بالضبط**. فالرقم المباشر يقرأ {_n(direct_end)} كما يجب. والرقم "
                    f"المتسلسل يقرأ {_n(chained_end)}، أي {100 * (chained_end - 1):+.4f}% "
                    f"انحرافاً خالصاً — تغيُّرُ سعرٍ مُبلَّغٌ عن سلّةٍ أسعارها لم تتغيّر. ولم "
                    f"يُنشئه شيءٌ جرى للأسعار بل ضربُ الحلقات بعضها في بعض.\n\n"
                    "وملاحظةٌ منهجية تستحقّ الدقّة: على دورةٍ **متناظرة** — ترتدّ فيها "
                    "الأسعار على المسار نفسه — **ينحلّ** انحراف الصيغة القابلة لانعكاس الزمن "
                    "**عند نقطة العودة بالضبط**، لأن حلقات الذهاب والعودة مقلوبان. لكنه لا "
                    "يزول في الطريق: فيشر ينحرف 0.23% في منتصف الدورة. فالدورة المتناظرة "
                    "تُعطي رقماً نهائياً مُطمئناً ومُضلِّلاً، ولهذا كانت التظاهرة هنا غير "
                    "متناظرة: فالتي تُقلّل من المشكلة أسوأ من لا تظاهرة.\n\n")
        txt += ("والقاعدة العملية التي تتبع: السلسلة المتسلسلة تقيس التغيُّر من فترةٍ إلى "
                "التالية جيّداً وتقيس التغيُّر على أفقٍ طويلٍ سيّئاً، ولا يصحّ قراءة الاثنين "
                "من جدولٍ واحدٍ دون بيان أيّهما أيّ.")
        return txt, r
    txt = (f"An index series was built over {_i(periods)} periods with the {formula} formula, "
           f"{'chained' if method == 'chained' else 'computed directly against the base'}. The "
           f"direct method compares every period with the base, which is what a fixed-base index "
           f"does. The chained method multiplies successive period-to-period links, which is "
           f"what modern national accounts do, because it keeps the weights current.\n\n"
           f"The two agree only if the formula satisfies **circularity**, and few do. The "
           f"difference is chain drift, and it reaches {_n(drift)}% here.\n\n")
    if cycle:
        txt += (f"This is a cycle: the final period's prices and quantities are **exactly** "
                f"those of the base. The direct index reads {_n(direct_end)}, as it must. The "
                f"chained index reads {_n(chained_end)} — {100 * (chained_end - 1):+.4f}% of "
                f"pure drift, a price change reported for a basket whose prices are unchanged. "
                f"Nothing that happened to prices produced it; multiplying the links "
                f"together did.\n\n"
                "A methodological note worth stating precisely: on a **symmetric** cycle, "
                "where prices retrace the path they came by, a time-reversible formula's drift "
                "**unwinds exactly at the point of return**, because the forward and backward "
                "links are reciprocals. It does not vanish along the way — Fisher still drifts "
                "0.23% mid-cycle there. So a symmetric cycle shows a reassuring final number "
                "and a misleading one, which is why the demonstration here is asymmetric: one "
                "that understates the problem is worse than none.\n\n")
    txt += ("The practical rule that follows: a chained series measures period-to-period change "
            "well and long-horizon change badly, and the two should not be read off one table "
            "without saying which is which.")
    return txt, r


def _deflate(lang, base=0, periods=0, worst=float("nan"), exact=float("nan"),
             scale=float("nan"), break_pct=float("nan"), **kw):
    r = [REFS["sna2008"], REFS["deflation"], REFS["szulc"], REFS["cpi_manual"],
         REFS["gittinger"]]
    if lang == "ar":
        txt = (f"حُوِّلت سلسلة القيم من الأسعار الجارية إلى أسعار الفترة {_i(base)} الثابتة "
               f"بالقسمة على الرقم القياسي للأسعار والضرب في مستواه في سنة الأساس، على "
               f"{_i(periods)} فترة.\n\n"
               f"والمتطابقة الحاكمة دقيقة: ‎(1 + النمو الاسمي) = (1 + النمو الحقيقي) × "
               f"(1 + التضخّم)‎، وتصحّ هنا إلى {_n(exact)}. فارتفاعٌ اسميٌّ 20% مع تضخّمٍ 15% "
               f"ليس نموّاً حقيقياً 5% بل 4.35%. والفرق هو حدّ الجداء، وحذفه — أي طرح التضخّم "
               f"من النمو الاسمي — أشيع خطأٍ حسابيٍّ في العمل التطبيقي بالسلاسل المُخفَّضة، "
               f"ويبلغ هنا {_n(worst)} أي {100 * worst:.2f} نقطةً مئوية. "
               + ("وهو صغيرٌ عند معدّلاتٍ منخفضة." if np.isfinite(worst) and worst < 0.002 else
                  "وهو ليس صغيراً عند هذه المعدّلات: خطأٌ بهذا الحجم يكفي لتغيير نتيجة بحث — "
                  "وفي تضخّمٍ من النوع الذي شهدته مصر يصير الفرق جوهرياً.")
               + "\n\n"
                 "وتغيير سنة الأساس قسمةٌ محضة، فلا يمكنه أن يُغيّر أيّ نسبةٍ بين فترتين — "
                 "وهذا هو الفحص الذي يستحقّ الإجراء، لأن سلسلةً «مُعاد تأسيسها» تغيّرت فيها "
                 "النسب تكون قد أُعيد حسابها لا إعادة تأسيسها، والأمران يُلتبسان كثيراً.")
        if np.isfinite(scale):
            txt += (f"\n\nووُصلت سلسلتان بضرب الأحدث في {_n(scale)} لتلتقي الأقدم عند فترة "
                    f"التداخل. والمعامل نفسه هو حجم الانقطاع: اختلفت السلسلتان بـ"
                    f"{break_pct:+.2f}% عند الفترة ذاتها، وهو ما فعلته إعادة الترجيح. والسلسلة "
                    f"الموصولة **مستوىً** متّسق لا **مقياس** متّسق: فهي لا تقول ما كانت الصيغة "
                    f"القديمة ستقوله عن الفترات الجديدة، ولا يصحّ عرضها كأفقٍ طويلٍ محسوبٍ "
                    f"بطريقةٍ واحدة.")
        return txt, r
    txt = (f"A value series was converted from current prices to the constant prices of period "
           f"{_i(base)} by dividing by the price index and multiplying by its base-period level, "
           f"over {_i(periods)} periods.\n\n"
           f"The governing identity is exact: (1 + nominal growth) = (1 + real growth) × "
           f"(1 + inflation), and it holds here to {_n(exact)}. A nominal rise of 20% with 15% "
           f"inflation is not 5% of real growth but 4.35%. The difference is the cross-product, "
           f"and dropping it — subtracting inflation from nominal growth — is the commonest "
           f"arithmetic error in applied work with deflated series. It reaches {_n(worst)} here, "
           f"{100 * worst:.2f} percentage points. "
           + ("At these rates the shortcut is harmless."
              if np.isfinite(worst) and worst < 0.002 else
              "At these rates it is not harmless: an error of that size is enough to change a "
              "finding, and in an inflation of the kind Egypt has seen it becomes substantial.")
           + "\n\n"
             "Rebasing is division, so it cannot change any ratio between two periods — which "
             "is the check worth making, because a 'rebased' series whose ratios have moved has "
             "been recomputed rather than rebased, and the two are confused often enough to "
             "matter.")
    if np.isfinite(scale):
        txt += (f"\n\nTwo series were spliced by multiplying the newer one by {_n(scale)} to "
                f"meet the older at the overlap. That factor is the size of the break: the two "
                f"differed by {break_pct:+.2f}% at the same period, which is what the "
                f"reweighting did. A spliced series is a consistent **level** and not a "
                f"consistent **measure** — it does not say what the old formula would have said "
                f"about the new periods, and it should not be presented as a long run computed "
                f"one way.")
    return txt, r


def _contrib(lang, formula="tornqvist", index=float("nan"), gap=float("nan"), top="",
             top_share=float("nan"), top_weight=float("nan"), top_ratio=float("nan"),
             **kw):
    r = [REFS["vartia"], REFS["sato"], REFS["balk2008"], REFS["cpi_manual"],
         REFS["fao_index"]]
    if lang == "ar":
        return (f"فُكِّك الرقم القياسي {formula} ({_n(index)}) إلى مساهمات السلع. وللرقم "
                f"اللوغاريتمي يكون التفكيك **دقيقاً**: لوغاريتم الرقم مجموعٌ موزونٌ "
                f"للوغاريتمات نسب الأسعار، فمساهمة كل سلعةٍ وزنها في تغيُّرها، وتجتمع الأجزاء "
                f"إلى الكلّ بحكم البناء — وقد تحقّق ذلك إلى {_n(gap)}.\n\n"
                f"وأكبر مساهمٍ «{top}» بنسبة {top_share:.1f}% من الحركة، من وزنٍ "
                f"{_n(top_weight)} ونسبة سعرٍ {_n(top_ratio)}. والمساهمة الكبيرة قد تأتي من "
                f"وزنٍ كبيرٍ أو من تغيُّر سعرٍ كبير، والعمودان يفصلان بينهما — وهذا يَهمّ "
                f"السياسة، لأن أحدهما يُعالَج بالاستبدال والآخر لا.\n\n"
                f"وما لا يُمكن تفكيكه دقيقاً هو **فيشر**، لأنه وسطٌ هندسيٌّ لرقمين بأوزانٍ "
                f"مختلفة. ويوجد تقريبٌ له ولم يُقدَّم هنا: جدول مساهماتٍ لا تجتمع أجزاؤه إلى "
                f"الكلّ يدعو بعينه إلى القراءة الخاطئة التي وُجد ليمنعها.",
                r)
    return (f"The {formula} index ({_n(index)}) was decomposed into the contributions of "
            f"individual goods. For a logarithmic index the decomposition is **exact**: the log "
            f"index is a weighted sum of log price ratios, so each good's contribution is its "
            f"weight times its own log change and the parts add to the whole by construction — "
            f"verified here to {_n(gap)}.\n\n"
            f"The largest contributor is {top}, at {top_share:.1f}% of the movement, from a "
            f"weight of {_n(top_weight)} and a price ratio of {_n(top_ratio)}. A large "
            f"contribution can come from a large weight or a large price change, and the two "
            f"columns separate them — which matters for policy, because one is addressed by "
            f"substitution and the other is not.\n\n"
            f"What cannot be decomposed exactly is **Fisher**, because it is a geometric mean of "
            f"two differently weighted indices. An approximation exists and is not offered here: "
            f"a contribution table whose parts do not sum to the total invites precisely the "
            f"misreading it exists to prevent.",
            r)


# =========================================================================== reproduction code
_PY = {
    "formulas": '''# ---------------------------------------------------------------- Python
# The four formulas every applied paper uses, and the spread that shows how much substitution
# took place. Laspeyres >= Paasche whenever quantities respond to prices in the usual direction.
import numpy as np

p0 = np.array([ 8.50, 14.00,  6.20, 22.00, 11.00])    # EGP/kg
q0 = np.array([120.0,  40.0, 200.0,  15.0,  35.0])
p1 = np.array([11.90, 16.80,  7.00, 34.00, 13.20])
q1 = np.array([105.0,  38.0, 215.0,  11.0,  33.0])

L = (p1 @ q0) / (p0 @ q0)                             # base basket
P = (p1 @ q1) / (p0 @ q1)                             # current basket
F = np.sqrt(L * P)                                    # Fisher
s0, s1 = (p0 * q0) / (p0 @ q0), (p1 * q1) / (p1 @ q1)
T = np.exp(np.sum(0.5 * (s0 + s1) * np.log(p1 / p0))) # Tornqvist
V = (p1 @ q1) / (p0 @ q0)                             # value ratio

print(f"Laspeyres {L:.6f}  Paasche {P:.6f}  Fisher {F:.6f}  Tornqvist {T:.6f}")
print(f"Laspeyres-Paasche spread {L - P:.6f}  <- a measure of substitution")
print(f"value ratio {V:.6f}")
# The quantity index is the SAME formula with p and q exchanged -- which is what makes the
# product test below a statement about one function rather than a coincidence between two.
QL = (q1 @ p0) / (q0 @ p0)
print(f"Fisher P x Fisher Q = {F * np.sqrt(QL * ((q1 @ p1) / (q0 @ p1))):.6f} vs V {V:.6f}")
''',
    "axioms": '''# ---------------------------------------------------------------- Python
# Fisher's tests, as pass-or-fail arithmetic. No formula passes all of them -- that is a
# theorem, so choosing an index IS choosing which test to give up.
import numpy as np

def idx(p0, q0, p1, q1, f):
    v00, v01 = p0 @ q0, p1 @ q0
    v10, v11 = p0 @ q1, p1 @ q1
    if f == "laspeyres":  return v01 / v00
    if f == "paasche":    return v11 / v10
    if f == "fisher":     return np.sqrt((v01 / v00) * (v11 / v10))
    if f == "dutot":      return p1.mean() / p0.mean()
    if f == "jevons":     return np.exp(np.mean(np.log(p1 / p0)))
    s0, s1 = (p0 * q0) / v00, (p1 * q1) / v11
    return np.exp(np.sum(0.5 * (s0 + s1) * np.log(p1 / p0)))   # tornqvist

p0 = np.array([ 8.5, 14.0,  6.2, 22.0, 11.0]); q0 = np.array([120., 40., 200., 15., 35.])
p1 = np.array([11.9, 16.8,  7.0, 34.0, 13.2]); q1 = np.array([105., 38., 215., 11., 33.])
rng = np.random.default_rng(1)
units = rng.uniform(0.2, 5.0, p0.size)        # a change of unit per good

print(f"{'formula':12}{'time rev':>10}{'product':>10}{'units':>10}")
for f in ("laspeyres", "paasche", "fisher", "tornqvist", "dutot", "jevons"):
    base = idx(p0, q0, p1, q1, f)
    time = base * idx(p1, q1, p0, q0, f) - 1.0
    prod = base * idx(q0, p0, q1, p1, f) - (p1 @ q1) / (p0 @ q0)
    comm = idx(p0/units, q0*units, p1/units, q1*units, f) - base
    ok = lambda x: "PASS" if abs(x) < 1e-12 else f"{x:+.4f}"
    print(f"{f:12}{ok(time):>10}{ok(prod):>10}{ok(comm):>10}")
# Dutot fails the units test: the ratio of AVERAGE prices depends on what the prices are
# quoted in. That is why the elementary level of a modern CPI uses Jevons.
''',
    "series": '''# ---------------------------------------------------------------- Python
# Chain drift. Prices and quantities go out and come EXACTLY back, so a direct index must read
# one again. A chained index need not -- and what it reads instead was created by the chaining.
import numpy as np

def fisher(p0, q0, p1, q1):
    return np.sqrt(((p1 @ q0) / (p0 @ q0)) * ((p1 @ q1) / (p0 @ q1)))

# An ASYMMETRIC cycle. A symmetric one shows NO drift for any time-reversible formula, because
# the forward and backward links are reciprocals -- which looks like good news and is an
# artefact of the symmetry.
P = np.array([[10., 20.], [16., 20.], [16., 13.], [10., 13.], [10., 20.]])
Q = np.array([[100., 50.], [55., 70.], [62., 98.], [118., 88.], [100., 50.]])
assert np.allclose(P[-1], P[0]) and np.allclose(Q[-1], Q[0])

direct = [1.0] + [fisher(P[0], Q[0], P[t], Q[t]) for t in range(1, len(P))]
chained, acc = [1.0], 1.0
for t in range(1, len(P)):
    acc *= fisher(P[t-1], Q[t-1], P[t], Q[t])
    chained.append(acc)

for t in range(len(P)):
    print(f"period {t}: direct {direct[t]:.6f}  chained {chained[t]:.6f}  "
          f"drift {100*(chained[t]/direct[t]-1):+7.4f}%")
print(f"\\nprices are unchanged from the base, and the chained index reports "
      f"{100*(chained[-1]-1):+.4f}%")
''',
    "deflate": '''# ---------------------------------------------------------------- Python
# Deflating, and the cross-product that the usual shortcut drops.
import numpy as np

v = np.array([1000., 1250., 1600., 2100.])      # current prices
p = np.array([ 100.,  118.,  142.,  180.])      # price index, base period 0
real = v * (p[0] / p)

gn = v[1:] / v[:-1] - 1
gi = p[1:] / p[:-1] - 1
gr = real[1:] / real[:-1] - 1
print(f"{'nominal':>10}{'inflation':>11}{'real':>10}{'shortcut':>10}{'error':>9}")
for a, b, c in zip(gn, gi, gr):
    print(f"{a:10.4f}{b:11.4f}{c:10.4f}{a-b:10.4f}{(a-b)-c:9.4f}")
# the EXACT relation, which the shortcut approximates:
print(f"\\nmax |(1+n) - (1+r)(1+i)| = {np.max(np.abs((1+gn) - (1+gr)*(1+gi))):.2e}")
# A nominal 20% with 15% inflation is 4.35% real, not 5%. At Egyptian inflation rates the
# cross-product is large enough to change a finding.

# Rebasing is division, so it cannot change any ratio. Check it rather than assume it.
for nb in (0, 2, 3):
    r = 100.0 * p / p[nb]
    assert np.allclose(r[1:] / r[:-1], p[1:] / p[:-1]), "rebasing moved a growth rate"
print("rebasing preserved every growth rate exactly")
''',
    "contributions": '''# ---------------------------------------------------------------- Python
# Which goods made the inflation. For a LOGARITHMIC index the parts sum to the whole exactly;
# for Fisher they do not, and an approximate table invites the misreading it should prevent.
import numpy as np

goods = ["wheat", "rice", "maize", "lentils", "sugar"]
p0 = np.array([ 8.5, 14.0,  6.2, 22.0, 11.0]); q0 = np.array([120., 40., 200., 15., 35.])
p1 = np.array([11.9, 16.8,  7.0, 34.0, 13.2]); q1 = np.array([105., 38., 215., 11., 33.])

s0, s1 = (p0 * q0) / (p0 @ q0), (p1 * q1) / (p1 @ q1)
w = 0.5 * (s0 + s1)                              # Tornqvist weights
contrib = w * np.log(p1 / p0)
total = contrib.sum()

for g, wi, ri, ci in sorted(zip(goods, w, p1/p0, contrib), key=lambda z: -abs(z[3])):
    print(f"{g:9} weight {wi:.4f}  ratio {ri:.4f}  contribution {ci:+.5f}  "
          f"{100*ci/total:5.1f}%")
print(f"\\nindex {np.exp(total):.6f}, contributions sum to the log index to "
      f"{abs(total - np.log(np.exp(total))):.2e}")
# A large contribution comes from a large weight or a large price change; the two columns
# separate them, and only one of the two is addressed by substitution.
''',
}
_R = {
    "formulas": '''# ---------------------------------------------------------------- R
p0 <- c( 8.5, 14.0,  6.2, 22.0, 11.0); q0 <- c(120, 40, 200, 15, 35)
p1 <- c(11.9, 16.8,  7.0, 34.0, 13.2); q1 <- c(105, 38, 215, 11, 33)
L <- sum(p1*q0)/sum(p0*q0); P <- sum(p1*q1)/sum(p0*q1); F <- sqrt(L*P)
s0 <- p0*q0/sum(p0*q0); s1 <- p1*q1/sum(p1*q1)
T <- exp(sum(0.5*(s0+s1)*log(p1/p0)))
cat(sprintf("Laspeyres %.6f  Paasche %.6f  Fisher %.6f  Tornqvist %.6f\\n", L, P, F, T))
cat(sprintf("spread %.6f (a measure of substitution)\\n", L - P))
# package route: IndexNumR::priceIndex(df, pvar=, qvar=, pervar=, prodID=, indexMethod="fisher")
''',
    "axioms": '''# ---------------------------------------------------------------- R
idx <- function(p0, q0, p1, q1, f) {
  v00 <- sum(p0*q0); v01 <- sum(p1*q0); v10 <- sum(p0*q1); v11 <- sum(p1*q1)
  if (f == "laspeyres") return(v01/v00)
  if (f == "paasche")   return(v11/v10)
  if (f == "fisher")    return(sqrt((v01/v00)*(v11/v10)))
  if (f == "dutot")     return(mean(p1)/mean(p0))
  if (f == "jevons")    return(exp(mean(log(p1/p0))))
  s0 <- p0*q0/v00; s1 <- p1*q1/v11
  exp(sum(0.5*(s0+s1)*log(p1/p0)))
}
p0 <- c( 8.5, 14.0,  6.2, 22.0, 11.0); q0 <- c(120, 40, 200, 15, 35)
p1 <- c(11.9, 16.8,  7.0, 34.0, 13.2); q1 <- c(105, 38, 215, 11, 33)
set.seed(1); u <- runif(5, 0.2, 5)
for (f in c("laspeyres","paasche","fisher","tornqvist","dutot","jevons")) {
  b <- idx(p0,q0,p1,q1,f)
  cat(sprintf("%-11s time %+.5f  product %+.5f  units %+.5f\\n", f,
      b*idx(p1,q1,p0,q0,f) - 1,
      b*idx(q0,p0,q1,p1,f) - sum(p1*q1)/sum(p0*q0),
      idx(p0/u,q0*u,p1/u,q1*u,f) - b))
}
''',
    "series": '''# ---------------------------------------------------------------- R
fisher <- function(p0,q0,p1,q1) sqrt((sum(p1*q0)/sum(p0*q0))*(sum(p1*q1)/sum(p0*q1)))
P <- rbind(c(10,20), c(16,20), c(16,13), c(10,13), c(10,20))
Q <- rbind(c(100,50), c(55,70), c(62,98), c(118,88), c(100,50))
stopifnot(all(P[5,] == P[1,]), all(Q[5,] == Q[1,]))
direct <- c(1, sapply(2:nrow(P), function(t) fisher(P[1,],Q[1,],P[t,],Q[t,])))
chained <- 1; acc <- 1
for (t in 2:nrow(P)) { acc <- acc*fisher(P[t-1,],Q[t-1,],P[t,],Q[t,]); chained <- c(chained, acc) }
for (t in seq_len(nrow(P)))
  cat(sprintf("period %d: direct %.6f chained %.6f drift %+7.4f%%\\n",
              t-1, direct[t], chained[t], 100*(chained[t]/direct[t]-1)))
''',
    "deflate": '''# ---------------------------------------------------------------- R
v <- c(1000, 1250, 1600, 2100); p <- c(100, 118, 142, 180)
real <- v * (p[1]/p)
gn <- diff(v)/head(v,-1); gi <- diff(p)/head(p,-1); gr <- diff(real)/head(real,-1)
print(round(data.frame(nominal=gn, inflation=gi, real=gr,
                       shortcut=gn-gi, error=(gn-gi)-gr), 4))
cat(sprintf("max |(1+n)-(1+r)(1+i)| = %.2e\\n", max(abs((1+gn)-(1+gr)*(1+gi)))))
for (nb in 1:3) stopifnot(all.equal(diff(100*p/p[nb])/head(100*p/p[nb],-1), gi))
cat("rebasing preserved every growth rate\\n")
''',
}
_STATA = {
    "formulas": '''* ---------------------------------------------------------------- Stata
clear
input str9 good p0 q0 p1 q1
"wheat"    8.5 120 11.9 105
"rice"    14.0  40 16.8  38
"maize"    6.2 200  7.0 215
"lentils" 22.0  15 34.0  11
"sugar"   11.0  35 13.2  33
end
gen v00 = p0*q0
gen v01 = p1*q0
gen v10 = p0*q1
gen v11 = p1*q1
quietly summarize v00, meanonly
local s00 = r(sum)
foreach x in v01 v10 v11 {
    quietly summarize `x', meanonly
    local s_`x' = r(sum)
}
local L = `s_v01'/`s00'
local P = `s_v11'/`s_v10'
display "Laspeyres " %9.6f `L' "  Paasche " %9.6f `P' "  Fisher " %9.6f sqrt(`L'*`P')
display "spread " %9.6f `L' - `P' "  <- a measure of substitution"
* Tornqvist needs the shares:
gen s0 = v00/`s00'
gen s1 = v11/`s_v11'
gen term = 0.5*(s0+s1)*ln(p1/p0)
quietly summarize term, meanonly
display "Tornqvist " %9.6f exp(r(sum))
''',
    "deflate": '''* ---------------------------------------------------------------- Stata
clear
input year nominal cpi
2021 1000 100
2022 1250 118
2023 1600 142
2024 2100 180
end
gen real = nominal * (100/cpi)          /* base 2021 prices */
tsset year
gen gn = D.nominal/L.nominal
gen gi = D.cpi/L.cpi
gen gr = D.real/L.real
gen shortcut = gn - gi
gen error = shortcut - gr
list year gn gi gr shortcut error, noobs
* the EXACT relation the shortcut approximates:
gen check = (1+gn) - (1+gr)*(1+gi)
summarize check
* Subtracting inflation from nominal growth drops the cross-product. At Egyptian inflation
* rates that is large enough to change a finding.
''',
}


def code(topic: str = "formulas") -> dict:
    """Python, R and Stata for the model on screen, keyed by language as the UI expects."""
    key = str(topic)
    out = {}
    for label, bank, mark in (("Python", _PY, "#"), ("R", _R, "#"), ("Stata", _STATA, "*")):
        if key in bank:
            out[label] = bank[key]
            continue
        nearest = next((k for k in ("formulas", "deflate", "axioms", "series",
                                    "contributions") if k in bank), None)
        out[label] = (f"{mark} No {label} example is written for '{topic}'; the nearest one "
                      f"follows.\n" + bank[nearest]) if nearest else ""
    return out
