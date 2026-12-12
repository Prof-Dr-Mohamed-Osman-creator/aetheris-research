# ==========================================
# Aetheris Research - v2.0.1 methodology, references, interpretation and code
# ==========================================
"""Reporting for inventory, queueing and decision analysis."""
from __future__ import annotations

import numpy as np

REFS = {
    "harris": "Harris, F. W. (1913). How many parts to make at once. Factory, The Magazine of Management, "
              "10(2), 135–136, 152.",
    "wilson": "Wilson, R. H. (1934). A scientific routine for stock control. Harvard Business Review, "
              "13(1), 116–128.",
    "hadley": "Hadley, G. & Whitin, T. M. (1963). Analysis of Inventory Systems. Prentice-Hall.",
    "silver": "Silver, E. A., Pyke, D. F. & Thomas, D. J. (2017). Inventory and Production Management in "
              "Supply Chains (4th ed.). CRC Press.",
    "zipkin": "Zipkin, P. H. (2000). Foundations of Inventory Management. McGraw-Hill.",
    "nahmias": "Nahmias, S. & Olsen, T. L. (2015). Production and Operations Analysis (7th ed.). Waveland.",
    "arrow": "Arrow, K. J., Harris, T. & Marschak, J. (1951). Optimal inventory policy. Econometrica, "
             "19(3), 250–272.",
    "scarf": "Scarf, H. (1960). The optimality of (s, S) policies in the dynamic inventory problem. In "
             "K. J. Arrow, S. Karlin & P. Suppes (Eds.), Mathematical Methods in the Social Sciences "
             "(pp. 196–202). Stanford University Press.",
    "edgeworth": "Edgeworth, F. Y. (1888). The mathematical theory of banking. Journal of the Royal "
                 "Statistical Society, 51(1), 113–127.",
    "porteus": "Porteus, E. L. (2002). Foundations of Stochastic Inventory Theory. Stanford University "
               "Press.",
    "pareto": "Pareto, V. (1896). Cours d'Économie Politique. F. Rouge.",
    "dickie": "Dickie, H. F. (1951). ABC inventory analysis shoots for dollars. Factory Management and "
              "Maintenance, 109(7), 92–94.",
    "erlang": "Erlang, A. K. (1917). Solution of some problems in the theory of probabilities of "
              "significance in automatic telephone exchanges. Post Office Electrical Engineers' Journal, "
              "10, 189–197.",
    "little": "Little, J. D. C. (1961). A proof for the queuing formula: L = λW. Operations Research, "
              "9(3), 383–387.",
    "kendall": "Kendall, D. G. (1953). Stochastic processes occurring in the theory of queues. Annals of "
               "Mathematical Statistics, 24(3), 338–354.",
    "pollaczek": "Pollaczek, F. (1930). Über eine Aufgabe der Wahrscheinlichkeitstheorie. Mathematische "
                 "Zeitschrift, 32, 64–100, 729–750.",
    "khinchine": "Khinchine, A. Y. (1932). Mathematical theory of a stationary queue. Matematicheskii "
                 "Sbornik, 39(4), 73–84.",
    "cobham": "Cobham, A. (1954). Priority assignment in waiting line problems. Operations Research, "
              "2(1), 70–76.",
    "gross": "Gross, D., Shortle, J. F., Thompson, J. M. & Harris, C. M. (2008). Fundamentals of Queueing "
             "Theory (4th ed.). Wiley.",
    "kleinrock": "Kleinrock, L. (1975). Queueing Systems, Volume 1: Theory. Wiley.",
    "hillier_q": "Hillier, F. S. & Lieberman, G. J. (2021). Introduction to Operations Research (11th "
                 "ed.). McGraw-Hill.",
    "taha_q": "Taha, H. A. (2017). Operations Research: An Introduction (10th ed.). Pearson.",
    "wald": "Wald, A. (1950). Statistical Decision Functions. Wiley.",
    "hurwicz": "Hurwicz, L. (1951). Optimality Criteria for Decision Making under Ignorance. Cowles "
               "Commission Discussion Paper, Statistics 370.",
    "savage": "Savage, L. J. (1951). The theory of statistical decision. Journal of the American "
              "Statistical Association, 46(253), 55–67.",
    "laplace": "Laplace, P. S. (1812). Théorie Analytique des Probabilités. Courcier.",
    "luce": "Luce, R. D. & Raiffa, H. (1957). Games and Decisions: Introduction and Critical Survey. Wiley.",
    "raiffa": "Raiffa, H. (1968). Decision Analysis: Introductory Lectures on Choices under Uncertainty. "
              "Addison-Wesley.",
    "raiffa_s": "Raiffa, H. & Schlaifer, R. (1961). Applied Statistical Decision Theory. Harvard Business "
                "School.",
    "howard": "Howard, R. A. (1966). Information value theory. IEEE Transactions on Systems Science and "
              "Cybernetics, 2(1), 22–26.",
    "vnm": "von Neumann, J. & Morgenstern, O. (1944). Theory of Games and Economic Behavior. Princeton "
           "University Press.",
    "pratt": "Pratt, J. W. (1964). Risk aversion in the small and in the large. Econometrica, 32(1–2), "
             "122–136.",
    "arrow_risk": "Arrow, K. J. (1965). Aspects of the Theory of Risk-Bearing. Yrjö Jahnsson Foundation.",
    "markowitz": "Markowitz, H. (1952). Portfolio selection. Journal of Finance, 7(1), 77–91.",
    "roy": "Roy, A. D. (1952). Safety first and the holding of assets. Econometrica, 20(3), 431–449.",
    "telser": "Telser, L. G. (1955). Safety first and hedging. Review of Economic Studies, 23(1), 1–16.",
    "hazell_motad": "Hazell, P. B. R. (1971). A linear alternative to quadratic and semivariance "
                    "programming for farm planning under uncertainty. American Journal of Agricultural "
                    "Economics, 53(1), 53–62.",
    "tauer": "Tauer, L. W. (1983). Target MOTAD. American Journal of Agricultural Economics, 65(3), "
             "606–610.",
    "hazell_norton": "Hazell, P. B. R. & Norton, R. D. (1986). Mathematical Programming for Economic "
                     "Analysis in Agriculture. Macmillan.",
    "hadar": "Hadar, J. & Russell, W. R. (1969). Rules for ordering uncertain prospects. American "
             "Economic Review, 59(1), 25–34.",
    "hanoch": "Hanoch, G. & Levy, H. (1969). The efficiency analysis of choices involving risk. Review of "
              "Economic Studies, 36(3), 335–346.",
    "anderson": "Anderson, J. R., Dillon, J. L. & Hardaker, J. B. (1977). Agricultural Decision Analysis. "
                "Iowa State University Press.",
    "hardaker": "Hardaker, J. B., Lien, G., Anderson, J. R. & Huirne, R. B. M. (2015). Coping with Risk in "
                "Agriculture (3rd ed.). CABI.",
    "metropolis": "Metropolis, N. & Ulam, S. (1949). The Monte Carlo method. Journal of the American "
                  "Statistical Association, 44(247), 335–341.",
    "law": "Law, A. M. & Kelton, W. D. (2015). Simulation Modeling and Analysis (5th ed.). McGraw-Hill.",
}


def methodology(topic: str, lang: str = "en", **kw) -> tuple[str, list]:
    """The first parameter is named `topic`, not `kind`, so a reporter below may take a `kind` of
    its own (a dynamic-programming variant, a location model) without colliding with it. That
    collision is silent in the worst way: Streamlit's guard turns the TypeError into a warning and
    the page renders empty.
    """
    return {"eoq": _eoq, "stochastic_inv": _sinv, "newsvendor": _news, "abc": _abc,
            "queue": _queue, "uncertainty": _unc, "risk": _risk, "tree": _tree,
            "information": _info, "utility": _util, "efficiency": _eff,
            "simulation": _sim}[topic](lang, **kw)


def _n(x) -> str:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    if not np.isfinite(x):
        return "∞" if x > 0 else "−∞"
    return str(int(round(x))) if abs(x - round(x)) < 1e-9 else f"{x:,.4g}"


# --------------------------------------------------------------------------------------------- inventory
def _eoq(lang, model="EOQ", Q=0.0, D=0.0, S=0.0, H=0.0, total=0.0, discount=False, multi=False,
         theta=None, **kw):
    en = (f"The order quantity was set by the {model} model on an annual demand of {_n(D)}, an ordering "
          f"cost of {_n(S)} and a holding cost of {_n(H)} per unit per period, giving Q* = {_n(Q)} and a "
          f"total of {_n(total)}. "
          "The model balances two costs that move in opposite directions: ordering often is expensive in "
          "order costs, ordering rarely is expensive in holding, and the optimum is where the two are "
          "equal — which is also the quickest way to check the arithmetic. "
          "Its assumptions should be stated with the answer, because they are what limits it: demand is "
          "taken as known and steady, the lead time as fixed, and the whole order as arriving at once. "
          + ("A quantity discount makes the cost curve discontinuous, so a single formula cannot answer "
             "it: the best feasible quantity in every price band was evaluated and compared, since a band "
             "whose unconstrained optimum lies outside it can never be best. " if discount else "")
          + (f"Several items share one limited resource, so a Lagrange multiplier θ = {_n(theta)} was "
             "found by bisection and added to every item's holding cost until the limit was met. θ is the "
             "shadow price of that resource in exactly the sense it has in a linear programme. "
             if multi else "")
          + "The cost curve is flat near the optimum — ordering half or double the optimal quantity raises "
            "the relevant cost by only a quarter — so a convenient round quantity close to Q* costs very "
            "little, and the practical recommendation is usually such a number rather than the formula's "
            "exact value.")
    ar = (f"حُدِّدت كمية الطلب بأنموذج {model} على طلبٍ سنوي قدره {_n(D)}، وتكلفة طلبٍ {_n(S)}، وتكلفة "
          f"تخزين {_n(H)} للوحدة في الفترة، فبلغت الكمية المثلى {_n(Q)} والتكلفة الكلية {_n(total)}. "
          "ويوازن الأنموذج بين تكلفتين تتحركان في اتجاهين متعاكسين: فتكرار الطلب مكلفٌ في تكاليف الطلب، "
          "وتقليله مكلفٌ في التخزين، والحل الأمثل حيث تتساوى التكلفتان — وهو أسرع تحقّقٍ من الحساب. "
          "وينبغي أن تُذكر افتراضاته مع الجواب لأنها حدوده: فالطلب يُفترض معلوماً ومنتظماً، وفترة التوريد "
          "ثابتة، والكمية تَرِد كاملةً في مرة واحدة. "
          + ("وخصم الكمية يجعل منحنى التكلفة غير متصل، فلا تُجيب عنه صيغةٌ واحدة: فقُدِّرت أفضل كمية ممكنة "
             "في كل نطاق سعري وقُورنت، لأن النطاق الذي يقع حلّه غير المقيَّد خارجه لا يكون أمثل أبداً. "
             if discount else "")
          + (f"وتتقاسم عدة أصناف مورداً محدوداً واحداً، فاستُخرج مضاعف لاجرانج θ = {_n(theta)} بالتنصيف "
             "وأُضيف إلى تكلفة تخزين كل صنف حتى استُوفي القيد. وθ هو السعر الظلي لذلك المورد بالمعنى نفسه "
             "الذي له في البرمجة الخطية. " if multi else "")
          + "ومنحنى التكلفة مسطَّح قرب الحل الأمثل — فطلب نصف الكمية المثلى أو ضعفها يرفع التكلفة ذات الصلة "
            "بالربع فقط — فالكمية المستديرة المريحة القريبة من Q* تكلّف القليل جداً، والتوصية العملية عادةً "
            "رقمٌ كهذا لا القيمة الدقيقة التي تعطيها الصيغة.")
    keys = ["harris", "wilson", "hadley", "silver", "nahmias", "hillier_q", "taha_q"]
    if multi:
        keys.append("zipkin")
    return (ar if lang == "ar" else en), [REFS[k] for k in keys]


def _sinv(lang, service=0.95, z=0.0, ss=0.0, rop=0.0, sigma=0.0, lead_variable=False, **kw):
    en = (f"Demand over the lead time was treated as normal, so a cycle service level of "
          f"{100 * service:.1f}% needs z = {_n(z)} and a safety stock of {_n(ss)}, giving a reorder point "
          f"of {_n(rop)} against a standard deviation over the lead time of {_n(sigma)}. "
          + ("The lead time is itself variable, so the two sources of variation were combined as "
             "σ_L = √(L·σ_d² + d̄²·σ_L²); omitting the second term is the commonest way a reorder point "
             "comes out too low. " if lead_variable else "")
          + "The measure reported is the cycle service level — the probability of getting through one lead "
            "time without a stockout — and not the fill rate, which is the fraction of demand met from "
            "stock and is always higher. Which of the two a service agreement refers to should be settled "
            "before a number is promised, because they can differ by several percentage points. "
            "Safety stock rises with the square root of the lead time but with the z value, which climbs "
            "steeply near the top: the last few percentage points of availability cost far more than the "
            "first, and the chart of the two makes that trade-off explicit.")
    ar = (f"عُومل الطلب خلال فترة التوريد توزيعاً اعتدالياً، فمستوى خدمة الدورة "
          f"{100 * service:.1f}% يستلزم z = {_n(z)} ومخزون أمان {_n(ss)}، فتكون نقطة إعادة الطلب "
          f"{_n(rop)} في مقابل انحراف معياري خلال فترة التوريد قدره {_n(sigma)}. "
          + ("وفترة التوريد نفسها متغيّرة، فجُمع مصدرا التغيّر بالصيغة σ_L = √(L·σ_d² + d̄²·σ_L²)؛ "
             "وإسقاط الحد الثاني أشيع ما يجعل نقطة إعادة الطلب أدنى من اللازم. " if lead_variable else "")
          + "والمقياس المعروض هو مستوى خدمة الدورة — احتمال اجتياز فترة توريد واحدة دون نفاد — لا معدّل "
            "التلبية، وهو نسبة الطلب الملبَّى من المخزون وهو أعلى دائماً. وينبغي تحديد أيّ المقياسين "
            "يقصده اتفاق الخدمة قبل الوعد برقم، لأن الفرق بينهما قد يبلغ عدة نقاط مئوية. "
            "ويزيد مخزون الأمان بجذر فترة التوريد، لكنه يزيد بقيمة z التي ترتفع ارتفاعاً حاداً قرب القمة: "
            "فالنقاط المئوية الأخيرة من التوافر تكلّف أكثر من الأولى بكثير، ويُظهر الرسم هذه المفاضلة "
            "صريحةً.")
    return (ar if lang == "ar" else en), [REFS[k] for k in ("hadley", "silver", "zipkin", "nahmias",
                                                            "arrow", "scarf")]


def _news(lang, Q=0.0, co=0.0, cu=0.0, ratio=0.0, discrete=False, **kw):
    en = (f"A single order covers one selling period, so the newsvendor model applies: the cost of one "
          f"unit too many is {_n(co)} and of one too few {_n(cu)}, giving a critical ratio of "
          f"Cᵤ/(Cₒ + Cᵤ) = {_n(ratio)} and an order of {_n(Q)}. "
          "The order covers that quantile of the demand distribution, which is the whole content of the "
          "model: what matters is the *ratio* of the two mistakes and not their size, so doubling both "
          "leaves the order unchanged. Where running out is the expensive error the order sits well above "
          "mean demand, and where leftover stock is, well below it — ordering the mean is right only when "
          "the two costs happen to be equal. "
          + ("Demand is discrete, so the rule was applied to the cumulative distribution: keep adding a "
             "unit while the probability of selling it exceeds the critical ratio. The expected profit of "
             "every candidate order was also computed directly, which confirms the answer. "
             if discrete else
             "The answer was confirmed against a direct search over the order quantity. ")
          + "The model assumes one period with no second chance to reorder and no salvage beyond the "
            "stated value; a product that can be reordered mid-season, or held to the next, needs a "
            "multi-period model instead.")
    ar = (f"يغطّي الطلبُ الواحد فترة بيعٍ واحدة، فينطبق أنموذج بائع الصحف: تكلفة الوحدة الزائدة "
          f"{_n(co)} وتكلفة الوحدة الناقصة {_n(cu)}، فتكون النسبة الحرجة Cᵤ/(Cₒ + Cᵤ) = {_n(ratio)} "
          f"والكمية المطلوبة {_n(Q)}. "
          "وتغطّي الكمية ذلك المئين من توزيع الطلب، وهذا كل مضمون الأنموذج: فالمهم نسبةُ الخطأين لا "
          "حجمهما، فمضاعفتهما معاً لا تغيّر الكمية. وحيث يكون النفاد هو الخطأ المكلف تقع الكمية فوق "
          "متوسط الطلب بكثير، وحيث يكون الفائض هو المكلف تقع تحته — وطلبُ المتوسط صحيحٌ فقط إذا تساوت "
          "التكلفتان. "
          + ("والطلب متقطع، فطُبِّقت القاعدة على التوزيع التراكمي: تُضاف وحدة ما دام احتمال بيعها يفوق "
             "النسبة الحرجة. وحُسب الربح المتوقع لكل كمية مرشَّحة حساباً مباشراً، فأكّد الجواب. "
             if discrete else "وتحقّق الجواب في مقابل بحثٍ مباشر على كمية الطلب. ")
          + "ويفترض الأنموذج فترةً واحدة بلا فرصةٍ ثانية لإعادة الطلب ولا قيمة تخلّصٍ غير المذكورة؛ "
            "والسلعة التي يمكن إعادة طلبها في منتصف الموسم أو الاحتفاظ بها للموسم التالي تحتاج أنموذجاً "
            "متعدد الفترات.")
    return (ar if lang == "ar" else en), [REFS[k] for k in ("edgeworth", "arrow", "porteus", "silver",
                                                            "nahmias")]


def _abc(lang, n_items=0, a_items=0, a_value=0.0, ved=False, **kw):
    en = (f"The {n_items} items were classified by annual value. The top {a_items} of them — "
          f"{100 * a_items / max(n_items, 1):.1f}% — carry {100 * a_value:.1f}% of the value, which is the "
          "Pareto pattern the method exists to exploit: class A is worth counting often and ordering "
          "carefully, class C a simple rule and little attention. The cuts are a management convention "
          "rather than a property of the data, and they are reported so that they can be argued with. "
          + ("A criticality rating was also supplied, so the VED cross-classification is reported: a "
             "cheap item can still halt production, and an ABC analysis on its own would put it in class "
             "C and leave it unmanaged. The two classifications together are what the stock policy should "
             "follow. " if ved else ""))
    ar = (f"صُنِّفت الأصناف الـ{n_items} بقيمتها السنوية. فأعلى {a_items} منها — "
          f"{100 * a_items / max(n_items, 1):.1f}% — تحمل {100 * a_value:.1f}% من القيمة، وهو نمط باريتو "
          "الذي وُجدت الطريقة لاستغلاله: فالفئة A تستحق الجرد المتكرر والطلب المدروس، والفئة C قاعدةً "
          "بسيطة وقليلاً من الاهتمام. والحدود الفاصلة اصطلاحٌ إداري لا خاصية في البيانات، وتُعرض حتى "
          "يمكن مناقشتها. "
          + ("وقُدِّم كذلك تصنيف الأهمية، فيُعرض التصنيف المتقاطع VED: فالصنف الرخيص قد يوقف الإنتاج، "
             "وتحليل ABC وحده يضعه في الفئة C فيتركه بلا إدارة. والتصنيفان معاً هما ما ينبغي أن تتبعه "
             "سياسة المخزون. " if ved else ""))
    return (ar if lang == "ar" else en), [REFS[k] for k in ("pareto", "dickie", "silver", "nahmias")]


# --------------------------------------------------------------------------------------------- queueing
def _queue(lang, model="M/M/1", lam=0.0, mu=0.0, c=1, rho=0.0, L=0.0, Lq=0.0, W=0.0, Wq=0.0,
           simulated=False, cost=False, servers_chosen=None, loss=None, cv=None, **kw):
    en = (f"The waiting line was modelled as {model} in Kendall's notation, with an arrival rate of "
          f"{_n(lam)} and a service rate of {_n(mu)} per server across {c} server(s). The system is "
          f"{100 * rho:.2f}% utilised, holds {_n(L)} customers of whom {_n(Lq)} are waiting, and a "
          f"customer spends {_n(W)} in the system of which {_n(Wq)} is spent waiting. Little's law "
          "L = λW holds by construction and was checked, which is the strongest single test of a set of "
          "queueing formulas because it holds whatever the distributions are. "
          "The relation between load and queue is not linear: the queue is proportional to 1/(1 − ρ), so "
          "a system planned at 90% utilisation holds roughly twice the queue of one at 80% and will "
          "deteriorate sharply if demand rises a little. Capacity decisions should be read off that curve "
          "rather than from a target utilisation. "
          + (f"Service time variability was taken into account through the Pollaczek-Khinchine formula "
             f"with a coefficient of variation of {_n(cv)}: the queue is proportional to (1 + C²), so "
             "reducing the variability of service does as much as reducing its mean, and is often "
             "cheaper. " if cv is not None else "")
          + (f"The system turns away {100 * loss:.3f}% of arrivals because it is full, so the throughput "
             "is below the arrival rate and the lost business is what justifies more capacity. "
             if loss is not None else "")
          + ("The analytic results were checked against a discrete-event simulation of the same system, "
             "which also gives what the formulas cannot: the distribution of the wait rather than its "
             "mean. The median wait is well below the mean because the distribution is skewed, so a "
             "service standard written on the average will be missed more often than the average "
             "suggests. " if simulated else "")
          + (f"The number of servers was chosen by minimising the total of waiting cost and service cost, "
             f"which gives {servers_chosen}. The optimum sits at a utilisation well below what intuition "
             "suggests, because the waiting cost rises faster than linearly as the last of the capacity "
             "is used up. " if servers_chosen is not None else ""))
    ar = (f"نُمذج صفُّ الانتظار على الصورة {model} بترميز كندال، بمعدل وصول {_n(lam)} ومعدل خدمة "
          f"{_n(mu)} لكل منفذ على {c} منفذاً. ونسبة استخدام النظام {100 * rho:.2f}%، وفيه {_n(L)} عميلاً "
          f"منهم {_n(Lq)} في الانتظار، ويمضي العميل {_n(W)} في النظام منها {_n(Wq)} انتظاراً. وقانون "
          "ليتل L = λW متحققٌ بالبناء وقد فُحص، وهو أقوى اختبارٍ منفرد لصيغ صفوف الانتظار لأنه يصحّ أيّاً "
          "كانت التوزيعات. "
          "والعلاقة بين الحمل والصف ليست خطية: فالصف يتناسب مع 1/(1 − ρ)، فالنظام المخطَّط على نسبة "
          "استخدام 90% يحمل نحو ضعف صفِّ النظام المخطَّط على 80%، ويتدهور تدهوراً حاداً إذا زاد الطلب "
          "قليلاً. وينبغي أن تُقرأ قرارات الطاقة من هذا المنحنى لا من نسبة استخدام مستهدفة. "
          + (f"وأُخذ تغيّر زمن الخدمة في الحساب بصيغة بولاتشيك-خينتشين بمعامل اختلاف {_n(cv)}: فالصف "
             "يتناسب مع (1 + C²)، فتقليل تغيّر الخدمة يفعل ما يفعله تقليل متوسطها، وهو أرخص في الغالب. "
             if cv is not None else "")
          + (f"ويردّ النظام {100 * loss:.3f}% من الوافدين لأنه ممتلئ، فالإنتاجية أدنى من معدل الوصول، "
             "والأعمال الضائعة هي ما يبرّر زيادة الطاقة. " if loss is not None else "")
          + ("وفُحصت النتائج التحليلية في مقابل محاكاة أحداثٍ متقطعة للنظام نفسه، وهي تعطي كذلك ما لا "
             "تعطيه الصيغ: توزيع زمن الانتظار لا متوسطه. ووسيط الانتظار أدنى من متوسطه بكثير لأن التوزيع "
             "ملتوٍ، فمعيار الخدمة المكتوب على المتوسط يُخلَف أكثر مما يوحي المتوسط. " if simulated else "")
          + (f"واختير عدد المنافذ بتصغير مجموع تكلفة الانتظار وتكلفة الخدمة، فكان {servers_chosen}. "
             "ويقع الحل الأمثل عند نسبة استخدام أدنى بكثير مما يوحي الحدس، لأن تكلفة الانتظار ترتفع "
             "ارتفاعاً أسرع من الخطّي عند استنفاد آخر الطاقة. " if servers_chosen is not None else ""))
    keys = ["erlang", "kendall", "little", "gross", "kleinrock", "hillier_q", "taha_q"]
    if cv is not None:
        keys += ["pollaczek", "khinchine"]
    if simulated:
        keys += ["law"]
    return (ar if lang == "ar" else en), [REFS[k] for k in dict.fromkeys(keys)]


# --------------------------------------------------------------------------------------------- decision
def _unc(lang, n_actions=0, n_states=0, picks=(), agree=False, alpha=0.5, dominated=(), **kw):
    en = (f"With {n_actions} actions and {n_states} states but no probabilities over the states, the "
          "problem is one of decision under uncertainty rather than risk, and five criteria were applied: "
          "Wald's maximin, maximax, Hurwicz's weighted combination of the two with α = "
          f"{alpha:g}, Laplace's equal-probability rule, and Savage's minimax regret. "
          + (f"They all choose {picks[0]}, which is a strong result: the decision does not depend on how "
             "pessimistic the decision maker is. " if agree and len(picks) else
             f"They choose {', '.join(map(str, picks))} — they disagree, which is the honest content of "
             "the analysis. The criteria encode different attitudes to not knowing rather than different "
             "estimates of one quantity, so the spread is what should be reported and the choice among "
             "them is a judgement about the decision maker, not a calculation. ")
          + (f"{', '.join(map(str, dominated))} are dominated and were identified before any criterion "
             "was applied: some other action is at least as good in every state, so no criterion that "
             "respects the payoffs would choose them. " if len(dominated) else "")
          + "The point at which the Hurwicz criterion changes its recommendation as α moves from total "
            "pessimism to total optimism is reported, because it says how firmly the choice rests on the "
            "decision maker's outlook.")
    ar = (f"بوجود {n_actions} بديلاً و{n_states} حالة طبيعة دون احتمالات لها، تكون المسألة قراراً في ظل "
          "عدم التأكد لا في ظل المخاطرة، فطُبِّقت خمسة محكّات: ماكسيمين لوالد، وماكسيماكس، ومحك هورويتز "
          f"الذي يوازن بينهما بمعامل α = {alpha:g}، وقاعدة لابلاس بتساوي الاحتمالات، وأدنى ندمٍ أعظم "
          "لسافاج. "
          + (f"وكلها تختار {picks[0]}، وهذه نتيجة قوية: فالقرار لا يتوقف على مدى تشاؤم متخذه. "
             if agree and len(picks) else
             f"وتختار {'، و'.join(map(str, picks))} — فهي مختلفة، وهذا هو المضمون الصادق للتحليل. "
             "فالمحكّات تجسّد مواقف مختلفة من عدم المعرفة لا تقديرات مختلفة لكمية واحدة، فينبغي أن "
             "يُعرض هذا التباين، والاختيار بينها حكمٌ على متخذ القرار لا حساب. ")
          + (f"و{'، و'.join(map(str, dominated))} مُهيمَنٌ عليها وحُدِّدت قبل تطبيق أي محك: فثمة بديل آخر "
             "لا يقلّ عنها في كل حالة، فلا يختارها محكٌّ يحترم العوائد. " if len(dominated) else "")
          + "وتُعرض النقطة التي يغيّر عندها محك هورويتز توصيته إذ يتحرك α من التشاؤم التام إلى التفاؤل "
            "التام، لأنها تبيّن مدى رسوخ الاختيار على نظرة متخذ القرار.")
    return (ar if lang == "ar" else en), [REFS[k] for k in ("wald", "hurwicz", "savage", "laplace",
                                                            "luce", "taha_q")]


def _risk(lang, chooses=None, ev=0.0, evpi=0.0, ev_pi=0.0, **kw):
    en = (f"With a probability attached to each state the expected value of every action was computed, "
          f"and {chooses} is best at {_n(ev)}. The expected opportunity loss was computed alongside it; "
          "the two always select the same action, which is a useful check. "
          f"Knowing the state in advance each time would be worth {_n(ev_pi)}, so perfect information is "
          f"worth {_n(evpi)} — EVPI. That figure is the ceiling on what any forecast, survey or trial "
          "could be worth, so a price above it can be declined without further analysis, and it equals "
          "the expected regret of the chosen action. "
          "The standard deviation of each action's payoff is reported beside its expected value, because "
          "expected value alone is the right criterion only for a decision maker indifferent to risk, or "
          "for a decision small and repeated enough that the average is what is experienced. A single "
          "large decision is neither.")
    ar = (f"بإلحاق احتمالٍ بكل حالة حُسبت القيمة المتوقعة لكل بديل، وأفضلها {chooses} بقيمة {_n(ev)}. "
          "وحُسبت الخسارة الفرصية المتوقعة إلى جانبها؛ والمقياسان يختاران البديل نفسه دائماً، وهو تحقّقٌ "
          "مفيد. "
          f"ومعرفة الحالة مقدماً في كل مرة تساوي {_n(ev_pi)}، فتكون قيمة المعلومات الكاملة {_n(evpi)} — "
          "وهي EVPI. وهذا الرقم هو الحدّ الأعلى لما يمكن أن يستحقه أي تنبؤ أو مسحٍ أو تجربة، فيُرفض "
          "السعر الذي يفوقه دون تحليلٍ إضافي، وهو يساوي الندم المتوقع للبديل المختار. "
          "ويُعرض الانحراف المعياري لعوائد كل بديل إلى جانب قيمته المتوقعة، لأن القيمة المتوقعة وحدها "
          "محكٌّ صحيح فقط لمتخذ قرارٍ محايد تجاه المخاطرة، أو لقرارٍ صغيرٍ متكررٍ بما يكفي ليكون المتوسط "
          "هو ما يُعاش فعلاً. والقرار الكبير المنفرد ليس واحداً منهما.")
    return (ar if lang == "ar" else en), [REFS[k] for k in ("raiffa", "savage", "luce", "howard",
                                                            "anderson", "hardaker")]


def _tree(lang, value=0.0, first=None, nodes=0, enumerated=False, **kw):
    en = (f"The decision was laid out as a tree of {nodes} nodes and solved by backward induction: a "
          "chance node takes the expected value of its branches, a decision node the best of them. "
          f"The tree is worth {_n(value)} and the first choice is {first}. "
          "Working backwards is what makes the problem solvable, because the right choice at an early "
          "decision depends on what will be chosen later — so the later choices must be settled first. "
          "A decision tree is also the right form whenever information arrives between decisions: the "
          "value of waiting to see before committing is exactly what the tree computes and what a single "
          "expected-value calculation cannot. "
          + ("Every pure strategy was also enumerated and its expected value computed directly, which "
             "confirms the rolled-back answer. Enumeration is exponential in the number of decisions and "
             "no way to solve a real tree, which is the point of backward induction. "
             if enumerated else ""))
    ar = (f"صِيغ القرار شجرةً من {nodes} عقدة وحُلّ بالاستقراء العكسي: فعقدة الاحتمال تأخذ القيمة المتوقعة "
          f"لفروعها، وعقدة القرار تأخذ أفضلها. وقيمة الشجرة {_n(value)} والقرار الأول {first}. "
          "والعمل رجوعاً هو ما يجعل المسألة قابلة للحل، لأن الاختيار الصحيح عند قرارٍ مبكر يتوقف على ما "
          "سيُختار لاحقاً — فيلزم حسم القرارات المتأخرة أولاً. "
          "وشجرة القرار هي الصورة الصحيحة كذلك كلما وصلت معلومات بين القرارات: فقيمة الانتظار للرؤية قبل "
          "الالتزام هي بالضبط ما تحسبه الشجرة وما لا يحسبه حسابُ قيمةٍ متوقعةٍ واحد. "
          + ("وحُصرت كل الاستراتيجيات الصريحة وحُسبت قيمتها المتوقعة حساباً مباشراً، فأكّدت جواب الاستقراء "
             "العكسي. والحصر ينمو نمواً أُسّياً بعدد القرارات ولا يصلح لحل شجرةٍ حقيقية، وهذا هو مبرّر "
             "الاستقراء العكسي. " if enumerated else ""))
    return (ar if lang == "ar" else en), [REFS[k] for k in ("raiffa", "raiffa_s", "howard", "luce",
                                                            "anderson")]


def _info(lang, evsi=0.0, evpi=0.0, efficiency=0.0, cost=0.0, worth=False, **kw):
    en = (f"The prior probabilities were revised by Bayes' theorem on each possible reading of the signal, "
          "the best action under each posterior identified, and the results weighted by how often each "
          f"reading occurs. The signal is worth {_n(evsi)} — EVSI — against a ceiling of {_n(evpi)} from "
          f"perfect information, an efficiency of {100 * efficiency:.1f}%. "
          + (f"At a cost of {_n(cost)} it is worth buying. " if worth else
             f"At a cost of {_n(cost)} it is not worth buying: it would gain less than it costs. ")
          + "An imperfect signal is always worth strictly less than perfect information and is often worth "
            "far less, because a forecast changes the decision only when it would change the action. That "
            "is why the efficiency figure matters more than the raw value: a low efficiency means either "
            "the signal is weak or the decision is simply not very sensitive to the state, and the two "
            "call for quite different responses.")
    ar = (f"نُقِّحت الاحتمالات القبلية بمبرهنة بيز على كل قراءةٍ ممكنة للإشارة، وحُدِّد أفضل بديل تحت كل "
          f"احتمالٍ بعدي، ووُزنت النتائج بتواتر كل قراءة. وقيمة الإشارة {_n(evsi)} — وهي EVSI — في مقابل "
          f"حدٍّ أعلى قدره {_n(evpi)} للمعلومات الكاملة، أي كفاءة {100 * efficiency:.1f}%. "
          + (f"وبتكلفة {_n(cost)} تستحق الشراء. " if worth else
             f"وبتكلفة {_n(cost)} لا تستحق الشراء: فما تكسبه أقل مما تكلّفه. ")
          + "والإشارة الناقصة تساوي دائماً أقل من المعلومات الكاملة، وأقل منها بكثير في الغالب، لأن "
            "التنبؤ لا يغيّر القرار إلا إذا كان سيغيّر الفعل. ولهذا كانت الكفاءة أهم من القيمة الخام: "
            "فالكفاءة المنخفضة تعني إما أن الإشارة ضعيفة أو أن القرار غير حسّاس للحالة، والأمران "
            "يستدعيان ردَّين مختلفين تماماً.")
    return (ar if lang == "ar" else en), [REFS[k] for k in ("raiffa_s", "howard", "raiffa", "anderson",
                                                            "hardaker")]


def _util(lang, ev=0.0, ce=0.0, premium=0.0, attitude="risk-averse", function="", **kw):
    en = (f"Expected utility was used rather than expected value, with a {function.split(':')[0]} utility "
          f"function. The gamble is worth {_n(ev)} on average but {_n(ce)} to this decision maker — the "
          f"certainty equivalent — so the risk premium is {_n(premium)} and the decision maker is "
          f"{attitude}. "
          "The premium is what they would give up to be rid of the risk, and it is the number that "
          "justifies insurance, forward contracts and diversification: all three are worth buying at any "
          "price below it. It is not a property of the gamble alone — it depends on the utility function — "
          "which is why two people can rationally take opposite sides of the same bet. "
          "The utility function was not estimated from this data; it is an assumption, and the chart of "
          "how the certainty equivalent moves with the degree of risk aversion is the honest way to "
          "present a result that depends on it.")
    ar = (f"استُخدمت المنفعة المتوقعة بدلاً من القيمة المتوقعة، بدالة منفعةٍ "
          f"{function.split(':')[0]}. فالمقامرة تساوي {_n(ev)} في المتوسط لكنها تساوي {_n(ce)} لمتخذ "
          f"القرار هذا — وهو المكافئ المؤكد — فيكون علاوة المخاطرة {_n(premium)} ومتخذ القرار "
          f"{'متحفظ تجاه المخاطرة' if attitude == 'risk-averse' else ('محايد' if attitude == 'risk-neutral' else 'مُقبل على المخاطرة')}. "
          "والعلاوة هي ما يتنازل عنه للتخلص من المخاطرة، وهي الرقم الذي يبرّر التأمين والعقود الآجلة "
          "والتنويع: فكلها تستحق الشراء بأي سعرٍ أدنى منها. وهي ليست خاصيةً في المقامرة وحدها — بل تتوقف "
          "على دالة المنفعة — ولهذا يصحّ عقلاً أن يأخذ شخصان طرفين متقابلين من المقامرة نفسها. "
          "ولم تُقدَّر دالة المنفعة من هذه البيانات؛ فهي افتراض، ورسم حركة المكافئ المؤكد بدرجة التحفّظ "
          "تجاه المخاطرة هو العرض الصادق لنتيجةٍ تتوقف عليها.")
    return (ar if lang == "ar" else en), [REFS[k] for k in ("vnm", "pratt", "arrow_risk", "anderson",
                                                            "hardaker")]


def _eff(lang, method="mean-variance", k=0, n_obs=0, dominance=None, **kw):
    bits = {
        "mean-variance": (
            "The efficient frontier was traced by minimising variance at each level of expected return "
            "(Markowitz's problem, and the E-V frontier in farm planning). Nothing on the frontier "
            "dominates anything else on it: the choice along it is the decision maker's attitude to risk, "
            "and the frontier's work is to rule out everything beneath it, where the same return is "
            "available at less risk. Mean-variance is exactly right only for a quadratic utility or "
            "normally distributed returns; with the skewed returns that crop yields show, it penalises a "
            "good year as heavily as a bad one.",
            "رُسمت حدود الكفاءة بتصغير التباين عند كل مستوى من العائد المتوقع (وهي مسألة ماركوفيتز، "
            "وحدود E-V في التخطيط المزرعي). ولا يهيمن شيءٌ على الحدود على شيءٍ آخر عليها: فالاختيار "
            "عليها موقفُ متخذ القرار من المخاطرة، وعمل الحدود أن تستبعد كل ما تحتها حيث يتاح العائد نفسه "
            "بمخاطرةٍ أقل. والمتوسط-التباين صحيح تماماً فقط لمنفعةٍ تربيعية أو عوائد اعتدالية؛ وبالعوائد "
            "الملتوية التي تُظهرها المحاصيل يعاقب السنة الجيدة بقدر ما يعاقب السيئة."),
        "motad": (
            "MOTAD was used in place of the variance: Hazell's model minimises the mean absolute deviation "
            "of income, which keeps the problem linear and so lets the risk measure sit inside the same "
            "programme that chooses the plan, with the same resource constraints. Target MOTAD goes "
            "further and penalises only the shortfall below a stated income, which is what a farmer "
            "actually minds — both the variance and the absolute deviation treat a good year as a cost.",
            "استُخدم أنموذج MOTAD بدلاً من التباين: فأنموذج هازل يصغّر متوسط الانحراف المطلق للدخل، وهو "
            "ما يُبقي المسألة خطية فيسمح بإدخال مقياس المخاطرة في البرنامج نفسه الذي يختار الخطة، بالقيود "
            "نفسها. ويمضي Target MOTAD أبعد فلا يعاقب إلا النقص عن دخلٍ محدد، وهو ما يهمّ المزارع فعلاً — "
            "فالتباين والانحراف المطلق كلاهما يعدّ السنة الجيدة تكلفة."),
        "safety-first": (
            "Roy's safety-first rule was applied: where survival is at stake the decision maker does not "
            "maximise expected income but minimises the chance of falling below the level at which they "
            "cannot continue. Under normality that means maximising (E − d)/σ, the same ratio Sharpe later "
            "used for portfolios, and the plan it selects can differ sharply from the expected-income "
            "plan — which is the result worth reporting, because it is invisible to an expected-value "
            "analysis.",
            "طُبِّقت قاعدة الأمان أولاً لروي: فحيث يكون البقاء على المحكّ لا يعظّم متخذ القرار الدخل "
            "المتوقع بل يصغّر احتمال الهبوط دون المستوى الذي لا يستطيع الاستمرار تحته. وفي ظل الاعتدالية "
            "يعني ذلك تعظيم النسبة (E − d)/σ، وهي النسبة نفسها التي استخدمها شارب للمحافظ لاحقاً، "
            "والخطة التي تختارها قد تختلف اختلافاً حاداً عن خطة الدخل المتوقع — وهذه هي النتيجة الجديرة "
            "بالعرض، لأن تحليل القيمة المتوقعة لا يراها."),
        "dominance": (
            "Stochastic dominance was tested before any mean-variance comparison, because it is the "
            "strongest statement available without assuming a utility function. First-degree dominance "
            "means every decision maker who prefers more to less agrees; second-degree means every "
            "risk-averse one does. Where neither holds, the choice genuinely depends on the utility "
            "function and a weaker criterion is the next step rather than a stronger claim.",
            "اختُبرت الهيمنة العشوائية قبل أي مقارنةٍ بالمتوسط والتباين، لأنها أقوى ما يمكن قوله دون "
            "افتراض دالة منفعة. فالهيمنة من الدرجة الأولى تعني أن كل من يفضّل الأكثر على الأقل يوافق، "
            "والثانية تعني أن كل متحفظٍ تجاه المخاطرة يوافق. وحيث لا تتحقق أيٌّ منهما يتوقف الاختيار "
            "فعلاً على دالة المنفعة، ويكون المحك الأضعف هو الخطوة التالية لا الدعوى الأقوى."),
    }
    txt = ((f"{k} activities were compared over {n_obs} years of observed returns. " if k else "")
           if lang != "ar" else
           (f"قُورن {k} نشاطاً على {n_obs} سنة من العوائد الملاحظة. " if k else ""))
    txt += bits[method][1 if lang == "ar" else 0]
    if dominance:
        txt += (f" {dominance}" if lang != "ar" else f" {dominance}")
    keys = {"mean-variance": ["markowitz", "anderson", "hardaker"],
            "motad": ["hazell_motad", "tauer", "hazell_norton"],
            "safety-first": ["roy", "telser", "hardaker"],
            "dominance": ["hadar", "hanoch", "anderson"]}[method]
    return txt, [REFS[k] for k in keys] + [REFS["hardaker"]]


def _sim(lang, n=0, mean=0.0, sd=0.0, driver=None, threshold=None, prob=None, **kw):
    en = (f"The outcome was simulated over {_n(n)} draws of the uncertain inputs, each from its own stated "
          f"distribution. It averages {_n(mean)} with a standard deviation of {_n(sd)}. "
          + (f"The chance of falling below {_n(threshold)} is {100 * prob:.2f}%, which is the number a "
             "decision rests on far more often than the average does. " if prob is not None else "")
          + (f"A rank correlation of each input with the outcome shows that it moves most with {driver}, "
             "so that is where better information or tighter control is worth most. Rank correlation is "
             "used rather than Pearson's because the model need not be linear in its inputs. "
             if driver else "")
          + "Simulation answers what a point estimate cannot: not what happens on average but how often "
            "the result is unacceptable. The distributions assumed for the inputs are the weak point of "
            "any such exercise and were stated with the result so that they can be challenged.")
    ar = (f"حوُكيت النتيجة على {_n(n)} سحبة من المدخلات غير المؤكدة، كلٌّ من توزيعه المحدد. ومتوسطها "
          f"{_n(mean)} بانحراف معياري {_n(sd)}. "
          + (f"واحتمال الهبوط دون {_n(threshold)} هو {100 * prob:.2f}%، وهو الرقم الذي يقوم عليه القرار "
             "أكثر مما يقوم على المتوسط. " if prob is not None else "")
          + (f"ويبيّن ارتباط الرتب بين كل مدخل والنتيجة أنها تتحرك أكثر ما تتحرك مع {driver}، فهناك "
             "تكون المعلومة الأفضل أو الضبط الأدق أعلى قيمة. واستُخدم ارتباط الرتب لا ارتباط بيرسون لأن "
             "الأنموذج ليس بالضرورة خطياً في مدخلاته. " if driver else "")
          + "والمحاكاة تجيب عما لا يجيبه التقدير النقطي: لا ما يحدث في المتوسط بل كم مرةً تكون النتيجة "
            "غير مقبولة. والتوزيعات المفترضة للمدخلات هي نقطة الضعف في أي عملٍ كهذا، وقد ذُكرت مع "
            "النتيجة حتى يمكن الاعتراض عليها.")
    return (ar if lang == "ar" else en), [REFS[k] for k in ("metropolis", "law", "anderson", "hardaker")]


# --------------------------------------------------------------------------------------------- code
def code(kind: str, **kw) -> dict:
    if kind in ("eoq", "newsvendor", "stochastic_inv", "abc"):
        D = kw.get("D", 12000)
        S = kw.get("S", 150)
        H = kw.get("H", 4.5)
        if kind == "eoq":
            r = ["# R has no single inventory package in base; the formulas are one line each",
                 f"D <- {D}; S <- {S}; H <- {H}",
                 "Q  <- sqrt(2*D*S/H);  Q",
                 "n  <- D/Q;  hold <- H*Q/2;  order <- S*n",
                 "c(Q = Q, orders = n, holding = hold, ordering = order, total = hold + order)",
                 "# the flatness of the curve, which is the practical point:",
                 "q <- seq(Q/3, 3*Q, length.out = 200)",
                 "plot(q, H*q/2 + S*D/q, type = 'l'); abline(v = Q, lty = 2)",
                 "# the SCperf package covers the family:  install.packages('SCperf')",
                 "# SCperf::EOQ(D, S, H);  SCperf::EPQ(D, S, H, P);  SCperf::newsboy(...)"]
            py = ["from analytics import inventory as inv",
                  f"r = inv.eoq(demand={D}, order_cost={S}, holding_cost={H})",
                  "print(r.table); print(r.note)",
                  "print(inv.sensitivity(demand=%s, order_cost=%s, holding_cost=%s, used=1000)['table'])"
                  % (D, S, H),
                  f"print(inv.epq({D}, {S}, {H}, production_rate=20000).table)",
                  f"print(inv.eoq_backorders({D}, {S}, {H}, shortage_cost=12).table)",
                  "print(inv.quantity_discount(5000, 49, [0, 1000, 2000], [5.0, 4.8, 4.75],",
                  "                            holding_rate=0.2)['table'])"]
            stt = [f"scalar D = {D}", f"scalar S = {S}", f"scalar H = {H}",
                   "scalar Q = sqrt(2*D*S/H)", "display Q",
                   'display "total = " H*Q/2 + S*D/Q',
                   "* Stata has no inventory command; the formulas are short enough to type,",
                   "* and `nl` or `optimize()` in Mata handles the constrained multi-item case."]
        elif kind == "newsvendor":
            r = ["c <- 10; p <- 25; s <- 5", "co <- c - s; cu <- p - c",
                 "ratio <- cu/(co + cu); ratio", "Q <- qnorm(ratio, mean = 200, sd = 40); Q",
                 "# discrete demand:",
                 "d <- c(100,150,200,250,300); pr <- c(.1,.2,.4,.2,.1)",
                 "Q <- d[which(cumsum(pr) >= ratio)[1]]; Q"]
            py = ["from analytics import inventory as inv",
                  "r = inv.newsvendor(unit_cost=10, price=25, salvage=5, mean=200, sd=40)",
                  "print(r['critical ratio'], r['quantity'])",
                  "d = inv.newsvendor(unit_cost=10, price=25, salvage=5,",
                  "                   demand_values=[100,150,200,250,300],",
                  "                   probabilities=[.1,.2,.4,.2,.1])",
                  "print(d['table'])   # the expected profit of every candidate order"]
            stt = ["scalar co = 10 - 5", "scalar cu = 25 - 10",
                   "scalar ratio = cu/(co + cu)",
                   "display invnormal(ratio)*40 + 200"]
        elif kind == "stochastic_inv":
            r = ["d <- 100; sd <- 15; L <- 4; sl <- 0.95",
                 "z <- qnorm(sl); sigmaL <- sqrt(L)*sd",
                 "ss <- z*sigmaL; rop <- d*L + ss", "c(z = z, sigma = sigmaL, ss = ss, rop = rop)",
                 "# with a variable lead time, the term usually forgotten:",
                 "sdL <- 0.5; sigmaL2 <- sqrt(L*sd^2 + d^2*sdL^2); z*sigmaL2"]
            py = ["from analytics import inventory as inv",
                  "r = inv.reorder_point(mean_demand=100, sd_demand=15, lead_time=4, service=0.95)",
                  "print(r['safety stock'], r['reorder point'])",
                  "print(inv.reorder_point(100, 15, 4, service=0.95, sd_lead=0.5)['note'])",
                  "print(inv.fill_rate(100, 15, 4, Q=400, service=0.95))",
                  "print(inv.policy_compare(12000, 300, 0.02, 150, 4.5)['table'])"]
            stt = ["scalar z = invnormal(0.95)", "scalar sigmaL = sqrt(4)*15",
                   "display z*sigmaL", 'display "ROP = " 100*4 + z*sigmaL']
        else:
            r = ["v <- c(48000,43000,15000,9000,8500,4000,2500,1500,900,500)",
                 "v <- sort(v, decreasing = TRUE); cs <- cumsum(v)/sum(v)",
                 "cls <- cut(cs, breaks = c(0, .8, .95, 1), labels = c('A','B','C'))",
                 "table(cls); tapply(v, cls, sum)/sum(v)",
                 "plot(seq_along(v)/length(v), cs, type = 'b')   # the Pareto curve"]
            py = ["from analytics import inventory as inv",
                  "a = inv.abc_analysis([48000,43000,15000,9000,8500,4000,2500,1500,900,500],",
                  "                     criticality=list('VEDVEDDVED'))",
                  "print(a['summary']); print(a['matrix'])"]
            stt = ["gsort -value", "gen cum = sum(value)/r(sum)",
                   "egen tot = total(value)", "gen cumshare = sum(value)/tot",
                   'gen class = cond(cumshare <= .8, "A", cond(cumshare <= .95, "B", "C"))',
                   "tabulate class"]
    elif kind == "queue":
        lam, mu, c = kw.get("lam", 8), kw.get("mu", 10), kw.get("c", 1)
        r = ["# the queueing package covers every model here:",
             "# install.packages('queueing')",
             "library(queueing)",
             f"m <- NewInput.MM1(lambda = {lam}, mu = {mu})",
             "s <- QueueingModel(m); summary(s)",
             "W(s); Wq(s); L(s); Lq(s); Pn(s)",
             f"mc <- QueueingModel(NewInput.MMC(lambda = {lam}, mu = {mu}, c = {max(c, 2)}))",
             "summary(mc)",
             "# M/M/1/K and the finite-source model:",
             f"QueueingModel(NewInput.MM1K(lambda = {lam}, mu = {mu}, k = 5))",
             f"QueueingModel(NewInput.MMCK(lambda = {lam}, mu = {mu}, c = 2, k = 6))",
             "# without the package, the formulas are two lines:",
             f"rho <- {lam}/{mu}; c(L = rho/(1-rho), Lq = rho^2/(1-rho), W = 1/({mu}-{lam}))"]
        py = ["from analytics import queueing as q",
              f"m = q.mm1({lam}, {mu});  print(m.summary())",
              f"print(q.mmc({lam}, {mu}, {max(c, 2)}).summary())",
              f"print(q.mm1k({lam}, {mu}, capacity=5).summary())",
              "print(q.finite_source(units=10, failure_rate=0.05, repair_rate=0.5, servers=2).summary())",
              "print(q.mg1(arrival=0.8, service_mean=1.0, service_sd=2.0).summary())",
              "# the formulas against a discrete-event simulation of the same system:",
              f"print(q.compare_with_formula({lam}, {mu}, {c}, n=100000))",
              "# how many servers to provide:",
              f"print(q.optimal_servers({lam}, {mu}, wait_cost=25, server_cost=18)['table'])"]
        stt = [f"scalar lambda = {lam}", f"scalar mu = {mu}", "scalar rho = lambda/mu",
               'display "L  = " rho/(1-rho)', 'display "Lq = " rho^2/(1-rho)',
               'display "W  = " 1/(mu-lambda)', 'display "Wq = " rho/(mu-lambda)',
               "* Stata has no queueing command; for M/M/c write the Erlang C recursion in Mata,",
               "* or simulate with `simulate` and a short program."]
    elif kind in ("uncertainty", "risk", "tree", "information", "utility"):
        M = kw.get("matrix", [[250, 100, -25], [200, 100, 25], [150, 100, 75]])
        pr = kw.get("probabilities", [0.3, 0.5, 0.2])
        flat = ", ".join(str(x) for row in M for x in row)
        r = [f"M <- matrix(c({flat}), nrow = {len(M)}, byrow = TRUE)",
             f"pr <- c({', '.join(map(str, pr))})",
             "# the criteria for uncertainty:",
             "apply(M, 1, min)        # maximin",
             "apply(M, 1, max)        # maximax",
             "rowMeans(M)             # Laplace",
             "best <- apply(M, 2, max); reg <- sweep(-M, 2, -best); apply(reg, 1, max)  # Savage",
             "# under risk:",
             "ev <- M %*% pr; ev", "eol <- reg %*% pr; eol",
             "evpi <- sum(best*pr) - max(ev); evpi",
             "# Bayes revision and EVSI:",
             "L <- matrix(c(.7,.2,.1, .2,.6,.2, .1,.3,.6), nrow = 3, byrow = TRUE)",
             "joint <- pr * L; marg <- colSums(joint); post <- t(t(joint)/marg); post",
             "# decision trees: install.packages('DiagrammeR') to draw them,",
             "# or the radiant.model package for an interactive tree."]
        py = ["from analytics import decision as dc",
              f"p = dc.payoff({M!r}, probabilities={pr!r})",
              "print(dc.dominance(p)['table'])",
              "u = dc.under_uncertainty(p, alpha=0.6)",
              "print(u['summary']); print(u['detail']); print(u['switch points'])",
              "r = dc.under_risk(p)",
              "print(r['table']); print(r['EVPI'])",
              "# an imperfect forecast:",
              "L = [[.7,.2,.1], [.2,.6,.2], [.1,.3,.6]]",
              "v = dc.information_value(p, L, cost=8)",
              "print(v['EVSI'], v['efficiency'], v['worth buying'])",
              "# a tree, rolled back and then checked by enumeration:",
              "t = dc.roll_back(dc.tree({'name': 'start', 'kind': 'decision', 'children': [...]}))",
              "print(dc.tree_table(t)); print(dc.enumerate_strategies(t))",
              "# utility and the risk premium:",
              "print(dc.utility([1000, 0], [0.5, 0.5], 'exponential', 0.001, wealth=1000))"]
        stt = [f"matrix M = ({'  \\\\  '.join(', '.join(map(str, row)) for row in M)})",
               f"matrix pr = ({', '.join(map(str, pr))})'",
               "matrix ev = M*pr", "matrix list ev",
               "* Stata has no decision-analysis command; matrix algebra covers the payoff table,",
               "* and `simulate` covers the Monte Carlo."]
    else:                                                      # efficiency / simulation
        r = ["# mean-variance (E-V) frontier:", "library(quadprog)",
             "R <- as.matrix(returns); mu <- colMeans(R); S <- cov(R); k <- ncol(R)",
             "Amat <- cbind(rep(1,k), mu, diag(k)); bvec <- c(1, target, rep(0,k))",
             "solve.QP(2*S, rep(0,k), Amat, bvec, meq = 2)$solution",
             "# MOTAD is a linear programme:", "library(lpSolve)",
             "dev <- sweep(R, 2, mu)   # deviations from the mean",
             "# ... build the constraint matrix with one pair of deviation variables per year",
             "# stochastic dominance:",
             "Fa <- ecdf(a); Fb <- ecdf(b); grid <- sort(unique(c(a,b)))",
             "all(Fb(grid) >= Fa(grid))                  # a dominates b in the first degree",
             "all(cumsum((Fb(grid)-Fa(grid))*diff(c(grid, max(grid)))) >= 0)   # second degree",
             "# Monte Carlo:",
             "n <- 10000; y <- rtriangle(n, 2, 4.1, 3.2); p <- rnorm(n, 320, 45)",
             "quantile(y*p, c(.05,.5,.95))"]
        py = ["from analytics import decision as dc",
              "mv = dc.mean_variance(returns, names=['wheat','cotton','barley','maize'])",
              "print(mv['frontier']); print(mv['minimum variance'])",
              "mo = dc.motad(returns, names=[...], target_income=100)",
              "print(mo['frontier']); print(mo['target motad'])",
              "sf = dc.safety_first(returns, names=[...], disaster=95)",
              "print(sf['weights'], sf['P(below disaster), observed'])",
              "print(dc.stochastic_dominance(a, b)['verdict'])",
              "mc = dc.monte_carlo(lambda yield_t, price: yield_t*price,",
              "                    {'yield_t': ('triangular', 2.0, 3.2, 4.1),",
              "                     'price': ('normal', 320, 45)}, n=10000, threshold=800)",
              "print(mc['percentiles']); print(mc['tornado'])"]
        stt = ["* mean-variance: Stata's `optimize()` in Mata, or",
               "ssc install mvport",
               "* stochastic dominance:", "ssc install sdtest",
               "* Monte Carlo:",
               "simulate margin = r(margin), reps(10000) : my_draw_program",
               "summarize margin, detail",
               "centile margin, centile(5 50 95)"]
    return {"R": "\n".join(x for x in r if x), "Python": "\n".join(py), "Stata": "\n".join(stt)}
