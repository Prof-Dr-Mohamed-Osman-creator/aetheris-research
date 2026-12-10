# ==========================================
# Aetheris Research - v2.0.5 methodology, references and code for routing and supply chains
# ==========================================
"""Reporting for vehicle routing, facility location, lot-sizing, scheduling and network design."""
from __future__ import annotations

import numpy as np

REFS = {
    "dantzig54": "Dantzig, G. B., Fulkerson, R. & Johnson, S. (1954). Solution of a large-scale "
                 "traveling-salesman problem. Operations Research, 2(4), 393–410.",
    "held_karp": "Held, M. & Karp, R. M. (1962). A dynamic programming approach to sequencing "
                 "problems. Journal of the Society for Industrial and Applied Mathematics, 10(1), "
                 "196–210.",
    "held_karp71": "Held, M. & Karp, R. M. (1971). The traveling-salesman problem and minimum "
                   "spanning trees: part II. Mathematical Programming, 1(1), 6–25.",
    "croes": "Croes, G. A. (1958). A method for solving traveling-salesman problems. Operations "
             "Research, 6(6), 791–812.",
    "lin_kernighan": "Lin, S. & Kernighan, B. W. (1973). An effective heuristic algorithm for the "
                     "traveling-salesman problem. Operations Research, 21(2), 498–516.",
    "or_opt": "Or, I. (1976). Traveling Salesman-Type Combinatorial Problems and Their Relation to "
              "the Logistics of Regional Blood Banking. PhD thesis, Northwestern University.",
    "applegate": "Applegate, D. L., Bixby, R. E., Chvátal, V. & Cook, W. J. (2006). The Traveling "
                 "Salesman Problem: A Computational Study. Princeton University Press.",
    "dantzig_ramser": "Dantzig, G. B. & Ramser, J. H. (1959). The truck dispatching problem. "
                      "Management Science, 6(1), 80–91.",
    "clarke_wright": "Clarke, G. & Wright, J. W. (1964). Scheduling of vehicles from a central "
                     "depot to a number of delivery points. Operations Research, 12(4), 568–581.",
    "toth_vigo": "Toth, P. & Vigo, D. (Eds.) (2014). Vehicle Routing: Problems, Methods, and "
                 "Applications (2nd ed.). SIAM.",
    "solomon": "Solomon, M. M. (1987). Algorithms for the vehicle routing and scheduling problems "
               "with time window constraints. Operations Research, 35(2), 254–265.",
    "laporte": "Laporte, G. (2009). Fifty years of vehicle routing. Transportation Science, 43(4), "
               "408–416.",
    "golden": "Golden, B. L., Raghavan, S. & Wasil, E. A. (Eds.) (2008). The Vehicle Routing "
              "Problem: Latest Advances and New Challenges. Springer.",
    "hakimi": "Hakimi, S. L. (1964). Optimum locations of switching centers and the absolute "
              "centers and medians of a graph. Operations Research, 12(3), 450–459.",
    "teitz_bart": "Teitz, M. B. & Bart, P. (1968). Heuristic methods for estimating the "
                  "generalized vertex median of a weighted graph. Operations Research, 16(5), "
                  "955–961.",
    "toregas": "Toregas, C., Swain, R., ReVelle, C. & Bergman, L. (1971). The location of "
               "emergency service facilities. Operations Research, 19(6), 1363–1373.",
    "church_revelle": "Church, R. & ReVelle, C. (1974). The maximal covering location problem. "
                      "Papers of the Regional Science Association, 32(1), 101–118.",
    "balinski": "Balinski, M. L. (1965). Integer programming: methods, uses, computation. "
                "Management Science, 12(3), 253–313.",
    "daskin": "Daskin, M. S. (2013). Network and Discrete Location: Models, Algorithms, and "
              "Applications (2nd ed.). Wiley.",
    "drezner": "Drezner, Z. & Hamacher, H. W. (Eds.) (2002). Facility Location: Applications and "
               "Theory. Springer.",
    "wagner_whitin": "Wagner, H. M. & Whitin, T. M. (1958). Dynamic version of the economic lot "
                     "size model. Management Science, 5(1), 89–96.",
    "silver_meal": "Silver, E. A. & Meal, H. C. (1973). A heuristic for selecting lot size "
                   "quantities. Production and Inventory Management, 14(2), 64–74.",
    "federgruen": "Federgruen, A. & Tzur, M. (1991). A simple forward algorithm to solve general "
                  "dynamic lot sizing models with n periods in O(n log n) or O(n) time. "
                  "Management Science, 37(8), 909–925.",
    "harris": "Harris, F. W. (1913). How many parts to make at once. Factory, The Magazine of "
              "Management, 10(2), 135–136.",
    "johnson54": "Johnson, S. M. (1954). Optimal two- and three-stage production schedules with "
                 "setup times included. Naval Research Logistics Quarterly, 1(1), 61–68.",
    "nawaz": "Nawaz, M., Enscore, E. E. & Ham, I. (1983). A heuristic algorithm for the m-machine, "
             "n-job flow-shop sequencing problem. Omega, 11(1), 91–95.",
    "manne60": "Manne, A. S. (1960). On the job-shop scheduling problem. Operations Research, "
               "8(2), 219–223.",
    "pinedo": "Pinedo, M. L. (2016). Scheduling: Theory, Algorithms, and Systems (5th ed.). "
              "Springer.",
    "garey": "Garey, M. R., Johnson, D. S. & Sethi, R. (1976). The complexity of flowshop and "
             "jobshop scheduling. Mathematics of Operations Research, 1(2), 117–129.",
    "taillard": "Taillard, E. (1993). Benchmarks for basic scheduling problems. European Journal "
                "of Operational Research, 64(2), 278–285.",
    "stackelberg_s": "von Stackelberg, H. (1934). Marktform und Gleichgewicht. Julius Springer.",
    "bracken": "Bracken, J. & McGill, J. T. (1973). Mathematical programs with optimization "
               "problems in the constraints. Operations Research, 21(1), 37–44.",
    "candler": "Candler, W. & Norton, R. (1977). Multilevel Programming. World Bank Development "
               "Research Center Discussion Paper 20.",
    "colson": "Colson, B., Marcotte, P. & Savard, G. (2007). An overview of bilevel optimization. "
              "Annals of Operations Research, 153(1), 235–256.",
    "dempe": "Dempe, S. (2002). Foundations of Bilevel Programming. Kluwer.",
    "hazell_s": "Hazell, P. B. R. & Norton, R. D. (1986). Mathematical Programming for Economic "
                "Analysis in Agriculture. Macmillan.",
    "geoffrion": "Geoffrion, A. M. & Graves, G. W. (1974). Multicommodity distribution system "
                 "design by Benders decomposition. Management Science, 20(5), 822–844.",
    "chopra": "Chopra, S. & Meindl, P. (2016). Supply Chain Management: Strategy, Planning, and "
              "Operation (6th ed.). Pearson.",
    "shapiro": "Shapiro, J. F. (2007). Modeling the Supply Chain (2nd ed.). Duxbury.",
    "akkerman": "Akkerman, R., Farahani, P. & Grunow, M. (2010). Quality, safety and "
                "sustainability in food distribution. OR Spectrum, 32(4), 863–904.",
    "ahumada": "Ahumada, O. & Villalobos, J. R. (2009). Application of planning models in the "
               "agri-food supply chain: a review. European Journal of Operational Research, "
               "196(1), 1–20.",
    "soysal": "Soysal, M., Bloemhof-Ruwaard, J. M. & van der Vorst, J. G. A. J. (2014). "
              "Modelling food logistics networks with emission considerations. International "
              "Journal of Production Economics, 152, 57–70.",
    "lenstra": "Lenstra, J. K. & Rinnooy Kan, A. H. G. (1981). Complexity of vehicle routing and "
               "scheduling problems. Networks, 11(2), 221–227.",
    "winston_s": "Winston, W. L. (2004). Operations Research: Applications and Algorithms "
                 "(4th ed.). Brooks/Cole.",
    "hillier_s": "Hillier, F. S. & Lieberman, G. J. (2021). Introduction to Operations Research "
                 "(11th ed.). McGraw-Hill.",
}


def methodology(topic: str, lang: str = "en", **kw) -> tuple[str, list]:
    return {"tsp": _tsp, "vrp": _vrp, "location": _loc, "lotsize": _lot, "flowshop": _flow,
            "jobshop": _job, "bilevel": _bi, "design": _design}[topic](lang, **kw)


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


def _tsp(lang, n=0, length=0.0, bound=0.0, gap=0.0, proved=False, stages=None):
    st = stages or []
    en = (f"The shortest round trip through {n} points is {_n(length)}. "
          + ("It is the proved optimum: the recursion works over subsets of points rather than over "
             "tours, so it settles every possible order without enumerating them. That is what makes "
             "an exact answer affordable below about a dozen points — and what makes it unaffordable "
             "above, since the cost doubles with each point added."
             if proved else
             f"This is a heuristic answer, not a proved optimum. The lower bound is {_n(bound)}, so "
             f"the true shortest tour lies between the two and this one is at most {gap:.2f}% above "
             "it.")
          + " ")
    if not proved:
        en += ("The bound is a 1-tree: a minimum spanning tree over every point but the depot, plus "
               "the two cheapest edges at the depot. Every tour contains exactly such a structure, "
               "so no tour can be shorter — which makes it a bound and not an estimate. It is "
               "usually about 10% below the true optimum, so most of the reported gap is slack in "
               "the bound rather than slack in the tour. ")
        if len(st) >= 2:
            en += (f"The greedy start gave {_n(st[0][1])} and the local searches brought it to "
                   f"{_n(st[-1][1])}, an improvement of "
                   f"{100 * (st[0][1] - st[-1][1]) / max(st[0][1], 1e-9):.1f}%. Reporting the "
                   "starting point is deliberate: nearest neighbour alone is typically a fifth "
                   "worse than what two simple local searches reach in milliseconds, and a route "
                   "built by eye is usually worse still. ")
        en += ("The two searches are complementary and neither can make the other's move. 2-opt "
               "reverses a segment, which removes every crossing — a crossing is always worth "
               "undoing, and that is a theorem, not a heuristic. Or-opt lifts a run of one to three "
               "stops and reinserts it elsewhere, which is how a stop that was picked up on the "
               "wrong leg gets moved. ")
    en += ("The travelling salesman problem is NP-hard, so no method is both fast and provably "
           "optimal at scale. What can be promised is the tour, the bound, and the distance "
           "between them — and reporting a heuristic answer as 'the optimal route' is the "
           "commonest overstatement in applied routing.")
    ar = (f"أقصر جولةٍ مغلقة تمرّ بـ{n} نقطة طولها {_n(length)}. "
          + ("وهو الأمثل المُبرهَن: فالتكرار يعمل على مجموعاتٍ جزئية من النقاط لا على الجولات، "
             "فيحسم كل ترتيبٍ ممكن دون تعدادها. وهذا ما يجعل الجواب الدقيق ميسوراً دون اثنتي عشرة "
             "نقطة تقريباً — وما يجعله متعذراً فوقها، إذ تتضاعف الكلفة مع كل نقطةٍ تُضاف."
             if proved else
             f"وهذا جواب تقريبي لا أمثلٌ مُبرهَن. والحدّ الأدنى {_n(bound)}، فتقع الجولة الأقصر "
             f"حقاً بينهما، وهذه الجولة تعلوها بـ{gap:.2f}% على الأكثر.")
          + " ")
    if not proved:
        ar += ("والحدّ شجرة-1: شجرة تمتدّ بأقل وزنٍ على كل النقاط إلا المستودع، زائد أرخص ضلعَين "
               "عند المستودع. وكل جولة تحتوي بنيةً كهذه بالضبط، فلا جولة أقصر — وهذا ما يجعله حدّاً "
               "لا تقديراً. وهو عادةً أدنى من الأمثل الحقيقي بنحو 10%، فمعظم الفجوة المُعلَنة فسحةٌ "
               "في الحدّ لا في الجولة. ")
        if len(st) >= 2:
            ar += (f"وأعطت البداية الطامعة {_n(st[0][1])} وأوصلها البحث المحلي إلى {_n(st[-1][1])}، "
                   f"بتحسّنٍ {100 * (st[0][1] - st[-1][1]) / max(st[0][1], 1e-9):.1f}%. وإعلان "
                   "نقطة البداية متعمَّد: فالجار الأقرب وحده أسوأ بالخُمس عادةً مما يبلغه بحثان "
                   "محليان بسيطان في أجزاء من الثانية، والطريق المرسوم بالعين أسوأ منه غالباً. ")
        ar += ("والبحثان متكاملان ولا يستطيع أيٌّ منهما حركة الآخر. فـ2-opt يعكس مقطعاً، فيزيل كل "
               "تقاطع — والتقاطع يستحق الإزالة دائماً، وتلك مبرهنة لا حدس. وOr-opt يرفع سلسلةً من "
               "محطةٍ إلى ثلاث ويُدرجها في موضعٍ آخر، وهكذا تُنقل محطةٌ التُقطت في الساق الخطأ. ")
    ar += ("ومسألة البائع المتجول صعبة من الصنف NP، فلا طريقة سريعة ومُبرهَنة الأمثلية معاً عند "
           "الحجم الكبير. والذي يمكن ضمانه هو الجولة والحدّ والمسافة بينهما — وعرض جوابٍ تقريبي "
           "على أنه «المسار الأمثل» هو أشيع مبالغةٍ في التوجيه التطبيقي.")
    return (ar if lang == "ar" else en), [REFS["dantzig54"], REFS["held_karp"], REFS["croes"],
                                          REFS["applegate"]]


def _vrp(lang, customers=0, vehicles=0, total=0.0, bound=0.0, k_min=0, util=0.0,
         windows=False, short=0):
    en = (f"{vehicles} vehicle(s) serve {customers} customers over {_n(total)} in total, at "
          f"{util:.1f}% average load. "
          f"A lower bound of {_n(bound)} follows from two facts true of any feasible plan: every "
          f"customer must be entered by some vehicle, and at least {k_min} vehicle(s) must leave "
          "the depot and come back. The optimum lies between the two. "
          "The savings method builds the routes: start with one trip per customer, then merge the "
          "pair that saves most, where the saving from serving i and j together is "
          "d(0,i) + d(0,j) − d(i,j). Merges are taken in that order and rejected when they break a "
          "capacity or a window. Each finished route is then resequenced as a small travelling "
          "salesman problem, which is where most of the remaining gain lies: the savings method is "
          "good at deciding *which* customers share a vehicle and poor at deciding the order "
          "within the trip. "
          + (f"Total demand needs only {k_min} vehicle(s) on capacity grounds but the plan uses "
             f"{vehicles}. The extra ones are bought by geography or by the windows, not by load — "
             "worth knowing before a vehicle is hired. " if k_min < vehicles else "")
          + ("The time windows are hard constraints: a merge was rejected whenever it would make a "
             "vehicle arrive after a customer closes. Arriving early and waiting is allowed and "
             "costs nothing in this objective; where the driver is paid by the hour it is not free "
             "and the objective should say so. " if windows else "")
          + (f"Only enough vehicles for {vehicles - short} of the routes are available, so {short} "
             "route(s) cannot be run as planned. " if short else "")
          + "Vehicle routing is NP-hard and every practical method trades proof for speed. What is "
            "guaranteed here is feasibility — every capacity and every window is respected — and "
            "the stated distance from the best possible. For a perishable load the objective "
            "itself deserves a second look: minimising distance is not the same as minimising "
            "time in the sun, and where quality decays the second is what matters.")
    ar = (f"تخدم {vehicles} مركبة {customers} عميلاً بمسافةٍ كلية {_n(total)}، بحمولةٍ متوسطة "
          f"{util:.1f}%. "
          f"ويتبع حدٌّ أدنى {_n(bound)} من حقيقتين تصدقان على أي خطة ممكنة: أن كل عميل يجب أن تدخله "
          f"مركبةٌ ما، وأن {k_min} مركبة على الأقل يجب أن تغادر المستودع وتعود. والأمثل بينهما. "
          "وطريقة الوفورات تبني المسارات: ابدأ برحلةٍ لكل عميل، ثم ادمج الزوج الأكثر توفيراً، حيث "
          "التوفير من خدمة i وj معاً هو d(0,i) + d(0,j) − d(i,j). وتُؤخذ عمليات الدمج بذلك الترتيب "
          "وتُرفض متى كسرت سعةً أو نافذةً زمنية. ثم يُعاد ترتيب كل مسارٍ مكتمل كمسألة بائعٍ متجول "
          "صغيرة، وهناك يكمن معظم المكسب الباقي: فطريقة الوفورات جيدة في تقرير **أي** العملاء "
          "يتشاركون مركبة، ورديئة في تقرير الترتيب داخل الرحلة. "
          + (f"ويحتاج الطلب الكلي {k_min} مركبة فقط من جهة السعة بينما تستخدم الخطة {vehicles}. "
             "والزائدة تشتريها الجغرافيا أو النوافذ لا الحمولة — ويجدر معرفة ذلك قبل استئجار "
             "مركبة. " if k_min < vehicles else "")
          + ("والنوافذ الزمنية قيود صارمة: فقد رُفض كل دمجٍ يجعل المركبة تصل بعد إغلاق العميل. "
             "والوصول مبكراً والانتظار مسموحان ولا يكلّفان شيئاً في هذه الدالة الهدفية؛ وحيث يُدفع "
             "للسائق بالساعة لا يكون مجانياً وينبغي للدالة أن تقول ذلك. " if windows else "")
          + (f"ولا تتوفر مركبات إلا لـ{vehicles - short} من المسارات، فـ{short} مسار لا يمكن "
             "تشغيله كما خُطّط. " if short else "")
          + "وتوجيه المركبات صعب من الصنف NP، وكل طريقة عملية تقايض البرهان بالسرعة. والمضمون هنا "
            "هو الإمكان — فكل سعةٍ وكل نافذة محترمة — والمسافة المُعلَنة عن أفضل ما يمكن. وللحمولة "
            "سريعة التلف تستحق الدالة الهدفية نفسها نظرةً ثانية: فتدنية المسافة ليست تدنيةَ الزمن "
            "تحت الشمس، وحيث تتدهور الجودة يكون الثاني هو المهم.")
    return (ar if lang == "ar" else en), [REFS["dantzig_ramser"], REFS["clarke_wright"],
                                          REFS["solomon"], REFS["toth_vigo"]]


def _loc(lang, kind="p-median", opened=None, objective=0.0, obj_name="", worst=None,
         average=None, coverage=None, sites=0, clients=0):
    who = ", ".join(map(str, opened or []))
    k = str(kind).lower()
    en = (f"{len(opened or [])} of {sites} candidate site(s) open to serve {clients} clients: "
          f"{who}. The {obj_name} is {_n(objective)}. ")
    ar = (f"فُتح {len(opened or [])} من {sites} موقعاً مرشَّحاً لخدمة {clients} عميلاً: {who}. "
          f"و{obj_name} يساوي {_n(objective)}. ")
    if k.startswith("p-med"):
        en += ("The p-median objective is the total distance everyone travels, weighted by demand. "
               "It is the utilitarian answer and the right one when the cost really is the "
               "driving: a depot network, a collection round, a distribution schedule. Its "
               "weakness is that it is indifferent to who bears the distance — a plan that is "
               "excellent on average can leave one village twice as far from a store as anyone "
               "else, and the objective will not notice. ")
        ar += ("ودالة p-median هي مجموع المسافة التي يقطعها الجميع موزونةً بالطلب. وهي الجواب "
               "النفعي والصحيح حين تكون الكلفة هي القيادة فعلاً: شبكة مستودعات، أو جولة تجميع، أو "
               "جدول توزيع. وضعفها أنها لا تبالي بمن يتحمل المسافة — فخطةٌ ممتازة في المتوسط قد "
               "تترك قريةً على ضعف بُعد أي قريةٍ أخرى عن المخزن، ولا تلحظ الدالة ذلك. ")
    elif k.startswith("p-cen"):
        en += ("The p-center objective is the worst distance anyone travels, and nothing else. It "
               "is the equity answer, and the right one whenever a standard has to be met for "
               "everybody rather than on average: an ambulance, a veterinary service, a grain "
               "store that must be reachable in a day. It pays for that in total distance, and "
               "the gap between the two objectives is the price of fairness — a number worth "
               "computing rather than a principle worth arguing about. ")
        ar += ("ودالة p-center هي أسوأ مسافةٍ يقطعها أحد، لا غير. وهي الجواب العادل والصحيح متى "
               "وجب بلوغ معيارٍ للجميع لا في المتوسط: سيارة إسعاف، أو خدمة بيطرية، أو مخزن غلالٍ "
               "يجب أن يُبلَغ في يوم. وتدفع ثمن ذلك مسافةً كلية، والفجوة بين الدالتين هي ثمن "
               "العدالة — رقمٌ يستحق الحساب لا مبدأً يستحق الجدال. ")
    elif "cover" in k:
        en += ((f"Coverage reaches {coverage:.1f}% of demand within the radius. " if coverage
                is not None else "")
               + "A covering model turns the question upside down: instead of minimising distance "
                 "it imposes a standard and asks what it costs to meet it. That makes the radius "
                 "the most important number in the model and the one least often justified — a "
                 "radius slightly too tight forces a whole facility for one outlying village, and "
                 "the result then says more about the standard than about the geography. Where a "
                 "single point is driving the answer, maximal covering with a fixed budget is the "
                 "more honest model: it asks how much can be covered rather than insisting on "
                 "everything. ")
        ar += ((f"وتبلغ التغطية {coverage:.1f}% من الطلب داخل نصف القطر. " if coverage is not None
                else "")
               + "ونموذج التغطية يقلب السؤال: فبدل تدنية المسافة يفرض معياراً ويسأل كم يكلّف "
                 "بلوغه. وذلك يجعل نصف القطر أهم رقمٍ في النموذج وأقلّها تبريراً — فنصف قطرٍ أضيق "
                 "قليلاً مما ينبغي يفرض منشأةً كاملة لقريةٍ نائية واحدة، فتقول النتيجة عن المعيار "
                 "أكثر مما تقول عن الجغرافيا. وحيث تقود نقطةٌ واحدة الجواب تكون التغطية القصوى "
                 "بميزانيةٍ ثابتة النموذجَ الأصدق: فهي تسأل كم يمكن تغطيته بدل الإصرار على الكل. ")
    else:
        en += ("No number of facilities was imposed. The model traded the fixed cost of opening "
               "against the transport it saves and decided the number itself, which is the better "
               "formulation whenever that trade-off is the real one — guessing p and solving a "
               "p-median answers a question nobody asked. ")
        ar += ("ولم يُفرَض عددٌ للمنشآت. فقد قايض النموذج كلفة الفتح الثابتة بما توفّره من نقل "
               "وقرّر العدد بنفسه، وهي الصياغة الأفضل متى كانت تلك المقايضة هي الحقيقية — "
               "فتخمين p وحلّ p-median يجيب سؤالاً لم يسأله أحد. ")
    if worst is not None and average is not None:
        en += (f"Under this plan the furthest client travels {_n(worst)} and the average weighted "
               f"distance is {_n(average)}. Both are reported whichever objective was chosen, so "
               "the one the model ignored is still visible. ")
        ar += (f"وبهذه الخطة يقطع أبعد عميل {_n(worst)} ومتوسط المسافة الموزونة {_n(average)}. "
               "ويُعرض الرقمان أيّاً كانت الدالة المختارة، فيبقى ما أهملته ظاهراً. ")
    en += ("All of these are solved exactly as mixed-integer programmes, so the answer is the "
           "optimum for the data given. The data are the weak point, not the method: distances "
           "measured as the crow flies understate travel on a real road network, and demand "
           "aggregated to a village centroid hides everyone who does not live in it.")
    ar += ("وكلها تُحلّ بالضبط كبرامج مختلطة صحيحة، فالجواب هو الأمثل للبيانات المعطاة. والبيانات "
           "هي موضع الضعف لا الطريقة: فالمسافات المقيسة في خط الطيران تُقلّل من السفر على شبكة "
           "طرقٍ حقيقية، والطلب المُجمَّع في مركز القرية يُخفي كل من لا يسكنها.")
    refs = {"p-median": [REFS["hakimi"], REFS["teitz_bart"], REFS["daskin"], REFS["drezner"]],
            "p-center": [REFS["hakimi"], REFS["daskin"], REFS["drezner"]],
            "set-covering": [REFS["toregas"], REFS["church_revelle"], REFS["daskin"]],
            "maximal-covering": [REFS["church_revelle"], REFS["toregas"], REFS["daskin"]],
            "uflp": [REFS["balinski"], REFS["daskin"], REFS["geoffrion"]]}
    return (ar if lang == "ar" else en), refs.get(k, [REFS["daskin"], REFS["drezner"]])


def _lot(lang, periods=0, setups=0, cost=0.0, alt_cost=0.0, saving=0.0, capacity=None):
    pct = 100 * saving / max(alt_cost, 1e-9)
    en = (f"The optimal plan produces in {setups} of {periods} periods at a setup-and-holding cost "
          f"of {_n(cost)}. The better of the two rules of thumb — producing to order every period, "
          f"or one run at the start — costs {_n(alt_cost)}, so the exact plan saves {_n(saving)}, "
          f"or {pct:.1f}%. "
          "The economic order quantity is the wrong tool for this problem and the reason is "
          "structural rather than numerical. The EOQ assumes demand arrives as a steady stream, so "
          "it cannot see that producing just before a peak is cheap and just after one is "
          "expensive. Where demand is a harvest, a season or a contract schedule — which in "
          "agriculture it almost always is — that assumption fails exactly where the money is. "
          "Wagner and Whitin solved the uneven case exactly, and the key is their property: in an "
          "optimal plan a production run covers a whole number of future periods and never part of "
          "one, because carrying stock into a period in which you also set up is pure waste. That "
          "reduces the search from every possible quantity to every possible cut point, and turns "
          "an intractable problem into an O(T²) recursion. "
          + (f"A capacity of {_n(capacity)} a period was imposed. With capacity the property no "
             "longer holds in general — a run may have to be split across periods — so what is "
             "reported is the exact optimum among plans that respect it, found by excluding the "
             "blocks that do not. " if capacity is not None else "")
          + "The plan assumes demand is known. Where it is forecast, the holding cost should carry "
            "the safety stock the forecast error requires, or the plan will look cheaper than it "
            "can be run.")
    ar = (f"تُنتج الخطة المثلى في {setups} من {periods} فترة بكلفة تجهيزٍ وتخزين {_n(cost)}. وأفضل "
          f"القاعدتين الشائعتين — الإنتاج حسب الطلب كل فترة، أو دفعةٌ واحدة في البداية — تكلّف "
          f"{_n(alt_cost)}، فتوفّر الخطة الدقيقة {_n(saving)}، أي {pct:.1f}%. "
          "والكمية الاقتصادية للطلب أداةٌ خاطئة لهذه المسألة، والسبب بنيوي لا عددي. فهي تفترض أن "
          "الطلب يصل تياراً ثابتاً، فلا ترى أن الإنتاج قُبيل الذروة رخيص وبُعيدها غالٍ. وحيث يكون "
          "الطلب حصاداً أو موسماً أو جدول تعاقد — وهو في الزراعة كذلك دائماً تقريباً — يخفق ذلك "
          "الافتراض في الموضع الذي فيه المال بالضبط. "
          "وقد حلّ فاجنر وويتن الحالة غير المنتظمة بالضبط، والمفتاح خاصيتهما: أن دفعة الإنتاج في "
          "الخطة المثلى تغطي عدداً صحيحاً من الفترات القادمة ولا تغطي جزءاً من فترة أبداً، لأن حمل "
          "مخزونٍ إلى فترةٍ تُجهّز فيها أيضاً هدرٌ محض. وذلك يختزل البحث من كل كميةٍ ممكنة إلى كل "
          "نقطة قطعٍ ممكنة، ويحوّل مسألةً متعذّرة إلى تكرارٍ من الرتبة T². "
          + (f"وقد فُرضت سعة {_n(capacity)} في الفترة. ومع السعة لا تصحّ الخاصية عموماً — فقد يلزم "
             "تقسيم الدفعة على فترات — فالمُعلَن هو الأمثل الدقيق بين الخطط التي تحترمها، "
             "باستبعاد الكتل التي لا تحترمها. " if capacity is not None else "")
          + "وتفترض الخطة أن الطلب معلوم. وحيث يكون متنبَّأً به ينبغي لكلفة التخزين أن تحمل مخزون "
            "الأمان الذي يقتضيه خطأ التنبؤ، وإلا بدت الخطة أرخص مما يمكن تشغيلها به.")
    return (ar if lang == "ar" else en), [REFS["wagner_whitin"], REFS["harris"],
                                          REFS["federgruen"], REFS["silver_meal"]]


def _flow(lang, jobs=0, machines=0, makespan=0.0, bound=0.0, proved=False, method="", idle=0.0,
          idle_pct=0.0):
    en = (f"The makespan for {jobs} jobs on {machines} machines is {_n(makespan)} using {method}"
          + (" — the proved optimum. " if proved else
             f", a heuristic answer. The lower bound is {_n(bound)}, so at most "
             f"{100 * (makespan - bound) / max(bound, 1e-9):.1f}% remains. ")
          + (("Johnson's rule is exact for two machines and needs no search at all. A job whose "
              "first operation is shorter than its second belongs early, so the second machine "
              "starts sooner; the rest belong late, ordered so the longest second operation is not "
              "left until the end. Three machines break the argument and the problem becomes "
              "NP-hard, which is a sharp boundary and a useful one to know. ")
             if machines == 2 and proved else
             ("The NEH heuristic inserts jobs longest-first, trying every position and keeping the "
              "best. It is thirty years old and still close to the best known for its cost, which "
              "says something about how little the elaborate alternatives buy. ")
             if not proved else
             "Complete enumeration was affordable at this size, so the answer is exact. ")
          + f"Machines stand idle for {_n(idle)} machine-periods, {idle_pct:.1f}% of the time they "
            "are open. Some of that cannot be removed by any sequence: the second machine cannot "
            "start before the first has finished something, and the last cannot finish before the "
            "last job reaches it. Sequencing moves the rest around; it does not abolish it. "
          + "This is a permutation schedule — every machine takes the jobs in the same order. "
            "Allowing the order to differ between machines can do better in principle and is "
            "rarely practical on a real line, where the work physically queues and overtaking "
            "means handling it twice.")
    ar = (f"زمن الإنجاز الكلي لـ{jobs} مهمة على {machines} آلة هو {_n(makespan)} باستخدام {method}"
          + ("، وهو الأمثل المُبرهَن. " if proved else
             f"، وهو جواب تقريبي. والحدّ الأدنى {_n(bound)}، فلا يبقى أكثر من "
             f"{100 * (makespan - bound) / max(bound, 1e-9):.1f}%. ")
          + (("وقاعدة جونسون دقيقة لآلتين ولا تحتاج بحثاً البتة. فالمهمة التي عمليتها الأولى أقصر "
              "من الثانية موضعها الأول، فتبدأ الآلة الثانية أبكر؛ والباقي موضعه الآخر، مرتَّباً "
              "كيلا تُترَك أطول عمليةٍ ثانية إلى النهاية. وثلاث آلات تكسر الحجة فتصير المسألة صعبة "
              "من الصنف NP، وهو حدٌّ حادّ يفيد معرفته. ")
             if machines == 2 and proved else
             ("وتُدرج خوارزمية NEH المهامّ من الأطول فالأقصر، مجرّبةً كل موضعٍ ومبقيةً على الأفضل. "
              "وعمرها ثلاثون عاماً وما زالت قريبة من أفضل المعروف نظير كلفتها، وفي ذلك دلالةٌ على "
              "قلة ما تشتريه البدائل المعقّدة. ")
             if not proved else
             "وكان التعداد الكامل ميسوراً عند هذا الحجم، فالجواب دقيق. ")
          + f"وتقف الآلات عاطلةً {_n(idle)} فترة-آلة، أي {idle_pct:.1f}% من وقت فتحها. وبعض ذلك لا "
            "يزيله أي ترتيب: فالآلة الثانية لا تبدأ قبل أن تُنهي الأولى شيئاً، والأخيرة لا تنتهي "
            "قبل أن تبلغها آخر مهمة. والترتيب ينقل الباقي ولا يُلغيه. "
          + "وهذا جدول تبديلي — كل آلة تأخذ المهامّ بالترتيب نفسه. والسماح باختلاف الترتيب بين "
            "الآلات قد يكون أفضل نظرياً ونادراً ما يكون عملياً على خط إنتاجٍ حقيقي، حيث يصطفّ "
            "العمل مادياً ويعني التجاوزُ مناولتَه مرتين.")
    return (ar if lang == "ar" else en), [REFS["johnson54"], REFS["nawaz"], REFS["pinedo"],
                                          REFS["garey"]]


def _job(lang, jobs=0, machines=0, makespan=0.0, bound=0.0, proved=False, binaries=0):
    en = (f"The makespan is {_n(makespan)}"
          + (" and it is proved optimal. " if proved else
             ", the best found within the time allowed, not the proved best. ")
          + f"A lower bound of {_n(bound)} holds for any schedule whatever: no plan can finish "
            "before the longest job has done all of its own work, nor before the busiest machine "
            "has done all of its. Neither can be avoided by sequencing. "
          + "The flow shop assumes every job takes the same path through the machines. A job shop "
            "does not, and that is the whole difficulty: when two jobs need the same machine, "
            "which goes first is a binary decision, and there is one for every pair of jobs on "
            f"every machine — {binaries} of them here. The model therefore grows with the square "
            "of the jobs, which is why ten jobs take seconds and twenty are a research problem, "
            "and why the literature on job-shop scheduling is overwhelmingly heuristic. "
          + "Once the sequencing is fixed the start times are not a separate decision: they follow "
            "exactly from the precedences by a longest-path calculation. They are recomputed that "
            "way here rather than taken from the solver, because a solver satisfies its "
            "constraints only to its own tolerance and a schedule that overlaps by a millionth is "
            "wrong on a chart even when it is right in the arithmetic.")
    ar = (f"زمن الإنجاز الكلي {_n(makespan)}"
          + ("، وهو مُبرهَن الأمثلية. " if proved else
             "، وهو أفضل ما وُجد في الوقت المتاح لا الأفضل المُبرهَن. ")
          + f"ويصدق حدٌّ أدنى {_n(bound)} على أي جدولٍ كان: فلا خطة تنتهي قبل أن تُنجز أطولُ مهمة "
            "كل عملها، ولا قبل أن تُنجز أكثرُ الآلات انشغالاً كل عملها. ولا يُتجنَّب أيٌّ منهما "
            "بالترتيب. "
          + "وورشة التدفق تفترض أن كل مهمة تسلك المسار نفسه بين الآلات. وورشة المهامّ لا تفترض "
            "ذلك، وتلك هي الصعوبة كلها: فحين تحتاج مهمتان الآلة نفسها يكون تحديد الأسبق قراراً "
            f"ثنائياً، وثمة واحد لكل زوج مهامّ على كل آلة — {binaries} منها هنا. فينمو النموذج "
            "بمربع عدد المهامّ، ولهذا تستغرق عشر مهامّ ثوانيَ وتكون عشرون مسألةَ بحث، ولهذا يغلب "
            "على أدبيات جدولة ورش المهامّ الطابع الاستدلالي. "
          + "ومتى ثبّت الترتيب لم تعد أزمنة البدء قراراً منفصلاً: فهي تتبع الأسبقيات بالضبط بحساب "
            "أطول مسار. وتُعاد حسابها هكذا هنا لا تُؤخذ من الحلّال، لأن الحلّال لا يستوفي قيوده "
            "إلا إلى تفاوته الخاص، وجدولٌ يتداخل بجزءٍ من مليون خطأٌ على المخطط وإن صحّ حسابياً.")
    return (ar if lang == "ar" else en), [REFS["manne60"], REFS["garey"], REFS["pinedo"],
                                          REFS["taillard"]]


def _bi(lang, policy=0.0, leader=0.0, cost=0.0, switches=None, kind="subsidy", flat=False):
    sw = list(switches or [])
    en = (f"The leader's best {kind} is {_n(policy)}, giving {_n(leader)} on the leader's own "
          f"objective at a public cost of {_n(cost)}. "
          "A subsidy, a tax or an administered price is not a constraint on behaviour — it is an "
          "input to somebody else's optimisation. Modelling it as a constraint assumes the "
          "response, and assuming the response is how policy analysis comes to predict the wrong "
          "thing: the entire purpose of a subsidy is to change what farmers choose to grow, and a "
          "model that holds the cropping pattern fixed cannot see that happening. "
          "The structure here has two levels. The leader sets the instrument; the follower then "
          "solves their own programme with that value in the objective; the leader is scored on "
          "the behaviour that results. The follower's problem is solved exactly at every point on "
          "a grid, so the response curve is traced rather than assumed. "
          + (f"The follower's plan changes at {len(sw)} point(s), the first at {_n(sw[0])}. "
             "Between those points the instrument moves and nothing happens. The response is a "
             "step function, not a smooth curve, and the reason is structural: a linear programme "
             "stays at the same vertex until the subsidy is large enough to make a different one "
             "better, and then the whole plan switches at once. An elasticity estimated between "
             "two steps is zero and one estimated across a step is enormous, and neither describes "
             "the policy. " if sw else
             "The follower's plan never changes anywhere in the range. The instrument is a "
             "transfer, not an incentive: it moves money without moving behaviour. That may well "
             "be the intention, but it should be stated rather than discovered. ")
          + ("One of the flat stretches covers more than a third of the range, and over it more "
             "money buys nothing at all. That is the single most useful thing this model can tell "
             "a policy maker, and it is invisible to any analysis that fixes the cropping pattern "
             "in advance. " if flat else "")
          + "What is exact here is the follower's optimisation at each point; what is approximate "
            "is the grid, so a switch point between two grid values is located only to that "
            "resolution. The grid is reported and can be refined where a threshold matters.")
    ar = (f"أفضل {kind} للقائد هو {_n(policy)}، فيعطي {_n(leader)} على دالته الهدفية بكلفةٍ عامة "
          f"{_n(cost)}. "
          "والدعم أو الضريبة أو السعر المُدار ليس قيداً على السلوك — بل مُدخَل في تحسين شخصٍ آخر. "
          "ونمذجته قيداً تفترض الاستجابة، وافتراض الاستجابة هو كيف يصير تحليل السياسات متنبئاً "
          "بالشيء الخطأ: فغرض الدعم كله تغيير ما يختار المزارعون زراعته، ونموذجٌ يُثبّت النمط "
          "الزراعي لا يستطيع رؤية ذلك يحدث. "
          "وللبنية هنا مستويان. القائد يضبط الأداة؛ ثم يحلّ التابع برنامجه بتلك القيمة في دالته؛ "
          "ويُقيَّم القائد على السلوك الناتج. ويُحلّ برنامج التابع بالضبط عند كل نقطةٍ على شبكة، "
          "فيُرسَم منحنى الاستجابة لا يُفترَض. "
          + (f"وتتغير خطة التابع عند {len(sw)} نقطة، أولاها {_n(sw[0])}. وبين تلك النقاط تتحرك "
             "الأداة ولا يحدث شيء. فالاستجابة دالة درجية لا منحنى أملس، والسبب بنيوي: فالبرنامج "
             "الخطي يبقى عند الرأس نفسه حتى يكبر الدعم بما يكفي لجعل رأسٍ آخر أفضل، فتنقلب الخطة "
             "كلها دفعةً واحدة. ومرونةٌ تُقدَّر بين درجتين تساوي صفراً، وأخرى عبر درجة تساوي رقماً "
             "هائلاً، ولا واحدة منهما تصف السياسة. " if sw else
             "ولا تتغير خطة التابع في أي موضعٍ من المدى. فالأداة تحويلٌ لا حافز: تُحرّك المال ولا "
             "تُحرّك السلوك. وقد يكون ذلك هو المقصود، لكن ينبغي قوله لا اكتشافه. ")
          + ("ويغطي أحد المقاطع المستوية أكثر من ثلث المدى، وفيه لا يشتري المزيد من المال شيئاً "
             "البتة. وهذا أنفع ما يستطيع هذا النموذج قوله لصانع سياسة، وهو غير مرئيٍّ لأي تحليلٍ "
             "يُثبّت النمط الزراعي سلفاً. " if flat else "")
          + "والدقيق هنا هو تحسين التابع عند كل نقطة؛ والتقريبي هو الشبكة، فنقطة تحوّلٍ بين قيمتَي "
            "شبكةٍ لا تُحدَّد إلا بتلك الدقة. والشبكة مُعلَنة ويمكن تنعيمها حيث تهمّ العتبة.")
    return (ar if lang == "ar" else en), [REFS["stackelberg_s"], REFS["bracken"], REFS["candler"],
                                          REFS["colson"]]


def _design(lang, opened=0, total_sites=0, cost=0.0, fixed=0.0, transport=0.0, slack=0.0,
            slack_pct=0.0):
    share = 100 * fixed / max(cost, 1e-9)
    en = (f"{opened} of {total_sites} facilities open at a total cost of {_n(cost)}: {_n(fixed)} "
          f"fixed and {_n(transport)} transport. "
          f"Fixed costs are {share:.0f}% of the total. "
          + ("Transport dominates, so the network wants to be dispersed and the answer is "
             "sensitive to the distance data rather than to the opening costs. "
             if transport > fixed else
             "Opening dominates, so the network wants to be concentrated and the answer turns on "
             "the fixed costs — which are usually the less reliable of the two figures, since a "
             "distance can be measured and a fixed cost has to be estimated. That makes a "
             "sensitivity run on them worth more than one on the distances. ")
          + "This is facility location with quantities rather than assignments, which is the right "
            "model for anything divisible: a market can draw from two stores at once, and the "
            "question is how much from each. The opening decision stays binary, so the problem is "
            "genuinely mixed — continuous flows tied to yes-or-no openings by the constraint that "
            "nothing ships from a facility that is not open. "
          + f"The open facilities carry {_n(slack)} of spare capacity, {slack_pct:.0f}% of what is "
            "open. Capacity comes in lumps, so some slack is unavoidable; a great deal of it means "
            "a smaller facility size would fit this demand better — a design question the model as "
            "posed cannot answer, because it chooses among the sizes it is given. "
          + "The whole plan is static. It assumes demand as it is now, and a facility opened today "
            "will stand for twenty years, so the honest use of a model like this is to test a "
            "shortlist against several demand futures rather than to produce one optimal network.")
    ar = (f"فُتحت {opened} من {total_sites} منشأة بكلفةٍ كلية {_n(cost)}: {_n(fixed)} ثابتة "
          f"و{_n(transport)} نقل. والكلف الثابتة {share:.0f}% من المجموع. "
          + ("والنقل هو المهيمن، فتميل الشبكة إلى التشتت ويكون الجواب حساساً لبيانات المسافة لا "
             "لكلف الفتح. "
             if transport > fixed else
             "والفتح هو المهيمن، فتميل الشبكة إلى التركّز ويتوقف الجواب على الكلف الثابتة — وهي "
             "عادةً أقلّ الرقمين موثوقية، إذ تُقاس المسافة وتُقدَّر الكلفة الثابتة. وذلك يجعل "
             "تحليل حساسيةٍ عليها أنفع من واحدٍ على المسافات. ")
          + "وهذا تحديد مواقع بالكميات لا بالتخصيص، وهو النموذج الصحيح لكل ما هو قابل للقسمة: "
            "فالسوق قد يسحب من مخزنين معاً، والسؤال كم من كلٍّ منهما. ويبقى قرار الفتح ثنائياً، "
            "فالمسألة مختلطة حقاً — تدفقات مستمرة مربوطة بفتحٍ نعم-أو-لا بقيدٍ يمنع الشحن من منشأةٍ "
            "غير مفتوحة. "
          + f"وتحمل المنشآت المفتوحة {_n(slack)} من السعة الفائضة، أي {slack_pct:.0f}% مما هو "
            "مفتوح. والسعة تأتي كُتَلاً، فبعض الفائض حتمي؛ وكثرته تعني أن حجم منشأةٍ أصغر كان "
            "ليناسب هذا الطلب أكثر — وهو سؤال تصميمٍ لا يجيبه النموذج بصيغته، لأنه يختار بين "
            "الأحجام المعطاة له. "
          + "والخطة كلها ساكنة. تفترض الطلب كما هو الآن، والمنشأة المفتوحة اليوم تبقى عشرين عاماً، "
            "فالاستعمال الصادق لنموذجٍ كهذا اختبار قائمةٍ قصيرة في مقابل عدة مستقبلاتٍ للطلب لا "
            "إنتاج شبكةٍ مثلى واحدة.")
    return (ar if lang == "ar" else en), [REFS["geoffrion"], REFS["chopra"], REFS["shapiro"],
                                          REFS["daskin"]]


def code(kind: str, **kw) -> dict:
    """Python, R and Stata for the model on screen, with an honest note on what each can do."""
    if kind in ("tsp", "vrp"):
        py = ["from analytics import supply as su",
              "from data import samples as smp",
              "v = smp.village_network_demo()",
              'D = su.distances(v[["lat", "lon"]], kind="haversine", names=v["village"])',
              "# exact below about a dozen points, heuristic with a lower bound above",
              'r = su.tsp(D)',
              'print(r["sequence"], r["length"], r["proved optimal"])',
              "# with loads and vehicles it becomes a routing problem:",
              'q = v["demand (t)"].to_numpy()',
              'rt = su.vrp(D, demand=q, capacity=12.0, depot="Depot")',
              'print(rt["table"])        # one row per vehicle, with the spare capacity',
              'for n in rt["note"]: print("*", n)']
        r = ["# TSP: TSP for the exact and heuristic solvers; the concorde interface for large ones",
             "# install.packages(c('TSP', 'sf'))",
             "library(TSP)",
             "d <- as.dist(D)                      # a distance matrix",
             "tour <- solve_TSP(TSP(d), method = 'two_opt', rep = 20)",
             "tour_length(TSP(d), tour); labels(tour)",
             "solve_TSP(TSP(d), method = 'concorde')    # exact, if concorde is installed",
             "",
             "# VRP: no mature CRAN package; the savings method is twenty lines",
             "# start with one route per customer, then merge by the saving",
             "#   s(i,j) = d(0,i) + d(0,j) - d(i,j)",
             "# taking merges in decreasing order and rejecting those that break capacity.",
             "# For anything serious, call OR-Tools or VROOM from R via reticulate.",
             "# Distances: use osrm::osrmTable() for real road distances. Straight-line distance",
             "# understates rural travel by 20-40%, and the error is not uniform, so it changes",
             "# the ROUTE and not only its length."]
        stt = ["* Stata has no routing commands. -traveling- on SSC does a small TSP; anything",
               "* larger belongs in Python or R, and the honest recommendation is to use them.",
               "mata:",
               "// the savings method, which is short enough to write out:",
               "// 1. s(i,j) = D[1,i] + D[1,j] - D[i,j] for every pair (node 1 is the depot)",
               "// 2. sort the savings in decreasing order",
               "// 3. merge the routes containing i and j when i and j are both route ends",
               "//    and the combined load fits the vehicle",
               "// 4. resequence each finished route as a small TSP",
               "end",
               "* Whatever the tool, report a lower bound beside the answer. Routing is NP-hard,",
               "* so a number with no bound beside it is a number of unknown quality — and",
               "* calling a heuristic route 'optimal' is the commonest error in the applied work."]
    elif kind == "location":
        py = ["from analytics import supply as su",
              "# one row per village, one column per candidate site",
              'pm = su.location(D, p=3, kind="p-median", demand=w)      # least total distance',
              'pc = su.location(D, p=3, kind="p-center", demand=w)      # least worst distance',
              'print(pm["opened"], pm["max distance"])',
              'print(pc["opened"], pc["max distance"])    # compare: this is the price of fairness',
              'sc = su.location(D, kind="set-covering", radius=25.0)    # cover everyone',
              'mc = su.location(D, p=2, kind="maximal-covering", radius=25.0, demand=w)',
              'uf = su.location(D, kind="uflp", demand=w, fixed=f)      # it chooses p itself']
        r = ["# all five are small integer programmes; ompr writes them readably over any solver",
             "# install.packages(c('ompr', 'ompr.roi', 'ROI.plugin.glpk'))",
             "library(ompr); library(ompr.roi); library(ROI.plugin.glpk)",
             "n <- nrow(D); m <- ncol(D)",
             "pmedian <- MIPModel() |>",
             "  add_variable(x[i, j], i = 1:n, j = 1:m, type = 'binary') |>",
             "  add_variable(y[j], j = 1:m, type = 'binary') |>",
             "  set_objective(sum_over(w[i] * D[i, j] * x[i, j], i = 1:n, j = 1:m), 'min') |>",
             "  add_constraint(sum_over(x[i, j], j = 1:m) == 1, i = 1:n) |>",
             "  add_constraint(x[i, j] <= y[j], i = 1:n, j = 1:m) |>",
             "  add_constraint(sum_over(y[j], j = 1:m) == p) |>",
             "  solve_model(with_ROI(solver = 'glpk'))",
             "get_solution(pmedian, y[j])",
             "# p-center replaces the objective with min z and adds z >= sum_j D[i,j] x[i,j].",
             "# Run both and report the worst distance under each: the gap is the price of equity."]
        stt = ["* The integer programme is written directly in Mata, or through -lpsolve- on SSC.",
               "mata:",
               "// p-median: min sum_ij w_i d_ij x_ij",
               "//   s.t. sum_j x_ij = 1 for every i ; x_ij <= y_j ; sum_j y_j = p ; binary",
               "// p-center: min z  s.t. the same assignment constraints and",
               "//   z >= sum_j d_ij x_ij for every i",
               "end",
               "* Report the worst distance AND the average under whichever objective was used.",
               "* A p-median plan that is excellent on average can leave one village twice as far",
               "* from a store as anyone else, and the objective will not notice."]
    elif kind == "lotsize":
        py = ["from analytics import supply as su",
              "d = [120, 0, 340, 80, 0, 210, 460, 90]      # demand by period",
              "r = su.wagner_whitin(d, setup=600.0, holding=2.5)",
              'print(r["table"])          # produce, closing stock and the cost of each period',
              'print(r["comparison"])     # against lot-for-lot and one big run',
              'for n in r["note"]: print("*", n)']
        r = ["# the recursion is twenty lines; SCperf and inventorize wrap it",
             "# install.packages('SCperf')",
             "library(SCperf)",
             "WW(demand = c(120, 0, 340, 80, 0, 210, 460, 90), K = 600, h = 2.5)",
             "",
             "# or written out, which shows the Wagner-Whitin property doing the work:",
             "ww <- function(d, K, h) {",
             "  T <- length(d); best <- c(0, rep(Inf, T)); arc <- integer(T + 1)",
             "  for (j in 1:T) for (i in 1:j) {",
             "    hold <- sum(h * (seq(i, j) - i) * d[i:j])",
             "    if (best[i] + K + hold < best[j + 1]) {",
             "      best[j + 1] <- best[i] + K + hold; arc[j + 1] <- i - 1",
             "    }",
             "  }",
             "  best[T + 1]",
             "}",
             "# A run always covers whole periods, never part of one, so only the cut points",
             "# have to be searched. That is what makes an exact answer cost O(T^2)."]
        stt = ["* No Stata command. The recursion in Mata is short and exact:",
               "mata:",
               "d = (120, 0, 340, 80, 0, 210, 460, 90); K = 600; h = 2.5",
               "T = cols(d); best = (0, J(1, T, .)); arc = J(1, T + 1, 0)",
               "for (j = 1; j <= T; j++) {",
               "    for (i = 1; i <= j; i++) {",
               "        hold = 0",
               "        for (t = i; t <= j; t++) hold = hold + h * (t - i) * d[t]",
               "        if (best[i] + K + hold < best[j + 1] | best[j + 1] == .) {",
               "            best[j + 1] = best[i] + K + hold; arc[j + 1] = i - 1",
               "        }",
               "    }",
               "}",
               "best[T + 1]",
               "end",
               "* Do not use the EOQ here. It assumes demand arrives at a constant rate, so it",
               "* cannot see that producing just before a peak is cheap and just after it is dear."]
    elif kind in ("flowshop", "jobshop"):
        py = ["from analytics import supply as su",
              "P = [[5, 3], [1, 7], [9, 2], [4, 6]]        # jobs x machines",
              "r = su.flow_shop(P)                          # Johnson's rule: exact for 2 machines",
              'print(r["order"], r["makespan"], r["proved optimal"])',
              'print(r["gantt"])',
              "# a general job shop, each job with its own route:",
              "R = [[0, 1, 2], [1, 0, 2], [2, 1, 0]]",
              "P2 = [[3, 2, 4], [2, 5, 1], [4, 3, 2]]",
              'j = su.job_shop(R, P2, time_limit=30)',
              'print(j["makespan"], j["proved optimal"])']
        r = ["# scheduling in R is thin; the models are short enough to write",
             "# Johnson's rule for two machines, which is exact:",
             "johnson <- function(P) {",
             "  first <- which(P[, 1] <= P[, 2]); last <- which(P[, 1] > P[, 2])",
             "  c(first[order(P[first, 1])], last[order(-P[last, 2])])",
             "}",
             "# the makespan of a permutation schedule, by forward recursion:",
             "makespan <- function(P, o) {",
             "  C <- matrix(0, length(o), ncol(P))",
             "  for (a in seq_along(o)) for (k in seq_len(ncol(P)))",
             "    C[a, k] <- max(if (a > 1) C[a-1, k] else 0, if (k > 1) C[a, k-1] else 0) + P[o[a], k]",
             "  C[length(o), ncol(P)]",
             "}",
             "# for a job shop, write the disjunctive MILP in ompr: one binary per pair of jobs",
             "# per machine, linked by a big-M. Keep M as small as a valid bound allows — a loose",
             "# big-M weakens the relaxation and the solve takes far longer for the same answer."]
        stt = ["* Nothing in Stata. Johnson's rule is four lines of Mata; a job shop is not,",
               "* and belongs in a solver.",
               "mata:",
               "P = (5, 3 \\ 1, 7 \\ 9, 2 \\ 4, 6)",
               "first = select(1::rows(P), P[., 1] :<= P[., 2])",
               "last  = select(1::rows(P), P[., 1] :>  P[., 2])",
               "order = (sort((first, P[first, 1]), 2)[., 1] \\",
               "         sort((last,  -P[last, 2]), 2)[., 1])",
               "order'",
               "end",
               "* Two machines are exact and easy; three are NP-hard. That boundary is sharp and",
               "* worth knowing before promising an optimal schedule for a real line."]
    elif kind == "bilevel":
        py = ["from analytics import supply as su",
              "# the follower: a farm choosing a cropping pattern under a land constraint",
              "r = su.bilevel(leader_values=[1.0, 0.0],        # the leader only values wheat",
              "               follower_obj=[10.0, 14.0],       # margins before any subsidy",
              "               A=[[1.0, 1.0]], b=[100.0],       # 100 feddan of land",
              '               policy_range=(0, 10), steps=81, kind="subsidy",',
              '               leader_cost=[1.0, 0.0], names=["wheat", "maize"])',
              'print(r["switch points"])      # where behaviour actually changes',
              'print(r["curve"])              # the whole response, not just the optimum',
              "# plot the curve: the steps are the finding, not the optimum"]
        r = ["# no CRAN package for bilevel programming; the grid approach is the practical one",
             "library(lpSolve)",
             "policy <- seq(0, 10, length.out = 81)",
             "out <- t(sapply(policy, function(p) {",
             "  obj <- c(10 + p, 14)                 # the subsidy enters the FOLLOWER's objective",
             "  s <- lp('max', obj, matrix(c(1, 1), 1), '<=', 100)",
             "  c(policy = p, wheat = s$solution[1], maize = s$solution[2])",
             "}))",
             "plot(out[, 'policy'], out[, 'wheat'], type = 's')   # type='s' — it IS a step function",
             "# The alternative — fixing the cropping pattern and applying the subsidy to it —",
             "# assumes the answer. A model that cannot change what is grown cannot evaluate a",
             "# policy whose whole purpose is to change what is grown."]
        stt = ["* No Stata command for bilevel programming. The grid loop is straightforward:",
               "forvalues p = 0(0.125)10 {",
               "    * solve the follower's LP with the subsidy in its objective",
               "    * record the resulting plan and the leader's objective",
               "}",
               "* then plot the response. Use a step plot: -twoway line, connect(stairstep)-.",
               "* A smooth line through a step function invents an elasticity that does not exist."]
    else:  # network design
        py = ["from analytics import supply as su",
              "r = su.network_design(fixed=[300, 250, 400],",
              "                      capacity=[100, 120, 90],",
              "                      supply_cost=[[4, 6, 9], [7, 3, 5], [8, 5, 2]],",
              "                      demand=[60, 80, 70],",
              '                      plants=["Beheira", "Sharqia", "Minya"],',
              '                      markets=["Cairo", "Alex", "Assiut"])',
              'print(r["opened"]); print(r["flows"])',
              'print(r["table"])      # utilisation, so the spare capacity is visible']
        r = ["library(ompr); library(ompr.roi); library(ROI.plugin.glpk)",
             "m <- MIPModel() |>",
             "  add_variable(x[i, j], i = 1:np, j = 1:nm, lb = 0) |>",
             "  add_variable(y[i], i = 1:np, type = 'binary') |>",
             "  set_objective(sum_over(C[i, j] * x[i, j], i = 1:np, j = 1:nm) +",
             "                sum_over(f[i] * y[i], i = 1:np), 'min') |>",
             "  add_constraint(sum_over(x[i, j], i = 1:np) == d[j], j = 1:nm) |>",
             "  add_constraint(sum_over(x[i, j], j = 1:nm) <= cap[i] * y[i], i = 1:np) |>",
             "  solve_model(with_ROI('glpk'))",
             "# Run it against several demand futures rather than once. A facility opened today",
             "# stands for twenty years, and the optimal network for this year's demand is not",
             "# the robust one."]
        stt = ["* -lpsolve- on SSC, or the model written in Mata. The structure:",
               "*   min  sum_ij c_ij x_ij + sum_i f_i y_i",
               "*   s.t. sum_i x_ij = d_j        (every market served)",
               "*        sum_j x_ij <= cap_i y_i (nothing ships from a closed plant)",
               "*        x >= 0, y binary",
               "* Report the utilisation of each open facility. Heavy spare capacity means the",
               "* available facility SIZES do not fit the demand, which is a design question the",
               "* model cannot answer because it only chooses among the sizes it is given."]
    return {"Python": "\n".join(py), "R": "\n".join(r), "Stata": "\n".join(stt)}
