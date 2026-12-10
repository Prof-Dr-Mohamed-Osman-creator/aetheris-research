# ==========================================
# Aetheris Research - v2.0 methodology, references, interpretation and code
# ==========================================
"""Reporting for the operations-research wing: linear and integer programming, transportation and
assignment, networks and project scheduling."""
from __future__ import annotations

import numpy as np

REFS = {
    "dantzig": "Dantzig, G. B. (1963). Linear Programming and Extensions. Princeton University Press.",
    "kantorovich": "Kantorovich, L. V. (1939). Mathematical Methods of Organizing and Planning Production. "
                   "Translated in Management Science, 6(4), 366–422 (1960).",
    "hillier": "Hillier, F. S. & Lieberman, G. J. (2021). Introduction to Operations Research (11th ed.). "
               "McGraw-Hill.",
    "taha": "Taha, H. A. (2017). Operations Research: An Introduction (10th ed.). Pearson.",
    "winston": "Winston, W. L. (2004). Operations Research: Applications and Algorithms (4th ed.). "
               "Brooks/Cole.",
    "bazaraa": "Bazaraa, M. S., Jarvis, J. J. & Sherali, H. D. (2010). Linear Programming and Network "
               "Flows (4th ed.). Wiley.",
    "chvatal": "Chvátal, V. (1983). Linear Programming. W. H. Freeman.",
    "bland": "Bland, R. G. (1977). New finite pivoting rules for the simplex method. Mathematics of "
             "Operations Research, 2(2), 103–107.",
    "gale": "Gale, D., Kuhn, H. W. & Tucker, A. W. (1951). Linear programming and the theory of games. In "
            "T. C. Koopmans (Ed.), Activity Analysis of Production and Allocation (pp. 317–329). Wiley.",
    "koopmans": "Koopmans, T. C. (1951). Analysis of production as an efficient combination of activities. "
                "In Activity Analysis of Production and Allocation (pp. 33–97). Wiley.",
    "charnes": "Charnes, A. & Cooper, W. W. (1961). Management Models and Industrial Applications of "
               "Linear Programming. Wiley.",
    "heady": "Heady, E. O. & Candler, W. (1958). Linear Programming Methods. Iowa State University Press.",
    "hazell": "Hazell, P. B. R. & Norton, R. D. (1986). Mathematical Programming for Economic Analysis in "
              "Agriculture. Macmillan.",
    "higgs": "Huangfu, Q. & Hall, J. A. J. (2018). Parallelizing the dual revised simplex method. "
             "Mathematical Programming Computation, 10(1), 119–142.",
    "land": "Land, A. H. & Doig, A. G. (1960). An automatic method of solving discrete programming "
            "problems. Econometrica, 28(3), 497–520.",
    "gomory": "Gomory, R. E. (1958). Outline of an algorithm for integer solutions to linear programs. "
              "Bulletin of the American Mathematical Society, 64(5), 275–278.",
    "balas": "Balas, E. (1965). An additive algorithm for solving linear programs with zero-one "
             "variables. Operations Research, 13(4), 517–546.",
    "nemhauser": "Nemhauser, G. L. & Wolsey, L. A. (1988). Integer and Combinatorial Optimization. Wiley.",
    "wolsey": "Wolsey, L. A. (2020). Integer Programming (2nd ed.). Wiley.",
    "martello": "Martello, S. & Toth, P. (1990). Knapsack Problems: Algorithms and Computer "
                "Implementations. Wiley.",
    "toregas": "Toregas, C., Swain, R., ReVelle, C. & Bergman, L. (1971). The location of emergency "
               "service facilities. Operations Research, 19(6), 1363–1373.",
    "balinski": "Balinski, M. L. (1965). Integer programming: methods, uses, computation. Management "
                "Science, 12(3), 253–313.",
    "hitchcock": "Hitchcock, F. L. (1941). The distribution of a product from several sources to numerous "
                 "localities. Journal of Mathematics and Physics, 20(1–4), 224–230.",
    "vogel": "Reinfeld, N. V. & Vogel, W. R. (1958). Mathematical Programming. Prentice-Hall.",
    "dantzigtr": "Dantzig, G. B. (1951). Application of the simplex method to a transportation problem. In "
                 "T. C. Koopmans (Ed.), Activity Analysis of Production and Allocation (pp. 359–373). Wiley.",
    "kuhn": "Kuhn, H. W. (1955). The Hungarian method for the assignment problem. Naval Research Logistics "
            "Quarterly, 2(1–2), 83–97.",
    "munkres": "Munkres, J. (1957). Algorithms for the assignment and transportation problems. Journal of "
               "the Society for Industrial and Applied Mathematics, 5(1), 32–38.",
    "konig": "Kőnig, D. (1931). Graphok és matrixok. Matematikai és Fizikai Lapok, 38, 116–119.",
    "dijkstra": "Dijkstra, E. W. (1959). A note on two problems in connexion with graphs. Numerische "
                "Mathematik, 1(1), 269–271.",
    "bellman": "Bellman, R. (1958). On a routing problem. Quarterly of Applied Mathematics, 16(1), 87–90.",
    "floyd": "Floyd, R. W. (1962). Algorithm 97: shortest path. Communications of the ACM, 5(6), 345.",
    "prim": "Prim, R. C. (1957). Shortest connection networks and some generalizations. Bell System "
            "Technical Journal, 36(6), 1389–1401.",
    "kruskal": "Kruskal, J. B. (1956). On the shortest spanning subtree of a graph and the traveling "
               "salesman problem. Proceedings of the American Mathematical Society, 7(1), 48–50.",
    "ford": "Ford, L. R. & Fulkerson, D. R. (1956). Maximal flow through a network. Canadian Journal of "
            "Mathematics, 8, 399–404.",
    "edmonds": "Edmonds, J. & Karp, R. M. (1972). Theoretical improvements in algorithmic efficiency for "
               "network flow problems. Journal of the ACM, 19(2), 248–264.",
    "ahuja": "Ahuja, R. K., Magnanti, T. L. & Orlin, J. B. (1993). Network Flows: Theory, Algorithms and "
             "Applications. Prentice-Hall.",
    "kelley": "Kelley, J. E. & Walker, M. R. (1959). Critical-path planning and scheduling. Proceedings of "
              "the Eastern Joint Computer Conference, 160–173.",
    "malcolm": "Malcolm, D. G., Roseboom, J. H., Clark, C. E. & Fazar, W. (1959). Application of a "
               "technique for research and development program evaluation. Operations Research, 7(5), "
               "646–669.",
    "fulkerson": "Fulkerson, D. R. (1961). A network flow computation for project cost curves. Management "
                 "Science, 7(2), 167–178.",
    "kelleycost": "Kelley, J. E. (1961). Critical-path planning and scheduling: mathematical basis. "
                  "Operations Research, 9(3), 296–320.",
    "macrimmon": "MacCrimmon, K. R. & Ryavec, C. A. (1964). An analytical study of the PERT assumptions. "
                 "Operations Research, 12(1), 16–37.",
    "schonberger": "Schonberger, R. J. (1981). Why projects are 'always' late: a rationale based on manual "
                   "simulation of a PERT/CPM network. Interfaces, 11(5), 66–70.",
    "vanslyke": "Van Slyke, R. M. (1963). Monte Carlo methods and the PERT problem. Operations Research, "
                "11(5), 839–860.",
    "pmi": "Project Management Institute (2021). A Guide to the Project Management Body of Knowledge "
           "(PMBOK Guide) (7th ed.). PMI.",
    "burgess": "Burgess, A. R. & Killebrew, J. B. (1962). Variation in activity level on a cyclical arrow "
               "diagram. Journal of Industrial Engineering, 13(2), 76–83.",
}


def methodology(topic: str, lang: str = "en", **kw) -> tuple[str, list]:
    """The first parameter is named `topic`, not `kind`, so a reporter below may take a `kind` of
    its own (a dynamic-programming variant, a location model) without colliding with it. That
    collision is silent in the worst way: Streamlit's guard turns the TypeError into a warning and
    the page renders empty.
    """
    return {"lp": _lp, "milp": _milp, "transport": _transport, "assignment": _assignment,
            "network": _network, "cpm": _cpm, "crash": _crash}[topic](lang, **kw)


def _n(x) -> str:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    if not np.isfinite(x):
        return "∞" if x > 0 else "−∞"
    return str(int(round(x))) if abs(x - round(x)) < 1e-9 else f"{x:,.4g}"


# --------------------------------------------------------------------------------------------- LP
def _lp(lang, sense="max", n=0, m=0, z=0.0, binding=(), method="two-phase", degenerate=False,
        alternates=False, **kw):
    en = (f"The decision problem was written as a linear programme in {n} variables and {m} constraints and "
          f"{'maximised' if sense == 'max' else 'minimised'} by the simplex method"
          + (f" ({method}, because artificial variables were needed to reach a first feasible basis)"
             if method != "simplex" else "")
          + f". The optimum is {_n(z)}. "
            "Linearity is the assumption to declare: both the objective and the constraints are taken to be "
            "proportional and additive, so a doubled activity doubles its contribution and its use of every "
            "resource, and activities do not interact. "
          + (f"{len(binding)} constraint(s) are binding at the optimum — "
             + ", ".join(map(str, binding))
             + " — and these are what limit the objective; the rest leave spare capacity and have a shadow "
               "price of zero. " if len(binding) else "")
          + "Sensitivity analysis was carried out rather than reporting the optimum alone, because a plan "
            "is only useful if one knows how far the data may be wrong before the answer changes: the "
            "shadow price of each constraint says what one more unit of that resource is worth, the range "
            "over each right-hand side says how far it holds, and the range over each objective "
            "coefficient says how far a price may move before the plan itself should change. "
          + ("The optimal vertex is degenerate, so the shadow prices are not unique: the worth of relaxing "
             "a constraint by a unit differs from the cost of tightening it by one, and both figures are "
             "reported. " if degenerate else "")
          + ("More than one plan attains the same optimum, so the choice among them may rest on criteria "
             "outside the model. " if alternates else "")
          + "The dual problem is reported beside the primal, since its solution is the vector of shadow "
            "prices and complementary slackness ties the two together: a resource with spare capacity is "
            "worth nothing at the margin, and an activity worth using earns exactly its cost in imputed "
            "resource value.")
    ar = (f"صِيغت مسألة القرار برمجةً خطية في {n} متغيّراً و{m} قيداً، و"
          f"{'عُظِّمت' if sense == 'max' else 'صُغِّرت'} بطريقة السمبلكس"
          + (f" ({'المرحلتين' if method == 'two-phase' else 'المعاقبة الكبرى'}، لأن الوصول إلى أول أساس "
             "ممكن احتاج متغيّرات اصطناعية)" if method != "simplex" else "")
          + f". وبلغت القيمة المثلى {_n(z)}. "
            "والخطّية هي الافتراض الذي يجب التصريح به: فدالة الهدف والقيود تُفترض متناسبة وجمعية، فمضاعفة "
            "النشاط تضاعف إسهامه واستخدامه لكل مورد، ولا تتفاعل الأنشطة بعضها مع بعض. "
          + (f"و{len(binding)} من القيود مُلزِمة عند الحل الأمثل — "
             + "، ".join(map(str, binding))
             + " — وهي التي تحدّ من دالة الهدف؛ وما عداها فيه طاقة عاطلة وسعره الظلي صفر. "
             if len(binding) else "")
          + "وأُجري تحليل الحساسية ولم يُكتفَ بالحل الأمثل، لأن الخطة لا تنفع إلا إذا عُرف مدى ما تتحمّله من "
            "خطأ في البيانات قبل أن تتغيّر: فالسعر الظلي لكل قيد يبيّن قيمة الوحدة الإضافية من ذلك المورد، "
            "ومدى الطرف الأيمن يبيّن إلى أي حدٍّ يصحّ ذلك السعر، ومدى معامل دالة الهدف يبيّن كم يتحرّك السعر "
            "قبل أن يجب تغيير الخطة نفسها. "
          + ("والحل الأمثل منحلّ (degenerate)، فالأسعار الظلية غير وحيدة: قيمة إرخاء القيد بوحدة تختلف عن "
             "تكلفة تشديده بوحدة، وكلتا القيمتين معروضة. " if degenerate else "")
          + ("ويوجد أكثر من خطة تبلغ القيمة المثلى نفسها، فيصحّ الاختيار بينها بمعايير خارج الأنموذج. "
             if alternates else "")
          + "وتُعرض المسألة الثنائية إلى جانب الأصلية، لأن حلّها هو متجه الأسعار الظلية، ويربط بينهما "
            "التراخي المتكامل: فالمورد ذو الطاقة العاطلة لا قيمة حدية له، والنشاط الذي يستحق التشغيل "
            "يكسب بالضبط ما يعادل تكلفته من القيمة المنسوبة للموارد.")
    keys = ["dantzig", "kantorovich", "hillier", "taha", "bazaraa", "chvatal", "gale", "koopmans",
            "charnes", "higgs"]
    if kw.get("agricultural"):
        keys += ["heady", "hazell"]
    return (ar if lang == "ar" else en), [REFS[k] for k in keys]


def _milp(lang, n=0, n_int=0, n_bin=0, z=0.0, relax=0.0, gap=0.0, nodes=0, family=None, **kw):
    en = (f"Because {n_int} of the {n} variables must take whole values"
          + (f" and {n_bin} of them are yes-or-no decisions" if n_bin else "")
          + ", the problem is an integer programme and was solved by branch and bound. The linear "
            f"relaxation gives {_n(relax)}, which bounds what any integer solution can reach; the integer "
            f"optimum is {_n(z)}, a difference of {100 * gap:.2f}% that is the cost of indivisibility. "
          + f"{nodes} node(s) were examined: at each one a fractional variable was split into two branches, "
            "and a branch was closed as soon as its own relaxation could no longer beat the best integer "
            "solution in hand — which is what makes the search finite without enumerating every "
            "combination. "
          + ("The rounded linear solution is not reported as an answer, because rounding a relaxation can "
             "give an infeasible plan or miss the integer optimum entirely; the branch-and-bound solution "
             "is the optimum. ")
          + ("Sensitivity analysis in the usual sense is not reported: shadow prices are derivatives of a "
             "continuous optimum, and an integer optimum moves in steps, so the model was re-solved under "
             "the changed conditions instead."
             if not kw.get("no_sens_note") else ""))
    ar = (f"ولأن {n_int} من المتغيّرات الـ{n} يجب أن تأخذ قيماً صحيحة"
          + (f" ومنها {n_bin} قرارات بنعم أو لا" if n_bin else "")
          + "، فالمسألة برمجة صحيحة، وحُلّت بطريقة الفرع والحد. ويعطي الارتخاء الخطي "
            f"{_n(relax)}، وهو حدٌّ لا يتجاوزه أي حل صحيح؛ والقيمة الصحيحة المثلى {_n(z)}، "
            f"بفرق {100 * gap:.2f}% هو ثمن عدم القابلية للتجزئة. "
          + f"وفُحصت {nodes} عقدة: في كل عقدة قُسِّم متغيّر كسري إلى فرعين، وأُغلق الفرع بمجرد أن يعجز "
            "ارتخاؤه عن التفوّق على أفضل حل صحيح متوافر — وهذا ما يجعل البحث منتهياً دون حصر كل التباديل. "
          + "ولم يُعتمد تقريب الحل الخطي جواباً، لأن تقريب الارتخاء قد يعطي خطةً غير ممكنة أو يفوّت الحل "
            "الصحيح الأمثل؛ وحل الفرع والحد هو الأمثل. "
          + ("ولم يُعرض تحليل الحساسية بمعناه المعتاد: فالأسعار الظلية مشتقات لحلٍّ متصل، والحل الصحيح "
             "يتحرّك على درجات، فأُعيد حلّ الأنموذج في الظروف المتغيّرة بدلاً من ذلك."
             if not kw.get("no_sens_note") else ""))
    keys = ["land", "gomory", "nemhauser", "wolsey", "hillier", "taha", "winston"]
    keys += {"knapsack": ["martello"], "set covering": ["toregas"], "fixed charge": ["balinski"],
             "facility location": ["toregas", "balinski"]}.get(family, [])
    return (ar if lang == "ar" else en), [REFS[k] for k in dict.fromkeys(keys)]


def _transport(lang, m=0, n=0, total=0.0, sense="min", start="vogel", iterations=0, balanced=True,
               degenerate=False, alternate=False, prohibited=False, **kw):
    starts = {"vogel": ("Vogel's approximation", "طريقة فوجل التقريبية"),
              "least cost": ("the least-cost rule", "قاعدة أقل تكلفة"),
              "nw": ("the north-west corner rule", "قاعدة الركن الشمالي الغربي"),
              "north-west": ("the north-west corner rule", "قاعدة الركن الشمالي الغربي")}
    sname = starts.get(str(start).lower(), (str(start), str(start)))
    en = (f"Shipments from {m} source(s) to {n} destination(s) were planned as a transportation problem — a "
          "linear programme whose special structure allows a tabular solution. An initial feasible "
          f"allocation was obtained by {sname[0]}, which was then tested and improved by the MODI (u-v) "
          f"method: potentials uᵢ and vⱼ are solved from uᵢ + vⱼ = cᵢⱼ over the occupied cells, and an "
          "unoccupied cell whose improvement index cᵢⱼ − uᵢ − vⱼ is negative shows that shipping along it "
          "would lower the total. The entering cell forms one closed loop with the occupied cells, and "
          "units are shifted round that loop until a cell empties. "
          + (f"{iterations} iteration(s) were needed, and the optimal total is {_n(total)}. "
             if iterations else f"The initial allocation was already optimal, at {_n(total)}. ")
          + ("" if balanced else
             "Supply and demand were not equal, so a dummy row or column at zero cost was added to balance "
             "the problem; what the dummy carries is supply left unshipped or demand left unmet, not a real "
             "movement. ")
          + ("A basis of m + n − 1 occupied cells is required; the solution has fewer, so a zero allocation "
             "was carried to complete it. This degeneracy changes nothing shipped. " if degenerate else "")
          + ("An unoccupied cell has an improvement index of exactly zero, so an equally cheap plan exists "
             "and the choice between them may rest on other grounds. " if alternate else "")
          + ("Routes that cannot be used were given a prohibitive cost so that no optimal plan selects "
             "them. " if prohibited else "")
          + ("Profit was maximised by converting each payoff into the regret of not using the best route "
             "and minimising that. " if sense == "max" else "")
          + "The answer was confirmed against a network simplex solution of the same programme.")
    ar = (f"خُطِّط النقل من {m} مصدراً إلى {n} جهةً كمسألة نقل — وهي برمجة خطية تتيح بنيتها الخاصة حلاً "
          f"جدولياً. فاستُخرج حلٌّ ابتدائي ممكن بـ{sname[1]}، ثم اختُبر وحُسِّن بطريقة التوزيع المعدَّلة "
          f"(MODI أو u-v): تُحَل الجهود uᵢ وvⱼ من المعادلة uᵢ + vⱼ = cᵢⱼ على الخلايا المشغولة، فتدلّ خلية "
          "غير مشغولة مؤشر تحسينها cᵢⱼ − uᵢ − vⱼ سالبٌ على أن النقل عبرها يخفّض الإجمالي. وتكوّن الخلية "
          "الداخلة حلقةً مغلقة واحدة مع الخلايا المشغولة، فتُنقل الوحدات حول تلك الحلقة حتى تَفرُغ خلية. "
          + (f"واحتاج الأمر {iterations} تكرارة، والإجمالي الأمثل {_n(total)}. " if iterations
             else f"وكان التوزيع الابتدائي أمثل بالفعل، عند {_n(total)}. ")
          + ("" if balanced else
             "ولم يتساوَ العرض والطلب، فأُضيف صفٌّ أو عمود صوري بتكلفة صفرية لموازنة المسألة؛ وما يحمله "
             "الصوري هو عرضٌ لم يُنقل أو طلبٌ لم يُلبَّ، لا حركةً حقيقية. ")
          + ("ويلزم أساسٌ من m + n − 1 خلية مشغولة، وفي الحل أقل من ذلك، فحُمِلت خلية بتخصيص صفري لإكماله. "
             "وهذا الانحلال لا يغيّر شيئاً من المنقول. " if degenerate else "")
          + ("ومؤشر التحسين لخلية غير مشغولة صفرٌ تماماً، فتوجد خطة بالتكلفة نفسها، ويصحّ الاختيار بينهما "
             "بمعايير أخرى. " if alternate else "")
          + ("وأُعطيت المسارات الممنوعة تكلفةً زاجرة حتى لا تختارها أي خطة مثلى. " if prohibited else "")
          + ("وعُظِّم الربح بتحويل كل عائد إلى ندم عدم استخدام أفضل مسار وتصغير ذلك الندم. "
             if sense == "max" else "")
          + "وتحقّق الجواب في مقابل حلّ المسألة نفسها بسمبلكس الشبكات.")
    return (ar if lang == "ar" else en), [REFS[k] for k in ("hitchcock", "dantzigtr", "vogel", "hillier",
                                                            "taha", "winston", "bazaraa", "ahuja")]


def _assignment(lang, k=0, total=0.0, sense="min", balanced=True, alternate=False, **kw):
    en = (f"Each of the {k} agents was matched to exactly one task by the Hungarian method, which solves "
          "the assignment problem in polynomial time without enumerating the factorially many matchings. "
          "Subtracting the smallest element of every row and then of every column leaves a matrix of "
          "opportunity costs in which an assignment among the zeros, if one exists, is optimal; where the "
          "zeros cannot be covered by as few lines as there are rows, the smallest uncovered element is "
          "subtracted from the uncovered rows and added back to the covered columns, which creates a new "
          "zero without destroying the structure. The number of lines needed equals the largest matching "
          "among the zeros, which is Kőnig's theorem and the reason the stopping rule is valid. "
          + f"The optimal total is {_n(total)}. "
          + ("" if balanced else
             "The matrix was not square, so dummy rows or columns at zero cost were added; whoever is "
             "matched to a dummy is left unassigned. ")
          + ("More than one matching attains the same total, so the optimum is not unique. "
             if alternate else "")
          + ("A profit matrix was converted by subtracting every payoff from the largest, which turns "
             "maximising profit into minimising opportunity lost. " if sense == "max" else ""))
    ar = (f"طُوبق كل واحد من {k} عاملاً بمهمة واحدة بالطريقة المجرية، التي تحلّ مسألة التخصيص في زمن "
          "متعدد الحدود دون حصر التطابقات التي يتزايد عددها تزايداً عامليّاً. فطرحُ أصغر عنصر في كل صف ثم "
          "في كل عمود يترك مصفوفة تكاليف فرصة، يكون فيها التخصيص على الأصفار — إن وُجد — أمثلَ؛ وإذا لم "
          "يمكن تغطية الأصفار بعدد خطوط يساوي عدد الصفوف، طُرح أصغر عنصر غير مغطّى من الصفوف غير المغطّاة "
          "وأُعيد إلى الأعمدة المغطّاة، فيتولّد صفر جديد دون إفساد البنية. وعدد الخطوط اللازم يساوي أكبر "
          "تطابق بين الأصفار، وهي مبرهنة كونيج وسبب صحة قاعدة التوقف. "
          + f"وبلغ الإجمالي الأمثل {_n(total)}. "
          + ("" if balanced else
             "ولم تكن المصفوفة مربعة، فأُضيفت صفوف أو أعمدة صورية بتكلفة صفرية؛ ومن يُطابَق بصوريٍّ يبقى "
             "دون تخصيص. ")
          + ("ويوجد أكثر من تطابق يبلغ الإجمالي نفسه، فالحل الأمثل غير وحيد. " if alternate else "")
          + ("وحُوِّلت مصفوفة الأرباح بطرح كل عائد من أكبر عائد، فصار تعظيم الربح تصغيراً للفرصة الضائعة. "
             if sense == "max" else ""))
    return (ar if lang == "ar" else en), [REFS[k] for k in ("kuhn", "munkres", "konig", "hillier", "taha",
                                                            "winston")]


def _network(lang, task="shortest path", nodes=0, edges=0, value=0.0, **kw):
    bits = {
        "shortest path": (
            "The cheapest route was found by Dijkstra's algorithm, which settles the nearest unsettled node "
            "at each pass and then relaxes the arcs leaving it. The argument that a settled label is final "
            "requires non-negative weights; where a negative arc is present Bellman-Ford was used instead, "
            "which also detects a negative cycle — the case in which no shortest path exists at all.",
            "استُخرج أقصر مسار بخوارزمية ديكسترا، التي تُثبِّت في كل مرور أقربَ عقدة غير مثبَّتة ثم تُرخي "
            "الأقواس الخارجة منها. وصحّة القول بأن التسمية المثبَّتة نهائية تستلزم أوزاناً غير سالبة؛ "
            "وعند وجود قوس سالب استُخدمت خوارزمية بلمان-فورد، وهي تكشف أيضاً الحلقة السالبة — وهي الحالة "
            "التي لا يوجد فيها أقصر مسار أصلاً."),
        "all pairs": (
            "Every pair of nodes was solved at once by Floyd-Warshall, which admits one intermediate node "
            "at a time and keeps whichever route is then shorter; a negative entry on the diagonal at the "
            "end would signal a negative cycle.",
            "حُلَّت كل أزواج العقد مرةً واحدة بخوارزمية فلويد-وارشال، التي تسمح بعقدة وسيطة واحدة في كل "
            "دورة وتحفظ أقصر الطريقين؛ ووجود قيمة سالبة على القطر في النهاية يدلّ على حلقة سالبة."),
        "spanning tree": (
            "The cheapest set of links connecting every node was found as a minimum spanning tree, by "
            "Prim's algorithm — growing one tree by its cheapest outgoing edge — and by Kruskal's — taking "
            "the cheapest edge anywhere that closes no cycle. The two reach the same total, and the same "
            "tree whenever no two edges tie, which is a useful check by hand.",
            "استُخرجت أرخص مجموعة وصلات تربط كل العقد بوصفها أصغر شجرة ممتدة، بخوارزمية بريم — تنمية شجرة "
            "واحدة بأرخص حرف خارج منها — وبخوارزمية كروسكال — أخذ أرخص حرف في الشبكة لا يُغلق حلقة. "
            "وتبلغ الطريقتان الإجمالي نفسه، والشجرة نفسها متى لم يتساوَ حرفان، وهو تحقّق يدويٌّ مفيد."),
        "max flow": (
            "The greatest flow the network can carry was found by Ford-Fulkerson with breadth-first "
            "augmenting paths (Edmonds-Karp). The minimum cut is then read off the residual network — the "
            "nodes still reachable from the source against the rest — and its capacity equals the flow. "
            "That equality is the max-flow min-cut theorem, and it is what proves the answer: the cut names "
            "exactly the arcs that would have to be widened to move more.",
            "استُخرج أقصى تدفق تحمله الشبكة بخوارزمية فورد-فولكرسون بمسارات تزايد بالبحث في العرض "
            "(إدموندز-كارب). ثم يُقرأ القطع الأصغر من الشبكة المتبقية — العقد التي ما زالت تُبلَغ من المصدر "
            "في مقابل البقية — وتساوي سعتُه قيمةَ التدفق. وهذه المساواة هي مبرهنة أقصى تدفق-أصغر قطع، وهي "
            "برهان الجواب: فالقطع يسمّي بالضبط الأقواس التي يلزم توسيعها لنقل المزيد."),
        "min cost flow": (
            "The required flow was routed at least cost subject to each arc's capacity. The price attached "
            "to each node is the marginal cost of one more unit entering there, so the difference between "
            "two node prices is what a proposed new arc between them would have to beat to be worth "
            "building.",
            "وُجِّه التدفق المطلوب بأقل تكلفة في حدود سعة كل قوس. والسعر المرافق لكل عقدة هو التكلفة الحدية "
            "لوحدة إضافية تدخل عندها، ففرق السعرين بين عقدتين هو ما يجب أن يتفوّق عليه قوس جديد مقترح "
            "بينهما حتى يستحق الإنشاء."),
    }
    txt = (f"The network has {nodes} nodes and {edges} arcs. " if lang != "ar" else
           f"تضمّ الشبكة {nodes} عقدة و{edges} قوساً. ")
    txt += bits[task][1 if lang == "ar" else 0]
    txt += (f" The answer, {_n(value)}, was confirmed against an independent implementation."
            if lang != "ar" else f" وتحقّق الجواب، {_n(value)}، في مقابل تنفيذ مستقل.")
    keys = {"shortest path": ("dijkstra", "bellman"), "all pairs": ("floyd",),
            "spanning tree": ("prim", "kruskal"), "max flow": ("ford", "edmonds"),
            "min cost flow": ("ahuja", "ford")}[task]
    return txt, [REFS[k] for k in keys] + [REFS["ahuja"], REFS["hillier"], REFS["taha"]]


def _cpm(lang, n=0, duration=0.0, critical=(), pert=False, target=None, prob=None, sd=None,
         simulated=None, **kw):
    en = (f"The {n} activities and their precedence relations were scheduled by the critical path method. "
          "A forward pass gives each activity its earliest start and finish, a backward pass its latest, "
          "and the difference is its float: the total float is how long it may slip before the project "
          "does, the free float how long before the next activity does. "
          f"The project takes {_n(duration)}, and the critical path — "
          + " → ".join(map(str, critical))
          + " — consists of the activities with no float at all, so a day lost on any of them is a day lost "
            "to the project. "
          + ("Durations were estimated by three points and combined as (a + 4m + b)/6 with variance "
             "((b − a)/6)², and the project duration treated as normal with the mean and variance of the "
             "critical path. " if pert else "")
          + (f"On that basis the chance of finishing by {_n(target)} is {100 * prob:.1f}% "
             f"(standard deviation {_n(sd)}). " if (pert and prob is not None) else "")
          + ("That figure is optimistic, because it looks only at the path that is critical at the expected "
             "durations and ignores the chance that another path overruns instead — the merge bias noted "
             "since MacCrimmon and Ryavec (1964). " if pert else "")
          + (f"A Monte Carlo of {_n(simulated)} draws was therefore run as well, letting whichever path "
             "happens to be longest decide each outcome; it reports how often each activity is critical, "
             "which is what a manager should watch rather than the single critical path. "
             if simulated else ""))
    ar = (f"جُدولت الأنشطة الـ{n} وعلاقات أسبقيتها بطريقة المسار الحرج. فيعطي المرور الأمامي لكل نشاط أبكر "
          "بدايةٍ ونهاية، والمرور الخلفي أقصاهما تأخيراً، والفرق بينهما هو الفائض: الفائض الكلي هو مقدار ما "
          "يتأخره النشاط قبل أن يتأخر المشروع، والفائض الحر مقدار ما يتأخره قبل أن يتأخر النشاط التالي. "
          f"ويستغرق المشروع {_n(duration)}، والمسار الحرج — "
          + " → ".join(map(str, critical))
          + " — يتألف من الأنشطة التي لا فائض لها قطعاً، فكل يوم يُفقد في أيٍّ منها يُفقد من المشروع. "
          + ("وقُدِّرت المدد بثلاث تقديرات وجُمعت بالصيغة (a + 4m + b)/6 بتباين ((b − a)/6)²، واعتُبر توزيع "
             "مدة المشروع اعتداليّاً بمتوسط المسار الحرج وتباينه. " if pert else "")
          + (f"وعلى هذا الأساس فاحتمال الإنجاز في موعد {_n(target)} هو {100 * prob:.1f}% "
             f"(انحراف معياري {_n(sd)}). " if (pert and prob is not None) else "")
          + ("وهذا الرقم متفائل، لأنه لا ينظر إلا إلى المسار الحرج عند المدد المتوقعة ويهمل احتمال أن "
             "يتجاوز مسارٌ آخر مدته — وهو تحيّز الالتقاء الذي نبّه إليه ماكريمون ورايافيك (1964). "
             if pert else "")
          + (f"ولذلك أُجريت كذلك محاكاة مونت كارلو بـ{_n(simulated)} سحبة، يُترك فيها لأطول مسارٍ في كل "
             "سحبة أن يحدّد النتيجة؛ وتُخرج المحاكاة نسبة المرات التي يكون فيها كل نشاط حرجاً، وهي ما "
             "ينبغي أن يتابعه المدير لا المسار الحرج الواحد. " if simulated else ""))
    keys = ["kelley", "pmi", "hillier", "taha"]
    if pert:
        keys += ["malcolm", "macrimmon", "schonberger"]
    if simulated:
        keys += ["vanslyke"]
    return (ar if lang == "ar" else en), [REFS[k] for k in dict.fromkeys(keys)]


def _crash(lang, normal=0.0, target=0.0, extra=0.0, total=0.0, **kw):
    en = (f"The project was shortened from {_n(normal)} to {_n(target)} at an extra cost of {_n(extra)}, "
          f"bringing the total to {_n(total)}. Each activity's cost per period saved is "
          "(crash cost − normal cost) ÷ (normal duration − crash duration), and the choice of what to "
          "shorten was made as a linear programme in which the event times are variables and every "
          "precedence relation is a constraint. Solving it that way, rather than repeatedly crashing the "
          "cheapest activity on the current critical path by hand, matters because each period bought may "
          "make a second path critical, after which shortening the first path alone buys nothing. The "
          "time-cost curve reports the least cost of every attainable duration, so the decision of how far "
          "to go can be weighed against whatever the delay itself costs.")
    ar = (f"ضُغط المشروع من {_n(normal)} إلى {_n(target)} بتكلفة إضافية {_n(extra)}، فصار الإجمالي "
          f"{_n(total)}. وتكلفة الفترة الموفَّرة لكل نشاط هي (تكلفة الضغط − التكلفة العادية) ÷ (المدة "
          "العادية − مدة الضغط)، واختيار ما يُضغط صِيغ برمجةً خطية تكون فيها أزمنة الأحداث متغيّرات وكل "
          "علاقة أسبقية قيداً. وحلُّها بهذه الصورة، بدلاً من ضغط أرخص نشاط على المسار الحرج الحالي يدوياً "
          "مرةً بعد مرة، أمرٌ مهم لأن كل فترة تُشترى قد تجعل مساراً ثانياً حرجاً، فلا يُجدي بعدها ضغط "
          "المسار الأول وحده. ويبيّن منحنى الوقت-التكلفة أقل تكلفة لكل مدة قابلة للتحقق، فيمكن الموازنة "
          "بين مدى الضغط وما يكلّفه التأخير نفسه.")
    return (ar if lang == "ar" else en), [REFS[k] for k in ("kelleycost", "fulkerson", "kelley", "pmi",
                                                            "hillier", "taha")]


# --------------------------------------------------------------------------------------------- interpretation
def interpret_lp(sol, lang="en") -> str:
    if sol.status != "optimal":
        return {"infeasible": ("No plan satisfies every constraint at once. Either a constraint is too "
                               "tight to be met or two of them contradict each other; relax the one you are "
                               "least sure of and solve again.",
                               "لا توجد خطة تحقّق كل القيود في وقتٍ واحد. فإمّا أن قيداً أضيق من أن "
                               "يُستوفى أو أن قيدين يتناقضان؛ أرخِ القيد الذي أنت أقلّ ثقةً فيه ثم أعد الحل."),
                "unbounded": ("The objective improves without limit, which never happens in a real "
                              "problem: a constraint is missing — most often a capacity, a budget or a "
                              "market limit on the activity that is growing.",
                              "تتحسّن دالة الهدف بلا حدّ، وهذا لا يحدث في مسألة حقيقية: فثمة قيد ناقص — "
                              "وغالباً طاقة أو موازنة أو حدّ سوقي على النشاط الآخذ في التزايد.")
                }.get(sol.status, ("The problem could not be solved.", "لم يتسنَّ حل المسألة."))[
                    1 if lang == "ar" else 0]
    used = sol.variables[sol.variables["value"].abs() > 1e-9]
    out_ = sol.variables[sol.variables["value"].abs() <= 1e-9]
    bind = sol.shadow[sol.shadow["binding"]] if len(sol.shadow) else sol.shadow
    free = sol.shadow[~sol.shadow["binding"]] if len(sol.shadow) else sol.shadow
    if lang == "ar":
        s = (f"بلغت القيمة المثلى لدالة الهدف {_n(sol.z)}، و"
             + "، و".join(f"{r['Variable']} = {_n(r['value'])}" for _, r in used.iterrows()) + ". ")
        if len(out_):
            s += ("ولم تدخل الخطة " + "، و".join(
                f"{r['Variable']} (تكلفتها المخفضة {_n(r['reduced cost'])})" for _, r in out_.iterrows())
                + "، أي أن معامل الهدف لكل منها يجب أن يتحسّن بهذا المقدار قبل أن يستحق التشغيل. ")
        if len(bind):
            s += ("والقيود المُلزِمة هي " + "، و".join(
                f"{r['Constraint']} (سعره الظلي {_n(r['shadow price'])}"
                + (f"، ويصحّ بين {_n(r['lower RHS'])} و{_n(r['upper RHS'])}"
                   if np.isfinite(r["lower RHS"]) else "") + ")"
                for _, r in bind.iterrows()) + ". ")
            top = bind.loc[bind["shadow price"].abs().idxmax()]
            s += (f"وأعلى سعر ظلي لـ{top['Constraint']}، فالوحدة الإضافية منه تزيد الهدف "
                  f"{_n(abs(top['shadow price']))}، وهو أول ما يستحق التوسيع. ")
        if len(free):
            s += ("وفيه طاقة عاطلة في " + "، و".join(
                f"{r['Constraint']} ({_n(r['slack/surplus'])} غير مستخدمة)" for _, r in free.iterrows())
                + "، فلا قيمة حدية لزيادتها. ")
        if len(sol.shadow) and not sol.shadow["unique"].all():
            s += ("والحل منحلّ، فبعض الأسعار الظلية غير وحيد: راجع عمودَي «قيمة +1» و«تكلفة −1»، فهما "
                  "يختلفان حيث لا يكون السعر الواحد كافياً. ")
        if sol.alternates:
            s += "ويوجد حلٌّ بديل بالقيمة المثلى نفسها، فيمكن المفاضلة بينهما بمعايير أخرى. "
        return s
    s = (f"The optimum is {_n(sol.z)}, with "
         + ", ".join(f"{r['Variable']} = {_n(r['value'])}" for _, r in used.iterrows()) + ". ")
    if len(out_):
        s += ("Left out of the plan: " + ", ".join(
            f"{r['Variable']} (reduced cost {_n(r['reduced cost'])})" for _, r in out_.iterrows())
            + " — each would need its objective coefficient to improve by that much before it was worth "
              "using. ")
    if len(bind):
        s += ("Binding constraints: " + ", ".join(
            f"{r['Constraint']} (shadow price {_n(r['shadow price'])}"
            + (f", valid from {_n(r['lower RHS'])} to {_n(r['upper RHS'])}"
               if np.isfinite(r["lower RHS"]) else "") + ")"
            for _, r in bind.iterrows()) + ". ")
        top = bind.loc[bind["shadow price"].abs().idxmax()]
        s += (f"{top['Constraint']} carries the highest shadow price, so one more unit of it is worth "
              f"{_n(abs(top['shadow price']))} and it is the first thing worth expanding. ")
    if len(free):
        s += ("Spare capacity remains in " + ", ".join(
            f"{r['Constraint']} ({_n(r['slack/surplus'])} unused)" for _, r in free.iterrows())
            + ", so adding to these is worth nothing at the margin. ")
    if len(sol.shadow) and not sol.shadow["unique"].all():
        s += ("The solution is degenerate, so some shadow prices are not unique: read the 'worth of +1' and "
              "'cost of −1' columns, which differ exactly where a single price will not do. ")
    if sol.alternates:
        s += "An alternative plan attains the same optimum, so the choice may rest on other criteria. "
    return s


def interpret_transport(sol, lang="en") -> str:
    X = sol.X
    moves = [(i, j, float(v)) for i, r in X.iterrows() for j, v in r.items() if v > 1e-9]
    if lang == "ar":
        s = (f"الخطة المثلى تكلّف {_n(sol.total)}، وتتكوّن من "
             + "، و".join(f"{_n(v)} من {i} إلى {j}" for i, j, v in moves) + ". ")
        s += (f"وبلغ عدد تكرارات MODI {len(sol.iterations)}" +
              (f"، وخفّضت الإجمالي من {_n(sol.iterations[0]['total after'] + sol.iterations[0]['saving'])} "
               f"إلى {_n(sol.total)}. " if sol.iterations else " لأن الحل الابتدائي كان أمثل بالفعل. "))
        if sol.degenerate:
            s += "والحل منحلّ (فيه تخصيص صفري في الأساس). "
        if sol.alternate:
            s += "وتوجد خطة أخرى بالتكلفة نفسها. "
        return s
    s = (f"The optimal plan costs {_n(sol.total)} and consists of "
         + ", ".join(f"{_n(v)} from {i} to {j}" for i, j, v in moves) + ". ")
    s += (f"MODI took {len(sol.iterations)} iteration(s)" +
          (f", bringing the total down from "
           f"{_n(sol.iterations[0]['total after'] + sol.iterations[0]['saving'])} to {_n(sol.total)}. "
           if sol.iterations else " because the initial allocation was already optimal. "))
    if sol.degenerate:
        s += "The solution is degenerate (a zero allocation sits in the basis). "
    if sol.alternate:
        s += "Another plan costs exactly the same. "
    return s


def interpret_project(p, lang="en") -> str:
    sched = p.schedule
    crit = p.critical
    slack = sched[~sched["critical"]].sort_values("total float", ascending=False)
    if lang == "ar":
        s = (f"مدة المشروع {_n(p.duration)}، والمسار الحرج " + " → ".join(map(str, crit))
             + f" ويضمّ {len(crit)} نشاطاً من {len(sched)}. ")
        if len(slack):
            s += ("وأكبر فائض لدى " + "، و".join(
                f"{r['activity']} ({_n(r['total float'])})" for _, r in slack.head(3).iterrows())
                + "، فهي الأنشطة التي يمكن تأخيرها أو تحويل مواردها دون أثر على الموعد النهائي. ")
        nearly = p.paths[(~p.paths["critical"]) & (p.paths["float"] <= 0.1 * p.duration)]
        if len(nearly):
            s += (f"و{len(nearly)} مساراً يقترب من الحرج (فائضه لا يزيد على عُشر المدة)، فأي انزلاق متواضع "
                  "يجعله حرجاً هو أيضاً. ")
        if p.pert:
            s += (f"وبلغ انحراف المسار الحرج المعياري {_n(p.pert['std dev'])}"
                  + (f"، واحتمال الإنجاز في موعد {_n(p.pert['target'])} هو "
                     f"{100 * p.pert['probability']:.1f}%. " if p.pert.get("probability") is not None
                     else ". "))
        return s
    s = (f"The project takes {_n(p.duration)}. The critical path is " + " → ".join(map(str, crit))
         + f", which is {len(crit)} of the {len(sched)} activities. ")
    if len(slack):
        s += ("The largest floats belong to " + ", ".join(
            f"{r['activity']} ({_n(r['total float'])})" for _, r in slack.head(3).iterrows())
            + " — these can be delayed, or have their resources moved, without touching the finish date. ")
    nearly = p.paths[(~p.paths["critical"]) & (p.paths["float"] <= 0.1 * p.duration)]
    if len(nearly):
        s += (f"{len(nearly)} path(s) sit within a tenth of the critical length, so a modest slip would "
              "make them critical too. ")
    if p.pert:
        s += (f"The critical path's standard deviation is {_n(p.pert['std dev'])}"
              + (f", giving a {100 * p.pert['probability']:.1f}% chance of finishing by "
                 f"{_n(p.pert['target'])}. " if p.pert.get("probability") is not None else ". "))
    return s


# --------------------------------------------------------------------------------------------- code
def code(kind: str, **kw) -> dict:
    if kind in ("lp", "milp"):
        sense = kw.get("sense", "max")
        c = list(kw.get("c", [5, 4]))
        A = [list(r) for r in kw.get("A", [[6, 4], [1, 2]])]
        rel = list(kw.get("rel", ["<=", "<="]))
        b = list(kw.get("b", [24, 6]))
        ints = kind == "milp"
        r = ["library(lpSolve)", f"f <- c({', '.join(map(str, c))})",
             f"A <- matrix(c({', '.join(str(x) for row in A for x in row)}), "
             f"ncol = {len(c)}, byrow = TRUE)",
             f"d <- c({', '.join(repr(x) for x in rel)})",
             f"b <- c({', '.join(map(str, b))})",
             f"r <- lp('{sense}', f, A, d, b, compute.sens = 1"
             + (", all.int = TRUE" if ints else "") + ")",
             "r$objval; r$solution",
             "r$duals            # shadow prices, then reduced costs",
             "r$duals.from; r$duals.to          # range over each right-hand side",
             "r$sens.coef.from; r$sens.coef.to  # range over each objective coefficient"]
        py = ["import numpy as np", "from analytics import lp",
              f"m = lp.model('{sense}', {c!r}, {A!r}, {rel!r}, {b!r}"
              + (f", integer=[True] * {len(c)}" if ints else "") + ")",
              "print(m.written())"]
        py += (["from analytics import milp", "s = milp.solve(m)",
                "print(s.variables); print(s.tree.table)      # the branch-and-bound tree"] if ints else
               ["s = lp.solve(m)",
                "print(s.variables); print(s.shadow)          # values and shadow prices",
                "print(s.ranging_obj); print(s.diagnostics)",
                "print(s.tableau.steps)                       # every simplex pivot",
                "print(lp.dual(m).written())                  # the dual problem"])
        stt = [f"* Stata: the {'ilp' if ints else 'lp'} solver lives in Mata",
               "mata:", f"    c = ({', '.join(map(str, c))})'",
               f"    A = ({'  \\\\  '.join(', '.join(map(str, row)) for row in A)})",
               f"    b = ({', '.join(map(str, b))})'",
               "    // Stata has no built-in simplex; the usual routes are:",
               "    //   ssc install lpsolve      (a wrapper for lp_solve)",
               "    //   or optimize() for a smooth reformulation",
               "end",
               "* with the lpsolve package:",
               f"lpsolve, objective({' + '.join(f'{x}*x{i+1}' for i, x in enumerate(c))}) ///",
               f"    {'maximize' if sense == 'max' else 'minimize'}"
               + (" integer(x*)" if ints else "")]
    elif kind in ("transport", "assignment"):
        C = [list(r) for r in kw.get("cost", [[10, 2], [12, 7]])]
        s_ = list(kw.get("supply", [15, 25]))
        d_ = list(kw.get("demand", [20, 20]))
        flat = ", ".join(str(x) for row in C for x in row)
        if kind == "transport":
            r = ["library(lpSolve)",
                 f"C <- matrix(c({flat}), nrow = {len(C)}, byrow = TRUE)",
                 f"s <- c({', '.join(map(str, s_))});  d <- c({', '.join(map(str, d_))})",
                 "r <- lp.transport(C, 'min', rep('=', nrow(C)), s, rep('=', ncol(C)), d)",
                 "r$objval; r$solution"]
            py = ["from analytics import transport as tr",
                  f"p = tr.problem({C!r}, {s_!r}, {d_!r})",
                  "print(tr.north_west(p)['steps']); print(tr.vogel(p)['steps'])",
                  "s = tr.modi(p, start='vogel')",
                  "print(s.X); print(s.total)",
                  "print(__import__('pandas').DataFrame(s.iterations))   # each MODI step",
                  "print(tr.compare_starts(p))                           # the three starting rules"]
            stt = [f'matrix C = ({"  \\\\  ".join(", ".join(map(str, row)) for row in C)})',
                   "* Stata has no transportation command; either",
                   "*   (a) write it as an LP and use the lpsolve package, or",
                   "*   (b) solve the equivalent network problem in Mata.",
                   "ssc install lpsolve"]
        else:
            r = ["library(lpSolve)",
                 f"C <- matrix(c({flat}), nrow = {len(C)}, byrow = TRUE)",
                 "r <- lp.assign(C)        # minimises; for profit use lp.assign(max(C) - C)",
                 "r$objval; r$solution"]
            py = ["from analytics import transport as tr",
                  f"a = tr.assignment({C!r})",
                  "print(a.pairs); print(a.total)",
                  "for st in a.steps: print(st['what']); print(st['matrix'])"]
            stt = ["* Stata: the Hungarian method is not built in.",
                   "* Either write it as a 0-1 assignment LP, or in Mata:",
                   "mata: // see hungarian() in the Mata community library",
                   "ssc install lpsolve"]
    elif kind == "network":
        E = kw.get("edges", [("a", "b", 3)])
        src, dst = kw.get("source", "a"), kw.get("sink", "b")
        froms = ", ".join(repr(str(e[0])) for e in E)
        tos = ", ".join(repr(str(e[1])) for e in E)
        ws = ", ".join(str(e[2]) for e in E)
        r = ["library(igraph)",
             f"E <- data.frame(from = c({froms}), to = c({tos}), w = c({ws}))",
             "g <- graph_from_data_frame(E, directed = TRUE)",
             f"distances(g, {src!r}, mode = 'out', weights = E$w)                 # shortest paths",
             f"shortest_paths(g, {src!r}, {dst!r}, weights = E$w)$vpath            # the route itself",
             "mst(as.undirected(g), weights = E$w)                            # minimum spanning tree",
             f"max_flow(g, {src!r}, {dst!r}, capacity = E$w)                       # max flow and min cut"]
        py = ["from analytics import network as nw",
              f"g = nw.graph({[tuple(e) for e in E]!r}, directed=True)",
              f"d = nw.dijkstra(g, {src!r}, {dst!r});  print(d['table']); print(d['path'], d['length'])",
              "print(nw.floyd_warshall(g)['distance'])",
              "print(nw.kruskal(nw.graph([tuple(e) for e in "
              + f"{[tuple(e) for e in E]!r}], directed=False))['edges'])",
              f"f = nw.max_flow(g, {src!r}, {dst!r});  print(f['value']); print(f['cut'])"]
        stt = ["* Stata: networks live in the community commands",
               "ssc install netsis       /* network visualisation */",
               "ssc install spnetwork",
               "* shortest path and max flow are not built in; the usual route is",
               "* to export the edge list and use R's igraph or Python's networkx."]
    else:                                                      # cpm / pert / crashing
        acts = kw.get("activities", [("A", 5, ""), ("B", 6, "A")])
        names = ", ".join(repr(str(a[0])) for a in acts)
        durs = ", ".join(str(a[1]) for a in acts)
        preds = ", ".join(repr(str(a[2])) for a in acts)
        r = ["# R has no single CPM package in base; the usual routes are:",
             "library(igraph)   # longest path on the activity-on-node graph",
             f"act <- data.frame(id = c({names}), dur = c({durs}), pred = c({preds}))",
             "# build the precedence graph and take the longest path:",
             "edges <- do.call(rbind, lapply(seq_len(nrow(act)), function(i)",
             "  if (nchar(act$pred[i])) data.frame(from = trimws(strsplit(act$pred[i], ',')[[1]]),",
             "                                     to = act$id[i]) else NULL))",
             "g <- graph_from_data_frame(edges, vertices = act$id)",
             "# earliest finish by topological order:",
             "ord <- topo_sort(g); ef <- setNames(numeric(nrow(act)), act$id)",
             "for (v in names(ord)) {",
             "  pr <- names(neighbors(g, v, mode = 'in'))",
             "  ef[v] <- (if (length(pr)) max(ef[pr]) else 0) + act$dur[act$id == v]",
             "}",
             "max(ef)   # the project duration",
             "# or the dedicated packages:",
             "# install.packages('plan');  install.packages('projmanr')"]
        py = ["import pandas as pd", "from analytics import network as nw",
              "acts = pd.DataFrame({'activity': [" + names + "],",
              "                     'duration': [" + durs + "],",
              "                     'predecessors': [" + preds + "]})",
              "p = nw.critical_path(acts, target=22)",
              "print(p.schedule)        # ES, EF, LS, LF, total and free float",
              "print(p.paths)           # every path with its length and float",
              "print(p.duration, p.critical)",
              "# with three-point estimates, PERT and a Monte Carlo:",
              "print(p.pert['estimates']); print(p.pert['probability'])",
              "print(nw.simulate_project(acts, n=10000, target=22)['criticality'])",
              "# crashing, given cost / crash duration / crash cost columns:",
              "print(nw.crash(acts, target=20)['plan'])"]
        stt = ["* Stata: project scheduling is not built in.",
               "* The community command for Gantt charts:",
               "ssc install gantt",
               "input str8 activity duration str20 pred",
               "* then compute the forward and backward pass by hand, or export",
               "* the activity list and use Python / R as above."]
    return {"R": "\n".join(x for x in r if x), "Python": "\n".join(py), "Stata": "\n".join(stt)}
