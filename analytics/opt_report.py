# ==========================================
# Aetheris Research - v2.0.2 methodology, references, interpretation and code
# ==========================================
"""Reporting for nonlinear programming, goal and multi-objective programming, and MCDM."""
from __future__ import annotations

import numpy as np

REFS = {
    # ---------------------------------------------------------------- nonlinear programming
    "kuhn": "Kuhn, H. W. & Tucker, A. W. (1951). Nonlinear programming. In J. Neyman (Ed.), Proceedings "
            "of the Second Berkeley Symposium on Mathematical Statistics and Probability (pp. 481–492). "
            "University of California Press.",
    "karush": "Karush, W. (1939). Minima of Functions of Several Variables with Inequalities as Side "
              "Conditions [Master's thesis]. University of Chicago.",
    "lagrange": "Lagrange, J. L. (1797). Théorie des Fonctions Analytiques. Imprimerie de la République.",
    "bazaraa": "Bazaraa, M. S., Sherali, H. D. & Shetty, C. M. (2006). Nonlinear Programming: Theory and "
               "Algorithms (3rd ed.). Wiley.",
    "nocedal": "Nocedal, J. & Wright, S. J. (2006). Numerical Optimization (2nd ed.). Springer.",
    "boyd": "Boyd, S. & Vandenberghe, L. (2004). Convex Optimization. Cambridge University Press.",
    "luenberger": "Luenberger, D. G. & Ye, Y. (2021). Linear and Nonlinear Programming (5th ed.). "
                  "Springer.",
    "fletcher": "Fletcher, R. (1987). Practical Methods of Optimization (2nd ed.). Wiley.",
    "bfgs": "Broyden, C. G. (1970). The convergence of a class of double-rank minimization algorithms. "
            "IMA Journal of Applied Mathematics, 6(1), 76–90.",
    "armijo": "Armijo, L. (1966). Minimization of functions having Lipschitz continuous first partial "
              "derivatives. Pacific Journal of Mathematics, 16(1), 1–3.",
    "kiefer": "Kiefer, J. (1953). Sequential minimax search for a maximum. Proceedings of the American "
              "Mathematical Society, 4(3), 502–506.",
    "wolfe": "Wolfe, P. (1969). Convergence conditions for ascent methods. SIAM Review, 11(2), 226–235.",
    "wolfe_frac": "Wolfe, P. (1959). The simplex method for quadratic programming. Econometrica, 27(3), "
                  "382–398.",
    "frank": "Frank, M. & Wolfe, P. (1956). An algorithm for quadratic programming. Naval Research "
             "Logistics Quarterly, 3(1–2), 95–110.",
    "markowitz": "Markowitz, H. (1952). Portfolio selection. Journal of Finance, 7(1), 77–91.",
    "charnes_cc": "Charnes, A. & Cooper, W. W. (1962). Programming with linear fractional functionals. "
                  "Naval Research Logistics Quarterly, 9(3–4), 181–186.",
    "duffin": "Duffin, R. J., Peterson, E. L. & Zener, C. (1967). Geometric Programming: Theory and "
              "Application. Wiley.",
    "beightler": "Beightler, C. S. & Phillips, D. T. (1976). Applied Geometric Programming. Wiley.",
    "miller_sep": "Miller, C. E. (1963). The simplex method for local separable programming. In R. L. "
                  "Graves & P. Wolfe (Eds.), Recent Advances in Mathematical Programming (pp. 89–100). "
                  "McGraw-Hill.",
    "rockafellar": "Rockafellar, R. T. (1970). Convex Analysis. Princeton University Press.",
    "newton_r": "Ypma, T. J. (1995). Historical development of the Newton-Raphson method. SIAM Review, "
                "37(4), 531–551.",
    # ---------------------------------------------------------------- goal & multi-objective
    "charnes_gp": "Charnes, A., Cooper, W. W. & Ferguson, R. O. (1955). Optimal estimation of executive "
                  "compensation by linear programming. Management Science, 1(2), 138–151.",
    "charnes_book": "Charnes, A. & Cooper, W. W. (1961). Management Models and Industrial Applications "
                    "of Linear Programming. Wiley.",
    "ijiri": "Ijiri, Y. (1965). Management Goals and Accounting for Control. North-Holland.",
    "lee": "Lee, S. M. (1972). Goal Programming for Decision Analysis. Auerbach.",
    "ignizio": "Ignizio, J. P. (1976). Goal Programming and Extensions. Lexington Books.",
    "romero": "Romero, C. (1991). Handbook of Critical Issues in Goal Programming. Pergamon Press.",
    "tamiz": "Tamiz, M., Jones, D. & Romero, C. (1998). Goal programming for decision making: An "
             "overview of the current state-of-the-art. European Journal of Operational Research, "
             "111(3), 569–581.",
    "jones": "Jones, D. & Tamiz, M. (2010). Practical Goal Programming. Springer.",
    "zimmermann": "Zimmermann, H.-J. (1978). Fuzzy programming and linear programming with several "
                  "objective functions. Fuzzy Sets and Systems, 1(1), 45–55.",
    "narasimhan": "Narasimhan, R. (1980). Goal programming in a fuzzy environment. Decision Sciences, "
                  "11(2), 325–336.",
    "haimes": "Haimes, Y. Y., Lasdon, L. S. & Wismer, D. A. (1971). On a bicriterion formulation of the "
              "problems of integrated system identification and system optimization. IEEE Transactions "
              "on Systems, Man, and Cybernetics, 1(3), 296–297.",
    "chankong": "Chankong, V. & Haimes, Y. Y. (1983). Multiobjective Decision Making: Theory and "
                "Methodology. North-Holland.",
    "mavrotas": "Mavrotas, G. (2009). Effective implementation of the ε-constraint method in "
                "multi-objective mathematical programming problems. Applied Mathematics and Computation, "
                "213(2), 455–465.",
    "pareto_mo": "Pareto, V. (1906). Manuale di Economia Politica. Società Editrice Libraria.",
    "zeleny": "Zeleny, M. (1982). Multiple Criteria Decision Making. McGraw-Hill.",
    "steuer": "Steuer, R. E. (1986). Multiple Criteria Optimization: Theory, Computation, and "
              "Application. Wiley.",
    "miettinen": "Miettinen, K. (1999). Nonlinear Multiobjective Optimization. Kluwer.",
    "deb": "Deb, K. (2001). Multi-Objective Optimization using Evolutionary Algorithms. Wiley.",
    "ehrgott": "Ehrgott, M. (2005). Multicriteria Optimization (2nd ed.). Springer.",
    "hazell_mo": "Hazell, P. B. R. & Norton, R. D. (1986). Mathematical Programming for Economic "
                 "Analysis in Agriculture. Macmillan.",
    # ---------------------------------------------------------------- MCDM
    "saaty": "Saaty, T. L. (1977). A scaling method for priorities in hierarchical structures. Journal "
             "of Mathematical Psychology, 15(3), 234–281.",
    "saaty_book": "Saaty, T. L. (1980). The Analytic Hierarchy Process. McGraw-Hill.",
    "saaty_anp": "Saaty, T. L. (1996). Decision Making with Dependence and Feedback: The Analytic "
                 "Network Process. RWS Publications.",
    "saaty_ri": "Saaty, T. L. (1987). The analytic hierarchy process: What it is and how it is used. "
                "Mathematical Modelling, 9(3–5), 161–176.",
    "forman": "Forman, E. & Peniwati, K. (1998). Aggregating individual judgments and priorities with "
              "the analytic hierarchy process. European Journal of Operational Research, 108(1), "
              "165–169.",
    "aczel": "Aczél, J. & Saaty, T. L. (1983). Procedures for synthesizing ratio judgements. Journal of "
             "Mathematical Psychology, 27(1), 93–102.",
    "chang": "Chang, D.-Y. (1996). Applications of the extent analysis method on fuzzy AHP. European "
             "Journal of Operational Research, 95(3), 649–655.",
    "vanlaarhoven": "van Laarhoven, P. J. M. & Pedrycz, W. (1983). A fuzzy extension of Saaty's priority "
                    "theory. Fuzzy Sets and Systems, 11(1–3), 229–241.",
    "wang_fahp": "Wang, Y.-M., Luo, Y. & Hua, Z. (2008). On the extent analysis method for fuzzy AHP and "
                 "its applications. European Journal of Operational Research, 186(2), 735–747.",
    "hwang": "Hwang, C.-L. & Yoon, K. (1981). Multiple Attribute Decision Making: Methods and "
             "Applications. Springer.",
    "chen_ft": "Chen, C.-T. (2000). Extensions of the TOPSIS for group decision-making under fuzzy "
               "environment. Fuzzy Sets and Systems, 114(1), 1–9.",
    "opricovic": "Opricovic, S. & Tzeng, G.-H. (2004). Compromise solution by MCDM methods: A "
                 "comparative analysis of VIKOR and TOPSIS. European Journal of Operational Research, "
                 "156(2), 445–455.",
    "opricovic98": "Opricovic, S. (1998). Multicriteria Optimization of Civil Engineering Systems "
                   "[Doctoral dissertation]. University of Belgrade.",
    "brans": "Brans, J.-P. & Vincke, P. (1985). A preference ranking organisation method: The PROMETHEE "
             "method for multiple criteria decision-making. Management Science, 31(6), 647–656.",
    "brans_mareschal": "Brans, J.-P. & Mareschal, B. (2005). PROMETHEE methods. In J. Figueira, S. Greco "
                       "& M. Ehrgott (Eds.), Multiple Criteria Decision Analysis: State of the Art "
                       "Surveys (pp. 163–195). Springer.",
    "roy": "Roy, B. (1968). Classement et choix en présence de points de vue multiples (la méthode "
           "ELECTRE). Revue Française d'Informatique et de Recherche Opérationnelle, 2(8), 57–75.",
    "roy_book": "Roy, B. (1996). Multicriteria Methodology for Decision Aiding. Kluwer.",
    "zavadskas_w": "Zavadskas, E. K., Turskis, Z., Antucheviciene, J. & Zakarevicius, A. (2012). "
                   "Optimization of weighted aggregated sum product assessment. Elektronika ir "
                   "Elektrotechnika, 122(6), 3–6.",
    "zavadskas_c": "Zavadskas, E. K., Kaklauskas, A. & Sarka, V. (1994). The new method of "
                   "multicriteria complex proportional assessment of projects. Technological and "
                   "Economic Development of Economy, 1(3), 131–139.",
    "brauers": "Brauers, W. K. M. & Zavadskas, E. K. (2006). The MOORA method and its application to "
               "privatization in a transition economy. Control and Cybernetics, 35(2), 445–469.",
    "ghorabaee": "Keshavarz Ghorabaee, M., Zavadskas, E. K., Olfat, L. & Turskis, Z. (2015). "
                 "Multi-criteria inventory classification using a new method of evaluation based on "
                 "distance from average solution (EDAS). Informatica, 26(3), 435–451.",
    "shannon": "Shannon, C. E. (1948). A mathematical theory of communication. Bell System Technical "
               "Journal, 27(3), 379–423.",
    "diakoulaki": "Diakoulaki, D., Mavrotas, G. & Papayannakis, L. (1995). Determining objective weights "
                  "in multiple criteria problems: The CRITIC method. Computers & Operations Research, "
                  "22(7), 763–770.",
    "rezaei": "Rezaei, J. (2015). Best-worst multi-criteria decision-making method. Omega, 53, 49–57.",
    "rezaei16": "Rezaei, J. (2016). Best-worst multi-criteria decision-making method: Some properties "
                "and a linear model. Omega, 64, 126–130.",
    "kersuliene": "Keršulienė, V., Zavadskas, E. K. & Turskis, Z. (2010). Selection of rational dispute "
                  "resolution method by applying new step-wise weight assessment ratio analysis "
                  "(SWARA). Journal of Business Economics and Management, 11(2), 243–258.",
    "gabus": "Gabus, A. & Fontela, E. (1972). World Problems, an Invitation to Further Thought within "
             "the Framework of DEMATEL. Battelle Geneva Research Centre.",
    "si_dematel": "Si, S.-L., You, X.-Y., Liu, H.-C. & Zhang, P. (2018). DEMATEL technique: A systematic "
                  "review of the state-of-the-art literature on methodologies and applications. "
                  "Mathematical Problems in Engineering, 2018, 3696457.",
    "triantaphyllou": "Triantaphyllou, E. (2000). Multi-Criteria Decision Making Methods: A Comparative "
                      "Study. Kluwer.",
    "zanakis": "Zanakis, S. H., Solomon, A., Wishart, N. & Dublish, S. (1998). Multi-attribute decision "
               "making: A simulation comparison of select methods. European Journal of Operational "
               "Research, 107(3), 507–529.",
    "wang_rev": "Wang, X. & Triantaphyllou, E. (2008). Ranking irregularities when evaluating "
                "alternatives by some ELECTRE methods. Omega, 36(1), 45–63.",
    "figueira": "Figueira, J., Greco, S. & Ehrgott, M. (Eds.) (2005). Multiple Criteria Decision "
                "Analysis: State of the Art Surveys. Springer.",
    "belton": "Belton, V. & Stewart, T. J. (2002). Multiple Criteria Decision Analysis: An Integrated "
              "Approach. Kluwer.",
    "keeney": "Keeney, R. L. & Raiffa, H. (1976). Decisions with Multiple Objectives: Preferences and "
              "Value Tradeoffs. Wiley.",
    "kendall_tau": "Kendall, M. G. (1938). A new measure of rank correlation. Biometrika, 30(1–2), "
                   "81–93.",
    "zadeh": "Zadeh, L. A. (1965). Fuzzy sets. Information and Control, 8(3), 338–353.",
    "hillier": "Hillier, F. S. & Lieberman, G. J. (2021). Introduction to Operations Research (11th "
               "ed.). McGraw-Hill.",
    "taha": "Taha, H. A. (2017). Operations Research: An Introduction (10th ed.). Pearson.",
}


def methodology(topic: str, lang: str = "en", **kw) -> tuple[str, list]:
    """The first parameter is named `topic`, not `kind`, so a reporter below may take a `kind` of
    its own (a dynamic-programming variant, a location model) without colliding with it. That
    collision is silent in the worst way: Streamlit's guard turns the TypeError into a warning and
    the page renders empty.
    """
    return {"unconstrained": _unc, "linesearch": _line, "lagrange": _lag, "kkt": _kkt,
            "quadratic": _quad, "separable": _sep, "fractional": _frac, "geometric": _geo,
            "convexity": _conv, "goal": _goal, "multiobjective": _mo, "ahp": _ahp,
            "weights": _wts, "dematel": _dem, "ranking": _rank, "sensitivity": _sens}[topic](lang, **kw)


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


def _join(items) -> str:
    items = [str(i) for i in items if str(i).strip()]
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " and " + items[-1]


# ------------------------------------------------------------------------------------ nonlinear
def _unc(lang, method="BFGS", iterations=0, converged=True, f=0.0, gnorm=0.0, n=2, agrees=True, **kw):
    en = (f"The unconstrained optimum was found by {method}, which reached a gradient norm of {_n(gnorm)} "
          f"in {iterations} iterations with an objective value of {_n(f)}. "
          "The necessary condition for an optimum is that the gradient vanish, and the sufficient one is "
          "the curvature: the Hessian is positive definite at a minimum and negative definite at a "
          "maximum, and a point where the gradient vanishes but the Hessian is indefinite is a saddle "
          "point, which no gradient-based stopping rule can distinguish from an optimum on its own. Both "
          "conditions are therefore reported rather than the first alone. "
          "The three methods differ in what they use and what they cost. Steepest descent needs only the "
          "gradient and converges linearly, which on an ill-conditioned function means a zig-zag across "
          "the valley and an iteration count an order of magnitude above the others. Newton's method "
          "uses the exact Hessian and converges quadratically near the optimum, but its step is a "
          "descent direction only where the Hessian is positive definite, so far from the optimum it has "
          "to be modified. BFGS builds up curvature information from successive gradients, which buys "
          "most of Newton's speed without the second derivatives. "
          + ("The derivatives here are exact symbolic derivatives rather than finite differences, which "
             "matters for Newton's method in particular: a finite-difference Hessian is the usual reason "
             "a worked example fails to reproduce. " if n else "")
          + ("The result was confirmed against an independent implementation from the same starting "
             "point, and the two agree."
             if agrees else
             "An independent implementation from the same starting point does NOT agree, so the result "
             "should be treated as unconfirmed; the function, its derivatives and the starting point are "
             "where to look.")
          + ("" if converged else " The gradient did not reach the tolerance within the iteration "
             "limit, so the point reported is where the search stopped and not a certified optimum."))
    ar = (f"وُجد الحل الأمثل غير المقيد بطريقة {method}، التي بلغت معيار تدرّج قدره {_n(gnorm)} في "
          f"{iterations} تكرارة بقيمة دالة هدف {_n(f)}. "
          "والشرط الضروري للحل الأمثل أن يتلاشى التدرّج، والشرط الكافي هو الانحناء: فمصفوفة هِس موجبة "
          "التحديد عند الحد الأدنى وسالبته عند الأعلى، والنقطة التي يتلاشى عندها التدرّج ومصفوفة هِس "
          "غير محدَّدة الإشارة هي نقطة سرج لا يمكن لقاعدة توقّفٍ قائمة على التدرّج وحدها أن تميّزها عن "
          "الحل الأمثل. ولهذا يُعرض الشرطان لا الأول وحده. "
          "وتختلف الطرق الثلاث في ما تستخدمه وما تكلّفه. فأشدّ الانحدار لا يحتاج إلا إلى التدرّج "
          "ويتقارب خطياً، ويعني ذلك في الدوال سيئة التكييف تعرّجاً عبر الوادي وعدد تكرارات أعلى بمرتبة. "
          "وطريقة نيوتن تستخدم مصفوفة هِس الدقيقة وتتقارب تربيعياً قرب الحل، لكن خطوتها لا تكون اتجاه "
          "هبوط إلا حيث تكون المصفوفة موجبة التحديد، فتلزم تعديلاً بعيداً عن الحل. وتبني BFGS معلومات "
          "الانحناء من التدرّجات المتعاقبة، فتحصّل معظم سرعة نيوتن دون المشتقات الثانية. "
          + ("والمشتقات هنا رمزية دقيقة لا فروقاً منتهية، وهذا مهم لطريقة نيوتن خاصة: فمصفوفة هِس "
             "بالفروق المنتهية هي السبب المعتاد في تعذّر إعادة إنتاج مثالٍ منشور. " if n else "")
          + ("وقد تأكدت النتيجة بتنفيذٍ مستقل من نقطة البداية نفسها، والنتيجتان متفقتان."
             if agrees else
             "ولم يتفق تنفيذٌ مستقل من نقطة البداية نفسها مع النتيجة، فتُعدّ غير مؤكَّدة، ومواضع "
             "الفحص هي الدالة ومشتقاتها ونقطة البداية.")
          + ("" if converged else " ولم يبلغ التدرّج حدّ التسامح داخل حدّ التكرار، فالنقطة المعروضة هي "
             "حيث توقف البحث لا حلاً أمثل مُثبتاً."))
    return (ar if lang == "ar" else en), [REFS["nocedal"], REFS["bazaraa"], REFS["fletcher"],
                                          REFS["bfgs"], REFS["armijo"], REFS["newton_r"],
                                          REFS["luenberger"]]


def _line(lang, method="golden section", x=0.0, iterations=0, evaluations=0, width=0.0, **kw):
    en = (f"The one-dimensional search used the {method} rule, locating the optimum at {_n(x)} after "
          f"{iterations} iterations"
          + (f" and {evaluations} function evaluations" if evaluations else "")
          + f", with a final interval of width {_n(width)}. "
          "The golden-section rule keeps a constant fraction 0.618 of the interval at each step and "
          "reuses one of the two test points, so each iteration costs a single new evaluation; that "
          "constant-factor reduction is what makes its convergence rate independent of the function. "
          "Fibonacci search is the optimal rule when the number of evaluations is fixed in advance, and "
          "golden section is its limit as that number grows. Bisection on the derivative converges at "
          "one bit per iteration — slower than Newton's quadratic rate but incapable of diverging, so it "
          "is the reliable fallback. "
          "Every one of these rules assumes the function is unimodal on the interval. On a function with "
          "two valleys they converge on whichever one the first pair of test points indicates, and "
          "report it with the same confidence, so the assumption should be checked against a plot and "
          "not taken on faith.")
    ar = (f"استخدم البحث أحادي البعد قاعدة {method}، فحدّد الحل الأمثل عند {_n(x)} بعد {iterations} "
          f"تكرارة"
          + (f" و{evaluations} تقييماً للدالة" if evaluations else "")
          + f"، وبفترة نهائية عرضها {_n(width)}. "
          "وقاعدة النسبة الذهبية تُبقي كسراً ثابتاً مقداره 0.618 من الفترة في كل خطوة وتعيد استخدام "
          "إحدى نقطتي الاختبار، فتكلّف كل تكرارة تقييماً جديداً واحداً؛ وهذا التقليص بمعامل ثابت هو ما "
          "يجعل معدل تقاربها مستقلاً عن الدالة. "
          "وبحث فيبوناتشي هو القاعدة المثلى عندما يكون عدد التقييمات محدَّداً مقدماً، والنسبة الذهبية "
          "حدُّه عندما يكبر ذلك العدد. والتنصيف على المشتقة يتقارب بمعدل بتٍّ واحد لكل تكرارة — أبطأ من "
          "معدل نيوتن التربيعي لكنه لا يستطيع التباعد، فهو الملاذ الموثوق. "
          "وكل هذه القواعد تفترض أن الدالة أحادية النمط على الفترة. وفي دالةٍ ذات واديين تتقارب على "
          "أيٍّ منهما تشير إليه أول نقطتي اختبار، وتعرضه بالثقة نفسها، فينبغي فحص الافتراض برسمٍ لا "
          "التسليم به.")
    return (ar if lang == "ar" else en), [REFS["kiefer"], REFS["nocedal"], REFS["luenberger"],
                                          REFS["bazaraa"]]


def _lag(lang, candidates=0, multipliers=None, binding=None, **kw):
    mult = ", ".join(f"λ{i + 1} = {_n(v)}" for i, v in enumerate(multipliers or []))
    en = ("The equality-constrained optimum was obtained by the method of Lagrange multipliers: the "
          "Lagrangian L = f − Σ λᵢgᵢ is formed and its stationary points solved for, which gives n + m "
          "equations in the n variables and m multipliers — the first n being ∂L/∂xⱼ = 0 and the last m "
          "the constraints themselves. "
          + (f"The multipliers are {mult}. " if mult else "")
          + "Each multiplier is the rate at which the optimum changes per unit relaxation of its "
            "constraint, which is the same quantity the simplex method reports as a shadow price; a "
            "multiplier of zero says the constraint is not binding and relaxing it would buy nothing. "
          + (f"The system has {candidates} candidate solutions. " if candidates > 1 else "")
          + "The conditions are necessary and not sufficient, so each solution is a candidate and "
            "nothing more: which is a maximum, which a minimum and which neither is settled by the "
            "bordered Hessian or by comparing objective values across the candidates. Reporting a "
            "Lagrange solution as the optimum without that second step is the standard error in applied "
            "work.")
    ar = ("حُصل على الحل الأمثل المقيَّد بقيود المساواة بطريقة مضاعفات لاغرانج: تُشكَّل دالة لاغرانج "
          "L = f − Σ λᵢgᵢ ويُحلّ لنقاطها الحرجة، فتنتج n + m معادلة في n متغيراً وm مضاعفاً — أولاها "
          "n معادلة ∂L/∂xⱼ = 0 وآخرها m هي القيود نفسها. "
          + (f"والمضاعفات هي {mult}. " if mult else "")
          + "وكل مضاعف هو معدل تغيّر الحل الأمثل لكل وحدة تخفيفٍ لقيده، وهو المقدار نفسه الذي تعرضه "
            "طريقة السمبلكس سعراً ظلياً؛ والمضاعف الصفري يقول إن القيد غير مُلزِم وإن تخفيفه لا يفيد. "
          + (f"وللنظام {candidates} حلولاً مرشَّحة. " if candidates > 1 else "")
          + "والشروط ضرورية غير كافية، فكل حلٍّ مرشَّح لا أكثر: وأيُّها أقصى وأيُّها أدنى وأيُّها لا "
            "هذا ولا ذاك تحسمه مصفوفة هِس المُحاطة أو مقارنة قيم دالة الهدف بين المرشَّحين. وعرضُ حلّ "
            "لاغرانج حلاًّ أمثل دون هذه الخطوة الثانية هو الخطأ المعتاد في العمل التطبيقي.")
    return (ar if lang == "ar" else en), [REFS["lagrange"], REFS["bazaraa"], REFS["luenberger"],
                                          REFS["boyd"]]


def _kkt(lang, satisfied=True, binding=None, slack=None, x=None, f=0.0, convex=None, **kw):
    b = _join(binding or [])
    s = _join(slack or [])
    en = ("The inequality-constrained problem was solved numerically and the solution then certified "
          "against the Karush-Kuhn-Tucker conditions, which are the generalisation of Lagrange's "
          "conditions to inequalities. Four conditions are checked and reported separately: "
          "stationarity, that the gradient of the objective is a non-negative combination of the active "
          "constraint gradients; primal feasibility; dual feasibility, that the multipliers on "
          "inequality constraints are non-negative; and complementary slackness, that each multiplier "
          "times its constraint value is zero — which is the condition stating that a constraint either "
          "binds or carries a zero multiplier and never both. "
          + (f"Binding at the optimum: {b}. " if b else "")
          + (f"Slack, and therefore carrying a zero multiplier: {s}. " if s else "")
          + ("All four conditions hold at the reported point. " if satisfied else
             "Not all four conditions hold at the reported point, which means it should not be presented "
             "as an optimum: either the solver stopped early, or the problem is infeasible, or a "
             "constraint is written with the wrong sense. ")
          + ("Because the problem is convex, the KKT conditions are sufficient as well as necessary and "
             "the point is the global optimum."
             if convex else
             "The conditions are necessary but not sufficient unless the problem is convex, so what is "
             "certified here is a local optimum. Several starting points are the minimum precaution "
             "before describing it as the best available plan."))
    ar = ("حُلّت المسألة المقيَّدة بمتباينات عددياً، ثم صُدّق الحل بشروط كاروش-كون-تاكر، وهي تعميم شروط "
          "لاغرانج على المتباينات. وتُفحص أربعة شروط وتُعرض منفصلة: السكونية، وهي أن يكون تدرّج دالة "
          "الهدف تركيباً غير سالب لتدرّجات القيود النشطة؛ والجدوى الأولية؛ والجدوى الثنوية، وهي أن تكون "
          "مضاعفات قيود المتباينة غير سالبة؛ والتراخي التكاملي، وهو أن يكون حاصل ضرب كل مضاعف في قيمة "
          "قيده صفراً — وهو الشرط القائل إن القيد إما مُلزِم أو يحمل مضاعفاً صفرياً ولا يكون الأمران "
          "معاً. "
          + (f"والمُلزِم عند الحل الأمثل: {b}. " if b else "")
          + (f"والمتراخي، ومن ثَمّ حاملُ مضاعفٍ صفري: {s}. " if s else "")
          + ("وتتحقق الشروط الأربعة كلها عند النقطة المعروضة. " if satisfied else
             "ولا تتحقق الشروط الأربعة كلها عند النقطة المعروضة، ومعنى ذلك ألا تُعرض حلاًّ أمثل: فإما "
             "أن الحلّال توقف مبكراً، أو أن المسألة غير ممكنة، أو أن قيداً كُتب باتجاهٍ معكوس. ")
          + ("ولأن المسألة محدّبة فشروط كاروش-كون-تاكر كافية كما هي ضرورية، والنقطة هي الحل الأمثل "
             "الشامل."
             if convex else
             "والشروط ضرورية غير كافية إلا إذا كانت المسألة محدّبة، فالمُصدَّق هنا حلٌّ أمثل محلي. "
             "وتعدُّد نقاط البداية أدنى احتراز قبل وصفه بأفضل خطةٍ متاحة."))
    return (ar if lang == "ar" else en), [REFS["kuhn"], REFS["karush"], REFS["boyd"],
                                          REFS["bazaraa"], REFS["nocedal"]]


def _quad(lang, curvature="convex", value=0.0, global_opt=True, **kw):
    en = (f"The quadratic programme minimises ½xᵀQx + cᵀx over a polyhedron, and the objective here is "
          f"{curvature}, with an optimal value of {_n(value)}. "
          "The definiteness of Q decides everything that follows, which is why it is reported first. "
          + ("With Q positive semi-definite the problem is convex: the KKT conditions are sufficient, "
             "the optimum is global, and any starting point reaches the same value. That guarantee is "
             "what separates quadratic programming from nonlinear programming in general, and it is why "
             "the portfolio and MOTAD problems are tractable at any size."
             if global_opt else
             "With Q indefinite the problem is not convex: there can be several local optima, the point "
             "found is whichever one this start reached, and it must be described as local. Several "
             "starting points are the minimum check, and a global claim needs a global method.")
          + " The quadratic form is the one nonlinear family with a complete and usable theory, which is "
            "why so much applied work — mean-variance portfolios, least squares under constraints, "
            "quadratic approximations of other objectives — is cast into it.")
    ar = (f"تُصغّر البرمجة التربيعية المقدار ½xᵀQx + cᵀx على متعدد سطوح، ودالة الهدف هنا {curvature}، "
          f"وقيمتها المثلى {_n(value)}. "
          "وتحديد إشارة المصفوفة Q يحسم كل ما يتبع، ولهذا يُعرض أولاً. "
          + ("فمع Q موجبة نصف التحديد تكون المسألة محدّبة: فشروط كاروش-كون-تاكر كافية، والحل الأمثل "
             "شامل، وأي نقطة بداية تبلغ القيمة نفسها. وهذا الضمان هو ما يفصل البرمجة التربيعية عن "
             "البرمجة غير الخطية عموماً، وهو سبب قابلية مسألتي المحفظة وMOTAD للحل بأي حجم."
             if global_opt else
             "ومع Q غير محدَّدة الإشارة تكون المسألة غير محدّبة: فقد تتعدد الحلول المثلى المحلية، "
             "والنقطة الموجودة هي ما بلغته هذه البداية، ويجب وصفها بالمحلية. وتعدُّد نقاط البداية أدنى "
             "فحص، والادعاء الشامل يحتاج طريقة شاملة.")
          + " والصورة التربيعية هي العائلة غير الخطية الوحيدة ذات النظرية الكاملة القابلة للاستخدام، "
            "ولهذا يُصاغ فيها كثيرٌ من العمل التطبيقي — محافظ المتوسط-التباين، والمربعات الصغرى "
            "المقيَّدة، والتقريبات التربيعية لدوال هدفٍ أخرى.")
    return (ar if lang == "ar" else en), [REFS["frank"], REFS["wolfe_frac"], REFS["markowitz"],
                                          REFS["boyd"], REFS["bazaraa"]]


def _sep(lang, segments=0, gap=0.0, exact=0.0, **kw):
    en = (f"The separable programme approximates each one-variable curve by {segments} line segments, "
          "which turns the nonlinear problem into a linear one that any simplex code solves. The exact "
          f"nonlinear optimum is {_n(exact)} and the piecewise-linear one differs from it by {_n(gap)}, "
          "so the cost of the approximation is a reported number rather than an assumption. "
          "The method applies whenever the objective is a sum of functions of single variables, which "
          "covers diminishing returns to a divisible input — the standard shape in production and in "
          "crop-response work. At the optimum the marginal returns are equal across activities wherever "
          "the shared resource is used, and that equality is the economic content of the solution: an "
          "activity held at a positive level whose marginal return is below the others signals a solve "
          "that stopped early, not a finding. "
          "Where the curves are not concave the linearisation needs integer restrictions to keep the "
          "segments in order, and the problem stops being a plain linear programme.")
    ar = (f"تقارب البرمجة القابلة للفصل كل منحنى أحادي المتغير بـ{segments} قطعة مستقيمة، فتحوّل "
          f"المسألة غير الخطية إلى خطية يحلّها أي برنامج سمبلكس. والحل الأمثل غير الخطي الدقيق هو "
          f"{_n(exact)} ويفارقه الحل الخطي المتقطع بمقدار {_n(gap)}، فتكلفة التقريب رقمٌ معروض لا "
          "افتراضٌ مسكوتٌ عنه. "
          "وتنطبق الطريقة كلما كانت دالة الهدف مجموع دوالٍ لمتغيرات مفردة، وهذا يغطي تناقص العوائد "
          "لمُدخلٍ قابل للتجزئة — وهو الشكل المعتاد في الإنتاج وفي أعمال استجابة المحصول. وعند الحل "
          "الأمثل تتساوى العوائد الحدّية بين الأنشطة حيث يُستخدم المورد المشترك، وهذا التساوي هو "
          "المحتوى الاقتصادي للحل: فالنشاط القائم بمستوى موجب وعائده الحدّي أدنى من غيره يشير إلى حلٍّ "
          "توقف مبكراً لا إلى نتيجة. "
          "وحيث لا تكون المنحنيات مقعَّرة يحتاج التخطيط إلى قيود صحيحة لإبقاء القطع مرتَّبة، وتكفّ "
          "المسألة عن كونها برمجة خطية صريحة.")
    return (ar if lang == "ar" else en), [REFS["miller_sep"], REFS["hillier"], REFS["taha"],
                                          REFS["bazaraa"]]


def _frac(lang, ratio=0.0, numerator=0.0, denominator=0.0, agrees=True, **kw):
    en = (f"The objective is a ratio of two linear functions, maximised at {_n(ratio)} = {_n(numerator)} "
          f"/ {_n(denominator)}. A ratio is not linear, but Charnes and Cooper showed that the "
          "substitution t = 1/(dᵀx + β) and y = tx turns the problem into an ordinary linear programme, "
          "whose solution divides back to give the original variables. "
          + ("The ratio computed directly from the recovered solution agrees exactly with the "
             "transformed programme's objective, which is the check that the substitution was carried "
             "out correctly — the two are the same number written two ways. "
             if agrees else
             "The ratio computed directly from the recovered solution does not match the transformed "
             "programme's objective, which means the substitution was not carried through correctly and "
             "the result should not be used. ")
          + "The transformation requires the denominator to keep one sign across the whole feasible "
            "region. Where it can cross zero the ratio is unbounded near that crossing and no "
            "transformation rescues it, so the sign should be established before the solve rather than "
            "discovered after it. Ratio objectives are the natural form for efficiency questions — "
            "output per unit of water, cost per tonne, return per unit of risk — which is why the "
            "transformation also underlies data envelopment analysis.")
    ar = (f"دالة الهدف نسبة بين دالتين خطيتين، بلغ أقصاها {_n(ratio)} = {_n(numerator)} / "
          f"{_n(denominator)}. والنسبة ليست خطية، لكن تشارنز وكوبر أثبتا أن التعويض "
          "t = 1/(dᵀx + β) وy = tx يحوّل المسألة إلى برمجة خطية عادية، يُقسَم حلُّها ليعيد المتغيرات "
          "الأصلية. "
          + ("والنسبة المحسوبة مباشرةً من الحل المستعاد تطابق تماماً دالة هدف البرنامج المحوَّل، وهذا "
             "هو التحقق من صحة إجراء التعويض — فهما رقمٌ واحد مكتوبٌ بطريقتين. "
             if agrees else
             "والنسبة المحسوبة مباشرةً من الحل المستعاد لا تطابق دالة هدف البرنامج المحوَّل، ومعنى ذلك "
             "أن التعويض لم يُجرَ على وجهه وألا تُستخدم النتيجة. ")
          + "ويشترط التحويل أن يحفظ المقام إشارةً واحدة على منطقة الجدوى كلها. وحيث يمكنه عبور الصفر "
            "تكون النسبة غير محدودة قرب ذلك العبور ولا ينجيها تحويل، فينبغي إثبات الإشارة قبل الحل لا "
            "اكتشافها بعده. ودوال الهدف النسبية هي الصورة الطبيعية لأسئلة الكفاءة — المخرج لكل وحدة "
            "ماء، والتكلفة للطن، والعائد لكل وحدة مخاطرة — ولهذا يقوم التحويل نفسه تحت تحليل مغلف "
            "البيانات.")
    return (ar if lang == "ar" else en), [REFS["charnes_cc"], REFS["bazaraa"], REFS["taha"]]


def _geo(lang, value=0.0, dod=0, shares=None, **kw):
    sh = ", ".join(f"{100 * v:.1f}%" for v in (shares if shares is not None else []))
    en = (f"The posynomial was minimised at {_n(value)} by the logarithmic transformation: with x = e^z "
          "a sum of products of powers becomes a sum of exponentials of linear functions, which is "
          "convex, so the optimum found is global. That is the reason geometric programming is worth "
          "recognising as a class — the transformed problem carries a guarantee the original form does "
          "not. "
          + (f"At the optimum each term takes a fixed share of the total: {sh}. These shares are the "
             "dual variables of the geometric programme, and the classical solution method solves for "
             "them rather than for the variables. " if sh else "")
          + (f"The degree of difficulty is {dod}. "
             + ("At zero, the shares follow from the exponents alone by linear algebra and no iteration "
                "is needed at all — which is the case the method was built for."
                if dod == 0 else
                "Above zero the dual has that many free dimensions and must itself be optimised.")
             + " ")
          + "Every coefficient must be positive for the transformation to work: a term with a negative "
            "coefficient makes the function a signomial, which the logarithm does not render convex, and "
            "the global guarantee is lost with it. Design problems of the 'least material for a given "
            "volume' kind are the classic application.")
    ar = (f"صُغّرت كثيرة الحدود الموجبة إلى {_n(value)} بالتحويل اللوغاريتمي: فبوضع x = e^z يصير مجموع "
          "حواصل ضرب القوى مجموعَ أُسّياتٍ لدوالٍ خطية، وهو محدَّب، فيكون الحل الموجود شاملاً. وهذا سبب "
          "جدارة البرمجة الهندسية بالتمييز كصنف — فالمسألة المحوَّلة تحمل ضماناً لا تحمله الصورة "
          "الأصلية. "
          + (f"وعند الحل الأمثل يأخذ كل حدٍّ نصيباً ثابتاً من المجموع: {sh}. وهذه الأنصبة هي متغيرات "
             "الثنوي للبرمجة الهندسية، وطريقة الحل الكلاسيكية تحلّ لها لا للمتغيرات. " if sh else "")
          + (f"ودرجة الصعوبة {dod}. "
             + ("وعند الصفر تتبع الأنصبة من الأُسُس وحدها بالجبر الخطي ولا يلزم تكرارٌ أصلاً — وهي "
                "الحالة التي بُنيت الطريقة لها."
                if dod == 0 else
                "وفوق الصفر يكون للثنوي ذلك العدد من الأبعاد الحرة ويلزم تحسينه هو نفسه.")
             + " ")
          + "ويجب أن يكون كل معامل موجباً ليعمل التحويل: فالحدّ ذو المعامل السالب يجعل الدالة "
            "إشاريةً لا يحدّبها اللوغاريتم، ويُفقد معها الضمان الشامل. ومسائل التصميم من نوع «أقل مادة "
            "لحجمٍ معلوم» هي التطبيق الكلاسيكي.")
    return (ar if lang == "ar" else en), [REFS["duffin"], REFS["beightler"], REFS["boyd"]]


def _conv(lang, verdict="convex", points=0, failing=0, smallest=0.0, **kw):
    en = (f"Convexity was tested by sampling the Hessian's eigenvalues at {points} points across the "
          f"region; the smallest eigenvalue seen was {_n(smallest)}, and the function is {verdict}. "
          "The property matters because it decides what a local result is worth: on a convex function "
          "any local minimum is the global minimum, so a converged descent method has finished the job, "
          "and on a non-convex one it has found one valley out of an unknown number. "
          + (f"{failing} of the sampled points have a negative eigenvalue. " if failing else "")
          + "Sampling can refute convexity but cannot establish it: the test covers the points visited "
            "and says nothing about what lies between them. The Hessian is therefore also reported "
            "symbolically, since a proof needs the algebra. Where a function is not convex, the "
            "practical response is several starting points and a result described as local.")
    ar = (f"فُحص التحدُّب بمعاينة القيم الذاتية لمصفوفة هِس عند {points} نقطة في المنطقة؛ وكانت أصغر "
          f"قيمة ذاتية مرئية {_n(smallest)}، والدالة {verdict}. "
          "وتهمّ هذه الخاصية لأنها تحدّد قيمة النتيجة المحلية: فعلى الدالة المحدّبة يكون أي حدٍّ أدنى "
          "محليٍّ هو الأدنى الشامل، فتكون طريقة الهبوط المتقاربة قد أتمّت العمل، وعلى غير المحدّبة تكون "
          "وجدت وادياً من عددٍ مجهول. "
          + (f"و{failing} من النقاط المعاينة لها قيمة ذاتية سالبة. " if failing else "")
          + "والمعاينة تستطيع نقض التحدُّب ولا تستطيع إثباته: فالفحص يغطي النقاط المزارة ولا يقول شيئاً "
            "عما بينها. ولهذا تُعرض مصفوفة هِس رمزياً أيضاً، لأن الإثبات يحتاج الجبر. وحيث لا تكون "
            "الدالة محدّبة فالاستجابة العملية تعدُّد نقاط البداية ووصف النتيجة بالمحلية.")
    return (ar if lang == "ar" else en), [REFS["boyd"], REFS["rockafellar"], REFS["bazaraa"]]


# ------------------------------------------------------------------------------ goal programming
def _goal(lang, method="weighted", goals=0, met=0, missed=None, normalised=True, worst=None,
          lam=None, **kw):
    ms = _join(missed or [])
    names = {"weighted": "weighted goal programming", "lexicographic": "lexicographic (preemptive) goal "
             "programming", "chebyshev": "min-max (Chebyshev) goal programming",
             "fuzzy": "fuzzy goal programming"}
    ar_names = {"weighted": "برمجة الأهداف الموزونة", "lexicographic": "برمجة الأهداف التسلسلية "
                "(ذات الأولويات)", "chebyshev": "برمجة الأهداف بالحد الأدنى-الأعظم",
                "fuzzy": "برمجة الأهداف الضبابية"}
    en = (f"The plan was set by {names.get(method, method)} over {goals} goals, of which {met} were met"
          + (f" and {ms} were not" if ms else "") + ". "
          "A goal programme replaces each target with a constraint plus a pair of deviation variables, "
          "one for falling short and one for overshooting, and penalises only the deviation that is "
          "unwanted. That is why it never reports infeasibility for a missed target: it reports the "
          "miss, and the size of the miss is the result. A target stated as 'at least' must leave the "
          "overshoot unpenalised and 'at most' the shortfall, since penalising both quietly turns the "
          "target into an equality and over-constrains the plan. "
          + ("The deviations were normalised by their own targets before weighting, so each is a "
             "proportion and the weights express relative importance. Without that step the weights are "
             "set by the units of measurement rather than by the planner, and a shortfall in tonnes is "
             "added to one in currency as though they were the same quantity. "
             if normalised else
             "The deviations were weighted in their original units, so the weights are not comparable "
             "across goals measured differently; the analysis should be repeated with normalised "
             "deviations to see whether the weights or the units are doing the work. ")
          + {"weighted": "The weighted form minimises the total penalty and is indifferent to how that "
                         "total is distributed, so it will meet most goals exactly and miss one badly if "
                         "that is the cheapest total.",
             "lexicographic": "The lexicographic form solves the priority levels in sequence, freezing "
                              "what each level achieves before the next begins. No finite set of weights "
                              "reproduces it, because an absolute priority is not a trade-off; once a "
                              "level is missed the levels below it work only inside what is left, so "
                              "their results reflect the ordering as much as the data.",
             "chebyshev": f"The min-max form minimises the largest weighted deviation, held here to "
                          f"{_n(worst)}, and so equalises the misses rather than minimising their total. "
                          "Several goals usually end up tied at that maximum, which is the signature of "
                          "the method and not a coincidence.",
             "fuzzy": f"The fuzzy form replaces each target with a satisfaction band and maximises the "
                      f"least satisfied goal, reaching λ = {_n(lam)}. λ is a degree of satisfaction and "
                      "not a probability, and its scale depends entirely on the tolerances chosen, which "
                      "should be reported with it."}.get(method, "")
          + " The three forms generally give different plans from the same data, and the difference is "
            "the planner's choice of what to be answerable for — the total, the ordering, or the "
            "worst-treated objective. Reporting one form alone presents that choice as a result.")
    ar = (f"ضُبطت الخطة بـ{ar_names.get(method, method)} على {goals} هدفاً، تحقق منها {met}"
          + (f" ولم يتحقق {ms}" if ms else "") + ". "
          "وبرمجة الأهداف تستبدل كل مستهدف بقيدٍ ومتغيّري انحرافٍ، أحدهما للنقص والآخر للتجاوز، "
          "وتعاقب الانحراف غير المرغوب وحده. ولهذا لا تعرض عدم جدوى لمستهدفٍ فائت: بل تعرض الفوات، "
          "ومقدار الفوات هو النتيجة. والمستهدف المصوغ «على الأقل» يجب أن يُترك تجاوزه بلا عقوبة، "
          "و«على الأكثر» نقصُه، لأن معاقبة الطرفين تحوّل المستهدف خفيةً إلى مساواة وتُفرط في تقييد "
          "الخطة. "
          + ("وقد نُسِّبت الانحرافات إلى مستهدفاتها قبل الترجيح، فصار كلٌّ منها نسبةً وصارت الأوزان "
             "تعبّر عن الأهمية النسبية. وبدون هذه الخطوة تضبط وحداتُ القياس الأوزانَ لا المخطِّط، "
             "ويُجمع نقصٌ بالأطنان إلى نقصٍ بالنقد كأنهما مقدارٌ واحد. "
             if normalised else
             "ورُجِّحت الانحرافات بوحداتها الأصلية، فالأوزان غير قابلة للمقارنة بين أهدافٍ مقيسةٍ "
             "بوحداتٍ مختلفة؛ وينبغي إعادة التحليل بانحرافاتٍ منسَّبة لتبيُّن أيُّهما يفعل الفعل: "
             "الأوزان أم الوحدات. ")
          + {"weighted": "والصورة الموزونة تصغّر مجموع العقوبة ولا تبالي بتوزيعه، فتحقق معظم الأهداف "
                         "تماماً وتفوّت واحداً فواتاً شديداً إن كان ذلك أرخص للمجموع.",
             "lexicographic": "والصورة التسلسلية تحلّ مستويات الأولوية تِباعاً، فتجمّد ما يحققه كل "
                              "مستوى قبل بدء التالي. ولا يعيد إنتاجَها أي مجموعة أوزانٍ منتهية، لأن "
                              "الأولوية المطلقة ليست مقايضة؛ ومتى فات مستوى عمل ما تحته داخل ما تبقّى "
                              "فحسب، فتعبّر نتائجه عن الترتيب قدر تعبيرها عن البيانات.",
             "chebyshev": f"وصورة الحد الأدنى-الأعظم تصغّر أكبر انحرافٍ موزون، وقد حُدَّ هنا بـ"
                          f"{_n(worst)}، فتسوّي بين الفوات بدل تصغير مجموعه. وغالباً ما تتعادل عدة "
                          "أهدافٍ عند ذلك الأقصى، وهذه بصمة الطريقة لا مصادفة.",
             "fuzzy": f"والصورة الضبابية تستبدل كل مستهدف بنطاق رضاً وتعظّم أقلَّ الأهداف رضاً، فتبلغ "
                      f"λ = {_n(lam)}. وλ درجةُ رضا لا احتمال، ومقياسها متوقف كلياً على التسامحات "
                      "المختارة، وينبغي عرضها معها."}.get(method, "")
          + " والصور الثلاث تعطي عادةً خططاً مختلفة من البيانات نفسها، والفرق هو اختيار المخطِّط لما "
            "يُسأل عنه — المجموع أم الترتيب أم الهدف الأسوأ حظاً. وعرض صورةٍ واحدة يقدّم ذلك الاختيار "
            "نتيجةً.")
    return (ar if lang == "ar" else en), [REFS["charnes_gp"], REFS["charnes_book"], REFS["ijiri"],
                                          REFS["lee"], REFS["ignizio"], REFS["romero"],
                                          REFS["tamiz"], REFS["jones"]] + (
        [REFS["zimmermann"], REFS["narasimhan"], REFS["zadeh"]] if method == "fuzzy" else [])


def _mo(lang, method="epsilon", k=2, points=0, efficient=0, ideal=None, nadir=None, discrete=False,
        enough=None, **kw):
    en = (f"The trade-off between {k} objectives was traced by the "
          + ("ε-constraint method" if method == "epsilon" else "weighted-sum method")
          + f" over {points} grid points, yielding {efficient} Pareto-efficient plans. "
          "The ideal point takes each objective at its own best and is attainable only if the objectives "
          "do not conflict; the nadir is what each objective falls to when the others are pushed, and "
          "the gap between them is the size of the conflict and the range any grid must cover. "
          + ("The weighted-sum method is the simpler of the two and carries a known blind spot: every "
             "weighted-sum optimum lies on the convex hull of the attainable set, so a Pareto point in "
             "a non-convex dip maximises no weighted sum at all and cannot be found however the weights "
             "are chosen. On a linear programme this costs nothing, since the frontier is convex; with "
             "integer variables or a nonlinear objective it costs part of the frontier. "
             if method != "epsilon" else
             "The ε-constraint method optimises one objective while holding the others at a level, and "
             "moves that level across its range. Unlike the weighted sum it reaches every Pareto point, "
             "including any in a non-convex dip, at a cost of one optimisation per grid point. The "
             "augmented form adds a small weight on the constrained objectives, which removes the weakly "
             "dominated points the plain version returns when a constraint binds loosely — those points "
             "look like frontier members and are not. ")
          + ("With integer variables the frontier is a finite set of isolated points, so a grid can step "
             "over one and never find it; "
             + ("doubling the grid found no further points, so the frontier shown appears complete."
                if enough else
                "doubling the grid found further points, so the grid used is too coarse and the "
                "frontier shown is incomplete.")
             if discrete else
             "With continuous variables the frontier is a curve and the points reported are a sample of "
             "it: a finer grid returns more of them without finding anything new, and the rates of "
             "exchange between consecutive points are what carry the information.")
          + " Every point on the frontier is efficient, so none dominates another and the choice between "
            "them is not a technical question. Where the rate of exchange is far from constant there is "
            "a knee, and that plan is usually the one worth proposing; where it is nearly constant there "
            "is no knee and the choice rests entirely on the planner's priorities.")
    ar = (f"رُسمت المقايضة بين {k} أهداف بطريقة "
          + ("قيد إبسلون" if method == "epsilon" else "المجموع الموزون")
          + f" على {points} نقطة شبكة، فأنتجت {efficient} خطةً كفؤة بمعنى باريتو. "
          "والنقطة المثالية تأخذ كل هدفٍ عند أفضله ولا تُنال إلا إذا لم تتعارض الأهداف؛ ونقطة الحضيض "
          "هي ما يهبط إليه كل هدف عند دفع الآخرين، والفرق بينهما هو حجم التعارض ومدى ما يجب أن تغطيه "
          "أي شبكة. "
          + ("وطريقة المجموع الموزون أبسط الطريقتين وتحمل عيباً معلوماً: فكل حلٍّ أمثل لمجموعٍ موزون "
             "يقع على الغلاف المحدَّب لمجموعة ما يُنال، فنقطةُ باريتو في انخفاضٍ غير محدَّب لا تعظّم أي "
             "مجموعٍ موزون ولا يمكن إيجادها بأي اختيارٍ للأوزان. وهذا لا يكلّف شيئاً في البرمجة الخطية "
             "لأن الحدود محدَّبة؛ ويكلّف جزءاً من الحدود مع المتغيرات الصحيحة أو دالة هدفٍ غير خطية. "
             if method != "epsilon" else
             "وطريقة قيد إبسلون تحسّن هدفاً واحداً مع تثبيت الباقين عند مستوى، وتحرّك ذلك المستوى على "
             "مداه. وخلافاً للمجموع الموزون تبلغ كل نقطة باريتو، ومنها ما يقع في انخفاضٍ غير محدَّب، "
             "بتكلفة عمليةِ تحسينٍ لكل نقطة شبكة. والصورة المعزَّزة تضيف وزناً صغيراً على الأهداف "
             "المقيَّدة، فتُسقط النقاط المهيمَن عليها هيمنةً ضعيفة التي تعيدها الصورة الصريحة حين "
             "يُلزم قيدٌ إلزاماً رخواً — وتلك النقاط تبدو أعضاءً في الحدود وليست منها. ")
          + ("ومع المتغيرات الصحيحة تكون الحدود مجموعةً منتهية من نقاطٍ منفصلة، فقد تخطو الشبكة فوق "
             "إحداها فلا تجدها؛ "
             + ("وقد لم تجد مضاعفةُ الشبكة نقاطاً إضافية، فالحدود المعروضة تبدو كاملة."
                if enough else
                "وقد وجدت مضاعفةُ الشبكة نقاطاً إضافية، فالشبكة المستخدمة أخشن مما ينبغي والحدود "
                "المعروضة ناقصة.")
             if discrete else
             "ومع المتغيرات المتصلة تكون الحدود منحنى والنقاط المعروضة معاينةً له: فالشبكة الأدقّ تعيد "
             "مزيداً منها دون أن تجد جديداً، ومعدلات التبادل بين النقاط المتعاقبة هي ما يحمل "
             "المعلومة.")
          + " وكل نقطةٍ على الحدود كفؤة، فلا تهيمن إحداها على أخرى والاختيار بينها ليس مسألة فنية. "
            "وحيث يكون معدل التبادل بعيداً عن الثبات توجد رُكبة، وتلك الخطة هي ما يستحق الاقتراح "
            "عادةً؛ وحيث يكون شبه ثابت فلا رُكبة ويقوم الاختيار كلياً على أولويات المخطِّط.")
    return (ar if lang == "ar" else en), [REFS["haimes"], REFS["chankong"], REFS["mavrotas"],
                                          REFS["pareto_mo"], REFS["steuer"], REFS["ehrgott"],
                                          REFS["miettinen"], REFS["hazell_mo"]]


# ------------------------------------------------------------------------------------ MCDM
def _ahp(lang, n=3, cr=0.0, acceptable=True, top=None, experts=1, fuzzy=False, worst=None, **kw):
    en = (f"Priorities for {n} criteria were derived by the analytic hierarchy process from pairwise "
          "comparisons on Saaty's 1-to-9 scale, taking the principal eigenvector of the comparison "
          "matrix. "
          + (f"The heaviest weight falls on {top}. " if top else "")
          + f"The consistency ratio is {cr:.4f}, the consistency index divided by the average index of "
            "randomly filled matrices of the same order — the comparison is against what random answers "
            "would give, not against zero. "
          + ("Saaty's convention accepts a ratio up to 0.10, so the judgements are consistent enough to "
             "use. The threshold is a convention and not a statistical test: it has no sampling "
             "distribution behind it, and a ratio just under it is not evidence of anything."
             if acceptable else
             "The ratio exceeds 0.10, so the judgements contradict one another more than random answers "
             "would be expected to and the priorities should not be used as they stand."
             + (f" The single most inconsistent judgement is {worst}." if worst else ""))
          + (f" The {experts} experts were combined by the geometric mean of their judgements, which is "
             "the only correct average for ratio comparisons: the arithmetic mean breaks reciprocity, so "
             "that a combined matrix can assert that A is k times B while B is more than 1/k times A. "
             "Combining usually improves the consistency ratio, which is a property of averaging and not "
             "evidence that the experts agree, so the spread between them is reported beside the "
             "combination." if experts > 1 else "")
          + (" The judgements were given as triangular fuzzy numbers and the weights derived by extent "
             "analysis, which keeps an expert's hedge in the arithmetic rather than averaging it away at "
             "the start. Extent analysis can assign a zero weight and so drop a criterion from the "
             "analysis entirely — a known and much-criticised feature of the method rather than a "
             "property of the data — so the crisp weights are reported alongside." if fuzzy else "")
          + " The eigenvector and the geometric-mean approximation coincide exactly for a perfectly "
            "consistent matrix, and the gap between them is itself a reading of how much inconsistency "
            "there is.")
    ar = (f"استُخلصت أوزان {n} معايير بالعملية الهرمية التحليلية من مقارنات ثنائية على مقياس ساعاتي من "
          "1 إلى 9، بأخذ المتجه الذاتي الرئيس لمصفوفة المقارنة. "
          + (f"وأثقل وزنٍ على {top}. " if top else "")
          + f"ونسبة الاتساق {cr:.4f}، وهي دليل الاتساق مقسوماً على الدليل المتوسط لمصفوفاتٍ عشوائية من "
            "الرتبة نفسها — فالمقارنة بما تعطيه الإجابات العشوائية لا بالصفر. "
          + ("وعُرف ساعاتي يقبل نسبةً حتى 0.10، فالأحكام متسقة بما يكفي للاستخدام. والحدّ عُرفٌ لا "
             "اختبارٌ إحصائي: فلا توزيع معاينةٍ خلفه، والنسبة التي تقلّ عنه بقليل ليست دليلاً على شيء."
             if acceptable else
             "والنسبة تتجاوز 0.10، فالأحكام تتناقض فيما بينها أكثر مما يُتوقع من إجاباتٍ عشوائية ولا "
             "ينبغي استخدام الأوزان كما هي."
             + (f" وأشدُّ الأحكام تناقضاً هو {worst}." if worst else ""))
          + (f" وقد جُمع {experts} خبيراً بالمتوسط الهندسي لأحكامهم، وهو المتوسط الصحيح وحده لمقارنات "
             "النسب: فالمتوسط الحسابي ينقض التقابل، حتى تؤكد المصفوفة المجموعة أن A تساوي k مرةً B "
             "وأن B تزيد على 1/k مرةً A. والجمع يحسّن نسبة الاتساق عادةً، وهذه خاصية المتوسطات لا "
             "دليلٌ على اتفاق الخبراء، فيُعرض التفاوت بينهم إلى جانب الجمع." if experts > 1 else "")
          + (" وأُعطيت الأحكام أعداداً ضبابية مثلثية واستُخلصت الأوزان بتحليل المدى، وهو ما يُبقي تحوّط "
             "الخبير في الحساب بدل تمييعه في البداية. وتحليل المدى قد يُسند وزناً صفرياً فيُسقط معياراً "
             "من التحليل كلياً — وهي خاصية معلومة كثيرة النقد في الطريقة لا خاصية في البيانات — فتُعرض "
             "الأوزان الصريحة إلى جانبها." if fuzzy else "")
          + " ويتطابق المتجه الذاتي وتقريب المتوسط الهندسي تماماً في المصفوفة التامة الاتساق، والفرق "
            "بينهما قراءةٌ في ذاته لمقدار اللااتساق.")
    refs = [REFS["saaty"], REFS["saaty_book"], REFS["saaty_ri"], REFS["aczel"], REFS["figueira"]]
    if experts > 1:
        refs.append(REFS["forman"])
    if fuzzy:
        refs += [REFS["chang"], REFS["vanlaarhoven"], REFS["wang_fahp"], REFS["zadeh"]]
    return (ar if lang == "ar" else en), refs


def _wts(lang, scheme="entropy", top=None, n=3, agree=None, **kw):
    names = {"entropy": "Shannon entropy", "critic": "CRITIC", "bwm": "the Best-Worst Method",
             "swara": "SWARA", "equal": "equal weighting"}
    ar_names = {"entropy": "إنتروبي شانون", "critic": "CRITIC", "bwm": "طريقة الأفضل-الأسوأ",
                "swara": "SWARA", "equal": "الترجيح المتساوي"}
    en = (f"Weights for {n} criteria were derived by {names.get(scheme, scheme)}"
          + (f", with the largest on {top}" if top else "") + ". "
          + {"entropy": "Entropy weighting reads the weights off the decision matrix itself: a criterion "
                        "on which the alternatives differ widely carries more information and so more "
                        "weight, and one on which they are identical carries none. Its appeal is that it "
                        "asks the decision maker nothing, and its limit is that information is not "
                        "importance — a criterion nobody cares about can dominate the weights simply "
                        "because the alternatives happen to differ on it.",
             "critic": "CRITIC multiplies each criterion's contrast, measured by its standard deviation, "
                       "by its conflict with the others, measured as the sum of one minus its "
                       "correlations. The second half is the refinement over entropy weighting: a "
                       "criterion that duplicates another adds no information however much it varies, "
                       "and entropy counts such a pair twice while CRITIC does not.",
             "bwm": "The Best-Worst Method asks only for comparisons against the best criterion and "
                    "against the worst, which is 2n − 3 judgements rather than the n(n − 1)/2 of a full "
                    "comparison matrix. Fewer questions mean less respondent fatigue and, in the "
                    "method's originating study, more consistent answers; a consistency ratio is derived "
                    "from the two vectors and reported in the same way as in AHP.",
             "swara": "SWARA asks the expert only to rank the criteria and then to state how much less "
                      "important each is than the one above it, from which the weights follow by "
                      "recursion. It is the lightest of the subjective schemes and the most transparent "
                      "to a non-specialist, and its weights depend entirely on the ordering given — so "
                      "the ordering, not the arithmetic, is what has to be defended.",
             "equal": "Equal weighting assumes no information about relative importance. It is a "
                      "defensible default and a necessary baseline: a ranking that holds under equal "
                      "weights is not a product of the weighting."}.get(scheme, "")
          + (" The ranking was computed under each scheme in turn. "
             + ("The winner is the same under all of them, so the weights are not deciding the outcome "
                "and no further argument about them is needed."
                if agree else
                "The winner depends on which scheme is used, which means the weights rather than the "
                "data are deciding the outcome; whichever is adopted must then be defended on its own "
                "terms, and the alternatives favoured by the others reported with it.")
             if agree is not None else ""))
    ar = (f"استُخلصت أوزان {n} معايير بطريقة {ar_names.get(scheme, scheme)}"
          + (f"، وأكبرها على {top}" if top else "") + ". "
          + {"entropy": "وترجيح الإنتروبي يقرأ الأوزان من مصفوفة القرار نفسها: فالمعيار الذي تتباعد "
                        "عليه البدائل يحمل معلومةً أكبر ومن ثَمّ وزناً أكبر، والذي تتماثل عليه لا يحمل "
                        "شيئاً. ومزيّته أنه لا يسأل متخذ القرار شيئاً، وحدُّه أن المعلومة ليست أهمية — "
                        "فالمعيار الذي لا يبالي به أحد قد يسود الأوزان لمجرد أن البدائل اختلفت عليه.",
             "critic": "وCRITIC تضرب تباين كل معيار، مقيساً بانحرافه المعياري، في تعارضه مع غيره، "
                       "مقيساً بمجموع واحدٍ ناقص ارتباطاته. والشطر الثاني هو التحسين على ترجيح "
                       "الإنتروبي: فالمعيار المكرِّر لغيره لا يضيف معلومةً مهما تباين، والإنتروبي يعدّ "
                       "هذا الزوج مرتين وCRITIC لا تفعل.",
             "bwm": "وطريقة الأفضل-الأسوأ لا تطلب إلا مقارنات مع أفضل المعايير ومع أسوأها، وهي "
                    "2n − 3 حكماً بدل n(n − 1)/2 لمصفوفة مقارنةٍ كاملة. وقلّة الأسئلة تعني إجهاداً أقل "
                    "للمستجيب، وفي الدراسة التي نشأت فيها الطريقة إجاباتٍ أكثر اتساقاً؛ وتُستخلص نسبة "
                    "اتساق من المتجهين وتُعرض كما في العملية الهرمية التحليلية.",
             "swara": "وSWARA لا تطلب من الخبير إلا ترتيب المعايير ثم بيان مقدار ما يقلّ به كلٌّ عن "
                      "الذي فوقه، فتتبع الأوزان بالتكرار. وهي أخفّ الطرق الذاتية وأشدّها شفافيةً لغير "
                      "المتخصص، وأوزانها متوقفة كلياً على الترتيب المعطى — فالترتيب لا الحساب هو ما "
                      "يلزم الدفاع عنه.",
             "equal": "والترجيح المتساوي لا يفترض معلومةً عن الأهمية النسبية. وهو افتراضٌ مبدئي قابل "
                      "للدفاع وخطُّ أساسٍ لازم: فالترتيب الذي يثبت بأوزانٍ متساوية ليس نتاج "
                      "الترجيح."}.get(scheme, "")
          + (" وقد حُسب الترتيب بكل طريقة على التوالي. "
             + ("والفائز واحد في جميعها، فالأوزان لا تحسم النتيجة ولا يلزم مزيد جدالٍ فيها."
                if agree else
                "والفائز يتوقف على الطريقة المستخدمة، ومعنى ذلك أن الأوزان لا البيانات تحسم النتيجة؛ "
                "فأيُّها اعتُمدت وجب الدفاع عنها بذاتها، وعرضُ البدائل التي تفضّلها الأخرى معها.")
             if agree is not None else ""))
    refs = {"entropy": [REFS["shannon"], REFS["zeleny"]], "critic": [REFS["diakoulaki"]],
            "bwm": [REFS["rezaei"], REFS["rezaei16"]], "swara": [REFS["kersuliene"]],
            "equal": [REFS["belton"]]}.get(scheme, [])
    return (ar if lang == "ar" else en), refs + [REFS["figueira"], REFS["triantaphyllou"]]


def _dem(lang, drivers=None, prominent=None, gap=0.0, **kw):
    dr = _join(drivers or [])
    en = ("DEMATEL was used to separate the criteria that drive the system from those that are driven. "
          "Direct influences are normalised and the total-relation matrix T = N(I − N)⁻¹ then sums "
          "influence over every path rather than the direct links alone, which is the method's "
          f"contribution. The closed form was checked against the summed series N + N² + N³ + …, and the "
          f"two agree to {gap:.2e}. "
          + (f"The drivers, those with a positive D − R, are {dr}. " if dr else "")
          + (f"The most prominent criterion by D + R is {prominent}, which is the one most entangled "
             "with the rest — prominence measures involvement, not importance. " if prominent else "")
          + "The distinction matters for policy: an intervention on a driver propagates through the "
            "system, while one on a driven criterion mostly registers what is happening elsewhere. The "
            "threshold above which an influence is drawn is a choice, and it should be reported, since a "
            "lower one shows more structure at the cost of showing noise.")
    ar = ("استُخدمت DEMATEL لفصل المعايير المحرِّكة للنظام عن المُحرَّكة. وتُنسَّب التأثيرات المباشرة ثم "
          "تجمع مصفوفة العلاقة الكلية T = N(I − N)⁻¹ التأثير على كل المسارات لا الصلات المباشرة وحدها، "
          f"وهذه إضافة الطريقة. وقد فُحصت الصورة المغلقة مقابل المتسلسلة المجموعة N + N² + N³ + …، "
          f"واتفقتا إلى {gap:.2e}. "
          + (f"والمحرِّكات، أي ذوات D − R الموجبة، هي {dr}. " if dr else "")
          + (f"وأبرز المعايير بمقياس D + R هو {prominent}، وهو الأشد تشابكاً مع غيره — فالبروز يقيس "
             "التداخل لا الأهمية. " if prominent else "")
          + "والتمييز مهم للسياسة: فالتدخل في محرِّكٍ ينتشر في النظام، والتدخل في معيارٍ مُحرَّك يسجّل "
            "في الأغلب ما يجري في مكانٍ آخر. والحدّ الذي يُرسم التأثير فوقه اختيارٌ ينبغي عرضه، لأن "
            "خفضه يُظهر بنيةً أكثر بثمن إظهار الضجيج.")
    return (ar if lang == "ar" else en), [REFS["gabus"], REFS["si_dematel"], REFS["figueira"]]


def _rank(lang, method="TOPSIS", best=None, n_methods=1, unanimous=None, tau=None, ties=None, **kw):
    en = (f"The alternatives were ranked by {method}"
          + (f", which places {best} first" if best else "") + ". "
          + {"SAW": "Simple additive weighting normalises each criterion, multiplies by the weights and "
                    "adds. It assumes the criteria are fully compensatory — a poor score on one can be "
                    "bought off by a good score on another — and where a criterion is a requirement "
                    "rather than a preference that assumption is wrong and the criterion belongs among "
                    "the constraints.",
             "TOPSIS": "TOPSIS builds the best imaginable alternative from the best score on every "
                       "criterion and the worst from the worst, then ranks by the share of the total "
                       "distance taken by the gap from the anti-ideal. The ideal usually belongs to no "
                       "alternative at all, so the ranking is by resemblance to something that does not "
                       "exist; this is also why adding or removing an alternative can reorder the rest.",
             "VIKOR": "VIKOR reports two quantities before combining them: S, the weighted sum of each "
                      "alternative's shortfall from the best, and R, its largest single shortfall. Q "
                      "mixes them in the proportion v, so Q without v is half a result. The method also "
                      "tests its own winner for acceptable advantage and acceptable stability, and where "
                      "those fail it calls for a set of compromise solutions rather than a winner — a "
                      "test most applications omit.",
             "PROMETHEE II": "PROMETHEE compares every pair on every criterion and turns each difference "
                             "into a preference degree through an explicit preference function with an "
                             "indifference threshold q and a preference threshold p. PROMETHEE I keeps "
                             "the positive and negative flows apart and leaves pairs incomparable where "
                             "they disagree; PROMETHEE II subtracts them for a complete ranking, which "
                             "is a convention rather than a discovery, so the incomparabilities are "
                             "worth reporting.",
             "ELECTRE I": "ELECTRE does not score. For each ordered pair it measures the weight "
                          "supporting the claim that one outranks the other and the worst criterion on "
                          "which that claim fails, and pairs passing both thresholds form an outranking "
                          "graph whose kernel is the answer. The output is a shortlist rather than a "
                          "ranking, which is the right form when the criteria are not commensurable.",
             "WASPAS": "WASPAS mixes a weighted sum with a weighted product in the proportion λ. The sum "
                       "forgives a weak score that is offset elsewhere and the product does not, since a "
                       "near-zero factor drags the whole product down, so λ fixes a position between "
                       "full compensation and none.",
             "COPRAS": "COPRAS weighs the benefit criteria against the cost criteria and reports the "
                       "result as a percentage of the best alternative, which answers how much worse the "
                       "others are and not only which is better.",
             "MOORA": "MOORA gives two answers from one normalisation: the ratio system, which subtracts "
                      "weighted costs from weighted benefits and is compensatory, and the "
                      "reference-point approach, which minimises the largest weighted gap from the ideal "
                      "and is not. Where they disagree the alternative in question is uneven across the "
                      "criteria, which is worth knowing before choosing it.",
             "EDAS": "EDAS measures distance from the average alternative rather than from the ideal, "
                     "counting only how far above the average each alternative rises and how far below "
                     "it falls. That makes it stable when one extreme alternative would otherwise "
                     "stretch the scale, at the cost that adding a very poor alternative moves the "
                     "average and so every score."}.get(method, "")
          + (f" The same matrix was then pushed through {n_methods} methods. "
             + ("Every one of them puts the same alternative first, which is the strongest result this "
                "kind of analysis can give: the choice does not depend on the method."
                if unanimous else
                "They do not agree on the winner. That disagreement is itself the finding and should be "
                "reported as such, rather than resolved by adopting the method with the preferred "
                "answer.")
             + (f" Kendall's τ between the methods averages {tau:+.3f}." if tau is not None else "")
             if n_methods > 1 else "")
          + (f" {ties} method(s) leave the top place shared, which is a statement that the evidence does "
             "not separate those alternatives and should not be broken by reading the first name off a "
             "sorted table." if ties else "")
          + " One axiom is checked on every method rather than assumed: where one alternative is at "
            "least as good on every criterion and better on one, no method may rank the other above it. "
            "It is the only universal test available, since the methods disagree about everything else, "
            "and it is what catches a cost criterion entered as a benefit or a rank taken the wrong way "
            "round.")
    ar = (f"رُتِّبت البدائل بطريقة {method}"
          + (f"، فجعلت {best} أولاً" if best else "") + ". "
          + {"SAW": "والترجيح الجمعي البسيط ينسّب كل معيار ويضرب في الأوزان ويجمع. وهو يفترض تعويضيةً "
                    "تامة بين المعايير — فالدرجة الضعيفة في أحدها تُشترى بدرجةٍ قوية في آخر — وحيث يكون "
                    "المعيار شرطاً لا تفضيلاً يكون الافتراض خاطئاً ويكون موضع المعيار بين القيود.",
             "TOPSIS": "وTOPSIS تبني أفضل بديلٍ متصوَّر من أفضل درجةٍ في كل معيار وأسوأه من الأسوأ، ثم "
                       "ترتّب بنصيب المسافة الكلية الذي تأخذه الفجوة عن البديل المضاد. والمثالي لا "
                       "يكون عادةً أي بديلٍ موجود، فالترتيب بالشبه بشيءٍ غير موجود؛ وهذا أيضاً سبب "
                       "إمكان إعادة ترتيب البقية بإضافة بديلٍ أو حذفه.",
             "VIKOR": "وVIKOR تعرض مقدارين قبل جمعهما: S وهو مجموع نقص كل بديل عن الأفضل موزوناً، وR "
                      "وهو أكبر نقصٍ منفرد له. وQ تمزجهما بنسبة v، فعرضُ Q بلا v نصفُ نتيجة. وتفحص "
                      "الطريقة فائزها بشرطي الميزة المقبولة والاستقرار المقبول، وحيث يفشلان تدعو إلى "
                      "مجموعةِ حلولٍ توفيقية لا إلى فائز — وهو فحصٌ تُسقطه معظم التطبيقات.",
             "PROMETHEE II": "وPROMETHEE تقارن كل زوجٍ في كل معيار وتحوّل كل فرقٍ إلى درجة تفضيلٍ عبر "
                             "دالة تفضيلٍ صريحة لها حدُّ لامبالاة q وحدُّ تفضيل p. وPROMETHEE I تُبقي "
                             "التدفقين الموجب والسالب منفصلين وتترك أزواجاً غير قابلة للمقارنة حيث "
                             "يتعارضان؛ وPROMETHEE II تطرحهما لترتيبٍ كامل، وهو عُرف لا كشف، فتستحق "
                             "حالات عدم القابلية للمقارنة العرض.",
             "ELECTRE I": "وELECTRE لا تمنح درجات. فهي تقيس لكل زوجٍ مرتَّب الوزنَ المؤيد لادعاء تفوّق "
                          "أحدهما وأسوأ معيارٍ يفشل فيه الادعاء، وتشكّل الأزواج المجتازة للحدّين "
                          "مُخطَّط تفوّقٍ نواتُه هي الجواب. والمخرج قائمةٌ مختصرة لا ترتيب، وهي الصورة "
                          "الصحيحة حين لا تكون المعايير قابلةً للقياس المشترك.",
             "WASPAS": "وWASPAS تمزج مجموعاً موزوناً بحاصل ضربٍ موزون بنسبة λ. والمجموع يغفر الدرجة "
                       "الضعيفة المعوَّضة في غيرها وحاصل الضرب لا يغفرها، لأن عاملاً قريباً من الصفر "
                       "يسحب الحاصل كله، فتثبّت λ موضعاً بين التعويض التام وانعدامه.",
             "COPRAS": "وCOPRAS توازن معايير المنفعة بمعايير الكلفة وتعرض النتيجة نسبةً مئوية من أفضل "
                       "بديل، فتجيب عن مقدار سوء البقية لا عن أيّها أفضل فحسب.",
             "MOORA": "وMOORA تعطي جوابين من تنسيبٍ واحد: نظام النسبة، الذي يطرح الكلف الموزونة من "
                      "المنافع الموزونة وهو تعويضي، ومنهج النقطة المرجعية، الذي يصغّر أكبر فجوةٍ "
                      "موزونة عن المثالي وليس تعويضياً. وحيث يتعارضان يكون البديل المعنيّ غير متوازنٍ "
                      "بين المعايير، وهذا يستحق المعرفة قبل اختياره.",
             "EDAS": "وEDAS تقيس المسافة عن البديل المتوسط لا عن المثالي، فتعدّ فقط مقدار ما يعلو به "
                     "كل بديلٍ عن المتوسط ومقدار ما يهبط. وهذا يجعلها مستقرة حين يَمُدّ بديلٌ متطرف "
                     "المقياسَ لولا ذلك، بثمن أن إضافة بديلٍ سيء جداً تحرّك المتوسط ومن ثَمّ كل "
                     "الدرجات."}.get(method, "")
          + (f" ثم أُمِرّت المصفوفة نفسها على {n_methods} طريقة. "
             + ("وكلها تجعل البديل نفسه أولاً، وهذه أقوى نتيجةٍ يعطيها هذا النوع من التحليل: فالاختيار "
                "لا يتوقف على الطريقة."
                if unanimous else
                "ولا تتفق على الفائز. وهذا الاختلاف نفسه هو النتيجة وينبغي عرضه كذلك، لا حلُّه "
                "باعتماد الطريقة ذات الجواب المفضَّل.")
             + (f" ومتوسط تاو كندال بين الطرق {tau:+.3f}." if tau is not None else "")
             if n_methods > 1 else "")
          + (f" و{ties} من الطرق تترك المركز الأول مشتركاً، وهذا تصريحٌ بأن الدليل لا يفصل بين تلك "
             "البدائل ولا ينبغي كسره بقراءة أول اسمٍ من جدولٍ مرتَّب." if ties else "")
          + " وتُفحص بديهيةٌ واحدة على كل طريقة بدل افتراضها: فحيث يكون بديلٌ لا أسوأ في كل معيار "
            "وأفضل في واحد، لا يجوز لأي طريقة أن ترتّب الآخر فوقه. وهي الفحص الشامل الوحيد المتاح، "
            "لأن الطرق تتعارض في كل ما عداه، وهي ما يكشف معيار كلفةٍ أُدخل منفعةً أو رتبةً أُخذت "
            "معكوسة.")
    refs = {"SAW": [REFS["hwang"]], "TOPSIS": [REFS["hwang"]],
            "VIKOR": [REFS["opricovic"], REFS["opricovic98"]],
            "PROMETHEE II": [REFS["brans"], REFS["brans_mareschal"]],
            "ELECTRE I": [REFS["roy"], REFS["roy_book"], REFS["wang_rev"]],
            "WASPAS": [REFS["zavadskas_w"]], "COPRAS": [REFS["zavadskas_c"]],
            "MOORA": [REFS["brauers"]], "EDAS": [REFS["ghorabaee"]]}.get(method, [])
    extra = [REFS["triantaphyllou"], REFS["zanakis"], REFS["figueira"], REFS["belton"]]
    if n_methods > 1:
        extra.append(REFS["kendall_tau"])
    return (ar if lang == "ar" else en), refs + extra


def _sens(lang, method="TOPSIS", base=None, span=0.5, flips=0, smallest=None, criteria=None, **kw):
    cs = _join(criteria or [])
    en = (f"The ranking's dependence on the weights was tested by moving each criterion's weight across "
          f"a band of ±{100 * span:.0f}%, rescaling the others to keep the total at one, and recording "
          f"where the first place changes hands under {method}. "
          + ("No single weight within that band changes the winner, so the first place does not rest on "
             "the exact weights. That is the strongest statement a sensitivity analysis can make in a "
             "ranking's favour, and it should be made explicitly, because a ranking published without it "
             "cannot be distinguished from one that turns on a rounding choice."
             if not flips else
             f"The winner changes at {flips} of the tested weight settings"
             + (f", the earliest after a change of {smallest:+.1f}%" if smallest is not None else "")
             + (f", and the criteria whose weight can flip the result are {cs}" if cs else "")
             + ". A result that turns on a change that small should be presented as a close call between "
               "the alternatives concerned, not as a ranking, and the criteria identified are the ones "
               "worth a second round of elicitation.")
          + " Weights are the softest numbers in a multi-criteria analysis: they come from judgement, "
            "they are rarely elicited twice, and they are the part of the method a reader cannot check. "
            "A sensitivity analysis is therefore not an appendix to the result but part of it.")
    ar = (f"فُحص توقّف الترتيب على الأوزان بتحريك وزن كل معيار على نطاق ±{100 * span:.0f}%، مع إعادة "
          f"قياس الباقي ليبقى المجموع واحداً، وتسجيل حيث ينتقل المركز الأول بطريقة {method}. "
          + ("ولا يغيّر أي وزنٍ منفرد داخل ذلك النطاق الفائزَ، فالمركز الأول لا يقوم على الأوزان "
             "بالضبط. وهذه أقوى عبارةٍ يقولها تحليل الحساسية في صالح ترتيب، وينبغي قولها صريحةً، لأن "
             "الترتيب المنشور بدونها لا يُفرَّق عن ترتيبٍ يدور على اختيار تقريب."
             if not flips else
             f"ويتغيّر الفائز في {flips} من إعدادات الأوزان المفحوصة"
             + (f"، وأولها بعد تغيّرٍ مقداره {smallest:+.1f}%" if smallest is not None else "")
             + (f"، والمعايير التي يستطيع وزنها قلب النتيجة هي {cs}" if cs else "")
             + ". والنتيجة التي تدور على تغيّرٍ بهذا الصغر ينبغي عرضها اختياراً متقارباً بين البدائل "
               "المعنية لا ترتيباً، والمعايير المحدَّدة هي ما يستحق جولة استقصاءٍ ثانية.")
          + " والأوزان أضعف أرقام التحليل متعدد المعايير: فهي من الحكم، ويندر استقصاؤها مرتين، وهي "
            "الجزء الذي لا يستطيع القارئ فحصه من الطريقة. ولهذا لا يكون تحليل الحساسية ملحقاً "
            "بالنتيجة بل جزءاً منها.")
    return (ar if lang == "ar" else en), [REFS["triantaphyllou"], REFS["zanakis"], REFS["belton"],
                                          REFS["keeney"]]


def code(kind: str, **kw) -> dict:
    """Python, R and Stata code for the topic on screen, with the honest note on what each can do."""
    if kind in ("unconstrained", "linesearch", "convexity"):
        f = kw.get("f", "100*(x2 - x1**2)**2 + (1 - x1)**2")
        start = kw.get("start", [-1.2, 1.0])
        py = ["from analytics import nlp",
              f'fn = nlp.function("{f}", names=["x1", "x2"])',
              "print(fn.written()); print(fn.gradient_written()); print(fn.hessian_written())",
              "print(nlp.stationary_points(fn)['table'])          # the analytic route first",
              f"r = nlp.descend(fn, {list(start)}, method='newton')   # 'gradient', 'newton', 'bfgs'",
              "print(r.path); print(r.note)",
              f"print(nlp.compare_methods(fn, {list(start)})['table'])   # the cost of each method",
              "print(nlp.convexity(fn)['verdict'])",
              "# one dimension:",
              "print(nlp.golden_section(lambda t: (t - 1.3)**2, -5, 5)['table'])",
              "print(nlp.fibonacci_search(lambda t: (t - 1.3)**2, -5, 5, n=20)['note'])"]
        r = ["# base R: optim() carries all three methods, and numDeriv gives exact-ish derivatives",
             f'f <- function(x) {{ {f.replace("x1", "x[1]").replace("x2", "x[2]").replace("**", "^")} }}',
             "g <- function(x) numDeriv::grad(f, x)      # install.packages('numDeriv')",
             f"optim(c({', '.join(str(v) for v in start)}), f, gr = g, method = 'BFGS',",
             "      control = list(reltol = 1e-12), hessian = TRUE)",
             f"optim(c({', '.join(str(v) for v in start)}), f, method = 'CG')     # conjugate gradient",
             "nlm(f, c(-1.2, 1))                          # a Newton-type method with a trace",
             "# nloptr gives the full set of algorithms with explicit stopping rules:",
             "# nloptr::nloptr(x0, eval_f = f, opts = list(algorithm = 'NLOPT_LD_LBFGS', xtol_rel = 1e-10))",
             "optimize(function(t) (t - 1.3)^2, c(-5, 5), tol = 1e-10)   # one dimension"]
        stt = ["* Stata optimises through `optimize()` in Mata, which is where this work belongs",
               "mata:",
               "void f(todo, x, y, g, H) {",
               "    y = 100*(x[2] - x[1]^2)^2 + (1 - x[1])^2",
               "}",
               "S = optimize_init()",
               "optimize_init_evaluator(S, &f())",
               "optimize_init_which(S, \"min\")",
               "optimize_init_params(S, (-1.2, 1))",
               "optimize_init_technique(S, \"bfgs\")        // or \"nr\" for Newton-Raphson",
               "x = optimize(S)",
               "x",
               "optimize_result_gradient(S)",
               "optimize_result_Hessian(S)",
               "end",
               "* `ml` uses the same machinery for likelihoods, which is the usual way an",
               "* econometrician meets these algorithms."]
    elif kind in ("lagrange", "kkt"):
        py = ["from analytics import nlp",
              'fn = nlp.function("(x1-2)**2 + (x2-1)**2", names=["x1", "x2"])',
              'print(nlp.lagrange(fn, ["x1 + x2 = 2"])["table"])        # exact, symbolic',
              'k = nlp.kkt(fn, inequalities=["x1 + x2 <= 2"], bounds=[(0, None), (0, None)])',
              'print(k["checks"]); print(k["table"]); print(k["note"])  # all four conditions'  ]
        r = ["# equality constraints, symbolically, with Ryacas or by hand; numerically with alabama",
             "f  <- function(x) (x[1] - 2)^2 + (x[2] - 1)^2",
             "hin <- function(x) 2 - x[1] - x[2]          # hin >= 0  is  x1 + x2 <= 2",
             "a <- alabama::auglag(c(0.5, 0.5), fn = f, hin = hin)   # install.packages('alabama')",
             "a$par; a$value; a$lambda                   # lambda holds the multipliers",
             "# nloptr reports the same with explicit KKT tolerances:",
             "# nloptr::nloptr(x0, eval_f = f, eval_g_ineq = function(x) x[1] + x[2] - 2,",
             "#                opts = list(algorithm = 'NLOPT_LD_SLSQP', xtol_rel = 1e-12))",
             "# the multipliers are the shadow prices: re-solve with the bound at 2 + h and",
             "# divide the change in the objective by h to confirm them numerically."]
        stt = ["* Mata's optimize() handles only unconstrained problems, so a constrained",
               "* problem is either penalised or solved with moptimize / a quadratic programme.",
               "mata:",
               "// penalty form: minimise f + M * max(0, g)^2 for a large M, raising M",
               "void pf(todo, x, y, g, H) {",
               "    y = (x[1]-2)^2 + (x[2]-1)^2 + 1e6 * max((0, x[1]+x[2]-2))^2",
               "}",
               "S = optimize_init(); optimize_init_evaluator(S, &pf())",
               "optimize_init_which(S, \"min\"); optimize_init_params(S, (0.5, 0.5))",
               "optimize(S)",
               "end",
               "* The penalty route converges slowly and gives no multipliers, which is why",
               "* the platform solves it with SLSQP and reports the KKT conditions directly."]
    elif kind == "quadratic":
        py = ["from analytics import nlp",
              "r = nlp.quadratic(Q=[[2, 0.5], [0.5, 1]], c=[-3, -1],",
              "                  Aeq=[[1, 1]], beq=[1], lower=[0, 0])",
              "print(r['curvature']); print(r['eigenvalues']); print(r['table'])"]
        r = ["library(quadprog)   # solve.QP minimises -d'b + 0.5 b'Db subject to A'b >= b0",
             "Dmat <- matrix(c(2, 0.5, 0.5, 1), 2, 2)",
             "dvec <- c(3, 1)                       # note the sign: dvec = -c",
             "Amat <- cbind(c(1, 1), diag(2))       # first column the equality, then x >= 0",
             "bvec <- c(1, 0, 0)",
             "s <- solve.QP(Dmat, dvec, Amat, bvec, meq = 1)",
             "s$solution; s$value; s$Lagrangian",
             "# Dmat must be positive definite for solve.QP; for a semi-definite or indefinite Q",
             "# use ipop() in kernlab or an interior-point solver such as ECOSolveR."]
        stt = ["* No official quadratic-programming command; the practical routes are",
               "* Mata's optimize() on the quadratic form, or -nl- for a fitted version.",
               "mata:",
               "Q = (2, 0.5 \\ 0.5, 1); c = (-3 \\ -1)",
               "// unconstrained optimum solves Qx = -c",
               "x = lusolve(Q, -c); x",
               "end",
               "* The constrained case needs a solver; export to R or Python for it."]
    elif kind in ("separable", "fractional", "geometric"):
        py = ["from analytics import nlp",
              "print(nlp.separable(['10*sqrt(x)', '14*sqrt(x)'], limit=100,",
              "                    names=['wheat', 'cotton'])['table'])",
              "print(nlp.fractional(num_c=[3, 2], den_c=[1, 1], A=[[1, 1], [1, 0]], b=[4, 2],",
              "                     den_k=3)['note'])",
              "print(nlp.geometric([(40, [-1, -1, -1]), (20, [1, 1, 0]),",
              "                     (20, [1, 0, 1]), (10, [0, 1, 1])])['table'])"]
        r = ["# separable: build the piecewise-linear LP and hand it to lpSolve",
             "library(lpSolve)",
             "bp <- seq(0, 100, length.out = 51)",
             "obj <- c(10*sqrt(bp), 14*sqrt(bp))",
             "con <- rbind(c(bp, bp),                       # the shared resource",
             "             c(rep(1, 51), rep(0, 51)),       # the lambdas sum to one, crop 1",
             "             c(rep(0, 51), rep(1, 51)))       # and crop 2",
             "lp('max', obj, con, c('<=', '=', '='), c(100, 1, 1))$objval",
             "# fractional: the Charnes-Cooper substitution, then any LP solver",
             "# geometric: the log transform makes it convex, so optim/nloptr finds the global optimum",
             "f <- function(z) 40/exp(sum(z)) + 20*exp(z[1]+z[2]) + 20*exp(z[1]+z[3]) + 10*exp(z[2]+z[3])",
             "exp(optim(rep(0, 3), f, method = 'BFGS', control = list(reltol = 1e-14))$par)"]
        stt = ["* All three reduce to problems Stata can state but not solve natively.",
               "* Separable: build the piecewise-linear programme and use a user-written LP",
               "* command; Fractional: apply Charnes-Cooper by hand, then the same;",
               "* Geometric: take logs and use Mata's optimize(), which is the practical route.",
               "mata:",
               "void gp(todo, z, y, g, H) {",
               "    y = 40/exp(z[1]+z[2]+z[3]) + 20*exp(z[1]+z[2]) + 20*exp(z[1]+z[3]) + 10*exp(z[2]+z[3])",
               "}",
               "S = optimize_init(); optimize_init_evaluator(S, &gp())",
               "optimize_init_which(S, \"min\"); optimize_init_params(S, (0, 0, 0))",
               "exp(optimize(S))",
               "end"]
    elif kind == "goal":
        py = ["from analytics import goalprog as gp",
              "g = gp.goals(G=[[400, 900], [2, 5], [3, 8]], targets=[60000, 300, 500],",
              "             relations=['>=', '<=', '<='], priorities=[1, 2, 3],",
              "             names=['wheat', 'cotton'], A=[[1, 1]], rel=['<='], b=[100])",
              "print(gp.weighted(g)['table'])         # the weighted form",
              "print(gp.lexicographic(g)['stages'])   # priority by priority",
              "print(gp.chebyshev(g)['table'])        # min-max",
              "print(gp.fuzzy(g, tolerances=[15000, 150, 250])['table'])"]
        r = ["# a goal programme is an LP in the deviation variables: note BOTH d- and d+ on",
             "# every goal, even where only one is penalised — omitting the unpenalised one",
             "# silently turns '<= target' into '= target or above'.",
             "library(lpSolve)",
             "# variables: wheat, cotton, d1-, d1+, d2-, d2+, d3-, d3+",
             "obj <- c(0, 0, 1/60000, 0, 0, 1/300, 0, 1/500)",
             "con <- rbind(c(400, 900,  1, -1,  0,  0,  0,  0),",
             "             c(  2,   5,  0,  0,  1, -1,  0,  0),",
             "             c(  3,   8,  0,  0,  0,  0,  1, -1),",
             "             c(  1,   1,  0,  0,  0,  0,  0,  0))",
             "s <- lp('min', obj, con, c('=', '=', '=', '<='), c(60000, 300, 500, 100))",
             "s$objval; s$solution",
             "# the goalprog package implements the lexicographic form directly:",
             "# goalprog::llgp(coefficients, targets, achievements)"]
        stt = ["* Stata has no LP solver in official commands. The deviation-variable form is",
               "* written out and solved with a user-written command (-lpsolve- from SSC) or",
               "* exported. The structure is the part worth writing down:",
               "*   goal i:  a_i'x + d_i^- - d_i^+ = t_i ,  d >= 0",
               "*   minimise sum of w_i^- d_i^- + w_i^+ d_i^+ , normalised by t_i",
               "*   '>=' goals penalise d^- only; '<=' goals penalise d^+ only.",
               "* Lexicographic: solve level 1, freeze its objective as a constraint, solve level 2."]
    elif kind == "multiobjective":
        py = ["from analytics import goalprog as gp",
              "obj, A, b = [[400, 900], [2, 5]], [[1, 1], [3, 8]], [100, 600]",
              "pay = gp.payoff_table(obj, ['max', 'min'], A, b, labels=['profit', 'water'])",
              "print(pay['conflict'])                 # ideal and nadir bracket every grid",
              "ec = gp.epsilon_constraint(obj, ['max', 'min'], A, b,",
              "                           labels=['profit', 'water'], points=21)",
              "print(ec['frontier']); print(gp.trade_off(ec['frontier'], ec['labels'])['table'])",
              "ws = gp.weighted_sum(obj, ['max', 'min'], A, b, labels=['profit', 'water'])",
              "print(ws['table'])                     # fewer distinct plans, and why"]
        r = ["library(lpSolve)",
             "# epsilon-constraint: optimise one objective, constrain the other, move the bound",
             "front <- do.call(rbind, lapply(seq(0, 380, length.out = 21), function(eps) {",
             "  s <- lp('max', c(400, 900),",
             "          rbind(c(1, 1), c(3, 8), c(2, 5)), c('<=', '<=', '<='), c(100, 600, eps))",
             "  if (s$status == 0) c(eps = eps, profit = s$objval, s$solution) else NULL",
             "}))",
             "front",
             "# mco and rmoo carry evolutionary methods for the nonlinear and non-convex cases:",
             "# mco::nsga2(fn, idim, odim, lower.bounds, upper.bounds)"]
        stt = ["* The payoff table is a sequence of single-objective solves, which Stata can",
               "* organise even where it cannot solve them:",
               "*   for each objective k: optimise k alone, record every objective's value",
               "*   the diagonal is the ideal point, the worst in each column the nadir.",
               "* Then the epsilon-constraint grid is one LP per grid point, solved with",
               "* -lpsolve- from SSC or exported to R or Python."]
    elif kind in ("ahp", "weights", "dematel"):
        py = ["from analytics import mcdm as mc",
              "A = [[1, 3, 5], [1/3, 1, 2], [1/5, 1/2, 1]]",
              "r = mc.ahp(A, ['yield', 'water', 'cost'])",
              "print(r['table']); print(r['consistency ratio'], r['acceptable'])",
              "print(mc.ahp_group([A1, A2, A3], ['yield', 'water', 'cost'])['spread'])",
              "print(mc.fuzzy_ahp([[1, (2,3,4)], [(1/4,1/3,1/2), 1]])['table'])",
              "d = mc.decision(X, weights=w, benefit=[True, True, False])",
              "print(mc.entropy_weights(d)['table']); print(mc.critic_weights(d)['table'])",
              "print(mc.bwm_weights(crit, best=0, worst=3, best_to_others=aB, others_to_worst=aW))",
              "print(mc.dematel(influence, crit)['table'])"]
        r = ["# AHP: the eigenvector is one line of base R, and the CR is two more",
             "A <- matrix(c(1, 3, 5, 1/3, 1, 2, 1/5, 1/2, 1), 3, 3, byrow = TRUE)",
             "e <- eigen(A); w <- Re(e$vectors[, 1]); w <- w / sum(w); w",
             "lam <- Re(e$values[1]); n <- nrow(A)",
             "CI <- (lam - n) / (n - 1); RI <- c(0, 0, 0.58, 0.90, 1.12, 1.24, 1.32)[n]",
             "CI / RI                                   # the consistency ratio",
             "# packages: ahp, FuzzyAHP, Prize; and for the group case the geometric mean:",
             "G <- exp(Reduce(`+`, lapply(list(A1, A2, A3), log)) / 3)",
             "# entropy and CRITIC are short enough to write directly:",
             "P <- sweep(X, 2, colSums(X), '/')",
             "E <- -colSums(ifelse(P > 0, P * log(P), 0)) / log(nrow(X))",
             "w_entropy <- (1 - E) / sum(1 - E); w_entropy",
             "# DEMATEL: T = N %*% solve(I - N)",
             "N <- A / max(c(rowSums(A), colSums(A)))",
             "T <- N %*% solve(diag(nrow(N)) - N); D <- rowSums(T); R <- colSums(T)",
             "cbind(prominence = D + R, relation = D - R)"]
        stt = ["* AHP in Mata is the eigenvector of the comparison matrix:",
               "mata:",
               "A = (1, 3, 5 \\ 1/3, 1, 2 \\ 1/5, 1/2, 1)",
               "eigensystem(A, X = ., L = .)",
               "w = Re(X[., 1]); w = w :/ sum(w); w",
               "lam = Re(L[1, 1]); n = rows(A)",
               "CI = (lam - n) / (n - 1); RI = 0.58          // n = 3",
               "CI / RI",
               "end",
               "* No official AHP or DEMATEL command; the user-written -ahp- on SSC covers",
               "* the basic case. The arithmetic above is short enough to keep in a do-file."]
    else:          # ranking, sensitivity
        py = ["from analytics import mcdm as mc",
              "d = mc.decision(X, weights=[0.4, 0.3, 0.2, 0.1],",
              "                benefit=[True, True, True, False],",
              "                alternatives=['A', 'B', 'C', 'D'],",
              "                criteria=['yield', 'water', 'soil', 'cost'])",
              "print(mc.topsis(d)['table']); print(mc.vikor(d, v=0.5)['detail'])",
              "print(mc.promethee(d, preference='linear')['partial order'])",
              "print(mc.electre(d, c_threshold=0.7, d_threshold=0.3)['kernel'])",
              "all_ = mc.run_all(d)        # every method, side by side",
              "print(all_['ranks']); print(all_['tau']); print(all_['consensus'])",
              "print(mc.dominance_axiom(d)['table'])       # the one universal check",
              "print(mc.rank_sensitivity(d, 'TOPSIS', span=0.5)['flips'])",
              "print(mc.weight_schemes(d, 'TOPSIS')['ranks'])"]
        r = ["# several packages cover the family; MCDM and topsis are the usual starting points",
             "# install.packages(c('MCDM', 'topsis', 'PROMETHEE', 'OutrankingTools'))",
             "library(topsis)",
             "topsis(X, w = c(0.4, 0.3, 0.2, 0.1), i = c('+', '+', '+', '-'))",
             "# MCDM::TOPSISVector(X, w, cb);  MCDM::VIKOR(X, w, cb, v = 0.5)",
             "# MCDM::MMOORA(X, w, cb);  MCDM::WASPAS(X, w, cb, lambda = 0.5)",
             "# MCDM::MetaRanking(X, w, cb)   # runs several and aggregates — the right habit",
             "# TOPSIS by hand is six lines, which is worth doing once:",
             "R <- sweep(X, 2, sqrt(colSums(X^2)), '/'); V <- sweep(R, 2, w, '*')",
             "best <- ifelse(cb == 'max', apply(V, 2, max), apply(V, 2, min))",
             "worst <- ifelse(cb == 'max', apply(V, 2, min), apply(V, 2, max))",
             "dp <- sqrt(rowSums(sweep(V, 2, best)^2)); dm <- sqrt(rowSums(sweep(V, 2, worst)^2))",
             "dm / (dp + dm)"]
        stt = ["* No official MCDM commands; the arithmetic is short in Mata and the",
               "* user-written -topsis- and -mcdm- on SSC cover the common methods.",
               "mata:",
               "X = (7, 9, 9, 5 \\ 8, 7, 8, 7 \\ 9, 6, 8, 9 \\ 6, 7, 8, 6)",
               "w = (0.4, 0.3, 0.2, 0.1)",
               "R = X :/ J(rows(X), 1, sqrt(colsum(X:^2)))      // vector normalisation",
               "V = R :* J(rows(X), 1, w)",
               "best = (colmax(V[,1..3]), colmin(V[,4]))        // last criterion is a cost",
               "worst = (colmin(V[,1..3]), colmax(V[,4]))",
               "dp = sqrt(rowsum((V :- best):^2)); dm = sqrt(rowsum((V :- worst):^2))",
               "dm :/ (dp + dm)",
               "end",
               "* Whichever route is taken, run more than one method and report the agreement:",
               "* a ranking that holds under one method alone is a property of that method."]
    return {"Python": "\n".join(py), "R": "\n".join(r), "Stata": "\n".join(stt)}
