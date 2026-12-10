# ==========================================
# Aetheris Research - v2.0.3 methodology, references, interpretation and code
# ==========================================
"""Reporting for game theory, Markov chains, Markov decision processes, dynamic programming and
stochastic programming."""
from __future__ import annotations

import numpy as np

REFS = {
    # ---------------------------------------------------------------------------- game theory
    "neumann28": "von Neumann, J. (1928). Zur Theorie der Gesellschaftsspiele. Mathematische Annalen, "
                 "100(1), 295–320.",
    "neumann": "von Neumann, J. & Morgenstern, O. (1944). Theory of Games and Economic Behavior. "
               "Princeton University Press.",
    "nash50": "Nash, J. F. (1950). Equilibrium points in n-person games. Proceedings of the National "
              "Academy of Sciences, 36(1), 48–49.",
    "nash51": "Nash, J. F. (1951). Non-cooperative games. Annals of Mathematics, 54(2), 286–295.",
    "nash_barg": "Nash, J. F. (1950). The bargaining problem. Econometrica, 18(2), 155–162.",
    "dantzig_game": "Dantzig, G. B. (1951). A proof of the equivalence of the programming problem and "
                    "the game problem. In T. C. Koopmans (Ed.), Activity Analysis of Production and "
                    "Allocation (pp. 330–335). Wiley.",
    "gale": "Gale, D., Kuhn, H. W. & Tucker, A. W. (1951). Linear programming and the theory of games. "
            "In T. C. Koopmans (Ed.), Activity Analysis of Production and Allocation (pp. 317–329). "
            "Wiley.",
    "ville": "Ville, J. (1938). Sur la théorie générale des jeux où intervient l'habileté des joueurs. "
             "In É. Borel (Ed.), Traité du Calcul des Probabilités et de ses Applications (Vol. 4, "
             "pp. 105–113). Gauthier-Villars.",
    "luce": "Luce, R. D. & Raiffa, H. (1957). Games and Decisions: Introduction and Critical Survey. "
            "Wiley.",
    "owen": "Owen, G. (2013). Game Theory (4th ed.). Emerald Group Publishing.",
    "fudenberg": "Fudenberg, D. & Tirole, J. (1991). Game Theory. MIT Press.",
    "osborne": "Osborne, M. J. & Rubinstein, A. (1994). A Course in Game Theory. MIT Press.",
    "myerson": "Myerson, R. B. (1991). Game Theory: Analysis of Conflict. Harvard University Press.",
    "gibbons": "Gibbons, R. (1992). Game Theory for Applied Economists. Princeton University Press.",
    "selten": "Selten, R. (1965). Spieltheoretische Behandlung eines Oligopolmodells mit "
              "Nachfrageträgheit. Zeitschrift für die gesamte Staatswissenschaft, 121(2), 301–324.",
    "zermelo": "Zermelo, E. (1913). Über eine Anwendung der Mengenlehre auf die Theorie des "
               "Schachspiels. Proceedings of the Fifth International Congress of Mathematicians, 2, "
               "501–504.",
    "kuhn_ext": "Kuhn, H. W. (1953). Extensive games and the problem of information. In H. W. Kuhn & "
                "A. W. Tucker (Eds.), Contributions to the Theory of Games (Vol. 2, pp. 193–216). "
                "Princeton University Press.",
    "lemke": "Lemke, C. E. & Howson, J. T. (1964). Equilibrium points of bimatrix games. Journal of the "
             "Society for Industrial and Applied Mathematics, 12(2), 413–423.",
    "porter": "Porter, R., Nudelman, E. & Shoham, Y. (2008). Simple search methods for finding a Nash "
              "equilibrium. Games and Economic Behavior, 63(2), 642–662.",
    "mckelvey": "McKelvey, R. D. & McLennan, A. (1996). Computation of equilibria in finite games. In "
                "H. M. Amman, D. A. Kendrick & J. Rust (Eds.), Handbook of Computational Economics "
                "(Vol. 1, pp. 87–142). Elsevier.",
    "cournot": "Cournot, A. A. (1838). Recherches sur les Principes Mathématiques de la Théorie des "
               "Richesses. Hachette.",
    "bertrand": "Bertrand, J. (1883). Théorie mathématique de la richesse sociale. Journal des "
                "Savants, 67, 499–508.",
    "stackelberg": "von Stackelberg, H. (1934). Marktform und Gleichgewicht. Julius Springer.",
    "friedman": "Friedman, J. W. (1971). A non-cooperative equilibrium for supergames. Review of "
                "Economic Studies, 38(1), 1–12.",
    "tirole": "Tirole, J. (1988). The Theory of Industrial Organization. MIT Press.",
    "vives": "Vives, X. (1999). Oligopoly Pricing: Old Ideas and New Tools. MIT Press.",
    "singh": "Singh, N. & Vives, X. (1984). Price and quantity competition in a differentiated "
             "duopoly. RAND Journal of Economics, 15(4), 546–554.",
    "shapley": "Shapley, L. S. (1953). A value for n-person games. In H. W. Kuhn & A. W. Tucker "
               "(Eds.), Contributions to the Theory of Games (Vol. 2, pp. 307–317). Princeton "
               "University Press.",
    "gillies": "Gillies, D. B. (1959). Solutions to general non-zero-sum games. In A. W. Tucker & "
               "R. D. Luce (Eds.), Contributions to the Theory of Games (Vol. 4, pp. 47–85). "
               "Princeton University Press.",
    "shapley_core": "Shapley, L. S. (1971). Cores of convex games. International Journal of Game "
                    "Theory, 1(1), 11–26.",
    "young": "Young, H. P. (1985). Monotonic solutions of cooperative games. International Journal of "
             "Game Theory, 14(2), 65–72.",
    "peleg": "Peleg, B. & Sudhölter, P. (2007). Introduction to the Theory of Cooperative Games "
             "(2nd ed.). Springer.",
    "moulin": "Moulin, H. (1988). Axioms of Cooperative Decision Making. Cambridge University Press.",
    "kalai": "Kalai, E. & Smorodinsky, M. (1975). Other solutions to Nash's bargaining problem. "
             "Econometrica, 43(3), 513–518.",
    "rubinstein": "Rubinstein, A. (1982). Perfect equilibrium in a bargaining model. Econometrica, "
                  "50(1), 97–109.",
    "axelrod": "Axelrod, R. (1984). The Evolution of Cooperation. Basic Books.",
    "maynard": "Maynard Smith, J. & Price, G. R. (1973). The logic of animal conflict. Nature, "
               "246(5427), 15–18.",
    "maynard_book": "Maynard Smith, J. (1982). Evolution and the Theory of Games. Cambridge "
                    "University Press.",
    "taylor": "Taylor, P. D. & Jonker, L. B. (1978). Evolutionary stable strategies and game dynamics. "
              "Mathematical Biosciences, 40(1–2), 145–156.",
    "weibull": "Weibull, J. W. (1995). Evolutionary Game Theory. MIT Press.",
    "hofbauer": "Hofbauer, J. & Sigmund, K. (1998). Evolutionary Games and Population Dynamics. "
                "Cambridge University Press.",
    # ------------------------------------------------------------------- Markov chains and MDPs
    "markov": "Markov, A. A. (1906). Rasprostranenie zakona bol'shih chisel na velichiny, zavisyashchie "
              "drug ot druga. Izvestiya Fiziko-matematicheskogo obschestva pri Kazanskom universitete, "
              "15, 135–156.",
    "kemeny": "Kemeny, J. G. & Snell, J. L. (1976). Finite Markov Chains. Springer.",
    "feller": "Feller, W. (1968). An Introduction to Probability Theory and Its Applications (Vol. 1, "
              "3rd ed.). Wiley.",
    "ross_stoch": "Ross, S. M. (2014). Introduction to Probability Models (11th ed.). Academic Press.",
    "norris": "Norris, J. R. (1997). Markov Chains. Cambridge University Press.",
    "levin": "Levin, D. A. & Peres, Y. (2017). Markov Chains and Mixing Times (2nd ed.). American "
             "Mathematical Society.",
    "perron": "Perron, O. (1907). Zur Theorie der Matrices. Mathematische Annalen, 64(2), 248–263.",
    "frobenius": "Frobenius, G. (1912). Über Matrizen aus nicht negativen Elementen. "
                 "Sitzungsberichte der Königlich Preussischen Akademie der Wissenschaften, 456–477.",
    "tarjan": "Tarjan, R. (1972). Depth-first search and linear graph algorithms. SIAM Journal on "
              "Computing, 1(2), 146–160.",
    "bellman": "Bellman, R. (1957). Dynamic Programming. Princeton University Press.",
    "bellman54": "Bellman, R. (1954). The theory of dynamic programming. Bulletin of the American "
                 "Mathematical Society, 60(6), 503–515.",
    "howard": "Howard, R. A. (1960). Dynamic Programming and Markov Processes. MIT Press.",
    "puterman": "Puterman, M. L. (1994). Markov Decision Processes: Discrete Stochastic Dynamic "
                "Programming. Wiley.",
    "bertsekas": "Bertsekas, D. P. (2017). Dynamic Programming and Optimal Control (4th ed., Vol. 1). "
                 "Athena Scientific.",
    "sutton": "Sutton, R. S. & Barto, A. G. (2018). Reinforcement Learning: An Introduction (2nd ed.). "
              "MIT Press.",
    "manne": "Manne, A. S. (1960). Linear programming and sequential decisions. Management Science, "
             "6(3), 259–267.",
    "dantzig_dp": "d'Epenoux, F. (1963). A probabilistic production and inventory problem. Management "
                  "Science, 10(1), 98–108.",
    "blackwell": "Blackwell, D. (1965). Discounted dynamic programming. Annals of Mathematical "
                 "Statistics, 36(1), 226–235.",
    "denardo": "Denardo, E. V. (1982). Dynamic Programming: Models and Applications. Prentice-Hall.",
    "dreyfus": "Dreyfus, S. E. & Law, A. M. (1977). The Art and Theory of Dynamic Programming. "
               "Academic Press.",
    "wagner": "Wagner, H. M. (1975). Principles of Operations Research (2nd ed.). Prentice-Hall.",
    "martello": "Martello, S. & Toth, P. (1990). Knapsack Problems: Algorithms and Computer "
                "Implementations. Wiley.",
    "kellerer": "Kellerer, H., Pferschy, U. & Pisinger, D. (2004). Knapsack Problems. Springer.",
    "terborgh": "Terborgh, G. (1949). Dynamic Equipment Policy. McGraw-Hill.",
    "wagner_whitin": "Wagner, H. M. & Whitin, T. M. (1958). Dynamic version of the economic lot size "
                     "model. Management Science, 5(1), 89–96.",
    # ------------------------------------------------------------------- stochastic programming
    "dantzig_sp": "Dantzig, G. B. (1955). Linear programming under uncertainty. Management Science, "
                  "1(3–4), 197–206.",
    "beale": "Beale, E. M. L. (1955). On minimizing a convex function subject to linear inequalities. "
             "Journal of the Royal Statistical Society B, 17(2), 173–184.",
    "birge": "Birge, J. R. & Louveaux, F. (2011). Introduction to Stochastic Programming (2nd ed.). "
             "Springer.",
    "kall": "Kall, P. & Wallace, S. W. (1994). Stochastic Programming. Wiley.",
    "shapiro_sp": "Shapiro, A., Dentcheva, D. & Ruszczyński, A. (2021). Lectures on Stochastic "
                  "Programming: Modeling and Theory (3rd ed.). SIAM.",
    "madansky": "Madansky, A. (1960). Inequalities for stochastic linear programming problems. "
                "Management Science, 6(2), 197–204.",
    "birge_vss": "Birge, J. R. (1982). The value of the stochastic solution in stochastic linear "
                 "programs with fixed recourse. Mathematical Programming, 24(1), 314–325.",
    "charnes_cc2": "Charnes, A. & Cooper, W. W. (1959). Chance-constrained programming. Management "
                   "Science, 6(1), 73–79.",
    "rockafellar_cvar": "Rockafellar, R. T. & Uryasev, S. (2000). Optimization of conditional "
                        "value-at-risk. Journal of Risk, 2(3), 21–41.",
    "hazell": "Hazell, P. B. R. & Norton, R. D. (1986). Mathematical Programming for Economic Analysis "
              "in Agriculture. Macmillan.",
    "hardaker": "Hardaker, J. B., Lien, G., Anderson, J. R. & Huirne, R. B. M. (2015). Coping with "
                "Risk in Agriculture (3rd ed.). CABI.",
    "taha": "Taha, H. A. (2017). Operations Research: An Introduction (10th ed.). Pearson.",
    "hillier": "Hillier, F. S. & Lieberman, G. J. (2021). Introduction to Operations Research "
               "(11th ed.). McGraw-Hill.",
    "winston": "Winston, W. L. (2004). Operations Research: Applications and Algorithms (4th ed.). "
               "Brooks/Cole.",
}


def methodology(topic: str, lang: str = "en", **kw) -> tuple[str, list]:
    """The first parameter is named `topic`, not `kind`, so a reporter below may take a `kind` of
    its own (a dynamic-programming variant, a location model) without colliding with it. That
    collision is silent in the worst way: Streamlit's guard turns the TypeError into a warning and
    the page renders empty.
    """
    return {"matrix": _matrix, "mixed": _mixed, "nash": _nash, "sequential": _seq,
            "oligopoly": _olig, "cooperative": _coop, "bargaining": _barg, "repeated": _rep,
            "evolutionary": _evo, "markov": _markov, "absorbing": _absorb, "mdp": _mdp,
            "dp": _dp, "replacement": _repl, "stochastic": _stoch}[topic](lang, **kw)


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


def _join(items, ar=False) -> str:
    items = [str(i) for i in items if str(i).strip()]
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    return ("، ".join(items[:-1]) + " و" + items[-1]) if ar else \
        (", ".join(items[:-1]) + " and " + items[-1])


# ------------------------------------------------------------------------------------ zero sum
def _matrix(lang, lower=0.0, upper=0.0, saddle=False, value=0.0, row=None, col=None,
            removed_rows=0, removed_cols=0, **kw):
    en = (f"The lower value of the game (the row player's maximin) is {_n(lower)} and the upper value "
          f"(the column player's minimax) is {_n(upper)}. "
          + (f"They coincide, so the game has a saddle point in pure strategies with value {_n(value)}: "
             f"the row player plays {row} and the column player plays {col}, and neither can gain by "
             "moving alone. A saddle point is simultaneously the smallest entry in its row and the "
             "largest in its column, which is why the plan can be announced in advance without being "
             "exploited — the defining property of a solution under pure conflict."
             if saddle else
             f"They differ, so no saddle point exists in pure strategies and the value lies between "
             f"{_n(lower)} and {_n(upper)}. The gap is precisely what mixing has to close: a pure plan "
             "announced in advance would be exploited, so the solution must be a probability "
             "distribution over the rows, and its value is guaranteed by the minimax theorem to be a "
             "single number rather than an interval.")
          + " "
          + (f"Dominance removed {removed_rows} row(s) and {removed_cols} column(s) before solving. "
             "Only strict dominance is used: a weakly dominated strategy can belong to a legitimate "
             "optimal mixture, and removing it would discard part of the solution set, so the "
             "reduction is deliberately conservative. "
             if (removed_rows or removed_cols) else
             "No strategy is strictly dominated, so the game cannot be reduced before solving. ")
          + "The payoff matrix is read throughout as the row player's gain and the column player's "
            "loss; the zero-sum assumption is what makes one matrix sufficient, and it is an "
            "assumption about the situation, not a convenience. Where both parties can gain together "
            "the two-matrix formulation is the correct one.")
    ar = (f"القيمة الدنيا للعبة (أقصى الأدنى للاعب الصفوف) {_n(lower)} والقيمة العليا (أدنى الأقصى "
          f"للاعب الأعمدة) {_n(upper)}. "
          + (f"وهما متساويتان، فللعبة نقطة سرج في الاستراتيجيات البحتة بقيمة {_n(value)}: يلعب لاعب "
             f"الصفوف {row} ويلعب لاعب الأعمدة {col}، ولا يستطيع أيٌّ منهما تحسين حاله بالانتقال "
             "منفرداً. ونقطة السرج هي في الوقت نفسه أصغر عنصر في صفها وأكبر عنصر في عمودها، ولهذا "
             "يمكن إعلان الخطة مسبقاً دون أن تُستغل — وهي الخاصية المميزة للحل في حالة الصراع "
             "المحض."
             if saddle else
             f"وهما مختلفتان، فلا توجد نقطة سرج في الاستراتيجيات البحتة وتقع قيمة اللعبة بين "
             f"{_n(lower)} و{_n(upper)}. والفجوة هي بالضبط ما يلزم الخلط بإغلاقه: فالخطة البحتة "
             "المُعلنة مسبقاً تُستغل، فيجب أن يكون الحل توزيعاً احتمالياً على الصفوف، وتضمن مبرهنة "
             "أدنى الأقصى أن قيمته رقم واحد لا مجال.")
          + " "
          + (f"وقد حذفت السيادة {removed_rows} صفاً و{removed_cols} عموداً قبل الحل. والمستخدَم هو "
             "السيادة القاطعة وحدها: فالاستراتيجية المسيطَر عليها ضعيفاً قد تنتمي إلى خلطة مثلى "
             "مشروعة، وحذفها يُسقط جزءاً من مجموعة الحلول، فالاختزال متحفظ بتصميمه. "
             if (removed_rows or removed_cols) else
             "ولا توجد استراتيجية مسيطَر عليها قطعاً، فلا يمكن اختزال اللعبة قبل الحل. ")
          + "وتُقرأ مصفوفة المردود في كل ما سبق كعائدٍ للاعب الصفوف وخسارةٍ للاعب الأعمدة؛ وافتراض "
            "المجموع الصفري هو ما يجعل مصفوفة واحدة كافية، وهو افتراض عن الموقف لا تسهيلٌ حسابي. "
            "وحيث يمكن للطرفين أن يكسبا معاً تكون صياغة المصفوفتين هي الصحيحة.")
    return (ar if lang == "ar" else en), [REFS["neumann28"], REFS["neumann"], REFS["luce"]]


def _mixed(lang, value=0.0, row=None, col=None, support=0, method="linear programming",
           probability=None, binding=None, agrees=True, gap=0.0, **kw):
    en = (f"The game was solved by {method} and its value is {_n(value)}. "
          "The two-person zero-sum game and the linear programme are the same object: the row player's "
          "problem is to maximise the guaranteed payoff, the column player's is to minimise the "
          "guaranteed loss, and these form a dual pair whose optimal objectives are equal — which is "
          "the minimax theorem obtained as a corollary of duality rather than proved separately. "
          + (f"The optimal mixture uses {support} of the available strategies. Strategies outside the "
             "support receive probability zero, and the equalising property explains why: against the "
             "opponent's optimal mixture every strategy in the support yields exactly the value, so "
             "the player is indifferent among them, while every strategy outside it yields less. "
             if support else "")
          + (f"In the graphical solution the row player's optimal probability is {_n(probability)} and "
             f"the binding columns are {_join(binding)}; the value is the highest point of the lower "
             "envelope of the opponent's payoff lines. The envelope is evaluated exactly at every line "
             "intersection and endpoint rather than on a grid, so the reported optimum is the true "
             "vertex and not the best of a finite set of samples. "
             if probability is not None else "")
          + ("Both routes to the value agree, which is the check that matters: the graphical "
             "construction and the linear programme are independent derivations, so their agreement "
             f"to {_n(gap)} rules out an arithmetic error in either. "
             if agrees else
             f"The two routes differ by {_n(gap)}, which should not happen and is reported rather than "
             "hidden; the linear programme is the reliable one and the discrepancy needs explaining. ")
          + "A mixed strategy is a plan for repeated or unpredictable play, and its guarantee is about "
            "the long-run average, not about any single play. Reporting it as advice for one decision "
            "would misstate what the solution offers.")
    ar = (f"حُلّت اللعبة بـ{method} وقيمتها {_n(value)}. "
          "ولعبة الشخصين ذات المجموع الصفري والبرمجة الخطية شيء واحد: فمسألة لاعب الصفوف تعظيم "
          "المردود المضمون، ومسألة لاعب الأعمدة تدنية الخسارة المضمونة، وهما زوج ثنوي تتساوى دوالّه "
          "الهدفية المثلى — وهي مبرهنة أدنى الأقصى تُستخلص نتيجةً للثنوية لا تُبرهن على انفراد. "
          + (f"وتستخدم الخلطة المثلى {support} من الاستراتيجيات المتاحة. والاستراتيجيات خارج الحامل "
             "تأخذ احتمالاً صفرياً، وخاصية التسوية تفسر السبب: فأمام خلطة الخصم المثلى تعطي كل "
             "استراتيجية في الحامل قيمة اللعبة بالضبط، فيكون اللاعب غير مبالٍ بينها، بينما تعطي كل "
             "استراتيجية خارجه أقلّ. " if support else "")
          + (f"وفي الحل البياني يكون الاحتمال الأمثل للاعب الصفوف {_n(probability)} والأعمدة الملزمة "
             f"{_join(binding, ar=True)}؛ والقيمة هي أعلى نقطة في الغلاف الأدنى لخطوط مردود الخصم. "
             "ويُحسب الغلاف بالضبط عند كل تقاطع ونقطة طرفية لا على شبكة، فالحل المُعلن هو الرأس "
             "الحقيقي لا أفضل عيّنة في مجموعة منتهية. " if probability is not None else "")
          + ("والطريقان إلى القيمة متفقان، وهو الفحص المهم: فالإنشاء البياني والبرمجة الخطية "
             f"استنباطان مستقلان، واتفاقهما حتى {_n(gap)} ينفي خطأً حسابياً في أيٍّ منهما. "
             if agrees else
             f"ويختلف الطريقان بمقدار {_n(gap)}، وهذا ما لا ينبغي حدوثه ويُعلن لا يُخفى؛ والبرمجة "
             "الخطية هي الموثوقة والفرق يحتاج تفسيراً. ")
          + "والاستراتيجية المخلوطة خطة للعب المتكرر أو غير المتوقَّع، وضمانها عن المتوسط في المدى "
            "الطويل لا عن أي لعبة منفردة. وعرضها كمشورةٍ لقرار واحد يُحرّف ما يقدمه الحل.")
    return (ar if lang == "ar" else en), [REFS["dantzig_game"], REFS["gale"], REFS["ville"],
                                          REFS["neumann"]]


def _nash(lang, pure=0, mixed=False, p=None, q=None, kind="", pareto=None, dominant=None,
          enumerated=0, found=0, **kw):
    en = ((f"The game has {pure} pure Nash equilibri{'um' if pure == 1 else 'a'}. "
           if pure else "The game has no pure Nash equilibrium. ")
          + "An equilibrium is a profile from which no player gains by changing strategy alone; it is a "
            "statement about stability, not about efficiency or fairness, and the three can diverge "
            "sharply. "
          + (f"The structure is that of {kind}. " if kind else "")
          + (f"A dominant strategy exists for {_join(dominant)}, which strengthens the prediction "
             "considerably: a dominant strategy is optimal whatever the opponent does, so it needs no "
             "belief about the opponent's reasoning. " if dominant else "")
          + (f"The equilibrium is Pareto {'efficient' if pareto else 'inefficient'}. "
             + ("" if pareto else
                "That is the prisoner's-dilemma pattern: an outcome exists that both players prefer, "
                "yet neither can reach it unilaterally, and the equilibrium concept predicts the worse "
                "outcome correctly. The inefficiency is a property of the incentives, not a mistake by "
                "the players. ") if pareto is not None else "")
          + (f"The mixed equilibrium has the row player playing the first strategy with probability "
             f"{_n(p)} and the column player with probability {_n(q)}. Each probability is set by the "
             "requirement that the *opponent* be indifferent, which is the counter-intuitive part worth "
             "stating plainly: a player's own mixture is determined by the opponent's payoffs, not by "
             "their own. " if mixed else "")
          + (f"Support enumeration examined {enumerated} support pairs and found {found} "
             f"equilibri{'um' if found == 1 else 'a'}. Nash's theorem guarantees at least one exists in "
             "mixed strategies for any finite game, so finding none would indicate a computational "
             "failure rather than a game without equilibrium. " if enumerated else "")
          + "Nash's existence theorem is an existence result only: it says nothing about uniqueness, and "
            "where several equilibria exist the theory does not by itself say which will be played. That "
            "is a limitation of the concept and not of this computation.")
    ar = ((f"للعبة {pure} توازن ناش بحت. " if pure else "ليس للعبة توازن ناش بحت. ")
          + "والتوازن وضعٌ لا يكسب فيه أي لاعب بتغيير استراتيجيته منفرداً؛ وهو قول عن الاستقرار لا عن "
            "الكفاءة أو العدل، والثلاثة قد تتباعد بشدة. "
          + (f"والبنية هي بنية {kind}. " if kind else "")
          + (f"وتوجد استراتيجية مسيطرة لـ{_join(dominant, ar=True)}، وهذا يقوّي التنبؤ كثيراً: "
             "فالاستراتيجية المسيطرة مثلى أيّاً كان ما يفعله الخصم، فلا تحتاج أي ظنٍّ عن تفكيره. "
             if dominant else "")
          + (f"والتوازن {'كفؤٌ' if pareto else 'غير كفؤٍ'} بمعنى باريتو. "
             + ("" if pareto else
                "وهذا نمط مأزق السجينَين: توجد نتيجة يفضّلها الطرفان، ومع ذلك لا يستطيع أيٌّ منهما "
                "الوصول إليها منفرداً، ويتنبأ مفهوم التوازن بالنتيجة الأسوأ تنبؤاً صحيحاً. وعدم "
                "الكفاءة خاصية في الحوافز لا خطأٌ من اللاعبين. ") if pareto is not None else "")
          + (f"وفي التوازن المخلوط يلعب لاعب الصفوف الاستراتيجية الأولى باحتمال {_n(p)} ولاعب "
             f"الأعمدة باحتمال {_n(q)}. ويحدَّد كل احتمال بشرط أن يكون *الخصم* غير مبالٍ، وهذا هو "
             "الجزء المخالف للبديهة الذي يجدر قوله صراحةً: فخلطة اللاعب تحدّدها مردودات خصمه لا "
             "مردوداته. " if mixed else "")
          + (f"وفحص تعداد الحوامل {enumerated} زوجَ حوامل فوجد {found} توازناً. وتضمن مبرهنة ناش وجود "
             "توازن واحد على الأقل في الاستراتيجيات المخلوطة لأي لعبة منتهية، فعدم إيجاد أيٍّ منها "
             "يدلّ على فشل حسابي لا على لعبة بلا توازن. " if enumerated else "")
          + "ومبرهنة ناش للوجود نتيجة وجود فحسب: فهي لا تقول شيئاً عن الوحدانية، وحيث توجد توازنات "
            "عدة لا تقول النظرية وحدها أيُّها سيُلعب. وذلك قصورٌ في المفهوم لا في هذا الحساب.")
    return (ar if lang == "ar" else en), [REFS["nash50"], REFS["nash51"], REFS["porter"],
                                          REFS["gibbons"]]


def _seq(lang, value=None, path=None, players=None, nodes=0, credible=None, **kw):
    v = ", ".join(f"{p} {_n(x)}" for p, x in zip(players or [], value or [])) if value is not None else ""
    en = (f"The game tree was solved by backward induction over {nodes} nodes. "
          + (f"The equilibrium path is {_join(path)} and the payoffs are {v}. " if path else "")
          + "Backward induction works from the last decision forward: at each node the player to move "
            "chooses the branch with the highest payoff for themselves, and that value replaces the "
            "node. The procedure is mechanical, and its result is a subgame perfect equilibrium — "
            "which is a stronger requirement than Nash equilibrium, because it rules out plans that "
            "are optimal overall but prescribe an irrational move at a node that the plan itself "
            "never reaches. "
          + ("Those unreached nodes are the whole point of the refinement. A threat to do something "
             "damaging to oneself can support a Nash equilibrium, since the threat is never tested, "
             "but it cannot survive backward induction: the node is evaluated whether or not play "
             "arrives there, so only credible threats remain. "
             if credible is None else
             f"{'The threat is credible' if credible else 'The threat is not credible'}, which is why "
             "the refinement changes the prediction here. ")
          + "The method requires perfect information and a finite tree. With simultaneous moves, "
            "imperfect information or infinite horizons the tree must be solved differently, and "
            "presenting a backward-induction answer in those cases would be wrong rather than "
            "approximate.")
    ar = (f"حُلّت شجرة اللعبة بالاستدلال الخلفي على {nodes} عقدة. "
          + (f"ومسار التوازن {_join(path, ar=True)} والمردودات {v}. " if path else "")
          + "ويعمل الاستدلال الخلفي من القرار الأخير إلى الأمام: فعند كل عقدة يختار اللاعب صاحب "
            "الدور الفرع الأعلى مردوداً له، وتحلّ تلك القيمة محلّ العقدة. والإجراء آليّ، ونتيجته "
            "توازنٌ تامّ في الألعاب الجزئية — وهو شرط أقوى من توازن ناش، لأنه يستبعد الخطط المثلى "
            "إجمالاً التي تُوصي بحركة غير عقلانية عند عقدة لا تصلها الخطة نفسها أبداً. "
          + ("وتلك العقد غير المَزارة هي مقصد التنقيح كله. فالتهديد بما يضرّ صاحبه يستطيع إسناد توازن "
             "ناش، لأن التهديد لا يُختبر، لكنه لا ينجو من الاستدلال الخلفي: فالعقدة تُقيَّم سواء وصل "
             "اللعب إليها أم لا، فلا تبقى إلا التهديدات ذات المصداقية. "
             if credible is None else
             f"و{'التهديد ذو مصداقية' if credible else 'التهديد بلا مصداقية'}، ولهذا يغيّر التنقيح "
             "التنبؤ هنا. ")
          + "وتستلزم الطريقة معلوماتٍ تامة وشجرةً منتهية. وعند الحركات المتزامنة أو المعلومات "
            "الناقصة أو الآفاق اللانهائية يلزم حلّ الشجرة بطريقة أخرى، وتقديم جواب الاستدلال الخلفي "
            "في تلك الحالات خطأٌ لا تقريب.")
    return (ar if lang == "ar" else en), [REFS["zermelo"], REFS["kuhn_ext"], REFS["selten"],
                                          REFS["fudenberg"]]


_AR_OLIG = {"cournot": "كورنو", "bertrand": "برتران", "stackelberg": "شتاكلبرج",
            "collusion": "التواطؤ"}


def _olig(lang, model="Cournot", n=2, price=0.0, quantity=0.0, profit=None, competitive=None,
          monopoly=None, critical=None, discount=None, leader=None, substitutability=None, **kw):
    pr = ", ".join(_n(p) for p in (profit if profit is not None else []))
    m_ar = _AR_OLIG.get(str(model).strip().lower(), model)
    qt = "" if not np.isfinite(float(quantity if quantity is not None else np.nan)) else \
        f" وكميةً كلية {_n(quantity)}"
    qt_en = "" if not np.isfinite(float(quantity if quantity is not None else np.nan)) else \
        f", a total quantity of {_n(quantity)}"
    m_en = str(model)[:1].upper() + str(model)[1:]
    en = (f"The {m_en} equilibrium with {n} firms gives a price of {_n(price)}{qt_en}"
          + (f" and profits of {pr}. " if pr else ". "))
    ar = (f"يعطي توازن {m_ar} بـ{n} منشأة سعراً {_n(price)}{qt}"
          + (f" وأرباحاً {pr}. " if pr else ". "))
    if model.lower().startswith("cournot"):
        en += ("Firms choose quantities simultaneously and each treats the others' output as fixed. The "
               "equilibrium is the intersection of the reaction functions, and it lies strictly between "
               "monopoly and perfect competition: more firms push the price down and the industry "
               "toward the competitive outcome, which the model delivers as a limit rather than an "
               "assumption. "
               + (f"The competitive price would be {_n(competitive)} and the monopoly price "
                  f"{_n(monopoly)}, which brackets the result and is reported as a check on the "
                  "formulation: an equilibrium outside those bounds would mean the reaction functions "
                  "were mis-derived. " if competitive is not None else ""))
        ar += ("وتختار المنشآت الكميات متزامنةً وتعدّ كلٌّ منها إنتاج الأخريات ثابتاً. والتوازن هو "
               "تقاطع دوال الاستجابة، ويقع قطعاً بين الاحتكار والمنافسة الكاملة: فزيادة عدد المنشآت "
               "تدفع السعر إلى أسفل والصناعة نحو النتيجة التنافسية، وهو ما يقدّمه النموذج حدّاً لا "
               "افتراضاً. "
               + (f"والسعر التنافسي {_n(competitive)} وسعر الاحتكار {_n(monopoly)}، وهذا يحصر النتيجة "
                  "ويُعلن فحصاً للصياغة: فتوازنٌ خارج هذين الحدّين يعني خطأً في استنباط دوال "
                  "الاستجابة. " if competitive is not None else ""))
    elif model.lower().startswith("bertrand"):
        if substitutability in (None, 0):
            en += ("Firms choose prices and the products are identical, so the whole market goes to the "
                   "cheaper firm. Undercutting continues until price equals marginal cost and profits "
                   "vanish — the Bertrand paradox: two firms suffice for the competitive outcome. The "
                   "paradox is informative precisely because it is unrealistic; what rescues the model "
                   "in practice is capacity limits, product differentiation or repeated interaction, and "
                   "naming the missing ingredient is more useful than the result itself. ")
            ar += ("وتختار المنشآت الأسعار والمنتجات متطابقة، فيذهب السوق كله إلى الأرخص. ويستمر "
                   "الخفض حتى يساوي السعر الكلفة الحدية ويتلاشى الربح — وهي مفارقة برتران: منشأتان "
                   "تكفيان للنتيجة التنافسية. والمفارقة مفيدة لأنها غير واقعية بالضبط؛ وما ينجي "
                   "النموذج عملياً هو حدود الطاقة أو تمييز المنتج أو التفاعل المتكرر، وتسمية المكوّن "
                   "الغائب أنفع من النتيجة نفسها. ")
        else:
            en += (f"Products are differentiated with a substitutability of {_n(substitutability)}, so "
                   "each firm keeps a demand of its own and price competition no longer drives profit to "
                   "zero. Price rises as substitutability falls, and that monotone relationship is the "
                   "sanity check on the demand system: a model in which closer substitutes raised the "
                   "price would be mis-specified. ")
            ar += (f"والمنتجات مميَّزة بإحلاليةٍ {_n(substitutability)}، فتحتفظ كل منشأة بطلبٍ خاص ولا "
                   "تدفع منافسة الأسعار الربح إلى الصفر. ويرتفع السعر بانخفاض الإحلالية، وتلك "
                   "العلاقة الرتيبة هي فحص السلامة لنظام الطلب: فنموذجٌ ترفع فيه البدائل الأقرب "
                   "السعرَ نموذجٌ خاطئ الصياغة. ")
    elif model.lower().startswith("stackelberg"):
        en += ("The leader moves first and the follower observes before choosing, so the leader "
               "maximises against the follower's reaction function rather than against a fixed "
               "quantity. "
               + (f"The leader produces {_n(leader)}, more than under Cournot, and earns more while the "
                  "follower earns less. " if leader is not None else "")
               + "The first-mover advantage comes entirely from commitment: the leader's quantity must "
                 "be irreversible and observed, and without that the model collapses back to Cournot. "
                 "Whether commitment is real is therefore an empirical question about the industry, not "
                 "a modelling choice. ")
        ar += ("ويتحرك القائد أولاً ويرصد التابع قبل أن يختار، فيعظّم القائد أمام دالة استجابة التابع "
               "لا أمام كمية ثابتة. "
               + (f"وينتج القائد {_n(leader)}، أكثر من كورنو، ويكسب أكثر بينما يكسب التابع أقلّ. "
                  if leader is not None else "")
               + "وميزة المتحرك الأول تأتي كلها من الالتزام: فكمية القائد يجب أن تكون غير قابلة "
                 "للرجوع ومرصودة، وبدون ذلك يرتدّ النموذج إلى كورنو. فواقعية الالتزام سؤال تجريبي "
                 "عن الصناعة لا خيار نَمذجة. ")
    elif model.lower().startswith("collusion"):
        en += (f"The cartel is sustainable by a grim-trigger strategy only if the discount factor is at "
               f"least {_n(critical)}"
               + (f"; the assumed factor is {_n(discount)}, so collusion "
                  f"{'can' if discount is not None and critical is not None and discount >= critical else 'cannot'} "
                  "be sustained. " if discount is not None else ". ")
               + "The logic is a comparison of two streams: the one-off gain from cheating against the "
                 "permanent loss of the cartel profit. A patient firm values the future enough to "
                 "forgo the deviation, and the critical factor is exactly where the two streams "
                 "balance. The threshold is a property of the payoffs alone, which is why it can be "
                 "computed in closed form and used to say when tacit collusion is plausible. ")
        ar += (f"والكارتل مستدام باستراتيجية الزجر الصارم فقط إذا كان معامل الخصم {_n(critical)} على "
               "الأقل"
               + (f"؛ والمعامل المفترض {_n(discount)}، فالتواطؤ "
                  f"{'يمكن' if discount is not None and critical is not None and discount >= critical else 'لا يمكن'} "
                  "استدامته. " if discount is not None else ". ")
               + "والمنطق مقارنة تيارَين: الكسب العارض من الغشّ أمام الفقد الدائم لربح الكارتل. "
                 "فالمنشأة الصابرة تقدّر المستقبل بما يكفي للتخلي عن الانحراف، والمعامل الحَدّي هو "
                 "بالضبط حيث يتوازن التيّاران. والعتبة خاصية في المردودات وحدها، ولهذا تُحسب بصيغة "
                 "مغلقة وتُستخدم للقول متى يكون التواطؤ الضمني معقولاً. ")
    tail_en = ("All of these models assume a known linear demand curve and constant marginal costs. "
               "They are built to isolate the strategic mechanism, and they identify which force "
               "dominates rather than forecast a market price.")
    tail_ar = ("وتفترض هذه النماذج كلها منحنى طلبٍ خطياً معلوماً وكلفاً حدية ثابتة. وهي مبنية لعزل "
               "الآلية الاستراتيجية، وتحدّد أيّ قوة تهيمن لا أن تتنبأ بسعر سوقي.")
    refs = [REFS["cournot"], REFS["bertrand"], REFS["stackelberg"], REFS["tirole"]]
    if model.lower().startswith("collusion"):
        refs = [REFS["friedman"], REFS["axelrod"], REFS["tirole"], REFS["vives"]]
    elif model.lower().startswith("bertrand") and substitutability not in (None, 0):
        refs = [REFS["bertrand"], REFS["singh"], REFS["vives"], REFS["tirole"]]
    return ((ar + tail_ar) if lang == "ar" else (en + tail_en)), refs


def _coop(lang, players=None, values=None, total=0.0, efficiency=0.0, symmetry=True, dummy=True,
          additivity=0.0, core_empty=False, surplus=0.0, in_core=True, **kw):
    v = ", ".join(f"{p} {_n(x)}" for p, x in zip(players or [], values or []))
    en = (f"The Shapley value divides the total of {_n(total)} as {v}. "
          "Each player's share is the average of their marginal contribution over every order in which "
          "the coalition could form, and the averaging is what makes the division defensible: a single "
          "ordering would reward whoever happened to join last. "
          + f"The axioms were verified rather than assumed: efficiency holds to {_n(efficiency)}, "
          + ("symmetry holds" if symmetry else "symmetry FAILS") + ", "
          + ("the dummy property holds" if dummy else "the dummy property FAILS")
          + f" and additivity holds to {_n(additivity)}. These four properties characterise the Shapley "
            "value uniquely, which is the strongest claim available for any allocation rule: it is not "
            "one reasonable method among many but the only one satisfying all four. "
          + (f"The core is empty: the best achievable division still leaves a coalition with an excess "
             f"of {_n(surplus)}, so no division can satisfy every coalition at once and some group "
             "always has an incentive to break away. An empty core is a finding about the situation, "
             "not a failure of the method, and it usually means the game is not convex. "
             if core_empty else
             f"The core is non-empty with a least-core surplus of {_n(surplus)}, and the Shapley value "
             + ("lies inside it, so the axiomatically fair division is also stable against every "
                "coalition — the two criteria agree here, which they need not. "
                if in_core else
                "lies OUTSIDE it, so the axiomatically fair division is not stable: some coalition can "
                "do better on its own. Fairness and stability are different requirements and this game "
                "separates them, which is worth reporting plainly rather than choosing one silently. "))
          + "Both solutions take the characteristic function as given. In an application the real "
            "difficulty is measuring what each coalition could achieve on its own, and no amount of "
            "axiomatic rigour repairs an inaccurate characteristic function.")
    ar = (f"تقسم قيمة شابلي المجموع {_n(total)} كالآتي: {v}. "
          "ونصيب كل لاعب هو متوسط مساهمته الحدية على كل ترتيبٍ يمكن أن يتشكل به التحالف، والمتوسِّط "
          "هو ما يجعل التقسيم قابلاً للدفاع: فترتيب واحد يكافئ من اتفق أن ينضم أخيراً. "
          + f"وقد تُحقَّق من البديهيات لا افتُرضت: فالكفاءة تتحقق حتى {_n(efficiency)}، و"
          + ("التناظر متحقق" if symmetry else "التناظر مُخْتَلّ") + "، و"
          + ("خاصية اللاعب الصوري متحققة" if dummy else "خاصية اللاعب الصوري مُخْتَلّة")
          + f"، والجمعية تتحقق حتى {_n(additivity)}. وهذه الخصائص الأربع تُميّز قيمة شابلي تمييزاً "
            "وحدانياً، وهو أقوى ادّعاء متاح لأي قاعدة توزيع: فهي ليست طريقة معقولة بين طرائق بل "
            "الوحيدة المستوفية للأربع. "
          + (f"والنواة خالية: فأفضل تقسيم ممكن يترك تحالفاً بفائضٍ {_n(surplus)}، فلا تقسيم يُرضي كل "
             "تحالف في وقت واحد ويبقى لجماعةٍ ما حافزٌ للانفصال. وخلاء النواة نتيجة عن الموقف لا فشلٌ "
             "للطريقة، ويعني عادةً أن اللعبة غير محدّبة. "
             if core_empty else
             f"والنواة غير خالية بفائض نواةٍ أصغر {_n(surplus)}، وقيمة شابلي "
             + ("تقع داخلها، فالتقسيم العادل بديهياً مستقرٌّ أيضاً أمام كل تحالف — والمعيارَان متفقان "
                "هنا، وليس بلازمٍ أن يتفقا. "
                if in_core else
                "تقع خارجها، فالتقسيم العادل بديهياً غير مستقر: فثمة تحالف يستطيع تحسين حاله منفرداً. "
                "والعدل والاستقرار مطلبان مختلفان وهذه اللعبة تفصل بينهما، وهو ما يجدر إعلانه صراحةً "
                "لا اختيار أحدهما بصمت. "))
          + "وكلا الحلّين يأخذ الدالة المميزة معطاةً. وفي التطبيق تكون الصعوبة الحقيقية قياسَ ما "
            "يستطيع كل تحالف تحقيقه منفرداً، ولا يُصلح أيُّ قدرٍ من الإحكام البديهي دالةً مميزة غير "
            "دقيقة.")
    return (ar if lang == "ar" else en), [REFS["shapley"], REFS["gillies"], REFS["young"],
                                          REFS["peleg"]]


def _barg(lang, solution="Nash", payoffs=None, disagreement=None, surplus=0.0, alternatives=None,
          **kw):
    p = ", ".join(_n(x) for x in (payoffs if payoffs is not None else []))
    d = ", ".join(_n(x) for x in (disagreement if disagreement is not None else []))
    alt = ", ".join(f"{k} {_n(v)}" for k, v in (alternatives or {}).items())
    en = (f"The {solution} bargaining solution gives payoffs of {p} against a disagreement point of "
          f"{d}, a joint surplus of {_n(surplus)}. "
          "The Nash solution maximises the product of gains over the disagreement point, and the "
          "product — rather than the sum — is what makes it scale-invariant: rescaling one party's "
          "utility leaves the chosen outcome unchanged, which the utilitarian sum does not. "
          + (f"The alternatives give {alt}. " if alt else "")
          + "The three standard criteria disagree by construction and the disagreement is the "
            "substance, not noise. The utilitarian solution maximises the sum and so hands the gain to "
            "whoever converts it most efficiently; the egalitarian solution equalises gains and so "
            "ignores how much total surplus is produced; Kalai-Smorodinsky equalises the proportion of "
            "each party's best attainable gain, which is the compromise most defensible when the "
            "parties' aspirations differ. Each embodies a different idea of fairness and the choice "
            "between them is normative, so all are reported and none is presented as the answer. "
          + "The disagreement point does the real work: it is where the parties end up if talks fail, "
            "and shifting it moves every solution. In practice it is harder to measure than the "
            "payoffs themselves, and a bargaining analysis that treats it as obvious is the one most "
            "likely to be wrong.")
    ar = (f"يعطي حل المفاوضة بطريقة {solution} مردودات {p} أمام نقطة خلافٍ {d}، وفائضاً مشتركاً "
          f"{_n(surplus)}. "
          "ويعظّم حل ناش حاصل ضرب المكاسب فوق نقطة الخلاف، وحاصل الضرب — لا المجموع — هو ما يجعله "
          "ثابتاً أمام تغيير المقياس: فإعادة قياس منفعة أحد الطرفين تترك النتيجة المختارة كما هي، "
          "وهو ما لا يفعله المجموع النفعي. "
          + (f"وتعطي البدائل {alt}. " if alt else "")
          + "والمعايير الثلاثة القياسية تتخالف بحكم بنائها، والتخالف هو الجوهر لا ضجيج. فالحل النفعي "
            "يعظّم المجموع فيسلّم الكسب لمن يحوّله أكفأ؛ والحل المساواتي يسوّي المكاسب فيتجاهل مقدار "
            "الفائض الكلي المنتَج؛ وحل كالاي-سمورودنسكي يسوّي نسبة أفضل كسبٍ ممكن لكل طرف، وهو "
            "التسوية الأقدر على الدفاع عن نفسها حين تتباين تطلعات الأطراف. وكلٌّ يجسّد فكرةً مختلفة "
            "عن العدل والاختيار بينها معياريّ، فتُعرض كلها ولا يُقدَّم أيٌّ منها كالجواب. "
          + "ونقطة الخلاف هي التي تقوم بالعمل الحقيقي: فهي حيث ينتهي الطرفان إن فشلت المحادثات، "
            "وإزاحتها تُزيح كل حل. وهي عملياً أصعب قياساً من المردودات نفسها، وتحليل المفاوضة الذي "
            "يعدّها بيّنةً هو الأقرب إلى الخطأ.")
    return (ar if lang == "ar" else en), [REFS["nash_barg"], REFS["kalai"], REFS["rubinstein"],
                                          REFS["moulin"]]


def _rep(lang, critical=None, discount=None, holds=None, punishment="grim trigger",
         cooperative=None, deviation=None, **kw):
    en = (f"Under a {punishment} strategy cooperation is sustainable when the discount factor is at "
          f"least {_n(critical)}"
          + (f"; the assumed factor is {_n(discount)}, so cooperation "
             f"{'is' if holds else 'is not'} an equilibrium of the repeated game. " if discount
             is not None else ". ")
          + (f"Cooperating pays {_n(cooperative)} per period and deviating pays {_n(deviation)} once "
             "before the punishment begins. " if cooperative is not None else "")
          + "The comparison is between a one-off gain and a permanent loss, discounted. This is why "
            "repetition can resolve a prisoner's dilemma that a single play cannot: the future itself "
            "is the enforcement mechanism, and no outside authority is required. "
          + "Three conditions are doing the work and each can fail in practice. The horizon must be "
            "infinite or of unknown length — with a known last period, backward induction unravels "
            "cooperation from the end. Deviations must be observed, or the punishment never starts. And "
            "the punishment must itself be credible, which grim trigger secures by making the "
            "punishment an equilibrium of the continuation game. Where any of the three fails the "
            "threshold is not the relevant number, and the model says so rather than claiming "
            "cooperation. "
          + "Folk theorems extend this to almost any outcome above the one-shot equilibrium for a "
            "patient enough player, which is as much a warning as a result: the theory permits a wide "
            "range of behaviour and therefore predicts less than its machinery suggests.")
    ar = (f"باستراتيجية {punishment} يكون التعاون مستداماً إذا كان معامل الخصم {_n(critical)} على "
          "الأقل"
          + (f"؛ والمعامل المفترض {_n(discount)}، فالتعاون "
             f"{'توازنٌ' if holds else 'ليس توازناً'} للعبة المتكررة. " if discount is not None else ". ")
          + (f"ويعطي التعاون {_n(cooperative)} في الفترة ويعطي الانحراف {_n(deviation)} مرةً واحدة قبل "
             "بدء العقاب. " if cooperative is not None else "")
          + "والمقارنة بين كسبٍ عارض وفقدٍ دائم مخصومَين. ولهذا يستطيع التكرار حلّ مأزق السجينَين الذي "
            "لا تحلّه اللعبة الواحدة: فالمستقبل نفسه هو آلية الإنفاذ، ولا تلزم سلطة خارجية. "
          + "وثلاثة شروط تقوم بالعمل وكلٌّ منها قابل للإخلال عملياً. فالأفق يجب أن يكون لانهائياً أو "
            "مجهول الطول — فمع فترةٍ أخيرة معلومة يفتّق الاستدلال الخلفي التعاون من آخره. ويجب أن "
            "تُرصَد الانحرافات، وإلا لم يبدأ العقاب. ويجب أن يكون العقاب ذا مصداقية، وهو ما يضمنه "
            "الزجر الصارم بجعل العقاب توازناً للعبة المتبقية. وحيث يُخَلّ بأيٍّ من الثلاثة لا تكون "
            "العتبة الرقم المعنيّ، ويقول النموذج ذلك لا أن يدّعي التعاون. "
          + "وتوسّع مبرهنات الشعب هذا إلى أي نتيجة تقريباً فوق توازن اللعبة الواحدة للاعبٍ صابرٍ "
            "كفايةً، وهي تحذير بقدر ما هي نتيجة: فالنظرية تُجيز مدىً واسعاً من السلوك فتتنبأ بأقلّ "
            "مما تُوحي آلتها.")
    return (ar if lang == "ar" else en), [REFS["friedman"], REFS["axelrod"], REFS["fudenberg"],
                                          REFS["osborne"]]


def _evo(lang, settled=True, final=None, strategies=None, ess=None, steps=0, **kw):
    f = ", ".join(f"{s} {100 * v:.1f}%" for s, v in zip(strategies or [], final or []))
    en = (f"The replicator dynamic was run for {steps} steps and the population "
          + (f"settled at {f}. " if settled else f"had not settled after {steps} steps; it stands at "
                                                 f"{f}. ")
          + "The dynamic has no rationality in it at all: strategies earning above the population "
            "average grow and those below it shrink. That is the appeal of the approach — it reaches "
            "equilibrium concepts through differential reproduction rather than through reasoning, so "
            "it applies where the players cannot calculate. "
          + (f"The pure evolutionarily stable strategy is {ess}. An ESS resists invasion by any small "
             "mutant group, which is a stability requirement stronger than Nash: every ESS is a Nash "
             "equilibrium, but not every Nash equilibrium survives invasion. "
             if ess else
             "No pure strategy is evolutionarily stable here, so the population settles at a mixture "
             "or cycles. A game with no pure ESS is the interesting case: the composition of the "
             "population matters, and the long-run state is a distribution rather than a winner. ")
          + "Rest points of the dynamic coincide with Nash equilibria, which is the formal link worth "
            "stating, but the correspondence is not complete: unstable rest points are Nash equilibria "
            "the dynamic moves away from, so a Nash equilibrium can be dynamically irrelevant. "
          + "The model assumes a large, well-mixed population reproducing in proportion to payoff. "
            "Spatial structure, finite populations or imitation rules other than proportional change "
            "the outcome, sometimes qualitatively, so the dynamic should be read as one plausible "
            "adjustment process and not as the adjustment process.")
    ar = (f"شُغّلت ديناميكا المضاعِف {steps} خطوة و"
          + (f"استقرّ المجتمع عند {f}. " if settled else
             f"لم يستقر المجتمع بعد {steps} خطوة؛ وهو عند {f}. ")
          + "ولا عقلانية في الديناميكا أصلاً: فالاستراتيجيات التي تكسب فوق متوسط المجتمع تنمو والتي "
            "تحت المتوسط تتقلص. وهذا جاذب المقاربة — فهي تصل إلى مفاهيم التوازن بالتكاثر التفاضلي لا "
            "بالاستدلال، فتنطبق حيث لا يستطيع اللاعبون الحساب. "
          + (f"والاستراتيجية البحتة المستقرة تطورياً هي {ess}. والاستراتيجية المستقرة تطورياً تقاوم "
             "غزو أي جماعة متحولة صغيرة، وهو شرط استقرارٍ أقوى من ناش: فكل استراتيجية مستقرة تطورياً "
             "توازن ناش، وليس كل توازن ناش ينجو من الغزو. "
             if ess else
             "ولا استراتيجية بحتة مستقرة تطورياً هنا، فيستقر المجتمع عند خلطة أو يتدوّر. واللعبة بلا "
             "استراتيجية بحتة مستقرة هي الحالة المثيرة: فتركيب المجتمع يهمّ، والحالة طويلة الأمد "
             "توزيعٌ لا غالب. ")
          + "ونقاط سكون الديناميكا تتوافق مع توازنات ناش، وهي الصلة الصورية التي يجدر قولها، لكن "
            "التوافق غير تام: فنقاط السكون غير المستقرة توازنات ناش تبتعد عنها الديناميكا، فقد يكون "
            "توازن ناش غير ذي صلة ديناميكياً. "
          + "ويفترض النموذج مجتمعاً كبيراً جيد الخلط يتكاثر بنسبة المردود. والبنية المكانية أو "
            "المجتمعات المنتهية أو قواعد المحاكاة غير التناسبية تغيّر النتيجة، نوعياً أحياناً، فتُقرأ "
            "الديناميكا كعملية تكيّفٍ محتملة لا كعملية التكيّف.")
    return (ar if lang == "ar" else en), [REFS["maynard"], REFS["taylor"], REFS["weibull"],
                                          REFS["hofbauer"]]


# ------------------------------------------------------------------------------- Markov chains
def _markov(lang, states=0, irreducible=True, aperiodic=True, period=1, classes=1, steady=None,
            names=None, spread=0.0, mixing=None, recurrence=None, steps=0, gap=None, **kw):
    ss = ", ".join(f"{s} {100 * v:.1f}%" for s, v in zip(names or [], steady or []))
    en = (f"The chain has {states} states and {classes} communicating class"
          + ("" if classes == 1 else "es") + ". "
          + ("It is irreducible, so every state can be reached from every other, "
             if irreducible else
             "It is not irreducible, so the state space breaks into classes and the long-run behaviour "
             "depends on where the process starts — a single steady state does not describe it. ")
          + (("and aperiodic with period 1, which together guarantee a unique limiting distribution "
              "that is reached from any starting point. "
              if aperiodic else
              f"but periodic with period {period}, so the distribution cycles rather than converging: "
              "a unique stationary vector exists and solves the balance equations, but the state "
              "probabilities do not settle on it, and quoting it as a forecast would be wrong. ")
             if irreducible else "")
          + (f"The steady-state distribution is {ss}. " if ss else "")
          + (f"It was computed three ways — the balance equations, the left eigenvector of the "
             f"transition matrix and the limit of the matrix powers — and the three agree to "
             f"{_n(spread)}. Agreement among three independent routes is the check that the solution "
             "is the stationary vector and not an artefact of one algorithm. " if spread else "")
          + (f"Mean recurrence times follow as the reciprocals of the steady-state probabilities, "
             f"giving {recurrence}. " if recurrence else "")
          + (f"The second largest eigenvalue modulus implies a relaxation time of about {_n(mixing)} "
             "steps, which is the honest answer to how long the limiting distribution takes to become "
             "relevant: a steady state the process needs centuries to approach is a mathematical fact "
             "with no forecasting value. " if mixing is not None else "")
          + (f"After {steps} steps the distribution is still {_n(gap)} away from the steady state in "
             "total variation. " if gap is not None else "")
          + "The Markov property is the substantive assumption: the next state depends on the current "
            "one and on nothing earlier. It is testable, and where transitions depend on duration in "
            "the state or on history the chain understates persistence. Rows must be non-negative and "
            "sum to one, which is verified on input rather than trusted.")
    ar = (f"للسلسلة {states} حالة و{classes} صنف اتصال. "
          + ("وهي غير قابلة للاختزال، فكل حالة قابلة للوصول من كل حالة أخرى، "
             if irreducible else
             "وهي قابلة للاختزال، فيتفكك فضاء الحالات إلى أصناف ويعتمد السلوك طويل الأمد على موضع "
             "البدء — ولا تصفه حالة مستقرة واحدة. ")
          + (("وغير دورية بدور 1، وهما معاً يضمنان توزيعاً حدّياً وحدانياً يُبلَغ من أي نقطة بداية. "
              if aperiodic else
              f"لكنها دورية بدور {period}، فيتدوّر التوزيع ولا يتقارب: يوجد متجه ثابت وحداني يحلّ "
              "معادلات التوازن، لكن احتمالات الحالات لا تستقر عليه، وعرضه تنبؤاً خطأ. ")
             if irreducible else "")
          + (f"والتوزيع المستقر هو {ss}. " if ss else "")
          + (f"وقد حُسب بثلاث طرق — معادلات التوازن، والمتجه الذاتي الأيسر لمصفوفة الانتقال، وحدّ قوى "
             f"المصفوفة — وتتفق الثلاث حتى {_n(spread)}. واتفاق ثلاث طرق مستقلة هو الفحص على أن الحل "
             "هو المتجه الثابت لا أثراً لخوارزمية واحدة. " if spread else "")
          + (f"وتتبع أزمنة العَود المتوسطة مقلوباتِ احتمالات الحالة المستقرة، فتكون {recurrence}. "
             if recurrence else "")
          + (f"ويُفيد ثاني أكبر قيمة ذاتية زمن استرخاءٍ نحو {_n(mixing)} خطوة، وهو الجواب الصادق عن "
             "المدة التي يستغرقها التوزيع الحدّي ليصير ذا صلة: فحالة مستقرة تحتاج العملية قروناً "
             "لتقاربها حقيقةٌ رياضية بلا قيمة تنبؤية. " if mixing is not None else "")
          + (f"وبعد {steps} خطوة يبقى التوزيع على بُعد {_n(gap)} من الحالة المستقرة بالتغاير الكلي. "
             if gap is not None else "")
          + "وخاصية ماركوف هي الافتراض الجوهري: فالحالة التالية تعتمد على الحالية ولا شيء قبلها. وهي "
            "قابلة للاختبار، وحيث تعتمد الانتقالات على مدة البقاء في الحالة أو على التاريخ تُقلّل "
            "السلسلة من المثابرة. ويجب أن تكون الصفوف غير سالبة ومجموعها واحداً، وهو ما يُتحقَّق منه "
            "عند الإدخال لا يُؤتمن عليه.")
    return (ar if lang == "ar" else en), [REFS["markov"], REFS["kemeny"], REFS["norris"],
                                          REFS["perron"]]


def _absorb(lang, absorbing=None, transient=0, steps=None, probabilities=None, series=0.0,
            target=None, **kw):
    en = (f"The chain has {len(absorbing or [])} absorbing state"
          + ("" if len(absorbing or []) == 1 else "s")
          + (f" ({_join(absorbing)}) " if absorbing else " ")
          + f"and {transient} transient states. Absorption is certain from every transient state, so "
            "the questions worth asking are how long it takes and where it ends. "
          + "Both are answered by the fundamental matrix N = (I − Q)⁻¹, whose entry (i, j) is the "
            "expected number of visits to transient state j starting from i. Its row sums give the "
            "expected steps to absorption and N·R gives the probability of each absorbing state. "
          + (f"The inverse was checked against the partial sum of the series I + Q + Q² + … , which "
             f"agrees to {_n(series)}. The identity is exactly why the inverse exists: Q's spectral "
             "radius is below one on a chain where absorption is certain, so the series converges, and "
             "a failure of the check would mean the transient block had been identified wrongly. "
             if series else "")
          + (f"Expected steps to absorption are {steps}. " if steps else "")
          + (f"Absorption probabilities are {probabilities}. " if probabilities else "")
          + (f"First passage to {target} was computed by making it absorbing and re-solving, which is "
             "the same calculation applied to a modified chain rather than a separate formula. "
             if target else "")
          + "Expected values are not the whole distribution: the time to absorption is typically "
            "right-skewed, so the mean exceeds the median and planning to the mean under-provides. "
            "Where the spread matters the full distribution follows from the powers of Q and should be "
            "examined rather than summarised by its mean.")
    ar = (f"للسلسلة {len(absorbing or [])} حالة ماصّة"
          + (f" ({_join(absorbing, ar=True)}) " if absorbing else " ")
          + f"و{transient} حالة عابرة. والامتصاص مؤكَّد من كل حالة عابرة، فالأسئلة الجديرة هي كم "
            "يستغرق وأين ينتهي. "
          + "ويجيب عنهما كلتيهما المصفوفةُ الأساسية N = (I − Q)⁻¹، التي عنصرها (i, j) هو العدد "
            "المتوقَّع لزيارات الحالة العابرة j بدءاً من i. ومجاميع صفوفها تعطي الخطوات المتوقعة حتى "
            "الامتصاص، وN·R يعطي احتمال كل حالة ماصّة. "
          + (f"وقد فُحص المقلوب أمام المجموع الجزئي للمتسلسلة I + Q + Q² + … ، فاتفقا حتى {_n(series)}. "
             "والمتطابقة هي بالضبط سبب وجود المقلوب: فنصف قطر Q الطيفي أقلّ من واحد في سلسلةٍ "
             "الامتصاص فيها مؤكَّد، فتتقارب المتسلسلة، وإخلال الفحص يعني خطأً في تحديد الكتلة "
             "العابرة. " if series else "")
          + (f"والخطوات المتوقعة حتى الامتصاص {steps}. " if steps else "")
          + (f"واحتمالات الامتصاص {probabilities}. " if probabilities else "")
          + (f"وحُسب أول عبورٍ إلى {target} بجعلها ماصّةً وإعادة الحل، وهو الحساب نفسه مطبَّقاً على "
             "سلسلة معدَّلة لا صيغةٌ منفصلة. " if target else "")
          + "والقيم المتوقعة ليست التوزيع كله: فزمن الامتصاص ملتوٍ يميناً عادةً، فيزيد المتوسط على "
            "الوسيط ويقصّر التخطيط على المتوسط. وحيث يهمّ التشتّت يتبع التوزيع الكامل من قوى Q "
            "وينبغي فحصه لا تلخيصه بمتوسطه.")
    return (ar if lang == "ar" else en), [REFS["kemeny"], REFS["feller"], REFS["ross_stoch"]]


def _mdp(lang, discount=0.95, states=0, actions=0, policy=None, value=None, iterations=None,
         agree=True, spread=0.0, methods=None, **kw):
    pol = ", ".join(f"{s} → {a}" for s, a in (policy or {}).items()) if isinstance(policy, dict) else \
        _join(policy or [])
    en = (f"The Markov decision process has {states} states and {actions} actions and was solved with "
          f"a discount factor of {_n(discount)}. "
          + (f"The optimal policy is {pol}. " if pol else "")
          + (f"Its value is {_n(value)}. " if value is not None else "")
          + "The Bellman optimality equation is the whole content of the method: the value of a state "
            "is the best immediate reward plus the discounted expected value of where that action "
            "leads. A policy satisfying it everywhere is optimal, and the equation can be verified "
            "directly on the solution, which is a stronger confirmation than convergence of the "
            "algorithm. "
          + (f"Three methods were run — {_join(methods)} — and "
             + (f"they agree to {_n(spread)}. Value iteration converges geometrically at rate γ, "
                "policy iteration converges in finitely many steps, and the linear programme solves "
                "the same problem exactly; their agreement therefore tests the formulation rather "
                "than one implementation. "
                if agree else
                f"they differ by {_n(spread)}, which is reported rather than hidden. The linear "
                "programme is exact, so a disagreement points to the iterative tolerance or to a "
                "mis-specified transition matrix. ") if methods else "")
          + (f"Value iteration needed {iterations} sweeps. " if iterations is not None else "")
          + "The discount factor is a modelling choice with real consequences, not a technical "
            "parameter: it must be below one for the sums to converge, and the closer it is to one "
            "the more weight the distant future carries and the slower the convergence. Where a "
            "natural interest rate exists, γ = 1/(1 + r) ties it to something observable instead of "
            "leaving it arbitrary.")
    ar = (f"لعملية قرار ماركوف {states} حالة و{actions} إجراء، وحُلّت بمعامل خصمٍ {_n(discount)}. "
          + (f"والسياسة المثلى {pol}. " if pol else "")
          + (f"وقيمتها {_n(value)}. " if value is not None else "")
          + "ومعادلة بِلمان للأمثلية هي مضمون الطريقة كله: فقيمة الحالة هي أفضل مكافأة فورية زائد "
            "القيمة المتوقعة المخصومة لما يؤدي إليه ذلك الإجراء. والسياسة المستوفية لها في كل مكان "
            "مثلى، والمعادلة قابلة للتحقق مباشرةً على الحل، وهو تأكيد أقوى من تقارب الخوارزمية. "
          + (f"وشُغّلت ثلاث طرق — {_join(methods, ar=True)} — و"
             + (f"تتفق حتى {_n(spread)}. فتكرار القيمة يتقارب هندسياً بمعدل γ، وتكرار السياسة يتقارب "
                "في خطوات منتهية، والبرمجة الخطية تحلّ المسألة نفسها بالضبط؛ فاتفاقها يختبر الصياغة "
                "لا تنفيذاً واحداً. "
                if agree else
                f"تختلف بمقدار {_n(spread)}، وهذا يُعلن لا يُخفى. والبرمجة الخطية دقيقة، فالاختلاف "
                "يشير إلى تفاوت التكرار أو إلى مصفوفة انتقالٍ خاطئة. ") if methods else "")
          + (f"واحتاج تكرار القيمة {iterations} مسحة. " if iterations is not None else "")
          + "ومعامل الخصم خيار نَمذجةٍ ذو عواقب حقيقية لا وسيط تقني: فيجب أن يكون أقلّ من واحد لتتقارب "
            "المجاميع، وكلما قرب من الواحد زاد وزن المستقبل البعيد وبطؤ التقارب. وحيث يوجد سعر فائدة "
            "طبيعي يربطه γ = 1/(1 + r) بشيء مرصود بدلاً من تركه اعتباطياً.")
    return (ar if lang == "ar" else en), [REFS["bellman"], REFS["howard"], REFS["puterman"],
                                          REFS["manne"]]


_AR_METHODS = {"branch and bound": "التفريع والتقييد", "enumeration": "التعداد الشامل",
               "brute force": "القوة الغاشمة", "linear programming": "البرمجة الخطية",
               "marginal analysis": "التحليل الحدّي", "greedy": "القاعدة الطامعة",
               "simulation": "المحاكاة"}


def _dp(lang, kind="knapsack", value=0.0, chosen=None, stages=0, capacity=0, agrees=True,
        reference="branch and bound", states=0, **kw):
    ref_ar = _AR_METHODS.get(str(reference).lower(), reference)
    en = (f"The problem was solved by dynamic programming over {stages} stages"
          + (f" and {states} states" if states else "")
          + f", giving an optimal value of {_n(value)}"
          + (f" from {_join(chosen)}. " if chosen else ". ")
          + "The principle of optimality is what licenses the decomposition: whatever the first "
            "decision, the remaining decisions must be optimal for the state it leaves behind. The "
            "problem therefore separates into stages linked only through the state, and each stage is "
            "solved once and reused. "
          + (f"The capacity is {capacity} and the recursion is over integer units, so the method is "
             "pseudo-polynomial: its cost grows with the numeric value of the capacity rather than "
             "with the number of digits used to write it. That distinction matters in practice — "
             "doubling the capacity doubles the work, and a finely divided capacity can be slower "
             "than a problem with many more items. " if kind == "knapsack" and capacity else "")
          + (f"The answer was confirmed against {reference}, and the two "
             + ("agree, which matters most here because dynamic programming gives no optimality "
                "certificate of its own: the recursion is exact by construction, so an independent "
                "method is the only way to detect a mis-stated recursion. "
                if agrees else
                "DISAGREE, which indicates an error in the recursion or in the state definition and is "
                "reported rather than resolved silently. "))
          + ("Dynamic programming earns its keep where the objective is not concave. A greedy rule or "
             "a marginal-analysis argument needs diminishing returns to be valid; the recursion needs "
             "nothing of the kind and will find the optimum of a return function with increasing or "
             "irregular segments, which is exactly the case where intuition fails. "
             if kind in ("allocation", "allocate") else "")
          + "The state must summarise everything the future needs to know. Where it does not — where "
            "the best continuation depends on history the state omits — the recursion is invalid, and "
            "that is a modelling error the computation cannot reveal.")
    ar = (f"حُلّت المسألة بالبرمجة الدينامية على {stages} مرحلة"
          + (f" و{states} حالة" if states else "")
          + f"، فأعطت قيمةً مثلى {_n(value)}"
          + (f" من {_join(chosen, ar=True)}. " if chosen else ". ")
          + "ومبدأ الأمثلية هو ما يُجيز التفكيك: فأيّاً كان القرار الأول يجب أن تكون القرارات الباقية "
            "مثلى للحالة التي يتركها. فتنفصل المسألة إلى مراحل لا يربطها إلا الحالة، وتُحلّ كل مرحلة "
            "مرةً وتُعاد استخدامها. "
          + (f"والسعة {capacity} والتكرار على وحداتٍ صحيحة، فالطريقة شِبه كثيرة الحدود: فكلفتها تنمو "
             "بالقيمة العددية للسعة لا بعدد الأرقام المكتوبة بها. ويهمّ هذا التمييز عملياً — فمضاعفة "
             "السعة تضاعف العمل، والسعة المقسَّمة تقسيماً دقيقاً قد تكون أبطأ من مسألةٍ ذات أصنافٍ "
             "أكثر كثيراً. " if kind == "knapsack" and capacity else "")
          + (f"وأُكّد الجواب أمام {ref_ar}، و"
             + ("اتفقا، وهذا أهمّ ما يكون هنا لأن البرمجة الدينامية لا تعطي شهادة أمثلية خاصة بها: "
                "فالتكرار دقيق ببنائه، فتكون الطريقة المستقلة هي السبيل الوحيد لكشف تكرارٍ خاطئ "
                "الصياغة. "
                if agrees else
                "اختلفا، وهذا يدلّ على خطأ في التكرار أو في تعريف الحالة ويُعلن لا يُحلّ بصمت. "))
          + ("والبرمجة الدينامية تستحق أجرها حيث لا تكون دالة الهدف مقعّرة. فالقاعدة الطامعة أو حجة "
             "التحليل الحدّي تحتاج تناقص العوائد لتصحّ؛ والتكرار لا يحتاج شيئاً من ذلك وسيجد الحل "
             "الأمثل لدالة عوائد ذات مقاطع متزايدة أو غير منتظمة، وهي بالضبط الحالة التي يخفق فيها "
             "الحدس. " if kind in ("allocation", "allocate") else "")
          + "ويجب أن تُلخّص الحالة كل ما يحتاج المستقبل معرفته. وحيث لا تفعل — حيث يعتمد أفضل "
            "استمرارٍ على تاريخٍ تُسقطه الحالة — يكون التكرار باطلاً، وذلك خطأ نَمذجة لا يستطيع "
            "الحساب كشفه.")
    refs = [REFS["bellman"], REFS["bellman54"], REFS["denardo"], REFS["dreyfus"]]
    if kind == "knapsack":
        refs = [REFS["bellman"], REFS["martello"], REFS["kellerer"], REFS["wagner"]]
    return (ar if lang == "ar" else en), refs


def _repl(lang, cost=0.0, policy=None, horizon=0, age=None, discount=1.0, **kw):
    pol = ", ".join(f"year {k}: {v}" for k, v in (policy or {}).items()) if isinstance(policy, dict) \
        else _join(policy or [])
    en = (f"The replacement schedule over a {horizon}-year horizon costs {_n(cost)} in present value"
          + (f" at a discount factor of {_n(discount)}" if discount != 1.0 else " (undiscounted)")
          + (f", and the policy is {pol}. " if pol else ". ")
          + "The recursion is backwards over years: at each year the choice is to keep the machine for "
            "another year or to replace it now, and the cost of each branch is the immediate cost plus "
            "the optimal cost of the state that follows. Replacement is the textbook case where the "
            "trade-off is genuinely dynamic — running costs rise with age while salvage value falls, "
            "so neither cost alone identifies the right moment. "
          + (f"The economic life implied is about {age} years. " if age is not None else "")
          + "The end-of-horizon effect deserves attention and is the usual source of a wrong answer: "
            "the model has no reason to replace late in the horizon because it is not charged for the "
            "machine's condition at the end. The policy for the final years is therefore an artefact "
            "of where the horizon was cut, and the early decisions — which are the ones actually being "
            "taken — are the reliable output. A rolling horizon or a terminal salvage value removes "
            "the distortion. "
          + "Costs are assumed known and deterministic. Where failure is random the equipment should "
            "be modelled as a Markov decision process on condition states, which is the same "
            "machinery applied to a stochastic transition rule.")
    ar = (f"جدول الإحلال على أفقٍ من {horizon} سنة يكلّف {_n(cost)} بالقيمة الحالية"
          + (f" بمعامل خصمٍ {_n(discount)}" if discount != 1.0 else " (غير مخصوم)")
          + (f"، والسياسة {pol}. " if pol else ". ")
          + "والتكرار خلفيٌّ على السنوات: فعند كل سنة يكون الخيار إبقاء الآلة سنةً أخرى أو إحلالها "
            "الآن، وكلفة كل فرعٍ هي الكلفة الفورية زائد الكلفة المثلى للحالة التالية. والإحلال هي "
            "الحالة المدرسية التي تكون المقايضة فيها دينامية حقاً — فكلف التشغيل ترتفع بالعمر وقيمة "
            "النفاية تنخفض، فلا تحدّد أيٌّ من الكلفتين وحدها اللحظة الصحيحة. "
          + (f"والعمر الاقتصادي المستفاد نحو {age} سنة. " if age is not None else "")
          + "ويستحق أثر نهاية الأفق انتباهاً وهو المصدر المعتاد للجواب الخاطئ: فليس للنموذج سبب "
            "للإحلال في آخر الأفق لأنه لا يُحاسَب على حالة الآلة في النهاية. فسياسة السنوات الأخيرة "
            "أثرٌ لموضع قطع الأفق، والقرارات المبكرة — وهي المتَّخذة فعلاً — هي الناتج الموثوق. "
            "ويُزيل الأفق المتدحرج أو قيمة النفاية الطرفية هذا التحريف. "
          + "والكلف مفترضة معلومة وحتمية. وحيث يكون العطل عشوائياً ينبغي نَمذجة المعدات كعملية قرار "
            "ماركوف على حالات الوضع، وهي الآلة نفسها مطبَّقة على قاعدة انتقالٍ احتمالية.")
    return (ar if lang == "ar" else en), [REFS["terborgh"], REFS["bellman"], REFS["wagner"],
                                          REFS["taha"]]


def _stoch(lang, value=0.0, wait=0.0, eev=None, evpi=0.0, vss=None, scenarios=0, differs=True,
           first=None, names=None, **kw):
    fs = ", ".join(f"{n} {_n(v)}" for n, v in zip(names or [], first or [])) if first is not None else ""
    en = (f"The two-stage programme with recourse was solved over {scenarios} scenarios and its value "
          f"is {_n(value)}"
          + (f", with a first-stage plan of {fs}. " if fs else ". ")
          + "The structure is what distinguishes the model: the first-stage variables must be fixed "
            "before the scenario is known, while the second-stage variables adjust once it is. Solving "
            "the deterministic equivalent — one large programme with a copy of the second stage per "
            "scenario — gives the exact answer without any approximation of the uncertainty. "
          + f"The wait-and-see value is {_n(wait)}, so the expected value of perfect information is "
            f"{_n(evpi)}. That is an upper bound on what any forecast, survey or trial could be worth, "
            "and it caps a research budget: no information is worth more than perfect information. "
          + (f"The expected value of the mean-value plan is {_n(eev)}, so the value of the stochastic "
             f"solution is {_n(vss)}. "
             + ("That is the number that justifies the model, because it measures the gain over the far "
                "commoner practice of solving the problem at the average scenario and hoping. "
                if vss and vss > 0 else
                "It is essentially zero, so the deterministic model at the average would have served "
                "as well here. That is worth stating plainly: a stochastic programme is not "
                "automatically better, and the comparison is what shows whether it was needed. ")
             if eev is not None else "")
          + (("The stochastic plan differs from the plan the average scenario would suggest, which is "
              "the mechanism behind the gain: planning at the average produces something optimal for a "
              "scenario that never occurs, and recourse cannot fully repair the opening decision. "
              if differs else
              "The stochastic plan happens to coincide with the average-scenario plan, which is why "
              "the value of the stochastic solution is small here. ")
             if eev is not None else "")
          + "Both quantities are non-negative by construction, so their sign is a check on the "
            "formulation: perfect information cannot hurt, and the stochastic solution cannot be worse "
            "than a plan chosen without regard to the scenarios. "
          + "The scenarios and their probabilities are inputs, and the answer is only as good as they "
            "are. A discrete set is a deliberate approximation of a continuous distribution, and the "
            "number of scenarios needed is itself a question — too few and the plan is tuned to "
            "arbitrary cases, too many and the programme becomes intractable.")
    ar = (f"حُلّت البرمجة ذات المرحلتين بالتعويض على {scenarios} سيناريو وقيمتها {_n(value)}"
          + (f"، بخطة مرحلةٍ أولى {fs}. " if fs else ". ")
          + "والبنية هي ما يميّز النموذج: فمتغيرات المرحلة الأولى يجب تثبيتها قبل معرفة السيناريو، "
            "بينما تتكيف متغيرات المرحلة الثانية بعد معرفته. وحلّ المكافئ الحتمي — برمجةٌ واحدة كبيرة "
            "بنسخةٍ من المرحلة الثانية لكل سيناريو — يعطي الجواب الدقيق دون أي تقريب لعدم اليقين. "
          + f"وقيمة الانتظار والرؤية {_n(wait)}، فتكون القيمة المتوقعة للمعلومة التامة {_n(evpi)}. "
            "وهي حدٌّ أعلى لما يمكن أن يستحقه أي تنبؤ أو مسح أو تجربة، وتضع سقفاً لميزانية البحث: فلا "
            "معلومة تستحق أكثر من المعلومة التامة. "
          + (f"والقيمة المتوقعة لخطة المتوسط {_n(eev)}، فتكون قيمة الحل الاحتمالي {_n(vss)}. "
             + ("وهي الرقم الذي يبرّر النموذج، لأنها تقيس الكسب على الممارسة الأشيع كثيراً: حلّ "
                "المسألة عند السيناريو المتوسط والأمل. "
                if vss and vss > 0 else
                "وهي صفر فعلياً، فكان النموذج الحتمي عند المتوسط كافياً هنا. ويجدر قول ذلك صراحةً: "
                "فالبرمجة الاحتمالية ليست أفضل تلقائياً، والمقارنة هي ما يُظهر هل كانت لازمة. ")
             if eev is not None else "")
          + (("وتختلف الخطة الاحتمالية عن الخطة التي يُوصي بها السيناريو المتوسط، وهذه هي آلية الكسب: "
              "فالتخطيط عند المتوسط ينتج شيئاً أمثلَ لسيناريو لا يحدث أبداً، ولا يستطيع التعويض إصلاح "
              "قرار الافتتاح إصلاحاً تاماً. "
              if differs else
              "وتتصادف الخطة الاحتمالية مع خطة السيناريو المتوسط، ولهذا تكون قيمة الحل الاحتمالي "
              "صغيرة هنا. ") if eev is not None else "")
          + "وكلتا الكميتين غير سالبة ببنائها، فإشارتهما فحصٌ للصياغة: فالمعلومة التامة لا تضرّ، "
            "والحل الاحتمالي لا يكون أسوأ من خطةٍ تُختار بغير نظرٍ إلى السيناريوهات. "
          + "والسيناريوهات واحتمالاتها مُدخلات، والجواب بجودتها لا أكثر. والمجموعة المنقطعة تقريب "
            "متعمَّد لتوزيعٍ متصل، وعدد السيناريوهات اللازم سؤال بنفسه — فالقليل يضبط الخطة على حالات "
            "اعتباطية، والكثير يجعل البرمجة غير قابلة للحل.")
    return (ar if lang == "ar" else en), [REFS["dantzig_sp"], REFS["beale"], REFS["birge"],
                                          REFS["birge_vss"]]


def code(kind: str, **kw) -> dict:
    """Python, R and Stata code for the topic on screen, with an honest note on what each can do."""
    if kind in ("matrix", "mixed"):
        py = ["from analytics import games",
              "A = [[3, -1, 2], [-2, 4, 1], [0, 2, -3]]      # the row player's payoffs",
              'g = games.zero_sum(A, rows=["R1", "R2", "R3"], cols=["C1", "C2", "C3"])',
              "s = games.saddle_point(g)",
              "print(s['lower value (maximin)'], s['upper value (minimax)'], s['note'])",
              "print(games.dominance(g)['steps'])            # strict dominance only",
              "m = games.mixed_strategy(g)                   # the dual LP pair",
              "print(m['value']); print(m['rows']); print(m['cols'])",
              "# a 2 x n or m x 2 game also has an exact graphical solution:",
              "g2 = games.zero_sum([[2, -1, 5], [-3, 4, 0]])",
              "print(games.graphical(g2)['note'])            # envelope at exact intersections"]
        r = ["# the LP route is the reliable one; lpSolve is enough and needs no game package",
             "A <- matrix(c(3, -1, 2, -2, 4, 1, 0, 2, -3), nrow = 3, byrow = TRUE)",
             "k <- abs(min(A)) + 1; B <- A + k        # shift so the value is positive",
             "# row player: max v  <=>  min sum(x)  s.t.  t(B) x >= 1, x >= 0,  v = 1/sum(x)",
             "library(lpSolve)",
             "r <- lp('min', rep(1, nrow(B)), t(B), rep('>=', ncol(B)), rep(1, ncol(B)))",
             "v <- 1 / r$objval - k; x <- r$solution / r$objval      # value and row mixture",
             "c(value = v); x",
             "# the column player is the dual, and its value must match:",
             "d <- lp('max', rep(1, ncol(B)), B, rep('<=', nrow(B)), rep(1, nrow(B)))",
             "1 / d$objval - k                        # equal to v, which is the minimax theorem",
             "# a saddle point, if there is one, needs no LP at all:",
             "max(apply(A, 1, min)); min(apply(A, 2, max))"]
        stt = ["* Stata has no game commands; the LP is the way in, through Mata's linear",
               "* programming class or by calling the simplex directly.",
               "mata:",
               "A = (3, -1, 2 \\ -2, 4, 1 \\ 0, 2, -3)",
               "k = abs(min(A)) + 1; B = A :+ k",
               "// maximin and minimax first: if they meet, there is nothing to solve",
               "rowmin = rowmin(A); colmax_ = colmax(A)",
               "max(rowmin), min(colmax_)",
               "// otherwise the row player's LP, via LinearProgram():",
               "S = LinearProgram()",
               "S.setMaxOrMin(\"min\")",
               "S.setCoefficients(J(1, rows(B), 1))",
               "S.setInequalityConstraints(-B', J(cols(B), 1, -1))",
               "S.setMaxOrMin(\"min\")",
               "S.optimize()",
               "1 / S.value() - k            // the value of the game",
               "S.parameters() / S.value()   // the optimal row mixture",
               "end",
               "* The shift by k is not cosmetic: the reciprocal formulation requires a",
               "* positive value, and forgetting it silently returns nonsense."]
    elif kind in ("nash", "sequential"):
        py = ["from analytics import games",
              "A = [[3, 0], [5, 1]]          # player 1's payoffs (prisoner's dilemma)",
              "B = [[3, 5], [0, 1]]          # player 2's payoffs",
              'g = games.game(A, B, rows=["cooperate", "defect"], cols=["cooperate", "defect"])',
              "print(games.pure_nash(g)['table'])",
              "print(games.classify(g)['note'])             # names the 2x2 structure",
              "print(games.mixed_nash_2x2(g)['note'])       # indifference conditions",
              "print(games.support_enumeration(g)['table']) # all equilibria, any size",
              "# a sequential game is given as a nested tree:",
              "tree = {'player': 0, 'branches': {",
              "    'enter': {'player': 1, 'branches': {",
              "        'fight': (-1, -1), 'accommodate': (2, 1)}},",
              "    'stay out': (0, 3)}}",
              "print(games.sequential(tree)['table'])       # backward induction"]
        r = ["# base R handles the whole 2x2 case in a few lines; no package is required",
             "A <- matrix(c(3, 0, 5, 1), 2, byrow = TRUE)    # player 1",
             "B <- matrix(c(3, 5, 0, 1), 2, byrow = TRUE)    # player 2",
             "br1 <- A == matrix(apply(A, 2, max), 2, 2, byrow = TRUE)   # best responses by column",
             "br2 <- B == matrix(apply(B, 1, max), 2, 2)                 # and by row",
             "which(br1 & br2, arr.ind = TRUE)               # pure Nash equilibria",
             "# the mixed equilibrium: each player's probability equalises the OTHER's payoffs",
             "q <- (A[2, 2] - A[1, 2]) / (A[1, 1] - A[1, 2] - A[2, 1] + A[2, 2])",
             "p <- (B[2, 2] - B[2, 1]) / (B[1, 1] - B[1, 2] - B[2, 1] + B[2, 2])",
             "c(p = p, q = q)",
             "# for larger games the dedicated packages are worth it:",
             "# gambit via reticulate, or rgambit / nash on CRAN for support enumeration"]
        stt = ["* No Stata command computes Nash equilibria; the 2x2 case is short in Mata",
               "* and anything larger belongs in Gambit or Python.",
               "mata:",
               "A = (3, 0 \\ 5, 1)        // player 1",
               "B = (3, 5 \\ 0, 1)        // player 2",
               "for (i = 1; i <= 2; i++) {",
               "    for (j = 1; j <= 2; j++) {",
               "        if (A[i, j] == colmax(A)[j] & B[i, j] == rowmax(B)[i])",
               "            printf(\"pure Nash at (%g, %g)\\n\", i, j)",
               "    }",
               "}",
               "// the mixed equilibrium from the indifference conditions:",
               "q = (A[2, 2] - A[1, 2]) / (A[1, 1] - A[1, 2] - A[2, 1] + A[2, 2])",
               "p = (B[2, 2] - B[2, 1]) / (B[1, 1] - B[1, 2] - B[2, 1] + B[2, 2])",
               "p, q",
               "end",
               "* A probability outside [0, 1] means there is no interior mixed equilibrium,",
               "* not that the arithmetic failed — check for a dominant strategy first."]
    elif kind == "oligopoly":
        py = ["from analytics import games",
              "# P = a - b Q, constant marginal costs",
              "print(games.cournot(a=100, b=1, costs=[20, 30])['table'])",
              "print(games.bertrand(a=100, b=1, costs=[20, 30])['note'])          # identical goods",
              "print(games.bertrand(a=100, b=1, costs=[20, 30],",
              "                     substitutability=0.5)['table'])               # differentiated",
              "print(games.stackelberg(a=100, b=1, c_leader=20, c_follower=20)['note'])",
              "c = games.collusion(a=100, b=1, costs=[20, 20], discount=0.9)",
              "print(c['critical discount factor'], c['table'])"]
        r = ["# closed forms, so base R is the whole toolkit; the value is in checking the bounds",
             "a <- 100; b <- 1; cst <- c(20, 30); n <- length(cst)",
             "q <- (a - (n + 1) * cst + sum(cst)) / (b * (n + 1))   # Cournot quantities",
             "Q <- sum(q); P <- a - b * Q; pi <- (P - cst) * q",
             "c(price = P, total = Q); pi",
             "# the two bounds the answer must sit between:",
             "c(competitive = min(cst), monopoly = (a + mean(cst)) / 2)",
             "# Stackelberg with equal costs:",
             "q1 <- (a - cst[1]) / (2 * b); q2 <- (a - 2 * cst[2] + cst[1]) / (4 * b)",
             "c(leader = q1, follower = q2)",
             "# the grim-trigger threshold for n symmetric firms:",
             "dstar <- (n^2) / (n^2 + 2 * n - 1)      # 9/17 at n = 2",
             "dstar"]
        stt = ["* Pure algebra, so -display- or Mata both do; the discipline is to print the",
               "* competitive and monopoly bounds alongside the equilibrium every time.",
               "mata:",
               "a = 100; b = 1; c = (20, 30); n = cols(c)",
               "q = (a :- (n + 1) * c :+ sum(c)) / (b * (n + 1))",
               "Q = sum(q); P = a - b * Q",
               "P, Q",
               "(P :- c) :* q                      // profits",
               "min(c), (a + mean(c')) / 2         // competitive and monopoly price",
               "n^2 / (n^2 + 2 * n - 1)            // critical discount factor",
               "end",
               "* An equilibrium price outside the two bounds means the reaction functions",
               "* were mis-derived; it is the cheapest check available and is worth automating."]
    elif kind in ("cooperative", "bargaining"):
        py = ["from analytics import games",
              "# a characteristic function over every coalition",
              "v = {(): 0, ('A',): 20, ('B',): 30, ('C',): 40,",
              "     ('A', 'B'): 70, ('A', 'C'): 80, ('B', 'C'): 90, ('A', 'B', 'C'): 120}",
              "s = games.shapley(['A', 'B', 'C'], values=v)",
              "print(s['values']); print(s['checks'])       # the four axioms, verified",
              "print(games.core(['A', 'B', 'C'], v)['note'])  # the core as an LP",
              "# bargaining over a set of feasible payoff pairs:",
              "b = games.nash_bargaining([0, 2, 4, 6], [8, 6, 3, 0], disagreement=(1, 1))",
              "print(b['table'])                            # Nash, egalitarian, utilitarian, KS"]
        r = ["# GameTheory and CoopGame both cover this; the arithmetic is also short by hand",
             "# install.packages('CoopGame')",
             "v <- c(20, 30, 40, 70, 80, 90, 120)      # coalitions in CoopGame's bit order",
             "CoopGame::shapleyValue(v)",
             "CoopGame::belongsToCore(v, CoopGame::shapleyValue(v))",
             "CoopGame::nucleolus(v); CoopGame::tauValue(v)",
             "# by hand, to see what the average is over:",
             "players <- c('A', 'B', 'C'); phi <- setNames(numeric(3), players)",
             "for (p in players) for (ord in combinat::permn(players)) {",
             "  i <- which(ord == p); before <- sort(ord[seq_len(i - 1)])",
             "  phi[p] <- phi[p] + (vget(c(before, p)) - vget(before)) / factorial(3)",
             "}",
             "# Nash bargaining is a one-dimensional maximisation of the product of gains:",
             "u1 <- c(0, 2, 4, 6); u2 <- c(8, 6, 3, 0); d <- c(1, 1)",
             "which.max(pmax(u1 - d[1], 0) * pmax(u2 - d[2], 0))"]
        stt = ["* Nothing official; the Shapley value is a short Mata loop over permutations",
               "* and is the one piece worth writing out, because the averaging IS the method.",
               "mata:",
               "// v indexed by coalition bitmask: v[1]=A, v[2]=B, v[3]=AB, v[4]=C, ...",
               "v = (20, 30, 70, 40, 80, 90, 120)",
               "n = 3; phi = J(1, n, 0)",
               "for (i = 1; i <= n; i++) {",
               "    for (S = 0; S < 2^n; S++) {",
               "        if (mod(floor(S / 2^(i - 1)), 2) == 0) {",
               "            s = 0",
               "            for (k = 1; k <= n; k++) s = s + mod(floor(S / 2^(k - 1)), 2)",
               "            w = factorial(s) * factorial(n - s - 1) / factorial(n)",
               "            vS = (S == 0 ? 0 : v[S]); vSi = v[S + 2^(i - 1)]",
               "            phi[i] = phi[i] + w * (vSi - vS)",
               "        }",
               "    }",
               "}",
               "phi, sum(phi)        // the sum must equal v(N): that is the efficiency axiom",
               "end",
               "* Check efficiency, symmetry, the dummy property and additivity on the output.",
               "* They characterise the Shapley value uniquely, so a failure is an error."]
    elif kind in ("repeated", "evolutionary"):
        py = ["from analytics import games",
              "A = [[3, 0], [5, 1]]; B = [[3, 5], [0, 1]]",
              'g = games.game(A, B, rows=["cooperate", "defect"], cols=["cooperate", "defect"])',
              "r = games.repeated(g, discount=0.9, punishment='grim')",
              "print(r['critical discount factor'], r['holds'], r['table'])",
              "# replicator dynamics on a symmetric game:",
              "e = games.evolutionary([[3, 0], [5, 1]],",
              "                       strategies=['cooperate', 'defect'], steps=300)",
              "print(e['final'], e['pure ESS']); print(e['trajectory'].tail())"]
        r = ["# the threshold is algebra; the dynamic is one loop. No package needed for either.",
             "A <- matrix(c(3, 0, 5, 1), 2, byrow = TRUE)",
             "coop <- A[1, 1]; dev <- A[2, 1]; pun <- A[2, 2]",
             "dstar <- (dev - coop) / (dev - pun)        # grim trigger critical factor",
             "dstar",
             "# replicator dynamics, discrete time:",
             "x <- c(0.5, 0.5); path <- matrix(x, 1)",
             "for (t in 1:300) {",
             "  f <- A %*% x; fbar <- sum(x * f)",
             "  x <- x * (1 + 0.1 * (f - fbar)); x <- pmax(x, 0) / sum(pmax(x, 0))",
             "  path <- rbind(path, as.vector(x))",
             "}",
             "tail(path, 3); matplot(path, type = 'l')",
             "# EvolutionaryGames and deSolve do the continuous-time version with phase portraits"]
        stt = ["* Mata handles both; the loop is the model, so writing it out is the point.",
               "mata:",
               "A = (3, 0 \\ 5, 1)",
               "(A[2, 1] - A[1, 1]) / (A[2, 1] - A[2, 2])     // critical discount factor",
               "x = (0.5 \\ 0.5)",
               "for (t = 1; t <= 300; t++) {",
               "    f = A * x; fbar = (x' * f)",
               "    x = x :* (1 :+ 0.1 * (f :- fbar))",
               "    x = x / sum(x)",
               "}",
               "x'",
               "end",
               "* A state the loop never leaves is a rest point, not necessarily an ESS:",
               "* stability has to be checked by perturbing it, which the loop makes easy."]
    elif kind in ("markov", "absorbing"):
        py = ["from analytics import dynamic as dy",
              "P = [[0.7, 0.2, 0.1], [0.3, 0.5, 0.2], [0.0, 0.0, 1.0]]",
              'c = dy.chain(P, states=["good", "fair", "failed"])',
              "print(dy.classify(c)['note'])                # classes, period, irreducibility",
              "print(dy.forecast(c, [1, 0, 0], steps=12)['table'])",
              "print(dy.steady_state(c)['note'])            # three routes, compared",
              "a = dy.absorbing_analysis(c)                 # N = (I - Q)^-1",
              "print(a['expected steps']); print(a['probabilities'])",
              "print(dy.first_passage(c, 'failed')['table'])"]
        r = ["# markovchain covers the whole topic and is the right tool here",
             "# install.packages('markovchain')",
             "library(markovchain)",
             "P <- matrix(c(.7,.2,.1, .3,.5,.2, 0,0,1), 3, byrow = TRUE,",
             "            dimnames = list(c('good','fair','failed'), c('good','fair','failed')))",
             "mc <- new('markovchain', transitionMatrix = P)",
             "steadyStates(mc); period(mc); is.irreducible(mc)",
             "absorbingStates(mc); communicatingClasses(mc)",
             "meanAbsorptionTime(mc); absorptionProbabilities(mc)",
             "mc^12                                  # the 12-step matrix",
             "# and the three independent routes to the stationary vector:",
             "eigen(t(P))$vectors[, 1] / sum(eigen(t(P))$vectors[, 1])",
             "expm::`%^%`(P, 500)[1, ]               # the limit of the powers",
             "Q <- rbind(t(P - diag(3)), 1); qr.solve(Q, c(0, 0, 0, 1))   # balance equations"]
        stt = ["* Stata has no Markov chain command; Mata's matrix algebra is sufficient",
               "* and the three routes to the stationary vector are three short lines.",
               "mata:",
               "P = (0.7, 0.2, 0.1 \\ 0.3, 0.5, 0.2 \\ 0, 0, 1)",
               "// rows must sum to one — check before anything else",
               "rowsum(P)'",
               "// 1. the balance equations pi P = pi with sum(pi) = 1",
               "n = rows(P)",
               "A = (P' - I(n)) \\ J(1, n, 1); b = (J(n, 1, 0) \\ 1)",
               "pi = qrsolve(A, b); pi'",
               "// 2. the left eigenvector",
               "eigensystem(P', X = ., L = .)",
               "// 3. the limit of the powers",
               "Pk = P; for (k = 1; k <= 9; k++) Pk = Pk * Pk",
               "Pk[1, ]",
               "// absorbing analysis, if the chain has absorbing states:",
               "Q = P[1..2, 1..2]; R = P[1..2, 3]",
               "N = luinv(I(2) - Q); rowsum(N)', (N * R)'",
               "end",
               "* -xtmarkov- and -mclogit- on SSC estimate transition probabilities from",
               "* panel data, which is the step before any of this when P is not given."]
    elif kind == "mdp":
        py = ["from analytics import dynamic as dy",
              "# transitions[action][from][to], rewards[action][from]",
              "T = {'repair': [[1.0, 0.0], [1.0, 0.0]], 'run': [[0.8, 0.2], [0.0, 1.0]]}",
              "R = {'repair': [-40, -40], 'run': [100, 0]}",
              "m = dy.mdp(T, R, discount=0.95, states=['working', 'broken'],",
              "           actions=['repair', 'run'])",
              "print(m['policy']); print(m['values']); print(m['table'])",
              "print(m['note'])        # value iteration, policy iteration and the LP compared"]
        r = ["# MDPtoolbox is the standard package and carries all three solvers",
             "# install.packages('MDPtoolbox')",
             "library(MDPtoolbox)",
             "P <- array(0, c(2, 2, 2))      # states x states x actions",
             "P[, , 1] <- matrix(c(1, 0, 1, 0), 2, byrow = TRUE)      # repair",
             "P[, , 2] <- matrix(c(.8, .2, 0, 1), 2, byrow = TRUE)    # run",
             "Rm <- matrix(c(-40, 100, -40, 0), 2)                    # states x actions",
             "mdp_check(P, Rm)                                        # validate first",
             "mdp_value_iteration(P, Rm, 0.95)$policy",
             "mdp_policy_iteration(P, Rm, 0.95)$policy",
             "mdp_LP(P, Rm, 0.95)$policy      # the exact route; all three should agree",
             "mdp_bellman_operator(P, Rm, 0.95, c(0, 0))   # one sweep, to see the recursion"]
        stt = ["* No Stata command solves an MDP; value iteration in Mata is a dozen lines",
               "* and is clearer than any wrapper would be.",
               "mata:",
               "// two actions, two states",
               "P1 = (1, 0 \\ 1, 0); P2 = (0.8, 0.2 \\ 0, 1)",
               "r1 = (-40 \\ -40); r2 = (100 \\ 0)",
               "g = 0.95; V = (0 \\ 0)",
               "for (k = 1; k <= 5000; k++) {",
               "    Q1 = r1 + g * P1 * V",
               "    Q2 = r2 + g * P2 * V",
               "    Vn = rowmax((Q1, Q2))",
               "    if (max(abs(Vn - V)) < 1e-12) break",
               "    V = Vn",
               "}",
               "V', k",
               "// the policy is the argmax, and the Bellman equation can be checked on it:",
               "Q1 = r1 + g * P1 * V; Q2 = r2 + g * P2 * V",
               "(Q1 :> Q2)'",
               "end",
               "* Verify the Bellman equation on the returned values rather than trusting",
               "* convergence: a mis-specified transition row converges happily to nonsense."]
    elif kind in ("dp", "replacement"):
        py = ["from analytics import dynamic as dy",
              "print(dy.knapsack_dp(values=[60, 100, 120], weights=[10, 20, 30],",
              "                     capacity=50)['note'])        # cross-checked with B&B",
              "# allocation with a non-concave return function, where marginal analysis fails:",
              "ret = [[0, 5, 9, 11], [0, 4, 9, 14], [0, 6, 8, 10]]",
              "print(dy.allocate(ret, total=3)['table'])",
              "print(dy.replacement(cost_new=12000, running=[2000, 3000, 4500, 6500],",
              "                     salvage=[8000, 6000, 4000, 2500], horizon=5)['note'])"]
        r = ["# the recursions are short enough to write; adagio and dynprog wrap the common ones",
             "v <- c(60, 100, 120); w <- c(10, 20, 30); W <- 50",
             "tab <- matrix(0, length(v) + 1, W + 1)",
             "for (i in seq_along(v)) for (c in 0:W) {",
             "  tab[i + 1, c + 1] <- tab[i, c + 1]",
             "  if (w[i] <= c) tab[i + 1, c + 1] <-",
             "    max(tab[i, c + 1], tab[i, c - w[i] + 1] + v[i])",
             "}",
             "tab[length(v) + 1, W + 1]",
             "adagio::knapsack(w, v, W)            # same answer, as a check",
             "# equipment replacement, backwards over the horizon:",
             "# V[t, a] = min(keep: run[a] + V[t+1, a+1], replace: cost - salvage[a] + V[t+1, 1])",
             "# lpSolve::lp with binary variables gives an independent route and should agree"]
        stt = ["* Mata for the recursion; -knapsack- exists on SSC but writing the table once",
               "* is the better way to see why the method is pseudo-polynomial.",
               "mata:",
               "v = (60, 100, 120); w = (10, 20, 30); W = 50",
               "n = cols(v); tab = J(n + 1, W + 1, 0)",
               "for (i = 1; i <= n; i++) {",
               "    for (c = 0; c <= W; c++) {",
               "        tab[i + 1, c + 1] = tab[i, c + 1]",
               "        if (w[i] <= c)",
               "            tab[i + 1, c + 1] = max((tab[i, c + 1],",
               "                                     tab[i, c - w[i] + 1] + v[i]))",
               "    }",
               "}",
               "tab[n + 1, W + 1]",
               "// back-trace to recover which items were taken:",
               "c = W; chosen = J(1, 0, .)",
               "for (i = n; i >= 1; i--) {",
               "    if (tab[i + 1, c + 1] != tab[i, c + 1]) {",
               "        chosen = (chosen, i); c = c - w[i]",
               "    }",
               "}",
               "chosen",
               "end",
               "* The table's size is capacity x items, so it grows with the numeric value",
               "* of the capacity. Scaling the weights to the gcd first often shrinks it."]
    else:  # stochastic programming
        py = ["from analytics import dynamic as dy",
              "# first stage: three crops, 500 acres; second stage: buy and sell per scenario",
              "def scen(mult, name, p=1/3):",
              "    yw, yc, yb = 2.5 * mult, 3.0 * mult, 20.0 * mult",
              "    return {'name': name, 'probability': p,",
              "            'c2': [170, -238, 150, -210, 36, 10],",
              "            'A2': [[-yw, 0, 0], [0, -yc, 0], [0, 0, -yb], [0, 0, 0]],",
              "            'B2': [[1, -1, 0, 0, 0, 0], [0, 0, 1, -1, 0, 0],",
              "                   [0, 0, 0, 0, 1, 1], [0, 0, 0, 0, 1, 0]],",
              "            'b2': [-200, -240, 0, 6000]}",
              "r = dy.two_stage(c1=[-150, -230, -260], A1=[[1, 1, 1]], b1=[500],",
              "                 scenarios=[scen(1.2, 'good'), scen(1.0, 'average'),",
              "                            scen(0.8, 'poor')],",
              "                 names1=['wheat', 'corn', 'beet'], sense='max')",
              "print(r['summary'])      # value, wait-and-see, EEV, EVPI, VSS",
              "print(r['table'])        # the stochastic plan beside the average-scenario plan"]
        r = ["# the deterministic equivalent is just a bigger LP, so lpSolve is enough;",
             "# ROI and CVXR scale better, and the scenario bookkeeping is the real work",
             "library(lpSolve)",
             "# variables: x1 x2 x3  then (sell/buy per scenario) x 3 scenarios",
             "# objective: -150 x1 - 230 x2 - 260 x3 + sum_s p_s * c2' y_s   (maximise)",
             "mult <- c(1.2, 1.0, 0.8); p <- rep(1/3, 3)",
             "obj <- c(-150, -230, -260, rep(p, each = 6) * rep(c(170, -238, 150, -210, 36, 10), 3))",
             "# build the constraint rows: land, then four rows per scenario",
             "# ... assemble A, dir, rhs, then:",
             "# lp('max', obj, A, dir, rhs)$solution[1:3]",
             "# EVPI: solve each scenario alone with probability 1 and average the values",
             "# VSS: solve at the mean scenario, FIX x at that plan, re-solve all scenarios",
             "# both must come out non-negative, which is the check on the assembly"]
        stt = ["* Stata is not a natural home for stochastic programming; the deterministic",
               "* equivalent can be built in Mata's LinearProgram() but the scenario",
               "* bookkeeping is error-prone and Python or GAMS is the honest recommendation.",
               "mata:",
               "// first stage x (3), second stage y (6) per scenario (3)  => 21 variables",
               "// the objective weights the recourse blocks by their probabilities:",
               "c1 = (-150, -230, -260); c2 = (170, -238, 150, -210, 36, 10)",
               "p = (1/3, 1/3, 1/3)",
               "obj = c1",
               "for (s = 1; s <= 3; s++) obj = (obj, p[s] * c2)",
               "// assemble the land row and four technology rows per scenario, then:",
               "// S = LinearProgram(); S.setMaxOrMin(\"max\"); S.setCoefficients(obj); ...",
               "end",
               "* Whatever the tool, report EVPI and VSS. A stochastic programme presented",
               "* without VSS has not shown that it was needed."]
    return {"Python": "\n".join(py), "R": "\n".join(r), "Stata": "\n".join(stt)}
