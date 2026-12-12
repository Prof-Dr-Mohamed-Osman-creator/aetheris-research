# ==========================================
# Aetheris Research - v2.0.8 methodology, references and code for metaheuristics
# ==========================================
"""Reporting for metaheuristics, evolutionary search and multi-objective optimisation."""
from __future__ import annotations

import numpy as np

REFS = {
    # ------------------------------------------------------------- the foundations
    "holland": "Holland, J. H. (1975). Adaptation in Natural and Artificial Systems. University "
               "of Michigan Press.",
    "goldberg": "Goldberg, D. E. (1989). Genetic Algorithms in Search, Optimization and Machine "
                "Learning. Addison-Wesley.",
    "kirkpatrick": "Kirkpatrick, S., Gelatt, C. D. & Vecchi, M. P. (1983). Optimization by "
                   "simulated annealing. Science, 220(4598), 671–680.",
    "metropolis": "Metropolis, N., Rosenbluth, A. W., Rosenbluth, M. N., Teller, A. H. & "
                  "Teller, E. (1953). Equation of state calculations by fast computing machines. "
                  "Journal of Chemical Physics, 21(6), 1087–1092.",
    "glover": "Glover, F. (1989). Tabu search — part I. ORSA Journal on Computing, 1(3), "
              "190–206.",
    "glover_laguna": "Glover, F. & Laguna, M. (1997). Tabu Search. Kluwer.",
    "dorigo": "Dorigo, M., Maniezzo, V. & Colorni, A. (1996). Ant system: optimization by a "
              "colony of cooperating agents. IEEE Transactions on Systems, Man, and Cybernetics "
              "B, 26(1), 29–41.",
    "dorigo_stutzle": "Dorigo, M. & Stützle, T. (2004). Ant Colony Optimization. MIT Press.",
    "kennedy_eberhart": "Kennedy, J. & Eberhart, R. (1995). Particle swarm optimization. "
                        "Proceedings of IEEE ICNN, 4, 1942–1948.",
    "clerc_kennedy": "Clerc, M. & Kennedy, J. (2002). The particle swarm — explosion, stability, "
                     "and convergence in a multidimensional complex space. IEEE Transactions on "
                     "Evolutionary Computation, 6(1), 58–73.",
    "storn_price": "Storn, R. & Price, K. (1997). Differential evolution — a simple and efficient "
                   "heuristic for global optimization over continuous spaces. Journal of Global "
                   "Optimization, 11(4), 341–359.",
    "price_storn": "Price, K., Storn, R. & Lampinen, J. (2005). Differential Evolution: A "
                   "Practical Approach to Global Optimization. Springer.",
    "karaboga": "Karaboga, D. & Basturk, B. (2007). A powerful and efficient algorithm for "
                "numerical function optimization: artificial bee colony. Journal of Global "
                "Optimization, 39(3), 459–471.",
    "mirjalili": "Mirjalili, S., Mirjalili, S. M. & Lewis, A. (2014). Grey wolf optimizer. "
                 "Advances in Engineering Software, 69, 46–61.",
    "lourenco": "Lourenço, H. R., Martin, O. C. & Stützle, T. (2019). Iterated local search: "
                "framework and applications. In Handbook of Metaheuristics (3rd ed.). Springer.",
    "mladenovic": "Mladenović, N. & Hansen, P. (1997). Variable neighborhood search. Computers & "
                  "Operations Research, 24(11), 1097–1100.",
    "blum_roli": "Blum, C. & Roli, A. (2003). Metaheuristics in combinatorial optimization. ACM "
                 "Computing Surveys, 35(3), 268–308.",
    # ------------------------------------------------------------- the honest-reporting literature
    "wolpert_macready": "Wolpert, D. H. & Macready, W. G. (1997). No free lunch theorems for "
                        "optimization. IEEE Transactions on Evolutionary Computation, 1(1), "
                        "67–82.",
    "hooker": "Hooker, J. N. (1995). Testing heuristics: we have it all wrong. Journal of "
              "Heuristics, 1(1), 33–42.",
    "barr": "Barr, R. S., Golden, B. L., Kelly, J. P., Resende, M. G. C. & Stewart, W. R. "
            "(1995). Designing and reporting on computational experiments with heuristic "
            "methods. Journal of Heuristics, 1(1), 9–32.",
    "johnson": "Johnson, D. S. (2002). A theoretician's guide to the experimental analysis of "
               "algorithms. In Data Structures, Near Neighbor Searches, and Methodology. AMS.",
    "sorensen": "Sörensen, K. (2015). Metaheuristics — the metaphor exposed. International "
                "Transactions in Operational Research, 22(1), 3–18.",
    "derrac": "Derrac, J., García, S., Molina, D. & Herrera, F. (2011). A practical tutorial on "
              "the use of nonparametric statistical tests as a methodology for comparing "
              "evolutionary and swarm intelligence algorithms. Swarm and Evolutionary "
              "Computation, 1(1), 3–18.",
    "eiben_smit": "Eiben, A. E. & Smit, S. K. (2011). Parameter tuning for configuring and "
                  "analyzing evolutionary algorithms. Swarm and Evolutionary Computation, 1(1), "
                  "19–31.",
    "bartz": "Bartz-Beielstein, T., Lasarczyk, C. & Preuss, M. (2005). Sequential parameter "
             "optimization. Proceedings of IEEE CEC, 773–780.",
    # ------------------------------------------------------------- benchmarks
    "jamil_yang": "Jamil, M. & Yang, X.-S. (2013). A literature survey of benchmark functions "
                  "for global optimisation problems. International Journal of Mathematical "
                  "Modelling and Numerical Optimisation, 4(2), 150–194.",
    "whitley": "Whitley, D., Rana, S., Dzubera, J. & Mathias, K. E. (1996). Evaluating "
               "evolutionary algorithms. Artificial Intelligence, 85(1–2), 245–276.",
    "hansen_coco": "Hansen, N., Auger, A., Ros, R., Finck, S. & Pošík, P. (2010). Comparing "
                   "results of 31 algorithms from the black-box optimization benchmarking "
                   "BBOB-2009. Proceedings of GECCO, 1689–1696.",
    # ------------------------------------------------------------- multi-objective
    "deb_nsga2": "Deb, K., Pratap, A., Agarwal, S. & Meyarivan, T. (2002). A fast and elitist "
                 "multiobjective genetic algorithm: NSGA-II. IEEE Transactions on Evolutionary "
                 "Computation, 6(2), 182–197.",
    "deb_sbx": "Deb, K. & Agrawal, R. B. (1995). Simulated binary crossover for continuous "
               "search space. Complex Systems, 9(2), 115–148.",
    "deb_book": "Deb, K. (2001). Multi-Objective Optimization Using Evolutionary Algorithms. "
                "Wiley.",
    "zitzler_zdt": "Zitzler, E., Deb, K. & Thiele, L. (2000). Comparison of multiobjective "
                   "evolutionary algorithms: empirical results. Evolutionary Computation, 8(2), "
                   "173–195.",
    "deb_dtlz": "Deb, K., Thiele, L., Laumanns, M. & Zitzler, E. (2005). Scalable test problems "
                "for evolutionary multiobjective optimization. In Evolutionary Multiobjective "
                "Optimization. Springer.",
    "zitzler_indicators": "Zitzler, E., Thiele, L., Laumanns, M., Fonseca, C. M. & da Fonseca, "
                          "V. G. (2003). Performance assessment of multiobjective optimizers: an "
                          "analysis and review. IEEE Transactions on Evolutionary Computation, "
                          "7(2), 117–132.",
    "coello": "Coello Coello, C. A., Lamont, G. B. & Van Veldhuizen, D. A. (2007). Evolutionary "
              "Algorithms for Solving Multi-Objective Problems (2nd ed.). Springer.",
    "ishibuchi": "Ishibuchi, H., Masuda, H., Tanigaki, Y. & Nojima, Y. (2015). Modified distance "
                 "calculation in generational distance and inverted generational distance. "
                 "Proceedings of EMO, 110–125.",
    "fonseca_hv": "Fonseca, C. M., Paquete, L. & López-Ibáñez, M. (2006). An improved "
                  "dimension-sweep algorithm for the hypervolume indicator. Proceedings of IEEE "
                  "CEC, 1157–1163.",
    # ------------------------------------------------------------- applications
    "hazell_norton": "Hazell, P. B. R. & Norton, R. D. (1986). Mathematical Programming for "
                     "Economic Analysis in Agriculture. Macmillan.",
    "sarker": "Sarker, R. & Ray, T. (2009). An improved evolutionary algorithm for solving "
              "multi-objective crop planning models. Computers and Electronics in Agriculture, "
              "68(2), 191–199.",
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
    return f"{v:,.0f}" if abs(v) >= 1000 or (abs(v - round(v)) < 1e-9 and abs(v) >= 1) \
        else f"{v:,.5g}"


def methodology(topic: str, lang: str = "en", **kw) -> tuple[str, list]:
    """The methodology paragraph and its references, in English or Arabic."""
    lang = "ar" if str(lang).lower().startswith("ar") else "en"
    return {"single": _single, "compare": _cmp, "tune": _tune, "combinatorial": _comb,
            "nsga2": _nsga, "front": _front, "bench": _bench}[topic](lang, **kw)


# =========================================================================== benchmark suite
def _bench(lang, n=0, worst=float("nan"), **kw):
    r = [REFS["jamil_yang"], REFS["whitley"], REFS["hansen_coco"], REFS["hooker"],
         REFS["sorensen"]]
    if lang == "ar":
        return (f"تُقاس الخوارزميات على دوالّ مرجعية ذات حدٍّ أدنى معلومٍ تحليلياً — الكرة، "
                f"روزنبروك، راستريجين، أكلي، غريوانك، شفيل، ستيبلينسكي-تانغ — وهي مجموعة قياسية "
                f"في أدبيات التحسين العالمي (Jamil & Yang, 2013؛ Whitley et al., 1996). وفائدتها "
                f"أن المسافة إلى الحلّ الأمثل تصبح **قياساً** لا تقديراً: نعرف القيمة الدنيا "
                f"وموضعها، فنعرف بالضبط كم بَعُدَت الخوارزمية. وقد تحقّقنا أولاً من المجموعة "
                f"نفسها بتقييم كلّ دالّة عند الموضع الأمثل المُعلَن ومقارنة الناتج بالقيمة "
                f"المُعلَنة، فتطابقا في {_n(n)} دالّة بأسوأ فارق {_n(worst)} — وهذا شرطٌ لازم: "
                f"مجموعةٌ مرجعية خاطئةٌ تُنتج جدولاً كاملاً من الأرقام الخاطئة دون أيّ إشارةٍ "
                f"إلى الخطأ. وتختلف الدوالّ في ما تختبره: الكرة أحاديةُ القمة وقابلةٌ للفصل "
                f"فتقيس سرعة التقارب وحدها، وراستريجين وشفيل متعدّدتا القمم بشدّة فتقيسان "
                f"الهروب من الدنيا المحلّية، وروزنبروك وادٍ ضيّق منحنٍ فيقيس القدرة على اتّباع "
                f"اتجاهٍ متغيّر، وغريوانك يتبدّل سلوكها مع البُعد. ولا يُعمَّم تفوّقٌ على دالّةٍ "
                f"إلى تفوّقٍ عامّ: مبرهنة انعدام الغداء المجاني (Wolpert & Macready, 1997) "
                f"تَقضي بأن المتوسّط على كلّ الدوالّ الممكنة واحدٌ لكلّ الخوارزميات، فالسؤال "
                f"الصحيح هو «أيّها أفضل على هذا النوع من المسائل» لا «أيّها الأفضل».",
                r + [REFS["wolpert_macready"]])
    return (f"Algorithms are measured on benchmark functions with analytically known optima — "
            f"sphere, Rosenbrock, Rastrigin, Ackley, Griewank, Schwefel, Styblinski-Tang — the "
            f"standard set in the global-optimisation literature (Jamil & Yang, 2013; Whitley et "
            f"al., 1996). Their value is that the distance to the optimum becomes a "
            f"**measurement** rather than an estimate: the minimum and its location are known, so "
            f"how far an algorithm finished is known exactly. The suite itself was verified first, "
            f"by evaluating each function at its stated argmin and comparing with its stated "
            f"optimum: {_n(n)} functions agreed, worst discrepancy {_n(worst)}. That check is not "
            f"optional — a wrong reference value produces a whole table of wrong numbers with "
            f"nothing to signal it. The functions test different things: the sphere is unimodal "
            f"and separable and so measures convergence speed alone; Rastrigin and Schwefel are "
            f"strongly multimodal and measure escape from local minima; Rosenbrock is a narrow "
            f"curved valley and measures the ability to follow a turning direction; Griewank "
            f"changes character with dimension. Success on one function is not generalised to "
            f"success overall: the no-free-lunch theorem (Wolpert & Macready, 1997) gives every "
            f"algorithm the same average over all possible functions, so the answerable question "
            f"is which performs better on this class of problem, not which is best.",
            r + [REFS["wolpert_macready"]])


# =========================================================================== a single algorithm
_ALG_AR = {
    "genetic": ("الخوارزمية الجينية", "Holland, 1975؛ Goldberg, 1989",
                "تُمثّل الحلول كأفراد، وتُنتَخب بمسابقةٍ ثنائية، وتُهجَّن بالمزج، وتُطفَّر "
                "بضجيجٍ غاوسي، مع إبقاء النخبة"),
    "differential": ("التطوّر التفاضلي", "Storn & Price, 1997",
                     "يُولّد المتّجه التجريبي بإضافة فارقٍ موزونٍ بين عضوين إلى عضوٍ ثالث، ثم "
                     "يُهجَّن ثنائياً ويُستبدل فقط إن تحسّن"),
    "swarm": ("سرب الجزيئات", "Kennedy & Eberhart, 1995؛ Clerc & Kennedy, 2002",
              "تتحرّك كلّ جزيئة بسرعةٍ تجذبها إلى أفضل موضعٍ عرفته وأفضل موضعٍ عرفه السرب، "
              "بمعاملات انقباضٍ تضمن الاستقرار"),
    "annealing": ("التصليد المحاكى", "Kirkpatrick et al., 1983؛ Metropolis et al., 1953",
                  "يَقبل الحلّ الأسوأ باحتمالٍ exp(−Δ/T) مع تبريدٍ تدريجي، فيستكشف أولاً "
                  "ويَستغلّ أخيراً"),
    "bee_colony": ("مستعمرة النحل الاصطناعية", "Karaboga & Basturk, 2007",
                   "نحلاتٌ عاملة ومُراقِبة وكشّافة، مع التخلّي عن المصدر الذي لم يتحسّن"),
    "grey_wolf": ("مُحسِّن الذئب الرمادي", "Mirjalili et al., 2014",
                  "تُحاط الفريسة بثلاثة قادةٍ مع تقليص معامل الإحاطة خطّياً"),
    "local_search": ("البحث المحلّي المُكرَّر / بحث الجوار المتغيّر",
                     "Lourenço et al., 2019؛ Mladenović & Hansen, 1997",
                     "ينزل إلى دنيا محلّية ثم يَرتجّ منها ويعيد النزول، فيُفلت من المصيدة دون "
                     "أن يفقد ما اكتسب"),
}
_ALG_EN = {
    "genetic": ("the genetic algorithm", "Holland, 1975; Goldberg, 1989",
                "solutions are individuals, selected by binary tournament, recombined by blend "
                "crossover and perturbed by Gaussian mutation, with elitism"),
    "differential": ("differential evolution", "Storn & Price, 1997",
                     "a trial vector is formed by adding a weighted difference of two members to "
                     "a third, crossed binomially, and accepted only if it improves"),
    "swarm": ("particle swarm optimisation", "Kennedy & Eberhart, 1995; Clerc & Kennedy, 2002",
              "each particle carries a velocity pulled toward its own best position and the "
              "swarm's, with constriction coefficients that guarantee stability"),
    "annealing": ("simulated annealing", "Kirkpatrick et al., 1983; Metropolis et al., 1953",
                  "a worse solution is accepted with probability exp(−Δ/T) under a cooling "
                  "schedule, so the search explores early and exploits late"),
    "bee_colony": ("the artificial bee colony", "Karaboga & Basturk, 2007",
                   "employed, onlooker and scout bees, with abandonment of a source that stops "
                   "improving"),
    "grey_wolf": ("the grey wolf optimiser", "Mirjalili et al., 2014",
                  "the prey is encircled by three leaders with a linearly shrinking coefficient"),
    "local_search": ("iterated local search / variable neighbourhood search",
                     "Lourenço et al., 2019; Mladenović & Hansen, 1997",
                     "descend to a local minimum, perturb, and descend again — escaping the trap "
                     "without discarding what was gained"),
}
_ALG_REF = {"genetic": ["holland", "goldberg"], "differential": ["storn_price", "price_storn"],
            "swarm": ["kennedy_eberhart", "clerc_kennedy"],
            "annealing": ["kirkpatrick", "metropolis"], "bee_colony": ["karaboga"],
            "grey_wolf": ["mirjalili"], "local_search": ["lourenco", "mladenovic"]}


def _single(lang, algorithm="differential", problem="", runs=0, evals=0, best=float("nan"),
            median=float("nan"), worst=float("nan"), sd=float("nan"), hit=float("nan"),
            optimum=None, **kw):
    key = str(algorithm).lower()
    r = [REFS[k] for k in _ALG_REF.get(key, ["blum_roli"])] + \
        [REFS["barr"], REFS["hooker"], REFS["johnson"]]
    spread = (worst - best) if (np.isfinite(worst) and np.isfinite(best)) else np.nan
    if lang == "ar":
        name, cite, how = _ALG_AR.get(key, (key, "", ""))
        txt = (f"حُلّت المسألة ({problem}) بـ{name} ({cite})، حيث {how}. ونُفِّذت الخوارزمية "
               f"{_n(runs)} مرّةً ببذورٍ مختلفة وميزانيةٍ قدرها {_n(evals)} تقييمَ دالّة لكلّ "
               f"تشغيل. وعدد التقييمات — لا عدد التكرارات — هو وحدة القياس هنا، لأن تكراراً "
               f"واحداً لخوارزميةٍ ذات مجتمعٍ يساوي حجم المجتمع من التقييمات بينما تكرار "
               f"التصليد المحاكى تقييمٌ واحد، فجدولٌ يقول «٥٠٠ تكرار لكلٍّ» يكون قد منح "
               f"خوارزمية المجتمع مئة ضعف العمل (Barr et al., 1995؛ Johnson, 2002).\n\n"
               f"والمُبلَّغ هو التوزيع كاملاً لا أفضل تشغيل: الأفضل {_n(best)}، والوسيط "
               f"{_n(median)}، والأسوأ {_n(worst)}، والانحراف المعياري {_n(sd)}")
        if np.isfinite(hit):
            txt += f"، ونسبة التشغيلات التي بلغت الحلّ الأمثل {hit:.0%}"
        txt += (". والسبب في ذلك أن هذه الخوارزميات عشوائية، فأفضل تشغيلٍ من عشرة إحصاءةٌ "
                "للحظّ بقدر ما هو إحصاءةٌ للخوارزمية، والإبلاغ عنه وحده هو الخطأ الأشيع في هذا "
                "الأدب (Hooker, 1995؛ Sörensen, 2015)")
        if np.isfinite(spread) and np.isfinite(best) and spread > 1e-12:
            txt += (f". وهنا يفوق الأسوأُ الأفضلَ بـ{_n(spread)}، وهو مقدار ما كان سيُبالَغ "
                    f"فيه لو أُبلغ عن الأفضل وحده")
        txt += "."
        return txt, r + [REFS["sorensen"]]
    name, cite, how = _ALG_EN.get(key, (key, "", ""))
    txt = (f"The problem ({problem}) was solved with {name} ({cite}), in which {how}. The "
           f"algorithm was run {_n(runs)} times from different seeds under a budget of "
           f"{_n(evals)} function evaluations per run. Evaluations, not iterations, are the unit "
           f"of account: one iteration of a population method costs the population size in "
           f"evaluations while one iteration of simulated annealing costs a single evaluation, so "
           f"a table reporting \"500 iterations each\" has quietly given the population method a "
           f"hundred times the work (Barr et al., 1995; Johnson, 2002).\n\n"
           f"The whole distribution is reported rather than the best run: best {_n(best)}, median "
           f"{_n(median)}, worst {_n(worst)}, standard deviation {_n(sd)}")
    if np.isfinite(hit):
        txt += f", with {hit:.0%} of runs reaching the optimum"
    txt += (". These algorithms are stochastic, so the best of ten runs is as much a statistic "
            "about luck as about the method, and reporting it alone is the commonest fault in "
            "this literature (Hooker, 1995; Sörensen, 2015)")
    if np.isfinite(spread) and np.isfinite(best) and spread > 1e-12:
        txt += (f". Here the worst run exceeds the best by {_n(spread)}, which is the margin by "
                f"which a best-only report would have overstated the method")
    txt += "."
    return txt, r + [REFS["sorensen"]]


# =========================================================================== comparison
def _cmp(lang, algorithms=0, problems=0, runs=0, evals=0, winner="", winners=0, **kw):
    r = [REFS["wolpert_macready"], REFS["derrac"], REFS["barr"], REFS["johnson"],
         REFS["sorensen"], REFS["blum_roli"]]
    if lang == "ar":
        txt = (f"قُورنت {_n(algorithms)} خوارزميات على {_n(problems)} مسائل، بـ{_n(runs)} "
               f"تشغيلاتٍ لكلّ تركيبةٍ وميزانيةٍ واحدةٍ قدرها {_n(evals)} تقييمَ دالّة للجميع. "
               f"وتساوي الميزانية بالتقييمات هو ما يجعل المقارنة مقارنةً: بغيره يكون الجدول "
               f"قياساً لما مُنح لكلّ خوارزمية لا لما فعلته (Barr et al., 1995).\n\n"
               f"والمُبلَّغ هو الرُّتبة المتوسّطة على المسائل لا القيمة المتوسّطة، لأن القيم "
               f"على دوالٍّ مختلفة ليست على مقياسٍ واحد فمتوسّطها تهيمن عليه الدالّة الأكبر "
               f"مقياساً وحدها؛ والرُّتب هي ما تُبنى عليه الاختبارات اللامَعلَمية المعتادة في "
               f"هذا الباب (فريدمان ثم اختبارات ما بعدية — Derrac et al., 2011). ")
        if winners and int(winners) > 1:
            txt += (f"وقد تصدّرت {_n(winners)} خوارزمياتٍ مختلفة مسألةً واحدةً على الأقلّ، وهذا "
                    f"هو انعدام الغداء المجاني مقيساً لا مُستشهَداً به: لا توجد خوارزميةٌ أفضل، "
                    f"بل خوارزميةٌ أفضل لهذه المسألة. ")
        elif winner:
            txt += f"وتصدّرت {winner} الرُّتبةَ المتوسّطة. "
        txt += ("ويبقى هذا التصدّر مشروطاً بهذه المسائل وهذه الميزانية ومُعامِلات هذه "
                "الخوارزميات، ولا يُنقَل إلى مسألةٍ لم تُجرَّب.")
        return txt, r
    txt = (f"{_n(algorithms)} algorithms were compared on {_n(problems)} problems, with "
           f"{_n(runs)} runs per combination and a single budget of {_n(evals)} function "
           f"evaluations for all of them. Equalising the budget in evaluations is what makes the "
           f"comparison a comparison: without it the table measures what each algorithm was "
           f"given rather than what it did (Barr et al., 1995).\n\n"
           f"Mean rank across problems is reported rather than mean objective, because values on "
           f"different functions are not on a common scale and their average is dominated by "
           f"whichever function happens to be largest; ranks are also the basis of the "
           f"nonparametric tests standard in this area (Friedman followed by post-hoc tests — "
           f"Derrac et al., 2011). ")
    if winners and int(winners) > 1:
        txt += (f"{_n(winners)} different algorithms took first place on at least one problem, "
                f"which is the no-free-lunch result measured rather than cited: there is no best "
                f"algorithm, only an algorithm that is better for this problem. ")
    elif winner:
        txt += f"{winner} took the best mean rank. "
    txt += ("That ranking is conditional on these problems, this budget and these parameter "
            "settings, and does not transfer to a problem that was not run.")
    return txt, r


# =========================================================================== tuning
def _tune(lang, parameter="", values=0, reps=0, best="", spread=float("nan"), **kw):
    r = [REFS["eiben_smit"], REFS["bartz"], REFS["barr"], REFS["derrac"]]
    if lang == "ar":
        txt = (f"فُحِص المُعامِل ({parameter}) على {_n(values)} قيمٍ بـ{_n(reps)} تكراراتٍ لكلّ "
               f"قيمة، بميزانيةٍ واحدة. والتكرار ضروري لأن فارقاً بين قيمتين أصغر من تشتّت "
               f"التشغيلات ليس فارقاً (Eiben & Smit, 2011؛ Bartz-Beielstein et al., 2005)")
        if best:
            txt += f". وأفضل قيمةٍ بالوسيط هي {best}"
        if np.isfinite(spread):
            txt += (f"، والمدى بين أفضل قيمةٍ وأسوأها {_n(spread)} — فإن كان هذا المدى في حدود "
                    f"الانحراف المعياري للتشغيلات فالمُعامِل غير حسّاسٍ على هذا المدى، وهذه "
                    f"نتيجةٌ نافعةٌ لا نتيجةٌ فاشلة")
        txt += (". ويُحذَّر من أن الضبط على المسألة نفسها التي سيُبلَّغ عنها هو ملاءمةٌ "
                "زائدة: المُعامِل المضبوط هنا يُنقل إلى مسائل أخرى بحذر، أو يُضبط على مجموعةٍ "
                "تدريبية ويُبلَّغ عنه على أخرى.")
        return txt, r
    txt = (f"The parameter ({parameter}) was swept over {_n(values)} values with {_n(reps)} "
           f"replications each, under one budget. Replication is necessary because a difference "
           f"between two settings smaller than the run-to-run spread is not a difference (Eiben & "
           f"Smit, 2011; Bartz-Beielstein et al., 2005)")
    if best:
        txt += f". The best setting by median is {best}"
    if np.isfinite(spread):
        txt += (f", and the range between best and worst setting is {_n(spread)} — if that range "
                f"is within the run-to-run standard deviation the parameter is insensitive over "
                f"this interval, which is a useful finding rather than a failed one")
    txt += (". A caution: tuning on the same problem that will be reported is overfitting. A "
            "setting tuned here should transfer to other problems with care, or be tuned on a "
            "training set and reported on a held-out one.")
    return txt, r


# =========================================================================== combinatorial
def _comb(lang, kind="ant", n=0, cases=0, optimal=0, gap=float("nan"), **kw):
    r = [REFS["dorigo"], REFS["dorigo_stutzle"], REFS["glover"], REFS["glover_laguna"],
         REFS["blum_roli"], REFS["barr"]]
    label_ar = {"ant": "مستعمرة النمل", "tabu": "البحث المحرّم",
                "knapsack": "الخوارزمية الجينية الثنائية"}.get(kind, kind)
    label_en = {"ant": "ant colony optimisation", "tabu": "tabu search",
                "knapsack": "a binary genetic algorithm"}.get(kind, kind)
    exact_ar = "هِلد-كارپ" if kind in ("ant", "tabu") else "البرمجة الديناميكية"
    exact_en = "Held–Karp" if kind in ("ant", "tabu") else "dynamic programming"
    if lang == "ar":
        txt = (f"حُلّت المسألة التوافقية بـ{label_ar}، ثم — وهذا هو جوهر التحقّق — قُورن ناتجها "
               f"بالحلّ الأمثل **المُبرهَن** المحسوب بـ{exact_en if False else exact_ar} على "
               f"حالاتٍ صغيرةٍ بما يكفي لحلّها بالضبط (n ≤ {_n(n)}). فبلغت الخوارزمية الحلّ "
               f"الأمثل في {_n(optimal)} من {_n(cases)} حالة")
        if np.isfinite(gap):
            txt += f"، وأسوأ فجوةٍ {gap:.2%}"
        txt += (". وهذه هي الطريقة الوحيدة لمعرفة جودة خوارزميةٍ تقريبية: على المسائل الكبيرة "
                "لا يُعرف الحلّ الأمثل، فتُعاير الخوارزمية على ما يُعرف ثم تُستخدم على ما لا "
                "يُعرف (Johnson, 2002؛ Barr et al., 1995). وفجوةٌ سالبةٌ عن حلٍّ مُبرهَنٍ "
                "تعني خطأً في أحد الطرفين، فهي تُفحَص ولا تُبلَّغ كنجاح.")
        return txt, r + [REFS["johnson"]]
    txt = (f"The combinatorial problem was solved with {label_en}, and then — this is the point "
           f"of the exercise — its answer was compared with the **proven** optimum computed by "
           f"{exact_en} on instances small enough to solve exactly (n ≤ {_n(n)}). The heuristic "
           f"reached the optimum in {_n(optimal)} of {_n(cases)} cases")
    if np.isfinite(gap):
        txt += f", with a worst gap of {gap:.2%}"
    txt += (". This is the only way to know how good an approximate algorithm is: on large "
            "instances the optimum is unknown, so the heuristic is calibrated against what is "
            "known and then used on what is not (Johnson, 2002; Barr et al., 1995). A negative "
            "gap against a proven optimum means one of the two is wrong, so it is investigated "
            "rather than reported as a success.")
    return txt, r + [REFS["johnson"]]


# =========================================================================== NSGA-II
def _nsga(lang, problem="", pop=0, generations=0, evals=0, size=0, **kw):
    r = [REFS["deb_nsga2"], REFS["deb_sbx"], REFS["deb_book"], REFS["zitzler_zdt"],
         REFS["coello"]]
    if lang == "ar":
        return (f"حُلّت المسألة متعدّدة الأهداف ({problem}) بـNSGA-II (Deb et al., 2002) "
                f"بمجتمعٍ {_n(pop)} على {_n(generations)} جيلاً، أي {_n(evals)} تقييمَ دالّة، "
                f"فنتجت جبهةٌ تقريبيةٌ من {_n(size)} حلٍّ غير مُهيمَنٍ عليه.\n\n"
                f"وتعمل الخوارزمية بثلاثة مكوّنات: الترتيب السريع غير المُهيمَن عليه الذي يُقسّم "
                f"المجتمع إلى جبهاتٍ متتابعة؛ ومسافة الازدحام التي تُفاضل داخل الجبهة الواحدة "
                f"لصالح الحلّ الأقلّ تجاوراً فتحفظ الانتشار؛ والنُّخبوية بدمج الآباء والأبناء "
                f"في حوضٍ واحدٍ قبل الانتخاب فلا يُفقد حلٌّ غير مُهيمَنٍ عليه أبداً. والتهجين "
                f"بـSBX والتطفير متعدّد الحدود كما نشرهما Deb & Agrawal (1995) — لكلّ متغيّرٍ "
                f"باحتمال ½ لا لكلّ المتغيّرات مجتمعةً، وهو تفصيلٌ يُغيّر سلوك المُشغِّل.\n\n"
                f"والمُهمّ أن الناتج ليس حلّاً واحداً بل مجموعةُ مقايضاتٍ لا يمكن ترجيح بعضها "
                f"على بعضٍ دون حكمٍ خارج النموذج: اختيار نقطةٍ من الجبهة قرارُ صاحب القرار لا "
                f"قرارُ الخوارزمية.",
                r)
    return (f"The multi-objective problem ({problem}) was solved with NSGA-II (Deb et al., 2002) "
            f"using a population of {_n(pop)} over {_n(generations)} generations, i.e. "
            f"{_n(evals)} function evaluations, producing an approximation front of {_n(size)} "
            f"non-dominated solutions.\n\n"
            f"The algorithm rests on three components: the fast non-dominated sort, which splits "
            f"the population into successive fronts; crowding distance, which discriminates "
            f"within a front in favour of the least crowded solution and so preserves spread; and "
            f"elitism by pooling parents with offspring before selection, so a non-dominated "
            f"solution is never lost. Recombination is SBX and mutation polynomial, as Deb & "
            f"Agrawal (1995) published them — applied per variable with probability one half "
            f"rather than to all variables at once, a detail that changes the operator's "
            f"behaviour.\n\n"
            f"What matters in the output is that it is not one solution but a set of trade-offs, "
            f"none of which can be preferred over another without a judgement from outside the "
            f"model: choosing a point on the front is the decision-maker's act, not the "
            f"algorithm's.",
            r)


# =========================================================================== front quality
def _front(lang, igd=float("nan"), floor=float("nan"), ratio=float("nan"),
           hv=float("nan"), spread=float("nan"), still=float("nan"), pop=0, **kw):
    r = [REFS["zitzler_indicators"], REFS["ishibuchi"], REFS["fonseca_hv"], REFS["deb_book"],
         REFS["coello"]]
    if lang == "ar":
        txt = (f"قُيّمت جودة الجبهة بثلاثة مؤشّرات. المسافة الجيلية المعكوسة (IGD) تُقاس من "
               f"الجبهة الحقيقية إلى التقريب — وهذا الاتجاه هو الذي يُعاقب نقص التغطية، وهو "
               f"العيب الذي لا تُظهره صورة الجبهة؛ فثلاث نقاطٍ على الجبهة تماماً تبدو ممتازةً "
               f"في الاتجاه المعاكس وسيّئةً في هذا الاتجاه. وقيمتها {_n(igd)}")
        if np.isfinite(floor) and floor > 0:
            txt += (f"، وتُقرأ بالقياس إلى **أرضيتها**: جبهةٌ من {_n(pop)} نقطةٍ تقع على الحقيقة "
                    f"تماماً تُسجّل {_n(floor)} رغم ذلك، لأن للمؤشّر حدّاً أدنى يفرضه عدد النقاط "
                    f"لا جودة البحث. فهذا التشغيل عند {_n(ratio)} ضعف الأرضية")
            if np.isfinite(ratio):
                txt += (". وهو متقارب" if ratio < 2 else "، وهو قريبٌ غير متقارب" if ratio < 5
                        else "، وهو غير متقارب — وستبدو الجبهة على الشاشة معقولةً تماماً، وهذا "
                             "بالضبط سبب الإبلاغ عن النسبة لا عن المؤشّر وحده")
        txt += ". "
        if np.isfinite(still) and still > 0.05:
            txt += (f"وكان المؤشّر لا يزال يهبط بنسبة {still:.1%} في آخر فترةٍ مرصودة، فالميزانية "
                    f"هي القيد المُلزِم هنا لا الخوارزمية. ")
        if np.isfinite(hv):
            txt += (f"والحجم المُهيمَن عليه {_n(hv)}، ويعتمد على نقطة المرجع اعتماداً قد يَقلب "
                    f"ترتيب جبهتين، فتُذكر النقطة دائماً (Zitzler et al., 2003). ")
        if np.isfinite(spread):
            txt += (f"وأقصى انتشارٍ {_n(spread)}، وهو المؤشّر الأشيع في الأوراق وأقلّها إفادةً "
                    f"منفرداً: نقطتان متطرّفتان ولا شيء بينهما تُسجّلان انتشاراً كاملاً.")
        return txt, r
    txt = (f"Front quality is assessed with three indicators. Inverted generational distance "
           f"(IGD) is measured from the true front to the approximation — the direction that "
           f"penalises missing coverage, the failure a picture of the front does not show; three "
           f"points sitting exactly on the front score excellently the other way round and badly "
           f"this way. Its value is {_n(igd)}")
    if np.isfinite(floor) and floor > 0:
        txt += (f", and it is read against its **floor**: a front of {_n(pop)} points lying "
                f"exactly on the truth still scores {_n(floor)}, because the indicator has a "
                f"minimum set by how finely the front can be sampled rather than by the quality "
                f"of the search. This run sits at {_n(ratio)}× that floor")
        if np.isfinite(ratio):
            txt += (", which is converged" if ratio < 2 else
                    ", which is close but not converged" if ratio < 5 else
                    ", which is not converged — and the front on screen will look perfectly "
                    "plausible anyway, which is exactly why the ratio is reported and not the "
                    "indicator alone")
    txt += ". "
    if np.isfinite(still) and still > 0.05:
        txt += (f"The indicator was still falling by {still:.1%} over the last tracked interval, "
                f"so the budget is the binding constraint here rather than the algorithm. ")
    if np.isfinite(hv):
        txt += (f"Hypervolume is {_n(hv)}, and it depends on the reference point strongly enough "
                f"to reverse a comparison between two fronts, so that point is always stated "
                f"(Zitzler et al., 2003). ")
    if np.isfinite(spread):
        txt += (f"Maximum spread is {_n(spread)}, the indicator most often shown in papers and "
                f"the least informative alone: two extreme points with nothing between them "
                f"score a full spread.")
    return txt, r


# =========================================================================== reproduction code
_PY = {
    "single": '''# ---------------------------------------------------------------- Python
# Metaheuristics are stochastic, so a single run is an anecdote. Run many, report the
# distribution, and count the budget in FUNCTION EVALUATIONS so methods are comparable.
import numpy as np
from scipy.optimize import differential_evolution

def rastrigin(x):
    x = np.asarray(x, float)
    return 10 * x.size + np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x))

bounds = [(-5.12, 5.12)] * 10
vals = []
for seed in range(20):                        # 20 independent runs
    r = differential_evolution(rastrigin, bounds, seed=seed, maxiter=400,
                               popsize=15, polish=False, tol=0)
    vals.append(r.fun)
vals = np.array(vals)
print(f"best   {vals.min():.4f}")
print(f"median {np.median(vals):.4f}")        # <- the headline number, not the best
print(f"worst  {vals.max():.4f}")
print(f"sd     {vals.std(ddof=1):.4f}")
print(f"reached optimum (0): {np.mean(vals < 1e-6):.0%}")
# Reporting vals.min() alone would overstate the method by median - min.
''',
    "compare": '''# ---------------------------------------------------------------- Python
# A comparison is only a comparison if every algorithm gets the same evaluation budget.
# Mean RANK is reported, not mean objective: values on different functions are not on a
# common scale, so their average is dominated by whichever function is largest.
import numpy as np, pandas as pd
from scipy.stats import friedmanchisquare

# rows = problems, columns = algorithms, cells = median objective over runs
res = pd.DataFrame({"GA": [1.3e-4, 1.68, 0.040, 0.177],
                    "DE": [7.3e-51, 4.3e-29, 1.99, 4.0e-15],
                    "PSO": [2.2e-39, 0.051, 0.000, 4.0e-15]},
                   index=["sphere", "rosenbrock", "rastrigin", "ackley"])
ranks = res.rank(axis=1)                      # rank within each problem
print(ranks.mean().sort_values())             # mean rank across problems
print(friedmanchisquare(*[res[c] for c in res]))   # is any difference real?
# A single algorithm winning everywhere would be the surprise. Several winners is
# no-free-lunch (Wolpert & Macready 1997) measured rather than cited.
''',
    "combinatorial": '''# ---------------------------------------------------------------- Python
# Calibrate a heuristic against a PROVEN optimum on instances small enough to solve
# exactly. On large instances the optimum is unknown, so this is the only honest
# measurement of quality.
import numpy as np, itertools

def tour_length(order, D):
    o = list(order) + [order[0]]
    return sum(D[o[i], o[i + 1]] for i in range(len(order)))

rng = np.random.default_rng(0)
gaps = []
for case in range(20):
    n = 9
    P = rng.random((n, 2)) * 100
    D = np.linalg.norm(P[:, None] - P[None, :], axis=2)
    # exact: fix city 0, enumerate the rest  (n <= 10 only)
    exact = min(tour_length((0,) + p, D) for p in itertools.permutations(range(1, n)))
    # heuristic: nearest neighbour + 2-opt
    unv, cur, t = set(range(1, n)), 0, [0]
    while unv:
        nxt = min(unv, key=lambda j: D[cur, j]); t.append(nxt); unv.remove(nxt); cur = nxt
    improved = True
    while improved:
        improved = False
        for i in range(1, n - 1):
            for j in range(i + 1, n):
                cand = t[:i] + t[i:j + 1][::-1] + t[j + 1:]
                if tour_length(cand, D) < tour_length(t, D) - 1e-12:
                    t, improved = cand, True
    gaps.append((tour_length(t, D) - exact) / exact)
print(f"optimal in {sum(g < 1e-9 for g in gaps)}/20, worst gap {max(gaps):.2%}")
# A NEGATIVE gap would mean one of the two is wrong. Investigate; never report it.
''',
    "nsga2": '''# ---------------------------------------------------------------- Python
# NSGA-II, and the check that actually matters: the IGD FLOOR. A front of N points
# sitting exactly on the truth still scores a nonzero IGD, so an IGD is meaningless
# until it is divided by that floor.
import numpy as np
from scipy.spatial.distance import cdist

def igd(approx, true_front):
    """From the TRUE front to the approximation: the direction that penalises gaps."""
    return cdist(true_front, approx).min(axis=1).mean()

# ZDT1's front is analytic: f2 = 1 - sqrt(f1)
f1 = np.linspace(0, 1, 200)
truth = np.column_stack([f1, 1 - np.sqrt(f1)])

# the floor: a PERFECT 100-point front, evenly spaced
g = np.linspace(0, 1, 100)
perfect = np.column_stack([g, 1 - np.sqrt(g)])
floor = igd(perfect, truth)
print(f"IGD floor for 100 points: {floor:.6f}")   # ~0.0036 -- the literature's "good" value

# your own front:
# print(f"{igd(my_front, truth)/floor:.1f}x the floor")
# < 2x  converged | 2-5x close | > 5x NOT converged, however plausible the picture looks
''',
}
_R = {
    "single": '''# ---------------------------------------------------------------- R
library(GenSA); library(DEoptim)
rastrigin <- function(x) 10 * length(x) + sum(x^2 - 10 * cos(2 * pi * x))
vals <- sapply(1:20, function(s) {            # 20 runs, one budget
  set.seed(s)
  DEoptim(rastrigin, lower = rep(-5.12, 10), upper = rep(5.12, 10),
          DEoptim.control(itermax = 400, NP = 15, trace = FALSE))$optim$bestval
})
cat(sprintf("best %.4f  median %.4f  worst %.4f  sd %.4f\\n",
            min(vals), median(vals), max(vals), sd(vals)))
# median, not min. The min of 20 runs is a statistic about luck.
''',
    "compare": '''# ---------------------------------------------------------------- R
# ranks, then Friedman, then post-hoc -- the standard protocol (Derrac et al. 2011)
res <- matrix(c(1.3e-4, 7.3e-51, 2.2e-39,
                1.68,   4.3e-29, 0.051,
                0.040,  1.99,    0.000,
                0.177,  4.0e-15, 4.0e-15), nrow = 4, byrow = TRUE,
              dimnames = list(c("sphere","rosen","rastrigin","ackley"), c("GA","DE","PSO")))
ranks <- t(apply(res, 1, rank))
print(colMeans(ranks))
print(friedman.test(res))
# install.packages("PMCMRplus"); PMCMRplus::frdAllPairsNemenyiTest(res)
''',
    "nsga2": '''# ---------------------------------------------------------------- R
library(mco)       # NSGA-II
zdt1 <- function(x) {
  n <- length(x); g <- 1 + 9 * sum(x[-1]) / (n - 1)
  c(x[1], g * (1 - sqrt(x[1] / g)))
}
r <- nsga2(zdt1, idim = 30, odim = 2, lower.bounds = rep(0, 30),
           upper.bounds = rep(1, 30), popsize = 100, generations = 600)
F <- r$value[r$pareto.optimal, ]
# the floor, so the IGD can be interpreted
g <- seq(0, 1, length.out = 100); perfect <- cbind(g, 1 - sqrt(g))
f1 <- seq(0, 1, length.out = 200); truth <- cbind(f1, 1 - sqrt(f1))
igd <- function(A, T) mean(apply(T, 1, function(t) min(sqrt(rowSums((A - t)^2)))))
cat(sprintf("IGD %.5f = %.1fx floor\\n", igd(F, truth), igd(F, truth) / igd(perfect, truth)))
''',
}
_STATA = {
    "single": '''* ---------------------------------------------------------------- Stata
* Stata has no built-in metaheuristic. Optimisation runs through `optimize` (local,
* derivative-based) so multi-start is how a global search is approximated here --
* and the multi-start spread is itself the honest output.
clear all
mata:
void f(todo, x, v, g, H) { v = -(10*cols(x) + rowsum(x:^2 - 10*cos(2*pi():*x))) }
real scalar one(real scalar s) {
    rseed(s); S = optimize_init()
    optimize_init_evaluator(S, &f()); optimize_init_which(S, "max")
    optimize_init_params(S, runiform(1, 10):*10.24 :- 5.12)
    optimize_init_conv_maxiter(S, 500)
    (void) _optimize(S); return(-optimize_result_value(S))
}
v = J(20, 1, .); for (i = 1; i <= 20; i++) v[i] = one(i)
printf("best %9.4f  median %9.4f  worst %9.4f\\n", min(v), mm_median(v), max(v))
end
* Report the distribution. A single local run on Rastrigin lands wherever it started.
''',
    "compare": '''* ---------------------------------------------------------------- Stata
* ranks across problems, then Friedman
clear
input str12 problem ga de pso
"sphere"    0.00013  7.3e-51  2.2e-39
"rosen"     1.68     4.3e-29  0.051
"rastrigin" 0.040    1.99     0.000
"ackley"    0.177    4.0e-15  4.0e-15
end
egen r_ga  = rowranks(ga de pso), field(1)      /* ssc install egenmore */
* simpler: reshape long and use `friedman` (ssc install friedman)
reshape long @, i(problem) j(alg) string
* friedman requires wide-by-rater layout; see `help friedman` after ssc install
''',
}


def code(topic: str = "single") -> dict:
    """Python, R and Stata for the model on screen, keyed by language as the UI expects."""
    key = str(topic)
    if key in ("bench", "tune"):
        key = "single"
    elif key == "front":
        key = "nsga2"
    elif key in ("ant", "tabu", "knapsack"):
        key = "combinatorial"
    out = {}
    for label, bank, mark in (("Python", _PY, "#"), ("R", _R, "#"), ("Stata", _STATA, "*")):
        if key in bank:
            out[label] = bank[key]
            continue
        for fb in ("single", "compare", "nsga2"):
            if fb in bank:
                out[label] = (f"{mark} No {label} example is written for '{topic}'; the nearest "
                              f"one follows. Stata in particular has no built-in metaheuristic, "
                              f"so what it can offer is multi-start local optimisation.\n"
                              + bank[fb])
                break
    return out
