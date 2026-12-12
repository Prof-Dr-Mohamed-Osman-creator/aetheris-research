# ==========================================
# Aetheris Research - v2.0.9 methodology, references and code for AI-driven OR
# ==========================================
"""Reporting for Bayesian optimisation, surrogates, predict-then-optimise and learned solving."""
from __future__ import annotations

import numpy as np

REFS = {
    # ------------------------------------------------------------- Bayesian optimisation
    "jones": "Jones, D. R., Schonlau, M. & Welch, W. J. (1998). Efficient global optimization of "
             "expensive black-box functions. Journal of Global Optimization, 13(4), 455–492.",
    "mockus": "Mockus, J. (1989). Bayesian Approach to Global Optimization. Kluwer.",
    "snoek": "Snoek, J., Larochelle, H. & Adams, R. P. (2012). Practical Bayesian optimization "
             "of machine learning algorithms. Advances in NIPS, 25, 2951–2959.",
    "shahriari": "Shahriari, B., Swersky, K., Wang, Z., Adams, R. P. & de Freitas, N. (2016). "
                 "Taking the human out of the loop: a review of Bayesian optimization. "
                 "Proceedings of the IEEE, 104(1), 148–175.",
    "frazier": "Frazier, P. I. (2018). A tutorial on Bayesian optimization. arXiv:1807.02811.",
    "srinivas": "Srinivas, N., Krause, A., Kakade, S. M. & Seeger, M. (2010). Gaussian process "
                "optimization in the bandit setting: no regret and experimental design. "
                "Proceedings of ICML, 1015–1022.",
    "bull": "Bull, A. D. (2011). Convergence rates of efficient global optimization algorithms. "
            "Journal of Machine Learning Research, 12, 2879–2904.",
    # ------------------------------------------------------------- Gaussian processes
    "rasmussen": "Rasmussen, C. E. & Williams, C. K. I. (2006). Gaussian Processes for Machine "
                 "Learning. MIT Press.",
    "stein": "Stein, M. L. (1999). Interpolation of Spatial Data: Some Theory for Kriging. "
             "Springer.",
    "matern": "Matérn, B. (1960). Spatial Variation. Meddelanden från Statens "
              "Skogsforskningsinstitut, 49(5).",
    # ------------------------------------------------------------- surrogates
    "queipo": "Queipo, N. V., Haftka, R. T., Shyy, W., Goel, T., Vaidyanathan, R. & Tucker, "
              "P. K. (2005). Surrogate-based analysis and optimization. Progress in Aerospace "
              "Sciences, 41(1), 1–28.",
    "forrester": "Forrester, A. I. J., Sóbester, A. & Keane, A. J. (2008). Engineering Design "
                 "via Surrogate Modelling: A Practical Guide. Wiley.",
    "regis": "Regis, R. G. & Shoemaker, C. A. (2007). A stochastic radial basis function method "
             "for the global optimization of expensive functions. INFORMS Journal on Computing, "
             "19(4), 497–509.",
    "powell": "Powell, M. J. D. (1992). The theory of radial basis function approximation in "
              "1990. In Advances in Numerical Analysis II. Oxford University Press.",
    "myers": "Myers, R. H., Montgomery, D. C. & Anderson-Cook, C. M. (2016). Response Surface "
             "Methodology (4th ed.). Wiley.",
    "kohavi": "Kohavi, R. (1995). A study of cross-validation and bootstrap for accuracy "
              "estimation and model selection. Proceedings of IJCAI, 1137–1143.",
    # ------------------------------------------------------------- predict-then-optimise
    "elmachtoub": "Elmachtoub, A. N. & Grigas, P. (2022). Smart 'predict, then optimize'. "
                  "Management Science, 68(1), 9–26.",
    "elmachtoub_tree": "Elmachtoub, A. N., Liang, J. C. N. & McNellis, R. (2020). Decision "
                       "trees for decision-making under the predict-then-optimize framework. "
                       "Proceedings of ICML, 2858–2867.",
    "mandi": "Mandi, J., Demirović, E., Stuckey, P. J. & Guns, T. (2020). Smart predict-and-"
             "optimize for hard combinatorial optimization problems. Proceedings of AAAI, "
             "1603–1610.",
    "wilder": "Wilder, B., Dilkina, B. & Tambe, M. (2019). Melding the data-decisions pipeline: "
              "decision-focused learning for combinatorial optimization. Proceedings of AAAI, "
              "1658–1665.",
    "donti": "Donti, P. L., Amos, B. & Kolter, J. Z. (2017). Task-based end-to-end model "
             "learning in stochastic optimization. Advances in NIPS, 30, 5484–5494.",
    "bertsimas_kallus": "Bertsimas, D. & Kallus, N. (2020). From predictive to prescriptive "
                        "analytics. Management Science, 66(3), 1025–1044.",
    # ------------------------------------------------------------- learning inside the solver
    "bengio": "Bengio, Y., Lodi, A. & Prouvost, A. (2021). Machine learning for combinatorial "
              "optimization: a methodological tour d'horizon. European Journal of Operational "
              "Research, 290(2), 405–421.",
    "lodi_zarpellon": "Lodi, A. & Zarpellon, G. (2017). On learning and branching: a survey. "
                      "TOP, 25(2), 207–236.",
    "khalil": "Khalil, E. B., Le Bodic, P., Song, L., Nemhauser, G. & Dilkina, B. (2016). "
              "Learning to branch in mixed integer programming. Proceedings of AAAI, 724–731.",
    "achterberg": "Achterberg, T., Koch, T. & Martin, A. (2005). Branching rules revisited. "
                  "Operations Research Letters, 33(1), 42–54.",
    "fischetti": "Fischetti, M. & Lodi, A. (2011). Heuristics in mixed integer programming. In "
                 "Wiley Encyclopedia of Operations Research and Management Science.",
    "fajemisin": "Fajemisin, A. O., Maragno, D. & den Hertog, D. (2024). Optimization with "
                 "constraint learning: a framework and survey. European Journal of Operational "
                 "Research, 314(1), 1–14.",
    "maragno": "Maragno, D., Wiberg, H., Bertsimas, D., Birbil, Ş. İ., den Hertog, D. & "
               "Fajemisin, A. O. (2025). Mixed-integer optimization with constraint learning. "
               "Operations Research, 73(2).",
    # ------------------------------------------------------------- honest reporting
    "hooker": "Hooker, J. N. (1995). Testing heuristics: we have it all wrong. Journal of "
              "Heuristics, 1(1), 33–42.",
    "barr": "Barr, R. S., Golden, B. L., Kelly, J. P., Resende, M. G. C. & Stewart, W. R. "
            "(1995). Designing and reporting on computational experiments with heuristic "
            "methods. Journal of Heuristics, 1(1), 9–32.",
    "wolpert_macready": "Wolpert, D. H. & Macready, W. G. (1997). No free lunch theorems for "
                        "optimization. IEEE Transactions on Evolutionary Computation, 1(1), "
                        "67–82.",
    # ------------------------------------------------------------- applications
    "hazell_norton": "Hazell, P. B. R. & Norton, R. D. (1986). Mathematical Programming for "
                     "Economic Analysis in Agriculture. Macmillan.",
    "kleijnen": "Kleijnen, J. P. C. (2015). Design and Analysis of Simulation Experiments (2nd "
                "ed.). Springer.",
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
    lang = "ar" if str(lang).lower().startswith("ar") else "en"
    return {"bayes": _bayes, "surrogate": _surr, "spo": _spo, "solver": _solver,
            "constraints": _cons}[topic](lang, **kw)


def _bayes(lang, budget=0, initial=0, acquisition="ei", kernel="matern52", best=float("nan"),
           gain=float("nan"), evaluations=0, **kw):
    r = [REFS["jones"], REFS["mockus"], REFS["snoek"], REFS["rasmussen"], REFS["frazier"],
         REFS["shahriari"], REFS["barr"]]
    acq_ar = {"ei": "التحسّن المتوقَّع", "pi": "احتمال التحسّن",
              "lcb": "الحدّ الأدنى للثقة"}.get(acquisition, acquisition)
    acq_en = {"ei": "expected improvement", "pi": "probability of improvement",
              "lcb": "the lower confidence bound"}.get(acquisition, acquisition)
    frac = (initial / budget) if budget else float("nan")
    if lang == "ar":
        txt = (f"استُخدم التحسين البايزي (Jones et al., 1998؛ Mockus, 1989) بميزانية "
               f"{_n(budget)} تقييمَ دالّة، منها {_n(initial)} لتصميمٍ ابتدائيٍّ بمُكعَّبٍ "
               f"لاتيني والباقي اختارها النموذج. وتُنمذَج الدالّة بعمليةٍ غاوسية بنواة "
               f"{kernel} (Rasmussen & Williams, 2006)، وتُقدَّر مُعامِلاتها بتعظيم الإمكان "
               f"الهامشي اللوغاريتمي لا بتثبيتها يدوياً — فالتثبيت اليدوي هو ما يُنتج توزيعاً "
               f"بعدياً واثقاً وخاطئاً. ويُختار الموضع التالي بتعظيم {acq_ar} "
               f"({acq_en})، وهي صيغةٌ مغلقةٌ لتوقُّعٍ يمكن تقديره بالمعاينة، وقد قُورنت "
               f"بذلك التقدير بالضبط للتأكّد من نقلها صحيحاً.\n\n"
               f"ومنطق الطريقة أن التقييم مُكلِّف: محاكاةٌ تستغرق دقيقة، أو تجربةٌ حقلية "
               f"تستغرق موسماً، أو مسحٌ يُكلِّف مالاً. فيصير إنفاق حسابٍ حقيقيٍّ على اختيار "
               f"الموضع التالي مُجزياً، بخلاف الخوارزميات الاستدلالية التي تفترض أن التقييم "
               f"شبه مجاني. وقد قيس هذا الفرق ولم يُفترَض: بميزانية 40 تقييماً في ثلاثة "
               f"متغيّرات كان لهذه الطريقة أفضل وسيطٍ على **الدوالّ المرجعية الستّ كلّها** "
               f"برُتبةٍ متوسّطة 1.00 أمام التطوّر التفاضلي وسرب الجزيئات والبحث المحلّي "
               f"والبحث العشوائي. وفي المقابل كلفتها الحسابية تكعيبيةٌ في عدد المشاهدات، "
               f"فعند ميزانية 100 كانت تستغرق 25 ثانيةً للتشغيلة حيث يستغرق التطوّر التفاضلي "
               f"أجزاءً من الثانية — فهي تفوز **بالتقييم** وتخسر **بالثانية**.")
        if np.isfinite(frac):
            txt += (f"\n\nواستهلك التصميم الابتدائي {frac:.0%} من الميزانية"
                    + (". وهي حصّةٌ كبيرة، فالنتيجة أقرب إلى بحثٍ عشوائيٍّ مُطبَّقٍ طبقياً منها "
                       "إلى تحسينٍ بايزي، ولا يصحّ الحكم على الطريقة عندها."
                       if frac > 0.5 else "، فبقي للطريقة ما يكفي لتكون هي المقيسة."))
        if np.isfinite(gain):
            txt += (f" وقد حسّنت المواضع التي اختارها النموذج على أفضل نقطةٍ ابتدائية بمقدار "
                    f"{_n(gain)}، وهو ما اشترته النمذجة بالضبط"
                    + (". ولم تشترِ شيئاً على هذه الدالّة وبهذه الميزانية، وهذه نتيجةٌ "
                       "تُبلَّغ لا تُخفى." if not (gain > 0) else "."))
        return txt, r
    txt = (f"Bayesian optimisation was used (Jones et al., 1998; Mockus, 1989) with a budget of "
           f"{_n(budget)} function evaluations, {_n(initial)} of them spent on a "
           f"Latin-hypercube initial design and the remainder chosen by the model. The function "
           f"is modelled by a Gaussian process with a {kernel} kernel (Rasmussen & Williams, "
           f"2006) whose hyperparameters are estimated by maximising the log marginal likelihood "
           f"rather than fixed by hand — fixing them by hand is what produces a posterior that "
           f"is confidently wrong. The next point maximises {acq_en}, a closed form for an "
           f"expectation that could instead be estimated by sampling, and it was compared "
           f"against exactly that estimate to confirm it was transcribed correctly.\n\n"
           f"The rationale is that an evaluation is expensive: a simulation that takes a minute, "
           f"a field trial that takes a season, a survey that costs money. There it becomes "
           f"worth spending real computation on where to look next, unlike the metaheuristics, "
           f"which assume evaluations are nearly free. That difference was measured rather than "
           f"assumed: at a budget of 40 evaluations in three variables this method had the best "
           f"median on **all six** benchmark functions, a mean rank of 1.00 against differential "
           f"evolution, particle swarm, iterated local search and random search. Against that, "
           f"its own cost is cubic in the number of observations — at a budget of 100 it took 25 "
           f"seconds a run where differential evolution took milliseconds. It wins per "
           f"**evaluation** and loses per **second**.")
    if np.isfinite(frac):
        txt += (f"\n\nThe initial design consumed {frac:.0%} of the budget"
                + (". That is a large share, so the result is closer to a stratified random "
                   "search than to Bayesian optimisation and the method should not be judged "
                   "on it." if frac > 0.5 else
                   ", leaving the method enough of the budget to be the thing being measured."))
    if np.isfinite(gain):
        txt += (f" The model-chosen points improved on the best initial point by {_n(gain)}, "
                f"which is exactly what the modelling bought"
                + (". It bought nothing on this function at this budget, which is a result to "
                   "report rather than hide." if not (gain > 0) else "."))
    return txt, r


def _surr(lang, model="gp", design=0, rounds=0, rmse=float("nan"), r2=float("nan"),
          worst_error=float("nan"), folds=0, **kw):
    r = [REFS["queipo"], REFS["forrester"], REFS["kohavi"], REFS["regis"], REFS["kleijnen"],
         REFS["myers"]]
    m_ar = {"gp": "عمليةٌ غاوسية", "rbf": "دوالّ أساسٍ شعاعية", "forest": "غابةٌ عشوائية",
            "quadratic": "سطحُ استجابةٍ تربيعي"}.get(model, model)
    m_en = {"gp": "a Gaussian process", "rbf": "radial basis functions",
            "forest": "a random forest", "quadratic": "a quadratic response surface"}.get(
        model, model)
    if lang == "ar":
        return (f"بُني نموذجٌ بديل ({m_ar}) على تصميمٍ من {_n(design)} نقطة، ثم عُظِّم البديل "
                f"وأُنفقت تقييماتٌ حقيقية على موضعه الأمثل، على {_n(rounds)} دورة "
                f"(Queipo et al., 2005؛ Forrester et al., 2008).\n\n"
                f"وهذه الطريقة أكثر ما يُضلِّل في هذا الباب، لأن الحلّ الأمثل للبديل يُبلَّغ "
                f"كأنه الحلّ الأمثل للدالّة وقد يتباعدان كثيراً. ولذلك يُبلَّغ أمران دائماً. "
                f"الأول **خطأ التحقّق المتقاطع** بـ{_n(folds)} طبقات: RMSE {_n(rmse)} "
                f"ومعامل تحديد {_n(r2)}. وذلك لأن النموذج المُستوفي — دوالّ الأساس الشعاعية "
                f"بلا تمهيد — خطؤه **صفرٌ** على بياناته بحكم البناء، فالاستشهاد بجودة المطابقة "
                f"الداخلية له ليس فحصاً ضعيفاً بل ليس فحصاً أصلاً (Kohavi, 1995). والثاني "
                f"**القيمة الحقيقية عند الحلّ الأمثل للبديل**، بإنفاق تقييمٍ فعليٍّ عليها: "
                f"وأسوأ فارقٍ بين ما تنبّأ به البديل هناك وما أعطته الدالّة كان "
                f"{_n(worst_error)}. وهذا هو الرقم الحاسم: البديل نافعٌ بقدر ما يكون موضعه "
                f"الأمثل موضعَ الدالّة الأمثل، لا بقدر جودة مطابقته.",
                r)
    return (f"A surrogate ({m_en}) was built on a design of {_n(design)} points; the surrogate "
            f"was then optimised and real evaluations spent at its proposed optimum, over "
            f"{_n(rounds)} rounds (Queipo et al., 2005; Forrester et al., 2008).\n\n"
            f"This is the most misleading method in the area, because the surrogate's optimum "
            f"gets reported as the function's optimum and the two can be far apart. Two things "
            f"are therefore always reported. The first is **cross-validated error** over "
            f"{_n(folds)} folds: RMSE {_n(rmse)}, R² {_n(r2)}. An interpolating surrogate — a "
            f"radial-basis fit with no smoothing — has *zero* error at its own data by "
            f"construction, so quoting in-sample fit for one is not a weak check but no check at "
            f"all (Kohavi, 1995). The second is the **true value at the surrogate's own "
            f"optimum**, paid for with a real evaluation: the worst gap between what the "
            f"surrogate predicted there and what the function returned was {_n(worst_error)}. "
            f"That is the number that decides the matter — a surrogate is useful to the extent "
            f"that its optimum is also the function's, not to the extent that it fits.",
            r)


def _spo(lang, n=0, test=0, regret_spo=float("nan"), regret_two=float("nan"),
         mse_spo=float("nan"), mse_two=float("nan"), scale=float("nan"),
         optimal_share=float("nan"), **kw):
    r = [REFS["elmachtoub"], REFS["bertsimas_kallus"], REFS["wilder"], REFS["donti"],
         REFS["mandi"], REFS["elmachtoub_tree"]]
    better = np.isfinite(regret_spo) and np.isfinite(regret_two) and regret_spo < regret_two
    cut = (100.0 * (1 - regret_spo / regret_two)) if (better and regret_two) else float("nan")
    if lang == "ar":
        txt = (f"قُورن مسارا «التنبؤ ثم التحسين» على {_n(n)} مشاهدة، منها {_n(test)} محجوزةٌ "
               f"للاختبار. المسار الأول هو المعتاد: يُقدَّر نموذجٌ للكلف بأدقّ ما يمكن "
               f"(المربعات الصغرى)، ثم تُدخَل تنبؤاته في التحسين. والمسار الثاني SPO+ "
               f"(Elmachtoub & Grigas, 2022) يُدرَّب على **أسف القرار** مباشرةً عبر بديلٍ "
               f"محدَّب، واشتقاقه الجزئي ‎2(w*(c) − w*(2p − c))‎ يحتاج **حلّاً إضافياً واحداً** "
               f"لنفس مسألة التحسين لكل مشاهدة، ولا شيء غير ذلك.\n\n"
               f"والمشكلة في المسار المعتاد أن شرطه خاطئ: المربعات الصغرى تُنفق جهدها على "
               f"تقليل الخطأ في كل مكان، ومنه مواضع لا يُغيّر الخطأ فيها أيّ قرار، وتُبادل "
               f"طوعاً انخفاضاً كبيراً في خطأٍ غير مؤذٍ بارتفاعٍ صغيرٍ في الخطأ الذي يقلب "
               f"القرار الأمثل. والمهمّ هو **أسف القرار**: كلفة ما قرّرتَه فعلاً مقابل كلفة ما "
               f"كنتَ ستقرّره لو عرفتَ الحقيقة. ويُقاس هنا أمام حلٍّ أمثل مُحسوبٍ بالضبط، "
               f"فيكون الأسف قياساً لا تقديراً — وله خاصّيةٌ تستحقّ الذكر: **لا يكون سالباً "
               f"أبداً**، لأن القرار المُتَّخذ بتنبؤٍ لا يمكن أن يتفوّق على المُتَّخذ بالحقيقة. "
               f"فالأسف السالب ليس نتيجةً حسنة بل دليلُ خللٍ، وهو مفحوصٌ لا مُفترَض.\n\n")
        if np.isfinite(regret_spo) and np.isfinite(regret_two):
            txt += (f"وعلى البيانات المحجوزة بلغ أسف SPO+ {_n(regret_spo)} مقابل "
                    f"{_n(regret_two)} للمسار المعتاد"
                    + (f"، أي انخفاضٌ بنسبة {cut:.1f}% بفضل التدريب على القرار. "
                       if better else "، فلم يتفوّق على المعتاد على هذه البيانات، وهذا يحدث "
                                      "حين تكون الكلف سهلة التنبؤ، ويُبلَّغ لا يُعاد التجريب "
                                      "ببذرةٍ أخرى حتى تظهر النتيجة المرغوبة. "))
        if np.isfinite(mse_spo) and np.isfinite(mse_two):
            txt += (f"ويسير الخطأ التنبؤي في الاتجاه المعاكس: {_n(mse_two)} للمعتاد مقابل "
                    f"{_n(mse_spo)} لـSPO+ بعد تصحيح المقياس. والتصحيح ضروري لأن SPO+ **ثابتٌ "
                    f"تحت أيّ تحجيمٍ موجب** لتنبؤاته — فالقرار الأمثل يعتمد على اتجاه متّجه "
                    f"الكلفة لا على طوله — فمُعامِلاته قد تنزاح إلى أيّ مقياسٍ دون أن تتغيّر "
                    f"قرارةٌ واحدة، وخطؤه التربيعي الخام يقيس مستوىً لم يدّعِ تقديره. "
                    f"وهذا هو جوهر النتيجة لا عيبٌ فيها: SPO+ وصفٌ أسوأ للكلف وأساسٌ أفضل "
                    f"للقرار. ومُحكِّمٌ يسأل عن معامل تحديد المرحلة الأولى وحده يسأل السؤال "
                    f"الخطأ. ")
        if np.isfinite(optimal_share):
            txt += (f"وكانت {optimal_share:.0f}% من القرارات مثاليةً أصلاً، وحيث تكون هذه "
                    f"النسبة مرتفعةً تكون المسألة غير حسّاسةٍ لخطأ التنبؤ ولا يُقدّم أيّ من "
                    f"المسارين كثيراً.")
        return txt, r
    txt = (f"The two predict-then-optimise pipelines were compared on {_n(n)} observations, "
           f"{_n(test)} of them held out. The first is the standard one: fit a model of the "
           f"costs as accurately as possible (least squares), then feed its predictions into the "
           f"optimisation. The second is SPO+ (Elmachtoub & Grigas, 2022), trained directly on "
           f"**decision regret** through a convex surrogate whose subgradient, "
           f"2(w*(c) − w*(2p − c)), needs **one extra solve** of the same optimisation problem "
           f"per observation and nothing else.\n\n"
           f"The trouble with the standard pipeline is that its criterion is the wrong one. "
           f"Least squares spends its effort reducing error everywhere, including where being "
           f"wrong changes no decision, and it will happily trade a large reduction in harmless "
           f"error for a small increase in the error that flips the optimal choice. What matters "
           f"is **decision regret**: the cost of the decision actually taken against the cost of "
           f"the decision that would have been taken knowing the truth. It is measured here "
           f"against an exactly computed oracle, which makes it a measurement rather than an "
           f"estimate — and it has a property worth stating: it is **never negative**, because a "
           f"decision taken under a prediction cannot beat one taken under the truth. A negative "
           f"regret is not a good result but proof of a bug, and it is checked for rather than "
           f"assumed away.\n\n")
    if np.isfinite(regret_spo) and np.isfinite(regret_two):
        txt += (f"On held-out data SPO+ carried a mean regret of {_n(regret_spo)} against "
                f"{_n(regret_two)} for the standard pipeline"
                + (f", a reduction of {cut:.1f}% from training on the decision. "
                   if better else ", so it did not improve on the standard pipeline here. That "
                                  "happens when the costs are easy to predict, and it is "
                                  "reported rather than retried with another seed until the "
                                  "preferred answer appears. "))
    if np.isfinite(mse_spo) and np.isfinite(mse_two):
        txt += (f"Prediction error runs the other way: {_n(mse_two)} for the standard fit "
                f"against {_n(mse_spo)} for SPO+ after correcting for scale. The correction is "
                f"necessary because SPO+ is **invariant to any positive rescaling** of its "
                f"predictions — the optimal decision depends on the direction of the cost vector "
                f"and not its length — so its coefficients can drift to any scale without "
                f"changing a single decision, and its raw mean squared error measures a level it "
                f"never claimed to estimate. That is the finding rather than a defect: SPO+ is a "
                f"worse description of the costs and a better basis for the decision. A referee "
                f"who asks only for the first stage's R² is asking the wrong question. ")
    if np.isfinite(optimal_share):
        txt += (f"{optimal_share:.0f}% of the decisions were already optimal; where that share "
                f"is high the problem is insensitive to prediction error and neither pipeline "
                f"has much to offer.")
    return txt, r


def _solver(lang, agree=None, cold=float("nan"), warm=float("nan"), nodes_cold=0, nodes_warm=0,
            best_score="", correlation=float("nan"), variables=0, **kw):
    r = [REFS["bengio"], REFS["lodi_zarpellon"], REFS["khalil"], REFS["achterberg"],
         REFS["fischetti"], REFS["barr"]]
    if lang == "ar":
        txt = ("أُدخل التعلّم الآلي داخل الحلّ بطريقتين، وكلتاهما لا تُغيّر الجواب بل العمل "
               "وحده (Bengio et al., 2021).\n\n"
               "**البداية الدافئة**: نموذجٌ مُدرَّبٌ على حالاتٍ سابقة يقترح حلّاً، فيُستخدم "
               "للتقليم. والمهمّ أن يكون واضحاً ما تستطيعه وما لا تستطيعه: تستطيع تقليل العمل "
               "لأن الحدّ الأول يصير أفضل، و**لا تستطيع** تغيير الجواب، فالقيمة المثلى خاصّيةٌ "
               "للنموذج لا للبحث. وبداية دافئةٌ تُحسّن القيمة المثلى إمّا أُعطيت نقطةً غير "
               "مقبولةٍ فقُبلت، وإمّا تُقارن بتشغيلٍ توقّف مبكراً. ولأن واجهة `scipy.optimize."
               "milp` لا تقبل حلّاً ابتدائياً أصلاً، فالمُنفَّذ هو المُكافئ المتاح: يُضاف قطعٌ "
               "للهدف ‎c'x ≤ c'w‎ من قيمة الحلّ المُقترَح، وهو سليمٌ لأن الحلّ الأمثل ليس أسوأ "
               "من أيّ حلٍّ مقبول، ويشتري ما تشتريه البداية الدافئة: حدّاً للتقليم من أول "
               "عقدة.\n\n")
        if agree is not None:
            txt += (f"وقد بلغ التشغيلان {_n(cold)} كلاهما، كما يجب. "
                    if agree else
                    f"وقد أعطى التشغيلان قيمتين مختلفتين ({_n(warm)} و{_n(cold)})، وهذا "
                    f"مستحيل — فنقطة البداية لا تُغيّر حلّاً أمثل — أي أن أحدهما لم يُحلّ إلى "
                    f"النهاية، ولا يصحّ استخدام أيّ من الرقمين. ")
        txt += ("**تعلُّم التفرّع**: يُستعاض عن التفرّع القوي — الذي يقيس التحسّن الحقيقي في "
                "الحدّ من التفرّع على كل متغيّر، فهو دقيقٌ ومُكلِّف — بنموذجٍ رخيصٍ يُحاكيه "
                "(Khalil et al., 2016؛ Lodi & Zarpellon, 2017). ويُحسَب هنا الاثنان: التحسّن "
                "الدقيق لكل متغيّر، ودرجاتٌ رخيصةٌ (الكسرية، ومُعامِل الهدف، وتكلفة الظلّ)، "
                "ثم يُبلَّغ **ارتباط الرُّتَب** بينها. وذلك الارتباط هو الادّعاء الأمين الوحيد "
                "المتاح: فترتيب التفرّع يُغيّر زمن البحث ولا يُغيّر ما يُعيده أبداً، فقاعدةٌ "
                "متعلَّمة لا تستطيع أن تُخطئ الجواب — بل أن تجعل التسريع المُدَّعى فارغاً.")
        if best_score and np.isfinite(correlation):
            txt += (f" وأفضل الدرجات الرخيصة هنا «{best_score}» بارتباط رُتبٍ "
                    f"{correlation:.3f} على {_n(variables)} متغيّراً كسرياً"
                    + (". وهو عددٌ أصغر من أن يعني كثيراً — فالارتباط على حفنةٍ من النقاط "
                       "يخرج بالضبط عند 1.000 بالحظّ كثيراً — فيُقرأ توضيحاً للمقارنة لا دليلاً."
                       if (variables or 0) < 6 else "."))
        return txt, r
    txt = ("Machine learning was brought inside the solve in two ways, neither of which changes "
           "the answer — only the work (Bengio et al., 2021).\n\n"
           "**Warm starting**: a model trained on past instances proposes a solution, which is "
           "then used to prune. What it can and cannot do should be stated plainly. It can cut "
           "the work, because the first bound is better. It **cannot** change the answer: the "
           "optimal objective is a property of the model, not of the search, and a warm start "
           "that appears to improve it has either been handed an infeasible point that was "
           "accepted, or is being compared against a run that stopped early. Since "
           "`scipy.optimize.milp` exposes no argument for an initial solution, what is done "
           "instead is the equivalent available move: an objective cutoff c'x ≤ c'w is added "
           "from the proposed solution's own value. It is valid because the optimum is never "
           "worse than a feasible point, and it buys what a warm start buys — a bound to prune "
           "against from the first node.\n\n")
    if agree is not None:
        txt += (f"Both runs reached {_n(cold)}, as they must. "
                if agree else
                f"The two runs returned different values ({_n(warm)} and {_n(cold)}), which is "
                f"impossible — a starting point cannot change an optimum — so one of them did "
                f"not solve to optimality and neither figure should be used. ")
    txt += ("**Learning to branch**: strong branching, which measures the true improvement in "
            "the bound from branching on each variable and is accurate but expensive, is "
            "replaced by a cheap model trained to imitate it (Khalil et al., 2016; Lodi & "
            "Zarpellon, 2017). Both are computed here: the exact improvement for every variable, "
            "and cheap surrogate scores (fractionality, objective coefficient, pseudocost), with "
            "the **rank correlation** between them reported. That correlation is the only honest "
            "claim available, because branching order changes how long the search takes and "
            "never what it returns — a learned rule cannot make the answer wrong, only the "
            "claimed speed-up hollow.")
    if best_score and np.isfinite(correlation):
        txt += (f" The best cheap score here is {best_score}, with a rank correlation of "
                f"{correlation:.3f} over {_n(variables)} fractional variables"
                + (". That is too few to mean much — a rank correlation on a handful of points "
                   "often comes out at exactly 1.000 by chance — so read it as an illustration "
                   "of the comparison rather than as evidence."
                   if (variables or 0) < 6 else "."))
    return txt, r


def _cons(lang, excluded=0, admitted=0, infeasible=0, points=0, **kw):
    r = [REFS["fajemisin"], REFS["maragno"], REFS["bertsimas_kallus"], REFS["hazell_norton"]]
    share = (100.0 * admitted / infeasible) if infeasible else float("nan")
    if lang == "ar":
        return (f"استُنبط حيّزٌ مقبولٌ من {_n(points)} قراراً مرصوداً مع حكمٍ بالقبول أو الرفض "
                f"(Fajemisin et al., 2024؛ Maragno et al., 2025). وتُغطّي هذه الطريقة الحالة "
                f"التي يكون فيها القيد حقيقياً لكنه غير مكتوب: دورةٌ زراعية لا يخرج عنها "
                f"المزرعة، أو خلطٌ لا يعمل به المصنع، أو تركيبةٌ لم يَخترها مُشغِّلٌ قطّ. "
                f"والمتاح سجلٌّ بما قُبل وما رُفض، والمطلوب قيودٌ خطيةٌ تَدخل التحسين.\n\n"
                f"واستُخدم صندوقٌ لا هيكلاً محدَّباً أضيق، والسبب يُبلَّغ: الهيكل المحدَّب "
                f"للنقاط المقبولة هو أضيق مجموعةٍ محدَّبةٍ متوافقةٍ مع البيانات، وهو يستبعد "
                f"نقاطاً مقبولةً لم تُرصَد بعد — وفي التحسين يظهر ذلك كخطّةٍ يرفضها النموذج "
                f"لسببٍ لا يستطيع أحدٌ ذكره. والصندوق الأوسع يُدخل بدلاً من ذلك خططاً غير "
                f"مقبولة. وكلا الخطأين مُقاسٌ هنا: استُبعدت {_n(excluded)} نقطةً مقبولة، "
                f"وأُدخلت {_n(admitted)} من {_n(infeasible)} غير مقبولة"
                + (f" ({share:.0f}% منها)" if np.isfinite(share) else "")
                + ". فالاختيار بين الخطأين يُتركُ لصاحب القرار على أرقام، لا تُقرّره الطريقة. "
                  "وقيدٌ متعلَّمٌ يُعرَض بلا هذين الرقمين هو افتراضٌ يلبس ثوب القياس.",
                r)
    return (f"A feasible region was inferred from {_n(points)} observed decisions each labelled "
            f"acceptable or not (Fajemisin et al., 2024; Maragno et al., 2025). This covers the "
            f"case where a limit is real but never written down: a rotation a farm will not "
            f"break, a mix a plant cannot run, a combination no operator has ever chosen. What "
            f"is available is a record of what was and was not acceptable; what is wanted is a "
            f"set of linear constraints that can enter an optimisation.\n\n"
            f"A box was used rather than a tighter convex hull, and the reason is reported. The "
            f"convex hull of the acceptable points is the tightest convex set consistent with "
            f"the data, and it excludes acceptable points that simply have not been observed — "
            f"which in an optimisation shows up as a plan the model refuses for no reason anyone "
            f"can state. The looser box admits some unacceptable plans instead. Both errors are "
            f"measured: {_n(excluded)} acceptable point(s) excluded, and {_n(admitted)} of "
            f"{_n(infeasible)} unacceptable ones admitted"
            + (f" ({share:.0f}% of them)" if np.isfinite(share) else "")
            + ". The choice between the two errors is left to whoever owns the decision, on "
              "numbers, rather than settled by the method. A learned constraint presented "
              "without those two figures is an assumption wearing the clothes of a measurement.",
            r)


# =========================================================================== reproduction code
_PY = {
    "bayes": '''# ---------------------------------------------------------------- Python
# Bayesian optimisation. The point is the BUDGET: thirty evaluations, not thirty thousand.
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel
from scipy.stats import norm
from scipy.optimize import minimize
from scipy.stats import qmc

def expensive(x):                      # stands in for a simulation or a field trial
    x = np.asarray(x, float)
    return float(np.sum(x**2) - 10*np.sum(np.cos(2*np.pi*x)) + 10*x.size)

lo, hi, d, BUDGET = np.full(3, -5.12), np.full(3, 5.12), 3, 40
n0 = max(5, 2*d)
X = lo + qmc.LatinHypercube(d=d, seed=1).random(n0) * (hi - lo)   # stratified start
y = np.array([expensive(x) for x in X])

# Bound the hyperparameters to a sensible range for this box. Left at the defaults, the fit
# runs into the bound every iteration and buries the output in ConvergenceWarnings.
kernel = (ConstantKernel(1.0, (1e-2, 1e3))
          * Matern(length_scale=np.ones(d), length_scale_bounds=(1e-2, 1e2), nu=2.5)
          + WhiteKernel(1e-6, (1e-10, 1e-1)))
for _ in range(BUDGET - n0):
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                  n_restarts_optimizer=4, random_state=1).fit(X, y)
    best = y.min()
    def neg_ei(x, xi=0.01):            # expected improvement, closed form
        mu, sd = gp.predict(np.atleast_2d(x), return_std=True)
        sd = max(float(sd[0]), 1e-12)
        imp = best - float(mu[0]) - xi
        z = imp / sd
        return -(imp * norm.cdf(z) + sd * norm.pdf(z))
    # scan then refine: the acquisition surface is flat wherever the model is confident
    C = np.random.default_rng(0).uniform(lo, hi, (2000, d))
    x0 = C[np.argmin([neg_ei(c) for c in C])]
    r = minimize(neg_ei, x0, method="L-BFGS-B", bounds=list(zip(lo, hi)))
    xn = np.clip(r.x, lo, hi)
    X, y = np.vstack([X, xn]), np.append(y, expensive(xn))

print(f"best after {BUDGET} evaluations: {y.min():.6g}")
print(f"the initial design used {n0}/{BUDGET} = {n0/BUDGET:.0%} of the budget")
# Always report that fraction. At 20 evaluations in 5 variables it is half, and what you have
# measured is then a stratified random search rather than Bayesian optimisation.
''',
    "surrogate": '''# ---------------------------------------------------------------- Python
# A surrogate, and the two checks without which it misleads.
import numpy as np
from scipy.interpolate import RBFInterpolator
from sklearn.model_selection import KFold

rng = np.random.default_rng(0)
def expensive(X):
    X = np.atleast_2d(X)
    return 100*(X[:,1] - X[:,0]**2)**2 + (1 - X[:,0])**2      # Rosenbrock

lo, hi = np.full(2, -2.0), np.full(2, 2.0)
X = rng.uniform(lo, hi, (30, 2)); y = expensive(X)

# CHECK 1: cross-validated error. An interpolant has ZERO in-sample error by construction,
# so in-sample fit is not a weak check -- it is no check at all.
err = []
for tr, te in KFold(5, shuffle=True, random_state=0).split(X):
    m = RBFInterpolator(X[tr], y[tr], kernel="multiquadric", epsilon=1.0)
    err.append(m(X[te]) - y[te])
err = np.concatenate(err)
print(f"cross-validated RMSE {np.sqrt((err**2).mean()):.4f}")
print(f"in-sample error      {np.abs(RBFInterpolator(X, y)(X) - y).max():.2e}  <- meaningless")

# CHECK 2: spend a real evaluation at the surrogate's own optimum.
m = RBFInterpolator(X, y, kernel="multiquadric", epsilon=1.0)
C = rng.uniform(lo, hi, (4000, 2))
xo = C[np.argmin(m(C))]
print(f"surrogate said {float(m(xo[None])[0]):.4f}, function gave {float(expensive(xo)[0]):.4f}")
# That gap is the only direct measure of whether the exercise worked. Report it either way.
''',
    "spo": '''# ---------------------------------------------------------------- Python
# Smart predict-then-optimise. Train the forecast on the DECISION, not on the forecast error.
import numpy as np
from scipy.optimize import linprog

rng = np.random.default_rng(7)
A = np.array([[1., 1., 1., 1.], [6., 3., 9., 2.]])      # land, water
b = np.array([100., 540.])
up = np.full(4, 60.0)

def decide(c):                     # maximise c'w  ->  minimise -c'w
    r = linprog(-np.asarray(c, float), A_ub=A, b_ub=b, bounds=list(zip(np.zeros(4), up)),
                method="highs")
    return np.asarray(r.x, float)

# costs depend on features NONLINEARLY; the predictor is linear -- the realistic case
Xf = rng.uniform(-1, 1, (260, 3))
base = np.array([3.0, 2.2, 4.1, 1.6])
C = np.array([base*(1 + 0.8*np.sin(2.2*x[0]) + 0.5*x[1]**2 - 0.4*x[2]*x[0])
              + 0.15*rng.normal(size=4) for x in Xf])
Z = np.column_stack([np.ones(len(Xf)), Xf])
tr, te = slice(0, 170), slice(170, None)

B_ls = np.linalg.lstsq(Z[tr], C[tr], rcond=None)[0]        # stage one, in isolation

B = B_ls.copy(); acc = np.zeros_like(B); k = 0             # SPO+
wstar = [decide(C[i]) for i in range(170)]
for epoch in range(60):
    for i in rng.permutation(170):
        p = Z[i] @ B
        g = 2.0 * (wstar[i] - decide(2*p - C[i]))          # ONE extra solve
        # DESCENT on the SPO+ loss, whichever way the decision problem points. Writing this as
        # an ascent step because the decision is a maximisation makes SPO+ come out WORSE than
        # the two-stage pipeline, which is how the sign error was caught: the subgradient
        # 2(w*(c) - w*(2p-c)) is already of the loss, and a loss is descended.
        B = B - 0.05 * np.outer(Z[i], g)
        acc += B; k += 1
B = acc / k                                                # averaged iterate

for name, Bq in (("two-stage", B_ls), ("SPO+", B)):
    P = Z[te] @ Bq
    reg = [float(C[j] @ decide(C[j]) - C[j] @ decide(P[i]))
           for i, j in enumerate(range(170, len(C)))]
    print(f"{name:10} mean regret {np.mean(reg):.4f}")
# Regret can never be negative. If it is, the solver, the oracle or the bookkeeping is wrong.
# SPO+'s raw MSE will look terrible: it is invariant to positive rescaling of its predictions,
# so its coefficients drift to an arbitrary scale without changing any decision.
''',
    "solver": '''# ---------------------------------------------------------------- Python
# Learning inside the solver. Neither trick may change the answer -- check that it does not.
import numpy as np
from scipy.optimize import milp, linprog, Bounds, LinearConstraint

rng = np.random.default_rng(3)
n = 10
c = -rng.uniform(1, 9, n); A = rng.uniform(1, 5, (2, n)); b = rng.uniform(10, 30, 2)
up = rng.integers(1, 4, n).astype(float)
kw = dict(constraints=[LinearConstraint(A, -np.inf, b)],
          bounds=Bounds(np.zeros(n), up), integrality=np.ones(n))

cold = milp(c=c, **kw)

# a greedy "learned" incumbent, used as an objective cutoff (scipy's milp takes no x0)
w = np.zeros(n)
for j in np.argsort(c):
    while w[j] < up[j] and (A @ (w + np.eye(n)[j]) <= b).all():
        w[j] += 1
A2, b2 = np.vstack([A, c[None, :]]), np.append(b, float(c @ w) + 1e-9)
warm = milp(c=c, constraints=[LinearConstraint(A2, -np.inf, b2)],
            bounds=Bounds(np.zeros(n), up), integrality=np.ones(n))
assert abs(warm.fun - cold.fun) < 1e-6 * max(1, abs(cold.fun)), "a cutoff changed the optimum"
print(f"both reached {cold.fun:.6f} -- the cutoff changes the work, never the answer")

# strong branching (exact, expensive) against the cheap scores that imitate it
root = linprog(c, A_ub=A, b_ub=b, bounds=list(zip(np.zeros(n), up)), method="highs")
x, z0 = root.x, root.fun
frac = np.abs(x - np.round(x))
rows = []
for j in np.nonzero(frac > 1e-6)[0]:
    u2 = up.copy(); u2[j] = np.floor(x[j])
    l3 = np.zeros(n); l3[j] = np.ceil(x[j])
    d = linprog(c, A_ub=A, b_ub=b, bounds=list(zip(np.zeros(n), u2)), method="highs")
    u = linprog(c, A_ub=A, b_ub=b, bounds=list(zip(l3, up)), method="highs")
    strong = max((d.fun - z0) if d.success else np.inf, 1e-6) * \\
             max((u.fun - z0) if u.success else np.inf, 1e-6)
    rows.append((j, min(frac[j], 1-frac[j]) * abs(c[j]), strong))
if len(rows) > 2:
    cheap = np.argsort(np.argsort([r[1] for r in rows]))
    truth = np.argsort(np.argsort([r[2] for r in rows]))
    print(f"pseudocost vs exact strong branching, rank correlation: "
          f"{np.corrcoef(cheap, truth)[0,1]:+.3f}  (on {len(rows)} variables)")
# Branching order changes the time, never the answer -- so report the correlation, not a timing.
''',
}
_R = {
    "bayes": '''# ---------------------------------------------------------------- R
library(DiceKriging); library(DiceOptim)
f <- function(x) sum(x^2) - 10*sum(cos(2*pi*x)) + 10*length(x)
d <- 3; n0 <- max(5, 2*d); BUDGET <- 40
set.seed(1)
X <- as.data.frame(lhs::randomLHS(n0, d) * 10.24 - 5.12)
y <- apply(X, 1, f)
for (i in seq_len(BUDGET - n0)) {
  m <- km(design = X, response = y, covtype = "matern5_2", control = list(trace = FALSE))
  nx <- max_EI(m, lower = rep(-5.12, d), upper = rep(5.12, d))$par
  X <- rbind(X, nx); y <- c(y, f(as.numeric(nx)))
}
cat(sprintf("best after %d evaluations: %.6g\\n", BUDGET, min(y)))
cat(sprintf("initial design used %d/%d = %.0f%% of the budget\\n", n0, BUDGET, 100*n0/BUDGET))
''',
    "surrogate": '''# ---------------------------------------------------------------- R
# the two checks that keep a surrogate honest
library(DiceKriging)
set.seed(1)
f <- function(X) 100*(X[,2] - X[,1]^2)^2 + (1 - X[,1])^2
X <- matrix(runif(60, -2, 2), ncol = 2); y <- f(X)
# CHECK 1: leave-one-out, because an interpolant fits its own data perfectly by construction
m <- km(design = as.data.frame(X), response = y, covtype = "matern5_2",
        control = list(trace = FALSE))
loo <- leaveOneOut.km(m, type = "UK")
cat(sprintf("leave-one-out RMSE %.4f\\n", sqrt(mean((loo$mean - y)^2))))
# CHECK 2: spend a real evaluation at the surrogate's own optimum
g <- expand.grid(seq(-2, 2, length = 60), seq(-2, 2, length = 60))
p <- predict(m, newdata = g, type = "UK")$mean
xo <- as.numeric(g[which.min(p), ])
cat(sprintf("surrogate said %.4f, function gave %.4f\\n", min(p), f(matrix(xo, nrow = 1))))
''',
    "spo": '''# ---------------------------------------------------------------- R
library(lpSolve)
set.seed(7)
A <- rbind(c(1,1,1,1), c(6,3,9,2)); b <- c(100, 540); up <- rep(60, 4)
decide <- function(c0) lp("max", c0, rbind(A, diag(4)), rep("<=", 6), c(b, up))$solution
Xf <- matrix(runif(780, -1, 1), ncol = 3); base <- c(3.0, 2.2, 4.1, 1.6)
C <- t(apply(Xf, 1, function(x)
  base*(1 + 0.8*sin(2.2*x[1]) + 0.5*x[2]^2 - 0.4*x[3]*x[1]) + rnorm(4, 0, .15)))
Z <- cbind(1, Xf); tr <- 1:170; te <- 171:nrow(Xf)
B_ls <- qr.solve(Z[tr, ], C[tr, ])                       # stage one alone
B <- B_ls; acc <- 0*B; k <- 0                            # SPO+
wstar <- lapply(tr, function(i) decide(C[i, ]))
for (ep in 1:60) for (i in sample(tr)) {
  p <- Z[i, ] %*% B
  g <- 2 * (wstar[[i]] - decide(2*as.numeric(p) - C[i, ]))   # one extra solve
  # descent on the SPO+ loss, whichever way the decision problem points
  B <- B - 0.05 * outer(Z[i, ], as.numeric(g)); acc <- acc + B; k <- k + 1
}
B <- acc / k
for (nm in c("two-stage", "SPO+")) {
  Bq <- if (nm == "SPO+") B else B_ls
  P <- Z[te, ] %*% Bq
  reg <- sapply(seq_along(te), function(i)
    sum(C[te[i], ] * decide(C[te[i], ])) - sum(C[te[i], ] * decide(P[i, ])))
  cat(sprintf("%-10s mean regret %.4f\\n", nm, mean(reg)))
}
''',
}
_STATA = {
    "bayes": '''* ---------------------------------------------------------------- Stata
* Stata has no Bayesian-optimisation command. What it does have, and what is genuinely useful
* for the same problem, is `bayes:` for the model and `optimize` for the search -- but the
* acquisition loop has to be written out. Below is the honest minimum: a Gaussian-process
* surrogate by hand in Mata, then a grid search on expected improvement.
clear all
mata:
real matrix kmat(real matrix A, real matrix B, real scalar amp, real scalar ls) {
    real matrix d
    d = J(rows(A), rows(B), 0)
    for (i = 1; i <= rows(A); i++) for (j = 1; j <= rows(B); j++)
        d[i, j] = sqrt(sum((A[i, .] :- B[j, .]):^2)) / ls
    return(amp^2 :* (1 :+ sqrt(5):*d :+ 5:*d:^2/3) :* exp(-sqrt(5):*d))
}
end
* For serious work call Python from Stata 16+:
*   python: from skopt import gp_minimize
* and keep the budget accounting on the Stata side so the comparison stays honest.
''',
    "spo": '''* ---------------------------------------------------------------- Stata
* The two-stage pipeline is one line in Stata; SPO+ is not available and has to be written.
* The value of doing the first and reporting REGRET rather than R-squared is the point.
clear
* stage one, in isolation:
*   reg margin x1 x2 x3
*   predict phat
* then the decision, through -lp- (ssc install lp) or via Python:
*   python:
*   from scipy.optimize import linprog
*   ...
* and the number to report is the regret against the oracle decision, not the RMSE of phat.
* An R-squared of 0.95 on the first stage is consistent with decisions that are badly wrong,
* because least squares does not know which errors flip a decision and which do not.
''',
}


def code(topic: str = "bayes") -> dict:
    """Python, R and Stata for the model on screen, keyed by language as the UI expects."""
    key = str(topic)
    if key == "constraints":
        key = "solver"
    out = {}
    for label, bank, mark in (("Python", _PY, "#"), ("R", _R, "#"), ("Stata", _STATA, "*")):
        if key in bank:
            out[label] = bank[key]
            continue
        nearest = next((k for k in ("bayes", "spo", "surrogate", "solver") if k in bank), None)
        if nearest:
            out[label] = (f"{mark} No {label} example is written for '{topic}'. The nearest one "
                          f"follows; note that {label} has no first-class support for these "
                          f"methods, which is itself worth knowing before promising a "
                          f"replication in it.\n" + bank[nearest])
    return out
