# ==========================================
# Aetheris Research - v2.0.7 methodology, references and code for robust and fuzzy optimisation
# ==========================================
"""Reporting for robust counterparts, ambiguity sets, chance constraints and fuzzy programming."""
from __future__ import annotations

import numpy as np

REFS = {
    # --------------------------------------------------------------- robust optimisation
    "soyster": "Soyster, A. L. (1973). Convex programming with set-inclusive constraints and "
               "applications to inexact linear programming. Operations Research, 21(5), "
               "1154–1157.",
    "bental98": "Ben-Tal, A. & Nemirovski, A. (1998). Robust convex optimization. Mathematics of "
                "Operations Research, 23(4), 769–805.",
    "bental00": "Ben-Tal, A. & Nemirovski, A. (2000). Robust solutions of linear programming "
                "problems contaminated with uncertain data. Mathematical Programming, 88(3), "
                "411–424.",
    "bertsimas_sim04": "Bertsimas, D. & Sim, M. (2004). The price of robustness. Operations "
                       "Research, 52(1), 35–53.",
    "bertsimas_sim03": "Bertsimas, D. & Sim, M. (2003). Robust discrete optimization and network "
                       "flows. Mathematical Programming, 98(1–3), 49–71.",
    "bental_book": "Ben-Tal, A., El Ghaoui, L. & Nemirovski, A. (2009). Robust Optimization. "
                   "Princeton University Press.",
    "bertsimas_survey": "Bertsimas, D., Brown, D. B. & Caramanis, C. (2011). Theory and "
                        "applications of robust optimization. SIAM Review, 53(3), 464–501.",
    "gorissen": "Gorissen, B. L., Yanıkoğlu, İ. & den Hertog, D. (2015). A practical guide to "
                "robust optimization. Omega, 53, 124–137.",
    # --------------------------------------------------------------- chance constraints
    "charnes59": "Charnes, A. & Cooper, W. W. (1959). Chance-constrained programming. Management "
                 "Science, 6(1), 73–79.",
    "miller65": "Miller, B. L. & Wagner, H. M. (1965). Chance constrained programming with joint "
                "constraints. Operations Research, 13(6), 930–945.",
    "prekopa": "Prékopa, A. (1995). Stochastic Programming. Kluwer.",
    "nemirovski_shapiro": "Nemirovski, A. & Shapiro, A. (2006). Convex approximations of chance "
                          "constrained programs. SIAM Journal on Optimization, 17(4), 969–996.",
    "luedtke": "Luedtke, J. & Ahmed, S. (2008). A sample approximation approach for optimization "
                "with probabilistic constraints. SIAM Journal on Optimization, 19(2), 674–699.",
    "calafiore": "Calafiore, G. & Campi, M. C. (2005). Uncertain convex programs: randomized "
                 "solutions and confidence levels. Mathematical Programming, 102(1), 25–46.",
    "scarf58": "Scarf, H. (1958). A min-max solution of an inventory problem. In Arrow, Karlin & "
               "Scarf (eds), Studies in the Mathematical Theory of Inventory and Production. "
               "Stanford University Press.",
    # --------------------------------------------------------------- distributionally robust
    "delage": "Delage, E. & Ye, Y. (2010). Distributionally robust optimization under moment "
              "uncertainty with application to data-driven problems. Operations Research, 58(3), "
              "595–612.",
    "wiesemann": "Wiesemann, W., Kuhn, D. & Sim, M. (2014). Distributionally robust convex "
                 "optimization. Operations Research, 62(6), 1358–1376.",
    "mohajerin": "Mohajerin Esfahani, P. & Kuhn, D. (2018). Data-driven distributionally robust "
                 "optimization using the Wasserstein metric. Mathematical Programming, 171(1–2), "
                 "115–166.",
    "gao_kleywegt": "Gao, R. & Kleywegt, A. J. (2023). Distributionally robust stochastic "
                    "optimization with Wasserstein distance. Mathematics of Operations Research, "
                    "48(2), 603–655.",
    "kuhn_tutorial": "Kuhn, D., Mohajerin Esfahani, P., Nguyen, V. A. & Shafieezadeh-Abadeh, S. "
                     "(2019). Wasserstein distributionally robust optimization: theory and "
                     "applications in machine learning. INFORMS TutORials, 130–166.",
    "rahimian": "Rahimian, H. & Mehrotra, S. (2022). Frameworks and results in distributionally "
                "robust optimization. Open Journal of Mathematical Optimization, 3, 1–85.",
    # --------------------------------------------------------------- fuzzy programming
    "bellman_zadeh": "Bellman, R. E. & Zadeh, L. A. (1970). Decision-making in a fuzzy "
                     "environment. Management Science, 17(4), B141–B164.",
    "zimmermann76": "Zimmermann, H.-J. (1976). Description and optimization of fuzzy systems. "
                    "International Journal of General Systems, 2(4), 209–215.",
    "zimmermann78": "Zimmermann, H.-J. (1978). Fuzzy programming and linear programming with "
                    "several objective functions. Fuzzy Sets and Systems, 1(1), 45–55.",
    "tanaka": "Tanaka, H., Okuda, T. & Asai, K. (1974). On fuzzy mathematical programming. "
              "Journal of Cybernetics, 3(4), 37–46.",
    "lai_hwang": "Lai, Y.-J. & Hwang, C.-L. (1992). Fuzzy Mathematical Programming: Methods and "
                 "Applications. Springer.",
    "inuiguchi": "Inuiguchi, M. & Ramík, J. (2000). Possibilistic linear programming: a brief "
                 "review of fuzzy mathematical programming. Fuzzy Sets and Systems, 111(1), 3–28.",
    "zadeh65": "Zadeh, L. A. (1965). Fuzzy sets. Information and Control, 8(3), 338–353.",
    "dubois": "Dubois, D. & Prade, H. (1988). Possibility Theory: An Approach to Computerized "
              "Processing of Uncertainty. Plenum Press.",
    # --------------------------------------------------------------- applications
    "pannell": "Pannell, D. J. (1997). Sensitivity analysis of normative economic models. "
               "Agricultural Economics, 16(2), 139–152.",
    "hazell_norton": "Hazell, P. B. R. & Norton, R. D. (1986). Mathematical Programming for "
                     "Economic Analysis in Agriculture. Macmillan.",
    "birge_louveaux": "Birge, J. R. & Louveaux, F. (2011). Introduction to Stochastic "
                      "Programming (2nd ed.). Springer.",
}


def _n(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    if not np.isfinite(v):
        return "—"
    return f"{v:,.0f}" if abs(v) >= 1000 or (abs(v - round(v)) < 1e-9 and abs(v) >= 1) \
        else f"{v:,.4g}"


def methodology(topic: str, lang: str = "en", **kw) -> tuple[str, list]:
    """The methodology paragraph and its references, in English or Arabic.

    The first parameter is named `topic`, not `kind`, so a reporter below may take a `kind` of its
    own — the robust counterparts do — without colliding with it.
    """
    lang = "ar" if str(lang).lower().startswith("ar") else "en"
    return {"robust": _rob, "bound": _bnd, "chance": _chc, "dro": _dro, "saa": _saa,
            "compare": _cmp, "soft": _sft, "alphacuts": _acut, "sweep": _swp}[topic](lang, **kw)


def _rob(lang, kind="box", objective=0.0, nominal_obj=0.0, price=0.0, pct=0.0, gamma=None,
         omega=None, n_uncertain=0, tight=0, conic_gap=None):
    en = (f"The robust objective is {_n(objective)} against the nominal {_n(nominal_obj)}: the "
          f"price of robustness is {_n(price)}, or {pct:.2f}%. "
          "A linear programme takes its coefficients as facts, and they are not facts. Worse, its "
          "optimal solution characteristically sits exactly on several constraints at once, which "
          "is the most fragile point in the feasible region — so the optimum of a deterministic "
          "model is precisely the solution most likely to be infeasible when a number moves. "
          "Adding a safety margin afterwards does not fix that, because where to put the margin "
          "is itself the decision and has to enter the optimisation. "
          + (f"The box set of Soyster protects against all {n_uncertain} uncertain coefficients "
             "being at their worst simultaneously. That is safe and usually absurd: with many "
             "independent coefficients the probability of every one landing at its extreme "
             "together is not small but nil, so the premium buys protection against an event that "
             "cannot occur. It is reported here as the upper bound on conservatism rather than as "
             "a recommendation. " if kind == "box" else "")
          + (f"The budgeted set of Bertsimas and Sim allows at most Γ = {gamma:g} coefficients per "
             "constraint to deviate fully, with the rest at their nominal values. Γ = 0 recovers "
             "the nominal problem and Γ = n recovers the box, so it is a dial rather than a "
             "doctrine — and crucially the counterpart stays linear the whole way, which is why "
             "this is the form that actually gets used. Γ is not a taste: it can be read off a "
             "tolerated violation probability, and the bound that does so is reported beside this. "
             if str(kind).startswith("budget") else "")
          + (f"The ellipsoidal set of Ben-Tal and Nemirovski with Ω = {omega:g} is the sharpest "
             "form when the deviations are normal, since Ω is then a number of standard "
             "deviations. The common claim that an ellipsoid is less conservative than a box holds "
             "only at Ω ≤ 1, where it is inscribed in the box; at Ω = √k it circumscribes the box "
             "and costs more, so the choice of Ω should come from the tolerable violation "
             "probability rather than from a wish to be less conservative. The counterpart is "
             "conic and is solved here by outer linearisation"
             + (f", leaving a conic violation of {conic_gap:.2e}" if conic_gap is not None else "")
             + " — every iterate satisfies the true constraint, so the answer is never "
               "optimistic. " if str(kind).startswith("ellip") else "")
          + (f"{tight} constraint(s) are tight at the worst case. Those are where the uncertainty "
             "binds, and they are the ones worth measuring better: robustness bought on a "
             "constraint that is slack anyway is free, and on these it is not. "
             if tight else "")
          + "The price of robustness is the whole decision, and it is only half of it. The other "
            "half is the cost of infeasibility — what it actually means to run out of water in "
            "August — which no optimisation here knows. Reporting the price without that cost "
            "beside it invites the reader to treat a smaller price as a better answer, and it is "
            "not.")
    ar = (f"الدالة الهدفية الحصينة {_n(objective)} في مقابل الاسمية {_n(nominal_obj)}: فثمن "
          f"الحصانة {_n(price)}، أي {pct:.2f}%. "
          "والبرنامج الخطي يأخذ معاملاته وقائع، وهي ليست وقائع. والأسوأ أن حلّه الأمثل يقع عادةً "
          "على عدة قيودٍ في وقتٍ واحد بالضبط، وهو أهشّ نقطةٍ في منطقة الجدوى — فأمثلُ نموذجٍ حتمي "
          "هو بعينه الحلّ الأرجح أن يصير غير مجدٍ متى تحرك رقم. وإضافة هامش أمانٍ لاحقاً لا تُصلح "
          "ذلك، لأن موضع الهامش هو القرار نفسه ولا بدّ أن يدخل في التحسين. "
          + (f"ومجموعة سويستر الصندوقية تحمي من أن تكون المعاملات غير المؤكدة الـ{n_uncertain} "
             "كلها في أسوأ حالاتها معاً. وذلك آمنٌ وعبثيٌّ عادةً: فمع معاملاتٍ مستقلة كثيرة لا "
             "يكون احتمال هبوط كلٍّ منها عند حدّه الأقصى معاً صغيراً بل معدوماً، فيشتري القسط "
             "حمايةً من حادثةٍ لا يمكن أن تقع. وتُعلَن هنا حدّاً أعلى للتحفّظ لا توصيةً به. "
             if kind == "box" else "")
          + (f"ومجموعة برتسيماس وسيم المُوازَنة تسمح لـΓ = {gamma:g} معاملاً في القيد على الأكثر "
             "بالانحراف كاملاً والبقية على قيمها الاسمية. وΓ = 0 تستعيد المسألة الاسمية وΓ = n "
             "تستعيد الصندوق، فهي مؤشِّرٌ لا عقيدة — والأهمّ أن المُكافِئ يبقى خطياً على الطريق "
             "كله، ولهذا هي الصيغة المستعملة فعلاً. وΓ ليست ذوقاً: تُقرأ من احتمال انتهاكٍ "
             "مقبول، والحدّ الذي يفعل ذلك مُعلَنٌ بجانب هذا. "
             if str(kind).startswith("budget") else "")
          + (f"ومجموعة بن-طال ونميروفسكي الإهليلجية بـΩ = {omega:g} أحدّ الصيغ متى كانت "
             "الانحرافات طبيعية، إذ تكون Ω عدد انحرافاتٍ معيارية. والادعاء الشائع بأن الإهليلج "
             "أقلّ تحفّظاً من الصندوق لا يصحّ إلا عند Ω ≤ 1 حيث يكون محتوىً فيه؛ وعند Ω = √k "
             "يحيط بالصندوق فيكلّف أكثر، فينبغي أن يأتي اختيار Ω من احتمال الانتهاك المقبول لا من "
             "رغبةٍ في تحفّظٍ أقلّ. والمُكافِئ مخروطي ويُحلّ هنا بالتخطيط الخارجي"
             + (f"، فيبقى انتهاكٌ مخروطي {conic_gap:.2e}" if conic_gap is not None else "")
             + " — وكل تكرارٍ يستوفي القيد الحقيقي، فالجواب ليس متفائلاً أبداً. "
               if str(kind).startswith("ellip") else "")
          + (f"و{tight} قيداً مشدودٌ عند أسوأ حالة. وهناك حيث تُلزم اللايقين، وهي الجدير بقياسٍ "
             "أفضل: فالحصانة المُشتراة على قيدٍ راخٍ أصلاً مجانية، وعلى هذه ليست كذلك. "
             if tight else "")
          + "وثمن الحصانة هو القرار كله، وهو نصفه فقط. والنصف الآخر كلفة عدم الجدوى — ما يعنيه "
            "فعلاً نفاد المياه في أغسطس — ولا يعرفها أي تحسينٍ هنا. وإعلان الثمن دون تلك الكلفة "
            "بجانبه يدعو القارئ إلى اعتبار الثمن الأصغر جواباً أفضل، وليس كذلك.")
    refs = [REFS["soyster"], REFS["bertsimas_sim04"], REFS["bental_book"], REFS["gorissen"]]
    if str(kind).startswith("ellip"):
        refs = [REFS["bental98"], REFS["bental00"], REFS["bertsimas_survey"], REFS["gorissen"]]
    return (ar if lang == "ar" else en), refs


def _bnd(lang, n=0, gamma=0.0, bound=0.0, approximation=0.0, target=None, achieved=None):
    en = (f"With {n} independent deviations and Γ = {gamma:g}, the protected constraint is "
          f"violated with probability at most {bound:.4f}; the usual normal approximation gives "
          f"{approximation:.4f}. "
          "The bound assumes only that the deviations are independent and symmetric about zero — "
          "not that they are normal, and that generality is what makes it survive contact with "
          "data that is plainly not normal. It is also what makes Γ choosable rather than "
          "arbitrary: a planner states the violation probability they will accept and reads off "
          "the Γ that delivers it, which is a defensible chain of reasoning in a way that "
          "'we used Γ = 3' is not. "
          + (f"A target of {target:.1%} is met at Γ = {gamma:g}, which actually delivers "
             f"{achieved:.4f}. The gap is because the bound moves in steps as Γ passes each "
             "integer, so the dial is coarser than it looks and quoting the target as the "
             "delivered risk overstates the precision available. "
             if target is not None and achieved is not None else "")
          + "What the bound does not do is tell you the violation probability — it is an upper "
            "limit, and the true rate is usually well below it. A model reported as 'violating at "
            "most 5% of the time' may violate 1% of the time, and the difference matters when the "
            "premium is being justified.")
    ar = (f"مع {n} انحرافاً مستقلاً وΓ = {gamma:g} يُنتهَك القيد المحميّ باحتمال لا يفوق "
          f"{bound:.4f}؛ ويعطي التقريب الطبيعي المعتاد {approximation:.4f}. "
          "ولا يفترض الحدّ إلا أن الانحرافات مستقلة ومتناظرة حول الصفر — لا أنها طبيعية، وذلك "
          "التعميم هو ما يُبقيه صالحاً عند ملامسة بياناتٍ ليست طبيعية بيّناً. وهو أيضاً ما يجعل Γ "
          "قابلةً للاختيار لا اعتباطية: فيُعلن المخطِّط احتمال الانتهاك الذي يقبله ويقرأ Γ التي "
          "تحققه، وتلك سلسلة استدلالٍ قابلة للدفاع بما لا يكون «استعملنا Γ = 3» كذلك. "
          + (f"وهدفٌ قدره {target:.1%} يُستوفى عند Γ = {gamma:g} التي تحقق فعلاً {achieved:.4f}. "
             "والفرق لأن الحدّ يتحرك درجاتٍ كلما جاوزت Γ عدداً صحيحاً، فالمؤشِّر أخشن مما يبدو، "
             "وإعلان الهدف على أنه الخطر المُحقَّق يبالغ في الدقة المتاحة. "
             if target is not None and achieved is not None else "")
          + "والذي لا يفعله الحدّ هو إخبارك باحتمال الانتهاك — فهو حدٌّ أعلى، والمعدل الحقيقي دونه "
            "بكثيرٍ عادةً. ونموذجٌ يُعلَن أنه «يُنتهَك في 5% من الحالات على الأكثر» قد يُنتهَك في "
            "1%، والفرق يهمّ حين يُبرَّر القسط.")
    return (ar if lang == "ar" else en), [REFS["bertsimas_sim04"], REFS["bertsimas_sim03"],
                                          REFS["bertsimas_survey"]]


def _chc(lang, epsilon=0.05, epsilon_each=0.05, joint=False, m=1, kappa=0.0, kappa_normal=0.0,
         kappa_any=0.0, distribution="normal", worst_margin=None):
    en = (f"Each constraint is required to hold with probability at least {1 - epsilon_each:.3%}"
          + (f", and all {m} of them together with probability at least {1 - epsilon:.1%}."
             if joint else ".")
          + " For a single constraint with normally distributed coefficients the counterpart is "
            "exact — the mean use plus a multiple of the standard deviation of that use must stay "
            "within the limit — and the only approximation is the normality itself. "
          + f"The multiplier used is {kappa:.3f}: "
          + (f"the normal quantile z = {kappa_normal:.3f}."
             if distribution == "normal" else
             f"the Chebyshev-Scarf constant √((1−ε)/ε) = {kappa_any:.3f}, which holds for *every* "
             "distribution with this mean and covariance and is attained by a two-point law, so "
             "it cannot be improved without assuming more.")
          + f" Assuming normality costs {kappa_any / max(kappa_normal, 1e-12):.2f} times less "
            f"safety margin than assuming nothing: {kappa_normal:.3f} against {kappa_any:.3f}. "
            "That ratio is the price of the distributional assumption, and it is worth seeing "
            "before deciding the assumption is harmless — it is rarely under two. "
          + ("The joint requirement is enforced by the Bonferroni split ε_i = ε/m, which is "
             "conservative: it ignores the correlation between constraints, so the guarantee is "
             "met with room to spare, usually a great deal of room when the constraints move "
             "together. Ten constraints each safe at 95% can fail jointly far more often than 5% "
             "of the time, so the joint version is not a refinement of the individual one but a "
             "different and stricter requirement. " if joint else
             "These are *individual* guarantees. All of them holding at once is a stricter "
             "requirement and is not implied: ten constraints each safe at 95% can fail jointly "
             "far more often than 5% of the time, and if that is what is meant, the joint option "
             "is the one to use. ")
          + "A chance constraint gives back the ε that was chosen. It does not discover the right "
            "risk, and the ε is a value judgement wearing a decimal point.")
    ar = (f"يُطلَب من كل قيدٍ أن يصحّ باحتمال لا يقلّ عن {1 - epsilon_each:.3%}"
          + (f"، ومن الـ{m} جميعاً أن تصحّ معاً باحتمال لا يقلّ عن {1 - epsilon:.1%}."
             if joint else ".")
          + " ولقيدٍ واحد بمعاملاتٍ موزَّعة طبيعياً يكون المُكافِئ دقيقاً — فالاستخدام المتوسط "
            "زائداً مضاعفاً من انحرافه المعياري يجب أن يبقى داخل الحدّ — والتقريب الوحيد هو "
            "الطبيعية نفسها. "
          + f"والمضاعف المستعمل {kappa:.3f}: "
          + (f"وهو الربيع الطبيعي z = {kappa_normal:.3f}."
             if distribution == "normal" else
             f"وهو ثابت شيبيشيف-سكارف ‎√((1−ε)/ε)‎ = {kappa_any:.3f}، ويصحّ لـ*كل* توزيعٍ له هذا "
             "المتوسط وهذا التغاير، ويُحقَّق بقانونٍ ذي نقطتين، فلا يمكن تحسينه دون افتراض المزيد.")
          + f" وافتراض الطبيعية يكلّف هامش أمانٍ أقلّ بـ"
            f"{kappa_any / max(kappa_normal, 1e-12):.2f} ضعفاً من افتراض لا شيء: "
            f"{kappa_normal:.3f} في مقابل {kappa_any:.3f}. وتلك النسبة ثمن الافتراض التوزيعي، "
            "وتستحق النظر قبل الحكم بأنه غير مؤذٍ — فهي نادراً ما تقلّ عن اثنين. "
          + ("ويُنفَّذ الشرط المشترك بتقسيم بونفيروني ‎ε_i = ε/m‎ وهو متحفّظ: يتجاهل الترابط بين "
             "القيود فيُستوفى الضمان بفسحة، وبفسحةٍ كبيرة عادةً متى تحركت القيود معاً. وعشرة "
             "قيودٍ آمن كلٌّ منها عند 95% قد تخفق معاً أكثر كثيراً من 5% من الوقت، فالصيغة "
             "المشتركة ليست تحسيناً للفردية بل شرطٌ آخر أشدّ. " if joint else
             "وهذه ضماناتٌ *فردية*. وصحّتها كلها معاً شرطٌ أشدّ ولا يلزم عنها: فعشرة قيودٍ آمن "
             "كلٌّ منها عند 95% قد تخفق معاً أكثر كثيراً من 5% من الوقت، وإن كان ذلك هو المقصود "
             "فالخيار المشترك هو ما يُستعمل. ")
          + "والقيد الاحتمالي يُعيد إليك ε التي اخترتها. ولا يكتشف الخطر الصحيح، وε حكم قيمةٍ "
            "يلبس فاصلةً عشرية.")
    refs = [REFS["charnes59"], REFS["prekopa"], REFS["nemirovski_shapiro"]]
    if joint:
        refs.append(REFS["miller65"])
    if distribution != "normal":
        refs.append(REFS["scarf58"])
    return (ar if lang == "ar" else en), refs


def _dro(lang, kind="wasserstein", radius=0.0, norm="2", dual="2", samples=0, sample_mean=0.0,
         penalty=0.0, worst=0.0, epsilon=None):
    if kind == "moment":
        en = ("Moment-based ambiguity admits every distribution with the sample mean and "
              "covariance, and the constraint is enforced for all of them. "
              "One point has to be made plainly because it is often obscured: moment ambiguity "
              "cannot move the worst-case *expectation* of a loss that is linear in the uncertain "
              "vector — that expectation equals the mean whatever the higher moments do. So a "
              "'moment-based robust expected value' is just the sample mean with a longer name. "
              "Moment ambiguity bites through a risk measure or a chance constraint, and that is "
              f"where it is applied here, at ε = {epsilon:g} via the Chebyshev-Scarf bound. "
              "The bound is attained by a two-point distribution, so it is tight: the "
              "conservatism is not an artefact of a loose relaxation but the real cost of "
              "declining to assume a shape.")
        ar = ("يقبل الغموض العزمي كل توزيعٍ له متوسط العينة وتغايرها، ويُنفَّذ القيد لكلها. "
              "ولا بدّ من قول نقطةٍ صراحةً لأنها كثيراً ما تُحجَب: فالغموض العزمي لا يستطيع تحريك "
              "*التوقع* في أسوأ حالةٍ لخسارةٍ خطية في المتجه غير المؤكد — فذلك التوقع يساوي "
              "المتوسط أيّاً فعلت العزوم العليا. فـ«القيمة المتوقعة الحصينة عزمياً» هي متوسط "
              "العينة باسمٍ أطول. والغموض العزمي يَلزم عبر مقياس خطرٍ أو قيدٍ احتمالي، وهناك "
              f"يُطبَّق هنا عند ε = {epsilon:g} بحدّ شيبيشيف-سكارف. والحدّ محقَّقٌ بتوزيعٍ ذي "
              "نقطتين فهو مشدود: فالتحفّظ ليس أثراً لارتخاءٍ في الصياغة بل الكلفة الحقيقية "
              "للامتناع عن افتراض شكل.")
        return (ar if lang == "ar" else en), [REFS["scarf58"], REFS["delage"],
                                              REFS["wiesemann"], REFS["rahimian"]]
    en = (f"A Wasserstein ball of radius ρ = {radius:g} around the empirical distribution of "
          f"{samples} sample(s), with a {norm}-norm transport cost. The worst case is "
          f"{_n(worst)}: the sample mean {_n(sample_mean)} and a penalty of {_n(penalty)}. "
          "For a loss linear in the uncertain vector the worst case over the ball has a closed "
          f"form — the sample mean plus ρ‖x‖ in the dual norm, here the {dual}-norm — and that "
          "identity deserves a pause. It says that distributionally robust optimisation over a "
          "Wasserstein ball *is* norm regularisation: the penalty added to a regression for "
          "stability turns out to be the exact price of distributional ambiguity, not a "
          "convenient fudge. Two literatures that developed separately are describing the same "
          "object. "
          "It also settles how to choose ρ, which is otherwise the method's weak point. ρ is the "
          "radius whose ball plausibly contains the true distribution, and that radius shrinks "
          f"roughly as N^(−1/2); with N = {samples} a radius of that order is defensible, and a ρ "
          "swept as a tuning parameter is not — it turns a statement about sampling error into a "
          "dial for getting the answer one wanted. "
          + ("With ρ = 0 the ball is the empirical distribution itself, so this is the "
             "sample-average problem and nothing has been made robust. "
             if radius <= 1e-12 else "")
          + "The Wasserstein set has one real advantage over moment-based ambiguity that is worth "
            "stating: it is driven by the data rather than by two summary statistics, so it "
            "tightens as the sample grows and does not assume the sample mean and covariance are "
            "themselves known exactly.")
    ar = (f"كرة واسرشتاين بنصف قطر ρ = {radius:g} حول التوزيع التجريبي لـ{samples} عيّنة، بكلفة "
          f"نقلٍ بمعيار {norm}. وأسوأ حالة {_n(worst)}: متوسط العينة {_n(sample_mean)} وجزاءٌ "
          f"{_n(penalty)}. "
          "ولخسارةٍ خطية في المتجه غير المؤكد تكون لأسوأ حالةٍ على الكرة صيغةٌ مغلقة — متوسط "
          f"العينة زائد ρ‖x‖ بالمعيار المرافق، وهو هنا معيار {dual} — وتلك المتطابقة تستحق وقفة. "
          "فهي تقول إن التحسين الحصين الموزَّع على كرة واسرشتاين *هو* تنظيمٌ بالمعيار: فالجزاء "
          "المضاف إلى انحدارٍ لأجل الاستقرار يتبين أنه ثمن الغموض التوزيعي بالضبط لا تلفيقاً "
          "مريحاً. وأدبياتٌ نشأت منفصلةً تصف الشيء نفسه. "
          "وهي تحسم أيضاً كيف تُختار ρ، وهي موضع ضعف الطريقة لولا ذلك. فρ نصف القطر الذي تحوي "
          f"كرته التوزيع الحقيقي على نحوٍ معقول، وذلك النصف يتقلص تقريباً كـ‎N^(−1/2)‎؛ ومع "
          f"N = {samples} يكون نصف قطرٍ من تلك الرتبة قابلاً للدفاع، وρ تُمسَح معلمةَ ضبطٍ ليست "
          "كذلك — فذلك يحوّل قولاً عن خطأ المعاينة إلى مؤشِّرٍ لنيل الجواب المُراد. "
          + ("ومع ρ = 0 تكون الكرة هي التوزيع التجريبي نفسه، فهذه مسألة متوسط العينة ولم يُحصَّن "
             "شيء. " if radius <= 1e-12 else "")
          + "ولمجموعة واسرشتاين ميزةٌ حقيقية على الغموض العزمي تستحق القول: فهي مدفوعةٌ بالبيانات "
            "لا بإحصاءتين ملخِّصتين، فتشتدّ مع نمو العينة ولا تفترض أن متوسط العينة وتغايرها "
            "معلومان بالضبط.")
    return (ar if lang == "ar" else en), [REFS["mohajerin"], REFS["kuhn_tutorial"],
                                          REFS["gao_kleywegt"], REFS["rahimian"]]


def _saa(lang, n_scenarios=0, satisfied=0, required=0, rate=0.0, epsilon=0.1, big_m=0.0,
         objective=0.0, out_of_sample=None):
    en = (f"{satisfied} of {n_scenarios} scenarios are satisfied — {rate:.1%} against the "
          f"{1 - epsilon:.1%} required — at an objective of {_n(objective)}. "
          "No distribution was assumed: the scenarios are the distribution, and that is the "
          "method's whole claim. A binary variable per scenario records whether it is satisfied "
          "and at least ⌈(1−ε)N⌉ of them must be, which makes the problem a mixed-integer "
          "programme. That is the honest cost of not assuming a shape, and it is why the sample "
          "has to be small enough to solve and large enough to mean something — a tension the "
          "method does not resolve. "
          f"The big-M constant is {_n(big_m)}, computed from the variable bounds and the scenarios "
          "rather than guessed. Too small and it silently removes feasible solutions; too large "
          "and the relaxation weakens so the solve crawls for the same answer. Reporting it is "
          "how a reader can tell which mistake was made. "
          + (f"On held-out realisations the solution is infeasible {out_of_sample:.1%} of the "
             f"time, against the {epsilon:.1%} targeted in sample. "
             if out_of_sample is not None else "")
          + "The in-sample satisfaction rate is optimistically biased, and not slightly: these "
            "are the scenarios the solution was fitted to satisfy. A held-out sample is the only "
            "way to estimate the true violation probability, and the gap grows as N falls — with "
            "a small N the in-sample rate says almost nothing at all. Calafiore and Campi give "
            "the sample size at which a scenario solution carries a genuine confidence level, and "
            "it is larger than most applied work uses.")
    ar = (f"{satisfied} من {n_scenarios} سيناريو مُستوفاة — {rate:.1%} في مقابل "
          f"{1 - epsilon:.1%} المطلوبة — عند دالةٍ هدفية {_n(objective)}. "
          "ولم يُفترَض توزيع: فالسيناريوهات هي التوزيع، وذلك ادعاء الطريقة كله. ومتغيرٌ ثنائي لكل "
          "سيناريو يسجّل أهو مُستوفى، ويجب أن تُستوفى ‎⌈(1−ε)N⌉‎ منها على الأقل، فتصير المسألة "
          "برنامجاً مختلطاً. وتلك كلفة عدم افتراض شكلٍ بصدق، ولذلك يجب أن تكون العينة صغيرةً بما "
          "يُحلّ وكبيرةً بما يعني شيئاً — وهو توتّرٌ لا تحلّه الطريقة. "
          f"وثابت big-M يساوي {_n(big_m)}، محسوباً من حدود المتغيرات والسيناريوهات لا مُخمَّناً. "
          "فالصغير جداً يُزيل حلولاً مجدية صمتاً؛ والكبير جداً يُضعف الارتخاء فيزحف الحلّ إلى "
          "الجواب نفسه. وإعلانه هو ما يُمكّن القارئ من معرفة أي الخطأين وقع. "
          + (f"وعلى تحقيقاتٍ محجوزة يكون الحلّ غير مجدٍ في {out_of_sample:.1%} من الحالات، في "
             f"مقابل {epsilon:.1%} المستهدفة في العينة. " if out_of_sample is not None else "")
          + "ومعدل الاستيفاء داخل العينة متحيّزٌ تفاؤلياً، ولا قليلاً: فهذه هي السيناريوهات التي "
            "لوئم الحلّ على استيفائها. والعينة المحجوزة هي السبيل الوحيد إلى تقدير احتمال "
            "الانتهاك الحقيقي، والفجوة تنمو مع صغر N — ومع N صغيرة لا يقول معدل العينة شيئاً "
            "تقريباً. وكالافيوري وكامبي يعطيان حجم العينة الذي يحمل عنده حلُّ السيناريوهات مستوى "
            "ثقةٍ حقيقياً، وهو أكبر مما تستعمله معظم الأعمال التطبيقية.")
    return (ar if lang == "ar" else en), [REFS["luedtke"], REFS["calafiore"],
                                          REFS["nemirovski_shapiro"], REFS["birge_louveaux"]]


def _cmp(lang, draws=0, det_obj=0.0, det_viol=0.0, best_safe=None, best_safe_obj=None,
         price=None, partial=0):
    en = (f"Five approaches, each solved on its own terms, then every solution scored on the same "
          f"{draws} fresh realisations it never saw. That last step is what makes the table worth "
          "anything: an approach that looks best in its own objective and turns out infeasible a "
          "quarter of the time is not best, and nothing in the five optimisation outputs says so. "
          f"The deterministic solution achieves {_n(det_obj)} and is infeasible in "
          f"{det_viol:.1f}% of realisations. "
          + ("That rate is characteristically large and it is not bad luck: the optimum of a "
             "linear programme sits on as many constraints as it has variables, so it is the "
             "point in the feasible region with the least room on every side at once. Optimising "
             "and then hoping is not a strategy. " if det_viol > 20 else
             "That rate is modest here, which happens when the binding constraints have slack in "
             "most realisations — worth knowing, because it means the premium for robustness is "
             "buying less than usual. " if det_viol > 0 else
             "That rate is zero, so either the uncertainty is too small to matter or the binding "
             "constraints are not the uncertain ones. Either way the robust machinery is not "
             "earning its keep here, and saying so is more useful than charging for it. ")
          + (f"Among the approaches that were never infeasible, '{best_safe}' gives the best "
             f"objective at {_n(best_safe_obj)} — a price of {_n(price)} against the "
             "deterministic. " if best_safe else "")
          + (f"{partial} approach(es) reduce the violation rate without eliminating it, which is "
             "often the right answer: full robustness against a set that includes events of "
             "vanishing probability is paid for in every period while the event arrives in none "
             "of them. " if partial else "")
          + "What the table cannot supply is the cost of infeasibility. That number belongs to the "
            "planner — what it actually means to run short of water in August, or to default on a "
            "delivery — and without it the price of robustness is a number with nothing to be "
            "compared against. Picking a default here would be worse than leaving it blank.")
    ar = (f"خمسة مناهج، حُلّ كلٌّ منها بشرطه، ثم قُيّم كل حلٍّ على التحقيقات الجديدة نفسها "
          f"({draws}) التي لم يرها. وتلك الخطوة الأخيرة هي ما يجعل للجدول قيمة: فمنهجٌ يبدو "
          "الأفضل في دالته الهدفية ويتبيّن أنه غير مجدٍ في ربع الحالات ليس الأفضل، ولا شيء في "
          "مُخرَجات التحسين الخمسة يقول ذلك. "
          f"والحلّ الحتمي يبلغ {_n(det_obj)} وهو غير مجدٍ في {det_viol:.1f}% من التحقيقات. "
          + ("وذلك المعدل كبيرٌ عادةً وليس سوء حظ: فأمثلُ برنامجٍ خطي يقع على عددٍ من القيود "
             "بقدر متغيراته، فهو نقطة منطقة الجدوى الأقلّ فسحةً من كل جانبٍ في وقتٍ واحد. "
             "والتحسين ثم الرجاء ليس استراتيجية. " if det_viol > 20 else
             "وذلك المعدل متواضعٌ هنا، ويحدث متى كان للقيود المُلزمة فسحةٌ في معظم التحقيقات — "
             "ويستحق المعرفة، لأن معناه أن قسط الحصانة يشتري أقلّ من المعتاد. " if det_viol > 0
             else
             "وذلك المعدل صفر، فإما أن اللايقين أصغر من أن يهمّ وإما أن القيود المُلزمة ليست غير "
             "المؤكدة. وعلى الحالين لا تكسب آلة الحصانة قوتها هنا، وقول ذلك أنفع من تحصيل ثمنه. ")
          + (f"وبين المناهج التي لم تكن غير مجدية قطّ يعطي «{best_safe}» أفضل دالةٍ هدفية عند "
             f"{_n(best_safe_obj)} — بثمن {_n(price)} في مقابل الحتمي. " if best_safe else "")
          + (f"و{partial} منهجاً يخفض معدل الانتهاك دون إزالته، وهو الجواب الصحيح كثيراً: "
             "فالحصانة التامة في مقابل مجموعةٍ تحوي حوادث احتمالها متلاشٍ تُدفَع في كل فترة "
             "وتأتي الحادثة في لا واحدة منها. " if partial else "")
          + "والذي لا يستطيع الجدول تقديمه هو كلفة عدم الجدوى. فذلك الرقم للمخطِّط — ما يعنيه "
            "فعلاً نقص المياه في أغسطس، أو التخلّف عن تسليم — وبدونه يكون ثمن الحصانة رقماً بلا "
            "ما يُقارَن به. واختيار قيمةٍ افتراضية هنا أسوأ من تركه فارغاً.")
    return (ar if lang == "ar" else en), [REFS["bertsimas_sim04"], REFS["birge_louveaux"],
                                          REFS["gorissen"], REFS["pannell"]]


def _sft(lang, lam=0.0, objective=0.0, z_lower=0.0, z_upper=0.0, obj_satisfaction=0.0,
         worst_constraint="", worst_satisfaction=0.0, m=0):
    en = (f"λ = {lam:.4f}: every soft constraint and the fuzzified objective are satisfied to at "
          "least that degree, and the programme maximised the worst of them. "
          "A constraint written as a single number is almost never what anybody means — what is "
          "meant is that one figure is comfortable, a larger one tolerable with complaint, and a "
          "larger one still out of the question. A crisp programme cannot express that, and the "
          "usual response is to pick a number and add a margin by hand, which hides the judgement "
          "in a constant where nobody can argue with it. Zimmermann's formulation puts the "
          "judgement in the model: each constraint gets a tolerance, its membership falls linearly "
          "across it, and λ is maximised. "
          f"The objective's band runs from {_n(z_lower)} — the crisp optimum at the stated limits "
          f"— to {_n(z_upper)}, reached only if every constraint is stretched fully. The solution "
          f"gives {_n(objective)}, a satisfaction of {obj_satisfaction:.3f}. Both ends come from "
          "solving the crisp problem twice, so the band is derived rather than asserted — which "
          "is the part of the method most implementations skip, and skipping it makes λ "
          "uninterpretable. "
          f"'{worst_constraint}' is the least satisfied at {worst_satisfaction:.3f}, so it is the "
          "one holding λ down: loosening anything else changes nothing until that one moves. That "
          "is the max-min structure doing what it is for, and it is also its limitation — it is "
          "insensitive to how badly the others are doing. "
          + ("λ this close to 1 means the tolerances were generous enough that nothing really "
             "binds, so the crisp problem would have given much the same answer and the fuzzy "
             "apparatus is decoration. " if lam > 0.95 else
             "λ this low means the problem is barely feasible even with the bands, so the "
             "tolerances are carrying the solution — and whether they can bear that weight is a "
             "question about where they came from. " if lam < 0.2 else "")
          + "λ is not a probability and the membership is not a density: λ = 0.8 does not mean an "
            "80% chance of anything. It is a stated degree of acceptability, and its whole "
            "justification is that somebody who knows the system wrote the tolerance down and "
            "will defend it. That makes it weaker than a probability where one can be estimated "
            "and stronger where one cannot — which is the common case for a limit that is "
            "institutional rather than physical.")
    ar = (f"λ = {lam:.4f}: كل قيدٍ مرن والدالة الهدفية المُضبَّبة مستوفاةٌ إلى تلك الدرجة على "
          "الأقل، وقد عظّم البرنامج أسوأها. "
          "والقيد المكتوب رقماً واحداً لا يكاد يكون ما يعنيه أحد — فالمعنيّ أن رقماً مريح، وأكبر "
          "منه مقبولٌ مع تذمّر، وأكبر منه مرفوضٌ أصلاً. ولا يستطيع البرنامج الحادّ التعبير عن "
          "ذلك، والرد المعتاد اختيار رقمٍ وإضافة هامشٍ يدوياً، فيُخفي الحكم في ثابتٍ لا يستطيع "
          "أحد مجادلته. وصياغة زيمرمان تضع الحكم في النموذج: فلكل قيدٍ تفاوت، وتنزل عضويته خطياً "
          "عبره، وتُعظَّم λ. "
          f"ونطاق الدالة الهدفية يمتدّ من {_n(z_lower)} — وهو الأمثل الحادّ عند الحدود المُعلَنة — "
          f"إلى {_n(z_upper)} الذي لا يُبلَغ إلا إن مُدّ كل قيدٍ كاملاً. ويعطي الحلّ "
          f"{_n(objective)} بدرجة استيفاء {obj_satisfaction:.3f}. وطرفا النطاق من حلّ المسألة "
          "الحادّة مرتين، فالنطاق مُشتَقّ لا مُدَّعى — وهو الجزء الذي تُسقطه معظم التطبيقات، "
          "وإسقاطه يجعل λ غير قابلة للتأويل. "
          f"و«{worst_constraint}» أقلّها استيفاءً عند {worst_satisfaction:.3f}، فهو الذي يُبقي λ "
          "منخفضة: فإرخاء أي شيءٍ آخر لا يغيّر شيئاً حتى يتحرك ذاك. وتلك بنية الحدّ الأقصى-الأدنى "
          "تفعل ما وُضعت له، وهي حدّها أيضاً — فهي غير حسّاسة لمدى سوء حال البقية. "
          + ("وλ بهذا القرب من 1 تعني أن التفاوتات كانت سخيّةً بما لا يُلزم شيءٌ حقاً، فالمسألة "
             "الحادّة كانت لتعطي الجواب نفسه تقريباً وآلة الضبابية زينة. " if lam > 0.95 else
             "وλ بهذا الانخفاض تعني أن المسألة بالكاد مجدية حتى بالنطاقات، فالتفاوتات تحمل الحلّ "
             "— وهل تستطيع حمل ذلك الثقل سؤالٌ عن مصدرها. " if lam < 0.2 else "")
          + "وλ ليست احتمالاً والعضوية ليست كثافة: فλ = 0.8 لا تعني فرصةً بنسبة 80% لأي شيء. بل "
            "هي درجة قبولٍ مُعلَنة، وتبريرها كله أن من يعرف النظام كتب التفاوت وسيدافع عنه. وذلك "
            "يجعلها أضعف من الاحتمال حيث يمكن تقديره وأقوى حيث لا يمكن — وهي الحالة الشائعة لحدٍّ "
            "مؤسسيٍّ لا فيزيائي.")
    return (ar if lang == "ar" else en), [REFS["zimmermann78"], REFS["bellman_zadeh"],
                                          REFS["zimmermann76"], REFS["lai_hwang"]]


def _acut(lang, crisp=0.0, width0=None, relative=None, gap1=None, levels=0, infeasible=0):
    en = (f"Triangular fuzzy coefficients, decomposed into interval problems at {levels} "
          "confidence level(s). A triangular number (l, m, u) means m is the value and l and u are "
          "as far as it could plausibly be; at a level α it collapses to "
          "[l + α(m − l), u − α(u − m)], which narrows to the single point m at α = 1. So the "
          "fuzzy programme becomes a family of interval programmes, each with a best and a worst "
          "case. "
          + (f"At α = 1 both ends must equal the crisp optimum of {_n(crisp)}; they differ by "
             f"{gap1:.2e}. That degeneration is the check on the implementation — an α-cut that "
             "does not close at α = 1 has an interval the wrong way round somewhere, and the "
             "answer in the middle looks perfectly reasonable while being wrong. "
             if gap1 is not None else "")
          + (f"At α = 0, taking every coefficient at the limit of what is plausible, the objective "
             f"can be anywhere in a band of width {_n(width0)} — {relative:.1f}% of the crisp "
             "value. If that is wider than the decision can tolerate then no method of "
             "defuzzifying will help: the answer is to measure a coefficient, and the α-cut table "
             "says which one is worth measuring. " if width0 is not None else "")
          + (f"At {infeasible} level(s) one end has no solution. The pessimistic end going "
             "infeasible is informative rather than a failure — it says that at that level of "
             "confidence the constraints may be unsatisfiable, which is a finding about the "
             "problem and not about the method. " if infeasible else "")
          + "The optimistic end takes every coefficient at the value that helps. It is what an "
            "uncritical fuzzy solver reports on its own, and it is the one number here that "
            "should never be quoted alone: it is the best case of the best case, and a paper "
            "reporting it as 'the fuzzy optimum' has reported nothing.")
    ar = (f"معاملات ضبابية مثلثية، مُفكَّكة إلى مسائل فتراتٍ عند {levels} مستوى ثقة. والعدد "
          "المثلثي (l, m, u) يعني أن m هي القيمة وأن l وu أقصى ما يمكن أن تكونه على نحوٍ معقول؛ "
          "وعند مستوى α ينهار إلى ‎[l + α(m − l), u − α(u − m)]‎ الذي يضيق إلى النقطة m وحدها عند "
          "α = 1. فيصير البرنامج الضبابي أسرةً من مسائل الفترات، لكلٍّ منها أفضل حالةٍ وأسوأ حالة. "
          + (f"وعند α = 1 يجب أن يساوي الطرفان الأمثلَ الحادّ {_n(crisp)}؛ وهما يختلفان بمقدار "
             f"{gap1:.2e}. وذلك الانهيار هو التحقق من التطبيق — فقطعُ α الذي لا يُغلَق عند α = 1 "
             "فيه فترةٌ مقلوبة في موضع، والجواب في الوسط يبدو معقولاً تماماً وهو خاطئ. "
             if gap1 is not None else "")
          + (f"وعند α = 0، بأخذ كل معاملٍ عند حدّ ما هو معقول، يمكن أن تكون الدالة الهدفية في أي "
             f"موضعٍ من نطاقٍ عرضه {_n(width0)} — أي {relative:.1f}% من القيمة الحادّة. وإن كان "
             "ذلك أوسع مما يتحمله القرار فلا تُفيد أي طريقة لإزالة الضبابية: فالجواب قياس معامل، "
             "وجدول قطوع α يقول أيّها يستحق القياس. " if width0 is not None else "")
          + (f"وعند {infeasible} مستوى لا يكون لأحد الطرفين حلّ. وذهاب الطرف المتشائم إلى عدم "
             "الجدوى مُعلِمٌ لا إخفاق — فهو يقول إن القيود قد تكون غير مستوفاة عند ذلك المستوى من "
             "الثقة، وتلك نتيجةٌ عن المسألة لا عن الطريقة. " if infeasible else "")
          + "والطرف المتفائل يأخذ كل معاملٍ عند القيمة التي تنفع. وهو ما يُعلنه حلّالٌ ضبابي غير "
            "ناقد وحده، وهو الرقم الوحيد هنا الذي لا ينبغي الاستشهاد به منفرداً أبداً: فهو أفضل "
            "حالة أفضل الحالات، وبحثٌ يُعلنه «الأمثل الضبابي» لم يُعلن شيئاً.")
    return (ar if lang == "ar" else en), [REFS["tanaka"], REFS["zadeh65"], REFS["inuiguchi"],
                                          REFS["dubois"]]


def _swp(lang, low=0.0, high=0.0, steep=False, saturates_at=None):
    en = (f"Scaling every tolerance together moves the objective from {_n(low)} to {_n(high)}. "
          + ("The curve is steep, so the result rests on tolerances somebody chose. That should "
             "be said in the write-up rather than left for a referee to find — and the honest "
             "form of the sentence names who chose them and on what basis. "
             if steep else
             "The curve is shallow, so the tolerances can be argued about without changing the "
             "conclusion. That is worth stating explicitly: it is a robustness claim about the "
             "result, and it is the kind that is usually left implicit and therefore doubted. ")
          + (f"At {saturates_at:g}× the tolerances λ reaches 1: everything is satisfiable at once "
             "and the fuzzy model has stopped doing anything. Past that point the bands are "
             "decoration and the programme is solving the crisp problem with extra steps. "
             if saturates_at is not None else "")
          + "A tolerance is a judgement, and the useful question about a judgement is not whether "
            "it is right but how much the answer depends on it. That is what this sweep answers, "
            "and it is cheaper than defending every tolerance individually.")
    ar = (f"تحجيم كل التفاوتات معاً يُحرّك الدالة الهدفية من {_n(low)} إلى {_n(high)}. "
          + ("والمنحنى شديد الميل، فالنتيجة تقوم على تفاوتاتٍ اختارها أحد. وينبغي قول ذلك في "
             "الكتابة لا تركه لمُحكّمٍ يجده — والصيغة الصادقة للجملة تسمّي من اختارها وعلى أي "
             "أساس. " if steep else
             "والمنحنى ضحل، فيمكن مجادلة التفاوتات دون تغيير الاستنتاج. ويستحق ذلك القول صراحةً: "
             "فهو ادعاء صمودٍ عن النتيجة، وهو من الصنف الذي يُترَك مضمراً عادةً فيُشَكّ فيه. ")
          + (f"وعند {saturates_at:g}× من التفاوتات تبلغ λ الواحد: فكل شيءٍ مستوفىً معاً وقد توقف "
             "النموذج الضبابي عن فعل أي شيء. وبعد تلك النقطة تكون النطاقات زينةً والبرنامج يحلّ "
             "المسألة الحادّة بخطواتٍ زائدة. " if saturates_at is not None else "")
          + "والتفاوت حكم، والسؤال المفيد عن الحكم ليس أهو صحيح بل كم يتوقف الجواب عليه. وذلك ما "
            "يجيبه هذا المسح، وهو أرخص من الدفاع عن كل تفاوتٍ منفرداً.")
    return (ar if lang == "ar" else en), [REFS["pannell"], REFS["zimmermann78"],
                                          REFS["hazell_norton"]]


def code(topic: str) -> dict:
    """Python, R and Stata for the model on screen, with an honest note on what each can do."""
    t = str(topic)
    if t in ("robust", "bound"):
        py = ["from analytics import robust as rb",
              "import numpy as np",
              "# the nominal coefficients, and the half-width of the uncertainty in each",
              "u = rb.Uncertain(",
              "    c=[520, 610, 480],                       # margin per feddan",
              "    A=[[5.5, 7.2, 4.1],                      # water",
              "       [1.0, 1.0, 1.0],                      # land",
              "       [12.0, 9.0, 15.0]],                   # labour days",
              "    b=[19000, 3000, 42000],",
              "    A_hat=[[0.8, 1.1, 0.6],                  # water need is the uncertain row",
              "           [0.0, 0.0, 0.0],                  # land is an identity: certain",
              "           [2.0, 1.5, 2.5]],",
              '    sense="max", names=["wheat", "maize", "clover"],',
              '    rows=["water", "land", "labour"])',
              "",
              'print(rb.nominal(u)["objective"])             # the thing to beat',
              'print(rb.robust(u, "box")["price %"])         # every coefficient at its worst',
              'print(rb.robust(u, "budgeted", gamma=2)["price %"])      # at most 2 deviate',
              'print(rb.robust(u, "ellipsoidal", omega=1.0)["price %"])',
              "",
              "# Gamma is not a taste: read it off the violation probability you will accept",
              'print(rb.gamma_for_risk(n=3, epsilon=0.05))',
              'print(rb.violation_bound(n=3, gamma=2.0))',
              "",
              "# and test every solution on realisations it never saw",
              'print(rb.compare(u, gamma=2.0, omega=1.0, draws=5000)["table"])']
        r = ["# ROI and CVXR both express robust counterparts; CVXR takes the conic form directly",
             "# install.packages(c('CVXR', 'ROI', 'ROI.plugin.glpk'))",
             "library(CVXR)",
             "x <- Variable(3)",
             "c_ <- c(520, 610, 480)",
             "A  <- rbind(c(5.5, 7.2, 4.1), c(1, 1, 1), c(12, 9, 15))",
             "Ah <- rbind(c(0.8, 1.1, 0.6), c(0, 0, 0), c(2, 1.5, 2.5))",
             "b  <- c(19000, 3000, 42000)",
             "",
             "# box (Soyster): A x + Ah |x| <= b. With x >= 0 the absolute value drops out.",
             "box <- Problem(Maximize(t(c_) %*% x),",
             "               list(A %*% x + Ah %*% x <= b, x >= 0))",
             "solve(box)$value",
             "",
             "# ellipsoidal (Ben-Tal/Nemirovski): A x + Omega ||Ah o x||_2 <= b — a genuine",
             "# second-order cone, which CVXR handles natively:",
             "Om <- 1.0",
             "cons <- list(x >= 0)",
             "for (i in 1:3) cons <- c(cons, list(A[i, ] %*% x + Om * p_norm(Ah[i, ] * x, 2) <= b[i]))",
             "solve(Problem(Maximize(t(c_) %*% x), cons))$value",
             "",
             "# budgeted (Bertsimas-Sim) stays linear, which is why it is the one that gets used:",
             "#   A_i x + Gamma_i z_i + sum_j p_ij <= b_i",
             "#   z_i + p_ij >= Ah_ij |x_j|,  p, z >= 0",
             "# Write it out rather than reaching for a package; it is ten lines and the",
             "# reformulation is the thing a reader needs to see."]
        stt = ["* No robust optimisation command in Stata. The box and budgeted counterparts are",
               "* ordinary linear programmes once written out, so -lpsolve- on SSC will run them;",
               "* the ellipsoidal one is conic and belongs in Python or R.",
               "mata:",
               "// box: maximise c'x subject to (A + Ah) x <= b, x >= 0   (valid when x >= 0)",
               "// budgeted: add z_i and p_ij as above and keep it linear",
               "end",
               "* Two things to report whatever the tool:",
               "*  1. the price of robustness, as a percentage of the nominal objective. A robust",
               "*     model without it is a number with nothing to compare it against.",
               "*  2. the out-of-sample violation rate of EVERY solution, including the nominal",
               "*     one, on the same draws. The deterministic optimum is usually infeasible far",
               "*     more often than readers expect, because the optimum of an LP sits on as",
               "*     many constraints as it has variables."]
    elif t == "chance":
        py = ["from analytics import robust as rb",
              "import numpy as np",
              "# mean coefficients, and the covariance of the uncertainty in each constraint",
              "r = rb.chance(",
              "    c=[520, 610, 480],",
              "    A_mean=[[5.5, 7.2, 4.1], [1.0, 1.0, 1.0]],",
              "    b=[19000, 3000],",
              "    A_sd=[[0.8, 1.1, 0.6], [0.0, 0.0, 0.0]],",
              '    epsilon=0.05, sense="max", upper=[2000, 2000, 2000])',
              'print(r["table"])        # the safety margin each constraint carries',
              'print(r["kappa normal"], "vs", r["kappa any"])',
              "",
              "# the same at ε = 5% but assuming NOTHING about the distribution:",
              'rb.chance(..., distribution="any")      # Chebyshev-Scarf, sqrt((1-e)/e)',
              "",
              "# all constraints holding together, not each on its own:",
              'rb.chance(..., joint=True)              # Bonferroni split, conservative']
        r = ["# A chance constraint with normal coefficients is a second-order cone:",
             "#   mu_i'x + z_{1-eps} * sqrt(x' Sigma_i x) <= b_i",
             "library(CVXR)",
             "x <- Variable(3); eps <- 0.05",
             "z <- qnorm(1 - eps)",
             "mu <- c(5.5, 7.2, 4.1); Sig <- diag(c(0.8, 1.1, 0.6)^2)",
             "cons <- list(x >= 0,",
             "             t(mu) %*% x + z * p_norm(chol(Sig) %*% x, 2) <= 19000)",
             "solve(Problem(Maximize(t(c(520, 610, 480)) %*% x), cons))$value",
             "",
             "# The distribution-free version replaces z by sqrt((1-eps)/eps) — the",
             "# Chebyshev-Scarf constant, attained by a two-point law so it cannot be improved:",
             "k_any <- sqrt((1 - eps) / eps)      # 4.359 at eps = 0.05",
             "z                                   # 1.645 at eps = 0.05",
             "# The ratio is the price of assuming normality, and it is 2.6x here. Report both.",
             "",
             "# For JOINT constraints, eps_i = eps/m (Bonferroni) is conservative because it",
             "# ignores the correlation between constraints. Ten constraints each safe at 95%",
             "# can fail jointly far more often than 5% of the time — the joint version is a",
             "# different requirement, not a refinement."]
        stt = ["* Stata has no chance-constrained solver, but the counterpart is a formula and the",
               "* multiplier is one line:",
               "scalar eps = 0.05",
               "display \"normal z    = \" invnormal(1 - eps)",
               "display \"Chebyshev   = \" sqrt((1 - eps) / eps)",
               "display \"price of assuming normality = \" sqrt((1-eps)/eps) / invnormal(1-eps)",
               "* Then the model itself: mu'x + k * sqrt(x' Sigma x) <= b, which is conic and",
               "* belongs in CVXR or cvxpy. For a diagonal Sigma it can be approximated by a",
               "* sequence of linear cuts, which is what this platform does.",
               "* Always report which multiplier was used. 'A 95% chance constraint' means two",
               "* quite different models depending on whether normality was assumed."]
    elif t == "dro":
        py = ["from analytics import robust as rb",
              "import numpy as np",
              "# Wasserstein: a ball around the empirical distribution of the sample",
              "samples = np.array([...])                 # one row per observation",
              'r = rb.dro(c=[1, 1, 1], samples=samples, radius=0.1, norm="2",',
              '           A_fixed=[[1, 1, 1]], b_fixed=[100], sense="min",',
              '           upper=[100, 100, 100])',
              'print(r["sample mean"], r["penalty"], r["worst case"])',
              "",
              "# The identity worth knowing: for a loss linear in the uncertain vector,",
              "#   sup_{P in ball} E_P[a'x] = mean'x + rho * ||x||_dual",
              "# So Wasserstein DRO IS norm regularisation. The ridge penalty added to a",
              "# regression for stability is the exact price of distributional ambiguity.",
              "",
              "# Moment-based ambiguity needs an epsilon, because it CANNOT move the worst-case",
              "# expectation of a linear loss — that equals the mean whatever the higher moments do:",
              'rb.dro(c=[...], samples=samples, kind="moment", epsilon=0.05,',
              '       b_fixed=[19000])']
        r = ["# No mature CRAN package for DRO; the closed form is the practical route",
             "library(CVXR)",
             "x <- Variable(3); rho <- 0.1",
             "mu <- colMeans(samples)",
             "# worst case over a 2-norm Wasserstein ball = mean'x + rho * ||x||_2",
             "obj <- Minimize(t(mu) %*% x + rho * p_norm(x, 2))",
             "solve(Problem(obj, list(sum(x) == 100, x >= 0)))$value",
             "",
             "# the dual norm depends on the transport cost's norm:",
             "#   1-norm cost   -> inf-norm penalty",
             "#   2-norm cost   -> 2-norm penalty   (ridge)",
             "#   inf-norm cost -> 1-norm penalty   (lasso)",
             "# That correspondence is exact, and it means the choice of transport cost is a",
             "# choice of regulariser — so it should be made for a reason, not by default.",
             "",
             "# Choosing rho: it is the radius whose ball plausibly contains the truth, which",
             "# shrinks as N^(-1/2). Sweeping it as a tuning parameter turns a statement about",
             "# sampling error into a dial for getting the answer you wanted. Mohajerin Esfahani",
             "# and Kuhn (2018) give the finite-sample guarantee that fixes it."]
        stt = ["* Nothing in Stata. The Wasserstein closed form is arithmetic, though:",
               "* worst case = mean'x + rho * ||x||_dual",
               "* so the model is a norm-penalised linear programme and the penalty is the price",
               "* of ambiguity rather than a tuning choice.",
               "",
               "* Where Stata is genuinely useful here is estimating the sample moments and",
               "* checking how fast they settle as N grows, which is what rho should be set from:",
               "summarize coefficient, detail",
               "bootstrap r(mean), reps(1000) : summarize coefficient",
               "* The bootstrap standard error of the mean is the right order of magnitude for",
               "* rho. A radius much larger than that is protecting against a distribution the",
               "* data already rules out."]
    elif t == "saa":
        py = ["from analytics import robust as rb",
              "import numpy as np",
              "# scenarios: one constraint matrix per draw, shaped (N, m, n)",
              "S = np.array([A + rng.uniform(-1, 1, A.shape) * A_hat for _ in range(200)])",
              'r = rb.saa(c=[520, 610, 480], scenarios=S, b=[19000, 3000],',
              '           epsilon=0.1, sense="max", upper=[2000, 2000, 2000])',
              'print(r["satisfied"], "of", len(S), "required", r["required"])',
              'print(r["big_m"])        # computed from the bounds, not guessed',
              "",
              "# The in-sample rate is optimistically biased — these are the scenarios the",
              "# solution was fitted to satisfy. Hold some out:",
              "train, test = S[:150], S[150:]",
              'r = rb.saa(c=[...], scenarios=train, b=[...], epsilon=0.1, upper=[...])',
              'viol = np.mean([(test[k] @ r["x"] > np.array([19000, 3000]) + 1e-7).any()',
              '                for k in range(len(test))])',
              'print("out of sample violation:", viol)     # usually well above epsilon']
        r = ["# a mixed-integer programme: one binary per scenario",
             "library(ompr); library(ompr.roi); library(ROI.plugin.glpk)",
             "N <- dim(S)[1]; m <- dim(S)[2]; n <- dim(S)[3]; eps <- 0.1",
             "need <- ceiling((1 - eps) * N)",
             "M <- max(apply(abs(S), c(1, 2), sum) %*% ub) + max(abs(b)) + 1",
             "mod <- MIPModel() |>",
             "  add_variable(x[j], j = 1:n, lb = 0, ub = 2000) |>",
             "  add_variable(z[k], k = 1:N, type = 'binary') |>",
             "  set_objective(sum_over(cc[j] * x[j], j = 1:n), 'max') |>",
             "  add_constraint(sum_over(S[k, i, j] * x[j], j = 1:n) - M * z[k] <= b[i],",
             "                 k = 1:N, i = 1:m) |>",
             "  add_constraint(sum_over(z[k], k = 1:N) <= N - need) |>",
             "  solve_model(with_ROI('glpk'))",
             "",
             "# The sign of the big-M term is not a detail. With '+ M * z[k] <= b[i] + M' the M",
             "# cancels whenever z = 1, so z = 0 becomes the RELAXED state and the cardinality",
             "# row then forces at most N - need scenarios to be ENFORCED. The model solves,",
             "# reports a handsome objective, and is infeasible in every realisation. Nothing in",
             "# the optimisation output says so — only an out-of-sample test does.",
             "",
             "# Calafiore and Campi (2005) give the sample size at which a scenario solution",
             "# carries a real confidence level. It is larger than most applied work uses."]
        stt = ["* The MILP is beyond Stata's built-ins; export the scenarios and solve elsewhere.",
               "* What Stata should do is the out-of-sample test, which is the part most often",
               "* skipped and the only part that estimates the true violation rate:",
               "import delimited scenarios_heldout.csv, clear",
               "gen violated = 0",
               "foreach i of numlist 1/`=m' {",
               "    quietly replace violated = 1 if lhs`i' > rhs`i' + 1e-7",
               "}",
               "summarize violated",
               "display \"out-of-sample violation rate = \" r(mean)",
               "* Compare it with the epsilon that was targeted. If the first is much larger,",
               "* the sample was too small and the in-sample rate meant nothing."]
    elif t == "compare":
        py = ["from analytics import robust as rb",
              "r = rb.compare(u, samples=S, epsilon=0.1, gamma=2.0, omega=1.0, draws=5000)",
              'print(r["table"])',
              "#    approach        objective   violated %",
              "#    deterministic      165.8        89.3     <- the optimum is the fragile point",
              "#    box                138.1         0.0",
              "#    budgeted           142.7         1.4",
              "#    ellipsoidal        147.5        11.5",
              "#    sample average     149.8        17.9",
              "",
              "# Every solution is scored on the SAME fresh realisations it never saw. That is",
              "# the step that makes the table worth anything: an approach that looks best in",
              "# its own objective and fails a quarter of the time is not best, and none of the",
              "# five optimisation outputs says so."]
        r = ["# The comparison is a loop over methods and a shared out-of-sample test.",
             "methods <- list(deterministic = solve_nominal, box = solve_box,",
             "                budgeted = solve_budgeted, chance = solve_chance)",
             "draws <- replicate(5000, A + matrix(runif(length(A), -1, 1), nrow(A)) * Ah,",
             "                   simplify = FALSE)",
             "out <- lapply(names(methods), function(nm) {",
             "  x <- methods[[nm]]()",
             "  viol <- mean(vapply(draws, function(Ar) any(Ar %*% x > b + 1e-7), logical(1)))",
             "  data.frame(method = nm, objective = sum(c_ * x), violated = viol)",
             "})",
             "do.call(rbind, out)",
             "",
             "# Use the SAME draws for every method. Separate draws per method introduces a",
             "# difference that has nothing to do with the methods, and with 5000 draws it is",
             "# small enough to look like a finding."]
        stt = ["* Solve the models elsewhere; do the comparison in Stata, which is what it is for.",
               "import delimited solutions.csv, clear      // one row per method",
               "import delimited realisations.csv, clear   // the shared draws",
               "* for each method, the realised objective and the violation rate:",
               "collapse (mean) objective (mean) violated, by(method)",
               "graph twoway scatter objective violated, mlabel(method)",
               "* The frontier that comes out — more objective, more violation — is the result.",
               "* Where to sit on it is not an optimisation question: it needs the cost of",
               "* infeasibility, which belongs to the planner and not to the model."]
    elif t in ("soft", "sweep"):
        py = ["from analytics import fuzzy as fz",
              "# each constraint gets a tolerance: fully satisfied at b, not at all at b + p",
              "r = fz.soft(",
              "    c=[520, 610, 480],",
              "    A=[[5.5, 7.2, 4.1], [1.0, 1.0, 1.0], [12.0, 9.0, 15.0]],",
              "    b=[19000, 3000, 42000],",
              "    tolerances=[1500, 0, 4000],          # land is crisp: tolerance 0",
              '    sense="max", names=["wheat", "maize", "clover"],',
              '    rows=["water", "land", "labour"])',
              'print(r["lambda"])                        # the least satisfied membership',
              'print(r["z_lower"], r["z_upper"])         # the objective band, derived not asserted',
              'print(r["table"])                         # satisfaction of each constraint',
              "",
              "# how much the answer depends on tolerances somebody chose:",
              'sw = fz.tolerance_sweep(c=[...], A=[...], b=[...], tolerances=[...])',
              'print(sw["table"])']
        r = ["# Zimmermann's programme is an ordinary LP once written out; no package needed",
             "library(lpSolve)",
             "# variables: x1, x2, x3, lambda",
             "# for each soft row i:  A_i x + p_i * lambda <= b_i + p_i",
             "# for the objective:    -c'x + (z_u - z_l) * lambda <= -z_l",
             "# maximise lambda",
             "z_l <- lp('max', c_, A, rep('<=', 3), b)$objval              # at the stated limits",
             "z_u <- lp('max', c_, A, rep('<=', 3), b + p)$objval          # fully stretched",
             "A2 <- rbind(cbind(A, p), c(-c_, z_u - z_l))",
             "b2 <- c(b + p, -z_l)",
             "sol <- lp('max', c(0, 0, 0, 1), A2, rep('<=', 4), b2)",
             "sol$solution",
             "",
             "# Two things most implementations get wrong:",
             "#  1. z_l and z_u must be DERIVED by solving the crisp problem twice. Asserting",
             "#     them makes lambda uninterpretable — it is a membership relative to a band,",
             "#     and a made-up band makes a made-up lambda.",
             "#  2. Maximising lambda alone can leave the objective undetermined: several",
             "#     solutions reach the same lambda. Fix lambda at its optimum and maximise the",
             "#     objective among them, or the solver returns an arbitrary vertex."]
        stt = ["* Zimmermann's fuzzy LP is a linear programme, so -lpsolve- on SSC runs it:",
               "mata:",
               "// 1. z_l = crisp optimum at the stated right-hand sides",
               "// 2. z_u = crisp optimum with every b_i stretched to b_i + p_i",
               "// 3. maximise lambda subject to",
               "//      A_i x + p_i lambda <= b_i + p_i   for each soft row",
               "//     -c'x + (z_u - z_l) lambda <= -z_l  for the objective",
               "// 4. then fix lambda and maximise c'x among the solutions that attain it",
               "end",
               "* Report lambda, and report it as a degree of acceptability rather than a",
               "* probability. lambda = 0.8 does not mean an 80% chance of anything, and the",
               "* confusion is common enough that saying so is worth a sentence in the paper."]
    else:
        py = ["from analytics import fuzzy as fz",
              "# triangular fuzzy coefficients: (low, modal, high) for every entry",
              "r = fz.alpha_cuts(",
              "    c=[520, 610, 480],",
              "    A_low=[[4.9, 6.3, 3.7]], A_mid=[[5.5, 7.2, 4.1]], A_high=[[6.4, 8.1, 4.8]],",
              "    b_low=[17500], b_mid=[19000], b_high=[20500],",
              "    alphas=[0, 0.25, 0.5, 0.75, 1.0],",
              '    sense="max", upper=[2000, 2000, 2000])',
              'print(r["table"])        # pessimistic and optimistic at each confidence level',
              'print(r["crisp"])        # which both ends must equal at alpha = 1',
              "",
              "# The check: at alpha = 1 the fuzzy numbers collapse to their modal values, so",
              "# both ends MUST equal the crisp optimum. An alpha-cut that does not close there",
              "# has an interval the wrong way round, and the answer in the middle looks fine."]
        r = ["# FuzzyLP and FuzzyNumbers are on CRAN; the alpha-cut loop is also four lines",
             "# install.packages(c('FuzzyNumbers', 'lpSolve'))",
             "library(lpSolve)",
             "alpha_cut <- function(a) {",
             "  A_lo <- Al + a * (Am - Al); A_hi <- Au - a * (Au - Am)",
             "  b_lo <- bl + a * (bm - bl); b_hi <- bu - a * (bu - bm)",
             "  opt <- lp('max', c_, A_lo, rep('<=', nrow(A_lo)), b_hi)$objval   # best case",
             "  pes <- lp('max', c_, A_hi, rep('<=', nrow(A_hi)), b_lo)$objval   # worst case",
             "  c(alpha = a, pessimistic = pes, optimistic = opt)",
             "}",
             "t(sapply(seq(0, 1, 0.25), alpha_cut))",
             "",
             "# Report BOTH ends at every level. The optimistic end takes every coefficient at",
             "# the value that helps — it is the best case of the best case, and a paper that",
             "# reports it as 'the fuzzy optimum' has reported nothing.",
             "# And check the alpha = 1 row against the crisp optimum. That degeneration is the",
             "# only cheap test of the implementation there is."]
        stt = ["* The alpha-cut loop is straightforward: at each level solve two linear",
               "* programmes, one with the coefficients at the helpful end and one at the",
               "* harmful end.",
               "forvalues a = 0(0.25)1 {",
               "    * A_lo = Al + `a' * (Am - Al) ; A_hi = Au - `a' * (Au - Am)",
               "    * b_lo = bl + `a' * (bm - bl) ; b_hi = bu - `a' * (bu - bm)",
               "    * optimistic: min LHS, max RHS ; pessimistic: max LHS, min RHS",
               "}",
               "* Then check: at a = 1 both ends must equal the crisp optimum. If they do not,",
               "* an interval is the wrong way round somewhere and every row in between is",
               "* wrong in a way that looks entirely reasonable."]
    return {"Python": "\n".join(py), "R": "\n".join(r), "Stata": "\n".join(stt)}
