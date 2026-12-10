# ==========================================
# Aetheris Research - v2.0.6 methodology, references, interpretation and code for complex systems
# ==========================================
"""Reporting for system dynamics, agent-based models, network analysis and cellular automata."""
from __future__ import annotations

import numpy as np

REFS = {
    # ------------------------------------------------------------------- system dynamics
    "forrester61": "Forrester, J. W. (1961). Industrial Dynamics. MIT Press.",
    "forrester71": "Forrester, J. W. (1971). Counterintuitive behavior of social systems. "
                   "Technology Review, 73(3), 52–68.",
    "sterman": "Sterman, J. D. (2000). Business Dynamics: Systems Thinking and Modeling for a "
               "Complex World. Irwin/McGraw-Hill.",
    "sterman84": "Sterman, J. D. (1984). Appropriate summary statistics for evaluating the "
                 "historical fit of system dynamics models. Dynamica, 10(2), 51–66.",
    "theil": "Theil, H. (1966). Applied Economic Forecasting. North-Holland.",
    "barlas": "Barlas, Y. (1996). Formal aspects of model validity and validation in system "
              "dynamics. System Dynamics Review, 12(3), 183–210.",
    "meadows": "Meadows, D. H. (2008). Thinking in Systems: A Primer. Earthscan.",
    "richardson": "Richardson, G. P. (1995). Loop polarity, loop dominance, and the concept of "
                  "dominant polarity. System Dynamics Review, 11(1), 67–88.",
    "runge_kutta": "Butcher, J. C. (2008). Numerical Methods for Ordinary Differential Equations "
                   "(2nd ed.). Wiley.",
    # ------------------------------------------------------------------- the bullwhip
    "forrester58": "Forrester, J. W. (1958). Industrial dynamics: a major breakthrough for "
                   "decision makers. Harvard Business Review, 36(4), 37–66.",
    "lee97": "Lee, H. L., Padmanabhan, V. & Whang, S. (1997). Information distortion in a supply "
             "chain: the bullwhip effect. Management Science, 43(4), 546–558.",
    "chen00": "Chen, F., Drezner, Z., Ryan, J. K. & Simchi-Levi, D. (2000). Quantifying the "
              "bullwhip effect in a simple supply chain. Management Science, 46(3), 436–443.",
    "sterman89": "Sterman, J. D. (1989). Modeling managerial behavior: misperceptions of feedback "
                 "in a dynamic decision making experiment. Management Science, 35(3), 321–339.",
    # ------------------------------------------------------------------- agent-based modelling
    "schelling69": "Schelling, T. C. (1969). Models of segregation. American Economic Review, "
                   "59(2), 488–493.",
    "schelling71": "Schelling, T. C. (1971). Dynamic models of segregation. Journal of "
                   "Mathematical Sociology, 1(2), 143–186.",
    "epstein": "Epstein, J. M. & Axtell, R. (1996). Growing Artificial Societies: Social Science "
               "from the Bottom Up. Brookings/MIT Press.",
    "axelrod": "Axelrod, R. (1997). The Complexity of Cooperation. Princeton University Press.",
    "tesfatsion": "Tesfatsion, L. & Judd, K. L. (eds) (2006). Handbook of Computational "
                  "Economics, Volume 2: Agent-Based Computational Economics. North-Holland.",
    "railsback": "Railsback, S. F. & Grimm, V. (2019). Agent-Based and Individual-Based Modeling "
                 "(2nd ed.). Princeton University Press.",
    "grimm_odd": "Grimm, V. et al. (2020). The ODD protocol for describing agent-based and other "
                 "simulation models. Journal of Artificial Societies and Social Simulation, "
                 "23(2), 7.",
    "bass": "Bass, F. M. (1969). A new product growth model for consumer durables. Management "
            "Science, 15(5), 215–227.",
    "rogers": "Rogers, E. M. (2003). Diffusion of Innovations (5th ed.). Free Press.",
    "griliches": "Griliches, Z. (1957). Hybrid corn: an exploration in the economics of "
                 "technological change. Econometrica, 25(4), 501–522.",
    "feder": "Feder, G., Just, R. E. & Zilberman, D. (1985). Adoption of agricultural "
             "innovations in developing countries. Economic Development and Cultural Change, "
             "33(2), 255–298.",
    "kermack": "Kermack, W. O. & McKendrick, A. G. (1927). A contribution to the mathematical "
               "theory of epidemics. Proceedings of the Royal Society A, 115(772), 700–721.",
    "anderson_may": "Anderson, R. M. & May, R. M. (1991). Infectious Diseases of Humans: "
                    "Dynamics and Control. Oxford University Press.",
    "diekmann": "Diekmann, O., Heesterbeek, J. A. P. & Britton, T. (2013). Mathematical Tools "
                "for Understanding Infectious Disease Dynamics. Princeton University Press.",
    "ezekiel": "Ezekiel, M. (1938). The cobweb theorem. Quarterly Journal of Economics, 52(2), "
               "255–280.",
    "nerlove": "Nerlove, M. (1958). Adaptive expectations and cobweb phenomena. Quarterly "
               "Journal of Economics, 72(2), 227–240.",
    "hommes": "Hommes, C. (2013). Behavioral Rationality and Heterogeneous Expectations in "
              "Complex Economic Systems. Cambridge University Press.",
    "parker": "Parker, D. C., Manson, S. M., Janssen, M. A., Hoffmann, M. J. & Deadman, P. "
              "(2003). Multi-agent systems for the simulation of land-use and land-cover change. "
              "Annals of the Association of American Geographers, 93(2), 314–337.",
    "irwin": "Irwin, E. G. & Geoghegan, J. (2001). Theory, data, methods: developing spatially "
             "explicit economic models of land use change. Agriculture, Ecosystems & "
             "Environment, 85(1–3), 7–24.",
    "lee15": "Lee, J.-S. et al. (2015). The complexities of agent-based modeling output "
             "analysis. Journal of Artificial Societies and Social Simulation, 18(4), 4.",
    "saltelli": "Saltelli, A. et al. (2008). Global Sensitivity Analysis: The Primer. Wiley.",
    "ten_broeke": "Ten Broeke, G., van Voorn, G. & Ligtenberg, A. (2016). Which sensitivity "
                  "analysis method should I use for my agent-based model? Journal of Artificial "
                  "Societies and Social Simulation, 19(1), 5.",
    # ------------------------------------------------------------------- networks
    "freeman": "Freeman, L. C. (1979). Centrality in social networks: conceptual clarification. "
               "Social Networks, 1(3), 215–239.",
    "bonacich": "Bonacich, P. (1987). Power and centrality: a family of measures. American "
                "Journal of Sociology, 92(5), 1170–1182.",
    "brandes": "Brandes, U. (2001). A faster algorithm for betweenness centrality. Journal of "
               "Mathematical Sociology, 25(2), 163–177.",
    "wasserman": "Wasserman, S. & Faust, K. (1994). Social Network Analysis: Methods and "
                 "Applications. Cambridge University Press.",
    "page_brin": "Brin, S. & Page, L. (1998). The anatomy of a large-scale hypertextual web "
                 "search engine. Computer Networks and ISDN Systems, 30(1–7), 107–117.",
    "newman_girvan": "Newman, M. E. J. & Girvan, M. (2004). Finding and evaluating community "
                     "structure in networks. Physical Review E, 69(2), 026113.",
    "blondel": "Blondel, V. D., Guillaume, J.-L., Lambiotte, R. & Lefebvre, E. (2008). Fast "
               "unfolding of communities in large networks. Journal of Statistical Mechanics, "
               "2008(10), P10008.",
    "fortunato": "Fortunato, S. & Barthélemy, M. (2007). Resolution limit in community "
                 "detection. PNAS, 104(1), 36–41.",
    "watts_strogatz": "Watts, D. J. & Strogatz, S. H. (1998). Collective dynamics of "
                      "'small-world' networks. Nature, 393(6684), 440–442.",
    "newman_assort": "Newman, M. E. J. (2002). Assortative mixing in networks. Physical Review "
                     "Letters, 89(20), 208701.",
    "granovetter": "Granovetter, M. S. (1973). The strength of weak ties. American Journal of "
                   "Sociology, 78(6), 1360–1380.",
    "jackson": "Jackson, M. O. (2008). Social and Economic Networks. Princeton University Press.",
    "bramoulle": "Bramoullé, Y., Galeotti, A. & Rogers, B. (eds) (2016). The Oxford Handbook of "
                 "the Economics of Networks. Oxford University Press.",
    "banerjee": "Banerjee, A., Chandrasekhar, A. G., Duflo, E. & Jackson, M. O. (2013). The "
                "diffusion of microfinance. Science, 341(6144), 1236498.",
    # ------------------------------------------------------------------- cellular automata
    "vonneumann": "von Neumann, J. (1966). Theory of Self-Reproducing Automata (ed. A. W. "
                  "Burks). University of Illinois Press.",
    "gardner": "Gardner, M. (1970). Mathematical games: the fantastic combinations of John "
               "Conway's new solitaire game 'life'. Scientific American, 223(4), 120–123.",
    "wolfram84": "Wolfram, S. (1984). Universality and complexity in cellular automata. Physica "
                 "D, 10(1–2), 1–35.",
    "wolfram02": "Wolfram, S. (2002). A New Kind of Science. Wolfram Media.",
    "cook": "Cook, M. (2004). Universality in elementary cellular automata. Complex Systems, "
            "15(1), 1–40.",
    "berlekamp": "Berlekamp, E. R., Conway, J. H. & Guy, R. K. (1982). Winning Ways for Your "
                 "Mathematical Plays, Volume 2. Academic Press.",
    "white_engelen": "White, R. & Engelen, G. (1993). Cellular automata and fractal urban form. "
                     "Environment and Planning A, 25(8), 1175–1199.",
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
    """The methodology paragraph and its references for one model, in English or Arabic.

    The first parameter is named `topic`, not `kind`, so a reporter below may take a `kind` of its
    own without colliding with it.
    """
    lang = "ar" if str(lang).lower().startswith("ar") else "en"
    return {"sysdyn": _sd, "loops": _loops, "validate": _valid, "bullwhip": _bw,
            "schelling": _schel, "diffusion": _diff, "epidemic": _epi, "market": _mkt,
            "landuse": _land, "montecarlo": _mc, "network": _net, "community": _comm,
            "automata": _ca}[topic](lang, **kw)


def _sd(lang, stocks=0, flows=0, method="rk4", dt=0.25, step_error=0.0, horizon=0.0,
        clipped=False):
    en = (f"A stock-and-flow model with {stocks} stock(s) and {flows} flow(s), integrated to "
          f"{_n(horizon)} by {'fourth-order Runge-Kutta' if method == 'rk4' else 'Euler'} with a "
          f"step of {_n(dt)}. "
          "A system dynamics model says that behaviour comes from structure: the stocks "
          "accumulate, the flows depend on the stocks, and the feedback between them produces the "
          "curve. Nothing in the model is fitted to the curve, which is the point — a model that "
          "reproduces history because it was fitted to history tells you nothing about a policy "
          "that moves the system off that history. "
          f"Halving the time step moves the answer by {step_error:.2%} of the largest value "
          "reached. " + ("That is small enough that the shape belongs to the system rather than "
                         "to the integration. " if step_error < 1e-3 else
                         "That is large enough to matter: the oscillation on screen may be the "
                         "step size rather than the system, and a smaller step should be tried "
                         "before anything is concluded from the timing of the peaks. ")
          + ("Fourth-order Runge-Kutta is used rather than Euler because Euler on a model with a "
             "strong loop produces oscillation that is an artefact of the step and disappears "
             "when the step shrinks — which is how a spreadsheet model comes to show a cycle "
             "nobody built into it. " if method == "rk4" else
             "Euler integration was requested. It is first-order, so its error falls only in "
             "proportion to the step, and on a model with a strong loop it generates oscillation "
             "that is not in the system. The step-halving figure above is the one to watch. ")
          + ("Stocks that cannot go negative have their draining flows clipped to what the stock "
             "actually holds, so an empty granary ships nothing rather than going into deficit. "
             "The clip is applied to the flow and not to the stock afterwards, because clipping "
             "the stock would silently create material and break the accounting that makes a "
             "stock-and-flow model worth having. " if clipped else "")
          + "What this model cannot do is tell you it is right. The parameters are plausible "
            "rather than estimated, so the output is a structural argument about which feedback "
            "dominates when, not a forecast — and it should be read beside the extreme-conditions "
            "test and the sensitivity sweep rather than on its own.")
    ar = (f"نموذج مخزوناتٍ وتدفقات بـ{stocks} مخزون و{flows} تدفقاً، مُكامَلاً إلى {_n(horizon)} "
          f"بطريقة {'رونغ-كوتا من الرتبة الرابعة' if method == 'rk4' else 'أويلر'} بخطوة "
          f"{_n(dt)}. "
          "وديناميكا النظم تقول إن السلوك ينشأ من البنية: فالمخزونات تتراكم، والتدفقات تتوقف على "
          "المخزونات، والتغذية الراجعة بينها تُنتج المنحنى. ولا شيء في النموذج مُلائَم على المنحنى، "
          "وتلك هي الفكرة — فنموذجٌ يُعيد إنتاج التاريخ لأنه لوئم عليه لا يقول شيئاً عن سياسةٍ "
          "تُزيح النظام عن ذلك التاريخ. "
          f"ومناصفة الخطوة الزمنية تُحرّك الجواب بمقدار {step_error:.2%} من أكبر قيمةٍ بُلغت. "
          + ("وذلك صغير بما يكفي ليكون الشكل للنظام لا للتكامل. " if step_error < 1e-3 else
             "وذلك كبيرٌ بما يهمّ: فالتذبذب على الشاشة قد يكون للخطوة لا للنظام، وينبغي تجريب "
             "خطوةٍ أصغر قبل استنتاج أي شيء من توقيت الذرى. ")
          + ("وتُستعمل رونغ-كوتا الرابعة لا أويلر، لأن أويلر على نموذجٍ ذي حلقةٍ قوية يُنتج تذبذباً "
             "هو أثرٌ للخطوة يزول بتصغيرها — وهكذا يُظهر نموذج جدول حساباتٍ دورةً لم يبنها أحد. "
             if method == "rk4" else
             "وقد طُلبت مكاملة أويلر. وهي من الرتبة الأولى، فخطؤها لا ينقص إلا بنسبة الخطوة، "
             "وعلى نموذجٍ ذي حلقةٍ قوية يُولّد تذبذباً ليس في النظام. ورقم مناصفة الخطوة أعلاه هو "
             "ما ينبغي مراقبته. ")
          + ("والمخزونات التي لا تسلب تُقيَّد تدفقاتها الخارجة بما تحمله فعلاً، فلا يشحن الشونة "
             "الفارغة شيئاً بدل أن تدخل في عجز. والتقييد على التدفق لا على المخزون لاحقاً، لأن "
             "تقييد المخزون يخلق مادةً صمتاً ويكسر المحاسبة التي تجعل نموذج المخزون والتدفق "
             "ذا قيمة. " if clipped else "")
          + "والذي لا يستطيعه هذا النموذج هو أن يقول لك إنه صحيح. فمعلماته معقولة لا مُقدَّرة، "
            "فالمُخرَج حجةٌ بنيوية عن أي تغذيةٍ راجعة تهيمن ومتى، لا تنبؤ — وينبغي قراءته بجانب "
            "اختبار الظروف القصوى ومسح الحساسية لا وحده.")
    return (ar if lang == "ar" else en), [REFS["forrester61"], REFS["sterman"], REFS["meadows"],
                                          REFS["runge_kutta"], REFS["barlas"]]


def _loops(lang, total=0, reinforcing=0, balancing=0, longest=0):
    en = (f"{total} feedback loop(s) in the structure: {reinforcing} reinforcing and {balancing} "
          f"balancing, the longest running through {longest} variables. "
          "Polarity is computed from the diagram rather than taken from the modeller's label: a "
          "loop with an even number of negative links is reinforcing and with an odd number is "
          "balancing. That matters because a mislabelled loop inverts the conclusion, and it is "
          "the commonest error in a published causal diagram — the sign of the product is a fact "
          "about the arrows and can be checked. "
          "Reinforcing loops produce growth or collapse; balancing loops produce goal-seeking and "
          "oscillation when they contain a delay. Which one dominates almost always changes during "
          "a run, and that shift — not the final value — is what the simulation is for. "
          + ("With no balancing loop at all, nothing in the structure can stop the behaviour. "
             "Real systems meet a limit eventually, so a missing balancing loop is far more "
             "likely than an unbounded world: look for a capacity, a budget, or a stock that can "
             "run out. " if balancing == 0 and total else "")
          + ("With no reinforcing loop, the system can only seek a goal; it cannot grow of itself, "
             "so any growth in the output is coming from an exogenous input rather than from the "
             "structure. " if reinforcing == 0 and total else "")
          + "A causal diagram is an argument about structure, not evidence for it. Its value is "
            "that it can be shown to someone who knows the system and be contradicted by them, "
            "which is more than can be said for most regression specifications.")
    ar = (f"{total} حلقة تغذيةٍ راجعة في البنية: {reinforcing} معزِّزة و{balancing} موازِنة، "
          f"وأطولها يمرّ بـ{longest} متغيراً. "
          "والقطبية محسوبةٌ من المخطط لا مأخوذةٌ من وسم المُنمذِج: فالحلقة ذات عددٍ زوجي من الوصلات "
          "السالبة معزِّزة، وذات العدد الفردي موازِنة. ويهمّ ذلك لأن حلقةً موسومةً خطأً تقلب "
          "الاستنتاج، وهو أشيع خطأ في المخططات السببية المنشورة — وإشارة الجداء واقعةٌ عن الأسهم "
          "يمكن التحقق منها. "
          "والحلقات المعزِّزة تُنتج نمواً أو انهياراً؛ والموازِنة تُنتج سعياً إلى هدف، وتذبذباً إن "
          "حوت تأخيراً. وأيُّهما يهيمن يتغير في أثناء التشغيل دائماً تقريباً، وذلك التحوّل — لا "
          "القيمة النهائية — هو ما تُستعمل المحاكاة له. "
          + ("ومع غياب أي حلقةٍ موازِنة لا شيء في البنية يستطيع إيقاف السلوك. والأنظمة الحقيقية "
             "تلقى حدّاً في النهاية، فغياب حلقةٍ موازِنة أرجح كثيراً من عالمٍ بلا حدود: فابحث عن "
             "سعةٍ أو ميزانيةٍ أو مخزونٍ قابلٍ للنفاد. " if balancing == 0 and total else "")
          + ("ومع غياب أي حلقةٍ معزِّزة لا يستطيع النظام إلا السعي إلى هدف؛ فلا ينمو من تلقائه، "
             "وأي نموٍّ في المُخرَج آتٍ من مُدخَلٍ خارجي لا من البنية. " if reinforcing == 0
             and total else "")
          + "والمخطط السببي حجةٌ عن البنية لا دليلٌ عليها. وقيمته أنه يمكن عرضه على من يعرف النظام "
            "فيكذّبه، وهو أكثر مما يُقال في معظم توصيفات الانحدار.")
    return (ar if lang == "ar" else en), [REFS["richardson"], REFS["sterman"], REFS["meadows"],
                                          REFS["forrester71"]]


def _valid(lang, runs=0, failures=0, um=None, us=None, uc=None, theil=None, top=None,
           elasticity=None):
    en = []
    if runs:
        en.append(f"Extreme-conditions test: {runs} run(s) with each parameter pushed to zero, to "
                  f"a hundredth and to a hundred times its value; {failures} broke. "
                  + ("Nothing went negative that cannot and nothing became infinite. That does "
                     "not make the model right, but a model that fails this test is wrong "
                     "whatever its fit to history, and the test costs nothing. "
                     if failures == 0 else
                     "A structure that behaves only near its calibrated values is fitted rather "
                     "than understood — and a policy run is exactly a move away from those "
                     "values, so this is not a theoretical objection. "))
    if theil is not None:
        en.append(f"Behaviour reproduction: Theil's U is {theil:.3f}, decomposed into "
                  f"{um:.0%} bias, {us:.0%} unequal variation and {uc:.0%} unequal covariation. "
                  "The decomposition is the point and a single R² hides it. Error that is bias or "
                  "unequal variation is systematic and points at the structure — a gain or a delay "
                  "of the wrong size. Error that is covariation is point-by-point and, for a model "
                  "meant to reproduce a pattern rather than a series, is the acceptable kind: "
                  "chasing it overfits. ")
    if top is not None:
        en.append(f"Sensitivity: the answer moves most with '{top}'"
                  + (f", elasticity {elasticity:.2f}" if elasticity is not None else "")
                  + ". That is the number the conclusion rests on, and whether anybody has "
                    "measured it is a fair question to put to the model. Parameters that move the "
                    "answer hardly at all can be left at plausible values without apology, which "
                    "is worth saying rather than defending every assumption equally. ")
    en.append("These three tests are reported together because they fail in different ways: a "
              "model can fit history and break under extremes, or survive extremes and reproduce "
              "history for the wrong reason. Neither is visible from the output curve.")
    ar = []
    if runs:
        ar.append(f"اختبار الظروف القصوى: {runs} تشغيلاً بدفع كل معلمةٍ إلى الصفر وإلى جزءٍ من مئة "
                  f"وإلى مئة ضعف؛ انكسر منها {failures}. "
                  + ("فلم يسلب ما لا يسلب ولم يصر شيء لانهائياً. ولا يجعل ذلك النموذج صحيحاً، لكن "
                     "النموذج الذي يخفق في هذا الاختبار خاطئ أيّاً كانت ملاءمته للتاريخ، "
                     "والاختبار لا يكلّف شيئاً. " if failures == 0 else
                     "والبنية التي لا تتصرف إلا قرب قيمها المُعايَرة مُلائَمة لا مفهومة — وتشغيل "
                     "السياسة هو بالضبط إزاحةٌ عن تلك القيم، فليس هذا اعتراضاً نظرياً. "))
    if theil is not None:
        ar.append(f"إعادة إنتاج السلوك: U لتايل تساوي {theil:.3f}، مفكَّكةً إلى {um:.0%} تحيزاً "
                  f"و{us:.0%} تبايناً غير متكافئ و{uc:.0%} تغايراً غير متكافئ. والتفكيك هو المقصود، "
                  "ومعامل تحديدٍ واحد يحجبه. فالخطأ الذي هو تحيّزٌ أو تباينٌ غير متكافئ نظاميّ "
                  "ويشير إلى البنية — كسبٍ أو تأخيرٍ بحجمٍ خاطئ. والخطأ الذي هو تغاير نقطةٌ بنقطة، "
                  "وهو في نموذجٍ قُصد به إعادة إنتاج نمطٍ لا سلسلة، الصنف المقبول: ومطاردته "
                  "إفراطٌ في الملاءمة. ")
    if top is not None:
        ar.append(f"الحساسية: يتحرك الجواب أكثر ما يتحرك مع «{top}»"
                  + (f"، بمرونة {elasticity:.2f}" if elasticity is not None else "")
                  + ". وذلك هو الرقم الذي يقوم عليه الاستنتاج، وسؤالُ هل قاسه أحد سؤالٌ منصف "
                    "يُوجَّه إلى النموذج. والمعلمات التي لا تكاد تُحرّك الجواب يمكن تركها على قيمٍ "
                    "معقولة بلا اعتذار، وذلك يستحق القول لا الدفاع عن كل افتراضٍ بالتساوي. ")
    ar.append("وتُعلَن هذه الاختبارات الثلاثة معاً لأنها تخفق بطرائق مختلفة: فقد يلائم النموذج "
              "التاريخ وينكسر عند الأقاصي، أو ينجو من الأقاصي ويُعيد إنتاج التاريخ لسببٍ خاطئ. "
              "ولا يُرى أيٌّ منهما من منحنى المُخرَج.")
    return (" ".join(ar if lang == "ar" else en),
            [REFS["barlas"], REFS["sterman84"], REFS["theil"], REFS["saltelli"]])


def _bw(lang, stages=0, amplification=0.0, analytic=None, lead=0, forecast=0, smoothing=1.0):
    en = (f"Order variance is {amplification:,.2f} times the customer's at the top of a {stages}-"
          f"stage chain, with a lead time of {lead} period(s) and a {forecast}-period moving "
          "average. "
          "Every stage is behaving sensibly: each orders up to a target covering its lead time, "
          "using the best forecast it can make from what it can see. The amplification appears "
          "anyway, which is the finding — the bullwhip is a property of the information structure "
          "and not of anybody's judgement. Exhorting the stages to behave better therefore cannot "
          "fix it. "
          + (f"For a single stage facing independent demand the amplification has a closed form, "
             f"1 + 2L/p + 2L²/p² = {analytic:,.3f}, against the simulated {amplification:,.3f}. "
             "That agreement is the check on the simulation rather than a decoration: the "
             "timing convention matters, and an implementation whose order is placed before the "
             "period's demand is observed has a different closed form and would be out by a fifth "
             "against this one. " if stages == 1 and analytic else "")
          + (f"Orders close only {smoothing:.0%} of the gap to target each period. Smoothing is "
             "the one lever a single stage controls without anybody's cooperation, and it buys "
             "lower order variance at the cost of carrying more stock — a real trade that should "
             "be priced rather than assumed away. " if smoothing < 1 else "")
          + "The structural fix is not a better forecast. It is letting every stage see the final "
            "demand instead of the orders of the stage below, because a stage forecasting from "
            "orders is forecasting a forecast. For an agricultural chain that means the "
            "point-of-sale data, and the obstacle to getting it is commercial rather than "
            "technical.")
    ar = (f"تباين الأوامر {amplification:,.2f} ضعف تباين طلب المستهلك في قمة سلسلةٍ من {stages} "
          f"مرحلة، بزمن توريد {lead} فترة ومتوسطٍ متحرك على {forecast} فترة. "
          "وكل مرحلة تتصرف بعقل: تطلب إلى هدفٍ يغطي زمن توريدها بأفضل تنبؤٍ تستطيعه مما ترى. "
          "ويظهر التضخيم على ذلك، وتلك هي النتيجة — فأثر السوط خاصيةٌ لبنية المعلومات لا لحكم أحد. "
          "ولذلك لا يُصلحه حضّ المراحل على التصرف بأفضل. "
          + (f"ولمرحلةٍ واحدة في مواجهة طلبٍ مستقل صيغةٌ مغلقة للتضخيم: ‎1 + 2L/p + 2L²/p² = "
             f"{analytic:,.3f}‎ في مقابل {amplification:,.3f} من المحاكاة. وذلك التوافق هو "
             "التحقق من المحاكاة لا زينةٌ لها: فاتفاقية التوقيت تهمّ، وتطبيقٌ يُصدر أمره قبل رصد "
             "طلب الفترة له صيغةٌ مغلقة أخرى وكان ليُخطئ بخُمسٍ في مقابل هذه. "
             if stages == 1 and analytic else "")
          + (f"والأوامر تُغلق {smoothing:.0%} من الفجوة إلى الهدف في الفترة. والتمهيد هو الرافعة "
             "الوحيدة التي تملكها مرحلةٌ واحدة دون تعاون أحد، وتشتري تبايناً أدنى في الأوامر "
             "بكلفة حمل مخزونٍ أكثر — وهي مقايضةٌ حقيقية ينبغي تسعيرها لا تجاهلها. "
             if smoothing < 1 else "")
          + "والإصلاح البنيوي ليس تنبؤاً أفضل. بل هو أن ترى كل مرحلةٍ الطلب النهائي بدل أوامر "
            "المرحلة التي تحتها، لأن مرحلةً تتنبأ من الأوامر تتنبأ بتنبؤ. وفي سلسلةٍ زراعية يعني "
            "ذلك بيانات نقطة البيع، والعائق إلى الحصول عليها تجاريٌّ لا تقني.")
    return (ar if lang == "ar" else en), [REFS["forrester58"], REFS["lee97"], REFS["chen00"],
                                          REFS["sterman89"]]


def _schel(lang, tolerance=0.0, groups=2, initial=0.0, final=0.0, settled=True, rounds=0,
           unhappy=0):
    en = (f"Segregation rose from {initial:.3f} — what random placement gives — to {final:.3f}, "
          f"with every agent content so long as {tolerance:.0%} of its neighbours share its group. "
          "That preference is mild: nobody in this model wants a segregated neighbourhood, let "
          "alone a segregated city, and the city segregates anyway. "
          "The inference does not run backwards either, and that is the policy-relevant half of "
          "Schelling's point: observed segregation is not evidence of strong individual "
          "preference, so a programme aimed at changing attitudes may be aimed at something that "
          "is not there. What drives the outcome is that each move changes the neighbourhood of "
          "everyone nearby, so one agent leaving can make a contented neighbour discontented, and "
          "the cascade runs until the map is sorted. "
          + (f"The grid settled after {rounds} round(s): nobody wants to move. The equilibrium is "
             "the finding — this is where the system stays, not somewhere it is passing through. "
             if settled else
             f"{unhappy} agent(s) still want to move after {rounds} round(s), so the run has not "
             "reached an equilibrium and the index should not be read as one. Either the "
             "tolerance is too high for this density to satisfy or there are too few empty cells "
             "for the moves to happen. ")
          + f"With {groups} equal groups, random placement gives a like-neighbour share of about "
            f"{1 / max(groups, 1):.2f}; the gap between that and what the model reaches is the "
            "whole result, and reading the level without the benchmark says nothing.")
    ar = (f"ارتفع التفصّل من {initial:.3f} — وهو ما يعطيه التوزيع العشوائي — إلى {final:.3f}، وكل "
          f"وكيلٍ راضٍ ما دام {tolerance:.0%} من جيرانه من جماعته. "
          "وذلك تفضيلٌ خفيف: فلا أحد في هذا النموذج يريد حياً متفصّلاً، فضلاً عن مدينةٍ متفصّلة، "
          "وتتفصّل المدينة على ذلك. "
          "ولا يسري الاستنباط عكساً أيضاً، وذلك هو نصف فكرة شيلينغ المتصل بالسياسة: فالتفصّل "
          "المرصود ليس دليلاً على تفضيلٍ فرديٍّ قوي، فبرنامجٌ يقصد تغيير المواقف قد يقصد شيئاً "
          "غير موجود. والذي يقود النتيجة أن كل انتقالٍ يغيّر حيّ كل من حوله، فمغادرة وكيلٍ واحد "
          "قد تُسخط جاراً راضياً، ويجري التتالي حتى يُفرَز المخطط. "
          + (f"واستقرت الشبكة بعد {rounds} دورة: فلا أحد يريد الانتقال. والتوازن هو النتيجة — "
             "فهذا حيث يبقى النظام لا موضعٌ يعبره. " if settled else
             f"ولا يزال {unhappy} وكيلاً يريد الانتقال بعد {rounds} دورة، فلم يبلغ التشغيل توازناً "
             "ولا ينبغي قراءة الدليل على أنه توازن. فإما أن التحمّل أعلى مما تُشبعه هذه الكثافة، "
             "وإما أن الخلايا الفارغة أقلّ من أن تتيح الانتقالات. ")
          + f"ومع {groups} جماعاتٍ متساوية يعطي التوزيع العشوائي نصيب جيرانٍ مماثلين نحو "
            f"{1 / max(groups, 1):.2f}؛ والفرق بين ذلك وما يبلغه النموذج هو النتيجة كلها، وقراءة "
            "المستوى دون المرجع لا تقول شيئاً.")
    return (ar if lang == "ar" else en), [REFS["schelling69"], REFS["schelling71"],
                                          REFS["epstein"], REFS["railsback"]]


def _diff(lang, p=0.0, q=0.0, rule_gap=np.nan, bass_gap=np.nan, final=0.0,
          replications=0, networked=False, peak=0):
    en = (f"Each farmer adopts with probability {p:g} from outside influence and with probability "
          f"{q:g} times the adopted share of the people it talks to. {final:.1%} have adopted by "
          f"the horizon, over {replications} replication(s). "
          + ("" if networked or not np.isfinite(rule_gap if rule_gap is not None else np.nan)
             else
             f"In the well-mixed case that rule is the microfoundation of the Bass model, and the "
             f"simulated mean sits within {rule_gap:.4f} of the exact expectation of the rule "
             "itself. That is the check on the code: the rule and its recursion are two routes to "
             "the same number. ")
          + ("" if networked or bass_gap is None
             or not np.isfinite(bass_gap if bass_gap is not None else np.nan) else
             f"The continuous-time Bass curve — the one that gets cited and fitted — differs from "
             f"that recursion by up to {bass_gap:.3f} here, because applying a rule once per "
             "period is the Euler step of the differential equation and p + q is not a small "
             "step. The gap is discretisation rather than error, and it matters when p and q are "
             "estimated from a closed form and then used in a model that steps period by period. ")
          + ("Contacts are local rather than well mixed, so the Bass curve does not apply and is "
             "not shown. Local contact slows adoption and can halt it in a pocket that never "
             "meets an adopter — which is why the same p and q imply a different extension "
             "programme depending on who talks to whom, and why an aggregate S-curve fitted to "
             "national data cannot tell you where to put the demonstration plots. "
             if networked else "")
          + (f"Adoption is fastest around period {peak}: the imitation term takes over once "
             "enough neighbours have adopted, which is why a programme that stops after uptake "
             "begins can still succeed, and one that never reaches the first few adopters never "
             "starts at all. " if peak else "")
          + "Diffusion studies in agriculture have found this shape since Griliches on hybrid "
            "corn, and the policy question has always been the left tail rather than the middle.")
    ar = (f"يتبنّى كل مزارعٍ باحتمال {p:g} من تأثيرٍ خارجي، وباحتمال {q:g} مضروباً في نصيب "
          f"المتبنّين بين من يحدّثهم. وقد تبنّى {final:.1%} عند الأفق، على {replications} تكراراً. "
          + ("" if networked or not np.isfinite(rule_gap if rule_gap is not None else np.nan)
             else
             f"وفي حالة الخلط التام تكون تلك القاعدة الأساس الجزئي لأنموذج باس، ويقع متوسط "
             f"المحاكاة في حدود {rule_gap:.4f} من التوقع الدقيق للقاعدة نفسها. وذلك هو التحقق من "
             "الشفرة: فالقاعدة وتكرارها مسارانِ إلى الرقم نفسه. ")
          + ("" if networked or bass_gap is None
             or not np.isfinite(bass_gap if bass_gap is not None else np.nan) else
             f"ومنحنى باس في الزمن المتصل — وهو المُستشهَد به والمُلائَم — يختلف عن ذلك التكرار بما "
             f"يبلغ {bass_gap:.3f} هنا، لأن تطبيق قاعدةٍ مرةً في الفترة هو خطوة أويلر للمعادلة "
             "التفاضلية، وp + q ليست خطوةً صغيرة. والفرق تقطيعٌ لا خطأ، ويهمّ حين تُقدَّر p وq من "
             "صيغةٍ مغلقة ثم تُستعمل في نموذجٍ يخطو فترةً فترة. ")
          + ("والاتصالات محليّة لا مخلوطةٌ تماماً، فلا يسري منحنى باس ولا يُعرَض. والاتصال المحلي "
             "يُبطئ التبنّي وقد يوقفه في جيبٍ لا يلقى متبنّياً أبداً — ولهذا تعني p وq نفساهما "
             "برنامجاً إرشادياً مختلفاً بحسب من يحدّث من، ولهذا لا يستطيع منحنى S كلياً مُلائَماً "
             "على بياناتٍ قومية أن يقول لك أين تضع الحقول الإرشادية. " if networked else "")
          + (f"والتبنّي أسرع ما يكون نحو الفترة {peak}: فحدّ المحاكاة يتولّى متى تبنّى جيرانٌ كافون، "
             "ولهذا يستطيع برنامجٌ يتوقف بعد بدء الإقبال أن ينجح، ولا يبدأ برنامجٌ لا يبلغ "
             "المتبنّين الأوّلين البتة. " if peak else "")
          + "وقد وجدت دراسات الانتشار في الزراعة هذا الشكل منذ غريليتشس في الذرة الهجينة، وكان "
            "سؤال السياسة دائماً هو الذيل الأيسر لا الوسط.")
    return (ar if lang == "ar" else en), [REFS["bass"], REFS["rogers"], REFS["griliches"],
                                          REFS["feder"], REFS["banerjee"]]


def _epi(lang, R0=0.0, analytic=0.0, mean_epidemic=0.0, fizzle=0.0, peak=0, networked=False,
         replications=0):
    en = (f"R₀ is {R0:.2f}. "
          + ("Above one, so each case infects more than one other on average and the outbreak can "
             "grow. " if R0 > 1 else
             "Below one, so each case infects fewer than one other and the outbreak dies out "
             "whatever the starting number. That is a threshold and not a slope: moving contact "
             "from just above one to just below it is not a marginal improvement, which is why an "
             "intervention can look like it did nothing until it suddenly works. ")
          + (f"The deterministic final-size relation — R∞ = 1 − exp(−R₀ R∞), which needs no "
             f"simulation at all — gives {analytic:.1%} eventually infected, against "
             f"{mean_epidemic:.1%} averaged over the runs that took off. The agreement is what "
             "makes the simulation worth reading rather than merely watching. "
             if R0 > 1 else "")
          + (f"{fizzle:.1%} of runs faded out with almost nobody infected even though R₀ exceeds "
             "one, because with a handful of initial cases the first few transmissions are a coin "
             "toss. Averaging those zeros in with the epidemics gives a number that describes "
             "neither, and it is the single commonest way a stochastic epidemic model is "
             "misreported. " if fizzle > 0.001 else "")
          + ("Transmission runs along a contact network rather than through a well-mixed "
             "population, so the deterministic benchmark is an upper bound rather than a "
             "prediction: structure slows spread and can confine it to one part of the graph. "
             if networked else "")
          + (f"Infection peaks around period {peak}, and the peak is what a health service needs "
             "rather than the final size, because the peak sets the beds. " if peak else "")
          + f"Reported over {replications} replication(s): a single run of a stochastic epidemic "
            "is one draw, and the spread between draws is wider than most readers expect.")
    ar = (f"معامل التكاثر الأساسي {R0:.2f}. "
          + ("وهو فوق الواحد، فتُعدي كل حالةٍ أكثر من واحدةٍ في المتوسط ويمكن أن ينمو التفشّي. "
             if R0 > 1 else
             "وهو دون الواحد، فتُعدي كل حالةٍ أقلّ من واحدة ويخبو التفشّي أيّاً كان عدد البدء. وذلك "
             "عتبةٌ لا ميل: فنقل الاتصال من فوق الواحد بقليل إلى دونه بقليل ليس تحسّناً حدّياً، "
             "ولهذا قد يبدو تدخّلٌ كأنه لم يفعل شيئاً حتى ينجح بغتة. ")
          + (f"وعلاقة الحجم النهائي الحتمية — ‎R∞ = 1 − exp(−R₀R∞)‎، ولا تحتاج محاكاةً البتة — "
             f"تعطي {analytic:.1%} مصابين في النهاية، في مقابل {mean_epidemic:.1%} متوسطاً على "
             "التشغيلات التي انطلقت. والتوافق هو ما يجعل المحاكاة تُقرأ لا تُشاهَد فقط. "
             if R0 > 1 else "")
          + (f"وخبا {fizzle:.1%} من التشغيلات بلا مصابين تقريباً مع أن المعامل فوق الواحد، لأن "
             "أوائل الانتقالات مع حالاتٍ أولية قليلة رمي عملة. ومتوسطٌ يخلط تلك الأصفار بالأوبئة "
             "يصف لا هذه ولا تلك، وهو أشيع خطأٍ في عرض نموذجٍ وبائيٍّ عشوائي. "
             if fizzle > 0.001 else "")
          + ("والانتقال يسري على شبكة اتصالات لا في سكانٍ مخلوطين تماماً، فالمرجع الحتمي حدٌّ أعلى "
             "لا تنبؤ: فالبنية تُبطئ الانتشار وقد تحصره في جزءٍ من الرسم. " if networked else "")
          + (f"وتبلغ الإصابة ذروتها نحو الفترة {peak}، والذروة هي ما يحتاجه نظامٌ صحي لا الحجم "
             "النهائي، لأن الذروة تحدّد الأسرّة. " if peak else "")
          + f"ومُعلَنٌ على {replications} تكراراً: فتشغيلٌ واحد لوباءٍ عشوائي سحبةٌ واحدة، والتبدّد "
            "بين السحبات أوسع مما يتوقعه معظم القرّاء.")
    return (ar if lang == "ar" else en), [REFS["kermack"], REFS["anderson_may"],
                                          REFS["diekmann"], REFS["railsback"]]


def _mkt(lang, slope=0.0, regime="", measured=None, p_star=0.0, q_star=0.0, naive=1.0,
         floored=False, shock=0.0):
    en = (f"Equilibrium is a price of {_n(p_star)} at a quantity of {_n(q_star)}. The ratio of the "
          f"demand and supply slopes is {slope:.3f}, so the cobweb {regime} — and that is known "
          "from the slopes before any simulation runs. "
          + (f"The deviation from equilibrium changes by a factor of {measured:.3f} a period while "
             f"the model is still linear, against the {slope:.3f} the theory predicts. The theory "
             "fixes the rate and not merely the direction, which makes this a quantitative check "
             "rather than a sanity check. " if measured is not None and np.isfinite(measured)
             else "")
          + ("Expectations are naive: each farmer plans on last season's price. " if naive >= 0.999
             else f"Expectations are adaptive, weighting last season at {naive:.0%} against the "
                  "longer average. ")
          + ("The instability is a property of the forecast and not of farming. Nothing in the "
             "technology makes a price cycle; the cycle comes from every farmer planning on a "
             "price that will no longer hold by harvest, and each one is individually rational in "
             "doing so. " if slope > 1 and naive >= 0.999 else "")
          + ("Adaptive expectations damp the cycle whatever the slopes do. That is the useful "
             "policy finding, because a price forecast published before planting is cheap beside "
             "a buffer stock and acts on the mechanism rather than on the symptom. "
             if naive < 0.999 else "")
          + ("The explosion stops at a price of zero, since a price cannot be negative, so the "
             "divergent case shows a large bounded cycle rather than an infinite one — which is "
             "what divergent markets actually do. " if floored else "")
          + (f"A shock with standard deviation {_n(shock)} is added each season, so the series "
             "never settles exactly even where the deterministic model would. Real price series "
             "do not converge to a point and should not be expected to. " if shock > 0 else "")
          + "What the model assumes, and what everything turns on, is how farmers forecast. That "
            "is an empirical question about a particular market and not a modelling convenience.")
    ar = (f"التوازن سعر {_n(p_star)} عند كمية {_n(q_star)}. ونسبة ميل الطلب إلى ميل العرض "
          f"{slope:.3f}، فنسيج العنكبوت {regime} — وذلك معلومٌ من الميلين قبل أي محاكاة. "
          + (f"والانحراف عن التوازن يتغير بمعامل {measured:.3f} في الفترة بينما النموذج خطيٌّ بعد، "
             f"في مقابل {slope:.3f} التي تتنبأ بها النظرية. والنظرية تحدّد المعدّل لا الاتجاه فقط، "
             "وذلك يجعل هذا تحققاً كمياً لا تحقق سلامة. "
             if measured is not None and np.isfinite(measured) else "")
          + ("والتوقعات ساذجة: كل مزارعٍ يخطط على سعر الموسم الماضي. " if naive >= 0.999
             else f"والتوقعات تكيّفية، تُرجّح الموسم الماضي بـ{naive:.0%} في مقابل المتوسط الأطول. ")
          + ("وعدم الاستقرار خاصيةٌ للتنبؤ لا للزراعة. فلا شيء في التقانة يجعل السعر يتذبذب؛ بل "
             "تأتي الدورة من تخطيط كل مزارعٍ على سعرٍ لن يثبت إلى الحصاد، وكلٌّ منهم رشيد فردياً "
             "في ذلك. " if slope > 1 and naive >= 0.999 else "")
          + ("والتوقعات التكيّفية تُخمد الدورة أيّاً كانت الميول. وتلك هي نتيجة السياسة المفيدة، "
             "لأن تنبؤاً سعرياً يُنشَر قبل الزراعة رخيصٌ بجانب مخزونٍ احتياطي، ويعمل على الآلية لا "
             "على العَرَض. " if naive < 0.999 else "")
          + ("ويتوقف الانفجار عند سعر الصفر، إذ لا يسلب السعر، فتُظهر الحالة المتباعدة دورةً كبيرة "
             "محدودة لا لانهائية — وهو ما تفعله الأسواق المتباعدة فعلاً. " if floored else "")
          + (f"ويُضاف صدمٌ بانحرافٍ معياري {_n(shock)} كل موسم، فلا تستقر السلسلة بالضبط حتى حيث "
             "يستقر النموذج الحتمي. والسلاسل السعرية الحقيقية لا تتقارب إلى نقطة ولا ينبغي توقّع "
             "ذلك منها. " if shock > 0 else "")
          + "والذي يفترضه النموذج، وعليه يتوقف كل شيء، هو كيف يتنبأ المزارعون. وذلك سؤالٌ تجريبي "
            "عن سوقٍ بعينها لا تسهيلٌ نمذجي.")
    return (ar if lang == "ar" else en), [REFS["ezekiel"], REFS["nerlove"], REFS["hommes"],
                                          REFS["tesfatsion"]]


def _land(lang, crops=0, patchiness=0.0, random_level=0.0, best="", best_share=0.0,
          rationed=0, late_switching=0.0):
    en = (f"The map settles into patches rather than a single crop: the patchiness index is "
          f"{patchiness:.3f} against {random_level:.3f} for a random scatter across {crops} crops. "
          "Two frictions produce that, and they are the whole model. Neighbour influence means a "
          "plot is likelier to grow what surrounds it, which is how extension, machinery sharing "
          "and local knowledge actually work. Inertia means nobody switches on one season's price. "
          "Without either, the map flips wholesale to the most profitable crop every season, which "
          "no landscape does. "
          f"{best} has the highest price at the end and holds {best_share:.1f}% of the land — not "
          "all of it. A frictionless profit-maximising model would have given it everything, and "
          "that gap is why aggregate acreage response looks inelastic even where farmers are "
          "watching prices closely: the elasticity estimated from aggregate data is measuring the "
          "frictions, not the preferences. "
          + (f"{rationed} switch(es) were blocked by the water limit over the run. Those plots "
             "wanted to change and could not, which is the number a water policy is actually "
             "about — and it cannot be read off the final map, because a plot that was prevented "
             "from switching looks exactly like a plot that did not want to. " if rationed else "")
          + f"By the end, {late_switching:.1f}% of plots change crop in a season. A land-use model "
            "that never settles usually has a price signal larger than any friction in it, which "
            "is worth checking before concluding that farmers are highly responsive.")
    ar = (f"يستقر المخطط في رُقَعٍ لا في محصولٍ واحد: فدليل الترقيع {patchiness:.3f} في مقابل "
          f"{random_level:.3f} لتبدّدٍ عشوائي على {crops} محاصيل. "
          "واحتكاكان يُنتجان ذلك، وهما النموذج كله. فتأثير الجوار يعني أن القطعة أرجح أن تزرع ما "
          "يحيط بها، وهكذا يعمل الإرشاد ومشاركة الآلات والمعرفة المحلية فعلاً. والقصور الذاتي يعني "
          "أن لا أحد يحوّل على سعر موسمٍ واحد. وبدون أيٍّ منهما ينقلب المخطط جملةً إلى أربح المحاصيل "
          "كل موسم، وهو ما لا يفعله أي مشهدٍ زراعي. "
          f"و{best} أعلى سعراً في النهاية ويحتل {best_share:.1f}% من الأرض — لا كلها. ونموذج تعظيم "
          "ربحٍ بلا احتكاك كان ليعطيه كل شيء، وذلك الفرق هو سبب أن استجابة المساحة الكلية تبدو غير "
          "مرنة حتى حيث يراقب المزارعون الأسعار عن كثب: فالمرونة المُقدَّرة من بياناتٍ كلية تقيس "
          "الاحتكاكات لا التفضيلات. "
          + (f"وقد مُنع {rationed} تحويلاً بحدّ المياه خلال التشغيل. وتلك القطع أرادت التغيير ولم "
             "تستطع، وذلك هو الرقم الذي تتعلق به سياسة المياه فعلاً — ولا يُقرأ من المخطط النهائي، "
             "لأن قطعةً مُنعت من التحويل تبدو تماماً كقطعةٍ لم ترده. " if rationed else "")
          + f"وفي النهاية يغيّر {late_switching:.1f}% من القطع محصولها في الموسم. ونموذج استخدام "
            "أراضٍ لا يستقر أبداً تكون فيه عادةً إشارة السعر أكبر من أي احتكاكٍ فيه، ويستحق ذلك "
            "التحقق قبل استنتاج أن المزارعين شديدو الاستجابة.")
    return (ar if lang == "ar" else en), [REFS["parker"], REFS["irwin"], REFS["white_engelen"],
                                          REFS["epstein"]]


def _mc(lang, draws=0, outputs=0, spread=0.0, se_ratio=None, se_expected=None, keys=None,
        threshold=None):
    en = (f"{draws} replication(s)"
          + (f" across {len(list(keys))} parameter point(s)" if keys else "")
          + f", summarising {outputs} output(s). "
          "A single run of a stochastic model is one draw, and nothing here reports one: the "
          "percentiles are what a decision turns on, because a policy that is good on average and "
          "catastrophic in the lower tenth is not a good policy. "
          + (f"The spread between the 5th and 95th percentile is {_n(spread)}, which is the range "
             "a single run could have shown you. " if spread else "")
          + (f"The standard error fell by {se_ratio:.2f} times between the smallest and largest "
             f"number of draws, against {se_expected:.2f} if the draws are independent. A ratio "
             "far below that means the draws are correlated and the confidence interval is too "
             "narrow — which is what a shared or badly incremented seed does, and it is invisible "
             "in the output otherwise. " if se_ratio is not None else "")
          + ("The response is a threshold rather than a slope: almost all of the change happens "
             f"between two adjacent values around {_n(threshold)}. An elasticity estimated across "
             "a threshold describes neither side of it, and a policy set just on the wrong side "
             "of one achieves nothing while looking like a reasonable compromise. "
             if threshold is not None else "")
          + "Halving the standard error takes four times the draws, so there is a point past which "
            "more replication buys very little. Deciding where that point is belongs in the "
            "write-up: a sweep reported without the number of replications behind each point "
            "cannot be assessed at all.")
    ar = (f"{draws} تكراراً"
          + (f" على {len(list(keys))} نقطة معلمات" if keys else "")
          + f"، تُلخّص {outputs} مُخرَجاً. "
          "وتشغيلٌ واحد لنموذجٍ عشوائي سحبةٌ واحدة، ولا شيء هنا يُعلن واحدة: فالمئينات هي ما يتوقف "
          "عليه القرار، لأن سياسةً جيدة في المتوسط وكارثية في العُشر الأدنى ليست سياسةً جيدة. "
          + (f"والمدى بين المئين الخامس والخامس والتسعين {_n(spread)}، وهو المجال الذي كان تشغيلٌ "
             "واحد قد يُظهر منه قيمةً واحدة. " if spread else "")
          + (f"وانخفض الخطأ المعياري بمقدار {se_ratio:.2f} ضعفاً بين أصغر عددٍ من السحبات وأكبره، "
             f"في مقابل {se_expected:.2f} لو كانت السحبات مستقلة. ونسبةٌ أدنى من ذلك كثيراً تعني "
             "أن السحبات مترابطة وأن مجال الثقة أضيق من حقّه — وذلك ما تفعله بذرةٌ مشتركة أو سيئة "
             "التزايد، وهو غير مرئيٍّ في المُخرَج بغير هذا. " if se_ratio is not None else "")
          + ("والاستجابة عتبةٌ لا ميل: فجلّ التغير يحدث بين قيمتين متجاورتين حول "
             f"{_n(threshold)}. ومرونةٌ تُقدَّر عبر عتبةٍ لا تصف أي جانبٍ منها، وسياسةٌ تُضبط على "
             "الجانب الخطأ من عتبةٍ بقليل لا تُنجز شيئاً وتبدو حلاً وسطاً معقولاً. "
             if threshold is not None else "")
          + "ومناصفة الخطأ المعياري تكلّف أربعة أمثال السحبات، فثمة نقطةٌ لا يشتري التكرار بعدها "
            "إلا القليل جداً. وتحديد تلك النقطة من صميم الكتابة: فمسحٌ يُعلَن دون عدد التكرارات "
            "خلف كل نقطة لا يمكن تقييمه البتة.")
    return (ar if lang == "ar" else en), [REFS["lee15"], REFS["ten_broeke"], REFS["saltelli"],
                                          REFS["grimm_odd"]]


def _net(lang, nodes=0, ties=0, density=0.0, clustering=0.0, clustering_random=0.0,
         path_length=None, path_random=None, assortativity=None, components=1, top_between="",
         top_degree="", eig_ambiguous=False):
    en = (f"{nodes} nodes and {_n(ties)} ties, a density of {density:.3f}"
          + (f", in {components} separate components" if components > 1 else ", all connected")
          + ". "
          "Five centrality measures are reported because they answer five different questions and "
          "they disagree: degree asks how many people you know, closeness how quickly you can "
          "reach everyone, betweenness how much must pass through you, eigenvector whether the "
          "people you know are themselves well connected, and PageRank the same with a damping "
          "factor that keeps it defined on a directed graph. "
          + (f"'{top_between}' has the highest betweenness while '{top_degree}' has the most ties. "
             "The disagreement is the finding: the first is a broker between groups and the second "
             "is central within one, and removing a broker breaks a network in a way that removing "
             "a hub does not. For a market network that distinction is the difference between a "
             "trader who can be bypassed and one who cannot. "
             if top_between and top_degree and top_between != top_degree else "")
          + (f"Clustering is {clustering:.3f} against {clustering_random:.3f} for a random graph "
             f"of this size and density" + (f", and the mean path length is {path_length:.2f} "
                                            f"against {path_random:.2f}" if path_length is not None
                                            and path_random is not None and
                                            np.isfinite(path_random) else "")
             + ". The benchmark is not optional: a clustering coefficient of 0.3 is high in a "
               "sparse network and low in a dense one, so the raw number says nothing on its own. ")
          + ((f"Degree assortativity is {assortativity:+.3f}: " + (
              "well-connected nodes tie to each other, giving a resilient core and a periphery "
              "that is easy to cut off. " if assortativity > 0.05 else
              "hubs tie to nodes with few ties rather than to each other — the star-like pattern "
              "of a network organised around intermediaries, a few traders each dealing with many "
              "smallholders who do not deal with one another, which makes the intermediaries very "
              "hard to bypass. " if assortativity < -0.05 else
              "who ties to whom is not sorted by how connected they are. "))
             if assortativity is not None and np.isfinite(assortativity) else "")
          + ("The graph is disconnected, so the eigenvector centrality is not unique — the leading "
             "eigenvector can sit entirely on one component — and nodes in different components "
             "cannot be compared by it. PageRank is well defined there and is the column to use. "
             if eig_ambiguous else "")
          + "Closeness on a disconnected graph is the Wasserman-Faust form, scaled by the share of "
            "the network each node can reach; without that scaling a node in a tiny isolated "
            "clique comes out as the most central in the whole network. Betweenness splits credit "
            "equally among all shortest paths of the same length, by the Brandes accumulation.")
    ar = (f"{nodes} عقدة و{_n(ties)} وصلة، بكثافة {density:.3f}"
          + (f"، في {components} مكوّناتٍ منفصلة" if components > 1 else "، وكلها متصلة")
          + ". "
          "وتُعلَن خمسة مقاييس للمركزية لأنها تجيب خمسة أسئلةٍ مختلفة وتتخالف: فالدرجة تسأل كم "
          "تعرف من الناس، والقرب كم تبلغ الجميع سريعاً، والتوسّط كم يجب أن يمرّ بك، والمتجه الذاتي "
          "هل من تعرفهم موصولون هم أنفسهم، وبيج-رانك الأمر نفسه بمعامل تخميدٍ يُبقيه معرَّفاً على "
          "رسمٍ موجَّه. "
          + (f"و«{top_between}» الأعلى توسّطاً بينما «{top_degree}» الأكثر وصلات. والتخالف هو "
             "النتيجة: فالأول وسيطٌ بين الجماعات والثاني مركزيٌّ داخل واحدة، وإزالة الوسيط تكسر "
             "الشبكة بما لا تكسره إزالة المحور. وفي شبكة سوقٍ يكون ذلك الفرق هو الفرق بين تاجرٍ "
             "يمكن تجاوزه وآخر لا يمكن. "
             if top_between and top_degree and top_between != top_degree else "")
          + (f"والتعنقد {clustering:.3f} في مقابل {clustering_random:.3f} لرسمٍ عشوائي بهذا الحجم "
             f"وهذه الكثافة" + (f"، ومتوسط طول المسار {path_length:.2f} في مقابل "
                                f"{path_random:.2f}" if path_length is not None and
                                path_random is not None and np.isfinite(path_random) else "")
             + ". والمرجع ليس اختيارياً: فمعامل تعنقدٍ 0.3 عالٍ في شبكةٍ متناثرة ومنخفض في كثيفة، "
               "فالرقم الخام لا يقول شيئاً وحده. ")
          + ((f"وتجاذب الدرجات {assortativity:+.3f}: " + (
              "فالعقد الموصولة جيداً تتواصل بعضها ببعض، فيكون قلبٌ صامد وأطرافٌ يسهل قطعها. "
              if assortativity > 0.05 else
              "فالمحاور تتواصل بعقدٍ قليلة الوصلات لا بعضها ببعض — وهو النمط النجمي لشبكةٍ منظَّمة "
              "حول وسطاء، تجّارٌ قليلون يتعامل كلٌّ منهم مع صغار مزارعين كثيرين لا يتعاملون بعضهم "
              "مع بعض، فيصير تجاوز الوسطاء صعباً جداً. " if assortativity < -0.05 else
              "فمن يتواصل بمن غير مرتَّبٍ بمقدار الوصل. "))
             if assortativity is not None and np.isfinite(assortativity) else "")
          + ("والرسم غير متصل، فمركزية المتجه الذاتي غير وحيدة — إذ قد يستقر المتجه القائد كله على "
             "مكوّنٍ واحد — ولا تُقارَن بها عقدٌ في مكوّناتٍ مختلفة. وبيج-رانك معرَّف هناك وهو "
             "العمود الذي يُستعمل. " if eig_ambiguous else "")
          + "والقرب على رسمٍ غير متصل بصيغة واسرمان-فاوست، مُقيَّساً بنصيب الشبكة الذي تبلغه كل "
            "عقدة؛ وبدون ذلك القياس تخرج عقدةٌ في زمرةٍ معزولةٍ صغيرة أكثرَ الشبكة كلها مركزية. "
            "والتوسّط يقسم الفضل بالسواء على كل أقصر المسارات المتساوية الطول، بتراكم برانديس.")
    return (ar if lang == "ar" else en), [REFS["freeman"], REFS["brandes"], REFS["wasserman"],
                                          REFS["bonacich"], REFS["page_brin"],
                                          REFS["watts_strogatz"], REFS["newman_assort"]]


def _comm(lang, communities=0, q=0.0, smallest=0, limit=0.0, spread=0.0, restarts=0,
          largest_share=0.0):
    en = (f"{communities} communities with a modularity of {q:.3f}. "
          "Modularity is the share of ties inside groups minus what the degree distribution alone "
          "would put there, so it is measured against the configuration null model. The null is "
          "the whole point: any partition of any graph puts some ties inside groups, and a number "
          "without a baseline says nothing. "
          + ("Above about 0.3, so there is structure here beyond what degree alone explains and "
             "the partition is worth interpreting. " if q >= 0.3 else
             "Below about 0.3, so the grouping is weak — close to what the degree distribution "
             "alone would produce. The communities should not be given names and interpreted at "
             "this level. ")
          + (f"The smallest community has {smallest} member(s), and modularity cannot resolve "
             f"groups below roughly {limit:.0f} ties' worth in a network this size. That is the "
             "resolution limit, and it is a property of the objective rather than of any "
             "algorithm: smaller real communities are merged into their neighbours and no amount "
             "of optimisation recovers them. Raising the resolution parameter is the only way to "
             "look for them, and it is not a way of getting a better answer at the default. "
             if smallest < limit else "")
          + f"The largest community holds {largest_share:.0%} of the nodes. "
          + f"The method is greedy — node moves, then community merges, from {restarts} visiting "
            f"order(s) with the best kept — so the answer is a local maximum in principle. The "
            f"orders spanned {spread:.3f} of modularity between them, which measures how much the "
            "partition depends on the order rather than on the network: near zero means it is "
            "robust, and a wide spread means several quite different groupings fit about as well "
            "and choosing one to interpret would be arbitrary.")
    ar = (f"{communities} مجتمعاً بمعامل نمائط {q:.3f}. "
          "ومعامل النمائط هو نصيب الوصلات داخل الجماعات ناقصاً ما يضعه توزيع الدرجات وحده، فهو "
          "مقيسٌ في مقابل نموذج التشكيل الصفري. والصفري هو المقصود كله: فأي تقسيمٍ لأي رسم يضع "
          "بعض الوصلات داخل الجماعات، ورقمٌ بلا خط أساسٍ لا يقول شيئاً. "
          + ("وهو فوق 0.3 تقريباً، فثمة بنيةٌ هنا تتجاوز ما تفسره الدرجة وحدها، والتقسيم يستحق "
             "التأويل. " if q >= 0.3 else
             "وهو دون 0.3 تقريباً، فالتجميع ضعيف — قريبٌ من الذي يُنتجه توزيع الدرجات وحده. ولا "
             "ينبغي تسمية المجتمعات وتأويلها عند هذا المستوى. ")
          + (f"وأصغر مجتمعٍ فيه {smallest} عضواً، ومعامل النمائط لا يستطيع فصل جماعاتٍ دون نحو "
             f"{limit:.0f} من قيمة الوصلات في شبكةٍ بهذا الحجم. وذلك حدّ الفصل، وهو خاصيةٌ للدالة "
             "الهدفية لا لأي خوارزمية: فالمجتمعات الحقيقية الأصغر تُدمج في جيرانها ولا يستعيدها "
             "أي قدرٍ من التحسين. ورفع معلمة الفصل هو السبيل الوحيد للبحث عنها، وليس سبيلاً إلى "
             "جوابٍ أفضل عند الوضع الافتراضي. " if smallest < limit else "")
          + f"وأكبر مجتمعٍ يضم {largest_share:.0%} من العقد. "
          + f"والطريقة طمّاعة — انتقال عقدٍ ثم دمج مجتمعات، من {restarts} ترتيب زيارةٍ بإبقاء "
            f"الأفضل — فالجواب أعلى محليٌّ من حيث المبدأ. وقد تباينت الترتيبات بمقدار {spread:.3f} "
            "من معامل النمائط بينها، وذلك يقيس مقدار توقّف التقسيم على الترتيب لا على الشبكة: "
            "فالقريب من الصفر يعني أنه صامد، والتباين الواسع يعني أن تجميعاتٍ عدة مختلفة تلائم "
            "بالقدر نفسه تقريباً، واختيار واحدٍ للتأويل تعسّف.")
    return (ar if lang == "ar" else en), [REFS["newman_girvan"], REFS["blondel"],
                                          REFS["fortunato"], REFS["jackson"]]


def _ca(lang, rule=None, settled=False, period=None, steps=0, universal=False, chaotic=False,
        kind="elementary", population=None):
    if kind == "life":
        en = ("Conway's Game of Life: a live cell with two or three live neighbours survives, and "
              "an empty cell with exactly three becomes live. "
              + ("The pattern is still — every cell has exactly the neighbours it needs. "
                 if period == 1 else
                 f"The pattern repeats with period {period}. " if period else
                 "No repetition within the run; most random starts settle into a mixture of still "
                 "lifes and small oscillators within a few hundred steps. ")
              + "Nothing in those two rules mentions shapes, and nothing mentions movement. Both "
                "come out anyway: still lifes, oscillators, and gliders that travel across the "
                "grid forever. That is what emergence means, and it is the whole argument for "
                "simulating individuals rather than aggregates — the behaviour that matters is the "
                "behaviour nobody wrote down. "
              + "Life is also computationally universal, so there is no closed form for what it "
                "will do. That is a proof about the system and not a want of cleverness on "
                "anybody's part.")
        ar = ("لعبة الحياة لكونوي: الخلية الحيّة بجارين أو ثلاثة أحياء تبقى، والخلية الفارغة بثلاثة "
              "بالضبط تحيا. "
              + ("والنمط ساكن — فلكل خليةٍ الجيران الذين تحتاجهم بالضبط. " if period == 1 else
                 f"والنمط يتكرر بدور {period}. " if period else
                 "ولا تكرار في المدى؛ ومعظم البدايات العشوائية تستقر في خليطٍ من سواكن ومذبذباتٍ "
                 "صغيرة في غضون مئات قليلة من الخطوات. ")
              + "ولا شيء في تلك القاعدتين يذكر أشكالاً، ولا شيء يذكر حركة. ويخرج الأمران على ذلك: "
                "سواكنُ ومذبذباتٌ ومُنزلِقات تسير على الشبكة إلى الأبد. وذلك معنى الانبثاق، وهو "
                "الحجة كلها لمحاكاة الأفراد لا المجاميع — فالسلوك الذي يهمّ هو الذي لم يكتبه أحد. "
              + "والحياة شاملةٌ حسابياً أيضاً، فلا صيغة مغلقة لما ستفعله. وذلك برهانٌ عن النظام لا "
                "قلة حيلةٍ من أحد.")
        return (ar if lang == "ar" else en), [REFS["gardner"], REFS["berlekamp"],
                                              REFS["vonneumann"], REFS["wolfram02"]]
    en = (f"Elementary cellular automaton rule {rule}: a cell's next state is read from itself and "
          "its two neighbours, so eight neighbourhoods give one bit each and there are 256 rules "
          "in all. "
          + ("The pattern reaches a fixed point. " if settled else
             f"The pattern repeats with period {period}, so running it longer adds nothing. "
             if period else
             f"No repetition in {steps} steps. ")
          + ("Rule 110 is computationally universal: any computation whatever can be encoded in "
             "its starting row. No closed form for its behaviour can exist — that is a theorem, "
             "and it is the sharpest available answer to the objection that a simulation which "
             "cannot be solved analytically is not real science. "
             if universal else "")
          + ("Rule 30 is chaotic from a single live cell, and its centre column passes statistical "
             "randomness tests well enough to have been used as a random number generator. "
             "Deterministic and unpredictable are not opposites. " if chaotic else "")
          + "Among the 256 rules are ones that die out, ones that repeat, ones that draw fractals "
            "and ones that compute. The rule is one line in each case, and nothing in the line "
            "says which of the four it will be: the only way to know is to run it.")
    ar = (f"أوتومات خلوي أوّلي بالقاعدة {rule}: حالة الخلية التالية تُقرأ منها ومن جاريها، فثماني "
          "جِوارات تعطي بتاً لكلٍّ منها و256 قاعدةً في الجملة. "
          + ("والنمط يبلغ نقطةً ثابتة. " if settled else
             f"والنمط يتكرر بدور {period}، فتشغيله أطول لا يضيف شيئاً. " if period else
             f"ولا تكرار في {steps} خطوة. ")
          + ("والقاعدة 110 شاملةٌ حسابياً: فأي حسابٍ كان يمكن ترميزه في صفّها الابتدائي. ولا يمكن "
             "أن توجد صيغةٌ مغلقة لسلوكها — وذلك مبرهنة، وهو أحدّ جوابٍ متاح على الاعتراض بأن "
             "محاكاةً لا تُحلّ تحليلياً ليست علماً حقيقياً. " if universal else "")
          + ("والقاعدة 30 فَوضيّة من خليةٍ حيّةٍ واحدة، وعمودها الأوسط يجتاز اختبارات العشوائية "
             "الإحصائية بما كفى لاستعماله مولّد أعدادٍ عشوائية. والحتميّ واللامتوقَّع ليسا نقيضين. "
             if chaotic else "")
          + "وبين القواعد الـ256 ما يخبو وما يتكرر وما يرسم كسيريات وما يحسب. والقاعدة سطرٌ واحد في "
            "كل حالة، ولا شيء في السطر يقول أيّ الأربع ستكون: والسبيل الوحيد إلى المعرفة تشغيلها.")
    return (ar if lang == "ar" else en), [REFS["wolfram84"], REFS["wolfram02"], REFS["cook"],
                                          REFS["vonneumann"]]


def code(topic: str) -> dict:
    """Python, R and Stata for the model on screen, with an honest note on what each can do."""
    t = str(topic)
    if t in ("sysdyn", "loops", "validate"):
        py = ["from analytics import sysdyn as sd",
              "# a stock-and-flow model: stocks, the flows that fill and drain them, and the links",
              "m = sd.Model(",
              '    stocks={"cropland": 3.7, "productivity": 6.5, "population": 105.0},',
              "    flows={",
              '        "encroachment": lambda t, s, p: p["land_loss"] * s["cropland"],',
              '        "research": lambda t, s, p: p["yield_growth"] * s["productivity"],',
              '        "births": lambda t, s, p: p["pop_growth"] * s["population"]},',
              '    links={"cropland": {"encroachment": -1},',
              '           "productivity": {"research": +1},',
              '           "population": {"births": +1}},',
              '    params={"land_loss": 0.004, "yield_growth": 0.015, "pop_growth": 0.017},',
              '    non_negative=["cropland", "population"],',
              '    auxiliaries={"self sufficiency %": lambda t, s, p: 100 * s["cropland"]',
              '                 * s["productivity"] / (0.18 * s["population"] * 0.1)})',
              'r = sd.simulate(m, 30.0, dt=0.25)      # fourth-order Runge-Kutta by default',
              'print(r["path"].tail()); print("step-halving error:", r["step error"])',
              "",
              "# the three tests that decide whether to believe it:",
              'print(sd.extreme_conditions(m, 30.0)["table"])      # push each parameter to 0 and 100x',
              'print(sd.sensitivity(m, 30.0, of="cropland")["table"])',
              'print(sd.reproduce(actual_series, r["path"]["cropland"][::4])["table"])  # Theil U',
              "",
              "# the structure, before any simulation:",
              'print(sd.loops([("price", "planting", +1), ("planting", "supply", +1),',
              '                ("supply", "price", -1)])["table"])',
              "",
              '# a policy comparison, with the dip on the way as well as the end state:',
              'print(sd.policies(m, 30.0, {"reclaim": {"land_loss": 0.001}})["table"])']
        r = ["# deSolve is the standard ODE solver in R; a stock-and-flow model is one function",
             "# install.packages(c('deSolve', 'readsdr'))",
             "library(deSolve)",
             "model <- function(t, y, p) {",
             "  with(as.list(c(y, p)), {",
             "    d_cropland     <- -land_loss * cropland",
             "    d_productivity <-  yield_growth * productivity",
             "    d_population   <-  pop_growth * population",
             "    list(c(d_cropland, d_productivity, d_population),",
             "         self_suff = 100 * cropland * productivity / (0.18 * population * 0.1))",
             "  })",
             "}",
             "y0 <- c(cropland = 3.7, productivity = 6.5, population = 105)",
             "p  <- c(land_loss = 0.004, yield_growth = 0.015, pop_growth = 0.017)",
             "out <- ode(y0, seq(0, 30, by = 0.25), model, p, method = 'rk4')",
             "",
             "# Use method='rk4' or the default lsoda, NOT 'euler'. Euler on a model with a strong",
             "# loop produces oscillation that belongs to the step size, and the standard way to",
             "# notice is to halve the step and see whether the answer moves:",
             "out2 <- ode(y0, seq(0, 30, by = 0.125), model, p, method = 'rk4')",
             "max(abs(out[, 'cropland'] - out2[seq(1, nrow(out2), 2), 'cropland']))",
             "",
             "# readsdr imports a Vensim or Stella model (.mdl, .xmile) directly, which is the",
             "# practical route when the model was built in one of those."]
        stt = ["* Stata has no ODE solver and no system dynamics package. A small model can be",
               "* stepped in Mata, but for anything with feedback the honest recommendation is",
               "* Python, R, or Vensim/Stella.",
               "mata:",
               "dt = 0.25; T = 30/dt",
               "cropland = 3.7; productivity = 6.5; population = 105",
               "for (i = 1; i <= T; i++) {",
               "    // fourth-order Runge-Kutta, not Euler: write the four stages out",
               "    // k1 = f(y), k2 = f(y + dt/2 k1), k3 = f(y + dt/2 k2), k4 = f(y + dt k3)",
               "    // y = y + dt/6 (k1 + 2k2 + 2k3 + k4)",
               "}",
               "end",
               "* Whatever the tool, report the step-halving check beside the result. A system",
               "* dynamics model whose answer moves when the step changes is reporting the",
               "* integration scheme, and the reader cannot tell from the curve."]
    elif t == "bullwhip":
        py = ["from analytics import sysdyn as sd",
              "r = sd.bullwhip(stages=4, lead=2, forecast=5, periods=2000)",
              'print(r["table"])            # variance at each stage, and the ratio to the one below',
              'print(r["amplification"], "vs the closed form", r["analytic"])',
              "# one stage, to check the simulation against Chen et al.'s 1 + 2L/p + 2L^2/p^2:",
              'one = sd.bullwhip(stages=1, lead=2, forecast=5, periods=20000)',
              'print(one["amplification"], one["analytic"])',
              "# the two levers:",
              'sd.bullwhip(stages=4, lead=2, forecast=5, smoothing=0.3)   # order smoothing',
              'sd.bullwhip(stages=1, lead=2, forecast=5)                  # shared final demand']
        r = ["# the simulation is twenty lines; no package needed",
             "bullwhip <- function(stages = 4, L = 2, p = 5, n = 2000, mu = 100, sd_ = 20) {",
             "  d <- pmax(rnorm(n, mu, sd_), 0)",
             "  incoming <- d; v <- var(d[-(1:40)])",
             "  out <- numeric(stages)",
             "  for (k in seq_len(stages)) {",
             "    q <- numeric(n); pos <- 0",
             "    for (t in seq_len(n)) {",
             "      win <- incoming[max(1, t - p + 1):t]",
             "      pos <- pos - incoming[t]                 # observe demand, THEN order",
             "      q[t] <- max(incoming[t] + (L * mean(win) - pos - incoming[t]), 0)",
             "      pos <- pos + q[t]",
             "    }",
             "    out[k] <- var(q[-(1:40)]) / v; incoming <- q",
             "  }",
             "  out",
             "}",
             "# The timing is not a detail. Observing the period's demand before ordering gives",
             "# q_t = d_t + (L/p)(d_t - d_{t-p}), whose variance ratio is exactly Chen et al.'s",
             "# 1 + 2L/p + 2L^2/p^2. Order before observing and the closed form is different, so",
             "# a validation against the published formula would silently be out by a fifth."]
        stt = ["* Straightforward in Stata, because it is one recursion over time:",
               "clear",
               "set obs 2000",
               "gen t = _n",
               "gen demand = max(rnormal(100, 20), 0)",
               "tsset t",
               "gen ma = (demand + L.demand + L2.demand + L3.demand + L4.demand) / 5",
               "* order-up-to with lead time 2, observing this period's demand first:",
               "gen order = demand + (2/5) * (demand - L5.demand)",
               "summarize demand order",
               "display \"amplification = \" r(Var) / r(Var)   // compute each variance separately",
               "* Report the ratio stage by stage. A single number for the whole chain hides",
               "* which link is amplifying, and that is where the fix has to go."]
    elif t in ("schelling", "diffusion", "epidemic", "market", "landuse"):
        py = ["from analytics import abm",
              "# segregation out of a mild preference",
              'sch = abm.schelling(size=40, tolerance=0.35, vacancy=0.12)',
              'print(sch["initial segregation"], "->", sch["segregation"], "settled:", sch["settled"])',
              "",
              "# adoption, against the exact expectation of the agent rule and the Bass curve",
              'dif = abm.diffusion(n=4000, p=0.01, q=0.35, periods=30, replications=20)',
              'print(dif["curve"].head()); print("gap to its own rule:", dif["rule gap"])',
              "",
              "# an epidemic, against the deterministic final-size relation",
              'epi = abm.epidemic(n=5000, beta=0.3, gamma=0.1, replications=20)',
              'print(epi["R0"], epi["mean of epidemics"], epi["analytic final size"],',
              '      "faded out in", epi["fizzle rate"])',
              "",
              "# the cobweb, against the analytic stability condition b/d",
              'mk = abm.market(n=300, a=200, b=1.5, c=20, d=1.0, naive=1.0)',
              'print(mk["regime"], mk["slope ratio"], mk["measured growth factor"])',
              "",
              "# land use, with neighbour influence, inertia and a water limit",
              'lu = abm.land_use(size=30, periods=25, water_limit=1500)',
              'print(lu["shares"].tail()); print("blocked by water:", lu["rationed"])']
        r = ["# R has no mature ABM framework; NetLogo via nlrx is the usual route, and small",
             "# models are quicker written directly.",
             "# install.packages(c('nlrx', 'igraph'))",
             "",
             "# Schelling in base R, which is most of what an ABM is:",
             "schelling <- function(size = 40, tol = 0.35, vac = 0.12, rounds = 200) {",
             "  g <- matrix(sample(c(0, 1, 2), size^2, TRUE, c(vac, (1-vac)/2, (1-vac)/2)),",
             "              size, size)",
             "  like_share <- function(g) {",
             "    f <- function(v) {",
             "      p <- rbind(0, cbind(0, (g == v) * 1, 0), 0)",
             "      s <- matrix(0, size, size)",
             "      for (dr in -1:1) for (dc in -1:1) if (dr || dc)",
             "        s <- s + p[(2+dr):(size+1+dr), (2+dc):(size+1+dc)]",
             "      s",
             "    }",
             "    n1 <- f(1); n2 <- f(2); tot <- n1 + n2",
             "    ifelse(tot == 0, 1, ifelse(g == 1, n1, n2) / pmax(tot, 1))",
             "  }",
             "  for (i in seq_len(rounds)) {",
             "    unhappy <- which(g > 0 & like_share(g) < tol)",
             "    empty <- which(g == 0)",
             "    if (!length(unhappy) || !length(empty)) break",
             "    k <- min(length(unhappy), length(empty))",
             "    u <- sample(unhappy, k); e <- sample(empty, k)",
             "    g[e] <- g[u]; g[u] <- 0",
             "  }",
             "  g",
             "}",
             "# Always replicate. One run of a stochastic model is one draw, and reporting a",
             "# single grid as 'the result' is the standard error in this literature."]
        stt = ["* Stata is not an agent-based modelling tool and should not be used as one. A",
               "* lattice model in Mata is possible and painful; NetLogo, Python (Mesa) or R are",
               "* the right tools, and saying so is more useful than a Mata loop nobody will run.",
               "* What Stata IS good for is analysing the OUTPUT of an ABM:",
               "import delimited abm_runs.csv, clear",
               "* the response surface across a parameter sweep, with replications:",
               "collapse (mean) outcome (sd) sd_outcome = outcome, by(beta gamma)",
               "twoway contour outcome beta gamma",
               "* and a regression of the outcome on the parameters is a legitimate",
               "* meta-model of the simulation, as long as it is labelled as one:",
               "regress outcome beta gamma c.beta#c.gamma",
               "* The interaction term is the whole point: a policy that works at one contact",
               "* rate and not another is a different finding from one that works a bit less well."]
    elif t == "montecarlo":
        py = ["from analytics import abm",
              "# replicate a stochastic model and report the distribution, not a path",
              'mc = abm.replicate(abm.epidemic, draws=300, n=2000, beta=0.3, gamma=0.1,',
              '                   of=["R0", "fizzle rate", "mean of epidemics"])',
              'print(mc["table"])        # mean, sd, standard error, 5th and 95th percentile',
              'print(mc["convergence"])  # the standard error against the 1/sqrt(n) rate',
              "",
              "# a parameter sweep, replicated at every point",
              'sw = abm.sweep(abm.epidemic, {"beta": [0.1, 0.15, 0.2, 0.25, 0.3]},',
              '               of="mean of epidemics", replications=20, n=2000, gamma=0.1)',
              'print(sw["table"])',
              "# two parameters give the interaction, which is usually the finding:",
              'abm.sweep(abm.epidemic, {"beta": [0.2, 0.3], "gamma": [0.05, 0.1, 0.2]},',
              '          of="mean of epidemics", replications=20, n=2000)']
        r = ["# replicate, then summarise the distribution — never one run",
             "library(parallel)",
             "draws <- mclapply(1:300, function(i) { set.seed(i); run_model() },",
             "                  mc.cores = detectCores() - 1)",
             "v <- vapply(draws, function(d) d$outcome, numeric(1))",
             "c(mean = mean(v), sd = sd(v), se = sd(v) / sqrt(length(v)),",
             "  q05 = quantile(v, 0.05), q95 = quantile(v, 0.95))",
             "",
             "# the convergence check, which catches a correlated seed:",
             "ns <- c(40, 80, 160, 300)",
             "ses <- sapply(ns, function(m) sd(v[1:m]) / sqrt(m))",
             "ses[1] / ses[length(ses)]          # should be about sqrt(300/40) = 2.74",
             "# A ratio far below that means the draws are not independent and every confidence",
             "# interval in the paper is too narrow. set.seed(i) inside the worker, not outside.",
             "",
             "# a sweep with replications, in long form so the uncertainty survives:",
             "grid <- expand.grid(beta = seq(0.1, 0.3, 0.05), rep = 1:20)",
             "grid$outcome <- mapply(function(b, r) { set.seed(r); run_model(beta = b)$outcome },",
             "                       grid$beta, grid$rep)",
             "aggregate(outcome ~ beta, grid, function(x) c(mean(x), sd(x)))"]
        stt = ["* Stata is well suited to this half of the work: the simulation runs elsewhere and",
               "* Stata analyses the draws.",
               "simulate outcome = r(outcome), reps(300) seed(12345) : my_program",
               "summarize outcome, detail",
               "centile outcome, centile(5 95)",
               "* report the percentiles, not only the mean: a policy that is good on average and",
               "* catastrophic in the lower tenth is not a good policy.",
               "",
               "* the convergence check on the standard error:",
               "foreach m in 40 80 160 300 {",
               "    quietly summarize outcome in 1/`m'",
               "    display \"`m' draws: se = \" r(sd) / sqrt(`m')",
               "}",
               "* Halving the standard error needs four times the draws. State the number of",
               "* replications behind every reported point; a sweep without it cannot be assessed."]
    elif t in ("network", "community"):
        py = ["from analytics import netsci as ns",
              'g = ns.graph(edges=[("Beheira", "Cairo"), ("Sharqia", "Cairo"),',
              '                    ("Minya", "Assiut"), ("Cairo", "Assiut")])',
              'c = ns.centrality(g)',
              'print(c["table"])      # degree, closeness, betweenness, eigenvector, PageRank',
              "# the five disagree, and the disagreement is the finding:",
              '#   highest betweenness = a broker between groups',
              '#   highest degree      = central within one group',
              'print(ns.structure(g)["table"])     # density, clustering, path length, assortativity',
              'com = ns.communities(g)',
              'print(com["summary"], com["modularity"], "restart spread:", com["restart spread"])',
              'print(ns.modularity(g, com["labels"]))']
        r = ["# igraph is the standard, and it is excellent — use it rather than writing these",
             "# install.packages('igraph')",
             "library(igraph)",
             "g <- graph_from_data_frame(edges, directed = FALSE)",
             "data.frame(node = V(g)$name,",
             "           degree = degree(g),",
             "           closeness = closeness(g, normalized = TRUE),",
             "           betweenness = betweenness(g, normalized = TRUE),",
             "           eigen = eigen_centrality(g)$vector,",
             "           pagerank = page_rank(g)$vector)",
             "",
             "cl <- cluster_louvain(g)",
             "modularity(cl); sizes(cl); membership(cl)",
             "",
             "# Three conventions to check before reporting any of these:",
             "#  - closeness on a DISCONNECTED graph: igraph's default drops unreachable pairs,",
             "#    which makes a node in a tiny isolated clique the most central in the network.",
             "#    Use the Wasserman-Faust form, scaling by the share each node can reach.",
             "#  - eigenvector centrality is NOT unique on a disconnected graph: the leading",
             "#    eigenvector can sit entirely on one component. Use PageRank there.",
             "#  - modularity has a resolution limit: below a size that depends on the number of",
             "#    ties, real communities are merged and no algorithm recovers them. Compare",
             "#    cluster_louvain() against cluster_leiden(resolution_parameter = ...).",
             "transitivity(g); mean_distance(g); assortativity_degree(g)"]
        stt = ["* -nwcommands- on SSC is the network suite for Stata (Thomas Grund). It handles",
               "* centrality and visualisation; community detection is thin.",
               "net install nwcommands-ado, from(http://www.nwcommands.org)",
               "nwload edgelist.csv, name(trade)",
               "nwcentrality _degree, generate(deg)",
               "nwcentrality _betweenness, generate(btw)",
               "nwcentrality _closeness, generate(cls)",
               "nwcentrality _eigenvector, generate(eig)",
               "nwsummarize",
               "nwplot, label",
               "* For communities, modularity optimisation or anything beyond the basics, export",
               "* the edge list and use igraph in R or Python. Report the convention used for",
               "* closeness on a disconnected graph; the number is not comparable without it."]
    else:
        py = ["from analytics import abm",
              "r = abm.elementary(rule=110, width=101, steps=60)",
              'print(r["grid"].shape, r["period"], r["settled"])',
              "# the four classes of behaviour, in one line each:",
              'abm.elementary(0)    # dies out',
              'abm.elementary(90)   # Pascal mod 2 — the Sierpinski triangle',
              'abm.elementary(30)   # chaotic; its centre column was used as a RNG',
              'abm.elementary(110)  # computationally universal',
              "",
              "import numpy as np",
              "glider = np.zeros((20, 20), int)",
              "glider[1, 2] = glider[2, 3] = glider[3, 1] = glider[3, 2] = glider[3, 3] = 1",
              'life = abm.life(start=glider, steps=4)',
              'print(life["period"])     # it returns to its own shape, displaced by (1, 1)']
        r = ["# both fit in a few lines of base R; no package needed",
             "elementary <- function(rule = 110, width = 101, steps = 60) {",
             "  bits <- as.integer(intToBits(rule))[1:8]",
             "  row <- integer(width); row[width %/% 2] <- 1",
             "  g <- matrix(0L, steps + 1, width); g[1, ] <- row",
             "  for (t in seq_len(steps)) {",
             "    l <- c(row[width], row[-width]); r <- c(row[-1], row[1])",
             "    row <- bits[(l * 4 + row * 2 + r) + 1]",
             "    g[t + 1, ] <- row",
             "  }",
             "  g",
             "}",
             "image(t(elementary(110)[(61:1), ]), col = c('white', 'black'))",
             "",
             "life_step <- function(g) {",
             "  p <- rbind(0, cbind(0, g, 0), 0); n <- matrix(0L, nrow(g), ncol(g))",
             "  for (dr in -1:1) for (dc in -1:1) if (dr || dc)",
             "    n <- n + p[(2+dr):(nrow(g)+1+dr), (2+dc):(ncol(g)+1+dc)]",
             "  (g == 1 & (n == 2 | n == 3)) | (g == 0 & n == 3)",
             "}",
             "# Rule 110 and Life are both computationally universal, so there is no closed form",
             "# for what either will do. Running it is not a shortcut nobody found; it is the only",
             "# route there is, and that is a theorem."]
        stt = ["* A cellular automaton is a lattice update, which Mata can do, though a picture is",
               "* the point and Stata is poor at that:",
               "mata:",
               "rule = 110; width = 101; steps = 60",
               "bits = J(1, 8, 0)",
               "for (i = 1; i <= 8; i++) bits[i] = mod(floor(rule / 2^(i-1)), 2)",
               "row = J(1, width, 0); row[floor(width/2)] = 1",
               "G = J(steps + 1, width, 0); G[1, .] = row",
               "for (t = 1; t <= steps; t++) {",
               "    l = (row[width], row[1..width-1])",
               "    r = (row[2..width], row[1])",
               "    idx = l :* 4 + row :* 2 + r",
               "    for (j = 1; j <= width; j++) row[j] = bits[idx[j] + 1]",
               "    G[t+1, .] = row",
               "}",
               "end",
               "* For the picture, export G and plot it in R or Python."]
    return {"Python": "\n".join(py), "R": "\n".join(r), "Stata": "\n".join(stt)}
