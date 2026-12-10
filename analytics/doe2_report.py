# ==========================================
# Aetheris Research - v1.15.1 methodology, references, interpretation and code
# ==========================================
"""Reporting for response surfaces, screening designs, stability analysis and incomplete blocks."""
from __future__ import annotations

REFS = {
    "bw": "Box, G. E. P. & Wilson, K. B. (1951). On the experimental attainment of optimum conditions. Journal of the Royal Statistical Society B, 13(1), 1–45.",
    "bb": "Box, G. E. P. & Behnken, D. W. (1960). Some new three level designs for the study of quantitative variables. Technometrics, 2(4), 455–475.",
    "bd": "Box, G. E. P. & Draper, N. R. (2007). Response Surfaces, Mixtures, and Ridge Analyses (2nd ed.). Wiley.",
    "bhh": "Box, G. E. P., Hunter, J. S. & Hunter, W. G. (2005). Statistics for Experimenters: Design, Innovation, and Discovery (2nd ed.). Wiley.",
    "mont": "Montgomery, D. C. (2017). Design and Analysis of Experiments (9th ed.). Wiley.",
    "myers": "Myers, R. H., Montgomery, D. C. & Anderson-Cook, C. M. (2016). Response Surface Methodology (4th ed.). Wiley.",
    "ds": "Derringer, G. & Suich, R. (1980). Simultaneous optimization of several response variables. Journal of Quality Technology, 12(4), 214–219.",
    "hoerl": "Hoerl, A. E. (1959). Optimum solution of many variables equations. Chemical Engineering Progress, 55, 69–78.",
    "lenth": "Lenth, R. V. (1989). Quick and easy analysis of unreplicated factorials. Technometrics, 31(4), 469–473.",
    "pb": "Plackett, R. L. & Burman, J. P. (1946). The design of optimum multifactorial experiments. Biometrika, 33(4), 305–325.",
    "taguchi": "Taguchi, G. (1986). Introduction to Quality Engineering. Asian Productivity Organization.",
    "rsmpkg": "Lenth, R. V. (2009). Response-surface methods in R, using rsm. Journal of Statistical Software, 32(7), 1–17.",
    "er": "Eberhart, S. A. & Russell, W. A. (1966). Stability parameters for comparing varieties. Crop Science, 6(1), 36–40.",
    "fw": "Finlay, K. W. & Wilkinson, G. N. (1963). The analysis of adaptation in a plant-breeding programme. Australian Journal of Agricultural Research, 14(6), 742–754.",
    "shukla": "Shukla, G. K. (1972). Some statistical aspects of partitioning genotype-environmental components of variability. Heredity, 29(2), 237–245.",
    "wricke": "Wricke, G. (1962). Über eine Methode zur Erfassung der ökologischen Streubreite in Feldversuchen. Zeitschrift für Pflanzenzüchtung, 47, 92–96.",
    "gauch": "Gauch, H. G. (1988). Model selection and validation for yield trials with interaction. Biometrics, 44(3), 705–715.",
    "gollob": "Gollob, H. F. (1968). A statistical model which combines features of factor analytic and analysis of variance techniques. Psychometrika, 33(1), 73–115.",
    "purchase": "Purchase, J. L., Hatting, H. & van Deventer, C. S. (2000). Genotype × environment interaction of winter wheat in South Africa: II. Stability analysis of yield performance. South African Journal of Plant and Soil, 17(3), 101–107.",
    "yan": "Yan, W., Hunt, L. A., Sheng, Q. & Szlavnics, Z. (2000). Cultivar evaluation and mega-environment investigation based on the GGE biplot. Crop Science, 40(3), 597–605.",
    "yank": "Yan, W. & Kang, M. S. (2003). GGE Biplot Analysis: A Graphical Tool for Breeders, Geneticists, and Agronomists. CRC Press.",
    "huehn": "Huehn, M. (1979). Beiträge zur Erfassung der phänotypischen Stabilität. EDV in Medizin und Biologie, 10, 112–117.",
    "nassar": "Nassar, R. & Huehn, M. (1987). Studies on estimation of phenotypic stability: tests of significance for nonparametric measures of phenotypic stability. Biometrics, 43(1), 45–53.",
    "kang": "Kang, M. S. (1988). A rank-sum method for selecting high-yielding, stable corn genotypes. Cereal Research Communications, 16, 113–115.",
    "yates": "Yates, F. (1936). Incomplete randomized blocks. Annals of Eugenics, 7(2), 121–140.",
    "pw": "Patterson, H. D. & Williams, E. R. (1976). A new class of resolvable incomplete block designs. Biometrika, 63(1), 83–92.",
    "federer": "Federer, W. T. (1956). Augmented (or hoonuiaku) designs. Hawaiian Planters' Record, 55, 191–208.",
    "cochran": "Cochran, W. G. & Cox, G. M. (1957). Experimental Designs (2nd ed.). Wiley.",
    "john": "John, J. A. & Williams, E. R. (1995). Cyclic and Computer Generated Designs (2nd ed.). Chapman & Hall.",
    "agricolae": "de Mendiburu, F. (2026). agricolae: Statistical Procedures for Agricultural Research (R package version 1.3-8).",
    "gomez": "Gomez, K. A. & Gomez, A. A. (1984). Statistical Procedures for Agricultural Research (2nd ed.). Wiley.",
    "singh": "Singh, R. K. & Chaudhary, B. D. (1985). Biometrical Methods in Quantitative Genetic Analysis (revised ed.). Kalyani Publishers.",
}


def methodology(topic: str, lang: str = "en", **kw) -> tuple[str, list]:
    """The first parameter is named `topic`, not `kind`, so a reporter below may take a `kind` of
    its own without colliding with it. That collision is silent in the worst way: Streamlit's
    guard turns the TypeError into a warning and the page renders empty.
    """
    f = {"rsm": _rsm, "screening": _screening, "taguchi": _taguchi, "stability": _stability, "ibd": _ibd,
         "augmented": _augmented}[topic]
    return f(lang, **kw)


def _rsm(lang, design="central composite", order=2, factors=(), responses=(), alpha_type="rotatable", **kw):
    fl = ", ".join(factors)
    en = (f"A {design} design was used to study the joint effect of {fl} on {', '.join(responses)}. The design was "
          f"{alpha_type} and included centre points so that pure error could be separated from lack of fit. A "
          f"{'second' if order == 2 else 'first'}-order polynomial was fitted to the coded factors by ordinary least "
          "squares; the adequacy of the model was judged by the analysis of variance of its linear, interaction and "
          "quadratic terms, the lack-of-fit test against pure error, and the coefficients of determination (R², "
          "adjusted R² and predicted R² from PRESS). " +
          ("The stationary point was obtained from the canonical form of the fitted surface, its nature established "
           "from the eigenvalues of the matrix of second-order coefficients, and the optimum region explored along "
           "the canonical path (ridge analysis) when the stationary point fell outside the experimental region. "
           if order == 2 else "The path of steepest ascent was followed to approach the optimum region. ") +
          "Computations followed Myers, Montgomery & Anderson-Cook (2016) and were verified against the R package rsm.")
    ar = (f"استُخدم تصميم {_ar_design(design)} لدراسة الأثر المشترك لـ {fl} في {'، '.join(responses)}. وكان التصميم "
          f"{_ar_alpha(alpha_type)} وتضمّن نقاطاً مركزية لفصل الخطأ الصرف عن عدم مطابقة النموذج. وقُدِّر نموذج متعدد "
          f"الحدود من {'الدرجة الثانية' if order == 2 else 'الدرجة الأولى'} بالمربعات الصغرى على المتغيرات المرمَّزة؛ "
          "وحُكم على كفاية النموذج بتحليل تباين حدوده الخطية والتفاعلية والتربيعية، واختبار عدم المطابقة مقابل الخطأ "
          "الصرف، ومعاملات التحديد (R² والمعدَّل والتنبؤي المحسوب من PRESS). " +
          ("واستُخرجت النقطة الثابتة من الصورة القانونية لسطح الاستجابة، وحُدِّدت طبيعتها من القيم الذاتية لمصفوفة "
           "معاملات الدرجة الثانية، واستُكشفت منطقة المثلى على المسار القانوني (تحليل الحرف) عندما تقع النقطة الثابتة "
           "خارج منطقة التجربة. " if order == 2 else "واتُّبع مسار الانحدار الأشد صعوداً للاقتراب من منطقة المثلى. ") +
          "واتُّبعت في الحسابات منهجية Myers وMontgomery وAnderson-Cook (2016) وتحقَّق منها مقابل حزمة rsm في R.")
    keys = ["bw", "bd", "myers", "mont", "rsmpkg"] + (["bb"] if "Behnken" in design else []) + (["hoerl"] if order == 2 else [])
    if kw.get("desirability"):
        keys.append("ds")
        en += (" Several responses were optimised simultaneously by the desirability function of Derringer & Suich "
               "(1980): each response was transformed to a desirability between 0 and 1 and their geometric mean was "
               "maximised inside the experimental region.")
        ar += (" وعُظِّمت عدة استجابات في آن واحد بدالة الاستصواب لـ Derringer وSuich (1980): حُوِّلت كل استجابة إلى "
               "درجة استصواب بين صفر وواحد وعُظِّم متوسطها الهندسي داخل منطقة التجربة.")
    return (ar if lang == "ar" else en), [REFS[k] for k in dict.fromkeys(keys)]


def _ar_design(d):
    return {"central composite": "مركب مركزي", "Box-Behnken": "بوكس-بنكن"}.get(d, d)


def _ar_alpha(a):
    return {"rotatable": "دوّاراً", "face-centred (CCF)": "ذا وجوه مركزية", "spherical": "كروياً", "custom": "مخصصاً"}.get(a, a)


def _screening(lang, k=5, p=2, res=4, runs=8, **kw):
    en = (f"Seven candidate factors were screened in a 2^({k}-{p}) fractional factorial design of resolution "
          f"{'I' * res if res < 4 else ('IV' if res == 4 else 'V')} in {runs} runs. Because the design is "
          "unreplicated, the effects were judged by Lenth's pseudo standard error, with the margin of error and the "
          "simultaneous margin of error, and displayed on half-normal and Pareto plots; the alias structure was "
          "examined before interpreting any two-factor interaction. Computations followed Box, Hunter & Hunter (2005) "
          "and Montgomery (2017).")
    ar = (f"فُرزت العوامل المرشَّحة في تصميم عاملي جزئي 2^({k}-{p}) من الرتبة "
          f"{'الثالثة' if res == 3 else ('الرابعة' if res == 4 else 'الخامسة')} في {runs} معاملة. ولأن التصميم بلا "
          "مكررات، حُكم على الآثار بالخطأ المعياري الزائف لـ Lenth مع هامش الخطأ وهامش الخطأ المتزامن، وعُرضت على "
          "مخططي نصف الطبيعي وباريتو؛ وفُحص هيكل التداخل قبل تفسير أي تفاعل ثنائي. واتُّبعت منهجية Box وHunter "
          "وHunter (2005) وMontgomery (2017).")
    return (ar if lang == "ar" else en), [REFS[k_] for k_ in ("bhh", "mont", "lenth", "pb")]


def _taguchi(lang, array="L9", sn="larger", **kw):
    sn_en = {"larger": "larger-the-better", "smaller": "smaller-the-better", "nominal": "nominal-the-best"}[sn]
    sn_ar = {"larger": "كلما زاد كان أفضل", "smaller": "كلما قلّ كان أفضل", "nominal": "القيمة الاسمية هي الأفضل"}[sn]
    en = (f"The factors were arranged in a Taguchi {array} orthogonal array. For every run the mean response and the "
          f"{sn_en} signal-to-noise ratio were computed, the response table of level means gave the effect of each "
          "factor and its rank, and the optimum combination was taken as the level with the highest signal-to-noise "
          "ratio in each factor; the response at that combination was predicted additively from the grand mean "
          "(Taguchi 1986; Montgomery 2017).")
    ar = (f"رُتِّبت العوامل في مصفوفة تاغوتشي المتعامدة {array}. وحُسب لكل معاملة متوسط الاستجابة ونسبة الإشارة إلى "
          f"الضوضاء على أساس «{sn_ar}»، وأعطى جدول الاستجابة لمتوسطات المستويات أثر كل عامل ورتبته، واختير التركيب "
          "الأمثل بأعلى نسبة إشارة إلى ضوضاء في كل عامل؛ وقُدِّرت الاستجابة عند ذلك التركيب جمعياً من المتوسط العام "
          "(Taguchi 1986؛ Montgomery 2017).")
    return (ar if lang == "ar" else en), [REFS[k] for k in ("taguchi", "mont", "bhh")]


def _stability(lang, methods=("eberhart",), n_gen=0, n_env=0, **kw):
    bits_en, bits_ar, keys = [], [], ["gomez", "singh", "agricolae"]
    if "eberhart" in methods:
        bits_en.append("the joint regression of Eberhart & Russell (1966), in which each genotype's mean is regressed "
                       "on the environmental index and stability is judged by the regression coefficient b (tested "
                       "against unity) and the deviation mean square S²d (tested against zero)")
        bits_ar.append("الانحدار المشترك لإبرهارت وراسل (1966)، إذ يُنحدَر متوسط كل تركيب وراثي على الدليل البيئي "
                       "ويُحكم على ثباته بمعامل الانحدار b (يُختبر مقابل الواحد) ومتوسط مربعات الانحراف S²d (يُختبر مقابل الصفر)")
        keys += ["er", "fw"]
    if "shukla" in methods:
        bits_en.append("Shukla's (1972) stability variance and Wricke's (1962) ecovalence, which partition the "
                       "interaction sum of squares among the genotypes")
        bits_ar.append("تباين الثبات لشوكلا (1972) والقيمة البيئية لفريكه (1962)، وهما يجزّئان مجموع مربعات التفاعل بين التراكيب الوراثية")
        keys += ["shukla", "wricke"]
    if "ammi" in methods:
        bits_en.append("the AMMI model (Gauch 1988), in which the additive main effects are followed by a singular "
                       "value decomposition of the interaction, its axes tested with Gollob's degrees of freedom, and "
                       "stability summarised by the AMMI stability value and the yield-stability index")
        bits_ar.append("نموذج AMMI (Gauch 1988) الذي يُتبع الآثار الرئيسية الجمعية بتحليل القيم المفردة للتفاعل، "
                       "وتُختبر محاوره بدرجات حرية Gollob، ويُلخَّص الثبات بقيمة ثبات AMMI ودليل المحصول والثبات")
        keys += ["gauch", "gollob", "purchase"]
    if "gge" in methods:
        bits_en.append("the GGE biplot (Yan et al. 2000) of the environment-centred data, with the which-won-where "
                       "polygon and the mean-versus-stability view")
        bits_ar.append("مخطط GGE الثنائي (Yan وآخرون 2000) للبيانات الممركزة بيئياً، مع مضلّع «من فاز أين» وعرض المتوسط مقابل الثبات")
        keys += ["yan", "yank"]
    if "nonpar" in methods:
        bits_en.append("the non-parametric measures of Huehn (1979) with the tests of Nassar & Huehn (1987) and "
                       "Kang's (1988) rank-sum")
        bits_ar.append("المقاييس اللامعلمية لهيون (1979) مع اختبارات Nassar وHuehn (1987) ومجموع رتب كانغ (1988)")
        keys += ["huehn", "nassar", "kang"]
    en = (f"The trial was repeated in {n_env} environments with {n_gen} genotypes. After the analysis of each "
          "environment and a test of the homogeneity of the error variances, the genotype × environment interaction "
          "was examined with " + "; ".join(bits_en) + ". Computations were verified against the R package agricolae.")
    ar = (f"كُرِّرت التجربة في {n_env} بيئة بـ {n_gen} تركيباً وراثياً. وبعد تحليل كل بيئة واختبار تجانس تباينات "
          "الخطأ، دُرس تفاعل التركيب الوراثي × البيئة باستخدام " + "؛ ".join(bits_ar) + ". وتحقَّق من الحسابات مقابل حزمة agricolae في R.")
    return (ar if lang == "ar" else en), [REFS[k] for k in dict.fromkeys(keys)]


def _ibd(lang, design="bib", t=0, k=0, r=0, b=0, lam=None, E=None, **kw):
    name_en = {"bib": "a balanced incomplete block design", "lattice": "a lattice design",
               "alpha": "an α-design (resolvable incomplete blocks)"}[design]
    name_ar = {"bib": "تصميم القطاعات غير الكاملة المتوازنة", "lattice": "التصميم الشبكي",
               "alpha": "تصميم ألفا (قطاعات غير كاملة قابلة للتجزئة)"}[design]
    en = (f"The {t} entries were laid out in {name_en} with {b} incomplete blocks of {k} plots and {r} replicates"
          + (f" (λ = {lam})" if lam is not None else "") +
          (f"; the efficiency factor relative to complete blocks was {E:.3f}" if E else "") +
          ". The intra-block analysis gave the adjusted treatment totals Q and the adjusted means, which were compared "
          "with the standard error of a difference of the design; the analysis of variance is reported with treatments "
          "adjusted for blocks and with blocks adjusted for treatments. Smaller blocks were used because complete "
          "blocks of this size would not have been homogeneous (Yates 1936; Cochran & Cox 1957).")
    ar = (f"وُزِّعت {t} سلالة في {name_ar} بـ {b} قطاعاً غير كامل من {k} قطع و{r} مكررات"
          + (f" (λ = {lam})" if lam is not None else "") +
          (f"؛ وبلغ معامل الكفاءة نسبةً إلى القطاعات الكاملة {E:.3f}" if E else "") +
          ". وأعطى التحليل داخل القطاعات المجاميع المعدَّلة Q والمتوسطات المعدَّلة، وقورنت بالخطأ المعياري للفرق في "
          "هذا التصميم؛ ويُعرض تحليل التباين بالمعاملات معدَّلة للقطاعات وبالقطاعات معدَّلة للمعاملات. واستُخدمت قطاعات "
          "أصغر لأن القطاعات الكاملة بهذا الحجم ما كانت لتكون متجانسة (Yates 1936؛ Cochran & Cox 1957).")
    keys = ["yates", "cochran", "gomez", "agricolae"] + (["pw", "john"] if design in ("alpha", "lattice") else [])
    return (ar if lang == "ar" else en), [REFS[k_] for k_ in dict.fromkeys(keys)]


def _augmented(lang, checks=0, new=0, blocks=0, **kw):
    en = (f"An augmented design (Federer 1956) was used: {checks} check cultivars were replicated in each of {blocks} "
          f"blocks and {new} new entries were grown once each. The block effects and the experimental error were "
          "estimated from the checks, the new entries were adjusted for the effect of the block they stood in, and "
          "the four standard errors of a difference (between two checks, between two new entries in the same block or "
          "in different blocks, and between a new entry and a check) were computed accordingly.")
    ar = (f"استُخدم التصميم المعزز (Federer 1956): كُرِّرت {checks} أصناف شاهدة في كل من {blocks} قطاعات، وزُرعت "
          f"{new} سلالة جديدة مرة واحدة لكل منها. وقُدِّرت آثار القطاعات والخطأ التجريبي من الشواهد، وعُدِّلت السلالات "
          "الجديدة بأثر القطاع الذي وقعت فيه، وحُسبت تبعاً لذلك الأخطاء المعيارية الأربعة للفروق (بين شاهدين، وبين "
          "سلالتين جديدتين في قطاع واحد أو في قطاعين مختلفين، وبين سلالة جديدة وشاهد).")
    return (ar if lang == "ar" else en), [REFS[k] for k in ("federer", "cochran", "gomez", "agricolae")]


# --------------------------------------------------------------------------------------------- interpretation
def interpret_rsm(s, cn, lang="en", alpha=0.05) -> str:
    out = []
    an = s.anova.set_index("Source")
    p = lambda v: "< 0.001" if v < 0.001 else f"= {v:.3f}"  # noqa: E731
    for src in [x for x in ("Linear", "Interaction", "Quadratic") if x in an.index]:
        sig = an.loc[src, "p-value"] <= alpha
        name = {"Linear": ("linear terms", "الحدود الخطية"), "Interaction": ("interaction terms", "حدود التفاعل"),
                "Quadratic": ("quadratic terms", "الحدود التربيعية")}[src]
        out.append((f"• {name[1]}: F = {an.loc[src, 'F']:.2f}، p {p(an.loc[src, 'p-value'])} — "
                    + ("معنوية." if sig else "غير معنوية.")) if lang == "ar" else
                   (f"• {name[0]}: F = {an.loc[src, 'F']:.2f}, p {p(an.loc[src, 'p-value'])} — "
                    + ("significant." if sig else "not significant.")))
    if s.lof:
        ok = s.lof["p-value"] > alpha
        out.append((f"• اختبار عدم المطابقة: F = {s.lof['F']:.2f}، p {p(s.lof['p-value'])} — "
                    + ("النموذج مطابق للبيانات." if ok else "هناك عدم مطابقة: أضف حدوداً أعلى أو قلّص منطقة التجربة."))
                   if lang == "ar" else
                   (f"• Lack of fit: F = {s.lof['F']:.2f}, p {p(s.lof['p-value'])} — "
                    + ("the model fits." if ok else "there is lack of fit: add higher-order terms or shrink the region.")))
    out.append((f"• R² = {s.r2:.4f}، المعدَّل = {s.r2adj:.4f}، التنبؤي = {s.r2pred:.4f}؛ والجذر التربيعي لمتوسط مربعات الخطأ = {s.rmse:.4g}.")
                if lang == "ar" else
               (f"• R² = {s.r2:.4f}, adjusted = {s.r2adj:.4f}, predicted = {s.r2pred:.4f}; RMSE = {s.rmse:.4g}."))
    if s.r2pred < 0.5 < s.r2:
        out.append("• التنبؤي منخفض مقارنةً بـ R²: النموذج يصف البيانات الحالية أكثر مما يتنبأ بمشاهدات جديدة."
                   if lang == "ar" else "• The predicted R² is much lower than R²: the model describes these runs better than it predicts new ones.")
    if cn:
        nat = cn["nature_ar"] if lang == "ar" else cn["nature"]
        coords = "، ".join(f"{k} = {v:.3g}" for k, v in cn["stationary_natural"].items()) if cn["stationary_natural"] else "—"
        if cn["nature"] == "saddle point":
            out.append(("• السطح نقطة سرج: لا توجد قمة واحدة، فاستخدم المسار القانوني (تحليل الحرف) لبلوغ أفضل منطقة داخل حدود التجربة.")
                        if lang == "ar" else
                       "• The surface is a saddle: there is no single peak, so follow the canonical path (ridge analysis) to the best region inside the design limits.")
        elif not cn["in_region"]:
            out.append((f"• النقطة الثابتة ({nat}) تقع خارج منطقة التجربة ({coords}): لا تُعمَّم خارج المدى المدروس؛ "
                        "أجرِ تجربة تأكيدية أو انقل منطقة التجربة في هذا الاتجاه.") if lang == "ar" else
                       (f"• The stationary point (a {nat}) lies outside the experimental region ({coords}): do not extrapolate; "
                        "run a confirmation experiment or move the design region that way."))
        else:
            out.append((f"• النقطة الثابتة {nat} عند {coords}، والاستجابة المتوقعة عندها {cn['predicted']:.4g}.") if lang == "ar" else
                       (f"• The stationary point is a {nat} at {coords}, with a predicted response of {cn['predicted']:.4g}."))
    return "\n".join(out)


def interpret_stability(er, alpha=0.05, lang="en") -> str:
    t = er.table
    out = []
    wide = t[t["Stability"] == "stable, above average (widely adapted)"]["Genotype"].tolist()
    resp = t[t["b"] > 1][t["p (b=1)"] <= alpha]["Genotype"].tolist() if len(t) else []
    poor = t[t["b"] < 1][t["p (b=1)"] <= alpha]["Genotype"].tolist() if len(t) else []
    unpr = t[t["p (S²d=0)"] <= alpha]["Genotype"].tolist() if t["p (S²d=0)"].notna().any() else []
    if lang == "ar":
        out.append("• التركيب المثالي عند إبرهارت وراسل: متوسط مرتفع، وb = 1، وS²d = 0.")
        out.append(f"• واسعة التأقلم (مرتفعة وثابتة): {'، '.join(map(str, wide)) or 'لا يوجد'}.")
        out.append(f"• مستجيبة للبيئات الجيدة (b > 1 معنوياً): {'، '.join(map(str, resp)) or 'لا يوجد'} — أوصِ بها في المواقع عالية الإنتاجية.")
        out.append(f"• ملائمة للبيئات الفقيرة (b < 1 معنوياً): {'، '.join(map(str, poor)) or 'لا يوجد'} — أوصِ بها في المواقع الهامشية.")
        if unpr:
            out.append(f"• غير متوقعة (انحرافات معنوية عن الانحدار): {'، '.join(map(str, unpr))} — أداؤها لا يُتنبأ به من جودة البيئة.")
    else:
        out.append("• The ideal genotype of Eberhart & Russell has a high mean, b = 1 and S²d = 0.")
        out.append(f"• Widely adapted (above average and stable): {', '.join(map(str, wide)) or 'none'}.")
        out.append(f"• Responsive to favourable environments (b > 1): {', '.join(map(str, resp)) or 'none'} — recommend for high-yielding sites.")
        out.append(f"• Suited to poor environments (b < 1): {', '.join(map(str, poor)) or 'none'} — recommend for marginal sites.")
        if unpr:
            out.append(f"• Unpredictable (significant deviations from regression): {', '.join(map(str, unpr))} — their performance is not predicted by the quality of the environment.")
    return "\n".join(out)


# --------------------------------------------------------------------------------------------- code
def code(kind: str, **kw) -> dict:
    f = kw.get("factors", ["x1", "x2"])
    y = kw.get("y", "y")
    fn = kw.get("file", "your_data.csv")
    if kind == "rsm":
        order = kw.get("order", 2)
        fo = f"FO({', '.join(f)})" if order == 1 else f"SO({', '.join(f)})"
        r = ["library(rsm)", f"d <- read.csv('{fn}')",
             "# code the factors to -1/+1 (give the low and high levels of each)",
             "cd <- coded.data(d, " + ", ".join(f"x{i + 1} ~ ({c} - CENTRE{i + 1})/HALFRANGE{i + 1}" for i, c in enumerate(f)) + ")",
             f"m <- rsm({y} ~ {fo.replace(f[0], 'x1') if False else ('FO(' if order == 1 else 'SO(') + ', '.join(f'x{i + 1}' for i in range(len(f))) + ')'}, data = cd)",
             "summary(m)        # coefficients, lack of fit, R²",
             "canonical(m)      # stationary point and eigenvalues" if order == 2 else "steepest(m)       # path of steepest ascent",
             "canonical.path(m, dist = seq(0, 3, 0.5))" if order == 2 else "",
             "contour(m, ~ x1 + x2, image = TRUE)"]
        py = ["import pandas as pd, numpy as np, statsmodels.formula.api as smf",
              f"d = pd.read_csv('{fn}')",
              "# code each factor: x = (natural - centre) / half-range",
              *[f"d['x{i + 1}'] = (d['{c}'] - d['{c}'].mean()) / ((d['{c}'].max() - d['{c}'].min()) / 2)" for i, c in enumerate(f)],
              "terms = " + repr(" + ".join([f"x{i + 1}" for i in range(len(f))] +
                                           ([f"I(x{i + 1}**2)" for i in range(len(f))] +
                                            [f"x{i + 1}:x{j + 1}" for i in range(len(f)) for j in range(i + 1, len(f))] if order == 2 else []))),
              f"m = smf.ols(f\"{y} ~ {{terms}}\", data=d).fit(); print(m.summary())",
              "# stationary point: xs = -0.5 B^-1 b, with B the matrix of second-order coefficients"]
        stt = [f'import delimited "{fn}", clear', "* code the factors, then:",
               f"regress {y} " + " ".join([f"x{i + 1}" for i in range(len(f))] +
                                          ([f"c.x{i + 1}#c.x{i + 1}" for i in range(len(f))] +
                                           [f"c.x{i + 1}#c.x{j + 1}" for i in range(len(f)) for j in range(i + 1, len(f))] if order == 2 else [])),
               "margins, at(x1=(-1(0.5)1) x2=(-1(0.5)1))", "marginsplot, recast(contour)"]
    elif kind == "screening":
        r = ["library(FrF2)", f"d <- read.csv('{fn}')", f"m <- lm({y} ~ (.)^2, data = d)",
             "DanielPlot(m, half = TRUE)   # half-normal plot of the effects", "MEPlot(m); IAPlot(m)",
             "aliases(m)                   # alias structure"]
        py = ["import pandas as pd, numpy as np, statsmodels.formula.api as smf", f"d = pd.read_csv('{fn}')",
              f"m = smf.ols('{y} ~ (' + ' + '.join({f!r}) + ')**2', data=d).fit()",
              "eff = 2 * m.params.drop('Intercept')",
              "pse = 1.5 * np.median(np.abs(eff[np.abs(eff) < 2.5 * 1.5 * np.median(np.abs(eff))]))  # Lenth",
              "print((eff / pse).sort_values(key=np.abs, ascending=False))"]
        stt = [f'import delimited "{fn}", clear', f"regress {y} " + " ".join(f), "* Lenth's PSE must be computed by hand in Stata"]
    elif kind == "taguchi":
        r = ["library(qualityTools)", f"d <- read.csv('{fn}')",
             "# response table: mean and S/N ratio per level", f"aggregate({y} ~ ., data = d, FUN = mean)",
             "sn <- function(v, kind='larger') if (kind=='larger') -10*log10(mean(1/v^2)) else -10*log10(mean(v^2))"]
        py = ["import pandas as pd, numpy as np", f"d = pd.read_csv('{fn}')",
              "sn = lambda v, k='larger': -10*np.log10(np.mean(1/np.asarray(v)**2)) if k=='larger' else -10*np.log10(np.mean(np.asarray(v)**2))",
              f"for f in {f!r}: print(d.groupby(f)['{y}'].mean())"]
        stt = [f'import delimited "{fn}", clear', f"tabstat {y}, by(factor1) stat(mean)", f"anova {y} " + " ".join(f)]
    elif kind == "stability":
        g, e, rep = kw.get("gen", "genotype"), kw.get("env", "environment"), kw.get("rep", "block")
        r = ["library(agricolae)", f"d <- read.csv('{fn}')",
             f"means <- tapply(d${y}, list(d${g}, d${e}), mean)",
             f"m <- aov({y} ~ {e} + {e}:{rep} + {g} + {e}:{g}, data = d); summary(m)",
             "MSE <- deviance(m)/df.residual(m)",
             f"stability.par(means, rep = {kw.get('reps', 3)}, MSerror = MSE)   # Shukla and Kang's YSi",
             f"model <- with(d, AMMI({e}, {g}, {rep}, {y}))", "model$ANOVA; model$analysis; index.AMMI(model)",
             "plot(model, type = 1)   # AMMI1 biplot", "# GGE: library(metan); gge(d, ENV, GEN, YIELD) |> plot()"]
        py = ["import pandas as pd", "from analytics import gxe", f"d = pd.read_csv('{fn}')",
              f"means = gxe.gxe_table(d, '{g}', '{e}', '{y}')",
              f"mse, dfe = gxe.pooled_error(d, '{g}', '{e}', '{y}', '{rep}')",
              f"er = gxe.eberhart_russell(means, reps={kw.get('reps', 3)}, mse=mse); print(er.table)",
              "a = gxe.ammi(means, reps=3, mse=mse, dfe=dfe); print(a.pcs); print(a.index)",
              "g = gxe.gge(means); print(g['winners'])"]
        stt = [f'import delimited "{fn}", clear', f"anova {y} {e} {rep}|{e} {g} {e}#{g}",
               "* Eberhart-Russell: regress each genotype on the environment index", "egen ei = mean(" + y + "), by(" + e + ")",
               "summarize " + y + ", meanonly", "gen index = ei - r(mean)",
               f"statsby b=_b[index], by({g}) saving(slopes, replace): regress {y} index"]
    elif kind in ("ibd", "augmented"):
        blk, trt = kw.get("block", "block"), kw.get("trt", "treatment")
        if kind == "ibd":
            r = ["library(agricolae)", f"d <- read.csv('{fn}')",
                 f"with(d, BIB.test({blk}, {trt}, {y}, test = 'tukey', console = TRUE))   # balanced designs",
                 f"with(d, PBIB.test({blk}, {trt}, replication, {y}, k = BLOCK_SIZE, method = 'REML'))  # lattice / alpha",
                 f"anova(aov({y} ~ factor({blk}) + factor({trt}), data = d))   # treatments adjusted for blocks"]
            py = ["import pandas as pd", "from analytics import ibd", f"d = pd.read_csv('{fn}')",
                  f"m = ibd.analyse(d, '{blk}', '{trt}', '{y}')", "print(m.anova_trt); print(m.means); print(m.sed)"]
            stt = [f'import delimited "{fn}", clear', f"anova {y} {blk} {trt}",
                   f"margins {trt}" + "   /* adjusted (least-squares) means */", f"pwcompare {trt}, mcompare(tukey) effects"]
        else:
            r = ["library(agricolae)", f"d <- read.csv('{fn}')",
                 f"out <- with(d, DAU.test({blk}, {trt}, {y}, method = 'lsd', console = TRUE))", "out$means"]
            py = ["import pandas as pd", "from analytics import ibd", f"d = pd.read_csv('{fn}')",
                  f"a = ibd.analyse_augmented(d, '{blk}', '{trt}', '{y}', checks=CHECKS)",
                  "print(a['anova']); print(a['means']); print(a['sed'])"]
            stt = [f'import delimited "{fn}", clear', f"anova {y} {blk} {trt}", f"margins {trt}"]
    else:
        raise ValueError(kind)
    return {"R": "\n".join(x for x in r if x), "Python": "\n".join(py), "Stata": "\n".join(stt)}
