# ==========================================
# Aetheris Research
# Global Research Platform for Economists & Decision-Makers
# ==========================================

import streamlit as st

from config.settings import SYSTEM_VERSION, LANGUAGE_KEY, DEFAULT_LANGUAGE
from core.memory import init_memory, has_data, memory_status_text, clear_memory, set_memory
from core.utils import get_current_language, set_language, t, tr, inject_custom_css

# ------------------------------------------
# Page Config
# ------------------------------------------
st.set_page_config(
    page_title="Aetheris Research",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------
# Initialize (language first, so the whole page renders in one language)
# ------------------------------------------
if LANGUAGE_KEY not in st.session_state:
    st.session_state[LANGUAGE_KEY] = DEFAULT_LANGUAGE
init_memory()
from core import report_store as _rs  # noqa: E402  (v1.12 result capture for the Report Studio)
_rs.install_hooks()
_rs.new_run()
try:  # v1.12.3: unlock the platform AI key on a remembered device
    from analytics.ai_settings_ui import restore_device_code as _restore_ai, after_unlock as _after_ai
    _restore_ai()
    _after_ai()
except Exception:  # noqa: BLE001
    pass

LANG_OPTIONS = {"en": "English", "ar": "العربية"}


def _on_lang_change():
    set_language(st.session_state["lang_select"])


WINGS = ["home", "data_hub", "descriptive", "inferential", "experiments", "psychometrics", "econometrics", "forecasting", "applied", "impact", "appraisal", "indices", "iotable", "agmarkets", "trade",
         "operations", "reports", "assistant", "dashboard", "academy", "community"]
WING_ICONS = {"home": "🏠", "data_hub": "📥", "descriptive": "📋", "inferential": "🧪", "experiments": "🔬",
              "psychometrics": "🧠",
              "econometrics": "📐", "forecasting": "🔮", "applied": "🌾", "impact": "🧭", "appraisal": "💰", "indices": "📊",
    "iotable": "🔗",
    "agmarkets": "🌾", "trade": "🚢", "assistant": "🤖", "dashboard": "🏛️", "operations": "⚙️", "reports": "📄", "academy": "🎓", "community": "💬"}

# ------------------------------------------
# Sidebar - Language + Navigation
# ------------------------------------------
with st.sidebar:
    st.selectbox(
        "Language / اللغة",
        options=list(LANG_OPTIONS.keys()),
        format_func=lambda c: LANG_OPTIONS[c],
        index=list(LANG_OPTIONS.keys()).index(get_current_language()),
        key="lang_select",
        on_change=_on_lang_change,
    )
    inject_custom_css()

    st.markdown(f"### {t('sidebar_header')}")
    # Navigation keys are language-independent, so switching language keeps the current page
    page = st.radio(t("menu_title"), WINGS, key="nav",
                    format_func=lambda w: f"{WING_ICONS[w]}  {t(w)}",
                    label_visibility="collapsed")

    st.markdown("---")
    st.caption(f"**{t('smart_memory')}**")
    st.caption(memory_status_text(get_current_language()))
    if has_data():
        if st.button(t("clear_memory"), width="stretch"):
            clear_memory()
            st.rerun()

    st.markdown("---")
    st.caption(t("designed_by"))
    st.caption(f"v{SYSTEM_VERSION}")

# ------------------------------------------
# Main Header
# ------------------------------------------
st.markdown(f"<h1 class='main-title'>◈ {t('sys_title')}</h1>", unsafe_allow_html=True)
st.markdown(f"<p class='main-subtitle'>{t('sys_subtitle')}</p>", unsafe_allow_html=True)
st.markdown("---")


def _need_data() -> bool:
    if not has_data():
        st.warning(t("no_data"))
        return True
    return False


def _coming_soon(en: str, ar: str):
    st.info(tr(en, ar))
    st.caption(tr("See ROADMAP.md in the repository for the full development plan.",
                  "راجع ملف ROADMAP.md في المستودع للاطلاع على خطة التطوير الكاملة."))


# ------------------------------------------
# Wings Routing
# ------------------------------------------
if page == "home":
    st.info(f"👈 {t('welcome_msg')}")
    cards = [
        ("📥", tr("Data Hub", "مركز البيانات"),
         tr("Upload your files or pull World Bank & FRED data, then merge them in the Data Basket.",
            "ارفع ملفاتك أو اجلب بيانات البنك الدولي وFRED، ثم ادمجها في سلة البيانات.")),
        ("📋", tr("Descriptive Statistics", "الإحصاء الوصفي"),
         tr("Full summary tables, normality tests, correlation matrices, growth rates — with automatic interpretation.",
            "جداول وصفية كاملة، واختبارات الطبيعية، ومصفوفات الارتباط، ومعدلات النمو، مع قراءة تحليلية تلقائية.")),
        ("🧪", tr("Inferential Statistics", "الإحصاء الاستدلالي"),
         tr("Test Advisor that picks the right test from your data and checks its assumptions; 30+ parametric and "
            "non-parametric tests with post-hoc comparisons, effect sizes and confidence intervals; power and "
            "sample size before the study and achieved power after it; MANOVA and MANCOVA with all four "
            "multivariate criteria, Box's M and the discriminant functions; and structural equation modelling — "
            "path analysis, measurement models, full SEM with the fit indices a journal expects, modification "
            "indices, bootstrapped indirect effects and PLS-SEM.",
            "مستشار الاختبارات يختار الاختبار الصحيح من بياناتك ويفحص افتراضاته؛ وأكثر من 30 اختباراً معلمياً "
            "ولامعلمياً مع المقارنات البعدية وأحجام الأثر وفترات الثقة؛ والقوة وحجم العينة قبل الدراسة والقوة "
            "المتحققة بعدها؛ وتحليل التباين والتغاير المتعدد بالمحكّات الأربعة واختبار بوكس ودوال التمييز؛ "
            "ونمذجة المعادلات البنائية — تحليل المسار، ونماذج القياس، والنموذج البنائي الكامل بمؤشرات المطابقة "
            "التي تطلبها الدوريات، ومؤشرات التعديل، والأثر غير المباشر بإعادة المعاينة، وPLS-SEM.")),
        ("🔬", tr("Design & Analysis of Experiments", "تصميم وتحليل التجارب"),
         tr("Design advisor, randomized field plans and replicate numbers; CRD, RCBD, Latin square, factorial, split / split-split / strip "
            "plots, nested and multi-location trials with the correct error terms, LSD / Tukey / Duncan / SNK / Scheffé / Dunnett letters, "
            "thesis two-way tables, contrasts and trends, assumption checks.",
            "مستشار التصميم، ومخططات الحقل العشوائية وعدد المكررات؛ والعشوائي الكامل والقطاعات والمربع اللاتيني والعاملية والقطع المنشقة "
            "والمنشقة مرتين والشرائح والمتداخلة والتجارب متعددة المواقع بالأخطاء الصحيحة، وحروف LSD وتوكي ودنكن وSNK وشيفيه ودانيت، "
            "والجداول الثنائية للرسائل، والمقارنات المتعامدة والاتجاهات، والتحقق من الافتراضات.")),
        ("🧠", tr("Social & Psychological Statistics", "الإحصاء الاجتماعي والنفسي"),
         tr("Build a questionnaire or a test and validate it: reliability (Cronbach's alpha with alpha-if-deleted, "
            "McDonald's omega, split half, Guttman's lambdas, KR-20 / 21, test-retest, ICC and the standard error "
            "of measurement); judge agreement (Cohen's and Fleiss' kappa, Krippendorff's alpha, Kendall's W); "
            "content validity (Lawshe's CVR with exact critical values, the CVI family, Aiken's V); construct and "
            "criterion validity (AVE, CR, Fornell-Larcker, HTMT, correction for attenuation); item analysis with "
            "distractors and item response theory (Rasch, 2PL, 3PL with information functions); norm tables; "
            "factor analysis (components, exploratory with KMO, Bartlett and parallel analysis, and confirmatory); "
            "cluster analysis (k-means, k-medoids, seven linkages, silhouettes); and the PROCESS family — "
            "mediation, moderation with Johnson-Neyman, and moderated mediation.",
            "ابنِ استبانتك أو اختبارك وتحقَّق منهما: الثبات (ألفا كرونباخ مع «ألفا إذا حُذفت الفقرة»، وأوميجا "
            "ماكدونالد، والتجزئة النصفية، ولامبدا جتمان، وKR-20 و21، وإعادة الاختبار، ومعامل الارتباط داخل الفئة، "
            "والخطأ المعياري للقياس)؛ واتفاق المحكّمين (كابا كوهين وفليس، وألفا كريبندورف، ومعامل كندال)؛ وصدق "
            "المحتوى (نسبة لوشي بقيمها الحرجة الدقيقة، ومؤشرات CVI، ومعامل أيكن V)؛ وصدق البناء والمحك (AVE وCR "
            "وفورنل-لاركر وHTMT وتصحيح التخفيف)؛ وتحليل الفقرات والبدائل ونظرية الاستجابة للفقرة (راش و2PL و3PL "
            "مع دالّات المعلومات)؛ وجداول المعايير؛ والتحليل العاملي (المكونات، والاستكشافي بكايزر وبارتلت "
            "والتحليل الموازي، والتوكيدي)؛ والتحليل العنقودي (المتوسطات k والأوساط والطرق الهرمية السبع "
            "والسيلويت)؛ وعائلة PROCESS — الوساطة، والتعديل بطريقة جونسون-نيومان، والوساطة المعدَّلة.")),
        ("📐", tr("Econometrics Lab", "مختبر الاقتصاد القياسي"),
         tr("Regression with 5 functional forms, OLS/WLS/FGLS/GLS/robust/RLS/NLS, robust SEs, 25+ diagnostics, "
            "IV / 2SLS / GMM / 3SLS / SUR, logit-probit-multinomial-ordered, Tobit / Heckman / hurdles, count and survival "
            "models, unit roots and Box-Jenkins ARIMA / SARIMA / ARFIMA forecasting, elasticities, journal tables, policy what-if "
            "VAR / VECM, ARDL / NARDL, GARCH / DCC, panel data (FE / RE, panel unit roots and cointegration, GMM, PMG, CCE) and Python/R/Stata code.",
            "الانحدار بخمس صور دالية، وOLS وWLS وFGLS وGLS والمتين والمقيد وغير الخطي، والأخطاء المتينة، وأكثر من 25 "
            "اختباراً تشخيصياً، والمتغيرات الأداتية والأنظمة، ونماذج الاستجابة النوعية والمراقَبة والاختيار، والعدّ والبقاء، "
            "وجذور الوحدة ومنهجية بوكس-جنكنز للتنبؤ (ARIMA وSARIMA وARFIMA)، والمرونات، وجداول المجلات، ومحاكاة «ماذا لو»، "
            "ونماذج VAR وVECM وARDL وNARDL وGARCH وDCC، والبيانات الطولية (الآثار الثابتة والعشوائية وجذور الوحدة والتكامل وGMM وPMG وCCE)، وكود Python وR وStata.")),
        ("🔮", tr("Forecasting Studio", "استوديو التنبؤ"),
         tr("Automatic model horse-race with rolling-origin backtests and Diebold-Mariano tests; ETS, theta, ARIMA / SARIMAX, state "
            "space, BSTS and growth curves; nowcasting (bridge, MIDAS, dynamic factors), Bayesian VAR and local projections; HAR-RV, "
            "GARCH and VaR backtests; machine learning and Prophet-style models; combinations, fan charts and scenarios.",
            "مسابقة تلقائية بين النماذج مع اختبار تاريخي بالأصل المتدحرج واختبارات ديبولد-ماريانو؛ وETS وثيتا وARIMA/SARIMAX والفضاء "
            "الحالتي وBSTS ومنحنيات النمو؛ والتنبؤ الآني (الجسر وMIDAS والعوامل الديناميكية)، وVAR البايزي والإسقاطات المحلية؛ وHAR-RV "
            "وGARCH واختبار VaR؛ والتعلم الآلي ونماذج نمط Prophet؛ والتجميع ورسوم المروحة والسيناريوهات.")),
        ("🌾", tr("Applied Economics Lab", "مختبر الاقتصاد التطبيقي"),
         tr("Production functions (Cobb-Douglas, translog, CES, transcendental…) with elasticities, substitution, stages and isoquants; "
            "yield response and economic optimum; cost curves, scale and scope; translog cost / profit systems; stochastic frontiers, "
            "meta-frontier, DEA and Malmquist; Olley-Pakes / Levinsohn-Petrin / ACF productivity; Nerlove supply response and cobweb; "
            "demand, Engel curves, LES / AIDS / QUAIDS / Rotterdam with welfare analysis; consumption functions.",
            "دوال الإنتاج (كوب-دوجلاس، والترانسلوج، وCES، والترانسندنتالية…) مع المرونات والإحلال ومراحل الإنتاج والناتج المتساوي؛ واستجابة "
            "المحصول والمعدل الاقتصادي الأمثل؛ ومنحنيات التكاليف والسعة والنطاق؛ وأنظمة التكاليف والربح ترانسلوج؛ والحدود العشوائية والحد "
            "الفوقي وDEA ومالمكويست؛ والإنتاجية بطرق أولي-باكس وليفينسون-بترين وACF؛ واستجابة العرض لنيرلوف وبيت العنكبوت؛ والطلب "
            "ومنحنيات إنجل وأنظمة LES وAIDS وQUAIDS وروتردام مع تحليل الرفاه؛ ودوال الاستهلاك.")),
        ("🧭", tr("Impact, Spatial & Climate Lab", "مختبر الأثر والمكان والمناخ"),
         tr("Quantile regression (process plots, slope tests, MMQR, cross-quantilogram); spatial econometrics (weights, Moran / LISA "
            "maps, LM tests, SAR / SEM / SDM / SAC with spillover impacts, GWR, spatial panels); policy evaluation (RCTs, IV / LATE, "
            "staggered DiD with Callaway-Sant'Anna and Sun-Abraham, synthetic control and SDiD, regression discontinuity, matching, "
            "IPW and AIPW); climate economics (degree days, temperature-yield panels, Ricardian, BHM damages and SCC, STIRPAT, EKC, "
            "decoupling and LMDI).",
            "الانحدار الكمّي (منحنيات المعاملات واختبارات الميول وMMQR ومخطط الكميات المتقاطع)؛ والاقتصاد القياسي المكاني (الأوزان وخرائط "
            "موران وLISA واختبارات LM ونماذج SAR وSEM وSDM وSAC مع الآثار الانتشارية والانحدار الموزون جغرافياً والبانل المكاني)؛ وتقييم "
            "السياسات (التجارب العشوائية والمتغيرات الأداتية وفرق الفروق المتدرج لكالاواي-سانت آنا وسن-أبراهام والضابط التركيبي وSDiD "
            "وانقطاع الانحدار والمطابقة والترجيح)؛ واقتصاد المناخ (درجات الأيام ونماذج الحرارة والإنتاجية والمنهج الريكاردي ودالة الضرر "
            "وتكلفة الكربون وSTIRPAT ومنحنى كوزنتس البيئي وفك الارتباط وتفكيك LMDI).")),
        ("💰", tr("Project Appraisal & Finance", "تقييم المشروعات والتحليل المالي"),
         tr("Whether a project is worth doing, with the convention attached to every measure: "
            "net present value under end-of-period or mid-period discounting; **every** real "
            "internal rate of return rather than the first one a search finds, because the rate "
            "is a polynomial root and a project with a later outlay can have several — in which "
            "case the output says the measure does not apply; the modified rate of return, "
            "unique because it states its reinvestment assumption; the benefit-cost ratio under "
            "both the gross and the net convention, which differ and can rank projects in "
            "opposite orders while net present value does not move; payback and discounted "
            "payback, with the tail they both discard named; projects ranked three ways so the "
            "conflict between value and rate of return is visible rather than a footnote, and "
            "value per unit of outlay when capital is rationed; sensitivity ranked by "
            "elasticity, switching values verified by substitution, and Monte Carlo risk whose "
            "headline is the probability of loss and whose variance is checked against its "
            "analytic expression; economic analysis with every conversion factor on the page, a "
            "shadow wage that accounts for peak-season labour, and a shadow exchange rate with "
            "its standard conversion factor; and loan amortisation — level, equal-principal and "
            "interest-only, with grace, capitalisation and balloons, every schedule checked "
            "against four identities including the present-value one that catches a schedule "
            "which closes at zero and is still mispriced.",
            "هل المشروع يستحقّ التنفيذ، مع إعلان اصطلاح كل مقياس: صافي القيمة الحالية بخصم "
            "نهاية الفترة أو منتصفها؛ و**كل** معدّل عائدٍ داخليٍّ حقيقي لا أوّل ما يجده البحث، "
            "لأن المعدّل جذرُ كثيرة حدودٍ ومشروعٌ فيه إنفاقٌ لاحق قد يكون له عدّة جذور — "
            "وعندها يقول المُخرَج إن المقياس لا ينطبق؛ ومعدّل العائد المُعدَّل، وحيدٌ لأنه "
            "يُعلن افتراض إعادة استثماره؛ ونسبة المنافع إلى التكاليف بالاصطلاحين الإجمالي "
            "والصافي، وهما يفترقان وقد يُرتّبان المشروعات ترتيبين متعاكسين بينما صافي القيمة "
            "الحالية لا يتحرّك؛ وفترة الاسترداد والاسترداد المخصوم، مع تسمية الذيل الذي "
            "تتجاهله كلتاهما؛ وترتيب المشروعات بثلاثة مقاييس ليكون التعارض بين القيمة والعائد "
            "ظاهراً لا هامشاً، والقيمة لكل وحدة إنفاقٍ عند تقنين رأس المال؛ والحساسية مُرتَّبةً "
            "بالمرونة، وقِيَم التحوّل مُتحقَّقةً بالتعويض، والمخاطر بمونت كارلو وعنوانها احتمال "
            "الخسارة وتباينها مفحوصٌ أمام تعبيره التحليلي؛ والتحليل الاقتصادي بكل مُعامِلات "
            "التحويل على الصفحة، وأجر ظلٍّ يُحاسب عمل الذروة، وسعر صرفٍ ظلّيٍّ مع مُعامِل "
            "تحويله القياسي؛ واستهلاك القروض — قسطٌ متساوٍ وأصلٌ متساوٍ وفائدةٌ فقط، مع السماح "
            "والرسملة والدفعات الأخيرة، وكل جدولٍ مفحوصٌ أمام أربع متطابقاتٍ منها متطابقة "
            "القيمة الحالية التي تكشف جدولاً يُقفل على صفرٍ وهو مع ذلك مُسعَّرٌ خطأً.")),
        ("🌾", tr("Agricultural Markets & Farm Economics", "الأسواق الزراعية واقتصاد المزرعة"),
         tr("A farm-gate price and a retail price for the same commodity ought to move "
            "together. Whether they do, how fast, and whether they move together differently "
            "going up than coming down are among the most-asked questions in agricultural "
            "economics and among the easiest to answer wrongly, because the standard tools "
            "carry assumptions the standard write-ups omit. **Asymmetry is two claims, not "
            "one**: the short-run claim asks whether a rise passes through as fast as a fall "
            "within the period, the long-run claim whether a gap above the long-run relation "
            "closes as fast as one below it — they can point in opposite directions in the same "
            "series, and a paper reporting 'asymmetric price transmission' without saying which "
            "is reporting an ambiguity. Both are tested separately in the error-correction form, "
            "and **Houck's and Wolffram's models are implemented with the cointegration test "
            "attached**, because both lack an error-correction term and on cointegrated prices "
            "the asymmetry they report is the omitted adjustment rather than asymmetric "
            "transmission. Threshold cointegration with the threshold **estimated by Chan's grid "
            "search rather than set to zero**, the search profile returned so a threshold the "
            "data cannot locate is visible, the Φ test bootstrapped for the sample in hand, and "
            "the symmetry test bootstrapped too — because the F table over-rejects about "
            "threefold here and the over-rejection does not shrink with the sample. Market "
            "integration by half-lives, which is what distinguishes integration from a shared "
            "trend, with **the law of one price tested separately from cointegration** and "
            "Ravallion's warning that a radial structure is a restriction. Parity bounds for how "
            "**often** trade actually happens, since two markets can be cointegrated and spend "
            "most of their time unlinked. Marketing margins with the farmer's share and the "
            "three margin models compared, because which one holds decides who bears a shock. "
            "Seasonal indices by ratio to a centred moving average with **both** the stable and "
            "the moving seasonality tests. Terms of trade and parity prices. And on the farm "
            "side: **instability indices that remove the trend first** — a series growing "
            "steadily at 6% a year has a large coefficient of variation and is perfectly stable, "
            "and Coppock's index is exactly zero on constant growth — with enterprise budgets "
            "that keep variable and fixed costs apart and report two break-evens, because one "
            "decides whether to plant this season and the other whether the farm is viable.",
            "سعرُ المزرعة وسعرُ التجزئة للسلعة نفسها ينبغي أن يتحرّكا معاً. وهل يتحرّكان، "
            "وبأيّ سرعة، وهل يتحرّكان معاً صعوداً كما ينزلان هبوطاً — من أكثر أسئلة الاقتصاد "
            "الزراعي طرحاً وأسهلها خطأً، لأن الأدوات القياسية تحمل افتراضاتٍ تُغفلها الكتابات "
            "القياسية. و**عدم التماثل دعويان لا دعوى واحدة**: قصيرة الأجل تسأل هل يمرّ "
            "الارتفاع بسرعة مرور الانخفاض داخل الفترة، وطويلة الأجل هل تُغلَق الفجوة فوق "
            "العلاقة بسرعة إغلاق الفجوة تحتها — وقد يتّجهان عكسياً في السلسلة نفسها، وبحثٌ "
            "يُبلِّغ عن «انتقال أسعارٍ غير متماثل» دون بيان أيّهما يُبلِّغ عن إبهام. "
            "والاثنتان مُختبَرتان منفصلتين في صيغة تصحيح الخطأ، و**نموذجا هوك وولفرام "
            "مُنفَّذان مع إلحاق اختبار التكامل المشترك**، لأن كليهما يخلو من حدّ تصحيح الخطأ "
            "فيكون عدم التماثل الذي يُبلِّغان عنه على أسعارٍ متكاملة هو التكيُّف المُهمَل لا "
            "انتقالاً غير متماثل. والتكامل المشترك العتبي بعتبةٍ **مُقدَّرةٍ ببحث شان الشبكي "
            "لا مفروضةٍ صفراً**، ومقطعُ البحث مُرجَعٌ ليَظهر إن كانت البيانات لا تستطيع تحديد "
            "عتبة، واختبار Φ مُمهَّدٌ للعيّنة الحاضرة، واختبار التماثل مُمهَّدٌ أيضاً — لأن "
            "جدول F يُفرط في الرفض نحو ثلاثة أمثال هنا ولا ينقص الإفراط بزيادة العيّنة. "
            "وتكاملُ الأسواق بأعمار النصف، وهي ما يُفرِّق التكاملَ من اتجاهٍ مشترك، "
            "و**قانون السعر الواحد مُختبَرٌ منفصلاً عن التكامل المشترك**، مع تنبيه رافاليون "
            "أن البنية الشعاعية قيد. وحدودُ التعادل لمعرفة **كم مرّةً** تحدث التجارة فعلاً، "
            "فسوقان قد تكونان متكاملتين وتُمضيان معظم وقتهما غير مرتبطتين. والهوامشُ "
            "التسويقية مع نصيب المنتج ومقارنة نماذج الهامش الثلاثة، فأيُّها يصحّ يُقرِّر مَن "
            "يحمل الصدمة. والأرقام القياسية الموسمية بنسبة المتوسّط المتحرّك المركزي "
            "مع اختبارَي الموسمية المستقرّة والمتحرّكة **كليهما**. ومعدّلات التبادل وأسعار "
            "التعادل. وفي جانب المزرعة: **مؤشّرات عدم استقرارٍ تُزيل الاتجاه أولاً** — "
            "فسلسلةٌ تنمو باطّرادٍ 6% سنوياً معامل اختلافها كبير وهي مستقرّةٌ تماماً، ومؤشّر "
            "كوبوك صفرٌ بالضبط على النموّ الثابت — وميزانياتٌ مزرعية تُبقي التكاليف المتغيّرة "
            "والثابتة منفصلتين وتُبلِّغ عن تعادلين، فأحدهما يُقرِّر زراعة هذا الموسم والآخر "
            "جدوى المزرعة.")),
        ("🚢", tr("International Trade & the Open Economy", "التجارة الدولية والاقتصاد المفتوح"),
         tr("The gravity model is the most-estimated equation in applied trade and for thirty "
            "years it was estimated the wrong way. **Logs are biased, not merely inefficient**: "
            "trade data are heteroskedastic and the expectation of a log is not the log of an "
            "expectation, so a log-linear regression estimates a different parameter from the "
            "one it reports — and this wing demonstrates the bias rather than citing it, on "
            "data whose generating process makes the log model's slope predictable in advance "
            "to three decimals. **Logs also delete the zeros**, and a pair that trades nothing "
            "is the strongest evidence in the sample about trade costs. So gravity is estimated "
            "by **Poisson pseudo-maximum likelihood with high-dimensional fixed effects** "
            "absorbed by weighted alternating projections, with the exporter-time and "
            "importer-time effects the structural derivation requires — omitting them is the "
            "**gold medal mistake** — standard errors clustered on the pair, and Poisson's "
            "**adding-up property verified to machine precision**: fitted flows must sum to "
            "actual flows within every level of every fixed effect, which is an identity rather "
            "than a diagnostic and either holds or says the estimation has not converged. Then "
            "revealed advantage with **Balassa averaged on the RSCA scale and not the raw "
            "ratio**, because a ratio running from zero to infinity with neutrality at one "
            "makes distances incomparable on the two sides; **Lafay on net trade** so heavy "
            "two-way trade is not credited as an advantage; Vollrath; and the caveat beside the "
            "number rather than in a footnote — this is revealed specialisation, and no "
            "observed flow can reveal the autarky prices comparative advantage is about. "
            "Intra-industry trade with the aggregate as the **trade-weighted** mean and "
            "Brülhart's marginal index, which asks the question adjustment costs actually "
            "follow. Concentration reported as a **number equivalent** — '5.6 equally sized "
            "sectors' rather than '0.18' — with the normalised Gini-Hirschman so two "
            "classifications can be compared, and a constant-market-share decomposition whose "
            "**third term is named as the residual it is**: an exchange-rate movement, a "
            "quality change and a measurement error all land in it, and Richardson showed the "
            "decomposition is not even unique. Trade elasticities with **Marshall-Lerner "
            "corrected for the balance the country actually starts from** — the textbook sum "
            "assumes balanced trade and the correction always runs against the deficit country, "
            "the one most likely to be devaluing — and a J-curve derived from short- against "
            "long-run elasticities, so whether it dips and whether it recovers are two separate "
            "conditions and the case that dips and never recovers is shown rather than ruled "
            "out. Exchange-rate pass-through in error-correction form, where incomplete "
            "pass-through is **evidence of pricing to market, not error**. And the open-economy "
            "core: **Dornbusch overshooting with the saddle path solved from its quadratic** "
            "rather than quoted, the path checked against both of the model's differential "
            "equations using exact analytic derivatives, the **Mundell-Fleming reversal**, the "
            "**trilemma as an arithmetic refusal**, and the Heckscher-Ohlin-Vanek factor "
            "content with the sign test and the **missing-trade** magnitude reported "
            "separately, because they do not agree and reporting only the first reports the "
            "half that works.",
            "نموذجُ الجاذبية أكثرُ معادلات التجارة التطبيقية تقديراً، وقد قُدِّر ثلاثين سنةً "
            "بالطريقة الخطأ. فـ**اللوغاريتم منحازٌ لا غيرَ كفؤٍ فحسب**: بيانات التجارة غير "
            "متجانسة التباين، وتوقُّعُ اللوغاريتم ليس لوغاريتمَ التوقُّع، فالانحدار "
            "اللوغاريتمي يُقدِّر معلمةً غير التي يَنقلها — ويُبرهن هذا الجناح على الانحياز "
            "بدل الإحالة إليه، على بياناتٍ يجعل مولِّدُها ميلَ النموذج اللوغاريتمي "
            "متنبَّأً به سلفاً إلى ثلاثة أرقامٍ عشرية. و**اللوغاريتم يحذف الأصفار** أيضاً، "
            "وزوجٌ لا يتبادل شيئاً هو أقوى دليلٍ في العيّنة على تكاليف التجارة. فتُقدَّر "
            "الجاذبية بـ**بواسون شبه الأرجحية العظمى بآثارٍ ثابتةٍ عاليةِ البُعد** مُمتَصّةٍ "
            "بالإسقاطات المتناوبة الموزونة، بآثار المُصدِّر-الزمن والمُستورِد-الزمن التي "
            "يقتضيها الاستنباط البنائي — وإغفالُها هو **خطأ الميدالية الذهبية** — وأخطاءٍ "
            "معياريةٍ مجموعةٍ على الزوج، و**خاصّية الجمع عند بواسون متحقَّقةٌ إلى دقّة "
            "الآلة**: فالتدفّقات المُقدَّرة يجب أن تجمع إلى الفعلية داخل كل مستوىً من كل أثرٍ "
            "ثابت، وهي متطابقةٌ لا تشخيص، فإمّا أن تصحّ وإمّا أن تقول إن التقدير لم يتقارب. "
            "ثم الميزةُ الظاهرة بـ**بالاسا مُتوسَّطاً على مقياس RSCA لا على النسبة الخام**، "
            "لأن نسبةً تمتدّ من الصفر إلى اللانهاية وحيادُها عند الواحد تجعل المسافات غير "
            "قابلةٍ للمقارنة على الجانبين؛ و**لافاي على التجارة الصافية** فلا تُحسَب التجارة "
            "الثنائية الكثيفة ميزةً؛ وفولراث؛ والتحفُّظُ بجوار الرقم لا في حاشية — فهذا "
            "تخصُّصٌ ظاهر، ولا يكشف تدفُّقٌ مُشاهَدٌ أسعارَ الاكتفاء الذاتي التي عنها الميزةُ "
            "النسبية. والتجارةُ البينية بكلّيٍّ هو المتوسّط **الموزون بالتجارة** ومؤشّرُ "
            "برولهارت الحدّي الذي يسأل السؤالَ الذي تتبعه تكاليفُ التكيُّف فعلاً. والتركيزُ "
            "مَنقولاً **مكافئاً عددياً** — «5.6 قطاعاً متساوياً» لا «0.18» — مع "
            "جيني-هيرشمان المُنسَّب فيمكن مقارنة تصنيفين، وتفكيكُ حصّة السوق الثابتة "
            "**وحدُّه الثالث مُسمّىً بما هو: بقيّة** — فحركةُ سعر صرفٍ وتغيُّرُ جودةٍ وخطأُ "
            "قياسٍ كلُّها تحلّ فيه، وقد أثبت ريتشاردسون أن التفكيك ليس وحيداً أصلاً. "
            "ومرونات التجارة مع **شرط مارشال-ليرنر مُصحَّحاً للميزان الذي يبدأ منه البلد "
            "فعلاً** — فالجمع المدرسي يفترض تجارةً متوازنة والتصحيحُ يسير دائماً ضدّ بلد "
            "العجز، وهو الأرجح أن يُخفِّض — ومنحنى J مُستنبَطاً من المرونات قصيرة الأجل أمام "
            "طويلتها، فهل يهبط وهل يتعافى شرطان منفصلان، والحالةُ التي تهبط ولا تتعافى "
            "مَعروضةٌ لا مُستبعَدة. وانتقالُ أثر سعر الصرف في صيغة تصحيح الخطأ، حيث الانتقالُ "
            "غير التامّ **دليلُ تسعيرٍ للسوق لا خطأ**. ونواةُ الاقتصاد المفتوح: **تجاوزُ "
            "دورنبوش بمسارٍ سرجيٍّ محلولٍ من تربيعيّته** لا منقولاً، والمسارُ مفحوصٌ أمام "
            "معادلتَي النموذج التفاضليتين بمشتقّاتٍ تحليليةٍ دقيقة، و**انعكاسُ "
            "ماندل-فليمنغ**، و**الثلاثيةُ رفضاً حسابياً**، والمحتوى العاملي عند "
            "هيكشر-أولين-فانيك باختبار الإشارة ومقدارِ **التجارة المفقودة** مَنقولَين "
            "منفصلين، لأنهما لا يتّفقان ونقلُ الأول وحده نقلُ النصف الذي ينجح.")),
        ("🔗", tr("Input-Output & Social Accounting", "المدخلات والمخرجات والمحاسبة الاجتماعية"),
         tr("An input-output table is an accounting identity before it is a model, and one "
            "assumption laid on top of it — that a sector buys inputs in fixed proportion to "
            "what it produces — generates the whole apparatus of multipliers, linkages and "
            "footprints. The wing states the assumption rather than burying it, and checks "
            "every result against an independent second route. The **Leontief inverse is "
            "verified against its own power series**, I + A + A² + …, whose terms are the rounds "
            "of the supply chain, with the Hawkins-Simon condition measured instead of assumed. "
            "Output, income and employment multipliers, Type I and Type II, each checked against "
            "a unit of final demand injected and propagated round by round until the increment "
            "vanishes; and the wing says plainly that Type II exceeds Type I **by construction**, "
            "so the increase measures the consumption function and is not evidence about it. "
            "Backward and forward linkage by the direct and total measures, with Rasmussen's "
            "key-sector classification — and the forward measure computed from the **Ghosh** "
            "inverse, not from row sums of the Leontief inverse, which add terms each normalised "
            "by a different sector's output; both are shown and the sectors whose classification "
            "changes between them are named. Hypothetical extraction, which answers what the "
            "multipliers cannot: a sector can have a small multiplier and still be impossible to "
            "do without. **Footprints with conservation verified** — embodied emissions must "
            "equal direct emissions, or a chain has been double counted — with production-based "
            "against consumption-based accounts, so a target set on one and measured on the other "
            "is visibly meetable without any emissions falling anywhere. Multi-regional tables "
            "with the interregional feedback measured, which is the figure that says whether the "
            "larger table was worth building. Social accounting matrices with the **Pyatt-Round "
            "decomposition in both its multiplicative and additive forms**, each verified against "
            "the matrix it decomposes, separating the transfer, open-loop and closed-loop effects "
            "— the closed loop being what a SAM adds to an input-output table. Structural path "
            "analysis by **Coates' gain formula**, so the chains carrying the influence sum to the "
            "multiplier exactly: a multiplier says how large an effect is, the paths say through "
            "what. RAS for balancing and updating, with the zero pattern preserved, unreachable "
            "targets refused rather than iterated at, and the warning that an updated coefficient "
            "is an assumption and not an observation. And structural decomposition between two "
            "periods, reporting the spread between the two exact polar forms — the precision of "
            "the method, and the figure most often left out.",
            "جدول المدخلات والمخرجات متطابقةٌ محاسبية قبل أن يكون نموذجاً، وافتراضٌ واحد "
            "يُضاف فوقه — أن القطاع يشتري مستلزماته بنسبٍ ثابتة مما يُنتج — يُولّد كل جهاز "
            "المضاعفات والروابط والبصمات. والجناح يُصرّح بالافتراض ولا يُخفيه، ويفحص كل "
            "نتيجةٍ بطريقٍ ثانٍ مستقلّ. فـ**معكوس ليونتيف مُتحقَّقٌ أمام متسلسلته** "
            "I + A + A² + …، التي حدودُها دورات سلسلة التوريد، وشرط هوكنز-سايمون مقيسٌ لا "
            "مفترض. ومضاعفات الإنتاج والدخل والتوظيف، النوعان الأول والثاني، كلٌّ مفحوصٌ "
            "بحقن وحدةٍ من الطلب النهائي ونشرها دورةً بعد دورة حتى تلاشي الفارق؛ ويقول "
            "الجناح صراحةً إن النوع الثاني يفوق الأول **بالبناء**، فالارتفاع يقيس دالّة "
            "الاستهلاك ولا يكون دليلاً عليها. والروابط الخلفية والأمامية بالمقياسين المباشر "
            "والكلّي، مع تصنيف راسموسن للقطاعات الرائدة — والمقياس الأمامي محسوبٌ من معكوس "
            "**غوش** لا من مجاميع صفوف معكوس ليونتيف التي تجمع حدوداً كلٌّ مُنسَّبٌ إلى "
            "إنتاج قطاعٍ مختلف؛ والمقياسان معروضان، والقطاعات التي يتغيّر تصنيفها بينهما "
            "مُسمّاة. والاستخلاص الافتراضي يُجيب ما لا تُجيبه المضاعفات: فقطاعٌ قد يكون "
            "مضاعفه صغيراً ويستحيل الاستغناء عنه. و**البصمات بحفظٍ مُتحقَّق** — فالانبعاثات "
            "المُجسَّدة لا بدّ أن تساوي المباشرة وإلا فسلسلةٌ حُسبت مرّتين — مع الحساب "
            "الإنتاجي أمام الاستهلاكي، فيظهر أن هدفاً يُوضَع على أحدهما ويُقاس على الآخر "
            "يمكن أن يُستوفى دون أن تنخفض الانبعاثات في أيّ مكان. والجداول متعدّدة الأقاليم "
            "بقياس التغذية الراجعة بينها، وهي الرقم الذي يقول إن كان الجدول الأكبر يستحقّ "
            "البناء. ومصفوفات الحسابات الاجتماعية مع **تفكيك بيات-راوند في صورتيه الضربية "
            "والجمعية**، كلٌّ مُتحقَّقٌ أمام المصفوفة التي يُفكّكها، فاصلاً أثر التحويل "
            "والحلقة المفتوحة والحلقة المغلقة — والحلقة المغلقة هي ما يُضيفه SAM على جدول "
            "المدخلات والمخرجات. وتحليل المسار البنائي بـ**صيغة الكسب لكوتس**، فتجتمع "
            "السلاسل الحاملة للتأثير إلى المضاعف بالضبط: المضاعف يقول كم، والمسارات تقول "
            "عبر ماذا. وRAS للموازنة والتحديث بحفظ نمط الأصفار، ورفض الأهداف غير القابلة "
            "للبلوغ بدل الإلحاح عليها، والتنبيه إلى أن المعامل المحدَّث افتراضٌ لا مشاهدة. "
            "والتفكيك الهيكلي بين فترتين مع الإبلاغ عن الفارق بين الصورتين القطبيتين "
            "التامّتين — وهو دقّة المنهج والرقم الأكثر إغفالاً.")),
        ("📊", tr("Index Numbers & Deflation", "الأرقام القياسية والتحويل للأسعار الثابتة"),
         tr("An index number compresses many prices into one, and Fisher proved no formula can "
            "satisfy every property a reasonable index ought to have — so choosing one is "
            "choosing which axiom to give up, and the wing attaches the test a formula fails to "
            "the formula. Thirteen formulas: Laspeyres, Paasche, Fisher, Törnqvist, Walsh, "
            "Marshall-Edgeworth, Drobisch, Sato-Vartia, the geometric pair, and the elementary "
            "Carli, Dutot and Jevons, with the matching quantity index built by exchanging the "
            "roles of price and quantity so the product test is a statement about one function. "
            "**All eight of Fisher's tests run as pass-or-fail arithmetic** — identity, "
            "proportionality, commodity reversal, time reversal, factor reversal, circularity, "
            "commensurability and the mean value test — with the size of each failure reported: "
            "Laspeyres fails time reversal, only Fisher and Sato-Vartia pass the product test, "
            "and Dutot's index moves when a good is requoted in tonnes instead of kilograms. "
            "Bortkiewicz's identity explains the Laspeyres-Paasche spread exactly, as the "
            "share-weighted covariance of price and quantity relatives, so the usual inequality "
            "becomes a measurable condition rather than a story. Direct against chained series "
            "with **chain drift measured on a cycle** where prices return exactly to base — a "
            "chained Fisher index reports a 5.1% fall that never happened. Deflating with the "
            "exact growth identity and the error the usual shortcut makes, rebasing checked to "
            "leave every ratio untouched, splicing with the size of the break named, and an "
            "additive decomposition saying which goods made the inflation, in parts that sum to "
            "the whole exactly.",
            "الرقم القياسي يضغط أسعاراً كثيرةً في رقمٍ واحد، وقد أثبت فيشر أنه لا صيغة تُحقّق "
            "كل خاصّيةٍ ينبغي أن يُحقّقها رقمٌ معقول — فاختيار الصيغة هو اختيار البديهية التي "
            "نتخلّى عنها، والجناح يُلصِق بكل صيغةٍ الاختبار الذي تُخفقه. ثلاث عشرة صيغة: "
            "لاسبير وباشي وفيشر وتورنكفيست وولش ومارشال-إدجوورث ودروبيش وساتو-فارتيا "
            "والهندسيتان، والأوّلية كارلي ودوتو وجيفونز، ومعها الرقم القياسي للكمّية مبنياً "
            "بتبادل دورَي السعر والكمّية ليكون اختبار المُنتَج قولاً عن دالّةٍ واحدة. "
            "و**اختبارات فيشر الثمانية كلّها تُجرى كحسابٍ يمرّ أو يُخفق** — الهوية والتناسب "
            "وانعكاس السلعة وانعكاس الزمن وانعكاس العامل والدورية والتكافؤ القياسي والقيمة "
            "الوسطى — مع الإبلاغ عن حجم كل إخفاق: فلاسبير يُخفق انعكاس الزمن، ولا يجتاز اختبار "
            "المُنتَج إلا فيشر وساتو-فارتيا، ورقم دوتو يتحرّك حين تُسعَّر سلعةٌ بالأطنان بدل "
            "الكيلوغرامات. ومتطابقة بورتكيفيتش تُفسّر فجوة لاسبير-باشي بالضبط، كتغايرٍ موزونٍ "
            "بالأنصبة بين النسب السعرية والكمّية، فتصير المتباينة المعتادة شرطاً قابلاً للقياس "
            "لا حكاية. والسلاسل المباشرة أمام المتسلسلة مع **قياس انحراف التسلسل على دورة** "
            "تعود فيها الأسعار إلى الأساس بالضبط — فيُبلِّغ فيشر المتسلسل عن هبوطٍ 5.1% لم "
            "يحدث. والتحويل للأسعار الثابتة بالمتطابقة الدقيقة للنمو وبيان خطأ الاختصار "
            "المعتاد، وتغيير سنة الأساس مفحوصاً أنه لا يُحرّك أيّ نسبة، والوصل بتسمية حجم "
            "الانقطاع، وتفكيكٌ جمعيٌّ يقول أيّ السلع صنعت التضخّم بأجزاءٍ تجتمع إلى الكلّ "
            "بالضبط.")),
        ("⚙️", tr("Operations Research", "بحوث العمليات"),
         tr("Linear and integer programming with the simplex tableaux written out, the dual problem and full "
            "sensitivity analysis; transportation, transshipment and Hungarian assignment; networks (shortest "
            "path, spanning tree, max flow with its min cut, min-cost flow) and project management (CPM floats, "
            "PERT completion probabilities, crashing, resource levelling, Monte Carlo schedules); inventory "
            "(EOQ / EPQ, discounts, safety stock, newsvendor, ABC × VED) and queues (M/M/c, M/G/1, Erlang B / C, "
            "priorities with Kleinrock's conservation law); decision and risk (Wald to Savage with switch points, "
            "EVPI / EVSI, trees, utility, MOTAD, stochastic dominance); nonlinear programming (line search, "
            "Lagrange, the four KKT conditions, quadratic, separable, fractional, geometric); goal and "
            "multi-objective programming with the ε-constraint frontier; MCDM (AHP, ANP, TOPSIS, VIKOR, "
            "PROMETHEE, ELECTRE, DEMATEL, entropy / CRITIC / BWM weights, run together and compared); game theory "
            "(zero-sum as a dual LP pair, Nash, game trees, Cournot / Bertrand / Stackelberg, Shapley and the "
            "core, bargaining, repeated and evolutionary); Markov chains and decision processes; dynamic and "
            "stochastic programming with EVPI and the value of the stochastic solution; and efficiency "
            "measurement by data envelopment analysis — radial and slacks-based scores that separate weak "
            "from strong efficiency, scale efficiency and returns to scale, super- and cross-efficiency, "
            "undesirable outputs, cost and allocative efficiency, Malmquist productivity, the "
            "Simar-Wilson bootstrap and the determinants of efficiency; and the supply chain — exact and "
            "bounded routing, vehicle routing with capacity and time windows, five rival answers to "
            "where a facility should go, exact dynamic lot-sizing, flow-shop and job-shop "
            "scheduling, a bi-level policy model that traces the farmer's step response to a "
            "subsidy, and network design; and complex systems — stock-and-flow simulation with the "
            "tests that decide whether to believe it, causal-loop polarity, the bullwhip against "
            "its closed form, agent-based segregation, diffusion, epidemics, cobweb markets and "
            "land use, social network centrality and communities, and cellular automata; and "
            "optimisation when the numbers are not known — robust counterparts (box, budgeted, "
            "ellipsoidal) with the price of robustness, chance constraints with and without a "
            "distributional assumption, Wasserstein and moment ambiguity sets, sample-average "
            "approximation, and fuzzy programming with soft constraints and α-cuts; and "
            "metaheuristics measured honestly — a benchmark suite whose stated optima are "
            "verified before anything is judged against them, genetic algorithms, "
            "differential evolution, particle swarms, simulated annealing, bee colony, grey "
            "wolf and iterated local search run many times so the whole distribution is "
            "reported rather than the "
            "luckiest run, every budget counted in function evaluations so a comparison is a "
            "comparison, parameter tuning with the run-to-run noise shown beside the effect, ant "
            "colony and tabu search calibrated against a proven optimum, and NSGA-II with the "
            "inverted generational distance read against the floor a front of that size could "
            "not go below — the number that says whether a plausible-looking front is actually "
            "converged; and optimisation for problems where an evaluation is expensive — "
            "Bayesian optimisation with Gaussian processes, Matern kernels and expected "
            "improvement, which on a forty-evaluation budget had the best median of five "
            "methods on every benchmark function, surrogate models checked by cross-validation "
            "and by spending a real evaluation at the surrogate's own optimum, smart "
            "predict-then-optimise (SPO+) which trains a forecast on decision regret rather "
            "than on forecast error and comes with the diagnostic that says in advance whether "
            "it will help, warm starts and learning to branch measured against exact strong "
            "branching, and constraint learning that reports both of its error counts.",
            "البرمجة الخطية والصحيحة بجداول السمبلكس مكتوبةً خطوةً خطوة، والمسألة الثنائية، وتحليل الحساسية "
            "الكامل؛ والنقل والشحن العابر والتخصيص بالطريقة المجرية؛ والشبكات (أقصر مسار، وأصغر شجرة ممتدة، "
            "وأقصى تدفق بأصغر قطع، والتدفق الأقل تكلفة) وإدارة المشروعات (فوائض المسار الحرج، واحتمالات الإنجاز "
            "بـPERT، وضغط المشروع، وتسوية الموارد، ومحاكاة الجدول)؛ والمخزون (الكمية الاقتصادية وكمية الإنتاج، "
            "والخصومات، ومخزون الأمان، وبائع الصحف، وABC مع VED) وصفوف الانتظار (M/M/c وM/G/1 وإيرلانج B وC، "
            "والأولويات بقانون كلينروك)؛ والقرار والمخاطرة (من فالد إلى سافاج بنقاط التحوّل، وقيمة المعلومات "
            "التامة والعيّنية، وأشجار القرار، والمنفعة، وMOTAD، والهيمنة العشوائية)؛ والبرمجة غير الخطية (البحث "
            "الخطي، ولاجرانج، وشروط KKT الأربعة، والتربيعية، والمنفصلة، والكسرية، والهندسية)؛ وبرمجة الأهداف "
            "وتعدد الأهداف بجبهة قيد إبسيلون؛ والقرار متعدد المعايير (AHP وANP وTOPSIS وVIKOR وPROMETHEE "
            "وELECTRE وDEMATEL، وأوزان الإنتروبيا وCRITIC وBWM، تُشغَّل معاً وتُقارَن)؛ ونظرية المباريات (المجموع "
            "الصفري كزوجٍ ثنوي من البرامج الخطية، وتوازن ناش، وأشجار اللعبة، وكورنو وبرتران وشتاكلبرج، وقيمة "
            "شابلي والنواة، والمفاوضة، والمتكررة والتطورية)؛ وسلاسل ماركوف وعمليات القرار؛ والبرمجة الدينامية "
            "والاحتمالية بقيمة المعلومة التامة وقيمة الحل الاحتمالي؛ وقياس الكفاءة بتحليل مغلف "
            "البيانات — درجات شعاعية ومعتمدة على الفوائض تفصل الكفاءة الضعيفة عن القوية، "
            "وكفاءة الحجم وعائد السعة، والكفاءة الفائقة والتقاطعية، والمخرجات غير "
            "المرغوبة، وكفاءة التكلفة والتخصيص، وإنتاجية مالمكويست، وبوتستراب "
            "سيمار-ويلسون ومحددات الكفاءة؛ وسلسلة التوريد — التوجيه الدقيق والمحدود، وتوجيه "
            "المركبات بالسعة ونوافذ الزمن، وخمسة أجوبةٍ متنافسة عن موضع المنشأة، وتحديد حجم "
            "الدفعة الدينامي بالضبط، وجدولة ورش التدفق والمهامّ، وأنموذجٌ ذو مستويين يرسم "
            "استجابة المزارع الدرجية للدعم، وتصميم الشبكة؛ والأنظمة المعقدة — محاكاة المخزونات "
            "والتدفقات مع الاختبارات التي تحدّد هل نصدّقها، وقطبية الحلقات السببية، وأثر السوط في "
            "مقابل صيغته المغلقة، والتفصّل والانتشار والأوبئة وأسواق نسيج العنكبوت واستخدام "
            "الأراضي بالوكلاء، ومركزية الشبكات الاجتماعية ومجتمعاتها، والأوتوماتا الخلوية؛ "
            "والتحسين حين لا تكون الأرقام معلومة — المُكافِئات الحصينة (الصندوقية والمُوازَنة "
            "والإهليلجية) مع ثمن الحصانة، والقيود الاحتمالية بافتراضٍ توزيعي وبدونه، ومجموعات "
            "غموض واسرشتاين والعزوم، والتقريب بمتوسط العينة، والبرمجة الضبابية بقيودٍ مرنة "
            "وقطوع ألفا؛ والخوارزميات الاستدلالية مقيسةً بأمانة — مجموعة اختبارٍ تُتحقَّق حلولها "
            "المثلى المُعلَنة قبل الحكم على أيّ شيءٍ أمامها، والخوارزميات الجينية والتطوّر "
            "التفاضلي وأسراب الجزيئات والتصليد المحاكى ومستعمرة النحل والذئب الرمادي والبحث "
            "المحلّي المُكرَّر تُشغَّل مرّاتٍ كثيرةً فيُبلَّغ عن التوزيع كاملاً لا عن أوفر "
            "التشغيلات حظّاً، وكل ميزانيةٍ محسوبةٌ بتقييمات الدالّة لتكون المقارنة مقارنةً، "
            "وضبط المُعامِلات بإظهار ضجيج التشغيلات جوار الأثر، ومستعمرة النمل والبحث المحرّم "
            "مُعايَرَين أمام حلٍّ مُبرهَن، وNSGA-II بالمسافة الجيلية المعكوسة مقروءةً بالنسبة "
            "إلى الأرضية التي لا تنزل عنها جبهةٌ بذلك الحجم — وهو الرقم الذي يقول هل الجبهة "
            "التي تبدو معقولةً متقاربةٌ فعلاً؛ والتحسين حين يكون التقييم مُكلِّفاً — التحسين "
            "البايزي بالعمليات الغاوسية ونوى ماتيرن والتحسّن المتوقَّع، وقد كان له بميزانية "
            "أربعين تقييماً أفضل وسيطٍ من خمس طرائق على كل دالّةٍ مرجعية، والنماذج البديلة "
            "مفحوصةً بالتحقّق المتقاطع وبإنفاق تقييمٍ فعليٍّ عند الموضع الأمثل الذي اقترحه "
            "البديل، و«التنبؤ ثم التحسين الذكي» SPO+ الذي يُدرّب التنبؤ على أسف القرار لا على "
            "خطأ التنبؤ ويأتي معه التشخيص الذي يقول سلفاً هل سيُفيد، والبدايات الدافئة "
            "وتعلُّم التفرّع مقيسين أمام التفرّع القوي الدقيق، وتعلُّم القيود مُبلِّغاً عن "
            "نوعَي خطئه معاً.")),
        ("📄", tr("Report Studio", "استوديو التقارير"),
         tr("Every analysis is captured with its tables, charts, interpretation and references; arrange them into one report with numbered APA tables "
            "and figures and export to Word, PDF, LaTeX, HTML or Markdown — in Arabic (RTL) or English.",
            "كل تحليل يُلتقط بجداوله ورسومه وتفسيره ومراجعه؛ رتّبها في تقرير واحد بجداول وأشكال مرقمة بنمط APA وصدّره إلى Word وPDF وLaTeX "
            "وHTML وMarkdown — بالعربية (من اليمين لليسار) أو الإنجليزية.")),
        ("🤖", tr("AI Research Assistant", "المساعد البحثي الذكي"),
         tr("A research-writing workspace (introduction, literature review, theoretical framework, hypotheses …) grounded only in your own sources, "
            "model advice, results and policy briefs written only from the computed numbers (every number and citation is checked), and Arabic Q&A — "
            "with Claude, ChatGPT, Gemini or free models, or offline.",
            "مساحة للكتابة البحثية (المقدمة، والدراسات السابقة، والإطار النظري، والفروض …) تستند إلى مصادرك فقط، ونصائح النماذج، وكتابة النتائج "
            "وموجز السياسات من الأرقام المحسوبة فقط (مع فحص كل رقم واستشهاد)، والإجابة بالعربية — مع Claude أو ChatGPT أو Gemini أو نماذج مجانية، أو دون اتصال.")),
        ("🏛️", tr("Decision Dashboard", "لوحة صانع القرار"),
         tr("Key findings in plain language, KPI cards, early-warning traffic lights with a composite index, the signals approach for crisis prediction, "
            "forecast-based breach probabilities and what-if scenarios.",
            "أهم النتائج بلغة مبسطة، وبطاقات المؤشرات، وأضواء الإنذار المبكر مع مؤشر مركب، ومنهج الإشارات للتنبؤ بالأزمات، واحتمالات تجاوز العتبات "
            "من التنبؤ، وسيناريوهات «ماذا لو».")),
        ("🎓", tr("Academy", "الأكاديمية"),
         tr("Courses, guided exercises and certificates in statistics & econometrics (planned).",
            "دورات وتمارين موجّهة وشهادات في الإحصاء والاقتصاد القياسي (مخطط لها).")),
    ]
    for row in range(0, len(cards), 3):
        cols = st.columns(3)
        for col, (icon, title, body) in zip(cols, cards[row:row + 3]):
            with col:
                st.markdown(f"#### {icon} {title}")
                st.write(body)

    st.markdown("---")
    st.markdown("#### " + tr("🚀 Try it now", "🚀 جرّب المنصة الآن"))
    st.write(tr("Load a synthetic demo dataset (climate & crop yields in 8 Egyptian desert governorates, 2000–2023) "
                "and explore the Descriptive Statistics wing.",
                "حمّل بيانات تجريبية مُولَّدة (المناخ وإنتاجية المحاصيل في 8 محافظات صحراوية مصرية، 2000–2023) "
                "واستكشف جناح الإحصاء الوصفي."))
    if st.button(tr("Load demo dataset", "تحميل البيانات التجريبية"), key="home_demo"):
        from data.samples import climate_crop_demo
        set_memory(climate_crop_demo(), source="demo (synthetic)", name="Demo – climate & crops (synthetic)")
        st.success(tr("Demo data loaded. Open 'Descriptive Statistics' from the sidebar.",
                      "تم تحميل البيانات التجريبية. افتح «الإحصاء الوصفي» من القائمة الجانبية."))
    st.caption(tr("⚠️ Demo data is simulated for training purposes and must not be cited as real statistics.",
                  "⚠️ البيانات التجريبية مُحاكاة لأغراض التدريب، ولا يجوز الاستشهاد بها كإحصاءات حقيقية."))

elif page == "data_hub":
    from data.upload import render_upload_section
    from data.hub_ui import render_global_data
    from data.basket import render_basket

    st.header(t("data_hub"))
    tab1, tab2, tab3 = st.tabs([
        tr("📁 My Data", "📁 بياناتي"),
        tr("🌍 Global Data", "🌍 بيانات دولية"),
        tr("🛒 Data Basket", "🛒 سلة البيانات"),
    ])
    with tab1:
        render_upload_section()
    with tab2:
        render_global_data()
    with tab3:
        render_basket()

elif page == "descriptive":
    st.header(t("descriptive"))
    if not _need_data():
        from analytics.descriptive_ui import render_descriptive
        render_descriptive()

elif page == "inferential":
    st.header(t("inferential"))
    from analytics.inferential_ui import render_inferential
    render_inferential()

elif page == "experiments":
    st.header(t("experiments"))
    from analytics.doe_ui import render_doe
    render_doe()

elif page == "psychometrics":
    st.header(t("psychometrics"))
    from analytics.psy_ui import render_psychometrics
    render_psychometrics()

elif page == "econometrics":
    st.header(t("econometrics"))
    from analytics.econometrics_ui import render_econometrics
    render_econometrics()

elif page == "forecasting":
    st.header(t("forecasting"))
    from analytics.forecast_ui import render_forecasting
    render_forecasting()

elif page == "applied":
    st.header(t("applied"))
    from analytics.applied_ui import render_applied
    render_applied()

elif page == "impact":
    st.header(t("impact"))
    from analytics.impact_ui import render_impact
    render_impact()

elif page == "appraisal":
    st.header(t("appraisal"))
    from analytics.appraisal_ui import render_appraisal
    render_appraisal()

elif page == "indices":
    st.header(t("indices"))
    from analytics.indexnum_ui import render_indices
    render_indices()

elif page == "agmarkets":
    st.header(t("agmarkets"))
    from analytics.agmarkets_ui import render_agmarkets
    render_agmarkets()

elif page == "trade":
    st.header(t("trade"))
    from analytics.trade_ui import render_trade
    render_trade()

elif page == "iotable":
    st.header(t("iotable"))
    from analytics.iotable_ui import render_iotable
    render_iotable()

elif page == "operations":
    st.header(t("operations"))
    from analytics.or_ui import render_operations
    render_operations()

elif page == "reports":
    st.header(t("reports"))
    from analytics.reports_ui import render_reports
    render_reports()

elif page == "assistant":
    st.header(t("assistant"))
    from analytics.assistant_ui import render_assistant
    render_assistant()

elif page == "dashboard":
    st.header(t("dashboard"))
    from analytics.dashboard_ui import render_dashboard
    render_dashboard()

elif page == "academy":
    st.header(t("academy"))
    _coming_soon("Courses, training paths and certificates — planned.",
                 "الدورات والمسارات التدريبية والشهادات — مخطط لها.")

elif page == "community":
    st.header(t("community"))
    _coming_soon("Research community, Q&A and collaboration space — planned.",
                 "مجتمع الباحثين، والأسئلة والأجوبة، ومساحة التعاون — مخطط لها.")
