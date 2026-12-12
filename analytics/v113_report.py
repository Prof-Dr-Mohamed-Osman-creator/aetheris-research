"""v1.13 reports: methodology paragraphs (AR/EN), references, interpretation and reproducible code for deep-learning
forecasting (§3.5) and integrated assessment models (§2.6)."""
from __future__ import annotations

import numpy as np

REFS = {
    "hs97": "Hochreiter, S. & Schmidhuber, J. (1997). Long short-term memory. Neural Computation, 9(8), 1735–1780.",
    "cho14": "Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H. & Bengio, Y. (2014). Learning phrase representations using RNN encoder–decoder for statistical machine translation. EMNLP, 1724–1734.",
    "elman90": "Elman, J. L. (1990). Finding structure in time. Cognitive Science, 14(2), 179–211.",
    "sp97": "Schuster, M. & Paliwal, K. K. (1997). Bidirectional recurrent neural networks. IEEE Transactions on Signal Processing, 45(11), 2673–2681.",
    "nbeats": "Oreshkin, B. N., Carpov, D., Chapados, N. & Bengio, Y. (2020). N-BEATS: neural basis expansion analysis for interpretable time series forecasting. ICLR.",
    "nhits": "Challu, C., Olivares, K. G., Oreshkin, B. N., Garza, F., Mergenthaler-Canseco, M. & Dubrawski, A. (2023). N-HiTS: neural hierarchical interpolation for time series forecasting. AAAI, 37(6), 6989–6997.",
    "deepar": "Salinas, D., Flunkert, V., Gasthaus, J. & Januschowski, T. (2020). DeepAR: probabilistic forecasting with autoregressive recurrent networks. International Journal of Forecasting, 36(3), 1181–1191.",
    "jaeger01": "Jaeger, H. (2001). The 'echo state' approach to analysing and training recurrent neural networks. GMD Report 148, German National Research Center for Information Technology.",
    "lukosevicius": "Lukoševičius, M. & Jaeger, H. (2009). Reservoir computing approaches to recurrent neural network training. Computer Science Review, 3(3), 127–149.",
    "vaswani": "Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł. & Polosukhin, I. (2017). Attention is all you need. NeurIPS, 30, 5998–6008.",
    "patchtst": "Nie, Y., Nguyen, N. H., Sinthong, P. & Kalagnanam, J. (2023). A time series is worth 64 words: long-term forecasting with Transformers. ICLR.",
    "informer": "Zhou, H., Zhang, S., Peng, J., Zhang, S., Li, J., Xiong, H. & Zhang, W. (2021). Informer: beyond efficient Transformer for long sequence time-series forecasting. AAAI, 35(12), 11106–11115.",
    "autoformer": "Wu, H., Xu, J., Wang, J. & Long, M. (2021). Autoformer: decomposition Transformers with auto-correlation for long-term series forecasting. NeurIPS, 34, 22419–22430.",
    "chronosbolt": "Amazon Science (2024). Chronos-Bolt: fast and accurate pretrained time-series forecasting models (patch-based encoder–decoder; model cards amazon/chronos-bolt-*). Hugging Face.",
    "t5": "Raffel, C., Shazeer, N., Roberts, A., et al. (2020). Exploring the limits of transfer learning with a unified text-to-text Transformer. Journal of Machine Learning Research, 21(140), 1–67.",
    "tft": "Lim, B., Arık, S. Ö., Loeff, N. & Pfister, T. (2021). Temporal fusion transformers for interpretable multi-horizon time series forecasting. International Journal of Forecasting, 37(4), 1748–1764.",
    "zhang03": "Zhang, G. P. (2003). Time series forecasting using a hybrid ARIMA and neural network model. Neurocomputing, 50, 159–175.",
    "kimwon18": "Kim, H. Y. & Won, C. H. (2018). Forecasting the volatility of stock price index: a hybrid model integrating LSTM with multiple GARCH-type models. Expert Systems with Applications, 103, 25–37.",
    "chronos": "Ansari, A. F., Stella, L., Turkmen, C., et al. (2024). Chronos: learning the language of time series. Transactions on Machine Learning Research.",
    "timesfm": "Das, A., Kong, W., Sen, R. & Zhou, Y. (2024). A decoder-only foundation model for time-series forecasting. ICML, PMLR 235, 10148–10167.",
    "timegpt": "Garza, A., Challu, C. & Mergenthaler-Canseco, M. (2023). TimeGPT-1. arXiv:2310.03589.",
    "adam": "Kingma, D. P. & Ba, J. (2015). Adam: a method for stochastic optimization. ICLR.",
    "lakshmi": "Lakshminarayanan, B., Pritzel, A. & Blundell, C. (2017). Simple and scalable predictive uncertainty estimation using deep ensembles. NeurIPS, 30.",
    "conformal": "Stankevičiūtė, K., Alaa, A. M. & van der Schaar, M. (2021). Conformal time-series forecasting. NeurIPS, 34, 6216–6228.",
    "m4": "Makridakis, S., Spiliotis, E. & Assimakopoulos, V. (2020). The M4 Competition: 100,000 time series and 61 forecasting methods. International Journal of Forecasting, 36(1), 54–74.",
    "hewamalage": "Hewamalage, H., Bergmeir, C. & Bandara, K. (2021). Recurrent neural networks for time series forecasting: current status and future directions. International Journal of Forecasting, 37(1), 388–427.",
    "rumelhart": "Rumelhart, D. E., Hinton, G. E. & Williams, R. J. (1986). Learning representations by back-propagating errors. Nature, 323(6088), 533–536.",
    # IAMs
    "nordhaus17": "Nordhaus, W. D. (2017). Revisiting the social cost of carbon. Proceedings of the National Academy of Sciences, 114(7), 1518–1523.",
    "nordhaus18": "Nordhaus, W. D. (2018). Projections and uncertainties about climate change in an era of minimal climate policies. American Economic Journal: Economic Policy, 10(3), 333–360.",
    "nordhaus92": "Nordhaus, W. D. (1992). An optimal transition path for controlling greenhouse gases. Science, 258(5086), 1315–1319.",
    "nordhaus10": "Nordhaus, W. D. (2010). Economic aspects of global warming in a post-Copenhagen environment. Proceedings of the National Academy of Sciences, 107(26), 11721–11726.",
    "ny96": "Nordhaus, W. D. & Yang, Z. (1996). A regional dynamic general-equilibrium model of alternative climate-change strategies. American Economic Review, 86(4), 741–765.",
    "hope11": "Hope, C. (2011). The PAGE09 integrated assessment model: a technical description. Cambridge Judge Business School Working Paper 4/2011.",
    "hope13": "Hope, C. (2013). Critical issues for the calculation of the social cost of CO2: why the estimates from PAGE09 are higher than those from PAGE2002. Climatic Change, 117(3), 531–543.",
    "stern07": "Stern, N. (2007). The Economics of Climate Change: The Stern Review. Cambridge University Press.",
    "iwg": "Interagency Working Group on Social Cost of Greenhouse Gases (2021). Technical Support Document: Social Cost of Carbon, Methane, and Nitrous Oxide — Interim Estimates under Executive Order 13990. US Government.",
    "nasem17": "National Academies of Sciences, Engineering, and Medicine (2017). Valuing Climate Damages: Updating Estimation of the Social Cost of Carbon Dioxide. National Academies Press.",
    "mimi": "Anthoff, D., Rennels, L., Plevin, R. et al. (2023). Mimi: an integrated assessment modeling framework (MimiDICE2016R2.jl, MimiRICE2010.jl, MimiPAGE2009.jl). https://www.mimiframework.org",
    "byrd95": "Byrd, R. H., Lu, P., Nocedal, J. & Zhu, C. (1995). A limited memory algorithm for bound constrained optimization. SIAM Journal on Scientific Computing, 16(5), 1190–1208.",
    "griewank": "Griewank, A. & Walther, A. (2008). Evaluating Derivatives: Principles and Techniques of Algorithmic Differentiation (2nd ed.). SIAM.",
    "weitzman09": "Weitzman, M. L. (2009). On modeling and interpreting the economics of catastrophic climate change. Review of Economics and Statistics, 91(1), 1–19.",
    "negishi": "Negishi, T. (1960). Welfare economics and existence of an equilibrium for a competitive economy. Metroeconomica, 12(2–3), 92–97.",
}

_DL = {
    "mlp": ("a multilayer perceptron with ReLU activations mapping the last L observations to the next h values (multi-input multi-output strategy; Rumelhart et al. 1986)",
            "شبكة متعددة الطبقات بدوال تفعيل ReLU تربط آخر L مشاهدة بالقيم الـ h التالية مباشرة (استراتيجية المدخلات والمخرجات المتعددة؛ Rumelhart et al. 1986)", ("rumelhart",)),
    "rnn": ("an Elman recurrent network (Elman 1990) whose last hidden state feeds a dense multi-horizon output layer",
            "شبكة متكررة من نوع إلمان (Elman 1990) تغذّي حالتها الخفية الأخيرة طبقة إخراج كثيفة متعددة الآفاق", ("elman90",)),
    "lstm": ("a stacked long short-term memory network (Hochreiter & Schmidhuber 1997) whose final hidden state feeds a dense multi-horizon output layer",
             "شبكة ذاكرة طويلة-قصيرة المدى مكدسة (Hochreiter & Schmidhuber 1997) تغذّي حالتها الخفية الأخيرة طبقة إخراج كثيفة متعددة الآفاق", ("hs97", "hewamalage")),
    "gru": ("a stacked gated recurrent unit network (Cho et al. 2014) with a dense multi-horizon output layer",
            "شبكة وحدات متكررة ذات بوابات مكدسة (Cho et al. 2014) مع طبقة إخراج كثيفة متعددة الآفاق", ("cho14", "hewamalage")),
    "bilstm": ("a bidirectional LSTM (Schuster & Paliwal 1997) that reads the input window forwards and backwards and concatenates both final states",
               "شبكة LSTM ثنائية الاتجاه (Schuster & Paliwal 1997) تقرأ نافذة المدخلات في الاتجاهين وتدمج الحالتين النهائيتين", ("sp97", "hs97")),
    "nbeats": ("N-BEATS (Oreshkin et al. 2020), a deep stack of fully connected blocks with backward and forward residual links (generic basis)",
               "نموذج N-BEATS (Oreshkin et al. 2020)، وهو مكدس عميق من الكتل كاملة الاتصال بروابط بواقٍ أمامية وخلفية (أساس عام)", ("nbeats", "m4")),
    "nbeats_i": ("the interpretable N-BEATS (Oreshkin et al. 2020), whose trend stack uses a polynomial basis and whose seasonality stack a Fourier basis, so the forecast decomposes into trend and seasonal parts",
                 "نموذج N-BEATS القابل للتفسير (Oreshkin et al. 2020)، إذ يستخدم مكدس الاتجاه أساساً متعدد الحدود ومكدس الموسمية أساس فورييه، فينقسم التنبؤ إلى اتجاه وموسمية", ("nbeats",)),
    "nhits": ("N-HiTS (Challu et al. 2023), which pools the input at several rates and builds the forecast by hierarchical interpolation of coarse knots",
              "نموذج N-HiTS (Challu et al. 2023) الذي يجمّع المدخلات بعدة معدلات ويبني التنبؤ بالاستيفاء الهرمي لنقاط خشنة", ("nhits", "nbeats")),
    "deepar": ("DeepAR (Salinas et al. 2020), an autoregressive LSTM trained by maximum likelihood with a Gaussian output whose forecast distribution is obtained by ancestral sampling",
               "نموذج DeepAR (Salinas et al. 2020)، وهو LSTM انحداري ذاتي مدرَّب بالإمكان الأعظم بمخرج طبيعي، ويُستخرج توزيع التنبؤ بالمعاينة المتتابعة", ("deepar",)),
    "esn": ("an echo state network (Jaeger 2001): a fixed sparse random reservoir with spectral radius below one and a ridge-regression read-out chosen on the validation windows",
            "شبكة حالة الصدى (Jaeger 2001): خزان عشوائي متناثر ثابت بنصف قطر طيفي أقل من الواحد ومخرَج بانحدار الحافة يُختار على نوافذ التحقق", ("jaeger01", "lukosevicius")),
    "patchtst": ("PatchTST (Nie et al. 2023): the input window is split into overlapping patches that are embedded and processed by a Transformer encoder (Vaswani et al. 2017) with multi-head self-attention",
                 "نموذج PatchTST (Nie et al. 2023): تُقسَّم نافذة المدخلات إلى رقع متداخلة تُضمَّن وتُعالَج بمشفّر محوّلات (Vaswani et al. 2017) بانتباه ذاتي متعدد الرؤوس", ("patchtst", "vaswani")),
    "tft": ("an attention-augmented LSTM in the spirit of the temporal fusion transformer (Lim et al. 2021): LSTM encoder states pass through interpretable multi-head self-attention and a gated residual network",
            "شبكة LSTM معززة بالانتباه على نهج محوّل الاندماج الزمني (Lim et al. 2021): تمر حالات المشفّر عبر انتباه ذاتي متعدد الرؤوس قابل للتفسير وشبكة بواقٍ ذات بوابات", ("tft", "vaswani")),
    "informer": ("Informer (Zhou et al. 2021), a Transformer encoder–decoder with ProbSparse self-attention, which keeps only the queries with the largest max–mean sparsity measure, self-attention distilling between encoder layers and a generative-style decoder that outputs the whole horizon at once",
                 "نموذج Informer (Zhou et al. 2021)، وهو محوّل مشفّر-مفكّك بانتباه ذاتي متناثر احتمالي (ProbSparse) لا يحتفظ إلا بالاستعلامات ذات أكبر مقياس تناثر (الأقصى ناقص المتوسط)، مع تقطير الانتباه بين طبقات المشفّر ومفكّك توليدي يُخرج الأفق كله دفعة واحدة", ("informer", "vaswani")),
    "autoformer": ("Autoformer (Wu et al. 2021), which replaces self-attention by an auto-correlation mechanism that finds period-based dependencies by FFT and aggregates the series at the top-k time delays, inside a progressive decomposition architecture that separates trend and seasonal parts at every layer",
                   "نموذج Autoformer (Wu et al. 2021) الذي يستبدل الانتباه الذاتي بآلية ارتباط ذاتي تكتشف الاعتماديات الدورية بتحويل فورييه السريع وتجمّع السلسلة عند أكبر k تأخيرات زمنية، ضمن بنية تفكيك تدريجي تفصل الاتجاه عن الموسمية في كل طبقة", ("autoformer",)),
    "arima_ann": ("the hybrid model of Zhang (2003): an automatically selected ARIMA captures the linear structure and a neural network fitted to the lagged ARIMA residuals captures the remaining non-linear structure",
                  "النموذج الهجين لـ Zhang (2003): يلتقط نموذج ARIMA المختار آلياً البنية الخطية، وتلتقط شبكة عصبية مقدَّرة على بواقي ARIMA المُبطأة البنية غير الخطية المتبقية", ("zhang03",)),
}


def methodology(topic: str, lang: str = "en", **kw) -> tuple:
    """The first parameter is named `topic`, not `kind`, so a reporter below may take a `kind` of
    its own without colliding with it. That collision is silent in the worst way: Streamlit's
    guard turns the TypeError into a warning and the page renders empty.
    """
    ar = lang == "ar"
    R = REFS
    if topic == "deep":
        models = kw.get("models", ["lstm"])
        L, h, seeds = kw.get("lookback", 24), kw.get("h", 12), kw.get("seeds", 3)
        parts = [(_DL[m][1] if ar else _DL[m][0]) for m in models if m in _DL]
        keys = sorted({k for m in models if m in _DL for k in _DL[m][2]} | {"adam", "lakshmi", "conformal"})
        if ar:
            txt = ("استُخدمت نماذج التعلم العميق للتنبؤ بالسلسلة: " + "؛ و".join(parts) + ". "
                   f"وحُوِّلت السلسلة إلى فروق أولى عند عدم استقرارها (اختبار KPSS) ثم إلى قيم معيارية، وبُنيت نوافذ منزلقة بطول {L} مشاهدة "
                   f"للتنبؤ المباشر بالأفق {h} دفعة واحدة. ودُرّبت الشبكات بخوارزمية Adam (Kingma & Ba 2015) لتقليل متوسط مربع الخطأ مع "
                   "التوقف المبكر على آخر 20% من النوافذ، وجُمعت تنبؤات " + f"{seeds} شبكات بنقاط بدء عشوائية مختلفة (مجموعة عميقة؛ "
                   "Lakshminarayanan et al. 2017)، وبُنيت فترات التنبؤ بالطريقة المطابقة المجزأة (split-conformal) من أخطاء نوافذ التحقق "
                   "عند كل أفق (Stankevičiūtė et al. 2021). وقُيّمت الدقة على عينة محجوزة مقارنةً بالنموذج الساذج الموسمي بمقياس MASE.")
        else:
            txt = ("Deep-learning models were used to forecast the series: " + "; ".join(parts) + ". "
                   f"The series was first-differenced when non-stationary (KPSS) and standardised, and rolling windows of {L} observations "
                   f"were used to forecast all {h} horizons directly. Networks were trained with Adam (Kingma & Ba 2015) on the mean squared "
                   f"error with early stopping on the last 20% of windows; the forecasts of {seeds} networks with different random "
                   "initialisations were averaged (a deep ensemble; Lakshminarayanan et al. 2017), and prediction intervals are split-conformal, "
                   "from the validation-window errors at each horizon (Stankevičiūtė et al. 2021). Accuracy was assessed on a hold-out sample "
                   "against the seasonal naive benchmark by the MASE.")
        refs = [R[k] for k in keys]
    elif topic == "foundation":
        txt = ("استُخدمت النماذج التأسيسية للسلاسل الزمنية للتنبؤ دون تدريب على بيانات الدراسة (zero-shot): Chronos-Bolt (Ansari et al. 2024)، "
               "وهو مشفّر-مفكّك من عائلة T5 (Raffel et al. 2020) يقسّم السلسلة المعيارية إلى رقع ويُخرج مباشرةً كميات التنبؤ من 0.1 إلى 0.9، "
               "وTimesFM 2.5 (Das et al. 2024)، وهو محوّل فك ترميز برقع ودوران موضعي (RoPE) مُدرَّب مسبقاً على مئات المليارات من النقاط الزمنية "
               "ويتنبأ بالانحدار الذاتي مع رأس كميات مستمر وثبات أمام قلب الإشارة، وTimeGPT (Garza et al. 2023) عبر واجهته البرمجية. وشُغّل "
               "النموذجان الأولان بأوزانهما الرسمية في تنفيذ بمكتبة NumPy يطابق كودهما الرسمي، وقورنت تنبؤاتها بالنماذج الإحصائية على العينة المحجوزة.") if ar else (
               "Time-series foundation models were applied zero-shot, without training on the study data: Chronos-Bolt (Ansari et al. 2024), a "
               "T5-family encoder–decoder (Raffel et al. 2020) that patches the standardised series and outputs the 0.1–0.9 forecast quantiles "
               "directly; TimesFM 2.5 (Das et al. 2024), a patched decoder-only Transformer with rotary positions, pre-trained on hundreds of "
               "billions of time points, decoding autoregressively with a continuous quantile head and sign-flip invariance; and TimeGPT "
               "(Garza et al. 2023) through its API. The first two were run with their official weights in a NumPy implementation that "
               "reproduces the official code, and all forecasts were compared with statistical models on the hold-out sample.")
        refs = [R[k] for k in ("chronos", "chronosbolt", "t5", "timesfm", "timegpt")]
    elif topic == "garch_lstm":
        txt = ("قُدّر نموذج هجين GARCH–LSTM للتقلب (Kim & Won 2018): تتلقى شبكة LSTM مربعات العوائد السابقة والتباين الشرطي لنموذج GARCH(1,1) "
               "وتتنبأ بلوغاريتم التباين في الفترة التالية مع تصحيح التحيز عند الإرجاع، وقورن بنموذج GARCH(1,1) خارج العينة بدالتي الخسارة QLIKE "
               "ومتوسط مربع الخطأ.") if ar else (
               "A hybrid GARCH–LSTM volatility model (Kim & Won 2018) was estimated: an LSTM receives past squared returns and the GARCH(1,1) "
               "conditional variance and predicts next-period log variance (bias-corrected when transformed back); it is compared with GARCH(1,1) "
               "out of sample by the QLIKE and MSE loss functions.")
        refs = [R[k] for k in ("kimwon18", "hs97")]
    elif topic == "dice":
        txt = ("استُخدم نموذج DICE-2016R2 (Nordhaus 2017؛ 2018) للتقييم المتكامل للمناخ والاقتصاد، وهو نموذج نمو أمثل من نوع رامزي يربط دالة إنتاج "
               "كوب-دوجلاس ودورة كربون من ثلاثة مستودعات ونموذج مناخ من طبقتين بدالة ضرر تربيعية في الاحترار ودالة تكلفة خفض محدبة. ويختار "
               "المخطط الاجتماعي معدل التحكم في الانبعاثات μ(t) ومعدل الادخار s(t) لمئة فترة خماسية بدءاً من 2015 لتعظيم المنفعة المخصومة بمعدل "
               f"تفضيل زمني {100 * kw.get('prstp', 0.015):.1f}% ومرونة منفعة حدية {kw.get('elasmu', 1.45)}. وحُلّت مسألة الأمثلية بخوارزمية L-BFGS-B "
               "(Byrd et al. 1995) بقيود GAMS نفسها، مع مشتقات تحليلية دقيقة بالتفاضل الآلي العكسي (Griewank & Walther 2008)، وحُسبت التكلفة "
               "الاجتماعية للكربون من أسعار الظل −1000·∂W/∂E(t)/∂W/∂C(t). وتطابق الحل مع مخرجات GAMS المنشورة.") if ar else (
               "The DICE-2016R2 integrated assessment model (Nordhaus 2017, 2018) was used: a Ramsey optimal-growth model linking a Cobb–Douglas "
               "economy, a three-reservoir carbon cycle and a two-box climate model through a quadratic damage function and a convex abatement-cost "
               "function. The planner chooses the emission-control rate μ(t) and the saving rate s(t) over 100 five-year periods from 2015 to "
               f"maximise discounted utility with a pure rate of time preference of {100 * kw.get('prstp', 0.015):.1f}% and an elasticity of marginal "
               f"utility of {kw.get('elasmu', 1.45)}. The problem was solved by L-BFGS-B (Byrd et al. 1995) with the GAMS bounds and exact gradients from "
               "reverse-mode automatic differentiation (Griewank & Walther 2008); the social cost of carbon is the ratio of shadow prices "
               "−1000·∂W/∂E(t)/∂W/∂C(t). The solution reproduces the published GAMS output.")
        refs = [R[k] for k in ("nordhaus17", "nordhaus18", "nordhaus92", "byrd95", "griewank", "nasem17")]
    elif topic == "rice":
        txt = ("استُخدم نموذج RICE-2010 الإقليمي (Nordhaus 2010؛ Nordhaus & Yang 1996) باثني عشر إقليماً وستين عقداً بدءاً من 2005، ويضم دوال إنتاج "
               "وانبعاثات وتكاليف خفض وأضرار إقليمية — بما فيها أضرار ارتفاع مستوى سطح البحر من التمدد الحراري والأنهار الجليدية وغرينلاند "
               "والقارة القطبية — مع دورة كربون ومناخ عالميين. ويُجمع الرفاه بأوزان نيجيشي (Negishi 1960)، وحُسب الحل التعاوني الأمثل وسيناريوهات "
               "سعر الكربون الموحّد وتحالفات الأقاليم، والتكلفة الاجتماعية للكربون لكل إقليم بطريقة النبضة مع خصم رامزي.") if ar else (
               "The regional RICE-2010 model (Nordhaus 2010; Nordhaus & Yang 1996) was used, with twelve regions and sixty decades from 2005: "
               "regional production, emissions, abatement costs and damages — including sea-level-rise damages from thermal expansion, glaciers, "
               "Greenland and Antarctica — coupled to a global carbon cycle and climate. Welfare aggregates regional utilities with Negishi weights "
               "(Negishi 1960); the cooperative optimum, harmonised carbon prices, coalitions of regions, and regional social costs of carbon "
               "(pulse method with Ramsey discounting) were computed.")
        refs = [R[k] for k in ("nordhaus10", "ny96", "negishi", "mimi")]
    elif topic == "page":
        txt = ("استُخدم نموذج PAGE09 (Hope 2011؛ 2013) الذي يُستخدم في تقدير التكلفة الاجتماعية للكربون لدى الحكومة الأمريكية (IWG 2021)، بثمانية "
               "أقاليم وعشر سنوات تحليل حتى 2200، وأربعة غازات مع الكبريتات، وأنماط حرارة إقليمية، وارتفاع مستوى البحر، وأضرار اقتصادية وغير "
               "اقتصادية وساحلية مع التكيّف، وخطر انقطاع واسع النطاق، وتكاليف خفض على منحنيات التكلفة الحدية مع التعلم، وترجيح المساواة والخصم. "
               "وحُسبت التكلفة الاجتماعية للكربون من نبضة 100 جيجا طن CO2، وحُللت حالة عدم اليقين بمحاكاة مونت كارلو للتوزيعات المثلثية.") if ar else (
               "The PAGE09 model (Hope 2011, 2013), one of the three models behind the US Government social cost of carbon (IWG 2021), was used: eight "
               "regions and ten analysis years to 2200, four gases plus sulphates, regional temperature patterns, sea-level rise, economic, "
               "non-economic and coastal impacts with adaptation, a large-scale discontinuity risk, abatement costs on marginal-cost curves with "
               "learning, and equity weighting and discounting. The social cost of carbon was computed from a 100 Gt CO2 pulse, and uncertainty "
               "was propagated by Monte Carlo simulation over the triangular parameter distributions.")
        refs = [R[k] for k in ("hope11", "hope13", "iwg", "mimi", "stern07", "weitzman09")]
    else:
        raise KeyError(topic)
    return txt, refs


def fnum(v, d=1):
    try:
        return f"{float(v):,.{d}f}"
    except Exception:  # noqa: BLE001
        return str(v)


def interpret_dice(res: dict, lang: str = "en") -> str:
    """res: {key: DiceResult} with 'opt' and 'bau' when available."""
    ar = lang == "ar"
    o, b = res.get("opt"), res.get("bau")
    if o is None:
        return ""
    d = o.paths.set_index("Year")
    s20 = o.scc.get(2020)
    yr_full = d.index[d["MIU"] >= 0.999]
    yfull = int(yr_full[0]) if len(yr_full) else None
    if ar:
        out = (f"في السياسة المثلى تبلغ التكلفة الاجتماعية للكربون نحو {fnum(s20)} دولاراً للطن من CO2 عام 2020 (بأسعار 2010)، وترتفع إلى "
               f"{fnum(o.scc.get(2050))} دولاراً عام 2050، وهي سعر الكربون الذي يوازن التكلفة الحدية للخفض مع الضرر الحدي. ويبلغ الاحترار "
               f"{fnum(d.loc[2100, 'TATM'], 2)} °م عام 2100 وذروته {fnum(d['TATM'].max(), 2)} °م")
        if yfull:
            out += f"، وتنعدم الانبعاثات الصناعية تقريباً بحلول {yfull}"
        if b is not None:
            db = b.paths.set_index("Year")
            out += (f". أما في سيناريو استمرار الوضع الراهن فيصل الاحترار إلى {fnum(db.loc[2100, 'TATM'], 2)} °م عام 2100، وتبلغ الأضرار "
                    f"{fnum(100 * db.loc[2100, 'DAMFRAC'], 2)}% من الناتج مقابل {fnum(100 * d.loc[2100, 'DAMFRAC'], 2)}% في السياسة المثلى")
        return out + ". وتتوقف هذه النتائج بقوة على معدل الخصم ودالة الضرر وحساسية المناخ، فانظر تحليل الحساسية."
    out = (f"Under the optimal policy the social cost of carbon is about ${fnum(s20)} per tonne of CO2 in 2020 (2010 dollars), rising to "
           f"${fnum(o.scc.get(2050))} in 2050 — the carbon price that equates the marginal cost of abatement with marginal damages. Warming reaches "
           f"{fnum(d.loc[2100, 'TATM'], 2)} °C in 2100 and peaks at {fnum(d['TATM'].max(), 2)} °C")
    if yfull:
        out += f"; industrial emissions are essentially eliminated by {yfull}"
    if b is not None:
        db = b.paths.set_index("Year")
        out += (f". Without new policy warming reaches {fnum(db.loc[2100, 'TATM'], 2)} °C in 2100 and damages {fnum(100 * db.loc[2100, 'DAMFRAC'], 2)}% "
                f"of output, against {fnum(100 * d.loc[2100, 'DAMFRAC'], 2)}% under the optimal policy")
    return out + ". These results depend strongly on the discount rate, the damage function and climate sensitivity — see the sensitivity analysis."


def code(kind: str, **kw) -> dict:
    """Reproducible code. Deep models: Python (PyTorch / neuralforecast), R (torch / modeltime), Stata (via its Python
    integration). IAMs: Python (Aetheris), Julia (Mimi, the reference implementations) and GAMS (DICE)."""
    h, L, y = kw.get("h", 12), kw.get("lookback", 24), kw.get("y", "y")
    fn = kw.get("file_name", "your_data.csv")
    if kind == "deep":
        py = ["# pip install neuralforecast  (PyTorch implementations of NHITS, NBEATS, LSTM, GRU, PatchTST, TFT, DeepAR)",
              "import pandas as pd",
              "from neuralforecast import NeuralForecast",
              "from neuralforecast.models import NHITS, NBEATS, LSTM, GRU, PatchTST, TFT, DeepAR, Informer, Autoformer",
              "from neuralforecast.losses.pytorch import DistributionLoss",
              f"df = pd.read_csv('{fn}', parse_dates=['{kw.get('time', 'date')}'])",
              f"Y = df.rename(columns={{'{kw.get('time', 'date')}': 'ds', '{y}': 'y'}})[['ds', 'y']].assign(unique_id='series')",
              f"h, L = {h}, {L}",
              "models = [NHITS(h=h, input_size=L, max_steps=500), NBEATS(h=h, input_size=L, max_steps=500),",
              "          LSTM(h=h, input_size=L, max_steps=500), GRU(h=h, input_size=L, max_steps=500),",
              "          PatchTST(h=h, input_size=L, max_steps=500), TFT(h=h, input_size=L, max_steps=500),",
              "          Informer(h=h, input_size=L, max_steps=500), Autoformer(h=h, input_size=L, max_steps=500),",
              "          DeepAR(h=h, input_size=L, loss=DistributionLoss('Normal', level=[80, 95]), max_steps=500)]",
              f"nf = NeuralForecast(models=models, freq='{kw.get('freq', 'MS')}')",
              "cv = nf.cross_validation(Y, n_windows=4, step_size=h)      # rolling-origin evaluation",
              "nf.fit(Y); print(nf.predict())"]
        rr = ["# install.packages(c('torch', 'luz'));  torch::install_torch()",
              "library(torch); library(luz)",
              f"df <- read.csv('{fn}'); y <- as.numeric(scale(diff(df${y})))",
              f"L <- {L}; h <- {h}",
              "idx <- seq_len(length(y) - L - h + 1)",
              "X <- t(sapply(idx, function(i) y[i:(i + L - 1)])); Y <- t(sapply(idx, function(i) y[(i + L):(i + L + h - 1)]))",
              "net <- nn_module(initialize = function() { self$lstm <- nn_lstm(1, 32, batch_first = TRUE); self$out <- nn_linear(32, h) },",
              "                 forward = function(x) { o <- self$lstm(x$unsqueeze(3))[[1]]; self$out(o[, dim(o)[2], ]) })",
              "fit <- net %>% setup(loss = nn_mse_loss(), optimizer = optim_adam) %>%",
              "  fit(list(torch_tensor(X), torch_tensor(Y)), epochs = 200, valid_data = 0.2,",
              "      callbacks = list(luz_callback_early_stopping(patience = 25)))",
              "# Alternatives: modeltime.gluonts (DeepAR, N-BEATS) and the 'forecast' package nnetar()",
              "library(forecast); nnetar(ts(df$" + y + ", frequency = 12)) |> forecast(h = h) |> plot()"]
        st = ["* Stata has no native deep-learning estimator; run the network through Stata's Python integration (Stata 16+)",
              f'import delimited "{fn}", clear', "python:",
              "from sfi import Data", "import numpy as np",
              f"y = np.array(Data.get('{y}'), float)",
              "# ... the neuralforecast code of the Python tab ...", "end",
              "* A classical benchmark for comparison:", "tsset t", f"arima {y}, arima(1,1,1)"]
        return {"Python": "\n".join(py) + "\n", "R": "\n".join(rr) + "\n", "Stata": "\n".join(st) + "\n"}
    if kind == "foundation":
        py = ["# pip install chronos-forecasting timesfm[torch] nixtla",
              "import numpy as np, pandas as pd, torch",
              f"y = pd.read_csv('{fn}')['{y}'].to_numpy(float)",
              "from chronos import BaseChronosPipeline",
              "pipe = BaseChronosPipeline.from_pretrained('amazon/chronos-bolt-small', device_map='cpu')",
              f"q, mean = pipe.predict_quantiles(torch.tensor(y), prediction_length={h}, quantile_levels=[0.1, 0.5, 0.9])",
              "import timesfm",
              "tfm = timesfm.TimesFM_2p5_200M_torch.from_pretrained('google/timesfm-2.5-200m-pytorch')",
              "tfm.compile(timesfm.ForecastConfig(max_context=1024, max_horizon=256, normalize_inputs=True, use_continuous_quantile_head=True,",
              "                                   force_flip_invariance=True, infer_is_positive=True, fix_quantile_crossing=True))",
              f"point, quantiles = tfm.forecast(horizon={h}, inputs=[y])",
              "# The same models without PyTorch (as on the platform):",
              "from analytics import foundation_np as fm",
              f"print(fm.ChronosBolt.from_pretrained('small').predict(y, {h}))",
              f"print(fm.TimesFM25.from_pretrained().forecast(y, {h})[0])",
              "from nixtla import NixtlaClient",
              "client = NixtlaClient(api_key='YOUR_KEY')",
              f"fc = client.forecast(df=pd.DataFrame({{'ds': pd.date_range('2000-01', periods=len(y), freq='MS'), 'y': y}}), h={h}, level=[80, 95])"]
        rr = ["# install.packages('nixtlar')", "library(nixtlar)", "nixtla_client_setup(api_key = 'YOUR_KEY')",
              f"df <- read.csv('{fn}'); df$unique_id <- 'series'", f"fc <- nixtla_client_forecast(df, h = {h}, level = c(80, 95))"]
        st = ["* Zero-shot foundation models through Stata's Python integration", "python:", "# ... the code of the Python tab ...", "end"]
        return {"Python": "\n".join(py) + "\n", "R": "\n".join(rr) + "\n", "Stata": "\n".join(st) + "\n"}
    if kind == "dice":
        py = ["# Aetheris implementation (NumPy + reverse-mode autodiff + L-BFGS-B)",
              "from analytics import iam",
              "opt = iam.run_scenario('opt'); bau = iam.run_scenario('bau')",
              "print(opt.summary()); print(iam.compare({'opt': opt, 'bau': bau}).T)",
              "print(iam.scc_pulse(opt.paths, iam.DICE2016R2, year=2020, prtp=0.015, eta=1.45)['SCC'])",
              f"q = dict(iam.DICE2016R2, t2xco2={kw.get('t2xco2', 3.1)}, a2={kw.get('a2', 0.00227)}, prstp={kw.get('prstp', 0.015)})",
              "print(iam.optimise(q).scc.loc[2020])"]
        jl = ["# Julia reference implementation (Mimi framework)", "using Pkg; Pkg.add([\"Mimi\", \"MimiDICE2016R2\"])",
              "using Mimi, MimiDICE2016R2", "m = MimiDICE2016R2.get_model(); run(m)",
              "explore(m)                                   # interactive results",
              "scc = MimiDICE2016R2.compute_scc(m, year = 2020, prtp = 0.015, eta = 1.45)"]
        gams = ["* GAMS: download DICE2016R2-083016.gms from https://williamnordhaus.com/dicerice-models",
                "* then, at the command line:", "*   gams DICE2016R2-083016.gms", "* key switches inside the file:",
                "*   ifopt = 1 (optimal) or 0 (baseline);  t2xco2 = 3.1;  a2 = 0.00227;  prstp = .015;  elasmu = 1.45",
                "* SCC is reported as  scc(t) = -1000*eeq.m(t)/(.00001+cc.m(t))"]
        return {"Python": "\n".join(py) + "\n", "Julia": "\n".join(jl) + "\n", "GAMS": "\n".join(gams) + "\n"}
    if kind == "rice":
        py = ["from analytics import rice", "b = rice.base(); o = rice.optimise()", "print(rice.scc(b)['regional'].round(2))",
              "p = rice.uniform_price(40, 0.03)            # $40/tCO2 in 2015 rising 3%/yr in every region",
              "c = rice.uniform_price(40, 0.03, coalition=['US', 'EU', 'China'])"]
        jl = ["using Pkg; Pkg.add([\"Mimi\", \"MimiRICE2010\"])", "using Mimi, MimiRICE2010",
              "m = MimiRICE2010.get_model(); run(m); explore(m)", "scc = MimiRICE2010.compute_scc(m, year = 2015)"]
        gams = ["* RICE-2010 is distributed as an Excel workbook (RICE_2010_base_000.xlsm) and GAMS code at",
                "* https://williamnordhaus.com/dicerice-models"]
        return {"Python": "\n".join(py) + "\n", "Julia": "\n".join(jl) + "\n", "GAMS": "\n".join(gams) + "\n"}
    if kind == "page":
        py = ["from analytics import page09 as pg", "a = pg.run(policy='policy-a'); b = pg.run(policy='policy-b')",
              "print(pg.scc(2020)['SCC'], pg.scc(2020, params={'emuc': 0.0, 'ptp': 3.0})['SCC'])",
              "mc = pg.monte_carlo(1000); print(mc['SCC'].describe(percentiles=[.05, .5, .95]))"]
        jl = ["using Pkg; Pkg.add([\"Mimi\", \"MimiPAGE2009\"])", "using Mimi, MimiPAGE2009",
              "m = MimiPAGE2009.get_model(); run(m); explore(m)",
              "scc = MimiPAGE2009.compute_scc(m, year = 2020)", "sccs = MimiPAGE2009.compute_scc(m, year = 2020, n = 1000, seed = 1)"]
        return {"Python": "\n".join(py) + "\n", "Julia": "\n".join(jl) + "\n"}
    raise KeyError(kind)


def num_or_nan(v):
    try:
        return float(v)
    except Exception:  # noqa: BLE001
        return np.nan
