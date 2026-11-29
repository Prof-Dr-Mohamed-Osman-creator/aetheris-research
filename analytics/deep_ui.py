"""Forecasting studio — deep learning & foundation models tab (v1.13, Catalogue §3.5)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analytics import charts as ch
from analytics import deep_fcst as D
from analytics import fcst as F
from analytics import reg_report as rp
from analytics import ts_ui as tu
from analytics import v113_report as vr
from core.utils import guard, tr, is_ar, insight, excel_download

PAL = ch.PALETTES["academic"]
_code, _lang = tu._code, tu._lang
tu._AR_COLS.update({"Parameters": "المعلمات", "Setting": "الإعداد", "Value": "القيمة", "Status": "الحالة", "QLIKE": "QLIKE", "MSE": "MSE"})


def _t(pair):
    return pair[1] if is_ar() else pair[0]


def _chart(fig, key, name):
    st.plotly_chart(fig, config=ch.plotly_export_config("png", 3, name), key=key)


def _table(df, digits=4):
    st.dataframe(tu._disp(df).round(digits), width="stretch", hide_index=True)


def _store(key, v, sig):
    st.session_state[f"_v113_{key}"] = (sig, v)


def _load(key, sig):
    v = st.session_state.get(f"_v113_{key}")
    return v[1] if isinstance(v, tuple) and v[0] == sig else None


def _finish(kind, key, sheets, title, tables=(), code_kw=None, meth_kw=None):
    txt, refs = vr.methodology(kind, _lang(), **(meth_kw or {}))
    with st.expander(tr("📝 Methodology paragraph & references", "📝 فقرة المنهجية والمراجع"), expanded=False):
        st.text_area("m", txt, height=170, key=f"{key}_meth", label_visibility="collapsed")
        st.markdown("\n".join(f"- {x}" for x in refs))
    c1, c2 = st.columns(2)
    with c1:
        excel_download({k: v for k, v in sheets.items() if isinstance(v, pd.DataFrame)}, f"{key}.xlsx", key=f"{key}_xl")
    with c2:
        items = [("h", tr("Methodology", "المنهجية")), ("p", txt)] + [("table", t_.round(4).astype(str)) for t_ in tables] + [("bullets", refs)]
        st.download_button(tr("⬇️ Word report", "⬇️ تقرير Word"), rp.to_docx(items, title, is_ar()), f"{key}.docx", key=f"{key}_docx")
    _code(vr.code(kind, **(code_kw or {})), f"{key}_code")


GUIDE = {
    "en": ("**How to choose.** Deep networks need data: with fewer than about 150 observations prefer N-BEATS, N-HiTS, the echo state network "
           "or the hybrid ARIMA–ANN, which train fast and regularise well; recurrent networks (LSTM, GRU) and Transformers (PatchTST, attention "
           "LSTM) pay off on long series with non-linear dynamics; DeepAR gives a full predictive distribution. Always compare with the "
           "statistical benchmarks — on many economic series a well-specified ETS or ARIMA is hard to beat (M4 competition)."),
    "ar": ("**كيف تختار؟** تحتاج الشبكات العميقة إلى بيانات كافية: مع أقل من نحو 150 مشاهدة يُفضّل N-BEATS وN-HiTS وشبكة حالة الصدى والهجين "
           "ARIMA–ANN لأنها سريعة التدريب وجيدة الانتظام؛ أما الشبكات المتكررة (LSTM وGRU) والمحوّلات (PatchTST وLSTM بالانتباه) فتفيد في "
           "السلاسل الطويلة ذات الديناميكيات غير الخطية؛ ويعطي DeepAR توزيعاً تنبؤياً كاملاً. قارن دائماً بالنماذج الإحصائية المرجعية — ففي كثير "
           "من السلاسل الاقتصادية يصعب التفوق على ETS أو ARIMA جيد التوصيف (مسابقة M4)."),
}


def render_deep(df, pick):
    p = pick(df, "dl")
    if p is None:
        return
    s, t, v, h = p
    y = s.y
    ya = y.to_numpy()
    sub = st.tabs([tr("🧠 Deep networks", "🧠 الشبكات العميقة"), tr("🌐 Foundation models", "🌐 النماذج التأسيسية"),
                   tr("🌪️ GARCH–LSTM volatility", "🌪️ تقلب GARCH–LSTM")])
    with sub[0], guard():
        _networks(y, ya, s, t, v, h)
    with sub[1], guard():
        _foundation(y, ya, s, t, v, h)
    with sub[2], guard():
        _garch_lstm(df)


def _networks(y, ya, s, t, v, h):
    mode = st.radio(tr("Mode", "النمط"), ["guided", "expert"], horizontal=True, key="dl_mode",
                    format_func=lambda m: tr("🧭 Guided", "🧭 موجّه") if m == "guided" else tr("🛠️ Expert", "🛠️ خبير"))
    guided = mode == "guided"
    if guided:
        st.info(GUIDE[_lang()])
    n = len(ya)
    rec = ["nbeats", "nhits", "esn", "mlp"] if n < 150 else ["nbeats", "nhits", "lstm", "patchtst"]
    c1, c2 = st.columns([3, 1])
    ks = c1.multiselect(tr("Networks", "الشبكات"), list(D.MODELS), rec, key="dl_k", format_func=lambda k: _t(D.MODELS[k]))
    test = c2.number_input(tr("Hold-out", "العينة المحجوزة"), h, max(h, n // 3), max(h, min(max(h, 12), n // 3)), key="dl_test")
    if guided:
        cfg = dict(D.DEFAULTS, epochs=150, seeds=2)
        lookback = None
        dif = None
        st.caption(tr("Guided settings: lookback = max(2h, 3s), 2 seeds, up to 150 epochs with early stopping, automatic differencing (KPSS).",
                      "إعدادات موجّهة: طول النافذة = max(2h، 3s)، وبذرتان، وحتى 150 حقبة مع التوقف المبكر، وفروق تلقائية (KPSS)."))
    else:
        a, b, c, d_, e = st.columns(5)
        lookback = a.number_input(tr("Lookback L", "طول النافذة L"), 4, 260, int(max(2 * h, min(3 * max(s.s, 1), 36), 8)), key="dl_L")
        hidden = b.select_slider(tr("Hidden units", "الوحدات الخفية"), [8, 16, 32, 64, 128], 32, key="dl_hid")
        layers = c.number_input(tr("Layers", "الطبقات"), 1, 4, 2, key="dl_lay")
        epochs = d_.number_input(tr("Max epochs", "أقصى عدد للحقب"), 10, 1000, 200, 10, key="dl_ep")
        seeds = e.number_input(tr("Ensemble seeds", "بذور المجموعة"), 1, 10, 3, key="dl_seed")
        a, b, c, d_ = st.columns(4)
        lr = a.select_slider(tr("Learning rate", "معدل التعلم"), [1e-4, 3e-4, 1e-3, 3e-3, 1e-2], 3e-3, key="dl_lr")
        batch = b.select_slider(tr("Batch size", "حجم الدفعة"), [16, 32, 64, 128, 256], 64, key="dl_bs")
        pat = c.number_input(tr("Early-stopping patience", "صبر التوقف المبكر"), 5, 200, 25, key="dl_pat")
        dsel = d_.selectbox(tr("Differencing", "الفروق"), ["auto", "yes", "no"], key="dl_dif",
                            format_func=lambda x: {"auto": tr("auto (KPSS)", "تلقائي (KPSS)"), "yes": tr("first differences", "فروق أولى"), "no": tr("levels", "مستويات")}[x])
        dif = None if dsel == "auto" else dsel == "yes"
        cfg = dict(D.DEFAULTS, hidden=int(hidden), layers=int(layers), epochs=int(epochs), seeds=int(seeds), lr=float(lr), batch=int(batch), patience=int(pat))
    from analytics.forecast_ui import _sig
    sig = _sig(("dl", v, s.transform, s.s, h, tuple(ks), int(test), str(cfg), lookback, dif))
    if st.button(tr("▶️ Train and evaluate", "▶️ التدريب والتقييم"), type="primary", key="dl_run") and ks:
        bar = st.progress(0.0)
        tr_, te = ya[:-int(test)], ya[-int(test):]
        acc, out = [], {}
        for i, k in enumerate(ks):
            bar.progress(i / len(ks), text=_t(D.MODELS[k]))
            try:
                ho = D.forecast(tr_, int(test), k, lookback, s.s, dif, cfg)
                out[k] = D.forecast(ya, h, k, lookback, s.s, dif, cfg)
                acc.append({"Model": _t(D.MODELS[k]), "key": k, "Parameters": out[k].info.get("parameters"), **F.accuracy(te, ho.fc.mean, tr_, s.s)})
            except Exception as e:  # noqa: BLE001
                st.warning(f"{_t(D.MODELS[k])}: {e}")
        bench = F.snaive(tr_, int(test), s.s) if s.s > 1 else F.naive(tr_, int(test))
        acc.append({"Model": tr("Seasonal naive (benchmark)", "الساذج الموسمي (مرجعي)") if s.s > 1 else tr("Naive (benchmark)", "الساذج (مرجعي)"),
                    "key": "bench", "Parameters": 0, **F.accuracy(te, bench.mean, tr_, s.s)})
        try:
            et = F.ets(tr_, int(test), s.s)
            acc.append({"Model": "ETS (" + tr("statistical benchmark", "مرجع إحصائي") + ")", "key": "ets", "Parameters": np.nan, **F.accuracy(te, et.mean, tr_, s.s)})
        except Exception:  # noqa: BLE001
            pass
        bar.empty()
        _store("dl", (out, pd.DataFrame(acc)), sig)
    res = _load("dl", sig)
    if res is None:
        st.caption(tr("Training runs on the server's CPU: recurrent networks and DeepAR take from several seconds to about a minute each.",
                      "يجري التدريب على معالج الخادم: تستغرق الشبكات المتكررة وDeepAR من ثوانٍ إلى نحو دقيقة لكل منها."))
        return
    out, acc = res
    acc = acc.sort_values("MASE")
    st.markdown("**" + tr("Hold-out accuracy (journal table)", "دقة العينة المحجوزة (جدول المجلات)") + "**")
    _table(acc.drop(columns=["key"]), 4)
    best = acc.iloc[0]
    bench = acc[acc["key"] == "bench"]
    bm = float(bench["MASE"].iloc[0]) if len(bench) else np.nan
    gain = 100 * (1 - best.MASE / bm) if np.isfinite(bm) and bm > 0 else np.nan
    if best.key in out:
        insight(tr(f"Most accurate on the hold-out: <b>{best.Model}</b> (MASE = {best.MASE:.3f}, {gain:.0f}% below the naive benchmark). "
                   "A MASE below 1 means the model beats the in-sample naive forecast; differences of a few percent between networks are within "
                   "the noise of random initialisation — prefer the simpler model when they are close.",
                   f"الأدق على العينة المحجوزة: <b>{best.Model}</b> (MASE = {best.MASE:.3f}، أقل من النموذج الساذج بنسبة {gain:.0f}%). "
                   "وقيمة MASE أقل من 1 تعني أن النموذج يتفوق على التنبؤ الساذج داخل العينة؛ والفروق التي لا تتجاوز بضعة في المئة بين الشبكات "
                   "تقع ضمن ضوضاء البدء العشوائي — ففضّل النموذج الأبسط عند التقارب."))
    else:
        insight(tr(f"No network beat <b>{best.Model}</b> on the hold-out. This is common for short or smooth economic series: report the "
                   "statistical model and the networks as robustness checks.",
                   f"لم تتفوق أي شبكة على <b>{best.Model}</b> في العينة المحجوزة. وهذا شائع في السلاسل الاقتصادية القصيرة أو الملساء: "
                   "اعرض النموذج الإحصائي واجعل الشبكات اختبارات متانة."))
    order = [k for k in acc["key"] if k in out]
    from analytics.forecast_ui import fan_chart, forecast_table
    fan_chart(y, [out[k].fc for k in order], h, "dl_fan", "deep_forecasts", title_y=s.name)
    forecast_table(y, [out[k].fc for k in order], h, "dl", s.transform == "log")
    sel = st.selectbox(tr("Inspect a network", "افحص شبكة"), order, key="dl_sel", format_func=lambda k: _t(D.MODELS[k]))
    f = out[sel]
    c1, c2 = st.columns(2)
    with c1:
        if f.history:
            fig = go.Figure()
            for j, hh in enumerate(f.history):
                if "train" in hh:
                    fig.add_trace(go.Scatter(y=hh["train"], name=tr(f"train (seed {j + 1})", f"التدريب (بذرة {j + 1})"), line=dict(color=PAL[0], width=1.4)))
                    fig.add_trace(go.Scatter(y=hh["validation"], name=tr(f"validation (seed {j + 1})", f"التحقق (بذرة {j + 1})"), line=dict(color=PAL[1], width=1.4, dash="dot")))
            ch.style_academic(fig, height=320, x_title=tr("Epoch", "الحقبة"), y_title="MSE", legend="bottom", rtl=is_ar())
            fig.update_yaxes(type="log")
            _chart(fig, "dl_loss", "learning_curves")
            st.caption(tr("Learning curves: the validation loss should flatten; a widening gap means over-fitting (early stopping keeps the best epoch).",
                          "منحنيات التعلم: يجب أن يستقر خطأ التحقق؛ واتساع الفجوة يعني فرط التوفيق (ويحتفظ التوقف المبكر بأفضل حقبة)."))
    with c2:
        E = f.info.get("validation errors")
        if E is not None and len(E):
            fig = go.Figure(go.Box(y=E.ravel(), x=np.repeat(np.arange(1, E.shape[1] + 1), E.shape[0]) if E.ndim == 2 else None, marker_color=PAL[2]))
            if E.ndim == 2:
                fig = go.Figure([go.Box(y=E[:, j], name=str(j + 1), marker_color=PAL[2], showlegend=False) for j in range(E.shape[1])])
            ch.style_academic(fig, height=320, x_title=tr("Horizon", "الأفق"), y_title=tr("Validation error", "خطأ التحقق"), legend="none", rtl=is_ar())
            _chart(fig, "dl_err", "validation_errors")
            st.caption(tr("Conformal intervals are the quantiles of these absolute errors at each horizon.", "الفترات المطابقة هي كميات القيم المطلقة لهذه الأخطاء عند كل أفق."))
    if sel == "nbeats_i" and f.info.get("components"):
        comp = f.info["components"]
        fidx = F.future_index(y.index, h)
        fig = go.Figure([go.Scatter(x=fidx, y=comp["trend"], name=tr("Trend stack", "مكدس الاتجاه"), line=dict(color=PAL[0], width=2.4)),
                         go.Scatter(x=fidx, y=comp["seasonality"], name=tr("Seasonality stack", "مكدس الموسمية"), line=dict(color=PAL[1], width=2.4))])
        ch.style_academic(fig, height=320, legend="bottom", rtl=is_ar())
        _chart(fig, "dl_nbi", "nbeats_components")
        st.caption(tr("Interpretable N-BEATS: the forecast (in the model's scale) is the sum of a polynomial trend and a Fourier seasonal part.",
                      "N-BEATS القابل للتفسير: التنبؤ (بمقياس النموذج) هو مجموع اتجاه متعدد الحدود وجزء موسمي فورييه."))
    if sel in ("patchtst", "tft") and f.info.get("attention") is not None:
        A = np.asarray(f.info["attention"])[0]
        fig = go.Figure(go.Heatmap(z=A, colorscale="Blues"))
        ch.style_academic(fig, height=340, x_title=tr("Key position", "موضع المفتاح"), y_title=tr("Query position", "موضع الاستعلام"), legend="none", rtl=is_ar())
        _chart(fig, "dl_att", "attention_map")
        st.caption(tr("Self-attention weights of the last layer (averaged over heads) for the final input window: bright cells show which past patches/steps the model looks at.",
                      "أوزان الانتباه الذاتي للطبقة الأخيرة (متوسط الرؤوس) لنافذة المدخلات الأخيرة: الخلايا الساطعة تبيّن الرقع أو الخطوات السابقة التي يركّز عليها النموذج."))
    info = {k: (str(v) if not isinstance(v, (int, float, str)) else v) for k, v in f.info.items() if k not in ("validation errors", "components", "attention")}
    st.markdown("**" + tr("Network specification", "مواصفات الشبكة") + "**")
    _table(pd.DataFrame({"Setting": list(info), "Value": [str(x) for x in info.values()]}), 4)
    # policy / decision simulation: what-if shock to the last observation
    with st.expander(tr("🎯 Decision-maker simulation: what if the latest value were different?", "🎯 محاكاة لصانع القرار: ماذا لو اختلفت آخر قيمة؟"), expanded=False):
        shock = st.slider(tr("Shock to the last observation (%)", "صدمة لآخر مشاهدة (%)"), -30, 30, 10, 1, key="dl_shock")
        if st.button(tr("Re-forecast with the shock", "أعد التنبؤ بالصدمة"), key="dl_shock_go"):
            ys = ya.copy()
            ys[-1] *= 1 + shock / 100
            g = D.forecast(ys, h, sel, f.info.get("lookback"), s.s, f.info.get("differenced"), dict(D.DEFAULTS, seeds=1, epochs=120))
            dif_ = g.fc.mean - f.fc.mean
            fidx = F.future_index(y.index, h)
            fig = go.Figure([go.Scatter(x=fidx, y=f.fc.mean, name=tr("Baseline", "الأساس"), line=dict(color=PAL[0], width=2.2)),
                             go.Scatter(x=fidx, y=g.fc.mean, name=tr("With shock", "مع الصدمة"), line=dict(color=PAL[1], width=2.2, dash="dot"))])
            ch.style_academic(fig, height=320, legend="bottom", rtl=is_ar())
            _chart(fig, "dl_shock_fig", "shock_response")
            insight(tr(f"A {shock:+d}% shock to the latest observation shifts the forecast by {dif_[0]:+.3g} at h = 1 and {dif_[-1]:+.3g} at h = {h}: "
                       "a fading response means the network treats shocks as temporary; a persistent one means it extrapolates them.",
                       f"صدمة بنسبة {shock:+d}% لآخر مشاهدة تغيّر التنبؤ بمقدار {dif_[0]:+.3g} عند h = 1 و{dif_[-1]:+.3g} عند h = {h}: "
                       "فإن تلاشى الأثر فالشبكة تعامل الصدمات كمؤقتة، وإن استمر فهي تمدّها إلى المستقبل."))
    sheets = {"Hold-out accuracy": acc.drop(columns=["key"])} | {k[:28]: out[k].fc.frame(F.future_index(y.index, h)) for k in order}
    _finish("deep", "dl", sheets, tr("Deep-learning forecasts", "تنبؤات التعلم العميق"), [acc.drop(columns=["key"])],
            dict(h=h, lookback=f.info.get("lookback", 24), y=v, time=t), dict(models=order, h=h, lookback=f.info.get("lookback", 24), seeds=f.info.get("seeds", 3)))


@st.cache_resource(show_spinner=False, max_entries=1)
def _fm_cached(kind: str, size: str):
    return D._fm_model(kind, size)


SIZES = {"tiny": "tiny (9M, ≈35 MB)", "mini": "mini (21M, ≈85 MB)", "small": "small (48M, ≈190 MB)", "base": "base (205M, ≈800 MB)"}


def _foundation(y, ya, s, t, v, h):
    st.markdown(tr("Foundation models are pre-trained on billions of time points and forecast **zero-shot**, without training on your data. "
                   "Chronos-Bolt and TimesFM 2.5 run here in NumPy with their **official weights**, downloaded once from Hugging Face "
                   "(the platform's implementation reproduces the official PyTorch code exactly).",
                   "النماذج التأسيسية مُدرَّبة مسبقاً على مليارات النقاط الزمنية وتتنبأ **دون تدريب** على بياناتك. ويعمل Chronos-Bolt وTimesFM 2.5 هنا "
                   "بمكتبة NumPy وبأوزانهما **الرسمية** التي تُحمَّل مرة واحدة من Hugging Face (ويطابق تنفيذ المنصة كودهما الرسمي في PyTorch تماماً)."))
    c1, c2, c3 = st.columns([2, 1.3, 1.5])
    ks = c1.multiselect(tr("Models", "النماذج"), list(D.FOUNDATION), ["chronos"], key="fm2_k", format_func=lambda k: _t(D.FOUNDATION[k]))
    size = c2.selectbox(tr("Chronos-Bolt size", "حجم Chronos-Bolt"), list(SIZES), 2, key="fm2_size", format_func=lambda k: SIZES[k])
    key = c3.text_input(tr("Nixtla API key (TimeGPT)", "مفتاح Nixtla (TimeGPT)"), type="password", key="fm2_key") if "timegpt" in ks else ""
    if "timesfm" in ks:
        st.caption(tr("TimesFM 2.5 (200M parameters) downloads about 900 MB the first time and needs about 0.6 GB of memory; on the free hosting tier "
                      "prefer Chronos-Bolt small.",
                      "يحمّل TimesFM 2.5 (200 مليون معلمة) نحو 900 ميجابايت في المرة الأولى ويحتاج نحو 0.6 جيجابايت من الذاكرة؛ وعلى الاستضافة المجانية "
                      "يُفضَّل Chronos-Bolt small."))
    test = st.number_input(tr("Hold-out", "العينة المحجوزة"), h, max(h, len(ya) // 3), max(h, min(max(h, 12), len(ya) // 3)), key="fm2_test")
    if st.button(tr("▶️ Forecast zero-shot", "▶️ تنبؤ دون تدريب"), type="primary", key="fm2_run") and ks:
        out, acc = {}, []
        tr_, te = ya[:-int(test)], ya[-int(test):]
        dates = y.index if isinstance(y.index, pd.DatetimeIndex) else None
        for k in ks:
            try:
                if k == "timegpt":
                    if not key:
                        st.warning(tr("Enter your Nixtla key for TimeGPT.", "أدخل مفتاح Nixtla لاستخدام TimeGPT."))
                        continue
                    fn = lambda yy, hh: D.timegpt_forecast(yy, hh, key, None if dates is None else dates[:len(yy)])  # noqa: E731
                else:
                    with st.spinner(tr(f"Loading {_t(D.FOUNDATION[k])} weights (first time only)…", f"تحميل أوزان {_t(D.FOUNDATION[k])} (أول مرة فقط)…")):
                        m = _fm_cached(k, size if k == "chronos" else "200m")
                    fn = ((lambda yy, hh, m=m: D.chronos_forecast(yy, hh, size, model=m)) if k == "chronos"
                          else (lambda yy, hh, m=m: D.timesfm_forecast(yy, hh, model=m)))
                ho = fn(tr_, int(test))
                out[k] = fn(ya, h)
                acc.append({"Model": _t(D.FOUNDATION[k]), **F.accuracy(te, ho.mean, tr_, s.s)})
            except Exception as e:  # noqa: BLE001
                st.warning(f"{_t(D.FOUNDATION[k])}: {e}")
        if out:
            sn = F.snaive(tr_, int(test), s.s) if s.s > 1 else F.naive(tr_, int(test))
            acc.append({"Model": tr("Naive benchmark", "المرجع الساذج"), **F.accuracy(te, sn.mean, tr_, s.s)})
            try:
                et = F.ets(tr_, int(test), s.s)
                acc.append({"Model": "ETS (" + tr("statistical benchmark", "مرجع إحصائي") + ")", **F.accuracy(te, et.mean, tr_, s.s)})
            except Exception:  # noqa: BLE001
                pass
            st.session_state["_v113_fm2"] = (out, pd.DataFrame(acc))
    res = st.session_state.get("_v113_fm2")
    if not res:
        return
    out, acc = res
    acc = acc.sort_values("MASE")
    _table(acc, 4)
    best = acc.iloc[0]
    insight(tr(f"Zero-shot, the most accurate on the hold-out is <b>{best.Model}</b> (MASE = {best.MASE:.3f}). Foundation models need no training "
               "and are strong on short or noisy series; on long economic series with a stable structure, a tuned statistical model often matches them.",
               f"دون أي تدريب، الأدق على العينة المحجوزة هو <b>{best.Model}</b> (MASE = {best.MASE:.3f}). ولا تحتاج النماذج التأسيسية إلى تدريب وتتميز "
               "في السلاسل القصيرة أو كثيرة الضوضاء؛ أما في السلاسل الاقتصادية الطويلة ذات البنية المستقرة فكثيراً ما يضاهيها نموذج إحصائي جيد."))
    from analytics.forecast_ui import fan_chart, forecast_table
    fan_chart(y, list(out.values()), h, "fm2_fan", "foundation_forecasts", title_y=s.name)
    forecast_table(y, list(out.values()), h, "fm2", s.transform == "log")
    _finish("foundation", "fm2", {"Accuracy": acc} | {k: f.frame(F.future_index(y.index, h)) for k, f in out.items()},
            tr("Foundation-model forecasts", "تنبؤات النماذج التأسيسية"), [acc], dict(h=h, y=v))


def _garch_lstm(df):
    from analytics import descriptive as ds
    num = ds.numeric_columns(df)
    if not num:
        return
    st.caption(tr("Load daily returns (e.g. the demo 'Daily returns & realized variance') and pick the return column.",
                  "حمّل عوائد يومية (مثل البيانات التجريبية «عوائد يومية وتباين محقق») واختر عمود العائد."))
    c1, c2, c3 = st.columns(3)
    pref = [c for c in num if "ret" in c.lower() or c.lower() in ("r", "return")] or num
    r = c1.selectbox(tr("Returns", "العوائد"), pref + [c for c in num if c not in pref], key="gl_r")
    test = c2.number_input(tr("Out-of-sample days", "أيام خارج العينة"), 50, 2000, 250, 50, key="gl_test")
    L = c3.number_input(tr("Lookback (days)", "طول النافذة (أيام)"), 5, 66, 22, key="gl_L")
    if st.button(tr("▶️ Train GARCH–LSTM", "▶️ تدريب GARCH–LSTM"), type="primary", key="gl_run"):
        x = pd.to_numeric(df[r], errors="coerce").dropna().to_numpy()
        if len(x) < int(test) + 300:
            st.error(tr("Need at least 300 observations before the out-of-sample period.", "يلزم 300 مشاهدة على الأقل قبل فترة خارج العينة."))
            return
        with st.spinner(tr("Training…", "جارٍ التدريب…")):
            st.session_state["_v113_gl"] = D.garch_lstm(x, lookback=int(L), test=int(test), cfg=dict(D.DEFAULTS, hidden=16))
    res = st.session_state.get("_v113_gl")
    if not res:
        return
    tab = pd.DataFrame({"Model": list(res["QLIKE"]), "QLIKE": list(res["QLIKE"].values()), "MSE": list(res["MSE"].values())})
    _table(tab, 5)
    better = tab.sort_values("QLIKE").iloc[0]["Model"]
    insight(tr(f"Out of sample, <b>{better}</b> has the lower QLIKE loss (QLIKE is robust to noise in the squared-return proxy, Patton 2011).",
               f"خارج العينة، الخسارة QLIKE أقل لدى <b>{better}</b> (وQLIKE متينة أمام ضوضاء مربعات العوائد كمقياس للتقلب، Patton 2011)."))
    fig = go.Figure([go.Scatter(y=np.sqrt(res["actual (r²)"]), name="|r|", line=dict(color="#bbb", width=1)),
                     go.Scatter(y=np.sqrt(res["variance (GARCH)"]), name="GARCH(1,1)", line=dict(color=PAL[0], width=1.8)),
                     go.Scatter(y=np.sqrt(res["variance (LSTM)"]), name="GARCH–LSTM", line=dict(color=PAL[1], width=1.8))])
    ch.style_academic(fig, height=360, y_title=tr("Volatility", "التقلب"), legend="bottom", rtl=is_ar())
    _chart(fig, "gl_fig", "garch_lstm")
    _finish("garch_lstm", "gl", {"Loss": tab, "Paths": pd.DataFrame({k: v for k, v in res.items() if isinstance(v, np.ndarray)})},
            "GARCH–LSTM", [tab], dict(y=r))
