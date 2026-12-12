# ==========================================
# Aetheris Research - Index Numbers & Deflation (UI) — v2.2, Catalogue §7
# ==========================================
"""The index-number wing. Prices and quantities are typed or loaded; nothing else is needed."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analytics import charts as ch
from analytics import indexnum as ix
from analytics import indexnum_report as ixr
from analytics import reg_report as rp
from analytics.doe_ui import PAL, _chart, _lang, _table
from core.utils import excel_download, guard, insight, is_ar, tr


def _flat(t):
    out = pd.DataFrame(t).copy()
    if not isinstance(out.index, pd.RangeIndex):
        out = out.reset_index()
    for c in out.columns:
        if out[c].map(lambda v: isinstance(v, (list, tuple, np.ndarray, dict))).any():
            out[c] = out[c].map(lambda v: ", ".join(map(str, np.ravel(v)))
                                if isinstance(v, (list, tuple, np.ndarray)) else str(v))
    for c in out.select_dtypes("number").columns:
        out[c] = out[c].astype(float).round(6)
    return out


def _teach(heading: str, body: str):
    st.info(f"**{heading}**\n\n{body}")


def _notes(items):
    for n in items:
        st.info(n)
    return " ".join(items)


def _methodology(topic, **kw):
    kw.pop("tag", "")
    meth, refs = ixr.methodology(topic, _lang(), **kw)
    with st.expander(tr("📝 Methodology paragraph & references", "📝 فقرة المنهجية والمراجع")):
        st.markdown(meth)
        st.markdown("**" + tr("References", "المراجع") + "**")
        for r in refs:
            st.markdown(f"- {r}")
    return meth, refs


def _codes(topic, key):
    with st.expander(tr("💻 Reproduction code", "💻 كود إعادة الإنتاج")):
        bank = ixr.code(topic)
        for tab, (lang, src) in zip(st.tabs(list(bank)), bank.items()):
            with tab:
                st.code(src, language={"Python": "python", "R": "r",
                                       "Stata": "stata"}.get(lang, "text"))


def _exports(sheets: dict, fname: str, key: str, meth: str, refs: list, interp: str,
             title: str):
    c1, c2 = st.columns(2)
    with c1:
        excel_download({k: _flat(v) for k, v in sheets.items()}, f"{fname}.xlsx",
                       key=f"{key}_xl")
    with c2:
        sec = [("h", tr("Methodology", "المنهجية")), ("p", meth)]
        for nm, t in sheets.items():
            sec += [("h", nm), ("table", _flat(t))]
        sec += [("h", tr("Interpretation", "التفسير")),
                ("bullets", [x.strip() for x in interp.split(". ") if x.strip()]),
                ("h", tr("References", "المراجع")), ("bullets", list(refs))]
        st.download_button(tr("⬇️ Word report", "⬇️ تقرير Word"),
                           rp.to_docx(sec, title, is_ar()), f"{fname}.docx", key=f"{key}_doc")


# ==========================================================
# the data editors
# ==========================================================
def _pq_editor(key: str, kind: str = "basket"):
    """Prices and quantities as two editable grids: periods down, goods across."""
    d = ix.demo(kind)
    st.caption(tr(f"Default data: {d['label']}. Edit either grid directly.",
                  f"البيانات الافتراضية: {d['label']}. حرّر أيّ الشبكتين مباشرةً."))
    if f"{key}_p" not in st.session_state or st.session_state.get(f"{key}_kind") != kind:
        st.session_state[f"{key}_kind"] = kind
        st.session_state[f"{key}_p"] = pd.DataFrame(
            d["prices"], columns=d["goods"],
            index=[f"{tr('period', 'فترة')} {i}" for i in range(d["prices"].shape[0])])
        st.session_state[f"{key}_q"] = pd.DataFrame(
            d["quantities"], columns=d["goods"],
            index=[f"{tr('period', 'فترة')} {i}" for i in range(d["prices"].shape[0])])
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**" + tr("Prices", "الأسعار") + "**")
        P = st.data_editor(st.session_state[f"{key}_p"], key=f"{key}_ep",
                           use_container_width=True)
    with c2:
        st.markdown("**" + tr("Quantities", "الكمّيات") + "**")
        Q = st.data_editor(st.session_state[f"{key}_q"], key=f"{key}_eq",
                           use_container_width=True)
    P = pd.DataFrame(P).apply(pd.to_numeric, errors="coerce").fillna(0.0)
    Q = pd.DataFrame(Q).apply(pd.to_numeric, errors="coerce").fillna(0.0)
    goods = [str(c) for c in P.columns]
    return P.to_numpy(float), Q.to_numpy(float), goods


def _period_pick(key: str, T: int):
    c1, c2 = st.columns(2)
    a = c1.selectbox(tr("Base period", "فترة الأساس"), list(range(T)), index=0,
                     key=f"{key}_a")
    rest = [t for t in range(T) if t != a]
    b = c2.selectbox(tr("Comparison period", "فترة المقارنة"), rest,
                     index=min(len(rest) - 1, 0), key=f"{key}_b")
    return int(a), int(b)


# ==========================================================
# the wing
# ==========================================================
def render_indices():
    st.caption("📊 " + tr(
        "An index number compresses many prices into one, and the compression is never neutral. "
        "Fisher proved no formula can satisfy every property a reasonable index ought to have — "
        "so choosing an index is choosing which axiom to give up, and the honest presentation "
        "of one is the formula together with the test it fails.",
        "الرقم القياسي يضغط أسعاراً كثيرةً في رقمٍ واحد، والضغط ليس محايداً أبداً. وقد أثبت "
        "فيشر أنه لا صيغة تُحقّق كل خاصّيةٍ ينبغي أن يُحقّقها رقمٌ قياسيٌّ معقول — فاختيار "
        "الرقم هو اختيار البديهية التي نتخلّى عنها، والعرض الأمين له هو الصيغة مع الاختبار "
        "الذي تُخفقه."))
    guided = st.toggle(tr("🎓 Guided mode", "🎓 الوضع المُرشِد"), value=True, key="ix_mode")
    tabs = st.tabs([tr("🧮 The formulas", "🧮 الصيغ"),
                    tr("⚖️ Fisher's tests", "⚖️ اختبارات فيشر"),
                    tr("🔗 Series & chain drift", "🔗 السلاسل وانحراف التسلسل"),
                    tr("💱 Deflating & rebasing", "💱 التحويل وتغيير الأساس"),
                    tr("🥧 Who made the inflation", "🥧 من صنع التضخّم")])
    for tab, fn in zip(tabs, (_tab_formulas, _tab_axioms, _tab_series, _tab_deflate,
                              _tab_contrib)):
        with tab:
            with guard():
                fn(guided)


# ---------------------------------------------------------------- the formulas
def _tab_formulas(guided):
    if guided:
        _teach(tr("Laspeyres over-states, Paasche under-states, and the gap is the substitution",
                  "لاسبير يُبالِغ وباشي يُقلّل، والفارق بينهما هو الاستبدال"),
               tr("The weighted formulas differ only in which basket they price. Laspeyres "
                  "prices the base-period basket, so it is frozen before buyers substituted "
                  "away from what had become dear, and it over-states inflation. Paasche prices "
                  "the current basket and under-states it by the mirror of the same argument. "
                  "The gap between them — the Laspeyres-Paasche spread — is a practical measure "
                  "of how much substitution took place.\n\nLaspeyres is nonetheless what most "
                  "statistical offices publish, for a practical reason rather than a "
                  "theoretical one: it needs only base-period quantities, so it can be computed "
                  "as soon as the month's prices are collected, while Paasche needs current "
                  "quantities that arrive months or years late. What gets published is "
                  "constrained by what is available.\n\nThe three elementary formulas use no "
                  "quantities at all, which is the situation at the lowest level of a real "
                  "consumer price index where expenditure weights do not exist. One of them, "
                  "Dutot, has a defect that the next tab makes visible.",
                  "الصيغ الموزونة لا تختلف إلا في السلّة التي تُسعّرها. فلاسبير يُسعّر سلّة "
                  "سنة الأساس، أي أنها مُجمَّدةٌ قبل أن يستبدل المستهلك ما غلا، فيُبالِغ في "
                  "التضخّم. وباشي يُسعّر السلّة الجارية فيُقلّله بمرآة الحجّة نفسها. والفارق "
                  "بينهما — «فجوة لاسبير-باشي» — مقياسٌ عملي لحجم الاستبدال الذي جرى.\n\nومع "
                  "ذلك فلاسبير هو ما تنشره معظم أجهزة الإحصاء، لسببٍ عمليٍّ لا نظري: لا يحتاج "
                  "إلا كمّيات سنة الأساس فيُحسَب بمجرّد جمع أسعار الشهر، بينما يحتاج باشي "
                  "كمّياتٍ جارية تصل متأخّرةً بأشهر أو سنوات. فما يُنشَر مُقيَّدٌ بما "
                  "يُتاح.\n\nوالصيغ الأوّلية الثلاث لا تستخدم كمّياتٍ أصلاً، وهو حال المستوى "
                  "الأدنى من أيّ رقمٍ قياسيٍّ حقيقي للمستهلك حيث لا توجد أوزان إنفاق. وإحداها، "
                  "دوتو، فيها عيبٌ يُظهره التبويب التالي."))
    P, Q, goods = _pq_editor("ix_f", "basket")
    if P.shape[0] < 2:
        st.warning(tr("At least two periods are needed.", "تُلزَم فترتان على الأقل."))
        return
    a, b = _period_pick("ix_f", P.shape[0])
    rows = []
    for f in ix.FORMULAS:
        try:
            p = ix.price_index(P[a], Q[a], P[b], Q[b], f)
            q = ix.quantity_index(P[a], Q[a], P[b], Q[b], f)
        except ValueError as e:
            rows.append({"formula": f, "note": str(e)[:60]})
            continue
        rows.append({"formula": f, "price index": p, "price index (×100)": 100 * p,
                     "quantity index": q, "price × quantity": p * q,
                     "family": "elementary" if f in ix.ELEMENTARY else "weighted"})
    t = pd.DataFrame(rows)
    V = ix.value_index(P[a], Q[a], P[b], Q[b])
    L = ix.price_index(P[a], Q[a], P[b], Q[b], "laspeyres")
    Pa = ix.price_index(P[a], Q[a], P[b], Q[b], "paasche")
    F = ix.price_index(P[a], Q[a], P[b], Q[b], "fisher")
    T = ix.price_index(P[a], Q[a], P[b], Q[b], "tornqvist")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(tr("Laspeyres", "لاسبير"), f"{100 * L:,.2f}",
              delta=tr("base basket", "سلّة الأساس"), delta_color="off")
    m2.metric(tr("Paasche", "باشي"), f"{100 * Pa:,.2f}",
              delta=tr("current basket", "السلّة الجارية"), delta_color="off")
    m3.metric(tr("Fisher", "فيشر"), f"{100 * F:,.2f}",
              delta=tr("geometric mean of the two", "الوسط الهندسي بينهما"), delta_color="off")
    m4.metric(tr("Laspeyres − Paasche", "لاسبير − باشي"), f"{L - Pa:+.6f}",
              delta=tr("the substitution gap", "فجوة الاستبدال"),
              delta_color="off" if L >= Pa else "inverse")
    _formula_chart(t)
    _table(_flat(t))
    bk = None
    try:
        bk = ix.bortkiewicz(P[a], Q[a], P[b], Q[b])
    except ValueError:
        pass
    if bk:
        st.markdown("#### " + tr("Why the two differ, exactly",
                                 "لماذا يختلفان، بالضبط"))
        b1, b2, b3 = st.columns(3)
        b1.metric(tr("Paasche ÷ Laspeyres", "باشي ÷ لاسبير"),
                  f"{bk['paasche / laspeyres']:.6f}")
        b2.metric(tr("Bortkiewicz predicts", "تتنبّأ متطابقة بورتكيفيتش"),
                  f"{bk['predicted']:.6f}",
                  delta=f"{tr('gap', 'الفجوة')} {bk['identity gap']:.1e}", delta_color="off")
        b3.metric(tr("Covariance of relatives", "تغاير النسب"), f"{bk['covariance']:+.6f}",
                  delta=tr("substitution" if bk["covariance"] < 0 else "the reverse",
                           "استبدال" if bk["covariance"] < 0 else "العكس"),
                  delta_color="off")
    note = _notes(([] if not bk else list(bk["note"])) + [
        tr(f"Laspeyres reads {100 * L:,.2f} and Paasche {100 * Pa:,.2f} (base = 100), a spread "
           f"of {L - Pa:+.6f}. "
           + ("Laspeyres exceeds Paasche, as it does whenever quantities respond to prices in "
              "the usual direction: the base basket over-weights what has become dear."
              if L >= Pa else
              "**Paasche exceeds Laspeyres here**, which is the reverse of the usual pattern "
              "and means quantities moved *towards* the goods that became dearer. That happens "
              "with complements, with a supply shock, or when the quantity data is wrong — it "
              "is worth checking before reporting."),
           f"لاسبير {100 * L:,.2f} وباشي {100 * Pa:,.2f} (الأساس = 100)، بفارق "
           f"{L - Pa:+.6f}. "
           + ("ولاسبير أكبر، كما يكون متى استجابت الكمّيات للأسعار بالاتجاه المعتاد: فسلّة "
              "الأساس تُثقِل ما غلا."
              if L >= Pa else
              "و**باشي أكبر من لاسبير هنا**، وهو عكس النمط المعتاد ويعني أن الكمّيات تحرّكت "
              "**نحو** ما غلا. ويحدث ذلك مع المُكمِّلات أو عند صدمة عرضٍ أو حين تكون بيانات "
              "الكمّيات خاطئة — ويستحقّ الفحص قبل الإبلاغ.")),
        tr(f"The value ratio is {V:.6f}. Fisher's price index times its quantity index "
           f"reproduces it to {abs(F * ix.quantity_index(P[a], Q[a], P[b], Q[b], 'fisher') - V):.2e}, "
           f"while Laspeyres' product misses it by "
           f"{abs(L * ix.quantity_index(P[a], Q[a], P[b], Q[b], 'laspeyres') - V):.6f}. The "
           f"next tab makes that a formal test.",
           f"ونسبة القيمة {V:.6f}. وجداء رقم فيشر للسعر في رقمه للكمّية يُعيد إنتاجها إلى "
           f"{abs(F * ix.quantity_index(P[a], Q[a], P[b], Q[b], 'fisher') - V):.2e}، بينما "
           f"يُخطئها جداء لاسبير بـ"
           f"{abs(L * ix.quantity_index(P[a], Q[a], P[b], Q[b], 'laspeyres') - V):.6f}. "
           f"والتبويب التالي يُحوّل ذلك إلى اختبارٍ صريح."),
        tr("Törnqvist and Fisher are superlative: each is a second-order approximation to any "
           "homothetic preference structure, so neither assumes a particular elasticity of "
           "substitution — unlike Laspeyres, which assumes zero, or geometric Laspeyres, which "
           "assumes one.",
           "وتورنكفيست وفيشر تفوُّقيان: كلٌّ منهما تقريبٌ من الرتبة الثانية لأيّ دالّة تفضيلٍ "
           "متجانسة، فلا يفترضان مرونة إحلالٍ بعينها — بخلاف لاسبير الذي يفترضها صفراً "
           "وجيومتري-لاسبير الذي يفترضها واحداً."),
    ])
    insight(note)
    meth, refs = _methodology("formulas", goods=len(goods), laspeyres=L, paasche=Pa,
                              fisher=F, tornqvist=T, value=V, spread=L - Pa)
    _codes("formulas", "ix_f")
    _exports({tr("indices", "الأرقام"): t}, "index_formulas", "ix_f", meth, refs, note,
             tr("Price and quantity indices", "الأرقام القياسية للأسعار والكمّيات"))


def _formula_chart(t):
    d = t.dropna(subset=["price index"]).sort_values("price index")
    fig = go.Figure()
    for fam, col in (("weighted", PAL[0]), ("elementary", PAL[3])):
        sl = d[d["family"] == fam]
        fig.add_bar(y=sl["formula"].astype(str), x=100 * sl["price index"].astype(float),
                    orientation="h", marker_color=col,
                    name=tr(fam, "موزونة" if fam == "weighted" else "أوّلية"))
    for f, dash in (("laspeyres", "dot"), ("paasche", "dot")):
        row = d[d["formula"] == f]
        if len(row):
            fig.add_vline(x=100 * float(row["price index"].iloc[0]), line_dash=dash,
                          line_color="grey")
    ch.style_academic(fig, tr("Every formula on the same data — the spread between them is the "
                              "choice you are making",
                              "كل الصيغ على البيانات نفسها — والمدى بينها هو الاختيار الذي "
                              "تتّخذه"),
                      x_title=tr("price index (base = 100)", "الرقم القياسي (الأساس = 100)"),
                      rtl=is_ar())
    _chart(fig, "ix_f_fig", "index_formulas")


# ---------------------------------------------------------------- Fisher's tests
def _tab_axioms(guided):
    if guided:
        _teach(tr("No formula passes all of them — that is a theorem, not a gap in the table",
                  "لا صيغة تجتازها كلّها — وهذه مبرهنة لا فراغٌ في الجدول"),
               tr("Fisher set out the properties a reasonable index ought to have, and then it "
                  "was proved they are mutually inconsistent. So the table below is not a "
                  "league table with a winner: it is a menu of which axiom you are giving "
                  "up.\n\nThree of the failures matter in practice. **Time reversal** fails for "
                  "Laspeyres, which means the index forward and the index back are not "
                  "reciprocals — and Laspeyres is what most offices publish. **Factor "
                  "reversal**, the product test, fails for everything except Fisher and "
                  "Sato-Vartia, and it is the test that matters whenever an index is used to "
                  "split a change in spending into 'prices rose' and 'volumes grew' — which is "
                  "what a national accounts deflator does. **Commensurability** fails for "
                  "Dutot: requoting a good in tonnes instead of kilograms changes its index. "
                  "That sounds impossible until you watch it happen in the table, and it is why "
                  "the elementary level of a modern consumer price index uses Jevons.",
                  "وضع فيشر الخصائص التي ينبغي أن يُحقّقها رقمٌ قياسيٌّ معقول، ثم ثبُت أنها "
                  "متناقضةٌ فيما بينها. فالجدول أدناه ليس ترتيباً له فائز: بل قائمةٌ بالبديهية "
                  "التي تتخلّى عنها.\n\nوثلاثة من الإخفاقات تَهمّ عملياً. **انعكاس الزمن** "
                  "يُخفقه لاسبير، أي أن الرقم ذهاباً والرقم عودةً ليسا مقلوبين — ولاسبير هو ما "
                  "تنشره معظم الأجهزة. و**انعكاس العامل**، أي اختبار المُنتَج، يُخفقه كل شيءٍ "
                  "إلا فيشر وساتو-فارتيا، وهو الاختبار الحاسم متى استُخدم الرقم لتفكيك تغيُّر "
                  "الإنفاق إلى «الأسعار ارتفعت» و«الكمّيات نمت» — أي ما يفعله مُخفِّض الحسابات "
                  "القومية. و**التكافؤ القياسي** يُخفقه دوتو: فإعادة تسعير سلعةٍ بالأطنان بدل "
                  "الكيلوغرامات تُغيّر رقمه. ويبدو ذلك مستحيلاً حتى تراه يحدث في الجدول، وهو "
                  "سبب استخدام جيفونز في المستوى الأوّلي من أيّ رقمٍ قياسيٍّ حديث للمستهلك."))
    P, Q, goods = _pq_editor("ix_a", "basket")
    if P.shape[0] < 2:
        st.warning(tr("At least two periods are needed.", "تُلزَم فترتان على الأقل."))
        return
    third = P.shape[0] >= 3
    st.caption(tr("Circularity needs a third period; with only two it is omitted rather than "
                  "guessed." if not third else
                  "A third period is present, so circularity is tested as well.",
                  "الدورية تحتاج فترةً ثالثة؛ وبفترتين فقط تُحذَف ولا تُخمَّن." if not third
                  else "توجد فترةٌ ثالثة، فتُختبَر الدورية أيضاً."))
    r = ix.axioms(P[0], Q[0], P[1], Q[1],
                  P[2] if third else None, Q[2] if third else None)
    pz, dv = r["passes"], r["deviations"]
    best = pz.sort_values("tests passed", ascending=False)
    m1, m2, m3 = st.columns(3)
    m1.metric(tr("Tests run", "الاختبارات المُجراة"), f"{len(r['tests'])}")
    m2.metric(tr("Best score", "أفضل نتيجة"),
              f"{int(best['tests passed'].iloc[0])}/{len(r['tests'])}",
              delta=", ".join(best[best["tests passed"]
                                   == best["tests passed"].iloc[0]]["formula"].head(3)),
              delta_color="off")
    m3.metric(tr("Formulas passing every test", "صيغ تجتاز كل الاختبارات"),
              f"{int((pz['tests passed'] == len(r['tests'])).sum())}",
              delta=tr("a theorem, not a gap", "مبرهنة لا فراغ"), delta_color="off")
    _axiom_chart(pz, r["tests"])
    _table(_flat(pz))
    _table(_flat(dv))
    note = _notes(r["note"])
    insight(note)
    ft = [c for c in ("time reversal", "factor reversal", "commensurability", "circularity")
          if c in pz.columns]
    fails = {c: pz[~pz[c]]["formula"].tolist() for c in ft}
    meth, refs = _methodology(
        "axioms", tests=len(r["tests"]), best=int(best["tests passed"].iloc[0]),
        best_names=", ".join(best[best["tests passed"]
                                  == best["tests passed"].iloc[0]]["formula"]),
        fails_time=", ".join(fails.get("time reversal", [])) or tr("nothing", "لا شيء"),
        fails_factor=", ".join(fails.get("factor reversal", [])) or tr("nothing", "لا شيء"),
        fails_comm=", ".join(fails.get("commensurability", [])) or tr("nothing", "لا شيء"),
        comm_size=float(dv["commensurability"].abs().max())
        if "commensurability" in dv else float("nan"),
        time_size=float(dv["time reversal"].abs().max())
        if "time reversal" in dv else float("nan"),
        passes_circ=", ".join(pz[pz["circularity"]]["formula"])
        if "circularity" in pz.columns else tr("not tested", "لم تُختبَر"))
    _codes("axioms", "ix_a")
    _exports({tr("passes", "النجاحات"): pz, tr("deviations", "الانحرافات"): dv},
             "fisher_tests", "ix_a", meth, refs, note,
             tr("Fisher's tests, formula by formula", "اختبارات فيشر، صيغةً صيغة"))


def _axiom_chart(pz, tests):
    z = pz[tests].to_numpy(float)
    fig = go.Figure(go.Heatmap(
        z=z, x=[tr(t, t) for t in tests], y=pz["formula"].astype(str),
        colorscale=[[0.0, "#c0504d"], [1.0, "#4f81bd"]], showscale=False,
        text=np.where(z > 0.5, "✓", "✗"), texttemplate="%{text}",
        hovertemplate="%{y} / %{x}: %{text}<extra></extra>"))
    ch.style_academic(fig, tr("Blue passes, red fails — and no row is entirely blue",
                              "الأزرق نجاحٌ والأحمر إخفاق — ولا صفَّ أزرق بالكامل"),
                      x_title=tr("test", "الاختبار"), y_title=tr("formula", "الصيغة"),
                      rtl=is_ar())
    fig.update_layout(height=420)
    _chart(fig, "ix_a_fig", "fisher_tests")


# ---------------------------------------------------------------- series and drift
def _tab_series(guided):
    if guided:
        _teach(tr("Prices go out and come exactly back — and a chained index says they moved",
                  "الأسعار تذهب وتعود بالضبط — والرقم المتسلسل يقول إنها تحرّكت"),
               tr("A direct index compares every period with the base, which is what a "
                  "fixed-base series does. A chained index multiplies successive "
                  "period-to-period links, which is what modern national accounts do, because "
                  "it keeps the weights current.\n\nThe two agree only if the formula satisfies "
                  "circularity, and almost none does. The cleanest demonstration is a cycle: "
                  "let prices and quantities move and then return **exactly** to where they "
                  "started. The direct index must read one again, because it is comparing the "
                  "base period with itself. The chained index need not, and generally does "
                  "not — it has accumulated a product of links each of which was perfectly "
                  "reasonable. Whatever it reads other than one is drift, created by the "
                  "chaining and not by anything that happened to prices.\n\nOne honest note. On "
                  "a *symmetric* cycle, where prices retrace the path they came by, no "
                  "superlative index drifts at all, because the forward and backward links are "
                  "reciprocals. That looks like reassurance and is an artefact of the symmetry. "
                  "The default here is asymmetric, because a demonstration that understates the "
                  "problem is worse than none.",
                  "الرقم المباشر يُقارن كل فترةٍ بالأساس، وهو ما تفعله السلسلة ثابتة الأساس. "
                  "والرقم المتسلسل يضرب حلقات الفترة تِلو الفترة، وهو ما تفعله الحسابات "
                  "القومية الحديثة لأنه يُبقي الأوزان جارية.\n\nولا تتّفق الطريقتان إلا إذا "
                  "اجتازت الصيغة اختبار الدورية، ولا يجتازه إلا القليل. وأنقى تظاهرةٍ هي "
                  "الدورة: دع الأسعار والكمّيات تتحرّك ثم تعود **بالضبط** إلى حيث بدأت. "
                  "فالرقم المباشر يجب أن يقرأ واحداً مرّةً أخرى، لأنه يُقارن فترة الأساس "
                  "بنفسها. والمتسلسل لا يجب، وعادةً لا يفعل — فقد تراكم عنده جداءُ حلقاتٍ كلٌّ "
                  "منها كان معقولاً تماماً. وكل ما يقرؤه غير الواحد انحرافٌ أنشأه التسلسل لا "
                  "شيءٌ جرى للأسعار.\n\nوملاحظةٌ أمينة: على دورةٍ **متناظرة** ترتدّ فيها "
                  "الأسعار على المسار نفسه، لا ينحرف أيّ رقمٍ تفوُّقيٍّ أصلاً، لأن حلقات "
                  "الذهاب والعودة مقلوبان. ويبدو ذلك طمأنةً وهو أثر التناظر. والافتراضي هنا "
                  "غير متناظر، لأن تظاهرةً تُقلّل من المشكلة أسوأ من لا تظاهرة."))
    kind = st.radio(tr("Data", "البيانات"), ["cycle", "symmetric_cycle", "basket"],
                    horizontal=True, key="ix_s_k", format_func=lambda k: {
                        "cycle": tr("🔄 Asymmetric cycle (the honest demonstration)",
                                    "🔄 دورة غير متناظرة (التظاهرة الأمينة)"),
                        "symmetric_cycle": tr("↔️ Symmetric cycle (hides the drift)",
                                              "↔️ دورة متناظرة (تُخفي الانحراف)"),
                        "basket": tr("🌾 The staple basket", "🌾 سلّة الحاصلات")}[k])
    P, Q, goods = _pq_editor("ix_s", kind)
    if P.shape[0] < 2:
        st.warning(tr("At least two periods are needed.", "تُلزَم فترتان على الأقل."))
        return
    c1, c2 = st.columns(2)
    f = c1.selectbox(tr("Formula", "الصيغة"), ix.FORMULAS,
                     index=ix.FORMULAS.index("fisher"), key="ix_s_f")
    base = c2.selectbox(tr("Base period", "فترة الأساس"), list(range(P.shape[0])), index=0,
                        key="ix_s_b")
    d = ix.chain_drift(P, Q, f, int(base))
    t = d["table"]
    m1, m2, m3 = st.columns(3)
    m1.metric(tr("Direct, final period", "المباشر، الفترة الأخيرة"),
              f"{100 * float(t['direct'].iloc[-1]):,.4f}")
    m2.metric(tr("Chained, final period", "المتسلسل، الفترة الأخيرة"),
              f"{100 * float(t['chained'].iloc[-1]):,.4f}",
              delta=f"{float(t['drift %'].iloc[-1]):+.4f}%",
              delta_color="inverse" if abs(float(t["drift %"].iloc[-1])) > 0.01 else "off")
    m3.metric(tr("Is it a cycle?", "هل هي دورة؟"),
              tr("yes", "نعم") if d["cycle"] else tr("no", "لا"),
              delta=tr("so drift is pure", "فالانحراف خالص") if d["cycle"] else None,
              delta_color="off")
    _series_chart(t, f)
    _table(_flat(t))
    note = _notes(d["note"])
    insight(note)
    meth, refs = _methodology("series", periods=P.shape[0], formula=f, method="chained",
                              drift=float(t["drift %"].iloc[-1]), cycle=d["cycle"],
                              chained_end=float(t["chained"].iloc[-1]),
                              direct_end=float(t["direct"].iloc[-1]))
    _codes("series", "ix_s")
    _exports({tr("series", "السلسلة"): t}, "chain_drift", "ix_s", meth, refs, note,
             tr("Direct against chained, and the drift", "المباشر أمام المتسلسل والانحراف"))


def _series_chart(t, f):
    fig = go.Figure()
    fig.add_scatter(x=t["period"], y=100 * t["direct"].astype(float), mode="lines+markers",
                    line=dict(width=2.8, color=PAL[0]), marker=dict(size=9),
                    name=tr("direct", "مباشر"))
    fig.add_scatter(x=t["period"], y=100 * t["chained"].astype(float), mode="lines+markers",
                    line=dict(width=2.4, color=PAL[3], dash="dash"), marker=dict(size=9),
                    name=tr("chained", "متسلسل"))
    fig.add_hline(y=100.0, line_color="black", line_width=1)
    ch.style_academic(fig, tr(f"{f}: where the two lines part, the chain has drifted",
                              f"{f}: حيث يفترق الخطّان، انحرف التسلسل"),
                      x_title=tr("period", "الفترة"),
                      y_title=tr("index (base = 100)", "الرقم (الأساس = 100)"), rtl=is_ar())
    _chart(fig, "ix_s_fig", "chain_drift")


# ---------------------------------------------------------------- deflating
_DEFL_DEMO = pd.DataFrame({
    "period": [0, 1, 2, 3, 4, 5],
    "nominal value": [1000.0, 1250.0, 1600.0, 2100.0, 2520.0, 2900.0],
    "price index": [100.0, 118.0, 142.0, 180.0, 214.0, 238.0],
})


def _tab_deflate(guided):
    if guided:
        _teach(tr("Nominal growth minus inflation is not real growth",
                  "النمو الاسمي ناقص التضخّم ليس النمو الحقيقي"),
               tr("The identity that governs deflation is exact: (1 + nominal growth) = "
                  "(1 + real growth) × (1 + inflation). So a nominal rise of 20% with 15% "
                  "inflation is not 5% of real growth but 4.35%. The difference is the "
                  "cross-product, and dropping it — simply subtracting inflation from nominal "
                  "growth — is the commonest arithmetic error in applied work with deflated "
                  "series. At 2% inflation it is negligible. At the rates Egypt has seen it is "
                  "large enough to change a finding, and the size of the error is reported "
                  "below rather than left to the reader's judgement.\n\nRebasing is division, so "
                  "it cannot change any ratio between two periods. That is worth checking "
                  "rather than assuming, because a series described as rebased whose growth "
                  "rates have moved has been *recomputed*, and the two are confused often "
                  "enough to matter.\n\nSplicing joins two series at an overlapping period. It "
                  "preserves every growth rate inside each segment and invents none across the "
                  "join — but it does not recover what the old formula would have said about "
                  "the new periods. A spliced series is a consistent level, not a consistent "
                  "measure.",
                  "المتطابقة الحاكمة للتحويل دقيقة: ‎(1 + النمو الاسمي) = (1 + النمو الحقيقي) × "
                  "(1 + التضخّم)‎. فارتفاعٌ اسميٌّ 20% مع تضخّمٍ 15% ليس نموّاً حقيقياً 5% بل "
                  "4.35%. والفرق هو حدّ الجداء، وحذفه — أي طرح التضخّم من النمو الاسمي "
                  "ببساطة — أشيع خطأٍ حسابيٍّ في العمل التطبيقي بالسلاسل المُخفَّضة. وهو مهملٌ "
                  "عند تضخّمٍ 2%، وعند المعدّلات التي شهدتها مصر يكفي لتغيير نتيجة بحث — وحجم "
                  "الخطأ مُبلَّغٌ أدناه لا متروكٌ لتقدير القارئ.\n\nوتغيير سنة الأساس قسمةٌ "
                  "محضة، فلا يمكنه أن يُغيّر أيّ نسبةٍ بين فترتين. ويستحقّ ذلك الفحص لا "
                  "الافتراض، لأن سلسلةً تُوصَف بإعادة التأسيس وقد تغيّرت معدّلات نموّها تكون "
                  "قد **أُعيد حسابها**، والأمران يُلتبسان كثيراً.\n\nوالوصل يجمع سلسلتين عند "
                  "فترة تداخل. وهو يحفظ كل معدّل نموٍّ داخل كل شريحةٍ ولا يختلق شيئاً عند "
                  "الوصلة — لكنه لا يستعيد ما كانت الصيغة القديمة ستقوله عن الفترات الجديدة. "
                  "فالسلسلة الموصولة مستوىً متّسق لا مقياسٌ متّسق."))
    st.caption(tr("Edit the nominal series and its deflator.",
                  "حرّر السلسلة الاسمية ومُخفِّضها."))
    if "ix_d_df" not in st.session_state:
        st.session_state["ix_d_df"] = _DEFL_DEMO.copy()
    ed = st.data_editor(st.session_state["ix_d_df"], num_rows="dynamic", key="ix_d_ed",
                        use_container_width=True)
    ed = pd.DataFrame(ed).dropna(how="all")
    for c in ("nominal value", "price index"):
        ed[c] = pd.to_numeric(ed[c], errors="coerce")
    ed = ed.dropna(subset=["nominal value", "price index"])
    if len(ed) < 2:
        st.warning(tr("At least two periods are needed.", "تُلزَم فترتان على الأقل."))
        return
    if (ed["price index"] <= 0).any():
        st.warning(tr("A price index must be strictly positive.",
                      "يجب أن يكون الرقم القياسي موجباً تماماً."))
        return
    c1, c2 = st.columns(2)
    base = c1.selectbox(tr("Constant prices of period", "بأسعار الفترة"),
                        list(range(len(ed))), index=0, key="ix_d_b")
    newb = c2.selectbox(tr("Rebase the index to period", "أعد تأسيس الرقم على الفترة"),
                        list(range(len(ed))), index=0, key="ix_d_nb")
    d = ix.deflate(ed["nominal value"].to_numpy(float), ed["price index"].to_numpy(float),
                   int(base))
    reb = ix.rebase(ed["price index"].to_numpy(float), int(newb))
    t = d["table"]
    m1, m2, m3 = st.columns(3)
    m1.metric(tr("Nominal, last period", "الاسمي، آخر فترة"),
              f"{float(t['nominal'].iloc[-1]):,.1f}")
    m2.metric(tr("Real, last period", "الحقيقي، آخر فترة"),
              f"{float(t['real (base prices)'].iloc[-1]):,.1f}",
              delta=f"{100 * (float(t['real (base prices)'].iloc[-1]) / float(t['real (base prices)'].iloc[0]) - 1):+.1f}% "
                    + tr("over the period", "على المدّة"), delta_color="off")
    m3.metric(tr("Worst shortcut error", "أسوأ خطأٍ للاختصار"),
              f"{100 * d['worst approximation error']:.2f} pp",
              delta=tr("from dropping the cross-product", "من حذف حدّ الجداء"),
              delta_color="inverse" if d["worst approximation error"] > 0.002 else "off")
    _deflate_chart(t)
    _table(_flat(t))
    _table(_flat(reb))
    st.markdown("#### " + tr("Splicing two series", "وصل سلسلتين"))
    s1, s2 = st.columns(2)
    old_txt = s1.text_input(tr("Old series (comma separated)", "السلسلة القديمة (بفواصل)"),
                            "100, 105, 111, 118", key="ix_d_o")
    new_txt = s2.text_input(tr("New series", "السلسلة الجديدة"), "80, 85, 91, 98",
                            key="ix_d_n")
    sp = None
    try:
        old = [float(x) for x in old_txt.replace("،", ",").split(",") if x.strip()]
        new = [float(x) for x in new_txt.replace("،", ",").split(",") if x.strip()]
        if len(old) >= 2 and len(new) >= 2:
            sp = ix.splice(old, new, len(old) - 1, 0)
    except ValueError:
        st.warning(tr("The series must be comma-separated numbers.",
                      "يجب أن تكون السلسلتان أرقاماً مفصولةً بفواصل."))
    if sp:
        k1, k2 = st.columns(2)
        k1.metric(tr("Scale factor", "معامل التحجيم"), f"{sp['scale factor']:.6f}")
        k2.metric(tr("Size of the break", "حجم الانقطاع"), f"{sp['break %']:+.2f}%",
                  delta=tr("what the reweighting did", "ما فعلته إعادة الترجيح"),
                  delta_color="off")
        _table(_flat(sp["table"]))
    note = _notes(list(d["note"]) + (list(sp["note"]) if sp else []))
    insight(note)
    meth, refs = _methodology("deflate", base=int(base), periods=len(ed),
                              worst=d["worst approximation error"],
                              exact=float(np.nanmax(np.abs(
                                  (1 + t["nominal growth"])
                                  - (1 + t["real growth"]) * (1 + t["inflation"])))),
                              scale=sp["scale factor"] if sp else float("nan"),
                              break_pct=sp["break %"] if sp else float("nan"))
    _codes("deflate", "ix_d")
    sheets = {tr("deflated", "المُخفَّض"): t, tr("rebased", "مُعاد التأسيس"): reb}
    if sp:
        sheets[tr("spliced", "الموصولة")] = sp["table"]
    _exports(sheets, "deflation", "ix_d", meth, refs, note,
             tr("Current to constant prices", "من الأسعار الجارية إلى الثابتة"))


def _deflate_chart(t):
    fig = go.Figure()
    fig.add_scatter(x=t["period"], y=t["nominal"].astype(float), mode="lines+markers",
                    line=dict(width=2.6, color=PAL[3]), name=tr("nominal", "اسمي"))
    fig.add_scatter(x=t["period"], y=t["real (base prices)"].astype(float),
                    mode="lines+markers", line=dict(width=2.6, color=PAL[0]),
                    name=tr("real, base prices", "حقيقي، بأسعار الأساس"))
    ch.style_academic(fig, tr("The gap between the two lines is inflation, not growth",
                              "الفارق بين الخطّين تضخّمٌ لا نمو"),
                      x_title=tr("period", "الفترة"), y_title=tr("value", "القيمة"),
                      rtl=is_ar())
    _chart(fig, "ix_d_fig", "deflation")


# ---------------------------------------------------------------- contributions
def _tab_contrib(guided):
    if guided:
        _teach(tr("The parts must sum to the whole, or the table invites a misreading",
                  "يجب أن تجتمع الأجزاء إلى الكلّ، وإلا دعا الجدول إلى قراءةٍ خاطئة"),
               tr("An index is a single figure and the first question anyone asks is which "
                  "goods made it. For a logarithmic index the answer is exact: the log index is "
                  "a weighted sum of log price ratios, so each good's contribution is its "
                  "weight times its own log change and the parts add to the whole by "
                  "construction. The additivity is checked and reported.\n\nTwo columns matter "
                  "and they are shown separately on purpose. A large contribution can come from "
                  "a large weight or from a large price change, and the policy response "
                  "differs: a staple with a big weight and a modest price rise is a different "
                  "problem from a small item whose price doubled.\n\nFisher cannot be decomposed "
                  "exactly, because it is a geometric mean of two differently weighted indices. "
                  "An approximation exists and is not offered here — a contribution table whose "
                  "parts do not sum to the total invites precisely the misreading it exists to "
                  "prevent.",
                  "الرقم القياسي رقمٌ واحد، وأول ما يسأله أيّ قارئ: أيّ السلع صنعته؟ وللرقم "
                  "اللوغاريتمي يكون الجواب دقيقاً: لوغاريتم الرقم مجموعٌ موزونٌ للوغاريتمات "
                  "نسب الأسعار، فمساهمة كل سلعةٍ وزنها في تغيُّرها، وتجتمع الأجزاء إلى الكلّ "
                  "بحكم البناء. والجمعية مفحوصةٌ ومُبلَّغة.\n\nوعمودان يَهمّان ويُعرَضان "
                  "منفصلين بقصد. فالمساهمة الكبيرة قد تأتي من وزنٍ كبيرٍ أو من تغيُّر سعرٍ "
                  "كبير، واستجابة السياسة تختلف: فسلعةٌ أساسية بوزنٍ كبيرٍ وارتفاعٍ متواضع "
                  "مشكلةٌ أخرى غير بندٍ صغيرٍ تضاعف سعره.\n\nوفيشر لا يُمكن تفكيكه دقيقاً، لأنه "
                  "وسطٌ هندسيٌّ لرقمين بأوزانٍ مختلفة. ويوجد تقريبٌ له ولم يُقدَّم هنا — فجدول "
                  "مساهماتٍ لا تجتمع أجزاؤه إلى الكلّ يدعو بعينه إلى القراءة الخاطئة التي "
                  "وُجد ليمنعها."))
    P, Q, goods = _pq_editor("ix_c", "basket")
    if P.shape[0] < 2:
        st.warning(tr("At least two periods are needed.", "تُلزَم فترتان على الأقل."))
        return
    a, b = _period_pick("ix_c", P.shape[0])
    f = st.selectbox(tr("Formula (only the additive ones)", "الصيغة (القابلة للجمع فقط)"),
                     ["tornqvist", "sato_vartia", "laspeyres", "geometric_laspeyres",
                      "geometric_paasche"], key="ix_c_f")
    r = ix.contributions(P[a], Q[a], P[b], Q[b], goods, f)
    t = r["table"]
    top = t.iloc[0]
    m1, m2, m3 = st.columns(3)
    m1.metric(tr("Index", "الرقم"), f"{100 * r['index']:,.4f}")
    m2.metric(tr("Largest contributor", "أكبر مساهم"), str(top["good"]),
              delta=f"{float(top['share of total %']):.1f}%", delta_color="off")
    m3.metric(tr("Additivity gap", "فجوة الجمعية"), f"{r['additivity gap']:.2e}",
              delta=tr("exact by construction", "دقيقٌ بحكم البناء"), delta_color="off")
    _contrib_chart(t)
    _table(_flat(t))
    note = _notes(r["note"])
    insight(note)
    meth, refs = _methodology("contributions", formula=f, index=r["index"],
                              gap=r["additivity gap"], top=str(top["good"]),
                              top_share=float(top["share of total %"]),
                              top_weight=float(top["weight"]),
                              top_ratio=float(top["price ratio"]))
    _codes("contributions", "ix_c")
    _exports({tr("contributions", "المساهمات"): t}, "index_contributions", "ix_c", meth, refs,
             note, tr("Which goods made the inflation", "أيّ السلع صنعت التضخّم"))


def _contrib_chart(t):
    col = "contribution (log)" if "contribution (log)" in t.columns else "contribution"
    d = t.sort_values(col)
    fig = go.Figure()
    fig.add_bar(y=d["good"].astype(str), x=d[col].astype(float), orientation="h",
                marker_color=[PAL[0] if v >= 0 else PAL[3] for v in d[col].astype(float)],
                name=tr("contribution", "المساهمة"))
    ch.style_academic(fig, tr("Contribution of each good — these sum exactly to the index",
                              "مساهمة كل سلعة — وهذه تجتمع بالضبط إلى الرقم"),
                      x_title=tr("contribution", "المساهمة"), rtl=is_ar())
    _chart(fig, "ix_c_fig1", "contributions")
    fig2 = go.Figure()
    fig2.add_scatter(x=t["weight"].astype(float), y=t["price ratio"].astype(float),
                     mode="markers+text", text=t["good"].astype(str),
                     textposition="top center",
                     marker=dict(size=10 + 60 * t["share of total %"].astype(float).abs()
                                 / max(float(t["share of total %"].abs().max()), 1e-9),
                                 color=PAL[0], opacity=0.75),
                     name=tr("goods", "السلع"))
    fig2.add_hline(y=1.0, line_dash="dot", line_color="grey")
    ch.style_academic(fig2, tr("A big weight and a big price change are different problems — "
                               "the bubble is the contribution",
                               "الوزن الكبير وتغيُّر السعر الكبير مشكلتان مختلفتان — والدائرة "
                               "هي المساهمة"),
                      x_title=tr("expenditure weight", "وزن الإنفاق"),
                      y_title=tr("price ratio", "نسبة السعر"), rtl=is_ar())
    _chart(fig2, "ix_c_fig2", "weight_vs_ratio")
