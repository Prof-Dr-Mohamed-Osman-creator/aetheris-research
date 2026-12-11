# ==========================================
# Aetheris Research - v2.0 Operations Research wing
# ==========================================
"""Linear and integer programming, transportation and assignment, networks and project management."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analytics import charts as ch
from analytics import dea
from analytics import dea_report as dear
from analytics import decision as dcn
from analytics import descriptive as ds
from analytics import dynamic as dym
from analytics import game_report as gmr
from analytics import games as gmt
from analytics import goalprog as gpm
from analytics import mcdm as mcm
from analytics import nlp as nlm
from analytics import opt_report as opr
from analytics import inventory as ivy
from analytics import lp as lpm
from analytics import milp as mim
from analytics import network as nwk
from analytics import or_report as orr
from analytics import queueing as qng
from analytics import stoch_report as srp
from analytics import supply as su
from analytics import supply_report as sur
from analytics import sysdyn as sdn
from analytics import abm as abmm
from analytics import netsci as nsc
from analytics import complex_report as cxr
from analytics import robust as rbt
from analytics import fuzzy as fzz
from analytics import meta as mhe
from analytics import meta_report as mhr
from analytics import moea as moa
from analytics import aiopt as aio
from analytics import aiopt_report as aior
from analytics import spo as spo
from analytics import robust_report as rbr
from analytics import transport as trp
from analytics import ts_ui as tu
from analytics.doe_ui import _chart, _lang, _table, PAL
from core.memory import get_memory, has_data
from data import samples as smp
from core.utils import excel_download, guard, insight, is_ar, tr

_code = tu._code
tu._AR_COLS.update({
    # v2.0.5 — routing, location and the supply chain
    "route": "المسار", "vehicle": "المركبة", "stops": "المحطات", "load": "الحمولة",
    "spare capacity": "السعة الفائضة", "utilisation %": "نسبة الاستخدام %", "length": "الطول",
    "distance": "المسافة", "client": "العميل", "served by": "يخدمه", "open": "مفتوح",
    "weighted distance": "المسافة المرجَّحة", "closing stock": "المخزون الختامي",
    "produce": "الإنتاج", "setup cost": "كلفة التجهيز", "holding cost": "كلفة التخزين",
    "unit cost": "كلفة الوحدة", "setups": "عدد التجهيزات", "cumulative": "التراكمي",
    "period": "الفترة", "job": "المهمة", "machine": "الآلة", "start": "البدء",
    "finish": "الانتهاء", "duration": "المدة", "step": "الخطوة", "policy": "الأداة",
    "leader objective": "دالة القائد", "follower objective": "دالة التابع",
    "public cost": "الكلفة العامة", "value per pound spent": "القيمة لكل جنيه مُنفَق",
    "plant": "المنشأة", "shipped": "المشحون", "capacity": "السعة",
    "fixed cost": "الكلفة الثابتة", "stage": "المرحلة",
    "Variable": "المتغيّر", "value": "القيمة", "objective coefficient": "معامل دالة الهدف",
    "reduced cost": "التكلفة المخفضة", "contribution": "الإسهام", "Constraint": "القيد",
    "relation": "العلاقة", "RHS": "الطرف الأيمن", "used": "المستخدَم", "slack/surplus": "الفائض/العجز",
    "binding": "مُلزِم", "shadow price": "السعر الظلي", "worth of +1": "قيمة وحدة إضافية",
    "cost of −1": "تكلفة وحدة أقل", "unique": "وحيد", "lower RHS": "أدنى طرف أيمن",
    "upper RHS": "أعلى طرف أيمن", "allowable decrease": "النقص المسموح",
    "allowable increase": "الزيادة المسموحة", "coefficient": "المعامل",
    "lower coefficient": "أدنى معامل", "upper coefficient": "أعلى معامل", "Check": "الفحص",
    "Finding": "النتيجة", "What it means": "ما يعنيه", "basic": "الأساسي", "iteration": "التكرارة",
    "entering": "الداخل", "leaving": "الخارج", "pivot row": "صف المحور",
    "pivot element": "عنصر المحور", "minimum ratio": "أصغر نسبة", "phase": "المرحلة",
    "dual variable": "المتغيّر الثنائي", "complementary": "التراخي المتكامل",
    "node": "العقدة", "parent": "الأصل", "depth": "العمق", "restriction": "القيد المضاف",
    "relaxation Z": "قيمة الارتخاء", "integral": "صحيح", "outcome": "ما حدث", "kind": "النوع",
    "round": "الدورة", "cut": "القطع", "fractional": "الكسرية", "status": "الحالة",
    "step": "الخطوة", "cell": "الخلية", "allocated": "المخصَّص", "reason": "السبب",
    "supply left": "المتبقي من العرض", "demand left": "المتبقي من الطلب",
    "row penalties": "جزاءات الصفوف", "column penalties": "جزاءات الأعمدة",
    "improvement index": "مؤشر التحسين", "loop": "الحلقة", "θ (units moved)": "θ (الوحدات المنقولة)",
    "saving": "التوفير", "total after": "الإجمالي بعد", "method": "الطريقة",
    "starting total": "إجمالي البداية", "distance from optimum": "البعد عن الأمثل",
    "MODI iterations": "تكرارات MODI", "final total": "الإجمالي النهائي",
    "agent": "العامل", "task": "المهمة", "cost": "التكلفة", "assigned": "مخصَّص",
    "forbidden": "ممنوع", "from": "من", "to": "إلى", "weight": "الوزن", "capacity": "السعة",
    "distance": "المسافة", "previous": "السابق", "reachable": "قابل للوصول", "pass": "المرور",
    "settled": "المثبَّت", "its distance": "مسافته", "still open": "ما زال مفتوحاً",
    "edge": "الحرف", "taken": "مأخوذ", "running total": "الإجمالي الجاري",
    "tree so far": "الشجرة حتى الآن", "augmentation": "التزايد", "path": "المسار",
    "bottleneck": "عنق الزجاجة", "saturated arc": "القوس المشبع", "flow so far": "التدفق حتى الآن",
    "flow": "التدفق", "spare": "الفائض", "saturated": "مشبع", "price": "السعر", "supply": "العرض",
    "activity": "النشاط", "duration": "المدة", "predecessors": "الأنشطة السابقة",
    "total float": "الفائض الكلي", "free float": "الفائض الحر", "critical": "حرج",
    "length": "الطول", "float": "الفائض", "optimistic": "متفائل", "most likely": "الأكثر احتمالاً",
    "pessimistic": "متشائم", "expected tₑ": "المدة المتوقعة", "variance": "التباين",
    "std dev": "الانحراف المعياري", "expected length": "الطول المتوقع",
    "P(≤ target)": "احتمال ≤ الموعد", "normal duration": "المدة العادية",
    "crash duration": "مدة الضغط", "normal cost": "التكلفة العادية", "crash cost": "تكلفة الضغط",
    "most it can be cut": "أقصى ما يمكن ضغطه", "cost per period": "تكلفة الفترة",
    "periods cut": "الفترات المضغوطة", "new duration": "المدة الجديدة", "extra cost": "التكلفة الإضافية",
    "total cost": "التكلفة الكلية", "period": "الفترة", "resource required": "الموارد المطلوبة",
    "before levelling": "قبل التسوية", "after levelling": "بعد التسوية", "peak": "الذروة",
    "sum of squares": "مجموع المربعات", "levelled start": "البداية بعد التسوية",
    "shifted by": "أُزيح بمقدار", "how often critical": "نسبة كونه حرجاً",
    "critical at the mean": "حرج عند المتوسط", "item1": "البند 1", "Predictor": "المتغيّر المستقل",
})


# ---------------------------------------------------------- helpers
def _teach(heading: str, body: str):
    """The guided-mode panel: a heading that states the point, then why it matters."""
    st.info(f"**{heading}**\n\n{body}")


def _insight(text: str):
    insight(text)


def _methodology(kind, /, module=orr, **kw):
    """`kind` is positional-only so a topic whose own keywords include "kind" can pass it through.

    `tag` only disambiguates the widget key when one page writes two paragraphs, so it is removed
    before the call: a reporter that declares its keywords exactly — no **kw to swallow a
    misspelling — is how a wrong keyword becomes an error instead of a default value printed as a
    fact in the paragraph.
    """
    tag = kw.pop("tag", "")
    meth, refs = module.methodology(kind, _lang(), **kw)
    with st.expander(tr("📝 Methodology paragraph & references", "📝 فقرة المنهجية والمراجع")):
        st.text_area("m", meth, height=230, key=f"or_meth_{kind}_{tag}",
                     label_visibility="collapsed")
        st.markdown("**" + tr("References", "المراجع") + "**")
        for r in refs:
            st.markdown(f"- {r}")
    return meth, refs


def _exports(sheets: dict, fname: str, key: str, meth: str, refs: list, interp: str, title: str):
    c1, c2 = st.columns(2)
    with c1:
        excel_download({k: _flat(v) for k, v in sheets.items()}, f"{fname}.xlsx", key=f"{key}_xl")
    with c2:
        sec = [("h", tr("Methodology", "المنهجية")), ("p", meth)]
        for nm, t in sheets.items():
            sec += [("h", nm), ("table", _flat(t))]
        sec += [("h", tr("Interpretation", "التفسير")),
                ("bullets", [x.strip() for x in interp.split(". ") if x.strip()]),
                ("h", tr("References", "المراجع")), ("bullets", list(refs))]
        from analytics import reg_report as rp
        st.download_button(tr("⬇️ Word report", "⬇️ تقرير Word"), rp.to_docx(sec, title, is_ar()),
                           f"{fname}.docx", key=f"{key}_docx")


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


def _grid(df: pd.DataFrame, key: str, label=None, height: int = 220):
    """An editable grid, so a problem can be typed in or pasted from a spreadsheet."""
    if not isinstance(df, pd.DataFrame):          # a stale session value of the wrong type
        raise TypeError(f"The editable table {key!r} was given a {type(df).__name__}, not a table.")
    if label:
        st.caption(label)
    return st.data_editor(df, key=key, width="stretch", num_rows="dynamic", height=height)


def _usable(df) -> bool:
    return df is not None and len(df) > 0


# ==========================================================
# the wing
# ==========================================================
def render_operations():
    st.caption("💡 " + tr(
        "Optimisation and scheduling: linear programming with the simplex tableaux written out, the dual "
        "problem and full sensitivity analysis; integer and mixed-integer programming by branch and bound "
        "with its tree, Gomory cuts and the standard families (knapsack, fixed charge, set covering, "
        "facility location); transportation by north-west corner, least cost and Vogel then MODI, with "
        "transshipment and the Hungarian assignment method; networks — shortest path, spanning tree, "
        "maximum flow with its minimum cut, minimum-cost flow; and project management — the critical path "
        "with every float, PERT with the probability of finishing on time, crashing as a time-cost "
        "trade-off, resource levelling and a Monte Carlo of the schedule; inventory — the EOQ family, "
        "reorder points with safety stock and the newsvendor; queues — the Markovian models, M/G/1 and the "
        "economics of capacity, each checked against a simulation; and decision analysis — the criteria "
        "for ignorance, expected value and regret, decision trees, the value of information, utility, and "
        "the risk-efficiency family. Game theory — zero-sum games solved as a dual pair of linear "
        "programmes, Nash equilibria pure and mixed, backward induction on a game tree, the Cournot, "
        "Bertrand and Stackelberg oligopolies with the threshold for collusion, the Shapley value with "
        "its axioms verified, the core and four rival ideas of a fair bargain, and the replicator "
        "dynamic. Markov chains — classes, periodicity, the steady state computed three ways with its "
        "mixing time, absorption and first passage through the fundamental matrix, and Markov decision "
        "processes solved by value iteration, policy iteration and a linear programme at once. And "
        "dynamic programming — the knapsack and the allocation of a fixed resource, equipment "
        "replacement, and the two-stage stochastic programme with the value of perfect information and "
        "the value of the stochastic solution. And efficiency measurement — data envelopment analysis "
        "with the second phase that separates weak from strong efficiency, scale efficiency and "
        "returns to scale, the slacks-based measure, super- and cross-efficiency for ranking, "
        "undesirable outputs through the directional distance function, cost and revenue efficiency "
        "split into technical and allocative parts, Malmquist productivity with its full "
        "decomposition, window analysis, network DEA, the Simar-Wilson bootstrap with bias-corrected "
        "intervals, the truncated second stage on determinants, benefit-of-the-doubt composite "
        "indices, and a side-by-side comparison with the stochastic frontier. And the supply chain — "
        "the travelling salesman solved exactly below a dozen stops and bounded above it, vehicle "
        "routing with capacity and time windows, five rival answers to where a facility should go "
        "with the price of equity between them, dynamic lot-sizing solved exactly where the EOQ "
        "cannot be used, flow-shop and job-shop scheduling with a lower bound beside every "
        "unproved answer, a bi-level policy model that puts the subsidy in the farmer's objective and "
        "traces the step response, and network design that opens facilities and routes quantities at "
        "once. And complex systems — stock-and-flow simulation by fourth-order Runge-Kutta with "
        "the step-halving check, extreme-conditions and Theil behaviour-reproduction tests, "
        "causal-loop polarity derived from the diagram, the bullwhip against its closed form, "
        "agent-based segregation, diffusion against Bass, epidemics against the final-size "
        "relation, cobweb markets against their stability condition, land use, network "
        "centrality and communities, and cellular automata. And optimisation when the numbers "
        "are not known — robust counterparts with the price of robustness beside every "
        "answer, Γ read off a violation bound rather than guessed, chance constraints with "
        "and without a distributional assumption, Wasserstein ambiguity (which turns out to "
        "be norm regularisation exactly), sample-average approximation with a held-out "
        "test, and fuzzy programming with soft constraints and α-cuts.",
        "الأمثلية والجدولة: البرمجة الخطية بجداول السمبلكس مكتوبةً خطوةً خطوة، والمسألة الثنائية، وتحليل "
        "الحساسية الكامل؛ والبرمجة الصحيحة والمختلطة بالفرع والحد وشجرته، وقطوع جومري، والعائلات المعتادة "
        "(الحقيبة، والتكلفة الثابتة، وتغطية المجموعات، وتحديد المواقع)؛ والنقل بالركن الشمالي الغربي وأقل "
        "تكلفة وفوجل ثم MODI، مع الشحن العابر والطريقة المجرية للتخصيص؛ والشبكات — أقصر مسار، وأصغر شجرة "
        "ممتدة، وأقصى تدفق بأصغر قطع، والتدفق الأقل تكلفة؛ وإدارة المشروعات — المسار الحرج بكل الفوائض، "
        "وPERT باحتمال الإنجاز في الموعد، وضغط المشروع بالموازنة بين الوقت والتكلفة، وتسوية الموارد، "
        "ومحاكاة مونت كارلو للجدول؛ والمخزون — عائلة الكمية الاقتصادية، ونقاط إعادة الطلب بمخزون الأمان، "
        "وأنموذج بائع الصحف؛ وصفوف الانتظار — النماذج الماركوفية وM/G/1 واقتصاديات الطاقة، وكلها مفحوصة "
        "في مقابل محاكاة؛ وتحليل القرار — محكّات عدم التأكد، والقيمة المتوقعة والندم، وأشجار القرار، "
        "وقيمة المعلومات، والمنفعة، وعائلة كفاءة المخاطرة. ونظرية المباريات — ألعاب المجموع الصفري "
        "محلولةً كزوجٍ ثنوي من البرامج الخطية، وتوازنات ناش البحتة والمخلوطة، والاستدلال الخلفي على "
        "شجرة اللعبة، واحتكارات كورنو وبرتران وشتاكلبرج مع عتبة التواطؤ، وقيمة شابلي ببديهياتها "
        "مُتحقَّقاً منها، والنواة وأربع أفكار متنافسة عن المفاوضة العادلة، وديناميكا المضاعِف. وسلاسل "
        "ماركوف — الأصناف والدورية، والحالة المستقرة محسوبةً بثلاث طرق مع زمن خلطها، والامتصاص وأول "
        "عبورٍ بالمصفوفة الأساسية، وعمليات قرار ماركوف محلولةً بتكرار القيمة وتكرار السياسة والبرمجة "
        "الخطية في وقتٍ واحد. والبرمجة الدينامية — الحقيبة وتخصيص موردٍ ثابت، وإحلال المعدات، "
        "والبرمجة الاحتمالية ذات المرحلتين بقيمة المعلومة التامة وقيمة الحل الاحتمالي. وقياس الكفاءة "
        "— تحليل مغلّف البيانات بمرحلته الثانية التي تفصل الكفاءة الضعيفة عن القوية، وكفاءة الحجم "
        "وعوائده، والمقياس القائم على الفوائض، والكفاءة الفائقة والمتقاطعة للترتيب، والمخرجات "
        "غير المرغوبة بدالة المسافة الاتجاهية، وكفاءة الكلفة والإيراد مقسومةً إلى فنية وتخصيصية، "
        "وإنتاجية مالمكويست بتفكيكها الكامل، وتحليل النوافذ، ومغلّف البيانات الشبكي، وتصحيح التحيز "
        "ببوتستراب سيمار-ويلسون، والمرحلة الثانية المبتورة على محددات الكفاءة، والمؤشرات المركَّبة "
        "بمنطق قرينة الشك، ومقارنةٌ جنباً إلى جنب مع الجبهة العشوائية. وسلسلة التوريد — البائع "
        "المتجول محلولاً بالضبط دون اثنتي عشرة محطة ومحدوداً فوقها، وتوجيه المركبات بالسعة "
        "ونوافذ الزمن، وخمسة أجوبةٍ متنافسة عن موضع المنشأة مع ثمن العدالة بينها، وتحديد حجم "
        "الدفعة الدينامي محلولاً بالضبط حيث لا تصلح الكمية الاقتصادية، وجدولة ورش التدفق "
        "والمهامّ بحدٍّ أدنى بجانب كل جوابٍ غير مبرهَن، وأنموذجٌ ذو مستويين يضع الدعم في دالة "
        "المزارع الهدفية ويرسم الاستجابة الدرجية، وتصميم شبكةٍ يفتح المنشآت ويوجّه الكميات معاً "
        "والأنظمة المعقدة — محاكاة المخزونات والتدفقات برونغ-كوتا الرابعة مع فحص مناصفة "
        "الخطوة، واختبارات الظروف القصوى وإعادة إنتاج السلوك بتفكيك تايل، وقطبية الحلقات "
        "السببية مشتقةً من المخطط، وأثر السوط في مقابل صيغته المغلقة، والتفصّل بالوكلاء، "
        "والانتشار في مقابل باس، والأوبئة في مقابل علاقة الحجم النهائي، وأسواق نسيج "
        "العنكبوت في مقابل شرط استقرارها، واستخدام الأراضي، ومركزية الشبكات ومجتمعاتها، "
        "والأوتوماتا الخلوية. والتحسين حين لا تكون الأرقام معلومة — المُكافِئات الحصينة مع "
        "ثمن الحصانة بجانب كل جواب، وΓ تُقرأ من حدّ انتهاكٍ لا تُخمَّن، والقيود الاحتمالية "
        "بافتراضٍ توزيعي وبدونه، وغموض واسرشتاين (الذي يتبين أنه تنظيمٌ بالمعيار بالضبط)، "
        "والتقريب بمتوسط العينة باختبارٍ محجوز، والبرمجة الضبابية بقيودٍ مرنة وقطوع ألفا."))
    guided = st.radio(tr("Mode", "الوضع"), ["guided", "expert"], horizontal=True, key="or_mode",
                      format_func=lambda m: tr("🧭 Guided (explanations)", "🧭 موجَّه (مع الشرح)")
                      if m == "guided" else tr("🎛️ Expert (all options)", "🎛️ خبير (كل الخيارات)")) == "guided"
    pages = ["lp", "integer", "transport", "network", "project", "inventory", "queue", "decision",
             "nonlinear", "goal", "mcdm", "game", "markov", "dynamic", "efficiency",
             "supply", "complex", "robust", "meta", "aiopt"]
    labels = {"lp": tr("📐 Linear programming", "📐 البرمجة الخطية"),
              "integer": tr("🔢 Integer programming", "🔢 البرمجة الصحيحة"),
              "transport": tr("🚚 Transportation & assignment", "🚚 النقل والتخصيص"),
              "network": tr("🕸️ Networks", "🕸️ الشبكات"),
              "project": tr("📅 Project management", "📅 إدارة المشروعات"),
              "inventory": tr("📦 Inventory", "📦 المخزون"),
              "queue": tr("⏳ Queues", "⏳ صفوف الانتظار"),
              "decision": tr("🎲 Decision & risk", "🎲 القرار والمخاطرة"),
              "nonlinear": tr("〰️ Nonlinear programming", "〰️ البرمجة غير الخطية"),
              "goal": tr("🎯 Goals & trade-offs", "🎯 الأهداف والمقايضات"),
              "mcdm": tr("⚖️ Multi-criteria choice", "⚖️ القرار متعدد المعايير"),
              "game": tr("♟️ Game theory", "♟️ نظرية المباريات"),
              "markov": tr("🔗 Markov chains & MDP", "🔗 سلاسل ماركوف وعمليات القرار"),
              "dynamic": tr("🪜 Dynamic & stochastic", "🪜 الدينامية والاحتمالية"),
              "efficiency": tr("📊 Efficiency & performance", "📊 الكفاءة والأداء"),
              "supply": tr("🚚 Routing & supply chain", "🚚 التوجيه وسلسلة التوريد"),
              "complex": tr("🌀 Complex systems", "🌀 الأنظمة المعقدة"),
              "robust": tr("🛡️ Robust & fuzzy", "🛡️ الحصين والضبابي"),
              "meta": tr("🧬 Metaheuristics & many objectives",
                         "🧬 الخوارزميات الاستدلالية والأهداف المتعدّدة"),
              "aiopt": tr("🤖 AI-driven optimisation",
                          "🤖 التحسين بالذكاء الاصطناعي")}
    page = st.radio(tr("Model", "الأنموذج"), pages, horizontal=True, key="or_page",
                    format_func=lambda p: labels[p], label_visibility="collapsed")
    with guard():
        {"lp": _lp_page, "integer": _int_page, "transport": _tr_page,
         "network": _nw_page, "project": _pj_page, "inventory": _inv_page,
         "queue": _q_page, "decision": _dec_page, "nonlinear": _nl_page,
         "goal": _gp_page, "mcdm": _mc_page, "game": _gm_page, "markov": _mk_page,
         "dynamic": _dy_page, "efficiency": _ef_page,
         "supply": _sc_page, "complex": _cx_page,
         "robust": _rb_page, "meta": _mh_page, "aiopt": _ai_page}[page](guided)


# ==========================================================
# 1. linear programming
# ==========================================================
_LP_EXAMPLES = {
    "product mix": ("""# A factory makes two products. How much of each?
max 5x1 + 4x2
s.t.
labour:   6x1 + 4x2 <= 24
machine:   x1 + 2x2 <= 6
market:   -x1 +  x2 <= 1
demand:          x2 <= 2""",
                    ("Two products, three resources — the textbook starting point.",
                     "منتجان وثلاثة موارد — نقطة البداية المعتادة في الكتب.")),
    "farm plan": ("""# Which crops, on 100 feddan, with limited water and capital?
max 420 wheat + 530 barley + 310 maize + 275 cotton
s.t.
land:    wheat + barley + maize + cotton <= 100
water:  3wheat + 5barley + 2maize + cotton <= 320
capital: 120wheat + 180barley + 90maize + 60cotton <= 12000
wheat <= 40
barley <= 30""",
                  ("A farm plan: the shadow price on water is what an extra unit of irrigation is worth.",
                   "خطة مزرعية: السعر الظلي للمياه هو قيمة وحدة الريّ الإضافية.")),
    "least-cost ration": ("""# The cheapest feed mix meeting the nutrient minima
min 0.6 maize + 1.0 soya + 0.45 bran
s.t.
protein: 10maize + 44soya + 15bran >= 180
energy:  33maize + 25soya + 20bran >= 600
fibre:    2maize +  6soya + 11bran >= 50
weight:    maize +  soya +   bran  = 100""",
                          ("The classic least-cost ration: equality on the total weight.",
                           "مسألة أقل تكلفة للعليقة: قيد مساواة على الوزن الكلي.")),
    "blending": ("""min 25 A + 32 B + 18 C
s.t.
octane:   95A + 88B + 80C >= 9100
sulphur: 0.1A + 0.4B + 0.6C <= 40
volume:     A +   B +   C  = 100""",
                 ("Blending to a specification, with one requirement above and one below.",
                  "خلط لمواصفة محددة، بشرطٍ أدنى وآخر أعلى.")),
}


def _lp_page(guided):
    if guided:
        st.info(tr(
            "A linear programme asks for the best plan when the objective and every limit are "
            "proportional: doubling an activity doubles both its contribution and its use of each "
            "resource. Write the objective on the first line, then `s.t.` and one constraint per line. "
            "The answer comes with every simplex tableau, so the steps can be shown, and with sensitivity "
            "analysis, which is usually worth more than the optimum itself: it says what each scarce "
            "resource is worth at the margin and how far the data may move before the plan should change.",
            "تطلب البرمجة الخطية أفضل خطة عندما تكون دالة الهدف وكل القيود متناسبة: فمضاعفة النشاط تضاعف "
            "إسهامه واستخدامه لكل مورد. اكتب دالة الهدف في السطر الأول، ثم `s.t.` وقيداً في كل سطر. "
            "ويأتي الجواب بكل جداول السمبلكس حتى يمكن عرض الخطوات، وبتحليل الحساسية الذي يفوق في قيمته "
            "الحلَّ الأمثل نفسه عادةً: فهو يبيّن قيمة كل مورد نادر حدّياً، ومدى ما تتحمّله البيانات من "
            "تغيّر قبل أن تتغيّر الخطة."))
    c1, c2 = st.columns([2, 1])
    with c2:
        ex = st.selectbox(tr("Start from an example", "ابدأ من مثال"), list(_LP_EXAMPLES), key="or_lp_ex")
        st.caption(_LP_EXAMPLES[ex][1][1 if is_ar() else 0])
        if st.button(tr("↩️ Load this example", "↩️ تحميل هذا المثال"), key="or_lp_load"):
            st.session_state["or_lp_text"] = _LP_EXAMPLES[ex][0]
        with st.expander(tr("How to write a model", "كيف تكتب الأنموذج")):
            st.markdown(tr(
                "- `max 3x + 2y` or `min ...` on the first line\n"
                "- `s.t.` then one constraint per line\n"
                "- `name: 2x + y <= 10` names a constraint\n"
                "- `x <= 40` on its own is a bound, not a row\n"
                "- `integer: x y` or `binary: x` for whole numbers\n"
                "- `free: y` lets a variable go negative\n"
                "- `#` begins a comment",
                "- `max 3x + 2y` أو `min ...` في السطر الأول\n"
                "- `s.t.` ثم قيد في كل سطر\n"
                "- `name: 2x + y <= 10` يسمّي القيد\n"
                "- `x <= 40` وحده حدٌّ لا صفٌّ في الجدول\n"
                "- `integer: x y` أو `binary: x` للأعداد الصحيحة\n"
                "- `free: y` يسمح للمتغيّر بالسلبية\n"
                "- `#` تبدأ تعليقاً"))
    with c1:
        text = st.text_area(tr("Model", "الأنموذج"),
                            value=st.session_state.get("or_lp_text", _LP_EXAMPLES["product mix"][0]),
                            height=250, key="or_lp_text")
    c1, c2, c3 = st.columns(3)
    method = c1.selectbox(tr("Method when artificials are needed", "الطريقة عند الحاجة لمتغيّرات اصطناعية"),
                          ["two-phase", "big-m"], key="or_lp_method",
                          format_func=lambda m: tr("Two-phase", "المرحلتان") if m == "two-phase"
                          else tr("Big-M (penalty)", "المعاقبة الكبرى"))
    rule = c2.selectbox(tr("Pivot rule", "قاعدة المحور"), ["dantzig", "bland"], key="or_lp_rule",
                        format_func=lambda r: tr("Dantzig (most negative)", "دانتزيج (الأكثر سلبية)")
                        if r == "dantzig" else tr("Bland (lowest index, no cycling)",
                                                  "بلاند (أصغر دليل، لا يدور"))
    show_steps = c3.checkbox(tr("Show every tableau", "عرض كل الجداول"), value=guided, key="or_lp_steps")
    if not st.button(tr("▶️ Solve", "▶️ حُلّ"), key="or_lp_run", type="primary"):
        st.info(tr("Write or load a model, then press Solve.", "اكتب أنموذجاً أو حمّل مثالاً ثم اضغط «حُلّ»."))
        return
    try:
        mod = lpm.parse(text)
    except ValueError as ex_:
        st.error(tr(f"The model could not be read: {ex_}", f"لم يتسنَّ قراءة الأنموذج: {ex_}"))
        return
    if mod.integer.any():
        st.warning(tr("This model declares integer variables. Solving it as a linear programme ignores "
                      "that; open the Integer programming page for the branch-and-bound answer.",
                      "هذا الأنموذج يعلن متغيّرات صحيحة، وحلّه برمجةً خطية يتجاهل ذلك؛ انتقل إلى صفحة "
                      "البرمجة الصحيحة للحصول على حل الفرع والحد."))
    with st.expander(tr("The model as read", "الأنموذج كما قُرئ"), expanded=guided):
        st.code(mod.written(), language=None)
        _table(_flat(mod.table()), digits=4)
    with st.spinner(tr("Solving…", "جارٍ الحل…")):
        sol = lpm.solve(mod, method=method, rule=rule)
    for n in sol.note:
        st.info(n)
    if sol.status != "optimal":
        st.error(tr(f"The problem is {sol.status}.", f"المسألة {'غير ممكنة' if sol.status == 'infeasible' else 'غير محدودة'}."))
        _insight(orr.interpret_lp(sol, _lang()))
        _table(sol.diagnostics)
        if sol.tableau.tableaux or sol.tableau.phase1_tableaux:
            with st.expander(tr("The tableaux that show it", "الجداول التي تبيّن ذلك"), expanded=True):
                _show_tableaux(sol.tableau)
        return
    cc = st.columns(4)
    cc[0].metric(tr("Optimal Z", "القيمة المثلى"), f"{sol.z:,.4g}")
    cc[1].metric(tr("Iterations", "التكرارات"), sol.tableau.iterations)
    cc[2].metric(tr("Binding constraints", "القيود المُلزِمة"), f"{len(sol.binding)} / {mod.m}")
    cc[3].metric(tr("Variables in use", "المتغيّرات المستخدمة"),
                 f"{int((np.abs(sol.x) > 1e-9).sum())} / {mod.n}")
    st.markdown("##### " + tr("The optimal plan", "الخطة المثلى"))
    _table(sol.variables)
    _lp_plan_chart(sol)
    st.markdown("##### " + tr("Shadow prices and sensitivity", "الأسعار الظلية وتحليل الحساسية"))
    if guided:
        st.caption(tr(
            "A shadow price is what one more unit of that resource would add to the objective — so it is "
            "the most you should pay for it. It holds only while the right-hand side stays inside the range "
            "beside it. Where 'unique' is false the vertex is degenerate: gaining a unit and losing one are "
            "not worth the same, and both figures are given.",
            "السعر الظلي هو ما تضيفه وحدة إضافية من المورد إلى دالة الهدف — فهو أقصى ما ينبغي أن تدفعه "
            "فيها. ولا يصحّ إلا ما دام الطرف الأيمن داخل المدى المجاور له. وحيث يكون «وحيد» غير متحقق "
            "فالحل منحلّ: فكسب وحدة وخسارتها لا يتساويان، والقيمتان معروضتان."))
    _table(sol.shadow)
    _lp_shadow_chart(sol)
    st.markdown("##### " + tr("Objective-coefficient ranging", "مدى معاملات دالة الهدف"))
    st.caption(tr("While a coefficient stays inside its range the optimal plan does not change — only the "
                  "value of Z does.",
                  "ما دام المعامل داخل مداه فالخطة المثلى لا تتغيّر — وإنما تتغيّر قيمة Z وحدها."))
    _table(sol.ranging_obj)
    st.markdown("##### " + tr("Diagnostics", "الفحوص"))
    _table(sol.diagnostics)
    if sol.alternates:
        with st.expander(tr("Alternative optimal plans", "خطط مثلى بديلة"), expanded=True):
            alt = pd.DataFrame([dict(zip(mod.names, a)) for a in sol.alternates])
            alt.insert(0, tr("plan", "الخطة"), [f"#{i + 2}" for i in range(len(alt))])
            alt[tr("Z", "Z")] = [float(mod.c @ a) for a in sol.alternates]
            _table(alt)
            st.caption(tr("Every one of these attains the same Z, so the choice can rest on criteria the "
                          "model does not contain — risk, habit, or a customer relationship.",
                          "كلها تبلغ القيمة نفسها، فيصحّ الاختيار بمعايير لا يحتويها الأنموذج — كالمخاطرة "
                          "أو العادة أو علاقة بعميل."))
    with st.expander(tr("The dual problem", "المسألة الثنائية"), expanded=guided):
        dmod = lpm.dual(mod)
        st.code(dmod.written(), language=None)
        st.caption(tr(
            "Each constraint of the primal becomes a dual variable whose optimal value is that "
            "constraint's shadow price, and each primal variable becomes a dual constraint. The two have "
            "the same optimal value — strong duality — and complementary slackness links them: a resource "
            "with spare capacity has a zero price, and an activity worth using earns exactly its cost in "
            "imputed resource value.",
            "يصير كل قيد في المسألة الأصلية متغيّراً ثنائياً قيمته المثلى هي السعر الظلي لذلك القيد، "
            "ويصير كل متغيّر أصلي قيداً ثنائياً. وللمسألتين القيمة المثلى نفسها — وهي الثنائية القوية — "
            "ويربط بينهما التراخي المتكامل: فالمورد ذو الطاقة العاطلة سعره صفر، والنشاط الذي يستحق "
            "التشغيل يكسب بالضبط ما يعادل تكلفته من القيمة المنسوبة للموارد."))
        _table(lpm.duality_table(mod, sol))
        dsol = lpm.solve(dmod, sensitivity=False)
        st.success(tr(f"The dual optimum is {dsol.z:,.6g} and the primal optimum is {sol.z:,.6g} — equal, "
                      "as strong duality requires.",
                      f"القيمة المثلى للثنائية {dsol.z:,.6g} وللأصلية {sol.z:,.6g} — متساويتان كما تقضي "
                      "الثنائية القوية."))
    if show_steps:
        with st.expander(tr("Simplex tableaux, step by step", "جداول السمبلكس خطوةً خطوة"), expanded=True):
            _show_tableaux(sol.tableau)
    if mod.n == 2:
        with st.expander(tr("The graphical method", "الحل البياني"), expanded=guided):
            _lp_graph(mod, sol)
    with st.expander(tr("Parametric programming — move one number and watch", "البرمجة البارامترية")):
        _lp_parametric(mod, sol)
    txt = orr.interpret_lp(sol, _lang())
    _insight(txt)
    meth, refs = _methodology("lp", sense=mod.sense, n=mod.n, m=mod.m, z=sol.z, binding=sol.binding,
                              method=sol.tableau.method,
                              degenerate=bool(len(sol.shadow) and not sol.shadow["unique"].all()),
                              alternates=bool(sol.alternates), tag="lp")
    _exports({tr("Plan", "الخطة"): sol.variables, tr("Shadow prices", "الأسعار الظلية"): sol.shadow,
              tr("Objective ranging", "مدى المعاملات"): sol.ranging_obj,
              tr("Diagnostics", "الفحوص"): sol.diagnostics,
              tr("Simplex steps", "خطوات السمبلكس"): sol.tableau.steps},
             "aetheris_lp", "or_lp", meth, refs, txt, tr("Linear programming", "البرمجة الخطية"))
    _code(orr.code("lp", sense=mod.sense, c=list(mod.c), A=[list(r) for r in mod.A],
                   rel=list(mod.rel), b=list(mod.b)), "or_lp_code")


def _show_tableaux(tab):
    if tab.phase1_tableaux:
        st.markdown("**" + tr("Phase 1 — find a feasible basis", "المرحلة الأولى — إيجاد أساس ممكن") + "**")
        for t in tab.phase1_tableaux:
            _one_tableau(t)
        st.markdown("**" + tr("Phase 2 — optimise the real objective",
                              "المرحلة الثانية — تحسين دالة الهدف الحقيقية") + "**")
    for t in tab.tableaux:
        _one_tableau(t)
    if len(tab.steps):
        st.markdown("**" + tr("Summary of the pivots", "ملخص المحاور") + "**")
        _table(tab.steps)


def _one_tableau(t):
    head = tr(f"Tableau {t['iteration'] + 1}", f"الجدول {t['iteration'] + 1}")
    if t.get("entering"):
        head += " — " + tr(f"{t['entering']} enters, {t['leaving']} leaves",
                           f"يدخل {t['entering']} ويخرج {t['leaving']}")
    else:
        head += " — " + tr("no negative reduced cost remains: optimal",
                           "لم تبقَ تكلفة مخفضة سالبة: الحل أمثل")
    st.markdown(f"*{head}*")
    show = t["table"].copy()
    if t.get("ratios") is not None:
        rat = list(t["ratios"]) + [np.nan]
        show[tr("ratio", "النسبة")] = rat
    _table(_flat(show), digits=4)
    if t.get("pivot"):
        row, col, piv = t["pivot"]
        st.caption(tr(f"Pivot element {piv:,.4g}; the minimum ratio picks row {row + 1}.",
                      f"عنصر المحور {piv:,.4g}؛ وأصغر نسبة تختار الصف {row + 1}."))


def _lp_plan_chart(sol):
    d = sol.variables[sol.variables["value"].abs() > 1e-9]
    if not len(d):
        return
    fig = go.Figure(go.Bar(x=d["Variable"].astype(str), y=d["value"].astype(float),
                           marker_color=PAL[0], text=[f"{v:,.4g}" for v in d["value"]],
                           textposition="outside"))
    ch.style_academic(fig, tr("The optimal plan", "الخطة المثلى"), x_title="",
                      y_title=tr("level", "المستوى"), rtl=is_ar())
    _chart(fig, "or_lp_plan", "lp_plan")


def _lp_shadow_chart(sol):
    d = sol.shadow.copy()
    if not len(d):
        return
    fig = go.Figure(go.Bar(x=d["Constraint"].astype(str), y=d["shadow price"].astype(float),
                           marker_color=[PAL[0] if b else "#bbb" for b in d["binding"]],
                           text=[f"{v:,.4g}" for v in d["shadow price"]], textposition="outside"))
    ch.style_academic(fig, tr("Shadow price of each constraint (grey = not binding)",
                              "السعر الظلي لكل قيد (الرمادي = غير مُلزِم)"),
                      x_title="", y_title=tr("value of one more unit", "قيمة وحدة إضافية"), rtl=is_ar())
    _chart(fig, "or_lp_shadow", "lp_shadow")


def _lp_graph(mod, sol):
    g = lpm.graphical(mod)
    fig = go.Figure()
    for i, ln in enumerate(g["lines"]):
        fig.add_trace(go.Scatter(x=ln["x"], y=ln["y"], mode="lines", name=str(ln["name"]),
                                 line=dict(color=PAL[i % len(PAL)], width=2)))
    hull = g["hull"]
    if len(hull) > 2:
        fig.add_trace(go.Scatter(x=list(hull["x"]) + [hull["x"].iloc[0]],
                                 y=list(hull["y"]) + [hull["y"].iloc[0]],
                                 fill="toself", mode="lines", fillcolor="rgba(70,130,180,0.18)",
                                 line=dict(color="rgba(70,130,180,0.5)"),
                                 name=tr("feasible region", "المنطقة الممكنة")))
    if g["iso"]:
        fig.add_trace(go.Scatter(x=g["iso"]["x"], y=g["iso"]["y"], mode="lines",
                                 line=dict(color="#c0392b", width=3, dash="dash"),
                                 name=tr(f"Z = {g['iso']['z']:,.4g}", f"Z = {g['iso']['z']:,.4g}")))
    if g["optimum"] is not None:
        fig.add_trace(go.Scatter(x=[g["optimum"]["x"]], y=[g["optimum"]["y"]], mode="markers+text",
                                 text=[tr("optimum", "الحل الأمثل")], textposition="top right",
                                 marker=dict(size=14, color="#c0392b", symbol="star"),
                                 name=tr("optimum", "الحل الأمثل")))
    fig.update_xaxes(range=[0, g["span"]])
    fig.update_yaxes(range=[0, g["span"]])
    ch.style_academic(fig, tr("The feasible region and the objective line",
                              "المنطقة الممكنة وخط دالة الهدف"),
                      x_title=mod.names[0], y_title=mod.names[1], rtl=False)
    _chart(fig, "or_lp_graph", "lp_graphical")
    st.caption(tr(
        "The optimum of a linear programme always sits at a corner of the feasible region, which is why the "
        "simplex method only ever visits corners. The dashed line is the objective at its optimal value: "
        "pushing it further in the improving direction would leave the region.",
        "يقع الحل الأمثل لأي برمجة خطية عند رأسٍ من رؤوس المنطقة الممكنة، ولهذا لا تزور طريقة السمبلكس "
        "إلا الرؤوس. والخط المتقطع هو دالة الهدف عند قيمتها المثلى: ودفعه أبعد في اتجاه التحسين يخرج عن "
        "المنطقة."))
    _table(_flat(g["vertices"].rename(columns={"x": mod.names[0], "y": mod.names[1]})))


def _lp_parametric(mod, sol):
    c1, c2, c3, c4 = st.columns(4)
    what = c1.radio(tr("Move", "حرّك"), ["rhs", "obj"], horizontal=True, key="or_lp_pwhat",
                    format_func=lambda w: tr("a right-hand side", "طرفاً أيمن") if w == "rhs"
                    else tr("an objective coefficient", "معامل هدف"))
    if what == "rhs":
        who = c2.selectbox(tr("Which constraint", "أي قيد"), list(range(mod.m)), key="or_lp_pwho",
                           format_func=lambda i: mod.rows[i])
        base = float(mod.b[who])
    else:
        who = c2.selectbox(tr("Which variable", "أي متغيّر"), list(range(mod.n)), key="or_lp_pwho2",
                           format_func=lambda j: mod.names[j])
        base = float(mod.c[who])
    span = abs(base) if abs(base) > 1e-9 else 10.0
    lo = float(c3.number_input(tr("From", "من"), value=max(0.0, base - span), key="or_lp_plo"))
    hi = float(c4.number_input(tr("To", "إلى"), value=base + span, key="or_lp_phi"))
    if hi <= lo:
        st.warning(tr("The upper end must exceed the lower.", "يجب أن يفوق الحد الأعلى الحد الأدنى."))
        return
    d = lpm.parametric(mod, what, int(who), lo, hi, steps=41)
    fig = ch.make_subplots(specs=[[{"secondary_y": True}]]) if hasattr(ch, "make_subplots") else None
    from plotly.subplots import make_subplots
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=d["value"], y=d["Z"], mode="lines", name="Z",
                             line=dict(color=PAL[0], width=3)), secondary_y=False)
    for i, nm in enumerate(mod.names):
        if nm in d:
            fig.add_trace(go.Scatter(x=d["value"], y=d[nm], mode="lines", name=str(nm),
                                     line=dict(color=PAL[(i + 1) % len(PAL)], width=2, dash="dot")),
                          secondary_y=True)
    for _, r in d[d.get("breakpoint", pd.Series(dtype=bool)).fillna(False)].iterrows():
        fig.add_vline(x=float(r["value"]), line_dash="dash", line_color="#c0392b", line_width=1)
    ch.style_academic(fig, tr("How the optimum moves", "كيف يتحرّك الحل الأمثل"),
                      x_title=(mod.rows[who] if what == "rhs" else mod.names[who]), y_title="Z",
                      rtl=is_ar())
    fig.update_yaxes(title_text=tr("variable level", "مستوى المتغيّر"), secondary_y=True)
    _chart(fig, "or_lp_param", "lp_parametric")
    nb = int(d.get("breakpoint", pd.Series(dtype=bool)).fillna(False).sum())
    st.caption(tr(
        f"Z is piecewise linear: each straight stretch is one optimal basis, and the {nb} dashed line(s) "
        "mark where the basis changes — which is exactly where the shadow price changes and the sensitivity "
        "range from the table above ends.",
        f"دالة Z خطية بالقطع: كل جزء مستقيم أساسٌ أمثل واحد، والخطوط المتقطعة ({nb}) تحدّد مواضع تغيّر "
        "الأساس — وهي بالضبط مواضع تغيّر السعر الظلي ونهاية مدى الحساسية في الجدول أعلاه."))
    _table(_flat(d[d.get("breakpoint", pd.Series(dtype=bool)).fillna(False)]) if nb else _flat(d.head(12)))


# ==========================================================
# 2. integer programming
# ==========================================================
def _int_page(guided):
    if guided:
        st.info(tr(
            "When a decision cannot be taken in fractions — how many machines to buy, which depots to "
            "open, whether to run a line at all — the variables must be whole numbers, and rounding the "
            "linear answer will not do: it can give a plan that breaks a constraint, or miss the best "
            "whole-number plan entirely. Branch and bound solves it properly by splitting a fractional "
            "variable into two cases and abandoning any branch whose own relaxation can no longer beat the "
            "best whole solution already found.",
            "عندما لا يقبل القرار التجزئة — كم آلةً تُشترى، وأي المخازن يُفتح، وهل يُشغَّل خط الإنتاج "
            "أصلاً — يجب أن تكون المتغيّرات أعداداً صحيحة، ولا يكفي تقريب الحل الخطي: فقد يعطي خطةً تخالف "
            "قيداً، أو يفوّت أفضل خطة صحيحة. وطريقة الفرع والحد تحلّها حلاً صحيحاً بتقسيم المتغيّر الكسري "
            "إلى حالتين وإهمال أي فرع يعجز ارتخاؤه عن التفوّق على أفضل حل صحيح وُجد بالفعل."))
    kind = st.radio(tr("Build it", "ابنِ الأنموذج"), ["write", "knapsack", "covering", "location",
                                                      "fixed"], horizontal=True, key="or_int_kind",
                    format_func=lambda k: {"write": tr("✍️ Write a model", "✍️ اكتب أنموذجاً"),
                                           "knapsack": tr("🎒 Knapsack", "🎒 الحقيبة"),
                                           "covering": tr("📍 Set covering", "📍 تغطية المجموعات"),
                                           "location": tr("🏭 Facility location", "🏭 تحديد المواقع"),
                                           "fixed": tr("💰 Fixed charge", "💰 التكلفة الثابتة")}[k])
    mod, family = (_int_written(), None) if kind == "write" else _int_family(kind)
    if mod is None:
        return
    family = family or ("knapsack" if kind == "knapsack" else
                        "set covering" if kind == "covering" else
                        "facility location" if kind == "location" else
                        "fixed charge" if kind == "fixed" else None)
    c1, c2, c3 = st.columns(3)
    rule = c1.selectbox(tr("Branch on", "فرِّع على"), ["most-fractional", "first"], key="or_int_rule",
                        format_func=lambda r: tr("the most fractional variable", "أكثر المتغيّرات كسرية")
                        if r == "most-fractional" else tr("the first fractional variable",
                                                          "أول متغيّر كسري"))
    search = c2.selectbox(tr("Explore", "استكشف"), ["best-first", "depth-first"], key="or_int_search",
                          format_func=lambda s: tr("best bound first (fewest nodes)",
                                                   "أفضل حدٍّ أولاً (أقل عدد عقد)")
                          if s == "best-first" else tr("depth first (finds a solution soonest)",
                                                       "في العمق أولاً (يجد حلاً أسرع)"))
    tree = c3.checkbox(tr("Record the tree", "تسجيل الشجرة"), value=True, key="or_int_tree")
    if not st.button(tr("▶️ Solve", "▶️ حُلّ"), key="or_int_run", type="primary"):
        st.info(tr("Set the model up, then press Solve.", "اضبط الأنموذج ثم اضغط «حُلّ»."))
        return
    with st.expander(tr("The model", "الأنموذج"), expanded=False):
        st.code(mod.written(), language=None)
    with st.spinner(tr("Branching…", "جارٍ التفريع…")):
        sol = mim.solve(mod, rule=rule, search=search, with_tree=tree)
    if sol.status != "optimal":
        st.error(tr(f"The problem is {sol.status}.", "المسألة غير قابلة للحل."))
        for n in sol.note:
            st.info(n)
        return
    cc = st.columns(4)
    cc[0].metric(tr("Integer optimum", "الأمثل الصحيح"), f"{sol.z:,.6g}")
    cc[1].metric(tr("Linear relaxation", "الارتخاء الخطي"), f"{sol.relaxation:,.6g}")
    cc[2].metric(tr("Price of integrality", "ثمن الصحة"), f"{100 * sol.gap:.2f}%")
    cc[3].metric(tr("Nodes examined", "العقد المفحوصة"), sol.tree.explored)
    st.markdown("##### " + tr("The decision", "القرار"))
    _table(sol.variables)
    chosen = sol.variables[(sol.variables["kind"] != "continuous") & (sol.variables["value"] > 0.5)]
    if len(chosen):
        st.success(tr("Selected: ", "المختار: ") + ", ".join(chosen["Variable"].astype(str)))
    _table(sol.constraints)
    if tree and len(sol.tree.table):
        st.markdown("##### " + tr("The branch-and-bound tree", "شجرة الفرع والحد"))
        if guided:
            st.caption(tr(
                "Read it from node 0 down. Each row is one linear relaxation; where it comes out fractional "
                "the variable is split in two. A branch is closed as soon as its bound cannot beat the best "
                "whole solution in hand — that pruning is what keeps the search finite.",
                "اقرأها من العقدة 0 نزولاً. كل سطر ارتخاءٌ خطي واحد؛ وحيث يخرج كسرياً يُقسَّم المتغيّر إلى "
                "قسمين. ويُغلق الفرع بمجرد أن يعجز حدّه عن التفوّق على أفضل حل صحيح متوافر — وهذا التقليم "
                "هو ما يُبقي البحث منتهياً."))
        _table(_flat(sol.tree.table), digits=4)
        _int_tree_chart(sol.tree, mod)
    for n in sol.note:
        st.info(n)
    with st.expander(tr("Gomory cutting planes — the other way to force integrality",
                        "قطوع جومري — الطريق الآخر لفرض الصحة")):
        st.caption(tr(
            "A cut is read off a row of the simplex tableau whose basic variable came out fractional: the "
            "fractional parts of that row must satisfy Σfⱼxⱼ ≥ f₀. It removes the fractional vertex without "
            "removing a single integer point, which is why adding it is valid. In practice a solver mixes "
            "cuts with branching; the method is shown because it explains where a cut comes from.",
            "يُقرأ القطع من صفٍّ في جدول السمبلكس خرج متغيّره الأساسي كسرياً: فالأجزاء الكسرية لذلك الصف "
            "يجب أن تحقّق Σfⱼxⱼ ≥ f₀. وهو يحذف الرأس الكسري دون أن يحذف نقطةً صحيحة واحدة، ولهذا كانت "
            "إضافته صحيحة. والحلّال في الواقع يخلط القطوع بالتفريع؛ وتُعرض الطريقة لأنها تشرح من أين "
            "يأتي القطع."))
        if st.button(tr("Add cuts", "أضف القطوع"), key="or_int_cuts"):
            try:
                g = mim.gomory(mod, rounds=8)
                _table(_flat(g["history"]), digits=4)
                st.info(g["note"])
            except (ValueError, np.linalg.LinAlgError) as ex_:
                st.warning(str(ex_))
    txt = _int_interpret(sol, mod)
    _insight(txt)
    meth, refs = _methodology("milp", n=mod.n, n_int=int(mod.integer.sum()),
                              n_bin=int(mod.binary.sum()), z=sol.z, relax=sol.relaxation,
                              gap=sol.gap, nodes=sol.tree.explored, family=family, tag="int")
    sheets = {tr("Decision", "القرار"): sol.variables, tr("Constraints", "القيود"): sol.constraints}
    if len(sol.tree.table):
        sheets[tr("B&B tree", "شجرة الفرع والحد")] = sol.tree.table
    _exports(sheets, "aetheris_integer", "or_int", meth, refs, txt,
             tr("Integer programming", "البرمجة الصحيحة"))
    _code(orr.code("milp", sense=mod.sense, c=list(mod.c), A=[list(r) for r in mod.A],
                   rel=list(mod.rel), b=list(mod.b)), "or_int_code")


def _int_interpret(sol, mod) -> str:
    used = sol.variables[sol.variables["value"].abs() > 1e-9]
    if is_ar():
        s = (f"بلغت القيمة الصحيحة المثلى {sol.z:,.6g}، في مقابل {sol.relaxation:,.6g} للارتخاء الخطي، "
             f"ففرقهما {100 * sol.gap:.2f}% هو ثمن عدم القابلية للتجزئة. والقرار: "
             + "، و".join(f"{r['Variable']} = {r['value']:,.6g}" for _, r in used.iterrows()) + ". ")
        if sol.tree.explored:
            s += (f"وفُحصت {sol.tree.explored} عقدة وأُغلقت {sol.tree.pruned} منها دون تفريع، "
                  "وهو ما يجعل البحث عملياً دون حصر كل التباديل. ")
        bind = sol.constraints[sol.constraints["binding"]]
        if len(bind):
            s += "والقيود المُلزِمة: " + "، و".join(bind["Constraint"].astype(str)) + ". "
        return s
    s = (f"The integer optimum is {sol.z:,.6g} against {sol.relaxation:,.6g} for the linear relaxation, so "
         f"indivisibility costs {100 * sol.gap:.2f}%. The decision is "
         + ", ".join(f"{r['Variable']} = {r['value']:,.6g}" for _, r in used.iterrows()) + ". ")
    if sol.tree.explored:
        s += (f"{sol.tree.explored} nodes were examined and {sol.tree.pruned} closed without branching, "
              "which is what makes the search practical rather than exhaustive. ")
    bind = sol.constraints[sol.constraints["binding"]]
    if len(bind):
        s += "Binding constraints: " + ", ".join(bind["Constraint"].astype(str)) + ". "
    return s


def _int_written():
    default = """# How many of each machine to buy, given a budget and floor space?
max 480 small + 1300 large
s.t.
budget: 12000 small + 38000 large <= 150000
space:      9 small +     27 large <= 135
crew:       1 small +      3 large <= 14
integer: small large"""
    text = st.text_area(tr("Model", "الأنموذج"), value=st.session_state.get("or_int_text", default),
                        height=190, key="or_int_text")
    st.caption(tr("Declare the whole-number variables with `integer:` or `binary:`.",
                  "أعلن المتغيّرات الصحيحة بـ`integer:` أو `binary:`."))
    try:
        mod = lpm.parse(text)
    except ValueError as ex_:
        st.error(tr(f"The model could not be read: {ex_}", f"لم يتسنَّ قراءة الأنموذج: {ex_}"))
        return None
    if not mod.integer.any():
        st.warning(tr("No integer variables are declared, so this will be solved as a linear programme.",
                      "لم تُعلن متغيّرات صحيحة، فسيُحل الأنموذج برمجةً خطية."))
    return mod


def _int_family(kind):
    if kind == "knapsack":
        d = _grid(pd.DataFrame({"item": ["irrigation pump", "cold store", "tractor", "seed drill",
                                         "solar panel"],
                                "value": [16.0, 22.0, 12.0, 8.0, 14.0],
                                "weight": [5.0, 7.0, 4.0, 3.0, 6.0]}), "or_knap_grid",
                   tr("Each item's value and what it uses of the capacity",
                      "قيمة كل بند وما يستهلكه من الطاقة"))
        cap = float(st.number_input(tr("Capacity", "الطاقة المتاحة"), value=14.0, key="or_knap_cap"))
        rep = st.checkbox(tr("An item may be taken more than once", "يمكن أخذ البند أكثر من مرة"),
                          value=False, key="or_knap_rep")
        if not _usable(d):
            return None, None
        d = d.dropna(subset=["value", "weight"])
        return mim.knapsack(d["value"], d["weight"], cap, d["item"].astype(str), bounded=rep), "knapsack"
    if kind == "covering":
        st.caption(tr("A 1 means that site covers that village. Choose the cheapest set covering them all.",
                      "الرقم 1 يعني أن الموقع يغطي تلك القرية. اختر أرخص مجموعة تغطيها جميعاً."))
        d = _grid(pd.DataFrame({"village": [f"v{i + 1}" for i in range(6)],
                                "A": [1, 1, 0, 0, 1, 0], "B": [1, 0, 1, 0, 0, 1],
                                "C": [0, 1, 1, 1, 0, 0], "D": [0, 0, 0, 1, 1, 1]}),
                  "or_cov_grid", height=250)
        costs = _grid(pd.DataFrame({"site": ["A", "B", "C", "D"], "cost": [3.0, 2.0, 4.0, 2.0]}),
                      "or_cov_cost", tr("Cost of opening each site", "تكلفة افتتاح كل موقع"), height=180)
        if not _usable(d) or not _usable(costs):
            return None, None
        sites = [c for c in d.columns if c != "village"]
        return mim.set_covering(d[sites].to_numpy(float), costs["cost"].to_numpy(float), sites,
                                d["village"].astype(str)), "set covering"
    if kind == "location":
        st.caption(tr("The cost of serving each client from each candidate site.",
                      "تكلفة خدمة كل عميل من كل موقع مرشَّح."))
        d = _grid(pd.DataFrame({"client": ["c1", "c2", "c3", "c4"],
                                "S1": [4.0, 5.0, 6.0, 8.0], "S2": [6.0, 4.0, 3.0, 5.0],
                                "S3": [9.0, 7.0, 4.0, 3.0]}), "or_loc_grid", height=220)
        f = _grid(pd.DataFrame({"site": ["S1", "S2", "S3"], "fixed cost": [12.0, 10.0, 14.0],
                                "capacity": [2.0, 2.0, 2.0]}), "or_loc_fixed",
                  tr("Opening cost and capacity of each site", "تكلفة الافتتاح وسعة كل موقع"), height=160)
        cap_on = st.checkbox(tr("Respect the capacities", "التزم بالسعات"), value=True, key="or_loc_cap")
        if not _usable(d) or not _usable(f):
            return None, None
        sites = [c for c in d.columns if c != "client"]
        return mim.facility_location(f["fixed cost"].to_numpy(float), d[sites].to_numpy(float),
                                     capacity=(f["capacity"].to_numpy(float) if cap_on else None),
                                     sites=sites, clients=d["client"].astype(str)), "facility location"
    d = _grid(pd.DataFrame({"plant": ["A", "B", "C"], "variable cost": [2.0, 3.0, 1.5],
                            "fixed cost": [50.0, 20.0, 80.0], "capacity": [40.0, 60.0, 100.0]}),
              "or_fix_grid", tr("Each plant's running cost, one-off cost and capacity",
                                "تكلفة تشغيل كل مصنع وتكلفته لمرة واحدة وسعته"), height=180)
    dem = float(st.number_input(tr("Total demand to meet", "إجمالي الطلب المطلوب تلبيته"), value=100.0,
                                key="or_fix_dem"))
    if not _usable(d):
        return None, None
    return mim.fixed_charge(d["variable cost"], d["fixed cost"], d["capacity"], dem,
                            d["plant"].astype(str)), "fixed charge"


def _int_tree_chart(tree, mod):
    t = tree.table
    if not len(t):
        return
    depth = t["depth"].to_numpy(float)
    order = {}
    xs = []
    for dd in depth:
        order[dd] = order.get(dd, 0) + 1
        xs.append(order[dd])
    fig = go.Figure()
    pos = {int(r["node"]): (xs[i], -float(r["depth"])) for i, (_, r) in enumerate(t.iterrows())}
    for _, r in t.iterrows():
        if r["parent"] != "" and int(r["parent"]) in pos:
            a, b = pos[int(r["parent"])], pos[int(r["node"])]
            fig.add_trace(go.Scatter(x=[a[0], b[0]], y=[a[1], b[1]], mode="lines",
                                     line=dict(color="#bbb", width=1), showlegend=False,
                                     hoverinfo="skip"))
    colour = ["#2e8b57" if "new best" in str(r["outcome"]) else
              "#c0392b" if "infeasible" in str(r["outcome"]) else
              "#999" if "pruned" in str(r["outcome"]) else PAL[0] for _, r in t.iterrows()]
    fig.add_trace(go.Scatter(x=[pos[int(r["node"])][0] for _, r in t.iterrows()],
                             y=[pos[int(r["node"])][1] for _, r in t.iterrows()],
                             mode="markers+text",
                             text=[str(int(r["node"])) for _, r in t.iterrows()],
                             textposition="middle center",
                             marker=dict(size=30, color=colour, line=dict(width=1, color="#fff")),
                             hovertext=[f"{r['restriction']}<br>Z = {r['relaxation Z']:,.4g}"
                                        f"<br>{r['outcome']}" for _, r in t.iterrows()],
                             hoverinfo="text", showlegend=False))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    ch.style_academic(fig, tr("The search tree (green = a new best, grey = pruned, red = infeasible)",
                              "شجرة البحث (أخضر = أفضل جديد، رمادي = مقلَّم، أحمر = غير ممكن)"),
                      x_title="", y_title="", rtl=False)
    fig.update_layout(height=120 + 95 * int(depth.max() + 1))
    _chart(fig, "or_int_treefig", "bnb_tree")


# ==========================================================
# 3. transportation, transshipment and assignment
# ==========================================================
def _tr_page(guided):
    sub = st.radio(tr("Problem", "المسألة"), ["transport", "transship", "assign"], horizontal=True,
                   key="or_tr_sub",
                   format_func=lambda s: {"transport": tr("🚚 Transportation", "🚚 النقل"),
                                          "transship": tr("🔄 Transshipment", "🔄 الشحن العابر"),
                                          "assign": tr("🤝 Assignment", "🤝 التخصيص")}[s])
    {"transport": _tr_transport, "transship": _tr_transship, "assign": _tr_assign}[sub](guided)


def _tr_transport(guided):
    if guided:
        st.info(tr(
            "Ship from several sources to several destinations at least cost. The special structure lets it "
            "be solved in a table instead of a full simplex: first an initial allocation (three rules are "
            "offered, and comparing them is instructive), then the MODI test, which prices every unused "
            "route and reallocates round a closed loop wherever a cheaper one exists.",
            "النقل من عدة مصادر إلى عدة جهات بأقل تكلفة. وتسمح بنية المسألة الخاصة بحلّها في جدول بدلاً من "
            "سمبلكس كامل: أولاً توزيع ابتدائي (وتُعرض ثلاث قواعد، ومقارنتها مفيدة)، ثم اختبار MODI الذي "
            "يسعّر كل مسار غير مستخدم ويعيد التوزيع حول حلقة مغلقة حيث يوجد أرخص منه."))
    n_s = int(st.number_input(tr("Sources", "عدد المصادر"), 2, 10, 3, key="or_tr_ns"))
    n_d = int(st.number_input(tr("Destinations", "عدد الجهات"), 2, 10, 4, key="or_tr_nd"))
    base = pd.DataFrame(
        [[10, 2, 20, 11], [12, 7, 9, 20], [4, 14, 16, 18]][:n_s],
        columns=[f"D{j + 1}" for j in range(4)][:n_d],
        index=[f"S{i + 1}" for i in range(3)][:n_s]) if (n_s <= 3 and n_d <= 4) else pd.DataFrame(
        np.full((n_s, n_d), 10.0), columns=[f"D{j + 1}" for j in range(n_d)],
        index=[f"S{i + 1}" for i in range(n_s)])
    base = base.reindex(index=[f"S{i + 1}" for i in range(n_s)],
                        columns=[f"D{j + 1}" for j in range(n_d)]).fillna(10.0)
    grid = base.copy()
    grid["supply"] = ([15, 25, 10] + [20] * n_s)[:n_s]
    grid = grid.reset_index(names="source")
    ed = st.data_editor(grid, key="or_tr_grid", width="stretch", height=min(60 + 38 * n_s, 420))
    dem = st.data_editor(pd.DataFrame({"destination": list(base.columns),
                                       "demand": ([5, 15, 15, 15] + [15] * n_d)[:n_d]}),
                         key="or_tr_dem", width="stretch", height=min(60 + 38 * n_d, 300))
    c1, c2, c3 = st.columns(3)
    sense = c1.radio(tr("Objective", "الهدف"), ["min", "max"], horizontal=True, key="or_tr_sense",
                     format_func=lambda s: tr("minimise cost", "تصغير التكلفة") if s == "min"
                     else tr("maximise profit", "تعظيم الربح"))
    start = c2.selectbox(tr("Initial allocation", "التوزيع الابتدائي"),
                         ["vogel", "least cost", "nw"], key="or_tr_start",
                         format_func=lambda s: {"vogel": tr("Vogel's approximation", "فوجل التقريبية"),
                                                "least cost": tr("least cost", "أقل تكلفة"),
                                                "nw": tr("north-west corner", "الركن الشمالي الغربي")}[s])
    banned = c3.text_input(tr("Prohibited routes (e.g. S1-D3, S2-D1)", "مسارات ممنوعة (مثل S1-D3)"),
                           key="or_tr_ban")
    if not st.button(tr("▶️ Solve", "▶️ حُلّ"), key="or_tr_run", type="primary"):
        return
    try:
        cost = ed[[c for c in ed.columns if c not in ("source", "supply")]].to_numpy(float)
        supply = ed["supply"].to_numpy(float)
        demand = dem["demand"].to_numpy(float)
        src = ed["source"].astype(str).tolist()
        snk = dem["destination"].astype(str).tolist()
        prob = np.zeros(cost.shape, bool)
        for tok in str(banned).replace(",", " ").split():
            if "-" in tok:
                a, b = tok.split("-", 1)
                if a.strip() in src and b.strip() in snk:
                    prob[src.index(a.strip()), snk.index(b.strip())] = True
        p = trp.problem(cost, supply, demand, src, snk, sense, prob)
        sol = trp.modi(p, start=start)
    except (ValueError, KeyError, IndexError) as ex_:
        st.error(str(ex_))
        return
    cc = st.columns(4)
    cc[0].metric(tr("Total cost", "الإجمالي") if sense == "min" else tr("Total profit", "إجمالي الربح"),
                 f"{sol.total:,.4g}")
    cc[1].metric(tr("MODI iterations", "تكرارات MODI"), len(sol.iterations))
    cc[2].metric(tr("Routes used", "المسارات المستخدمة"),
                 int((sol.X.to_numpy(float) > 1e-9).sum()))
    cc[3].metric(tr("Balanced", "متوازنة"),
                 tr("yes", "نعم") if not (p.dummy_source or p.dummy_sink) else tr("with a dummy", "بصوري"))
    st.markdown("##### " + tr("The problem as set up", "المسألة كما صِيغت"))
    _table(_flat(p.table()))
    st.markdown("##### " + tr(f"Initial allocation — {sol.start['method']}",
                              f"التوزيع الابتدائي — {sol.start['method']}"))
    _table(_flat(sol.start["steps"]))
    st.markdown("##### " + tr("The optimal plan", "الخطة المثلى"))
    _table(_flat(sol.X))
    _tr_heat(sol, p)
    if sol.iterations:
        st.markdown("##### " + tr("MODI, iteration by iteration", "MODI تكرارةً بعد تكرارة"))
        _table(_flat(pd.DataFrame(sol.iterations)))
        if guided:
            st.caption(tr(
                "The improvement index of an unused route is its cost minus the two potentials, cᵢⱼ − uᵢ − "
                "vⱼ. A negative index means shipping that way is cheaper than the current plan, and θ is "
                "how many units can be moved round the loop before a cell empties.",
                "مؤشر التحسين لمسار غير مستخدم هو تكلفته ناقص الجهدين، cᵢⱼ − uᵢ − vⱼ. والمؤشر السالب يعني "
                "أن النقل عبره أرخص من الخطة الحالية، وθ هو عدد الوحدات التي يمكن نقلها حول الحلقة قبل أن "
                "تفرُغ خلية."))
    with st.expander(tr("Potentials and improvement indices at each stage",
                        "الجهود ومؤشرات التحسين في كل مرحلة"), expanded=False):
        for t in sol.tables:
            head = tr(f"Table {t['iteration'] + 1}", f"الجدول {t['iteration'] + 1}")
            if t.get("entering"):
                head += " — " + tr(f"{t['entering']} enters", f"يدخل {t['entering']}")
            else:
                head += " — " + tr("no negative index remains: optimal", "لم يبقَ مؤشر سالب: الحل أمثل")
            st.markdown(f"*{head}*  ·  " + tr(f"total {t['total']:,.4g}", f"الإجمالي {t['total']:,.4g}"))
            _table(_flat(t["allocation"]))
            _table(_flat(t["improvement"]))
    with st.expander(tr("The three starting rules compared", "مقارنة قواعد البداية الثلاث"), expanded=guided):
        _table(_flat(trp.compare_starts(p)))
        st.caption(tr(
            "North-west corner ignores cost entirely, which is why it is quickest by hand and usually "
            "furthest from the optimum. Vogel's rule allocates where missing the cheapest route would hurt "
            "most, and often lands on the optimum outright — all three reach the same answer, but not with "
            "the same amount of work.",
            "تتجاهل قاعدة الركن الشمالي الغربي التكلفة تماماً، ولذلك كانت أسرعها يدوياً وأبعدها عن الأمثل "
            "عادةً. وتوزّع قاعدة فوجل حيث يكون فوات أرخص مسار أشدّ ضرراً، وكثيراً ما تصل إلى الأمثل مباشرة "
            "— والثلاث تبلغ الجواب نفسه، لكن لا بالقدر نفسه من العمل."))
    for n in sol.note:
        st.info(n)
    st.caption(tr(f"Confirmed against a network simplex: {sol.reference:,.6g}.",
                  f"تحقّق في مقابل سمبلكس الشبكات: {sol.reference:,.6g}."))
    txt = orr.interpret_transport(sol, _lang())
    _insight(txt)
    meth, refs = _methodology("transport", m=len(src), n=len(snk), total=sol.total, sense=sense,
                              start=start, iterations=len(sol.iterations),
                              balanced=not (p.dummy_source or p.dummy_sink),
                              degenerate=sol.degenerate, alternate=sol.alternate,
                              prohibited=bool(prob.any()), tag="tr")
    _exports({tr("Plan", "الخطة"): sol.X, tr("Initial", "الابتدائي"): sol.start["steps"],
              tr("MODI", "MODI"): pd.DataFrame(sol.iterations),
              tr("Starting rules", "قواعد البداية"): trp.compare_starts(p)},
             "aetheris_transport", "or_tr", meth, refs, txt, tr("Transportation", "مسألة النقل"))
    _code(orr.code("transport", cost=cost.tolist(), supply=supply.tolist(), demand=demand.tolist()),
          "or_tr_code")


def _tr_heat(sol, p):
    X = sol.X.to_numpy(float)
    fig = go.Figure(go.Heatmap(z=X, x=list(sol.X.columns), y=list(sol.X.index),
                               colorscale="Blues", showscale=True,
                               text=[[f"{v:,.4g}" if v > 1e-9 else "" for v in row] for row in X],
                               texttemplate="%{text}", hovertemplate="%{y} → %{x}: %{z}<extra></extra>"))
    ch.style_academic(fig, tr("Units shipped on each route", "الوحدات المنقولة على كل مسار"),
                      x_title=tr("destination", "الجهة"), y_title=tr("source", "المصدر"), rtl=False)
    fig.update_yaxes(autorange="reversed")
    _chart(fig, "or_tr_heat", "transport_plan")


def _tr_transship(guided):
    if guided:
        st.info(tr(
            "Goods may pass through an intermediate point on the way, so every node can both receive and "
            "send. Give the cost between every pair of nodes; a node that only passes goods through has "
            "neither supply nor demand of its own.",
            "قد تمرّ السلع بنقطة وسيطة في الطريق، فيكون لكل عقدة أن تستقبل وأن تُرسل. أعطِ التكلفة بين كل "
            "زوج من العقد؛ والعقدة التي لا تفعل إلا التمرير لا عرض لها ولا طلب."))
    k = int(st.number_input(tr("Nodes", "عدد العقد"), 3, 8, 4, key="or_ts_k"))
    nm = [f"N{i + 1}" for i in range(k)]
    default = np.full((k, k), 5.0)
    np.fill_diagonal(default, 0.0)
    if k == 4:
        default = np.array([[0, 3, 2, 99], [3, 0, 1, 9], [2, 1, 0, 4], [99, 9, 4, 0]], float)
    grid = pd.DataFrame(default, index=nm, columns=nm).reset_index(names="node")
    ed = st.data_editor(grid, key="or_ts_grid", width="stretch", height=min(60 + 38 * k, 380))
    bal = st.data_editor(pd.DataFrame({"node": nm,
                                       "supply": ([60, 40] + [0] * k)[:k],
                                       "demand": ([0] * (k - 1) + [100])[:k]}),
                         key="or_ts_bal", width="stretch", height=min(60 + 38 * k, 320))
    if not st.button(tr("▶️ Solve", "▶️ حُلّ"), key="or_ts_run", type="primary"):
        return
    try:
        C = ed[nm].to_numpy(float)
        sup = {r["node"]: float(r["supply"]) for _, r in bal.iterrows() if float(r["supply"]) > 0}
        dem = {r["node"]: float(r["demand"]) for _, r in bal.iterrows() if float(r["demand"]) > 0}
        res = trp.transshipment(C, sup, dem, nodes=nm)
    except (ValueError, KeyError) as ex_:
        st.error(str(ex_))
        return
    st.metric(tr("Total cost", "التكلفة الكلية"), f"{res['total']:,.4g}")
    st.markdown("##### " + tr("Shipments", "الشحنات"))
    _table(_flat(res["shipments"]))
    st.markdown("##### " + tr("What each node does", "ما تفعله كل عقدة"))
    _table(_flat(res["nodes"]))
    for n in res["note"]:
        st.info(n)
    txt = orr.interpret_transport(res["solution"], _lang())
    _insight(txt)
    meth, refs = _methodology("transport", m=k, n=k, total=res["total"], sense="min",
                              start="least cost", iterations=len(res["solution"].iterations),
                              balanced=True, tag="ts")
    _exports({tr("Shipments", "الشحنات"): res["shipments"], tr("Nodes", "العقد"): res["nodes"]},
             "aetheris_transshipment", "or_ts", meth, refs, txt,
             tr("Transshipment", "الشحن العابر"))


def _tr_assign(guided):
    if guided:
        st.info(tr(
            "Match each agent to exactly one task at least total cost. The Hungarian method does it by "
            "turning the costs into opportunity costs — subtract the smallest element of each row, then of "
            "each column — until an assignment can be made entirely among the zeros.",
            "طابِق كل عامل بمهمة واحدة بأقل إجمالي. وتفعل الطريقة المجرية ذلك بتحويل التكاليف إلى تكاليف "
            "فرصة — طرح أصغر عنصر في كل صف ثم في كل عمود — حتى يصير التخصيص ممكناً كله على الأصفار."))
    n_a = int(st.number_input(tr("Agents", "عدد العاملين"), 2, 10, 4, key="or_as_na"))
    n_t = int(st.number_input(tr("Tasks", "عدد المهام"), 2, 10, 4, key="or_as_nt"))
    d0 = np.array([[13, 4, 7, 6], [1, 11, 5, 4], [6, 7, 2, 8], [1, 3, 5, 9]], float)
    M = np.full((n_a, n_t), 5.0)
    M[:min(4, n_a), :min(4, n_t)] = d0[:min(4, n_a), :min(4, n_t)]
    ag = [f"A{i + 1}" for i in range(n_a)]
    tk = [f"T{j + 1}" for j in range(n_t)]
    ed = st.data_editor(pd.DataFrame(M, index=ag, columns=tk).reset_index(names="agent"),
                        key="or_as_grid", width="stretch", height=min(60 + 38 * n_a, 400))
    c1, c2 = st.columns(2)
    sense = c1.radio(tr("Objective", "الهدف"), ["min", "max"], horizontal=True, key="or_as_sense",
                     format_func=lambda s: tr("minimise cost", "تصغير التكلفة") if s == "min"
                     else tr("maximise profit", "تعظيم الربح"))
    banned = c2.text_input(tr("Forbidden pairs (e.g. A1-T2)", "أزواج ممنوعة (مثل A1-T2)"), key="or_as_ban")
    if not st.button(tr("▶️ Solve", "▶️ حُلّ"), key="or_as_run", type="primary"):
        return
    try:
        C = ed[tk].to_numpy(float)
        agents = ed["agent"].astype(str).tolist()
        prob = np.zeros(C.shape, bool)
        for tok in str(banned).replace(",", " ").split():
            if "-" in tok:
                a, b = tok.split("-", 1)
                if a.strip() in agents and b.strip() in tk:
                    prob[agents.index(a.strip()), tk.index(b.strip())] = True
        a = trp.assignment(C, agents, tk, sense, prob)
    except (ValueError, KeyError, IndexError) as ex_:
        st.error(str(ex_))
        return
    st.metric(tr("Total", "الإجمالي"), f"{a.total:,.4g}")
    st.markdown("##### " + tr("The matching", "التطابق"))
    _table(_flat(a.pairs))
    _as_chart(a)
    st.markdown("##### " + tr("The Hungarian method, step by step", "الطريقة المجرية خطوةً خطوة"))
    for stp in a.steps:
        st.markdown(f"**{tr('Step', 'الخطوة')} {stp['step']}** — {stp['what']}")
        _table(_flat(stp["matrix"]))
        if stp.get("rows covered") is not None:
            st.caption(tr(f"Rows covered: {', '.join(map(str, stp['rows covered'])) or '—'}; "
                          f"columns covered: {', '.join(map(str, stp['columns covered'])) or '—'}.",
                          f"الصفوف المغطاة: {'، '.join(map(str, stp['rows covered'])) or '—'}؛ "
                          f"الأعمدة المغطاة: {'، '.join(map(str, stp['columns covered'])) or '—'}."))
    for n in a.note:
        st.info(n)
    txt = _as_interpret(a)
    _insight(txt)
    meth, refs = _methodology("assignment", k=len(a.reduced), total=a.total, sense=sense,
                              balanced=(n_a == n_t), alternate=a.alternate, tag="as")
    _exports({tr("Matching", "التطابق"): a.pairs, tr("Cost matrix", "مصفوفة التكاليف"): a.cost,
              tr("Reduced matrix", "المصفوفة المخفضة"): a.reduced},
             "aetheris_assignment", "or_as", meth, refs, txt, tr("Assignment", "مسألة التخصيص"))
    _code(orr.code("assignment", cost=C.tolist()), "or_as_code")


def _as_interpret(a) -> str:
    real = a.pairs[a.pairs["assigned"]]
    if is_ar():
        s = (f"بلغ الإجمالي الأمثل {a.total:,.4g}، والتطابق: "
             + "، و".join(f"{r['agent']} ← {r['task']} ({r['cost']:,.4g})" for _, r in real.iterrows())
             + ". ")
        idle = a.pairs[~a.pairs["assigned"]]
        if len(idle):
            s += "ولم يُخصَّص: " + "، و".join(
                f"{r['agent']}" if str(r["task"]).startswith("dummy") else f"{r['task']}"
                for _, r in idle.iterrows()) + ". "
        if a.alternate:
            s += "ويوجد تطابق آخر بالإجمالي نفسه. "
        return s
    s = (f"The optimal total is {a.total:,.4g}, matching "
         + ", ".join(f"{r['agent']} → {r['task']} ({r['cost']:,.4g})" for _, r in real.iterrows()) + ". ")
    idle = a.pairs[~a.pairs["assigned"]]
    if len(idle):
        s += "Left unassigned: " + ", ".join(
            f"{r['agent']}" if str(r["task"]).startswith("dummy") else f"{r['task']}"
            for _, r in idle.iterrows()) + ". "
    if a.alternate:
        s += "Another matching achieves the same total. "
    return s


def _as_chart(a):
    real = a.pairs[a.pairs["assigned"]]
    if not len(real):
        return
    fig = go.Figure(go.Bar(x=[f"{r['agent']} → {r['task']}" for _, r in real.iterrows()],
                           y=real["cost"].astype(float), marker_color=PAL[0],
                           text=[f"{v:,.4g}" for v in real["cost"]], textposition="outside"))
    ch.style_academic(fig, tr("The chosen matching", "التطابق المختار"), x_title="",
                      y_title=tr("cost", "التكلفة"), rtl=is_ar())
    _chart(fig, "or_as_chart", "assignment")


# ==========================================================
# 4. networks
# ==========================================================
_NET_EXAMPLES = {
    "road network": pd.DataFrame({"from": ["1", "1", "2", "2", "3", "3", "4", "4", "5"],
                                  "to": ["2", "3", "3", "4", "4", "5", "5", "6", "6"],
                                  "weight": [4, 2, 5, 10, 3, 8, 4, 11, 9],
                                  "capacity": [4, 2, 5, 10, 3, 8, 4, 11, 9]}),
    "pipeline": pd.DataFrame({"from": ["s", "s", "a", "a", "b", "b", "c", "c", "d"],
                              "to": ["a", "b", "b", "c", "c", "d", "t", "d", "t"],
                              "weight": [2, 3, 1, 4, 2, 5, 3, 1, 2],
                              "capacity": [10, 10, 2, 4, 8, 9, 10, 6, 10]}),
}


def _nw_page(guided):
    if guided:
        st.info(tr(
            "A network is a set of nodes joined by arcs, each with a weight — a distance, a cost, a "
            "capacity. Four questions are asked of it: what is the cheapest route between two points, what "
            "is the cheapest set of links that connects everything, how much can flow from one point to "
            "another, and what is the cheapest way to move a required flow.",
            "الشبكة مجموعة عقد تصلها أقواس، لكل قوس وزن — مسافة أو تكلفة أو سعة. وتُسأل عنها أربعة أسئلة: "
            "ما أرخص طريق بين نقطتين، وما أرخص مجموعة وصلات تربط الكل، وكم يمكن أن يتدفق من نقطة إلى "
            "أخرى، وما أرخص طريقة لنقل تدفق مطلوب."))
    c1, c2 = st.columns([1, 2])
    with c1:
        ex = st.selectbox(tr("Example network", "شبكة مثال"), list(_NET_EXAMPLES), key="or_nw_ex")
        if st.button(tr("↩️ Load", "↩️ تحميل"), key="or_nw_load"):
            st.session_state["or_nw_edges"] = _NET_EXAMPLES[ex].copy()
        directed = st.checkbox(tr("Directed (one-way arcs)", "موجَّهة (أقواس باتجاه واحد)"), value=True,
                               key="or_nw_dir")
    with c2:
        ed = st.data_editor(st.session_state.get("or_nw_edges", _NET_EXAMPLES["road network"]).copy(),
                            key="or_nw_grid", width="stretch", num_rows="dynamic", height=300)
    try:
        g = nwk.graph(ed.dropna(subset=["from", "to"]), directed=directed)
    except ValueError as ex_:
        st.error(str(ex_))
        return
    task = st.radio(tr("Question", "السؤال"),
                    ["shortest", "allpairs", "mst", "flow", "mincost"], horizontal=True, key="or_nw_task",
                    format_func=lambda t: {"shortest": tr("🧭 Shortest path", "🧭 أقصر مسار"),
                                           "allpairs": tr("🗺️ All pairs", "🗺️ كل الأزواج"),
                                           "mst": tr("🌳 Spanning tree", "🌳 الشجرة الممتدة"),
                                           "flow": tr("🌊 Maximum flow", "🌊 أقصى تدفق"),
                                           "mincost": tr("💸 Min-cost flow", "💸 التدفق الأقل تكلفة")}[t])
    _nw_picture(g, None, tr("The network", "الشبكة"), "or_nw_pic")
    if task == "shortest":
        c1, c2 = st.columns(2)
        s = c1.selectbox(tr("From", "من"), g.nodes, key="or_nw_s")
        t = c2.selectbox(tr("To", "إلى"), g.nodes, index=len(g.nodes) - 1, key="or_nw_t")
        r = nwk.dijkstra(g, s, t)
        st.metric(tr("Shortest distance", "أقصر مسافة"),
                  f"{r.get('length', float('nan')):,.4g}" if r.get("path") else tr("unreachable", "غير قابل للوصول"))
        if r.get("path"):
            st.success(tr("Route: ", "الطريق: ") + " → ".join(r["path"]))
            _nw_picture(g, [(r["path"][i], r["path"][i + 1]) for i in range(len(r["path"]) - 1)],
                        tr("The shortest route", "أقصر طريق"), "or_nw_sp")
        _table(_flat(r["table"]))
        if guided:
            st.caption(tr(
                "At each pass the nearest unsettled node is settled and the arcs leaving it are relaxed; "
                "once settled, a label never changes. That argument needs non-negative weights, which is "
                "why a negative arc sends the work to Bellman-Ford instead.",
                "في كل مرور تُثبَّت أقرب عقدة غير مثبَّتة وتُرخى الأقواس الخارجة منها؛ وبعد التثبيت لا "
                "تتغيّر التسمية. وهذه الحجة تستلزم أوزاناً غير سالبة، ولذلك يحوّل القوس السالب العمل إلى "
                "خوارزمية بلمان-فورد."))
        _table(_flat(r["steps"].drop(columns=["labels"], errors="ignore")))
        for n in r.get("note", []):
            st.info(n)
        task_name, value = "shortest path", r.get("length", np.nan)
    elif task == "allpairs":
        fw = nwk.floyd_warshall(g)
        st.markdown("##### " + tr("Shortest distance between every pair", "أقصر مسافة بين كل زوج"))
        _table(_flat(fw["distance"]))
        with st.expander(tr("Round by round, admitting one intermediate node at a time",
                            "دورةً بدورة، بإدخال عقدة وسيطة واحدة في كل مرة")):
            for rd in fw["rounds"]:
                st.markdown(tr(f"*through {rd['through']} — {rd['improved']} pair(s) improved*",
                               f"*عبر {rd['through']} — تحسّن {rd['improved']} زوجاً*"))
                _table(_flat(rd["matrix"]))
        for n in fw.get("note", []):
            st.warning(n)
        task_name, value = "all pairs", float(np.nanmax(fw["distance"].to_numpy(float)[
            np.isfinite(fw["distance"].to_numpy(float))]))
    elif task == "mst":
        pm = nwk.prim(nwk.graph(ed.dropna(subset=["from", "to"]), directed=False))
        kr = nwk.kruskal(nwk.graph(ed.dropna(subset=["from", "to"]), directed=False))
        cc = st.columns(3)
        cc[0].metric(tr("Prim total", "إجمالي بريم"), f"{pm['total']:,.4g}")
        cc[1].metric(tr("Kruskal total", "إجمالي كروسكال"), f"{kr['total']:,.4g}")
        cc[2].metric(tr("Connected", "متصلة"), tr("yes", "نعم") if kr["connected"] else tr("no", "لا"))
        if not kr["connected"]:
            st.warning(tr("The graph is not connected, so no spanning tree covers every node; what is "
                          "shown is a spanning forest of the pieces.",
                          "الشبكة غير متصلة، فلا توجد شجرة ممتدة تغطي كل العقد؛ والمعروض غابة ممتدة "
                          "لأجزائها."))
        _nw_picture(nwk.graph(ed.dropna(subset=["from", "to"]), directed=False),
                    [(r["from"], r["to"]) for _, r in kr["edges"].iterrows()],
                    tr("The minimum spanning tree", "أصغر شجرة ممتدة"), "or_nw_mst")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**" + tr("Prim — grow one tree", "بريم — تنمية شجرة واحدة") + "**")
            _table(_flat(pm["steps"]))
        with c2:
            st.markdown("**" + tr("Kruskal — cheapest edge anywhere",
                                  "كروسكال — أرخص حرف في أي مكان") + "**")
            _table(_flat(kr["steps"]))
        if guided:
            st.caption(tr(
                "The two reach the same total by different routes, and the same tree whenever no two edges "
                "tie — which makes each a check on the other when working by hand.",
                "تبلغ الطريقتان الإجمالي نفسه بطريقين مختلفين، والشجرة نفسها متى لم يتساوَ حرفان — فتكون "
                "كل منهما تحقّقاً من الأخرى عند العمل اليدوي."))
        task_name, value = "spanning tree", kr["total"]
    elif task == "flow":
        c1, c2 = st.columns(2)
        s = c1.selectbox(tr("Source", "المصدر"), g.nodes, key="or_nw_fs")
        t = c2.selectbox(tr("Sink", "المصرف"), g.nodes, index=len(g.nodes) - 1, key="or_nw_ft")
        if s == t:
            st.warning(tr("The source and the sink must differ.", "يجب أن يختلف المصدر عن المصرف."))
            return
        r = nwk.max_flow(g, s, t)
        cc = st.columns(3)
        cc[0].metric(tr("Maximum flow", "أقصى تدفق"), f"{r['value']:,.4g}")
        cc[1].metric(tr("Minimum cut capacity", "سعة أصغر قطع"), f"{r['cut capacity']:,.4g}")
        cc[2].metric(tr("They agree", "متساويان"), tr("yes", "نعم") if r["verified"] else tr("no", "لا"))
        _nw_picture(g, [(x["from"], x["to"]) for _, x in r["arcs"].iterrows() if x["flow"] > 1e-9],
                    tr("Arcs carrying flow", "الأقواس التي تحمل تدفقاً"), "or_nw_flow",
                    labels={(x["from"], x["to"]): f"{x['flow']:,.4g}/{x['capacity']:,.4g}"
                            for _, x in r["arcs"].iterrows()})
        st.markdown("##### " + tr("Augmenting paths", "مسارات التزايد"))
        _table(_flat(r["paths"]))
        st.markdown("##### " + tr("Arc by arc", "قوساً بقوس"))
        _table(_flat(r["arcs"]))
        st.markdown("##### " + tr("The minimum cut", "أصغر قطع"))
        _table(_flat(r["cut"]))
        st.caption(tr(
            f"The cut separates {{{', '.join(r['source side'])}}} from {{{', '.join(r['sink side'])}}}. Its "
            "capacity equals the flow, which proves no larger flow exists — and it names exactly the arcs "
            "that would have to be widened to carry more.",
            f"يفصل القطع {{{'، '.join(r['source side'])}}} عن {{{'، '.join(r['sink side'])}}}. وتساوي "
            "سعته قيمة التدفق، وهو برهان أن لا تدفق أكبر — ويسمّي بالضبط الأقواس التي يلزم توسيعها "
            "لنقل المزيد."))
        for n in r["note"]:
            st.info(n)
        task_name, value = "max flow", r["value"]
    else:
        st.caption(tr("Positive is a supply, negative a demand; they must sum to zero.",
                      "الموجب عرضٌ والسالب طلبٌ، ومجموعهما يجب أن يكون صفراً."))
        feasible = nwk.max_flow(g, g.nodes[0], g.nodes[-1])["value"] if len(g.nodes) > 1 else 0.0
        want = float(st.number_input(
            tr("Flow to send from the first node to the last", "التدفق المطلوب من أول عقدة إلى آخرها"),
            0.0, value=float(feasible), key="or_nw_want",
            help=tr(f"At most {feasible:,.4g} can be carried by these capacities.",
                    f"لا تحمل هذه السعات أكثر من {feasible:,.4g}.")))
        bal = st.data_editor(pd.DataFrame({"node": g.nodes,
                                           "supply (+) / demand (−)":
                                           [want] + [0.0] * (len(g.nodes) - 2) + [-want]}),
                             key="or_nw_bal", width="stretch", height=min(60 + 38 * len(g.nodes), 320))
        r = nwk.min_cost_flow(g, {r0["node"]: float(r0["supply (+) / demand (−)"])
                                  for _, r0 in bal.iterrows()})
        if r["status"] != "optimal":
            st.error(r["note"][0])
            return
        st.metric(tr("Least total cost", "أقل تكلفة كلية"), f"{r['total']:,.4g}")
        _nw_picture(g, [(x["from"], x["to"]) for _, x in r["arcs"].iterrows() if x["flow"] > 1e-9],
                    tr("The cheapest routing", "أرخص توجيه"), "or_nw_mcf",
                    labels={(x["from"], x["to"]): f"{x['flow']:,.4g}"
                            for _, x in r["arcs"].iterrows() if x["flow"] > 1e-9})
        _table(_flat(r["arcs"]))
        _table(_flat(r["node prices"]))
        for n in r["note"]:
            st.info(n)
        task_name, value = "min cost flow", r["total"]
    meth, refs = _methodology("network", task=task_name, nodes=len(g.nodes), edges=len(g.edges),
                              value=value, tag=task)
    _exports({tr("Edges", "الأقواس"): g.edges}, f"aetheris_network_{task}", f"or_nw_{task}",
             meth, refs, meth, tr("Network models", "نماذج الشبكات"))
    _code(orr.code("network", edges=[tuple(x) for x in
                                     g.edges[["from", "to", "weight"]].to_numpy().tolist()],
                   source=g.nodes[0], sink=g.nodes[-1]), f"or_nw_code_{task}")


def _nw_picture(g, highlight, title, key, labels=None):
    """Lay the network out on a circle and draw it, with the chosen arcs picked out."""
    nodes = g.nodes
    k = len(nodes)
    ang = np.linspace(np.pi / 2, np.pi / 2 + 2 * np.pi, k, endpoint=False)
    pos = {n: (float(np.cos(a)), float(np.sin(a))) for n, a in zip(nodes, ang)}
    hl = {(str(a), str(b)) for a, b in (highlight or [])}
    hl |= {(b, a) for a, b in hl} if not g.directed else set()
    fig = go.Figure()
    for _, e in g.edges.iterrows():
        a, b = pos[str(e["from"])], pos[str(e["to"])]
        on = (str(e["from"]), str(e["to"])) in hl
        fig.add_trace(go.Scatter(x=[a[0], b[0]], y=[a[1], b[1]], mode="lines",
                                 line=dict(color=PAL[0] if on else "#ccc", width=4 if on else 1.5),
                                 showlegend=False, hoverinfo="skip"))
        lab = (labels or {}).get((str(e["from"]), str(e["to"])), f"{float(e['weight']):,.4g}")
        fig.add_annotation(x=(a[0] + b[0]) / 2, y=(a[1] + b[1]) / 2, text=str(lab), showarrow=False,
                           font=dict(size=11, color="#333" if on else "#888"),
                           bgcolor="rgba(255,255,255,0.75)")
    fig.add_trace(go.Scatter(x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes],
                             mode="markers+text", text=nodes, textposition="middle center",
                             marker=dict(size=36, color="#eef3f9", line=dict(width=2, color=PAL[0])),
                             showlegend=False, hoverinfo="text"))
    fig.update_xaxes(visible=False, range=[-1.35, 1.35])
    fig.update_yaxes(visible=False, range=[-1.35, 1.35], scaleanchor="x")
    ch.style_academic(fig, title, x_title="", y_title="", rtl=False)
    fig.update_layout(height=430)
    _chart(fig, key, "network")


# ==========================================================
# 5. project management
# ==========================================================
_PJ_EXAMPLE = pd.DataFrame({
    "activity": ["A", "B", "C", "D", "E", "F", "G"],
    "duration": [4.0, 8.0, 6.0, 9.0, 4.0, 5.0, 3.0],
    "predecessors": ["", "A", "A", "B", "C", "C", "D,E,F"],
    "optimistic": [2.0, 6.0, 4.0, 7.0, 2.0, 3.0, 2.0],
    "most likely": [4.0, 8.0, 6.0, 9.0, 4.0, 5.0, 3.0],
    "pessimistic": [8.0, 12.0, 10.0, 13.0, 8.0, 9.0, 6.0],
    "cost": [2100.0, 5000.0, 3600.0, 3200.0, 1800.0, 2400.0, 900.0],
    "crash duration": [3.0, 6.0, 4.0, 7.0, 2.0, 4.0, 2.0],
    "crash cost": [2600.0, 6400.0, 4800.0, 3900.0, 2400.0, 3000.0, 1300.0],
    "resource": [4.0, 6.0, 3.0, 5.0, 2.0, 4.0, 3.0]})


def _pj_page(guided):
    if guided:
        st.info(tr(
            "List the activities, how long each takes and what must finish before it can start. A forward "
            "pass then gives the earliest each can start, a backward pass the latest, and the difference is "
            "the float. Activities with no float form the critical path, and the project is exactly as long "
            "as that path. With three-point estimates the schedule can also be given a probability, and a "
            "Monte Carlo will say how optimistic that probability is.",
            "اذكر الأنشطة ومدة كل منها وما يجب أن ينتهي قبل أن يبدأ. ثم يعطي المرور الأمامي أبكر بداية "
            "لكل نشاط، والمرور الخلفي أقصاها تأخيراً، والفرق هو الفائض. والأنشطة التي لا فائض لها تكوّن "
            "المسار الحرج، ومدة المشروع تساوي طول ذلك المسار بالضبط. ومع التقديرات الثلاثية يمكن إعطاء "
            "الجدول احتمالاً، وتبيّن محاكاة مونت كارلو مدى تفاؤل ذلك الاحتمال."))
    if st.button(tr("↩️ Load the example project", "↩️ تحميل المشروع المثال"), key="or_pj_load"):
        st.session_state["or_pj_acts"] = _PJ_EXAMPLE.copy()
    ed = st.data_editor(st.session_state.get("or_pj_acts", _PJ_EXAMPLE).copy(), key="or_pj_grid",
                        width="stretch", num_rows="dynamic", height=330)
    st.caption(tr(
        "`predecessors` takes a comma-separated list. The three estimates are needed only for PERT and the "
        "simulation; `cost`, `crash duration` and `crash cost` only for crashing; `resource` only for "
        "levelling.",
        "عمود `predecessors` يأخذ قائمةً مفصولة بفواصل. والتقديرات الثلاثية لازمة لـPERT والمحاكاة فقط؛ "
        "وأعمدة `cost` و`crash duration` و`crash cost` للضغط فقط؛ و`resource` للتسوية فقط."))
    try:
        acts = ed.dropna(subset=["activity"]).copy()
        acts["activity"] = acts["activity"].astype(str)
        has_pert = {"optimistic", "most likely", "pessimistic"} <= set(acts.columns) and \
            not acts[["optimistic", "most likely", "pessimistic"]].isna().any().any()
        target = None
        if has_pert:
            target = float(st.number_input(tr("Target completion date", "الموعد المستهدف للإنجاز"),
                                           value=float(np.ceil(nwk.critical_path(acts).duration)),
                                           key="or_pj_target"))
        p = nwk.critical_path(acts, target=target)
    except ValueError as ex_:
        st.error(str(ex_))
        return
    cc = st.columns(4)
    cc[0].metric(tr("Project duration", "مدة المشروع"), f"{p.duration:,.4g}")
    cc[1].metric(tr("Critical activities", "الأنشطة الحرجة"), f"{len(p.critical)} / {len(p.schedule)}")
    cc[2].metric(tr("Paths", "عدد المسارات"), len(p.paths))
    cc[3].metric(tr("Critical paths", "المسارات الحرجة"), int(p.paths["critical"].sum()))
    st.success(tr("Critical path: ", "المسار الحرج: ") + " → ".join(map(str, p.critical)))
    st.markdown("##### " + tr("The schedule", "الجدول الزمني"))
    _table(p.schedule)
    if guided:
        st.caption(tr(
            "Total float is how long an activity may slip before the project does; free float how long "
            "before the next activity does. They differ when several activities share a successor — then "
            "slipping one eats into the others' room, which is why a plan should be managed on free float "
            "and reported on total.",
            "الفائض الكلي هو ما يتأخره النشاط قبل أن يتأخر المشروع، والفائض الحر ما يتأخره قبل أن يتأخر "
            "النشاط التالي. ويختلفان حين تشترك عدة أنشطة في نشاطٍ لاحق — فتأخير أحدها يأكل من سعة "
            "الأخرى، ولهذا تُدار الخطة بالفائض الحر وتُعرض بالكلي."))
    _pj_gantt(p)
    st.markdown("##### " + tr("Every path through the network", "كل المسارات في الشبكة"))
    _table(_flat(p.paths))
    for n in p.note:
        st.info(n)
    tabs = st.tabs([tr("📈 PERT", "📈 PERT"), tr("🎲 Simulation", "🎲 المحاكاة"),
                    tr("⚡ Crashing", "⚡ ضغط المشروع"), tr("👷 Resources", "👷 الموارد")])
    with tabs[0], guard():
        _pj_pert(p, has_pert, target, guided)
    with tabs[1], guard():
        _pj_sim(acts, has_pert, target, guided)
    with tabs[2], guard():
        _pj_crash(acts, p, guided)
    with tabs[3], guard():
        _pj_res(p, acts, guided)
    txt = orr.interpret_project(p, _lang())
    _insight(txt)
    meth, refs = _methodology("cpm", n=len(p.schedule), duration=p.duration, critical=p.critical,
                              pert=has_pert, target=target,
                              prob=(p.pert.get("probability") if p.pert else None),
                              sd=(p.pert.get("std dev") if p.pert else None), tag="pj")
    sheets = {tr("Schedule", "الجدول"): p.schedule, tr("Paths", "المسارات"): p.paths}
    if p.pert:
        sheets[tr("PERT", "PERT")] = p.pert["estimates"]
    _exports(sheets, "aetheris_project", "or_pj", meth, refs, txt,
             tr("Project scheduling", "جدولة المشروعات"))
    _code(orr.code("cpm", activities=[(r["activity"], r["duration"], r["predecessors"])
                                      for _, r in acts.iterrows()]), "or_pj_code")


def _pj_gantt(p):
    sched = p.schedule
    fig = go.Figure()
    for _, r in sched.iloc[::-1].iterrows():
        fig.add_trace(go.Bar(y=[str(r["activity"])], x=[float(r["duration"])], base=[float(r["ES"])],
                             orientation="h", marker_color="#c0392b" if r["critical"] else PAL[0],
                             showlegend=False,
                             hovertemplate=f"{r['activity']}: {r['ES']:g} → {r['EF']:g}"
                                           f"<br>float {r['total float']:g}<extra></extra>"))
        if r["total float"] > 1e-9:
            fig.add_trace(go.Bar(y=[str(r["activity"])], x=[float(r["total float"])],
                                 base=[float(r["EF"])], orientation="h",
                                 marker_color="rgba(150,150,150,0.35)", showlegend=False,
                                 hovertemplate=f"float {r['total float']:g}<extra></extra>"))
    fig.update_layout(barmode="overlay")
    ch.style_academic(fig, tr("Gantt chart — red is critical, grey is float",
                              "مخطط جانت — الأحمر حرج والرمادي فائض"),
                      x_title=tr("time", "الزمن"), y_title="", rtl=is_ar())
    _chart(fig, "or_pj_gantt", "gantt")


def _pj_pert(p, has_pert, target, guided):
    if not has_pert:
        st.info(tr("Fill the optimistic, most likely and pessimistic columns to use PERT.",
                   "املأ أعمدة المتفائل والأكثر احتمالاً والمتشائم لاستخدام PERT."))
        return
    pe = p.pert
    cc = st.columns(4)
    cc[0].metric(tr("Expected duration", "المدة المتوقعة"), f"{pe['duration']:,.4g}")
    cc[1].metric(tr("Std dev of the path", "انحراف المسار"), f"{pe['std dev']:,.4g}")
    if pe.get("probability") is not None:
        cc[2].metric(tr(f"P(finish by {target:g})", f"احتمال الإنجاز بحلول {target:g}"),
                     f"{100 * pe['probability']:.1f}%")
    cc[3].metric(tr("95% date", "موعد 95%"), f"{pe['needed for confidence']:,.4g}")
    _table(pe["estimates"])
    _pj_pert_chart(pe, target)
    st.markdown("##### " + tr("Dates for a given confidence", "المواعيد عند ثقة معينة"))
    _table(_flat(pd.DataFrame({tr("confidence", "الثقة"): list(pe["date for probability"]),
                               tr("date", "الموعد"): list(pe["date for probability"].values())})))
    st.markdown("##### " + tr("Every path, not only the critical one", "كل مسار لا الحرج وحده"))
    _table(_flat(pe["by path"]))
    if pe.get("note"):
        st.warning(pe["note"][0])
    if guided:
        st.caption(tr(
            "PERT takes the project duration to be normal with the mean and variance of the critical path. "
            "That ignores every other path, so when a second path is nearly as long the real risk of "
            "overrunning is higher than the figure above. The simulation tab answers the question properly.",
            "تفترض PERT أن مدة المشروع اعتدالية بمتوسط المسار الحرج وتباينه. وهذا يهمل كل مسار آخر، فإذا "
            "قارب مسارٌ ثانٍ المسار الحرج في الطول كان خطر التجاوز الحقيقي أعلى من الرقم أعلاه. ويجيب "
            "تبويب المحاكاة عن السؤال إجابةً صحيحة."))


def _pj_pert_chart(pe, target):
    from scipy import stats as sstats
    mu, sd = pe["duration"], pe["std dev"]
    if sd <= 0:
        return
    xs = np.linspace(mu - 4 * sd, mu + 4 * sd, 300)
    ys = sstats.norm.pdf(xs, mu, sd)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=PAL[0], width=3),
                             name=tr("duration", "المدة")))
    if target is not None:
        keep = xs <= target
        fig.add_trace(go.Scatter(x=xs[keep], y=ys[keep], fill="tozeroy", mode="none",
                                 fillcolor="rgba(70,130,180,0.3)",
                                 name=tr(f"P(≤ {target:g})", f"احتمال ≤ {target:g}")))
        fig.add_vline(x=float(target), line_dash="dash", line_color="#c0392b")
    fig.add_vline(x=float(mu), line_dash="dot", line_color="#333")
    ch.style_academic(fig, tr("The distribution PERT assumes for the project duration",
                              "التوزيع الذي تفترضه PERT لمدة المشروع"),
                      x_title=tr("duration", "المدة"), y_title=tr("density", "الكثافة"), rtl=is_ar())
    _chart(fig, "or_pj_pert", "pert")


def _pj_sim(acts, has_pert, target, guided):
    if not has_pert:
        st.info(tr("The simulation needs the three estimates.", "تحتاج المحاكاة إلى التقديرات الثلاثية."))
        return
    c1, c2, c3 = st.columns(3)
    n = int(c1.number_input(tr("Draws", "عدد السحبات"), 500, 100000, 10000, step=500, key="or_pj_n"))
    dist = c2.selectbox(tr("Activity distribution", "توزيع مدة النشاط"), ["pert", "triangular", "uniform"],
                        key="or_pj_dist",
                        format_func=lambda d: {"pert": tr("PERT beta", "بيتا PERT"),
                                               "triangular": tr("triangular", "مثلثي"),
                                               "uniform": tr("uniform", "منتظم")}[d])
    seed = int(c3.number_input(tr("Seed", "البذرة"), 1, 10**6, 20250, key="or_pj_seed"))
    if not st.button(tr("🎲 Run the simulation", "🎲 نفّذ المحاكاة"), key="or_pj_sim"):
        return
    with st.spinner(tr("Simulating…", "جارٍ المحاكاة…")):
        sim = nwk.simulate_project(acts, n=n, seed=seed, target=target, distribution=dist)
    cc = st.columns(4)
    cc[0].metric(tr("Deterministic", "الحتمي"), f"{sim['deterministic']:,.4g}")
    cc[1].metric(tr("Simulated mean", "متوسط المحاكاة"), f"{sim['mean']:,.4g}",
                 delta=f"{sim['mean'] - sim['deterministic']:+,.3g}")
    cc[2].metric(tr("Std dev", "الانحراف المعياري"), f"{sim['std dev']:,.4g}")
    if sim.get("probability") is not None:
        cc[3].metric(tr(f"P(≤ {target:g})", f"احتمال ≤ {target:g}"), f"{100 * sim['probability']:.1f}%")
    fig = go.Figure(go.Histogram(x=sim["draws"], nbinsx=50, marker_color=PAL[0],
                                 name=tr("simulated", "المحاكاة")))
    fig.add_vline(x=float(sim["deterministic"]), line_dash="dash", line_color="#c0392b",
                  annotation_text=tr("CPM duration", "مدة المسار الحرج"))
    if target is not None:
        fig.add_vline(x=float(target), line_dash="dot", line_color="#2e8b57",
                      annotation_text=tr("target", "الموعد المستهدف"))
    ch.style_academic(fig, tr("How long the project actually takes, over many draws",
                              "المدة الفعلية للمشروع عبر سحبات كثيرة"),
                      x_title=tr("duration", "المدة"), y_title=tr("frequency", "التكرار"), rtl=is_ar())
    _chart(fig, "or_pj_hist", "schedule_risk")
    _table(_flat(pd.DataFrame({tr("percentile", "المئين"): list(sim["percentiles"]),
                               tr("duration", "المدة"): list(sim["percentiles"].values())})))
    st.markdown("##### " + tr("How often each activity is critical", "نسبة كون كل نشاط حرجاً"))
    _table(sim["criticality"])
    for nt in sim["note"]:
        st.info(nt)
    if guided:
        st.caption(tr(
            "Manage by this column rather than the single critical path: an activity critical in most draws "
            "deserves attention whether or not it is critical at the expected durations.",
            "أدِر بهذا العمود لا بالمسار الحرج الواحد: فالنشاط الحرج في معظم السحبات يستحق الاهتمام سواء "
            "كان حرجاً عند المدد المتوقعة أو لا."))


def _pj_crash(acts, p, guided):
    need = {"cost", "crash duration", "crash cost"}
    if not need <= set(acts.columns) or acts[list(need)].isna().any().any():
        st.info(tr("Crashing needs a cost, a crash duration and a crash cost for every activity.",
                   "يحتاج الضغط إلى تكلفة ومدة ضغط وتكلفة ضغط لكل نشاط."))
        return
    floor = nwk._crash_floor(nwk._activity_table(acts))
    c1, c2 = st.columns(2)
    how = c1.radio(tr("Set", "حدّد"), ["target", "budget"], horizontal=True, key="or_pj_how",
                   format_func=lambda h: tr("a target duration", "مدةً مستهدفة") if h == "target"
                   else tr("a budget for the extra cost", "موازنةً للتكلفة الإضافية"))
    if how == "target":
        val = float(c2.number_input(tr("Finish by", "الإنجاز بحلول"), min_value=float(floor),
                                    max_value=float(p.duration), value=float(max(floor,
                                                                                 p.duration - 2)),
                                    key="or_pj_ct"))
        r = nwk.crash(acts, target=val)
    else:
        val = float(c2.number_input(tr("Spend at most", "الإنفاق الأقصى"), min_value=0.0, value=1000.0,
                                    key="or_pj_cb"))
        r = nwk.crash(acts, budget=val)
    st.caption(tr(f"Fully crashed, the project still takes {floor:,.4g}.",
                  f"بضغط كل الأنشطة إلى أقصى حدّ يبقى المشروع {floor:,.4g}."))
    if r["status"] != "optimal":
        st.error(r["note"][0])
        _table(_flat(r["rates"]))
        return
    cc = st.columns(4)
    cc[0].metric(tr("Duration", "المدة"), f"{r['duration']:,.4g}",
                 delta=f"{r['duration'] - r['normal duration']:+,.3g}")
    cc[1].metric(tr("Extra cost", "التكلفة الإضافية"), f"{r['extra cost']:,.2f}")
    cc[2].metric(tr("Total cost", "التكلفة الكلية"), f"{r['total cost']:,.2f}")
    cc[3].metric(tr("Normal cost", "التكلفة العادية"), f"{r['normal cost']:,.2f}")
    st.markdown("##### " + tr("Cost of shortening each activity", "تكلفة ضغط كل نشاط"))
    _table(_flat(r["rates"]))
    st.markdown("##### " + tr("What to shorten", "ما الذي يُضغط"))
    _table(_flat(r["plan"]))
    if len(r["curve"]):
        _pj_curve(r)
    st.success(tr("Critical after crashing: ", "الحرج بعد الضغط: ") + " → ".join(map(str, r["critical after"])))
    _table(r["schedule"])
    for n in r["note"]:
        st.info(n)
    if guided:
        st.caption(tr(
            "Only an activity on a critical path is worth shortening, and each period bought may make a "
            "second path critical — after which shortening the first alone buys nothing. That is why the "
            "choice is made as a linear programme over all the paths at once rather than by crashing the "
            "cheapest critical activity again and again.",
            "لا يستحق الضغط إلا نشاطٌ على مسار حرج، وكل فترة تُشترى قد تجعل مساراً ثانياً حرجاً — فلا "
            "يُجدي بعدها ضغط الأول وحده. ولهذا صِيغ الاختيار برمجةً خطية على كل المسارات معاً لا بضغط "
            "أرخص نشاط حرج مرةً بعد مرة."))
    meth, refs = _methodology("crash", normal=r["normal duration"], target=r["duration"],
                              extra=r["extra cost"], total=r["total cost"], tag="crash")
    _exports({tr("Rates", "المعدلات"): r["rates"], tr("Plan", "خطة الضغط"): r["plan"],
              tr("Curve", "المنحنى"): r["curve"]}, "aetheris_crash", "or_crash", meth, refs,
             r["note"][0], tr("Project crashing", "ضغط المشروع"))


def _pj_curve(r):
    d = r["curve"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d["duration"], y=d["total cost"], mode="lines+markers",
                             line=dict(color=PAL[0], width=3), name=tr("total cost", "التكلفة الكلية")))
    fig.add_trace(go.Scatter(x=[r["duration"]], y=[r["total cost"]], mode="markers",
                             marker=dict(size=14, color="#c0392b", symbol="star"),
                             name=tr("chosen point", "النقطة المختارة")))
    ch.style_academic(fig, tr("The time-cost curve: least cost of each attainable duration",
                              "منحنى الوقت-التكلفة: أقل تكلفة لكل مدة ممكنة"),
                      x_title=tr("duration", "المدة"), y_title=tr("total cost", "التكلفة الكلية"),
                      rtl=is_ar())
    _chart(fig, "or_pj_curve", "time_cost")
    st.caption(tr(
        "Read it against whatever the delay itself costs: where the curve is steeper than the penalty for "
        "being late, shortening further is not worth it.",
        "اقرأه في مقابل ما يكلّفه التأخير نفسه: فحيث يكون المنحنى أحدّ ميلاً من غرامة التأخير لا يستحق "
        "المزيد من الضغط."))


def _pj_res(p, acts, guided):
    if "resource" not in acts.columns or acts["resource"].isna().all():
        st.info(tr("Add a 'resource' column — how much of the resource each activity uses per period.",
                   "أضف عمود `resource` — مقدار ما يستهلكه كل نشاط من الموارد في الفترة."))
        return
    prof = nwk.resource_profile(p)
    cc = st.columns(3)
    cc[0].metric(tr("Peak requirement", "ذروة الاحتياج"), f"{prof['peak']:,.4g}")
    cc[1].metric(tr("Average", "المتوسط"), f"{prof['average']:,.4g}")
    cc[2].metric(tr("Peak / average", "الذروة ÷ المتوسط"),
                 f"{prof['peak'] / max(prof['average'], 1e-9):,.2f}")
    cap = st.number_input(tr("Resource available per period (0 = no limit)",
                             "المتاح من الموارد في الفترة (0 = بلا حد)"), 0.0, value=0.0, key="or_pj_cap")
    lv = nwk.level_resources(p, cap=(float(cap) if cap > 0 else None))
    fig = go.Figure()
    fig.add_trace(go.Bar(x=lv["profile"]["period"], y=lv["profile"]["before levelling"],
                         name=tr("as early as possible", "في أبكر وقت"), marker_color="#ccc"))
    fig.add_trace(go.Bar(x=lv["profile"]["period"], y=lv["profile"]["after levelling"],
                         name=tr("after levelling", "بعد التسوية"), marker_color=PAL[0]))
    if cap > 0:
        fig.add_hline(y=float(cap), line_dash="dash", line_color="#c0392b",
                      annotation_text=tr("available", "المتاح"))
    fig.update_layout(barmode="overlay")
    ch.style_academic(fig, tr("Resource required in each period", "الموارد المطلوبة في كل فترة"),
                      x_title=tr("period", "الفترة"), y_title=tr("resource", "الموارد"), rtl=is_ar())
    _chart(fig, "or_pj_res", "resource_profile")
    cc = st.columns(2)
    cc[0].metric(tr("Peak before", "الذروة قبل"), f"{lv['peak before']:,.4g}")
    cc[1].metric(tr("Peak after", "الذروة بعد"), f"{lv['peak after']:,.4g}")
    if len(lv["moves"]):
        st.markdown("##### " + tr("Activities shifted within their float",
                                  "الأنشطة التي أُزيحت داخل فائضها"))
        _table(_flat(lv["moves"]))
    _table(_flat(lv["schedule"][["activity", "ES", "LS", "total float", "levelled start", "shifted by"]]))
    for n in lv["note"]:
        st.info(n)
    if guided:
        st.caption(tr(
            "Levelling moves only activities that have float, so the finish date never slips; it simply "
            "uses the slack the critical path leaves elsewhere to flatten the peak. If the peak still "
            "exceeds what is available, either the project must be extended or more resource found.",
            "لا تُحرّك التسوية إلا الأنشطة التي لها فائض، فلا يتأخر الموعد النهائي أبداً؛ وإنما تستخدم "
            "السعة التي يتركها المسار الحرج في غيره لتسطيح الذروة. وإذا بقيت الذروة فوق المتاح فلا بد من "
            "تمديد المشروع أو توفير موارد أكثر."))


# ==========================================================
# 6. inventory  (v2.0.1)
# ==========================================================
def _inv_page(guided):
    if guided:
        st.info(tr(
            "How much to order, and when. The order quantity balances two costs that pull against each "
            "other — ordering often is expensive in order costs, ordering rarely in holding — and the "
            "optimum is where the two are equal. When demand is uncertain a second question arises: how "
            "much to hold as a buffer, which is a decision about how often you are willing to run out.",
            "كم تطلب، ومتى. فكمية الطلب توازن بين تكلفتين تتنازعان — فتكرار الطلب مكلف في تكاليف الطلب، "
            "وتقليله مكلف في التخزين — والحل الأمثل حيث تتساويان. وإذا كان الطلب غير مؤكد نشأ سؤال ثانٍ: "
            "كم تحتفظ احتياطاً، وهو قرارٌ في عدد المرات التي تقبل أن تنفد فيها."))
    sub = st.radio(tr("Model", "الأنموذج"), ["eoq", "stochastic", "newsvendor", "abc"],
                   horizontal=True, key="or_inv_sub",
                   format_func=lambda s: {"eoq": tr("📏 Order quantity (EOQ family)",
                                                    "📏 كمية الطلب (عائلة EOQ)"),
                                          "stochastic": tr("🛡️ Reorder point & safety stock",
                                                           "🛡️ نقطة إعادة الطلب ومخزون الأمان"),
                                          "newsvendor": tr("📰 Newsvendor (one period)",
                                                           "📰 بائع الصحف (فترة واحدة)"),
                                          "abc": tr("🔤 ABC / VED", "🔤 تصنيف ABC و VED")}[s])
    {"eoq": _inv_eoq, "stochastic": _inv_stoch, "newsvendor": _inv_news, "abc": _inv_abc}[sub](guided)


def _inv_eoq(guided):
    kind = st.radio(tr("Which case", "أي حالة"), ["basic", "production", "backorder", "discount", "multi"],
                    horizontal=True, key="or_eoq_kind",
                    format_func=lambda k: {"basic": tr("plain EOQ", "الكمية الاقتصادية"),
                                           "production": tr("made in batches (EPQ)", "الإنتاج بدفعات"),
                                           "backorder": tr("shortages allowed", "يُسمح بالعجز"),
                                           "discount": tr("quantity discount", "خصم الكمية"),
                                           "multi": tr("several items, one limit",
                                                       "عدة أصناف ومورد محدود")}[k])
    if kind == "multi":
        _inv_multi(guided)
        return
    if kind == "discount":
        _inv_discount(guided)
        return
    c1, c2, c3, c4 = st.columns(4)
    D = float(c1.number_input(tr("Demand per period", "الطلب في الفترة"), 1.0, value=12000.0,
                              key="or_eoq_d"))
    S = float(c2.number_input(tr("Cost per order", "تكلفة الطلب الواحد"), 0.01, value=150.0,
                              key="or_eoq_s"))
    H = float(c3.number_input(tr("Holding cost per unit per period", "تكلفة تخزين الوحدة في الفترة"),
                              0.0001, value=4.5, key="or_eoq_h"))
    uc = float(c4.number_input(tr("Unit purchase cost (optional)", "تكلفة شراء الوحدة (اختياري)"), 0.0,
                               value=0.0, key="or_eoq_c"))
    extra = {}
    if kind == "production":
        extra["P"] = float(st.number_input(tr("Production rate per period", "معدل الإنتاج في الفترة"),
                                           D + 0.01, value=max(20000.0, D * 1.6), key="or_eoq_p"))
    if kind == "backorder":
        extra["B"] = float(st.number_input(tr("Shortage cost per unit per period",
                                              "تكلفة العجز للوحدة في الفترة"), 0.0001, value=12.0,
                                           key="or_eoq_b"))
    lead = float(st.number_input(tr("Lead time (same units as the period)",
                                    "فترة التوريد (بوحدات الفترة نفسها)"), 0.0, value=0.0,
                                 key="or_eoq_l"))
    try:
        if kind == "production":
            r = ivy.epq(D, S, H, extra["P"], uc)
        elif kind == "backorder":
            r = ivy.eoq_backorders(D, S, H, extra["B"], uc)
        else:
            r = ivy.eoq(D, S, H, uc, lead_time=lead)
    except ValueError as ex_:
        st.error(str(ex_))
        return
    cc = st.columns(4)
    cc[0].metric(tr("Order quantity Q*", "الكمية المثلى"), f"{r.quantity:,.2f}")
    cc[1].metric(tr("Orders per period", "عدد الطلبات"), f"{r.orders:,.3f}")
    cc[2].metric(tr("Cycle length", "طول الدورة"), f"{r.cycle:,.4f}")
    cc[3].metric(tr("Total cost", "التكلفة الكلية"), f"{r.total:,.2f}")
    _table(_flat(r.table), digits=4)
    _inv_curve(r)
    for n in r.note:
        st.info(n)
    with st.expander(tr("What if a different quantity is ordered?", "وماذا لو طُلبت كمية أخرى؟"),
                     expanded=guided):
        used = float(st.number_input(tr("Quantity actually ordered", "الكمية المطلوبة فعلاً"), 1.0,
                                     value=float(np.round(r.quantity / 100) * 100 or r.quantity),
                                     key="or_eoq_used"))
        sv = ivy.sensitivity(D, S, H, used)
        st.metric(tr("Extra cost", "التكلفة الإضافية"), f"{sv['extra cost %']:.3f}%")
        _table(_flat(sv["table"]))
        st.caption(sv["note"][0])
    txt = _inv_interpret(r, kind)
    _insight(txt)
    meth, refs = _methodology("eoq", module=srp, model={"basic": "EOQ", "production": "EPQ",
                                                        "backorder": "EOQ with backorders"}[kind],
                              Q=r.quantity, D=D, S=S, H=H, total=r.total, tag=f"eoq{kind}")
    _exports({tr("Summary", "الملخص"): r.table, tr("Cost curve", "منحنى التكلفة"): r.curve},
             "aetheris_eoq", f"or_eoq_{kind}", meth, refs, txt,
             tr("Inventory: order quantity", "المخزون: كمية الطلب"))
    _code(srp.code("eoq", D=D, S=S, H=H), f"or_eoq_code_{kind}")


def _inv_interpret(r, kind) -> str:
    if is_ar():
        s = (f"الكمية المثلى {r.quantity:,.2f} وحدة، أي {r.orders:,.3f} طلبية في الفترة وكل دورة "
             f"{r.cycle:,.4f}. وتكلفة التخزين {r.holding:,.2f} وتكلفة الطلب {r.ordering:,.2f}")
        s += (f" وتكلفة العجز {r.shortage:,.2f}" if r.shortage > 1e-9 else "")
        s += f"، فالإجمالي {r.total:,.2f}. "
        if abs(r.holding - r.ordering) < 1e-6:
            s += "وتساوي تكلفتا التخزين والطلب عند الحل الأمثل، وهو أسرع تحقّقٍ من الحساب. "
        if "maximum shortage" in r.extras:
            s += (f"والعجز المخطَّط {r.extras['maximum shortage']:,.2f} وحدة، أي "
                  f"{100 * r.extras['fraction of time out of stock']:.1f}% من الدورة. ")
        if r.extras.get("reorder point"):
            s += f"ويُطلب عند انخفاض المخزون إلى {r.extras['reorder point']:,.2f}. "
        return s
    s = (f"The optimal quantity is {r.quantity:,.2f} units — {r.orders:,.3f} orders per period, a cycle of "
         f"{r.cycle:,.4f}. Holding costs {r.holding:,.2f} and ordering {r.ordering:,.2f}")
    s += (f", shortages {r.shortage:,.2f}" if r.shortage > 1e-9 else "")
    s += f", for a total of {r.total:,.2f}. "
    if abs(r.holding - r.ordering) < 1e-6:
        s += "Holding and ordering cost are equal at the optimum, which is the quickest check. "
    if "maximum shortage" in r.extras:
        s += (f"The planned shortage is {r.extras['maximum shortage']:,.2f} units — "
              f"{100 * r.extras['fraction of time out of stock']:.1f}% of each cycle. ")
    if r.extras.get("reorder point"):
        s += f"Reorder when stock falls to {r.extras['reorder point']:,.2f}. "
    return s


def _inv_curve(r):
    d = r.curve
    fig = go.Figure()
    for i, col in enumerate(["holding", "ordering", "shortage"]):
        if col in d and float(d[col].abs().max()) > 1e-12:
            fig.add_trace(go.Scatter(x=d["Q"], y=d[col], mode="lines", name=tr(col, col),
                                     line=dict(color=PAL[(i + 1) % len(PAL)], width=2, dash="dot")))
    fig.add_trace(go.Scatter(x=d["Q"], y=d["total"], mode="lines", name=tr("total", "الإجمالي"),
                             line=dict(color=PAL[0], width=3)))
    fig.add_vline(x=float(r.quantity), line_dash="dash", line_color="#c0392b",
                  annotation_text=tr("Q*", "الكمية المثلى"))
    ch.style_academic(fig, tr("Cost against order quantity", "التكلفة في مقابل كمية الطلب"),
                      x_title=tr("order quantity", "كمية الطلب"), y_title=tr("cost", "التكلفة"),
                      rtl=is_ar())
    _chart(fig, "or_inv_curve", "eoq_curve")
    st.caption(tr(
        "The total curve is flat near its minimum, which is the most useful practical fact about the "
        "model: a convenient round quantity close to Q* costs very little more than the exact figure.",
        "منحنى الإجمالي مسطَّح قرب أدنى نقطته، وهذه أنفع حقيقة عملية في الأنموذج: فالكمية المستديرة "
        "المريحة القريبة من Q* تكلّف أكثر من الرقم الدقيق بقليل جداً."))


def _inv_discount(guided):
    c1, c2, c3 = st.columns(3)
    D = float(c1.number_input(tr("Demand per period", "الطلب في الفترة"), 1.0, value=5000.0,
                              key="or_qd_d"))
    S = float(c2.number_input(tr("Cost per order", "تكلفة الطلب"), 0.01, value=49.0, key="or_qd_s"))
    rate = float(c3.number_input(tr("Holding rate (share of unit cost)", "معدل التخزين (نسبة من التكلفة)"),
                                 0.0001, 2.0, 0.20, key="or_qd_r"))
    incr = st.checkbox(tr("Incremental discount (the price applies only above each break)",
                          "خصم تدريجي (السعر يطبَّق على ما فوق كل حد فقط)"), value=False,
                       key="or_qd_inc")
    d = _grid(pd.DataFrame({"from quantity": [0.0, 1000.0, 2000.0], "price": [5.00, 4.80, 4.75]}),
              "or_qd_grid", tr("Each price band: the quantity it starts at, and the price",
                               "كل نطاق سعري: الكمية التي يبدأ عندها، والسعر"), height=180)
    if not st.button(tr("▶️ Compare the bands", "▶️ قارن النطاقات"), key="or_qd_run", type="primary"):
        return
    try:
        d = d.dropna(subset=["from quantity", "price"]).sort_values("from quantity")
        r = ivy.quantity_discount(D, S, d["from quantity"], d["price"], holding_rate=rate,
                                  incremental=incr)
    except ValueError as ex_:
        st.error(str(ex_))
        return
    cc = st.columns(3)
    cc[0].metric(tr("Order", "اطلب"), f"{r['quantity']:,.2f}")
    cc[1].metric(tr("At a price of", "بسعر"), f"{r['price']:,.4g}")
    cc[2].metric(tr("Total cost", "التكلفة الكلية"), f"{r['total']:,.2f}")
    _table(_flat(r["table"]), digits=3)
    st.info(r["note"][0])
    if guided:
        st.caption(tr(
            "Every band must be tested: the discount makes the total-cost curve jump down at each break, "
            "so a larger order than the EOQ can be cheaper once the lower price applies to the whole "
            "order — and a band whose own EOQ lies outside it can never be optimal, which is why those "
            "rows are marked infeasible rather than simply having a higher cost.",
            "يجب اختبار كل نطاق: فالخصم يجعل منحنى التكلفة يهبط هبوطاً مفاجئاً عند كل حد، فتصير كميةٌ "
            "أكبر من الكمية الاقتصادية أرخص متى طُبِّق السعر الأدنى على الطلبية كلها — والنطاق الذي تقع "
            "كميته الاقتصادية خارجه لا يكون أمثل أبداً، ولهذا تُعلَّم تلك الصفوف بأنها غير ممكنة لا بأن "
            "تكلفتها أعلى."))
    meth, refs = _methodology("eoq", module=srp, model="EOQ with quantity discounts",
                              Q=r["quantity"], D=D, S=S, H=rate * r["price"], total=r["total"],
                              discount=True, tag="qd")
    _insight(r["note"][0])
    _exports({tr("Bands", "النطاقات"): r["table"]}, "aetheris_discount", "or_qd", meth, refs,
             r["note"][0], tr("Quantity discounts", "خصم الكمية"))
    _code(srp.code("eoq", D=D, S=S, H=rate * r["price"]), "or_qd_code")


def _inv_multi(guided):
    c1, c2 = st.columns(2)
    kind = c1.radio(tr("The shared limit is", "المورد المشترك هو"), ["budget", "space"],
                    horizontal=True, key="or_mi_kind",
                    format_func=lambda k: tr("money tied up in stock", "رأس المال المرتبط بالمخزون")
                    if k == "budget" else tr("warehouse space", "مساحة المخزن"))
    limit = float(c2.number_input(tr("How much is available (0 = no limit)", "المتاح (0 = بلا حد)"), 0.0,
                                  value=3000.0, key="or_mi_lim"))
    d = _grid(pd.DataFrame({"item": ["seed", "fertiliser", "feed"],
                            "demand": [1000.0, 500.0, 2000.0],
                            "order cost": [50.0, 75.0, 30.0],
                            "holding cost": [5.0, 8.0, 3.0],
                            "unit cost or space": [20.0, 40.0, 10.0]}), "or_mi_grid", height=190)
    if not st.button(tr("▶️ Solve", "▶️ حُلّ"), key="or_mi_run", type="primary"):
        return
    try:
        d = d.dropna(subset=["demand", "order cost", "holding cost"])
        r = ivy.multi_item(d["demand"], d["order cost"], d["holding cost"],
                           unit_cost=(d["unit cost or space"] if kind == "budget" else None),
                           space=(d["unit cost or space"] if kind == "space" else None),
                           limit=(limit if limit > 0 else None), names=d["item"].astype(str), kind=kind)
    except ValueError as ex_:
        st.error(str(ex_))
        return
    cc = st.columns(4)
    cc[0].metric(tr("Total cost", "التكلفة الكلية"), f"{r['total']:,.2f}")
    cc[1].metric(tr("Without the limit", "بلا قيد"), f"{r['unconstrained total']:,.2f}")
    cc[2].metric(tr("θ (shadow price)", "θ (السعر الظلي)"), f"{r['theta']:,.6g}")
    cc[3].metric(tr("Resource used", "المورد المستخدم"), f"{r['resource used']:,.2f}")
    _table(_flat(r["table"]))
    for n in r["note"]:
        st.info(n)
    if guided and r["theta"] > 0:
        st.caption(tr(
            f"Relaxing the limit by one unit would lower the total cost by about {r['theta']:,.6g} — the "
            "same reading a shadow price has in a linear programme, and the figure to compare against "
            "what more space or capital would cost.",
            f"إرخاء القيد بوحدة واحدة يخفّض التكلفة الكلية بنحو {r['theta']:,.6g} — وهو المعنى نفسه "
            "للسعر الظلي في البرمجة الخطية، والرقم الذي يُقارن بما تكلّفه مساحةٌ أو رأس مالٍ إضافي."))
    meth, refs = _methodology("eoq", module=srp, model="multi-item EOQ", Q=float(r["table"]["order quantity"].iloc[0]),
                              D=float(r["table"]["demand"].sum()), S=float(r["table"]["order cost"].mean()),
                              H=float(r["table"]["holding cost"].mean()), total=r["total"], multi=True,
                              theta=r["theta"], tag="mi")
    _insight(r["note"][0])
    _exports({tr("Items", "الأصناف"): r["table"]}, "aetheris_multi_item", "or_mi", meth, refs,
             r["note"][0], tr("Multi-item inventory", "المخزون متعدد الأصناف"))


def _inv_stoch(guided):
    c1, c2, c3 = st.columns(3)
    d = float(c1.number_input(tr("Mean demand per period", "متوسط الطلب في الفترة"), 0.0, value=100.0,
                              key="or_sb_d"))
    sd = float(c2.number_input(tr("Std dev of demand", "الانحراف المعياري للطلب"), 0.0, value=15.0,
                               key="or_sb_sd"))
    L = float(c3.number_input(tr("Lead time (periods)", "فترة التوريد (فترات)"), 0.0, value=4.0,
                              key="or_sb_l"))
    c1, c2, c3 = st.columns(3)
    sl = float(c1.slider(tr("Cycle service level", "مستوى خدمة الدورة"), 0.50, 0.999, 0.95, 0.005,
                         key="or_sb_sl"))
    sdl = float(c2.number_input(tr("Std dev of the lead time (0 if fixed)",
                                   "الانحراف المعياري لفترة التوريد (0 إذا ثابتة)"), 0.0, value=0.0,
                                key="or_sb_sdl"))
    Q = float(c3.number_input(tr("Order quantity (for the fill rate)", "كمية الطلب (لمعدل التلبية)"),
                              1.0, value=400.0, key="or_sb_q"))
    try:
        r = ivy.reorder_point(d, sd, L, sl, sdl)
        fr = ivy.fill_rate(d, sd, L, Q, service=sl)
    except ValueError as ex_:
        st.error(str(ex_))
        return
    cc = st.columns(4)
    cc[0].metric("z", f"{r['z']:.4f}")
    cc[1].metric(tr("Safety stock", "مخزون الأمان"), f"{r['safety stock']:,.2f}")
    cc[2].metric(tr("Reorder point", "نقطة إعادة الطلب"), f"{r['reorder point']:,.2f}")
    cc[3].metric(tr("Fill rate", "معدل التلبية"), f"{100 * fr['fill rate']:.3f}%")
    _table(_flat(r["table"]))
    _inv_service_chart(r, sl)
    for n in r["note"]:
        st.info(n)
    st.info(fr["note"][0])
    with st.expander(tr("Continuous review against periodic review", "المراجعة المستمرة والدورية"),
                     expanded=guided):
        c1, c2, c3 = st.columns(3)
        S_ = float(c1.number_input(tr("Cost per order", "تكلفة الطلب"), 0.01, value=150.0,
                                   key="or_sb_s"))
        H_ = float(c2.number_input(tr("Holding cost per unit", "تكلفة تخزين الوحدة"), 0.0001,
                                   value=4.5, key="or_sb_h"))
        R_ = float(c3.number_input(tr("Review interval (0 = use the EOQ cycle)",
                                      "فترة المراجعة (0 = دورة الكمية الاقتصادية)"), 0.0, value=0.0,
                                   key="or_sb_r"))
        pc = ivy.policy_compare(d * 1.0, sd, L, S_, H_, service=sl,
                                review=(R_ if R_ > 0 else None))
        _table(_flat(pc["table"]))
        for n in pc["note"]:
            st.info(n)
    txt = _sb_interpret(r, fr)
    _insight(txt)
    meth, refs = _methodology("stochastic_inv", module=srp, service=sl, z=r["z"],
                              ss=r["safety stock"], rop=r["reorder point"],
                              sigma=r["sigma over lead time"], lead_variable=(sdl > 0), tag="sb")
    _exports({tr("Summary", "الملخص"): r["table"], tr("Service curve", "منحنى الخدمة"): r["curve"]},
             "aetheris_safety_stock", "or_sb", meth, refs, txt,
             tr("Reorder point and safety stock", "نقطة إعادة الطلب ومخزون الأمان"))
    _code(srp.code("stochastic_inv"), "or_sb_code")


def _sb_interpret(r, fr) -> str:
    if is_ar():
        return (f"مستوى خدمة الدورة {100 * r['service level']:.1f}% يستلزم z = {r['z']:.4f}، فمخزون "
                f"الأمان {r['safety stock']:,.2f} ونقطة إعادة الطلب {r['reorder point']:,.2f}، على انحراف "
                f"معياري خلال فترة التوريد قدره {r['sigma over lead time']:,.2f}. ومعدل التلبية الناتج "
                f"{100 * fr['fill rate']:.2f}%، وهو أعلى من مستوى خدمة الدورة دائماً لأن النفاد في آخر "
                "الدورة يترك معظم طلب تلك الدورة ملبَّى بالفعل. والعجز المتوقع في الدورة "
                f"{fr['expected shortage per cycle']:,.3f} وحدة.")
    return (f"A {100 * r['service level']:.1f}% cycle service level needs z = {r['z']:.4f}, so the safety "
            f"stock is {r['safety stock']:,.2f} and the reorder point {r['reorder point']:,.2f}, against a "
            f"standard deviation over the lead time of {r['sigma over lead time']:,.2f}. The resulting "
            f"fill rate is {100 * fr['fill rate']:.2f}% — always the higher of the two measures, because a "
            "stockout late in the cycle leaves most of that cycle's demand already served. The expected "
            f"shortage per cycle is {fr['expected shortage per cycle']:,.3f} units.")


def _inv_service_chart(r, sl):
    d = r["curve"]
    fig = go.Figure(go.Scatter(x=d["service level"], y=d["safety stock"], mode="lines",
                               line=dict(color=PAL[0], width=3), name=tr("safety stock", "مخزون الأمان")))
    fig.add_vline(x=float(sl), line_dash="dash", line_color="#c0392b")
    fig.add_hline(y=float(r["safety stock"]), line_dash="dot", line_color="#999")
    fig.update_xaxes(tickformat=".0%")
    ch.style_academic(fig, tr("What each extra point of availability costs in stock",
                              "ما تكلّفه كل نقطة توافرٍ إضافية من المخزون"),
                      x_title=tr("cycle service level", "مستوى خدمة الدورة"),
                      y_title=tr("safety stock", "مخزون الأمان"), rtl=is_ar())
    _chart(fig, "or_inv_service", "safety_stock")
    st.caption(tr(
        "The curve climbs steeply at the top: going from 95% to 99% costs far more stock than going from "
        "80% to 90% did. That is the trade-off to put in front of whoever sets the service target.",
        "يرتفع المنحنى ارتفاعاً حاداً في أعلاه: فالانتقال من 95% إلى 99% يكلّف من المخزون أكثر بكثير مما "
        "كلّفه الانتقال من 80% إلى 90%. وهذه هي المفاضلة التي تُعرض على من يحدّد مستوى الخدمة."))


def _inv_news(guided):
    if guided:
        st.info(tr(
            "One order for a single selling period, with no second chance: a newspaper, a seasonal crop, "
            "a batch of vaccine. The answer depends on the *ratio* of the two mistakes — one unit too many "
            "against one too few — and not at all on their size.",
            "طلبٌ واحد لفترة بيعٍ واحدة بلا فرصة ثانية: صحيفة، أو محصول موسمي، أو دفعة تطعيم. والجواب "
            "يتوقف على نسبة الخطأين — وحدة زائدة في مقابل وحدة ناقصة — لا على حجمهما قطعاً."))
    c1, c2, c3, c4 = st.columns(4)
    c = float(c1.number_input(tr("Cost per unit", "تكلفة الوحدة"), 0.0, value=10.0, key="or_nv_c"))
    p = float(c2.number_input(tr("Selling price", "سعر البيع"), 0.0, value=25.0, key="or_nv_p"))
    s = float(c3.number_input(tr("Salvage value", "قيمة التخلص"), 0.0, value=5.0, key="or_nv_s"))
    pen = float(c4.number_input(tr("Penalty per unit short", "غرامة الوحدة الناقصة"), 0.0, value=0.0,
                                key="or_nv_pen"))
    how = st.radio(tr("Demand is", "الطلب"), ["continuous", "discrete"], horizontal=True,
                   key="or_nv_how",
                   format_func=lambda h: tr("a distribution (mean and sd)", "توزيع (متوسط وانحراف)")
                   if h == "continuous" else tr("a list of outcomes with probabilities",
                                                "قائمة نتائج باحتمالاتها"))
    try:
        if how == "continuous":
            c1, c2, c3 = st.columns(3)
            mu = float(c1.number_input(tr("Mean demand", "متوسط الطلب"), 0.0, value=200.0,
                                       key="or_nv_mu"))
            sg = float(c2.number_input(tr("Std dev", "الانحراف المعياري"), 0.0001, value=40.0,
                                       key="or_nv_sd"))
            dist = c3.selectbox(tr("Distribution", "التوزيع"), ["normal", "uniform", "poisson"],
                                key="or_nv_dist")
            r = ivy.newsvendor(c, p, s, pen, mean=mu, sd=sg, distribution=dist)
        else:
            d = _grid(pd.DataFrame({"demand": [100.0, 150.0, 200.0, 250.0, 300.0],
                                    "probability": [0.1, 0.2, 0.4, 0.2, 0.1]}), "or_nv_grid",
                      height=220)
            d = d.dropna(subset=["demand", "probability"])
            r = ivy.newsvendor(c, p, s, pen, demand_values=d["demand"],
                               probabilities=d["probability"])
    except ValueError as ex_:
        st.error(str(ex_))
        return
    cc = st.columns(4)
    cc[0].metric(tr("Order", "اطلب"), f"{r['quantity']:,.2f}")
    cc[1].metric(tr("Critical ratio", "النسبة الحرجة"), f"{r['critical ratio']:.4f}")
    cc[2].metric(tr("Cost of one too many", "تكلفة وحدة زائدة"), f"{r['overage cost']:,.4g}")
    cc[3].metric(tr("Cost of one too few", "تكلفة وحدة ناقصة"), f"{r['underage cost']:,.4g}")
    if "table" in r:
        _table(_flat(r["table"]))
    if "curve" in r and r["curve"] is not None:
        _inv_news_chart(r)
    for n in r["note"]:
        st.info(n)
    txt = " ".join(r["note"])
    _insight(txt)
    meth, refs = _methodology("newsvendor", module=srp, Q=r["quantity"], co=r["overage cost"],
                              cu=r["underage cost"], ratio=r["critical ratio"],
                              discrete=(how == "discrete"), tag="nv")
    sheets = {tr("Summary", "الملخص"): pd.DataFrame(
        {"Quantity": [tr("Order", "الكمية"), tr("Critical ratio", "النسبة الحرجة"),
                      tr("Overage cost", "تكلفة الزيادة"), tr("Underage cost", "تكلفة النقص")],
         "Value": [r["quantity"], r["critical ratio"], r["overage cost"], r["underage cost"]]})}
    if "table" in r:
        sheets[tr("Demand", "الطلب")] = r["table"]
    _exports(sheets, "aetheris_newsvendor", "or_nv", meth, refs, txt,
             tr("Newsvendor model", "أنموذج بائع الصحف"))
    _code(srp.code("newsvendor"), "or_nv_code")


def _inv_news_chart(r):
    d = r["curve"]
    fig = go.Figure(go.Scatter(x=d["Q"], y=d["expected profit"], mode="lines",
                               line=dict(color=PAL[0], width=3), name=tr("expected profit", "الربح المتوقع")))
    fig.add_vline(x=float(r["quantity"]), line_dash="dash", line_color="#c0392b",
                  annotation_text=tr("Q*", "الكمية المثلى"))
    ch.style_academic(fig, tr("Expected profit against the order quantity",
                              "الربح المتوقع في مقابل كمية الطلب"),
                      x_title=tr("order quantity", "كمية الطلب"),
                      y_title=tr("expected profit", "الربح المتوقع"), rtl=is_ar())
    _chart(fig, "or_nv_curve", "newsvendor")


def _inv_abc(guided):
    how = st.radio(tr("The value of each item is", "قيمة كل صنف"), ["direct", "usage"],
                   horizontal=True, key="or_abc_how",
                   format_func=lambda h: tr("entered as annual value", "مُدخلة كقيمة سنوية") if h == "direct"
                   else tr("annual usage × unit cost", "الاستخدام السنوي × تكلفة الوحدة"))
    if how == "usage":
        base = smp.stock_items_demo().rename(columns={"criticality": "criticality (V/E/D)"})
        d = _grid(st.session_state.get("or_abc_udata", base).copy(), "or_abc_ugrid", height=420)
        try:
            d = d.dropna(subset=["annual usage", "unit cost"])
            d = pd.DataFrame({"item": d["item"].astype(str),
                              "annual value": d["annual usage"].to_numpy(float)
                              * d["unit cost"].to_numpy(float),
                              "criticality (V/E/D)": d.get("criticality (V/E/D)")})
        except (KeyError, ValueError) as ex_:
            st.error(tr(f"The columns 'annual usage' and 'unit cost' are needed: {ex_}",
                        f"يلزم العمودان 'annual usage' و'unit cost': {ex_}"))
            return
        st.caption(tr("Annual value is usage × cost, which is what the classification ranks on — not the "
                      "unit price. A cheap item used constantly outranks an expensive one bought once.",
                      "القيمة السنوية هي الاستخدام × التكلفة، وهي ما يُرتَّب عليه التصنيف — لا سعر "
                      "الوحدة. فالصنف الرخيص الدائم الاستخدام يتقدّم على الغالي الذي يُشترى مرة."))
    else:
        d = _grid(pd.DataFrame({"item": [f"P{i + 1}" for i in range(10)],
                                "annual value": [48000.0, 43000, 15000, 9000, 8500, 4000, 2500, 1500, 900,
                                                 500],
                                "criticality (V/E/D)": ["V", "E", "D", "V", "E", "D", "D", "V", "E",
                                                        "D"]}), "or_abc_grid", height=380)
    c1, c2 = st.columns(2)
    a_cut = float(c1.slider(tr("Class A up to this share of value", "الفئة A حتى هذه النسبة من القيمة"),
                            0.5, 0.95, 0.80, 0.01, key="or_abc_a"))
    b_cut = float(c2.slider(tr("Class B up to", "الفئة B حتى"), a_cut + 0.01, 0.99, 0.95, 0.01,
                            key="or_abc_b"))
    try:
        d = d.dropna(subset=["annual value"])
        crit = d["criticality (V/E/D)"] if d["criticality (V/E/D)"].notna().any() else None
        r = ivy.abc_analysis(d["annual value"], names=d["item"].astype(str),
                             cuts=(a_cut, b_cut), criticality=crit)
    except (ValueError, KeyError) as ex_:
        st.error(str(ex_))
        return
    _table(_flat(r["summary"]))
    _abc_chart(r)
    _table(_flat(r["table"]))
    if "matrix" in r:
        st.markdown("##### " + tr("ABC against criticality", "ABC في مقابل الأهمية"))
        _table(_flat(r["matrix"]))
    for n in r["note"]:
        st.info(n)
    txt = " ".join(r["note"])
    _insight(txt)
    a_rows = r["summary"][r["summary"]["class"] == "A"]
    meth, refs = _methodology("abc", module=srp, n_items=len(r["table"]),
                              a_items=int(a_rows["items"].sum()),
                              a_value=float(a_rows["share of value"].sum()),
                              ved=("matrix" in r), tag="abc")
    _exports({tr("Items", "الأصناف"): r["table"], tr("Summary", "الملخص"): r["summary"]},
             "aetheris_abc", "or_abc", meth, refs, txt, tr("ABC analysis", "تحليل ABC"))
    _code(srp.code("abc"), "or_abc_code")


def _abc_chart(r):
    t = r["table"]
    from plotly.subplots import make_subplots
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    colour = {"A": PAL[0], "B": PAL[2], "C": "#bbb"}
    fig.add_trace(go.Bar(x=t["item"].astype(str), y=t["annual value"],
                         marker_color=[colour.get(c, PAL[1]) for c in t["class"]],
                         name=tr("annual value", "القيمة السنوية")), secondary_y=False)
    fig.add_trace(go.Scatter(x=t["item"].astype(str), y=t["cumulative share"], mode="lines+markers",
                             line=dict(color="#c0392b", width=3),
                             name=tr("cumulative share", "النسبة التراكمية")), secondary_y=True)
    fig.update_yaxes(tickformat=".0%", secondary_y=True,
                     title_text=tr("cumulative share of value", "النسبة التراكمية من القيمة"))
    ch.style_academic(fig, tr("The Pareto curve: a few items carry most of the value",
                              "منحنى باريتو: قليل من الأصناف يحمل معظم القيمة"),
                      x_title="", y_title=tr("annual value", "القيمة السنوية"), rtl=is_ar())
    _chart(fig, "or_abc_chart", "abc_pareto")


# ==========================================================
# 7. queues  (v2.0.1)
# ==========================================================
def _q_page(guided):
    if guided:
        st.info(tr(
            "A queue forms whenever arrivals and service are both irregular — even when there is enough "
            "capacity on average. That is the whole subject: a system busy 90% of the time holds roughly "
            "twice the queue of one busy 80% of the time, and will deteriorate sharply if demand rises a "
            "little, so capacity should be read off that curve rather than from a target utilisation.",
            "يتكوّن الصف كلما كان الوصول والخدمة غير منتظمين — حتى إذا كانت الطاقة كافية في المتوسط. "
            "وهذا هو الموضوع كله: فالنظام المشغول 90% من الوقت يحمل نحو ضعف صفِّ النظام المشغول 80%، "
            "ويتدهور تدهوراً حاداً إذا زاد الطلب قليلاً، فينبغي أن تُقرأ الطاقة من هذا المنحنى لا من "
            "نسبة استخدام مستهدفة."))
    model = st.selectbox(tr("Model", "الأنموذج"),
                         ["mm1", "mmc", "mm1k", "mmck", "finite", "mg1", "priority"],
                         key="or_q_model",
                         format_func=lambda m: {
                             "mm1": "M/M/1 — " + tr("one server, unlimited queue",
                                                    "منفذ واحد وصف غير محدود"),
                             "mmc": "M/M/c — " + tr("c servers sharing one queue",
                                                    "c منافذ تتقاسم صفاً واحداً"),
                             "mm1k": "M/M/1/K — " + tr("one server, limited room",
                                                       "منفذ واحد ومكان محدود"),
                             "mmck": "M/M/c/K — " + tr("c servers, limited room",
                                                       "c منافذ ومكان محدود"),
                             "finite": tr("Finite source — machine repair",
                                          "مجتمع محدود — إصلاح الآلات"),
                             "mg1": "M/G/1 — " + tr("any service distribution", "أي توزيع للخدمة"),
                             "priority": tr("Priority classes", "أصناف بأولويات")}[m])
    if model == "priority":
        _q_priority(guided)
        return
    c1, c2, c3, c4 = st.columns(4)
    if model == "finite":
        M = int(c1.number_input(tr("Units in the population", "عدد الوحدات"), 1, 500, 10, key="or_q_M"))
        lam = float(c2.number_input(tr("Failure rate per running unit", "معدل تعطل الوحدة العاملة"),
                                    0.0001, value=0.05, key="or_q_lf"))
        mu = float(c3.number_input(tr("Repair rate per channel", "معدل الإصلاح للمنفذ"), 0.0001,
                                   value=0.5, key="or_q_mr"))
        c = int(c4.number_input(tr("Repair channels", "عدد منافذ الإصلاح"), 1, max(M, 1), 2,
                                key="or_q_cr"))
        try:
            q = qng.finite_source(M, lam, mu, c)
        except ValueError as ex_:
            st.error(str(ex_))
            return
    elif model == "mg1":
        lam = float(c1.number_input(tr("Arrival rate λ", "معدل الوصول λ"), 0.0001, value=0.8,
                                    key="or_q_lg"))
        es = float(c2.number_input(tr("Mean service time", "متوسط زمن الخدمة"), 0.0001, value=1.0,
                                   key="or_q_es"))
        sd = float(c3.number_input(tr("Std dev of service time", "الانحراف المعياري لزمن الخدمة"), 0.0,
                                   value=1.0, key="or_q_sg"))
        c4.metric(tr("Coefficient of variation", "معامل الاختلاف"), f"{sd / max(es, 1e-9):.4f}")
        try:
            q = qng.mg1(lam, es, sd)
        except ValueError as ex_:
            st.error(str(ex_))
            return
        mu, c = 1 / es, 1
    else:
        lam = float(c1.number_input(tr("Arrival rate λ", "معدل الوصول λ"), 0.0001, value=8.0,
                                    key="or_q_l"))
        mu = float(c2.number_input(tr("Service rate μ per server", "معدل الخدمة μ للمنفذ"), 0.0001,
                                   value=10.0, key="or_q_m"))
        c = int(c3.number_input(tr("Servers c", "عدد المنافذ c"), 1, 60,
                                1 if model in ("mm1", "mm1k") else 3, key="or_q_c",
                                disabled=model in ("mm1", "mm1k")))
        c = 1 if model in ("mm1", "mm1k") else c
        K = int(c4.number_input(tr("Room in the system K", "سعة النظام K"), 1, 500, max(5, c + 3),
                                key="or_q_k", disabled=model in ("mm1", "mmc")))
        try:
            q = {"mm1": lambda: qng.mm1(lam, mu),
                 "mmc": lambda: qng.mmc(lam, mu, c),
                 "mm1k": lambda: qng.mm1k(lam, mu, K),
                 "mmck": lambda: qng.mmck(lam, mu, c, K)}[model]()
        except ValueError as ex_:
            st.error(str(ex_))
            return
    if not q.stable:
        st.error(q.note[0])
        st.info(tr("Raise the service rate or add servers, then try again.",
                   "ارفع معدل الخدمة أو أضف منافذ ثم أعد المحاولة."))
        return
    cc = st.columns(5)
    cc[0].metric("ρ", f"{q.rho:.4f}")
    cc[1].metric("L", f"{q.L:,.4f}")
    cc[2].metric("Lq", f"{q.Lq:,.4f}")
    cc[3].metric("W", f"{q.W:,.4f}")
    cc[4].metric("Wq", f"{q.Wq:,.4f}")
    _table(_flat(q.summary()))
    if q.distribution is not None and len(q.distribution):
        _q_dist_chart(q)
    for n in q.note:
        st.info(n)
    if guided:
        st.caption(tr(
            "Little's law — L = λW and Lq = λWq — holds for any stable queue whatever the distributions, "
            "so it is the quickest check that a set of figures is consistent.",
            "قانون ليتل — L = λW وLq = λWq — يصحّ لأي صفٍّ مستقر أيّاً كانت التوزيعات، فهو أسرع تحقّقٍ "
            "من تماسك الأرقام."))
    _q_load_chart(q, lam, mu, c, model)
    if model in ("mm1", "mmc", "mm1k", "mmck"):
        with st.expander(tr("Check against a simulation", "الفحص في مقابل محاكاة"), expanded=guided):
            n = int(st.number_input(tr("Customers to simulate", "عدد العملاء في المحاكاة"), 2000,
                                    400000, 60000, step=10000, key="or_q_n"))
            cap = q.extras.get("capacity K") if model in ("mm1k", "mmck") else None
            cmp = qng.compare_with_formula(lam, mu, c, int(cap) if cap else None, n=n, seed=20250)
            _table(_flat(cmp))
            sim = qng.simulate(lam, mu, c, int(cap) if cap else None, n=n, seed=20250)
            _q_wait_chart(sim)
            _table(_flat(pd.DataFrame({tr("percentile", "المئين"): list(sim["percentiles of Wq"]),
                                       tr("waiting time", "زمن الانتظار"):
                                       list(sim["percentiles of Wq"].values())})))
            for nt in sim["note"]:
                st.info(nt)
    with st.expander(tr("How many servers should there be?", "كم ينبغي أن يكون عدد المنافذ؟"),
                     expanded=False):
        c1, c2, c3 = st.columns(3)
        cw = float(c1.number_input(tr("Cost of one customer waiting, per period",
                                      "تكلفة انتظار عميل في الفترة"), 0.0, value=25.0, key="or_q_cw"))
        cs = float(c2.number_input(tr("Cost of one server, per period", "تكلفة المنفذ في الفترة"), 0.0,
                                   value=18.0, key="or_q_cs"))
        which = c3.radio(tr("Charge waiting on", "تُحسب تكلفة الانتظار على"), ["L", "Lq"],
                         horizontal=True, key="or_q_which",
                         format_func=lambda w: tr("everyone in the system", "كل من في النظام")
                         if w == "L" else tr("only those queueing", "المنتظرين فقط"))
        o = qng.optimal_servers(lam, mu, cw, cs, in_system=(which == "L"))
        _table(_flat(o["table"]))
        _q_cost_chart(o)
        for nt in o["note"]:
            st.info(nt)
    txt = _q_interpret(q)
    _insight(txt)
    meth, refs = _methodology("queue", module=srp, model=q.model, lam=q.arrival, mu=q.service,
                              c=q.servers, rho=q.rho, L=q.L, Lq=q.Lq, W=q.W, Wq=q.Wq,
                              simulated=model in ("mm1", "mmc", "mm1k", "mmck"),
                              loss=q.extras.get("loss fraction"),
                              cv=q.extras.get("coefficient of variation C"), tag=model)
    _exports({tr("Measures", "المقاييس"): q.summary(),
              tr("Distribution", "التوزيع"): (q.distribution if q.distribution is not None
                                              else pd.DataFrame())},
             "aetheris_queue", f"or_q_{model}", meth, refs, txt, tr("Queueing model", "أنموذج صفوف الانتظار"))
    _code(srp.code("queue", lam=lam, mu=mu, c=c), f"or_q_code_{model}")


def _q_interpret(q) -> str:
    if is_ar():
        s = (f"نسبة استخدام النظام {100 * q.rho:.2f}%، وفيه {q.L:,.4f} عميلاً منهم {q.Lq:,.4f} في "
             f"الانتظار. ويمضي العميل {q.W:,.4f} في النظام منها {q.Wq:,.4f} انتظاراً. ")
        if "Erlang C: P(wait)" in q.extras:
            s += f"واحتمال الانتظار أصلاً {q.extras['Erlang C: P(wait)']:.4f}. "
        if "loss fraction" in q.extras:
            s += (f"ويُردّ {100 * q.extras['loss fraction']:.3f}% من الوافدين لامتلاء النظام، فالإنتاجية "
                  f"{q.extras['effective arrival rate']:,.4f} لا {q.arrival:,.4f}. ")
        if "availability" in q.extras:
            s += f"ونسبة التوافر {100 * q.extras['availability']:.2f}%. "
        return s
    s = (f"The system is {100 * q.rho:.2f}% utilised and holds {q.L:,.4f} customers, of whom {q.Lq:,.4f} "
         f"are waiting. A customer spends {q.W:,.4f} in the system, {q.Wq:,.4f} of it waiting. ")
    if "Erlang C: P(wait)" in q.extras:
        s += f"The chance of having to wait at all is {q.extras['Erlang C: P(wait)']:.4f}. "
    if "loss fraction" in q.extras:
        s += (f"{100 * q.extras['loss fraction']:.3f}% of arrivals are turned away because the system is "
              f"full, so throughput is {q.extras['effective arrival rate']:,.4f} rather than "
              f"{q.arrival:,.4f}. ")
    if "availability" in q.extras:
        s += f"Availability is {100 * q.extras['availability']:.2f}%. "
    return s


def _q_dist_chart(q):
    d = q.distribution
    keep = d[d["P(n)"] > 1e-5].head(40)
    fig = go.Figure(go.Bar(x=keep["n"], y=keep["P(n)"], marker_color=PAL[0],
                           name=tr("P(n)", "احتمال n")))
    fig.add_vline(x=float(q.L), line_dash="dash", line_color="#c0392b",
                  annotation_text=tr("L (average)", "المتوسط L"))
    ch.style_academic(fig, tr("How many are in the system at a random moment",
                              "عدد من في النظام في لحظة عشوائية"),
                      x_title=tr("customers in the system", "العملاء في النظام"),
                      y_title=tr("probability", "الاحتمال"), rtl=is_ar())
    _chart(fig, "or_q_dist", "queue_distribution")
    shown = float(keep["P(n)"].sum())
    if shown < 0.995:
        st.caption(tr(
            f"The bars cover {100 * shown:.1f}% of the probability; the rest is a long thin tail of busier "
            "states, which is what a heavily loaded queue looks like. The averages above are computed "
            "from the whole distribution, not from the bars.",
            f"تغطي الأعمدة {100 * shown:.1f}% من الاحتمال، والباقي ذيلٌ طويل رقيق من حالات أكثر "
            "ازدحاماً، وهذه صورة الصف المحمَّل بشدة. والمتوسطات أعلاه محسوبة من التوزيع كله لا من "
            "الأعمدة."))


def _q_load_chart(q, lam, mu, c, model):
    """How the queue grows as the load rises — the non-linearity that governs capacity planning."""
    rows = []
    hi = c * mu * 0.995
    for x in np.linspace(max(lam * 0.2, 1e-6), hi, 80):
        try:
            qq = (qng.mm1(x, mu) if c == 1 and model not in ("mm1k", "mmck") else
                  qng.mmc(x, mu, c) if model not in ("mm1k", "mmck") else
                  (qng.mm1k(x, mu, int(q.extras.get("capacity K", 5))) if c == 1
                   else qng.mmck(x, mu, c, int(q.extras.get("capacity K", c + 3)))))
        except ValueError:
            continue
        if qq.stable and np.isfinite(qq.Lq):
            rows.append({"λ": x, "ρ": qq.rho, "Lq": qq.Lq, "Wq": qq.Wq})
    d = pd.DataFrame(rows)
    if not len(d):
        return
    fig = go.Figure(go.Scatter(x=d["ρ"], y=d["Lq"], mode="lines", line=dict(color=PAL[0], width=3),
                               name="Lq"))
    fig.add_vline(x=float(q.rho), line_dash="dash", line_color="#c0392b",
                  annotation_text=tr("now", "الآن"))
    fig.update_xaxes(tickformat=".0%")
    ch.style_academic(fig, tr("The queue against utilisation — why 90% busy is not 'nearly full'",
                              "الصف في مقابل نسبة الاستخدام — لماذا 90% ليست «شبه ممتلئ»"),
                      x_title=tr("utilisation ρ", "نسبة الاستخدام ρ"),
                      y_title=tr("customers waiting", "عدد المنتظرين"), rtl=is_ar())
    _chart(fig, "or_q_load", "queue_load")
    st.caption(tr(
        "The curve is a hyperbola, not a line: the last few percentage points of capacity carry most of "
        "the waiting. A system planned at the knee of this curve has no room for a bad week.",
        "المنحنى قطع زائد لا خط مستقيم: فالنقاط المئوية الأخيرة من الطاقة تحمل معظم الانتظار. والنظام "
        "المخطَّط عند منعطف هذا المنحنى لا يحتمل أسبوعاً سيئاً."))


def _q_wait_chart(sim):
    w = sim["waits"]
    fig = go.Figure(go.Histogram(x=w, nbinsx=60, marker_color=PAL[0],
                                 name=tr("waiting time", "زمن الانتظار")))
    fig.add_vline(x=float(np.mean(w)), line_dash="dash", line_color="#c0392b",
                  annotation_text=tr("mean", "المتوسط"))
    fig.add_vline(x=float(sim["percentiles of Wq"]["P50"]), line_dash="dot", line_color="#2e8b57",
                  annotation_text=tr("median", "الوسيط"))
    ch.style_academic(fig, tr("The distribution of the wait, not just its average",
                              "توزيع زمن الانتظار لا متوسطه فقط"),
                      x_title=tr("time waiting", "زمن الانتظار"), y_title=tr("customers", "العملاء"),
                      rtl=is_ar())
    _chart(fig, "or_q_wait", "wait_distribution")


def _q_cost_chart(o):
    d = o["table"][o["table"]["stable"]]
    if not len(d):
        return
    fig = go.Figure()
    for i, col in enumerate(["waiting cost", "service cost"]):
        fig.add_trace(go.Scatter(x=d["servers"], y=d[col], mode="lines+markers",
                                 line=dict(color=PAL[(i + 1) % len(PAL)], width=2, dash="dot"),
                                 name=tr(col, col)))
    fig.add_trace(go.Scatter(x=d["servers"], y=d["total cost"], mode="lines+markers",
                             line=dict(color=PAL[0], width=3), name=tr("total", "الإجمالي")))
    fig.add_vline(x=int(o["servers"]), line_dash="dash", line_color="#c0392b")
    ch.style_academic(fig, tr("The cost of waiting against the cost of capacity",
                              "تكلفة الانتظار في مقابل تكلفة الطاقة"),
                      x_title=tr("servers", "عدد المنافذ"), y_title=tr("cost per period", "التكلفة"),
                      rtl=is_ar())
    _chart(fig, "or_q_cost", "server_cost")


def _q_priority(guided):
    st.caption(tr("Class 1 is served first. Give each class its arrival and service rate.",
                  "يُخدم الصنف 1 أولاً. أعطِ كل صنف معدل وصوله وخدمته."))
    d = _grid(pd.DataFrame({"class": [1, 2, 3], "arrival rate": [0.3, 0.5, 0.4],
                            "service rate": [2.0, 2.0, 2.0]}), "or_qp_grid", height=180)
    c = int(st.number_input(tr("Servers", "عدد المنافذ"), 1, 20, 1, key="or_qp_c"))
    try:
        d = d.dropna(subset=["arrival rate", "service rate"])
        r = qng.priority(d["arrival rate"], d["service rate"], servers=c)
    except ValueError as ex_:
        st.error(str(ex_))
        return
    st.metric(tr("Total utilisation", "نسبة الاستخدام الكلية"), f"{100 * r['total utilisation']:.2f}%")
    _table(_flat(r["table"]))
    fig = go.Figure()
    t = r["table"]
    fig.add_trace(go.Bar(x=t["class"].astype(str), y=t["Wq"], marker_color=PAL[0],
                         name=tr("with priority", "بالأولوية")))
    fig.add_trace(go.Scatter(x=t["class"].astype(str), y=t["Wq without priority"], mode="lines+markers",
                             line=dict(color="#c0392b", width=3, dash="dash"),
                             name=tr("if all classes were alike", "لو تساوت الأصناف")))
    ch.style_academic(fig, tr("What priority does to each class's wait",
                              "ما تفعله الأولوية بانتظار كل صنف"),
                      x_title=tr("class", "الصنف"), y_title=tr("time waiting", "زمن الانتظار"),
                      rtl=is_ar())
    _chart(fig, "or_qp_chart", "priority")
    for n in r["note"]:
        st.info(n)
    if guided:
        lam = t["λ"].to_numpy(float)
        wq = t["Wq"].to_numpy(float)
        st.caption(tr(
            f"The weighted average wait is {float((lam * wq).sum() / lam.sum()):.4f}, the same as without "
            f"priority ({r['pooled'].Wq:.4f}). Priority moves waiting between classes; it never reduces "
            "the total, which is why it is worth having only when one class's time is genuinely worth "
            "more than another's.",
            f"المتوسط الموزون للانتظار {float((lam * wq).sum() / lam.sum()):.4f}، وهو نفسه بلا أولوية "
            f"({r['pooled'].Wq:.4f}). فالأولوية تنقل الانتظار بين الأصناف ولا تقلّل مجموعه أبداً، ولهذا "
            "لا تستحق إلا إذا كان وقت صنفٍ أغلى فعلاً من وقت آخر."))
    txt = " ".join(r["note"])
    _insight(txt)
    meth, refs = _methodology("queue", module=srp, model="M/M/c with priority classes",
                              lam=float(t["λ"].sum()), mu=float(t["μ"].mean()), c=c,
                              rho=r["total utilisation"], L=float(t["L"].sum()),
                              Lq=float(t["Lq"].sum()),
                              W=float((t["λ"] * t["W"]).sum() / t["λ"].sum()),
                              Wq=float((t["λ"] * t["Wq"]).sum() / t["λ"].sum()), tag="prio")
    _exports({tr("Classes", "الأصناف"): r["table"]}, "aetheris_priority", "or_qp", meth, refs, txt,
             tr("Priority queue", "صف بأولويات"))


# ==========================================================
# 8. decision & risk  (v2.0.1)
# ==========================================================
_DEC_EXAMPLE = smp.payoff_demo().rename(columns={"plan": "action"})


def _dec_page(guided):
    sub = st.radio(tr("Analysis", "التحليل"), ["table", "tree", "utility", "efficiency", "simulate"],
                   horizontal=True, key="or_dec_sub",
                   format_func=lambda s: {"table": tr("📊 Payoff table", "📊 جدول العوائد"),
                                          "tree": tr("🌳 Decision tree", "🌳 شجرة القرار"),
                                          "utility": tr("📈 Utility & risk premium",
                                                        "📈 المنفعة وعلاوة المخاطرة"),
                                          "efficiency": tr("🎯 Risk efficiency", "🎯 كفاءة المخاطرة"),
                                          "simulate": tr("🎲 Monte Carlo", "🎲 مونت كارلو")}[s])
    {"table": _dec_table, "tree": _dec_tree, "utility": _dec_utility,
     "efficiency": _dec_eff, "simulate": _dec_sim}[sub](guided)


def _dec_table(guided):
    if guided:
        st.info(tr(
            "One row per action, one column per state of nature. Whether the states carry probabilities "
            "decides which half of the subject applies: without them the problem is decision under "
            "*uncertainty* and several criteria apply, each encoding an attitude; with them it is decision "
            "under *risk*, and expected value plus the value of information are the tools.",
            "صفٌّ لكل بديل وعمودٌ لكل حالة طبيعة. ووجود احتمالات للحالات يحدّد أي شطرٍ من الموضوع ينطبق: "
            "فبدونها تكون المسألة قراراً في ظل عدم التأكد وتنطبق عليها عدة محكّات، كلٌّ يجسّد موقفاً؛ "
            "وبوجودها تكون قراراً في ظل المخاطرة، وأدواتها القيمة المتوقعة وقيمة المعلومات."))
    if st.button(tr("↩️ Load the example", "↩️ تحميل المثال"), key="or_dt_load"):
        st.session_state["or_dt_grid_data"] = _DEC_EXAMPLE.copy()
    d = _grid(st.session_state.get("or_dt_grid_data", _DEC_EXAMPLE).copy(), "or_dt_grid", height=200)
    c1, c2 = st.columns([2, 1])
    with c2:
        sense = st.radio(tr("Payoffs are", "العوائد"), ["max", "min"], horizontal=True, key="or_dt_sense",
                         format_func=lambda s: tr("profits (maximise)", "أرباح (تعظيم)") if s == "max"
                         else tr("costs (minimise)", "تكاليف (تصغير)"))
        alpha = float(st.slider(tr("Hurwicz α (optimism)", "معامل هورويتز α (التفاؤل)"), 0.0, 1.0, 0.5,
                                0.05, key="or_dt_alpha"))
    try:
        d = d.dropna(subset=[d.columns[0]])
        states = [c for c in d.columns if c != d.columns[0]]
        probs = None
        with c1:
            use_p = st.checkbox(tr("The states have probabilities", "للحالات احتمالات"), value=True,
                                key="or_dt_usep")
            if use_p:
                eq = [round(1 / len(states), 4)] * len(states)
                eq[-1] = round(1.0 - sum(eq[:-1]), 10)   # so the column sums to exactly 1
                pr = _grid(pd.DataFrame({"state": states,
                                         "probability": st.session_state.get("or_dt_probs", eq)
                                         [:len(states)]}), "or_dt_pgrid", height=150)
                probs = pr["probability"].to_numpy(float)
                tot = float(np.nansum(probs))
                if abs(tot - 1) > 1e-9:
                    st.caption(tr(f"They sum to {tot:,.6g}; the analysis needs 1. "
                                  "Dividing each by the total would give "
                                  + ", ".join(f"{v / tot:.4f}" for v in probs) + ".",
                                  f"مجموعها {tot:,.6g} والتحليل يلزمه 1. وقسمة كلٍّ على المجموع تعطي "
                                  + "، ".join(f"{v / tot:.4f}" for v in probs) + "."))
                    if st.checkbox(tr("Rescale them to sum to 1", "أعِد قياسها ليكون المجموع 1"),
                                   value=True, key="or_dt_rescale") and tot > 0:
                        probs = probs / tot
        p = dcn.payoff(d[states].to_numpy(float), actions=d[d.columns[0]].astype(str).tolist(),
                       states=states, probabilities=probs, maximise=(sense == "max"))
    except (ValueError, KeyError) as ex_:
        st.error(str(ex_))
        return
    st.markdown("##### " + tr("The payoff table and its regrets", "جدول العوائد والندم"))
    c1, c2 = st.columns(2)
    with c1:
        _table(_flat(p.matrix))
    with c2:
        _table(_flat(p.regret))
    dom = dcn.dominance(p)
    if dom["dominated"]:
        st.warning(dom["note"][0])
    st.markdown("##### " + tr("Without probabilities: the criteria for uncertainty",
                              "بلا احتمالات: محكّات عدم التأكد"))
    u = dcn.under_uncertainty(p, alpha)
    _table(_flat(u["summary"]))
    _table(_flat(u["detail"]))
    _dec_hurwicz_chart(u, p)
    for n in u["note"]:
        st.info(n)
    if probs is not None:
        st.markdown("##### " + tr("With probabilities: expected value and the value of information",
                                  "بالاحتمالات: القيمة المتوقعة وقيمة المعلومات"))
        try:
            r = dcn.under_risk(p)
        except ValueError as ex_:
            st.error(str(ex_))
            return
        cc = st.columns(4)
        cc[0].metric(tr("Best action", "أفضل بديل"), str(r["chooses"]))
        cc[1].metric(tr("Expected value", "القيمة المتوقعة"), f"{r['expected value']:,.4f}")
        cc[2].metric(tr("With perfect information", "بمعلومات كاملة"),
                     f"{r['expected value with perfect information']:,.4f}")
        cc[3].metric("EVPI", f"{r['EVPI']:,.4f}")
        _table(_flat(r["table"]))
        _dec_ev_chart(r)
        for n in r["note"]:
            st.info(n)
        with st.expander(tr("An imperfect forecast: what is it worth?", "تنبؤ ناقص: ما قيمته؟"),
                         expanded=guided):
            st.caption(tr(
                "Give P(reading | state): one row per state, one column per reading the forecast can give. "
                "Each row must sum to 1.",
                "أعطِ الاحتمال الشرطي P(القراءة | الحالة): صفٌّ لكل حالة وعمودٌ لكل قراءة ممكنة للتنبؤ. "
                "ومجموع كل صف يجب أن يكون 1."))
            k = len(p.states)
            base = np.full((k, k), 0.2 / max(k - 1, 1))
            np.fill_diagonal(base, 0.8)
            L = _grid(pd.DataFrame(base, index=p.states,
                                   columns=[f"says {s}" for s in p.states]).reset_index(names="state"),
                      "or_dt_lik", height=180)
            cost = float(st.number_input(tr("What the forecast costs", "تكلفة التنبؤ"), 0.0, value=8.0,
                                         key="or_dt_cost"))
            try:
                Lm = L[[c for c in L.columns if c != "state"]].to_numpy(float)
                v = dcn.information_value(p, Lm, indicators=[c for c in L.columns if c != "state"],
                                          cost=cost)
            except ValueError as ex_:
                st.warning(str(ex_))
            else:
                cc = st.columns(4)
                cc[0].metric("EVSI", f"{v['EVSI']:,.4f}")
                cc[1].metric("EVPI", f"{v['EVPI']:,.4f}")
                cc[2].metric(tr("Efficiency", "الكفاءة"), f"{100 * v['efficiency']:.1f}%")
                cc[3].metric(tr("Worth buying", "يستحق الشراء"),
                             tr("yes", "نعم") if v["worth buying"] else tr("no", "لا"))
                _table(_flat(v["table"]))
                st.markdown("**" + tr("Revised probabilities", "الاحتمالات المنقّحة") + "**")
                _table(_flat(v["revision"]["posterior"]))
                for n in v["note"]:
                    st.info(n)
        txt = " ".join(r["note"])
        meth, refs = _methodology("risk", module=srp, chooses=r["chooses"], ev=r["expected value"],
                                  evpi=r["EVPI"],
                                  ev_pi=r["expected value with perfect information"], tag="risk")
        sheets = {tr("Payoffs", "العوائد"): p.matrix, tr("Regret", "الندم"): p.regret,
                  tr("Under risk", "في ظل المخاطرة"): r["table"],
                  tr("Criteria", "المحكّات"): u["summary"]}
    else:
        txt = " ".join(u["note"])
        picks = list(dict.fromkeys(u["summary"]["chooses"]))
        meth, refs = _methodology("uncertainty", module=srp, n_actions=len(p.actions),
                                  n_states=len(p.states), picks=picks, agree=(len(picks) == 1),
                                  alpha=alpha, dominated=dom["dominated"], tag="unc")
        sheets = {tr("Payoffs", "العوائد"): p.matrix, tr("Regret", "الندم"): p.regret,
                  tr("Criteria", "المحكّات"): u["summary"], tr("Detail", "التفصيل"): u["detail"]}
    _insight(txt)
    _exports(sheets, "aetheris_decision", "or_dt", meth, refs, txt,
             tr("Decision analysis", "تحليل القرار"))
    _code(srp.code("risk", matrix=p.matrix.to_numpy().tolist(),
                   probabilities=(list(probs) if probs is not None else [1 / len(p.states)] * len(p.states))),
          "or_dt_code")


def _dec_hurwicz_chart(u, p):
    d = u["hurwicz curve"]
    fig = go.Figure()
    for i, a in enumerate(p.actions):
        fig.add_trace(go.Scatter(x=d["α"], y=d[a], mode="lines", name=str(a),
                                 line=dict(color=PAL[i % len(PAL)], width=3)))
    for _, r in u["switch points"].iterrows():
        fig.add_vline(x=float(r["α"]), line_dash="dash", line_color="#c0392b",
                      annotation_text=f"{r['from']} → {r['to']}")
    ch.style_academic(fig, tr("Hurwicz: from total pessimism (α = 0) to total optimism (α = 1)",
                              "هورويتز: من التشاؤم التام (α = 0) إلى التفاؤل التام (α = 1)"),
                      x_title="α", y_title=tr("criterion value", "قيمة المحك"), rtl=is_ar())
    _chart(fig, "or_dt_hurwicz", "hurwicz")
    if len(u["switch points"]):
        st.caption(tr(
            "The dashed line is where the recommendation changes. If it falls well outside any plausible "
            "range for α the choice is firm; if it falls in the middle, the decision rests on the "
            "decision maker's outlook and should be presented that way.",
            "الخط المتقطع حيث تتغيّر التوصية. فإذا وقع بعيداً عن أي نطاق معقول لـα كان الاختيار راسخاً؛ "
            "وإذا وقع في الوسط فالقرار قائم على نظرة متخذه وينبغي أن يُعرض كذلك."))
    else:
        st.caption(tr("The recommendation never changes across the whole range of α, which is a strong "
                      "result: the choice does not depend on how optimistic the decision maker is.",
                      "لا تتغيّر التوصية على مدى α كله، وهذه نتيجة قوية: فالاختيار لا يتوقف على مدى "
                      "تفاؤل متخذ القرار."))


def _dec_ev_chart(r):
    t = r["table"]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=t["action"].astype(str), y=t["expected value"], marker_color=PAL[0],
                         name=tr("expected value", "القيمة المتوقعة"),
                         error_y=dict(type="data", array=t["std dev"], visible=True)))
    ch.style_academic(fig, tr("Expected value, with the spread of each action's payoffs",
                              "القيمة المتوقعة مع تشتت عوائد كل بديل"),
                      x_title="", y_title=tr("payoff", "العائد"), rtl=is_ar())
    _chart(fig, "or_dt_ev", "expected_value")
    st.caption(tr(
        "The bars rank the actions on expected value; the whiskers are one standard deviation of the "
        "payoff. Expected value alone is the right criterion only for someone indifferent to risk, or for "
        "a decision small and repeated enough that the average is what gets experienced.",
        "ترتّب الأعمدة البدائل بالقيمة المتوقعة؛ والخطوط انحرافٌ معياري واحد للعائد. والقيمة المتوقعة "
        "وحدها محكٌّ صحيح فقط لمن كان محايداً تجاه المخاطرة، أو لقرارٍ صغيرٍ متكررٍ بما يكفي ليكون "
        "المتوسط هو ما يُعاش."))


def _dec_tree(guided):
    if guided:
        st.info(tr(
            "A tree is the right form whenever information arrives between decisions — the value of "
            "waiting to see before committing is exactly what it computes and what a single expected-value "
            "calculation cannot. Rows are indented by depth; a row with probabilities under it is a chance "
            "node, one with choices a decision node.",
            "الشجرة هي الصورة الصحيحة كلما وصلت معلومات بين القرارات — فقيمة الانتظار للرؤية قبل الالتزام "
            "هي بالضبط ما تحسبه، وما لا يحسبه حسابُ قيمةٍ متوقعةٍ واحد. والصفوف مرتَّبة بالعمق؛ فالصف "
            "الذي تحته احتمالات عقدةُ احتمال، والذي تحته خيارات عقدةُ قرار."))
    default = pd.DataFrame({
        "node": ["start", "build large", "high demand", "low demand", "advertise", "works", "fails",
                 "accept", "build small", "high demand ", "low demand ", "do nothing"],
        "parent": ["", "start", "build large", "build large", "low demand", "advertise", "advertise",
                   "low demand", "start", "build small", "build small", "start"],
        "kind": ["decision", "chance", "terminal", "decision", "chance", "terminal", "terminal",
                 "terminal", "chance", "terminal", "terminal", "terminal"],
        "probability": [np.nan, np.nan, 0.55, 0.45, np.nan, 0.4, 0.6, np.nan, np.nan, 0.55, 0.45, np.nan],
        "payoff": [0.0, -180, 400, 100, -30, 180, 20, 0, -70, 180, 120, 0]})
    if st.button(tr("↩️ Load the example tree", "↩️ تحميل الشجرة المثال"), key="or_tr2_load"):
        st.session_state["or_tr2_data"] = default.copy()
    d = _grid(st.session_state.get("or_tr2_data", default).copy(), "or_tr2_grid", height=420)
    sense = st.radio(tr("Values are", "القيم"), ["max", "min"], horizontal=True, key="or_tr2_sense",
                     format_func=lambda s: tr("payoffs (maximise)", "عوائد (تعظيم)") if s == "max"
                     else tr("costs (minimise)", "تكاليف (تصغير)"))
    if not st.button(tr("▶️ Roll the tree back", "▶️ حُلّ الشجرة بالاستقراء العكسي"), key="or_tr2_run",
                     type="primary"):
        return
    try:
        d = d.dropna(subset=["node"])
        spec = _tree_from_table(d)
        t = dcn.roll_back(dcn.tree(spec), maximise=(sense == "max"))
    except (ValueError, KeyError, RecursionError) as ex_:
        st.error(tr(f"The tree could not be built: {ex_}", f"لم يتسنَّ بناء الشجرة: {ex_}"))
        return
    cc = st.columns(3)
    cc[0].metric(tr("Value of the tree", "قيمة الشجرة"), f"{t.value:,.4f}")
    cc[1].metric(tr("First choice", "القرار الأول"), str(t.chosen))
    tt = dcn.tree_table(t)
    cc[2].metric(tr("Nodes", "عدد العقد"), len(tt))
    show = tt.copy()
    show["node"] = ["   " * int(r["depth"]) + str(r["node"]) for _, r in show.iterrows()]
    _table(_flat(show[["node", "kind", "probability", "payoff", "value", "chosen branch",
                       "on the optimal path"]]))
    st.success(tr("The optimal path: ", "المسار الأمثل: ")
               + " → ".join(tt.loc[tt["on the optimal path"], "node"].astype(str)))
    with st.expander(tr("Every pure strategy, as a check", "كل استراتيجية صريحة، للتحقق"),
                     expanded=guided):
        en = dcn.enumerate_strategies(t, maximise=(sense == "max"))
        _table(_flat(en))
        st.caption(tr(
            f"The best strategy by enumeration is worth {en['expected value'].max():,.4f}, the same as "
            "the rolled-back value. Enumeration grows exponentially with the number of decisions and is "
            "no way to solve a real tree, which is exactly why backward induction exists.",
            f"أفضل استراتيجية بالحصر تساوي {en['expected value'].max():,.4f}، وهي قيمة الاستقراء العكسي "
            "نفسها. والحصر ينمو نمواً أُسّياً بعدد القرارات ولا يصلح لحل شجرةٍ حقيقية، وهذا بالضبط سبب "
            "وجود الاستقراء العكسي."))
    txt = _tree_interpret(t, tt)
    _insight(txt)
    meth, refs = _methodology("tree", module=srp, value=t.value, first=t.chosen, nodes=len(tt),
                              enumerated=True, tag="tree")
    _exports({tr("Tree", "الشجرة"): tt}, "aetheris_tree", "or_tr2", meth, refs, txt,
             tr("Decision tree", "شجرة القرار"))
    _code(srp.code("tree"), "or_tr2_code")


def _tree_from_table(d: pd.DataFrame) -> dict:
    """Turn a parent/child table into the nested form the engine takes."""
    rows = d.to_dict("records")
    by_parent = {}
    for r in rows:
        by_parent.setdefault(str(r.get("parent", "") or ""), []).append(r)
    roots = by_parent.get("", [])
    if len(roots) != 1:
        raise ValueError(f"Exactly one row must have an empty parent (the root); {len(roots)} do.")

    def build(r, seen):
        nm = str(r["node"])
        if nm in seen:
            raise ValueError(f"The node {nm!r} appears more than once in the chain, so the table is not "
                             "a tree.")
        node = {"name": nm, "kind": str(r.get("kind", "terminal") or "terminal"),
                "payoff": float(r.get("payoff", 0.0) or 0.0)}
        if r.get("probability") is not None and not pd.isna(r.get("probability")):
            node["probability"] = float(r["probability"])
        kids = by_parent.get(nm, [])
        if kids:
            node["children"] = [build(k, seen | {nm}) for k in kids]
        return node
    return build(roots[0], set())


def _tree_interpret(t, tt) -> str:
    path = " → ".join(tt.loc[tt["on the optimal path"], "node"].astype(str))
    chance = int((tt["kind"] == "chance").sum())
    dec = int((tt["kind"] == "decision").sum())
    if is_ar():
        return (f"قيمة الشجرة {t.value:,.4f}، والقرار الأول {t.chosen}. وتضمّ {dec} عقدة قرار و{chance} "
                f"عقدة احتمال. والمسار الأمثل: {path}. وحُلّت بالاستقراء العكسي، فكل عقدة احتمال تأخذ "
                "القيمة المتوقعة لفروعها وكل عقدة قرار تأخذ أفضلها — والعمل رجوعاً ضروري لأن الاختيار "
                "الصحيح في قرارٍ مبكر يتوقف على ما سيُختار بعده.")
    return (f"The tree is worth {t.value:,.4f} and the first choice is {t.chosen}. It has {dec} decision "
            f"node(s) and {chance} chance node(s). The optimal path is {path}. It was solved by backward "
            "induction: a chance node takes the expected value of its branches and a decision node the "
            "best of them — working backwards is necessary because the right choice at an early decision "
            "depends on what will be chosen after it.")


def _dec_utility(guided):
    if guided:
        st.info(tr(
            "Expected value treats a gamble worth 100 on average as equal to 100 for certain, which no one "
            "does. A concave utility function makes the certain sum worth more, and the gap — the risk "
            "premium — is what the decision maker would pay to be rid of the risk. It is the number that "
            "justifies insurance, forward contracts and diversification.",
            "تعدّ القيمة المتوقعة مقامرةً تساوي 100 في المتوسط مساويةً لـ100 مؤكدة، وهذا لا يفعله أحد. "
            "ودالة المنفعة المقعَّرة تجعل المبلغ المؤكد أعلى قيمة، والفرق — علاوة المخاطرة — هو ما يدفعه "
            "متخذ القرار للتخلص من المخاطرة. وهو الرقم الذي يبرّر التأمين والعقود الآجلة والتنويع."))
    d = _grid(pd.DataFrame({"payoff": [1000.0, 400.0, 0.0], "probability": [0.3, 0.5, 0.2]}),
              "or_ut_grid", height=170)
    c1, c2, c3 = st.columns(3)
    kind = c1.selectbox(tr("Utility function", "دالة المنفعة"),
                        ["exponential", "log", "power", "quadratic", "linear"], key="or_ut_kind",
                        format_func=lambda k: {"exponential": tr("exponential (constant absolute)",
                                                                 "أُسّية (تحفّز مطلق ثابت)"),
                                               "log": tr("logarithmic", "لوغاريتمية"),
                                               "power": tr("power (constant relative)",
                                                           "قوّة (تحفّز نسبي ثابت)"),
                                               "quadratic": tr("quadratic (mean-variance)",
                                                               "تربيعية (متوسط-تباين)"),
                                               "linear": tr("linear (risk-neutral)",
                                                            "خطية (محايدة)")}[k])
    par = c2.number_input(tr("Parameter (blank for a default)", "المعلمة (اتركها للقيمة الافتراضية)"),
                          value=0.001, format="%.6f", key="or_ut_par")
    wealth = float(c3.number_input(tr("Starting wealth", "الثروة الابتدائية"), 0.0, value=1000.0,
                                   key="or_ut_w"))
    try:
        d = d.dropna(subset=["payoff", "probability"])
        r = dcn.utility(d["payoff"], d["probability"], kind, float(par), wealth)
    except ValueError as ex_:
        st.error(str(ex_))
        return
    cc = st.columns(4)
    cc[0].metric(tr("Expected value", "القيمة المتوقعة"), f"{r['expected value']:,.4f}")
    cc[1].metric(tr("Certainty equivalent", "المكافئ المؤكد"), f"{r['certainty equivalent']:,.4f}")
    cc[2].metric(tr("Risk premium", "علاوة المخاطرة"), f"{r['risk premium']:,.4f}")
    cc[3].metric(tr("Attitude", "الموقف"),
                 {"risk-averse": tr("risk-averse", "متحفّظ"),
                  "risk-neutral": tr("neutral", "محايد"),
                  "risk-seeking": tr("risk-seeking", "مُقبل")}[r["attitude"]])
    st.caption(r["function"])
    _table(_flat(r["table"]))
    if kind == "exponential":
        curve = dcn.risk_attitude_curve(d["payoff"], d["probability"], kind)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=curve["risk aversion"], y=curve["certainty equivalent"], mode="lines",
                                 line=dict(color=PAL[0], width=3),
                                 name=tr("certainty equivalent", "المكافئ المؤكد")))
        fig.add_hline(y=float(r["expected value"]), line_dash="dash", line_color="#c0392b",
                      annotation_text=tr("expected value", "القيمة المتوقعة"))
        fig.add_vline(x=float(par), line_dash="dot", line_color="#333")
        ch.style_academic(fig, tr("How the certainty equivalent falls as risk aversion rises",
                                  "كيف ينخفض المكافئ المؤكد بزيادة التحفّز تجاه المخاطرة"),
                          x_title=tr("coefficient of absolute risk aversion",
                                     "معامل التحفّز المطلق"),
                          y_title=tr("certainty equivalent", "المكافئ المؤكد"), rtl=is_ar())
        _chart(fig, "or_ut_curve", "risk_aversion")
        st.caption(tr(
            "The utility function is an assumption, not an estimate from these data, so the honest way to "
            "present a result that depends on it is to show how it moves across the plausible range.",
            "دالة المنفعة افتراض لا تقديرٌ من هذه البيانات، فالعرض الصادق لنتيجةٍ تتوقف عليها أن يُبيَّن "
            "كيف تتحرك على المدى المعقول."))
    for n in r["note"]:
        st.info(n)
    txt = " ".join(r["note"])
    _insight(txt)
    meth, refs = _methodology("utility", module=srp, ev=r["expected value"],
                              ce=r["certainty equivalent"], premium=r["risk premium"],
                              attitude=r["attitude"], function=r["function"], tag="util")
    _exports({tr("Outcomes", "النتائج"): r["table"]}, "aetheris_utility", "or_ut", meth, refs, txt,
             tr("Utility and risk attitude", "المنفعة والموقف من المخاطرة"))
    _code(srp.code("utility"), "or_ut_code")


def _dec_eff(guided):
    if guided:
        st.info(tr(
            "Several activities, each with a record of returns over past years. Which mixes are efficient "
            "— no other mix gives more return at the same risk — and which measure of risk should decide? "
            "Variance is the classic answer, absolute deviation keeps the problem linear, and safety-first "
            "asks only about the chance of falling below a level you cannot survive.",
            "عدة أنشطة، لكلٍّ سجلٌّ من العوائد في سنواتٍ ماضية. فأي التأليفات كفؤة — لا يعطي غيرها عائداً "
            "أعلى بالمخاطرة نفسها — وأي مقياسٍ للمخاطرة يقرّر؟ التباين هو الجواب التقليدي، والانحراف "
            "المطلق يُبقي المسألة خطية، والأمان أولاً لا يسأل إلا عن احتمال الهبوط دون مستوى لا تنجو "
            "تحته."))
    df = get_memory() if has_data() else None
    use_own = False
    if df is not None and len(ds.analysis_columns(df)) >= 2:
        use_own = st.checkbox(tr("Use the loaded dataset", "استخدم البيانات المحمَّلة"), value=False,
                              key="or_eff_own")
    if use_own:
        cols = st.multiselect(tr("Activities (one column each)", "الأنشطة (عمود لكل نشاط)"),
                              ds.analysis_columns(df), default=ds.analysis_columns(df)[:4],
                              key="or_eff_cols")
        if len(cols) < 2:
            st.info(tr("Pick at least two activities.", "اختر نشاطين على الأقل."))
            return
        R = df[cols].dropna().to_numpy(float)
        nm = list(cols)
    else:
        demo = smp.farm_returns_demo().set_index("year")
        d = _grid(st.session_state.get("or_eff_data", demo.reset_index()).copy(), "or_eff_grid",
                  height=360)
        d = d.drop(columns=[c for c in ("year",) if c in d.columns]).dropna()
        if len(d) < 3:
            st.info(tr("At least three years of returns are needed.", "تلزم ثلاث سنوات من العوائد على الأقل."))
            return
        R, nm = d.to_numpy(float), list(d.columns)
    method = st.radio(tr("Risk measure", "مقياس المخاطرة"),
                      ["mean-variance", "motad", "safety-first", "dominance"], horizontal=True,
                      key="or_eff_m",
                      format_func=lambda m: {"mean-variance": tr("variance (E-V)", "التباين (E-V)"),
                                             "motad": tr("absolute deviation (MOTAD)",
                                                         "الانحراف المطلق (MOTAD)"),
                                             "safety-first": tr("safety first", "الأمان أولاً"),
                                             "dominance": tr("stochastic dominance",
                                                             "الهيمنة العشوائية")}[m])
    try:
        if method == "mean-variance":
            r = dcn.mean_variance(R, names=nm, targets=20)
            f = r["frontier"]
            _eff_frontier_chart(f, "std dev", nm, tr("Standard deviation of income",
                                                     "الانحراف المعياري للدخل"))
            _table(_flat(f))
            st.markdown("##### " + tr("Means and covariances", "المتوسطات والتغايرات"))
            c1, c2 = st.columns([1, 2])
            with c1:
                _table(_flat(r["means"].to_frame("mean")))
            with c2:
                _table(_flat(r["covariance"]))
            sheets = {tr("Frontier", "الحدود"): f, tr("Covariance", "التغاير"): r["covariance"]}
        elif method == "motad":
            tgt = float(st.number_input(tr("Target income for Target MOTAD (0 = skip)",
                                           "الدخل المستهدف لـTarget MOTAD (0 = تخطَّ)"), 0.0,
                                        value=float(np.round(R.mean() * 0.8)), key="or_eff_tgt"))
            r = dcn.motad(R, names=nm, targets=15, target_income=(tgt if tgt > 0 else None))
            f = r["frontier"]
            _eff_frontier_chart(f, "mean absolute deviation", nm,
                                tr("Mean absolute deviation of income",
                                   "متوسط الانحراف المطلق للدخل"))
            _table(_flat(f))
            sheets = {tr("MOTAD frontier", "حدود MOTAD"): f}
            if "target motad" in r:
                st.markdown("##### " + tr("Target MOTAD — only shortfalls are penalised",
                                          "Target MOTAD — لا يُعاقب إلا النقص"))
                _table(_flat(r["target motad"]))
                sheets[tr("Target MOTAD", "Target MOTAD")] = r["target motad"]
        elif method == "safety-first":
            dis = float(st.number_input(tr("Disaster level of income", "مستوى الدخل الكارثي"),
                                        value=float(np.round(R.mean(axis=0).min() * 0.9)),
                                        key="or_eff_dis"))
            r = dcn.safety_first(R, names=nm, disaster=dis)
            cc = st.columns(4)
            cc[0].metric(tr("Expected income", "الدخل المتوقع"), f"{r['expected income']:,.4f}")
            cc[1].metric(tr("Std dev", "الانحراف المعياري"), f"{r['std dev']:,.4f}")
            cc[2].metric(tr("Cover (z)", "التغطية (z)"), f"{r['z']:.4f}")
            cc[3].metric(tr("P(below)", "احتمال الهبوط"),
                         f"{100 * r['P(below disaster), normal']:.2f}%")
            _table(_flat(pd.DataFrame({tr("activity", "النشاط"): list(r["weights"].index),
                                       tr("safety-first plan", "خطة الأمان أولاً"):
                                       r["weights"].to_numpy(),
                                       tr("max-income plan", "خطة أقصى دخل"):
                                       r["expected-income plan"].to_numpy()})))
            sheets = {tr("Plans", "الخطط"): pd.DataFrame({"activity": list(r["weights"].index),
                                                          "safety first": r["weights"].to_numpy()})}
        else:
            c1, c2 = st.columns(2)
            a = c1.selectbox(tr("Prospect A", "البديل A"), nm, key="or_eff_a")
            b = c2.selectbox(tr("Prospect B", "البديل B"), nm,
                             index=min(1, len(nm) - 1), key="or_eff_b")
            ia, ib = nm.index(a), nm.index(b)
            r = dcn.stochastic_dominance(R[:, ia], R[:, ib], names=(a, b))
            st.success(r["verdict"])
            cc = st.columns(4)
            cc[0].metric(tr(f"mean {a}", f"متوسط {a}"), f"{r['means'][0]:,.4f}")
            cc[1].metric(tr(f"mean {b}", f"متوسط {b}"), f"{r['means'][1]:,.4f}")
            cc[2].metric(tr(f"sd {a}", f"انحراف {a}"), f"{r['std devs'][0]:,.4f}")
            cc[3].metric(tr(f"sd {b}", f"انحراف {b}"), f"{r['std devs'][1]:,.4f}")
            _dominance_chart(r, a, b)
            _table(_flat(r["grid"]))
            sheets = {tr("Dominance", "الهيمنة"): r["grid"]}
    except (ValueError, KeyError, np.linalg.LinAlgError) as ex_:
        st.error(str(ex_))
        return
    for n in r["note"]:
        st.info(n)
    txt = " ".join(r["note"])
    _insight(txt)
    meth, refs = _methodology("efficiency", module=srp, method=method, k=len(nm), n_obs=len(R),
                              dominance=(r.get("verdict") if method == "dominance" else None),
                              tag=method)
    _exports(sheets, f"aetheris_{method}", f"or_eff_{method}", meth, refs, txt,
             tr("Risk efficiency", "كفاءة المخاطرة"))
    _code(srp.code("efficiency"), f"or_eff_code_{method}")


def _eff_frontier_chart(f, risk_col, names, risk_label):
    y = f["expected return"] if "expected return" in f else f["expected income"]
    fig = go.Figure()
    if "efficient" in f and bool((~f["efficient"]).any()):
        lo = f[~f["efficient"]]
        fig.add_trace(go.Scatter(x=lo[risk_col], y=y[~f["efficient"]], mode="lines+markers",
                                 line=dict(color="#aaa", width=2, dash="dot"),
                                 marker=dict(size=5),
                                 name=tr("dominated branch", "الفرع المهيمَن عليه")))
        hi = f[f["efficient"]]
        yy = y[f["efficient"]]
    else:
        hi, yy = f, y
    fig.add_trace(go.Scatter(x=hi[risk_col], y=yy, mode="lines+markers",
                             line=dict(color=PAL[0], width=3),
                             name=tr("efficient frontier", "حدود الكفاءة")))
    ch.style_academic(fig, tr("The efficient frontier: no mix below it is worth considering",
                              "حدود الكفاءة: لا يستحق النظر تأليفٌ تحتها"),
                      x_title=risk_label, y_title=tr("expected income", "الدخل المتوقع"), rtl=is_ar())
    _chart(fig, "or_eff_frontier", "frontier")
    fig2 = go.Figure()
    for i, nm in enumerate(names):
        if nm in f:
            fig2.add_trace(go.Scatter(x=y, y=f[nm], mode="lines", stackgroup="one",
                                      name=str(nm), line=dict(color=PAL[i % len(PAL)])))
    ch.style_academic(fig2, tr("How the efficient mix changes along the frontier",
                               "كيف يتغيّر التأليف الكفؤ على الحدود"),
                      x_title=tr("expected income", "الدخل المتوقع"),
                      y_title=tr("share of the plan", "نصيب الخطة"), rtl=is_ar())
    _chart(fig2, "or_eff_mix", "frontier_mix")
    st.caption(tr(
        "Reading up the frontier, the plan shifts out of the steady activities and into the volatile ones. "
        "Nothing on the frontier dominates anything else on it — where to sit is the decision maker's "
        "attitude to risk, and the frontier's work is to rule out everything beneath it.",
        "بالصعود على الحدود تنتقل الخطة من الأنشطة المستقرة إلى المتقلبة. ولا يهيمن شيءٌ على الحدود على "
        "شيءٍ آخر عليها — فموضع الجلوس هو موقف متخذ القرار من المخاطرة، وعمل الحدود أن تستبعد كل ما "
        "تحتها."))


def _dominance_chart(r, a, b):
    g = r["grid"]
    from plotly.subplots import make_subplots
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=g["value"], y=g[f"F({a})"], mode="lines", name=f"F({a})",
                             line=dict(color=PAL[0], width=3, shape="hv")), secondary_y=False)
    fig.add_trace(go.Scatter(x=g["value"], y=g[f"F({b})"], mode="lines", name=f"F({b})",
                             line=dict(color=PAL[2], width=3, shape="hv")), secondary_y=False)
    fig.add_trace(go.Scatter(x=g["value"], y=g["integral of the difference"], mode="lines",
                             name=tr("integral of the difference", "تكامل الفرق"),
                             line=dict(color="#c0392b", width=2, dash="dot")), secondary_y=True)
    fig.add_hline(y=0, line_color="#999", line_width=1)
    ch.style_academic(fig, tr("Cumulative distributions: dominance is about which curve lies left",
                              "الدوال التراكمية: الهيمنة في أي منحنى يقع إلى اليسار"),
                      x_title=tr("income", "الدخل"), y_title=tr("cumulative probability", "الاحتمال التراكمي"),
                      rtl=is_ar())
    fig.update_yaxes(title_text=tr("integral", "التكامل"), secondary_y=True)
    _chart(fig, "or_eff_dom", "dominance")
    st.caption(tr(
        "First-degree dominance means one curve never lies above the other — every decision maker who "
        "prefers more to less agrees. Second-degree means the dotted integral never turns negative — "
        "every risk-averse one agrees. Where neither holds, the choice genuinely needs a utility function.",
        "الهيمنة من الدرجة الأولى تعني أن منحنى لا يعلو الآخر أبداً — فيوافق كل من يفضّل الأكثر على "
        "الأقل. والثانية تعني أن التكامل المنقَّط لا يصير سالباً — فيوافق كل متحفّظ تجاه المخاطرة. وحيث "
        "لا تتحقق أيٌّ منهما يحتاج الاختيار فعلاً إلى دالة منفعة."))


def _dec_sim(guided):
    if guided:
        st.info(tr(
            "Give each uncertain input a distribution and a formula that combines them; the simulation "
            "answers what a point estimate cannot — not what happens on average, but how often the result "
            "is unacceptable.",
            "أعطِ كل مدخلٍ غير مؤكد توزيعاً، وصيغةً تجمعها؛ فتجيب المحاكاة عما لا يجيبه التقدير النقطي — "
            "لا ما يحدث في المتوسط، بل كم مرةً تكون النتيجة غير مقبولة."))
    d = _grid(pd.DataFrame({"input": ["yield_t", "price", "cost", "area"],
                            "distribution": ["triangular", "normal", "uniform", "fixed"],
                            "p1": [2.0, 320.0, 450.0, 50.0],
                            "p2": [3.2, 45.0, 620.0, np.nan],
                            "p3": [4.1, np.nan, np.nan, np.nan]}), "or_sim_grid", height=220)
    st.caption(tr(
        "normal: p1 = mean, p2 = sd · triangular: p1 = low, p2 = most likely, p3 = high · "
        "uniform: p1 = low, p2 = high · lognormal: p1 = mean, p2 = sd · fixed: p1 = the value",
        "اعتدالي: p1 المتوسط وp2 الانحراف · مثلثي: p1 الأدنى وp2 الأكثر احتمالاً وp3 الأعلى · "
        "منتظم: p1 الأدنى وp2 الأعلى · لوغاريتمي اعتدالي: p1 المتوسط وp2 الانحراف · ثابت: p1 القيمة"))
    formula = st.text_input(tr("Formula in terms of the input names",
                               "الصيغة بأسماء المدخلات"),
                            value="area * (yield_t * price - cost)", key="or_sim_f")
    c1, c2, c3 = st.columns(3)
    n = int(c1.number_input(tr("Draws", "عدد السحبات"), 500, 200000, 10000, step=500, key="or_sim_n"))
    seed = int(c2.number_input(tr("Seed", "البذرة"), 1, 10**6, 20250, key="or_sim_seed"))
    thr = float(c3.number_input(tr("Unacceptable below", "غير مقبول دون"), value=20000.0,
                                key="or_sim_thr"))
    if not st.button(tr("🎲 Run", "🎲 نفّذ"), key="or_sim_run", type="primary"):
        return
    try:
        d = d.dropna(subset=["input", "distribution"])
        draws = {}
        for _, r in d.iterrows():
            kind = str(r["distribution"]).strip().lower()
            ps = [r.get("p1"), r.get("p2"), r.get("p3")]
            ps = [float(x) for x in ps if x is not None and not pd.isna(x)]
            draws[str(r["input"]).strip()] = tuple([kind] + ps)
        names = list(draws)
        expr = str(formula)
        bad = [t for t in __import__("re").findall(r"[A-Za-z_][A-Za-z0-9_]*", expr)
               if t not in names and t not in ("min", "max", "abs", "exp", "log", "sqrt")]
        if bad:
            raise ValueError(tr(f"The formula refers to {', '.join(bad)}, which is not an input.",
                                f"تشير الصيغة إلى {'، '.join(bad)} وليست من المدخلات."))

        def fn(**kw):
            safe = {"min": min, "max": max, "abs": abs, "exp": np.exp, "log": np.log, "sqrt": np.sqrt}
            return float(eval(expr, {"__builtins__": {}}, {**safe, **kw}))
        with st.spinner(tr("Simulating…", "جارٍ المحاكاة…")):
            r = dcn.monte_carlo(fn, draws, n=n, seed=seed, threshold=thr)
    except (ValueError, KeyError, SyntaxError, NameError, TypeError, ZeroDivisionError) as ex_:
        st.error(tr(f"The simulation could not run: {ex_}", f"لم يتسنَّ تنفيذ المحاكاة: {ex_}"))
        return
    cc = st.columns(4)
    cc[0].metric(tr("Mean", "المتوسط"), f"{r['mean']:,.2f}")
    cc[1].metric(tr("Std dev", "الانحراف المعياري"), f"{r['std dev']:,.2f}")
    cc[2].metric(tr("P5 – P95", "المئين 5 – 95"),
                 f"{r['percentiles']['P5']:,.0f} – {r['percentiles']['P95']:,.0f}")
    cc[3].metric(tr(f"P(below {thr:,.0f})", f"احتمال الهبوط دون {thr:,.0f}"),
                 f"{100 * r['P(below threshold)']:.2f}%")
    fig = go.Figure(go.Histogram(x=r["draws"], nbinsx=60, marker_color=PAL[0],
                                 name=tr("outcome", "النتيجة")))
    fig.add_vline(x=float(thr), line_dash="dash", line_color="#c0392b",
                  annotation_text=tr("threshold", "الحد"))
    fig.add_vline(x=float(r["mean"]), line_dash="dot", line_color="#333",
                  annotation_text=tr("mean", "المتوسط"))
    ch.style_academic(fig, tr("The distribution of the outcome", "توزيع النتيجة"),
                      x_title=tr("outcome", "النتيجة"), y_title=tr("draws", "السحبات"), rtl=is_ar())
    _chart(fig, "or_sim_hist", "monte_carlo")
    _table(_flat(pd.DataFrame({tr("percentile", "المئين"): list(r["percentiles"]),
                               tr("outcome", "النتيجة"): list(r["percentiles"].values())})))
    st.markdown("##### " + tr("What drives the outcome", "ما يحرّك النتيجة"))
    t = r["tornado"]
    fig2 = go.Figure(go.Bar(x=t["rank correlation with the outcome"], y=t["input"].astype(str),
                            orientation="h",
                            marker_color=[PAL[0] if v > 0 else "#c0392b"
                                          for v in t["rank correlation with the outcome"]]))
    ch.style_academic(fig2, tr("Rank correlation of each input with the outcome",
                               "ارتباط رتب كل مدخل بالنتيجة"),
                      x_title=tr("rank correlation", "ارتباط الرتب"), y_title="", rtl=is_ar())
    _chart(fig2, "or_sim_tornado", "tornado")
    _table(_flat(t))
    for n_ in r["note"]:
        st.info(n_)
    txt = " ".join(r["note"])
    _insight(txt)
    meth, refs = _methodology("simulation", module=srp, n=n, mean=r["mean"], sd=r["std dev"],
                              driver=(t["input"].iloc[0] if len(t) else None), threshold=thr,
                              prob=r["P(below threshold)"], tag="sim")
    _exports({tr("Percentiles", "المئينات"): pd.DataFrame(
        {"percentile": list(r["percentiles"]), "outcome": list(r["percentiles"].values())}),
        tr("Drivers", "المحرّكات"): t}, "aetheris_monte_carlo", "or_sim", meth, refs, txt,
        tr("Monte Carlo risk analysis", "تحليل المخاطرة بمونت كارلو"))
    _code(srp.code("simulation"), "or_sim_code")


# ==========================================================
# 9. nonlinear programming  (v2.0.2)
# ==========================================================
_NL_EXAMPLES = {
    "a quadratic bowl": ("(x1 - 3)**2 + 2*(x2 - 1)**2 + x1*x2", [0.0, 0.0],
                         ("Convex with one optimum — the case where every method agrees and the only "
                          "question is how fast.",
                          "محدَّبة بحلٍّ واحد — الحالة التي تتفق فيها كل الطرق ولا يبقى إلا سؤال السرعة.")),
    "Rosenbrock's valley": ("100*(x2 - x1**2)**2 + (1 - x1)**2", [-1.2, 1.0],
                            ("The classic ill-conditioned test: the optimum sits in a curved valley, "
                             "and steepest descent needs hundreds of iterations where Newton needs tens.",
                             "اختبار سوء التكييف الكلاسيكي: الحل الأمثل في وادٍ منحنٍ، فيحتاج أشدّ "
                             "الانحدار مئات التكرارات حيث يحتاج نيوتن عشرات.")),
    "two hills and a saddle": ("x1**4 - 3*x1**2 + x2**2", [1.0, 0.5],
                               ("Two minima and a saddle between them. The gradient vanishes at all "
                                "three, so the second-order condition is what tells them apart.",
                                "حدّان أدنيان ونقطة سرج بينهما. والتدرّج يتلاشى عند الثلاثة، فالشرط "
                                "من الرتبة الثانية هو ما يفرّق بينها.")),
    "a production surface": ("-(12*x1**0.5 + 9*x2**0.5 - 0.4*x1 - 0.3*x2)", [4.0, 4.0],
                             ("Diminishing returns to two inputs, written as a minimisation of the "
                              "negative profit — the usual shape in production economics.",
                              "تناقص العوائد لمُدخلين، مكتوباً تصغيراً للربح السالب — الشكل المعتاد "
                              "في اقتصاديات الإنتاج.")),
}


def _nl_page(guided):
    sub = st.radio(tr("Problem", "المسألة"),
                   ["unconstrained", "line", "lagrange", "kkt", "quadratic", "families"],
                   horizontal=True, key="or_nl_sub",
                   format_func=lambda s: {"unconstrained": tr("⛰️ Unconstrained", "⛰️ غير مقيدة"),
                                          "line": tr("📏 Line search", "📏 البحث أحادي البعد"),
                                          "lagrange": tr("🔗 Lagrange", "🔗 لاغرانج"),
                                          "kkt": tr("✅ KKT conditions", "✅ شروط KKT"),
                                          "quadratic": tr("◻️ Quadratic", "◻️ تربيعية"),
                                          "families": tr("🧩 Special families",
                                                         "🧩 عائلات خاصة")}[s])
    {"unconstrained": _nl_free, "line": _nl_line, "lagrange": _nl_lag, "kkt": _nl_kkt,
     "quadratic": _nl_quad, "families": _nl_fam}[sub](guided)


def _nl_fn(key: str, default: str, names_default="x1, x2"):
    """The shared function-entry box, with its parsed derivatives shown."""
    txt = st.text_area(tr("The function f(x), in Python notation", "الدالة f(x) بترميز بايثون"),
                       value=default, height=80, key=f"{key}_txt")
    nm = st.text_input(tr("Variables, in order", "المتغيرات بالترتيب"), value=names_default,
                       key=f"{key}_nm")
    names = [v.strip() for v in str(nm).replace(",", " ").split() if v.strip()]
    try:
        fn = nlm.function(txt, names or None)
    except ValueError as ex_:
        st.error(str(ex_))
        return None
    with st.expander(tr("The function and its exact derivatives", "الدالة ومشتقاتها الدقيقة"),
                     expanded=False):
        st.latex(_nl_latex(fn))
        c1, c2 = st.columns([1, 1])
        with c1:
            st.markdown("**" + tr("Gradient", "التدرّج") + "**")
            _table(_flat(fn.gradient_written()))
        with c2:
            st.markdown("**" + tr("Hessian", "مصفوفة هِس") + "**")
            _table(_flat(fn.hessian_written().reset_index(names="∂²f/∂")))
        st.caption(tr(
            "The derivatives are exact symbolic derivatives, not finite differences. That matters for "
            "Newton's method in particular: a finite-difference Hessian is the usual reason a worked "
            "example fails to reproduce.",
            "المشتقات رمزية دقيقة لا فروقاً منتهية. وهذا مهم لطريقة نيوتن خاصة: فمصفوفة هِس بالفروق "
            "المنتهية هي السبب المعتاد في تعذّر إعادة إنتاج مثالٍ محلول."))
    return fn


def _nl_latex(fn) -> str:
    import sympy as _sp
    try:
        return f"f({', '.join(fn.names)}) = {_sp.latex(fn.expr)}"
    except (TypeError, ValueError):
        return fn.written()


def _nl_free(guided):
    if guided:
        st.info(tr(
            "Two conditions decide an unconstrained optimum, and both are reported because the first "
            "alone is not enough: the gradient must vanish, and the Hessian must have the right "
            "curvature. A point where the gradient vanishes and the curvature is mixed is a saddle "
            "point, and no stopping rule built on the gradient can tell it from an optimum.",
            "شرطان يحسمان الحل الأمثل غير المقيد، ويُعرض الاثنان لأن الأول وحده لا يكفي: يجب أن "
            "يتلاشى التدرّج، وأن يكون لمصفوفة هِس الانحناء الصحيح. والنقطة التي يتلاشى عندها التدرّج "
            "ويختلط انحناؤها نقطةُ سرج، ولا تستطيع قاعدة توقّفٍ مبنية على التدرّج تمييزها عن الحل "
            "الأمثل."))
    pick = st.selectbox(tr("Start from an example", "ابدأ من مثال"), list(_NL_EXAMPLES),
                        key="or_nl_ex")
    txt, start, blurb = _NL_EXAMPLES[pick]
    st.caption(tr(*blurb))
    fn = _nl_fn("or_nl", txt, ", ".join(f"x{i + 1}" for i in range(2)))
    if fn is None:
        return
    st.markdown("##### " + tr("The analytic route: solve ∇f = 0 and classify",
                              "الطريق التحليلي: حلّ ∇f = 0 وصنّف"))
    sp = nlm.stationary_points(fn)
    if len(sp["table"]):
        _table(_flat(sp["table"]))
    for n_ in sp["note"]:
        st.info(n_)
    st.markdown("##### " + tr("The iterative route, with its path", "الطريق التكراري ومساره"))
    c1, c2, c3 = st.columns(3)
    s0 = c1.text_input(tr("Starting point", "نقطة البداية"),
                       value=", ".join(str(v) for v in start[:fn.n]) if fn.n <= len(start)
                       else ", ".join("1" for _ in range(fn.n)), key="or_nl_start")
    cap = int(c2.number_input(tr("Iteration limit", "حدّ التكرار"), 10, 100000, 500, step=10,
                              key="or_nl_cap"))
    tolx = float(c3.select_slider(tr("Gradient tolerance", "تسامح التدرّج"),
                                  [1e-4, 1e-6, 1e-8, 1e-10, 1e-12], value=1e-8, key="or_nl_tol",
                                  format_func=lambda v: f"{v:.0e}"))
    try:
        x0 = [float(v) for v in str(s0).replace(",", " ").split()]
        if len(x0) != fn.n:
            raise ValueError(f"The function has {fn.n} variables but {len(x0)} were given.")
    except ValueError as ex_:
        st.error(str(ex_))
        return
    cmp = nlm.compare_methods(fn, x0, tol=tolx, cap=cap)
    _table(_flat(cmp["table"]))
    for n_ in cmp["note"]:
        st.info(n_)
    which = st.radio(tr("Show the path of", "اعرض مسار"), ["newton", "bfgs", "gradient"],
                     horizontal=True, key="or_nl_which",
                     format_func=lambda m: {"newton": tr("Newton-Raphson", "نيوتن-رافسون"),
                                            "bfgs": tr("BFGS", "BFGS"),
                                            "gradient": tr("steepest descent",
                                                            "أشدّ الانحدار")}[m])
    run = cmp["runs"].get(which)
    if run is None:
        st.warning(tr("That method did not produce a path on this function.",
                      "لم تُنتج تلك الطريقة مساراً على هذه الدالة."))
        return
    cc = st.columns(4)
    cc[0].metric(tr("f at the optimum", "قيمة f عند الحل"), f"{run.f:,.8g}")
    cc[1].metric("‖∇f‖", f"{run.gradient_norm:.3e}")
    cc[2].metric(tr("Iterations", "التكرارات"), run.iterations)
    cc[3].metric(tr("Converged", "تقارب"), tr("yes", "نعم") if run.converged else tr("no", "لا"))
    _table(_flat(run.path.head(60)), height=320)
    if len(run.path) > 60:
        st.caption(tr(f"The first 60 of {len(run.path)} iterations are shown; the full path is in the "
                      "Excel export.",
                      f"تُعرض أول 60 تكرارة من {len(run.path)}؛ والمسار كامل في تصدير Excel."))
    _nl_converge_chart(cmp["runs"])
    if fn.n == 2:
        _nl_contour(fn, cmp["runs"], which)
    for n_ in run.note:
        st.info(n_)
    txt_i = " ".join(run.note)
    _insight(txt_i)
    meth, refs = _methodology("unconstrained", module=opr, method=run.method,
                              iterations=run.iterations, converged=run.converged, f=run.f,
                              gnorm=run.gradient_norm, n=fn.n,
                              agrees=("agrees." in " ".join(run.note)), tag="free")
    _exports({tr("Path", "المسار"): run.path, tr("Methods", "الطرق"): cmp["table"],
              tr("Stationary points", "النقاط الحرجة"): sp["table"]},
             "aetheris_unconstrained", "or_nl", meth, refs, txt_i,
             tr("Unconstrained optimisation", "الأمثلية غير المقيدة"))
    _code(opr.code("unconstrained", f=fn.text, start=x0), "or_nl_code")


def _nl_converge_chart(runs):
    fig = go.Figure()
    for i, (k, r) in enumerate(runs.items()):
        if r is None or not len(r.path):
            continue
        fig.add_trace(go.Scatter(x=r.path["iteration"], y=np.maximum(r.path["‖∇f‖"], 1e-18),
                                 mode="lines", name=r.method,
                                 line=dict(color=PAL[i % len(PAL)], width=3)))
    ch.style_academic(fig, tr("How fast the gradient dies: the whole case for curvature information",
                              "سرعة تلاشي التدرّج: كل الحجة لمعلومات الانحناء"),
                      x_title=tr("iteration", "التكرارة"), y_title="‖∇f‖", rtl=is_ar())
    fig.update_yaxes(type="log")
    _chart(fig, "or_nl_conv", "convergence")
    st.caption(tr(
        "On a log scale a straight line is linear convergence and a curve bending downwards is "
        "quadratic. Steepest descent gives the straight line, Newton the bend — and the gap between "
        "them widens as the function becomes more ill-conditioned.",
        "على المقياس اللوغاريتمي يكون الخط المستقيم تقارباً خطياً والمنحنى الهابط تقارباً تربيعياً. "
        "فأشدّ الانحدار يعطي المستقيم ونيوتن يعطي الانحناء — وتتسع الفجوة بينهما بزيادة سوء التكييف."))


def _nl_contour(fn, runs, which):
    run = runs.get(which)
    if run is None or not len(run.path):
        return
    xs = run.path[fn.names[0]].to_numpy(float)
    ys = run.path[fn.names[1]].to_numpy(float)
    pad = max(np.ptp(xs), np.ptp(ys), 1.0) * 0.35
    gx = np.linspace(min(xs.min(), -pad) - pad, max(xs.max(), pad) + pad, 110)
    gy = np.linspace(min(ys.min(), -pad) - pad, max(ys.max(), pad) + pad, 110)
    Z = np.empty((len(gy), len(gx)))
    for i, yv in enumerate(gy):
        for j, xv in enumerate(gx):
            try:
                Z[i, j] = fn.f([xv, yv])
            except (ValueError, FloatingPointError, ZeroDivisionError):
                Z[i, j] = np.nan
    finite = Z[np.isfinite(Z)]
    if finite.size:
        hi = np.nanpercentile(finite, 97)
        Z = np.where(Z > hi, hi, Z)
    fig = go.Figure(go.Contour(x=gx, y=gy, z=Z, ncontours=28, colorscale="Blues",
                               contours=dict(showlines=True), showscale=False, opacity=0.85))
    for i, (k, r) in enumerate(runs.items()):
        if r is None or not len(r.path):
            continue
        fig.add_trace(go.Scatter(x=r.path[fn.names[0]], y=r.path[fn.names[1]],
                                 mode="lines+markers", name=r.method,
                                 line=dict(color=PAL[i % len(PAL)],
                                           width=4 if k == which else 2,
                                           dash=None if k == which else "dot"),
                                 marker=dict(size=7 if k == which else 4)))
    ch.style_academic(fig, tr("The search path across the contours", "مسار البحث على خطوط التساوي"),
                      x_title=fn.names[0], y_title=fn.names[1], rtl=is_ar())
    _chart(fig, "or_nl_contour", "search_path")
    st.caption(tr(
        "Steepest descent turns at a right angle to the contour at every step, which is why it "
        "zig-zags across an elongated valley instead of running down it. Newton's path cuts across "
        "because it uses the curvature; that picture is the argument for second derivatives.",
        "ينعطف أشدّ الانحدار بزاوية قائمة على خط التساوي في كل خطوة، ولهذا يتعرّج عبر الوادي الممتد "
        "بدل أن يجري فيه. ومسار نيوتن يقطعه لأنه يستخدم الانحناء؛ وهذه الصورة هي الحجة للمشتقات "
        "الثانية."))


def _nl_line(guided):
    if guided:
        st.info(tr(
            "One variable, one interval, and the question of how few evaluations suffice. Golden "
            "section keeps a constant 61.8% of the interval and reuses one test point, so each "
            "iteration costs one new evaluation; Fibonacci is optimal when the budget is fixed in "
            "advance; bisection on the derivative cannot diverge. All three assume the function has a "
            "single valley on the interval — the assumption to check rather than hope for.",
            "متغيّر واحد وفترة واحدة والسؤال: كم تقييماً يكفي. فالنسبة الذهبية تُبقي 61.8% ثابتة من "
            "الفترة وتعيد استخدام نقطة اختبار، فتكلّف كل تكرارة تقييماً جديداً واحداً؛ وفيبوناتشي "
            "أمثل حين تكون الميزانية محدَّدة مقدماً؛ والتنصيف على المشتقة لا يستطيع التباعد. وتفترض "
            "الثلاث أن للدالة وادياً واحداً على الفترة — وهو افتراض يُفحص لا يُرجى."))
    c1, c2, c3 = st.columns(3)
    txt = c1.text_input(tr("f(x)", "f(x)"), value="(x - 1.3)**2 + 0.5*sin(3*x)", key="or_ls_f")
    lo = float(c2.number_input(tr("Interval from", "الفترة من"), value=-4.0, key="or_ls_lo"))
    hi = float(c3.number_input(tr("to", "إلى"), value=5.0, key="or_ls_hi"))
    rule = st.radio(tr("Rule", "القاعدة"), ["golden", "fibonacci", "bisection"], horizontal=True,
                    key="or_ls_rule",
                    format_func=lambda r: {"golden": tr("golden section", "النسبة الذهبية"),
                                           "fibonacci": tr("Fibonacci", "فيبوناتشي"),
                                           "bisection": tr("bisection on f′",
                                                            "التنصيف على f′")}[r])
    try:
        fn = nlm.function(txt, ["x"])
    except ValueError as ex_:
        st.error(str(ex_))
        return
    f1 = lambda t: fn.f([t])
    d1 = lambda t: float(fn.g([t])[0])
    try:
        if rule == "golden":
            tol = float(st.select_slider(tr("Stop when the interval is narrower than",
                                            "توقّف عندما تضيق الفترة عن"),
                                         [1e-2, 1e-4, 1e-6, 1e-8, 1e-10], value=1e-6,
                                         key="or_ls_tol", format_func=lambda v: f"{v:.0e}"))
            r = nlm.golden_section(f1, lo, hi, tol=tol)
            width = float(r["table"]["width"].iloc[-1])
        elif rule == "fibonacci":
            n = int(st.slider(tr("Evaluations available", "التقييمات المتاحة"), 4, 60, 20,
                              key="or_ls_n"))
            r = nlm.fibonacci_search(f1, lo, hi, n=n)
            width = float(r["final width"])
        else:
            r = nlm.bisection_search(d1, lo, hi)
            width = float(r["table"]["width"].iloc[-1])
    except ValueError as ex_:
        st.warning(str(ex_))
        return
    cc = st.columns(4)
    cc[0].metric(tr("Optimum at", "الحل الأمثل عند"), f"{r['x']:,.8g}")
    cc[1].metric("f(x*)", f"{f1(r['x']):,.8g}")
    cc[2].metric(tr("Iterations", "التكرارات"), r.get("iterations", len(r["table"])))
    cc[3].metric(tr("Final interval", "الفترة النهائية"), f"{width:.3e}")
    _table(_flat(r["table"].head(40)), height=320)
    _nl_line_chart(f1, lo, hi, r, rule)
    if "reference x" in r:
        st.caption(tr(
            f"An independent bounded solver puts the optimum at {r['reference x']:,.8g} against "
            f"{r['x']:,.8g} here — the check that the rule was implemented correctly.",
            f"يضع حلّالٌ مستقل مقيَّد الحل الأمثل عند {r['reference x']:,.8g} مقابل {r['x']:,.8g} "
            "هنا — وهو التحقق من صحة تنفيذ القاعدة."))
    for n_ in r["note"]:
        st.info(n_)
    txt_i = " ".join(r["note"])
    _insight(txt_i)
    meth, refs = _methodology("linesearch", module=opr,
                              method={"golden": "golden-section", "fibonacci": "Fibonacci",
                                      "bisection": "bisection"}[rule],
                              x=r["x"], iterations=r.get("iterations", len(r["table"])),
                              evaluations=r.get("evaluations", 0), width=width, tag=rule)
    _exports({tr("Iterations", "التكرارات"): r["table"]}, "aetheris_line_search", "or_ls", meth,
             refs, txt_i, tr("One-dimensional search", "البحث أحادي البعد"))
    _code(opr.code("linesearch"), "or_ls_code")


def _nl_line_chart(f1, lo, hi, r, rule):
    xs = np.linspace(lo, hi, 500)
    ys = [f1(v) for v in xs]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name="f(x)",
                             line=dict(color=PAL[0], width=3)))
    t = r["table"]
    for col, nm, colour in (("a", "a", "#999"), ("b", "b", "#999")):
        if col in t:
            fig.add_vline(x=float(t[col].iloc[-1]), line_dash="dot", line_color=colour)
    if "x1" in t and "x2" in t:
        fig.add_trace(go.Scatter(x=t["x1"], y=t["f(x1)"], mode="markers",
                                 name=tr("test point x₁", "نقطة الاختبار x₁"),
                                 marker=dict(color=PAL[2], size=8, symbol="circle-open")))
        fig.add_trace(go.Scatter(x=t["x2"], y=t["f(x2)"], mode="markers",
                                 name=tr("test point x₂", "نقطة الاختبار x₂"),
                                 marker=dict(color=PAL[3], size=8, symbol="square-open")))
    fig.add_trace(go.Scatter(x=[r["x"]], y=[f1(r["x"])], mode="markers",
                             name=tr("optimum", "الحل الأمثل"),
                             marker=dict(color="#c0392b", size=14, symbol="star")))
    ch.style_academic(fig, tr("The function, the test points and the interval that survived",
                              "الدالة ونقاط الاختبار والفترة الباقية"),
                      x_title="x", y_title="f(x)", rtl=is_ar())
    _chart(fig, f"or_ls_fig_{rule}", "line_search")
    if "width" in t and len(t) > 2:
        fig2 = go.Figure(go.Scatter(x=t["iteration"], y=t["width"], mode="lines+markers",
                                    line=dict(color=PAL[1], width=3)))
        ch.style_academic(fig2, tr("The interval closing, iteration by iteration",
                                   "انغلاق الفترة تكرارةً بعد تكرارة"),
                          x_title=tr("iteration", "التكرارة"), y_title=tr("width", "العرض"),
                          rtl=is_ar())
        fig2.update_yaxes(type="log")
        _chart(fig2, f"or_ls_width_{rule}", "interval_width")
        st.caption(tr(
            "A straight line on the log scale means the interval shrinks by a constant factor every "
            "iteration, which is exactly what the golden section guarantees and why its rate does not "
            "depend on the function.",
            "الخط المستقيم على المقياس اللوغاريتمي يعني تقلّص الفترة بمعامل ثابت في كل تكرارة، وهو "
            "بالضبط ما تضمنه النسبة الذهبية وسبب استقلال معدلها عن الدالة."))


def _nl_lag(guided):
    if guided:
        st.info(tr(
            "An equality-constrained optimum is found by forming the Lagrangian L = f − Σ λᵢgᵢ and "
            "solving for its stationary points. The multipliers are not a by-product: each one is the "
            "rate at which the optimum would improve if that constraint were relaxed by a unit, which "
            "is the same shadow price the simplex method reports for a linear programme.",
            "يُوجد الحل الأمثل المقيَّد بمساواة بتشكيل دالة لاغرانج L = f − Σ λᵢgᵢ والحلّ لنقاطها "
            "الحرجة. والمضاعفات ليست ناتجاً عرضياً: فكلٌّ منها معدل تحسُّن الحل الأمثل لو خُفِّف ذلك "
            "القيد بوحدة، وهو السعر الظلي نفسه الذي تعرضه طريقة السمبلكس للبرمجة الخطية."))
    ex = st.selectbox(tr("Example", "مثال"),
                      ["utility and a budget", "output and a resource", "distance to a line"],
                      key="or_lg_ex")
    presets = {"utility and a budget": ("x**0.5 * y**0.5", "x, y", "2*x + 4*y = 100"),
               "output and a resource": ("20*x**0.6 * y**0.4", "x, y", "x + y = 50"),
               "distance to a line": ("(x - 4)**2 + (y - 3)**2", "x, y", "x + 2*y = 6")}
    f0, nm0, g0 = presets[ex]
    fn = _nl_fn("or_lg", f0, nm0)
    if fn is None:
        return
    cons = st.text_area(tr("Equality constraints, one per line (g(x) = 0 or lhs = rhs)",
                           "قيود المساواة، قيدٌ في كل سطر (g(x) = 0 أو طرفٌ = طرف)"),
                        value=g0, height=90, key="or_lg_c")
    sense = st.radio(tr("The problem is a", "المسألة"), ["max", "min"], horizontal=True,
                     key="or_lg_sense",
                     format_func=lambda s: tr("maximisation", "تعظيم") if s == "max"
                     else tr("minimisation", "تصغير"))
    try:
        r = nlm.lagrange(fn, [c for c in str(cons).splitlines() if c.strip()])
    except ValueError as ex_:
        st.error(str(ex_))
        return
    st.latex(_nl_lagrangian_latex(r))
    if not len(r["table"]):
        st.warning(tr("The system has no real solution, so there is no interior candidate to report.",
                      "لا حلَّ حقيقياً للنظام، فلا مرشَّح داخلي يُعرض."))
        return
    t = r["table"].copy()
    if len(t) > 1:
        pick = t["f"].idxmax() if sense == "max" else t["f"].idxmin()
        t[tr("the chosen candidate", "المرشَّح المختار")] = [i == pick for i in t.index]
    _table(_flat(t))
    lam_cols = [c for c in r["table"].columns if c.startswith("λ")]
    if lam_cols:
        best = (r["table"]["f"].idxmax() if sense == "max" else r["table"]["f"].idxmin())
        cc = st.columns(min(len(lam_cols) + 1, 4))
        cc[0].metric(tr("Objective at the optimum", "دالة الهدف عند الحل"),
                     f"{r['table']['f'].loc[best]:,.6g}")
        for i, c in enumerate(lam_cols[:3]):
            cc[i + 1].metric(f"{c}", f"{r['table'][c].loc[best]:,.6g}")
        _nl_shadow_check(fn, cons, r, best, lam_cols, sense)
    for n_ in r["note"]:
        st.info(n_)
    txt_i = " ".join(r["note"])
    _insight(txt_i)
    meth, refs = _methodology("lagrange", module=opr, candidates=len(r["table"]),
                              multipliers=[r["table"][c].iloc[0] for c in lam_cols], tag="lag")
    _exports({tr("Candidates", "المرشَّحون"): r["table"]}, "aetheris_lagrange", "or_lg", meth, refs,
             txt_i, tr("Lagrange multipliers", "مضاعفات لاغرانج"))
    _code(opr.code("lagrange"), "or_lg_code")


def _nl_lagrangian_latex(r) -> str:
    import sympy as _sp
    try:
        return "L = " + _sp.latex(_sp.sympify(r["lagrangian"]))
    except (TypeError, ValueError, _sp.SympifyError):
        return "L = " + str(r["lagrangian"])


def _nl_shadow_check(fn, cons, r, best, lam_cols, sense):
    """Confirm each multiplier numerically by relaxing its own constraint a little."""
    lines = [c for c in str(cons).splitlines() if c.strip()]
    rows = []
    for i, line in enumerate(lines[:len(lam_cols)]):
        if "=" not in line:
            continue
        lhs, rhs = line.split("=", 1)
        try:
            base = float(eval(rhs, {"__builtins__": {}}, {}))
        except (ValueError, SyntaxError, NameError, TypeError, ZeroDivisionError):
            continue
        h = max(abs(base) * 1e-4, 1e-4)
        try:
            up = nlm.lagrange(fn, [f"{lhs}= {base + h}" if j == i else lines[j]
                                   for j in range(len(lines))])
        except ValueError:
            continue
        if not len(up["table"]):
            continue
        pick = up["table"]["f"].idxmax() if sense == "max" else up["table"]["f"].idxmin()
        slope = (float(up["table"]["f"].loc[pick]) - float(r["table"]["f"].loc[best])) / h
        rows.append({"constraint": line.strip(), "multiplier": float(r["table"][lam_cols[i]].loc[best]),
                     "numerical ∂f*/∂b": slope,
                     "difference": abs(slope - float(r["table"][lam_cols[i]].loc[best]))})
    if rows:
        st.markdown("##### " + tr("The multiplier is a shadow price — checked, not asserted",
                                  "المضاعف سعرٌ ظلي — مفحوصاً لا مُدّعى"))
        _table(_flat(pd.DataFrame(rows)))
        st.caption(tr(
            "The right-hand side of each constraint was raised by a small amount and the problem solved "
            "again; the change in the optimum divided by that amount is what the multiplier claims to "
            "be. The two columns agreeing is the check.",
            "رُفع الطرف الأيمن لكل قيد بمقدارٍ صغير وأُعيد حلّ المسألة؛ وتغيّرُ الحل الأمثل مقسوماً "
            "على ذلك المقدار هو ما يدّعيه المضاعف. واتفاق العمودين هو التحقق."))


def _nl_kkt(guided):
    if guided:
        st.info(tr(
            "With inequalities the conditions become Karush-Kuhn-Tucker's, and the page is built around "
            "checking them rather than around the solve. Four conditions are reported separately: "
            "stationarity, feasibility, the sign of the multipliers, and complementary slackness — the "
            "condition that a constraint either binds or carries a zero multiplier and never both.",
            "مع المتباينات تصير الشروط شروطَ كاروش-كون-تاكر، والصفحة مبنية على فحصها لا على الحل. "
            "وتُعرض أربعة شروط منفصلة: السكونية، والجدوى، وإشارة المضاعفات، والتراخي التكاملي — وهو "
            "الشرط القائل إن القيد إما مُلزِم أو يحمل مضاعفاً صفرياً ولا يكون الأمران معاً."))
    fn = _nl_fn("or_kk", "(x1 - 4)**2 + (x2 - 3)**2", "x1, x2")
    if fn is None:
        return
    c1, c2 = st.columns(2)
    ineq = c1.text_area(tr("Inequalities, one per line (g(x) ≤ 0, or write lhs <= rhs)",
                           "المتباينات، واحدة في كل سطر (g(x) ≤ 0 أو اكتب طرفاً <= طرفاً)"),
                        value="x1 + x2 <= 5\n2*x1 + x2 <= 8", height=110, key="or_kk_i")
    eq = c2.text_area(tr("Equalities, one per line (optional)", "قيود المساواة (اختيارية)"),
                      value="", height=110, key="or_kk_e")
    c1, c2 = st.columns(2)
    nonneg = c1.checkbox(tr("Variables must be non-negative", "المتغيرات غير سالبة"), value=True,
                         key="or_kk_nn")
    s0 = c2.text_input(tr("Starting point", "نقطة البداية"),
                       value=", ".join("1" for _ in range(fn.n)), key="or_kk_s")
    try:
        x0 = [float(v) for v in str(s0).replace(",", " ").split()]
        r = nlm.kkt(fn, [l for l in str(ineq).splitlines() if l.strip()],
                    [l for l in str(eq).splitlines() if l.strip()],
                    start=x0 if len(x0) == fn.n else None,
                    bounds=[(0, None)] * fn.n if nonneg else None)
    except (ValueError, TypeError) as ex_:
        st.error(str(ex_))
        return
    cc = st.columns(3)
    cc[0].metric(tr("f at the optimum", "قيمة f عند الحل"), f"{r['f']:,.8g}")
    cc[1].metric(tr("Point", "النقطة"), ", ".join(f"{v:,.4g}" for v in r["x"]))
    cc[2].metric(tr("All four conditions", "الشروط الأربعة"),
                 tr("hold", "متحققة") if bool(r["checks"]["satisfied"].all())
                 else tr("do NOT hold", "غير متحققة"))
    st.markdown("##### " + tr("The four conditions, each with its residual",
                              "الشروط الأربعة وبواقيها"))
    _table(_flat(r["checks"]))
    st.markdown("##### " + tr("Each constraint, and whether it binds", "كل قيد وهل هو مُلزِم"))
    _table(_flat(r["table"]))
    if len(r["table"]):
        _nl_kkt_chart(r)
    cvx = nlm.convexity(fn, points=np.atleast_2d(r["x"]) if fn.n > 2 else None)
    st.caption(cvx["verdict"])
    for n_ in r["note"]:
        st.info(n_)
    txt_i = " ".join(r["note"])
    _insight(txt_i)
    meth, refs = _methodology("kkt", module=opr, satisfied=bool(r["checks"]["satisfied"].all()),
                              binding=r["table"].loc[r["table"]["status"] == "binding",
                                                     "constraint"].tolist(),
                              slack=r["table"].loc[r["table"]["status"] == "slack",
                                                   "constraint"].tolist(),
                              x=r["x"], f=r["f"], convex=cvx["strictly convex"], tag="kkt")
    _exports({tr("Conditions", "الشروط"): r["checks"], tr("Constraints", "القيود"): r["table"]},
             "aetheris_kkt", "or_kk", meth, refs, txt_i, tr("KKT conditions", "شروط KKT"))
    _code(opr.code("kkt"), "or_kk_code")


def _nl_kkt_chart(r):
    t = r["table"]
    fig = go.Figure(go.Bar(x=t["constraint"].astype(str), y=t["multiplier"].fillna(0),
                           marker_color=[PAL[0] if s == "binding" else "#bbb"
                                         for s in t["status"]],
                           text=[s for s in t["status"]], textposition="outside"))
    ch.style_academic(fig, tr("The multipliers: a slack constraint must carry exactly zero",
                              "المضاعفات: القيد المتراخي يحمل صفراً بالضبط"),
                      x_title="", y_title=tr("multiplier", "المضاعف"), rtl=is_ar())
    _chart(fig, "or_kk_mult", "kkt_multipliers")
    st.caption(tr(
        "That pattern is complementary slackness drawn: every grey bar sits at zero, because a "
        "constraint with room to spare is worth nothing at the margin. A grey bar away from zero would "
        "mean the solve had not converged.",
        "هذا النمط هو التراخي التكاملي مرسوماً: فكل عمودٍ رمادي عند الصفر، لأن القيد الذي فيه فسحةٌ لا "
        "يساوي شيئاً عند الحد. والعمود الرمادي بعيداً عن الصفر يعني أن الحل لم يتقارب."))


def _nl_quad(guided):
    if guided:
        st.info(tr(
            "The quadratic programme is the one nonlinear family with a complete and usable theory, so "
            "the first thing reported is the definiteness of Q: positive semi-definite makes the "
            "problem convex, the KKT conditions sufficient and the optimum global. Mean-variance "
            "portfolios, constrained least squares and MOTAD are all this problem in different "
            "clothes.",
            "البرمجة التربيعية هي العائلة غير الخطية الوحيدة ذات النظرية الكاملة القابلة للاستخدام، "
            "فأول ما يُعرض هو تحديد إشارة Q: فموجبة نصف التحديد تجعل المسألة محدَّبة وشروط KKT كافية "
            "والحل الأمثل شاملاً. ومحافظ المتوسط-التباين والمربعات الصغرى المقيَّدة وMOTAD كلها هذه "
            "المسألة في ثيابٍ مختلفة."))
    n = int(st.slider(tr("Number of variables", "عدد المتغيرات"), 2, 6, 2, key="or_qp_n"))
    nm = [f"x{i + 1}" for i in range(n)]
    st.markdown("##### " + tr("The objective ½xᵀQx + cᵀx", "دالة الهدف ½xᵀQx + cᵀx"))
    base_q = np.eye(n) * 2.0
    if n == 2:
        base_q = np.array([[2.0, 0.5], [0.5, 1.0]])
    Qd = _grid(pd.DataFrame(base_q, index=nm, columns=nm).reset_index(names="Q"), "or_qp_q",
               height=40 + 36 * n)
    cd = _grid(pd.DataFrame({"variable": nm, "c": [-3.0] + [-1.0] * (n - 1),
                             "lower": [0.0] * n, "upper": [np.inf] * n}), "or_qp_c",
               height=40 + 36 * n)
    st.markdown("##### " + tr("Constraints", "القيود"))
    cons = _grid(pd.DataFrame({**{v: [1.0] * 1 for v in nm}, "relation": ["="], "rhs": [1.0]}),
                 "or_qp_a", height=120)
    sense = st.radio(tr("Objective", "دالة الهدف"), ["min", "max"], horizontal=True, key="or_qp_s",
                     format_func=lambda s: tr("minimise", "تصغير") if s == "min"
                     else tr("maximise", "تعظيم"))
    try:
        Q = Qd[nm].to_numpy(float)
        c = cd["c"].to_numpy(float)
        lo = cd["lower"].to_numpy(float)
        up = cd["upper"].to_numpy(float)
        rows = cons.dropna(subset=["rhs"])
        A_ub, b_ub, A_eq, b_eq = [], [], [], []
        for _, row in rows.iterrows():
            coef = [float(row[v]) for v in nm]
            rel = str(row["relation"]).strip()
            if rel == "<=":
                A_ub.append(coef); b_ub.append(float(row["rhs"]))
            elif rel == ">=":
                A_ub.append([-v for v in coef]); b_ub.append(-float(row["rhs"]))
            else:
                A_eq.append(coef); b_eq.append(float(row["rhs"]))
        r = nlm.quadratic(Q, c, A=A_ub or None, b=b_ub or None, Aeq=A_eq or None, beq=b_eq or None,
                          lower=lo, upper=up, names=nm, sense=sense)
    except (ValueError, KeyError, np.linalg.LinAlgError) as ex_:
        st.error(str(ex_))
        return
    cc = st.columns(3)
    cc[0].metric(tr("Optimal value", "القيمة المثلى"), f"{r['value']:,.8g}")
    cc[1].metric(tr("Curvature", "الانحناء"), r["curvature"].split(" (")[0])
    cc[2].metric(tr("Smallest eigenvalue of Q", "أصغر قيمة ذاتية لـQ"),
                 f"{float(r['eigenvalues'].min()):,.6g}")
    _table(_flat(r["table"]))
    _table(_flat(r["eigenvalues"].to_frame(tr("eigenvalue of Q", "قيمة ذاتية لـQ"))))
    if n == 2:
        _nl_quad_chart(Q, c, r, nm, sense, A_ub, b_ub, A_eq, b_eq, lo, up)
    for n_ in r["note"]:
        st.info(n_)
    txt_i = " ".join(r["note"])
    _insight(txt_i)
    meth, refs = _methodology("quadratic", module=opr, curvature=r["curvature"], value=r["value"],
                              global_opt=r["curvature"].startswith("convex"), tag="qp")
    _exports({tr("Solution", "الحل"): r["table"],
              tr("Eigenvalues", "القيم الذاتية"): r["eigenvalues"].to_frame("eigenvalue")},
             "aetheris_quadratic", "or_qp", meth, refs, txt_i,
             tr("Quadratic programming", "البرمجة التربيعية"))
    _code(opr.code("quadratic"), "or_qp_code")


def _nl_quad_chart(Q, c, r, nm, sense, A_ub, b_ub, A_eq, b_eq, lo, up):
    x = r["x"]
    pad = max(1.0, float(np.abs(x).max()) * 1.6)
    g = np.linspace(min(0.0, float(lo.min())) - 0.2, pad, 160)
    s = 1.0 if sense == "min" else -1.0
    Z = np.array([[0.5 * (np.array([a, b]) @ (s * Q) @ np.array([a, b]))
                   + (s * c) @ np.array([a, b]) for a in g] for b in g])
    fig = go.Figure(go.Contour(x=g, y=g, z=Z, ncontours=26, colorscale="Blues", showscale=False,
                               opacity=0.85))
    for coef, rhs, dash in [(a, b, "solid") for a, b in zip(A_ub, b_ub)] \
            + [(a, b, "dash") for a, b in zip(A_eq, b_eq)]:
        a1, a2 = float(coef[0]), float(coef[1])
        if abs(a2) > 1e-12:
            fig.add_trace(go.Scatter(x=g, y=(rhs - a1 * g) / a2, mode="lines",
                                     line=dict(color="#c0392b", width=2, dash=dash),
                                     name=f"{a1:g}{nm[0]} + {a2:g}{nm[1]} = {rhs:g}"))
        elif abs(a1) > 1e-12:
            fig.add_vline(x=rhs / a1, line_color="#c0392b", line_dash=dash)
    fig.add_trace(go.Scatter(x=[x[0]], y=[x[1]], mode="markers",
                             name=tr("optimum", "الحل الأمثل"),
                             marker=dict(color="#111", size=15, symbol="star")))
    ch.style_academic(fig, tr("The quadratic surface, the constraints and the optimum",
                              "السطح التربيعي والقيود والحل الأمثل"),
                      x_title=nm[0], y_title=nm[1], rtl=is_ar())
    _chart(fig, "or_qp_fig", "quadratic")
    st.caption(tr(
        "Closed elliptical contours mean Q is positive definite and the problem convex; contours that "
        "open out into a saddle mean it is indefinite, and then the star is a local optimum and nothing "
        "more.",
        "خطوط التساوي الإهليلية المغلقة تعني أن Q موجبة التحديد والمسألة محدَّبة؛ وانفتاحها إلى سرج "
        "يعني أنها غير محدَّدة الإشارة، وتكون النجمة حينها حلاًّ أمثل محلياً لا أكثر."))


def _nl_fam(guided):
    which = st.radio(tr("Family", "العائلة"), ["separable", "fractional", "geometric"],
                     horizontal=True, key="or_fm_w",
                     format_func=lambda w: {"separable": tr("Separable", "قابلة للفصل"),
                                            "fractional": tr("Fractional (a ratio)",
                                                              "كسرية (نسبة)"),
                                            "geometric": tr("Geometric (posynomial)",
                                                             "هندسية (كثيرة حدود موجبة)")}[w])
    if which == "separable":
        if guided:
            st.info(tr(
                "When the objective is a sum of functions of single variables, each curve can be "
                "replaced by line segments and the whole problem becomes a linear programme. The page "
                "solves it both ways, so the cost of the approximation is a number rather than an "
                "assumption.",
                "عندما تكون دالة الهدف مجموع دوالٍ لمتغيرات مفردة، يمكن استبدال كل منحنى بقطعٍ "
                "مستقيمة فتصير المسألة كلها برمجةً خطية. والصفحة تحلّها بالطريقتين، فتكون تكلفة "
                "التقريب رقماً لا افتراضاً."))
        d = _grid(pd.DataFrame({"activity": ["wheat", "cotton", "maize"],
                                "return curve f(x)": ["10*sqrt(x)", "14*sqrt(x)",
                                                      "8*x - 0.05*x**2"]}),
                  "or_sep_g", height=170)
        c1, c2 = st.columns(2)
        limit = float(c1.number_input(tr("Resource available", "المورد المتاح"), 1.0, value=100.0,
                                      key="or_sep_l"))
        seg = int(c2.slider(tr("Segments per curve", "القطع لكل منحنى"), 10, 1000, 200, step=10,
                            key="or_sep_s"))
        try:
            d = d.dropna(subset=["return curve f(x)"])
            r = nlm.separable(d["return curve f(x)"].tolist(), limit,
                              names=d["activity"].astype(str).tolist(), grid=seg)
        except (ValueError, KeyError, TypeError) as ex_:
            st.error(str(ex_))
            return
        cc = st.columns(3)
        cc[0].metric(tr("Exact optimum", "الحل الدقيق"), f"{r['exact value']:,.6f}")
        cc[1].metric(tr("Piecewise-linear", "الخطي المتقطع"), f"{r['piecewise value']:,.6f}")
        cc[2].metric(tr("Gap", "الفرق"), f"{r['gap']:.3e}")
        _table(_flat(r["table"]))
        _nl_sep_chart(d, r, limit)
        meth_kind, kw = "separable", dict(segments=seg, gap=r["gap"], exact=r["exact value"])
        sheets = {tr("Allocation", "التوزيع"): r["table"]}
    elif which == "fractional":
        if guided:
            st.info(tr(
                "A ratio objective — output per unit of water, cost per tonne, return per unit of risk "
                "— is not linear, but the Charnes-Cooper substitution turns it into an ordinary linear "
                "programme. The same transformation underlies data envelopment analysis.",
                "دالة الهدف النسبية — المخرج لكل وحدة ماء، والتكلفة للطن، والعائد لكل وحدة مخاطرة — "
                "ليست خطية، لكن تعويض تشارنز-كوبر يحوّلها إلى برمجة خطية عادية. والتحويل نفسه يقوم "
                "تحت تحليل مغلف البيانات."))
        d = _grid(pd.DataFrame({"variable": ["x1", "x2"], "numerator": [3.0, 2.0],
                                "denominator": [1.0, 1.0]}), "or_fr_v", height=130)
        c1, c2 = st.columns(2)
        nk = float(c1.number_input(tr("Constant in the numerator", "ثابت البسط"), value=0.0,
                                   key="or_fr_nk"))
        dk = float(c2.number_input(tr("Constant in the denominator", "ثابت المقام"), value=3.0,
                                   key="or_fr_dk"))
        cons = _grid(pd.DataFrame({"x1": [1.0, 1.0], "x2": [1.0, 0.0], "relation": ["<=", "<="],
                                   "rhs": [4.0, 2.0]}), "or_fr_c", height=130)
        try:
            d = d.dropna(subset=["numerator"])
            rows = cons.dropna(subset=["rhs"])
            r = nlm.fractional(d["numerator"].to_numpy(float), d["denominator"].to_numpy(float),
                               rows[["x1", "x2"]].to_numpy(float), rows["rhs"].to_numpy(float),
                               rel=rows["relation"].astype(str).tolist(),
                               names=d["variable"].astype(str).tolist(), num_k=nk, den_k=dk)
        except (ValueError, KeyError) as ex_:
            st.error(str(ex_))
            return
        cc = st.columns(4)
        cc[0].metric(tr("Best ratio", "أفضل نسبة"), f"{r['ratio']:,.6f}")
        cc[1].metric(tr("Numerator", "البسط"), f"{r['numerator']:,.4f}")
        cc[2].metric(tr("Denominator", "المقام"), f"{r['denominator']:,.4f}")
        cc[3].metric("t = 1/(dᵀx + β)", f"{r['t']:,.6f}")
        _table(_flat(r["table"]))
        st.success(tr(
            f"The ratio from the recovered solution and the transformed programme's objective agree"
            f"{'' if r['agrees'] else ' — they do NOT'}: {r['ratio']:,.8g} against "
            f"{r['objective of the transformed LP']:,.8g}.",
            f"النسبة من الحل المستعاد ودالة هدف البرنامج المحوَّل "
            f"{'متفقتان' if r['agrees'] else 'غير متفقتين'}: {r['ratio']:,.8g} مقابل "
            f"{r['objective of the transformed LP']:,.8g}."))
        meth_kind, kw = "fractional", dict(ratio=r["ratio"], numerator=r["numerator"],
                                           denominator=r["denominator"], agrees=r["agrees"])
        sheets = {tr("Solution", "الحل"): r["table"]}
    else:
        if guided:
            st.info(tr(
                "A posynomial — a sum of products of powers, with every coefficient positive — becomes "
                "convex under x = e^z, so the optimum found is global. Design problems of the 'least "
                "material for a given volume' kind are the classic application, and the shares each "
                "term takes at the optimum are the method's real output.",
                "كثيرة الحدود الموجبة — مجموع حواصل ضرب القوى بمعاملات موجبة كلها — تصير محدَّبة "
                "بوضع x = e^z، فيكون الحل الموجود شاملاً. ومسائل التصميم من نوع «أقل مادة لحجمٍ "
                "معلوم» هي التطبيق الكلاسيكي، والأنصبة التي يأخذها كل حدٍّ عند الحل هي المخرج "
                "الحقيقي للطريقة."))
        nv = int(st.slider(tr("Variables", "المتغيرات"), 1, 5, 3, key="or_ge_n"))
        cols = [f"exponent of x{i + 1}" for i in range(nv)]
        default = pd.DataFrame({"coefficient": [40.0, 20.0, 20.0, 10.0],
                                **{cols[i]: [[-1, 1, 1, 0][min(i, 3)] if nv > i else 0] * 4
                                   for i in range(nv)}})
        if nv == 3:
            default = pd.DataFrame({"coefficient": [40.0, 20.0, 20.0, 10.0],
                                    cols[0]: [-1.0, 1.0, 1.0, 0.0],
                                    cols[1]: [-1.0, 1.0, 0.0, 1.0],
                                    cols[2]: [-1.0, 0.0, 1.0, 1.0]})
        d = _grid(default, "or_ge_t", height=40 + 36 * 5)
        try:
            d = d.dropna(subset=["coefficient"])
            terms = [(float(row["coefficient"]), [float(row[c]) for c in cols])
                     for _, row in d.iterrows()]
            r = nlm.geometric(terms, names=[f"x{i + 1}" for i in range(nv)])
        except (ValueError, KeyError) as ex_:
            st.error(str(ex_))
            return
        cc = st.columns(3)
        cc[0].metric(tr("Optimal value", "القيمة المثلى"), f"{r['value']:,.6f}")
        cc[1].metric(tr("Degree of difficulty", "درجة الصعوبة"), r["degree of difficulty"])
        cc[2].metric(tr("Variables at the optimum", "المتغيرات عند الحل"),
                     ", ".join(f"{v:,.4g}" for v in r["x"]))
        _table(_flat(r["table"]))
        fig = go.Figure(go.Bar(x=r["table"]["term"], y=r["table"]["share of the total"],
                               marker_color=PAL[0],
                               text=[f"{100 * v:.1f}%" for v in r["table"]["share of the total"]],
                               textposition="outside"))
        ch.style_academic(fig, tr("The share each term takes at the optimum — the dual variables",
                                  "نصيب كل حدٍّ عند الحل الأمثل — متغيرات الثنوي"),
                          x_title="", y_title=tr("share", "النصيب"), rtl=is_ar())
        _chart(fig, "or_ge_fig", "geometric_shares")
        st.caption(tr(
            "These shares are the dual variables of the geometric programme, and the classical "
            "solution method solves for them rather than for the variables. At a degree of difficulty "
            "of zero they follow from the exponents alone, with no iteration at all.",
            "هذه الأنصبة هي متغيرات الثنوي للبرمجة الهندسية، وطريقة الحل الكلاسيكية تحلّ لها لا "
            "للمتغيرات. وعند درجة صعوبةٍ صفرية تتبع من الأُسُس وحدها بلا تكرارٍ أصلاً."))
        meth_kind, kw = "geometric", dict(value=r["value"], dod=r["degree of difficulty"],
                                          shares=list(r["shares"]))
        sheets = {tr("Terms", "الحدود"): r["table"]}
    for n_ in r["note"]:
        st.info(n_)
    txt_i = " ".join(r["note"])
    _insight(txt_i)
    meth, refs = _methodology(meth_kind, module=opr, tag=which, **kw)
    _exports(sheets, f"aetheris_{which}", f"or_fm_{which}", meth, refs, txt_i,
             {"separable": tr("Separable programming", "البرمجة القابلة للفصل"),
              "fractional": tr("Fractional programming", "البرمجة الكسرية"),
              "geometric": tr("Geometric programming", "البرمجة الهندسية")}[which])
    _code(opr.code(which), f"or_fm_code_{which}")


def _nl_sep_chart(d, r, limit):
    fig = go.Figure()
    xs = np.linspace(0, limit, 200)
    import sympy as _sp
    for i, (_, row) in enumerate(d.iterrows()):
        try:
            f = _sp.lambdify(_sp.Symbol("x"),
                             _sp.sympify(str(row["return curve f(x)"]).replace("^", "**")), "numpy")
            fig.add_trace(go.Scatter(x=xs, y=[float(f(v)) for v in xs], mode="lines",
                                     name=str(row["activity"]),
                                     line=dict(color=PAL[i % len(PAL)], width=3)))
        except (TypeError, ValueError, _sp.SympifyError):
            continue
    for i, (_, row) in enumerate(r["table"].iterrows()):
        fig.add_vline(x=float(row["exact solution"]), line_dash="dot",
                      line_color=PAL[i % len(PAL)])
    ch.style_academic(fig, tr("The response curves and where the resource was put",
                              "منحنيات الاستجابة وموضع المورد"),
                      x_title=tr("resource to the activity", "المورد للنشاط"),
                      y_title=tr("return", "العائد"), rtl=is_ar())
    _chart(fig, "or_sep_fig", "separable")
    st.caption(tr(
        "At the optimum the slopes of the curves are equal at the chosen points wherever the resource "
        "is shared — the marginal return per unit must be the same everywhere, or moving a unit would "
        "pay. That equality is the economic content of the solution and the quickest way to check it.",
        "عند الحل الأمثل تتساوى ميول المنحنيات عند النقاط المختارة حيث يُتقاسم المورد — فالعائد "
        "الحدّي للوحدة يجب أن يكون واحداً في كل مكان، وإلا لكان نقل وحدةٍ مُربحاً. وهذا التساوي هو "
        "المحتوى الاقتصادي للحل وأسرع طريقة لفحصه."))


# ==========================================================
# 10. goal programming & multi-objective  (v2.0.2)
# ==========================================================
def _gp_page(guided):
    sub = st.radio(tr("Approach", "المنهج"), ["goals", "multi"], horizontal=True, key="or_gp_sub",
                   format_func=lambda s: tr("🎯 Goal programming", "🎯 برمجة الأهداف") if s == "goals"
                   else tr("📈 Pareto frontier", "📈 حدود باريتو"))
    (_gp_goals if sub == "goals" else _gp_multi)(guided)


def _gp_demo():
    return smp.crop_goals_demo()


def _gp_goals(guided):
    if guided:
        st.info(tr(
            "Several targets that cannot all be met. A deviation variable turns each target into a "
            "constraint plus a penalty, so the model never reports infeasibility for a missed target — "
            "it reports the miss, and the size of the miss is the finding. The three forms below trade "
            "the goals off differently, and they generally give different plans from the same data.",
            "عدة مستهدفات لا يمكن تحقيقها كلها. ومتغيّر الانحراف يحوّل كل مستهدف إلى قيدٍ وعقوبة، "
            "فلا يعرض الأنموذج عدم جدوى لمستهدفٍ فائت — بل يعرض الفوات، ومقدار الفوات هو النتيجة. "
            "والصور الثلاث أدناه تقايض بين الأهداف بطرقٍ مختلفة، وتعطي عادةً خططاً مختلفة من "
            "البيانات نفسها."))
    if st.button(tr("↩️ Load the farm example", "↩️ تحميل مثال المزرعة"), key="or_gp_load"):
        g0, c0 = _gp_demo()
        st.session_state["or_gp_gdata"] = g0
        st.session_state["or_gp_cdata"] = c0
    g0, c0 = _gp_demo()
    st.markdown("##### " + tr("The goals", "الأهداف"))
    gd = _grid(st.session_state.get("or_gp_gdata", g0).copy(), "or_gp_g", height=230)
    st.markdown("##### " + tr("Hard constraints that cannot be violated",
                              "القيود الصارمة التي لا تُخترق"))
    cd = _grid(st.session_state.get("or_gp_cdata", c0).copy(), "or_gp_c", height=140)
    c1, c2 = st.columns(2)
    norm = c1.checkbox(tr("Normalise the deviations by their targets",
                          "نسِّب الانحرافات إلى مستهدفاتها"), value=True, key="or_gp_norm")
    show_all = c2.checkbox(tr("Compare all four forms", "قارن الصور الأربع"), value=True,
                           key="or_gp_all")
    try:
        var_cols = [c for c in gd.columns if c not in ("goal", "relation", "target", "penalty under",
                                                       "penalty over", "priority")]
        gd = gd.dropna(subset=["target"])
        g = gpm.goals(gd[var_cols].to_numpy(float), gd["target"].to_numpy(float),
                      relations=gd["relation"].astype(str).str.strip().tolist(),
                      weights_under=gd["penalty under"].to_numpy(float),
                      weights_over=gd["penalty over"].to_numpy(float),
                      priorities=gd["priority"].to_numpy(int),
                      labels=gd["goal"].astype(str).tolist(), names=var_cols,
                      A=cd[var_cols].to_numpy(float) if len(cd.dropna(subset=["rhs"])) else None,
                      rel=cd.dropna(subset=["rhs"])["relation"].astype(str).str.strip().tolist()
                      or None,
                      b=cd.dropna(subset=["rhs"])["rhs"].to_numpy(float) if len(
                          cd.dropna(subset=["rhs"])) else None,
                      rows=cd.dropna(subset=["rhs"])["constraint"].astype(str).tolist() or None)
    except (ValueError, KeyError) as ex_:
        st.error(str(ex_))
        return
    with st.expander(tr("How the goals were read", "كيف قُرئت الأهداف"), expanded=False):
        _table(_flat(g.table()))
        st.caption(tr(
            "Note the penalties: an 'at least' goal has its overshoot penalty set to zero and an 'at "
            "most' goal its shortfall penalty, because penalising both would quietly turn the target "
            "into an equality and over-constrain the plan. That is the commonest error in a goal "
            "programme.",
            "لاحظ العقوبات: فهدف «على الأقل» تُصفَّر عقوبة تجاوزه، وهدف «على الأكثر» تُصفَّر عقوبة "
            "نقصه، لأن معاقبة الطرفين تحوّل المستهدف خفيةً إلى مساواة وتُفرط في تقييد الخطة. وهذا "
            "أشيع خطأ في برمجة الأهداف."))
    methods = ["weighted", "lexicographic", "chebyshev", "fuzzy"] if show_all else \
        [st.radio(tr("Form", "الصورة"), ["weighted", "lexicographic", "chebyshev", "fuzzy"],
                  horizontal=True, key="or_gp_m",
                  format_func=lambda m: {"weighted": tr("weighted", "موزونة"),
                                         "lexicographic": tr("lexicographic (priorities)",
                                                              "تسلسلية (أولويات)"),
                                         "chebyshev": tr("min-max", "الحد الأدنى-الأعظم"),
                                         "fuzzy": tr("fuzzy", "ضبابية")}[m])]
    tol = None
    if "fuzzy" in methods:
        tol = np.maximum(np.abs(g.targets) * float(st.slider(
            tr("Fuzzy tolerance, as a share of each target", "التسامح الضبابي كنسبة من كل مستهدف"),
            0.05, 1.0, 0.25, 0.05, key="or_gp_tol")), 1.0)
    out, plans = {}, {}
    for m in methods:
        try:
            if m == "weighted":
                r = gpm.weighted(g, normalise=norm)
            elif m == "lexicographic":
                r = gpm.lexicographic(g)
            elif m == "chebyshev":
                r = gpm.chebyshev(g, normalise=norm)
            else:
                r = gpm.fuzzy(g, tolerances=tol)
        except ValueError as ex_:
            st.warning(f"{m}: {ex_}")
            continue
        out[m] = r
        plans[m] = r["x"]
    if not out:
        return
    if len(out) > 1:
        st.markdown("##### " + tr("The plans each form proposes", "الخطط التي تقترحها كل صورة"))
        comp = pd.DataFrame(plans, index=g.names).T.reset_index(names=tr("form", "الصورة"))
        _table(_flat(comp))
        _gp_compare_chart(out, g)
        same = all(np.allclose(list(plans.values())[0], v, atol=1e-6) for v in plans.values())
        st.caption(tr(
            "The forms agree on the plan, which means the goals are not in enough conflict for the "
            "choice of form to matter here."
            if same else
            "The forms disagree, and the disagreement is the result: the weighted form answers for the "
            "total, the lexicographic for the ordering, and min-max and fuzzy for the worst-treated "
            "goal. Which is right is the planner's choice, not the model's.",
            "تتفق الصور على الخطة، ومعنى ذلك أن الأهداف ليست من التعارض بما يجعل اختيار الصورة "
            "مهماً هنا."
            if same else
            "تختلف الصور، والاختلاف هو النتيجة: فالموزونة تُسأل عن المجموع، والتسلسلية عن الترتيب، "
            "والحد الأدنى-الأعظم والضبابية عن الهدف الأسوأ حظاً. وأيُّها صحيح اختيارُ المخطِّط لا "
            "الأنموذج."))
    pick = st.radio(tr("Show in detail", "اعرض بالتفصيل"), list(out), horizontal=True,
                    key="or_gp_pick",
                    format_func=lambda m: {"weighted": tr("weighted", "موزونة"),
                                           "lexicographic": tr("lexicographic", "تسلسلية"),
                                           "chebyshev": tr("min-max", "الحد الأدنى-الأعظم"),
                                           "fuzzy": tr("fuzzy", "ضبابية")}[m])
    r = out[pick]
    _table(_flat(r["plan"]))
    _table(_flat(r["table"]))
    if pick == "lexicographic":
        st.markdown("##### " + tr("Priority level by priority level", "مستوى أولويةٍ بعد مستوى"))
        _table(_flat(r["stages"]))
    _gp_goal_chart(r, g, pick)
    for n_ in r["note"]:
        st.info(n_)
    txt_i = " ".join(r["note"])
    _insight(txt_i)
    meth, refs = _methodology("goal", module=opr, method=pick, goals=g.m,
                              met=int(r["table"]["met"].sum()),
                              missed=r["table"].loc[~r["table"]["met"], "goal"].tolist(),
                              normalised=norm, worst=r.get("worst deviation"),
                              lam=r.get("lambda"), tag=pick)
    sheets = {tr("Plan", "الخطة"): r["plan"], tr("Goals", "الأهداف"): r["table"]}
    if pick == "lexicographic":
        sheets[tr("Stages", "المراحل")] = r["stages"]
    _exports(sheets, f"aetheris_goal_{pick}", f"or_gp_{pick}", meth, refs, txt_i,
             tr("Goal programming", "برمجة الأهداف"))
    _code(opr.code("goal"), "or_gp_code")


def _gp_goal_chart(r, g, pick):
    t = r["table"]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=t["goal"].astype(str), y=100 * t["achieved"] / np.where(
        np.abs(t["target"]) > 1e-12, t["target"], 1.0), marker_color=[
        PAL[0] if m else "#c0392b" for m in t["met"]],
        name=tr("achieved, % of target", "المحقَّق، % من المستهدف")))
    fig.add_hline(y=100, line_dash="dash", line_color="#333",
                  annotation_text=tr("the target", "المستهدف"))
    ch.style_academic(fig, tr("How far each goal got, against its own target",
                              "إلى أين وصل كل هدف مقابل مستهدفه"),
                      x_title="", y_title=tr("% of target", "% من المستهدف"), rtl=is_ar())
    _chart(fig, f"or_gp_fig_{pick}", "goal_achievement")
    st.caption(tr(
        "Measuring each goal against its own target is what makes them comparable on one axis; the raw "
        "deviations are in different units and cannot be read side by side. A red bar is a goal the "
        "plan could not meet, and its distance from the line is the cost of the others.",
        "قياس كل هدفٍ بمستهدفه هو ما يجعلها قابلة للمقارنة على محورٍ واحد؛ فالانحرافات الخام بوحداتٍ "
        "مختلفة لا تُقرأ متجاورة. والعمود الأحمر هدفٌ لم تستطع الخطة تحقيقه، وبُعده عن الخط هو تكلفة "
        "الأهداف الأخرى."))


def _gp_compare_chart(out, g):
    names = {"weighted": tr("weighted", "موزونة"), "lexicographic": tr("lexicographic", "تسلسلية"),
             "chebyshev": tr("min-max", "الحد الأدنى-الأعظم"), "fuzzy": tr("fuzzy", "ضبابية")}
    fig = go.Figure()
    for i, (m, r) in enumerate(out.items()):
        t = r["table"]
        pct = 100 * t["achieved"] / np.where(np.abs(t["target"]) > 1e-12, t["target"], 1.0)
        fig.add_trace(go.Bar(x=t["goal"].astype(str), y=pct, name=names.get(m, m),
                             marker_color=PAL[i % len(PAL)]))
    fig.add_hline(y=100, line_dash="dash", line_color="#333")
    ch.style_academic(fig, tr("Every form, on every goal — where they differ is the trade-off",
                              "كل صورة على كل هدف — وحيث تختلف تكون المقايضة"),
                      x_title="", y_title=tr("% of target", "% من المستهدف"), rtl=is_ar())
    fig.update_layout(barmode="group")
    _chart(fig, "or_gp_cmp", "goal_forms")


def _gp_multi(guided):
    if guided:
        st.info(tr(
            "Two objectives that conflict, and the set of plans where neither can be improved without "
            "hurting the other. The ε-constraint method traces that frontier by optimising one "
            "objective with the other held at a level and moving the level; the weighted-sum method is "
            "simpler and has a blind spot, which the page demonstrates rather than describes.",
            "هدفان متعارضان، ومجموعة الخطط التي لا يمكن تحسين أحدهما فيها دون الإضرار بالآخر. "
            "وطريقة قيد إبسلون ترسم تلك الحدود بتحسين هدفٍ مع تثبيت الآخر عند مستوى وتحريك المستوى؛ "
            "وطريقة المجموع الموزون أبسط ولها عيبٌ أعمى، تبيّنه الصفحة لا تصفه."))
    kind = st.radio(tr("Variables", "المتغيرات"), ["continuous", "integer"], horizontal=True,
                    key="or_mo_kind",
                    format_func=lambda k: tr("divisible (a crop plan)", "قابلة للتجزئة (خطة محاصيل)")
                    if k == "continuous" else tr("indivisible (choose projects)",
                                                  "غير قابلة للتجزئة (اختيار مشروعات)"))
    if kind == "continuous":
        obj0 = pd.DataFrame({"objective": ["profit", "water use"], "sense": ["max", "min"],
                             "wheat": [420.0, 3.0], "cotton": [530.0, 5.0], "maize": [310.0, 2.0]})
        con0 = pd.DataFrame({"constraint": ["land", "labour"], "wheat": [1.0, 12.0],
                             "cotton": [1.0, 28.0], "maize": [1.0, 10.0], "relation": ["<=", "<="],
                             "rhs": [100.0, 1600.0]})
        upper = None
    else:
        pj = smp.projects_demo()
        names = pj["project"].astype(str).tolist()
        obj0 = pd.DataFrame({"objective": ["value", "cost"], "sense": ["max", "min"],
                             **{n: [float(pj["value"].iloc[i]), float(pj["cost"].iloc[i])]
                                for i, n in enumerate(names)}})
        con0 = pd.DataFrame({"constraint": ["how many at most"],
                             **{n: [1.0] for n in names}, "relation": ["<="],
                             "rhs": [float(len(names))]})
        upper = np.ones(len(names))
    od = _grid(obj0, "or_mo_o", height=140)
    cd = _grid(con0, "or_mo_c", height=150)
    c1, c2 = st.columns(2)
    pts = int(c1.slider(tr("Grid points", "نقاط الشبكة"), 5, 120, 21 if kind == "continuous" else 60,
                        key="or_mo_p"))
    aug = c2.checkbox(tr("Augmented (drop weakly dominated points)",
                         "معزَّزة (إسقاط النقاط المهيمَن عليها ضعيفاً)"), value=True,
                      key="or_mo_aug")
    try:
        var_cols = [c for c in od.columns if c not in ("objective", "sense")]
        od = od.dropna(subset=["sense"])
        cd = cd.dropna(subset=["rhs"])
        objm = od[var_cols].to_numpy(float)
        senses = od["sense"].astype(str).str.strip().tolist()
        labels = od["objective"].astype(str).tolist()
        A = cd[var_cols].to_numpy(float)
        b = cd["rhs"].to_numpy(float)
        rel = cd["relation"].astype(str).str.strip().tolist()
        integer = np.ones(len(var_cols)) if kind == "integer" else None
        pay = gpm.payoff_table(objm, senses, A, b, rel, names=var_cols, labels=labels,
                               upper=upper, integer=integer)
    except (ValueError, KeyError) as ex_:
        st.error(str(ex_))
        return
    st.markdown("##### " + tr("The payoff table: the ideal point and the cost of single-mindedness",
                              "جدول العوائد: النقطة المثالية وتكلفة الأحادية"))
    _table(_flat(pay["table"]))
    _table(_flat(pay["conflict"]))
    for n_ in pay["note"]:
        st.info(n_)
    try:
        ec = gpm.epsilon_constraint(objm, senses, A, b, rel, names=var_cols, labels=labels,
                                    upper=upper, integer=integer, points=pts, augment=aug)
        ws = gpm.weighted_sum(objm, senses, A, b, rel, names=var_cols, labels=labels,
                              upper=upper, integer=integer,
                              points=max(pts, 41)) if len(labels) == 2 else None
    except ValueError as ex_:
        st.error(str(ex_))
        return
    st.markdown("##### " + tr("The Pareto frontier", "حدود باريتو"))
    cc = st.columns(3)
    cc[0].metric(tr("Efficient plans found", "الخطط الكفؤة الموجودة"), ec["efficient found"])
    cc[1].metric(tr("Grid points solved", "نقاط الشبكة المحلولة"), len(ec["table"]))
    if ws is not None:
        cc[2].metric(tr("Distinct plans from weights", "خطط مختلفة من الأوزان"), len(ws["table"]))
    _table(_flat(ec["frontier"][labels + var_cols]), height=320)
    if len(labels) == 2:
        _gp_front_chart(ec, ws, labels)
        to = gpm.trade_off(ec["frontier"], labels)
        if len(to["table"]):
            st.markdown("##### " + tr("The rate of exchange along the frontier",
                                      "معدل التبادل على الحدود"))
            _table(_flat(to["table"]))
            _gp_tradeoff_chart(to, labels)
            for n_ in to["note"]:
                st.info(n_)
        _gp_mix_chart(ec, labels, var_cols)
    for n_ in ec["note"]:
        st.info(n_)
    if ws is not None:
        for n_ in ws["note"]:
            st.info(n_)
    txt_i = " ".join(ec["note"])
    _insight(txt_i)
    meth, refs = _methodology("multiobjective", module=opr, method="epsilon", k=len(labels),
                              points=pts, efficient=ec["efficient found"],
                              discrete=(kind == "integer"), enough=ec["grid is fine enough"],
                              tag="mo")
    sheets = {tr("Frontier", "الحدود"): ec["frontier"], tr("Payoff", "العوائد"): pay["table"],
              tr("Conflict", "التعارض"): pay["conflict"]}
    if ws is not None:
        sheets[tr("Weighted sum", "المجموع الموزون")] = ws["table"]
    _exports(sheets, "aetheris_pareto", "or_mo", meth, refs, txt_i,
             tr("Multi-objective programming", "البرمجة متعددة الأهداف"))
    _code(opr.code("multiobjective"), "or_mo_code")


def _gp_front_chart(ec, ws, labels):
    f = ec["frontier"]
    fig = go.Figure()
    dom = ec["table"][~ec["table"]["Pareto-efficient"]] if "Pareto-efficient" in ec["table"] \
        else pd.DataFrame()
    if len(dom):
        fig.add_trace(go.Scatter(x=dom[labels[0]], y=dom[labels[1]], mode="markers",
                                 name=tr("dominated", "مهيمَن عليها"),
                                 marker=dict(color="#ccc", size=7, symbol="x")))
    fig.add_trace(go.Scatter(x=f[labels[0]], y=f[labels[1]], mode="lines+markers",
                             name=tr("ε-constraint frontier", "حدود قيد إبسلون"),
                             line=dict(color=PAL[0], width=3), marker=dict(size=8)))
    if ws is not None and len(ws["table"]):
        fig.add_trace(go.Scatter(x=ws["table"][labels[0]], y=ws["table"][labels[1]],
                                 mode="markers", name=tr("found by weighted sum",
                                                          "ما وجده المجموع الموزون"),
                                 marker=dict(color="#c0392b", size=15, symbol="circle-open",
                                             line=dict(width=3))))
    ch.style_academic(fig, tr("The frontier, and what the weighted sum can reach",
                              "الحدود وما يستطيع المجموع الموزون بلوغه"),
                      x_title=labels[0], y_title=labels[1], rtl=is_ar())
    _chart(fig, "or_mo_front", "pareto_frontier")
    if ws is not None and len(ws["table"]) < len(f):
        st.caption(tr(
            f"The weighted sum reaches {len(ws['table'])} of the {len(f)} efficient plans. Every "
            "weighted-sum optimum lies on the convex hull of the attainable set, so a plan sitting in a "
            "dip in the frontier maximises no weighted sum at all and no choice of weights will find "
            "it. That is the whole case for the ε-constraint method.",
            f"يبلغ المجموع الموزون {len(ws['table'])} من {len(f)} خطة كفؤة. فكل حلٍّ أمثل لمجموعٍ "
            "موزون يقع على الغلاف المحدَّب لمجموعة ما يُنال، فالخطة الواقعة في انخفاضٍ في الحدود لا "
            "تعظّم أي مجموعٍ موزون ولن يجدها أي اختيارٍ للأوزان. وهذه كل الحجة لطريقة قيد إبسلون."))


def _gp_tradeoff_chart(to, labels):
    t = to["table"]
    col = f"{labels[1]} per unit of {labels[0]}"
    fig = go.Figure(go.Scatter(x=t[f"from {labels[0]}"], y=t[col].abs(), mode="lines+markers",
                               line=dict(color=PAL[1], width=3, shape="hv")))
    ch.style_academic(fig, tr(f"What each extra unit of {labels[0]} costs in {labels[1]}",
                              f"ما تكلّفه كل وحدةٍ إضافية من {labels[0]} في {labels[1]}"),
                      x_title=labels[0], y_title=tr("rate of exchange", "معدل التبادل"), rtl=is_ar())
    _chart(fig, "or_mo_trade", "trade_off_rate")
    st.caption(tr(
        "A step up in this line is a knee in the frontier: beyond it, every further unit of the first "
        "objective costs more of the second than it did before. The plan at the knee is usually the one "
        "worth proposing, and it is invisible in any single weighted solution.",
        "الارتفاع في هذا الخط رُكبةٌ في الحدود: فبعدها تكلّف كل وحدةٍ إضافية من الهدف الأول من الثاني "
        "أكثر مما كانت. والخطة عند الرُّكبة هي ما يستحق الاقتراح عادةً، وهي غير مرئية في أي حلٍّ "
        "موزون منفرد."))


def _gp_mix_chart(ec, labels, var_cols):
    f = ec["frontier"].sort_values(labels[0])
    fig = go.Figure()
    for i, v in enumerate(var_cols):
        if v in f:
            fig.add_trace(go.Scatter(x=f[labels[0]], y=f[v], mode="lines", stackgroup="one",
                                     name=str(v), line=dict(color=PAL[i % len(PAL)])))
    ch.style_academic(fig, tr("How the plan itself changes along the frontier",
                              "كيف تتغيّر الخطة نفسها على الحدود"),
                      x_title=labels[0], y_title=tr("level of each activity", "مستوى كل نشاط"),
                      rtl=is_ar())
    _chart(fig, "or_mo_mix", "frontier_mix")
    st.caption(tr(
        "This is the frontier translated back into decisions. Reading across it shows which activity "
        "gives way to which, which is what a planner has to act on — the frontier in objective space "
        "says what is possible, and this says what to do.",
        "هذه هي الحدود مترجَمةً إلى قرارات. وقراءتها تُبيّن أي نشاطٍ يُفسح لأيٍّ، وهذا ما يجب على "
        "المخطِّط العمل به — فالحدود في فضاء الأهداف تقول ما هو ممكن، وهذه تقول ما يُفعل."))


# ==========================================================
# 11. multi-criteria decision making  (v2.0.2)
# ==========================================================
def _mc_page(guided):
    sub = st.radio(tr("Step", "الخطوة"), ["rank", "ahp", "weights", "dematel", "compare"],
                   horizontal=True, key="or_mc_sub",
                   format_func=lambda s: {"rank": tr("📊 Rank the alternatives", "📊 ترتيب البدائل"),
                                          "ahp": tr("🧮 AHP judgements", "🧮 أحكام AHP"),
                                          "weights": tr("⚖️ Where the weights come from",
                                                        "⚖️ من أين تأتي الأوزان"),
                                          "dematel": tr("🔀 Cause and effect (DEMATEL)",
                                                        "🔀 السبب والأثر (DEMATEL)"),
                                          "compare": tr("🔍 Compare & stress-test",
                                                        "🔍 المقارنة واختبار الصلابة")}[s])
    {"rank": _mc_rank, "ahp": _mc_ahp, "weights": _mc_weights, "dematel": _mc_dem,
     "compare": _mc_compare}[sub](guided)


def _mc_demo():
    return smp.varieties_demo().rename(columns={"variety": "alternative"})


def _mc_spec(key: str, df: pd.DataFrame):
    """The criteria strip: weight and direction for each column."""
    crit = [c for c in df.columns if c != df.columns[0]]
    default = pd.DataFrame({"criterion": crit,
                            "weight": np.round(np.full(len(crit), 1.0 / len(crit)), 4),
                            "direction": ["benefit" if not any(
                                w in str(c).lower() for w in ("cost", "water", "need", "price",
                                                              "تكلفة", "ماء"))
                                else "cost" for c in crit]})
    sp = _grid(st.session_state.get(f"{key}_spec", default), f"{key}_sp",
               height=40 + 36 * len(crit))
    return sp


def _mc_build(key: str, guided):
    """Read the decision matrix and criteria spec from the screen, or from the loaded dataset."""
    src = "demo"
    df = get_memory() if has_data() else None
    if df is not None and len(ds.analysis_columns(df)) >= 2:
        src = st.radio(tr("Scores come from", "الدرجات من"), ["demo", "data"], horizontal=True,
                       key=f"{key}_src",
                       format_func=lambda s: tr("this table", "هذا الجدول") if s == "demo"
                       else tr("the loaded dataset", "البيانات المحمَّلة"))
    if src == "data":
        idc = st.selectbox(tr("Which column names the alternatives", "العمود الذي يسمّي البدائل"),
                           list(df.columns), key=f"{key}_id")
        cols = st.multiselect(tr("Criteria", "المعايير"), [c for c in ds.analysis_columns(df)
                                                            if c != idc],
                              default=[c for c in ds.analysis_columns(df) if c != idc][:5],
                              key=f"{key}_cols")
        if len(cols) < 2:
            st.info(tr("Pick at least two criteria.", "اختر معيارين على الأقل."))
            return None
        d0 = df[[idc] + list(cols)].dropna().head(20).reset_index(drop=True)
        d0.columns = ["alternative"] + list(cols)
    else:
        if st.button(tr("↩️ Load the wheat-variety example", "↩️ تحميل مثال أصناف القمح"),
                     key=f"{key}_load"):
            st.session_state[f"{key}_data"] = _mc_demo()
        d0 = _grid(st.session_state.get(f"{key}_data", _mc_demo()).copy(), f"{key}_m", height=250)
    sp = _mc_spec(key, d0)
    try:
        crit = sp["criterion"].astype(str).tolist()
        d0 = d0.dropna(subset=[c for c in crit if c in d0.columns])
        X = d0[crit].to_numpy(float)
        d = mcm.decision(X, weights=sp["weight"].to_numpy(float),
                         benefit=(sp["direction"].astype(str).str.strip().str.lower()
                                  == "benefit").to_numpy(),
                         alternatives=d0[d0.columns[0]].astype(str).tolist(), criteria=crit)
    except (ValueError, KeyError) as ex_:
        st.error(str(ex_))
        return None
    for n_ in d.note:
        st.warning(n_)
    return d


def _mc_rank(guided):
    if guided:
        st.info(tr(
            "A handful of alternatives scored on several criteria that pull in different directions. "
            "Each method below turns that matrix into an order, and each does it on a different "
            "principle — distance from an ideal, outranking flows, compensation between criteria. The "
            "method is a modelling choice, so it is named with the result.",
            "حفنة بدائل مقيَّمة على معايير تجرّ في اتجاهات مختلفة. وكل طريقة أدناه تحوّل تلك المصفوفة "
            "إلى ترتيب، وكلٌّ تفعل ذلك على مبدأ مختلف — المسافة عن مثالي، وتدفقات التفوّق، والتعويض "
            "بين المعايير. والطريقة اختيارٌ نمذجي، فتُسمّى مع النتيجة."))
    d = _mc_build("or_mc", guided)
    if d is None:
        return
    method = st.selectbox(tr("Method", "الطريقة"), list(mcm.METHODS), key="or_mc_meth")
    kwargs = {}
    if method == "VIKOR":
        kwargs["v"] = float(st.slider("v " + tr("(1 = group utility, 0 = worst regret)",
                                                "(1 = نفع الجماعة، 0 = أسوأ ندم)"),
                                      0.0, 1.0, 0.5, 0.05, key="or_mc_v"))
    elif method == "PROMETHEE II":
        kwargs["preference"] = st.selectbox(tr("Preference function", "دالة التفضيل"),
                                            ["linear", "usual", "ushape", "vshape", "level",
                                             "gaussian"], key="or_mc_pref")
    elif method == "ELECTRE I":
        c1, c2 = st.columns(2)
        kwargs["c_threshold"] = float(c1.slider(tr("Concordance threshold", "حدّ التوافق"),
                                                0.3, 1.0, 0.7, 0.05, key="or_mc_ct"))
        kwargs["d_threshold"] = float(c2.slider(tr("Discordance threshold", "حدّ عدم التوافق"),
                                                0.0, 0.7, 0.3, 0.05, key="or_mc_dt"))
    elif method == "WASPAS":
        kwargs["lam"] = float(st.slider("λ " + tr("(1 = additive, 0 = multiplicative)",
                                                  "(1 = جمعية، 0 = ضربية)"),
                                        0.0, 1.0, 0.5, 0.05, key="or_mc_lam"))
    try:
        r = mcm.METHODS[method](d, **kwargs)
    except (ValueError, np.linalg.LinAlgError) as ex_:
        st.error(str(ex_))
        return
    cc = st.columns(3)
    cc[0].metric(tr("Ranked first", "الأول في الترتيب"), str(r["best"]))
    cc[1].metric(tr("Alternatives", "البدائل"), d.m)
    cc[2].metric(tr("Criteria", "المعايير"), d.n)
    _table(_flat(r["table"]))
    if "detail" in r:
        with st.expander(tr("The working, step by step", "خطوات الحساب"), expanded=guided):
            _table(_flat(r["detail"]))
            if method == "TOPSIS":
                c1, c2 = st.columns(2)
                with c1:
                    _table(_flat(r["ideal"].to_frame(tr("ideal", "المثالي"))))
                with c2:
                    _table(_flat(r["anti-ideal"].to_frame(tr("anti-ideal", "المضاد"))))
            if method == "ELECTRE I":
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown("**" + tr("Concordance", "التوافق") + "**")
                    _table(_flat(r["concordance"].reset_index(names="")))
                with c2:
                    st.markdown("**" + tr("Discordance", "عدم التوافق") + "**")
                    _table(_flat(r["discordance"].reset_index(names="")))
                st.success(tr("The kernel: ", "النواة: ") + ", ".join(map(str, r["kernel"])))
            if method == "PROMETHEE II":
                _table(_flat(r["partial order"]))
    _mc_score_chart(r, d, method)
    ax = mcm.dominance_axiom(d, [method])
    if len(ax["table"]) and not bool(ax["table"]["holds"].all()):
        st.error(tr("This ranking violates the dominance axiom: ",
                    "هذا الترتيب يخالف بديهية الهيمنة: ") + str(ax["table"]["detail"].iloc[0]))
    for n_ in r["note"]:
        st.info(n_)
    txt_i = " ".join(r["note"])
    _insight(txt_i)
    meth, refs = _methodology("ranking", module=opr, method=method, best=r["best"], tag=method)
    sheets = {tr("Ranking", "الترتيب"): r["table"],
              tr("Decision matrix", "مصفوفة القرار"): d.table(),
              tr("Criteria", "المعايير"): d.spec()}
    if "detail" in r:
        sheets[tr("Working", "الحساب")] = r["detail"]
    _exports(sheets, f"aetheris_{method.replace(' ', '_').lower()}", f"or_mc_{method[:4]}", meth,
             refs, txt_i, tr("Multi-criteria ranking", "الترتيب متعدد المعايير"))
    _code(opr.code("ranking"), "or_mc_code")


def _mc_score_chart(r, d, method):
    t = r["table"]
    fig = go.Figure(go.Bar(y=t["alternative"].astype(str), x=t["score"], orientation="h",
                           marker_color=[PAL[0] if i == 0 else "#9bb8d3" for i in range(len(t))],
                           text=[f"#{int(v)}" for v in t["rank"]], textposition="outside"))
    ch.style_academic(fig, tr(f"{method}: the score behind the order",
                              f"{method}: الدرجة وراء الترتيب"),
                      x_title=tr("score", "الدرجة"), y_title="", rtl=is_ar())
    fig.update_yaxes(autorange="reversed")
    _chart(fig, f"or_mc_sc_{method[:4]}", "mcdm_scores")
    R = mcm.normalise(d, "minmax")
    V = R.to_numpy(float) * d.weights
    fig2 = go.Figure()
    for j, c in enumerate(d.criteria):
        fig2.add_trace(go.Bar(y=d.alternatives, x=V[:, j], orientation="h", name=str(c),
                              marker_color=PAL[j % len(PAL)]))
    ch.style_academic(fig2, tr("Where each alternative's score comes from",
                               "من أين تأتي درجة كل بديل"),
                      x_title=tr("weighted, normalised contribution", "المساهمة المنسَّبة الموزونة"),
                      y_title="", rtl=is_ar())
    fig2.update_layout(barmode="stack")
    fig2.update_yaxes(autorange="reversed")
    _chart(fig2, f"or_mc_contrib_{method[:4]}", "mcdm_contributions")
    st.caption(tr(
        "Reading the stack sideways shows which criterion is carrying each alternative. An alternative "
        "that owes its place to one tall segment is a different proposition from one that is even "
        "across the board, and a ranking alone hides that difference.",
        "قراءة الأعمدة المكدَّسة عرضياً تُبيّن أي معيارٍ يحمل كل بديل. فالبديل الذي يرجع موضعه إلى "
        "جزءٍ واحدٍ طويل عرضٌ مختلف عن البديل المتوازن في كل شيء، والترتيب وحده يخفي هذا الفرق."))


def _mc_ahp(guided):
    if guided:
        st.info(tr(
            "Weights from pairwise comparisons on Saaty's 1-to-9 scale: enter how many times more "
            "important the row criterion is than the column one, and the reciprocal is filled in. Two "
            "numbers come out — the priority vector, which is the answer, and the consistency ratio, "
            "which is the diagnostic that makes AHP more than a questionnaire.",
            "أوزانٌ من مقارنات ثنائية على مقياس ساعاتي من 1 إلى 9: أدخِل كم مرةً يكون معيار الصف أهمَّ "
            "من معيار العمود، ويُملأ المقلوب تلقائياً. ويخرج رقمان — متجه الأولويات وهو الجواب، ونسبة "
            "الاتساق وهي التشخيص الذي يجعل AHP أكثر من استبيان."))
    crit_txt = st.text_input(tr("Criteria, separated by commas", "المعايير مفصولةً بفواصل"),
                             value="yield, water, resistance, cost", key="or_ah_c")
    crit = [c.strip() for c in str(crit_txt).split(",") if c.strip()]
    n = len(crit)
    if n < 2:
        st.info(tr("At least two criteria are needed.", "يلزم معياران على الأقل."))
        return
    mode = st.radio(tr("Judgements", "الأحكام"), ["one", "group", "fuzzy"], horizontal=True,
                    key="or_ah_mode",
                    format_func=lambda m: {"one": tr("one expert", "خبير واحد"),
                                           "group": tr("several experts", "عدة خبراء"),
                                           "fuzzy": tr("fuzzy (a range)",
                                                        "ضبابية (مدى)")}[m])
    base = np.ones((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            base[i, j] = [3, 5, 2, 4, 7, 6, 9, 8][(i + j) % 8] / 2.0
            base[j, i] = 1 / base[i, j]
    if mode == "group":
        k = int(st.slider(tr("How many experts", "عدد الخبراء"), 2, 5, 3, key="or_ah_k"))
        mats, ok = [], True
        tabs = st.tabs([tr(f"Expert {i + 1}", f"الخبير {i + 1}") for i in range(k)])
        for i, tb in enumerate(tabs):
            with tb:
                shift = 1.0 + 0.5 * i
                m0 = np.ones((n, n))
                for a in range(n):
                    for b in range(a + 1, n):
                        m0[a, b] = max(1 / 9, min(9, base[a, b] * (shift if (a + b) % 2 else
                                                                    1 / shift)))
                        m0[b, a] = 1 / m0[a, b]
                md = _grid(pd.DataFrame(np.round(m0, 4), index=crit, columns=crit)
                           .reset_index(names="criterion"), f"or_ah_g{i}", height=40 + 36 * n)
                try:
                    mats.append(_mc_reciprocal(md[crit].to_numpy(float)))
                except (ValueError, KeyError):
                    ok = False
        if not ok or len(mats) < 2:
            return
        try:
            g = mcm.ahp_group(mats, crit)
        except ValueError as ex_:
            st.error(str(ex_))
            return
        r = g["ahp"]
        st.markdown("##### " + tr("The combined matrix (geometric mean)",
                                  "المصفوفة المجموعة (المتوسط الهندسي)"))
        _table(_flat(g["combined matrix"].reset_index(names="criterion")))
        _table(_flat(g["spread"]))
        _mc_ahp_spread_chart(g, crit)
        for n_ in g["note"]:
            st.info(n_)
        extra_kw = dict(experts=len(mats))
        sheets = {tr("Priorities", "الأولويات"): r["table"], tr("Spread", "التفاوت"): g["spread"],
                  tr("Combined", "المجموعة"): g["combined matrix"].reset_index(names="criterion")}
    elif mode == "fuzzy":
        st.caption(tr(
            "Enter each judgement as three numbers l m u separated by spaces — the least, most likely "
            "and greatest ratio the expert would accept. A single number is read as a crisp judgement.",
            "أدخِل كل حكم ثلاثة أرقام l m u مفصولةً بمسافات — أقلّ النسب وأكثرها احتمالاً وأكبرها "
            "مما يقبله الخبير. والرقم الواحد يُقرأ حكماً صريحاً."))
        txt = pd.DataFrame([[("1 1 1" if i == j else
                              f"{max(base[i, j] - 1, 1 / 9):.2f} {base[i, j]:.2f} "
                              f"{min(base[i, j] + 1, 9):.2f}")
                             for j in range(n)] for i in range(n)], index=crit, columns=crit)
        fd = _grid(txt.reset_index(names="criterion"), "or_ah_f", height=40 + 36 * n)
        try:
            mat = [[[float(v) for v in str(fd.loc[i, c]).replace(",", " ").split()]
                    for c in crit] for i in fd.index]
            r = mcm.fuzzy_ahp(mat, crit)
        except (ValueError, KeyError, TypeError, IndexError) as ex_:
            st.error(tr(f"The fuzzy matrix could not be read: {ex_}",
                        f"لم تُقرأ المصفوفة الضبابية: {ex_}"))
            return
        _table(_flat(r["table"]))
        _mc_fuzzy_chart(r, crit)
        for n_ in r["note"]:
            st.info(n_)
        r = {**r, "consistency ratio": r["crisp"]["consistency ratio"],
             "acceptable": r["crisp"]["acceptable"], "weights": r["weights"]}
        extra_kw = dict(fuzzy=True)
        sheets = {tr("Fuzzy weights", "الأوزان الضبابية"): r["table"]}
    else:
        md = _grid(pd.DataFrame(np.round(base, 4), index=crit, columns=crit)
                   .reset_index(names="criterion"), "or_ah_m", height=40 + 36 * n)
        try:
            A = _mc_reciprocal(md[crit].to_numpy(float))
            r = mcm.ahp(A, crit)
        except (ValueError, KeyError, np.linalg.LinAlgError) as ex_:
            st.error(str(ex_))
            return
        _table(_flat(r["table"]))
        extra_kw = {}
        sheets = {tr("Priorities", "الأولويات"): r["table"]}
    cc = st.columns(3)
    cc[0].metric(tr("Heaviest criterion", "أثقل معيار"), crit[int(np.argmax(r["weights"]))])
    cc[1].metric(tr("Consistency ratio", "نسبة الاتساق"), f"{r['consistency ratio']:.4f}")
    cc[2].metric(tr("Acceptable (≤ 0.10)", "مقبولة (≤ 0.10)"),
                 tr("yes", "نعم") if r["acceptable"] else tr("no", "لا"))
    _mc_ahp_chart(r, crit)
    if mode == "one":
        for n_ in r["note"]:
            st.info(n_)
    st.session_state["or_mc_ahp_weights"] = list(np.asarray(r["weights"], float))
    st.caption(tr(
        "These weights are kept for the ranking page, where they can be used in place of the equal "
        "weights.",
        "تُحفظ هذه الأوزان لصفحة الترتيب، حيث يمكن استخدامها بدل الأوزان المتساوية."))
    txt_i = " ".join(r["note"])
    _insight(txt_i)
    meth, refs = _methodology("ahp", module=opr, n=n, cr=r["consistency ratio"],
                              acceptable=r["acceptable"], top=crit[int(np.argmax(r["weights"]))],
                              worst=(r["note"][-2].split("is ")[-1].rstrip(".")
                                     if (not r["acceptable"] and len(r["note"]) > 2) else None),
                              tag=mode, **extra_kw)
    _exports(sheets, "aetheris_ahp", f"or_ah_{mode}", meth, refs, txt_i,
             tr("Analytic hierarchy process", "العملية الهرمية التحليلية"))
    _code(opr.code("ahp"), "or_ah_code")


def _mc_reciprocal(A):
    """Force the matrix to be reciprocal from its upper triangle, as AHP requires."""
    A = np.atleast_2d(np.asarray(A, float)).copy()
    n = A.shape[0]
    if A.shape[0] != A.shape[1]:
        raise ValueError("The comparison matrix must be square.")
    for i in range(n):
        A[i, i] = 1.0
        for j in range(i + 1, n):
            if not np.isfinite(A[i, j]) or A[i, j] <= 0:
                raise ValueError("Every judgement above the diagonal must be a positive number.")
            A[j, i] = 1.0 / A[i, j]
    return A


def _mc_ahp_chart(r, crit):
    w = np.asarray(r["weights"], float)
    order = np.argsort(-w)
    fig = go.Figure(go.Bar(x=[crit[i] for i in order], y=w[order], marker_color=PAL[0],
                           text=[f"{100 * v:.1f}%" for v in w[order]], textposition="outside"))
    if "geometric mean" in r:
        gm = np.asarray(r["geometric mean"], float)
        fig.add_trace(go.Scatter(x=[crit[i] for i in order], y=gm[order], mode="markers",
                                 name=tr("geometric-mean approximation", "تقريب المتوسط الهندسي"),
                                 marker=dict(color="#c0392b", size=12, symbol="diamond-open",
                                             line=dict(width=3))))
    ch.style_academic(fig, tr("The derived priorities", "الأولويات المستخلصة"),
                      x_title="", y_title=tr("weight", "الوزن"), rtl=is_ar())
    _chart(fig, "or_ah_fig", "ahp_priorities")
    if "geometric mean" in r:
        st.caption(tr(
            "The diamonds are the geometric-mean approximation. It coincides with the eigenvector "
            "exactly when the matrix is perfectly consistent, so the gap between the two is itself a "
            "reading of how much the judgements contradict one another.",
            "المعيَّنات هي تقريب المتوسط الهندسي. ويتطابق مع المتجه الذاتي تماماً حين تكون المصفوفة "
            "تامة الاتساق، فالفرق بينهما قراءةٌ في ذاته لمقدار تناقض الأحكام."))


def _mc_ahp_spread_chart(g, crit):
    s = g["spread"]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=s["criterion"].astype(str), y=s["combined weight"], marker_color=PAL[0],
                         name=tr("combined", "المجموع")))
    fig.add_trace(go.Scatter(x=s["criterion"].astype(str), y=s["highest expert"], mode="markers",
                             name=tr("highest expert", "أعلى خبير"),
                             marker=dict(color="#c0392b", size=11, symbol="triangle-up")))
    fig.add_trace(go.Scatter(x=s["criterion"].astype(str), y=s["lowest expert"], mode="markers",
                             name=tr("lowest expert", "أدنى خبير"),
                             marker=dict(color="#2980b9", size=11, symbol="triangle-down")))
    ch.style_academic(fig, tr("The combination, and how far the experts are apart",
                              "الجمع ومدى تباعد الخبراء"),
                      x_title="", y_title=tr("weight", "الوزن"), rtl=is_ar())
    _chart(fig, "or_ah_spread", "ahp_spread")
    st.caption(tr(
        "A combined weight sitting between two distant triangles is an average of disagreement, not a "
        "consensus. Reporting the combination alone would present it as the latter.",
        "الوزن المجموع الواقع بين مثلثين متباعدين متوسطُ خلافٍ لا توافق. وعرض الجمع وحده يقدّمه على "
        "أنه الثاني."))


def _mc_fuzzy_chart(r, crit):
    t = r["table"]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=t["criterion"].astype(str), y=t["weight"], marker_color=PAL[0],
                         name=tr("fuzzy weight", "الوزن الضبابي")))
    fig.add_trace(go.Scatter(x=t["criterion"].astype(str), y=t["crisp AHP weight"], mode="markers",
                             name=tr("crisp AHP", "AHP الصريح"),
                             marker=dict(color="#c0392b", size=12, symbol="diamond-open",
                                         line=dict(width=3))))
    ch.style_academic(fig, tr("Fuzzy weights against crisp ones on the same judgements",
                              "الأوزان الضبابية مقابل الصريحة على الأحكام نفسها"),
                      x_title="", y_title=tr("weight", "الوزن"), rtl=is_ar())
    _chart(fig, "or_ah_fz", "fuzzy_ahp")


def _mc_weights(guided):
    if guided:
        st.info(tr(
            "Weights are the softest numbers in the analysis, and there are two honest ways to get "
            "them: ask the decision maker, or read them off the data. The objective schemes measure "
            "how much information each criterion carries; the subjective ones ask fewer and simpler "
            "questions than a full comparison matrix. None of them is right, and the useful report is "
            "the ranking under each.",
            "الأوزان أضعف أرقام التحليل، ولها طريقان صادقان: سؤال متخذ القرار، أو قراءتها من "
            "البيانات. فالطرق الموضوعية تقيس مقدار المعلومة التي يحملها كل معيار؛ والذاتية تسأل "
            "أسئلةً أقلّ وأبسط من مصفوفة مقارنةٍ كاملة. ولا واحدة منها صحيحة، والتقرير المفيد هو "
            "الترتيب بكلٍّ منها."))
    scheme = st.radio(tr("Scheme", "الطريقة"), ["entropy", "critic", "bwm", "swara"],
                      horizontal=True, key="or_wt_s",
                      format_func=lambda s: {"entropy": tr("Entropy (objective)",
                                                           "الإنتروبي (موضوعية)"),
                                             "critic": tr("CRITIC (objective)",
                                                          "CRITIC (موضوعية)"),
                                             "bwm": tr("Best-Worst (subjective)",
                                                       "الأفضل-الأسوأ (ذاتية)"),
                                             "swara": tr("SWARA (subjective)",
                                                         "SWARA (ذاتية)")}[s])
    if scheme in ("entropy", "critic"):
        d = _mc_build("or_wt", guided)
        if d is None:
            return
        try:
            r = mcm.entropy_weights(d) if scheme == "entropy" else mcm.critic_weights(d)
        except (ValueError, np.linalg.LinAlgError) as ex_:
            st.error(str(ex_))
            return
        _table(_flat(r["table"]))
        if scheme == "critic":
            with st.expander(tr("The correlations behind the conflict column",
                                "الارتباطات وراء عمود التعارض")):
                _table(_flat(r["correlation"].reset_index(names="")))
        crit = d.criteria
    else:
        crit_txt = st.text_input(tr("Criteria, separated by commas", "المعايير مفصولةً بفواصل"),
                                 value="yield, water, resistance, cost", key="or_wt_c")
        crit = [c.strip() for c in str(crit_txt).split(",") if c.strip()]
        if len(crit) < 3:
            st.info(tr("At least three criteria are needed.", "تلزم ثلاثة معايير على الأقل."))
            return
        if scheme == "bwm":
            c1, c2 = st.columns(2)
            best = c1.selectbox(tr("The most important criterion", "أهم معيار"), crit,
                                key="or_wt_b")
            worst = c2.selectbox(tr("The least important", "أقلّها أهمية"), crit,
                                 index=len(crit) - 1, key="or_wt_w")
            st.caption(tr(
                f"How many times more important is {best} than each of the others, and each of the "
                f"others than {worst}, on a 1-to-9 scale?",
                f"كم مرةً يكون {best} أهمَّ من كلٍّ من الباقي، وكلٌّ من الباقي أهمَّ من {worst}، على "
                "مقياس من 1 إلى 9؟"))
            bd = _grid(pd.DataFrame({"criterion": crit,
                                     f"{best} over this": [1.0 if c == best else
                                                           float(min(9, 2 + i)) for i, c in
                                                           enumerate(crit)],
                                     f"this over {worst}": [1.0 if c == worst else
                                                            float(min(9, len(crit) - i))
                                                            for i, c in enumerate(crit)]}),
                       "or_wt_bg", height=40 + 36 * len(crit))
            try:
                r = mcm.bwm_weights(crit, crit.index(best), crit.index(worst),
                                    bd[f"{best} over this"].to_numpy(float),
                                    bd[f"this over {worst}"].to_numpy(float))
            except (ValueError, KeyError) as ex_:
                st.error(str(ex_))
                return
            _table(_flat(r["table"]))
            cc = st.columns(2)
            cc[0].metric("ξ*", f"{r['xi']:.6f}")
            cc[1].metric(tr("Consistency ratio", "نسبة الاتساق"),
                         f"{r['consistency ratio']:.4f}")
        else:
            st.caption(tr(
                "List the criteria in order of importance, most important first, then say how much "
                "less important each is than the one above it (0 means equally important). The first "
                "row's value is ignored.",
                "رتّب المعايير بالأهمية، الأهمّ أولاً، ثم بيّن كم يقلّ كلٌّ عن الذي فوقه (0 يعني "
                "متساويين). وقيمة الصف الأول مُهمَلة."))
            sd = _grid(pd.DataFrame({"criterion": crit,
                                     "less important than the one above (sⱼ)":
                                         [0.0] + [0.25] * (len(crit) - 1)}),
                       "or_wt_sg", height=40 + 36 * len(crit))
            try:
                r = mcm.swara_weights(crit, sd["less important than the one above (sⱼ)"]
                                      .to_numpy(float))
            except (ValueError, KeyError) as ex_:
                st.error(str(ex_))
                return
            _table(_flat(r["table"]))
    w = np.asarray(r["weights"], float)
    fig = go.Figure(go.Bar(x=crit, y=w, marker_color=PAL[0],
                           text=[f"{100 * v:.1f}%" for v in w], textposition="outside"))
    fig.add_hline(y=1.0 / len(crit), line_dash="dash", line_color="#666",
                  annotation_text=tr("equal weights", "الأوزان المتساوية"))
    ch.style_academic(fig, tr("The weights, against the equal-weight baseline",
                              "الأوزان مقابل خط الأساس المتساوي"),
                      x_title="", y_title=tr("weight", "الوزن"), rtl=is_ar())
    _chart(fig, f"or_wt_fig_{scheme}", "weights")
    st.caption(tr(
        "The dashed line is what assuming nothing would give. A scheme that lands close to it is "
        "telling you the criteria are of similar importance; one that departs far from it is making a "
        "strong claim, and that claim should be defensible on its own terms.",
        "الخط المتقطع هو ما يعطيه عدم افتراض شيء. فالطريقة التي تقترب منه تقول إن المعايير متقاربة "
        "الأهمية؛ والتي تبعد عنه كثيراً تقدّم ادعاءً قوياً، وينبغي أن يكون الادعاء قابلاً للدفاع "
        "بذاته."))
    for n_ in r["note"]:
        st.info(n_)
    st.session_state[f"or_mc_w_{scheme}"] = list(w)
    txt_i = " ".join(r["note"])
    _insight(txt_i)
    meth, refs = _methodology("weights", module=opr, scheme=scheme,
                              top=crit[int(np.argmax(w))], n=len(crit), tag=scheme)
    _exports({tr("Weights", "الأوزان"): r["table"]}, f"aetheris_weights_{scheme}",
             f"or_wt_{scheme}", meth, refs, txt_i, tr("Criterion weights", "أوزان المعايير"))
    _code(opr.code("weights"), f"or_wt_code_{scheme}")


def _mc_dem(guided):
    if guided:
        st.info(tr(
            "Pairwise comparison says how important each criterion is. DEMATEL asks a different "
            "question — which of them causes which — and separates the drivers from the driven. That "
            "distinction is what a policy needs: an intervention on a driver propagates, while one on "
            "a driven criterion mostly registers what is happening elsewhere.",
            "المقارنة الثنائية تقول كم يكون كل معيار مهماً. وDEMATEL تسأل سؤالاً آخر — أيُّها يسبّب "
            "أيَّها — وتفصل المحرِّك عن المُحرَّك. وهذا التمييز هو ما تحتاجه السياسة: فالتدخل في "
            "محرِّكٍ ينتشر، والتدخل في معيارٍ مُحرَّك يسجّل في الأغلب ما يجري في مكانٍ آخر."))
    demo_crit, demo_M = smp.criteria_influence_demo()
    crit_txt = st.text_input(tr("Criteria, separated by commas", "المعايير مفصولةً بفواصل"),
                             value=", ".join(demo_crit), key="or_dm_c")
    crit = [c.strip() for c in str(crit_txt).split(",") if c.strip()]
    n = len(crit)
    if n < 3:
        st.info(tr("At least three criteria are needed.", "تلزم ثلاثة معايير على الأقل."))
        return
    st.caption(tr(
        "How strongly does the row criterion influence the column one? 0 = none, 1 = low, 2 = medium, "
        "3 = high, 4 = very high. The diagonal stays at zero.",
        "ما قوة تأثير معيار الصف في معيار العمود؟ 0 = لا شيء، 1 = ضعيف، 2 = متوسط، 3 = قوي، "
        "4 = قوي جداً. والقطر يبقى صفراً."))
    if crit == demo_crit:
        base = demo_M.copy()
    else:
        base = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if i != j:
                    base[i, j] = float((i * 2 + j * 3) % 5)
    md = _grid(pd.DataFrame(base, index=crit, columns=crit).reset_index(names="influences →"),
               "or_dm_m", height=40 + 36 * n)
    try:
        A = md[crit].to_numpy(float)          # read-only under pandas 3; dematel clears the diagonal
        thr = st.slider(tr("Draw an arrow when the total influence exceeds",
                           "ارسم سهماً عندما يتجاوز التأثير الكلي"), 0.0, 1.0, 0.0, 0.01,
                        key="or_dm_t")
        r = mcm.dematel(A, crit, threshold=(float(thr) if thr > 0 else None))
    except (ValueError, KeyError, np.linalg.LinAlgError) as ex_:
        st.error(str(ex_))
        return
    _table(_flat(r["table"]))
    _mc_dem_chart(r, crit)
    with st.expander(tr("The total-relation matrix", "مصفوفة العلاقة الكلية")):
        _table(_flat(r["total relation"].reset_index(names="")))
        st.caption(tr(
            f"The closed form N(I − N)⁻¹ and the summed series N + N² + N³ + … agree to "
            f"{r['series check']:.2e} — the check that the inverse was taken correctly, which is where "
            "a sign slip would hide.",
            f"الصورة المغلقة N(I − N)⁻¹ والمتسلسلة المجموعة N + N² + N³ + … تتفقان إلى "
            f"{r['series check']:.2e} — وهو التحقق من صحة أخذ المعكوس، وهو موضع اختفاء أي زلّة إشارة."))
    if len(r["links"]):
        _table(_flat(r["links"].sort_values("total influence", ascending=False).head(15)))
    for n_ in r["note"]:
        st.info(n_)
    txt_i = " ".join(r["note"])
    _insight(txt_i)
    t = r["table"]
    meth, refs = _methodology("dematel", module=opr,
                              drivers=t.loc[t["relation D − R"] > 0, "criterion"].tolist(),
                              prominent=t.loc[t["prominence D + R"].idxmax(), "criterion"],
                              gap=r["series check"], tag="dem")
    _exports({tr("Roles", "الأدوار"): r["table"],
              tr("Total relation", "العلاقة الكلية"): r["total relation"].reset_index(names="")},
             "aetheris_dematel", "or_dm", meth, refs, txt_i, tr("DEMATEL", "DEMATEL"))
    _code(opr.code("dematel"), "or_dm_code")


def _mc_dem_chart(r, crit):
    t = r["table"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t["prominence D + R"], y=t["relation D − R"], mode="markers+text",
                             text=t["criterion"].astype(str), textposition="top center",
                             marker=dict(size=16, color=[PAL[0] if v > 0 else "#c0392b"
                                                          for v in t["relation D − R"]])))
    fig.add_hline(y=0, line_dash="dash", line_color="#333")
    ch.style_academic(fig, tr("The cause-and-effect map: above the line drives, below is driven",
                              "خريطة السبب والأثر: ما فوق الخط محرِّك وما تحته مُحرَّك"),
                      x_title=tr("prominence (D + R): how entangled", "البروز (D + R): مقدار التشابك"),
                      y_title=tr("relation (D − R): driver or driven",
                                 "العلاقة (D − R): محرِّك أم مُحرَّك"), rtl=is_ar())
    _chart(fig, "or_dm_fig", "dematel_map")
    st.caption(tr(
        "The four quadrants are the finding. High prominence and a positive relation is a core driver — "
        "where an intervention pays. High prominence and a negative relation is a central effect, which "
        "is what to measure rather than what to push. Low prominence on either side is a criterion that "
        "can be dropped without much loss.",
        "الأرباع الأربعة هي النتيجة. فالبروز العالي مع علاقةٍ موجبة محرِّكٌ جوهري — وهو حيث يُجدي "
        "التدخل. والبروز العالي مع علاقةٍ سالبة أثرٌ مركزي، وهو ما يُقاس لا ما يُدفع. والبروز المنخفض "
        "على أي الجانبين معيارٌ يمكن إسقاطه بلا خسارةٍ كبيرة."))


def _mc_compare(guided):
    if guided:
        st.info(tr(
            "This is the part of a multi-criteria analysis that is usually left out, and the part that "
            "decides whether the result means anything. The same matrix goes through every method, the "
            "weights are perturbed, and the one axiom all methods must obey is checked. A first place "
            "that survives all of it is a finding; one that holds under a single method is a property "
            "of that method.",
            "هذا هو الجزء الذي يُسقَط عادةً من التحليل متعدد المعايير، وهو الجزء الذي يحدّد إن كانت "
            "للنتيجة معنى. فالمصفوفة نفسها تمرّ على كل الطرق، وتُزاح الأوزان، وتُفحص البديهية "
            "الوحيدة التي يجب أن تطيعها كل الطرق. والمركز الأول الذي ينجو من ذلك كله نتيجة؛ والذي "
            "يثبت بطريقةٍ واحدة خاصيةٌ لتلك الطريقة."))
    d = _mc_build("or_cp", guided)
    if d is None:
        return
    if st.session_state.get("or_mc_ahp_weights") and len(
            st.session_state["or_mc_ahp_weights"]) == d.n:
        if st.checkbox(tr("Use the AHP weights from the judgements page",
                          "استخدم أوزان AHP من صفحة الأحكام"), value=False, key="or_cp_useahp"):
            d = mcm.decision(d.X, st.session_state["or_mc_ahp_weights"], d.benefit, d.alternatives,
                             d.criteria)
    try:
        ra = mcm.run_all(d)
        ax = mcm.dominance_axiom(d)
    except (ValueError, np.linalg.LinAlgError) as ex_:
        st.error(str(ex_))
        return
    st.markdown("##### " + tr("Every method, side by side", "كل الطرق متجاورة"))
    _table(_flat(ra["ranks"]))
    _mc_tau_chart(ra)
    st.markdown("##### " + tr("The consensus, and how stable each place is",
                              "التوافق ومدى ثبات كل مركز"))
    _table(_flat(ra["consensus"]))
    _mc_consensus_chart(ra, d)
    for n_ in ra["note"]:
        st.info(n_)
    st.markdown("##### " + tr("The dominance axiom — the one universal check",
                              "بديهية الهيمنة — الفحص الشامل الوحيد"))
    if len(ax["table"]):
        _table(_flat(ax["table"][["method", "dominating pairs", "violations", "holds"]]))
    for n_ in ax["note"]:
        (st.error if "violate" in n_ else st.info)(n_)
    st.markdown("##### " + tr("Does the ranking survive the weights?",
                              "هل ينجو الترتيب من الأوزان؟"))
    c1, c2 = st.columns(2)
    mth = c1.selectbox(tr("Test which method", "اختبر أي طريقة"), list(mcm.METHODS),
                       index=list(mcm.METHODS).index("TOPSIS"), key="or_cp_method")
    span = float(c2.select_slider(tr("Move each weight by up to ±", "حرّك كل وزن حتى ±"),
                                  [0.1, 0.2, 0.3, 0.5, 0.75, 1.0], value=0.5, key="or_cp_span",
                                  format_func=lambda v: f"±{100 * v:.0f}%"))
    try:
        rs = mcm.rank_sensitivity(d, mth, span=span)
        wsch = mcm.weight_schemes(d, mth)
    except (ValueError, np.linalg.LinAlgError) as ex_:
        st.error(str(ex_))
        return
    cc = st.columns(2)
    cc[0].metric(tr("Weight settings that change the winner", "إعدادات تغيّر الفائز"),
                 len(rs["flips"]))
    cc[1].metric(tr("Winner under the base weights", "الفائز بالأوزان الأساسية"),
                 str(rs["base"]["best"]))
    if len(rs["flips"]):
        _table(_flat(rs["flips"]))
    _mc_sens_chart(rs, d, mth)
    for n_ in rs["note"]:
        st.info(n_)
    st.markdown("##### " + tr("And does it survive the weighting scheme?",
                              "وهل ينجو من طريقة الترجيح؟"))
    _table(_flat(wsch["weights"]))
    _table(_flat(wsch["ranks"]))
    for n_ in wsch["note"]:
        st.info(n_)
    txt_i = " ".join(ra["note"] + rs["note"])
    _insight(txt_i)
    off = ra["tau"].to_numpy()[~np.eye(len(ra["tau"]), dtype=bool)]
    meth, refs = _methodology("ranking", module=opr, method=mth,
                              best=ra["consensus"]["alternative"].iloc[0],
                              n_methods=len(ra["tau"]),
                              unanimous=(len(set(ra["firsts"].values())) == 1),
                              tau=float(off.mean()) if off.size else None,
                              ties=sum(1 for n_ in ra["note"] if "shared" in n_), tag="cmp")
    meth2, refs2 = _methodology("sensitivity", module=opr, method=mth,
                                base=rs["base"]["best"], span=span, flips=len(rs["flips"]),
                                smallest=(float(rs["flips"]["weight change %"].abs().min())
                                          if len(rs["flips"]) else None),
                                criteria=sorted(rs["flips"]["criterion"].unique())
                                if len(rs["flips"]) else None, tag="sens")
    _exports({tr("Ranks", "الرتب"): ra["ranks"], tr("Kendall τ", "تاو كندال"):
              ra["tau"].reset_index(names=""), tr("Consensus", "التوافق"): ra["consensus"],
              tr("Dominance axiom", "بديهية الهيمنة"): ax["table"],
              tr("Weight schemes", "طرق الترجيح"): wsch["ranks"],
              tr("Rank flips", "انقلابات الترتيب"): rs["flips"]},
             "aetheris_mcdm_comparison", "or_cp", meth + "\n\n" + meth2, refs + refs2, txt_i,
             tr("Method comparison and sensitivity", "مقارنة الطرق وتحليل الحساسية"))
    _code(opr.code("sensitivity"), "or_cp_code")


def _mc_tau_chart(ra):
    tau = ra["tau"]
    fig = go.Figure(go.Heatmap(z=tau.to_numpy(), x=list(tau.columns), y=list(tau.index),
                               colorscale="RdBu", zmid=0, zmin=-1, zmax=1,
                               text=np.round(tau.to_numpy(), 2),
                               texttemplate="%{text}", showscale=True))
    ch.style_academic(fig, tr("Kendall's τ: how far the methods agree on the whole order",
                              "تاو كندال: مدى اتفاق الطرق على الترتيب كله"),
                      x_title="", y_title="", rtl=is_ar())
    _chart(fig, "or_cp_tau", "method_agreement")
    st.caption(tr(
        "A τ of 1 is an identical order and 0 is no relation at all. A block of methods agreeing with "
        "each other and disagreeing with another block usually means the two blocks normalise "
        "differently — the disagreement is in the arithmetic, not in the data.",
        "تاو تساوي 1 ترتيبٌ مطابق و0 لا علاقة أصلاً. وكتلةُ طرقٍ تتفق فيما بينها وتختلف مع كتلةٍ "
        "أخرى تعني عادةً أن الكتلتين تنسّبان بطرقٍ مختلفة — فالاختلاف في الحساب لا في البيانات."))


def _mc_consensus_chart(ra, d):
    c = ra["consensus"]
    fig = go.Figure()
    fig.add_trace(go.Bar(y=c["alternative"].astype(str), x=c["mean rank across methods"],
                         orientation="h", marker_color=PAL[0],
                         error_x=dict(type="data", symmetric=False,
                                      array=c["worst rank seen"] - c["mean rank across methods"],
                                      arrayminus=c["mean rank across methods"] - c["best rank seen"],
                                      visible=True),
                         name=tr("mean rank", "الرتبة المتوسطة")))
    ch.style_academic(fig, tr("Mean rank across the methods, with the full range each one spans",
                              "الرتبة المتوسطة بين الطرق مع المدى الكامل لكلٍّ"),
                      x_title=tr("rank (1 is best)", "الرتبة (1 هي الأفضل)"), y_title="",
                      rtl=is_ar())
    fig.update_yaxes(autorange="reversed")
    _chart(fig, "or_cp_cons", "consensus_ranks")
    st.caption(tr(
        "A short bar with no whiskers is an alternative every method agrees about. A long whisker is one "
        "whose position is an artefact of the method chosen, and it should never be reported with a "
        "single rank number.",
        "العمود القصير بلا خطوط بديلٌ تتفق عليه كل الطرق. والخط الطويل بديلٌ موضعه من صنع الطريقة "
        "المختارة، ولا ينبغي عرضه برقم رتبةٍ واحد أبداً."))


def _mc_sens_chart(rs, d, mth):
    t = rs["table"]
    if not len(t):
        return
    fig = go.Figure()
    for i, a in enumerate(d.alternatives):
        col = f"rank of {a}"
        if col not in t:
            continue
        sub = t[t["criterion"] == d.criteria[0]]
        fig.add_trace(go.Scatter(x=sub["weight"], y=sub[col], mode="lines+markers", name=str(a),
                                 line=dict(color=PAL[i % len(PAL)], width=3, shape="hv")))
    fig.add_vline(x=float(d.weights[0]), line_dash="dash", line_color="#333",
                  annotation_text=tr("the weight used", "الوزن المستخدم"))
    ch.style_academic(fig, tr(f"How the ranking moves as {d.criteria[0]}'s weight changes",
                              f"كيف يتحرك الترتيب بتغيّر وزن {d.criteria[0]}"),
                      x_title=tr(f"weight on {d.criteria[0]}", f"وزن {d.criteria[0]}"),
                      y_title=tr("rank", "الرتبة"), rtl=is_ar())
    fig.update_yaxes(autorange="reversed", dtick=1)
    _chart(fig, "or_cp_sens", "rank_sensitivity")
    st.caption(tr(
        "Lines that cross inside the plausible range of the weight are the whole point of this chart: "
        "where they cross, the recommendation changes, and a reader who sees only the ranking at the "
        "dashed line cannot know how close the call was.",
        "الخطوط التي تتقاطع داخل المدى المعقول للوزن هي كل مقصود هذا الرسم: فحيث تتقاطع تتغيّر "
        "التوصية، والقارئ الذي لا يرى إلا الترتيب عند الخط المتقطع لا يعلم كم كان الاختيار متقارباً."))


# ==========================================================
# 12. game theory
# ==========================================================
def _gm_page(guided):
    sub = st.radio(tr("Step", "الخطوة"), ["zero", "nash", "tree", "olig", "coop", "evo"],
                   horizontal=True, key="or_gm_sub",
                   format_func=lambda s: {"zero": tr("⚔️ Pure conflict", "⚔️ الصراع المحض"),
                                          "nash": tr("🤝 Both can gain", "🤝 كلاهما قد يكسب"),
                                          "tree": tr("🌳 Who moves first", "🌳 من يتحرك أولاً"),
                                          "olig": tr("🏭 Oligopoly", "🏭 احتكار القلة"),
                                          "coop": tr("🧮 Sharing the gain", "🧮 تقسيم الكسب"),
                                          "evo": tr("🔁 Repetition & evolution",
                                                    "🔁 التكرار والتطور")}[s])
    {"zero": _gm_zero, "nash": _gm_nash, "tree": _gm_tree, "olig": _gm_olig,
     "coop": _gm_coop, "evo": _gm_evo}[sub](guided)


def _gm_matrix(key: str, rows, cols, A, label=None):
    """An editable payoff matrix with named rows and columns."""
    df = pd.DataFrame(A, index=rows, columns=cols).reset_index(names=tr("strategy", "الاستراتيجية"))
    g = _grid(st.session_state.get(f"{key}_data", df).copy(), key, label=label,
              height=40 + 36 * len(rows))
    nm = g[g.columns[0]].astype(str).tolist()
    M = g[[c for c in g.columns[1:]]].to_numpy(float)
    return nm, list(g.columns[1:]), np.array(M)


def _gm_zero(guided):
    if guided:
        st.info(tr(
            "A zero-sum game is one where what one side gains the other loses, so a single matrix of "
            "the row player's payoffs says everything. The first question is whether a plan can be "
            "announced in advance without being exploited. If the row player's worst case over each "
            "row and the column player's worst case over each column meet at the same cell, it can — "
            "that cell is a saddle point. When they do not meet, no pure plan is safe and the "
            "solution is a probability distribution, which the linear programme finds exactly.",
            "لعبة المجموع الصفري هي التي يكون فيها كسب أحد الطرفين خسارةً للآخر، فتكفي مصفوفة واحدة "
            "لمردودات لاعب الصفوف لتقول كل شيء. والسؤال الأول هل يمكن إعلان خطةٍ مسبقاً دون أن "
            "تُستغل. فإن تقابلت أسوأ حالة لاعب الصفوف على كل صف مع أسوأ حالة لاعب الأعمدة على كل "
            "عمود في الخلية نفسها فنعم — وتلك الخلية نقطة سرج. وإن لم تتقابلا فلا خطة بحتة آمنة "
            "ويكون الحل توزيعاً احتمالياً تجده البرمجة الخطية بالضبط."))
    rows, cols, A0 = smp.market_game_demo()
    if st.button(tr("↩️ Load the release-timing example", "↩️ تحميل مثال توقيت التسويق"),
                 key="or_gm_z_load"):
        st.session_state.pop("or_gm_z_m_data", None)
        st.session_state.pop("or_gm_z_m", None)
    st.caption(tr(
        "Each entry is the row player's gain and the column player's loss, in the same units.",
        "كل عنصر هو عائد لاعب الصفوف وخسارة لاعب الأعمدة، بالوحدات نفسها."))
    try:
        rn, cn, A = _gm_matrix("or_gm_z_m", rows, cols, A0)
        g = gmt.zero_sum(A, rn, cn)
        sp = gmt.saddle_point(g)
        dom = gmt.dominance(g)
        mix = gmt.mixed_strategy(g)
    except (ValueError, KeyError, TypeError) as ex_:
        st.error(str(ex_))
        return
    c1, c2, c3 = st.columns(3)
    c1.metric(tr("Maximin (lower value)", "أقصى الأدنى (القيمة الدنيا)"),
              f"{sp['lower value (maximin)']:,.4g}")
    c2.metric(tr("Minimax (upper value)", "أدنى الأقصى (القيمة العليا)"),
              f"{sp['upper value (minimax)']:,.4g}")
    c3.metric(tr("Value of the game", "قيمة اللعبة"), f"{mix['value']:,.4g}")
    cs1, cs2 = st.columns(2)
    with cs1:
        _table(_flat(sp["rows"]))
    with cs2:
        _table(_flat(sp["cols"]))
    if sp["has saddle point"]:
        st.success(tr(f"Saddle point at {', '.join(map(str, sp['saddle cells']))} — the game is "
                      "solved in pure strategies and the plan can be announced.",
                      f"نقطة سرج عند {', '.join(map(str, sp['saddle cells']))} — اللعبة محلولة في "
                      "الاستراتيجيات البحتة ويمكن إعلان الخطة."))
    with st.expander(tr("Dominance: what can be removed before solving",
                        "السيادة: ما يمكن حذفه قبل الحل")):
        if len(dom["steps"]):
            _table(_flat(dom["steps"]))
        else:
            st.caption(tr("Nothing is strictly dominated, so the game cannot be reduced.",
                          "لا شيء مسيطَر عليه قطعاً، فلا يمكن اختزال اللعبة."))
        for n_ in dom["note"]:
            st.caption(n_)
    st.markdown("**" + tr("The optimal mixtures", "الخلطتان المثلى") + "**")
    cc1, cc2 = st.columns(2)
    with cc1:
        _table(_flat(mix["rows"]))
    with cc2:
        _table(_flat(mix["cols"]))
    _gm_mix_chart(mix, rn, cn)
    graph = None
    if min(A.shape) == 2:
        try:
            graph = gmt.graphical(g)
        except (ValueError, KeyError) as ex_:
            st.caption(str(ex_))
    if graph is not None:
        with st.expander(tr("The graphical solution, and whether it agrees",
                            "الحل البياني وهل يتفق")):
            _gm_graph_chart(graph, g)
            for n_ in graph["note"]:
                st.caption(n_)
    for n_ in mix["note"]:
        st.info(n_)
    txt = " ".join(list(sp["note"]) + list(mix["note"]))
    _insight(txt)
    meth, refs = _methodology("mixed", module=gmr, tag="z", value=mix["value"],
                              support=int((np.asarray(mix["row mixture"]) > 1e-9).sum()),
                              probability=(graph or {}).get("probability"),
                              binding=(graph or {}).get("binding"),
                              agrees=(graph is None or abs(graph["value"] - mix["value"]) < 1e-6),
                              gap=(0.0 if graph is None else abs(graph["value"] - mix["value"])),
                              method=tr("linear programming", "البرمجة الخطية"))
    _code(gmr.code("mixed"), "or_gm_z_code")
    _exports({tr("payoffs", "المردودات"): pd.DataFrame(A, index=rn, columns=cn),
              tr("row mixture", "خلطة الصفوف"): mix["rows"],
              tr("column mixture", "خلطة الأعمدة"): mix["cols"]},
             "zero_sum_game", "or_gm_z", meth, refs, txt,
             tr("Zero-sum game", "لعبة المجموع الصفري"))


def _gm_mix_chart(mix, rn, cn):
    fig = go.Figure()
    fig.add_bar(x=rn, y=np.asarray(mix["row mixture"], float), name=tr("row player", "لاعب الصفوف"),
                marker_color=PAL[0])
    fig.add_bar(x=cn, y=np.asarray(mix["column mixture"], float),
                name=tr("column player", "لاعب الأعمدة"), marker_color=PAL[1])
    ch.style_academic(fig, tr("The optimal mixtures: a zero bar means the strategy is never used",
                              "الخلطتان المثلى: العمود الصفري استراتيجية لا تُستخدم أبداً"),
                      x_title=tr("strategy", "الاستراتيجية"), y_title=tr("probability", "الاحتمال"),
                      rtl=is_ar())
    _chart(fig, "or_gm_mix_fig", "game_mixtures")


def _gm_graph_chart(graph, g):
    cur = graph["curve"]
    fig = go.Figure()
    xs = cur[cur.columns[0]].to_numpy(float)
    for j, c in enumerate(cur.columns[1:]):
        if str(c).startswith(("lower", "envelope", "الغلاف")):
            continue
        fig.add_scatter(x=xs, y=cur[c].to_numpy(float), mode="lines", name=str(c),
                        line=dict(color=PAL[j % len(PAL)], width=1.6))
    env = [c for c in cur.columns if str(c).startswith(("lower", "envelope", "الغلاف"))]
    if env:
        fig.add_scatter(x=xs, y=cur[env[0]].to_numpy(float), mode="lines",
                        name=tr("lower envelope", "الغلاف الأدنى"),
                        line=dict(color="#111", width=3))
    fig.add_scatter(x=[graph["probability"]], y=[graph["value"]], mode="markers",
                    name=tr("the optimum", "الحل الأمثل"),
                    marker=dict(size=13, color="#c0392b", symbol="star"))
    ch.style_academic(fig, tr("The value is the highest point of the lower envelope",
                              "القيمة هي أعلى نقطة في الغلاف الأدنى"),
                      x_title=tr("probability on the first strategy",
                                 "احتمال الاستراتيجية الأولى"),
                      y_title=tr("guaranteed payoff", "المردود المضمون"), rtl=is_ar())
    _chart(fig, "or_gm_graph_fig", "game_graphical")


def _gm_nash(guided):
    if guided:
        st.info(tr(
            "When both sides can gain together, one matrix is no longer enough: each player needs "
            "their own. An equilibrium is a cell neither player can improve on by moving alone. It is "
            "a statement about stability and nothing else — the equilibrium of the canal example "
            "below is worse for both farms than the cell where both invest, and the theory predicts "
            "the worse outcome correctly rather than recommending the better one.",
            "عندما يستطيع الطرفان الكسب معاً لا تكفي مصفوفة واحدة: فلكل لاعب مصفوفته. والتوازن خليةٌ "
            "لا يستطيع أي لاعب تحسينها بالانتقال منفرداً. وهو قول عن الاستقرار لا أكثر — فتوازن مثال "
            "القناة أدناه أسوأ للمزرعتين من الخلية التي تستثمران فيها كلتاهما، وتتنبأ النظرية "
            "بالنتيجة الأسوأ تنبؤاً صحيحاً لا أن تُوصي بالأفضل."))
    names, A0, B0 = smp.entry_game_demo()
    st.caption(tr("Player 1's payoffs (rows are player 1's strategies).",
                  "مردودات اللاعب الأول (الصفوف استراتيجياته)."))
    try:
        rn, cn, A = _gm_matrix("or_gm_n_a", names, names, A0)
        st.caption(tr("Player 2's payoffs, in the same cells.",
                      "مردودات اللاعب الثاني، في الخلايا نفسها."))
        _rn2, _cn2, B = _gm_matrix("or_gm_n_b", names, names, B0)
        if B.shape != A.shape:
            st.error(tr(f"The two matrices must be the same size; they are {A.shape} and {B.shape}.",
                        f"يجب أن تكون المصفوفتان بالحجم نفسه؛ وهما {A.shape} و{B.shape}."))
            return
        g = gmt.game(A, B, rn, cn)
        pn = gmt.pure_nash(g)
        cl = gmt.classify(g)
        se = gmt.support_enumeration(g)
    except (ValueError, KeyError, TypeError) as ex_:
        st.error(str(ex_))
        return
    _table(_flat(pn["table"]))
    if pn["equilibria"]:
        st.success(tr(f"Pure Nash: {'; '.join(map(str, pn['equilibria']))}",
                      f"توازن ناش البحت: {'; '.join(map(str, pn['equilibria']))}"))
    else:
        st.warning(tr("No pure Nash equilibrium — the solution has to be mixed.",
                      "لا توازن ناش بحت — فالحل لا بد أن يكون مخلوطاً."))
    mx = None
    if A.shape == (2, 2):
        try:
            mx = gmt.mixed_nash_2x2(g)
        except (ValueError, KeyError) as ex_:
            st.caption(str(ex_))
        if mx is not None and mx.get("exists"):
            with st.expander(tr("The mixed equilibrium and why the probabilities are what they are",
                                "التوازن المخلوط وسبب كون الاحتمالات ما هي")):
                _table(_flat(pd.DataFrame({
                    tr("player", "اللاعب"): [tr("player 1 (rows)", "اللاعب الأول (الصفوف)"),
                                             tr("player 2 (columns)", "اللاعب الثاني (الأعمدة)")],
                    tr("plays the first strategy with probability", "يلعب الأولى باحتمال"):
                        [mx["p"], mx["q"]],
                    tr("and the second with", "والثانية باحتمال"):
                        [1 - float(mx["p"]), 1 - float(mx["q"])]})))
                for n_ in mx["note"]:
                    st.caption(n_)
    with st.expander(tr("Every equilibrium, by support enumeration",
                        "كل التوازنات بتعداد الحوامل")):
        if len(se["table"]):
            _table(_flat(se["table"]))
        for n_ in se["note"]:
            st.caption(n_)
    _gm_br_chart(A, B, rn, cn, pn)
    for n_ in cl["note"]:
        st.info(n_)
    txt = " ".join(list(pn["note"]) + list(cl["note"]))
    _insight(txt)
    meth, refs = _methodology("nash", module=gmr, tag="n", pure=len(pn["equilibria"]),
                              mixed=bool(mx is not None and mx.get("exists")),
                              p=(mx or {}).get("p"), q=(mx or {}).get("q"),
                              kind=cl.get("kind", ""),
                              pareto=(None if cl.get("equilibria are Pareto dominated") is None
                                      else not cl["equilibria are Pareto dominated"]),
                              enumerated=len(se["table"]), found=len(se["equilibria"]))
    _code(gmr.code("nash"), "or_gm_n_code")
    _exports({tr("player 1", "اللاعب الأول"): pd.DataFrame(A, index=rn, columns=cn),
              tr("player 2", "اللاعب الثاني"): pd.DataFrame(B, index=rn, columns=cn),
              tr("best responses", "أفضل الاستجابات"): pn["table"],
              tr("equilibria", "التوازنات"): se["table"]},
             "bimatrix_game", "or_gm_n", meth, refs, txt,
             tr("Two-matrix game", "لعبة المصفوفتين"))


def _gm_br_chart(A, B, rn, cn, pn):
    """A heat map of the two payoffs with the equilibrium cells ringed."""
    txt = [[f"{A[i, j]:,.4g} / {B[i, j]:,.4g}" for j in range(len(cn))] for i in range(len(rn))]
    fig = go.Figure(go.Heatmap(z=(A + B), x=[str(c) for c in cn], y=[str(r) for r in rn],
                               text=txt, texttemplate="%{text}", colorscale="Blues",
                               colorbar=dict(title=tr("joint payoff", "المردود المشترك"))))
    t = pn["table"]
    flag = [c for c in t.columns if "Nash" in str(c) or "ناش" in str(c)]
    cells = t[t[flag[0]].astype(bool)]["cell"].astype(str).tolist() if flag else []
    for cell in cells:
        parts = [x.strip() for x in cell.split(",")]
        if len(parts) != 2 or parts[0] not in [str(r) for r in rn] or \
                parts[1] not in [str(c) for c in cn]:
            continue
        i = [str(r) for r in rn].index(parts[0]); j = [str(c) for c in cn].index(parts[1])
        fig.add_shape(type="rect", x0=j - 0.47, x1=j + 0.47, y0=i - 0.47, y1=i + 0.47,
                      line=dict(color="#c0392b", width=4))
    ch.style_academic(fig, tr("Each cell shows player 1 / player 2; the colour is their sum and the "
                              "red frame marks an equilibrium",
                              "كل خلية تُظهر الأول / الثاني؛ واللون مجموعهما والإطار الأحمر يعلّم "
                              "التوازن"),
                      x_title=tr("player 2", "اللاعب الثاني"), y_title=tr("player 1", "اللاعب الأول"),
                      rtl=is_ar())
    _chart(fig, "or_gm_br_fig", "game_payoff_map")


def _gm_tree(guided):
    if guided:
        st.info(tr(
            "Moving first can be an advantage, but only if the commitment is real. A game tree is "
            "solved backwards: at the last decision the player picks their best branch, that value "
            "replaces the node, and the reasoning repeats. The result rules out threats that would "
            "hurt the threatener — those can prop up an equilibrium only because they are never "
            "tested, and backward induction tests every node whether play reaches it or not.",
            "التحرك أولاً قد يكون ميزةً، لكن فقط إن كان الالتزام حقيقياً. وتُحلّ شجرة اللعبة خلفياً: "
            "فعند القرار الأخير يختار اللاعب أفضل فرعٍ له، وتحلّ تلك القيمة محلّ العقدة، ويتكرر "
            "الاستدلال. والنتيجة تستبعد التهديدات التي تضرّ المهدِّد — فتلك لا تسند توازناً إلا "
            "لأنها لا تُختبر أبداً، والاستدلال الخلفي يختبر كل عقدة وصل اللعب إليها أم لا."))
    st.caption(tr(
        "The entry-deterrence tree: the entrant decides whether to come in, and the incumbent then "
        "decides whether to fight. Edit any payoff pair to see when the threat to fight becomes "
        "credible.",
        "شجرة ردع الدخول: يقرر الداخل أيدخل، ثم يقرر القائم أيقاتل. عدّل أي زوج مردودات لترى متى "
        "يصير التهديد بالقتال ذا مصداقية."))
    c1, c2, c3 = st.columns(3)
    f1 = c1.number_input(tr("fight: entrant", "القتال: الداخل"), value=-1.0, key="or_gm_t_f1")
    f2 = c1.number_input(tr("fight: incumbent", "القتال: القائم"), value=-1.0, key="or_gm_t_f2")
    a1 = c2.number_input(tr("accommodate: entrant", "التسوية: الداخل"), value=2.0, key="or_gm_t_a1")
    a2 = c2.number_input(tr("accommodate: incumbent", "التسوية: القائم"), value=1.0,
                         key="or_gm_t_a2")
    o1 = c3.number_input(tr("stay out: entrant", "عدم الدخول: الداخل"), value=0.0, key="or_gm_t_o1")
    o2 = c3.number_input(tr("stay out: incumbent", "عدم الدخول: القائم"), value=3.0,
                         key="or_gm_t_o2")
    p_in, p_up = tr("entrant", "الداخل"), tr("incumbent", "القائم")
    tree = {"name": tr("the entrant decides", "الداخل يقرر"), "player": p_in, "children": [
        {"name": tr("enter", "يدخل"), "player": p_up, "children": [
            {"name": tr("fight", "يقاتل"), "payoffs": [float(f1), float(f2)]},
            {"name": tr("accommodate", "يسوّي"), "payoffs": [float(a1), float(a2)]}]},
        {"name": tr("stay out", "لا يدخل"), "payoffs": [float(o1), float(o2)]}]}
    try:
        r = gmt.sequential(tree, players=(p_in, p_up))
    except (ValueError, KeyError, TypeError) as ex_:
        st.error(str(ex_))
        return
    _table(_flat(r["table"]))
    with st.expander(tr("Every node, every option, and what the mover chose",
                        "كل عقدة وكل خيار وما اختاره صاحب الدور")):
        _table(_flat(r["branches"]))
    _gm_tree_chart(r)
    for n_ in r["note"]:
        st.info(n_)
    txt = " ".join(r["note"])
    _insight(txt)
    credible = bool(f2 >= a2)
    chosen = r["table"][r["table"]["chooses"].astype(str) != ""]
    path = chosen.sort_values("depth")["chooses"].astype(str).tolist()
    meth, refs = _methodology("sequential", module=gmr, tag="t", value=list(r["value"]),
                              players=[p_in, p_up], path=path,
                              nodes=len(r["table"]), credible=credible)
    _code(gmr.code("sequential"), "or_gm_t_code")
    _exports({tr("rollback", "الاستدلال الخلفي"): r["table"],
              tr("branches", "الفروع"): r["branches"]},
             "sequential_game", "or_gm_t", meth, refs, txt,
             tr("Sequential game", "اللعبة التتابعية"))


def _gm_tree_chart(r):
    """The terminal payoffs, with the equilibrium leaf marked, so the unchosen paths stay visible."""
    t = r["table"]
    leaves = t[t["player"].astype(str) == ""]
    if not len(leaves):
        return
    pay = [c for c in t.columns if str(c).endswith((" payoff", " مردود")) or "payoff" in str(c)
           or "مردود" in str(c)]
    if len(pay) < 2:
        return
    lab = leaves["path"].astype(str).tolist()
    eq = " → ".join(str(x) for x in [t.sort_values("depth").iloc[0]["node"]] +
                    list(t[t["chooses"].astype(str) != ""].sort_values("depth")["chooses"]))
    fig = go.Figure()
    for k, c in enumerate(pay[:2]):
        fig.add_bar(y=lab, x=leaves[c].to_numpy(float), orientation="h", name=str(c),
                    marker_color=PAL[k])
    for i, lb in enumerate(lab):
        if lb.replace(" ", "") == eq.replace(" ", ""):
            fig.add_annotation(y=lb, x=0, text=tr("← the equilibrium path", "← مسار التوازن"),
                               showarrow=False, xanchor="left", font=dict(color="#c0392b", size=12))
    ch.style_academic(fig, tr("What each ending pays, so the chosen branch can be seen against the "
                              "rest", "ما تعطيه كل نهاية، ليُرى الفرع المختار في مقابل الباقي"),
                      x_title=tr("payoff", "المردود"), y_title=tr("path", "المسار"), rtl=is_ar())
    _chart(fig, "or_gm_tree_fig", "game_tree_paths")


def _gm_olig(guided):
    if guided:
        st.info(tr(
            "Oligopoly is where game theory earns its place in economics. The same demand curve gives "
            "three different answers depending on what the firms choose and when: quantities at the "
            "same time (Cournot), prices at the same time (Bertrand), or one firm first and the other "
            "after (Stackelberg). The competitive and monopoly prices are shown beside every result, "
            "because an equilibrium outside those two bounds would mean the arithmetic went wrong.",
            "احتكار القلة هو حيث تكسب نظرية المباريات مكانها في الاقتصاد. فمنحنى الطلب الواحد يعطي "
            "ثلاثة أجوبة مختلفة بحسب ما تختاره المنشآت ومتى: الكميات في وقتٍ واحد (كورنو)، أو "
            "الأسعار في وقتٍ واحد (برتران)، أو منشأةٌ أولاً والأخرى بعدها (شتاكلبرج). ويُعرض السعر "
            "التنافسي وسعر الاحتكار بجانب كل نتيجة، لأن توازناً خارج هذين الحدّين يعني خطأً "
            "حسابياً."))
    model = st.selectbox(tr("Model", "الأنموذج"),
                         ["cournot", "bertrand", "stackelberg", "collusion"], key="or_gm_o_md",
                         format_func=lambda m: {
                             "cournot": tr("Cournot — quantities, simultaneously",
                                           "كورنو — الكميات في وقتٍ واحد"),
                             "bertrand": tr("Bertrand — prices, simultaneously",
                                            "برتران — الأسعار في وقتٍ واحد"),
                             "stackelberg": tr("Stackelberg — a leader and a follower",
                                               "شتاكلبرج — قائد وتابع"),
                             "collusion": tr("Collusion — and when it holds",
                                             "التواطؤ — ومتى يصمد")}[m])
    c1, c2 = st.columns(2)
    a = c1.number_input(tr("Demand intercept a in P = a − bQ", "الحدّ الثابت a في P = a − bQ"),
                        value=100.0, min_value=0.01, key="or_gm_o_a")
    b = c2.number_input(tr("Slope b", "الميل b"), value=1.0, min_value=1e-6, key="or_gm_o_b")
    if model == "stackelberg":
        cl_ = c1.number_input(tr("Leader's marginal cost", "الكلفة الحدية للقائد"), value=20.0,
                              key="or_gm_o_cl")
        cf = c2.number_input(tr("Follower's marginal cost", "الكلفة الحدية للتابع"), value=20.0,
                             key="or_gm_o_cf")
        costs = [cl_, cf]
    else:
        txt = st.text_input(tr("Marginal costs, one per firm, separated by commas",
                               "الكلف الحدية، واحدة لكل منشأة، مفصولةً بفواصل"),
                            value="20, 30", key="or_gm_o_c")
        try:
            costs = [float(x) for x in str(txt).replace("،", ",").split(",") if str(x).strip()]
        except ValueError:
            st.error(tr("The costs must be numbers.", "يجب أن تكون الكلف أرقاماً."))
            return
        if len(costs) < 2:
            st.info(tr("At least two firms are needed for an oligopoly.",
                       "تلزم منشأتان على الأقل لاحتكار القلة."))
            return
    sub_d = disc = None
    if model == "bertrand":
        diff = st.checkbox(tr("The products are differentiated", "المنتجات مميَّزة"), value=True,
                           key="or_gm_o_df")
        if diff:
            sub_d = st.slider(tr("How substitutable (0 = independent, 1 = near-identical)",
                                 "مقدار الإحلالية (0 = مستقلة، 1 = شبه متطابقة)"),
                              0.05, 1.0, 0.5, 0.05, key="or_gm_o_s")
    if model == "collusion":
        disc = st.slider(tr("Discount factor δ — how much the future is worth",
                            "معامل الخصم δ — كم يستحق المستقبل"), 0.05, 0.99, 0.9, 0.01,
                         key="or_gm_o_d")
    try:
        if model == "cournot":
            r = gmt.cournot(a, b, costs)
        elif model == "bertrand":
            r = gmt.bertrand(a, b, costs, substitutability=sub_d)
        elif model == "stackelberg":
            r = gmt.stackelberg(a, b, costs[0], costs[1])
        else:
            r = gmt.collusion(a, b, costs, discount=float(disc))
    except (ValueError, KeyError, np.linalg.LinAlgError) as ex_:
        st.error(str(ex_))
        return
    _table(_flat(r["table"]))
    _gm_olig_chart(model, r, a, b, costs)
    for n_ in r["note"]:
        st.info(n_)
    txt = " ".join(r["note"])
    _insight(txt)
    kw = {"model": model, "n": len(costs)}
    if model == "collusion":
        qe = float(r["cartel quantity each"])
        kw.update(price=float(a - b * qe * len(costs)), quantity=qe * len(costs),
                  profit=[float(r["cartel profit each"])] * len(costs),
                  critical=r["critical discount factor"], discount=float(disc))
    elif model == "stackelberg":
        q = np.asarray(r["quantities"], float)
        kw.update(price=r["price"], quantity=float(q.sum()), profit=list(r["profits"]),
                  leader=float(q[0]))
    elif model == "bertrand":
        # with identical products the engine reports prices only: quantities and profits are
        # degenerate at marginal cost, so there is nothing to pass and nothing to invent
        pr = np.asarray(r["prices"], float)
        kw.update(price=float(pr.mean()), substitutability=sub_d,
                  quantity=(float(np.sum(r["quantities"])) if "quantities" in r else np.nan),
                  profit=(list(r["profits"]) if "profits" in r else None))
    else:
        kw.update(price=r["price"], quantity=r["total"], profit=list(r["profits"]),
                  competitive=float(min(costs)), monopoly=(a + float(np.mean(costs))) / 2.0)
    meth, refs = _methodology("oligopoly", module=gmr, tag="o", **kw)
    _code(gmr.code("oligopoly"), "or_gm_o_code")
    _exports({tr("equilibrium", "التوازن"): r["table"]}, f"oligopoly_{model}", "or_gm_o",
             meth, refs, txt, tr("Oligopoly", "احتكار القلة"))


def _gm_olig_chart(model, r, a, b, costs):
    """Cournot reaction functions where there are two firms, otherwise the profit split."""
    if model == "cournot" and len(costs) == 2:
        q2 = np.linspace(0, (a - costs[0]) / b, 120)
        r1 = np.maximum((a - costs[0] - b * q2) / (2 * b), 0)
        q1 = np.linspace(0, (a - costs[1]) / b, 120)
        r2 = np.maximum((a - costs[1] - b * q1) / (2 * b), 0)
        q = np.asarray(r["quantities"], float)
        fig = go.Figure()
        fig.add_scatter(x=r1, y=q2, mode="lines", name=tr("firm 1's best reply",
                                                          "أفضل ردّ للمنشأة 1"),
                        line=dict(color=PAL[0], width=2))
        fig.add_scatter(x=q1, y=r2, mode="lines", name=tr("firm 2's best reply",
                                                          "أفضل ردّ للمنشأة 2"),
                        line=dict(color=PAL[1], width=2))
        fig.add_scatter(x=[q[0]], y=[q[1]], mode="markers",
                        name=tr("equilibrium", "التوازن"),
                        marker=dict(size=13, color="#c0392b", symbol="star"))
        ch.style_academic(fig, tr("The equilibrium is where each firm's best reply crosses the other's",
                                  "التوازن حيث يتقاطع أفضل ردٍّ لكل منشأة مع ردّ الأخرى"),
                          x_title=tr("firm 1's quantity", "كمية المنشأة 1"),
                          y_title=tr("firm 2's quantity", "كمية المنشأة 2"), rtl=is_ar())
        _chart(fig, "or_gm_o_fig", "cournot_reactions")
        return
    if model == "collusion":
        t = r["table"]
        pv = [c for c in t.columns if "present value" in str(c) or "القيمة الحالية" in str(c)]
        col = pv[0] if pv else next((c for c in t.columns
                                     if pd.api.types.is_numeric_dtype(t[c])), None)
        if col is None:
            return
        fig = go.Figure()
        fig.add_bar(x=t[t.columns[0]].astype(str), y=t[col].to_numpy(float),
                    marker_color=[PAL[0], "#c0392b", PAL[1]][:len(t)], name=str(col))
        ch.style_academic(fig, tr("Collude, cheat once, or compete for ever — in present value, which "
                                  "is the comparison the cartel actually faces",
                                  "التواطؤ أو الغشّ مرةً أو المنافسة دائماً — بالقيمة الحالية، وهي "
                                  "المقارنة التي يواجهها الكارتل فعلاً"),
                          x_title="", y_title=str(col), rtl=is_ar())
        _chart(fig, "or_gm_o_fig", "collusion_streams")
        return
    prof = np.asarray(r.get("profits", []), float).ravel()
    if not prof.size:
        return
    fig = go.Figure()
    fig.add_bar(x=[tr(f"firm {i + 1}", f"المنشأة {i + 1}") for i in range(prof.size)], y=prof,
                marker_color=PAL[0])
    ch.style_academic(fig, tr("How the profit falls out between the firms",
                              "كيف يتوزع الربح بين المنشآت"),
                      x_title="", y_title=tr("profit", "الربح"), rtl=is_ar())
    _chart(fig, "or_gm_o_fig", "oligopoly_profits")


def _gm_coop(guided):
    if guided:
        st.info(tr(
            "When the parties can form a binding agreement the question stops being what each will do "
            "and becomes how to split what they produce together. Two answers are given. The Shapley "
            "value averages each party's marginal contribution over every order in which the group "
            "could have formed, and four axioms pin it down uniquely — they are verified here, not "
            "assumed. The core asks a different question: is there any split no subgroup would walk "
            "away from? Fairness and stability need not agree, and when they do not the page says so.",
            "عندما يستطيع الأطراف إبرام اتفاقٍ مُلزم يتوقف السؤال عن ماذا يفعل كلٌّ منهم ويصير كيف "
            "يُقسَم ما ينتجونه معاً. ويُعطى جوابان. قيمة شابلي تتوسّط مساهمة كل طرف الحدية على كل "
            "ترتيبٍ كان يمكن أن تتشكل به الجماعة، وأربع بديهيات تحدّدها وحدانياً — وهي مُتحقَّقٌ منها "
            "هنا لا مفترضة. والنواة تسأل سؤالاً آخر: هل يوجد تقسيمٌ لا تنفصل عنه أي جماعةٍ فرعية؟ "
            "والعدل والاستقرار ليس بلازمٍ أن يتفقا، وحين لا يتفقان تقول الصفحة ذلك."))
    txt = st.text_input(tr("Parties, separated by commas", "الأطراف مفصولةً بفواصل"),
                        value=tr("north farm, south farm, the mill",
                                 "المزرعة الشمالية, المزرعة الجنوبية, المضرب"), key="or_gm_c_p")
    players = [x.strip() for x in str(txt).replace("،", ",").split(",") if x.strip()]
    if not 2 <= len(players) <= 6:
        st.info(tr("Between two and six parties, so every coalition can be listed.",
                   "من طرفين إلى ستة، ليتسنّى سرد كل تحالف."))
        return
    import itertools as _it
    subs = [c for k in range(1, len(players) + 1) for c in _it.combinations(players, k)]
    base = {1: 20.0, 2: 70.0, 3: 120.0}
    default = pd.DataFrame({tr("coalition", "التحالف"): [", ".join(c) for c in subs],
                            tr("what it can achieve alone", "ما تحققه منفردةً"):
                                [base.get(len(c), 30.0 * len(c)) + 10.0 * (len(c) - 1) * subs.index(c)
                                 % 7 for c in subs]})
    st.caption(tr(
        "What could each group achieve on its own? This is the characteristic function, and it is the "
        "only input — the whole analysis rests on it, so it is worth measuring rather than guessing.",
        "ما تستطيع كل جماعة تحقيقه منفردة؟ هذه هي الدالة المميزة، وهي المُدخل الوحيد — والتحليل كله "
        "يقوم عليها، فجديرٌ بها القياس لا التخمين."))
    g = _grid(default, "or_gm_c_v", height=40 + 34 * min(len(subs), 12))
    try:
        vals = {}
        for _i, row in g.iterrows():
            key = tuple(x.strip() for x in str(row.iloc[0]).replace("،", ",").split(",") if x.strip())
            vals[key] = float(row.iloc[1])
        vals[()] = 0.0
        sh = gmt.shapley(players, values=vals)
        co = gmt.core(players, vals)
    except (ValueError, KeyError, TypeError) as ex_:
        st.error(str(ex_))
        return
    _table(_flat(sh["table"]))
    st.markdown("**" + tr("The axioms, checked rather than claimed", "البديهيات مفحوصةً لا مُدّعاة")
                + "**")
    _table(_flat(sh["checks"]))
    _gm_shap_chart(sh, co, players)
    with st.expander(tr("The core: would any group walk away?", "النواة: هل تنفصل أي جماعة؟")):
        _table(_flat(co["table"]))
        for n_ in co["note"]:
            st.caption(n_)
    st.markdown("**" + tr("Bargaining between two parties", "المفاوضة بين طرفين") + "**")
    st.caption(tr(
        "Feasible payoff pairs, one per row, and what each side gets if talks fail.",
        "أزواج المردودات الممكنة، زوجٌ في كل صف، وما يحصل عليه كل طرف إن فشلت المحادثات."))
    bd = _grid(pd.DataFrame({tr("party 1", "الطرف الأول"): [0.0, 2.0, 4.0, 6.0],
                             tr("party 2", "الطرف الثاني"): [8.0, 6.0, 3.0, 0.0]}),
               "or_gm_c_b", height=180)
    d1, d2 = st.columns(2)
    z1 = d1.number_input(tr("party 1 if talks fail", "الأول إن فشلت المحادثات"), value=1.0,
                         key="or_gm_c_d1")
    z2 = d2.number_input(tr("party 2 if talks fail", "الثاني إن فشلت المحادثات"), value=1.0,
                         key="or_gm_c_d2")
    nb = None
    try:
        nb = gmt.nash_bargaining(bd[bd.columns[0]].to_numpy(float),
                                 bd[bd.columns[1]].to_numpy(float),
                                 disagreement=(float(z1), float(z2)))
    except (ValueError, KeyError, IndexError) as ex_:
        st.caption(str(ex_))
    if nb is not None:
        _table(_flat(nb["table"]))
        _gm_barg_chart(nb, bd, float(z1), float(z2))
        for n_ in nb["note"]:
            st.caption(n_)
    for n_ in sh["note"]:
        st.info(n_)
    note = " ".join(list(sh["note"]) + list(co["note"]))
    _insight(note)
    ck = sh["checks"]
    def _res(word):
        hit = ck[ck["axiom"].astype(str).str.contains(word)]
        return (float(hit["residual"].iloc[0]), bool(hit["holds"].iloc[0])) if len(hit) else (0.0, True)
    eff, _ = _res("efficiency")
    _, sym = _res("symmetry")
    _, dmy = _res("dummy")
    meth, refs = _methodology("cooperative", module=gmr, tag="c", players=players,
                              values=list(sh["values"]), total=sh["total"], efficiency=eff,
                              symmetry=sym, dummy=dmy, additivity=eff,
                              core_empty=not co["non-empty"], surplus=co["max surplus"],
                              in_core=bool(co["shapley in core"]))
    _code(gmr.code("cooperative"), "or_gm_c_code")
    sheets = {tr("Shapley value", "قيمة شابلي"): sh["table"],
              tr("axioms", "البديهيات"): sh["checks"],
              tr("the core", "النواة"): co["table"]}
    if nb is not None:
        sheets[tr("bargaining", "المفاوضة")] = nb["table"]
    _exports(sheets, "cooperative_game", "or_gm_c", meth, refs, note,
             tr("Cooperative game", "اللعبة التعاونية"))


def _gm_shap_chart(sh, co, players):
    t = sh["table"]
    fig = go.Figure()
    fig.add_bar(x=[str(p) for p in players], y=t[t.columns[1]].to_numpy(float),
                name=tr("Shapley value", "قيمة شابلي"), marker_color=PAL[0])
    alone = [c for c in t.columns if "alone" in str(c) or "منفرد" in str(c)]
    if alone:
        fig.add_bar(x=[str(p) for p in players], y=t[alone[0]].to_numpy(float),
                    name=tr("what it gets alone", "ما تحصل عليه منفردةً"), marker_color=PAL[2])
    div = np.asarray(co.get("division", []), float).ravel()
    if div.size == len(players):
        fig.add_scatter(x=[str(p) for p in players], y=div, mode="markers",
                        name=tr("the most stable division", "التقسيم الأكثر استقراراً"),
                        marker=dict(size=12, color="#c0392b", symbol="diamond"))
    ch.style_academic(fig, tr("Each party's share, against what it could get on its own",
                              "نصيب كل طرف في مقابل ما يمكنه الحصول عليه منفرداً"),
                      x_title="", y_title=tr("value", "القيمة"), rtl=is_ar())
    _chart(fig, "or_gm_shap_fig", "shapley_shares")


def _gm_barg_chart(nb, bd, z1, z2):
    x = bd[bd.columns[0]].to_numpy(float)
    y = bd[bd.columns[1]].to_numpy(float)
    o = np.argsort(x)
    fig = go.Figure()
    fig.add_scatter(x=x[o], y=y[o], mode="lines+markers",
                    name=tr("the feasible agreements", "الاتفاقات الممكنة"),
                    line=dict(color=PAL[0], width=2))
    fig.add_scatter(x=[z1], y=[z2], mode="markers",
                    name=tr("if talks fail", "إن فشلت المحادثات"),
                    marker=dict(size=12, color="#7f8c8d", symbol="x"))
    t = nb["table"]
    cols = [c for c in t.columns if "payoff" in str(c) or "مردود" in str(c)][:2]
    if len(cols) == 2:
        for i, row in t.iterrows():
            fig.add_scatter(x=[float(row[cols[0]])], y=[float(row[cols[1]])], mode="markers+text",
                            text=[str(row[t.columns[0]])], textposition="top center",
                            name=str(row[t.columns[0]]),
                            marker=dict(size=11, color=PAL[(i + 1) % len(PAL)]))
    ch.style_academic(fig, tr("Four ideas of fairness land in four different places",
                              "أربع أفكارٍ عن العدل تحلّ في أربعة مواضع مختلفة"),
                      x_title=tr("party 1", "الطرف الأول"), y_title=tr("party 2", "الطرف الثاني"),
                      rtl=is_ar())
    _chart(fig, "or_gm_barg_fig", "bargaining_solutions")


def _gm_evo(guided):
    if guided:
        st.info(tr(
            "A dilemma played once has a bleak answer. Played repeatedly, with no known last round, "
            "cooperation can hold — not because the players become generous but because the future "
            "itself punishes defection. The critical discount factor is where the one-off gain from "
            "cheating exactly balances the permanent loss. The replicator dynamic reaches the same "
            "territory without any reasoning at all: strategies that earn above the average spread, "
            "and the population settles wherever that leaves it.",
            "المأزق المُلعَب مرةً جوابه قاتم. وإن لُعب مراراً بلا جولةٍ أخيرة معلومة فقد يصمد التعاون "
            "— لا لأن اللاعبين يصيرون كرماء بل لأن المستقبل نفسه يعاقب الانحراف. والمعامل الحدّي "
            "للخصم هو حيث يتوازن الكسب العارض من الغشّ مع الفقد الدائم بالضبط. وتصل ديناميكا "
            "المضاعِف إلى الأرض نفسها بلا أي استدلال: فالاستراتيجيات التي تكسب فوق المتوسط تنتشر، "
            "ويستقر المجتمع حيث يتركه ذلك."))
    names, A0, B0 = smp.entry_game_demo()
    try:
        rn, cn, A = _gm_matrix("or_gm_e_a", names, names, A0,
                               label=tr("Player 1's payoffs", "مردودات اللاعب الأول"))
        _r2, _c2, B = _gm_matrix("or_gm_e_b", names, names, B0,
                                 label=tr("Player 2's payoffs", "مردودات اللاعب الثاني"))
        if B.shape != A.shape:
            st.error(tr("The two matrices must be the same size.",
                        "يجب أن تكون المصفوفتان بالحجم نفسه."))
            return
        g = gmt.game(A, B, rn, cn)
    except (ValueError, KeyError, TypeError) as ex_:
        st.error(str(ex_))
        return
    d = st.slider(tr("Discount factor δ", "معامل الخصم δ"), 0.05, 0.99, 0.9, 0.01, key="or_gm_e_d")
    try:
        rp = gmt.repeated(g, discount=float(d))
    except (ValueError, KeyError, IndexError) as ex_:
        st.error(str(ex_))
        return
    c1, c2 = st.columns(2)
    c1.metric(tr("Critical δ for cooperation", "δ الحدّي للتعاون"),
              f"{rp['critical discount factor']:,.4g}")
    c2.metric(tr("Does cooperation hold?", "هل يصمد التعاون؟"),
              tr("yes", "نعم") if rp["holds"] else tr("no", "لا"))
    _table(_flat(rp["table"]))
    _gm_rep_chart(rp, float(d))
    for n_ in rp["note"]:
        st.info(n_)
    st.markdown("**" + tr("And without any reasoning: the replicator dynamic",
                          "وبلا أي استدلال: ديناميكا المضاعِف") + "**")
    steps = st.slider(tr("Generations", "الأجيال"), 20, 1000, 300, 20, key="or_gm_e_s")
    ev = None
    if A.shape[0] == A.shape[1]:
        try:
            ev = gmt.evolutionary(A, strategies=rn, steps=int(steps))
        except (ValueError, KeyError) as ex_:
            st.caption(str(ex_))
    else:
        st.caption(tr("The replicator dynamic needs a symmetric game — the same strategies on both "
                      "sides.", "تحتاج ديناميكا المضاعِف لعبةً متناظرة — الاستراتيجيات نفسها على "
                      "الجانبين."))
    if ev is not None:
        _table(_flat(ev["table"]))
        _gm_evo_chart(ev, rn)
        for n_ in ev["note"]:
            st.caption(n_)
    note = " ".join(list(rp["note"]) + list((ev or {}).get("note", [])))
    _insight(note)
    coop_c = [c for c in rp["table"].columns if "cooperate payoff" in str(c)]
    dev_c = [c for c in rp["table"].columns if "defect once" in str(c)]
    meth, refs = _methodology("repeated", module=gmr, tag="e",
                              critical=rp["critical discount factor"], discount=float(d),
                              holds=bool(rp["holds"]),
                              punishment=tr("grim trigger", "الزجر الصارم"),
                              cooperative=(float(rp["table"][coop_c[0]].iloc[0]) if coop_c else None),
                              deviation=(float(rp["table"][dev_c[0]].iloc[0]) if dev_c else None))
    if ev is not None:
        with st.expander(tr("📝 The evolutionary reading", "📝 القراءة التطورية")):
            txt2, refs2 = gmr.methodology("evolutionary", _lang(), settled=bool(ev["settled"]),
                                          final=list(ev["final"]), strategies=rn,
                                          ess=ev["pure ESS"], steps=int(steps))
            st.text_area("ev", txt2, height=200, key="or_gm_e_meth", label_visibility="collapsed")
            for r_ in refs2:
                st.markdown(f"- {r_}")
            refs = list(refs) + [r_ for r_ in refs2 if r_ not in refs]
    _code(gmr.code("repeated"), "or_gm_e_code")
    sheets = {tr("repeated game", "اللعبة المتكررة"): rp["table"]}
    if ev is not None:
        sheets[tr("evolution", "التطور")] = ev["table"]
        sheets[tr("trajectory", "المسار")] = ev["trajectory"]
    _exports(sheets, "repeated_game", "or_gm_e", meth, refs, note,
             tr("Repetition and evolution", "التكرار والتطور"))


def _gm_rep_chart(rp, d):
    """The three streams in present value, as a function of patience."""
    t = rp["table"]
    coop = [c for c in t.columns if "cooperate payoff" in str(c)]
    dev = [c for c in t.columns if "defect once" in str(c)]
    pun = [c for c in t.columns if "punishment" in str(c)]
    if not (coop and dev and pun):
        return
    cv, dv, pv = (float(t[coop[0]].iloc[0]), float(t[dev[0]].iloc[0]), float(t[pun[0]].iloc[0]))
    ds = np.linspace(0.01, 0.99, 160)
    v_coop = cv / (1 - ds)
    v_dev = dv + ds * pv / (1 - ds)
    fig = go.Figure()
    fig.add_scatter(x=ds, y=v_coop, mode="lines", name=tr("cooperate for ever", "التعاون دائماً"),
                    line=dict(color=PAL[0], width=2.4))
    fig.add_scatter(x=ds, y=v_dev, mode="lines", name=tr("cheat once, then be punished",
                                                         "الغشّ مرةً ثم العقاب"),
                    line=dict(color="#c0392b", width=2.4, dash="dash"))
    crit = float(rp["critical discount factor"])
    if np.isfinite(crit) and 0 < crit < 1:
        fig.add_vline(x=crit, line_dash="dot", line_color="#333",
                      annotation_text=tr(f"δ* = {crit:,.3g}", f"δ* = {crit:,.3g}"))
    fig.add_vline(x=d, line_color="#2c7fb8",
                  annotation_text=tr(f"your δ = {d:,.2g}", f"δ عندك = {d:,.2g}"))
    ch.style_academic(fig, tr("Cooperation pays once the player is patient enough — to the right of δ*",
                              "يُجدي التعاون متى صار اللاعب صابراً كفايةً — يمين δ*"),
                      x_title=tr("discount factor δ", "معامل الخصم δ"),
                      y_title=tr("present value", "القيمة الحالية"), rtl=is_ar())
    _chart(fig, "or_gm_rep_fig", "repeated_streams")


def _gm_evo_chart(ev, rn):
    tj = ev["trajectory"]
    fig = go.Figure()
    for k, c in enumerate([c for c in tj.columns if c != tj.columns[0]]):
        fig.add_scatter(x=tj[tj.columns[0]].to_numpy(float), y=tj[c].to_numpy(float), mode="lines",
                        name=str(c), line=dict(color=PAL[k % len(PAL)], width=2))
    ch.style_academic(fig, tr("The population mix over time, with no rationality assumed anywhere",
                              "خلطة المجتمع عبر الزمن بلا افتراض عقلانيةٍ في أي موضع"),
                      x_title=tr("generation", "الجيل"), y_title=tr("share", "النصيب"), rtl=is_ar())
    _chart(fig, "or_gm_evo_fig", "replicator_path")


# ==========================================================
# 13. Markov chains and decision processes
# ==========================================================
def _mk_page(guided):
    sub = st.radio(tr("Step", "الخطوة"), ["chain", "absorb", "mdp"], horizontal=True,
                   key="or_mk_sub",
                   format_func=lambda s: {"chain": tr("🔗 Where it settles", "🔗 إلى أين يستقر"),
                                          "absorb": tr("🕳️ How long until it ends",
                                                       "🕳️ كم حتى ينتهي"),
                                          "mdp": tr("🎚️ What to do about it",
                                                    "🎚️ ماذا نفعل حياله")}[s])
    {"chain": _mk_chain, "absorb": _mk_absorb, "mdp": _mk_mdp}[sub](guided)


def _mk_matrix(key: str, states, P, guided=False):
    """An editable transition matrix, with the row sums shown because that is where errors hide."""
    df = pd.DataFrame(P, index=states, columns=states).reset_index(names=tr("from → to", "من → إلى"))
    g = _grid(df, key, height=40 + 36 * len(states))
    nm = g[g.columns[0]].astype(str).tolist()
    M = np.array(g[[c for c in g.columns[1:]]].to_numpy(float))
    sums = M.sum(axis=1)
    if np.abs(sums - 1).max() > 1e-6:
        bad = pd.DataFrame({tr("state", "الحالة"): nm, tr("row sum", "مجموع الصف"): sums})
        st.warning(tr("Every row must sum to 1 — these do not:",
                      "يجب أن يكون مجموع كل صف 1 — وهذه ليست كذلك:"))
        _table(_flat(bad[np.abs(sums - 1) > 1e-6]))
        if st.button(tr("Rescale each row to sum to 1", "أعِد قياس كل صف ليجمع إلى 1"),
                     key=f"{key}_fix"):
            M = M / sums[:, None]
            st.session_state[key] = pd.DataFrame(
                M, index=nm, columns=list(g.columns[1:])).reset_index(names=g.columns[0])
            st.rerun()
    return nm, M


def _mk_chain(guided):
    if guided:
        st.info(tr(
            "A Markov chain says only this: where the system goes next depends on where it is now and "
            "on nothing earlier. That one assumption is enough to answer where it ends up in the long "
            "run, and the answer is computed three independent ways here — the balance equations, the "
            "eigenvector, and the limit of the matrix powers — because agreement among three routes "
            "is what shows the number is the stationary distribution and not an artefact of one "
            "algorithm. How long the system takes to get there is reported beside it, since a steady "
            "state reached only after centuries is a fact with no forecasting value.",
            "سلسلة ماركوف تقول هذا وحده: إلى أين يذهب النظام تالياً يعتمد على موضعه الآن ولا شيء "
            "قبله. وهذا الافتراض وحده يكفي للإجابة عن أين ينتهي في المدى الطويل، والجواب محسوبٌ هنا "
            "بثلاث طرق مستقلة — معادلات التوازن، والمتجه الذاتي، وحدّ قوى المصفوفة — لأن اتفاق ثلاث "
            "طرق هو ما يُظهر أن الرقم هو التوزيع الثابت لا أثراً لخوارزمية واحدة. ويُعرض بجانبه كم "
            "يستغرق النظام للوصول، إذ إن حالةً مستقرة لا تُبلغ إلا بعد قرون حقيقةٌ بلا قيمة "
            "تنبؤية."))
    which = st.radio(tr("Example", "المثال"), ["weather", "orchard"], horizontal=True,
                     key="or_mk_c_ex",
                     format_func=lambda w: tr("rainfall seasons (settles)", "مواسم الأمطار (يستقر)")
                     if w == "weather" else tr("orchard condition (ends)", "حالة البستان (ينتهي)"))
    states0, P0 = smp.weather_chain_demo() if which == "weather" else smp.condition_chain_demo()
    try:
        nm, P = _mk_matrix("or_mk_c_m", states0, P0, guided)
        c = dym.chain(P, nm)
        cl = dym.classify(c)
        ss = dym.steady_state(c)
    except (ValueError, KeyError, np.linalg.LinAlgError) as ex_:
        st.error(str(ex_))
        return
    _table(_flat(cl["table"]))
    for n_ in cl["note"]:
        st.info(n_)
    st.markdown("**" + tr("Where it settles, computed three ways",
                          "إلى أين يستقر، محسوباً بثلاث طرق") + "**")
    _table(_flat(ss["table"]))
    c1, c2 = st.columns(2)
    c1.metric(tr("The three routes agree to", "تتفق الطرق الثلاث حتى"), f"{ss['agreement']:.1e}")
    c2.metric(tr("Steps to within 1% of it", "خطوات للوصول إلى 1% منه"),
              f"{ss['steps to 1% of the steady state']:,.1f}"
              if np.isfinite(ss["steps to 1% of the steady state"]) else "—")
    start = st.selectbox(tr("Start the forecast in", "ابدأ التنبؤ من"), nm, key="or_mk_c_s")
    steps = st.slider(tr("Periods ahead", "الفترات المقبلة"), 2, 60, 15, 1, key="or_mk_c_n")
    try:
        p0 = np.zeros(len(nm)); p0[nm.index(start)] = 1.0
        fc = dym.forecast(c, p0, steps=int(steps))
    except (ValueError, KeyError) as ex_:
        st.error(str(ex_))
        return
    _mk_chain_chart(fc, ss, nm)
    with st.expander(tr("The distribution period by period", "التوزيع فترةً بفترة")):
        _table(_flat(fc["table"]))
    for n_ in fc["note"]:
        st.caption(n_)
    note = " ".join(list(cl["note"]) + list(ss["note"]) + list(fc["note"]))
    _insight(note)
    rec = [c for c in ss["table"].columns if "recurrence" in str(c) or "العَود" in str(c)]
    meth, refs = _methodology("markov", module=gmr, tag="c", states=len(nm),
                              irreducible=bool(cl["irreducible"]), aperiodic=bool(cl["aperiodic"]),
                              period=int(cl["table"]["period"].max()), classes=len(cl["classes"]),
                              steady=list(ss["distribution"]), names=nm, spread=ss["agreement"],
                              mixing=ss["steps to 1% of the steady state"], steps=int(steps),
                              gap=fc["gap to the steady state"],
                              recurrence=(", ".join(
                                  f"{nm[i]} {v:,.3g}" for i, v in
                                  enumerate(ss["table"][rec[0]].to_numpy(float)))
                                  if rec else None))
    _code(gmr.code("markov"), "or_mk_c_code")
    _exports({tr("transition matrix", "مصفوفة الانتقال"): pd.DataFrame(P, index=nm, columns=nm),
              tr("classes", "الأصناف"): cl["table"],
              tr("steady state", "الحالة المستقرة"): ss["table"],
              tr("forecast", "التنبؤ"): fc["table"]},
             "markov_chain", "or_mk_c", meth, refs, note,
             tr("Markov chain", "سلسلة ماركوف"))


def _mk_chain_chart(fc, ss, nm):
    t = fc["table"]
    xs = t[t.columns[0]].to_numpy(float)
    fig = go.Figure()
    pi = np.asarray(ss["distribution"], float)
    for k, s in enumerate(nm):
        if s not in t.columns:
            continue
        fig.add_scatter(x=xs, y=t[s].to_numpy(float), mode="lines", name=str(s),
                        line=dict(color=PAL[k % len(PAL)], width=2.2))
        if np.isfinite(pi[k]):
            fig.add_hline(y=float(pi[k]), line_dash="dot", line_color=PAL[k % len(PAL)],
                          opacity=0.55)
    ch.style_academic(fig, tr("The distribution converging on its steady state — the dotted lines",
                              "التوزيع متقارباً إلى حالته المستقرة — الخطوط المنقطة"),
                      x_title=tr("period", "الفترة"), y_title=tr("probability", "الاحتمال"),
                      rtl=is_ar())
    _chart(fig, "or_mk_c_fig", "markov_convergence")


def _mk_absorb(guided):
    if guided:
        st.info(tr(
            "Some states cannot be left — a tree grubbed out, a loan written off, a patient "
            "discharged. When every path leads to one of them, absorption is certain and the useful "
            "questions are how long it takes and which ending it reaches. Both come from the "
            "fundamental matrix, the inverse of I − Q, whose entries count expected visits before "
            "absorption. The inverse is checked against the series I + Q + Q² + …, which is the same "
            "quantity summed the slow way and is where a sign slip would show.",
            "بعض الحالات لا تُترك — شجرةٌ اقتُلعت، أو دَينٌ أُعدم، أو مريضٌ خرج. وعندما تؤدي كل "
            "المسارات إلى إحداها يكون الامتصاص مؤكَّداً وتكون الأسئلة المفيدة كم يستغرق وأي نهايةٍ "
            "يبلغ. وكلاهما من المصفوفة الأساسية، معكوس I − Q، التي تعدّ عناصرها الزيارات المتوقعة "
            "قبل الامتصاص. ويُفحص المعكوس أمام المتسلسلة I + Q + Q² + …، وهي الكمية نفسها مجموعةً "
            "بالطريق البطيء، وهي موضع ظهور أي زلّة إشارة."))
    states0, P0 = smp.condition_chain_demo()
    try:
        nm, P = _mk_matrix("or_mk_a_m", states0, P0, guided)
        c = dym.chain(P, nm)
        cl = dym.classify(c)
    except (ValueError, KeyError, np.linalg.LinAlgError) as ex_:
        st.error(str(ex_))
        return
    if not cl["absorbing"]:
        st.warning(tr(
            "This chain has no absorbing state, so nothing is ever ended and the fundamental matrix "
            "does not apply. First-passage times still do — pick a target below.",
            "لا حالة ماصّة في هذه السلسلة، فلا شيء ينتهي ولا تنطبق المصفوفة الأساسية. أما أزمنة أول "
            "عبورٍ فتنطبق — اختر هدفاً أدناه."))
        ab = None
    else:
        try:
            ab = dym.absorbing_analysis(c)
        except (ValueError, KeyError, np.linalg.LinAlgError) as ex_:
            st.error(str(ex_))
            return
        _table(_flat(ab["table"]))
        c1, c2 = st.columns(2)
        c1.metric(tr("Absorbing states", "الحالات الماصّة"), str(len(ab["absorbing"])))
        c2.metric(tr("Inverse vs the series", "المعكوس أمام المتسلسلة"), f"{ab['series check']:.1e}")
        with st.expander(tr("The fundamental matrix N = (I − Q)⁻¹: expected visits before the end",
                            "المصفوفة الأساسية N = (I − Q)⁻¹: الزيارات المتوقعة قبل النهاية")):
            _table(_flat(ab["fundamental"]))
            st.caption(tr(
                f"The closed form and the summed series I + Q + Q² + … agree to "
                f"{ab['series check']:.2e}. The series converges because absorption is certain, so "
                "the agreement also confirms the transient block was identified correctly.",
                f"الصورة المغلقة والمتسلسلة المجموعة I + Q + Q² + … تتفقان حتى {ab['series check']:.2e}. "
                "وتتقارب المتسلسلة لأن الامتصاص مؤكَّد، فالاتفاق يؤكد أيضاً صحة تحديد الكتلة "
                "العابرة."))
        _mk_abs_chart(ab)
        for n_ in ab["note"]:
            st.info(n_)
    target = st.selectbox(tr("Expected time to first reach", "الزمن المتوقع لأول وصولٍ إلى"), nm,
                          key="or_mk_a_t")
    try:
        fp = dym.first_passage(c, target)
    except (ValueError, KeyError, np.linalg.LinAlgError) as ex_:
        st.error(str(ex_))
        return
    _table(_flat(fp["table"]))
    for n_ in fp["note"]:
        st.caption(n_)
    note = " ".join(list((ab or {}).get("note", [])) + list(fp["note"]))
    _insight(note)
    steps_txt = (", ".join(f"{s} {v:,.3g}" for s, v in
                           zip(ab["transient"], np.asarray(ab["expected steps"], float)))
                 if ab else None)
    prob_txt = None
    if ab is not None:
        B = np.atleast_2d(np.asarray(ab["probabilities"], float))
        prob_txt = "; ".join(
            f"{s}: " + ", ".join(f"{a} {100 * B[i, j]:.1f}%" for j, a in enumerate(ab["absorbing"]))
            for i, s in enumerate(ab["transient"]))
    meth, refs = _methodology("absorbing", module=gmr, tag="a",
                              absorbing=(ab["absorbing"] if ab else []),
                              transient=(len(ab["transient"]) if ab else len(nm)),
                              steps=steps_txt, probabilities=prob_txt,
                              series=(ab["series check"] if ab else 0.0), target=target)
    _code(gmr.code("absorbing"), "or_mk_a_code")
    sheets = {tr("transition matrix", "مصفوفة الانتقال"): pd.DataFrame(P, index=nm, columns=nm),
              tr("first passage", "أول عبور"): fp["table"]}
    if ab is not None:
        sheets[tr("absorption", "الامتصاص")] = ab["table"]
        sheets[tr("fundamental matrix", "المصفوفة الأساسية")] = ab["fundamental"]
    _exports(sheets, "absorbing_chain", "or_mk_a", meth, refs, note,
             tr("Absorption and first passage", "الامتصاص وأول عبور"))


def _mk_abs_chart(ab):
    t = ab["table"]
    steps = [c for c in t.columns if "expected steps" in str(c) or "الخطوات المتوقعة" in str(c)]
    if not steps:
        return
    lab = t[t.columns[0]].astype(str).tolist()
    fig = go.Figure()
    fig.add_bar(x=lab, y=t[steps[0]].to_numpy(float), marker_color=PAL[0],
                name=str(steps[0]))
    ends = [c for c in t.columns if str(c).startswith(("ends in", "ينتهي"))]
    for k, c in enumerate(ends):
        fig.add_scatter(x=lab, y=t[c].to_numpy(float) * float(t[steps[0]].max()), mode="markers",
                        name=str(c), yaxis="y2",
                        marker=dict(size=11, color=PAL[(k + 2) % len(PAL)], symbol="diamond"))
    if ends:
        fig.update_layout(yaxis2=dict(overlaying="y", side="right", range=[0, 1],
                                      title=tr("probability of that ending",
                                               "احتمال تلك النهاية")))
    ch.style_academic(fig, tr("How long until it ends, and where it ends, by starting state",
                              "كم حتى ينتهي وأين ينتهي، بحسب حالة البداية"),
                      x_title=tr("starting state", "حالة البداية"),
                      y_title=tr("expected periods", "الفترات المتوقعة"), rtl=is_ar())
    _chart(fig, "or_mk_a_fig", "absorption_times")


def _mk_mdp(guided):
    if guided:
        st.info(tr(
            "A Markov chain says what happens; a decision process asks what to do about it. Each "
            "state offers a choice, each choice has its own transition probabilities and its own "
            "reward, and the optimal policy satisfies Bellman's equation: the value of a state is the "
            "best immediate reward plus the discounted value of wherever that choice leads. Three "
            "methods solve it — value iteration, policy iteration and a linear programme — and all "
            "three are run, because their agreement is the only practical check that the discount "
            "factor, the reward convention and the transition indexing are all right.",
            "سلسلة ماركوف تقول ما يحدث؛ وعملية القرار تسأل ماذا نفعل حياله. فكل حالة تعرض خياراً، "
            "ولكل خيار احتمالات انتقاله ومكافأته، والسياسة المثلى تستوفي معادلة بِلمان: قيمة الحالة "
            "هي أفضل مكافأة فورية زائد القيمة المخصومة لحيث يؤدي ذلك الخيار. وثلاث طرق تحلّها — "
            "تكرار القيمة، وتكرار السياسة، والبرمجة الخطية — وتُشغَّل الثلاث جميعاً، لأن اتفاقها هو "
            "الفحص العملي الوحيد على صحة معامل الخصم وعُرف المكافأة وفهرسة الانتقالات."))
    states0, actions0, T0, R0 = smp.irrigation_mdp_demo()
    st.caption(tr("The states, and the actions available in each of them.",
                  "الحالات والإجراءات المتاحة في كل منها."))
    sx = st.text_input(tr("States", "الحالات"), value=", ".join(states0), key="or_mk_m_s")
    states = [x.strip() for x in str(sx).replace("،", ",").split(",") if x.strip()]
    ax = st.text_input(tr("Actions", "الإجراءات"), value=", ".join(actions0), key="or_mk_m_a")
    actions = [x.strip() for x in str(ax).replace("،", ",").split(",") if x.strip()]
    if len(states) < 2 or len(actions) < 2:
        st.info(tr("At least two states and two actions, or there is no decision to make.",
                   "حالتان وإجراءان على الأقل، وإلا فلا قرار يُتخذ."))
        return
    fresh = (states != states0 or actions != actions0)
    T, R = {}, {}
    tabs = st.tabs([str(a) for a in actions])
    ok = True
    for k, a in enumerate(actions):
        with tabs[k]:
            P0 = (np.array(T0[actions0[k]], float) if not fresh
                  else np.eye(len(states)))
            try:
                _nm, M = _mk_matrix(f"or_mk_m_t{k}", states, P0, guided)
            except (ValueError, KeyError, TypeError) as ex_:
                st.error(str(ex_)); ok = False; continue
            T[a] = M
            rv = (np.array(R0[actions0[k]], float) if not fresh else np.zeros(len(states)))
            rg = _grid(pd.DataFrame({tr("state", "الحالة"): states,
                                     tr("immediate reward", "المكافأة الفورية"): rv}),
                       f"or_mk_m_r{k}", height=40 + 36 * len(states))
            R[a] = rg[rg.columns[1]].to_numpy(float)
    if not ok:
        return
    g = st.slider(tr("Discount factor γ — how much the future counts",
                     "معامل الخصم γ — كم يُحسب المستقبل"), 0.50, 0.995, 0.95, 0.005,
                  key="or_mk_m_g")
    try:
        m = dym.mdp(T, R, discount=float(g), states=states, actions=actions)
    except (ValueError, KeyError, np.linalg.LinAlgError) as ex_:
        st.error(str(ex_))
        return
    _table(_flat(m["table"]))
    st.success(tr("Optimal policy: ", "السياسة المثلى: ")
               + ", ".join(f"{s} → {a}" for s, a in zip(states, m["policy"])))
    _mk_mdp_chart(m, states, actions, T, R, float(g))
    for n_ in m["note"]:
        st.info(n_)
    note = " ".join(m["note"])
    _insight(note)
    cols = [c for c in m["table"].columns if "policy iteration" in str(c) or "programme" in str(c)
            or "تكرار السياسة" in str(c) or "البرمجة" in str(c)]
    V = np.asarray(m["values"], float)
    spread = 0.0
    for c in cols:
        spread = max(spread, float(np.abs(m["table"][c].to_numpy(float) - V).max()))
    meth, refs = _methodology("mdp", module=gmr, tag="m", discount=float(g), states=len(states),
                              actions=len(actions),
                              policy={s: a for s, a in zip(states, m["policy"])},
                              value=float(V.max()), agree=spread < 1e-6, spread=spread,
                              methods=[tr("value iteration", "تكرار القيمة"),
                                       tr("policy iteration", "تكرار السياسة"),
                                       tr("the linear programme", "البرمجة الخطية")])
    _code(gmr.code("mdp"), "or_mk_m_code")
    _exports({tr("policy and values", "السياسة والقيم"): m["table"]}, "markov_decision",
             "or_mk_m", meth, refs, note, tr("Markov decision process", "عملية قرار ماركوف"))


def _mk_mdp_chart(m, states, actions, T, R, g):
    """The value of each state, and how the policy would change with patience."""
    fig = go.Figure()
    fig.add_bar(x=[str(s) for s in states], y=np.asarray(m["values"], float), marker_color=PAL[0],
                text=[str(a) for a in m["policy"]], textposition="outside",
                name=tr("value", "القيمة"))
    ch.style_academic(fig, tr("The value of being in each state, labelled with the action to take "
                              "there", "قيمة الوجود في كل حالة، موسومةً بالإجراء الذي يُتخذ فيها"),
                      x_title="", y_title=tr("discounted value", "القيمة المخصومة"), rtl=is_ar())
    _chart(fig, "or_mk_m_fig", "mdp_values")
    gs = np.round(np.linspace(0.55, 0.99, 12), 3)
    rows = []
    for gg in gs:
        try:
            r = dym.mdp(T, R, discount=float(gg), states=states, actions=actions, method="value")
            rows.append({tr("discount factor", "معامل الخصم"): float(gg),
                         **{str(s): str(a) for s, a in zip(states, r["policy"])}})
        except (ValueError, np.linalg.LinAlgError):
            continue
    if len(rows) < 3:
        return
    pt = pd.DataFrame(rows)
    changes = sum(int((pt[str(s)] != pt[str(s)].shift()).sum() > 1) for s in states)
    with st.expander(tr("Does the policy depend on how patient we are?",
                        "هل تعتمد السياسة على مقدار صبرنا؟")):
        _table(_flat(pt))
        st.caption(tr(
            f"The policy changes with γ in {changes} of the {len(states)} states. Where it does, the "
            "discount factor is not a technicality but a decision that has to be defended; where it "
            "does not, the policy is robust and the exact value of γ matters less.",
            f"تتغير السياسة مع γ في {changes} من {len(states)} حالة. وحيث تتغير لا يكون معامل الخصم "
            "تفصيلاً تقنياً بل قراراً يلزم الدفاع عنه؛ وحيث لا تتغير تكون السياسة صلبة وتقلّ أهمية "
            "القيمة الدقيقة لـ γ."))


# ==========================================================
# 14. dynamic and stochastic programming
# ==========================================================
def _dy_page(guided):
    sub = st.radio(tr("Step", "الخطوة"), ["dp", "repl", "stoch"], horizontal=True, key="or_dy_sub",
                   format_func=lambda s: {"dp": tr("🪜 Decisions in stages", "🪜 قرارات على مراحل"),
                                          "repl": tr("🔧 When to replace", "🔧 متى نُحِلّ"),
                                          "stoch": tr("🎲 Decide now, learn later",
                                                      "🎲 نقرر الآن ونعلم لاحقاً")}[s])
    {"dp": _dy_dp, "repl": _dy_repl, "stoch": _dy_stoch}[sub](guided)


def _dy_dp(guided):
    if guided:
        st.info(tr(
            "Dynamic programming breaks a decision into stages linked only by a state, and solves "
            "each stage once. The principle behind it is simple: whatever the first decision, the "
            "rest must be optimal for the situation it leaves. That is why the method needs no "
            "diminishing returns, no concavity and no smoothness — which is exactly where marginal "
            "reasoning and greedy rules fail. Both problems here are cross-checked against an "
            "independent method, because the recursion is exact by construction and so gives no "
            "warning when it has been stated wrongly.",
            "البرمجة الدينامية تفكّك القرار إلى مراحل لا يربطها إلا الحالة، وتحلّ كل مرحلة مرةً "
            "واحدة. والمبدأ وراءها بسيط: أيّاً كان القرار الأول فالباقي يجب أن يكون أمثلَ للموقف "
            "الذي يتركه. ولهذا لا تحتاج الطريقة تناقص عوائد ولا تقعّراً ولا نعومة — وهو بالضبط حيث "
            "يخفق الاستدلال الحدّي والقواعد الطامعة. والمسألتان هنا مفحوصتان أمام طريقةٍ مستقلة، لأن "
            "التكرار دقيق ببنائه فلا يُنبّه حين تُصاغ المسألة خطأً."))
    kind = st.radio(tr("Problem", "المسألة"), ["knapsack", "allocate"], horizontal=True,
                    key="or_dy_d_k",
                    format_func=lambda k: tr("🎒 Which projects fit the budget",
                                             "🎒 أي المشروعات يتسع لها المخصَّص")
                    if k == "knapsack" else tr("🧺 How to split a fixed resource",
                                               "🧺 كيف يُقسَم موردٌ ثابت"))
    if kind == "knapsack":
        base = pd.DataFrame({tr("item", "البند"): [tr("new well", "بئر جديد"),
                                                   tr("drip lines", "خطوط تنقيط"),
                                                   tr("storage shed", "مخزن"),
                                                   tr("tractor overhaul", "عمرة جرار"),
                                                   tr("windbreak", "مصدّ ريح")],
                             tr("value", "القيمة"): [60.0, 100.0, 120.0, 75.0, 40.0],
                             tr("weight", "الوزن"): [10.0, 20.0, 30.0, 18.0, 9.0]})
        g = _grid(base, "or_dy_d_m", height=230)
        cap = st.number_input(tr("Budget (same units as the weight)",
                                 "المخصَّص (بوحدات الوزن نفسها)"), value=50, min_value=1, step=1,
                              key="or_dy_d_c")
        try:
            r = dym.knapsack_dp(g[g.columns[1]].to_numpy(float), g[g.columns[2]].to_numpy(float),
                                int(cap), names=g[g.columns[0]].astype(str).tolist())
        except (ValueError, KeyError, TypeError) as ex_:
            st.error(str(ex_))
            return
        _table(_flat(r["table"]))
        c1, c2 = st.columns(2)
        c1.metric(tr("Best total value", "أفضل قيمة كلية"), f"{r['value']:,.6g}")
        c2.metric(tr("Branch and bound agrees?", "هل يتفق التفريع والتقييد؟"),
                  tr("yes", "نعم") if abs(float(r["integer programme value"]) - float(r["value"]))
                  < 1e-6 else tr("NO", "لا"))
        with st.expander(tr("The table the recursion fills in", "الجدول الذي يملؤه التكرار")):
            _table(_flat(r["dp table"]))
            st.caption(tr(
                "Each row adds one item; each column is a budget. An entry is the best achievable "
                "with the items so far and that much budget, which is why the table is filled once "
                "and read many times.",
                "كل صف يضيف بنداً؛ وكل عمود مخصَّص. والعنصر هو أفضل ما يُحقَّق بالبنود حتى الآن "
                "وبذلك المخصَّص، ولهذا يُملأ الجدول مرةً ويُقرأ مراراً."))
        _dy_knap_chart(r, int(cap))
        agrees = abs(float(r["integer programme value"]) - float(r["value"])) < 1e-6
        kw = dict(kind="knapsack", value=r["value"], chosen=r["chosen"], stages=len(g),
                  capacity=int(cap), agrees=agrees,
                  reference=tr("branch and bound", "branch and bound"))
        sheets = {tr("items", "البنود"): r["table"], tr("the DP table", "جدول البرمجة الدينامية"):
                  r["dp table"]}
        fname = "knapsack_dp"
    else:
        st.caption(tr(
            "The return from each activity at each level of resource. The second row is a threshold "
            "investment — a borehole that is useless half-dug — so its first two units look almost "
            "worthless and a marginal rule never starts it. The recursion funds it in full and gains "
            "20 against the 15 that spreading the resource earns.",
            "العائد من كل نشاط عند كل مستوى من المورد. والصف الثاني استثمارٌ ذو عتبة — بئرٌ لا نفع "
            "فيه نصف محفور — فتبدو وحدتاه الأولى والثانية بلا قيمة تقريباً ولا تبدؤه قاعدةٌ حدّية "
            "أبداً. والتكرار يموّله كاملاً فيكسب 20 في مقابل 15 يكسبها توزيع المورد."))
        base = pd.DataFrame({tr("activity", "النشاط"): [tr("wheat", "قمح"),
                                                        tr("a borehole", "بئر"),
                                                        tr("fodder", "أعلاف")],
                             "0": [0.0, 0.0, 0.0], "1": [5.0, 1.0, 6.0],
                             "2": [9.0, 3.0, 8.0], "3": [12.0, 20.0, 9.0]})
        g = _grid(base, "or_dy_d_a", height=180)
        tot = st.slider(tr("Units to allocate", "الوحدات المخصَّصة"), 1,
                        max(1, len(g.columns) - 2), max(1, len(g.columns) - 2), 1, key="or_dy_d_t")
        try:
            ret = g[[c for c in g.columns[1:]]].to_numpy(float)
            r = dym.allocate(ret, int(tot), names=g[g.columns[0]].astype(str).tolist())
        except (ValueError, KeyError, TypeError, IndexError) as ex_:
            st.error(str(ex_))
            return
        _table(_flat(r["table"]))
        c1, c2 = st.columns(2)
        c1.metric(tr("Best total return", "أفضل عائد كلي"), f"{r['value']:,.6g}")
        c2.metric(tr("Enumeration agrees?", "هل يتفق التعداد؟"),
                  tr("yes", "نعم") if abs(float(r["brute force"]) - float(r["value"])) < 1e-9
                  else tr("NO", "لا"))
        with st.expander(tr("Stage by stage: the best from each amount still available",
                            "مرحلةً بمرحلة: الأفضل من كل مقدارٍ ما زال متاحاً")):
            _table(_flat(r["stages"]))
        _dy_alloc_chart(r, g)
        kw = dict(kind="allocation", value=r["value"], stages=len(g),
                  agrees=abs(float(r["brute force"]) - float(r["value"])) < 1e-9,
                  reference=tr("enumeration", "enumeration"),
                  chosen=[f"{n} {int(v)}" for n, v in
                          zip(g[g.columns[0]].astype(str), np.asarray(r["allocation"]).ravel())])
        sheets = {tr("allocation", "التخصيص"): r["table"], tr("stages", "المراحل"): r["stages"]}
        fname = "allocation_dp"
    for n_ in r["note"]:
        st.info(n_)
    note = " ".join(r["note"])
    _insight(note)
    meth, refs = _methodology("dp", module=gmr, tag="d", **kw)
    _code(gmr.code("dp"), "or_dy_d_code")
    _exports(sheets, fname, "or_dy_d", meth, refs, note,
             tr("Dynamic programming", "البرمجة الدينامية"))


def _dy_knap_chart(r, cap):
    """The value curve against the budget, which is what the DP table gives away for free."""
    tab = r["dp table"]
    num = [c for c in tab.columns if str(c).strip().replace(".", "").isdigit()]
    if not num:
        return
    last = tab.iloc[-1]
    xs = [float(c) for c in num]
    ys = [float(last[c]) for c in num]
    fig = go.Figure()
    fig.add_scatter(x=xs, y=ys, mode="lines", name=tr("best value attainable", "أفضل قيمة ممكنة"),
                    line=dict(color=PAL[0], width=2.4), fill="tozeroy")
    fig.add_vline(x=cap, line_dash="dash", line_color="#c0392b",
                  annotation_text=tr("your budget", "مخصَّصك"))
    ch.style_academic(fig, tr("Every budget was solved on the way to yours — the steps are where one "
                              "more item becomes affordable",
                              "كل مخصَّصٍ حُلّ في الطريق إلى مخصَّصك — والدرجات حيث يصير بندٌ آخر في "
                              "المتناول"),
                      x_title=tr("budget", "المخصَّص"), y_title=tr("best value", "أفضل قيمة"),
                      rtl=is_ar())
    _chart(fig, "or_dy_k_fig", "knapsack_value_curve")


def _dy_alloc_chart(r, g):
    names = g[g.columns[0]].astype(str).tolist()
    lv = [c for c in g.columns[1:]]
    fig = go.Figure()
    for k, nm in enumerate(names):
        fig.add_scatter(x=[float(c) for c in lv], y=g.iloc[k][lv].to_numpy(float), mode="lines+markers",
                        name=nm, line=dict(color=PAL[k % len(PAL)], width=2))
    alloc = np.asarray(r["allocation"]).ravel()
    for k, nm in enumerate(names):
        if k < alloc.size and int(alloc[k]) < len(lv):
            fig.add_scatter(x=[float(lv[int(alloc[k])])],
                            y=[float(g.iloc[k][lv[int(alloc[k])]])], mode="markers",
                            name=tr(f"{nm}: chosen", f"{nm}: المختار"), showlegend=False,
                            marker=dict(size=13, color=PAL[k % len(PAL)], symbol="star",
                                        line=dict(color="#111", width=1)))
    ch.style_academic(fig, tr("The return curves, with the chosen level starred — a curve that bends "
                              "upward is what defeats marginal analysis",
                              "منحنيات العائد والمستوى المختار معلَّماً بنجمة — والمنحنى المنعطف "
                              "صعوداً هو ما يهزم التحليل الحدّي"),
                      x_title=tr("units allotted", "الوحدات المخصَّصة"),
                      y_title=tr("return", "العائد"), rtl=is_ar())
    _chart(fig, "or_dy_a_fig", "allocation_returns")


def _dy_repl(guided):
    if guided:
        st.info(tr(
            "Running costs climb with age and resale value falls, so neither figure on its own says "
            "when to replace. The recursion works backwards from the end of the planning horizon: at "
            "each year, keeping the machine costs this year's running cost plus the best cost from "
            "next year onward, while replacing it costs the new machine less the salvage plus the best "
            "cost from a fresh start. One warning comes with the answer — the model is not charged for "
            "the machine's condition at the end of the horizon, so it has no reason to replace late. "
            "The early decisions are the reliable ones.",
            "كلف التشغيل ترتفع بالعمر وقيمة البيع تنخفض، فلا يقول أيُّ الرقمين منفرداً متى نُحِلّ. "
            "والتكرار يعمل خلفياً من نهاية أفق التخطيط: فعند كل سنة يكلّف إبقاء الآلة كلفة تشغيل هذه "
            "السنة زائد أفضل كلفةٍ من السنة التالية فصاعداً، ويكلّف إحلالها الآلةَ الجديدة ناقص "
            "النفاية زائد أفضل كلفةٍ من بدايةٍ جديدة. ويأتي مع الجواب تحذيرٌ واحد — فالنموذج لا "
            "يُحاسَب على حالة الآلة في نهاية الأفق، فليس له سبب للإحلال متأخراً. والقرارات المبكرة هي "
            "الموثوقة."))
    cost0, run0, sal0 = smp.pump_replacement_demo()
    cn = st.number_input(tr("Cost of a new machine", "كلفة آلة جديدة"), value=float(cost0),
                         min_value=0.0, step=1000.0, key="or_dy_r_c")
    g = _grid(pd.DataFrame({tr("age (years)", "العمر (سنوات)"): list(range(1, len(run0) + 1)),
                            tr("running cost that year", "كلفة التشغيل تلك السنة"): run0,
                            tr("salvage value at that age", "قيمة النفاية عند ذلك العمر"): sal0}),
              "or_dy_r_m", height=40 + 36 * len(run0))
    c1, c2 = st.columns(2)
    hz = c1.slider(tr("Planning horizon (years)", "أفق التخطيط (سنوات)"), 2, len(run0), len(run0), 1,
                   key="or_dy_r_h")
    rate = c2.number_input(tr("Discount rate (0 for undiscounted)", "سعر الخصم (0 لغير المخصوم)"),
                           value=0.0, min_value=0.0, max_value=0.5, step=0.01, key="or_dy_r_d")
    disc = 1.0 / (1.0 + float(rate)) if rate > 0 else 1.0
    try:
        r = dym.replacement(float(cn), g[g.columns[1]].to_numpy(float),
                            g[g.columns[2]].to_numpy(float), horizon=int(hz), discount=float(disc))
    except (ValueError, KeyError, TypeError, IndexError) as ex_:
        st.error(str(ex_))
        return
    st.metric(tr("Least total cost over the horizon", "أقلّ كلفة كلية على الأفق"),
              f"{r['cost']:,.2f}")
    _table(_flat(r["table"]))
    with st.expander(tr("The whole policy: what to do at every year and age",
                        "السياسة كلها: ماذا نفعل في كل سنة وعند كل عمر")):
        _table(_flat(r["policy"].reset_index(names=tr("year", "السنة"))))
        st.caption(tr(
            "Read the last years with care: the horizon ends there and the model is not charged for "
            "what condition the machine is left in, so it never replaces late. A rolling horizon or a "
            "terminal value removes the distortion.",
            "اقرأ السنوات الأخيرة بحذر: فالأفق ينتهي عندها ولا يُحاسَب النموذج على الحالة التي "
            "تُترَك عليها الآلة، فلا يُحِلّ متأخراً أبداً. ويُزيل الأفق المتدحرج أو القيمة الطرفية "
            "هذا التحريف."))
    _dy_repl_chart(g, float(cn))
    for n_ in r["note"]:
        st.info(n_)
    note = " ".join(r["note"])
    _insight(note)
    dec = r["table"]["decision"].astype(str) if "decision" in r["table"].columns else pd.Series([])
    first = next((i + 1 for i, d in enumerate(dec) if "replace" in d or "إحلال" in d), None)
    meth, refs = _methodology("replacement", module=gmr, tag="r", cost=r["cost"],
                              horizon=int(hz), discount=float(disc), age=first,
                              policy={str(i + 1): str(d) for i, d in enumerate(dec)})
    _code(gmr.code("replacement"), "or_dy_r_code")
    _exports({tr("schedule", "الجدول"): r["table"],
              tr("policy", "السياسة"): r["policy"],
              tr("costs", "الكلف"): g},
             "replacement", "or_dy_r", meth, refs, note,
             tr("Equipment replacement", "إحلال المعدات"))


def _dy_repl_chart(g, cost_new):
    """The two curves whose crossing region is the economic life."""
    ages = g[g.columns[0]].to_numpy(float)
    run = g[g.columns[1]].to_numpy(float)
    sal = g[g.columns[2]].to_numpy(float)
    cum = np.cumsum(run)
    avg = (cost_new - sal + cum) / np.maximum(ages, 1e-9)
    fig = go.Figure()
    fig.add_scatter(x=ages, y=run, mode="lines+markers", name=tr("running cost that year",
                                                                 "كلفة التشغيل تلك السنة"),
                    line=dict(color=PAL[0], width=2))
    fig.add_scatter(x=ages, y=avg, mode="lines+markers",
                    name=tr("average cost a year if kept this long",
                            "الكلفة السنوية المتوسطة إن أُبقيت هذه المدة"),
                    line=dict(color="#c0392b", width=2.6))
    k = int(np.argmin(avg))
    fig.add_scatter(x=[ages[k]], y=[avg[k]], mode="markers",
                    name=tr("lowest average cost", "أقلّ كلفة متوسطة"),
                    marker=dict(size=13, color="#c0392b", symbol="star"))
    ch.style_academic(fig, tr("The economic life is where the average annual cost bottoms out — "
                              "replacing earlier wastes the machine, later wastes money on repairs",
                              "العمر الاقتصادي حيث تبلغ الكلفة السنوية المتوسطة أدناها — فالإحلال "
                              "أبكر يُهدر الآلة وأمتع يُهدر المال على الإصلاح"),
                      x_title=tr("age (years)", "العمر (سنوات)"),
                      y_title=tr("cost", "الكلفة"), rtl=is_ar())
    _chart(fig, "or_dy_r_fig", "replacement_curves")


def _dy_stoch(guided):
    if guided:
        st.info(tr(
            "Some decisions cannot wait for the uncertainty to resolve — what to plant, how much land "
            "to prepare — while others can be taken once it has: how much to sell, how much to buy "
            "in. A two-stage programme respects that order. It is solved exactly, as one large "
            "programme carrying a copy of the second stage for each scenario, with no approximation "
            "of the uncertainty. Two numbers come out of it and both are reported: what a perfect "
            "forecast would be worth, and what this model is worth against the far commoner practice "
            "of planning at the average season. If the second number is near zero the stochastic "
            "model was not needed, and the page says so.",
            "بعض القرارات لا تنتظر انحلال عدم اليقين — ماذا نزرع وكم أرضاً نهيّئ — وبعضها يُتخذ بعد "
            "انحلاله: كم نبيع وكم نشتري. والبرمجة ذات المرحلتين تحترم هذا الترتيب. وتُحلّ بالضبط، "
            "كبرمجةٍ واحدة كبيرة تحمل نسخةً من المرحلة الثانية لكل سيناريو، بلا أي تقريب لعدم "
            "اليقين. ويخرج منها رقمان ويُعرضان كلاهما: ما يستحقه تنبؤٌ تامّ، وما يستحقه هذا النموذج "
            "في مقابل الممارسة الأشيع كثيراً: التخطيط عند الموسم المتوسط. وإن كان الرقم الثاني قريباً "
            "من الصفر فالنموذج الاحتمالي لم يكن لازماً، وتقول الصفحة ذلك."))
    spec = smp.crop_scenarios_demo()
    land = st.number_input(tr("Total land available", "إجمالي الأرض المتاحة"),
                           value=float(spec["b1"][0]), min_value=1.0, step=10.0, key="or_dy_s_l")
    cg = _grid(pd.DataFrame({tr("crop", "المحصول"): spec["names1"],
                             tr("cost per unit of land", "الكلفة لوحدة الأرض"):
                                 [-float(v) for v in spec["c1"]]}),
               "or_dy_s_c", height=160)
    st.caption(tr(
        "The scenarios and how likely each is. The probabilities must sum to 1 — anything else is a "
        "specification error rather than a rounding matter.",
        "السيناريوهات واحتمال كلٍّ منها. ويجب أن تجمع الاحتمالات إلى 1 — وما دون ذلك خطأ صياغة لا "
        "مسألة تقريب."))
    sg = _grid(pd.DataFrame({tr("scenario", "السيناريو"): [s["name"] for s in spec["scenarios"]],
                             tr("probability", "الاحتمال"):
                                 [s["probability"] for s in spec["scenarios"]],
                             tr("yield multiplier", "مُضاعِف الغلّة"): [1.2, 1.0, 0.8]}),
               "or_dy_s_s", height=160)
    try:
        probs = sg[sg.columns[1]].to_numpy(float)
        mults = sg[sg.columns[2]].to_numpy(float)
        if abs(probs.sum() - 1) > 1e-6:
            st.error(tr(f"The probabilities sum to {probs.sum():.6g}, not 1.",
                        f"تجمع الاحتمالات إلى {probs.sum():.6g} لا 1."))
            return
        # the yield multiplier scales the technology matrix, so a row can be edited, added or
        # removed and the scenario is rebuilt from the multiplier rather than patched
        tmpl = spec["scenarios"][0]
        unit = np.array(tmpl["A2"], float) / 1.2          # the template is the 1.2 scenario
        scen = [{**tmpl, "name": str(sg.iloc[i, 0]), "probability": float(probs[i]),
                 "A2": unit * float(mults[i])} for i in range(len(sg))]
        r = dym.two_stage(c1=[-float(v) for v in cg[cg.columns[1]].to_numpy(float)],
                          A1=spec["A1"], b1=[float(land)], rel1=spec["rel1"],
                          scenarios=scen, names1=cg[cg.columns[0]].astype(str).tolist(),
                          names2=spec["names2"], sense="max")
    except (ValueError, KeyError, TypeError, IndexError, np.linalg.LinAlgError) as ex_:
        st.error(str(ex_))
        return
    c1, c2, c3 = st.columns(3)
    c1.metric(tr("Expected value of this plan", "القيمة المتوقعة لهذه الخطة"), f"{r['value']:,.0f}")
    c2.metric(tr("EVPI — worth of a perfect forecast", "EVPI — قيمة تنبؤٍ تام"),
              f"{r['EVPI']:,.0f}")
    c3.metric(tr("VSS — worth of this model", "VSS — قيمة هذا النموذج"),
              f"{r['VSS']:,.0f}" if np.isfinite(r["VSS"]) else "—")
    _table(_flat(r["summary"]))
    st.markdown("**" + tr("The plan, beside the plan an average season would suggest",
                          "الخطة بجانب ما يوصي به موسمٌ متوسط") + "**")
    _table(_flat(r["table"]))
    _dy_stoch_chart(r)
    with st.expander(tr("What the second stage does in each scenario",
                        "ما تفعله المرحلة الثانية في كل سيناريو")):
        _table(_flat(r["recourse"]))
        st.caption(tr(
            "This is the recourse: the adjustment made once the season is known. It is why the "
            "first-stage plan need not be optimal for any single scenario.",
            "هذا هو التعويض: التكيّف الذي يُجرى بعد معرفة الموسم. وهو سبب عدم لزوم أن تكون خطة "
            "المرحلة الأولى مثلى لأي سيناريو منفرد."))
    with st.expander(tr("Each scenario solved as though it were certain",
                        "كل سيناريو محلولاً كأنه مؤكَّد")):
        _table(_flat(r["scenarios"]))
        st.caption(tr(
            "Averaging these gives the wait-and-see value, which no plan can attain — the difference "
            "from the recourse value is exactly EVPI.",
            "متوسط هذه يعطي قيمة الانتظار والرؤية التي لا تبلغها أي خطة — والفرق عن قيمة التعويض هو "
            "EVPI بالضبط."))
    for n_ in r["note"]:
        st.info(n_)
    note = " ".join(r["note"])
    _insight(note)
    meth, refs = _methodology("stochastic", module=gmr, tag="s", value=r["value"],
                              wait=r["wait and see"], eev=r["EEV"], evpi=r["EVPI"], vss=r["VSS"],
                              scenarios=len(scen),
                              differs=bool(np.abs(np.asarray(r["first stage"], float)
                                                  - np.asarray(r["mean value plan"],
                                                               float)).max() > 1e-6),
                              first=list(r["first stage"]),
                              names=cg[cg.columns[0]].astype(str).tolist())
    _code(gmr.code("stochastic"), "or_dy_s_code")
    _exports({tr("summary", "الموجز"): r["summary"], tr("the plan", "الخطة"): r["table"],
              tr("recourse", "التعويض"): r["recourse"],
              tr("scenarios", "السيناريوهات"): r["scenarios"]},
             "two_stage_stochastic", "or_dy_s", meth, refs, note,
             tr("Two-stage stochastic programme", "برمجة احتمالية ذات مرحلتين"))


def _dy_stoch_chart(r):
    s = r["summary"]
    lab = s[s.columns[0]].astype(str).tolist()[:3]
    val = s[s.columns[1]].to_numpy(float)[:3]
    fig = go.Figure()
    fig.add_bar(x=lab, y=val, marker_color=[PAL[0], "#7f8c8d", PAL[2]][:len(lab)],
                text=[f"{v:,.0f}" for v in val], textposition="outside")
    if len(val) >= 2 and np.isfinite(val[1]):
        fig.add_hline(y=float(val[1]), line_dash="dot", line_color="#7f8c8d",
                      annotation_text=tr("unattainable: needs a perfect forecast",
                                         "غير قابل للبلوغ: يحتاج تنبؤاً تاماً"))
    ch.style_academic(fig, tr("The gap above is EVPI, the gap below is VSS — the two numbers that say "
                              "whether the model earned its keep",
                              "الفجوة أعلى هي EVPI والفجوة أسفل هي VSS — الرقمان اللذان يقولان هل "
                              "استحق النموذج أجره"),
                      x_title="", y_title=tr("expected value", "القيمة المتوقعة"), rtl=is_ar())
    _chart(fig, "or_dy_s_fig", "stochastic_bounds")


# ==========================================================
# 15. efficiency and performance measurement
# ==========================================================
def _ef_page(guided):
    sub = st.radio(tr("Step", "الخطوة"),
                   ["scores", "scale", "rank", "econ", "prod", "infer", "struct"],
                   horizontal=True, key="or_ef_sub",
                   format_func=lambda s: {
                       "scores": tr("📊 Who is efficient", "📊 من الكفؤ"),
                       "scale": tr("📏 Is it the right size", "📏 هل الحجم صحيح"),
                       "rank": tr("🏅 Ranking them", "🏅 ترتيبهم"),
                       "econ": tr("💰 Prices & pollution", "💰 الأسعار والتلوث"),
                       "prod": tr("📈 Over time", "📈 عبر الزمن"),
                       "infer": tr("🎯 How sure are we", "🎯 كم نحن واثقون"),
                       "struct": tr("🔍 Inside & beyond", "🔍 الداخل وما بعده")}[s])
    {"scores": _ef_scores, "scale": _ef_scale, "rank": _ef_rank, "econ": _ef_econ,
     "prod": _ef_prod, "infer": _ef_infer, "struct": _ef_struct}[sub](guided)


def _ef_data(key: str, demo_fn, caption=None):
    """The shared input grid: one row per unit, columns picked as inputs and outputs."""
    df0 = demo_fn()
    g = _grid(df0, key, label=caption, height=min(420, 40 + 32 * len(df0)))
    num = [c for c in g.columns if pd.api.types.is_numeric_dtype(g[c])]
    txt = [c for c in g.columns if c not in num]
    return g, num, txt


def _ef_pick(g, num, txt, key, default_in=3, default_out=2):
    c1, c2, c3 = st.columns([1, 2, 2])
    unit = c1.selectbox(tr("Unit name", "اسم الوحدة"), txt or [None], key=f"{key}_u")
    ins = c2.multiselect(tr("Inputs (what is used)", "المدخلات (ما يُستخدم)"), num,
                         default=num[:default_in], key=f"{key}_i")
    outs = c3.multiselect(tr("Outputs (what is produced)", "المخرجات (ما يُنتَج)"),
                          [c for c in num if c not in ins],
                          default=[c for c in num if c not in ins][:default_out], key=f"{key}_o")
    return unit, ins, outs


def _ef_guard(ins, outs, n):
    if not ins or not outs:
        st.info(tr("Pick at least one input and one output.",
                   "اختر مُدخَلاً واحداً ومُخرَجاً واحداً على الأقل."))
        return False
    if n < 3:
        st.info(tr("At least three units are needed to compare.",
                   "تلزم ثلاث وحدات على الأقل للمقارنة."))
        return False
    return True


def _ef_scores(guided):
    if guided:
        st.info(tr(
            "Efficiency here is relative, and that is the whole idea. Each unit is compared with "
            "every combination of the others; if none of them can produce as much with less, it is "
            "on the frontier and scores 1. That is a statement about this sample and nothing more — "
            "a score of 1 means nobody here is doing better, not that the unit could not improve. "
            "The second phase matters just as much: a unit can score 1 and still be wasting one "
            "particular input, because a radial measure moves all inputs together. Those units are "
            "marked separately rather than being reported as efficient.",
            "الكفاءة هنا نسبية، وتلك هي الفكرة كلها. فتُقارن كل وحدة بكل توليفةٍ من الأخريات؛ فإن "
            "لم تستطع أيٌّ منها إنتاج القدر نفسه بأقل كانت على الحدّ ودرجتها 1. وهذا قولٌ عن هذه "
            "العينة لا أكثر — فالدرجة 1 تعني أن لا أحد هنا أفضل، لا أن الوحدة بلغت أقصاها. "
            "والمرحلة الثانية لا تقلّ أهمية: فقد تبلغ وحدةٌ الدرجة 1 وهي تُهدر مُدخَلاً بعينه، لأن "
            "القياس الشعاعي يحرّك المدخلات كلها معاً. وتُعلَّم تلك الوحدات على حدة بدل عرضها "
            "كفؤة."))
    g, num, txt = _ef_data("or_ef_m", smp.dea_farms_demo,
                           tr("One row per unit. Inputs are what it uses, outputs what it produces.",
                              "صفٌّ لكل وحدة. المدخلات ما تستخدمه والمخرجات ما تنتجه."))
    unit, ins, outs = _ef_pick(g, num, txt, "or_ef_s")
    if not _ef_guard(ins, outs, len(g)):
        return
    c1, c2 = st.columns(2)
    rts = c1.selectbox(tr("Returns to scale", "عوائد الحجم"), ["vrs", "crs"], key="or_ef_s_r",
                       format_func=lambda r: tr("variable — compare like with like",
                                                "متغيرة — قارن الشبيه بالشبيه") if r == "vrs"
                       else tr("constant — compare with the best ratio at any size",
                               "ثابتة — قارن بأفضل نسبة عند أي حجم"))
    orient = c2.selectbox(tr("Orientation", "التوجيه"), ["input", "output"], key="or_ef_s_orient",
                          format_func=lambda o: tr("cut the inputs, hold the output",
                                                   "خفّض المدخلات وثبّت المُخرَج") if o == "input"
                          else tr("raise the output, hold the inputs",
                                  "ارفع المُخرَج وثبّت المدخلات"))
    try:
        e = dea.efficiency(g, ins, outs, unit=unit, rts=rts, orientation=orient)
    except (ValueError, KeyError, TypeError, np.linalg.LinAlgError) as ex_:
        st.error(str(ex_))
        return
    t = e["table"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(tr("Fully efficient", "كفؤة تماماً"), f"{e['efficient']} / {len(t)}")
    m2.metric(tr("Mean score", "متوسط الدرجة"), f"{e['mean']:.4f}")
    m3.metric(tr("Weakly efficient only", "كفؤة ضعيفاً فقط"),
              str(int(t["weakly efficient only"].sum())))
    m4.metric(tr("Lowest", "الأدنى"), f"{t['efficiency'].min():.4f}")
    _table(_flat(t))
    _ef_score_chart(t, e)
    with st.expander(tr("Targets: where each unit would have to be",
                        "القيم المستهدفة: أين ينبغي أن تكون كل وحدة")):
        _table(_flat(e["targets"]))
    if e["multiplier"] is not None:
        with st.expander(tr("The weights each unit chose for itself",
                            "الأوزان التي اختارتها كل وحدة لنفسها")):
            mw = pd.DataFrame({"DMU": e["data"].names})
            for j, nm in enumerate(e["data"].input_names):
                mw[f"weight on {nm}"] = e["multiplier"]["input weights"][:, j]
            for k, nm in enumerate(e["data"].output_names):
                mw[f"weight on {nm}"] = e["multiplier"]["output weights"][:, k]
            _table(_flat(mw))
            st.caption(tr(
                "A zero weight means the unit reached its score by having the model disregard that "
                "variable. DEA allows it by design, and it is the usual reason a weak unit looks "
                "strong.",
                "الوزن الصفري يعني أن الوحدة بلغت درجتها بإهمال النموذج لذلك المتغير. والتحليل "
                "يُجيز ذلك بتصميمه، وهو السبب المعتاد في ظهور وحدةٍ ضعيفة قوية."))
    for n_ in e["note"]:
        st.info(n_)
    note = " ".join(e["note"])
    _insight(note)
    mult = e["multiplier"]
    meth, refs = _methodology("radial", module=dear, tag="s", n=len(t), m=len(ins), s=len(outs),
                              rts=rts, orientation=orient, efficient=e["efficient"],
                              weak=int(t["weakly efficient only"].sum()), mean=e["mean"],
                              enough=e["discrimination"]["enough"],
                              need=e["discrimination"]["rule of thumb (Cooper)"],
                              dual_gap=(None if mult is None else
                                        float(np.nanmax(np.abs(mult["score"] - t["efficiency"])))),
                              zero_weights=(0 if mult is None else int(
                                  ((mult["input weights"] < 1e-9).any(axis=1)
                                   | (mult["output weights"] < 1e-9).any(axis=1)).sum())))
    _code(dear.code("radial"), "or_ef_s_code")
    _exports({tr("efficiency", "الكفاءة"): t, tr("targets", "القيم المستهدفة"): e["targets"],
              tr("data", "البيانات"): g},
             "dea_efficiency", "or_ef_s", meth, refs, note,
             tr("Data envelopment analysis", "تحليل مغلف البيانات"))


def _ef_score_chart(t, e):
    o = t.sort_values("efficiency")
    colour = np.where(o["efficient"], PAL[0],
                      np.where(o["weakly efficient only"], "#e8a33d", "#9fb3c8"))
    fig = go.Figure()
    fig.add_bar(y=o["DMU"].astype(str), x=o["efficiency"].to_numpy(float), orientation="h",
                marker_color=list(colour), name=tr("efficiency", "الكفاءة"))
    fig.add_vline(x=1.0, line_dash="dash", line_color="#333")
    ch.style_academic(fig, tr("Blue is fully efficient, amber reaches 1 but still carries slack, "
                              "grey is below the frontier",
                              "الأزرق كفؤ تماماً، والكهرماني يبلغ 1 ومعه فائض، والرمادي دون الحدّ"),
                      x_title=tr("efficiency", "الكفاءة"), y_title="", rtl=is_ar())
    _chart(fig, "or_ef_s_fig", "dea_scores")
    peers = e["radial"]["lambda"] > 1e-6
    counts = peers.sum(axis=0)
    if counts.max() > 0:
        top = pd.DataFrame({"DMU": e["data"].names,
                            tr("times used as a benchmark", "مرات استخدامها مرجعاً"): counts})
        top = top[top.iloc[:, 1] > 0].sort_values(top.columns[1], ascending=False)
        with st.expander(tr("Which units others are measured against",
                            "الوحدات التي تُقاس عليها الأخريات")):
            _table(_flat(top))
            st.caption(tr(
                "A unit that serves as a benchmark for many others is a robust frontier point. One "
                "that is efficient but benchmarks nobody is efficient by being unusual, and makes "
                "a poor target to set for anyone.",
                "الوحدة التي تصلح مرجعاً لكثيرين نقطةُ حدٍّ متينة. والتي تكون كفؤة ولا تصلح مرجعاً "
                "لأحد كفؤةٌ بغرابتها، ولا تصلح هدفاً يُوضع لأحد."))


def _ef_scale(guided):
    if guided:
        st.info(tr(
            "A unit can be run impeccably and still be the wrong size. Comparing it with units of "
            "a similar size gives pure technical efficiency — how well it is managed. Comparing it "
            "with the best ratio at any size gives overall technical efficiency. The ratio of the "
            "two is scale efficiency, and the split decides what advice is even possible: a "
            "two-feddan holding facing increasing returns does not need better management, it "
            "needs more land, and land is not something management can supply.",
            "قد تُدار الوحدة إدارةً لا تُعاب وتبقى في الحجم الخطأ. فمقارنتها بوحداتٍ قريبةٍ منها "
            "حجماً تعطي الكفاءة الفنية الخالصة — أي جودة الإدارة. ومقارنتها بأفضل نسبةٍ عند أي حجم "
            "تعطي الكفاءة الفنية الإجمالية. ونسبة الاثنتين هي كفاءة الحجم، والتفريق يحدّد أي "
            "مشورةٍ ممكنة أصلاً: فحيازةٌ من فدّانين تواجه عوائد متزايدة لا تحتاج إدارةً أفضل بل "
            "أرضاً أكثر، والأرض ليست مما تُوفّره الإدارة."))
    g, num, txt = _ef_data("or_ef_m", smp.dea_farms_demo)
    unit, ins, outs = _ef_pick(g, num, txt, "or_ef_c")
    if not _ef_guard(ins, outs, len(g)):
        return
    orient = st.selectbox(tr("Orientation", "التوجيه"), ["input", "output"], key="or_ef_c_orient")
    try:
        r = dea.scale(g, ins, outs, unit=unit, orientation=orient)
    except (ValueError, KeyError, np.linalg.LinAlgError) as ex_:
        st.error(str(ex_))
        return
    t = r["table"]
    kinds = t["returns to scale"].value_counts()
    m1, m2, m3 = st.columns(3)
    m1.metric(tr("Mean technical efficiency", "متوسط الكفاءة الفنية"),
              f"{t['technical efficiency (CRS)'].mean():.4f}")
    m2.metric(tr("Mean pure technical", "متوسط الفنية الخالصة"),
              f"{t['pure technical efficiency (VRS)'].mean():.4f}")
    m3.metric(tr("Mean scale efficiency", "متوسط كفاءة الحجم"), f"{r['mean scale efficiency']:.4f}")
    _table(_flat(t))
    _ef_scale_chart(t, g, ins)
    for n_ in r["note"]:
        st.info(n_)
    note = " ".join(r["note"])
    _insight(note)
    meth, refs = _methodology("scale", module=dear, tag="c",
                              mean_crs=float(t["technical efficiency (CRS)"].mean()),
                              mean_vrs=float(t["pure technical efficiency (VRS)"].mean()),
                              mean_se=r["mean scale efficiency"],
                              irs=int(kinds.get("increasing (too small)", 0)),
                              drs=int(kinds.get("decreasing (too large)", 0)),
                              crs_n=int(kinds.get("constant (at the best scale)", 0)))
    _code(dear.code("scale"), "or_ef_c_code")
    _exports({tr("scale", "الحجم"): t}, "dea_scale", "or_ef_c", meth, refs, note,
             tr("Scale efficiency", "كفاءة الحجم"))


def _ef_scale_chart(t, g, ins):
    size = g[ins[0]].to_numpy(float)
    fig = go.Figure()
    for kind, col in [("increasing (too small)", PAL[2]),
                      ("constant (at the best scale)", PAL[0]),
                      ("decreasing (too large)", "#c0392b")]:
        m = (t["returns to scale"] == kind).to_numpy()
        if not m.any():
            continue
        fig.add_scatter(x=size[m], y=t.loc[m, "scale efficiency"].to_numpy(float), mode="markers",
                        name=tr(kind, {"increasing (too small)": "متزايدة (أصغر مما ينبغي)",
                                       "constant (at the best scale)": "ثابتة (الحجم الأمثل)",
                                       "decreasing (too large)": "متناقصة (أكبر مما ينبغي)"}[kind]),
                        marker=dict(size=11, color=col),
                        text=t["DMU"].astype(str), hovertemplate="%{text}<br>%{y:.4f}<extra></extra>")
    ch.style_academic(fig, tr("Scale efficiency against size — the peak is the most productive scale",
                              "كفاءة الحجم في مقابل الحجم — والقمة هي الحجم الأكثر إنتاجية"),
                      x_title=str(ins[0]), y_title=tr("scale efficiency", "كفاءة الحجم"),
                      rtl=is_ar())
    _chart(fig, "or_ef_c_fig", "scale_efficiency")


def _ef_rank(guided):
    if guided:
        st.info(tr(
            "Ordinary DEA leaves every efficient unit tied at 1, which no ranking can use. Three "
            "answers are shown together because each has a different failure. The slacks-based "
            "measure scores below 1 anything with waste left over, so it breaks ties that are not "
            "really ties. Super-efficiency removes a unit from its own comparison set — decisive, "
            "but it rewards being unusual, so a data error produces a spectacular score. Cross "
            "efficiency scores every unit under everyone else's weights and averages, which is "
            "much harder to game and is the steadiest of the three.",
            "يترك التحليل المعتاد كل وحدة كفؤة متعادلة عند 1، ولا ينتفع ترتيبٌ بذلك. وتُعرض ثلاثة "
            "أجوبة معاً لأن لكلٍّ إخفاقه. فالقياس المعتمد على الفوائض يعطي أقل من 1 لكل ما بقي فيه "
            "هدر، فيفكّ تعادلاً ليس تعادلاً في الحقيقة. والكفاءة الفائقة تحذف الوحدة من مجموعة "
            "مقارنتها — حاسمة، لكنها تكافئ الغرابة، فالخطأ في البيانات يُنتج درجةً باهرة. والكفاءة "
            "التقاطعية تُقيّم كل وحدة بأوزان الجميع وتتوسّط، وهي أصعب كثيراً على التدبير وأثبت "
            "الثلاث."))
    g, num, txt = _ef_data("or_ef_m", smp.dea_farms_demo)
    unit, ins, outs = _ef_pick(g, num, txt, "or_ef_r")
    if not _ef_guard(ins, outs, len(g)):
        return
    mode = st.radio(tr("Cross-efficiency weights", "أوزان الكفاءة التقاطعية"),
                    ["benevolent", "aggressive"], horizontal=True, key="or_ef_r_m",
                    format_func=lambda m: tr("benevolent — help the others", "خيّرة — ساعد الآخرين")
                    if m == "benevolent" else tr("aggressive — hurt the others",
                                                 "عدوانية — اخذل الآخرين"))
    try:
        sb = dea.sbm(g, ins, outs, unit=unit, rts="vrs")
        su = dea.super_efficiency(g, ins, outs, unit=unit, rts="crs")
        cx = dea.cross_efficiency(g, ins, outs, unit=unit, mode=mode)
    except (ValueError, KeyError, np.linalg.LinAlgError) as ex_:
        st.error(str(ex_))
        return
    comb = pd.DataFrame({
        "DMU": su["table"]["DMU"],
        tr("radial", "شعاعية"): su["table"]["efficiency"],
        tr("slacks-based", "معتمدة على الفوائض"): sb["rho"],
        tr("super-efficiency", "فائقة"): su["table"]["super-efficiency"],
        tr("cross efficiency", "تقاطعية"): cx["cross"],
        tr("maverick index", "مؤشر التفرّد"): cx["table"]["maverick index"]})
    for c in (tr("super-efficiency", "فائقة"), tr("cross efficiency", "تقاطعية"),
              tr("slacks-based", "معتمدة على الفوائض")):
        comb[tr(f"rank by {c}", f"الترتيب بـ{c}")] = comb[c].rank(ascending=False, method="min")
    _table(_flat(comb))
    _ef_rank_chart(comb, cx)
    with st.expander(tr("Who rates whom: the full cross-efficiency matrix",
                        "من يُقيّم من: مصفوفة الكفاءة التقاطعية كاملة")):
        _table(_flat(cx["matrix"].reset_index(names=tr("rater", "المُقيِّم"))))
    rk = [c for c in comb.columns if str(c).startswith(("rank", "الترتيب"))]
    if len(rk) >= 2:
        from scipy.stats import spearmanr
        rr = spearmanr(comb[rk].to_numpy(float)).statistic
        rr = np.atleast_2d(rr)
        st.caption(tr(
            f"The three rankings agree with each other at a Spearman correlation of "
            f"{np.nanmin(rr[np.triu_indices(len(rk), 1)]):.3f} at worst. Where they disagree, no "
            "one of them is the answer and the disagreement is the finding.",
            f"تتفق الترتيبات الثلاثة بارتباط سبيرمان "
            f"{np.nanmin(rr[np.triu_indices(len(rk), 1)]):.3f} في أسوأ الأحوال. وحيث تختلف فلا "
            "واحد منها هو الجواب، والاختلاف نفسه هو النتيجة."))
    for n_ in sb["note"] + su["note"] + cx["note"]:
        st.info(n_)
    note = " ".join(sb["note"] + su["note"] + cx["note"])
    _insight(note)
    tbl = su["table"]
    mav = cx["table"].loc[cx["table"]["maverick index"].idxmax(), "DMU"] \
        if cx["table"]["maverick index"].notna().any() else None
    meth, refs = _methodology("cross", module=dear, tag="r",
                              tied=int((tbl["efficiency"] > 1 - 1e-6).sum()), n=len(tbl),
                              mean_cross=float(np.nanmean(cx["cross"])), mode=mode, maverick=mav)
    with st.expander(tr("📝 On the slacks-based and super-efficiency measures",
                        "📝 عن القياس المعتمد على الفوائض والكفاءة الفائقة")):
        for k, kw in (("sbm", dict(mean_sbm=float(np.nanmean(sb["rho"])),
                                   mean_radial=float(np.nanmean(tbl["efficiency"])),
                                   hidden=int(((tbl["efficiency"] > 1 - 1e-6)
                                               & (sb["rho"] < 1 - 1e-6)).sum()), n=len(tbl))),
                      ("super", dict(tied=int((tbl["efficiency"] > 1 - 1e-6).sum()),
                                     infeasible=int(tbl["infeasible"].sum()),
                                     top=str(tbl.loc[tbl["super-efficiency"].idxmax(), "DMU"]),
                                     top_score=float(tbl["super-efficiency"].max())))):
            txt2, refs2 = dear.methodology(k, _lang(), **kw)
            st.text_area(k, txt2, height=190, key=f"or_ef_r_meth_{k}", label_visibility="collapsed")
            refs = list(refs) + [x for x in refs2 if x not in refs]
    _code(dear.code("super"), "or_ef_r_code")
    _exports({tr("rankings", "الترتيبات"): comb,
              tr("cross matrix", "مصفوفة التقاطع"): cx["matrix"]},
             "dea_ranking", "or_ef_r", meth, refs, note,
             tr("Ranking efficient units", "ترتيب الوحدات الكفؤة"))


def _ef_rank_chart(comb, cx):
    o = comb.sort_values(comb.columns[4], ascending=False)
    fig = go.Figure()
    for k, c in enumerate(comb.columns[1:5]):
        fig.add_scatter(x=o["DMU"].astype(str), y=o[c].to_numpy(float), mode="lines+markers",
                        name=str(c), line=dict(color=PAL[k % len(PAL)], width=2))
    fig.add_hline(y=1.0, line_dash="dash", line_color="#333")
    ch.style_academic(fig, tr("Four measures of the same units — they agree on the weak and part "
                              "company at the top",
                              "أربعة مقاييس للوحدات نفسها — تتفق على الضعيف وتفترق عند القمة"),
                      x_title="", y_title=tr("score", "الدرجة"), rtl=is_ar())
    _chart(fig, "or_ef_r_fig", "dea_rankings")


def _ef_econ(guided):
    if guided:
        st.info(tr(
            "Two extensions that need more than quantities. With prices, cost efficiency asks "
            "whether the unit is buying the right mix and not merely wasting less — a farm can be "
            "technically perfect and still spend too much by using hired labour where machinery is "
            "cheaper. With an undesirable output, the directional model expands the good output "
            "while contracting the bad, holding the bad only weakly disposable: reducing emissions "
            "is possible but not free, which is what treating pollution as an ordinary input gets "
            "wrong.",
            "امتدادان يحتاجان أكثر من الكميات. فمع الأسعار تسأل كفاءة التكلفة هل تشتري الوحدة "
            "التوليفة الصحيحة لا هل تُهدر أقل — فقد تكون المزرعة كاملة فنياً وتنفق أكثر مما ينبغي "
            "باستخدام عمالةٍ مأجورة حيث الآلة أرخص. ومع مُخرَجٍ غير مرغوب يوسّع النموذج الاتجاهي "
            "المُخرَج الجيد ويقلّص السيئ، ويجعل السيئ قابلاً للتخلص ضعيفاً فحسب: فخفض الانبعاث ممكن "
            "وليس مجانياً، وهو ما تُخطئ فيه معاملة التلوث كمُدخَلٍ عادي."))
    g, num, txt = _ef_data("or_ef_m", smp.dea_farms_demo)
    unit, ins, outs = _ef_pick(g, num, txt, "or_ef_e")
    if not _ef_guard(ins, outs, len(g)):
        return
    tab1, tab2 = st.tabs([tr("💰 Cost and revenue", "💰 التكلفة والإيراد"),
                          tr("🌫️ An undesirable output", "🌫️ مُخرَج غير مرغوب")])
    note, meth, refs, sheets = "", "", [], {}
    with tab1:
        pcols = [c for c in num if c not in ins + outs]
        wp = st.multiselect(tr("Input prices, in the same order as the inputs",
                               "أسعار المدخلات، بترتيب المدخلات نفسه"), pcols,
                            default=[c for c in pcols if "price" in str(c).lower()][:len(ins)],
                            key="or_ef_e_w")
        if len(wp) != len(ins):
            st.info(tr(f"Pick exactly {len(ins)} price column(s), one per input.",
                       f"اختر {len(ins)} عمود أسعار بالضبط، واحداً لكل مُدخَل."))
        else:
            try:
                ec = dea.economic(g, ins, outs, input_prices=wp, unit=unit, rts="vrs")
                ct = ec["cost"]
                _table(_flat(ct))
                _ef_cost_chart(ct)
                for n_ in ec["note"]:
                    st.info(n_)
                note = " ".join(ec["note"])
                sheets[tr("cost efficiency", "كفاءة التكلفة")] = ct
                meth, refs = _methodology(
                    "economic", module=dear, tag="e",
                    mean_ce=float(ct["cost efficiency"].mean()),
                    mean_te=float(ct["technical efficiency"].mean()),
                    mean_ae=float(ct["allocative efficiency"].mean()),
                    overspend=float(ct["overspend"].mean()))
            except (ValueError, KeyError, np.linalg.LinAlgError) as ex_:
                st.error(str(ex_))
    with tab2:
        bads = st.multiselect(tr("Undesirable output(s)", "المخرجات غير المرغوبة"),
                              [c for c in num if c not in ins + outs],
                              default=[c for c in num if "co2" in str(c).lower()][:1],
                              key="or_ef_e_b")
        goods = [c for c in outs]
        if not bads:
            st.info(tr("Pick at least one undesirable output, such as emissions or residue.",
                       "اختر مُخرَجاً واحداً غير مرغوب على الأقل، كالانبعاثات أو المخلَّفات."))
        else:
            try:
                dd = dea.directional(g, ins, goods, bads, unit=unit, rts="vrs")
                _table(_flat(dd["table"]))
                _ef_dir_chart(dd)
                for n_ in dd["note"]:
                    st.info(n_)
                note = (note + " " + " ".join(dd["note"])).strip()
                sheets[tr("environmental", "البيئية")] = dd["table"]
                m2, r2 = _methodology("directional", module=dear, tag="b", n=len(dd["table"]),
                                      frontier=int((dd["beta"] < 1e-6).sum()),
                                      mean_beta=float(np.nanmean(dd["beta"])), bad_names=bads)
                meth = (meth + "\n\n" + m2) if meth else m2
                refs = list(refs) + [x for x in r2 if x not in refs]
            except (ValueError, KeyError, np.linalg.LinAlgError) as ex_:
                st.error(str(ex_))
    if not sheets:
        return
    _insight(note)
    _code(dear.code("economic"), "or_ef_e_code")
    _exports(sheets, "dea_economic", "or_ef_e", meth, refs, note,
             tr("Economic and environmental efficiency", "الكفاءة الاقتصادية والبيئية"))


def _ef_cost_chart(ct):
    o = ct.sort_values("cost efficiency")
    fig = go.Figure()
    fig.add_bar(y=o["DMU"].astype(str), x=o["technical efficiency"].to_numpy(float),
                orientation="h", name=tr("technical", "فنية"), marker_color=PAL[0])
    fig.add_bar(y=o["DMU"].astype(str),
                x=(o["cost efficiency"] - o["technical efficiency"]).to_numpy(float),
                orientation="h", name=tr("allocative loss", "الفقد التخصيصي"),
                marker_color="#e8a33d")
    fig.update_layout(barmode="relative")
    ch.style_academic(fig, tr("Cost efficiency = technical × allocative — the amber part is the "
                              "wrong input mix, not waste",
                              "كفاءة التكلفة = الفنية × التخصيصية — والجزء الكهرماني توليفةٌ خاطئة "
                              "لا هدر"),
                      x_title=tr("efficiency", "الكفاءة"), y_title="", rtl=is_ar())
    _chart(fig, "or_ef_e_fig", "cost_efficiency")


def _ef_dir_chart(dd):
    t = dd["table"]
    fig = go.Figure()
    fig.add_scatter(x=t["ignoring the bad output"].to_numpy(float),
                    y=t["efficiency 1/(1+β)"].to_numpy(float), mode="markers",
                    text=t["DMU"].astype(str), marker=dict(size=11, color=PAL[0]),
                    name=tr("units", "الوحدات"),
                    hovertemplate="%{text}<br>%{x:.3f} → %{y:.3f}<extra></extra>")
    lim = [0, 1.02]
    fig.add_scatter(x=lim, y=lim, mode="lines", name=tr("no change", "بلا تغيير"),
                    line=dict(color="#999", dash="dash"))
    ch.style_academic(fig, tr("Below the line, counting the undesirable output lowers the score — "
                              "the distance is the whole environmental adjustment",
                              "تحت الخط يخفض احتساب المُخرَج غير المرغوب الدرجةَ — والمسافة هي "
                              "التعديل البيئي كله"),
                      x_title=tr("ignoring it", "بإهماله"),
                      y_title=tr("counting it", "باحتسابه"), rtl=is_ar())
    _chart(fig, "or_ef_b_fig", "directional_efficiency")


def _ef_prod(guided):
    if guided:
        st.info(tr(
            "Productivity change over time splits into two things that look alike in the data and "
            "mean opposite things for policy. Catching up is laggards closing the gap to the best: "
            "real growth, but bounded — once the gap is closed it stops. Technical change is the "
            "frontier itself moving out: innovation, which does not exhaust itself the same way. "
            "Window analysis solves a different problem — too few units in any single year to "
            "discriminate — by pooling consecutive seasons, at the cost of assuming the technology "
            "stands still inside each window.",
            "تغيّر الإنتاجية عبر الزمن ينقسم إلى أمرين يتشابهان في البيانات ويعنيان نقيضين "
            "للسياسة. فاللحاق هو إغلاق المتأخرين الفجوةَ مع الأفضل: نموٌّ حقيقي لكنه محدود — فمتى "
            "أُغلقت الفجوة توقف. والتغير التقني هو إزاحة الحدّ نفسه: ابتكارٌ لا ينفد بالطريقة "
            "نفسها. وتحلّ النافذة مشكلةً أخرى — قلة الوحدات في السنة الواحدة عن أن تميّز — بتجميع "
            "المواسم المتتالية، بكلفة افتراض ثبات التقانة داخل كل نافذة."))
    p = _grid(smp.dea_panel_demo(), "or_ef_p_m", height=360,
              label=tr("One row per unit per period.", "صفٌّ لكل وحدة في كل فترة."))
    num = [c for c in p.columns if pd.api.types.is_numeric_dtype(p[c])]
    txt = [c for c in p.columns if c not in num]
    c1, c2 = st.columns(2)
    unit = c1.selectbox(tr("Unit", "الوحدة"), txt or num, key="or_ef_p_u")
    tcol = c2.selectbox(tr("Period", "الفترة"), [c for c in p.columns if c != unit],
                        index=max(0, [c for c in p.columns if c != unit].index("season"))
                        if "season" in p.columns else 0, key="or_ef_p_t")
    rest = [c for c in num if c not in (unit, tcol)]
    c3, c4 = st.columns(2)
    ins = c3.multiselect(tr("Inputs", "المدخلات"), rest, default=rest[:3], key="or_ef_p_i")
    outs = c4.multiselect(tr("Outputs", "المخرجات"), [c for c in rest if c not in ins],
                          default=[c for c in rest if c not in ins][:1], key="or_ef_p_o")
    if not _ef_guard(ins, outs, len(p)):
        return
    try:
        m = dea.malmquist(p, unit=unit, time=tcol, inputs=ins, outputs=outs)
    except (ValueError, KeyError, np.linalg.LinAlgError) as ex_:
        st.error(str(ex_))
        return
    t = m["table"]
    k1, k2, k3 = st.columns(3)
    gm = lambda c: float(np.exp(np.mean(np.log(t[c].to_numpy(float)))))      # noqa: E731
    k1.metric(tr("TFP change a period", "تغيّر الإنتاجية في الفترة"), f"{m['mean']:.4f}")
    k2.metric(tr("Catching up", "اللحاق"), f"{gm('efficiency change (catching up)'):.4f}")
    k3.metric(tr("Frontier shift", "إزاحة الحدّ"), f"{gm('technical change (frontier shift)'):.4f}")
    _table(_flat(m["by period"]))
    _ef_malm_chart(m, unit)
    with st.expander(tr("Every unit in every pair of periods", "كل وحدة في كل زوج فترات")):
        _table(_flat(t))
    with st.expander(tr("Cumulative productivity, chained from the first period",
                        "الإنتاجية التراكمية مسلسلةً من الفترة الأولى")):
        _table(_flat(m["cumulative"]))
    for n_ in m["note"]:
        st.info(n_)
    st.markdown("**" + tr("Window analysis", "تحليل النافذة") + "**")
    width = st.slider(tr("Window width (periods)", "عرض النافذة (فترات)"), 2,
                      max(2, p[tcol].nunique()), min(3, p[tcol].nunique()), key="or_ef_p_w")
    w = None
    try:
        w = dea.window(p, unit, tcol, ins, outs, width=int(width))
    except (ValueError, KeyError, np.linalg.LinAlgError) as ex_:
        st.caption(str(ex_))
    if w is not None:
        _table(_flat(w["summary"]))
        _ef_window_chart(w, unit, tcol)
        for n_ in w["note"]:
            st.caption(n_)
    note = " ".join(m["note"] + list((w or {}).get("note", [])))
    _insight(note)
    meth, refs = _methodology("malmquist", module=dear, tag="p", mean_m=m["mean"],
                              mean_ec=gm("efficiency change (catching up)"),
                              mean_tc=gm("technical change (frontier shift)"),
                              grew=float((t["Malmquist (TFP change)"] > 1).mean()),
                              periods=int(p[tcol].nunique()),
                              dropped=int(p[unit].nunique() * p[tcol].nunique() - len(p)))
    if w is not None:
        with st.expander(tr("📝 On window analysis", "📝 عن تحليل النافذة")):
            worst = w["summary"].loc[w["summary"]["spread"].idxmax()]
            txt2, refs2 = dear.methodology("window", _lang(), periods=int(p[tcol].nunique()),
                                           windows=int(w["long"]["window no."].nunique()),
                                           width=int(width), max_spread=float(worst["spread"]),
                                           who=f"{worst[unit]} @ {worst[tcol]}")
            st.text_area("win", txt2, height=200, key="or_ef_p_meth", label_visibility="collapsed")
            refs = list(refs) + [x for x in refs2 if x not in refs]
    _code(dear.code("malmquist"), "or_ef_p_code")
    sheets = {tr("Malmquist", "مالمكويست"): t, tr("by period", "حسب الفترة"): m["by period"],
              tr("cumulative", "التراكمية"): m["cumulative"]}
    if w is not None:
        sheets[tr("window", "النافذة")] = w["summary"]
    _exports(sheets, "dea_productivity", "or_ef_p", meth, refs, note,
             tr("Productivity change", "تغيّر الإنتاجية"))


def _ef_malm_chart(m, unit):
    bp = m["by period"]
    lab = bp["from"].astype(str) + "→" + bp["to"].astype(str)
    fig = go.Figure()
    for k, c in enumerate(["efficiency change (catching up)", "technical change (frontier shift)",
                           "Malmquist (TFP change)"]):
        fig.add_scatter(x=lab, y=bp[c].to_numpy(float), mode="lines+markers", name=str(c),
                        line=dict(color=PAL[k % len(PAL)],
                                  width=3 if c.startswith("Malmquist") else 2))
    fig.add_hline(y=1.0, line_dash="dash", line_color="#333",
                  annotation_text=tr("no change", "بلا تغيير"))
    ch.style_academic(fig, tr("Above 1 is growth. Where the two components pull apart, the source "
                              "of growth is changing",
                              "فوق 1 نمو. وحيث يفترق المكوّنان يتغير مصدر النمو"),
                      x_title=tr("period", "الفترة"), y_title=tr("index", "المؤشر"), rtl=is_ar())
    _chart(fig, "or_ef_p_fig", "malmquist_components")


def _ef_window_chart(w, unit, tcol):
    s = w["summary"]
    o = s.sort_values("spread", ascending=False).head(14)
    fig = go.Figure()
    lab = o[unit].astype(str) + " @ " + o[tcol].astype(str)
    fig.add_bar(y=lab, x=(o["highest"] - o["lowest"]).to_numpy(float),
                base=o["lowest"].to_numpy(float), orientation="h",
                marker_color=PAL[1], name=tr("range across windows", "المدى عبر النوافذ"))
    fig.add_scatter(y=lab, x=o["mean across windows"].to_numpy(float), mode="markers",
                    marker=dict(size=10, color="#c0392b", symbol="diamond"),
                    name=tr("mean", "المتوسط"))
    ch.style_academic(fig, tr("How much a score moves depending on which years it is compared "
                              "against — a wide bar is a score to report as a range",
                              "كم تتحرك الدرجة بحسب السنوات المقارَن بها — والشريط العريض درجةٌ "
                              "تُعرض مجالاً"),
                      x_title=tr("efficiency", "الكفاءة"), y_title="", rtl=is_ar())
    _chart(fig, "or_ef_w_fig", "window_spread")


def _ef_infer(guided):
    if guided:
        st.info(tr(
            "A DEA score is an estimate, and it is biased upward by construction: the frontier is "
            "built from the units observed, so it can only lie at or below the true one and every "
            "score measured against it is too generous. The bootstrap says by how much, and gives "
            "an interval. The interval is the more useful output — where two units' intervals "
            "overlap, ranking one above the other is reading a difference the data cannot support. "
            "The second stage then asks what explains the scores, with the estimator the "
            "dependence between them actually requires.",
            "درجة التحليل تقدير، وهي متحيزة صاعداً ببنائها: فالحدّ مبنيٌّ من الوحدات المرصودة، فلا "
            "يقع إلا عند الحدّ الحقيقي أو دونه، وكل درجة تُقاس عليه متساهلة. والبوتستراب يقول كم، "
            "ويعطي مجالاً. والمجال هو الناتج الأنفع — فحيث تتداخل مجالات وحدتين يكون ترتيب إحداهما "
            "فوق الأخرى قراءةً لفرقٍ لا تحتمله البيانات. ثم تسأل المرحلة الثانية ما الذي يفسّر "
            "الدرجات، بالمقدِّر الذي يقتضيه الاعتماد بينها فعلاً."))
    g, num, txt = _ef_data("or_ef_m", smp.dea_farms_demo)
    unit, ins, outs = _ef_pick(g, num, txt, "or_ef_i")
    if not _ef_guard(ins, outs, len(g)):
        return
    c1, c2 = st.columns(2)
    runs = c1.select_slider(tr("Bootstrap replications", "تكرارات البوتستراب"),
                            [200, 500, 1000, 2000], value=500, key="or_ef_i_b")
    rts = c2.selectbox(tr("Returns to scale", "عوائد الحجم"), ["vrs", "crs"], key="or_ef_i_r")
    if not st.button(tr("▶️ Run the bootstrap", "▶️ شغّل البوتستراب"), key="or_ef_i_go",
                     type="primary"):
        st.caption(tr(f"{runs} replications over {len(g)} units — a few seconds.",
                      f"{runs} تكراراً على {len(g)} وحدة — بضع ثوانٍ."))
        return
    try:
        with st.spinner(tr("Resampling the frontier…", "إعادة معاينة الحدّ…")):
            b = dea.bootstrap(g, ins, outs, unit=unit, rts=rts, runs=int(runs), seed=7)
    except (ValueError, KeyError, np.linalg.LinAlgError) as ex_:
        st.error(str(ex_))
        return
    t = b["table"]
    k1, k2, k3 = st.columns(3)
    k1.metric(tr("Mean bias", "متوسط التحيز"), f"{t['bias'].mean():.4f}")
    k2.metric(tr("Mean corrected score", "متوسط الدرجة المصحَّحة"),
              f"{t['bias-corrected'].mean():.4f}")
    k3.metric(tr("Correction worth making", "التصحيح يستحق"),
              f"{100 * t['correction is worth making'].mean():.0f}%")
    _table(_flat(t))
    _ef_boot_chart(t)
    for n_ in b["note"]:
        st.info(n_)
    st.markdown("**" + tr("What explains the scores", "ما الذي يفسّر الدرجات") + "**")
    zs = st.multiselect(tr("Characteristics (not inputs or outputs)",
                           "الخصائص (ليست مدخلات ولا مخرجات)"),
                        [c for c in num if c not in ins + outs],
                        default=[c for c in num if c not in ins + outs][-2:], key="or_ef_i_z")
    use_corrected = st.checkbox(tr("Use the bias-corrected scores", "استخدم الدرجات المصحَّحة"),
                                True, key="or_ef_i_c")
    d2 = None
    if zs:
        try:
            col = "bias-corrected" if use_corrected else "efficiency"
            src = g.assign(__eff=t[col].to_numpy(float))
            d2 = dea.determinants(src, "__eff", zs, runs=min(400, int(runs)), seed=8)
            _table(_flat(d2["table"]))
            _ef_det_chart(d2)
            for n_ in d2["note"]:
                st.caption(n_)
        except (ValueError, KeyError, np.linalg.LinAlgError) as ex_:
            st.error(str(ex_))
    note = " ".join(b["note"] + list((d2 or {}).get("note", [])))
    _insight(note)
    lo, hi = t["lower 95%"].to_numpy(float), t["upper 95%"].to_numpy(float)
    overlap = int(((lo[:, None] <= hi[None, :]) & (hi[:, None] >= lo[None, :])).sum() - len(t)) // 2
    meth, refs = _methodology("bootstrap", module=dear, tag="i",
                              mean_bias=float(t["bias"].mean()),
                              mean_score=float(t["efficiency"].mean()),
                              share_worth=float(t["correction is worth making"].mean()),
                              overlap=overlap, runs=int(runs), bandwidth=b["bandwidth"])
    if d2 is not None:
        with st.expander(tr("📝 On the second stage", "📝 عن المرحلة الثانية")):
            sig = d2["table"].query("`p-value` < 0.05 and variable != 'constant'")["variable"]
            txt2, refs2 = dear.methodology("determinants", _lang(), n=d2["n"],
                                           runs=min(400, int(runs)), sigma=d2["sigma"],
                                           significant=list(sig))
            st.text_area("det", txt2, height=220, key="or_ef_i_meth", label_visibility="collapsed")
            refs = list(refs) + [x for x in refs2 if x not in refs]
    _code(dear.code("bootstrap"), "or_ef_i_code")
    sheets = {tr("bootstrap", "البوتستراب"): t}
    if d2 is not None:
        sheets[tr("determinants", "المحددات")] = d2["table"]
    _exports(sheets, "dea_inference", "or_ef_i", meth, refs, note,
             tr("Bias correction and determinants", "تصحيح التحيز والمحددات"))


def _ef_boot_chart(t):
    o = t.sort_values("bias-corrected")
    fig = go.Figure()
    fig.add_scatter(x=o["bias-corrected"].to_numpy(float), y=o["DMU"].astype(str), mode="markers",
                    name=tr("bias-corrected", "مصحَّحة"),
                    error_x=dict(type="data", symmetric=False,
                                 array=(o["upper 95%"] - o["bias-corrected"]).to_numpy(float),
                                 arrayminus=(o["bias-corrected"] - o["lower 95%"]).to_numpy(float),
                                 color="#9fb3c8"),
                    marker=dict(size=9, color=PAL[0]))
    fig.add_scatter(x=o["efficiency"].to_numpy(float), y=o["DMU"].astype(str), mode="markers",
                    name=tr("raw score", "الدرجة الخام"),
                    marker=dict(size=8, color="#c0392b", symbol="x"))
    ch.style_academic(fig, tr("Every raw score sits above its corrected one, and the bars show how "
                              "much of the ordering the data can actually support",
                              "كل درجة خام فوق مصحَّحتها، والأشرطة تُظهر كم من الترتيب تحتمله "
                              "البيانات فعلاً"),
                      x_title=tr("efficiency", "الكفاءة"), y_title="", rtl=is_ar())
    _chart(fig, "or_ef_i_fig", "bootstrap_intervals")


def _ef_det_chart(d2):
    t = d2["table"].query("variable != 'constant'")
    if not len(t):
        return
    fig = go.Figure()
    fig.add_scatter(x=t["coefficient"].to_numpy(float), y=t["variable"].astype(str),
                    mode="markers", marker=dict(size=12, color=PAL[0]),
                    error_x=dict(type="data", symmetric=False,
                                 array=(t["upper 95%"] - t["coefficient"]).to_numpy(float),
                                 arrayminus=(t["coefficient"] - t["lower 95%"]).to_numpy(float),
                                 color="#9fb3c8"),
                    name=tr("effect on inefficiency", "الأثر على عدم الكفاءة"))
    fig.add_vline(x=0.0, line_dash="dash", line_color="#333")
    ch.style_academic(fig, tr("Left of zero raises efficiency; an interval crossing zero means the "
                              "variable explains nothing here",
                              "يسار الصفر يرفع الكفاءة؛ والمجال العابر للصفر يعني أن المتغير لا "
                              "يفسّر شيئاً هنا"),
                      x_title=tr("coefficient on inefficiency", "المعامل على عدم الكفاءة"),
                      y_title="", rtl=is_ar())
    _chart(fig, "or_ef_d_fig", "efficiency_determinants")


def _ef_struct(guided):
    if guided:
        st.info(tr(
            "Three models that step outside the standard frame. The network model opens the black "
            "box: a cooperative that grows well and sells badly, and one that does the reverse, "
            "get the same overall score and need opposite interventions. The composite index turns "
            "DEA on its head, using it to weight indicators rather than to measure efficiency, so "
            "nobody can object that the weighting was unfair to them. And the comparison with a "
            "stochastic frontier asks whether the ranking survives a change of method at all.",
            "ثلاثة نماذج تخرج عن الإطار المعتاد. فالنموذج الشبكي يفتح الصندوق الأسود: فالجمعية "
            "التي تُحسِن الزراعة وتُسيء البيع والتي تفعل العكس تنالان الدرجة الإجمالية نفسها "
            "وتحتاجان تدخّلَين متعاكسَين. والمؤشر المركّب يقلب التحليل، فيستخدمه لترجيح المؤشرات لا "
            "لقياس الكفاءة، فلا يستطيع أحد الاعتراض بأن الترجيح ظلمه. والمقارنة بالحدّ العشوائي "
            "تسأل هل ينجو الترتيب من تغيير الطريقة أصلاً."))
    which = st.radio(tr("Model", "الأنموذج"), ["network", "composite", "compare"], horizontal=True,
                     key="or_ef_t_w",
                     format_func=lambda w: {"network": tr("🔗 Two stages inside the unit",
                                                          "🔗 مرحلتان داخل الوحدة"),
                                            "composite": tr("🧮 A composite index",
                                                            "🧮 مؤشر مركّب"),
                                            "compare": tr("⚖️ DEA beside SFA",
                                                          "⚖️ التحليل بجانب الحدّ العشوائي")}[w])
    if which == "network":
        g = _grid(smp.dea_network_demo(), "or_ef_t_n", height=320)
        num = [c for c in g.columns if pd.api.types.is_numeric_dtype(g[c])]
        txt = [c for c in g.columns if c not in num]
        c1, c2, c3, c4 = st.columns(4)
        unit = c1.selectbox(tr("Unit", "الوحدة"), txt or num, key="or_ef_t_u")
        ins = c2.multiselect(tr("Stage 1 inputs", "مدخلات المرحلة 1"), num, default=num[:3],
                             key="or_ef_t_i")
        mid = c3.multiselect(tr("Intermediate", "الوسيط"), [c for c in num if c not in ins],
                             default=[c for c in num if c not in ins][:1], key="or_ef_t_z")
        outs = c4.multiselect(tr("Stage 2 outputs", "مخرجات المرحلة 2"),
                              [c for c in num if c not in ins + mid],
                              default=[c for c in num if c not in ins + mid][:1], key="or_ef_t_o")
        if not (ins and mid and outs):
            st.info(tr("Pick inputs, an intermediate product and outputs.",
                       "اختر مدخلات ومُنتَجاً وسيطاً ومخرجات."))
            return
        try:
            r = dea.network(g, ins, mid, outs, unit=unit, rts="crs")
        except (ValueError, KeyError, np.linalg.LinAlgError) as ex_:
            st.error(str(ex_))
            return
        t = r["table"]
        _table(_flat(t))
        _ef_net_chart(t)
        for n_ in r["note"]:
            st.info(n_)
        note = " ".join(r["note"])
        meth, refs = _methodology("network", module=dear, tag="n",
                                  mean1=float(np.nanmean(r["stage 1"])),
                                  mean2=float(np.nanmean(r["stage 2"])),
                                  mean_sys=float(np.nanmean(r["system"])),
                                  mean_black=float(t["black box"].mean()),
                                  weak1=int((t["weaker stage"] == "production").sum()),
                                  weak2=int((t["weaker stage"] == "conversion").sum()))
        code_key, sheets, fname = "network", {tr("network", "الشبكي"): t}, "dea_network"
    elif which == "composite":
        g = _grid(smp.dea_farms_demo(), "or_ef_t_c", height=320)
        num = [c for c in g.columns if pd.api.types.is_numeric_dtype(g[c])]
        txt = [c for c in g.columns if c not in num]
        c1, c2 = st.columns([1, 3])
        unit = c1.selectbox(tr("Unit", "الوحدة"), txt or num, key="or_ef_t_cu")
        inds = c2.multiselect(tr("Indicators (higher is better)", "المؤشرات (الأعلى أفضل)"), num,
                              default=num[-3:], key="or_ef_t_ci")
        bound = st.checkbox(tr("Force every indicator to count for at least 10%",
                               "ألزِم كل مؤشر بـ10% على الأقل"), False, key="or_ef_t_cb")
        if len(inds) < 2:
            st.info(tr("Pick at least two indicators.", "اختر مؤشرَين على الأقل."))
            return
        try:
            r = dea.composite(g, inds, unit=unit,
                              weights_lower=0.10 if bound else None)
        except (ValueError, KeyError, np.linalg.LinAlgError) as ex_:
            st.error(str(ex_))
            return
        t = r["table"]
        _table(_flat(t))
        _ef_comp_chart(t, inds)
        for n_ in r["note"]:
            st.info(n_)
        note = " ".join(r["note"])
        sh = np.asarray(r["shares"], float)
        meth, refs = _methodology("composite", module=dear, tag="c2", n=len(t),
                                  at_top=int((t["composite index"] > 1 - 1e-6).sum()),
                                  ignored=int((sh < 1e-6).any(axis=1).sum()), bounded=bound)
        code_key, sheets, fname = "composite", {tr("composite", "المركّب"): t}, "dea_composite"
    else:
        g, num, txt = _ef_data("or_ef_m", smp.dea_farms_demo)
        unit, ins, outs = _ef_pick(g, num, txt, "or_ef_t_s", default_out=1)
        if not _ef_guard(ins, outs, len(g)):
            return
        if len(outs) != 1:
            st.info(tr("The stochastic frontier takes a single output; pick one.",
                       "الحدّ العشوائي يأخذ مُخرَجاً واحداً؛ اختر واحداً."))
            return
        try:
            r = dea.compare_sfa(g, ins, outs, unit=unit, rts="vrs")
        except (ValueError, KeyError, np.linalg.LinAlgError) as ex_:
            st.error(str(ex_))
            return
        t = r["table"]
        if np.isfinite(r["spearman"]):
            st.metric(tr("Rank correlation between the methods", "ارتباط الرتب بين الطريقتين"),
                      f"{r['spearman']:.3f}")
        _table(_flat(t))
        _ef_cmp_chart(t)
        for n_ in r["note"]:
            st.info(n_)
        note = " ".join(r["note"])
        meth, refs = _methodology("compare", module=dear, tag="s2",
                                  rho=(r["spearman"] if np.isfinite(r["spearman"]) else None),
                                  mean_dea=float(t["DEA"].mean()),
                                  mean_sfa=float(np.nanmean(t["SFA"])))
        code_key, sheets, fname = "compare", {tr("comparison", "المقارنة"): t}, "dea_vs_sfa"
    _insight(note)
    _code(dear.code(code_key), f"or_ef_t_code_{which}")
    _exports(sheets, fname, f"or_ef_t_{which}", meth, refs, note,
             tr("Efficiency: further models", "الكفاءة: نماذج أخرى"))


def _ef_net_chart(t):
    fig = go.Figure()
    fig.add_scatter(x=t["stage 1 (production)"].to_numpy(float),
                    y=t["stage 2 (conversion)"].to_numpy(float), mode="markers+text",
                    text=t["DMU"].astype(str), textposition="top center",
                    marker=dict(size=13, color=t["system"].to_numpy(float), colorscale="Blues",
                                showscale=True,
                                colorbar=dict(title=tr("system", "النظام"))),
                    name=tr("cooperatives", "الجمعيات"))
    fig.add_shape(type="line", x0=0, y0=0, x1=1.05, y1=1.05, line=dict(color="#999", dash="dash"))
    ch.style_academic(fig, tr("Above the line: good at growing, weak at selling. Below it: the "
                              "reverse. A single score cannot tell them apart",
                              "فوق الخط: جيد في الزراعة ضعيف في البيع. وتحته العكس. ودرجةٌ واحدة "
                              "لا تميّز بينهما"),
                      x_title=tr("stage 1 (production)", "المرحلة 1 (الإنتاج)"),
                      y_title=tr("stage 2 (conversion)", "المرحلة 2 (التحويل)"), rtl=is_ar())
    _chart(fig, "or_ef_t_nfig", "network_stages")


def _ef_comp_chart(t, inds):
    share_cols = [c for c in t.columns if "weight share" in str(c)]
    o = t.sort_values("composite index", ascending=False)
    fig = go.Figure()
    for k, c in enumerate(share_cols):
        fig.add_bar(x=o[o.columns[0]].astype(str), y=o[c].to_numpy(float),
                    name=str(c).replace(": weight share", ""), marker_color=PAL[k % len(PAL)])
    fig.update_layout(barmode="stack")
    ch.style_academic(fig, tr("How each unit earned its score — a missing colour is an indicator "
                              "the model was allowed to ignore",
                              "كيف استحقت كل وحدة درجتها — واللون الغائب مؤشرٌ سُمح للنموذج "
                              "بإهماله"),
                      x_title="", y_title=tr("weight share", "نصيب الوزن"), rtl=is_ar())
    _chart(fig, "or_ef_t_cfig", "composite_weights")


def _ef_cmp_chart(t):
    fig = go.Figure()
    fig.add_scatter(x=t["DEA"].to_numpy(float), y=t["SFA"].to_numpy(float), mode="markers",
                    text=t["DMU"].astype(str), marker=dict(size=11, color=PAL[0]),
                    name=tr("units", "الوحدات"),
                    hovertemplate="%{text}<br>DEA %{x:.3f} / SFA %{y:.3f}<extra></extra>")
    lim = [0, 1.02]
    fig.add_scatter(x=lim, y=lim, mode="lines", line=dict(color="#999", dash="dash"),
                    name=tr("agreement", "التطابق"))
    ch.style_academic(fig, tr("Where the cloud is tight the ranking does not depend on the method; "
                              "where it scatters, the result rests on an assumption",
                              "حيث تتضامّ السحابة لا يعتمد الترتيب على الطريقة؛ وحيث تتبعثر تقوم "
                              "النتيجة على افتراض"),
                      x_title="DEA", y_title=tr("stochastic frontier", "الحدّ العشوائي"),
                      rtl=is_ar())
    _chart(fig, "or_ef_t_sfig", "dea_vs_sfa")


# ==========================================================
# 16. routing, location and the supply chain
# ==========================================================
def _sc_page(guided):
    sub = st.radio(tr("Step", "الخطوة"), ["route", "site", "lot", "sched", "policy"],
                   horizontal=True, key="or_sc_sub",
                   format_func=lambda s: {
                       "route": tr("🚚 Routes", "🚚 المسارات"),
                       "site": tr("📍 Where to build", "📍 أين نبني"),
                       "lot": tr("📦 How much, when", "📦 كم ومتى"),
                       "sched": tr("🏭 The shop floor", "🏭 أرض المصنع"),
                       "policy": tr("🏛️ Policy & design", "🏛️ السياسة والتصميم")}[s])
    {"route": _sc_route, "site": _sc_site, "lot": _sc_lot, "sched": _sc_sched,
     "policy": _sc_policy}[sub](guided)


def _sc_route(guided):
    if guided:
        st.info(tr(
            "Two questions, one after the other. The travelling salesman asks for the shortest "
            "round trip through every stop — exact below about a dozen stops, and above that a "
            "good tour with a lower bound beside it, so the room left is visible rather than "
            "assumed away. Vehicle routing adds loads and capacity: now the question is which "
            "stops share a vehicle as well as in what order. Both are NP-hard, so nothing here "
            "will be called optimal unless it has been proved.",
            "سؤالان، أحدهما بعد الآخر. البائع المتجول يسأل عن أقصر جولةٍ مغلقة تمرّ بكل محطة — "
            "دقيقة دون اثنتي عشرة محطة تقريباً، وفوقها جولةٌ جيدة ومعها حدٌّ أدنى، فتكون الفسحة "
            "الباقية ظاهرةً لا مفترضة. وتوجيه المركبات يضيف الأحمال والسعة: فيصير السؤال أي "
            "المحطات تتشارك مركبةً أيضاً، لا بأي ترتيب فحسب. وكلاهما صعب من الصنف NP، فلا شيء "
            "هنا يُسمّى أمثلَ ما لم يُبرهَن."))
    g = _grid(smp.village_network_demo(), "or_sc_r_m", height=340,
              label=tr("One row per stop. The depot comes first.",
                       "صفٌّ لكل محطة. والمستودع أولاً."))
    num = [c for c in g.columns if pd.api.types.is_numeric_dtype(g[c])]
    txt = [c for c in g.columns if c not in num]
    c1, c2, c3, c4 = st.columns(4)
    name_col = c1.selectbox(tr("Stop name", "اسم المحطة"), txt or num, key="or_sc_r_n")
    kind = c2.selectbox(tr("Coordinates", "الإحداثيات"), ["haversine", "euclidean"],
                        key="or_sc_r_k",
                        format_func=lambda k: tr("latitude / longitude", "خط عرض / خط طول")
                        if k == "haversine" else tr("plane x / y", "إحداثيات مستوية"))
    xc = c3.selectbox(tr("First coordinate", "الإحداثي الأول"), num, key="or_sc_r_x")
    yc = c4.selectbox(tr("Second coordinate", "الإحداثي الثاني"),
                      [c for c in num if c != xc], key="or_sc_r_y")
    try:
        D = su.distances(g[[xc, yc]], kind=kind, names=g[name_col])
    except (ValueError, KeyError, TypeError) as ex_:
        st.error(str(ex_))
        return
    with st.expander(tr("The distance matrix", "مصفوفة المسافات")):
        _table(_flat(D.round(2).reset_index(names=tr("from", "من"))))
        if kind == "haversine":
            st.caption(tr(
                "Great-circle distances in kilometres. These are straight lines: real road "
                "distance is typically 20–40% longer in rural areas, and the margin is not "
                "uniform, so it changes which route is best and not only how long it is.",
                "مسافات الدائرة العظمى بالكيلومترات. وهي خطوط مستقيمة: ومسافة الطريق الحقيقية أطول "
                "عادةً بـ20–40% في الريف، والفارق غير منتظم، فيغيّر أي المسارات أفضل لا طوله فقط."))
    tab1, tab2 = st.tabs([tr("🔁 One vehicle (TSP)", "🔁 مركبة واحدة"),
                          tr("🚛 A fleet (VRP)", "🚛 أسطول")])
    note, meth, refs, sheets = "", "", [], {}
    with tab1:
        method = st.radio(tr("Method", "الطريقة"), ["auto", "exact", "heuristic"],
                          horizontal=True, key="or_sc_r_me",
                          format_func=lambda m: {"auto": tr("choose for me", "اختر عني"),
                                                 "exact": tr("exact (small only)",
                                                             "دقيق (للصغير فقط)"),
                                                 "heuristic": tr("heuristic + bound",
                                                                 "تقريبي + حدّ")}[m])
        try:
            r = su.tsp(D, method=method, start=str(g[name_col].iloc[0]))
        except (ValueError, KeyError, TypeError) as ex_:
            st.error(str(ex_))
            r = None
        if r is not None:
            m1, m2, m3 = st.columns(3)
            m1.metric(tr("Tour length", "طول الجولة"), f"{r['length']:,.1f}")
            m2.metric(tr("Lower bound", "الحدّ الأدنى"), f"{r['lower bound']:,.1f}")
            m3.metric(tr("Proved optimal?", "مُبرهَن؟"),
                      tr("yes", "نعم") if r["proved optimal"] else f"≤ {r['gap %']:.1f}%")
            _table(_flat(r["legs"]))
            _sc_route_chart(g, name_col, xc, yc, [r["tour"]], tr("the tour", "الجولة"), tag="t")
            if len(r["improvement"]):
                with st.expander(tr("What each step of the search bought",
                                    "ما اشترته كل خطوة من البحث")):
                    _table(_flat(r["improvement"]))
            for n_ in r["note"]:
                st.info(n_)
            note = " ".join(r["note"])
            sheets[tr("tour", "الجولة")] = r["legs"]
            meth, refs = _methodology("tsp", module=sur, tag="t", n=len(g), length=r["length"],
                                      bound=r["lower bound"], gap=r["gap %"],
                                      proved=r["proved optimal"],
                                      stages=list(r["improvement"].itertuples(index=False,
                                                                              name=None)))
    with tab2:
        c1, c2 = st.columns(2)
        dcol = c1.selectbox(tr("Load per stop", "الحمولة لكل محطة"),
                            [c for c in num if c not in (xc, yc)], key="or_sc_r_d")
        cap = c2.number_input(tr("Vehicle capacity", "سعة المركبة"),
                              value=float(max(g[dcol].max() * 2, 1.0)), min_value=0.01,
                              key="or_sc_r_c")
        try:
            v = su.vrp(D, g[dcol].to_numpy(float), capacity=float(cap),
                       depot=str(g[name_col].iloc[0]))
        except (ValueError, KeyError, TypeError) as ex_:
            st.error(str(ex_))
            v = None
        if v is not None:
            m1, m2, m3 = st.columns(3)
            m1.metric(tr("Vehicles used", "المركبات المستخدَمة"), str(v["vehicles used"]))
            m2.metric(tr("Capacity alone would need", "السعة وحدها تتطلب"),
                      str(v["minimum vehicles"]))
            m3.metric(tr("Total distance", "المسافة الكلية"), f"{v['total']:,.1f}")
            _table(_flat(v["table"]))
            _sc_route_chart(g, name_col, xc, yc, v["routes"],
                            tr("the routes", "المسارات"), tag="v",
                            depot=str(g[name_col].iloc[0]))
            for n_ in v["note"]:
                st.info(n_)
            note = (note + " " + " ".join(v["note"])).strip()
            sheets[tr("routes", "المسارات")] = v["table"]
            m2_, r2_ = _methodology("vrp", module=sur, tag="v", customers=len(g) - 1,
                                    vehicles=v["vehicles used"], total=v["total"],
                                    bound=v["lower bound"], k_min=v["minimum vehicles"],
                                    util=float(v["table"]["utilisation %"].mean()))
            meth = (meth + "\n\n" + m2_) if meth else m2_
            refs = list(refs) + [x for x in r2_ if x not in refs]
    if not sheets:
        return
    _insight(note)
    _code(sur.code("vrp"), "or_sc_r_code")
    sheets[tr("distances", "المسافات")] = D.round(3)
    _exports(sheets, "routing", "or_sc_r", meth, refs, note,
             tr("Routing", "التوجيه"))


def _sc_route_chart(g, name_col, xc, yc, routes, title, tag="t", depot=None):
    fig = go.Figure()
    pos = {str(r[name_col]): (float(r[yc]), float(r[xc])) for _, r in g.iterrows()}
    for k, route in enumerate(routes):
        seq = list(route)
        if depot is not None:
            seq = [depot] + [s for s in seq if s != depot] + [depot]
        elif seq and seq[0] != seq[-1]:
            seq = seq + [seq[0]]
        xs = [pos[s][0] for s in seq if s in pos]
        ys = [pos[s][1] for s in seq if s in pos]
        fig.add_scatter(x=xs, y=ys, mode="lines+markers",
                        name=tr(f"vehicle {k + 1}", f"المركبة {k + 1}") if len(routes) > 1
                        else title,
                        line=dict(color=PAL[k % len(PAL)], width=2),
                        marker=dict(size=8))
    allx = [pos[s][0] for s in pos]
    ally = [pos[s][1] for s in pos]
    fig.add_scatter(x=allx, y=ally, mode="text", text=list(pos), textposition="top center",
                    showlegend=False, textfont=dict(size=9))
    if depot is not None and depot in pos:
        fig.add_scatter(x=[pos[depot][0]], y=[pos[depot][1]], mode="markers",
                        name=tr("depot", "المستودع"),
                        marker=dict(size=16, color="#111", symbol="square"))
    ch.style_academic(fig, title, x_title="", y_title="", rtl=is_ar())
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    _chart(fig, f"or_sc_r_fig_{tag}", "routes")


def _sc_site(guided):
    if guided:
        st.info(tr(
            "Five models that all choose where to build, and disagree about what 'best' means. "
            "The p-median minimises total travel, which is the utilitarian answer and can leave "
            "one village far out. The p-center minimises the worst distance anybody faces, which "
            "is the equitable answer and costs more in total. Set covering asks the smallest "
            "number of sites that puts everyone inside a radius; maximal covering asks how much "
            "of the demand a fixed budget can reach. The uncapacitated plant problem chooses the "
            "number of sites itself, by trading the cost of opening against the cost of "
            "travelling. Run at least two and compare: the gap between them is the price of "
            "whichever fairness criterion you chose, and it is a number worth putting in front of "
            "a decision maker rather than settling silently.",
            "خمسة أنماذج كلها تختار أين نبني، وتتخالف في معنى «الأفضل». فالوسيط-p يُصغّر إجمالي "
            "الانتقال، وهو الجواب النفعي وقد يترك قريةً بعيدة. والمركز-p يُصغّر أسوأ مسافةٍ يواجهها "
            "أحد، وهو الجواب العدالي ويكلّف أكثر في المجموع. والتغطية الشاملة تسأل عن أصغر عددٍ من "
            "المواقع يُدخل الجميع في نصف قطر؛ والتغطية القصوى تسأل كم من الطلب تبلغه ميزانية "
            "ثابتة. ومسألة المنشآت غير المقيَّدة بالسعة تختار عدد المواقع بنفسها، مقايضةً بين كلفة "
            "الفتح وكلفة الانتقال. فشغّل اثنين على الأقل وقارن: فالفرق بينهما هو ثمن معيار العدالة "
            "الذي اخترتَه، وهو رقمٌ يستحق أن يوضع أمام صانع القرار لا أن يُحسَم صمتاً."))
    dd, dem, fx = smp.collection_sites_demo()
    g = _grid(dd.reset_index(names=tr("client", "العميل")), "or_sc_s_m", height=300,
              label=tr("Distance from each client (rows) to each candidate site (columns).",
                       "المسافة من كل عميل (صفوف) إلى كل موقعٍ مرشّح (أعمدة)."))
    cid = g.columns[0]
    D = g.set_index(cid)
    D = D[[c for c in D.columns if pd.api.types.is_numeric_dtype(D[c])]]
    if D.empty:
        st.error(tr("No numeric distance columns.", "لا أعمدة مسافاتٍ عددية."))
        return
    kind = st.selectbox(tr("Model", "الأنموذج"),
                        ["p-median", "p-center", "set-covering", "maximal-covering", "uflp"],
                        key="or_sc_s_k",
                        format_func=lambda k: {
                            "p-median": tr("p-median — least total travel",
                                           "الوسيط-p — أقل انتقالٍ كلي"),
                            "p-center": tr("p-center — least worst distance",
                                           "المركز-p — أقل أسوأ مسافة"),
                            "set-covering": tr("set covering — fewest sites to reach everyone",
                                               "التغطية الشاملة — أقل المواقع لبلوغ الجميع"),
                            "maximal-covering": tr("maximal covering — most demand on a budget",
                                                   "التغطية القصوى — أكبر طلبٍ بميزانية"),
                            "uflp": tr("plant location — it chooses how many",
                                       "تحديد المنشآت — يختار العدد بنفسه")}[k])
    c1, c2 = st.columns(2)
    p = rad = None
    if kind in ("p-median", "p-center", "maximal-covering"):
        p = c1.number_input(tr("How many sites", "كم موقعاً"), 1, max(len(D.columns), 1),
                            min(2, len(D.columns)), key="or_sc_s_p")
    if kind in ("set-covering", "maximal-covering"):
        rad = c2.number_input(tr("Acceptable distance", "المسافة المقبولة"),
                              value=float(np.percentile(D.to_numpy(), 35).round(0)),
                              min_value=0.01, key="or_sc_s_r")
    wt = None
    if kind != "set-covering":
        use_w = st.checkbox(tr("Weight clients by demand", "رجّح العملاء بالطلب"), True,
                            key="or_sc_s_w")
        if use_w:
            wt = dem.reindex(D.index).fillna(float(dem.mean())).to_numpy(float)
    fixed = fx.reindex(D.columns).fillna(float(fx.mean())).to_numpy(float) \
        if kind == "uflp" else None
    try:
        r = su.location(D, p=int(p) if p else None, kind=kind, demand=wt, radius=rad, fixed=fixed)
    except (ValueError, KeyError, TypeError) as ex_:
        st.error(str(ex_))
        return
    asg = r["assignment"]
    worst = float(r.get("max distance", asg["distance"].max()))
    mean = float(np.average(asg["distance"],
                            weights=asg["demand"] if "demand" in asg else None))
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(tr("Sites opened", "المواقع المفتوحة"), str(len(r["opened"])))
    m2.metric(r["objective name"], f"{r['objective']:,.1f}")
    m3.metric(tr("Worst distance", "أسوأ مسافة"), f"{worst:,.1f}")
    m4.metric(tr("Average distance", "متوسط المسافة"), f"{mean:,.1f}",
              delta=f"{r['coverage %']:.1f}%" if "coverage %" in r else None,
              delta_color="off")
    st.success(tr("Opened: ", "المفتوح: ") + "، ".join(map(str, r["opened"])))
    _table(_flat(asg))
    _sc_site_chart(r, D, worst, rad)
    if kind in ("p-median", "p-center"):
        with st.expander(tr("The price of equity — both objectives side by side",
                            "ثمن العدالة — الدالتان جنباً إلى جنب")):
            try:
                a = su.location(D, p=int(p), kind="p-median", demand=wt)
                b = su.location(D, p=int(p), kind="p-center", demand=wt)
                cmp_ = pd.DataFrame({
                    tr("objective", "الدالة"): [tr("least total", "أقل إجمالي"),
                                                tr("least worst", "أقل أسوأ")],
                    tr("opened", "المفتوح"): [", ".join(map(str, a["opened"])),
                                              ", ".join(map(str, b["opened"]))]})
                ta = float(a["assignment"]["weighted distance"].sum())
                tb = float(b["assignment"]["weighted distance"].sum())
                wa, wb = float(a["max distance"]), float(b["max distance"])
                cmp_[tr("total travel", "الانتقال الكلي")] = [ta, tb]
                cmp_[tr("worst distance", "أسوأ مسافة")] = [wa, wb]
                _table(_flat(cmp_))
                extra = 100 * (tb - ta) / max(ta, 1e-9)
                saved = 100 * (wa - wb) / max(wa, 1e-9)
                st.caption(tr(
                    f"Equity costs {extra:.1f}% more total travel and cuts the worst distance by "
                    f"{saved:.1f}%. Neither number is the right answer; the choice between them is "
                    "a judgement about who bears the inconvenience, and it belongs to the decision "
                    "maker and not to the model.",
                    f"تكلّف العدالة {extra:.1f}% زيادةً في الانتقال الكلي وتخفض أسوأ مسافة بـ"
                    f"{saved:.1f}%. ولا أحد الرقمين هو الجواب الصحيح؛ فالاختيار بينهما حكمٌ على من "
                    "يتحمّل المشقة، وهو لصانع القرار لا للأنموذج."))
            except (ValueError, KeyError, TypeError):
                st.caption(tr("The comparison could not be run on this data.",
                              "لم يتسنَّ إجراء المقارنة على هذه البيانات."))
    for n_ in r["note"]:
        st.info(n_)
    note = " ".join(r["note"])
    _insight(note)
    meth, refs = _methodology("location", module=sur, tag="s", kind=kind,
                              opened=list(r["opened"]), sites=len(D.columns),
                              clients=len(D.index), objective=r["objective"],
                              obj_name=r["objective name"], worst=worst, average=mean,
                              coverage=r.get("coverage %"))
    _code(sur.code("location"), "or_sc_s_code")
    _exports({tr("assignment", "التخصيص"): r["assignment"],
              tr("distances", "المسافات"): D.round(3)}, "location", "or_sc_s", meth, refs, note,
             tr("Facility location", "تحديد المواقع"))


def _sc_site_chart(r, D, worst, rad):
    a = r["assignment"]
    fig = go.Figure()
    sites = list(dict.fromkeys(a.iloc[:, 1]))
    for k, s in enumerate(sites):
        m = a.iloc[:, 1] == s
        fig.add_bar(y=a.loc[m].iloc[:, 0].astype(str), x=a.loc[m].iloc[:, 2],
                    name=str(s), orientation="h", marker_color=PAL[k % len(PAL)])
    if rad is not None:
        fig.add_vline(x=float(rad), line=dict(color="#c0392b", dash="dash"),
                      annotation_text=tr("acceptable", "المقبول"))
    fig.add_vline(x=float(worst), line=dict(color="#111", dash="dot"),
                  annotation_text=tr("worst", "الأسوأ"))
    ch.style_academic(fig, tr("Each client and the site that serves it",
                              "كل عميل والموقع الذي يخدمه"),
                      x_title=tr("distance", "المسافة"), y_title="", rtl=is_ar())
    fig.update_layout(height=max(320, 22 * len(a)))
    _chart(fig, "or_sc_s_fig", "location")


def _sc_lot(guided):
    if guided:
        st.info(tr(
            "How much to produce in each period, and when to produce nothing at all. The economic "
            "order quantity is the familiar answer and it is the wrong tool here, for a structural "
            "reason rather than a numerical one: it assumes demand arrives as a steady stream, so "
            "it cannot see that producing just before a peak is cheap and just after one is "
            "expensive. Where demand is a harvest or a contract schedule, that assumption fails "
            "exactly where the money is. Wagner and Whitin solved the uneven case exactly, and "
            "their insight is that a production run always covers whole periods and never part of "
            "one — so only the cut points have to be searched, and an exact answer becomes cheap.",
            "كم نُنتج في كل فترة، ومتى لا نُنتج شيئاً البتة. والكمية الاقتصادية للطلب هي الجواب "
            "المألوف وهي الأداة الخاطئة هنا، لسببٍ بنيوي لا عددي: فهي تفترض أن الطلب يصل تياراً "
            "ثابتاً، فلا ترى أن الإنتاج قُبيل الذروة رخيص وبُعيدها غالٍ. وحيث يكون الطلب حصاداً أو "
            "جدول تعاقد يخفق ذلك الافتراض في الموضع الذي فيه المال بالضبط. وقد حلّ فاجنر وويتن "
            "الحالة غير المنتظمة بالضبط، ومُلتَقطهما أن دفعة الإنتاج تغطي دائماً فتراتٍ كاملة ولا "
            "تغطي جزءاً من فترة — فلا يلزم إلا البحث في نقاط القطع، فيصير الجواب الدقيق رخيصاً."))
    g = _grid(smp.seasonal_demand_demo(), "or_sc_l_m", height=300,
              label=tr("One row per period, in order.", "صفٌّ لكل فترة، بالترتيب."))
    num = [c for c in g.columns if pd.api.types.is_numeric_dtype(g[c])]
    txt = [c for c in g.columns if c not in num]
    if not num:
        st.error(tr("No numeric demand column.", "لا عمود طلبٍ عددي."))
        return
    c1, c2, c3 = st.columns(3)
    dcol = c1.selectbox(tr("Demand", "الطلب"), num, key="or_sc_l_d")
    setup = c2.number_input(tr("Cost of a production run", "كلفة دفعة الإنتاج"), value=900.0,
                            min_value=0.0, key="or_sc_l_s")
    hold = c3.number_input(tr("Holding cost per unit per period", "كلفة تخزين الوحدة في الفترة"),
                           value=3.0, min_value=0.0, key="or_sc_l_h")
    c4, c5 = st.columns(2)
    unit = c4.number_input(tr("Unit production cost (optional)", "كلفة إنتاج الوحدة (اختياري)"),
                           value=0.0, min_value=0.0, key="or_sc_l_u")
    use_cap = c5.checkbox(tr("Impose a capacity per period", "افرض سعةً للفترة"), False,
                          key="or_sc_l_cc")
    cap = None
    if use_cap:
        cap = c5.number_input(tr("Capacity", "السعة"), value=float(g[dcol].max()),
                              min_value=0.01, key="or_sc_l_cv")
    try:
        r = su.wagner_whitin(g[dcol], setup=float(setup), holding=float(hold),
                             unit_cost=float(unit), capacity=cap,
                             periods=g[txt[0]] if txt else None)
    except (ValueError, KeyError, TypeError) as ex_:
        st.error(str(ex_))
        return
    m1, m2, m3, m4 = st.columns(4)
    cost = float(r["total"])
    m1.metric(tr("Total cost", "الكلفة الكلية"), f"{cost:,.0f}")
    m2.metric(tr("Production runs", "دفعات الإنتاج"), f"{r['setups']} / {len(g)}")
    m3.metric(tr("Peak stock", "ذروة المخزون"), f"{r['table']['closing stock'].max():,.0f}")
    best_rule = float(r["comparison"]["cost"].iloc[1:].min())
    m4.metric(tr("Saved vs the best rule of thumb", "التوفير على أفضل قاعدة"),
              f"{best_rule - cost:,.0f}",
              delta=f"{100 * (best_rule - cost) / max(best_rule, 1e-9):.1f}%")
    _table(_flat(r["table"]))
    _sc_lot_chart(r)
    with st.expander(tr("Against the rules of thumb", "في مقابل القواعد الشائعة")):
        _table(_flat(r["comparison"]))
        st.caption(tr(
            "Lot-for-lot produces to order every period and pays every setup; one big run pays a "
            "single setup and carries the stock all year. The exact plan is not a compromise "
            "between them — it produces in exactly the periods where the saved holding outweighs "
            "the extra setup, which no rule of thumb can locate without looking at the demand.",
            "الإنتاج حسب الطلب يُنتج كل فترة ويدفع كل تجهيز؛ والدفعة الواحدة تدفع تجهيزاً واحداً "
            "وتحمل المخزون العام كله. والخطة الدقيقة ليست وسطاً بينهما — بل تُنتج في الفترات التي "
            "يرجح فيها التخزين الموفَّر على التجهيز الزائد بالضبط، وهو ما لا تستطيع قاعدةٌ شائعة "
            "تحديده دون النظر في الطلب."))
    for n_ in r["note"]:
        st.info(n_)
    note = " ".join(r["note"])
    _insight(note)
    meth, refs = _methodology("lotsize", module=sur, tag="l", periods=len(g), setups=r["setups"],
                              cost=cost, alt_cost=best_rule,
                              saving=best_rule - cost, capacity=cap)
    _code(sur.code("lotsize"), "or_sc_l_code")
    _exports({tr("plan", "الخطة"): r["table"],
              tr("comparison", "المقارنة"): r["comparison"]}, "lotsizing", "or_sc_l", meth, refs,
             note, tr("Dynamic lot-sizing", "تحديد حجم الدفعة الدينامي"))


def _sc_lot_chart(r):
    t = r["table"]
    per = t.iloc[:, 0].astype(str)
    fig = go.Figure()
    fig.add_bar(x=per, y=t["demand"], name=tr("demand", "الطلب"), marker_color="#b0b7c3")
    fig.add_bar(x=per, y=t["produce"], name=tr("produce", "الإنتاج"), marker_color=PAL[0])
    fig.add_scatter(x=per, y=t["closing stock"], name=tr("stock carried", "المخزون المحمول"),
                    mode="lines+markers", line=dict(color=PAL[2], width=2), yaxis="y2")
    ch.style_academic(fig, tr("The plan: when to run, and what it carries",
                              "الخطة: متى نُنتج وما تحمله"),
                      x_title=tr("period", "الفترة"), y_title=tr("units", "الوحدات"), rtl=is_ar())
    fig.update_layout(barmode="group",
                      yaxis2=dict(title=tr("stock", "المخزون"), overlaying="y", side="right",
                                  showgrid=False))
    _chart(fig, "or_sc_l_fig", "lotsize")


def _sc_sched(guided):
    if guided:
        st.info(tr(
            "Sequencing jobs through machines. A flow shop sends every job down the same path — "
            "wash, grade, pack — and for exactly two machines Johnson's rule gives the proved "
            "optimum with no search at all. Three machines break the argument and the problem "
            "becomes NP-hard; that boundary is sharp and worth knowing before promising an optimal "
            "schedule for a real line. A job shop lets each job take its own route, which is where "
            "the difficulty lives: every pair of jobs on every machine is a separate yes-or-no "
            "about who goes first. Both pages report a lower bound, so an unproved answer carries "
            "the room left beside it rather than being called optimal.",
            "ترتيب المهامّ على الآلات. ورشة التدفق تُرسل كل مهمة في المسار نفسه — غسلٌ فتدريجٌ "
            "فتعبئة — ولآلتين بالضبط تعطي قاعدة جونسون الأمثلَ المبرهَن دون بحثٍ البتة. وثلاث آلات "
            "تكسر الحجة فتصير المسألة صعبة من الصنف NP؛ وذلك حدٌّ حادّ يستحق معرفته قبل الوعد "
            "بجدولٍ أمثل لخط إنتاجٍ حقيقي. وورشة المهامّ تدع كل مهمة تسلك مسارها، وهناك تسكن "
            "الصعوبة: فكل زوج مهامّ على كل آلة سؤال نعم-أو-لا منفصل عن الأسبق. وكلتا الصفحتين "
            "تُعلن حدّاً أدنى، فيحمل الجوابُ غير المبرهَن الفسحةَ الباقية بجانبه لا أن يُسمّى أمثل."))
    tab1, tab2 = st.tabs([tr("➡️ One path (flow shop)", "➡️ مسار واحد"),
                          tr("🔀 Each its own path (job shop)", "🔀 لكلٍّ مساره")])
    flow, routes, durations = smp.packing_line_demo()
    with tab1:
        g = _grid(pd.DataFrame(flow, columns=[tr("wash", "غسل"), tr("grade", "تدريج"),
                                              tr("pack", "تعبئة")]),
                  "or_sc_h_m", height=280,
                  label=tr("One row per job, one column per machine, in the order they are used.",
                           "صفٌّ لكل مهمة، وعمودٌ لكل آلة، بترتيب استخدامها."))
        P = g[[c for c in g.columns if pd.api.types.is_numeric_dtype(g[c])]]
        method = st.radio(tr("Method", "الطريقة"), ["auto", "johnson", "neh", "exact"],
                          horizontal=True, key="or_sc_h_me",
                          format_func=lambda m: {"auto": tr("choose for me", "اختر عني"),
                                                 "johnson": tr("Johnson (2 machines)",
                                                               "جونسون (آلتان)"),
                                                 "neh": tr("NEH insertion", "إدراج NEH"),
                                                 "exact": tr("enumerate (small only)",
                                                             "تعداد (للصغير فقط)")}[m])
        try:
            r = su.flow_shop(P, method=method)
        except (ValueError, KeyError, TypeError) as ex_:
            st.error(str(ex_))
            r = None
        if r is not None:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric(tr("Makespan", "زمن الإنجاز"), f"{r['makespan']:,.1f}")
            m2.metric(tr("Lower bound", "الحدّ الأدنى"), f"{r['lower bound']:,.1f}")
            gap = 100 * (r["makespan"] - r["lower bound"]) / max(r["lower bound"], 1e-9)
            idle_pct = 100 * r["idle"] / max(r["makespan"] * P.shape[1], 1e-9)
            m3.metric(tr("Proved optimal?", "مُبرهَن؟"),
                      tr("yes", "نعم") if r["proved optimal"] else f"≤ {gap:.1f}%")
            m4.metric(tr("Machine idle time", "زمن عطالة الآلات"),
                      f"{r['idle']:,.1f}", delta=f"{idle_pct:.0f}%", delta_color="inverse")
            st.success(tr("Order: ", "الترتيب: ") + " → ".join(map(str, r["order"])))
            _sc_gantt(r["gantt"], tr("The line, machine by machine", "الخط، آلةً آلة"), "h")
            _table(_flat(r["gantt"]))
            for n_ in r["note"]:
                st.info(n_)
            note = " ".join(r["note"])
            _insight(note)
            meth, refs = _methodology("flowshop", module=sur, tag="h", jobs=len(P),
                                      machines=P.shape[1], makespan=r["makespan"],
                                      bound=r["lower bound"], proved=r["proved optimal"],
                                      method=r["method"], idle=r["idle"], idle_pct=idle_pct)
            _code(sur.code("flowshop"), "or_sc_h_code")
            _exports({tr("schedule", "الجدول"): r["gantt"]}, "flowshop", "or_sc_h", meth, refs,
                     note, tr("Flow shop", "ورشة التدفق"))
    with tab2:
        st.caption(tr(
            "Each row is a job: the machines it visits, in order, and how long it spends on each. "
            "Machines are numbered from 1.",
            "كل صفٍّ مهمة: الآلات التي تزورها بالترتيب، والمدة على كل منها. والآلات مرقّمة من 1."))
        rt = _grid(pd.DataFrame({tr("route", "المسار"): [" ".join(str(k + 1) for k in r_)
                                                         for r_ in routes],
                                 tr("durations", "المدد"): [" ".join(str(int(x)) for x in row)
                                                            for row in durations]}),
                   "or_sc_j_m", height=220)
        try:
            R = [[int(k) - 1 for k in str(s).split()] for s in rt.iloc[:, 0]]
            P2 = [[float(x) for x in str(s).split()] for s in rt.iloc[:, 1]]
        except ValueError:
            st.error(tr("Routes and durations must be whole numbers separated by spaces.",
                        "المسارات والمدد أعدادٌ مفصولة بمسافات."))
            return
        lim = st.slider(tr("Seconds to search", "ثواني البحث"), 5, 120, 30, key="or_sc_j_t")
        try:
            j = su.job_shop(R, P2, time_limit=int(lim))
        except (ValueError, KeyError, TypeError) as ex_:
            st.error(str(ex_))
            return
        m1, m2, m3 = st.columns(3)
        m1.metric(tr("Makespan", "زمن الإنجاز"), f"{j['makespan']:,.1f}")
        m2.metric(tr("Lower bound", "الحدّ الأدنى"), f"{j['lower bound']:,.1f}")
        jgap = 100 * (j["makespan"] - j["lower bound"]) / max(j["lower bound"], 1e-9)
        nmach = max(max(x) for x in R) + 1
        nbin = nmach * len(R) * (len(R) - 1) // 2
        m3.metric(tr("Proved optimal?", "مُبرهَن؟"),
                  tr("yes", "نعم") if j["proved optimal"] else f"≤ {jgap:.1f}%")
        _sc_gantt(j["gantt"], tr("The shop, machine by machine", "الورشة، آلةً آلة"), "j")
        _table(_flat(j["gantt"]))
        for n_ in j["note"]:
            st.info(n_)
        note = " ".join(j["note"])
        _insight(note)
        meth, refs = _methodology("jobshop", module=sur, tag="j", jobs=len(R),
                                  machines=nmach, makespan=j["makespan"],
                                  bound=j["lower bound"], proved=j["proved optimal"],
                                  binaries=nbin)
        _code(sur.code("jobshop"), "or_sc_j_code")
        _exports({tr("schedule", "الجدول"): j["gantt"]}, "jobshop", "or_sc_j", meth, refs, note,
                 tr("Job shop", "ورشة المهامّ"))


def _sc_gantt(gt, title, tag):
    fig = go.Figure()
    machines = list(dict.fromkeys(gt["machine"]))
    jobs = list(dict.fromkeys(gt["job"]))
    for _, row in gt.iterrows():
        k = jobs.index(row["job"])
        fig.add_shape(type="rect", x0=float(row["start"]), x1=float(row["finish"]),
                      y0=machines.index(row["machine"]) - 0.36,
                      y1=machines.index(row["machine"]) + 0.36,
                      fillcolor=PAL[k % len(PAL)], line=dict(color="white", width=1),
                      layer="below")
        fig.add_annotation(x=(float(row["start"]) + float(row["finish"])) / 2,
                           y=machines.index(row["machine"]), text=str(row["job"]),
                           showarrow=False, font=dict(size=9, color="white"))
    fig.add_scatter(x=[float(gt["finish"].max())], y=[0], mode="markers",
                    marker=dict(opacity=0), showlegend=False)
    ch.style_academic(fig, title, x_title=tr("time", "الزمن"), y_title="", rtl=is_ar())
    fig.update_yaxes(tickmode="array", tickvals=list(range(len(machines))),
                     ticktext=[str(m) for m in machines], range=[-0.6, len(machines) - 0.4])
    fig.update_xaxes(range=[0, float(gt["finish"].max()) * 1.02])
    fig.update_layout(height=max(280, 60 * len(machines)))
    _chart(fig, f"or_sc_{tag}_fig", "gantt")


def _sc_policy(guided):
    if guided:
        st.info(tr(
            "Two models in which somebody else decides. The bi-level model puts a subsidy, a tax "
            "or an administered price where it actually sits — in the farmer's objective, not as a "
            "constraint on the farmer's behaviour. Modelling it as a constraint assumes the "
            "response, and the whole purpose of a subsidy is to change what farmers choose to "
            "grow, so a model that holds the cropping pattern fixed cannot evaluate it. The "
            "network design model opens facilities and routes quantities at the same time, which "
            "is the right shape for anything divisible: a market can draw from two stores at "
            "once, and the question is how much from each.",
            "أنموذجان يقرّر فيهما شخصٌ آخر. فالأنموذج ذو المستويين يضع الدعم أو الضريبة أو السعر "
            "المُدار في موضعه الحقيقي — في دالة المزارع الهدفية، لا قيداً على سلوكه. ونمذجته قيداً "
            "تفترض الاستجابة، وغرض الدعم كله تغيير ما يختار المزارعون زراعته، فنموذجٌ يُثبّت النمط "
            "الزراعي لا يستطيع تقييمه. وأنموذج تصميم الشبكة يفتح المنشآت ويوجّه الكميات في الوقت "
            "نفسه، وهي الصيغة الصحيحة لكل ما هو قابل للقسمة: فالسوق قد يسحب من مخزنين معاً، "
            "والسؤال كم من كلٍّ منهما."))
    tab1, tab2 = st.tabs([tr("🏛️ A policy and its response", "🏛️ سياسةٌ واستجابتها"),
                          tr("🏭 Where to build and what to ship", "🏭 أين نبني وماذا نشحن")])
    with tab1:
        pol = smp.crop_policy_demo()
        g = _grid(pd.DataFrame({tr("crop", "المحصول"): pol["names"],
                                tr("margin per feddan", "الهامش للفدان"): pol["follower_obj"],
                                tr("land per feddan", "الأرض للفدان"): pol["A"][0],
                                tr("water per feddan", "المياه للفدان"): pol["A"][1],
                                tr("the leader values", "القائد يُقدّر"): pol["leader_values"],
                                tr("subsidy applies", "الدعم يُطبَّق"): pol["leader_cost"]}),
                  "or_sc_p_m", height=200,
                  label=tr("One row per crop. The last two columns say what the leader is trying "
                           "to raise and what the instrument is paid on.",
                           "صفٌّ لكل محصول. والعمودان الأخيران يبيّنان ما يسعى القائد لرفعه وما "
                           "تُدفع الأداة عليه."))
        c1, c2, c3 = st.columns(3)
        land = c1.number_input(tr("Land available", "الأرض المتاحة"), value=float(pol["b"][0]),
                               min_value=0.01, key="or_sc_p_b1")
        water = c2.number_input(tr("Water available", "المياه المتاحة"), value=float(pol["b"][1]),
                                min_value=0.01, key="or_sc_p_b2")
        hi = c3.number_input(tr("Largest instrument considered", "أكبر قيمةٍ للأداة"),
                             value=float(pol["policy_range"][1]), min_value=0.01,
                             key="or_sc_p_hi")
        steps = st.slider(tr("Grid resolution", "دقة الشبكة"), 21, 401, 97, step=4,
                          key="or_sc_p_st")
        try:
            num = [c for c in g.columns if pd.api.types.is_numeric_dtype(g[c])]
            r = su.bilevel(leader_values=g[num[3]].to_numpy(float),
                           follower_obj=g[num[0]].to_numpy(float),
                           A=[g[num[1]].to_numpy(float), g[num[2]].to_numpy(float)],
                           b=[float(land), float(water)],
                           policy_range=(0.0, float(hi)), steps=int(steps),
                           leader_cost=g[num[4]].to_numpy(float),
                           names=[str(x) for x in g.iloc[:, 0]])
        except (ValueError, KeyError, TypeError) as ex_:
            st.error(str(ex_))
            r = None
        if r is not None:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric(tr("Best instrument", "أفضل قيمةٍ للأداة"), f"{r['policy']:,.2f}")
            m2.metric(tr("Leader's objective", "دالة القائد"),
                      f"{r['best']['leader objective']:,.1f}")
            m3.metric(tr("Public cost", "الكلفة العامة"),
                      f"{r['best']['public cost']:,.1f}")
            m4.metric(tr("Behaviour changes at", "يتغير السلوك عند"),
                      str(len(r["switch points"])) + tr(" point(s)", " نقطة"))
            _sc_policy_chart(r)
            if r["switch points"]:
                st.warning(tr(
                    "The response is a step function, not a slope. The plan switches at "
                    + "، ".join(f"{s:.2f}" for s in r["switch points"]) +
                    " and nothing happens between those points. An elasticity estimated between "
                    "two steps is zero and one estimated across a step is enormous, and neither "
                    "describes the policy.",
                    "الاستجابة دالة درجية لا ميل. تنقلب الخطة عند "
                    + "، ".join(f"{s:.2f}" for s in r["switch points"]) +
                    " ولا يحدث شيء بين تلك النقاط. ومرونةٌ تُقدَّر بين درجتين تساوي صفراً، وأخرى "
                    "عبر درجة تساوي رقماً هائلاً، ولا واحدة منهما تصف السياسة."))
            else:
                st.warning(tr(
                    "The plan never changes anywhere in the range considered. The instrument is a "
                    "transfer, not an incentive: it moves money without moving behaviour. That "
                    "may be the intention, but it should be stated rather than discovered.",
                    "لا تتغير الخطة في أي موضعٍ من المدى المنظور. فالأداة تحويلٌ لا حافز: تُحرّك "
                    "المال ولا تُحرّك السلوك. وقد يكون ذلك هو المقصود، لكن ينبغي قوله لا اكتشافه."))
            _table(_flat(r["curve"]))
            for n_ in r["note"]:
                st.info(n_)
            note = " ".join(r["note"])
            _insight(note)
            flat = any((b_ - a_) > 0.33 * float(hi) for a_, b_ in
                       zip([0.0] + list(r["switch points"]),
                           list(r["switch points"]) + [float(hi)]))
            meth, refs = _methodology("bilevel", module=sur, tag="p", policy=r["policy"],
                                      leader=float(r["best"]["leader objective"]),
                                      cost=float(r["best"]["public cost"]),
                                      switches=r["switch points"], flat=flat)
            _code(sur.code("bilevel"), "or_sc_p_code")
            _exports({tr("response", "الاستجابة"): r["curve"]}, "bilevel", "or_sc_p", meth, refs,
                     note, tr("Bi-level policy", "سياسة ذات مستويين"))
    with tab2:
        nd = smp.supply_network_demo()
        pl = _grid(pd.DataFrame({tr("plant", "المنشأة"): nd["plants"],
                                 tr("fixed cost", "الكلفة الثابتة"): nd["fixed"],
                                 tr("capacity", "السعة"): nd["capacity"]}),
                   "or_sc_d_p", height=180,
                   label=tr("The candidate facilities.", "المنشآت المرشّحة."))
        mk = _grid(pd.DataFrame({tr("market", "السوق"): nd["markets"],
                                 tr("demand", "الطلب"): nd["demand"]}),
                   "or_sc_d_k", height=200, label=tr("The markets.", "الأسواق."))
        cst = _grid(pd.DataFrame(nd["supply_cost"], columns=nd["markets"]), "or_sc_d_c",
                    height=180, label=tr("Cost of shipping one unit, plant by market.",
                                         "كلفة شحن الوحدة، منشأةً في سوق."))
        try:
            r = su.network_design(
                fixed=pl.iloc[:, 1].to_numpy(float), capacity=pl.iloc[:, 2].to_numpy(float),
                supply_cost=cst[[c for c in cst.columns
                                 if pd.api.types.is_numeric_dtype(cst[c])]].to_numpy(float),
                demand=mk.iloc[:, 1].to_numpy(float),
                plants=[str(x) for x in pl.iloc[:, 0]], markets=[str(x) for x in mk.iloc[:, 0]])
        except (ValueError, KeyError, TypeError) as ex_:
            st.error(str(ex_))
            return
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(tr("Opened", "المفتوح"), f"{len(r['opened'])} / {len(pl)}")
        m2.metric(tr("Total cost", "الكلفة الكلية"), f"{r['total']:,.0f}")
        m3.metric(tr("Fixed", "ثابتة"), f"{r['fixed']:,.0f}",
                  delta=f"{100 * r['fixed'] / max(r['total'], 1e-9):.0f}%")
        m4.metric(tr("Transport", "النقل"), f"{r['transport']:,.0f}",
                  delta=f"{100 * r['transport'] / max(r['total'], 1e-9):.0f}%")
        st.success(tr("Opened: ", "المفتوح: ") + "، ".join(map(str, r["opened"])))
        _table(_flat(r["table"]))
        _sc_design_chart(r)
        with st.expander(tr("The shipping plan", "خطة الشحن")):
            _table(_flat(r["flows"]))
        for n_ in r["note"]:
            st.info(n_)
        note = " ".join(r["note"])
        _insight(note)
        t_ = r["table"]
        open_rows = t_[t_["open"].astype(bool)] if "open" in t_ else t_
        slack = float((open_rows["capacity"] - open_rows["shipped"]).sum())
        opencap = float(open_rows["capacity"].sum())
        meth, refs = _methodology("design", module=sur, tag="d", opened=len(r["opened"]),
                                  total_sites=len(pl), cost=r["total"], fixed=r["fixed"],
                                  transport=r["transport"], slack=slack,
                                  slack_pct=100 * slack / max(opencap, 1e-9))
        _code(sur.code("design"), "or_sc_d_code")
        _exports({tr("facilities", "المنشآت"): r["table"],
                  tr("flows", "التدفقات"): r["flows"]}, "network_design", "or_sc_d", meth, refs,
                 note, tr("Network design", "تصميم الشبكة"))


def _sc_policy_chart(r):
    c = r["curve"]
    crops = [x for x in c.columns if x not in ("policy", "leader objective", "follower objective",
                                               "public cost", "value per pound spent")]
    fig = go.Figure()
    for k, cr in enumerate(crops):
        fig.add_scatter(x=c["policy"], y=c[cr], name=str(cr), mode="lines",
                        line=dict(color=PAL[k % len(PAL)], width=2, shape="hv"))
    for s in r["switch points"]:
        fig.add_vline(x=float(s), line=dict(color="#c0392b", dash="dash"))
    fig.add_vline(x=float(r["policy"]), line=dict(color="#111", dash="dot"),
                  annotation_text=tr("chosen", "المختار"))
    ch.style_academic(fig, tr("How the farm responds — a step, not a slope",
                              "كيف تستجيب المزرعة — درجةٌ لا ميل"),
                      x_title=tr("instrument", "الأداة"), y_title=tr("area", "المساحة"),
                      rtl=is_ar())
    _chart(fig, "or_sc_p_fig", "bilevel")


def _sc_design_chart(r):
    t = r["table"]
    fig = go.Figure()
    fig.add_bar(x=t["plant"].astype(str), y=t["shipped"], name=tr("shipped", "المشحون"),
                marker_color=PAL[0])
    fig.add_bar(x=t["plant"].astype(str), y=(t["capacity"] - t["shipped"]).clip(lower=0),
                name=tr("spare capacity", "السعة الفائضة"), marker_color="#d5d9e0")
    ch.style_academic(fig, tr("What each open facility carries, and what it does not",
                              "ما تحمله كل منشأةٍ مفتوحة وما لا تحمله"),
                      x_title="", y_title=tr("units", "الوحدات"), rtl=is_ar())
    fig.update_layout(barmode="stack")
    _chart(fig, "or_sc_d_fig", "design")


# ==========================================================
# 17. complex systems
# ==========================================================
def _cx_page(guided):
    sub = st.radio(tr("Step", "الخطوة"),
                   ["dynamics", "loops", "validate", "agents", "network", "automata"],
                   horizontal=True, key="or_cx_sub",
                   format_func=lambda s: {
                       "dynamics": tr("📈 Stocks & flows", "📈 المخزونات والتدفقات"),
                       "loops": tr("🔄 Feedback loops", "🔄 حلقات التغذية"),
                       "validate": tr("🧪 Believe it?", "🧪 أنصدّقه؟"),
                       "agents": tr("👥 Agents", "👥 الوكلاء"),
                       "network": tr("🕸️ Networks", "🕸️ الشبكات"),
                       "automata": tr("⬛ Automata", "⬛ الأوتوماتا")}[s])
    {"dynamics": _cx_dyn, "loops": _cx_loops, "validate": _cx_valid, "agents": _cx_agents,
     "network": _cx_net, "automata": _cx_auto}[sub](guided)


def _cx_model(key):
    """The chosen library model with the parameters the user has edited, as a Model."""
    name = st.selectbox(tr("Model", "الأنموذج"),
                        ["food_security", "nexus", "population", "bullwhip"], key=f"{key}_m",
                        format_func=lambda n: {
                            "food_security": tr("food security", "الأمن الغذائي"),
                            "nexus": tr("water–food–energy nexus", "ترابط المياه والغذاء والطاقة"),
                            "population": tr("population", "السكان"),
                            "bullwhip": tr("supply chain (bullwhip)", "سلسلة التوريد (أثر السوط)")
                        }[n])
    base = sdn.library(name)
    with st.expander(tr("The parameters — every one is a plausible figure, not an estimate",
                        "المعلمات — كلٌّ منها رقمٌ معقول لا تقدير"), expanded=False):
        pr = _grid(pd.DataFrame({tr("parameter", "المعلمة"): list(base.params),
                                 tr("value", "القيمة"): [float(v) for v in base.params.values()]}),
                   f"{key}_p", height=min(300, 60 + 35 * len(base.params)))
        over = {str(k): float(v) for k, v in zip(pr.iloc[:, 0], pr.iloc[:, 1])}
    return sdn.library(name, **over), name


def _cx_dyn(guided):
    if guided:
        st.info(tr(
            "A system dynamics model says behaviour comes from structure: stocks accumulate, flows "
            "depend on the stocks, and the feedback between them produces the curve. Nothing is "
            "fitted to the curve — which is the point, because a model that reproduces history "
            "only because it was fitted to history tells you nothing about a policy that moves "
            "the system off that history. What a run gives you is an argument about which "
            "feedback dominates when, and it should be read beside the tests on the next page "
            "rather than on its own.",
            "تقول ديناميكا النظم إن السلوك ينشأ من البنية: المخزونات تتراكم، والتدفقات تتوقف "
            "عليها، والتغذية الراجعة بينها تُنتج المنحنى. ولا شيء مُلائَم على المنحنى — وتلك هي "
            "الفكرة، لأن نموذجاً يُعيد إنتاج التاريخ لأنه لوئم عليه لا يقول شيئاً عن سياسةٍ تُزيح "
            "النظام عن ذلك التاريخ. والذي يعطيه التشغيل حجةٌ عن أي تغذيةٍ راجعة تهيمن ومتى، "
            "وينبغي قراءته بجانب اختبارات الصفحة التالية لا وحده."))
    tab1, tab2 = st.tabs([tr("📈 Run a model", "📈 شغّل أنموذجاً"),
                          tr("🌊 The bullwhip", "🌊 أثر السوط")])
    with tab1:
        m, name = _cx_model("or_cx_d")
        c1, c2, c3 = st.columns(3)
        horizon = c1.number_input(tr("Horizon (periods)", "الأفق (فترات)"), 1.0, 500.0, 30.0,
                                  key="or_cx_d_h")
        dt = c2.select_slider(tr("Time step", "الخطوة الزمنية"),
                              [1.0, 0.5, 0.25, 0.125, 0.0625], value=0.25, key="or_cx_d_dt")
        method = c3.radio(tr("Integration", "التكامل"), ["rk4", "euler"], horizontal=True,
                          key="or_cx_d_me",
                          format_func=lambda x: tr("Runge-Kutta 4", "رونغ-كوتا 4") if x == "rk4"
                          else tr("Euler", "أويلر"))
        try:
            r = sdn.simulate(m, float(horizon), dt=float(dt), method=method)
        except (ValueError, ZeroDivisionError, OverflowError) as ex_:
            st.error(str(ex_))
            return
        m1, m2, m3 = st.columns(3)
        m1.metric(tr("Stocks", "المخزونات"), str(len(m.stocks)))
        m2.metric(tr("Flows", "التدفقات"), str(len(m.flows)))
        m3.metric(tr("Step-halving error", "خطأ مناصفة الخطوة"), f"{r['step error']:.3%}",
                  delta=tr("integration, not system", "تكامل لا نظام")
                  if r["step error"] > 1e-3 else tr("negligible", "مهمَل"),
                  delta_color="inverse" if r["step error"] > 1e-3 else "normal")
        _cx_path_chart(r["path"], list(m.stocks), "d")
        if m.auxiliaries:
            _cx_path_chart(r["path"], list(m.auxiliaries), "da",
                           title=tr("What the stocks imply", "ما تقتضيه المخزونات"))
        with st.expander(tr("The paths, period by period", "المسارات، فترةً فترة")):
            _table(_flat(r["path"].round(4)))
        with st.expander(tr("A policy comparison — the dip on the way, not only the end state",
                            "مقارنة سياسات — الانخفاض في الطريق لا الحالة النهائية فقط")):
            keys = [k for k, v in m.params.items() if isinstance(v, (int, float))]
            pick = st.selectbox(tr("Lever", "الرافعة"), keys, key="or_cx_d_lev")
            mult = st.slider(tr("Multiply it by", "اضربها في"), 0.0, 3.0, 0.25, 0.05,
                             key="or_cx_d_mul")
            try:
                pol = sdn.policies(m, float(horizon),
                                   {tr("policy", "السياسة"): {pick: m.params[pick] * mult}},
                                   dt=float(dt))
                _table(_flat(pol["table"]))
                for n_ in pol["note"]:
                    st.info(n_)
            except (ValueError, ZeroDivisionError, OverflowError) as ex_:
                st.warning(str(ex_))
        for n_ in r["note"]:
            st.info(n_)
        note = " ".join(r["note"])
        _insight(note)
        meth, refs = _methodology("sysdyn", module=cxr, tag="d", stocks=len(m.stocks),
                                  flows=len(m.flows), method=method, dt=float(dt),
                                  step_error=r["step error"], horizon=float(horizon),
                                  clipped=bool(m.non_negative))
        _code(cxr.code("sysdyn"), "or_cx_d_code")
        _exports({tr("paths", "المسارات"): r["path"].round(6),
                  tr("flows", "التدفقات"): r["flows"].round(6)}, f"sysdyn_{name}", "or_cx_d",
                 meth, refs, note, tr("System dynamics", "ديناميكا النظم"))
    with tab2:
        c1, c2, c3, c4 = st.columns(4)
        stages = c1.number_input(tr("Stages in the chain", "مراحل السلسلة"), 1, 8, 4,
                                 key="or_cx_b_s")
        lead = c2.number_input(tr("Lead time", "زمن التوريد"), 0, 12, 2, key="or_cx_b_l")
        fc = c3.number_input(tr("Forecast window", "نافذة التنبؤ"), 1, 40, 5, key="or_cx_b_f")
        sm = c4.slider(tr("Order smoothing", "تمهيد الأوامر"), 0.05, 1.0, 1.0, 0.05,
                       key="or_cx_b_sm")
        c5, c6 = st.columns(2)
        rho = c5.slider(tr("Demand correlation", "ترابط الطلب"), 0.0, 0.9, 0.0, 0.05,
                        key="or_cx_b_r")
        per = c6.select_slider(tr("Periods simulated", "الفترات المحاكاة"),
                               [500, 2000, 10000, 40000], value=2000, key="or_cx_b_p")
        try:
            r = sdn.bullwhip(stages=int(stages), lead=int(lead), forecast=int(fc),
                             periods=int(per), rho=float(rho), smoothing=float(sm))
        except (ValueError, ZeroDivisionError) as ex_:
            st.error(str(ex_))
            return
        m1, m2, m3 = st.columns(3)
        m1.metric(tr("Variance at the top ÷ the customer's", "التباين في القمة ÷ تباين المستهلك"),
                  f"{r['amplification']:,.2f}×")
        m2.metric(tr("Closed form (one stage, independent)", "الصيغة المغلقة (مرحلة، مستقل)"),
                  f"{r['analytic']:,.3f}")
        m3.metric(tr("Gap to it", "الفارق عنها"),
                  f"{abs(r['amplification'] - r['analytic']) / r['analytic']:.2%}"
                  if int(stages) == 1 and float(rho) == 0 else "—")
        _table(_flat(r["table"]))
        _cx_bull_chart(r)
        for n_ in r["note"]:
            st.info(n_)
        note = " ".join(r["note"])
        _insight(note)
        meth, refs = _methodology("bullwhip", module=cxr, tag="b", stages=int(stages),
                                  amplification=r["amplification"], analytic=r["analytic"],
                                  lead=int(lead), forecast=int(fc), smoothing=float(sm))
        _code(cxr.code("bullwhip"), "or_cx_b_code")
        _exports({tr("variance by stage", "التباين بالمرحلة"): r["table"],
                  tr("orders", "الأوامر"): r["series"].head(400).round(3)}, "bullwhip",
                 "or_cx_b", meth, refs, note, tr("Bullwhip", "أثر السوط"))


def _cx_path_chart(path, cols, tag, title=None):
    fig = go.Figure()
    for k, c in enumerate(cols):
        if c in path:
            fig.add_scatter(x=path["time"], y=path[c], name=str(c), mode="lines",
                            line=dict(color=PAL[k % len(PAL)], width=2))
    ch.style_academic(fig, title or tr("The stocks over time", "المخزونات عبر الزمن"),
                      x_title=tr("time", "الزمن"), y_title="", rtl=is_ar())
    _chart(fig, f"or_cx_{tag}_fig", "sysdyn")


def _cx_bull_chart(r):
    s = r["series"].head(200)
    fig = go.Figure()
    cols = [c for c in s.columns if c != "period"]
    for k, c in enumerate(cols):
        fig.add_scatter(x=s["period"], y=s[c], name=str(c), mode="lines",
                        line=dict(color="#111" if c == "demand" else PAL[k % len(PAL)],
                                  width=2.5 if c == "demand" else 1.4,
                                  dash="solid" if c == "demand" else "dot"))
    ch.style_academic(fig, tr("Customer demand, and the orders each stage places",
                              "طلب المستهلك والأوامر التي تصدرها كل مرحلة"),
                      x_title=tr("period", "الفترة"), y_title=tr("units", "الوحدات"), rtl=is_ar())
    _chart(fig, "or_cx_b_fig", "bullwhip")


def _cx_loops(guided):
    if guided:
        st.info(tr(
            "A causal diagram is an argument about structure. Each arrow carries a sign — does "
            "more of this mean more or less of that — and the polarity of a loop then follows from "
            "the arrows rather than from anybody's label: an even number of negative links is "
            "reinforcing and an odd number is balancing. That matters because a mislabelled loop "
            "inverts the conclusion, and it is the commonest error in a published diagram. "
            "Reinforcing loops produce growth or collapse; balancing loops produce goal-seeking, "
            "and oscillation when they contain a delay.",
            "المخطط السببي حجةٌ عن البنية. وكل سهمٍ يحمل إشارة — هل يعني المزيد من هذا مزيداً من "
            "ذاك أم أقلّ — ثم تتبع قطبية الحلقة الأسهمَ لا وسم أحد: فالعدد الزوجي من الوصلات "
            "السالبة معزِّز والفردي موازِن. ويهمّ ذلك لأن حلقةً موسومةً خطأً تقلب الاستنتاج، وهو "
            "أشيع خطأ في المخططات المنشورة. والحلقات المعزِّزة تُنتج نمواً أو انهياراً؛ والموازِنة "
            "تُنتج سعياً إلى هدف، وتذبذباً إن حوت تأخيراً."))
    g = _grid(smp.causal_diagram_demo(), "or_cx_l_m", height=420,
              label=tr("One row per arrow. The sign is +1 if more of 'from' means more of 'to', "
                       "and −1 if it means less.",
                       "صفٌّ لكل سهم. والإشارة +1 إن كان المزيد من «من» يعني مزيداً من «إلى»، "
                       "و−1 إن كان يعني أقلّ."))
    try:
        links = [(str(a), str(b), float(c)) for a, b, c in g.itertuples(index=False, name=None)]
        r = sdn.loops(links)
    except (ValueError, KeyError, TypeError) as ex_:
        st.error(str(ex_))
        return
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(tr("Variables", "المتغيرات"), str(len(r["nodes"])))
    m2.metric(tr("Loops", "الحلقات"), str(len(r["table"])))
    m3.metric(tr("Reinforcing", "معزِّزة"), str(r["reinforcing"]))
    m4.metric(tr("Balancing", "موازِنة"), str(r["balancing"]))
    if len(r["table"]):
        _table(_flat(r["table"]))
        _cx_loop_chart(links, r)
    for n_ in r["note"]:
        st.info(n_)
    note = " ".join(r["note"])
    _insight(note)
    meth, refs = _methodology("loops", module=cxr, tag="l", total=len(r["table"]),
                              reinforcing=r["reinforcing"], balancing=r["balancing"],
                              longest=int(r["table"]["length"].max()) if len(r["table"]) else 0)
    _code(cxr.code("loops"), "or_cx_l_code")
    _exports({tr("loops", "الحلقات"): r["table"] if len(r["table"]) else pd.DataFrame(),
              tr("arrows", "الأسهم"): g}, "causal_loops", "or_cx_l", meth, refs, note,
             tr("Causal loops", "الحلقات السببية"))


def _cx_loop_chart(links, r):
    nodes = r["nodes"]
    n = len(nodes)
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pos = {v: (float(np.cos(a)), float(np.sin(a))) for v, a in zip(nodes, ang)}
    fig = go.Figure()
    for a, b, sg in links:
        x0, y0 = pos[a]
        x1, y1 = pos[b]
        fig.add_annotation(x=x1, y=y1, ax=x0, ay=y0, xref="x", yref="y", axref="x", ayref="y",
                           showarrow=True, arrowhead=3, arrowsize=1.1, arrowwidth=1.6,
                           arrowcolor="#2e7d32" if sg > 0 else "#c0392b", opacity=0.75)
    fig.add_scatter(x=[pos[v][0] for v in nodes], y=[pos[v][1] for v in nodes],
                    mode="markers+text", text=nodes, textposition="top center",
                    marker=dict(size=14, color="#1f3b57"), showlegend=False,
                    textfont=dict(size=10))
    fig.add_scatter(x=[None], y=[None], mode="lines", name=tr("positive link", "وصلة موجبة"),
                    line=dict(color="#2e7d32", width=3))
    fig.add_scatter(x=[None], y=[None], mode="lines", name=tr("negative link", "وصلة سالبة"),
                    line=dict(color="#c0392b", width=3))
    ch.style_academic(fig, tr("The diagram — green adds, red subtracts",
                              "المخطط — الأخضر يزيد والأحمر ينقص"), x_title="", y_title="",
                      rtl=is_ar())
    fig.update_xaxes(visible=False, range=[-1.35, 1.35])
    fig.update_yaxes(visible=False, range=[-1.35, 1.35], scaleanchor="x")
    fig.update_layout(height=460)
    _chart(fig, "or_cx_l_fig", "loops")


def _cx_valid(guided):
    if guided:
        st.info(tr(
            "Three tests, and they fail in different ways. The extreme-conditions test pushes each "
            "parameter to zero and to a hundred times its value and asks whether the model still "
            "behaves like a world — a model can be tuned to reproduce history and still produce a "
            "negative population when a parameter moves, which means the structure is wrong even "
            "though the curve was right. Behaviour reproduction decomposes the error into bias, "
            "unequal variation and unequal covariation, because *how* a model misses history "
            "points at what to fix and a single R² hides it. The sensitivity sweep says which "
            "parameter the conclusion actually rests on, which is a fair thing to know before "
            "quoting the conclusion.",
            "ثلاثة اختبارات تخفق بطرائق مختلفة. اختبار الظروف القصوى يدفع كل معلمةٍ إلى الصفر وإلى "
            "مئة ضعف ويسأل هل يتصرف النموذج كعالم — فقد يُضبط نموذجٌ لإعادة إنتاج التاريخ ويُنتج "
            "سكاناً سالبين عند تحريك معلمة، ومعنى ذلك أن البنية خاطئة وإن صحّ المنحنى. وإعادة "
            "إنتاج السلوك تُفكّك الخطأ إلى تحيّزٍ وتباينٍ غير متكافئ وتغايرٍ غير متكافئ، لأن *كيف* "
            "يُخطئ النموذج التاريخَ يشير إلى ما يُصلَح، ومعامل تحديدٍ واحد يحجبه. ومسح الحساسية "
            "يقول على أي معلمةٍ يقوم الاستنتاج فعلاً، وذلك جديرٌ بالمعرفة قبل الاستشهاد به."))
    m, name = _cx_model("or_cx_v")
    horizon = st.number_input(tr("Horizon (periods)", "الأفق (فترات)"), 1.0, 300.0, 30.0,
                              key="or_cx_v_h")
    t1, t2, t3 = st.tabs([tr("💥 Extreme conditions", "💥 الظروف القصوى"),
                          tr("📐 Against history", "📐 في مقابل التاريخ"),
                          tr("🎚️ Sensitivity", "🎚️ الحساسية")])
    sheets, meth, refs, note = {}, "", [], []
    kw = {}
    with t1:
        try:
            ec = sdn.extreme_conditions(m, float(horizon))
        except (ValueError, ZeroDivisionError, OverflowError) as ex_:
            st.error(str(ex_))
            ec = None
        if ec is not None and len(ec["table"]):
            m1, m2 = st.columns(2)
            m1.metric(tr("Runs", "التشغيلات"), str(len(ec["table"])))
            m2.metric(tr("Failures", "الإخفاقات"), str(ec["failures"]),
                      delta=tr("structure, not fit", "بنية لا ملاءمة") if ec["failures"]
                      else tr("all behaved", "كلها تصرفت"),
                      delta_color="inverse" if ec["failures"] else "normal")
            _table(_flat(ec["table"]))
            for n_ in ec["note"]:
                st.info(n_)
            note += ec["note"]
            sheets[tr("extreme conditions", "الظروف القصوى")] = ec["table"]
            kw.update(runs=len(ec["table"]), failures=int(ec["failures"]))
    with t2:
        hist = _grid(smp.wheat_history_demo(), "or_cx_v_hm", height=300,
                     label=tr("The series the model should reproduce. The simulated path is "
                              "sampled at these dates.",
                              "السلسلة التي ينبغي للنموذج إعادة إنتاجها. ويُعاين المسار المحاكى "
                              "عند هذه التواريخ."))
        num = [c for c in hist.columns if pd.api.types.is_numeric_dtype(hist[c])]
        acol = st.selectbox(tr("Actual", "الفعلي"), num[::-1], key="or_cx_v_a")
        comp = [c for c in list(m.stocks) + list(m.auxiliaries)]
        scol = st.selectbox(tr("Compare with", "قارن بـ"), comp, key="or_cx_v_s")
        try:
            sim = sdn.simulate(m, float(len(hist)), dt=1.0, record_flows=False)["path"]
            got = sim[scol].to_numpy()[:len(hist)]
            rep = sdn.reproduce(hist[acol].to_numpy()[:len(got)], got)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Theil U", f"{rep['theil']:.3f}")
            m2.metric(tr("bias (Um)", "تحيّز (Um)"), f"{rep['um']:.0%}")
            m3.metric(tr("unequal variation (Us)", "تباين غير متكافئ (Us)"), f"{rep['us']:.0%}")
            m4.metric(tr("covariation (Uc)", "تغاير (Uc)"), f"{rep['uc']:.0%}")
            _table(_flat(rep["table"].round(4)))
            _cx_fit_chart(hist[acol].to_numpy()[:len(got)], got, hist.iloc[:len(got), 0])
            for n_ in rep["note"]:
                st.info(n_)
            note += rep["note"]
            sheets[tr("fit", "الملاءمة")] = rep["table"]
            kw.update(um=rep["um"], us=rep["us"], uc=rep["uc"], theil=rep["theil"])
        except (ValueError, KeyError, ZeroDivisionError) as ex_:
            st.warning(str(ex_))
    with t3:
        of = st.selectbox(tr("Which output", "أي مُخرَج"),
                          list(m.stocks) + list(m.auxiliaries), key="or_cx_v_of")
        spread = st.slider(tr("Vary each parameter by ±", "غيّر كل معلمةٍ بـ±"), 0.05, 0.9, 0.25,
                           0.05, key="or_cx_v_sp")
        try:
            sv = sdn.sensitivity(m, float(horizon), of=of, spread=float(spread))
            _table(_flat(sv["table"].round(4)))
            _cx_sens_chart(sv, of)
            for n_ in sv["note"]:
                st.info(n_)
            note += sv["note"]
            sheets[tr("sensitivity", "الحساسية")] = sv["table"]
            if len(sv["table"]):
                kw.update(top=str(sv["table"].iloc[0]["parameter"]),
                          elasticity=float(sv["table"].iloc[0]["elasticity"]))
        except (ValueError, ZeroDivisionError, OverflowError) as ex_:
            st.warning(str(ex_))
    if not sheets:
        return
    txt = " ".join(note)
    _insight(txt)
    meth, refs = _methodology("validate", module=cxr, tag="v", **kw)
    _code(cxr.code("validate"), "or_cx_v_code")
    _exports(sheets, f"validation_{name}", "or_cx_v", meth, refs, txt,
             tr("Model validation", "التحقق من النموذج"))


def _cx_fit_chart(actual, sim, labels):
    fig = go.Figure()
    fig.add_scatter(x=list(labels), y=list(actual), name=tr("actual", "الفعلي"),
                    mode="lines+markers", line=dict(color="#111", width=2))
    fig.add_scatter(x=list(labels), y=list(sim), name=tr("model", "النموذج"), mode="lines",
                    line=dict(color=PAL[0], width=2, dash="dash"))
    ch.style_academic(fig, tr("The model against the series it should reproduce",
                              "النموذج في مقابل السلسلة التي ينبغي إعادة إنتاجها"),
                      x_title="", y_title="", rtl=is_ar())
    _chart(fig, "or_cx_v_fit", "fit")


def _cx_sens_chart(sv, of):
    t = sv["table"]
    fig = go.Figure()
    fig.add_bar(y=t["parameter"].astype(str), x=t["range as % of base"], orientation="h",
                marker_color=PAL[0])
    ch.style_academic(fig, tr(f"How much each parameter moves {of}",
                              f"كم تُحرّك كل معلمةٍ {of}"),
                      x_title=tr("% of the base value", "% من القيمة الأساس"), y_title="",
                      rtl=is_ar())
    fig.update_layout(height=max(300, 34 * len(t)))
    _chart(fig, "or_cx_v_fig", "sensitivity")


def _cx_agents(guided):
    if guided:
        st.info(tr(
            "An agent-based model is individuals following rules, and what interests anybody is "
            "the behaviour nobody wrote down: segregation out of mild preferences, an S-curve out "
            "of individual imitation, a price cycle out of rational planting. That is the method's "
            "point and also its danger, because a model of this kind always produces some pattern "
            "and a pattern out of a simulation is not evidence until it has been checked against "
            "something that did not come out of the same simulation. Each model here carries its "
            "own independent benchmark, shown beside the result rather than kept in a test file.",
            "الأنموذج القائم على الوكلاء أفرادٌ يتبعون قواعد، والذي يَهُمّ هو السلوك الذي لم يكتبه "
            "أحد: تفصّلٌ من تفضيلاتٍ خفيفة، ومنحنى S من محاكاةٍ فردية، ودورة سعرٍ من زراعةٍ رشيدة. "
            "وتلك فكرة الطريقة وخطرها معاً، لأن نموذجاً كهذا يُنتج نمطاً ما دائماً، والنمط الخارج "
            "من محاكاة ليس دليلاً حتى يُقابَل بشيءٍ لم يخرج من المحاكاة نفسها. وكل أنموذجٍ هنا "
            "يحمل مرجعه المستقل، معروضاً بجانب النتيجة لا محفوظاً في ملف اختبار."))
    which = st.selectbox(tr("Model", "الأنموذج"),
                         ["schelling", "diffusion", "epidemic", "market", "landuse"],
                         key="or_cx_a_w",
                         format_func=lambda w: {
                             "schelling": tr("Schelling segregation", "تفصّل شيلينغ"),
                             "diffusion": tr("technology adoption", "تبنّي التقانة"),
                             "epidemic": tr("epidemic (SIR)", "وباء (SIR)"),
                             "market": tr("commodity market (cobweb)", "سوق سلعة (نسيج العنكبوت)"),
                             "landuse": tr("land use", "استخدام الأراضي")}[w])
    {"schelling": _cx_schel, "diffusion": _cx_diff, "epidemic": _cx_epi, "market": _cx_mkt,
     "landuse": _cx_land}[which]()


def _cx_schel():
    c1, c2, c3, c4 = st.columns(4)
    size = c1.number_input(tr("Grid side", "ضلع الشبكة"), 10, 80, 40, key="or_cx_s_z")
    tol = c2.slider(tr("Smallest share of like neighbours accepted",
                       "أصغر نصيبٍ مقبول من جيرانٍ مماثلين"), 0.0, 0.9, 0.35, 0.05,
                    key="or_cx_s_t")
    vac = c3.slider(tr("Empty cells", "الخلايا الفارغة"), 0.02, 0.4, 0.12, 0.02, key="or_cx_s_v")
    grp = c4.number_input(tr("Groups", "الجماعات"), 2, 5, 2, key="or_cx_s_g")
    try:
        r = abmm.schelling(size=int(size), tolerance=float(tol), vacancy=float(vac),
                           groups=int(grp))
    except (ValueError, ZeroDivisionError) as ex_:
        st.error(str(ex_))
        return
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(tr("Segregation at random placement", "التفصّل عند التوزيع العشوائي"),
              f"{r['initial segregation']:.3f}")
    m2.metric(tr("Segregation reached", "التفصّل المُبلَغ"), f"{r['segregation']:.3f}",
              delta=f"+{r['segregation'] - r['initial segregation']:.3f}")
    m3.metric(tr("Still unhappy", "لا يزال ساخطاً"), str(r["unhappy"]))
    m4.metric(tr("Settled?", "استقرت؟"), tr("yes", "نعم") if r["settled"] else tr("no", "لا"))
    _cx_grid_chart(r["grid"], tr("Where everyone ended up", "حيث انتهى الجميع"), "s",
                   int(grp) + 1)
    _cx_hist_chart(r["history"], ["unhappy %", "segregation index"], "sh")
    for n_ in r["note"]:
        st.info(n_)
    note = " ".join(r["note"])
    _insight(note)
    meth, refs = _methodology("schelling", module=cxr, tag="s", tolerance=float(tol),
                              groups=int(grp), initial=r["initial segregation"],
                              final=r["segregation"], settled=r["settled"],
                              rounds=len(r["history"]) - 1, unhappy=r["unhappy"])
    _code(cxr.code("schelling"), "or_cx_s_code")
    _exports({tr("rounds", "الدورات"): r["history"]}, "schelling", "or_cx_s", meth, refs, note,
             tr("Schelling", "شيلينغ"))


def _cx_diff():
    c1, c2, c3 = st.columns(3)
    p = c1.slider(tr("Adopting from outside influence (p)", "التبنّي من تأثيرٍ خارجي (p)"),
                  0.001, 0.1, 0.01, 0.001, key="or_cx_f_p")
    q = c2.slider(tr("Adopting by imitation (q)", "التبنّي بالمحاكاة (q)"), 0.0, 1.2, 0.35, 0.05,
                  key="or_cx_f_q")
    reps = c3.number_input(tr("Replications", "التكرارات"), 1, 60, 20, key="or_cx_f_r")
    c4, c5 = st.columns(2)
    n = c4.select_slider(tr("Farmers", "المزارعون"), [500, 2000, 8000, 20000], value=2000,
                         key="or_cx_f_n")
    local = c5.checkbox(tr("Contacts are local, not well mixed",
                           "الاتصالات محلية لا مخلوطة تماماً"), False, key="or_cx_f_l")
    net = None
    if local:
        rng = np.random.default_rng(3)
        k = min(8, int(n) - 1)
        A = np.zeros((int(n), int(n)))
        for i in range(int(n)):                      # a ring lattice with a few long ties
            for d in range(1, k // 2 + 1):
                A[i, (i + d) % int(n)] = A[(i + d) % int(n), i] = 1
        for _ in range(int(n) // 20):
            a, b = rng.integers(0, int(n), 2)
            A[a, b] = A[b, a] = 1
        net = A
    try:
        r = abmm.diffusion(n=int(n), p=float(p), q=float(q), periods=40,
                           replications=int(reps), network=net)
    except (ValueError, ZeroDivisionError, MemoryError) as ex_:
        st.error(str(ex_))
        return
    m1, m2, m3 = st.columns(3)
    m1.metric(tr("Adopted by the horizon", "المتبنّون عند الأفق"), f"{r['final share']:.1%}")
    m2.metric(tr("Gap to the exact expectation of the rule", "الفارق عن توقع القاعدة الدقيق"),
              f"{r['rule gap']:.4f}" if np.isfinite(r["rule gap"]) else "—")
    m3.metric(tr("Rule vs the continuous Bass curve", "القاعدة في مقابل منحنى باس المتصل"),
              f"{r['bass gap']:.3f}" if not local and np.isfinite(r["bass gap"]) else "—")
    _cx_diff_chart(r["curve"], local)
    for n_ in r["note"]:
        st.info(n_)
    note = " ".join(r["note"])
    _insight(note)
    peak = int(r["curve"].loc[r["curve"]["mean"].diff().idxmax(), "period"]) \
        if len(r["curve"]) > 2 else 0
    meth, refs = _methodology("diffusion", module=cxr, tag="f", p=float(p), q=float(q),
                              rule_gap=r["rule gap"], bass_gap=None if local else r["bass gap"],
                              final=r["final share"], replications=int(reps), networked=local,
                              peak=peak)
    _code(cxr.code("diffusion"), "or_cx_f_code")
    _exports({tr("adoption", "التبنّي"): r["curve"].round(5)}, "diffusion", "or_cx_f", meth, refs,
             note, tr("Diffusion", "الانتشار"))


def _cx_epi():
    c1, c2, c3, c4 = st.columns(4)
    beta = c1.slider(tr("Contact rate (β)", "معدل الاتصال (β)"), 0.0, 1.0, 0.3, 0.01,
                     key="or_cx_e_b")
    gamma = c2.slider(tr("Recovery rate (γ)", "معدل الشفاء (γ)"), 0.01, 0.6, 0.1, 0.01,
                      key="or_cx_e_g")
    init = c3.number_input(tr("Initial cases", "الحالات الأولية"), 1, 200, 5, key="or_cx_e_i")
    reps = c4.number_input(tr("Replications", "التكرارات"), 1, 60, 20, key="or_cx_e_r")
    n = st.select_slider(tr("Population", "السكان"), [500, 2000, 6000], value=2000,
                         key="or_cx_e_n")
    try:
        r = abmm.epidemic(n=int(n), beta=float(beta), gamma=float(gamma), initial=int(init),
                          replications=int(reps), periods=150)
    except (ValueError, ZeroDivisionError) as ex_:
        st.error(str(ex_))
        return
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("R₀", f"{r['R0']:.2f}",
              delta=tr("above threshold", "فوق العتبة") if r["R0"] > 1
              else tr("below threshold", "دون العتبة"),
              delta_color="inverse" if r["R0"] > 1 else "normal")
    m2.metric(tr("Epidemics average", "متوسط الأوبئة"), f"{r['mean of epidemics']:.1%}")
    m3.metric(tr("Final-size relation", "علاقة الحجم النهائي"),
              f"{r['analytic final size']:.1%}" if r["R0"] > 1 else "0%")
    m4.metric(tr("Runs that faded out", "تشغيلاتٌ خبت"), f"{r['fizzle rate']:.0%}")
    _cx_path_chart(r["curve"].rename(columns={"period": "time"}), ["S", "I", "R"], "e",
                   title=tr("Susceptible, infected, recovered — averaged over the runs",
                            "معرَّضون ومصابون وشافون — متوسطاً على التشغيلات"))
    _cx_final_chart(r["final sizes"], r["analytic final size"])
    for n_ in r["note"]:
        st.info(n_)
    note = " ".join(r["note"])
    _insight(note)
    meth, refs = _methodology("epidemic", module=cxr, tag="e", R0=r["R0"],
                              analytic=r["analytic final size"],
                              mean_epidemic=r["mean of epidemics"], fizzle=r["fizzle rate"],
                              peak=r["peak period"], networked=False, replications=int(reps))
    _code(cxr.code("epidemic"), "or_cx_e_code")
    _exports({tr("curve", "المنحنى"): r["curve"].round(3)}, "epidemic", "or_cx_e", meth, refs,
             note, tr("Epidemic", "الوباء"))


def _cx_mkt():
    c1, c2, c3 = st.columns(3)
    b = c1.number_input(tr("Demand slope (b)", "ميل الطلب (b)"), 0.05, 10.0, 1.5, 0.05,
                        key="or_cx_m_b")
    d = c2.number_input(tr("Supply slope parameter (d)", "معلمة ميل العرض (d)"), 0.05, 10.0, 1.0,
                        0.05, key="or_cx_m_d")
    naive = c3.slider(tr("Weight on last season's price", "وزن سعر الموسم الماضي"), 0.0, 1.0,
                      1.0, 0.05, key="or_cx_m_n")
    c4, c5 = st.columns(2)
    a = c4.number_input(tr("Demand intercept (a)", "قاطع الطلب (a)"), 10.0, 1000.0, 200.0,
                        key="or_cx_m_a")
    shock = c5.slider(tr("Weather shock on price", "صدم الطقس على السعر"), 0.0, 20.0, 0.0, 0.5,
                      key="or_cx_m_s")
    try:
        r = abmm.market(n=300, periods=60, a=float(a), b=float(b), c=20.0, d=float(d),
                        naive=float(naive), shock_sd=float(shock))
    except (ValueError, ZeroDivisionError) as ex_:
        st.error(str(ex_))
        return
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(tr("Slope ratio b/d", "نسبة الميلين b/d"), f"{r['slope ratio']:.3f}")
    m2.metric(tr("Theory says", "تقول النظرية"), {"converges": tr("converges", "يتقارب"),
                                                  "diverges": tr("diverges", "يتباعد"),
                                                  "cycles without settling":
                                                  tr("cycles", "يتذبذب")}[r["regime"]])
    m3.metric(tr("Measured growth factor", "معامل النمو المقيس"),
              f"{r['measured growth factor']:.3f}"
              if np.isfinite(r["measured growth factor"]) else "—")
    m4.metric(tr("Equilibrium price", "سعر التوازن"), f"{r['equilibrium price']:,.2f}")
    _cx_mkt_chart(r)
    for n_ in r["note"]:
        st.info(n_)
    note = " ".join(r["note"])
    _insight(note)
    meth, refs = _methodology("market", module=cxr, tag="m", slope=r["slope ratio"],
                              regime=r["regime"], measured=r["measured growth factor"],
                              p_star=r["equilibrium price"], q_star=r["equilibrium quantity"],
                              naive=float(naive), floored=r["hit price floor"],
                              shock=float(shock))
    _code(cxr.code("market"), "or_cx_m_code")
    _exports({tr("path", "المسار"): r["path"].round(4)}, "cobweb", "or_cx_m", meth, refs, note,
             tr("Commodity market", "سوق السلعة"))


def _cx_land():
    c1, c2, c3 = st.columns(3)
    size = c1.number_input(tr("Grid side", "ضلع الشبكة"), 10, 60, 30, key="or_cx_u_z")
    inertia = c2.slider(tr("Inertia — reluctance to switch", "القصور — تهيّب التحويل"), 0.0, 0.95,
                        0.6, 0.05, key="or_cx_u_i")
    nb = c3.slider(tr("Neighbour influence", "تأثير الجوار"), 0.0, 1.5, 0.3, 0.05,
                   key="or_cx_u_n")
    crops = ["wheat", "maize", "clover", "vegetables"]
    pg = _grid(pd.DataFrame({tr("crop", "المحصول"): crops,
                             tr("price", "السعر"): [1.0, 1.2, 1.4, 1.6],
                             tr("water use", "استخدام المياه"): [1.0, 1.35, 1.65, 2.0]}),
               "or_cx_u_p", height=200)
    use_w = st.checkbox(tr("Impose a water limit", "افرض حدّاً للمياه"), False, key="or_cx_u_w")
    wl = None
    if use_w:
        wl = st.number_input(tr("Water available", "المياه المتاحة"),
                             value=float(int(size) ** 2 * 1.2), min_value=1.0, key="or_cx_u_wv")
    try:
        r = abmm.land_use(size=int(size), crops=[str(x) for x in pg.iloc[:, 0]],
                          prices=pg.iloc[:, 1].to_numpy(float), periods=25,
                          inertia=float(inertia), neighbour_weight=float(nb),
                          water_limit=wl, water_use=pg.iloc[:, 2].to_numpy(float))
    except (ValueError, ZeroDivisionError) as ex_:
        st.error(str(ex_))
        return
    k = len(r["crops"])
    m1, m2, m3 = st.columns(3)
    m1.metric(tr("Patchiness", "الترقيع"), f"{r['patchiness']:.3f}",
              delta=f"{tr('random would give', 'العشوائي يعطي')} {1 / k:.3f}", delta_color="off")
    m2.metric(tr("Blocked by water", "مُنع بالمياه"), str(r["rationed"]))
    m3.metric(tr("Still switching", "لا يزال يحوّل"),
              f"{r['history']['switched %'].iloc[-5:].mean():.1f}%")
    _cx_grid_chart(r["grid"] + 1, tr("Who grows what, at the end", "من يزرع ماذا في النهاية"),
                   "u", k + 1, labels=r["crops"])
    _cx_hist_chart(r["shares"].rename(columns={"period": "round"}), list(r["crops"]), "uh",
                   title=tr("Share of the land, season by season",
                            "نصيب الأرض، موسماً موسماً"))
    for n_ in r["note"]:
        st.info(n_)
    note = " ".join(r["note"])
    _insight(note)
    best = r["crops"][int(np.argmax(pg.iloc[:, 1].to_numpy(float)))]
    meth, refs = _methodology("landuse", module=cxr, tag="u", crops=k,
                              patchiness=r["patchiness"], random_level=1 / k, best=best,
                              best_share=100 * float(r["shares"].iloc[-1][best]),
                              rationed=r["rationed"],
                              late_switching=float(r["history"]["switched %"].iloc[-5:].mean()))
    _code(cxr.code("landuse"), "or_cx_u_code")
    _exports({tr("shares", "الأنصبة"): r["shares"].round(4),
              tr("rounds", "الدورات"): r["history"]}, "land_use", "or_cx_u", meth, refs, note,
             tr("Land use", "استخدام الأراضي"))


def _cx_grid_chart(grid, title, tag, levels, labels=None):
    g = np.asarray(grid)
    cols = ["#f2f3f5"] + [PAL[k % len(PAL)] for k in range(max(levels - 1, 1))]
    fig = go.Figure(go.Heatmap(z=g, colorscale=[[i / max(levels - 1, 1), c]
                                                for i, c in enumerate(cols[:levels])],
                               zmin=0, zmax=max(levels - 1, 1), showscale=False,
                               hovertemplate="%{z}<extra></extra>"))
    ch.style_academic(fig, title, x_title="", y_title="", rtl=is_ar())
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x", autorange="reversed")
    fig.update_layout(height=430)
    if labels is not None:
        for k, lb in enumerate(labels):
            fig.add_scatter(x=[None], y=[None], mode="markers", name=str(lb),
                            marker=dict(size=12, color=cols[(k + 1) % len(cols)]))
        fig.update_layout(showlegend=True)
    _chart(fig, f"or_cx_{tag}_fig", "grid")


def _cx_hist_chart(h, cols, tag, title=None):
    x = h.iloc[:, 0]
    fig = go.Figure()
    for k, c in enumerate(cols):
        if c in h:
            fig.add_scatter(x=x, y=h[c], name=str(c), mode="lines",
                            line=dict(color=PAL[k % len(PAL)], width=2))
    ch.style_academic(fig, title or tr("How it got there", "كيف وصل إلى هناك"),
                      x_title=tr("round", "الدورة"), y_title="", rtl=is_ar())
    _chart(fig, f"or_cx_{tag}_fig", "history")


def _cx_diff_chart(curve, local):
    fig = go.Figure()
    fig.add_scatter(x=curve["period"], y=curve["max"], mode="lines", showlegend=False,
                    line=dict(width=0))
    fig.add_scatter(x=curve["period"], y=curve["min"], mode="lines", fill="tonexty",
                    fillcolor="rgba(31,59,87,0.15)", line=dict(width=0),
                    name=tr("range across replications", "المدى بين التكرارات"))
    fig.add_scatter(x=curve["period"], y=curve["mean"], mode="lines",
                    name=tr("agent model, mean", "أنموذج الوكلاء، المتوسط"),
                    line=dict(color=PAL[0], width=2.5))
    if "expected (discrete rule)" in curve:
        fig.add_scatter(x=curve["period"], y=curve["expected (discrete rule)"], mode="lines",
                        name=tr("exact expectation of the rule", "توقع القاعدة الدقيق"),
                        line=dict(color="#111", width=1.6, dash="dot"))
    if not local and "Bass closed form" in curve:
        fig.add_scatter(x=curve["period"], y=curve["Bass closed form"], mode="lines",
                        name=tr("continuous Bass curve", "منحنى باس المتصل"),
                        line=dict(color="#c0392b", width=1.6, dash="dash"))
    ch.style_academic(fig, tr("Adoption, and the two benchmarks",
                              "التبنّي والمرجعان"),
                      x_title=tr("period", "الفترة"), y_title=tr("share adopted", "نصيب المتبنّين"),
                      rtl=is_ar())
    _chart(fig, "or_cx_f_fig", "diffusion")


def _cx_final_chart(finals, analytic):
    fig = go.Figure()
    fig.add_histogram(x=finals, nbinsx=20, marker_color=PAL[0],
                      name=tr("final size, by run", "الحجم النهائي بالتشغيل"))
    if analytic > 0:
        fig.add_vline(x=float(analytic), line=dict(color="#c0392b", dash="dash"),
                      annotation_text=tr("final-size relation", "علاقة الحجم النهائي"))
    ch.style_academic(fig, tr("Every run's final size — the spread is the point",
                              "الحجم النهائي لكل تشغيل — والتبدّد هو المقصود"),
                      x_title=tr("share eventually infected", "نصيب المصابين في النهاية"),
                      y_title=tr("runs", "التشغيلات"), rtl=is_ar())
    _chart(fig, "or_cx_e_fig2", "finalsize")


def _cx_mkt_chart(r):
    p = r["path"]
    fig = go.Figure()
    fig.add_scatter(x=p["period"], y=p["price"], name=tr("price", "السعر"), mode="lines",
                    line=dict(color=PAL[0], width=2))
    fig.add_scatter(x=p["period"], y=p["expected price"], name=tr("expected price", "السعر المتوقع"),
                    mode="lines", line=dict(color=PAL[2], width=1.4, dash="dot"))
    fig.add_hline(y=float(r["equilibrium price"]), line=dict(color="#111", dash="dash"),
                  annotation_text=tr("equilibrium", "التوازن"))
    ch.style_academic(fig, tr("The price, season by season", "السعر موسماً موسماً"),
                      x_title=tr("season", "الموسم"), y_title=tr("price", "السعر"), rtl=is_ar())
    _chart(fig, "or_cx_m_fig", "cobweb")


def _cx_net(guided):
    if guided:
        st.info(tr(
            "Five centrality measures, because they answer five different questions and disagree: "
            "degree asks how many people you know, closeness how quickly you can reach everyone, "
            "betweenness how much must pass through you, eigenvector whether the people you know "
            "are themselves well connected, and PageRank the same with a damping factor that keeps "
            "it defined on a directed graph. For a marketing network the broker-versus-hub "
            "distinction is the whole policy question about intermediaries: removing a broker "
            "splits the market, and removing a hub does not. Everything is reported against what a "
            "random graph of the same size and density would give, because a clustering "
            "coefficient of 0.3 is high in a sparse network and low in a dense one.",
            "خمسة مقاييس للمركزية، لأنها تجيب خمسة أسئلةٍ مختلفة وتتخالف: فالدرجة تسأل كم تعرف من "
            "الناس، والقرب كم تبلغ الجميع سريعاً، والتوسّط كم يجب أن يمرّ بك، والمتجه الذاتي هل من "
            "تعرفهم موصولون هم أنفسهم، وبيج-رانك الأمر نفسه بمعامل تخميدٍ يُبقيه معرَّفاً على رسمٍ "
            "موجَّه. وفي شبكة تسويقٍ يكون الفرق بين الوسيط والمحور هو سؤال السياسة كله عن الوسطاء: "
            "فإزالة وسيطٍ تشقّ السوق وإزالة محورٍ لا تفعل. وكل شيء مُعلَنٌ في مقابل ما يعطيه رسمٌ "
            "عشوائي بالحجم والكثافة نفسيهما، لأن معامل تعنقدٍ 0.3 عالٍ في شبكةٍ متناثرة ومنخفض في "
            "كثيفة."))
    e, attrs = smp.farmer_trader_network_demo()
    g = _grid(pd.DataFrame(e, columns=[tr("from", "من"), tr("to", "إلى")]), "or_cx_n_m",
              height=320, label=tr("One row per tie. Ties are read as two-way.",
                                   "صفٌّ لكل وصلة. وتُقرأ الوصلات في الاتجاهين."))
    try:
        edges = [(str(a), str(b)) for a, b in g.itertuples(index=False, name=None)
                 if str(a).strip() and str(b).strip()]
        G = nsc.graph(edges=edges)
    except (ValueError, KeyError, TypeError) as ex_:
        st.error(str(ex_))
        return
    t1, t2, t3 = st.tabs([tr("⭐ Who is central", "⭐ من هو المركزي"),
                          tr("🧩 Communities", "🧩 المجتمعات"),
                          tr("📐 The shape of it", "📐 شكلها")])
    sheets, note, kw = {}, [], {}
    with t1:
        c = nsc.centrality(G)
        t = c["table"]
        m1, m2, m3 = st.columns(3)
        m1.metric(tr("Highest betweenness", "الأعلى توسّطاً"), str(t.iloc[0]["node"]),
                  delta=f"{int(t.iloc[0]['degree'])} " + tr("ties", "وصلة"), delta_color="off")
        byd = t.sort_values("degree", ascending=False).iloc[0]
        m2.metric(tr("Most ties", "الأكثر وصلات"), str(byd["node"]),
                  delta=f"{tr('betweenness', 'التوسّط')} {byd['betweenness']:.3f}",
                  delta_color="off")
        m3.metric(tr("Highest PageRank", "الأعلى بيج-رانك"),
                  str(t.sort_values("pagerank", ascending=False).iloc[0]["node"]))
        _table(_flat(t.round(4)))
        _cx_cent_chart(t)
        for n_ in c["note"]:
            st.info(n_)
        note += c["note"]
        sheets[tr("centrality", "المركزية")] = t.round(6)
        kw.update(top_between=str(t.iloc[0]["node"]), top_degree=str(byd["node"]),
                  eig_ambiguous=bool(c["eigenvector ambiguous"]))
    with t2:
        try:
            com = nsc.communities(G)
            m1, m2, m3 = st.columns(3)
            m1.metric(tr("Communities", "المجتمعات"), str(len(com["summary"])))
            m2.metric(tr("Modularity", "معامل النمائط"), f"{com['modularity']:.3f}",
                      delta=tr("structure beyond degree", "بنيةٌ تتجاوز الدرجة")
                      if com["modularity"] >= 0.3 else tr("weak", "ضعيف"),
                      delta_color="normal" if com["modularity"] >= 0.3 else "inverse")
            m3.metric(tr("Spread across restarts", "التباين بين الإعادات"),
                      f"{com['restart spread']:.4f}")
            _table(_flat(com["summary"]))
            _cx_comm_chart(G, com)
            for n_ in com["note"]:
                st.info(n_)
            note += com["note"]
            sheets[tr("communities", "المجتمعات")] = com["table"]
            sizes = com["summary"]["members"].to_numpy()
            kw.update(communities=len(sizes), q=com["modularity"], smallest=int(sizes.min()),
                      limit=float(np.sqrt(G["A"].sum() / 2)), spread=com["restart spread"],
                      restarts=12, largest_share=float(sizes.max() / sizes.sum()))
        except (ValueError, KeyError) as ex_:
            st.warning(str(ex_))
    with t3:
        s = nsc.structure(G)
        _table(_flat(s["table"].round(4)))
        _cx_degree_chart(s)
        for n_ in s["note"]:
            st.info(n_)
        note += s["note"]
        sheets[tr("structure", "البنية")] = s["table"].round(6)
        row = s["table"].set_index("measure")["value"]
        kw.update(nodes=int(row["nodes"]), ties=float(row["ties"]), density=s["density"],
                  clustering=s["mean clustering"], clustering_random=float(row["clustering if random"]),
                  path_length=s["mean path length"], path_random=float(row["path length if random"]),
                  assortativity=s["assortativity"], components=len(s["components"]))
    txt = " ".join(note)
    _insight(txt)
    which = "community" if "q" in kw else "network"
    meth1, refs1 = _methodology("network", module=cxr, tag="n",
                                **{k: v for k, v in kw.items()
                                   if k in ("nodes", "ties", "density", "clustering",
                                            "clustering_random", "path_length", "path_random",
                                            "assortativity", "components", "top_between",
                                            "top_degree", "eig_ambiguous")})
    meth, refs = meth1, list(refs1)
    if which == "community":
        meth2, refs2 = _methodology("community", module=cxr, tag="c",
                                    **{k: v for k, v in kw.items()
                                       if k in ("communities", "q", "smallest", "limit",
                                                "spread", "restarts", "largest_share")})
        meth = meth1 + "\n\n" + meth2
        refs += [x for x in refs2 if x not in refs]
    _code(cxr.code("network"), "or_cx_n_code")
    _exports(sheets, "network_analysis", "or_cx_n", meth, refs, txt,
             tr("Network analysis", "تحليل الشبكات"))


def _cx_cent_chart(t):
    fig = go.Figure()
    for k, c in enumerate(["degree centrality", "closeness", "betweenness", "eigenvector",
                           "pagerank"]):
        if c in t:
            v = t[c].to_numpy(float)
            v = v / max(v.max(), 1e-12)
            fig.add_scatter(x=t["node"].astype(str), y=v, mode="lines+markers", name=str(c),
                            line=dict(color=PAL[k % len(PAL)], width=1.8))
    ch.style_academic(fig, tr("The five measures, each scaled to its own maximum — where they "
                              "cross is the finding",
                              "المقاييس الخمسة، كلٌّ مقيسٌ إلى أقصاه — وحيث تتقاطع تكون النتيجة"),
                      x_title="", y_title=tr("share of the maximum", "نصيب الأقصى"), rtl=is_ar())
    _chart(fig, "or_cx_n_fig", "centrality")


def _cx_comm_chart(G, com):
    A = G["A"]
    names = G["nodes"]
    lab = com["labels"]
    n = len(names)
    rng = np.random.default_rng(7)
    # lay the communities out on a circle and their members around their own centre
    nc = int(lab.max()) + 1
    cang = np.linspace(0, 2 * np.pi, nc, endpoint=False)
    pos = {}
    for c in range(nc):
        cx, cy = np.cos(cang[c]) * 1.6, np.sin(cang[c]) * 1.6
        members = [i for i in range(n) if lab[i] == c]
        a2 = np.linspace(0, 2 * np.pi, len(members), endpoint=False) + rng.random()
        for k, i in enumerate(members):
            pos[i] = (cx + 0.55 * np.cos(a2[k]), cy + 0.55 * np.sin(a2[k]))
    fig = go.Figure()
    ii, jj = np.nonzero(np.triu(A, 1))
    for a, b in zip(ii, jj):
        inside = lab[a] == lab[b]
        fig.add_scatter(x=[pos[a][0], pos[b][0]], y=[pos[a][1], pos[b][1]], mode="lines",
                        line=dict(color="#9aa3af" if inside else "#c0392b",
                                  width=1.2 if inside else 1.8,
                                  dash="solid" if inside else "dot"),
                        showlegend=False, hoverinfo="skip")
    for c in range(nc):
        members = [i for i in range(n) if lab[i] == c]
        fig.add_scatter(x=[pos[i][0] for i in members], y=[pos[i][1] for i in members],
                        mode="markers+text", text=[names[i] for i in members],
                        textposition="top center", textfont=dict(size=9),
                        name=tr(f"community {c + 1}", f"المجتمع {c + 1}"),
                        marker=dict(size=13, color=PAL[c % len(PAL)]))
    ch.style_academic(fig, tr("Communities — the dotted red ties are the ones that cross",
                              "المجتمعات — والوصلات الحمراء المنقّطة هي العابرة"),
                      x_title="", y_title="", rtl=is_ar())
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x")
    fig.update_layout(height=520)
    _chart(fig, "or_cx_c_fig", "communities")


def _cx_degree_chart(s):
    c = s["clustering"]
    fig = go.Figure()
    fig.add_scatter(x=c["degree"], y=c["clustering"], mode="markers+text",
                    text=c["node"].astype(str), textposition="top center",
                    textfont=dict(size=8), marker=dict(size=11, color=PAL[0]),
                    name=tr("nodes", "العقد"))
    fig.add_hline(y=float(s["density"]), line=dict(color="#c0392b", dash="dash"),
                  annotation_text=tr("what a random graph gives", "ما يعطيه رسمٌ عشوائي"))
    ch.style_academic(fig, tr("Ties against local clustering", "الوصلات في مقابل التعنقد المحلي"),
                      x_title=tr("ties", "الوصلات"), y_title=tr("clustering", "التعنقد"),
                      rtl=is_ar())
    _chart(fig, "or_cx_n_fig2", "clustering")


def _cx_auto(guided):
    if guided:
        st.info(tr(
            "Eight neighbourhoods give one bit each, so there are 256 elementary rules — and among "
            "them are rules that die out, rules that repeat, rules that draw fractals and rules "
            "that compute. Rule 110 is computationally universal, which means no closed form for "
            "its behaviour can exist: that is a theorem, and it is the sharpest answer available "
            "to the objection that a simulation which cannot be solved analytically is not real "
            "science. Conway's Life makes the same point in two dimensions with two rules, neither "
            "of which mentions shapes or movement, and produces both.",
            "ثماني جِوارات تعطي بتاً لكلٍّ منها، فثمّ 256 قاعدةً أوّلية — وفيها ما يخبو وما يتكرر "
            "وما يرسم كسيريات وما يحسب. والقاعدة 110 شاملةٌ حسابياً، ومعنى ذلك أنه لا يمكن أن توجد "
            "صيغةٌ مغلقة لسلوكها: وتلك مبرهنة، وهي أحدّ جوابٍ متاح على الاعتراض بأن محاكاةً لا "
            "تُحلّ تحليلياً ليست علماً حقيقياً. ولعبة الحياة لكونوي تقول الأمر نفسه في بُعدين "
            "بقاعدتين لا تذكر أيٌّ منهما أشكالاً ولا حركة، وتُنتجهما."))
    t1, t2 = st.tabs([tr("➖ One dimension", "➖ بُعد واحد"), tr("⬛ Life", "⬛ الحياة")])
    with t1:
        c1, c2, c3 = st.columns(3)
        rule = c1.number_input(tr("Rule (0–255)", "القاعدة (0–255)"), 0, 255, 110,
                               key="or_cx_t_r")
        width = c2.number_input(tr("Width", "العرض"), 21, 301, 101, step=2, key="or_cx_t_w")
        steps = c3.number_input(tr("Steps", "الخطوات"), 5, 300, 60, key="or_cx_t_s")
        st.caption(tr("Worth trying: 0 dies out · 90 draws Pascal's triangle mod 2 · "
                      "30 is chaotic · 110 computes.",
                      "جديرٌ بالتجريب: 0 يخبو · 90 يرسم مثلث باسكال بالقياس 2 · 30 فَوضيّ · "
                      "110 يحسب."))
        try:
            r = abmm.elementary(rule=int(rule), width=int(width), steps=int(steps))
        except (ValueError, MemoryError) as ex_:
            st.error(str(ex_))
            return
        m1, m2, m3 = st.columns(3)
        m1.metric(tr("Fixed point?", "نقطة ثابتة؟"),
                  tr("yes", "نعم") if r["settled"] else tr("no", "لا"))
        m2.metric(tr("Repeats with period", "يتكرر بدور"),
                  str(r["period"]) if r["period"] else tr("not within the run", "ليس في المدى"))
        m3.metric(tr("Final density", "الكثافة النهائية"),
                  f"{r['density']['density'].iloc[-1]:.3f}")
        _cx_ca_chart(r["grid"], tr(f"Rule {int(rule)} — time runs downwards",
                                   f"القاعدة {int(rule)} — والزمن ينزل"), "t")
        for n_ in r["note"]:
            st.info(n_)
        note = " ".join(r["note"])
        _insight(note)
        meth, refs = _methodology("automata", module=cxr, tag="t", rule=int(rule),
                                  settled=r["settled"], period=r["period"], steps=int(steps),
                                  universal=int(rule) in (110, 124, 137, 193),
                                  chaotic=int(rule) in (30, 86, 135, 149), kind="elementary")
        _code(cxr.code("automata"), "or_cx_t_code")
        _exports({tr("density", "الكثافة"): r["density"].round(5)}, f"rule_{int(rule)}",
                 "or_cx_t", meth, refs, note, tr("Cellular automaton", "الأوتومات الخلوي"))
    with t2:
        c1, c2, c3 = st.columns(3)
        pattern = c1.selectbox(tr("Start from", "ابدأ من"),
                               ["glider", "blinker", "block", "random"], key="or_cx_g_p",
                               format_func=lambda p: {"glider": tr("a glider", "مُنزلِق"),
                                                      "blinker": tr("a blinker", "وامض"),
                                                      "block": tr("a block", "كُتلة"),
                                                      "random": tr("random", "عشوائي")}[p])
        size = c2.number_input(tr("Grid side", "ضلع الشبكة"), 10, 80, 24, key="or_cx_g_z")
        steps = c3.number_input(tr("Steps", "الخطوات"), 1, 200, 20, key="or_cx_g_s")
        start = None
        if pattern != "random":
            start = np.zeros((int(size), int(size)), int)
            if pattern == "glider":
                for rr, cc in ((1, 2), (2, 3), (3, 1), (3, 2), (3, 3)):
                    start[rr, cc] = 1
            elif pattern == "blinker":
                start[int(size) // 2, int(size) // 2 - 1:int(size) // 2 + 2] = 1
            else:
                h = int(size) // 2
                start[h:h + 2, h:h + 2] = 1
        try:
            r = abmm.life(start=start, size=int(size), steps=int(steps))
        except (ValueError, MemoryError) as ex_:
            st.error(str(ex_))
            return
        m1, m2 = st.columns(2)
        m1.metric(tr("Live cells now", "الخلايا الحيّة الآن"),
                  str(int(r["population"]["live cells"].iloc[-1])))
        m2.metric(tr("Period", "الدور"),
                  str(r["period"]) if r["period"] else tr("none found", "لم يُعثر على دور"))
        _cx_ca_chart(r["grid"], tr("The grid now", "الشبكة الآن"), "g", square=True)
        _cx_hist_chart(r["population"], ["live cells"], "gp",
                       title=tr("Live cells over time", "الخلايا الحيّة عبر الزمن"))
        for n_ in r["note"]:
            st.info(n_)
        note = " ".join(r["note"])
        _insight(note)
        meth, refs = _methodology("automata", module=cxr, tag="g", kind="life",
                                  period=r["period"], steps=int(steps))
        _code(cxr.code("automata"), "or_cx_g_code")
        _exports({tr("population", "السكان"): r["population"]}, "game_of_life", "or_cx_g", meth,
                 refs, note, tr("Game of Life", "لعبة الحياة"))


def _cx_ca_chart(grid, title, tag, square=False):
    g = np.asarray(grid)
    fig = go.Figure(go.Heatmap(z=g, colorscale=[[0, "#ffffff"], [1, "#1f3b57"]], zmin=0, zmax=1,
                               showscale=False, hovertemplate="%{z}<extra></extra>"))
    ch.style_academic(fig, title, x_title="", y_title="", rtl=is_ar())
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, autorange="reversed")
    if square:
        fig.update_yaxes(scaleanchor="x")
    fig.update_layout(height=460)
    _chart(fig, f"or_cx_{tag}_fig", "automaton")


# ==========================================================
# 18. robust, distributionally robust and fuzzy optimisation
# ==========================================================
def _rb_page(guided):
    sub = st.radio(tr("Step", "الخطوة"),
                   ["robust", "chance", "dro", "sample", "fuzzy", "compare"],
                   horizontal=True, key="or_rb_sub",
                   format_func=lambda s: {
                       "robust": tr("🛡️ Robust counterparts", "🛡️ المُكافِئات الحصينة"),
                       "chance": tr("🎲 Chance constraints", "🎲 القيود الاحتمالية"),
                       "dro": tr("📦 Ambiguity sets", "📦 مجموعات الغموض"),
                       "sample": tr("📋 From a sample", "📋 من عيّنة"),
                       "fuzzy": tr("〰️ Fuzzy & soft", "〰️ الضبابي والمرن"),
                       "compare": tr("⚖️ All five, tested", "⚖️ الخمسة مُختبَرة")}[s])
    {"robust": _rb_counter, "chance": _rb_chance, "dro": _rb_dro, "sample": _rb_saa,
     "fuzzy": _rb_fuzzy, "compare": _rb_compare}[sub](guided)


def _rb_inputs(key, with_tolerance=False):
    """The uncertain problem, edited in one grid: nominal coefficients and their half-widths."""
    d = smp.uncertain_farm_demo()
    frame = pd.DataFrame({tr("constraint", "القيد"): d["rows"]})
    for j, cr in enumerate(d["crops"]):
        frame[cr] = [row[j] for row in d["A"]]
    for j, cr in enumerate(d["crops"]):
        frame[f"± {cr}"] = [row[j] for row in d["A_hat"]]
    frame[tr("limit", "الحدّ")] = d["b"]
    if with_tolerance:
        frame[tr("tolerance", "التفاوت")] = d["tolerances"]
    g = _grid(frame, f"{key}_m", height=250,
              label=tr("One row per constraint. The '±' columns are the half-width of the "
                       "uncertainty in each coefficient — zero means that coefficient is known "
                       "exactly, which is the usual case for an accounting identity.",
                       "صفٌّ لكل قيد. وأعمدة «±» هي نصف عرض اللايقين في كل معامل — والصفر يعني "
                       "أن المعامل معلومٌ بالضبط، وهي حال المتطابقات المحاسبية عادةً."))
    k = len(d["crops"])
    mg = _grid(pd.DataFrame({tr("crop", "المحصول"): d["crops"],
                             tr("margin per feddan", "الهامش للفدان"): d["margin"],
                             tr("most feddan", "أقصى فدان"): d["upper"]}),
               f"{key}_c", height=200)
    A = g.iloc[:, 1:1 + k].to_numpy(float)
    Ah = g.iloc[:, 1 + k:1 + 2 * k].to_numpy(float)
    b = g.iloc[:, 1 + 2 * k].to_numpy(float)
    tol = g.iloc[:, 2 + 2 * k].to_numpy(float) if with_tolerance else None
    return {"c": mg.iloc[:, 1].to_numpy(float), "A": A, "A_hat": Ah, "b": b,
            "upper": mg.iloc[:, 2].to_numpy(float),
            "names": [str(x) for x in mg.iloc[:, 0]],
            "rows": [str(x) for x in g.iloc[:, 0]], "tolerances": tol}


def _rb_build(d):
    return rbt.Uncertain(c=d["c"], A=d["A"], b=d["b"], A_hat=d["A_hat"], sense="max",
                         names=d["names"], rows=d["rows"], upper=d["upper"])


def _rb_counter(guided):
    if guided:
        st.info(tr(
            "A linear programme takes its coefficients as facts, and they are not facts. Worse: "
            "its optimal solution sits on as many constraints as it has variables, so the optimum "
            "is the point in the feasible region with the least room on every side at once — "
            "precisely the solution most likely to be infeasible when a number moves. Adding a "
            "safety margin afterwards does not fix that, because where to put the margin is "
            "itself the decision and has to enter the optimisation. Three uncertainty sets are "
            "offered: the box protects against everything going wrong at once, the budgeted set "
            "against at most Γ coefficients doing so, and the ellipsoid against a given number of "
            "standard deviations. Γ is not a taste — it can be read off the violation probability "
            "you are willing to accept.",
            "يأخذ البرنامج الخطي معاملاته وقائع، وهي ليست وقائع. والأسوأ أن حلّه الأمثل يقع على "
            "عددٍ من القيود بقدر متغيراته، فالأمثل هو نقطة منطقة الجدوى الأقلّ فسحةً من كل جانبٍ "
            "في وقتٍ واحد — وهو بعينه الحلّ الأرجح أن يصير غير مجدٍ متى تحرك رقم. وإضافة هامش "
            "أمانٍ لاحقاً لا تُصلح ذلك، لأن موضع الهامش هو القرار نفسه ولا بدّ أن يدخل في "
            "التحسين. وتُعرَض ثلاث مجموعاتٍ للايقين: الصندوقية تحمي من أن يسوء كل شيءٍ معاً، "
            "والمُوازَنة من أن يفعل ذلك Γ معاملاً على الأكثر، والإهليلجية من عددٍ معطىً من "
            "الانحرافات المعيارية. وΓ ليست ذوقاً — بل تُقرأ من احتمال الانتهاك الذي تقبله."))
    d = _rb_inputs("or_rb_r")
    try:
        u = _rb_build(d)
    except (ValueError, TypeError) as ex_:
        st.error(str(ex_))
        return
    nu = int(np.count_nonzero(d["A_hat"]))
    kind = st.radio(tr("Uncertainty set", "مجموعة اللايقين"),
                    ["box", "budgeted", "ellipsoidal"], horizontal=True, key="or_rb_r_k",
                    format_func=lambda k: {
                        "box": tr("box — everything at once", "صندوقية — كل شيءٍ معاً"),
                        "budgeted": tr("budgeted — at most Γ deviate",
                                       "مُوازَنة — Γ على الأكثر"),
                        "ellipsoidal": tr("ellipsoidal — Ω standard deviations",
                                          "إهليلجية — Ω انحرافاً معيارياً")}[k])
    gamma = omega = None
    c1, c2 = st.columns(2)
    if kind == "budgeted":
        nmax = max(int(np.count_nonzero(d["A_hat"], axis=1).max()), 1)
        gamma = c1.slider("Γ", 0.0, float(nmax), min(2.0, float(nmax)), 0.25, key="or_rb_r_g")
        eps = c2.slider(tr("…or pick Γ from a violation target", "…أو اختر Γ من هدف انتهاك"),
                        0.0, 0.5, 0.0, 0.01, key="or_rb_r_e")
        if eps > 0:
            try:
                pick = rbt.gamma_for_risk(nmax, float(eps))
                gamma = pick["gamma"]
                c2.caption(tr(f"Γ = {gamma:.3f} delivers a bound of {pick['achieved']:.4f}",
                              f"Γ = {gamma:.3f} تحقق حدّاً {pick['achieved']:.4f}"))
            except ValueError as ex_:
                c2.warning(str(ex_))
    elif kind == "ellipsoidal":
        omega = c1.slider("Ω", 0.1, 4.0, 1.0, 0.1, key="or_rb_r_o")
        c2.caption(tr(f"Ω ≤ 1 inscribes the ellipsoid in the box; Ω = √k ≈ "
                      f"{np.sqrt(max(nu, 1)):.2f} circumscribes it and costs more.",
                      f"Ω ≤ 1 تجعل الإهليلج محتوىً في الصندوق؛ وΩ = √k ≈ "
                      f"{np.sqrt(max(nu, 1)):.2f} تجعله محيطاً به فيكلّف أكثر."))
    try:
        r = rbt.robust(u, kind=kind, gamma=gamma, omega=omega if omega else 1.0)
    except (ValueError, TypeError) as ex_:
        st.error(str(ex_))
        return
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(tr("Robust objective", "الهدف الحصين"), f"{r['objective']:,.0f}")
    m2.metric(tr("Nominal objective", "الهدف الاسمي"), f"{r['nominal objective']:,.0f}")
    m3.metric(tr("Price of robustness", "ثمن الحصانة"), f"{r['price of robustness']:,.0f}",
              delta=f"{r['price %']:.2f}%", delta_color="inverse")
    m4.metric(tr("Uncertain coefficients", "معاملات غير مؤكدة"), str(nu))
    _table(_flat(r["table"].round(3)))
    _rb_prot_chart(r)
    _table(_flat(r["solution"].round(3)))
    if kind == "budgeted" and gamma is not None:
        with st.expander(tr("Γ against the violation probability it guarantees",
                            "Γ في مقابل احتمال الانتهاك الذي تضمنه")):
            nmax = max(int(np.count_nonzero(d["A_hat"], axis=1).max()), 1)
            gs = np.linspace(0, nmax, min(nmax * 4 + 1, 41))
            bd = pd.DataFrame([{"Γ": float(g),
                                tr("bound", "الحدّ"): rbt.violation_bound(nmax, g)["bound"],
                                tr("normal approximation", "التقريب الطبيعي"):
                                    rbt.violation_bound(nmax, g)["approximation"]} for g in gs])
            _table(_flat(bd.round(5)))
            _rb_bound_chart(bd, gamma)
            vb = rbt.violation_bound(nmax, gamma)
            for n_ in vb["note"]:
                st.info(n_)
    for n_ in r["note"]:
        st.info(n_)
    note = " ".join(r["note"])
    _insight(note)
    meth, refs = _methodology("robust", module=rbr, tag="r", kind=kind,
                              objective=r["objective"], nominal_obj=r["nominal objective"],
                              price=r["price of robustness"], pct=r["price %"],
                              gamma=gamma, omega=omega, n_uncertain=nu,
                              tight=int((r["table"]["room left"] <= 1e-7).sum()))
    _code(rbr.code("robust"), "or_rb_r_code")
    _exports({tr("protection", "الحماية"): r["table"].round(4),
              tr("solution", "الحلّ"): r["solution"].round(4)}, f"robust_{kind}", "or_rb_r",
             meth, refs, note, tr("Robust counterpart", "المُكافِئ الحصين"))


def _rb_prot_chart(r):
    t = r["table"]
    fig = go.Figure()
    fig.add_bar(y=t["constraint"].astype(str), x=t["nominal use"], orientation="h",
                name=tr("nominal use", "الاستخدام الاسمي"), marker_color=PAL[0])
    fig.add_bar(y=t["constraint"].astype(str), x=t["protection"], orientation="h",
                name=tr("protection", "الحماية"), marker_color="#c9a227")
    fig.add_scatter(y=t["constraint"].astype(str), x=t["limit"], mode="markers",
                    name=tr("limit", "الحدّ"),
                    marker=dict(size=13, color="#111", symbol="line-ns-open",
                                line=dict(width=3, color="#111")))
    ch.style_academic(fig, tr("Where each constraint stands, and what the protection costs it",
                              "موضع كل قيد وما تكلّفه الحماية"),
                      x_title="", y_title="", rtl=is_ar())
    fig.update_layout(barmode="stack", height=max(300, 60 * len(t)))
    _chart(fig, "or_rb_r_fig", "protection")


def _rb_bound_chart(bd, gamma):
    fig = go.Figure()
    fig.add_scatter(x=bd["Γ"], y=bd.iloc[:, 1], mode="lines+markers",
                    name=tr("exact bound", "الحدّ الدقيق"),
                    line=dict(color=PAL[0], width=2))
    fig.add_scatter(x=bd["Γ"], y=bd.iloc[:, 2], mode="lines",
                    name=tr("normal approximation", "التقريب الطبيعي"),
                    line=dict(color="#c0392b", width=1.6, dash="dash"))
    fig.add_vline(x=float(gamma), line=dict(color="#111", dash="dot"),
                  annotation_text=tr("chosen", "المختار"))
    ch.style_academic(fig, tr("The violation probability Γ guarantees",
                              "احتمال الانتهاك الذي تضمنه Γ"),
                      x_title="Γ", y_title=tr("probability", "الاحتمال"), rtl=is_ar())
    _chart(fig, "or_rb_r_fig2", "bound")


def _rb_chance(guided):
    if guided:
        st.info(tr(
            "A chance constraint asks for feasibility with a stated probability rather than with "
            "certainty. For normally distributed coefficients the counterpart is exact: the mean "
            "use plus a multiple of its standard deviation must stay within the limit, and the "
            "only approximation is the normality itself. Switching to 'assume nothing' replaces "
            "the normal quantile with the Chebyshev-Scarf constant, which holds for every "
            "distribution with the same mean and covariance — it is attained by a two-point law, "
            "so it cannot be improved without assuming more. The ratio between the two multipliers "
            "is the price of assuming normality, and it is rarely under two.",
            "يطلب القيد الاحتمالي الجدوى باحتمالٍ مُعلَن لا باليقين. ولمعاملاتٍ موزَّعة طبيعياً "
            "يكون المُكافِئ دقيقاً: فالاستخدام المتوسط زائداً مضاعفاً من انحرافه المعياري يجب أن "
            "يبقى داخل الحدّ، والتقريب الوحيد هو الطبيعية نفسها. والتحويل إلى «لا تفترض شيئاً» "
            "يستبدل بالربيع الطبيعي ثابت شيبيشيف-سكارف الذي يصحّ لكل توزيعٍ له المتوسط والتغاير "
            "نفساهما — وهو محقَّقٌ بقانونٍ ذي نقطتين فلا يمكن تحسينه دون افتراض المزيد. والنسبة "
            "بين المضاعفين هي ثمن افتراض الطبيعية، ونادراً ما تقلّ عن اثنين."))
    d = _rb_inputs("or_rb_c")
    c1, c2, c3 = st.columns(3)
    eps = c1.slider("ε", 0.001, 0.49, 0.05, 0.005, key="or_rb_c_e")
    dist = c2.radio(tr("Distribution", "التوزيع"), ["normal", "any"], horizontal=True,
                    key="or_rb_c_d",
                    format_func=lambda x: tr("normal", "طبيعي") if x == "normal"
                    else tr("assume nothing", "لا تفترض شيئاً"))
    joint = c3.checkbox(tr("All constraints together, not each alone",
                           "كل القيود معاً لا كلٌّ وحده"), False, key="or_rb_c_j")
    keep = [i for i in range(len(d["b"])) if d["A_hat"][i].any()]
    if not keep:
        st.warning(tr("No constraint has any uncertainty declared, so there is nothing for a "
                      "chance constraint to do. Put a non-zero half-width in a '±' column.",
                      "لا قيد فيه لايقينٌ مُعلَن، فلا شيء يفعله القيد الاحتمالي. ضع نصف عرضٍ غير "
                      "صفري في أحد أعمدة «±»."))
        return
    # a declared half-width is read as about two standard deviations of a symmetric deviation
    sd_frac = st.slider(tr("A '±' half-width is this many standard deviations",
                           "نصف العرض «±» يساوي هذا العدد من الانحرافات المعيارية"),
                        1.0, 3.0, 2.0, 0.5, key="or_rb_c_s")
    sd = np.asarray(d["A_hat"], float) / float(sd_frac)
    try:
        r = rbt.chance(d["c"], d["A"], d["b"], A_sd=sd, epsilon=float(eps), sense="max",
                       joint=bool(joint), names=d["names"], rows=d["rows"], upper=d["upper"],
                       distribution=dist)
    except (ValueError, TypeError, np.linalg.LinAlgError) as ex_:
        st.error(str(ex_))
        return
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(tr("Objective", "الهدف"), f"{r['objective']:,.0f}")
    m2.metric(tr("Multiplier used", "المضاعف المستعمل"), f"{r['kappa']:.3f}")
    m3.metric(tr("Normal would be", "الطبيعي"), f"{r['kappa normal']:.3f}")
    m4.metric(tr("Assuming nothing", "دون افتراض"), f"{r['kappa any']:.3f}",
              delta=f"{r['kappa any'] / max(r['kappa normal'], 1e-9):.2f}×", delta_color="off")
    _table(_flat(r["table"].round(3)))
    _rb_chance_chart(r, float(eps))
    _table(_flat(r["solution"].round(3)))
    for n_ in r["note"]:
        st.info(n_)
    note = " ".join(r["note"])
    _insight(note)
    meth, refs = _methodology("chance", module=rbr, tag="c", epsilon=float(eps),
                              epsilon_each=r["epsilon each"], joint=bool(joint),
                              m=len(d["b"]), kappa=r["kappa"],
                              kappa_normal=r["kappa normal"], kappa_any=r["kappa any"],
                              distribution=dist)
    _code(rbr.code("chance"), "or_rb_c_code")
    _exports({tr("margins", "الهوامش"): r["table"].round(4),
              tr("solution", "الحلّ"): r["solution"].round(4)}, "chance_constrained",
             "or_rb_c", meth, refs, note, tr("Chance constraints", "القيود الاحتمالية"))


def _rb_chance_chart(r, eps):
    es = np.r_[np.linspace(0.001, 0.05, 12), np.linspace(0.06, 0.45, 14)]
    rows = []
    for e in es:
        rows.append({"ε": float(e), tr("normal", "طبيعي"): float(rbt._z(1 - e)),
                     tr("assume nothing", "دون افتراض"): float(np.sqrt((1 - e) / e))})
    t = pd.DataFrame(rows)
    fig = go.Figure()
    fig.add_scatter(x=t["ε"], y=t.iloc[:, 1], mode="lines", name=tr("normal", "طبيعي"),
                    line=dict(color=PAL[0], width=2))
    fig.add_scatter(x=t["ε"], y=t.iloc[:, 2], mode="lines",
                    name=tr("assume nothing (Chebyshev-Scarf)", "دون افتراض (شيبيشيف-سكارف)"),
                    line=dict(color="#c0392b", width=2, dash="dash"))
    fig.add_vline(x=float(eps), line=dict(color="#111", dash="dot"),
                  annotation_text=tr("chosen ε", "ε المختارة"))
    ch.style_academic(fig, tr("The safety multiplier, and what assuming normality saves",
                              "مضاعف الأمان وما يوفّره افتراض الطبيعية"),
                      x_title="ε", y_title=tr("standard deviations", "انحرافات معيارية"),
                      rtl=is_ar())
    fig.update_yaxes(type="log")
    _chart(fig, "or_rb_c_fig", "chance")


def _rb_dro(guided):
    if guided:
        st.info(tr(
            "Distributionally robust optimisation sits between robust and stochastic: a "
            "distribution is assumed, but only its moments or its distance from the sample, and "
            "the worst case is taken over every distribution consistent with that. It is the "
            "honest answer when a sample exists but is small. The Wasserstein form has a closed "
            "solution for a linear loss — the sample mean plus the radius times a norm of the "
            "decision — and that identity is worth pausing on: distributionally robust "
            "optimisation over a Wasserstein ball *is* norm regularisation. The penalty added to "
            "a regression for stability turns out to be the exact price of distributional "
            "ambiguity, and two literatures that developed separately are describing the same "
            "object.",
            "يقف التحسين الحصين الموزَّع بين الحصين والعشوائي: فيُفترَض توزيعٌ لكن عزومه أو مسافته "
            "عن العينة فقط، ويُؤخَذ أسوأ حالةٍ على كل توزيعٍ متسقٍ مع ذلك. وهو الجواب الصادق متى "
            "وُجدت عينةٌ صغيرة. ولصيغة واسرشتاين حلٌّ مغلق لخسارةٍ خطية — متوسط العينة زائد نصف "
            "القطر مضروباً في معيارٍ للقرار — وتلك المتطابقة تستحق وقفة: فالتحسين الحصين الموزَّع "
            "على كرة واسرشتاين *هو* تنظيمٌ بالمعيار. فالجزاء المضاف إلى انحدارٍ لأجل الاستقرار "
            "يتبين أنه ثمن الغموض التوزيعي بالضبط، وأدبياتٌ نشأت منفصلةً تصف الشيء نفسه."))
    d = _rb_inputs("or_rb_d")
    S = smp.uncertain_samples_demo()
    which = st.radio(tr("Ambiguity set", "مجموعة الغموض"), ["wasserstein", "moment"],
                     horizontal=True, key="or_rb_d_k",
                     format_func=lambda k: tr("Wasserstein — around the sample",
                                              "واسرشتاين — حول العينة") if k == "wasserstein"
                     else tr("moments — mean and covariance only",
                             "العزوم — المتوسط والتغاير فقط"))
    keep = [i for i in range(len(d["b"])) if np.asarray(d["A_hat"])[i].any()]
    row = st.selectbox(tr("Which constraint carries the ambiguity", "أي قيدٍ يحمل الغموض"),
                       keep, key="or_rb_d_r", format_func=lambda i: d["rows"][i]) if keep else None
    if row is None:
        st.warning(tr("No constraint has uncertainty declared.", "لا قيد فيه لايقينٌ مُعلَن."))
        return
    if which == "wasserstein":
        c1, c2 = st.columns(2)
        rho = c1.slider("ρ", 0.0, 2000.0, 200.0, 25.0, key="or_rb_d_rho")
        nm = c2.radio(tr("Transport cost norm", "معيار كلفة النقل"), ["1", "2", "inf"],
                      horizontal=True, key="or_rb_d_n")
        try:
            r = rbt.dro(d["c"], S[:, row, :], A_fixed=[np.ones(len(d["c"]))],
                        b_fixed=[float(d["b"][1])], radius=float(rho), norm=nm, sense="max",
                        names=d["names"], upper=d["upper"], kind="wasserstein")
        except (ValueError, TypeError) as ex_:
            st.error(str(ex_))
            return
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(tr("Sample mean use", "استخدام متوسط العينة"), f"{r['sample mean']:,.0f}")
        m2.metric(tr("Ambiguity penalty", "جزاء الغموض"), f"{r['penalty']:,.0f}")
        m3.metric(tr("Worst case", "أسوأ حالة"), f"{r['worst case']:,.0f}")
        m4.metric(tr("Dual norm", "المعيار المرافق"), f"‖x‖_{r['dual norm']}")
        _table(_flat(r["table"].round(3)))
        _rb_dro_chart(d, S, row, nm)
        for n_ in r["note"]:
            st.info(n_)
        note = " ".join(r["note"])
        _insight(note)
        meth, refs = _methodology("dro", module=rbr, tag="d", kind="wasserstein",
                                  radius=float(rho), norm=nm, dual=r["dual norm"],
                                  samples=r["samples"], sample_mean=r["sample mean"],
                                  penalty=r["penalty"], worst=r["worst case"])
        sheets = {tr("solution", "الحلّ"): r["table"].round(4)}
    else:
        eps = st.slider("ε", 0.001, 0.4, 0.05, 0.005, key="or_rb_d_e")
        try:
            r = rbt.dro(d["c"], S[:, row, :], b_fixed=[float(d["b"][row])], kind="moment",
                        epsilon=float(eps), sense="max", names=d["names"], upper=d["upper"])
        except (ValueError, TypeError, np.linalg.LinAlgError) as ex_:
            st.error(str(ex_))
            return
        m1, m2, m3 = st.columns(3)
        m1.metric(tr("Objective", "الهدف"), f"{r['objective']:,.0f}")
        m2.metric(tr("Multiplier (distribution-free)", "المضاعف (دون توزيع)"),
                  f"{r['kappa any']:.3f}")
        m3.metric(tr("Normal would be", "الطبيعي"), f"{r['kappa normal']:.3f}")
        _table(_flat(r["table"].round(3)))
        for n_ in r["note"]:
            st.info(n_)
        note = " ".join(r["note"])
        _insight(note)
        meth, refs = _methodology("dro", module=rbr, tag="d", kind="moment",
                                  epsilon=float(eps))
        sheets = {tr("margins", "الهوامش"): r["table"].round(4)}
    _code(rbr.code("dro"), "or_rb_d_code")
    _exports(sheets, f"dro_{which}", "or_rb_d", meth, refs, note,
             tr("Distributionally robust", "الحصين الموزَّع"))


def _rb_dro_chart(d, S, row, nm):
    vals = S[:, row, :]
    fig = go.Figure()
    for j, nmj in enumerate(d["names"]):
        fig.add_histogram(x=vals[:, j], name=str(nmj), opacity=0.6, nbinsx=24,
                          marker_color=PAL[j % len(PAL)])
        fig.add_vline(x=float(np.asarray(d["A"])[row, j]),
                      line=dict(color=PAL[j % len(PAL)], dash="dot"))
    ch.style_academic(fig, tr("What the sample actually looks like — the dotted lines are the "
                              "nominal values",
                              "ما تبدو عليه العينة فعلاً — والخطوط المنقّطة هي القيم الاسمية"),
                      x_title=tr("coefficient", "المعامل"), y_title=tr("draws", "السحبات"),
                      rtl=is_ar())
    fig.update_layout(barmode="overlay")
    _chart(fig, "or_rb_d_fig", "samples")


def _rb_saa(guided):
    if guided:
        st.info(tr(
            "Here the scenarios are the distribution: no shape is assumed, and the requirement is "
            "that at least a stated share of the observed draws be satisfied. A binary variable "
            "per scenario records whether it is, which makes the problem a mixed-integer "
            "programme — the honest cost of not assuming a shape, and the reason the sample has "
            "to be small enough to solve and large enough to mean something. The in-sample "
            "satisfaction rate is optimistically biased, and not slightly: these are the "
            "scenarios the solution was fitted to satisfy. The held-out test below is the only "
            "thing here that estimates the true violation probability.",
            "هنا السيناريوهات هي التوزيع: فلا يُفترَض شكل، والمطلوب أن تُستوفى حصةٌ مُعلَنة من "
            "السحبات المرصودة على الأقل. ومتغيرٌ ثنائي لكل سيناريو يسجّل أذلك، فتصير المسألة "
            "برنامجاً مختلطاً — وهي كلفة عدم افتراض شكلٍ بصدق، وسبب وجوب أن تكون العينة صغيرةً "
            "بما يُحلّ وكبيرةً بما يعني شيئاً. ومعدل الاستيفاء داخل العينة متحيّزٌ تفاؤلياً ولا "
            "قليلاً: فهذه هي السيناريوهات التي لوئم الحلّ على استيفائها. والاختبار المحجوز أدناه "
            "هو الشيء الوحيد هنا الذي يقدّر احتمال الانتهاك الحقيقي."))
    d = _rb_inputs("or_rb_s")
    S = smp.uncertain_samples_demo()
    c1, c2, c3 = st.columns(3)
    eps = c1.slider("ε", 0.0, 0.5, 0.1, 0.01, key="or_rb_s_e")
    ntrain = c2.slider(tr("Scenarios used to fit", "سيناريوهات الملاءمة"), 20, len(S) - 10, 80,
                       5, key="or_rb_s_n")
    st.caption(tr(f"The remaining {len(S) - ntrain} scenarios are held out and never seen by the "
                  "optimisation.",
                  f"والـ{len(S) - ntrain} الباقية محجوزةٌ لا يراها التحسين."))
    train, test = S[:int(ntrain)], S[int(ntrain):]
    try:
        r = rbt.saa(d["c"], train, d["b"], epsilon=max(float(eps), 1e-6), sense="max",
                    names=d["names"], upper=d["upper"])
    except (ValueError, TypeError) as ex_:
        st.error(str(ex_))
        return
    viol = float(np.mean([bool((test[k] @ r["x"] > np.asarray(d["b"], float) + 1e-7).any())
                          for k in range(len(test))]))
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(tr("Objective", "الهدف"), f"{r['objective']:,.0f}")
    m2.metric(tr("Satisfied in sample", "مُستوفىً في العينة"),
              f"{r['satisfied']}/{len(train)}", delta=f"{r['rate']:.1%}", delta_color="off")
    m3.metric(tr("Violated out of sample", "مُنتهَكٌ خارج العينة"), f"{viol:.1%}",
              delta=tr("target was", "الهدف كان") + f" {eps:.0%}",
              delta_color="inverse" if viol > eps + 1e-9 else "normal")
    m4.metric(tr("big-M", "ثابت M"), f"{r['big_m']:,.0f}")
    if viol > eps + 1e-9:
        st.warning(tr(
            f"The held-out violation rate is {viol:.1%} against the {eps:.0%} enforced in sample. "
            "That gap is the optimistic bias, and it is the reason an in-sample rate should never "
            "be reported as the risk — the solution was fitted to satisfy exactly those draws.",
            f"معدل الانتهاك المحجوز {viol:.1%} في مقابل {eps:.0%} المفروضة في العينة. وتلك "
            "الفجوة هي التحيّز التفاؤلي، وهي سبب ألّا يُعلَن معدل العينة خطراً أبداً — فالحلّ "
            "لوئم على استيفاء تلك السحبات بالضبط."))
    _table(_flat(r["solution"].round(3)))
    _rb_saa_chart(r, test, np.asarray(d["b"], float))
    for n_ in r["note"]:
        st.info(n_)
    note = " ".join(r["note"])
    _insight(note)
    meth, refs = _methodology("saa", module=rbr, tag="s", n_scenarios=len(train),
                              satisfied=r["satisfied"], required=r["required"], rate=r["rate"],
                              epsilon=max(float(eps), 1e-6), big_m=r["big_m"],
                              objective=r["objective"], out_of_sample=viol)
    _code(rbr.code("saa"), "or_rb_s_code")
    _exports({tr("scenarios", "السيناريوهات"): r["table"],
              tr("solution", "الحلّ"): r["solution"].round(4)}, "sample_average", "or_rb_s",
             meth, refs, note, tr("Sample average", "متوسط العينة"))


def _rb_saa_chart(r, test, b):
    worst_in = r["table"]["worst margin"].to_numpy()
    worst_out = np.array([float(np.min(b - test[k] @ r["x"])) for k in range(len(test))])
    fig = go.Figure()
    fig.add_histogram(x=worst_in, name=tr("fitted scenarios", "سيناريوهات الملاءمة"),
                      marker_color=PAL[0], opacity=0.7, nbinsx=24)
    fig.add_histogram(x=worst_out, name=tr("held out", "المحجوزة"), marker_color="#c0392b",
                      opacity=0.7, nbinsx=24)
    fig.add_vline(x=0.0, line=dict(color="#111", dash="dash"),
                  annotation_text=tr("infeasible below this", "غير مجدٍ دون هذا"))
    ch.style_academic(fig, tr("How much room is left in each scenario — and the held-out ones "
                              "are the honest half",
                              "كم تبقى من فسحةٍ في كل سيناريو — والمحجوزة هي النصف الصادق"),
                      x_title=tr("smallest margin", "أصغر هامش"),
                      y_title=tr("scenarios", "سيناريوهات"), rtl=is_ar())
    fig.update_layout(barmode="overlay")
    _chart(fig, "or_rb_s_fig", "saa")


def _rb_fuzzy(guided):
    if guided:
        st.info(tr(
            "A constraint written as a single number is almost never what anybody means. What is "
            "meant is that one figure is comfortable, a larger one tolerable with complaint, and "
            "a larger one still out of the question. A crisp programme cannot express that, so "
            "the usual response is to pick a number and add a margin by hand — which hides the "
            "judgement in a constant where nobody can argue with it. Zimmermann's formulation "
            "puts the judgement in the model: each constraint gets a tolerance, its satisfaction "
            "falls linearly across it, and the programme maximises the least satisfied. λ is what "
            "comes back, and it is a degree of acceptability rather than a probability — λ = 0.8 "
            "does not mean an 80% chance of anything.",
            "القيد المكتوب رقماً واحداً لا يكاد يكون ما يعنيه أحد. فالمعنيّ أن رقماً مريح، وأكبر "
            "منه مقبولٌ مع تذمّر، وأكبر منه مرفوضٌ أصلاً. ولا يستطيع البرنامج الحادّ التعبير عن "
            "ذلك، فالرد المعتاد اختيار رقمٍ وإضافة هامشٍ يدوياً — فيُخفي الحكم في ثابتٍ لا يستطيع "
            "أحد مجادلته. وصياغة زيمرمان تضع الحكم في النموذج: فلكل قيدٍ تفاوت، وينزل استيفاؤه "
            "خطياً عبره، ويعظّم البرنامج أقلّها استيفاءً. وλ هي ما يعود، وهي درجة قبولٍ لا احتمال "
            "— فλ = 0.8 لا تعني فرصةً بنسبة 80% لأي شيء."))
    d = _rb_inputs("or_rb_f", with_tolerance=True)
    t1, t2, t3 = st.tabs([tr("〰️ Soft constraints", "〰️ قيودٌ مرنة"),
                          tr("🔺 Fuzzy coefficients", "🔺 معاملاتٌ ضبابية"),
                          tr("🎚️ How much the tolerances matter",
                             "🎚️ كم تهمّ التفاوتات")])
    sheets, note, meth, refs = {}, [], "", []
    with t1:
        try:
            r = fzz.soft(d["c"], d["A"], d["b"], d["tolerances"], sense="max",
                         names=d["names"], rows=d["rows"], upper=d["upper"])
        except (ValueError, TypeError) as ex_:
            st.error(str(ex_))
            r = None
        if r is not None:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("λ", f"{r['lambda']:.4f}")
            m2.metric(tr("Objective", "الهدف"), f"{r['objective']:,.0f}")
            m3.metric(tr("Crisp optimum (band's floor)", "الأمثل الحادّ (أرض النطاق)"),
                      f"{r['z_lower']:,.0f}")
            m4.metric(tr("Fully stretched (band's ceiling)", "ممدودٌ كاملاً (سقف النطاق)"),
                      f"{r['z_upper']:,.0f}")
            _table(_flat(r["table"].round(3)))
            _rb_fuzzy_chart(r)
            _table(_flat(r["solution"].round(3)))
            for n_ in r["note"]:
                st.info(n_)
            note += r["note"]
            sheets[tr("satisfaction", "الاستيفاء")] = r["table"].round(4)
            worst = r["table"].loc[r["table"]["satisfaction"].idxmin()]
            meth, refs = _methodology("soft", module=rbr, tag="f", lam=r["lambda"],
                                      objective=r["objective"], z_lower=r["z_lower"],
                                      z_upper=r["z_upper"],
                                      obj_satisfaction=r["objective satisfaction"],
                                      worst_constraint=str(worst["constraint"]),
                                      worst_satisfaction=float(worst["satisfaction"]),
                                      m=len(d["b"]))
    with t2:
        spread = st.slider(tr("Each coefficient is this fraction uncertain either way",
                              "كل معامل غير مؤكدٍ بهذه النسبة في الجهتين"),
                           0.02, 0.5, 0.15, 0.01, key="or_rb_f_sp")
        A = np.asarray(d["A"], float)
        b = np.asarray(d["b"], float)
        certain = ~np.asarray(d["A_hat"], float).any(axis=1)
        sp = A * float(spread)
        sp[certain] = 0.0
        bsp = b * float(spread)
        bsp[certain] = 0.0
        try:
            ac = fzz.alpha_cuts(d["c"], A - sp, A, A + sp, b - bsp, b, b + bsp,
                                alphas=np.linspace(0, 1, 6), sense="max", names=d["names"],
                                rows=d["rows"], upper=d["upper"])
            _table(_flat(ac["table"].round(2)))
            _rb_alpha_chart(ac)
            for n_ in ac["note"]:
                st.info(n_)
            note += ac["note"]
            sheets[tr("alpha cuts", "قطوع ألفا")] = ac["table"].round(4)
            t0 = ac["table"]
            w0 = t0[np.isclose(t0["alpha"], 0.0)]
            a1 = t0[np.isclose(t0["alpha"], 1.0)]
            m2_, r2_ = _methodology("alphacuts", module=rbr, tag="a", crisp=ac["crisp"],
                                    width0=float(w0["width"].iloc[0]) if len(w0) else None,
                                    relative=100 * float(w0["width"].iloc[0])
                                    / max(abs(ac["crisp"]), 1e-9) if len(w0) else None,
                                    gap1=float(max(abs(a1["pessimistic"].iloc[0] - ac["crisp"]),
                                                   abs(a1["optimistic"].iloc[0] - ac["crisp"])))
                                    if len(a1) else None,
                                    levels=len(t0),
                                    infeasible=int((~t0["feasible both ends"]).sum()))
            meth = (meth + "\n\n" + m2_) if meth else m2_
            refs = list(refs) + [x for x in r2_ if x not in refs]
        except (ValueError, TypeError) as ex_:
            st.warning(str(ex_))
    with t3:
        try:
            sw = fzz.tolerance_sweep(d["c"], d["A"], d["b"], d["tolerances"], sense="max",
                                     rows=d["rows"], upper=d["upper"])
            _table(_flat(sw["table"].round(4)))
            _rb_sweep_chart(sw)
            for n_ in sw["note"]:
                st.info(n_)
            note += sw["note"]
            sheets[tr("tolerance sweep", "مسح التفاوت")] = sw["table"].round(5)
            ok = sw["table"].dropna()
            if len(ok) > 2:
                sat = ok[ok["lambda"] > 0.999]
                m3_, r3_ = _methodology("sweep", module=rbr, tag="w",
                                        low=float(ok["objective"].iloc[0]),
                                        high=float(ok["objective"].iloc[-1]),
                                        steep=abs(float(ok["objective"].iloc[-1])
                                                  - float(ok["objective"].iloc[0]))
                                        > 0.05 * abs(float(ok["objective"].median())),
                                        saturates_at=float(sat["tolerance ×"].iloc[0])
                                        if len(sat) else None)
                meth = (meth + "\n\n" + m3_) if meth else m3_
                refs = list(refs) + [x for x in r3_ if x not in refs]
        except (ValueError, TypeError) as ex_:
            st.warning(str(ex_))
    if not sheets:
        return
    txt = " ".join(note)
    _insight(txt)
    _code(rbr.code("soft"), "or_rb_f_code")
    _exports(sheets, "fuzzy_programme", "or_rb_f", meth, refs, txt,
             tr("Fuzzy programming", "البرمجة الضبابية"))


def _rb_fuzzy_chart(r):
    t = r["table"]
    fig = go.Figure()
    fig.add_bar(y=t["constraint"].astype(str), x=t["satisfaction"], orientation="h",
                marker_color=[PAL[0] if v > r["lambda"] + 1e-9 else "#c0392b"
                              for v in t["satisfaction"]],
                name=tr("satisfaction", "الاستيفاء"))
    fig.add_vline(x=float(r["lambda"]), line=dict(color="#111", dash="dash"),
                  annotation_text="λ")
    ch.style_academic(fig, tr("How satisfied each constraint is — λ is the worst of them, in red",
                              "مدى استيفاء كل قيد — وλ أسوأها، بالأحمر"),
                      x_title=tr("membership", "العضوية"), y_title="", rtl=is_ar())
    fig.update_xaxes(range=[0, 1.02])
    fig.update_layout(height=max(280, 60 * len(t)))
    _chart(fig, "or_rb_f_fig", "fuzzy")


def _rb_alpha_chart(ac):
    t = ac["table"]
    fig = go.Figure()
    fig.add_scatter(x=t["alpha"], y=t["optimistic"], mode="lines+markers",
                    name=tr("optimistic", "متفائل"), line=dict(color=PAL[0], width=2))
    fig.add_scatter(x=t["alpha"], y=t["pessimistic"], mode="lines+markers",
                    name=tr("pessimistic", "متشائم"), fill="tonexty",
                    fillcolor="rgba(31,59,87,0.12)", line=dict(color="#c0392b", width=2))
    if np.isfinite(ac["crisp"]):
        fig.add_hline(y=float(ac["crisp"]), line=dict(color="#111", dash="dot"),
                      annotation_text=tr("crisp optimum", "الأمثل الحادّ"))
    ch.style_academic(fig, tr("The band narrows to the crisp optimum at α = 1 — which is the check",
                              "يضيق النطاق إلى الأمثل الحادّ عند α = 1 — وذلك هو التحقق"),
                      x_title="α", y_title=tr("objective", "الدالة الهدفية"), rtl=is_ar())
    _chart(fig, "or_rb_a_fig", "alphacuts")


def _rb_sweep_chart(sw):
    t = sw["table"].dropna()
    fig = go.Figure()
    fig.add_scatter(x=t["tolerance ×"], y=t["objective"], mode="lines+markers",
                    name=tr("objective", "الدالة الهدفية"), line=dict(color=PAL[0], width=2))
    fig.add_scatter(x=t["tolerance ×"], y=t["lambda"], mode="lines+markers", name="λ",
                    line=dict(color=PAL[2], width=2), yaxis="y2")
    fig.update_layout(yaxis2=dict(title="λ", overlaying="y", side="right", showgrid=False,
                                  range=[0, 1.02]))
    ch.style_academic(fig, tr("Scaling every tolerance together", "تحجيم كل التفاوتات معاً"),
                      x_title=tr("× the stated tolerances", "× التفاوتات المُعلَنة"),
                      y_title=tr("objective", "الدالة الهدفية"), rtl=is_ar())
    _chart(fig, "or_rb_w_fig", "sweep")


def _rb_compare(guided):
    if guided:
        st.info(tr(
            "Five approaches, each solved on its own terms, then every solution scored on the "
            "same fresh realisations it never saw. That last step is what makes the table worth "
            "anything: an approach that looks best in its own objective and turns out infeasible "
            "a quarter of the time is not best, and nothing in the five optimisation outputs says "
            "so. What the table cannot supply is the cost of infeasibility — what it actually "
            "means to run short of water in August — and that is the number the decision turns "
            "on. It belongs to the planner, and picking a default here would be worse than "
            "leaving it blank.",
            "خمسة مناهج، حُلّ كلٌّ منها بشرطه، ثم قُيّم كل حلٍّ على التحقيقات الجديدة نفسها التي "
            "لم يرها. وتلك الخطوة الأخيرة هي ما يجعل للجدول قيمة: فمنهجٌ يبدو الأفضل في دالته "
            "ويتبيّن أنه غير مجدٍ في ربع الحالات ليس الأفضل، ولا شيء في مُخرَجات التحسين الخمسة "
            "يقول ذلك. والذي لا يستطيع الجدول تقديمه هو كلفة عدم الجدوى — ما يعنيه فعلاً نقص "
            "المياه في أغسطس — وهو الرقم الذي يتوقف عليه القرار. وهو للمخطِّط، واختيار قيمةٍ "
            "افتراضية هنا أسوأ من تركه فارغاً."))
    d = _rb_inputs("or_rb_p")
    try:
        u = _rb_build(d)
    except (ValueError, TypeError) as ex_:
        st.error(str(ex_))
        return
    c1, c2, c3 = st.columns(3)
    nmax = max(int(np.count_nonzero(d["A_hat"], axis=1).max()), 1)
    gamma = c1.slider("Γ", 0.0, float(nmax), min(2.0, float(nmax)), 0.25, key="or_rb_p_g")
    omega = c2.slider("Ω", 0.1, 3.0, 1.0, 0.1, key="or_rb_p_o")
    eps = c3.slider("ε", 0.01, 0.5, 0.1, 0.01, key="or_rb_p_e")
    draws = st.select_slider(tr("Fresh realisations to test on", "تحقيقات جديدة للاختبار"),
                             [500, 2000, 5000], value=2000, key="or_rb_p_d")
    S = smp.uncertain_samples_demo()
    try:
        r = rbt.compare(u, samples=S, epsilon=float(eps), gamma=float(gamma),
                        omega=float(omega), draws=int(draws))
    except (ValueError, TypeError) as ex_:
        st.error(str(ex_))
        return
    t = r["table"]
    det = t[t["approach"] == "deterministic"].iloc[0]
    m1, m2, m3 = st.columns(3)
    m1.metric(tr("Deterministic objective", "الهدف الحتمي"), f"{det['objective']:,.0f}")
    m2.metric(tr("…and it fails this often", "…ويخفق بهذا القدر"),
              f"{det['violated %']:.1f}%", delta=tr("of realisations", "من التحقيقات"),
              delta_color="off")
    safe = t[(t["violated %"] <= 1e-9) & np.isfinite(t["objective"])]
    if len(safe):
        best = safe.loc[safe["objective"].idxmax()]
        m3.metric(tr("Best that never fails", "أفضل ما لا يخفق"), str(best["approach"]),
                  delta=f"−{abs(det['objective'] - best['objective']):,.0f}",
                  delta_color="inverse")
    _table(_flat(t.round(3)))
    _rb_frontier_chart(t)
    for n_ in r["note"]:
        st.info(n_)
    note = " ".join(r["note"])
    _insight(note)
    meth, refs = _methodology("compare", module=rbr, tag="p", draws=int(draws),
                              det_obj=float(det["objective"]),
                              det_viol=float(det["violated %"]),
                              best_safe=str(best["approach"]) if len(safe) else None,
                              best_safe_obj=float(best["objective"]) if len(safe) else None,
                              price=abs(float(det["objective"]) - float(best["objective"]))
                              if len(safe) else None,
                              partial=int(((t["violated %"] > 1e-9)
                                           & (t["violated %"] < det["violated %"])).sum()))
    _code(rbr.code("compare"), "or_rb_p_code")
    _exports({tr("comparison", "المقارنة"): t.round(4)}, "robust_comparison", "or_rb_p", meth,
             refs, note, tr("Five approaches compared", "خمسة مناهج مقارنة"))


def _rb_frontier_chart(t):
    ok = t.dropna(subset=["objective", "violated %"])
    fig = go.Figure()
    fig.add_scatter(x=ok["violated %"], y=ok["objective"], mode="markers+text",
                    text=ok["approach"].astype(str), textposition="top center",
                    textfont=dict(size=10),
                    marker=dict(size=15, color=[PAL[i % len(PAL)] for i in range(len(ok))]),
                    name=tr("approaches", "المناهج"))
    ch.style_academic(fig, tr("The frontier: more objective, more risk of infeasibility",
                              "الجبهة: هدفٌ أكبر، وخطر عدم جدوى أكبر"),
                      x_title=tr("violated % of realisations", "% التحقيقات المُنتهَكة"),
                      y_title=tr("objective", "الدالة الهدفية"), rtl=is_ar())
    _chart(fig, "or_rb_p_fig", "frontier")


# ==========================================================
# 19. metaheuristics & evolutionary optimisation
# ==========================================================
def _mh_page(guided):
    sub = st.radio(tr("Step", "الخطوة"),
                   ["bench", "single", "compare", "tune", "comb", "nsga"],
                   horizontal=True, key="or_mh_sub",
                   format_func=lambda s: {
                       "bench": tr("🎯 The test suite", "🎯 مجموعة الاختبار"),
                       "single": tr("🧬 Run an algorithm", "🧬 تشغيل خوارزمية"),
                       "compare": tr("⚖️ Compare them", "⚖️ مقارنتها"),
                       "tune": tr("🎚️ Tune a parameter", "🎚️ ضبط مُعامِل"),
                       "comb": tr("🗺️ Against a proven optimum", "🗺️ أمام حلٍّ مُبرهَن"),
                       "nsga": tr("🌈 Many objectives", "🌈 أهداف متعدّدة")}[s])
    {"bench": _mh_bench, "single": _mh_single, "compare": _mh_compare, "tune": _mh_tune,
     "comb": _mh_comb, "nsga": _mh_nsga}[sub](guided)


_MH_PROBLEMS = ["sphere", "rosenbrock", "rastrigin", "ackley", "griewank", "schwefel",
                "styblinski"]
_MH_ALGS = ["genetic", "differential", "swarm", "annealing", "bee_colony", "grey_wolf",
            "local_search"]
_MH_ALG_LABEL = {
    "genetic": ("🧬 Genetic algorithm", "🧬 خوارزمية جينية"),
    "differential": ("🔀 Differential evolution", "🔀 تطوّر تفاضلي"),
    "swarm": ("🐦 Particle swarm", "🐦 سرب جزيئات"),
    "annealing": ("🌡️ Simulated annealing", "🌡️ تصليد محاكى"),
    "bee_colony": ("🐝 Bee colony", "🐝 مستعمرة نحل"),
    "grey_wolf": ("🐺 Grey wolf", "🐺 ذئب رمادي"),
    "local_search": ("🔁 Iterated local search", "🔁 بحث محلّي مُكرَّر"),
}


def _mh_problem_pick(key, default="rastrigin"):
    c1, c2 = st.columns([2, 1])
    name = c1.selectbox(tr("Test function", "دالّة الاختبار"), _MH_PROBLEMS,
                        index=_MH_PROBLEMS.index(default), key=f"{key}_p")
    dim = c2.slider(tr("Variables", "المتغيّرات"), 2, 30, 10, key=f"{key}_d")
    p = mhe.problem(name, int(dim))
    st.caption(tr(f"Known optimum: {p['optimum']:,.4g}. "
                  "Because it is known, the distance to it is a measurement.",
                  f"الحلّ الأمثل المعلوم: {p['optimum']:,.4g}. "
                  "ولأنه معلومٌ تكون المسافة إليه قياساً لا تقديراً."))
    return p


# ---------------------------------------------------------------- the suite itself
def _mh_bench(guided):
    if guided:
        _teach(tr("Before any algorithm is judged, the yardstick is checked",
                  "قبل الحكم على أي خوارزمية، يُفحَص المسطرة"),
               tr("Every number on the pages that follow is a distance from a known optimum. So "
                  "the first thing to verify is that those known optima are right: each function "
                  "is evaluated at its own stated best point and the result compared with its "
                  "stated best value. If they disagree, every comparison built on them is wrong "
                  "and nothing in the output would say so. This page runs that check and shows "
                  "the shape of each function, because the shape is what each one tests — a "
                  "narrow curved valley and a field of local minima are different difficulties "
                  "and an algorithm good at one may be poor at the other.",
                  "كل رقمٍ في الصفحات التالية مسافةٌ من حلٍّ أمثل معلوم. فأول ما يجب التحقّق منه "
                  "أن هذه الحلول المعلومة صحيحة: تُقيَّم كل دالّة عند أفضل موضعٍ مُعلَنٍ لها "
                  "وتُقارن النتيجة بأفضل قيمةٍ مُعلَنة. فإن اختلفا كانت كل مقارنةٍ مبنيةٍ عليهما "
                  "خاطئة ولا شيء في المُخرَج يقول ذلك. وهذه الصفحة تُجري ذلك الفحص وتُظهر شكل كل "
                  "دالّة، لأن الشكل هو ما تختبره: وادٍ ضيّقٌ منحنٍ وحقلٌ من الدنيا المحلّية "
                  "صعوبتان مختلفتان، وخوارزميةٌ بارعةٌ في إحداهما قد تَعجز في الأخرى."))
    t = mhe.verify_suite()
    worst = float(np.nanmax(np.abs(t["discrepancy"].astype(float))))
    ok = worst < 1e-8
    m1, m2 = st.columns(2)
    m1.metric(tr("Functions checked", "دوالّ مفحوصة"), f"{len(t):,}")
    m2.metric(tr("Worst discrepancy", "أسوأ فارق"), f"{worst:.2e}",
              delta=tr("machine precision" if ok else "INVESTIGATE",
                       "دقّة الآلة" if ok else "يجب الفحص"),
              delta_color="off" if ok else "inverse")
    _table(_flat(t))
    _mh_landscape_chart()
    notes = [tr(f"Each of the {len(t)} functions was evaluated at its own stated best point and "
                f"the result compared with its stated best value. The worst discrepancy is "
                f"{worst:.2e}, which is "
                + ("floating-point noise, so the yardstick is sound."
                   if ok else "too large to be rounding — the suite must not be used until it "
                              "is explained."),
                f"قُيّمت كلٌّ من الدوالّ الـ{len(t)} عند أفضل موضعٍ مُعلَنٍ لها وقُورنت النتيجة "
                f"بأفضل قيمةٍ مُعلَنة. وأسوأ فارق {worst:.2e}، وهو "
                + ("ضجيج تقريبٍ عشري، فالمسطرة سليمة."
                   if ok else "أكبر من أن يكون تقريباً — ولا يجوز استخدام المجموعة حتى يُفسَّر.")),
             tr("This check is cheap and it is the one that cannot be skipped: every distance "
                "reported on the pages that follow is measured from these values, so an error "
                "here would propagate into every comparison with nothing to signal it.",
                "هذا الفحص رخيص وهو الذي لا يجوز تخطّيه: فكل مسافةٍ تُبلَّغ في الصفحات التالية "
                "تُقاس من هذه القيم، فخطأٌ هنا ينتشر في كل مقارنةٍ دون ما يُنبِّه إليه.")]
    for n_ in notes:
        st.info(n_)
    note = " ".join(notes)
    _insight(note)
    meth, refs = _methodology("bench", module=mhr, n=len(t), worst=worst)
    _code(mhr.code("bench"), "or_mh_b_code")
    _exports({tr("suite", "المجموعة"): t}, "benchmark_suite", "or_mh_b", meth, refs, note,
             tr("The benchmark suite, verified", "مجموعة الاختبار مُتحقَّقاً منها"))


def _mh_landscape_chart():
    name = st.selectbox(tr("Show the shape of", "أظهر شكل"), _MH_PROBLEMS, index=2,
                        key="or_mh_b_shape")
    p = mhe.problem(name, 2)
    lo, hi = float(np.atleast_1d(p["lo"])[0]), float(np.atleast_1d(p["hi"])[0])
    g = np.linspace(lo, hi, 90)
    X, Y = np.meshgrid(g, g)
    Z = np.array([[p["fn"](np.array([x, y])) for x in g] for y in g])
    fig = go.Figure(go.Contour(x=g, y=g, z=Z, colorscale="Viridis",
                               contours=dict(showlines=False), colorbar=dict(title="f")))
    fig.add_scatter(x=[float(p["argmin"][0])], y=[float(p["argmin"][1])], mode="markers",
                    marker=dict(size=14, symbol="star", color="white",
                                line=dict(width=1.5, color="black")),
                    name=tr("known optimum", "الحلّ الأمثل"))
    ch.style_academic(fig, tr(f"{name} in two variables — every basin is a trap",
                              f"{name} بمتغيّرين — وكل حوضٍ مصيدة"),
                      x_title="x₁", y_title="x₂", rtl=is_ar())
    _chart(fig, "or_mh_b_fig", f"{name}_landscape")


# ---------------------------------------------------------------- one algorithm, many runs
def _mh_single(guided):
    if guided:
        _teach(tr("One run tells you almost nothing", "تشغيلةٌ واحدة لا تكاد تقول شيئاً"),
               tr("These algorithms are random. Start one from a different seed and it finishes "
                  "somewhere else. So the output of a single run is a draw from a distribution, "
                  "and the best of twenty draws is partly a statistic about luck. Papers in this "
                  "field very often report that best figure alone, which is the commonest fault "
                  "in the literature. This page runs the algorithm many times and reports the "
                  "whole distribution — best, median, worst, spread, and how often it actually "
                  "reached the optimum — and it also shows you by how much a best-only report "
                  "would have overstated the method.",
                  "هذه الخوارزميات عشوائية. ابدأها ببذرةٍ مختلفة فتنتهي في مكانٍ آخر. فمُخرَج "
                  "تشغيلةٍ واحدة سحبةٌ من توزيع، وأفضل عشرين سحبةً إحصاءةٌ للحظّ جزئياً. "
                  "والأوراق في هذا الحقل تُبلِّغ كثيراً عن ذلك الأفضل وحده، وهو أشيع خطأ في "
                  "هذا الأدب. وهذه الصفحة تُشغّل الخوارزمية مرّاتٍ كثيرة وتُبلِّغ عن التوزيع "
                  "كاملاً — الأفضل والوسيط والأسوأ والتشتّت وكم مرّةً بلغت الحلّ الأمثل فعلاً — "
                  "وتُظهر أيضاً مقدار ما كان الإبلاغ عن الأفضل وحده سيُبالِغ به."))
    p = _mh_problem_pick("or_mh_s")
    c1, c2, c3 = st.columns(3)
    alg = c1.selectbox(tr("Algorithm", "الخوارزمية"), _MH_ALGS, index=1, key="or_mh_s_a",
                       format_func=lambda a: tr(*_MH_ALG_LABEL[a]))
    runs = c2.slider(tr("Independent runs", "تشغيلات مستقلّة"), 3, 30, 12, key="or_mh_s_r")
    evals = c3.select_slider(tr("Evaluations per run", "تقييمات لكل تشغيلة"),
                             [2000, 5000, 10000, 20000, 50000], value=10000, key="or_mh_s_e")
    st.caption(tr("The budget is counted in function evaluations, not iterations — one "
                  "iteration of a population method costs the whole population, so an "
                  "iteration budget silently favours it.",
                  "تُحسب الميزانية بتقييمات الدالّة لا بالتكرارات — فتكرارٌ واحد لخوارزميةٍ ذات "
                  "مجتمعٍ يكلّف المجتمع كاملاً، فميزانيةُ التكرارات تُرجّحها خفيةً."))
    r = mhe.multi_run(alg, p, runs=int(runs), budget=int(evals), seed=1)
    s = r["table"].iloc[0]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(tr("Best run", "أفضل تشغيلة"), f"{s['best']:,.4g}")
    m2.metric(tr("Median — the headline", "الوسيط — الرقم المُعتبَر"), f"{s['median']:,.4g}",
              delta=f"+{s['median'] - s['best']:,.3g}", delta_color="inverse")
    m3.metric(tr("Worst run", "أسوأ تشغيلة"), f"{s['worst']:,.4g}")
    m4.metric(tr("Reached the optimum", "بلغت الحلّ الأمثل"),
              f"{float(r['reached']):.0f}%")
    _table(_flat(r["table"]))
    _mh_spread_chart(r, p)
    _mh_band_chart(r)
    for n_ in r["note"]:
        st.info(n_)
    note = " ".join(r["note"])
    _insight(note)
    meth, refs = _methodology("single", module=mhr, algorithm=alg, problem=str(p["name"]),
                              runs=int(runs), evals=int(evals), best=float(s["best"]),
                              median=float(s["median"]), worst=float(s["worst"]),
                              sd=float(s["sd"]), hit=float(r["reached"]) / 100.0,
                              optimum=float(p["optimum"]))
    _code(mhr.code("single"), "or_mh_s_code")
    _exports({tr("runs", "التشغيلات"): r["table"]}, "metaheuristic_runs", "or_mh_s", meth,
             refs, note, tr("One algorithm, many runs", "خوارزمية واحدة، تشغيلات كثيرة"))


def _mh_spread_chart(r, p):
    vals = np.asarray(r["bests"], float)
    fig = go.Figure()
    fig.add_box(y=vals, name=tr("runs", "التشغيلات"), boxpoints="all", jitter=0.5,
                pointpos=-1.7, marker=dict(color=PAL[0], size=7),
                line=dict(color=PAL[0]))
    fig.add_hline(y=float(p["optimum"]), line_dash="dash", line_color="green",
                  annotation_text=tr("known optimum", "الحلّ الأمثل المعلوم"))
    ch.style_academic(fig, tr("Every run, not just the best one",
                              "كل تشغيلة، لا الأفضل وحدها"),
                      y_title=tr("objective reached", "الهدف المُحقَّق"), rtl=is_ar())
    _chart(fig, "or_mh_s_fig1", "run_spread")


def _mh_band_chart(r):
    """The envelope across runs, not one curve — the width of the band is the risk."""
    b = r.get("band")
    if b is None or len(b) == 0:
        return
    b = pd.DataFrame(b)
    x = b["evaluation"].astype(float)
    fig = go.Figure()
    fig.add_scatter(x=x, y=b["worst"].astype(float), mode="lines", line=dict(width=0),
                    showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=x, y=b["best"].astype(float), mode="lines", line=dict(width=0),
                    fill="tonexty", fillcolor="rgba(120,120,160,0.20)",
                    name=tr("best-to-worst run", "من الأفضل إلى الأسوأ"))
    fig.add_scatter(x=x, y=b["median"].astype(float), mode="lines",
                    line=dict(width=2.4, color=PAL[0]),
                    name=tr("median run", "التشغيلة الوسيطة"))
    ch.style_academic(fig, tr("Best-so-far across every run — the width of the band is what a "
                              "single curve hides",
                              "الأفضل-حتى-الآن على كل التشغيلات — وعرض النطاق هو ما يُخفيه "
                              "منحنىً واحد"),
                      x_title=tr("function evaluations", "تقييمات الدالّة"),
                      y_title=tr("best so far", "الأفضل حتى الآن"), rtl=is_ar())
    fig.update_yaxes(type="log")
    _chart(fig, "or_mh_s_fig2", "convergence_band")


# ---------------------------------------------------------------- comparison
def _mh_compare(guided):
    if guided:
        _teach(tr("There is no best algorithm — only a better one for this problem",
                  "لا توجد خوارزميةٌ أفضل — بل خوارزميةٌ أفضل لهذه المسألة"),
               tr("The no-free-lunch theorem says that averaged over every possible objective "
                  "function, all of these algorithms perform identically. That sounds abstract "
                  "until you run a panel like this one and watch different algorithms win on "
                  "different functions. So a claim that one method is best is really a claim "
                  "about a class of problem, and it holds only for the budget and the parameter "
                  "settings it was measured at. Two rules make the table honest: every algorithm "
                  "gets the same number of function evaluations, and the summary is a mean rank "
                  "rather than a mean objective — because objectives on different functions are "
                  "not on a common scale and averaging them just measures whichever function is "
                  "largest.",
                  "تقول مبرهنة انعدام الغداء المجاني إن المتوسّط على كل دالّةٍ هدفية ممكنة يجعل "
                  "كل هذه الخوارزميات متساوية الأداء. ويبدو ذلك مجرّداً حتى تُشغّل لوحةً كهذه "
                  "فترى خوارزمياتٍ مختلفة تتصدّر دوالَّ مختلفة. فالقول إن طريقةً ما هي الأفضل "
                  "هو في الحقيقة قولٌ عن صنفٍ من المسائل، ولا يصحّ إلا عند الميزانية "
                  "والمُعامِلات التي قيس عندها. وقاعدتان تجعلان الجدول أميناً: تساوي عدد "
                  "تقييمات الدالّة للجميع، وأن يكون الملخّص رُتبةً متوسّطة لا قيمةً متوسّطة — "
                  "لأن القيم على دوالٍّ مختلفة ليست على مقياسٍ واحد فمتوسّطها يقيس أكبرها "
                  "مقياساً وحده."))
    c1, c2 = st.columns(2)
    algs = c1.multiselect(tr("Algorithms", "الخوارزميات"), _MH_ALGS,
                          default=["genetic", "differential", "swarm", "annealing"],
                          key="or_mh_c_a", format_func=lambda a: tr(*_MH_ALG_LABEL[a]))
    probs = c2.multiselect(tr("Test functions", "دوالّ الاختبار"), _MH_PROBLEMS,
                           default=["sphere", "rosenbrock", "rastrigin", "ackley"],
                           key="or_mh_c_p")
    c3, c4, c5 = st.columns(3)
    dim = c3.slider(tr("Variables", "المتغيّرات"), 2, 20, 5, key="or_mh_c_d")
    runs = c4.slider(tr("Runs each", "تشغيلات لكل"), 3, 15, 5, key="or_mh_c_r")
    evals = c5.select_slider(tr("Evaluations each", "تقييمات لكل"),
                             [2000, 4000, 8000, 16000], value=4000, key="or_mh_c_e")
    if len(algs) < 2 or len(probs) < 1:
        st.warning(tr("Pick at least two algorithms and one function.",
                      "اختر خوارزميتين على الأقل ودالّةً واحدة."))
        return
    r = mhe.compare(algs, probs, runs=int(runs), budget=int(evals), dim=int(dim), seed=1)
    t = r["table"]
    ranks = (t.groupby("algorithm")["rank on this problem"].mean()
             .sort_values().rename(tr("mean rank", "الرُّتبة المتوسّطة")))
    winners = int(r["wins"]["algorithm"].nunique()) if len(r["wins"]) else 0
    m1, m2 = st.columns(2)
    m1.metric(tr("Best mean rank", "أفضل رُتبةٍ متوسّطة"), str(ranks.index[0]),
              delta=f"{float(ranks.iloc[0]):.2f}", delta_color="off")
    m2.metric(tr("Algorithms winning ≥1 function", "خوارزميات تصدّرت دالّةً أو أكثر"),
              f"{winners:,}",
              delta=tr("no free lunch, measured", "انعدام الغداء المجاني، مقيساً"),
              delta_color="off")
    _table(_flat(r["table"]))
    _mh_rank_chart(r)
    for n_ in r["note"]:
        st.info(n_)
    note = " ".join(r["note"])
    _insight(note)
    meth, refs = _methodology("compare", module=mhr, algorithms=len(algs), problems=len(probs),
                              runs=int(runs), evals=int(evals), winner=str(ranks.index[0]),
                              winners=winners)
    _code(mhr.code("compare"), "or_mh_c_code")
    _exports({tr("runs", "التشغيلات"): t, tr("ranks", "الرُّتب"): ranks.reset_index(),
              tr("winners", "المتصدّرون"): r["wins"]},
             "algorithm_comparison", "or_mh_c", meth, refs, note,
             tr("Algorithms compared on one budget", "خوارزميات مقارنة على ميزانيةٍ واحدة"))


def _mh_rank_chart(r):
    t = r["table"]
    fig = go.Figure()
    for i, pr in enumerate(sorted(t["problem"].astype(str).unique())):
        sl = t[t["problem"].astype(str) == pr]
        fig.add_bar(x=sl["algorithm"].astype(str),
                    y=sl["rank on this problem"].astype(float), name=str(pr),
                    marker_color=PAL[i % len(PAL)])
    ch.style_academic(fig, tr("Rank on each function — a short bar is a good rank",
                              "الرُّتبة على كل دالّة — والعمود القصير رُتبةٌ جيّدة"),
                      x_title=tr("algorithm", "الخوارزمية"),
                      y_title=tr("rank (1 = best)", "الرُّتبة (١ = الأفضل)"), rtl=is_ar())
    fig.update_layout(barmode="group")
    _chart(fig, "or_mh_c_fig", "ranks")


# ---------------------------------------------------------------- tuning
def _mh_tune(guided):
    if guided:
        _teach(tr("A difference smaller than the noise is not a difference",
                  "فارقٌ أصغر من الضجيج ليس فارقاً"),
               tr("Tuning a parameter means running the algorithm at several settings and "
                  "picking the best. The trap is that each setting's result is itself a random "
                  "draw, so with one run per setting you will reliably 'discover' a best value "
                  "that is simply the luckiest draw. This page replicates every setting and puts "
                  "the run-to-run spread next to the between-setting spread, so you can see "
                  "whether the parameter matters at all. A parameter that turns out to be "
                  "insensitive over the range you care about is a useful finding, not a failed "
                  "experiment — it is one fewer thing to justify.",
                  "ضبط المُعامِل يعني تشغيل الخوارزمية عند عدّة قيمٍ واختيار الأفضل. والمصيدة أن "
                  "نتيجة كل قيمةٍ هي نفسها سحبةٌ عشوائية، فبتشغيلةٍ واحدة لكل قيمة ستكتشف دائماً "
                  "«أفضل قيمة» هي في الحقيقة أوفر السحبات حظّاً. وهذه الصفحة تُكرّر كل قيمة "
                  "وتضع تشتّت التشغيلات جوار تشتّت القيم، فترى هل للمُعامِل أثرٌ أصلاً. "
                  "والمُعامِل الذي يتبيّن أنه غير حسّاسٍ على المدى المُهمّ نتيجةٌ نافعة لا تجربةٌ "
                  "فاشلة — فهو أمرٌ أقلّ يحتاج تبريراً."))
    p = _mh_problem_pick("or_mh_t")
    c1, c2 = st.columns(2)
    alg = c1.selectbox(tr("Algorithm", "الخوارزمية"), _MH_ALGS, index=1, key="or_mh_t_a",
                       format_func=lambda a: tr(*_MH_ALG_LABEL[a]))
    opts = mhe.tunable(alg)
    if not opts:
        st.warning(tr("That algorithm exposes no parameter to sweep here.",
                      "هذه الخوارزمية لا تعرض مُعامِلاً للفحص هنا."))
        return
    par = c2.selectbox(tr("Parameter", "المُعامِل"), list(opts), key="or_mh_t_pm")
    lo, hi, dflt = opts[par]
    c3, c4, c5 = st.columns(3)
    a = c3.number_input(tr("From", "من"), value=float(lo), key="or_mh_t_lo")
    b = c4.number_input(tr("To", "إلى"), value=float(hi), key="or_mh_t_hi")
    k = c5.slider(tr("Settings", "عدد القيم"), 3, 8, 5, key="or_mh_t_k")
    c6, c7 = st.columns(2)
    reps = c6.slider(tr("Replications each", "تكرارات لكل قيمة"), 3, 15, 5, key="or_mh_t_r")
    evals = c7.select_slider(tr("Evaluations each", "تقييمات لكل"), [2000, 5000, 10000],
                             value=5000, key="or_mh_t_e")
    values = [float(x) for x in np.linspace(float(a), float(b), int(k))]
    r = mhe.tune(alg, p, {par: values}, runs=int(reps), budget=int(evals), seed=1)
    t = r["table"]
    med = t["median"].astype(float)
    spread = float(med.max() - med.min())
    noise = float(t["sd"].astype(float).median())
    best_at = float(r["best"][par])
    m1, m2, m3 = st.columns(3)
    m1.metric(tr("Best setting", "أفضل قيمة"), f"{best_at:,.4g}",
              delta=f"{tr('median', 'الوسيط')} {float(r['best']['median']):,.4g}",
              delta_color="off")
    m2.metric(tr("Range across settings", "المدى بين القيم"), f"{spread:,.4g}")
    m3.metric(tr("Typical run-to-run sd", "الانحراف المعتاد بين التشغيلات"), f"{noise:,.4g}",
              delta=tr("parameter matters" if spread > 2 * noise else "within noise",
                       "للمُعامِل أثر" if spread > 2 * noise else "داخل الضجيج"),
              delta_color="off")
    _table(_flat(t))
    _mh_tune_chart(t, par)
    for n_ in r["note"]:
        st.info(n_)
    note = " ".join(r["note"])
    _insight(note)
    meth, refs = _methodology("tune", module=mhr, parameter=str(par), values=int(k),
                              reps=int(reps), best=f"{best_at:,.4g}", spread=spread)
    _code(mhr.code("tune"), "or_mh_t_code")
    _exports({tr("sweep", "الفحص"): t}, "parameter_tuning", "or_mh_t", meth, refs, note,
             tr("A parameter swept with replication", "مُعامِل مفحوص بالتكرار"))


def _mh_tune_chart(t, par):
    x = t[par].astype(float)
    fig = go.Figure()
    fig.add_scatter(x=x, y=t["worst"].astype(float), mode="lines", line=dict(width=0),
                    showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=x, y=t["best"].astype(float), mode="lines", line=dict(width=0),
                    fill="tonexty", fillcolor="rgba(120,120,160,0.18)",
                    name=tr("best-to-worst run", "من الأفضل إلى الأسوأ"))
    fig.add_scatter(x=x, y=t["median"].astype(float), mode="lines+markers",
                    line=dict(width=2.4, color=PAL[0]), marker=dict(size=9),
                    name=tr("median", "الوسيط"))
    ch.style_academic(fig, tr("The band is the run-to-run spread — a line that stays inside it "
                              "is not a real effect",
                              "النطاق هو تشتّت التشغيلات — وخطٌّ يبقى داخله ليس أثراً حقيقياً"),
                      x_title=str(par), y_title=tr("objective", "الهدف"), rtl=is_ar())
    _chart(fig, "or_mh_t_fig", "tuning")


# ---------------------------------------------------------------- against a proven optimum
def _mh_comb(guided):
    if guided:
        _teach(tr("Calibrate the heuristic where the answer is known",
                  "عاير الخوارزمية حيث الجواب معلوم"),
               tr("On a real routing or packing problem nobody knows the optimum, which is why a "
                  "heuristic is being used at all — and that is exactly why its quality cannot "
                  "be read off its own output. The way out is to run it on instances small "
                  "enough to solve exactly, where the optimum is proven, and measure the gap "
                  "there. That gives a calibration you can carry to the large instances. One "
                  "thing to watch for: a gap that comes out negative means the heuristic beat a "
                  "proven optimum, which is impossible — so one of the two is wrong and it must "
                  "be investigated rather than reported as a triumph.",
                  "في مسألة توجيهٍ أو تعبئةٍ حقيقية لا يعرف أحدٌ الحلّ الأمثل، ولهذا تُستخدم "
                  "الخوارزمية التقريبية أصلاً — ولهذا بالضبط لا يمكن قراءة جودتها من مُخرَجها. "
                  "والمخرج أن تُشغَّل على حالاتٍ صغيرةٍ بما يكفي لحلّها بالضبط، حيث يكون الحلّ "
                  "الأمثل مُبرهَناً، وتُقاس الفجوة هناك. فيكون ذلك معايرةً تُحمل إلى الحالات "
                  "الكبيرة. وأمرٌ يجب الحذر منه: فجوةٌ تخرج سالبةً تعني أن التقريبية تغلّبت على "
                  "حلٍّ مُبرهَن، وهذا مستحيل — فأحدهما خاطئ، ويجب الفحص لا الإبلاغ عن انتصار."))
    kind = st.radio(tr("Problem", "المسألة"), ["ant", "tabu", "knapsack"], horizontal=True,
                    key="or_mh_k_k", format_func=lambda k: {
                        "ant": tr("🐜 Routing — ant colony", "🐜 التوجيه — مستعمرة النمل"),
                        "tabu": tr("🚫 Routing — tabu search", "🚫 التوجيه — البحث المحرّم"),
                        "knapsack": tr("🎒 Knapsack — binary GA",
                                       "🎒 حقيبة الظهر — جينية ثنائية")}[k])
    c1, c2, c3 = st.columns(3)
    if kind == "knapsack":
        n = c1.slider(tr("Items", "البنود"), 8, 24, 16, key="or_mh_k_n")
    else:
        n = c1.slider(tr("Cities", "المدن"), 6, 10, 9, key="or_mh_k_n")
        st.caption(tr("Capped at ten because the exact comparison enumerates every tour — that "
                      "is the price of a proven optimum.",
                      "محدودٌ بعشرٍ لأن المقارنة الدقيقة تَعدّ كل المسارات — وذلك ثمن حلٍّ "
                      "مُبرهَن."))
    cases = c2.slider(tr("Instances", "الحالات"), 3, 24, 12, key="or_mh_k_c")
    evals = c3.select_slider(tr("Evaluations each", "تقييمات لكل"), [2000, 5000, 10000],
                             value=5000, key="or_mh_k_e")
    r = mhe.against_exact(kind, n=int(n), cases=int(cases), budget=int(evals), seed=1)
    m1, m2, m3 = st.columns(3)
    m1.metric(tr("Reached the proven optimum", "بلغت الحلّ المُبرهَن"),
              f"{r['optimal']}/{r['cases']}")
    m2.metric(tr("Worst gap", "أسوأ فجوة"), f"{r['worst gap']:.2%}")
    m3.metric(tr("Most negative gap", "أكثر فجوةٍ سلبية"), f"{r['min gap']:.2e}",
              delta=tr("floating point only" if r["min gap"] > -1e-9 else "INVESTIGATE",
                       "خطأ تقريب فقط" if r["min gap"] > -1e-9 else "يجب الفحص"),
              delta_color="off" if r["min gap"] > -1e-9 else "inverse")
    _table(_flat(r["table"]))
    _mh_gap_chart(r)
    for n_ in r["note"]:
        st.info(n_)
    note = " ".join(r["note"])
    _insight(note)
    meth, refs = _methodology("combinatorial", module=mhr, kind=kind, n=int(n),
                              cases=int(r["cases"]), optimal=int(r["optimal"]),
                              gap=float(r["worst gap"]), tag=kind)
    _code(mhr.code("combinatorial"), "or_mh_k_code")
    _exports({tr("instances", "الحالات"): r["table"]}, "heuristic_vs_exact", "or_mh_k", meth,
             refs, note, tr("Heuristic against a proven optimum",
                            "تقريبيةٌ أمام حلٍّ مُبرهَن"))


def _mh_gap_chart(r):
    t = r["table"]
    fig = go.Figure()
    fig.add_bar(x=list(range(1, len(t) + 1)), y=t["gap %"].astype(float),
                marker_color=[PAL[0] if g <= 1e-9 else PAL[3]
                              for g in t["gap %"].astype(float)],
                name=tr("gap", "الفجوة"))
    fig.add_hline(y=0, line_color="green",
                  annotation_text=tr("the proven optimum", "الحلّ المُبرهَن"))
    ch.style_academic(fig, tr("Distance from the proven optimum, instance by instance",
                              "المسافة عن الحلّ المُبرهَن، حالةً حالة"),
                      x_title=tr("instance", "الحالة"), y_title="gap %", rtl=is_ar())
    _chart(fig, "or_mh_k_fig", "exact_gap")


# ---------------------------------------------------------------- many objectives
def _mh_nsga(guided):
    if guided:
        _teach(tr("With two objectives there is no single best answer",
                  "بهدفين لا يوجد جوابٌ واحد أفضل"),
               tr("Maximise profit and minimise water use and you will not get one plan — you "
                  "get a set of plans, each of which gives up some profit to save some water, "
                  "and no amount of mathematics can rank them against each other. That set is "
                  "the Pareto front, and NSGA-II approximates it. Choosing a point on it is the "
                  "decision-maker's judgement, not the algorithm's output.\n\nThe hard part is "
                  "knowing whether the front you are looking at is any good. A badly converged "
                  "front looks entirely plausible on a chart. So this page measures the distance "
                  "to the true front and then — the step that is almost never taken — divides it "
                  "by the smallest distance any front of this size could possibly achieve. A "
                  "ratio near one is converged; a ratio of ninety is not, however convincing the "
                  "picture.",
                  "عظِّم الربح وقلِّل استخدام المياه فلن تحصل على خطةٍ واحدة — بل على مجموعة "
                  "خطط، كلٌّ منها تتنازل عن بعض الربح لتوفّر بعض المياه، ولا رياضيات تُرتّبها "
                  "بعضها على بعض. وتلك المجموعة هي جبهة باريتو، وNSGA-II يُقرّبها. واختيار نقطةٍ "
                  "عليها حكمُ صاحب القرار لا مُخرَج الخوارزمية.\n\nوالصعب هو معرفة هل الجبهة "
                  "التي تنظر إليها جيّدة. فالجبهة سيّئة التقارب تبدو معقولةً تماماً على رسم. "
                  "ولذلك تقيس هذه الصفحة المسافة إلى الجبهة الحقيقية ثم — وهي الخطوة التي لا "
                  "تكاد تُتَّخذ — تقسمها على أصغر مسافةٍ يمكن لجبهةٍ بهذا الحجم أن تبلغها "
                  "أصلاً. فالنسبة القريبة من واحدٍ متقاربة، والنسبة تسعون ليست كذلك، مهما كانت "
                  "الصورة مُقنِعة."))
    c1, c2 = st.columns([2, 1])
    name = c1.selectbox(tr("Problem", "المسألة"), list(moa.MOP), index=0, key="or_mh_n_p")
    dim = c2.slider(tr("Variables", "المتغيّرات"), 2, 30, 30, key="or_mh_n_d")
    c3, c4, c5 = st.columns(3)
    pop = c3.select_slider(tr("Population", "المجتمع"), [40, 60, 100, 160], value=100,
                           key="or_mh_n_pop")
    gens = c4.select_slider(tr("Generations", "الأجيال"), [100, 250, 500, 1000], value=500,
                            key="or_mh_n_g")
    eta = c5.slider(tr("Crossover index η", "مُعامِل التهجين η"), 2, 30, 15, key="or_mh_n_e")
    p = moa.mop(name, int(dim))
    r = moa.nsga2(p, pop=int(pop), generations=int(gens), eta_c=float(eta), seed=1,
                  track_every=max(int(gens) // 5, 1))
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(tr("Front size", "حجم الجبهة"), f"{len(r['front']):,}")
    m2.metric("IGD", f"{r['igd']:.5f}")
    ratio = r.get("igd ratio", float("nan"))
    m3.metric(tr("…against its floor", "…بالنسبة لأرضيتها"),
              f"{ratio:.1f}×" if np.isfinite(ratio) else "—",
              delta=tr("converged" if ratio < 2 else "close" if ratio < 5 else "NOT converged",
                       "متقاربة" if ratio < 2 else "قريبة" if ratio < 5 else "غير متقاربة")
              if np.isfinite(ratio) else None,
              delta_color="off" if (np.isfinite(ratio) and ratio < 5) else "inverse")
    m4.metric(tr("Hypervolume", "الحجم المُهيمَن"), f"{r['hypervolume']:,.4f}")
    _mh_front_chart(r, p)
    _mh_igd_chart(r)
    _table(_flat(r["table"].head(40)))
    for n_ in r["note"]:
        st.info(n_)
    note = " ".join(r["note"])
    _insight(note)
    meth, refs = _methodology("nsga2", module=mhr, problem=str(name), pop=int(pop),
                              generations=int(gens), evals=int(pop) * int(gens),
                              size=len(r["front"]), tag="n")
    _methodology("front", module=mhr, igd=float(r["igd"]), floor=float(r.get("igd floor",
                 float("nan"))), ratio=float(ratio), hv=float(r["hypervolume"]),
                 spread=float(r["spread"]), still=float(r.get("still falling", float("nan"))),
                 pop=int(pop), tag="q")
    _code(mhr.code("nsga2"), "or_mh_n_code")
    _exports({tr("front", "الجبهة"): r["table"].round(5)}, "pareto_front", "or_mh_n", meth,
             refs, note, tr("A Pareto front and its quality", "جبهة باريتو وجودتها"))


def _mh_front_chart(r, p):
    F = np.asarray(r["front"], float)
    truth = np.asarray(p.get("front"), float)
    fig = go.Figure()
    if truth is not None and truth.size and truth.shape[1] == 2:
        o = np.argsort(truth[:, 0])
        fig.add_scatter(x=truth[o, 0], y=truth[o, 1], mode="lines",
                        line=dict(width=2, dash="dash", color="rgba(90,90,90,0.75)"),
                        name=tr("true front (analytic)", "الجبهة الحقيقية (تحليلية)"))
    if F.shape[1] == 2:
        fig.add_scatter(x=F[:, 0], y=F[:, 1], mode="markers",
                        marker=dict(size=8, color=PAL[0]),
                        name=tr("approximation", "التقريب"))
        ch.style_academic(fig, tr("The front, against the truth it is approximating",
                                  "الجبهة أمام الحقيقة التي تُقرّبها"),
                          x_title="f₁", y_title="f₂", rtl=is_ar())
    else:
        fig = go.Figure(go.Scatter3d(x=F[:, 0], y=F[:, 1], z=F[:, 2], mode="markers",
                                     marker=dict(size=4, color=PAL[0])))
        fig.update_layout(title=tr("The front in three objectives",
                                   "الجبهة في ثلاثة أهداف"), height=520)
    _chart(fig, "or_mh_n_fig1", "pareto_front")


def _mh_igd_chart(r):
    h = r.get("history")
    if h is None or len(h) == 0:
        return
    h = pd.DataFrame(h)
    if "IGD" not in h.columns:
        return
    floor = float(r.get("igd floor", float("nan")))
    fig = go.Figure()
    fig.add_scatter(x=h[h.columns[0]].astype(float), y=h["IGD"].astype(float),
                    mode="lines+markers", line=dict(width=2.4, color=PAL[0]),
                    name="IGD")
    if np.isfinite(floor) and floor > 0:
        fig.add_hline(y=floor, line_dash="dash", line_color="green",
                      annotation_text=tr("the floor — a perfect front of this size",
                                         "الأرضية — جبهةٌ مثاليةٌ بهذا الحجم"))
    ch.style_academic(fig, tr("Distance to the true front, and the floor it cannot go below",
                              "المسافة إلى الجبهة الحقيقية، والأرضية التي لا تنزل عنها"),
                      x_title=tr("generation", "الجيل"), y_title="IGD", rtl=is_ar())
    fig.update_yaxes(type="log")
    _chart(fig, "or_mh_n_fig2", "igd_history")


# ==========================================================
# 20. AI-driven operations research
# ==========================================================
def _ai_page(guided):
    sub = st.radio(tr("Step", "الخطوة"),
                   ["bayes", "surrogate", "spo", "solver", "constraints"],
                   horizontal=True, key="or_ai_sub",
                   format_func=lambda s: {
                       "bayes": tr("🎯 Expensive evaluations", "🎯 تقييماتٌ مُكلِّفة"),
                       "surrogate": tr("🪞 Surrogate models", "🪞 نماذج بديلة"),
                       "spo": tr("🔗 Forecast for the decision", "🔗 تنبُّؤٌ من أجل القرار"),
                       "solver": tr("🌿 Learning inside the solver", "🌿 التعلّم داخل الحلّ"),
                       "constraints": tr("📏 Learned constraints", "📏 قيودٌ متعلَّمة")}[s])
    {"bayes": _ai_bayes, "surrogate": _ai_surrogate, "spo": _ai_spo, "solver": _ai_solver,
     "constraints": _ai_constraints}[sub](guided)


# ---------------------------------------------------------------- Bayesian optimisation
def _ai_bayes(guided):
    if guided:
        _teach(tr("When an evaluation costs a season, thirty of them is the whole budget",
                  "حين يُكلِّف التقييم موسماً، تكون ثلاثون تقييماً هي الميزانية كلّها"),
               tr("The algorithms on the previous page assume evaluations are nearly free: "
                  "twenty thousand of them is a few seconds of arithmetic. That assumption "
                  "fails for most problems an economist actually meets — a simulation that "
                  "takes a minute a run, a field trial that takes a season, a survey that costs "
                  "money. At a budget of thirty, a genetic algorithm has barely finished "
                  "initialising.\n\nWhat changes is that it becomes worth spending real "
                  "computation deciding where to look next. A model is fitted to what has been "
                  "seen and the next point maximises something the model can compute. The model "
                  "is wrong, of course; the point is that a wrong model consulted carefully "
                  "still beats a guess when guesses are scarce. Measured on this platform's own "
                  "benchmark suite at forty evaluations, this method had the best median on all "
                  "six functions — and it costs twenty-five seconds a run where differential "
                  "evolution costs milliseconds, so it wins per evaluation and loses per second.",
                  "خوارزميات الصفحة السابقة تفترض أن التقييم شبه مجاني: عشرون ألف تقييمٍ ثوانٍ "
                  "من الحساب. ويسقط هذا الافتراض في معظم ما يلقاه الاقتصادي فعلاً — محاكاةٌ "
                  "تستغرق دقيقةً للتشغيلة، أو تجربةٌ حقلية تستغرق موسماً، أو مسحٌ يُكلِّف "
                  "مالاً. وبميزانية ثلاثين تقييماً تكون الخوارزمية الجينية قد فرغت من التهيئة "
                  "فقط.\n\nوالذي يتغيّر أن إنفاق حسابٍ حقيقيٍّ على اختيار الموضع التالي يصير "
                  "مُجزياً. فيُقدَّر نموذجٌ على ما رُئي، ويُختار الموضع التالي بتعظيم ما "
                  "يستطيع النموذج حسابه. والنموذج خاطئٌ بالطبع؛ والمقصود أن نموذجاً خاطئاً "
                  "يُستشار بعناية يتفوّق على التخمين حين تكون التخمينات شحيحة. وقياساً على "
                  "مجموعة الاختبار نفسها عند أربعين تقييماً، كان لهذه الطريقة أفضل وسيطٍ على "
                  "الدوالّ الستّ كلّها — وكلفتها 25 ثانيةً للتشغيلة حيث يكلّف التطوّر التفاضلي "
                  "أجزاءً من الثانية، فهي تفوز بالتقييم وتخسر بالثانية."))
    p = _mh_problem_pick("or_ai_b", default="ackley")
    c1, c2, c3 = st.columns(3)
    budget = c1.select_slider(tr("Evaluations in total", "التقييمات كلّها"),
                              [20, 30, 40, 60, 80], value=40, key="or_ai_b_n")
    acq = c2.selectbox(tr("Acquisition", "دالّة الاكتساب"), ["ei", "pi", "lcb"],
                       key="or_ai_b_a", format_func=lambda a: {
                           "ei": tr("Expected improvement", "التحسّن المتوقَّع"),
                           "pi": tr("Probability of improvement", "احتمال التحسّن"),
                           "lcb": tr("Lower confidence bound", "الحدّ الأدنى للثقة")}[a])
    ker = c3.selectbox(tr("Kernel", "النواة"), ["matern52", "matern32", "rbf"],
                       key="or_ai_b_k")
    r = aio.bayesopt(p, budget=int(budget), kind=acq, kernel_kind=ker, seed=1)
    d = r["design"]
    n0 = int((d["stage"] == "initial").sum())
    m1, m2, m3 = st.columns(3)
    m1.metric(tr("Best found", "أفضل ما وُجد"), f"{r['best']:,.5g}",
              delta=f"{r['best'] - float(p['optimum']):+,.4g} "
                    + tr("from the known optimum", "عن الحلّ الأمثل"), delta_color="off")
    m2.metric(tr("Spent on the design", "أُنفق على التصميم"),
              f"{n0}/{int(budget)}", delta=f"{n0 / int(budget):.0%}",
              delta_color="inverse" if n0 / int(budget) > 0.5 else "off")
    gain = float(d.loc[d["stage"] == "initial", "f"].min() - d["f"].min())
    m3.metric(tr("The modelling bought", "ما اشترته النمذجة"), f"{gain:,.5g}",
              delta=tr("improvement on the design", "تحسُّنٌ على التصميم"), delta_color="off")
    _ai_bayes_chart(d, p)
    if int(np.atleast_1d(p["lo"]).size) == 2:
        _ai_posterior_chart(p, d)
    _table(_flat(d.round(6)))
    for n_ in r["note"]:
        st.info(n_)
    note = " ".join(r["note"])
    _insight(note)
    meth, refs = _methodology("bayes", module=aior, budget=int(budget), initial=n0,
                              acquisition=acq, kernel=ker, best=float(r["best"]), gain=gain,
                              evaluations=int(r["evaluations"]))
    _code(aior.code("bayes"), "or_ai_b_code")
    _exports({tr("design", "التصميم"): d.round(6)}, "bayesian_optimisation", "or_ai_b", meth,
             refs, note, tr("Optimisation on a small budget", "تحسينٌ بميزانيةٍ صغيرة"))


def _ai_bayes_chart(d, p):
    fig = go.Figure()
    for stage, col, sym in (("initial", PAL[2], "square"), ("model-chosen", PAL[0], "circle")):
        sl = d[d["stage"] == stage]
        fig.add_scatter(x=sl.index + 1, y=sl["f"].astype(float), mode="markers",
                        marker=dict(size=9, color=col, symbol=sym),
                        name=tr(stage, "التصميم الابتدائي" if stage == "initial"
                                else "اختارها النموذج"))
    fig.add_scatter(x=d.index + 1, y=d["best so far"].astype(float), mode="lines",
                    line=dict(width=2.4, color=PAL[1]),
                    name=tr("best so far", "الأفضل حتى الآن"))
    fig.add_hline(y=float(p["optimum"]), line_dash="dash", line_color="green",
                  annotation_text=tr("known optimum", "الحلّ الأمثل المعلوم"))
    ch.style_academic(fig, tr("Every evaluation spent, and what it bought",
                              "كل تقييمٍ أُنفق، وما اشتراه"),
                      x_title=tr("evaluation", "التقييم"),
                      y_title=tr("objective", "الهدف"), rtl=is_ar())
    _chart(fig, "or_ai_b_fig1", "bayesopt_progress")


def _ai_posterior_chart(p, d):
    """What the model believes, next to where it chose to look — only drawn in two variables."""
    lo = np.atleast_1d(np.asarray(p["lo"], float))
    hi = np.atleast_1d(np.asarray(p["hi"], float))
    X = d[["x1", "x2"]].to_numpy(float)
    y = d["f"].to_numpy(float)
    try:
        gp = aio.GP("matern52").fit(X, y, seed=1)
    except Exception:
        return
    g1 = np.linspace(lo[0], hi[0], 60)
    g2 = np.linspace(lo[1], hi[1], 60)
    G = np.array([[a, b_] for b_ in g2 for a in g1])
    mu, sd = gp.predict(G)
    for z, ttl, key in ((mu, tr("What the model believes (posterior mean)",
                                "ما يعتقده النموذج (المتوسّط البعدي)"), "mean"),
                        (sd, tr("Where it is still unsure (posterior sd)",
                                "حيث ما زال غير متأكّد (الانحراف البعدي)"), "sd")):
        fig = go.Figure(go.Contour(x=g1, y=g2, z=z.reshape(len(g2), len(g1)),
                                   colorscale="Viridis", contours=dict(showlines=False)))
        fig.add_scatter(x=X[:, 0], y=X[:, 1], mode="markers",
                        marker=dict(size=8, color="white", line=dict(width=1.4, color="black")),
                        name=tr("evaluated", "ما قُيّم"))
        ch.style_academic(fig, ttl, x_title="x₁", y_title="x₂", rtl=is_ar())
        _chart(fig, f"or_ai_b_fig_{key}", f"posterior_{key}")


# ---------------------------------------------------------------- surrogates
def _ai_surrogate(guided):
    if guided:
        _teach(tr("A surrogate's optimum is not the function's optimum",
                  "الحلّ الأمثل للبديل ليس الحلّ الأمثل للدالّة"),
               tr("Fit a cheap stand-in to a handful of expensive runs, optimise the stand-in, "
                  "and report the answer. This is what engineers do when one evaluation is a "
                  "finite-element run, and it is the method here most likely to mislead — "
                  "because the surrogate's optimum gets reported as the function's and the two "
                  "can be very far apart.\n\nTwo things are therefore always shown. "
                  "Cross-validated error, because an interpolating surrogate has *zero* error "
                  "at its own data by construction: quoting its in-sample fit is not a weak "
                  "check, it is no check at all. And the true value at the surrogate's own "
                  "proposed optimum, paid for with a real evaluation — which on a curved valley "
                  "can be out by hundreds while the surrogate looks like an excellent fit.",
                  "قدِّر نموذجاً رخيصاً بديلاً على حفنةٍ من التشغيلات المُكلِّفة، ثم عظِّم "
                  "البديل وأبلِغ عن الجواب. هذا ما يفعله المهندسون حين يكون التقييم الواحد "
                  "تشغيلَ عناصرَ محدودة، وهو أكثر طرق هذه الصفحة تضليلاً — لأن الحلّ الأمثل "
                  "للبديل يُبلَّغ كأنه حلّ الدالّة، وقد يتباعدان كثيراً جداً.\n\nولذلك "
                  "يُعرَض أمران دائماً. خطأ التحقّق المتقاطع، لأن النموذج المُستوفي خطؤه "
                  "**صفرٌ** على بياناته بحكم البناء: فالاستشهاد بمطابقته الداخلية ليس فحصاً "
                  "ضعيفاً بل ليس فحصاً. والقيمة الحقيقية عند الموضع الأمثل الذي اقترحه البديل، "
                  "بإنفاق تقييمٍ فعليٍّ عليها — وقد تُخطئ بالمئات في وادٍ منحنٍ والبديل يبدو "
                  "مطابقةً ممتازة."))
    p = _mh_problem_pick("or_ai_s", default="rosenbrock")
    c1, c2, c3 = st.columns(3)
    model = c1.selectbox(tr("Surrogate", "البديل"), ["gp", "rbf", "quadratic", "forest"],
                         key="or_ai_s_m", format_func=lambda m: {
                             "gp": tr("Gaussian process", "عمليةٌ غاوسية"),
                             "rbf": tr("Radial basis functions", "دوالّ أساسٍ شعاعية"),
                             "quadratic": tr("Quadratic response surface",
                                             "سطحُ استجابةٍ تربيعي"),
                             "forest": tr("Random forest", "غابةٌ عشوائية")}[m])
    budget = c2.select_slider(tr("Evaluations in total", "التقييمات كلّها"),
                              [40, 60, 90, 120], value=60, key="or_ai_s_n")
    folds = c3.slider(tr("Cross-validation folds", "طبقات التحقّق"), 3, 8, 5,
                      key="or_ai_s_f")
    rbf = "multiquadric"
    if model == "rbf":
        rbf = st.selectbox(tr("Basis", "الأساس"),
                           ["multiquadric", "inverse", "gaussian", "linear", "cubic",
                            "thin_plate"], key="or_ai_s_rb")
    r = aio.surrogate(p, budget=int(budget), model=model, rbf=rbf, folds=int(folds), seed=1)
    h = r["rounds"]
    m1, m2, m3 = st.columns(3)
    m1.metric(tr("Best found", "أفضل ما وُجد"), f"{r['best']:,.5g}")
    if len(h):
        m2.metric(tr("Cross-validated RMSE", "جذر متوسّط المربعات (متقاطع)"),
                  f"{float(h['cv RMSE'].iloc[-1]):,.5g}",
                  delta=f"R² {float(h['cv R²'].iloc[-1]):.4f}", delta_color="off")
        worst = float(np.nanmax(np.abs(h["surrogate error there"].astype(float))))
        m3.metric(tr("Worst error at its own optimum", "أسوأ خطأٍ عند موضعه الأمثل"),
                  f"{worst:,.5g}",
                  delta=tr("the number that decides it", "الرقم الحاسم"), delta_color="off")
        _ai_surrogate_chart(h)
        _table(_flat(h.round(6)))
    for n_ in r["note"]:
        st.info(n_)
    note = " ".join(r["note"])
    _insight(note)
    meth, refs = _methodology(
        "surrogate", module=aior, model=model, design=int(h["design points"].iloc[0])
        if len(h) else 0, rounds=len(h), folds=int(folds),
        rmse=float(h["cv RMSE"].iloc[-1]) if len(h) else float("nan"),
        r2=float(h["cv R²"].iloc[-1]) if len(h) else float("nan"),
        worst_error=float(np.nanmax(np.abs(h["surrogate error there"].astype(float))))
        if len(h) else float("nan"))
    _code(aior.code("surrogate"), "or_ai_s_code")
    _exports({tr("rounds", "الدورات"): h.round(6)} if len(h) else {}, "surrogate_model",
             "or_ai_s", meth, refs, note,
             tr("A surrogate, and its honest error", "نموذجٌ بديل وخطؤه الأمين"))


def _ai_surrogate_chart(h):
    fig = ch.make_subplots(specs=[[{"secondary_y": True}]]) if hasattr(ch, "make_subplots") \
        else go.Figure()
    x = h["round"].astype(float)
    fig.add_bar(x=x, y=np.abs(h["surrogate error there"].astype(float)),
                marker_color=PAL[3], name=tr("|error at its own optimum|",
                                             "|الخطأ عند موضعه الأمثل|"))
    fig.add_scatter(x=x, y=h["cv RMSE"].astype(float), mode="lines+markers",
                    line=dict(width=2.4, color=PAL[0]), marker=dict(size=9),
                    name=tr("cross-validated RMSE", "جذر متوسّط المربعات المتقاطع"))
    ch.style_academic(fig, tr("Held-out error, and the error where it actually matters",
                              "الخطأ المحجوز، والخطأ حيث يُهمّ فعلاً"),
                      x_title=tr("round", "الدورة"), y_title=tr("error", "الخطأ"), rtl=is_ar())
    fig.update_yaxes(type="log")
    _chart(fig, "or_ai_s_fig", "surrogate_error")


# ---------------------------------------------------------------- predict then optimise
def _ai_spo(guided):
    if guided:
        _teach(tr("A forecast that feeds a decision should be judged by the decision",
                  "التنبؤ الذي يُغذّي قراراً يُحكَم عليه بالقرار"),
               tr("The usual pipeline is two independent stages: predict the costs or margins "
                  "as accurately as possible, then optimise using the predictions. Each stage "
                  "is done well on its own terms. The trouble is that the first stage's terms "
                  "are the wrong ones — least squares reduces error everywhere, including where "
                  "being wrong changes no decision, and it will trade a large reduction in "
                  "harmless error for a small increase in the error that flips the optimal "
                  "choice.\n\nWhat matters is decision regret: what your decision cost against "
                  "what it would have cost knowing the truth. SPO+ targets that directly, and "
                  "its gradient needs just one extra solve of the same optimisation per "
                  "observation.\n\nWhether it helps is not a matter of taste. It turns on "
                  "whether the decision is sensitive to prediction error — and the share of "
                  "decisions that were already optimal measures exactly that, from the standard "
                  "pipeline alone, before you commit to the harder one.",
                  "المسار المعتاد مرحلتان مستقلّتان: تنبَّأ بالكلف أو الهوامش بأدقّ ما يمكن، ثم "
                  "حسِّن بالتنبؤات. وكل مرحلةٍ مُتقَنةٌ بشرطها. والمشكلة أن شرط الأولى خاطئ — "
                  "فالمربعات الصغرى تُقلّل الخطأ في كل مكان، ومنه حيث لا يُغيّر الخطأ أيّ "
                  "قرار، وتُبادل انخفاضاً كبيراً في خطأٍ غير مؤذٍ بارتفاعٍ صغيرٍ في الخطأ الذي "
                  "يقلب الاختيار الأمثل.\n\nوالمهمّ هو أسف القرار: ما كلّفك قرارك مقابل ما كان "
                  "سيُكلِّفك لو عرفتَ الحقيقة. وSPO+ يستهدف ذلك مباشرةً، ويحتاج اشتقاقه حلّاً "
                  "إضافياً واحداً لنفس مسألة التحسين لكل مشاهدة.\n\nوهل يُفيد؟ ليس أمر ذوق. "
                  "يعتمد على حساسية القرار لخطأ التنبؤ — ونسبة القرارات المثالية أصلاً تقيس "
                  "ذلك بالضبط، من المسار المعتاد وحده، قبل الالتزام بالأصعب."))
    kind = st.radio(tr("Decision problem", "مسألة القرار"), ["path", "crops"],
                    horizontal=True, key="or_ai_p_k", format_func=lambda k: {
                        "path": tr("🗺️ Shortest path (sensitive decision)",
                                   "🗺️ أقصر مسار (قرارٌ حسّاس)"),
                        "crops": tr("🌾 Cropping plan (robust decision)",
                                    "🌾 خطّة محاصيل (قرارٌ متين)")}[k])
    c1, c2, c3 = st.columns(3)
    n = c1.select_slider(tr("Observations", "المشاهدات"), [120, 200, 300], value=200,
                         key="or_ai_p_n")
    ep = c2.select_slider(tr("Training epochs", "حقب التدريب"), [15, 30, 50], value=30,
                          key="or_ai_p_e")
    lr = c3.select_slider(tr("Step size", "حجم الخطوة"), [0.01, 0.03, 0.05, 0.1], value=0.05,
                          key="or_ai_p_l")
    d = spo.demo(kind, n=int(n), seed=5)
    st.caption(tr(f"Problem: {d['label']}.", f"المسألة: {d['label']}."))
    r = spo.compare(d["X"], d["C"], d["problem"], epochs=int(ep), lr=float(lr), seed=1)
    t = r["table"].set_index("pipeline")
    m1, m2, m3 = st.columns(3)
    better = float(t.loc["SPO+", "mean regret"]) < float(t.loc["two-stage", "mean regret"])
    m1.metric(tr("Regret — standard pipeline", "الأسف — المسار المعتاد"),
              f"{float(t.loc['two-stage', 'mean regret']):,.4f}")
    m2.metric(tr("Regret — SPO+", "الأسف — SPO+"),
              f"{float(t.loc['SPO+', 'mean regret']):,.4f}",
              delta=f"{100 * (float(t.loc['SPO+', 'mean regret']) / max(float(t.loc['two-stage', 'mean regret']), 1e-12) - 1):+.1f}%",
              delta_color="normal" if better else "inverse")
    m3.metric(tr("Decisions already optimal", "قرارات مثالية أصلاً"),
              f"{float(t.loc['two-stage', 'decisions already optimal %']):.0f}%",
              delta=tr("the sensitivity diagnostic", "تشخيص الحساسية"), delta_color="off")
    _table(_flat(r["table"].round(6)))
    _ai_regret_chart(r)
    for n_ in r["note"]:
        st.info(n_)
    note = " ".join(r["note"])
    _insight(note)
    meth, refs = _methodology(
        "spo", module=aior, n=int(n), test=int(round(0.35 * int(n))),
        regret_spo=float(t.loc["SPO+", "mean regret"]),
        regret_two=float(t.loc["two-stage", "mean regret"]),
        mse_spo=float(t.loc["SPO+", "MSE after best rescaling"]),
        mse_two=float(t.loc["two-stage", "MSE after best rescaling"]),
        scale=float(t.loc["SPO+", "scale factor"]),
        optimal_share=float(t.loc["two-stage", "decisions already optimal %"]))
    _code(aior.code("spo"), "or_ai_p_code")
    _exports({tr("comparison", "المقارنة"): r["table"].round(6)}, "predict_then_optimise",
             "or_ai_p", meth, refs, note,
             tr("Two pipelines, judged on the decision", "مساران يُحكَم عليهما بالقرار"))


def _ai_regret_chart(r):
    fig = go.Figure()
    for i, (name, regs) in enumerate(r["regrets"].items()):
        fig.add_box(y=np.asarray(regs, float), name=str(name), boxpoints="all", jitter=0.4,
                    pointpos=-1.6, marker=dict(color=PAL[i % len(PAL)], size=6),
                    line=dict(color=PAL[i % len(PAL)]))
    ch.style_academic(fig, tr("Held-out regret, decision by decision — zero means the decision "
                              "was already right",
                              "الأسف المحجوز، قراراً قراراً — والصفر يعني أن القرار كان صحيحاً "
                              "أصلاً"),
                      y_title=tr("regret", "الأسف"), rtl=is_ar())
    _chart(fig, "or_ai_p_fig", "regret")


# ---------------------------------------------------------------- learning inside the solver
def _ai_solver(guided):
    if guided:
        _teach(tr("These tricks change the work, never the answer",
                  "هذه الحِيَل تُغيّر العمل، لا الجواب"),
               tr("Two ways machine learning gets inside an optimisation. A warm start: a model "
                  "trained on past instances proposes a solution, and the solver uses it to "
                  "prune — which cuts the work, and *cannot* change the optimum, because the "
                  "optimal value is a property of the model and not of the search. A warm start "
                  "that appears to improve the objective has either been handed an infeasible "
                  "point that was accepted, or is being compared against a run that stopped "
                  "early. Both runs are shown here and checked for agreement.\n\nAnd learning "
                  "to branch: strong branching measures the true improvement from branching on "
                  "each variable, which is accurate and expensive, so a cheap model is trained "
                  "to imitate it. Both are computed here and the rank correlation between them "
                  "reported — because branching order changes how long the search takes and "
                  "never what it returns, so a learned rule cannot make the answer wrong, only "
                  "the claimed speed-up hollow.",
                  "طريقتان يَدخل بهما التعلّم الآلي في التحسين. البداية الدافئة: نموذجٌ مُدرَّب "
                  "على حالاتٍ سابقة يقترح حلّاً فيستخدمه الحلّال للتقليم — فيُقلّل العمل، "
                  "و**لا يستطيع** تغيير الحلّ الأمثل، لأن القيمة المثلى خاصّيةٌ للنموذج لا "
                  "للبحث. وبداية دافئة تُحسّن الهدف إمّا أُعطيت نقطةً غير مقبولةٍ فقُبلت، "
                  "وإمّا تُقارن بتشغيلٍ توقّف مبكراً. والتشغيلان معروضان هنا ومفحوصٌ "
                  "تطابقهما.\n\nوتعلُّم التفرّع: التفرّع القوي يقيس التحسّن الحقيقي من "
                  "التفرّع على كل متغيّر، وهو دقيقٌ ومُكلِّف، فيُدرَّب نموذجٌ رخيصٌ على "
                  "محاكاته. والاثنان محسوبان هنا ويُبلَّغ ارتباط الرُّتَب بينهما — لأن ترتيب "
                  "التفرّع يُغيّر زمن البحث ولا يُغيّر ما يُعيده، فقاعدةٌ متعلَّمةٌ لا تستطيع "
                  "إخطاء الجواب، بل إفراغ التسريع المُدَّعى."))
    c1, c2, c3 = st.columns(3)
    n = c1.slider(tr("Decision variables", "متغيّرات القرار"), 6, 20, 12, key="or_ai_v_n")
    rows = c2.slider(tr("Constraints", "القيود"), 1, 5, 3, key="or_ai_v_m")
    seed = c3.number_input(tr("Instance", "الحالة"), 1, 999, 3, key="or_ai_v_s")
    rng = np.random.default_rng(int(seed))
    c = -rng.uniform(1, 9, int(n))
    A = rng.uniform(1, 5, (int(rows), int(n)))
    b = rng.uniform(10, 30, int(rows))
    up = rng.integers(1, 5, int(n)).astype(float)
    # a greedy incumbent, standing in for a learned proposal
    w = np.zeros(int(n))
    for j in np.argsort(c):
        while w[j] < up[j] and (A @ (w + np.eye(int(n))[j]) <= b).all():
            w[j] += 1
    ws = spo.warm_start(c, A, b, up, incumbent=w)
    bs = spo.branch_scores(c, A, b, up)
    m1, m2, m3 = st.columns(3)
    m1.metric(tr("Optimum (cold start)", "الحلّ الأمثل (بدايةٌ باردة)"),
              f"{ws['objective']:,.6g}")
    if "warm objective" in ws:
        m2.metric(tr("Optimum (with the cutoff)", "الحلّ الأمثل (مع القطع)"),
                  f"{ws['warm objective']:,.6g}",
                  delta=tr("identical, as it must be" if ws.get("objectives agree")
                           else "DIFFERENT — a bug",
                           "متطابق، كما يجب" if ws.get("objectives agree")
                           else "مختلف — خلل"),
                  delta_color="off" if ws.get("objectives agree") else "inverse")
    else:
        m2.metric(tr("Proposed solution", "الحلّ المُقترَح"),
                  tr("not feasible", "غير مقبول"),
                  delta=tr("so it was not used", "فلم يُستخدَم"), delta_color="off")
    if len(bs["correlations"]):
        best = bs["correlations"].iloc[0]
        m3.metric(tr("Best cheap score", "أفضل درجةٍ رخيصة"), str(best["cheap score"]),
                  delta=f"ρ = {float(best['rank correlation with strong branching']):+.3f}",
                  delta_color="off")
    if len(bs["table"]):
        _ai_branch_chart(bs)
        _table(_flat(bs["table"].round(6)))
    if len(bs["correlations"]):
        _table(_flat(bs["correlations"].round(4)))
    notes = list(ws.get("note", [])) + list(bs.get("note", []))
    for n_ in notes:
        st.info(n_)
    note = " ".join(notes)
    _insight(note)
    best_name, rho, nv = "", float("nan"), len(bs["table"])
    if len(bs["correlations"]):
        best_name = str(bs["correlations"].iloc[0]["cheap score"])
        rho = float(bs["correlations"].iloc[0]["rank correlation with strong branching"])
    meth, refs = _methodology("solver", module=aior, agree=ws.get("objectives agree"),
                              cold=float(ws["objective"]),
                              warm=float(ws.get("warm objective", float("nan"))),
                              best_score=best_name, correlation=rho, variables=nv)
    _code(aior.code("solver"), "or_ai_v_code")
    _exports({tr("branching", "التفرّع"): bs["table"].round(6)} if len(bs["table"]) else {},
             "learned_solving", "or_ai_v", meth, refs, note,
             tr("Learning inside the solver", "التعلّم داخل الحلّ"))


def _ai_branch_chart(bs):
    t = bs["table"]
    fig = go.Figure()
    fig.add_scatter(x=t["strong branching (exact)"].astype(float),
                    y=t["pseudocost"].astype(float), mode="markers+text",
                    text=[f"x{int(v) + 1}" for v in t["variable"]], textposition="top center",
                    marker=dict(size=11, color=PAL[0]),
                    name=tr("pseudocost", "تكلفة الظلّ"))
    fig.add_scatter(x=t["strong branching (exact)"].astype(float),
                    y=t["fractionality"].astype(float), mode="markers",
                    marker=dict(size=9, color=PAL[3], symbol="diamond"),
                    name=tr("fractionality", "الكسرية"))
    ch.style_academic(fig, tr("Cheap scores against the exact thing they imitate",
                              "الدرجات الرخيصة أمام ما تُحاكيه بالضبط"),
                      x_title=tr("strong branching (exact, expensive)",
                                 "التفرّع القوي (دقيقٌ مُكلِّف)"),
                      y_title=tr("cheap score", "الدرجة الرخيصة"), rtl=is_ar())
    fig.update_xaxes(type="log")
    _chart(fig, "or_ai_v_fig", "branch_scores")


# ---------------------------------------------------------------- learned constraints
def _ai_constraints(guided):
    if guided:
        _teach(tr("A learned constraint without its two error counts is an assumption",
                  "قيدٌ متعلَّمٌ بلا رقمَي خطئه هو افتراض"),
               tr("Some limits are real but never written down: a rotation a farm will not "
                  "break, a mix a plant cannot run, a combination no operator has ever chosen. "
                  "What is available is a record of what was and was not acceptable, and the "
                  "aim is linear constraints that can enter an optimisation.\n\nEvery choice "
                  "here trades one error against another. A tight hull fits the acceptable "
                  "points well and excludes acceptable points that simply have not been "
                  "observed — which in an optimisation shows up as a plan the model refuses for "
                  "no reason anyone can state. A loose one admits some unacceptable plans "
                  "instead. Both counts are shown, because the choice between the two errors "
                  "belongs to whoever owns the decision, on numbers — not to the method.",
                  "بعض القيود حقيقيةٌ لكنها غير مكتوبة: دورةٌ زراعية لا تخرج عنها المزرعة، أو "
                  "خلطٌ لا يعمل به المصنع، أو تركيبةٌ لم يَخترها مُشغِّلٌ قطّ. والمتاح سجلٌّ "
                  "بما قُبل وما رُفض، والمطلوب قيودٌ خطيةٌ تَدخل التحسين.\n\nوكل اختيارٍ هنا "
                  "يُبادل خطأً بخطأ. فالهيكل الضيّق يُطابق النقاط المقبولة جيّداً ويستبعد "
                  "نقاطاً مقبولةً لم تُرصَد — وفي التحسين يظهر ذلك كخطّةٍ يرفضها النموذج لسببٍ "
                  "لا يستطيع أحدٌ ذكره. والواسع يُدخل بدلاً من ذلك خططاً غير مقبولة. "
                  "والرقمان معروضان، لأن الاختيار بين الخطأين لصاحب القرار على أرقام — لا "
                  "للطريقة."))
    c1, c2, c3 = st.columns(3)
    n = c1.select_slider(tr("Observed decisions", "القرارات المرصودة"),
                         [80, 150, 200, 250, 400], value=200, key="or_ai_c_n")
    d = c2.slider(tr("Decision variables", "متغيّرات القرار"), 2, 5, 3, key="or_ai_c_d")
    tight = c3.slider(tr("How tight the unwritten rule is", "كم القاعدة غير المكتوبة ضيّقة"),
                      0.3, 0.95, 0.6, 0.05, key="or_ai_c_t")
    rng = np.random.default_rng(11)
    X = rng.uniform(0, 10, (int(n), int(d)))
    lim = float(tight) * 10 * int(d) / 2.0
    ok = (X.sum(1) <= lim) & (X[:, -1] <= 10 * float(tight))
    if ok.sum() < 2:
        st.warning(tr("That rule rejects almost everything; loosen it.",
                      "هذه القاعدة ترفض كل شيءٍ تقريباً؛ وسِّعها."))
        return
    r = spo.learn_constraints(X, ok)
    m1, m2, m3 = st.columns(3)
    m1.metric(tr("Acceptable, wrongly excluded", "مقبولٌ استُبعد خطأً"),
              f"{int(r['excluded acceptable'])}")
    m2.metric(tr("Unacceptable, wrongly admitted", "غير مقبولٍ أُدخل خطأً"),
              f"{int(r['admitted unacceptable'])}/{int((~ok).sum())}",
              delta=f"{100 * r['admitted unacceptable'] / max(int((~ok).sum()), 1):.0f}%",
              delta_color="inverse")
    m3.metric(tr("Acceptable observations", "المشاهدات المقبولة"),
              f"{int(ok.sum())}/{int(n)}")
    _table(_flat(r["table"]))
    if int(d) == 2:
        _ai_region_chart(X, ok, r)
    for n_ in r["note"]:
        st.info(n_)
    note = " ".join(r["note"])
    _insight(note)
    meth, refs = _methodology("constraints", module=aior,
                              excluded=int(r["excluded acceptable"]),
                              admitted=int(r["admitted unacceptable"]),
                              infeasible=int((~ok).sum()), points=int(n))
    _code(aior.code("constraints"), "or_ai_c_code")
    _exports({tr("learned region", "الحيّز المتعلَّم"): r["table"]}, "learned_constraints",
             "or_ai_c", meth, refs, note,
             tr("A feasible region inferred from data", "حيّزٌ مقبولٌ مُستنبطٌ من البيانات"))


def _ai_region_chart(X, ok, r):
    fig = go.Figure()
    fig.add_scatter(x=X[ok, 0], y=X[ok, 1], mode="markers",
                    marker=dict(size=7, color=PAL[0]), name=tr("acceptable", "مقبول"))
    fig.add_scatter(x=X[~ok, 0], y=X[~ok, 1], mode="markers",
                    marker=dict(size=7, color=PAL[3], symbol="x"),
                    name=tr("not acceptable", "غير مقبول"))
    lo, hi = np.asarray(r["lower"], float), np.asarray(r["upper"], float)
    fig.add_shape(type="rect", x0=lo[0], x1=hi[0], y0=lo[1], y1=hi[1],
                  line=dict(color="black", width=2, dash="dash"), fillcolor="rgba(0,0,0,0.04)")
    ch.style_academic(fig, tr("The learned box — the crosses inside it are what it gets wrong",
                              "الصندوق المتعلَّم — والعلامات داخله هي ما يُخطئ فيه"),
                      x_title="x₁", y_title="x₂", rtl=is_ar())
    _chart(fig, "or_ai_c_fig", "learned_region")
