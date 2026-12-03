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
from analytics import decision as dcn
from analytics import descriptive as ds
from analytics import inventory as ivy
from analytics import lp as lpm
from analytics import milp as mim
from analytics import network as nwk
from analytics import or_report as orr
from analytics import queueing as qng
from analytics import stoch_report as srp
from analytics import transport as trp
from analytics import ts_ui as tu
from analytics.doe_ui import _chart, _lang, _table, PAL
from core.memory import get_memory, has_data
from data import samples as smp
from core.utils import excel_download, guard, insight, is_ar, tr

_code = tu._code
tu._AR_COLS.update({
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
def _insight(text: str):
    insight(text)


def _methodology(kind, module=orr, **kw):
    meth, refs = module.methodology(kind, _lang(), **kw)
    with st.expander(tr("📝 Methodology paragraph & references", "📝 فقرة المنهجية والمراجع")):
        st.text_area("m", meth, height=230, key=f"or_meth_{kind}_{kw.get('tag','')}",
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
        "the risk-efficiency family.",
        "الأمثلية والجدولة: البرمجة الخطية بجداول السمبلكس مكتوبةً خطوةً خطوة، والمسألة الثنائية، وتحليل "
        "الحساسية الكامل؛ والبرمجة الصحيحة والمختلطة بالفرع والحد وشجرته، وقطوع جومري، والعائلات المعتادة "
        "(الحقيبة، والتكلفة الثابتة، وتغطية المجموعات، وتحديد المواقع)؛ والنقل بالركن الشمالي الغربي وأقل "
        "تكلفة وفوجل ثم MODI، مع الشحن العابر والطريقة المجرية للتخصيص؛ والشبكات — أقصر مسار، وأصغر شجرة "
        "ممتدة، وأقصى تدفق بأصغر قطع، والتدفق الأقل تكلفة؛ وإدارة المشروعات — المسار الحرج بكل الفوائض، "
        "وPERT باحتمال الإنجاز في الموعد، وضغط المشروع بالموازنة بين الوقت والتكلفة، وتسوية الموارد، "
        "ومحاكاة مونت كارلو للجدول؛ والمخزون — عائلة الكمية الاقتصادية، ونقاط إعادة الطلب بمخزون الأمان، "
        "وأنموذج بائع الصحف؛ وصفوف الانتظار — النماذج الماركوفية وM/G/1 واقتصاديات الطاقة، وكلها مفحوصة "
        "في مقابل محاكاة؛ وتحليل القرار — محكّات عدم التأكد، والقيمة المتوقعة والندم، وأشجار القرار، "
        "وقيمة المعلومات، والمنفعة، وعائلة كفاءة المخاطرة."))
    guided = st.radio(tr("Mode", "الوضع"), ["guided", "expert"], horizontal=True, key="or_mode",
                      format_func=lambda m: tr("🧭 Guided (explanations)", "🧭 موجَّه (مع الشرح)")
                      if m == "guided" else tr("🎛️ Expert (all options)", "🎛️ خبير (كل الخيارات)")) == "guided"
    pages = ["lp", "integer", "transport", "network", "project", "inventory", "queue", "decision"]
    labels = {"lp": tr("📐 Linear programming", "📐 البرمجة الخطية"),
              "integer": tr("🔢 Integer programming", "🔢 البرمجة الصحيحة"),
              "transport": tr("🚚 Transportation & assignment", "🚚 النقل والتخصيص"),
              "network": tr("🕸️ Networks", "🕸️ الشبكات"),
              "project": tr("📅 Project management", "📅 إدارة المشروعات"),
              "inventory": tr("📦 Inventory", "📦 المخزون"),
              "queue": tr("⏳ Queues", "⏳ صفوف الانتظار"),
              "decision": tr("🎲 Decision & risk", "🎲 القرار والمخاطرة")}
    page = st.radio(tr("Model", "الأنموذج"), pages, horizontal=True, key="or_page",
                    format_func=lambda p: labels[p], label_visibility="collapsed")
    with guard():
        {"lp": _lp_page, "integer": _int_page, "transport": _tr_page,
         "network": _nw_page, "project": _pj_page, "inventory": _inv_page,
         "queue": _q_page, "decision": _dec_page}[page](guided)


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
