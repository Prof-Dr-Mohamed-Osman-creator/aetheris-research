# ==========================================
# Aetheris Research - Data Basket (v2.4.1)
# ------------------------------------------
# Every dataset in Smart Memory, and everything done to it between fetching and estimating:
# library and preview, smart merge, append, reshape, filter / select, derived variables,
# refresh from the sources, and saving the whole basket to a project file.
# The logic lives in data/basket_ops.py (pure, tested); this file is the page.
# ==========================================

from __future__ import annotations

from datetime import date

import pandas as pd
import streamlit as st

from core.memory import (active_name, activate_dataset, all_entries, get_dataset, get_meta, get_source, list_datasets,
                         remove_dataset, rename_dataset, replace_all, set_memory)
from core.utils import csv_download, guard, tr
from data import basket_ops as B
from data.hub import replay


# ---------------------------------------------------------------------------------------------- helpers
def _derived_meta(*parents: str, step: str) -> dict:
    """Meta of a dataset made from others: citations and labels carry over (reports still cite the sources), the fetch
    specifications do not (a merged or transformed table cannot be refreshed by re-running its fetches)."""
    cites, labels, recipe = [], {}, []
    for p in parents:
        m = get_meta(p)
        cites += m.get("citations", [])
        labels.update(m.get("labels", {}))
        recipe += m.get("recipe", [])
    return {"citations": list(dict.fromkeys(cites)), "labels": labels, "derived_from": list(parents),
            "recipe": recipe + [step], "retrieved": date.today().isoformat()}


def _unique_name(base: str) -> str:
    names = set(list_datasets())
    if base not in names:
        return base
    i = 2
    while f"{base} ({i})" in names:
        i += 1
    return f"{base} ({i})"


def _save_result(df: pd.DataFrame, default: str, key: str, parents: list[str], step: str, source: str):
    """Show the result with a name box and a save button (as a new dataset, activated)."""
    st.dataframe(df.head(200), width="stretch", hide_index=True)
    st.caption(tr(f"{df.shape[0]:,} rows × {df.shape[1]} columns", f"{df.shape[0]:,} صف × {df.shape[1]} عمود"))
    c1, c2 = st.columns([3, 1])
    name = c1.text_input(tr("Save as", "احفظها باسم"), _unique_name(default), key=f"{key}_nm")
    c2.write("")
    if c2.button(tr("💾 Save to basket", "💾 احفظ في السلة"), type="primary", key=f"{key}_sv"):
        name = name.strip() or _unique_name(default)
        if name in list_datasets() and name not in parents:
            st.error(tr("A dataset with this name exists: choose another name.", "توجد مجموعة بيانات بهذا الاسم: اختر اسماً آخر."))
            return
        set_memory(df.reset_index(drop=True), source=source, name=name, meta=_derived_meta(*parents, step=step))
        st.session_state.pop(f"_{key}_res", None)
        st.success(tr(f"Saved as '{name}' and activated.", f"حُفظت باسم «{name}» وأصبحت البيانات النشطة."))
        st.rerun()


def _pick(label: str, key: str, default: str | None = None) -> str:
    names = list_datasets()
    d = default if default in names else (active_name() if active_name() in names else names[0])
    return st.selectbox(label, names, index=names.index(d), key=key)


# ---------------------------------------------------------------------------------------------- page
def render_basket():
    st.caption(tr("Everything you load — files, international data, demo data — lands here. Merge, reshape, compute new variables, "
                  "refresh from the sources and save the whole basket to a file you can load back later.",
                  "كل ما تحمّله — ملفاتك والبيانات الدولية والبيانات التجريبية — يصل إلى هنا. ادمج وأعد التشكيل واحسب متغيرات جديدة "
                  "وحدّث من المصادر واحفظ السلة كلها في ملف تعيد تحميله لاحقاً."))
    names = list_datasets()
    pages = {"lib": tr("📚 Library", "📚 المكتبة"), "merge": tr("🔗 Merge", "🔗 دمج"), "append": tr("➕ Append", "➕ إلحاق"),
             "reshape": tr("🔄 Reshape", "🔄 إعادة التشكيل"), "filter": tr("🧹 Filter & columns", "🧹 تصفية وأعمدة"),
             "derive": tr("🧮 New variables", "🧮 متغيرات جديدة"), "refresh": tr("♻️ Refresh", "♻️ تحديث"),
             "file": tr("💾 Save / load", "💾 حفظ وتحميل")}
    if not names:
        st.info(tr("Your basket is empty. Upload a file, fetch international data, or load a saved basket below.",
                   "السلة فارغة. ارفع ملفاً أو اجلب بيانات دولية، أو حمّل سلة محفوظة من الأسفل."))
        with guard():
            _file()
        return
    page = st.radio(tr("Basket tool", "أداة السلة"), list(pages), horizontal=True, key="bk_page", format_func=lambda k: pages[k],
                    label_visibility="collapsed")
    with guard():
        {"lib": _library, "merge": _merge, "append": _append, "reshape": _reshape, "filter": _filter, "derive": _derive,
         "refresh": _refresh, "file": _file}[page]()


# ---------------------------------------------------------------------------------------------- library
def _library():
    names = list_datasets()
    rows = []
    for n in names:
        df, m = get_dataset(n), get_meta(n)
        rows.append({tr("Name", "الاسم"): n, tr("Rows", "الصفوف"): df.shape[0], tr("Columns", "الأعمدة"): df.shape[1],
                     tr("Origin", "الأصل"): get_source(n), tr("Sources cited", "المصادر الموثّقة"): len(m.get("citations", [])) or "",
                     tr("Refreshable", "قابلة للتحديث"): "♻️" if replay.replayable(m) and not m.get("derived_from") else "",
                     tr("Active", "نشطة"): "✅" if n == active_name() else ""})
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    pick = _pick(tr("Dataset", "مجموعة البيانات"), "bk_lib_pick")
    c1, c2, c3 = st.columns(3)
    if c1.button(tr("✔ Make active", "✔ اجعلها النشطة"), key="bk_act_btn", disabled=pick == active_name()):
        activate_dataset(pick)
        st.rerun()
    if c2.button(tr("⧉ Duplicate", "⧉ نسخة"), key="bk_dup_btn"):
        e = all_entries()[pick]
        set_memory(e["df"].copy(), source=e["source"], name=_unique_name(f"{pick} copy"), meta=dict(e.get("meta") or {}))
        st.rerun()
    if c3.button(tr("🗑 Remove", "🗑 حذف"), key="bk_drop_btn"):
        remove_dataset(pick)
        st.rerun()
    c1, c2 = st.columns([3, 1])
    new = c1.text_input(tr("Rename to", "إعادة التسمية إلى"), pick, key=f"bk_ren_{pick}")
    c2.write("")
    if c2.button(tr("✎ Rename", "✎ تسمية"), key="bk_ren_btn", disabled=new.strip() in ("", pick)):
        if rename_dataset(pick, new):
            st.rerun()
        st.error(tr("That name is already used.", "هذا الاسم مستخدم."))

    df, m = get_dataset(pick), get_meta(pick)
    with st.expander(tr("👁 Preview", "👁 معاينة"), expanded=True):
        st.dataframe(df.head(100), width="stretch", hide_index=True)
    with st.expander(tr("🧾 Columns: type, missing values, range", "🧾 الأعمدة: النوع والقيم المفقودة والمدى"), expanded=False):
        st.dataframe(B.profile(df), width="stretch", hide_index=True)
        k = B.detect_keys(df)
        st.caption(tr(f"Detected keys — country: {k['country'] or 'none'} · time: {k['time'] or 'none'}",
                      f"المفاتيح المكتشفة — الدولة: {k['country'] or 'لا يوجد'} · الزمن: {k['time'] or 'لا يوجد'}"))
    if m.get("citations") or m.get("labels") or m.get("recipe"):
        with st.expander(tr("📖 Sources, variables and steps", "📖 المصادر والمتغيرات والخطوات"), expanded=False):
            for c in m.get("citations", []):
                st.markdown(f"- {c}")
            if m.get("labels"):
                st.dataframe(pd.DataFrame({"variable": list(m["labels"]), "description": list(m["labels"].values())}), width="stretch",
                             hide_index=True)
            if m.get("recipe"):
                st.markdown("**" + tr("Steps that produced this dataset", "الخطوات التي أنتجت هذه البيانات") + "**")
                for i, s in enumerate(m["recipe"], 1):
                    st.markdown(f"{i}. {s}")
    csv_download(df, f"{pick}.csv", key="bk_lib_csv")


# ---------------------------------------------------------------------------------------------- merge
def _report(rep: dict):
    c = st.columns(4)
    c[0].metric(tr("Rows out", "الصفوف الناتجة"), f"{rep['rows_out']:,}")
    c[1].metric(tr("Matched", "متطابقة"), f"{rep['matched']:,}")
    c[2].metric(tr("Left only", "في الأساسية فقط"), f"{rep['left_only']:,}")
    c[3].metric(tr("Right only", "في المضافة فقط"), f"{rep['right_only']:,}")
    if rep.get("many_to_many"):
        st.error(tr("Both tables repeat some keys, so rows were multiplied (many-to-many). Check the keys — usually a missing time "
                    "or a product column.", "المفاتيح تتكرر في الجدولين، فتضاعفت الصفوف (متعدد إلى متعدد). راجع المفاتيح — غالباً ينقص "
                    "عمود الزمن أو المنتج."))
    elif rep.get("dup_right"):
        st.warning(tr(f"{rep['dup_right']} keys repeat in the right table: each matching left row was repeated.",
                      f"{rep['dup_right']} مفتاحاً يتكرر في الجدول المضاف: فتكرر كل صف مطابق في الأساسية."))
    if rep["keys_left_only"] or rep["keys_right_only"]:
        with st.expander(tr("Keys without a match", "مفاتيح بلا مطابقة"), expanded=rep["matched"] == 0):
            a, b = st.columns(2)
            a.markdown("**" + tr("Only in the left table", "في الأساسية فقط") + "**")
            a.write([" · ".join(k) for k in rep["keys_left_only"]] or "—")
            b.markdown("**" + tr("Only in the right table", "في المضافة فقط") + "**")
            b.write([" · ".join(k) for k in rep["keys_right_only"]] or "—")
            st.caption(tr("Country names are matched to ISO3 codes in English and Arabic; regions and aggregates (e.g. 'World') stay as "
                          "written. Rename what remains in 'Filter & columns' or in your file.",
                          "تُطابَق أسماء الدول برموز ISO3 بالعربية والإنجليزية، وتبقى الأقاليم والمجاميع (مثل World) كما كُتبت. "
                          "عدّل ما تبقى من «تصفية وأعمدة» أو في ملفك."))


_HOW = {"left": ("Keep all rows of the first dataset", "الاحتفاظ بكل صفوف الأولى"), "inner": ("Only rows found in all", "الصفوف الموجودة في الكل فقط"),
        "outer": ("All rows from every dataset", "كل الصفوف من كل المجموعات")}
_FREQ = {"A": ("Year", "السنة"), "Q": ("Quarter", "الربع"), "M": ("Month", "الشهر")}


def _merge():
    names = list_datasets()
    if len(names) < 2:
        st.info(tr("Add a second dataset to merge.", "أضف مجموعة بيانات ثانية للدمج."))
        return
    mode = st.radio(tr("Method", "الطريقة"), ["smart", "manual"], horizontal=True, key="bk_mg_mode",
                    format_func=lambda m: tr("Smart: by country and time (recommended)", "ذكي: حسب الدولة والزمن (موصى به)") if m == "smart"
                    else tr("Manual: choose the key columns", "يدوي: اختر أعمدة الربط"))
    if mode == "smart":
        sel = st.multiselect(tr("Datasets, in order (the first is the base)", "المجموعات بالترتيب (الأولى هي الأساس)"), names,
                             default=[active_name()] + [n for n in names if n != active_name()][:1], key="bk_mg_sel")
        for n in sel:
            k = B.detect_keys(get_dataset(n))
            st.caption(f"• {n} — " + tr(f"country: {k['country'] or '—'} · time: {k['time'] or '—'}",
                                        f"الدولة: {k['country'] or '—'} · الزمن: {k['time'] or '—'}"))
        c1, c2 = st.columns(2)
        how = c1.selectbox(tr("Rows to keep", "الصفوف المحتفظ بها"), list(_HOW), key="bk_mg_how", format_func=lambda h: tr(*_HOW[h]))
        freq = c2.selectbox(tr("Time is matched by", "يُطابَق الزمن على مستوى"), list(_FREQ), key="bk_mg_fq", format_func=lambda f: tr(*_FREQ[f]))
        if st.button(tr("🔗 Merge", "🔗 دمج"), type="primary", key="bk_mg_go", disabled=len(sel) < 2):
            try:
                out, reps = B.merge_many([get_dataset(n) for n in sel], how=how, freq=freq)
                st.session_state["_bk_mg_res"] = (out, reps, sel)
            except ValueError as e:
                st.error(str(e))
        res = st.session_state.get("_bk_mg_res")
        if res and all(n in names for n in res[2]):
            out, reps, sel = res
            for n, r in zip(sel[1:], reps):
                st.markdown(f"**{sel[0]} ⟵ {n}**")
                _report(r)
            _save_result(out, " + ".join(sel)[:80], "bk_mg", sel, step=f"Merged {', '.join(sel)} by country/time ({how}, {freq})",
                         source="merge")
        return

    c1, c2 = st.columns(2)
    left_name = c1.selectbox(tr("Left (main) dataset", "المجموعة الأساسية (اليسار)"), names, key="bk_left")
    right_name = c2.selectbox(tr("Right dataset", "المجموعة المضافة (اليمين)"), [n for n in names if n != left_name], key="bk_right")
    left, right = get_dataset(left_name), get_dataset(right_name)
    common = [c for c in left.columns if c in right.columns]
    c1, c2 = st.columns(2)
    lk = c1.multiselect(tr("Key columns (left)", "أعمدة الربط (اليسار)"), list(left.columns), default=common[:2], key="bk_lk")
    rk = c2.multiselect(tr("Key columns (right, same order)", "أعمدة الربط (اليمين، بنفس الترتيب)"), list(right.columns), default=common[:2], key="bk_rk")
    how = st.radio(tr("Join type", "نوع الدمج"), list(_HOW), horizontal=True, key="bk_how", format_func=lambda h: tr(*_HOW[h]))
    if st.button(tr("🔗 Merge", "🔗 دمج"), type="primary", key="bk_merge", disabled=not lk or len(lk) != len(rk)):
        try:
            st.session_state["_bk_mm_res"] = (*B.merge_report(left, right, lk, rk, how), [left_name, right_name])
        except Exception as e:  # noqa: BLE001 - show any pandas error to the user
            st.error(tr(f"Merge failed: {e}", f"فشل الدمج: {e}"))
    res = st.session_state.get("_bk_mm_res")
    if res and all(n in names for n in res[2]):
        out, rep, pair = res
        _report(rep)
        _save_result(out, f"{pair[0]} + {pair[1]}", "bk_mm", pair, step=f"Merged {pair[0]} with {pair[1]} on {lk} = {rk} ({how})",
                     source="merge")


# ---------------------------------------------------------------------------------------------- append
def _append():
    names = list_datasets()
    sel = st.multiselect(tr("Datasets to stack (rows of one under the other)", "المجموعات المراد تكديسها (صفوف واحدة تحت الأخرى)"), names,
                         default=names[:2], key="bk_ap_sel")
    if len(sel) >= 2:
        cols = [set(get_dataset(n).columns) for n in sel]
        shared, every = set.intersection(*cols), set.union(*cols)
        st.caption(tr(f"{len(shared)} columns in all of them; {len(every) - len(shared)} only in some (left empty where absent).",
                      f"{len(shared)} عموداً مشتركاً في الكل، و{len(every) - len(shared)} في بعضها فقط (تبقى فارغة حيث لا توجد)."))
    tag = st.checkbox(tr("Add a column naming the origin of each row", "أضف عموداً يذكر مصدر كل صف"), True, key="bk_ap_tag")
    if st.button(tr("➕ Append", "➕ إلحاق"), type="primary", key="bk_ap_go", disabled=len(sel) < 2):
        st.session_state["_bk_ap_res"] = (B.append({n: get_dataset(n) for n in sel}, "dataset" if tag else None), sel)
    res = st.session_state.get("_bk_ap_res")
    if res and all(n in names for n in res[1]):
        _save_result(res[0], " ⊕ ".join(res[1])[:80], "bk_ap", res[1], step=f"Appended {', '.join(res[1])}", source="append")


# ---------------------------------------------------------------------------------------------- reshape
def _reshape():
    src = _pick(tr("Dataset", "مجموعة البيانات"), "bk_rs_src")
    df = get_dataset(src)
    k = B.detect_keys(df)
    mode = st.radio(tr("Direction", "الاتجاه"), ["long", "wide"], horizontal=True, key="bk_rs_mode",
                    format_func=lambda m: tr("Wide → long (variables become rows)", "عريض ← طويل (المتغيرات تصبح صفوفاً)") if m == "long"
                    else tr("Long → wide (a column's values become columns)", "طويل ← عريض (قيم عمود تصبح أعمدة)"))
    cols = list(df.columns)
    if mode == "long":
        ids = st.multiselect(tr("Identifier columns (kept)", "أعمدة التعريف (تبقى كما هي)"), cols,
                             default=[c for c in (k["country"], "country_name", k["time"]) if c in cols], key="bk_rs_ids")
        vals = st.multiselect(tr("Columns to turn into rows (empty = all others)", "الأعمدة التي تتحول إلى صفوف (فارغ = كل الباقي)"),
                              [c for c in cols if c not in ids], key="bk_rs_vals")
        c1, c2 = st.columns(2)
        vn = c1.text_input(tr("Name of the variable column", "اسم عمود المتغير"), "variable", key="bk_rs_vn")
        valn = c2.text_input(tr("Name of the value column", "اسم عمود القيمة"), "value", key="bk_rs_valn")
        if st.button(tr("🔄 Reshape", "🔄 أعد التشكيل"), type="primary", key="bk_rs_go", disabled=not ids):
            st.session_state["_bk_rs_res"] = (B.to_long(df, ids, vals or None, vn, valn), src)
    else:
        idx = st.multiselect(tr("Row identifiers", "معرّفات الصفوف"), cols, default=[c for c in (k["country"], k["time"]) if c in cols], key="bk_rs_idx")
        rest = [c for c in cols if c not in idx]
        c1, c2, c3 = st.columns(3)
        colc = c1.selectbox(tr("Column whose values become columns", "العمود الذي تصبح قيمه أعمدة"), rest, key="bk_rs_col")
        valc = c2.selectbox(tr("Values", "القيم"), [c for c in rest if c != colc], key="bk_rs_val")
        agg = c3.selectbox(tr("If a cell repeats", "إذا تكررت الخلية"), ["first", "mean", "sum", "last"], key="bk_rs_agg")
        if st.button(tr("🔄 Reshape", "🔄 أعد التشكيل"), type="primary", key="bk_rs_go2", disabled=not idx or not valc):
            st.session_state["_bk_rs_res"] = (B.to_wide(df, idx, colc, valc, agg), src)
    res = st.session_state.get("_bk_rs_res")
    if res and res[1] in list_datasets():
        _save_result(res[0], f"{res[1]} ({mode})", "bk_rs", [res[1]], step=f"Reshaped {res[1]} to {mode} layout", source="reshape")


# ---------------------------------------------------------------------------------------------- filter & columns
_OPS = ["==", "!=", ">", ">=", "<", "<=", "between", "in", "not in", "contains", "is missing", "not missing"]


def _filter():
    src = _pick(tr("Dataset", "مجموعة البيانات"), "bk_fl_src")
    df = get_dataset(src)
    st.markdown("**" + tr("1. Keep rows", "١. الصفوف المحتفظ بها") + "**")
    n = st.number_input(tr("Conditions (all must hold)", "عدد الشروط (يجب تحققها كلها)"), 0, 5, 0, key="bk_fl_n")
    conds = []
    for i in range(int(n)):
        c1, c2, c3 = st.columns([2, 1.3, 2.5])
        col = c1.selectbox(tr("Column", "العمود"), list(df.columns), key=f"bk_fl_c{i}")
        op = c2.selectbox(tr("Condition", "الشرط"), _OPS, key=f"bk_fl_o{i}")
        s = df[col]
        val = None
        if op in ("in", "not in"):
            val = c3.multiselect(tr("Values", "القيم"), sorted(s.dropna().astype(str).unique())[:2000], key=f"bk_fl_v{i}")
        elif op == "between":
            num = pd.to_numeric(s, errors="coerce")
            lo, hi = (float(num.min()), float(num.max())) if num.notna().any() else (0.0, 1.0)
            a, b = c3.columns(2)
            val = (a.number_input(tr("from", "من"), value=lo, key=f"bk_fl_a{i}"), b.number_input(tr("to", "إلى"), value=hi, key=f"bk_fl_b{i}"))
        elif op not in ("is missing", "not missing"):
            val = c3.text_input(tr("Value", "القيمة"), key=f"bk_fl_v{i}")
        conds.append((col, op, val))
    st.markdown("**" + tr("2. Keep and rename columns", "٢. الأعمدة المحتفظ بها وأسماؤها") + "**")
    keep = st.multiselect(tr("Columns", "الأعمدة"), list(df.columns), default=list(df.columns), key="bk_fl_keep")
    ren = st.data_editor(pd.DataFrame({"column": keep, "new name": keep}), hide_index=True, disabled=["column"], key=f"bk_fl_ren_{src}",
                         width="stretch")
    if st.button(tr("🧹 Apply", "🧹 طبّق"), type="primary", key="bk_fl_go", disabled=not keep):
        try:
            out = df
            for col, op, val in conds:
                out = B.filter_rows(out, col, op, val)
            mapping = {r["column"]: r["new name"] for _, r in ren.iterrows() if r["new name"] and r["new name"] != r["column"]}
            out = B.select_rename(out, keep, mapping)
            desc = "; ".join(f"{c} {o} {v if v is not None else ''}".strip() for c, o, v in conds) or "all rows"
            st.session_state["_bk_fl_res"] = (out, src, f"Filtered {src} ({desc}); kept {len(keep)} columns")
        except (ValueError, TypeError) as e:
            st.error(str(e))
    res = st.session_state.get("_bk_fl_res")
    if res and res[1] in list_datasets():
        st.caption(tr(f"{len(df):,} → {len(res[0]):,} rows", f"{len(df):,} ← {len(res[0]):,} صف"))
        _save_result(res[0], f"{res[1]} (filtered)", "bk_fl", [res[1]], step=res[2], source="filter")


# ---------------------------------------------------------------------------------------------- derived variables
def _derive():
    src = _pick(tr("Dataset", "مجموعة البيانات"), "bk_dv_src")
    df = get_dataset(src)
    k = B.detect_keys(df)
    nums = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c not in (k["time"],)]
    if not nums:
        st.info(tr("This dataset has no numeric columns.", "لا توجد أعمدة رقمية في هذه البيانات."))
        return
    c1, c2 = st.columns(2)
    op = c1.selectbox(tr("Operation", "العملية"), list(B.DERIVE), key="bk_dv_op", format_func=lambda o: tr(*B.DERIVE[o]))
    cols = c2.multiselect(tr("Variables", "المتغيرات"), nums, default=nums[:1], key="bk_dv_cols")
    timed = op in ("diff", "growth", "dlog", "lag", "lead", "index")
    unit = time = other = base = None
    kk, scale = 1, 1.0
    if timed or op == "zscore":
        c1, c2 = st.columns(2)
        allc = [None] + list(df.columns)
        unit = c1.selectbox(tr("Panel unit (computed within each)", "وحدة البانل (يُحسب داخل كل وحدة)"), allc,
                            index=allc.index(k["country"]) if k["country"] in allc else 0, key="bk_dv_unit",
                            format_func=lambda c: tr("none (one series)", "لا يوجد (سلسلة واحدة)") if c is None else str(c))
        if timed:
            tcols = list(df.columns)
            time = c2.selectbox(tr("Time column", "عمود الزمن"), tcols, index=tcols.index(k["time"]) if k["time"] in tcols else 0, key="bk_dv_time")
    if op in ("diff", "growth", "dlog", "lag", "lead"):
        kk = st.number_input(tr("Periods (k)", "عدد الفترات (k)"), 1, 24, 1, key="bk_dv_k")
    if op == "index":
        base = st.selectbox(tr("Base period", "فترة الأساس"), sorted(df[time].dropna().astype(str).unique()), key="bk_dv_base")
    if op == "ratio":
        c1, c2 = st.columns(2)
        other = c1.selectbox(tr("Divide by", "القسمة على"), [c for c in nums if c not in cols] or nums, key="bk_dv_other")
        scale = c2.number_input(tr("Multiply by (e.g. 100 for %, 1000 for per thousand)", "اضرب في (مثلاً 100 للنسبة المئوية، 1000 للألف)"),
                                value=1.0, key="bk_dv_scale")
    if st.button(tr("🧮 Add the variables", "🧮 أضف المتغيرات"), type="primary", key="bk_dv_go", disabled=not cols):
        try:
            out = df
            made = []
            for c in cols:
                out = B.derive(out, op, c, unit=unit, time=time, other=other, k=int(kk), base=base, scale=scale)
                made.append(out.columns[-1])
            st.session_state["_bk_dv_res"] = (out, src, f"Added {', '.join(made)} to {src}")
        except ValueError as e:
            st.error(str(e))
    res = st.session_state.get("_bk_dv_res")
    if res and res[1] in list_datasets():
        st.caption(tr("New columns are at the right end of the table. A growth rate needs consecutive periods: gaps give empty cells.",
                      "الأعمدة الجديدة في آخر الجدول. معدل النمو يحتاج فترات متتالية، والفجوات تعطي خلايا فارغة."))
        _save_result(res[0], res[1], "bk_dv", [res[1]], step=res[2], source=get_source(res[1]) or "derived")


# ---------------------------------------------------------------------------------------------- refresh
def _refresh():
    names = [n for n in list_datasets() if replay.replayable(get_meta(n)) and not get_meta(n).get("derived_from")]
    if not names:
        st.info(tr("Datasets fetched from the international sources (in this version or later) can be refreshed here. Files you "
                   "uploaded, and merged or transformed tables, are refreshed by refreshing their parts and repeating the step.",
                   "البيانات المجلوبة من المصادر الدولية (في هذا الإصدار وما بعده) تُحدَّث من هنا. أما الملفات المرفوعة والجداول "
                   "المدموجة أو المعدّلة فتُحدَّث بتحديث أجزائها ثم إعادة الخطوة."))
        return
    pick = st.selectbox(tr("Dataset", "مجموعة البيانات"), names, key="bk_rf_pick")
    m = get_meta(pick)
    st.caption(tr(f"Last retrieved: {m.get('retrieved', '—')} · {len(m['fetches'])} source request(s)",
                  f"آخر جلب: {m.get('retrieved', '—')} · {len(m['fetches'])} طلب من المصادر"))
    extend = st.checkbox(tr("Extend to the latest available period", "مدّ الفترة إلى آخر فترة متاحة"), True, key="bk_rf_ext")
    if st.button(tr("♻️ Refresh from the sources", "♻️ حدّث من المصادر"), type="primary", key="bk_rf_go"):
        from data.hub_ui import _replay_runner
        old = get_dataset(pick)
        try:
            with st.spinner(tr("Fetching…", "جارٍ الجلب…")):
                new, recs = replay.rebuild(m, extend=extend, runner=_replay_runner)
        except Exception as e:  # noqa: BLE001
            st.error(tr(f"The source returned an error: {e}", f"أعاد المصدر خطأً: {e}"))
            return
        meta = {**m, "fetches": recs, "citations": [r["citation"] for r in recs if r], "retrieved": date.today().isoformat()}
        set_memory(new, source=get_source(pick), name=pick, meta=meta)
        st.success(tr(f"Refreshed: {len(old):,} → {len(new):,} rows.", f"تم التحديث: {len(old):,} ← {len(new):,} صف."))


# ---------------------------------------------------------------------------------------------- save / load
def _file():
    names = list_datasets()
    if names:
        st.markdown("**" + tr("Save the basket", "حفظ السلة") + "**")
        st.caption(tr("The platform does not keep your data after you close the page. Save the basket to a file — data, sources, variable "
                      "labels and refresh settings — and load it here next time.",
                      "المنصة لا تحتفظ ببياناتك بعد إغلاق الصفحة. احفظ السلة في ملف — البيانات والمصادر وأوصاف المتغيرات وإعدادات التحديث — "
                      "وحمّله هنا في المرة القادمة."))
        sel = st.multiselect(tr("Datasets", "المجموعات"), names, default=names, key="bk_sv_sel")
        if sel:
            entries = {n: all_entries()[n] for n in sel}
            c1, c2 = st.columns(2)
            c1.download_button(tr("💾 Save basket (.zip)", "💾 احفظ السلة (.zip)"), B.save_project(entries, active_name()),
                               file_name=f"aetheris-basket-{date.today().isoformat()}.zip", mime="application/zip", key="bk_sv_zip")
            c2.download_button(tr("📗 All datasets in one Excel file", "📗 كل المجموعات في ملف Excel واحد"), B.basket_workbook(entries),
                               file_name=f"aetheris-basket-{date.today().isoformat()}.xlsx",
                               mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key="bk_sv_xl")
        st.markdown("---")
    st.markdown("**" + tr("Load a saved basket", "تحميل سلة محفوظة") + "**")
    up = st.file_uploader(tr("Basket file (.zip saved from this page)", "ملف السلة (.zip المحفوظ من هذه الصفحة)"), type=["zip"], key="bk_ld_file")
    if up is None:
        return
    try:
        loaded, active, man = B.load_project(up.getvalue())
    except ValueError as e:
        st.error(str(e))
        return
    st.caption(tr(f"{len(loaded)} datasets saved on {man.get('saved', '—')}.", f"{len(loaded)} مجموعة محفوظة بتاريخ {man.get('saved', '—')}."))
    mode = st.radio(tr("How", "الطريقة"), ["add", "replace"], horizontal=True, key="bk_ld_mode",
                    format_func=lambda m: tr("Add to the current basket", "أضفها إلى السلة الحالية") if m == "add"
                    else tr("Replace the current basket", "استبدل السلة الحالية"))
    if st.button(tr("📂 Load", "📂 حمّل"), type="primary", key="bk_ld_go"):
        if mode == "replace":
            replace_all(loaded, active)
        else:
            for n, e in loaded.items():
                set_memory(e["df"], source=e["source"], name=_unique_name(n), meta=e["meta"])
        st.success(tr("Basket loaded.", "تم تحميل السلة."))
        st.rerun()
