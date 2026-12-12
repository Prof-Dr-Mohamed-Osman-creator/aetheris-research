# ==========================================
# Aetheris Research - Data Basket (v2.4.1)
# ------------------------------------------
# Every dataset in Smart Memory, and everything done to it between fetching and estimating:
# library and preview, import of official tables as published (v2.4.2), smart merge, append, reshape, filter / select, derived variables,
# refresh from the sources, and saving the whole basket to a project file.
# The logic lives in data/basket_ops.py (pure, tested); this file is the page.
# ==========================================

from __future__ import annotations

from datetime import date

import pandas as pd
import streamlit as st

from core.memory import (active_name, activate_dataset, all_entries, get_dataset, get_meta, get_source, list_datasets,
                         remove_dataset, rename_dataset, replace_all, set_memory)
from core.utils import csv_download, guard, is_ar, tr
from data import basket_ops as B
from data import bulletins as BL
from data import importer as I
from data.hub import countries as C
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
    pages = {"lib": tr("📚 Library", "📚 المكتبة"), "import": tr("📥 Import an official table", "📥 استيراد جدول رسمي"),
             "bulletins": tr("📰 Extract from bulletins", "📰 استخراج من النشرات"), "merge": tr("🔗 Merge", "🔗 دمج"), "append": tr("➕ Append", "➕ إلحاق"),
             "reshape": tr("🔄 Reshape", "🔄 إعادة التشكيل"), "filter": tr("🧹 Filter & columns", "🧹 تصفية وأعمدة"),
             "derive": tr("🧮 New variables", "🧮 متغيرات جديدة"), "refresh": tr("♻️ Refresh", "♻️ تحديث"),
             "file": tr("💾 Save / load", "💾 حفظ وتحميل")}
    if not names:
        st.info(tr("Your basket is empty. Upload a file, fetch international data, or load a saved basket below.",
                   "السلة فارغة. ارفع ملفاً أو اجلب بيانات دولية، أو حمّل سلة محفوظة من الأسفل."))
        with guard():
            tool = st.radio(tr("Start from", "ابدأ من"), ["import", "bulletins"], horizontal=True, key="bk_empty_tool",
                            format_func=lambda k: pages[k])
            (_import if tool == "import" else _bulletins)()
            st.markdown("---")
            _file()
        return
    page = st.radio(tr("Basket tool", "أداة السلة"), list(pages), horizontal=True, key="bk_page", format_func=lambda k: pages[k],
                    label_visibility="collapsed")
    with guard():
        {"lib": _library, "import": _import, "bulletins": _bulletins, "merge": _merge, "append": _append, "reshape": _reshape, "filter": _filter, "derive": _derive,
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


# ---------------------------------------------------------------------------------------------- import an official table
@st.cache_data(show_spinner=False, max_entries=4)
def _read_tables(raw: bytes, name: str) -> dict:
    return I.read_tables(raw, name)


_LAYOUT = {"wide": ("Periods across the columns", "الفترات في الأعمدة"), "long": ("Periods in a column", "الفترات في عمود"),
           "long (countries across)": ("Periods in the rows, countries across the columns", "الفترات في الصفوف والدول في الأعمدة")}
_ROLE = {"country": ("Country", "الدولة"), "region": ("Governorate / region", "المحافظة / الإقليم"), "indicator": ("Indicator", "المؤشر"),
         "unit": ("Unit", "الوحدة"), "ignore": ("Ignore", "تجاهل")}


def _import():
    st.caption(tr("For tables with no API: national statistics offices, ministries, central banks and international reports. Upload the "
                  "file exactly as published (Excel or CSV, Arabic or English). The page finds the title, the unit, the header rows, the "
                  "years (fiscal years and quarters too), the country or governorate column and the end of the table, and turns it into "
                  "a panel you can merge with the international data.",
                  "للجداول التي لا واجهة برمجية لها: مكاتب الإحصاء الوطنية والوزارات والبنوك المركزية والتقارير الدولية. ارفع الملف كما نُشر "
                  "تماماً (Excel أو CSV، بالعربية أو الإنجليزية). تتعرف الصفحة على العنوان والوحدة وصفوف العناوين والسنوات (والسنوات المالية "
                  "والأرباع) وعمود الدولة أو المحافظة ونهاية الجدول، وتحوّله إلى بانل يمكن دمجه مع البيانات الدولية."))
    up = st.file_uploader(tr("Official table (.xlsx, .xls, .csv, .pdf)", "الجدول الرسمي (.xlsx أو .xls أو .csv أو .pdf)"),
                          type=["xlsx", "xls", "xlsm", "csv", "tsv", "txt", "pdf"], key="bk_im_file")
    if up is not None:
        st.session_state["_bk_im_src"] = (up.name, up.getvalue())
    src = st.session_state.get("_bk_im_src")
    if not src:
        st.caption(tr("PDF: each table of the PDF is offered as a sheet. A scanned PDF (a picture of the page) has no text and cannot be read; "
                      "to pull chosen indicators out of several bulletins at once, use «📰 Extract from bulletins».",
                      "PDF: كل جدول في الملف يظهر كورقة مستقلة. أما ملف PDF الممسوح ضوئياً (صورة للصفحة) فلا نص فيه ولا يمكن قراءته، "
                      "ولاستخراج مؤشرات محددة من عدة نشرات معاً استخدم «📰 استخراج من النشرات»."))
        return
    fname, raw_bytes = src
    try:
        sheets = _read_tables(raw_bytes, fname)
    except ValueError as e:
        st.error(str(e))
        return
    names = list(sheets)
    sheet = st.selectbox(tr("Table" if fname.lower().endswith(".pdf") else "Sheet", "الجدول" if fname.lower().endswith(".pdf") else "الورقة"), names, key="bk_im_sheet") if len(names) > 1 else names[0]
    raw = sheets[sheet]
    sk = f"bk_im_{names.index(sheet)}"
    auto = I.analyse(raw)
    with st.expander(tr("The sheet as published", "الورقة كما نُشرت"), expanded=False):
        view = raw.head(40).map(I.clean_text)
        view.index = range(1, len(view) + 1)
        st.dataframe(view, width="stretch")
    c1, c2, c3 = st.columns(3)
    hr = int(c1.number_input(tr("Header row", "صف العناوين"), 1, len(raw), auto["header_row"] + 1, key=f"{sk}_hr"))
    hn = int(c2.selectbox(tr("Header rows", "عدد صفوف العناوين"), [0, 1, 2], index=auto["header_rows"], key=f"{sk}_hn"))
    end = int(c3.number_input(tr("Last data row", "آخر صف بيانات"), 1, len(raw), max(1, auto["data_end"]), key=f"{sk}_end"))
    plan = dict(auto, header_row=hr - 1, header_rows=hn, data_end=max(end, hr + hn))
    plan = I.relayout(raw, plan)
    fy = I.has_fiscal(raw, plan)
    if fy:
        plan["fiscal"] = st.radio(tr("A fiscal year such as 2019/2020 is the year", "السنة المالية مثل 2019/2020 تُحسب سنة"), ["end", "start"],
                                  horizontal=True, key=f"{sk}_fy", format_func=lambda f: tr("it ends (2020)", "انتهائها (2020)") if f == "end"
                                  else tr("it starts (2019)", "بدايتها (2019)"))
    st.caption(tr("Layout found: ", "الشكل المكتشف: ") + tr(*_LAYOUT[plan["layout"] + (" (countries across)" if plan["countries_across"] else "")]))
    if plan["roles"]:
        rc = st.columns(min(4, len(plan["roles"])))
        for n, (i, role) in enumerate(plan["roles"].items()):
            plan["roles"][i] = rc[n % len(rc)].selectbox(tr(f"Column «{plan['columns'][i]}» is", f"العمود «{plan['columns'][i]}» هو"), list(_ROLE),
                                                         index=list(_ROLE).index(role), key=f"{sk}_role_{i}", format_func=lambda r: tr(*_ROLE[r]))
    has_country = "country" in plan["roles"].values() or plan["countries_across"]
    c1, c2 = st.columns(2)
    country = None
    if not has_country:
        opts = {"": tr("— not set —", "— غير محددة —"), **C.options("ar" if is_ar() else "en")}
        country = c1.selectbox(tr("Country of this table", "دولة هذا الجدول"), list(opts), key=f"{sk}_ctry", format_func=lambda c: opts[c]) or None
    title0 = next((n for n in map(I.title_name, plan["title"]) if n), "")
    indicator = c2.text_input(tr("Variable name (when the table has no indicator column)", "اسم المتغير (إن لم يكن في الجدول عمود للمؤشرات)"),
                              title0, key=f"{sk}_ind") if "indicator" not in plan["roles"].values() else None
    unit = st.text_input(tr("Unit (values are kept as published)", "الوحدة (تبقى القيم كما نُشرت)"), plan["unit"], key=f"{sk}_unit")
    try:
        long, rep = I.build(raw, plan, country=country, indicator=indicator or None, unit=unit)
    except ValueError as e:
        st.error(str(e))
        return
    m = st.columns(4)
    m[0].metric(tr("Observations", "المشاهدات"), f"{rep['observations']:,}")
    m[1].metric(tr("Indicators", "المؤشرات"), rep["indicators"])
    m[2].metric(tr("Units (country / region)", "الوحدات (دولة / إقليم)"), rep["units"])
    m[3].metric(tr("Periods", "الفترات"), rep["periods"])
    if not has_country and not country:
        st.warning(tr("Choose the country of this table so it can be merged with international data.",
                      "اختر دولة هذا الجدول حتى يمكن دمجه مع البيانات الدولية."))
    if rep["unmatched_countries"]:
        st.info(tr("Kept as written (not a country, e.g. a region, total or aggregate): ", "بقيت كما كُتبت (ليست دولاً، مثل إقليم أو إجمالي أو مجموع): ")
                + "، ".join(rep["unmatched_countries"][:15]))
    if rep["text_cells_n"]:
        st.warning(tr(f"{rep['text_cells_n']} cells under the periods are not numbers and were left out: ",
                      f"{rep['text_cells_n']} خلية تحت الفترات ليست أرقاماً وتُركت: ") + "، ".join(rep["text_cells"][:8]))
    if rep["provisional"]:
        st.caption(tr(f"{rep['provisional']} values are marked provisional or estimated in the table (column 'provisional' in the long layout).",
                      f"{rep['provisional']} قيمة معلّمة في الجدول بأنها أولية أو تقديرية (عمود provisional في الشكل الطويل)."))
    if rep["duplicates"]:
        st.warning(tr(f"{rep['duplicates']} values repeat the same unit, indicator and period: check the roles of the label columns.",
                      f"{rep['duplicates']} قيمة تكرر الوحدة والمؤشر والفترة نفسها: راجع أدوار أعمدة التسميات."))
    layout = st.radio(tr("Layout", "الشكل"), ["panel", "long"], horizontal=True, key=f"{sk}_lay",
                      format_func=lambda x: tr("Panel (one column per indicator)", "بانل (عمود لكل مؤشر)") if x == "panel"
                      else tr("Long (one row per value)", "طويل (صف لكل قيمة)"))
    wide, labels = I.panel(long)
    out = wide if layout == "panel" else long.drop(columns=["date"]) if set(long["freq"]) <= {"A", "FY"} else long
    st.dataframe(out.head(200), width="stretch", hide_index=True)
    with st.expander(tr("📖 Source of the table (for the citation)", "📖 مصدر الجدول (للتوثيق)"), expanded=not plan["source"]):
        a, b = st.columns(2)
        pub = a.text_input(tr("Publisher", "الجهة الناشرة"), plan["source"], key=f"{sk}_pub")
        ttl = b.text_input(tr("Table title", "عنوان الجدول"), plan["title"][0] if plan["title"] else fname, key=f"{sk}_ttl")
        a, b = st.columns(2)
        yr = a.text_input(tr("Year of publication", "سنة النشر"), str(date.today().year), key=f"{sk}_yr")
        url = b.text_input(tr("Link (optional)", "الرابط (اختياري)"), "", key=f"{sk}_url")
    cite = I.citation(pub, ttl, yr, url)
    st.caption(cite)
    step = f"Imported {fname} / {sheet} (header row {plan['header_row'] + 1}, {rep['layout']})"
    meta = {"citations": [cite], "labels": labels, "recipe": [step], "imported_from": {"file": fname, "sheet": sheet, "plan": {
        k: plan[k] for k in ("header_row", "header_rows", "data_end", "layout", "fiscal")}}, "retrieved": date.today().isoformat()}
    default = (I.title_name(ttl) or fname.rsplit(".", 1)[0])[:60]
    _save_or_merge(out, wide, long, labels, meta, cite, step, default, layout, "bk_im")


def _save_or_merge(out: pd.DataFrame, wide: pd.DataFrame, long: pd.DataFrame, labels: dict, meta: dict, cite: str, step: str,
                   default: str, layout: str, p: str, source: str = "import"):
    """Save an imported table as a new dataset, or merge its panel into a basket dataset (shared by the importer and the
    bulletin extractor)."""
    names_now = list_datasets()
    action = st.radio(tr("Then", "بعد ذلك"), ["new", "merge"] if names_now else ["new"], horizontal=True, key=f"{p}_act",
                      format_func=lambda a: tr("Add it as a new dataset", "أضفه مجموعةً جديدة") if a == "new"
                      else tr("Merge it into a dataset in the basket", "ادمجه في مجموعة موجودة في السلة"))
    if action == "new":
        c1, c2 = st.columns([3, 1])
        name = c1.text_input(tr("Save as", "احفظه باسم"), _unique_name(default), key=f"{p}_nm")
        c2.write("")
        if c2.button(tr("💾 Save to basket", "💾 احفظ في السلة"), type="primary", key=f"{p}_sv"):
            name = name.strip() or _unique_name(default)
            if name in list_datasets():
                st.error(tr("A dataset with this name exists: choose another name.", "توجد مجموعة بيانات بهذا الاسم: اختر اسماً آخر."))
                return
            set_memory(out.reset_index(drop=True), source=source, name=name, meta=meta)
            st.success(tr(f"Saved as '{name}' and activated; its source will be cited in reports.",
                          f"حُفظ باسم «{name}» وأصبح البيانات النشطة، وسيُذكر مصدره في التقارير."))
        return
    c1, c2 = st.columns(2)
    target = c1.selectbox(tr("Merge into", "ادمجه في"), names_now, index=names_now.index(active_name()) if active_name() in names_now else 0,
                          key=f"{p}_tgt")
    how = c2.selectbox(tr("Rows to keep", "الصفوف المحتفظ بها"), list(_HOW), key=f"{p}_how", format_func=lambda h: tr(*_HOW[h]))
    if layout != "panel":
        st.info(tr("Merging uses the panel layout.", "الدمج يستخدم شكل البانل."))
    try:
        merged, mrep = B.smart_merge(get_dataset(target), wide, how=how, freq="A" if set(long["freq"]) <= {"A", "FY"} else
                                     ("Q" if set(long["freq"]) <= {"Q"} else "M"))
    except ValueError as e:
        st.error(str(e))
        return
    _report(mrep)
    if "region" in wide.columns:
        st.caption(tr("This table is by governorate / region: each national value of the other dataset is repeated for every region.",
                      "هذا الجدول على مستوى المحافظات / الأقاليم: تتكرر كل قيمة وطنية من المجموعة الأخرى لكل إقليم."))
    dm = _derived_meta(target, step=step)
    dm["citations"] = list(dict.fromkeys(dm["citations"] + [cite]))
    dm["labels"].update(labels)
    c1, c2 = st.columns([3, 1])
    name = c1.text_input(tr("Save as", "احفظها باسم"), _unique_name(f"{target} + {default}"[:80]), key=f"{p}_mnm")
    c2.write("")
    if c2.button(tr("💾 Save merged", "💾 احفظ المدمجة"), type="primary", key=f"{p}_msv"):
        name = name.strip() or _unique_name(f"{target} + {default}"[:80])
        if name in list_datasets():
            st.error(tr("A dataset with this name exists: choose another name.", "توجد مجموعة بيانات بهذا الاسم: اختر اسماً آخر."))
            return
        set_memory(merged.reset_index(drop=True), source="merge", name=name, meta=dm)
        st.success(tr(f"Saved as '{name}' and activated.", f"حُفظت باسم «{name}» وأصبحت البيانات النشطة."))



# ---------------------------------------------------------------------------------------------- bulletins (v2.5)
_STATUS = {"verified": ("✅ printed in the source", "✅ موجودة في المصدر"), "not found in the source": ("⚠️ not found in the source", "⚠️ غير موجودة في المصدر")}


def _bulletins():
    st.caption(tr("Upload several bulletins (PDF, Excel or CSV) and say which indicators, countries or governorates and years you want. "
                  "The values are gathered into one table with the file and page or table of each one, for you to review before saving. "
                  "Values are never filled in: what is not printed in the bulletins stays empty and is listed.",
                  "ارفع عدة نشرات (PDF أو Excel أو CSV) واكتب المؤشرات والدول أو المحافظات والسنوات التي تريدها. تُجمع القيم في جدول واحد "
                  "مع الملف والصفحة أو الجدول لكل قيمة، لتراجعها قبل الحفظ. لا تُملأ أي قيمة من عندنا: ما لم يُطبع في النشرات يبقى فارغاً "
                  "ويُذكر في قائمة."))
    ups = st.file_uploader(tr("Bulletins", "النشرات"), type=["pdf", "xlsx", "xls", "xlsm", "csv", "tsv", "txt"], accept_multiple_files=True,
                           key="bk_bl_files")
    if ups:
        st.session_state["_bk_bl_src"] = [(u.name, u.getvalue()) for u in ups][:BL.MAX_FILES]
    src = st.session_state.get("_bk_bl_src") or []
    if not src:
        st.caption(tr(f"Up to {BL.MAX_FILES} files. Scanned PDFs (pictures of pages) have no text and cannot be read.",
                      f"حتى {BL.MAX_FILES} ملفاً. ملفات PDF الممسوحة ضوئياً (صور للصفحات) لا نص فيها ولا يمكن قراءتها."))
        return
    docs = _load_bulletins(tuple(src))
    summary = pd.DataFrame([{tr("File", "الملف"): d["name"], tr("Tables", "الجداول"): len(d["tables"]), tr("Pages", "الصفحات"): len(d["pages"]),
                             tr("Note", "ملاحظة"): d["error"] or (tr("scanned: no text", "ممسوح ضوئياً: لا نص") if d["scanned"] else "")} for d in docs])
    st.dataframe(summary, width="stretch", hide_index=True)
    mode = st.radio(tr("How", "الطريقة"), ["ai", "words"], horizontal=True, key="bk_bl_mode",
                    format_func=lambda m: tr("🤖 Ask in your own words (AI assistant)", "🤖 اطلب بكلماتك (المساعد الذكي)") if m == "ai"
                    else tr("🔤 Match table rows by words (no AI)", "🔤 مطابقة صفوف الجداول بالكلمات (دون ذكاء اصطناعي)"))
    if mode == "ai":
        req = st.text_area(tr("What do you want from these bulletins?", "ماذا تريد من هذه النشرات؟"), key="bk_bl_req", height=90,
                           placeholder=tr("e.g. annual inflation and the unemployment rate for Egypt, 2015–2023",
                                          "مثال: معدل التضخم السنوي ومعدل البطالة في مصر من 2015 إلى 2023"))
        from analytics.ai_settings_ui import settings_panel
        llm = settings_panel(key="bk_bl_ai", expanded=False)
        st.caption(tr("Only the passages that match your request are sent to the AI provider you chose; do not use it for confidential bulletins.",
                      "تُرسل إلى مزوّد الذكاء الاصطناعي الذي اخترته المقاطع المطابقة لطلبك فقط؛ لا تستخدمه مع نشرات سرية."))
        if st.button(tr("🔎 Extract", "🔎 استخرج"), type="primary", key="bk_bl_go", disabled=not (req.strip() and llm.available)):
            try:
                with st.spinner(tr("Reading the bulletins…", "جارٍ قراءة النشرات…")):
                    st.session_state["_bk_bl_res"] = {"request": req.strip(), **BL.extract_ai(docs, req, llm)}
            except Exception as e:  # noqa: BLE001 - provider errors, unreadable reply
                st.error(tr(f"The extraction failed: {e}", f"تعذّر الاستخراج: {e}"))
    else:
        c1, c2 = st.columns(2)
        words = c1.text_area(tr("Indicators (one per line, words as in the bulletins)", "المؤشرات (مؤشر في كل سطر، بكلمات النشرة)"), key="bk_bl_words",
                             height=90)
        places = c2.text_area(tr("Countries or governorates (optional, one per line)", "الدول أو المحافظات (اختياري، واحدة في كل سطر)"),
                              key="bk_bl_places", height=90)
        a, b = st.columns(2)
        y0 = a.number_input(tr("From year", "من سنة"), 1900, 2100, 1990, key="bk_bl_y0")
        y1 = b.number_input(tr("To year", "إلى سنة"), 1900, 2100, date.today().year, key="bk_bl_y1")
        if st.button(tr("🔎 Extract", "🔎 استخرج"), type="primary", key="bk_bl_go2", disabled=not words.strip()):
            try:
                res = BL.extract_words(docs, words, [p.strip() for p in places.splitlines() if p.strip()], int(y0), int(y1))
                st.session_state["_bk_bl_res"] = {"request": words.strip(), **res}
            except ValueError as e:
                st.error(str(e))
    res = st.session_state.get("_bk_bl_res")
    if res:
        _bulletin_review(res, docs)


@st.cache_data(show_spinner=False, max_entries=4)
def _load_bulletins(src: tuple):
    return BL.load(list(src))


def _bulletin_review(res: dict, docs: list):
    st.markdown("---")
    rows = res["rows"]
    ok = sum(r["status"] == "verified" for r in rows)
    c = st.columns(3)
    c[0].metric(tr("Values found", "قيم وُجدت"), ok)
    c[1].metric(tr("Not found in the source", "غير موجودة في المصدر"), len(rows) - ok)
    c[2].metric(tr("Not in the bulletins", "ليست في النشرات"), len(res.get("missing") or []))
    if not rows:
        st.info(tr("Nothing matching was found in these bulletins.", "لم يُعثر على شيء مطابق في هذه النشرات."))
    if len(rows) - ok:
        st.warning(tr("Some values given by the assistant are not printed in the passage it cited: they are left out unless you tick them.",
                      "بعض القيم التي أعطاها المساعد غير مطبوعة في المقطع الذي ذكره: تُستبعد ما لم تحددها بنفسك."))
    if res.get("missing"):
        with st.expander(tr("Not in the bulletins", "غير موجود في النشرات"), expanded=True):
            st.dataframe(pd.DataFrame(res["missing"]), width="stretch", hide_index=True)
    if res.get("skipped"):
        st.caption(tr("Tables that could not be laid out: ", "جداول تعذّر ترتيبها: ") + "، ".join(res["skipped"][:6]))
    if not rows:
        return
    view = pd.DataFrame(rows)
    view.insert(0, "keep", view["status"] == "verified")
    view["status"] = view["status"].map(lambda s: tr(*_STATUS.get(s, (s, s))))
    edited = st.data_editor(view[["keep", "indicator", "place", "period", "value", "unit", "source_note", "status", "evidence"]],
                            width="stretch", hide_index=True, key="bk_bl_edit", disabled=["status", "source_note", "evidence"],
                            column_config={"keep": st.column_config.CheckboxColumn(tr("Keep", "احتفظ"))})
    chosen = [dict(r, status="verified") for r, k in zip(edited.drop(columns=["keep"]).to_dict("records"), edited["keep"]) if k]
    long = BL.to_long(chosen)
    if long.empty:
        st.info(tr("Tick at least one value with a readable period to build the table.", "حدد قيمة واحدة على الأقل بفترة مقروءة لبناء الجدول."))
        return
    if len(set(long["freq"]) - {"FY"}) > 1 and not set(long["freq"]) <= {"A", "FY"}:
        st.warning(tr("Annual, quarterly and monthly values are mixed: keep one frequency to build a panel.",
                      "القيم السنوية والربعية والشهرية مختلطة: احتفظ بتكرار واحد لبناء بانل."))
        return
    layout = st.radio(tr("Layout", "الشكل"), ["panel", "long"], horizontal=True, key="bk_bl_lay",
                      format_func=lambda x: tr("Panel (one column per indicator)", "بانل (عمود لكل مؤشر)") if x == "panel"
                      else tr("Long (one row per value, with its source)", "طويل (صف لكل قيمة مع مصدرها)"))
    wide, labels = I.panel(long.drop(columns=["source_note"]))
    out = wide if layout == "panel" else long.drop(columns=["date"]) if set(long["freq"]) <= {"A", "FY"} else long
    st.dataframe(out.head(200), width="stretch", hide_index=True)
    files = list(dict.fromkeys(n.split(" · ")[0] for n in long["source_note"]))
    with st.expander(tr("📖 Publisher (for the citation)", "📖 الجهة الناشرة (للتوثيق)"), expanded=True):
        a, b = st.columns(2)
        pub = a.text_input(tr("Publisher", "الجهة الناشرة"), "", key="bk_bl_pub")
        yr = b.text_input(tr("Year of publication", "سنة النشر"), str(date.today().year), key="bk_bl_yr")
    cite = I.citation(pub, "Statistical bulletins: " + "; ".join(files), yr)
    st.caption(cite)
    step = f"Extracted from bulletins ({', '.join(files)}): {res['request'][:120]}"
    meta = {"citations": [cite], "labels": labels, "recipe": [step], "retrieved": date.today().isoformat(),
            "value_sources": BL.sources_table(long).astype(str).to_dict("records")}
    _save_or_merge(out, wide, long, labels, meta, cite, step, "Bulletins " + date.today().isoformat(), layout, "bk_bl", source="bulletins")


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
