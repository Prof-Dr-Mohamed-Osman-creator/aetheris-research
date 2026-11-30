# ==========================================
# Aetheris Research - Design and analysis of experiments (v1.15)
# ==========================================
"""Classical experimental designs with their proper error strata, mean separation and planning.

The ANOVA engine fits the terms of a design sequentially by least squares (type I sums of squares, the convention of
agricultural experiments; identical to type III when the design is balanced). Each term is tested against the error
stratum of its design (e.g. main plots against error (a) in a split plot, treatments against the environment ×
treatment interaction in a combined analysis with random environments).

Mean separation follows agricolae (de Mendiburu): LSD (with optional p-value adjustment), Tukey HSD (Tukey-Kramer for
unequal replication), Duncan's new multiple range test, Student-Newman-Keuls and Scheffé, with the same letter
algorithm (agricolae::orderPvalue, p-values rounded to 4 decimals); Dunnett's test against a control uses
scipy.stats.dunnett.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

# --------------------------------------------------------------------------------------------- designs
DESIGNS = {
    "crd": ("Completely randomized design (CRD)", "التصميم العشوائي الكامل (CRD)"),
    "rcbd": ("Randomized complete block design (RCBD)", "تصميم القطاعات العشوائية الكاملة (RCBD)"),
    "latin": ("Latin square", "المربع اللاتيني"),
    "fact_crd": ("Factorial in CRD (2–3 factors)", "تجربة عاملية في تصميم عشوائي كامل (2–3 عوامل)"),
    "fact_rcbd": ("Factorial in RCBD (2–3 factors)", "تجربة عاملية في قطاعات عشوائية كاملة (2–3 عوامل)"),
    "split_rcbd": ("Split plot in RCBD", "القطع المنشقة في قطاعات عشوائية كاملة"),
    "split_crd": ("Split plot in CRD", "القطع المنشقة في تصميم عشوائي كامل"),
    "splitsplit": ("Split-split plot in RCBD", "القطع المنشقة مرتين في قطاعات عشوائية كاملة"),
    "strip": ("Strip plot (split block)", "الشرائح المتعامدة (Strip plot)"),
    "nested": ("Nested (hierarchical) design", "التصميم المتداخل (الهرمي)"),
    "combined": ("Combined analysis over locations / seasons (RCBD)", "التحليل التجميعي عبر المواقع / المواسم (RCBD)"),
}
# roles each design needs (in order): label keys used by the UI
ROLES = {
    "crd": ["treatment"], "rcbd": ["block", "treatment"], "latin": ["row", "column", "treatment"],
    "fact_crd": ["A", "B", "C?"], "fact_rcbd": ["block", "A", "B", "C?"],
    "split_rcbd": ["block", "main", "sub"], "split_crd": ["rep", "main", "sub"],
    "splitsplit": ["block", "main", "sub", "subsub"], "strip": ["block", "horizontal", "vertical"],
    "nested": ["A", "B_in_A"], "combined": ["env", "block", "treatment"],
}
ROLE_LABEL = {
    "treatment": ("Treatment", "المعاملة"), "block": ("Block / replicate", "القطاع / المكرر"), "row": ("Row", "الصف"),
    "column": ("Column", "العمود"), "A": ("Factor A", "العامل A"), "B": ("Factor B", "العامل B"), "C?": ("Factor C (optional)", "العامل C (اختياري)"),
    "rep": ("Replicate", "المكرر"), "main": ("Main-plot factor", "عامل القطع الرئيسية"), "sub": ("Sub-plot factor", "عامل القطع الشقية"),
    "subsub": ("Sub-sub-plot factor", "عامل القطع تحت الشقية"), "horizontal": ("Horizontal (row) factor", "العامل الأفقي"),
    "vertical": ("Vertical (column) factor", "العامل الرأسي"), "B_in_A": ("Factor B (nested in A)", "العامل B (متداخل في A)"),
    "env": ("Environment (location / season)", "البيئة (الموقع / الموسم)"),
}


@dataclass
class Term:
    name: str                 # display name, e.g. "A:B" or "Error (a)"
    cols: tuple               # data columns whose combination defines the term
    error: str = "Residual"   # name of the term it is tested against (None = not tested)
    is_error: bool = False


@dataclass
class Anova:
    table: pd.DataFrame
    terms: list
    y: str
    design: str
    factors: dict             # role -> column
    n: int
    mean: float
    errors: dict              # error name -> (MS, df)
    balanced: bool
    resid: np.ndarray
    fitted: np.ndarray
    data: pd.DataFrame
    effect_error: dict = field(default_factory=dict)   # effect name -> error name for mean separation
    notes: list = field(default_factory=list)

    def cv(self) -> dict:
        return {k: 100 * np.sqrt(ms) / self.mean for k, (ms, d) in self.errors.items() if d > 0 and ms >= 0}


def _labels(df, cols):
    return df[list(cols)].astype(str).agg("·".join, axis=1) if len(cols) > 1 else df[cols[0]].astype(str)


def _dummies(lab: pd.Series) -> np.ndarray:
    codes, uniq = pd.factorize(lab, sort=True)
    D = np.zeros((len(lab), len(uniq)))
    D[np.arange(len(lab)), codes] = 1.0
    return D


def _fit(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    f = X @ beta
    return float(((y - f) ** 2).sum()), f


def design_terms(design: str, f: dict, env_random: bool = True) -> tuple[list, dict]:
    """Ordered terms with their error strata, and the error used to separate the means of each effect."""
    A, B, C = f.get("A"), f.get("B"), f.get("C")
    if design == "crd":
        T = f["treatment"]
        return [Term(T, (T,))], {T: "Residual"}
    if design == "rcbd":
        T, R = f["treatment"], f["block"]
        return [Term("Block", (R,)), Term(T, (T,))], {T: "Residual"}
    if design == "latin":
        T = f["treatment"]
        return [Term("Row", (f["row"],)), Term("Column", (f["column"],)), Term(T, (T,))], {T: "Residual"}
    if design in ("fact_crd", "fact_rcbd"):
        fac = [x for x in (A, B, C) if x]
        terms = [Term("Block", (f["block"],))] if design == "fact_rcbd" else []
        eff = {}
        for k in range(1, len(fac) + 1):
            for comb in combinations(fac, k):
                terms.append(Term(":".join(comb), comb))
                eff[":".join(comb)] = "Residual"
        return terms, eff
    if design == "split_rcbd":
        R, M, S = f["block"], f["main"], f["sub"]
        return ([Term("Block", (R,), "Error (a)"), Term(M, (M,), "Error (a)"), Term("Error (a)", (R, M), None, True),
                 Term(S, (S,)), Term(f"{M}:{S}", (M, S))],
                {M: "Error (a)", S: "Residual", f"{M}:{S}": "Residual"})
    if design == "split_crd":
        R, M, S = f["rep"], f["main"], f["sub"]
        return ([Term(M, (M,), "Error (a)"), Term("Error (a)", (M, R), None, True), Term(S, (S,)), Term(f"{M}:{S}", (M, S))],
                {M: "Error (a)", S: "Residual", f"{M}:{S}": "Residual"})
    if design == "splitsplit":
        R, M, S, SS = f["block"], f["main"], f["sub"], f["subsub"]
        return ([Term("Block", (R,), "Error (a)"), Term(M, (M,), "Error (a)"), Term("Error (a)", (R, M), None, True),
                 Term(S, (S,), "Error (b)"), Term(f"{M}:{S}", (M, S), "Error (b)"), Term("Error (b)", (R, M, S), None, True),
                 Term(SS, (SS,)), Term(f"{M}:{SS}", (M, SS)), Term(f"{S}:{SS}", (S, SS)), Term(f"{M}:{S}:{SS}", (M, S, SS))],
                {M: "Error (a)", S: "Error (b)", f"{M}:{S}": "Error (b)", SS: "Residual", f"{M}:{SS}": "Residual",
                 f"{S}:{SS}": "Residual", f"{M}:{S}:{SS}": "Residual"})
    if design == "strip":
        R, H, V = f["block"], f["horizontal"], f["vertical"]
        return ([Term("Block", (R,), "Error (a)"), Term(H, (H,), "Error (a)"), Term("Error (a)", (R, H), None, True),
                 Term(V, (V,), "Error (b)"), Term("Error (b)", (R, V), None, True), Term(f"{H}:{V}", (H, V))],
                {H: "Error (a)", V: "Error (b)", f"{H}:{V}": "Residual"})
    if design == "nested":
        A_, B_ = f["A"], f["B_in_A"]
        nm = f"{B_}({A_})"
        return [Term(A_, (A_,), nm), Term(nm, (A_, B_))], {A_: nm, nm: "Residual"}
    if design == "combined":
        E, R, T = f["env"], f["block"], f["treatment"]
        et = f"{E}:{T}"
        return ([Term(E, (E,), "Block(Env)"), Term("Block(Env)", (E, R), None, True), Term(T, (T,), et if env_random else "Residual"),
                 Term(et, (E, T))], {T: et if env_random else "Residual", et: "Residual"})
    raise ValueError(design)


def _stars(p):
    if p is None or not np.isfinite(p):
        return ""
    return "***" if p <= 0.001 else ("**" if p <= 0.01 else ("*" if p <= 0.05 else ("." if p <= 0.1 else "ns")))


def analyse(df: pd.DataFrame, y: str, design: str, factors: dict, env_random: bool = True, covariate: str | None = None) -> Anova:
    """ANOVA of a designed experiment (type I sums of squares in design order, terms tested against their error stratum)."""
    cols = [c for c in factors.values() if c]
    d = df[[y] + cols + ([covariate] if covariate else [])].copy()
    d[y] = pd.to_numeric(d[y], errors="coerce")
    d = d.dropna().reset_index(drop=True)
    for c in cols:
        d[c] = d[c].astype(str)
    yv = d[y].to_numpy(float)
    n = len(yv)
    terms, eff = design_terms(design, factors, env_random)
    X = np.ones((n, 1))
    rank, rss = 1, float(((yv - yv.mean()) ** 2).sum())
    rows = []
    if covariate:
        X = np.column_stack([X, pd.to_numeric(d[covariate], errors="coerce").to_numpy(float)])
        r2, _ = _fit(X, yv)
        rows.append({"Source": f"{covariate} (covariate)", "df": 1, "SS": rss - r2, "_error": "Residual", "_is_error": False})
        rank, rss = 2, r2
    for t in terms:
        Xn = np.column_stack([X, _dummies(_labels(d, t.cols))])
        rk = np.linalg.matrix_rank(Xn)
        r2, _ = _fit(Xn, yv)
        dfx = rk - rank
        rows.append({"Source": t.name, "df": dfx, "SS": max(rss - r2, 0.0), "_error": t.error, "_is_error": t.is_error})
        X, rank, rss = Xn, rk, r2
    _, fitted = _fit(X, yv)
    res_df = n - rank
    rows.append({"Source": "Residual", "df": res_df, "SS": rss, "_error": None, "_is_error": True})
    tab = pd.DataFrame(rows)
    tab["MS"] = np.where(tab["df"] > 0, tab["SS"] / tab["df"].clip(lower=1), np.nan)
    ms = dict(zip(tab["Source"], zip(tab["MS"], tab["df"])))
    Fs, ps = [], []
    for _, r in tab.iterrows():
        e = r["_error"]
        if e and e in ms and ms[e][1] > 0 and r["df"] > 0 and ms[e][0] > 0:
            F = r["MS"] / ms[e][0]
            Fs.append(F)
            ps.append(float(stats.f.sf(F, r["df"], ms[e][1])))
        else:
            Fs.append(np.nan)
            ps.append(np.nan)
    tab["F"], tab["p-value"] = Fs, ps
    tab["Sig."] = [_stars(p) if np.isfinite(p) else "" for p in ps]
    # partial eta squared against the term's own error stratum
    tab["Partial η²"] = [r["SS"] / (r["SS"] + tab.loc[tab["Source"] == r["_error"], "SS"].sum()) if r["_error"] in ms and np.isfinite(r["F"]) else np.nan
                         for _, r in tab.iterrows()]
    total = pd.DataFrame([{"Source": "Total", "df": n - 1, "SS": float(((yv - yv.mean()) ** 2).sum())}])
    tab = pd.concat([tab, total], ignore_index=True)
    errors = {r["Source"]: (float(r["MS"]), int(r["df"])) for _, r in tab.iterrows() if r.get("_is_error") is True}
    tab = tab.drop(columns=["_error", "_is_error"])
    cells = d.groupby([factors[k] for k in factors if factors[k] and k not in ("block", "rep", "row", "column")]).size() if cols else pd.Series([n])
    balanced = cells.nunique() == 1
    notes = []
    if not balanced:
        notes.append("unbalanced")
    if res_df <= 0:
        notes.append("no residual df")
    return Anova(tab, terms, y, design, dict(factors), n, float(yv.mean()), errors, bool(balanced), yv - fitted, fitted, d, eff, notes)


# --------------------------------------------------------------------------------------------- mean separation
METHODS = {
    "lsd": ("Fisher's LSD", "أقل فرق معنوي (LSD)"),
    "bonferroni": ("LSD with Bonferroni adjustment", "LSD مع تعديل بونفيروني"),
    "tukey": ("Tukey HSD", "توكي (HSD)"),
    "duncan": ("Duncan's multiple range test", "اختبار دنكن متعدد المدى"),
    "snk": ("Student-Newman-Keuls", "ستيودنت-نيومان-كولز (SNK)"),
    "scheffe": ("Scheffé", "شيفيه"),
    "dunnett": ("Dunnett (vs control)", "دانيت (مقارنة بالشاهد)"),
}


def order_pvalue(trt: list, means: np.ndarray, alpha: float, P: np.ndarray) -> list:
    """agricolae::orderPvalue — compact letter display for means in decreasing order; P is the symmetric p-value
    matrix in the original treatment order. Returns the letters for each treatment (original order)."""
    letras = list("abcdefghijklmnopqrstuvwxyz") + list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + [str(i) for i in range(1, 10)] + \
        list(".+-*/#$%&^[]:@;_?!=#") + [" "] * 2000
    n = len(means)
    q = list(np.argsort(-np.asarray(means), kind="stable"))
    M = [""] * n
    k = 0
    M[0] = letras[k]
    j = 0
    chequeo = 0
    cambio1 = 0          # as in agricolae, not reset between passes

    def last(x):
        y = x.rstrip(" ")
        return y[-1] if y else ""
    while j < n - 1:
        chequeo += 1
        if chequeo > n:
            break
        for i in range(j, n):
            if P[q[i], q[j]] > alpha:
                if last(M[i]) != letras[k]:
                    M[i] = M[i] + letras[k]
            else:
                k += 1
                cambio = i
                cambio1 = 0
                ja = j
                M[cambio] = M[cambio] + letras[k]
                for v in range(ja, cambio + 1):
                    if P[q[v], q[cambio]] <= alpha:
                        j += 1
                        cambio1 = 1
                    else:
                        break
                break
        if cambio1 == 0:
            j += 1
    out = [""] * n
    for pos, idx in enumerate(q):
        out[idx] = M[pos]
    return out


def _ptukey_sf(q, k, df):
    return float(stats.studentized_range.sf(q, k, df)) if q > 0 else 1.0


def separate(values: pd.Series, groups: pd.Series, mse: float, dfe: float, method: str = "lsd", alpha: float = 0.05,
             control: str | None = None, means_override: dict | None = None, n_override: dict | None = None) -> dict:
    """Mean separation with letters (agricolae conventions). means/n may be overridden (e.g. combination means)."""
    g = pd.DataFrame({"y": pd.to_numeric(values, errors="coerce").values, "g": groups.astype(str).values}).dropna()
    agg = g.groupby("g")["y"].agg(["mean", "std", "count"])
    agg = agg.loc[sorted(agg.index, key=_natkey)]
    trt = list(agg.index)
    m = np.array([means_override[t] for t in trt]) if means_override else agg["mean"].to_numpy(float)
    nn = np.array([n_override[t] for t in trt], float) if n_override else agg["count"].to_numpy(float)
    ntr = len(trt)
    se = np.sqrt(mse / nn)
    P = np.ones((ntr, ntr))
    crit, msd = np.nan, np.nan
    pairs = []
    equal = len(set(nn)) == 1
    nr = nn[0] if equal else 1 / np.mean(1 / nn)
    if method in ("lsd", "bonferroni"):
        crit = stats.t.ppf(1 - alpha / 2, dfe)
        raw = []
        for i, j in combinations(range(ntr), 2):
            sd = np.sqrt(mse * (1 / nn[i] + 1 / nn[j]))
            raw.append(2 * stats.t.sf(abs(m[i] - m[j]) / sd, dfe))
        raw = np.array(raw)
        if method == "bonferroni":
            raw = np.minimum(raw * len(raw), 1.0)
            crit = stats.t.ppf(1 - alpha / (2 * len(raw)), dfe) if len(raw) else crit
        pv = np.round(raw, 4)
        msd = crit * np.sqrt(2 * mse / nr) if equal else np.nan
        for k, (i, j) in enumerate(combinations(range(ntr), 2)):
            P[i, j] = P[j, i] = pv[k]
    elif method == "tukey":
        crit = float(stats.studentized_range.ppf(1 - alpha, ntr, dfe))
        msd = crit * np.sqrt(mse / nn[0]) if equal else np.nan
        for i, j in combinations(range(ntr), 2):
            sd = np.sqrt(mse * 0.5 * (1 / nn[i] + 1 / nn[j]))
            P[i, j] = P[j, i] = round(_ptukey_sf(abs(m[i] - m[j]) / sd, ntr, dfe), 4)
    elif method in ("duncan", "snk"):
        sdt = np.sqrt(mse / nr)
        rank = np.empty(ntr, int)
        rank[np.argsort(-m, kind="stable")] = np.arange(ntr)
        if method == "duncan":
            crit = np.array([float(stats.studentized_range.ppf((1 - alpha) ** (p - 1), p, dfe)) for p in range(2, ntr + 1)])
        else:
            crit = np.array([float(stats.studentized_range.ppf(1 - alpha, p, dfe)) for p in range(2, ntr + 1)])
        msd = crit * sdt
        for i, j in combinations(range(ntr), 2):
            p_ = abs(rank[i] - rank[j]) + 1
            cdf = 1 - _ptukey_sf(abs(m[i] - m[j]) / sdt, p_, dfe)
            pv = 1 - cdf ** (1 / (p_ - 1)) if method == "duncan" else 1 - cdf
            P[i, j] = P[j, i] = round(pv, 4)
    elif method == "scheffe":
        Fp = stats.f.ppf(1 - alpha, ntr - 1, dfe)
        crit = np.sqrt(Fp * (ntr - 1))
        msd = crit * np.sqrt(2 * mse / nn[0]) if equal else np.nan
        for i, j in combinations(range(ntr), 2):
            sd2 = mse * (1 / nn[i] + 1 / nn[j])
            P[i, j] = P[j, i] = round(float(stats.f.sf((m[i] - m[j]) ** 2 / ((ntr - 1) * sd2), ntr - 1, dfe)), 4)
    elif method == "dunnett":
        control = control if control in trt else trt[0]
        c = trt.index(control)
        # Dunnett two-sided critical value from the multivariate t (equal correlation 1/2 for equal replication)
        crit = _dunnett_crit(ntr - 1, dfe, alpha, nn, c)
        rows = []
        for i in range(ntr):
            if i == c:
                continue
            sd = np.sqrt(mse * (1 / nn[i] + 1 / nn[c]))
            tval = (m[i] - m[c]) / sd
            pv = _dunnett_p(abs(tval), ntr - 1, dfe, nn, c, i)
            rows.append({"Comparison": f"{trt[i]} − {control}", "Difference": m[i] - m[c], "t": tval, "p-value": pv, "Sig.": _stars(pv),
                         "Lower": m[i] - m[c] - crit * sd, "Upper": m[i] - m[c] + crit * sd})
        means = pd.DataFrame({"Treatment": trt, "Mean": m, "n": nn.astype(int), "SE": se, "Groups": ["(control)" if t == control else "" for t in trt]})
        return {"means": means.sort_values("Mean", ascending=False).reset_index(drop=True), "pairs": pd.DataFrame(rows), "critical": crit,
                "msd": crit * np.sqrt(2 * mse / nn[0]) if equal else np.nan, "method": method, "mse": mse, "df": dfe, "alpha": alpha}
    else:
        raise ValueError(method)
    letters = order_pvalue(trt, m, alpha, P)
    for i, j in combinations(range(ntr), 2):
        pairs.append({"Comparison": f"{trt[i]} − {trt[j]}", "Difference": m[i] - m[j], "p-value": P[i, j], "Sig.": _stars(P[i, j])})
    means = pd.DataFrame({"Treatment": trt, "Mean": m, "n": nn.astype(int), "SE": se, "Groups": letters})
    return {"means": means.sort_values("Mean", ascending=False, kind="stable").reset_index(drop=True), "pairs": pd.DataFrame(pairs),
            "critical": crit, "msd": msd, "method": method, "mse": mse, "df": dfe, "alpha": alpha}


def levels(series) -> list:
    """Display order of factor levels: numeric levels ascending, otherwise the order in which they appear in the data."""
    vals = list(pd.unique(series.astype(str)))
    try:
        return sorted(vals, key=float)
    except ValueError:
        return vals


def _natkey(s):
    try:
        return (0, float(s), "")
    except (TypeError, ValueError):
        return (1, 0.0, str(s))


def _dunnett_crit(k, dfe, alpha, nn, c):
    rho = _dunnett_corr(nn, c)
    lo, hi = 0.5, 10.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if _mvt_prob(mid, rho, dfe) > 1 - alpha:
            hi = mid
        else:
            lo = mid
    return hi


def _dunnett_corr(nn, c):
    idx = [i for i in range(len(nn)) if i != c]
    lam = np.array([np.sqrt(nn[i] / (nn[i] + nn[c])) for i in idx])
    R = np.outer(lam, lam)
    np.fill_diagonal(R, 1.0)
    return R


def _mvt_prob(t, R, dfe):
    """P(max |T_i| <= t) for a multivariate t with correlation R (Genz via scipy)."""
    k = R.shape[0]
    mv = stats.multivariate_t(loc=np.zeros(k), shape=R, df=dfe)
    return float(mv.cdf(np.full(k, t), lower_limit=np.full(k, -t)))


def _dunnett_p(tabs, k, dfe, nn, c, i):
    R = _dunnett_corr(nn, c)
    return float(max(0.0, min(1.0, 1 - _mvt_prob(tabs, R, dfe))))


# --------------------------------------------------------------------------------------------- per-effect separation
def effect_means(a: Anova, effect: str, method: str = "lsd", alpha: float = 0.05, control: str | None = None) -> dict:
    """Mean separation for a main effect or interaction, using the error stratum of that effect."""
    err = a.effect_error.get(effect, "Residual")
    mse, dfe = a.errors.get(err, (np.nan, 0))
    if err not in a.errors:              # tested against another effect (combined / nested designs)
        row = a.table[a.table["Source"] == err]
        mse, dfe = float(row["MS"].iloc[0]), float(row["df"].iloc[0])
    cols = next(t.cols for t in a.terms if t.name == effect)
    lab = _labels(a.data, cols)
    out = separate(a.data[a.y], lab, mse, dfe, method, alpha, control)
    out["error"] = err
    out["effect"] = effect
    return out


def two_way_table(a: Anova, A: str, B: str, method: str = "lsd", alpha: float = 0.05, mean_label: str = "Mean") -> pd.DataFrame:
    """Classic thesis table: means of A × B combinations with letters, plus marginal means of A and B with their letters."""
    inter = f"{A}:{B}" if any(t.name == f"{A}:{B}" for t in a.terms) else f"{B}:{A}"
    comb = effect_means(a, inter, method, alpha)
    lett = dict(zip(comb["means"]["Treatment"], comb["means"]["Groups"]))
    mA = effect_means(a, A, method, alpha)
    mB = effect_means(a, B, method, alpha)
    la = dict(zip(mA["means"]["Treatment"], zip(mA["means"]["Mean"], mA["means"]["Groups"])))
    lb = dict(zip(mB["means"]["Treatment"], zip(mB["means"]["Mean"], mB["means"]["Groups"])))
    d = a.data
    levA = levels(d[A])
    levB = levels(d[B])
    cm = d.groupby([A, B])[a.y].mean()
    rows = []
    for x in levA:
        row = {A: x}
        for yb in levB:
            key = f"{x}·{yb}" if inter == f"{A}:{B}" else f"{yb}·{x}"
            row[yb] = f"{cm.get((x, yb), np.nan):.3f} {lett.get(key, '')}".strip()
        row[f"{mean_label} {A}"] = f"{la[x][0]:.3f} {la[x][1]}"
        rows.append(row)
    last = {A: f"{mean_label} {B}"}
    for yb in levB:
        last[yb] = f"{lb[yb][0]:.3f} {lb[yb][1]}"
    last[f"{mean_label} {A}"] = f"{d[a.y].mean():.3f}"
    rows.append(last)
    return pd.DataFrame(rows)


def split_plot_sed(a: Anova) -> pd.DataFrame:
    """Standard errors of differences and LSD(5%) for the four comparisons of a split plot (Gomez & Gomez 1984, Table 3.9),
    with the weighted t' (Cochran-Cox) for main-plot means at the same or different sub-plot levels."""
    if a.design not in ("split_rcbd", "split_crd"):
        return pd.DataFrame()
    f = a.factors
    M, S = f["main"], f["sub"]
    r = a.data[f["block"] if a.design == "split_rcbd" else f["rep"]].nunique()
    am, bs = a.data[M].nunique(), a.data[S].nunique()
    Ea, fa = a.errors["Error (a)"]
    Eb, fb = a.errors["Residual"]
    ta, tb = stats.t.ppf(0.975, fa), stats.t.ppf(0.975, fb)
    rows = [("Two main-plot means", np.sqrt(2 * Ea / (r * bs)), ta),
            ("Two sub-plot means", np.sqrt(2 * Eb / (r * am)), tb),
            ("Two sub-plot means at the same main-plot level", np.sqrt(2 * Eb / r), tb)]
    sed = np.sqrt(2 * ((bs - 1) * Eb + Ea) / (r * bs))
    tw = ((bs - 1) * Eb * tb + Ea * ta) / ((bs - 1) * Eb + Ea)
    rows.append(("Two main-plot means at the same or different sub-plot levels", sed, tw))
    return pd.DataFrame([{"Comparison": c, "SED": s, "t (5%)": t, "LSD (5%)": s * t} for c, s, t in rows])


def simple_effects(a: Anova, A: str, B: str, level_label: str = "level") -> pd.DataFrame:
    """Effect of B within each level of A (sliced interaction), tested against B's error stratum."""
    inter = f"{A}:{B}" if any(t.name == f"{A}:{B}" for t in a.terms) else f"{B}:{A}"
    err = a.effect_error.get(B, a.effect_error.get(inter, "Residual"))
    if a.design in ("split_rcbd", "split_crd", "splitsplit") and B == a.factors.get("main"):
        err = "Error (a)"
    mse, dfe = a.errors.get(err, a.errors["Residual"])
    rows = []
    for lev in levels(a.data[A]):
        g = a.data[a.data[A] == lev]
        gm = g.groupby(B)[a.y].agg(["mean", "count"])
        ss = float((gm["count"] * (gm["mean"] - g[a.y].mean()) ** 2).sum())
        dfx = len(gm) - 1
        F = (ss / dfx) / mse if dfx > 0 and mse > 0 else np.nan
        p = float(stats.f.sf(F, dfx, dfe)) if np.isfinite(F) else np.nan
        rows.append({f"{A} {level_label}": lev, "df": dfx, "SS": ss, "MS": ss / dfx if dfx else np.nan, "F": F, "p-value": p, "Sig.": _stars(p)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------- assumptions
def assumptions(a: Anova) -> pd.DataFrame:
    rows = []
    r = a.resid
    if 3 <= len(r) <= 5000:
        w, p = stats.shapiro(r)
        rows.append({"Test": "Shapiro-Wilk (residuals)", "Statistic": w, "p-value": p, "H0": "residuals are normal"})
    trt_cols = [a.factors[k] for k in a.factors if a.factors[k] and k not in ("block", "rep", "row", "column", "env")]
    grp = _labels(a.data, trt_cols) if trt_cols else None
    if grp is not None and grp.nunique() > 1:
        groups = [a.data.loc[grp == g, a.y].to_numpy(float) for g in sorted(grp.unique())]
        rgroups = [r[(grp == g).to_numpy()] for g in sorted(grp.unique())]
        if min(len(x) for x in groups) >= 2:
            b, p = stats.bartlett(*groups)
            rows.append({"Test": "Bartlett (homogeneity of variances)", "Statistic": b, "p-value": p, "H0": "equal variances"})
            lv, p = stats.levene(*rgroups, center="median")
            rows.append({"Test": "Levene / Brown-Forsythe (residuals)", "Statistic": lv, "p-value": p, "H0": "equal variances"})
    if a.design == "rcbd":
        nd = nonadditivity(a)
        rows.append({"Test": "Tukey one-degree-of-freedom non-additivity", "Statistic": nd["F"], "p-value": nd["p-value"], "H0": "block and treatment effects are additive"})
    return pd.DataFrame(rows)


def nonadditivity(a: Anova) -> dict:
    """Tukey's test for non-additivity in an RCBD (agricolae::nonadditivity)."""
    d = a.data
    R, T = a.factors["block"], a.factors["treatment"]
    gm = d[a.y].mean()
    bi = d.groupby(R)[a.y].mean() - gm
    tj = d.groupby(T)[a.y].mean() - gm
    num = float((d[a.y] * d[R].map(bi) * d[T].map(tj)).sum()) ** 2
    den = float((d[R].map(bi) ** 2 * d[T].map(tj) ** 2).sum())
    ssn = num / den if den > 0 else 0.0
    mse, dfe = a.errors["Residual"]
    sse = mse * dfe
    F = ssn / ((sse - ssn) / (dfe - 1)) if dfe > 1 else np.nan
    return {"SS": ssn, "F": F, "df": (1, dfe - 1), "p-value": float(stats.f.sf(F, 1, dfe - 1)) if np.isfinite(F) else np.nan}


# --------------------------------------------------------------------------------------------- contrasts
def poly_contrasts(levels_numeric: list, degree: int | None = None) -> np.ndarray:
    """Orthogonal polynomial coefficients for (possibly unequally spaced) quantitative levels — as R contr.poly(scores)."""
    x = np.asarray(levels_numeric, float)
    k = len(x)
    degree = min(degree or k - 1, k - 1)
    V = np.vander(x - x.mean(), degree + 1, increasing=True)
    Q, _ = np.linalg.qr(V)
    Q = Q[:, 1:degree + 1]
    for j in range(Q.shape[1]):                      # sign convention: positive leading slope
        if Q[-1, j] < 0:
            Q[:, j] = -Q[:, j]
    return Q


def contrasts(a: Anova, effect: str, coef: dict, labels: list | None = None) -> pd.DataFrame:
    """Single-degree-of-freedom contrasts on the means of an effect, tested against its error stratum.
    coef: {contrast name: [coefficients in the natural order of the levels]}."""
    sep = effect_means(a, effect, "lsd")
    cols = next(t.cols for t in a.terms if t.name == effect)
    mt = sep["means"].set_index("Treatment").loc[levels(_labels(a.data, cols))]
    m, nn = mt["Mean"].to_numpy(float), mt["n"].to_numpy(float)
    mse, dfe = sep["mse"], sep["df"]
    rows = []
    for name, c in coef.items():
        c = np.asarray(c, float)
        L = float(c @ m)
        ss = L ** 2 / float((c ** 2 / nn).sum())
        F = ss / mse
        p = float(stats.f.sf(F, 1, dfe))
        rows.append({"Contrast": name, "Estimate": L, "SS": ss, "F": F, "p-value": p, "Sig.": _stars(p)})
    out = pd.DataFrame(rows)
    sst = float((nn * (m - (nn * m).sum() / nn.sum()) ** 2).sum())
    if len(out):
        out["% of effect SS"] = 100 * out["SS"] / sst if sst > 0 else np.nan
    return out


def trend(a: Anova, effect: str, degree: int = 3) -> pd.DataFrame:
    """Linear / quadratic / cubic trend of a quantitative treatment factor."""
    x = [float(v) for v in levels(a.data[next(t.cols for t in a.terms if t.name == effect)[0]])]
    Q = poly_contrasts(x, degree)
    names = ["Linear", "Quadratic", "Cubic", "Quartic", "Quintic"]
    out = contrasts(a, effect, {names[j]: Q[:, j] for j in range(Q.shape[1])})
    return out


# --------------------------------------------------------------------------------------------- combined analysis helpers
def env_homogeneity(df: pd.DataFrame, y: str, env: str, block: str, trt: str) -> dict:
    """Separate RCBD analysis per environment and Bartlett's test of the homogeneity of their error variances."""
    rows, mses, dfs = [], [], []
    for e, g in df.groupby(env):
        a = analyse(g, y, "rcbd", {"block": block, "treatment": trt})
        mse, dfe = a.errors["Residual"]
        tr_row = a.table[a.table["Source"] == trt].iloc[0]
        rows.append({"Environment": e, "Mean": a.mean, "MSE": mse, "df": dfe, "CV %": 100 * np.sqrt(mse) / a.mean,
                     f"F ({trt})": tr_row["F"], "p-value": tr_row["p-value"], "Sig.": tr_row["Sig."]})
        mses.append(mse)
        dfs.append(dfe)
    mses, dfs = np.array(mses), np.array(dfs, float)
    N = dfs.sum()
    sp = (dfs * mses).sum() / N
    k = len(mses)
    chi = (N * np.log(sp) - (dfs * np.log(mses)).sum()) / (1 + (1 / (3 * (k - 1))) * ((1 / dfs).sum() - 1 / N)) if k > 1 else np.nan
    p = float(stats.chi2.sf(chi, k - 1)) if k > 1 else np.nan
    return {"table": pd.DataFrame(rows), "bartlett": chi, "p-value": p, "ratio": float(mses.max() / mses.min()) if k > 1 else np.nan}


# --------------------------------------------------------------------------------------------- planning
def randomize(design: str, treatments: list, reps: int, seed: int = 1, factor_b: list | None = None, factor_c: list | None = None) -> pd.DataFrame:
    """Field book with randomized allocation (plot numbers serpentine by block)."""
    rng = np.random.default_rng(seed)
    rows = []
    if design == "crd":
        lab = np.repeat(treatments, reps)
        rng.shuffle(lab)
        for i, t in enumerate(lab):
            rows.append({"plot": 101 + i, "row": i // max(1, len(treatments)) + 1, "col": i % max(1, len(treatments)) + 1, "treatment": t})
    elif design == "rcbd":
        for b in range(reps):
            perm = rng.permutation(treatments)
            for i, t in enumerate(perm):
                rows.append({"plot": (b + 1) * 100 + i + 1, "block": b + 1, "row": b + 1, "col": i + 1, "treatment": t})
    elif design == "latin":
        k = len(treatments)
        base = np.array([[(i + j) % k for j in range(k)] for i in range(k)])
        base = base[rng.permutation(k)][:, rng.permutation(k)]
        lab = rng.permutation(treatments)
        for i in range(k):
            for j in range(k):
                rows.append({"plot": (i + 1) * 100 + j + 1, "row": i + 1, "col": j + 1, "treatment": lab[base[i, j]]})
    elif design in ("fact_crd", "fact_rcbd"):
        levs = [treatments, factor_b or []] + ([factor_c] if factor_c else [])
        combos = [list(c) for c in np.array(np.meshgrid(*levs, indexing="ij")).reshape(len(levs), -1).T]
        if design == "fact_crd":
            idx = np.repeat(np.arange(len(combos)), reps)
            rng.shuffle(idx)
            for i, c in enumerate(idx):
                rows.append({"plot": 101 + i, "row": i // len(combos) + 1, "col": i % len(combos) + 1, **{f"F{j + 1}": v for j, v in enumerate(combos[c])}})
        else:
            for b in range(reps):
                for i, c in enumerate(rng.permutation(len(combos))):
                    rows.append({"plot": (b + 1) * 100 + i + 1, "block": b + 1, "row": b + 1, "col": i + 1, **{f"F{j + 1}": v for j, v in enumerate(combos[c])}})
    elif design in ("split_rcbd", "strip"):
        B = factor_b or []
        for b in range(reps):
            main = rng.permutation(treatments)
            sub_order = rng.permutation(B) if design == "strip" else None
            col = 0
            for mi, m in enumerate(main):
                subs = sub_order if design == "strip" else rng.permutation(B)
                for si, s in enumerate(subs):
                    col += 1
                    rows.append({"plot": (b + 1) * 100 + col, "block": b + 1, "row": b + 1 if design != "strip" else b * len(B) + si + 1,
                                 "col": col if design != "strip" else mi + 1, "main": m, "sub": s})
    else:
        raise ValueError(design)
    return pd.DataFrame(rows)


def replications_needed(cv: float, diff_pct: float, n_trt: int, alpha: float = 0.05, power: float = 0.8, design: str = "rcbd",
                        r_max: int = 30) -> pd.DataFrame:
    """Power of the LSD comparison of two treatment means for r = 2…r_max (Cochran & Cox): difference and CV in % of the mean."""
    rows = []
    for r in range(2, r_max + 1):
        dfe = (n_trt - 1) * (r - 1) if design == "rcbd" else n_trt * (r - 1)
        if dfe < 1:
            continue
        nc = diff_pct / (cv * np.sqrt(2 / r))
        tc = stats.t.ppf(1 - alpha / 2, dfe)
        pw = float(stats.nct.sf(tc, dfe, nc) + stats.nct.cdf(-tc, dfe, nc))
        rows.append({"Replicates": r, "Error df": dfe, "Detectable difference (%)": stats.t.ppf(1 - alpha / 2, dfe) * cv * np.sqrt(2 / r) + stats.t.ppf(power, dfe) * cv * np.sqrt(2 / r),
                     "Power": pw})
    out = pd.DataFrame(rows)
    out["Adequate"] = out["Power"] >= power
    return out


def advise(n_factors: int, gradient: str, big_plots: bool, strips: bool, envs: bool, nested: bool) -> str:
    """Design advisor: gradient ∈ {none, one, two}."""
    if nested:
        return "nested"
    if envs:
        return "combined"
    if n_factors >= 2 and strips:
        return "strip"
    if n_factors >= 2 and big_plots:
        return "splitsplit" if n_factors >= 3 else ("split_rcbd" if gradient != "none" else "split_crd")
    if n_factors >= 2:
        return "fact_rcbd" if gradient != "none" else "fact_crd"
    return {"none": "crd", "one": "rcbd", "two": "latin"}[gradient]
