# ==========================================
# Aetheris Research - Genotype × environment interaction and stability (v1.15.1)
# ==========================================
"""Stability of genotypes (or treatments) across environments, from a genotype × environment table of means.

* Joint regression: Eberhart & Russell (1966) — regression on the environmental index with the deviation mean square,
  tests of b = 1 and of S²d = 0, and the joint-regression analysis of variance (heterogeneity of regressions and
  pooled deviations); Finlay & Wilkinson (1963) adaptability.
* Variance measures: Shukla's (1972) stability variance, Wricke's (1962) ecovalence, Plaisted & Peterson's mean
  variance component, and the coefficient of determination and CV of each genotype.
* AMMI (Gauch 1988): additive main effects, multiplicative interaction by singular value decomposition with Gollob's
  degrees of freedom, IPCA scores, biplots, the AMMI stability value (Purchase 2000) and the yield-stability index.
* GGE biplot (Yan 2000): environment-centred singular value decomposition (site regression) with the
  which-won-where polygon, and the mean-vs-stability view.
* Non-parametric stability: Huehn (1979) S¹, S², S³, S⁶ and Nassar & Huehn's Z tests, Kang's (1988) rank-sum.

Validated against agricolae (AMMI, index.AMMI, stability.par, stability.nonpar).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

METHODS = {
    "eberhart": ("Eberhart & Russell joint regression", "الانحدار المشترك لإبرهارت وراسل"),
    "shukla": ("Shukla's stability variance", "تباين الثبات لشوكلا"),
    "wricke": ("Wricke's ecovalence", "القيمة البيئية لفريكه"),
    "ammi": ("AMMI (additive main effects, multiplicative interaction)", "AMMI (الآثار الرئيسية الجمعية والتفاعل الضربي)"),
    "gge": ("GGE biplot (genotype + genotype × environment)", "مخطط GGE الثنائي"),
    "nonpar": ("Non-parametric stability (Huehn, Kang)", "الثبات اللامعلمي (هيون، كانغ)"),
}


def check_table(means: pd.DataFrame, min_gen: int = 3, min_env: int = 3) -> pd.DataFrame:
    """Drop empty rows and columns, fill the remaining gaps from the additive model, and verify the table is usable."""
    m = means.dropna(axis=0, how="all").dropna(axis=1, how="all")
    m = m.loc[:, ~m.columns.duplicated()]
    m.index = m.index.astype(str)
    m.columns = m.columns.astype(str)
    if m.shape[0] < min_gen or m.shape[1] < min_env:
        raise ValueError(f"A stability analysis needs at least {min_gen} genotypes and {min_env} environments with data "
                         f"(this table has {m.shape[0]} \u00d7 {m.shape[1]}).")
    if m.isna().any().any():                       # fill from the additive model, iterated until stable
        v = np.array(m.to_numpy(float), copy=True)   # pandas 3 can hand back a read-only view
        miss = np.isnan(v)
        v[miss] = np.nanmean(v)
        for _ in range(60):
            fit = (np.nanmean(v, 1, keepdims=True) + np.nanmean(v, 0, keepdims=True) - np.nanmean(v))
            new = np.where(miss, fit, v)
            if np.nanmax(np.abs(new - v)) < 1e-10:
                v = new
                break
            v = new
        m = pd.DataFrame(v, index=m.index, columns=m.columns)
    if not np.isfinite(m.to_numpy(float)).all():
        raise ValueError("The genotype \u00d7 environment table still holds missing or infinite values.")
    return m


def _rank_int(series: pd.Series, **kw):
    return series.rank(**kw).fillna(0).astype(int)


def gxe_table(df: pd.DataFrame, gen: str, env: str, y: str, rep: str | None = None) -> pd.DataFrame:
    """Genotype × environment table of means (genotypes in rows)."""
    d = df[[gen, env, y] + ([rep] if rep else [])].copy()
    d[y] = pd.to_numeric(d[y], errors="coerce")
    t = d.pivot_table(index=gen, columns=env, values=y, aggfunc="mean")
    t.index = t.index.astype(str)                 # labels are used as keys throughout the biplots
    t.columns = t.columns.astype(str)
    return t


def pooled_error(df: pd.DataFrame, gen: str, env: str, y: str, rep: str) -> tuple:
    """Pooled error mean square and its degrees of freedom from an RCBD repeated in every environment."""
    sse = dfe = 0.0
    for _, g in df.groupby(env):
        piv = g.pivot_table(index=rep, columns=gen, values=y, aggfunc="mean")
        piv = piv.dropna(axis=0, how="any").dropna(axis=1, how="any")
        r, t = piv.shape
        if r < 2 or t < 2:
            continue
        v = piv.to_numpy(float)
        resid = v - v.mean(1, keepdims=True) - v.mean(0, keepdims=True) + v.mean()
        sse += float((resid ** 2).sum())
        dfe += (r - 1) * (t - 1)
    return (sse / dfe if dfe else np.nan), int(dfe)


# --------------------------------------------------------------------------------------------- joint regression
@dataclass
class Stability:
    table: pd.DataFrame
    anova: pd.DataFrame
    env_index: pd.Series
    mse: float
    reps: int
    n_gen: int
    n_env: int
    notes: list = field(default_factory=list)


def eberhart_russell(means: pd.DataFrame, reps: int = 1, mse: float = 0.0, alpha: float = 0.05) -> Stability:
    """Eberhart & Russell (1966): mean, regression coefficient b, deviation mean square S²d, and their tests.
    means: genotypes × environments; mse: pooled error mean square of the individual analyses; reps: replicates."""
    Y = means.to_numpy(float)
    A, M = Y.shape                                  # genotypes, environments
    grand = float(np.nanmean(Y))
    gm = np.nanmean(Y, 1)                           # genotype means
    em = np.nanmean(Y, 0)                           # environment means
    Ij = em - grand                                 # environmental index
    sij = float((Ij ** 2).sum())
    b = np.array([float(((Y[i] - gm[i]) * Ij).sum() / sij) for i in range(A)])
    dev = np.array([float((((Y[i] - gm[i]) - b[i] * Ij) ** 2).sum()) for i in range(A)])
    s2d = dev / (M - 2) - mse / reps                # deviation mean square (Eberhart & Russell eq. 6)
    se_b = np.sqrt((dev / (M - 2)) / sij)
    t_b = (b - 1) / np.where(se_b > 0, se_b, np.nan)
    p_b = 2 * stats.t.sf(np.abs(t_b), M - 2)
    f_dev = (dev / (M - 2)) / (mse / reps) if mse else np.full(A, np.nan)
    dfe = M * (A - 1) * (reps - 1) if reps > 1 else M - 2
    p_dev = stats.f.sf(f_dev, M - 2, dfe) if mse else np.full(A, np.nan)
    r2 = np.array([1 - dev[i] / float(((Y[i] - gm[i]) ** 2).sum()) if ((Y[i] - gm[i]) ** 2).sum() > 0 else np.nan for i in range(A)])
    cv = np.array([100 * np.nanstd(Y[i], ddof=1) / gm[i] for i in range(A)])
    # ---- joint regression ANOVA (Eberhart & Russell table 2)
    ss_tot = float(((Y - grand) ** 2).sum()) * reps
    ss_gen = float(((gm - grand) ** 2).sum()) * M * reps
    ss_env_ge = ss_tot - ss_gen
    ss_env_lin = float((Ij ** 2).sum()) * A * reps
    ss_het = float(((b - 1) ** 2).sum()) * sij * reps                      # heterogeneity of regressions
    ss_pooled_dev = float(dev.sum()) * reps
    rows = [{"Source": "Genotypes (G)", "df": A - 1, "SS": ss_gen},
            {"Source": "Environments + (G × E)", "df": A * (M - 1), "SS": ss_env_ge},
            {"Source": "  Environments (linear)", "df": 1, "SS": ss_env_lin},
            {"Source": "  G × E (linear) — heterogeneity of regressions", "df": A - 1, "SS": ss_het},
            {"Source": "  Pooled deviations", "df": A * (M - 2), "SS": ss_pooled_dev}]
    for i in range(A):
        rows.append({"Source": f"    {means.index[i]}", "df": M - 2, "SS": dev[i] * reps})
    if mse and reps > 1:
        rows.append({"Source": "Pooled error", "df": dfe, "SS": mse * dfe})
    rows.append({"Source": "Total", "df": A * M - 1, "SS": ss_tot})
    an = pd.DataFrame(rows)
    an["MS"] = an["SS"] / an["df"].replace(0, np.nan)
    ms = dict(zip(an["Source"], an["MS"]))
    pooled_dev_ms = ms["  Pooled deviations"]
    F, P = [], []
    for _, r in an.iterrows():
        src = r["Source"]
        den = None
        if src == "Genotypes (G)":
            den, dden = ms["  Pooled deviations"], A * (M - 2)
        elif src == "  Environments (linear)":
            den, dden = pooled_dev_ms, A * (M - 2)
        elif src.startswith("  G × E (linear)"):
            den, dden = pooled_dev_ms, A * (M - 2)
        elif src == "  Pooled deviations" and mse and reps > 1:
            den, dden = mse, dfe
        elif src.startswith("    ") and mse and reps > 1:
            den, dden = mse / reps, dfe
        if den and den > 0 and r["df"] > 0:
            f = r["MS"] / den
            F.append(f)
            P.append(float(stats.f.sf(f, r["df"], dden)))
        else:
            F.append(np.nan)
            P.append(np.nan)
    an["F"], an["p-value"] = F, P
    tab = pd.DataFrame({"Genotype": means.index, "Mean": gm, "b": b, "SE(b)": se_b, "t (b=1)": t_b, "p (b=1)": p_b,
                        "S²d": s2d, "F (S²d=0)": f_dev, "p (S²d=0)": p_dev, "R²": r2, "CV %": cv})
    tab["Stability"] = [_verdict(bi, pb, s2, pd_, alpha, gmi, grand) for bi, pb, s2, pd_, gmi in
                        zip(b, p_b, s2d, p_dev, gm)]
    return Stability(tab.reset_index(drop=True), an, pd.Series(Ij, index=means.columns, name="Environmental index"),
                     mse, reps, A, M)


def _verdict(b, p_b, s2d, p_dev, alpha, gm, grand):
    stable = (p_b > alpha or not np.isfinite(p_b)) and (not np.isfinite(p_dev) or p_dev > alpha)
    if stable and gm >= grand:
        return "stable, above average (widely adapted)"
    if stable:
        return "stable, below average"
    if np.isfinite(p_dev) and p_dev <= alpha:
        return "unpredictable (deviations from regression)"
    return "responsive to favourable environments (b > 1)" if b > 1 else "suited to poor environments (b < 1)"


def variance_measures(means: pd.DataFrame, reps: int = 1, mse: float = 0.0) -> pd.DataFrame:
    """Shukla's stability variance, Wricke's ecovalence and Plaisted & Peterson's mean variance component."""
    Y = means.to_numpy(float)
    A, M = Y.shape
    grand = Y.mean()
    inter = Y - Y.mean(1, keepdims=True) - Y.mean(0, keepdims=True) + grand
    W = (inter ** 2).sum(1)                                        # ecovalence
    ss_ge = float((inter ** 2).sum())
    shukla = (A * (A - 1) * W - ss_ge) / ((A - 1) * (A - 2) * (M - 1))
    pp = (ss_ge - W * A / (A - 1)) * 0 + (A * W - ss_ge / (A - 1)) / ((A - 2) * (M - 1) * 2)
    out = pd.DataFrame({"Genotype": means.index, "Mean": Y.mean(1), "Wricke ecovalence (W²)": W,
                        "% of G×E": 100 * W / ss_ge, "Shukla σ²": shukla * reps,
                        "Plaisted & Peterson θ": pp * reps})
    if mse:
        out["Shukla F"] = (shukla * reps) / mse
    out["Rank (Shukla)"] = _rank_int(out["Shukla σ²"])
    return out.reset_index(drop=True)


# --------------------------------------------------------------------------------------------- AMMI
@dataclass
class AMMI:
    anova: pd.DataFrame
    pcs: pd.DataFrame
    scores: pd.DataFrame
    means: pd.DataFrame
    interaction: pd.DataFrame
    index: pd.DataFrame
    n_gen: int
    n_env: int
    reps: int
    mse: float
    dfe: int


def ammi(means: pd.DataFrame, reps: int = 1, mse: float = 0.0, dfe: int = 0) -> AMMI:
    """AMMI: SVD of the interaction (residual from the additive model) with Gollob's degrees of freedom.
    Scores are symmetrically scaled (U√Λ for genotypes, V√Λ for environments), as in agricolae::AMMI."""
    Y = means.to_numpy(float)
    A, M = Y.shape
    grand = Y.mean()
    gm, em = Y.mean(1), Y.mean(0)
    inter = Y - gm[:, None] - em[None, :] + grand
    U, L, Vt = np.linalg.svd(inter, full_matrices=False)
    minimo = min(A - 1, M - 1)
    L = L[:minimo]
    U, V = U[:, :minimo], Vt[:minimo].T
    SS = (L ** 2) * reps
    total = SS.sum()
    pct = 100 * SS / total if total else SS * np.nan
    rows, acum = [], 0.0
    for i in range(minimo):
        dfi = (A - 1) + (M - 1) - (2 * (i + 1) - 1)
        if dfi <= 0:
            break
        acum += pct[i]
        msi = SS[i] / dfi
        f = msi / mse if mse else np.nan
        rows.append({"PC": f"PC{i + 1}", "% of G×E": pct[i], "Cumulative %": acum, "df": dfi, "SS": SS[i], "MS": msi,
                     "F": f, "p-value": float(stats.f.sf(f, dfi, dfe)) if mse and dfe else np.nan})
    pcs = pd.DataFrame(rows)
    LL = np.sqrt(L)
    sg = U * LL
    se = V * LL
    cols = [f"PC{i + 1}" for i in range(minimo)]
    scores = pd.concat([
        pd.DataFrame(sg, index=means.index, columns=cols).assign(type="GEN", Mean=gm),
        pd.DataFrame(se, index=means.columns, columns=cols).assign(type="ENV", Mean=em)])
    scores = scores[["type", "Mean"] + cols]
    # ---- ANOVA of the means (AMMI model)
    ss_g = M * reps * float(((gm - grand) ** 2).sum())
    ss_e = A * reps * float(((em - grand) ** 2).sum())
    ss_ge = reps * float((inter ** 2).sum())
    an = pd.DataFrame([{"Source": "Environments (E)", "df": M - 1, "SS": ss_e},
                       {"Source": "Genotypes (G)", "df": A - 1, "SS": ss_g},
                       {"Source": "G × E", "df": (A - 1) * (M - 1), "SS": ss_ge}]
                      + ([{"Source": f"  {r['PC']}", "df": r["df"], "SS": r["SS"]} for _, r in pcs.iterrows()])
                      + ([{"Source": "  AMMI residual", "df": int((A - 1) * (M - 1) - pcs["df"].sum()),
                           "SS": ss_ge - float(pcs["SS"].sum())}] if len(pcs) else [])
                      + ([{"Source": "Pooled error", "df": dfe, "SS": mse * dfe}] if mse and dfe else []))
    an["MS"] = an["SS"] / an["df"].replace(0, np.nan)
    if mse:
        an["F"] = an["MS"] / mse
        an.loc[an["Source"] == "Pooled error", "F"] = np.nan
        an["p-value"] = [float(stats.f.sf(f, d, dfe)) if np.isfinite(f) and d > 0 and dfe else np.nan
                         for f, d in zip(an["F"], an["df"])]
    # ---- ASV and YSI (Purchase 2000)
    if len(pcs) >= 2:
        w = pcs["SS"].iloc[0] / pcs["SS"].iloc[1]
        asv = np.sqrt((w * sg[:, 0]) ** 2 + sg[:, 1] ** 2)
    else:
        asv = np.abs(sg[:, 0]) if minimo else np.zeros(A)
    r_asv = _rank_int(pd.Series(asv, index=means.index), method="min")
    r_y = _rank_int(pd.Series(-gm, index=means.index), method="min")
    index = pd.DataFrame({"Genotype": means.index, "Mean": gm, "ASV": asv, "rASV": r_asv.to_numpy(),
                          "rYield": r_y.to_numpy(), "YSI": (r_asv + r_y).to_numpy()})
    index["Rank (YSI)"] = _rank_int(index["YSI"], method="min")
    return AMMI(an, pcs, scores, means, pd.DataFrame(inter, index=means.index, columns=means.columns),
                index.reset_index(drop=True), A, M, reps, mse, dfe)


# --------------------------------------------------------------------------------------------- GGE
def gge(means: pd.DataFrame, scaling: str = "none", centering: str = "env", svp: str = "symmetric") -> dict:
    """GGE biplot (Yan et al. 2000): environment-centred SVD, so genotype main effect and G×E are kept together.
    svp: 'genotype' (entry view, distances between genotypes), 'environment' (tester view, angles between
    environments) or 'symmetric'."""
    Y = means.to_numpy(float)
    A, M = Y.shape
    if centering == "env":
        X = Y - Y.mean(0, keepdims=True)
    elif centering == "double":
        X = Y - Y.mean(0, keepdims=True) - Y.mean(1, keepdims=True) + Y.mean()
    else:
        X = Y - Y.mean()
    if scaling == "sd":
        sd = X.std(0, ddof=1)
        X = X / np.where(sd > 0, sd, 1)
    U, L, Vt = np.linalg.svd(X, full_matrices=False)
    k = max(int((L > L[0] * 1e-10).sum()), min(2, min(A, M)))   # the rank left after centring, at least two axes
    U, L, V = U[:, :k], L[:k], Vt[:k].T
    f = {"genotype": 1.0, "environment": 0.0, "symmetric": 0.5}[svp]
    G = U * L ** f
    E = V * L ** (1 - f)
    cols = [f"PC{i + 1}" for i in range(k)]
    var = 100 * L ** 2 / float((L ** 2).sum())
    gsc = pd.DataFrame(G, index=means.index, columns=cols).assign(type="GEN", Mean=Y.mean(1))
    esc = pd.DataFrame(E, index=means.columns, columns=cols).assign(type="ENV", Mean=Y.mean(0))
    # ---- which-won-where polygon: genotypes farthest from the origin in PC1-PC2
    pts = G[:, :2] if k >= 2 else np.column_stack([G[:, 0], np.zeros(A)])
    winners = {}
    hull = _convex_hull(pts)
    for j, e in enumerate(means.columns):
        ev = E[j, :2] if k >= 2 else np.array([E[j, 0], 0.0])
        proj = pts @ ev
        winners[str(e)] = str(means.index[int(np.argmax(proj))])
    # ---- mean vs stability: average environment coordinate
    ae = E[:, :2].mean(0) if k >= 2 else np.array([E[:, 0].mean(), 0.0])
    aec = ae / (np.linalg.norm(ae) or 1)
    perf = pts @ aec
    stab = np.abs(pts - np.outer(perf, aec)).sum(1)
    rank = pd.DataFrame({"Genotype": means.index, "Mean": Y.mean(1), "AEC performance": perf, "AEC instability": stab})
    rank["Rank"] = _rank_int(-rank["AEC performance"], method="min")
    return {"scores": pd.concat([gsc, esc])[["type", "Mean"] + cols], "variance": pd.Series(var[:k], index=cols),
            "polygon": [str(means.index[i]) for i in hull], "winners": winners, "ranking": rank.reset_index(drop=True),
            "aec": aec, "centering": centering, "svp": svp}


def _convex_hull(pts: np.ndarray) -> list:
    """Indices of the convex hull (monotone chain), counter-clockwise."""
    n = len(pts)
    if n < 3:
        return list(range(n))
    idx = sorted(range(n), key=lambda i: (pts[i, 0], pts[i, 1]))

    def cross(o, a, b):
        return (pts[a, 0] - pts[o, 0]) * (pts[b, 1] - pts[o, 1]) - (pts[a, 1] - pts[o, 1]) * (pts[b, 0] - pts[o, 0])
    lower = []
    for i in idx:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], i) <= 0:
            lower.pop()
        lower.append(i)
    upper = []
    for i in reversed(idx):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], i) <= 0:
            upper.pop()
        upper.append(i)
    return lower[:-1] + upper[:-1]


# --------------------------------------------------------------------------------------------- non-parametric
def nonparametric(means: pd.DataFrame) -> dict:
    """Huehn (1979) S¹, S², S³ and S⁶ on the ranks within environments, Nassar & Huehn's (1987) Z tests on the ranks of
    the genotype-corrected data (Yij - (Ȳi. - Ȳ..)), and Kang's (1988) rank-sum."""
    Y = means.to_numpy(float)
    A, M = Y.shape
    R = np.apply_along_axis(stats.rankdata, 0, Y)                       # ranks within each environment
    rbar = R.mean(1)
    corrected = Y - (Y.mean(1, keepdims=True) - Y.mean())               # remove the genotype effect, then rank
    Rc = np.apply_along_axis(stats.rankdata, 0, corrected)
    nn = M * (M - 1) / 2

    def _s1(mat):
        return np.array([sum(abs(mat[i, j] - mat[i, k]) for j, k in combinations(range(M), 2)) / nn for i in range(A)])
    s1, s1c = _s1(R), _s1(Rc)
    s2 = ((R - rbar[:, None]) ** 2).sum(1) / (M - 1)
    s2c = Rc.var(1, ddof=1)
    s3 = ((R - rbar[:, None]) ** 2).sum(1) / np.where(rbar > 0, rbar, np.nan)
    s6 = np.abs(R - rbar[:, None]).sum(1) / np.where(rbar > 0, rbar, np.nan)
    # Nassar & Huehn (1987): expectation and variance of S¹ and S² under the null of equal ranking
    e1 = (A ** 2 - 1) / (3 * A)
    v1 = (A ** 2 - 1) * ((A ** 2 - 4) * (M + 3) + 30) / (45 * A ** 2 * M * (M - 1))
    e2 = (A ** 2 - 1) / 12
    v2 = (A ** 2 - 1) * (2 * (A ** 2 - 4) * (M - 1) + 5 * (A ** 2 - 1)) / (360 * M * (M - 1))
    z1 = (s1c - e1) ** 2 / v1
    z2 = (s2c - e2) ** 2 / v2
    mean_rank = pd.Series(-Y.mean(1), index=means.index).rank(method="min")
    s2_rank = pd.Series(s2, index=means.index).rank(method="min")
    kang = mean_rank + s2_rank
    tab = pd.DataFrame({"Genotype": means.index, "Mean": Y.mean(1), "Mean rank": rbar, "S\u00b9": s1, "S\u00b2": s2,
                        "S\u00b3": s3, "S\u2076": s6, "S\u00b9 (corr.)": s1c, "S\u00b2 (corr.)": s2c,
                        "Z\u00b9": z1, "Z\u00b2": z2, "Kang rank-sum": kang.to_numpy()})
    tab["Rank (S\u00b9)"] = tab["S\u00b9"].rank(method="min").astype(int)
    tab["Rank (Kang)"] = _rank_int(tab["Kang rank-sum"], method="min")
    sz1, sz2 = float(z1.sum()), float(z2.sum())
    chi_ind = float(stats.chi2.ppf(1 - 0.05 / A, 1))
    return {"table": tab.reset_index(drop=True),
            "tests": pd.DataFrame([{"Statistic": "\u03a3 Z\u00b9", "Value": sz1, "df": A, "p-value": float(stats.chi2.sf(sz1, A))},
                                   {"Statistic": "\u03a3 Z\u00b2", "Value": sz2, "df": A, "p-value": float(stats.chi2.sf(sz2, A))}]),
            "expected": {"E(S1)": e1, "V(S1)": v1, "E(S2)": e2, "V(S2)": v2, "chi2 individual (5%/k)": chi_ind,
                         "chi2 sum (5%)": float(stats.chi2.ppf(0.95, A))},
            "ranks": pd.DataFrame(R, index=means.index, columns=means.columns)}


# --------------------------------------------------------------------------------------------- summary
def consensus(*tables) -> pd.DataFrame:
    """Combine the genotype rankings of several stability measures into one table with a mean rank."""
    out = None
    for t, cols in tables:
        sub = t.set_index("Genotype")[cols]
        out = sub if out is None else out.join(sub, how="outer")
    ranks = out.rank()
    out["Mean rank"] = ranks.mean(1)
    return out.sort_values("Mean rank").reset_index()
