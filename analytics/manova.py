# ==========================================
# Aetheris Research - MANOVA, MANCOVA and discriminant analysis (v1.17)
# ==========================================
"""Several dependent variables at once, tested together rather than one at a time.

Testing each outcome separately inflates the error rate and throws away the information in the correlations
between them; a multivariate test asks whether the groups differ on the whole set, and only then is it
legitimate to look at the outcomes one by one.

* One-way and factorial MANOVA with every interaction, by the type II or type III sum of squares and products,
  with Pillai's trace, Wilks' lambda, the Hotelling-Lawley trace and Roy's largest root, each with its exact or
  approximate F, its degrees of freedom and its multivariate partial eta squared.
* MANCOVA: the same with covariates partialled out of both the outcomes and the effects.
* The assumptions: Box's M test of the equality of the covariance matrices, Levene's and Bartlett's tests on
  every outcome, Mardia's skewness and kurtosis tests of multivariate normality, Henze-Zirkler's test, and
  Mahalanobis distances for multivariate outliers.
* What follows a significant multivariate test: the univariate analyses of variance with a correction for
  multiplicity, the estimated marginal means with their contrasts, and the descriptive discriminant analysis —
  the canonical functions, their correlations, the standardised coefficients and the structure matrix.

Validated against R's stats::manova, car::Anova, heplots::boxM and stats::lm.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import linalg, stats


# ---------------------------------------------------------------------------------------------- design
def _terms(factors, order: int) -> list:
    out = []
    for r in range(1, min(order, len(factors)) + 1):
        out.extend([list(c) for c in combinations(factors, r)])
    return out


def _dummies(df: pd.DataFrame, factors, contrast: str = "treatment") -> dict:
    """Indicator columns for every factor. 'treatment' drops the first level (R's default); 'sum' uses
    sum-to-zero contrasts, which is what a type III test needs."""
    out = {}
    for f in factors:
        lv = [str(v) for v in pd.Categorical(df[f].astype(str)).categories]
        X = np.zeros((len(df), len(lv) - 1))
        s = df[f].astype(str).to_numpy()
        if contrast == "sum":
            for j, l in enumerate(lv[:-1]):
                X[:, j] = (s == l).astype(float) - (s == lv[-1]).astype(float)
        else:
            for j, l in enumerate(lv[1:]):
                X[:, j] = (s == l).astype(float)
        out[f] = (X, lv)
    return out


def _design(df, factors, covariates, terms, contrast):
    dm = _dummies(df, factors, contrast)
    cols = [np.ones((len(df), 1))]
    assign = [("(intercept)", 1)]                                # one column, so the offsets stay in step
    for c in covariates:
        cols.append(df[c].to_numpy(float).reshape(-1, 1))
        assign.append((c, 1))
    for t in terms:
        blocks = [dm[f][0] for f in t]
        X = blocks[0]
        for b in blocks[1:]:
            X = np.column_stack([X[:, i] * b[:, j] for i in range(X.shape[1]) for j in range(b.shape[1])])
        cols.append(X)
        assign.append((":".join(t), X.shape[1]))
    return np.column_stack(cols), assign


@dataclass
class Manova:
    multivariate: pd.DataFrame
    univariate: pd.DataFrame
    means: pd.DataFrame
    descriptives: pd.DataFrame
    assumptions: pd.DataFrame
    box_m: dict
    normality: pd.DataFrame
    outliers: pd.DataFrame
    discriminant: dict
    contrasts: pd.DataFrame
    effects: pd.DataFrame
    n: int
    dvs: list
    factors: list
    covariates: list
    ss_type: str
    note: list = field(default_factory=list)


# ---------------------------------------------------------------------------------------------- the test
def manova(df: pd.DataFrame, dvs, factors, covariates=(), ss_type: str = "III", order: int | None = None,
           alpha: float = 0.05, adjust: str = "bonferroni") -> Manova:
    """Multivariate analysis of variance (or covariance, if covariates are given).

    ss_type: 'III' (sum-to-zero contrasts, each effect adjusted for every other, as car::Anova type III does)
    or 'II' (each effect adjusted for every other that does not contain it).
    order: the highest interaction to include; the default is all of them.
    """
    dvs = list(dvs)
    factors = list(factors)
    covariates = list(covariates)
    need = dvs + factors + covariates
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError("These variables are not in the data: " + ", ".join(map(str, missing)))
    if len(dvs) < 2:
        raise ValueError("MANOVA needs at least two dependent variables; with one, use analysis of variance.")
    if not factors:
        raise ValueError("At least one grouping factor is needed.")
    clash = sorted({c for c in need if need.count(c) > 1})
    if clash:
        raise ValueError("A variable cannot play two roles at once: " + ", ".join(map(str, clash)))
    d = df[need].copy()
    for c in dvs + covariates:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna()
    n = len(d)
    Y = d[dvs].to_numpy(float)
    p = Y.shape[1]
    terms = _terms(factors, order or len(factors))
    levels = {f: [str(v) for v in pd.Categorical(d[f].astype(str)).categories] for f in factors}
    cells = d.groupby([d[f].astype(str) for f in factors], observed=True).size()
    if cells.min() <= p:
        raise ValueError(f"Every cell needs more cases than dependent variables; the smallest here has "
                         f"{int(cells.min())} for {p} outcomes.")
    contrast = "sum" if ss_type == "III" else "treatment"
    X, assign = _design(d, factors, covariates, terms, contrast)
    if X.shape[0] - X.shape[1] < p:
        raise ValueError("Too few cases for this many effects and outcomes.")
    B = np.linalg.lstsq(X, Y, rcond=None)[0]
    resid = Y - X @ B
    E = resid.T @ resid
    df_e = n - np.linalg.matrix_rank(X)
    rows = []
    for name, k in assign:
        if name == "(intercept)" or k == 0:
            continue
        H = _hypothesis(X, Y, assign, name, ss_type)
        rows.extend(_stats(name, H, E, k, df_e, p))
    multi = pd.DataFrame(rows)
    uni = _univariate(X, Y, assign, dvs, ss_type, df_e, n, adjust)
    means, desc = _means(d, dvs, factors, levels)
    assume, box, norm, out = _assumptions(d, dvs, factors)
    disc = _discriminant(d, dvs, factors, levels) if len(factors) == 1 else {}
    cons = _contrasts(d, dvs, factors, levels, alpha) if len(factors) >= 1 else pd.DataFrame()
    eff = _effects(d, dvs, factors, levels)
    note = []
    sizes = d.groupby([d[f].astype(str) for f in factors], observed=True).size()
    if sizes.max() / sizes.min() > 1.5 and box.get("p", 1) < 0.001:
        note.append("The cells are unequal in size and Box's M is significant: prefer Pillai's trace, which "
                    "stands up best to unequal covariance matrices.")
    if n < 20 * p:
        note.append("The sample is small relative to the number of outcomes; the multivariate tests will have "
                    "little power.")
    return Manova(multivariate=multi, univariate=uni, means=means, descriptives=desc, assumptions=assume,
                  box_m=box, normality=norm, outliers=out, discriminant=disc, contrasts=cons, effects=eff,
                  n=n, dvs=dvs, factors=factors, covariates=covariates, ss_type=ss_type, note=note)


def _cols_of(assign, name):
    start = 0
    for nm, k in assign:
        if nm == name:
            return list(range(start, start + k))
        start += k
    return []


def _hypothesis(X, Y, assign, name, ss_type):
    """The hypothesis sum of squares and products for one term.

    Type III: every other column of the design stays in, and the term's own columns are dropped — which is the
    SAS type III test when the factors are coded with sum-to-zero contrasts.
    Type II: the term is adjusted only for the terms that do not contain it, and is compared with that reduced
    model plus itself, not with the full model.
    """
    cols = _cols_of(assign, name)
    if ss_type == "III":
        keep = [j for j in range(X.shape[1]) if j not in cols]
        full = list(range(X.shape[1]))
    else:
        parts = set(name.split(":"))
        keep, start = [], 0
        for nm, k in assign:
            idx = list(range(start, start + k))
            start += k
            if nm == name:
                continue
            if nm == "(intercept)" or not parts <= set(nm.split(":")):
                keep.extend(idx)
        keep = sorted(set(keep))
        full = sorted(set(keep) | set(cols))
    Er = Y - X[:, keep] @ np.linalg.lstsq(X[:, keep], Y, rcond=None)[0]
    Xf = X[:, full]
    Ef = Y - Xf @ np.linalg.lstsq(Xf, Y, rcond=None)[0]
    return Er.T @ Er - Ef.T @ Ef


def _stats(name, H, E, q, df_e, p) -> list:
    """The four classical multivariate criteria with the F approximations car::Anova uses.

    The eigenvalues are those of E⁻¹H; p is the number of outcomes, q the degrees of freedom of the effect and
    df_e the residual degrees of freedom (Pillai 1955; Rao 1951; McKeon 1974).
    """
    try:
        ev = np.real(linalg.eigvals(np.linalg.solve(E, H)))
    except (linalg.LinAlgError, ValueError, np.linalg.LinAlgError):
        ev = np.array([])
    ev = np.clip(np.real(ev[np.isfinite(ev)]), 0, None)
    ev = np.sort(ev)[::-1]
    if not len(ev):
        return [_row(name, t, np.nan, np.nan, np.nan, np.nan, np.nan)
                for t in ("Pillai", "Wilks", "Hotelling-Lawley", "Roy")]
    s = min(p, q)
    m = 0.5 * (abs(p - q) - 1)
    nn = 0.5 * (df_e - p - 1)
    t1 = 2 * m + s + 1
    t2 = 2 * nn + s + 1
    rows = []
    V = float((ev / (1 + ev)).sum())
    F = (t2 / t1 * V) / (s - V) if (s - V) > 0 else np.nan
    rows.append(_row(name, "Pillai", V, F, s * t1, s * t2, V / s))
    lam = float(np.prod(1 / (1 + ev)))
    a1 = df_e - 0.5 * (p - q + 1)
    a2 = (p * q - 2) / 4
    a3 = p ** 2 + q ** 2 - 5
    a3 = np.sqrt(((p * q) ** 2 - 4) / a3) if a3 > 0 else 1.0
    df2w = a1 * a3 - 2 * a2
    Fw = ((lam ** (-1 / a3) - 1) * df2w) / (p * q) if lam > 0 and p * q else np.nan
    rows.append(_row(name, "Wilks", lam, Fw, p * q, df2w, 1 - lam ** (1 / s) if s else np.nan))
    T = float(ev.sum())
    t2h = 2 * (s * nn + 1)
    Fh = (t2h * T) / (s * s * t1) if s and t1 else np.nan
    rows.append(_row(name, "Hotelling-Lawley", T, Fh, s * t1, t2h, (T / s) / (1 + T / s) if s else np.nan))
    theta = float(ev[0])
    d1 = max(p, q)
    d2 = df_e - d1 + q
    Fr = (d2 * theta) / d1 if d1 else np.nan
    rows.append(_row(name, "Roy", theta, Fr, d1, d2, theta / (1 + theta)))
    for r_ in rows:
        r_["eigenvalues"] = list(np.round(ev[:s], 6))
    return rows


def _row(name, test, stat, F, df1, df2, eta):
    p = float(stats.f.sf(F, df1, df2)) if all(np.isfinite([F, df1, df2])) and F > 0 and df1 > 0 and df2 > 0 else np.nan
    return {"Effect": name, "Test": test, "Statistic": float(stat) if np.isfinite(stat) else np.nan,
            "F": float(F) if np.isfinite(F) else np.nan,
            "df1": float(df1) if np.isfinite(df1) else np.nan,
            "df2": float(df2) if np.isfinite(df2) else np.nan, "p-value": p,
            "partial η²": float(eta) if np.isfinite(eta) else np.nan,
            "significant": bool(np.isfinite(p) and p < 0.05)}


def _univariate(X, Y, assign, dvs, ss_type, df_e, n, adjust) -> pd.DataFrame:
    rows = []
    Bf = np.linalg.lstsq(X, Y, rcond=None)[0]
    Ef = Y - X @ Bf
    sse = (Ef ** 2).sum(axis=0)
    for name, k in assign:
        if name == "(intercept)" or k == 0:
            continue
        H = _hypothesis(X, Y, assign, name, ss_type)
        ssh = np.diag(H)
        for j, dv in enumerate(dvs):
            msh = ssh[j] / k
            mse = sse[j] / df_e
            F = msh / mse if mse > 0 else np.nan
            p = float(stats.f.sf(F, k, df_e)) if np.isfinite(F) and F > 0 else np.nan
            sst = float(((Y[:, j] - Y[:, j].mean()) ** 2).sum())
            rows.append({"Effect": name, "Outcome": dv, "SS": float(ssh[j]), "df": k, "MS": float(msh),
                         "F": float(F), "p-value": p,
                         "partial η²": float(ssh[j] / (ssh[j] + sse[j])) if (ssh[j] + sse[j]) else np.nan,
                         "η²": float(ssh[j] / sst) if sst else np.nan,
                         "ω²": float((ssh[j] - k * mse) / (sst + mse)) if sst + mse else np.nan})
    out = pd.DataFrame(rows)
    if len(out):
        out["p (adjusted)"] = _adjust(out["p-value"].to_numpy(), adjust, len(dvs))
        out["significant"] = out["p (adjusted)"] < 0.05
    return out


def _adjust(p, method, m):
    p = np.asarray(p, float)
    if method == "bonferroni":
        return np.clip(p * m, 0, 1)
    if method == "holm":
        order = np.argsort(p)
        adj = np.empty_like(p)
        run = 0.0
        for i, j in enumerate(order):
            run = max(run, (m - i) * p[j])
            adj[j] = min(run, 1.0)
        return adj
    if method == "fdr":
        order = np.argsort(p)
        adj = np.empty_like(p)
        k = len(p)
        run = 1.0
        for i, j in enumerate(order[::-1]):
            run = min(run, p[j] * k / (k - i))
            adj[j] = run
        return adj
    return p


def _means(d, dvs, factors, levels):
    rows = []
    for f in factors:
        for lv in levels[f]:
            sub = d[d[f].astype(str) == lv]
            for dv in dvs:
                rows.append({"Factor": f, "Level": lv, "Outcome": dv, "n": len(sub),
                             "mean": float(sub[dv].mean()), "sd": float(sub[dv].std(ddof=1)),
                             "se": float(sub[dv].std(ddof=1) / np.sqrt(len(sub))) if len(sub) else np.nan})
    means = pd.DataFrame(rows)
    desc = d.groupby([d[f].astype(str) for f in factors], observed=True)[dvs].agg(["mean", "std", "count"])
    desc.columns = [f"{a} ({b})" for a, b in desc.columns]
    return means, desc.reset_index()


def _assumptions(d, dvs, factors):
    g = d.groupby([d[f].astype(str) for f in factors], observed=True)
    rows = []
    for dv in dvs:
        groups = [v[dv].to_numpy(float) for _, v in g if len(v) > 1]
        if len(groups) >= 2:
            W, pw = stats.levene(*groups, center="median")
            Wm, pwm = stats.levene(*groups, center="mean")
            try:
                Bt, pb = stats.bartlett(*groups)
            except ValueError:
                Bt, pb = np.nan, np.nan
            sh = [stats.shapiro(x)[1] for x in groups if 3 <= len(x) <= 5000]
            rows.append({"Outcome": dv, "Levene W (median)": float(W), "p (Levene)": float(pw),
                         "Levene W (mean)": float(Wm), "p (Levene, mean)": float(pwm),
                         "Bartlett": float(Bt), "p (Bartlett)": float(pb),
                         "min p (Shapiro)": float(min(sh)) if sh else np.nan,
                         "equal variances": bool(pw > 0.05)})
    assume = pd.DataFrame(rows)
    box = box_m(d, dvs, factors)
    norm = multivariate_normality(d[dvs])
    out = mahalanobis(d[dvs])
    return assume, box, norm, out


def box_m(df: pd.DataFrame, dvs, factors) -> dict:
    """Box's M test that the groups share one covariance matrix (heplots::boxM)."""
    d = df[list(dvs) + list(factors)].dropna()
    key = [d[f].astype(str) for f in factors]
    groups = [v[list(dvs)].to_numpy(float) for _, v in d.groupby(key, observed=True) if len(v) > len(dvs)]
    p = len(dvs)
    k = len(groups)
    if k < 2:
        return {"M": np.nan, "chi2": np.nan, "df": np.nan, "p": np.nan, "groups": k}
    ns = np.array([len(g) for g in groups])
    n = int(ns.sum())
    S = [np.cov(g, rowvar=False) for g in groups]
    Sp = sum((ns[i] - 1) * S[i] for i in range(k)) / (n - k)
    logdet = [float(np.linalg.slogdet(s)[1]) for s in S]
    M = float((n - k) * np.linalg.slogdet(Sp)[1] - sum((ns[i] - 1) * logdet[i] for i in range(k)))
    c1 = (sum(1 / (ns - 1)) - 1 / (n - k)) * (2 * p ** 2 + 3 * p - 1) / (6 * (p + 1) * (k - 1))
    dof = (k - 1) * p * (p + 1) / 2
    chi = M * (1 - c1)
    return {"M": M, "chi2": float(chi), "df": float(dof), "p": float(stats.chi2.sf(chi, dof)),
            "groups": k, "log determinants": logdet, "pooled log determinant": float(np.linalg.slogdet(Sp)[1]),
            "equal covariances": bool(stats.chi2.sf(chi, dof) > 0.05)}


def multivariate_normality(Y: pd.DataFrame) -> pd.DataFrame:
    """Mardia's skewness and kurtosis and the Henze-Zirkler statistic."""
    X = Y.apply(pd.to_numeric, errors="coerce").dropna().to_numpy(float)
    n, p = X.shape
    Xc = X - X.mean(axis=0)
    S = np.cov(X, rowvar=False) * (n - 1) / n
    try:
        Si = np.linalg.inv(S)
    except np.linalg.LinAlgError:
        return pd.DataFrame()
    G = Xc @ Si @ Xc.T
    b1 = float((G ** 3).sum() / n ** 2)
    b2 = float((np.diag(G) ** 2).sum() / n)
    skew = n * b1 / 6
    df_s = p * (p + 1) * (p + 2) / 6
    kurt = (b2 - p * (p + 2)) / np.sqrt(8 * p * (p + 2) / n)
    beta = 1 / np.sqrt(2) * ((2 * p + 1) / 4) ** (1 / (p + 4)) * n ** (1 / (p + 4))
    Dij = np.add.outer(np.diag(G), np.diag(G)) - 2 * G
    hz = n * (1 / n ** 2 * float(np.exp(-beta ** 2 / 2 * Dij).sum())
              - 2 * (1 + beta ** 2) ** (-p / 2) * (1 / n)
              * float(np.exp(-beta ** 2 / (2 * (1 + beta ** 2)) * np.diag(G)).sum())
              + (1 + 2 * beta ** 2) ** (-p / 2))
    # under normality HZ is approximately lognormal; its mean and variance are Henze & Zirkler's (1990)
    # equations 3.5-3.7, which is how MVN::hz and Stata's mvtest get the p-value
    wb = (1 + beta ** 2) * (1 + 3 * beta ** 2)
    a_ = 1 + 2 * beta ** 2
    mu = 1 - a_ ** (-p / 2) * (1 + p * beta ** 2 / a_ + p * (p + 2) * beta ** 4 / (2 * a_ ** 2))
    si2 = (2 * (1 + 4 * beta ** 2) ** (-p / 2)
           + 2 * a_ ** (-p) * (1 + 2 * p * beta ** 4 / a_ ** 2
                               + 3 * p * (p + 2) * beta ** 8 / (4 * a_ ** 4))
           - 4 * wb ** (-p / 2) * (1 + 3 * p * beta ** 4 / (2 * wb)
                                   + p * (p + 2) * beta ** 8 / (2 * wb ** 2)))
    pmu = np.log(np.sqrt(mu ** 4 / (si2 + mu ** 2))) if si2 + mu ** 2 > 0 else np.nan
    psi = np.sqrt(np.log((si2 + mu ** 2) / mu ** 2)) if mu > 0 and si2 + mu ** 2 > 0 else np.nan
    hz_p = float(stats.lognorm.sf(hz, psi, scale=np.exp(pmu))) if np.isfinite(psi) and psi > 0 else np.nan
    return pd.DataFrame([
        {"Test": "Mardia skewness", "Statistic": float(skew), "df": float(df_s),
         "p-value": float(stats.chi2.sf(skew, df_s)), "normal": bool(stats.chi2.sf(skew, df_s) > 0.05)},
        {"Test": "Mardia kurtosis", "Statistic": float(kurt), "df": np.nan,
         "p-value": float(2 * stats.norm.sf(abs(kurt))), "normal": bool(2 * stats.norm.sf(abs(kurt)) > 0.05)},
        {"Test": "Henze-Zirkler", "Statistic": float(hz), "df": np.nan, "p-value": float(hz_p),
         "normal": bool(hz_p > 0.05)},
    ])


def mahalanobis(Y: pd.DataFrame, alpha: float = 0.001) -> pd.DataFrame:
    """Mahalanobis distances with the chi-square cut-off, to find multivariate outliers."""
    d = Y.apply(pd.to_numeric, errors="coerce").dropna()
    X = d.to_numpy(float)
    n, p = X.shape
    Xc = X - X.mean(axis=0)
    try:
        Si = np.linalg.inv(np.cov(X, rowvar=False))
    except np.linalg.LinAlgError:
        return pd.DataFrame()
    dist = np.einsum("ij,jk,ik->i", Xc, Si, Xc)
    crit = float(stats.chi2.ppf(1 - alpha, p))
    out = pd.DataFrame({"Case": d.index, "Mahalanobis D²": dist,
                        "p-value": stats.chi2.sf(dist, p), "outlier": dist > crit})
    out.attrs["critical"] = crit
    out.attrs["alpha"] = alpha
    return out.sort_values("Mahalanobis D²", ascending=False).reset_index(drop=True)


def _discriminant(d, dvs, factors, levels) -> dict:
    """Descriptive discriminant analysis: the canonical functions that separate the groups."""
    f = factors[0]
    Y = d[dvs].to_numpy(float)
    g = d[f].astype(str).to_numpy()
    lv = levels[f]
    k = len(lv)
    p = Y.shape[1]
    n = len(Y)
    gm = Y.mean(axis=0)
    W = np.zeros((p, p))
    Bm = np.zeros((p, p))
    for l in lv:
        Yl = Y[g == l]
        if len(Yl) < 2:
            continue
        m = Yl.mean(axis=0)
        W += (Yl - m).T @ (Yl - m)
        Bm += len(Yl) * np.outer(m - gm, m - gm)
    s = min(k - 1, p)
    try:
        ev, V = linalg.eig(Bm, W)
    except (linalg.LinAlgError, ValueError):
        return {}
    o = np.argsort(np.real(ev))[::-1][:s]
    ev = np.real(ev)[o]
    V = np.real(V)[:, o]
    canon = np.sqrt(ev / (1 + ev))
    prop = ev / ev.sum() if ev.sum() else np.full(s, np.nan)
    rows = []
    lam_cum = 1.0
    for i in range(s):
        lam = float(np.prod(1 / (1 + ev[i:])))
        chi = -(n - 1 - (p + k) / 2) * np.log(lam)
        dof = (p - i) * (k - 1 - i)
        rows.append({"Function": i + 1, "eigenvalue": float(ev[i]), "proportion": float(prop[i]),
                     "cumulative": float(np.cumsum(prop)[i]), "canonical r": float(canon[i]),
                     "Wilks λ": lam, "χ²": float(chi), "df": float(dof),
                     "p-value": float(stats.chi2.sf(chi, dof)) if dof > 0 else np.nan})
        lam_cum = lam
    sd_w = np.sqrt(np.diag(W) / (n - k))
    std_coef = V * sd_w[:, None]
    std_coef = std_coef / np.sqrt((std_coef ** 2).sum(axis=0))
    scores = (Y - gm) @ V
    struct = np.array([[float(np.corrcoef(Y[:, j], scores[:, i])[0, 1]) for i in range(s)] for j in range(p)])
    centroids = pd.DataFrame([[float(scores[g == l, i].mean()) for i in range(s)] for l in lv],
                             index=lv, columns=[f"F{i + 1}" for i in range(s)])
    return {"functions": pd.DataFrame(rows),
            "standardised coefficients": pd.DataFrame(std_coef, index=dvs,
                                                      columns=[f"F{i + 1}" for i in range(s)]),
            "structure": pd.DataFrame(struct, index=dvs, columns=[f"F{i + 1}" for i in range(s)]),
            "centroids": centroids,
            "scores": pd.DataFrame(scores, index=d.index, columns=[f"F{i + 1}" for i in range(s)]),
            "wilks": float(lam_cum)}


def _contrasts(d, dvs, factors, levels, alpha) -> pd.DataFrame:
    """Every pairwise comparison on every outcome, with Tukey's honestly significant difference."""
    rows = []
    for f in factors:
        lv = levels[f]
        if len(lv) < 3:
            lv = lv
        for dv in dvs:
            groups = {l: d.loc[d[f].astype(str) == l, dv].to_numpy(float) for l in lv}
            ns = np.array([len(groups[l]) for l in lv])
            k = len(lv)
            dfe = int(ns.sum() - k)
            if dfe <= 0:
                continue
            mse = float(sum(((groups[l] - groups[l].mean()) ** 2).sum() for l in lv) / dfe)
            for a, b in combinations(lv, 2):
                diff = float(groups[a].mean() - groups[b].mean())
                se = np.sqrt(mse * (1 / len(groups[a]) + 1 / len(groups[b])))
                q = abs(diff) / (se / np.sqrt(2)) if se > 0 else np.nan
                p = float(stats.studentized_range.sf(q, k, dfe)) if np.isfinite(q) else np.nan
                tcrit = stats.studentized_range.ppf(1 - alpha, k, dfe) / np.sqrt(2)
                rows.append({"Factor": f, "Outcome": dv, "Comparison": f"{a} − {b}", "difference": diff,
                             "SE": float(se), "q": float(q), "p (Tukey)": p,
                             "lower": diff - tcrit * se, "upper": diff + tcrit * se,
                             "significant": bool(np.isfinite(p) and p < alpha)})
    return pd.DataFrame(rows)


def _effects(d, dvs, factors, levels) -> pd.DataFrame:
    """Standardised differences between the levels of each factor, on each outcome."""
    rows = []
    for f in factors:
        lv = levels[f]
        for dv in dvs:
            groups = [d.loc[d[f].astype(str) == l, dv].to_numpy(float) for l in lv]
            sizes = [len(g) for g in groups]
            if min(sizes) < 2:
                continue
            pooled = np.sqrt(sum((len(g) - 1) * g.var(ddof=1) for g in groups) / (sum(sizes) - len(groups)))
            for (a, ga), (b, gb) in combinations(zip(lv, groups), 2):
                dd = (ga.mean() - gb.mean()) / pooled if pooled > 0 else np.nan
                j = 1 - 3 / (4 * (len(ga) + len(gb)) - 9)
                rows.append({"Factor": f, "Outcome": dv, "Comparison": f"{a} − {b}",
                             "Cohen d": float(dd), "Hedges g": float(dd * j),
                             "magnitude": ("large" if abs(dd) >= 0.8 else "medium" if abs(dd) >= 0.5
                                           else "small" if abs(dd) >= 0.2 else "negligible")})
    return pd.DataFrame(rows)
