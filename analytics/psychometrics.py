# ==========================================
# Aetheris Research - Reliability, agreement and validity of scales (v1.16)
# ==========================================
"""The psychometric evidence a questionnaire or test needs: how consistently it measures, how well the judges agree,
and what the scores actually measure.

* Reliability: Cronbach's α with the alpha-if-item-deleted table and Feldt's confidence interval, the standardized α,
  Guttman's λ1–λ6, split-half reliability (Spearman-Brown corrected, maximum λ4 and minimum β), McDonald's ω from a
  single-factor solution, KR-20 and KR-21 for right/wrong items, test-retest, the intraclass correlation in its six
  forms (Shrout & Fleisch 1979), and the standard error of measurement with the minimal detectable change.
* Agreement between judges: percent agreement, Cohen's κ (unweighted, linear and quadratic weights), Fleiss' κ,
  Krippendorff's α (nominal, ordinal, interval, ratio) and Kendall's coefficient of concordance W.
* Content validity: Lawshe's content validity ratio with the exact binomial critical values of Ayre & Scally (2014),
  the item- and scale-level content validity indices with the modified kappa, and Aiken's V with its interval.
* Construct validity: corrected item-total and item-dimension correlations, the extreme-groups (27%) discrimination
  test, and the convergent / discriminant evidence of average variance extracted, composite reliability, the
  Fornell-Larcker criterion and the HTMT ratio.
* Criterion validity: concurrent and predictive correlations with the correction for attenuation.

Validated against the R packages psych, irr and lavaan.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import comb

# ---------------------------------------------------------------------------------------------- helpers
def _numeric(df: pd.DataFrame, cols=None, listwise: bool = True) -> pd.DataFrame:
    d = df[list(cols)] if cols is not None else df
    d = d.apply(pd.to_numeric, errors="coerce")
    return d.dropna() if listwise else d


def _cov_corr(d: pd.DataFrame, use: str = "complete"):
    """Covariance and correlation matrices as writable float arrays (pandas 3 returns read-only views)."""
    if use == "pairwise":
        C, R = d.cov(min_periods=2), d.corr(min_periods=2)
    else:
        dd = d.dropna()
        C, R = dd.cov(), dd.corr()
    return np.array(C.to_numpy(float), copy=True), np.array(R.to_numpy(float), copy=True)


def smc(R: np.ndarray) -> np.ndarray:
    """Squared multiple correlation of each variable with all the others (psych::smc)."""
    try:
        with np.errstate(divide="ignore", invalid="ignore"):
            dg = np.diag(np.linalg.pinv(R))
            out = np.where(np.abs(dg) > 1e-12, 1 - 1 / np.where(np.abs(dg) > 1e-12, dg, 1.0), 1.0)
        return np.clip(np.nan_to_num(out, nan=1.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    except np.linalg.LinAlgError:
        return np.zeros(len(R))


def _reverse(d: pd.DataFrame, items, scale_min=None, scale_max=None) -> pd.DataFrame:
    out = d.copy()
    lo = scale_min if scale_min is not None else float(np.nanmin(d.to_numpy(float)))
    hi = scale_max if scale_max is not None else float(np.nanmax(d.to_numpy(float)))
    for c in items:
        if c in out:
            out[c] = lo + hi - out[c]
    return out


def reverse_items(df: pd.DataFrame, items, scale_min=None, scale_max=None) -> pd.DataFrame:
    """Recode reverse-worded items as (min + max) − x."""
    return _reverse(df, items, scale_min, scale_max)


def suggest_reversals(df: pd.DataFrame, cols=None) -> list:
    """Items correlating negatively with the first principal component are probably reverse-worded."""
    d = _numeric(df, cols)
    R = d.corr().to_numpy(float)
    w, v = np.linalg.eigh(R)
    pc1 = v[:, int(np.argmax(w))]
    if pc1.sum() < 0:
        pc1 = -pc1
    return [c for c, l in zip(d.columns, pc1) if l < 0]


# ---------------------------------------------------------------------------------------------- Cronbach's alpha
@dataclass
class Alpha:
    total: pd.DataFrame
    drop: pd.DataFrame
    items: pd.DataFrame
    n: int
    k: int
    ci: tuple
    scores: pd.Series
    note: list = field(default_factory=list)


def _alpha_core(C: np.ndarray, R: np.ndarray) -> dict:
    """psych::alpha's internal alpha.1 — the same quantities, formula for formula."""
    n = C.shape[0]
    trC, sumC, sumR = float(np.trace(C)), float(C.sum()), float(R.sum())
    raw = (1 - trC / sumC) * (n / (n - 1))
    std = (1 - n / sumR) * (n / (n - 1))
    s = smc(R)
    g6 = 1 - (n - float(s.sum())) / sumR
    av_r = (sumR - n) / (n * (n - 1))
    off = R[np.tril_indices(n, -1)]
    sn = n * av_r / (1 - av_r) if av_r != 1 else np.inf
    Q = (2 * n ** 2 / ((n - 1) ** 2 * sumC ** 3)) * (sumC * (float(np.trace(C @ C)) + trC ** 2) - 2 * (trC * float((C @ C).sum())))
    return {"raw_alpha": raw, "std.alpha": std, "G6(smc)": g6, "average_r": av_r, "S/N": sn, "Q": Q,
            "var.r": float(np.var(off, ddof=1)), "median_r": float(np.median(off))}


def alpha_ci(alpha: float, n_obs: int, k: int, p: float = 0.05) -> tuple:
    """Feldt's confidence interval for coefficient alpha (psych::alpha.ci)."""
    hi = 1 - (1 - alpha) * stats.f.ppf(p / 2, n_obs - 1, (n_obs - 1) * (k - 1))
    lo = 1 - (1 - alpha) * stats.f.ppf(1 - p / 2, n_obs - 1, (n_obs - 1) * (k - 1))
    return float(lo), float(hi)


def cronbach(df: pd.DataFrame, cols=None, use: str = "complete", p: float = 0.05) -> Alpha:
    """Cronbach's α with the standardized α, Guttman's λ6, the alpha-if-deleted table and item statistics."""
    d = _numeric(df, cols, listwise=(use == "complete"))
    if d.shape[1] < 2:
        raise ValueError("Reliability needs at least two items.")
    C, R = _cov_corr(d, use)
    tot = _alpha_core(C, R)
    n_obs = int(d.dropna().shape[0])
    ase = float(np.sqrt(tot["Q"] / n_obs)) if n_obs else np.nan
    total = pd.DataFrame([{"raw_alpha": tot["raw_alpha"], "std.alpha": tot["std.alpha"], "G6(smc)": tot["G6(smc)"],
                           "average_r": tot["average_r"], "S/N": tot["S/N"], "ase": ase,
                           "mean": float(d.sum(axis=1).mean() / d.shape[1]), "sd": float((d.sum(axis=1) / d.shape[1]).std(ddof=1)),
                           "median_r": tot["median_r"]}])
    rows = []
    cols_ = list(d.columns)
    for i, c in enumerate(cols_):
        keep = [j for j in range(len(cols_)) if j != i]
        sub = _alpha_core(C[np.ix_(keep, keep)], R[np.ix_(keep, keep)]) if len(keep) >= 2 else None
        rows.append({"Item": c, **({"raw_alpha": sub["raw_alpha"], "std.alpha": sub["std.alpha"], "G6(smc)": sub["G6(smc)"],
                                    "average_r": sub["average_r"], "S/N": sub["S/N"],
                                    "alpha se": float(np.sqrt(sub["Q"] / n_obs)), "var.r": sub["var.r"], "med.r": sub["median_r"]}
                                   if sub else {})})
    drop = pd.DataFrame(rows)
    items = item_statistics(d, use)
    ci = alpha_ci(tot["raw_alpha"], n_obs, d.shape[1], p)
    note = []
    rev = suggest_reversals(d)
    if rev:
        note.append("reverse: " + ", ".join(map(str, rev)))
    return Alpha(total, drop, items, n_obs, d.shape[1], ci, d.sum(axis=1), note)


def item_statistics(d: pd.DataFrame, use: str = "complete") -> pd.DataFrame:
    """Item-total statistics: raw and standardized item-total r, the corrected (r.drop) and the item-whole r.cor."""
    d = _numeric(d, listwise=(use == "complete"))
    C, R = _cov_corr(d, use)
    tot = d.sum(axis=1)
    z = (d - d.mean()) / d.std(ddof=1)
    ztot = z.sum(axis=1)
    rows = []
    RC = np.array(R, copy=True)
    np.fill_diagonal(RC, smc(R))
    denom = float(RC.sum())
    rc = RC.sum(axis=0) / np.sqrt(denom) if denom > 0 else np.full(RC.shape[0], np.nan)
    tot_alpha = _alpha_core(C, R)
    for i, c in enumerate(d.columns):
        rest = tot - d[c]
        zrest = ztot - z[c]
        raw_r = float(d[c].corr(tot))
        std_r = float(z[c].corr(ztot))
        r_drop = float(d[c].corr(rest))
        rows.append({"Item": c, "n": int(d[c].notna().sum()), "raw.r": raw_r, "std.r": std_r, "r.cor": float(rc[i]),
                     "r.drop": r_drop, "mean": float(d[c].mean()), "sd": float(d[c].std(ddof=1)),
                     "r.corrected.std": float(zrest.corr(z[c]))})
    out = pd.DataFrame(rows)
    out.attrs["alpha"] = tot_alpha["raw_alpha"]
    return out


# ---------------------------------------------------------------------------------------------- Guttman & split half
def guttman(df: pd.DataFrame, cols=None, covar: bool = False) -> pd.DataFrame:
    """Guttman's (1945) lambda 1 to 6 and the split-half family.

    Like psych::splitHalf, the lambdas are computed on the correlation matrix (standardized items) unless
    covar=True, in which case the covariance matrix is used and lambda 3 equals the raw Cronbach alpha."""
    d = _numeric(df, cols)
    Cv, R = _cov_corr(d)
    C = Cv if covar else R
    n = C.shape[0]
    trC, sumC = float(np.trace(C)), float(C.sum())
    l1 = 1 - trC / sumC
    off = C - np.diag(np.diag(C))
    l2 = l1 + np.sqrt(n / (n - 1) * float((off ** 2).sum())) / sumC
    l3 = (n / (n - 1)) * l1
    l5 = l1 + 2 * np.sqrt(float((off ** 2).sum(axis=0).max())) / sumC
    l6 = 1 - (n - float(smc(R).sum())) / float(R.sum())
    sp = split_half(d, covar=covar)
    return pd.DataFrame([{"Statistic": "Guttman λ1", "Value": l1},
                         {"Statistic": "Guttman λ2", "Value": l2},
                         {"Statistic": "Guttman λ3 (Cronbach α)", "Value": l3},
                         {"Statistic": "Guttman λ4 (maximum split half)", "Value": sp["maximum"]},
                         {"Statistic": "Guttman λ5", "Value": l5},
                         {"Statistic": "Guttman λ6 (smc)", "Value": l6},
                         {"Statistic": "Average split half", "Value": sp["average"]},
                         {"Statistic": "Minimum split half (β)", "Value": sp["minimum"]}])


def split_half(df: pd.DataFrame, cols=None, max_splits: int = 15000, seed: int = 1, covar: bool = False) -> dict:
    """Every split half (or a random sample of 15000 of them), each corrected by the Spearman-Brown formula.

    Computed on the correlation matrix by default, as psych::splitHalf does."""
    d = _numeric(df, cols)
    Cv, R = _cov_corr(d)
    C = Cv if covar else R
    k = C.shape[0]
    half = k // 2
    total = comb(k, half, exact=True)
    exhaustive = total <= max_splits
    if exhaustive:                                     # few enough items: evaluate every split
        splits = (np.array(a) for a in combinations(range(k), half))
        n_eval = int(total)
    else:                                              # otherwise a random sample of distinct splits
        rng = np.random.default_rng(seed)
        splits = (rng.permutation(k)[:half] for _ in range(max_splits))
        n_eval = int(max_splits)
    vt = float(C.sum())
    vals = np.empty(n_eval)
    mask = np.zeros(k, bool)
    for i, a in enumerate(splits):
        mask[:] = False
        mask[a] = True
        va = float(C[np.ix_(mask, mask)].sum())
        vb = float(C[np.ix_(~mask, ~mask)].sum())
        vals[i] = 2 * (1 - (va + vb) / vt)             # Guttman's split half (= Spearman-Brown corrected)
    return {"maximum": float(vals.max()), "minimum": float(vals.min()), "average": float(vals.mean()),
            "n_splits": n_eval, "exhaustive": exhaustive, "possible_splits": int(total), "values": vals}


def spearman_brown(r: float, factor: float = 2.0) -> float:
    """Reliability after lengthening a test by `factor` (or of a whole test from a half-test correlation)."""
    return float(factor * r / (1 + (factor - 1) * r))


def length_needed(r_current: float, r_target: float) -> float:
    """How many times longer the test must be to reach the target reliability."""
    if not 0 < r_current < 1 or not 0 < r_target < 1:
        return np.nan
    return float(r_target * (1 - r_current) / (r_current * (1 - r_target)))


# ---------------------------------------------------------------------------------------------- omega
def omega(df: pd.DataFrame, cols=None, method: str = "minres") -> dict:
    """McDonald's ω from a single common factor: ω = (Σλ)² / ((Σλ)² + Σθ), with the loadings from a
    minimum-residual (or principal-axis) factor solution of the correlation matrix."""
    d = _numeric(df, cols)
    R = d.corr().to_numpy(float)
    load = _one_factor(R, method)
    sl = float(load.sum())
    th = float((1 - load ** 2).sum())
    om_total = 1 - th / float(R.sum())          # McDonald's omega total, as psych::omega reports it
    om = sl ** 2 / (sl ** 2 + th)               # the model-based form (= composite reliability)
    # omega computed on the covariance matrix (raw scores), as reported for unstandardized scales
    sd = d.std(ddof=1).to_numpy(float)
    l_raw = load * sd
    om_raw = float(l_raw.sum()) ** 2 / (float(l_raw.sum()) ** 2 + float(((1 - load ** 2) * sd ** 2).sum()))
    return {"omega_total": float(om_total), "omega_model": float(om), "omega_raw": om_raw,
            "loadings": pd.Series(load, index=d.columns),
            "communality": pd.Series(load ** 2, index=d.columns), "explained": float((load ** 2).mean())}


def _one_factor(R: np.ndarray, method: str = "minres", iters: int = 200) -> np.ndarray:
    """One-factor loadings by minimum residual (least squares on the off-diagonal) or principal axis."""
    n = R.shape[0]
    h2 = smc(R)
    load = None
    for _ in range(iters):
        Rr = np.array(R, copy=True)
        np.fill_diagonal(Rr, h2)
        w, v = np.linalg.eigh(Rr)
        j = int(np.argmax(w))
        load = v[:, j] * np.sqrt(max(w[j], 0))
        if load.sum() < 0:
            load = -load
        new = np.clip(load ** 2, 0, 0.999)
        if np.max(np.abs(new - h2)) < 1e-9:
            h2 = new
            break
        h2 = new
    if method == "minres":
        from scipy import optimize

        def loss(x):
            res = R - np.outer(x, x)
            np.fill_diagonal(res, 0.0)
            return float((res ** 2).sum())
        r = optimize.minimize(loss, load, method="L-BFGS-B", bounds=[(-0.999, 0.999)] * n)
        load = r.x
        if load.sum() < 0:
            load = -load
    return load


# ---------------------------------------------------------------------------------------------- KR, SEM, retest
def kr20_21(df: pd.DataFrame, cols=None) -> dict:
    """Kuder-Richardson 20 and 21 for right/wrong (0/1) items."""
    d = _numeric(df, cols)
    vals = set(np.unique(d.to_numpy(float)))
    if not vals <= {0.0, 1.0}:
        raise ValueError("KR-20 and KR-21 need items scored 0 or 1.")
    k = d.shape[1]
    p = d.mean().to_numpy(float)
    tot = d.sum(axis=1)
    vt = float(tot.var(ddof=1))
    si = d.var(ddof=1).to_numpy(float)                  # sample item variances: KR-20 is then exactly alpha
    kr20 = (k / (k - 1)) * (1 - float(si.sum()) / vt) if vt > 0 else np.nan
    kr20_pq = (k / (k - 1)) * (1 - float((p * (1 - p)).sum()) / vt) if vt > 0 else np.nan
    m = float(tot.mean())
    kr21 = (k / (k - 1)) * (1 - m * (k - m) / (k * vt)) if vt > 0 else np.nan
    return {"KR-20": float(kr20), "KR-20 (Σpq)": float(kr20_pq), "KR-21": float(kr21), "k": k, "n": len(d),
            "difficulty": pd.Series(p, index=d.columns), "mean": m, "variance": vt,
            "sem": float(np.sqrt(vt) * np.sqrt(1 - kr20)) if np.isfinite(kr20) else np.nan}


def sem_measurement(sd: float, reliability: float, conf: float = 0.95) -> dict:
    """Standard error of measurement, its confidence band and the smallest detectable change."""
    se = float(sd * np.sqrt(max(1 - reliability, 0)))
    z = float(stats.norm.ppf(0.5 + conf / 2))
    return {"SEM": se, "confidence band (±)": z * se, "minimal detectable change": float(z * se * np.sqrt(2)),
            "confidence": conf}


def test_retest(x, y, conf: float = 0.95) -> dict:
    """Stability over time: Pearson and Spearman correlation, the paired t test and ICC(3,1)."""
    a = pd.to_numeric(pd.Series(x), errors="coerce")
    b = pd.to_numeric(pd.Series(y), errors="coerce")
    m = a.notna() & b.notna()
    a, b = a[m].to_numpy(float), b[m].to_numpy(float)
    n = len(a)
    r, p = stats.pearsonr(a, b)
    rho, prho = stats.spearmanr(a, b)
    t, pt = stats.ttest_rel(a, b)
    z = np.arctanh(r)
    se = 1 / np.sqrt(n - 3)
    zc = stats.norm.ppf(0.5 + conf / 2)
    icc = icc_table(pd.DataFrame({"t1": a, "t2": b}))
    return {"n": n, "r": float(r), "p": float(p), "CI": (float(np.tanh(z - zc * se)), float(np.tanh(z + zc * se))),
            "rho": float(rho), "p_rho": float(prho), "t": float(t), "p_t": float(pt),
            "mean difference": float(np.mean(b - a)), "ICC(3,1)": float(icc.set_index("type").loc["ICC3", "ICC"]),
            "icc": icc}


# ---------------------------------------------------------------------------------------------- ICC
def icc_table(df: pd.DataFrame, cols=None, conf: float = 0.95) -> pd.DataFrame:
    """Intraclass correlation in all six forms (Shrout & Fleiss 1979), as psych::ICC reports them."""
    d = _numeric(df, cols)
    Y = d.to_numpy(float)
    n, k = Y.shape
    if n < 2 or k < 2:
        raise ValueError("The intraclass correlation needs at least two subjects and two raters.")
    gm = Y.mean()
    msb = k * float(((Y.mean(1) - gm) ** 2).sum()) / (n - 1)                   # between subjects
    msj = n * float(((Y.mean(0) - gm) ** 2).sum()) / (k - 1)                   # between raters
    resid = Y - Y.mean(1, keepdims=True) - Y.mean(0, keepdims=True) + gm
    mse = float((resid ** 2).sum()) / ((n - 1) * (k - 1))                      # subject x rater
    msw = (float(((Y - Y.mean(1, keepdims=True)) ** 2).sum())) / (n * (k - 1))  # within subjects
    icc1 = (msb - msw) / (msb + (k - 1) * msw)
    icc2 = (msb - mse) / (msb + (k - 1) * mse + k * (msj - mse) / n)
    icc3 = (msb - mse) / (msb + (k - 1) * mse)
    icc1k = (msb - msw) / msb
    icc2k = (msb - mse) / (msb + (msj - mse) / n)
    icc3k = (msb - mse) / msb
    F1 = msb / msw
    F23 = msb / mse
    a = 1 - conf
    rows = []
    for name, val, F, df1, df2 in (("ICC1", icc1, F1, n - 1, n * (k - 1)), ("ICC2", icc2, F23, n - 1, (n - 1) * (k - 1)),
                                   ("ICC3", icc3, F23, n - 1, (n - 1) * (k - 1)), ("ICC1k", icc1k, F1, n - 1, n * (k - 1)),
                                   ("ICC2k", icc2k, F23, n - 1, (n - 1) * (k - 1)), ("ICC3k", icc3k, F23, n - 1, (n - 1) * (k - 1))):
        p = float(stats.f.sf(F, df1, df2))
        rows.append({"type": name, "ICC": float(val), "F": float(F), "df1": df1, "df2": df2, "p": p})
    out = pd.DataFrame(rows)
    # confidence limits, as in psych::ICC
    Fl1 = F1 / stats.f.ppf(1 - a / 2, n - 1, n * (k - 1))
    Fu1 = F1 * stats.f.ppf(1 - a / 2, n * (k - 1), n - 1)
    lo1, up1 = (Fl1 - 1) / (Fl1 + (k - 1)), (Fu1 - 1) / (Fu1 + k - 1)
    F3L = F23 / stats.f.ppf(1 - a / 2, n - 1, (n - 1) * (k - 1))
    F3U = F23 * stats.f.ppf(1 - a / 2, (n - 1) * (k - 1), n - 1)
    lo3, up3 = (F3L - 1) / (F3L + k - 1), (F3U - 1) / (F3U + k - 1)
    Fj = msj / mse
    vn = (k - 1) * (n - 1) * ((k * icc2 * Fj + n * (1 + (k - 1) * icc2) - k * icc2)) ** 2
    vd = (n - 1) * k ** 2 * icc2 ** 2 * Fj ** 2 + (n * (1 + (k - 1) * icc2) - k * icc2) ** 2
    v = vn / vd if vd else np.nan
    F2U = stats.f.ppf(1 - a / 2, n - 1, v)
    F2L = stats.f.ppf(1 - a / 2, v, n - 1)
    lo2 = n * (msb - F2U * mse) / (F2U * (k * msj + (k * n - k - n) * mse) + n * msb)
    up2 = n * (F2L * msb - mse) / (k * msj + (k * n - k - n) * mse + n * F2L * msb)
    out["lower"] = [lo1, lo2, lo3, 1 - 1 / Fl1, lo2 * k / (1 + lo2 * (k - 1)), 1 - 1 / F3L]
    out["upper"] = [up1, up2, up3, 1 - 1 / Fu1, up2 * k / (1 + up2 * (k - 1)), 1 - 1 / F3U]
    return out


# ---------------------------------------------------------------------------------------------- agreement
def percent_agreement(df: pd.DataFrame, cols=None, tolerance: int = 0) -> dict:
    d = _numeric(df, cols)
    Y = d.to_numpy(float)
    n, k = Y.shape
    agree = np.array([np.ptp(row) <= tolerance for row in Y])
    return {"agreement %": 100 * float(agree.mean()), "subjects": n, "raters": k, "tolerance": tolerance}


def cohen_kappa(x, y, weights: str = "unweighted", conf: float = 0.95) -> dict:
    """Cohen's κ for two raters; weights 'linear' or 'quadratic' for ordered categories (irr::kappa2).

    Two standard errors are reported: se0 is the variance under the null hypothesis κ = 0 and gives the z test,
    while se is the large-sample variance of κ itself and gives the confidence interval."""
    a = pd.Series(x).astype(str)
    b = pd.Series(y).astype(str)
    m = a.notna() & b.notna()
    a, b = a[m], b[m]
    cats = sorted(set(a) | set(b), key=_natkey)
    O = (pd.crosstab(pd.Categorical(a, cats), pd.Categorical(b, cats), dropna=False)
         .reindex(index=cats, columns=cats, fill_value=0).to_numpy(float))
    n = float(O.sum())
    q = len(cats)
    i, j = np.indices((q, q))
    if weights == "unweighted":
        W = (i == j).astype(float)                       # agreement weights, as irr builds them
    elif weights == "linear":
        W = 1 - np.abs(i - j) / (q - 1)
    else:
        W = 1 - (np.abs(i - j) / (q - 1)) ** 2
    P = O / n
    r, c = P.sum(1), P.sum(0)
    E = np.outer(r, c)
    agree_p, chance_p = float((P * W).sum()), float((E * W).sum())
    kappa = (agree_p - chance_p) / (1 - chance_p) if chance_p < 1 else np.nan
    wi = (W * c[:, None]).sum(axis=0)                    # irr: apply(rep(tm2/ns, nc) * weighttab, 2, sum)
    wj = (W * r[None, :]).sum(axis=1)                    # irr: apply(rep(tm1/ns, each = nc) * weighttab, 1, sum)
    var0 = float((E * (W - np.add.outer(wi, wj)) ** 2).sum() - chance_p ** 2) / (n * (1 - chance_p) ** 2)
    se0 = float(np.sqrt(max(var0, 0)))
    wi2, wj2 = (W * c[None, :]).sum(axis=1), (W * r[:, None]).sum(axis=0)
    var = float(((P * (W - np.add.outer(wi2, wj2) * (1 - kappa)) ** 2).sum()
                 - (chance_p - kappa * (1 - chance_p)) ** 2) / (n * (1 - chance_p) ** 2))
    se = float(np.sqrt(max(var, 0)))
    z = kappa / se0 if se0 else np.nan
    zc = stats.norm.ppf(0.5 + conf / 2)
    return {"kappa": float(kappa), "se": se, "se0": se0, "z": float(z),
            "p": float(2 * stats.norm.sf(abs(z))) if se0 else np.nan,
            "CI": (float(kappa - zc * se), float(kappa + zc * se)), "n": int(n), "categories": q, "weights": weights,
            "observed agreement": agree_p, "expected agreement": chance_p,
            "interpretation": kappa_label(kappa), "table": pd.DataFrame(O.astype(int), index=cats, columns=cats)}


def kappa_label(k: float) -> str:
    """Landis & Koch (1977) benchmarks."""
    if not np.isfinite(k):
        return "—"
    for lim, lab in ((0.0, "poor"), (0.20, "slight"), (0.40, "fair"), (0.60, "moderate"), (0.80, "substantial"), (1.01, "almost perfect")):
        if k < lim:
            return lab
    return "almost perfect"


def fleiss_kappa(df: pd.DataFrame, cols=None, exact: bool = False, conf: float = 0.95) -> dict:
    """Fleiss' κ for any number of raters per subject (irr::kappam.fleiss), with the per-category kappas."""
    d = df[list(cols)] if cols is not None else df
    d = d.dropna()
    cats = sorted(set(pd.unique(d.astype(str).to_numpy().ravel())), key=_natkey)
    N, k = d.shape
    M = np.array([[int((row.astype(str) == c).sum()) for c in cats] for _, row in d.iterrows()], float)
    agree_p = float((((M ** 2).sum(1) - k) / (k * (k - 1))).sum() / N)
    p = M.sum(0) / (N * k)
    chance_p = float((p ** 2).sum())
    if exact:
        per_rater = np.array([[float((d[c].astype(str) == v).sum()) for v in cats] for c in d.columns]) / N
        chance_p -= float((per_rater.var(axis=0, ddof=1) * (k - 1) / k).sum()) / (k - 1)
    kappa = (agree_p - chance_p) / (1 - chance_p) if chance_p < 1 else np.nan
    q = 1 - p
    pq = float((p * q).sum())
    if not exact and pq > 0:
        var = (2 / (pq ** 2 * (N * k * (k - 1)))) * (pq ** 2 - float((p * q * (q - p)).sum()))
        se = float(np.sqrt(max(var, 0)))
        z = kappa / se if se else np.nan
    else:
        se, z = np.nan, np.nan
    zc = stats.norm.ppf(0.5 + conf / 2)
    pjk = ((M ** 2).sum(0) - N * k * p) / (N * k * (k - 1) * p)
    kappa_k = (pjk - p) / (1 - p)
    se_k = float(np.sqrt(2 / (N * k * (k - 1))))
    zk = kappa_k / se_k
    per_cat = pd.DataFrame({"Category": cats, "proportion": p, "kappa": kappa_k, "z": zk,
                            "p-value": 2 * stats.norm.sf(np.abs(zk))})
    return {"kappa": float(kappa), "se": se, "z": float(z) if np.isfinite(z) else np.nan,
            "p": float(2 * stats.norm.sf(abs(z))) if np.isfinite(z) else np.nan,
            "CI": (float(kappa - zc * se), float(kappa + zc * se)) if np.isfinite(se) else (np.nan, np.nan),
            "subjects": N, "raters": k, "categories": len(cats), "observed agreement": agree_p,
            "expected agreement": chance_p, "exact": bool(exact),
            "interpretation": kappa_label(kappa), "per_category": per_cat}


def krippendorff_alpha(df: pd.DataFrame, cols=None, level: str = "nominal", raters_in_columns: bool = True) -> dict:
    """Krippendorff's α for any number of judges, any level of measurement and missing values allowed.

    The coincidence matrix follows Krippendorff (2011): every pairable value in a unit is counted once for each
    of the (m − 1) other values in that unit. The four difference functions are nominal, ordinal, interval and
    ratio. Reproduces the worked example of Krippendorff (2011) and irr::kripp.alpha."""
    d = df[list(cols)] if cols is not None else df
    V = d.to_numpy()
    if not raters_in_columns:
        V = V.T
    units = []
    for row in V:
        vals = [v for v in row if not (v is None or (isinstance(v, float) and np.isnan(v)) or pd.isna(v))]
        if len(vals) >= 2:
            units.append(vals)
    if not units:
        raise ValueError("Krippendorff's alpha needs units rated by at least two judges.")
    allvals = sorted({v for u in units for v in u}, key=_natkey)
    idx = {v: i for i, v in enumerate(allvals)}
    q = len(allvals)
    coinc = np.zeros((q, q))
    for u in units:
        m = len(u)
        counts = np.zeros(q)
        for v in u:
            counts[idx[v]] += 1
        for a in range(q):
            if counts[a] == 0:
                continue
            for b in range(q):
                if counts[b] == 0:
                    continue
                pairs = counts[a] * (counts[a] - 1) if a == b else counts[a] * counts[b]
                coinc[a, b] += pairs / (m - 1)
    n = float(coinc.sum())
    nc = coinc.sum(axis=1)
    num = np.array([_as_float(v) for v in allvals])
    D = _delta(level, q, num, nc, n)
    obs = float(sum(coinc[c, k] * D[c, k] for c in range(q) for k in range(c + 1, q)))
    exp = float(sum(nc[c] * nc[k] * D[c, k] for c in range(q) for k in range(c + 1, q)))
    alpha = 1 - (n - 1) * obs / exp if exp else np.nan
    return {"alpha": float(alpha), "level": level, "units": len(units), "values": q, "n pairable": n,
            "observed disagreement": obs, "expected disagreement": exp,
            "coincidence": pd.DataFrame(coinc, index=[str(v) for v in allvals], columns=[str(v) for v in allvals]),
            "interpretation": ("acceptable" if alpha >= 0.80 else "tentative" if alpha >= 0.667 else "unacceptable")}


def _as_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def _delta(level, c, num, nc, n):
    D = np.zeros((c, c))
    for i in range(c):
        for j in range(c):
            if i == j:
                continue
            if level == "nominal":
                D[i, j] = 1.0
            elif level == "ordinal":
                lo, hi = (i, j) if i < j else (j, i)
                D[i, j] = (nc[lo:hi + 1].sum() - (nc[lo] + nc[hi]) / 2) ** 2
            elif level == "interval":
                D[i, j] = (num[i] - num[j]) ** 2
            else:
                D[i, j] = ((num[i] - num[j]) / (num[i] + num[j])) ** 2 if (num[i] + num[j]) else 0.0
    return D


def kendall_w(df: pd.DataFrame, cols=None, correct: bool = True) -> dict:
    """Kendall's coefficient of concordance among judges' rankings (irr::kendall)."""
    d = _numeric(df, cols)
    Y = d.to_numpy(float)                            # rows = subjects, columns = judges
    n, k = Y.shape
    ranks = np.apply_along_axis(stats.rankdata, 0, Y)
    Rsum = ranks.sum(1)
    S = float(((Rsum - Rsum.mean()) ** 2).sum())
    Tc = 0.0
    if correct:
        for j in range(k):
            _, counts = np.unique(ranks[:, j], return_counts=True)
            Tc += float((counts ** 3 - counts).sum())
    denom = k ** 2 * (n ** 3 - n) - k * Tc
    W = 12 * S / denom if denom else np.nan
    chi = k * (n - 1) * W
    return {"W": float(W), "chi2": float(chi), "df": n - 1, "p": float(stats.chi2.sf(chi, n - 1)),
            "subjects": n, "raters": k, "ties corrected": bool(correct)}


def _natkey(s):
    try:
        return (0, float(s), "")
    except (TypeError, ValueError):
        return (1, 0.0, str(s))


# ---------------------------------------------------------------------------------------------- content validity
# Lawshe's CVR critical values, recomputed exactly by Ayre & Scally (2014): the one-tailed binomial test at p = .05.
def cvr_critical(n_panel: int, alpha: float = 0.05) -> float:
    """Smallest CVR that is significant for a panel of n judges (exact binomial, Ayre & Scally 2014)."""
    if n_panel < 2:
        return np.nan
    for ne in range(int(np.ceil(n_panel / 2)), n_panel + 1):
        if stats.binom.sf(ne - 1, n_panel, 0.5) <= alpha:
            return float((ne - n_panel / 2) / (n_panel / 2))
    return np.nan


def content_validity(ratings: pd.DataFrame, essential=None, relevance_min: int = 3, scale_max: int = 4,
                     scale_min: int = 1, alpha: float = 0.05) -> dict:
    """Judges' ratings (rows = items, columns = judges) → Lawshe's CVR, the CVI family, modified kappa and Aiken's V.

    essential: the rating values that count as 'essential' for the CVR (default: the top value and above
    relevance_min for a 1–4 relevance scale).
    """
    R = ratings.apply(pd.to_numeric, errors="coerce")
    n_j = R.shape[1]
    essential = set(essential) if essential is not None else set(range(relevance_min, scale_max + 1))
    ne = R.isin(list(essential)).sum(axis=1)
    cvr = (ne - n_j / 2) / (n_j / 2)
    crit = cvr_critical(n_j, alpha)
    icvi = ne / n_j
    pc = np.array([stats.binom.pmf(int(x), n_j, 0.5) for x in ne])
    kstar = (icvi - pc) / (1 - pc)
    V = (R.sum(axis=1) - n_j * scale_min) / (n_j * (scale_max - scale_min))
    items = pd.DataFrame({"Item": R.index.astype(str), "judges": n_j, "essential": ne.to_numpy(),
                          "CVR": cvr.to_numpy(), "I-CVI": icvi.to_numpy(), "modified κ": kstar,
                          "Aiken V": V.to_numpy(), "mean rating": R.mean(axis=1).to_numpy()})
    items["V lower"], items["V upper"] = zip(*[aiken_ci(v, n_j, scale_max - scale_min + 1) for v in items["Aiken V"]])
    items["keep (CVR)"] = items["CVR"] >= crit
    items["κ rating"] = [("excellent" if x >= 0.74 else "good" if x >= 0.60 else "fair" if x >= 0.40 else "poor")
                         if np.isfinite(x) else "—" for x in kstar]
    scale = {"CVI (S-CVI/Ave)": float(icvi.mean()), "S-CVI/UA": float((icvi >= 1.0).mean()),
             "CVR total (CVI of Lawshe)": float(cvr.mean()), "critical CVR": float(crit), "judges": int(n_j),
             "items": int(R.shape[0]), "Aiken V (mean)": float(items["Aiken V"].mean()),
             "items retained": int(items["keep (CVR)"].sum())}
    return {"items": items, "scale": scale}


def aiken_ci(V: float, n_judges: int, categories: int, conf: float = 0.95) -> tuple:
    """Score (Wilson) confidence interval for Aiken's V (Penfield & Giacobbi 2004)."""
    if not np.isfinite(V):
        return (np.nan, np.nan)
    z = float(stats.norm.ppf(0.5 + conf / 2))
    n = n_judges * (categories - 1)
    den = n + z ** 2
    centre = (2 * n * V + z ** 2) / (2 * den)
    half = z * np.sqrt(4 * n * V * (1 - V) + z ** 2) / (2 * den)
    return (float(max(centre - half, 0)), float(min(centre + half, 1)))


# ---------------------------------------------------------------------------------------------- construct validity
def item_dimension(df: pd.DataFrame, dimensions: dict, corrected: bool = True) -> pd.DataFrame:
    """Correlation of every item with its own dimension and with the total score, corrected for overlap."""
    d = _numeric(df, [c for items in dimensions.values() for c in items])
    total = d.sum(axis=1)
    rows = []
    for dim, items in dimensions.items():
        sub = d[list(items)]
        dim_tot = sub.sum(axis=1)
        for c in items:
            rd = dim_tot - d[c] if corrected else dim_tot
            rt = total - d[c] if corrected else total
            rows.append({"Dimension": dim, "Item": c, "r with dimension": float(d[c].corr(rd)),
                         "p (dimension)": _rp(float(d[c].corr(rd)), len(d)),
                         "r with total": float(d[c].corr(rt)), "p (total)": _rp(float(d[c].corr(rt)), len(d)),
                         "mean": float(d[c].mean()), "sd": float(d[c].std(ddof=1))})
    out = pd.DataFrame(rows)
    out["decision"] = np.where(out["r with dimension"] >= 0.30, "keep", "review")
    return out


def dimension_matrix(df: pd.DataFrame, dimensions: dict, corrected: bool = True) -> pd.DataFrame:
    """Correlations between the dimension scores and the total (corrected for the dimension's own contribution)."""
    d = _numeric(df, [c for items in dimensions.values() for c in items])
    scores = pd.DataFrame({k: d[list(v)].sum(axis=1) for k, v in dimensions.items()})
    total = scores.sum(axis=1)
    out = scores.corr()
    out["Total"] = [float(scores[k].corr(total - scores[k] if corrected else total)) for k in scores.columns]
    return out


def extreme_groups(df: pd.DataFrame, items, pct: float = 0.27, total: str | None = None) -> pd.DataFrame:
    """Discrimination by the upper and lower 27% of the total score (Kelley 1939): a t test for every item."""
    d = _numeric(df, list(items) + ([total] if total else []))
    score = d[total] if total else d[list(items)].sum(axis=1)
    n = len(d)
    k = max(int(round(pct * n)), 2)
    order = score.sort_values(kind="mergesort")
    low, high = order.index[:k], order.index[-k:]
    rows = []
    for c in items:
        a, b = d.loc[high, c].to_numpy(float), d.loc[low, c].to_numpy(float)
        t, p = stats.ttest_ind(a, b, equal_var=False)
        sp = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
        rows.append({"Item": c, "upper mean": float(a.mean()), "lower mean": float(b.mean()),
                     "difference": float(a.mean() - b.mean()), "t": float(t),
                     "df": float(_welch_df(a, b)), "p-value": float(p),
                     "Cohen d": float((a.mean() - b.mean()) / sp) if sp > 0 else np.nan})
    out = pd.DataFrame(rows)
    out["discriminates"] = out["p-value"] <= 0.05
    out.attrs["group size"] = k
    out.attrs["n"] = n
    return out


def _welch_df(a, b):
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    return (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)) if (va + vb) else np.nan


def _rp(r, n):
    if not np.isfinite(r) or n < 3 or abs(r) >= 1:
        return np.nan
    t = r * np.sqrt((n - 2) / (1 - r ** 2))
    return float(2 * stats.t.sf(abs(t), n - 2))


def convergent_discriminant(df: pd.DataFrame, dimensions: dict) -> dict:
    """Average variance extracted, composite reliability, the Fornell-Larcker matrix and the HTMT ratios."""
    d = _numeric(df, [c for items in dimensions.values() for c in items])
    rows, loads = [], {}
    for dim, items in dimensions.items():
        R = d[list(items)].corr().to_numpy(float)
        lam = _one_factor(R, "minres")
        loads[dim] = pd.Series(lam, index=list(items))
        ave = float((lam ** 2).mean())
        cr = float(lam.sum()) ** 2 / (float(lam.sum()) ** 2 + float((1 - lam ** 2).sum()))
        a = cronbach(d, list(items))
        rows.append({"Dimension": dim, "items": len(items), "Cronbach α": float(a.total["raw_alpha"].iloc[0]),
                     "CR": cr, "AVE": ave, "√AVE": float(np.sqrt(ave)),
                     "AVE ≥ 0.50": ave >= 0.5, "CR ≥ 0.70": cr >= 0.7})
    summary = pd.DataFrame(rows)
    scores = pd.DataFrame({k: d[list(v)].mean(axis=1) for k, v in dimensions.items()})
    corr = scores.corr()
    M = np.array(corr.to_numpy(float), copy=True)                 # pandas 3 hands back a read-only view
    np.fill_diagonal(M, summary.set_index("Dimension").loc[corr.columns, "√AVE"].to_numpy(float))
    fl = pd.DataFrame(M, index=corr.index, columns=corr.columns)
    htmt = _htmt(d, dimensions)
    ok = all(abs(fl.to_numpy()[i, j]) < min(fl.to_numpy()[i, i], fl.to_numpy()[j, j])
             for i in range(len(fl)) for j in range(i + 1, len(fl)))
    return {"summary": summary, "fornell_larcker": fl, "htmt": htmt, "loadings": loads,
            "fornell_larcker_ok": bool(ok), "htmt_ok": bool(np.nanmax(htmt.to_numpy()) < 0.85) if len(htmt) > 1 else True}


def _htmt(d: pd.DataFrame, dimensions: dict) -> pd.DataFrame:
    names = list(dimensions)
    R = d.corr()
    out = pd.DataFrame(np.eye(len(names)), index=names, columns=names)
    for a, b in combinations(names, 2):
        ia, ib = list(dimensions[a]), list(dimensions[b])
        het = float(np.abs(R.loc[ia, ib].to_numpy()).mean())
        mono_a = _mono(R, ia)
        mono_b = _mono(R, ib)
        val = het / np.sqrt(mono_a * mono_b) if mono_a > 0 and mono_b > 0 else np.nan
        out.loc[a, b] = out.loc[b, a] = val
    return out


def _mono(R, items):
    vals = [abs(R.loc[i, j]) for i, j in combinations(items, 2)]
    return float(np.mean(vals)) if vals else np.nan


# ---------------------------------------------------------------------------------------------- criterion validity
def criterion_validity(df: pd.DataFrame, scale_cols, criterion: str, rel_scale: float | None = None,
                       rel_criterion: float | None = None, conf: float = 0.95) -> dict:
    """Concurrent or predictive validity: the correlation of the scale with an external criterion, its interval,
    the correction for attenuation and the shared variance."""
    d = _numeric(df, list(scale_cols) + [criterion])
    score = d[list(scale_cols)].sum(axis=1) if len(scale_cols) > 1 else d[scale_cols[0]]
    y = d[criterion]
    n = len(d)
    r, p = stats.pearsonr(score, y)
    rho, prho = stats.spearmanr(score, y)
    z, se = np.arctanh(r), 1 / np.sqrt(n - 3)
    zc = stats.norm.ppf(0.5 + conf / 2)
    out = {"n": n, "r": float(r), "p": float(p), "CI": (float(np.tanh(z - zc * se)), float(np.tanh(z + zc * se))),
           "rho": float(rho), "p_rho": float(prho), "R²": float(r ** 2),
           "standard error of estimate": float(y.std(ddof=1) * np.sqrt(1 - r ** 2))}
    if rel_scale and rel_criterion:
        out["corrected for attenuation"] = float(r / np.sqrt(rel_scale * rel_criterion))
    elif rel_scale:
        out["corrected for attenuation (scale only)"] = float(r / np.sqrt(rel_scale))
    return out


def validity_label(r: float) -> str:
    r = abs(r)
    return "very strong" if r >= 0.7 else "strong" if r >= 0.5 else "moderate" if r >= 0.3 else "weak" if r >= 0.1 else "negligible"
