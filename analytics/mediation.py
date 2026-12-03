# ==========================================
# Aetheris Research - Mediation and moderation (v1.16.1)
# ==========================================
"""Why one variable affects another, and when.

Mediation asks whether X works on Y *through* M; moderation asks whether the effect of X on Y *depends on* W.
Both are estimated here by ordinary least squares with the bootstrap of Preacher and Hayes, which is what the
PROCESS macro does, rather than by the causal-steps rules of Baron and Kenny, whose sequence of significance
tests is now known to be the weakest of the available tests of an indirect effect.

* Simple mediation: paths a, b, c (total) and c' (direct), the indirect effect a·b with its percentile and
  bias-corrected bootstrap intervals and the Sobel, Aroian and Goodman tests, the proportion and ratio
  mediated, and the completely standardised indirect effect.
* Parallel mediators: the total indirect effect, the specific indirect effect through each mediator, and the
  pairwise contrasts between them.
* Serial mediators: X → M1 → M2 → Y with every indirect path through the chain.
* Moderation: the product term on centred predictors, the change in R², simple slopes at chosen values of the
  moderator (and for a categorical moderator at each of its levels), and the Johnson-Neyman region of
  significance.
* Moderated mediation: the conditional indirect effect at values of the moderator and the index of moderated
  mediation.

Every model takes covariates. Heteroscedasticity-consistent standard errors (HC3) are available throughout.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


# ---------------------------------------------------------------------------------------------- least squares
def _ols(y, X, hc3: bool = False):
    """Least squares with the classical or the HC3 heteroscedasticity-consistent covariance matrix."""
    y = np.asarray(y, float).ravel()
    X = np.asarray(X, float)
    n, k = X.shape
    XtXi = np.linalg.pinv(X.T @ X)
    b = XtXi @ X.T @ y
    e = y - X @ b
    dof = n - k
    if hc3:
        h = np.einsum("ij,jk,ik->i", X, XtXi, X)
        omega = (e / (1 - np.clip(h, 0, 1 - 1e-10))) ** 2
        V = XtXi @ (X * omega[:, None]).T @ X @ XtXi
    else:
        s2 = float(e @ e) / dof if dof > 0 else np.nan
        V = s2 * XtXi
    se = np.sqrt(np.clip(np.diag(V), 0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        t = b / np.where(se > 0, se, np.nan)
    sst = float(((y - y.mean()) ** 2).sum())
    sse = float(e @ e)
    r2 = 1 - sse / sst if sst else np.nan
    return {"b": b, "se": se, "t": t, "p": 2 * stats.t.sf(np.abs(t), dof), "V": V, "resid": e,
            "R2": r2, "adj R2": 1 - (1 - r2) * (n - 1) / dof if dof > 0 else np.nan,
            "n": n, "df": dof, "sigma": float(np.sqrt(sse / dof)) if dof > 0 else np.nan,
            "F": float((r2 / (k - 1)) / ((1 - r2) / dof)) if k > 1 and dof > 0 and r2 < 1 else np.nan,
            "p (F)": float(stats.f.sf((r2 / (k - 1)) / ((1 - r2) / dof), k - 1, dof))
            if k > 1 and dof > 0 and r2 < 1 else np.nan}


def _design(d: pd.DataFrame, names) -> np.ndarray:
    return np.column_stack([np.ones(len(d))] + [d[c].to_numpy(float) for c in names])


def _frame(df, cols):
    d = df[list(dict.fromkeys(cols))].apply(pd.to_numeric, errors="coerce").dropna()
    if len(d) < 10:
        raise ValueError("At least ten complete cases are needed.")
    return d


def _table(res, labels) -> pd.DataFrame:
    return pd.DataFrame({"Predictor": labels, "b": res["b"], "SE": res["se"], "t": res["t"],
                         "p-value": res["p"],
                         "lower": res["b"] - stats.t.ppf(0.975, res["df"]) * res["se"],
                         "upper": res["b"] + stats.t.ppf(0.975, res["df"]) * res["se"]})


# ---------------------------------------------------------------------------------------------- mediation
def mediate(df: pd.DataFrame, x: str, m, y: str, covariates=(), n_boot: int = 5000, seed: int = 1,
            conf: float = 0.95, hc3: bool = False, serial: bool = False, standardize: bool = False) -> dict:
    """Mediation with one mediator, several parallel mediators, or a serial chain.

    m: the name of the mediator, or a list of them. With serial=True a list is treated as a chain
    X -> M1 -> M2 -> ... -> Y rather than as parallel mediators.
    """
    mediators = [m] if isinstance(m, str) else list(m)
    cov = [c for c in covariates if c not in (x, y) and c not in mediators]
    d = _frame(df, [x, y] + mediators + cov)
    if standardize:
        d = (d - d.mean()) / d.std(ddof=1)
    n = len(d)
    if serial and len(mediators) > 1:
        return _serial(d, x, mediators, y, cov, n_boot, seed, conf, hc3)

    tot = _ols(d[y], _design(d, [x] + cov), hc3)                    # Y on X: the total effect c
    paths_a, mods_a = [], []
    for mm in mediators:                                            # M on X: path a
        r = _ols(d[mm], _design(d, [x] + cov), hc3)
        paths_a.append(r)
        mods_a.append(_table(r, ["(intercept)", x] + cov).assign(**{"Outcome": mm}))
    dir_ = _ols(d[y], _design(d, [x] + mediators + cov), hc3)       # Y on X and M: c' and the b paths
    a = np.array([r["b"][1] for r in paths_a])
    sa = np.array([r["se"][1] for r in paths_a])
    b = dir_["b"][2:2 + len(mediators)]
    sb = dir_["se"][2:2 + len(mediators)]
    ind = a * b
    boot = _bootstrap_indirect(d, x, mediators, y, cov, n_boot, seed, hc3)
    rows = []
    for i, mm in enumerate(mediators):
        lo, hi = _ci(boot[:, i], conf)
        blo, bhi = _bc_ci(boot[:, i], ind[i], conf)
        so = sobel(a[i], b[i], sa[i], sb[i])
        rows.append({"Mediator": mm, "a": a[i], "b": b[i], "indirect (a·b)": ind[i],
                     "boot SE": float(boot[:, i].std(ddof=1)), "lower": lo, "upper": hi,
                     "BC lower": blo, "BC upper": bhi, "significant": bool(not (lo <= 0 <= hi)),
                     "Sobel z": so["z"], "Sobel p": so["p"],
                     "proportion mediated": float(ind[i] / tot["b"][1]) if tot["b"][1] else np.nan})
    ind_tab = pd.DataFrame(rows)
    total_ind = boot.sum(axis=1)
    tlo, thi = _ci(total_ind, conf)
    contrasts = []
    if len(mediators) > 1:
        for i in range(len(mediators)):
            for j in range(i + 1, len(mediators)):
                diff = boot[:, i] - boot[:, j]
                lo, hi = _ci(diff, conf)
                contrasts.append({"Contrast": f"{mediators[i]} − {mediators[j]}",
                                  "estimate": float(ind[i] - ind[j]), "boot SE": float(diff.std(ddof=1)),
                                  "lower": lo, "upper": hi, "significant": bool(not (lo <= 0 <= hi))})
    sd_x, sd_y = float(d[x].std(ddof=1)), float(d[y].std(ddof=1))
    summary = {"n": n, "x": x, "y": y, "mediators": mediators, "covariates": list(cov),
               "total effect (c)": float(tot["b"][1]), "total SE": float(tot["se"][1]),
               "total p": float(tot["p"][1]),
               "direct effect (c')": float(dir_["b"][1]), "direct SE": float(dir_["se"][1]),
               "direct p": float(dir_["p"][1]),
               "total indirect": float(ind.sum()), "indirect lower": tlo, "indirect upper": thi,
               "indirect boot SE": float(total_ind.std(ddof=1)),
               "proportion mediated": float(ind.sum() / tot["b"][1]) if tot["b"][1] else np.nan,
               "ratio indirect to direct": float(ind.sum() / dir_["b"][1]) if dir_["b"][1] else np.nan,
               "standardised indirect": float(ind.sum() * sd_x / sd_y) if sd_y else np.nan,
               "R² (mediator models)": [float(r["R2"]) for r in paths_a],
               "R² (outcome model)": float(dir_["R2"]), "bootstrap samples": int(n_boot),
               "confidence": conf, "HC3": bool(hc3)}
    return {"indirect": ind_tab, "contrasts": pd.DataFrame(contrasts), "summary": summary,
            "models": {"total": _table(tot, ["(intercept)", x] + cov),
                       "outcome": _table(dir_, ["(intercept)", x] + mediators + cov),
                       "mediators": pd.concat(mods_a, ignore_index=True)},
            "boot": boot, "kind": "parallel" if len(mediators) > 1 else "simple"}


def _bootstrap_indirect(d, x, mediators, y, cov, n_boot, seed, hc3):
    rng = np.random.default_rng(seed)
    n = len(d)
    Xa = _design(d, [x] + list(cov))
    out = np.empty((n_boot, len(mediators)))
    M = d[mediators].to_numpy(float)
    Y = d[y].to_numpy(float)
    Xy = _design(d, [x] + list(mediators) + list(cov))
    for s in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            Aa = np.linalg.lstsq(Xa[idx], M[idx], rcond=None)[0][1]
            Bb = np.linalg.lstsq(Xy[idx], Y[idx], rcond=None)[0][2:2 + len(mediators)]
            out[s] = Aa * Bb
        except np.linalg.LinAlgError:
            out[s] = np.nan
    return out[~np.isnan(out).any(axis=1)]


def _serial(d, x, mediators, y, cov, n_boot, seed, conf, hc3):
    """X -> M1 -> M2 -> ... -> Y: every mediator is regressed on X and on the mediators before it."""
    chain = list(mediators)
    models = {}
    for i, mm in enumerate(chain):
        models[mm] = _ols(d[mm], _design(d, [x] + chain[:i] + list(cov)), hc3)
    out = _ols(d[y], _design(d, [x] + chain + list(cov)), hc3)
    tot = _ols(d[y], _design(d, [x] + list(cov)), hc3)
    rng = np.random.default_rng(seed)
    n = len(d)
    paths = _chain_paths(chain)
    boot = np.empty((n_boot, len(paths)))
    for s in range(n_boot):
        idx = rng.integers(0, n, n)
        dd = d.iloc[idx]
        try:
            coefs = {}
            for i, mm in enumerate(chain):
                bb = np.linalg.lstsq(_design(dd, [x] + chain[:i] + list(cov)), dd[mm].to_numpy(float), rcond=None)[0]
                coefs[mm] = dict(zip([x] + chain[:i], bb[1:1 + 1 + i]))
            by = np.linalg.lstsq(_design(dd, [x] + chain + list(cov)), dd[y].to_numpy(float), rcond=None)[0]
            bmap = dict(zip(chain, by[2:2 + len(chain)]))
            boot[s] = [np.prod([coefs[p[i + 1]][p[i]] for i in range(len(p) - 2)]) * bmap[p[-2]] for p in paths]
        except (np.linalg.LinAlgError, KeyError):
            boot[s] = np.nan
    boot = boot[~np.isnan(boot).any(axis=1)]
    coefs = {mm: dict(zip([x] + chain[:i], models[mm]["b"][1:2 + i])) for i, mm in enumerate(chain)}
    bmap = dict(zip(chain, out["b"][2:2 + len(chain)]))
    est = [float(np.prod([coefs[p[i + 1]][p[i]] for i in range(len(p) - 2)]) * bmap[p[-2]]) for p in paths]
    rows = []
    for j, p in enumerate(paths):
        lo, hi = _ci(boot[:, j], conf)
        rows.append({"Path": " → ".join(p), "indirect": est[j], "boot SE": float(boot[:, j].std(ddof=1)),
                     "lower": lo, "upper": hi, "significant": bool(not (lo <= 0 <= hi))})
    total_ind = boot.sum(axis=1)
    tlo, thi = _ci(total_ind, conf)
    return {"indirect": pd.DataFrame(rows), "contrasts": pd.DataFrame(),
            "summary": {"n": len(d), "x": x, "y": y, "mediators": chain, "covariates": list(cov),
                        "total effect (c)": float(tot["b"][1]), "total SE": float(tot["se"][1]),
                        "total p": float(tot["p"][1]), "direct effect (c')": float(out["b"][1]),
                        "direct SE": float(out["se"][1]), "direct p": float(out["p"][1]),
                        "total indirect": float(sum(est)), "indirect lower": tlo, "indirect upper": thi,
                        "indirect boot SE": float(total_ind.std(ddof=1)),
                        "proportion mediated": float(sum(est) / tot["b"][1]) if tot["b"][1] else np.nan,
                        "R² (outcome model)": float(out["R2"]), "bootstrap samples": int(n_boot),
                        "confidence": conf, "HC3": bool(hc3)},
            "models": {"total": _table(tot, ["(intercept)", x] + list(cov)),
                       "outcome": _table(out, ["(intercept)", x] + chain + list(cov)),
                       "mediators": pd.concat([_table(models[mm], ["(intercept)", x] + chain[:i] + list(cov))
                                               .assign(Outcome=mm) for i, mm in enumerate(chain)],
                                              ignore_index=True)},
            "boot": boot, "kind": "serial"}


def _chain_paths(chain):
    """Every path through a serial chain, in the order PROCESS lists them."""
    out = []
    k = len(chain)
    from itertools import combinations
    for r in range(1, k + 1):
        for combo in combinations(range(k), r):
            out.append(["X"] + [chain[i] for i in combo] + ["Y"])
    return out


def sobel(a, b, sa, sb) -> dict:
    """The Sobel, Aroian and Goodman tests of a·b (first-order and second-order delta methods)."""
    v_sob = np.sqrt(b ** 2 * sa ** 2 + a ** 2 * sb ** 2)
    v_aro = np.sqrt(b ** 2 * sa ** 2 + a ** 2 * sb ** 2 + sa ** 2 * sb ** 2)
    inner = b ** 2 * sa ** 2 + a ** 2 * sb ** 2 - sa ** 2 * sb ** 2
    v_good = np.sqrt(inner) if inner > 0 else np.nan
    z = a * b / v_sob if v_sob else np.nan
    return {"z": float(z), "p": float(2 * stats.norm.sf(abs(z))) if np.isfinite(z) else np.nan,
            "SE (Sobel)": float(v_sob), "SE (Aroian)": float(v_aro), "SE (Goodman)": float(v_good),
            "z (Aroian)": float(a * b / v_aro) if v_aro else np.nan,
            "z (Goodman)": float(a * b / v_good) if np.isfinite(v_good) and v_good else np.nan}


def _ci(v, conf):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return np.nan, np.nan
    a = (1 - conf) / 2
    return float(np.quantile(v, a)), float(np.quantile(v, 1 - a))


def _bc_ci(v, point, conf):
    """Bias-corrected percentile interval (Efron 1987, without the acceleration term)."""
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return np.nan, np.nan
    prop = float(np.mean(v < point))
    prop = min(max(prop, 1e-6), 1 - 1e-6)
    z0 = stats.norm.ppf(prop)
    za = stats.norm.ppf((1 - conf) / 2)
    lo = stats.norm.cdf(2 * z0 + za)
    hi = stats.norm.cdf(2 * z0 - za)
    return float(np.quantile(v, lo)), float(np.quantile(v, hi))


# ---------------------------------------------------------------------------------------------- moderation
def moderate(df: pd.DataFrame, x: str, w: str, y: str, covariates=(), center: bool = True,
             at=None, conf: float = 0.95, hc3: bool = False, jn: bool = True) -> dict:
    """Moderation: does the effect of X on Y depend on W?

    The predictors are mean-centred before the product is formed, so that the coefficients of X and W are the
    effects at the mean of the other. Simple slopes are reported at the values in `at` (by default one standard
    deviation below the mean, the mean, and one above), and the Johnson-Neyman boundaries give the whole region
    of W in which the effect of X is significant.
    """
    cov = [c for c in covariates if c not in (x, w, y)]
    d = _frame(df, [x, w, y] + cov)
    n = len(d)
    xm = float(d[x].mean()) if center else 0.0
    wm = float(d[w].mean()) if center else 0.0
    dd = d.copy()
    dd["_x"] = d[x] - xm
    dd["_w"] = d[w] - wm
    dd["_xw"] = dd["_x"] * dd["_w"]
    full = _ols(dd[y], _design(dd, ["_x", "_w", "_xw"] + cov), hc3)
    red = _ols(dd[y], _design(dd, ["_x", "_w"] + cov), hc3)
    labels = ["(intercept)", x, w, f"{x} × {w}"] + cov
    dr2 = float(full["R2"] - red["R2"])
    f_change = dr2 / (1 - full["R2"]) * full["df"] if full["R2"] < 1 else np.nan
    sw = float(d[w].std(ddof=1))
    if at is None:
        at = [wm - sw, wm, wm + sw]
        at_lab = ["−1 SD", "mean", "+1 SD"]
    else:
        at = list(at)
        at_lab = [f"{v:g}" for v in at]
    b1, b3 = full["b"][1], full["b"][3]
    V = full["V"]
    tcrit = float(stats.t.ppf(0.5 + conf / 2, full["df"]))
    rows = []
    for lab, v in zip(at_lab, at):
        wc = v - wm
        slope = b1 + b3 * wc
        var = V[1, 1] + 2 * wc * V[1, 3] + wc ** 2 * V[3, 3]
        se = float(np.sqrt(max(var, 0)))
        t = slope / se if se else np.nan
        rows.append({"Moderator": lab, f"{w} value": float(v), "slope of " + x: float(slope), "SE": se,
                     "t": float(t), "p-value": float(2 * stats.t.sf(abs(t), full["df"])) if se else np.nan,
                     "lower": float(slope - tcrit * se), "upper": float(slope + tcrit * se),
                     "significant": bool(se and abs(t) > tcrit)})
    slopes = pd.DataFrame(rows)
    out = {"model": _table(full, labels), "reduced": _table(red, ["(intercept)", x, w] + cov),
           "slopes": slopes,
           "summary": {"n": n, "x": x, "w": w, "y": y, "covariates": list(cov),
                       "interaction b": float(b3), "interaction SE": float(full["se"][3]),
                       "interaction t": float(full["t"][3]), "interaction p": float(full["p"][3]),
                       "R²": float(full["R2"]), "R² without the product": float(red["R2"]), "ΔR²": dr2,
                       "F change": float(f_change) if np.isfinite(f_change) else np.nan,
                       "p (F change)": float(stats.f.sf(f_change, 1, full["df"])) if np.isfinite(f_change) else np.nan,
                       "centred": bool(center), "HC3": bool(hc3), "confidence": conf,
                       "mean of " + w: wm, "SD of " + w: sw}}
    if jn:
        out["johnson_neyman"] = johnson_neyman(b1, b3, V[1, 1], V[1, 3], V[3, 3], full["df"], wm,
                                               float(d[w].min()), float(d[w].max()), conf)
        out["slope_curve"] = _slope_curve(b1, b3, V, full["df"], wm, d[w], conf)
    return out


def johnson_neyman(b1, b3, v11, v13, v33, dof, w_mean, w_min, w_max, conf: float = 0.95) -> dict:
    """The values of the moderator where the simple slope stops being significant.

    The squared t statistic of the slope equals the critical value on a quadratic in w, so the boundaries are
    its roots (Johnson & Neyman 1936; Hayes & Matthes 2009).
    """
    tc2 = float(stats.t.ppf(0.5 + conf / 2, dof)) ** 2
    A = b3 ** 2 - tc2 * v33
    B = 2 * (b1 * b3 - tc2 * v13)
    C = b1 ** 2 - tc2 * v11
    out = {"critical t": float(np.sqrt(tc2)), "boundaries": [], "inside": None}
    if abs(A) < 1e-14:
        if abs(B) > 1e-14:
            out["boundaries"] = [float(-C / B + w_mean)]
    else:
        disc = B ** 2 - 4 * A * C
        if disc >= 0:
            r1 = (-B - np.sqrt(disc)) / (2 * A)
            r2 = (-B + np.sqrt(disc)) / (2 * A)
            out["boundaries"] = sorted(float(r + w_mean) for r in (r1, r2))
    out["boundaries in range"] = [b for b in out["boundaries"] if w_min <= b <= w_max]
    if len(out["boundaries"]) == 2:
        # with A > 0 the squared t statistic exceeds its critical value outside the two roots
        out["inside"] = bool(A > 0)
        lo, hi = out["boundaries"]
        out["significant region"] = (f"below {lo:.4g} or above {hi:.4g}" if out["inside"]
                                     else f"between {lo:.4g} and {hi:.4g}")
    out["w range"] = (w_min, w_max)
    return out


def _slope_curve(b1, b3, V, dof, w_mean, w_series, conf, n_points: int = 120) -> pd.DataFrame:
    lo, hi = float(w_series.min()), float(w_series.max())
    grid = np.linspace(lo, hi, n_points)
    tc = float(stats.t.ppf(0.5 + conf / 2, dof))
    wc = grid - w_mean
    slope = b1 + b3 * wc
    se = np.sqrt(np.clip(V[1, 1] + 2 * wc * V[1, 3] + wc ** 2 * V[3, 3], 0, None))
    return pd.DataFrame({"w": grid, "slope": slope, "SE": se, "lower": slope - tc * se,
                         "upper": slope + tc * se,
                         "significant": np.abs(np.divide(slope, se, out=np.zeros_like(slope), where=se > 0)) > tc})


def simple_slopes_plot_data(df: pd.DataFrame, x: str, w: str, y: str, res: dict, n_points: int = 2) -> pd.DataFrame:
    """Predicted values of Y against X at each level of the moderator, ready to plot."""
    d = _frame(df, [x, w, y])
    b = res["model"]["b"].to_numpy(float)
    xm, wm = float(d[x].mean()), float(d[w].mean())
    xs = np.linspace(float(d[x].min()), float(d[x].max()), max(n_points, 2))
    rows = []
    for _, r in res["slopes"].iterrows():
        wv = float(r[f"{w} value"])
        pred = b[0] + b[1] * (xs - xm) + b[2] * (wv - wm) + b[3] * (xs - xm) * (wv - wm)
        for xv, yv in zip(xs, pred):
            rows.append({"Moderator": r["Moderator"], f"{w} value": wv, x: xv, "predicted " + y: yv})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------- moderated mediation
def moderated_mediation(df: pd.DataFrame, x: str, m: str, y: str, w: str, path: str = "a",
                        covariates=(), n_boot: int = 5000, seed: int = 1, conf: float = 0.95,
                        at=None, hc3: bool = False) -> dict:
    """The indirect effect at values of a moderator, with the index of moderated mediation.

    path 'a' lets W moderate X -> M (Hayes' model 7), 'b' lets it moderate M -> Y (model 14), and 'both'
    moderates each of them (model 58).
    """
    cov = [c for c in covariates if c not in (x, m, y, w)]
    d = _frame(df, [x, m, y, w] + cov)
    n = len(d)
    wm = float(d[w].mean())
    sw = float(d[w].std(ddof=1))
    if at is None:
        at = [wm - sw, wm, wm + sw]
        at_lab = ["−1 SD", "mean", "+1 SD"]
    else:
        at = list(at)
        at_lab = [f"{v:g}" for v in at]

    def fit(dd):
        xc, wc = dd[x] - wm * 0 - float(dd[x].mean()), dd[w] - float(dd[w].mean())
        mm = dd[m] - float(dd[m].mean())
        A = np.column_stack([np.ones(len(dd)), xc, wc, xc * wc] + [dd[c].to_numpy(float) for c in cov]) \
            if path in ("a", "both") else np.column_stack([np.ones(len(dd)), xc, wc] + [dd[c].to_numpy(float) for c in cov])
        ba = np.linalg.lstsq(A, dd[m].to_numpy(float), rcond=None)[0]
        B = np.column_stack([np.ones(len(dd)), xc, mm, wc, mm * wc] + [dd[c].to_numpy(float) for c in cov]) \
            if path in ("b", "both") else np.column_stack([np.ones(len(dd)), xc, mm] + [dd[c].to_numpy(float) for c in cov])
        bb = np.linalg.lstsq(B, dd[y].to_numpy(float), rcond=None)[0]
        return ba, bb

    def conditional(ba, bb, wv, wmean):
        wc = wv - wmean
        a = ba[1] + (ba[3] * wc if path in ("a", "both") else 0.0)
        b = bb[2] + (bb[4] * wc if path in ("b", "both") else 0.0)
        return a * b, a, b

    ba, bb = fit(d)
    est = [conditional(ba, bb, v, wm) for v in at]
    rng = np.random.default_rng(seed)
    boot = np.empty((n_boot, len(at)))
    idx_index = np.empty(n_boot)
    for s in range(n_boot):
        dd = d.iloc[rng.integers(0, n, n)]
        try:
            ba_s, bb_s = fit(dd)
            wmean_s = float(dd[w].mean())
            boot[s] = [conditional(ba_s, bb_s, v, wmean_s)[0] for v in at]
            idx_index[s] = (ba_s[3] * bb_s[2] if path == "a" else
                            ba_s[1] * bb_s[4] if path == "b" else
                            ba_s[3] * bb_s[2] + ba_s[1] * bb_s[4])
        except np.linalg.LinAlgError:
            boot[s] = np.nan
            idx_index[s] = np.nan
    keep = ~np.isnan(boot).any(axis=1)
    boot, idx_index = boot[keep], idx_index[keep]
    rows = []
    for j, (lab, v) in enumerate(zip(at_lab, at)):
        lo, hi = _ci(boot[:, j], conf)
        rows.append({"Moderator": lab, f"{w} value": float(v), "a": float(est[j][1]), "b": float(est[j][2]),
                     "conditional indirect": float(est[j][0]), "boot SE": float(boot[:, j].std(ddof=1)),
                     "lower": lo, "upper": hi, "significant": bool(not (lo <= 0 <= hi))})
    index = (ba[3] * bb[2] if path == "a" else ba[1] * bb[4] if path == "b" else ba[3] * bb[2] + ba[1] * bb[4])
    ilo, ihi = _ci(idx_index, conf)
    return {"conditional": pd.DataFrame(rows),
            "index": {"index of moderated mediation": float(index), "boot SE": float(np.nanstd(idx_index, ddof=1)),
                      "lower": ilo, "upper": ihi, "significant": bool(not (ilo <= 0 <= ihi))},
            "summary": {"n": n, "x": x, "m": m, "y": y, "w": w, "path": path, "covariates": list(cov),
                        "bootstrap samples": int(len(boot)), "confidence": conf,
                        "mean of " + w: wm, "SD of " + w: sw}, "boot": boot}
