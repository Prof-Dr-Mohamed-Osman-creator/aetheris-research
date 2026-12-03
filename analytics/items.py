# ==========================================
# Aetheris Research - Item analysis, item response theory and norms (v1.16)
# ==========================================
"""What each item in a test or questionnaire is doing, and how to turn raw scores into norms.

* Classical item analysis: difficulty and its corrected form for guessing, discrimination by the upper/lower
  27% groups and by the point-biserial and biserial correlations, item variance, and a keep / revise / drop
  verdict with the usual cut-offs (Ebel & Frisbie 1991).
* Distractor analysis for multiple-choice items: how often each option was chosen by the strong and the weak
  group, which distractors never work and which ones attract the strong group.
* Item response theory: the one-parameter (Rasch) and two- and three-parameter logistic models fitted by
  marginal maximum likelihood with an EM algorithm over Gauss-Hermite quadrature, ability estimated by EAP and
  by maximum likelihood, item and test information, the standard error curve, and the item fit statistics
  (infit and outfit mean squares).
* Norms: z scores, T scores, stanines, deciles, percentile ranks (with and without the normalizing
  transformation), Wechsler-style IQ-type scales and cut scores.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------------------------------------- classical
def _dicho(d: pd.DataFrame) -> bool:
    v = set(np.unique(d.to_numpy(float)[~np.isnan(d.to_numpy(float))]))
    return v <= {0.0, 1.0}


def item_analysis(df: pd.DataFrame, cols=None, pct: float = 0.27, options: int | None = None,
                  max_score: float | None = None) -> pd.DataFrame:
    """Difficulty, discrimination and the item-total correlations, with a verdict for every item.

    Works for right/wrong items and for graded (Likert or partial-credit) items: difficulty is then the mean
    divided by the maximum possible score.
    """
    d = df[list(cols)] if cols is not None else df
    d = d.apply(pd.to_numeric, errors="coerce").dropna()
    if d.shape[1] < 2:
        raise ValueError("Item analysis needs at least two items.")
    n, k = d.shape
    binary = _dicho(d)
    hi_max = float(max_score) if max_score else float(d.to_numpy(float).max())
    total = d.sum(axis=1)
    g = max(int(round(pct * n)), 2)
    order = total.sort_values(kind="mergesort")
    low, high = order.index[:g], order.index[-g:]
    sd_t = float(total.std(ddof=1))
    rows = []
    for c in d.columns:
        x = d[c]
        p = float(x.mean() / hi_max) if hi_max else np.nan
        pu = float(d.loc[high, c].mean() / hi_max) if hi_max else np.nan
        pl = float(d.loc[low, c].mean() / hi_max) if hi_max else np.nan
        rest = total - x
        rpb = float(x.corr(rest))
        rtot = float(x.corr(total))
        # biserial correlation, for a dichotomous item against a continuous total
        rbis = np.nan
        if binary and 0 < p < 1 and sd_t > 0:
            ordinate = float(stats.norm.pdf(stats.norm.ppf(1 - p)))
            if ordinate > 0:
                rbis = float((total[x == 1].mean() - total[x == 0].mean()) / sd_t * p * (1 - p) / ordinate)
        row = {"Item": c, "n": int(len(x)), "mean": float(x.mean()), "sd": float(x.std(ddof=1)),
               "difficulty": p, "difficulty (upper)": pu, "difficulty (lower)": pl,
               "discrimination (D)": pu - pl, "r (point-biserial)": rpb, "r with total": rtot}
        if binary:
            row["r (biserial)"] = rbis
            if options and options > 1 and 0 <= p <= 1:
                row["difficulty corrected for guessing"] = float((p - 1 / options) / (1 - 1 / options))
        rows.append(row)
    out = pd.DataFrame(rows)
    out["difficulty verdict"] = [_dif_label(x) for x in out["difficulty"]]
    out["discrimination verdict"] = [_disc_label(x) for x in out["discrimination (D)"]]
    out["decision"] = [_decide(p, dd, r) for p, dd, r in zip(out["difficulty"], out["discrimination (D)"], out["r (point-biserial)"])]
    out.attrs.update({"group size": g, "n": n, "items": k, "binary": binary, "pct": pct, "max score": hi_max})
    return out


def _dif_label(p):
    if not np.isfinite(p):
        return "—"
    return "very hard" if p < 0.20 else "hard" if p < 0.40 else "moderate" if p <= 0.70 else "easy" if p <= 0.80 else "very easy"


def _disc_label(x):
    if not np.isfinite(x):
        return "—"
    return "excellent" if x >= 0.40 else "good" if x >= 0.30 else "marginal" if x >= 0.20 else "poor"


def _decide(p, dd, r):
    if not np.isfinite(dd):
        return "—"
    if dd < 0 or (np.isfinite(r) and r < 0):
        return "drop (negative discrimination)"
    if dd >= 0.30 and (0.20 <= p <= 0.90):
        return "keep"
    if dd >= 0.20:
        return "revise"
    return "drop"


def distractor_analysis(df: pd.DataFrame, key: dict, pct: float = 0.27, score: pd.Series | None = None) -> pd.DataFrame:
    """For every multiple-choice option: how often it was chosen overall and by the strong and the weak group.

    df holds the chosen options (letters or numbers), key maps every item to its correct option.
    """
    d = df[list(key)].astype(str)
    scored = pd.DataFrame({c: (d[c] == str(key[c])).astype(int) for c in key})
    total = score if score is not None else scored.sum(axis=1)
    n = len(d)
    g = max(int(round(pct * n)), 2)
    order = total.sort_values(kind="mergesort")
    low, high = order.index[:g], order.index[-g:]
    rows = []
    for c in key:
        opts = sorted(set(d[c].dropna()))
        for o in opts:
            sel = d[c] == o
            pu = float((d.loc[high, c] == o).mean())
            pl = float((d.loc[low, c] == o).mean())
            correct = str(o) == str(key[c])
            rows.append({"Item": c, "Option": o, "correct": correct, "chosen": int(sel.sum()),
                         "proportion": float(sel.mean()), "upper group": pu, "lower group": pl,
                         "D": pu - pl,
                         "verdict": ("key" if correct else
                                     "dead distractor" if sel.mean() < 0.02 else
                                     "attracts the strong group" if pu - pl > 0.05 else "working")})
    out = pd.DataFrame(rows)
    out.attrs.update({"group size": g, "n": n})
    return out


# ---------------------------------------------------------------------------------------------- IRT
def quadrature(n: int = 41):
    """Gauss-Hermite nodes and weights for a standard normal ability distribution.

    n = 21 reproduces the default of the R package ltm; the default 41 integrates more accurately and the
    estimates stop changing beyond it."""
    q, w = np.polynomial.hermite_e.hermegauss(int(n))
    return q, w / w.sum()


def _p3(theta, a, b, c):
    return c + (1 - c) / (1 + np.exp(-a * (theta - b)))


def irt_fit(df: pd.DataFrame, cols=None, model: str = "2PL", d_const: float = 1.0, max_iter: int = 200,
            tol: float = 1e-6, n_quad: int = 41) -> dict:
    """Fit the 1PL (Rasch), 2PL or 3PL model by marginal maximum likelihood (EM over quadrature).

    d_const is the scaling constant: 1.0 for the logistic metric and 1.702 for the normal-ogive metric.
    n_quad is the number of quadrature points (21 reproduces ltm exactly; the default 41 is more accurate).
    Returns the item parameters, the ability estimates (EAP and ML), the information functions and item fit.
    """
    d = df[list(cols)] if cols is not None else df
    d = d.apply(pd.to_numeric, errors="coerce").dropna()
    X = d.to_numpy(float)
    if not set(np.unique(X)) <= {0.0, 1.0}:
        raise ValueError("Item response theory here needs items scored 0 or 1.")
    keep = (X.std(axis=0) > 0)
    dropped = [c for c, k in zip(d.columns, keep) if not k]
    X = X[:, keep]
    names = [c for c, k in zip(d.columns, keep) if k]
    n, k = X.shape
    p = np.clip(X.mean(axis=0), 1e-3, 1 - 1e-3)
    a = np.ones(k) if model == "1PL" else np.ones(k)
    b = -stats.norm.ppf(p) / 1.0
    c = np.zeros(k) if model != "3PL" else np.full(k, 0.1)
    nodes, wts = quadrature(n_quad)
    ll_old = -np.inf
    for it in range(max_iter):
        P = _p3(nodes[:, None], a[None, :], b[None, :], c[None, :])          # quadrature x items
        P = np.clip(P, 1e-10, 1 - 1e-10)
        logL = X @ np.log(P).T + (1 - X) @ np.log(1 - P).T                   # persons x quadrature
        mx = logL.max(axis=1, keepdims=True)
        post = np.exp(logL - mx) * wts[None, :]
        tot = post.sum(axis=1, keepdims=True)
        post /= tot
        ll = float((np.log(tot).ravel() + mx.ravel()).sum())
        Nq = post.sum(axis=0)                                                # expected number at each node
        Rq = post.T @ X                                                      # expected correct, quadrature x items
        a, b, c = _m_step(Nq, Rq, nodes, a, b, c, model)
        if abs(ll - ll_old) < tol * max(1.0, abs(ll)):
            ll_old = ll
            break
        ll_old = ll
    if model == "1PL":                                                       # one common slope
        a = np.full(k, float(a.mean()))
    a, b, c, ll_old = _polish(X, a, b, c, model, nodes, wts, ll_old)
    theta_eap, theta_se = _eap(X, a, b, c, nodes, wts)
    theta_ml = _ml_theta(X, a, b, c)
    items = pd.DataFrame({"Item": names, "a (discrimination)": a, "b (difficulty)": b})
    if model == "3PL":
        items["c (guessing)"] = c
    items["p"] = X.mean(axis=0)
    items["information at b"] = d_const ** 2 * a ** 2 * 0.25 * (1 - c) if model == "3PL" else d_const ** 2 * a ** 2 * 0.25
    fit = item_fit(X, a, b, c, theta_eap, names)
    items = items.merge(fit, on="Item", how="left")
    npar = {"1PL": k + 1, "2PL": 2 * k, "3PL": 3 * k}[model]
    return {"items": items, "theta": pd.Series(theta_eap, index=d.index, name="theta"),
            "theta_se": pd.Series(theta_se, index=d.index, name="se"),
            "theta_ml": pd.Series(theta_ml, index=d.index, name="theta_ml"),
            "logLik": ll_old, "AIC": -2 * ll_old + 2 * npar, "BIC": -2 * ll_old + npar * np.log(n),
            "model": model, "n": n, "k": k, "iterations": it + 1, "dropped": dropped, "n_quad": int(n_quad),
            "separation": float(_separation(theta_eap, theta_se))}


def _separation(theta, se):
    """The person separation index: the ratio of true to error standard deviation."""
    var_t = float(np.var(theta, ddof=1))
    var_e = float(np.mean(np.asarray(se) ** 2))
    return np.sqrt(max(var_t - var_e, 0) / var_e) if var_e > 0 else np.nan


def _marginal_ll(X, a, b, c, nodes, wts) -> float:
    P = np.clip(_p3(nodes[:, None], a[None, :], b[None, :], c[None, :]), 1e-12, 1 - 1e-12)
    logL = X @ np.log(P).T + (1 - X) @ np.log(1 - P).T
    mx = logL.max(axis=1, keepdims=True)
    return float((np.log((np.exp(logL - mx) * wts[None, :]).sum(axis=1)) + mx.ravel()).sum())


def _polish(X, a, b, c, model, nodes, wts, ll):
    """EM crawls near the optimum; finish on the marginal likelihood itself so the estimates match a
    direct-maximisation program such as ltm."""
    from scipy import optimize
    k = len(a)

    def pack(a, b, c):
        if model == "1PL":
            return np.concatenate([[a[0]], b])
        return np.concatenate([a, b, c]) if model == "3PL" else np.concatenate([a, b])

    def unpack(v):
        if model == "1PL":
            return np.full(k, v[0]), v[1:], np.zeros(k)
        if model == "3PL":
            return v[:k], v[k:2 * k], v[2 * k:]
        return v[:k], v[k:], np.zeros(k)

    bounds = ([(0.05, 5.0)] + [(-8, 8)] * k if model == "1PL" else
              [(0.05, 5.0)] * k + [(-8, 8)] * k + ([(0.0, 0.5)] * k if model == "3PL" else []))
    r = optimize.minimize(lambda v: -_marginal_ll(X, *unpack(v), nodes, wts), pack(a, b, c),
                          method="L-BFGS-B", bounds=bounds, options={"maxiter": 2000, "ftol": 1e-12, "gtol": 1e-9})
    if np.isfinite(r.fun) and -r.fun >= ll - 1e-8:
        a2, b2, c2 = unpack(r.x)
        return a2, b2, c2, float(-r.fun)
    return a, b, c, ll


def _m_step(Nq, Rq, nodes, a, b, c, model):
    from scipy import optimize
    k = len(a)
    a_new, b_new, c_new = a.copy(), b.copy(), c.copy()
    if model == "1PL":
        def nll(par):
            aa, bb = par[0], par[1:]
            P = np.clip(_p3(nodes[:, None], aa, bb[None, :], 0.0), 1e-10, 1 - 1e-10)
            return -float((Rq * np.log(P) + (Nq[:, None] - Rq) * np.log(1 - P)).sum())
        r = optimize.minimize(nll, np.concatenate([[a[0]], b]), method="L-BFGS-B",
                              bounds=[(0.05, 5.0)] + [(-6, 6)] * k)
        a_new = np.full(k, r.x[0])
        b_new = r.x[1:]
        return a_new, b_new, c_new
    for j in range(k):
        def nll(par, j=j):
            aa, bb = par[0], par[1]
            cc = par[2] if model == "3PL" else 0.0
            P = np.clip(_p3(nodes, aa, bb, cc), 1e-10, 1 - 1e-10)
            return -float((Rq[:, j] * np.log(P) + (Nq - Rq[:, j]) * np.log(1 - P)).sum())
        x0 = [a[j], b[j]] + ([c[j]] if model == "3PL" else [])
        bnd = [(0.05, 5.0), (-6, 6)] + ([(0.0, 0.5)] if model == "3PL" else [])
        r = optimize.minimize(nll, x0, method="L-BFGS-B", bounds=bnd)
        a_new[j], b_new[j] = r.x[0], r.x[1]
        if model == "3PL":
            c_new[j] = r.x[2]
    return a_new, b_new, c_new


def _eap(X, a, b, c, nodes, wts):
    P = np.clip(_p3(nodes[:, None], a[None, :], b[None, :], c[None, :]), 1e-10, 1 - 1e-10)
    logL = X @ np.log(P).T + (1 - X) @ np.log(1 - P).T
    mx = logL.max(axis=1, keepdims=True)
    post = np.exp(logL - mx) * wts[None, :]
    post /= post.sum(axis=1, keepdims=True)
    th = post @ nodes
    var = post @ (nodes ** 2) - th ** 2
    return th, np.sqrt(np.clip(var, 0, None))


def _ml_theta(X, a, b, c, lo=-6.0, hi=6.0):
    out = np.empty(len(X))
    for i, row in enumerate(X):
        s = row.sum()
        if s == 0:
            out[i] = lo
            continue
        if s == len(row):
            out[i] = hi
            continue

        def neg(t):
            P = np.clip(_p3(t, a, b, c), 1e-10, 1 - 1e-10)
            return -float((row * np.log(P) + (1 - row) * np.log(1 - P)).sum())
        from scipy import optimize
        out[i] = float(optimize.minimize_scalar(neg, bounds=(lo, hi), method="bounded").x)
    return out


def item_fit(X, a, b, c, theta, names=None) -> pd.DataFrame:
    """Infit and outfit mean squares, the standard Rasch fit statistics (Wright & Masters 1982)."""
    P = np.clip(_p3(theta[:, None], a[None, :], b[None, :], c[None, :]), 1e-6, 1 - 1e-6)
    W = P * (1 - P)
    Z2 = (X - P) ** 2 / W
    outfit = Z2.mean(axis=0)
    infit = (W * Z2).sum(axis=0) / W.sum(axis=0)
    n = X.shape[0]
    q_out = np.sqrt(np.clip(((1 / W).sum(axis=0) / n ** 2) - 1 / n, 1e-12, None))
    t_out = (outfit ** (1 / 3) - 1) * (3 / q_out) + q_out / 3
    q_in = np.sqrt(np.clip((W * (1 - W)).sum(axis=0) / W.sum(axis=0) ** 2, 1e-12, None))
    t_in = (infit ** (1 / 3) - 1) * (3 / q_in) + q_in / 3
    return pd.DataFrame({"Item": list(names) if names is not None else [f"i{j}" for j in range(X.shape[1])],
                         "infit MSQ": infit, "outfit MSQ": outfit,
                         "infit t": t_in, "outfit t": t_out,
                         "fit": ["good" if 0.7 <= v <= 1.3 else "underfit" if v > 1.3 else "overfit" for v in infit]})


def information_curve(items: pd.DataFrame, theta=None, d_const: float = 1.0) -> pd.DataFrame:
    """Item and test information over the ability range, with the standard error of measurement."""
    th = np.linspace(-4, 4, 161) if theta is None else np.asarray(theta, float)
    a = items["a (discrimination)"].to_numpy(float)
    b = items["b (difficulty)"].to_numpy(float)
    c = items["c (guessing)"].to_numpy(float) if "c (guessing)" in items else np.zeros(len(a))
    P = _p3(th[:, None], a[None, :], b[None, :], c[None, :])
    Q = 1 - P
    with np.errstate(divide="ignore", invalid="ignore"):
        I = d_const ** 2 * a ** 2 * (Q / P) * ((P - c) / (1 - c)) ** 2
    I = np.nan_to_num(I)
    out = pd.DataFrame(I, columns=[f"I({x})" for x in items["Item"]])
    out.insert(0, "theta", th)
    out["test information"] = I.sum(axis=1)
    out["SE"] = 1 / np.sqrt(np.where(out["test information"] > 0, out["test information"], np.nan))
    out["reliability"] = 1 - out["SE"] ** 2
    return out


def icc_curves(items: pd.DataFrame, d_const: float = 1.0) -> pd.DataFrame:
    """The item characteristic curves, ready to plot."""
    th = np.linspace(-4, 4, 161)
    a = items["a (discrimination)"].to_numpy(float)
    b = items["b (difficulty)"].to_numpy(float)
    c = items["c (guessing)"].to_numpy(float) if "c (guessing)" in items else np.zeros(len(a))
    P = _p3(th[:, None] * d_const, a[None, :], b[None, :] * d_const, c[None, :])
    out = pd.DataFrame(P, columns=[str(x) for x in items["Item"]])
    out.insert(0, "theta", th)
    return out


# ---------------------------------------------------------------------------------------------- norms
def norms(scores, reference=None, decimals: int = 2) -> pd.DataFrame:
    """Every standard score for a raw-score distribution: z, T, stanine, decile, percentile rank, the
    normalized (area) transformation and the IQ-type scale."""
    x = pd.to_numeric(pd.Series(scores), errors="coerce").dropna()
    ref = x if reference is None else pd.to_numeric(pd.Series(reference), errors="coerce").dropna()
    m, s = float(ref.mean()), float(ref.std(ddof=1))
    z = (x - m) / s if s else pd.Series(np.zeros(len(x)), index=x.index)
    pr = pd.Series([float(100 * ((ref < v).sum() + 0.5 * (ref == v).sum()) / len(ref)) for v in x], index=x.index)
    zn = pd.Series(stats.norm.ppf(np.clip(pr / 100, 1e-6, 1 - 1e-6)), index=x.index)
    out = pd.DataFrame({"raw": x, "z": z, "T": 50 + 10 * z, "percentile rank": pr,
                        "normalized z": zn, "normalized T": 50 + 10 * zn,
                        "stanine": np.clip(np.round(5 + 2 * zn), 1, 9).astype(int),
                        "decile": np.clip(np.ceil(pr / 10), 1, 10).astype(int),
                        "IQ scale (100, 15)": 100 + 15 * zn,
                        "standard (500, 100)": 500 + 100 * z})
    out.attrs.update({"mean": m, "sd": s, "n": int(len(ref))})
    return out.round(decimals)


def norm_table(scores, reference=None, decimals: int = 2) -> pd.DataFrame:
    """One row per distinct raw score: the conversion table a manual would print."""
    x = pd.to_numeric(pd.Series(scores), errors="coerce").dropna()
    uniq = np.sort(x.unique())
    t = norms(pd.Series(uniq), reference if reference is not None else x, decimals)
    t.insert(1, "frequency", [int((x == v).sum()) for v in uniq])
    t["cumulative %"] = np.round(100 * np.cumsum(t["frequency"]) / len(x), decimals)
    return t.reset_index(drop=True)


def cut_scores(scores, labels=None, cuts=None, method: str = "sd") -> pd.DataFrame:
    """Cut scores for grading a distribution, either by standard deviations from the mean or by percentiles."""
    x = pd.to_numeric(pd.Series(scores), errors="coerce").dropna()
    m, s = float(x.mean()), float(x.std(ddof=1))
    if method == "sd":
        cuts = cuts if cuts is not None else [-1.5, -0.5, 0.5, 1.5]
        edges = [m + z * s for z in cuts]
        labels = labels or ["very low", "low", "average", "high", "very high"]
    else:
        cuts = cuts if cuts is not None else [10, 25, 75, 90]
        edges = [float(np.percentile(x, q)) for q in cuts]
        labels = labels or ["very low", "low", "average", "high", "very high"]
    rows, prev = [], -np.inf
    for lab, e in zip(labels, edges + [np.inf]):
        n = int(((x > prev) & (x <= e)).sum())
        rows.append({"Level": lab, "from": prev if np.isfinite(prev) else float(x.min()),
                     "to": e if np.isfinite(e) else float(x.max()), "n": n, "%": 100 * n / len(x)})
        prev = e
    return pd.DataFrame(rows)
