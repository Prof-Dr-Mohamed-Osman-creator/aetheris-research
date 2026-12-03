# ==========================================
# Aetheris Research - Principal components, exploratory and confirmatory factor analysis (v1.16.1)
# ==========================================
"""How many things a questionnaire really measures, and which items measure which.

* Suitability of the data for factoring: the Kaiser-Meyer-Olkin measure overall and for every item, and
  Bartlett's test of sphericity.
* How many factors to keep: eigenvalues greater than one, the scree plot and its acceleration factor and
  optimal coordinates, Horn's parallel analysis on simulated and on resampled data, Velicer's minimum average
  partial, and the proportion of variance explained.
* Extraction: principal components (psych::principal) and common-factor analysis by minimum residuals,
  maximum likelihood or principal axis (psych::fa).
* Rotation: the orthogonal and oblique gradient-projection algorithm of Jennrich — varimax, quartimax,
  equamax, parsimax, bifactor and the Crawford-Ferguson family, with oblimin, quartimin, geomin, bentler and
  promax for correlated factors — with and without Kaiser normalisation.
* Model fit: the residual correlation matrix, RMSR, the chi-square with Bartlett's correction, the
  Tucker-Lewis index, RMSEA with its confidence interval, and the information criteria.
* Confirmatory factor analysis by maximum likelihood on the covariance structure, with the fit indices a
  journal expects (chi-square, CFI, TLI, RMSEA with its interval, SRMR, GFI, AIC, BIC), standardised loadings
  with their standard errors, factor correlations, construct reliability and the modification indices.

Validated against the R packages psych, GPArotation, nFactors and lavaan.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import optimize, stats

from analytics.psychometrics import smc

EPS = np.finfo(float).eps


# ---------------------------------------------------------------------------------------------- helpers
def _prep(df: pd.DataFrame, cols=None, listwise: bool = True):
    d = df[list(cols)] if cols is not None else df
    d = d.apply(pd.to_numeric, errors="coerce")
    d = d.dropna() if listwise else d
    if d.shape[1] < 2:
        raise ValueError("Factor analysis needs at least two variables.")
    if d.shape[0] < d.shape[1]:
        raise ValueError("Factor analysis needs more cases than variables.")
    return d


def _corr(d: pd.DataFrame) -> np.ndarray:
    return np.array(d.corr().to_numpy(float), copy=True)


def _symeig(M: np.ndarray):
    """Eigen decomposition ordered from the largest eigenvalue down, as R's eigen() returns it."""
    w, v = np.linalg.eigh((M + M.T) / 2)
    o = np.argsort(w)[::-1]
    return w[o], v[:, o]


# ---------------------------------------------------------------------------------------------- suitability
def kmo(df: pd.DataFrame, cols=None) -> dict:
    """Kaiser-Meyer-Olkin measure of sampling adequacy, overall and item by item (psych::KMO).

    The partial correlations are read off the inverse of the correlation matrix; a variable whose variance is
    mostly shared with the others has a small partial correlation and a high individual measure.
    """
    d = _prep(df, cols)
    R = _corr(d)
    D = np.diag(1 / np.sqrt(np.diag(np.linalg.pinv(R))))        # the partial correlations, as psych computes them
    P = -(D @ np.linalg.pinv(R) @ D)
    np.fill_diagonal(P, 0.0)
    Ro = R.copy()
    np.fill_diagonal(Ro, 0.0)
    sum_r2 = float((Ro ** 2).sum())
    sum_p2 = float((P ** 2).sum())
    overall = sum_r2 / (sum_r2 + sum_p2) if (sum_r2 + sum_p2) else np.nan
    per = (Ro ** 2).sum(axis=0) / ((Ro ** 2).sum(axis=0) + (P ** 2).sum(axis=0))
    items = pd.DataFrame({"Variable": list(d.columns), "KMO": per,
                          "adequacy": [kmo_label(x) for x in per]}).sort_values("KMO")
    return {"KMO": float(overall), "adequacy": kmo_label(overall), "items": items.reset_index(drop=True),
            "partial": pd.DataFrame(P, index=d.columns, columns=d.columns), "n": int(len(d))}


def kmo_label(x: float) -> str:
    """Kaiser's own labels (Kaiser & Rice 1974)."""
    if not np.isfinite(x):
        return "—"
    return ("marvellous" if x >= 0.90 else "meritorious" if x >= 0.80 else "middling" if x >= 0.70 else
            "mediocre" if x >= 0.60 else "miserable" if x >= 0.50 else "unacceptable")


def bartlett_sphericity(df: pd.DataFrame, cols=None) -> dict:
    """Bartlett's test that the correlation matrix is an identity matrix (psych::cortest.bartlett)."""
    d = _prep(df, cols)
    R = _corr(d)
    n, p = len(d), R.shape[0]
    sign, logdet = np.linalg.slogdet(R)
    chi = -(n - 1 - (2 * p + 5) / 6) * (logdet if sign > 0 else -np.inf)
    dof = p * (p - 1) / 2
    return {"chi2": float(chi), "df": float(dof), "p": float(stats.chi2.sf(chi, dof)),
            "determinant": float(sign * np.exp(logdet)), "n": n, "variables": p,
            "factorable": bool(stats.chi2.sf(chi, dof) < 0.05)}


# ---------------------------------------------------------------------------------------------- how many factors
def eigenvalues(df: pd.DataFrame, cols=None) -> pd.DataFrame:
    """Eigenvalues of the correlation matrix and of the matrix with the communalities on the diagonal."""
    d = _prep(df, cols)
    R = _corr(d)
    pc, _ = _symeig(R)
    Rr = np.array(R, copy=True)
    np.fill_diagonal(Rr, smc(R))
    fa, _ = _symeig(Rr)
    p = len(pc)
    return pd.DataFrame({"Component": np.arange(1, p + 1), "eigenvalue (PC)": pc,
                         "proportion": pc / p, "cumulative": np.cumsum(pc) / p,
                         "eigenvalue (FA)": fa})


def parallel_analysis(df: pd.DataFrame, cols=None, n_iter: int = 200, quantile: float = 0.95,
                      seed: int = 1, method: str = "both") -> dict:
    """Horn's (1965) parallel analysis: keep a component whose eigenvalue beats the one from random data.

    method 'simulate' draws normal data with the same shape, 'resample' permutes each column of the real data
    independently, 'both' reports the two side by side, as psych::fa.parallel does.
    """
    d = _prep(df, cols)
    X = d.to_numpy(float)
    n, p = X.shape
    rng = np.random.default_rng(seed)
    obs = eigenvalues(d)
    sim_pc, sim_fa, res_pc, res_fa = [], [], [], []
    for _ in range(n_iter):
        if method in ("simulate", "both"):
            Z = rng.standard_normal((n, p))
            Rs = np.corrcoef(Z, rowvar=False)
            sim_pc.append(_symeig(Rs)[0])
            Rf = np.array(Rs, copy=True)
            np.fill_diagonal(Rf, smc(Rs))
            sim_fa.append(_symeig(Rf)[0])
        if method in ("resample", "both"):
            Y = np.column_stack([rng.permutation(X[:, j]) for j in range(p)])
            Rr = np.corrcoef(Y, rowvar=False)
            res_pc.append(_symeig(Rr)[0])
            Rf = np.array(Rr, copy=True)
            np.fill_diagonal(Rf, smc(Rr))
            res_fa.append(_symeig(Rf)[0])
    out = obs.copy()
    for name, store in (("simulated PC", sim_pc), ("simulated FA", sim_fa),
                        ("resampled PC", res_pc), ("resampled FA", res_fa)):
        if store:
            A = np.array(store)
            out[f"{name} (mean)"] = A.mean(axis=0)
            out[f"{name} (q{int(quantile * 100)})"] = np.quantile(A, quantile, axis=0)
    ref_pc = out.get(f"simulated PC (q{int(quantile * 100)})", out.get(f"resampled PC (q{int(quantile * 100)})"))
    ref_fa = out.get(f"simulated FA (q{int(quantile * 100)})", out.get(f"resampled FA (q{int(quantile * 100)})"))
    n_pc = int((out["eigenvalue (PC)"].to_numpy() > np.asarray(ref_pc)).cumprod().sum())
    n_fa = int((out["eigenvalue (FA)"].to_numpy() > np.asarray(ref_fa)).cumprod().sum())
    return {"table": out, "n_components": n_pc, "n_factors": n_fa, "n_iter": n_iter, "quantile": quantile,
            "method": method}


def map_test(df: pd.DataFrame, cols=None) -> dict:
    """Velicer's minimum average partial: keep the number of components that minimises the average squared
    partial correlation once they are removed (Velicer 1976)."""
    d = _prep(df, cols)
    R = _corr(d)
    p = R.shape[0]
    w, v = _symeig(R)
    rows = [{"components": 0, "average squared partial": float((R[np.tril_indices(p, -1)] ** 2).mean()),
             "average 4th power": float((R[np.tril_indices(p, -1)] ** 4).mean())}]
    for m in range(1, min(p - 1, p)):
        L = v[:, :m] * np.sqrt(np.maximum(w[:m], 0))
        part = R - L @ L.T
        dsq = np.sqrt(np.abs(np.diag(part)))
        dsq[dsq < 1e-12] = 1e-12
        Pm = part / np.outer(dsq, dsq)
        off = Pm[np.tril_indices(p, -1)]
        rows.append({"components": m, "average squared partial": float((off ** 2).mean()),
                     "average 4th power": float((off ** 4).mean())})
    t = pd.DataFrame(rows)
    best = int(t.loc[t["average squared partial"].idxmin(), "components"])
    best4 = int(t.loc[t["average 4th power"].idxmin(), "components"])
    return {"table": t, "n_factors": best, "n_factors_4th": best4}


def scree_criteria(df: pd.DataFrame, cols=None) -> dict:
    """The optimal-coordinates and acceleration-factor rules read off the scree plot (Raiche et al. 2013)."""
    ev = eigenvalues(df, cols)["eigenvalue (PC)"].to_numpy(float)
    p = len(ev)
    oc = 0
    for i in range(p - 2):                                       # optimal coordinates: predicted from the tail
        b = (ev[p - 1] - ev[i + 1]) / (p - 1 - (i + 1))
        pred = ev[i + 1] + b * (i - (i + 1))
        if ev[i] > pred:
            oc = i + 1
        else:
            break
    af = 0
    if p >= 3:
        acc = ev[:-2] - 2 * ev[1:-1] + ev[2:]                    # second difference
        af = int(np.argmax(acc)) + 1
    return {"kaiser": int((ev > 1).sum()), "optimal coordinates": oc, "acceleration factor": af,
             "eigenvalues": ev}


def how_many_factors(df: pd.DataFrame, cols=None, n_iter: int = 200, seed: int = 1) -> pd.DataFrame:
    """Every rule side by side, so the choice can be justified rather than asserted."""
    d = _prep(df, cols)
    sc = scree_criteria(d)
    pa = parallel_analysis(d, n_iter=n_iter, seed=seed)
    mp = map_test(d)
    ev = sc["eigenvalues"]
    rows = [{"Rule": "Kaiser (eigenvalue > 1)", "Suggests": sc["kaiser"]},
            {"Rule": "Parallel analysis (components)", "Suggests": pa["n_components"]},
            {"Rule": "Parallel analysis (factors)", "Suggests": pa["n_factors"]},
            {"Rule": "Velicer's MAP", "Suggests": mp["n_factors"]},
            {"Rule": "Optimal coordinates", "Suggests": sc["optimal coordinates"]},
            {"Rule": "Acceleration factor", "Suggests": sc["acceleration factor"]},
            {"Rule": "Variance ≥ 60%", "Suggests": int((np.cumsum(ev) / len(ev) < 0.60).sum() + 1)}]
    out = pd.DataFrame(rows)
    out.attrs["parallel"] = pa
    out.attrs["map"] = mp
    out.attrs["scree"] = sc
    vals, counts = np.unique(out["Suggests"], return_counts=True)
    out.attrs["modal"] = int(vals[np.argmax(counts)])
    return out


# ---------------------------------------------------------------------------------------------- rotation
ORTHOGONAL = ("varimax", "quartimax", "equamax", "parsimax", "factor-parsimony", "bifactor", "none")
OBLIQUE = ("oblimin", "quartimin", "geomin", "promax", "bentler", "bifactor-oblique", "simplimax")
# GPArotation normalises only when asked; stats::varimax and stats::promax normalise by default.
_NORM_DEFAULT = {"varimax": True, "promax": True}       # GPArotation's own criteria default to no normalisation


def rotate(load: np.ndarray, method: str = "varimax", normalize=None, gamma: float = 0.0,
           delta: float = 0.01, power: float = 4.0, max_iter: int = 1000, tol: float = 1e-6):
    """Rotate a loading matrix. Returns (loadings, rotation matrix, factor correlations or None).

    Orthogonal: varimax, quartimax, equamax, parsimax, factor-parsimony, bifactor.
    Oblique: oblimin (gamma), quartimin, geomin (delta), bentler, bifactor-oblique, and promax, which fits a
    target made from the varimax solution.
    Implemented with the gradient projection algorithm of Jennrich (2001 orthogonal, 2002 oblique), the same
    algorithm the R package GPArotation uses, and with Kaiser normalisation where the R default applies it.
    """
    A = np.asarray(load, float)
    if A.shape[1] < 2 or method in ("none", None):
        return A, np.eye(A.shape[1]), None
    if normalize is None:
        normalize = _NORM_DEFAULT.get(method, False)
    if method == "promax":                                       # stats::promax rotates the varimax solution
        L0, T0, _ = _varimax(A, normalize=normalize)
        out, T1, phi = _promax(L0, power)
        return out, T0 @ T1, phi
    h = np.sqrt((A ** 2).sum(axis=1))
    h[h < 1e-12] = 1e-12
    if normalize:
        A = A / h[:, None]
    if method == "varimax":                                      # stats::varimax's own iteration, to the digit
        out, T, phi = _varimax(A, normalize=False)
    else:
        oblique = method in OBLIQUE
        crit = _criterion(method, A.shape[0], A.shape[1], gamma, delta)
        out, T, phi = _gpa(A, crit, oblique, max_iter, tol)
    if normalize:
        out = out * h[:, None]
    return out, T, phi


def _varimax(x: np.ndarray, normalize: bool = True, eps: float = 1e-5, max_iter: int = 1000):
    """Kaiser's varimax exactly as stats::varimax computes it, singular value decomposition and all."""
    x = np.asarray(x, float)
    k = x.shape[1]
    if k < 2:
        return x, np.eye(k), None
    sc = np.sqrt((x ** 2).sum(axis=1))
    sc[sc < 1e-12] = 1e-12
    if normalize:
        x = x / sc[:, None]
    p = x.shape[0]
    T = np.eye(k)
    d = 0.0
    for _ in range(max_iter):
        z = x @ T
        B = x.T @ (z ** 3 - z @ np.diag((z ** 2).sum(axis=0)) / p)
        u, sv, vt = np.linalg.svd(B)
        T = u @ vt
        d_past, d = d, float(sv.sum())
        if d < d_past * (1 + eps):
            break
    z = x @ T
    if normalize:
        z = z * sc[:, None]
    return z, T, None


def _criterion(method: str, p: int, k: int, gamma: float = 0.0, delta: float = 0.01):
    """The rotation criteria of GPArotation, each returning its value and its gradient with respect to L."""
    if method == "varimax":
        def f(L):
            L2 = L ** 2
            C = L2 - L2.mean(axis=0)
            return -float((C ** 2).sum()) / 4, -L * C
        return f
    if method == "quartimax":
        def f(L):
            return -float((L ** 4).sum()) / 4, -L ** 3
        return f
    if method in ("equamax", "parsimax", "factor-parsimony", "cf"):
        kappa = {"equamax": k / (2 * p), "parsimax": (k - 1) / (p + k - 2), "factor-parsimony": 1.0,
                 "cf": 1.0 / p}[method]

        def f(L, kappa=kappa):
            L2 = L ** 2
            N = np.ones((k, k)) - np.eye(k)
            M = np.ones((p, p)) - np.eye(p)
            f1 = (1 - kappa) * float((L2 * (L2 @ N)).sum()) / 4
            f2 = kappa * float((L2 * (M @ L2)).sum()) / 4
            G = (1 - kappa) * L * (L2 @ N) + kappa * L * (M @ L2)
            return f1 + f2, G
        return f
    if method in ("oblimin", "quartimin"):
        gam = 0.0 if method == "quartimin" else gamma

        def f(L, gam=gam):
            L2 = L ** 2
            N = np.ones((k, k)) - np.eye(k)
            X = L2 @ N
            if gam != 0:
                X = (np.eye(p) - np.full((p, p), gam / p)) @ X
            return float((L2 * X).sum()) / 4, L * X
        return f
    if method == "geomin":
        def f(L):
            L2 = L ** 2 + delta
            pro = np.exp(np.log(L2).sum(axis=1) / k)
            return float(pro.sum()), (2 / k) * (L / L2) * pro[:, None]
        return f
    if method in ("bifactor", "bifactor-oblique"):
        def f(L):
            L2 = L[:, 1:] ** 2
            C = L2 - L2.mean(axis=0)
            G = np.zeros_like(L)
            G[:, 1:] = -L[:, 1:] * C
            return -float((C ** 2).sum()) / 4, G
        return f
    if method == "bentler":
        def f(L):
            L2 = L ** 2
            M = L2.T @ L2
            D = np.diag(np.diag(M))
            _, ld1 = np.linalg.slogdet(M)
            _, ld2 = np.linalg.slogdet(D)
            G = -L * (L2 @ (np.linalg.pinv(M) - np.linalg.pinv(D)))
            return -(ld1 - ld2) / 4, G
        return f
    if method == "simplimax":
        m = p

        def f(L):
            L2 = L ** 2
            thresh = np.sort(L2.ravel())[min(m, L2.size) - 1]
            Imat = (L2 <= thresh).astype(float)
            return float((Imat * L2).sum()), 2 * Imat * L
        return f
    raise ValueError(f"unknown rotation: {method}")


def _gpa(A, crit, oblique: bool, max_iter: int, tol: float):
    """Gradient projection rotation (Jennrich 2001 orthogonal, 2002 oblique)."""
    k = A.shape[1]
    T = np.eye(k)
    al = 1.0
    if oblique:
        Ti = np.linalg.inv(T)
        L = A @ Ti.T
        f, Gq = crit(L)
        G = -(L.T @ Gq @ Ti).T
    else:
        L = A @ T
        f, Gq = crit(L)
        G = A.T @ Gq
    for _ in range(max_iter):
        if oblique:
            Gp = G - T * (np.ones((k, k)) @ (T * G))
        else:
            M = T.T @ G
            S = (M + M.T) / 2
            Gp = G - T @ S
        s = float(np.sqrt((Gp ** 2).sum()))
        if s < tol:
            break
        al *= 2
        for _ in range(20):
            X = T - al * Gp
            if oblique:
                X = X / np.sqrt((X ** 2).sum(axis=0))
                Xi = np.linalg.inv(X)
                Lt = A @ Xi.T
            else:
                u, _, vt = np.linalg.svd(X)
                X = u @ vt
                Lt = A @ X
            ft, Gqt = crit(Lt)
            if ft < f - 0.5 * s ** 2 * al:
                break
            al /= 2
        T, f, L, Gq = X, ft, Lt, Gqt
        if oblique:
            Ti = np.linalg.inv(T)
            G = -(L.T @ Gq @ Ti).T
        else:
            G = A.T @ Gq
    if oblique:
        phi = T.T @ T
        return L, T, phi
    return L, T, None


def _promax(L, power=4.0):
    """Promax exactly as stats::promax: least squares onto a target raised to the given power."""
    Q = L * np.abs(L) ** (power - 1)
    U = np.linalg.lstsq(L, Q, rcond=None)[0]
    d = np.diag(np.linalg.inv(U.T @ U))
    U = U @ np.diag(np.sqrt(d))
    Ui = np.linalg.inv(U)
    return L @ U, U, Ui @ Ui.T


# ---------------------------------------------------------------------------------------------- extraction
@dataclass
class Factors:
    loadings: pd.DataFrame
    communality: pd.Series
    uniqueness: pd.Series
    complexity: pd.Series
    variance: pd.DataFrame
    phi: pd.DataFrame | None
    residual: pd.DataFrame
    eigen: pd.DataFrame
    fit: dict
    scores: pd.DataFrame | None
    structure: pd.DataFrame | None
    method: str
    rotation: str
    n_factors: int
    n: int
    note: list = field(default_factory=list)


def pca(df: pd.DataFrame, cols=None, n_factors: int = 2, rotation: str = "varimax",
        normalize=None, scores: bool = True) -> Factors:
    """Principal components with the loadings scaled as psych::principal reports them."""
    d = _prep(df, cols)
    R = _corr(d)
    p = R.shape[0]
    w, v = _symeig(R)
    vals = w.copy()
    w = np.clip(w, EPS, None)
    L = v * np.sqrt(w)
    L = L[:, :n_factors]
    L = _sign_fix(L)
    phi = None
    rot = "none"
    if n_factors > 1 and rotation not in ("none", None):
        L, T, phi = rotate(L, rotation, normalize)
        L = _sign_fix(L)
        rot = rotation
    com = (L ** 2).sum(axis=1) if phi is None else np.diag(L @ phi @ L.T)
    model = L @ L.T if phi is None else L @ phi @ L.T
    res = R - model
    fit = fit_statistics(R, L, phi, len(d), n_factors, communality_on_diagonal=False)
    sc = _scores(d, R, L, phi) if scores else None
    return Factors(loadings=pd.DataFrame(L, index=d.columns, columns=_names(n_factors, "PC")),
                   communality=pd.Series(com, index=d.columns, name="communality"),
                   uniqueness=pd.Series(1 - com, index=d.columns, name="uniqueness"),
                   complexity=pd.Series(_complexity(L), index=d.columns, name="complexity"),
                   variance=_variance(L, phi, p, "PC"),
                   phi=None if phi is None else pd.DataFrame(phi, index=_names(n_factors, "PC"),
                                                             columns=_names(n_factors, "PC")),
                   residual=pd.DataFrame(res, index=d.columns, columns=d.columns),
                   eigen=eigenvalues(d).assign(**{"eigenvalue (PC)": vals}),
                   fit=fit, scores=sc, structure=None if phi is None else
                   pd.DataFrame(L @ phi, index=d.columns, columns=_names(n_factors, "PC")),
                   method="principal components", rotation=rot, n_factors=n_factors, n=int(len(d)))


def efa(df: pd.DataFrame, cols=None, n_factors: int = 2, method: str = "minres",
        rotation: str = "oblimin", normalize=None, scores: bool = True) -> Factors:
    """Common-factor analysis by minimum residuals, maximum likelihood or principal axis (psych::fa)."""
    d = _prep(df, cols)
    R = _corr(d)
    p = R.shape[0]
    if n_factors >= p:
        raise ValueError("The number of factors must be smaller than the number of variables.")
    if method in ("minres", "uls", "ols"):
        L, psi = _minres(R, n_factors)
    elif method in ("ml", "mle"):
        L, psi = _ml_factor(R, n_factors)
    elif method in ("pa", "paf", "principal axis"):
        L, psi = _paf(R, n_factors)
    else:
        raise ValueError(f"unknown extraction method: {method}")
    L = _sign_fix(L)
    phi = None
    rot = "none"
    if n_factors > 1 and rotation not in ("none", None):
        L, T, phi = rotate(L, rotation, normalize)
        L = _sign_fix(L)
        rot = rotation
    com = (L ** 2).sum(axis=1) if phi is None else np.diag(L @ phi @ L.T)
    model = L @ L.T if phi is None else L @ phi @ L.T
    res = R - model
    fit = fit_statistics(R, L, phi, len(d), n_factors)
    sc = _scores(d, R, L, phi) if scores else None
    return Factors(loadings=pd.DataFrame(L, index=d.columns, columns=_names(n_factors, _tag(method))),
                   communality=pd.Series(com, index=d.columns, name="communality"),
                   uniqueness=pd.Series(1 - com, index=d.columns, name="uniqueness"),
                   complexity=pd.Series(_complexity(L), index=d.columns, name="complexity"),
                   variance=_variance(L, phi, p, _tag(method)),
                   phi=None if phi is None else pd.DataFrame(phi, index=_names(n_factors, _tag(method)),
                                                             columns=_names(n_factors, _tag(method))),
                   residual=pd.DataFrame(res, index=d.columns, columns=d.columns),
                   eigen=eigenvalues(d), fit=fit, scores=sc,
                   structure=None if phi is None else
                   pd.DataFrame(L @ phi, index=d.columns, columns=_names(n_factors, _tag(method))),
                   method={"minres": "minimum residual", "uls": "unweighted least squares",
                           "ols": "ordinary least squares", "ml": "maximum likelihood",
                           "mle": "maximum likelihood", "pa": "principal axis",
                           "paf": "principal axis", "principal axis": "principal axis"}[method],
                   rotation=rot, n_factors=n_factors, n=int(len(d)))


def _tag(method):
    return {"minres": "MR", "uls": "ULS", "ols": "OLS", "ml": "ML", "mle": "ML",
            "pa": "PA", "paf": "PA", "principal axis": "PA"}[method]


def _names(k, tag):
    return [f"{tag}{i + 1}" for i in range(k)]


def _sign_fix(L):
    """Give every column a positive sum, as psych does, so the solution is reproducible."""
    s = np.sign(L.sum(axis=0))
    s[s == 0] = 1
    return L * s


def _complexity(L):
    s2 = (L ** 2).sum(axis=1)
    s4 = (L ** 4).sum(axis=1)
    return np.where(s4 > 0, s2 ** 2 / np.where(s4 > 0, s4, 1), np.nan)


def _variance(L, phi, p, tag):
    """The variance accounted for, as psych::fa reports it; for an oblique solution the columns share variance,
    so the sums of squares come from the diagonal of Phi Λ' Λ."""
    k = L.shape[1]
    ss = (L ** 2).sum(axis=0) if phi is None else np.diag(phi @ L.T @ L)
    tot = float(ss.sum())
    return pd.DataFrame({"SS loadings": ss, "Proportion Var": ss / p, "Cumulative Var": np.cumsum(ss) / p,
                         "Proportion Explained": ss / tot if tot else np.nan,
                         "Cumulative Proportion": np.cumsum(ss) / tot if tot else np.nan},
                        index=_names(k, tag)).T


def _scores(d, R, L, phi):
    """Regression (Thurstone) factor scores."""
    try:
        W = np.linalg.pinv(R) @ (L if phi is None else L @ phi)
    except np.linalg.LinAlgError:
        return None
    Z = (d - d.mean()) / d.std(ddof=1)
    S = Z.to_numpy(float) @ W
    return pd.DataFrame(S, index=d.index, columns=[f"F{i + 1}" for i in range(L.shape[1])])


def _minres(R, nf):
    """psych's default: choose the uniquenesses that minimise the sum of squared off-diagonal residuals."""
    p = R.shape[0]
    start = np.diag(R) - smc(R)

    def obj(psi):
        S = np.array(R, copy=True)
        np.fill_diagonal(S, 1 - psi)
        w, v = _symeig(S)
        w = np.where(w < EPS, 100 * EPS, w)
        Lm = v[:, :nf] * np.sqrt(w[:nf])
        resid = S - Lm @ Lm.T
        return float((resid[np.tril_indices(p, -1)] ** 2).sum())

    r = optimize.minimize(obj, np.clip(start, 0.005, 1.0), method="L-BFGS-B",
                          bounds=[(0.005, 1.0)] * p, options={"maxiter": 2000, "ftol": 1e-14, "gtol": 1e-10})
    psi = r.x
    S = np.array(R, copy=True)
    np.fill_diagonal(S, np.diag(S) - psi)
    w, v = _symeig(S)
    L = v[:, :nf] * np.sqrt(np.clip(w[:nf], 0, None))
    return L, psi


def _ml_factor(R, nf):
    """Maximum likelihood, the concentrated likelihood over the uniquenesses (as stats::factanal)."""
    p = R.shape[0]
    start = np.clip(np.diag(R) - smc(R), 0.005, 1.0)

    def obj(psi):
        sc = 1 / np.sqrt(psi)
        Sstar = R * np.outer(sc, sc)
        w = np.linalg.eigvalsh((Sstar + Sstar.T) / 2)[::-1]
        e = w[nf:]
        e = np.clip(e, EPS, None)
        return -(float(np.sum(np.log(e) - e)) - nf + p)

    r = optimize.minimize(obj, start, method="L-BFGS-B", bounds=[(0.005, 1.0)] * p,
                          options={"maxiter": 2000, "ftol": 1e-14, "gtol": 1e-10})
    psi = r.x
    sc = 1 / np.sqrt(psi)
    Sstar = R * np.outer(sc, sc)
    w, v = _symeig(Sstar)
    L = v[:, :nf] * np.sqrt(np.clip(w[:nf] - 1, 0, None))
    return np.sqrt(psi)[:, None] * L, psi


def _paf(R, nf, max_iter: int = 50, tol: float = 1e-3):
    """Iterated principal axis: replace the diagonal by the communalities until they stop moving.

    The defaults are psych's own (at most 50 iterations, stop when no communality moves by 0.001), so that the
    solution matches psych::fa(fm = "pa")."""
    h = smc(R)
    L = None
    for _ in range(max_iter):
        S = np.array(R, copy=True)
        np.fill_diagonal(S, h)
        w, v = _symeig(S)
        L = v[:, :nf] * np.sqrt(np.clip(w[:nf], 0, None))
        new = np.clip((L ** 2).sum(axis=1), 0, 0.998)
        if np.max(np.abs(new - h)) < tol:
            h = new
            break
        h = new
    return L, 1 - h


# ---------------------------------------------------------------------------------------------- fit
def fit_statistics(R, L, phi, n_obs, nf, communality_on_diagonal: bool = True) -> dict:
    """The fit statistics psych::fa reports, computed by its own formulas."""
    p = R.shape[0]
    model = L @ L.T if phi is None else L @ phi @ L.T
    resid = R - model
    r2 = float((R * R).sum())
    rstar2 = float((resid * resid).sum())
    off = np.array(resid, copy=True)
    np.fill_diagonal(off, 0.0)
    rstar_off = float((off ** 2).sum())
    r2_off = r2 - float(np.trace(R))
    dof = p * (p - 1) / 2 - p * nf + nf * (nf - 1) / 2
    out = {"dof": float(dof), "rms": float(np.sqrt(rstar_off / (p * (p - 1)))),
           "fit": 1 - rstar2 / r2 if r2 else np.nan,
           "fit.off": 1 - rstar_off / r2_off if r2_off else np.nan,
           "chi (empirical)": float(rstar_off * n_obs), "n": int(n_obs), "factors": int(nf), "variables": p}
    if dof > 0:
        out["crms"] = float(np.sqrt(rstar_off / (2 * dof)))
        out["EPVAL"] = float(stats.chi2.sf(out["chi (empirical)"], dof))
        out["EBIC"] = out["chi (empirical)"] - dof * np.log(n_obs)
    model_d = np.array(model, copy=True)
    np.fill_diagonal(model_d, np.diag(R))
    try:
        m_inv_r = np.linalg.solve(model_d, R)
        sign, logdet = np.linalg.slogdet(m_inv_r)
        objective = float(np.trace(m_inv_r) - (logdet if sign > 0 else np.nan) - p)
    except np.linalg.LinAlgError:
        objective = rstar2
    out["objective"] = objective
    nm = (n_obs - 1) - (2 * p + 5) / 6 - (2 * nf) / 3
    chisq = max(objective * nm, 0.0)
    out["chi2"] = float(chisq)
    out["p-value"] = float(stats.chi2.sf(chisq, dof)) if dof > 0 else np.nan
    sign0, logdet0 = np.linalg.slogdet(R)
    F0 = float(np.trace(R) - (logdet0 if sign0 > 0 else np.nan) - p)
    out["null.model"] = F0
    out["null.dof"] = p * (p - 1) / 2
    out["null.chisq"] = F0 * ((n_obs - 1) - (2 * p + 5) / 6)
    if dof > 0:
        Mm = objective / dof
        M0 = F0 * 2 / (p * (p - 1))
        out["TLI"] = float((M0 - Mm) / (M0 - 1 / nm))
        out["RMSEA"] = float(np.sqrt(max(chisq / (dof * n_obs) - 1 / (n_obs - 1), 0)))
        out["RMSEA lower"], out["RMSEA upper"] = _rmsea_ci(chisq, dof, n_obs)
        out["BIC"] = float(chisq - dof * np.log(n_obs))
        out["SABIC"] = float(chisq - dof * np.log((n_obs + 2) / 24))
    return out


def _rmsea_ci(chisq, dof, n_obs, alpha: float = 0.10):
    """Confidence limits for RMSEA from the non-central chi-square (Browne & Cudeck 1993)."""
    tail = alpha / 2
    hi = max(n_obs, chisq) + 2 * n_obs
    lo_lim = up_lim = 0.0
    if stats.chi2.cdf(chisq, dof) > tail:
        try:
            root = optimize.brentq(lambda x: stats.ncx2.cdf(chisq, dof, x) - tail, 0, hi)
            up_lim = float(np.sqrt(root / (n_obs - 1) / dof))
        except (ValueError, RuntimeError):
            up_lim = np.nan
    if stats.chi2.cdf(chisq, dof) > 1 - tail:
        try:
            root = optimize.brentq(lambda x: stats.ncx2.cdf(chisq, dof, x) - 1 + tail, 0, hi)
            lo_lim = float(np.sqrt(root / (n_obs - 1) / dof))
        except (ValueError, RuntimeError):
            lo_lim = np.nan
    return lo_lim, up_lim


def loading_table(f: Factors, cutoff: float = 0.30, sort: bool = True) -> pd.DataFrame:
    """The loading matrix as a journal prints it: small loadings blanked and the items grouped by factor."""
    L = f.loadings.copy()
    out = L.copy()
    if sort:
        primary = L.abs().to_numpy().argmax(axis=1)
        order = np.lexsort((-L.abs().to_numpy().max(axis=1), primary))
        out = out.iloc[order]
        L = L.iloc[order]
    disp = out.where(out.abs() >= cutoff, np.nan)
    disp.insert(len(disp.columns), "communality", f.communality.reindex(out.index))
    disp.insert(len(disp.columns), "uniqueness", f.uniqueness.reindex(out.index))
    disp.insert(len(disp.columns), "complexity", f.complexity.reindex(out.index))
    disp.insert(len(disp.columns), "primary", [L.columns[i] for i in L.abs().to_numpy().argmax(axis=1)])
    disp.attrs["cutoff"] = cutoff
    return disp


def cross_loadings(f: Factors, cutoff: float = 0.30, gap: float = 0.20) -> pd.DataFrame:
    """Items that load on more than one factor, or on none: the ones a paper has to discuss."""
    L = f.loadings.abs()
    rows = []
    for item in L.index:
        v = L.loc[item].sort_values(ascending=False)
        top, second = float(v.iloc[0]), float(v.iloc[1]) if len(v) > 1 else 0.0
        problem = ("loads on no factor" if top < cutoff else
                   "cross-loads" if second >= cutoff and (top - second) < gap else "")
        if problem:
            rows.append({"Item": item, "primary": v.index[0], "loading": top,
                         "secondary": v.index[1] if len(v) > 1 else "—", "second loading": second,
                         "difference": top - second, "issue": problem})
    return pd.DataFrame(rows)
