# ==========================================
# Aetheris Research - Partial least squares structural equation modelling (v1.17)
# ==========================================
"""PLS-SEM: the variance-based path model, for when the sample is small, the data are not multivariate normal,
or the constructs are formative — the situations in which maximum-likelihood SEM is hard to defend.

The algorithm is Wold's: starting from unit outer weights, the composite scores are formed, the inner model is
estimated to give inner weights (by the path-weighting, centroid or factorial scheme), the outer weights are
re-estimated by correlation (Mode A, for reflective constructs) or by regression (Mode B, for formative ones),
and the cycle repeats until the weights stop moving. The path coefficients are then the ordinary least squares
of each endogenous composite on its antecedents.

Reported: outer weights and loadings with cross-loadings; reliability and convergent validity (Cronbach's
alpha, rho_A, composite reliability rho_c and the average variance extracted); discriminant validity (the
Fornell-Larcker criterion, the heterotrait-monotrait ratio and the cross-loading check); for formative
constructs the variance inflation factors of the indicators; the structural paths with their f² effect sizes,
R² and adjusted R²; the total and total indirect effects; Q² by blindfolding; the standardised root mean square
residual; and bootstrap confidence intervals and p-values for every weight, loading and path.

Validated against the R package seminr.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats


# ---------------------------------------------------------------------------------------------- the model
def measurement(**constructs) -> dict:
    """measurement(Image=['IMAG1','IMAG2'], Loyalty=['CUSL1','CUSL2']) → the measurement model."""
    return {k: list(v) for k, v in constructs.items()}


def structure(**paths) -> dict:
    """structure(Expect=['Image'], Loyal=['Image','Expect']) → the structural model, outcome by outcome."""
    return {k: list(v) for k, v in paths.items()}


def parse_structure(text: str) -> dict:
    """Read the structural model as lines of `outcome ~ predictor + predictor`."""
    out: dict[str, list] = {}
    for raw in str(text).replace(";", "\n").split("\n"):
        line = raw.split("#")[0].strip()
        if not line:
            continue
        if "~" not in line:
            raise ValueError(f"A structural line needs a '~': {line}")
        y, rhs = line.split("~", 1)
        out.setdefault(y.strip(), []).extend([t.strip() for t in rhs.split("+") if t.strip()])
    return {k: list(dict.fromkeys(v)) for k, v in out.items()}


@dataclass
class Pls:
    weights: pd.DataFrame
    loadings: pd.DataFrame
    cross_loadings: pd.DataFrame
    paths: pd.DataFrame
    path_matrix: pd.DataFrame
    r2: pd.DataFrame
    effects: pd.DataFrame
    reliability: pd.DataFrame
    discriminant: dict
    vif: pd.DataFrame
    vif_structural: pd.DataFrame
    scores: pd.DataFrame
    fit: dict
    boot: pd.DataFrame | None
    modes: dict
    iterations: int
    n: int
    note: list = field(default_factory=list)


# ---------------------------------------------------------------------------------------------- the algorithm
def estimate(df: pd.DataFrame, measurement_model: dict, structural_model, modes: dict | None = None,
             inner_weights: str = "path", max_iter: int = 300, tol: float = 1e-7,
             n_boot: int = 0, seed: int = 1, conf: float = 0.95, blindfold: int = 7,
             f_squared: bool = True) -> Pls:
    """Fit a PLS path model.

    modes: {'Construct': 'A'} for a reflective (correlation-weighted) construct, 'B' for a formative
    (regression-weighted) one. Reflective is the default.
    inner_weights: 'path' (the default, and seminr's), 'centroid' or 'factorial'.
    """
    sm = structural_model if isinstance(structural_model, dict) else parse_structure(structural_model)
    mm = {k: list(v) for k, v in measurement_model.items()}
    names = list(mm)
    for y, xs in sm.items():
        for v in [y] + list(xs):
            if v not in mm:
                raise ValueError(f"'{v}' appears in the structural model but has no indicators.")
    items = [c for v in mm.values() for c in v]
    missing = [c for c in items if c not in df.columns]
    if missing:
        raise ValueError("These indicators are not in the data: " + ", ".join(map(str, missing)))
    d = df[list(dict.fromkeys(items))].apply(pd.to_numeric, errors="coerce").dropna()
    n = len(d)
    if n < 10:
        raise ValueError("At least ten complete cases are needed.")
    modes = {k: (modes or {}).get(k, "A") for k in names}
    Z = ((d - d.mean()) / d.std(ddof=1)).to_numpy(float)
    cols = list(d.columns)
    idx = {c: i for i, c in enumerate(cols)}
    blocks = {k: np.array([idx[c] for c in v]) for k, v in mm.items()}

    W = {k: np.ones(len(v)) / np.sqrt(len(v)) for k, v in mm.items()}
    it = 0
    for it in range(1, max_iter + 1):
        Y = _scores(Z, blocks, W, names)
        E = _inner(Y, sm, names, inner_weights)
        Zin = Y @ E.T
        new = {}
        for k in names:
            Xb = Z[:, blocks[k]]
            z = Zin[:, names.index(k)]
            if np.allclose(z, 0):
                z = Y[:, names.index(k)]
            if modes[k] == "A":
                w = Xb.T @ z / (n - 1)                                 # correlation weights
            else:
                w = np.linalg.lstsq(Xb, z, rcond=None)[0]              # regression weights
            comp = Xb @ w
            sdc = comp.std(ddof=1)
            new[k] = w / sdc if sdc > 0 else w
        diff = max(float(np.abs(np.abs(new[k]) - np.abs(W[k])).max()) for k in names)
        W = new
        if diff < tol:
            break
    Y = _scores(Z, blocks, W, names)
    scores = pd.DataFrame(Y, index=d.index, columns=names)

    load = pd.DataFrame(0.0, index=cols, columns=names)
    cross = pd.DataFrame(0.0, index=cols, columns=names)
    for j, k in enumerate(names):
        for c in cols:
            cross.loc[c, k] = float(np.corrcoef(Z[:, idx[c]], Y[:, j])[0, 1])
        for c in mm[k]:
            load.loc[c, k] = cross.loc[c, k]
    wtab = pd.DataFrame(0.0, index=cols, columns=names)
    for k in names:
        for c, w in zip(mm[k], W[k]):
            wtab.loc[c, k] = float(w)

    paths, pmat, r2 = _structural(scores, sm, names)
    if f_squared and len(paths):
        f2 = _f_squared(d, mm, sm, modes, inner_weights, r2)
        paths["f²"] = [f2.get((r["From"], r["To"]), np.nan) for _, r in paths.iterrows()]
        paths["effect size"] = [("large" if v >= 0.35 else "medium" if v >= 0.15 else "small"
                                if v >= 0.02 else "negligible") if np.isfinite(v) else "—"
                                for v in paths["f²"]]
    eff = _effects(pmat, names)
    rel = _reliability(Z, blocks, W, Y, mm, names, modes, idx, cols)
    disc = _discriminant(Z, blocks, Y, mm, names, rel, cross, load, idx)
    vif = _vif(Z, blocks, mm, names, modes, idx)
    fit = _fit(Z, blocks, W, Y, mm, names, load, sm, scores, pmat, d, modes, blindfold, inner_weights)
    boot = None
    if n_boot:
        boot = _bootstrap(d, mm, sm, modes, inner_weights, n_boot, seed, conf, wtab, load, paths)
    note = []
    low = rel.loc[(rel["rhoC"] < 0.70) | (rel["AVE"] < 0.50), "Construct"].tolist()
    if low:
        note.append("Reliability or convergent validity falls short for: " + ", ".join(map(str, low)))
    if it >= max_iter:
        note.append("The outer weights did not settle within the iteration limit.")
    return Pls(weights=wtab, loadings=load, cross_loadings=cross, paths=paths, path_matrix=pmat, r2=r2,
               effects=eff, reliability=rel, discriminant=disc, vif=vif,
               vif_structural=_vif_structural(scores, sm), scores=scores, fit=fit, boot=boot,
               modes=modes, iterations=it, n=n, note=note)


def _scores(Z, blocks, W, names):
    Y = np.column_stack([Z[:, blocks[k]] @ W[k] for k in names])
    sd = Y.std(axis=0, ddof=1)
    sd[sd < 1e-12] = 1.0
    return (Y - Y.mean(axis=0)) / sd


def _inner(Y, sm, names, scheme):
    """The inner weight matrix: how each composite is predicted from its neighbours in the path diagram."""
    m = len(names)
    E = np.zeros((m, m))
    adj = np.zeros((m, m), bool)
    for y, xs in sm.items():
        for x in xs:
            adj[names.index(y), names.index(x)] = True
    R = np.corrcoef(Y, rowvar=False)
    for j, k in enumerate(names):
        nb = np.flatnonzero(adj[j] | adj[:, j])
        if not len(nb):
            continue
        if scheme == "centroid":
            E[j, nb] = np.sign(R[j, nb])
        elif scheme == "factorial":
            E[j, nb] = R[j, nb]
        else:                                                          # path weighting, seminr's default
            pred = np.flatnonzero(adj[j])                              # antecedents: regression weights
            if len(pred):
                b = np.linalg.lstsq(Y[:, pred], Y[:, j], rcond=None)[0]
                E[j, pred] = b
            succ = np.flatnonzero(adj[:, j])                           # consequents: correlations
            if len(succ):
                E[j, succ] = R[j, succ]
    return E


def _structural(scores, sm, names):
    pmat = pd.DataFrame(0.0, index=names, columns=names)
    rows, r2rows = [], []
    for y, xs in sm.items():
        X = scores[list(xs)].to_numpy(float)
        yv = scores[y].to_numpy(float)
        A = np.column_stack([np.ones(len(X)), X])
        b = np.linalg.lstsq(A, yv, rcond=None)[0]
        resid = yv - A @ b
        sst = float(((yv - yv.mean()) ** 2).sum())
        r2 = 1 - float(resid @ resid) / sst if sst else np.nan
        k = len(xs)
        nn = len(yv)
        adj = 1 - (1 - r2) * (nn - 1) / (nn - k - 1) if nn > k + 1 else np.nan
        for x, coef in zip(xs, b[1:]):
            pmat.loc[y, x] = float(coef)
            rows.append({"From": x, "To": y, "beta": float(coef)})
        r2rows.append({"Construct": y, "R²": float(r2), "adjusted R²": float(adj), "predictors": k})
    paths = pd.DataFrame(rows)
    r2tab = pd.DataFrame(r2rows)
    return paths, pmat, r2tab


def _f_squared(d, mm, sm, modes, scheme, r2tab) -> dict:
    """Cohen's f² for every path: the whole model is re-estimated with that path removed, because dropping a
    predictor changes the composite scores as well as the regression — which is what seminr does."""
    full = r2tab.set_index("Construct")["R²"]
    out = {}
    for y, xs in sm.items():
        for x in xs:
            rest = [v for v in xs if v != x]
            if rest:
                sm2 = {k: (rest if k == y else list(v)) for k, v in sm.items()}
                try:
                    f = estimate(d, mm, sm2, modes=modes, inner_weights=scheme, n_boot=0, blindfold=0,
                                 f_squared=False)
                    excl = float(f.r2.set_index("Construct").loc[y, "R²"])
                except (ValueError, np.linalg.LinAlgError, KeyError):
                    excl = np.nan
            else:
                excl = 0.0
            fy = float(full.loc[y])
            out[(x, y)] = (fy - excl) / (1 - fy) if fy < 1 and np.isfinite(excl) else np.nan
    return out


def _effects(pmat, names):
    """Total effects from the path matrix: (I − B)⁻¹ − I, as in any recursive path model."""
    B = pmat.to_numpy(float)
    m = len(names)
    try:
        total = np.linalg.inv(np.eye(m) - B) - np.eye(m)
    except np.linalg.LinAlgError:
        total = B.copy()
    rows = []
    for i, to in enumerate(names):
        for j, frm in enumerate(names):
            if i == j or abs(total[i, j]) < 1e-12:
                continue
            rows.append({"From": frm, "To": to, "direct": float(B[i, j]),
                         "indirect": float(total[i, j] - B[i, j]), "total": float(total[i, j])})
    return pd.DataFrame(rows)


def _reliability(Z, blocks, W, Y, mm, names, modes, idx, cols) -> pd.DataFrame:
    rows = []
    for j, k in enumerate(names):
        items = mm[k]
        Xb = Z[:, blocks[k]]
        lam = np.array([float(np.corrcoef(Z[:, idx[c]], Y[:, j])[0, 1]) for c in items])
        p = len(items)
        R = np.corrcoef(Xb, rowvar=False) if p > 1 else np.array([[1.0]])
        off = R[np.tril_indices(p, -1)] if p > 1 else np.array([0.0])
        alpha = p * off.mean() / (1 + (p - 1) * off.mean()) if p > 1 and off.mean() != -1 / (p - 1) else np.nan
        cr = float(lam.sum() ** 2 / (lam.sum() ** 2 + (1 - lam ** 2).sum()))
        ave = float((lam ** 2).mean())
        w = W[k]
        if p > 1:
            # Dijkstra & Henseler's rho_A, on the correlation matrix of the block
            off_w = np.outer(w, w) - np.diag(w ** 2)
            off_R = R - np.diag(np.diag(R))
            rhoA = float((w @ w) ** 2 * (w @ off_R @ w) / (w @ off_w @ w)) if abs(w @ off_w @ w) > 1e-12 else 1.0
        else:
            rhoA = 1.0
        rows.append({"Construct": k, "mode": "reflective (A)" if modes[k] == "A" else "formative (B)",
                     "indicators": p, "alpha": float(alpha) if np.isfinite(alpha) else np.nan,
                     "rhoA": rhoA, "rhoC": cr, "AVE": ave, "√AVE": float(np.sqrt(ave)),
                     "alpha ≥ 0.70": bool(np.isfinite(alpha) and alpha >= 0.70),
                     "rhoC ≥ 0.70": cr >= 0.70, "AVE ≥ 0.50": ave >= 0.50})
    return pd.DataFrame(rows)


def _discriminant(Z, blocks, Y, mm, names, rel, cross, load, idx) -> dict:
    sc = np.corrcoef(Y, rowvar=False)
    fl = pd.DataFrame(sc, index=names, columns=names)
    sq = rel.set_index("Construct").loc[names, "√AVE"].to_numpy()
    M = np.array(fl.to_numpy(float), copy=True)
    np.fill_diagonal(M, sq)
    fl = pd.DataFrame(M, index=names, columns=names)
    ht = pd.DataFrame(np.eye(len(names)), index=names, columns=names)
    R = np.corrcoef(Z, rowvar=False)
    for a, b in combinations(names, 2):
        ia = [idx[c] for c in mm[a]]
        ib = [idx[c] for c in mm[b]]
        het = float(np.abs(R[np.ix_(ia, ib)]).mean())
        ma = _mono(R, ia)
        mb = _mono(R, ib)
        v = het / np.sqrt(ma * mb) if ma > 0 and mb > 0 else np.nan
        ht.loc[a, b] = ht.loc[b, a] = v
    bad_cross = []
    for c in cross.index:
        own = [k for k in names if c in mm[k]]
        if not own:
            continue
        o = own[0]
        others = cross.loc[c, [k for k in names if k != o]]
        if len(others) and float(others.abs().max()) >= abs(float(cross.loc[c, o])):
            bad_cross.append({"Indicator": c, "own construct": o, "own loading": float(cross.loc[c, o]),
                              "highest other": str(others.abs().idxmax()),
                              "other loading": float(others.loc[others.abs().idxmax()])})
    off = ht.to_numpy(float)[np.triu_indices(len(names), 1)]
    fln = fl.to_numpy(float)
    fl_ok = all(abs(fln[i, j]) < min(fln[i, i], fln[j, j])
                for i in range(len(fln)) for j in range(i + 1, len(fln)))
    return {"fornell_larcker": fl, "htmt": ht, "cross_loading_problems": pd.DataFrame(bad_cross),
            "fornell_larcker_ok": bool(fl_ok),
            "htmt_ok": bool(np.nanmax(off) < 0.85) if len(off) else True,
            "max htmt": float(np.nanmax(off)) if len(off) else np.nan}


def _mono(R, items):
    vals = [abs(R[i, j]) for i, j in combinations(items, 2)]
    return float(np.mean(vals)) if vals else np.nan


def _vif(Z, blocks, mm, names, modes, idx) -> pd.DataFrame:
    """Variance inflation factors: for a formative construct, collinearity among its indicators is a problem
    because the weights are then unstable."""
    rows = []
    for k in names:
        items = mm[k]
        if len(items) < 2:
            continue
        Xb = Z[:, blocks[k]]
        for i, c in enumerate(items):
            others = [j for j in range(len(items)) if j != i]
            A = np.column_stack([np.ones(len(Xb)), Xb[:, others]])
            y = Xb[:, i]
            res = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
            sst = float(((y - y.mean()) ** 2).sum())
            r2 = 1 - float(res @ res) / sst if sst else 0.0
            rows.append({"Construct": k, "Indicator": c, "mode": modes[k],
                         "VIF": float(1 / (1 - r2)) if r2 < 1 else np.inf,
                         "concern": bool(r2 < 1 and 1 / (1 - r2) >= 5)})
    return pd.DataFrame(rows)


def _vif_structural(scores: pd.DataFrame, sm: dict) -> pd.DataFrame:
    """Collinearity among the predictors of each endogenous construct. Hair et al. (2022) ask for this before
    the path coefficients are interpreted: with collinear antecedents the coefficients are unstable, and a
    value of 5 or more is the usual signal."""
    rows = []
    for dep, pres in sm.items():
        if len(pres) < 2:
            for pre in pres:
                rows.append({"Construct": dep, "Predictor": pre, "VIF": 1.0, "concern": False})
            continue
        X = scores[list(pres)].to_numpy(float)
        for i, pre in enumerate(pres):
            others = [j for j in range(len(pres)) if j != i]
            A = np.column_stack([np.ones(len(X)), X[:, others]])
            y = X[:, i]
            res = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
            sst = float(((y - y.mean()) ** 2).sum())
            r2 = 1 - float(res @ res) / sst if sst else 0.0
            v = float(1 / (1 - r2)) if r2 < 1 else np.inf
            rows.append({"Construct": dep, "Predictor": pre, "VIF": v, "concern": bool(v >= 5)})
    return pd.DataFrame(rows)


def _fit(Z, blocks, W, Y, mm, names, load, sm, scores, pmat, d, modes, blindfold, scheme) -> dict:
    """SRMR on the indicator correlations, and Q² by blindfolding."""
    R_obs = np.corrcoef(Z, rowvar=False)
    L = load.to_numpy(float)
    C = np.corrcoef(Y, rowvar=False)
    R_imp = L @ C @ L.T
    np.fill_diagonal(R_imp, 1.0)
    p = R_obs.shape[0]
    diff = R_obs - R_imp
    srmr = float(np.sqrt((diff[np.tril_indices(p, -1)] ** 2).sum() / (p * (p - 1) / 2)))
    q2, q2_d = {}, {}
    if blindfold and blindfold > 1:
        for y in sm:
            dd = _omission(len(mm[y]), len(d), blindfold)
            q2_d[y] = dd
            q2[y] = _q2(d, mm, sm, modes, scheme, y, dd)
    return {"SRMR": srmr, "Q²": q2, "omission distance": q2_d, "indicators": p,
            "constructs": len(names), "SRMR ≤ 0.08": srmr <= 0.08}


def _omission(n_items: int, n_cases: int, want: int) -> int:
    """Blindfolding needs an omission distance that is not a divisor of the number of indicators — otherwise one
    whole indicator is removed in a round and nothing is left to predict it from — and that does not divide the
    number of cases (Hair et al., 2022). The requested distance is kept whenever it satisfies both."""
    order = [want] + [x for x in range(5, 11) if x != want]
    for dd in order:
        if n_items % dd and n_cases % dd:
            return dd
    for dd in order:
        if n_items % dd:
            return dd
    return want


def _q2(d, mm, sm, modes, scheme, target, omission: int) -> float:
    """Blindfolding: leave out every omission-th value of the target's indicators, predict it from the model,
    and compare the error with that of the mean (Stone-Geisser)."""
    items = mm[target]
    X = ((d - d.mean()) / d.std(ddof=1))[items].to_numpy(float)
    sse = sst = 0.0
    for g in range(omission):
        mask = (np.arange(X.size).reshape(X.shape) % omission) == g
        dd = d.copy()
        for j, c in enumerate(items):
            col = dd[c].to_numpy(float).copy()
            col[mask[:, j]] = np.nan
            dd[c] = col
        filled = dd.fillna(dd.mean())
        try:
            f = estimate(filled, mm, sm, modes=modes, inner_weights=scheme, n_boot=0, blindfold=0)
        except (ValueError, np.linalg.LinAlgError):
            return np.nan
        pred_scores = f.scores[target].to_numpy(float)
        lam = f.loadings.loc[items, target].to_numpy(float)
        pred = np.outer(pred_scores, lam)
        sse += float(((X[mask.reshape(X.shape)] - pred[mask.reshape(X.shape)]) ** 2).sum())
        sst += float((X[mask.reshape(X.shape)] ** 2).sum())
    return float(1 - sse / sst) if sst else np.nan


def _bootstrap(d, mm, sm, modes, scheme, n_boot, seed, conf, wtab, load, paths) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(d)
    pw, pl, pp = [], [], []
    for _ in range(n_boot):
        try:
            f = estimate(d.iloc[rng.integers(0, n, n)], mm, sm, modes=modes, inner_weights=scheme,
                         n_boot=0, blindfold=0)
        except (ValueError, np.linalg.LinAlgError):
            continue
        sign = np.sign(np.diag(f.loadings.to_numpy(float).T @ load.to_numpy(float)))
        sign[sign == 0] = 1
        pw.append(f.weights.to_numpy(float) * sign)
        pl.append(f.loadings.to_numpy(float) * sign)
        pp.append(f.path_matrix.to_numpy(float))
    if not pp:
        return pd.DataFrame()
    a = (1 - conf) / 2
    rows = []
    Wb, Lb, Pb = np.array(pw), np.array(pl), np.array(pp)
    for i, c in enumerate(wtab.index):
        for j, k in enumerate(wtab.columns):
            if abs(wtab.iloc[i, j]) < 1e-12:
                continue
            for which, arr, point in (("weight", Wb[:, i, j], wtab.iloc[i, j]),
                                      ("loading", Lb[:, i, j], load.iloc[i, j])):
                se = float(arr.std(ddof=1))
                t = point / se if se else np.nan
                rows.append({"Kind": which, "From": c, "To": k, "estimate": float(point),
                             "boot mean": float(arr.mean()), "boot SE": se, "t": float(t),
                             "p-value": float(2 * stats.norm.sf(abs(t))) if se else np.nan,
                             "lower": float(np.quantile(arr, a)), "upper": float(np.quantile(arr, 1 - a))})
    pm = paths.set_index(["From", "To"]) if len(paths) else pd.DataFrame()
    cols = list(wtab.columns)
    for y, xs in sm.items():
        i = cols.index(y)
        for x in xs:
            j = cols.index(x)
            arr = Pb[:, i, j]
            point = float(pm.loc[(x, y), "beta"]) if len(pm) else np.nan
            se = float(arr.std(ddof=1))
            t = point / se if se else np.nan
            rows.append({"Kind": "path", "From": x, "To": y, "estimate": point,
                         "boot mean": float(arr.mean()), "boot SE": se, "t": float(t),
                         "p-value": float(2 * stats.norm.sf(abs(t))) if se else np.nan,
                         "lower": float(np.quantile(arr, a)), "upper": float(np.quantile(arr, 1 - a))})
    out = pd.DataFrame(rows)
    out["significant"] = ~((out["lower"] <= 0) & (out["upper"] >= 0))
    out.attrs["samples"] = len(Pb)
    return out
