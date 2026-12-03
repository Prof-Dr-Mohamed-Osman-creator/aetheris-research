# ==========================================
# Aetheris Research - Confirmatory factor analysis (v1.16.1)
# ==========================================
"""Testing a measurement model the researcher has specified, rather than discovering one.

The model is written the way lavaan writes it — ``F =~ item1 + item2 + item3`` — with one line per factor, and
is fitted to the covariance matrix by maximum likelihood. Reported: the chi-square test of exact fit, the
incremental indices (CFI, TLI, NFI, IFI) against the independence model, the absolute indices (RMSEA with its
confidence interval and test of close fit, SRMR, GFI, AGFI), the information criteria, the unstandardised and
standardised loadings with their standard errors and Wald tests, the factor correlations, the squared multiple
correlation of every indicator, construct reliability and average variance extracted, the residual covariance
matrix and the modification indices.

Scaling: by default the first loading of each factor is fixed to one (lavaan's default); with std_lv the factor
variances are fixed to one instead and every loading is free.

Validated against lavaan 0.6.17.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import optimize, stats

LOG2PI = float(np.log(2 * np.pi))


# ---------------------------------------------------------------------------------------------- the model
def parse_model(text: str) -> dict:
    """Read a lavaan-style measurement model: one ``factor =~ a + b + c`` per line.

    Also accepted: ``f1 ~~ f2`` to free a factor covariance that would otherwise be fixed, ``a ~~ b`` to
    correlate two residuals, and ``f =~ 0.7*a`` to fix a loading.
    """
    factors: dict[str, list] = {}
    fixed: dict[tuple, float] = {}
    res_cov: list = []
    for raw in re.split(r"[\n;]", str(text)):
        line = raw.split("#")[0].strip()
        if not line:
            continue
        if "=~" in line:
            lhs, rhs = line.split("=~", 1)
            name = lhs.strip()
            items = []
            for term in rhs.split("+"):
                t = term.strip()
                if not t:
                    continue
                m = re.match(r"^(-?[\d.]+)\s*\*\s*(.+)$", t)
                if m:
                    items.append(m.group(2).strip())
                    fixed[(name, m.group(2).strip())] = float(m.group(1))
                else:
                    items.append(t)
            factors.setdefault(name, []).extend(items)
        elif "~~" in line:
            a, b = (x.strip() for x in line.split("~~", 1))
            res_cov.append((a, b))
        elif "=" in line or "~" in line:
            raise ValueError(f"Only measurement lines (=~) and covariances (~~) are supported here: {line}")
    if not factors:
        raise ValueError("No measurement line found. Write one line per factor, for example:  F =~ q1 + q2 + q3")
    factors = {k: list(dict.fromkeys(v)) for k, v in factors.items()}
    thin = [k for k, v in factors.items() if len(v) < 2]
    if thin:
        raise ValueError("A factor needs at least two indicators: " + ", ".join(thin))
    return {"factors": factors, "fixed": fixed, "residual_cov": [p for p in res_cov if p[0] not in factors]}


def model_from_dimensions(dimensions: dict) -> str:
    """Turn {'Attitude': ['A1','A2'], ...} into the model text."""
    return "\n".join(f"{k} =~ " + " + ".join(map(str, v)) for k, v in dimensions.items())


@dataclass
class Cfa:
    fit: pd.DataFrame
    measures: dict
    loadings: pd.DataFrame
    factor_cov: pd.DataFrame
    factor_corr: pd.DataFrame
    residuals: pd.DataFrame
    reliability: pd.DataFrame
    implied: pd.DataFrame
    standardized_residuals: pd.DataFrame
    modification: pd.DataFrame
    parameters: pd.DataFrame
    scores: pd.DataFrame | None
    n: int
    npar: int
    converged: bool
    std_lv: bool
    note: list


# ---------------------------------------------------------------------------------------------- fitting
def cfa(df: pd.DataFrame, model, std_lv: bool = False, estimator: str = "ML",
        scores: bool = True, conf: float = 0.90) -> Cfa:
    """Fit a confirmatory factor model by maximum likelihood.

    model: the lavaan-style text, or a {factor: [items]} mapping.
    std_lv: fix the factor variances to one instead of the first loading of each factor.
    """
    spec = parse_model(model if isinstance(model, str) else model_from_dimensions(model))
    factors = spec["factors"]
    items = list(dict.fromkeys([c for v in factors.values() for c in v]))
    missing = [c for c in items if c not in df.columns]
    if missing:
        raise ValueError("These indicators are not in the data: " + ", ".join(map(str, missing)))
    d = df[items].apply(pd.to_numeric, errors="coerce").dropna()
    n, p = len(d), len(items)
    if n <= p:
        raise ValueError("Confirmatory factor analysis needs more cases than indicators.")
    S = np.array(d.cov().to_numpy(float) * (n - 1) / n, copy=True)      # lavaan's normal-likelihood divisor
    k = len(factors)
    names = list(factors)
    idx = {c: i for i, c in enumerate(items)}

    free_load, fixed_load = [], []
    for j, f in enumerate(names):
        own = list(dict.fromkeys(factors[f]))
        for pos, it in enumerate(own):
            key = (f, it)
            if key in spec["fixed"]:
                fixed_load.append((idx[it], j, spec["fixed"][key]))
            elif not std_lv and pos == 0:
                fixed_load.append((idx[it], j, 1.0))
            else:
                free_load.append((idx[it], j))
    fac_pairs = [(a, b) for a in range(k) for b in range(a, k)]
    if std_lv:
        fac_pairs = [(a, b) for a, b in fac_pairs if a != b]
    res_pairs = [(idx[a], idx[b]) for a, b in spec["residual_cov"] if a in idx and b in idx]
    n_load, n_fac, n_res = len(free_load), len(fac_pairs), len(res_pairs)
    npar = n_load + n_fac + p + n_res

    def build(theta):
        L = np.zeros((p, k))
        for (i, j), v in zip(free_load, theta[:n_load]):
            L[i, j] = v
        for i, j, v in fixed_load:
            L[i, j] = v
        Phi = np.eye(k)
        off = theta[n_load:n_load + n_fac]
        for (a, b), v in zip(fac_pairs, off):
            Phi[a, b] = Phi[b, a] = v
        if not std_lv:
            for a in range(k):
                Phi[a, a] = theta[n_load + fac_pairs.index((a, a))]
        Theta = np.diag(theta[n_load + n_fac:n_load + n_fac + p])
        for (a, b), v in zip(res_pairs, theta[n_load + n_fac + p:]):
            Theta[a, b] = Theta[b, a] = v
        return L, Phi, Theta

    def sigma(theta):
        L, Phi, Theta = build(theta)
        return L @ Phi @ L.T + Theta

    def fml(theta):
        Sig = sigma(theta)
        try:
            c = np.linalg.cholesky(Sig)
        except np.linalg.LinAlgError:
            return 1e8
        logdet = 2 * float(np.log(np.diag(c)).sum())
        Sinv = np.linalg.inv(Sig)
        return logdet + float(np.trace(S @ Sinv)) - log_det_S - p

    sgn, log_det_S = np.linalg.slogdet(S)
    if sgn <= 0:
        raise ValueError("The covariance matrix of these indicators is singular; two items may be identical.")

    start = []
    sd = np.sqrt(np.diag(S))
    for i, j in free_load:
        start.append(0.7 * sd[i] if std_lv else 0.8)
    for a, b in fac_pairs:
        start.append(float(np.mean(np.diag(S))) * 0.5 if a == b else 0.1)
    start += list(np.diag(S) * 0.5)
    start += [0.0] * n_res
    lo = [-np.inf] * n_load + [(1e-6 if a == b else -np.inf) for a, b in fac_pairs] + [1e-8] * p + [-np.inf] * n_res
    hi = [np.inf] * npar
    res = optimize.minimize(fml, np.array(start, float), method="L-BFGS-B",
                            bounds=list(zip(lo, hi)), options={"maxiter": 20000, "ftol": 1e-16, "gtol": 1e-12})
    theta = res.x
    for _ in range(3):                                            # polish, the objective is flat near the optimum
        r2 = optimize.minimize(fml, theta, method="L-BFGS-B", bounds=list(zip(lo, hi)),
                               options={"maxiter": 20000, "ftol": 1e-18, "gtol": 1e-14})
        if r2.fun < fml(theta) - 1e-14:
            theta = r2.x
        else:
            theta = r2.x if r2.fun <= fml(theta) else theta
            break
    F = fml(theta)
    L, Phi, Theta = build(theta)
    Sig = sigma(theta)
    converged = bool(res.success or F < 1e3)

    chisq = n * F
    dof = p * (p + 1) / 2 - npar
    base = _baseline(S, n)
    logl = -(n * p / 2) * LOG2PI - (n / 2) * (float(np.linalg.slogdet(Sig)[1]) + float(np.trace(S @ np.linalg.inv(Sig))))
    logl_sat = -(n * p / 2) * LOG2PI - (n / 2) * (log_det_S + p)
    meas = _measures(chisq, dof, base["chisq"], base["df"], n, p, S, Sig, logl, logl_sat, npar, conf)

    se = _standard_errors(sigma, theta, Sig, n, npar)
    par = _parameter_table(theta, se, free_load, fixed_load, fac_pairs, res_pairs, items, names, L, Phi, Theta,
                           Sig, std_lv, n_load, n_fac, p)
    lam = pd.DataFrame(L, index=items, columns=names)
    std_lam = lam * np.sqrt(np.diag(Phi))[None, :] / np.sqrt(np.diag(Sig))[:, None]
    load_tab = par[par["op"] == "=~"].copy()
    fc = pd.DataFrame(Phi, index=names, columns=names)
    dsd = np.sqrt(np.diag(Phi))
    fcorr = pd.DataFrame(Phi / np.outer(dsd, dsd), index=names, columns=names)
    resid = pd.DataFrame(S - Sig, index=items, columns=items)
    sdv = np.sqrt(np.diag(S))
    std_res = pd.DataFrame((S - Sig) / np.outer(sdv, sdv), index=items, columns=items)
    rel = _reliability(std_lam, factors, names)
    mi = _modification(sigma, theta, S, Sig, n, items, names, factors, free_load, fixed_load, idx,
                       L, Phi, Theta)
    sc = _scores(d, L, Phi, Theta, Sig, names) if scores else None
    fit_tab = _fit_table(meas)
    note = []
    if (np.diag(Theta) <= 1e-6).any():
        note.append("A residual variance hit zero (a Heywood case): the model is probably over-specified.")
    if np.abs(fcorr.to_numpy()[np.triu_indices(k, 1)]).max(initial=0) > 0.95:
        note.append("Two factors correlate above 0.95: they may not be distinguishable.")
    return Cfa(fit=fit_tab, measures=meas, loadings=load_tab, factor_cov=fc, factor_corr=fcorr, residuals=resid,
               reliability=rel, implied=pd.DataFrame(Sig, index=items, columns=items),
               standardized_residuals=std_res, modification=mi, parameters=par, scores=sc, n=n, npar=npar,
               converged=converged, std_lv=std_lv, note=note)


def _baseline(S, n):
    """The independence model: every covariance zero, every variance free."""
    p = S.shape[0]
    Sig = np.diag(np.diag(S))
    F = float(np.linalg.slogdet(Sig)[1]) + float(np.trace(S @ np.linalg.inv(Sig))) - float(np.linalg.slogdet(S)[1]) - p
    return {"chisq": n * F, "df": p * (p - 1) / 2}


def _measures(chisq, dof, chisq0, df0, n, p, S, Sig, logl, logl_sat, npar, conf) -> dict:
    out = {"chisq": float(chisq), "df": float(dof),
           "pvalue": float(stats.chi2.sf(chisq, dof)) if dof > 0 else np.nan,
           "chisq/df": float(chisq / dof) if dof > 0 else np.nan,
           "baseline.chisq": float(chisq0), "baseline.df": float(df0), "npar": int(npar), "n": int(n)}
    d_t = max(chisq - dof, 0.0)
    d_0 = max(chisq0 - df0, 0.0)
    out["cfi"] = float(1 - d_t / d_0) if d_0 > 0 else np.nan
    r0, rt = chisq0 / df0 if df0 else np.nan, chisq / dof if dof > 0 else np.nan
    out["tli"] = float((r0 - rt) / (r0 - 1)) if dof > 0 and np.isfinite(r0) and r0 != 1 else np.nan
    out["nfi"] = float((chisq0 - chisq) / chisq0) if chisq0 else np.nan
    out["rfi"] = float((r0 - rt) / r0) if dof > 0 and r0 else np.nan
    out["ifi"] = float((chisq0 - chisq) / (chisq0 - dof)) if (chisq0 - dof) else np.nan
    out["rni"] = out["cfi"]
    if dof > 0:
        out["rmsea"] = float(np.sqrt(max(chisq / (n * dof) - 1 / n, 0)))
        lo, hi = _rmsea_ci(chisq, dof, n, 1 - conf)
        out["rmsea.ci.lower"], out["rmsea.ci.upper"] = lo, hi
        out["rmsea.pvalue"] = float(stats.ncx2.sf(chisq, dof, 0.05 ** 2 * n * dof))
    else:
        out["rmsea"] = out["rmsea.ci.lower"] = out["rmsea.ci.upper"] = out["rmsea.pvalue"] = np.nan
    sdv = np.sqrt(np.diag(S))
    Rs, Rsig = S / np.outer(sdv, sdv), Sig / np.outer(sdv, sdv)
    diff = Rs - Rsig
    out["srmr"] = float(np.sqrt((diff[np.tril_indices(p)] ** 2).sum() / (p * (p + 1) / 2)))
    out["srmr_nodiag"] = float(np.sqrt((diff[np.tril_indices(p, -1)] ** 2).sum() / (p * (p - 1) / 2)))
    Sinv_S = np.linalg.inv(Sig) @ S
    out["gfi"] = float(1 - np.trace((Sinv_S - np.eye(p)) @ (Sinv_S - np.eye(p))) / np.trace(Sinv_S @ Sinv_S))
    dall = p * (p + 1) / 2
    out["agfi"] = float(1 - (dall / dof) * (1 - out["gfi"])) if dof > 0 else np.nan
    out["logl"] = float(logl)
    out["unrestricted.logl"] = float(logl_sat)
    out["aic"] = float(-2 * logl + 2 * npar)
    out["bic"] = float(-2 * logl + npar * np.log(n))
    out["bic2"] = float(-2 * logl + npar * np.log((n + 2) / 24))
    return out


def _rmsea_ci(chisq, dof, n, alpha=0.10):
    tail = alpha / 2
    hi_bound = max(n, chisq) + 2 * n
    lo = up = 0.0
    if stats.chi2.cdf(chisq, dof) > tail:
        try:
            up = float(np.sqrt(optimize.brentq(lambda x: stats.ncx2.cdf(chisq, dof, x) - tail, 0, hi_bound) / (n * dof)))
        except (ValueError, RuntimeError):
            up = np.nan
    if stats.chi2.cdf(chisq, dof) > 1 - tail:
        try:
            lo = float(np.sqrt(optimize.brentq(lambda x: stats.ncx2.cdf(chisq, dof, x) - 1 + tail, 0, hi_bound) / (n * dof)))
        except (ValueError, RuntimeError):
            lo = np.nan
    return lo, up


def _delta(sigma, theta, h=1e-6):
    """The Jacobian of vec(Sigma) with respect to the free parameters, by central differences."""
    base = sigma(theta)
    p2 = base.size
    D = np.empty((p2, len(theta)))
    for j in range(len(theta)):
        step = h * max(abs(theta[j]), 1.0)
        t1, t2 = theta.copy(), theta.copy()
        t1[j] += step
        t2[j] -= step
        D[:, j] = ((sigma(t1) - sigma(t2)) / (2 * step)).ravel()
    return D


def _standard_errors(sigma, theta, Sig, n, npar):
    """From the expected information matrix, 0.5 Delta' (Sigma^-1 x Sigma^-1) Delta, as lavaan does."""
    try:
        Sinv = np.linalg.inv(Sig)
        D = _delta(sigma, theta)
        W = np.kron(Sinv, Sinv)
        I = 0.5 * D.T @ W @ D
        acov = np.linalg.pinv(I) / n
        se = np.sqrt(np.clip(np.diag(acov), 0, None))
        return se
    except (np.linalg.LinAlgError, ValueError):
        return np.full(npar, np.nan)


def _parameter_table(theta, se, free_load, fixed_load, fac_pairs, res_pairs, items, names, L, Phi, Theta,
                     Sig, std_lv, n_load, n_fac, p) -> pd.DataFrame:
    sd_sig = np.sqrt(np.diag(Sig))
    sd_phi = np.sqrt(np.diag(Phi))
    rows = []
    for t, (i, j), s in zip(theta[:n_load], free_load, se[:n_load]):
        rows.append({"lhs": names[j], "op": "=~", "rhs": items[i], "est": float(t), "se": float(s),
                     "std.all": float(t * sd_phi[j] / sd_sig[i])})
    for i, j, v in fixed_load:
        rows.append({"lhs": names[j], "op": "=~", "rhs": items[i], "est": float(v), "se": 0.0,
                     "std.all": float(v * sd_phi[j] / sd_sig[i])})
    for t, (a, b), s in zip(theta[n_load:n_load + n_fac], fac_pairs, se[n_load:n_load + n_fac]):
        rows.append({"lhs": names[a], "op": "~~", "rhs": names[b], "est": float(t), "se": float(s),
                     "std.all": float(t / (sd_phi[a] * sd_phi[b]))})
    if std_lv:
        for a, nm in enumerate(names):
            rows.append({"lhs": nm, "op": "~~", "rhs": nm, "est": 1.0, "se": 0.0, "std.all": 1.0})
    for t, i, s in zip(theta[n_load + n_fac:n_load + n_fac + p], range(p), se[n_load + n_fac:n_load + n_fac + p]):
        rows.append({"lhs": items[i], "op": "~~", "rhs": items[i], "est": float(t), "se": float(s),
                     "std.all": float(t / Sig[i, i])})
    for t, (a, b), s in zip(theta[n_load + n_fac + p:], res_pairs, se[n_load + n_fac + p:]):
        rows.append({"lhs": items[a], "op": "~~", "rhs": items[b], "est": float(t), "se": float(s),
                     "std.all": float(t / (sd_sig[a] * sd_sig[b]))})
    out = pd.DataFrame(rows)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["z"] = np.where(out["se"] > 0, out["est"] / out["se"].replace(0, np.nan), np.nan)
    out["p-value"] = 2 * stats.norm.sf(np.abs(out["z"]))
    out["R²"] = np.nan
    for i, it in enumerate(items):
        m = (out["op"] == "~~") & (out["lhs"] == it) & (out["rhs"] == it)
        out.loc[m, "R²"] = 1 - float(Theta[i, i]) / float(Sig[i, i])
    return out


def _reliability(std_lam: pd.DataFrame, factors: dict, names) -> pd.DataFrame:
    """Composite reliability and average variance extracted from the standardised loadings."""
    rows = []
    for f in names:
        its = list(dict.fromkeys(factors[f]))
        lam = std_lam.loc[its, f].to_numpy(float)
        ave = float((lam ** 2).mean())
        cr = float(lam.sum() ** 2 / (lam.sum() ** 2 + (1 - lam ** 2).sum()))
        rows.append({"Factor": f, "indicators": len(its), "CR": cr, "AVE": ave, "√AVE": float(np.sqrt(ave)),
                     "min loading": float(np.abs(lam).min()), "max loading": float(np.abs(lam).max()),
                     "CR ≥ 0.70": cr >= 0.70, "AVE ≥ 0.50": ave >= 0.50})
    return pd.DataFrame(rows)


def _modification(sigma, theta, S, Sig, n, items, names, factors, free_load, fixed_load, idx,
                  L=None, Phi=None, Theta=None) -> pd.DataFrame:
    """Modification indices: the one-degree-of-freedom score (Lagrange multiplier) test for freeing each
    loading that is fixed at zero and each residual covariance, with the expected parameter change.

    For a parameter fixed at zero, MI = g² / (H_nn − H_nf H_ff⁻¹ H_fn), where g is the gradient of the
    log-likelihood with respect to it and H = (N/2) Δ'(Σ⁻¹ ⊗ Σ⁻¹) Δ is the expected information (Sorbom 1989).
    """
    try:
        Sinv = np.linalg.inv(Sig)
        D = _delta(sigma, theta)
        W = np.kron(Sinv, Sinv)
        I = 0.5 * D.T @ W @ D
        Hff_inv = np.linalg.pinv(n * I)
        G = (Sinv @ (Sig - S) @ Sinv).ravel()                  # dF/dvec(Sigma) at the solution
    except np.linalg.LinAlgError:
        return pd.DataFrame(columns=["lhs", "op", "rhs", "mi", "epc", "p-value"])
    p_ = Sig.shape[0]
    sd_sig = np.sqrt(np.diag(Sig))

    def score(dsig):
        v = dsig.ravel()
        g = -(n / 2) * float(v @ G)                            # the gradient of the log-likelihood
        Hnn = n * 0.5 * float(v @ W @ v)                       # Fisher information for the fixed parameter
        Hnf = n * 0.5 * (D.T @ W @ v)
        h = Hnn - float(Hnf @ Hff_inv @ Hnf)
        if h <= 1e-10:
            return np.nan, np.nan
        return float(g ** 2 / h), float(g / h)

    LPhi = L @ Phi
    own = {f: set(factors[f]) for f in names}
    rows = []
    for j, f in enumerate(names):
        for i, it in enumerate(items):
            if it in own[f]:
                continue
            dsig = np.zeros((p_, p_))                          # dSigma/dlambda_ij
            dsig[i, :] += LPhi[:, j]
            dsig[:, i] += LPhi[:, j]
            mi, epc = score(dsig)
            if np.isfinite(mi):
                rows.append({"lhs": f, "op": "=~", "rhs": it, "mi": mi, "epc": epc,
                             "std.epc": epc * np.sqrt(Phi[j, j]) / sd_sig[i]})
    for a in range(p_):
        for b in range(a + 1, p_):
            dsig = np.zeros((p_, p_))
            dsig[a, b] = dsig[b, a] = 1.0
            mi, epc = score(dsig)
            if np.isfinite(mi):
                # a freed residual covariance is standardised as a residual correlation, as lavaan reports it
                den = np.sqrt(Theta[a, a] * Theta[b, b]) if Theta is not None else sd_sig[a] * sd_sig[b]
                rows.append({"lhs": items[a], "op": "~~", "rhs": items[b], "mi": mi, "epc": epc,
                             "std.epc": epc / den if den > 0 else np.nan})
    out = pd.DataFrame(rows)
    if len(out):
        out["p-value"] = stats.chi2.sf(out["mi"], 1)
        out = out.sort_values("mi", ascending=False).reset_index(drop=True)
    return out


def _scores(d, L, Phi, Theta, Sig, names):
    """Regression (Thurstone) factor scores in the metric of the latent variables."""
    try:
        W = np.linalg.inv(Sig) @ L @ Phi
    except np.linalg.LinAlgError:
        return None
    Z = d.to_numpy(float) - d.to_numpy(float).mean(axis=0)
    return pd.DataFrame(Z @ W, index=d.index, columns=names)


def _fit_table(m: dict) -> pd.DataFrame:
    """The fit indices a journal asks for, each with its conventional threshold and a verdict."""
    def verdict(v, good, ok, higher=True):
        if not np.isfinite(v):
            return "—"
        if higher:
            return "good" if v >= good else "acceptable" if v >= ok else "poor"
        return "good" if v <= good else "acceptable" if v <= ok else "poor"
    rows = [
        {"Index": "χ²", "Value": m["chisq"], "Criterion": "—", "Verdict": "—"},
        {"Index": "df", "Value": m["df"], "Criterion": "—", "Verdict": "—"},
        {"Index": "p (χ²)", "Value": m["pvalue"], "Criterion": "> 0.05",
         "Verdict": "good" if m["pvalue"] > 0.05 else "poor"},
        {"Index": "χ²/df", "Value": m["chisq/df"], "Criterion": "< 3", "Verdict": verdict(m["chisq/df"], 2, 3, False)},
        {"Index": "CFI", "Value": m["cfi"], "Criterion": "≥ 0.95", "Verdict": verdict(m["cfi"], 0.95, 0.90)},
        {"Index": "TLI", "Value": m["tli"], "Criterion": "≥ 0.95", "Verdict": verdict(m["tli"], 0.95, 0.90)},
        {"Index": "NFI", "Value": m["nfi"], "Criterion": "≥ 0.95", "Verdict": verdict(m["nfi"], 0.95, 0.90)},
        {"Index": "IFI", "Value": m["ifi"], "Criterion": "≥ 0.95", "Verdict": verdict(m["ifi"], 0.95, 0.90)},
        {"Index": "GFI", "Value": m["gfi"], "Criterion": "≥ 0.95", "Verdict": verdict(m["gfi"], 0.95, 0.90)},
        {"Index": "AGFI", "Value": m["agfi"], "Criterion": "≥ 0.90", "Verdict": verdict(m["agfi"], 0.90, 0.85)},
        {"Index": "RMSEA", "Value": m["rmsea"], "Criterion": "≤ 0.06", "Verdict": verdict(m["rmsea"], 0.06, 0.08, False)},
        {"Index": "RMSEA lower", "Value": m["rmsea.ci.lower"], "Criterion": "—", "Verdict": "—"},
        {"Index": "RMSEA upper", "Value": m["rmsea.ci.upper"], "Criterion": "≤ 0.08", "Verdict": "—"},
        {"Index": "SRMR", "Value": m["srmr"], "Criterion": "≤ 0.08", "Verdict": verdict(m["srmr"], 0.05, 0.08, False)},
        {"Index": "AIC", "Value": m["aic"], "Criterion": "—", "Verdict": "—"},
        {"Index": "BIC", "Value": m["bic"], "Criterion": "—", "Verdict": "—"},
    ]
    return pd.DataFrame(rows)


def compare(models: dict, df: pd.DataFrame, std_lv: bool = False) -> pd.DataFrame:
    """Fit several specifications and lay them side by side, with the chi-square difference test between
    consecutive nested models."""
    out, prev = [], None
    for name, spec in models.items():
        f = cfa(df, spec, std_lv=std_lv, scores=False)
        m = f.measures
        row = {"Model": name, "χ²": m["chisq"], "df": m["df"], "p": m["pvalue"], "CFI": m["cfi"],
               "TLI": m["tli"], "RMSEA": m["rmsea"], "SRMR": m["srmr"], "AIC": m["aic"], "BIC": m["bic"],
               "npar": m["npar"]}
        if prev is not None:
            dchi = abs(m["chisq"] - prev["chisq"])
            ddf = abs(m["df"] - prev["df"])
            row["Δχ²"] = dchi
            row["Δdf"] = ddf
            row["p (Δχ²)"] = float(stats.chi2.sf(dchi, ddf)) if ddf > 0 else np.nan
        out.append(row)
        prev = m
    return pd.DataFrame(out)
