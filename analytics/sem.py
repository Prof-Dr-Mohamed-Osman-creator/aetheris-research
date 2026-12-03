# ==========================================
# Aetheris Research - Structural equation modelling and path analysis (v1.17)
# ==========================================
"""Measurement and structure in one model: what the latent variables are, and how they act on one another.

The model is written the way lavaan writes it:

    Efficacy  =~ e1 + e2 + e3          # a latent variable and its indicators
    Knowledge =~ k1 + k2 + k3
    Adoption  =~ a1 + a2 + a3
    Knowledge ~ Efficacy               # a structural path
    Adoption  ~ Efficacy + Knowledge
    e1 ~~ e2                           # a correlated pair of residuals
    indirect := a*b                    # a parameter defined from the others

Observed variables may be used directly in the structural part, so path analysis is the same engine with no
measurement model, and a latent mediation model is the same engine with one. Estimation is by maximum
likelihood on the covariance matrix, in the all-y LISREL form

    Σ(θ) = Λ (I − B)⁻¹ Ψ (I − B)⁻ᵀ Λᵀ + Θ

Reported: the chi-square test of exact fit and the whole family of fit indices (CFI, TLI, NFI, RFI, IFI, GFI,
AGFI, RMSEA with its interval and test of close fit, SRMR, AIC, BIC); every free parameter with its standard
error from the expected information matrix, its Wald test and its standardised value; the squared multiple
correlation of every endogenous variable; the direct, indirect and total effect of each variable on each other
with delta-method and bootstrap intervals; user-defined parameters; the residual matrix; and the modification
indices.

Validated against lavaan 0.6.17.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import optimize, stats

LOG2PI = float(np.log(2 * np.pi))


# ---------------------------------------------------------------------------------------------- the model
def parse(text: str) -> dict:
    """Read a lavaan-style model. Returns the measurement lines, the regressions, the freed covariances,
    the fixed values and the defined parameters."""
    meas: dict[str, list] = {}
    reg: dict[str, list] = {}
    cov: list = []
    fixed: dict = {}
    defined: list = []
    labels: dict = {}
    for raw in re.split(r"[\n;]", str(text)):
        line = raw.split("#")[0].strip()
        if not line:
            continue
        if ":=" in line:
            name, expr = (p.strip() for p in line.split(":=", 1))
            defined.append((name, expr))
        elif "=~" in line:
            lhs, rhs = line.split("=~", 1)
            name = lhs.strip()
            for term in rhs.split("+"):
                t = term.strip()
                if not t:
                    continue
                val, lab, var = _term(t)
                meas.setdefault(name, []).append(var)
                if val is not None:
                    fixed[("load", name, var)] = val
                if lab:
                    labels[("load", name, var)] = lab
        elif "~~" in line:
            a, b = (x.strip() for x in line.split("~~", 1))
            val, lab, b = _term(b)
            cov.append((a, b))
            if val is not None:
                fixed[("cov", a, b)] = val
            if lab:
                labels[("cov", a, b)] = lab
        elif "~" in line:
            lhs, rhs = line.split("~", 1)
            y = lhs.strip()
            for term in rhs.split("+"):
                t = term.strip()
                if not t or t == "1":
                    continue
                val, lab, var = _term(t)
                reg.setdefault(y, []).append(var)
                if val is not None:
                    fixed[("path", y, var)] = val
                if lab:
                    labels[("path", y, var)] = lab
        else:
            raise ValueError(f"Could not read this line of the model: {line}")
    if not meas and not reg:
        raise ValueError("The model has no measurement line (=~) and no regression (~).")
    meas = {k: list(dict.fromkeys(v)) for k, v in meas.items()}
    thin = [k for k, v in meas.items() if len(v) < 2]
    if thin:
        raise ValueError("A latent variable needs at least two indicators: " + ", ".join(thin))
    return {"measurement": meas, "regressions": reg, "covariances": cov, "fixed": fixed,
            "labels": labels, "defined": defined}


def _term(t: str):
    """Split 'a*x', '0.8*x' or 'x' into (fixed value, label, variable)."""
    m = re.match(r"^\s*([A-Za-z_][\w.]*|-?[\d.]+)\s*\*\s*(.+)$", t)
    if not m:
        return None, None, t.strip()
    head, var = m.group(1), m.group(2).strip()
    try:
        return float(head), None, var
    except ValueError:
        return None, head, var


def path_model(outcomes: dict) -> str:
    """Turn {'y': ['x1','x2'], 'm': ['x1']} into the model text of a path analysis."""
    return "\n".join(f"{k} ~ " + " + ".join(map(str, v)) for k, v in outcomes.items())


@dataclass
class Sem:
    fit: pd.DataFrame
    measures: dict
    parameters: pd.DataFrame
    loadings: pd.DataFrame
    paths: pd.DataFrame
    effects: pd.DataFrame
    defined: pd.DataFrame
    r2: pd.DataFrame
    covariances: pd.DataFrame
    residuals: pd.DataFrame
    standardized_residuals: pd.DataFrame
    implied: pd.DataFrame
    modification: pd.DataFrame
    reliability: pd.DataFrame
    scores: pd.DataFrame | None
    nodes: list
    latent: list
    endogenous: list
    n: int
    npar: int
    converged: bool
    std_lv: bool
    note: list = field(default_factory=list)


# ---------------------------------------------------------------------------------------------- fitting
def sem(df: pd.DataFrame, model, std_lv: bool = False, scores: bool = True, conf: float = 0.90,
        n_boot: int = 0, seed: int = 1, fix_x: bool = True) -> Sem:
    """Fit a structural equation model (or a path model) by maximum likelihood.

    std_lv fixes the variance of every latent variable to one instead of its first loading.
    n_boot, if given, adds percentile bootstrap intervals for the indirect and total effects.
    fix_x treats purely exogenous observed variables as fixed, as lavaan's sem() does by default.
    """
    spec = parse(model if isinstance(model, str) else path_model(model))
    meas, reg = spec["measurement"], spec["regressions"]
    latent = list(meas)
    indicators = [c for v in meas.values() for c in v]
    in_struct = list(dict.fromkeys(list(reg) + [v for vv in reg.values() for v in vv]))
    observed_nodes = [v for v in in_struct if v not in latent]
    unknown = [v for v in observed_nodes if v not in df.columns]
    if unknown:
        raise ValueError("These variables are not in the data: " + ", ".join(map(str, unknown)))
    missing = [c for c in indicators if c not in df.columns]
    if missing:
        raise ValueError("These indicators are not in the data: " + ", ".join(map(str, missing)))
    items = list(dict.fromkeys(indicators + observed_nodes))
    d = df[items].apply(pd.to_numeric, errors="coerce").dropna()
    n, p = len(d), len(items)
    if n <= p:
        raise ValueError("The model needs more cases than observed variables.")
    nodes = latent + observed_nodes                                  # the all-y vector of latent variables
    m = len(nodes)
    ni = {v: i for i, v in enumerate(items)}
    nj = {v: j for j, v in enumerate(nodes)}
    S = np.array(d.cov().to_numpy(float) * (n - 1) / n, copy=True)
    sgn, log_det_S = np.linalg.slogdet(S)
    if sgn <= 0:
        raise ValueError("The covariance matrix of these variables is singular; two of them may be identical.")

    # ---- which parameters are free
    free_load, fixed_load = [], []
    for f in latent:
        for pos, it in enumerate(meas[f]):
            key = ("load", f, it)
            if key in spec["fixed"]:
                fixed_load.append((ni[it], nj[f], spec["fixed"][key]))
            elif not std_lv and pos == 0:
                fixed_load.append((ni[it], nj[f], 1.0))
            else:
                free_load.append((ni[it], nj[f]))
    for v in observed_nodes:                                         # a single-indicator node loads 1 on itself
        fixed_load.append((ni[v], nj[v], 1.0))
    free_path, fixed_path = [], []
    for y, xs in reg.items():
        for x in xs:
            key = ("path", y, x)
            if key in spec["fixed"]:
                fixed_path.append((nj[y], nj[x], spec["fixed"][key]))
            else:
                free_path.append((nj[y], nj[x]))
    endogenous = [v for v in nodes if v in reg]
    exogenous = [v for v in nodes if v not in reg]
    exo_obs = [v for v in exogenous if v in observed_nodes]
    psi_diag = [nj[v] for v in nodes]
    if std_lv:
        # lavaan's std.lv fixes the diagonal of Psi to one for every latent variable — the variance of an
        # exogenous latent and the residual variance of an endogenous one alike.
        psi_diag = [nj[v] for v in nodes if v not in latent]
    psi_off = []
    for a, b in spec["covariances"]:
        if a in nj and b in nj:
            psi_off.append((nj[a], nj[b]))
    auto = [(nj[a], nj[b]) for i, a in enumerate(exogenous) for b in exogenous[i + 1:]
            if (nj[a], nj[b]) not in psi_off and (nj[b], nj[a]) not in psi_off]
    psi_off += auto
    theta_free = [ni[c] for c in items if c in indicators]
    theta_off = [(ni[a], ni[b]) for a, b in spec["covariances"] if a in ni and b in ni]
    nL, nP, nPsiD, nPsiO, nTh, nThO = (len(free_load), len(free_path), len(psi_diag), len(psi_off),
                                       len(theta_free), len(theta_off))
    npar = nL + nP + nPsiD + nPsiO + nTh + nThO
    if fix_x and exo_obs:
        # lavaan's sem() conditions on purely exogenous observed variables, so their (co)variances are not
        # counted as free parameters even though they are estimated at their sample values.
        n_fixed_x = len(exo_obs) + sum(1 for a, b in psi_off
                                       if nodes[a] in exo_obs and nodes[b] in exo_obs)
    else:
        n_fixed_x = 0

    def build(theta):
        L = np.zeros((p, m))
        for (i, j), v in zip(free_load, theta[:nL]):
            L[i, j] = v
        for i, j, v in fixed_load:
            L[i, j] = v
        B = np.zeros((m, m))
        for (i, j), v in zip(free_path, theta[nL:nL + nP]):
            B[i, j] = v
        for i, j, v in fixed_path:
            B[i, j] = v
        Psi = np.zeros((m, m))
        for j, v in zip(psi_diag, theta[nL + nP:nL + nP + nPsiD]):
            Psi[j, j] = v
        if std_lv:
            for v in latent:
                Psi[nj[v], nj[v]] = 1.0
        off = theta[nL + nP + nPsiD:nL + nP + nPsiD + nPsiO]
        for (a, b), v in zip(psi_off, off):
            Psi[a, b] = Psi[b, a] = v
        Theta = np.zeros((p, p))
        for i, v in zip(theta_free, theta[nL + nP + nPsiD + nPsiO:nL + nP + nPsiD + nPsiO + nTh]):
            Theta[i, i] = v
        for (a, b), v in zip(theta_off, theta[nL + nP + nPsiD + nPsiO + nTh:]):
            Theta[a, b] = Theta[b, a] = v
        return L, B, Psi, Theta

    def sigma(theta):
        L, B, Psi, Theta = build(theta)
        IB = np.linalg.inv(np.eye(m) - B)
        return L @ IB @ Psi @ IB.T @ L.T + Theta

    def fml(theta):
        try:
            Sig = sigma(theta)
            c = np.linalg.cholesky(Sig)
        except np.linalg.LinAlgError:
            return 1e8
        logdet = 2 * float(np.log(np.diag(c)).sum())
        return logdet + float(np.trace(S @ np.linalg.inv(Sig))) - log_det_S - p

    sd = np.sqrt(np.diag(S))
    start = ([0.7 * float(sd.mean()) if std_lv else 0.8] * nL
             + [0.1] * nP
             + [float(np.mean(np.diag(S))) * (0.5 if nodes[j] in latent else 1.0) for j in psi_diag]
             + [0.05 * float(np.mean(np.diag(S)))] * nPsiO
             + list(np.diag(S)[theta_free] * 0.5)
             + [0.0] * nThO)
    lo = ([-np.inf] * (nL + nP) + [1e-8] * nPsiD + [-np.inf] * nPsiO + [1e-10] * nTh + [-np.inf] * nThO)
    bounds = list(zip(lo, [np.inf] * npar))
    best = None
    for jitter in (0.0, 0.25, 0.6):
        x0 = np.array(start, float) * (1 + jitter * np.array([0.5, -0.4, 0.3, -0.2] * (npar // 4 + 1))[:npar])
        x0 = np.clip(x0, [b[0] if np.isfinite(b[0]) else -np.inf for b in bounds], None)
        r = optimize.minimize(fml, x0, method="L-BFGS-B", bounds=bounds,
                              options={"maxiter": 40000, "ftol": 1e-17, "gtol": 1e-13, "maxfun": 80000})
        if best is None or r.fun < best.fun:
            best = r
        if best.fun < 1e-6:
            break
    theta = best.x
    for _ in range(4):
        r2 = optimize.minimize(fml, theta, method="L-BFGS-B", bounds=bounds,
                               options={"maxiter": 40000, "ftol": 1e-18, "gtol": 1e-15})
        if r2.fun < fml(theta) - 1e-15:
            theta = r2.x
        else:
            theta = r2.x if r2.fun <= fml(theta) else theta
            break
    F = fml(theta)
    L, B, Psi, Theta = build(theta)
    Sig = sigma(theta)
    IB = np.linalg.inv(np.eye(m) - B)

    chisq = n * F
    if n_fixed_x:
        # with the exogenous observed variables held fixed, their own moments are not modelled, so neither the
        # moments nor the parameters that reproduce them are counted — this is what lavaan's sem() does.
        q = len(exo_obs)
        dof = (p * (p + 1) / 2 - q * (q + 1) / 2) - (npar - n_fixed_x)
    else:
        dof = p * (p + 1) / 2 - npar
    base = _baseline(S, n, exo_obs, items, fix_x and bool(exo_obs))
    logl = -(n * p / 2) * LOG2PI - (n / 2) * (float(np.linalg.slogdet(Sig)[1])
                                              + float(np.trace(S @ np.linalg.inv(Sig))))
    logl_sat = -(n * p / 2) * LOG2PI - (n / 2) * (log_det_S + p)
    meas_dict = _measures(chisq, dof, base["chisq"], base["df"], n, p, S, Sig, logl, logl_sat,
                          npar - n_fixed_x, conf, exo_obs, items, fix_x)
    se, acov = _standard_errors(sigma, theta, Sig, n, npar)
    par = _parameters(theta, se, free_load, fixed_load, free_path, fixed_path, psi_diag, psi_off,
                      theta_free, theta_off, items, nodes, latent, reg, L, B, Psi, Theta, Sig, IB,
                      std_lv, nL, nP, nPsiD, nPsiO, nTh, spec["labels"])
    if fix_x and exo_obs:
        # the exogenous moments are conditioned on, not estimated: lavaan reports them without inference
        ex = set(exo_obs)
        held = ((par["op"] == "~~") & par["lhs"].isin(ex) & par["rhs"].isin(ex))
        par.loc[held, ["se", "z", "p-value", "lower", "upper"]] = [0.0, np.nan, np.nan, np.nan, np.nan]
        par.loc[held, "free"] = False
    eff = _effects(B, IB, nodes, reg, sigma, theta, acov, Psi, L, Sig, free_path, nL, nP, n)
    defined = _defined(spec["defined"], par, sigma, theta, acov, free_path, free_load, nodes, items, nL, nP)
    r2_tab = _r2(nodes, reg, L, B, Psi, IB, items, ni, nj, Theta, Sig, latent)
    rel = _reliability(L, Psi, IB, Theta, Sig, meas, latent, items, ni, nj)
    resid = pd.DataFrame(S - Sig, index=items, columns=items)
    sdv = np.sqrt(np.diag(S))
    std_res = pd.DataFrame((S - Sig) / np.outer(sdv, sdv), index=items, columns=items)
    mi = _modification(sigma, theta, S, Sig, n, items, nodes, L, B, Psi, IB, Theta, meas, reg, latent,
                       ni, nj, free_load, free_path)
    sc = _scores(d, L, IB, Psi, Theta, Sig, nodes) if scores else None
    note = []
    if (np.diag(Theta)[theta_free] <= 1e-6).any():
        note.append("A measurement residual hit zero (a Heywood case): the model may be over-specified.")
    if np.diag(Psi).min() <= 1e-6:
        note.append("A disturbance variance hit zero: check the structural part for an impossible path.")
    if not (best.success or F < 1e3):
        note.append("The optimiser did not report convergence; treat the estimates with caution.")
    boots = None
    if n_boot:
        boots = _bootstrap(d, model, std_lv, n_boot, seed, fix_x)
        eff = _merge_boot(eff, boots, conf)
    return Sem(fit=_fit_table(meas_dict), measures=meas_dict, parameters=par,
               loadings=par[par["op"] == "=~"].reset_index(drop=True),
               paths=par[par["op"] == "~"].reset_index(drop=True), effects=eff, defined=defined, r2=r2_tab,
               covariances=par[par["op"] == "~~"].reset_index(drop=True), residuals=resid,
               standardized_residuals=std_res, implied=pd.DataFrame(Sig, index=items, columns=items),
               modification=mi, reliability=rel, scores=sc, nodes=nodes, latent=latent,
               endogenous=endogenous, n=n, npar=int(npar - n_fixed_x),
               converged=bool(best.success or F < 1e3), std_lv=std_lv, note=note)


# ---------------------------------------------------------------------------------------------- pieces
def _baseline(S, n, exo_obs, items, fix_x):
    """The independence model. With fixed exogenous variables their own moments are not modelled, so the
    baseline leaves the block among them saturated, as lavaan does."""
    p = S.shape[0]
    Sig = np.diag(np.diag(S))
    free = p * (p - 1) / 2
    if fix_x and exo_obs:
        idx = [items.index(v) for v in exo_obs]
        Sig[np.ix_(idx, idx)] = S[np.ix_(idx, idx)]
        q = len(idx)
        free = p * (p - 1) / 2 - q * (q - 1) / 2
    F = (float(np.linalg.slogdet(Sig)[1]) + float(np.trace(S @ np.linalg.inv(Sig)))
         - float(np.linalg.slogdet(S)[1]) - p)
    return {"chisq": n * F, "df": free}


def _measures(chisq, dof, chisq0, df0, n, p, S, Sig, logl, logl_sat, npar, conf, exo_obs, items, fix_x):
    out = {"chisq": float(chisq), "df": float(dof),
           "pvalue": float(stats.chi2.sf(chisq, dof)) if dof > 0 else np.nan,
           "chisq/df": float(chisq / dof) if dof > 0 else np.nan,
           "baseline.chisq": float(chisq0), "baseline.df": float(df0), "npar": int(npar), "n": int(n)}
    d_t, d_0 = max(chisq - dof, 0.0), max(chisq0 - df0, 0.0)
    out["cfi"] = float(1 - d_t / d_0) if d_0 > 0 else np.nan
    r0 = chisq0 / df0 if df0 else np.nan
    rt = chisq / dof if dof > 0 else np.nan
    out["tli"] = float((r0 - rt) / (r0 - 1)) if dof > 0 and np.isfinite(r0) and r0 != 1 else np.nan
    out["nfi"] = float((chisq0 - chisq) / chisq0) if chisq0 else np.nan
    out["rfi"] = float((r0 - rt) / r0) if dof > 0 and r0 else np.nan
    out["ifi"] = float((chisq0 - chisq) / (chisq0 - dof)) if (chisq0 - dof) else np.nan
    out["rni"] = out["cfi"]
    if dof > 0:
        out["rmsea"] = float(np.sqrt(max(chisq / (n * dof) - 1 / n, 0)))
        out["rmsea.ci.lower"], out["rmsea.ci.upper"] = _rmsea_ci(chisq, dof, n, 1 - conf)
        out["rmsea.pvalue"] = float(stats.ncx2.sf(chisq, dof, 0.05 ** 2 * n * dof))
    else:
        for k in ("rmsea", "rmsea.ci.lower", "rmsea.ci.upper", "rmsea.pvalue"):
            out[k] = np.nan
    sdv = np.sqrt(np.diag(S))
    diff = (S - Sig) / np.outer(sdv, sdv)
    keep = np.ones(p, bool)
    if fix_x and exo_obs:
        for v in exo_obs:
            keep[items.index(v)] = False
    sub = diff[np.ix_(keep, keep)] if keep.any() else diff
    q = sub.shape[0]
    out["srmr"] = float(np.sqrt((sub[np.tril_indices(q)] ** 2).sum() / (q * (q + 1) / 2)))
    out["srmr_nodiag"] = float(np.sqrt((sub[np.tril_indices(q, -1)] ** 2).sum() / (q * (q - 1) / 2))) \
        if q > 1 else np.nan
    SiS = np.linalg.inv(Sig) @ S
    out["gfi"] = float(1 - np.trace((SiS - np.eye(p)) @ (SiS - np.eye(p))) / np.trace(SiS @ SiS))
    out["agfi"] = float(1 - (p * (p + 1) / 2 / dof) * (1 - out["gfi"])) if dof > 0 else np.nan
    out["logl"] = float(logl)
    out["unrestricted.logl"] = float(logl_sat)
    out["aic"] = float(-2 * logl + 2 * npar)
    out["bic"] = float(-2 * logl + npar * np.log(n))
    out["bic2"] = float(-2 * logl + npar * np.log((n + 2) / 24))
    return out


def _rmsea_ci(chisq, dof, n, alpha=0.10):
    tail = alpha / 2
    hi_b = max(n, chisq) + 2 * n
    lo = up = 0.0
    if stats.chi2.cdf(chisq, dof) > tail:
        try:
            up = float(np.sqrt(optimize.brentq(lambda x: stats.ncx2.cdf(chisq, dof, x) - tail, 0, hi_b)
                               / (n * dof)))
        except (ValueError, RuntimeError):
            up = np.nan
    if stats.chi2.cdf(chisq, dof) > 1 - tail:
        try:
            lo = float(np.sqrt(optimize.brentq(lambda x: stats.ncx2.cdf(chisq, dof, x) - 1 + tail, 0, hi_b)
                               / (n * dof)))
        except (ValueError, RuntimeError):
            lo = np.nan
    return lo, up


def _delta(sigma, theta, h=1e-6):
    base = sigma(theta)
    D = np.empty((base.size, len(theta)))
    for j in range(len(theta)):
        step = h * max(abs(theta[j]), 1.0)
        t1, t2 = theta.copy(), theta.copy()
        t1[j] += step
        t2[j] -= step
        D[:, j] = ((sigma(t1) - sigma(t2)) / (2 * step)).ravel()
    return D


def _standard_errors(sigma, theta, Sig, n, npar):
    try:
        Sinv = np.linalg.inv(Sig)
        D = _delta(sigma, theta)
        W = np.kron(Sinv, Sinv)
        info = 0.5 * D.T @ W @ D
        acov = np.linalg.pinv(info) / n
        return np.sqrt(np.clip(np.diag(acov), 0, None)), acov
    except (np.linalg.LinAlgError, ValueError):
        return np.full(npar, np.nan), np.full((npar, npar), np.nan)


def _parameters(theta, se, free_load, fixed_load, free_path, fixed_path, psi_diag, psi_off, theta_free,
                theta_off, items, nodes, latent, reg, L, B, Psi, Theta, Sig, IB, std_lv, nL, nP, nPsiD,
                nPsiO, nTh, labels):
    """Every parameter with its standard error, Wald test and standardised value.

    The standardisation is lavaan's std.all: each coefficient is multiplied by the standard deviation of the
    variable it comes from and divided by that of the variable it goes to, using the model-implied variances.
    """
    V = IB @ Psi @ IB.T                                              # implied covariance of the latent vector
    sd_eta = np.sqrt(np.clip(np.diag(V), 1e-300, None))
    sd_obs = np.sqrt(np.diag(Sig))
    rows = []

    def lab(key):
        return labels.get(key, "")

    for t, (i, j), s in zip(theta[:nL], free_load, se[:nL]):
        rows.append({"lhs": nodes[j], "op": "=~", "rhs": items[i], "label": lab(("load", nodes[j], items[i])),
                     "est": float(t), "se": float(s), "std.all": float(t * sd_eta[j] / sd_obs[i]),
                     "std.lv": float(t * sd_eta[j]), "free": True})
    for i, j, v in fixed_load:
        if nodes[j] in latent:
            rows.append({"lhs": nodes[j], "op": "=~", "rhs": items[i], "label": "", "est": float(v),
                         "se": 0.0, "std.all": float(v * sd_eta[j] / sd_obs[i]),
                         "std.lv": float(v * sd_eta[j]), "free": False})
    for t, (i, j), s in zip(theta[nL:nL + nP], free_path, se[nL:nL + nP]):
        rows.append({"lhs": nodes[i], "op": "~", "rhs": nodes[j], "label": lab(("path", nodes[i], nodes[j])),
                     "est": float(t), "se": float(s), "std.all": float(t * sd_eta[j] / sd_eta[i]),
                     "std.lv": float(t * sd_eta[j] / sd_eta[i]), "free": True})
    for i, j, v in fixed_path:
        rows.append({"lhs": nodes[i], "op": "~", "rhs": nodes[j], "label": "", "est": float(v), "se": 0.0,
                     "std.all": float(v * sd_eta[j] / sd_eta[i]), "std.lv": np.nan, "free": False})
    for t, j, s in zip(theta[nL + nP:nL + nP + nPsiD], psi_diag, se[nL + nP:nL + nP + nPsiD]):
        rows.append({"lhs": nodes[j], "op": "~~", "rhs": nodes[j], "label": "", "est": float(t),
                     "se": float(s), "std.all": float(t / V[j, j]), "std.lv": float(t / V[j, j]), "free": True})
    if std_lv:
        for v in latent:
            j = nodes.index(v)
            rows.append({"lhs": v, "op": "~~", "rhs": v, "label": "", "est": 1.0, "se": 0.0,
                         "std.all": float(1.0 / V[j, j]), "std.lv": float(1.0 / V[j, j]), "free": False})
    base = nL + nP + nPsiD
    for t, (a, b), s in zip(theta[base:base + nPsiO], psi_off, se[base:base + nPsiO]):
        rows.append({"lhs": nodes[a], "op": "~~", "rhs": nodes[b], "label": "", "est": float(t),
                     "se": float(s), "std.all": float(t / (sd_eta[a] * sd_eta[b])),
                     "std.lv": float(t / (sd_eta[a] * sd_eta[b])), "free": True})
    base += nPsiO
    for t, i, s in zip(theta[base:base + nTh], theta_free, se[base:base + nTh]):
        rows.append({"lhs": items[i], "op": "~~", "rhs": items[i], "label": "", "est": float(t),
                     "se": float(s), "std.all": float(t / Sig[i, i]), "std.lv": float(t), "free": True})
    base += nTh
    for t, (a, b), s in zip(theta[base:], theta_off, se[base:]):
        rows.append({"lhs": items[a], "op": "~~", "rhs": items[b], "label": "", "est": float(t),
                     "se": float(s), "std.all": float(t / (sd_obs[a] * sd_obs[b])), "std.lv": float(t),
                     "free": True})
    out = pd.DataFrame(rows)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["z"] = np.where(out["se"] > 0, out["est"] / out["se"].replace(0, np.nan), np.nan)
    out["p-value"] = 2 * stats.norm.sf(np.abs(out["z"]))
    zc = stats.norm.ppf(0.975)
    out["lower"] = out["est"] - zc * out["se"]
    out["upper"] = out["est"] + zc * out["se"]
    return out


def _effects(B, IB, nodes, reg, sigma, theta, acov, Psi, L, Sig, free_path, nL, nP, n) -> pd.DataFrame:
    """Direct, indirect and total effects of every node on every other, with delta-method standard errors.

    The total effects are the off-diagonal of (I − B)⁻¹, the direct effects are B, and the indirect effects
    are the difference — every route that passes through at least one other variable.
    """
    m = len(nodes)
    total = IB - np.eye(m)
    indirect = total - B
    V = IB @ Psi @ IB.T
    sd = np.sqrt(np.clip(np.diag(V), 1e-300, None))

    def grads(fn):
        """Gradient of a scalar function of the path block, by central differences on the free paths."""
        g = np.zeros(len(theta))
        for k in range(nL, nL + nP):
            h = 1e-6 * max(abs(theta[k]), 1.0)
            t1, t2 = theta.copy(), theta.copy()
            t1[k] += h
            t2[k] -= h
            g[k] = (fn(t1) - fn(t2)) / (2 * h)
        return g

    def block(t):
        Bb = np.zeros((m, m))
        for (i, j), v in zip(free_path, t[nL:nL + nP]):
            Bb[i, j] = v
        return np.linalg.inv(np.eye(m) - Bb) - np.eye(m)

    rows = []
    for i, to in enumerate(nodes):
        for j, frm in enumerate(nodes):
            if i == j or abs(total[i, j]) < 1e-12:
                continue
            se_t = se_i = np.nan
            if np.isfinite(acov).all():
                gt = grads(lambda t, i=i, j=j: float(block(t)[i, j]))
                se_t = float(np.sqrt(max(gt @ acov @ gt, 0)))
                gi = grads(lambda t, i=i, j=j: float(block(t)[i, j]) - float(_bmat(t, free_path, m, nL)[i, j]))
                se_i = float(np.sqrt(max(gi @ acov @ gi, 0)))
            rows.append({"From": frm, "To": to, "direct": float(B[i, j]), "indirect": float(indirect[i, j]),
                         "total": float(total[i, j]), "SE (total)": se_t, "SE (indirect)": se_i,
                         "std total": float(total[i, j] * sd[j] / sd[i]),
                         "std indirect": float(indirect[i, j] * sd[j] / sd[i]),
                         "std direct": float(B[i, j] * sd[j] / sd[i])})
    out = pd.DataFrame(rows)
    if len(out):
        for which in ("total", "indirect"):
            z = out[which] / out[f"SE ({which})"].replace(0, np.nan)
            out[f"z ({which})"] = z
            out[f"p ({which})"] = 2 * stats.norm.sf(np.abs(z))
        out = out.sort_values(["From", "To"]).reset_index(drop=True)
    return out


def _bmat(t, free_path, m, nL):
    B = np.zeros((m, m))
    for (i, j), v in zip(free_path, t[nL:nL + len(free_path)]):
        B[i, j] = v
    return B


def _defined(defs, par, sigma, theta, acov, free_path, free_load, nodes, items, nL, nP) -> pd.DataFrame:
    """Parameters the user defines with ':=', with delta-method standard errors."""
    if not defs:
        return pd.DataFrame(columns=["Parameter", "expression", "est", "se", "z", "p-value", "lower", "upper"])
    named = {r["label"]: k for k, r in par.iterrows() if r.get("label")}
    index = {}
    for lab, k in named.items():
        row = par.loc[k]
        if row["op"] == "~":
            key = (nodes.index(row["lhs"]), nodes.index(row["rhs"]))
            if key in free_path:
                index[lab] = nL + free_path.index(key)
        elif row["op"] == "=~":
            key = (items.index(row["rhs"]), nodes.index(row["lhs"]))
            if key in free_load:
                index[lab] = free_load.index(key)

    def value(t, expr):
        env = {lab: float(t[i]) for lab, i in index.items()}
        return float(eval(expr, {"__builtins__": {}}, env))                      # noqa: S307

    rows = []
    zc = stats.norm.ppf(0.975)
    for name, expr in defs:
        try:
            est = value(theta, expr)
        except Exception:                                                        # noqa: BLE001
            rows.append({"Parameter": name, "expression": expr, "est": np.nan, "se": np.nan,
                         "z": np.nan, "p-value": np.nan, "lower": np.nan, "upper": np.nan})
            continue
        g = np.zeros(len(theta))
        for i in index.values():
            h = 1e-6 * max(abs(theta[i]), 1.0)
            t1, t2 = theta.copy(), theta.copy()
            t1[i] += h
            t2[i] -= h
            g[i] = (value(t1, expr) - value(t2, expr)) / (2 * h)
        se = float(np.sqrt(max(g @ acov @ g, 0))) if np.isfinite(acov).all() else np.nan
        z = est / se if se else np.nan
        rows.append({"Parameter": name, "expression": expr, "est": est, "se": se, "z": z,
                     "p-value": float(2 * stats.norm.sf(abs(z))) if se else np.nan,
                     "lower": est - zc * se, "upper": est + zc * se})
    return pd.DataFrame(rows)


def _r2(nodes, reg, L, B, Psi, IB, items, ni, nj, Theta, Sig, latent) -> pd.DataFrame:
    V = IB @ Psi @ IB.T
    rows = []
    for v in nodes:
        if v in reg:
            j = nj[v]
            rows.append({"Variable": v, "kind": "latent" if v in latent else "observed",
                         "variance": float(V[j, j]), "residual": float(Psi[j, j]),
                         "R²": float(1 - Psi[j, j] / V[j, j]) if V[j, j] > 0 else np.nan})
    for c in items:
        i = ni[c]
        if Theta[i, i] > 0:
            rows.append({"Variable": c, "kind": "indicator", "variance": float(Sig[i, i]),
                         "residual": float(Theta[i, i]),
                         "R²": float(1 - Theta[i, i] / Sig[i, i]) if Sig[i, i] > 0 else np.nan})
    return pd.DataFrame(rows)


def _reliability(L, Psi, IB, Theta, Sig, meas, latent, items, ni, nj) -> pd.DataFrame:
    """Composite reliability and average variance extracted of every latent variable, from the standardised
    loadings of the fitted model."""
    V = IB @ Psi @ IB.T
    sd_eta = np.sqrt(np.clip(np.diag(V), 1e-300, None))
    sd_obs = np.sqrt(np.diag(Sig))
    rows = []
    for f in latent:
        j = nj[f]
        lam = np.array([L[ni[c], j] * sd_eta[j] / sd_obs[ni[c]] for c in meas[f]])
        ave = float((lam ** 2).mean())
        cr = float(lam.sum() ** 2 / (lam.sum() ** 2 + (1 - lam ** 2).sum()))
        rows.append({"Latent": f, "indicators": len(meas[f]), "CR": cr, "AVE": ave,
                     "√AVE": float(np.sqrt(ave)), "min loading": float(np.abs(lam).min()),
                     "max loading": float(np.abs(lam).max()), "CR ≥ 0.70": cr >= 0.70,
                     "AVE ≥ 0.50": ave >= 0.50})
    return pd.DataFrame(rows)


def _modification(sigma, theta, S, Sig, n, items, nodes, L, B, Psi, IB, Theta, meas, reg, latent,
                  ni, nj, free_load, free_path) -> pd.DataFrame:
    """Score tests for the loadings, the paths and the residual covariances the model fixes at zero."""
    try:
        Sinv = np.linalg.inv(Sig)
        D = _delta(sigma, theta)
        W = np.kron(Sinv, Sinv)
        Hff_inv = np.linalg.pinv(n * 0.5 * D.T @ W @ D)
        G = (Sinv @ (Sig - S) @ Sinv).ravel()
    except np.linalg.LinAlgError:
        return pd.DataFrame(columns=["lhs", "op", "rhs", "mi", "epc"])
    p, m = Sig.shape[0], len(nodes)
    sd_obs = np.sqrt(np.diag(Sig))
    V = IB @ Psi @ IB.T
    sd_eta = np.sqrt(np.clip(np.diag(V), 1e-300, None))

    def score(dsig):
        v = dsig.ravel()
        g = -(n / 2) * float(v @ G)
        Hnn = n * 0.5 * float(v @ W @ v)
        Hnf = n * 0.5 * (D.T @ W @ v)
        h = Hnn - float(Hnf @ Hff_inv @ Hnf)
        if h <= 1e-10:
            return np.nan, np.nan
        return float(g ** 2 / h), float(g / h)

    rows = []
    own = {f: set(meas[f]) for f in latent}
    for f in latent:
        j = nj[f]
        for c in items:
            if c in own[f]:
                continue
            i = ni[c]
            d1 = np.zeros((p, m))
            d1[i, j] = 1.0
            dsig = d1 @ IB @ Psi @ IB.T @ L.T
            dsig = dsig + dsig.T
            mi, epc = score(dsig)
            if np.isfinite(mi):
                rows.append({"lhs": f, "op": "=~", "rhs": c, "mi": mi, "epc": epc,
                             "std.epc": epc * sd_eta[j] / sd_obs[i]})
    for yi, y in enumerate(nodes):
        for xi, x in enumerate(nodes):
            if yi == xi or (yi, xi) in free_path or (y in reg and x in reg.get(y, [])):
                continue
            dB = np.zeros((m, m))
            dB[yi, xi] = 1.0
            dIB = IB @ dB @ IB
            dsig = L @ (dIB @ Psi @ IB.T + IB @ Psi @ dIB.T) @ L.T
            mi, epc = score(dsig)
            if np.isfinite(mi):
                rows.append({"lhs": y, "op": "~", "rhs": x, "mi": mi, "epc": epc,
                             "std.epc": epc * sd_eta[xi] / sd_eta[yi]})
    for a in range(p):
        for b in range(a + 1, p):
            dsig = np.zeros((p, p))
            dsig[a, b] = dsig[b, a] = 1.0
            mi, epc = score(dsig)
            if np.isfinite(mi):
                den = np.sqrt(Theta[a, a] * Theta[b, b])
                rows.append({"lhs": items[a], "op": "~~", "rhs": items[b], "mi": mi, "epc": epc,
                             "std.epc": epc / den if den > 0 else np.nan})
    out = pd.DataFrame(rows)
    if len(out):
        out["p-value"] = stats.chi2.sf(out["mi"], 1)
        out = out.sort_values("mi", ascending=False).reset_index(drop=True)
    return out


def _scores(d, L, IB, Psi, Theta, Sig, nodes):
    try:
        W = np.linalg.inv(Sig) @ L @ (IB @ Psi @ IB.T)
    except np.linalg.LinAlgError:
        return None
    Z = d.to_numpy(float) - d.to_numpy(float).mean(axis=0)
    return pd.DataFrame(Z @ W, index=d.index, columns=nodes)


def _bootstrap(d, model, std_lv, n_boot, seed, fix_x):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        try:
            f = sem(d.iloc[rng.integers(0, len(d), len(d))], model, std_lv=std_lv, scores=False,
                    n_boot=0, fix_x=fix_x)
            out.append(f.effects.set_index(["From", "To"])[["direct", "indirect", "total"]])
        except (ValueError, np.linalg.LinAlgError):
            continue
    return out


def _merge_boot(eff, boots, conf):
    if not boots or not len(eff):
        return eff
    a = (1 - conf) / 2
    idx = eff.set_index(["From", "To"]).index
    for which in ("indirect", "total"):
        lo, hi = [], []
        for key in idx:
            vals = np.array([b.loc[key, which] for b in boots if key in b.index], float)
            if len(vals) > 10:
                lo.append(float(np.quantile(vals, a)))
                hi.append(float(np.quantile(vals, 1 - a)))
            else:
                lo.append(np.nan)
                hi.append(np.nan)
        eff[f"boot lower ({which})"] = lo
        eff[f"boot upper ({which})"] = hi
    return eff


def _fit_table(m: dict) -> pd.DataFrame:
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
    """Fit several specifications side by side, with the chi-square difference test between consecutive ones."""
    out, prev = [], None
    for name, spec in models.items():
        f = sem(df, spec, std_lv=std_lv, scores=False)
        m = f.measures
        row = {"Model": name, "χ²": m["chisq"], "df": m["df"], "p": m["pvalue"], "CFI": m["cfi"],
               "TLI": m["tli"], "RMSEA": m["rmsea"], "SRMR": m["srmr"], "AIC": m["aic"], "BIC": m["bic"],
               "npar": m["npar"]}
        if prev is not None:
            dchi, ddf = abs(m["chisq"] - prev["chisq"]), abs(m["df"] - prev["df"])
            row.update({"Δχ²": dchi, "Δdf": ddf,
                        "p (Δχ²)": float(stats.chi2.sf(dchi, ddf)) if ddf > 0 else np.nan})
        out.append(row)
        prev = m
    return pd.DataFrame(out)
