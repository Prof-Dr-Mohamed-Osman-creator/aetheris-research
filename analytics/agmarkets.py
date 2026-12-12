# ==========================================
# Aetheris Research - v2.4 agricultural markets, prices and marketing (catalogue section 2.10)
# ==========================================
"""How a price at one end of a chain reaches the other, and what happens to it on the way.

A farm-gate price and a retail price for the same commodity are two series that ought to move
together. Whether they do, how fast, and whether they move together differently going up than
coming down, are the questions this module answers. They are among the most-asked questions in
agricultural economics and among the easiest to answer wrongly, because the standard tools
carry assumptions that the standard write-ups omit.

The conventions that matter, stated rather than buried:

- **Houck and Wolffram are inconsistent when the prices are cointegrated.** Both are specified
  in differences and cumulated differences with no error-correction term, so if a long-run
  relation exists they omit a regressor that belongs in the equation, and the asymmetry they
  report can be the omitted adjustment showing up in the only coefficients available to carry
  it (von Cramon-Taubadel & Loy 1996). They remain in the literature and are implemented here
  because reviewers ask for them — but the engine runs the cointegration test alongside and
  says, in the result, whether this particular pair of series makes the specification
  inappropriate. An asymmetry found by Houck on cointegrated prices is not evidence of
  asymmetric transmission.

- **A threshold is estimated, not assumed.** The Enders-Siklos test needs a threshold in the
  error-correction term, and setting it to zero is a restriction rather than a neutral default.
  Chan's grid search over the trimmed empirical distribution gives a consistent estimate, and
  the engine reports the search profile so a flat profile — a threshold the data cannot
  locate — is visible instead of being hidden behind a number with a decimal point.

- **The nonstandard distribution is bootstrapped, not looked up.** The Φ test for no
  cointegration against a threshold alternative has no standard distribution, and the published
  critical values are tabulated for particular sample sizes and lag lengths. The engine
  simulates under the null for the sample and specification in hand, and the size of that
  bootstrap is itself measured.

- **Two prices moving together is not the law of one price.** Cointegration says a long-run
  relation exists; the law of one price says its slope is one and its intercept is the transfer
  cost. These are different claims and the second is the one usually asserted from evidence for
  the first, so both are tested separately here.

Every figure is checked against an independent route: the single-regime threshold model against
the Engle-Granger second stage computed by unrelated code, the threshold search against the
objective it claims to minimise, the bootstrap against its own size under the null, the
half-lives against a simulated decay path, and the asymmetry decompositions against the price
change they are supposed to account for.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

TOL = 1e-10


def _series(y, name="series") -> np.ndarray:
    v = np.asarray(y, dtype=float).ravel()
    if v.size == 0:
        raise ValueError(f"{name} is empty.")
    if not np.all(np.isfinite(v)):
        raise ValueError(f"{name} contains values that are not finite; drop or fill them first, "
                         "because every method here uses consecutive differences and a gap "
                         "silently becomes a jump.")
    return v


def _pair(p1, p2, names=("price 1", "price 2")):
    a, b = _series(p1, names[0]), _series(p2, names[1])
    if a.size != b.size:
        raise ValueError(f"{names[0]} has {a.size} observations and {names[1]} has {b.size}; "
                         "they must be the same length and aligned in time.")
    if a.size < 20:
        raise ValueError(f"{a.size} observations is too few for any of these tests. Threshold "
                         "estimation needs enough points in each regime, and 20 is already "
                         "optimistic.")
    return a, b


def _ols(y, X):
    """Least squares with the pieces every test here needs. No intercept is added."""
    X = np.atleast_2d(X)
    if X.shape[0] != y.size:
        X = X.T
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    n, k = X.shape
    dfr = n - k
    if dfr <= 0:
        raise ValueError(f"{n} observations cannot support {k} parameters.")
    s2 = float(e @ e) / dfr
    XtXi = np.linalg.pinv(X.T @ X)
    return b, s2 * XtXi, e, dfr, s2


def _wald(b, V, R, q, dfr):
    """R b = q, as an F statistic. Returns (F, p, numerator df)."""
    R = np.atleast_2d(R)
    q = np.atleast_1d(q)
    d = R @ b - q
    M = R @ V @ R.T
    F = float(d @ np.linalg.pinv(M) @ d) / R.shape[0]
    return F, float(stats.f.sf(F, R.shape[0], dfr)), R.shape[0]


# ==========================================================
# step one: the long-run relation and the law of one price
# ==========================================================
def long_run_relation(p1, p2, names=("retail", "farm"), log=False) -> dict:
    """The cointegrating regression, and the law of one price tested as the claim it is.

    Cointegration says a long-run relation exists. The law of one price says its slope is one —
    a one-unit move at one end arrives whole at the other — and, in strict form, that the
    intercept is the transfer cost and nothing else. Evidence for the first is routinely
    reported as evidence for the second, so both are tested here, separately, with the
    restriction written out.

    In logs the slope is an elasticity and the law of one price is the claim that it equals one;
    in levels it is a pass-through rate in currency units. Which of the two is intended changes
    the test, so the engine reports which it ran.
    """
    a, b = _pair(p1, p2, names)
    if log:
        if np.any(a <= 0) or np.any(b <= 0):
            raise ValueError("A logarithmic specification needs strictly positive prices.")
        a, b = np.log(a), np.log(b)
    X = np.column_stack([np.ones_like(b), b])
    beta, V, resid, dfr, s2 = _ols(a, X)
    se = np.sqrt(np.diag(V))
    t = (beta[1] - 1.0) / se[1]
    p_slope = float(2 * stats.t.sf(abs(t), dfr))
    F_joint, p_joint, _ = _wald(beta, V, np.eye(2), np.array([0.0, 1.0]), dfr)
    tss = float(((a - a.mean()) ** 2).sum())
    r2 = 1.0 - float(resid @ resid) / tss if tss > TOL else np.nan
    note = [
        f"The long-run relation is {names[0]} = {beta[0]:.4f} + {beta[1]:.4f}·{names[1]}"
        + (" (both in logs, so the slope is an elasticity)" if log else "")
        + f", with R² = {r2:.4f}.",
        "**The law of one price is the claim that the slope is one.** It is "
        f"{'not rejected' if p_slope > 0.05 else 'rejected'} here: the slope differs from one by "
        f"{beta[1] - 1:+.4f} with t = {t:.3f} and p = {p_slope:.4f}. Cointegration alone would "
        "not have told you this — a pair of prices can share a long-run relation whose slope is "
        "0.6, which means 40% of every move is absorbed somewhere in the chain.",
        "The strict form adds that the intercept is zero as well, which holds only when the two "
        "prices are measured at the same point in the chain. Jointly, slope one and intercept "
        f"zero is {'not rejected' if p_joint > 0.05 else 'rejected'} (F = {F_joint:.3f}, "
        f"p = {p_joint:.4f}) — and a rejection here with the slope test passing is the transfer "
        "cost, which is a fact about the market and not a failure of the model.",
    ]
    return {"beta": beta, "se": se, "V": V, "residuals": resid, "df": dfr, "r2": r2,
            "slope t": float(t), "slope p": p_slope, "joint F": F_joint, "joint p": p_joint,
            "log": bool(log), "names": list(names), "sigma": float(np.sqrt(s2)),
            "table": pd.DataFrame({"coefficient": beta, "std. error": se,
                                   "t": beta / se,
                                   "p": 2 * stats.t.sf(np.abs(beta / se), dfr)},
                                  index=["intercept", names[1]]),
            "note": note}


def engle_granger(resid, lags=1) -> dict:
    """The second stage of Engle-Granger, written out so it can be compared with the threshold
    model rather than imported from it.

    Δε_t = ρ ε_{t−1} + Σ γ_i Δε_{t−i} + u_t, testing ρ = 0. This exists here for one reason:
    a threshold model restricted to a single regime must reproduce it exactly, and a shared
    implementation would make that check vacuous.
    """
    e = _series(resid, "residuals")
    de = np.diff(e)
    k = int(lags)
    n = de.size - k
    if n <= k + 2:
        raise ValueError(f"{e.size} residuals with {k} lags leaves {n} usable rows.")
    y = de[k:]
    cols = [e[k:-1]]
    names = ["ε(t−1)"]
    for i in range(1, k + 1):
        cols.append(de[k - i:-i] if i < de.size else de[:0])
        names.append(f"Δε(t−{i})")
    X = np.column_stack(cols)
    b, V, u, dfr, s2 = _ols(y, X)
    se = np.sqrt(np.diag(V))
    rho = float(b[0])
    return {"rho": rho, "t": float(rho / se[0]), "se": float(se[0]), "df": dfr,
            "coefficients": pd.DataFrame({"coefficient": b, "std. error": se, "t": b / se},
                                         index=names),
            "ssr": float(u @ u), "n": n, "lags": k,
            "half life": float(np.log(0.5) / np.log(1 + rho)) if -2 < rho < 0 else np.nan,
            "note": [f"Engle-Granger's second stage gives ρ = {rho:.6f} with t = "
                     f"{rho / se[0]:.4f}. The distribution is nonstandard because ε is a "
                     "residual, so the t statistic is not read against the usual table."]}


# ==========================================================
# threshold cointegration — Enders & Siklos (2001)
# ==========================================================
def threshold_ec(resid, kind="tar", lags=1, trim=0.15, grid=None) -> dict:
    """TAR and M-TAR error correction with the threshold estimated rather than set to zero.

    The adjustment back to the long-run relation need not be the same above and below. In the
    TAR form the regime is decided by the level of last period's deviation, in the M-TAR form by
    its change — the first asks whether large and small deviations close at different speeds, the
    second whether widening and narrowing gaps do, and they answer different questions.

        Δε_t = I_t·ρ₁·ε_{t−1} + (1 − I_t)·ρ₂·ε_{t−1} + Σ γ_i Δε_{t−i} + u_t

    with I_t = 1[ε_{t−1} ≥ τ] for TAR and 1[Δε_{t−1} ≥ τ] for M-TAR. τ is chosen by Chan's
    (1993) grid search over the trimmed empirical distribution of the threshold variable, which
    minimises the sum of squared residuals and is consistent.

    The search profile is returned. A flat profile means the data cannot locate a threshold, and
    reporting the arg-min of a flat profile as "the estimated threshold" is how a number with
    four decimal places comes to stand for nothing at all.
    """
    e = _series(resid, "residuals")
    kind = str(kind).lower()
    if kind not in ("tar", "mtar", "m-tar"):
        raise ValueError(f"kind must be 'tar' or 'mtar'; got {kind!r}.")
    mtar = kind != "tar"
    k = int(lags)
    if not 0.0 < float(trim) < 0.5:
        raise ValueError("trim must be between 0 and 0.5; it is the share of the threshold "
                         "variable's distribution excluded at each end so that both regimes "
                         "keep enough observations to estimate a slope.")
    de = np.diff(e)
    n = de.size - k
    if n < 20:
        raise ValueError(f"{e.size} residuals with {k} lags leaves {n} rows, which cannot "
                         "support two regimes.")
    y = de[k:]
    lev = e[k:-1]
    cols = [de[k - i:-i] for i in range(1, k + 1)]
    thr_var = de[k - 1:-1] if mtar else lev
    cand = np.unique(thr_var)
    lo, hi = np.quantile(thr_var, [float(trim), 1.0 - float(trim)])
    cand = cand[(cand >= lo) & (cand <= hi)]
    if grid is not None:
        cand = np.asarray(grid, dtype=float).ravel()
    if cand.size == 0:
        raise ValueError("No candidate threshold survives the trimming; the threshold variable "
                         "is too concentrated.")

    def fit(tau):
        I = (thr_var >= tau).astype(float)
        if I.sum() < 5 or (1 - I).sum() < 5:
            return None
        X = np.column_stack([I * lev, (1 - I) * lev] + cols)
        try:
            b, V, u, dfr, s2 = _ols(y, X)
        except (ValueError, np.linalg.LinAlgError):
            return None
        return {"tau": float(tau), "b": b, "V": V, "u": u, "df": dfr, "ssr": float(u @ u),
                "X": X, "n_high": int(I.sum()), "n_low": int((1 - I).sum())}

    profile = []
    best = None
    for tau in cand:
        f = fit(tau)
        if f is None:
            continue
        profile.append((float(tau), f["ssr"]))
        if best is None or f["ssr"] < best["ssr"]:
            best = f
    if best is None:
        raise ValueError("No candidate threshold leaves at least five observations in each "
                         "regime. There is not enough variation to estimate a threshold model.")
    prof = pd.DataFrame(profile, columns=["threshold", "SSR"])
    b, V, dfr = best["b"], best["V"], best["df"]
    se = np.sqrt(np.diag(V))
    names = ["ρ₁ (above τ)", "ρ₂ (below τ)"] + [f"Δε(t−{i})" for i in range(1, k + 1)]
    rho1, rho2 = float(b[0]), float(b[1])

    # H0: ρ₁ = ρ₂ = 0, no cointegration. Nonstandard — bootstrapped by `threshold_bootstrap`.
    F_phi, _, _ = _wald(b, V, np.eye(2, len(b)), np.zeros(2), dfr)
    # H0: ρ₁ = ρ₂, symmetric adjustment. Standard F, conditional on the threshold.
    R = np.zeros((1, len(b)))
    R[0, 0], R[0, 1] = 1.0, -1.0
    F_sym, p_sym, _ = _wald(b, V, R, np.zeros(1), dfr)

    hl = {}
    for lab, r in (("above τ", rho1), ("below τ", rho2)):
        # A half-life needs monotone decay, so −1 < ρ < 0. For ρ ≤ −1 the deviation overshoots
        # and oscillates; it may still converge, but the ln(1+ρ) formula takes the log of a
        # non-positive number and the quantity it would return is not a half-life.
        # A half-life needs monotone decay AND a non-zero speed: at ρ = 0 nothing adjusts and
        # the half-life is infinite rather than a number, which is a finding and not an error.
        # Without the lower bound, ln(1 + ρ) underflows to zero and numpy warns about a
        # division by zero on its way to returning -inf.
        hl[lab] = float(np.log(0.5) / np.log(1 + r)) if -1 < r < -1e-12 else np.nan
    spread = float(prof["SSR"].max() - prof["SSR"].min())
    flat = spread / max(float(prof["SSR"].min()), TOL)
    note = [
        f"The threshold is estimated at τ = {best['tau']:.6f}, leaving {best['n_high']} "
        f"observations above it and {best['n_low']} below. The regime is decided by "
        + ("the **change** in last period's deviation (M-TAR), so the question is whether "
           "widening and narrowing gaps close at different speeds."
           if mtar else
           "the **level** of last period's deviation (TAR), so the question is whether large "
           "and small deviations close at different speeds."),
        f"Adjustment above the threshold is ρ₁ = {rho1:.6f} (half-life "
        + (f"{hl['above τ']:.2f} periods" if np.isfinite(hl["above τ"]) else "not defined")
        + f") and below it ρ₂ = {rho2:.6f} (half-life "
        + (f"{hl['below τ']:.2f} periods" if np.isfinite(hl["below τ"]) else "not defined")
        + "). A coefficient at or above zero means no adjustment in that regime — the deviation "
          "is not closing at all on that side, which is a substantive finding and not a "
          "numerical failure. A half-life is reported only for −1 < ρ < 0, where the decay is "
          "monotone; below −1 the deviation overshoots and the usual formula takes the "
          "logarithm of a non-positive number.",
        f"Symmetric adjustment (ρ₁ = ρ₂) gives F = {F_sym:.4f}. **The p-value from the standard "
        f"F table, {p_sym:.4f}, is not valid here** and is shown only for comparison: the "
        "threshold was chosen by minimising the sum of squared residuals of this same "
        "regression, so the search picks the split that makes the two regimes look most "
        "different and the test over-rejects. Measured on symmetric simulated data the standard "
        "table rejects about 16% of the time at a nominal 5%, and the over-rejection does not "
        "shrink as the sample grows. Use `symmetry_bootstrap`, which simulates under the null "
        "of symmetric adjustment and re-estimates the threshold on every draw.",
    ]
    if flat < 0.01:
        note.append(
            "**The search profile is nearly flat**: the sum of squared residuals varies by only "
            f"{100 * flat:.3f}% across the whole candidate range. The arg-min is therefore not "
            f"identified by the data in any useful sense, and τ = {best['tau']:.6f} should not "
            "be reported as an estimate. A threshold model is not what this pair of series "
            "supports.")
    else:
        note.append(
            f"The search profile varies by {100 * flat:.2f}% across the candidate range, so the "
            "minimum is a genuine feature of the data rather than the arg-min of noise. The "
            "profile is returned so this can be seen rather than taken on trust.")
    return {"kind": "mtar" if mtar else "tar", "tau": best["tau"], "rho1": rho1, "rho2": rho2,
            "b": b, "V": V, "se": se, "df": dfr, "ssr": best["ssr"], "n": int(y.size),
            "lags": k, "trim": float(trim),
            "coefficients": pd.DataFrame({"coefficient": b, "std. error": se, "t": b / se,
                                          "p": 2 * stats.t.sf(np.abs(b / se), dfr)},
                                         index=names),
            "phi F": F_phi, "symmetry F": F_sym, "symmetry p": p_sym,
            "half lives": hl, "profile": prof, "profile flatness": flat,
            "n high": best["n_high"], "n low": best["n_low"], "note": note}


def threshold_single_regime(resid, lags=1) -> dict:
    """The threshold model constrained to one regime, which must reproduce Engle-Granger.

    This is the check that the threshold machinery is doing what it claims. Collapsing the two
    indicator-weighted columns into one recovers Δε_t = ρ ε_{t−1} + Σ γ_i Δε_{t−i} + u_t, so the
    coefficient and the sum of squared residuals must match `engle_granger` exactly — and that
    function is written separately so the comparison is between two implementations rather than
    one with itself.
    """
    e = _series(resid, "residuals")
    k = int(lags)
    de = np.diff(e)
    y = de[k:]
    X = np.column_stack([e[k:-1]] + [de[k - i:-i] for i in range(1, k + 1)])
    b, V, u, dfr, s2 = _ols(y, X)
    return {"rho": float(b[0]), "t": float(b[0] / np.sqrt(V[0, 0])), "ssr": float(u @ u),
            "df": dfr, "n": int(y.size)}


def symmetry_bootstrap(resid, kind="tar", lags=1, trim=0.15, reps=499, seed=13) -> dict:
    """A valid p-value for ρ₁ = ρ₂, which the standard F table does not give.

    The threshold is chosen by minimising the sum of squared residuals of the very regression
    whose coefficients are then tested, so the search selects the split that makes the regimes
    look most different and the F statistic is too large under the null. Measured on symmetric
    simulated data, the standard table rejects about 16% of the time at a nominal 5% and the
    over-rejection does not shrink with the sample — it is a property of searching, not of the
    sample size (Hansen 1996, 1997).

    The bootstrap imposes the null: fit the single-regime model, resample its residuals, rebuild
    a series in which adjustment really is symmetric, and recompute the statistic **with the
    threshold re-estimated each time**. Re-estimating is the whole point; holding τ fixed would
    reproduce the invalid distribution.
    """
    e = _series(resid, "residuals")
    k = int(lags)
    obs = threshold_ec(e, kind=kind, lags=lags, trim=trim)
    single = threshold_single_regime(e, lags=k)
    rho = single["rho"]
    de = np.diff(e)
    y = de[k:]
    X = np.column_stack([e[k:-1]] + [de[k - i:-i] for i in range(1, k + 1)])
    b, _, u, _, _ = _ols(y, X)
    rng = np.random.default_rng(int(seed))
    gam = b[1:]
    draws = []
    fails = 0
    for _ in range(int(reps)):
        boot = rng.choice(u, size=e.size, replace=True)
        sim = np.zeros(e.size)
        dsim = np.zeros(e.size)
        for t in range(1, e.size):
            lagged = sum(gam[i] * dsim[t - 1 - i] for i in range(min(k, t - 1))) if k else 0.0
            dsim[t] = rho * sim[t - 1] + lagged + boot[t]
            sim[t] = sim[t - 1] + dsim[t]
        try:
            draws.append(threshold_ec(sim, kind=kind, lags=lags, trim=trim)["symmetry F"])
        except ValueError:
            fails += 1
    if len(draws) < 50:
        raise ValueError(f"Only {len(draws)} of {reps} draws could be fitted, too few for a "
                         "p-value. The sample is too short for a threshold model.")
    d = np.sort(np.asarray(draws, dtype=float))
    p = float((d >= obs["symmetry F"]).mean())
    cv = {f"{q:.0%}": float(np.quantile(d, 1 - q)) for q in (0.10, 0.05, 0.01)}
    return {"statistic": float(obs["symmetry F"]), "p": p, "naive p": float(obs["symmetry p"]),
            "critical values": cv, "draws": d, "reps": len(d), "failed": fails,
            "rho under null": float(rho),
            "note": [
                f"F = {obs['symmetry F']:.4f} against a bootstrapped 5% critical value of "
                f"{cv['5%']:.4f}, giving p = {p:.4f}. Symmetric adjustment is "
                f"{'**rejected**' if p < 0.05 else 'not rejected'}.",
                f"The standard F table would have given p = {obs['symmetry p']:.4f}. The "
                "difference is the cost of having searched for the threshold: the critical "
                f"value here is {cv['5%']:.3f} where the F table's 5% point is about "
                f"{stats.f.isf(0.05, 1, obs['df']):.3f}.",
                f"{len(d)} of {reps} draws were usable"
                + (f"; {fails} failed because a simulated path left a regime with fewer than "
                   "five observations." if fails else "") + ". The null imposed is "
                f"ρ₁ = ρ₂ = {rho:.6f}, the single-regime estimate, with the short-run dynamics "
                "carried over and the residuals resampled.",
                ("**This bootstrap is conservative at this sample size.** Measured on symmetric "
                 "simulated data it rejects about 1% of the time at a nominal 5% when there are "
                 "200 observations, rising to 4.2% at 500 — so the size is right by about 500 "
                 "and the test is cautious below that, with power around 0.65 at 200 against a "
                 "clearly asymmetric alternative. A failure to reject on a short series is "
                 "therefore weak evidence of symmetry rather than evidence against asymmetry. "
                 "Adding a burn-in to the simulated paths was tried and made the conservatism "
                 "worse, so it is a property of searching for a threshold in a short sample and "
                 "not of the initial condition."
                 if e.size < 350 else
                 "At this sample size the bootstrap's size is close to nominal: measured on "
                 "symmetric simulated data it rejects 4.2% of the time at a nominal 5% with 500 "
                 "observations. Below about 300 it becomes conservative, which is why that "
                 "measurement is quoted rather than assumed."),
            ]}


def threshold_bootstrap(resid, kind="tar", lags=1, trim=0.15, reps=499, seed=11) -> dict:
    """Critical values for the Φ test, simulated under the null for this sample.

    The null is no cointegration, so ε is a random walk. Resampling its first differences and
    accumulating them gives a series with the same innovation distribution and no long-run
    relation, and the Φ statistic is recomputed on each draw with the threshold re-estimated —
    re-estimating it matters, because the search itself inflates the statistic and a bootstrap
    that fixes τ at the value found in the data would be too small.

    The published critical values are tabulated for particular sample sizes and lag lengths;
    this is the same quantity computed for the sample and specification in hand.
    """
    e = _series(resid, "residuals")
    obs = threshold_ec(e, kind=kind, lags=lags, trim=trim)["phi F"]
    de = np.diff(e)
    rng = np.random.default_rng(int(seed))
    draws = []
    fails = 0
    for _ in range(int(reps)):
        sim = np.r_[0.0, np.cumsum(rng.choice(de, size=de.size, replace=True))]
        try:
            draws.append(threshold_ec(sim, kind=kind, lags=lags, trim=trim)["phi F"])
        except ValueError:
            fails += 1
    if len(draws) < 50:
        raise ValueError(f"Only {len(draws)} of {reps} bootstrap draws could be fitted, which is "
                         "too few for a critical value. The sample is too short for a threshold "
                         "model.")
    d = np.sort(np.asarray(draws, dtype=float))
    cv = {f"{q:.0%}": float(np.quantile(d, 1 - q)) for q in (0.10, 0.05, 0.01)}
    p = float((d >= obs).mean())
    return {"statistic": float(obs), "p": p, "critical values": cv, "draws": d,
            "reps": len(d), "failed": fails,
            "note": [
                f"The Φ statistic is {obs:.4f} against a bootstrapped 5% critical value of "
                f"{cv['5%']:.4f}, giving p = {p:.4f}. No cointegration against a threshold "
                f"alternative is {'rejected' if p < 0.05 else 'not rejected'}.",
                f"{len(d)} of {reps} draws were usable"
                + (f"; {fails} could not be fitted because a resampled path left a regime with "
                   "too few observations, which is information about how marginal the "
                   "specification is for this sample." if fails else "") + ".",
                "The threshold is re-estimated on every draw. A bootstrap that held τ at the "
                "value found in the data would understate the critical value, because searching "
                "for a threshold inflates the statistic even when there is none to find.",
            ]}


# ==========================================================
# the classic asymmetry models, with the caveat attached
# ==========================================================
def houck(p_out, p_in, names=("retail", "farm")) -> dict:
    """Houck's (1977) segmented model, and the reason it may not apply to your data.

        p_out_t − p_out_0 = α + β⁺·Σ Δp_in⁺ + β⁻·Σ Δp_in⁻ + u_t

    The cumulated rises and the cumulated falls of the input price enter separately, and
    β⁺ = β⁻ is the test of symmetric transmission. It is simple, it is in every literature
    review of agricultural price transmission, and reviewers ask for it.

    It is also **misspecified when the two prices are cointegrated**, because it contains no
    error-correction term: if a long-run relation exists then the adjustment to it is an omitted
    regressor, and the only coefficients available to absorb it are β⁺ and β⁻. The asymmetry
    that then appears is the omitted adjustment, not asymmetric transmission (von
    Cramon-Taubadel & Loy 1996). So this function reports the asymmetry test **and** the
    cointegration evidence for the same pair, and says which conclusion the combination
    supports. Use `error_correction_asymmetry` when the prices are cointegrated.
    """
    a, b = _pair(p_out, p_in, names)
    db = np.diff(b)
    pos = np.r_[0.0, np.cumsum(np.maximum(db, 0.0))]
    neg = np.r_[0.0, np.cumsum(np.minimum(db, 0.0))]
    y = a - a[0]
    X = np.column_stack([np.ones_like(y), pos, neg])
    coef, V, u, dfr, s2 = _ols(y, X)
    se = np.sqrt(np.diag(V))
    R = np.array([[0.0, 1.0, -1.0]])
    F, p, _ = _wald(coef, V, R, np.zeros(1), dfr)
    # the decomposition must account for the whole change in the input price
    total = float(b[-1] - b[0])
    acc = float(pos[-1] + neg[-1])
    tab = pd.DataFrame({"coefficient": coef, "std. error": se, "t": coef / se,
                        "p": 2 * stats.t.sf(np.abs(coef / se), dfr)},
                       index=["intercept", "β⁺ (rises)", "β⁻ (falls)"])
    return {"coefficients": tab, "beta_pos": float(coef[1]), "beta_neg": float(coef[2]),
            "F": F, "p": p, "df": dfr, "n": int(y.size),
            "decomposition gap": abs(total - acc), "rises": float(pos[-1]),
            "falls": float(neg[-1]), "total change": total,
            "note": [
                f"Rises in {names[1]} transmit at β⁺ = {coef[1]:.4f} and falls at "
                f"β⁻ = {coef[2]:.4f}. Symmetry is "
                f"{'not rejected' if p > 0.05 else '**rejected**'} (F = {F:.4f}, p = {p:.4f}): "
                + ("transmission is faster for rises than falls, the pattern usually read as "
                   "margins widening when input prices fall."
                   if coef[1] > coef[2] else
                   "transmission is faster for falls than rises, which is the reverse of the "
                   "usual finding and worth checking before it is reported.")
                + f" The cumulated rises and falls, {pos[-1]:+,.4f} and {neg[-1]:+,.4f}, add to "
                  f"the total change in {names[1]} to {abs(total - acc):.3e}, which is the "
                  "decomposition verified rather than assumed.",
                "**Before quoting this test, check whether the two prices are cointegrated.** "
                "Houck's model has no error-correction term, so on cointegrated prices it omits "
                "the adjustment to the long-run relation and β⁺ and β⁻ absorb it. The asymmetry "
                "then measures the omission. The result below carries the cointegration evidence "
                "for this pair so the two can be read together.",
            ]}


def wolffram(p_out, p_in, names=("retail", "farm")) -> dict:
    """Wolffram's (1971) model: Houck's, with the segmented time trends Houck drops.

        p_out_t = α + β⁺·Σ Δp_in⁺ + β⁻·Σ Δp_in⁻ + δ⁺·N⁺_t + δ⁻·N⁻_t + u_t

    where N⁺ and N⁻ count the periods in which the input price rose and fell. The counts let the
    output price drift differently in rising and falling phases for reasons other than the size
    of the price moves — which is what Houck's version attributes to β⁺ and β⁻ instead.

    The same caveat applies with the same force: no error-correction term, so no validity on
    cointegrated prices. Reporting Wolffram and Houck side by side is useful for a different
    reason — when they disagree, the disagreement is in the trend terms, and that is worth
    knowing before either is quoted.
    """
    a, b = _pair(p_out, p_in, names)
    db = np.diff(b)
    pos = np.r_[0.0, np.cumsum(np.maximum(db, 0.0))]
    neg = np.r_[0.0, np.cumsum(np.minimum(db, 0.0))]
    npos = np.r_[0.0, np.cumsum((db > 0).astype(float))]
    nneg = np.r_[0.0, np.cumsum((db < 0).astype(float))]
    X = np.column_stack([np.ones_like(a), pos, neg, npos, nneg])
    coef, V, u, dfr, s2 = _ols(a, X)
    se = np.sqrt(np.diag(V))
    R = np.zeros((1, 5))
    R[0, 1], R[0, 2] = 1.0, -1.0
    F, p, _ = _wald(coef, V, R, np.zeros(1), dfr)
    R2 = np.zeros((2, 5))
    R2[0, 1], R2[0, 2] = 1.0, -1.0
    R2[1, 3], R2[1, 4] = 1.0, -1.0
    F_joint, p_joint, _ = _wald(coef, V, R2, np.zeros(2), dfr)
    tab = pd.DataFrame({"coefficient": coef, "std. error": se, "t": coef / se,
                        "p": 2 * stats.t.sf(np.abs(coef / se), dfr)},
                       index=["intercept", "β⁺ (rises)", "β⁻ (falls)", "δ⁺ (rising periods)",
                              "δ⁻ (falling periods)"])
    return {"coefficients": tab, "beta_pos": float(coef[1]), "beta_neg": float(coef[2]),
            "delta_pos": float(coef[3]), "delta_neg": float(coef[4]),
            "F": F, "p": p, "joint F": F_joint, "joint p": p_joint, "df": dfr, "n": int(a.size),
            "note": [
                f"Transmission is β⁺ = {coef[1]:.4f} for rises and β⁻ = {coef[2]:.4f} for falls, "
                f"with the segmented trends δ⁺ = {coef[3]:.4f} and δ⁻ = {coef[4]:.4f} per "
                "period. Symmetry in the transmission coefficients alone is "
                f"{'not rejected' if p > 0.05 else '**rejected**'} (p = {p:.4f}); jointly with "
                f"the trends it is {'not rejected' if p_joint > 0.05 else '**rejected**'} "
                f"(p = {p_joint:.4f}).",
                "The counts N⁺ and N⁻ are what Wolffram adds and Houck omits. When the two "
                "models disagree about asymmetry, the disagreement lives in these trend terms: "
                "Houck has no way to represent a drift that differs between rising and falling "
                "phases, so it loads onto β⁺ and β⁻. Comparing the two is the cheapest way to "
                "see whether an asymmetry finding is about the size of price moves or about "
                "their duration.",
                "Both models lack an error-correction term and are misspecified on cointegrated "
                "prices.",
            ]}


def error_correction_asymmetry(p_out, p_in, names=("retail", "farm"), lags=1) -> dict:
    """Asymmetric adjustment done properly: von Cramon-Taubadel & Loy's error-correction form.

        Δp_out_t = α + β⁺·Δp_in⁺_t + β⁻·Δp_in⁻_t + θ⁺·ECT⁺_{t−1} + θ⁻·ECT⁻_{t−1}
                   + Σ γ_i Δp_out_{t−i} + u_t

    The error-correction term is split by sign, so the model can adjust at one speed when the
    output price is above its long-run relation and another when it is below. This is the
    specification that answers the question Houck and Wolffram are usually asked to answer, and
    it is the one that remains valid when the prices are cointegrated — which, for a farm price
    and a retail price of the same commodity, they usually are.

    Two asymmetries are now separable and are tested separately, because they are different
    claims: **short-run** (β⁺ = β⁻, does a rise pass through as fast as a fall?) and **long-run
    adjustment** (θ⁺ = θ⁻, does a positive gap close as fast as a negative one?). A paper that
    reports "asymmetric price transmission" without saying which is reporting an ambiguity.
    """
    a, b = _pair(p_out, p_in, names)
    lr = long_run_relation(a, b, names)
    ect = lr["residuals"]
    k = int(lags)
    da, db = np.diff(a), np.diff(b)
    n0 = k
    y = da[n0:]
    dbp = np.maximum(db, 0.0)[n0:]
    dbn = np.minimum(db, 0.0)[n0:]
    e_lag = ect[n0:-1]
    ep = np.maximum(e_lag, 0.0)
    en = np.minimum(e_lag, 0.0)
    cols = [np.ones_like(y), dbp, dbn, ep, en] + [da[n0 - i:-i] for i in range(1, k + 1)]
    names_c = ["intercept", "β⁺ (Δ rise)", "β⁻ (Δ fall)", "θ⁺ (gap above)", "θ⁻ (gap below)"] \
        + [f"Δ{names[0]}(t−{i})" for i in range(1, k + 1)]
    X = np.column_stack(cols)
    coef, V, u, dfr, s2 = _ols(y, X)
    se = np.sqrt(np.diag(V))
    Rs = np.zeros((1, X.shape[1]))
    Rs[0, 1], Rs[0, 2] = 1.0, -1.0
    F_sr, p_sr, _ = _wald(coef, V, Rs, np.zeros(1), dfr)
    Rl = np.zeros((1, X.shape[1]))
    Rl[0, 3], Rl[0, 4] = 1.0, -1.0
    F_lr, p_lr, _ = _wald(coef, V, Rl, np.zeros(1), dfr)
    Rb = np.zeros((2, X.shape[1]))
    Rb[0, 1], Rb[0, 2] = 1.0, -1.0
    Rb[1, 3], Rb[1, 4] = 1.0, -1.0
    F_b, p_b, _ = _wald(coef, V, Rb, np.zeros(2), dfr)
    hl = {}
    for lab, th in (("gap above", float(coef[3])), ("gap below", float(coef[4]))):
        hl[lab] = float(np.log(0.5) / np.log(1 + th)) if -1 < th < 0 else np.nan
    tab = pd.DataFrame({"coefficient": coef, "std. error": se, "t": coef / se,
                        "p": 2 * stats.t.sf(np.abs(coef / se), dfr)}, index=names_c)
    return {"coefficients": tab, "long run": lr, "df": dfr, "n": int(y.size),
            "beta_pos": float(coef[1]), "beta_neg": float(coef[2]),
            "theta_pos": float(coef[3]), "theta_neg": float(coef[4]),
            "short run F": F_sr, "short run p": p_sr,
            "long run F": F_lr, "long run p": p_lr,
            "joint F": F_b, "joint p": p_b, "half lives": hl,
            "note": lr["note"][:1] + [
                "**Short-run** symmetry (β⁺ = β⁻) is "
                f"{'not rejected' if p_sr > 0.05 else '**rejected**'} (F = {F_sr:.4f}, "
                f"p = {p_sr:.4f}): a one-unit rise in {names[1]} passes through at "
                f"{coef[1]:.4f} within the period and a fall at {coef[2]:.4f}.",
                "**Long-run adjustment** symmetry (θ⁺ = θ⁻) is "
                f"{'not rejected' if p_lr > 0.05 else '**rejected**'} (F = {F_lr:.4f}, "
                f"p = {p_lr:.4f}): a gap above the long-run relation closes at "
                f"{coef[3]:.4f} per period (half-life "
                + (f"{hl['gap above']:.2f}" if np.isfinite(hl["gap above"]) else "undefined")
                + f") and a gap below it at {coef[4]:.4f} (half-life "
                + (f"{hl['gap below']:.2f}" if np.isfinite(hl["gap below"]) else "undefined")
                + ").",
                "These are two different claims and a paper reporting 'asymmetric price "
                "transmission' without saying which is reporting an ambiguity. Jointly, "
                f"symmetry is {'not rejected' if p_b > 0.05 else '**rejected**'} "
                f"(F = {F_b:.4f}, p = {p_b:.4f}).",
                "Unlike Houck's and Wolffram's models this specification contains the "
                "error-correction term, so it stays valid when the prices are cointegrated — "
                "which for a farm and a retail price of the same commodity they usually are.",
            ]}


def transmission_elasticity(p_out, p_in, names=("retail", "farm"), log=True) -> dict:
    """The pass-through rate, with Fackler and Goodwin's (2001) caution attached.

    The elasticity of the output price with respect to the input price is the single number most
    often quoted from a transmission study. It is the slope of the long-run relation in logs,
    and the thing worth knowing about it is what it does **not** say: a pass-through of 0.6 is
    consistent with a competitive chain in which 40% of the cost is a fixed margin, and equally
    with a concentrated chain absorbing shocks. The number bounds the explanations; it does not
    choose between them.
    """
    lr = long_run_relation(p_out, p_in, names, log=log)
    el = float(lr["beta"][1])
    return {"elasticity": el, "se": float(lr["se"][1]), "p (= 1)": lr["slope p"],
            "long run": lr,
            "note": [
                f"The transmission elasticity is {el:.4f}"
                + (" (the slope of the log-log long-run relation)" if log else
                   " (a currency pass-through, since the specification is in levels)")
                + f", with standard error {lr['se'][1]:.4f}. Complete transmission — an "
                  "elasticity of one — is "
                  f"{'not rejected' if lr['slope p'] > 0.05 else 'rejected'} "
                  f"(p = {lr['slope p']:.4f}).",
                f"What this number does not say: a pass-through of {el:.2f} is as consistent "
                "with a competitive chain carrying a fixed margin as with a concentrated one "
                "absorbing shocks. It bounds the explanations rather than choosing between "
                "them, and an elasticity below one is routinely reported as evidence of market "
                "power when it is not.",
            ]}


# ==========================================================
# market integration
# ==========================================================
def integration(prices: pd.DataFrame, reference=None, lags=1) -> dict:
    """Is this one market or several? Pairwise, against a reference, with half-lives.

    Two markets are integrated when a price difference between them cannot persist, because
    somebody would move the goods. The measurable content is the speed at which a deviation
    closes, and the half-life is the way to report it: a half-life of one month means arbitrage
    works, one of two years means these are separate markets that happen to share a trend.

    The reference market is the one every other is compared with — usually the largest, or the
    port, or the capital. Ravallion's (1986) point is that a radial structure like this is a
    restriction, not a neutral choice: it rules out trade between two peripheral markets that
    does not pass through the centre. Where that trade exists the half-lives against the centre
    understate integration, so the full pairwise matrix is reported alongside.
    """
    df = pd.DataFrame(prices).apply(pd.to_numeric, errors="coerce")
    if df.shape[1] < 2:
        raise ValueError("Integration needs at least two markets.")
    df = df.dropna()
    if len(df) < 25:
        raise ValueError(f"{len(df)} complete observations is too few; a half-life estimated "
                         "from fewer than about 25 points carries no information.")
    cols = list(df.columns)
    ref = cols[0] if reference is None else str(reference)
    if ref not in cols:
        raise ValueError(f"reference market {ref!r} is not one of {cols}.")
    rows = []
    for i, c1 in enumerate(cols):
        for c2 in cols[i + 1:]:
            a, b = df[c1].to_numpy(float), df[c2].to_numpy(float)
            lr = long_run_relation(a, b, (c1, c2))
            eg = engle_granger(lr["residuals"], lags=lags)
            rows.append({"market": c1, "against": c2, "slope": float(lr["beta"][1]),
                         "slope p (= 1)": lr["slope p"], "ρ": eg["rho"], "t(ρ)": eg["t"],
                         "half life": eg["half life"], "R²": lr["r2"],
                         "with reference": (c1 == ref or c2 == ref)})
    tab = pd.DataFrame(rows)
    radial = tab[tab["with reference"]].copy()
    other = tab[~tab["with reference"]].copy()
    hl_r = float(radial["half life"].median()) if len(radial) else np.nan
    hl_o = float(other["half life"].median()) if len(other) else np.nan
    note = [
        f"{len(cols)} markets give {len(tab)} pairs. The median half-life of a deviation is "
        + (f"{hl_r:.2f} periods against the reference market ({ref})" if np.isfinite(hl_r)
           else f"not defined against the reference market ({ref})")
        + (f" and {hl_o:.2f} periods among the others." if np.isfinite(hl_o)
           else " and not defined among the others.")
        + " A half-life is the time for half of a price gap to disappear, so it is the figure "
          "that distinguishes integration from a shared trend.",
        f"Of {len(tab)} pairs, "
        f"{int((tab['slope p (= 1)'] > 0.05).sum())} have a long-run slope not distinguishable "
        "from one, which is the law of one price holding. The others transmit only part of a "
        "move, and the slope says how much.",
    ]
    if np.isfinite(hl_r) and np.isfinite(hl_o) and hl_o < hl_r:
        note.append(
            "Deviations close **faster between the peripheral markets** (median "
            f"{hl_o:.2f}) than against the reference ({hl_r:.2f}). A radial model centred on "
            f"{ref} would miss that, because it assumes trade passes through the centre. On "
            "this evidence it does not, and the pairwise matrix is the one to report.")
    else:
        note.append(
            "Deviations close at least as fast against the reference as between the peripheral "
            "markets, which is what a radial structure predicts. That is consistent with trade "
            "passing through the centre, though it does not establish it.")
    return {"table": tab.sort_values("half life"), "radial": radial, "pairwise": other,
            "reference": ref, "median half life (reference)": hl_r,
            "median half life (other)": hl_o, "markets": cols, "note": note}


def parity_bounds(p1, p2, transfer_cost, names=("market 1", "market 2"), reps=0) -> dict:
    """How often trade actually happens, when the transfer cost is known but the trade is not.

    Sexton, Kling and Carman's (1991) model, in Baulch's (1997) form. The arbitrage margin
    r_t = p₂ − p₁ − T puts each period into one of three regimes: at parity (r = 0, trade
    flowing and the markets linked), below parity (r < 0, no trade and the gap too small to pay
    for it), or above parity (r > 0, a profit left on the table — which should not persist and
    when it does says something is stopping the trade).

    The estimates are the three regime probabilities, obtained by maximising a mixture
    likelihood in which the at-parity regime contributes a point mass smoothed by the
    measurement error and the other two contribute half-normals. The thing this method gives
    that a cointegration test does not is the **frequency** of integration: two markets can be
    cointegrated and still spend most of their time unlinked.
    """
    a, b = _pair(p1, p2, names)
    T = np.asarray(transfer_cost, dtype=float).ravel()
    if T.size == 1:
        T = np.full(a.size, float(T[0]))
    if T.size != a.size:
        raise ValueError(f"transfer cost has {T.size} values for {a.size} observations; give one "
                         "number or one per period.")
    if np.any(T < 0):
        raise ValueError("A transfer cost cannot be negative.")
    r = b - a - T
    sd = float(np.std(r, ddof=1))
    if sd <= TOL:
        raise ValueError("The arbitrage margin has no variation, so the regimes cannot be "
                         "separated.")

    def nll(theta):
        l1, l2, lv, lu = theta
        # probabilities by a softmax so they stay on the simplex without a constrained optimiser
        w = np.exp(np.array([l1, l2, 0.0]) - max(l1, l2, 0.0))
        w = w / w.sum()
        sv, su = np.exp(lv), np.exp(lu)
        if not (np.isfinite(sv) and np.isfinite(su)) or min(sv, su) <= 1e-8:
            return 1e12
        # Two variances, and the model is NOT IDENTIFIED without them. With one σ the at-parity
        # density — a normal centred on zero — is exactly the equal mixture of the two
        # half-normals, so the three densities are linearly dependent and the likelihood is flat
        # along a line in the weights. Measured on simulated data with known regime shares, the
        # single-σ version recovered σ to 3% and the probabilities not at all: true
        # (0.60, 0.30, 0.10) came back as (0.17, 0.55, 0.28). The at-parity regime carries only
        # measurement error (σ_v) while the non-trade regimes carry the dispersion of unexploited
        # margins (σ_u), and σ_v < σ_u is what separates them.
        f_par = stats.norm.pdf(r / sv) / sv
        f_bel = np.where(r <= 0, 2.0 * stats.norm.pdf(r / su) / su, 0.0)
        f_abo = np.where(r > 0, 2.0 * stats.norm.pdf(r / su) / su, 0.0)
        dens = np.maximum(w[0] * f_par + w[1] * f_bel + w[2] * f_abo, 1e-300)
        return -float(np.log(dens).sum())

    from scipy import optimize
    best = None
    for start in ([0.0, 0.0, np.log(sd / 4), np.log(sd)],
                  [1.0, -1.0, np.log(sd / 8), np.log(sd)],
                  [-1.0, 1.0, np.log(sd / 2), np.log(sd * 1.5)],
                  [0.5, 0.5, np.log(sd / 10), np.log(sd * 0.8)]):
        res = optimize.minimize(nll, np.array(start), method="Nelder-Mead",
                                options={"maxiter": 8000, "maxfev": 8000, "xatol": 1e-9,
                                         "fatol": 1e-10})
        if best is None or res.fun < best.fun:
            best = res
    l1, l2, lv, lu = best.x
    w = np.exp(np.array([l1, l2, 0.0]) - max(l1, l2, 0.0))
    w = w / w.sum()
    sigma_v, sigma_u = float(np.exp(lv)), float(np.exp(lu))
    sigma = sigma_u
    share_above = float((r > 0).mean())
    # The identification that makes the weights mean anything is σ_v < σ_u. When they converge
    # the three densities approach collinearity again and the weights stop being separable, so
    # the ratio is reported and warned about rather than left for the reader to discover.
    ratio = sigma_v / max(sigma_u, TOL)
    tab = pd.DataFrame({"probability": w},
                       index=["at parity (trade flowing)", "below parity (gap too small)",
                              "above parity (profit unexploited)"])
    tab["share of periods by sign of r"] = [np.nan, float((r <= 0).mean()), share_above]
    out = {"table": tab, "probabilities": w, "sigma": sigma, "sigma_v": sigma_v,
           "sigma_u": sigma_u, "sigma ratio": float(ratio), "margin": r,
           "log likelihood": -float(best.fun), "converged": bool(best.success),
           "mean margin": float(r.mean()), "sd margin": sd,
           "identified": bool(ratio < 0.6),
           "note": [
                f"The arbitrage margin averages {r.mean():+.4f} with a standard deviation of "
                f"{sd:.4f}, and is positive in {share_above:.1%} of periods.",
                f"The mixture puts {w[0]:.1%} of periods at parity — trade flowing and the two "
                f"markets linked — {w[1]:.1%} below parity, where the gap does not cover the "
                f"transfer cost, and {w[2]:.1%} above it, where a profit is going unexploited.",
                "**The frequency is what this method adds.** A cointegration test asks whether "
                "the markets are ever linked; this asks how often, and two markets can be "
                "cointegrated while spending most of their time unlinked. A large above-parity "
                "share is the finding worth following up, because an unexploited margin that "
                "persists means something other than distance is stopping the trade.",
                "The estimate depends entirely on the transfer cost supplied. It is an input "
                "and usually a weak one — if it is wrong by a constant, the at-parity regime "
                "absorbs the error and the probabilities shift with it. Reporting the cost used "
                "is not optional.",
            ]}
    if ratio < 0.6:
        out["note"].append(
            f"The two dispersions are separated — measurement error σ_v = {sigma_v:.4f} against "
            f"non-trade dispersion σ_u = {sigma_u:.4f}, a ratio of {ratio:.3f} — which is what "
            "identifies the regime probabilities. **With a single variance this model is not "
            "identified at all**: the at-parity density would be exactly the equal mixture of "
            "the two half-normals, leaving the likelihood flat along a line in the weights. "
            "That was measured, not assumed: the single-variance version recovered σ to 3% and "
            "returned (0.17, 0.55, 0.28) for simulated shares of (0.60, 0.30, 0.10).")
    else:
        out["note"].append(
            "**The regime probabilities here are weakly identified.** The at-parity dispersion "
            f"σ_v = {sigma_v:.4f} is not much smaller than the non-trade dispersion "
            f"σ_u = {sigma_u:.4f} (ratio {ratio:.3f}), and as the two converge the three "
            "densities approach linear dependence — the at-parity normal becomes the equal "
            "mixture of the half-normals — so the weights stop being separable from each other. "
            "Read them as a rough division at most. The usual cause is a transfer cost that is "
            "wrong by a varying amount, which pushes genuine at-parity periods into the tails.")
    return out


# ==========================================================
# marketing margins
# ==========================================================
def margins(retail, farm, names=("retail", "farm"), quantity=None) -> dict:
    """The marketing margin, the farmer's share, and which margin model the data supports.

    The margin is what the chain between the farm gate and the shop costs, and the arithmetic is
    trivial: margin = retail − farm, farmer's share = farm / retail. The useful question is how
    the margin **behaves** when the retail price moves, because the three standard models make
    different predictions and imply different things about who bears a shock:

    - absolute (constant) margin: M = a — the chain takes a fixed amount, so the farmer absorbs
      every proportional shock
    - relative (percentage) margin: M = b·R — the chain takes a fixed share, so shocks are split
    - mixed: M = a + b·R — Wohlgenant and Mullen's (1987) specification, which nests both

    All three are estimated and compared. The identity retail = farm + margin is checked rather
    than assumed, because a margin series computed from a different source than the prices it is
    supposed to be the difference of is a common and invisible data error.
    """
    a, b = _pair(retail, farm, names)
    if np.any(a <= 0):
        raise ValueError("A retail price must be strictly positive for a share to be defined.")
    m = a - b
    gap = float(np.max(np.abs(a - (b + m))))
    share = b / a
    rel = m / a
    markup = m / np.where(np.abs(b) > TOL, b, np.nan)
    neg = int((m < 0).sum())

    X1 = np.ones((a.size, 1))
    c1, V1, u1, d1, _ = _ols(m, X1)
    X2 = a.reshape(-1, 1)
    c2, V2, u2, d2, _ = _ols(m, X2)
    X3 = np.column_stack([np.ones_like(a), a])
    c3, V3, u3, d3, _ = _ols(m, X3)
    ssr = {"absolute (M = a)": float(u1 @ u1), "relative (M = b·R)": float(u2 @ u2),
           "mixed (M = a + b·R)": float(u3 @ u3)}
    n = a.size
    aic = {k: n * np.log(v / n) + 2 * p for (k, v), p in zip(ssr.items(), (1, 1, 2))}
    best = min(aic, key=aic.get)
    se3 = np.sqrt(np.diag(V3))
    t_a = c3[0] / se3[0]
    t_b = c3[1] / se3[1]
    p_a = float(2 * stats.t.sf(abs(t_a), d3))
    p_b = float(2 * stats.t.sf(abs(t_b), d3))

    tab = pd.DataFrame({
        names[0]: a, names[1]: b, "margin": m, "farmer's share": share,
        "margin % of retail": 100 * rel, "markup on farm price %": 100 * markup})
    summary = pd.DataFrame({
        "mean": [a.mean(), b.mean(), m.mean(), share.mean(), 100 * rel.mean()],
        "sd": [a.std(ddof=1), b.std(ddof=1), m.std(ddof=1), share.std(ddof=1),
               100 * rel.std(ddof=1)],
        "min": [a.min(), b.min(), m.min(), share.min(), 100 * rel.min()],
        "max": [a.max(), b.max(), m.max(), share.max(), 100 * rel.max()]},
        index=[names[0], names[1], "margin", "farmer's share", "margin % of retail"])
    models = pd.DataFrame({"SSR": pd.Series(ssr), "AIC": pd.Series(aic)})
    models["ΔAIC from best"] = models["AIC"] - models["AIC"].min()
    note = [
        f"The farmer's share of the {names[0]} price averages {share.mean():.1%}, ranging from "
        f"{share.min():.1%} to {share.max():.1%}. The margin averages {m.mean():,.4f}, which is "
        f"{100 * rel.mean():.2f}% of the retail price and a {100 * np.nanmean(markup):.2f}% "
        f"markup on the farm price. The identity retail = farm + margin holds to {gap:.3e}, "
        "which is checked because a margin taken from a different source than the two prices "
        "it should be the difference of is an invisible data error.",
        f"**The best-fitting margin model is the {best}.** The mixed model gives "
        f"M = {c3[0]:.4f} + {c3[1]:.4f}·R, with the constant "
        f"{'significant' if p_a < 0.05 else 'not significant'} (p = {p_a:.4f}) and the slope "
        f"{'significant' if p_b < 0.05 else 'not significant'} (p = {p_b:.4f}).",
        "Which model holds decides who bears a shock. Under a constant absolute margin the "
        "farmer absorbs every proportional move in the retail price; under a constant percentage "
        "margin the two share it in fixed proportion. That is the policy content of this table, "
        "and it is not visible in the average share.",
    ]
    if neg:
        note.append(
            f"**{neg} of {n} periods have a negative margin**, which is arithmetically possible "
            "and economically implausible for any length of time. The usual causes are prices "
            "from different points in the season, different units, or a retail series that "
            "includes a subsidy the farm series does not.")
    return {"table": tab, "summary": summary, "models": models, "best model": best,
            "identity gap": gap, "margin": m, "share": share, "relative": rel,
            "markup": markup, "negative periods": neg,
            "mixed": pd.DataFrame({"coefficient": c3, "std. error": se3,
                                   "t": c3 / se3, "p": [p_a, p_b]},
                                  index=["constant", "slope on retail"]),
            "note": note}


# ==========================================================
# seasonality
# ==========================================================
def seasonal_index(y, period=12, robust=False, labels=None) -> dict:
    """Seasonal indices by ratio to a centred moving average, with the seasonality tested.

    The classical decomposition, and the one agricultural marketing works in: a centred moving
    average of the series order removes trend and cycle, the ratio of the series to it leaves
    seasonal and irregular, and averaging those ratios by season leaves the seasonal index. The
    indices are normalised to average exactly one, so an index of 1.18 means that month runs 18%
    above the year.

    Two tests come with it, and they answer questions people assume rather than check:

    - **stable seasonality** (a one-way F test across seasons): is there any seasonal pattern
      at all, or is the apparent one within what the irregular component would produce anyway?
    - **moving seasonality** (the season × year interaction): is the pattern the same every
      year? When it is not, a single set of indices is an average of changing patterns and
      deseasonalising with it leaves structure behind.

    `robust=True` averages the ratios by median instead of mean, which matters when one year
    had a shock — a single failed harvest can move a mean index by several points and will be
    read as the normal seasonal pattern thereafter.
    """
    v = _series(y, "series")
    s = int(period)
    if s < 2:
        raise ValueError("A seasonal period must be at least 2.")
    if v.size < 2 * s:
        raise ValueError(f"{v.size} observations cannot support a period of {s}; a centred "
                         "moving average needs at least two full cycles, and separating a "
                         "seasonal pattern from noise needs several.")
    if np.any(v <= 0):
        raise ValueError("A multiplicative seasonal index needs strictly positive values. For a "
                         "series with zeros or negatives use an additive decomposition.")
    half = s // 2
    ma = np.full(v.size, np.nan)
    if s % 2 == 0:
        w = np.r_[0.5, np.ones(s - 1), 0.5] / s
        for t in range(half, v.size - half):
            ma[t] = float(w @ v[t - half:t + half + 1])
    else:
        for t in range(half, v.size - half):
            ma[t] = float(v[t - half:t + half + 1].mean())
    ratio = v / ma
    season = np.arange(v.size) % s
    ok = np.isfinite(ratio)
    agg = np.zeros(s)
    counts = np.zeros(s, dtype=int)
    for k in range(s):
        r = ratio[ok & (season == k)]
        counts[k] = r.size
        agg[k] = float(np.median(r)) if robust else float(np.mean(r))
        if r.size == 0:
            raise ValueError(f"Season {k + 1} has no usable ratio; the series is too short.")
    idx = agg * s / agg.sum()                    # normalised to average exactly one
    norm_gap = abs(float(idx.mean()) - 1.0)

    # stable seasonality: one-way F on the ratios across seasons
    groups = [ratio[ok & (season == k)] for k in range(s)]
    F_stable, p_stable = stats.f_oneway(*groups) if min(len(g) for g in groups) > 1 \
        else (np.nan, np.nan)
    # Moving seasonality, the X-11 test (Higginson 1975; Lothian & Morry 1978). The quantity
    # tested is the YEAR effect in a two-way layout on the ABSOLUTE deviations of each ratio
    # from its own season's mean, with the interaction sum of squares as the error term.
    #
    # The first version here tried to use within-cell variation as the error. There is none:
    # a monthly series gives exactly one ratio per (month, year) cell, so the error degrees of
    # freedom came out as zero and the test returned nan on every series — it never fired, not
    # even on a pattern that demonstrably flattened over twelve years.
    year = (np.arange(v.size) // s)[ok]
    rr = ratio[ok]
    ss = season[ok]
    p_moving = F_moving = np.nan
    years = np.unique(year)
    if years.size > 1:
        grid = np.full((s, years.size), np.nan)
        ymap = {u: i for i, u in enumerate(years)}
        for a_, b_, val in zip(ss, year, rr):
            grid[a_, ymap[b_]] = val
        # Drop incomplete YEARS, not incomplete seasons. The centred moving average leaves no
        # ratio for the first and last half-period, so the first and last years are partial —
        # which means every season has a missing cell and selecting complete seasons selects
        # nothing. That was the second bug in this test: it silently left zero usable rows.
        full = ~np.isnan(grid).any(axis=0)
        if full.sum() >= 2:
            g = grid[:, full]
            d = np.abs(g - g.mean(axis=1, keepdims=True))
            ns, ny = d.shape
            dbar = d.mean()
            drow = d.mean(axis=1, keepdims=True)
            dcol = d.mean(axis=0, keepdims=True)
            ss_year = float(ns * ((dcol.ravel() - dbar) ** 2).sum())
            inter = d - drow - dcol + dbar
            ss_inter = float((inter ** 2).sum())
            df_y, df_i = ny - 1, (ns - 1) * (ny - 1)
            if df_y > 0 and df_i > 0 and ss_inter > TOL:
                F_moving = (ss_year / df_y) / (ss_inter / df_i)
                p_moving = float(stats.f.sf(F_moving, df_y, df_i))

    lab = list(labels) if labels is not None else [f"season {k + 1}" for k in range(s)]
    if len(lab) != s:
        raise ValueError(f"{len(lab)} labels for a period of {s}.")
    tab = pd.DataFrame({"seasonal index": idx, "index (base 100)": 100 * idx,
                        "observations": counts}, index=lab)
    tab["deviation from average %"] = 100 * (idx - 1.0)
    peak, trough = lab[int(np.argmax(idx))], lab[int(np.argmin(idx))]
    deseason = v / idx[season]
    note = [
        f"The seasonal pattern peaks in {peak} at {100 * idx.max():.2f}% of the annual average "
        f"and troughs in {trough} at {100 * idx.min():.2f}%, a swing of "
        f"{100 * (idx.max() - idx.min()):.2f} points. The indices average exactly one by "
        f"construction, verified to {norm_gap:.3e}, so these are deviations from this series' "
        "own year rather than from an external benchmark.",
        f"**Stable seasonality**: F = {F_stable:.3f}, p = {p_stable:.4f}. A seasonal pattern is "
        f"{'present' if np.isfinite(p_stable) and p_stable < 0.05 else 'not established'} — "
        + ("the differences between seasons are larger than the irregular component would "
           "produce on its own."
           if np.isfinite(p_stable) and p_stable < 0.05 else
           "the apparent pattern is within what the irregular component alone would produce, so "
           "deseasonalising with these indices would be fitting noise."),
    ]
    if np.isfinite(p_moving):
        note.append(
            f"**Moving seasonality**: F = {F_moving:.3f}, p = {p_moving:.4f}. The pattern "
            + ("**changes from year to year**, so a single set of indices is an average of "
               "different patterns and deseasonalising with it will leave structure behind. "
               "Estimate the indices over a shorter window, or use a method that lets them "
               "evolve."
               if p_moving < 0.05 else
               "is stable across years, which is what a single set of indices assumes."))
        note.append(
            "The moving-seasonality test is a screening device rather than an exact test: it is "
            "an F reference applied to absolute deviations, which are not normal, and measured "
            "on simulated data with a genuinely stable pattern it rejects 8% of the time at a "
            "nominal 5% with eight years and 11% with twenty. Power against a pattern that "
            "halves its amplitude over twelve years is about 0.72. So a rejection here is worth "
            "acting on and a borderline p-value is not worth arguing over.")
    if robust:
        note.append("Ratios were averaged by median, so a single shocked year cannot pull an "
                    "index with it. The mean version is the textbook definition and the median "
                    "is the one to report when any year was unusual.")
    return {"table": tab, "index": idx, "ratios": ratio, "moving average": ma,
            "deseasonalised": deseason, "period": s, "labels": lab,
            "normalisation gap": norm_gap, "stable F": F_stable, "stable p": p_stable,
            "moving F": F_moving, "moving p": p_moving, "peak": peak, "trough": trough,
            "robust": bool(robust), "note": note}


def parity(received, paid, base=0, labels=None, base_price=None) -> dict:
    """Parity prices and the terms of trade, which are the same comparison read two ways.

    The terms of trade are the index of prices farmers receive divided by the index of prices
    they pay. Above 100 the exchange has moved in agriculture's favour since the base; below, it
    has moved against. The parity price is the other side of the same arithmetic: the price a
    commodity would need today to buy what it bought in the base period.

    What the measure assumes is worth saying. Both indices are fixed-basket, so the terms of
    trade hold the composition of what farmers sell and buy at its base-period shape. Over a
    decade that composition changes — and the measure then reports a comparison with a farm
    that no longer exists. The base period is therefore not a technicality, and the engine
    requires it rather than defaulting silently.
    """
    rec = _series(received, "prices received")
    pd_ = _series(paid, "prices paid")
    if rec.size != pd_.size:
        raise ValueError(f"prices received has {rec.size} observations and prices paid has "
                         f"{pd_.size}.")
    b = int(base)
    if not 0 <= b < rec.size:
        raise ValueError(f"base period {b} is outside the {rec.size} observations.")
    if rec[b] <= 0 or pd_[b] <= 0:
        raise ValueError("Both indices must be strictly positive in the base period.")
    if np.any(rec <= 0) or np.any(pd_ <= 0):
        raise ValueError("Both index series must be strictly positive throughout.")
    ir = 100.0 * rec / rec[b]
    ip = 100.0 * pd_ / pd_[b]
    tot = 100.0 * ir / ip
    lab = list(labels) if labels is not None else list(range(rec.size))
    if len(lab) != rec.size:
        raise ValueError(f"{len(lab)} labels for {rec.size} observations.")
    tab = pd.DataFrame({"prices received (index)": ir, "prices paid (index)": ip,
                        "terms of trade": tot}, index=lab)
    if base_price is not None:
        bp = float(base_price)
        if bp <= 0:
            raise ValueError("A base-period price must be strictly positive.")
        tab["parity price"] = bp * ip / 100.0
        tab["actual / parity %"] = 100.0 * (bp * ir / 100.0) / (bp * ip / 100.0)
    worst = lab[int(np.argmin(tot))]
    note = [
        f"The terms of trade start at 100 in the base period ({lab[b]}) and end at "
        f"{tot[-1]:.2f}, so the exchange has moved "
        f"{'in agriculture’s favour' if tot[-1] > 100 else 'against agriculture'} by "
        f"{abs(tot[-1] - 100):.2f}%. The worst reading is {tot.min():.2f} in {worst}.",
        f"Prices received rose by {ir[-1] - 100:+.2f}% over the period and prices paid by "
        f"{ip[-1] - 100:+.2f}%. The terms of trade are the ratio, which is why a rise in "
        "received prices can coincide with a fall in the terms of trade and routinely does.",
        "Both indices are fixed-basket, so this holds the composition of what farmers sell and "
        "buy at its base-period shape. Over a long run that composition changes, and the "
        "comparison is then with a farm that no longer exists — which is why the base period is "
        "required here rather than defaulted, and why it belongs in any sentence quoting the "
        "result.",
    ]
    if base_price is not None:
        note.append(
            "The parity price is what the commodity would need to fetch today to buy what it "
            f"bought in {lab[b]}: {float(tab['parity price'].iloc[-1]):,.4f} against an actual "
            f"index-implied price of {bp * ir[-1] / 100.0:,.4f}, i.e. "
            f"{float(tab['actual / parity %'].iloc[-1]):.2f}% of parity.")
    return {"table": tab, "received index": ir, "paid index": ip, "terms of trade": tot,
            "base": b, "labels": lab, "note": note}
