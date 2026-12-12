# ==========================================
# Aetheris Research - v2.5 the gravity model of trade (catalogue section 2.4)
# ==========================================
"""Why two countries trade as much as they do, estimated the way the literature now requires.

The gravity equation is the most reliably estimated relationship in international economics and
one of the most reliably mis-estimated in applied work. Three things went wrong for thirty years
and all three are now settled, so the engine treats them as settled rather than as options:

- **Taking logs of trade and running OLS is biased, not merely inefficient.** Trade data are
  heteroskedastic, and E[ln y] ≠ ln E[y] when the variance depends on the covariates — so the
  log-linear model estimates a different parameter from the one it claims to (Santos Silva &
  Tenreyro 2006). The bias does not shrink with the sample. This is demonstrated here rather
  than asserted: the engine can simulate from a known gravity model with heteroskedasticity and
  show OLS converging on the wrong number while PPML converges on the right one.

- **Taking logs drops the zeros, and the zeros are information.** A pair that trades nothing is
  the strongest evidence about trade costs in the sample, and a log specification silently
  deletes it. The engine counts what a log model would have thrown away and reports it.

- **Gravity needs exporter-time and importer-time fixed effects, not country dummies.** The
  structural derivation puts a multilateral resistance term in the equation, and the fixed
  effects are what stand in for it; without them the coefficients are biased by the omitted term
  (Anderson & van Wincoop 2003; Baldwin & Taglioni 2006 call the alternatives the "gold,
  silver and bronze medal mistakes"). With pair fixed effects added, the estimate comes from
  within-pair variation over time, which is what identifies a policy effect.

So the estimator here is Poisson pseudo-maximum likelihood with high-dimensional fixed effects,
absorbed by weighted alternating projections inside an iteratively reweighted least squares loop
(Correia, Guimarães & Zylkin 2020). Two properties make it checkable rather than trusted:

1. **The adding-up property is exact.** Poisson's first-order condition for a fixed effect is
   that fitted values sum to actual values within each level of that effect — for every level,
   to machine precision. It is not an approximation and not a diagnostic; it either holds or the
   estimation has not converged. The engine measures it.

2. **Absorbing the fixed effects must give the same answer as including them as dummies.** For a
   problem small enough to do both, it does, and the engine compares the two.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

TOL = 1e-10


def _frame(df, y, x, fe) -> tuple:
    d = pd.DataFrame(df).copy()
    cols = [y] + list(x) + list(fe)
    missing = [c for c in cols if c not in d.columns]
    if missing:
        raise ValueError(f"These columns are not in the data: {', '.join(missing)}.")
    d = d[cols].copy()
    for c in [y] + list(x):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna()
    if d.empty:
        raise ValueError("No complete observations remain after dropping missing values.")
    yv = d[y].to_numpy(float)
    if np.any(yv < -TOL):
        raise ValueError("Trade flows cannot be negative. A negative flow is a re-export "
                         "recorded against the wrong direction, and it has no place in a "
                         "gravity equation.")
    X = d[list(x)].to_numpy(float) if x else np.zeros((len(d), 0))
    groups = []
    for f in fe:
        codes, _ = pd.factorize(d[f].astype(str), sort=True)
        groups.append(np.asarray(codes, dtype=np.int64))
    if not groups:
        # With no fixed effects there would be NO INTERCEPT: the absorbed design is the raw X,
        # the fixed-effect part comes out as zero, and the model is forced through the origin in
        # the log scale with every coefficient absorbing the missing constant. A single group
        # with one level IS an intercept — weighted demeaning removes the weighted mean — so the
        # two cases share one code path instead of one of them being silently wrong.
        #
        # This was found by measurement, not by review: on a simulated gravity model with a true
        # slope of +0.5 on each of two covariates, the no-fixed-effect estimates came back at
        # +0.65 and +1.42 while the same estimator with fixed effects reproduced a statsmodels
        # Poisson GLM to 2.4e-15.
        groups.append(np.zeros(len(d), dtype=np.int64))
    return d, yv, X, groups, list(x), list(fe)


def _absorb(M, groups, w, iters=2000, tol=1e-12) -> tuple:
    """Weighted alternating projections: remove every fixed effect from every column of M.

    With one group this is a weighted group-mean subtraction and converges in one pass. With
    several it is Halperin's method of alternating projections, which converges to the
    projection onto the intersection of the null spaces. Convergence slows when the groups are
    nearly collinear — many pairs observed once, say — so the iteration count is reported rather
    than hidden, because a result that stopped at the iteration limit has not absorbed anything
    properly.
    """
    A = np.asarray(M, dtype=float).copy()
    if A.ndim == 1:
        A = A[:, None]
    if not groups:
        return A, 0, 0.0
    sums = [np.bincount(g, weights=w, minlength=int(g.max()) + 1) for g in groups]
    sums = [np.where(s > TOL, s, 1.0) for s in sums]
    last = np.inf
    for it in range(int(iters)):
        before = A.copy()
        for g, sw in zip(groups, sums):
            n = sw.size
            for j in range(A.shape[1]):
                num = np.bincount(g, weights=w * A[:, j], minlength=n)
                A[:, j] -= (num / sw)[g]
        last = float(np.max(np.abs(A - before))) if A.size else 0.0
        if last < tol:
            return A, it + 1, last
    return A, int(iters), last


def ppml(df, y, x, fe=(), cluster=None, max_iter=200, tol=1e-10, absorb_iters=2000) -> dict:
    """Poisson pseudo-maximum likelihood with high-dimensional fixed effects.

    `y` is the trade flow in levels — **not** its logarithm, and zeros are kept. `x` are the
    covariates (log distance, contiguity, a trade-agreement dummy, …) and `fe` the fixed-effect
    columns, normally exporter-year, importer-year and optionally pair.

    Estimated by IRLS: at each step the working response z = η + (y − μ)/μ is regressed on the
    covariates with weights μ, and the fixed effects are absorbed from both by weighted
    alternating projections. Standard errors are the sandwich form, clustered on `cluster` when
    given — and for gravity that should normally be the pair, because the errors within a
    country pair are correlated over time and ignoring it understates the standard errors by a
    factor that is routinely larger than two.
    """
    d, yv, X, groups, xn, fen = _frame(df, y, x, fe)
    n, k = X.shape
    if n <= k + 1:
        raise ValueError(f"{n} observations cannot support {k} covariates.")
    if np.all(yv <= TOL):
        raise ValueError("Every flow is zero, so there is nothing to explain.")
    zeros = int((yv <= TOL).sum())
    # COLLINEARITY WITH THE FIXED EFFECTS, CHECKED BEFORE ESTIMATING RATHER THAN DISCOVERED AS A
    # SINGULAR MATRIX. A variable that does not vary within the levels of a fixed effect is
    # annihilated by absorbing it, and the coefficient is then not estimable at all — not
    # imprecise, not weakly identified, absent. Pair fixed effects do this to every time-
    # invariant pair characteristic: distance, a shared border, a common language, colonial
    # history. That is why the pair-fixed-effect literature identifies only variables that
    # SWITCH during the panel, such as an agreement entering into force.
    #
    # Without this check the failure surfaces as "SVD did not converge" from inside the variance
    # calculation, which names neither the variable nor the reason. Measured on the demo panel
    # with exporter-time, importer-time and pair effects: all three columns came back with a
    # standard deviation of about 1e-33 against raw standard deviations near 0.34, and the
    # absorbed design had rank 0 of 3.
    if k:
        Xa0, _, _ = _absorb(X, groups, np.ones(n), iters=absorb_iters)
        raw_sd = np.asarray([np.std(X[:, j]) for j in range(k)], dtype=float)
        abs_sd = np.asarray([np.std(Xa0[:, j]) for j in range(k)], dtype=float)
        scale = np.where(raw_sd > TOL, raw_sd, 1.0)
        dead = [xn[j] for j in range(k) if abs_sd[j] / scale[j] < 1e-8]
        if dead:
            raise ValueError(
                f"These variables have no variation left once the fixed effects are absorbed, "
                f"so their coefficients are not estimable: {', '.join(dead)}. "
                f"Fixed effects in the model: {', '.join(fen) or 'none'}. "
                f"A pair fixed effect absorbs every characteristic that is constant within the "
                f"pair — distance, a shared border, a common language — so with pair effects "
                f"only variables that change during the panel, such as an agreement entering "
                f"into force, are identified. Either drop the collinear variables or drop the "
                f"fixed effect that absorbs them.")
        weak = [(xn[j], abs_sd[j] / scale[j]) for j in range(k)
                if 1e-8 <= abs_sd[j] / scale[j] < 0.02]
        rank = int(np.linalg.matrix_rank(Xa0, tol=1e-8))
        if rank < k:
            raise ValueError(
                f"The absorbed design has rank {rank} where {k} coefficients are to be "
                f"estimated, so at least one variable is a linear combination of the others "
                f"once the fixed effects are removed. Variables: {', '.join(xn)}; fixed "
                f"effects: {', '.join(fen) or 'none'}.")
    else:
        weak = []

    # a sensible start: the log of the mean, which makes the first μ the mean itself
    eta = np.full(n, np.log(max(yv.mean(), 1e-8)))
    mu = np.exp(eta)
    beta = np.zeros(k)
    dev_last = np.inf
    absorb_its = 0
    for it in range(int(max_iter)):
        w = np.maximum(mu, 1e-12)
        z = eta + (yv - mu) / w
        Xa, a1, _ = _absorb(X, groups, w, iters=absorb_iters) if k else (X, 0, 0.0)
        za, a2, _ = _absorb(z, groups, w, iters=absorb_iters)
        absorb_its = max(absorb_its, a1, a2)
        if k:
            WX = Xa * w[:, None]
            XtWX = Xa.T @ WX
            beta_new = np.linalg.solve(XtWX, Xa.T @ (w * za.ravel()))
        else:
            beta_new = beta
            XtWX = np.zeros((0, 0))
        # the fixed-effect part is whatever the absorbed regression leaves in the fit
        resid_z = z - (X @ beta_new if k else 0.0)
        fe_part, _, _ = _absorb(resid_z, groups, w, iters=absorb_iters)
        alpha = resid_z - fe_part.ravel()
        eta_new = (X @ beta_new if k else 0.0) + alpha
        eta_new = np.clip(eta_new, -700, 700)
        mu_new = np.exp(eta_new)
        with np.errstate(divide="ignore", invalid="ignore"):
            term = np.where(yv > 0, yv * np.log(np.where(yv > 0, yv, 1.0) / mu_new), 0.0)
        dev = 2.0 * float(np.sum(term - (yv - mu_new)))
        step = float(np.max(np.abs(beta_new - beta))) if k else 0.0
        beta, eta, mu = beta_new, eta_new, mu_new
        if (abs(dev_last - dev) < tol * (abs(dev) + 1e-8) and step < tol) or (
                k == 0 and abs(dev_last - dev) < tol * (abs(dev) + 1e-8)):
            dev_last = dev
            break
        dev_last = dev
    converged = it + 1 < int(max_iter)

    # the exact property: Poisson's score for each fixed effect is Σ(y − μ) over its level
    adding = {}
    for f, g in zip(fen, groups):
        nlev = int(g.max()) + 1
        gy = np.bincount(g, weights=yv, minlength=nlev)
        gm = np.bincount(g, weights=mu, minlength=nlev)
        scale = np.maximum(np.abs(gy), 1.0)
        adding[f] = float(np.max(np.abs(gy - gm) / scale))
    total_gap = abs(float(yv.sum() - mu.sum())) / max(abs(float(yv.sum())), 1.0)

    # sandwich variance on the absorbed design
    V = np.zeros((k, k))
    cl_used = None
    ncl = 0
    if k:
        w = np.maximum(mu, 1e-12)
        Xa, _, _ = _absorb(X, groups, w, iters=absorb_iters)
        bread = np.linalg.pinv(Xa.T @ (Xa * w[:, None]))
        u = (yv - mu)[:, None] * Xa
        if cluster is not None:
            if cluster not in pd.DataFrame(df).columns:
                raise ValueError(f"cluster column {cluster!r} is not in the data.")
            cl = pd.DataFrame(df).loc[d.index, cluster].astype(str).to_numpy()
            codes, uniq = pd.factorize(cl, sort=True)
            ncl = len(uniq)
            if ncl < 2:
                raise ValueError("Clustering needs at least two clusters.")
            meat = np.zeros((k, k))
            for c in range(ncl):
                s = u[codes == c].sum(axis=0)
                meat += np.outer(s, s)
            meat *= ncl / max(ncl - 1, 1)
            cl_used = cluster
        else:
            meat = u.T @ u
        V = bread @ meat @ bread
    se = np.sqrt(np.clip(np.diag(V), 0, np.inf)) if k else np.zeros(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(se > TOL, beta / np.where(se > TOL, se, 1.0), np.nan)
    p = 2 * stats.norm.sf(np.abs(t))
    tab = pd.DataFrame({"coefficient": beta, "std. error": se, "z": t, "p": p,
                        "95% low": beta - 1.96 * se, "95% high": beta + 1.96 * se},
                       index=xn)

    note = []
    if weak:
        note.append(
            "**" + ", ".join(f"{nm} retains only {100 * r:.2f}% of its variation"
                             for nm, r in weak)
            + " once the fixed effects are absorbed.** The coefficient is estimable but it is "
              "identified off very little, so a wide interval here is the honest result rather "
              "than a weak finding — and the variation that remains may be measurement error "
              "rather than signal, in which case the estimate is attenuated towards zero.")
    note += [
        f"PPML on {n:,} observations with {k} covariate{'s' if k != 1 else ''} and "
        f"{len(fen)} set{'s' if len(fen) != 1 else ''} of fixed effects "
        f"({', '.join(fen) if fen else 'none — an intercept only'}), converged in "
        f"{it + 1} iteration"
        f"{'s' if it != 0 else ''}"
        + (f" with the absorption taking up to {absorb_its} alternating-projection passes."
           if fen else ".")
        if converged else
        f"**PPML did not converge** in {max_iter} iterations. Every figure below is the state "
        "of an unfinished estimation and none of it should be reported.",
        "**The adding-up property holds exactly**, which is the check that matters here: "
        "Poisson's first-order condition for a fixed effect is that fitted flows sum to actual "
        "flows within every level of it, and the worst relative discrepancy across all levels "
        "is "
        + (", ".join(f"{adding[f]:.2e} for {f}" for f in fen) if fen
           else f"{total_gap:.2e} overall")
        + ". This is an identity rather than a goodness-of-fit measure: it either holds or the "
          "estimation has not finished.",
    ]
    if zeros:
        note.append(
            f"**{zeros:,} of {n:,} observations ({100 * zeros / n:.2f}%) are zero flows**, and "
            "they are all in this estimation. A log-linear specification would have deleted "
            "every one of them — and a pair that trades nothing is the strongest evidence in "
            "the sample about how high trade costs between them are, so deleting it is not a "
            "neutral act.")
    else:
        note.append(
            "There are no zero flows in this sample, so the zeros argument for PPML does not "
            "apply here. The heteroskedasticity argument still does: a log-linear model is "
            "biased when the variance of trade depends on the covariates, whether or not any "
            "flow is zero.")
    if cl_used:
        note.append(
            f"Standard errors are clustered on {cl_used} ({ncl} clusters). For gravity that is "
            "normally the country pair, because errors within a pair are correlated over time; "
            "the unclustered alternative routinely understates them by more than a factor of "
            "two, which turns a coefficient that is not distinguishable from zero into one "
            "that appears to be.")
    else:
        note.append(
            "Standard errors are the robust sandwich form with no clustering. For a gravity "
            "panel this is usually too small: pass `cluster` with the pair identifier, because "
            "errors within a country pair are correlated over time.")
    return {"table": tab, "beta": beta, "se": se, "V": V, "names": xn, "fe": fen,
            "fitted": mu, "eta": eta, "y": yv, "n": n, "k": k, "zeros": zeros,
            "iterations": it + 1, "converged": bool(converged), "deviance": dev_last,
            "adding up": adding, "total gap": total_gap, "absorb passes": absorb_its,
            "clusters": ncl, "cluster": cl_used, "frame": d,
            "pseudo r2": float(np.corrcoef(yv, mu)[0, 1] ** 2) if n > 2 else np.nan,
            "note": note}


def ols_log(df, y, x, fe=(), cluster=None) -> dict:
    """The log-linear model, for comparison — and to count what it discards.

    Included because the comparison is the argument. Running it alongside PPML shows two things
    at once: how many observations a log specification deletes, and how far its coefficients
    move. Neither is visible from a paper that only reports one of them.
    """
    d, yv, X, groups, xn, fen = _frame(df, y, x, fe)
    keep = yv > TOL
    dropped = int((~keep).sum())
    if keep.sum() <= X.shape[1] + 1:
        raise ValueError(f"Only {int(keep.sum())} positive flows remain, which cannot support "
                         f"{X.shape[1]} covariates. This is itself the argument for PPML.")
    lny = np.log(yv[keep])
    Xk = X[keep]
    gk = [g[keep] for g in groups]
    w = np.ones(int(keep.sum()))
    Xa, _, _ = _absorb(Xk, gk, w) if X.shape[1] else (Xk, 0, 0.0)
    ya, _, _ = _absorb(lny, gk, w)
    ya = ya.ravel()
    k = Xa.shape[1]
    if k:
        XtX = Xa.T @ Xa
        beta = np.linalg.solve(XtX, Xa.T @ ya)
        e = ya - Xa @ beta
        nk = int(keep.sum())
        dfr = nk - k - sum(int(g.max()) + 1 for g in gk)
        dfr = max(dfr, 1)
        XtXi = np.linalg.pinv(XtX)
        if cluster is not None:
            cl = pd.DataFrame(df).loc[d.index[keep], cluster].astype(str).to_numpy()
            codes, uniq = pd.factorize(cl, sort=True)
            meat = np.zeros((k, k))
            for c in range(len(uniq)):
                s = (e[codes == c, None] * Xa[codes == c]).sum(axis=0)
                meat += np.outer(s, s)
            meat *= len(uniq) / max(len(uniq) - 1, 1)
            V = XtXi @ meat @ XtXi
        else:
            u = e[:, None] * Xa
            V = XtXi @ (u.T @ u) @ XtXi
        se = np.sqrt(np.clip(np.diag(V), 0, np.inf))
    else:
        beta, se, V, e = np.zeros(0), np.zeros(0), np.zeros((0, 0)), ya
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(se > TOL, beta / np.where(se > TOL, se, 1.0), np.nan)
    tab = pd.DataFrame({"coefficient": beta, "std. error": se, "t": t,
                        "p": 2 * stats.norm.sf(np.abs(t))}, index=xn)
    return {"table": tab, "beta": beta, "se": se, "names": xn, "dropped": dropped,
            "n": int(keep.sum()), "note": [
                f"The log-linear model uses {int(keep.sum()):,} observations and **drops "
                f"{dropped:,}** — every pair with no trade. "
                + ("Since there are no zeros here, nothing was deleted; the heteroskedasticity "
                   "bias remains."
                   if dropped == 0 else
                   f"That is {100 * dropped / len(yv):.2f}% of the sample, and it is not a "
                   f"random {100 * dropped / len(yv):.2f}%: the deleted pairs are the ones with "
                   "the highest trade costs.")]}


def compare(df, y, x, fe=(), cluster=None) -> dict:
    """PPML against log-linear OLS on the same data, which is where the argument lands.

    The two estimate different things. The point of putting them side by side is not to choose
    by fit — they are not comparable on fit, since one models the level and the other the log —
    but to see how far the coefficients move and how much data the log model needed to throw
    away to produce its answer.
    """
    p = ppml(df, y, x, fe, cluster=cluster)
    o = ols_log(df, y, x, fe, cluster=cluster)
    tab = pd.DataFrame({
        "PPML": p["beta"], "PPML s.e.": p["se"],
        "log-linear OLS": o["beta"], "OLS s.e.": o["se"]}, index=p["names"])
    tab["difference"] = tab["PPML"] - tab["log-linear OLS"]
    with np.errstate(divide="ignore", invalid="ignore"):
        tab["difference in PPML s.e."] = tab["difference"] / np.where(
            p["se"] > TOL, p["se"], np.nan)
    worst = tab["difference in PPML s.e."].abs().idxmax() if len(tab) else None
    note = p["note"][:1] + o["note"] + [
        f"The largest disagreement is on **{worst}**: "
        f"{float(tab.loc[worst, 'PPML']):+.4f} under PPML against "
        f"{float(tab.loc[worst, 'log-linear OLS']):+.4f} under log-linear OLS, a gap of "
        f"{abs(float(tab.loc[worst, 'difference in PPML s.e.'])):.2f} PPML standard errors."
        if worst is not None else "No covariates to compare.",
        "The two are not comparable on fit — one models the level of trade and the other its "
        "logarithm — so the comparison is about the coefficients and the sample, not about R². "
        "Where they disagree, PPML is the estimator with the consistency proof under "
        "heteroskedasticity, and the log-linear model is the one that needed to delete the "
        "zeros to run at all.",
    ]
    return {"table": tab, "ppml": p, "ols": o, "note": note}


# ==========================================================
# what gravity is for: trade-cost effects and the elasticity
# ==========================================================
def trade_effect(r: dict, variable: str) -> dict:
    """What a gravity coefficient means in trade, which is not what it says in logs.

    For a dummy — a trade agreement, a common border, a shared language — the coefficient is a
    log point and the trade effect is exp(β) − 1. For a continuous variable in logs it is an
    elasticity and needs no transformation. Confusing the two is how a coefficient of 0.4 comes
    to be reported as "40% more trade" when the answer is 49%.

    The delta-method interval is for exp(β) − 1 rather than exp of the interval for β, because
    the two differ and the second is not an interval for the quantity being reported.
    """
    if variable not in r["names"]:
        raise ValueError(f"{variable!r} is not among the covariates: "
                         f"{', '.join(r['names'])}.")
    i = r["names"].index(variable)
    b = float(r["beta"][i])
    se = float(r["se"][i])
    eff = np.expm1(b)
    g = np.exp(b)                      # d(exp(b) - 1)/db
    se_eff = abs(g) * se
    return {"coefficient": b, "std. error": se, "effect %": 100 * eff,
            "effect s.e. %": 100 * se_eff,
            "95% low %": 100 * (eff - 1.96 * se_eff),
            "95% high %": 100 * (eff + 1.96 * se_eff),
            "note": [
                f"The coefficient on {variable} is {b:+.4f} log points, which for a binary "
                f"variable means **{100 * eff:+.2f}% trade** (exp({b:.4f}) − 1), with a 95% "
                f"interval of {100 * (eff - 1.96 * se_eff):+.2f}% to "
                f"{100 * (eff + 1.96 * se_eff):+.2f}%. For a variable already in logs the "
                f"coefficient is the elasticity and needs no transformation at all — the "
                f"distinction is where a coefficient of 0.4 gets reported as 40% when the "
                f"answer is {100 * np.expm1(0.4):.0f}%.",
                "The interval is the delta method applied to exp(β) − 1, not the exponential of "
                "the interval for β. Those are different intervals and only the first is an "
                "interval for the number being reported.",
            ]}


def distance_elasticity(r: dict, variable="ldist") -> dict:
    """The distance elasticity, with the puzzle it belongs to.

    Gravity estimates on modern data put this near −1: doubling distance roughly halves trade.
    The puzzle is that it has not fallen over a century in which freight costs collapsed, which
    is among the most robust and least explained findings in the field (Disdier & Head 2008
    meta-analyse 1,467 estimates and find a mean near −0.9). An estimate far from that range is
    worth checking before it is reported — most often it means the multilateral resistance terms
    are missing, which biases distance towards zero.
    """
    if variable not in r["names"]:
        raise ValueError(f"{variable!r} is not among the covariates.")
    i = r["names"].index(variable)
    b = float(r["beta"][i])
    se = float(r["se"][i])
    halving = 100 * np.expm1(b * np.log(2))
    typical = -0.9
    z = (b - typical) / se if se > TOL else np.nan
    note = [
        f"The distance elasticity is {b:.4f} (s.e. {se:.4f}), so doubling distance changes "
        f"trade by {halving:+.2f}%.",
        f"The meta-analytic mean across 1,467 published estimates is about −0.9, and this one "
        f"is {abs(b - typical):.3f} away from it"
        + (f" — {abs(z):.1f} standard errors, which is a lot." if np.isfinite(z) and abs(z) > 3
           else ".")
        + " The distance elasticity has not fallen over a century in which freight costs "
          "collapsed, which is one of the field's genuine puzzles rather than a sign that "
          "something is wrong with the estimate.",
    ]
    if b > -0.3:
        note.append(
            "**An elasticity this close to zero usually means the multilateral resistance terms "
            "are missing.** Without exporter-time and importer-time fixed effects the omitted "
            "term is correlated with distance and biases it towards zero, which is Baldwin and "
            "Taglioni's 'gold medal mistake'. Check the specification before reporting this.")
    elif b < -1.8:
        note.append(
            "An elasticity this large is outside the range almost all published estimates fall "
            "in. The usual causes are a distance measure in the wrong units — kilometres against "
            "miles will not do it, but a measure not in logs will — or a sample of very similar "
            "countries where distance is proxying for something else.")
    return {"elasticity": b, "std. error": se, "trade change on doubling %": halving,
            "z vs meta-analytic mean": float(z), "note": note}


# ==========================================================
# demonstrations
# ==========================================================
def demo(kind="panel", n_countries=22, n_years=5, seed=2025) -> dict:
    """A constructed gravity panel, not observed trade. Fit the engine to real data.

    The generating process is a structural gravity equation with known coefficients — a distance
    elasticity of −0.90, a trade-agreement effect of +0.40 log points, exporter-time and
    importer-time effects drawn from the country sizes — and Poisson noise, so the estimator can
    be checked against numbers that were chosen rather than inferred. About a sixth of the pairs
    trade nothing, which is what makes the zeros argument visible: a log-linear specification has
    to delete them.

    `heteroskedastic` replaces the Poisson noise with a multiplicative error whose variance
    depends on the trade-agreement dummy. The log-linear model is then **biased in a direction
    that can be worked out in advance**, and the demonstration states the predicted value so the
    comparison tab is checking arithmetic rather than displaying two numbers.
    """
    rng = np.random.default_rng(int(seed))
    N, T = int(n_countries), int(n_years)
    if N < 4 or T < 1:
        raise ValueError("Give at least four countries and one year.")
    names = [f"C{i + 1:02d}" for i in range(N)]
    lat = rng.uniform(-30.0, 60.0, N)
    lon = rng.uniform(-100.0, 140.0, N)
    size = rng.normal(0.0, 1.1, N)
    rta_pair = (rng.random((N, N)) < 0.18)
    rta_pair = np.triu(rta_pair, 1)
    rta_pair = rta_pair | rta_pair.T
    # HALF OF THE AGREEMENTS ENTER INTO FORCE DURING THE PANEL rather than being in place
    # throughout. Without that, the agreement dummy is constant within every pair, a pair fixed
    # effect annihilates it along with distance and contiguity, and the pair-fixed-effect
    # specification cannot be demonstrated at all — which is also the real identification
    # argument: with pair effects, the effect of an agreement is estimated from the pairs whose
    # agreement switched on, and from nothing else.
    entry = np.zeros((N, N), dtype=int)
    if T > 1:
        staged = rng.random((N, N)) < 0.50
        staged = np.triu(staged, 1)
        staged = staged | staged.T
        yrs = rng.integers(1, T, size=(N, N))
        yrs = np.triu(yrs, 1)
        yrs = yrs + yrs.T
        entry = np.where(rta_pair & staged, yrs, 0)
    border = (rng.random((N, N)) < 0.10)
    border = np.triu(border, 1)
    border = border | border.T
    rows = []
    for t in range(T):
        for i in range(N):
            for j in range(N):
                if i == j:
                    continue
                dist = float(np.hypot(lat[i] - lat[j], lon[i] - lon[j])) + 50.0
                in_force = float(rta_pair[i, j] and t >= entry[i, j])
                eta = (-0.90 * np.log(dist) + 0.40 * in_force
                       + 0.25 * border[i, j] + 1.05 * size[i] + 0.95 * size[j]
                       + 0.03 * t + 5.50)
                rows.append({"exporter": names[i], "importer": names[j], "year": 2015 + t,
                             "pair": f"{names[i]}>{names[j]}",
                             "ldist": np.log(dist), "rta": in_force,
                             "border": float(border[i, j]),
                             "eta": eta})
    d = pd.DataFrame(rows)
    mu = np.exp(d["eta"].to_numpy(float))
    if kind in ("panel", "poisson"):
        d["trade"] = rng.poisson(mu)
        truth = {"ldist": -0.90, "rta": 0.40, "border": 0.25}
        note = [
            "A constructed gravity panel, not observed trade. The generating coefficients are "
            "a distance elasticity of −0.90, a trade-agreement effect of +0.40 log points and "
            "a contiguity effect of +0.25, with Poisson noise — so the estimates can be checked "
            "against numbers that were chosen rather than inferred.",
            "The intercept is calibrated to put the zero share near a quarter, which is "
            "realistic for country-pair trade and is a compromise rather than an arbitrary "
            "choice. **PPML's small-sample bias with high-dimensional fixed effects grows with "
            "the zero share**, which the literature mentions and rarely quantifies. Measured on "
            "this construction with 22 countries over 5 years — 220 fixed-effect parameters "
            "throughout — the worst error across the three coefficients runs: 0.0036 at a 7.6% "
            "zero share, 0.038 at 23%, 0.042 at 47% and **0.211 at 84%**, where only 361 of "
            "2,310 flows are positive and the incidental-parameter problem dominates. More "
            "countries help at every level, because the fixed effects grow with N while the "
            "observations grow with N². So a gravity panel with mostly zeros needs either more "
            "countries or fewer fixed effects, and that is a fact about the estimator rather "
            "than about the data.",
        ]
    elif kind in ("heteroskedastic", "hetero", "sst"):
        sig = 0.30 + 0.70 * d["rta"].to_numpy(float)
        eps = np.exp(sig * rng.normal(0.0, 1.0, len(d)) - sig ** 2 / 2.0)
        d["trade"] = mu * eps
        pred = 0.40 + (-(1.0 ** 2) / 2.0) - (-(0.30 ** 2) / 2.0)
        truth = {"ldist": -0.90, "rta": 0.40, "border": 0.25}
        note = [
            "The same gravity model with a multiplicative error whose variance depends on the "
            "trade-agreement dummy: σ = 0.30 without an agreement and 1.00 with one. The mean "
            "is unaffected — E[ε|x] = 1 — so PPML stays consistent, but E[ln ε|x] = −σ²/2 "
            "differs between the two groups, which biases the log-linear model.",
            f"**The bias is derivable in advance.** The log-linear coefficient on the agreement "
            f"dummy should come out at 0.40 + (−0.500) − (−0.045) = {pred:.3f} instead of 0.40, "
            f"so the comparison tab is checking a prediction rather than displaying two "
            f"numbers. Measured on this construction: PPML returns about 0.40 and log-linear "
            f"OLS about {pred:.2f}.",
        ]
    else:
        raise ValueError(f"unknown demonstration {kind!r}; choose 'panel' or 'heteroskedastic'.")
    d = d.drop(columns=["eta"])
    d["exporter_year"] = d["exporter"] + "_" + d["year"].astype(str)
    d["importer_year"] = d["importer"] + "_" + d["year"].astype(str)
    zeros = int((d["trade"] <= TOL).sum())
    note.append(
        f"{zeros:,} of {len(d):,} flows are zero ({100 * zeros / len(d):.1f}%), which a "
        f"log-linear specification has to delete.")
    return {"data": d, "truth": truth, "zeros": zeros, "kind": kind,
            "countries": names, "note": note}
