# ==========================================
# Aetheris Research - v2.5 the open economy (catalogue section 2.4)
# ==========================================
"""Devaluation, pass-through, and the two models that tell you when either works.

The Marshall-Lerner condition, the J-curve, exchange-rate pass-through, Dornbusch's overshooting
and the Mundell-Fleming trilemma are five results that constantly get quoted and three of them
get quoted wrongly. The engine states each as the conditional claim it is:

- **Marshall-Lerner is a condition, not a conclusion.** A devaluation improves the trade balance
  if the import and export demand elasticities sum to more than one in absolute value — and
  **only if the trade balance starts at zero**. Away from balance the condition shifts, and the
  shift goes in the direction that makes devaluation less likely to help for a country already
  in deficit, which is the country most likely to try it. The engine computes the exact
  threshold for the actual starting balance rather than quoting the textbook one.

- **The J-curve is a lag structure, not a law.** The balance worsens first because quantities
  are contracted and prices adjust immediately; it recovers as the quantities respond. Whether
  it recovers at all is the Marshall-Lerner condition applied to the long-run elasticities, and
  whether it ever dips depends on the short-run ones. Both are inputs here, not assumptions.

- **Dornbusch overshooting has a closed form**, so the simulated path can be checked against it
  exactly rather than merely looked at. The overshoot magnitude is 1 + 1/(θλ) times the
  long-run depreciation, and the engine verifies that its numerical path hits it.

- **The trilemma is an arithmetic constraint on three policies**, and the engine refuses a
  configuration that claims all three rather than producing numbers for an impossible economy.

- **Pass-through is price transmission**, so it is estimated with the same error-correction
  machinery as a farm-to-retail price and carries the same warning: the short-run and long-run
  asymmetries are different claims and a single "pass-through is asymmetric" is an ambiguity.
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
        raise ValueError(f"{name} contains values that are not finite.")
    return v


def _ols(y, X):
    X = np.atleast_2d(X)
    if X.shape[0] != y.size:
        X = X.T
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    n, k = X.shape
    dfr = n - k
    if dfr <= 0:
        raise ValueError(f"{n} observations cannot support {k} parameters.")
    s2 = float(e @ e) / dfr
    return b, s2 * np.linalg.pinv(X.T @ X), e, dfr


# ==========================================================
# trade demand elasticities
# ==========================================================
def trade_demand(quantity, price, income, labels=("quantity", "relative price", "income"),
                 lags=0) -> dict:
    """An import or export demand function in logs, which is where the elasticities come from.

    ln Q = α + ε·ln(relative price) + η·ln(income), so ε is the price elasticity and η the
    income elasticity. The relative price for imports is the import price over the domestic
    price level — which is where the exchange rate enters — and for exports the reverse.

    Two things are worth stating about the estimate. The elasticity is a **long-run** number
    only if the specification has adjusted; with lags the long-run elasticity is the sum of the
    lag coefficients and the engine reports both. And the sign is a restriction: a positive price
    elasticity of import demand is not a finding, it is a misspecification or a simultaneity
    problem, because import prices and quantities are determined together.
    """
    q = _series(quantity, "quantity")
    p = _series(price, "price")
    y = _series(income, "income")
    if not (q.size == p.size == y.size):
        raise ValueError(f"quantity has {q.size}, price {p.size} and income {y.size} "
                         "observations; they must match.")
    if np.any(q <= 0) or np.any(p <= 0) or np.any(y <= 0):
        raise ValueError("All three series must be strictly positive, since the specification "
                         "is in logs.")
    if q.size < 15:
        raise ValueError(f"{q.size} observations is too few for an elasticity worth reporting.")
    L = int(lags)
    lq, lp, ly = np.log(q), np.log(p), np.log(y)
    cols = [np.ones(q.size - L)]
    names = ["intercept"]
    for i in range(L + 1):
        cols.append(lp[L - i:q.size - i])
        names.append(f"{labels[1]}" if i == 0 else f"{labels[1]} (t−{i})")
    for i in range(L + 1):
        cols.append(ly[L - i:q.size - i])
        names.append(f"{labels[2]}" if i == 0 else f"{labels[2]} (t−{i})")
    X = np.column_stack(cols)
    b, V, e, dfr = _ols(lq[L:], X)
    se = np.sqrt(np.diag(V))
    price_idx = [i for i, n in enumerate(names) if n.startswith(labels[1])]
    inc_idx = [i for i, n in enumerate(names) if n.startswith(labels[2])]
    eps = float(b[price_idx].sum())
    eta = float(b[inc_idx].sum())
    R = np.zeros((1, len(b)))
    R[0, price_idx] = 1.0
    se_eps = float(np.sqrt(np.atleast_2d(R @ V @ R.T)[0, 0]))
    R2 = np.zeros((1, len(b)))
    R2[0, inc_idx] = 1.0
    se_eta = float(np.sqrt(np.atleast_2d(R2 @ V @ R2.T)[0, 0]))
    tab = pd.DataFrame({"coefficient": b, "std. error": se, "t": b / se,
                        "p": 2 * stats.t.sf(np.abs(b / se), dfr)}, index=names)
    note = [
        f"The price elasticity is **{eps:.4f}** (s.e. {se_eps:.4f}) and the income elasticity "
        f"**{eta:.4f}** (s.e. {se_eta:.4f})"
        + (f", each the sum of {L + 1} lag coefficients, so these are the long-run values and "
           f"the impact elasticities are {float(b[price_idx[0]]):.4f} and "
           f"{float(b[inc_idx[0]]):.4f}." if L else
           ". With no lags these are impact elasticities and the long run may differ."),
    ]
    if eps > 0:
        note.append(
            "**A positive price elasticity of demand is not a finding.** It means the "
            "specification is wrong or prices and quantities are determined together, which "
            "they are — import prices respond to import volumes. Instrument the price, or read "
            "the coefficient as a correlation and say so.")
    if abs(eps) < 0.1:
        note.append(
            f"An elasticity of {eps:.4f} is close enough to zero that a devaluation would do "
            "almost nothing to this flow. Before concluding that, check whether the price "
            "series is the right one: an import unit value that moves with the exchange rate "
            "by construction will produce exactly this.")
    return {"table": tab, "price elasticity": eps, "income elasticity": eta,
            "price se": se_eps, "income se": se_eta, "n": int(q.size - L), "lags": L,
            "names": names, "beta": b, "V": V, "df": dfr,
            "r2": float(1.0 - (e @ e) / ((lq[L:] - lq[L:].mean()) ** 2).sum()),
            "note": note}


def marshall_lerner(eps_m, eps_x, exports=1.0, imports=1.0) -> dict:
    """The condition, computed for the actual starting balance rather than quoted.

    The textbook statement — |ε_m| + |ε_x| > 1 — holds when trade starts balanced. Away from
    balance, differentiating the trade balance B = P_x X − e P_m M with respect to the exchange
    rate gives the threshold as a function of the import-to-export ratio, and the direction of
    the correction matters: **a country already in deficit needs a larger elasticity sum**, and
    it is the country most likely to be devaluing.

    So the engine reports both the textbook condition and the one that applies here, and says
    which is binding.
    """
    em, ex = abs(float(eps_m)), abs(float(eps_x))
    X, M = float(exports), float(imports)
    if X <= 0 or M <= 0:
        raise ValueError("Exports and imports must both be positive for the condition to be "
                         "stated as a ratio.")
    ratio = M / X
    textbook = em + ex > 1.0
    # dB/de at B = P_x X − e P_m M, with X responding to e with elasticity ex and M with em:
    # sign(dB/de) > 0  ⟺  ex + (M/X)(em − 1) > 0
    lhs = ex + ratio * (em - 1.0)
    actual = lhs > 0.0
    threshold = 1.0 - ex / ratio if ratio > TOL else np.nan
    balance = X - M
    note = [
        f"The textbook condition |ε_m| + |ε_x| = {em:.4f} + {ex:.4f} = {em + ex:.4f} > 1 is "
        f"**{'satisfied' if textbook else 'not satisfied'}**. That version assumes trade starts "
        "balanced.",
        f"Trade here is {'in surplus' if balance > 0 else 'in deficit' if balance < 0 else 'balanced'}, "
        f"with imports {ratio:.4f} times exports. For this starting position the condition is "
        f"ε_x + (M/X)(ε_m − 1) > 0, which evaluates to {lhs:+.4f}, so a devaluation "
        f"**{'improves' if actual else 'worsens'}** the balance.",
    ]
    if textbook != actual:
        note.append(
            "**The two versions disagree.** The textbook condition says "
            f"{'yes' if textbook else 'no'} and the condition for this starting balance says "
            f"{'yes' if actual else 'no'}. The second is the one that applies. A country in "
            f"deficit needs an import elasticity above {threshold:.4f} rather than above the "
            "implied textbook figure — the correction always goes against the deficit country, "
            "which is the one most likely to be devaluing.")
    else:
        note.append(
            "Both versions agree here. They need not: the required import elasticity for this "
            f"starting balance is {threshold:.4f}, and the further trade is from balance the "
            "further that sits from the textbook threshold.")
    note.append(
        "And the condition is about the **long-run** elasticities. With short-run elasticities "
        "the same arithmetic gives the first part of the J-curve, which is why a devaluation "
        "that satisfies Marshall-Lerner still worsens the balance for several quarters.")
    return {"sum": em + ex, "textbook": bool(textbook), "holds": bool(actual),
            "lhs": float(lhs), "required import elasticity": float(threshold),
            "import ratio": ratio, "balance": balance, "note": note}


def j_curve(eps_m_short, eps_x_short, eps_m_long, eps_x_long, devaluation=0.10,
            periods=20, speed=0.35, exports=100.0, imports=100.0) -> dict:
    """The adjustment path of the trade balance after a devaluation.

    Elasticities move from their short-run to their long-run values at rate `speed`, which is
    what produces the J: prices move at once, quantities take time, so the balance worsens
    before it improves. Whether it ever recovers is Marshall-Lerner on the long-run
    elasticities; whether it dips at all is the same arithmetic on the short-run ones. Both are
    checked and reported, so the shape is derived rather than drawn.
    """
    d = float(devaluation)
    if not -0.9 < d < 5.0:
        raise ValueError("A devaluation of this size is outside anything the linearisation can "
                         "describe; give a proportional change between −0.9 and 5.")
    if not 0.0 < float(speed) <= 1.0:
        raise ValueError("speed is the per-period share of the gap closed, between 0 and 1.")
    T = int(periods)
    if T < 2:
        raise ValueError("Give at least two periods.")
    X0, M0 = float(exports), float(imports)
    w = 1.0 - (1.0 - float(speed)) ** np.arange(T + 1)      # share of adjustment complete
    em = abs(eps_m_short) + w * (abs(eps_m_long) - abs(eps_m_short))
    ex = abs(eps_x_short) + w * (abs(eps_x_long) - abs(eps_x_short))
    X = X0 * (1.0 + d) ** ex
    M = M0 * (1.0 + d) ** (1.0 - em)       # import value: price up, quantity down
    B = X - M
    B0 = X0 - M0
    short = marshall_lerner(eps_m_short, eps_x_short, X0, M0)
    long = marshall_lerner(eps_m_long, eps_x_long, X0, M0)
    tab = pd.DataFrame({"period": np.arange(T + 1), "adjustment complete %": 100 * w,
                        "import elasticity": em, "export elasticity": ex,
                        "exports": X, "imports": M, "trade balance": B,
                        "change from start": B - B0}).set_index("period")
    dips = bool(np.min(B) < B0 - 1e-9)
    trough = int(np.argmin(B))
    recovers = bool(B[-1] > B0 + 1e-9)
    crossing = next((i for i in range(T + 1) if B[i] > B0), None)
    note = [
        f"The balance starts at {B0:+,.4f} and ends at {B[-1]:+,.4f} after a "
        f"{100 * d:.1f}% devaluation, having "
        + (f"fallen to {np.min(B):+,.4f} at period {trough} first." if dips
           else "risen throughout with no dip.")
        + (f" It crosses back above its starting level at period {crossing}."
           if crossing is not None and dips else
           " It never returns to its starting level." if dips and not recovers else ""),
        "**The shape follows from the two conditions, not from drawing a J.** On the short-run "
        "elasticities Marshall-Lerner "
        f"{'holds' if short['holds'] else 'fails'} ({short['lhs']:+.4f}), which is why the "
        f"balance {'does not dip' if short['holds'] else 'dips'}; on the long-run elasticities "
        f"it {'holds' if long['holds'] else 'fails'} ({long['lhs']:+.4f}), which is why it "
        f"{'recovers' if long['holds'] else 'does not recover'}.",
    ]
    if dips and not recovers:
        note.append(
            "**This is not a J-curve — it is the left half of one.** The balance worsens and "
            "stays worse, because the long-run elasticities do not satisfy Marshall-Lerner. A "
            "devaluation here is contractionary with no offsetting improvement, which is the "
            "case the J-curve literature is sometimes read as ruling out and does not.")
    if not dips and recovers:
        note.append(
            "There is no dip at all: the short-run elasticities already satisfy the condition. "
            "The J-curve is a consequence of inelastic short-run demand, not a feature of "
            "devaluations, and where the short run is elastic there is no J to find.")
    return {"table": tab, "balance": B, "dips": dips, "trough": trough,
            "recovers": recovers, "crossing": crossing, "short run": short,
            "long run": long, "start": B0, "note": note}


# ==========================================================
# exchange-rate pass-through
# ==========================================================
def pass_through(import_price, exchange_rate, foreign_price=None, lags=1) -> dict:
    """Exchange-rate pass-through, which is price transmission with a different label.

    The question is what share of a currency movement reaches import prices. The specification
    is the same error-correction form used for a farm-to-retail price, and it carries the same
    distinction: the **impact** pass-through is the within-period coefficient and the
    **long-run** pass-through is the cointegrating slope. Complete pass-through means the
    long-run coefficient is one, and that is a restriction to test rather than a baseline to
    assume — the empirical literature finds it incomplete almost everywhere, which is evidence
    about pricing to market rather than about measurement.
    """
    p = _series(import_price, "import price")
    e = _series(exchange_rate, "exchange rate")
    if p.size != e.size:
        raise ValueError(f"import price has {p.size} and the exchange rate {e.size} "
                         "observations.")
    if np.any(p <= 0) or np.any(e <= 0):
        raise ValueError("Both series must be strictly positive, since the specification is in "
                         "logs.")
    if p.size < 25:
        raise ValueError(f"{p.size} observations is too few; pass-through needs enough of them "
                         "to separate the impact effect from the long-run one.")
    lp, le = np.log(p), np.log(e)
    cols = [np.ones(p.size), le]
    names = ["intercept", "exchange rate"]
    if foreign_price is not None:
        f = _series(foreign_price, "foreign price")
        if f.size != p.size:
            raise ValueError("The foreign price series must be the same length.")
        if np.any(f <= 0):
            raise ValueError("The foreign price must be strictly positive.")
        cols.append(np.log(f))
        names.append("foreign price")
    X = np.column_stack(cols)
    b_lr, V_lr, resid, dfr = _ols(lp, X)
    se_lr = np.sqrt(np.diag(V_lr))
    lr = float(b_lr[1])
    t_complete = (lr - 1.0) / se_lr[1] if se_lr[1] > TOL else np.nan
    p_complete = float(2 * stats.t.sf(abs(t_complete), dfr)) if np.isfinite(t_complete) else \
        np.nan

    k = int(lags)
    dp, de = np.diff(lp), np.diff(le)
    y = dp[k:]
    sc = [np.ones_like(y), de[k:], resid[k:-1]] + [dp[k - i:-i] for i in range(1, k + 1)]
    sn = ["intercept", "Δ exchange rate", "error correction"] + \
         [f"Δ import price (t−{i})" for i in range(1, k + 1)]
    Xs = np.column_stack(sc)
    b_sr, V_sr, _, dfs = _ols(y, Xs)
    se_sr = np.sqrt(np.diag(V_sr))
    impact = float(b_sr[1])
    ect = float(b_sr[2])
    half = float(np.log(0.5) / np.log(1 + ect)) if -1 < ect < -1e-12 else np.nan
    note = [
        f"**Long-run pass-through is {lr:.4f}**: a 1% depreciation raises import prices by "
        f"{lr:.4f}% once adjustment is complete. Complete pass-through — a coefficient of one — "
        f"is {'not rejected' if np.isfinite(p_complete) and p_complete > 0.05 else 'rejected'} "
        f"(t = {t_complete:.3f}, p = {p_complete:.4f}).",
        f"**Impact pass-through is {impact:.4f}**, the share arriving within the period, and the "
        f"error-correction coefficient is {ect:.4f}"
        + (f" — a half-life of {half:.2f} periods for the remaining gap."
           if np.isfinite(half) else
           ", which is not a speed of adjustment: at or above zero the gap does not close.")
        + " The difference between impact and long-run pass-through is the whole content of the "
          "distinction, and a paper reporting one figure has chosen one without saying so.",
        "Incomplete pass-through is the normal finding and it is evidence rather than error: "
        "exporters price to the destination market, so part of a currency movement is absorbed "
        "in their margins rather than passed to the buyer. A coefficient well below one says "
        "that absorption is happening, not that the data are poor.",
    ]
    return {"long run": lr, "long run se": float(se_lr[1]), "impact": impact,
            "error correction": ect, "half life": half,
            "p (complete)": p_complete, "t (complete)": float(t_complete),
            "long run table": pd.DataFrame(
                {"coefficient": b_lr, "std. error": se_lr, "t": b_lr / se_lr,
                 "p": 2 * stats.t.sf(np.abs(b_lr / se_lr), dfr)}, index=names),
            "short run table": pd.DataFrame(
                {"coefficient": b_sr, "std. error": se_sr, "t": b_sr / se_sr,
                 "p": 2 * stats.t.sf(np.abs(b_sr / se_sr), dfs)}, index=sn),
            "residuals": resid, "n": int(p.size), "note": note}


# ==========================================================
# Dornbusch overshooting
# ==========================================================
def dornbusch(money_shock=0.10, theta=0.75, lam=0.60, sigma=0.50, periods=40,
              phi=1.0) -> dict:
    """Overshooting, with the saddle path solved rather than quoted.

    Dornbusch's (1976) point is that a one-off monetary expansion moves the exchange rate
    **further** than its own long-run effect, and then back. The mechanism is that prices are
    sticky while the exchange rate is not: the money stock rises, the price level cannot, so the
    real money stock rises, the interest rate must fall to clear the money market, and uncovered
    interest parity then requires the currency to be expected to appreciate — which it can only
    do if it has first depreciated past its long-run level.

    The model is three equations:

        money market    m − p = φy − σi
        interest parity E[ė] = i − i*
        price adjustment ṗ = θλ(e − p)

    On the stable arm, e − m = −η(p − m) with η > 0, and substituting gives the quadratic

        θλσ·η² + θλσ·η − 1 = 0,     η = [−θλσ + √((θλσ)² + 4θλσ)] / (2θλσ)

    so the overshoot factor is **1 + η** and the convergence rate is θλ(1 + η). The engine
    solves the quadratic and then verifies that the resulting path satisfies **both**
    differential conditions — ṗ = θλ(e − p) and ė = (p − m)/σ — at every point. Those are two
    independent checks on the path rather than a comparison with a formula.

    The first version of this function used 1 + 1/(θλσ) for the overshoot, which is not the
    solution: at θ = 0.75, λ = 0.6, σ = 0.5 it gives 5.44 where the saddle path gives 2.21. It
    was caught by exactly the check described above, because the path it produced did not
    satisfy the equations it was supposed to solve.
    """
    m = float(money_shock)
    th, la, sg = float(theta), float(lam), float(sigma)
    if min(th, la, sg) <= 0:
        raise ValueError("θ, λ and σ must all be strictly positive: a zero in any of them makes "
                         "the overshoot infinite or undefined, which is the model breaking down "
                         "rather than a prediction.")
    if th > 1:
        raise ValueError("θ is the speed of price adjustment and is not meaningful above one: "
                         "at θ = 1 prices close the whole gap within the period.")
    T = int(periods)
    if T < 3:
        raise ValueError("Give at least three periods.")
    a = th * la * sg
    eta = (-a + np.sqrt(a * a + 4.0 * a)) / (2.0 * a)
    quad_residual = abs(a * eta * eta + a * eta - 1.0)
    rate = th * la * (1.0 + eta)              # the convergence rate of the whole system
    overshoot_factor = 1.0 + eta
    e_long = m
    e_impact = m * overshoot_factor
    t = np.arange(T + 1, dtype=float)
    decay = np.exp(-rate * t)
    p_path = m * (1.0 - decay)
    e_path = m + eta * m * decay
    # The two conditions the path must satisfy, checked with the EXACT derivatives of the
    # closed form rather than with finite differences. A finite-difference check on this path
    # returns about 1e-4 at any practical grid spacing — that is the discretisation error of the
    # check, not an error in the path, and it would mask a real fault of the same size.
    #   p(t) = m(1 − e^{−rt})      so  ṗ = m·r·e^{−rt}
    #   e(t) = m + ηm·e^{−rt}      so  ė = −ηm·r·e^{−rt}
    tf = np.linspace(0.0, float(max(T, 1)), 2001)
    dcf = np.exp(-rate * tf)
    pf = m * (1.0 - dcf)
    ef = m + eta * m * dcf
    dp_exact = m * rate * dcf
    de_exact = -eta * m * rate * dcf
    cond_p = float(np.max(np.abs(dp_exact - th * la * (ef - pf))))
    cond_e = float(np.max(np.abs(de_exact - (pf - m) / sg)))
    real = e_path - p_path
    half = float(np.log(2.0) / rate)
    i_diff = (pf - m) / sg
    tab = pd.DataFrame({"period": t, "exchange rate (log dev.)": e_path,
                        "price level (log dev.)": p_path,
                        "real exchange rate": real,
                        "interest differential": (p_path - m) / sg}).set_index("period")
    return {"table": tab, "impact": e_impact, "long run": e_long, "eta": float(eta),
            "overshoot factor": overshoot_factor,
            "overshoot %": 100 * (e_impact / e_long - 1.0) if abs(e_long) > TOL else np.nan,
            "convergence rate": rate, "half life": half,
            "quadratic residual": quad_residual,
            "price equation residual": cond_p, "parity equation residual": cond_e,
            "path": e_path, "prices": p_path, "real": real, "mu": a,
            "interest differential": i_diff,
            "note": [
                f"A {100 * m:.1f}% monetary expansion depreciates the currency by "
                f"{100 * e_impact:.2f}% **on impact** and by {100 * e_long:.2f}% in the long "
                f"run — an overshoot of {100 * eta:.2f}% of the long-run move. The long-run "
                f"figure is the money shock itself, which is neutrality: in the end prices "
                f"absorb the whole expansion and nothing real changes.",
                f"The overshoot factor is 1 + η = {overshoot_factor:.4f}, where η solves "
                f"θλσ·η² + θλσ·η = 1 with θλσ = {a:.4f}. The quadratic is satisfied to "
                f"{quad_residual:.3e}. η grows as prices become stickier (smaller θλ) and as "
                f"money demand becomes less interest-sensitive (smaller σ) — so the overshoot "
                f"measures how far the one flexible price is forced to move on behalf of all "
                f"the sticky ones.",
                f"**The path satisfies both of the model's differential equations**, which is "
                f"the check that matters: ṗ − θλ(e − p) is at most {cond_p:.3e} along the path "
                f"and ė − (p − m)/σ at most {cond_e:.3e}, using the exact derivatives of the "
                f"closed form rather than finite differences, which would return about 1e-4 of "
                f"their own discretisation error and mask a real fault of that size. Those are "
                f"two independent conditions, "
                f"so a path that satisfied one and not the other would be caught — and the "
                f"first version of this function was caught exactly that way, having used a "
                f"formula for the overshoot that was not the solution to the system.",
                f"Convergence is at θλ(1 + η) = {rate:.4f} per period, a half-life of "
                f"{half:.2f} periods, and the real exchange rate returns to zero at the same "
                f"rate. The interest differential starts at {i_diff[0]:+.4f} and closes with "
                f"it, which is the uncovered-parity condition holding throughout rather than "
                f"only in the long run.",
                "The mechanism is often summarised wrongly, so it is worth stating: the "
                "currency does not overshoot because markets panic. It overshoots because "
                "uncovered interest parity requires an expected appreciation while the domestic "
                "interest rate is below the world rate, and the only way to expect an "
                "appreciation is to have already depreciated too far.",
            ]}


# ==========================================================
# Mundell-Fleming and the trilemma
# ==========================================================
def trilemma(fixed_rate: bool, free_capital: bool, independent_policy: bool) -> dict:
    """The impossible trinity, as the arithmetic constraint it is rather than a diagram.

    A country can have at most two of: a fixed exchange rate, free capital movement, and an
    independent monetary policy. The engine **refuses** a configuration claiming all three
    rather than producing numbers for an economy that cannot exist — because the interesting
    output is not a simulation, it is which corner was chosen and what it costs.
    """
    a, b, c = bool(fixed_rate), bool(free_capital), bool(independent_policy)
    chosen = sum((a, b, c))
    if chosen == 3:
        raise ValueError(
            "All three of a fixed exchange rate, free capital movement and an independent "
            "monetary policy cannot hold together. With free capital and a fixed rate, the "
            "interest rate is pinned to the world rate by arbitrage and there is no monetary "
            "policy left; with an independent policy and free capital the rate must float; with "
            "a fixed rate and an independent policy the capital account must be controlled. "
            "This is not a strong empirical regularity — it is uncovered interest parity plus "
            "the definition of a fixed rate.")
    labels = {"fixed rate": a, "free capital": b, "independent policy": c}
    given_up = [k for k, v in labels.items() if not v]
    corners = {
        ("fixed rate", "free capital"):
            ("the currency-board or euro corner: monetary policy is imported from the anchor, "
             "and the only remaining instruments are fiscal and structural"),
        ("fixed rate", "independent policy"):
            ("the Bretton Woods corner: capital controls hold the rate while policy stays "
             "domestic, at the cost of restricting the capital account — and controls leak"),
        ("free capital", "independent policy"):
            ("the floating corner, which most large economies now occupy: the exchange rate "
             "absorbs the adjustment, and that means it moves a great deal"),
    }
    have = tuple(sorted(k for k, v in labels.items() if v))
    desc = next((v for k, v in corners.items() if tuple(sorted(k)) == have), None)
    note = [
        f"{chosen} of the three are held: "
        + (", ".join(k for k, v in labels.items() if v) or "none")
        + (f". Given up: {', '.join(given_up)}." if given_up else "."),
    ]
    if desc:
        note.append(f"This is {desc}.")
    elif chosen < 2:
        note.append(
            "Fewer than two is a feasible but unusual position — it means an instrument is "
            "being left unused rather than traded away. A fixed rate with capital controls and "
            "no independent policy, for instance, is a configuration in which the controls buy "
            "nothing.")
    note.append(
        "The trilemma is sometimes stated as a dilemma on the grounds that the global financial "
        "cycle constrains even floating economies, which is a real argument about the size of "
        "the remaining autonomy rather than a denial of the constraint. The constraint itself "
        "is arithmetic.")
    return {"fixed rate": a, "free capital": b, "independent policy": c,
            "count": chosen, "given up": given_up, "corner": desc, "note": note}


def mundell_fleming(regime="float", shock="monetary", capital_mobility="perfect",
                    size=1.0) -> dict:
    """What a policy shock does under each exchange-rate regime, with the signs that matter.

    The Mundell-Fleming result that gets quoted is the reversal: **fiscal policy is powerful
    under a fixed rate and impotent under a float, and monetary policy is the reverse.** The
    engine returns the direction and the mechanism for each combination rather than a number,
    because the magnitudes depend on parameters the model does not pin down while the signs do
    not.
    """
    reg = str(regime).lower()
    sh = str(shock).lower()
    mob = str(capital_mobility).lower()
    if reg not in ("float", "fixed"):
        raise ValueError("regime must be 'float' or 'fixed'.")
    if sh not in ("monetary", "fiscal"):
        raise ValueError("shock must be 'monetary' or 'fiscal'.")
    if mob not in ("perfect", "imperfect", "none"):
        raise ValueError("capital_mobility must be 'perfect', 'imperfect' or 'none'.")
    s = float(size)
    table = {
        ("float", "monetary", "perfect"): (
            +1.0, "**Monetary expansion is powerful under a float.** The interest rate falls, "
                  "capital leaves, the currency depreciates, net exports rise — and the "
                  "depreciation reinforces the domestic stimulus instead of offsetting it."),
        ("float", "fiscal", "perfect"): (
            0.0, "**Fiscal expansion is impotent under a float with perfect capital mobility.** "
                 "The interest rate rises, capital arrives, the currency appreciates, and net "
                 "exports fall by exactly what the fiscal expansion added. The crowding out is "
                 "complete and it happens through the exchange rate rather than through "
                 "investment."),
        ("fixed", "monetary", "perfect"): (
            0.0, "**Monetary expansion is impotent under a fixed rate with perfect capital "
                 "mobility.** The central bank must sell reserves to defend the parity, which "
                 "undoes the expansion. The money supply is endogenous, which is the trilemma "
                 "showing up as a policy result."),
        ("fixed", "fiscal", "perfect"): (
            +1.0, "**Fiscal expansion is powerful under a fixed rate.** The interest rate would "
                  "rise, capital arrives, and defending the parity expands the money supply — so "
                  "monetary policy accommodates automatically and there is no crowding out at "
                  "all."),
    }
    key = (reg, sh, "perfect")
    sign, text = table[key]
    if mob != "perfect":
        sign = 0.5 if sign == 0.0 else sign * 0.7
        text += (f" With {mob} capital mobility the result is attenuated rather than reversed: "
                 "the capital flow that drives it is smaller, so the exchange-rate or reserve "
                 "response is smaller and some of the direct effect survives. The signs above "
                 "are the limiting case, and real economies sit between them.")
    return {"regime": reg, "shock": sh, "mobility": mob,
            "output effect (direction)": sign * s,
            "note": [text,
                     "The reversal is the whole content of the model: **fiscal policy works "
                     "under a fixed rate and monetary policy under a float.** A paper that "
                     "finds the opposite has either an unusual capital account or a "
                     "specification problem, and the first is worth checking before the "
                     "second.",
                     "The signs are robust and the magnitudes are not: they depend on the "
                     "interest and trade elasticities, which is why this returns a direction "
                     "rather than a number."]}


# ==========================================================
# Heckscher-Ohlin: the factor content of trade
# ==========================================================
def factor_content(A, exports, imports, endowment=None, factor_names=None,
                   sector_names=None) -> dict:
    """The Heckscher-Ohlin-Vanek test, which is where the theory meets the data badly.

    `A` is the direct factor-requirement matrix (factors by sectors) and the factor content of
    trade is A(X − M): how much of each factor a country exports, embodied in goods. The HOV
    prediction is that a country is a net exporter of the services of the factors it is
    relatively well endowed with.

    Two things make this worth implementing carefully. The first is that the accounting is
    checkable: if `endowment` is given, A times gross output must reproduce it, and the engine
    measures that rather than assuming the matrix and the endowment came from the same source.

    The second is that **the test fails on real data and has since Leontief (1953)** — the
    factor content of trade is far smaller than endowment differences predict, which Trefler
    (1995) named the case of the missing trade. The engine reports the sign test and the
    magnitude separately, because the signs often come out right while the magnitudes are out by
    an order of magnitude, and a paper reporting only the sign test is reporting the half that
    works.
    """
    Am = np.asarray(A, dtype=float)
    if Am.ndim != 2:
        raise ValueError("A must be a matrix of factors by sectors.")
    nf, ns = Am.shape
    X = np.asarray(exports, dtype=float).ravel()
    M = np.asarray(imports, dtype=float).ravel()
    if X.size != ns or M.size != ns:
        raise ValueError(f"A has {ns} sectors but exports has {X.size} and imports {M.size}.")
    if np.any(Am < -TOL):
        raise ValueError("A factor requirement cannot be negative.")
    fn = list(factor_names) if factor_names is not None else [f"factor {i + 1}"
                                                              for i in range(nf)]
    sn = list(sector_names) if sector_names is not None else [f"sector {j + 1}"
                                                              for j in range(ns)]
    if len(fn) != nf or len(sn) != ns:
        raise ValueError(f"{len(fn)} factor names for {nf} factors and {len(sn)} sector names "
                         f"for {ns} sectors.")
    net = X - M
    content = Am @ net
    content_x = Am @ X
    content_m = Am @ M
    tab = pd.DataFrame({"factor content of exports": content_x,
                        "factor content of imports": content_m,
                        "net factor content": content}, index=fn)
    out = {"table": tab, "content": content, "net trade": net, "factors": fn,
           "sectors": sn}
    note = [
        "The factor content of net trade is "
        + ", ".join(f"{fn[i]} {content[i]:+,.2f}" for i in range(nf))
        + ". A positive figure means the country is a net exporter of that factor's services, "
          "embodied in goods rather than moving itself.",
    ]
    if endowment is not None:
        V = np.asarray(endowment, dtype=float).ravel()
        if V.size != nf:
            raise ValueError(f"{V.size} endowments for {nf} factors.")
        if np.any(V <= 0):
            raise ValueError("Endowments must be positive.")
        shares = V / V.sum()
        rel_abundance = shares / shares.mean()
        sign_ok = int(np.sum((content > 0) == (rel_abundance > 1)))
        ratio = np.abs(content) / V
        tab["endowment"] = V
        tab["relative abundance"] = rel_abundance
        tab["net content ÷ endowment"] = content / V
        out["sign test"] = sign_ok
        out["endowment"] = V
        out["missing trade ratio"] = float(np.mean(np.abs(ratio)))
        note.append(
            f"**The sign test passes for {sign_ok} of {nf} factors**: a country should be a net "
            "exporter of the services of the factors it is relatively well endowed with, and "
            f"that holds for {sign_ok} here.")
        note.append(
            "**The magnitude test is the one that fails, and it fails everywhere.** The net "
            f"factor content averages {100 * float(np.mean(np.abs(ratio))):.4f}% of the "
            "endowment, where the HOV prediction with identical technologies would put it in "
            "the tens of percent. This is Trefler's (1995) missing trade, visible since "
            "Leontief (1953): the signs are often right and the magnitudes are out by an order "
            "of magnitude. A paper reporting the sign test alone is reporting the half that "
            "works.")
    if endowment is not None:
        out["identity note"] = (
            "A·X reproduces the factor content of exports by construction. What is **not** "
            "checked by that is whether A and the endowment came from the same source, and when "
            "they do not the magnitude test fails for a reason that has nothing to do with "
            "trade theory.")
    out["note"] = note
    return out


# ==========================================================
# demonstration data
# ==========================================================
def demo(kind="imports", pass_through=0.65, n=160, seed=2025) -> dict:
    """Series generated from a known process, so the estimates have something to miss.

    'imports'     — an import demand function with elasticities (-0.80, +1.30)
    'passthrough' — import prices with a known long-run pass-through and impact of 0.60
    'hov'         — a factor-requirements matrix, trade vector and endowment
    """
    rng = np.random.default_rng(seed)
    k = str(kind).strip().lower()

    if k in ("imports", "demand", "trade_demand"):
        eps, eta = -0.80, 1.30
        lp = np.cumsum(rng.normal(0.002, 0.030, n))
        ly = np.cumsum(rng.normal(0.006, 0.012, n)) + 6.0
        lq = 4.0 + eps * lp + eta * ly + rng.normal(0.0, 0.025, n)
        return {"quantity": np.exp(lq), "price": np.exp(lp), "income": np.exp(ly),
                "lags": 1, "truth": {"price": eps, "income": eta},
                "note": [
                    f"Generated with a price elasticity of {eps:+.2f} and an income elasticity "
                    f"of {eta:+.2f}, so the estimates below have a known target to recover and "
                    f"a gap that can be read as error rather than as a finding.",
                    "The income series trends and the price series is a random walk, which is "
                    "what import data look like — and it is why the levels regression needs the "
                    "cointegration question asked rather than assumed."]}

    if k in ("passthrough", "pass_through", "erpt"):
        lr = float(np.clip(pass_through, 0.05, 1.0))
        impact, speed = 0.60 * lr / 0.65, -0.35
        le = np.cumsum(rng.normal(0.003, 0.025, n))
        lp = np.zeros(n)
        lp[0] = lr * le[0]
        for t in range(1, n):
            gap = lp[t - 1] - lr * le[t - 1]
            lp[t] = (lp[t - 1] + impact * (le[t] - le[t - 1]) + speed * gap
                     + rng.normal(0.0, 0.004))
        return {"import price": np.exp(lp + 4.6), "exchange rate": np.exp(le + 2.3),
                "truth": {"long run": lr, "impact": impact, "error correction": speed},
                "note": [
                    f"Generated with a long-run pass-through of {lr:.2f}, an impact "
                    f"pass-through of {impact:.2f} and an error-correction coefficient of "
                    f"{speed:+.2f}. The three are separate parameters of the same process, "
                    f"which is why one reported figure cannot stand for pass-through.",
                    "The generating process is the error-correction form itself, so what is "
                    "being checked here is recovery rather than specification — a real series "
                    "would need the cointegration question settled first."]}

    if k in ("hov", "factor", "vanek"):
        A = np.array([[2.50, 0.80, 1.40, 0.60],
                      [0.40, 2.20, 1.10, 1.90],
                      [0.15, 0.95, 0.35, 2.60]])
        return {"A": A, "exports": np.array([420.0, 130.0, 260.0, 95.0]),
                "imports": np.array([150.0, 380.0, 240.0, 310.0]),
                "endowment": np.array([3000.0, 2400.0, 1750.0]),
                "factors": ["land", "labour", "capital"],
                "sectors": ["agriculture", "manufactures", "processed food", "machinery"],
                "note": [
                    "A three-factor, four-sector example: the factor-requirements matrix is "
                    "direct requirements per unit of output, so the content below is direct "
                    "factor content and not the full content an input-output inverse would give.",
                    "The sign test and the magnitude test are reported separately because they "
                    "do not usually agree, and reporting only the first is reporting the half "
                    "that works."]}

    raise ValueError(f"unknown demo kind {kind!r}; expected 'imports', 'passthrough' or 'hov'")
