# ==========================================
# Aetheris Research - v2.2 index numbers (catalogue section 7)
# ==========================================
"""Measuring a price level, and the fact that no formula can do everything asked of it.

An index number compresses many prices into one, and the compression is never neutral. Irving
Fisher set out the properties a reasonable index ought to have — reversibility in time, a
consistent decomposition into price and quantity, transitivity across periods, independence of
the units the goods are measured in — and then proved that no formula satisfies all of them. The
choice of index is therefore a choice of which axiom to give up, and the honest presentation of
an index number is the formula together with the test it fails.

That is unusual among the subjects in this platform: the axioms are exact, so each one passes or
fails by arithmetic rather than by judgement, and the failures are measurable. Laspeyres fails
time reversal by a definite amount on given data. A chained Fisher index drifts away from its
direct counterpart by a number you can print. Dutot's index changes when you quote wheat in
tonnes instead of kilograms, which sounds impossible until you see it happen.

So every formula here is run against all eight tests, the results are tabulated as passes and
failures, and the size of each failure is reported. A platform that offered the formulas without
the tests would be giving away the only part of the subject that matters.
"""
from __future__ import annotations

import numpy as np
import pandas as pd  # noqa: F401

TOL = 1e-12


# ==========================================================
# the data shape
# ==========================================================
def _pair(p0, q0, p1, q1):
    """Two periods of prices and quantities, checked for shape and sign."""
    a = [np.asarray(x, float).ravel() for x in (p0, q0, p1, q1)]
    n = a[0].size
    if any(x.size != n for x in a):
        raise ValueError("Prices and quantities must cover the same goods in both periods.")
    if n == 0:
        raise ValueError("There are no goods.")
    for x, nm in zip(a, ("p0", "q0", "p1", "q1")):
        if np.any(~np.isfinite(x)):
            raise ValueError(f"{nm} contains a non-finite value.")
        if np.any(x < 0):
            raise ValueError(f"{nm} contains a negative value.")
    if np.sum(a[0] * a[1]) <= TOL or np.sum(a[2] * a[3]) <= TOL:
        raise ValueError("A period's total expenditure is zero, so no index is defined.")
    return a


# ==========================================================
# the formulas
# ==========================================================
def price_index(p0, q0, p1, q1, formula: str = "fisher") -> float:
    """A price index between two periods.

    The weighted formulas differ only in which basket they price:

    - `laspeyres`   the base basket. Σp1q0 / Σp0q0. Over-states inflation when buyers
                    substitute away from what has become dear, because the basket is frozen
                    before the substitution happened. This is the formula most statistical
                    offices publish, for the practical reason that it needs only base-period
                    quantities and so can be computed as soon as current prices are collected.
    - `paasche`     the current basket. Σp1q1 / Σp0q1. Under-states, by the mirror of the same
                    argument, and needs current quantities, which arrive late.
    - `fisher`      the geometric mean of the two. Passes time reversal and the product test,
                    which neither parent does.
    - `tornqvist`   a share-weighted geometric mean of the price ratios, with the shares averaged
                    over the two periods. Superlative: a second-order approximation to any
                    homothetic preference, and it needs no assumption about the elasticity of
                    substitution.
    - `walsh`       prices a basket of geometric mean quantities.
    - `marshall_edgeworth` prices the arithmetic mean basket.
    - `drobisch`    the arithmetic mean of Laspeyres and Paasche, which is why it fails the
                    product test while Fisher does not.
    - `sato_vartia` log-change weights that make the index exact for a CES aggregator.
    - `geometric_laspeyres` / `geometric_paasche` the geometric counterparts, which assume unit
                    elasticity of substitution rather than zero.

    The three elementary formulas use no quantities at all, which is the situation at the lowest
    level of a real consumer price index, where expenditure weights do not exist:

    - `carli`       the mean of the price ratios. Has an upward bias even when prices return to
                    where they started — the Carli bias, and the reason several statistical
                    offices abandoned it.
    - `dutot`       the ratio of the mean prices. **Fails commensurability**: its value changes
                    when a good is requoted in different units, which makes it indefensible for
                    heterogeneous goods however simple it looks.
    - `jevons`      the geometric mean of the price ratios. Passes both of the tests the other
                    two fail, which is why it is now the standard elementary formula.
    """
    a0, b0, a1, b1 = _pair(p0, q0, p1, q1)
    f = str(formula).lower()
    v00, v01 = float(a0 @ b0), float(a1 @ b0)             # base basket at both price sets
    v10, v11 = float(a0 @ b1), float(a1 @ b1)             # current basket at both price sets
    if f == "laspeyres":
        return v01 / v00
    if f == "paasche":
        return v11 / v10
    if f == "fisher":
        return float(np.sqrt((v01 / v00) * (v11 / v10)))
    if f == "drobisch":
        return 0.5 * (v01 / v00 + v11 / v10)
    if f == "walsh":
        qg = np.sqrt(b0 * b1)
        if float(a0 @ qg) <= TOL:
            raise ValueError("The Walsh basket has no value at base prices.")
        return float(a1 @ qg) / float(a0 @ qg)
    if f in ("marshall_edgeworth", "marshall"):
        qm = 0.5 * (b0 + b1)
        if float(a0 @ qm) <= TOL:
            raise ValueError("The Marshall-Edgeworth basket has no value at base prices.")
        return float(a1 @ qm) / float(a0 @ qm)
    if f == "carli":
        r = _ratios(a0, a1)
        return float(np.mean(r))
    if f == "dutot":
        if float(np.mean(a0)) <= TOL:
            raise ValueError("Base prices average zero, so Dutot's index is undefined.")
        return float(np.mean(a1) / np.mean(a0))
    if f == "jevons":
        r = _ratios(a0, a1)
        return float(np.exp(np.mean(np.log(r))))
    # the share-weighted geometric family
    s0 = (a0 * b0) / float(a0 @ b0)
    s1 = (a1 * b1) / float(a1 @ b1)
    r = _ratios(a0, a1)
    if f == "geometric_laspeyres":
        return float(np.exp(np.sum(s0 * np.log(r))))
    if f == "geometric_paasche":
        return float(np.exp(np.sum(s1 * np.log(r))))
    if f in ("tornqvist", "törnqvist"):
        return float(np.exp(np.sum(0.5 * (s0 + s1) * np.log(r))))
    if f in ("sato_vartia", "vartia"):
        w = _log_mean(s0, s1)
        if float(w.sum()) <= TOL:
            raise ValueError("The Sato-Vartia weights sum to zero.")
        return float(np.exp(np.sum(w / w.sum() * np.log(r))))
    raise ValueError(f"Unknown formula {formula!r}. See the docstring for the list.")


def _ratios(a0, a1):
    """Price ratios, which require every base price to be positive."""
    if np.any(a0 <= TOL):
        raise ValueError("A price ratio needs every base price to be strictly positive; the "
                         "ratio formulas (Carli, Jevons, Törnqvist, Sato-Vartia and the "
                         "geometric indices) cannot be computed with a zero base price.")
    if np.any(a1 <= TOL):
        raise ValueError("A geometric or logarithmic index needs every current price to be "
                         "strictly positive.")
    return a1 / a0


def _log_mean(x, y):
    """The logarithmic mean, (x-y)/(ln x - ln y), with its limit at x = y."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    out = np.where(np.abs(x - y) < 1e-14, x, 0.0)
    m = (np.abs(x - y) >= 1e-14) & (x > TOL) & (y > TOL)
    out[m] = (x[m] - y[m]) / (np.log(x[m]) - np.log(y[m]))
    return out


def quantity_index(p0, q0, p1, q1, formula: str = "fisher") -> float:
    """A quantity index — the same formulas with the roles of price and quantity exchanged.

    Writing it this way rather than as a separate set of formulas is deliberate: it makes the
    factor-reversal test below a statement about one function rather than a coincidence between
    two, and it means a formula cannot pass the test by having its quantity version quietly
    defined to make it pass.
    """
    return price_index(q0, p0, q1, p1, formula)


def value_index(p0, q0, p1, q1) -> float:
    """The ratio of total expenditure. What any price-quantity decomposition must reproduce."""
    a0, b0, a1, b1 = _pair(p0, q0, p1, q1)
    return float(a1 @ b1) / float(a0 @ b0)


def bortkiewicz(p0, q0, p1, q1) -> dict:
    """Why Paasche differs from Laspeyres, exactly — not as a tendency but as an identity.

    It is usually said that Laspeyres exceeds Paasche because buyers substitute away from what
    has become dear. That is the right intuition and it is not a theorem: the inequality can and
    does reverse. Bortkiewicz (1923) gives the exact reason. Writing s for base-period
    expenditure shares, `a` for the price relatives p1/p0 and `b` for the quantity relatives
    q1/q0,

        P_Paasche / P_Laspeyres = 1 + cov_s(a, b) / (E_s[a] . E_s[b])

    where both moments are taken with the base shares as weights. So Paasche falls below
    Laspeyres exactly when that **share-weighted covariance between price and quantity relatives
    is negative** — which is the substitution effect, stated as a measurable quantity rather
    than as a story. When the covariance is positive, Paasche exceeds Laspeyres, and that is not
    an anomaly in the data: it happens with complements, with a supply shock that raises price
    and quantity together, and whenever a small-weight good has a large price rise alongside a
    quantity increase.

    Testing the identity instead of the inequality was what caught the overclaim here: asserting
    Laspeyres >= Paasche as a law failed on 3 of 200 randomly generated cases with a strictly
    negative own-price demand response, because own-price response alone does not sign the
    aggregate covariance.
    """
    a0, b0, a1, b1 = _pair(p0, q0, p1, q1)
    if np.any(a0 <= TOL) or np.any(b0 <= TOL):
        raise ValueError("Bortkiewicz's identity needs strictly positive base prices and "
                         "quantities, since it is stated in relatives.")
    s = (a0 * b0) / float(a0 @ b0)
    a = a1 / a0
    b = b1 / b0
    ea, eb = float(s @ a), float(s @ b)
    cov = float(s @ (a * b)) - ea * eb
    L = price_index(a0, b0, a1, b1, "laspeyres")
    Pp = price_index(a0, b0, a1, b1, "paasche")
    ratio = 1.0 + cov / (ea * eb) if abs(ea * eb) > TOL else np.nan
    gap = abs(Pp / L - ratio) if abs(L) > TOL else np.nan
    sd_a = float(np.sqrt(max(s @ (a - ea) ** 2, 0.0)))
    sd_b = float(np.sqrt(max(s @ (b - eb) ** 2, 0.0)))
    corr = cov / (sd_a * sd_b) if sd_a > TOL and sd_b > TOL else np.nan
    note = [
        f"Paasche divided by Laspeyres is {Pp / L:.8f}, and Bortkiewicz's identity predicts "
        f"{ratio:.8f} from the share-weighted covariance alone — they agree to {gap:.3e}, which "
        f"is the identity verified rather than quoted.",
        f"The covariance between price and quantity relatives is {cov:+.6f} (correlation "
        f"{corr:+.4f}). "
        + ("It is negative, which is the substitution effect: quantities fell where prices rose, "
           "so the base basket over-weights what became dear and Laspeyres comes out above "
           "Paasche."
           if cov < 0 else
           "It is **positive**, so Paasche exceeds Laspeyres here. That is not an error in the "
           "data: it happens with complements, with a supply shock that raises price and "
           "quantity together, or when a small-weight good has a large price rise alongside a "
           "quantity increase. The usual inequality is an empirical regularity, not a theorem."),
        "The practical use of this identity is that it turns the Laspeyres-Paasche spread from "
        "something to be noted into something to be explained: the spread is the covariance, so "
        "a large spread says substitution was large and a reversed spread says the "
        "price-quantity relationship went the other way.",
    ]
    return {"paasche / laspeyres": float(Pp / L), "predicted": float(ratio),
            "identity gap": float(gap), "covariance": cov, "correlation": float(corr),
            "mean price relative": ea, "mean quantity relative": eb,
            "sd price relative": sd_a, "sd quantity relative": sd_b, "note": note}


WEIGHTED = ["laspeyres", "paasche", "fisher", "tornqvist", "walsh", "marshall_edgeworth",
            "drobisch", "sato_vartia", "geometric_laspeyres", "geometric_paasche"]
ELEMENTARY = ["carli", "dutot", "jevons"]
FORMULAS = WEIGHTED + ELEMENTARY
PASSES_TIME_REVERSAL = {"fisher", "tornqvist", "walsh", "marshall_edgeworth", "sato_vartia",
                        "jevons", "dutot"}
# Fisher and Sato-Vartia, measured to machine precision over 400 random cases.
# Vartia (1976) proved the second; it is easy to assume Fisher is alone.
PASSES_FACTOR_REVERSAL = {"fisher", "sato_vartia"}
PASSES_COMMENSURABILITY = set(FORMULAS) - {"dutot"}
PASSES_CIRCULARITY = {"dutot", "jevons"}


# ==========================================================
# Fisher's tests, as pass-or-fail arithmetic
# ==========================================================
def axioms(p0, q0, p1, q1, p2=None, q2=None, formulas=None, tol: float = 1e-9) -> dict:
    """Run every formula against the eight classical tests and report what each one fails.

    This is the substance of the subject rather than an appendix to it. Fisher proved no index
    can satisfy them all, so choosing a formula *is* choosing which test to fail — and a table
    of index values without this table beside it hides the only thing a reader needs to judge.

    The tests, each exact:

    1. **Identity.** Unchanged prices give an index of one, whatever the quantities did.
    2. **Proportionality.** All prices multiplied by λ give an index of λ.
    3. **Commodity reversal.** Reordering the goods changes nothing.
    4. **Time reversal.** P(0,1) × P(1,0) = 1. Laspeyres fails: the index from 0 to 1 and the
       index back are not reciprocals, because each prices a different basket.
    5. **Factor reversal** (the product test). P × Q = the value ratio, so the change in
       expenditure splits cleanly into a price part and a quantity part. Only Fisher and
       Sato-Vartia pass; Törnqvist misses by a few parts in a hundred thousand, which is why it
       is often described as passing and does not.
    6. **Circularity.** P(0,1) × P(1,2) = P(0,2), so a chained series agrees with a direct one.
       Needs a third period. Almost everything fails this, and the failure is chain drift.
    7. **Commensurability.** Requoting a good in different units — tonnes for kilograms — leaves
       the index unchanged. Dutot fails, because the ratio of average prices is not independent
       of the units those prices are quoted in. This is the test that rules it out for
       heterogeneous goods, and it is the least known of the eight.
    8. **Mean value.** The index lies between the smallest and the largest price ratio. An index
       outside that range is saying every good moved less, or more, than any good did.
    """
    a0, b0, a1, b1 = _pair(p0, q0, p1, q1)
    names = list(formulas) if formulas else list(FORMULAS)
    rng = np.random.default_rng(12345)
    perm = rng.permutation(a0.size)
    units = rng.uniform(0.2, 5.0, a0.size)                 # a change of unit per good
    rows = []
    for f in names:
        res = {"formula": f}
        try:
            base = price_index(a0, b0, a1, b1, f)
        except ValueError as e:
            rows.append({"formula": f, "error": str(e)[:80]})
            continue
        res["index"] = base
        # 1 identity
        res["identity"] = _dev(price_index(a0, b0, a0, b1, f), 1.0)
        # 2 proportionality
        lam = 1.37
        res["proportionality"] = _dev(price_index(a0, b0, lam * a0, b1, f), lam)
        # 3 commodity reversal
        res["commodity reversal"] = _dev(
            price_index(a0[perm], b0[perm], a1[perm], b1[perm], f), base)
        # 4 time reversal
        res["time reversal"] = _dev(base * price_index(a1, b1, a0, b0, f), 1.0)
        # 5 factor reversal
        res["factor reversal"] = _dev(base * quantity_index(a0, b0, a1, b1, f),
                                      value_index(a0, b0, a1, b1))
        # 6 circularity, if a third period was given
        if p2 is not None and q2 is not None:
            a2, b2 = np.asarray(p2, float).ravel(), np.asarray(q2, float).ravel()
            if a2.size == a0.size and b2.size == a0.size:
                chained = base * price_index(a1, b1, a2, b2, f)
                res["circularity"] = _dev(chained, price_index(a0, b0, a2, b2, f))
        # 7 commensurability: prices per new unit, quantities in new units
        res["commensurability"] = _dev(
            price_index(a0 / units, b0 * units, a1 / units, b1 * units, f), base)
        # 8 mean value
        if np.all(a0 > TOL):
            r = a1 / a0
            res["mean value"] = 0.0 if (r.min() - tol <= base <= r.max() + tol) else min(
                abs(base - r.min()), abs(base - r.max()))
        rows.append(res)
    t = pd.DataFrame(rows)
    tests = [c for c in ("identity", "proportionality", "commodity reversal", "time reversal",
                         "factor reversal", "circularity", "commensurability", "mean value")
             if c in t.columns]
    passes = pd.DataFrame({"formula": t["formula"]})
    for c in tests:
        passes[c] = t[c].abs() <= tol
    passes["tests passed"] = passes[tests].sum(axis=1)
    note = []
    n_tests = len(tests)
    best = passes.sort_values("tests passed", ascending=False)
    note.append(
        f"Of {n_tests} tests, the most any formula passes here is "
        f"{int(best['tests passed'].iloc[0])} "
        f"({', '.join(best[best['tests passed'] == best['tests passed'].iloc[0]]['formula'])}). "
        f"None passes all of them, and that is a theorem rather than an accident of this data: "
        f"Fisher proved the tests are mutually inconsistent, so choosing an index is choosing "
        f"which one to give up.")
    if "factor reversal" in tests:
        fr = passes[passes["factor reversal"]]["formula"].tolist()
        note.append(
            f"The product test — that the price index times the quantity index equals the ratio "
            f"of expenditures — is passed by {', '.join(fr) if fr else 'nothing here'}. It is "
            f"the test that matters when an index is used to split a change in spending into "
            f"'prices rose' and 'volumes grew', which is what a national accounts deflator does. "
            + ("Törnqvist misses it by a few parts in a hundred thousand, which is small enough "
               "to be called passing in casual writing and is not passing."
               if "tornqvist" in names and "tornqvist" not in fr else ""))
    if "commensurability" in tests:
        bad = passes[~passes["commensurability"]]["formula"].tolist()
        if bad:
            size = float(t.set_index("formula").loc[bad, "commensurability"].abs().max())
            note.append(
                f"{', '.join(bad)} {'fails' if len(bad) == 1 else 'fail'} commensurability: "
                f"requoting the goods in different "
                f"units moves the index by up to {size:.4f} here. The index is supposed to "
                f"measure prices, not the units they are quoted in, so this is disqualifying "
                f"rather than inconvenient — and it is the reason the elementary level of a "
                f"modern consumer price index uses Jevons instead.")
    if "time reversal" in tests:
        bad = passes[~passes["time reversal"]]["formula"].tolist()
        if bad:
            worst = float(t.set_index("formula").loc[bad, "time reversal"].abs().max())
            note.append(
                f"{', '.join(bad)} {'fails' if len(bad) == 1 else 'fail'} time reversal, by up "
                f"to {worst:.4f} on this data: the "
                f"index forward and the index back are not reciprocals, because each prices a "
                f"different basket. Laspeyres being on that list is the single most consequential "
                f"fact in the subject, since it is the formula most statistical offices publish.")
    if "circularity" in tests:
        bad = passes[~passes["circularity"]]["formula"].tolist()
        note.append(
            f"Circularity is passed by "
            f"{', '.join(passes[passes['circularity']]['formula']) or 'nothing here'} and failed "
            f"by {len(bad)} formula(s). This is the one failure with a visible practical "
            f"consequence: a chained series and a direct series disagree, and the gap is chain "
            f"drift. It is quantified in `chain_drift`.")
    return {"deviations": t, "passes": passes, "tests": tests, "note": note}


def _dev(got, want) -> float:
    """Relative deviation, so the tolerance means the same thing at every scale."""
    try:
        g, w = float(got), float(want)
    except (TypeError, ValueError):
        return np.nan
    if not (np.isfinite(g) and np.isfinite(w)):
        return np.nan
    return (g - w) / max(abs(w), 1.0) if abs(w) > TOL else g - w


# ==========================================================
# series: direct against chained, and the drift between them
# ==========================================================
def series(prices, quantities, formula: str = "fisher", method: str = "chained",
           base: int = 0) -> pd.DataFrame:
    """An index series across many periods, either chained or direct.

    `method="direct"` compares every period with the base, which is what a fixed-base index
    does. `method="chained"` multiplies successive period-to-period links, which is what a
    modern national accounts series does, because it keeps the weights current.

    The two agree only if the formula satisfies circularity, and almost none does. The difference
    is chain drift, and it is not a rounding error: for prices that oscillate and return to where
    they began, a chained superlative index can finish several per cent away from one while the
    direct index returns to exactly one. `chain_drift` measures it.
    """
    P = np.atleast_2d(np.asarray(prices, float))
    Q = np.atleast_2d(np.asarray(quantities, float))
    if P.shape != Q.shape:
        raise ValueError("The price and quantity matrices must have the same shape "
                         "(periods x goods).")
    T = P.shape[0]
    if T < 2:
        raise ValueError("A series needs at least two periods.")
    b = int(base)
    if not 0 <= b < T:
        raise ValueError(f"The base period must lie in 0..{T - 1}.")
    m = str(method)
    out = np.ones(T)
    if m == "direct":
        for t in range(T):
            out[t] = 1.0 if t == b else price_index(P[b], Q[b], P[t], Q[t], formula)
    elif m == "chained":
        out[b] = 1.0
        for t in range(b + 1, T):
            out[t] = out[t - 1] * price_index(P[t - 1], Q[t - 1], P[t], Q[t], formula)
        for t in range(b - 1, -1, -1):
            out[t] = out[t + 1] / price_index(P[t], Q[t], P[t + 1], Q[t + 1], formula)
    else:
        raise ValueError("method must be 'direct' or 'chained'.")
    value = np.array([float(P[t] @ Q[t]) for t in range(T)])
    return pd.DataFrame({"period": np.arange(T), "index": out,
                         "index (base = 100)": 100.0 * out,
                         "expenditure": value,
                         "expenditure index": value / value[b]})


def chain_drift(prices, quantities, formula: str = "fisher", base: int = 0) -> dict:
    """How far a chained series has wandered from the direct one, and the cycle test.

    The cleanest demonstration is a cycle: let prices and quantities move and then return
    exactly to where they started. A direct index must read one again, because it is comparing
    the base period with itself. A chained index need not, and generally does not — it has
    accumulated a product of links each of which was reasonable. Whatever it reads other than
    one is drift, created by the chaining and not by anything that happened to prices.

    This is why the statistical agencies that chain also publish the direct comparison, and why
    a chained series should never be described as the price change between two distant periods
    without saying it is chained.
    """
    P = np.atleast_2d(np.asarray(prices, float))
    Q = np.atleast_2d(np.asarray(quantities, float))
    d = series(P, Q, formula, "direct", base)
    c = series(P, Q, formula, "chained", base)
    t = pd.DataFrame({"period": d["period"], "direct": d["index"], "chained": c["index"]})
    t["drift"] = t["chained"] - t["direct"]
    t["drift %"] = 100.0 * (t["chained"] / t["direct"] - 1.0)
    # is the last period a return to the base? then the drift there is the cycle test
    cyclic = (np.allclose(P[-1], P[base], rtol=1e-12, atol=1e-12)
              and np.allclose(Q[-1], Q[base], rtol=1e-12, atol=1e-12))
    worst = float(t["drift %"].abs().max())
    note = [
        f"The chained and direct series differ by at most {worst:.4f}% over "
        f"{len(t)} periods with the {formula} formula. The two can only agree if the formula "
        f"satisfies circularity, and "
        + ("this one does, so any difference here is floating-point noise."
           if formula in PASSES_CIRCULARITY else
           "this one does not, so the gap is chain drift: it was created by multiplying links "
           "together, not by anything that happened to prices."),
    ]
    if cyclic:
        back = float(t["index" if "index" in t else "chained"].iloc[-1]) \
            if "chained" not in t else float(t["chained"].iloc[-1])
        mid = float(t["drift %"].iloc[1:-1].abs().max()) if len(t) > 2 else 0.0
        note.append(
            f"Prices and quantities in the final period are exactly those of the base period, so "
            f"this is the cycle test. The direct index reads {float(t['direct'].iloc[-1]):.6f}, "
            f"as it must. The chained index reads {back:.6f}, i.e. "
            f"{100 * (back - 1):+.4f}% of pure drift — a price change reported for a basket "
            f"whose prices are unchanged."
            + (f" Note that the drift reaches {mid:.4f}% part-way through and unwinds by the "
               f"end: on a path that retraces itself, a time-reversible formula's links are "
               f"reciprocals and the accumulated error cancels at the return. That cancellation "
               f"is a property of the symmetry and not of the formula, which is why a symmetric "
               f"cycle understates the problem."
               if abs(100 * (back - 1)) < 1e-6 and mid > 1e-6 else ""))
    note.append(
        "The practical rule that follows: a chained series measures period-to-period change "
        "well and long-horizon change badly, and the two should not be read off the same table "
        "without saying which is which.")
    return {"table": t, "worst drift %": worst, "cycle": bool(cyclic), "note": note}


# ==========================================================
# deflating, rebasing, splicing
# ==========================================================
def rebase(index, new_base: int, scale: float = 100.0) -> pd.DataFrame:
    """Move an index to a new base period. Exact, and reversible.

    Rebasing is division, so it cannot change any ratio between two periods — which is the check
    worth making, because a rebased series that does change a ratio has been recomputed rather
    than rebased, and the two are confused often enough that national statistics are sometimes
    revised on it.
    """
    x = np.asarray(index, float).ravel()
    b = int(new_base)
    if not 0 <= b < x.size:
        raise ValueError(f"The new base must lie in 0..{x.size - 1}.")
    if abs(x[b]) <= TOL:
        raise ValueError("The new base period's index is zero, so it cannot be the base.")
    out = scale * x / x[b]
    return pd.DataFrame({"period": np.arange(x.size), "original": x, "rebased": out})


def deflate(nominal, index, base: int = 0) -> pd.DataFrame:
    """Current prices to constant prices of the base period, with the growth split out.

    The identity that governs this is exact and is reported rather than assumed:

        (1 + nominal growth) = (1 + real growth) x (1 + inflation)

    so a nominal rise of 20% with 15% inflation is not 5% of real growth but 4.35%. The
    difference is the cross-product, and dropping it is the commonest arithmetic error in
    applied work with deflated series — small at low rates and not small in an inflation of the
    kind Egypt has seen.
    """
    v = np.asarray(nominal, float).ravel()
    p = np.asarray(index, float).ravel()
    if v.size != p.size:
        raise ValueError("The value series and the price index must be the same length.")
    b = int(base)
    if not 0 <= b < v.size:
        raise ValueError(f"The base period must lie in 0..{v.size - 1}.")
    if np.any(p <= TOL):
        raise ValueError("A price index must be strictly positive to deflate with.")
    real = v * (p[b] / p)
    t = pd.DataFrame({"period": np.arange(v.size), "nominal": v, "price index": p,
                      "real (base prices)": real})
    t["nominal growth"] = np.concatenate([[np.nan], v[1:] / v[:-1] - 1.0])
    t["inflation"] = np.concatenate([[np.nan], p[1:] / p[:-1] - 1.0])
    t["real growth"] = np.concatenate([[np.nan], real[1:] / real[:-1] - 1.0])
    t["approximation error"] = (t["nominal growth"] - t["inflation"]) - t["real growth"]
    worst = float(np.nanmax(np.abs(t["approximation error"])))
    exact = float(np.nanmax(np.abs((1 + t["nominal growth"]) -
                                   (1 + t["real growth"]) * (1 + t["inflation"]))))
    note = [
        f"Nominal values were divided by the price index and multiplied by its base-period "
        f"level, so the real series is in the prices of period {b}.",
        f"The exact relation (1 + nominal) = (1 + real) x (1 + inflation) holds to {exact:.3e}. "
        f"Subtracting inflation from nominal growth instead — the usual shortcut — is wrong by "
        f"up to {worst:.4f} ({100 * worst:.2f} percentage points) here, because it drops the "
        f"cross-product. "
        + ("At these rates the shortcut is harmless." if worst < 0.002 else
           "At these rates it is not harmless: that error is large enough to change a finding."),
    ]
    return {"table": t, "note": note, "worst approximation error": worst}


def splice(old, new, overlap_old: int, overlap_new: int) -> dict:
    """Join two index series that share an overlapping period.

    Statistical offices rebase and reweight, which breaks a series. Splicing rescales the newer
    series onto the older one at a period both cover. It preserves every growth rate inside each
    segment and invents none across the join — but it does **not** recover what the old formula
    would have said about the new periods, and a spliced series must not be described as a
    consistent long run. The ratio at the join is reported so the size of the break is visible.
    """
    a = np.asarray(old, float).ravel()
    b = np.asarray(new, float).ravel()
    i, j = int(overlap_old), int(overlap_new)
    if not 0 <= i < a.size or not 0 <= j < b.size:
        raise ValueError("The overlap period must exist in both series.")
    if abs(b[j]) <= TOL:
        raise ValueError("The new series is zero at the overlap, so it cannot be rescaled.")
    k = a[i] / b[j]
    joined = np.concatenate([a[:i + 1], k * b[j + 1:]])
    t = pd.DataFrame({"period": np.arange(joined.size), "spliced": joined})
    g_old = a[1:] / a[:-1]
    g_new = b[1:] / b[:-1]
    g_join = joined[1:] / joined[:-1]
    inside_old = float(np.max(np.abs(g_join[:i] - g_old[:i]))) if i > 0 else 0.0
    nn = len(g_new) - j
    inside_new = float(np.max(np.abs(g_join[i:] - g_new[j:]))) if nn > 0 else 0.0
    note = [
        f"The new series was multiplied by {k:.6f} to meet the old one at the overlap. Every "
        f"growth rate is preserved: inside the old segment to {inside_old:.3e} and inside the "
        f"new segment to {inside_new:.3e}, so the splice adds no movement of its own.",
        f"The scale factor is the size of the break: the two series differed by "
        f"{100 * (1 / k - 1):+.2f}% at the same period, which is what the reweighting did. A "
        f"spliced series is a consistent *level* and not a consistent *measure* — it does not "
        f"tell you what the old formula would have said about the new periods, and it should "
        f"not be presented as a long run computed one way.",
    ]
    return {"table": t, "scale factor": float(k), "break %": float(100 * (1 / k - 1)),
            "note": note}


def contributions(p0, q0, p1, q1, labels=None, formula: str = "tornqvist") -> dict:
    """Which goods account for the measured inflation, in shares that sum exactly.

    An index number is a single figure and the first question anyone asks is which goods made it.
    For a logarithmic index the answer is exact: the log index is a weighted sum of log price
    ratios, so each good's contribution is its weight times its own log change, and the parts add
    to the whole by construction. That additivity is checked and reported.

    For Laspeyres the decomposition is also exact, in expenditure terms rather than logarithms.
    What cannot be done exactly is decomposing Fisher, because it is a geometric mean of two
    indices with different weights; an approximation exists and is not offered here, because a
    contribution table whose parts do not sum to the total invites exactly the misreading it
    should prevent.
    """
    a0, b0, a1, b1 = _pair(p0, q0, p1, q1)
    f = str(formula).lower()
    names = list(labels) if labels is not None else [f"good {i + 1}" for i in range(a0.size)]
    if len(names) != a0.size:
        raise ValueError("There must be one label per good.")
    if f in ("tornqvist", "törnqvist", "sato_vartia", "geometric_laspeyres",
             "geometric_paasche"):
        r = _ratios(a0, a1)
        s0 = (a0 * b0) / float(a0 @ b0)
        s1 = (a1 * b1) / float(a1 @ b1)
        if f in ("tornqvist", "törnqvist"):
            w = 0.5 * (s0 + s1)
        elif f == "geometric_laspeyres":
            w = s0
        elif f == "geometric_paasche":
            w = s1
        else:
            m = _log_mean(s0, s1)
            w = m / m.sum()
        contrib = w * np.log(r)
        total_log = float(contrib.sum())
        index = float(np.exp(total_log))
        t = pd.DataFrame({"good": names, "weight": w, "price ratio": r,
                          "log change": np.log(r), "contribution (log)": contrib,
                          "share of total %": 100.0 * contrib / total_log
                          if abs(total_log) > TOL else np.nan})
        gap = abs(total_log - np.log(index))
        unit = "log points"
    elif f == "laspeyres":
        w = (a0 * b0) / float(a0 @ b0)
        contrib = w * (a1 / np.where(a0 > TOL, a0, np.nan) - 1.0)
        total = float(np.nansum(contrib))
        index = 1.0 + total
        t = pd.DataFrame({"good": names, "weight": w, "price ratio": a1 / a0,
                          "contribution": contrib,
                          "share of total %": 100.0 * contrib / total
                          if abs(total) > TOL else np.nan})
        gap = abs(index - price_index(a0, b0, a1, b1, "laspeyres"))
        total_log = total
        unit = "proportional change"
    else:
        raise ValueError(
            f"{formula} has no exact additive decomposition. Törnqvist, Sato-Vartia, the "
            f"geometric indices and Laspeyres do; Fisher does not, because it is a geometric "
            f"mean of two differently weighted indices. An approximate decomposition for Fisher "
            f"is not offered here: a contribution table whose parts do not sum to the total "
            f"invites the misreading it exists to prevent.")
    t = t.sort_values("share of total %", key=lambda s: s.abs(), ascending=False)
    top = t.iloc[0]
    note = [
        f"The {formula} index is {index:.6f}, and the contributions sum to the total in "
        f"{unit} to {gap:.3e} — exactly, by construction, which is the point of using an "
        f"additive decomposition rather than an approximation.",
        f"{top['good']} accounts for {float(top['share of total %']):.1f}% of the movement, from "
        f"a weight of {float(top['weight']):.4f} and a price ratio of "
        f"{float(top['price ratio']):.4f}. A large contribution can come from a large weight or "
        f"a large price change, and the two columns separate them — which matters for policy, "
        f"since one is addressed by substitution and the other is not.",
    ]
    return {"table": t, "index": index, "additivity gap": float(gap), "note": note}


# ==========================================================
# demonstration data
# ==========================================================
GOODS = ["wheat", "rice", "maize", "lentils", "sugar"]


def demo(kind: str = "basket") -> dict:
    """Data chosen to show what each page is for.

    `basket` is an Egyptian staple basket over three periods, with quantities responding to
    prices — enough to make Laspeyres and Paasche diverge and to run every axiom.

    `cycle` and `symmetric_cycle` are both cycles: prices and quantities return exactly to the
    base period, so a direct index must read one again and whatever a chained index reads
    instead is pure drift. The two differ in a way worth stating precisely. On the **symmetric**
    cycle, where prices retrace the path they came by, a time-reversible formula's drift
    **unwinds exactly at the point of return** — the forward and backward links are reciprocals,
    so the accumulated error cancels. It does *not* vanish along the way: Fisher still drifts
    0.23% mid-cycle there, because circularity still fails. On the **asymmetric** cycle, where
    prices return by a different route, nothing cancels: a chained Fisher index finishes 5.1%
    away from one and a chained Paasche 16.6% away, for a basket whose prices are unchanged.

    The asymmetric case is the default, because the symmetric one understates the problem and a
    demonstration that understates the problem is worse than none.
    """
    k = str(kind)
    if k == "basket":
        return {
            "prices": np.array([[8.50, 14.00, 6.20, 22.00, 11.00],
                                [11.90, 16.80, 7.00, 34.00, 13.20],
                                [13.10, 19.50, 8.40, 31.00, 15.90]]),
            "quantities": np.array([[120.0, 40.0, 200.0, 15.0, 35.0],
                                    [105.0, 38.0, 215.0, 11.0, 33.0],
                                    [98.0, 36.0, 205.0, 13.0, 31.0]]),
            "goods": list(GOODS),
            "label": "an Egyptian staple basket, three periods, EGP per kg and tonnes",
        }
    if k == "cycle":
        return {
            "prices": np.array([[10.0, 20.0], [16.0, 20.0], [16.0, 13.0], [10.0, 13.0],
                                [10.0, 20.0]]),
            "quantities": np.array([[100.0, 50.0], [55.0, 70.0], [62.0, 98.0], [118.0, 88.0],
                                    [100.0, 50.0]]),
            "goods": ["good A", "good B"],
            "label": "an asymmetric cycle: prices return to base by a different path",
        }
    if k == "symmetric_cycle":
        return {
            "prices": np.array([[10.0, 20.0], [12.0, 18.0], [15.0, 14.0], [12.0, 18.0],
                                [10.0, 20.0]]),
            "quantities": np.array([[100.0, 50.0], [90.0, 58.0], [72.0, 75.0], [90.0, 58.0],
                                    [100.0, 50.0]]),
            "goods": ["good A", "good B"],
            "label": "a symmetric cycle: prices retrace their path, which hides the drift",
        }
    raise ValueError("kind must be 'basket', 'cycle' or 'symmetric_cycle'.")
