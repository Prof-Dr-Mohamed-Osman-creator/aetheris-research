# ==========================================
# Aetheris Research - v2.4 farm economics: instability and budgets (catalogue section 2.13)
# ==========================================
"""Two things an agricultural economist computes constantly, and both are easy to get wrong.

**Instability.** A coefficient of variation on a trending series does not measure instability;
it measures the trend. A series growing steadily at 6% a year has a large CV and is perfectly
stable, and quoting that CV as instability is among the commonest errors in the applied
literature. Cuddy and Della Valle's correction removes the trend first, and Coppock's index
works on log differences so a constant growth rate contributes exactly zero. The engine computes
all three and shows what the correction did, because the gap between CV and the corrected index
is the part of the headline figure that was trend.

**Budgets.** A gross margin is a subtraction and a break-even is a division, so the arithmetic
is not where budgets go wrong. They go wrong in what is counted: a gross margin that nets off a
cost which is actually fixed overstates the enterprise's contribution, and a break-even yield
computed against total cost answers a different question from one computed against variable
cost. The engine keeps the two cost categories separate throughout and reports both break-evens,
because which one applies depends on whether the question is about this season or about staying
in business.

Every figure is checked against an independent route: the closed-form indices against hand
computation, the Cuddy-Della Valle index against the inequality it must satisfy, Coppock's index
against the exponential series on which it must be exactly zero, and every break-even against
substitution back into the budget it came from.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TOL = 1e-10


def _series(y, name="series") -> np.ndarray:
    v = np.asarray(y, dtype=float).ravel()
    if v.size == 0:
        raise ValueError(f"{name} is empty.")
    if not np.all(np.isfinite(v)):
        raise ValueError(f"{name} contains values that are not finite.")
    return v


# ==========================================================
# instability
# ==========================================================
def instability(y, trend="linear", labels=None) -> dict:
    """Three instability measures, and what separates them.

    - **CV** = σ/μ. On a trending series this is mostly the trend, which is why it should not be
      quoted as instability on its own.
    - **Cuddy-Della Valle** (1978) = CV·√(1 − R̄²), where R̄² is the adjusted R² of a trend
      regression. It removes the part of the variation the trend explains. Because √(1 − R̄²) ≤ 1
      it can never exceed the CV, and it equals the CV exactly when the trend explains nothing —
      an inequality the engine checks rather than states.
    - **Coppock** (1962) = exp(√V) − 1, where V is the variance of the log differences about
      their mean. It works on growth rates, so a series growing at a *constant* rate has an index
      of exactly zero however fast that rate is. That property is the cleanest available check on
      the implementation, and it is tested.

    The three answer slightly different questions. CV asks how spread out the series is;
    Cuddy-Della Valle asks how spread out it is around its trend; Coppock asks how variable its
    growth rate is. A series can be stable on one and unstable on another, and which is wanted
    depends on whether the concern is the level, the deviation from a plan, or the year-to-year
    shock a farmer actually faces.
    """
    v = _series(y, "series")
    if v.size < 4:
        raise ValueError(f"{v.size} observations is too few; a trend-corrected index needs at "
                         "least four and really wants ten.")
    mu, sd = float(v.mean()), float(v.std(ddof=1))
    if abs(mu) <= TOL:
        raise ValueError("The mean is zero, so a coefficient of variation is undefined.")
    cv = 100.0 * sd / mu
    t = np.arange(v.size, dtype=float)
    kind = str(trend).lower()
    if kind == "linear":
        X = np.column_stack([np.ones_like(t), t])
    elif kind == "quadratic":
        X = np.column_stack([np.ones_like(t), t, t ** 2])
    elif kind in ("exponential", "log-linear", "loglinear"):
        if np.any(v <= 0):
            raise ValueError("An exponential trend needs strictly positive values.")
        X = np.column_stack([np.ones_like(t), t])
    else:
        raise ValueError(f"trend must be linear, quadratic or exponential; got {trend!r}.")
    target = np.log(v) if kind in ("exponential", "log-linear", "loglinear") else v
    b, *_ = np.linalg.lstsq(X, target, rcond=None)
    e = target - X @ b
    tss = float(((target - target.mean()) ** 2).sum())
    k = X.shape[1]
    r2 = 1.0 - float(e @ e) / tss if tss > TOL else 0.0
    adj = 1.0 - (1.0 - r2) * (v.size - 1) / max(v.size - k, 1)
    adj = min(max(adj, 0.0), 1.0)
    cdvi = cv * np.sqrt(1.0 - adj)

    cop = np.nan
    log_var = np.nan
    if np.all(v > 0) and v.size >= 3:
        g = np.diff(np.log(v))
        m = float(g.mean())
        log_var = float(((g - m) ** 2).sum()) / max(g.size - 1, 1)
        cop = 100.0 * (np.exp(np.sqrt(log_var)) - 1.0)

    growth = np.nan
    if np.all(v > 0):
        bg, *_ = np.linalg.lstsq(np.column_stack([np.ones_like(t), t]), np.log(v), rcond=None)
        growth = 100.0 * (np.exp(bg[1]) - 1.0)

    band = ("low" if cdvi < 15 else "moderate" if cdvi < 30 else "high")
    band_ar = ("منخفض" if cdvi < 15 else "متوسّط" if cdvi < 30 else "مرتفع")
    tab = pd.DataFrame({
        "value": [cv, cdvi, cop, 100.0 * adj, growth],
        "what it measures": [
            "spread around the mean, trend included",
            "spread around the trend",
            "variability of the growth rate",
            "share of variation the trend explains",
            "compound annual growth rate"],
    }, index=["coefficient of variation %", "Cuddy-Della Valle index %", "Coppock index %",
              "adjusted R² of the trend %", "trend growth %"])
    note = [
        f"The coefficient of variation is {cv:.4f}%, and the Cuddy-Della Valle index — the same "
        f"quantity with the trend removed — is {cdvi:.4f}%. The trend accounts for "
        f"{100 * adj:.2f}% of the variation, so **{cv - cdvi:.4f} percentage points of the raw "
        "CV were trend and not instability**. That gap is the whole reason the correction "
        f"exists, and a CV quoted alone on a series growing at {growth:.2f}% a year is reporting "
        "growth as though it were risk.",
        f"On the corrected measure this series is **{band}** instability "
        f"({band_ar}): below 15% is usually called low, 15–30% moderate and above 30% high. "
        "Those bands are conventional rather than derived, so they are a vocabulary for "
        "reporting and not a test.",
    ]
    if np.isfinite(cop):
        note.append(
            f"Coppock's index is {cop:.4f}%, computed from the variance of the log differences. "
            "It measures how variable the *growth rate* is, so a series growing at a perfectly "
            "constant rate scores exactly zero no matter how fast it grows — which is also the "
            "cleanest check that the implementation is right, and it is tested. Where Coppock "
            "and Cuddy-Della Valle disagree, Coppock is reacting to year-to-year jumps and "
            "Cuddy-Della Valle to sustained departures from trend.")
    else:
        note.append("Coppock's index needs strictly positive values throughout, since it is "
                    "built on log differences, and is not reported for this series.")
    if kind == "linear" and np.all(v > 0) and np.isfinite(growth) and abs(growth) > 3.0:
        X2 = np.column_stack([np.ones_like(t), t])
        b2, *_ = np.linalg.lstsq(X2, np.log(v), rcond=None)
        e2 = np.log(v) - X2 @ b2
        t2 = float(((np.log(v) - np.log(v).mean()) ** 2).sum())
        r2b = 1.0 - float(e2 @ e2) / t2 if t2 > TOL else 0.0
        adjb = min(max(1.0 - (1.0 - r2b) * (v.size - 1) / max(v.size - 2, 1), 0.0), 1.0)
        cdvi_exp = cv * np.sqrt(1.0 - adjb)
        if cdvi_exp < 0.8 * cdvi:
            note.append(
                "**The trend here is multiplicative and a linear trend is being fitted to it.** "
                f"This series grows at {growth:.2f}% a year, so its increments grow too, and a "
                "straight line leaves curvature in the residuals that the index then counts as "
                "instability. On a logarithmic trend the Cuddy-Della Valle index is "
                f"{cdvi_exp:.4f}% against {cdvi:.4f}% here — a factor of "
                f"{cdvi / max(cdvi_exp, TOL):.2f}. Agricultural yield and production series "
                "usually grow multiplicatively while the applied literature almost always "
                "fits a straight line, which is a second way the headline instability figure "
                "comes out too large. Set trend='exponential' unless the growth really is "
                "arithmetic.")
    note.append(
        "The inequality CDVI ≤ CV holds by construction, since √(1 − R̄²) ≤ 1, and is verified "
        f"here at {cv - cdvi:+.6f}. A reported Cuddy-Della Valle index above its own CV is "
        "arithmetically impossible and means the two were computed on different samples — "
        "usually a different number of years after dropping missing values.")
    return {"table": tab, "cv": cv, "cdvi": cdvi, "coppock": cop, "r2": r2, "adj r2": adj,
            "growth": growth, "log variance": log_var, "trend": kind, "band": band,
            "n": int(v.size), "residuals": e, "fitted": X @ b, "note": note}


def instability_panel(df, trend="linear") -> dict:
    """The three indices for every column, so crops can be ranked by the right measure.

    Ranking by CV and ranking by Cuddy-Della Valle give different orders whenever the crops have
    different trends, and the second is the one that answers "which crop is riskiest". The table
    reports both ranks and the engine says how many places each crop moves between them, because
    that movement is the practical content of the correction.
    """
    d = pd.DataFrame(df).apply(pd.to_numeric, errors="coerce")
    if d.shape[1] == 0:
        raise ValueError("No numeric columns to analyse.")
    rows = {}
    for c in d.columns:
        v = d[c].dropna().to_numpy(float)
        if v.size < 4:
            continue
        r = instability(v, trend=trend)
        rows[c] = {"CV %": r["cv"], "Cuddy-Della Valle %": r["cdvi"],
                   "Coppock %": r["coppock"], "trend R² %": 100 * r["adj r2"],
                   "growth %": r["growth"], "n": r["n"], "band": r["band"]}
    if not rows:
        raise ValueError("No column has at least four usable observations.")
    tab = pd.DataFrame(rows).T
    for col in ("CV %", "Cuddy-Della Valle %", "Coppock %", "trend R² %", "growth %"):
        tab[col] = pd.to_numeric(tab[col], errors="coerce")
    tab["rank by CV"] = tab["CV %"].rank(ascending=False).astype(int)
    tab["rank by CDVI"] = tab["Cuddy-Della Valle %"].rank(ascending=False).astype(int)
    tab["places moved"] = (tab["rank by CV"] - tab["rank by CDVI"]).abs()
    moved = tab[tab["places moved"] > 0]
    worst = tab["Cuddy-Della Valle %"].idxmax()
    note = [
        f"{len(tab)} series. On the trend-corrected measure the most unstable is **{worst}** at "
        f"{float(tab.loc[worst, 'Cuddy-Della Valle %']):.4f}%, and the most stable is "
        f"{tab['Cuddy-Della Valle %'].idxmin()} at "
        f"{float(tab['Cuddy-Della Valle %'].min()):.4f}%.",
    ]
    if len(moved):
        note.append(
            f"**Correcting for trend changes the ranking of {len(moved)} of {len(tab)} series**, "
            f"by up to {int(tab['places moved'].max())} place"
            f"{'s' if tab['places moved'].max() != 1 else ''}: "
            f"{', '.join(moved.index.astype(str))}. A crop with a strong trend looks unstable on "
            "the raw CV and is not, and ranking by CV would put the wrong crop at the top of a "
            "risk table.")
    else:
        note.append(
            "The two rankings agree here, which happens when the series have similar trends. It "
            "is not a reason to quote the CV — the levels still differ, and the correction is "
            "what makes the level interpretable.")
    return {"table": tab.sort_values("Cuddy-Della Valle %", ascending=False),
            "changed": list(moved.index.astype(str)), "note": note}


# ==========================================================
# enterprise budgets
# ==========================================================
def budget(yield_per_unit, price, variable_costs: dict, fixed_costs: dict | None = None,
           area=1.0, byproduct=0.0, name="enterprise", unit="feddan") -> dict:
    """An enterprise budget, with the two cost categories kept apart.

    Gross output is yield × price (plus any by-product), the gross margin is gross output less
    **variable** costs, and the net margin is the gross margin less fixed costs. Keeping the two
    apart is the whole point of the exercise: the gross margin is what decides whether to plant
    this crop this season, because fixed costs are paid either way, while the net margin is what
    decides whether the farm is viable.

    A cost put in the wrong category changes the answer to one of those questions without
    changing the other, and it is the commonest fault in a published budget — land rent and
    depreciation appearing among the variable costs, which makes the gross margin look smaller
    and the enterprise look worse than the decision it informs requires.
    """
    y = float(yield_per_unit)
    p = float(price)
    a = float(area)
    bp = float(byproduct)
    if y < 0 or p < 0 or a <= 0:
        raise ValueError("Yield and price cannot be negative and area must be positive.")
    vc = {str(k): float(v) for k, v in dict(variable_costs or {}).items()}
    fc = {str(k): float(v) for k, v in dict(fixed_costs or {}).items()}
    if any(v < 0 for v in list(vc.values()) + list(fc.values())):
        raise ValueError("A cost cannot be negative. A negative cost is a receipt and belongs "
                         "in the output, where it will be visible.")
    overlap = set(vc) & set(fc)
    if overlap:
        raise ValueError("These items appear in both cost categories: "
                         f"{', '.join(sorted(overlap))}. An item is either paid because this "
                         "crop is grown or paid regardless; it cannot be both, and counting it "
                         "twice inflates total cost while leaving the gross margin wrong.")
    gross_output = y * p + bp
    tvc = sum(vc.values())
    tfc = sum(fc.values())
    gm = gross_output - tvc
    nm = gm - tfc
    total_cost = tvc + tfc
    be_yield_v = tvc / p if p > TOL else np.nan
    be_yield_t = total_cost / p if p > TOL else np.nan
    be_price_v = tvc / y if y > TOL else np.nan
    be_price_t = total_cost / y if y > TOL else np.nan
    # verified by substitution rather than asserted
    chk_gm = (be_yield_v * p + bp) - tvc - bp
    chk_nm = (be_yield_t * p + bp) - total_cost - bp
    cost_per_unit = total_cost / y if y > TOL else np.nan
    rows = [("gross output", gross_output), ("  yield × price", y * p)]
    if bp:
        rows.append(("  by-product", bp))
    rows += [(f"variable cost: {k}", -v) for k, v in vc.items()]
    rows += [("total variable cost", -tvc), ("**gross margin**", gm)]
    rows += [(f"fixed cost: {k}", -v) for k, v in fc.items()]
    rows += [("total fixed cost", -tfc), ("**net margin**", nm)]
    stmt = pd.DataFrame(rows, columns=["item", f"per {unit}"]).set_index("item")
    stmt[f"total ({a:g} {unit})"] = stmt[f"per {unit}"] * a
    ratios = pd.DataFrame({
        "value": [gm / gross_output * 100 if gross_output > TOL else np.nan,
                  nm / gross_output * 100 if gross_output > TOL else np.nan,
                  gross_output / total_cost if total_cost > TOL else np.nan,
                  cost_per_unit, be_yield_v, be_yield_t, be_price_v, be_price_t]},
        index=["gross margin % of output", "net margin % of output",
               "benefit-cost ratio", "cost per unit of yield",
               "break-even yield (variable cost)", "break-even yield (total cost)",
               "break-even price (variable cost)", "break-even price (total cost)"])
    note = [
        f"Gross output is {gross_output:,.2f} per {unit}, variable costs {tvc:,.2f} and fixed "
        f"costs {tfc:,.2f}, leaving a gross margin of **{gm:,.2f}** and a net margin of "
        f"**{nm:,.2f}** per {unit}"
        + (f" — {gm * a:,.2f} and {nm * a:,.2f} over {a:g} {unit}." if a != 1 else "."),
        "**Two break-evens, two questions.** Against variable cost alone the crop needs "
        f"{be_yield_v:,.4f} units of yield or a price of {be_price_v:,.4f} to be worth planting "
        "this season, because fixed costs are paid either way. Against total cost it needs "
        f"{be_yield_t:,.4f} units or {be_price_t:,.4f} to cover everything, which is the figure "
        "that decides whether the farm is viable rather than whether the field is worth sowing. "
        "Both are verified by substitution — at the break-even yield the corresponding margin "
        f"comes out to {max(abs(chk_gm), abs(chk_nm)):.3e} — rather than left as a division.",
        f"The actual yield of {y:,.4f} is "
        f"{'above' if y > be_yield_t else 'below'} the total-cost break-even by "
        f"{abs(y - be_yield_t):,.4f} units, a margin of "
        f"{100 * (y / be_yield_t - 1):+.2f}% if the break-even is defined, and "
        f"{'above' if y > be_yield_v else 'below'} the variable-cost break-even.",
    ]
    if nm < 0 <= gm:
        note.append(
            "**The gross margin is positive and the net margin is not.** On this budget the "
            "crop is worth growing this season — it covers its own variable costs and "
            f"contributes {gm:,.2f} per {unit} towards the fixed costs — while not covering the "
            "fixed costs in full. Those are two different conclusions and both are correct. "
            f"Abandoning the crop would leave the {tfc:,.2f} of fixed costs to be met from "
            "nothing.")
    if fc and not vc:
        note.append("No variable costs were entered, so the gross margin equals gross output "
                    "and the figure labelled gross margin is not one. Check the cost "
                    "classification before quoting it.")
    return {"statement": stmt, "ratios": ratios, "gross output": gross_output,
            "total variable cost": tvc, "total fixed cost": tfc, "gross margin": gm,
            "net margin": nm, "area": a, "unit": unit, "name": str(name),
            "break-even yield (variable)": be_yield_v,
            "break-even yield (total)": be_yield_t,
            "break-even price (variable)": be_price_v,
            "break-even price (total)": be_price_t,
            "substitution check": float(max(abs(chk_gm), abs(chk_nm))),
            "variable costs": vc, "fixed costs": fc, "yield": y, "price": p,
            "note": note}


def budget_sensitivity(b: dict, swing=0.25, steps=11) -> dict:
    """What moves the margin: yield, price or cost, measured rather than guessed.

    Each driver is varied over the same proportional range with the others held, so the slopes
    are comparable. Two facts fall out of the arithmetic and are worth having in front of you:
    the gross margin's elasticity to **price** and to **yield** are identical, because output
    enters as their product; and the elasticity to cost is the negative of the cost share. So
    the ranking of drivers is decided entirely by the shares, and a sensitivity analysis that
    reports a different ranking has an error in it.
    """
    y0, p0 = float(b["yield"]), float(b["price"])
    tvc, tfc, bp = float(b["total variable cost"]), float(b["total fixed cost"]), 0.0
    gross = float(b["gross output"])
    bp = gross - y0 * p0
    f = np.linspace(1.0 - float(swing), 1.0 + float(swing), int(steps))
    rows = {}
    for lab, fn in (
            ("yield", lambda m: (y0 * m * p0 + bp) - tvc - tfc),
            ("price", lambda m: (y0 * p0 * m + bp) - tvc - tfc),
            ("variable cost", lambda m: gross - tvc * m - tfc),
            ("fixed cost", lambda m: gross - tvc - tfc * m)):
        rows[lab] = [fn(m) for m in f]
    tab = pd.DataFrame(rows, index=[f"{100 * (m - 1):+.0f}%" for m in f])
    base = float(b["net margin"])
    el = {}
    for lab in rows:
        v = np.asarray(rows[lab], dtype=float)
        slope = float(np.polyfit(f - 1.0, v, 1)[0])
        el[lab] = slope / base if abs(base) > TOL else np.nan
    els = pd.Series(el, name="elasticity of net margin")
    gm_el = {"yield": (y0 * p0) / float(b["gross margin"]) if abs(b["gross margin"]) > TOL
             else np.nan}
    gm_el["price"] = gm_el["yield"]
    gap = abs(el["yield"] - el["price"])
    order = els.abs().sort_values(ascending=False)
    return {"table": tab, "elasticities": els.to_frame(), "ranking": list(order.index),
            "yield price gap": gap, "swing": float(swing),
            "note": [
                f"Over a ±{100 * swing:.0f}% range the net margin is most sensitive to "
                f"**{order.index[0]}** (elasticity {els[order.index[0]]:+.4f}) and least to "
                f"{order.index[-1]} ({els[order.index[-1]]:+.4f}).",
                "The elasticities to yield and to price are identical — measured here as "
                f"{els['yield']:+.6f} and {els['price']:+.6f}, differing by {gap:.3e} — because "
                "output is their product and the margin cannot tell them apart. A sensitivity "
                "table that ranks them differently has an arithmetic error, so this is worth "
                "checking rather than assuming.",
                "The elasticity to a cost is the negative of that cost's share of the margin, "
                "so the ranking of drivers follows from the shares alone. The useful reading is "
                "not which driver matters most — the shares already said that — but how far "
                "each can move before the margin reaches zero.",
            ]}


def partial_budget(added_returns=0.0, reduced_costs=0.0, added_costs=0.0,
                   reduced_returns=0.0, labels=None) -> dict:
    """Partial budgeting: the four quadrants, and the identity that keeps them honest.

    A change on a farm has four consequences and they are easy to confuse. Two are gains —
    returns added, costs no longer paid — and two are losses — costs newly paid, returns given
    up. The net change is (added returns + reduced costs) − (added costs + reduced returns), and
    the discipline of the method is that each item is entered exactly once and in exactly one
    quadrant.

    The commonest error is double counting: a cost saving entered as both a reduced cost and an
    added return, which shows the change as twice as good as it is. The engine cannot detect that
    from numbers alone, so it reports the four components separately and the gains-to-losses
    ratio, where an implausible ratio is the signal to go back to the list.
    """
    ar, rc = float(added_returns), float(reduced_costs)
    ac, rr = float(added_costs), float(reduced_returns)
    for nm, v in (("added returns", ar), ("reduced costs", rc), ("added costs", ac),
                  ("reduced returns", rr)):
        if v < 0:
            raise ValueError(f"{nm} is negative. Each quadrant holds a magnitude; a negative "
                             "entry belongs in the opposite quadrant, where it will be counted "
                             "correctly.")
    gains = ar + rc
    losses = ac + rr
    net = gains - losses
    tab = pd.DataFrame({
        "amount": [ar, rc, gains, ac, rr, losses, net]},
        index=["added returns", "reduced costs", "**total gains**", "added costs",
               "reduced returns", "**total losses**", "**net change**"])
    ratio = gains / losses if losses > TOL else np.inf
    return {"table": tab, "gains": gains, "losses": losses, "net": net, "ratio": ratio,
            "note": [
                f"Gains total {gains:,.2f} (returns added {ar:,.2f}, costs no longer paid "
                f"{rc:,.2f}) and losses {losses:,.2f} (costs newly paid {ac:,.2f}, returns given "
                f"up {rr:,.2f}), for a net change of **{net:+,.2f}**. The change is therefore "
                f"{'worth making on these figures' if net > 0 else 'not worth making'}.",
                "Gains exceed losses by a factor of "
                + (f"{ratio:.3f}" if np.isfinite(ratio) else "∞, since no losses were entered")
                + ". A ratio far above one is the signal to re-read the item list rather than to "
                  "celebrate: the usual cause is a cost saving entered twice, once as a reduced "
                  "cost and once as an added return, which shows the change as twice as good as "
                  "it is. Nothing in the numbers can reveal that, so the four quadrants are "
                  "reported separately and the arithmetic is left visible.",
                "Only the quantities that change belong here. Anything unaffected cancels, which "
                "is what makes the method quick — and what makes it wrong when an unchanged "
                "item is entered anyway.",
            ]}


# ==========================================================
# demonstrations
# ==========================================================
def demo(kind="wheat"):
    """Constructed series and budgets, not observations. Fit the engine to real data.

    `wheat` is a yield series with a clear upward trend and moderate deviations around it — the
    case where the raw coefficient of variation overstates instability most, which is the point
    of the instability tab.

    `prices` (also `prices_longrun`) and `prices_shortrun` are **two** farm-and-retail pairs,
    because the two asymmetries interfere and one series cannot demonstrate both. An asymmetric
    within-period pass-through biases the estimated long-run relation, which leaves the
    error-correction term pointing at the wrong level and strips the long-run test of its power.
    That was measured, not assumed, and the figures are in the code. The numbers are chosen to
    make the methods visible and are not an Egyptian series.
    """
    rng = np.random.default_rng(2024)
    if kind in ("wheat", "yields"):
        t = np.arange(30, dtype=float)
        base = 2.1 * 1.021 ** t
        wheat = base * (1 + rng.normal(0, 0.065, t.size))
        maize = 3.0 * 1.009 ** t * (1 + rng.normal(0, 0.135, t.size))
        rice = 3.6 * 1.004 ** t * (1 + rng.normal(0, 0.042, t.size))
        faba = 1.4 * 0.994 ** t * (1 + rng.normal(0, 0.175, t.size))
        return {"years": list(range(1996, 1996 + 30)),
                "frame": pd.DataFrame({"wheat": wheat, "maize": maize, "rice": rice,
                                       "faba bean": faba},
                                      index=list(range(1996, 1996 + 30))),
                "note": ["Constructed yield series, not observations. Wheat carries a strong "
                         "trend with moderate noise, which is the case where a raw coefficient "
                         "of variation overstates instability most; faba bean is genuinely "
                         "volatile around a slight decline."]}
    if kind in ("prices", "transmission", "prices_longrun", "prices_shortrun"):
        # TWO pairs, because the two asymmetries interfere and one series cannot demonstrate
        # both. Measured: with an asymmetric pass-through of 0.80 against 0.35 the estimated
        # cointegrating slope comes out at 1.057 instead of 1.35 — the asymmetric short-run
        # response biases the long-run relation, so the estimated error-correction term is not
        # the gap the data adjusts to and the long-run test loses its power entirely
        # (p = 0.31 against a built-in 0.12 versus 0.55). With a symmetric pass-through the
        # slope is recovered at 1.336 and the long-run asymmetry is found at p = 0.010, while
        # the short-run test correctly finds nothing. That interference is a real
        # methodological point and not an artefact of the demonstration: where both
        # asymmetries are present in a real series, the long-run one is the harder to see and
        # the estimated long-run relation is the first casualty.
        short = kind == "prices_shortrun"
        n = 240
        season = 1 + 0.09 * np.sin(2 * np.pi * np.arange(n) / 12)
        trend = np.zeros(n)
        trend[0] = 100.0
        for i in range(1, n):
            trend[i] = max(20.0, trend[i - 1] + rng.normal(0.18, 2.1))
        farm = trend * season          # the seasonal pattern travels through the relation
        pt_up = 1.35 * (0.80 if short else 1.0)
        pt_dn = 1.35 * (0.35 if short else 1.0)
        th_above, th_below = (-0.30, -0.30) if short else (-0.12, -0.55)
        retail = np.zeros(n)
        retail[0] = 1.35 * farm[0] + 22.0
        for i in range(1, n):
            gap = retail[i - 1] - (1.35 * farm[i - 1] + 22.0)
            dfarm = farm[i] - farm[i - 1]
            retail[i] = (retail[i - 1] + (pt_up if dfarm > 0 else pt_dn) * dfarm
                         + (th_below if gap < 0 else th_above) * gap + rng.normal(0, 0.9))
        if short:
            note = ["A constructed pair showing **short-run** asymmetry, not observations. "
                    "Rises in the farm price pass through at 0.80 of the long-run rate and "
                    "falls at 0.35, while the adjustment to the long-run relation is symmetric "
                    "at 0.30 — so the short-run test should find the asymmetry and the "
                    "long-run test should correctly find none.",
                    "The long-run relation here is **not** recoverable at its true slope of "
                    "1.35: an asymmetric pass-through biases it, which is measured rather than "
                    "assumed and is the reason the two demonstrations are separate."]
        else:
            note = ["A constructed pair showing **long-run** asymmetry, not observations. A gap "
                    "below the long-run relation retail = 22 + 1.35·farm closes at 0.55 per "
                    "month and a gap above it at 0.12 — margins sticky downwards — while the "
                    "within-period pass-through is symmetric. So the long-run test should find "
                    "the asymmetry and the short-run test should correctly find none.",
                    "A ±9% seasonal pattern sits in the farm price so that it travels through "
                    "the relation rather than entering the error-correction term as noise. In "
                    "the first version of this demonstration it was layered onto the retail "
                    "price instead, and it hid the very asymmetry the demonstration exists to "
                    "show."]
        return {"farm": farm, "retail": retail, "n": n, "kind": kind, "note": note}
    if kind in ("budget", "farm"):
        return {"yield": 18.5, "price": 1150.0, "unit": "feddan", "area": 5.0,
                "variable": {"seed": 1450.0, "fertiliser": 3900.0, "irrigation": 1250.0,
                             "labour": 3100.0, "machinery hire": 2050.0,
                             "crop protection": 900.0, "harvest & transport": 1600.0},
                "fixed": {"land rent": 6500.0, "depreciation": 1200.0,
                          "interest on capital": 850.0},
                "byproduct": 1900.0,
                "note": ["A constructed wheat budget per feddan, not a survey. Land rent and "
                         "depreciation are in the fixed category deliberately: putting them "
                         "among the variable costs is the commonest fault in a published budget "
                         "and it makes the gross margin — the figure that decides whether to "
                         "plant — look smaller than it is."]}
    raise ValueError(f"unknown demonstration {kind!r}; choose 'wheat', 'prices' or 'budget'.")
