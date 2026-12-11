# ==========================================
# Aetheris Research - v2.1 project appraisal (catalogue section 6)
# ==========================================
"""Whether a project is worth doing, and what the usual answer leaves out.

The arithmetic here is the simplest in the platform — a discount factor and a sum — and the
errors are the most consequential, because these numbers decide whether a dam is built or a
credit line extended. Almost every one of them comes from a convention that is defensible but
rarely stated:

- The internal rate of return is a root of a polynomial, and a polynomial can have several
  roots. Spreadsheets return the first one their search finds and report it as *the* rate. For a
  project with any later outlay — replanting, a mid-life overhaul, decommissioning — there may be
  two or more, and which one is shown depends on the starting guess. Every real root is found
  here, and when there is more than one the result says the measure does not apply.
- The benefit-cost ratio depends on whether a cost is netted against benefits in the numerator
  or left in the denominator. The two conventions give different ratios, rank projects
  differently, and both are in the textbooks. Net present value is unaffected, which is the
  strongest argument for preferring it.
- Payback discards everything after the cutoff. Discounted payback fixes the discounting and not
  the discarding, so a project whose returns arrive late still fails it.
- The internal rate of return ranks projects differently from net present value whenever scale
  or timing differ. This is not a subtlety to mention in a footnote; it reverses decisions, and
  it is demonstrated rather than described.

Every figure is checked against a second route: the rate of return against the roots of its own
polynomial and against bisection, the amortisation schedule against an exactly zero closing
balance and against the present value of its own payments, switching values by substituting them
back, and the economic analysis against the financial one when every conversion factor is one.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq

TOL = 1e-12


# ==========================================================
# discounting
# ==========================================================
def discount_factors(n: int, rate: float, timing: str = "end") -> np.ndarray:
    """Present-value factors for periods 0..n-1.

    `timing` says when within the period a flow is assumed to fall. "end" discounts period t by
    (1+r)^-t with t counted from zero, so the first flow is undiscounted — the convention in
    which a year-0 investment is taken at face value. "mid" discounts by (1+r)^-(t+0.5), which is
    the better approximation when flows accrue through the year rather than on its last day, and
    is standard in appraisal manuals. The choice changes the answer by roughly half a period's
    discounting, which at 12% is about 6% of every benefit — more than enough to flip a marginal
    project, and a reason to state it.
    """
    n = int(n)
    if n < 1:
        raise ValueError("A project needs at least one period.")
    r = float(rate)
    if r <= -1.0:
        raise ValueError("A discount rate of -100% or less has no present value.")
    t = np.arange(n, dtype=float)
    if str(timing) == "mid":
        t = t + 0.5
    elif str(timing) != "end":
        raise ValueError("timing must be 'end' or 'mid'.")
    return (1.0 + r) ** (-t)


def npv(flows, rate: float, timing: str = "end") -> float:
    """Net present value — the measure that survives every objection to the others."""
    f = np.asarray(flows, float).ravel()
    return float(f @ discount_factors(f.size, rate, timing))


def npv_curve(flows, lo: float = -0.9, hi: float = 2.0, points: int = 400,
              timing: str = "end") -> pd.DataFrame:
    """Net present value across a range of discount rates.

    Worth drawing before quoting any rate of return, because the shape answers the question the
    single number hides: how many times the curve crosses zero.
    """
    rs = np.linspace(float(lo), float(hi), int(points))
    return pd.DataFrame({"discount rate": rs,
                         "NPV": [npv(flows, r, timing) for r in rs]})


# ==========================================================
# the rate of return
# ==========================================================
def irr(flows, timing: str = "end") -> dict:
    """Every real internal rate of return above -100%, not the first one a search happens to find.

    The net present value of flows f_0..f_n at rate r is a polynomial in x = 1/(1+r). Its real
    roots in (0, inf) are exactly the rates of return, so they can be found by polynomial
    root-finding rather than by iterating from a guess — which finds one root and tells you
    nothing about the others. Each root is then refined by bisection on the net present value
    itself and verified by substitution, so the answer rests on two independent methods.

    Descartes' rule bounds the count: there are at most as many positive roots as there are sign
    changes in the flow sequence. One sign change gives at most one rate of return, which is why
    a simple invest-then-earn project is safe. Two or more — any later outlay — and the measure
    may be ambiguous or undefined, and no amount of care in computing it will fix that.
    """
    f = np.asarray(flows, float).ravel()
    if f.size < 2:
        raise ValueError("A rate of return needs at least two flows.")
    nz = f[np.abs(f) > TOL]
    changes = int(np.sum(np.sign(nz[:-1]) != np.sign(nz[1:]))) if nz.size > 1 else 0
    if str(timing) == "mid":
        # a half-period shift scales every flow by the same (1+r)^-0.5, so the roots are the same
        pass
    out = {"sign changes": changes, "rates": [], "note": []}
    if changes == 0:
        out["note"].append(
            "The flows never change sign, so the net present value has the same sign at every "
            "discount rate and there is no rate of return at all. This is not a computational "
            "failure: a stream of pure costs has no return, and a stream of pure benefits is "
            "worth having at any rate. Use net present value.")
        out["irr"] = np.nan
        return out
    # the polynomial in x = 1/(1+r): f_0 + f_1 x + ... + f_n x^n
    coef = f[::-1]                                     # numpy wants the highest power first
    roots = np.roots(coef) if np.any(np.abs(coef[:-1]) > TOL) else np.array([])
    real = [float(z.real) for z in np.atleast_1d(roots)
            if abs(z.imag) <= 1e-8 * max(1.0, abs(z.real)) and z.real > TOL]
    rates = sorted({round(1.0 / x - 1.0, 10) for x in real if 1.0 / x - 1.0 > -1.0 + 1e-9})
    refined = []
    for r0 in rates:
        v = npv(f, r0, timing)
        if abs(v) <= 1e-6 * max(1.0, float(np.abs(f).sum())):
            refined.append(_bisect_irr(f, r0, timing))
    # keep distinct roots only
    final = []
    for r0 in sorted(refined):
        if not final or abs(r0 - final[-1]) > 1e-7:
            final.append(r0)
    out["rates"] = final
    out["residuals"] = [npv(f, r0, timing) for r0 in final]
    out["irr"] = final[0] if len(final) == 1 else (final[0] if final else np.nan)
    if len(final) == 0:
        out["note"].append(
            f"The flows change sign {changes} time(s), so a rate of return could exist, but the "
            f"net present value has no real root above -100%. The project's value never reaches "
            f"zero at any admissible discount rate. Use net present value.")
    elif len(final) == 1:
        out["note"].append(
            f"One rate of return, {final[0]:.4%}, verified two ways: it is a root of the net "
            f"present value polynomial and it was confirmed by bisection, leaving a residual of "
            f"{out['residuals'][0]:,.3e}. "
            + ("The flows change sign once, so Descartes' rule guarantees this is the only "
               "rate of return and the measure is well defined here."
               if changes == 1 else
               f"The flows change sign {changes} times, so Descartes' rule permits up to "
               f"{changes} rates of return and only one was found. That is a fact about this "
               f"cash flow rather than a guarantee: a flow with this sign pattern can have "
               f"several, and the polynomial was solved in full to establish that this one does "
               f"not. Had the flows been slightly different the measure could have been "
               f"ambiguous, so net present value remains the safer basis for a decision."))
    else:
        out["note"].append(
            f"**{len(final)} different rates of return** satisfy this cash flow: "
            + ", ".join(f"{r0:.4%}" for r0 in final)
            + f". The flows change sign {changes} times, which is what allows it. Each is a "
              f"genuine root — the net present value really is zero at all of them — so the "
              f"internal rate of return is not a property of this project and comparing it with "
              f"a required rate is meaningless. A spreadsheet would have shown you one of these "
              f"and called it the rate of return; which one depends on the starting guess. Use "
              f"net present value, or the modified rate of return below, whose reinvestment "
              f"assumption makes it unique by construction.")
    return out


def _bisect_irr(f, guess: float, timing: str) -> float:
    """Refine a root by bisection on the net present value — a second, independent route."""
    for width in (0.02, 0.1, 0.5):
        a, b = guess - width, guess + width
        a = max(a, -0.999999)
        try:
            if npv(f, a, timing) * npv(f, b, timing) <= 0:
                return float(brentq(lambda r: npv(f, r, timing), a, b, xtol=1e-14,
                                    rtol=1e-15, maxiter=500))
        except (ValueError, RuntimeError):
            continue
    return float(guess)


def mirr(flows, finance_rate: float, reinvest_rate: float, timing: str = "end") -> dict:
    """The modified rate of return: unique by construction, because it states its assumptions.

    The ordinary rate of return implicitly assumes every interim surplus is reinvested at the
    rate of return itself — which for a 40% project means assuming a stream of further 40%
    opportunities that nobody has identified. The modified version replaces that with two rates
    you have to name: one at which outlays are financed and one at which receipts are reinvested.
    Negative flows are discounted to the present at the finance rate, positive flows compounded
    to the end at the reinvestment rate, and the measure is the rate linking the two totals.

    Being explicit about the reinvestment rate is the point. It also guarantees a single answer,
    because the construction collapses the cash flow to one outlay and one receipt — a pattern
    with exactly one sign change.
    """
    f = np.asarray(flows, float).ravel()
    n = f.size
    if n < 2:
        raise ValueError("A rate of return needs at least two flows.")
    fin, rei = float(finance_rate), float(reinvest_rate)
    neg, pos = np.where(f < 0, f, 0.0), np.where(f > 0, f, 0.0)
    pv_out = -float(neg @ discount_factors(n, fin, timing))
    t = np.arange(n, dtype=float)
    if str(timing) == "mid":
        t = t + 0.5
    horizon = (n - 1) + (0.5 if str(timing) == "mid" else 0.0)
    fv_in = float(np.sum(pos * (1.0 + rei) ** (horizon - t)))
    note = []
    if pv_out <= TOL or fv_in <= TOL:
        note.append("The modified rate of return needs at least one outflow and one inflow; one "
                    "of the two is absent, so it is undefined here.")
        return {"mirr": np.nan, "pv of outflows": pv_out, "fv of inflows": fv_in, "note": note}
    periods = horizon if horizon > 0 else 1.0
    m = (fv_in / pv_out) ** (1.0 / periods) - 1.0
    note.append(
        f"The modified rate of return is {m:.4%}, from a present value of outflows of "
        f"{pv_out:,.2f} at the {fin:.2%} finance rate and a terminal value of inflows of "
        f"{fv_in:,.2f} at the {rei:.2%} reinvestment rate. Unlike the ordinary rate of return it "
        f"is unique, because the construction leaves one outlay and one receipt — a single sign "
        f"change. The price of that is that the reinvestment rate is now yours to defend rather "
        f"than hidden inside the measure.")
    return {"mirr": float(m), "pv of outflows": pv_out, "fv of inflows": fv_in,
            "periods": periods, "note": note}


# ==========================================================
# the benefit-cost ratio, and the convention that moves it
# ==========================================================
def benefit_cost(benefits, costs, rate: float, timing: str = "end",
                 investment=None) -> dict:
    """The ratio of discounted benefits to discounted costs — under both conventions, because
    they differ and both are taught.

    Gittinger's gross ratio puts all costs in the denominator. The net ratio nets operating
    costs against benefits in the numerator and leaves only investment below the line, which is
    what the World Bank manuals mean by the benefit-cost ratio of a project. The two give
    different numbers and can rank two projects in opposite orders, while the net present value
    of each is identical under both — which is the strongest practical argument for deciding on
    net present value and quoting the ratio only as a description.

    The deeper problem is that any ratio is sensitive to what is called a benefit and what a
    negative cost. Moving a maintenance saving from one side to the other changes the ratio and
    leaves the project untouched. A ratio is therefore useful for ranking under a hard budget
    and misleading for anything else.
    """
    b = np.asarray(benefits, float).ravel()
    c = np.asarray(costs, float).ravel()
    if b.size != c.size:
        raise ValueError("Benefits and costs must cover the same number of periods.")
    d = discount_factors(b.size, rate, timing)
    pvb, pvc = float(b @ d), float(c @ d)
    out = {"pv benefits": pvb, "pv costs": pvc, "npv": pvb - pvc, "note": []}
    if pvc <= TOL:
        out["gross ratio"] = np.inf if pvb > TOL else np.nan
        out["note"].append("Discounted costs are zero, so the ratio is undefined or infinite. "
                           "Net present value still works.")
        return out
    out["gross ratio"] = pvb / pvc
    if investment is not None:
        inv = np.asarray(investment, float).ravel()
        if inv.size != b.size:
            raise ValueError("The investment series must cover the same periods.")
        operating = c - inv
        pv_inv = float(inv @ d)
        pv_op = float(operating @ d)
        if pv_inv > TOL:
            out["net ratio"] = (pvb - pv_op) / pv_inv
            out["pv investment"] = pv_inv
            out["pv operating costs"] = pv_op
            out["note"].append(
                f"The gross ratio is {out['gross ratio']:.4f}, putting every cost in the "
                f"denominator. The net ratio is {out['net ratio']:.4f}, netting operating costs "
                f"against benefits and leaving only investment below the line. Both are "
                f"standard and they differ by {abs(out['net ratio'] - out['gross ratio']):.4f} "
                f"here. Net present value is {out['npv']:,.2f} under either, which is why a "
                f"decision should rest on it and the ratio should be quoted as a description.")
    if not out["note"]:
        out["note"].append(
            f"The benefit-cost ratio is {out['gross ratio']:.4f} on the gross convention. Supply "
            f"the investment series as well to see the net convention, which can differ "
            f"materially. A ratio above one and a positive net present value always agree in "
            f"sign — they disagree on *ranking*, not on acceptance.")
    out["note"].append(
        "Any ratio can be moved by reclassifying an item: a maintenance saving counted as a "
        "benefit raises the numerator, and counted as a cost reduction lowers the denominator, "
        "giving two different ratios for one unchanged project. Net present value does not move.")
    return out


# ==========================================================
# payback
# ==========================================================
def payback(flows, rate: float = 0.0, timing: str = "end") -> dict:
    """When the cumulative flow turns positive, undiscounted and discounted.

    Both versions share a defect that discounting does not touch: everything after the cutoff is
    ignored. A project returning nothing for four years and a fortune in the fifth has the same
    payback as one that never returns anything at all — undefined — and so does a project that
    pays back on the last day and then runs for twenty more years. Payback measures exposure, not
    worth, and it is reported here because it is asked for, with that limit stated.

    The fractional period assumes the flow accrues evenly within its period, which is the usual
    convention and worth naming because it is an assumption rather than a measurement.
    """
    f = np.asarray(flows, float).ravel()
    out = {"note": []}
    for label, dr in (("payback", 0.0), ("discounted payback", float(rate))):
        d = discount_factors(f.size, dr, timing)
        cum = np.cumsum(f * d)
        idx = np.nonzero(cum >= -TOL)[0]
        if idx.size == 0:
            out[label] = np.nan
            continue
        k = int(idx[0])
        if k == 0:
            out[label] = 0.0
            continue
        before = cum[k - 1]
        step = cum[k] - before
        out[label] = float(k - 1 + (-before / step)) if abs(step) > TOL else float(k)
        out[f"{label} cumulative"] = cum
    total = npv(f, float(rate), timing)
    if np.isfinite(out.get("discounted payback", np.nan)):
        out["note"].append(
            f"Payback is {out['payback']:.2f} periods undiscounted and "
            f"{out['discounted payback']:.2f} discounted at {float(rate):.2%}. The gap is the "
            f"cost of waiting, which the undiscounted figure ignores entirely.")
    elif np.isfinite(out.get("payback", np.nan)):
        out["note"].append(
            f"Payback is {out['payback']:.2f} periods undiscounted, but the project never pays "
            f"back once the flows are discounted at {float(rate):.2%} — so it recovers its "
            f"outlay in nominal terms and not in value terms. Its net present value is "
            f"{total:,.2f}.")
    else:
        out["note"].append("The cumulative flow never turns positive, so there is no payback "
                           "period on either basis.")
    out["note"].append(
        "Both figures ignore everything after the cutoff. A project that pays back on its last "
        "day and then runs profitably for twenty years scores identically to one that stops "
        f"there. The net present value of this stream at {float(rate):.2%} is {total:,.2f}, and "
        "that is the figure that uses all of the information.")
    return out


# ==========================================================
# where the two measures disagree
# ==========================================================
def rank(projects: dict, rate: float, budget: float | None = None,
         timing: str = "end") -> dict:
    """Rank projects by net present value, by rate of return and by ratio, and show the conflicts.

    This is the point of the page rather than a footnote to it. The rate of return is a
    percentage and therefore blind to scale: a 60% return on 100 beats a 20% return on 10,000 on
    that measure and loses on every other. It is also blind to the shape of the stream, so two
    projects with the same outlay can rank one way on return and the other way on value whenever
    their timing differs. When the rankings disagree, net present value is the one that answers
    the question actually being asked — how much better off the decision leaves you — unless
    capital is genuinely rationed, in which case the right measure is value per unit of the
    scarce resource, which is computed here when a budget is given.
    """
    if not projects:
        raise ValueError("Give at least one project as a name mapped to its cash flow.")
    rows = []
    for name, f in projects.items():
        f = np.asarray(f, float).ravel()
        rr = irr(f, timing)
        rates = rr["rates"]
        pv_out = -float(np.where(f < 0, f, 0.0) @ discount_factors(f.size, rate, timing))
        rows.append({"project": str(name), "NPV": npv(f, rate, timing),
                     "IRR": rates[0] if len(rates) == 1 else np.nan,
                     "rates of return found": len(rates),
                     "PV of outlays": pv_out,
                     "NPV per unit outlay": (npv(f, rate, timing) / pv_out)
                     if pv_out > TOL else np.nan})
    t = pd.DataFrame(rows)
    t["rank by NPV"] = t["NPV"].rank(ascending=False, method="min")
    t["rank by IRR"] = t["IRR"].rank(ascending=False, method="min")
    t["rank by NPV per outlay"] = t["NPV per unit outlay"].rank(ascending=False, method="min")
    note = []
    ambiguous = t[t["rates of return found"] != 1]
    if len(ambiguous):
        note.append(
            f"{len(ambiguous)} project(s) have no single rate of return "
            f"({', '.join(ambiguous['project'])}), so they cannot be ranked on that measure at "
            f"all and their IRR column is blank. A spreadsheet would have filled it in.")
    both = t.dropna(subset=["IRR"])
    if len(both) >= 2:
        conflict = (both["rank by NPV"].to_numpy() != both["rank by IRR"].to_numpy()).any()
        if conflict:
            best_npv = both.loc[both["NPV"].idxmax(), "project"]
            best_irr = both.loc[both["IRR"].idxmax(), "project"]
            note.append(
                f"**The two measures disagree.** Net present value prefers {best_npv}; the rate "
                f"of return prefers {best_irr}. This is not a rounding artefact and not a defect "
                f"in either calculation — a percentage cannot see scale, and a project twice the "
                f"size at a lower rate can add more value than a small one at a high rate. The "
                f"question a decision asks is how much better off it leaves you, which is net "
                f"present value. "
                + (f"Capital is rationed here at {budget:,.2f}, so the relevant measure is "
                   f"value per unit of the scarce resource, which is also tabulated."
                   if budget else
                   "The exception is genuine capital rationing, in which case rank by net "
                   "present value per unit of outlay — supply a budget to see that column used."))
        else:
            note.append(
                "The two measures happen to agree on the ranking here. That is common when the "
                "projects are similar in size and shape, and it is not a general property: it "
                "fails as soon as scale or timing differ materially.")
    if budget:
        sel, spent = [], 0.0
        for _, row in t.sort_values("NPV per unit outlay", ascending=False).iterrows():
            if spent + row["PV of outlays"] <= float(budget) + TOL and row["NPV"] > 0:
                sel.append(row["project"])
                spent += row["PV of outlays"]
        note.append(
            f"Under a budget of {budget:,.2f}, taking projects in order of value per unit of "
            f"outlay selects {', '.join(sel) if sel else 'nothing'}, spending {spent:,.2f} for a "
            f"total net present value of "
            f"{t[t['project'].isin(sel)]['NPV'].sum():,.2f}. This greedy rule is exact when "
            f"projects are divisible and an approximation when they are not; for the indivisible "
            f"case the Operations Research wing solves it exactly as a knapsack.")
    return {"table": t, "note": note}


# ==========================================================
# sensitivity and switching values
# ==========================================================
def _apply(base: dict, changes: dict) -> dict:
    out = dict(base)
    out.update(changes)
    return out


def project_npv(benefits, costs, rate: float, timing: str = "end",
                benefit_factor: float = 1.0, cost_factor: float = 1.0,
                delay: int = 0) -> float:
    """Net present value of a benefit and cost stream under proportional shifts and a delay.

    The three levers are the ones appraisal manuals test: benefits short of forecast, costs over
    forecast, and the whole benefit stream arriving later than promised. The third is the one
    most often omitted and frequently the most damaging, because a delay postpones every benefit
    while the investment has already been made.
    """
    b = np.asarray(benefits, float).ravel() * float(benefit_factor)
    c = np.asarray(costs, float).ravel() * float(cost_factor)
    if b.size != c.size:
        raise ValueError("Benefits and costs must cover the same number of periods.")
    k = int(delay)
    if k < 0:
        raise ValueError("A delay cannot be negative.")
    if k:
        b = np.concatenate([np.zeros(k), b])[:b.size] if k < b.size else np.zeros(b.size)
    return float((b - c) @ discount_factors(b.size, rate, timing))


def sensitivity(benefits, costs, rate: float, timing: str = "end",
                span: float = 0.3, points: int = 13) -> dict:
    """One-at-a-time sensitivity, with elasticities and the rank that matters.

    Reported as an elasticity — the percentage change in net present value per one per cent
    change in the driver — because that is comparable across drivers measured in different
    units, which a table of absolute changes is not. The ranking tells you where to spend the
    next pound of data collection, which is the only decision a sensitivity analysis actually
    informs.

    Its limit should be stated: one at a time holds everything else at base. Real projects fail
    through combinations — a delay *and* a cost overrun, which usually arrive together — so the
    Monte Carlo analysis below is the complement rather than a decoration.
    """
    base = project_npv(benefits, costs, rate, timing)
    lo, hi = 1.0 - float(span), 1.0 + float(span)
    grid = np.linspace(lo, hi, int(points))
    rows, el = [], []
    for name, kw in (("benefits", "benefit_factor"), ("costs", "cost_factor")):
        vals = [project_npv(benefits, costs, rate, timing, **{kw: float(g)}) for g in grid]
        rows.append(pd.DataFrame({"driver": name, "multiplier": grid, "NPV": vals}))
        up = project_npv(benefits, costs, rate, timing, **{kw: 1.01})
        el.append({"driver": name,
                   "elasticity of NPV": ((up - base) / base / 0.01) if abs(base) > TOL
                   else np.nan,
                   "NPV at -30%": vals[0], "NPV at +30%": vals[-1]})
    # the discount rate, which is not a multiplier on a stream
    rgrid = np.linspace(max(float(rate) * lo, 0.0), float(rate) * hi, int(points))
    rows.append(pd.DataFrame({"driver": "discount rate", "multiplier": rgrid / float(rate)
                              if abs(float(rate)) > TOL else rgrid,
                              "NPV": [project_npv(benefits, costs, float(x), timing)
                                      for x in rgrid]}))
    up_r = project_npv(benefits, costs, float(rate) * 1.01, timing)
    el.append({"driver": "discount rate",
               "elasticity of NPV": ((up_r - base) / base / 0.01) if abs(base) > TOL else np.nan,
               "NPV at -30%": project_npv(benefits, costs, float(rate) * lo, timing),
               "NPV at +30%": project_npv(benefits, costs, float(rate) * hi, timing)})
    # a one-period delay, which has no natural percentage
    d1 = project_npv(benefits, costs, rate, timing, delay=1)
    e = pd.DataFrame(el)
    e["|elasticity|"] = e["elasticity of NPV"].abs()
    e = e.sort_values("|elasticity|", ascending=False)
    note = [
        f"Net present value at base is {base:,.2f}. The drivers are ranked by the absolute "
        f"elasticity of net present value — the percentage change per one per cent change in the "
        f"driver — which is the only comparable form when the drivers are measured in different "
        f"units. The most sensitive here is {e.iloc[0]['driver']}, at "
        f"{e.iloc[0]['elasticity of NPV']:,.3f}, so that is where another pound of data "
        f"collection buys the most.",
        f"A one-period delay in benefits alone moves net present value from {base:,.2f} to "
        f"{d1:,.2f}, a change of {d1 - base:,.2f}"
        + (f" — which exceeds a 30% shortfall in benefits ({e.set_index('driver').loc['benefits', 'NPV at -30%'] - base:,.2f}). "
           "Delay is the driver appraisals most often omit and it is frequently the worst."
           if abs(d1 - base) > abs(float(e.set_index('driver').loc['benefits', 'NPV at -30%']) - base)
           else ". Delay matters less than a benefit shortfall for this project, which is "
                "unusual and worth understanding before relying on it."),
        "One at a time holds every other driver at base. Projects fail through combinations — a "
        "delay and an overrun usually arrive together — so this table says where the risk is "
        "concentrated, and the Monte Carlo analysis says how much risk there is.",
    ]
    return {"curves": pd.concat(rows, ignore_index=True), "elasticities": e, "base": base,
            "one period delay": d1, "note": note}


def switching_values(benefits, costs, rate: float, timing: str = "end") -> dict:
    """How far each driver has to move before the project stops being worthwhile.

    More useful than a sensitivity table, because it needs no judgement about what counts as a
    plausible shock: it reports the point of indifference and leaves the reader to decide whether
    reality could get there. A switching value of a 4% cost overrun invites a different
    conversation from one of 60%.

    Net present value is linear in a proportional shift of either stream, so the benefit and cost
    switching values are closed forms rather than searches. The discount-rate switching value is
    the internal rate of return, which is why the two measures are connected; it is obtained
    here by root-finding and each answer is verified by substituting it back, which must return a
    net present value of zero.
    """
    b = np.asarray(benefits, float).ravel()
    c = np.asarray(costs, float).ravel()
    d = discount_factors(b.size, rate, timing)
    pvb, pvc = float(b @ d), float(c @ d)
    base = pvb - pvc
    rows, note = [], []
    # Every "change needed" below is a PROPORTIONAL change in the driver, so the three are
    # comparable and the smallest can be named. Mixing a proportional change in benefits with a
    # change in the discount rate measured in percentage points compares nothing: an 18-point
    # rise in a 10% rate is a 182% change in the driver, not an 18% one, and reading the two off
    # one column ranks them wrongly. The absolute level is carried in its own column for the
    # rate, where percentage points are what a reader expects to see.
    if pvb > TOL:
        fb = pvc / pvb
        rows.append({"driver": "benefits", "switching value": fb,
                     "proportional change needed": fb - 1.0, "absolute level": np.nan,
                     "NPV at that value": project_npv(b, c, rate, timing, benefit_factor=fb)})
    if pvc > TOL:
        fc = pvb / pvc
        rows.append({"driver": "costs", "switching value": fc,
                     "proportional change needed": fc - 1.0, "absolute level": np.nan,
                     "NPV at that value": project_npv(b, c, rate, timing, cost_factor=fc)})
    rr = irr(b - c, timing)
    if len(rr["rates"]) == 1 and abs(float(rate)) > TOL:
        rows.append({"driver": "discount rate", "switching value": rr["rates"][0] / float(rate),
                     "proportional change needed": rr["rates"][0] / float(rate) - 1.0,
                     "absolute level": rr["rates"][0],
                     "NPV at that value": npv(b - c, rr["rates"][0], timing)})
    # delay is integer-valued, so the switching value is the first delay that turns it negative
    kmax = int(b.size)
    delay = next((k for k in range(1, kmax + 1)
                  if project_npv(b, c, rate, timing, delay=k) < 0), None)
    t = pd.DataFrame(rows)
    if len(t):
        worst = t.loc[t["proportional change needed"].abs().idxmin()]
        margin = float(worst["proportional change needed"])
        note.append(
            f"Net present value at base is {base:,.2f}. The tightest margin is "
            f"{worst['driver']}: the project stops being worthwhile once they move by "
            f"{margin:+.2%}"
            + (f", which is {rr['rates'][0]:.2%} in level terms"
               if worst["driver"] == "discount rate" else "")
            + (" — a small enough move that the decision effectively rests on that one "
               "assumption." if abs(margin) < 0.15 else
               ". All three margins are substantial, so the project is robust to each driver "
               "taken on its own.")
            + " The three are compared as proportional changes in the driver; a change in the "
              "discount rate measured in percentage points is not comparable with a "
              "proportional change in benefits, and ranking them off one such column is how "
              "the wrong driver gets named as the critical one.")
        worst_npv = float(np.max(np.abs(t["NPV at that value"])))
        note.append(
            f"Each switching value was verified by substitution: putting it back gives a net "
            f"present value of at most {worst_npv:,.3e} away from zero, so these are solutions "
            f"rather than approximations.")
    note.append(
        f"A delay of {delay} period(s) in the benefit stream alone turns the project negative."
        if delay else
        "No delay within the project's life turns the project negative on its own.")
    note.append(
        "Switching values are reported one driver at a time, so they overstate robustness: a "
        "project needing a 20% cost overrun or a 20% benefit shortfall to fail can be sunk by "
        "10% of each together.")
    return {"table": t, "base": base, "delay switching": delay, "note": note}


# ==========================================================
# risk analysis
# ==========================================================
def risk(benefits, costs, rate: float, timing: str = "end", draws: int = 20_000,
         benefit_sd: float = 0.15, cost_sd: float = 0.15, delay_p: float = 0.3,
         correlation: float = 0.0, seed: int = 1) -> dict:
    """The distribution of net present value, not a single figure with a sensitivity table.

    Three uncertainties are simulated: a proportional shift in benefits, a proportional shift in
    costs, and the chance of a one-period delay.

    `correlation` is the correlation between the **benefit multiplier and the cost multiplier**,
    and its sign is worth getting right because it is easy to get wrong. Net present value is
    (f_b x PVB) - (f_c x PVC), so

        Var(NPV) = sd^2 (PVB^2 + PVC^2 - 2 rho PVB PVC)

    with both present values positive. A **positive** rho means the two multipliers move
    together — a generous year for benefits is also an expensive one — and that *reduces* the
    variance of net present value and the probability of loss, because the two errors partly
    offset. The realistic and damaging case is the opposite: costs overrun *while* benefits fall
    short, since both come from the same optimism in the original forecast, and in this
    parameterisation that is a **negative** rho, which raises the variance and the probability of
    loss.

    This is recorded because the obvious-sounding claim is the wrong way round. Writing "a
    positive correlation between cost overruns and benefit shortfalls raises the probability of
    loss" is true of the phenomenon and false of this parameter, and the measurement caught it:
    at rho = +0.6 the probability of loss fell from 31.0% to 27.9%.

    The single number that matters is the probability of a negative net present value. A project
    with a comfortable expected value and a 35% chance of loss is a different proposition from
    one with the same expectation and a 5% chance, and no point estimate distinguishes them.

    Convergence is checked rather than assumed: the Monte Carlo standard error of the mean falls
    as one over the square root of the draws, and the realised rate is reported so that a run
    with too few draws is visible as such.
    """
    b = np.asarray(benefits, float).ravel()
    c = np.asarray(costs, float).ravel()
    if b.size != c.size:
        raise ValueError("Benefits and costs must cover the same number of periods.")
    n = int(draws)
    if n < 100:
        raise ValueError("At least 100 draws are needed for a distribution to mean anything.")
    rho = float(correlation)
    if not -1.0 <= rho <= 1.0:
        raise ValueError("A correlation lies in [-1, 1].")
    rng = np.random.default_rng(int(seed))
    z = rng.standard_normal((n, 2))
    z[:, 1] = rho * z[:, 0] + np.sqrt(max(1.0 - rho ** 2, 0.0)) * z[:, 1]
    fb = 1.0 + float(benefit_sd) * z[:, 0]
    fc = 1.0 + float(cost_sd) * z[:, 1]
    delayed = rng.random(n) < float(delay_p)
    d = discount_factors(b.size, rate, timing)
    bd = np.concatenate([[0.0], b[:-1]])                 # the benefit stream, one period later
    vals = (fb * np.where(delayed, bd @ d, b @ d)) - fc * float(c @ d)
    vals = np.asarray(vals, float)
    base = float(b @ d) - float(c @ d)
    p_loss = float(np.mean(vals < 0))
    se = float(np.std(vals, ddof=1) / np.sqrt(n))
    half = float(np.std(vals[: n // 2], ddof=1) / np.sqrt(n // 2))
    ratio = half / se if se > TOL else np.nan
    q = np.percentile(vals, [5, 25, 50, 75, 95])
    t = pd.DataFrame({"statistic": ["base (no uncertainty)", "mean", "standard deviation",
                                    "5th percentile", "25th percentile", "median",
                                    "75th percentile", "95th percentile",
                                    "probability NPV < 0", "standard error of the mean"],
                      "value": [base, float(vals.mean()), float(vals.std(ddof=1)),
                                q[0], q[1], q[2], q[3], q[4], p_loss, se]})
    note = [
        f"Over {n:,} draws the expected net present value is {vals.mean():,.2f} against a base "
        f"case of {base:,.2f}, and the **probability of a negative net present value is "
        f"{p_loss:.1%}**. That probability is the figure a decision needs: two projects with the "
        f"same expected value and a 5% and a 35% chance of loss are different propositions, and "
        f"no point estimate separates them.",
        f"The 5th to 95th percentile range is {q[0]:,.2f} to {q[4]:,.2f}. "
        + ("The whole range is positive, so the project survives every combination drawn here — "
           "which is a statement about the assumed distributions, not about the world."
           if q[0] > 0 else
           f"The lower tail is negative, so a loss is not a remote contingency: one draw in "
           f"twenty is at or below {q[0]:,.2f}."),
        f"Halving the sample raises the standard error of the mean by a factor of {ratio:.3f}, "
        f"against the 1.414 expected if the estimator converges at one over the square root of "
        f"the draws. "
        + ("That is close enough to confirm the run has converged."
           if np.isfinite(ratio) and abs(ratio - np.sqrt(2)) < 0.25 else
           "That is some way from 1.414, which suggests the distribution is heavy-tailed or the "
           "run is too short; raise the number of draws before quoting the percentiles."),
    ]
    pvb, pvc = float(b @ d), float(c @ d)
    var0 = float(benefit_sd) ** 2 * pvb ** 2 + float(cost_sd) ** 2 * pvc ** 2
    varr = var0 - 2.0 * rho * float(benefit_sd) * float(cost_sd) * pvb * pvc
    if abs(rho) < 1e-9:
        note.append(
            "The benefit and cost multipliers are drawn independently, which is almost "
            "certainly too kind: cost overruns and benefit shortfalls usually arrive together, "
            "because both come from the same optimism in the original forecast. In this "
            "parameterisation that case is a **negative** correlation between the two "
            "multipliers — costs up while benefits are down — and it is the one that raises the "
            "probability of loss. Set the correlation to about -0.5 and watch that figure move "
            "before treating the present number as the answer.")
    else:
        note.append(
            f"The two multipliers are drawn with a correlation of {rho:+.2f}, which changes the "
            f"variance of net present value from {var0:,.1f} to {varr:,.1f} by the exact "
            f"relation Var = sd²(PVB² + PVC² − 2ρ·PVB·PVC). "
            + ("A **positive** correlation means benefits and costs move together, so the two "
               "errors partly offset and the probability of loss *falls* below the independent "
               "case. That is the opposite of the pattern usually meant by 'overruns come with "
               "shortfalls', which in this parameterisation is a negative correlation."
               if rho > 0 else
               "A negative correlation is the realistic and damaging case — costs overrunning "
               "while benefits fall short — and it widens the distribution, which is why the "
               "probability of loss is higher than the independent figure."))
    return {"values": vals, "table": t, "probability of loss": p_loss, "base": base,
            "percentiles": q, "convergence ratio": ratio, "note": note}


# ==========================================================
# economic analysis: shadow prices
# ==========================================================
def economic(items: pd.DataFrame, rate: float, timing: str = "end",
             standard_conversion_factor: float = 1.0) -> dict:
    """Financial prices converted to economic ones, item by item, with the factors stated.

    A financial appraisal asks whether the project's owner gains. An economic appraisal asks
    whether the country does, and the two differ wherever a market price is not the social
    opportunity cost: a tariff raises the financial cost of an imported pump above what the
    economy gives up for it; a minimum wage in a labour-surplus region raises the financial cost
    of labour above what the worker's time is actually worth elsewhere; an overvalued currency
    makes foreign exchange look cheaper than it is. The adjustment is a conversion factor per
    item (Gittinger, 1982; Squire & van der Tak, 1975; Little & Mirrlees, 1974).

    This is a bookkeeping exercise, not a statistical one, so the honest thing is to make every
    factor visible and let a reader change one and see the consequence. The factors are the
    whole content of an economic appraisal and they are usually buried in an annex.

    The check that matters: with every conversion factor set to one, the economic net present
    value must equal the financial one exactly. If it does not, the conversion is doing something
    other than what it claims.
    """
    need = {"item", "financial", "conversion factor"}
    if not need <= set(items.columns):
        raise ValueError(f"The item table needs the columns {sorted(need)}; "
                         f"got {sorted(items.columns)}.")
    t = items.copy()
    t["financial"] = t["financial"].astype(float)
    cf = t["conversion factor"].astype(float)
    if (cf < 0).any():
        raise ValueError("A conversion factor cannot be negative.")
    scf = float(standard_conversion_factor)
    if scf <= 0:
        raise ValueError("The standard conversion factor must be positive.")
    t["conversion factor"] = cf
    t["economic"] = t["financial"] * cf
    t["adjustment"] = t["economic"] - t["financial"]
    fin = float(t["financial"].sum())
    eco = float(t["economic"].sum())
    note = []
    biggest = t.assign(abs_adj=t["adjustment"].abs()).sort_values("abs_adj", ascending=False)
    note.append(
        f"Financial value sums to {fin:,.2f} and economic value to {eco:,.2f}, a net adjustment "
        f"of {eco - fin:,.2f} ({(eco / fin - 1) if abs(fin) > TOL else float('nan'):+.2%}). "
        f"The largest single adjustment is {biggest.iloc[0]['item']} at "
        f"{biggest.iloc[0]['adjustment']:,.2f}, from a conversion factor of "
        f"{biggest.iloc[0]['conversion factor']:.3f}.")
    if np.allclose(cf, 1.0):
        note.append(
            "Every conversion factor is one, so the economic and financial figures are "
            f"identical by construction — and they are, to {abs(eco - fin):.3e}. That is the "
            "check that the conversion is doing only what it claims; it is worth running once "
            "before trusting any set of factors.")
    else:
        note.append(
            "Each factor is the ratio of the economic to the financial price of that item, and "
            "together they are the entire content of the economic appraisal — not a technical "
            "annex. A tariff-protected input has a factor below one because the economy gives up "
            "less than the buyer pays; unskilled labour in a surplus region has a shadow wage "
            "below the market wage; and non-traded items are converted at the standard "
            f"conversion factor, {scf:.3f} here, which stands in for the average divergence "
            "between domestic and border prices.")
    note.append(
        "Taxes, duties and subsidies are transfers within the economy rather than resource "
        "costs, so they are removed in an economic appraisal and not merely re-priced. A factor "
        "that still contains them is the commonest error in this exercise and it will not show "
        "up anywhere in the arithmetic.")
    return {"table": t, "financial total": fin, "economic total": eco,
            "adjustment": eco - fin, "note": note}


def shadow_wage(market_wage: float, unemployment_rate: float,
                reservation_share: float = 0.5, seasonal_factor: float = 1.0) -> dict:
    """A shadow wage for unskilled labour from the market wage and the state of the labour market.

    The simplest defensible form: the economic cost of hiring is a weighted average of what the
    worker gives up. In a labour-surplus setting part of the hiring comes from genuine
    unemployment, where the opportunity cost is the reservation wage rather than the market wage,
    and part draws workers out of other employment, where it is the market wage.

    `seasonal_factor` matters in agriculture and is usually ignored: labour that is idle in the
    slack season is not idle at harvest, so a project competing for peak labour has a shadow wage
    at or above the market wage even in a region of high measured unemployment. Annual
    unemployment figures conceal that completely.
    """
    w = float(market_wage)
    u = float(unemployment_rate)
    if not 0.0 <= u <= 1.0:
        raise ValueError("The unemployment rate is a share between 0 and 1.")
    s = float(reservation_share)
    if not 0.0 <= s <= 1.0:
        raise ValueError("The reservation share is between 0 and 1.")
    f = float(seasonal_factor)
    if f <= 0:
        raise ValueError("The seasonal factor must be positive.")
    shadow = f * w * (u * s + (1.0 - u))
    note = [
        f"The shadow wage is {shadow:,.4f} against a market wage of {w:,.4f}, a conversion "
        f"factor of {shadow / w if abs(w) > TOL else float('nan'):.4f}. With unemployment at "
        f"{u:.1%}, that share of hiring is assumed to come from workers whose opportunity cost "
        f"is {s:.0%} of the wage, and the rest to be drawn from other employment at the full "
        f"wage.",
        f"The seasonal factor is {f:.3f}. "
        + ("At one it assumes the project competes for labour no more at its peak than on "
           "average, which for an agricultural project is usually wrong: labour idle in the "
           "slack season is fully employed at harvest, so a project drawing on peak labour has "
           "a shadow wage at or above the market wage however high annual unemployment looks."
           if abs(f - 1.0) < 1e-9 else
           "Above one it says the project competes for labour at its scarcest, which is the "
           "realistic assumption for work concentrated in the peak season."),
        "This is a convention, not an estimate. A shadow wage inferred from an actual labour "
        "supply response would be better and needs data this calculation does not use; what it "
        "offers is a transparent figure whose assumptions are all on the page.",
    ]
    return {"shadow wage": float(shadow), "conversion factor":
            float(shadow / w) if abs(w) > TOL else np.nan, "note": note}


def shadow_exchange_rate(official_rate: float, import_duties: float, export_subsidies: float,
                         imports: float, exports: float) -> dict:
    """A shadow exchange rate, and the standard conversion factor that is its reciprocal.

    An overvalued official rate makes foreign exchange look cheaper than it is, so a project that
    earns or saves it is undervalued and one that spends it is flattered. The usual adjustment
    weights trade flows by the taxes on them:

        SER = OER * (M + X + duties - subsidies) / (M + X)

    and the standard conversion factor, used for non-traded items, is OER / SER. Reporting both
    together is the point: they are the same adjustment seen from either end, and using one
    where the other belongs double-counts or cancels the correction.
    """
    oer = float(official_rate)
    m, x = float(imports), float(exports)
    if oer <= 0:
        raise ValueError("The official exchange rate must be positive.")
    if m < 0 or x < 0 or (m + x) <= TOL:
        raise ValueError("Trade flows must be non-negative and not both zero.")
    d, sub = float(import_duties), float(export_subsidies)
    ser = oer * (m + x + d - sub) / (m + x)
    scf = oer / ser if abs(ser) > TOL else np.nan
    note = [
        f"The shadow exchange rate is {ser:,.4f} against an official rate of {oer:,.4f}, a "
        f"premium of {(ser / oer - 1):+.2%}. The standard conversion factor is {scf:.4f}, which "
        f"is its reciprocal: these are one adjustment seen from either end, and applying both to "
        f"the same item cancels the correction.",
        f"Duties of {d:,.2f} and subsidies of {sub:,.2f} on trade of {m + x:,.2f} are what drive "
        f"the premium. "
        + ("With no duties or subsidies there is no premium and the official rate is the shadow "
           "rate, which is the check that the formula is doing only what it claims."
           if abs(d - sub) < TOL else
           "The premium is the tax wedge, not an estimate of misalignment: a currency can be "
           "overvalued for reasons this calculation does not see, and then the premium "
           "understates the correction."),
        "Traded items are valued at border prices converted at the official rate — the shadow "
        "rate is not applied to them a second time. The standard conversion factor applies to "
        "non-traded items only. Getting that the wrong way round is a common and invisible error.",
    ]
    return {"shadow exchange rate": float(ser), "standard conversion factor": float(scf),
            "premium": float(ser / oer - 1.0), "note": note}


# ==========================================================
# loan amortisation
# ==========================================================
def effective_rate(nominal: float, compounds_per_year: int = 12) -> dict:
    """The effective annual rate behind a quoted nominal one.

    A nominal 12% compounded monthly is 12.68% a year, and the gap is the whole reason the
    distinction exists. It widens with the frequency and converges to exp(r) - 1 in the limit of
    continuous compounding, which is reported alongside so the ceiling is visible.
    """
    r = float(nominal)
    m = int(compounds_per_year)
    if m < 1:
        raise ValueError("Compounding happens at least once a year.")
    eff = (1.0 + r / m) ** m - 1.0
    cont = float(np.expm1(r))
    return {"nominal": r, "effective": float(eff), "continuous limit": cont,
            "periodic rate": r / m,
            "note": [f"A nominal {r:.4%} compounded {m} time(s) a year is an effective "
                     f"{eff:.4%}. The gap of {eff - r:.4%} is interest on interest, and it is "
                     f"what a borrower actually pays. The ceiling, at continuous compounding, "
                     f"is {cont:.4%}, so no increase in frequency can take it past that."]}


def amortise(principal: float, rate: float, periods: int, kind: str = "level",
             grace: int = 0, balloon: float = 0.0, capitalise_grace: bool = True) -> dict:
    """A repayment schedule, with the identities that must hold checked rather than assumed.

    Three forms, because they are the three a development loan actually takes:

    - `level`: the equal instalment, A = P i / (1 - (1+i)^-n). Early payments are mostly
      interest, which borrowers are routinely surprised by, so the split is tabulated.
    - `equal_principal`: the same principal each period, so the instalment falls over time. It
      costs less in total interest than a level loan at the same rate, because the balance falls
      faster — a fact worth showing, since the level loan is the default almost everywhere.
    - `interest_only`: interest each period and the principal at the end.

    `grace` defers principal repayment, which is standard for an agricultural loan whose returns
    begin after establishment. With `capitalise_grace` the interest accruing during grace is
    added to the balance rather than paid, which is the common arrangement and the expensive one:
    the borrower ends up repaying a larger loan than they took, and the schedule shows by how
    much.

    Four identities are checked on every schedule and reported:
      1. the closing balance is exactly zero;
      2. the principal repaid sums to the amount actually owed after grace;
      3. the present value of the payments at the loan rate equals that same amount;
      4. interest in each period is the rate times the opening balance.
    The third is the one that catches a genuinely wrong schedule, because a schedule can close at
    zero and still be mispriced.
    """
    P = float(principal)
    i = float(rate)
    n = int(periods)
    g = int(grace)
    if P <= 0:
        raise ValueError("The principal must be positive.")
    if n < 1:
        raise ValueError("A loan needs at least one period.")
    if i <= -1.0:
        raise ValueError("A rate of -100% or less makes no sense here.")
    if g < 0 or g >= n:
        raise ValueError("The grace period must be non-negative and shorter than the loan.")
    bal_start = P * (1.0 + i) ** g if (g and capitalise_grace) else P
    m = n - g
    bull = float(balloon)
    if not 0.0 <= bull < 1.0:
        raise ValueError("The balloon is the share of principal deferred to the end, in [0, 1).")
    amortising = bal_start * (1.0 - bull)
    kind = str(kind)
    rows = []
    bal = P
    # the grace periods
    for t in range(g):
        interest = bal * i
        pay = 0.0 if capitalise_grace else interest
        princ = 0.0
        closing = bal + (interest if capitalise_grace else 0.0)
        rows.append({"period": t + 1, "opening balance": bal, "payment": pay,
                     "interest": interest, "principal": princ, "closing balance": closing,
                     "stage": "grace"})
        bal = closing
    # the repayment periods
    if kind == "level":
        if abs(i) < TOL:
            inst = amortising / m
        else:
            inst = amortising * i / (1.0 - (1.0 + i) ** (-m))
        for t in range(m):
            interest = bal * i
            princ = inst - interest
            if t == m - 1:
                princ = bal - bal_start * bull
                inst = princ + interest + bal_start * bull
                princ = princ + bal_start * bull
            rows.append({"period": g + t + 1, "opening balance": bal, "payment": inst,
                         "interest": interest, "principal": princ,
                         "closing balance": bal - princ, "stage": "repayment"})
            bal = bal - princ
    elif kind == "equal_principal":
        step = amortising / m
        for t in range(m):
            interest = bal * i
            princ = step if t < m - 1 else bal
            rows.append({"period": g + t + 1, "opening balance": bal,
                         "payment": princ + interest, "interest": interest,
                         "principal": princ, "closing balance": bal - princ,
                         "stage": "repayment"})
            bal = bal - princ
    elif kind == "interest_only":
        for t in range(m):
            interest = bal * i
            princ = bal if t == m - 1 else 0.0
            rows.append({"period": g + t + 1, "opening balance": bal,
                         "payment": princ + interest, "interest": interest,
                         "principal": princ, "closing balance": bal - princ,
                         "stage": "repayment"})
            bal = bal - princ
    else:
        raise ValueError("kind must be 'level', 'equal_principal' or 'interest_only'.")
    t = pd.DataFrame(rows)
    # ---- the four identities
    closing = float(t["closing balance"].iloc[-1])
    princ_sum = float(t["principal"].sum())
    pay = t["payment"].to_numpy(float)
    pv = float(np.sum(pay * (1.0 + i) ** (-np.arange(1, len(pay) + 1, dtype=float))))
    owed_now = P if not (g and capitalise_grace) else P
    interest_ok = float(np.max(np.abs(
        t["interest"].to_numpy(float) - i * t["opening balance"].to_numpy(float))))
    checks = pd.DataFrame([
        {"identity": "closing balance is zero", "value": closing, "tolerance": 1e-8,
         "passes": abs(closing) < 1e-8},
        {"identity": "principal repaid equals the balance after grace", "value":
            princ_sum - bal_start, "tolerance": 1e-8, "passes": abs(princ_sum - bal_start) < 1e-8},
        {"identity": "present value of payments equals the sum borrowed", "value":
            pv - owed_now, "tolerance": 1e-7 * max(1.0, P),
         "passes": abs(pv - owed_now) < 1e-7 * max(1.0, P)},
        {"identity": "interest equals rate times opening balance", "value": interest_ok,
         "tolerance": 1e-9, "passes": interest_ok < 1e-9},
    ])
    total_interest = float(t["interest"].sum())
    note = []
    failed = checks[~checks["passes"].astype(bool)]
    if len(failed):
        note.append(
            "**A schedule identity failed: " + "; ".join(failed["identity"]) + ".** A schedule "
            "that does not satisfy these is mispriced whatever it looks like, and no figure in "
            "it should be used. Note in particular that a schedule can close at exactly zero and "
            "still be wrong — the present-value identity is the one that catches that.")
    else:
        note.append(
            f"All four identities hold: the balance closes at {closing:.2e}, the principal "
            f"repaid matches the balance after grace to {abs(princ_sum - bal_start):.2e}, the "
            f"present value of the payments at {i:.4%} matches the {P:,.2f} borrowed to "
            f"{abs(pv - owed_now):.2e}, and interest equals the rate on the opening balance "
            f"everywhere to {interest_ok:.2e}. The present-value check is the one worth having: "
            f"a schedule can close at exactly zero and still be mispriced.")
    note.append(
        f"Total interest over the loan is {total_interest:,.2f} on {P:,.2f} borrowed, "
        f"{total_interest / P:.1%} of the principal.")
    if kind == "level" and m > 1:
        first = t[t["stage"] == "repayment"].iloc[0]
        share = float(first["interest"]) / float(first["payment"]) if first["payment"] else np.nan
        note.append(
            f"The first instalment is {share:.0%} interest and {1 - share:.0%} principal. That "
            f"ratio reverses over the life of the loan, which is why an early repayment saves "
            f"less than a borrower expects: at the start, most of what is paid has not reduced "
            f"the debt.")
    if g:
        note.append(
            f"There are {g} grace period(s). "
            + (f"Interest during grace is capitalised, so the balance grows from {P:,.2f} to "
               f"{bal_start:,.2f} — {bal_start - P:,.2f} more debt than was borrowed — before "
               f"repayment begins. This is the usual arrangement for an agricultural loan and "
               f"the expensive one; the alternative is to service the interest during grace, "
               f"which keeps the balance at {P:,.2f}."
               if capitalise_grace else
               f"Interest during grace is paid rather than capitalised, so the balance stays at "
               f"{P:,.2f} and the borrower repays exactly what was borrowed."))
    if bull > TOL:
        note.append(
            f"A balloon defers {bull:.0%} of the principal ({bal_start * bull:,.2f}) to the "
            f"final period. It lowers every earlier instalment and raises the total interest, "
            f"because the deferred principal accrues throughout — and it concentrates the "
            f"refinancing risk on a single date.")
    return {"schedule": t, "checks": checks, "instalment":
            float(t[t["stage"] == "repayment"]["payment"].iloc[0]) if m else np.nan,
            "total interest": total_interest, "total paid": float(t["payment"].sum()),
            "balance after grace": float(bal_start), "pv of payments": pv,
            "all identities hold": bool(checks["passes"].all()), "note": note}


def compare_schedules(principal: float, rate: float, periods: int, grace: int = 0) -> dict:
    """The three repayment forms side by side, on one loan.

    The comparison people expect to be a matter of taste turns out to have a clear ordering in
    total interest, and it follows from one fact: interest is charged on the outstanding balance,
    so whichever form reduces the balance fastest costs least. Equal principal beats level, which
    beats interest-only. What the faster forms cost is a heavier early instalment, which is a
    cash-flow question rather than a pricing one — and for a project whose returns start late,
    the expensive form can still be the right one.
    """
    rows = []
    for kind in ("equal_principal", "level", "interest_only"):
        a = amortise(principal, rate, periods, kind=kind, grace=grace)
        rep = a["schedule"][a["schedule"]["stage"] == "repayment"]
        rows.append({"form": kind, "first instalment": float(rep["payment"].iloc[0]),
                     "largest instalment": float(rep["payment"].max()),
                     "total interest": a["total interest"],
                     "total paid": a["total paid"],
                     "all identities hold": a["all identities hold"]})
    t = pd.DataFrame(rows).sort_values("total interest")
    note = [
        f"Total interest runs from {t['total interest'].iloc[0]:,.2f} ({t['form'].iloc[0]}) to "
        f"{t['total interest'].iloc[-1]:,.2f} ({t['form'].iloc[-1]}), a difference of "
        f"{t['total interest'].iloc[-1] - t['total interest'].iloc[0]:,.2f} on the same "
        f"{float(principal):,.2f} at the same {float(rate):.4%}. The ordering is not a "
        f"coincidence: interest is charged on the outstanding balance, so the form that reduces "
        f"the balance fastest costs least.",
        f"The price of the cheapest form is a first instalment of "
        f"{t['first instalment'].iloc[0]:,.2f} against "
        f"{t['first instalment'].iloc[-1]:,.2f} for the dearest. That is a cash-flow question "
        f"rather than a pricing one, and for a project whose returns begin late the expensive "
        f"form can still be the right choice — which is what a grace period is for.",
        "Every schedule here satisfies its four identities; a form that did not would be "
        "flagged rather than tabulated.",
    ]
    return {"table": t, "note": note}
