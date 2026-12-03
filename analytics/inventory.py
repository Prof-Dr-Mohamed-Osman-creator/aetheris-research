# ==========================================
# Aetheris Research - v2.0.1 inventory models
# ==========================================
"""How much to order and when: the EOQ family, reorder points with safety stock, and the newsvendor.

Every closed form here is checked in the tests against a brute-force search over the order quantity, which
is the honest way to know a formula was transcribed correctly. Where a model's assumptions are the thing
that matters — constant demand for EOQ, a single period for the newsvendor — the result says so, because an
inventory formula applied outside its assumptions is the commonest expensive mistake in the subject.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import optimize, stats

TOL = 1e-9


# =====================================================================  the basic lot size
@dataclass
class Lot:
    quantity: float
    cycle: float                                 # time between orders, in the same units as demand
    orders: float                                # orders per period
    holding: float
    ordering: float
    purchase: float
    shortage: float
    total: float
    extras: dict = field(default_factory=dict)
    table: pd.DataFrame = None
    curve: pd.DataFrame = None
    note: list = field(default_factory=list)


def eoq(demand: float, order_cost: float, holding_cost: float = None, unit_cost: float = 0.0,
        holding_rate: float = None, lead_time: float = 0.0, periods: float = 1.0) -> Lot:
    """The economic order quantity: Q* = √(2DS/H).

    It balances the cost of ordering often against the cost of holding what is ordered. The formula assumes
    demand is known and steady, the lead time is fixed, the whole order arrives at once and no shortage is
    allowed; where those do not hold, one of the models below is the right one.
    """
    D, S = float(demand), float(order_cost)
    H = _holding(holding_cost, holding_rate, unit_cost)
    if D <= 0 or S <= 0 or H <= 0:
        raise ValueError("Demand, the ordering cost and the holding cost must all be positive.")
    Q = float(np.sqrt(2 * D * S / H))
    n = D / Q
    hold, order = H * Q / 2, S * n
    total = hold + order + float(unit_cost) * D
    note = [f"At the optimum the holding cost ({hold:,.2f}) equals the ordering cost ({order:,.2f}); that "
            "equality is what the formula enforces, and it is the quickest way to check an answer by hand."]
    rop = float(demand) * float(lead_time) / max(float(periods), TOL) if lead_time else 0.0
    if lead_time:
        note.append(f"With a lead time of {lead_time:g} the order is placed when stock falls to "
                    f"{rop:,.2f} units.")
    return Lot(Q, Q / D * float(periods), n, hold, order, float(unit_cost) * D, 0.0, total,
               {"H": H, "S": S, "D": D, "reorder point": rop, "lead time": float(lead_time),
                "maximum stock": Q, "average stock": Q / 2},
               _lot_table([("Order quantity Q*", Q), ("Orders per period", n),
                           ("Cycle length", Q / D * float(periods)),
                           ("Average stock", Q / 2), ("Holding cost", hold), ("Ordering cost", order),
                           ("Purchase cost", float(unit_cost) * D), ("Total cost", total)]),
               cost_curve(D, S, H, Q), note)


def _holding(holding_cost, holding_rate, unit_cost) -> float:
    """The holding cost per unit per period, given either directly or as a rate on the unit cost."""
    if holding_cost is not None:
        return float(holding_cost)
    if holding_rate is None or unit_cost is None:
        raise ValueError("Give a holding cost per unit, or a holding rate together with the unit cost.")
    return float(holding_rate) * float(unit_cost)


def _lot_table(rows) -> pd.DataFrame:
    return pd.DataFrame({"Quantity": [r[0] for r in rows], "Value": [float(r[1]) for r in rows]})


def cost_curve(D: float, S: float, H: float, Q: float, span: float = 2.5, points: int = 120,
               shortage: float = None, production: float = None) -> pd.DataFrame:
    """Total cost against order quantity, for the chart that shows how flat the optimum is."""
    qs = np.linspace(max(Q / span, 1e-6), Q * span, int(points))
    if production is not None and production > D:
        # stock peaks at Q(1 − D/P) rather than Q, so the average holding falls by the same factor
        hold = H * qs * (1 - D / production) / 2
        short = np.zeros_like(qs)
    elif shortage is not None and shortage > 0:
        # with Imax = Q·B/(H+B) and Smax = Q·H/(H+B): holding is H·Imax²/2Q and shortage B·Smax²/2Q
        B = float(shortage)
        hold = H * B ** 2 * qs / (2 * (H + B) ** 2)
        short = B * H ** 2 * qs / (2 * (H + B) ** 2)
    else:
        hold = H * qs / 2
        short = np.zeros_like(qs)
    order = S * D / qs
    return pd.DataFrame({"Q": qs, "holding": hold, "ordering": order, "shortage": short,
                         "total": hold + order + short})


def sensitivity(demand: float, order_cost: float, holding_cost: float, used: float) -> dict:
    """What it costs to order the wrong quantity.

    The EOQ cost curve is famously flat: ordering half or double the optimum raises the relevant cost by
    only a quarter, because the ratio is ½(Q/Q* + Q*/Q). This is the single most useful practical fact
    about the model — it means a rounded, convenient order size is almost always good enough.
    """
    Q = float(np.sqrt(2 * demand * order_cost / holding_cost))
    r = float(used) / Q
    penalty = 0.5 * (r + 1 / r)
    rows = []
    for mult in (0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0):
        rr = mult
        rows.append({"Q / Q*": rr, "Q": Q * rr,
                     "relevant cost": (holding_cost * Q * rr / 2 + order_cost * demand / (Q * rr)),
                     "× the minimum": 0.5 * (rr + 1 / rr)})
    return {"Q*": Q, "ratio": r, "cost ratio": penalty,
            "extra cost %": 100 * (penalty - 1), "table": pd.DataFrame(rows),
            "note": [f"Ordering {used:,.0f} instead of {Q:,.2f} — a ratio of {r:.3f} — raises the holding "
                     f"and ordering cost by {100 * (penalty - 1):.2f}%. The curve is flat near the "
                     "optimum, so a convenient round number usually costs very little."]}


def epq(demand: float, setup_cost: float, holding_cost: float, production_rate: float,
        unit_cost: float = 0.0, periods: float = 1.0) -> Lot:
    """The economic production quantity, for a batch that is made while it is being used.

    Because stock builds at (P − D) rather than arriving all at once, the average holding is lower and the
    batch is larger than the EOQ by the factor 1/√(1 − D/P).
    """
    D, S, H, P = float(demand), float(setup_cost), float(holding_cost), float(production_rate)
    if P <= D:
        raise ValueError(f"The production rate ({P:g}) must exceed demand ({D:g}), or the backlog grows "
                         "without limit.")
    k = 1 - D / P
    Q = float(np.sqrt(2 * D * S / (H * k)))
    n = D / Q
    imax = Q * k
    hold, order = H * imax / 2, S * n
    total = hold + order + float(unit_cost) * D
    return Lot(Q, Q / D * periods, n, hold, order, float(unit_cost) * D, 0.0, total,
               {"maximum stock": imax, "average stock": imax / 2, "run length": Q / P * periods,
                "uptime fraction": D / P, "H": H, "S": S, "D": D, "P": P},
               _lot_table([("Production quantity Q*", Q), ("Runs per period", n),
                           ("Run length", Q / P * periods), ("Maximum stock", imax),
                           ("Average stock", imax / 2), ("Holding cost", hold),
                           ("Setup cost", order), ("Total cost", total)]),
               cost_curve(D, S, H, Q, production=P),
               [f"Stock peaks at {imax:,.2f} rather than {Q:,.2f}, because {100 * D / P:.1f}% of each batch "
                "is consumed while it is still being made. That is why the batch is larger than the EOQ "
                f"would be ({np.sqrt(2 * D * S / H):,.2f}) but the holding cost is lower."])


def eoq_backorders(demand: float, order_cost: float, holding_cost: float, shortage_cost: float,
                   unit_cost: float = 0.0, periods: float = 1.0) -> Lot:
    """EOQ when a shortage is allowed and backordered at a known cost per unit per period.

    Q* = √(2DS/H)·√((H + B)/B), and the planned shortage is Q*·H/(H + B): the cheaper it is to keep a
    customer waiting, the larger the deliberate stockout.
    """
    D, S, H, B = float(demand), float(order_cost), float(holding_cost), float(shortage_cost)
    if B <= 0:
        raise ValueError("The shortage cost must be positive; with no penalty the model orders nothing.")
    Q = float(np.sqrt(2 * D * S / H) * np.sqrt((H + B) / B))
    short_max = Q * H / (H + B)
    imax = Q - short_max
    n = D / Q
    hold = H * imax ** 2 / (2 * Q)
    pen = B * short_max ** 2 / (2 * Q)
    order = S * n
    total = hold + order + pen + float(unit_cost) * D
    return Lot(Q, Q / D * periods, n, hold, order, float(unit_cost) * D, pen, total,
               {"maximum shortage": short_max, "maximum stock": imax,
                "fraction of time out of stock": short_max / Q, "H": H, "S": S, "D": D, "B": B},
               _lot_table([("Order quantity Q*", Q), ("Maximum stock", imax),
                           ("Planned shortage", short_max), ("Orders per period", n),
                           ("Holding cost", hold), ("Ordering cost", order),
                           ("Shortage cost", pen), ("Total cost", total)]),
               cost_curve(D, S, H, Q, shortage=B),
               [f"The plan is deliberately out of stock {100 * short_max / Q:.1f}% of each cycle. That is "
                "only sensible where a customer will genuinely wait; if they buy elsewhere instead, the "
                "cost of the lost sale — and of the lost customer — is not B, and this model understates "
                "the right order quantity."])


def quantity_discount(demand: float, order_cost: float, breaks, prices, holding_rate: float = None,
                      holding_cost: float = None, incremental: bool = False) -> dict:
    """All-units or incremental quantity discounts: compare the best feasible quantity in each price band.

    With all-units discounts the whole order is charged at the band's price, so the total-cost curve jumps
    down at each break and the optimum is either an EOQ inside its own band or a break point itself. The
    procedure is to test both for every band — a single EOQ cannot answer it.
    """
    D, S = float(demand), float(order_cost)
    breaks = [float(b) for b in breaks]
    prices = [float(p) for p in prices]
    if len(breaks) != len(prices):
        raise ValueError("One price per quantity break, please.")
    if breaks[0] > 0:
        raise ValueError("The first break must start at 0.")
    if any(b2 <= b1 for b1, b2 in zip(breaks, breaks[1:])):
        raise ValueError("The breaks must increase.")
    upper = [b - 1e-9 for b in breaks[1:]] + [np.inf]
    rows = []
    for i, (lo, hi, price) in enumerate(zip(breaks, upper, prices)):
        H = _holding(holding_cost, holding_rate, price)
        q_eoq = float(np.sqrt(2 * D * S / H))
        if incremental:
            # the price applies only to the units above each break, so the average cost depends on Q
            fixed = sum((breaks[k + 1] - breaks[k]) * prices[k] for k in range(i))
            def cost(q, fixed=fixed, lo=lo, price=price, H=H):
                if q < lo:
                    return np.inf
                buy = fixed + (q - lo) * price
                avg = buy / q
                Hq = _holding(holding_cost, holding_rate, avg)
                return D * avg + S * D / q + Hq * q / 2
            q = float(optimize.minimize_scalar(cost, bounds=(max(lo, 1e-9), max(lo * 10, q_eoq * 4, 10)),
                                               method="bounded").x)
            feasible, why = True, "incremental: the band's price applies to the units above its break"
            total = cost(q)
        else:
            if q_eoq < lo:
                q, feasible, why = lo, True, f"EOQ {q_eoq:,.2f} is below the band, so the break {lo:,.0f} " \
                                             "is the cheapest feasible quantity in it"
            elif q_eoq > hi:
                q, feasible, why = hi if np.isfinite(hi) else q_eoq, False, \
                    f"EOQ {q_eoq:,.2f} is above the band, so this band cannot be optimal"
            else:
                q, feasible, why = q_eoq, True, "the EOQ falls inside its own band"
            total = D * price + S * D / q + H * q / 2 if feasible else np.inf
        rows.append({"band": f"{lo:,.0f} – {('∞' if not np.isfinite(hi) else f'{hi + 1e-9:,.0f}')}",
                     "price": price, "H": H, "EOQ in band": q_eoq, "quantity tested": q,
                     "feasible": feasible, "purchase": (D * price if not incremental else np.nan),
                     "ordering": S * D / q if feasible else np.nan,
                     "holding": H * q / 2 if feasible else np.nan,
                     "total cost": total, "why": why})
    t = pd.DataFrame(rows)
    best = t.loc[t["total cost"].idxmin()]
    return {"table": t, "quantity": float(best["quantity tested"]), "price": float(best["price"]),
            "total": float(best["total cost"]), "band": best["band"],
            "note": [f"Order {best['quantity tested']:,.2f} at {best['price']:,.4g} per unit, for a total "
                     f"of {best['total cost']:,.2f}. Every band has to be tested because the discount "
                     "makes the cost curve discontinuous: a larger order than the EOQ can be cheaper once "
                     "the lower price applies to the whole order, and a band whose EOQ lies outside it can "
                     "never be optimal."]}


def multi_item(demand, order_cost, holding_cost, unit_cost=None, space=None, limit: float = None,
               names=None, kind: str = "budget") -> dict:
    """Several items sharing one limited resource — a budget, or warehouse space.

    Without the limit each item has its own EOQ. With it, a Lagrange multiplier θ raises every item's
    holding cost to (H + θ·wᵢ) until the constraint is met; θ is the shadow price of the resource, in the
    same sense as in a linear programme, and the bisection below finds it.
    """
    D = np.asarray(demand, float).ravel()
    S = np.asarray(order_cost, float).ravel()
    H = np.asarray(holding_cost, float).ravel()
    k = len(D)
    nm = list(names) if names is not None else [f"item{i + 1}" for i in range(k)]
    w = (np.asarray(unit_cost, float).ravel() if kind == "budget"
         else np.asarray(space, float).ravel()) if (unit_cost is not None or space is not None) \
        else np.ones(k)
    q0 = np.sqrt(2 * D * S / H)
    used0 = float(np.sum(w * q0 / 2)) if kind == "budget" else float(np.sum(w * q0))
    note = []
    if limit is None or used0 <= limit + 1e-9:
        theta = 0.0
        q = q0
        note.append("The unconstrained order quantities already fit, so the limit does not bite and each "
                    "item takes its own EOQ.")
    else:
        def used_at(th):
            qq = np.sqrt(2 * D * S / (H + th * w))
            return (float(np.sum(w * qq / 2)) if kind == "budget" else float(np.sum(w * qq)))
        lo, hi = 0.0, 1.0
        while used_at(hi) > limit and hi < 1e12:
            hi *= 2
        for _ in range(200):
            mid = (lo + hi) / 2
            if used_at(mid) > limit:
                lo = mid
            else:
                hi = mid
        theta = (lo + hi) / 2
        q = np.sqrt(2 * D * S / (H + theta * w))
        note.append(f"The limit binds, so every item's holding cost is raised by θ·wᵢ with θ = "
                    f"{theta:,.6g}. θ is the shadow price of the "
                    + ("budget" if kind == "budget" else "space")
                    + ": one more unit of it would lower the total cost by about that much.")
    hold = H * q / 2
    order = S * D / q
    t = pd.DataFrame({"item": nm, "demand": D, "order cost": S, "holding cost": H,
                      "weight wᵢ": w, "unconstrained EOQ": q0, "order quantity": q,
                      "orders per period": D / q, "holding": hold, "ordering": order,
                      "total": hold + order})
    used = float(np.sum(w * q / 2)) if kind == "budget" else float(np.sum(w * q))
    return {"table": t, "theta": theta, "total": float((hold + order).sum()),
            "resource used": used, "limit": limit,
            "unconstrained total": float((H * q0 / 2 + S * D / q0).sum()), "note": note}


# =====================================================================  demand under uncertainty
def reorder_point(mean_demand: float, sd_demand: float, lead_time: float, service: float = 0.95,
                  sd_lead: float = 0.0, periods: float = 1.0) -> dict:
    """The reorder point and the safety stock that gives a stated cycle service level.

    Safety stock is z·σ_L, where σ_L is the standard deviation of demand over the lead time. With a variable
    lead time the two sources of variation combine as σ_L = √(L·σ_d² + d̄²·σ_L²) — the second term is the
    one most often forgotten, and it dominates when the lead time itself is unreliable.
    """
    d, sd, L = float(mean_demand), float(sd_demand), float(lead_time)
    sdl = float(sd_lead)
    if not 0 < service < 1:
        raise ValueError("The service level must lie strictly between 0 and 1.")
    z = float(stats.norm.ppf(service))
    sigma_L = float(np.sqrt(L * sd ** 2 + (d ** 2) * sdl ** 2))
    ss = z * sigma_L
    mu_L = d * L
    note = [f"A {100 * service:.1f}% cycle service level needs z = {z:.4f}, so the safety stock is "
            f"{ss:,.2f} and the order goes in when stock reaches {mu_L + ss:,.2f}.",
            "This is the cycle service level — the chance of not running out during any one lead time — "
            "not the fill rate, which is the fraction of demand met from stock and is always the higher "
            "of the two."]
    if sdl > 0:
        share = (d ** 2 * sdl ** 2) / max(sigma_L ** 2, TOL)
        note.append(f"{100 * share:.1f}% of the variance over the lead time comes from the lead time "
                    "being variable rather than demand; where that share is large, a more reliable "
                    "supplier does more for availability than more stock does.")
    return {"z": z, "sigma over lead time": sigma_L, "safety stock": ss,
            "mean demand over lead time": mu_L, "reorder point": mu_L + ss,
            "service level": float(service),
            "table": _lot_table([("z value", z), ("σ over the lead time", sigma_L),
                                 ("Mean demand over the lead time", mu_L),
                                 ("Safety stock", ss), ("Reorder point", mu_L + ss)]),
            "curve": pd.DataFrame({"service level": np.linspace(0.5, 0.999, 60),
                                   "safety stock": stats.norm.ppf(np.linspace(0.5, 0.999, 60)) * sigma_L}),
            "note": note}


def fill_rate(mean_demand: float, sd_demand: float, lead_time: float, Q: float,
              service: float = None, safety: float = None) -> dict:
    """The fill rate — the fraction of demand met from stock — which differs from the cycle service level.

    Expected shortage per cycle is σ_L·[φ(z) − z(1 − Φ(z))], the standard loss function, so the fill rate
    is 1 − that divided by Q. Confusing the two measures is the usual reason a stated service level is not
    the one customers experience.
    """
    sd, L = float(sd_demand), float(lead_time)
    sigma_L = float(np.sqrt(L) * sd)
    if safety is None:
        if service is None:
            raise ValueError("Give either a service level or a safety stock.")
        z = float(stats.norm.ppf(service))
        safety = z * sigma_L
    else:
        z = float(safety) / max(sigma_L, TOL)
    loss = float(stats.norm.pdf(z) - z * (1 - stats.norm.cdf(z)))
    shortage = sigma_L * loss
    fr = 1 - shortage / float(Q)
    return {"z": z, "safety stock": float(safety), "σ over lead time": sigma_L,
            "expected shortage per cycle": shortage, "fill rate": fr,
            "cycle service level": float(stats.norm.cdf(z)),
            "note": [f"The cycle service level is {100 * stats.norm.cdf(z):.2f}% — the chance of getting "
                     f"through a lead time without a stockout — while the fill rate is {100 * fr:.2f}%, "
                     "the share of demand actually met from stock. The fill rate is the higher of the two "
                     "because a stockout late in the cycle leaves most of that cycle's demand already "
                     "served."]}


def policy_compare(demand: float, sd_demand: float, lead_time: float, order_cost: float,
                   holding_cost: float, shortage_cost: float = None, service: float = 0.95,
                   review: float = None, periods: float = 1.0) -> dict:
    """Continuous review (Q, R) against periodic review (R, S), on the same data.

    Continuous review orders a fixed quantity whenever stock hits the reorder point; periodic review checks
    every R periods and tops up to S. Periodic review needs more safety stock, because it must cover the
    review interval as well as the lead time — the price of not watching the shelf continuously.
    """
    D, sd, L = float(demand), float(sd_demand), float(lead_time)
    S_, H = float(order_cost), float(holding_cost)
    Q = float(np.sqrt(2 * D * S_ / H))
    z = float(stats.norm.ppf(service))
    rows = []
    sig_c = np.sqrt(L) * sd
    ss_c = z * sig_c
    rows.append({"policy": "(Q, R) continuous review", "order quantity": Q,
                 "review interval": 0.0, "protection period": L,
                 "σ over protection": sig_c, "safety stock": ss_c,
                 "reorder point / target": D * L / periods + ss_c,
                 "average stock": Q / 2 + ss_c,
                 "holding": H * (Q / 2 + ss_c), "ordering": S_ * D / Q,
                 "total": H * (Q / 2 + ss_c) + S_ * D / Q})
    R = float(review) if review is not None else Q / D * periods
    prot = R + L
    sig_p = np.sqrt(prot) * sd
    ss_p = z * sig_p
    target = D * prot / periods + ss_p
    rows.append({"policy": "(R, S) periodic review", "order quantity": D * R / periods,
                 "review interval": R, "protection period": prot,
                 "σ over protection": sig_p, "safety stock": ss_p,
                 "reorder point / target": target,
                 "average stock": D * R / periods / 2 + ss_p,
                 "holding": H * (D * R / periods / 2 + ss_p), "ordering": S_ * periods / R,
                 "total": H * (D * R / periods / 2 + ss_p) + S_ * periods / R})
    t = pd.DataFrame(rows)
    best = t.loc[t["total"].idxmin(), "policy"]
    return {"table": t, "cheaper": best,
            "note": [f"Periodic review must cover {prot:g} periods of uncertainty against {L:g} for "
                     f"continuous review, so it carries {ss_p - ss_c:,.2f} more safety stock. It is "
                     "chosen anyway when counting stock continuously is impractical or when orders to one "
                     "supplier are worth combining.",
                     f"On these figures the cheaper policy is {best}."]}


def newsvendor(unit_cost: float, price: float, salvage: float = 0.0, shortage_penalty: float = 0.0,
               mean: float = None, sd: float = None, distribution: str = "normal",
               demand_values=None, probabilities=None) -> dict:
    """One order for a single selling period: the critical fractile.

    The cost of one unit too many is Cₒ = c − s; of one too few, Cᵤ = p − c + penalty. The optimum stocks
    up to the quantile where the chance of demand exceeding it equals Cₒ/(Cₒ + Cᵤ) — so the answer depends
    on the *ratio* of the two mistakes and not at all on their size. A discrete demand is handled by the
    same rule applied to the cumulative distribution.
    """
    c, p, s = float(unit_cost), float(price), float(salvage)
    co = c - s
    cu = p - c + float(shortage_penalty)
    if co <= 0:
        raise ValueError(f"Overage cost c − s = {co:g} must be positive, or there is no reason to stop "
                         "ordering.")
    if cu <= 0:
        raise ValueError(f"Underage cost p − c = {cu:g} must be positive, or there is no reason to order "
                         "at all.")
    ratio = cu / (co + cu)
    out = {"overage cost": co, "underage cost": cu, "critical ratio": ratio}
    if demand_values is not None:
        d = np.asarray(demand_values, float).ravel()
        pr = (np.asarray(probabilities, float).ravel() if probabilities is not None
              else np.full(len(d), 1 / len(d)))
        if abs(pr.sum() - 1) > 1e-6:
            raise ValueError(f"The probabilities sum to {pr.sum():g}, not 1.")
        order = np.argsort(d)
        d, pr = d[order], pr[order]
        cdf = np.cumsum(pr)
        pick = int(np.searchsorted(cdf, ratio - 1e-12))
        pick = min(pick, len(d) - 1)
        Q = float(d[pick])
        exp_profit = []
        for q in d:
            sold = np.minimum(d, q)
            left = np.maximum(q - d, 0)
            short = np.maximum(d - q, 0)
            prof = p * sold + s * left - c * q - float(shortage_penalty) * short
            exp_profit.append(float((prof * pr).sum()))
        tbl = pd.DataFrame({"demand": d, "probability": pr, "cumulative": cdf,
                            "expected profit if ordered": exp_profit})
        out.update({"quantity": Q, "table": tbl,
                    "expected profit": float(exp_profit[pick]),
                    "best by enumeration": float(d[int(np.argmax(exp_profit))]),
                    "note": [f"Stock {Q:,.0f}: the smallest quantity whose cumulative probability reaches "
                             f"the critical ratio {ratio:.4f}. The expected profit column confirms it by "
                             "direct enumeration.",
                             "With a discrete demand the rule is to keep adding a unit while the chance of "
                             "selling it exceeds Cₒ/(Cₒ + Cᵤ); the cumulative column is where to read that "
                             "off."]})
        return out
    if mean is None or sd is None:
        raise ValueError("Give either a discrete demand distribution or a mean and standard deviation.")
    mu, sg = float(mean), float(sd)
    if distribution == "normal":
        z = float(stats.norm.ppf(ratio))
        Q = mu + z * sg
        loss = float(stats.norm.pdf(z) - z * (1 - stats.norm.cdf(z)))
        exp_short = sg * loss
        exp_left = Q - mu + exp_short
        exp_profit = cu * mu - co * exp_left - float(shortage_penalty) * 0 - cu * exp_short
        out.update({"z": z, "quantity": Q, "expected shortage": exp_short,
                    "expected leftover": exp_left,
                    "expected profit": float(p * (mu - exp_short) + s * exp_left - c * Q
                                             - float(shortage_penalty) * exp_short)})
    elif distribution == "uniform":
        a, b = mu - np.sqrt(3) * sg, mu + np.sqrt(3) * sg
        Q = a + ratio * (b - a)
        out.update({"quantity": float(Q), "range": (float(a), float(b))})
    elif distribution == "poisson":
        lam = mu
        Q = float(stats.poisson.ppf(ratio, lam))
        out.update({"quantity": Q, "lambda": lam})
    else:
        raise ValueError("The distribution must be normal, uniform or poisson.")
    out["note"] = [f"Stock {out['quantity']:,.2f}. The critical ratio is Cᵤ/(Cₒ + Cᵤ) = {ratio:.4f}, so the "
                   f"order covers that quantile of demand.",
                   "What matters is the ratio of the two mistakes, not their size: doubling both leaves "
                   "the order unchanged. A high ratio means running out is the expensive error, and the "
                   "order sits well above mean demand."]
    out["curve"] = _news_curve(c, p, s, float(shortage_penalty), mu, sg, distribution)
    return out


def _news_curve(c, p, s, pen, mu, sg, distribution, points: int = 120) -> pd.DataFrame:
    qs = np.linspace(max(mu - 3.5 * sg, 0), mu + 3.5 * sg, int(points))
    rows = []
    for q in qs:
        if distribution == "normal":
            z = (q - mu) / sg
            short = sg * float(stats.norm.pdf(z) - z * (1 - stats.norm.cdf(z)))
        else:
            grid = np.linspace(max(mu - 5 * sg, 0), mu + 5 * sg, 400)
            pdf = (stats.uniform.pdf(grid, mu - np.sqrt(3) * sg, 2 * np.sqrt(3) * sg)
                   if distribution == "uniform" else stats.poisson.pmf(np.round(grid), mu))
            pdf = pdf / max(pdf.sum(), 1e-300)
            short = float((np.maximum(grid - q, 0) * pdf).sum())
        sold = mu - short
        left = q - sold
        rows.append({"Q": float(q), "expected profit": float(p * sold + s * left - c * q - pen * short),
                     "expected shortage": short, "expected leftover": left})
    return pd.DataFrame(rows)


def abc_analysis(items, value=None, usage=None, names=None, cuts=(0.8, 0.95),
                 criticality=None) -> dict:
    """Pareto classification: the few items that account for most of the value.

    A is normally the first 80% of annual value, B the next 15%, C the rest; the cuts are adjustable
    because the split is a management convention, not a property of the data. Where a criticality rating
    is given, the VED cross-classification is reported too: a cheap item can still stop a production line,
    which is exactly what an ABC analysis alone would miss.
    """
    if isinstance(items, pd.DataFrame):
        d = items.copy()
        nm = d.iloc[:, 0].astype(str) if names is None else pd.Series(list(names), name="item")
        val = d[value] if value in d else d.iloc[:, 1]
        use = d[usage] if (usage is not None and usage in d) else None
    else:
        nm = pd.Series(list(names) if names is not None
                       else [f"item{i + 1}" for i in range(len(items))], name="item")
        val = pd.Series(np.asarray(items, float).ravel(), name="value")
        use = pd.Series(np.asarray(usage, float).ravel()) if usage is not None else None
    annual = (val.to_numpy(float) * use.to_numpy(float)) if use is not None else val.to_numpy(float)
    t = pd.DataFrame({"item": nm.to_numpy(), "annual value": annual})
    if criticality is not None:
        cr = pd.Series(list(criticality)).astype(str).str.upper().str.strip().str[0]
        if len(cr) != len(t):
            raise ValueError(f"There are {len(t)} items but {len(cr)} criticality ratings.")
        # Attach the rating before sorting: the table is about to be reordered by value, and aligning
        # the ratings afterwards by position would hand each item its neighbour's rating.
        t["criticality"] = cr.to_numpy()
    t = t.sort_values("annual value", ascending=False).reset_index(drop=True)
    t["share"] = t["annual value"] / t["annual value"].sum()
    t["cumulative share"] = t["share"].cumsum()
    t["item share"] = (np.arange(len(t)) + 1) / len(t)
    lo, hi = float(cuts[0]), float(cuts[1])
    t["class"] = np.where(t["cumulative share"] <= lo + 1e-12, "A",
                          np.where(t["cumulative share"] <= hi + 1e-12, "B", "C"))
    summary = t.groupby("class", observed=True).agg(
        items=("item", "count"), **{"annual value": ("annual value", "sum")}).reset_index()
    summary["share of items"] = summary["items"] / len(t)
    summary["share of value"] = summary["annual value"] / t["annual value"].sum()
    out = {"table": t, "summary": summary,
           "note": [f"{summary.loc[summary['class'] == 'A', 'share of items'].sum() * 100:.1f}% of the "
                    f"items carry "
                    f"{summary.loc[summary['class'] == 'A', 'share of value'].sum() * 100:.1f}% of the "
                    "annual value. Class A is worth counting often and ordering carefully; class C is "
                    "worth a simple rule and little attention."]}
    if criticality is not None:
        t["VED"] = t["criticality"].map({"V": "vital", "E": "essential", "D": "desirable"})
        t["combined"] = t["class"] + t["criticality"]
        out["ved"] = t
        out["matrix"] = pd.crosstab(t["class"], t["VED"])
        out["note"].append("The VED column cuts across the ABC classes: a class-C item that is vital must "
                           "still never run out, and holding a little more of it costs almost nothing "
                           "precisely because its value is low.")
        cv = t.loc[(t["class"] == "C") & (t["criticality"] == "V"), "item"].astype(str).tolist()
        if cv:
            out["note"].append(f"Here {', '.join(cv)} fall in class C and are vital: cheap enough for a "
                               "value-only analysis to dismiss, and the first thing a stockout would stop. "
                               "They are the argument for crossing the two classifications.")
        ad = t.loc[(t["class"] == "A") & (t["criticality"] == "D"), "item"].astype(str).tolist()
        if ad:
            out["note"].append(f"The reverse case is here too: {', '.join(ad)} carry a large share of the "
                               "annual value while being merely desirable, so they are where tighter "
                               "ordering releases the most working capital at the least risk.")
    return out
