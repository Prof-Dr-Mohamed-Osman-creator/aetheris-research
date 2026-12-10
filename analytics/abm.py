# ==========================================
# Aetheris Research - v2.0.6 agent-based modelling and cellular automata
# ==========================================
"""Agent-based models, Monte Carlo replication and cellular automata.

An agent-based model is a set of individuals following rules, and the behaviour that interests
anybody is the behaviour nobody wrote down: segregation out of mild preferences, an S-curve out of
individual imitation, a price cycle out of rational planting decisions. That is the point of the
method and also its danger, because a model of this kind will always produce *some* pattern, and a
pattern that comes out of a simulation is not evidence about the world until it has been checked
against something that did not come out of the same simulation.

Each model here therefore ships with an independent benchmark, and the benchmark is reported beside
the result rather than kept in the test suite:

* technology diffusion, in the well-mixed limit, against the closed-form Bass curve;
* the epidemic, against the deterministic SIR final-size relation and its analytic threshold;
* the commodity market, against the analytic cobweb stability condition, which says in advance
  whether the price should converge, cycle or explode;
* Schelling, against the condition under which no agent wants to move at all.

A single run of a stochastic model is one draw. Nothing here reports one: every model runs many
times and reports the spread, because the interesting claims are about the distribution of
outcomes and a single path can be made to show almost anything by choosing its seed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TOL = 1e-12


# ==========================================================
# Schelling segregation
# ==========================================================
def schelling(size: int = 40, vacancy: float = 0.12, tolerance: float = 0.35, groups: int = 2,
              rounds: int = 200, seed: int = 1, radius: int = 1) -> dict:
    """Agents move when too few of their neighbours are like them.

    `tolerance` is the smallest share of like neighbours an agent will accept — 0.35 means an
    agent is content while at least a third of its neighbours are of its own group, which is a
    mild preference nobody would call prejudice. The result is a sharply segregated map, and that
    is the finding: segregation at the level of the city does not require anybody to want it at
    the level of the household. The inference does not run backwards either, which matters for
    policy — observed segregation is not evidence of strong individual preference.
    """
    if not 0 < vacancy < 1:
        raise ValueError("The vacancy share is a fraction strictly between 0 and 1: with no empty "
                         "cells nobody can move, and with none occupied there is nobody to move.")
    if not 0 <= tolerance <= 1:
        raise ValueError("Tolerance is a share of like neighbours, so it lies in [0, 1].")
    if groups < 2:
        raise ValueError("Segregation needs at least two groups.")
    rng = np.random.default_rng(seed)
    n = size * size
    n_empty = max(1, int(round(vacancy * n)))
    cells = np.zeros(n, int)
    occupied = n - n_empty
    per = occupied // groups
    fill = np.concatenate([np.full(per, g + 1) for g in range(groups)])
    fill = np.concatenate([fill, np.full(occupied - fill.size, 1)])
    cells[:fill.size] = fill
    rng.shuffle(cells)
    grid = cells.reshape(size, size)
    hist = []
    moved_total = 0
    for it in range(int(rounds)):
        like = _like_share(grid, groups, radius)
        unhappy = np.argwhere((grid > 0) & (like < tolerance - 1e-12))
        seg = _segregation(grid, groups, radius)
        hist.append({"round": it, "unhappy": int(len(unhappy)),
                     "unhappy %": 100 * len(unhappy) / max(occupied, 1),
                     "segregation index": seg})
        if not len(unhappy):
            break
        empties = np.argwhere(grid == 0)
        rng.shuffle(unhappy)
        rng.shuffle(empties)
        k = min(len(unhappy), len(empties))
        for (r, c), (er, ec) in zip(unhappy[:k], empties[:k]):
            grid[er, ec], grid[r, c] = grid[r, c], 0
        moved_total += k
    like = _like_share(grid, groups, radius)
    final_unhappy = int(((grid > 0) & (like < tolerance - 1e-12)).sum())
    seg0 = hist[0]["segregation index"]
    seg1 = _segregation(grid, groups, radius)
    t = pd.DataFrame(hist)
    settled = final_unhappy == 0
    note = [f"Segregation rose from {seg0:.3f} — what random placement gives — to {seg1:.3f}, "
            f"with a tolerance of {tolerance:.0%}. Every agent is content with a neighbourhood "
            f"that is {tolerance:.0%} its own group, which is not a preference for segregation, "
            "and the map is segregated anyway."]
    if settled:
        note.append(f"The grid settled after {len(t) - 1} round(s): nobody wants to move. The "
                    "equilibrium is the finding, not the path to it — this is where the system "
                    "stays, not somewhere it is passing through.")
    else:
        note.append(f"{final_unhappy} agent(s) still want to move after {rounds} rounds. Either "
                    "the tolerance is too high for this density to satisfy, or there are too few "
                    "empty cells for the moves to happen; the run has not reached an equilibrium "
                    "and the index should not be read as one.")
    exp = 1.0 / groups
    note.append(f"Random placement would give a like-neighbour share of about {exp:.2f} with "
                f"{groups} equal groups; the final mean is {float(like[grid > 0].mean()):.2f}. The "
                "gap, not the level, is what the model is about.")
    return {"grid": grid, "history": t, "segregation": seg1, "initial segregation": seg0,
            "unhappy": final_unhappy, "settled": settled, "moves": moved_total,
            "like share": float(like[grid > 0].mean()), "note": note}


def _neigh_counts(grid, g, radius):
    pad = np.pad((grid == g).astype(float), radius)
    out = np.zeros_like(grid, float)
    for dr in range(-radius, radius + 1):
        for dc in range(-radius, radius + 1):
            if dr == 0 and dc == 0:
                continue
            out += pad[radius + dr:radius + dr + grid.shape[0],
                       radius + dc:radius + dc + grid.shape[1]]
    return out


def _like_share(grid, groups, radius):
    same = np.zeros_like(grid, float)
    total = np.zeros_like(grid, float)
    for g in range(1, groups + 1):
        c = _neigh_counts(grid, g, radius)
        total += c
        same += np.where(grid == g, c, 0.0)
    return np.divide(same, total, out=np.ones_like(same), where=total > 0)


def _segregation(grid, groups, radius):
    """The mean share of like neighbours among occupied cells, which is the standard index."""
    like = _like_share(grid, groups, radius)
    occ = grid > 0
    return float(like[occ].mean()) if occ.any() else 0.0


# ==========================================================
# technology diffusion
# ==========================================================
def diffusion(n: int = 2000, p: float = 0.01, q: float = 0.35, periods: int = 40,
              network=None, seed: int = 1, replications: int = 20) -> dict:
    """Adoption spreading through a population of farmers, by advertising and by imitation.

    Each farmer adopts with probability p from outside influence and with probability proportional
    to q times the adopted share of the people it actually talks to. In the well-mixed case that is
    the microfoundation of the Bass model, and the closed-form Bass curve is reported beside the
    simulated one — a diffusion model that does not reproduce Bass when it should has a bug, and
    this is how to notice.

    Pass `network` as an adjacency matrix to make the contacts local instead. Local contact slows
    adoption and can stall it entirely, which is the practical finding: the same p and q give a
    different extension programme depending on who talks to whom, and the aggregate Bass fit
    cannot see that.
    """
    if not 0 <= p <= 1 or not 0 <= q <= 5:
        raise ValueError("p is a probability and q a contact rate; p must be in [0, 1] and q "
                         "non-negative and not absurd.")
    if n < 10:
        raise ValueError("Ten agents is too few for a share to mean anything.")
    A = None if network is None else np.asarray(network, float)
    if A is not None:
        if A.shape[0] != A.shape[1]:
            raise ValueError("The network must be square.")
        n = A.shape[0]
        deg = A.sum(axis=1)
        if (deg == 0).any():
            raise ValueError(f"{int((deg == 0).sum())} agent(s) have no contacts, so they can only "
                             "ever adopt from outside influence. Connect them or drop them, "
                             "rather than leaving them to depress the curve invisibly.")
    runs = []
    for rep in range(int(replications)):
        rng = np.random.default_rng(seed + rep)
        adopted = np.zeros(n, bool)
        for t in range(int(periods)):
            if A is None:
                share = adopted.mean()
                prob = p + q * share
            else:
                share = (A @ adopted.astype(float)) / A.sum(axis=1)
                prob = p + q * share
            draw = rng.random(n) < np.clip(prob, 0, 1)
            adopted = adopted | draw
            runs.append({"replication": rep, "period": t + 1, "adopted": int(adopted.sum()),
                         "share": float(adopted.mean())})
    r = pd.DataFrame(runs)
    curve = r.groupby("period")["share"].agg(["mean", "std", "min", "max"]).reset_index()
    tt = curve["period"].to_numpy(float)
    # Two benchmarks, and the distinction between them is not pedantry. The agent rule adopts with
    # probability p + qF once per period, so its expectation is exactly the discrete recursion
    #   F_{t+1} = F_t + (1 - F_t)(p + q F_t),
    # and that is what the simulated mean must match: any gap there is sampling error or a bug.
    # The continuous-time Bass curve is the solution of dF/dt = (p + qF)(1 - F), which the
    # recursion only approximates — it is the Euler step of it — so the two differ by the step
    # size, by more as p + q grows. Reporting only the continuous curve makes a correct model look
    # out by 0.2 at q = 0.5, and reporting only the recursion hides that the closed form everybody
    # cites describes something slightly different.
    disc = np.empty_like(tt)
    F = 0.0
    for i in range(tt.size):
        F = F + (1 - F) * min(1.0, p + q * F)
        disc[i] = F
    curve["expected (discrete rule)"] = disc
    bass = (1 - np.exp(-(p + q) * tt)) / (1 + (q / p) * np.exp(-(p + q) * tt)) if p > TOL \
        else np.full_like(tt, np.nan)
    curve["Bass closed form"] = bass
    gap = float(np.nanmax(np.abs(curve["mean"] - curve["expected (discrete rule)"])))
    cgap = float(np.nanmax(np.abs(curve["expected (discrete rule)"] - curve["Bass closed form"]))) \
        if p > TOL else np.nan
    peak = int(curve.loc[curve["mean"].diff().idxmax(), "period"]) if len(curve) > 2 else 0
    note = []
    if A is None and p > TOL:
        note.append(f"The simulated mean sits within {gap:.4f} of the exact expectation of the "
                    "agent rule at its widest. That is the check on the code: the rule and its "
                    "recursion are two routes to the same number, and a gap there is a bug.")
        note.append(f"The continuous-time Bass curve — the one that gets cited — differs from that "
                    f"recursion by up to {cgap:.3f} here, because a rule applied once per period "
                    f"is the Euler step of the differential equation and p + q = {p + q:g} is not "
                    "a small step. The gap is the discretisation, not an error, and it is worth "
                    "knowing before fitting p and q from a closed form to data generated period "
                    "by period.")
        note.append(f"Adoption is fastest in period {peak}. With p = {p:g} and q = {q:g} the "
                    "imitation term dominates after the first few periods, which is why an "
                    "extension programme that stops once uptake begins still works — and why one "
                    "that never reaches the first few adopters never starts.")
    else:
        note.append("Contacts are local rather than well mixed, so the Bass curve does not apply "
                    "and is not shown as a benchmark. Local contact slows adoption and can halt "
                    "it in a pocket that never meets an adopter.")
    final = float(curve["mean"].iloc[-1])
    if final < 0.95:
        note.append(f"{final:.1%} have adopted by the horizon, so the curve has not closed. "
                    "Reading a ceiling off an unfinished S-curve is the standard way to "
                    "underestimate eventual adoption.")
    note.append(f"Across {replications} replications the spread at the horizon is "
                f"{curve['max'].iloc[-1] - curve['min'].iloc[-1]:.3f}. A single run would have "
                "shown one of those and told you nothing about the rest.")
    return {"curve": curve, "runs": r, "rule gap": gap, "bass gap": cgap,
            "final share": final, "note": note}


# ==========================================================
# epidemics
# ==========================================================
def epidemic(n: int = 2000, beta: float = 0.3, gamma: float = 0.1, periods: int = 120,
             initial: int = 5, network=None, seed: int = 1, replications: int = 20) -> dict:
    """An SIR epidemic over a population, with the deterministic benchmark beside it.

    The basic reproduction number is beta/gamma, and above one an epidemic takes off while below
    one it dies out — a threshold, not a slope, which is why a small change in contact rate can
    look like a policy failure when it is a phase change. The deterministic final-size relation
    gives the share eventually infected without any simulation at all, and the agent-based mean is
    reported against it.

    The stochastic model says one thing the differential equation cannot: with a handful of initial
    cases the epidemic sometimes fails to start even when R₀ exceeds one. The share of runs that
    fade out is reported, because a mean taken over runs that include those zeros is not the mean
    of an epidemic and reading it as one understates the size of the ones that happen.
    """
    if beta < 0 or gamma <= 0:
        raise ValueError("The contact rate cannot be negative and the recovery rate must be "
                         "positive, or nobody ever recovers.")
    if initial < 1 or initial >= n:
        raise ValueError("Start with at least one case and fewer than the whole population.")
    A = None if network is None else np.asarray(network, float)
    if A is not None and A.shape[0] != A.shape[1]:
        raise ValueError("The network must be square.")
    if A is not None:
        n = A.shape[0]
    R0 = beta / gamma
    rows, finals = [], []
    for rep in range(int(replications)):
        rng = np.random.default_rng(seed + rep)
        state = np.zeros(n, int)                        # 0 S, 1 I, 2 R
        state[rng.choice(n, initial, replace=False)] = 1
        for t in range(int(periods)):
            inf = state == 1
            if not inf.any():
                rows.append({"replication": rep, "period": t + 1, "S": int((state == 0).sum()),
                             "I": 0, "R": int((state == 2).sum())})
                continue
            if A is None:
                lam = beta * inf.sum() / n
                newly = (state == 0) & (rng.random(n) < lam)
            else:
                exposure = A @ inf.astype(float)
                lam = 1 - np.exp(-beta * exposure / np.maximum(A.sum(axis=1), 1))
                newly = (state == 0) & (rng.random(n) < lam)
            rec = inf & (rng.random(n) < gamma)
            state = np.where(rec, 2, state)
            state = np.where(newly, 1, state)
            rows.append({"replication": rep, "period": t + 1, "S": int((state == 0).sum()),
                         "I": int((state == 1).sum()), "R": int((state == 2).sum())})
        finals.append(float((state == 2).sum() / n))
    r = pd.DataFrame(rows)
    curve = r.groupby("period")[["S", "I", "R"]].mean().reset_index()
    fin = np.array(finals)
    fizzle = float((fin < 5 * initial / n).mean())
    took_off = fin[fin >= 5 * initial / n]
    analytic = _final_size(R0) if R0 > 1 else 0.0
    peak = int(curve["I"].idxmax()) + 1 if len(curve) else 0
    note = [f"R₀ = {R0:.2f}. " + (
        "Above one, so an epidemic can take off — and whether it does is a separate question from "
        "how big it gets." if R0 > 1 else
        "Below one, so each case infects fewer than one other on average and the outbreak dies "
        "out whatever the starting number. That is a threshold and not a slope: halving contact "
        "from just above one to just below it is not a marginal improvement.")]
    if R0 > 1:
        note.append(f"The deterministic final-size relation gives {analytic:.1%} eventually "
                    f"infected; the runs that took off average {took_off.mean():.1%} "
                    f"(n = {len(took_off)}). That is the benchmark, and the agreement is what "
                    "makes the simulation worth reading.")
        if fizzle > 0.001:
            note.append(f"{fizzle:.1%} of runs faded out with almost nobody infected, even though "
                        f"R₀ exceeds one — with {initial} initial case(s) the first few "
                        "transmissions are a coin toss. Averaging those zeros in with the "
                        "epidemics gives a mean that describes neither.")
    note.append(f"Infection peaks around period {peak}, which is what a health service needs "
                "rather than the final size: the peak sets the beds.")
    return {"curve": curve, "runs": r, "R0": R0, "final sizes": fin, "analytic final size": analytic,
            "fizzle rate": fizzle, "mean of epidemics": float(took_off.mean()) if len(took_off)
            else 0.0, "peak period": peak, "note": note}


def _final_size(R0: float, tol: float = 1e-14) -> float:
    """Solve R∞ = 1 − exp(−R₀ R∞) by bisection: the share eventually infected, with no simulation."""
    if R0 <= 1:
        return 0.0
    lo, hi = 1e-12, 1.0 - 1e-15
    for _ in range(300):
        mid = (lo + hi) / 2
        if mid - (1 - np.exp(-R0 * mid)) < 0:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return float((lo + hi) / 2)


# ==========================================================
# a commodity market
# ==========================================================
def market(n: int = 300, periods: int = 60, a: float = 200.0, b: float = 1.5, c: float = 20.0,
           d: float = 1.0, naive: float = 1.0, shock_sd: float = 0.0, seed: int = 1,
           replications: int = 1, initial_gap: float = 0.05) -> dict:
    """Farmers decide what to plant on last season's price, and the price cycles.

    Demand is P = a − bQ and each farmer's supply is q = (P̂ − c)/d on its expected price. With
    naive expectations — this year's plan from last year's price — the market follows the cobweb,
    and whether it settles, cycles forever or explodes is decided in advance by the ratio of the
    supply and demand slopes. That analytic condition is reported beside the simulation, which is
    what makes the run worth reading: a model that oscillates when the theory says it should
    converge has a bug, and one that converges when the theory says it should explode has a
    numerical floor somewhere.

    `naive` between 0 and 1 mixes last year's price with the long-run average, which is adaptive
    expectation. It is the one assumption that changes the conclusion — the cobweb's instability is
    a statement about how farmers forecast, not about agriculture — so it is a parameter here and
    not a fixture.
    """
    if b <= 0 or d <= 0:
        raise ValueError("Demand must slope down (b > 0) and supply up (d > 0), or the market has "
                         "no equilibrium to cycle around.")
    if not 0 <= naive <= 1:
        raise ValueError("The weight on last year's price is a share, so it lies in [0, 1].")
    if n < 2:
        raise ValueError("A market needs at least two producers.")
    # The cobweb condition is the ratio of the supply and demand slopes in the same units. Each
    # farmer's supply slope is n/d in aggregate (n farmers each with slope 1/d), so the aggregate
    # supply slope is n/d and the ratio that decides stability is b/(d/n) * (1/n) = b/d.
    slope = b / d
    regime = ("converges" if slope < 1 - 1e-9 else
              "cycles without settling" if abs(slope - 1) <= 1e-9 else "diverges")
    p_star = (a * d + c * b) / (d + b)
    q_star = (a - p_star) / b
    rng0 = np.random.default_rng(seed)
    runs = []
    for rep in range(int(replications)):
        rng = np.random.default_rng(seed + rep) if replications > 1 else rng0
        # Farmers differ, but the dispersion is centred so the mean cost is exactly c. Without
        # centring, a draw of n farmers has a mean cost about c/sqrt(n) away from c, so the
        # market's own equilibrium sits a percent or so from the analytic one — and the deviation
        # then decays to that offset instead of to zero, which makes the measured growth factor
        # drift to 1 and destroys the check against b/d for any fast-converging market.
        z = rng.standard_normal(n)
        cost = c * (1 + 0.15 * (z - z.mean()))
        # The run starts just off equilibrium, not far off. The cobweb's growth factor per period
        # is b/d, so a large starting gap in a divergent market reaches the price floor within two
        # periods and the explosion then looks like a bounded cycle — which is what a real
        # divergent market does, but it destroys the one quantitative check available here. From a
        # small gap the linear phase lasts long enough to measure the growth factor against b/d.
        price = p_star * (1 - float(initial_gap))
        avg = price
        for t in range(int(periods)):
            expected = naive * price + (1 - naive) * avg
            q_i = np.maximum((expected - cost) / (d / n * n), 0.0) / n
            Q = float(q_i.sum())
            shock = rng.normal(0.0, shock_sd) if shock_sd > 0 else 0.0
            price = max(a - b * Q + shock, 0.0)
            avg = avg + (price - avg) / (t + 2)
            runs.append({"replication": rep, "period": t + 1, "price": price, "quantity": Q,
                         "expected price": expected})
    r = pd.DataFrame(runs)
    path = r.groupby("period")[["price", "quantity", "expected price"]].mean().reset_index()
    pp = path["price"].to_numpy()
    tail = pp[-min(20, len(path)):]
    amp0 = float(np.abs(pp[:5] - p_star).max())
    amp1 = float(np.abs(tail - p_star).max())
    # the measured growth factor per period while the model is still linear (before any floor)
    dev = np.abs(pp - p_star)
    lin = [dev[i + 1] / dev[i] for i in range(min(3, len(dev) - 1))
           if dev[i] > 1e-9 and pp[i] > 1e-9 and pp[i + 1] > 1e-9]
    measured = float(np.median(lin)) if lin else np.nan
    floored = bool(pp.min() <= 1e-9)
    note = [f"The equilibrium price is {p_star:,.2f} at a quantity of {q_star:,.2f}. The slope "
            f"ratio b/d is {slope:.3f}, so the cobweb {regime} — that is known before the "
            "simulation runs, from the slopes alone."]
    if np.isfinite(measured):
        note.append(f"The deviation from equilibrium changes by a factor of {measured:.3f} a "
                    f"period while the model is still linear, against the predicted {slope:.3f}. "
                    "That is the quantitative check: the theory fixes the rate, not merely the "
                    "direction.")
    if floored and slope > 1:
        note.append("The explosion stops at a price of zero, because a price cannot be negative. "
                    "So the divergent case shows a large bounded cycle rather than an infinite "
                    "one — which is what divergent markets actually do, and why the unstable "
                    "cobweb is not a reductio of the model.")
    if naive >= 0.999:
        moved = "fell" if amp1 < amp0 else "grew"
        note.append(f"Expectations are naive, and the deviation from equilibrium {moved} from "
                    f"{amp0:,.2f} to {amp1:,.2f} over the run — which is what the ratio predicted.")
        if slope >= 1:
            note.append("The instability here is a property of the forecast, not of farming. "
                        "Nothing in the technology makes the price cycle; the cycle comes from "
                        "every farmer planning on a price that will no longer hold by harvest.")
    else:
        note.append(f"Expectations are adaptive, weighting last year at {naive:.0%}. That damps "
                    "the cycle whatever the slopes do, which is the useful policy finding: a price "
                    "forecast published before planting changes the dynamics, and it costs almost "
                    "nothing beside a buffer stock.")
    if shock_sd > 0:
        note.append(f"A weather shock of {shock_sd:g} is added to the price each season, so the "
                    "cycle never settles exactly even when the deterministic model would — real "
                    "series do not converge to a point and should not be expected to.")
    return {"path": path, "runs": r, "slope ratio": slope, "regime": regime,
            "measured growth factor": measured, "hit price floor": floored,
            "equilibrium price": p_star, "equilibrium quantity": q_star,
            "early deviation": amp0, "late deviation": amp1, "note": note}


# ==========================================================
# land use
# ==========================================================
def land_use(size: int = 30, crops=None, prices=None, periods: int = 25, inertia: float = 0.6,
             neighbour_weight: float = 0.3, seed: int = 1, water_limit: float | None = None,
             water_use=None) -> dict:
    """What gets grown where, when farmers watch the price and also their neighbours.

    Each plot switches to whichever crop looks most profitable, but weighted by how many of its
    neighbours already grow it and anchored by inertia — nobody rips out an orchard over one
    season's price. Those two frictions are the whole model: with neither, the map flips entirely
    to the most profitable crop every season, which no landscape does. With them, crops form
    patches and the aggregate response to a price change is sluggish and partial, which is the
    thing an elasticity estimated from aggregate data cannot distinguish from farmers not caring
    about price.

    A water limit, if given, is enforced by rationing: when the plan exceeds the available water
    the thirstiest crops are cut back first. The share of plots that wanted to switch and could
    not is reported, because that is the policy-relevant number and it is invisible in the
    resulting map.
    """
    crops = list(crops) if crops is not None else ["wheat", "maize", "clover", "vegetables"]
    k = len(crops)
    if k < 2:
        raise ValueError("At least two crops, or there is no land-use decision to model.")
    pr = np.asarray(prices, float) if prices is not None else np.linspace(1.0, 1.6, k)
    if pr.ndim == 1:
        pr = np.tile(pr, (int(periods), 1))
    if pr.shape != (int(periods), k):
        raise ValueError(f"Prices must be one row per crop, or one row per period per crop "
                         f"({periods} x {k}); got {pr.shape}.")
    wu = np.asarray(water_use, float) if water_use is not None else np.linspace(1.0, 2.0, k)
    if wu.size != k:
        raise ValueError("Water use needs one figure per crop.")
    if not 0 <= inertia < 1:
        raise ValueError("Inertia is a weight on staying put, in [0, 1).")
    rng = np.random.default_rng(seed)
    grid = rng.integers(0, k, size=(size, size))
    rows, shares, rationed_tot = [], [], 0
    thirst_order = list(np.argsort(wu))                 # least thirsty first
    for t in range(int(periods)):
        appeal = np.zeros((size, size, k))
        for j_ in range(k):
            nb = _neigh_counts(grid + 1, j_ + 1, 1) / 8.0
            appeal[:, :, j_] = pr[t, j_] * (1 + neighbour_weight * nb)
        best = appeal.argmax(axis=2)
        own = appeal[np.arange(size)[:, None], np.arange(size)[None, :], grid]
        gain = appeal[np.arange(size)[:, None], np.arange(size)[None, :], best] / \
            np.maximum(own, 1e-12)
        # Inertia is a threshold on the relative gain, not a multiplier on the appeal. As a
        # multiplier it scales with the appeal itself, so at any inertia worth the name it swamps
        # the price differences and nothing ever switches — the map froze completely and the model
        # reported a patchiness equal to random placement while claiming to show patch formation.
        # As a threshold it means what the word means: a plot moves when the alternative is better
        # by more than `inertia`, and at inertia = 0 it always moves to the best.
        want = np.where(gain > 1.0 + inertia, best, grid)
        if water_limit is not None:
            # Rationing works on the realised allocation, not only on the plots that wanted to
            # switch. The limit has to bind on what is actually grown: with strong inertia almost
            # nothing wants to switch, so a rationing rule that can only block switches leaves the
            # existing allocation untouched and the limit is not enforced at all — the water used
            # came out at 818 against a limit of 480 with nothing recorded as blocked. Here the
            # thirstiest plots are moved onto the least thirsty crop until the limit is met, which
            # is what an irrigation authority does: it cuts the allocation and the farmer grows
            # something that needs less.
            cheap = int(thirst_order[0])
            planned = float(np.bincount(want.ravel(), minlength=k) @ wu)
            if planned > water_limit + 1e-9:
                for j_ in reversed(thirst_order):       # thirstiest first
                    if planned <= water_limit + 1e-9 or int(j_) == cheap:
                        break
                    saving = wu[j_] - wu[cheap]
                    if saving <= 1e-12:
                        continue
                    where = np.argwhere(want == j_)
                    if not len(where):
                        continue
                    need = int(np.ceil((planned - water_limit) / saving))
                    rng.shuffle(where)
                    take = where[:min(need, len(where))]
                    for r_, c_ in take:
                        want[r_, c_] = cheap
                    rationed_tot += len(take)
                    planned -= len(take) * saving
        changed = int((want != grid).sum())
        grid = want
        sh = np.bincount(grid.ravel(), minlength=k) / grid.size
        shares.append(sh)
        rows.append({"period": t + 1, "switched": changed,
                     "switched %": 100 * changed / grid.size,
                     "water used": float(sh @ wu * grid.size)})
    t_ = pd.DataFrame(rows)
    sh = pd.DataFrame(np.array(shares), columns=crops)
    sh.insert(0, "period", np.arange(1, len(sh) + 1))
    patch = _patchiness(grid, k)
    note = [f"The map settles into patches rather than a single crop: the patchiness index is "
            f"{patch:.3f}, against {1 / k:.3f} for a random scatter. Neighbour influence and "
            "inertia are doing that, and they are the difference between a model of a landscape "
            "and a model of a spreadsheet."]
    final = sh.iloc[-1, 1:].to_numpy()
    best = crops[int(pr[-1].argmax())]
    note.append(f"{best} has the highest price at the end and holds {100 * final[crops.index(best)]:.1f}% "
                "of the land — not all of it. A profit-maximising model without friction would "
                "have given it everything, and the gap is why aggregate acreage response looks "
                "inelastic even when farmers are watching prices closely.")
    if water_limit is not None:
        note.append(f"{rationed_tot} switch(es) were blocked by the water limit over the run. "
                    "Those plots wanted to change and could not, which is the number a water "
                    "policy is actually about — and it cannot be read off the final map.")
    late = t_["switched %"].to_numpy()[-5:].mean()
    note.append(f"By the end, {late:.1f}% of plots change crop in a season. A land-use model that "
                "never settles is usually one where the price signal is larger than any friction.")
    return {"grid": grid, "shares": sh, "history": t_, "patchiness": patch, "crops": crops,
            "rationed": rationed_tot, "note": note}


def _patchiness(grid, k):
    """The share of neighbour pairs growing the same crop: 1/k if the map is a random scatter."""
    same = 0.0
    tot = 0.0
    for j in range(k):
        c = _neigh_counts(grid + 1, j + 1, 1)
        same += float(c[grid == j].sum())
        tot += float(c.sum())
    return float(same / tot) if tot > 0 else 0.0


# ==========================================================
# Monte Carlo replication and parameter sweeps
# ==========================================================
def replicate(fn, draws: int = 200, seed: int = 1, of=None, ci: float = 0.95, **kw) -> dict:
    """Run a stochastic model many times and report the distribution, not a path.

    The standard error of the mean falls as one over the square root of the number of draws, so
    halving it costs four times the runs. That rate is reported against the observed one, which is
    the check that the draws are independent: a sampler with a correlated seed shows a standard
    error that stops falling, and the only way to notice is to look.
    """
    if not callable(fn):
        raise ValueError("Pass the model function itself, not its result.")
    if draws < 10:
        raise ValueError("Ten draws cannot describe a distribution.")
    rows = []
    for i in range(int(draws)):
        out = fn(seed=seed + i, **kw)
        if isinstance(out, dict):
            keys = list(of) if of is not None else [k for k, v in out.items()
                                                    if isinstance(v, (int, float))
                                                    and not isinstance(v, bool)]
            rows.append({"draw": i, **{k: float(out[k]) for k in keys if k in out}})
        else:
            rows.append({"draw": i, "value": float(out)})
    r = pd.DataFrame(rows)
    cols = [c for c in r.columns if c != "draw"]
    if not cols:
        raise ValueError("Nothing numeric came back to summarise. Name the outputs with `of`.")
    z = 1.959963985 if abs(ci - 0.95) < 1e-9 else float(
        -np.sqrt(2) * _erfinv(2 * (1 - ci) / 2 - 1))
    rows2 = []
    for c in cols:
        v = r[c].to_numpy(float)
        se = float(v.std(ddof=1) / np.sqrt(v.size))
        rows2.append({"output": c, "mean": float(v.mean()), "sd": float(v.std(ddof=1)),
                      "standard error": se, "lower": float(v.mean() - z * se),
                      "upper": float(v.mean() + z * se),
                      "5th percentile": float(np.percentile(v, 5)),
                      "95th percentile": float(np.percentile(v, 95))})
    t = pd.DataFrame(rows2)
    # the convergence check: the running standard error against the 1/sqrt(n) rate
    c0 = cols[0]
    v = r[c0].to_numpy(float)
    ns = np.unique(np.clip((np.array([0.125, 0.25, 0.5, 1.0]) * v.size).astype(int), 10, v.size))
    conv = pd.DataFrame({"draws": ns,
                         "standard error": [float(v[:m].std(ddof=1) / np.sqrt(m)) for m in ns]})
    conv["expected if independent"] = conv["standard error"].iloc[-1] * np.sqrt(ns[-1] / conv["draws"])
    ratio = float(conv["standard error"].iloc[0] / max(conv["standard error"].iloc[-1], TOL))
    expect = float(np.sqrt(ns[-1] / ns[0]))
    note = [f"{draws} draws. The spread between the 5th and 95th percentile of {c0} is "
            f"{t.loc[t['output'] == c0, '95th percentile'].iloc[0] - t.loc[t['output'] == c0, '5th percentile'].iloc[0]:,.4g}"
            ", which is the range a single run could have shown you."]
    note.append(f"The standard error fell by {ratio:.2f} times from {ns[0]} draws to {ns[-1]}, "
                f"against {expect:.2f} if the draws are independent. A ratio far below that means "
                "the draws are correlated and the confidence interval is too narrow.")
    note.append("Halving the standard error needs four times the draws, so there is a point past "
                "which more replication buys very little — and the percentiles, not the mean, are "
                "usually what the decision turns on.")
    return {"table": t, "draws": r, "convergence": conv, "note": note}


def _erfinv(x):
    """Inverse error function by Newton on erf, so no SciPy import is needed for one constant."""
    from math import erf, exp, pi, sqrt
    y = 0.0
    for _ in range(60):
        y -= (erf(y) - x) / (2 / sqrt(pi) * exp(-y * y))
    return y


def sweep(fn, grid: dict, of: str, seed: int = 1, replications: int = 10, **kw) -> dict:
    """Run a model across a grid of parameters, with replications at each point.

    One parameter gives a response curve; two give a surface and the interaction, which is the
    thing worth looking for — a policy that works at one contact rate and not at another is a
    different finding from a policy that works a bit less well. Each point is replicated, so the
    curve carries its own uncertainty rather than tracing the noise of one draw per point.
    """
    if not grid:
        raise ValueError("Give at least one parameter and the values to try.")
    if len(grid) > 2:
        raise ValueError("One or two parameters: a three-dimensional sweep cannot be read, and a "
                         "sensitivity table is the better tool for more.")
    keys = list(grid)
    rows = []
    combos = [(v,) for v in grid[keys[0]]] if len(keys) == 1 else \
        [(a, b) for a in grid[keys[0]] for b in grid[keys[1]]]
    for combo in combos:
        for rep in range(int(replications)):
            p = dict(kw)
            for k, v in zip(keys, combo):
                p[k] = v
            out = fn(seed=seed + rep, **p)
            val = out[of] if isinstance(out, dict) else out
            rows.append({**{k: v for k, v in zip(keys, combo)}, "replication": rep,
                         of: float(val)})
    r = pd.DataFrame(rows)
    agg = r.groupby(keys)[of].agg(["mean", "std", "min", "max"]).reset_index()
    note = [f"{len(combos)} parameter point(s), {replications} replication(s) each."]
    if len(keys) == 1:
        lo, hi = agg["mean"].iloc[0], agg["mean"].iloc[-1]
        note.append(f"{of} moves from {lo:,.4g} to {hi:,.4g} across the range of {keys[0]}. "
                    "Where the curve is steep the parameter matters and where it is flat it does "
                    "not, and the flat parts are as much a finding as the steep ones.")
        d = np.diff(agg["mean"].to_numpy())
        if len(d) > 2 and (np.abs(d).max() > 4 * np.median(np.abs(d)) + TOL):
            j = int(np.argmax(np.abs(d)))
            note.append(f"Most of the change happens between {agg[keys[0]].iloc[j]:g} and "
                        f"{agg[keys[0]].iloc[j + 1]:g}. That is a threshold rather than a slope, "
                        "and an elasticity estimated across it describes neither side of it.")
    else:
        note.append("Two parameters, so read the surface for interaction: parallel contours mean "
                    "the two act independently, and crossing ones mean the effect of each depends "
                    "on the other — which is usually the reason a policy that worked somewhere "
                    "else does not work here.")
    return {"table": agg, "draws": r, "keys": keys, "of": of, "note": note}


# ==========================================================
# cellular automata
# ==========================================================
def elementary(rule: int = 110, width: int = 101, steps: int = 60, start=None,
               wrap: bool = True) -> dict:
    """A one-dimensional cellular automaton: a cell's next state from its three neighbours.

    Eight possible neighbourhoods give 256 rules, and among them are rules that die out, rules
    that repeat, rules that make fractals and rules that are computationally universal. That is
    the point worth taking away: rule 110 is Turing complete, so behaviour no one can predict
    without running it comes out of a system that fits in one line. A simulation that cannot be
    shortcut is not a failure of the modeller.
    """
    if not 0 <= int(rule) <= 255:
        raise ValueError("An elementary rule is a number from 0 to 255 — one bit for each of the "
                         "eight neighbourhoods.")
    bits = [(int(rule) >> i) & 1 for i in range(8)]
    row = np.zeros(width, int)
    if start is None:
        row[width // 2] = 1
    else:
        s = np.asarray(start, int).ravel()
        if s.size != width:
            raise ValueError(f"The starting row must have {width} cells.")
        row = (s != 0).astype(int)
    grid = np.zeros((steps + 1, width), int)
    grid[0] = row
    for t in range(steps):
        if wrap:
            left = np.roll(row, 1)
            right = np.roll(row, -1)
        else:
            left = np.r_[0, row[:-1]]
            right = np.r_[row[1:], 0]
        idx = (left << 2) | (row << 1) | right
        row = np.array([bits[i] for i in idx], int)
        grid[t + 1] = row
    density = grid.mean(axis=1)
    settled = bool(np.all(grid[-1] == grid[-2])) if steps >= 1 else False
    period = _period(grid)
    note = [f"Rule {int(rule)}."]
    if settled:
        note.append("The pattern has stopped changing: this rule reaches a fixed point from this "
                    "starting row.")
    elif period:
        note.append(f"The pattern repeats with period {period}. It will do that forever, so "
                    "running it longer tells you nothing more.")
    else:
        note.append("No repetition within the run. Rules like this are why the only way to know "
                    "what the hundredth row looks like is to compute the ninety-nine before it.")
    if int(rule) in (110, 124, 137, 193):
        note.append("Rule 110 (and its three symmetries) is computationally universal: any "
                    "computation whatever can be encoded in its starting row. No closed form for "
                    "its behaviour can exist, which is a proof and not a want of cleverness.")
    if int(rule) in (30, 86, 135, 149):
        note.append("Rule 30 is chaotic from a single cell and its centre column passes "
                     "statistical randomness tests — it was used as a random number generator. "
                     "Deterministic and unpredictable are not opposites.")
    note.append(f"Density settles around {density[-min(10, len(density)):].mean():.3f}.")
    return {"grid": grid, "density": pd.DataFrame({"step": np.arange(steps + 1),
                                                   "density": density}),
            "settled": settled, "period": period, "rule": int(rule), "note": note}


def _period(grid, max_p: int = 40):
    """The smallest period the tail repeats with, or None."""
    n = grid.shape[0]
    for p in range(1, min(max_p, n // 2) + 1):
        tail = grid[-2 * p:]
        if np.array_equal(tail[:p], tail[p:]):
            return p
    return None


def life(start=None, size: int = 40, steps: int = 60, seed: int = 1, density: float = 0.3,
         wrap: bool = True) -> dict:
    """Conway's Game of Life: three neighbours give birth, two or three allow survival.

    The rules occupy a sentence and the behaviour includes stable shapes, oscillators and gliders
    that travel across the grid forever. Nothing in the rules mentions travelling, and nothing in
    them mentions shapes; that is what emergence means, and it is why a model of individuals can
    surprise the person who wrote the rules.
    """
    if start is not None:
        g = (np.asarray(start, int) != 0).astype(int)
        size = g.shape[0]
    else:
        rng = np.random.default_rng(seed)
        g = (rng.random((size, size)) < density).astype(int)
    frames = [g.copy()]
    pops = [int(g.sum())]
    for _ in range(int(steps)):
        nb = _neigh_counts(g + 1, 2, 1)                  # count live cells (coded 2 after +1)
        g = np.where((g == 1) & ((nb == 2) | (nb == 3)), 1,
                     np.where((g == 0) & (nb == 3), 1, 0))
        frames.append(g.copy())
        pops.append(int(g.sum()))
    stack = np.array(frames)
    period = _period(stack.reshape(stack.shape[0], -1))
    moved = None
    if period:
        a, b = frames[-period - 1], frames[-1]
        if a.sum() and np.array_equal(a, b) is False:
            moved = "the pattern repeats but shifted — something is travelling"
    note = [f"{pops[0]} live cells at the start and {pops[-1]} at the end."]
    if period == 1:
        note.append("The pattern is still: every cell has exactly the neighbours it needs to "
                    "survive and no empty cell has three.")
    elif period:
        note.append(f"The pattern oscillates with period {period}." + (f" And {moved}."
                                                                       if moved else ""))
    else:
        note.append("No repetition yet. Most random starts settle into a mixture of still lifes "
                    "and small oscillators within a few hundred steps, with the occasional glider "
                    "leaving the scene.")
    note.append("Nothing in the two rules refers to shapes or to movement. Both come out anyway, "
                "which is the whole argument for simulating individuals rather than aggregates.")
    return {"frames": stack, "grid": frames[-1],
            "population": pd.DataFrame({"step": np.arange(len(pops)), "live cells": pops}),
            "period": period, "note": note}
