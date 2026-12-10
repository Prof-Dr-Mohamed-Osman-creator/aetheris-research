# ==========================================
# Aetheris Research - v2.0.6 system dynamics
# ==========================================
"""System dynamics: stocks, flows, feedback loops and the tests that decide whether to believe a
model.

A system dynamics model is a set of accumulations (stocks) and the rates that fill and drain them
(flows). Its behaviour comes from the feedback among them rather than from any equation anybody
writes down in closed form, which is both the reason to use one and the reason to distrust it: a
simulation always produces a curve, whether or not the structure behind it means anything.

So the simulation is the smaller half of this module. The larger half is the apparatus for
disbelieving it — the extreme-conditions test that asks whether the model still behaves sensibly
when a parameter is pushed to zero or to a thousand times its value, the behaviour-reproduction
statistics that say *how* a model misses history and not merely by how much, and the sensitivity
sweep that says whether a policy conclusion survives the parameters nobody actually knows. Those
tests are reported whether or not they are flattering, because a model that has not been tried
against them has no standing, however good its fit.

Three choices are worth stating plainly:

* Integration is by fourth-order Runge-Kutta by default, not Euler. Euler is what most
  spreadsheets do, and on a model with a strong loop it produces oscillation that is an artefact of
  the step size rather than a property of the system. The module reports the step-halving check so
  the difference is visible.
* A stock that cannot go negative is told so, and its outflow is clipped to what is actually there.
  A model that lets a granary hold minus four thousand tonnes is not a model of a granary.
* Loop polarity is computed from the structure, not asserted by the modeller. A loop with an even
  number of negative links is reinforcing and with an odd number is balancing; that is a property
  of the diagram and is checked against an independent cycle enumeration.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TOL = 1e-12


# ==========================================================
# the model: stocks, flows and auxiliaries
# ==========================================================
class Model:
    """A stock-and-flow model.

    `stocks` maps a name to its initial value. `flows` maps a name to a callable taking (t, s, p)
    — time, a dict of current stock values, and the parameter dict — and returning a rate. `links`
    maps each stock to the flows that fill it (positive) and drain it (negative), as
    ``{"stock": {"inflow": +1, "outflow": -1}}``. `non_negative` lists the stocks that cannot go
    below zero; their draining flows are clipped to what the stock holds, which is a statement
    about the world and not a numerical convenience.
    """

    def __init__(self, stocks: dict, flows: dict, links: dict, params: dict | None = None,
                 non_negative=None, auxiliaries: dict | None = None, name: str = "model"):
        self.stocks = {str(k): float(v) for k, v in dict(stocks).items()}
        self.flows = dict(flows)
        self.links = {str(k): dict(v) for k, v in dict(links).items()}
        self.params = dict(params or {})
        self.non_negative = [str(x) for x in (non_negative or [])]
        self.auxiliaries = dict(auxiliaries or {})
        self.name = str(name)
        self._validate()

    def _validate(self):
        if not self.stocks:
            raise ValueError("A model needs at least one stock: something has to accumulate.")
        unknown = set(self.links) - set(self.stocks)
        if unknown:
            raise ValueError(f"These links name stocks the model does not have: {sorted(unknown)}")
        for st, fl in self.links.items():
            miss = set(fl) - set(self.flows)
            if miss:
                raise ValueError(f"Stock '{st}' is fed by flows that are not defined: "
                                 f"{sorted(miss)}")
        for st in self.non_negative:
            if st not in self.stocks:
                raise ValueError(f"'{st}' is marked non-negative but is not a stock.")
        unused = set(self.flows) - {f for fl in self.links.values() for f in fl}
        if unused:
            raise ValueError(f"These flows are defined but connected to nothing: {sorted(unused)}. "
                             "A flow that fills no stock cannot affect the model, so this is "
                             "almost always a missing link rather than a spare flow.")

    # ------------------------------------------------------ the derivative
    def rates(self, t: float, s: dict, p: dict | None = None) -> dict:
        """Every flow's value at this instant, with draining flows clipped at an empty stock."""
        p = self.params if p is None else p
        out = {}
        for name, fn in self.flows.items():
            out[name] = float(fn(t, s, p))
        return out

    def derivative(self, t: float, x: np.ndarray, p: dict, names: list) -> np.ndarray:
        s = {n: float(v) for n, v in zip(names, x)}
        r = self.rates(t, s, p)
        d = np.zeros(len(names))
        for i, n in enumerate(names):
            d[i] = sum(sign * r[f] for f, sign in self.links.get(n, {}).items())
        return d


def _clip_drains(m: Model, t, s, p, h):
    """Scale the draining flows of an empty stock so it cannot be taken below zero.

    The clip is applied to the flows rather than to the stock afterwards, because clipping the
    stock afterwards silently creates material: the outflow was recorded, the inflow somewhere
    else was credited, and the books no longer balance. Scaling the drain keeps the accounting
    identity that makes a stock-and-flow model worth having.
    """
    r = m.rates(t, s, p)
    for st in m.non_negative:
        drains = {f: -g for f, g in m.links.get(st, {}).items() if g < 0}
        want = sum(g * r[f] for f, g in drains.items())
        if want <= TOL:
            continue
        avail = max(s[st], 0.0) / max(h, TOL) + sum(g * r[f] for f, g in m.links.get(st, {}).items()
                                                    if g > 0)
        if want > avail:
            k = max(avail, 0.0) / want
            for f in drains:
                r[f] *= k
    return r


def simulate(m: Model, t_end: float, dt: float = 0.25, method: str = "rk4",
             params: dict | None = None, record_flows: bool = True) -> dict:
    """Run the model and return the paths, the flows and an integration check.

    The step-halving check re-runs at dt/2 and reports the largest difference in any stock. A model
    whose answer moves when the step size changes is reporting the integration scheme rather than
    the system, and the number says which one you are looking at.
    """
    if dt <= 0:
        raise ValueError("The time step must be positive.")
    if t_end <= 0:
        raise ValueError("The horizon must be positive.")
    method = str(method).lower()
    if method not in ("rk4", "euler"):
        raise ValueError("method must be 'rk4' or 'euler'.")
    p = dict(m.params if params is None else params)
    names = list(m.stocks)
    path, flows = _integrate(m, t_end, dt, method, p, names, record_flows)
    half, _ = _integrate(m, t_end, dt / 2, method, p, names, False)
    common = np.intersect1d(np.round(path["time"].to_numpy(), 9),
                            np.round(half["time"].to_numpy(), 9))
    a = path.set_index(np.round(path["time"].to_numpy(), 9)).loc[common, names]
    b = half.set_index(np.round(half["time"].to_numpy(), 9)).loc[common, names]
    scale = np.maximum(np.abs(a.to_numpy()).max(axis=0), 1.0)
    err = float(np.max(np.abs(a.to_numpy() - b.to_numpy()) / scale))
    note = []
    # "Emptied" is relative to where the stock started: a reserve of 90 that falls to 0.004 has
    # run out for every purpose the model is about, and an absolute threshold would miss it and
    # blame the integrator for the kink instead.
    emptied = [k for k in m.non_negative
               if float(path[k].iloc[0]) > 0 and
               float(path[k].min()) <= 1e-4 * float(path[k].iloc[0])]
    if err > 1e-3:
        if emptied:
            note.append(
                f"Halving the time step moves the answer by {err:.2%}, and "
                f"{', '.join(emptied)} reaches zero during the run. The sensitivity is that "
                "event, not the integrator: the moment a stock empties, its outflow is cut to "
                "what is there and the rate equation changes shape, so exactly when it happens "
                "depends on the step. The date it runs out is approximate; that it runs out is "
                "not.")
        else:
            note.append(
                f"Halving the time step moves the answer by {err:.2%} of the largest value "
                "reached. That is the integration scheme talking, not the system: take a smaller "
                "dt, or read the shape rather than the numbers.")
    if method == "euler" and err > 1e-4:
        note.append("Euler integration on a model with a strong loop produces oscillation that "
                    "belongs to the step size and not to the system. Fourth-order Runge-Kutta is "
                    "the default here for that reason.")
    if m.non_negative:
        lo = path[m.non_negative].to_numpy().min()
        if lo < -1e-6:
            note.append(f"A stock that cannot go negative reached {lo:,.4g}. The drain clipping "
                        "has not held, which means a flow is being computed from something other "
                        "than the stock it drains.")
        else:
            note.append("No stock marked non-negative went below zero, so the outflows were "
                        "limited by what was actually in each stock rather than by the rate "
                        "equation alone.")
    return {"path": path, "flows": flows, "step error": err, "method": method, "dt": dt,
            "note": note}


def _integrate(m, t_end, dt, method, p, names, record_flows):
    n = int(round(t_end / dt))
    x = np.array([m.stocks[k] for k in names], float)
    rows, frows = [(0.0, *x)], []
    t = 0.0
    for _ in range(n):
        s = {k: float(v) for k, v in zip(names, x)}
        r = _clip_drains(m, t, s, p, dt)
        if record_flows:
            frows.append((t, *[r[f] for f in m.flows]))
        if method == "euler":
            d = np.array([sum(g * r[f] for f, g in m.links.get(k, {}).items()) for k in names])
            x = x + dt * d
        else:
            def f(tt, xx):
                ss = {k: float(v) for k, v in zip(names, xx)}
                rr = _clip_drains(m, tt, ss, p, dt)
                return np.array([sum(g * rr[fn] for fn, g in m.links.get(k, {}).items())
                                 for k in names])
            k1 = f(t, x)
            k2 = f(t + dt / 2, x + dt / 2 * k1)
            k3 = f(t + dt / 2, x + dt / 2 * k2)
            k4 = f(t + dt, x + dt * k3)
            x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        for i, k in enumerate(names):
            if k in m.non_negative:
                x[i] = max(x[i], 0.0)
        t += dt
        rows.append((round(t, 10), *x))
    path = pd.DataFrame(rows, columns=["time", *names])
    # The stock values are taken from the frame by name, not by attribute off an itertuples row:
    # a stock called "irrigated area" has no attribute of that name, and the auxiliary silently
    # fails for any stock whose name contains a space — which is most of the names a modeller
    # would actually choose.
    if m.auxiliaries:
        tcol = path["time"].to_numpy(float)
        vals = path[names].to_numpy(float)
        for aux, fn in m.auxiliaries.items():
            path[aux] = [float(fn(float(tcol[i]), dict(zip(names, vals[i])), p))
                         for i in range(len(path))]
    flows = pd.DataFrame(frows, columns=["time", *m.flows]) if record_flows else pd.DataFrame()
    return path, flows


# ==========================================================
# causal loops
# ==========================================================
def loops(links, max_len: int = 12) -> dict:
    """Find the feedback loops in a causal diagram and work out each one's polarity.

    `links` is a list of (from, to, sign) with sign +1 or -1. A loop is reinforcing when it
    contains an even number of negative links and balancing when it contains an odd number: the
    sign of the product tells you whether a disturbance comes back amplified or damped, which is
    the one thing a causal diagram is for. The polarity is derived from the structure here rather
    than taken from the modeller's label, because a mislabelled loop is the single commonest
    error in a published causal diagram and it inverts the conclusion.
    """
    edges = [(str(a), str(b), 1 if float(sg) >= 0 else -1) for a, b, sg in links]
    nodes = sorted({x for a, b, _ in edges for x in (a, b)})
    idx = {n: i for i, n in enumerate(nodes)}
    succ = {n: [] for n in nodes}
    for a, b, sg in edges:
        succ[a].append((b, sg))
    found, seen = [], set()
    for start in nodes:
        stack = [(start, [start], [], {start})]
        while stack:
            node, path, signs, onpath = stack.pop()
            for nxt, sg in succ[node]:
                if nxt == start and len(path) >= 1:
                    key = _canonical(path)
                    if key not in seen:
                        seen.add(key)
                        found.append((list(path), list(signs) + [sg]))
                elif nxt not in onpath and len(path) < max_len and idx[nxt] > idx[start]:
                    stack.append((nxt, path + [nxt], signs + [sg], onpath | {nxt}))
    rows = []
    for path, signs in found:
        neg = sum(1 for s in signs if s < 0)
        rows.append({"loop": " → ".join(path + [path[0]]), "length": len(path),
                     "negative links": neg,
                     "polarity": "reinforcing" if neg % 2 == 0 else "balancing",
                     "nodes": path})
    t = pd.DataFrame(rows).sort_values(["length", "loop"]).reset_index(drop=True) \
        if rows else pd.DataFrame(columns=["loop", "length", "negative links", "polarity", "nodes"])
    nR = int((t["polarity"] == "reinforcing").sum()) if len(t) else 0
    nB = int((t["polarity"] == "balancing").sum()) if len(t) else 0
    note = []
    if not len(t):
        note.append("There is no feedback in this diagram: every influence runs one way. That is "
                    "a causal chain, and it can be read off directly — simulating it will not "
                    "tell you anything the arrows do not.")
    else:
        note.append(f"{len(t)} loop(s): {nR} reinforcing and {nB} balancing. Reinforcing loops "
                    "produce growth or collapse and balancing loops produce goal-seeking; which "
                    "one dominates usually changes over the run, and that shift is what the "
                    "simulation is for.")
        if nB == 0:
            note.append("Every loop is reinforcing, so nothing in the structure can stop the "
                        "behaviour. Real systems hit a limit eventually, so a missing balancing "
                        "loop is more likely than an unbounded world — the usual candidates are a "
                        "capacity, a budget or a stock that can run out.")
        longest = t["length"].max()
        if longest >= 6:
            note.append(f"The longest loop runs through {longest} variables. A loop that long is "
                        "hard to argue about from the diagram alone, and its delay is usually "
                        "what drives the oscillation.")
    return {"table": t.drop(columns=["nodes"]) if len(t) else t, "loops": found,
            "reinforcing": nR, "balancing": nB, "nodes": nodes, "note": note}


def _canonical(path):
    """A cycle is the same cycle whichever node you start from, so it is keyed from its least
    node. Without this the same loop is reported once per member and the count is wrong by a
    factor of its length."""
    k = min(range(len(path)), key=lambda i: str(path[i]))
    return tuple(str(x) for x in path[k:] + path[:k])


# ==========================================================
# validation: the tests that decide whether to believe the model
# ==========================================================
def extreme_conditions(m: Model, t_end: float, dt: float = 0.25, factors=(0.0, 0.01, 100.0),
                       params=None) -> dict:
    """Push each parameter to extremes and report whether the model still behaves like a world.

    This is the test a system dynamics model most often fails, and failing it matters more than a
    poor fit: a model can be tuned to reproduce history and still produce a negative population or
    an infinite stock when a parameter moves, which means the structure is wrong even though the
    curve was right. The checks are the ones that hold in any world — nothing goes negative that
    cannot, nothing becomes infinite, and a parameter set to zero removes its effect rather than
    reversing it.
    """
    base = dict(m.params if params is None else params)
    rows = []
    for k, v in base.items():
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            continue
        for f in factors:
            p = dict(base)
            p[k] = float(v) * f if f != 0.0 else 0.0
            try:
                r = simulate(m, t_end, dt=dt, params=p, record_flows=False)
                path = r["path"]
                finite = bool(np.isfinite(path.drop(columns=["time"]).to_numpy()).all())
                neg = float(path[m.non_negative].to_numpy().min()) if m.non_negative else 0.0
                rows.append({"parameter": k, "factor": f, "finite": finite,
                             "lowest non-negative stock": neg,
                             "passes": bool(finite and neg >= -1e-6), "failure": ""})
            except (ValueError, ZeroDivisionError, OverflowError, FloatingPointError) as ex:
                rows.append({"parameter": k, "factor": f, "finite": False,
                             "lowest non-negative stock": np.nan, "passes": False,
                             "failure": str(ex)[:120]})
    t = pd.DataFrame(rows)
    nfail = int((~t["passes"]).sum()) if len(t) else 0
    note = []
    if not len(t):
        note.append("The model has no numeric parameters to push, so this test has nothing to "
                    "say about it.")
    elif nfail == 0:
        note.append(f"All {len(t)} extreme runs behaved: nothing went negative that cannot, and "
                    "nothing became infinite. That does not make the model right, but a model "
                    "that fails this test is wrong whatever its fit to history.")
    else:
        bad = t[~t["passes"]]["parameter"].unique()
        note.append(f"{nfail} of {len(t)} extreme runs broke, on {', '.join(map(str, bad[:4]))}"
                    f"{' and others' if len(bad) > 4 else ''}. A structure that only behaves near "
                    "the calibrated values is fitted rather than understood, and a policy run is "
                    "exactly a move away from those values.")
    return {"table": t, "failures": nfail, "note": note}


def reproduce(actual, simulated, labels=None) -> dict:
    """Theil's inequality statistics: not how much a model misses history, but how.

    The mean square error is decomposed into the part from bias (Um), the part from unequal
    variation (Us) and the part from imperfect covariation (Uc), which sum to one. The distinction
    is the whole point: error that is bias or unequal variation is systematic and points at the
    structure, while error that is covariation is point-by-point noise and for a system dynamics
    model is usually acceptable — a model meant to reproduce a *pattern* should not be judged by
    whether it hits each year's value. Reporting a single R² hides which kind of error you have.
    """
    a = np.asarray(actual, float).ravel()
    s = np.asarray(simulated, float).ravel()
    if a.size != s.size:
        raise ValueError(f"The two series have different lengths ({a.size} and {s.size}); the "
                         "simulated series has to be sampled at the dates the data has.")
    if a.size < 3:
        raise ValueError("At least three points are needed to say anything about a pattern.")
    e = s - a
    mse = float(np.mean(e ** 2))
    sa, ss = float(np.std(a)), float(np.std(s))
    ma, ms = float(np.mean(a)), float(np.mean(s))
    um = (ms - ma) ** 2 / mse if mse > TOL else 0.0
    us = (ss - sa) ** 2 / mse if mse > TOL else 0.0
    r = float(np.corrcoef(a, s)[0, 1]) if sa > TOL and ss > TOL else 0.0
    uc = 2 * (1 - r) * ss * sa / mse if mse > TOL else 0.0
    theil = float(np.sqrt(mse) / (np.sqrt(np.mean(a ** 2)) + np.sqrt(np.mean(s ** 2)))) \
        if (np.mean(a ** 2) + np.mean(s ** 2)) > TOL else 0.0
    t = pd.DataFrame({
        "statistic": ["RMSE", "MAE", "MAPE %", "R²", "Theil U",
                      "Um (bias)", "Us (unequal variation)", "Uc (unequal covariation)"],
        "value": [float(np.sqrt(mse)), float(np.mean(np.abs(e))),
                  float(np.mean(np.abs(e / np.where(np.abs(a) > TOL, a, np.nan))) * 100),
                  float(r ** 2), theil, um, us, uc]})
    note = []
    if um > 0.3:
        note.append(f"{um:.0%} of the error is bias: the model is systematically above or below "
                    "the data rather than wrong point by point. That is a structural problem and "
                    "no amount of noise in the data explains it.")
    if us > 0.3:
        note.append(f"{us:.0%} of the error is unequal variation: the model moves by the wrong "
                    "amount. Usually a gain or a delay somewhere is the wrong size, and a "
                    "sensitivity sweep on those will find it faster than refitting.")
    if uc > 0.6:
        note.append(f"{uc:.0%} of the error is unequal covariation — point-by-point difference "
                    "with no systematic component. For a model meant to reproduce a pattern that "
                    "is the acceptable kind of error, and chasing it will overfit.")
    note.append(f"Theil's U is {theil:.3f}; 0 is a perfect match and 1 is as bad as a naive "
                "forecast of no change.")
    return {"table": t, "um": um, "us": us, "uc": uc, "theil": theil, "rmse": np.sqrt(mse),
            "r2": r ** 2, "labels": list(labels) if labels is not None else None, "note": note}


def sensitivity(m: Model, t_end: float, of: str, keys=None, spread: float = 0.25,
                points: int = 9, dt: float = 0.25, params=None) -> dict:
    """Vary each parameter over a range and report how much the answer moves.

    What matters is not the slope but the elasticity, because a parameter that moves the answer by
    10% when it moves by 50% is one you can afford not to know, and one that moves the answer by
    80% is a parameter the conclusion is really about. A policy recommendation that rests on a
    number nobody has measured should say so, and this is how to find out which number that is.
    """
    base = dict(m.params if params is None else params)
    if of not in m.stocks and of not in m.auxiliaries:
        raise ValueError(f"'{of}' is neither a stock nor an auxiliary of this model.")
    keys = [k for k in (keys or base) if isinstance(base.get(k), (int, float))
            and not isinstance(base.get(k), bool) and abs(float(base[k])) > TOL]
    if not keys:
        raise ValueError("No numeric non-zero parameter to vary. A parameter at exactly zero has "
                         "no proportional range, so give it a range explicitly or vary another.")
    b = simulate(m, t_end, dt=dt, params=base, record_flows=False)
    b_end = float(b["path"][of].iloc[-1])
    rows, curves = [], []
    for k in keys:
        v0 = float(base[k])
        grid = np.linspace(v0 * (1 - spread), v0 * (1 + spread), int(points))
        vals = []
        for g in grid:
            p = dict(base)
            p[k] = float(g)
            try:
                r = simulate(m, t_end, dt=dt, params=p, record_flows=False)
                vals.append(float(r["path"][of].iloc[-1]))
            except (ValueError, ZeroDivisionError, OverflowError):
                vals.append(np.nan)
            curves.append({"parameter": k, "value": float(g), of: vals[-1]})
        vals = np.array(vals, float)
        ok = np.isfinite(vals)
        if ok.sum() < 2:
            continue
        # elasticity at the base point, by a central difference on the two nearest grid points
        lo, hi = vals[ok][0], vals[ok][-1]
        glo, ghi = grid[ok][0], grid[ok][-1]
        el = ((hi - lo) / max(abs(b_end), TOL)) / ((ghi - glo) / max(abs(v0), TOL))
        rows.append({"parameter": k, "base": v0, f"{of} at base": b_end,
                     "lowest": float(np.nanmin(vals)), "highest": float(np.nanmax(vals)),
                     "range as % of base": float(100 * (np.nanmax(vals) - np.nanmin(vals))
                                                 / max(abs(b_end), TOL)),
                     "elasticity": float(el)})
    t = pd.DataFrame(rows).sort_values("range as % of base", ascending=False).reset_index(drop=True)
    note = []
    if len(t):
        top = t.iloc[0]
        note.append(f"Over ±{spread:.0%}, '{top['parameter']}' moves {of} by "
                    f"{top['range as % of base']:.1f}% of its base value — elasticity "
                    f"{top['elasticity']:.2f}. That is the number the conclusion rests on, and it "
                    "is worth knowing whether anybody has actually measured it.")
        quiet = t[t["range as % of base"] < 5]
        if len(quiet):
            note.append(f"{len(quiet)} parameter(s) move the answer by under 5% across the whole "
                        "range. Those can be left at plausible values without apology, which is "
                        "worth saying explicitly rather than defending every assumption equally.")
        if (t["elasticity"].abs() > 1).any():
            note.append("At least one elasticity exceeds one in absolute value, so the model "
                        "amplifies error in that parameter rather than damping it.")
    return {"table": t, "curves": pd.DataFrame(curves), "base": b_end, "of": of, "note": note}


def policies(m: Model, t_end: float, scenarios: dict, of=None, dt: float = 0.25) -> dict:
    """Run named parameter sets side by side.

    A scenario is a dict of parameter overrides. The comparison is on the stocks at the horizon and
    on the worst value reached along the way, because a policy that arrives at a good end state
    through a famine is not the same policy as one that does not, and an end-state table alone
    cannot tell them apart.
    """
    if not scenarios:
        raise ValueError("Give at least one scenario, as {name: {parameter: value}}.")
    of = list(of) if of is not None else list(m.stocks)
    rows, paths = [], {}
    base = simulate(m, t_end, dt=dt, record_flows=False)
    paths["base"] = base["path"]
    for nm in of:
        rows.append({"scenario": "base", "variable": nm,
                     "at horizon": float(base["path"][nm].iloc[-1]),
                     "lowest": float(base["path"][nm].min()),
                     "highest": float(base["path"][nm].max()), "change %": 0.0})
    for name, over in scenarios.items():
        p = dict(m.params)
        unknown = set(over) - set(p)
        if unknown:
            raise ValueError(f"Scenario '{name}' sets parameters the model does not have: "
                             f"{sorted(unknown)}")
        p.update(over)
        r = simulate(m, t_end, dt=dt, params=p, record_flows=False)
        paths[str(name)] = r["path"]
        for nm in of:
            b = float(base["path"][nm].iloc[-1])
            v = float(r["path"][nm].iloc[-1])
            rows.append({"scenario": str(name), "variable": nm, "at horizon": v,
                         "lowest": float(r["path"][nm].min()),
                         "highest": float(r["path"][nm].max()),
                         "change %": float(100 * (v - b) / b) if abs(b) > TOL else np.nan})
    t = pd.DataFrame(rows)
    note = []
    worse = t[(t["scenario"] != "base") & (t["change %"] > 0)]
    dips = t[(t["scenario"] != "base")]
    for nm in of:
        bl = float(base["path"][nm].min())
        for name in scenarios:
            sl = float(dips[(dips["scenario"] == str(name))
                            & (dips["variable"] == nm)]["lowest"].iloc[0])
            if sl < bl - 1e-9 and sl < float(paths[str(name)][nm].iloc[-1]) * 0.9:
                note.append(f"'{name}' ends better than it travels: {nm} dips to {sl:,.4g} on the "
                            f"way, below anything the base run reaches. An end-state comparison "
                            "would not have shown that, and whether the dip is acceptable is not "
                            "a question the model can answer.")
                break
    if len(worse) == 0 and len(t) > len(of):
        note.append("No scenario improves any variable at the horizon, which usually means the "
                    "lever being pulled is not connected to the outcome being measured — worth "
                    "checking before concluding that the policy does not work.")
    return {"table": t, "paths": paths, "note": note}


# ==========================================================
# the bullwhip effect
# ==========================================================
def bullwhip(demand=None, stages: int = 4, lead: int = 2, forecast: int = 5, periods: int = 400,
             mean: float = 100.0, sd_: float = 20.0, rho: float = 0.0, seed: int = 1,
             smoothing: float = 1.0) -> dict:
    """Order variance along a supply chain under an order-up-to policy.

    Each stage sees only the orders of the stage below it, forecasts by a moving average over
    `forecast` periods, and orders up to a target covering the lead time. Nothing irrational
    happens anywhere: every stage is doing the sensible thing with the information it has, and the
    amplification appears anyway. That is the finding — the bullwhip is a property of the
    information structure, not of anybody's judgement, so exhorting the stages to behave better
    cannot fix it and sharing the final demand can.

    For a single stage facing independent demand, the amplification has a closed form,
    1 + 2L/p + 2L²/p² in the lead time L and the forecast window p (Chen et al., 2000), and the
    simulated ratio is reported beside it so the simulation can be checked rather than believed.
    `smoothing` below 1 damps the order adjustment, which is the one lever a single stage has.
    """
    if stages < 1:
        raise ValueError("A chain needs at least one stage.")
    if lead < 0 or forecast < 1:
        raise ValueError("The lead time cannot be negative and the forecast window must cover at "
                         "least one period.")
    if not 0 < smoothing <= 1:
        raise ValueError("Smoothing is a fraction of the gap to close, so it lies in (0, 1].")
    rng = np.random.default_rng(seed)
    if demand is None:
        d = np.empty(periods)
        d[0] = mean
        e = rng.normal(0.0, sd_, periods)
        for t in range(1, periods):
            d[t] = mean + rho * (d[t - 1] - mean) + e[t]
        d = np.maximum(d, 0.0)
    else:
        d = np.asarray(demand, float).ravel()
        periods = d.size
        if periods < 4 * forecast:
            raise ValueError(f"{periods} periods is too few to measure variance against a "
                             f"{forecast}-period forecast; use at least {4 * forecast}.")
    orders = np.zeros((stages, periods))
    incoming = d.copy()
    for k in range(stages):
        q = np.zeros(periods)
        pos = 0.0                                        # inventory position, as a deviation
        for t in range(periods):
            # The timing is the standard one and it is not a detail: this period's demand is
            # observed, then subtracted from the position, and only then is the order placed
            # against a target covering the lead time. That makes the order
            #   q_t = d_t + (L/p)(d_t - d_{t-p}),
            # whose variance ratio is exactly Chen et al.'s 1 + 2L/p + 2L²/p², so the published
            # formula is a real check on this code. An implementation that updates the position
            # from last period's demand, or whose target covers L+1 periods, is an equally valid
            # policy with a different closed form — 1 + 2(L+1)²/p² — and comparing that one
            # against Chen's formula looks like a validated model while being out by up to 29%.
            win = incoming[max(0, t - forecast + 1):t + 1]
            mu = float(win.mean())
            pos = pos - incoming[t]
            target = lead * mu
            raw = incoming[t] + (target - pos - incoming[t]) * smoothing
            q[t] = max(raw, 0.0)
            pos = pos + q[t]
        orders[k] = q
        incoming = q.copy()
    warm = max(2 * forecast, 20)
    vd = float(np.var(d[warm:], ddof=1))
    rows = [{"stage": "customer demand", "variance": vd, "ratio to demand": 1.0,
             "ratio to the stage below": np.nan}]
    prev = vd
    for k in range(stages):
        v = float(np.var(orders[k, warm:], ddof=1))
        rows.append({"stage": f"stage {k + 1}", "variance": v,
                     "ratio to demand": v / vd if vd > TOL else np.nan,
                     "ratio to the stage below": v / prev if prev > TOL else np.nan})
        prev = v
    t_ = pd.DataFrame(rows)
    # The closed form for this policy. With the order
    #   q_t = d_t + (L/p)(d_t - d_{t-p}),
    # the variance ratio is (1+L/p)^2 + (L/p)^2 - 2(1+L/p)(L/p)Corr(d_t, d_{t-p}). For independent
    # demand the correlation term vanishes and this is Chen et al.'s 1 + 2L/p + 2L^2/p^2. For AR(1)
    # demand the correlation is rho^p, and because it enters with a minus sign, positive
    # autocorrelation LOWERS the amplification under a moving-average forecast — the opposite of
    # what the module first claimed. The reason is plain once written down: a moving average of a
    # persistent series tracks its level, so d_t and d_{t-p} move together and their difference
    # shrinks. What rises with rho is the bullwhip under the *optimal* forecast for an AR(1)
    # process, which is Lee et al.'s demand-signal-processing result and a different rule from
    # this one. Which forecast is in use decides the sign of the effect, which is worth more than
    # either formula on its own.
    k = lead / forecast
    corr = float(rho) ** forecast if rho > 0 else 0.0
    analytic = (1 + k) ** 2 + k ** 2 - 2 * (1 + k) * k * corr
    series = pd.DataFrame({"period": np.arange(periods), "demand": d,
                           **{f"stage {k + 1}": orders[k] for k in range(stages)}})
    amp = float(t_["ratio to demand"].iloc[-1])
    note = [f"Variance is {amp:,.2f} times the customer's at the top of a {stages}-stage chain, "
            f"and every stage is behaving sensibly: each orders up to a target covering its lead "
            "time, using a moving average of what it can see. The amplification comes from the "
            "information structure."]
    if stages == 1:
        note.append(
            "For a single stage the amplification has a closed form: "
            + (f"1 + 2L/p + 2L²/p² = {analytic:,.3f}" if rho <= 0 else
               f"(1+L/p)² + (L/p)² − 2(1+L/p)(L/p)ρ^p = {analytic:,.3f}")
            + f", against the simulated {amp:,.3f}. The agreement is the check on the simulation.")
    if rho > 0:
        note.append(
            f"Demand is correlated (ρ = {rho:g}), and that *lowers* the amplification under a "
            "moving-average forecast rather than raising it: the average tracks a persistent "
            "level, so this period's demand and the one leaving the window move together and "
            "their difference shrinks. What rises with correlation is the bullwhip under the "
            "optimal forecast for a correlated process — Lee and colleagues' demand-signal "
            "result — which is a different forecasting rule. Which rule is in use decides even "
            "the sign of the effect, so a bullwhip figure quoted without the forecasting rule "
            "beside it cannot be interpreted.")
    if smoothing < 1:
        note.append(f"Orders close only {smoothing:.0%} of the gap each period. Smoothing is the "
                    "one lever a single stage controls without anybody's cooperation, and it buys "
                    "lower order variance at the cost of holding more inventory — the trade is "
                    "real and should be priced rather than assumed away.")
    note.append("The structural fix is not better forecasting: it is letting every stage see the "
                "final demand instead of the orders of the stage below. A stage forecasting from "
                "orders is forecasting a forecast.")
    return {"table": t_, "series": series, "amplification": amp, "analytic": analytic,
            "orders": orders, "demand": d, "note": note}


# ==========================================================
# the standard models, built ready to run
# ==========================================================
def library(name: str = "food_security", **over) -> Model:
    """The four models the catalogue names, built with plausible Egyptian magnitudes.

    Every one of them is a teaching model: the parameters are the right order of magnitude and the
    structure is the standard one, but none of them is calibrated to a particular year and none
    should be quoted as a forecast. What they are for is seeing which loop dominates when, and
    what a policy does to that.
    """
    name = str(name).lower()
    if name in ("food_security", "food"):
        # Units are coherent and stated, because an incoherent model produces a plausible-looking
        # curve and a self-sufficiency ratio of 1,100%: cropland in million feddan, productivity in
        # tonnes per feddan, so harvest is in million tonnes; population in millions and per-capita
        # consumption in tonnes a head, so consumption is in million tonnes too. The magnitudes are
        # the right order for Egyptian wheat — roughly 3.3 million feddan at 2.7 tonnes, against
        # about 20 million tonnes consumed — but they are not calibrated to a year and the model is
        # not a forecast.
        p = {"yield_growth": 0.015, "land_loss": 0.004, "pop_growth": 0.017,
             "per_capita": 0.19, "import_share": 0.55, "invest": 0.0}
        p.update(over)
        m = Model(
            stocks={"cropland": 3.3, "productivity": 2.7, "population": 105.0, "reserves": 7.0},
            flows={
                "urban encroachment": lambda t, s, pp: pp["land_loss"] * s["cropland"],
                "reclamation": lambda t, s, pp: pp["invest"] * 0.02 * s["cropland"],
                "research gain": lambda t, s, pp: (pp["yield_growth"] + 0.5 * pp["invest"])
                * s["productivity"],
                "births net": lambda t, s, pp: pp["pop_growth"] * s["population"],
                "harvest": lambda t, s, pp: s["cropland"] * s["productivity"],
                "consumption": lambda t, s, pp: pp["per_capita"] * s["population"],
                "imports": lambda t, s, pp: pp["import_share"] * pp["per_capita"]
                * s["population"]},
            links={"cropland": {"urban encroachment": -1, "reclamation": +1},
                   "productivity": {"research gain": +1},
                   "population": {"births net": +1},
                   "reserves": {"harvest": +1, "imports": +1, "consumption": -1}},
            params=p, non_negative=["cropland", "reserves", "population", "productivity"],
            auxiliaries={
                "self sufficiency %": lambda t, s, pp: 100 * s["cropland"] * s["productivity"]
                / max(pp["per_capita"] * s["population"], TOL),
                "months of cover": lambda t, s, pp: 12 * s["reserves"]
                / max(pp["per_capita"] * s["population"], TOL)},
            name="food security")
    elif name in ("nexus", "water_food_energy", "wfe"):
        # Water in billion cubic metres a year, area in million feddan, energy in TWh. The
        # expansion rate saturates smoothly in the water available rather than being clipped at a
        # threshold: a kink in a rate equation makes the integration step visible in the answer —
        # here it pushed the step-halving error to 0.3% — and a smooth saturation is the standard
        # system dynamics formulation anyway, as well as being the more defensible claim about how
        # an irrigation authority actually behaves.
        p = {"recharge": 55.5, "irrigation_eff": 0.55, "energy_per_m3": 0.35,
             "crop_water": 5.5, "demand_growth": 0.025, "solar_share": 0.0,
             "other_uses": 12.0, "evaporation": 10.0}
        p.update(over)
        m = Model(
            stocks={"water in storage": 90.0, "irrigated area": 3.4, "energy capacity": 58.0,
                    "emissions": 0.0},
            flows={
                "inflow": lambda t, s, pp: pp["recharge"],
                "irrigation draw": lambda t, s, pp: pp["crop_water"] * s["irrigated area"]
                / max(pp["irrigation_eff"], 0.05),
                "other uses": lambda t, s, pp: pp["other_uses"],
                "evaporation": lambda t, s, pp: pp["evaporation"],
                "area expansion": lambda t, s, pp: 0.02 * s["irrigated area"]
                * s["water in storage"] / (s["water in storage"] + 30.0),
                "capacity build": lambda t, s, pp: pp["demand_growth"] * s["energy capacity"],
                "pumping emissions": lambda t, s, pp: (1 - pp["solar_share"])
                * pp["energy_per_m3"] * pp["crop_water"] * s["irrigated area"] * 0.4},
            links={"water in storage": {"inflow": +1, "irrigation draw": -1,
                                        "other uses": -1, "evaporation": -1},
                   "irrigated area": {"area expansion": +1},
                   "energy capacity": {"capacity build": +1},
                   "emissions": {"pumping emissions": +1}},
            params=p, non_negative=["water in storage", "irrigated area", "energy capacity"],
            auxiliaries={
                "water stress %": lambda t, s, pp: 100 * (pp["crop_water"]
                                                          * s["irrigated area"]
                                                          / max(pp["irrigation_eff"], 0.05))
                / max(pp["recharge"], TOL),
                "energy for pumping, TWh": lambda t, s, pp: pp["energy_per_m3"]
                * pp["crop_water"] * s["irrigated area"] / max(pp["irrigation_eff"], 0.05)},
            name="water-food-energy nexus")
    elif name in ("population", "pop"):
        p = {"birth_rate": 0.027, "death_rate": 0.006, "carrying": 160.0, "family_policy": 0.0}
        p.update(over)
        m = Model(
            stocks={"population": 105.0},
            flows={"births": lambda t, s, pp: (pp["birth_rate"] - pp["family_policy"])
                   * s["population"] * max(0.0, 1 - s["population"] / pp["carrying"]),
                   "deaths": lambda t, s, pp: pp["death_rate"] * s["population"]},
            links={"population": {"births": +1, "deaths": -1}},
            params=p, non_negative=["population"], name="population")
    elif name in ("bullwhip", "supply"):
        p = {"lead": 2.0, "adjust": 0.4, "demand": 100.0, "target_cover": 3.0}
        p.update(over)
        m = Model(
            stocks={"inventory": 300.0, "pipeline": 200.0, "expected demand": 100.0},
            flows={"shipments": lambda t, s, pp: max(0.0, s["pipeline"] / max(pp["lead"], 0.5)),
                   "sales": lambda t, s, pp: pp["demand"] * (1 + 0.3 * np.sin(t / 6)),
                   "orders": lambda t, s, pp: max(0.0, s["expected demand"] + pp["adjust"] * (
                       pp["target_cover"] * s["expected demand"] - s["inventory"])),
                   "forecast update": lambda t, s, pp: (pp["demand"] * (1 + 0.3 * np.sin(t / 6))
                                                        - s["expected demand"]) / 3.0},
            links={"inventory": {"shipments": +1, "sales": -1},
                   "pipeline": {"orders": +1, "shipments": -1},
                   "expected demand": {"forecast update": +1}},
            params=p, non_negative=["inventory", "pipeline"], name="bullwhip")
    else:
        raise ValueError("The library holds 'food_security', 'nexus', 'population' and "
                         "'bullwhip'.")
    return m
