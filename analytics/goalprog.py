# =========================================================
# Aetheris Research - v2.0.2 goal & multi-objective programming
# =========================================================
"""Goal programming and multi-objective programming: several objectives that will not all be met.

Linear programming asks what the best plan is. These methods ask a different question, the one that
actually arises in planning: given objectives that conflict — profit against risk, water against
employment — what is to be given up, and how much. The answer is not a number but a set of plans, and
the work of the page is to show the trade-off rather than hide it behind a single weighted score.

Three devices do the whole job. A deviation variable turns "hit this target" into a constraint plus a
penalty, which is goal programming. A priority ordering solves the goals in sequence instead of trading
them off, which is the lexicographic form. And a constraint on one objective while another is optimised
traces the Pareto frontier, which is where the trade-off becomes visible. Each is solved as a linear
programme by HiGHS, and each result is checked against the formulation written out a second way.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import linprog

TOL = 1e-9


# =====================================================================  the problem
@dataclass
class Goals:
    """A goal programme: goal rows with targets, plus hard constraints that cannot be violated."""
    G: np.ndarray                              # goal coefficient rows
    targets: np.ndarray
    relations: list                            # "=", ">=", "<=" per goal
    weights_under: np.ndarray
    weights_over: np.ndarray
    priorities: np.ndarray                     # 1 is solved first
    labels: list
    A: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    rel: list = field(default_factory=list)
    b: np.ndarray = field(default_factory=lambda: np.zeros(0))
    rows: list = field(default_factory=list)
    names: list = field(default_factory=list)
    lower: np.ndarray = field(default_factory=lambda: np.zeros(0))
    upper: np.ndarray = field(default_factory=lambda: np.zeros(0))
    integer: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))

    @property
    def n(self) -> int:
        return self.G.shape[1]

    @property
    def m(self) -> int:
        return self.G.shape[0]

    def table(self) -> pd.DataFrame:
        t = pd.DataFrame(self.G, columns=self.names)
        t.insert(0, "goal", self.labels)
        t["relation"] = self.relations
        t["target"] = self.targets
        t["penalty under"] = self.weights_under
        t["penalty over"] = self.weights_over
        t["priority"] = self.priorities
        return t


def goals(G, targets, relations=None, weights_under=None, weights_over=None, priorities=None,
          labels=None, A=None, rel=None, b=None, rows=None, names=None, lower=None, upper=None,
          integer=None) -> Goals:
    """Assemble a goal programme, checking the pieces fit."""
    G = np.atleast_2d(np.array(G, float))
    m, n = G.shape
    targets = np.array(targets, float).ravel()
    if targets.size != m:
        raise ValueError(f"There are {m} goal rows but {targets.size} targets.")
    relations = list(relations) if relations is not None else ["="] * m
    if len(relations) != m:
        raise ValueError(f"There are {m} goal rows but {len(relations)} relations.")
    for r in relations:
        if r not in ("=", ">=", "<="):
            raise ValueError(f"A goal relation must be '=', '>=' or '<=', not {r!r}.")
    # np.array copies; np.asarray would not. Under pandas 3 a DataFrame column's to_numpy() is a
    # read-only view, so writing the one-sided penalties below into it raises instead of working — a
    # silent break for any caller that reads its weights off a table, which is every caller here.
    wu = np.ones(m) if weights_under is None else np.array(weights_under, float).ravel()
    wo = np.ones(m) if weights_over is None else np.array(weights_over, float).ravel()
    if wu.size != m or wo.size != m:
        raise ValueError("One penalty per goal is needed on each side.")
    if (wu < 0).any() or (wo < 0).any():
        raise ValueError("Penalties cannot be negative.")
    # A ">= target" goal penalises falling short only; a "<= target" goal penalises overshooting only.
    # Leaving the other side penalised is the commonest error in a goal programme, because it quietly
    # turns "at least" into "exactly" and the solution then looks over-constrained for no visible reason.
    for i, r in enumerate(relations):
        if r == ">=":
            wo[i] = 0.0
        elif r == "<=":
            wu[i] = 0.0
    pr = np.ones(m, int) if priorities is None else np.array(priorities, int).ravel()
    if pr.size != m:
        raise ValueError(f"There are {m} goal rows but {pr.size} priorities.")
    lab = list(labels) if labels else [f"goal {i + 1}" for i in range(m)]
    nm = list(names) if names else [f"x{j + 1}" for j in range(n)]
    A = np.zeros((0, n)) if A is None else np.atleast_2d(np.array(A, float))
    if A.size and A.shape[1] != n:
        raise ValueError(f"The constraint rows have {A.shape[1]} columns but there are {n} variables.")
    b = np.zeros(0) if b is None else np.array(b, float).ravel()
    rel = list(rel) if rel else ["<="] * A.shape[0]
    if A.shape[0] != b.size or A.shape[0] != len(rel):
        raise ValueError("The constraint matrix, its relations and its right-hand sides must agree.")
    rws = list(rows) if rows else [f"constraint {i + 1}" for i in range(A.shape[0])]
    lo = np.zeros(n) if lower is None else np.array(lower, float).ravel()
    up = np.full(n, np.inf) if upper is None else np.array(upper, float).ravel()
    it = np.zeros(n, bool) if integer is None else np.array(integer, bool).ravel()
    return Goals(G, targets, relations, wu, wo, pr, lab, A, rel, b, rws, nm, lo, up, it)


# =====================================================================  the deviation-variable LP
def _build(g: Goals, extra_rows=None, extra_b=None, extra_rel=None):
    """Variables are [x (n), d⁻ (m), d⁺ (m)]; goals become equalities, constraints stay as they are."""
    n, m = g.n, g.m
    N = n + 2 * m
    A_eq, b_eq, A_ub, b_ub = [], [], [], []
    for i in range(m):
        row = np.zeros(N)
        row[:n] = g.G[i]
        row[n + i] = 1.0                    # d⁻ : how far below the target
        row[n + m + i] = -1.0               # d⁺ : how far above it
        A_eq.append(row); b_eq.append(g.targets[i])
    for i in range(g.A.shape[0]):
        row = np.zeros(N)
        row[:n] = g.A[i]
        if g.rel[i] == "<=":
            A_ub.append(row); b_ub.append(g.b[i])
        elif g.rel[i] == ">=":
            A_ub.append(-row); b_ub.append(-g.b[i])
        else:
            A_eq.append(row); b_eq.append(g.b[i])
    for r, bb, rl in zip(extra_rows or [], extra_b or [], extra_rel or []):
        row = np.asarray(r, float).ravel()
        if rl == "<=":
            A_ub.append(row); b_ub.append(float(bb))
        elif rl == ">=":
            A_ub.append(-row); b_ub.append(-float(bb))
        else:
            A_eq.append(row); b_eq.append(float(bb))
    bounds = [(g.lower[j], g.upper[j] if np.isfinite(g.upper[j]) else None) for j in range(n)] \
        + [(0, None)] * (2 * m)
    integrality = np.concatenate([g.integer.astype(int), np.zeros(2 * m, int)]) if g.integer.any() \
        else None
    return (np.array(A_ub) if A_ub else None, np.array(b_ub) if b_ub else None,
            np.array(A_eq) if A_eq else None, np.array(b_eq) if b_eq else None, bounds, integrality)


def _solve(c, A_ub, b_ub, A_eq, b_eq, bounds, integrality):
    r = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs",
                integrality=integrality)
    return r


def _report(g: Goals, x_full, extra=None) -> pd.DataFrame:
    n, m = g.n, g.m
    x = np.asarray(x_full[:n], float)
    dn = np.asarray(x_full[n:n + m], float)
    dp = np.asarray(x_full[n + m:n + 2 * m], float)
    # The solver's own feasibility tolerance leaves deviations of order 1e-6 on a target of 1,500, which
    # are nothing but arithmetic and would be read as a real shortfall. They are snapped to zero against
    # each target's own scale, so a reported deviation always means a genuine miss.
    floor = np.maximum(np.abs(g.targets), 1.0) * 1e-7
    dn = np.where(dn <= floor, 0.0, dn)
    dp = np.where(dp <= floor, 0.0, dp)
    ach = g.G @ x
    met = []
    for i in range(m):
        if g.relations[i] == "=":
            met.append(abs(ach[i] - g.targets[i]) <= 1e-6 * max(1.0, abs(g.targets[i])))
        elif g.relations[i] == ">=":
            met.append(ach[i] >= g.targets[i] - 1e-6 * max(1.0, abs(g.targets[i])))
        else:
            met.append(ach[i] <= g.targets[i] + 1e-6 * max(1.0, abs(g.targets[i])))
    pen = g.weights_under * dn + g.weights_over * dp
    t = pd.DataFrame({"goal": g.labels, "relation": g.relations, "target": g.targets,
                      "achieved": ach, "shortfall d⁻": dn, "excess d⁺": dp,
                      "% of target": np.where(np.abs(g.targets) > TOL, 100 * ach / np.where(
                          np.abs(g.targets) > TOL, g.targets, 1.0), np.nan),
                      "penalty incurred": pen, "met": met, "priority": g.priorities})
    return t


def weighted(g: Goals, normalise: bool = True) -> dict:
    """Minimise the weighted sum of unwanted deviations — the plain goal programme.

    The weights only mean something once the deviations are comparable. A shortfall of one tonne and a
    shortfall of one pound are added together by this objective as though they were the same thing, so
    unless the deviations are normalised the weights are being set by the units rather than by the
    planner. Normalising by the target turns every deviation into a percentage, which is what makes a
    weight of 2 against 1 mean "twice as important".
    """
    n, m = g.n, g.m
    A_ub, b_ub, A_eq, b_eq, bounds, integrality = _build(g)
    scale = np.ones(m)
    if normalise:
        scale = np.where(np.abs(g.targets) > TOL, 1.0 / np.abs(g.targets), 1.0)
    c = np.zeros(n + 2 * m)
    c[n:n + m] = g.weights_under * scale
    c[n + m:] = g.weights_over * scale
    r = _solve(c, A_ub, b_ub, A_eq, b_eq, bounds, integrality)
    if not r.success:
        raise ValueError(f"The goal programme has no feasible solution: {r.message}. The hard "
                         "constraints are what can make it infeasible — goals never can, since a "
                         "deviation variable can always absorb a missed target.")
    t = _report(g, r.x)
    x = np.asarray(r.x[:n], float)
    note = [f"The weighted objective is {float(r.fun):,.6g}"
            + (" in normalised units, where each deviation is a fraction of its own target."
               if normalise else " in the original mixed units of the deviations."),
            f"{int(t['met'].sum())} of the {m} goals are met; "
            + (", ".join(t.loc[~t["met"], "goal"].astype(str)) + " are not."
               if (~t["met"]).any() else "all of them are met, which means the targets were not in "
               "conflict and a goal programme was not needed to find this plan.")]
    if not normalise:
        note.append("Without normalisation the weights are not comparable across goals measured in "
                    "different units: the objective adds a shortfall in tonnes to a shortfall in pounds. "
                    "Run it again normalised and the ranking of the goals may change, which is the test "
                    "of whether the weights or the units are doing the work.")
    hard = t.loc[~t["met"], "goal"].tolist()
    if hard:
        note.append("A goal programme never reports infeasibility for a missed target — it reports the "
                    "miss. That is its purpose: " + ", ".join(map(str, hard)) + " cannot be met "
                    "alongside the others, and the size of the shortfall is the finding.")
    return {"x": x, "objective": float(r.fun), "table": t, "normalised": bool(normalise),
            "plan": pd.DataFrame({"variable": g.names, "value": x}), "note": note}


def lexicographic(g: Goals) -> dict:
    """Solve the goals in priority order, each without sacrificing anything achieved at a higher level.

    This is the form to use when the planner refuses to trade: a higher-priority goal is not worth any
    amount of a lower one. Each stage minimises its own deviations, then the achieved value is frozen as
    a constraint and the next stage runs inside what is left. The freezing is the whole method, and it is
    also where it can stall — once a stage has used up the slack, lower priorities have nothing to work
    with and their results are whatever the earlier stages left behind.
    """
    n, m = g.n, g.m
    levels = sorted(set(int(p) for p in g.priorities))
    extra_rows, extra_b, extra_rel = [], [], []
    stages = []
    x_full = None
    for lv in levels:
        idx = [i for i in range(m) if int(g.priorities[i]) == lv]
        c = np.zeros(n + 2 * m)
        for i in idx:
            sc = 1.0 / abs(g.targets[i]) if abs(g.targets[i]) > TOL else 1.0
            c[n + i] = g.weights_under[i] * sc
            c[n + m + i] = g.weights_over[i] * sc
        A_ub, b_ub, A_eq, b_eq, bounds, integrality = _build(g, extra_rows, extra_b, extra_rel)
        r = _solve(c, A_ub, b_ub, A_eq, b_eq, bounds, integrality)
        if not r.success:
            raise ValueError(f"Priority level {lv} could not be solved: {r.message}")
        x_full = r.x
        val = float(r.fun)
        stages.append({"priority": lv, "goals": ", ".join(g.labels[i] for i in idx),
                       "deviation at this level": val,
                       "fully met": bool(val <= 1e-7)})
        # Freeze what this level achieved, with a slack of the solver's own order so the next level is
        # not made infeasible by rounding. Too tight a freeze is the usual reason a lexicographic solve
        # reports infeasibility at level two of a problem that plainly has a solution.
        extra_rows.append(c.copy())
        extra_b.append(val + max(1e-9, 1e-9 * abs(val)))
        extra_rel.append("<=")
    t = _report(g, x_full)
    x = np.asarray(x_full[:n], float)
    st = pd.DataFrame(stages)
    note = [f"The goals were solved in {len(levels)} priority levels, each constrained not to give up "
            "what the levels above it achieved."]
    done = st.loc[st["fully met"], "priority"].tolist()
    if done:
        note.append("Levels fully met: " + ", ".join(map(str, done)) + ".")
    missed = st.loc[~st["fully met"], "priority"].tolist()
    if missed:
        note.append("Levels not fully met: " + ", ".join(map(str, missed)) + ". Once a level is missed "
                    "the ones below it work inside whatever room is left, so their results say as much "
                    "about the ordering as about the plan — which is the price of refusing to trade "
                    "between goals.")
    note.append("The lexicographic solution is not generally the same plan as the weighted one, however "
                "the weights are chosen: no finite set of weights reproduces an absolute priority. "
                "Running both and comparing is the honest way to show how much the ordering costs.")
    return {"x": x, "table": t, "stages": st, "plan": pd.DataFrame({"variable": g.names, "value": x}),
            "note": note}


def chebyshev(g: Goals, normalise: bool = True) -> dict:
    """Minimise the largest weighted deviation — the min-max or Chebyshev form.

    The weighted sum will happily meet four goals perfectly and miss the fifth by a mile, because a sum
    does not care how the total is distributed. Min-max cares about nothing else: it equalises the pain.
    Which is wanted is a judgement, and the page reports both so the judgement is informed.
    """
    n, m = g.n, g.m
    scale = np.where(np.abs(g.targets) > TOL, 1.0 / np.abs(g.targets), 1.0) if normalise else np.ones(m)
    # variables: [x, d⁻, d⁺, q]; q bounds every penalised deviation from above
    A_ub0, b_ub0, A_eq0, b_eq0, bounds0, integrality0 = _build(g)
    N = n + 2 * m
    pad = lambda M: np.column_stack([M, np.zeros(M.shape[0])]) if M is not None and len(M) else None
    A_ub = [pad(A_ub0)] if A_ub0 is not None and len(A_ub0) else []
    b_ub = [np.asarray(b_ub0, float)] if b_ub0 is not None and len(b_ub0) else []
    rows = []
    for i in range(m):
        row = np.zeros(N + 1)
        row[n + i] = g.weights_under[i] * scale[i]
        row[n + m + i] = g.weights_over[i] * scale[i]
        row[-1] = -1.0
        rows.append(row)
    A_ub.append(np.array(rows)); b_ub.append(np.zeros(m))
    c = np.zeros(N + 1); c[-1] = 1.0
    r = _solve(c, np.vstack(A_ub), np.concatenate(b_ub), pad(A_eq0),
               np.asarray(b_eq0, float) if b_eq0 is not None else None,
               bounds0 + [(0, None)],
               np.concatenate([integrality0, [0]]) if integrality0 is not None else None)
    if not r.success:
        raise ValueError(f"The min-max goal programme has no feasible solution: {r.message}")
    t = _report(g, r.x[:N])
    x = np.asarray(r.x[:n], float)
    worst = float(r.fun)
    pen = (g.weights_under * np.asarray(r.x[n:n + m]) + g.weights_over * np.asarray(r.x[n + m:N])) * scale
    binding = [g.labels[i] for i in range(m) if pen[i] >= worst - 1e-7]
    return {"x": x, "worst deviation": worst, "table": t,
            "plan": pd.DataFrame({"variable": g.names, "value": x}),
            "note": [f"The largest weighted deviation is held to {worst:,.6g}"
                     + (" as a fraction of the target." if normalise else " in the original units."),
                     "Binding at that level: " + ", ".join(binding) + ". Min-max equalises the worst "
                     "misses rather than minimising their total, so several goals usually end up tied "
                     "at the maximum — that tie is the signature of the method, not a coincidence.",
                     "Against the weighted sum this will usually give a worse total and a fairer spread. "
                     "Neither is more correct: the choice is whether the planner is answerable for the "
                     "total or for the worst-treated objective."]}


def fuzzy(g: Goals, tolerances=None) -> dict:
    """Zimmermann's fuzzy goal programme: maximise the least satisfied goal's membership.

    A target is rarely a cliff edge. Fuzzy goal programming replaces it with a band — fully satisfied at
    the target, not at all satisfied past a stated tolerance, and linear in between — and then maximises
    the satisfaction of the worst-off goal. The result is the same kind of fairness as min-max, but
    expressed in degrees of satisfaction between 0 and 1, which is easier to put in front of a committee
    than a deviation in tonnes.
    """
    n, m = g.n, g.m
    tol = np.asarray(tolerances, float).ravel() if tolerances is not None \
        else np.maximum(np.abs(g.targets) * 0.2, 1.0)
    if tol.size != m:
        raise ValueError(f"There are {m} goals but {tol.size} tolerances.")
    if (tol <= 0).any():
        raise ValueError("Every tolerance must be positive: a zero tolerance is a hard constraint, not "
                         "a fuzzy goal.")
    # variables: [x, λ]
    A_ub, b_ub, A_eq, b_eq = [], [], [], []
    for i in range(m):
        row = np.zeros(n + 1)
        if g.relations[i] in (">=", "="):
            # μ = 1 - (t - Gx)/p  ≥ λ   →   -Gx + p·λ ≤ p - t
            row[:n] = -g.G[i]; row[-1] = tol[i]
            A_ub.append(row); b_ub.append(tol[i] - g.targets[i])
        if g.relations[i] in ("<=", "="):
            # μ = 1 - (Gx - t)/p ≥ λ   →   Gx + p·λ ≤ p + t
            row2 = np.zeros(n + 1)
            row2[:n] = g.G[i]; row2[-1] = tol[i]
            A_ub.append(row2); b_ub.append(tol[i] + g.targets[i])
    for i in range(g.A.shape[0]):
        row = np.zeros(n + 1); row[:n] = g.A[i]
        if g.rel[i] == "<=":
            A_ub.append(row); b_ub.append(g.b[i])
        elif g.rel[i] == ">=":
            A_ub.append(-row); b_ub.append(-g.b[i])
        else:
            A_eq.append(row); b_eq.append(g.b[i])
    c = np.zeros(n + 1); c[-1] = -1.0           # maximise λ
    bounds = [(g.lower[j], g.upper[j] if np.isfinite(g.upper[j]) else None) for j in range(n)] + [(0, 1)]
    r = _solve(c, np.array(A_ub), np.array(b_ub), np.array(A_eq) if A_eq else None,
               np.array(b_eq) if b_eq else None, bounds,
               np.concatenate([g.integer.astype(int), [0]]) if g.integer.any() else None)
    if not r.success:
        raise ValueError(f"The fuzzy goal programme has no feasible solution: {r.message}")
    x = np.asarray(r.x[:n], float)
    lam = float(r.x[-1])
    ach = g.G @ x
    mu = []
    for i in range(m):
        if g.relations[i] == ">=":
            mu.append(min(1.0, max(0.0, 1 - (g.targets[i] - ach[i]) / tol[i])))
        elif g.relations[i] == "<=":
            mu.append(min(1.0, max(0.0, 1 - (ach[i] - g.targets[i]) / tol[i])))
        else:
            mu.append(min(1.0, max(0.0, 1 - abs(ach[i] - g.targets[i]) / tol[i])))
    t = pd.DataFrame({"goal": g.labels, "relation": g.relations, "target": g.targets,
                      "tolerance": tol, "achieved": ach, "membership μ": mu,
                      # "met" means the same thing as in the other three forms — the target itself was
                      # reached, not merely reached to some degree — so the four tables stay comparable
                      "met": [v >= 1 - 1e-7 for v in mu],
                      "fully satisfied": [v >= 1 - 1e-7 for v in mu],
                      "binding at λ": [abs(v - lam) <= 1e-6 for v in mu]})
    return {"x": x, "lambda": lam, "table": t,
            "plan": pd.DataFrame({"variable": g.names, "value": x}),
            "note": [f"Every goal is satisfied to a degree of at least λ = {lam:,.6g}, and the plan "
                     "cannot be improved for the worst-off goal without hurting another.",
                     "Binding at λ: " + ", ".join(t.loc[t["binding at λ"], "goal"].astype(str))
                     + ". Those are the goals in genuine conflict; the rest have slack.",
                     "λ is a satisfaction degree, not a probability. It says how far into its tolerance "
                     "band the worst goal sits, and its scale depends entirely on the tolerances chosen "
                     "— which is the assumption to report alongside it."]}


# =====================================================================  multi-objective
def payoff_table(objectives, senses, A, b, rel=None, names=None, labels=None, lower=None, upper=None,
                 integer=None) -> dict:
    """Optimise each objective on its own to find the ideal and the nadir.

    The table is the starting point for everything else: the ideal point is each objective at its own
    best, which is usually unattainable together, and the nadir is how bad each gets when the others are
    pushed. Those two bracket the range an ε-constraint grid has to cover, and the gap between them is
    the size of the conflict.
    """
    objectives = np.atleast_2d(np.asarray(objectives, float))
    k, n = objectives.shape
    senses = [str(s).lower()[:3] for s in senses]
    lab = list(labels) if labels else [f"objective {i + 1}" for i in range(k)]
    nm = list(names) if names else [f"x{j + 1}" for j in range(n)]
    A = np.atleast_2d(np.asarray(A, float)); b = np.asarray(b, float).ravel()
    rel = list(rel) if rel else ["<="] * A.shape[0]
    A_ub, b_ub, A_eq, b_eq = [], [], [], []
    for i in range(A.shape[0]):
        if rel[i] == "<=":
            A_ub.append(A[i]); b_ub.append(b[i])
        elif rel[i] == ">=":
            A_ub.append(-A[i]); b_ub.append(-b[i])
        else:
            A_eq.append(A[i]); b_eq.append(b[i])
    lo = np.zeros(n) if lower is None else np.asarray(lower, float).ravel()
    up = np.full(n, np.inf) if upper is None else np.asarray(upper, float).ravel()
    bounds = [(lo[j], up[j] if np.isfinite(up[j]) else None) for j in range(n)]
    integrality = np.asarray(integer, int).ravel() if integer is not None and np.any(integer) else None
    rows, sols = [], []
    for i in range(k):
        c = objectives[i] * (-1.0 if senses[i] == "max" else 1.0)
        r = _solve(c, np.array(A_ub) if A_ub else None, np.array(b_ub) if b_ub else None,
                   np.array(A_eq) if A_eq else None, np.array(b_eq) if b_eq else None, bounds,
                   integrality)
        if not r.success:
            raise ValueError(f"{lab[i]} could not be optimised on its own: {r.message}")
        x = np.asarray(r.x, float)
        sols.append(x)
        rows.append({"optimising": lab[i], **{lab[j]: float(objectives[j] @ x) for j in range(k)}})
    t = pd.DataFrame(rows)
    ideal, nadir = {}, {}
    for j in range(k):
        col = t[lab[j]].to_numpy(float)
        ideal[lab[j]] = float(col.max() if senses[j] == "max" else col.min())
        nadir[lab[j]] = float(col.min() if senses[j] == "max" else col.max())
    conflict = pd.DataFrame({"objective": lab, "sense": senses,
                             "ideal": [ideal[l] for l in lab], "nadir": [nadir[l] for l in lab],
                             "range": [abs(ideal[l] - nadir[l]) for l in lab]})
    note = ["The diagonal of the payoff table is the ideal point: each objective at its own best, which "
            "is attainable only if the objectives do not conflict.",
            "The off-diagonal entries are the cost of single-mindedness — what the other objectives come "
            "to when one of them is pushed all the way."]
    worst = conflict.loc[conflict["range"].idxmax()]
    note.append(f"The widest range is {worst['objective']}, from {worst['nadir']:,.6g} to "
                f"{worst['ideal']:,.6g}, so that is where the choice of plan matters most.")
    if (conflict["range"] <= 1e-9).all():
        note.append("No objective's range is wider than rounding error, so the objectives do not in fact "
                    "conflict on this feasible set and a single optimisation would answer the question.")
    return {"table": t, "conflict": conflict, "ideal": ideal, "nadir": nadir, "solutions": sols,
            "labels": lab, "names": nm, "note": note}


def _mo_pieces(A, b, rel, lower, upper, n, integer=None):
    A = np.atleast_2d(np.asarray(A, float)); b = np.asarray(b, float).ravel()
    rel = list(rel) if rel else ["<="] * A.shape[0]
    A_ub, b_ub, A_eq, b_eq = [], [], [], []
    for i in range(A.shape[0]):
        if rel[i] == "<=":
            A_ub.append(A[i]); b_ub.append(b[i])
        elif rel[i] == ">=":
            A_ub.append(-A[i]); b_ub.append(-b[i])
        else:
            A_eq.append(A[i]); b_eq.append(b[i])
    lo = np.zeros(n) if lower is None else np.asarray(lower, float).ravel()
    up = np.full(n, np.inf) if upper is None else np.asarray(upper, float).ravel()
    bounds = [(lo[j], up[j] if np.isfinite(up[j]) else None) for j in range(n)]
    integrality = np.asarray(integer, int).ravel() if integer is not None and np.any(integer) else None
    return A_ub, b_ub, A_eq, b_eq, bounds, integrality


def weighted_sum(objectives, senses, A, b, rel=None, names=None, labels=None, lower=None, upper=None,
                 points: int = 21, normalise: bool = True, integer=None) -> dict:
    """Scan the weights and collect the solutions — the weighted-sum method.

    It is the easiest method and the one with the known blind spot: every weighted-sum optimum lies on
    the convex hull of the attainable set, so any part of the Pareto frontier that dips inwards is
    unreachable no matter what weights are tried. For a linear programme that costs nothing, since the
    frontier is convex; the moment integer variables or a nonlinear objective enter, it does, and the
    ε-constraint method below is what finds the missing stretch.
    """
    objectives = np.atleast_2d(np.asarray(objectives, float))
    k, n = objectives.shape
    if k != 2:
        raise ValueError("The weighted-sum scan here is drawn for two objectives. With more, use the "
                         "ε-constraint method, which generalises without a picture.")
    senses = [str(s).lower()[:3] for s in senses]
    lab = list(labels) if labels else [f"objective {i + 1}" for i in range(k)]
    A_ub, b_ub, A_eq, b_eq, bounds, integrality = _mo_pieces(A, b, rel, lower, upper, n, integer)
    pay = payoff_table(objectives, senses, A, b, rel, names, lab, lower, upper, integer)
    rng = np.array([max(abs(pay["ideal"][l] - pay["nadir"][l]), TOL) for l in lab])
    rows = []
    for w in np.linspace(0.0, 1.0, int(points)):
        ws = np.array([w, 1 - w])
        sc = 1.0 / rng if normalise else np.ones(k)
        c = np.zeros(n)
        for i in range(k):
            c = c + ws[i] * sc[i] * objectives[i] * (-1.0 if senses[i] == "max" else 1.0)
        r = _solve(c, np.array(A_ub) if A_ub else None, np.array(b_ub) if b_ub else None,
                   np.array(A_eq) if A_eq else None, np.array(b_eq) if b_eq else None, bounds,
                   integrality)
        if not r.success:
            continue
        x = np.asarray(r.x, float)
        rows.append({f"weight on {lab[0]}": w, **{lab[i]: float(objectives[i] @ x) for i in range(k)},
                     **{names[j] if names else f"x{j + 1}": x[j] for j in range(n)}})
    t = pd.DataFrame(rows).drop_duplicates(subset=lab).reset_index(drop=True)
    uniq = len(t)
    note = [f"{int(points)} weight combinations give {uniq} distinct solutions."]
    if uniq < points / 2:
        note.append("Most weights give the same plan, which is what a linear programme does: the optimum "
                    "jumps from vertex to vertex as the weights cross the thresholds and sits still in "
                    "between. A fine grid of weights is therefore not a fine grid of solutions, and this "
                    "is the first reason to prefer the ε-constraint method for drawing a frontier.")
    note.append("Every point here maximises some weighted sum, so every point is Pareto-efficient. The "
                "converse fails: a Pareto point in a non-convex dip maximises no weighted sum at all, "
                "which is the blind spot worth knowing before relying on this method.")
    return {"table": t, "payoff": pay, "labels": lab, "note": note}


def epsilon_constraint(objectives, senses, A, b, rel=None, names=None, labels=None, lower=None,
                       upper=None, points: int = 21, augment: bool = True, integer=None,
                       primary: int = 0, refine_check: bool = True) -> dict:
    """Trace the frontier by optimising one objective with the others held at a level — ε-constraint.

    One objective is optimised while each of the others is constrained to be at least (or at most) ε, and
    ε is moved across its range. Unlike the weighted sum this reaches every Pareto point, convex dip or
    not. The augmented form adds a tiny bonus on the constrained objectives' slack, which removes the
    weakly dominated points that the plain version returns when a constraint binds loosely — those points
    look like frontier members and are not.
    """
    objectives = np.atleast_2d(np.asarray(objectives, float))
    k, n = objectives.shape
    if k < 2:
        raise ValueError("At least two objectives are needed.")
    senses = [str(s).lower()[:3] for s in senses]
    lab = list(labels) if labels else [f"objective {i + 1}" for i in range(k)]
    nm = list(names) if names else [f"x{j + 1}" for j in range(n)]
    pay = payoff_table(objectives, senses, A, b, rel, nm, lab, lower, upper, integer)
    others = [i for i in range(k) if i != int(primary)]
    grids = []
    for i in others:
        lo_, hi_ = pay["nadir"][lab[i]], pay["ideal"][lab[i]]
        grids.append(np.linspace(min(lo_, hi_), max(lo_, hi_), int(points)))
    A_ub0, b_ub0, A_eq0, b_eq0, bounds0, integrality = _mo_pieces(A, b, rel, lower, upper, n, integer)
    rng = np.array([max(abs(pay["ideal"][l] - pay["nadir"][l]), TOL) for l in lab])
    rows = []
    import itertools as _it
    for combo in _it.product(*grids):
        A_ub = list(A_ub0); b_ub = list(b_ub0)
        for i, eps in zip(others, combo):
            if senses[i] == "max":
                A_ub.append(-objectives[i]); b_ub.append(-float(eps))
            else:
                A_ub.append(objectives[i]); b_ub.append(float(eps))
        p = int(primary)
        c = objectives[p] * (-1.0 if senses[p] == "max" else 1.0)
        if augment:
            # a small pull on the other objectives, in normalised units, so a tie is broken towards the
            # efficient point rather than an arbitrary one on the same face
            for i in others:
                c = c + 1e-4 * (objectives[i] * (-1.0 if senses[i] == "max" else 1.0)) / rng[i] * rng[p]
        r = _solve(c, np.array(A_ub) if A_ub else None, np.array(b_ub) if b_ub else None,
                   np.array(A_eq0) if A_eq0 else None, np.array(b_eq0) if b_eq0 else None, bounds0,
                   integrality)
        if not r.success:
            continue
        x = np.asarray(r.x, float)
        x = np.where(np.abs(x) < 1e-11, 0.0, x)      # a solver's −0.0 reads as a negative area
        rows.append({**{f"ε on {lab[i]}": e for i, e in zip(others, combo)},
                     **{lab[i]: float(objectives[i] @ x) for i in range(k)},
                     **{nm[j]: x[j] for j in range(n)}})
    t = pd.DataFrame(rows)
    if len(t):
        t = t.drop_duplicates(subset=lab).reset_index(drop=True)
        keep = non_dominated(t[lab].to_numpy(float), senses)
        t["Pareto-efficient"] = keep
        front = t[keep].reset_index(drop=True)
    else:
        front = t
    note = [f"The grid produces {len(t)} distinct solutions, of which {int(np.sum(t['Pareto-efficient'])) if len(t) else 0} "
            "survive the dominance filter."]
    if len(t) and not bool(t["Pareto-efficient"].all()):
        note.append(f"{int((~t['Pareto-efficient']).sum())} grid points are dominated by another point "
                    "in the same set. That happens where a constraint binds loosely, and filtering them "
                    "out is not cosmetic: a dominated plan on a frontier chart is a plan nobody should "
                    "choose, presented as though it were a legitimate trade-off.")
    if augment:
        note.append("The augmented form was used: a weight of 1e-4 on the other objectives' own value, "
                    "in normalised units, which breaks ties towards the efficient end of a flat face.")
    note.append("Unlike the weighted sum, this method reaches every Pareto point, including any in a "
                "non-convex dip. Its cost is one optimisation per grid point, which with three or more "
                "objectives grows as the grid's power.")
    # "Reaches every Pareto point" is true of the method and not of any particular grid. The two cases
    # differ and must not be reported alike: with integer variables the frontier is a finite set of
    # isolated points, so a coarse grid genuinely *misses* some and doubling it settles whether any are
    # missing; with continuous variables the frontier is a curve, so a finer grid always returns more
    # points and that is sampling density, not omission.
    found = int(np.sum(t["Pareto-efficient"])) if len(t) else 0
    discrete = integrality is not None
    enough = None
    if not discrete:
        note.append("The variables are continuous, so the frontier is a curve and the points above are a "
                    "sample of it: a finer grid would return more of them without finding anything new. "
                    "The rates in the trade-off table are what carry the information between samples.")
    if refine_check and discrete and points <= 60 and len(t):
        fine = epsilon_constraint(objectives, senses, A, b, rel, nm, lab, lower, upper,
                                  points=2 * int(points), augment=augment, integer=integer,
                                  primary=primary, refine_check=False)
        more = int(np.sum(fine["table"]["Pareto-efficient"])) if len(fine["table"]) else 0
        enough = bool(more <= found)
        if not enough:
            note.append(f"Doubling the grid to {2 * int(points)} points finds {more} efficient "
                        f"solutions against {found} here, so this grid is stepping over parts of the "
                        "frontier. Raise the number of points until the count stops rising — on a "
                        "problem with integer variables the frontier is a set of isolated points and a "
                        "coarse grid simply misses some of them.")
        else:
            note.append(f"Doubling the grid finds no further efficient solutions, so the {found} shown "
                        "appear to be the whole frontier at this resolution.")
    return {"table": t, "frontier": front, "payoff": pay, "labels": lab,
            "efficient found": found, "grid is fine enough": enough, "note": note}


def non_dominated(values, senses) -> np.ndarray:
    """Flag the rows no other row beats on every objective (and beats strictly on at least one)."""
    V = np.atleast_2d(np.asarray(values, float))
    s = np.array([1.0 if str(x).lower()[:3] == "max" else -1.0 for x in senses])
    Z = V * s                                    # now everything is to be maximised
    m = Z.shape[0]
    keep = np.ones(m, bool)
    for i in range(m):
        if not keep[i]:
            continue
        better_eq = (Z >= Z[i] - 1e-9).all(axis=1)
        strictly = (Z > Z[i] + 1e-9).any(axis=1)
        if np.any(better_eq & strictly):
            keep[i] = False
    return keep


def trade_off(front: pd.DataFrame, labels) -> dict:
    """The rate of exchange along a two-objective frontier: how much of one buys a unit of the other."""
    lab = list(labels)
    if len(lab) != 2 or not len(front):
        return {"table": pd.DataFrame(), "note": []}
    t = front.sort_values(lab[0]).reset_index(drop=True)
    d1 = np.diff(t[lab[0]].to_numpy(float))
    d2 = np.diff(t[lab[1]].to_numpy(float))
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = np.where(np.abs(d1) > TOL, d2 / d1, np.nan)
    out = pd.DataFrame({f"from {lab[0]}": t[lab[0]].to_numpy()[:-1],
                        f"to {lab[0]}": t[lab[0]].to_numpy()[1:],
                        f"change in {lab[1]}": d2,
                        f"{lab[1]} per unit of {lab[0]}": rate})
    note = []
    good = out[f"{lab[1]} per unit of {lab[0]}"].dropna()
    if len(good):
        note.append(f"Along the frontier each extra unit of {lab[0]} costs between "
                    f"{abs(good).min():,.6g} and {abs(good).max():,.6g} of {lab[1]}.")
        if abs(good).max() > 3 * max(abs(good).min(), TOL):
            note.append("The rate is far from constant, so there is a stretch of the frontier where the "
                        "trade is cheap and another where it is dear. The knee between them is usually "
                        "the plan worth proposing, and it is invisible in any single weighted solution.")
        else:
            note.append("The rate is nearly constant across the frontier, which means there is no "
                        "natural knee: the choice of plan rests on the planner's priorities and not on "
                        "any feature of the problem.")
    return {"table": out, "note": note}
