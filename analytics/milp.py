# ==========================================
# Aetheris Research - v2.0 integer and mixed-integer programming
# ==========================================
"""Integer programming: branch and bound with the whole search tree kept, Gomory cutting planes, and the
standard model families (knapsack, fixed charge, set covering, facility location).

As in the linear case the optimum is confirmed by a trusted solver — HiGHS's branch-and-cut — while a branch
and bound written out here records every node, its relaxation, the variable branched on and why the node was
closed, because that tree is what a student is asked to draw.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import linprog, milp as _milp, Bounds, LinearConstraint

from analytics.lp import Model, model, solve as lp_solve, _num

TOL = 1e-6


# =====================================================================  branch and bound
@dataclass
class Node:
    id: int
    parent: int
    depth: int
    lower: np.ndarray
    upper: np.ndarray
    branch: str                                  # the restriction that created this node
    status: str
    z: float
    x: np.ndarray
    verdict: str                                 # why the node was closed
    integral: bool


@dataclass
class Tree:
    nodes: list
    table: pd.DataFrame
    best_z: float
    best_x: np.ndarray
    status: str
    explored: int
    pruned: int
    relaxation: float
    gap: float
    note: list = field(default_factory=list)


def _relax(mod: Model, lower: np.ndarray, upper: np.ndarray):
    """Solve the linear relaxation of one node."""
    A_ub, b_ub, A_eq, b_eq = [], [], [], []
    for i in range(mod.m):
        if mod.rel[i] == "<=":
            A_ub.append(mod.A[i]), b_ub.append(mod.b[i])
        elif mod.rel[i] == ">=":
            A_ub.append(-mod.A[i]), b_ub.append(-mod.b[i])
        else:
            A_eq.append(mod.A[i]), b_eq.append(mod.b[i])
    bounds = list(zip(np.where(np.isfinite(lower), lower, None),
                      np.where(np.isfinite(upper), upper, None)))
    r = linprog(-mod.c if mod.sense == "max" else mod.c,
                A_ub=np.array(A_ub) if A_ub else None, b_ub=np.array(b_ub) if b_ub else None,
                A_eq=np.array(A_eq) if A_eq else None, b_eq=np.array(b_eq) if b_eq else None,
                bounds=bounds, method="highs")
    if r.status != 0:
        return ("infeasible" if r.status == 2 else "unbounded"), np.nan, np.full(mod.n, np.nan)
    z = float(-r.fun if mod.sense == "max" else r.fun)
    return "optimal", z, np.asarray(r.x, float)


def branch_and_bound(mod: Model, rule: str = "most-fractional", search: str = "best-first",
                     cap: int = 600) -> Tree:
    """Explore the tree, keeping every node.

    `rule` picks the branching variable — "most-fractional" (the one furthest from an integer) or "first"
    (the lowest index), which is what a textbook example usually does. `search` is "best-first" (take the
    most promising open node, which closes the tree fastest) or "depth-first" (which finds a feasible
    integer solution soonest, and is easier to draw).
    """
    ints = np.where(mod.integer)[0]
    if not len(ints):
        s = lp_solve(mod, sensitivity=False)
        return Tree([], pd.DataFrame(), s.z, s.x, s.status, 0, 0, s.z, 0.0,
                    ["No variable is declared integer, so this is an ordinary linear programme."])
    maximise = mod.sense == "max"
    best_z = -np.inf if maximise else np.inf
    best_x = np.full(mod.n, np.nan)
    nodes, open_q, nid, pruned = [], [], 0, 0
    st0, z0, x0 = _relax(mod, mod.lower, mod.upper)
    relaxation = z0
    note = []
    if st0 != "optimal":
        return Tree([], pd.DataFrame(), np.nan, best_x, st0, 0, 0, np.nan, np.nan,
                    [f"The relaxation at the root is {st0}, so the integer problem is too."])
    open_q.append(Node(0, -1, 0, mod.lower.copy(), mod.upper.copy(), "root", st0, z0, x0, "", False))
    while open_q and len(nodes) < cap:
        if search == "depth-first":
            node = open_q.pop()
        else:
            open_q.sort(key=lambda nd: nd.z, reverse=maximise)
            node = open_q.pop(0)
        frac = [j for j in ints if abs(node.x[j] - np.round(node.x[j])) > TOL]
        if not frac:
            node.integral = True
            improved = (node.z > best_z + TOL) if maximise else (node.z < best_z - TOL)
            if improved:
                best_z, best_x = node.z, node.x.copy()
                node.verdict = "new best integer solution"
            else:
                node.verdict = "integer but no better than the incumbent"
                pruned += 1
            nodes.append(node)
            continue
        bound_worse = (node.z <= best_z + TOL) if maximise else (node.z >= best_z - TOL)
        if np.isfinite(best_z) and bound_worse:
            node.verdict = (f"pruned: its bound {_num(node.z)} cannot beat the incumbent "
                            f"{_num(best_z)}")
            pruned += 1
            nodes.append(node)
            continue
        j = int(frac[0]) if rule == "first" else int(frac[np.argmax(
            [abs(node.x[k] - np.round(node.x[k])) for k in frac])])
        v = node.x[j]
        node.verdict = f"branch on {mod.names[j]} = {v:.4f}"
        nodes.append(node)
        for side in ("floor", "ceil"):
            lo, up = node.lower.copy(), node.upper.copy()
            if side == "floor":
                up[j] = np.floor(v)
                txt = f"{mod.names[j]} ≤ {_num(np.floor(v))}"
            else:
                lo[j] = np.ceil(v)
                txt = f"{mod.names[j]} ≥ {_num(np.ceil(v))}"
            if lo[j] > up[j] + TOL:
                continue
            nid += 1
            st, z, x = _relax(mod, lo, up)
            child = Node(nid, node.id, node.depth + 1, lo, up, txt, st, z, x, "", False)
            if st != "optimal":
                child.verdict = "infeasible: this branch is empty"
                pruned += 1
                nodes.append(child)
                continue
            worse = (z <= best_z + TOL) if maximise else (z >= best_z - TOL)
            if np.isfinite(best_z) and worse:
                child.verdict = (f"pruned: its bound {_num(z)} cannot beat the incumbent {_num(best_z)}")
                pruned += 1
                nodes.append(child)
                continue
            open_q.append(child)
    if len(nodes) >= cap:
        note.append(f"The search was stopped at {cap} nodes; the best integer solution found is reported, "
                    "and the gap to the relaxation says how far it might be from the optimum.")
    status = "optimal" if np.isfinite(best_z) else "infeasible"
    gap = abs(relaxation - best_z) / max(1e-12, abs(best_z)) if np.isfinite(best_z) else np.nan
    rows = [{"node": nd.id, "parent": "" if nd.parent < 0 else nd.parent, "depth": nd.depth,
             "restriction": nd.branch, "relaxation Z": nd.z, "integral": nd.integral,
             "outcome": nd.verdict,
             **{nm: (float(nd.x[k]) if np.isfinite(nd.x[k]) else np.nan)
                for k, nm in enumerate(mod.names)}}
            for nd in sorted(nodes, key=lambda n: n.id)]
    note.append(f"The relaxation gives {_num(relaxation)} and the integer optimum {_num(best_z)}; the "
                f"difference is the price of integrality. {len(nodes)} node(s) were examined and "
                f"{pruned} closed without branching.")
    return Tree(nodes, pd.DataFrame(rows), best_z, best_x, status, len(nodes), pruned,
                relaxation, gap, note)


# =====================================================================  the full integer solve
@dataclass
class IntSolution:
    model: Model
    status: str
    x: np.ndarray
    z: float
    variables: pd.DataFrame
    relaxation: float
    gap: float
    tree: Tree
    constraints: pd.DataFrame
    note: list = field(default_factory=list)


def solve(mod: Model, rule: str = "most-fractional", search: str = "best-first",
          with_tree: bool = True, cap: int = 600) -> IntSolution:
    """Solve the integer programme with HiGHS, and record the branch-and-bound tree alongside."""
    if not mod.integer.any():
        s = lp_solve(mod)
        return IntSolution(mod, s.status, s.x, s.z, s.variables, s.z, 0.0,
                           Tree([], pd.DataFrame(), s.z, s.x, s.status, 0, 0, s.z, 0.0, []),
                           s.shadow, s.note + ["No integer variables: solved as a linear programme."])
    cons, lo_c, up_c = [], [], []
    for i in range(mod.m):
        cons.append(mod.A[i])
        if mod.rel[i] == "<=":
            lo_c.append(-np.inf), up_c.append(mod.b[i])
        elif mod.rel[i] == ">=":
            lo_c.append(mod.b[i]), up_c.append(np.inf)
        else:
            lo_c.append(mod.b[i]), up_c.append(mod.b[i])
    res = _milp(c=(-mod.c if mod.sense == "max" else mod.c),
                constraints=LinearConstraint(np.array(cons), lo_c, up_c),
                bounds=Bounds(mod.lower, mod.upper),
                integrality=np.where(mod.integer, 1, 0))
    status = {0: "optimal", 2: "infeasible", 3: "unbounded"}.get(res.status, "failed")
    if status != "optimal":
        x, z = np.full(mod.n, np.nan), np.nan
    else:
        x = np.asarray(res.x, float)
        x = np.where(mod.integer, np.round(x), x)
        z = float(mod.c @ x)
    tree = (branch_and_bound(mod, rule=rule, search=search, cap=cap) if with_tree
            else Tree([], pd.DataFrame(), z, x, status, 0, 0, np.nan, np.nan, []))
    note = list(tree.note)
    if status == "optimal" and tree.nodes and np.isfinite(tree.best_z) and abs(tree.best_z - z) > 1e-6:
        note.append(f"The branch and bound written out here reached {_num(tree.best_z)} and HiGHS "
                    f"{_num(z)}; the HiGHS answer is reported.")
    st0, z0, _ = _relax(mod, mod.lower, mod.upper)
    gap = abs(z0 - z) / max(1e-12, abs(z)) if (np.isfinite(z) and np.isfinite(z0)) else np.nan
    varr = pd.DataFrame({"Variable": mod.names, "value": x,
                         "objective coefficient": mod.c, "contribution": mod.c * x,
                         "kind": np.where(mod.binary, "binary",
                                          np.where(mod.integer, "integer", "continuous"))})
    rows = [{"Constraint": mod.rows[i], "relation": mod.rel[i], "RHS": float(mod.b[i]),
             "used": float(mod.A[i] @ x) if status == "optimal" else np.nan,
             "slack/surplus": abs(float(mod.b[i] - mod.A[i] @ x)) if status == "optimal" else np.nan,
             "binding": bool(abs(float(mod.b[i] - mod.A[i] @ x)) < 1e-7) if status == "optimal" else False}
            for i in range(mod.m)]
    if status == "optimal":
        note.append("Sensitivity analysis is not reported for an integer programme: shadow prices come from "
                    "the derivative of a continuous optimum, and an integer optimum jumps rather than "
                    "sloping, so the usual ranges have no meaning here. Re-solve with a changed "
                    "right-hand side instead.")
    return IntSolution(mod, status, x, z, varr, z0, gap, tree, pd.DataFrame(rows), note)


# =====================================================================  Gomory cutting planes
def gomory(mod: Model, rounds: int = 12) -> dict:
    """Add Gomory fractional cuts to the relaxation, round after round, until it turns integral.

    A cut is read off a row of the optimal tableau whose basic variable is fractional: the fractional parts
    of that row must satisfy Σ fⱼ xⱼ ≥ f₀. Each cut removes the fractional vertex without removing any
    integer point, which is why it is valid. The method is shown because it explains where a cut comes from;
    in practice a solver mixes cuts with branching.
    """
    from analytics.lp import simplex, standardise
    ints = np.where(mod.integer)[0]
    if not len(ints):
        raise ValueError("Cutting planes need at least one integer variable.")
    work = model(mod.sense, mod.c, mod.A, mod.rel, mod.b, mod.names, mod.rows, mod.lower, mod.upper)
    cuts, history = [], []
    for k in range(int(rounds)):
        st, z, x = _relax(work, work.lower, work.upper)
        if st != "optimal":
            history.append({"round": k, "Z": np.nan, "status": st, "cut": "—"})
            break
        frac = [j for j in ints if abs(x[j] - np.round(x[j])) > 1e-7]
        history.append({"round": k, "Z": z, "status": st,
                        "fractional": ", ".join(mod.names[j] for j in frac) or "none",
                        **{nm: float(x[j]) for j, nm in enumerate(work.names[:mod.n])}})
        if not frac:
            break
        sx = simplex(work)
        std = standardise(work)
        T, basis = sx.final, sx.basis
        row = None
        for i, bj in enumerate(basis):
            if bj < mod.n and bj in ints and abs(T[1 + i, -1] - np.round(T[1 + i, -1])) > 1e-7:
                row = i
                break
        if row is None:
            history[-1]["cut"] = "no fractional basic row in the tableau; switching to branching"
            break
        # the fractional parts of the row, with near-integers snapped so that -1e-16 does not read as 1
        row_vals = np.where(np.abs(T[1 + row] - np.round(T[1 + row])) < 1e-9,
                            np.round(T[1 + row]), T[1 + row])
        frac = row_vals - np.floor(row_vals)
        frac = np.where(np.minimum(frac, 1 - frac) < 1e-9, 0.0, frac)
        f0 = frac[-1]
        fj = frac[:len(std.names)]
        if f0 <= 1e-9:
            history[-1]["cut"] = "the row's right-hand side is integral after all; switching to branching"
            break
        # Express the cut in the original variables. The substitution is read off the *standard* form,
        # whose rows may have been multiplied by −1 to make the right-hand side non-negative — taking the
        # coefficients from the user's matrix instead would get the sign of such a slack backwards.
        ns = std.n_structural
        coef = np.zeros(mod.n)
        rhs = f0
        for j in range(mod.n):
            coef[j] += fj[j]
        for j, kind in enumerate(std.kind):
            if abs(fj[j]) < 1e-12 or kind == "structural":
                continue
            i_row = int(std.names[j][1:]) - 1
            if kind == "slack":                                # sᵢ = bᵢ − Aᵢx  (in standard form)
                coef += -fj[j] * std.A[i_row, :ns][:mod.n]
                rhs -= fj[j] * std.b[i_row]
            elif kind == "surplus":                            # eᵢ = Aᵢx − bᵢ
                coef += fj[j] * std.A[i_row, :ns][:mod.n]
                rhs += fj[j] * std.b[i_row]
        if np.max(np.abs(coef)) < 1e-9:
            history[-1]["cut"] = "the cut is degenerate; switching to branching"
            break
        if coef @ x >= rhs - 1e-7:                             # it must exclude the fractional vertex
            history[-1]["cut"] = "the derived cut does not exclude the current point; switching to branching"
            break
        txt = " + ".join(f"{_num(c)}·{nm}" for c, nm in zip(coef, mod.names) if abs(c) > 1e-9)
        history[-1]["cut"] = f"{txt} ≥ {_num(rhs)}"
        cuts.append({"round": k + 1, "coefficients": coef.copy(), "rhs": float(rhs), "written": txt})
        work = model(work.sense, work.c, np.vstack([work.A, coef]), list(work.rel) + [">="],
                     np.append(work.b, rhs), work.names, list(work.rows) + [f"Gomory cut {k + 1}"],
                     work.lower, work.upper)
    return {"history": pd.DataFrame(history), "cuts": cuts, "model": work,
            "note": (f"{len(cuts)} cut(s) were added. Each one removes the fractional vertex the relaxation "
                     "had settled on while keeping every integer point, so the relaxation tightens towards "
                     "the integer optimum." if cuts else
                     "The relaxation was already integral, so no cut was needed.")}


# =====================================================================  standard model families
def knapsack(values, weights, capacity: float, names=None, bounded: bool = False) -> Model:
    """Choose items to maximise value within a capacity: the 0-1 knapsack, or bounded if repeats allowed."""
    v = np.asarray(values, float).ravel()
    w = np.asarray(weights, float).ravel()
    if len(v) != len(w):
        raise ValueError("One weight per item, please.")
    nm = list(names) if names is not None else [f"item{j + 1}" for j in range(len(v))]
    if bounded:
        return model("max", v, [w], ["<="], [capacity], nm, ["capacity"],
                     integer=np.ones(len(v), bool))
    return model("max", v, [w], ["<="], [capacity], nm, ["capacity"], binary=np.ones(len(v), bool))


def fixed_charge(variable_cost, fixed_cost, capacity, demand: float, names=None) -> Model:
    """Each activity carries a one-off cost if it is used at all: minimise Σ(cⱼxⱼ + fⱼyⱼ) with xⱼ ≤ Mⱼyⱼ.

    The link xⱼ ≤ Mⱼyⱼ is what makes the fixed cost bite: yⱼ cannot be 0 while xⱼ is positive.
    """
    c = np.asarray(variable_cost, float).ravel()
    f = np.asarray(fixed_cost, float).ravel()
    M = np.asarray(capacity, float).ravel()
    k = len(c)
    nm = list(names) if names is not None else [f"p{j + 1}" for j in range(k)]
    names_all = [f"x_{n}" for n in nm] + [f"y_{n}" for n in nm]
    A, rel, b, rows = [], [], [], []
    A.append(np.r_[np.ones(k), np.zeros(k)]), rel.append(">="), b.append(demand), rows.append("demand")
    for j in range(k):
        row = np.zeros(2 * k)
        row[j] = 1.0
        row[k + j] = -M[j]
        A.append(row), rel.append("<="), b.append(0.0)
        rows.append(f"link {nm[j]}")
    binary = np.r_[np.zeros(k, bool), np.ones(k, bool)]
    return model("min", np.r_[c, f], A, rel, b, names_all, rows, binary=binary)


def set_covering(coverage, costs=None, names=None, demands=None, at_least: int = 1) -> Model:
    """Choose the cheapest set of facilities so that every demand point is covered at least once.

    `coverage` is a matrix with one row per demand point and one column per candidate site, holding 1 where
    that site covers that point.
    """
    C = np.atleast_2d(np.asarray(coverage, float))
    p, k = C.shape
    cost = np.ones(k) if costs is None else np.asarray(costs, float).ravel()
    nm = list(names) if names is not None else [f"site{j + 1}" for j in range(k)]
    dm = list(demands) if demands is not None else [f"point{i + 1}" for i in range(p)]
    return model("min", cost, C, [">="] * p, [at_least] * p, nm,
                 [f"cover {d}" for d in dm], binary=np.ones(k, bool))


def facility_location(fixed, transport, capacity=None, demand=None, sites=None, clients=None) -> Model:
    """Where to open facilities and who they serve: minimise Σfⱼyⱼ + Σcᵢⱼxᵢⱼ.

    With `capacity` the problem is the capacitated version and xᵢⱼ is a quantity; without it each client is
    assigned whole to one open site.
    """
    f = np.asarray(fixed, float).ravel()
    C = np.atleast_2d(np.asarray(transport, float))
    p, k = C.shape                                             # clients x sites
    if len(f) != k:
        raise ValueError("One fixed cost per candidate site.")
    sn = list(sites) if sites is not None else [f"site{j + 1}" for j in range(k)]
    cn = list(clients) if clients is not None else [f"client{i + 1}" for i in range(p)]
    dm = np.ones(p) if demand is None else np.asarray(demand, float).ravel()
    nx = p * k
    names = [f"x[{cn[i]},{sn[j]}]" for i in range(p) for j in range(k)] + [f"open_{s}" for s in sn]
    A, rel, b, rows = [], [], [], []
    for i in range(p):                                         # every client fully served
        row = np.zeros(nx + k)
        row[i * k:(i + 1) * k] = 1.0
        A.append(row), rel.append("="), b.append(1.0), rows.append(f"serve {cn[i]}")
    for i in range(p):                                         # a client can only use an open site
        for j in range(k):
            row = np.zeros(nx + k)
            row[i * k + j] = 1.0
            row[nx + j] = -1.0
            A.append(row), rel.append("<="), b.append(0.0)
            rows.append(f"{cn[i]} needs {sn[j]} open")
    if capacity is not None:
        cap = np.asarray(capacity, float).ravel()
        for j in range(k):
            row = np.zeros(nx + k)
            for i in range(p):
                row[i * k + j] = dm[i]
            row[nx + j] = -cap[j]
            A.append(row), rel.append("<="), b.append(0.0)
            rows.append(f"capacity {sn[j]}")
    c = np.r_[(C * dm[:, None]).ravel(), f]
    binary = np.r_[np.zeros(nx, bool), np.ones(k, bool)]
    integer = np.r_[np.ones(nx, bool) if capacity is None else np.zeros(nx, bool), np.ones(k, bool)]
    mod = model("min", c, A, rel, b, names, rows, binary=binary)
    mod.integer = integer | binary
    mod.upper = np.r_[np.ones(nx), np.ones(k)]
    return mod


def read_solution(mod: Model, x: np.ndarray, prefix: str = "x[") -> pd.DataFrame:
    """Lay an assignment-style solution out as a readable table of who does what."""
    rows = []
    for nm, v in zip(mod.names, x):
        if nm.startswith(prefix) and v > 0.5:
            inner = nm[len(prefix):].rstrip("]")
            parts = inner.split(",")
            rows.append({"from": parts[0], "to": parts[-1], "amount": float(v)})
    return pd.DataFrame(rows)
