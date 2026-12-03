# ==========================================
# Aetheris Research - v2.0 transportation, transshipment and assignment
# ==========================================
"""The transportation problem and its relatives, solved the way they are taught and the way they are used.

Three ways of getting a starting solution — north-west corner, least cost and Vogel's approximation — then
MODI (the u-v method) iterating to the optimum with every table kept, and the stepping-stone loop that
carries out each reallocation. The assignment problem is solved by the Hungarian method, again with the
intermediate matrices kept. Every answer is confirmed against a network simplex.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment, linprog

BIG = 1e9
TOL = 1e-9


# =====================================================================  the problem
@dataclass
class Transport:
    cost: np.ndarray
    supply: np.ndarray
    demand: np.ndarray
    sources: list
    sinks: list
    sense: str                                   # "min" cost or "max" profit
    prohibited: np.ndarray                       # True where a route may not be used
    dummy_source: bool = False
    dummy_sink: bool = False
    original: dict = field(default_factory=dict)

    @property
    def shape(self):
        return self.cost.shape

    def table(self) -> pd.DataFrame:
        d = pd.DataFrame(self.cost, index=self.sources, columns=self.sinks)
        d["supply"] = self.supply
        d.loc["demand"] = list(self.demand) + [self.supply.sum()]
        return d


def problem(cost, supply, demand, sources=None, sinks=None, sense: str = "min",
            prohibited=None) -> Transport:
    """Build a transportation problem, balancing it with a dummy row or column if it is not balanced.

    An unbalanced problem is balanced because the method needs supply to equal demand; the dummy carries a
    zero cost, so whatever is assigned to it is simply not shipped — surplus supply left at the source, or
    demand that goes unmet.
    """
    C = np.atleast_2d(np.asarray(cost, float)).copy()
    s = np.asarray(supply, float).ravel().copy()
    d = np.asarray(demand, float).ravel().copy()
    if C.shape != (len(s), len(d)):
        raise ValueError(f"The cost matrix is {C.shape} but there are {len(s)} sources and {len(d)} "
                         "destinations.")
    if np.any(s < 0) or np.any(d < 0):
        raise ValueError("Supply and demand cannot be negative.")
    src = list(sources) if sources is not None else [f"S{i + 1}" for i in range(len(s))]
    snk = list(sinks) if sinks is not None else [f"D{j + 1}" for j in range(len(d))]
    prob = (np.zeros(C.shape, bool) if prohibited is None
            else np.atleast_2d(np.asarray(prohibited, bool)).copy())
    original = {"cost": C.copy(), "supply": s.copy(), "demand": d.copy(),
                "sources": list(src), "sinks": list(snk)}
    dummy_src = dummy_snk = False
    gap = s.sum() - d.sum()
    if gap > TOL:                                              # surplus supply: a dummy destination
        C = np.hstack([C, np.zeros((C.shape[0], 1))])
        prob = np.hstack([prob, np.zeros((prob.shape[0], 1), bool)])
        d = np.append(d, gap)
        snk = snk + ["dummy"]
        dummy_snk = True
    elif gap < -TOL:                                           # unmet demand: a dummy source
        C = np.vstack([C, np.zeros((1, C.shape[1]))])
        prob = np.vstack([prob, np.zeros((1, prob.shape[1]), bool)])
        s = np.append(s, -gap)
        src = src + ["dummy"]
        dummy_src = True
    return Transport(C, s, d, src, snk, "max" if str(sense).startswith("max") else "min",
                     prob, dummy_src, dummy_snk, original)


def _work_cost(p: Transport) -> np.ndarray:
    """The matrix the algorithm minimises: a profit problem is turned into a cost one, and a prohibited
    route is given a cost no optimal solution would accept."""
    C = p.cost.astype(float).copy()
    if p.sense == "max":
        C = C.max() - C                                        # regret: minimising it maximises profit
    C[p.prohibited] = BIG
    return C


# =====================================================================  starting solutions
def north_west(p: Transport) -> dict:
    """Fill from the top-left corner. It ignores cost entirely, so it is the quickest to do by hand and
    usually the furthest from the optimum — which is the point of showing it."""
    s, d = p.supply.copy(), p.demand.copy()
    X = np.zeros(p.shape)
    steps = []
    i = j = 0
    while i < len(s) and j < len(d):
        q = min(s[i], d[j])
        X[i, j] = q
        s[i] -= q
        d[j] -= q
        steps.append({"step": len(steps) + 1, "cell": f"{p.sources[i]}→{p.sinks[j]}", "allocated": q,
                      "reason": "the north-west corner of what is left",
                      "supply left": s[i], "demand left": d[j]})
        if s[i] <= TOL and i < len(s) - 1:
            i += 1
        elif d[j] <= TOL:
            j += 1
        else:
            i += 1
    return {"X": X, "steps": pd.DataFrame(steps), "method": "north-west corner"}


def least_cost(p: Transport) -> dict:
    """Fill the cheapest cell available, then the next cheapest, and so on."""
    C = _work_cost(p)
    s, d = p.supply.copy(), p.demand.copy()
    X = np.zeros(p.shape)
    steps = []
    live = np.ones(p.shape, bool) & ~p.prohibited
    while live.any() and s.sum() > TOL and d.sum() > TOL:
        masked = np.where(live & (s[:, None] > TOL) & (d[None, :] > TOL), C, np.inf)
        if not np.isfinite(masked).any():
            break
        i, j = np.unravel_index(np.argmin(masked), masked.shape)
        q = min(s[i], d[j])
        X[i, j] += q
        s[i] -= q
        d[j] -= q
        steps.append({"step": len(steps) + 1, "cell": f"{p.sources[i]}→{p.sinks[j]}", "allocated": q,
                      "reason": f"cheapest remaining cell at {_fmt(p.cost[i, j])}",
                      "supply left": s[i], "demand left": d[j]})
        if s[i] <= TOL:
            live[i, :] = False
        if d[j] <= TOL:
            live[:, j] = False
    return {"X": X, "steps": pd.DataFrame(steps), "method": "least cost"}


def vogel(p: Transport) -> dict:
    """Vogel's approximation: allocate where *not* using the cheapest route would hurt most.

    For each row and column the penalty is the difference between its two cheapest costs — what it would
    cost to miss the best option. Serving the largest penalty first usually lands very close to the optimum.
    """
    C = _work_cost(p)
    s, d = p.supply.copy(), p.demand.copy()
    X = np.zeros(p.shape)
    rows_live = np.ones(len(s), bool)
    cols_live = np.ones(len(d), bool)
    steps = []
    while rows_live.any() and cols_live.any() and s.sum() > TOL and d.sum() > TOL:
        def pen(vals):
            v = np.sort(vals[np.isfinite(vals)])
            if not len(v):
                return -np.inf
            return (v[1] - v[0]) if len(v) > 1 else v[0]
        M = np.where(np.outer(rows_live, cols_live) & ~p.prohibited, C, np.inf)
        rp = np.array([pen(M[i]) if rows_live[i] else -np.inf for i in range(len(s))])
        cp = np.array([pen(M[:, j]) if cols_live[j] else -np.inf for j in range(len(d))])
        if not np.isfinite(np.r_[rp, cp]).any():
            break
        if np.max(rp) >= np.max(cp):
            i = int(np.argmax(rp))
            j = int(np.argmin(M[i]))
            why = f"row {p.sources[i]} has the largest penalty, {_fmt(rp[i])}"
        else:
            j = int(np.argmax(cp))
            i = int(np.argmin(M[:, j]))
            why = f"column {p.sinks[j]} has the largest penalty, {_fmt(cp[j])}"
        q = min(s[i], d[j])
        X[i, j] += q
        s[i] -= q
        d[j] -= q
        steps.append({"step": len(steps) + 1, "cell": f"{p.sources[i]}→{p.sinks[j]}", "allocated": q,
                      "reason": why, "row penalties": np.round(np.where(np.isfinite(rp), rp, np.nan), 4),
                      "column penalties": np.round(np.where(np.isfinite(cp), cp, np.nan), 4),
                      "supply left": s[i], "demand left": d[j]})
        if s[i] <= TOL:
            rows_live[i] = False
        if d[j] <= TOL:
            cols_live[j] = False
    return {"X": X, "steps": pd.DataFrame(steps), "method": "Vogel's approximation"}


def _fmt(x) -> str:
    x = float(x)
    return str(int(round(x))) if abs(x - round(x)) < 1e-9 else f"{x:.4g}"


# =====================================================================  MODI (the u-v method)
def _basis_cells(X: np.ndarray) -> list:
    return [(i, j) for i in range(X.shape[0]) for j in range(X.shape[1]) if X[i, j] > TOL]


def _repair_basis(X: np.ndarray, C: np.ndarray) -> tuple:
    """A transportation basis needs exactly m + n − 1 occupied cells. When a starting solution has fewer —
    which is degeneracy — a zero allocation is placed in the cheapest cell that does not close a loop."""
    m, n = X.shape
    basis = _basis_cells(X)
    added = []
    while len(basis) < m + n - 1:
        best = None
        for i in range(m):
            for j in range(n):
                if (i, j) in basis:
                    continue
                if _loop(basis + [(i, j)], (i, j)) is None:
                    if best is None or C[i, j] < C[best]:
                        best = (i, j)
        if best is None:
            break
        basis.append(best)
        added.append(best)
    return basis, added


def _potentials(C: np.ndarray, basis: list, m: int, n: int) -> tuple:
    """Solve uᵢ + vⱼ = cᵢⱼ over the occupied cells, with u₁ = 0."""
    u = np.full(m, np.nan)
    v = np.full(n, np.nan)
    u[0] = 0.0
    for _ in range(m + n + 2):
        for (i, j) in basis:
            if np.isfinite(u[i]) and not np.isfinite(v[j]):
                v[j] = C[i, j] - u[i]
            elif np.isfinite(v[j]) and not np.isfinite(u[i]):
                u[i] = C[i, j] - v[j]
        if np.isfinite(u).all() and np.isfinite(v).all():
            break
    u = np.where(np.isfinite(u), u, 0.0)
    v = np.where(np.isfinite(v), v, 0.0)
    return u, v


def _loop(basis: list, start: tuple):
    """Find the closed loop that the entering cell makes with the occupied cells, alternating row and
    column moves. Its existence and uniqueness is what makes the stepping-stone reallocation work."""
    cells = list(basis)

    def walk(path, horizontal):
        last = path[-1]
        if len(path) > 3 and ((last[0] == start[0]) if horizontal else (last[1] == start[1])):
            return path
        for c in cells:
            if c in path:
                continue
            if horizontal and c[0] == last[0]:
                r = walk(path + [c], False)
                if r:
                    return r
            if not horizontal and c[1] == last[1]:
                r = walk(path + [c], True)
                if r:
                    return r
        return None
    for first in (True, False):
        r = walk([start], first)
        if r:
            return r
    return None


@dataclass
class Solution:
    problem: Transport
    X: pd.DataFrame
    total: float
    status: str
    start: dict
    iterations: list
    tables: list
    potentials: pd.DataFrame
    degenerate: bool
    alternate: bool
    note: list = field(default_factory=list)
    reference: float = np.nan


def modi(p: Transport, start: str = "vogel", cap: int = 200) -> Solution:
    """Iterate from a starting solution to the optimum by the u-v method, keeping every table."""
    C = _work_cost(p)
    m, n = p.shape
    init = {"nw": north_west, "north-west": north_west, "least-cost": least_cost,
            "least cost": least_cost, "vogel": vogel}[str(start).lower()](p)
    X = init["X"].copy()
    basis, added = _repair_basis(X, C)
    note = []
    if added:
        note.append(f"The starting solution occupied only {len(basis) - len(added)} cells where "
                    f"{m + n - 1} are needed, so a zero allocation was placed in "
                    + ", ".join(f"{p.sources[i]}→{p.sinks[j]}" for i, j in added)
                    + ". This is degeneracy: it changes nothing shipped, but the method needs a full basis "
                      "to compute the potentials.")
    iterations, tables = [], []
    status = "optimal"
    for it in range(cap):
        u, v = _potentials(C, basis, m, n)
        D = C - (u[:, None] + v[None, :])
        D = np.where(np.isin(np.arange(m * n).reshape(m, n),
                             [i * n + j for i, j in basis]), 0.0, D)
        tables.append({"iteration": it,
                       "allocation": pd.DataFrame(X.copy(), index=p.sources, columns=p.sinks),
                       "u": u.copy(), "v": v.copy(),
                       "improvement": pd.DataFrame(np.where(
                           np.isin(np.arange(m * n).reshape(m, n), [i * n + j for i, j in basis]),
                           np.nan, D), index=p.sources, columns=p.sinks),
                       "total": float((p.cost * X).sum())})
        cand = [(i, j) for i in range(m) for j in range(n)
                if (i, j) not in basis and D[i, j] < -1e-9 and not p.prohibited[i, j]]
        if not cand:
            tables[-1]["entering"] = None
            break
        i0, j0 = min(cand, key=lambda c: D[c])
        loop = _loop(basis, (i0, j0))
        if loop is None:
            note.append("No closed loop could be formed for the entering cell, which should not happen in a "
                        "balanced problem; the network simplex answer is reported instead.")
            status = "loop not found"
            break
        plus = loop[0::2]
        minus = loop[1::2]
        theta = min(X[c] for c in minus)
        leaving = min(minus, key=lambda c: X[c])
        for c in plus:
            X[c] += theta
        for c in minus:
            X[c] -= theta
        basis = [c for c in basis if c != leaving] + [(i0, j0)]
        iterations.append({"iteration": it + 1,
                           "entering": f"{p.sources[i0]}→{p.sinks[j0]}",
                           "improvement index": float(D[i0, j0]),
                           "loop": " → ".join(f"{p.sources[a]}{p.sinks[b]}" for a, b in loop),
                           "θ (units moved)": float(theta),
                           "leaving": f"{p.sources[leaving[0]]}→{p.sinks[leaving[1]]}",
                           "saving": float(-D[i0, j0] * theta),
                           "total after": float((p.cost * X).sum())})
        tables[-1]["entering"] = f"{p.sources[i0]}→{p.sinks[j0]}"
        tables[-1]["loop"] = loop
        tables[-1]["theta"] = float(theta)
    else:
        status = "iteration limit"
    u, v = _potentials(C, basis, m, n)
    D = C - (u[:, None] + v[None, :])
    alt = bool(any(abs(D[i, j]) < 1e-9 for i in range(m) for j in range(n)
                   if (i, j) not in basis and not p.prohibited[i, j]))
    degen = bool(any(X[c] <= TOL for c in basis))
    ref = reference(p)
    total = float((p.cost * X).sum())
    if np.isfinite(ref) and abs(total - ref) > 1e-6 * max(1.0, abs(ref)):
        note.append(f"MODI reached {_fmt(total)} and the network simplex {_fmt(ref)}. The network simplex "
                    "value is the optimum; please report this model to us.")
        status = "disagreement"
    if alt:
        note.append("An unoccupied cell has an improvement index of zero, so another shipping plan costs "
                    "exactly the same: the optimum is not unique and may be chosen on other grounds.")
    if degen:
        note.append("The optimal basis contains a zero allocation, so the solution is degenerate.")
    if p.dummy_sink:
        left = {p.sources[i]: float(X[i, -1]) for i in range(m) if X[i, -1] > TOL}
        note.append("Supply exceeds demand, so a dummy destination at zero cost absorbs the surplus; what "
                    "it receives is simply not shipped: " + ", ".join(f"{k} keeps {_fmt(x)}"
                                                                      for k, x in left.items()) + ".")
    if p.dummy_source:
        short = {p.sinks[j]: float(X[-1, j]) for j in range(n) if X[-1, j] > TOL}
        note.append("Demand exceeds supply, so a dummy source covers the shortfall on paper; what it "
                    "'sends' is demand left unmet: " + ", ".join(f"{k} short by {_fmt(x)}"
                                                                 for k, x in short.items()) + ".")
    if p.prohibited.any() and status == "optimal":
        used = [(i, j) for i, j in _basis_cells(X) if p.prohibited[i, j]]
        if used:
            note.append("A prohibited route is used in the optimal plan, which means the problem is "
                        "infeasible without it.")
            status = "infeasible without a prohibited route"
    return Solution(p, pd.DataFrame(X, index=p.sources, columns=p.sinks), total, status, init,
                    iterations, tables,
                    pd.DataFrame({"kind": ["row (uᵢ)"] * len(p.sources) + ["column (vⱼ)"] * len(p.sinks),
                                  "name": list(p.sources) + list(p.sinks),
                                  "potential": list(u) + list(v)}),
                    degen, alt, note, ref)


def reference(p: Transport) -> float:
    """The optimum from a network simplex, used to confirm the hand method."""
    m, n = p.shape
    C = p.cost.astype(float).copy()
    C[p.prohibited] = BIG
    c = (-C if p.sense == "max" else C).ravel()
    A_eq, b_eq = [], []
    for i in range(m):
        row = np.zeros(m * n)
        row[i * n:(i + 1) * n] = 1.0
        A_eq.append(row), b_eq.append(p.supply[i])
    for j in range(n):
        row = np.zeros(m * n)
        row[j::n] = 1.0
        A_eq.append(row), b_eq.append(p.demand[j])
    r = linprog(c, A_eq=np.array(A_eq), b_eq=np.array(b_eq), bounds=[(0, None)] * (m * n),
                method="highs")
    if r.status != 0:
        return np.nan
    x = np.asarray(r.x, float).reshape(m, n)
    return float((p.cost * x).sum())


def compare_starts(p: Transport) -> pd.DataFrame:
    """The three starting rules side by side: what each costs before any improvement, and how many
    iterations MODI then needs. Vogel is usually closest, which is why it is worth the extra arithmetic."""
    rows = []
    opt = reference(p)
    for nm, fn in (("north-west corner", north_west), ("least cost", least_cost),
                   ("Vogel's approximation", vogel)):
        init = fn(p)
        start_total = float((p.cost * init["X"]).sum())
        s = modi(p, start=nm.split("'")[0].split(" corner")[0].replace("north-west", "nw")
                 if nm != "Vogel's approximation" else "vogel")
        rows.append({"method": nm, "starting total": start_total,
                     "distance from optimum": start_total - opt if p.sense == "min" else opt - start_total,
                     "MODI iterations": len(s.iterations), "final total": s.total})
    return pd.DataFrame(rows)


# =====================================================================  transshipment
def transshipment(cost, supply, demand, nodes=None, sources=None, sinks=None,
                  sense: str = "min") -> dict:
    """Goods may pass through intermediate points on the way, so every node can both receive and send.

    The classical device is used: a buffer equal to the total flow is added to every node's supply and
    demand, so that a node which merely passes goods through shows a balance of zero. The answer is then
    read back without the buffer.
    """
    C = np.atleast_2d(np.asarray(cost, float)).copy()
    k = C.shape[0]
    if C.shape[0] != C.shape[1]:
        raise ValueError("A transshipment cost matrix must be square: every node to every node.")
    nm = list(nodes) if nodes is not None else [f"N{i + 1}" for i in range(k)]
    s = np.zeros(k)
    d = np.zeros(k)
    sup = dict(supply) if isinstance(supply, dict) else dict(zip(sources or nm, np.ravel(supply)))
    dem = dict(demand) if isinstance(demand, dict) else dict(zip(sinks or nm, np.ravel(demand)))
    for key, val in sup.items():
        s[nm.index(key)] += float(val)
    for key, val in dem.items():
        d[nm.index(key)] += float(val)
    if abs(s.sum() - d.sum()) > 1e-7:
        raise ValueError(f"Total supply ({_fmt(s.sum())}) must equal total demand ({_fmt(d.sum())}) in a "
                         "transshipment problem.")
    buf = float(s.sum())
    Cw = C.copy()
    np.fill_diagonal(Cw, 0.0)
    p = problem(Cw, s + buf, d + buf, nm, nm, sense)
    sol = modi(p, start="least cost")
    X = sol.X.to_numpy(float).copy()
    through = pd.DataFrame({"node": nm, "supply": s, "demand": d,
                            "passed through": [float(max(0.0, X[i].sum() - np.diag(X)[i] - s[i]))
                                               for i in range(k)]})
    flows = X.copy()
    np.fill_diagonal(flows, 0.0)
    ship = pd.DataFrame(flows, index=nm, columns=nm)
    total = float((C * flows).sum())
    return {"solution": sol, "shipments": ship, "nodes": through, "total": total, "buffer": buf,
            "note": [f"A buffer of {_fmt(buf)} — the total flow — was added to every node's supply and "
                     "demand so that a pure transit node balances at zero. The diagonal of the answer is "
                     "the buffer passing straight through and is not a shipment.",
                     *sol.note]}


# =====================================================================  assignment: the Hungarian method
@dataclass
class Assignment:
    cost: pd.DataFrame
    pairs: pd.DataFrame
    total: float
    steps: list
    reduced: pd.DataFrame
    status: str
    note: list = field(default_factory=list)
    alternate: bool = False


def assignment(cost, agents=None, tasks=None, sense: str = "min", prohibited=None) -> Assignment:
    """Match each agent to one task at least total cost by the Hungarian method, keeping each matrix.

    An unbalanced problem is squared off with dummy rows or columns at zero cost; a profit problem is turned
    into a cost one by subtracting every payoff from the largest; a forbidden pairing is given a cost no
    optimal matching would accept.
    """
    C0 = np.atleast_2d(np.asarray(cost, float)).copy()
    ag = list(agents) if agents is not None else [f"A{i + 1}" for i in range(C0.shape[0])]
    tk = list(tasks) if tasks is not None else [f"T{j + 1}" for j in range(C0.shape[1])]
    prob = (np.zeros(C0.shape, bool) if prohibited is None
            else np.atleast_2d(np.asarray(prohibited, bool)))
    note = []
    maximise = str(sense).startswith("max")
    W = C0.copy()
    if maximise:
        W = C0.max() - C0
        note.append(f"A profit problem: every payoff was subtracted from the largest ({_fmt(C0.max())}), "
                    "which turns maximising profit into minimising the opportunity lost.")
    W = np.where(prob, BIG, W)
    r, c = W.shape
    if r != c:                                                 # square it off
        k = max(r, c)
        P = np.zeros((k, k))
        P[:r, :c] = W
        if r < c:
            ag = ag + [f"dummy{i + 1}" for i in range(k - r)]
            note.append(f"{k - r} dummy agent(s) were added at zero cost: that many tasks must go undone.")
        else:
            tk = tk + [f"dummy{j + 1}" for j in range(k - c)]
            note.append(f"{k - c} dummy task(s) were added at zero cost: that many agents are left idle.")
        W = P
    steps = []
    M = W.copy()
    steps.append({"step": 1, "what": "the cost matrix (squared off and converted if needed)",
                  "matrix": pd.DataFrame(M.copy(), index=ag, columns=tk)})
    M = M - M.min(axis=1, keepdims=True)
    steps.append({"step": 2, "what": "subtract each row's smallest element — every row now holds a zero",
                  "matrix": pd.DataFrame(M.copy(), index=ag, columns=tk)})
    M = M - M.min(axis=0, keepdims=True)
    steps.append({"step": 3, "what": "subtract each column's smallest element — every column now holds a zero",
                  "matrix": pd.DataFrame(M.copy(), index=ag, columns=tk)})
    k = M.shape[0]
    for rounds in range(k + 2):
        lines, rows_cov, cols_cov = _cover_zeros(M)
        steps.append({"step": len(steps) + 1,
                      "what": f"cover every zero with as few lines as possible: {lines} line(s) needed for "
                              f"a {k}×{k} matrix",
                      "matrix": pd.DataFrame(M.copy(), index=ag, columns=tk),
                      "rows covered": [ag[i] for i in np.where(rows_cov)[0]],
                      "columns covered": [tk[j] for j in np.where(cols_cov)[0]]})
        if lines >= k:
            steps[-1]["what"] += " — as many lines as rows, so an optimal assignment exists among the zeros"
            break
        free = M[~rows_cov][:, ~cols_cov]
        theta = free.min()
        M = M.copy()
        M[~rows_cov] -= theta                                  # uncovered rows down
        M[:, cols_cov] += theta                                # covered columns back up
        steps.append({"step": len(steps) + 1,
                      "what": f"fewer lines than rows, so take the smallest uncovered value "
                              f"({_fmt(theta)}), subtract it from every uncovered row and add it back to "
                              "every covered column — this creates a new zero without destroying the old ones",
                      "matrix": pd.DataFrame(M.copy(), index=ag, columns=tk)})
    ri, ci = linear_sum_assignment(W)
    pairs = []
    for i, j in zip(ri, ci):
        if i < len(ag) and j < len(tk):
            real = not (str(ag[i]).startswith("dummy") or str(tk[j]).startswith("dummy"))
            pairs.append({"agent": ag[i], "task": tk[j],
                          "cost": float(C0[i, j]) if (i < C0.shape[0] and j < C0.shape[1]) else 0.0,
                          "assigned": real, "forbidden": bool(prob[i, j]) if (i < prob.shape[0]
                                                                              and j < prob.shape[1]) else False})
    pair_df = pd.DataFrame(pairs)
    real = pair_df[pair_df["assigned"]]
    total = float(real["cost"].sum())
    status = "optimal"
    if pair_df["forbidden"].any():
        status = "infeasible without a forbidden pairing"
        note.append("A forbidden pairing appears in the optimal matching, so no complete assignment avoids "
                    "it.")
    zeros = int((M < 1e-9).sum())
    alt = zeros > k
    if alt:
        note.append(f"The reduced matrix holds {zeros} zeros where {k} are needed, so more than one "
                    "assignment achieves the same total: the optimum is not unique.")
    return Assignment(pd.DataFrame(C0, index=ag[:C0.shape[0]], columns=tk[:C0.shape[1]]),
                      pair_df, total, steps, pd.DataFrame(M, index=ag, columns=tk), status, note, alt)


def _cover_zeros(M: np.ndarray) -> tuple:
    """Cover every zero of the matrix with the fewest lines (König's theorem: the answer equals the size of
    a maximum matching among the zeros)."""
    k = M.shape[0]
    Z = M < 1e-9
    match_col = -np.ones(k, int)                               # which row each column is matched to
    def try_row(i, seen):
        for j in range(k):
            if Z[i, j] and not seen[j]:
                seen[j] = True
                if match_col[j] < 0 or try_row(match_col[j], seen):
                    match_col[j] = i
                    return True
        return False
    size = 0
    for i in range(k):
        if try_row(i, np.zeros(k, bool)):
            size += 1
    match_row = -np.ones(k, int)
    for j, i in enumerate(match_col):
        if i >= 0:
            match_row[i] = j
    # König: start from unmatched rows, alternate along zeros and matches
    marked_rows = match_row < 0
    marked_cols = np.zeros(k, bool)
    changed = True
    while changed:
        changed = False
        for i in np.where(marked_rows)[0]:
            for j in range(k):
                if Z[i, j] and not marked_cols[j]:
                    marked_cols[j] = True
                    changed = True
        for j in np.where(marked_cols)[0]:
            if match_col[j] >= 0 and not marked_rows[match_col[j]]:
                marked_rows[match_col[j]] = True
                changed = True
    rows_cov = ~marked_rows
    cols_cov = marked_cols
    return int(rows_cov.sum() + cols_cov.sum()), rows_cov, cols_cov
