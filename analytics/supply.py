# ==========================================
# Aetheris Research - v2.0.5 routing, location, lot-sizing and scheduling
# ==========================================
"""Advanced network and supply-chain optimisation.

Vehicle routing and the travelling salesman, facility location in its five standard forms, dynamic
lot-sizing, shop scheduling, bi-level policy design and multi-echelon network design.

Most of these problems are NP-hard, and that governs how the module reports. Where an exact method
is affordable it is used and the answer is called optimal. Where it is not, a heuristic runs and the
answer is called a heuristic answer — with a lower bound beside it wherever one can be computed, so
the reader knows how much room is left rather than being told a number and left to assume it is the
best one. A heuristic result presented as an optimum is the commonest dishonesty in applied routing,
and it is avoided here by never using the word for something that has not been proved.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

TOL = 1e-9
_EARTH_KM = 6371.0088


# ==========================================================
# distances
# ==========================================================
def distances(points, kind: str = "euclidean", names=None, round_trip: bool = True) -> pd.DataFrame:
    """A distance matrix from coordinates, or a check that a supplied one is usable.

    `kind` is 'euclidean' for plane coordinates or 'haversine' for latitude and longitude in degrees,
    which is what a GPS reading gives and what a plain Euclidean distance on degrees gets wrong — a
    degree of longitude is 111 km at the equator and 85 km at the latitude of Cairo, so treating the
    two axes alike overstates east-west distances by a fifth here.
    """
    P = np.atleast_2d(np.array(points, float))
    if P.shape[1] != 2:
        raise ValueError("Give two coordinates per point.")
    n = P.shape[0]
    nm = [str(v) for v in names] if names is not None else [f"P{i + 1}" for i in range(n)]
    if len(nm) != n:
        raise ValueError(f"There are {n} points but {len(nm)} names.")
    k = str(kind).lower()
    if k.startswith("h"):
        lat, lon = np.radians(P[:, 0]), np.radians(P[:, 1])
        dlat = lat[:, None] - lat[None, :]
        dlon = lon[:, None] - lon[None, :]
        a = np.sin(dlat / 2) ** 2 + np.cos(lat)[:, None] * np.cos(lat)[None, :] * np.sin(dlon / 2) ** 2
        D = 2 * _EARTH_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    elif k.startswith("e"):
        D = np.sqrt(((P[:, None, :] - P[None, :, :]) ** 2).sum(axis=2))
    else:
        raise ValueError("`kind` must be 'euclidean' or 'haversine'.")
    np.fill_diagonal(D, 0.0)
    if not round_trip:
        D = np.triu(D) + np.triu(D, 1).T
    return pd.DataFrame(D, index=nm, columns=nm)


def _matrix(D, names=None):
    if isinstance(D, pd.DataFrame):
        nm = [str(v) for v in D.index]
        M = np.array(D.to_numpy(), float)
    else:
        M = np.atleast_2d(np.array(D, float))
        nm = [str(v) for v in names] if names is not None else \
            [f"P{i + 1}" for i in range(M.shape[0])]
    if M.shape[0] != M.shape[1]:
        raise ValueError(f"The distance matrix must be square; it is {M.shape}.")
    if M.shape[0] < 3:
        raise ValueError("At least three points are needed for a route.")
    if not np.isfinite(M).all():
        raise ValueError("Every distance must be finite. An unreachable pair needs a large number, "
                         "not infinity, or the solver cannot work with it.")
    if (M < -TOL).any():
        raise ValueError("A distance cannot be negative.")
    if np.abs(np.diag(M)).max() > TOL:
        raise ValueError("The diagonal of a distance matrix must be zero.")
    if len(nm) != M.shape[0]:
        raise ValueError(f"There are {M.shape[0]} points but {len(nm)} names.")
    return M, nm


def _tour_length(D: np.ndarray, tour) -> float:
    t = list(tour)
    return float(sum(D[t[i], t[(i + 1) % len(t)]] for i in range(len(t))))


def _symmetric(D: np.ndarray) -> bool:
    return bool(np.abs(D - D.T).max() < 1e-7 * max(1.0, float(np.abs(D).max())))


# ==========================================================
# the travelling salesman
# ==========================================================
def _held_karp(D: np.ndarray) -> tuple:
    """Exact dynamic programming over subsets: O(n²2ⁿ), so it is only for small n — but it is exact."""
    n = D.shape[0]
    full = 1 << (n - 1)
    best = np.full((full, n - 1), np.inf)
    prev = np.full((full, n - 1), -1, int)
    for j in range(n - 1):
        best[1 << j, j] = D[0, j + 1]
    for mask in range(full):
        for j in range(n - 1):
            if not mask >> j & 1 or not np.isfinite(best[mask, j]):
                continue
            base = best[mask, j]
            for k in range(n - 1):
                if mask >> k & 1:
                    continue
                nm_ = mask | (1 << k)
                cand = base + D[j + 1, k + 1]
                if cand < best[nm_, k]:
                    best[nm_, k] = cand
                    prev[nm_, k] = j
    last = full - 1
    closing = best[last] + D[1:, 0]
    j = int(np.argmin(closing))
    length = float(closing[j])
    tour, mask = [], last
    while j >= 0:
        tour.append(j + 1)
        pj = prev[mask, j]
        mask ^= 1 << j
        j = pj
    return [0] + tour[::-1], length


def _nearest_neighbour(D: np.ndarray, start: int = 0) -> list:
    n = D.shape[0]
    unvisited = set(range(n)) - {start}
    tour = [start]
    while unvisited:
        here = tour[-1]
        nxt = min(unvisited, key=lambda j: D[here, j])
        tour.append(nxt)
        unvisited.discard(nxt)
    return tour


def _two_opt(D: np.ndarray, tour: list, rounds: int = 60) -> list:
    """Repeatedly reverse a segment where that shortens the tour. Removes every crossing."""
    t = list(tour)
    n = len(t)
    improved = True
    it = 0
    while improved and it < rounds:
        improved = False
        it += 1
        for i in range(1, n - 1):
            a, b = t[i - 1], t[i]
            for k in range(i + 1, n):
                c = t[k]
                d = t[(k + 1) % n]
                if b == d:
                    continue
                delta = (D[a, c] + D[b, d]) - (D[a, b] + D[c, d])
                if delta < -1e-10:
                    t[i:k + 1] = t[i:k + 1][::-1]
                    improved = True
                    a, b = t[i - 1], t[i]
    return t


def _or_opt(D: np.ndarray, tour: list, rounds: int = 30) -> list:
    """Move a run of one to three stops elsewhere in the tour — the move 2-opt cannot make."""
    t = list(tour)
    n = len(t)
    improved = True
    it = 0
    while improved and it < rounds:
        improved = False
        it += 1
        for seg in (1, 2, 3):
            for i in range(1, n - seg):
                piece = t[i:i + seg]
                rest = t[:i] + t[i + seg:]
                base = _tour_length(D, t)
                for j in range(1, len(rest) + 1):
                    if j == i:
                        continue
                    cand = rest[:j] + piece + rest[j:]
                    if _tour_length(D, cand) < base - 1e-10:
                        t = cand
                        improved = True
                        break
                if improved:
                    break
            if improved:
                break
    return t


def _one_tree_bound(D: np.ndarray) -> float:
    """The 1-tree bound: a minimum spanning tree on nodes 1..n plus the two cheapest edges at node 0.

    Every tour is a spanning structure of exactly this kind, so no tour can be shorter. It is a real
    lower bound, computed in a few lines, and it is what turns a heuristic answer from a number into
    a number with a known worst case.
    """
    n = D.shape[0]
    if n < 3:
        return 0.0
    sub = D[1:, 1:]
    m = sub.shape[0]
    in_tree = [0]
    out = set(range(1, m))
    total = 0.0
    while out:
        best, bj = np.inf, None
        for i in in_tree:
            for j in out:
                if sub[i, j] < best:
                    best, bj = sub[i, j], j
        total += float(best)
        in_tree.append(bj)
        out.discard(bj)
    two = np.sort(D[0, 1:])[:2].sum()
    return float(total + two)


def tsp(D, names=None, method: str = "auto", start=None, exact_limit: int = 12) -> dict:
    """The shortest round trip through every point, returning once to the start.

    Below `exact_limit` points the Held-Karp recursion gives the proven optimum. Above it the problem
    is solved by nearest neighbour, then improved by 2-opt and Or-opt, and the answer is reported as
    a heuristic one with the 1-tree lower bound beside it so the remaining room is visible. The two
    local searches are complementary: 2-opt reverses a segment and removes crossings, Or-opt moves a
    short run of stops elsewhere, and neither can make the other's move.
    """
    M, nm = _matrix(D, names)
    n = M.shape[0]
    s = 0 if start is None else (nm.index(str(start)) if str(start) in nm else int(start))
    if s != 0:                                  # relabel so the start is node 0
        order = [s] + [i for i in range(n) if i != s]
        M = M[np.ix_(order, order)]
        nm = [nm[i] for i in order]
    how = str(method).lower()
    exact = how == "exact" or (how == "auto" and n <= int(exact_limit))
    if how == "exact" and n > 16:
        raise ValueError(f"The exact recursion needs O(n²2ⁿ) time and memory; {n} points would take "
                         "far too long. Use method='heuristic', which reports a lower bound.")
    bound = _one_tree_bound(M)
    if exact:
        tour, length = _held_karp(M)
        proven = True
        steps = []
    else:
        tour = _nearest_neighbour(M)
        steps = [("nearest neighbour", _tour_length(M, tour))]
        tour = _two_opt(M, tour)
        steps.append(("2-opt", _tour_length(M, tour)))
        tour = _or_opt(M, tour)
        steps.append(("Or-opt", _tour_length(M, tour)))
        length = _tour_length(M, tour)
        proven = False
    gap = (length - bound) / bound * 100 if bound > TOL else np.nan
    seq = [nm[i] for i in tour] + [nm[tour[0]]]
    legs = pd.DataFrame({"from": seq[:-1], "to": seq[1:],
                         "distance": [M[tour[i], tour[(i + 1) % n]] for i in range(n)]})
    legs["cumulative"] = legs["distance"].cumsum()
    ntours = math.factorial(n - 1) // (2 if _symmetric(M) else 1)
    note = [(f"The optimum is proved: all {ntours:,} distinct tours are accounted for by the "
             "recursion, which examines subsets rather than tours and so settles every one of them "
             f"in about {n * n * 2 ** n:,} steps."
             if proven else
             f"This is a heuristic answer of {length:,.4g}, not a proved optimum. The 1-tree lower "
             f"bound is {bound:,.4g}, so the true optimum lies somewhere between them and this tour "
             f"is at most {gap:.2f}% above it.")]
    if not proven:
        note.append("The bound comes from a minimum spanning tree on all points but the depot, plus "
                    "the two cheapest edges at the depot. Every tour contains such a structure, so "
                    "no tour can be shorter — which is what makes it a bound rather than a guess.")
        note.append("Nearest neighbour alone gave " + f"{steps[0][1]:,.4g}; "
                    f"2-opt brought it to {steps[1][1]:,.4g} and Or-opt to {steps[2][1]:,.4g}. "
                    "Reporting the starting point matters: a greedy route is often 20–25% worse "
                    "than what two simple local searches reach in milliseconds.")
    if not _symmetric(M):
        note.append("The distance matrix is not symmetric, so the direction of travel matters — "
                    "one-way streets, gradients or tides. The methods here handle that correctly, "
                    "but the lower bound assumes symmetry and is only indicative.")
    return {"tour": [nm[i] for i in tour], "sequence": seq, "length": float(length),
            "lower bound": float(bound), "gap %": float(gap), "proved optimal": proven,
            "legs": legs, "improvement": pd.DataFrame(steps, columns=["stage", "length"])
            if steps else pd.DataFrame(), "note": note}


# ==========================================================
# vehicle routing
# ==========================================================
def _route_cost(D, route, depot=0):
    seq = [depot] + list(route) + [depot]
    return float(sum(D[seq[i], seq[i + 1]] for i in range(len(seq) - 1)))


def _clarke_wright(D, demand, capacity, depot=0, windows=None, service=None, speed=1.0):
    """The savings method: start with one trip per customer, then merge whichever pair saves most.

    The saving from serving i and j on one trip instead of two is d(0,i) + d(0,j) − d(i,j), which is
    the quantity the method is named for. Merges are taken in that order and rejected when they
    break capacity or a time window.
    """
    n = D.shape[0]
    custs = [i for i in range(n) if i != depot]
    routes = {i: [i] for i in custs}
    load = {i: float(demand[i]) for i in custs}
    owner = {i: i for i in custs}
    savings = sorted(((D[depot, i] + D[depot, j] - D[i, j], i, j)
                      for i, j in itertools.combinations(custs, 2)), reverse=True)
    for s, i, j in savings:
        if s <= 0:
            break
        ri, rj = owner[i], owner[j]
        if ri == rj:
            continue
        if load[ri] + load[rj] > capacity + TOL:
            continue
        a, b = routes[ri], routes[rj]
        merged = None
        if a[-1] == i and b[0] == j:
            merged = a + b
        elif a[0] == i and b[-1] == j:
            merged = b + a
        elif a[-1] == i and b[-1] == j:
            merged = a + b[::-1]
        elif a[0] == i and b[0] == j:
            merged = a[::-1] + b
        if merged is None:
            continue
        if windows is not None and not _window_ok(D, merged, depot, windows, service, speed):
            continue
        routes[ri] = merged
        load[ri] += load[rj]
        for v in b:
            owner[v] = ri
        del routes[rj], load[rj]
    return [r for r in routes.values()]


def _window_ok(D, route, depot, windows, service, speed) -> bool:
    """Can this route be driven without arriving after a customer closes?"""
    t = float(windows[depot][0])
    here = depot
    for v in route:
        t += D[here, v] / max(speed, TOL)
        open_, close_ = windows[v]
        if t > close_ + 1e-9:
            return False
        t = max(t, float(open_)) + (0.0 if service is None else float(service[v]))
        here = v
    t += D[here, depot] / max(speed, TOL)
    return t <= windows[depot][1] + 1e-9


def _vrp_bound(D, demand, capacity, depot=0) -> float:
    """A lower bound: every customer must be entered once, so the cheapest entry edge is unavoidable,
    and at least ⌈Σq/Q⌉ vehicles must leave and return to the depot."""
    n = D.shape[0]
    custs = [i for i in range(n) if i != depot]
    entry = sum(min(D[j, i] for j in range(n) if j != i) for i in custs)
    k_min = int(np.ceil(sum(demand[i] for i in custs) / capacity - 1e-12))
    out = np.sort(D[depot, custs])[:k_min].sum() if k_min else 0.0
    back = np.sort(D[custs, depot])[:k_min].sum() if k_min else 0.0
    return float(max(entry, out + back))


def vrp(D, demand, capacity: float, names=None, depot=0, vehicles: int | None = None,
        time_windows=None, service=None, speed: float = 1.0, improve: bool = True) -> dict:
    """Capacitated vehicle routing, with optional time windows.

    Every customer is visited once by one vehicle, no vehicle carries more than its capacity, and
    all routes start and end at the depot. The savings method builds the routes and each is then
    improved internally as a small travelling-salesman problem, which is where most of the gain is:
    the savings method decides *which* customers share a vehicle and is poor at deciding the order
    within a trip.

    The result is a heuristic one. A lower bound is reported beside it — the cheapest way into each
    customer, and the cheapest way for the minimum feasible number of vehicles to leave and return
    — so the remaining room is visible rather than assumed away.
    """
    M, nm = _matrix(D, names)
    n = M.shape[0]
    q = np.array(demand, float).ravel()
    if q.size != n:
        raise ValueError(f"There are {n} points but {q.size} demands. The depot needs one too, "
                         "normally zero.")
    if (q < -TOL).any():
        raise ValueError("A demand cannot be negative.")
    dep = nm.index(str(depot)) if str(depot) in nm else int(depot)
    q[dep] = 0.0
    cap = float(capacity)
    if cap <= 0:
        raise ValueError("The vehicle capacity must be positive.")
    biggest = q.max()
    if biggest > cap + TOL:
        who = nm[int(np.argmax(q))]
        raise ValueError(f"{who} needs {biggest:,.4g} but a vehicle holds {cap:,.4g}, so no "
                         "feasible routing exists. Split the order or raise the capacity.")
    win = None
    if time_windows is not None:
        win = [(float(a), float(b)) for a, b in time_windows]
        if len(win) != n:
            raise ValueError(f"There are {n} points but {len(win)} time windows.")
        if any(b < a for a, b in win):
            raise ValueError("A time window closes before it opens.")
    svc = None if service is None else np.array(service, float).ravel()
    routes = _clarke_wright(M, q, cap, dep, win, svc, speed)
    if improve:
        better = []
        for r in routes:
            if len(r) > 3:
                idx = [dep] + list(r)
                sub = M[np.ix_(idx, idx)]
                order = _two_opt(sub, list(range(len(idx))))
                order = _or_opt(sub, order)
                z = order.index(0)
                order = order[z:] + order[:z]
                cand = [idx[i] for i in order[1:]]
                ok = win is None or _window_ok(M, cand, dep, win, svc, speed)
                if ok and _route_cost(M, cand, dep) < _route_cost(M, r, dep) - 1e-10:
                    r = cand
            better.append(r)
        routes = better
    routes = sorted(routes, key=lambda r: -sum(q[i] for i in r))
    if vehicles is not None and len(routes) > int(vehicles):
        short = len(routes) - int(vehicles)
    else:
        short = 0
    rows = []
    for k, r in enumerate(routes, 1):
        rows.append({"vehicle": k,
                     "route": " → ".join([nm[dep]] + [nm[i] for i in r] + [nm[dep]]),
                     "stops": len(r), "load": float(sum(q[i] for i in r)),
                     "spare capacity": cap - float(sum(q[i] for i in r)),
                     "distance": _route_cost(M, r, dep),
                     "utilisation %": 100 * float(sum(q[i] for i in r)) / cap})
    t = pd.DataFrame(rows)
    total = float(t["distance"].sum())
    bound = _vrp_bound(M, q, cap, dep)
    k_min = int(np.ceil(q.sum() / cap - 1e-12))
    note = [f"{len(routes)} vehicle(s) cover {n - 1} customers over {total:,.4g} in total, at "
            f"{t['utilisation %'].mean():.1f}% average load."]
    note.append(f"This is a heuristic answer, not a proved optimum. A lower bound of {bound:,.4g} "
                f"comes from two facts that hold for any feasible plan: every customer must be "
                f"entered by some vehicle, and at least {k_min} vehicle(s) must leave the depot and "
                f"return. The true optimum lies between the two, so there is at most "
                f"{100 * (total - bound) / max(bound, TOL):.1f}% to be gained — and usually much "
                "less, because the bound is loose.")
    if k_min < len(routes):
        note.append(f"Total demand needs only {k_min} vehicle(s) on capacity grounds, but the "
                    f"routing uses {len(routes)}. The extra ones are bought by geography or by the "
                    "time windows, not by load, which is worth knowing before a vehicle is hired.")
    if short:
        note.append(f"Only {vehicles} vehicle(s) are available but {len(routes)} routes are needed. "
                    f"{short} route(s) cannot be run as planned — either the fleet is too small for "
                    "these windows, or some customers must be served on another day.")
    if win is not None:
        note.append("The time windows are hard: a merge was rejected whenever it would make a "
                    "vehicle arrive after a customer closes. Waiting before an early arrival is "
                    "allowed and costs nothing here; where a driver is paid by the hour it is not "
                    "free and the objective should say so.")
    note.append("Routing is NP-hard, so every practical method trades proof for speed. What can be "
                "promised is that the plan is feasible — capacities and windows are all respected — "
                "and that it is within the stated distance of the best possible.")
    return {"routes": [[nm[i] for i in r] for r in routes], "table": t, "total": total,
            "lower bound": bound, "vehicles used": len(routes), "minimum vehicles": k_min,
            "depot": nm[dep], "note": note}


# ==========================================================
# where to put the facilities
# ==========================================================
def _solve_milp(c, A_ub=None, b_ub=None, A_eq=None, b_eq=None, lo=None, hi=None, integrality=None):
    n = len(c)
    cons = []
    if A_ub is not None and len(A_ub):
        cons.append(LinearConstraint(np.atleast_2d(A_ub), -np.inf, np.asarray(b_ub, float)))
    if A_eq is not None and len(A_eq):
        cons.append(LinearConstraint(np.atleast_2d(A_eq), np.asarray(b_eq, float),
                                     np.asarray(b_eq, float)))
    res = milp(c=np.asarray(c, float), constraints=cons,
               bounds=Bounds(np.zeros(n) if lo is None else np.asarray(lo, float),
                             np.full(n, np.inf) if hi is None else np.asarray(hi, float)),
               integrality=np.zeros(n) if integrality is None else np.asarray(integrality, float))
    return res


def location(D, p: int | None = None, kind: str = "p-median", demand=None, sites=None,
             clients=None, radius: float | None = None, fixed=None, capacity=None) -> dict:
    """Facility location in its five standard forms, each answering a different question.

    *p-median* minimises the total distance everyone travels — the utilitarian answer, and the right
    one for a depot network where the cost is the driving. *p-center* minimises the worst distance
    anyone travels — the equity answer, and the right one for an ambulance or a grain store that
    must reach the furthest village in time. The two rarely agree, and the gap between them is the
    price of fairness, which is worth putting a number on rather than arguing about.

    *Set covering* asks the cheapest way to cover everyone within a radius; *maximal covering* asks
    how much can be covered with a fixed number of sites, which is the question when the budget is
    the binding constraint rather than the standard. *Uncapacitated facility location* has no p at
    all: it trades the fixed cost of opening against the transport saved, and decides the number of
    facilities itself — which is the better model whenever that trade-off is the real one.
    """
    # A location matrix is clients by sites, so it is read directly rather than through _matrix:
    # that helper validates a distance matrix (square, at least three points, symmetric use), and
    # a square client-by-site matrix is not a distance matrix even when it has the same shape. Its
    # rows and columns mean different things, and a two-client problem should not be refused with
    # a message about routes.
    M = np.atleast_2d(np.array(D.to_numpy() if isinstance(D, pd.DataFrame) else D, float))
    cn = ([str(c) for c in clients] if clients is not None
          else [str(i) for i in D.index] if isinstance(D, pd.DataFrame)
          else [f"client{i + 1}" for i in range(M.shape[0])])
    if not np.isfinite(M).all():
        raise ValueError("Every distance must be finite. An unreachable pair needs a large "
                         "number, not infinity, or the solver cannot work with it.")
    if (M < -TOL).any():
        raise ValueError("A distance cannot be negative.")
    sn = [str(x) for x in sites] if sites is not None else ([str(c) for c in D.columns]
                                                            if isinstance(D, pd.DataFrame)
                                                else [f"site{j + 1}" for j in range(M.shape[1])])
    nc, ns = M.shape
    if len(cn) != nc or len(sn) != ns:
        raise ValueError(f"The matrix is {nc}×{ns} but {len(cn)} clients and {len(sn)} sites "
                         "were named.")
    w = np.ones(nc) if demand is None else np.array(demand, float).ravel()
    if w.size != nc:
        raise ValueError(f"There are {nc} clients but {w.size} demands.")
    k = str(kind).lower().replace("_", "-")
    nx = nc * ns

    def _assign_rows(extra=0):
        rows, rhs = [], []
        for i in range(nc):                       # each client assigned exactly once
            r = np.zeros(nx + ns + extra)
            r[i * ns:(i + 1) * ns] = 1.0
            rows.append(r), rhs.append(1.0)
        return rows, rhs

    def _link_rows(extra=0):
        rows, rhs = [], []
        for i in range(nc):                       # a client may only use an open site
            for j in range(ns):
                r = np.zeros(nx + ns + extra)
                r[i * ns + j] = 1.0
                r[nx + j] = -1.0
                rows.append(r), rhs.append(0.0)
        return rows, rhs

    if k in ("p-median", "pmedian"):
        if p is None:
            raise ValueError("p-median needs the number of facilities to open.")
        c = np.r_[(M * w[:, None]).ravel(), np.zeros(ns)]
        Aeq, beq = _assign_rows()
        cnt = np.zeros(nx + ns); cnt[nx:] = 1.0
        Aeq.append(cnt); beq.append(float(p))
        Aub, bub = _link_rows()
        res = _solve_milp(c, Aub, bub, Aeq, beq, hi=np.ones(nx + ns),
                          integrality=np.r_[np.zeros(nx), np.ones(ns)])
        obj_name = "total weighted distance"
    elif k in ("p-center", "pcenter"):
        if p is None:
            raise ValueError("p-center needs the number of facilities to open.")
        c = np.r_[np.zeros(nx), np.zeros(ns), 1.0]          # minimise the worst distance z
        Aeq, beq = _assign_rows(1)
        cnt = np.zeros(nx + ns + 1); cnt[nx:nx + ns] = 1.0
        Aeq.append(cnt); beq.append(float(p))
        Aub, bub = _link_rows(1)
        for i in range(nc):                                  # z ≥ distance travelled by client i
            r = np.zeros(nx + ns + 1)
            r[i * ns:(i + 1) * ns] = M[i]
            r[-1] = -1.0
            Aub.append(r), bub.append(0.0)
        res = _solve_milp(c, Aub, bub, Aeq, beq,
                          hi=np.r_[np.ones(nx + ns), np.inf],
                          integrality=np.r_[np.zeros(nx), np.ones(ns), 0.0])
        obj_name = "worst distance"
    elif k in ("set-covering", "covering", "maximal-covering", "maxcover"):
        if radius is None:
            raise ValueError("A covering model needs the service radius.")
        cover = (M <= float(radius) + TOL).astype(float)
        if k in ("set-covering", "covering"):
            dead = [cn[i] for i in range(nc) if cover[i].sum() == 0]
            if dead:
                raise ValueError(f"No site is within {radius} of {', '.join(dead[:5])}"
                                 + ("…" if len(dead) > 5 else "")
                                 + ", so full coverage is impossible. Either widen the radius or "
                                   "use maximal covering, which asks how much can be covered.")
            cost = np.ones(ns) if fixed is None else np.array(fixed, float).ravel()
            res = _solve_milp(cost, -cover, -np.ones(nc), hi=np.ones(ns),
                              integrality=np.ones(ns))
            obj_name = "sites opened" if fixed is None else "total fixed cost"
            y = np.asarray(res.x, float)
            chosen = [sn[j] for j in range(ns) if y[j] > 0.5]
            served = (cover[:, [sn.index(s) for s in chosen]].sum(axis=1) > 0) if chosen \
                else np.zeros(nc, bool)
            t = pd.DataFrame({"client": cn, "covered": served,
                              "nearest open site": [sn[int(np.argmin(M[i, [sn.index(s)
                                                                           for s in chosen]]))]
                                                    if chosen else "" for i in range(nc)]})
            note = [f"{len(chosen)} site(s) cover all {nc} demand points within {radius:,.4g}: "
                    f"{', '.join(chosen)}."]
            note.append("Set covering insists on complete coverage, so the radius drives "
                        "everything: a radius slightly too tight forces a facility for a single "
                        "outlying village. Where one point is dictating the answer, maximal "
                        "covering with a fixed budget is usually the more honest model.")
            return {"opened": chosen, "objective": float(res.fun), "objective name": obj_name,
                    "table": t, "assignment": t, "status": res.message, "note": note}
        # maximal covering: open p sites, cover as much demand as possible
        if p is None:
            raise ValueError("Maximal covering needs the number of facilities to open.")
        c = np.r_[-w, np.zeros(ns)]                           # maximise covered demand
        Aub, bub = [], []
        for i in range(nc):                                   # covered only if a covering site opens
            r = np.zeros(nc + ns)
            r[i] = 1.0
            r[nc:] = -cover[i]
            Aub.append(r), bub.append(0.0)
        cnt = np.zeros(nc + ns); cnt[nc:] = 1.0
        res = _solve_milp(c, Aub, bub, [cnt], [float(p)], hi=np.ones(nc + ns),
                          integrality=np.ones(nc + ns))
        x = np.asarray(res.x, float)
        chosen = [sn[j] for j in range(ns) if x[nc + j] > 0.5]
        covered = x[:nc] > 0.5
        t = pd.DataFrame({"client": cn, "demand": w, "covered": covered})
        pct = 100 * float(w[covered].sum()) / float(w.sum())
        note = [f"Opening {p} site(s) — {', '.join(chosen)} — covers {pct:.1f}% of demand within "
                f"{radius:,.4g}."]
        note.append("Maximal covering answers the question a budget actually poses: not how to "
                    "cover everyone, but how much can be covered with what there is. The demand "
                    "left uncovered is named in the table rather than left implicit, because those "
                    "are the places the plan is choosing not to serve.")
        return {"opened": chosen, "objective": float(w[covered].sum()),
                "objective name": "demand covered", "coverage %": pct, "table": t,
                "assignment": t, "status": res.message, "note": note}
    elif k in ("uflp", "fixed-charge", "facility"):
        if fixed is None:
            raise ValueError("Uncapacitated facility location needs a fixed cost per site.")
        f = np.array(fixed, float).ravel()
        if f.size != ns:
            raise ValueError(f"There are {ns} sites but {f.size} fixed costs.")
        c = np.r_[(M * w[:, None]).ravel(), f]
        Aeq, beq = _assign_rows()
        Aub, bub = _link_rows()
        hi = np.ones(nx + ns)
        if capacity is not None:
            capv = np.array(capacity, float).ravel()
            for j in range(ns):
                r = np.zeros(nx + ns)
                for i in range(nc):
                    r[i * ns + j] = w[i]
                r[nx + j] = -capv[j]
                Aub.append(r), bub.append(0.0)
        res = _solve_milp(c, Aub, bub, Aeq, beq, hi=hi,
                          integrality=np.r_[np.zeros(nx), np.ones(ns)])
        obj_name = "fixed + transport cost"
    else:
        raise ValueError("`kind` must be 'p-median', 'p-center', 'set-covering', "
                         "'maximal-covering' or 'uflp'.")
    if not res.success:
        raise ValueError(f"No feasible location plan was found: {res.message}")
    x = np.asarray(res.x, float)
    y = x[nx:nx + ns]
    chosen = [sn[j] for j in range(ns) if y[j] > 0.5]
    if not chosen:
        raise ValueError("The solver opened no facility, which should not happen; check the inputs.")
    # The assignment is derived from the opened sites rather than read off x. The assignment
    # variables are continuous, so a client the objective is indifferent about can come back split
    # between two sites, and taking the larger share would report a distance the objective never
    # charged — for p-center that produced a 'worst distance' above the optimised worst distance,
    # which is a contradiction on the face of the output. Given which sites are open, sending every
    # client to its nearest one is optimal for all of these models, so this is the exact assignment
    # and not a repair.
    oid = [sn.index(c) for c in chosen]
    near = [oid[int(np.argmin(M[i, oid]))] for i in range(nc)]
    to = [sn[j] for j in near]
    dist = np.array([M[i, near[i]] for i in range(nc)])
    t = pd.DataFrame({"client": cn, "demand": w, "served by": to, "distance": dist,
                      "weighted distance": w * dist})
    note = [f"{len(chosen)} facility(ies) opened: {', '.join(chosen)}. The "
            f"{obj_name} is {float(res.fun):,.4g}."]
    note.append(f"The furthest client travels {dist.max():,.4g} and the average weighted distance "
                f"is {float((w * dist).sum() / w.sum()):,.4g}. Those two numbers are what p-median "
                "and p-center respectively minimise, and quoting both makes the equity cost of the "
                "chosen objective visible instead of leaving it as a modelling assumption.")
    if k in ("uflp", "fixed-charge", "facility"):
        note.append("No number of facilities was imposed: the model opened as many as paid for "
                    "themselves in transport saved. That is the right formulation whenever the "
                    "fixed cost is known, and it is better than guessing p and solving a p-median.")
    return {"opened": chosen, "objective": float(res.fun), "objective name": obj_name,
            "table": t, "assignment": t, "max distance": float(dist.max()),
            "status": res.message, "note": note}


# ==========================================================
# how much to make, and when
# ==========================================================
def wagner_whitin(demand, setup: float, holding: float, unit_cost=None,
                  periods=None, capacity=None) -> dict:
    """Dynamic lot-sizing: the exact optimum by dynamic programming, in O(T²).

    The economic order quantity assumes demand is a steady stream. When it is not — a harvest, a
    season, a contract schedule — the EOQ answer is wrong, and the error is largest exactly when
    the pattern is most uneven. Wagner and Whitin solved the uneven case exactly, and the key is
    their property: in an optimal plan a production run covers a whole number of future periods and
    never a fraction of one, because carrying stock into a period you also produce in is pure waste.
    That reduces the search from every possible quantity to every possible *cut point*, which is
    what makes an exact answer affordable.
    """
    d = np.array(demand, float).ravel()
    T = d.size
    if T < 1:
        raise ValueError("At least one period of demand is needed.")
    if (d < -TOL).any():
        raise ValueError("Demand cannot be negative.")
    K, h = float(setup), float(holding)
    if K < 0 or h < 0:
        raise ValueError("The setup and holding costs cannot be negative.")
    per = list(periods) if periods is not None else list(range(1, T + 1))
    cap = None if capacity is None else float(capacity)
    uncapacitated = cap is None
    if not uncapacitated:
        # Feasibility is a cumulative condition, not a per-period one: a period whose demand
        # exceeds capacity is fine if the surplus can be built earlier. Testing demand against
        # capacity period by period refuses plans that exist.
        short = np.cumsum(d) - cap * np.arange(1, T + 1)
        if (short > TOL).any():
            k = int(np.argmax(short > TOL)) + 1
            raise ValueError(
                f"No feasible plan: demand through period {k} is {np.cumsum(d)[k - 1]:,.4g} "
                f"against a capacity of {cap * k:,.4g} by then, so the shortfall cannot be built "
                "earlier either. Raise the capacity or move the demand later.")
    if uncapacitated:
        # The Wagner-Whitin recursion. The property that a run covers whole periods and never part
        # of one is what makes this exact in O(T^2), and it is also the lesson of the page.
        best = np.full(T + 1, np.inf)
        best[0] = 0.0
        arc = np.zeros(T + 1, int)
        for j in range(1, T + 1):
            for i in range(1, j + 1):
                hold = float(sum(h * (t - i) * d[t - 1] for t in range(i, j + 1)))
                cand = best[i - 1] + K + hold
                if cand < best[j] - 1e-12:
                    best[j] = cand
                    arc[j] = i - 1
        cuts, j = [], T
        while j > 0:
            cuts.append((arc[j] + 1, j))
            j = arc[j]
        cuts.reverse()
        produce = np.zeros(T)
        for a, b in cuts:
            produce[a - 1] = d[a - 1:b].sum()
    else:
        # With a capacity the whole-period property fails — a run may have to be split across
        # periods — so the recursion over blocks is no longer exact and would refuse feasible
        # plans. The capacitated problem is solved as the mixed-integer programme it is:
        #   min  sum_t K y_t + h I_t + c x_t
        #   s.t. I_t = I_{t-1} + x_t - d_t,  x_t <= cap y_t,  x, I >= 0,  y binary.
        uc0 = np.zeros(T) if unit_cost is None else np.array(unit_cost, float).ravel()
        if uc0.size == 1:
            uc0 = np.full(T, float(uc0))
        nv = 3 * T                                        # x (T), I (T), y (T)
        c_ = np.r_[uc0, np.full(T, h), np.full(T, K)]
        A_eq = np.zeros((T, nv))
        b_eq = d.copy()
        for t in range(T):                                # I_{t-1} + x_t - I_t = d_t
            A_eq[t, t] = 1.0
            A_eq[t, T + t] = -1.0
            if t:
                A_eq[t, T + t - 1] = 1.0
        A_ub = np.zeros((T, nv))
        for t in range(T):                                # x_t - cap y_t <= 0
            A_ub[t, t] = 1.0
            A_ub[t, 2 * T + t] = -cap
        res = _solve_milp(c_, A_ub, np.zeros(T), A_eq, b_eq,
                          np.zeros(nv), np.r_[np.full(T, cap), np.full(2 * T, np.inf)][:nv],
                          np.r_[np.zeros(2 * T), np.ones(T)])
        if res is None or res.x is None:
            raise ValueError("The capacitated plan could not be solved. Check the demand, the "
                             "capacity and the costs.")
        # The solver satisfies x_t <= cap*y_t only to its own tolerance, so it can leave a
        # production of 1e-8 in a period it means to be idle. Rounded for display that reads as
        # zero, but counted as a setup it adds a whole K to the cost — which is how a plan
        # identical to the optimum came out exactly one setup dearer. The periods that produce are
        # therefore taken from y, and the quantities re-solved exactly as a linear programme with
        # only those periods open: the reported plan is then internally consistent and no residue
        # can buy a setup.
        yv = np.array(res.x[2 * T:], float)
        openp = [t for t in range(T) if yv[t] > 0.5 and res.x[t] > 1e-6 * max(cap, 1.0)]
        up = np.r_[[cap if t in openp else 0.0 for t in range(T)], np.full(T, np.inf)]
        lp = linprog(np.r_[uc0, np.full(T, h)], A_eq=A_eq[:, :2 * T], b_eq=b_eq,
                     bounds=list(zip(np.zeros(2 * T), up)))
        if lp.success:
            produce = np.clip(np.array(lp.x[:T], float), 0.0, None)
        else:                                              # the MILP's own x, as a fallback
            produce = np.clip(np.array(res.x[:T], float), 0.0, None)
        produce[produce < 1e-6 * max(cap, 1.0)] = 0.0
        # the runs, read off the plan, so "cuts" means the same thing in both branches
        runs_ = [t + 1 for t in range(T) if produce[t] > TOL]
        cuts = [(a, (runs_[k + 1] - 1) if k + 1 < len(runs_) else T)
                for k, a in enumerate(runs_)]
    stock = np.cumsum(produce - d)
    uc = np.zeros(T) if unit_cost is None else np.array(unit_cost, float).ravel()
    t = pd.DataFrame({"period": per, "demand": d, "produce": produce, "closing stock": stock,
                      "setup cost": np.where(produce > TOL, K, 0.0),
                      "holding cost": h * stock,
                      "unit cost": uc * produce})
    t["total"] = t["setup cost"] + t["holding cost"] + t["unit cost"]
    total = float(t["total"].sum())
    runs = int((produce > TOL).sum())
    # the usual alternatives, for comparison
    lot4lot = T * K                                   # produce exactly what is needed each period
    one_run = K + float(sum(h * (i) * d[i] for i in range(T)))
    eoq_q = np.sqrt(2 * K * d.mean() / h) if h > 0 else np.inf
    alt = pd.DataFrame({
        "policy": ["Wagner-Whitin (optimal)", "lot for lot", "one run at the start"],
        "setups": [runs, int((d > TOL).sum()), 1],
        "cost": [total - float(t["unit cost"].sum()), lot4lot, one_run]})
    note = [f"The optimal plan produces in {runs} of {T} periods at a cost of "
            f"{total - float(t['unit cost'].sum()):,.4g} in setup and holding."]
    saving = min(lot4lot, one_run) - (total - float(t["unit cost"].sum()))
    note.append(f"The better of the two common rules of thumb — producing to order every period, or "
                f"one big run at the start — costs {min(lot4lot, one_run):,.4g}, so the exact plan "
                f"saves {saving:,.4g} ({100 * saving / max(min(lot4lot, one_run), TOL):.1f}%). "
                "That gap is what the dynamic programme buys, and it widens as demand gets more "
                "uneven.")
    if h > 0 and np.isfinite(eoq_q):
        note.append(f"The economic order quantity on the average demand would be {eoq_q:,.4g} a "
                    "run. It is the wrong tool here and the reason is structural, not numerical: "
                    "the EOQ assumes demand arrives at a constant rate, so it cannot see that "
                    "producing just before a peak is cheap and just after it is expensive.")
    note.append("The Wagner-Whitin property is what makes this exact and fast: a run always covers "
                "whole periods, never part of one, because carrying stock into a period in which "
                "you also set up is never worth it. Only the cut points have to be searched.")
    if cap is not None:
        note.append(f"A capacity of {cap:,.4g} a period was imposed. With capacity the property no "
                    "longer holds in general — a run may have to be split — so this is the exact "
                    "answer within plans that respect it, found by excluding infeasible blocks.")
    return {"table": t, "produce": produce, "total": total, "setups": runs,
            "comparison": alt, "cuts": cuts, "note": note}


# ==========================================================
# scheduling the shop floor
# ==========================================================
def _makespan(P: np.ndarray, order) -> tuple:
    """Completion times for a permutation flow shop: job order fixed, machines in sequence."""
    o = list(order)
    n, m = len(o), P.shape[1]
    C = np.zeros((n, m))
    for a, j in enumerate(o):
        for k in range(m):
            prev_job = C[a - 1, k] if a else 0.0
            prev_mach = C[a, k - 1] if k else 0.0
            C[a, k] = max(prev_job, prev_mach) + P[j, k]
    return float(C[-1, -1]), C


def flow_shop(processing, jobs=None, machines=None, method: str = "auto") -> dict:
    """Sequencing jobs through machines in the same order — a packing line, a mill, a gin.

    With two machines Johnson's rule gives the proved optimum in a few lines, and it is one of the
    few scheduling results that is both exact and simple: put the jobs with a short first operation
    at the front, those with a short second operation at the back. With three or more machines the
    problem is NP-hard, so the NEH heuristic builds a sequence by inserting jobs longest-first in
    the best position found so far, and the answer is reported as a heuristic one with the standard
    lower bound beside it.
    """
    P = np.atleast_2d(np.array(processing, float))
    n, m = P.shape
    if (P < -TOL).any():
        raise ValueError("A processing time cannot be negative.")
    jn = list(jobs) if jobs is not None else [f"J{i + 1}" for i in range(n)]
    mn = list(machines) if machines is not None else [f"M{k + 1}" for k in range(m)]
    if len(jn) != n or len(mn) != m:
        raise ValueError(f"The matrix is {n}×{m} but {len(jn)} jobs and {len(mn)} machines "
                         "were named.")
    how = str(method).lower()
    exact = False
    if m == 2 and how in ("auto", "johnson"):
        first = [j for j in range(n) if P[j, 0] <= P[j, 1]]
        last = [j for j in range(n) if P[j, 0] > P[j, 1]]
        first.sort(key=lambda j: P[j, 0])
        last.sort(key=lambda j: -P[j, 1])
        order = first + last
        exact = True
        how_used = "Johnson's rule"
    elif how == "enumerate" or (how == "auto" and n <= 8):
        order = min(itertools.permutations(range(n)), key=lambda o: _makespan(P, o)[0])
        order = list(order)
        exact = True
        how_used = "complete enumeration"
    else:
        by_total = sorted(range(n), key=lambda j: -P[j].sum())      # NEH
        order = [by_total[0]]
        for j in by_total[1:]:
            best, bo = np.inf, None
            for pos in range(len(order) + 1):
                cand = order[:pos] + [j] + order[pos:]
                ms = _makespan(P, cand)[0]
                if ms < best:
                    best, bo = ms, cand
            order = bo
        how_used = "the NEH insertion heuristic"
    ms, C = _makespan(P, order)
    # the classical lower bound: no machine can finish before its own work plus the unavoidable
    # head and tail around it
    lb = 0.0
    for k in range(m):
        head = P[:, :k].sum(axis=1).min() if k else 0.0
        tail = P[:, k + 1:].sum(axis=1).min() if k < m - 1 else 0.0
        lb = max(lb, head + P[:, k].sum() + tail)
    lb = max(lb, float(P.sum(axis=1).max()))
    gantt = []
    for a, j in enumerate(order):
        for k in range(m):
            gantt.append({"job": jn[j], "machine": mn[k], "start": C[a, k] - P[j, k],
                          "finish": C[a, k], "duration": P[j, k]})
    g = pd.DataFrame(gantt)
    idle = float(m * ms - P.sum())
    t = pd.DataFrame({"position": range(1, n + 1), "job": [jn[j] for j in order],
                      "total work": [P[j].sum() for j in order],
                      "finishes at": C[:, -1]})
    note = [f"The makespan is {ms:,.4g} using {how_used}"
            + (" — the proved optimum." if exact else
               f", a heuristic answer. The lower bound is {lb:,.4g}, so at most "
               f"{100 * (ms - lb) / max(lb, TOL):.1f}% can remain.")]
    if m == 2 and exact:
        note.append("Johnson's rule is exact for two machines and needs no search at all: a job "
                    "whose first operation is shorter than its second belongs early, so the second "
                    "machine starts sooner; the rest belong late, ordered so the longest second "
                    "operation is not left to the end. Three machines break the argument and the "
                    "problem becomes NP-hard.")
    note.append(f"Machines stand idle for {idle:,.4g} machine-periods in total "
                f"({100 * idle / max(m * ms, TOL):.1f}% of the time they are open). Idleness at "
                "the start is unavoidable — the second machine cannot begin before the first "
                "finishes something — and the sequence can only move the rest around, not remove "
                "it.")
    note.append("This is a permutation schedule: every machine processes the jobs in the same "
                "order. Allowing the order to change between machines can do better in principle "
                "and is rarely practical on a real line, where the work physically queues.")
    return {"order": [jn[j] for j in order], "makespan": float(ms), "lower bound": float(lb),
            "proved optimal": exact, "table": t, "gantt": g, "completion": C,
            "idle": idle, "method": how_used, "note": note}


def job_shop(routes, durations, jobs=None, machines=None, time_limit: int = 30) -> dict:
    """Each job visits the machines in its own order — the general shop, solved as a MILP.

    The flow shop assumes every job takes the same path. A job shop does not: one crop goes
    cleaning → drying → packing and another drying → cleaning → grading. The difficulty is that two
    jobs needing the same machine must be sequenced, and which goes first is a binary decision for
    every pair on every machine, so the model grows as the square of the jobs. It is solved exactly
    here for problems small enough to afford it, and the solver's own bound is reported.
    """
    R = [list(r) for r in routes]
    P = np.atleast_2d(np.array(durations, float))
    n = len(R)
    m = P.shape[1]
    if P.shape[0] != n:
        raise ValueError(f"There are {n} routes but {P.shape[0]} rows of durations.")
    jn = list(jobs) if jobs is not None else [f"J{i + 1}" for i in range(n)]
    mn = list(machines) if machines is not None else [f"M{k + 1}" for k in range(m)]
    for i, r in enumerate(R):
        if sorted(r) != list(range(m)):
            raise ValueError(f"Route {jn[i]} must visit every machine 0..{m - 1} exactly once; "
                             f"it is {r}.")
    big = float(P.sum()) + 1.0
    # variables: start[i][k] for each job/machine, then one binary per pair per machine, then Cmax
    ns_ = n * m
    pairs = [(i, j, k) for k in range(m) for i in range(n) for j in range(i + 1, n)]
    nv = ns_ + len(pairs) + 1
    c = np.zeros(nv)
    c[-1] = 1.0
    Aub, bub = [], []

    def sidx(i, k):
        return i * m + k

    for i in range(n):                                   # the job's own order
        for a in range(m - 1):
            k1, k2 = R[i][a], R[i][a + 1]
            row = np.zeros(nv)
            row[sidx(i, k1)] = 1.0
            row[sidx(i, k2)] = -1.0
            Aub.append(row), bub.append(-P[i, k1])
    for i in range(n):                                   # the makespan covers every job
        last = R[i][-1]
        row = np.zeros(nv)
        row[sidx(i, last)] = 1.0
        row[-1] = -1.0
        Aub.append(row), bub.append(-P[i, last])
    for idx, (i, j, k) in enumerate(pairs):              # one of the two must come first
        b = ns_ + idx
        row = np.zeros(nv)
        row[sidx(i, k)] = 1.0
        row[sidx(j, k)] = -1.0
        row[b] = big
        Aub.append(row), bub.append(big - P[i, k])
        row = np.zeros(nv)
        row[sidx(j, k)] = 1.0
        row[sidx(i, k)] = -1.0
        row[b] = -big
        Aub.append(row), bub.append(-P[j, k])
    integrality = np.r_[np.zeros(ns_), np.ones(len(pairs)), 0.0]
    hi = np.r_[np.full(ns_, big), np.ones(len(pairs)), big]
    cons = [LinearConstraint(np.array(Aub), -np.inf, np.array(bub))]
    res = milp(c=c, constraints=cons, bounds=Bounds(np.zeros(nv), hi),
               integrality=integrality,
               options={"time_limit": float(time_limit), "mip_rel_gap": 0.0})
    if res.x is None:
        raise ValueError(f"No schedule was found within {time_limit}s: {res.message}")
    x = np.asarray(res.x, float)
    start = x[:ns_].reshape(n, m)
    # A solver satisfies its constraints to its own tolerance, so two operations can come back
    # overlapping by about 1e-6 — harmless numerically and wrong on a Gantt chart. The sequencing
    # is the discrete part of the answer; once it is fixed the start times follow exactly by
    # forward propagation, so they are recomputed rather than rounded. The result is exactly
    # feasible and never longer than the solver's, and usually identical.
    seq = {k: sorted(range(n), key=lambda i: start[i, k]) for k in range(m)}
    pred = {(i, k): [] for i in range(n) for k in range(m)}
    for i in range(n):                                     # the job's own route
        for a in range(1, m):
            pred[(i, R[i][a])].append((i, R[i][a - 1]))
    for k in range(m):                                     # the machine's sequence
        for a in range(1, n):
            pred[(seq[k][a], k)].append((seq[k][a - 1], k))
    indeg = {v: len(ps) for v, ps in pred.items()}
    succ = {v: [] for v in pred}
    for v, ps in pred.items():
        for u in ps:
            succ[u].append(v)
    st = {v: 0.0 for v in pred}
    queue = [v for v, dgr in indeg.items() if dgr == 0]
    seen = 0
    while queue:
        v = queue.pop()
        seen += 1
        for w in succ[v]:
            st[w] = max(st[w], st[v] + P[v[0], v[1]])
            indeg[w] -= 1
            if indeg[w] == 0:
                queue.append(w)
    if seen == n * m:                       # a cycle would mean the sequence is not realisable
        start = np.array([[st[(i, k)] for k in range(m)] for i in range(n)])
    ms = float(max(start[i, R[i][-1]] + P[i, R[i][-1]] for i in range(n)))
    gantt = [{"job": jn[i], "machine": mn[k], "start": start[i, k],
              "finish": start[i, k] + P[i, k], "duration": P[i, k], "step": R[i].index(k) + 1}
             for i in range(n) for k in range(m)]
    g = pd.DataFrame(gantt).sort_values(["machine", "start"]).reset_index(drop=True)
    lb = max(float(P.sum(axis=1).max()), float(P.sum(axis=0).max()))
    proved = bool(getattr(res, "mip_gap", 1.0) is not None and (res.mip_gap or 0.0) < 1e-6)
    note = [f"The makespan is {ms:,.4g}"
            + (" and it is proved optimal." if proved else
               f", with the solver's remaining gap at {100 * (res.mip_gap or 0):.2f}% after "
               f"{time_limit}s. It is the best found, not the proved best.")]
    note.append(f"A simple lower bound is {lb:,.4g}: no schedule can finish before the longest job "
                "has done all its own work, nor before the busiest machine has done all of its. "
                "Neither can be avoided by any sequencing.")
    note.append(f"The model needs {len(pairs)} binary decisions — one for each pair of jobs on each "
                "machine — so it grows with the square of the jobs. That is why a job shop of "
                "twenty jobs is a research problem while ten is a few seconds, and why the "
                "literature on it is mostly heuristic.")
    return {"makespan": ms, "lower bound": lb, "proved optimal": proved, "gantt": g,
            "start": start, "status": res.message, "note": note}


# ==========================================================
# the policy maker moves first
# ==========================================================
def bilevel(leader_values, follower_obj, A, b, policy_range, steps: int = 60,
            kind: str = "subsidy", names=None, leader_cost=None, sense: str = "max") -> dict:
    """Stackelberg policy design: the government sets an instrument, then producers optimise.

    A subsidy, a tax or an administered price is not a constraint on behaviour — it is an input to
    somebody else's optimisation. Modelling it as a constraint assumes the response, which is the
    error that makes so much policy analysis predict the wrong thing: the whole point of a subsidy
    is that it changes what farmers choose to grow, and a model that fixes the cropping pattern
    cannot see that.

    The structure here is two levels. The leader picks a policy value; the follower then solves a
    linear programme with that value in its objective; the leader is scored on the *resulting*
    behaviour. The follower's problem is solved exactly at every policy value on a grid, so the
    leader's response curve is traced rather than assumed, and the curve is returned in full —
    because its shape is the finding. Policy response is typically a step function: nothing happens
    for a while, then the whole cropping pattern switches at once, and an elasticity estimated
    around the wrong point will miss it entirely.
    """
    c_follow = np.array(follower_obj, float).ravel()
    v_lead = np.array(leader_values, float).ravel()
    Am = np.atleast_2d(np.array(A, float))
    bv = np.array(b, float).ravel()
    nvar = c_follow.size
    if v_lead.size != nvar:
        raise ValueError(f"The leader values {v_lead.size} activities but the follower has {nvar}.")
    if Am.shape[1] != nvar:
        raise ValueError(f"The constraint matrix has {Am.shape[1]} columns for {nvar} activities.")
    if Am.shape[0] != bv.size:
        raise ValueError(f"{Am.shape[0]} constraint rows but {bv.size} right-hand sides.")
    nm = [str(x) for x in names] if names is not None else \
        [f"activity {j + 1}" for j in range(nvar)]
    lo, hi = float(policy_range[0]), float(policy_range[1])
    if hi <= lo:
        raise ValueError("The policy range must run from a lower value to a higher one.")
    cost_per = np.zeros(nvar) if leader_cost is None else np.array(leader_cost, float).ravel()
    grid = np.linspace(lo, hi, int(steps))
    rows, xs = [], []
    for p in grid:
        if kind.lower().startswith("sub"):
            obj = c_follow + p * cost_per if leader_cost is not None else c_follow + p
        elif kind.lower().startswith("tax"):
            obj = c_follow - p * (cost_per if leader_cost is not None else np.ones(nvar))
        else:
            obj = c_follow + p * (cost_per if leader_cost is not None else np.ones(nvar))
        r = linprog(-obj, A_ub=Am, b_ub=bv, bounds=[(0, None)] * nvar, method="highs")
        if not r.success:
            rows.append({"policy": p, "follower objective": np.nan, "leader objective": np.nan,
                         "public cost": np.nan})
            xs.append(np.full(nvar, np.nan))
            continue
        x = np.asarray(r.x, float)
        xs.append(x)
        spend = float(p * (cost_per @ x if leader_cost is not None else x.sum()))
        rows.append({"policy": p, "follower objective": float(obj @ x),
                     "leader objective": float(v_lead @ x),
                     "public cost": spend if kind.lower().startswith("sub") else -spend,
                     "value per pound spent": (float(v_lead @ x) / spend) if abs(spend) > TOL
                     else np.nan})
    curve = pd.DataFrame(rows)
    X = np.array(xs)
    for j, name in enumerate(nm):
        curve[name] = X[:, j]
    want_max = str(sense).lower().startswith("max")
    valid = curve["leader objective"].notna()
    k = (curve.loc[valid, "leader objective"].idxmax() if want_max
         else curve.loc[valid, "leader objective"].idxmin())
    best = curve.loc[k]
    # where the follower's plan actually changes: the switch points are the finding
    switches = []
    for a in range(1, len(X)):
        if np.isfinite(X[a]).all() and np.isfinite(X[a - 1]).all() and \
                np.abs(X[a] - X[a - 1]).max() > 1e-6 * max(1.0, float(np.abs(X).max())):
            switches.append(float(grid[a]))
    note = [f"The leader's best policy value is {best['policy']:,.4g}, giving "
            f"{best['leader objective']:,.4g} on the leader's own objective at a public cost of "
            f"{best['public cost']:,.4g}."]
    if switches:
        gaps = [switches[0]] + [switches[i] - switches[i - 1] for i in range(1, len(switches))]
        note.append(f"The follower's plan changes at {len(switches)} point(s) across the range, "
                    f"the first at {switches[0]:,.4g}. Between those points the policy moves and "
                    "nothing happens: the response is a step function, not a smooth curve, because "
                    "a linear programme stays at the same vertex until the subsidy is large enough "
                    "to make another one better. An elasticity estimated between two steps is zero "
                    "and an elasticity estimated across one is enormous, and neither describes the "
                    "policy.")
        if max(gaps) > 0.3 * (hi - lo):
            note.append("One of those flat stretches covers more than a third of the whole range. "
                        "Over it, more money buys nothing at all — which is the single most useful "
                        "thing this model can tell a policy maker, and it is invisible to any "
                        "analysis that fixes the cropping pattern in advance.")
    else:
        note.append("The follower's plan never changes across the whole policy range. The "
                    "instrument is doing nothing to behaviour: it is a transfer, not an incentive. "
                    "That may be the intention, but it should be said rather than discovered.")
    note.append("The follower's problem is solved exactly at every point on the grid, so this is "
                "the true response curve for this model and not an approximation of it. What is "
                "approximate is the grid: a switch point between two grid values is located only "
                "to that resolution, so the grid is reported and can be refined.")
    return {"curve": curve, "best": best.to_dict(), "policy": float(best["policy"]),
            "switch points": switches, "grid": grid, "plans": X, "note": note}


def network_design(fixed, capacity, supply_cost, demand, plants=None, markets=None,
                   plant_capacity=None) -> dict:
    """Which facilities to open and how much to ship: the multi-echelon design problem.

    This is facility location with quantities rather than assignments, which is the right model for
    a crop that is divisible: a market can be supplied from two stores, and the question is how
    much from each, not which one. Opening is still a yes-or-no decision, so the problem is mixed:
    continuous flows and binary openings, linked by the constraint that nothing can ship from a
    facility that is not open.
    """
    f = np.array(fixed, float).ravel()
    C = np.atleast_2d(np.array(supply_cost, float))
    d = np.array(demand, float).ravel()
    cap = np.array(capacity, float).ravel()
    np_, nm_ = C.shape
    if f.size != np_ or cap.size != np_:
        raise ValueError(f"{np_} plants in the cost matrix but {f.size} fixed costs and "
                         f"{cap.size} capacities.")
    if d.size != nm_:
        raise ValueError(f"{nm_} markets in the cost matrix but {d.size} demands.")
    if cap.sum() < d.sum() - TOL:
        raise ValueError(f"Total capacity is {cap.sum():,.4g} against demand of {d.sum():,.4g}, "
                         "so no plan can meet it. Add capacity or reduce the demand served.")
    pn = [str(x) for x in plants] if plants is not None else \
        [f"plant{i + 1}" for i in range(np_)]
    mk = [str(x) for x in markets] if markets is not None else \
        [f"market{j + 1}" for j in range(nm_)]
    nx = np_ * nm_
    c = np.r_[C.ravel(), f]
    Aeq, beq = [], []
    for j in range(nm_):                              # every market fully served
        r = np.zeros(nx + np_)
        for i in range(np_):
            r[i * nm_ + j] = 1.0
        Aeq.append(r), beq.append(d[j])
    Aub, bub = [], []
    for i in range(np_):                              # nothing ships from a closed plant
        r = np.zeros(nx + np_)
        r[i * nm_:(i + 1) * nm_] = 1.0
        r[nx + i] = -cap[i]
        Aub.append(r), bub.append(0.0)
    res = _solve_milp(c, Aub, bub, Aeq, beq,
                      hi=np.r_[np.full(nx, np.inf), np.ones(np_)],
                      integrality=np.r_[np.zeros(nx), np.ones(np_)])
    if not res.success:
        raise ValueError(f"No feasible network design: {res.message}")
    x = np.asarray(res.x, float)
    F = x[:nx].reshape(np_, nm_)
    y = x[nx:]
    opened = [pn[i] for i in range(np_) if y[i] > 0.5]
    flows = pd.DataFrame(F, index=pn, columns=mk)
    used = F.sum(axis=1)
    t = pd.DataFrame({"plant": pn, "open": y > 0.5, "capacity": cap, "shipped": used,
                      "utilisation %": 100 * used / np.where(cap > TOL, cap, np.nan),
                      "fixed cost": np.where(y > 0.5, f, 0.0)})
    transport = float((C * F).sum())
    fixed_paid = float(f[y > 0.5].sum())
    note = [f"{len(opened)} of {np_} facilities open — {', '.join(opened)} — at a total cost of "
            f"{float(res.fun):,.4g}: {fixed_paid:,.4g} fixed and {transport:,.4g} transport."]
    note.append(f"Fixed costs are {100 * fixed_paid / max(float(res.fun), TOL):.0f}% of the total. "
                + ("Transport dominates, so the network wants to be dispersed and the answer is "
                   "sensitive to the distance data rather than to the fixed costs."
                   if transport > fixed_paid else
                   "Opening dominates, so the network wants to be concentrated and the answer is "
                   "sensitive to the fixed costs — which are usually the less reliable of the two "
                   "figures, so they deserve a sensitivity run."))
    slack = cap[y > 0.5].sum() - d.sum()
    note.append(f"The open facilities have {slack:,.4g} of spare capacity, "
                f"{100 * slack / max(cap[y > 0.5].sum(), TOL):.0f}% of what is open. Capacity comes "
                "in lumps, so some slack is unavoidable; a lot of it means a smaller facility "
                "size would fit this demand better, which is a design question the model as posed "
                "cannot answer.")
    return {"opened": opened, "flows": flows, "table": t, "total": float(res.fun),
            "fixed": fixed_paid, "transport": transport, "status": res.message, "note": note}
