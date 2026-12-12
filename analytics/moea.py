# ==========================================
# Aetheris Research - v2.0.8 multi-objective evolutionary optimisation
# ==========================================
"""NSGA-II and the measurement of a Pareto front.

With one objective an algorithm's answer is a number and its quality is the gap to the optimum.
With several objectives the answer is a *set* — the non-dominated front — and almost everything
that is published about such sets is unmeasured. A picture of a front looks convincing whatever
it is, and a front that is close to the truth in one region and absent from another looks very
much like one that is close everywhere.

So this module is built around measuring the set rather than drawing it:

* **Non-dominated sorting is checked against brute-force dominance**, pair by pair. Deb's fast
  sort is a clever bookkeeping trick, and a bookkeeping trick that is subtly wrong still produces
  a plausible ranking.
* **The benchmark problems have analytic fronts.** ZDT1, ZDT2 and ZDT3 have Pareto fronts that
  can be written down, and DTLZ2's front is the unit sphere. That makes the inverted generational
  distance a measured quantity rather than a comparison against whatever the algorithm itself
  found, which is what it degenerates into when the true front is unknown.
* **Convergence and spread are reported separately**, because they fail separately. A front can
  sit exactly on the truth across a tenth of its range, and the usual summary numbers will not
  say so. IGD catches that and hypervolume partly does; the maximum spread does not catch it at
  all, and is reported anyway because it is what most papers show.

One honest caveat on hypervolume: it depends on the reference point, and moving the reference
point can reverse a comparison between two fronts. The reference used is reported with the number,
and a hypervolume quoted without one cannot be interpreted or reproduced.
"""
from __future__ import annotations

import numpy as np
import pandas as pd  # noqa: F401  (used by nsga2 below)

TOL = 1e-12


# ==========================================================
# dominance
# ==========================================================
def dominates(a, b, tol: float = 1e-12) -> bool:
    """a dominates b if it is no worse on every objective and strictly better on at least one.

    Everything here minimises. A maximisation objective is negated by the caller, deliberately,
    rather than carried as a flag — a sign convention threaded through a sorting routine is a
    reliable source of errors that look like results.
    """
    a = np.asarray(a, float).ravel()
    b = np.asarray(b, float).ravel()
    if a.size != b.size:
        raise ValueError(f"Objective vectors of different lengths: {a.size} and {b.size}.")
    return bool(np.all(a <= b + tol) and np.any(a < b - tol))


def fronts(F, tol: float = 1e-12) -> list:
    """Sort rows into successive non-dominated fronts, by Deb's fast non-dominated sort.

    The first front is the set nothing dominates; the second is what is non-dominated once the
    first is removed, and so on. The bookkeeping — a domination count and a dominated-set per
    member — makes this O(MN²) instead of O(MN³), and it is checked against brute force in the
    test suite because a sort that is subtly wrong still returns a plausible ranking.
    """
    F = np.atleast_2d(np.asarray(F, float))
    n = F.shape[0]
    if n == 0:
        return []
    # The dominance relation is computed as a matrix rather than in a double Python loop. This is
    # the same algorithm — Deb's fast non-dominated sort — with the pairwise comparisons
    # vectorised, and it is what makes the routine usable: NSGA-II calls it once per generation on
    # twice the population, and the loop version spent most of a 250-generation run inside it.
    # The matrix is n x n booleans, so for a very large set it is built in row blocks to keep the
    # memory bounded rather than refusing to run.
    dom = np.zeros((n, n), bool)
    block = max(1, int(4_000_000 // max(n * F.shape[1], 1)))
    for s0 in range(0, n, block):
        s1 = min(s0 + block, n)
        A = F[s0:s1, None, :]
        le = (A <= F[None, :, :] + tol).all(axis=2)
        lt = (A < F[None, :, :] - tol).any(axis=2)
        dom[s0:s1] = le & lt
    count = dom.sum(axis=0)                       # how many dominate each point
    out = []
    assigned = np.zeros(n, bool)
    while True:
        current = np.nonzero((count == 0) & ~assigned)[0]
        if current.size == 0:
            break
        out.append(sorted(int(i) for i in current))
        assigned[current] = True
        count = count - dom[current].sum(axis=0)
        count[current] = 1                        # keep placed points out of later fronts
    return out


def crowding(F) -> np.ndarray:
    """Deb's crowding distance: the perimeter of the box spanned by a point's nearest neighbours.

    The extremes get infinity so they are never discarded, which is what keeps the front from
    shrinking toward its middle over the generations. Each objective is normalised by its own
    range first; without that the objective with the largest numbers decides the whole measure,
    and the front then spreads along one axis and bunches along the others — a failure that looks
    like the problem having a narrow front.
    """
    F = np.atleast_2d(np.asarray(F, float))
    n, m = F.shape
    d = np.zeros(n)
    if n <= 2:
        return np.full(n, np.inf)
    for k in range(m):
        order = np.argsort(F[:, k])
        lo, hi = F[order[0], k], F[order[-1], k]
        d[order[0]] = d[order[-1]] = np.inf
        if hi - lo <= TOL:
            continue
        for a in range(1, n - 1):
            d[order[a]] += (F[order[a + 1], k] - F[order[a - 1], k]) / (hi - lo)
    return d


# ==========================================================
# the benchmark problems, with fronts that can be written down
# ==========================================================
def _zdt1(x):
    x = np.asarray(x, float)
    f1 = x[0]
    g = 1 + 9 * np.sum(x[1:]) / max(x.size - 1, 1)
    return np.array([f1, g * (1 - np.sqrt(f1 / g))])


def _zdt2(x):
    x = np.asarray(x, float)
    f1 = x[0]
    g = 1 + 9 * np.sum(x[1:]) / max(x.size - 1, 1)
    return np.array([f1, g * (1 - (f1 / g) ** 2)])


def _zdt3(x):
    x = np.asarray(x, float)
    f1 = x[0]
    g = 1 + 9 * np.sum(x[1:]) / max(x.size - 1, 1)
    h = 1 - np.sqrt(f1 / g) - (f1 / g) * np.sin(10 * np.pi * f1)
    return np.array([f1, g * h])


def _dtlz2(x, m: int = 3):
    x = np.asarray(x, float)
    k = x.size - m + 1
    g = float(np.sum((x[-k:] - 0.5) ** 2))
    out = np.empty(m)
    for i in range(m):
        v = (1 + g)
        for j in range(m - 1 - i):
            v *= np.cos(x[j] * np.pi / 2)
        if i > 0:
            v *= np.sin(x[m - 1 - i] * np.pi / 2)
        out[i] = v
    return out


_FRONT_CACHE: dict = {}


def true_front(name: str = "zdt1", points: int = 200, m: int = 3) -> np.ndarray:
    """The analytic Pareto front, so the distance to it is a measurement and not a guess.

    Cached, because ZDT3's front is obtained by filtering a dense sample of its curve for the
    parts that are themselves non-dominated, and recomputing that on every call made the IGD floor
    cost a minute for a number that never changes.
    """
    name = str(name).lower()
    key = (name, int(points), int(m))
    if key in _FRONT_CACHE:
        return _FRONT_CACHE[key].copy()
    if points < 2:
        raise ValueError("A front needs at least two points.")
    if name == "zdt1":
        f1 = np.linspace(0, 1, points)
        out = np.column_stack([f1, 1 - np.sqrt(f1)])
        _FRONT_CACHE[key] = out
        return out.copy()
    if name == "zdt2":
        f1 = np.linspace(0, 1, points)
        out = np.column_stack([f1, 1 - f1 ** 2])
        _FRONT_CACHE[key] = out
        return out.copy()
    if name == "zdt3":
        # ZDT3's front is disconnected: only the parts of the curve that are themselves
        # non-dominated belong to it, which is the whole reason the problem is interesting.
        # 4,000 points resolve the five arcs; a denser sample costs quadratic time in the
        # dominance filter for no change to the front.
        f1 = np.linspace(0, 1, 4000)
        f2 = 1 - np.sqrt(f1) - f1 * np.sin(10 * np.pi * f1)
        P = np.column_stack([f1, f2])
        P = P[fronts(P)[0]]
        P = P[np.argsort(P[:, 0])]
        if len(P) > points:
            P = P[np.linspace(0, len(P) - 1, points).round().astype(int)]
        _FRONT_CACHE[key] = P
        return P.copy()
    if name == "dtlz2":
        # the unit sphere in the positive orthant
        g = np.random.default_rng(7).normal(size=(points, m))
        g = np.abs(g) / np.linalg.norm(np.abs(g), axis=1, keepdims=True)
        _FRONT_CACHE[key] = g
        return g.copy()
    raise ValueError("The suite holds 'zdt1', 'zdt2', 'zdt3' and 'dtlz2'.")


MOP = {
    "zdt1": {"fn": _zdt1, "dim": 30, "m": 2, "lo": 0.0, "hi": 1.0,
             "note": "A convex front, and the easy case. Any implementation that cannot reach it "
                     "has a bug rather than a parameter problem."},
    "zdt2": {"fn": _zdt2, "dim": 30, "m": 2, "lo": 0.0, "hi": 1.0,
             "note": "Concave. Worth running because a weighted-sum method cannot reach the "
                     "interior of a concave front at all, however the weights are chosen — which "
                     "is the structural argument for a population method over a scalarisation."},
    "zdt3": {"fn": _zdt3, "dim": 30, "m": 2, "lo": 0.0, "hi": 1.0,
             "note": "Disconnected: the front is five separate arcs. An algorithm can land on "
                     "four of them and look perfectly converged, which is exactly the failure "
                     "that a picture of the front hides and IGD catches."},
    "dtlz2": {"fn": _dtlz2, "dim": 12, "m": 3, "lo": 0.0, "hi": 1.0,
              "note": "Three objectives, with the front on the unit sphere. Included because "
                      "two-objective results do not transfer: crowding distance degrades as the "
                      "number of objectives rises, and three is where it starts to show."},
}


def mop(name: str = "zdt1", dim: int | None = None) -> dict:
    """One multi-objective benchmark, with its analytic front attached."""
    name = str(name).lower()
    if name not in MOP:
        raise ValueError(f"The suite holds {', '.join(sorted(MOP))}.")
    spec = MOP[name]
    d = int(dim) if dim is not None else spec["dim"]
    m = spec["m"]
    if name == "dtlz2" and d < m:
        raise ValueError(f"DTLZ2 needs at least {m} variables for {m} objectives.")
    fn = (lambda x: _dtlz2(x, m)) if name == "dtlz2" else spec["fn"]
    return {"name": name, "fn": fn, "dim": d, "m": m,
            "lo": np.full(d, spec["lo"]), "hi": np.full(d, spec["hi"]),
            "front": true_front(name, 200, m), "note": spec["note"]}


# ==========================================================
# measuring a front
# ==========================================================
def igd(F, reference) -> float:
    """Inverted generational distance: the mean distance from the true front to the nearest
    point of the approximation.

    Inverted is the important word. Measuring from the approximation to the truth rewards an
    algorithm that produces three points sitting exactly on the front and nothing else; measuring
    from the truth to the approximation punishes exactly that, because the parts of the true front
    with nothing near them contribute their full distance. So IGD penalises a gap in coverage,
    which is the failure a picture of the front does not show.
    """
    F = np.atleast_2d(np.asarray(F, float))
    R = np.atleast_2d(np.asarray(reference, float))
    if F.size == 0:
        return np.inf
    if F.shape[1] != R.shape[1]:
        raise ValueError(f"The front has {F.shape[1]} objectives and the reference has "
                         f"{R.shape[1]}.")
    d = np.sqrt(((R[:, None, :] - F[None, :, :]) ** 2).sum(axis=2))
    return float(d.min(axis=1).mean())


def igd_floor(p, pop: int = 100) -> float:
    """The IGD a *perfect* front of `pop` points would score against this problem's reference set.

    This is the number that makes an IGD interpretable, and it is almost never reported. IGD has
    an irreducible floor set by how finely the approximation can sample the true front: with a
    hundred points against a two-hundred-point reference, even a front sitting exactly on the
    truth scores about 0.0036 on ZDT1 rather than zero. So an IGD of 0.004 is converged and an IGD
    of 0.34 is ninety-four times the floor — and the first number is meaningless without the
    second, which is why both are reported here.

    It is computed by evaluating the problem's own analytic front at `pop` evenly spaced points,
    so it is a measurement rather than an estimate.
    """
    name = str(p.get("name", "")).lower()
    m = int(p.get("m", 2))
    ref = np.asarray(p.get("front"), float)
    if ref is None or ref.size == 0:
        return np.nan
    if name in ("zdt1", "zdt2"):
        f1 = np.linspace(0.0, 1.0, int(pop))
        ideal = np.column_stack([f1, 1 - np.sqrt(f1)]) if name == "zdt1" else \
            np.column_stack([f1, 1 - f1 ** 2])
    elif name == "zdt3":
        ideal = true_front("zdt3", int(pop))
    elif name == "dtlz2":
        ideal = true_front("dtlz2", int(pop), m)
    else:
        return np.nan
    return igd(ideal, ref)


def hypervolume(F, reference_point=None) -> dict:
    """The volume dominated by the front, up to a reference point.

    Two objectives are computed exactly by sweeping; three or more are estimated by Monte Carlo,
    with the standard error reported so the estimate is not mistaken for an exact figure.

    The reference point is not a detail. Hypervolume depends on it, and moving it can reverse a
    comparison between two fronts — so it is returned with the number here, and a hypervolume
    quoted in a paper without its reference point cannot be interpreted or reproduced.
    """
    F = np.atleast_2d(np.asarray(F, float))
    if F.size == 0:
        return {"hypervolume": 0.0, "reference point": None, "exact": True,
                "standard error": 0.0}
    keep = fronts(F)[0]
    P = F[keep]
    m = P.shape[1]
    ref = np.asarray(reference_point, float).ravel() if reference_point is not None else \
        P.max(axis=0) + 0.1 * (P.max(axis=0) - P.min(axis=0) + 1.0)
    if ref.size != m:
        raise ValueError(f"The reference point needs {m} coordinates.")
    inside = np.all(P < ref - TOL, axis=1)
    P = P[inside]
    if P.size == 0:
        return {"hypervolume": 0.0, "reference point": ref, "exact": True,
                "standard error": 0.0, "note": [
                    "No point of the front dominates the reference point, so the hypervolume is "
                    "zero. That is a statement about the reference point, not about the front."]}
    if m == 2:
        order = np.argsort(P[:, 0])
        Q = P[order]
        vol = 0.0
        prev_y = ref[1]
        for x, y in Q:
            if y < prev_y:
                vol += (ref[0] - x) * (prev_y - y)
                prev_y = y
        return {"hypervolume": float(vol), "reference point": ref, "exact": True,
                "standard error": 0.0}
    rng = np.random.default_rng(11)
    lo = P.min(axis=0)
    box = float(np.prod(ref - lo))
    N = 200_000
    S = lo + rng.random((N, m)) * (ref - lo)
    hit = np.zeros(N, bool)
    for p in P:
        hit |= np.all(S >= p - TOL, axis=1)
    frac = float(hit.mean())
    se = float(np.sqrt(max(frac * (1 - frac), 0.0) / N) * box)
    return {"hypervolume": frac * box, "reference point": ref, "exact": False,
            "standard error": se,
            "note": [f"Estimated by Monte Carlo over {N:,} points, standard error {se:.4g}. "
                     "Exact hypervolume is exponential in the number of objectives, so past two "
                     "an estimate is the practical choice — and reporting it as exact is a "
                     "mistake that compounds when two fronts are compared on it."]}


def spread(F) -> float:
    """The maximum spread: the diagonal of the box the front occupies, objective by objective.

    Reported because it is what most papers show, and included with the warning that it is nearly
    uninformative on its own: a front consisting of two extreme points and nothing in between has
    the maximum possible spread. It says how wide the front is, not whether there is anything in
    the middle of it.
    """
    F = np.atleast_2d(np.asarray(F, float))
    if F.shape[0] < 2:
        return 0.0
    return float(np.sqrt(((F.max(axis=0) - F.min(axis=0)) ** 2).sum()))


# ==========================================================
# NSGA-II
# ==========================================================
def nsga2(p, pop: int = 100, generations: int = 250, crossover: float = 0.9,
          eta_c: float = 20.0, mutation: float | None = None, eta_m: float = 20.0,
          seed: int = 1, track_every: int = 10) -> dict:
    """NSGA-II: rank by front, break ties by crowding, and never lose the best front.

    Three pieces make it work and all three matter. Non-dominated sorting ranks the population
    into fronts. Crowding distance breaks ties within a front so the survivors spread out instead
    of bunching. And the selection is **elitist by construction**: parents and children are pooled
    and the best half of the pool survives, so the first front can never get worse from one
    generation to the next. A version without that pooling loses solutions it had found, and the
    symptom — a front that improves and then degrades — is usually blamed on the parameters.

    Simulated binary crossover and polynomial mutation are used with the standard distribution
    indices. The mutation rate defaults to 1/n, which is the convention and means roughly one
    variable changes per child; a rate chosen by taste either freezes the search or turns it into
    a random walk, and both failures look like the problem being hard.
    """
    lo, hi = np.asarray(p["lo"], float), np.asarray(p["hi"], float)
    n = lo.size
    m = int(p["m"])
    fn = p["fn"]
    if pop < 4 or pop % 2:
        raise ValueError("Use an even population of at least four: the children are made in "
                         "pairs.")
    if not 0 <= crossover <= 1:
        raise ValueError("The crossover probability lies in [0, 1].")
    mut = (1.0 / n) if mutation is None else float(mutation)
    if not 0 <= mut <= 1:
        raise ValueError("The mutation rate is a probability, in [0, 1].")
    rng = np.random.default_rng(seed)
    X = lo + rng.random((pop, n)) * (hi - lo)
    F = np.array([fn(x) for x in X])
    evals = pop
    history = []
    ref = np.asarray(p.get("front"), float) if p.get("front") is not None else None
    for gen in range(int(generations)):
        fr = fronts(F)
        rank = np.empty(pop, int)
        cd = np.zeros(pop)
        for r, f_ in enumerate(fr):
            rank[f_] = r
            cd[f_] = crowding(F[f_])
        # binary tournament on (rank, crowding)
        def pick():
            a, b = rng.integers(0, pop, 2)
            if rank[a] != rank[b]:
                return a if rank[a] < rank[b] else b
            return a if cd[a] > cd[b] else b
        kids = np.empty((pop, n))
        for i in range(0, pop, 2):
            pa, pb = X[pick()].copy(), X[pick()].copy()
            if rng.random() < crossover:
                pa, pb = _sbx(pa, pb, lo, hi, eta_c, rng)
            kids[i] = _poly_mut(pa, lo, hi, mut, eta_m, rng)
            kids[i + 1] = _poly_mut(pb, lo, hi, mut, eta_m, rng)
        Fk = np.array([fn(x) for x in kids])
        evals += pop
        # pool and truncate: this is the elitism, and it is what makes the front monotone
        PX = np.vstack([X, kids])
        PF = np.vstack([F, Fk])
        fr = fronts(PF)
        keep = []
        for f_ in fr:
            if len(keep) + len(f_) <= pop:
                keep.extend(f_)
            else:
                room = pop - len(keep)
                d = crowding(PF[f_])
                keep.extend([f_[i] for i in np.argsort(-d)[:room]])
                break
        X, F = PX[keep], PF[keep]
        if ref is not None and (gen % max(int(track_every), 1) == 0
                                or gen == int(generations) - 1):
            first = F[fronts(F)[0]]
            history.append({"generation": gen + 1, "evaluations": evals,
                            "front size": len(first), "IGD": igd(first, ref),
                            "spread": spread(first)})
    first_idx = fronts(F)[0]
    P = F[first_idx]
    order = np.argsort(P[:, 0])
    P = P[order]
    Xf = X[first_idx][order]
    hv = hypervolume(P)
    out_igd = igd(P, ref) if ref is not None else np.nan
    t = pd.DataFrame(P, columns=[f"f{i + 1}" for i in range(m)])
    note = [f"The first front holds {len(P)} of {pop} solutions after {generations} generations "
            f"and {evals:,} evaluations."]
    floor = igd_floor(p, len(P)) if ref is not None else np.nan
    still = np.nan
    if len(history) >= 2:
        a_, b_ = history[-2]["IGD"], history[-1]["IGD"]
        still = (a_ - b_) / max(abs(a_), TOL)
    if ref is not None:
        note.append(f"IGD against the analytic front is {out_igd:.5f}. It is measured from the "
                    "true front to the approximation, which is the direction that penalises a "
                    "gap in coverage — the failure a picture of the front does not show. Three "
                    "points sitting exactly on the front would score well the other way round "
                    "and badly this way, which is why this way is the one used.")
    if np.isfinite(floor) and floor > 0:
        ratio = out_igd / floor
        note.append(
            f"A front of {len(P)} points sitting exactly on the truth would still score "
            f"{floor:.5f}, because IGD has a floor set by how finely the approximation can sample "
            f"the front. This run is {ratio:.1f}× that floor. "
            + ("That is converged: the remaining distance is the discretisation and not the "
               "search. " if ratio < 2.0 else
               "That is close but not converged; a longer run or a larger population would still "
               "move it. " if ratio < 5.0 else
               "That is not converged, and the front on screen will look perfectly plausible "
               "anyway — which is the whole reason this ratio is reported rather than the IGD "
               "alone."))
    if np.isfinite(still) and still > 0.05:
        note.append(f"IGD fell {still:.1%} over the last tracked interval, so it was still "
                    "dropping steeply when the run stopped. The budget is the binding "
                    "constraint here, not the algorithm — and a front reported at this point is "
                    "an interim result whatever it looks like.")
    elif np.isfinite(still):
        note.append(f"IGD moved only {still:.1%} over the last tracked interval, so the run had "
                    "flattened out. That is evidence of convergence rather than of a good "
                    "answer: a search can flatten on the wrong front, and the ratio to the floor "
                    "is what distinguishes the two.")
    note.append(f"Hypervolume is {hv['hypervolume']:.5f} against the reference point "
                f"{np.round(hv['reference point'], 4).tolist()}"
                + ("" if hv["exact"] else f" (estimated, standard error {hv['standard error']:.4g})")
                + ". Hypervolume depends on that reference point and moving it can reverse a "
                  "comparison between two fronts, so a figure quoted without one cannot be "
                  "reproduced.")
    note.append(f"Maximum spread is {spread(P):.5f}. It is reported because it is what most "
                "papers show, and it is nearly uninformative alone: two extreme points and "
                "nothing between them have the maximum possible spread.")
    if len(P) < pop * 0.5:
        note.append(f"Only {len(P)} of {pop} solutions are non-dominated, so most of the "
                    "population is still behind the front. Either the run is short or the "
                    "problem has a region the search has not reached — the IGD history says "
                    "which.")
    return {"front": P, "x": Xf, "table": t, "igd": out_igd, "igd floor": floor,
            "igd ratio": (out_igd / floor) if (np.isfinite(floor) and floor > 0) else np.nan,
            "still falling": still,
            "hypervolume": hv["hypervolume"], "reference point": hv["reference point"],
            "spread": spread(P), "history": pd.DataFrame(history), "evaluations": evals,
            "population": pop, "generations": int(generations), "note": note}


def _sbx(a, b, lo, hi, eta, rng, per_variable: float = 0.5):
    """Simulated binary crossover, as Deb published it: per variable, with probability one half.

    The per-variable probability is not a detail. Applying the blend to every variable at once
    makes the operator weaker than the published one, because a child then differs from its
    parents in all coordinates by a little rather than in half of them by more — and on a problem
    whose difficulty lies in driving many variables to a common value, the difference shows up as
    convergence that is real but several times too slow. Two variables that are already equal in
    both parents are also left alone, since the blend of two equal numbers is that number and
    pretending otherwise just burns an evaluation.
    """
    c1, c2 = a.copy(), b.copy()
    pick = rng.random(a.size) < per_variable
    diff = np.abs(a - b) > 1e-14
    act = pick & diff
    if not act.any():
        return c1, c2
    u = rng.random(int(act.sum()))
    beta = np.where(u <= 0.5, (2 * u) ** (1 / (eta + 1)),
                    (1 / (2 * (1 - np.clip(u, None, 1 - 1e-12)))) ** (1 / (eta + 1)))
    c1[act] = 0.5 * ((1 + beta) * a[act] + (1 - beta) * b[act])
    c2[act] = 0.5 * ((1 - beta) * a[act] + (1 + beta) * b[act])
    return np.clip(c1, lo, hi), np.clip(c2, lo, hi)


def _poly_mut(x, lo, hi, rate, eta, rng):
    """Polynomial mutation: a bounded perturbation whose shape is set by eta."""
    y = x.copy()
    m = rng.random(x.size) < rate
    if not m.any():
        return y
    u = rng.random(int(m.sum()))
    delta = np.where(u < 0.5, (2 * u) ** (1 / (eta + 1)) - 1,
                     1 - (2 * (1 - u)) ** (1 / (eta + 1)))
    y[m] = np.clip(y[m] + delta * (hi - lo)[m], lo[m], hi[m])
    return y


def multi_run(p, runs: int = 10, pop: int = 100, generations: int = 150, seed: int = 1,
              **kw) -> dict:
    """NSGA-II many times on one problem, reporting the distribution of IGD and hypervolume.

    The same argument as for the single-objective case, and it applies with more force here: a
    picture of one front is the most persuasive and least informative figure in the
    multi-objective literature. What a reader needs is the spread of IGD across runs, because a
    method that lands on the whole front in half its runs and misses an arc in the other half
    produces two quite different pictures from the same code.
    """
    if runs < 2:
        raise ValueError("A distribution needs at least two runs.")
    rows, fs = [], []
    for r in range(int(runs)):
        out = nsga2(p, pop=pop, generations=generations, seed=int(seed) + r, **kw)
        rows.append({"run": r + 1, "IGD": out["igd"], "hypervolume": out["hypervolume"],
                     "spread": out["spread"], "front size": len(out["front"])})
        fs.append(out["front"])
    t = pd.DataFrame(rows)
    summ = pd.DataFrame([{
        "problem": p.get("name"), "runs": int(runs), "population": pop,
        "generations": generations,
        "IGD best": float(t["IGD"].min()), "IGD median": float(t["IGD"].median()),
        "IGD worst": float(t["IGD"].max()), "IGD sd": float(t["IGD"].std(ddof=1)),
        "hypervolume median": float(t["hypervolume"].median()),
        "front size median": float(t["front size"].median())}])
    note = [f"{runs} runs on {p.get('name')}. IGD runs from {t['IGD'].min():.5f} at best to "
            f"{t['IGD'].max():.5f} at worst, with a median of {t['IGD'].median():.5f}."]
    ratio = float(t["IGD"].max() / max(t["IGD"].min(), TOL))
    if ratio > 2:
        note.append(f"The worst run's IGD is {ratio:.1f} times the best run's. A single front "
                    "drawn from this configuration could be either, and the picture would look "
                    "convincing in both cases — which is the argument for reporting the "
                    "distribution rather than a figure.")
    else:
        note.append("The runs agree closely, so a single front is representative here. That is "
                    "worth stating rather than assuming, and it is not usually true.")
    return {"table": t, "summary": summ, "fronts": fs, "note": note}
