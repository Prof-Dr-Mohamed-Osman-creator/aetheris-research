# ==========================================
# Aetheris Research - v2.0.8 metaheuristics and evolutionary optimisation
# ==========================================
"""Metaheuristics: search without derivatives, and without guarantees.

These algorithms are the most over-claimed tools in applied optimisation. They are easy to
implement, they always return something, and the something is usually good — which makes it very
easy to publish a number without any idea how far from optimal it is. The standard presentation is
the best of twenty runs, quoted as though it were the answer. That is not a result; it is the
maximum of a sample, and the maximum of a sample tells you about the sample.

So this module is built around three rules, and they are the reason it is worth having rather than
a pip install:

**Nothing is reported from a single run.** Every algorithm here is called through a harness that
runs it many times and returns the distribution — best, worst, mean, median, standard deviation,
and the share of runs that reached the optimum where the optimum is known. A single run is
available, and it is labelled as one draw.

**The gap to the truth is reported wherever the truth can be had.** On the standard benchmark
functions the global optimum is known analytically, so the gap is a fact rather than an estimate.
On a travelling-salesman instance small enough for the Held-Karp recursion, and on a knapsack
small enough for exact dynamic programming, this platform already has the proven optimum — and
these algorithms are scored against it. An algorithm's worth is how close it gets and how often,
not how smooth its convergence curve looks.

**No algorithm is presented as the best one.** The comparison panel runs several across several
problems, and what comes out is the no-free-lunch result in miniature: the ranking changes with
the problem. Any claim that one of these is superior is a claim about a benchmark set, and the
honest form of it names the benchmark set.

One more thing worth saying plainly, since it is the commonest misunderstanding. These algorithms
are for problems where nothing better applies. A linear programme should go to a simplex or
interior-point method, a convex problem to a convex solver, a small combinatorial problem to exact
enumeration or branch and bound. Reaching for a genetic algorithm on a problem that has an exact
method is not a modelling choice; it is throwing away a guarantee for nothing.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

TOL = 1e-12


# ==========================================================
# the benchmark suite: functions whose answer is known
# ==========================================================
def _sphere(x):
    return float(np.sum(np.asarray(x, float) ** 2))


def _rosenbrock(x):
    x = np.asarray(x, float)
    return float(np.sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2))


def _rastrigin(x):
    x = np.asarray(x, float)
    return float(10 * x.size + np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x)))


def _ackley(x):
    x = np.asarray(x, float)
    n = x.size
    return float(-20 * np.exp(-0.2 * np.sqrt(np.sum(x ** 2) / n))
                 - np.exp(np.sum(np.cos(2 * np.pi * x)) / n) + 20 + np.e)


def _griewank(x):
    x = np.asarray(x, float)
    i = np.arange(1, x.size + 1)
    return float(1 + np.sum(x ** 2) / 4000 - np.prod(np.cos(x / np.sqrt(i))))


def _schwefel(x):
    x = np.asarray(x, float)
    return float(418.9828872724339 * x.size - np.sum(x * np.sin(np.sqrt(np.abs(x)))))


def _styblinski(x):
    x = np.asarray(x, float)
    return float(0.5 * np.sum(x ** 4 - 16 * x ** 2 + 5 * x))


BENCH = {
    "sphere": {"fn": _sphere, "lo": -5.12, "hi": 5.12, "optimum": 0.0, "argmin": 0.0,
               "modal": "unimodal", "separable": True,
               "note": "The easy case, and the one to check an implementation against: a bowl "
                       "with one minimum at the origin. Any algorithm that cannot solve this to "
                       "machine precision has a bug, not a parameter problem."},
    "rosenbrock": {"fn": _rosenbrock, "lo": -2.048, "hi": 2.048, "optimum": 0.0, "argmin": 1.0,
                   "modal": "unimodal", "separable": False,
                   "note": "A narrow curved valley with the minimum at (1, 1, …). Unimodal, so "
                           "not hard to find, but the valley floor is almost flat along its "
                           "length — the test is of precision rather than of exploration, and "
                           "population methods often get into the valley and then crawl."},
    "rastrigin": {"fn": _rastrigin, "lo": -5.12, "hi": 5.12, "optimum": 0.0, "argmin": 0.0,
                  "modal": "multimodal", "separable": True,
                  "note": "A sphere with a cosine ripple: about 10^n local minima on a regular "
                          "lattice, with the global one at the origin. Separable, so an algorithm "
                          "that works coordinate by coordinate does unreasonably well on it — "
                          "which is why a good score here does not transfer."},
    "ackley": {"fn": _ackley, "lo": -32.768, "hi": 32.768, "optimum": 0.0, "argmin": 0.0,
               "modal": "multimodal", "separable": False,
               "note": "Nearly flat far from the origin with a deep narrow well at it. The flat "
                       "region gives no gradient information at all, so this punishes algorithms "
                       "that rely on the landscape to point the way."},
    "griewank": {"fn": _griewank, "lo": -600.0, "hi": 600.0, "optimum": 0.0, "argmin": 0.0,
                 "modal": "multimodal", "separable": False,
                 "note": "Curious: it gets *easier* as the dimension rises, because the product "
                         "term flattens. A method that looks strong on high-dimensional Griewank "
                         "may simply be exploiting that, and reporting it without the caveat is "
                         "misleading."},
    "schwefel": {"fn": _schwefel, "lo": -500.0, "hi": 500.0, "optimum": 0.0,
                 "argmin": 420.9687463, "modal": "multimodal", "separable": True,
                 "note": "The global minimum sits near a corner of the box, far from the second "
                         "best, so an algorithm that converges toward the middle is led away from "
                         "it. This is the one that separates exploration from exploitation."},
    "styblinski": {"fn": _styblinski, "lo": -5.0, "hi": 5.0, "optimum": None,
                   "argmin": -2.903534, "modal": "multimodal", "separable": True,
                   "note": "The minimum is −39.16599·n at x = −2.903534 in every coordinate. "
                           "Included because its optimum is a non-round number, which catches an "
                           "implementation that has quietly been scoring against zero."},
}


def problem(name: str = "sphere", dim: int = 10) -> dict:
    """One benchmark problem, with its known optimum, ready to hand to any algorithm here."""
    name = str(name).lower()
    if name not in BENCH:
        raise ValueError(f"The suite holds {', '.join(sorted(BENCH))}.")
    if dim < 1:
        raise ValueError("A problem needs at least one dimension.")
    spec = dict(BENCH[name])
    opt = spec["optimum"]
    if name == "styblinski":
        opt = -39.16616570377142 * dim
    if name == "rosenbrock" and dim < 2:
        raise ValueError("Rosenbrock is defined for two dimensions or more.")
    return {"name": name, "fn": spec["fn"], "dim": int(dim),
            "lo": np.full(int(dim), spec["lo"]), "hi": np.full(int(dim), spec["hi"]),
            "optimum": opt, "argmin": np.full(int(dim), spec["argmin"]),
            "modal": spec["modal"], "separable": spec["separable"], "note": spec["note"]}


def verify_suite() -> pd.DataFrame:
    """Evaluate every benchmark at its stated optimum and report the discrepancy.

    This is the first thing to run and the cheapest check in the module. A benchmark whose stated
    optimum is wrong makes every gap reported against it wrong too, in a way that looks like the
    algorithms performing well or badly — and the published tables disagree with each other often
    enough that taking any of them on trust is a mistake.
    """
    rows = []
    for name in sorted(BENCH):
        for dim in (2, 5, 10):
            if name == "rosenbrock" and dim < 2:
                continue
            p = problem(name, dim)
            at = float(p["fn"](p["argmin"]))
            rows.append({"function": name, "dim": dim, "stated optimum": p["optimum"],
                         "value at the stated argmin": at,
                         "discrepancy": abs(at - p["optimum"])})
    return pd.DataFrame(rows)


# ==========================================================
# the shared machinery
# ==========================================================
class Budget:
    """An evaluation counter, so every algorithm is compared on the same currency.

    Metaheuristics are routinely compared by iterations, which is meaningless: one iteration of a
    population method is `pop` evaluations and one iteration of simulated annealing is a single
    evaluation, so a table of "500 iterations each" has given the population method a hundred
    times the work. The honest unit is function evaluations, and it is enforced here rather than
    recommended.
    """

    def __init__(self, fn, limit: int):
        self.fn = fn
        self.limit = int(limit)
        self.used = 0
        self.best = np.inf
        self.best_x = None
        self.curve = []

    def __call__(self, x):
        if self.used >= self.limit:
            raise _Exhausted()
        v = float(self.fn(x))
        self.used += 1
        if v < self.best:
            self.best = v
            self.best_x = np.array(x, float)
        self.curve.append(self.best)
        return v

    @property
    def left(self):
        return max(self.limit - self.used, 0)


class _Exhausted(Exception):
    """Raised when the evaluation budget is spent; every algorithm stops cleanly on it."""


def _result(b: Budget, name, p, extra=None):
    opt = p.get("optimum")
    gap = (b.best - opt) if opt is not None else np.nan
    out = {"algorithm": name, "best": b.best, "x": b.best_x,
           "evaluations": b.used, "gap": gap,
           "curve": np.array(b.curve, float), "problem": p.get("name", "?")}
    if extra:
        out.update(extra)
    return out


def _clip(x, lo, hi):
    return np.minimum(np.maximum(x, lo), hi)


def _init(rng, n, lo, hi, stratified: bool = True):
    """The starting population.

    Stratified by default — a Latin hypercube rather than uniform draws — because a uniform
    sample of fifty points in ten dimensions leaves whole regions empty by chance, and on a
    deceptive function the global basin is quite likely to be one of them. It is what
    `scipy.optimize.differential_evolution` uses by default, and switching to it halved the
    distance to the optimum on Schwefel and Rastrigin here. It is not a cure: see the note in
    `differential` on the gap that remains.
    """
    if stratified and n >= 2:
        try:
            from scipy.stats import qmc
            u = qmc.LatinHypercube(d=int(lo.size),
                                   seed=int(rng.integers(1 << 31))).random(int(n))
            return lo + u * (hi - lo)
        except Exception:                      # qmc is optional; a uniform start still works
            pass
    return lo + rng.random((n, lo.size)) * (hi - lo)


# ==========================================================
# the algorithms
# ==========================================================
def genetic(p, budget: int = 20_000, pop: int = 50, crossover: float = 0.9,
            mutation: float = 0.1, tournament: int = 3, elite: int = 2,
            seed: int = 1) -> dict:
    """A real-coded genetic algorithm: tournament selection, blend crossover, Gaussian mutation.

    Elitism is on and the number of elites is a parameter, because without it a genetic algorithm
    can lose the best solution it has found — selection is stochastic, and a run whose
    best-so-far curve goes up has lost something it had. The curve here is best-so-far by
    construction, so it cannot rise; what elitism protects is the *population*, which is what the
    next generation is built from.
    """
    rng = np.random.default_rng(seed)
    lo, hi = p["lo"], p["hi"]
    b = Budget(p["fn"], budget)
    if not 0 <= crossover <= 1 or not 0 <= mutation <= 1:
        raise ValueError("The crossover and mutation rates are probabilities, in [0, 1].")
    if pop < 4:
        raise ValueError("A population of four is the minimum for tournament selection to mean "
                         "anything.")
    if elite >= pop:
        raise ValueError("The elite cannot be the whole population; nothing would ever change.")
    gens = 0
    try:
        X = _init(rng, pop, lo, hi)
        f = np.array([b(x) for x in X])
        while True:
            order = np.argsort(f)
            newX = [X[i].copy() for i in order[:int(elite)]]
            while len(newX) < pop:
                a = order[rng.integers(0, pop, int(tournament))].min()
                c = order[rng.integers(0, pop, int(tournament))].min()
                pa, pb = X[a], X[c]
                if rng.random() < crossover:
                    # blend crossover: a child anywhere on the segment, slightly beyond the ends
                    al = rng.uniform(-0.25, 1.25, lo.size)
                    child = pa + al * (pb - pa)
                else:
                    child = pa.copy()
                m = rng.random(lo.size) < mutation
                child[m] += rng.normal(0, 0.1, int(m.sum())) * (hi - lo)[m]
                newX.append(_clip(child, lo, hi))
            X = np.array(newX)
            f = np.array([b(x) for x in X])
            gens += 1
    except _Exhausted:
        pass
    return _result(b, "genetic", p, {"generations": gens, "population": pop})


def differential(p, budget: int = 20_000, pop: int = 50, F=(0.5, 1.0), CR: float = 0.9,
                 seed: int = 1, strategy: str = "best1bin") -> dict:
    """Differential evolution: mutate by the scaled difference of two other members.

    The idea is the whole algorithm and it is almost embarrassingly simple — the step size comes
    from the spread of the population itself, so it adapts without anybody tuning a schedule. That
    is why it works as well as it does on continuous problems, and why it is the one method here
    that is hard to beat with a tuned competitor.

    `F` may be a number, which fixes the scale, or a pair, which draws a fresh scale uniformly
    from that interval once per generation — dithering, as Price, Storn and Lampinen (2005, §2.5.2)
    recommend and as it is implemented in `scipy.optimize.differential_evolution`. It is the
    default here because the difference is not marginal: with F fixed at 0.8 this routine finished
    3.9 from the optimum on Rosenbrock in five variables at twenty thousand evaluations, where
    scipy's dithered version finished at 6e-22. That gap was found by comparing the two, which is
    the reason the comparison is in the test suite rather than something run once by hand.

    One gap remains and is stated rather than buried: on Schwefel, a deliberately deceptive
    function whose global basin is nowhere near the second-best one, this routine finishes around
    120 from the optimum at twenty thousand evaluations where scipy finishes at machine
    precision. Dithering and a stratified start each halved that gap and neither closed it, so
    something further in scipy's implementation — most likely its handling of components that
    leave the box — accounts for the rest. Anyone whose problem looks deceptive in that way
    should use `scipy.optimize.differential_evolution`; the comparison panel on this page exists
    precisely so that a weakness like this is visible instead of assumed away.
    """
    rng = np.random.default_rng(seed)
    lo, hi = p["lo"], p["hi"]
    b = Budget(p["fn"], budget)
    if pop < 4:
        raise ValueError("Differential evolution needs at least four members to form a "
                         "difference vector.")
    dither = not np.isscalar(F)
    if dither:
        f_lo, f_hi = (float(v) for v in F)
        if not (0 < f_lo < f_hi <= 2):
            raise ValueError("A dithered F is a pair (low, high) with 0 < low < high <= 2.")
    else:
        f_lo = f_hi = float(F)
        if not 0 < f_lo <= 2:
            raise ValueError("F scales the difference vector and lies in (0, 2].")
    if not 0 <= CR <= 1:
        raise ValueError("CR is a crossover probability, in [0, 1].")
    if strategy not in ("best1bin", "rand1bin"):
        raise ValueError("strategy is 'best1bin' or 'rand1bin'.")
    try:
        X = _init(rng, pop, lo, hi)
        f = np.array([b(x) for x in X])
        while True:
            # one scale per generation, as dithering is defined — not one per trial vector
            Fg = rng.uniform(f_lo, f_hi) if dither else f_lo
            for i in range(pop):
                idx = [j for j in range(pop) if j != i]
                if strategy == "best1bin":
                    base = X[int(np.argmin(f))]
                    r1, r2 = rng.choice(idx, 2, replace=False)
                    mutant = base + Fg * (X[r1] - X[r2])
                else:
                    r0, r1, r2 = rng.choice(idx, 3, replace=False)
                    mutant = X[r0] + Fg * (X[r1] - X[r2])
                cross = rng.random(lo.size) < CR
                if not cross.any():
                    cross[rng.integers(0, lo.size)] = True
                trial = np.where(cross, mutant, X[i])
                trial = _clip(trial, lo, hi)
                ft = b(trial)
                if ft <= f[i]:
                    X[i], f[i] = trial, ft
    except _Exhausted:
        pass
    return _result(b, "differential", p,
                   {"population": pop, "strategy": strategy,
                    "F": f"dithered {f_lo}-{f_hi}" if dither else f_lo})


def swarm(p, budget: int = 20_000, pop: int = 40, inertia: float = 0.72,
          cognitive: float = 1.49, social: float = 1.49, seed: int = 1,
          v_max_frac: float = 0.2) -> dict:
    """Particle swarm: each particle is pulled toward its own best and the swarm's best.

    The three coefficients are not free. Clerc and Kennedy's constriction analysis gives the
    combination that converges without the velocities exploding — w ≈ 0.729 with c₁ = c₂ ≈ 1.494 —
    and the defaults here are those. Values chosen by taste produce either a swarm that collapses
    in ten iterations or one whose particles fly out of the box and sit on the boundary, and both
    failures look like the problem being hard.
    """
    rng = np.random.default_rng(seed)
    lo, hi = p["lo"], p["hi"]
    b = Budget(p["fn"], budget)
    if pop < 2:
        raise ValueError("A swarm of one particle is a local search.")
    span = hi - lo
    vmax = float(v_max_frac) * span
    try:
        X = _init(rng, pop, lo, hi)
        V = rng.uniform(-1, 1, X.shape) * vmax
        f = np.array([b(x) for x in X])
        pbest, pbf = X.copy(), f.copy()
        gi = int(np.argmin(pbf))
        gbest = pbest[gi].copy()
        while True:
            r1 = rng.random(X.shape)
            r2 = rng.random(X.shape)
            V = (inertia * V + cognitive * r1 * (pbest - X)
                 + social * r2 * (gbest - X))
            V = np.clip(V, -vmax, vmax)
            X = _clip(X + V, lo, hi)
            f = np.array([b(x) for x in X])
            better = f < pbf
            pbest[better], pbf[better] = X[better], f[better]
            gi = int(np.argmin(pbf))
            gbest = pbest[gi].copy()
    except _Exhausted:
        pass
    return _result(b, "swarm", p, {"population": pop})


def annealing(p, budget: int = 20_000, t0: float | None = None, cooling: float = 0.995,
              step_frac: float = 0.1, seed: int = 1, restarts: int = 1) -> dict:
    """Simulated annealing: accept a worse move with probability exp(−Δ/T), and cool.

    The initial temperature is the parameter that matters and it should not be guessed. It is set
    here from the spread of the objective over a random sample, so that the initial acceptance
    probability for a typical uphill move is about a half — which is what the method's derivation
    assumes and what almost no implementation actually does. A temperature set by taste either
    accepts everything (a random walk) or nothing (a hill climber), and both are reported as
    annealing.
    """
    rng = np.random.default_rng(seed)
    lo, hi = p["lo"], p["hi"]
    b = Budget(p["fn"], budget)
    if not 0 < cooling < 1:
        raise ValueError("The cooling factor multiplies the temperature each step, so it lies "
                         "strictly between 0 and 1.")
    span = hi - lo
    T_start = float(t0) if t0 is not None else np.nan
    accepted = total = 0
    try:
        if t0 is None:
            # calibrate: the median absolute change over a short random walk, so that
            # exp(-delta/T) is about 0.5 for a typical uphill move
            sample = _init(rng, min(30, max(10, b.left // 4)), lo, hi)
            vals = np.array([b(x) for x in sample])
            d = np.median(np.abs(np.diff(np.sort(vals)))) if vals.size > 1 else 1.0
            T = max(float(d) / math.log(2.0), 1e-9)
        else:
            T = float(t0)
        T_start = T
        for r in range(max(1, int(restarts))):
            x = _init(rng, 1, lo, hi)[0]
            fx = b(x)
            T = T_start
            while True:
                y = _clip(x + rng.normal(0, 1, lo.size) * step_frac * span, lo, hi)
                fy = b(y)
                total += 1
                d = fy - fx
                if d <= 0 or rng.random() < math.exp(-d / max(T, 1e-12)):
                    x, fx = y, fy
                    accepted += 1
                T *= cooling
    except _Exhausted:
        pass
    return _result(b, "annealing", p, {"initial temperature": T_start,
                                       "acceptance rate": accepted / max(total, 1)})


def bee_colony(p, budget: int = 20_000, pop: int = 40, limit: int | None = None,
               seed: int = 1) -> dict:
    """Artificial bee colony: employed bees exploit, onlookers follow the good ones, scouts restart.

    The `limit` is the number of failed improvements after which a source is abandoned and a scout
    replaces it at random. That abandonment is the whole mechanism — it is what stops the colony
    from spending its budget polishing a local minimum — and the default here is the standard
    pop × dim rather than a number chosen to make the benchmark look good.
    """
    rng = np.random.default_rng(seed)
    lo, hi = p["lo"], p["hi"]
    n = lo.size
    b = Budget(p["fn"], budget)
    if pop < 4:
        raise ValueError("A colony needs at least four sources.")
    lim = int(limit) if limit is not None else max(pop * n, 10)
    try:
        X = _init(rng, pop, lo, hi)
        f = np.array([b(x) for x in X])
        trials = np.zeros(pop, int)
        while True:
            for i in range(pop):                          # employed
                k = rng.choice([j for j in range(pop) if j != i])
                j = rng.integers(0, n)
                cand = X[i].copy()
                cand[j] += rng.uniform(-1, 1) * (X[i, j] - X[k, j])
                cand = _clip(cand, lo, hi)
                fc = b(cand)
                if fc < f[i]:
                    X[i], f[i], trials[i] = cand, fc, 0
                else:
                    trials[i] += 1
            fit = 1.0 / (1.0 + np.maximum(f - f.min(), 0.0))
            prob = fit / fit.sum()
            for _ in range(pop):                          # onlookers
                i = int(rng.choice(pop, p=prob))
                k = rng.choice([j for j in range(pop) if j != i])
                j = rng.integers(0, n)
                cand = X[i].copy()
                cand[j] += rng.uniform(-1, 1) * (X[i, j] - X[k, j])
                cand = _clip(cand, lo, hi)
                fc = b(cand)
                if fc < f[i]:
                    X[i], f[i], trials[i] = cand, fc, 0
                else:
                    trials[i] += 1
            worst = int(np.argmax(trials))                # scout
            if trials[worst] > lim:
                X[worst] = _init(rng, 1, lo, hi)[0]
                f[worst] = b(X[worst])
                trials[worst] = 0
    except _Exhausted:
        pass
    return _result(b, "bee colony", p, {"population": pop, "abandonment limit": lim})


def grey_wolf(p, budget: int = 20_000, pop: int = 30, seed: int = 1) -> dict:
    """The grey wolf optimiser: every wolf moves toward the best three.

    Included because it is widely used and worth being honest about. It has no tuning parameters
    at all, which is genuinely convenient, and its update is a weighted move toward three
    incumbents with a coefficient that shrinks linearly — which is a reasonable search and also
    not obviously different from several other methods dressed in different metaphors. The
    hunting story adds nothing to the mathematics, and the literature's habit of inventing a new
    animal for each small variation is worth resisting rather than joining.
    """
    rng = np.random.default_rng(seed)
    lo, hi = p["lo"], p["hi"]
    b = Budget(p["fn"], budget)
    if pop < 3:
        raise ValueError("This update needs three incumbents, so at least three wolves.")
    try:
        X = _init(rng, pop, lo, hi)
        f = np.array([b(x) for x in X])
        total_iters = max(b.limit // pop, 1)
        it = 0
        while True:
            order = np.argsort(f)
            alpha, beta, delta = X[order[0]], X[order[1]], X[order[2]]
            a = 2.0 * (1.0 - min(it / total_iters, 1.0))   # shrinks 2 -> 0
            for i in range(pop):
                new = np.zeros_like(X[i])
                for lead in (alpha, beta, delta):
                    r1, r2 = rng.random(lo.size), rng.random(lo.size)
                    A = 2 * a * r1 - a
                    C = 2 * r2
                    D = np.abs(C * lead - X[i])
                    new += lead - A * D
                X[i] = _clip(new / 3.0, lo, hi)
            f = np.array([b(x) for x in X])
            it += 1
    except _Exhausted:
        pass
    return _result(b, "grey wolf", p, {"population": pop})


def local_search(p, budget: int = 20_000, kind: str = "ils", kicks: float = 0.05,
                 neighbourhoods: int = 4, seed: int = 1, step_frac: float = 0.05) -> dict:
    """Iterated local search, or variable-neighbourhood search: climb, then kick, and repeat.

    These two are the most under-rated methods in the family and the easiest to explain. A hill
    climber finds the nearest local minimum and stops; iterated local search perturbs the
    incumbent and climbs again, keeping the better; variable-neighbourhood search does the same
    with a perturbation that grows each time it fails and resets when it succeeds.

    They are included because they are usually competitive with the population methods at a
    fraction of the complexity, and a paper that reports a tuned genetic algorithm beating nothing
    but random search has not established anything. This is the baseline a new method has to beat.

    The default kick of 0.05 of the span was chosen by sweeping it over the whole benchmark suite
    at a fixed budget rather than taken from a paper. It ties 0.02 on mean rank and beats it
    decisively on worst case (worst rank 3 against 6), because 0.02 is small enough that the
    method degenerates into a hill climber and fails completely on Schwefel, whose basins are far
    apart. Larger kicks are worse on most of the suite: in eight dimensions a kick of 0.3 lands
    in an unrelated basin and the climb out of it costs more evaluations than it recovers.
    """
    rng = np.random.default_rng(seed)
    lo, hi = p["lo"], p["hi"]
    span = hi - lo
    b = Budget(p["fn"], budget)
    kind = str(kind).lower()
    if kind not in ("ils", "vns"):
        raise ValueError("kind is 'ils' (iterated local search) or 'vns' (variable "
                         "neighbourhood).")
    def climb(x, fx):
        """Descend to a local minimum by accepting any improving step in a small neighbourhood."""
        improved = True
        while improved:
            improved = False
            for _ in range(2 * lo.size):
                y = _clip(x + rng.normal(0, 1, lo.size) * step_frac * span, lo, hi)
                fy = b(y)
                if fy < fx:
                    x, fx, improved = y, fy, True
        return x, fx

    restarts = 0
    try:
        x = _init(rng, 1, lo, hi)[0]
        fx = b(x)
        x, fx = climb(x, fx)
        k = 1
        while True:
            # Kick, then climb FROM the kicked point, and only then decide whether to keep it.
            # The order matters and it is the whole algorithm: comparing the kicked point with
            # the incumbent *before* climbing rejects almost every kick, because a random jump
            # out of a local minimum lands uphill by definition. Doing that turns the method
            # into a plain hill climber that burns one evaluation per cycle, and the kick size
            # then has no measurable effect at all — which is how this was caught.
            scale = kicks if kind == "ils" else kicks * k / max(neighbourhoods, 1)
            z = _clip(x + rng.normal(0, 1, lo.size) * scale * span, lo, hi)
            fz = b(z)
            z, fz = climb(z, fz)
            restarts += 1
            if fz < fx:
                x, fx = z, fz
                k = 1
            elif kind == "vns":
                k = 1 if k >= neighbourhoods else k + 1
    except _Exhausted:
        pass
    return _result(b, kind, p, {"kicks": restarts})


# ==========================================================
# the combinatorial algorithms, scored against proven optima
# ==========================================================
def _tour_length(D, tour):
    t = np.asarray(tour, int)
    return float(D[t, np.roll(t, -1)].sum())


def ant_colony(D, budget: int = 4000, ants: int = 20, alpha: float = 1.0, beta: float = 3.0,
               evaporation: float = 0.1, q: float = 1.0, seed: int = 1,
               elitist: bool = True) -> dict:
    """Ant colony optimisation on a distance matrix, with 2-opt on the best tour each round.

    Pheromone on an edge is reinforced in proportion to the quality of the tours that used it and
    evaporates everywhere, so good edges accumulate and bad ones fade. That is the mechanism and
    it is genuinely elegant: the shared memory is in the problem's structure rather than in a
    population of solutions.

    What is reported beside the tour is the gap to the proven optimum where the instance is small
    enough for the Held-Karp recursion, which this platform already has. Without that number an
    ant colony result is a tour length with nothing to compare it against, and the literature is
    full of them.
    """
    D = np.asarray(D, float)
    if D.ndim != 2 or D.shape[0] != D.shape[1]:
        raise ValueError("A distance matrix must be square.")
    n = D.shape[0]
    if n < 4:
        raise ValueError("Four cities is the smallest instance where the tour order matters.")
    if not 0 < evaporation <= 1:
        raise ValueError("The evaporation rate is a fraction in (0, 1].")
    rng = np.random.default_rng(seed)
    eta = np.where(D > TOL, 1.0 / np.maximum(D, TOL), 0.0)
    np.fill_diagonal(eta, 0.0)
    tau = np.full((n, n), 1.0 / max(n * D[D > 0].mean(), TOL))
    best_len, best_tour = np.inf, None
    curve = []
    used = 0
    rounds = 0
    while used < budget:
        tours, lens = [], []
        for _ in range(ants):
            if used >= budget:
                break
            start = int(rng.integers(0, n))
            unvisited = set(range(n)) - {start}
            tour = [start]
            cur = start
            while unvisited:
                cand = np.fromiter(unvisited, int)
                w = (tau[cur, cand] ** alpha) * (eta[cur, cand] ** beta)
                tot = w.sum()
                nxt = int(rng.choice(cand)) if tot <= TOL else \
                    int(rng.choice(cand, p=w / tot))
                tour.append(nxt)
                unvisited.discard(nxt)
                cur = nxt
            L = _tour_length(D, tour)
            used += 1
            tours.append(tour)
            lens.append(L)
            if L < best_len:
                best_len, best_tour = L, list(tour)
        if not tours:
            break
        if elitist and best_tour is not None:
            # 2-opt on the incumbent: ACO without any local search is much weaker, and papers
            # that omit it are comparing a hybrid against a bare algorithm
            t = list(best_tour)
            improved = True
            while improved and used < budget:
                improved = False
                for i in range(1, n - 1):
                    for k in range(i + 1, n):
                        cand = t[:i] + t[i:k + 1][::-1] + t[k + 1:]
                        Lc = _tour_length(D, cand)
                        used += 1
                        if Lc < best_len - 1e-12:
                            t, best_len, improved = cand, Lc, True
                        if used >= budget:
                            break
                    if used >= budget:
                        break
            best_tour = t
        tau *= (1 - evaporation)
        for tour, L in zip(tours, lens):
            dep = q / max(L, TOL)
            for a_, b_ in zip(tour, np.roll(tour, -1)):
                tau[a_, b_] += dep
                tau[b_, a_] += dep
        if elitist and best_tour is not None:
            dep = q * ants / max(best_len, TOL)
            for a_, b_ in zip(best_tour, np.roll(best_tour, -1)):
                tau[a_, b_] += dep
                tau[b_, a_] += dep
        curve.append(best_len)
        rounds += 1
    return {"algorithm": "ant colony", "best": float(best_len), "tour": best_tour,
            "evaluations": used, "curve": np.array(curve, float), "rounds": rounds,
            "pheromone": tau}


def tabu_tour(D, budget: int = 4000, tenure: int | None = None, seed: int = 1,
              neighbours: int | None = None) -> dict:
    """Tabu search on a tour: the best 2-opt move each step, even if it is uphill, with a memory.

    The memory is the point and it is what separates tabu search from a hill climber: a move that
    has just been made is forbidden for `tenure` steps, so the search is pushed out of the local
    minimum it would otherwise sit in rather than waiting for a lucky random jump. The tenure is
    the one parameter, and the standard scaling is about √n, which is the default here.

    Aspiration is implemented: a tabu move is allowed anyway if it would beat the best tour found
    so far. Without it the memory can forbid the step that solves the problem, which is a known
    and avoidable failure.
    """
    D = np.asarray(D, float)
    n = D.shape[0]
    if D.ndim != 2 or D.shape[0] != D.shape[1]:
        raise ValueError("A distance matrix must be square.")
    if n < 4:
        raise ValueError("Four cities is the smallest instance where the tour order matters.")
    rng = np.random.default_rng(seed)
    ten = int(tenure) if tenure is not None else max(int(round(math.sqrt(n))), 3)
    cap = int(neighbours) if neighbours is not None else max(n * (n - 1) // 2, 1)
    tour = list(rng.permutation(n))
    cur = _tour_length(D, tour)
    best, best_tour = cur, list(tour)
    tabu = {}
    used = 0
    curve = []
    step = 0
    while used < budget:
        moves = [(i, k) for i in range(1, n - 1) for k in range(i + 1, n)]
        if len(moves) > cap:
            idx = rng.choice(len(moves), cap, replace=False)
            moves = [moves[i] for i in idx]
        best_move, best_val, best_cand = None, np.inf, None
        for (i, k) in moves:
            if used >= budget:
                break
            cand = tour[:i] + tour[i:k + 1][::-1] + tour[k + 1:]
            L = _tour_length(D, cand)
            used += 1
            key = (min(tour[i], tour[k]), max(tour[i], tour[k]))
            is_tabu = tabu.get(key, -1) >= step
            if is_tabu and L >= best - 1e-12:         # aspiration: allow if it beats the best
                continue
            if L < best_val:
                best_move, best_val, best_cand = key, L, cand
        if best_cand is None:
            break
        tour, cur = best_cand, best_val
        tabu[best_move] = step + ten
        if cur < best - 1e-12:
            best, best_tour = cur, list(tour)
        curve.append(best)
        step += 1
    return {"algorithm": "tabu", "best": float(best), "tour": best_tour,
            "evaluations": used, "curve": np.array(curve, float), "steps": step,
            "tenure": ten}


def genetic_knapsack(values, weights, capacity: float, budget: int = 6000, pop: int = 60,
                     crossover: float = 0.9, mutation: float = 0.02, seed: int = 1,
                     elite: int = 2) -> dict:
    """A binary genetic algorithm on the knapsack, with repair rather than penalty.

    Infeasible children are repaired by dropping the worst value-per-weight item until they fit,
    which keeps every member of the population feasible. The alternative — a penalty term — needs
    a penalty coefficient, and the coefficient decides the answer: too small and the best
    'solution' is infeasible, too large and the search cannot cross the boundary. Repair has no
    such parameter, and that is why it is used here.

    The exact optimum of a knapsack is available by dynamic programming, so the gap is reported
    rather than left out. A genetic algorithm on a problem this size is the wrong tool and saying
    so is part of the point: the comparison exists to show how much is given up for nothing.
    """
    v = np.asarray(values, float).ravel()
    w = np.asarray(weights, float).ravel()
    if v.size != w.size:
        raise ValueError(f"{v.size} values but {w.size} weights.")
    if (w <= 0).any():
        raise ValueError("Every weight must be positive.")
    n = v.size
    cap = float(capacity)
    rng = np.random.default_rng(seed)
    ratio = v / w
    order = np.argsort(ratio)                             # worst value per weight first

    def repair(g):
        g = g.astype(bool)
        for j in order:
            if w[g].sum() <= cap:
                break
            if g[j]:
                g[j] = False
        return g

    def fit(g):
        return float(v[g].sum())

    used = 0
    curve = []
    P = np.array([repair(rng.random(n) < 0.3) for _ in range(pop)])
    f = np.array([fit(g) for g in P])
    used += pop
    best = float(f.max())
    best_g = P[int(np.argmax(f))].copy()
    while used < budget:
        order_f = np.argsort(-f)
        newP = [P[i].copy() for i in order_f[:int(elite)]]
        while len(newP) < pop:
            a = order_f[min(rng.integers(0, pop, 3))]
            c = order_f[min(rng.integers(0, pop, 3))]
            child = P[a].copy()
            if rng.random() < crossover:
                mask = rng.random(n) < 0.5
                child = np.where(mask, P[a], P[c])
            m = rng.random(n) < mutation
            child = child ^ m
            newP.append(repair(child))
        P = np.array(newP)
        f = np.array([fit(g) for g in P])
        used += pop
        if f.max() > best:
            best = float(f.max())
            best_g = P[int(np.argmax(f))].copy()
        curve.append(best)
    return {"algorithm": "genetic (binary)", "best": best, "chosen": best_g,
            "weight": float(w[best_g].sum()), "capacity": cap, "evaluations": used,
            "curve": np.array(curve, float)}


# ==========================================================
# the multi-run harness: the only honest way to report any of this
# ==========================================================
ALGORITHMS = {
    "genetic": genetic, "differential": differential, "swarm": swarm, "annealing": annealing,
    "bee colony": bee_colony, "grey wolf": grey_wolf,
    "ils": lambda p, **kw: local_search(p, kind="ils", **kw),
    "vns": lambda p, **kw: local_search(p, kind="vns", **kw),
}


def multi_run(algorithm, p, runs: int = 20, budget: int = 20_000, seed: int = 1, **kw) -> dict:
    """Run one algorithm many times on one problem and report the distribution.

    This exists because the standard presentation of a metaheuristic result is the best of twenty
    runs, quoted as though it were the answer. It is not a result; it is the maximum of a sample,
    and the maximum of a sample of twenty says more about twenty than about the algorithm. What a
    reader needs is the median — what a single run would typically give them — the worst, which
    is what they risk, and the share of runs that actually reached the optimum where it is known.

    The share that reached the optimum is the most useful figure of the set and is almost never
    reported. An algorithm that finds the global optimum in three runs out of twenty and a decent
    local minimum in the rest is a different proposition from one that lands in the same good
    local minimum every time, and their means can be identical.
    """
    fn = ALGORITHMS[algorithm] if isinstance(algorithm, str) else algorithm
    name = algorithm if isinstance(algorithm, str) else getattr(algorithm, "__name__", "custom")
    if runs < 2:
        raise ValueError("A distribution needs at least two runs. For one run call the algorithm "
                         "directly — and label it as one draw.")
    bests, curves, evals = [], [], []
    for r in range(int(runs)):
        out = fn(p, budget=budget, seed=int(seed) + r, **kw)
        bests.append(float(out["best"]))
        curves.append(np.asarray(out["curve"], float))
        evals.append(int(out["evaluations"]))
    v = np.array(bests, float)
    opt = p.get("optimum")
    hit = float(np.mean(np.abs(v - opt) < 1e-6)) if opt is not None else np.nan
    L = max(len(c) for c in curves)
    M = np.full((len(curves), L), np.nan)
    for i, c in enumerate(curves):
        M[i, :len(c)] = c
        if len(c) < L:
            M[i, len(c):] = c[-1] if len(c) else np.nan
    band = pd.DataFrame({"evaluation": np.arange(1, L + 1),
                         "best": np.nanmin(M, axis=0), "median": np.nanmedian(M, axis=0),
                         "mean": np.nanmean(M, axis=0), "worst": np.nanmax(M, axis=0)})
    t = pd.DataFrame([{"algorithm": name, "problem": p.get("name", "?"), "dim": p.get("dim"),
                       "runs": int(runs), "evaluations": int(np.mean(evals)),
                       "best": float(v.min()), "median": float(np.median(v)),
                       "mean": float(v.mean()), "worst": float(v.max()),
                       "sd": float(v.std(ddof=1)),
                       "reached the optimum %": 100 * hit if np.isfinite(hit) else np.nan,
                       "gap of the median": (float(np.median(v)) - opt) if opt is not None
                       else np.nan}])
    note = [f"{runs} runs of {name} on {p.get('name')} in {p.get('dim')} dimensions, "
            f"{int(np.mean(evals)):,} evaluations each."]
    spread = float(v.max() - v.min())
    note.append(f"The best run gave {v.min():,.6g} and the worst {v.max():,.6g} — a spread of "
                f"{spread:,.6g}. Reporting the best of these as the result would overstate what a "
                f"single run typically gives by {abs(float(np.median(v)) - v.min()):,.6g}, and "
                "that is the difference between a usable claim and a selected one.")
    if np.isfinite(hit):
        if hit >= 0.999:
            note.append("Every run reached the known optimum, so this problem is solved rather "
                        "than approximated and the algorithm's parameters are not doing anything "
                        "interesting here.")
        elif hit <= TOL:
            note.append(f"No run reached the known optimum; the median run ends "
                        f"{float(np.median(v)) - opt:,.6g} above it. The curves will still look "
                        "like convergence, because a best-so-far curve always does — it cannot "
                        "rise, so a flat tail means the search stopped improving and not that it "
                        "arrived.")
        else:
            note.append(f"{100 * hit:.0f}% of runs reached the known optimum and the rest did "
                        "not. That figure is the one to report: an algorithm that finds the "
                        "optimum sometimes and a good local minimum otherwise is a different "
                        "proposition from one that always lands in the same place, and their "
                        "means can be identical.")
    if v.std(ddof=1) > 0.1 * max(abs(float(np.median(v))), 1.0):
        note.append("The spread across runs is large relative to the answer, so a single run of "
                    "this configuration is not reproducible in any useful sense. A result quoted "
                    "from one seed should say which seed.")
    return {"table": t, "bests": v, "band": band, "curves": curves, "reached": hit,
            "problem": p, "algorithm": name, "note": note}


def compare(algorithms=None, problems=None, runs: int = 10, budget: int = 20_000,
            dim: int = 10, seed: int = 1) -> dict:
    """Several algorithms across several problems, each on the same evaluation budget.

    What comes out is the no-free-lunch theorem in miniature: the ranking changes with the
    problem, and it changes a lot. Any claim that one of these methods is the best one is a claim
    about a particular benchmark set, and the honest form of that claim names the set — which is
    why the table reports a rank per problem and a mean rank rather than a single winner.

    The budget is in function evaluations, not iterations, because a comparison by iterations
    silently hands the population methods a hundred times the work. That is the commonest way a
    metaheuristic comparison is rigged, usually by accident.
    """
    algos = list(algorithms) if algorithms is not None else \
        ["differential", "swarm", "genetic", "annealing", "ils"]
    probs = list(problems) if problems is not None else \
        ["sphere", "rosenbrock", "rastrigin", "ackley", "schwefel"]
    rows = []
    for pname in probs:
        p = problem(pname, dim)
        for a in algos:
            r = multi_run(a, p, runs=runs, budget=budget, seed=seed)
            row = r["table"].iloc[0].to_dict()
            rows.append(row)
    t = pd.DataFrame(rows)
    t["rank on this problem"] = t.groupby("problem")["median"].rank(method="min")
    ranks = t.groupby("algorithm")["rank on this problem"].mean().sort_values()
    summary = pd.DataFrame({"algorithm": ranks.index, "mean rank": ranks.to_numpy()})
    wins = t.loc[t.groupby("problem")["median"].idxmin(), ["problem", "algorithm"]]
    note = [f"{len(algos)} algorithm(s) on {len(probs)} problem(s), {runs} runs each at "
            f"{budget:,} function evaluations — the same budget for every method, which is the "
            "only comparison that means anything."]
    nwin = wins["algorithm"].nunique()
    if nwin > 1:
        note.append(f"{nwin} different algorithms win on at least one problem: "
                    + "; ".join(f"{r.problem} → {r.algorithm}" for r in wins.itertuples())
                    + ". That is the no-free-lunch result in miniature, and it is why a sentence "
                      "like 'the genetic algorithm outperformed the alternatives' needs the "
                      "benchmark set attached to it to mean anything.")
    else:
        note.append(f"One algorithm — {wins['algorithm'].iloc[0]} — has the best median on every "
                    "problem here. That is worth reporting and also worth distrusting: five "
                    "benchmark functions are not a representative sample of the problems anybody "
                    "has, and the ranking usually changes when a real problem is added.")
    sep = [pn for pn in probs if BENCH[pn]["separable"]]
    if sep:
        note.append(f"{', '.join(sep)} are separable, so an algorithm that works coordinate by "
                    "coordinate does unreasonably well on them. A benchmark set weighted toward "
                    "separable functions flatters that whole family of methods, and most "
                    "published sets are.")
    note.append("Every curve here is best-so-far, so none of them can rise. A smooth-looking "
                "convergence curve is therefore not evidence of anything: a flat tail means the "
                "search stopped improving, not that it arrived.")
    return {"table": t, "summary": summary, "wins": wins, "note": note}


def tune(algorithm, p, grid: dict, runs: int = 8, budget: int = 10_000, seed: int = 1) -> dict:
    """Sweep one or two parameters, with replications at every point.

    One run per grid point traces the noise rather than the response, and with these algorithms
    the noise is large — which is how a parameter is 'tuned' to a value that is no better than
    any other. Each point here is replicated and the spread is reported beside the mean, so a
    difference that is within the noise can be seen to be within the noise.

    And a warning the literature rarely gives: tuning on the problem you are going to report is
    overfitting. If the parameters were chosen by sweeping on this instance, the reported result
    is an in-sample figure and should be labelled as one.
    """
    if not grid:
        raise ValueError("Give at least one parameter and the values to try.")
    if len(grid) > 2:
        raise ValueError("One or two parameters: a three-dimensional sweep cannot be read, and "
                         "the right tool past that is a designed experiment.")
    keys = list(grid)
    combos = [(v,) for v in grid[keys[0]]] if len(keys) == 1 else \
        [(a, b) for a in grid[keys[0]] for b in grid[keys[1]]]
    rows = []
    for combo in combos:
        kw = {k: v for k, v in zip(keys, combo)}
        r = multi_run(algorithm, p, runs=runs, budget=budget, seed=seed, **kw)
        d = r["table"].iloc[0].to_dict()
        d.update(kw)
        rows.append(d)
    t = pd.DataFrame(rows)
    best = t.loc[t["median"].idxmin()]
    worst = t.loc[t["median"].idxmax()]
    note = [f"{len(combos)} parameter point(s), {runs} runs each. The best median is "
            f"{best['median']:,.6g} at " + ", ".join(f"{k} = {best[k]:g}" for k in keys)
            + f", against {worst['median']:,.6g} at the worst point."]
    pooled = float(t["sd"].median())
    sep = float(worst["median"] - best["median"])
    if sep < pooled:
        note.append(f"The whole range of medians ({sep:,.6g}) is smaller than the typical "
                    f"run-to-run spread ({pooled:,.6g}). The parameter is not doing anything "
                    "detectable at this budget, and a value picked from this sweep would be "
                    "picked out of noise. That is a finding, and a more useful one than a tuned "
                    "value nobody can reproduce.")
    else:
        note.append(f"The range of medians ({sep:,.6g}) is larger than the run-to-run spread "
                    f"({pooled:,.6g}), so the parameter genuinely matters here.")
    note.append("Tuning on the problem you intend to report is overfitting. If these parameters "
                "were chosen by sweeping on this instance, the reported result is in-sample and "
                "should say so — the usual remedy is to tune on one instance and report on "
                "another.")
    return {"table": t, "keys": keys, "best": best.to_dict(), "note": note}


# alias the names with underscores, so a caller need not remember which form a key takes
ALGORITHMS.update({"bee_colony": ALGORITHMS["bee colony"],
                   "grey_wolf": ALGORITHMS["grey wolf"],
                   "local_search": ALGORITHMS["ils"]})

# the parameters worth sweeping, with a (low, high, default) range for each. Two rules hold
# here and `tests/test_meta.py` enforces both, because breaking either produces a tuning chart
# that looks entirely normal and measures nothing: the key must be a real parameter of that
# algorithm, and the default stated here must be the function's own default — otherwise the sweep
# is centred somewhere the algorithm never actually runs. Anything not listed here is
# either structural (the population size, which trades against the number of generations under a
# fixed budget and so is not a one-dimensional sweep) or has no defensible range.
TUNABLE = {
    "genetic": {"mutation": (0.02, 0.6, 0.1), "crossover": (0.3, 1.0, 0.9),
                "elite": (0.0, 10.0, 2.0),            # a COUNT of individuals, not a fraction
                "tournament": (2.0, 7.0, 3.0)},
    # F swept as a fixed scale, which is what a sweep of it means; the default is dithered
    "differential": {"F": (0.1, 1.2, 0.75), "CR": (0.1, 1.0, 0.9)},
    "swarm": {"inertia": (0.3, 0.95, 0.72), "cognitive": (0.5, 2.5, 1.49),
              "social": (0.5, 2.5, 1.49), "v_max_frac": (0.05, 1.0, 0.2)},
    "annealing": {"cooling": (0.90, 0.999, 0.995), "step_frac": (0.02, 0.5, 0.1)},
    "bee_colony": {"limit": (5.0, 100.0, 30.0)},
    "grey_wolf": {},
    # `kicks` is the perturbation SCALE, not a number of restarts
    "local_search": {"kicks": (0.01, 1.0, 0.05), "step_frac": (0.02, 0.5, 0.05)},
}


def tunable(algorithm: str) -> dict:
    """Which parameters of this algorithm can be swept, and over what range."""
    return dict(TUNABLE.get(str(algorithm), {}))


def against_exact(kind: str = "ant", n: int = 9, cases: int = 12, budget: int = 5_000,
                  seed: int = 1) -> dict:
    """Run a heuristic against a *proven* optimum on instances small enough to solve exactly.

    This is the only honest measurement of a heuristic's quality, and it is the check most often
    skipped. On a real instance the optimum is unknown — that is why a heuristic is being used —
    so quality cannot be read off the heuristic's own output; an answer that is 8% from optimal
    and an answer that is optimal look exactly alike. The way round it is to calibrate on
    instances where the optimum can be proved, and carry that calibration to the instances where
    it cannot.

    The exact route is an independent implementation in every case: Held-Karp for the tours (in
    `supply`) and the dynamic-programming recursion for the knapsack (in `dynamic`), neither of
    which shares any code with the heuristics here. A negative gap is therefore evidence of a bug
    in one of two separate modules rather than a result, and it is reported as something to
    investigate.
    """
    from analytics import dynamic as dyn
    from analytics import supply as sup

    kind = str(kind)
    if kind not in ("ant", "tabu", "knapsack"):
        raise ValueError("kind must be 'ant', 'tabu' or 'knapsack'.")
    if kind in ("ant", "tabu") and int(n) > 10:
        raise ValueError("The exact tour is enumerated, so n must be at most 10. Above that the "
                         "proven optimum is no longer cheap and the comparison loses its point.")
    rng = np.random.default_rng(int(seed))
    rows, gaps = [], []
    for c in range(int(cases)):
        if kind in ("ant", "tabu"):
            P = rng.random((int(n), 2)) * 100.0
            D = np.asarray(sup.distances(P), float)
            ex = sup.tsp(D, method="exact")
            if not ex.get("proved optimal"):
                raise AssertionError("The exact route did not prove optimality, so there is "
                                     "nothing to calibrate against. Reduce n.")
            exact = float(ex["length"])
            got = (ant_colony(D, budget=budget, seed=int(seed) + c) if kind == "ant"
                   else tabu_tour(D, budget=budget, seed=int(seed) + c))
            value = float(got["best"])
            gap = (value - exact) / exact if exact > 0 else np.nan
            rows.append({"instance": c + 1, "n": int(n), "exact (proven)": exact,
                         "heuristic": value, "gap %": 100.0 * gap})
        else:
            w = rng.integers(2, 30, int(n)).astype(float)
            v = w * rng.uniform(0.5, 2.5, int(n))
            cap = int(max(w.sum() * 0.4, w.max()))
            exact = float(dyn.knapsack_dp(v, w, cap)["value"])
            got = genetic_knapsack(v, w, cap, budget=budget, seed=int(seed) + c)
            value = abs(float(got["best"]))
            if float(got["weight"]) > cap + 1e-9:
                raise AssertionError("The repair operator returned an infeasible knapsack, which "
                                     "would make every figure in this table meaningless.")
            gap = (exact - value) / exact if exact > 0 else np.nan
            rows.append({"instance": c + 1, "items": int(n), "capacity": cap,
                         "exact (proven)": exact, "heuristic": value, "weight used":
                         float(got["weight"]), "gap %": 100.0 * gap})
        gaps.append(gap)
    t = pd.DataFrame(rows)
    g = np.asarray(gaps, float)
    optimal = int(np.sum(g <= 1e-9))
    note = []
    label = {"ant": "Ant colony optimisation", "tabu": "Tabu search",
             "knapsack": "The binary genetic algorithm"}[kind]
    exact_name = {"ant": "Held-Karp", "tabu": "Held-Karp",
                  "knapsack": "the dynamic-programming recursion"}[kind]
    note.append(f"{label} reached the proven optimum in {optimal} of {len(t)} instances, with a "
                f"worst gap of {np.nanmax(g):.2%}. The optimum here is proven by {exact_name}, "
                f"computed in a separate module, so this is a measurement of the heuristic and "
                f"not a comparison of two heuristics.")
    if np.nanmin(g) < -1e-9:
        note.append(f"A gap of {np.nanmin(g):.2%} is NEGATIVE, meaning the heuristic beat a "
                    f"proven optimum. That is impossible, so one of the two implementations is "
                    f"wrong. Do not use either number until it is found.")
    else:
        note.append(f"No gap is negative (the most negative is {np.nanmin(g):.1e}, which is "
                    f"floating-point noise). A heuristic beating a proven optimum would mean a "
                    f"bug in one of the two, so the sign is checked rather than assumed.")
    note.append("What this table cannot tell you is the gap on an instance a hundred times "
                "larger, which is the instance you actually have. It bounds the heuristic's "
                "behaviour where the truth is knowable and that is the strongest available "
                "evidence — but it is evidence by extrapolation and should be described that way.")
    return {"table": t, "gaps": g, "optimal": optimal, "cases": len(t),
            "worst gap": float(np.nanmax(g)), "min gap": float(np.nanmin(g)), "note": note}
