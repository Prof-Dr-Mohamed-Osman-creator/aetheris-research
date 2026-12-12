# ==========================================
# Aetheris Research - v2.0.8 tests: metaheuristics, evolutionary and multi-objective search
# ==========================================
"""Every claim the metaheuristics wing makes, checked against something independent of it.

The difficulty with this family of methods is that a wrong implementation produces output that
looks entirely normal: a convergence curve, a front, a table of medians. Nothing in the shape of
the output says whether the numbers mean anything. So each check here goes to a second route —
an analytic optimum, an exact solver in another module, scipy's own implementation, or a
brute-force recomputation of the definition — rather than to the engine's own opinion of itself.
"""
from __future__ import annotations

import inspect
import itertools
import re

import numpy as np
import pytest
from scipy.optimize import differential_evolution
from scipy.spatial.distance import cdist

from analytics import dynamic as dyn
from analytics import goalprog as gp
from analytics import meta as mhe
from analytics import meta_report as mhr
from analytics import moea as moa
from analytics import supply as sup
from tests.strict_render import assert_renders

ALGS = ["genetic", "differential", "swarm", "annealing", "bee_colony", "grey_wolf",
        "local_search"]
PROBS = list(mhe.BENCH)


# ==========================================================
# the yardstick itself
# ==========================================================
def test_every_stated_optimum_is_the_value_at_its_stated_argmin():
    """If the reference values are wrong, every comparison built on them is wrong and silent."""
    t = mhe.verify_suite()
    worst = float(np.nanmax(np.abs(t["discrepancy"].astype(float))))
    assert worst < 1e-8, f"the benchmark suite disagrees with itself by {worst:.3e}:\n{t}"
    assert set(t["function"].astype(str)) == set(PROBS), "a function is missing from the check"
    assert len(t) >= len(PROBS), "every function must be checked at least once"


@pytest.mark.parametrize("name", PROBS)
def test_the_optimum_is_not_beaten_by_a_large_random_sample(name):
    """A weak but independent check that the stated optimum is really the minimum."""
    p = mhe.problem(name, 4)
    rng = np.random.default_rng(0)
    X = rng.uniform(p["lo"], p["hi"], size=(4000, 4))
    best = min(float(p["fn"](x)) for x in X)
    assert best >= float(p["optimum"]) - 1e-9, f"{name}: sampling found {best} below the optimum"


# ==========================================================
# the budget — the unit of account
# ==========================================================
def test_the_budget_counts_evaluations_and_stops_at_the_limit():
    calls = {"n": 0}

    def f(x):
        calls["n"] += 1
        return float(np.sum(np.square(x)))

    b = mhe.Budget(f, 50)
    with pytest.raises(mhe._Exhausted):
        for _ in range(100):
            b(np.zeros(3))
    assert b.used == 50 and calls["n"] == 50


@pytest.mark.parametrize("alg", ALGS)
def test_no_algorithm_spends_more_than_its_budget(alg):
    """Without this a comparison measures what each method was allowed, not what it did."""
    p = mhe.problem("sphere", 5)
    out = mhe.ALGORITHMS[alg](p, budget=1500, seed=1)
    assert out["evaluations"] <= 1500


@pytest.mark.parametrize("alg", ALGS)
def test_the_best_so_far_curve_never_rises(alg):
    p = mhe.problem("rastrigin", 4)
    c = np.asarray(mhe.ALGORITHMS[alg](p, budget=1200, seed=2)["curve"], float)
    assert np.all(np.diff(c) <= 1e-12), f"{alg}: a best-so-far curve went up"


@pytest.mark.parametrize("alg", ALGS)
def test_the_reported_best_is_the_minimum_of_the_curve(alg):
    p = mhe.problem("ackley", 4)
    out = mhe.ALGORITHMS[alg](p, budget=1200, seed=3)
    assert float(out["best"]) == pytest.approx(float(np.min(out["curve"])), abs=1e-12)


# ==========================================================
# against scipy's own implementations
# ==========================================================
def _de_median(name, dim=5, budget=20_000, runs=7, **kw):
    """The median over several seeds. A single seed is a draw, and comparing two implementations
    on one draw each is how a difference of twenty orders of magnitude turned out to be noise."""
    p = mhe.problem(name, dim)
    v = [mhe.differential(p, budget=budget, seed=s, **kw)["best"] - p["optimum"]
         for s in range(1, runs + 1)]
    return float(np.median(v))


def _scipy_median(name, dim=5, runs=7):
    p = mhe.problem(name, dim)
    v = []
    for s in range(1, runs + 1):
        r = differential_evolution(p["fn"], list(zip(p["lo"], p["hi"])), seed=s, maxiter=400,
                                   popsize=10, polish=False, tol=0)
        v.append(float(r.fun) - p["optimum"])
    return float(np.median(v))


@pytest.mark.parametrize("name", ["sphere", "rosenbrock", "ackley", "griewank", "styblinski"])
def test_differential_evolution_matches_scipys_where_it_should(name):
    """On these five there is nothing to choose between the two implementations."""
    mine, theirs = _de_median(name), _scipy_median(name)
    assert mine <= max(theirs * 100, 1e-6), f"{name}: mine {mine:.3e} vs scipy {theirs:.3e}"


@pytest.mark.parametrize("name,ceiling", [("rastrigin", 2.0), ("schwefel", 400.0)])
def test_the_known_gap_against_scipy_does_not_widen(name, ceiling):
    """A documented weakness, kept as a regression guard rather than hidden.

    On these two deceptive functions scipy's implementation finishes at machine precision and
    this one does not (see the note in `differential`). Dithering and a stratified start each
    halved the gap and neither closed it. The ceiling here is where the gap stands today, so
    that it cannot quietly grow — and `docs/DEFERRED.md` records it as open.
    """
    mine = _de_median(name)
    assert mine <= ceiling, f"{name}: the known gap widened to {mine:.4g} (was under {ceiling})"


def test_dithering_and_a_stratified_start_are_each_worth_having():
    """The defaults were chosen by measuring four configurations over seven seeds each, not
    taken from a paper — so the measurement belongs in the suite."""
    both = _de_median("rosenbrock")
    fixed = _de_median("rosenbrock", F=0.8)
    assert both <= fixed + 1e-12, (
        f"dithering is the default but does not help: dithered {both:.3e} vs fixed {fixed:.3e}")


def test_the_population_methods_beat_pure_random_search_on_the_same_budget():
    """The baseline a method must clear before anything else about it is interesting."""
    for name in ("sphere", "rosenbrock", "rastrigin"):
        p = mhe.problem(name, 8)
        rng = np.random.default_rng(1)
        X = rng.uniform(p["lo"], p["hi"], size=(4000, 8))
        rand = min(float(p["fn"](x)) for x in X)
        for alg in ("differential", "swarm"):
            got = mhe.ALGORITHMS[alg](p, budget=4000, seed=1)["best"]
            assert got <= rand, f"{alg} on {name}: {got:.4g} is no better than random {rand:.4g}"


# ==========================================================
# the distribution, not the luckiest run
# ==========================================================
def test_multi_run_reports_a_distribution_that_is_internally_consistent():
    p = mhe.problem("rastrigin", 6)
    r = mhe.multi_run("differential", p, runs=10, budget=3000, seed=1)
    row = r["table"].iloc[0]
    assert row["best"] <= row["median"] <= row["worst"]
    assert row["best"] <= row["mean"] <= row["worst"]
    assert len(r["bests"]) == 10
    assert 0.0 <= float(r["reached"]) <= 100.0
    assert float(row["best"]) == pytest.approx(float(np.min(r["bests"])))
    assert float(row["worst"]) == pytest.approx(float(np.max(r["bests"])))


def test_a_single_run_is_refused_because_it_is_not_a_distribution():
    with pytest.raises(ValueError):
        mhe.multi_run("swarm", mhe.problem("sphere", 3), runs=1, budget=500)


def test_the_band_envelopes_every_run():
    """The band is what a single convergence curve hides, so it must really bound the runs."""
    p = mhe.problem("griewank", 5)
    r = mhe.multi_run("genetic", p, runs=6, budget=2000, seed=1)
    b = r["band"]
    assert (b["best"].astype(float) <= b["median"].astype(float) + 1e-12).all()
    assert (b["median"].astype(float) <= b["worst"].astype(float) + 1e-12).all()
    assert float(b["best"].iloc[-1]) == pytest.approx(float(np.min(r["bests"])), rel=1e-9)


def test_the_spread_between_best_and_median_is_what_a_best_only_report_would_hide():
    """Not an assertion about the algorithm — an assertion that the gap is reported at all."""
    p = mhe.problem("rastrigin", 10)
    r = mhe.multi_run("genetic", p, runs=12, budget=4000, seed=1)
    row = r["table"].iloc[0]
    assert row["median"] > row["best"], "12 runs on Rastrigin that all tie is implausible"
    assert any("median" in n.lower() for n in r["note"])


# ==========================================================
# comparison
# ==========================================================
def test_every_algorithm_in_a_comparison_gets_the_same_budget():
    r = mhe.compare(["genetic", "swarm", "annealing"], ["sphere", "rastrigin"], runs=3,
                    budget=2000, dim=4, seed=1)
    assert set(r["table"]["evaluations"].astype(int)) == {2000}


def test_the_rank_within_each_problem_is_the_rank_of_the_median():
    r = mhe.compare(["genetic", "differential", "swarm"], ["sphere", "ackley"], runs=3,
                    budget=2000, dim=4, seed=1)
    for prob, sl in r["table"].groupby("problem"):
        want = sl["median"].astype(float).rank().to_numpy()
        got = sl["rank on this problem"].astype(float).to_numpy()
        assert np.allclose(want, got), f"{prob}: ranks do not follow the medians"


def test_the_winner_of_each_problem_really_has_the_best_median():
    r = mhe.compare(["genetic", "differential", "swarm", "annealing"],
                    ["sphere", "rosenbrock", "rastrigin", "schwefel"], runs=3, budget=2500,
                    dim=5, seed=1)
    t = r["table"]
    for _, w in r["wins"].iterrows():
        sl = t[t["problem"] == w["problem"]]
        assert w["algorithm"] == sl.loc[sl["median"].astype(float).idxmin(), "algorithm"]


def test_no_free_lunch_shows_up_as_more_than_one_winner():
    """Not guaranteed by theory on a finite set, but a single winner everywhere would be
    strong evidence that the budget or the problems are not doing their job."""
    r = mhe.compare(["genetic", "differential", "swarm", "annealing", "local_search"],
                    PROBS, runs=4, budget=4000, dim=5, seed=1)
    assert r["wins"]["algorithm"].nunique() >= 2, f"one algorithm won everything:\n{r['wins']}"


# ==========================================================
# tuning — the class of bug that produces a normal-looking, meaningless chart
# ==========================================================
def test_every_declared_tunable_is_a_real_parameter_of_its_algorithm():
    """A misspelled key makes the sweep a TypeError at best and a no-op at worst."""
    bad = []
    for alg, pars in mhe.TUNABLE.items():
        target = mhe.local_search if alg == "local_search" else mhe.ALGORITHMS[alg]
        sig = set(inspect.signature(target).parameters)
        bad += [f"{alg}.{p}" for p in pars if p not in sig]
    assert not bad, f"declared tunables that are not parameters: {bad}"


def test_every_declared_default_is_the_functions_own_default():
    """Otherwise the sweep is centred on a value the algorithm never actually runs at."""
    bad = []
    for alg, pars in mhe.TUNABLE.items():
        target = mhe.local_search if alg == "local_search" else mhe.ALGORITHMS[alg]
        sig = inspect.signature(target).parameters
        for par, (lo, hi, dflt) in pars.items():
            real = sig[par].default
            if real is None:                     # computed at run time, so there is none to match
                continue
            if not np.isscalar(real):
                # a dithered parameter: the function draws it from an interval, so the value a
                # sweep of it should be centred on is that interval's midpoint
                real = float(np.mean([float(v) for v in real]))
            if not lo <= float(real) <= hi:
                bad.append(f"{alg}.{par}: default {real} outside [{lo}, {hi}]")
            if abs(float(real) - float(dflt)) > 1e-9:
                bad.append(f"{alg}.{par}: declared {dflt} but the function uses {real}")
    assert not bad, "; ".join(bad)


@pytest.mark.parametrize("alg", [a for a in ALGS if mhe.TUNABLE.get(a)])
def test_sweeping_a_tunable_actually_moves_the_result(alg):
    """A parameter with no measurable effect over its own declared range is either mis-wired
    or not worth offering, and either way the chart would be noise presented as a response."""
    p = mhe.problem("rastrigin", 6)
    moved = False
    for par, (lo, hi, _d) in mhe.TUNABLE[alg].items():
        vals = [float(x) for x in np.linspace(lo, hi, 3)]
        med = mhe.tune(alg, p, {par: vals}, runs=3, budget=1200, seed=1)["table"]["median"]
        if float(med.astype(float).max() - med.astype(float).min()) > 1e-9:
            moved = True
    assert moved, f"no declared parameter of {alg} changed anything over its own range"


def test_tune_replicates_every_setting_and_keeps_the_spread():
    p = mhe.problem("ackley", 5)
    r = mhe.tune("differential", p, {"F": [0.3, 0.6, 0.9]}, runs=4, budget=1500, seed=1)
    t = r["table"]
    assert len(t) == 3 and set(t["runs"].astype(int)) == {4}
    assert (t["sd"].astype(float) >= 0).all()
    assert r["best"]["median"] == pytest.approx(float(t["median"].astype(float).min()))


def test_tune_refuses_more_than_two_parameters():
    with pytest.raises(ValueError):
        mhe.tune("differential", mhe.problem("sphere", 3),
                 {"F": [0.5], "CR": [0.5], "pop": [20]}, runs=2, budget=400)


# ==========================================================
# against a proven optimum — the only honest measurement of a heuristic
# ==========================================================
@pytest.mark.parametrize("n", [8, 9, 10])
def test_ant_colony_against_held_karp(n):
    r = mhe.against_exact("ant", n=n, cases=8, budget=4000, seed=n)
    assert r["min gap"] > -1e-9, f"a heuristic beat a proven optimum by {r['min gap']:.3e}"
    assert r["optimal"] >= 6, f"optimal in only {r['optimal']}/8 at n={n}"
    assert r["worst gap"] < 0.05


@pytest.mark.parametrize("n", [8, 9, 10])
def test_tabu_search_against_held_karp(n):
    r = mhe.against_exact("tabu", n=n, cases=8, budget=4000, seed=n)
    assert r["min gap"] > -1e-9
    assert r["optimal"] >= 5
    assert r["worst gap"] < 0.08


def test_the_knapsack_heuristic_against_dynamic_programming_and_never_over_capacity():
    r = mhe.against_exact("knapsack", n=18, cases=12, budget=5000, seed=4)
    assert r["min gap"] > -1e-9
    assert r["worst gap"] < 0.05
    t = r["table"]
    assert (t["weight used"].astype(float) <= t["capacity"].astype(float) + 1e-9).all()


def test_the_exact_tour_used_for_calibration_really_is_proved_optimal():
    """The calibration is worthless if the 'proven' optimum was itself a heuristic answer."""
    rng = np.random.default_rng(5)
    for _ in range(6):
        D = np.asarray(sup.distances(rng.random((8, 2)) * 100), float)
        ex = sup.tsp(D, method="exact")
        assert ex["proved optimal"]
        brute = min(sum(D[t[i], t[i + 1]] for i in range(len(t) - 1))
                    for t in ((0,) + p + (0,) for p in itertools.permutations(range(1, 8))))
        assert float(ex["length"]) == pytest.approx(brute, rel=1e-12)


def test_against_exact_refuses_a_tour_too_large_to_prove():
    with pytest.raises(ValueError):
        mhe.against_exact("ant", n=14, cases=2, budget=1000)


def test_the_knapsack_dp_used_for_calibration_matches_enumeration():
    rng = np.random.default_rng(6)
    for _ in range(8):
        n = 12
        w = rng.integers(2, 20, n).astype(float)
        v = w * rng.uniform(0.5, 2.0, n)
        cap = int(w.sum() * 0.4)
        best = max((float(v[list(s)].sum()) for k in range(n + 1)
                    for s in itertools.combinations(range(n), k)
                    if w[list(s)].sum() <= cap), default=0.0)
        assert float(dyn.knapsack_dp(v, w, cap)["value"]) == pytest.approx(best, rel=1e-12)


# ==========================================================
# iterated local search — the kick must do what a kick is for
# ==========================================================
def test_the_kick_changes_the_outcome():
    """It did not, once: the kicked point was compared with the incumbent *before* climbing,
    so every kick was rejected and the method was a hill climber burning an evaluation a cycle."""
    p = mhe.problem("schwefel", 8)
    none = np.median([mhe.local_search(p, budget=5000, kicks=0.001, seed=s)["best"]
                      for s in range(1, 7)])
    real = np.median([mhe.local_search(p, budget=5000, kicks=0.2, seed=s)["best"]
                      for s in range(1, 7)])
    assert abs(real - none) > 1e-6, "the kick size makes no difference, so it is not being used"
    assert real < none, "on a problem with distant basins the kick must help"


def test_variable_neighbourhood_beats_plain_iteration_on_multimodal_problems():
    """VNS grows the perturbation when it fails, which is the whole point of it."""
    wins = 0
    for name in ("rastrigin", "schwefel", "ackley"):
        p = mhe.problem(name, 8)
        a = np.median([mhe.local_search(p, budget=5000, kind="ils", seed=s)["best"]
                       for s in range(1, 7)])
        b = np.median([mhe.local_search(p, budget=5000, kind="vns", seed=s)["best"]
                       for s in range(1, 7)])
        wins += b <= a
    assert wins >= 2, "variable-neighbourhood search lost on most multimodal problems"


def test_local_search_rejects_an_unknown_kind():
    with pytest.raises(ValueError):
        mhe.local_search(mhe.problem("sphere", 3), budget=500, kind="hill")


# ==========================================================
# multi-objective: the sort, the indicators, and the floor
# ==========================================================
def test_dominance_matches_its_definition():
    rng = np.random.default_rng(7)
    for _ in range(300):
        a, b = rng.random(3), rng.random(3)
        want = bool(np.all(a <= b) and np.any(a < b))
        assert moa.dominates(a, b) == want


def test_the_fast_non_dominated_sort_matches_brute_force():
    """Vectorised for speed — NSGA-II calls it every generation — so it must still be Deb's."""
    rng = np.random.default_rng(8)
    for _ in range(80):
        n, m = int(rng.integers(5, 30)), int(rng.integers(2, 5))
        F = rng.random((n, m))
        remaining, want = list(range(n)), []
        while remaining:
            nd = [i for i in remaining
                  if not any(moa.dominates(F[j], F[i]) for j in remaining if j != i)]
            want.append(sorted(nd))
            remaining = [i for i in remaining if i not in nd]
        assert [sorted(f) for f in moa.fronts(F)] == want


def test_the_first_front_matches_the_independent_implementation_in_goalprog():
    rng = np.random.default_rng(9)
    for _ in range(40):
        n, m = int(rng.integers(5, 40)), int(rng.integers(2, 5))
        F = rng.random((n, m))
        mine = set(moa.fronts(F)[0])
        theirs = set(np.nonzero(gp.non_dominated(F, ["min"] * m))[0].tolist())
        assert mine == theirs


def test_every_point_appears_in_exactly_one_front():
    rng = np.random.default_rng(10)
    for _ in range(40):
        n = int(rng.integers(4, 40))
        F = rng.random((n, 3))
        fl = [i for f in moa.fronts(F) for i in f]
        assert sorted(fl) == list(range(n))


def test_crowding_distance_matches_its_definition_on_the_interior():
    rng = np.random.default_rng(11)
    F = rng.random((12, 2))
    d = np.asarray(moa.crowding(F), float)
    o = np.argsort(F[:, 0])
    assert np.isinf(d[o[0]]) and np.isinf(d[o[-1]]), "the extremes must be kept unconditionally"
    want = np.zeros(len(F))
    for j in range(2):
        s = np.argsort(F[:, j])
        rng_j = F[s[-1], j] - F[s[0], j]
        for k in range(1, len(F) - 1):
            want[s[k]] += (F[s[k + 1], j] - F[s[k - 1], j]) / rng_j
    for i in range(len(F)):
        if np.isfinite(d[i]):
            assert d[i] == pytest.approx(want[i], rel=1e-9)


@pytest.mark.parametrize("name", list(moa.MOP))
def test_the_analytic_front_is_itself_non_dominated(name):
    """If the reference set contains a dominated point, every IGD against it is wrong."""
    F = moa.true_front(name, 120)
    assert len(moa.fronts(F)[0]) == len(F), f"{name}: the stated true front dominates itself"


def test_dtlz2s_front_lies_exactly_on_the_unit_sphere():
    F = moa.true_front("dtlz2", 200, 3)
    assert np.allclose(np.linalg.norm(F, axis=1), 1.0, atol=1e-12)


def test_igd_matches_an_independent_computation():
    rng = np.random.default_rng(12)
    A, T = rng.random((30, 2)), rng.random((50, 2))
    assert moa.igd(A, T) == pytest.approx(float(cdist(T, A).min(axis=1).mean()), rel=1e-12)


def test_the_two_dimensional_hypervolume_is_exact():
    """A simple rectangle set, computed by hand."""
    F = np.array([[0.2, 0.8], [0.4, 0.4], [0.8, 0.2]])
    got = moa.hypervolume(F, reference_point=[1.0, 1.0])["hypervolume"]
    want = (1 - 0.2) * (1 - 0.8) + (1 - 0.4) * (0.8 - 0.4) + (1 - 0.8) * (0.4 - 0.2)
    assert got == pytest.approx(want, rel=1e-12)


def test_hypervolume_rises_when_a_front_improves():
    a = np.array([[0.5, 0.5]])
    b = np.array([[0.3, 0.3]])
    r = [1.0, 1.0]
    assert (moa.hypervolume(b, reference_point=r)["hypervolume"]
            > moa.hypervolume(a, reference_point=r)["hypervolume"])


@pytest.mark.parametrize("name,expected", [("zdt1", 0.0036), ("zdt2", 0.0037),
                                           ("zdt3", 0.0046)])
def test_the_igd_floor_is_what_the_literature_reports_as_a_good_result(name, expected):
    """The point of the whole exercise. A hundred-point front sitting exactly on the truth
    still scores about 0.004 on these problems, which is the figure papers quote as success —
    so that figure is the floor, not an achievement, and an IGD is uninterpretable without it."""
    floor = moa.igd_floor(moa.mop(name), 100)
    assert floor == pytest.approx(expected, abs=5e-4), f"{name}: floor came out {floor:.5f}"


def test_the_floor_falls_as_the_front_is_sampled_more_finely():
    f = [moa.igd_floor(moa.mop("zdt1"), n) for n in (25, 50, 100, 200)]
    assert all(f[i] > f[i + 1] for i in range(len(f) - 1)), f"the floor did not fall: {f}"


def test_no_front_can_beat_the_floor():
    """The floor is a floor, so a real run must not come in below it."""
    p = moa.mop("zdt1", 2)
    r = moa.nsga2(p, pop=100, generations=150, seed=1, track_every=30)
    assert r["igd"] >= moa.igd_floor(p, 100) - 1e-9


# ==========================================================
# NSGA-II
# ==========================================================
@pytest.mark.parametrize("dim", [2, 5, 10])
def test_nsga2_reaches_the_floor_when_the_problem_is_small_enough_to_converge(dim):
    """This is what proves the operators are right: at low dimension the run gets to the floor,
    so a poor result at dimension 30 is a budget finding and not a broken implementation."""
    p = moa.mop("zdt1", dim)
    r = moa.nsga2(p, pop=100, generations=200, seed=1, track_every=50)
    assert r["igd ratio"] < 2.5, f"dim {dim}: {r['igd ratio']:.1f}x the floor"


def test_nsga2_says_when_it_has_not_converged():
    """A badly converged front looks entirely plausible drawn on a chart, so the output has to
    say so in words rather than leave the reader to assume."""
    p = moa.mop("zdt1", 30)
    r = moa.nsga2(p, pop=100, generations=60, seed=1, track_every=12)
    assert r["igd ratio"] > 5, "expected an unconverged run at this budget"
    assert any("not converged" in n.lower() for n in r["note"]), r["note"]
    assert r["still falling"] > 0.05


def test_nsga2_converges_given_the_budget_it_actually_needs():
    p = moa.mop("zdt1", 30)
    r = moa.nsga2(p, pop=100, generations=600, seed=1, track_every=120)
    assert r["igd ratio"] < 2.0, f"600 generations gave {r['igd ratio']:.1f}x the floor"


@pytest.mark.parametrize("name", list(moa.MOP))
def test_the_returned_front_is_non_dominated_and_inside_the_bounds(name):
    p = moa.mop(name)
    r = moa.nsga2(p, pop=60, generations=40, seed=1, track_every=20)
    F, X = np.asarray(r["front"], float), np.asarray(r["x"], float)
    assert len(moa.fronts(F)[0]) == len(F), "the reported front contains a dominated point"
    assert (X >= p["lo"] - 1e-12).all() and (X <= p["hi"] + 1e-12).all()
    assert len(F) == len(X)


def test_the_front_is_the_objective_value_of_the_reported_decisions():
    """Otherwise the table and the chart describe different solutions."""
    p = moa.mop("zdt1", 8)
    r = moa.nsga2(p, pop=40, generations=30, seed=2, track_every=15)
    for x, f in zip(np.asarray(r["x"], float), np.asarray(r["front"], float)):
        assert np.allclose(p["fn"](x), f, atol=1e-9)


def test_igd_improves_over_the_generations():
    p = moa.mop("zdt1", 10)
    r = moa.nsga2(p, pop=80, generations=200, seed=1, track_every=40)
    h = r["history"]["IGD"].astype(float).to_numpy()
    assert h[-1] < h[0], f"IGD did not improve: {h}"


def test_sbx_stays_inside_the_bounds_and_is_applied_per_variable():
    """Deb applies it per variable with probability one half; applying it to all of them makes
    a different operator from the one cited."""
    rng = np.random.default_rng(13)
    lo, hi = np.zeros(10), np.ones(10)
    changed = []
    for _ in range(200):
        a, b = rng.random(10), rng.random(10)
        c1, c2 = moa._sbx(a, b, lo, hi, 15.0, rng)
        assert (c1 >= lo).all() and (c1 <= hi).all() and (c2 >= lo).all() and (c2 <= hi).all()
        changed.append(float(np.mean(~np.isclose(c1, a))))
    assert 0.25 < float(np.mean(changed)) < 0.75, (
        f"about half the variables should be recombined, got {np.mean(changed):.2f}")


def test_polynomial_mutation_stays_inside_the_bounds():
    rng = np.random.default_rng(14)
    lo, hi = np.full(6, -2.0), np.full(6, 3.0)
    for _ in range(400):
        x = rng.uniform(lo, hi)
        y = moa._poly_mut(x, lo, hi, 20.0, 1.0, rng)
        assert (y >= lo - 1e-12).all() and (y <= hi + 1e-12).all()


def test_nsga2_multi_run_reports_a_distribution_of_igd():
    p = moa.mop("zdt1", 6)
    r = moa.multi_run(p, runs=4, pop=60, generations=50, seed=1)
    t = r["table"]
    assert len(t) == 4
    assert t["IGD"].astype(float).min() <= t["IGD"].astype(float).median()


# ==========================================================
# the reporters
# ==========================================================
_KW = dict(n=21, worst=1.8e-12, algorithm="swarm", problem="rastrigin", runs=12, evals=20000,
           best=3.98, median=8.46, worst_run=21.8, sd=5.69, hit=0.0, optimum=0.0, algorithms=5,
           problems=5, winner="differential", winners=3, parameter="F", values=5, reps=5,
           spread=0.4, kind="ant", cases=24, optimal=24, gap=0.0118, pop=100, generations=600,
           size=100, igd=0.00496, floor=0.003616, ratio=1.4, hv=1.41206, still=0.047)
TOPICS = ["bench", "single", "compare", "tune", "combinatorial", "nsga2", "front"]


@pytest.mark.parametrize("topic", TOPICS)
@pytest.mark.parametrize("lang", ["en", "ar"])
def test_every_methodology_paragraph_is_written_and_cited(topic, lang):
    txt, refs = mhr.methodology(topic, lang, **_KW)
    assert len(txt) > 300, f"{topic}/{lang} is too short to be a methodology paragraph"
    assert refs and all(len(r) > 30 for r in refs)
    # a formatted None or nan is the failure; the English word "none" in prose is not
    for leak in ("None", "{", "}", "[", "]", "%s", "0.0%"):
        assert leak not in txt, f"{topic}/{lang} leaked {leak!r}"
    assert not re.search(r"\bnan\b", txt, re.IGNORECASE), f"{topic}/{lang} leaked a nan"


@pytest.mark.parametrize("topic", TOPICS)
def test_every_reference_in_a_paragraph_is_a_real_entry(topic):
    _, refs = mhr.methodology(topic, "en", **_KW)
    assert set(refs) <= set(mhr.REFS.values()), f"{topic} cites something not in REFS"


@pytest.mark.parametrize("alg", ALGS)
def test_the_single_algorithm_paragraph_names_the_algorithm_it_ran(alg):
    """The paragraph is the part a reader quotes, so it must not describe a different method."""
    kw = dict(_KW)
    kw["algorithm"] = alg
    for lang in ("en", "ar"):
        txt, refs = mhr.methodology("single", lang, **kw)
        assert len(refs) >= 3
        assert len(txt) > 400


@pytest.mark.parametrize("topic", TOPICS)
def test_code_comes_in_all_three_languages(topic):
    c = mhr.code(topic)
    assert set(c) == {"Python", "R", "Stata"}
    assert all(len(v) > 100 for v in c.values())


@pytest.mark.parametrize("topic", ["single", "compare", "combinatorial", "nsga2"])
def test_the_python_code_offered_to_the_reader_actually_runs(topic):
    """Code in a paper that does not run is the most common form of irreproducibility."""
    exec(compile(mhr.code(topic)["Python"], f"<{topic}>", "exec"), {})


def test_the_front_paragraph_calls_an_unconverged_run_unconverged():
    kw = dict(_KW)
    kw.update(igd=0.33993, ratio=94.0, still=0.378)
    for lang, needle in (("en", "not converged"), ("ar", "غير متقارب")):
        txt, _ = mhr.methodology("front", lang, **kw)
        assert needle in txt, f"{lang}: a 94x-floor run was not described as unconverged"


def test_an_unknown_topic_is_an_error_rather_than_a_default_paragraph():
    with pytest.raises(KeyError):
        mhr.methodology("nonesuch", "en")


# ==========================================================
# the page renders — under the strict rule, where a swallowed error is a failure
# ==========================================================
SUBS = ["bench", "single", "compare", "tune", "comb", "nsga"]


@pytest.mark.parametrize("sub", SUBS)
@pytest.mark.parametrize("lang", ["en", "ar"])
@pytest.mark.parametrize("mode", [True, False])
def test_every_sub_page_renders_in_both_languages_and_both_modes(sub, lang, mode):
    assert_renders(lang, label=f"meta/{sub}/{mode}", nav="operations", or_page="meta",
                   or_mode=mode, or_mh_sub=sub)


@pytest.mark.parametrize("alg", ALGS)
def test_every_algorithm_renders_on_the_single_run_page(alg):
    assert_renders(nav="operations", or_page="meta", or_mh_sub="single", or_mh_s_a=alg,
                   or_mh_s_r=3, or_mh_s_e=2000)


@pytest.mark.parametrize("alg", [a for a in ALGS if mhe.TUNABLE.get(a)])
def test_every_tunable_algorithm_renders_on_the_tuning_page(alg):
    assert_renders(nav="operations", or_page="meta", or_mh_sub="tune", or_mh_t_a=alg,
                   or_mh_t_r=3, or_mh_t_e=2000, or_mh_t_k=3)


@pytest.mark.parametrize("name", PROBS)
def test_every_test_function_renders_its_landscape(name):
    assert_renders(nav="operations", or_page="meta", or_mh_sub="bench", or_mh_b_shape=name)


@pytest.mark.parametrize("kind", ["ant", "tabu", "knapsack"])
def test_every_exact_comparison_renders(kind):
    assert_renders(nav="operations", or_page="meta", or_mh_sub="comb", or_mh_k_k=kind,
                   or_mh_k_c=4, or_mh_k_e=2000)


@pytest.mark.parametrize("name", list(moa.MOP))
def test_every_multi_objective_problem_renders(name):
    assert_renders(nav="operations", or_page="meta", or_mh_sub="nsga", or_mh_n_p=name,
                   or_mh_n_g=100, or_mh_n_pop=40)


# ==========================================================
# the offline assistant — the whole wing must be answerable, not just this release
# ==========================================================
_OR_REPORTERS = ["or_report", "opt_report", "stoch_report", "dea_report", "game_report",
                 "supply_report", "complex_report", "robust_report", "meta_report",
                 "aiopt_report", "appraisal_report", "indexnum_report",
                 "iotable_report", "agmarkets_report", "trade_report"]


@pytest.mark.parametrize("modname", _OR_REPORTERS)
def test_every_operations_research_reporter_reaches_the_offline_library(modname):
    """They were all missing from it until v2.0.8 — nineteen models the assistant could not
    answer a question about, with nothing to signal the gap. A rename must not restore it, and
    neither must a new wing: aiopt, appraisal and indexnum were each missing when their own
    release shipped and were added when this list was extended."""
    from analytics import ai_assistant as ai
    ai.knowledge_base("en")
    assert modname in ai._KB_TOPICS["en"], f"{modname} contributes nothing to the library"


@pytest.mark.parametrize("question,expected", [
    ("how should I compare two metaheuristics fairly?", "meta_report"),
    ("what does inverted generational distance measure?", "meta_report"),
    ("how do I choose gamma for a robust counterpart?", "robust_report"),
    ("what is the price of equity in facility location?", "supply_report"),
    ("how is the bullwhip effect validated?", "complex_report"),
    ("what does the expected improvement acquisition function trade off?", "aiopt_report"),
    ("why can a project have more than one internal rate of return?", "appraisal_report"),
    ("which index formulas fail the time reversal test?", "indexnum_report"),
    ("why is forward linkage computed from the Ghosh inverse?", "iotable_report"),
    ("what does a social accounting matrix multiplier measure?", "iotable_report"),
    ("why is Houck's asymmetry model misspecified on cointegrated prices?",
     "agmarkets_report"),
    ("what does a half-life of a price gap measure?", "agmarkets_report"),
    ("what is chain drift and how is it measured?", "indexnum_report"),
    ("why is PPML preferred to a log-linear gravity regression?", "trade_report"),
    ("what does the Grubel-Lloyd index measure?", "trade_report"),
    ("why does the exchange rate overshoot in the Dornbusch model?", "trade_report"),
])
def test_a_question_retrieves_the_module_that_can_answer_it(question, expected):
    """The symptom of the v2.0.5 rename defect was retrieval quietly returning another
    module's answer, which reads perfectly plausibly. This is the check for that."""
    from analytics import ai_assistant as ai
    # k=3 because that is what ai_assistant.answer() passes: the top three documents become the
    # context the assistant reasons over, so a document at rank 3 is in the answer. Asserting on
    # the top 2 was stricter than the product, and it broke when v2.3 added 24 documents and
    # shifted the IDF enough to move one correct result from rank 2 to rank 3 — a change in the
    # corpus, not a regression in the library. The k=1 floor below is the strict measurement.
    ids = [h["id"].split(":")[0] for h in ai.retrieve(question, "en", k=3)]
    assert expected in ids, f"{question!r} retrieved {ids}"


# The offline retriever is char n-gram TF-IDF, and these figures are pinned so a change to it
# or to the library has to show its effect rather than pass unnoticed. Three alternatives were
# measured against it before it was kept — word-level TF-IDF alone scored 23/35 against its
# 26/35 over a wider question set, and adding word-level alongside the character n-grams changed
# top-1 not at all — so the obvious fix is measurably not an improvement and a real one needs
# sentence embeddings rather than another weighting. See docs/DEFERRED.md.
#
# Each question lists EVERY module that genuinely answers it, because the platform covers some
# subjects from more than one wing on purpose: DEA is in both the Applied Economics wing and the
# Operations Research wing, and unit roots are in both the time-series and panel topics. Scoring
# those as misses measures the labelling and not the retriever — it was what this test did when
# first written, and two of its three English "failures" turned out to be correct answers from
# the other wing.
_ACCEPT = {
    "ar": [("ما الفرق بين رقم لاسبير ورقم باشي؟", {"indexnum_report"}),
           ("ما هو انحراف التسلسل في الأرقام القياسية؟", {"indexnum_report"}),
           ("كيف أحوّل سلسلة من الأسعار الجارية إلى الثابتة؟", {"indexnum_report"}),
           ("لماذا يكون للمشروع أكثر من معدل عائد داخلي؟", {"appraisal_report"}),
           ("ما الفرق بين التقييم المالي والاقتصادي؟", {"appraisal_report"}),
           ("ما دالة الاكتساب في التحسين البايزي؟", {"aiopt_report"}),
           ("ما هو اختبار هاوسمان؟", {"panel_report"}),
           ("كيف أختبر جذر الوحدة؟", {"ts_report", "panel_report"}),
           ("ما قيمة شابلي؟", {"game_report"}),
           ("ما هو أثر السوط في سلسلة الإمداد؟", {"complex_report", "supply_report"}),
           ("ما التحسين الحصين؟", {"robust_report"}),
           ("ما هي كفاءة الحجم في DEA؟", {"dea_report", "applied_report"}),
           ("ما هو معكوس ليونتيف؟", {"iotable_report"}),
           ("كيف أحسب مضاعف الإنتاج لقطاع؟", {"iotable_report"}),
           ("ما هي القطاعات الرائدة والروابط الخلفية؟", {"iotable_report"}),
           ("ما هو الهامش التسويقي ونصيب المنتج؟", {"agmarkets_report"}),
           ("ما هي حدود التعادل في تكامل الأسواق؟", {"agmarkets_report"}),
           ("كيف أحسب الهامش الإجمالي للمحصول؟", {"agmarkets_report"}),
           ("ما هو نموذج الجاذبية في التجارة الدولية؟", {"trade_report"}),
           ("ما هو مؤشّر الميزة النسبية الظاهرة؟", {"trade_report"}),
           ("ما شرط مارشال-ليرنر؟", {"trade_report"})],
    "en": [("what is chain drift and how is it measured?", {"indexnum_report"}),
           ("how do I deflate a nominal series?", {"indexnum_report"}),
           ("what is the switching value of a benefit stream?", {"appraisal_report"}),
           ("what does a Gaussian process posterior give me?", {"aiopt_report"}),
           ("how do I test for a unit root?", {"ts_report", "panel_report"}),
           ("what is the Hausman test for?", {"panel_report"}),
           ("what does Kleinrock's conservation law say?", {"stoch_report"}),
           ("what is the Shapley value?", {"game_report"}),
           ("how is scale efficiency computed in DEA?", {"dea_report", "applied_report"}),
           ("how is the bullwhip effect validated?", {"complex_report", "supply_report"}),
           ("what does inverted generational distance measure?", {"meta_report"}),
           ("how do I choose gamma for a robust counterpart?", {"robust_report"}),
           ("what is the Leontief inverse?", {"iotable_report"}),
           ("how is a carbon footprint computed from an input-output table?",
            {"iotable_report"}),
           ("what does the Pyatt-Round decomposition separate?", {"iotable_report"}),
           ("what is asymmetric price transmission?", {"agmarkets_report"}),
           ("what is the Cuddy-Della Valle instability index?", {"agmarkets_report"}),
           ("how do I compute a gross margin for a crop?", {"agmarkets_report"}),
           ("what is the gravity model of trade?", {"trade_report"}),
           ("what does the Balassa index of revealed comparative advantage measure?",
            {"trade_report"}),
           ("what is exchange rate pass-through?", {"trade_report"})],
}
# Measured 2026-12-12 on 200 documents: ar 21/21, en 20/21. Three questions per language were
# added with each of v2.3 (input-output), v2.4 (agricultural markets) and v2.5 (trade), with the
# floors raised each time to match what they measure rather than what would be comfortable. The
# one English miss is Kleinrock's conservation law, which now retrieves the agricultural-markets
# topic having previously retrieved robust optimisation — the miss is stable, its destination is
# not, which is what adding documents does to an IDF-weighted retriever. Recorded, not hidden.
_RETRIEVAL_FLOOR = {"ar": 20, "en": 19}


@pytest.mark.parametrize("lang", ["ar", "en"])
def test_the_offline_retriever_holds_its_measured_accuracy(lang):
    """A floor, not a target. Raising it is welcome; falling below it means the library or the
    retriever changed for the worse, which is otherwise invisible because a wrong retrieval
    still reads perfectly plausibly."""
    from analytics import ai_assistant as ai
    cases = _ACCEPT[lang]
    miss = [q for q, ok in cases
            if not ((h := ai.retrieve(q, lang, k=1)) and h[0]["id"].split(":")[0] in ok)]
    assert len(cases) - len(miss) >= _RETRIEVAL_FLOOR[lang], (
        f"{lang}: {len(cases) - len(miss)}/{len(cases)} retrieved a module that answers the "
        f"question, floor is {_RETRIEVAL_FLOOR[lang]}; misses: {miss}")
