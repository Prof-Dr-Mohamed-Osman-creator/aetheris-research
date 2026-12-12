"""v2.0.7 — robust counterparts, ambiguity sets, chance constraints and fuzzy programming.

Every counterpart here has a closed form, and the closed form is what makes the module checkable
rather than merely plausible: the box protection against enumeration over the box's vertices, the
budgeted one against the direct combinatorial maximum of its protection function, the Wasserstein
worst case against direct perturbation of the samples, the Chebyshev-Scarf bound against the
two-point distribution that attains it, and the Bertsimas-Sim violation bound against the
simulated rate. A robust model whose counterpart is wrong produces a feasible-looking answer that
is not robust, and nothing in the output says so unless it is checked.
"""
import itertools
import math

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import linprog

from analytics import fuzzy as fz
from analytics import robust as rb
from analytics import robust_report as rbr
from data import samples as smp
from tests.strict_render import assert_renders

RNG = np.random.default_rng(20_260_714)


def _problem(n=4, m=3, frac=0.7, rng=None):
    rng = rng or RNG
    c = rng.uniform(5, 30, n)
    A = rng.uniform(0.5, 4, (m, n))
    b = A.sum(axis=1) * rng.uniform(0.6, 1.4, m)
    Ah = A * rng.uniform(0, 0.3, (m, n)) * (rng.random((m, n)) < frac)
    return rb.Uncertain(c=c, A=A, b=b, A_hat=Ah, sense="max", upper=np.full(n, 50.0))


# ================================================================ the protection functions
def test_box_protection_equals_enumeration_over_the_vertices():
    """The worst case over a box is attained at a vertex, so it can be checked exhaustively."""
    worst = 0.0
    for _ in range(120):
        n = int(RNG.integers(2, 9))
        ah = RNG.uniform(0, 3, n)
        x = RNG.normal(0, 2, n)
        direct = max(float((np.array(d) * ah) @ x)
                     for d in itertools.product([-1, 1], repeat=n))
        u = rb.Uncertain(c=np.ones(n), A=[np.zeros(n)], b=[0.0], A_hat=[ah])
        worst = max(worst, abs(rb.protection(u, x, "box")[0] - direct))
    assert worst < 1e-12, worst


def test_ellipsoidal_protection_equals_its_closed_form_and_bounds_every_sample():
    worst = 0.0
    for _ in range(60):
        n = int(RNG.integers(2, 7))
        ah = RNG.uniform(0.2, 3, n)
        x = RNG.normal(0, 2, n)
        om = float(RNG.uniform(0.5, 3))
        u = rb.Uncertain(c=np.ones(n), A=[np.zeros(n)], b=[0.0], A_hat=[ah])
        got = rb.protection(u, x, "ellipsoidal", omega=om)[0]
        worst = max(worst, abs(got - om * float(np.linalg.norm(ah * x))))
        d = RNG.normal(size=(4000, n))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        assert float(np.max((d * om * ah) @ x)) <= got + 1e-9
    assert worst < 1e-12, worst


def test_budgeted_protection_equals_the_direct_combinatorial_maximum():
    worst = 0.0
    for _ in range(80):
        n = int(RNG.integers(2, 8))
        ah = RNG.uniform(0, 3, n)
        x = RNG.normal(0, 2, n)
        g = float(RNG.uniform(0, n))
        w = ah * np.abs(x)
        k = int(math.floor(g))
        best = -np.inf
        for S in itertools.combinations(range(n), min(k, n)):
            rest = [j for j in range(n) if j not in S]
            best = max(best, sum(w[j] for j in S)
                       + ((g - k) * max((w[j] for j in rest), default=0.0) if k < n else 0.0))
        u = rb.Uncertain(c=np.ones(n), A=[np.zeros(n)], b=[0.0], A_hat=[ah])
        worst = max(worst, abs(rb.protection(u, x, "budgeted", gamma=[g])[0] - best))
    assert worst < 1e-9, worst


def test_an_unknown_uncertainty_set_is_refused():
    u = _problem()
    with pytest.raises(ValueError, match="box"):
        rb.protection(u, np.ones(u.n), kind="pentagon")


# ================================================================ the counterparts
@pytest.mark.parametrize("kind,kw", [("box", {}), ("budgeted", {"gamma": 2.0}),
                                     ("ellipsoidal", {"omega": 1.0})])
def test_a_robust_solution_stays_feasible_for_every_realisation_in_its_own_set(kind, kw):
    """The central claim of the method, and the only one worth testing by simulation."""
    bad = 0
    checked = 0
    rng = np.random.default_rng(5)
    for _ in range(12):
        u = _problem(rng=rng)
        try:
            r = rb.robust(u, kind=kind, **kw)
        except ValueError:
            continue
        checked += 1
        for _ in range(200):
            if kind == "box":
                d = rng.choice([-1.0, 1.0], size=u.A.shape)
            elif kind == "ellipsoidal":
                d = rng.normal(size=u.A.shape)
                for i in range(u.m):
                    nz = np.linalg.norm(d[i])
                    if nz > 0:
                        d[i] = d[i] / nz * kw["omega"]
            else:
                d = np.zeros(u.A.shape)
                for i in range(u.m):
                    idx = np.nonzero(u.A_hat[i])[0]
                    if not len(idx):
                        continue
                    pick = rng.choice(idx, size=min(int(kw["gamma"]), len(idx)), replace=False)
                    d[i, pick] = rng.choice([-1.0, 1.0], size=len(pick))
            if ((u.A + d * u.A_hat) @ r["x"] > u.b + 1e-7).any():
                bad += 1
    assert checked >= 5 and bad == 0, (checked, bad)


def test_the_nominal_solution_is_infeasible_far_more_often_than_readers_expect():
    """The optimum of an LP sits on as many constraints as it has variables, so it is the point
    in the feasible region with the least room on every side at once."""
    rng = np.random.default_rng(9)
    rates = []
    for _ in range(12):
        u = _problem(rng=rng)
        x = rb.nominal(u)["x"]
        d = rng.uniform(-1, 1, size=(300, u.m, u.n))
        rates.append(float(np.mean([((u.A + d[k] * u.A_hat) @ x > u.b + 1e-7).any()
                                    for k in range(300)])))
    assert np.mean(rates) > 0.3, np.mean(rates)


def test_gamma_zero_is_the_nominal_problem_and_gamma_n_is_the_box():
    rng = np.random.default_rng(3)
    for _ in range(10):
        n = int(rng.integers(3, 6))
        c = rng.uniform(5, 30, n)
        A = rng.uniform(0.5, 4, (3, n))
        b = A.sum(axis=1) * rng.uniform(0.7, 1.3, 3)
        u = rb.Uncertain(c=c, A=A, b=b, A_hat=A * rng.uniform(0.05, 0.3, (3, n)),
                         sense="max", upper=np.full(n, 50.0))
        assert abs(rb.robust(u, "budgeted", gamma=0.0)["price %"]) < 1e-6
        assert abs(rb.robust(u, "budgeted", gamma=float(n))["price %"]
                   - rb.robust(u, "box")["price %"]) < 1e-6


def test_the_price_of_robustness_rises_monotonically_with_gamma():
    rng = np.random.default_rng(4)
    for _ in range(10):
        n = 4
        c = rng.uniform(5, 30, n)
        A = rng.uniform(0.5, 4, (3, n))
        b = A.sum(axis=1) * rng.uniform(0.7, 1.3, 3)
        u = rb.Uncertain(c=c, A=A, b=b, A_hat=A * rng.uniform(0.05, 0.3, (3, n)),
                         sense="max", upper=np.full(n, 50.0))
        p = [rb.robust(u, "budgeted", gamma=g)["price %"] for g in (0.0, 1.0, 2.0, 3.0, 4.0)]
        assert all(p[i] <= p[i + 1] + 1e-6 for i in range(len(p) - 1)), p


def test_the_ellipsoid_is_cheaper_than_the_box_only_when_it_is_inscribed_in_it():
    """The common claim that an ellipsoid is less conservative holds only at Ω ≤ 1. At Ω = √k it
    circumscribes the box and costs more, and the module's note says so."""
    rng = np.random.default_rng(3)
    checked = 0
    for _ in range(12):
        n = int(rng.integers(3, 6))
        c = rng.uniform(5, 30, n)
        A = rng.uniform(0.5, 4, (3, n))
        b = A.sum(axis=1) * rng.uniform(0.7, 1.3, 3)
        u = rb.Uncertain(c=c, A=A, b=b, A_hat=A * rng.uniform(0.05, 0.3, (3, n)),
                         sense="max", upper=np.full(n, 50.0))
        box = rb.robust(u, "box")["price %"]
        assert rb.robust(u, "ellipsoidal", omega=1.0)["price %"] <= box + 1e-6
        assert rb.robust(u, "ellipsoidal", omega=float(np.sqrt(n)))["price %"] >= box - 1e-6
        checked += 1
    assert checked >= 8


def test_no_declared_uncertainty_means_no_protection_and_the_module_says_so():
    u = _problem(frac=0.0)
    r = rb.robust(u, "box")
    assert abs(r["price of robustness"]) < 1e-9
    assert (r["table"]["protection"].abs() < 1e-12).all()
    assert any("no uncertainty was" in n or "deterministic problem" in n for n in r["note"])


def test_a_negative_half_width_or_a_bad_shape_is_refused():
    with pytest.raises(ValueError, match="cannot be negative"):
        rb.Uncertain(c=[1, 1], A=[[1, 1]], b=[1], A_hat=[[-0.1, 0]])
    with pytest.raises(ValueError, match="same shape"):
        rb.Uncertain(c=[1, 1], A=[[1, 1]], b=[1], A_hat=[[0.1]])
    with pytest.raises(ValueError, match="right-hand sides"):
        rb.Uncertain(c=[1, 1], A=[[1, 1]], b=[1, 2])


def test_the_ellipsoidal_counterpart_is_never_optimistic():
    """Every iterate of the outer linearisation satisfies the true conic constraint, so the
    reported solution can only be dearer than the exact conic optimum, never cheaper."""
    rng = np.random.default_rng(7)
    for _ in range(10):
        u = _problem(rng=rng)
        try:
            r = rb.robust(u, "ellipsoidal", omega=1.5)
        except ValueError:
            continue
        for i in range(u.m):
            lhs = float(u.A[i] @ r["x"] + 1.5 * np.linalg.norm(u.A_hat[i] * r["x"]))
            assert lhs <= u.b[i] + 1e-6, (i, lhs, u.b[i])


# ================================================================ the violation bound
@pytest.mark.parametrize("n", [5, 10, 20])
@pytest.mark.parametrize("gamma", [1.0, 2.0, 3.0, 5.0])
def test_the_bertsimas_sim_bound_is_never_exceeded_by_simulation(n, gamma):
    if gamma > n:
        pytest.skip("Γ cannot exceed n")
    bd = rb.violation_bound(n, gamma)
    beta = rb._beta(np.ones(n), gamma)
    d = RNG.choice([-1.0, 1.0], size=(40000, n))        # independent, symmetric
    rate = float(np.mean((d @ np.ones(n)) > beta + 1e-12))
    assert rate <= bd["bound"] + 1e-6, (rate, bd["bound"])
    assert abs(bd["bound"] - bd["approximation"]) < 0.05


def test_the_bound_falls_monotonically_with_gamma_and_is_a_probability():
    for n in (6, 15):
        prev = 1.1
        for g in np.linspace(0, n, 2 * n + 1):
            v = rb.violation_bound(n, g)["bound"]
            assert 0.0 <= v <= 1.0
            assert v <= prev + 1e-12
            prev = v


def test_gamma_can_be_read_off_a_risk_target_and_reports_what_it_delivers():
    for n in (10, 20, 40):
        for eps in (0.01, 0.05, 0.1):
            r = rb.gamma_for_risk(n, eps)
            assert r["achieved"] <= eps + 1e-9
            assert 0 <= r["gamma"] <= n
            smaller = rb.violation_bound(n, max(r["gamma"] - 0.05, 0.0))["bound"]
            assert smaller >= r["achieved"] - 1e-12


def test_an_unreachable_risk_target_is_reported_rather_than_promised():
    r = rb.gamma_for_risk(2, 0.001)
    assert r["gamma"] == 2.0
    assert r["achieved"] > 0.001
    assert any("cannot be driven lower" in n for n in r["note"])


# ================================================================ chance constraints
def test_the_normal_chance_constraint_delivers_the_violation_rate_it_promises():
    rng = np.random.default_rng(11)
    for eps in (0.01, 0.05, 0.2):
        n = 3
        c = rng.uniform(10, 40, n)
        mu = rng.uniform(1, 4, (1, n))
        sd = mu * 0.2
        b = [float(mu.sum() * 2)]
        r = rb.chance(c, mu, b, A_sd=sd, epsilon=eps, sense="max", upper=np.full(n, 20.0))
        draws = mu + rng.normal(0, 1, (20000, 1, n)) * sd
        rate = float(np.mean([(draws[k] @ r["x"] > np.array(b) + 1e-9).any()
                              for k in range(20000)]))
        assert abs(rate - eps) < 0.02, (eps, rate)


def test_the_distribution_free_multiplier_is_the_chebyshev_scarf_constant_and_is_tight():
    """It is attained by a two-point law with the same mean and variance, so it cannot be
    improved without assuming more than the moments."""
    for eps in (0.01, 0.05, 0.1, 0.25):
        k = math.sqrt((1 - eps) / eps)
        a, bb = math.sqrt((1 - eps) / eps), -math.sqrt(eps / (1 - eps))
        mean = eps * a + (1 - eps) * bb
        var = eps * a ** 2 + (1 - eps) * bb ** 2 - mean ** 2
        assert abs(mean) < 1e-12 and abs(var - 1) < 1e-12
        assert abs(a - k) < 1e-12                       # P(Y >= k) = eps exactly


def test_assuming_nothing_always_costs_more_margin_than_assuming_normality():
    for eps in (0.001, 0.01, 0.05, 0.2, 0.4):
        n = 3
        r_n = rb.chance(np.ones(n), [np.ones(n)], [10.0], A_sd=[np.full(n, 0.3)],
                        epsilon=eps, sense="max", upper=np.full(n, 20.0),
                        distribution="normal")
        r_a = rb.chance(np.ones(n), [np.ones(n)], [10.0], A_sd=[np.full(n, 0.3)],
                        epsilon=eps, sense="max", upper=np.full(n, 20.0), distribution="any")
        assert r_a["kappa"] > r_n["kappa"]
        assert r_a["objective"] <= r_n["objective"] + 1e-6


def test_the_joint_requirement_is_met_and_is_conservative():
    rng = np.random.default_rng(13)
    n, m = 3, 4
    c = rng.uniform(10, 40, n)
    mu = rng.uniform(1, 4, (m, n))
    sd = mu * 0.2
    b = mu.sum(axis=1) * 1.5
    eps = 0.1
    r = rb.chance(c, mu, b, A_sd=sd, epsilon=eps, sense="max", upper=np.full(n, 20.0),
                  joint=True)
    draws = mu + rng.normal(0, 1, (20000, m, n)) * sd
    rate = float(np.mean([(draws[k] @ r["x"] > b + 1e-9).any() for k in range(20000)]))
    assert rate <= eps + 1e-3, (rate, eps)
    assert abs(r["epsilon each"] - eps / m) < 1e-12
    assert any("Bonferroni" in n_ for n_ in r["note"])


def test_the_joint_version_is_stricter_than_the_individual_one():
    rng = np.random.default_rng(13)
    n, m = 3, 4
    c = rng.uniform(10, 40, n)
    mu = rng.uniform(1, 4, (m, n))
    b = mu.sum(axis=1) * 1.5
    ind = rb.chance(c, mu, b, A_sd=mu * 0.2, epsilon=0.1, sense="max",
                    upper=np.full(n, 20.0), joint=False)
    jnt = rb.chance(c, mu, b, A_sd=mu * 0.2, epsilon=0.1, sense="max",
                    upper=np.full(n, 20.0), joint=True)
    assert jnt["objective"] <= ind["objective"] + 1e-6


def test_a_non_symmetric_or_indefinite_covariance_is_refused():
    with pytest.raises(ValueError, match="not symmetric"):
        rb.chance([1, 1], [[1, 1]], [1.0], A_cov=[np.array([[1.0, 0.5], [0.2, 1.0]])],
                  upper=[5, 5])
    with pytest.raises(ValueError, match="positive semi-definite"):
        rb.chance([1, 1], [[1, 1]], [1.0], A_cov=[np.array([[1.0, 2.0], [2.0, 1.0]])],
                  upper=[5, 5])


def test_an_epsilon_above_a_half_is_refused_with_the_reason():
    with pytest.raises(ValueError, match="wrong side"):
        rb.chance([1], [[1]], [1.0], A_sd=[[0.1]], epsilon=0.7, upper=[5])


# ================================================================ distributionally robust
@pytest.mark.parametrize("norm,dual", [("1", "inf"), ("2", "2"), ("inf", "1")])
def test_the_wasserstein_worst_case_equals_direct_perturbation_of_the_samples(norm, dual):
    """sup over the ball of E[a'x] = sample mean + ρ‖x‖ in the dual norm. The budget is best
    spent entirely in one direction, which is what makes the direct check exact."""
    worst = 0.0
    for _ in range(40):
        n = int(RNG.integers(2, 6))
        N = int(RNG.integers(5, 30))
        S = RNG.normal(0, 1, (N, n))
        x = RNG.normal(0, 2, n)
        rho = float(RNG.uniform(0, 2))
        closed = S.mean(axis=0) @ x + rho * rb._dual_norm(x, dual)
        if norm == "2":
            d = x / max(np.linalg.norm(x), 1e-12)
        elif norm == "inf":
            d = np.sign(x)
        else:
            d = np.zeros(n)
            j = int(np.argmax(np.abs(x)))
            d[j] = np.sign(x[j])
        worst = max(worst, abs(closed - (S + rho * d).mean(axis=0) @ x))
    assert worst < 1e-10, worst


def test_the_wasserstein_penalty_is_the_dual_norm_of_the_decision():
    d = smp.uncertain_farm_demo()
    S = smp.uncertain_samples_demo()
    for norm, dual in (("1", "inf"), ("2", "2"), ("inf", "1")):
        r = rb.dro(d["margin"], S[:, 0, :], A_fixed=[np.ones(4)], b_fixed=[d["b"][1]],
                   radius=200.0, norm=norm, sense="max", upper=d["upper"])
        assert abs(r["penalty"] - 200.0 * rb._dual_norm(r["x"], dual)) < 1e-6
        assert r["dual norm"] == dual


def test_a_zero_radius_is_the_sample_average_problem_and_the_module_says_so():
    d = smp.uncertain_farm_demo()
    S = smp.uncertain_samples_demo()
    r = rb.dro(d["margin"], S[:, 0, :], A_fixed=[np.ones(4)], b_fixed=[d["b"][1]],
               radius=0.0, sense="max", upper=d["upper"])
    assert abs(r["penalty"]) < 1e-12
    assert any("nothing has been made robust" in n for n in r["note"])


def test_moment_ambiguity_without_an_epsilon_is_refused_with_the_reason():
    """It cannot move the worst-case expectation of a linear loss, and saying so is more useful
    than returning the sample mean under a longer name."""
    d = smp.uncertain_farm_demo()
    S = smp.uncertain_samples_demo()
    with pytest.raises(ValueError, match="equals the mean"):
        rb.dro(d["margin"], S[:, 0, :], kind="moment", b_fixed=[d["b"][0]])


def test_moment_ambiguity_uses_the_distribution_free_multiplier():
    d = smp.uncertain_farm_demo()
    S = smp.uncertain_samples_demo()
    r = rb.dro(d["margin"], S[:, 0, :], kind="moment", epsilon=0.05, b_fixed=[d["b"][0]],
               sense="max", upper=d["upper"])
    assert abs(r["kappa"] - math.sqrt(0.95 / 0.05)) < 1e-9
    assert r["kappa"] > r["kappa normal"]


def test_too_few_samples_or_a_bad_shape_is_refused():
    with pytest.raises(ValueError, match="Two samples"):
        rb.dro([1, 1], [[1.0, 1.0]], radius=0.1)
    with pytest.raises(ValueError, match="one coefficient per variable"):
        rb.dro([1, 1, 1], RNG.normal(size=(10, 2)), radius=0.1)


# ================================================================ sample average approximation
def test_the_sample_average_model_satisfies_exactly_the_share_it_was_asked_for():
    d = smp.uncertain_farm_demo()
    S = smp.uncertain_samples_demo()
    for eps in (0.02, 0.05, 0.1, 0.2):
        r = rb.saa(d["margin"], S, d["b"], epsilon=eps, sense="max", upper=d["upper"])
        assert r["satisfied"] >= r["required"], (eps, r["satisfied"], r["required"])
        assert r["required"] == int(math.ceil((1 - eps) * len(S)))


def test_the_objective_rises_as_more_scenarios_are_allowed_to_fail():
    d = smp.uncertain_farm_demo()
    S = smp.uncertain_samples_demo()
    objs = [rb.saa(d["margin"], S, d["b"], epsilon=e, sense="max",
                   upper=d["upper"])["objective"] for e in (0.02, 0.05, 0.1, 0.2, 0.35)]
    assert all(objs[i] <= objs[i + 1] + 1e-6 for i in range(len(objs) - 1)), objs


def test_the_big_m_sign_is_right_so_the_scenarios_are_actually_enforced():
    """With the sign inverted the M cancels, z = 0 becomes the relaxed state, and the cardinality
    row forces at most N - need scenarios to be ENFORCED. The model solves, reports a handsome
    objective, and is infeasible in every realisation — which no optimisation output reveals."""
    d = smp.uncertain_farm_demo()
    S = smp.uncertain_samples_demo()
    r = rb.saa(d["margin"], S, d["b"], epsilon=0.1, sense="max", upper=d["upper"])
    b = np.asarray(d["b"], float)
    ok = np.array([bool((S[k] @ r["x"] <= b + 1e-7).all()) for k in range(len(S))])
    assert ok.sum() >= r["required"]
    # and the objective must not exceed what a fully-enforced model could reach by much
    full = rb.saa(d["margin"], S, d["b"], epsilon=1e-6, sense="max", upper=d["upper"])
    assert r["objective"] <= full["objective"] * 1.5


def test_the_in_sample_rate_is_optimistic_against_held_out_scenarios():
    """The scenarios were the ones the solution was fitted to satisfy, so the in-sample rate is
    biased upward in expectation. It is a tendency rather than a theorem — a single split can go
    either way — so it is tested across several splits and the claim is about the average."""
    d = smp.uncertain_farm_demo()
    b = np.asarray(d["b"], float)
    gaps = []
    for seed in range(6):
        S = smp.uncertain_samples_demo(draws=200, seed=1000 + seed)
        train, test = S[:120], S[120:]
        r = rb.saa(d["margin"], train, d["b"], epsilon=0.1, sense="max", upper=d["upper"])
        inn = 1.0 - r["rate"]
        out = float(np.mean([bool((test[k] @ r["x"] > b + 1e-7).any())
                             for k in range(len(test))]))
        gaps.append(out - inn)
        assert any("optimistically biased" in n for n in r["note"])
    assert float(np.mean(gaps)) > -0.02, gaps        # out of sample is no better, on average


def test_unbounded_variables_are_refused_because_the_big_m_would_be_infinite():
    d = smp.uncertain_farm_demo()
    S = smp.uncertain_samples_demo(draws=20)
    with pytest.raises(ValueError, match="finite upper bounds"):
        rb.saa(d["margin"], S, d["b"], epsilon=0.1, sense="max")


# ================================================================ the five-way comparison
def test_the_comparison_tests_every_solution_on_the_same_fresh_realisations():
    d = smp.uncertain_farm_demo()
    u = rb.Uncertain(c=d["margin"], A=d["A"], b=d["b"], A_hat=d["A_hat"], sense="max",
                     names=d["crops"], rows=d["rows"], upper=d["upper"])
    S = smp.uncertain_samples_demo()
    r = rb.compare(u, samples=S, epsilon=0.1, gamma=2.0, omega=1.0, draws=1500)
    t = r["table"].set_index("approach")
    assert {"deterministic", "box", "budgeted", "ellipsoidal", "sample average"} <= set(t.index)
    # the box solution is robust over the whole box, so it must never be infeasible
    assert t.loc["box", "violated %"] < 1e-9
    # and the deterministic one must do worse on feasibility while doing better on the objective
    assert t.loc["deterministic", "violated %"] > t.loc["box", "violated %"]
    assert t.loc["deterministic", "objective"] >= t.loc["box", "objective"] - 1e-6


def test_the_frontier_is_monotone_the_way_the_subject_says_it_should_be():
    """More objective, more violation. A point that beats another on both would mean one of the
    counterparts is wrong."""
    d = smp.uncertain_farm_demo()
    u = rb.Uncertain(c=d["margin"], A=d["A"], b=d["b"], A_hat=d["A_hat"], sense="max",
                     upper=d["upper"])
    r = rb.compare(u, epsilon=0.1, gamma=2.0, omega=1.0, draws=2000)
    t = r["table"].dropna(subset=["objective", "violated %"]).sort_values("objective")
    v = t["violated %"].to_numpy()
    assert all(v[i] <= v[i + 1] + 1.5 for i in range(len(v) - 1)), t


# ================================================================ fuzzy programming
def test_lambda_equals_the_least_satisfied_membership():
    rng = np.random.default_rng(17)
    checked = 0
    for _ in range(40):
        n = int(rng.integers(2, 5))
        m = int(rng.integers(2, 5))
        c = rng.uniform(5, 30, n)
        A = rng.uniform(0.5, 4, (m, n))
        b = A.sum(axis=1) * rng.uniform(0.6, 1.3, m)
        p = b * rng.uniform(0.05, 0.4, m)
        try:
            r = fz.soft(c, A, b, p, sense="max", upper=np.full(n, 30.0))
        except ValueError:
            continue
        checked += 1
        mn = float(min(r["table"]["satisfaction"].min(), r["objective satisfaction"]))
        assert abs(r["lambda"] - mn) < 1e-6, (r["lambda"], mn)
    assert checked >= 20


def test_zero_tolerances_reproduce_the_crisp_optimum_exactly():
    """With every band collapsed the objective's membership row disappears, and maximising λ
    alone then asks only for feasibility — it returned an arbitrary vertex until the second
    phase was added."""
    rng = np.random.default_rng(19)
    worst = 0.0
    checked = 0
    for _ in range(30):
        n = int(rng.integers(2, 5))
        m = int(rng.integers(2, 5))
        c = rng.uniform(5, 30, n)
        A = rng.uniform(0.5, 4, (m, n))
        b = A.sum(axis=1)
        try:
            r = fz.soft(c, A, b, np.zeros(m), sense="max", upper=np.full(n, 30.0))
        except ValueError:
            continue
        checked += 1
        crisp = linprog(-c, A_ub=A, b_ub=b, bounds=[(0, 30)] * n)
        worst = max(worst, abs(r["objective"] - (-crisp.fun)))
    assert checked >= 15 and worst < 1e-8, worst


def test_the_same_holds_for_minimisation_with_greater_than_rows():
    rng = np.random.default_rng(23)
    worst = 0.0
    checked = 0
    for _ in range(20):
        n, m = 3, 3
        c = rng.uniform(5, 30, n)
        A = rng.uniform(0.5, 4, (m, n))
        b = A.sum(axis=1) * 0.8
        try:
            r = fz.soft(c, A, b, np.zeros(m), sense="min", rel=[">="] * m,
                        upper=np.full(n, 30.0))
        except ValueError:
            continue
        crisp = linprog(c, A_ub=-A, b_ub=-b, bounds=[(0, 30)] * n)
        if crisp.success:
            checked += 1
            worst = max(worst, abs(r["objective"] - crisp.fun))
    assert checked >= 10 and worst < 1e-8, worst


def test_the_objective_lies_inside_the_band_derived_from_two_crisp_solves():
    rng = np.random.default_rng(29)
    checked = 0
    for _ in range(40):
        n = int(rng.integers(2, 5))
        m = int(rng.integers(2, 5))
        c = rng.uniform(5, 30, n)
        A = rng.uniform(0.5, 4, (m, n))
        b = A.sum(axis=1) * rng.uniform(0.7, 1.2, m)
        p = b * rng.uniform(0.1, 0.5, m)
        try:
            r = fz.soft(c, A, b, p, sense="max", upper=np.full(n, 30.0))
        except ValueError:
            continue
        checked += 1
        assert r["z_lower"] - 1e-7 <= r["objective"] <= r["z_upper"] + 1e-7
    assert checked >= 20


def test_lambda_never_falls_as_the_tolerances_grow():
    rng = np.random.default_rng(31)
    for _ in range(12):
        n = m = 3
        c = rng.uniform(5, 30, n)
        A = rng.uniform(0.5, 4, (m, n))
        b = A.sum(axis=1) * 0.9
        sw = fz.tolerance_sweep(c, A, b, b * 0.2, scale=np.linspace(0.2, 2.0, 8), sense="max",
                                upper=np.full(n, 30.0))
        lam = sw["table"]["lambda"].dropna().to_numpy()
        assert all(lam[i] <= lam[i + 1] + 1e-7 for i in range(len(lam) - 1)), lam


def test_a_negative_tolerance_or_an_equality_row_is_refused():
    with pytest.raises(ValueError, match="cannot be negative"):
        fz.soft([1, 1], [[1, 1]], [1.0], [-0.1], upper=[5, 5])
    with pytest.raises(ValueError, match="no slack to soften"):
        fz.soft([1, 1], [[1, 1]], [1.0], [0.1], rel=["="], upper=[5, 5])


# ---------------------------------------------------------------- alpha cuts
def test_alpha_cuts_close_onto_the_crisp_optimum_at_alpha_one():
    """The only cheap test of an α-cut implementation there is: at α = 1 every fuzzy number
    collapses to its modal value, so both ends must equal the crisp optimum."""
    rng = np.random.default_rng(37)
    worst = 0.0
    for _ in range(30):
        n = int(rng.integers(2, 5))
        m = int(rng.integers(2, 4))
        Am = rng.uniform(0.5, 4, (m, n))
        sp = Am * rng.uniform(0.05, 0.3, (m, n))
        bm = Am.sum(axis=1) * rng.uniform(0.8, 1.2, m)
        bs = bm * rng.uniform(0.05, 0.25, m)
        c = rng.uniform(5, 30, n)
        r = fz.alpha_cuts(c, Am - sp, Am, Am + sp, bm - bs, bm, bm + bs,
                          alphas=[0.0, 0.5, 1.0], sense="max", upper=np.full(n, 30.0))
        a1 = r["table"][np.isclose(r["table"]["alpha"], 1.0)].iloc[0]
        worst = max(worst, abs(a1["pessimistic"] - r["crisp"]),
                    abs(a1["optimistic"] - r["crisp"]))
    assert worst < 1e-8, worst


def test_the_band_narrows_as_confidence_rises_and_brackets_the_crisp_value():
    rng = np.random.default_rng(41)
    for _ in range(20):
        n, m = 3, 3
        Am = rng.uniform(0.5, 4, (m, n))
        sp = Am * 0.2
        bm = Am.sum(axis=1)
        c = rng.uniform(5, 30, n)
        r = fz.alpha_cuts(c, Am - sp, Am, Am + sp, bm * 0.85, bm, bm * 1.15,
                          alphas=np.linspace(0, 1, 6), sense="max", upper=np.full(n, 30.0))
        t = r["table"].dropna(subset=["width"])
        w = t["width"].to_numpy()
        assert all(w[i] >= w[i + 1] - 1e-7 for i in range(len(w) - 1)), w
        assert (t["pessimistic"] <= r["crisp"] + 1e-7).all()
        assert (t["optimistic"] >= r["crisp"] - 1e-7).all()


def test_an_inverted_triangular_number_is_refused():
    with pytest.raises(ValueError, match="low ≤ modal ≤ high"):
        fz.alpha_cuts([1, 1], [[2, 2]], [[1, 1]], [[3, 3]], [1.0], [1.0], [1.0], upper=[5, 5])
    with pytest.raises(ValueError, match="low ≤ modal ≤ high"):
        fz.alpha_cuts([1, 1], [[1, 1]], [[2, 2]], [[3, 3]], [2.0], [1.0], [3.0], upper=[5, 5])


def test_an_alpha_outside_zero_one_is_refused():
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        fz.alpha_cuts([1], [[1]], [[1]], [[1]], [1.0], [1.0], [1.0], alphas=[1.5], upper=[5])


# ================================================================ the demo
def test_the_demo_nominal_plan_sits_on_several_constraints_and_fails_often():
    """Which is the lesson of the section, and a demo where the nominal plan happens to be safe
    would make it invisible."""
    d = smp.uncertain_farm_demo()
    u = rb.Uncertain(c=d["margin"], A=d["A"], b=d["b"], A_hat=d["A_hat"], sense="max",
                     names=d["crops"], rows=d["rows"], upper=d["upper"])
    nom = rb.nominal(u)
    tight = int((nom["slack"]["slack"] / np.maximum(np.abs(u.b), 1.0) < 1e-9).sum())
    assert tight >= 2, tight
    r = rb.compare(u, epsilon=0.1, gamma=2.0, omega=1.0, draws=2000)
    det = r["table"].set_index("approach").loc["deterministic", "violated %"]
    assert det > 40, det


def test_the_demo_sample_is_skewed_so_a_box_cannot_represent_it():
    S = smp.uncertain_samples_demo()
    d = smp.uncertain_farm_demo()
    A = np.asarray(d["A"], float)
    Ah = np.asarray(d["A_hat"], float)
    z = (S[:, 0, :] - A[0]) / np.maximum(Ah[0], 1e-12)
    assert abs(float(pd.Series(z.ravel()).skew())) > 0.3
    assert float(z.max()) <= 1.0 + 1e-9 and float(z.min()) >= -1.0 - 1e-9


def test_the_demo_fuzzy_problem_gives_a_usable_lambda():
    d = smp.uncertain_farm_demo()
    r = fz.soft(d["margin"], d["A"], d["b"], d["tolerances"], sense="max", names=d["crops"],
                rows=d["rows"], upper=d["upper"])
    assert 0.05 < r["lambda"] < 0.95, r["lambda"]
    assert r["z_upper"] > r["z_lower"]


# ================================================================ reporting
TOPICS = ["robust", "bound", "chance", "dro", "saa", "compare", "soft", "alphacuts", "sweep"]
ARGS = {
    "robust": dict(kind="budgeted", objective=1.6e7, nominal_obj=1.8e7, price=2e6, pct=11.0,
                   gamma=2.0, n_uncertain=8, tight=2),
    "bound": dict(n=8, gamma=2.0, bound=0.144, approximation=0.138, target=0.15,
                  achieved=0.144),
    "chance": dict(epsilon=0.05, epsilon_each=0.05, joint=False, m=3, kappa=1.645,
                   kappa_normal=1.645, kappa_any=4.359, distribution="normal"),
    "dro": dict(kind="wasserstein", radius=200.0, norm="2", dual="2", samples=120,
                sample_mean=1.8e7, penalty=4e5, worst=1.76e7),
    "saa": dict(n_scenarios=120, satisfied=108, required=108, rate=0.9, epsilon=0.1,
                big_m=6.2e5, objective=1.7e7, out_of_sample=0.2),
    "compare": dict(draws=2000, det_obj=1.82e7, det_viol=74.7, best_safe="box",
                    best_safe_obj=1.59e7, price=2.26e6, partial=2),
    "soft": dict(lam=0.55, objective=1.86e7, z_lower=1.82e7, z_upper=1.89e7,
                 obj_satisfaction=0.55, worst_constraint="water", worst_satisfaction=0.55, m=4),
    "alphacuts": dict(crisp=1.82e7, width0=5.4e6, relative=29.7, gap1=0.0, levels=6,
                      infeasible=0),
    "sweep": dict(low=1.82e7, high=1.95e7, steep=True, saturates_at=1.5),
}


@pytest.mark.parametrize("topic", TOPICS)
@pytest.mark.parametrize("lang", ["en", "ar"])
def test_every_topic_has_a_methodology_paragraph_with_distinct_references(topic, lang):
    text, refs = rbr.methodology(topic, lang, **ARGS[topic])
    assert len(text) > (700 if lang == "en" else 450), (topic, lang, len(text))
    assert refs and len(set(refs)) == len(refs)


@pytest.mark.parametrize("topic", TOPICS)
def test_a_reporter_told_nothing_degrades_instead_of_crashing(topic):
    for lang in ("en", "ar"):
        text, refs = rbr.methodology(topic, lang)
        assert len(text) > 150 and refs


@pytest.mark.parametrize("topic", TOPICS)
def test_the_arabic_paragraph_is_arabic(topic):
    ar, _ = rbr.methodology(topic, "ar", **ARGS[topic])
    letters = [c for c in ar if c.isalpha()]
    arabic = [c for c in letters if "؀" <= c <= "ۿ"]
    assert len(arabic) / len(letters) > 0.85


@pytest.mark.parametrize("topic", TOPICS)
def test_code_keys_are_capitalised_so_the_ui_can_label_and_highlight_them(topic):
    c = rbr.code(topic)
    assert set(c) == {"Python", "R", "Stata"}
    assert all(len(v) > 300 for v in c.values())


def test_the_reporters_declare_their_keywords_instead_of_swallowing_them():
    import inspect
    for name in ("_rob", "_bnd", "_chc", "_dro", "_saa", "_cmp", "_sft", "_acut", "_swp"):
        sig = inspect.signature(getattr(rbr, name))
        assert not any(p.kind is p.VAR_KEYWORD for p in sig.parameters.values()), name


# ================================================================ the page
SUBS = ["robust", "chance", "dro", "sample", "fuzzy", "compare"]


@pytest.mark.parametrize("sub", SUBS)
@pytest.mark.parametrize("lang,mode", [("en", "guided"), ("ar", "expert")])
def test_each_sub_page_renders_without_the_guard_catching_anything(sub, lang, mode):
    assert_renders(lang, label=f"robust/{sub}/{mode}", nav="operations", or_page="robust",
                   or_mode=mode, or_rb_sub=sub)


@pytest.mark.parametrize("kind", ["box", "budgeted", "ellipsoidal"])
def test_every_uncertainty_set_renders(kind):
    assert_renders(nav="operations", or_page="robust", or_rb_sub="robust", or_rb_r_k=kind)


@pytest.mark.parametrize("which", ["wasserstein", "moment"])
def test_both_ambiguity_sets_render_without_an_error_message(which):
    at = assert_renders(nav="operations", or_page="robust", or_rb_sub="dro", or_rb_d_k=which)
    assert not at.error, [e.value[:160] for e in at.error]


def test_the_wing_lists_every_model_it_dispatches_including_the_robust_page():
    import re
    from pathlib import Path
    src = (Path(__file__).resolve().parents[1] / "analytics" / "or_ui.py").read_text()
    listed = re.search(r"pages = \[(.*?)\]", src, re.S).group(1)
    names = re.findall(r'"([a-z]+)"', listed)
    assert "robust" in names
    disp = re.search(r'\{"lp": _lp_page.*?\}\[page\]', src, re.S).group(0)
    assert sorted(names) == sorted(re.findall(r'"([a-z]+)": _', disp))
