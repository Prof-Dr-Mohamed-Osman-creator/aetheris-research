# ==========================================
# Aetheris Research - v2.0.9 tests: Bayesian optimisation, surrogates, SPO+, learned solving
# ==========================================
"""Each claim here is checked against something outside the module that makes it.

The Gaussian process goes against scikit-learn's, the acquisition functions against Monte Carlo
estimates of their own definitions, the decision oracle against brute-force enumeration, and the
SPO+ subgradient against the subgradient inequality itself. Two of the checks below exist
because they caught something: the `normalise` flag meant only half of what it said, and the
SPO+ loss was being computed in the minimisation convention on a maximisation problem — which
drove the loss to minus infinity, a provable impossibility, while still appearing to reduce
regret by 26%.
"""
from __future__ import annotations

import itertools

import numpy as np
import pytest
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, RBF
from scipy.spatial.distance import cdist

from analytics import aiopt as aio
from analytics import aiopt_report as aior
from analytics import meta as mhe
from analytics import spo
from tests.strict_render import assert_renders

KERNELS = [("matern52", lambda ls: Matern(length_scale=ls, nu=2.5)),
           ("matern32", lambda ls: Matern(length_scale=ls, nu=1.5)),
           ("rbf", lambda ls: RBF(length_scale=ls))]


# ==========================================================
# the Gaussian process, against scikit-learn's
# ==========================================================
@pytest.mark.parametrize("kind,skl", KERNELS)
@pytest.mark.parametrize("normalise", [False, True])
@pytest.mark.parametrize("n,d", [(12, 1), (25, 2), (40, 3), (60, 4)])
def test_the_posterior_matches_scikit_learns(kind, skl, normalise, n, d):
    """Mean, standard deviation and log marginal likelihood, hyperparameters fixed on both sides.

    The standard deviations agreed to 1e-10 while the means were out by up to 0.3 the first time
    this ran, which localised the fault exactly: the variance path does not involve y, the mean
    path does, and `normalise=False` was still centring the observations. A flag that means half
    of what it says is worse than no flag.
    """
    rng = np.random.default_rng(abs(hash((kind, normalise, n, d))) % (2 ** 31))
    X = rng.uniform(-2, 2, (n, d))
    y = 3.0 + 5.0 * np.sin(X.sum(1)) + 0.1 * rng.normal(size=n)
    Xs = rng.uniform(-2, 2, (30, d))
    amp, noise, ls = 1.3, 0.12, 0.7
    g = aio.GP(kind, normalise=normalise).fit(
        X, y, fixed=dict(amplitude=amp, noise=noise, length_scale=ls))
    mu, sd = g.predict(Xs)
    sk = GaussianProcessRegressor(kernel=ConstantKernel(amp ** 2, "fixed") * skl(ls),
                                  alpha=noise ** 2, optimizer=None,
                                  normalize_y=normalise).fit(X, y)
    m2, s2 = sk.predict(Xs, return_std=True)
    assert np.allclose(mu, m2, atol=1e-7), f"mean off by {np.max(np.abs(mu - m2)):.3e}"
    assert np.allclose(sd, s2, atol=1e-7), f"sd off by {np.max(np.abs(sd - s2)):.3e}"
    assert g.log_marginal_likelihood() == pytest.approx(
        float(sk.log_marginal_likelihood_value_), abs=1e-6)


def test_the_kernels_are_what_they_claim_to_be():
    """Against the published closed forms, which is cheaper than trusting the transcription."""
    rng = np.random.default_rng(1)
    A, B = rng.uniform(-2, 2, (7, 3)), rng.uniform(-2, 2, (5, 3))
    r = cdist(A / 0.8, B / 0.8)
    want = {"rbf": np.exp(-0.5 * r ** 2),
            "matern32": (1 + np.sqrt(3) * r) * np.exp(-np.sqrt(3) * r),
            "matern52": (1 + np.sqrt(5) * r + 5 * r ** 2 / 3) * np.exp(-np.sqrt(5) * r)}
    for kind, w in want.items():
        got = aio.kernel(A, B, kind, amplitude=1.7, length_scale=0.8)
        assert np.allclose(got, 1.7 ** 2 * w, atol=1e-12), kind


def test_a_kernel_matrix_is_positive_semidefinite():
    rng = np.random.default_rng(2)
    for kind in ("matern52", "matern32", "rbf"):
        X = rng.uniform(-3, 3, (40, 2))
        K = aio.kernel(X, X, kind, 1.0, 0.9)
        assert np.allclose(K, K.T, atol=1e-12)
        assert np.min(np.linalg.eigvalsh(K)) > -1e-8, kind


def test_the_posterior_is_exact_at_an_observation_with_no_noise():
    rng = np.random.default_rng(3)
    X = rng.uniform(-2, 2, (15, 2))
    y = np.sin(X.sum(1))
    g = aio.GP("matern52", normalise=False).fit(
        X, y, fixed=dict(amplitude=1.0, noise=1e-8, length_scale=0.8))
    mu, sd = g.predict(X)
    assert np.allclose(mu, y, atol=1e-5)
    assert np.max(sd) < 1e-3


def test_fitting_the_hyperparameters_beats_a_bad_fixed_choice():
    """The marginal likelihood is the quantity that trades fit against complexity, and the whole
    reason not to fix the hyperparameters by hand."""
    rng = np.random.default_rng(4)
    X = rng.uniform(-3, 3, (40, 2))
    y = np.sin(2 * X[:, 0]) + 0.5 * X[:, 1]
    free = aio.GP("matern52").fit(X, y, seed=1).log_marginal_likelihood()
    for bad in (0.01, 100.0):
        fixed = aio.GP("matern52").fit(
            X, y, fixed=dict(amplitude=1.0, noise=0.1, length_scale=bad)
        ).log_marginal_likelihood()
        assert free > fixed, f"fitting lost to a fixed length scale of {bad}"


def test_a_process_refuses_a_single_observation():
    with pytest.raises(ValueError):
        aio.GP().fit([[0.0]], [1.0])


def test_an_unknown_kernel_is_an_error():
    with pytest.raises(ValueError):
        aio.kernel([[0.0]], [[1.0]], "wendland")


# ==========================================================
# acquisition functions, against Monte Carlo estimates of their own definitions
# ==========================================================
@pytest.mark.parametrize("mu,sd,best", [(0.5, 1.0, 1.0), (2.0, 0.3, 1.0), (-1.0, 2.0, 0.0),
                                        (0.0, 0.05, 0.1), (5.0, 1.0, 0.0)])
def test_expected_improvement_is_the_expectation_it_claims_to_be(mu, sd, best):
    closed = -float(aio.acquisition([mu], [sd], best, "ei", xi=0.0)[0])
    rng = np.random.default_rng(abs(hash((mu, sd, best))) % (2 ** 31))
    mc = float(np.mean(np.maximum(0.0, best - rng.normal(mu, sd, 2_000_000))))
    assert closed == pytest.approx(mc, abs=5e-3), f"closed {closed} vs MC {mc}"


@pytest.mark.parametrize("mu,sd,best", [(0.5, 1.0, 1.0), (2.0, 0.3, 1.0), (-1.0, 2.0, 0.0)])
def test_probability_of_improvement_is_that_probability(mu, sd, best):
    closed = -float(aio.acquisition([mu], [sd], best, "pi", xi=0.0)[0])
    rng = np.random.default_rng(7)
    mc = float(np.mean(rng.normal(mu, sd, 2_000_000) < best))
    assert closed == pytest.approx(mc, abs=3e-3)


def test_expected_improvement_has_the_properties_it_must_have():
    ei = lambda m, s, b: -float(aio.acquisition([m], [s], b, "ei", xi=0.0)[0])
    assert ei(1.0, 0.0, 2.0) == pytest.approx(0.0, abs=1e-12), "no uncertainty, no improvement"
    assert ei(0.0, 2.0, 1.0) > ei(0.0, 1.0, 1.0), "EI must rise with uncertainty"
    assert ei(-1.0, 1.0, 1.0) > ei(0.0, 1.0, 1.0), "EI must rise as the mean falls"
    assert ei(0.0, 1.0, 1.0) >= 0.0


def test_the_lower_confidence_bound_is_linear_in_the_standard_deviation():
    got = aio.acquisition([2.0], [0.5], 0.0, "lcb", kappa=3.0)[0]
    assert float(got) == pytest.approx(2.0 - 3.0 * 0.5, abs=1e-12)


def test_an_unknown_acquisition_is_an_error():
    with pytest.raises(ValueError):
        aio.acquisition([0.0], [1.0], 0.0, "thompson")


# ==========================================================
# Bayesian optimisation
# ==========================================================
def test_the_budget_is_counted_in_evaluations_and_respected():
    p = mhe.problem("ackley", 3)
    for b in (20, 35, 50):
        assert aio.bayesopt(p, budget=b, seed=1)["evaluations"] <= b


def test_the_best_so_far_never_rises():
    p = mhe.problem("rastrigin", 2)
    d = aio.bayesopt(p, budget=30, seed=1)["design"]
    assert np.all(np.diff(d["best so far"].astype(float)) <= 1e-12)


def test_the_reported_best_is_in_the_design():
    p = mhe.problem("griewank", 3)
    r = aio.bayesopt(p, budget=30, seed=1)
    assert float(r["best"]) == pytest.approx(float(r["design"]["f"].min()), abs=1e-12)
    assert float(r["problem fn"](r["x"]) if callable(r.get("problem fn"))
                 else mhe.problem("griewank", 3)["fn"](r["x"])) == pytest.approx(
        float(r["best"]), rel=1e-9)


@pytest.mark.parametrize("name", ["sphere", "rosenbrock", "rastrigin", "ackley", "griewank",
                                  "schwefel"])
def test_bayesian_optimisation_beats_random_search_on_an_equal_budget(name):
    """The claim the method makes, on the budget where it is supposed to hold.

    Measured across the suite at 40 evaluations in three variables, it had the best median of
    five methods on all six functions. Here the comparison is against random search alone,
    because that is the baseline it must clear on every function rather than on most.
    """
    p = mhe.problem(name, 3)
    bo = float(np.median([aio.bayesopt(p, budget=40, seed=s)["best"] for s in (1, 2, 3)]))
    rnd = []
    for s in (1, 2, 3):
        rng = np.random.default_rng(s)
        X = rng.uniform(p["lo"], p["hi"], (40, 3))
        rnd.append(min(float(p["fn"](x)) for x in X))
    assert bo <= float(np.median(rnd)) + 1e-9, f"{name}: BO {bo:.5g} vs random {np.median(rnd):.5g}"


def test_the_initial_design_is_clamped_rather_than_allowed_to_eat_the_budget():
    """max(5, 2d) is 20 at ten variables, which at a budget of 20 leaves the model nothing.
    Defaulting into an exception is a defect; an explicit oversized request is the caller's."""
    p = mhe.problem("sphere", 10)
    r = aio.bayesopt(p, budget=20, seed=1)
    assert (r["design"]["stage"] == "initial").sum() <= 10
    assert any("clamped" in n for n in r["note"])
    with pytest.raises(ValueError):
        aio.bayesopt(p, budget=20, initial=20, seed=1)


def test_the_design_records_which_points_the_model_chose():
    p = mhe.problem("ackley", 2)
    d = aio.bayesopt(p, budget=30, seed=1)["design"]
    assert set(d["stage"].unique()) <= {"initial", "model-chosen"}
    assert (d["stage"] == "model-chosen").sum() > 0


def test_the_note_states_what_share_of_the_budget_went_on_the_design():
    p = mhe.problem("sphere", 2)
    r = aio.bayesopt(p, budget=24, seed=1)
    assert any("% of the budget" in n for n in r["note"])


# ==========================================================
# surrogates
# ==========================================================
@pytest.mark.parametrize("kind", ["multiquadric", "inverse", "gaussian", "linear", "cubic",
                                  "thin_plate"])
@pytest.mark.parametrize("d", [1, 3])
def test_an_interpolating_basis_reproduces_its_own_data(kind, d):
    """Adding 1e-10 of jitter to the diagonal looked harmless and left this at 4e-6 rather than
    1e-13, because a multiquadric system is badly conditioned and amplifies the regularisation
    by exactly that condition number. An interpolant that silently stops interpolating is worse
    than one that fails loudly, so there is no jitter and the conditioning is measured."""
    rng = np.random.default_rng(abs(hash((kind, d))) % (2 ** 31))
    X = rng.uniform(-2, 2, (18, d))
    y = 3 * np.sin(X.sum(1)) + 1
    m = aio._rbf_fit(X, y, kind=kind)
    tol = 1e-9 if m["condition"] < 1e12 else 1e-6      # double precision runs out past that
    assert m["interpolation error"] < tol, (
        f"{kind} d={d}: error {m['interpolation error']:.2e} at condition {m['condition']:.1e}")


@pytest.mark.parametrize("d", [2, 3, 4])
def test_the_quadratic_surrogate_recovers_a_quadratic_exactly(d):
    rng = np.random.default_rng(d)
    A = rng.normal(size=(d, d))
    A = A @ A.T
    bq, c0 = rng.normal(size=d), float(rng.normal())
    f = lambda x: float(x @ A @ x + bq @ x + c0)
    n = 3 * (1 + 2 * d + d * (d - 1) // 2)
    X = rng.uniform(-3, 3, (n, d))
    fit = aio._surr_fit(X, np.array([f(x) for x in X]), "quadratic", "multiquadric", 1)
    Xs = rng.uniform(-3, 3, (40, d))
    err = np.max(np.abs(aio._surr_predict(fit, Xs) - np.array([f(x) for x in Xs])))
    assert err < 1e-9, f"d={d}: worst error {err:.3e}"


def test_cross_validated_error_is_not_zero_for_an_interpolant():
    """The reason cross-validation is reported at all: in-sample fit for an interpolating
    surrogate is not a weak check, it is no check."""
    rng = np.random.default_rng(5)
    X = rng.uniform(-2, 2, (24, 2))
    y = np.sin(X[:, 0] * 3) + X[:, 1] ** 2
    assert aio._rbf_fit(X, y)["interpolation error"] < 1e-9
    assert aio._surr_cv(X, y, "rbf", "multiquadric", 6, 1)["rmse"] > 1e-3


@pytest.mark.parametrize("model", ["gp", "rbf", "quadratic", "forest"])
def test_a_surrogate_pays_for_its_own_optimum_with_a_real_evaluation(model):
    p = mhe.problem("rosenbrock", 2)
    r = aio.surrogate(p, budget=50, model=model, seed=1)
    h = r["rounds"]
    assert len(h) >= 1
    assert r["evaluations"] <= 50
    for _, row in h.iterrows():
        assert float(row["surrogate error there"]) == pytest.approx(
            float(row["function gave"]) - float(row["surrogate said"]), abs=1e-9)
    assert any("its own proposed optimum" in n.lower() for n in r["note"])


def test_the_surrogate_design_is_clamped_like_the_bayesian_one():
    p = mhe.problem("sphere", 10)
    r = aio.surrogate(p, budget=40, seed=1)
    assert r["evaluations"] <= 40
    with pytest.raises(ValueError):
        aio.surrogate(p, budget=40, initial=40, seed=1)


def test_an_unknown_surrogate_or_basis_is_an_error():
    with pytest.raises(ValueError):
        aio._surr_fit(np.zeros((4, 2)), np.zeros(4), "kriging", "multiquadric", 1)
    with pytest.raises(ValueError):
        aio._rbf_fit(np.zeros((4, 2)), np.zeros(4), kind="wendland")


def test_a_badly_conditioned_basis_says_so():
    """The Gaussian basis in one dimension reaches a condition number of 1e17, which is the
    limit of double arithmetic rather than a fault — but it must be stated, not hidden."""
    rng = np.random.default_rng(6)
    X = rng.uniform(-2, 2, (18, 1))
    m = aio._rbf_fit(X, 3 * np.sin(X.sum(1)) + 1, kind="gaussian")
    assert m["condition"] > 1e10
    p = mhe.problem("sphere", 1)
    r = aio.surrogate(p, budget=40, model="rbf", rbf="gaussian", seed=1)
    assert any("conditioned" in n for n in r["note"]) or m["interpolation error"] < 1e-9


# ==========================================================
# the decision problem and its oracle
# ==========================================================
def test_regret_against_an_exact_oracle_is_never_negative():
    """A decision taken under a prediction cannot beat one taken under the truth. A negative
    regret is not a good result but proof of a bug, so it is checked rather than assumed."""
    rng = np.random.default_rng(10)
    worst = 0.0
    for _ in range(60):
        n = int(rng.integers(3, 7))
        P = spo.Decision(A=rng.uniform(0.5, 3, (2, n)), b=rng.uniform(5, 20, 2),
                         upper=rng.uniform(2, 8, n))
        r = spo.regret(P, rng.normal(size=n), rng.normal(size=n))
        worst = min(worst, r["regret"])
        assert P.feasible(r["decision"])
    assert worst > -1e-9, f"most negative regret {worst:.3e}"


def test_a_perfect_prediction_gives_exactly_zero_regret():
    rng = np.random.default_rng(11)
    for _ in range(40):
        n = int(rng.integers(3, 8))
        P = spo.Decision(A=rng.uniform(0.5, 3, (2, n)), b=rng.uniform(5, 20, 2),
                         upper=rng.uniform(2, 8, n))
        c = rng.normal(size=n)
        assert abs(spo.regret(P, c, c)["regret"]) < 1e-9


@pytest.mark.parametrize("sense", ["min", "max"])
def test_the_integer_oracle_matches_enumeration(sense):
    rng = np.random.default_rng(12 if sense == "min" else 13)
    for _ in range(15):
        n = 6
        A = rng.uniform(1, 4, (1, n))
        b = np.array([rng.uniform(6, 14)])
        up = rng.integers(1, 4, n).astype(float)
        P = spo.Decision(A=A, b=b, upper=up, integer=True, sense=sense)
        c = rng.normal(size=n)
        vals = [float(c @ np.array(g)) for g in
                itertools.product(*[range(int(u) + 1) for u in up])
                if (A @ np.array(g) <= b + 1e-9).all()]
        want = min(vals) if sense == "min" else max(vals)
        assert P.solve(c)["value"] == pytest.approx(want, abs=1e-9)


def test_a_decision_problem_checks_its_own_arguments():
    with pytest.raises(ValueError):
        spo.Decision(A=np.zeros((2, 3)), b=np.zeros(3))
    with pytest.raises(ValueError):
        spo.Decision(n=3, lower=np.ones(3), upper=np.zeros(3))
    with pytest.raises(ValueError):
        spo.Decision(n=3, sense="minimise")
    with pytest.raises(ValueError):
        spo.Decision(n=3).solve(np.zeros(4))


# ==========================================================
# SPO+
# ==========================================================
def _small_problem(rng, n=4):
    return spo.Decision(A=rng.uniform(0.5, 2, (2, n)), b=rng.uniform(4, 9, 2),
                        upper=np.full(n, 5.0))


def test_the_spo_plus_subgradient_satisfies_the_subgradient_inequality():
    """L(q) >= L(p) + g'(q - p) for every q, which is what makes g a subgradient at p."""
    rng = np.random.default_rng(14)
    P = _small_problem(rng)
    n = P.n

    def loss(pv, c):
        wstar = P.solve_min(c)["w"]
        w = P.solve_min(2 * pv - c)["w"]
        return float((c - 2 * pv) @ w + 2 * pv @ wstar - c @ wstar)

    worst = 0.0
    for _ in range(300):
        c, pv = rng.normal(size=n), rng.normal(size=n)
        g = 2.0 * (P.solve_min(c)["w"] - P.solve_min(2 * pv - c)["w"])
        q = pv + rng.normal(size=n) * 0.5
        worst = min(worst, loss(q, c) - loss(pv, c) - g @ (q - pv))
    assert worst > -1e-9, f"worst violation {worst:.3e}"


def test_the_spo_plus_loss_is_non_negative_and_zero_at_a_perfect_prediction():
    rng = np.random.default_rng(15)
    P = _small_problem(rng)
    n = P.n

    def loss(pv, c):
        wstar = P.solve_min(c)["w"]
        w = P.solve_min(2 * pv - c)["w"]
        return float((c - 2 * pv) @ w + 2 * pv @ wstar - c @ wstar)

    assert max(abs(loss(c, c)) for c in rng.normal(size=(30, n))) < 1e-9
    assert min(loss(rng.normal(size=n), rng.normal(size=n)) for _ in range(200)) > -1e-9


@pytest.mark.parametrize("sense", ["min", "max"])
def test_the_training_loss_stays_non_negative_and_falls(sense):
    """The check that caught the real defect. The SPO+ loss is non-negative by construction, so
    a run that drives it to -213,230 is computing something else — in that case the minimisation
    formula applied to a maximisation problem. It still appeared to reduce regret by 26%, which
    is why the loss is watched rather than inferred from the regret column."""
    d = spo.demo("crops", n=160, seed=5)
    C = d["C"] if sense == "max" else -d["C"]
    P = spo.Decision(A=d["problem"].A, b=d["problem"].b, upper=d["problem"].upper, sense=sense)
    f = spo.spo_plus(d["X"][:110], C[:110], P, epochs=20, lr=0.05, seed=1)
    h = f["history"]["mean SPO+ loss"].astype(float).to_numpy()
    assert (h >= -1e-6).all(), f"the SPO+ loss went negative: {h.min():.4g}"
    assert h[-1] <= h[0] + 1e-9, f"the loss rose from {h[0]:.4g} to {h[-1]:.4g}"
    assert not f["note"], f["note"]


def test_the_two_senses_give_the_same_loss_because_they_are_the_same_problem():
    """Maximising c'w and minimising (-c)'w are one problem, so SPO+ must not distinguish them.
    This symmetry is what the sense-conversion bug broke."""
    d = spo.demo("crops", n=140, seed=5)
    out = []
    for sense in ("max", "min"):
        C = d["C"] if sense == "max" else -d["C"]
        P = spo.Decision(A=d["problem"].A, b=d["problem"].b, upper=d["problem"].upper,
                         sense=sense)
        out.append(spo.spo_plus(d["X"][:100], C[:100], P, epochs=15, lr=0.05, seed=1)["spo+ loss"])
    assert out[0] == pytest.approx(out[1], rel=1e-9), out


def test_spo_plus_checks_the_shape_of_what_it_is_given():
    rng = np.random.default_rng(16)
    P = _small_problem(rng)
    with pytest.raises(ValueError):
        spo.spo_plus(rng.normal(size=(20, 3)), rng.normal(size=(19, P.n)), P, epochs=2)
    with pytest.raises(ValueError):
        spo.spo_plus(rng.normal(size=(20, 3)), rng.normal(size=(20, P.n + 2)), P, epochs=2)


def test_two_stage_least_squares_is_the_least_squares_fit():
    rng = np.random.default_rng(17)
    X, C = rng.normal(size=(60, 3)), rng.normal(size=(60, 4))
    B = spo.two_stage(X, C, ridge=0.0)["B"]
    Z = np.column_stack([np.ones(60), X])
    assert np.allclose(B, np.linalg.lstsq(Z, C, rcond=None)[0], atol=1e-8)


@pytest.mark.parametrize("kind,sensitive", [("path", True), ("crops", False)])
def test_the_sensitivity_diagnostic_identifies_the_regime(kind, sensitive):
    """Whether SPO+ helps turns on whether the decision is sensitive to prediction error, and
    the already-optimal share measures that from the standard pipeline alone. Over seven seeds
    SPO+ won 7/7 on the path (45% already optimal) and 3/7 on the crops (70%)."""
    d = spo.demo(kind, n=200, seed=5)
    r = spo.compare(d["X"], d["C"], d["problem"], epochs=25, lr=0.05, seed=1)
    share = float(r["table"].set_index("pipeline").loc["two-stage",
                                                       "decisions already optimal %"])
    if sensitive:
        assert share < 60, f"the path demo should be the sensitive regime, got {share:.0f}%"
    else:
        assert share > 55, f"the crops demo should be the robust regime, got {share:.0f}%"


def test_spo_plus_reduces_regret_where_the_decision_is_sensitive():
    """Over seven seeds on the shortest path: 7/7 wins, median regret 1.33 against 1.76. Three
    seeds here, and a majority is required rather than every one, because a single split is a
    draw and this test should fail on a broken method rather than on an unlucky partition."""
    d = spo.demo("path", n=220, seed=5)
    wins = 0
    for sd in (1, 2, 3):
        t = spo.compare(d["X"], d["C"], d["problem"], epochs=30, lr=0.05,
                        seed=sd)["table"].set_index("pipeline")
        wins += float(t.loc["SPO+", "mean regret"]) < float(t.loc["two-stage", "mean regret"])
    assert wins >= 2, f"SPO+ won only {wins}/3 on the sensitive problem"


def test_the_comparison_reports_a_scale_corrected_error_as_well_as_the_raw_one():
    """SPO+ is invariant to positive rescaling of its predictions, so its raw MSE measures a
    level it never claimed to estimate. Here the raw figure was 133,286 against 0.47 and the
    corrected one 15.08 against 0.43 — a 35-fold difference, not a 280,000-fold one."""
    d = spo.demo("crops", n=200, seed=5)
    r = spo.compare(d["X"], d["C"], d["problem"], epochs=20, lr=0.05, seed=1)
    t = r["table"].set_index("pipeline")
    assert t.loc["SPO+", "MSE after best rescaling"] <= t.loc["SPO+", "prediction MSE"] + 1e-9
    assert any("invariant to any positive rescaling" in n for n in r["note"])


def test_rescaling_spo_plus_predictions_changes_no_decision():
    d = spo.demo("crops", n=160, seed=5)
    f = spo.spo_plus(d["X"][:110], d["C"][:110], d["problem"], epochs=15, lr=0.05, seed=1)
    P = spo.predict(f, d["X"][:30])
    for i in range(30):
        a = d["problem"].solve(P[i])["w"]
        b = d["problem"].solve(17.3 * P[i])["w"]
        assert np.allclose(a, b, atol=1e-6), i


def test_the_comparison_refuses_too_little_training_data():
    d = spo.demo("crops", n=160, seed=5)
    with pytest.raises(ValueError):
        spo.compare(d["X"][:5], d["C"][:5], d["problem"], test_fraction=0.9, epochs=2)


def test_an_unknown_demo_is_an_error():
    with pytest.raises(ValueError):
        spo.demo("portfolio")


# ==========================================================
# learning inside the solver
# ==========================================================
def _greedy(c, A, b, up):
    w = np.zeros(len(c))
    for j in np.argsort(c):
        while w[j] < up[j] and (A @ (w + np.eye(len(c))[j]) <= b).all():
            w[j] += 1
    return w


def test_an_objective_cutoff_never_changes_the_optimum():
    """SciPy's milp takes no incumbent, so what a warm start buys is obtained instead by adding
    c'x <= c'w as a cutoff — valid because the optimum is never worse than a feasible point."""
    rng = np.random.default_rng(20)
    agreed = 0
    for _ in range(25):
        n = 8
        c = -rng.uniform(1, 9, n)
        A = rng.uniform(1, 5, (2, n))
        b = rng.uniform(8, 25, 2)
        up = rng.integers(1, 4, n).astype(float)
        r = spo.warm_start(c, A, b, up, incumbent=_greedy(c, A, b, up))
        assert r.get("objectives agree") is not False, r["note"]
        agreed += r.get("objectives agree") is True
    assert agreed >= 20, f"only {agreed}/25 runs compared both objectives"


def test_the_milp_optimum_matches_enumeration():
    rng = np.random.default_rng(21)
    worst = 0.0
    for _ in range(15):
        n = 6
        c = -rng.uniform(1, 9, n)
        A = rng.uniform(1, 5, (1, n))
        b = np.array([rng.uniform(7, 16)])
        up = rng.integers(1, 4, n).astype(float)
        got = spo.warm_start(c, A, b, up)["objective"]
        best = min(float(c @ np.array(g)) for g in
                   itertools.product(*[range(int(u) + 1) for u in up])
                   if (A @ np.array(g) <= b + 1e-9).all())
        worst = max(worst, abs(got - best))
    assert worst < 1e-9, f"worst disagreement {worst:.3e}"


def test_an_infeasible_incumbent_is_detected_and_not_used():
    """A solver handed an infeasible point and not told so can return an objective better than
    the true optimum, which is the failure this guards."""
    rng = np.random.default_rng(22)
    n = 6
    c = -rng.uniform(1, 9, n)
    A = rng.uniform(1, 5, (1, n))
    r = spo.warm_start(c, A, np.array([10.0]), np.full(n, 3.0), incumbent=np.full(n, 3.0))
    assert r["incumbent feasible"] is False
    assert "warm objective" not in r
    assert any("not feasible" in n for n in r["note"])


def test_strong_branching_is_computed_exactly_and_the_cheap_scores_ranked_against_it():
    rng = np.random.default_rng(23)
    n = 14
    c = -rng.uniform(1, 9, n)
    A = rng.uniform(1, 5, (3, n))
    b = rng.uniform(10, 30, 3)
    r = spo.branch_scores(c, A, b, rng.integers(1, 5, n).astype(float))
    t = r["table"]
    assert (t["fractionality"].astype(float) > 0).all()
    assert (t["strong branching (exact)"].astype(float) > 0).all()
    if len(t) >= 3:
        cors = r["correlations"]["rank correlation with strong branching"].astype(float)
        assert cors.between(-1.0, 1.0).all()
        assert list(cors) == sorted(cors, reverse=True), "the correlations are not sorted"


def test_a_small_number_of_fractional_variables_is_flagged_rather_than_quoted():
    """A rank correlation on three points comes out at exactly 1.000 by chance often enough that
    quoting it without the count would be misleading."""
    rng = np.random.default_rng(24)
    for _ in range(12):
        n = 8
        r = spo.branch_scores(-rng.uniform(1, 9, n), rng.uniform(1, 5, (2, n)),
                              rng.uniform(10, 25, 2), rng.integers(1, 4, n).astype(float))
        if 0 < len(r["table"]) < 6:
            assert any("too few" in n or "nothing" in n for n in r["note"]), r["note"]
            return


def test_learned_constraints_report_both_kinds_of_error():
    rng = np.random.default_rng(25)
    X = rng.uniform(0, 10, (200, 3))
    ok = (X[:, 0] + X[:, 1] <= 12) & (X[:, 2] <= 7)
    r = spo.learn_constraints(X, ok)
    assert (X[ok].min(0) == r["lower"]).all() and (X[ok].max(0) == r["upper"]).all()
    assert r["excluded acceptable"] == 0, "a box hull cannot exclude an acceptable point"
    assert r["admitted unacceptable"] >= 0
    assert int(r["admits"].sum()) >= int(ok.sum())
    assert any("admits" in n for n in r["note"])


def test_learned_constraints_refuse_too_little_evidence():
    with pytest.raises(ValueError):
        spo.learn_constraints(np.zeros((4, 2)), [False, False, False, True])
    with pytest.raises(ValueError):
        spo.learn_constraints(np.zeros((4, 2)), [True, True])
    with pytest.raises(ValueError):
        spo.learn_constraints(np.zeros((4, 2)), [True, True, False, False], kind="hull")


# ==========================================================
# the reporters
# ==========================================================
_KW = dict(budget=40, initial=6, acquisition="ei", kernel="matern52", best=0.0114, gain=2.31,
           evaluations=40, model="rbf", design=12, rounds=4, rmse=0.4833, r2=0.9104,
           worst_error=170.7, folds=5, n=260, test=91, regret_spo=1.3285, regret_two=1.7648,
           mse_spo=15.0769, mse_two=0.425, scale=0.000604, optimal_share=45.0, agree=True,
           cold=-123.456, warm=-123.456, best_score="pseudocost", correlation=0.618,
           variables=11, excluded=0, admitted=33, infeasible=103, points=200)
TOPICS = ["bayes", "surrogate", "spo", "solver", "constraints"]


@pytest.mark.parametrize("topic", TOPICS)
@pytest.mark.parametrize("lang", ["en", "ar"])
def test_every_methodology_paragraph_is_written_and_cited(topic, lang):
    import re
    txt, refs = aior.methodology(topic, lang, **_KW)
    assert len(txt) > 400, f"{topic}/{lang} is too short"
    assert refs and set(refs) <= set(aior.REFS.values())
    for leak in ("None", "{", "}", "[", "]", "%s"):
        assert leak not in txt, f"{topic}/{lang} leaked {leak!r}"
    assert not re.search(r"\bnan\b", txt, re.IGNORECASE)


@pytest.mark.parametrize("topic", TOPICS)
def test_code_comes_in_all_three_languages(topic):
    c = aior.code(topic)
    assert set(c) == {"Python", "R", "Stata"}
    assert all(len(v) > 100 for v in c.values())


@pytest.mark.parametrize("topic", ["bayes", "surrogate", "spo", "solver"])
def test_the_python_code_offered_to_the_reader_actually_runs(topic):
    """The SPO+ snippet had the sign of the gradient step inverted, which showed up as SPO+
    coming out worse than the pipeline it is meant to beat. Code in a paper that runs but
    teaches the wrong thing is worse than code that does not run."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        exec(compile(aior.code(topic)["Python"], f"<{topic}>", "exec"), {})


def test_an_unknown_topic_is_an_error_rather_than_a_default_paragraph():
    with pytest.raises(KeyError):
        aior.methodology("nonesuch", "en")


def test_the_solver_paragraph_says_so_when_the_objectives_disagree():
    kw = dict(_KW)
    kw.update(agree=False, cold=-123.456, warm=-99.0)
    for lang, needle in (("en", "impossible"), ("ar", "مستحيل")):
        txt, _ = aior.methodology("solver", lang, **kw)
        assert needle in txt


# ==========================================================
# the page renders — strict rule, a swallowed error is a failure
# ==========================================================
SUBS = ["bayes", "surrogate", "spo", "solver", "constraints"]
_SMALL = dict(or_ai_b_n=20, or_ai_s_n=40, or_ai_p_n=120, or_ai_p_e=15)


@pytest.mark.parametrize("sub", SUBS)
@pytest.mark.parametrize("lang", ["en", "ar"])
@pytest.mark.parametrize("mode", [True, False])
def test_every_sub_page_renders_in_both_languages_and_both_modes(sub, lang, mode):
    assert_renders(lang, label=f"aiopt/{sub}/{mode}", nav="operations", or_page="aiopt",
                   or_mode=mode, or_ai_sub=sub, **_SMALL)


@pytest.mark.parametrize("model", ["gp", "rbf", "quadratic", "forest"])
def test_every_surrogate_renders(model):
    assert_renders(nav="operations", or_page="aiopt", or_ai_sub="surrogate", or_ai_s_m=model,
                   or_ai_s_n=40, or_ai_s_d=2)


@pytest.mark.parametrize("basis", ["multiquadric", "inverse", "gaussian", "linear", "cubic",
                                   "thin_plate"])
def test_every_radial_basis_renders(basis):
    assert_renders(nav="operations", or_page="aiopt", or_ai_sub="surrogate", or_ai_s_m="rbf",
                   or_ai_s_rb=basis, or_ai_s_n=40, or_ai_s_d=2)


@pytest.mark.parametrize("acq", ["ei", "pi", "lcb"])
@pytest.mark.parametrize("kernel", ["matern52", "matern32", "rbf"])
def test_every_acquisition_and_kernel_renders(acq, kernel):
    assert_renders(nav="operations", or_page="aiopt", or_ai_sub="bayes", or_ai_b_a=acq,
                   or_ai_b_k=kernel, or_ai_b_n=20, or_ai_b_d=2)


@pytest.mark.parametrize("kind", ["path", "crops"])
def test_both_decision_demonstrations_render(kind):
    assert_renders(nav="operations", or_page="aiopt", or_ai_sub="spo", or_ai_p_k=kind,
                   or_ai_p_n=120, or_ai_p_e=15)


@pytest.mark.parametrize("d", [2, 3, 5])
def test_the_learned_region_renders_at_every_dimension(d):
    assert_renders(nav="operations", or_page="aiopt", or_ai_sub="constraints", or_ai_c_d=d,
                   or_ai_c_n=150)
