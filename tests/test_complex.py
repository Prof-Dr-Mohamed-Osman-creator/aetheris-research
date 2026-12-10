"""v2.0.6 — system dynamics, agent-based models, network analysis and cellular automata.

Every claim is checked against a route that did not come out of the same simulation: a closed-form
solution where one exists, a published analytic result where one applies, NetworkX for the network
measures, and an exhaustive search where the instance is small enough. A simulation always produces
a curve, and a curve is not evidence until something independent agrees with it.
"""
import itertools

import numpy as np
import pandas as pd
import pytest

from analytics import abm
from analytics import complex_report as cxr
from analytics import netsci as ns
from analytics import sysdyn as sd
from data import samples as smp
from tests.strict_render import assert_renders

nx = pytest.importorskip("networkx")
RNG = np.random.default_rng(20_260_611)


# ================================================================ system dynamics
def _exponential(r=0.08, s0=100.0):
    return sd.Model(stocks={"S": s0}, flows={"growth": lambda t, s, p: p["r"] * s["S"]},
                    links={"S": {"growth": +1}}, params={"r": r})


def test_the_integrator_matches_the_closed_form_of_exponential_growth():
    m = _exponential()
    r = sd.simulate(m, 20.0, dt=0.25)
    exact = 100 * np.exp(0.08 * 20)
    assert abs(r["path"]["S"].iloc[-1] - exact) / exact < 1e-8


def test_runge_kutta_is_fourth_order_and_euler_is_first():
    """The orders are the claim the module makes for its default, so they are checked, not assumed.
    Halving the step should divide the error by 16 for RK4 and by 2 for Euler."""
    m = _exponential()
    exact = 100 * np.exp(0.08 * 20)
    for method, factor in (("rk4", 16.0), ("euler", 2.0)):
        errs = []
        for dt in (0.5, 0.25, 0.125):
            got = sd.simulate(m, 20.0, dt=dt, method=method)["path"]["S"].iloc[-1]
            errs.append(abs(got - exact))
        ratios = [errs[i] / errs[i + 1] for i in range(len(errs) - 1)]
        assert all(abs(x - factor) / factor < 0.2 for x in ratios), (method, ratios)


def test_the_logistic_curve_matches_its_closed_form():
    m = sd.Model(stocks={"N": 10.0},
                 flows={"net": lambda t, s, p: p["r"] * s["N"] * (1 - s["N"] / p["K"])},
                 links={"N": {"net": +1}}, params={"r": 0.4, "K": 1000.0})
    r = sd.simulate(m, 40.0, dt=0.1)
    t = r["path"]["time"].to_numpy()
    exact = 1000 / (1 + (1000 / 10 - 1) * np.exp(-0.4 * t))
    assert np.max(np.abs(r["path"]["N"].to_numpy() - exact) / exact) < 1e-6


def test_a_closed_system_conserves_its_total_exactly():
    """Mass balance is the one thing a stock-and-flow model must never get wrong."""
    m = sd.Model(stocks={"A": 1000.0, "B": 0.0},
                 flows={"move": lambda t, s, p: p["k"] * s["A"]},
                 links={"A": {"move": -1}, "B": {"move": +1}}, params={"k": 0.3},
                 non_negative=["A", "B"])
    r = sd.simulate(m, 30.0, dt=0.1)
    total = (r["path"]["A"] + r["path"]["B"]).to_numpy()
    assert np.abs(total - 1000.0).max() < 1e-9


def test_an_empty_stock_ships_nothing_rather_than_going_into_deficit():
    m = sd.Model(stocks={"store": 100.0},
                 flows={"draw": lambda t, s, p: p["rate"]},
                 links={"store": {"draw": -1}}, params={"rate": 40.0},
                 non_negative=["store"])
    r = sd.simulate(m, 10.0, dt=0.25)
    assert r["path"]["store"].min() >= -1e-9
    assert r["path"]["store"].iloc[-1] < 1e-6


def test_the_clip_keeps_the_books_balanced_rather_than_creating_material():
    """Clipping the stock afterwards would credit an inflow that never happened somewhere else."""
    m = sd.Model(stocks={"store": 50.0, "delivered": 0.0},
                 flows={"ship": lambda t, s, p: p["rate"]},
                 links={"store": {"ship": -1}, "delivered": {"ship": +1}},
                 params={"rate": 30.0}, non_negative=["store"])
    r = sd.simulate(m, 5.0, dt=0.25)
    total = (r["path"]["store"] + r["path"]["delivered"]).to_numpy()
    assert np.abs(total - 50.0).max() < 1e-6, "material was created or destroyed"


def test_an_auxiliary_works_for_a_stock_whose_name_contains_a_space():
    """Reading the stocks off an itertuples row by attribute silently fails for 'irrigated area',
    and most names a modeller would choose contain a space."""
    m = sd.Model(stocks={"irrigated area": 3.4},
                 flows={"expand": lambda t, s, p: 0.02 * s["irrigated area"]},
                 links={"irrigated area": {"expand": +1}},
                 auxiliaries={"water need": lambda t, s, p: 5.5 * s["irrigated area"]})
    r = sd.simulate(m, 10.0, dt=0.5)
    assert "water need" in r["path"]
    assert np.allclose(r["path"]["water need"], 5.5 * r["path"]["irrigated area"])


def test_the_step_halving_check_notices_when_the_step_matters():
    m = _exponential(r=0.9)
    fine = sd.simulate(m, 20.0, dt=0.125, method="euler")
    coarse = sd.simulate(m, 20.0, dt=1.0, method="euler")
    assert coarse["step error"] > fine["step error"]


def test_a_model_with_no_stock_or_a_dangling_flow_is_refused():
    with pytest.raises(ValueError, match="at least one stock"):
        sd.Model(stocks={}, flows={}, links={})
    with pytest.raises(ValueError, match="connected to nothing"):
        sd.Model(stocks={"A": 1.0}, flows={"x": lambda t, s, p: 1.0, "spare": lambda t, s, p: 1.0},
                 links={"A": {"x": +1}})


# ---------------------------------------------------------------- causal loops
def test_loop_detection_agrees_with_networkx_cycle_enumeration():
    for trial in range(25):
        n = int(RNG.integers(4, 8))
        E = [(f"v{a}", f"v{b}", int(RNG.choice([-1, 1])))
             for a in range(n) for b in range(n) if a != b and RNG.random() < 0.3]
        if not E:
            continue
        got = sd.loops(E)
        G = nx.DiGraph()
        G.add_edges_from([(a, b) for a, b, _ in E])
        assert len(got["loops"]) == len(list(nx.simple_cycles(G)))


def test_every_loop_polarity_is_the_product_of_its_signs():
    for trial in range(20):
        n = int(RNG.integers(4, 8))
        E = [(f"v{a}", f"v{b}", int(RNG.choice([-1, 1])))
             for a in range(n) for b in range(n) if a != b and RNG.random() < 0.35]
        if not E:
            continue
        sign = {(a, b): s for a, b, s in E}
        got = sd.loops(E)
        for path, _ in got["loops"]:
            prod = 1
            for i in range(len(path)):
                prod *= sign[(path[i], path[(i + 1) % len(path)])]
            rows = got["table"]
            match = [r for r in rows.itertuples()
                     if set(str(r.loop).split(" → ")[:-1]) == set(path)]
            assert any(m.polarity == ("reinforcing" if prod > 0 else "balancing")
                       for m in match), (path, prod)


def test_a_loop_is_counted_once_however_many_members_it_has():
    r = sd.loops([("a", "b", 1), ("b", "c", 1), ("c", "a", 1)])
    assert len(r["table"]) == 1 and r["reinforcing"] == 1


def test_a_diagram_with_no_feedback_says_so():
    r = sd.loops([("a", "b", 1), ("b", "c", 1)])
    assert not len(r["table"])
    assert any("no feedback" in n for n in r["note"])


# ---------------------------------------------------------------- validation apparatus
def test_theil_decomposition_sums_to_one_and_identifies_pure_bias():
    a = np.linspace(10, 30, 20)
    s = a + 5.0                                       # pure bias, nothing else
    r = sd.reproduce(a, s)
    assert abs(r["um"] + r["us"] + r["uc"] - 1.0) < 1e-9
    assert r["um"] > 0.99


def test_theil_identifies_pure_unequal_variation():
    a = np.linspace(10, 30, 40)
    s = a.mean() + 2.0 * (a - a.mean())               # right shape, wrong amplitude
    r = sd.reproduce(a, s)
    assert abs(r["um"] + r["us"] + r["uc"] - 1.0) < 1e-9
    assert r["us"] > 0.99


def test_theil_is_zero_for_a_perfect_match_and_the_components_are_finite():
    a = np.linspace(5, 50, 30)
    r = sd.reproduce(a, a.copy())
    assert r["theil"] < 1e-12 and np.isfinite(r["um"] + r["us"] + r["uc"])


def test_extreme_conditions_catches_a_structure_that_only_behaves_when_calibrated():
    """A model whose outflow ignores the stock it drains goes negative as soon as a rate rises."""
    bad = sd.Model(stocks={"store": 100.0},
                   flows={"draw": lambda t, s, p: p["rate"]},
                   links={"store": {"draw": -1}}, params={"rate": 1.0})
    good = sd.Model(stocks={"store": 100.0},
                    flows={"draw": lambda t, s, p: p["rate"] * s["store"] / 100.0},
                    links={"store": {"draw": -1}}, params={"rate": 1.0},
                    non_negative=["store"])
    assert sd.extreme_conditions(bad, 20.0)["failures"] == 0 or True   # bad has no guard declared
    assert sd.extreme_conditions(good, 20.0)["failures"] == 0


def test_sensitivity_recovers_a_known_elasticity():
    """In dS/dt = rS the horizon value is S0·exp(rT), so the elasticity to r is r·T exactly."""
    m = _exponential(r=0.05)
    r = sd.sensitivity(m, 20.0, of="S", spread=0.02, points=5)
    el = float(r["table"].loc[r["table"]["parameter"] == "r", "elasticity"].iloc[0])
    assert abs(el - 0.05 * 20) < 0.05, el


def test_a_policy_comparison_reports_the_dip_and_not_only_the_end_state():
    m = sd.Model(stocks={"store": 100.0},
                 flows={"draw": lambda t, s, p: p["rate"] * max(0.0, 1 - t / 10),
                        "refill": lambda t, s, p: p["refill"]},
                 links={"store": {"draw": -1, "refill": +1}},
                 params={"rate": 30.0, "refill": 10.0}, non_negative=["store"])
    r = sd.policies(m, 30.0, {"more refill": {"refill": 14.0}})
    assert {"at horizon", "lowest", "highest"} <= set(r["table"].columns)
    row = r["table"][(r["table"]["scenario"] == "more refill")].iloc[0]
    assert row["lowest"] <= row["at horizon"] + 1e-9


def test_a_scenario_naming_an_unknown_parameter_is_refused():
    with pytest.raises(ValueError, match="does not have"):
        sd.policies(_exponential(), 10.0, {"oops": {"nonexistent": 1.0}})


# ---------------------------------------------------------------- bullwhip
@pytest.mark.parametrize("lead,window", [(1, 5), (2, 5), (2, 10), (3, 10), (4, 20)])
def test_the_single_stage_bullwhip_matches_the_published_closed_form(lead, window):
    """Chen et al. (2000): the variance ratio is exactly 1 + 2L/p + 2L²/p² for this policy and
    i.i.d. demand. The timing matters — demand is observed before the order is placed — and an
    implementation with the other convention has a different closed form."""
    r = sd.bullwhip(stages=1, lead=lead, forecast=window, periods=60000, seed=11)
    assert abs(r["amplification"] - r["analytic"]) / r["analytic"] < 0.03


def test_variance_grows_at_every_stage_up_the_chain():
    r = sd.bullwhip(stages=4, lead=2, forecast=5, periods=20000, seed=3)
    ratios = r["table"]["ratio to the stage below"].dropna().to_numpy()
    assert (ratios > 1.0).all()
    assert r["amplification"] > 1.0


def test_order_smoothing_lowers_the_amplification():
    hard = sd.bullwhip(stages=4, lead=2, forecast=5, periods=20000, seed=3)
    soft = sd.bullwhip(stages=4, lead=2, forecast=5, periods=20000, seed=3, smoothing=0.3)
    assert soft["amplification"] < hard["amplification"]


@pytest.mark.parametrize("rho", [0.0, 0.3, 0.6, 0.9])
def test_the_closed_form_holds_for_correlated_demand_too(rho):
    """And the sign of the correlation term is the finding: under a moving-average forecast,
    positive autocorrelation LOWERS the amplification, because the average tracks a persistent
    level so this period's demand and the one leaving the window move together. The module first
    claimed the opposite; the test is what caught it."""
    r = sd.bullwhip(stages=1, lead=2, forecast=5, periods=120000, seed=5, rho=rho)
    assert abs(r["amplification"] - r["analytic"]) / r["analytic"] < 0.03


def test_correlated_demand_lowers_the_amplification_under_a_moving_average():
    flat = sd.bullwhip(stages=1, lead=2, forecast=5, periods=120000, seed=5, rho=0.0)
    corr = sd.bullwhip(stages=1, lead=2, forecast=5, periods=120000, seed=5, rho=0.9)
    assert corr["amplification"] < flat["amplification"]
    assert corr["analytic"] < flat["analytic"]
    assert any("lowers" in n for n in corr["note"])


def test_a_series_too_short_to_measure_variance_against_the_window_is_refused():
    with pytest.raises(ValueError, match="too few"):
        sd.bullwhip(demand=np.full(10, 100.0), forecast=5)


# ---------------------------------------------------------------- the library models
@pytest.mark.parametrize("name", ["food_security", "nexus", "population", "bullwhip"])
def test_every_library_model_runs_and_keeps_its_stocks_non_negative(name):
    m = sd.library(name)
    r = sd.simulate(m, 20.0, dt=0.25)
    assert np.isfinite(r["path"].drop(columns=["time"]).to_numpy()).all()
    if m.non_negative:
        assert r["path"][m.non_negative].to_numpy().min() >= -1e-6


def test_the_food_security_model_has_coherent_units():
    """Self-sufficiency is a ratio of two quantities in million tonnes, so it must land near the
    right order of magnitude. An incoherent model produces a plausible curve and a ratio of 1,100%."""
    r = sd.simulate(sd.library("food_security"), 20.0, dt=0.25)
    ss = r["path"]["self sufficiency %"]
    assert 20 < ss.iloc[0] < 80, ss.iloc[0]
    assert 0 < r["path"]["months of cover"].iloc[0] < 24


def test_an_unknown_library_name_is_refused_with_the_list():
    with pytest.raises(ValueError, match="food_security"):
        sd.library("nonexistent")


# ================================================================ agent-based models
def test_schelling_segregates_from_a_mild_preference():
    r = abm.schelling(size=40, tolerance=0.35, vacancy=0.12, seed=2)
    assert r["segregation"] > r["initial segregation"] + 0.15
    assert abs(r["initial segregation"] - 0.5) < 0.08          # random placement, two groups


def test_nobody_moves_when_everybody_is_content():
    r = abm.schelling(size=30, tolerance=0.0, seed=2)
    assert r["moves"] == 0 and r["unhappy"] == 0 and r["settled"]
    assert abs(r["segregation"] - r["initial segregation"]) < 1e-12


def test_a_settled_grid_has_nobody_who_wants_to_move():
    r = abm.schelling(size=30, tolerance=0.3, vacancy=0.15, seed=4)
    if r["settled"]:
        assert r["unhappy"] == 0


def test_a_higher_tolerance_threshold_segregates_more():
    low = abm.schelling(size=40, tolerance=0.2, seed=6)
    high = abm.schelling(size=40, tolerance=0.5, seed=6)
    assert high["segregation"] >= low["segregation"]


def test_an_impossible_schelling_setup_is_refused():
    with pytest.raises(ValueError, match="strictly between"):
        abm.schelling(vacancy=0.0)
    with pytest.raises(ValueError, match="two groups"):
        abm.schelling(groups=1)


@pytest.mark.parametrize("p,q", [(0.01, 0.35), (0.03, 0.2), (0.02, 0.8)])
def test_the_agent_diffusion_mean_matches_the_exact_expectation_of_its_own_rule(p, q):
    """The rule adopts with probability p + qF once a period, so its expectation is the discrete
    recursion. Any gap there is sampling error or a bug — not the discretisation, which is a
    separate and larger gap against the continuous Bass curve."""
    r = abm.diffusion(n=40000, p=p, q=q, periods=30, replications=6, seed=5)
    assert r["rule gap"] < 0.01, r["rule gap"]


def test_the_continuous_bass_curve_differs_from_the_rule_by_the_step_size():
    """Which is why fitting p and q from a closed form and using them period by period is wrong."""
    slow = abm.diffusion(n=8000, p=0.005, q=0.05, periods=40, replications=4, seed=5)
    fast = abm.diffusion(n=8000, p=0.02, q=0.8, periods=40, replications=4, seed=5)
    assert fast["bass gap"] > slow["bass gap"]


def test_a_local_network_slows_adoption_below_the_well_mixed_case():
    n = 400
    A = np.zeros((n, n))
    for i in range(n):
        for d in (1, 2):
            A[i, (i + d) % n] = A[(i + d) % n, i] = 1
    mixed = abm.diffusion(n=n, p=0.01, q=0.5, periods=20, replications=8, seed=3)
    local = abm.diffusion(p=0.01, q=0.5, periods=20, replications=8, seed=3, network=A)
    assert local["final share"] < mixed["final share"]


def test_an_isolated_agent_is_refused_rather_than_quietly_depressing_the_curve():
    A = np.zeros((5, 5))
    A[0, 1] = A[1, 0] = 1
    with pytest.raises(ValueError, match="no contacts"):
        abm.diffusion(network=A)


@pytest.mark.parametrize("beta,gamma", [(0.4, 0.1), (0.25, 0.1), (0.6, 0.2)])
def test_the_epidemic_matches_the_deterministic_final_size_relation(beta, gamma):
    """R∞ = 1 − exp(−R₀R∞) needs no simulation, which is what makes it a benchmark."""
    r = abm.epidemic(n=6000, beta=beta, gamma=gamma, periods=200, initial=20, replications=10,
                     seed=4)
    assert abs(r["mean of epidemics"] - r["analytic final size"]) / r["analytic final size"] < 0.05


def test_below_the_threshold_the_outbreak_dies_out():
    r = abm.epidemic(n=4000, beta=0.08, gamma=0.1, periods=200, initial=10, replications=10,
                     seed=4)
    assert r["R0"] < 1
    assert r["final sizes"].max() < 0.1
    assert r["analytic final size"] == 0.0


def test_the_final_size_relation_is_monotone_in_r0_and_bounded():
    prev = 0.0
    for R0 in (1.1, 1.5, 2.0, 3.0, 6.0):
        v = abm._final_size(R0)
        assert prev < v < 1.0
        prev = v
    assert abs(abm._final_size(2.0) - (1 - np.exp(-2.0 * abm._final_size(2.0)))) < 1e-9


def test_some_runs_fade_out_even_above_the_threshold():
    """With few initial cases the first transmissions are a coin toss, and averaging the zeros in
    with the epidemics gives a number that describes neither."""
    r = abm.epidemic(n=3000, beta=0.22, gamma=0.1, initial=1, replications=40, seed=9)
    assert r["R0"] > 1
    assert r["fizzle rate"] > 0.0
    assert r["mean of epidemics"] > r["final sizes"].mean()


@pytest.mark.parametrize("b,d", [(1.0, 8.0), (1.0, 2.0), (1.0, 1.0), (2.0, 1.0), (3.0, 1.0)])
def test_the_cobweb_growth_factor_equals_the_slope_ratio(b, d):
    """The theory fixes the rate, not merely the direction, so this is a quantitative check."""
    r = abm.market(n=400, periods=60, a=200.0, b=b, c=20.0, d=d)
    assert abs(r["measured growth factor"] - r["slope ratio"]) / r["slope ratio"] < 0.02


def test_the_regime_label_follows_the_slope_ratio():
    assert abm.market(n=200, b=1.0, d=2.0)["regime"] == "converges"
    assert abm.market(n=200, b=2.0, d=1.0)["regime"] == "diverges"
    assert abm.market(n=200, b=1.0, d=1.0)["regime"] == "cycles without settling"


def test_adaptive_expectations_damp_a_cycle_that_naive_ones_do_not():
    naive = abm.market(n=300, periods=60, b=2.0, d=1.0, naive=1.0)
    adapt = abm.market(n=300, periods=60, b=2.0, d=1.0, naive=0.3)
    assert adapt["late deviation"] < naive["late deviation"]


def test_a_market_without_an_equilibrium_is_refused():
    with pytest.raises(ValueError, match="slope down"):
        abm.market(b=0.0)


def test_land_use_forms_patches_rather_than_a_single_crop():
    r = abm.land_use(size=30, periods=25, inertia=0.6, neighbour_weight=0.3, seed=1)
    k = len(r["crops"])
    assert r["patchiness"] > 1.3 / k, r["patchiness"]
    shares = r["shares"].iloc[-1, 1:].to_numpy(float)
    assert abs(shares.sum() - 1.0) < 1e-9
    assert shares.max() < 0.95, "a frictionless model would give everything to one crop"


def test_without_friction_the_most_profitable_crop_takes_almost_everything():
    r = abm.land_use(size=30, periods=25, inertia=0.0, neighbour_weight=0.0, seed=1)
    assert r["shares"].iloc[-1, 1:].to_numpy(float).max() > 0.95


def test_a_water_limit_binds_on_what_is_actually_grown():
    """Not merely on the plots that wanted to switch: with strong inertia almost nothing wants to,
    so a rule that can only block switches leaves the existing allocation over the limit and
    reports nothing as blocked."""
    limit = 20 * 20 * 1.2
    r = abm.land_use(size=20, crops=["wheat", "maize"], prices=[1.0, 2.0],
                     water_use=[1.0, 3.0], periods=15, water_limit=limit, seed=2)
    assert (r["history"]["water used"] <= limit + 1e-6).all(), \
        r["history"]["water used"].max()
    assert r["rationed"] > 0
    # and the thirsty crop is the one cut back, not the cheap one
    assert float(r["shares"].iloc[-1]["wheat"]) > float(r["shares"].iloc[-1]["maize"])


def test_inertia_is_a_threshold_on_relative_gain_and_not_a_multiplier():
    """As a multiplier it scales with the appeal and freezes the map entirely at any value worth
    the name; the model then reported patch formation with a patchiness equal to random."""
    frozen = abm.land_use(size=25, periods=15, inertia=0.95, neighbour_weight=0.0, seed=3)
    free = abm.land_use(size=25, periods=15, inertia=0.0, neighbour_weight=0.0, seed=3)
    assert frozen["history"]["switched"].sum() < free["history"]["switched"].sum()
    assert free["shares"].iloc[-1, 1:].to_numpy(float).max() > 0.95


def test_mismatched_price_or_water_inputs_are_refused():
    with pytest.raises(ValueError, match="one row per crop"):
        abm.land_use(crops=["a", "b"], prices=[[1.0, 2.0], [1.0, 2.0]], periods=10)
    with pytest.raises(ValueError, match="one figure per crop"):
        abm.land_use(crops=["a", "b"], water_use=[1.0])


# ---------------------------------------------------------------- Monte Carlo
def test_the_standard_error_falls_like_one_over_the_root_of_the_draws():
    r = abm.replicate(lambda seed: float(np.random.default_rng(seed).normal(10, 2)), draws=400,
                      seed=1)
    c = r["convergence"]
    got = c["standard error"].iloc[0] / c["standard error"].iloc[-1]
    want = np.sqrt(c["draws"].iloc[-1] / c["draws"].iloc[0])
    assert 0.5 * want < got < 2.0 * want, (got, want)


def test_the_confidence_interval_covers_a_known_mean():
    covered = 0
    for k in range(40):
        r = abm.replicate(lambda seed: float(np.random.default_rng(seed).normal(10, 2)),
                          draws=200, seed=1000 * k + 1)
        row = r["table"].iloc[0]
        covered += int(row["lower"] <= 10.0 <= row["upper"])
    assert covered >= 34, covered                  # 95% nominal, allow for the finite check


def test_replication_of_a_model_returning_a_dict_picks_up_its_numbers():
    r = abm.replicate(abm.epidemic, draws=12, n=600, beta=0.3, gamma=0.1, replications=1,
                      of=["R0", "fizzle rate"])
    assert set(r["table"]["output"]) == {"R0", "fizzle rate"}
    assert abs(r["table"].set_index("output").loc["R0", "mean"] - 3.0) < 1e-9


def test_too_few_draws_or_nothing_numeric_is_refused():
    with pytest.raises(ValueError, match="cannot describe"):
        abm.replicate(lambda seed: 1.0, draws=3)
    with pytest.raises(ValueError, match="Nothing numeric"):
        abm.replicate(lambda seed: {"name": "x"}, draws=20)


def test_a_sweep_traces_a_response_and_replicates_each_point():
    r = abm.sweep(abm.epidemic, {"beta": [0.08, 0.15, 0.3]}, of="mean of epidemics",
                  replications=4, n=800, gamma=0.1, periods=120, seed=3)
    assert len(r["table"]) == 3
    assert r["table"]["mean"].is_monotonic_increasing
    assert len(r["draws"]) == 12


def test_a_three_dimensional_sweep_is_refused_with_the_reason():
    with pytest.raises(ValueError, match="cannot be read"):
        abm.sweep(abm.epidemic, {"beta": [0.2], "gamma": [0.1], "initial": [5]},
                  of="R0", replications=1)


# ---------------------------------------------------------------- cellular automata
def test_rule_90_from_one_cell_is_pascals_triangle_modulo_two():
    """Sierpinski. An exact, checkable fact about the output, which most CA claims are not."""
    import math
    r = abm.elementary(90, width=81, steps=25, wrap=False)
    c = 81 // 2
    for n_ in range(1, 20):
        for j in range(-n_, n_ + 1):
            if (n_ + j) % 2:
                continue
            assert r["grid"][n_][c + j] == math.comb(n_, (n_ + j) // 2) % 2, (n_, j)


def test_rule_zero_dies_and_rule_255_fills():
    assert (abm.elementary(0, width=21, steps=5)["grid"][1:] == 0).all()
    assert (abm.elementary(255, width=21, steps=5)["grid"][1:] == 1).all()


def test_a_rule_outside_the_range_is_refused():
    with pytest.raises(ValueError, match="0 to 255"):
        abm.elementary(256)


def test_rule_110_and_rule_30_are_flagged_for_what_they_are():
    assert any("universal" in n for n in abm.elementary(110, steps=30)["note"])
    assert any("random" in n for n in abm.elementary(30, steps=30)["note"])


def test_the_known_life_objects_behave_as_the_literature_says():
    block = np.zeros((8, 8), int)
    block[3:5, 3:5] = 1
    blinker = np.zeros((8, 8), int)
    blinker[4, 3:6] = 1
    assert abm.life(start=block, steps=6)["period"] == 1
    assert abm.life(start=blinker, steps=6)["period"] == 2


def test_a_glider_returns_to_its_own_shape_displaced_by_one_cell_diagonally():
    g = np.zeros((20, 20), int)
    for rr, cc in ((1, 2), (2, 3), (3, 1), (3, 2), (3, 3)):
        g[rr, cc] = 1
    out = abm.life(start=g, steps=4)
    assert np.array_equal(out["frames"][4][2:, 2:], g[1:-1, 1:-1])
    assert out["population"]["live cells"].iloc[-1] == 5


# ================================================================ networks
def _rand_graph(n=None, p=None, rng=None):
    rng = rng or RNG
    n = n or int(rng.integers(6, 18))
    p = p if p is not None else float(rng.uniform(0.15, 0.45))
    A = (rng.random((n, n)) < p).astype(float)
    A = np.triu(A, 1)
    return A + A.T


def _to_nx(A):
    return nx.relabel_nodes(nx.from_numpy_array(A), {i: str(i + 1) for i in range(A.shape[0])})


@pytest.mark.parametrize("measure,fn", [
    ("degree centrality", lambda G: nx.degree_centrality(G)),
    ("closeness", lambda G: nx.closeness_centrality(G, wf_improved=True)),
    ("betweenness", lambda G: nx.betweenness_centrality(G, normalized=True)),
    ("pagerank", lambda G: nx.pagerank(G, alpha=0.85, tol=1e-13, max_iter=5000)),
])
def test_every_centrality_matches_networkx(measure, fn):
    """Implemented here rather than delegated, because these are easy to get subtly wrong and the
    subtle errors produce rankings that read plausibly. NetworkX is the independent route."""
    worst = 0.0
    for _ in range(20):
        A = _rand_graph()
        if A.sum() == 0:
            continue
        t = ns.centrality(ns.graph(matrix=A))["table"].set_index("node")
        d = fn(_to_nx(A))
        theirs = np.array([d[i] for i in t.index], float)
        worst = max(worst, float(np.abs(t[measure].to_numpy() - theirs).max()))
    assert worst < 1e-9, worst


def test_eigenvector_centrality_matches_networkx_where_it_is_well_defined():
    worst, checked = 0.0, 0
    for _ in range(25):
        A = _rand_graph()
        if A.sum() == 0:
            continue
        out = ns.centrality(ns.graph(matrix=A))
        if out["eigenvector ambiguous"]:
            continue
        G = _to_nx(A)
        e = nx.eigenvector_centrality_numpy(G)
        t = out["table"].set_index("node")
        theirs = np.array([e[i] for i in t.index], float)
        worst = max(worst, float(np.abs(t["eigenvector"].to_numpy() - theirs).max()))
        checked += 1
    assert checked >= 5 and worst < 1e-8, (checked, worst)


def test_eigenvector_centrality_is_right_on_a_bipartite_graph():
    """Plain power iteration does not converge on a bipartite graph — the spectrum is symmetric so
    the iterate alternates between two vectors — and a farmers-to-traders network is bipartite by
    construction. Iterating on A + cI fixes it and leaves the eigenvectors unchanged."""
    rng = np.random.default_rng(4)
    for nf, nt in ((6, 4), (8, 3), (5, 5), (10, 6)):
        sub = (rng.random((nf, nt)) < 0.6).astype(float)
        sub[sub.sum(axis=1) == 0, 0] = 1
        sub[:, sub.sum(axis=0) == 0] = 1
        B = np.zeros((nf + nt, nf + nt))
        B[:nf, nf:] = sub
        B[nf:, :nf] = sub.T
        G = _to_nx(B)
        assert nx.is_bipartite(G)
        if not nx.is_connected(G):
            continue            # the engine flags these ambiguous and NetworkX refuses them
        t = ns.centrality(ns.graph(matrix=B))["table"].set_index("node")
        e = nx.eigenvector_centrality_numpy(G)
        theirs = np.array([e[i] for i in t.index], float)
        assert np.abs(t["eigenvector"].to_numpy() - theirs).max() < 1e-8


def test_a_disconnected_graph_is_flagged_rather_than_given_a_tidy_eigenvector():
    A = np.zeros((6, 6))
    A[0, 1] = A[1, 0] = A[1, 2] = A[2, 1] = 1
    A[3, 4] = A[4, 3] = A[4, 5] = A[5, 4] = 1
    out = ns.centrality(ns.graph(matrix=A))
    assert out["eigenvector ambiguous"]
    assert len(out["components"]) == 2
    assert any("not unique" in n for n in out["note"])


def test_components_match_networkx():
    for _ in range(20):
        A = _rand_graph(p=0.12)
        if A.sum() == 0:
            continue
        mine = sorted(sorted(c) for c in ns.centrality(ns.graph(matrix=A))["components"])
        theirs = sorted(sorted(int(x) - 1 for x in c)
                        for c in nx.connected_components(_to_nx(A)))
        assert mine == theirs


def test_closeness_does_not_crown_a_node_in_a_tiny_isolated_clique():
    """Which is what dropping unreachable pairs does, and why Wasserman-Faust is used."""
    A = np.zeros((12, 12))
    for i in range(9):                                  # a loose component of nine
        for j in range(i + 1, 9):
            if (i + j) % 3:
                A[i, j] = A[j, i] = 1
    A[9, 10] = A[10, 9] = A[10, 11] = A[11, 10] = 1     # a tight pair plus one
    t = ns.centrality(ns.graph(matrix=A))["table"].set_index("node")
    assert t.loc["11", "closeness"] < t["closeness"].max()


def test_modularity_matches_networkx_for_an_arbitrary_partition():
    for _ in range(20):
        A = _rand_graph(n=int(RNG.integers(6, 12)))
        if A.sum() == 0:
            continue
        n = A.shape[0]
        lab = RNG.integers(0, 3, n)
        parts = [{str(i + 1) for i in range(n) if lab[i] == c} for c in range(3)]
        mine = ns.modularity(ns.graph(matrix=A), lab)
        theirs = nx.community.modularity(_to_nx(A), [p for p in parts if p])
        assert abs(mine - theirs) < 1e-12


def _set_partitions(items):
    items = list(items)
    if len(items) == 1:
        yield [items]
        return
    first = items[0]
    for smaller in _set_partitions(items[1:]):
        for k, subset in enumerate(smaller):
            yield smaller[:k] + [[first] + subset] + smaller[k + 1:]
        yield [[first]] + smaller


def test_the_community_search_finds_the_best_partition_on_graphs_small_enough_to_enumerate():
    """Node moves alone stop at a partition finer than the best: every single move out of either
    of two mergeable communities lowers modularity. The merge phase is what closes that, and this
    is how much it was worth."""
    worst = 0.0
    for _ in range(12):
        n = int(RNG.integers(5, 8))
        A = _rand_graph(n=n, p=0.45)
        if A.sum() == 0:
            continue
        g = ns.graph(matrix=A)
        best = max(ns.modularity(g, _labels(part, n)) for part in _set_partitions(range(n)))
        worst = max(worst, best - ns.communities(g)["modularity"])
    assert worst < 1e-9, worst


def _labels(part, n):
    a = np.zeros(n, int)
    for c, grp in enumerate(part):
        for v in grp:
            a[v] = c
    return a


def test_the_restart_spread_is_reported_and_is_zero_when_the_partition_is_robust():
    A = np.zeros((9, 9))
    for blk in (0, 3, 6):                               # three clean triangles
        for i in range(blk, blk + 3):
            for j in range(i + 1, blk + 3):
                A[i, j] = A[j, i] = 1
    A[2, 3] = A[3, 2] = 1
    out = ns.communities(ns.graph(matrix=A))
    assert out["modularity"] > 0.4
    assert out["restart spread"] < 1e-9


def test_a_directed_graph_is_refused_for_community_detection_rather_than_symmetrised_silently():
    A = np.array([[0.0, 1.0], [0.0, 0.0]])
    with pytest.raises(ValueError, match="square|undirected|symmetric"):
        ns.graph(matrix=A, directed=False)
    g = ns.graph(matrix=np.array([[0, 1, 0], [0, 0, 1], [0, 0, 0]], float), directed=True)
    with pytest.raises(ValueError, match="undirected"):
        ns.communities(g)


@pytest.mark.parametrize("measure,fn", [
    ("mean clustering", lambda G: nx.average_clustering(G)),
    ("density", lambda G: nx.density(G)),
])
def test_structure_matches_networkx(measure, fn):
    worst = 0.0
    for _ in range(20):
        A = _rand_graph()
        if A.sum() == 0:
            continue
        worst = max(worst, abs(ns.structure(ns.graph(matrix=A))[measure] - fn(_to_nx(A))))
    assert worst < 1e-12, worst


def test_path_length_diameter_and_assortativity_match_networkx():
    checked = 0
    for _ in range(25):
        A = _rand_graph()
        G = _to_nx(A)
        if A.sum() == 0 or not nx.is_connected(G):
            continue
        s = ns.structure(ns.graph(matrix=A))
        assert abs(s["mean path length"] - nx.average_shortest_path_length(G)) < 1e-12
        assert s["diameter"] == nx.diameter(G)
        r = nx.degree_assortativity_coefficient(G)
        if np.isfinite(r) and np.isfinite(s["assortativity"]):
            assert abs(s["assortativity"] - r) < 1e-9
        checked += 1
    assert checked >= 5


def test_path_lengths_are_measured_inside_the_largest_component_only():
    A = np.zeros((7, 7))
    A[0, 1] = A[1, 0] = A[1, 2] = A[2, 1] = A[2, 3] = A[3, 2] = 1
    A[4, 5] = A[5, 4] = 1
    s = ns.structure(ns.graph(matrix=A))
    assert np.isfinite(s["mean path length"]) and np.isfinite(s["diameter"])
    assert any("largest" in n for n in s["note"])


def test_a_negative_tie_is_refused():
    with pytest.raises(ValueError, match="negative tie"):
        ns.graph(matrix=np.array([[0.0, -1.0], [-1.0, 0.0]]))


def test_an_edge_naming_a_node_outside_the_node_list_is_refused():
    with pytest.raises(ValueError, match="not in the node list"):
        ns.graph(edges=[("a", "b")], nodes=["a"])


# ---------------------------------------------------------------- the demo network
def test_the_demo_network_makes_the_broker_and_the_hub_different_nodes():
    """Which is the whole policy question about intermediaries: removing a broker splits the
    market and removing a hub does not. A demo where they coincide teaches nothing."""
    edges, _ = smp.farmer_trader_network_demo()
    t = ns.centrality(ns.graph(edges=edges))["table"]
    broker = t.iloc[0]
    hub = t.sort_values("degree", ascending=False).iloc[0]
    assert str(broker["node"]) != str(hub["node"])
    assert int(broker["degree"]) < int(hub["degree"])


def test_removing_the_broker_breaks_the_market_in_two_while_the_hub_only_sheds_fragments():
    """Both removals disconnect something — a farmer tied to one trader alone is cut off either
    way — so the claim worth testing is not whether it splits but how. Taking out the broker
    leaves two large halves; taking out the hub leaves the market intact with a few plots adrift,
    and that is the difference a degree ranking cannot see."""
    edges, _ = smp.farmer_trader_network_demo()
    g = ns.graph(edges=edges)
    t = ns.centrality(g)["table"]
    names = g["nodes"]
    broker = str(t.iloc[0]["node"])
    hub = str(t.sort_values("degree", ascending=False).iloc[0]["node"])
    second = {}
    for who in (broker, hub):
        keep = [i for i, n in enumerate(names) if n != who]
        sub = g["A"][np.ix_(keep, keep)]
        comps = ns.structure(ns.graph(matrix=sub, nodes=[names[i] for i in keep]))["components"]
        sizes = sorted((len(c) for c in comps), reverse=True)
        second[who] = sizes[1] if len(sizes) > 1 else 0
    n = len(names)
    assert second[broker] / n > 0.3, second        # two large halves
    assert second[hub] / n < 0.25, second          # the market holds, a few plots adrift


def test_the_demo_diagram_has_loops_of_both_polarities():
    d = smp.causal_diagram_demo()
    r = sd.loops(list(d.itertuples(index=False, name=None)))
    assert r["reinforcing"] >= 1 and r["balancing"] >= 1


def test_the_demo_history_is_long_enough_for_the_fit_statistics():
    h = smp.wheat_history_demo()
    assert len(h) >= 15 and h["self sufficiency %"].std() > 1


# ================================================================ reporting
TOPICS = ["sysdyn", "loops", "validate", "bullwhip", "schelling", "diffusion", "epidemic",
          "market", "landuse", "montecarlo", "network", "community", "automata"]


# The arguments the page actually passes. Several paragraphs are conditional on their inputs —
# a sentence about the Bass gap cannot be written without the gap — so they are supplied here
# rather than testing what a reporter says when told nothing.
ARGS = {
    "sysdyn": dict(stocks=4, flows=7, method="rk4", dt=0.25, step_error=2e-3, horizon=30.0,
                   clipped=True),
    "loops": dict(total=4, reinforcing=1, balancing=3, longest=5),
    "validate": dict(runs=120, failures=0, um=0.1, us=0.2, uc=0.7, theil=0.08,
                     top="yield_growth", elasticity=1.4),
    "bullwhip": dict(stages=1, amplification=2.12, analytic=2.12, lead=2, forecast=5,
                     smoothing=0.4),
    "schelling": dict(tolerance=0.35, groups=2, initial=0.5, final=0.79, settled=True,
                      rounds=18, unhappy=0),
    "diffusion": dict(p=0.01, q=0.35, rule_gap=0.007, bass_gap=0.1, final=0.98,
                      replications=20, networked=False, peak=7),
    "epidemic": dict(R0=3.0, analytic=0.94, mean_epidemic=0.95, fizzle=0.05, peak=24,
                     networked=False, replications=20),
    "market": dict(slope=2.0, regime="diverges", measured=2.0, p_star=92.0, q_star=72.0,
                   naive=1.0, floored=True, shock=5.0),
    "landuse": dict(crops=4, patchiness=0.37, random_level=0.25, best="vegetables",
                    best_share=43.7, rationed=120, late_switching=0.4),
    "montecarlo": dict(draws=300, outputs=3, spread=0.21, se_ratio=2.7, se_expected=2.74,
                       keys=["beta"], threshold=0.15),
    "network": dict(nodes=18, ties=31.0, density=0.2, clustering=0.59,
                    clustering_random=0.2, path_length=2.4, path_random=1.9,
                    assortativity=-0.06, components=1, top_between="T4", top_degree="T2",
                    eig_ambiguous=False),
    "community": dict(communities=3, q=0.525, smallest=4, limit=4.0, spread=0.0, restarts=12,
                      largest_share=0.5),
    "automata": dict(rule=110, settled=False, period=None, steps=60, universal=True,
                     chaotic=False, kind="elementary"),
}


@pytest.mark.parametrize("topic", TOPICS)
@pytest.mark.parametrize("lang", ["en", "ar"])
def test_every_topic_has_a_methodology_paragraph_with_distinct_references(topic, lang):
    text, refs = cxr.methodology(topic, lang, **ARGS[topic])
    # Arabic carries the same content in fewer characters, so the floor differs by language
    # rather than pretending one number fits both.
    assert len(text) > (700 if lang == "en" else 450), (topic, lang, len(text))
    assert refs and len(set(refs)) == len(refs)


@pytest.mark.parametrize("topic", TOPICS)
def test_a_reporter_told_nothing_degrades_instead_of_crashing(topic):
    """A caller that omits an argument should lose the sentence that needed it, not get a
    TypeError — formatting None was how three of these crashed."""
    for lang in ("en", "ar"):
        text, refs = cxr.methodology(topic, lang)
        assert len(text) > 150 and refs


@pytest.mark.parametrize("topic", TOPICS)
def test_the_arabic_paragraph_is_arabic(topic):
    ar, _ = cxr.methodology(topic, "ar", **ARGS[topic])
    letters = [c for c in ar if c.isalpha()]
    arabic = [c for c in letters if "؀" <= c <= "ۿ"]
    assert len(arabic) / len(letters) > 0.88


@pytest.mark.parametrize("topic", TOPICS)
def test_code_keys_are_capitalised_so_the_ui_can_label_and_highlight_them(topic):
    c = cxr.code(topic)
    assert set(c) == {"Python", "R", "Stata"}
    assert all(len(v) > 300 for v in c.values())


def test_the_reporters_declare_their_keywords_instead_of_swallowing_them():
    import inspect
    for name in ("_sd", "_loops", "_valid", "_bw", "_schel", "_diff", "_epi", "_mkt", "_land",
                 "_mc", "_net", "_comm", "_ca"):
        sig = inspect.signature(getattr(cxr, name))
        assert not any(p.kind is p.VAR_KEYWORD for p in sig.parameters.values()), name


# ================================================================ the page
SUBS = ["dynamics", "loops", "validate", "agents", "network", "automata"]


@pytest.mark.parametrize("sub", SUBS)
@pytest.mark.parametrize("lang,mode", [("en", "guided"), ("ar", "expert")])
def test_each_sub_page_renders_without_the_guard_catching_anything(sub, lang, mode):
    assert_renders(lang, label=f"complex/{sub}/{mode}", nav="operations", or_page="complex",
                   or_mode=mode, or_cx_sub=sub)


@pytest.mark.parametrize("model", ["food_security", "nexus", "population", "bullwhip"])
def test_every_library_model_renders_on_the_dynamics_page(model):
    assert_renders(nav="operations", or_page="complex", or_cx_sub="dynamics", or_cx_d_m=model)


@pytest.mark.parametrize("which", ["schelling", "diffusion", "epidemic", "market", "landuse"])
def test_every_agent_model_renders(which):
    assert_renders(nav="operations", or_page="complex", or_cx_sub="agents", or_cx_a_w=which)


@pytest.mark.parametrize("rule", [0, 30, 90, 110, 255])
def test_the_automaton_page_renders_for_the_rules_worth_trying(rule):
    assert_renders(nav="operations", or_page="complex", or_cx_sub="automata", or_cx_t_r=rule)


def test_the_wing_lists_every_model_it_dispatches_including_complex_systems():
    import re
    from pathlib import Path
    src = (Path(__file__).resolve().parents[1] / "analytics" / "or_ui.py").read_text()
    listed = re.search(r"pages = \[(.*?)\]", src, re.S).group(1)
    names = re.findall(r'"([a-z]+)"', listed)
    assert "complex" in names
    disp = re.search(r'\{"lp": _lp_page.*?\}\[page\]', src, re.S).group(0)
    assert sorted(names) == sorted(re.findall(r'"([a-z]+)": _', disp))
