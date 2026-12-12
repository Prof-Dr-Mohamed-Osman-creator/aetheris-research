"""v2.4 — agricultural markets and farm economics (catalogue §2.10 and §2.13).

The tests are organised around the independent second route: the single-regime threshold model
against an Engle-Granger second stage written separately, the grid search against the objective
it claims to minimise, the bootstraps against their own measured size under the null, the
estimators against data generated from known parameters, the Houck decomposition against the
price change it must account for, the seasonal indices against a known pattern, Coppock's index
against the exponential series on which it must be exactly zero, and every break-even against
substitution back into the budget it came from.
"""
from __future__ import annotations

import numpy as np
import pytest

from analytics import agmarkets as ag
from analytics import agmarkets_report as agr
from analytics import farmecon as fe
from tests.strict_render import assert_renders

LR = fe.demo("prices")              # long-run asymmetry built in
SR = fe.demo("prices_shortrun")     # short-run asymmetry built in
WHEAT = fe.demo("wheat")
BUDGET = fe.demo("budget")


def _tar_dgp(T, tau, r1, r2, rng, sd=1.0):
    """A threshold autoregression with a known threshold and known adjustment speeds."""
    e = np.zeros(T)
    for t in range(1, T):
        rho = r1 if e[t - 1] >= tau else r2
        e[t] = e[t - 1] + rho * e[t - 1] + rng.normal(0, sd)
    return e


# ==========================================================
# the long-run relation and the law of one price
# ==========================================================
def test_the_long_run_relation_recovers_a_known_slope():
    rng = np.random.default_rng(1)
    for true_slope, true_const in ((1.0, 0.0), (1.35, 22.0), (0.6, 50.0)):
        x = 100 + np.cumsum(rng.normal(0, 2, 400))
        y = true_const + true_slope * x + rng.normal(0, 1.5, 400)
        r = ag.long_run_relation(y, x)
        assert r["beta"][1] == pytest.approx(true_slope, abs=0.02)
        assert r["beta"][0] == pytest.approx(true_const, abs=2.0)


def test_the_law_of_one_price_is_tested_separately_from_cointegration():
    """Two prices can be cointegrated with a slope of 0.6, which means 40% of every move is
    absorbed. Reporting cointegration as the law of one price is the error this test pins."""
    rng = np.random.default_rng(3)
    x = 100 + np.cumsum(rng.normal(0, 2, 500))
    # cointegrated, but the slope is NOT one
    y = 50.0 + 0.6 * x + rng.normal(0, 1.0, 500)
    r = ag.long_run_relation(y, x)
    assert r["slope p"] < 0.001, "a slope of 0.6 must be distinguishable from one"
    assert r["r2"] > 0.9, "and the relation is strong, so cointegration is not the issue"
    # and when the slope really is one it is not rejected
    y2 = 50.0 + 1.0 * x + rng.normal(0, 1.0, 500)
    assert ag.long_run_relation(y2, x)["slope p"] > 0.05


def test_the_strict_form_adds_the_intercept_and_is_tested_jointly():
    """Slope one with a non-zero intercept: the slope test must pass and the joint test must
    fail, because the intercept is the transfer cost and is a fact about the market.

    Measured as a rejection RATE rather than on one draw. A single seed first failed this at
    p = 0.013 and the measurement showed why: over 200 draws the slope test rejects 9% of the
    time at a nominal 5%, which is the finite-sample size of a t-test on a near-unit-root
    regressor at T = 400, not a defect. A one-seed assertion on a 9%-size test fails one time
    in eleven.
    """
    rej = joint = 0
    for s in range(60):
        rng = np.random.default_rng(1000 + s)
        x = 100 + np.cumsum(rng.normal(0, 2, 400))
        y = 25.0 + x + rng.normal(0, 1.0, 400)        # slope one, intercept not zero
        r = ag.long_run_relation(y, x)
        rej += r["slope p"] < 0.05
        joint += r["joint p"] < 0.001
    assert rej / 60 < 0.25, f"the slope test rejected {rej}/60 when the slope really is one"
    assert joint / 60 > 0.9, (f"the joint test only rejected {joint}/60 when the intercept is "
                              f"plainly not zero")


def test_a_log_specification_is_refused_on_non_positive_prices():
    with pytest.raises(ValueError, match="strictly positive"):
        ag.long_run_relation(np.r_[np.ones(30), -1.0], np.ones(31), log=True)


def test_the_pair_checks_are_real():
    with pytest.raises(ValueError, match="same length"):
        ag.long_run_relation(np.ones(30), np.ones(29))
    with pytest.raises(ValueError, match="too few"):
        ag.long_run_relation(np.ones(10), np.ones(10))
    with pytest.raises(ValueError, match="not finite"):
        ag.long_run_relation(np.r_[np.ones(29), np.nan], np.ones(30))


# ==========================================================
# threshold cointegration
# ==========================================================
def test_the_single_regime_threshold_model_reproduces_engle_granger_exactly():
    """The check that the threshold machinery does what it claims. `engle_granger` is written
    separately from the threshold code so this compares two implementations rather than one with
    itself — a shared helper would make the test vacuous."""
    rng = np.random.default_rng(7)
    worst_rho = worst_ssr = 0.0
    for _ in range(150):
        e = np.cumsum(rng.normal(0, 1, 160)) * 0.3 + rng.normal(0, 1, 160)
        for k in (1, 2, 3):
            a = ag.engle_granger(e, lags=k)
            b = ag.threshold_single_regime(e, lags=k)
            worst_rho = max(worst_rho, abs(a["rho"] - b["rho"]))
            worst_ssr = max(worst_ssr, abs(a["ssr"] - b["ssr"]))
    assert worst_rho < 1e-12, f"ρ differs by {worst_rho:.3e}"
    assert worst_ssr < 1e-9, f"SSR differs by {worst_ssr:.3e}"


def test_the_grid_search_returns_the_minimum_of_its_own_profile():
    rng = np.random.default_rng(11)
    for _ in range(40):
        e = np.cumsum(rng.normal(0, 1, 200)) * 0.2 + rng.normal(0, 1, 200)
        for kind in ("tar", "mtar"):
            r = ag.threshold_ec(e, kind, lags=1)
            assert r["ssr"] == pytest.approx(float(r["profile"]["SSR"].min()), abs=1e-12)
            assert r["tau"] in set(r["profile"]["threshold"].to_numpy(float))


@pytest.mark.parametrize("T,tol_tau,tol_rho", [(500, 0.30, 0.06), (2000, 0.15, 0.03)])
def test_the_threshold_estimator_is_consistent(T, tol_tau, tol_rho):
    """Chan's grid search is consistent, so the estimates must close on the truth as T grows.
    The tolerances tighten with T, which is the property being tested."""
    rng = np.random.default_rng(13)
    taus, r1s, r2s = [], [], []
    for _ in range(20):
        e = _tar_dgp(T, 0.5, -0.10, -0.45, rng)
        try:
            r = ag.threshold_ec(e, "tar", lags=1)
        except ValueError:
            continue
        taus.append(r["tau"])
        r1s.append(r["rho1"])
        r2s.append(r["rho2"])
    assert len(taus) > 10
    assert abs(np.median(taus) - 0.5) < tol_tau, np.median(taus)
    assert abs(np.median(r1s) + 0.10) < tol_rho, np.median(r1s)
    assert abs(np.median(r2s) + 0.45) < tol_rho, np.median(r2s)


def test_the_naive_symmetry_p_value_is_labelled_invalid_in_the_result():
    """It is reported for comparison only. The engine must say so, because a p-value shown
    without that warning will be quoted."""
    r = ag.threshold_ec(ag.long_run_relation(LR["retail"], LR["farm"])["residuals"], "tar")
    joined = " ".join(r["note"])
    assert "not valid" in joined
    assert "symmetry_bootstrap" in joined
    assert "16%" in joined, "the measured over-rejection belongs in the warning"


def test_the_bootstrapped_symmetry_test_is_not_oversized():
    """The naive F table rejects about three times too often because the threshold was chosen on
    the same regression. This is the measurement that justified writing the bootstrap: it is
    slow, so the draw counts are small and the assertion is correspondingly loose."""
    rng = np.random.default_rng(17)
    naive = boot = n = 0
    for i in range(24):
        e = _tar_dgp(400, 0.0, -0.25, -0.25, rng)
        try:
            t = ag.threshold_ec(e, "tar", lags=1)
            b = ag.symmetry_bootstrap(e, "tar", lags=1, reps=99, seed=i)
        except ValueError:
            continue
        naive += t["symmetry p"] < 0.05
        boot += b["p"] < 0.05
        n += 1
    assert n >= 15
    assert boot / n <= 0.12, f"the bootstrap rejected {boot}/{n} under the null"
    assert boot <= naive, (f"the bootstrap ({boot}/{n}) must not reject more often than the "
                           f"naive F table ({naive}/{n}) under the null")


def test_the_bootstrap_reports_its_own_small_sample_behaviour():
    """Conservative below about 300 observations, close to nominal above it. Both branches are
    checked, because a test that is cautious in small samples has to say so — a failure to
    reject on a short series is weak evidence of symmetry, not evidence against asymmetry."""
    e = ag.long_run_relation(LR["retail"], LR["farm"])["residuals"]
    short = ag.symmetry_bootstrap(e[:200], "tar", lags=1, reps=99)
    assert any("conservative at this sample size" in n for n in short["note"])
    rng = np.random.default_rng(151)
    long_series = _tar_dgp(600, 0.0, -0.20, -0.45, rng)
    long = ag.symmetry_bootstrap(long_series, "tar", lags=1, reps=99)
    assert any("close to nominal" in n for n in long["note"])


def test_the_phi_bootstrap_rejects_a_random_walk_no_more_than_its_nominal_rate():
    """The null is no cointegration, so a random walk must not be rejected more than 5% of the
    time. Few draws, so the bound is loose by design."""
    rng = np.random.default_rng(19)
    rej = n = 0
    for i in range(24):
        e = np.cumsum(rng.normal(0, 1, 300))
        try:
            r = ag.threshold_bootstrap(e, "tar", lags=1, reps=99, seed=i)
        except ValueError:
            continue
        rej += r["p"] < 0.05
        n += 1
    assert n >= 15
    assert rej / n <= 0.15, f"rejected {rej}/{n} random walks"


def test_the_phi_bootstrap_rejects_when_there_is_cointegration_to_find():
    rng = np.random.default_rng(23)
    rej = n = 0
    for i in range(16):
        e = _tar_dgp(300, 0.0, -0.35, -0.35, rng)      # mean-reverting: cointegrated
        try:
            r = ag.threshold_bootstrap(e, "tar", lags=1, reps=99, seed=i)
        except ValueError:
            continue
        rej += r["p"] < 0.05
        n += 1
    assert n >= 10
    assert rej / n >= 0.6, f"only rejected {rej}/{n} when adjustment was strong"


def test_a_flat_search_profile_is_called_flat():
    """Reporting the arg-min of a flat profile as "the estimated threshold" gives four decimal
    places to nothing at all, so the engine has to say when that is what happened."""
    rng = np.random.default_rng(29)
    e = rng.normal(0, 1, 300)          # white noise: no threshold to find
    r = ag.threshold_ec(e, "tar", lags=1)
    if r["profile flatness"] < 0.01:
        assert any("nearly flat" in n for n in r["note"])
    else:
        assert any("genuine feature" in n for n in r["note"])


def test_a_half_life_is_reported_only_where_the_decay_is_monotone():
    """For ρ ≤ −1 the deviation overshoots and ln(1+ρ) takes the log of a non-positive number.
    The first version guarded on −2 < ρ < 0 and emitted a RuntimeWarning."""
    rng = np.random.default_rng(31)
    import warnings
    for _ in range(60):
        e = _tar_dgp(200, 0.0, -1.4, -0.3, rng)        # deliberately overshooting
        with warnings.catch_warnings():
            warnings.simplefilter("error")             # a warning here is a failure
            try:
                r = ag.threshold_ec(e, "tar", lags=1)
            except ValueError:
                continue
        for lab, rho in (("above τ", r["rho1"]), ("below τ", r["rho2"])):
            if rho <= -1 or rho >= 0:
                assert not np.isfinite(r["half lives"][lab]), (lab, rho)
            else:
                assert r["half lives"][lab] == pytest.approx(
                    np.log(0.5) / np.log(1 + rho), rel=1e-12)


def test_threshold_arguments_are_checked():
    e = ag.long_run_relation(LR["retail"], LR["farm"])["residuals"]
    with pytest.raises(ValueError, match="tar"):
        ag.threshold_ec(e, "star")
    with pytest.raises(ValueError, match="trim"):
        ag.threshold_ec(e, "tar", trim=0.6)
    # NB: a series with no adjustment in either regime is NOT refused. "No cointegration" is a
    # legitimate finding and the Φ test is there to report it; raising would turn a result into
    # an error. An earlier version of this test asserted a refusal that should not exist.
    r = ag.threshold_ec(np.cumsum(np.ones(100)) * 1e6, "tar")
    assert np.isfinite(r["rho1"]) and np.isfinite(r["rho2"])


# ==========================================================
# Houck, Wolffram and the error-correction form
# ==========================================================
def test_the_houck_decomposition_accounts_for_the_whole_price_change():
    """Cumulated rises plus cumulated falls must equal the total change. If they do not, the
    partial sums were built wrongly and every coefficient is meaningless."""
    rng = np.random.default_rng(37)
    worst = 0.0
    for _ in range(200):
        pin = 100 + np.cumsum(rng.normal(0, 2, 150))
        pout = 1.3 * pin + 20 + rng.normal(0, 3, 150)
        worst = max(worst, ag.houck(pout, pin)["decomposition gap"])
    assert worst < 1e-9, f"worst gap {worst:.3e}"


def test_houck_and_wolffram_carry_the_cointegration_caveat():
    h = ag.houck(LR["retail"], LR["farm"])
    w = ag.wolffram(LR["retail"], LR["farm"])
    assert any("cointegrated" in n for n in h["note"])
    assert any("error-correction" in n for n in w["note"])


def test_wolffram_adds_the_trends_houck_omits():
    w = ag.wolffram(LR["retail"], LR["farm"])
    assert set(w["coefficients"].index) == {"intercept", "β⁺ (rises)", "β⁻ (falls)",
                                            "δ⁺ (rising periods)", "δ⁻ (falling periods)"}
    assert np.isfinite(w["joint p"]) and w["joint p"] != w["p"]


def test_the_error_correction_form_finds_the_asymmetry_that_was_built_in():
    """Two demonstrations, because the two asymmetries interfere. Each must find its own and
    correctly fail to find the other — which is what makes them a test rather than a display."""
    lr = ag.error_correction_asymmetry(LR["retail"], LR["farm"])
    assert lr["long run p"] < 0.05, "the long-run asymmetry was built in and must be found"
    assert lr["short run p"] > 0.05, "no short-run asymmetry was built in"
    assert lr["theta_neg"] < lr["theta_pos"], "a gap below must close faster here"
    sr = ag.error_correction_asymmetry(SR["retail"], SR["farm"])
    assert sr["short run p"] < 0.05, "the short-run asymmetry was built in and must be found"
    assert sr["beta_pos"] > sr["beta_neg"], "rises must pass through faster here"


def test_the_two_asymmetries_are_reported_as_separate_claims():
    r = ag.error_correction_asymmetry(LR["retail"], LR["farm"])
    joined = " ".join(r["note"])
    assert "two different claims" in joined
    assert r["short run p"] != r["long run p"]
    assert np.isfinite(r["joint p"])


def test_the_transmission_elasticity_states_what_it_does_not_say():
    r = ag.transmission_elasticity(LR["retail"], LR["farm"], log=True)
    assert np.isfinite(r["elasticity"])
    assert any("market power" in n for n in r["note"])


# ==========================================================
# market integration
# ==========================================================
def test_half_lives_follow_the_speed_of_adjustment():
    """Faster adjustment must give a shorter half-life, and the formula must match its own
    definition. Verified against a simulated decay path rather than only against the formula."""
    rng = np.random.default_rng(41)
    prev = np.inf
    for rho in (-0.1, -0.25, -0.5, -0.8):
        e = np.zeros(2000)
        for t in range(1, 2000):
            e[t] = e[t - 1] + rho * e[t - 1] + rng.normal(0, 1)
        r = ag.engle_granger(e, lags=1)
        hl = r["half life"]
        assert np.isfinite(hl) and hl < prev, (rho, hl, prev)
        prev = hl
        # the independent route: propagate a unit shock and see when it crosses one half
        x, steps = 1.0, 0
        while x > 0.5 and steps < 10000:
            x = x * (1 + r["rho"])
            steps += 1
        assert abs(hl - steps) <= 1.0, (rho, hl, steps)


def test_integration_reports_both_the_radial_and_the_pairwise_structure():
    import pandas as pd
    rng = np.random.default_rng(43)
    centre = 100 + np.cumsum(rng.normal(0, 2, 300))
    cols = {"centre": centre}
    for j in range(1, 4):
        dev = np.zeros(300)
        for i in range(1, 300):
            dev[i] = 0.6 * dev[i - 1] + rng.normal(0, 2)
        cols[f"m{j}"] = centre + 5 * j + dev
    r = ag.integration(pd.DataFrame(cols), reference="centre")
    assert len(r["table"]) == 6                     # 4 markets choose 2
    assert len(r["radial"]) == 3 and len(r["pairwise"]) == 3
    assert r["reference"] == "centre"
    assert any("Ravallion" in n or "radial" in n for n in r["note"])


def test_integration_checks_its_inputs():
    import pandas as pd
    with pytest.raises(ValueError, match="at least two markets"):
        ag.integration(pd.DataFrame({"a": np.arange(50.0)}))
    with pytest.raises(ValueError, match="too few"):
        ag.integration(pd.DataFrame({"a": np.arange(10.0), "b": np.arange(10.0)}))
    with pytest.raises(ValueError, match="not one of"):
        ag.integration(pd.DataFrame({"a": np.arange(50.0), "b": np.arange(50.0)}),
                       reference="c")


@pytest.mark.parametrize("true_w", [(0.60, 0.30, 0.10), (0.20, 0.70, 0.10),
                                    (0.34, 0.33, 0.33), (0.50, 0.40, 0.10)])
def test_parity_bounds_recovers_known_regime_probabilities(true_w):
    """**Two variances are required and the model is not identified without them.** With one σ
    the at-parity density is exactly the equal mixture of the two half-normals, so the three
    densities are linearly dependent and the likelihood is flat along a line in the weights.
    Measured on this very test: the single-variance version recovered σ to 3% and returned
    (0.17, 0.55, 0.28) for a true (0.60, 0.30, 0.10)."""
    rng = np.random.default_rng(47)
    n = 800
    sv, su = 0.3, 2.0
    p1 = 100 + rng.normal(0, 5, n)
    T = np.full(n, 8.0)
    u = rng.random(n)
    r = np.zeros(n)
    m1 = u < true_w[0]
    r[m1] = rng.normal(0, sv, int(m1.sum()))
    m2 = (u >= true_w[0]) & (u < true_w[0] + true_w[1])
    r[m2] = -np.abs(rng.normal(0, su, int(m2.sum())))
    m3 = u >= true_w[0] + true_w[1]
    r[m3] = np.abs(rng.normal(0, su, int(m3.sum())))
    est = ag.parity_bounds(p1, p1 + T + r, T)
    assert np.max(np.abs(est["probabilities"] - np.array(true_w))) < 0.06, \
        est["probabilities"]
    assert est["sigma_v"] == pytest.approx(sv, rel=0.4)
    assert est["sigma_u"] == pytest.approx(su, rel=0.2)
    assert est["identified"]
    assert any("not identified at all" in n for n in est["note"])


def test_parity_bounds_says_when_the_weights_are_weakly_identified():
    """When the two dispersions converge the densities approach collinearity and the weights
    stop being separable. The engine must say so rather than return confident numbers."""
    rng = np.random.default_rng(53)
    n = 600
    p1 = 100 + rng.normal(0, 5, n)
    T = np.full(n, 8.0)
    r = rng.normal(0, 2.0, n)            # one dispersion only: nothing to separate
    est = ag.parity_bounds(p1, p1 + T + r, T)
    if not est["identified"]:
        assert any("weakly identified" in n for n in est["note"])


def test_parity_bounds_checks_its_transfer_cost():
    rng = np.random.default_rng(59)
    p1 = 100 + rng.normal(0, 5, 100)
    with pytest.raises(ValueError, match="cannot be negative"):
        ag.parity_bounds(p1, p1 + 8, -1.0)
    with pytest.raises(ValueError, match="one number or one per period"):
        ag.parity_bounds(p1, p1 + 8, np.ones(50))
    with pytest.raises(ValueError, match="no variation"):
        ag.parity_bounds(p1, p1 + 8.0, 8.0)


# ==========================================================
# marketing margins
# ==========================================================
def test_the_margin_identity_holds_and_is_checked():
    m = ag.margins(LR["retail"], LR["farm"])
    assert m["identity gap"] < 1e-9
    assert np.allclose(m["margin"], np.asarray(LR["retail"]) - np.asarray(LR["farm"]))
    assert np.allclose(m["share"] + m["relative"], 1.0, atol=1e-12)


@pytest.mark.parametrize("dgp,expected", [("absolute", "absolute"), ("relative", "relative")])
def test_the_margin_model_selection_recovers_the_data_generating_process(dgp, expected):
    rng = np.random.default_rng(61)
    R = 15 + np.cumsum(rng.normal(0, 0.3, 300))
    F = (R - 3.0 if dgp == "absolute" else 0.65 * R) + rng.normal(0, 0.05, 300)
    m = ag.margins(R, F)
    assert m["best model"].startswith(expected), m["best model"]


def test_a_negative_margin_is_flagged_rather_than_averaged_over():
    rng = np.random.default_rng(67)
    R = 15 + rng.normal(0, 0.5, 100)
    F = R + 0.5                           # farm above retail: impossible for long
    m = ag.margins(R, F)
    assert m["negative periods"] > 50
    assert any("negative margin" in n for n in m["note"])


def test_margins_need_a_positive_retail_price():
    with pytest.raises(ValueError, match="strictly positive"):
        ag.margins(np.r_[np.ones(29), 0.0], np.ones(30) * 0.5)


# ==========================================================
# seasonality
# ==========================================================
TRUE_IDX = np.array([0.88, 0.86, 0.92, 1.02, 1.15, 1.22, 1.18, 1.10, 1.00, 0.95, 0.86, 0.86])
TRUE_IDX = TRUE_IDX * 12 / TRUE_IDX.sum()


def test_the_seasonal_indices_recover_a_known_pattern():
    rng = np.random.default_rng(71)
    for n_years, noise, tol in ((8, 0.01, 0.015), (20, 0.03, 0.02)):
        t = np.arange(12 * n_years)
        y = (100 * 1.004 ** t) * TRUE_IDX[t % 12] * (1 + rng.normal(0, noise, t.size))
        r = ag.seasonal_index(y, 12)
        assert np.max(np.abs(r["index"] - TRUE_IDX)) < tol


def test_the_indices_average_exactly_one():
    rng = np.random.default_rng(73)
    for s in (4, 6, 12):
        y = 100 * np.exp(0.002 * np.arange(12 * s)) * (1 + rng.normal(0, 0.05, 12 * s))
        r = ag.seasonal_index(np.abs(y), s)
        assert r["index"].mean() == pytest.approx(1.0, abs=1e-14)
        assert r["normalisation gap"] < 1e-14


def test_the_stable_seasonality_test_holds_its_size():
    """On a trending series with no seasonal pattern it must reject about 5% of the time. A test
    that fires on noise would have every deseasonalised series fitting the irregular."""
    rng = np.random.default_rng(79)
    rej = 0
    for _ in range(300):
        y = 100 * 1.003 ** np.arange(96) * (1 + rng.normal(0, 0.04, 96))
        rej += ag.seasonal_index(y, 12)["stable p"] < 0.05
    assert 0.01 <= rej / 300 <= 0.10, f"rejection rate {rej / 300:.3f}"


def test_the_stable_seasonality_test_finds_a_real_pattern():
    rng = np.random.default_rng(83)
    t = np.arange(96)
    y = 100 * 1.003 ** t * TRUE_IDX[t % 12] * (1 + rng.normal(0, 0.03, t.size))
    assert ag.seasonal_index(y, 12)["stable p"] < 1e-6


def test_the_moving_seasonality_test_returns_a_number_at_all():
    """It returned nan on every series in the first version, because the error term was taken
    from within-cell variation and a monthly series has exactly one ratio per (month, year)
    cell. The second version selected complete seasons instead of complete years, which — since
    the centred moving average truncates the first and last half-period — selected nothing."""
    rng = np.random.default_rng(89)
    t = np.arange(12 * 10)
    y = 100 * 1.003 ** t * TRUE_IDX[t % 12] * (1 + rng.normal(0, 0.03, t.size))
    r = ag.seasonal_index(y, 12)
    assert np.isfinite(r["moving F"]) and np.isfinite(r["moving p"])
    assert any("Moving seasonality" in n or "موسمية المتحرّكة" in n for n in r["note"])


def test_the_moving_seasonality_test_fires_when_the_pattern_drifts():
    rng = np.random.default_rng(97)
    rej = n = 0
    for _ in range(60):
        t = np.arange(12 * 12)
        drift = np.linspace(0, 1, t.size)
        idx = TRUE_IDX[t % 12] * (1 - drift) + drift        # the pattern flattens entirely
        y = 100 * 1.003 ** t * idx * (1 + rng.normal(0, 0.02, t.size))
        p = ag.seasonal_index(y, 12)["moving p"]
        if np.isfinite(p):
            rej += p < 0.05
            n += 1
    assert n >= 50
    assert rej / n >= 0.8, f"only fired on {rej}/{n} drifting patterns"


def test_the_moving_seasonality_test_reports_its_own_measured_size():
    rng = np.random.default_rng(101)
    t = np.arange(12 * 10)
    y = 100 * 1.003 ** t * TRUE_IDX[t % 12] * (1 + rng.normal(0, 0.03, t.size))
    r = ag.seasonal_index(y, 12)
    assert any("screening device" in n for n in r["note"])


def test_the_robust_option_resists_one_shocked_year():
    rng = np.random.default_rng(103)
    t = np.arange(12 * 10)
    y = 100 * 1.003 ** t * TRUE_IDX[t % 12] * (1 + rng.normal(0, 0.02, t.size))
    y[36:48] *= 0.5                                   # one failed year
    mean_err = np.max(np.abs(ag.seasonal_index(y, 12)["index"] - TRUE_IDX))
    med_err = np.max(np.abs(ag.seasonal_index(y, 12, robust=True)["index"] - TRUE_IDX))
    assert med_err <= mean_err, (mean_err, med_err)


def test_seasonality_checks_its_inputs():
    with pytest.raises(ValueError, match="at least 2"):
        ag.seasonal_index(np.ones(50), 1)
    with pytest.raises(ValueError, match="cannot support a period"):
        ag.seasonal_index(np.ones(10), 12)
    with pytest.raises(ValueError, match="strictly positive"):
        ag.seasonal_index(np.r_[np.ones(40), -1.0], 12)
    with pytest.raises(ValueError, match="labels"):
        ag.seasonal_index(np.ones(48) + 1, 12, labels=["one"])


# ==========================================================
# parity and terms of trade
# ==========================================================
def test_the_terms_of_trade_read_exactly_one_hundred_at_the_base():
    rng = np.random.default_rng(107)
    rec = 100 * 1.05 ** np.arange(20) * (1 + rng.normal(0, 0.01, 20))
    paid = 100 * 1.08 ** np.arange(20) * (1 + rng.normal(0, 0.01, 20))
    for b in (0, 7, 19):
        r = ag.parity(np.abs(rec), np.abs(paid), base=b)
        assert r["terms of trade"][b] == pytest.approx(100.0, abs=1e-12)
        assert r["received index"][b] == pytest.approx(100.0, abs=1e-12)


def test_received_prices_can_rise_while_the_terms_of_trade_fall():
    """The point the measure exists to make, as arithmetic rather than as a remark."""
    rec = 100 * 1.05 ** np.arange(15)
    paid = 100 * 1.08 ** np.arange(15)
    r = ag.parity(rec, paid, base=0)
    assert r["received index"][-1] > 100
    assert r["terms of trade"][-1] < 100


def test_the_parity_price_is_the_base_price_scaled_by_prices_paid():
    rec = 100 * 1.05 ** np.arange(12)
    paid = 100 * 1.08 ** np.arange(12)
    r = ag.parity(rec, paid, base=0, base_price=1000.0)
    assert np.allclose(r["table"]["parity price"], 1000.0 * r["paid index"] / 100.0)


def test_parity_checks_its_base():
    rec = np.ones(10) * 100
    with pytest.raises(ValueError, match="outside"):
        ag.parity(rec, rec, base=20)
    with pytest.raises(ValueError, match="strictly positive"):
        ag.parity(np.r_[rec[:-1], -1.0], rec, base=0)
    with pytest.raises(ValueError, match="observations"):
        ag.parity(rec, rec[:-1], base=0)


# ==========================================================
# instability
# ==========================================================
@pytest.mark.parametrize("g", [0.0, 0.02, 0.10, 0.35])
def test_coppocks_index_is_exactly_zero_on_a_constant_growth_series(g):
    """The cleanest available check on this implementation. A series growing at a constant rate
    has no variability in its growth rate, whatever that rate is."""
    y = 100 * (1 + g) ** np.arange(25)
    r = fe.instability(y)
    assert abs(r["coppock"]) < 1e-9, r["coppock"]
    assert r["growth"] == pytest.approx(100 * g, abs=1e-9)


def test_the_cuddy_della_valle_index_never_exceeds_its_own_cv():
    """Because √(1 − R̄²) ≤ 1. An index reported above its CV means the two were computed on
    different samples."""
    rng = np.random.default_rng(109)
    worst = -np.inf
    equalities = 0
    for _ in range(400):
        y = (100 + np.cumsum(rng.normal(0, 3, 30)) if rng.random() < 0.5
             else 100 * 1.03 ** np.arange(30) * (1 + rng.normal(0, 0.05, 30)))
        r = fe.instability(np.abs(y) + 1)
        worst = max(worst, r["cdvi"] - r["cv"])
        equalities += abs(r["cdvi"] - r["cv"]) < 1e-9
    assert worst <= 1e-12, f"CDVI exceeded CV by {worst:.3e}"
    assert equalities > 0, "no trendless draw appeared, so equality is untested"


def test_the_index_matches_its_closed_form():
    y = np.array([100., 112., 108., 125., 131., 128., 145., 152., 149., 163.])
    t = np.arange(10.)
    X = np.column_stack([np.ones(10), t])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    r2 = 1 - (e @ e) / ((y - y.mean()) ** 2).sum()
    adj = 1 - (1 - r2) * 9 / 8
    cv = 100 * y.std(ddof=1) / y.mean()
    r = fe.instability(y)
    assert r["cv"] == pytest.approx(cv, rel=1e-14)
    assert r["cdvi"] == pytest.approx(cv * np.sqrt(1 - adj), rel=1e-12)


def test_a_linear_trend_on_a_multiplicative_series_is_flagged():
    """Measured: on a series growing 15% a year the linear-trend index reads about 48% where the
    log-linear index reads about 8%. Agricultural series usually grow multiplicatively and the
    applied literature almost always fits a straight line."""
    rng = np.random.default_rng(113)
    y = 100 * 1.15 ** np.arange(30) * (1 + rng.normal(0, 0.08, 30))
    lin = fe.instability(y, "linear")
    exp = fe.instability(y, "exponential")
    assert exp["cdvi"] < 0.5 * lin["cdvi"], (lin["cdvi"], exp["cdvi"])
    assert any("multiplicative" in n for n in lin["note"])
    assert not any("multiplicative" in n for n in exp["note"])


def test_the_exponential_trend_leaves_nothing_on_a_pure_exponential():
    for g in (0.02, 0.10, 0.35):
        y = 100 * (1 + g) ** np.arange(25)
        assert fe.instability(y, "exponential")["cdvi"] < 1e-9


def test_the_panel_reports_both_rankings_and_names_what_moved():
    p = fe.instability_panel(WHEAT["frame"])
    assert len(p["table"]) == 4
    assert set(p["table"].columns) >= {"CV %", "Cuddy-Della Valle %", "Coppock %",
                                       "rank by CV", "rank by CDVI", "places moved"}
    moved = set(p["table"].index[p["table"]["places moved"] > 0].astype(str))
    assert set(p["changed"]) == moved
    assert p["changed"], ("the demonstration is built so the ranking changes; if it stops "
                          "changing the demonstration no longer demonstrates anything")


def test_instability_checks_its_inputs():
    with pytest.raises(ValueError, match="too few"):
        fe.instability([1.0, 2.0])
    with pytest.raises(ValueError, match="mean is zero"):
        fe.instability([-1.0, 1.0, -1.0, 1.0])
    with pytest.raises(ValueError, match="linear, quadratic or exponential"):
        fe.instability(np.arange(1.0, 20.0), trend="cubic")
    with pytest.raises(ValueError, match="strictly positive"):
        fe.instability(np.r_[np.arange(1.0, 20.0), -5.0], trend="exponential")
    import pandas as pd
    with pytest.raises(ValueError, match="at least four"):
        fe.instability_panel(pd.DataFrame({"a": [1.0, 2.0]}))


# ==========================================================
# budgets
# ==========================================================
def _budget():
    d = BUDGET
    return fe.budget(d["yield"], d["price"], d["variable"], d["fixed"], area=d["area"],
                     byproduct=d["byproduct"], unit=d["unit"])


def test_the_budget_identities_hold():
    b = _budget()
    d = BUDGET
    assert b["gross output"] == pytest.approx(d["yield"] * d["price"] + d["byproduct"],
                                              rel=1e-14)
    assert b["gross margin"] == pytest.approx(b["gross output"] - b["total variable cost"],
                                              rel=1e-14)
    assert b["net margin"] == pytest.approx(b["gross margin"] - b["total fixed cost"],
                                            rel=1e-14)
    assert b["total variable cost"] == pytest.approx(sum(d["variable"].values()), rel=1e-14)
    assert b["total fixed cost"] == pytest.approx(sum(d["fixed"].values()), rel=1e-14)


def test_every_break_even_is_verified_by_substitution():
    """A break-even is a division, and a division is easy to get backwards. Substituting it back
    into the budget is the check that it answers the question it is labelled with."""
    b = _budget()
    d = BUDGET
    tvc, tfc = b["total variable cost"], b["total fixed cost"]
    gm_at = b["break-even yield (variable)"] * d["price"] + d["byproduct"] - tvc \
        - d["byproduct"]
    nm_at = b["break-even yield (total)"] * d["price"] + d["byproduct"] - tvc - tfc \
        - d["byproduct"]
    assert abs(gm_at) < 1e-9, gm_at
    assert abs(nm_at) < 1e-9, nm_at
    assert b["substitution check"] < 1e-9
    # and the price break-evens, the same way
    assert abs(d["yield"] * b["break-even price (variable)"] - tvc) < 1e-9
    assert abs(d["yield"] * b["break-even price (total)"] - tvc - tfc) < 1e-9


def test_the_total_cost_break_even_is_above_the_variable_cost_one():
    b = _budget()
    assert b["break-even yield (total)"] > b["break-even yield (variable)"]
    assert b["break-even price (total)"] > b["break-even price (variable)"]
    assert any("Two break-evens, two questions" in n for n in b["note"])


def test_an_item_in_both_cost_categories_is_refused():
    """Counting it twice inflates total cost while leaving the gross margin wrong, so the two
    break-evens disagree in a way nothing in the output would reveal."""
    with pytest.raises(ValueError, match="both cost categories"):
        fe.budget(10.0, 100.0, {"labour": 50.0}, {"labour": 50.0})


def test_the_budget_distinguishes_the_two_decisions_when_they_differ():
    b = fe.budget(10.0, 100.0, {"inputs": 400.0}, {"rent": 900.0})
    assert b["gross margin"] > 0 > b["net margin"]
    assert any("two different conclusions" in n for n in b["note"])


def test_a_budget_with_no_variable_costs_says_its_gross_margin_is_not_one():
    b = fe.budget(10.0, 100.0, {}, {"rent": 500.0})
    assert b["gross margin"] == pytest.approx(b["gross output"], rel=1e-14)
    assert any("is not one" in n for n in b["note"])


def test_budget_inputs_are_checked():
    with pytest.raises(ValueError, match="cannot be negative"):
        fe.budget(-1.0, 100.0, {"a": 1.0})
    with pytest.raises(ValueError, match="area must be positive"):
        fe.budget(1.0, 100.0, {"a": 1.0}, area=0.0)
    with pytest.raises(ValueError, match="cost cannot be negative"):
        fe.budget(1.0, 100.0, {"a": -1.0})


def test_the_yield_and_price_elasticities_are_identical():
    """Because output is their product and the margin cannot tell them apart. A sensitivity
    table that ranks them differently has an arithmetic error in it, which is why this is
    asserted rather than assumed."""
    b = _budget()
    s = fe.budget_sensitivity(b)
    el = s["elasticities"].iloc[:, 0]
    assert el["yield"] == pytest.approx(el["price"], rel=1e-12)
    assert s["yield price gap"] < 1e-9


def test_the_cost_elasticity_is_the_negative_of_the_cost_share():
    b = _budget()
    s = fe.budget_sensitivity(b)
    el = s["elasticities"].iloc[:, 0]
    assert el["variable cost"] == pytest.approx(
        -b["total variable cost"] / b["net margin"], rel=1e-9)
    assert el["fixed cost"] == pytest.approx(
        -b["total fixed cost"] / b["net margin"], rel=1e-9)


def test_the_sensitivity_table_passes_through_the_base_case():
    b = _budget()
    s = fe.budget_sensitivity(b, swing=0.25, steps=11)
    mid = s["table"].loc["+0%"]
    assert np.allclose(mid.to_numpy(float), b["net margin"], rtol=1e-12)


def test_the_partial_budget_identity_holds():
    p = fe.partial_budget(4200, 800, 2100, 350)
    assert p["gains"] == pytest.approx(5000.0, rel=1e-14)
    assert p["losses"] == pytest.approx(2450.0, rel=1e-14)
    assert p["net"] == pytest.approx(2550.0, rel=1e-14)
    assert p["ratio"] == pytest.approx(5000.0 / 2450.0, rel=1e-14)


def test_a_negative_quadrant_is_refused_with_the_reason():
    with pytest.raises(ValueError, match="opposite quadrant"):
        fe.partial_budget(added_returns=-100.0)


def test_the_partial_budget_warns_about_double_counting():
    p = fe.partial_budget(4200, 800, 0.0, 0.0)
    assert not np.isfinite(p["ratio"])
    assert any("entered twice" in n for n in p["note"])


def test_the_demonstrations_are_labelled_as_constructed():
    for k in ("wheat", "prices", "prices_shortrun", "budget"):
        d = fe.demo(k)
        assert d.get("note")
        assert any("not observations" in n or "not a survey" in n for n in d["note"])
    assert any("recoverable at its true slope" in n
               for n in fe.demo("prices_shortrun")["note"])
    with pytest.raises(ValueError, match="unknown demonstration"):
        fe.demo("gravity")


# ==========================================================
# the reporters
# ==========================================================
_KW = dict(n=238, slope=1.3364, slope_p=2.4e-11, r2=0.9912, beta_pos=1.3312,
           beta_neg=1.3401, sr_p=0.8412, theta_pos=-0.0544, theta_neg=-0.3871,
           lr_p=0.0102, hl_above=12.39, hl_below=1.41, houck_pos=1.2292,
           houck_neg=1.2139, houck_p=0.5382, decomp_gap=0.0, cointegrated=True,
           names=("retail", "farm"), kind="tar", tau=-1.4603, rho1=-0.1361, rho2=-0.3412,
           phi=5.2841, phi_p=0.0241, cv5=4.8912, sym_F=6.0921, naive_p=0.0141,
           boot_p=0.0502, flat=0.0164, n_high=118, n_low=120, reps=199, markets=4,
           pairs=6, reference="central market", hl_ref=2.14, hl_other=1.62, lop_pairs=2,
           at_parity=0.5991, below=0.3028, above=0.0981, sigma_v=0.2918, sigma_u=1.9541,
           identified=True, share=0.6214, share_min=0.5412, share_max=0.7012,
           margin=52.41, rel=37.86, markup=60.91, identity_gap=0.0,
           best="mixed (M = a + b·R)", const=-8.21, slope_m=0.4012, p_const=0.0021,
           p_slope=1.2e-18, negative=0, period=12, peak="June", trough="December",
           peak_val=109.31, trough_val=90.62, swing=18.69, norm_gap=1.1e-16,
           stable_F=142.81, stable_p=5.4e-124, moving_F=3.912, moving_p=0.0004,
           robust=False, base_label="1996", tot_end=73.35, tot_min=73.35, worst="2010",
           rec_change=71.03, paid_change=133.16, parity_price=2681.4, actual_pct=73.35,
           has_parity=True, cv=17.4621, cdvi=6.0981, coppock=8.2451, adj_r2=0.8781,
           growth=1.8752, band="low", trend="linear", changed="wheat, maize", n_changed=2,
           n_series=4, unit="feddan", area=5.0, gross=23175.0, tvc=14250.0, tfc=8550.0,
           gm=8925.0, nm=375.0, be_yv=12.3913, be_yt=19.8261, be_pv=770.27,
           be_pt=1232.43, check=1.8e-12, yield_=18.5, bcr=1.0165,
           top_driver="price", top_el=56.7333, yp_gap=1.4e-14)
_KW["slope"] = 1.3364
TOPICS = ["transmission", "threshold", "integration", "margins", "seasonality", "parity",
          "instability", "budget"]
# `None` is matched case-sensitively: a case-insensitive match finds "none" inside words such
# as "nonetheless", which is how the v2.2 version of this test first failed on correct prose.
_LEAK = __import__("re").compile(r"(?i:\bnan\b)|\bNone\b|\{|\}|%s")


@pytest.mark.parametrize("topic", TOPICS)
@pytest.mark.parametrize("lang", ["en", "ar"])
def test_every_methodology_paragraph_is_written_and_cited(topic, lang):
    txt, refs = agr.methodology(topic, lang, **_KW)
    assert isinstance(txt, str), f"{topic}/{lang} returned {type(txt).__name__}, not a string"
    assert len(txt) > 600, f"{topic}/{lang} is too short at {len(txt)}"
    assert refs and set(refs) <= set(agr.REFS.values())
    m = _LEAK.search(txt)
    assert not m, f"{topic}/{lang} leaked {txt[max(0, m.start() - 60):m.end() + 20]!r}"


def test_a_methodology_call_with_nothing_supplied_still_returns_prose():
    """Every placeholder must degrade to a dash rather than to the word nan, because the
    paragraph reaches the reader's page either way."""
    for topic in TOPICS:
        for lang in ("en", "ar"):
            txt, refs = agr.methodology(topic, lang)
            assert isinstance(txt, str) and len(txt) > 400, (topic, lang, len(txt))
            assert not __import__("re").search(r"(?i)\bnan\b", txt), topic


def test_the_transmission_paragraph_separates_the_two_asymmetries():
    txt, _ = agr.methodology("transmission", "en", **_KW)
    assert "two claims, not one" in txt
    assert "reporting an ambiguity" in txt


def test_the_transmission_paragraph_switches_on_cointegration():
    a, _ = agr.methodology("transmission", "en", **_KW)
    b, _ = agr.methodology("transmission", "en", **{**_KW, "cointegrated": False})
    assert "misspecified in that case" in a
    assert "not established" in b and "misspecified in that case" not in b


def test_the_threshold_paragraph_says_the_f_table_is_invalid():
    txt, _ = agr.methodology("threshold", "en", **_KW)
    assert "which is not valid" in txt
    assert "16%" in txt
    assert "does not shrink" in txt


def test_the_threshold_paragraph_calls_a_flat_profile_flat():
    a, _ = agr.methodology("threshold", "en", **{**_KW, "flat": 0.001})
    b, _ = agr.methodology("threshold", "en", **{**_KW, "flat": 0.25})
    assert "nearly flat" in a and "not identified" in a
    assert "genuine feature" in b


def test_the_integration_paragraph_states_the_identification_condition():
    a, _ = agr.methodology("integration", "en", **_KW)
    b, _ = agr.methodology("integration", "en", **{**_KW, "identified": False})
    assert "not identified at all" in a
    assert "weakly identified" in b


def test_the_instability_paragraph_quantifies_the_trend_it_removed():
    txt, _ = agr.methodology("instability", "en", **_KW)
    assert "percentage points of the raw CV were trend" in txt
    assert "exactly zero" in txt
    assert "arithmetically impossible" in txt


def test_the_budget_paragraph_keeps_the_two_decisions_apart():
    txt, _ = agr.methodology("budget", "en", **_KW)
    assert "Two break-evens, two questions" in txt
    assert "verified by substitution" in txt
    assert "identical" in txt


@pytest.mark.parametrize("topic", TOPICS)
def test_code_comes_in_all_three_languages(topic):
    c = agr.code(topic)
    assert set(c) == {"Python", "R", "Stata"}
    assert all(len(v) > 150 for v in c.values())


def test_an_unknown_topic_is_an_error():
    with pytest.raises(KeyError):
        agr.methodology("hedonic", "en")


# ==========================================================
# the wing renders — strict rule
# ==========================================================
@pytest.mark.parametrize("lang", ["en", "ar"])
@pytest.mark.parametrize("mode", [True, False])
def test_the_wing_renders_in_both_languages_and_both_modes(lang, mode):
    assert_renders(lang, label=f"agmarkets/{mode}", nav="agmarkets", ag_expert=mode)


@pytest.mark.parametrize("series", ["prices", "prices_shortrun"])
def test_both_demonstration_pairs_render(series):
    assert_renders(nav="agmarkets", tr_src=series, th_src=series, mg_src=series,
                   se_src=series)


@pytest.mark.parametrize("kind", ["tar", "mtar"])
def test_both_threshold_forms_render(kind):
    assert_renders(nav="agmarkets", ag_th_kind=kind)


@pytest.mark.parametrize("trim", [0.05, 0.40])
def test_every_trim_renders(trim):
    assert_renders(nav="agmarkets", ag_th_trim=trim)


def test_the_longest_lag_renders():
    assert_renders(nav="agmarkets", tr_lags=6, ag_th_lags=6)


@pytest.mark.parametrize("n", [2, 5])
def test_every_market_count_renders(n):
    assert_renders(nav="agmarkets", ag_in_n=n)


@pytest.mark.parametrize("spread", [0.0, 0.9])
def test_both_extremes_of_market_drift_render(spread):
    assert_renders(nav="agmarkets", ag_in_spread=spread)


def test_a_zero_transfer_cost_renders():
    assert_renders(nav="agmarkets", ag_in_cost=0.0)


@pytest.mark.parametrize("period", [4, 6, 12])
def test_every_seasonal_period_renders(period):
    assert_renders(nav="agmarkets", ag_se_period=period)


def test_the_robust_seasonal_option_renders():
    assert_renders(nav="agmarkets", ag_se_robust=True)


@pytest.mark.parametrize("trend", ["linear", "exponential", "quadratic"])
def test_every_instability_trend_renders(trend):
    assert_renders(nav="agmarkets", ag_is_trend=trend)


def test_a_flat_terms_of_trade_renders():
    assert_renders(nav="agmarkets", ag_pa_rec=0.0, ag_pa_paid=0.0, ag_pa_years=5)


def test_the_last_year_as_base_renders():
    assert_renders(nav="agmarkets", ag_pa_years=10, ag_pa_base=9)


def test_no_base_price_renders():
    assert_renders(nav="agmarkets", ag_pa_bp=0.0)


@pytest.mark.parametrize("field,value", [("ag_bu_y", 0.0), ("ag_bu_p", 0.0),
                                         ("ag_bu_sw", 0.5)])
def test_every_degenerate_budget_input_renders(field, value):
    assert_renders(nav="agmarkets", **{field: value})
