"""International trade and the open economy — v2.5, Catalogue §2.4.

Every claim the wing makes in prose is a claim something here can falsify. The ones that caught
real faults while this release was being written are marked in place:

  * PPML had NO INTERCEPT when no fixed effect was given — true slopes of +0.5/+0.5 came back as
    +0.65/+1.42, because the fixed-effect part was zero and every coefficient absorbed the
    missing constant.
  * Dornbusch's overshoot factor was 1 + 1/(θλσ), which is not the solution to the system: 5.44
    where the saddle path gives 2.67. Caught because the simulated path and the "closed form"
    disagreed by 3.16.
  * Pair fixed effects annihilated every covariate and the failure surfaced as "SVD did not
    converge", naming neither the variable nor the reason.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analytics import gravity as gv
from analytics import openecon as oe
from analytics import trade_report as tdr
from analytics import tradeindex as ti
from tests.strict_render import assert_renders

TOPICS = ("gravity", "comparison", "advantage", "iit", "concentration", "elasticities",
          "passthrough", "openmacro")


# ==========================================================
# the gravity model
# ==========================================================
def test_the_adding_up_property_holds_to_machine_precision():
    """Poisson's first-order condition for a fixed effect: fitted flows sum to actual flows
    within every level of it. An identity, not a diagnostic — it either holds or the estimation
    has not converged."""
    d = gv.demo("panel", seed=2025)
    r = gv.ppml(d["data"], "trade", ["ldist", "rta", "border"],
                ["exporter_year", "importer_year"], cluster="pair")
    assert r["converged"]
    for f, gap in r["adding up"].items():
        assert gap < 1e-9, f"{f}: adding-up gap {gap:.3e}"
    assert r["total gap"] < 1e-12


def test_absorbing_the_fixed_effects_equals_including_them_as_dummies():
    """The whole point of alternating projections is that it changes nothing but the cost.

    On panels where statsmodels' own IRLS converges, the coefficients agree to machine precision.
    On the small, parameter-heavy ones it does not converge, and the arbiter is Poisson's own
    first-order condition rather than either implementation's say-so: on a 10-country, 3-year
    panel the absorbed estimator reached a deviance of 226.07 against statsmodels' 307.29, with
    adding-up gaps of 3e-09 and 7e-12 against 4e-04 and 2.4e-01. So the disagreement is
    statsmodels stopping early, and this test asserts agreement only where it has not.
    """
    sm = pytest.importorskip("statsmodels.api")
    compared = 0
    for nc, ny, seed in ((8, 2, 5), (12, 3, 2025), (10, 3, 2025), (9, 2, 77)):
        d = gv.demo("panel", n_countries=nc, n_years=ny, seed=seed)["data"]
        r = gv.ppml(d, "trade", ["ldist", "rta", "border"],
                    ["exporter_year", "importer_year"])
        dummies = pd.get_dummies(d[["exporter_year", "importer_year"]], drop_first=True,
                                 dtype=float)
        X = pd.concat([d[["ldist", "rta", "border"]], dummies], axis=1).to_numpy(float)
        X = sm.add_constant(X)
        y = d["trade"].to_numpy(float)
        start = np.zeros(X.shape[1])
        start[0] = np.log(max(y.mean(), 1e-8))
        try:
            glm = sm.GLM(y, X, family=sm.families.Poisson()).fit(start_params=start,
                                                                 maxiter=400, tol=1e-12)
            mu_sm = np.asarray(glm.predict(X), dtype=float)
        except Exception:
            continue                      # statsmodels overflowed; nothing to compare against
        # has statsmodels converged? its own first-order condition says.
        their_gap = 0.0
        for col in ("exporter_year", "importer_year"):
            g = pd.factorize(d[col])[0]
            gy = np.bincount(g, weights=y)
            their_gap = max(their_gap, float(np.abs(gy - np.bincount(g, weights=mu_sm)).max()
                                             / max(gy.max(), 1.0)))
        if their_gap > 1e-6:
            # then ours must be the better fit, and that is itself the assertion
            with np.errstate(divide="ignore", invalid="ignore"):
                t = np.where(y > 0, y * np.log(np.where(y > 0, y, 1.0) / mu_sm), 0.0)
            their_dev = 2.0 * float(np.sum(t - (y - mu_sm)))
            assert r["deviance"] <= their_dev + 1e-6, (
                f"statsmodels stopped at an adding-up gap of {their_gap:.2e} and still reached "
                f"a lower deviance ({their_dev:.4f}) than the absorbed estimator "
                f"({r['deviance']:.4f})")
            continue
        gap = float(np.max(np.abs(np.asarray(r["beta"]) - glm.params[1:4])))
        assert gap < 1e-8, (
            f"nc={nc} ny={ny}: absorbed and explicit dummies disagree by {gap:.3e} where "
            f"statsmodels had converged to {their_gap:.2e}")
        compared += 1
    assert compared, "statsmodels converged on none of the panels, so nothing was cross-checked"


def test_the_model_has_an_intercept_when_no_fixed_effect_is_given():
    """THE DEFECT THIS TEST EXISTS FOR. With no fixed effects the absorbed design was the raw X,
    the fixed-effect part came out zero, and the model was forced through the origin in the log
    scale. True slopes of +0.5 and +0.5 came back as +0.65 and +1.42."""
    sm = pytest.importorskip("statsmodels.api")
    rng = np.random.default_rng(7)
    n = 3000
    x1, x2 = rng.normal(0, 1, n), rng.binomial(1, 0.5, n)
    y = rng.poisson(np.exp(1.0 + 0.5 * x1 + 0.5 * x2))
    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2})
    r = gv.ppml(df, "y", ["x1", "x2"])
    X = sm.add_constant(np.column_stack([x1, x2]))
    glm = sm.GLM(y, X, family=sm.families.Poisson()).fit()
    gap = float(np.max(np.abs(np.asarray(r["beta"]) - glm.params[1:])))
    assert gap < 1e-9, f"no-FE PPML differs from a Poisson GLM with a constant by {gap:.3e}"
    assert abs(r["beta"][0] - 0.5) < 0.08 and abs(r["beta"][1] - 0.5) < 0.12


def test_the_log_model_is_biased_by_the_amount_derivable_in_advance():
    """The argument for PPML is not that the log model is noisy — it is that it estimates a
    different parameter. With σ = 0.3 + 0.7·x2 the bias is E[ln ε|x2=1] − E[ln ε|x2=0] =
    −(1.0² − 0.3²)/2, so the log slope should be 0.5 − 0.5 + 0.045 = 0.045 and not 0.5."""
    n = 20000
    bp, bo = [], []
    for s in range(6):
        rng = np.random.default_rng(900 + s)
        x1, x2 = rng.normal(0, 1, n), rng.binomial(1, 0.5, n)
        mu = np.exp(1 + 0.5 * x1 + 0.5 * x2)
        sig = 0.3 + 0.7 * x2
        y = mu * np.exp(sig * rng.normal(0, 1, n) - sig ** 2 / 2)
        df = pd.DataFrame({"y": y, "x1": x1, "x2": x2})
        bp.append(gv.ppml(df, "y", ["x1", "x2"])["beta"][1])
        bo.append(gv.ols_log(df, "y", ["x1", "x2"])["beta"][1])
    assert abs(np.mean(bp) - 0.5) < 0.03, f"PPML missed the true slope: {np.mean(bp):+.4f}"
    assert abs(np.mean(bo) - 0.045) < 0.03, (
        f"the log model's bias is not the predicted 0.045: {np.mean(bo):+.4f}")
    assert abs(np.mean(bo) - 0.5) > 0.3, "the log model was supposed to be badly biased here"


def test_the_log_model_deletes_the_zeros_and_says_how_many():
    d = gv.demo("panel", seed=5)["data"]
    r = gv.compare(d, "trade", ["ldist", "rta"], ["exporter_year", "importer_year"])
    zeros = int((d["trade"] <= 0).sum())
    assert zeros > 0, "the demo has no zero flows, so the argument cannot be made"
    assert r["ols"]["dropped"] == zeros
    assert r["ppml"]["n"] == len(d)
    assert r["ols"]["n"] == len(d) - zeros


def test_a_variable_the_fixed_effects_annihilate_is_refused_by_name():
    """THE DEFECT THIS TEST EXISTS FOR. A pair fixed effect absorbs every time-invariant pair
    characteristic, so distance is not estimable alongside it — not imprecise, absent. The
    failure used to surface as 'SVD did not converge', naming neither the variable nor why."""
    d = gv.demo("panel", seed=3)["data"]
    with pytest.raises(ValueError, match="not estimable"):
        gv.ppml(d, "trade", ["ldist", "rta", "border"],
                ["exporter_year", "importer_year", "pair"])
    try:
        gv.ppml(d, "trade", ["ldist", "border"], ["pair"])
    except ValueError as e:
        assert "ldist" in str(e) and "border" in str(e)
        assert "pair" in str(e)
    else:
        pytest.fail("pair effects did not annihilate distance and contiguity")


def test_pair_fixed_effects_identify_the_agreement_from_the_switchers():
    """And the demo has switchers, which is what makes the specification demonstrable: without
    agreements entering into force during the panel there is nothing left to identify."""
    d = gv.demo("panel", seed=2025)["data"]
    switching = int(d.groupby("pair")["rta"].nunique().gt(1).sum())
    assert switching > 10, f"only {switching} pairs switch — the demo cannot show the argument"
    b = [float(gv.ppml(gv.demo("panel", seed=s)["data"], "trade", ["rta"],
                       ["exporter_year", "importer_year", "pair"])["beta"][0])
         for s in range(2025, 2037)]
    assert abs(np.mean(b) - 0.40) < 0.06, (
        f"pair-FE recovery of the agreement effect is {np.mean(b):+.4f} against +0.40")


def test_the_demo_recovers_the_coefficients_that_generated_it():
    d = gv.demo("panel", seed=2025)
    r = gv.ppml(d["data"], "trade", ["ldist", "rta", "border"],
                ["exporter_year", "importer_year"], cluster="pair")
    for name, true in d["truth"].items():
        got = float(r["beta"][r["names"].index(name)])
        se = float(r["se"][r["names"].index(name)])
        assert abs(got - true) < max(0.1, 3 * se), f"{name}: {got:+.4f} against {true:+.4f}"


def test_the_trade_effect_converts_a_log_point_into_a_percentage():
    d = gv.demo("panel", seed=9)["data"]
    r = gv.ppml(d, "trade", ["ldist", "rta"], ["exporter_year", "importer_year"])
    te = gv.trade_effect(r, "rta")
    assert abs(te["effect %"] - 100 * np.expm1(te["coefficient"])) < 1e-9
    assert te["95% low %"] < te["effect %"] < te["95% high %"]


# ==========================================================
# trade indices
# ==========================================================
@pytest.mark.parametrize("seed", range(6))
def test_the_symmetric_index_never_leaves_its_bound_and_keeps_the_order(seed):
    rng = np.random.default_rng(seed)
    for _ in range(60):
        e = rng.lognormal(0, 1.5, 12)
        w = rng.lognormal(0, 1.5, 12)
        r = ti.rca(e, w)
        assert r["rsca bound"] < 1.0, f"RSCA reached {r['rsca bound']}"
        b, s = np.asarray(r["balassa"]), np.asarray(r["rsca"])
        assert np.all(np.argsort(b) == np.argsort(s)), "RSCA reordered the sectors"


def test_lafay_sums_to_zero_across_sectors():
    rng = np.random.default_rng(31)
    worst = 0.0
    for _ in range(300):
        n = int(rng.integers(4, 15))
        e, m = rng.lognormal(0, 1.2, n), rng.lognormal(0, 1.2, n)
        worst = max(worst, abs(float(ti.lafay(e, m)["sum"])))
    assert worst < 1e-10, f"Lafay sums to {worst:.3e}"


def test_grubel_lloyd_is_bounded_and_hits_both_extremes():
    rng = np.random.default_rng(17)
    worst = 0.0
    for _ in range(300):
        n = int(rng.integers(3, 12))
        worst = max(worst, ti.grubel_lloyd(rng.lognormal(0, 1.3, n),
                                           rng.lognormal(0, 1.3, n))["bound violation"])
    assert worst == 0.0, f"a Grubel-Lloyd index left [0, 1] by {worst:.3e}"
    assert abs(ti.grubel_lloyd(np.array([100.0]), np.array([100.0]))["gl"][0] - 1.0) < 1e-15
    assert abs(ti.grubel_lloyd(np.array([100.0]), np.array([0.0]))["gl"][0]) < 1e-15


def test_the_aggregate_is_the_trade_weighted_mean_and_not_the_simple_one():
    """The difference is the whole point of weighting, so a release that silently used the simple
    mean would pass a test that only checked the bound."""
    e = np.array([1000.0, 10.0, 10.0, 10.0])
    m = np.array([1000.0, 0.0, 0.0, 0.0])
    r = ti.grubel_lloyd(e, m)
    assert abs(r["aggregate"] - float(np.sum(np.asarray(r["gl"]) * np.asarray(r["weights"])))) < 1e-12
    assert r["aggregate"] > 0.9 and r["unweighted mean"] < 0.3, (
        "the weighted and unweighted means should differ sharply on this basket")


def test_the_herfindahl_number_equivalent_is_exact_at_the_bounds():
    for n in (4, 10, 50):
        r = ti.concentration(np.full(n, 25.0))
        assert abs(r["hhi"] - 1.0 / n) < 1e-15, f"equal shares at n={n} gave {r['hhi']}"
        assert abs(r["number equivalent"] - n) < 1e-12
        assert abs(r["gini hirschman normalised"]) < 1e-12
    one = ti.concentration(np.array([500.0, 0.0, 0.0]))
    assert abs(one["hhi"] - 1.0) < 1e-15 and abs(one["number equivalent"] - 1.0) < 1e-12


def test_the_constant_market_share_identity_is_exact():
    rng = np.random.default_rng(23)
    worst = 0.0
    for _ in range(300):
        n = int(rng.integers(3, 12))
        w0 = rng.lognormal(3, 1.0, n)
        worst = max(worst, ti.constant_market_share(
            rng.lognormal(0, 1.0, n), rng.lognormal(0, 1.0, n), w0,
            w0 * rng.lognormal(0.1, 0.3, n))["identity gap"])
    assert worst < 1e-9, f"the decomposition does not sum to the observed change: {worst:.3e}"


def test_a_country_that_keeps_its_market_share_has_no_residual():
    """The strongest check available on a decomposition, and it has two parts that must be kept
    apart — an earlier version of this test conflated them and failed, correctly.

    A country whose every sector grows at that sector's own world rate has kept its market share
    everywhere, so the RESIDUAL is zero. Its composition term is not: being in sectors that grow
    faster or slower than the world average is exactly what that term measures, and here it is
    +0.72. Only when every sector grows at the same rate does the composition term vanish too.
    """
    rng = np.random.default_rng(29)
    e0 = rng.lognormal(0, 1.0, 9)
    w0 = rng.lognormal(3, 1.0, 9)
    g = rng.lognormal(0.1, 0.25, 9)

    share_kept = ti.constant_market_share(e0, e0 * g, w0, w0 * g)
    assert abs(share_kept["competitiveness"]) < 1e-9, (
        f"market share was kept in every sector, so the residual should be zero: "
        f"{share_kept['competitiveness']:.3e}")
    assert abs(share_kept["composition"]) > 1e-3, (
        "the sectors grow at different rates here, so the composition term should NOT be zero — "
        "if it is, the term is not measuring what it claims to")

    uniform = ti.constant_market_share(e0, e0 * 1.18, w0, w0 * 1.18)
    assert abs(uniform["composition"]) < 1e-9, f"{uniform['composition']:.3e}"
    assert abs(uniform["competitiveness"]) < 1e-9, f"{uniform['competitiveness']:.3e}"
    assert abs(uniform["world growth"] - 0.18 * e0.sum()) < 1e-9


def test_similarity_is_one_for_identical_baskets_and_zero_for_disjoint_ones():
    a = np.array([30.0, 20.0, 50.0])
    assert abs(ti.export_similarity(a, a * 7.3)["index"] - 1.0) < 1e-15
    assert abs(ti.export_similarity(np.array([100.0, 0.0]),
                                    np.array([0.0, 100.0]))["index"]) < 1e-15


# ==========================================================
# the open economy
# ==========================================================
@pytest.mark.parametrize("theta", (0.05, 0.3, 0.75, 1.0))
@pytest.mark.parametrize("sigma", (0.1, 0.5, 1.5))
def test_the_dornbusch_path_satisfies_both_differential_equations(theta, sigma):
    """THE DEFECT THIS TEST EXISTS FOR. The overshoot was 1 + 1/(θλσ), which is not the solution
    to the system — 5.44 where the saddle path gives 2.67 — and the simulated path and the
    'closed form' disagreed by 3.16. The residuals use the EXACT analytic derivatives: a finite
    difference returns about 1e-4 of its own discretisation error and would mask a fault that
    size."""
    r = oe.dornbusch(0.10, theta=theta, lam=0.6, sigma=sigma)
    assert r["quadratic residual"] < 1e-12
    assert r["price equation residual"] < 1e-12, "ṗ ≠ θλ(e − p) along the path"
    assert r["parity equation residual"] < 1e-12, "ė ≠ (p − m)/σ along the path"
    assert abs(r["impact"] - 0.10 * r["overshoot factor"]) < 1e-14


def test_money_is_neutral_in_the_long_run_and_overshooting_rises_with_stickiness():
    for m in (0.05, 0.10, 0.25):
        r = oe.dornbusch(m, theta=0.75, lam=0.6, sigma=0.5)
        assert abs(r["long run"] - m) < 1e-15, "the long-run depreciation is not the money shock"
        assert abs(r["real"][-1]) < 1e-3, "the real exchange rate did not return to zero"
    f = [oe.dornbusch(0.1, theta=t, lam=0.6, sigma=0.5)["overshoot factor"]
         for t in (0.90, 0.50, 0.20, 0.05)]
    assert all(b > a for a, b in zip(f, f[1:])), f"overshoot did not rise as prices stuck: {f}"


def test_marshall_lerner_predicts_the_sign_of_the_balance_response():
    """The condition is only worth stating if it predicts something. It does: on simulated
    devaluations it calls the sign of dB/de every time — and the textbook form, which assumes
    balanced trade, disagrees with it often enough to matter."""
    rng = np.random.default_rng(41)
    right = disagree = 0
    N = 400
    for _ in range(N):
        em, ex = -rng.uniform(0.05, 2.5), -rng.uniform(0.05, 2.5)
        X, M = rng.uniform(100, 1500), rng.uniform(100, 1500)
        r = oe.marshall_lerner(em, ex, X, M)
        d = 1e-4
        B0 = X - M
        B1 = X * (1 + d) ** abs(ex) - M * (1 + d) ** (1 - abs(em))
        if (B1 > B0) == r["holds"]:
            right += 1
        disagree += r["holds"] != r["textbook"]
    assert right == N, f"the condition called the sign wrongly in {N - right} of {N} cases"
    assert disagree > 0, "the two forms never disagreed, so the correction is untested here"


def test_the_j_curve_shape_follows_from_the_two_conditions_and_not_from_assumption():
    dip_recover = oe.j_curve(-0.2, -0.2, -0.9, -0.8, devaluation=0.1, exports=850, imports=1000)
    assert dip_recover["dips"] and dip_recover["recovers"]
    no_dip = oe.j_curve(-1.2, -1.1, -1.4, -1.3, devaluation=0.1, exports=1000, imports=1000)
    assert not no_dip["dips"], "elasticities that satisfy the condition at once should not dip"
    stuck = oe.j_curve(-0.1, -0.1, -0.15, -0.15, devaluation=0.1, exports=600, imports=1400)
    assert stuck["dips"] and not stuck["recovers"], (
        "with long-run elasticities below the condition the balance should stay worse")


def test_the_trilemma_refuses_all_three_and_names_what_is_given_up():
    with pytest.raises(ValueError, match="cannot hold together"):
        oe.trilemma(True, True, True)
    for cfg in ((True, True, False), (True, False, True), (False, True, True)):
        r = oe.trilemma(*cfg)
        assert r["count"] == 2 and r["corner"]
        assert len(r["given up"]) == 1


def test_the_mundell_fleming_reversal_is_the_result_that_gets_quoted():
    assert oe.mundell_fleming("float", "monetary")["output effect (direction)"] > 0.5
    assert oe.mundell_fleming("float", "fiscal")["output effect (direction)"] < 0.5
    assert oe.mundell_fleming("fixed", "monetary")["output effect (direction)"] < 0.5
    assert oe.mundell_fleming("fixed", "fiscal")["output effect (direction)"] > 0.5


def test_the_factor_content_accounting_is_exact_and_both_tests_are_reported():
    d = oe.demo("hov")
    r = oe.factor_content(d["A"], d["exports"], d["imports"], d["endowment"],
                          factor_names=d["factors"], sector_names=d["sectors"])
    gap = float(np.max(np.abs(np.asarray(r["content"])
                              - d["A"] @ (d["exports"] - d["imports"]))))
    assert gap < 1e-12, f"A(X − M) does not reproduce the reported content: {gap:.3e}"
    assert 0 <= r["sign test"] <= len(d["factors"])
    assert np.isfinite(r["missing trade ratio"])


# ==========================================================
# the demonstrations recover what generated them
# ==========================================================
def test_the_import_demand_demo_recovers_its_elasticities():
    d = oe.demo("imports")
    r = oe.trade_demand(d["quantity"], d["price"], d["income"], lags=d["lags"])
    assert abs(r["price elasticity"] - d["truth"]["price"]) < 0.08
    assert abs(r["income elasticity"] - d["truth"]["income"]) < 0.08


@pytest.mark.parametrize("target", (1.00, 0.65, 0.40))
def test_the_pass_through_demo_recovers_long_run_impact_and_speed(target):
    d = oe.demo("passthrough", pass_through=target)
    r = oe.pass_through(d["import price"], d["exchange rate"])
    assert abs(r["long run"] - target) < 0.05, f"long run {r['long run']:.4f} vs {target}"
    assert abs(r["impact"] - d["truth"]["impact"]) < 0.08
    assert -1 < r["error correction"] < 0


def test_the_error_correction_coefficient_converges_on_its_true_value():
    """At n = 160 a single seed can land 0.07 away, which is sampling noise and not bias: the
    mean over seeds converges on −0.35 as the sample grows."""
    got = []
    for n in (400, 3000):
        v = [oe.pass_through(*[oe.demo("passthrough", n=n, seed=400 + s)[k]
                               for k in ("import price", "exchange rate")])["error correction"]
             for s in range(8)]
        got.append(float(np.mean(v)))
    assert abs(got[-1] + 0.35) < 0.02, f"converged on {got[-1]:+.4f} rather than −0.35"
    assert abs(got[-1] + 0.35) <= abs(got[0] + 0.35) + 0.01, "the bias did not shrink with n"


def test_complete_pass_through_is_rejected_only_when_it_should_be():
    full = oe.demo("passthrough", pass_through=1.00)
    part = oe.demo("passthrough", pass_through=0.40)
    assert oe.pass_through(full["import price"], full["exchange rate"])["p (complete)"] > 0.05
    assert oe.pass_through(part["import price"], part["exchange rate"])["p (complete)"] < 0.01


# ==========================================================
# the reporter
# ==========================================================
@pytest.mark.parametrize("topic", TOPICS)
@pytest.mark.parametrize("lang", ("en", "ar"))
def test_every_methodology_paragraph_is_prose_with_references(topic, lang):
    text, refs = tdr.methodology(topic, lang)
    assert isinstance(text, str), f"{topic}/{lang} returned {type(text).__name__}, not prose"
    assert len(text) > 400, f"{topic}/{lang} is {len(text)} characters — too thin"
    assert refs and all(isinstance(r, str) and len(r) > 20 for r in refs)


@pytest.mark.parametrize("topic", TOPICS)
@pytest.mark.parametrize("lang", ("en", "ar"))
def test_no_placeholder_leaks_into_a_paragraph(topic, lang):
    """nan, None and unformatted braces are how a missing keyword argument reaches the reader."""
    import re
    text, _ = tdr.methodology(topic, lang)
    bad = re.search(r"(?i:\bnan\b)|\bNone\b|\{|\}|%s", text)
    assert not bad, f"{topic}/{lang} leaked {bad.group(0)!r}"


@pytest.mark.parametrize("topic", TOPICS)
def test_every_topic_offers_all_three_languages_of_code(topic):
    bank = tdr.code(topic)
    assert set(bank) == {"Python", "R", "Stata"}
    for lang, src in bank.items():
        assert len(src) > 200, f"{topic}/{lang} is {len(src)} characters"
        assert "No " + lang + " example" not in src, f"{topic} fell back for {lang}"
    compile(bank["Python"], f"<{topic}>", "exec")


def test_the_self_contained_snippets_run_and_reproduce_the_engine():
    """Two of the snippets need no data, so they can be executed rather than merely compiled —
    and the one that derives the log model's bias must land on the predicted 0.045."""
    import io
    import contextlib
    for topic in ("comparison", "openmacro"):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            exec(tdr.code(topic)["Python"], {})
        out = buf.getvalue()
        assert out.strip(), f"the {topic} snippet printed nothing"
        if topic == "openmacro":
            assert "2.6667" in out, "the snippet's overshoot factor disagrees with the engine"


# ==========================================================
# the wing renders — strict rule
# ==========================================================
@pytest.mark.parametrize("lang", ("en", "ar"))
@pytest.mark.parametrize("mode", (False, True))
def test_the_wing_renders_in_both_languages_and_both_modes(lang, mode):
    assert_renders(lang, label=f"trade/{mode}", nav="trade", trade_expert=mode)


@pytest.mark.parametrize("kind", ("panel", "heteroskedastic"))
def test_both_demonstration_processes_render(kind):
    assert_renders(nav="trade", gv_kind=kind, cm_kind=kind)


@pytest.mark.parametrize("fe", ([], ["exporter_year"],
                                ["exporter_year", "importer_year", "pair"]))
def test_every_fixed_effect_selection_renders(fe):
    """Including the pair selection, which annihilates distance and contiguity: the page must
    drop them and say why rather than failing."""
    assert_renders(nav="trade", gv_fe=fe)


def test_the_smallest_and_largest_panels_render():
    assert_renders(nav="trade", gv_nc=10, gv_ny=2)
    assert_renders(nav="trade", gv_nc=30, gv_ny=8)


@pytest.mark.parametrize("target", (1.00, 0.65, 0.40))
def test_every_pass_through_demonstration_renders(target):
    assert_renders(nav="trade", pt_target=target)


@pytest.mark.parametrize("theta", (0.05, 1.0))
def test_the_extremes_of_price_stickiness_render(theta):
    assert_renders(nav="trade", db_th=theta, db_lam=0.1, db_sg=0.05)


@pytest.mark.parametrize("regime", ("float", "fixed"))
@pytest.mark.parametrize("shock", ("monetary", "fiscal"))
def test_every_mundell_fleming_combination_renders(regime, shock):
    assert_renders(nav="trade", mf_r=regime, mf_s=shock, trade_expert=True)


def test_the_j_curve_case_that_never_recovers_renders():
    assert_renders(nav="trade", ml_em=-0.1, ml_ex=-0.1, jc_ems=-0.02, jc_exs=-0.02,
                   ml_x=300.0, ml_m=1500.0)
