# ==========================================
# Aetheris Research - v2.1 tests: project appraisal
# ==========================================
"""The arithmetic here is the simplest in the platform and the errors the most consequential.

Almost everything is a closed form, so almost everything can be checked exactly rather than
approximately: the rate of return against the roots of its own polynomial and against bisection,
the amortisation schedule against four identities including the present-value one that catches a
mispriced schedule, switching values by substituting them back, the Monte Carlo variance against
its analytic expression, and the economic appraisal against the financial one when every
conversion factor is one. Where a result is exact, the tolerance here is machine precision.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analytics import appraisal as apr
from analytics import appraisal_report as aprr
from tests.strict_render import assert_renders


# ==========================================================
# discounting
# ==========================================================
@pytest.mark.parametrize("timing", ["end", "mid"])
def test_discount_factors_are_the_closed_form(timing):
    n, r = 8, 0.11
    got = apr.discount_factors(n, r, timing)
    t = np.arange(n, dtype=float) + (0.5 if timing == "mid" else 0.0)
    assert np.allclose(got, (1 + r) ** (-t), atol=1e-15)


def test_npv_matches_a_hand_written_sum():
    f = np.array([-1000.0, 300.0, 400.0, 500.0, 200.0])
    want = sum(f[t] / 1.08 ** t for t in range(f.size))
    assert apr.npv(f, 0.08) == pytest.approx(want, abs=1e-12)


def test_npv_at_a_zero_rate_is_the_plain_sum():
    f = np.array([-100.0, 40.0, 40.0, 40.0])
    assert apr.npv(f, 0.0) == pytest.approx(float(f.sum()), abs=1e-12)


def test_mid_period_discounting_is_uniformly_half_a_period_of_the_end_convention():
    f = np.array([-900.0, 300.0, 400.0, 500.0])
    r = 0.12
    assert apr.npv(f, r, "mid") == pytest.approx(apr.npv(f, r, "end") / (1 + r) ** 0.5,
                                                 rel=1e-12)


def test_discounting_refuses_an_impossible_rate_or_length():
    with pytest.raises(ValueError):
        apr.discount_factors(0, 0.1)
    with pytest.raises(ValueError):
        apr.discount_factors(5, -1.0)
    with pytest.raises(ValueError):
        apr.discount_factors(5, 0.1, "start")


# ==========================================================
# the rate of return — the measure this wing exists to qualify
# ==========================================================
def test_a_simple_project_has_exactly_one_rate_of_return():
    f = np.array([-1000.0, 300.0, 400.0, 500.0, 200.0])
    r = apr.irr(f)
    assert r["sign changes"] == 1
    assert len(r["rates"]) == 1
    assert abs(r["residuals"][0]) < 1e-9
    assert apr.npv(f, r["rates"][0]) == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("flows,want", [
    ([-1.0, 5.0, -6.0], [1.0, 2.0]),                       # by hand: 6x^2-5x+1 -> x=1/2,1/3
    ([-1.0, 6.0, -11.0, 6.0], [0.0, 1.0, 2.0]),            # x = 1, 1/2, 1/3
    ([-1000.0, 5000.0, -6000.0], [1.0, 2.0]),              # the same, scaled
])
def test_every_rate_of_return_is_found_not_just_the_first(flows, want):
    """A spreadsheet returns one root and calls it the rate of return. These flows have more."""
    r = apr.irr(np.array(flows))
    assert len(r["rates"]) == len(want), f"found {r['rates']}, expected {want}"
    assert np.allclose(sorted(r["rates"]), sorted(want), atol=1e-9)
    for x in r["rates"]:
        assert apr.npv(flows, x) == pytest.approx(0.0, abs=1e-9)
    assert any("different rates of return" in n for n in r["note"])


def test_the_roots_agree_with_solving_the_polynomial_by_hand():
    f = np.array([-1000.0, 5000.0, -6000.0])
    mine = sorted(apr.irr(f)["rates"])
    hand = sorted(1.0 / float(x) - 1.0 for x in np.roots([-6000.0, 5000.0, -1000.0])
                  if abs(x.imag) < 1e-12 and x.real > 0)
    assert np.allclose(mine, hand, atol=1e-12)


def test_a_stream_of_one_sign_has_no_rate_of_return():
    for f in ([-100.0, -50.0, -20.0], [100.0, 50.0, 20.0]):
        r = apr.irr(np.array(f))
        assert r["sign changes"] == 0
        assert r["rates"] == []
        assert not np.isfinite(r["irr"])
        assert any("no rate of return" in n for n in r["note"])


def test_the_uniqueness_claim_is_made_only_when_descartes_guarantees_it():
    """Finding one root among three permitted ones is a fact about the cash flow, not a
    guarantee — and the note must not claim otherwise. This over-claim was caught in review."""
    one = apr.irr(np.array([-1000.0, 300.0, 400.0, 500.0, 200.0]))
    assert one["sign changes"] == 1
    assert any("guarantees" in n for n in one["note"])
    many = apr.irr(np.array([-100.0, 460.0, -630.0, 290.0]))
    assert many["sign changes"] == 3 and len(many["rates"]) == 1
    assert not any("guarantees" in n for n in many["note"])
    assert any("permits up to" in n for n in many["note"])


def test_a_rate_of_return_needs_at_least_two_flows():
    with pytest.raises(ValueError):
        apr.irr([100.0])


def test_the_modified_rate_is_unique_and_matches_its_definition():
    f = np.array([-1000.0, 600.0, -200.0, 900.0])
    m = apr.mirr(f, 0.10, 0.08)
    n = f.size
    pv_out = sum(-f[t] / 1.10 ** t for t in range(n) if f[t] < 0)
    fv_in = sum(f[t] * 1.08 ** (n - 1 - t) for t in range(n) if f[t] > 0)
    assert m["pv of outflows"] == pytest.approx(pv_out, rel=1e-12)
    assert m["fv of inflows"] == pytest.approx(fv_in, rel=1e-12)
    assert m["mirr"] == pytest.approx((fv_in / pv_out) ** (1 / (n - 1)) - 1, rel=1e-12)


def test_the_modified_rate_is_undefined_without_both_signs():
    m = apr.mirr(np.array([-100.0, -50.0]), 0.1, 0.1)
    assert not np.isfinite(m["mirr"])
    assert any("undefined" in n for n in m["note"])


def test_the_npv_curve_crosses_zero_exactly_at_each_rate_of_return():
    f = np.array([-1.0, 6.0, -11.0, 6.0])
    rates = apr.irr(f)["rates"]
    c = apr.npv_curve(f, -0.5, 2.5, 2000)
    sign = np.sign(c["NPV"].to_numpy())
    crossings = int(np.sum(sign[:-1] * sign[1:] < 0))
    assert crossings >= len(rates) - 1   # a root at exactly 0% may sit on a grid point


# ==========================================================
# ratios and payback
# ==========================================================
def test_the_gross_ratio_is_the_ratio_of_the_two_present_values():
    b = np.array([0.0, 500.0, 600.0, 700.0])
    c = np.array([900.0, 200.0, 200.0, 200.0])
    r = apr.benefit_cost(b, c, 0.10)
    d = apr.discount_factors(4, 0.10)
    assert r["gross ratio"] == pytest.approx(float(b @ d) / float(c @ d), rel=1e-12)
    assert r["npv"] == pytest.approx(float((b - c) @ d), abs=1e-9)


def test_the_two_conventions_differ_while_the_npv_does_not():
    """The argument for deciding on net present value, made as a measurement."""
    b = np.array([0.0, 500.0, 600.0, 700.0])
    c = np.array([900.0, 200.0, 200.0, 200.0])
    inv = np.array([900.0, 0.0, 0.0, 0.0])
    r = apr.benefit_cost(b, c, 0.10, investment=inv)
    assert abs(r["net ratio"] - r["gross ratio"]) > 1e-6
    assert r["npv"] == pytest.approx(apr.npv(b - c, 0.10), abs=1e-9)
    assert (r["gross ratio"] > 1) == (r["npv"] > 0)        # they agree on acceptance
    assert any("Net present value does not move" in n for n in r["note"])


def test_the_net_ratio_matches_its_definition():
    b = np.array([0.0, 500.0, 600.0, 700.0])
    c = np.array([900.0, 200.0, 200.0, 200.0])
    inv = np.array([900.0, 0.0, 0.0, 0.0])
    d = apr.discount_factors(4, 0.10)
    r = apr.benefit_cost(b, c, 0.10, investment=inv)
    want = (float(b @ d) - float((c - inv) @ d)) / float(inv @ d)
    assert r["net ratio"] == pytest.approx(want, rel=1e-12)


def test_benefit_cost_refuses_mismatched_series():
    with pytest.raises(ValueError):
        apr.benefit_cost([1.0, 2.0], [1.0], 0.1)
    with pytest.raises(ValueError):
        apr.benefit_cost([1.0, 2.0], [1.0, 1.0], 0.1, investment=[1.0])


def test_payback_is_where_the_cumulative_flow_crosses_zero():
    f = np.array([-1000.0, 400.0, 400.0, 400.0])
    p = apr.payback(f, 0.0)
    assert p["payback"] == pytest.approx(2.5, abs=1e-9)    # 800 by period 2, half of 400 more


def test_discounted_payback_is_never_sooner_than_undiscounted():
    f = np.array([-1000.0, 300.0, 400.0, 500.0, 600.0])
    p = apr.payback(f, 0.12)
    assert p["discounted payback"] >= p["payback"] - 1e-9


def test_payback_can_be_undefined_and_says_so():
    p = apr.payback(np.array([-1000.0, 100.0, 100.0]), 0.1)
    assert not np.isfinite(p["payback"])
    assert any("never turns positive" in n for n in p["note"])


def test_payback_states_that_it_discards_the_tail():
    p = apr.payback(np.array([-1000.0, 100.0, 100.0, 100.0, 5000.0]), 0.10)
    assert any("ignore everything after the cutoff" in n for n in p["note"])


# ==========================================================
# ranking, and the conflict
# ==========================================================
def test_the_measures_conflict_when_scale_differs_and_the_table_says_so():
    """Not a subtlety: the two measures reverse the decision here."""
    r = apr.rank({"small": np.array([-100.0, 70.0, 70.0]),
                  "large": np.array([-10000.0, 6000.0, 6000.0])}, 0.10)
    t = r["table"].set_index("project")
    assert t.loc["large", "NPV"] > t.loc["small", "NPV"]
    assert t.loc["small", "IRR"] > t.loc["large", "IRR"]
    assert any("disagree" in n for n in r["note"])


def test_a_project_with_several_rates_is_left_unranked_on_that_measure():
    r = apr.rank({"ordinary": np.array([-100.0, 70.0, 70.0]),
                  "ambiguous": np.array([-1.0, 5.0, -6.0])}, 0.10)
    t = r["table"].set_index("project")
    assert not np.isfinite(t.loc["ambiguous", "IRR"])
    assert int(t.loc["ambiguous", "rates of return found"]) == 2
    assert any("no single rate of return" in n for n in r["note"])


def test_the_npv_column_matches_npv_computed_directly():
    flows = {"a": np.array([-50.0, 30.0, 30.0]), "b": np.array([-80.0, 40.0, 50.0])}
    t = apr.rank(flows, 0.09)["table"].set_index("project")
    for k, f in flows.items():
        assert t.loc[k, "NPV"] == pytest.approx(apr.npv(f, 0.09), abs=1e-9)


def test_value_per_unit_outlay_is_used_when_capital_is_rationed():
    r = apr.rank({"small": np.array([-100.0, 70.0, 70.0]),
                  "large": np.array([-10000.0, 6000.0, 6000.0])}, 0.10, budget=5000.0)
    assert any("budget of 5,000" in n for n in r["note"])
    t = r["table"].set_index("project")
    assert t.loc["small", "NPV per unit outlay"] > t.loc["large", "NPV per unit outlay"]


def test_ranking_refuses_an_empty_set():
    with pytest.raises(ValueError):
        apr.rank({}, 0.1)


# ==========================================================
# sensitivity and switching values
# ==========================================================
def test_npv_is_linear_in_a_proportional_shift_of_either_stream():
    """Which is why the switching values below are closed forms rather than searches."""
    b = np.array([0.0, 500.0, 600.0, 700.0])
    c = np.array([900.0, 200.0, 200.0, 200.0])
    d = apr.discount_factors(4, 0.10)
    for f in (0.5, 1.0, 1.7):
        assert apr.project_npv(b, c, 0.10, benefit_factor=f) == pytest.approx(
            f * float(b @ d) - float(c @ d), abs=1e-9)
        assert apr.project_npv(b, c, 0.10, cost_factor=f) == pytest.approx(
            float(b @ d) - f * float(c @ d), abs=1e-9)


def test_a_delay_shifts_the_benefit_stream_and_nothing_else():
    b = np.array([0.0, 500.0, 600.0, 700.0])
    c = np.array([900.0, 200.0, 200.0, 200.0])
    d = apr.discount_factors(4, 0.10)
    want = float(np.concatenate([[0.0], b[:-1]]) @ d) - float(c @ d)
    assert apr.project_npv(b, c, 0.10, delay=1) == pytest.approx(want, abs=1e-9)
    with pytest.raises(ValueError):
        apr.project_npv(b, c, 0.10, delay=-1)


def test_every_switching_value_returns_a_zero_npv_when_substituted_back():
    """The check that makes them solutions rather than approximations."""
    b = np.array([0.0, 500.0, 600.0, 700.0, 700.0])
    c = np.array([900.0, 200.0, 200.0, 200.0, 200.0])
    sw = apr.switching_values(b, c, 0.10)
    assert len(sw["table"]) >= 2
    assert float(np.max(np.abs(sw["table"]["NPV at that value"]))) < 1e-8


def test_the_discount_rate_switching_value_is_the_rate_of_return():
    """The two measures are the same question asked twice, which is worth demonstrating."""
    b = np.array([0.0, 500.0, 600.0, 700.0, 700.0])
    c = np.array([900.0, 200.0, 200.0, 200.0, 200.0])
    sw = apr.switching_values(b, c, 0.10).__getitem__("table").set_index("driver")
    assert sw.loc["discount rate", "absolute level"] == pytest.approx(
        apr.irr(b - c)["rates"][0], rel=1e-9)


def test_switching_values_are_compared_as_proportional_changes():
    """Comparing a proportional change in benefits with a change in the rate measured in
    percentage points ranks them wrongly, and named the wrong critical driver until fixed."""
    b = np.array([0.0, 500.0, 600.0, 700.0, 700.0])
    c = np.array([900.0, 200.0, 200.0, 200.0, 200.0])
    sw = apr.switching_values(b, c, 0.10)
    assert "proportional change needed" in sw["table"].columns
    tight = sw["table"].loc[sw["table"]["proportional change needed"].abs().idxmin()]
    assert tight["driver"] == "benefits"
    assert any("proportional changes in the driver" in n for n in sw["note"])


def test_sensitivity_elasticities_match_a_finite_difference():
    b = np.array([0.0, 500.0, 600.0, 700.0, 700.0])
    c = np.array([900.0, 200.0, 200.0, 200.0, 200.0])
    s = apr.sensitivity(b, c, 0.10)
    base = s["base"]
    e = s["elasticities"].set_index("driver")
    up = apr.project_npv(b, c, 0.10, benefit_factor=1.01)
    assert e.loc["benefits", "elasticity of NPV"] == pytest.approx(
        (up - base) / base / 0.01, rel=1e-9)
    assert e.loc["benefits", "|elasticity|"] >= e.loc["discount rate", "|elasticity|"]


def test_sensitivity_ranks_by_absolute_elasticity():
    b = np.array([0.0, 500.0, 600.0, 700.0, 700.0])
    c = np.array([900.0, 200.0, 200.0, 200.0, 200.0])
    e = apr.sensitivity(b, c, 0.10)["elasticities"]
    assert list(e["|elasticity|"]) == sorted(e["|elasticity|"], reverse=True)


# ==========================================================
# risk
# ==========================================================
@pytest.mark.parametrize("rho", [-0.8, -0.4, 0.0, 0.4, 0.8])
def test_the_simulated_variance_matches_its_analytic_expression(rho):
    """Var(NPV) = sd^2 (PVB^2 + PVC^2 - 2 rho PVB PVC), exactly."""
    b = np.array([0.0, 500.0, 600.0, 700.0, 700.0])
    c = np.array([900.0, 200.0, 200.0, 200.0, 200.0])
    d = apr.discount_factors(5, 0.10)
    pvb, pvc = float(b @ d), float(c @ d)
    r = apr.risk(b, c, 0.10, draws=200_000, correlation=rho, delay_p=0.0, seed=1)
    exact = 0.15 ** 2 * (pvb ** 2 + pvc ** 2 - 2 * rho * pvb * pvc)
    assert float(np.var(r["values"], ddof=1)) == pytest.approx(exact, rel=0.01)


def test_the_probability_of_loss_falls_as_the_correlation_rises():
    """The obvious-sounding claim is the wrong way round, and the note says the right thing.

    A positive correlation between the two multipliers means benefits and costs move together,
    so the errors partly offset. The damaging case — overruns with shortfalls — is a negative
    correlation in this parameterisation.
    """
    b = np.array([0.0, 500.0, 600.0, 700.0, 700.0])
    c = np.array([900.0, 200.0, 200.0, 200.0, 200.0])
    p = [apr.risk(b, c, 0.10, draws=60_000, correlation=rho, delay_p=0.0,
                  seed=1)["probability of loss"] for rho in (-0.8, 0.0, 0.8)]
    assert p[0] > p[1] > p[2], f"probability of loss did not fall with rho: {p}"
    note = " ".join(apr.risk(b, c, 0.10, draws=5000, correlation=0.5, seed=1)["note"])
    assert "partly offset" in note and "falls" in note


def test_the_convergence_ratio_is_near_the_square_root_of_two():
    b = np.array([0.0, 500.0, 600.0, 700.0, 700.0])
    c = np.array([900.0, 200.0, 200.0, 200.0, 200.0])
    r = apr.risk(b, c, 0.10, draws=100_000, seed=1)
    assert abs(r["convergence ratio"] - np.sqrt(2)) < 0.1


def test_zero_uncertainty_reproduces_the_base_case_exactly():
    b = np.array([0.0, 500.0, 600.0, 700.0, 700.0])
    c = np.array([900.0, 200.0, 200.0, 200.0, 200.0])
    r = apr.risk(b, c, 0.10, draws=2000, benefit_sd=0.0, cost_sd=0.0, delay_p=0.0, seed=1)
    assert np.allclose(r["values"], r["base"], atol=1e-9)
    assert r["probability of loss"] == pytest.approx(0.0 if r["base"] > 0 else 1.0)


def test_risk_checks_its_own_arguments():
    b, c = np.ones(4), np.ones(4)
    with pytest.raises(ValueError):
        apr.risk(b, c, 0.1, draws=10)
    with pytest.raises(ValueError):
        apr.risk(b, c, 0.1, correlation=1.5)
    with pytest.raises(ValueError):
        apr.risk(b, np.ones(3), 0.1)


# ==========================================================
# economic analysis
# ==========================================================
def _items(cf):
    return pd.DataFrame({"item": ["pump", "labour", "land", "output"],
                         "financial": [-50000.0, -30000.0, -12000.0, 140000.0],
                         "conversion factor": cf})


def test_with_every_factor_at_one_the_economic_equals_the_financial():
    """The check that the conversion does only what it claims."""
    r = apr.economic(_items([1.0] * 4), 0.0)
    assert r["economic total"] == pytest.approx(r["financial total"], abs=1e-9)
    assert abs(r["adjustment"]) < 1e-9
    assert any("identical by construction" in n for n in r["note"])


def test_each_economic_value_is_its_factor_times_its_financial_value():
    cf = [0.8, 0.55, 1.0, 1.05]
    t = apr.economic(_items(cf), 0.0)["table"]
    assert np.allclose(t["economic"], t["financial"] * np.array(cf), atol=1e-12)
    assert np.allclose(t["adjustment"], t["economic"] - t["financial"], atol=1e-12)


def test_economic_analysis_checks_its_table():
    with pytest.raises(ValueError):
        apr.economic(pd.DataFrame({"item": ["a"], "financial": [1.0]}), 0.0)
    with pytest.raises(ValueError):
        apr.economic(_items([-0.5, 1.0, 1.0, 1.0]), 0.0)
    with pytest.raises(ValueError):
        apr.economic(_items([1.0] * 4), 0.0, standard_conversion_factor=0.0)


def test_economic_analysis_states_that_taxes_are_transfers():
    r = apr.economic(_items([0.8, 0.55, 1.0, 1.05]), 0.0)
    assert any("transfers within the economy" in n for n in r["note"])


def test_the_shadow_wage_matches_its_definition_and_its_limits():
    w, u, s = 100.0, 0.25, 0.5
    r = apr.shadow_wage(w, u, s, 1.0)
    assert r["shadow wage"] == pytest.approx(w * (u * s + (1 - u)), rel=1e-12)
    assert r["conversion factor"] == pytest.approx(r["shadow wage"] / w, rel=1e-12)
    assert apr.shadow_wage(w, 0.0, s)["shadow wage"] == pytest.approx(w, rel=1e-12)
    for bad in (dict(unemployment_rate=1.5), dict(reservation_share=-0.1),
                dict(seasonal_factor=0.0)):
        with pytest.raises(ValueError):
            apr.shadow_wage(w, 0.25, **bad) if "unemployment_rate" not in bad else \
                apr.shadow_wage(w, **bad)


def test_a_peak_season_factor_can_push_the_shadow_wage_above_the_market_wage():
    """Annual unemployment conceals this completely, and it is the agricultural case."""
    r = apr.shadow_wage(100.0, 0.25, 0.5, 1.3)
    assert r["shadow wage"] > 100.0
    assert any("peak season" in n for n in r["note"])
    # and at a factor of one the note must explain why that is usually the wrong assumption
    assert any("harvest" in n for n in apr.shadow_wage(100.0, 0.25, 0.5, 1.0)["note"])


def test_the_shadow_exchange_rate_matches_its_formula_and_the_scf_is_its_reciprocal():
    oer, d, s, m, x = 30.0, 8000.0, 1000.0, 60000.0, 40000.0
    r = apr.shadow_exchange_rate(oer, d, s, m, x)
    assert r["shadow exchange rate"] == pytest.approx(oer * (m + x + d - s) / (m + x),
                                                      rel=1e-12)
    assert r["standard conversion factor"] == pytest.approx(oer / r["shadow exchange rate"],
                                                            rel=1e-12)
    assert r["premium"] == pytest.approx(r["shadow exchange rate"] / oer - 1.0, rel=1e-12)


def test_with_no_duties_or_subsidies_there_is_no_premium():
    r = apr.shadow_exchange_rate(30.0, 0.0, 0.0, 60000.0, 40000.0)
    assert r["shadow exchange rate"] == pytest.approx(30.0, rel=1e-12)
    assert r["standard conversion factor"] == pytest.approx(1.0, rel=1e-12)


def test_the_exchange_rate_checks_its_arguments():
    for bad in (dict(official_rate=0.0), dict(imports=-1.0), dict(imports=0.0, exports=0.0)):
        kw = dict(official_rate=30.0, import_duties=0.0, export_subsidies=0.0,
                  imports=1.0, exports=1.0)
        kw.update(bad)
        with pytest.raises(ValueError):
            apr.shadow_exchange_rate(**kw)


# ==========================================================
# loans — four identities, one of which catches a mispriced schedule
# ==========================================================
def test_the_level_instalment_is_the_closed_form():
    P, i, n = 100_000.0, 0.09, 10
    a = apr.amortise(P, i, n)
    assert a["instalment"] == pytest.approx(P * i / (1 - (1 + i) ** -n), rel=1e-12)


@pytest.mark.parametrize("kind", ["level", "equal_principal", "interest_only"])
@pytest.mark.parametrize("grace", [0, 1, 3])
@pytest.mark.parametrize("rate", [0.0, 0.05, 0.18])
@pytest.mark.parametrize("cap", [True, False])
def test_every_schedule_satisfies_all_four_identities(kind, grace, rate, cap):
    """108 configurations were checked when this was written and all passed. The third identity
    is the one worth having: a schedule can close at exactly zero and still be mispriced."""
    a = apr.amortise(100_000.0, rate, 10, kind=kind, grace=grace, capitalise_grace=cap)
    assert a["all identities hold"], a["checks"].to_string()
    assert float(a["schedule"]["closing balance"].iloc[-1]) == pytest.approx(0.0, abs=1e-8)
    assert any("All four identities hold" in n for n in a["note"])


@pytest.mark.parametrize("balloon", [0.0, 0.25, 0.5])
def test_a_balloon_keeps_the_identities_and_lowers_the_early_instalments(balloon):
    a = apr.amortise(100_000.0, 0.09, 10, balloon=balloon)
    assert a["all identities hold"], a["checks"].to_string()
    if balloon > 0:
        plain = apr.amortise(100_000.0, 0.09, 10, balloon=0.0)
        assert a["instalment"] < plain["instalment"]
        assert a["total interest"] > plain["total interest"]


def test_the_present_value_of_the_payments_equals_the_sum_borrowed():
    """Stated separately because it is the identity usually omitted."""
    for kind in ("level", "equal_principal", "interest_only"):
        a = apr.amortise(80_000.0, 0.11, 7, kind=kind)
        pay = a["schedule"]["payment"].to_numpy(float)
        pv = float(np.sum(pay * 1.11 ** (-np.arange(1, pay.size + 1))))
        assert pv == pytest.approx(80_000.0, rel=1e-9), kind
        assert a["pv of payments"] == pytest.approx(pv, rel=1e-12)


def test_interest_is_the_rate_on_the_opening_balance_everywhere():
    a = apr.amortise(50_000.0, 0.13, 8, kind="level")
    s = a["schedule"]
    assert np.allclose(s["interest"], 0.13 * s["opening balance"], atol=1e-9)


def test_capitalised_grace_grows_the_balance_by_exactly_the_compounding():
    P, i, g = 100_000.0, 0.09, 3
    a = apr.amortise(P, i, 10, grace=g, capitalise_grace=True)
    assert a["balance after grace"] == pytest.approx(P * (1 + i) ** g, rel=1e-12)
    assert any("more debt than was borrowed" in n for n in a["note"])
    b = apr.amortise(P, i, 10, grace=g, capitalise_grace=False)
    assert b["balance after grace"] == pytest.approx(P, rel=1e-12)
    assert b["total interest"] < a["total interest"]


def test_equal_principal_costs_less_interest_than_level_which_costs_less_than_interest_only():
    """The ordering follows from interest being charged on the outstanding balance."""
    t = apr.compare_schedules(100_000.0, 0.09, 10)["table"].set_index("form")
    assert (t.loc["equal_principal", "total interest"]
            < t.loc["level", "total interest"]
            < t.loc["interest_only", "total interest"])
    assert (t.loc["equal_principal", "first instalment"]
            > t.loc["level", "first instalment"])
    assert bool(t["all identities hold"].all())


def test_a_level_loans_first_instalment_is_mostly_interest():
    a = apr.amortise(100_000.0, 0.09, 10)
    rep = a["schedule"][a["schedule"]["stage"] == "repayment"]
    share = float(rep["interest"].iloc[0]) / float(rep["payment"].iloc[0])
    assert share > 0.5
    assert any("reverses over the life" in n for n in a["note"])


def test_a_zero_rate_loan_repays_the_principal_in_equal_parts():
    a = apr.amortise(12_000.0, 0.0, 12)
    assert a["instalment"] == pytest.approx(1000.0, rel=1e-12)
    assert a["total interest"] == pytest.approx(0.0, abs=1e-9)


def test_amortisation_checks_its_arguments():
    for bad in (dict(principal=0.0), dict(periods=0), dict(rate=-1.0), dict(grace=10),
                dict(grace=-1), dict(balloon=1.0), dict(kind="bullet")):
        kw = dict(principal=1000.0, rate=0.1, periods=10)
        kw.update(bad)
        with pytest.raises(ValueError):
            apr.amortise(**kw)


def test_the_effective_rate_matches_its_formula_and_its_continuous_limit():
    for m in (1, 2, 12, 365):
        e = apr.effective_rate(0.12, m)
        assert e["effective"] == pytest.approx((1 + 0.12 / m) ** m - 1, rel=1e-12)
        assert e["effective"] <= e["continuous limit"] + 1e-12
    assert apr.effective_rate(0.12, 1)["effective"] == pytest.approx(0.12, rel=1e-12)
    with pytest.raises(ValueError):
        apr.effective_rate(0.12, 0)


# ==========================================================
# the reporters
# ==========================================================
_KW = dict(rate=0.10, periods=12, npv=420.47, rates=1, irr=0.2819, mirr=0.1543, timing="end",
           changes=1, gross=1.0565, net=1.0877, payback=3.14, dpayback=3.22, projects=4,
           conflict=True, best_npv="orchard", best_irr="greenhouse", ambiguous=1,
           budget=30000.0, draws=20000, p_loss=0.31, base=420.47, mean=236.83, p5=-180.0,
           p95=700.0, correlation=-0.5, ratio=1.411, driver="benefits", elasticity=4.648,
           switching=-0.2151, switching_driver="benefits", financial=30000.0,
           economic=65540.0, adjustment=35540.0, biggest="unskilled labour", factor=0.55,
           scf=0.9346, shadow_wage=87.5, market_wage=100.0, ser=32.1, oer=30.0, premium=0.07,
           principal=100000.0, instalment=15582.01, total_interest=55820.09, grace=2,
           balance_after_grace=118810.0, capitalise=True, checks_pass=True,
           first_interest_share=0.578, effective=0.1268, compounds=12, kind="level")
TOPICS = ["measures", "ratio", "rank", "risk", "economic", "loan"]


@pytest.mark.parametrize("topic", TOPICS)
@pytest.mark.parametrize("lang", ["en", "ar"])
def test_every_methodology_paragraph_is_written_and_cited(topic, lang):
    import re
    txt, refs = aprr.methodology(topic, lang, **_KW)
    assert len(txt) > 400, f"{topic}/{lang} is too short"
    assert refs and set(refs) <= set(aprr.REFS.values())
    for leak in ("None", "{", "}", "[", "]", "%s"):
        assert leak not in txt, f"{topic}/{lang} leaked {leak!r}"
    assert not re.search(r"\bnan\b", txt, re.IGNORECASE)


@pytest.mark.parametrize("rates", [0, 1, 3])
def test_the_measures_paragraph_adapts_to_how_many_rates_were_found(rates):
    kw = dict(_KW)
    kw["rates"] = rates
    kw["changes"] = max(rates, 1)
    for lang, needles in (("en", {0: "no internal rate", 1: "internal rate of return is",
                                  3: "different internal rates"}),
                          ("ar", {0: "لا يوجد **معدّل عائدٍ داخلي**",
                                  1: "ومعدّل العائد الداخلي",
                                  3: "معدّلاتٍ مختلفةً للعائد الداخلي"})):
        txt, _ = aprr.methodology("measures", lang, **kw)
        assert needles[rates] in txt, f"{lang}/{rates}: {txt[:200]}"


@pytest.mark.parametrize("topic", TOPICS)
def test_code_comes_in_all_three_languages(topic):
    c = aprr.code(topic)
    assert set(c) == {"Python", "R", "Stata"}
    assert all(len(v) > 100 for v in c.values())


@pytest.mark.parametrize("topic", TOPICS)
def test_the_python_code_offered_to_the_reader_actually_runs(topic):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        exec(compile(aprr.code(topic)["Python"], f"<{topic}>", "exec"), {})


def test_an_unknown_topic_is_an_error():
    with pytest.raises(KeyError):
        aprr.methodology("nonesuch", "en")


def test_the_loan_paragraph_says_so_when_an_identity_fails():
    kw = dict(_KW)
    kw["checks_pass"] = False
    for lang, needle in (("en", "none of its figures should be used"),
                         ("ar", "فلا يصحّ استخدام")):
        txt, _ = aprr.methodology("loan", lang, **kw)
        assert needle in txt


# ==========================================================
# the wing renders — strict rule
# ==========================================================
@pytest.mark.parametrize("lang", ["en", "ar"])
@pytest.mark.parametrize("mode", [True, False])
def test_the_wing_renders_in_both_languages_and_both_modes(lang, mode):
    assert_renders(lang, label=f"appraisal/{mode}", nav="appraisal", ap_mode=mode,
                   ap_r_n=5000)


@pytest.mark.parametrize("timing", ["end", "mid"])
def test_both_timing_conventions_render(timing):
    assert_renders(nav="appraisal", ap_m_t=timing, ap_b_t=timing, ap_r_t=timing,
                   ap_k_t=timing, ap_r_n=5000)


@pytest.mark.parametrize("rate", [0.0, 5.0, 25.0, 40.0])
def test_every_discount_rate_renders(rate):
    assert_renders(nav="appraisal", ap_m_r=rate, ap_b_r=rate, ap_r_r=rate, ap_k_r=rate,
                   ap_r_n=5000)


@pytest.mark.parametrize("kind", ["level", "equal_principal", "interest_only"])
@pytest.mark.parametrize("grace", [0, 3])
def test_every_loan_form_renders(kind, grace):
    assert_renders(nav="appraisal", ap_l_k=kind, ap_l_g=grace, ap_r_n=5000)


@pytest.mark.parametrize("rho", [-0.9, 0.0, 0.9])
def test_every_correlation_renders(rho):
    assert_renders(nav="appraisal", ap_r_rho=rho, ap_r_n=5000)


def test_the_rationed_capital_path_renders():
    assert_renders(nav="appraisal", ap_k_use=True, ap_k_bud=30000.0, ap_r_n=5000)


def test_the_economic_self_check_path_renders():
    assert_renders(nav="appraisal", ap_e_one=True, ap_r_n=5000)
