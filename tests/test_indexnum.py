# ==========================================
# Aetheris Research - v2.2 tests: index numbers
# ==========================================
"""Index numbers permit a kind of test the rest of this platform rarely can.

Fisher's axioms are exact properties, so each one passes or fails by arithmetic and the failures
have a definite size. That makes it possible to assert not only that a formula is computed
correctly but that it has — and lacks — exactly the properties the literature says it has: that
Laspeyres fails time reversal, that only Fisher and Sato-Vartia pass the product test, that
Dutot's index changes when a good is requoted in different units, and that a chained superlative
index drifts on an asymmetric cycle while reading zero on a symmetric one. Where a result is
exact, the tolerance here is machine precision.
"""
from __future__ import annotations


import numpy as np
import pytest

from analytics import indexnum as ix
from analytics import indexnum_report as ixr
from tests.strict_render import assert_renders

BASKET = ix.demo("basket")
P0, Q0 = BASKET["prices"][0], BASKET["quantities"][0]
P1, Q1 = BASKET["prices"][1], BASKET["quantities"][1]
P2, Q2 = BASKET["prices"][2], BASKET["quantities"][2]


def _random_pair(rng, n=None):
    n = int(rng.integers(3, 9)) if n is None else n
    p0 = rng.uniform(1.0, 50.0, n)
    q0 = rng.uniform(1.0, 200.0, n)
    return p0, q0, p0 * rng.uniform(0.6, 1.8, n), q0 * rng.uniform(0.6, 1.8, n)


# ==========================================================
# the formulas, against their own definitions
# ==========================================================
def test_laspeyres_and_paasche_are_their_definitions():
    assert ix.price_index(P0, Q0, P1, Q1, "laspeyres") == pytest.approx(
        float(P1 @ Q0) / float(P0 @ Q0), rel=1e-15)
    assert ix.price_index(P0, Q0, P1, Q1, "paasche") == pytest.approx(
        float(P1 @ Q1) / float(P0 @ Q1), rel=1e-15)


def test_fisher_is_the_geometric_mean_of_laspeyres_and_paasche():
    rng = np.random.default_rng(1)
    for _ in range(50):
        p0, q0, p1, q1 = _random_pair(rng)
        L = ix.price_index(p0, q0, p1, q1, "laspeyres")
        Pa = ix.price_index(p0, q0, p1, q1, "paasche")
        assert ix.price_index(p0, q0, p1, q1, "fisher") == pytest.approx(
            float(np.sqrt(L * Pa)), rel=1e-14)


def test_drobisch_is_the_arithmetic_mean_which_is_why_it_fails_the_product_test():
    L = ix.price_index(P0, Q0, P1, Q1, "laspeyres")
    Pa = ix.price_index(P0, Q0, P1, Q1, "paasche")
    assert ix.price_index(P0, Q0, P1, Q1, "drobisch") == pytest.approx(0.5 * (L + Pa),
                                                                       rel=1e-15)


def test_tornqvist_is_the_share_weighted_geometric_mean():
    s0 = (P0 * Q0) / float(P0 @ Q0)
    s1 = (P1 * Q1) / float(P1 @ Q1)
    want = float(np.exp(np.sum(0.5 * (s0 + s1) * np.log(P1 / P0))))
    assert ix.price_index(P0, Q0, P1, Q1, "tornqvist") == pytest.approx(want, rel=1e-15)


def test_the_elementary_formulas_use_no_quantities():
    """Which is the point of them: at the lowest level of a real index, weights do not exist."""
    rng = np.random.default_rng(2)
    other = rng.uniform(1.0, 500.0, Q0.size)
    for f in ix.ELEMENTARY:
        assert ix.price_index(P0, Q0, P1, Q1, f) == pytest.approx(
            ix.price_index(P0, other, P1, other, f), rel=1e-15)


def test_the_elementary_formulas_are_their_definitions():
    assert ix.price_index(P0, Q0, P1, Q1, "carli") == pytest.approx(
        float(np.mean(P1 / P0)), rel=1e-15)
    assert ix.price_index(P0, Q0, P1, Q1, "dutot") == pytest.approx(
        float(np.mean(P1) / np.mean(P0)), rel=1e-15)
    assert ix.price_index(P0, Q0, P1, Q1, "jevons") == pytest.approx(
        float(np.exp(np.mean(np.log(P1 / P0)))), rel=1e-15)


def test_carli_exceeds_jevons_exceeds_the_harmonic_ordering():
    """The arithmetic-geometric mean inequality, which is the Carli upward bias."""
    rng = np.random.default_rng(3)
    for _ in range(80):
        p0, q0, p1, q1 = _random_pair(rng)
        assert (ix.price_index(p0, q0, p1, q1, "carli")
                >= ix.price_index(p0, q0, p1, q1, "jevons") - 1e-12)


def test_bortkiewicz_identity_holds_exactly():
    """Paasche / Laspeyres = 1 + cov_s(price relatives, quantity relatives) / (means).

    This is the identity behind the usual claim that Laspeyres exceeds Paasche. It holds
    exactly, which the inequality does not.
    """
    rng = np.random.default_rng(4)
    worst = 0.0
    for _ in range(200):
        p0, q0, p1, q1 = _random_pair(rng)
        worst = max(worst, ix.bortkiewicz(p0, q0, p1, q1)["identity gap"])
    assert worst < 1e-12, f"Bortkiewicz's identity failed by {worst:.3e}"


def test_the_sign_of_the_covariance_decides_which_index_is_larger():
    """Not 'Laspeyres usually exceeds Paasche' but 'Laspeyres exceeds Paasche exactly when the
    share-weighted covariance of price and quantity relatives is negative'.

    Asserting the inequality as a law is what this test replaced: it failed on 3 of 200 randomly
    generated cases that had a strictly negative own-price demand response, because own-price
    response alone does not sign the aggregate covariance.
    """
    rng = np.random.default_rng(14)
    seen_both = {True: 0, False: 0}
    for _ in range(300):
        p0, q0, p1, q1 = _random_pair(rng)
        b = ix.bortkiewicz(p0, q0, p1, q1)
        L = ix.price_index(p0, q0, p1, q1, "laspeyres")
        Pp = ix.price_index(p0, q0, p1, q1, "paasche")
        if abs(b["covariance"]) < 1e-9:
            continue
        neg = b["covariance"] < 0
        assert (Pp < L) == neg, (b["covariance"], L, Pp)
        seen_both[neg] += 1
    assert min(seen_both.values()) > 0, (
        f"only one sign appeared, so the equivalence is untested in one direction: {seen_both}")


def test_substitution_usually_but_not_always_puts_laspeyres_above_paasche():
    """The empirical regularity, reported as a frequency rather than asserted as a law."""
    rng = np.random.default_rng(4)
    above = 0
    for _ in range(300):
        n = int(rng.integers(3, 8))
        p0 = rng.uniform(1.0, 50.0, n)
        q0 = rng.uniform(10.0, 200.0, n)
        ratio = rng.uniform(0.7, 1.6, n)
        q1 = q0 * ratio ** (-rng.uniform(0.4, 1.5, n))     # demand falls where price rose
        above += ix.price_index(p0, q0, p0 * ratio, q1, "laspeyres") >= \
            ix.price_index(p0, q0, p0 * ratio, q1, "paasche") - 1e-12
    assert above / 300 > 0.9, f"only {above}/300 had Laspeyres at or above Paasche"
    assert above < 300, ("every case obeyed the inequality, so this data cannot demonstrate "
                         "that it is a regularity rather than a theorem")


def test_bortkiewicz_refuses_data_it_cannot_be_stated_for():
    with pytest.raises(ValueError, match="relatives"):
        ix.bortkiewicz([0.0, 2.0], [1.0, 1.0], [1.0, 2.0], [1.0, 1.0])


def test_the_quantity_index_is_the_price_index_with_the_roles_exchanged():
    rng = np.random.default_rng(5)
    for _ in range(40):
        p0, q0, p1, q1 = _random_pair(rng)
        for f in ix.FORMULAS:
            assert ix.quantity_index(p0, q0, p1, q1, f) == pytest.approx(
                ix.price_index(q0, p0, q1, p1, f), rel=1e-15)


def test_the_value_index_is_the_expenditure_ratio():
    assert ix.value_index(P0, Q0, P1, Q1) == pytest.approx(
        float(P1 @ Q1) / float(P0 @ Q0), rel=1e-15)


def test_an_unknown_formula_and_bad_data_are_errors():
    with pytest.raises(ValueError):
        ix.price_index(P0, Q0, P1, Q1, "edgeworth-marshall-walsh")
    with pytest.raises(ValueError):
        ix.price_index(P0, Q0, P1[:-1], Q1[:-1])
    with pytest.raises(ValueError):
        ix.price_index([-1.0, 2.0], [1.0, 1.0], [1.0, 2.0], [1.0, 1.0])
    with pytest.raises(ValueError):
        ix.price_index([1.0, 2.0], [0.0, 0.0], [1.0, 2.0], [1.0, 1.0])
    with pytest.raises(ValueError):
        ix.price_index([], [], [], [])


def test_a_zero_base_price_is_refused_by_the_ratio_formulas_with_an_explanation():
    """Rather than returning an infinity that propagates silently."""
    p0 = np.array([0.0, 2.0])
    for f in ("carli", "jevons", "tornqvist", "sato_vartia", "geometric_laspeyres"):
        with pytest.raises(ValueError, match="strictly positive"):
            ix.price_index(p0, [1.0, 1.0], [1.0, 2.0], [1.0, 1.0], f)
    # the basket formulas do not need the ratio and still work
    assert np.isfinite(ix.price_index(p0, [1.0, 1.0], [1.0, 2.0], [1.0, 1.0], "laspeyres"))


# ==========================================================
# Fisher's axioms — exact properties, asserted as such
# ==========================================================
@pytest.mark.parametrize("formula", ix.FORMULAS)
def test_identity_holds_for_every_formula(formula):
    """Unchanged prices give one, whatever the quantities did."""
    rng = np.random.default_rng(6)
    for _ in range(20):
        p0, q0, _, q1 = _random_pair(rng)
        assert ix.price_index(p0, q0, p0, q1, formula) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("formula", ix.FORMULAS)
def test_proportionality_holds_for_every_formula(formula):
    rng = np.random.default_rng(7)
    for lam in (0.5, 1.0, 2.3):
        p0, q0, _, q1 = _random_pair(rng)
        assert ix.price_index(p0, q0, lam * p0, q1, formula) == pytest.approx(lam, rel=1e-12)


@pytest.mark.parametrize("formula", ix.FORMULAS)
def test_commodity_reversal_holds_for_every_formula(formula):
    rng = np.random.default_rng(8)
    p0, q0, p1, q1 = _random_pair(rng, 7)
    perm = rng.permutation(7)
    assert ix.price_index(p0[perm], q0[perm], p1[perm], q1[perm], formula) == pytest.approx(
        ix.price_index(p0, q0, p1, q1, formula), rel=1e-13)


@pytest.mark.parametrize("formula", ix.FORMULAS)
def test_time_reversal_passes_exactly_where_the_literature_says_it_does(formula):
    """P(0,1) x P(1,0) = 1. The membership of this set is the substance of the subject."""
    rng = np.random.default_rng(9)
    worst = 0.0
    for _ in range(60):
        p0, q0, p1, q1 = _random_pair(rng)
        worst = max(worst, abs(ix.price_index(p0, q0, p1, q1, formula)
                               * ix.price_index(p1, q1, p0, q0, formula) - 1.0))
    if formula in ix.PASSES_TIME_REVERSAL:
        assert worst < 1e-12, f"{formula} should pass time reversal; worst {worst:.3e}"
    else:
        assert worst > 1e-6, f"{formula} should FAIL time reversal; worst only {worst:.3e}"


@pytest.mark.parametrize("formula", ix.FORMULAS)
def test_the_product_test_passes_only_for_fisher_and_sato_vartia(formula):
    """P x Q = the value ratio. Vartia (1976) proved the second; assuming Fisher is alone is a
    common slip, and this test is what settled it here."""
    rng = np.random.default_rng(10)
    worst = 0.0
    for _ in range(60):
        p0, q0, p1, q1 = _random_pair(rng)
        worst = max(worst, abs(ix.price_index(p0, q0, p1, q1, formula)
                               * ix.quantity_index(p0, q0, p1, q1, formula)
                               / ix.value_index(p0, q0, p1, q1) - 1.0))
    if formula in ix.PASSES_FACTOR_REVERSAL:
        assert worst < 1e-12, f"{formula} should pass the product test; worst {worst:.3e}"
    else:
        assert worst > 1e-7, f"{formula} should FAIL the product test; worst only {worst:.3e}"


def test_tornqvist_nearly_passes_the_product_test_and_that_is_not_passing():
    """It misses by parts in a hundred thousand, which is small enough to be called passing in
    casual writing. The platform's own tolerance must not be loose enough to agree."""
    rng = np.random.default_rng(11)
    worst = max(abs(ix.price_index(*(pq := _random_pair(rng)), "tornqvist")
                    * ix.quantity_index(*pq, "tornqvist")
                    / ix.value_index(*pq) - 1.0) for _ in range(60))
    assert 1e-7 < worst < 1e-1, f"Törnqvist's product-test error came out at {worst:.3e}"


@pytest.mark.parametrize("formula", ix.FORMULAS)
def test_commensurability_fails_for_dutot_alone(formula):
    """Requoting a good in different units must not move the index. Dutot's does, because the
    ratio of average prices is not independent of the units those prices are quoted in."""
    rng = np.random.default_rng(12)
    p0, q0, p1, q1 = _random_pair(rng, 6)
    units = rng.uniform(0.2, 5.0, 6)
    got = ix.price_index(p0 / units, q0 * units, p1 / units, q1 * units, formula)
    base = ix.price_index(p0, q0, p1, q1, formula)
    if formula in ix.PASSES_COMMENSURABILITY:
        assert got == pytest.approx(base, rel=1e-12), formula
    else:
        assert abs(got - base) > 1e-4, f"{formula} should FAIL commensurability"


@pytest.mark.parametrize("formula", ix.FORMULAS)
def test_circularity_passes_only_for_dutot_and_jevons(formula):
    """P(0,1) x P(1,2) = P(0,2). Its failure is chain drift."""
    rng = np.random.default_rng(13)
    worst = 0.0
    for _ in range(40):
        n = 5
        p0, q0 = rng.uniform(1, 50, n), rng.uniform(1, 200, n)
        p1, q1 = p0 * rng.uniform(0.6, 1.8, n), q0 * rng.uniform(0.6, 1.8, n)
        p2, q2 = p1 * rng.uniform(0.6, 1.8, n), q1 * rng.uniform(0.6, 1.8, n)
        chained = (ix.price_index(p0, q0, p1, q1, formula)
                   * ix.price_index(p1, q1, p2, q2, formula))
        direct = ix.price_index(p0, q0, p2, q2, formula)
        worst = max(worst, abs(chained / direct - 1.0))
    if formula in ix.PASSES_CIRCULARITY:
        assert worst < 1e-12, f"{formula} should pass circularity; worst {worst:.3e}"
    else:
        assert worst > 1e-6, f"{formula} should FAIL circularity; worst only {worst:.3e}"


@pytest.mark.parametrize("formula", ix.FORMULAS)
def test_the_mean_value_test_holds(formula):
    """The index lies between the smallest and largest price ratio."""
    rng = np.random.default_rng(14)
    for _ in range(40):
        p0, q0, p1, q1 = _random_pair(rng)
        r = p1 / p0
        got = ix.price_index(p0, q0, p1, q1, formula)
        assert r.min() - 1e-12 <= got <= r.max() + 1e-12, f"{formula}: {got} outside {r.min()}-{r.max()}"


def test_no_formula_passes_every_test_which_is_a_theorem():
    """Fisher (1922), rigorously Eichhorn and Voeller (1976). If a formula ever passed all of
    them here, something in the test harness would be wrong rather than a theorem overturned."""
    r = ix.axioms(P0, Q0, P1, Q1, P2, Q2)
    assert len(r["tests"]) == 8
    assert int(r["passes"]["tests passed"].max()) < 8
    assert any("theorem" in n for n in r["note"])


def test_the_axiom_table_reports_the_size_of_each_failure():
    r = ix.axioms(P0, Q0, P1, Q1, P2, Q2)
    d = r["deviations"].set_index("formula")
    assert abs(float(d.loc["laspeyres", "time reversal"])) > 1e-6
    assert abs(float(d.loc["dutot", "commensurability"])) > 1e-4
    assert abs(float(d.loc["fisher", "factor reversal"])) < 1e-12


def test_the_axiom_table_omits_circularity_when_there_is_no_third_period():
    """Rather than guessing one."""
    r = ix.axioms(P0, Q0, P1, Q1)
    assert "circularity" not in r["tests"]
    assert len(r["tests"]) == 7


# ==========================================================
# series, chaining, and drift
# ==========================================================
def test_a_direct_series_reads_one_at_its_base():
    d = ix.demo("basket")
    for b in range(d["prices"].shape[0]):
        s = ix.series(d["prices"], d["quantities"], "fisher", "direct", b)
        assert float(s["index"].iloc[b]) == pytest.approx(1.0, abs=1e-15)


def test_a_chained_series_reads_one_at_its_base_in_both_directions():
    d = ix.demo("basket")
    for b in range(d["prices"].shape[0]):
        s = ix.series(d["prices"], d["quantities"], "fisher", "chained", b)
        assert float(s["index"].iloc[b]) == pytest.approx(1.0, abs=1e-14)
        assert np.all(np.isfinite(s["index"]))


def test_a_direct_series_matches_the_pairwise_index_at_every_period():
    d = ix.demo("basket")
    P, Q = d["prices"], d["quantities"]
    s = ix.series(P, Q, "tornqvist", "direct", 0)
    for t in range(1, P.shape[0]):
        assert float(s["index"].iloc[t]) == pytest.approx(
            ix.price_index(P[0], Q[0], P[t], Q[t], "tornqvist"), rel=1e-14)


def test_a_chained_series_is_the_product_of_its_links():
    d = ix.demo("cycle")
    P, Q = d["prices"], d["quantities"]
    s = ix.series(P, Q, "fisher", "chained", 0)
    acc = 1.0
    for t in range(1, P.shape[0]):
        acc *= ix.price_index(P[t - 1], Q[t - 1], P[t], Q[t], "fisher")
        assert float(s["index"].iloc[t]) == pytest.approx(acc, rel=1e-13)


@pytest.mark.parametrize("formula", ix.PASSES_CIRCULARITY)
def test_a_circular_formula_shows_no_drift_at_all(formula):
    d = ix.demo("cycle")
    r = ix.chain_drift(d["prices"], d["quantities"], formula)
    assert r["worst drift %"] < 1e-10, f"{formula} drifted by {r['worst drift %']:.3e}%"


@pytest.mark.parametrize("formula", ["laspeyres", "paasche", "fisher", "tornqvist", "walsh",
                                     "sato_vartia"])
def test_a_non_circular_formula_drifts_on_an_asymmetric_cycle(formula):
    """Prices and quantities return exactly to the base, so a direct index must read one again
    and whatever a chained index reads instead was created by the chaining."""
    d = ix.demo("cycle")
    P, Q = d["prices"], d["quantities"]
    assert np.allclose(P[-1], P[0]) and np.allclose(Q[-1], Q[0])
    r = ix.chain_drift(P, Q, formula)
    assert r["cycle"] is True
    assert float(r["table"]["direct"].iloc[-1]) == pytest.approx(1.0, abs=1e-14)
    assert abs(float(r["table"]["chained"].iloc[-1]) - 1.0) > 1e-3, (
        f"{formula} should drift on an asymmetric cycle")
    assert any("pure drift" in n for n in r["note"])


@pytest.mark.parametrize("formula", ["fisher", "tornqvist", "walsh", "sato_vartia"])
def test_a_symmetric_cycle_hides_the_drift_at_the_point_of_return(formula):
    """What cancels on a symmetric path is the drift at the RETURN, not the drift throughout.

    The forward and backward links are reciprocals for a time-reversible formula, so the
    accumulated error unwinds exactly by the time prices are back where they started. The
    intermediate periods still drift, because circularity still fails there. Asserting that a
    symmetric cycle shows no drift *at all* was too strong a claim and this test caught it:
    Fisher drifts 0.226% mid-cycle and 0.000% at the end.
    """
    d = ix.demo("symmetric_cycle")
    r = ix.chain_drift(d["prices"], d["quantities"], formula)
    assert formula in ix.PASSES_TIME_REVERSAL
    assert abs(float(r["table"]["drift %"].iloc[-1])) < 1e-8, (
        f"{formula} should unwind exactly at the return; got "
        f"{float(r['table']['drift %'].iloc[-1]):.3e}%")
    mid = r["table"]["drift %"].iloc[1:-1].abs().max()
    assert mid > 1e-6, (f"{formula} showed no intermediate drift either, so this data cannot "
                        f"demonstrate that circularity still fails mid-cycle")


def test_laspeyres_drifts_even_on_a_symmetric_cycle():
    """Because it fails time reversal, so the links do not cancel."""
    d = ix.demo("symmetric_cycle")
    r = ix.chain_drift(d["prices"], d["quantities"], "laspeyres")
    assert r["worst drift %"] > 1.0


def test_series_checks_its_arguments():
    d = ix.demo("basket")
    with pytest.raises(ValueError):
        ix.series(d["prices"], d["quantities"][:-1])
    with pytest.raises(ValueError):
        ix.series(d["prices"][:1], d["quantities"][:1])
    with pytest.raises(ValueError):
        ix.series(d["prices"], d["quantities"], base=9)
    with pytest.raises(ValueError):
        ix.series(d["prices"], d["quantities"], method="spliced")


def test_an_unknown_demo_is_an_error():
    with pytest.raises(ValueError):
        ix.demo("hedonic")


# ==========================================================
# deflating, rebasing, splicing
# ==========================================================
def test_rebasing_cannot_change_any_growth_rate():
    """It is division, so a 'rebased' series whose ratios moved has been recomputed instead."""
    x = np.array([100.0, 112.5, 121.3, 135.8, 149.9])
    orig = x[1:] / x[:-1]
    for nb in range(x.size):
        r = ix.rebase(x, nb)["rebased"].to_numpy(float)
        assert np.allclose(r[1:] / r[:-1], orig, rtol=1e-15)
        assert r[nb] == pytest.approx(100.0, rel=1e-15)


def test_rebasing_is_reversible():
    x = np.array([100.0, 112.5, 121.3, 135.8])
    once = ix.rebase(x, 2)["rebased"].to_numpy(float)
    back = ix.rebase(once, 0, scale=x[0])["rebased"].to_numpy(float)
    assert np.allclose(back, x, rtol=1e-13)


def test_rebasing_checks_its_arguments():
    with pytest.raises(ValueError):
        ix.rebase([1.0, 2.0], 5)
    with pytest.raises(ValueError):
        ix.rebase([0.0, 2.0], 0)


def test_the_growth_identity_holds_exactly_and_the_shortcut_does_not():
    """(1 + nominal) = (1 + real) x (1 + inflation). Subtracting inflation drops the
    cross-product, which is the commonest arithmetic error in deflated work."""
    v = np.array([1000.0, 1250.0, 1600.0, 2100.0])
    p = np.array([100.0, 118.0, 142.0, 180.0])
    d = ix.deflate(v, p)
    t = d["table"]
    exact = (1 + t["nominal growth"]) - (1 + t["real growth"]) * (1 + t["inflation"])
    assert float(np.nanmax(np.abs(exact))) < 1e-14
    assert d["worst approximation error"] > 0.005, (
        "at these inflation rates the shortcut should be visibly wrong")


def test_deflating_reproduces_the_nominal_series_when_prices_are_flat():
    v = np.array([1000.0, 1250.0, 1600.0])
    d = ix.deflate(v, np.array([100.0, 100.0, 100.0]))
    assert np.allclose(d["table"]["real (base prices)"], v, rtol=1e-15)


def test_the_real_series_equals_the_nominal_one_at_the_base_period():
    v = np.array([1000.0, 1250.0, 1600.0, 2100.0])
    p = np.array([100.0, 118.0, 142.0, 180.0])
    for b in range(v.size):
        t = ix.deflate(v, p, b)["table"]
        assert float(t["real (base prices)"].iloc[b]) == pytest.approx(v[b], rel=1e-15)


def test_deflating_checks_its_arguments():
    with pytest.raises(ValueError):
        ix.deflate([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        ix.deflate([1.0, 2.0], [1.0, 0.0])
    with pytest.raises(ValueError):
        ix.deflate([1.0, 2.0], [1.0, 1.0], base=7)


def test_splicing_preserves_every_growth_rate_and_invents_none():
    old = np.array([100.0, 105.0, 111.0, 118.0])
    new = np.array([80.0, 85.0, 91.0, 98.0])
    s = ix.splice(old, new, 3, 0)
    j = s["table"]["spliced"].to_numpy(float)
    assert np.allclose(j[:4], old, rtol=1e-15)
    g_j = j[1:] / j[:-1]
    assert np.allclose(g_j[:3], old[1:] / old[:-1], rtol=1e-15)
    assert np.allclose(g_j[3:], (new[1:] / new[:-1])[0:], rtol=1e-13)
    assert s["scale factor"] == pytest.approx(old[3] / new[0], rel=1e-15)


def test_splicing_reports_the_size_of_the_break():
    s = ix.splice([100.0, 118.0], [80.0, 90.0], 1, 0)
    assert s["break %"] == pytest.approx(100.0 * (80.0 / 118.0 - 1.0), rel=1e-12)
    assert any("consistent *level*" in n or "consistent **level**" in n for n in s["note"])


def test_splicing_checks_its_arguments():
    with pytest.raises(ValueError):
        ix.splice([1.0, 2.0], [1.0, 2.0], 9, 0)
    with pytest.raises(ValueError):
        ix.splice([1.0, 2.0], [0.0, 2.0], 1, 0)


# ==========================================================
# contributions
# ==========================================================
@pytest.mark.parametrize("formula", ["tornqvist", "sato_vartia", "geometric_laspeyres",
                                     "geometric_paasche", "laspeyres"])
def test_contributions_sum_to_the_index_exactly(formula):
    c = ix.contributions(P0, Q0, P1, Q1, BASKET["goods"], formula)
    assert c["additivity gap"] < 1e-12
    assert c["index"] == pytest.approx(ix.price_index(P0, Q0, P1, Q1, formula), rel=1e-12)
    assert float(c["table"]["share of total %"].sum()) == pytest.approx(100.0, abs=1e-8)


def test_fisher_is_refused_rather_than_approximated():
    """A contribution table whose parts do not sum to the total invites the misreading it exists
    to prevent, so an approximation is not offered."""
    with pytest.raises(ValueError, match="geometric mean"):
        ix.contributions(P0, Q0, P1, Q1, BASKET["goods"], "fisher")


def test_a_contribution_is_its_weight_times_its_own_log_change():
    c = ix.contributions(P0, Q0, P1, Q1, BASKET["goods"], "tornqvist")
    t = c["table"]
    assert np.allclose(t["contribution (log)"], t["weight"] * t["log change"], rtol=1e-13)


def test_the_weights_sum_to_one():
    for f in ("tornqvist", "sato_vartia", "geometric_laspeyres", "laspeyres"):
        c = ix.contributions(P0, Q0, P1, Q1, BASKET["goods"], f)
        assert float(c["table"]["weight"].sum()) == pytest.approx(1.0, abs=1e-12)


def test_contributions_need_one_label_per_good():
    with pytest.raises(ValueError):
        ix.contributions(P0, Q0, P1, Q1, ["only one"], "tornqvist")


# ==========================================================
# the reporters
# ==========================================================
_KW = dict(goods=5, laspeyres=1.265064, paasche=1.249814, fisher=1.257416,
           tornqvist=1.257262, value=1.188826, spread=0.01525, tests=8, best=7,
           best_names="fisher, jevons, sato_vartia",
           fails_time="laspeyres, paasche, drobisch, carli",
           fails_factor="all but fisher and sato_vartia", fails_comm="dutot",
           comm_size=0.0454, time_size=0.0136, passes_circ="dutot, jevons", periods=5,
           formula="fisher", method="chained", drift=-5.1375, cycle=True,
           chained_end=0.948625, direct_end=1.0, base=0, worst=0.012948, exact=4.441e-16,
           scale=1.475, break_pct=-32.20, index=1.257262, gap=8.33e-17, top="wheat",
           top_share=43.05, top_weight=0.29293, top_ratio=1.4)
TOPICS = ["formulas", "axioms", "series", "deflate", "contributions"]
# "None passes all of them" is deliberate prose in the axioms paragraph, not a leaked value.
# `None` is matched case-sensitively: a case-insensitive match finds "none" inside
# "nonetheless", which is how this test first failed on correct prose.
_LEAK = __import__("re").compile(r"(?i:\bnan\b)|\bNone\b(?! passes)|\{|\}|%s")


@pytest.mark.parametrize("topic", TOPICS)
@pytest.mark.parametrize("lang", ["en", "ar"])
def test_every_methodology_paragraph_is_written_and_cited(topic, lang):
    txt, refs = ixr.methodology(topic, lang, **_KW)
    assert len(txt) > 500, f"{topic}/{lang} is too short"
    assert refs and set(refs) <= set(ixr.REFS.values())
    m = _LEAK.search(txt)
    assert not m, f"{topic}/{lang} leaked {txt[max(0, m.start() - 50):m.end() + 20]!r}"


def test_counts_are_formatted_as_counts():
    """It read '8.000000 of Fisher's tests' until a separate integer formatter was added."""
    txt, _ = ixr.methodology("axioms", "en", **_KW)
    assert "8 of Fisher's tests" in txt
    assert "8.000000" not in txt


def test_the_axioms_paragraph_states_that_no_formula_passes_everything():
    for lang, needle in (("en", "None passes all of them"), ("ar", "ولا صيغة تجتازها كلّها")):
        txt, _ = ixr.methodology("axioms", lang, **_KW)
        assert needle in txt


@pytest.mark.parametrize("topic", TOPICS)
def test_code_comes_in_all_three_languages(topic):
    c = ixr.code(topic)
    assert set(c) == {"Python", "R", "Stata"}
    assert all(len(v) > 100 for v in c.values())


@pytest.mark.parametrize("topic", TOPICS)
def test_the_python_code_offered_to_the_reader_actually_runs(topic):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        exec(compile(ixr.code(topic)["Python"], f"<{topic}>", "exec"), {})


def test_an_unknown_topic_is_an_error():
    with pytest.raises(KeyError):
        ixr.methodology("hedonic", "en")


# ==========================================================
# the wing renders — strict rule
# ==========================================================
@pytest.mark.parametrize("lang", ["en", "ar"])
@pytest.mark.parametrize("mode", [True, False])
def test_the_wing_renders_in_both_languages_and_both_modes(lang, mode):
    assert_renders(lang, label=f"indices/{mode}", nav="indices", ix_mode=mode)


@pytest.mark.parametrize("kind", ["cycle", "symmetric_cycle", "basket"])
def test_every_series_demonstration_renders(kind):
    assert_renders(nav="indices", ix_s_k=kind)


@pytest.mark.parametrize("formula", ix.FORMULAS)
def test_every_formula_renders_on_the_series_page(formula):
    assert_renders(nav="indices", ix_s_f=formula)


@pytest.mark.parametrize("formula", ["tornqvist", "sato_vartia", "laspeyres",
                                     "geometric_laspeyres", "geometric_paasche"])
def test_every_additive_formula_renders_on_the_contributions_page(formula):
    assert_renders(nav="indices", ix_c_f=formula)


@pytest.mark.parametrize("a,b", [(0, 1), (0, 2), (1, 2), (2, 0)])
def test_every_period_pair_renders(a, b):
    assert_renders(nav="indices", ix_f_a=a, ix_f_b=b, ix_c_a=a, ix_c_b=b)


def test_an_unparseable_splice_input_renders_a_warning_rather_than_failing():
    assert_renders(nav="indices", ix_d_o="100, abc", ix_d_n="80, 85")
