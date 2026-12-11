"""v2.3 — input-output analysis and social accounting matrices (catalogue §2.2).

The tests are organised around the independent second route rather than around the functions:
the Leontief inverse against its own power series and against a hand-solved closed form, the
Ghosh inverse against the diagonal-similarity identity, the multipliers against a simulated
shock propagated to convergence, the footprints against conservation, the SAM decompositions
against the matrix they decompose, and the structural paths against Coates' gain formula.
"""
from __future__ import annotations

import numpy as np
import pytest

from analytics import iotable as io
from analytics import iotable_report as ior
from tests.strict_render import assert_renders

# The canonical two-sector table. Its Leontief inverse is published, which makes it the one
# case here whose answer was computed by somebody else.
MB_Z = np.array([[150.0, 500.0], [200.0, 100.0]])
MB_F = np.array([350.0, 1700.0])
MB_X = np.array([1000.0, 2000.0])
MB_A = np.array([[0.15, 0.25], [0.20, 0.05]])
AG = io.demo("agriculture")


def _random_table(rng, n=None):
    """A productive table with a plausible shape: positive flows and positive value added."""
    n = int(rng.integers(2, 7)) if n is None else n
    while True:
        A = rng.uniform(0.0, 0.75 / n, (n, n))
        if io.viable(A)["productive"]:
            break
    x = rng.uniform(100.0, 2000.0, n)
    Z = A * x[None, :]
    f = x - Z.sum(axis=1)
    if np.any(f <= 0):                      # keep final demand positive
        return _random_table(rng, n)
    return Z, f, x


# ==========================================================
# the table and its identities
# ==========================================================
def test_the_table_satisfies_both_accounting_identities():
    tb = io.table(MB_Z, final=MB_F, names=["agriculture", "industry"])
    assert tb["row gap"] == pytest.approx(0.0, abs=1e-12)
    assert tb["column gap"] == pytest.approx(0.0, abs=1e-12)
    assert np.allclose(tb["output"], MB_X)
    assert any("balances in both directions" in n for n in tb["note"])


def test_output_can_be_given_instead_of_final_demand_and_agrees():
    a = io.table(MB_Z, final=MB_F)
    b = io.table(MB_Z, x=MB_X)
    assert np.allclose(a["output"], b["output"])
    assert np.allclose(a["final"], b["final"])


def test_an_inconsistent_table_is_reported_and_not_silently_balanced():
    tb = io.table(MB_Z, final=MB_F, x=MB_X + np.array([0.0, 500.0]))
    assert tb["row gap"] > 1.0
    assert any("row identity does not hold" in n for n in tb["note"])
    # and the coefficients are still those of the table as given, not of a repaired one
    assert np.allclose(io.coefficients(tb["Z"], tb["output"])[:, 0], MB_A[:, 0])


def test_the_table_refuses_data_it_cannot_model():
    with pytest.raises(ValueError, match="square"):
        io.table(np.ones((2, 3)), final=[1, 2])
    with pytest.raises(ValueError, match="negative"):
        io.table([[1.0, -2.0], [1.0, 1.0]], final=[1.0, 1.0])
    with pytest.raises(ValueError, match="zero or negative gross output"):
        io.table([[0.0, 0.0], [0.0, 0.0]], final=[0.0, 1.0])
    with pytest.raises(ValueError, match="either final demand or gross output"):
        io.table(MB_Z)
    with pytest.raises(ValueError, match="sector names"):
        io.table(MB_Z, final=MB_F, names=["only one"])
    with pytest.raises(ValueError, match="finite"):
        io.table([[np.nan, 1.0], [1.0, 1.0]], final=[1.0, 1.0])


def test_coefficients_normalise_by_columns_and_allocation_by_rows():
    A = io.coefficients(MB_Z, MB_X)
    B = io.allocation(MB_Z, MB_X)
    assert np.allclose(A, MB_A), A
    assert np.allclose(B, MB_Z / MB_X[:, None])
    # the two are not the same matrix, and confusing them is the commonest error in this field
    assert not np.allclose(A, B)


# ==========================================================
# viability — the condition that makes any of this mean anything
# ==========================================================
def test_a_productive_table_passes_both_forms_of_the_condition():
    v = io.viable(MB_A)
    assert v["productive"] and v["hawkins simon"]
    assert v["spectral radius"] < 1.0
    assert all(d > 0 for d in v["leading minors"])


def test_an_unproductive_table_is_caught_rather_than_inverted():
    A = np.array([[0.6, 0.7], [0.7, 0.6]])          # column sums above one
    v = io.viable(A)
    assert not v["productive"]
    assert any("not productive" in n for n in v["note"])
    with pytest.raises(ValueError, match="productive"):
        io.paths(A, 0, 1)


def test_the_eigenvalue_and_determinant_routes_agree_on_productivity():
    """Hawkins-Simon via leading minors and the spectral radius are different statements of the
    same condition, so they must agree. They are computed by unrelated code paths."""
    rng = np.random.default_rng(7)
    checked = 0
    for _ in range(300):
        n = int(rng.integers(2, 6))
        A = rng.uniform(0.0, 0.9, (n, n)) * rng.uniform(0.2, 1.4)
        v = io.viable(A)
        if 0.85 < v["spectral radius"] < 1.15:      # skip the boundary, where both are fragile
            continue
        assert v["productive"] == v["hawkins simon"], (v["spectral radius"],
                                                       v["leading minors"])
        checked += 1
    assert checked > 150, f"only {checked} cases were away from the boundary"


# ==========================================================
# the Leontief inverse
# ==========================================================
def test_the_inverse_matches_the_hand_solved_closed_form():
    """For two sectors the inverse is adj(I−A)/det(I−A), which can be written down."""
    d = (1 - MB_A[0, 0]) * (1 - MB_A[1, 1]) - MB_A[0, 1] * MB_A[1, 0]
    closed = np.array([[1 - MB_A[1, 1], MB_A[0, 1]], [MB_A[1, 0], 1 - MB_A[0, 0]]]) / d
    L = io.leontief(MB_A)["L"]
    assert np.allclose(L, closed, atol=1e-15)
    # and against the figures published for this table
    assert np.allclose(L, [[1.2541, 0.3300], [0.2640, 1.1221]], atol=5e-5)


def test_the_inverse_equals_its_own_power_series():
    """Not a slower route to the same number — the series is what the inverse MEANS, and each
    term is a round of the supply chain."""
    rng = np.random.default_rng(11)
    worst = 0.0
    for _ in range(200):
        Z, f, x = _random_table(rng)
        lt = io.leontief(io.coefficients(Z, x))
        worst = max(worst, lt["gap"])
        assert np.allclose(lt["L"], lt["series"], atol=1e-10)
    assert worst < 1e-9, f"worst disagreement {worst:.3e}"


def test_the_round_contributions_fall_and_are_all_positive():
    lt = io.leontief(io.coefficients(AG["Z"], AG["Z"].sum(axis=1) + AG["final"]))
    c = np.array(lt["round contributions"])
    assert np.all(c >= 0)
    assert np.all(np.diff(c[:6]) < 0), c[:6]
    assert 1 <= lt["rounds for 90%"] <= len(c)


def test_the_model_reproduces_the_table_it_was_built_from():
    for Z, f in ((MB_Z, MB_F), (AG["Z"], AG["final"])):
        r = io.reproduce(Z, final=f)
        assert r["gap"] < 1e-9
        assert r["relative gap"] < 1e-12


def test_normalising_by_rows_instead_of_columns_is_visibly_wrong():
    """Both directions give coefficients between zero and one, so the error is invisible on
    inspection and only shows up against the table's own output."""
    r = io.reproduce(AG["Z"], final=AG["final"])
    assert r["row normalised gap"] > 1.0
    assert r["row normalised gap"] / max(r["gap"], 1e-300) > 1e6


# ==========================================================
# the Ghosh inverse and the relation between the two
# ==========================================================
def test_the_two_inverses_are_similar_matrices():
    """G = diag(x)⁻¹ L diag(x) exactly, so they share eigenvalues and determinant. This is also
    the cleanest check that A and B came from the same table."""
    rng = np.random.default_rng(13)
    worst = worst_ev = 0.0
    for _ in range(200):
        Z, f, x = _random_table(rng)
        L = io.leontief(io.coefficients(Z, x))["L"]
        G = io.ghosh(io.allocation(Z, x))["G"]
        gi = io.ghosh_identity(L, G, x)
        worst = max(worst, gi["gap"])
        worst_ev = max(worst_ev, gi["eigenvalue gap"])
    assert worst < 1e-9, f"identity failed by {worst:.3e}"
    assert worst_ev < 1e-9, f"eigenvalues differ by {worst_ev:.3e}"


def test_the_ghosh_result_says_what_it_is_for():
    g = io.ghosh(io.allocation(MB_Z, MB_X))
    assert any("Oosterhaven" in n for n in g["note"])
    assert any("not as a quantity model" in n for n in g["note"])


# ==========================================================
# multipliers
# ==========================================================
def test_output_multipliers_match_a_simulated_unit_shock():
    """The inverse's column sums against injecting one unit and propagating the rounds until the
    increment vanishes. The two share no code beyond the coefficient matrix."""
    rng = np.random.default_rng(17)
    worst = 0.0
    for _ in range(120):
        Z, f, x = _random_table(rng)
        m = io.multipliers(io.coefficients(Z, x))
        worst = max(worst, m["simulation gap"])
        assert np.allclose(m["output"], m["simulated"], atol=1e-10)
    assert worst < 1e-9, f"worst disagreement {worst:.3e}"


def test_every_output_multiplier_is_at_least_one():
    """A unit of final demand needs at least that unit produced, so a multiplier below one would
    mean output appearing from nowhere."""
    rng = np.random.default_rng(19)
    for _ in range(120):
        Z, f, x = _random_table(rng)
        assert np.all(io.multipliers(io.coefficients(Z, x))["output"] >= 1.0 - 1e-12)


def test_type_two_exceeds_type_one_by_construction():
    """Adding a spending channel cannot lower a multiplier. This is arithmetic, not evidence, and
    the note says so."""
    rng = np.random.default_rng(23)
    checked = 0
    for _ in range(150):
        Z, f, x = _random_table(rng)
        n = len(x)
        h = rng.uniform(0.05, 0.45, n)
        c = rng.uniform(0.02, 0.30, n)
        try:
            m = io.multipliers(io.coefficients(Z, x), income=h, consumption=c)
        except ValueError:
            continue                        # closed model not productive; refused, not fudged
        t = m["table"]
        assert np.all(t["output (Type II)"].to_numpy() >= t["output (Type I)"].to_numpy() - 1e-12)
        assert np.all(t["Type II / Type I"].to_numpy() >= 1.0 - 1e-12)
        checked += 1
    assert checked > 50
    m = io.multipliers(MB_A, income=[0.3, 0.25], consumption=[0.55, 0.40])
    assert any("arithmetic, not evidence" in n for n in m["note"])


def test_a_closed_model_that_does_not_converge_is_refused_with_a_reason():
    with pytest.raises(ValueError, match="normalised by"):
        io.multipliers(MB_A, income=[0.9, 0.9], consumption=[0.9, 0.9])


def test_income_and_employment_multipliers_are_the_weighted_inverse():
    h = np.array([0.34, 0.22, 0.18, 0.41])
    e = np.array([0.029, 0.0085, 0.0046, 0.0122])
    x = AG["Z"].sum(axis=1) + AG["final"]
    A = io.coefficients(AG["Z"], x)
    L = io.leontief(A)["L"]
    m = io.multipliers(A, income=h, employment=e, names=AG["names"])
    assert np.allclose(m["income"], h @ L, rtol=1e-14)
    assert np.allclose(m["employment"], e @ L, rtol=1e-14)
    assert np.allclose(m["table"]["income, per unit of income"], (h @ L) / h, rtol=1e-14)


def test_multipliers_check_their_coefficient_vectors():
    with pytest.raises(ValueError, match="income coefficients"):
        io.multipliers(MB_A, income=[0.3])
    with pytest.raises(ValueError, match="cannot be negative"):
        io.multipliers(MB_A, income=[-0.1, 0.2])
    with pytest.raises(ValueError, match="employment"):
        io.multipliers(MB_A, employment=[0.1, 0.2, 0.3])


# ==========================================================
# linkages, key sectors, extraction
# ==========================================================
def test_normalised_linkages_average_exactly_one():
    rng = np.random.default_rng(29)
    for _ in range(100):
        Z, f, x = _random_table(rng)
        lk = io.linkages(io.coefficients(Z, x), x=x)
        assert lk["backward"].mean() == pytest.approx(1.0, abs=1e-12)
        assert lk["forward"].mean() == pytest.approx(1.0, abs=1e-12)


def test_the_two_forward_measures_differ_and_the_difference_is_reported():
    """Row sums of L add coefficients with different sectors' outputs in their denominators. The
    engine computes both and names the sectors whose classification changes."""
    x = AG["Z"].sum(axis=1) + AG["final"]
    lk = io.linkages(io.coefficients(AG["Z"], x), x=x, names=AG["names"])
    assert not np.allclose(lk["forward"], lk["forward from L"])
    assert set(lk["changed"]) == {
        n for i, n in enumerate(AG["names"])
        if lk["classification"][i] != lk["classification from L"][i]}


@pytest.mark.parametrize("k,s", [(1, 1000.0), (0, 0.001), (3, 25.0)])
def test_what_a_units_change_moves_and_what_it_leaves_alone(k, s):
    """Remeasuring one sector's output rescales its ROW of Z, its final demand and its own
    output — not its column, which records what it buys in the sellers' units. Getting that
    wrong was how this test first failed.

    Four facts, all asserted, because the first draft of the engine's note claimed the third and
    implied the opposite of the fourth:
      1. the allocation matrix B is wholly unchanged
      2. the Ghosh forward linkage is therefore unchanged
      3. the L-based forward measure moves by multiples
      4. the BACKWARD measure moves by just as much — so units-invariance is not what separates
         backward from forward, and the engine no longer suggests it is
    """
    Z, f = AG["Z"].copy(), AG["final"].copy()
    x = Z.sum(axis=1) + f
    base = io.linkages(io.coefficients(Z, x), x=x)
    B0 = io.allocation(Z, x)
    Z2, f2, x2 = Z.copy(), f.copy(), x.copy()
    Z2[k, :] *= s
    f2[k] *= s
    x2[k] *= s
    assert np.allclose(Z2.sum(axis=1) + f2, x2), "the rescaling must keep the row identity"
    assert np.allclose(io.allocation(Z2, x2), B0, rtol=1e-12), "B must be untouched"
    alt = io.linkages(io.coefficients(Z2, x2), x=x2)
    assert np.allclose(alt["forward"], base["forward"], rtol=1e-10), (
        "the Ghosh forward measure must be invariant to a sector's units")
    assert not np.allclose(alt["forward from L"], base["forward from L"], rtol=1e-3), (
        "the L-based forward measure must visibly change, or this test proves nothing")
    assert not np.allclose(alt["backward"], base["backward"], rtol=1e-3), (
        "the backward measure is NOT units-invariant either; if this ever passes, the claim in "
        "the engine's note has drifted back to the overclaim it started as")


def test_linkages_need_either_the_allocation_matrix_or_the_output_vector():
    with pytest.raises(ValueError, match="allocation matrix B or the gross output"):
        io.linkages(MB_A)


def test_extraction_costs_more_than_the_sector_itself_produces():
    ex = io.extraction(AG["Z"], final=AG["final"], names=AG["names"])
    t = ex["table"]
    assert np.all(t["total loss"].to_numpy() > 0)
    assert np.all(t["loss %"].to_numpy() <= 100.0 + 1e-9)
    assert np.any(t["loss %"].to_numpy() > t["own output %"].to_numpy())


def test_the_extraction_halves_do_not_add_to_the_whole():
    """Counting the feedback between the two channels once in the full extraction and twice if
    the halves are summed. The engine reports the gap and never adds them."""
    ex = io.extraction(AG["Z"], final=AG["final"], names=AG["names"])
    assert float(ex["table"]["halves minus whole"].abs().max()) > 1.0
    assert any("never added" in n for n in ex["note"])


# ==========================================================
# multi-regional tables and footprints
# ==========================================================
def _two_region(share=0.2):
    Z, f = AG["Z"], AG["final"]
    n = len(f)
    home = (1 - share) * Z / 2
    away = share * Z / 2
    blocks = [[home if r == s else away for s in range(2)] for r in range(2)]
    fin = [[f / 2 if r == s else np.zeros(n) for s in range(2)] for r in range(2)]
    return blocks, fin


def test_a_multi_regional_table_assembles_into_a_balanced_table():
    blocks, fin = _two_region()
    m = io.mrio(blocks, fin, regions=["north", "south"], sectors=AG["names"])
    assert m["Z"].shape == (8, 8)
    assert m["table"]["row gap"] < 1e-9
    assert m["interregional share"] == pytest.approx(0.2, abs=1e-12)
    assert m["labels"][0] == "north/field crops"


def test_mrio_checks_the_shape_of_every_block():
    blocks, fin = _two_region()
    blocks[0][1] = np.ones((3, 3))
    with pytest.raises(ValueError, match="block"):
        io.mrio(blocks, fin)
    blocks, fin = _two_region()
    fin[0][0] = np.ones(2)
    with pytest.raises(ValueError, match="final demand"):
        io.mrio(blocks, fin)


def test_interregional_feedback_is_never_negative():
    """A chain that can leave a region and return cannot generate less than one confined to it."""
    for share in (0.0, 0.1, 0.3, 0.45):
        blocks, fin = _two_region(share)
        fb = io.feedback(blocks, fin, regions=["north", "south"], sectors=AG["names"])
        assert float(fb["table"]["interregional feedback"].min()) >= -1e-12
        if share == 0.0:
            assert float(fb["table"]["interregional feedback"].max()) < 1e-9, (
                "with no trade there is nothing to feed back")
        else:
            assert float(fb["table"]["feedback %"].mean()) > 0.0


def test_feedback_rises_with_the_share_of_trade():
    means = []
    for share in (0.05, 0.2, 0.4):
        blocks, fin = _two_region(share)
        fb = io.feedback(blocks, fin, regions=["north", "south"], sectors=AG["names"])
        means.append(float(fb["table"]["feedback %"].mean()))
    assert means == sorted(means), means


def test_a_footprint_conserves_what_it_reallocates():
    """Embodied must equal direct: every unit emitted is embodied in exactly one unit of final
    demand. Above means double counting, below means a truncated chain."""
    rng = np.random.default_rng(31)
    worst = 0.0
    for _ in range(150):
        Z, f, x = _random_table(rng)
        e = rng.uniform(0.0, 3.0, len(x))
        fp = io.footprint(io.coefficients(Z, x), e, f)
        worst = max(worst, fp["relative gap"])
    assert worst < 1e-12, f"conservation failed by {worst:.3e} relative"


def test_the_production_and_consumption_accounts_sum_to_the_same_total():
    x = AG["Z"].sum(axis=1) + AG["final"]
    A = io.coefficients(AG["Z"], x)
    fp = io.footprint(A, AG["emissions"], AG["final"], labels=AG["names"],
                      groups=["crops", "livestock", "crops", "services"])
    g = fp["by group"]
    assert float(g["production-based"].sum()) == pytest.approx(
        float(g["consumption-based"].sum()), rel=1e-12)
    assert float(g["embodied in trade"].sum()) == pytest.approx(0.0, abs=1e-9)
    assert any("without any emissions falling anywhere" in n for n in fp["note"])


def test_a_footprint_with_zero_intensity_is_zero_and_not_an_error():
    x = AG["Z"].sum(axis=1) + AG["final"]
    fp = io.footprint(io.coefficients(AG["Z"], x), np.zeros(4), AG["final"])
    assert fp["total direct"] == pytest.approx(0.0, abs=1e-12)
    assert fp["total embodied"] == pytest.approx(0.0, abs=1e-12)


def test_footprint_checks_its_inputs():
    x = AG["Z"].sum(axis=1) + AG["final"]
    A = io.coefficients(AG["Z"], x)
    with pytest.raises(ValueError, match="intensity"):
        io.footprint(A, [1.0], AG["final"])
    with pytest.raises(ValueError, match="cannot be negative"):
        io.footprint(A, [-1.0, 1.0, 1.0, 1.0], AG["final"])
    with pytest.raises(ValueError, match="group labels"):
        io.footprint(A, AG["emissions"], AG["final"], groups=["a"])


# ==========================================================
# social accounting matrices
# ==========================================================
SAM = io.demo_sam()
SAM_RAW = io.demo_sam(raw=True)


def test_the_demonstration_sam_actually_balances():
    """The draft does not, deliberately — it is the realistic starting point — and `demo_sam()`
    returns it balanced. An earlier version of this demonstration claimed to balance and was out
    by 500 for one account, which is what this test exists to stop recurring."""
    raw = io.sam(SAM_RAW["T"], SAM_RAW["names"], SAM_RAW["endogenous"])
    assert raw["imbalance"] > 100.0, "the draft is supposed to be unbalanced"
    bal = io.sam(SAM["T"], SAM["names"], SAM["endogenous"])
    assert bal["balanced"] and bal["imbalance"] < 1e-9


def test_the_balance_table_reports_every_account():
    s = io.sam(SAM_RAW["T"], SAM_RAW["names"], SAM_RAW["endogenous"])
    assert len(s["balance"]) == s["k"]
    assert np.allclose(s["balance"]["imbalance"], s["receipts"] - s["outlays"])
    assert any("does not balance" in n for n in s["note"])


def test_the_endogenous_split_is_named_in_the_result():
    """A SAM multiplier is meaningless without it, and the number alone cannot convey it."""
    s = io.sam(SAM["T"], SAM["names"], ["crops", "households"])
    assert len(s["endogenous"]) == 2 and len(s["exogenous"]) == 6
    assert any("central assumption" in n for n in s["note"])
    s2 = io.sam(SAM["T"], SAM["names"], [0, 5])
    assert s2["endogenous"] == s["endogenous"], "names and indices must agree"


def test_sam_refuses_data_it_cannot_model():
    with pytest.raises(ValueError, match="square"):
        io.sam(np.ones((2, 3)))
    with pytest.raises(ValueError, match="negative"):
        io.sam([[1.0, -1.0], [1.0, 1.0]])
    with pytest.raises(ValueError, match="account names"):
        io.sam(np.ones((2, 2)), names=["only one"])
    with pytest.raises(ValueError, match="endogenous"):
        io.sam(np.ones((2, 2)), endogenous=[])
    with pytest.raises(ValueError, match="duplicates or out-of-range"):
        io.sam(np.ones((2, 2)), endogenous=[0, 5])


def test_the_sam_multiplier_matrix_has_a_meaning_in_every_cell():
    r = io.sam_multipliers(SAM["T"], SAM["names"], SAM["endogenous"])
    M = r["M"]
    n = len(r["names"])
    assert M.shape == (n, n)
    assert np.all(M >= 0.0), "a non-negative injection cannot reduce any account's receipts"
    assert np.all(np.diag(M) >= 1.0 - 1e-12), (
        "an injection into an account must raise that account's own receipts by at least itself")


@pytest.mark.parametrize("nb", [2, 3, 4])
def test_both_pyatt_round_decompositions_are_exact(nb):
    """M = M₃M₂M₁ and M = I + (M₁−I) + (M₂−I)M₁ + (M₃−I)M₂M₁. The literature states these for
    three blocks; the generalisation to k blocks follows from
    (I − A*^k) = (I − A*)(I + A* + … + A*^{k−1}) and is checked here for two, three and four."""
    rng = np.random.default_rng(100 + nb)
    done = 0
    for _ in range(80):
        per = 2
        ne = nb * per
        k = ne + 1
        S = rng.uniform(0.0, 0.7 / ne, (k, k))
        y = rng.uniform(100.0, 500.0, k)
        T = S * y[None, :]
        blocks = [list(range(b * per, (b + 1) * per)) for b in range(nb)]
        try:
            d = io.sam_multipliers(T, endogenous=list(range(ne)), blocks=blocks)["decomposition"]
        except ValueError:
            continue
        assert d["multiplicative gap"] < 1e-9, d["multiplicative gap"]
        assert d["additive gap"] < 1e-9, d["additive gap"]
        done += 1
    assert done > 40, f"only {done} usable draws"


def test_the_decomposition_shares_sum_to_one_hundred():
    d = io.sam_multipliers(SAM["T"], SAM["names"], SAM["endogenous"],
                           blocks=SAM["blocks"])["decomposition"]
    assert float(d["shares"].sum()) == pytest.approx(100.0, abs=1e-9)
    assert set(d["shares"].index) == {"own (identity)", "transfer", "open loop", "closed loop"}


def test_the_closed_loop_dominates_on_a_sam_with_a_full_circuit():
    """Production pays factors, factors pay households, households buy production. That circuit
    is what a SAM adds to an input-output table, and on a SAM that has it the closed loop should
    be the largest of the three effects — the usual empirical finding."""
    d = io.sam_multipliers(SAM["T"], SAM["names"], SAM["endogenous"],
                           blocks=SAM["blocks"])["decomposition"]
    sh = d["shares"]
    assert float(sh["closed loop"]) > float(sh["open loop"]) > float(sh["transfer"]), sh


def test_a_decomposition_needs_a_partition_and_says_so():
    with pytest.raises(ValueError, match="partition the endogenous accounts"):
        io.sam_multipliers(SAM["T"], SAM["names"], SAM["endogenous"],
                           blocks=[["crops"], ["livestock"]])
    with pytest.raises(ValueError, match="at least two blocks"):
        io.sam_multipliers(SAM["T"], SAM["names"], ["crops", "livestock"],
                           blocks=[["crops", "livestock"]])
    with pytest.raises(ValueError, match="in a block but is not endogenous"):
        io.sam_multipliers(SAM["T"], SAM["names"], ["crops", "livestock", "processing"],
                           blocks=[["crops"], ["households"]])


def test_an_unproductive_endogenous_block_is_refused_with_the_likely_cause():
    T = np.array([[90.0, 90.0], [90.0, 90.0]])
    with pytest.raises(ValueError, match="not productive"):
        io.sam_multipliers(T, endogenous=[0, 1])


# ==========================================================
# structural path analysis
# ==========================================================
def test_the_path_influences_sum_to_the_multiplier_exactly():
    """Coates' gain formula. This is the whole justification for path analysis: the paths account
    for all of the multiplier, so a chain's share is a share of the real total."""
    rng = np.random.default_rng(37)
    worst = 0.0
    pairs = 0
    for n in (2, 3, 4, 5, 6):
        for _ in range(25):
            A = rng.uniform(0.0, 0.9 / n, (n, n))
            A[rng.random((n, n)) < 0.3] = 0.0
            if not io.viable(A)["productive"]:
                continue
            L = io.leontief(A)["L"]
            for i in range(n):
                for j in range(n):
                    r = io.paths(A, j, i)
                    worst = max(worst, r["gap"])
                    if r["paths"]:
                        assert r["accounted"] == pytest.approx(float(L[i, j]), abs=1e-10)
                    pairs += 1
    assert pairs > 1500, pairs
    assert worst < 1e-9, f"worst disagreement {worst:.3e}"


def test_a_path_influence_is_its_arcs_times_its_multiplier():
    A = np.array([[0.15, 0.25, 0.05], [0.20, 0.05, 0.30], [0.10, 0.18, 0.08]])
    r = io.paths(A, 0, 2, names=["a", "b", "c"])
    t = r["all"]
    assert np.allclose(t["total influence"], t["direct influence"] * t["path multiplier"],
                       rtol=1e-12)
    assert float(t["share %"].sum()) == pytest.approx(100.0, abs=1e-9)
    assert 1 <= r["paths for 80%"] <= r["paths"]


def test_the_direct_arc_appears_as_the_shortest_path():
    A = np.array([[0.15, 0.25, 0.05], [0.20, 0.05, 0.30], [0.10, 0.18, 0.08]])
    r = io.paths(A, 0, 1, names=["a", "b", "c"])
    one = r["all"][r["all"]["length"] == 1]
    assert len(one) == 1
    assert float(one["direct influence"].iloc[0]) == pytest.approx(A[1, 0], rel=1e-14)


def test_the_diagonal_counts_the_identity_and_every_circuit():
    """L[j, j] exceeds one by exactly the influence that leaves j and comes back."""
    A = np.array([[0.15, 0.25], [0.20, 0.05]])
    L = io.leontief(A)["L"]
    for j in (0, 1):
        r = io.paths(A, j, j, names=["a", "b"])
        assert r["accounted"] == pytest.approx(float(L[j, j]), abs=1e-12)
        assert float(L[j, j]) > 1.0


def test_truncating_the_path_length_accounts_for_less_and_says_so():
    A = np.array([[0.15, 0.25, 0.05], [0.20, 0.05, 0.30], [0.10, 0.18, 0.08]])
    full = io.paths(A, 0, 2)
    short = io.paths(A, 0, 2, max_length=1)
    assert short["paths"] < full["paths"]
    assert short["accounted"] < full["accounted"]
    assert short["gap"] > 1e-6, "a truncated enumeration must not claim to be complete"


def test_a_missing_path_is_reported_as_a_zero_in_the_inverse():
    A = np.array([[0.2, 0.0], [0.0, 0.3]])        # no arc between them
    r = io.paths(A, 0, 1, names=["a", "b"])
    assert r["paths"] == 0
    assert abs(r["total"]) < 1e-15
    assert any("No path" in n for n in r["note"])


def test_path_enumeration_is_refused_where_it_is_not_tractable():
    A = np.eye(12) * 0.1
    with pytest.raises(ValueError, match="not tractable"):
        io.paths(A, 0, 1)


def test_paths_accept_names_or_indices():
    A = np.array([[0.15, 0.25], [0.20, 0.05]])
    a = io.paths(A, "x", "y", names=["x", "y"])
    b = io.paths(A, 0, 1, names=["x", "y"])
    assert a["accounted"] == pytest.approx(b["accounted"], rel=1e-15)
    with pytest.raises(ValueError, match="names for a"):
        io.paths(A, 0, 1, names=["only one"])


# ==========================================================
# RAS
# ==========================================================
def test_ras_either_hits_its_targets_or_refuses_them():
    """RAS does not always have a solution: a zero pattern can make the targets unreachable, and
    then the iteration diverges rather than converging slowly. This test first failed on such a
    draw, after 5,000 wasted iterations and with the scaling factors overflowed to infinity —
    which is how the pre-check and the refusal came to be written. The result is now one of two
    things and never a third: targets met, or a refusal naming the row or column at fault."""
    rng = np.random.default_rng(41)
    met = refused = 0
    for _ in range(120):
        n = int(rng.integers(3, 8))
        M = rng.uniform(1.0, 100.0, (n, n))
        M[rng.random((n, n)) < 0.25] = 0.0
        if np.any(M.sum(axis=1) <= 0) or np.any(M.sum(axis=0) <= 0):
            continue
        u = M.sum(axis=1) * rng.uniform(0.7, 1.4, n)
        v = M.sum(axis=0) * rng.uniform(0.7, 1.4, n)
        v = v * (u.sum() / v.sum())              # make the totals consistent
        try:
            r = io.ras(M, u, v)
        except ValueError as e:
            assert "cannot be reached" in str(e) or "did not converge" in str(e) \
                or "diverged" in str(e), str(e)
            assert "row " in str(e) or "column " in str(e) or "discrepancy" in str(e)
            refused += 1
            continue
        assert r["row error"] < 1e-8, r["row error"]
        assert r["column error"] < 1e-8
        assert r["zeros preserved"]
        assert np.all(np.isfinite(r["row multipliers"]))
        assert np.all(np.isfinite(r["column multipliers"]))
        met += 1
    assert met > 80, f"only {met} draws were solvable"
    assert refused > 0, ("no draw was refused, so this test does not exercise the refusal that "
                         "it exists to pin")


def test_unreachable_targets_are_diagnosed_before_any_iteration():
    """The degenerate pattern that first exposed this: rows 0 and 1 can only sell into column 1,
    so column 0 and column 2 can only be fed by row 2, and a target above what row 2 can reach
    has no solution at all."""
    M = np.array([[0.0, 50.0, 0.0], [0.0, 60.0, 0.0], [40.0, 0.0, 70.0]])
    u = np.array([50.0, 60.0, 149.3])
    v = np.array([40.0, 187.41, 31.89])
    v = v * (u.sum() / v.sum())
    with pytest.raises(ValueError, match="cannot be reached through this zero pattern"):
        io.ras(M, u, v)


def test_ras_leaves_a_matrix_that_already_meets_its_targets_alone():
    M = np.array([[4.0, 6.0], [3.0, 7.0]])
    r = io.ras(M, M.sum(axis=1), M.sum(axis=0))
    assert r["largest move"] < 1e-9
    assert r["iterations"] == 1


def test_inconsistent_targets_are_refused_rather_than_split():
    M = np.array([[4.0, 6.0], [3.0, 7.0]])
    with pytest.raises(ValueError, match="inconsistency in the data"):
        io.ras(M, [10.0, 10.0], [5.0, 5.0])


def test_ras_refuses_a_target_it_cannot_reach_through_zeros():
    M = np.array([[1.0, 1.0], [0.0, 0.0]])
    with pytest.raises(ValueError, match="entirely zero but has a target"):
        io.ras(M, [1.0, 1.0], [1.0, 1.0])
    with pytest.raises(ValueError, match="non-negative"):
        io.ras([[1.0, -1.0], [1.0, 1.0]], [1.0, 1.0], [1.0, 1.0])
    with pytest.raises(ValueError, match="row targets and"):
        io.ras(M, [1.0], [1.0, 1.0])


def test_balancing_splits_the_adjustment_between_both_sides():
    r = io.balance_sam(SAM_RAW["T"], SAM_RAW["names"])
    assert r["imbalance before"] > 100.0
    assert r["imbalance after"] < 1e-9
    assert r["zeros preserved"]
    assert any("midpoint" in n for n in r["note"])
    # the midpoint target means neither receipts nor outlays is treated as correct
    T = np.asarray(SAM_RAW["T"], dtype=float)
    mid = 0.5 * (T.sum(axis=1) + T.sum(axis=0))
    assert np.allclose(r["raw"].sum(axis=1), mid, atol=1e-8)


def test_ras_says_that_its_coefficients_are_assumptions():
    r = io.balance_sam(SAM_RAW["T"], SAM_RAW["names"])
    assert any("assumption rather than an observation" in n for n in r["note"])


# ==========================================================
# structural decomposition over time
# ==========================================================
def test_both_polar_decompositions_and_their_average_are_exact():
    rng = np.random.default_rng(43)
    worst = 0.0
    for _ in range(120):
        Z0, f0, x0 = _random_table(rng)
        n = len(f0)
        Z1 = Z0 * rng.uniform(0.8, 1.25, (n, n))
        f1 = f0 * rng.uniform(0.8, 1.3, n)
        r = io.decompose(Z0, f0, Z1, f1)
        worst = max(worst, max(r["gap A"], r["gap B"], r["gap average"]))
    assert worst < 1e-8, f"an identity failed by {worst:.3e}"


def test_the_two_forms_disagree_and_the_spread_is_reported():
    """They are both exact, so the disagreement is the interaction term — which belongs to
    neither effect and has to be charged to one. That spread is the method's precision."""
    Z0, f0 = AG["Z"], AG["final"]
    Z1, f1 = Z0 * 1.08, f0 * 1.15
    r = io.decompose(Z0, f0, Z1, f1, names=AG["names"])
    assert r["spread"] > 0.0
    assert np.allclose(r["table"]["spread between forms"],
                       np.abs(r["polar A"][0] - r["polar B"][0]))
    assert any("precision of this method" in n for n in r["note"])


def test_with_no_change_there_is_nothing_to_decompose():
    Z, f = AG["Z"], AG["final"]
    r = io.decompose(Z, f, Z.copy(), f.copy(), names=AG["names"])
    assert np.allclose(r["technology"], 0.0, atol=1e-9)
    assert np.allclose(r["demand"], 0.0, atol=1e-9)
    assert r["spread"] < 1e-9


def test_a_pure_demand_change_is_attributed_entirely_to_demand():
    Z, f = AG["Z"], AG["final"]
    x = Z.sum(axis=1) + f
    scale = 1.2
    # scaling output and flows together leaves every coefficient unchanged, so the technology
    # effect must be exactly zero however the interaction is charged
    r = io.decompose(Z, f, Z * scale, f * scale, names=AG["names"])
    assert np.allclose(r["technology"], 0.0, atol=1e-9), r["technology"]
    assert np.allclose(r["demand"], (scale - 1.0) * x, rtol=1e-9)
    assert r["spread"] < 1e-9


def test_decompose_needs_two_tables_of_the_same_size():
    with pytest.raises(ValueError):
        io.decompose(AG["Z"], AG["final"], MB_Z, MB_F)


def test_the_demonstrations_are_labelled_as_constructed():
    for kind in ("agriculture", "miller_blair"):
        d = io.demo(kind)
        assert "note" in d and d["note"]
    assert any("not a national account" in n for n in io.demo("agriculture")["note"])
    assert any("published" in n for n in io.demo("miller_blair")["note"])
    assert any("not a national account" in n for n in io.demo_sam()["note"])
    with pytest.raises(ValueError, match="unknown demonstration"):
        io.demo("mrio")


# ==========================================================
# the reporters
# ==========================================================
_KW = dict(sectors=4, rho=0.538, rounds=4, gap=3.3e-16, row_gap=0.0, col_gap=0.0,
           largest_mult=2.1, wrong_gap=812.4, max_output=2.0936, min_output=1.4712,
           best="field crops", sim_gap=6.7e-16, type2_min=1.42, type2_max=1.71,
           has_type2=True, income=0.44, employment=0.016, key=2, backward_only=1,
           forward_only=0, weak=1, changed="livestock", n_changed=1, mean_gap=2.2e-16,
           worst_extract="food processing", extract_loss=2410.5, extract_pct=41.2,
           halves_gap=186.3, unit="tCO₂e", total_direct=3182.4, total_embodied=3182.4,
           worst="livestock", worst_gap=915.2, has_groups=True, group_total_gap=4.5e-13,
           worst_group="livestock", worst_group_gap=-715.3, importer=False, regions=2,
           interregional=0.18, feedback_mean=6.4, accounts=8, endogenous=7, exogenous=1,
           imbalance=9.1e-13, balanced=True, mult_gap=8.9e-16, add_gap=6.7e-16,
           closed=59.94, open_loop=23.66, transfer=5.12, largest=8.1249,
           largest_account="processing", source="crops", target="households", n_paths=16,
           total=1.6198, accounted=1.6198, top_path="crops → households",
           top_share=43.2, paths80=3, max_mult=1.0842, iterations=181, row_err=4.5e-13,
           col_err=9.1e-13, zeros=True, moved=108.5, before=500.0, after=9.1e-13,
           tech=-63.49, dem=253.49, tech_share=-33.4, gap_a=1.3e-13, gap_b=1.4e-13,
           gap_avg=1.4e-13, spread=14.2891)
TOPICS = ["leontief", "multipliers", "linkages", "footprint", "sam", "paths", "balance",
          "decompose"]
# `None` is matched case-sensitively: a case-insensitive match finds "none" inside words like
# "nonetheless", which is how the v2.2 version of this test first failed on correct prose.
_LEAK = __import__("re").compile(r"(?i:\bnan\b)|\bNone\b|\{|\}|%s")


@pytest.mark.parametrize("topic", TOPICS)
@pytest.mark.parametrize("lang", ["en", "ar"])
def test_every_methodology_paragraph_is_written_and_cited(topic, lang):
    txt, refs = ior.methodology(topic, lang, **_KW)
    assert isinstance(txt, str), f"{topic}/{lang} returned {type(txt).__name__}, not a string"
    assert len(txt) > 600, f"{topic}/{lang} is too short at {len(txt)}"
    assert refs and set(refs) <= set(ior.REFS.values())
    m = _LEAK.search(txt)
    assert not m, f"{topic}/{lang} leaked {txt[max(0, m.start() - 60):m.end() + 20]!r}"


def test_a_methodology_call_with_nothing_supplied_still_returns_prose():
    """Every placeholder must degrade to a dash rather than to the word nan, because the
    paragraph reaches the reader's page either way."""
    for topic in TOPICS:
        for lang in ("en", "ar"):
            txt, refs = ior.methodology(topic, lang)
            assert isinstance(txt, str) and len(txt) > 400
            assert not __import__("re").search(r"(?i)\bnan\b", txt), topic


def test_counts_are_formatted_as_counts_and_not_to_six_decimals():
    txt, _ = ior.methodology("leontief", "en", **_KW)
    assert "4 sectors" in txt and "4.000000" not in txt
    txt, _ = ior.methodology("sam", "en", **_KW)
    assert "7 of 8 accounts" in txt


def test_the_linkage_paragraph_names_the_sectors_the_wrong_measure_moves():
    txt, _ = ior.methodology("linkages", "en", **_KW)
    assert "livestock" in txt
    txt, _ = ior.methodology("linkages", "en", **{**_KW, "n_changed": 0, "changed": ""})
    assert "happen to agree" in txt


def test_the_multiplier_paragraph_changes_when_type_two_is_absent():
    a, _ = ior.methodology("multipliers", "en", **_KW)
    b, _ = ior.methodology("multipliers", "en", **{**_KW, "has_type2": False})
    assert "arithmetic, not evidence" in a
    assert "Only Type I" in b and "arithmetic, not evidence" not in b


def test_the_footprint_paragraph_states_the_accounting_point():
    txt, _ = ior.methodology("footprint", "en", **_KW)
    assert "without any emissions falling anywhere" in txt
    assert "exporter" in txt, "importer=False must be reported as exporter"


@pytest.mark.parametrize("topic", TOPICS)
def test_code_comes_in_all_three_languages(topic):
    c = ior.code(topic)
    assert set(c) == {"Python", "R", "Stata"}
    assert all(len(v) > 200 for v in c.values())


@pytest.mark.parametrize("topic", TOPICS)
def test_the_python_code_offered_to_the_reader_actually_runs(topic):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        exec(compile(ior.code(topic)["Python"], f"<{topic}>", "exec"), {})


def test_an_unknown_topic_is_an_error():
    with pytest.raises(KeyError):
        ior.methodology("gravity", "en")


# ==========================================================
# the wing renders — strict rule
# ==========================================================
@pytest.mark.parametrize("lang", ["en", "ar"])
@pytest.mark.parametrize("mode", [True, False])
def test_the_wing_renders_in_both_languages_and_both_modes(lang, mode):
    assert_renders(lang, label=f"iotable/{mode}", nav="iotable", io_expert=mode)


@pytest.mark.parametrize("kind", ["agriculture", "miller_blair"])
def test_both_demonstration_tables_render(kind):
    assert_renders(nav="iotable", io_t_kind=kind)


def test_the_wing_renders_without_type_two_multipliers():
    assert_renders(nav="iotable", io_m_t2=False)


@pytest.mark.parametrize("which", ["emissions", "water"])
def test_both_intensities_render(which):
    assert_renders(nav="iotable", io_f_which=which)


@pytest.mark.parametrize("R,share", [(2, 0.0), (2, 0.45), (3, 0.2)])
def test_every_multi_regional_configuration_renders(R, share):
    assert_renders(nav="iotable", io_r_R=R, io_r_share=share)


@pytest.mark.parametrize("endo", [["crops"], ["crops", "households"], []])
def test_the_sam_renders_for_any_endogenous_split_including_none(endo):
    assert_renders(nav="iotable", io_s_endo=endo)


def test_the_sam_renders_without_the_decomposition():
    assert_renders(nav="iotable", io_s_bl=False)


@pytest.mark.parametrize("src", ["io", "sam"])
def test_path_analysis_renders_on_both_matrices(src):
    assert_renders(nav="iotable", io_p_src=src)


@pytest.mark.parametrize("length", [1, 2, 4])
def test_every_path_truncation_renders(length):
    assert_renders(nav="iotable", io_p_len=length)


def test_a_path_from_an_account_to_itself_renders():
    assert_renders(nav="iotable", io_p_j="field crops", io_p_i="field crops")


@pytest.mark.parametrize("tech,dem", [(-0.30, 0.40), (0.30, -0.30), (0.0, 0.0)])
def test_every_decomposition_configuration_renders(tech, dem):
    assert_renders(nav="iotable", io_d_tech=tech, io_d_dem=dem)


def test_the_decomposition_renders_with_no_skew():
    assert_renders(nav="iotable", io_d_skew=0.0)
