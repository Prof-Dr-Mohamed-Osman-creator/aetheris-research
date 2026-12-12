"""v2.0.4 — data envelopment analysis, productivity and efficiency determinants.

The validation strategy is the same one the rest of the platform uses: nothing is checked against
itself. Where a closed form exists it is used; where a second implementation already lives in the
repository it is compared against; where neither applies, a case with a known answer is constructed
so the engine has something it can fail. The duality between the envelopment and multiplier forms
does the heavy lifting throughout, because the two are different linear programmes that must reach
the same optimum, so their agreement tests the formulation rather than one implementation of it.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

from analytics import dea as de
from analytics import dea_report as dear
from analytics import production as pr
from data import samples as smp

RNG = np.random.default_rng(20_261_210)


def _rand(n=12, m=2, s=2, rng=RNG):
    return de.Dea(rng.uniform(1, 40, (n, m)), rng.uniform(1, 40, (n, s)))


def _frame(n=12, m=2, s=2, rng=RNG):
    X, Y = rng.uniform(1, 40, (n, m)), rng.uniform(1, 40, (n, s))
    cols = [f"x{j + 1}" for j in range(m)] + [f"y{k + 1}" for k in range(s)]
    df = pd.DataFrame(np.c_[X, Y], columns=cols)
    df.insert(0, "unit", [f"U{i + 1}" for i in range(n)])
    return df, cols[:m], cols[m:]


# ==========================================================================  the data guard
def test_the_input_guard_refuses_what_dea_cannot_handle():
    with pytest.raises(ValueError, match="rows of inputs"):
        de.Dea([[1, 2], [3, 4]], [[1], [2], [3]])
    with pytest.raises(ValueError, match="at least two"):
        de.Dea([[1, 2]], [[3]])
    with pytest.raises(ValueError, match="non-negative"):
        de.Dea([[1, -2], [3, 4]], [[1], [2]])
    with pytest.raises(ValueError, match="finite"):
        de.Dea([[1, np.nan], [3, 4]], [[1], [2]])
    with pytest.raises(ValueError, match="zero for every unit"):
        de.Dea([[1, 0], [3, 0]], [[1], [2]])
    with pytest.raises(ValueError, match="names"):
        de.Dea([[1, 2], [3, 4]], [[1], [2]], names=["only one"])


def test_the_discrimination_rule_is_reported_rather_than_assumed():
    d = de.Dea(RNG.uniform(1, 10, (6, 3)), RNG.uniform(1, 10, (6, 3)))
    assert not d.discrimination["enough"], "6 units for 6 variables cannot discriminate"
    big = de.Dea(RNG.uniform(1, 10, (40, 2)), RNG.uniform(1, 10, (40, 1)))
    assert big.discrimination["enough"]


# ==========================================================================  the radial model
def test_one_input_one_output_matches_the_closed_form():
    """With a single input and output the CRS score is an exact ratio of ratios."""
    X = np.array([[2.0], [3.0], [6.0], [9.0], [5.0]])
    Y = np.array([[1.0], [3.0], [5.0], [8.0], [4.0]])
    d = de.Dea(X, Y)
    ratio = Y[:, 0] / X[:, 0]
    assert de.radial(d, "crs", "input")["score"] == pytest.approx(ratio / ratio.max(), abs=1e-9)
    # and under CRS the two orientations must coincide, which is a theorem rather than a tolerance
    assert de.radial(d, "crs", "output")["score"] == pytest.approx(
        de.radial(d, "crs", "input")["score"], abs=1e-9)


def test_against_the_implementation_already_in_the_repository():
    worst = {"crs": 0.0, "vrs": 0.0, "nirs": 0.0}
    for _ in range(80):
        n, m, s = int(RNG.integers(6, 22)), int(RNG.integers(1, 4)), int(RNG.integers(1, 4))
        X, Y = RNG.uniform(1, 50, (n, m)), RNG.uniform(1, 50, (n, s))
        d = de.Dea(X, Y)
        for rts in worst:
            for orient in ("input", "output"):
                mine = de.radial(d, rts, orient)["score"]
                theirs = pr.dea(X, Y, rts, orient)
                worst[rts] = max(worst[rts], float(np.nanmax(np.abs(mine - theirs))))
    for rts, gap in worst.items():
        assert gap < 1e-9, f"{rts}: diverged from production.dea by {gap:.2e}"


def test_strong_duality_between_the_envelopment_and_multiplier_forms():
    """Two different linear programmes; equal optima is the theorem that checks both."""
    worst = 0.0
    for _ in range(60):
        d = _rand(int(RNG.integers(6, 20)), int(RNG.integers(1, 4)), int(RNG.integers(1, 4)))
        for rts in ("crs", "vrs"):
            for orient in ("input", "output"):
                worst = max(worst, float(np.nanmax(np.abs(
                    de.radial(d, rts, orient)["score"] - de.multiplier(d, rts, orient)["score"]))))
    assert worst < 1e-8, f"the duality gap reached {worst:.2e}"


def test_the_nested_technologies_order_the_scores():
    """CRS ⊆ NIRS ⊆ VRS as sets, so the scores must come in that order for every unit."""
    for _ in range(80):
        d = _rand(int(RNG.integers(5, 18)), int(RNG.integers(1, 4)), int(RNG.integers(1, 3)))
        c = de.radial(d, "crs", "input")["score"]
        ni = de.radial(d, "nirs", "input")["score"]
        v = de.radial(d, "vrs", "input")["score"]
        assert (c <= ni + 1e-7).all() and (ni <= v + 1e-7).all()
        assert (c > 0).all() and (c <= 1 + 1e-7).all()
        assert v.max() > 1 - 1e-7, "at least one unit must define the frontier"


def test_the_solution_is_feasible_and_the_peers_make_sense():
    for _ in range(60):
        d = _rand(int(RNG.integers(6, 16)), 2, 2)
        r = de.radial(d, "vrs", "input")
        lam, th = r["lambda"], r["theta"]
        assert np.allclose(lam.sum(axis=1), 1.0, atol=1e-6), "VRS lambdas must sum to 1"
        assert (lam >= -1e-9).all()
        for i in range(d.n):
            # the reference point must dominate: no more input, no less output
            assert (lam[i] @ d.X <= th[i] * d.X[i] + 1e-6).all()
            assert (lam[i] @ d.Y >= d.Y[i] - 1e-6).all()
            if r["score"][i] > 1 - 1e-6:
                assert lam[i, i] > 1 - 1e-6, "an efficient unit is its own only peer"


def test_the_second_phase_separates_weak_from_strong_efficiency():
    """A unit on the vertical part of the frontier scores 1 and is still wasting an input."""
    # A and C define the frontier; D has A's first input and more of the second, same output
    X = np.array([[1.0, 4.0], [2.0, 2.0], [4.0, 1.0], [1.0, 6.0]])
    Y = np.ones((4, 1))
    d = de.Dea(X, Y, ["A", "B", "C", "D"])
    r = de.radial(d, "vrs", "input")
    assert r["score"][3] == pytest.approx(1.0, abs=1e-7), "D cannot be contracted proportionally"
    assert r["input slack"][3, 1] == pytest.approx(2.0, abs=1e-6), "but it wastes 2 of input 2"
    df = pd.DataFrame({"u": list("ABCD"), "x1": X[:, 0], "x2": X[:, 1], "y": Y[:, 0]})
    e = de.efficiency(df, ["x1", "x2"], ["y"], unit="u", rts="vrs")
    assert bool(e["table"].loc[3, "weakly efficient only"])
    assert not bool(e["table"].loc[3, "efficient"])
    assert any("weakly" in n for n in e["note"])


def test_targets_land_on_the_frontier():
    df, ins, outs = _frame(14, 2, 2)
    e = de.efficiency(df, ins, outs, unit="unit", rts="vrs")
    tg = e["targets"]
    Xt = tg[[f"{c}: target" for c in ins]].to_numpy(float)
    Yt = tg[[f"{c}: target" for c in outs]].to_numpy(float)
    d2 = de.Dea(Xt, Yt)
    # every target must itself be efficient against the original technology
    sc = de.radial(d2, "vrs", "input", ref=e["data"])["score"]
    assert (sc > 1 - 1e-6).all(), f"a target was not on the frontier: {sc.min():.6f}"


# ==========================================================================  scale
def test_scale_efficiency_factorises_exactly():
    for _ in range(50):
        df, ins, outs = _frame(int(RNG.integers(8, 20)), 2, 1)
        t = de.scale(df, ins, outs, unit="unit")["table"]
        assert t["technical efficiency (CRS)"].to_numpy() == pytest.approx(
            (t["pure technical efficiency (VRS)"] * t["scale efficiency"]).to_numpy(), abs=1e-9)
        assert (t["scale efficiency"] <= 1 + 1e-7).all()
        assert set(t["returns to scale"]) <= {"constant (at the best scale)",
                                              "increasing (too small)", "decreasing (too large)"}


def test_a_genuinely_constant_returns_technology_puts_everyone_at_the_best_scale():
    x = np.linspace(2, 40, 15)
    df = pd.DataFrame({"unit": [f"U{i}" for i in range(15)], "x": x, "y": 3.0 * x})
    t = de.scale(df, ["x"], ["y"], unit="unit")["table"]
    assert (t["scale efficiency"] > 1 - 1e-7).all()
    assert (t["returns to scale"] == "constant (at the best scale)").all()


# ==========================================================================  slacks-based
def test_sbm_is_bounded_by_the_radial_score_and_is_units_invariant():
    for _ in range(40):
        df, ins, outs = _frame(int(RNG.integers(6, 16)), 2, 2)
        r = de.sbm(df, ins, outs, unit="unit", rts="vrs")
        rho = r["rho"]
        rad = r["table"]["radial efficiency"].to_numpy(float)
        assert (rho <= rad + 1e-6).all()
        assert ((rho > 0) & (rho <= 1 + 1e-6)).all()
        eff = rho > 1 - 1e-6
        slack = r["input excess"].sum(axis=1) + r["output shortfall"].sum(axis=1)
        assert (slack[eff] < 1e-5).all(), "an SBM-efficient unit cannot carry slack"
    df, ins, outs = _frame(12, 2, 2)
    a = de.sbm(df, ins, outs, unit="unit")["rho"]
    scaled = df.assign(**{ins[0]: df[ins[0]] * 1000.0})
    b = de.sbm(scaled, ins, outs, unit="unit")["rho"]
    assert a == pytest.approx(b, abs=1e-10), "SBM must not depend on the units of measurement"


# ==========================================================================  ranking
def test_super_efficiency_only_moves_the_efficient_units():
    df, ins, outs = _frame(14, 2, 1)
    s = de.super_efficiency(df, ins, outs, unit="unit", rts="crs")
    t = s["table"]
    front = t["on the frontier"].to_numpy(bool)
    assert (t.loc[front, "super-efficiency"] >= 1 - 1e-6).all()
    assert t.loc[~front, "super-efficiency"].to_numpy() == pytest.approx(
        t.loc[~front, "efficiency"].to_numpy(), abs=1e-12)


def test_cross_efficiency_never_exceeds_self_appraisal():
    for mode in ("benevolent", "aggressive"):
        df, ins, outs = _frame(12, 2, 2)
        c = de.cross_efficiency(df, ins, outs, unit="unit", mode=mode)
        t = c["table"]
        assert (c["cross"] <= t["self-appraisal"].to_numpy() + 1e-6).all()
        assert np.diag(c["matrix"].to_numpy(float)) == pytest.approx(
            t["self-appraisal"].to_numpy(), abs=1e-6)


def test_the_two_secondary_goals_bracket_the_average_but_can_reverse_a_single_unit():
    """The secondary objective maximises the SUM of the others' scores, not each one.

    So the mean must be higher under the benevolent goal, while an individual unit can come out
    the other way round — which is exactly why both have to be run before a ranking is reported,
    and why the engine says so rather than presenting one of them as the answer.
    """
    reversals = 0
    for _ in range(12):
        df, ins, outs = _frame(14, 2, 2)
        ben = de.cross_efficiency(df, ins, outs, unit="unit", mode="benevolent")["cross"]
        agg = de.cross_efficiency(df, ins, outs, unit="unit", mode="aggressive")["cross"]
        assert float(np.nanmean(ben)) >= float(np.nanmean(agg)) - 1e-9
        reversals += int((ben < agg - 1e-6).sum())
    assert reversals > 0, ("no single unit reversed in 12 samples — if that holds generally the "
                           "warning about running both goals is overstated and should be reworded")


# ==========================================================================  undesirable outputs
def test_the_directional_model_is_non_negative_and_weakly_disposable():
    df, ins, outs = _frame(14, 2, 1)
    df["bad"] = RNG.uniform(1, 20, len(df))
    d = de.directional(df, ins, outs, ["bad"], unit="unit", rts="vrs")
    assert (d["beta"] >= -1e-7).all()
    assert (d["table"]["efficiency 1/(1+β)"] <= 1 + 1e-9).all()
    assert int((d["beta"] < 1e-6).sum()) >= 1, "someone must be on the environmental frontier"


# ==========================================================================  economic efficiency
def test_cost_efficiency_factorises_and_never_exceeds_technical_efficiency():
    for _ in range(40):
        df, ins, outs = _frame(int(RNG.integers(8, 18)), 2, 2)
        for j, c in enumerate(ins):
            df[f"w{j + 1}"] = RNG.uniform(1, 6, len(df))
        e = de.economic(df, ins, outs, input_prices=[f"w{j + 1}" for j in range(len(ins))],
                        unit="unit", rts="vrs")
        t = e["cost"]
        ce, te, ae = (t["cost efficiency"].to_numpy(), t["technical efficiency"].to_numpy(),
                      t["allocative efficiency"].to_numpy())
        assert ce == pytest.approx(te * ae, abs=1e-12)
        assert (ce <= te + 1e-7).all()
        assert ((ce > 0) & (ce <= 1 + 1e-7)).all()
        assert (t["minimum cost"] <= t["actual cost"] + 1e-7).all()


def test_revenue_efficiency_is_the_mirror_image():
    df, ins, outs = _frame(14, 2, 2)
    for k, c in enumerate(outs):
        df[f"p{k + 1}"] = RNG.uniform(1, 6, len(df))
    e = de.economic(df, ins, outs, output_prices=[f"p{k + 1}" for k in range(len(outs))],
                    unit="unit", rts="vrs")
    t = e["revenue"]
    assert (t["maximum revenue"] >= t["actual revenue"] - 1e-7).all()
    assert t["revenue efficiency"].between(0, 1 + 1e-7).all()


def test_economic_efficiency_refuses_bad_prices():
    df, ins, outs = _frame(10, 2, 1)
    with pytest.raises(ValueError, match="input prices"):
        de.economic(df, ins, outs, unit="unit")
    df["w1"] = 1.0
    with pytest.raises(ValueError, match="one price per input"):
        de.economic(df, ins, outs, input_prices=["w1"], unit="unit")
    df["w2"] = -1.0
    with pytest.raises(ValueError, match="negative"):
        de.economic(df, ins, outs, input_prices=["w1", "w2"], unit="unit")


# ==========================================================================  productivity
def test_malmquist_matches_the_implementation_already_in_the_repository():
    rows = []
    for t in range(4):
        for i in range(10):
            rows.append({"farm": f"F{i + 1}", "year": 2020 + t,
                         "x1": RNG.uniform(5, 30), "x2": RNG.uniform(5, 30),
                         "y1": RNG.uniform(5, 30) * (1 + 0.03 * t)})
    p = pd.DataFrame(rows)
    mine = de.malmquist(p, "farm", "year", ["x1", "x2"], ["y1"])["table"]
    theirs = pr.malmquist(p, "farm", "year", ["x1", "x2"], ["y1"])
    g = mine.merge(theirs, on=["farm", "from", "to"])
    for a, b in [("Malmquist (TFP change)", "Malmquist"),
                 ("efficiency change (catching up)", "Efficiency change"),
                 ("technical change (frontier shift)", "Technical change")]:
        assert g[a].to_numpy() == pytest.approx(g[b].to_numpy(), abs=1e-10), a


def test_a_known_frontier_shift_is_recovered_exactly():
    """Every unit multiplies its output by 1.10 with inputs unchanged: TC = 1.10, EC = 1 exactly.

    This is the decisive test. The repository's other implementation shares the formula, so
    agreeing with it rules out an arithmetic slip but not a wrong convention; a constructed case
    with a known answer rules out the convention too — and it was a flipped distance-function
    convention that this caught.
    """
    rows = []
    base = {f"F{i + 1}": (RNG.uniform(5, 20), RNG.uniform(5, 20), RNG.uniform(5, 20))
            for i in range(8)}
    for t in (1, 2):
        for u, (x1, x2, y) in base.items():
            rows.append({"farm": u, "year": t, "x1": x1, "x2": x2,
                         "y1": y * (1.10 if t == 2 else 1.0)})
    t = de.malmquist(pd.DataFrame(rows), "farm", "year", ["x1", "x2"], ["y1"])["table"]
    assert t["technical change (frontier shift)"].to_numpy() == pytest.approx(1.10, abs=1e-9)
    assert t["efficiency change (catching up)"].to_numpy() == pytest.approx(1.0, abs=1e-9)
    assert t["Malmquist (TFP change)"].to_numpy() == pytest.approx(1.10, abs=1e-9)


def test_a_known_catching_up_with_a_fixed_frontier_is_recovered_too():
    """The frontier stands still and one laggard halves its gap: EC > 1 for it, TC = 1 for all."""
    rows = []
    for t in (1, 2):
        rows.append({"u": "best", "t": t, "x": 10.0, "y": 20.0})
        rows.append({"u": "mid", "t": t, "x": 10.0, "y": 16.0})
        rows.append({"u": "lag", "t": t, "x": 10.0, "y": 10.0 if t == 1 else 15.0})
    m = de.malmquist(pd.DataFrame(rows), "u", "t", ["x"], ["y"])["table"].set_index("u")
    assert m.loc["best", "technical change (frontier shift)"] == pytest.approx(1.0, abs=1e-9)
    assert m.loc["best", "efficiency change (catching up)"] == pytest.approx(1.0, abs=1e-9)
    assert m.loc["lag", "efficiency change (catching up)"] == pytest.approx(1.5, abs=1e-9)
    assert m.loc["lag", "Malmquist (TFP change)"] == pytest.approx(1.5, abs=1e-9)


def test_the_decomposition_multiplies_back_and_is_averaged_geometrically():
    p = smp.dea_panel_demo()
    m = de.malmquist(p, "farm", "season", ["area (feddan)", "water (000 m3)", "fertiliser (t)"],
                     ["crop output (t)"])
    t = m["table"]
    assert t["Malmquist (TFP change)"].to_numpy() == pytest.approx(
        (t["efficiency change (catching up)"] * t["technical change (frontier shift)"]).to_numpy(),
        abs=1e-12)
    assert t["efficiency change (catching up)"].to_numpy() == pytest.approx(
        (t["pure efficiency change"] * t["scale change"]).to_numpy(), abs=1e-9)
    geo = float(np.exp(np.mean(np.log(t["Malmquist (TFP change)"].to_numpy(float)))))
    assert m["mean"] == pytest.approx(geo, abs=1e-12)
    assert m["mean"] != pytest.approx(float(t["Malmquist (TFP change)"].mean()), abs=1e-12), \
        "the geometric and arithmetic means must differ, or the test proves nothing"
    assert any("dropped" in n or "missing" in n for n in m["note"]), \
        "the demo panel is unbalanced on purpose and the note must say so"


def test_malmquist_refuses_a_single_period():
    p = smp.dea_panel_demo()
    one = p[p["season"] == p["season"].min()]
    with pytest.raises(ValueError, match="at least two"):
        de.malmquist(one, "farm", "season", ["area (feddan)"], ["crop output (t)"])


def test_window_analysis_gives_each_unit_year_one_score_per_window():
    p = smp.dea_panel_demo()
    ins = ["area (feddan)", "water (000 m3)", "fertiliser (t)"]
    w = de.window(p, "farm", "season", ins, ["crop output (t)"], width=3)
    assert w["long"]["efficiency"].between(0, 1 + 1e-9).all()
    assert (w["summary"]["windows"] <= 3).all() and (w["summary"]["windows"] >= 1).all()
    assert (w["summary"]["spread"] >= -1e-12).all()
    assert (w["summary"]["lowest"] <= w["summary"]["highest"] + 1e-12).all()
    with pytest.raises(ValueError, match="between 2 and"):
        de.window(p, "farm", "season", ins, ["crop output (t)"], width=99)


# ==========================================================================  network and composite
def test_the_network_system_score_cannot_beat_either_stage_or_the_black_box():
    c = smp.dea_network_demo()
    r = de.network(c, ["land (feddan)", "labour (days)", "capital (000 LE)"],
                   ["collected (t)"], ["revenue (000 LE)"], unit="cooperative", rts="crs")
    t = r["table"]
    assert (t["system"] <= t["stage 1 (production)"] + 1e-7).all()
    assert (t["system"] <= t["stage 2 (conversion)"] + 1e-7).all()
    assert (t["system"] <= t["black box"] + 1e-7).all()
    assert t["system"].between(0, 1 + 1e-9).all()
    # the demo is built so both stages bind for some units: if not, the model teaches nothing
    assert (t["weaker stage"] == "production").any() and (t["weaker stage"] == "conversion").any()


def test_the_composite_index_gives_every_unit_its_kindest_weights():
    ind = pd.DataFrame({"gov": [f"G{i + 1}" for i in range(8)],
                        "a": RNG.uniform(1, 10, 8), "b": RNG.uniform(1, 10, 8),
                        "c": RNG.uniform(1, 10, 8)})
    r = de.composite(ind, ["a", "b", "c"], unit="gov")
    t = r["table"]
    assert t["composite index"].between(0, 1 + 1e-9).all()
    assert t["composite index"].max() > 1 - 1e-9, "someone must reach the maximum"
    sh = np.asarray(r["shares"], float)
    assert np.allclose(np.nansum(sh, axis=1), 1.0, atol=1e-6)
    # no fixed weighting can beat the benefit-of-the-doubt score for any unit
    Y = ind[["a", "b", "c"]].to_numpy(float)
    for _ in range(40):
        w = RNG.dirichlet(np.ones(3))
        fixed = (Y @ w) / (Y @ w).max()
        assert (fixed <= r["score"] + 1e-6).all(), "a fixed weighting beat the units' own weights"
    bounded = de.composite(ind, ["a", "b", "c"], unit="gov", weights_lower=0.15)
    assert (bounded["score"] <= r["score"] + 1e-7).all(), "bounds can only lower the score"


# ==========================================================================  inference
def test_the_bootstrap_is_reproducible_and_the_bias_points_the_right_way():
    df, ins, outs = _frame(20, 2, 1)
    b1 = de.bootstrap(df, ins, outs, unit="unit", rts="vrs", runs=200, seed=5)
    b2 = de.bootstrap(df, ins, outs, unit="unit", rts="vrs", runs=200, seed=5)
    assert b1["bias"] == pytest.approx(b2["bias"], abs=1e-12), "the same seed must give the same run"
    t = b1["table"]
    assert (t["bias"] >= -1e-9).all(), "DEA is biased upward: the correction can only lower a score"
    assert (t["bias-corrected"] <= t["efficiency"] + 1e-9).all()
    assert (t["lower 95%"] <= t["upper 95%"] + 1e-12).all()
    assert (t["standard error"] >= 0).all()
    assert 0 < b1["bandwidth"] < 10


def test_the_correction_removes_the_bias_against_a_known_frontier():
    """A frontier that is known, so the correction can be scored rather than trusted.

    What the bootstrap promises is the removal of *bias*, not a smaller error on every unit. It is
    itself estimated, so it adds variance, and on a given sample the corrected scores can be
    further from the truth than the raw ones even while the systematic overstatement is gone. That
    is precisely why Simar and Wilson give the |bias| / s.e. > 0.25 rule, and the test asserts the
    property the method actually has rather than the one it would be nice for it to have.
    """
    raw_signed, cor_signed = [], []
    rng = np.random.default_rng(4)
    for rep in range(8):
        n = 40
        x = rng.uniform(1, 100, n)
        y = np.sqrt(x * rng.beta(5, 1.2, n))
        theta_true = (y ** 2) / x                      # the frontier input for this y is y²
        df = pd.DataFrame({"unit": [f"U{i}" for i in range(n)], "x": x, "y": y})
        t = de.bootstrap(df, ["x"], ["y"], unit="unit", rts="vrs", runs=150, seed=rep)["table"]
        raw_signed.append(float(np.mean(t["efficiency"] - theta_true)))
        cor_signed.append(float(np.mean(t["bias-corrected"] - theta_true)))
        assert raw_signed[-1] > 0, \
            "the raw score must be too generous: that is the bias the bootstrap exists to remove"
    assert np.mean(raw_signed) > 0, "the raw estimator must overstate on average"
    assert abs(np.mean(cor_signed)) < abs(np.mean(raw_signed)), (
        f"the correction did not reduce the systematic overstatement: "
        f"{np.mean(cor_signed):+.4f} against {np.mean(raw_signed):+.4f}")


def test_the_engine_says_when_the_correction_is_not_worth_making():
    """It must report the Simar-Wilson rule, not apply the correction unconditionally."""
    df, ins, outs = _frame(25, 2, 1)
    b = de.bootstrap(df, ins, outs, unit="unit", rts="vrs", runs=200, seed=3)
    t = b["table"]
    ratio = (t["bias"].abs() / t["standard error"].replace(0, np.nan)).to_numpy()
    flag = t["correction is worth making"].to_numpy(bool)
    assert ((ratio > 0.25) == flag)[np.isfinite(ratio)].all()
    assert any("0.25" in n or "more noise" in n or "more variance" in n for n in b["note"]), \
        "the honest caveat about over-correction must be in the note"


def test_the_second_stage_recovers_a_coefficient_that_was_put_there():
    rng = np.random.default_rng(12)
    n = 60
    z = rng.normal(0, 1, n)
    noise = rng.normal(0, 1, n)
    inefficiency = np.maximum(0.30 - 0.08 * z + rng.normal(0, 0.03, n), 0.0)
    df = pd.DataFrame({"eff": np.clip(1 - inefficiency, 0.05, 1.0), "z": z, "noise": noise})
    r = de.determinants(df, "eff", ["z", "noise"], runs=150, seed=2)
    t = r["table"].set_index("variable")
    assert t.loc["z", "coefficient"] == pytest.approx(-0.08, abs=0.03)
    assert t.loc["z", "p-value"] < 0.01
    assert bool(t.loc["z", "raises efficiency"])
    assert t.loc["noise", "p-value"] > 0.05, "the decoy must not come out significant"
    assert r["sigma"] == pytest.approx(0.03, abs=0.02)
    assert any("inefficiency" in n for n in r["note"]), "the sign convention must be stated"


def test_the_second_stage_refuses_a_degenerate_problem():
    df = pd.DataFrame({"eff": np.ones(10), "z": np.arange(10.0)})
    with pytest.raises(ValueError, match="identical"):
        de.determinants(df, "eff", ["z"], runs=10)
    with pytest.raises(ValueError, match="not in the table"):
        de.determinants(df, "eff", ["missing"], runs=10)


# ==========================================================================  the demo data
def test_the_demo_teaches_what_its_docstring_promises():
    """A demonstration dataset that fails to produce its own lesson teaches the opposite of it."""
    df = smp.dea_farms_demo()
    ins = ["area (feddan)", "water (000 m3)", "fertiliser (t)"]
    outs = ["crop output (t)", "livestock revenue (000 LE)"]
    e = de.efficiency(df, ins, outs, unit="farm", rts="vrs")
    t = e["table"]
    # F09 was constructed to be radially efficient and visibly wasteful
    f9 = t[t["DMU"] == "F09"].iloc[0]
    assert f9["efficiency"] == pytest.approx(1.0, abs=1e-6)
    assert bool(f9["weakly efficient only"]) and not bool(f9["efficient"])
    assert f9["slack in water (000 m3)"] > 1.0
    s = de.sbm(df, ins, outs, unit="farm", rts="vrs")
    assert s["rho"][8] < 0.95, "the slacks-based model must score F09 below 1"
    # the sample must discriminate, or none of the page's lessons land
    assert e["discrimination"]["enough"]
    assert 0.5 < t["efficiency"].min() < 0.95
    assert e["efficient"] < len(t), "not everyone can be on the frontier"
    # all three kinds of returns to scale must appear
    kinds = set(de.scale(df, ins, outs, unit="farm")["table"]["returns to scale"])
    assert len(kinds) == 3, f"the demo should span every returns-to-scale case, found {kinds}"


def test_the_demo_second_stage_has_both_a_signal_and_a_decoy():
    df = smp.dea_farms_demo()
    ins = ["area (feddan)", "water (000 m3)", "fertiliser (t)"]
    outs = ["crop output (t)", "livestock revenue (000 LE)"]
    eff = de.efficiency(df, ins, outs, unit="farm", rts="vrs")["table"]["efficiency"]
    r = de.determinants(df.assign(eff=eff.to_numpy()), "eff",
                        ["schooling (years)", "distance to market (km)"], runs=200, seed=3)
    t = r["table"].set_index("variable")
    assert t.loc["schooling (years)", "p-value"] < 0.05
    assert bool(t.loc["schooling (years)", "raises efficiency"])
    assert t.loc["distance to market (km)", "p-value"] > 0.05, "the decoy must stay insignificant"


def test_the_network_demo_separates_the_two_stages():
    c = smp.dea_network_demo()
    r = de.network(c, ["land (feddan)", "labour (days)", "capital (000 LE)"],
                   ["collected (t)"], ["revenue (000 LE)"], unit="cooperative", rts="crs")
    t = r["table"]
    assert (t["weaker stage"] == "production").sum() >= 3
    assert (t["weaker stage"] == "conversion").sum() >= 3
    assert float(t["hidden by the black box"].mean()) > 0.05, \
        "if the black box hides nothing, the demo does not motivate the network model"


# ==========================================================================  reporting
TOPICS = ["radial", "scale", "sbm", "super", "cross", "directional", "economic", "malmquist",
          "window", "network", "bootstrap", "determinants", "composite", "compare"]


@pytest.mark.parametrize("kind", TOPICS)
@pytest.mark.parametrize("lang", ["en", "ar"])
def test_every_topic_has_a_methodology_paragraph_in_both_languages(kind, lang):
    txt, refs = dear.methodology(kind, lang)
    assert len(txt) > 400, f"{kind}/{lang} is only {len(txt)} characters"
    assert refs and all(isinstance(r, str) and len(r) > 30 for r in refs)
    assert len(set(refs)) == len(refs)
    if lang == "ar":
        import re
        assert not re.search(r"\b(the|and|which|because|therefore)\b", txt), \
            f"English leaked into the Arabic text for {kind}"
        assert re.search(r"[؀-ۿ]", txt)


@pytest.mark.parametrize("kind", TOPICS)
def test_every_topic_has_code_for_all_three_packages(kind):
    c = dear.code(kind)
    assert set(c) == {"Python", "R", "Stata"}
    for name, body in c.items():
        assert len(body) > 150, f"{kind}/{name} is too short to be useful"


def test_the_reference_list_is_well_formed_and_mostly_cited():
    assert len(dear.REFS) >= 55
    for key, ref in dear.REFS.items():
        assert "(" in ref and ")" in ref and ref.rstrip().endswith("."), key
        assert len(ref) > 40, key
    used = set()
    for k in TOPICS:
        for lang in ("en", "ar"):
            used |= set(dear.methodology(k, lang)[1])
    assert len(used) >= 35, f"only {len(used)} references are reachable from the topics"


# ==========================================================================  the page
SUBS = ["scores", "scale", "rank", "econ", "prod", "infer", "struct"]


def _app(lang="en", mode="guided", **state):
    from pathlib import Path

    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=900)
    at.session_state["aetheris_language"] = lang
    at.session_state["nav"] = "operations"
    at.session_state["or_mode"] = mode
    at.session_state["or_page"] = "efficiency"
    for k, v in state.items():
        at.session_state[k] = v
    return at


@pytest.mark.parametrize("sub", SUBS)
@pytest.mark.parametrize("lang,mode", [("en", "guided"), ("ar", "expert")])
def test_each_efficiency_sub_page_renders(sub, lang, mode):
    at = _app(lang, mode, or_ef_sub=sub)
    at.run()
    assert not at.exception, f"{sub}/{lang}/{mode}: {at.exception}"


@pytest.mark.parametrize("which", ["network", "composite", "compare"])
def test_the_further_models_each_render(which):
    at = _app(or_ef_sub="struct", or_ef_t_w=which)
    at.run()
    assert not at.exception, f"{which}: {at.exception}"


def test_the_wing_lists_every_model_it_dispatches_including_efficiency():
    """The count is read from the wing's own page list, so adding a model does not fail this."""
    import re
    from pathlib import Path
    src = (Path(__file__).resolve().parents[1] / "analytics" / "or_ui.py").read_text()
    expected = len(re.findall(r'"([a-z]+)"', re.search(r"pages = \[(.*?)\]", src, re.S).group(1)))
    at = _app()
    at.run()
    assert not at.exception
    sel = [r for r in at.radio if r.key == "or_page"]
    assert sel, "the model selector is missing"
    labels = [str(o) for o in sel[0].options]
    assert len(labels) == expected, labels
    assert any("Efficiency" in lb for lb in labels), labels
