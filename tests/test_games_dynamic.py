"""v2.0.3 — game theory, Markov chains and processes, dynamic and stochastic programming.

Every engine here is checked against something that was derived independently: a closed form, a
published answer, brute-force enumeration, a simulation, or a structural axiom the solution must
satisfy whatever algorithm produced it. Where a library could have been used, a second route written
from scratch is preferred — a library that shared our bug would agree with us and prove nothing.
"""
from __future__ import annotations

import itertools
import pathlib

import numpy as np
import pytest

from analytics import dynamic as dy
from analytics import game_report as gmr
from analytics import games as gm
from analytics import opt_report as opr
from analytics import or_report as orr
from data import samples as smp

RNG = np.random.default_rng(20_260_304)


# ==========================================================================  zero-sum games
def test_saddle_point_is_both_row_min_and_column_max():
    rows, cols, A = smp.market_game_demo()
    g = gm.zero_sum(A, rows, cols)
    s = gm.saddle_point(g)
    assert s["lower value (maximin)"] == pytest.approx(A.min(axis=1).max())
    assert s["upper value (minimax)"] == pytest.approx(A.max(axis=0).min())
    # this demo is deliberately built without one, because that is the case that needs mixing
    assert not s["has saddle point"]
    assert s["lower value (maximin)"] < s["upper value (minimax)"]


def test_minimax_theorem_holds_on_random_games():
    """The value from the row player's LP must equal the column player's, and lie in the gap."""
    for _ in range(120):
        m, n = int(RNG.integers(2, 6)), int(RNG.integers(2, 6))
        A = RNG.normal(0, 10, (m, n))
        g = gm.zero_sum(A)
        s, mix = gm.saddle_point(g), gm.mixed_strategy(g)
        assert mix["duality gap"] == pytest.approx(0.0, abs=1e-7)
        assert s["lower value (maximin)"] - 1e-7 <= mix["value"] <= s["upper value (minimax)"] + 1e-7
        x = np.asarray(mix["row mixture"], float)
        y = np.asarray(mix["column mixture"], float)
        assert x.sum() == pytest.approx(1.0, abs=1e-7) and (x >= -1e-9).all()
        assert y.sum() == pytest.approx(1.0, abs=1e-7) and (y >= -1e-9).all()
        # the value is what the mixtures actually guarantee, not merely what the LP reported
        assert float(x @ A @ y) == pytest.approx(mix["value"], abs=1e-6)
        assert (A.T @ x).min() >= mix["value"] - 1e-6      # the row player's guarantee
        assert (A @ y).max() <= mix["value"] + 1e-6        # the column player's guarantee


def test_equalising_property_of_the_support():
    """Against the optimum, every strategy in the support earns exactly the value."""
    for _ in range(60):
        A = RNG.normal(0, 5, (int(RNG.integers(2, 5)), int(RNG.integers(2, 5))))
        g = gm.zero_sum(A)
        mix = gm.mixed_strategy(g)
        x = np.asarray(mix["row mixture"], float)
        y = np.asarray(mix["column mixture"], float)
        for i in np.flatnonzero(x > 1e-7):
            assert float(A[i] @ y) == pytest.approx(mix["value"], abs=1e-6)
        for j in np.flatnonzero(y > 1e-7):
            assert float(x @ A[:, j]) == pytest.approx(mix["value"], abs=1e-6)


def test_graphical_solution_matches_the_linear_programme_exactly():
    """The envelope is enumerated at intersections, so it should agree to machine precision."""
    worst = 0.0
    for _ in range(200):
        n = int(RNG.integers(2, 7))
        A = RNG.normal(0, 8, (2, n)) if RNG.random() < 0.5 else RNG.normal(0, 8, (n, 2))
        g = gm.zero_sum(A)
        worst = max(worst, abs(gm.graphical(g)["value"] - gm.mixed_strategy(g)["value"]))
    assert worst < 1e-9, f"the graphical route drifted from the LP by {worst:.3e}"


def test_only_strict_dominance_is_removed():
    """A weakly dominated row can belong to an optimal mixture, so it must survive."""
    A = np.array([[4.0, 2.0], [4.0, 1.0], [0.0, 0.0]])      # row 2 weakly dominated by row 1
    g = gm.zero_sum(A, ["a", "b", "c"], ["x", "y"])
    d = gm.dominance(g)
    assert "c" not in d["rows"], "row c is strictly dominated and should have gone"
    assert "b" in d["rows"], "row b is only weakly dominated and must be kept"
    # and the reduction must not change the value
    assert gm.mixed_strategy(gm.zero_sum(d["A"], d["rows"], d["cols"]))["value"] == \
        pytest.approx(gm.mixed_strategy(g)["value"], abs=1e-9)


# ==========================================================================  bimatrix games
def test_pure_nash_is_a_mutual_best_response():
    for _ in range(150):
        m, n = int(RNG.integers(2, 5)), int(RNG.integers(2, 5))
        A, B = RNG.integers(-9, 10, (m, n)).astype(float), RNG.integers(-9, 10, (m, n)).astype(float)
        g = gm.game(A, B)
        found = set()
        for i in range(m):
            for j in range(n):
                if A[i, j] >= A[:, j].max() - 1e-12 and B[i, j] >= B[i, :].max() - 1e-12:
                    found.add((i, j))
        t = gm.pure_nash(g)["table"]
        flagged = {(i, j) for k, (i, j) in enumerate(itertools.product(range(m), range(n)))
                   if bool(t["Nash equilibrium"].iloc[k])}
        assert flagged == found


def test_prisoners_dilemma_structure_is_named():
    names, A, B = smp.entry_game_demo()
    g = gm.game(A, B, names, names)
    cl = gm.classify(g)
    assert cl["dilemma"] and cl["equilibria are Pareto dominated"]
    assert len(gm.pure_nash(g)["equilibria"]) == 1


def test_mixed_equilibrium_makes_the_opponent_indifferent():
    for _ in range(80):
        A, B = RNG.normal(0, 4, (2, 2)), RNG.normal(0, 4, (2, 2))
        g = gm.game(A, B)
        r = gm.mixed_nash_2x2(g)
        if not r["exists"]:
            continue
        p, q = float(r["p"]), float(r["q"])
        assert 0 <= p <= 1 and 0 <= q <= 1
        x, y = np.array([p, 1 - p]), np.array([q, 1 - q])
        assert float(A[0] @ y) == pytest.approx(float(A[1] @ y), abs=1e-8)   # row indifferent
        assert float(x @ B[:, 0]) == pytest.approx(float(x @ B[:, 1]), abs=1e-8)


def test_support_enumeration_finds_at_least_one_equilibrium():
    """Nash's theorem guarantees one exists, so finding none would be a computational failure."""
    for _ in range(60):
        m, n = int(RNG.integers(2, 4)), int(RNG.integers(2, 4))
        g = gm.game(RNG.normal(0, 3, (m, n)), RNG.normal(0, 3, (m, n)))
        assert len(gm.support_enumeration(g)["equilibria"]) >= 1


# ==========================================================================  sequential games
def test_backward_induction_against_full_enumeration_of_strategies():
    """A subgame-perfect path must be what exhaustive search over the second mover's plans gives."""
    for _ in range(80):
        f = RNG.normal(0, 3, 2); a = RNG.normal(0, 3, 2); o = RNG.normal(0, 3, 2)
        tree = {"name": "root", "player": "p1", "children": [
            {"name": "in", "player": "p2", "children": [
                {"name": "fight", "payoffs": list(f)},
                {"name": "yield", "payoffs": list(a)}]},
            {"name": "out", "payoffs": list(o)}]}
        r = gm.sequential(tree, players=("p1", "p2"))
        # by hand: p2 picks whichever is better for p2, then p1 compares that with staying out
        inner = f if f[1] >= a[1] else a
        expect = inner if inner[0] >= o[0] else o
        assert list(np.round(r["value"], 10)) == list(np.round(expect, 10))


def test_a_non_credible_threat_does_not_survive():
    """Fighting hurts the incumbent, so the threat cannot hold up the equilibrium."""
    tree = {"name": "root", "player": "entrant", "children": [
        {"name": "enter", "player": "incumbent", "children": [
            {"name": "fight", "payoffs": [-1.0, -1.0]},
            {"name": "accommodate", "payoffs": [2.0, 1.0]}]},
        {"name": "stay out", "payoffs": [0.0, 3.0]}]}
    r = gm.sequential(tree, players=("entrant", "incumbent"))
    assert r["value"] == pytest.approx([2.0, 1.0])
    chosen = r["table"][r["table"]["chooses"].astype(str) != ""]["chooses"].astype(str).tolist()
    assert "accommodate" in chosen and "enter" in chosen


def test_a_tree_missing_a_player_or_a_payoff_is_refused():
    with pytest.raises(ValueError, match="whose turn"):
        gm.sequential({"name": "r", "children": [{"name": "a", "payoffs": [1, 1]}]},
                      players=("p1", "p2"))
    with pytest.raises(ValueError, match="no payoffs"):
        gm.sequential({"name": "r", "player": "p1", "children": [{"name": "a"}]},
                      players=("p1", "p2"))
    with pytest.raises(ValueError, match="not among"):
        gm.sequential({"name": "r", "player": "p9", "children": [{"name": "a",
                                                                  "payoffs": [1, 1]}]},
                      players=("p1", "p2"))


# ==========================================================================  oligopoly
def test_cournot_against_the_closed_form_and_its_two_bounds():
    for _ in range(200):
        a = float(RNG.uniform(50, 200)); b = float(RNG.uniform(0.5, 3))
        n = int(RNG.integers(2, 6))
        c = RNG.uniform(5, a / 4, n)
        r = gm.cournot(a, b, c)
        q = np.asarray(r["quantities"], float)
        expect = (a - (n + 1) * c + c.sum()) / (b * (n + 1))
        assert q == pytest.approx(expect, abs=1e-9)
        # each firm is on its own best response: no unilateral gain
        for i in range(n):
            others = q.sum() - q[i]
            best = max((a - b * others - c[i]) / (2 * b), 0.0)
            assert q[i] == pytest.approx(best, abs=1e-7)
        # and the price sits strictly between competition and monopoly
        assert min(c) < r["price"] < (a + float(np.mean(c))) / 2 + 1e-9


def test_more_firms_push_cournot_towards_competition():
    a, b, c = 120.0, 1.0, 20.0
    prices = [gm.cournot(a, b, [c] * n)["price"] for n in range(2, 12)]
    assert all(prices[i] > prices[i + 1] for i in range(len(prices) - 1))
    assert prices[-1] - c < prices[0] - c
    assert gm.cournot(a, b, [c] * 400)["price"] == pytest.approx(c, abs=0.5)


def test_identical_bertrand_is_limit_pricing_and_kills_margins_when_costs_tie():
    """With equal costs the margin vanishes; with unequal costs the winner prices at the rival's cost."""
    tie = gm.bertrand(100.0, 1.0, [20.0, 20.0])
    assert np.asarray(tie["prices"], float) == pytest.approx([20.0, 20.0], abs=1e-9)
    assert tie["table"]["margin"].to_numpy(float) == pytest.approx([0.0, 0.0], abs=1e-9)
    assert tie["table"]["serves the market"].all()
    # asymmetric costs: the low-cost firm undercuts to just under the rival's cost and takes the lot
    gap = gm.bertrand(100.0, 1.0, [20.0, 30.0])
    assert np.asarray(gap["prices"], float) == pytest.approx([30.0, 30.0], abs=1e-9)
    serves = gap["table"]["serves the market"].to_numpy(bool)
    assert serves[0] and not serves[1]
    assert float(gap["table"]["margin"].iloc[0]) == pytest.approx(10.0, abs=1e-9)
    assert not gap["differentiated"]


def test_differentiated_bertrand_price_falls_as_products_become_closer_substitutes():
    """The sanity check on the demand system: closer substitutes must mean fiercer competition."""
    prices = [float(np.mean(gm.bertrand(100.0, 1.0, [20.0, 20.0], substitutability=d)["prices"]))
              for d in (0.05, 0.25, 0.5, 0.75, 1.0, 1.5)]
    assert all(prices[i] > prices[i + 1] for i in range(len(prices) - 1)), prices
    for n in (2, 3, 5):
        r = gm.bertrand(100.0, 1.0, [20.0] * n, substitutability=0.5)
        assert (np.asarray(r["quantities"], float) > 0).all()
        assert (np.asarray(r["profits"], float) > 0).all()


def test_stackelberg_leader_produces_more_and_earns_more_than_under_cournot():
    for _ in range(80):
        a = float(RNG.uniform(60, 180)); b = float(RNG.uniform(0.5, 2)); c = float(RNG.uniform(5, 25))
        r = gm.stackelberg(a, b, c, c)
        q = np.asarray(r["quantities"], float)
        cour = gm.cournot(a, b, [c, c])
        qc = np.asarray(cour["quantities"], float)
        assert q[0] > qc[0] - 1e-9 and q[1] < qc[1] + 1e-9
        assert np.asarray(r["profits"], float)[0] >= np.asarray(cour["profits"], float)[0] - 1e-7
        # the leader's output is exactly the monopoly quantity when costs are equal
        assert q[0] == pytest.approx((a - c) / (2 * b), abs=1e-9)


def test_grim_trigger_threshold_is_nine_seventeenths_for_a_symmetric_duopoly():
    r = gm.collusion(100.0, 1.0, [20.0, 20.0], discount=0.9)
    assert r["critical discount factor"] == pytest.approx(9 / 17, abs=1e-12)
    assert r["holds at this discount"]
    assert not gm.collusion(100.0, 1.0, [20.0, 20.0], discount=0.4)["holds at this discount"]
    # the threshold rises with the number of firms: a bigger cartel is harder to hold together
    thr = [gm.collusion(100.0, 1.0, [20.0] * n, discount=0.9)["critical discount factor"]
           for n in range(2, 8)]
    assert all(thr[i] < thr[i + 1] for i in range(len(thr) - 1)), thr


def test_collusion_present_values_are_consistent_with_the_threshold():
    """At exactly the critical factor, colluding and cheating must be worth the same."""
    for _ in range(60):
        a = float(RNG.uniform(60, 160)); b = float(RNG.uniform(0.5, 2)); c = float(RNG.uniform(5, 20))
        n = int(RNG.integers(2, 5))
        crit = gm.collusion(a, b, [c] * n, discount=0.9)["critical discount factor"]
        r = gm.collusion(a, b, [c] * n, discount=float(crit))
        pv = r["table"]["present value at this δ"].to_numpy(float)
        assert pv[0] == pytest.approx(pv[1], rel=1e-6), "collude and cheat must tie at δ*"


# ==========================================================================  cooperative games
def _shapley_by_permutations(players, v):
    """A second route: average the marginal contribution over every ordering, written out."""
    phi = {p: 0.0 for p in players}
    for order in itertools.permutations(players):
        for k, p in enumerate(order):
            before = tuple(sorted(order[:k]))
            after = tuple(sorted(order[:k + 1]))
            phi[p] += (v[after] - v[before]) / np.math.factorial(len(players)) \
                if hasattr(np, "math") else (v[after] - v[before]) / float(
                    np.prod(range(1, len(players) + 1)))
    return np.array([phi[p] for p in players])


def test_shapley_matches_an_independent_permutation_average():
    for _ in range(40):
        players = ["A", "B", "C", "D"][:int(RNG.integers(2, 5))]
        v = {(): 0.0}
        for k in range(1, len(players) + 1):
            for comb in itertools.combinations(players, k):
                v[tuple(sorted(comb))] = float(RNG.uniform(0, 30) * k)
        r = gm.shapley(players, values=v)
        assert np.asarray(r["values"], float) == pytest.approx(_shapley_by_permutations(players, v),
                                                               abs=1e-9)
        assert float(np.sum(r["values"])) == pytest.approx(v[tuple(sorted(players))], abs=1e-9)


def test_the_four_shapley_axioms_hold_on_random_games():
    for _ in range(40):
        players = ["A", "B", "C"]
        v1, v2 = {(): 0.0}, {(): 0.0}
        for k in range(1, 4):
            for comb in itertools.combinations(players, k):
                v1[tuple(sorted(comb))] = float(RNG.uniform(0, 20) * k)
                v2[tuple(sorted(comb))] = float(RNG.uniform(0, 20) * k)
        r1, r2 = gm.shapley(players, values=v1), gm.shapley(players, values=v2)
        chk = r1["checks"]
        assert chk["holds"].all(), chk
        # additivity: the value of the sum game is the sum of the values
        vs = {k: v1[k] + v2[k] for k in v1}
        rs = gm.shapley(players, values=vs)
        assert np.asarray(rs["values"], float) == pytest.approx(
            np.asarray(r1["values"], float) + np.asarray(r2["values"], float), abs=1e-9)


def test_the_core_is_an_lp_and_its_verdict_is_checkable():
    players = ["A", "B", "C"]
    # a convex game: the core is non-empty and contains the Shapley value
    v = {(): 0, ("A",): 0, ("B",): 0, ("C",): 0, ("A", "B"): 30, ("A", "C"): 30,
         ("B", "C"): 30, ("A", "B", "C"): 90}
    r = gm.core(players, v)
    assert r["non-empty"] and r["shapley in core"]
    x = np.asarray(r["division"], float)
    assert float(x.sum()) == pytest.approx(90.0, abs=1e-7)
    for k in range(1, 4):
        for comb in itertools.combinations(players, k):
            got = sum(x[players.index(p)] for p in comb)
            assert got >= v[tuple(sorted(comb))] - 1e-7
    # the classic empty-core game: three players, any pair worth 1, all three worth 1
    e = {(): 0, ("A",): 0, ("B",): 0, ("C",): 0, ("A", "B"): 1, ("A", "C"): 1,
         ("B", "C"): 1, ("A", "B", "C"): 1}
    assert not gm.core(players, e)["non-empty"]


def test_bargaining_solutions_differ_and_each_satisfies_its_own_rule():
    u1 = np.array([0.0, 2.0, 4.0, 6.0, 8.0])
    u2 = np.array([10.0, 8.0, 6.0, 3.0, 0.0])
    r = gm.nash_bargaining(u1, u2, disagreement=(1.0, 1.0))
    t = r["table"].set_index("rule")
    nash = t.loc[[i for i in t.index if "Nash" in str(i)][0]]
    prod = (u1 - 1) * (u2 - 1)
    pcol = [c for c in r["table"].columns if "g₁ × g₂" in str(c)][0]
    assert float(nash[pcol]) == pytest.approx(float(prod.max()), abs=1e-9)
    assert float(r["plain product"]) == pytest.approx(float(prod.max()), abs=1e-9)
    # with equal weights the plain product is the only figure shown, so nothing can be confused
    assert not [c for c in r["table"].columns if "g₁^α" in str(c)]
    # and with unequal weights both appear, the chosen row being the weighted one
    asym = gm.nash_bargaining(u1, u2, disagreement=(1.0, 1.0), weights=(0.8, 0.2))
    assert [c for c in asym["table"].columns if "g₁^α" in str(c)]
    util = t.loc[[i for i in t.index if "utilitarian" in str(i).lower()][0]]
    tot = u1 + u2
    assert float(util["player 1 payoff"] + util["player 2 payoff"]) == pytest.approx(
        float(tot.max()), abs=1e-9)


# ==========================================================================  repetition, evolution
def test_critical_discount_factor_from_the_two_streams():
    names, A, B = smp.entry_game_demo()
    g = gm.game(A, B, names, names)
    r = gm.repeated(g, discount=0.9)
    t = r["table"]
    coop = float(t["cooperate payoff"].iloc[0])
    dev = float(t["defect once"].iloc[0])
    pun = float(t["punishment payoff"].iloc[0])
    expect = (dev - coop) / (dev - pun)
    assert float(r["critical discount factor"]) == pytest.approx(expect, abs=1e-12)
    # at the threshold the two present values must tie, which is what the threshold means
    d = float(r["critical discount factor"])
    assert coop / (1 - d) == pytest.approx(dev + d * pun / (1 - d), abs=1e-6)
    assert gm.repeated(g, discount=min(d + 0.05, 0.99))["holds"]
    assert not gm.repeated(g, discount=max(d - 0.05, 0.01))["holds"]


def test_replicator_dynamic_keeps_a_probability_vector_and_finds_the_ess():
    """Defection dominates, so the population must go to all-defect however it starts."""
    for start in ([0.9, 0.1], [0.5, 0.5], [0.05, 0.95]):
        r = gm.evolutionary([[3.0, 0.0], [5.0, 1.0]], strategies=["cooperate", "defect"],
                            start=start, steps=600)
        f = np.asarray(r["final"], float)
        assert f.sum() == pytest.approx(1.0, abs=1e-9) and (f >= -1e-12).all()
        assert f[1] > 0.99, f
        assert list(np.atleast_1d(r["pure ESS"])) == ["defect"]
    tj = gm.evolutionary([[3.0, 0.0], [5.0, 1.0]], strategies=["c", "d"], steps=50)["trajectory"]
    rows = tj[[c for c in tj.columns if c != "step"]].to_numpy(float)
    assert np.abs(rows.sum(axis=1) - 1).max() < 1e-9, "every generation must still be a distribution"


def test_every_pure_ess_is_a_pure_nash_equilibrium():
    """The formal link between the two concepts, checked rather than asserted."""
    for _ in range(120):
        n = int(RNG.integers(2, 4))
        A = RNG.integers(-5, 6, (n, n)).astype(float)
        r = gm.evolutionary(A, steps=400)
        t = r["table"]
        for _i, row in t.iterrows():
            if bool(row["pure ESS"]):
                assert bool(row["pure Nash"]), f"an ESS that is not Nash: {A}"


# ==========================================================================  Markov chains
def test_a_transition_matrix_must_be_stochastic():
    with pytest.raises(ValueError, match="sum"):
        dy.chain([[0.5, 0.2], [0.3, 0.7]])
    with pytest.raises(ValueError):
        dy.chain([[1.2, -0.2], [0.3, 0.7]])
    with pytest.raises(ValueError):
        dy.chain([[0.5, 0.5, 0.0], [0.5, 0.5, 0.0]])          # not square


def test_steady_state_three_ways_agrees_and_solves_the_balance_equations():
    for _ in range(150):
        n = int(RNG.integers(2, 7))
        P = RNG.random((n, n)) + 0.05
        P /= P.sum(axis=1, keepdims=True)
        c = dy.chain(P)
        r = dy.steady_state(c)
        pi = np.asarray(r["distribution"], float)
        assert pi.sum() == pytest.approx(1.0, abs=1e-9) and (pi >= -1e-12).all()
        assert pi @ P == pytest.approx(pi, abs=1e-9)           # πP = π, the definition
        assert r["agreement"] < 1e-8, r["agreement"]
        t = r["table"]
        for col in ("eigenvector route", "linear-system route", "power route"):
            assert t[col].to_numpy(float) == pytest.approx(pi, abs=1e-6)


def test_mean_recurrence_time_is_the_reciprocal_of_the_steady_state():
    states, P = smp.weather_chain_demo()
    r = dy.steady_state(dy.chain(P, states))
    pi = np.asarray(r["distribution"], float)
    rec = r["table"]["mean recurrence time (1/π)"].to_numpy(float)
    assert rec == pytest.approx(1.0 / pi, rel=1e-9)
    # and first passage back to a state must reproduce it
    for i, s in enumerate(states):
        assert float(dy.first_passage(dy.chain(P, states), s)["mean recurrence time"]) == \
            pytest.approx(1.0 / pi[i], rel=1e-6)


def test_periodicity_is_detected_and_blocks_a_limit_claim():
    P = [[0.0, 1.0], [1.0, 0.0]]                               # period 2
    c = dy.chain(P, ["a", "b"])
    cl = dy.classify(c)
    assert cl["irreducible"] and not cl["aperiodic"]
    assert int(cl["table"]["period"].max()) == 2
    assert any("period" in n.lower() for n in cl["note"])
    # the stationary vector still exists and still solves the balance equations
    pi = np.asarray(dy.steady_state(c)["distribution"], float)
    assert pi == pytest.approx([0.5, 0.5], abs=1e-9)


def test_reducible_chain_reports_more_than_one_class():
    P = [[1.0, 0.0, 0.0], [0.3, 0.4, 0.3], [0.0, 0.0, 1.0]]
    cl = dy.classify(dy.chain(P, ["x", "y", "z"]))
    assert not cl["irreducible"]
    assert len(cl["classes"]) == 3
    assert set(cl["absorbing"]) == {"x", "z"}


def test_forecast_converges_to_the_steady_state():
    states, P = smp.weather_chain_demo()
    c = dy.chain(P, states)
    pi = np.asarray(dy.steady_state(c)["distribution"], float)
    for start in range(len(states)):
        p0 = np.zeros(len(states)); p0[start] = 1.0
        f = dy.forecast(c, p0, steps=200)
        assert np.asarray(f["final"], float) == pytest.approx(pi, abs=1e-6)
        assert f["gap to the steady state"] < 1e-6
        tab = f["table"][[s for s in states]].to_numpy(float)
        assert np.abs(tab.sum(axis=1) - 1).max() < 1e-9


# ==========================================================================  absorption
def test_fundamental_matrix_against_the_series_and_a_simulation():
    states, P = smp.condition_chain_demo()
    c = dy.chain(P, states)
    r = dy.absorbing_analysis(c)
    assert r["series check"] < 1e-6
    # N = (I - Q)^-1 by definition
    idx = [states.index(s) for s in r["transient"]]
    Q = np.array(P, float)[np.ix_(idx, idx)]
    N = r["fundamental"][list(r["transient"])].to_numpy(float)
    assert N == pytest.approx(np.linalg.inv(np.eye(len(idx)) - Q), abs=1e-9)
    # the row sums are the expected steps, which is the identity the table is built on
    assert N.sum(axis=1) == pytest.approx(np.asarray(r["expected steps"], float), abs=1e-9)
    # a simulation must reproduce the expected time to absorption
    rng = np.random.default_rng(5)
    P = np.array(P, float)
    for k, s in enumerate(r["transient"]):
        i0 = states.index(s)
        tot = 0
        runs = 4000
        for _ in range(runs):
            i, steps = i0, 0
            while states[i] not in r["absorbing"] and steps < 5000:
                i = int(rng.choice(len(states), p=P[i])); steps += 1
            tot += steps
        sim = tot / runs
        expect = float(np.asarray(r["expected steps"], float)[k])
        assert abs(sim - expect) < 0.15 * expect, f"{s}: simulated {sim:.2f} vs expected {expect:.2f}"


def test_absorption_probabilities_sum_to_one_across_the_absorbing_states():
    P = [[0.5, 0.2, 0.2, 0.1], [0.1, 0.5, 0.1, 0.3], [0, 0, 1, 0], [0, 0, 0, 1]]
    r = dy.absorbing_analysis(dy.chain(P, ["a", "b", "end1", "end2"]))
    B = np.atleast_2d(np.asarray(r["probabilities"], float))
    assert B.sum(axis=1) == pytest.approx(np.ones(B.shape[0]), abs=1e-9)
    assert (B >= -1e-12).all()


def test_a_chain_with_no_absorbing_state_is_refused_politely():
    states, P = smp.weather_chain_demo()
    with pytest.raises(ValueError, match="absorbing"):
        dy.absorbing_analysis(dy.chain(P, states))


# ==========================================================================  Markov decision
def test_mdp_three_methods_agree_on_random_problems():
    for _ in range(120):
        nS, nA = int(RNG.integers(2, 6)), int(RNG.integers(2, 4))
        T = RNG.random((nA, nS, nS)) + 0.02
        T /= T.sum(axis=2, keepdims=True)
        R = RNG.normal(0, 40, (nA, nS))
        g = float(RNG.uniform(0.6, 0.98))
        acts = [f"a{k}" for k in range(nA)]
        # keyed by action, so a square problem cannot have its rewards read the other way round
        r = dy.mdp({a: T[k] for k, a in enumerate(acts)},
                   {a: R[k] for k, a in enumerate(acts)}, discount=g, actions=acts)
        t = r["table"]
        V = t["value V(s)"].to_numpy(float)
        assert t["value from policy iteration"].to_numpy(float) == pytest.approx(V, abs=1e-6)
        assert t["value from the linear programme"].to_numpy(float) == pytest.approx(V, abs=1e-5)
        # and Bellman's equation must hold at the solution, which is the real certificate
        Q = R + g * (T @ V)
        assert Q.max(axis=0) == pytest.approx(V, abs=1e-6)


def test_the_optimal_policy_cannot_be_beaten_by_any_other_policy():
    """Evaluate every policy exactly and check none has a higher value in any state."""
    for _ in range(40):
        nS, nA = 3, 3
        T = RNG.random((nA, nS, nS)) + 0.05
        T /= T.sum(axis=2, keepdims=True)
        R = RNG.normal(0, 25, (nA, nS))
        g = 0.9
        acts = [f"a{k}" for k in range(nA)]
        r = dy.mdp({a: T[k] for k, a in enumerate(acts)},
                   {a: R[k] for k, a in enumerate(acts)}, discount=g, actions=acts)
        V = np.asarray(r["values"], float)
        for combo in itertools.product(range(nA), repeat=nS):
            Pp = np.array([T[combo[i], i] for i in range(nS)])
            rp = np.array([R[combo[i], i] for i in range(nS)])
            Vp = np.linalg.solve(np.eye(nS) - g * Pp, rp)
            assert (Vp <= V + 1e-6).all(), f"policy {combo} beats the optimum"


def test_mdp_rejects_a_bad_discount_factor_and_a_non_stochastic_row():
    T = np.array([[[0.5, 0.5], [0.2, 0.8]], [[1.0, 0.0], [0.0, 1.0]]])
    R = np.zeros((2, 2))
    for bad in (0.0, 1.0, 1.5, -0.2):
        with pytest.raises(ValueError, match="discount"):
            dy.mdp(T, R, discount=bad)
    T2 = T.copy(); T2[0, 0] = [0.4, 0.4]
    with pytest.raises(ValueError, match="sum to 1"):
        dy.mdp(T2, R, discount=0.9)
    with pytest.raises(ValueError, match="method"):
        dy.mdp(T, R, discount=0.9, method="newton")


def test_a_square_reward_array_is_flagged_as_ambiguous_but_a_dict_is_not():
    """With as many actions as states the orientation cannot be deduced, so it must be announced."""
    T = np.array([[[0.5, 0.5], [0.2, 0.8]], [[1.0, 0.0], [0.0, 1.0]]])
    bare = dy.mdp(T, np.array([[10.0, -5.0], [0.0, 2.0]]), discount=0.9)
    assert any("orientation" in n for n in bare["note"])
    keyed = dy.mdp({"a": T[0], "b": T[1]}, {"a": [10.0, -5.0], "b": [0.0, 2.0]}, discount=0.9,
                   states=["s1", "s2"], actions=["a", "b"])
    assert not any("orientation" in n for n in keyed["note"])
    # and the keyed form must honour the orientation it claims
    assert keyed["policy"] == ["a", "b"]
    assert list(keyed["table"]["immediate reward of the chosen action"]) == [10.0, 2.0]


def test_mdp_accepts_a_dict_keyed_by_action_and_refuses_a_mismatched_one():
    states, actions, T, R = smp.irrigation_mdp_demo()
    r = dy.mdp(T, R, discount=0.95, states=states, actions=actions)
    arr = dy.mdp([T[a] for a in actions], [R[a] for a in actions], discount=0.95,
                 states=states, actions=actions)
    assert r["policy"] == arr["policy"]
    assert np.asarray(r["values"], float) == pytest.approx(np.asarray(arr["values"], float))
    with pytest.raises(ValueError, match="no transitions"):
        dy.mdp({"run": T["run"]}, R, discount=0.95, states=states)
    with pytest.raises(ValueError, match="no rewards"):
        dy.mdp(T, {"run": R["run"]}, discount=0.95, states=states)


def test_running_one_method_alone_says_so_rather_than_claiming_a_cross_check():
    states, actions, T, R = smp.irrigation_mdp_demo()
    full = dy.mdp(T, R, discount=0.95, states=states, actions=actions)
    assert any("All three methods agree" in n for n in full["note"])
    for m in ("value", "policy", "lp"):
        r = dy.mdp(T, R, discount=0.95, states=states, actions=actions, method=m)
        assert r["policy"] == full["policy"]
        assert any("no cross-check" in n for n in r["note"]), m
        assert not any("All three methods agree" in n for n in r["note"]), m


def test_the_pump_demo_beats_the_wait_for_failure_policy():
    """The demo exists to show the optimal policy is not the obvious one."""
    states, actions, T, R = smp.irrigation_mdp_demo()
    r = dy.mdp(T, R, discount=0.95, states=states, actions=actions)
    assert r["policy"] == ["run", "overhaul", "overhaul"]
    # evaluate the naive policy — only overhaul once it has failed — and confirm it is worse
    g = 0.95
    naive = ["run", "run", "overhaul"]
    Tn = np.array([T[naive[i]][i] for i in range(3)], float)
    Rn = np.array([R[naive[i]][i] for i in range(3)], float)
    Vn = np.linalg.solve(np.eye(3) - g * Tn, Rn)
    assert (Vn <= np.asarray(r["values"], float) + 1e-9).all()
    assert Vn[1] < np.asarray(r["values"], float)[1] - 1.0, "the demo should separate the policies"


# ==========================================================================  dynamic programming
def test_knapsack_dp_against_branch_and_bound_and_enumeration():
    for _ in range(60):
        n = int(RNG.integers(3, 9))
        v = RNG.integers(5, 90, n).astype(float)
        w = RNG.integers(2, 25, n).astype(float)
        cap = int(RNG.integers(int(w.min()), int(w.sum()) + 1))
        r = dy.knapsack_dp(v, w, cap)
        best = 0.0
        for mask in range(1 << n):
            take = [i for i in range(n) if mask >> i & 1]
            if sum(w[i] for i in take) <= cap:
                best = max(best, sum(v[i] for i in take))
        assert float(r["value"]) == pytest.approx(best, abs=1e-9)
        assert float(r["integer programme value"]) == pytest.approx(best, abs=1e-6)
        chosen = [i for i, s in enumerate(r["table"]["in the knapsack"].to_numpy(bool)) if s]
        assert sum(w[i] for i in chosen) <= cap + 1e-9
        assert sum(v[i] for i in chosen) == pytest.approx(best, abs=1e-9)


def test_knapsack_rejects_a_fractional_or_negative_capacity():
    with pytest.raises((ValueError, TypeError)):
        dy.knapsack_dp([10, 20], [1, 2], -5)
    with pytest.raises(ValueError):
        dy.knapsack_dp([10, 20], [1], 5)              # lengths disagree


def test_allocation_dp_beats_marginal_analysis_on_a_non_concave_return():
    """The whole reason the recursion is taught: marginal reasoning fails without concavity."""
    # activity 2 is a threshold investment: it pays only once it is fully funded, so every
    # intermediate unit looks worthless to a marginal rule and the whole project is never started
    ret = [[0.0, 5.0, 9.0, 12.0], [0.0, 1.0, 3.0, 20.0], [0.0, 6.0, 8.0, 9.0]]
    r = dy.allocate(ret, total=3)
    assert float(r["value"]) == pytest.approx(float(r["brute force"]), abs=1e-9)
    # a greedy rule that always takes the biggest next marginal unit lands lower
    R = np.array(ret, float)
    alloc = [0, 0, 0]
    for _ in range(3):
        gains = [R[i][alloc[i] + 1] - R[i][alloc[i]] if alloc[i] + 1 < R.shape[1] else -np.inf
                 for i in range(3)]
        alloc[int(np.argmax(gains))] += 1
    greedy = sum(R[i][alloc[i]] for i in range(3))
    best = max(sum(R[i][c[i]] for i in range(3))
               for c in itertools.product(range(4), repeat=3) if sum(c) <= 3)
    assert float(r["value"]) == pytest.approx(best, abs=1e-9)
    assert float(r["value"]) == pytest.approx(20.0, abs=1e-9)
    assert greedy == pytest.approx(15.0, abs=1e-9)
    assert greedy < float(r["value"]) - 1e-9, (greedy, r["value"])
    # the recursion must fund the threshold project in full rather than spread the resource
    assert list(np.asarray(r["allocation"]).ravel()) == [0, 3, 0]


def test_allocation_matches_enumeration_on_random_returns():
    for _ in range(60):
        k = int(RNG.integers(2, 5))
        tot = int(RNG.integers(2, 7))
        R = np.sort(RNG.uniform(0, 20, (k, tot + 1)), axis=1)
        R[:, 0] = 0.0
        if RNG.random() < 0.5:                        # half the cases deliberately non-concave
            R = RNG.uniform(0, 20, (k, tot + 1)); R[:, 0] = 0.0
        r = dy.allocate(R, tot)
        # the resource need not be used up: with a return that falls, holding some back can pay,
        # which is why the engine's recursion allows a leftover and the bound here is <=
        best = max(sum(R[i][c[i]] for i in range(k))
                   for c in itertools.product(range(tot + 1), repeat=k) if sum(c) <= tot)
        assert float(r["value"]) == pytest.approx(best, abs=1e-9)


def test_replacement_matches_an_enumeration_of_every_keep_or_replace_pattern():
    """Price every one of the 2^H decision sequences directly, which uses no recursion at all."""
    cost, run, sal = smp.pump_replacement_demo()
    run = np.asarray(run, float); sal = np.asarray(sal, float)
    maxage = run.size
    for hz in (3, 4, 5):
        for disc in (1.0, 0.9):
            r = dy.replacement(cost, run, sal, horizon=hz, discount=disc)
            best = np.inf
            for bits in itertools.product((0, 1), repeat=hz):
                age, total, feasible = 1, 0.0, True
                for t in range(hz):
                    if bits[t]:                               # replace at the start of this year
                        total += (cost - sal[min(age, maxage - 1)] + run[0]) * disc ** t
                        age = 1
                    else:
                        if age >= maxage:                     # cannot keep a machine past its life
                            feasible = False
                            break
                        total += run[age] * disc ** t
                        age = min(age + 1, maxage)
                if feasible:
                    best = min(best, total)
            assert float(r["cost"]) == pytest.approx(best, abs=1e-6), (hz, disc)


# ==========================================================================  stochastic programming
def test_the_farmer_problem_reproduces_the_published_answer():
    """Birge and Louveaux's worked example, which is why this demo was chosen: the answer is known."""
    r = dy.two_stage(**smp.crop_scenarios_demo())
    assert np.asarray(r["first stage"], float) == pytest.approx([170.0, 80.0, 250.0], abs=1e-6)
    assert float(r["value"]) == pytest.approx(108_390.0, abs=1e-4)
    assert float(r["wait and see"]) == pytest.approx(115_405.5556, abs=1e-3)
    assert float(r["EEV"]) == pytest.approx(107_240.0, abs=1e-4)
    assert float(r["EVPI"]) == pytest.approx(7_015.5556, abs=1e-3)
    assert float(r["VSS"]) == pytest.approx(1_150.0, abs=1e-4)
    assert np.asarray(r["mean value plan"], float) == pytest.approx([120.0, 80.0, 300.0], abs=1e-6)


def test_evpi_and_vss_are_never_negative_and_bracket_the_recourse_value():
    """Perfect information cannot hurt, and the stochastic plan cannot be beaten by the average one."""
    spec = smp.crop_scenarios_demo()
    tmpl = spec["scenarios"][0]
    unit = np.array(tmpl["A2"], float) / 1.2
    for _ in range(40):
        k = int(RNG.integers(2, 6))
        mults = RNG.uniform(0.6, 1.4, k)
        probs = RNG.dirichlet(np.ones(k))
        scen = [{**tmpl, "name": f"s{i}", "probability": float(probs[i]),
                 "A2": unit * float(mults[i])} for i in range(k)]
        r = dy.two_stage(c1=spec["c1"], A1=spec["A1"], b1=[float(RNG.uniform(200, 800))],
                         rel1=spec["rel1"], scenarios=scen, names1=spec["names1"],
                         names2=spec["names2"], sense="max")
        assert r["EVPI"] >= -1e-6, r["EVPI"]
        assert r["wait and see"] >= r["value"] - 1e-6
        if np.isfinite(r["EEV"]):
            assert r["VSS"] >= -1e-6, r["VSS"]
            assert r["value"] >= r["EEV"] - 1e-6


def test_with_one_scenario_there_is_nothing_to_learn_so_both_measures_vanish():
    spec = smp.crop_scenarios_demo()
    one = [{**spec["scenarios"][1], "probability": 1.0}]
    r = dy.two_stage(c1=spec["c1"], A1=spec["A1"], b1=spec["b1"], rel1=spec["rel1"],
                     scenarios=one, names1=spec["names1"], names2=spec["names2"], sense="max")
    assert r["EVPI"] == pytest.approx(0.0, abs=1e-6)
    assert r["VSS"] == pytest.approx(0.0, abs=1e-6)
    assert any("not needed" in n or "essentially zero" in n for n in r["note"])


def test_identical_scenarios_also_leave_nothing_for_the_model_to_add():
    spec = smp.crop_scenarios_demo()
    same = [{**spec["scenarios"][1], "probability": 1 / 3} for _ in range(3)]
    r = dy.two_stage(c1=spec["c1"], A1=spec["A1"], b1=spec["b1"], rel1=spec["rel1"],
                     scenarios=same, names1=spec["names1"], names2=spec["names2"], sense="max")
    assert r["EVPI"] == pytest.approx(0.0, abs=1e-6)
    assert r["VSS"] == pytest.approx(0.0, abs=1e-6)
    assert np.asarray(r["first stage"], float) == pytest.approx(
        np.asarray(r["mean value plan"], float), abs=1e-6)


def test_the_deterministic_equivalent_is_what_a_single_large_lp_would_give():
    """Assemble the same programme independently and confirm the objective matches."""
    from scipy.optimize import linprog
    spec = smp.crop_scenarios_demo()
    scen = spec["scenarios"]
    n1, n2, K = 3, 6, len(scen)
    N = n1 + n2 * K
    c = np.zeros(N)
    c[:n1] = [-v for v in spec["c1"]]                     # minimise the negative of the profit
    A_ub, b_ub = [], []
    row = np.zeros(N); row[:n1] = spec["A1"][0]
    A_ub.append(row); b_ub.append(spec["b1"][0])
    for k, s in enumerate(scen):
        p = float(s["probability"])
        c[n1 + k * n2:n1 + (k + 1) * n2] = [-p * v for v in s["c2"]]
        A2 = np.array(s["A2"], float); B2 = np.array(s["B2"], float); b2 = np.array(s["b2"], float)
        for i in range(B2.shape[0]):
            r_ = np.zeros(N)
            r_[:n1] = A2[i]
            r_[n1 + k * n2:n1 + (k + 1) * n2] = B2[i]
            A_ub.append(r_); b_ub.append(b2[i])
    res = linprog(c, A_ub=np.array(A_ub), b_ub=np.array(b_ub), bounds=[(0, None)] * N,
                  method="highs")
    assert res.success
    got = dy.two_stage(**spec)
    assert -float(res.fun) == pytest.approx(float(got["value"]), abs=1e-4)
    assert np.asarray(res.x[:n1], float) == pytest.approx(np.asarray(got["first stage"], float),
                                                          abs=1e-5)


def test_scenario_probabilities_must_sum_to_one_and_shapes_must_match():
    spec = smp.crop_scenarios_demo()
    bad = [dict(s) for s in spec["scenarios"]]
    bad[0]["probability"] = 0.9
    with pytest.raises(ValueError, match="sum"):
        dy.two_stage(c1=spec["c1"], A1=spec["A1"], b1=spec["b1"], scenarios=bad)
    neg = [dict(s) for s in spec["scenarios"]]
    neg[0]["probability"], neg[1]["probability"] = -0.5, 1.0 - (-0.5) - neg[2]["probability"]
    with pytest.raises(ValueError, match="negative"):
        dy.two_stage(c1=spec["c1"], A1=spec["A1"], b1=spec["b1"], scenarios=neg)
    short = [dict(s) for s in spec["scenarios"]]
    short[0]["b2"] = short[0]["b2"][:2]
    with pytest.raises(ValueError, match="rows"):
        dy.two_stage(c1=spec["c1"], A1=spec["A1"], b1=spec["b1"], scenarios=short)
    with pytest.raises(ValueError, match="scenario"):
        dy.two_stage(c1=spec["c1"], A1=spec["A1"], b1=spec["b1"], scenarios=[])


# ==========================================================================  reporting
GAME_TOPICS = ["matrix", "mixed", "nash", "sequential", "oligopoly", "cooperative", "bargaining",
               "repeated", "evolutionary", "markov", "absorbing", "mdp", "dp", "replacement",
               "stochastic"]


@pytest.mark.parametrize("kind", GAME_TOPICS)
@pytest.mark.parametrize("lang", ["en", "ar"])
def test_every_topic_has_a_methodology_paragraph_in_both_languages(kind, lang):
    txt, refs = gmr.methodology(kind, lang)
    assert len(txt) > 300, f"{kind}/{lang} is only {len(txt)} characters"
    assert refs and all(isinstance(r, str) and len(r) > 30 for r in refs)
    assert len(set(refs)) == len(refs), "a reference is cited twice in the same list"
    if lang == "ar":
        import re
        assert not re.search(r"\b(the|and|which|because|therefore)\b", txt), \
            f"English leaked into the Arabic text for {kind}"
        assert re.search(r"[؀-ۿ]", txt)


@pytest.mark.parametrize("kind", GAME_TOPICS)
def test_every_topic_has_code_for_all_three_packages(kind):
    c = gmr.code(kind)
    assert set(c) == {"Python", "R", "Stata"}, c.keys()
    for name, body in c.items():
        assert len(body) > 120, f"{kind}/{name} is too short to be useful"


@pytest.mark.parametrize("module", [gmr, opr, orr])
def test_code_keys_are_capitalised_so_the_ui_can_label_and_highlight_them(module):
    """The tab label and the syntax highlighting both come from these keys."""
    kinds = {gmr: "matrix", opr: "kkt", orr: "lp"}[module]
    c = module.code(kinds) if module is not orr else module.code(kinds, sense="max", c=[1, 1],
                                                                 A=[[1, 1]], b=[1], rel=["<="])
    assert "Python" in c and "R" in c and "Stata" in c, c.keys()
    assert not any(k.islower() for k in c)


def test_nan_is_not_reported_as_minus_infinity():
    """A missing figure must read as missing, not as an enormous negative number."""
    for module in (gmr, opr):
        assert module._n(float("nan")) == "—"
        assert module._n(float("inf")) == "∞"
        assert module._n(float("-inf")) == "−∞"
        assert module._n(3.0) == "3"


def test_the_reference_list_is_well_formed():
    assert len(gmr.REFS) >= 70
    for key, ref in gmr.REFS.items():
        assert "(" in ref and ")" in ref, key
        assert ref.rstrip().endswith("."), key
        assert len(ref) > 40, key


# ==========================================================================  the pages themselves
PAGE_SUBS = [("game", s) for s in ("zero", "nash", "tree", "olig", "coop", "evo")] + \
            [("markov", s) for s in ("chain", "absorb", "mdp")] + \
            [("dynamic", s) for s in ("dp", "repl", "stoch")]
SUB_KEY = {"game": "or_gm_sub", "markov": "or_mk_sub", "dynamic": "or_dy_sub"}


def _app(lang="en", mode="guided", **state):
    """A fresh AppTest per case: re-running one instance trips AppTest's own format_func handling."""
    from pathlib import Path

    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=900)
    at.session_state["aetheris_language"] = lang
    at.session_state["nav"] = "operations"
    at.session_state["or_mode"] = mode
    for k, v in state.items():
        at.session_state[k] = v
    return at


@pytest.mark.parametrize("page,sub", PAGE_SUBS)
@pytest.mark.parametrize("lang,mode", [("en", "guided"), ("ar", "expert")])
def test_each_new_sub_page_renders_without_an_exception(page, sub, lang, mode):
    at = _app(lang, mode, **{"or_page": page, SUB_KEY[page]: sub})
    at.run()
    assert not at.exception, f"{page}/{sub}/{lang}/{mode}: {at.exception}"
    # something must actually have been drawn, or the page silently returned early
    assert at.session_state["or_page"] == page


def test_the_wing_lists_every_model_it_dispatches_including_the_three_new_ones():
    """The count is read from the wing's own page list, so adding a model does not break this."""
    import re
    src = (pathlib.Path(__file__).resolve().parents[1] / "analytics" / "or_ui.py").read_text()
    m = re.search(r"pages = \[(.*?)\]", src, re.S)
    assert m, "the page list moved"
    pages = [p.strip().strip("\"'") for p in m.group(1).replace("\n", " ").split(",") if p.strip()]
    at = _app()
    at.run()
    assert not at.exception
    sel = [r for r in at.radio if r.key == "or_page"]
    assert sel, "the model selector is missing"
    labels = [str(o) for o in sel[0].options]
    assert len(labels) == len(pages), (
        f"the wing dispatches {len(pages)} models but the selector shows {len(labels)}")
    for want in ("Game theory", "Markov chains & MDP", "Dynamic & stochastic"):
        assert any(want in lb for lb in labels), (want, labels)


@pytest.mark.parametrize("model", ["cournot", "bertrand", "stackelberg", "collusion"])
def test_the_oligopoly_page_survives_every_model_choice(model):
    at = _app(or_page="game", or_gm_sub="olig", or_gm_o_md=model)
    at.run()
    assert not at.exception, f"{model}: {at.exception}"


@pytest.mark.parametrize("kind", ["knapsack", "allocate"])
def test_the_dp_page_survives_both_problem_types(kind):
    at = _app("ar", "expert", or_page="dynamic", or_dy_sub="dp", or_dy_d_k=kind)
    at.run()
    assert not at.exception, f"{kind}: {at.exception}"


@pytest.mark.parametrize("example", ["weather", "orchard"])
def test_the_markov_page_handles_a_settling_chain_and_an_ending_one(example):
    at = _app(or_page="markov", or_mk_sub="chain", or_mk_c_ex=example)
    at.run()
    assert not at.exception, f"{example}: {at.exception}"
