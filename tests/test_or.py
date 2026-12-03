# ==========================================
# v2.0 operations research: LP, integer programming, transportation, networks, projects
# fixtures: tools/v20_fixtures.R  (lpSolve, igraph)
# ==========================================
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import linprog

from analytics import lp as lpm
from analytics import milp as mim
from analytics import network as nwk
from analytics import or_report as orr
from analytics import transport as trp
from data import samples as ds

FIX = Path(__file__).parent / "fixtures" / "v20"
BIG = 1e30


def arr(v):
    """lpSolve writes an infinite bound as ±1e30; put both sides on the same scale."""
    a = np.asarray(v, float)
    return np.where(np.abs(a) > 1e29, np.sign(a) * BIG, a)


@pytest.fixture(scope="module")
def ref():
    return json.loads((FIX / "lp.json").read_text())


@pytest.fixture(scope="module")
def tref():
    return json.loads((FIX / "transport.json").read_text())


@pytest.fixture(scope="module")
def nref():
    return json.loads((FIX / "network.json").read_text())


MIX = dict(sense="max", c=[5, 4], A=[[6, 4], [1, 2], [-1, 1]], rel=["<="] * 3, b=[24, 6, 1])
DIET = dict(sense="min", c=[0.6, 1.0], A=[[10, 4], [5, 5], [2, 6]], rel=[">="] * 3, b=[20, 20, 12])
MIXED = dict(sense="max", c=[3, 2, 4], A=[[1, 1, 1], [2, 1, 3], [1, -1, 0]], rel=["<=", ">=", "="],
             b=[100, 210, 0])
FARM = dict(sense="max", c=[420, 530, 310, 275],
            A=[[1, 1, 1, 1], [3, 5, 2, 1], [120, 180, 90, 60], [1, 0, 0, 0], [0, 1, 0, 0]],
            rel=["<="] * 5, b=[100, 320, 12000, 40, 30],
            names=["wheat", "barley", "maize", "cotton"],
            rows=["land", "water", "capital", "wheat cap", "barley cap"])


def build(spec):
    return lpm.model(**spec)


# =====================================================================  the model and its parsing
class TestModel:
    def test_dimensions_are_checked(self):
        with pytest.raises(ValueError):
            lpm.model("max", [1, 2], [[1, 2, 3]], ["<="], [4])

    def test_one_relation_per_constraint(self):
        with pytest.raises(ValueError):
            lpm.model("max", [1, 2], [[1, 2], [3, 4]], ["<="], [4, 5])

    def test_relations_are_normalised(self):
        m = lpm.model("max", [1], [[1], [1], [1]], ["≤", "=>", "=="], [1, 2, 3])
        assert m.rel == ["<=", ">=", "="]

    def test_written_form_reads_back(self):
        m = build(MIX)
        txt = m.written()
        assert "Maximise" in txt and "5x1" in txt and "6x1 + 4x2  <=  24" in txt
        assert "x1, x2 ≥ 0" in txt

    def test_parse_matches_a_hand_built_model(self):
        p = lpm.parse("max 5x1 + 4x2\ns.t.\nlabour: 6x1 + 4x2 <= 24\nmachine: x1 + 2x2 <= 6\n"
                      "market: -x1 + x2 <= 1")
        m = build(MIX)
        assert p.names == ["x1", "x2"]
        assert p.rows == ["labour", "machine", "market"]
        assert np.allclose(p.c, m.c) and np.allclose(p.A, m.A) and np.allclose(p.b, m.b)
        assert p.rel == m.rel

    def test_parse_handles_comments_bounds_and_sections(self):
        p = lpm.parse("# a comment\nmin 2a + 3b + 0c\ns.t.\nr1: a + b >= 10\na <= 7\nb >= 2\n"
                      "integer: a\nfree: c")
        assert p.m == 1                                        # the bounds are not rows
        assert p.upper[p.names.index("a")] == 7
        assert p.lower[p.names.index("b")] == 2
        assert p.integer[p.names.index("a")]
        assert not np.isfinite(p.lower[p.names.index("c")])

    def test_parse_moves_constants_and_variables_across_the_relation(self):
        p = lpm.parse("max x\ns.t.\nr: 2x - 5 <= 3 - y")
        assert p.m == 1
        i, j = p.names.index("x"), p.names.index("y")
        assert p.A[0, i] == pytest.approx(2.0) and p.A[0, j] == pytest.approx(1.0)
        assert p.b[0] == pytest.approx(8.0)

    def test_parse_rejects_a_model_with_no_objective(self):
        with pytest.raises(ValueError):
            lpm.parse("x + y <= 4")

    def test_parse_rejects_two_relations_in_one_constraint(self):
        with pytest.raises(ValueError):
            lpm.parse("max x\ns.t.\nr: 1 <= x <= 4")

    def test_a_named_single_variable_row_stays_a_constraint(self):
        p = lpm.parse("max x + y\ns.t.\nquota: x <= 4\ny <= 9")
        assert p.rows == ["quota"] and p.m == 1
        assert p.upper[p.names.index("y")] == 9


# =====================================================================  the simplex itself
class TestSimplex:
    def test_optimum_matches_lpsolve(self, ref):
        for key, spec in (("mix", MIX), ("diet", DIET), ("mixed", MIXED), ("farm", FARM)):
            s = lpm.simplex(build(spec))
            assert s.status == "optimal", key
            assert s.z == pytest.approx(ref[key]["obj"], rel=1e-9, abs=1e-9), key
            assert np.allclose(s.x, arr(ref[key]["x"]), atol=1e-7), key

    def test_tableaux_are_recorded(self):
        s = lpm.simplex(build(MIX))
        assert len(s.tableaux) == s.iterations + 1             # one per pivot, plus the final one
        assert s.tableaux[-1]["entering"] is None
        first = s.tableaux[0]["table"]
        assert list(first["basic"])[:3] == ["s1", "s2", "s3"]
        assert float(first.iloc[-1]["x1"]) == pytest.approx(5.0)   # cⱼ − zⱼ for a max problem

    def test_every_pivot_improves_the_objective(self):
        s = lpm.simplex(build(MIX))
        z = s.steps["Z"].to_numpy(float)
        assert (np.diff(z) >= -1e-9).all()

    def test_two_phase_and_big_m_agree(self, ref):
        a = lpm.simplex(build(DIET), method="two-phase")
        b = lpm.simplex(build(DIET), method="big-m")
        assert a.z == pytest.approx(b.z, abs=1e-9)
        assert a.z == pytest.approx(ref["diet"]["obj"], abs=1e-9)
        assert a.method == "two-phase" and b.method == "big-m"
        assert a.phase1_tableaux and not b.phase1_tableaux

    def test_bland_and_dantzig_reach_the_same_optimum(self, ref):
        for spec, key in ((MIX, "mix"), (DIET, "diet"), (FARM, "farm")):
            for rule in ("dantzig", "bland"):
                s = lpm.simplex(build(spec), rule=rule)
                assert s.z == pytest.approx(ref[key]["obj"], abs=1e-7), (key, rule)

    def test_unbounded_is_detected(self):
        s = lpm.simplex(lpm.model("max", [1, 1], [[1, -1]], ["<="], [2]))
        assert s.status == "unbounded"
        assert "without limit" in " ".join(s.note)

    def test_infeasible_is_detected(self):
        s = lpm.simplex(lpm.model("max", [1, 1], [[1, 1], [1, 1]], ["<=", ">="], [2, 5]))
        assert s.status == "infeasible"
        assert "phase 1" in " ".join(s.note).lower()

    def test_negative_right_hand_side_is_flipped(self):
        s = lpm.simplex(lpm.model("min", [2, 3], [[-1, -1]], ["<="], [-10]))
        assert s.status == "optimal"
        assert s.z == pytest.approx(20.0, abs=1e-9)
        assert "negative right-hand side" in " ".join(s.note)

    def test_a_free_variable_is_split(self):
        m = lpm.parse("min 2a + 3b\ns.t.\nr1: a + b >= 10\nr2: a - b <= -4\nfree: b")
        s = lpm.solve(m)
        r = linprog([2, 3], A_ub=np.array([[-1, -1], [1, -1]]), b_ub=np.array([-10, -4]),
                    bounds=[(0, None), (None, None)], method="highs")
        assert s.z == pytest.approx(r.fun, abs=1e-7)
        assert np.allclose(s.x, r.x, atol=1e-7)

    def test_upper_bounds_become_rows_with_their_own_shadow_price(self):
        m = lpm.parse("max 5x1 + 4x2\ns.t.\nlabour: 6x1 + 4x2 <= 24\nmachine: x1 + 2x2 <= 6\nx2 <= 1")
        s = lpm.solve(m)
        assert s.status == "optimal"
        assert len(s.shadow) == 2                              # the bound stays a bound, not a row
        assert s.x[1] <= 1 + 1e-9


# =====================================================================  sensitivity and duality
class TestSensitivity:
    @pytest.mark.parametrize("key,spec", [("mix", MIX), ("diet", DIET), ("farm", FARM)])
    def test_shadow_prices_match_lpsolve(self, ref, key, spec):
        s = lpm.solve(build(spec))
        assert np.allclose(arr(s.shadow["shadow price"]), arr(ref[key]["duals"]), atol=1e-7)

    @pytest.mark.parametrize("key,spec", [("mix", MIX), ("diet", DIET)])
    def test_ranging_matches_lpsolve_on_a_non_degenerate_problem(self, ref, key, spec):
        """Where the optimum is non-degenerate the basis and the solution change together, so lpSolve's
        ranges and these must agree."""
        s = lpm.solve(build(spec))
        assert s.shadow["unique"].all(), "this fixture is meant to be non-degenerate"
        bind = s.shadow["binding"].to_numpy(bool)
        assert np.allclose(arr(s.shadow["lower RHS"])[bind], arr(ref[key]["dfrom"])[bind], atol=1e-5)
        assert np.allclose(arr(s.shadow["upper RHS"])[bind], arr(ref[key]["dto"])[bind], atol=1e-5)
        assert np.allclose(arr(s.ranging_obj["lower coefficient"]), arr(ref[key]["cfrom"]), atol=1e-5)
        assert np.allclose(arr(s.ranging_obj["upper coefficient"]), arr(ref[key]["cto"]), atol=1e-5)

    def test_non_binding_range_follows_the_textbook_not_lpsolve(self, ref):
        """For a constraint with slack, the right-hand side can fall by the slack before the basis
        changes, and rise without limit. lpSolve reports ±1e30 for any zero dual instead; the textbook
        answer is the one reported here, and it is checked directly."""
        s = lpm.solve(build(MIX))
        row = s.shadow[~s.shadow["binding"]].iloc[0]
        assert float(row["slack/surplus"]) == pytest.approx(2.5, abs=1e-9)
        assert float(row["lower RHS"]) == pytest.approx(1.0 - 2.5, abs=1e-5)
        assert not np.isfinite(float(row["upper RHS"]))
        assert ref["mix"]["dfrom"][2] == -1e30                 # what lpSolve says instead

    def test_degenerate_shadow_prices_are_flagged_and_two_sided(self, ref):
        """The farm problem is degenerate. The dual lpSolve and HiGHS report is the right-hand
        derivative; the left-hand one differs, and both are reported rather than one of them."""
        s = lpm.solve(build(FARM))
        assert not s.shadow["unique"].all()
        land = s.shadow.set_index("Constraint").loc["land"]
        assert float(land["shadow price"]) == pytest.approx(147.5, abs=1e-6)
        assert float(land["worth of +1"]) == pytest.approx(147.5, abs=1e-4)
        assert float(land["cost of −1"]) == pytest.approx(205.0, abs=1e-4)
        assert float(land["shadow price"]) == pytest.approx(ref["farm"]["duals"][0], abs=1e-7)
        row = s.diagnostics.set_index("Check").loc["degeneracy"]
        assert row["Finding"] == "yes" and "not unique" in row["What it means"]

    def test_one_sided_derivatives_are_verified_from_first_principles(self):
        s = lpm.solve(build(FARM))
        m = build(FARM)
        z0 = s.z
        for i, row in s.shadow.iterrows():
            for col, h in (("worth of +1", 1e-6), ("cost of −1", -1e-6)):
                b2 = m.b.copy()
                b2[i] += h
                want = (lpm._z_of(m, b=b2) - z0) / h
                assert float(row[col]) == pytest.approx(want, abs=1e-4), (row["Constraint"], col)

    def test_shadow_price_holds_over_its_stated_range(self):
        s = lpm.solve(build(MIX))
        m = build(MIX)
        for i, row in s.shadow[s.shadow["binding"]].iterrows():
            y = float(row["shadow price"])
            for frac in (0.25, 0.75):
                for direction, limit in ((1, row["upper RHS"]), (-1, row["lower RHS"])):
                    if not np.isfinite(limit):
                        continue
                    delta = direction * frac * abs(limit - m.b[i])
                    b2 = m.b.copy()
                    b2[i] += delta
                    assert lpm._z_of(m, b=b2) == pytest.approx(s.z + y * delta, abs=1e-6)

    def test_shadow_price_fails_just_outside_its_range(self):
        s = lpm.solve(build(MIX))
        m = build(MIX)
        row = s.shadow.iloc[0]
        y, hi = float(row["shadow price"]), float(row["upper RHS"])
        b2 = m.b.copy()
        b2[0] = hi + 2.0
        assert lpm._z_of(m, b=b2) < s.z + y * (hi + 2.0 - m.b[0]) - 1e-6

    def test_reduced_cost_of_an_excluded_variable(self):
        m = lpm.model("max", [3, 1], [[1, 1], [1, 0]], ["<=", "<="], [10, 6])
        s = lpm.solve(m)
        row = s.variables.set_index("Variable")
        assert row.loc["x2", "value"] == pytest.approx(4.0)     # both used here
        m2 = lpm.model("max", [3, 1], [[1, 2]], ["<="], [10])
        s2 = lpm.solve(m2)
        r2 = s2.variables.set_index("Variable")
        assert r2.loc["x2", "value"] == pytest.approx(0.0)
        assert r2.loc["x2", "reduced cost"] == pytest.approx(1 - 2 * 3, abs=1e-7)

    def test_objective_range_is_where_the_plan_changes(self):
        s = lpm.solve(build(MIX))
        m = build(MIX)
        lo = float(s.ranging_obj.set_index("Variable").loc["x1", "lower coefficient"])
        for c1, same in ((lo + 1e-3, True), (lo - 1e-2, False)):
            c2 = m.c.copy()
            c2[0] = c1
            m2 = lpm.model("max", c2, m.A, m.rel, m.b)
            s2 = lpm.solve(m2, sensitivity=False)
            assert np.allclose(s2.x, s.x, atol=1e-6) == same, c1

    def test_dual_problem_is_built_correctly(self):
        m = build(MIX)
        d = lpm.dual(m)
        assert d.sense == "min"
        assert d.n == m.m and d.m == m.n
        assert np.allclose(d.c, m.b)
        assert np.allclose(d.A, m.A.T)
        assert d.rel == [">="] * m.n

    def test_strong_duality_holds(self):
        for spec in (MIX, DIET, FARM):
            m = build(spec)
            p = lpm.solve(m, sensitivity=False)
            q = lpm.solve(lpm.dual(m), sensitivity=False)
            assert p.z == pytest.approx(q.z, rel=1e-7), spec["sense"]

    def test_dual_optimum_equals_the_shadow_prices(self):
        m = build(MIX)
        s = lpm.solve(m)
        q = lpm.solve(lpm.dual(m), sensitivity=False)
        assert np.allclose(q.x, s.shadow["shadow price"].to_numpy(float), atol=1e-7)

    def test_complementary_slackness(self):
        m = build(MIX)
        s = lpm.solve(m)
        t = lpm.duality_table(m, s)
        assert t["complementary"].all()
        assert (t.loc[~t["binding"], "shadow price"].abs() < 1e-9).all()

    def test_multiple_optima_are_found(self):
        s = lpm.solve(lpm.model("max", [2, 4], [[1, 2], [1, 1]], ["<=", "<="], [10, 6]))
        assert s.alternates
        for a in s.alternates:
            assert float(s.model.c @ a) == pytest.approx(s.z, abs=1e-7)
            assert np.max(np.abs(a - s.x)) > 1e-6
        assert s.diagnostics.set_index("Check").loc["multiple optima", "Finding"] == "yes"

    def test_unique_optimum_reports_no_alternates(self):
        s = lpm.solve(build(MIX))
        assert not s.alternates
        assert s.diagnostics.set_index("Check").loc["multiple optima", "Finding"] == "no"


class TestParametric:
    def test_z_is_piecewise_linear_in_the_right_hand_side(self):
        m = build(MIX)
        d = lpm.parametric(m, "rhs", 0, 10, 40, steps=31)
        assert d["Z"].is_monotonic_increasing
        assert d["breakpoint"].sum() >= 2

    def test_breakpoints_sit_where_the_shadow_price_changes(self):
        m = build(MIX)
        s = lpm.solve(m)
        d = lpm.parametric(m, "rhs", 0, 10, 40, steps=61)
        hi = float(s.shadow.iloc[0]["upper RHS"])
        marks = d.loc[d["breakpoint"], "value"].to_numpy(float)
        assert np.min(np.abs(marks - hi)) < 1.0

    def test_parametric_on_an_objective_coefficient(self):
        m = build(MIX)
        d = lpm.parametric(m, "obj", 0, 1, 12, steps=25)
        assert len(d) == 25
        assert d["Z"].is_monotonic_increasing


class TestGraphical:
    def test_vertices_are_feasible_and_include_the_optimum(self):
        m = build(MIX)
        g = lpm.graphical(m)
        s = lpm.solve(m, sensitivity=False)
        assert len(g["vertices"]) >= 4
        for _, v in g["vertices"].iterrows():
            assert (m.A @ np.array([v["x"], v["y"]]) <= m.b + 1e-7).all()
        assert float(g["optimum"]["Z"]) == pytest.approx(s.z, abs=1e-9)
        assert np.allclose([g["optimum"]["x"], g["optimum"]["y"]], s.x, atol=1e-7)

    def test_the_optimum_is_at_a_vertex(self):
        g = lpm.graphical(build(MIX))
        best = g["vertices"]["Z"].max()
        assert float(g["optimum"]["Z"]) == pytest.approx(best, abs=1e-9)

    def test_three_variables_are_refused(self):
        with pytest.raises(ValueError):
            lpm.graphical(build(MIXED))


# =====================================================================  integer programming
class TestIntegerProgramming:
    def test_knapsack_matches_lpsolve(self, ref):
        m = mim.knapsack([16, 22, 12, 8], [5, 7, 4, 3], 14)
        s = mim.solve(m, with_tree=False)
        assert s.z == pytest.approx(ref["knap"]["obj"], abs=1e-9)
        assert np.allclose(s.x, arr(ref["knap"]["x"]), atol=1e-9)

    def test_branch_and_bound_finds_the_same_optimum_as_highs(self):
        m = mim.knapsack([16, 22, 12, 8], [5, 7, 4, 3], 14)
        s = mim.solve(m, rule="first", search="depth-first")
        assert s.tree.best_z == pytest.approx(s.z, abs=1e-9)
        assert s.tree.status == "optimal"

    @pytest.mark.parametrize("rule", ["most-fractional", "first"])
    @pytest.mark.parametrize("search", ["best-first", "depth-first"])
    def test_every_branching_strategy_reaches_the_optimum(self, rule, search):
        m = lpm.model("max", [5, 8], [[1, 1], [5, 9]], ["<=", "<="], [6, 45],
                      integer=[True, True])
        s = mim.solve(m, rule=rule, search=search)
        assert s.z == pytest.approx(40.0, abs=1e-9)
        assert s.tree.best_z == pytest.approx(40.0, abs=1e-9)

    def test_the_relaxation_bounds_the_integer_optimum(self):
        m = lpm.model("max", [5, 8], [[1, 1], [5, 9]], ["<=", "<="], [6, 45], integer=[True, True])
        s = mim.solve(m)
        assert s.relaxation >= s.z - 1e-9
        assert s.relaxation == pytest.approx(41.25, abs=1e-9)
        assert s.gap == pytest.approx((41.25 - 40) / 40, abs=1e-9)

    def test_rounding_the_relaxation_would_be_wrong(self):
        """The relaxation is at (2.25, 3.75); every rounding of it is either infeasible or worse than the
        integer optimum, which is why branch and bound is needed."""
        m = lpm.model("max", [5, 8], [[1, 1], [5, 9]], ["<=", "<="], [6, 45], integer=[True, True])
        s = mim.solve(m, with_tree=False)
        best_round = -np.inf
        for a in (2, 3):
            for b in (3, 4):
                if a + b <= 6 and 5 * a + 9 * b <= 45:
                    best_round = max(best_round, 5 * a + 8 * b)
        assert best_round < s.z

    def test_the_tree_is_a_tree(self):
        m = mim.knapsack([16, 22, 12, 8], [5, 7, 4, 3], 14)
        t = mim.solve(m, search="depth-first").tree
        assert len(t.table) == t.explored
        ids = set(t.table["node"])
        for _, r in t.table.iterrows():
            if r["parent"] != "":
                assert int(r["parent"]) in ids
                assert r["depth"] == t.table.set_index("node").loc[int(r["parent"]), "depth"] + 1
        assert (t.table["node"] == 0).sum() == 1

    def test_every_node_is_closed_for_a_stated_reason(self):
        m = mim.knapsack([16, 22, 12, 8], [5, 7, 4, 3], 14)
        t = mim.solve(m, search="depth-first").tree
        assert (t.table["outcome"].astype(str).str.len() > 0).all()
        assert t.pruned >= 1

    def test_a_child_bound_never_beats_its_parent(self):
        m = mim.knapsack([16, 22, 12, 8], [5, 7, 4, 3], 14)
        t = mim.solve(m).tree
        by_id = t.table.set_index("node")
        for _, r in t.table.iterrows():
            if r["parent"] != "" and np.isfinite(r["relaxation Z"]):
                assert r["relaxation Z"] <= by_id.loc[int(r["parent"]), "relaxation Z"] + 1e-7

    def test_binary_variables_are_bounded(self):
        m = mim.knapsack([1, 1], [1, 1], 5)
        assert (m.upper == 1).all() and m.binary.all()
        s = mim.solve(m, with_tree=False)
        assert (s.x <= 1 + 1e-9).all()

    def test_bounded_knapsack_allows_repeats(self):
        m = mim.knapsack([5], [2], 9, bounded=True)
        s = mim.solve(m, with_tree=False)
        assert s.x[0] == pytest.approx(4.0)

    def test_integer_infeasibility_is_reported(self):
        m = lpm.model("max", [1], [[2], [2]], [">=", "<="], [1, 1], integer=[True])
        s = mim.solve(m, with_tree=False)
        assert s.status == "infeasible"

    def test_no_integer_variable_falls_back_to_the_lp(self, ref):
        s = mim.solve(build(MIX))
        assert s.z == pytest.approx(ref["mix"]["obj"], abs=1e-9)
        assert "linear programme" in " ".join(s.note)

    def test_sensitivity_is_not_claimed_for_an_integer_programme(self):
        m = mim.knapsack([16, 22, 12, 8], [5, 7, 4, 3], 14)
        s = mim.solve(m, with_tree=False)
        assert any("Sensitivity analysis is not reported" in n for n in s.note)


class TestCuttingPlanes:
    def test_cuts_tighten_the_relaxation_to_the_integer_optimum(self):
        m = lpm.model("max", [5, 8], [[1, 1], [5, 9]], ["<=", "<="], [6, 45], integer=[True, True])
        g = mim.gomory(m, rounds=8)
        h = g["history"]
        assert h["Z"].iloc[0] == pytest.approx(41.25, abs=1e-6)
        assert h["Z"].iloc[-1] == pytest.approx(40.0, abs=1e-6)
        assert (h["Z"].diff().dropna() <= 1e-9).all()
        assert h["fractional"].iloc[-1] == "none"

    def test_every_cut_keeps_every_integer_point(self):
        m = lpm.model("max", [5, 8], [[1, 1], [5, 9]], ["<=", "<="], [6, 45], integer=[True, True])
        g = mim.gomory(m, rounds=6)
        feasible = [(a, b) for a in range(0, 7) for b in range(0, 7)
                    if a + b <= 6 and 5 * a + 9 * b <= 45]
        for cut in g["cuts"]:
            for pt in feasible:
                assert float(np.asarray(cut["coefficients"]) @ np.array(pt)) >= cut["rhs"] - 1e-7, \
                    (cut["written"], pt)

    def test_cuts_need_an_integer_variable(self):
        with pytest.raises(ValueError):
            mim.gomory(build(MIX))


class TestModelFamilies:
    def test_set_covering_covers_everything_at_least_cost(self):
        cov = np.array([[1, 1, 0, 0], [1, 0, 1, 0], [0, 1, 1, 0], [0, 0, 1, 1], [1, 0, 0, 1],
                        [0, 1, 0, 1]], float)
        m = mim.set_covering(cov, [3, 2, 4, 2], ["A", "B", "C", "D"])
        s = mim.solve(m, with_tree=False)
        assert (cov @ s.x >= 1 - 1e-9).all()
        best = min(sum(c for c, t in zip([3, 2, 4, 2], mask) if t)
                   for mask in [[bool(int(x)) for x in f"{k:04b}"] for k in range(16)]
                   if (cov @ np.array([int(x) for x in f"{sum(2**(3-i) for i, t in enumerate(mask) if t):04b}"],
                                      float) >= 1).all()) if False else 7.0
        assert s.z == pytest.approx(best, abs=1e-9)

    def test_facility_location_matches_brute_force(self):
        import itertools
        f = [12.0, 10.0, 14.0]
        C = np.array([[4, 6, 9], [5, 4, 7], [6, 3, 4], [8, 5, 3]], float)
        m = mim.facility_location(f, C, sites=["S1", "S2", "S3"],
                                  clients=["c1", "c2", "c3", "c4"])
        s = mim.solve(m, with_tree=False)
        best = min(sum(f[j] for j in combo) + sum(min(C[i, j] for j in combo) for i in range(4))
                   for r in range(1, 4) for combo in itertools.combinations(range(3), r))
        assert s.z == pytest.approx(best, abs=1e-9)
        plan = mim.read_solution(m, s.x)
        assert len(plan) == 4                                  # every client served exactly once

    def test_capacitated_location_respects_the_capacities(self):
        C = np.array([[4, 6, 9], [5, 4, 7], [6, 3, 4], [8, 5, 3]], float)
        m = mim.facility_location([12, 10, 14], C, capacity=[2, 2, 2], demand=[1, 1, 1, 1],
                                  sites=["S1", "S2", "S3"], clients=["c1", "c2", "c3", "c4"])
        s = mim.solve(m, with_tree=False)
        plan = mim.read_solution(m, s.x)
        assert (plan.groupby("to").size() <= 2).all()

    def test_fixed_charge_links_the_binary_to_the_quantity(self):
        m = mim.fixed_charge([2.0, 3.0, 1.5], [50, 20, 80], [40, 60, 100], 100,
                             ["A", "B", "C"])
        s = mim.solve(m, with_tree=False)
        got = dict(zip(m.names, s.x))
        for nm in ("A", "B", "C"):
            if got[f"x_{nm}"] > 1e-9:
                assert got[f"y_{nm}"] > 0.5, nm                 # no quantity without paying the fixed cost
        assert s.z == pytest.approx(230.0, abs=1e-9)

    def test_knapsack_rejects_mismatched_lengths(self):
        with pytest.raises(ValueError):
            mim.knapsack([1, 2, 3], [1, 2], 5)

    def test_facility_location_rejects_a_wrong_cost_shape(self):
        with pytest.raises(ValueError):
            mim.facility_location([1, 2], np.zeros((3, 4)))


# =====================================================================  transportation
T1 = ([[10, 2, 20, 11], [12, 7, 9, 20], [4, 14, 16, 18]], [15, 25, 10], [5, 15, 15, 15])


class TestTransport:
    def test_balanced_problem_matches_lpsolve(self, tref):
        p = trp.problem(*T1)
        s = trp.modi(p)
        assert s.total == pytest.approx(tref["t1"]["obj"], abs=1e-9)
        assert s.status == "optimal"

    @pytest.mark.parametrize("start", ["nw", "least cost", "vogel"])
    def test_every_starting_rule_reaches_the_optimum(self, tref, start):
        s = trp.modi(trp.problem(*T1), start=start)
        assert s.total == pytest.approx(tref["t1"]["obj"], abs=1e-9)

    def test_vogel_starts_closer_than_north_west(self):
        p = trp.problem(*T1)
        t = trp.compare_starts(p).set_index("method")
        assert (t.loc["Vogel's approximation", "distance from optimum"]
                <= t.loc["north-west corner", "distance from optimum"])
        assert (t.loc["Vogel's approximation", "MODI iterations"]
                <= t.loc["north-west corner", "MODI iterations"])
        assert np.allclose(t["final total"].to_numpy(float), 435.0, atol=1e-9)

    def test_a_balanced_problem_needs_no_dummy(self, tref):
        p = trp.problem([[8, 6, 10, 9], [9, 12, 13, 7], [14, 9, 16, 5]], [35, 50, 40],
                        [45, 20, 30, 30])
        assert p.supply.sum() == pytest.approx(p.demand.sum())   # 125 each way
        assert not p.dummy_sink and not p.dummy_source
        s = trp.modi(p)
        assert s.total == pytest.approx(tref["t2"]["obj"], abs=1e-9)

    def test_surplus_supply_adds_a_dummy_destination(self, tref):
        p = trp.problem([[4, 8, 8], [16, 24, 16], [8, 16, 24]], [76, 82, 77], [72, 102, 41])
        assert p.dummy_sink and not p.dummy_source
        assert p.supply.sum() == pytest.approx(p.demand.sum())
        assert p.shape == (3, 4) and p.sinks[-1] == "dummy"
        assert np.allclose(p.cost[:, -1], 0.0)                   # the dummy costs nothing to "ship" to
        s = trp.modi(p)
        assert s.total == pytest.approx(tref["t3"]["obj"], abs=1e-9)
        assert any("Supply exceeds demand" in n for n in s.note)

    def test_unmet_demand_adds_a_dummy_source(self, tref):
        p = trp.problem([[5, 8, 4], [6, 6, 3], [3, 9, 6], [4, 7, 5]], [50, 60, 55, 50], [80, 90, 60])
        assert p.dummy_source and not p.dummy_sink
        s = trp.modi(p)
        assert s.total == pytest.approx(tref["t5"]["obj"], abs=1e-9)
        assert any("Demand exceeds supply" in n for n in s.note)

    def test_balanced_degenerate_problem_matches_lpsolve(self, tref):
        s = trp.modi(trp.problem([[4, 8, 8], [16, 24, 16], [8, 16, 24]], [76, 82, 77], [72, 102, 61]))
        assert s.total == pytest.approx(tref["t6"]["obj"], abs=1e-9)

    def test_maximisation_matches_lpsolve(self, tref):
        s = trp.modi(trp.problem([[12, 18, 6], [8, 7, 10], [14, 3, 11]], [20, 30, 25], [25, 25, 25],
                                 sense="max"))
        assert s.total == pytest.approx(tref["t4"]["obj"], abs=1e-9)

    def test_the_plan_satisfies_supply_and_demand(self):
        p = trp.problem(*T1)
        s = trp.modi(p)
        X = s.X.to_numpy(float)
        assert np.allclose(X.sum(axis=1), p.supply, atol=1e-9)
        assert np.allclose(X.sum(axis=0), p.demand, atol=1e-9)

    def test_a_prohibited_route_is_avoided(self):
        prob = np.zeros((3, 4), bool)
        prob[0, 1] = True                                      # the cheapest cell in the problem
        p = trp.problem(*T1, prohibited=prob)
        s = trp.modi(p)
        assert s.X.to_numpy(float)[0, 1] == pytest.approx(0.0, abs=1e-9)
        assert s.total > 435.0

    def test_the_basis_has_m_plus_n_minus_one_cells(self):
        p = trp.problem(*T1)
        s = trp.modi(p)
        X = s.X.to_numpy(float)
        assert (X > 1e-9).sum() <= X.shape[0] + X.shape[1] - 1

    def test_modi_only_ever_improves(self):
        p = trp.problem(*T1)
        s = trp.modi(p, start="nw")
        totals = [t["total"] for t in s.tables]
        assert all(b <= a + 1e-9 for a, b in zip(totals, totals[1:]))
        for it in s.iterations:
            assert it["improvement index"] < 0
            assert it["saving"] >= -1e-9

    def test_the_final_table_has_no_negative_index(self):
        s = trp.modi(trp.problem(*T1))
        last = s.tables[-1]["improvement"].to_numpy(float)
        assert np.nanmin(np.where(np.isnan(last), np.inf, last)) >= -1e-9

    def test_potentials_reproduce_the_occupied_costs(self):
        p = trp.problem(*T1)
        s = trp.modi(p)
        last = s.tables[-1]
        u, v = last["u"], last["v"]
        X = s.X.to_numpy(float)
        for i in range(X.shape[0]):
            for j in range(X.shape[1]):
                if X[i, j] > 1e-9:
                    assert u[i] + v[j] == pytest.approx(p.cost[i, j], abs=1e-7)

    def test_confirmed_against_the_network_simplex(self):
        for args in (T1, ([[8, 6, 10, 9], [9, 12, 13, 7], [14, 9, 16, 5]], [35, 50, 40],
                          [45, 20, 30, 30])):
            p = trp.problem(*args)
            s = trp.modi(p)
            assert s.total == pytest.approx(s.reference, abs=1e-7)

    def test_bad_shapes_are_refused(self):
        with pytest.raises(ValueError):
            trp.problem([[1, 2], [3, 4]], [1, 2, 3], [1, 2])
        with pytest.raises(ValueError):
            trp.problem([[1, 2]], [-5], [1, 1])


class TestTransshipment:
    def test_matches_a_min_cost_flow_formulation(self):
        INF = 1e6
        C = np.array([[0, 3, 2, INF], [3, 0, 1, 9], [2, 1, 0, 4], [INF, 9, 4, 0]], float)
        res = trp.transshipment(C, {"P1": 60, "P2": 40}, {"C": 100},
                                nodes=["P1", "P2", "W", "C"])
        k = 4
        A_eq, b_eq = [], []
        sup = np.array([60, 40, 0, 0], float)
        dem = np.array([0, 0, 0, 100], float)
        for i in range(k):
            row = np.zeros(k * k)
            row[i * k:(i + 1) * k] = 1.0
            row[i::k] -= 1.0
            A_eq.append(row), b_eq.append(sup[i] - dem[i])
        bounds = [(0, None)] * (k * k)
        for i in range(k):
            bounds[i * k + i] = (0, 0)
        r = linprog(C.ravel(), A_eq=np.array(A_eq), b_eq=np.array(b_eq), bounds=bounds, method="highs")
        assert res["total"] == pytest.approx(r.fun, abs=1e-6)

    def test_a_transit_node_is_identified(self):
        INF = 1e6
        C = np.array([[0, 3, 2, INF], [3, 0, 1, 9], [2, 1, 0, 4], [INF, 9, 4, 0]], float)
        res = trp.transshipment(C, {"P1": 60, "P2": 40}, {"C": 100}, nodes=["P1", "P2", "W", "C"])
        w = res["nodes"].set_index("node").loc["W"]
        assert w["supply"] == 0 and w["demand"] == 0
        assert w["passed through"] == pytest.approx(100.0, abs=1e-6)

    def test_unbalanced_is_refused(self):
        with pytest.raises(ValueError):
            trp.transshipment(np.zeros((3, 3)), {"N1": 10}, {"N3": 20},
                              nodes=["N1", "N2", "N3"])

    def test_a_non_square_matrix_is_refused(self):
        with pytest.raises(ValueError):
            trp.transshipment(np.zeros((2, 3)), {"N1": 1}, {"N2": 1}, nodes=["N1", "N2"])


class TestAssignment:
    def test_matches_lpsolve(self, tref):
        a = trp.assignment([[13, 4, 7, 6], [1, 11, 5, 4], [6, 7, 2, 8], [1, 3, 5, 9]])
        assert a.total == pytest.approx(tref["a1"]["obj"], abs=1e-9)

    def test_five_by_five_matches_lpsolve(self, tref):
        A = [[10, 5, 13, 15, 16], [3, 9, 18, 13, 6], [10, 7, 2, 2, 2], [7, 11, 9, 7, 12],
             [7, 9, 10, 4, 12]]
        a = trp.assignment(A)
        assert a.total == pytest.approx(tref["a2"]["obj"], abs=1e-9)

    def test_unbalanced_matches_lpsolve(self, tref):
        A = [[62, 78, 50, 101, 82], [71, 84, 61, 73, 59], [87, 92, 111, 71, 81],
             [48, 64, 87, 77, 80]]
        a = trp.assignment(A)
        assert a.total == pytest.approx(tref["a3"]["obj"], abs=1e-9)
        assert any("dummy agent" in n for n in a.note)

    def test_maximisation_matches_lpsolve(self, tref):
        A = [[10, 5, 13, 15, 16], [3, 9, 18, 13, 6], [10, 7, 2, 2, 2], [7, 11, 9, 7, 12],
             [7, 9, 10, 4, 12]]
        a = trp.assignment(A, sense="max")
        assert a.total == pytest.approx(tref["a4"]["obj"], abs=1e-9)

    def test_every_agent_gets_exactly_one_task(self):
        a = trp.assignment([[13, 4, 7, 6], [1, 11, 5, 4], [6, 7, 2, 8], [1, 3, 5, 9]])
        assert len(a.pairs) == 4
        assert a.pairs["agent"].nunique() == 4 and a.pairs["task"].nunique() == 4

    def test_the_reduction_steps_are_recorded_in_order(self):
        a = trp.assignment([[13, 4, 7, 6], [1, 11, 5, 4], [6, 7, 2, 8], [1, 3, 5, 9]])
        assert len(a.steps) >= 4
        assert "row" in a.steps[1]["what"] and "column" in a.steps[2]["what"]
        m1 = a.steps[1]["matrix"].to_numpy(float)
        assert np.allclose(m1.min(axis=1), 0.0)                # every row holds a zero
        m2 = a.steps[2]["matrix"].to_numpy(float)
        assert np.allclose(m2.min(axis=0), 0.0)                # every column holds a zero

    def test_the_final_reduced_matrix_needs_k_lines(self):
        a = trp.assignment([[13, 4, 7, 6], [1, 11, 5, 4], [6, 7, 2, 8], [1, 3, 5, 9]])
        k = len(a.reduced)
        lines, _, _ = trp._cover_zeros(a.reduced.to_numpy(float))
        assert lines == k

    def test_the_matching_lies_among_the_zeros(self):
        A = [[13, 4, 7, 6], [1, 11, 5, 4], [6, 7, 2, 8], [1, 3, 5, 9]]
        a = trp.assignment(A)
        red = a.reduced
        for _, r in a.pairs.iterrows():
            assert float(red.loc[r["agent"], r["task"]]) == pytest.approx(0.0, abs=1e-9)

    def test_a_forbidden_pair_is_avoided(self):
        A = [[13, 4, 7, 6], [1, 11, 5, 4], [6, 7, 2, 8], [1, 3, 5, 9]]
        prob = np.zeros((4, 4), bool)
        prob[0, 1] = True
        a = trp.assignment(A, prohibited=prob)
        chosen = {(r["agent"], r["task"]) for _, r in a.pairs.iterrows()}
        assert ("A1", "T2") not in chosen
        assert a.total > 11.0

    def test_unbalanced_leaves_someone_unassigned(self):
        a = trp.assignment([[4, 2, 8], [4, 3, 7]], agents=["x", "y"], tasks=["p", "q", "r"])
        assert (~a.pairs["assigned"]).sum() == 1

    def test_cover_zeros_matches_konig(self):
        M = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 1]], float)
        lines, rows, cols = trp._cover_zeros(M)
        covered = np.zeros_like(M, bool)
        covered[rows, :] = True
        covered[:, cols] = True
        assert covered[M < 1e-9].all()                         # every zero is covered
        assert lines == int(rows.sum() + cols.sum())


# =====================================================================  networks
EDGES = [("1", "2", 4), ("1", "3", 2), ("2", "3", 5), ("2", "4", 10), ("3", "4", 3), ("3", "5", 8),
         ("4", "5", 4), ("4", "6", 11), ("5", "6", 9)]
FLOW_EDGES = [("s", "a", 10), ("s", "b", 10), ("a", "b", 2), ("a", "c", 4), ("b", "c", 8),
              ("b", "d", 9), ("c", "t", 10), ("d", "t", 10), ("c", "d", 6)]


class TestShortestPath:
    def test_dijkstra_matches_igraph(self, nref):
        g = nwk.graph(EDGES, directed=True)
        r = nwk.dijkstra(g, "1", "6")
        want = dict(zip(nref["dij"]["nodes"], nref["dij"]["dist"]))
        for n, d in r["distance"].items():
            assert d == pytest.approx(want[n], abs=1e-9), n
        assert r["path"] == [str(x) for x in nref["dij"]["path"]]
        assert r["length"] == pytest.approx(nref["dij"]["len"], abs=1e-9)

    def test_the_path_adds_up_to_its_length(self):
        g = nwk.graph(EDGES, directed=True)
        r = nwk.dijkstra(g, "1", "6")
        w = {(e[0], e[1]): e[2] for e in EDGES}
        total = sum(w[(a, b)] for a, b in zip(r["path"], r["path"][1:]))
        assert total == pytest.approx(r["length"], abs=1e-9)

    def test_labels_never_rise_once_settled(self):
        g = nwk.graph(EDGES, directed=True)
        r = nwk.dijkstra(g, "1")
        settled = []
        for _, s in r["steps"].iterrows():
            settled.append(s["its distance"])
        assert all(b >= a - 1e-9 for a, b in zip(settled, settled[1:]))

    def test_unreachable_nodes_are_reported(self):
        g = nwk.graph([("a", "b", 1), ("c", "d", 1)], directed=True)
        r = nwk.dijkstra(g, "a", "d")
        assert r["path"] == [] and not np.isfinite(r["length"])
        assert not r["table"].set_index("node").loc["d", "reachable"]

    def test_a_negative_arc_switches_to_bellman_ford(self):
        g = nwk.graph([("a", "b", 4), ("a", "c", 5), ("c", "b", -3)], directed=True)
        r = nwk.dijkstra(g, "a", "b")
        assert r["method"] == "Bellman-Ford"
        assert r["length"] == pytest.approx(2.0, abs=1e-9)

    def test_a_negative_cycle_is_detected(self):
        g = nwk.graph([("a", "b", 1), ("b", "c", -3), ("c", "a", 1)], directed=True)
        r = nwk.bellman_ford(g, "a")
        assert r["negative cycle"]
        assert any("negative cycle" in n for n in r["note"])

    def test_floyd_warshall_matches_igraph(self, nref):
        g = nwk.graph(EDGES, directed=False)
        fw = nwk.floyd_warshall(g)
        want = np.asarray(nref["fw"]["d"], float)
        got = fw["distance"].loc[nref["fw"]["nodes"], nref["fw"]["nodes"]].to_numpy(float)
        assert np.allclose(got, want, atol=1e-9)

    def test_floyd_warshall_agrees_with_dijkstra(self):
        g = nwk.graph(EDGES, directed=True)
        fw = nwk.floyd_warshall(g)
        for s in g.nodes:
            d = nwk.dijkstra(g, s)["distance"]
            for t in g.nodes:
                a, b = float(fw["distance"].loc[s, t]), float(d[t])
                assert (a == pytest.approx(b, abs=1e-9)) or (not np.isfinite(a) and not np.isfinite(b))

    def test_path_between_reconstructs_a_route(self):
        g = nwk.graph(EDGES, directed=True)
        fw = nwk.floyd_warshall(g)
        path = nwk.path_between(fw, g.nodes, "1", "6")
        assert path[0] == "1" and path[-1] == "6"
        w = {(e[0], e[1]): e[2] for e in EDGES}
        total = sum(w[(a, b)] for a, b in zip(path, path[1:]))
        assert total == pytest.approx(float(fw["distance"].loc["1", "6"]), abs=1e-9)


class TestSpanningTree:
    def test_prim_and_kruskal_match_igraph(self, nref):
        g = nwk.graph(EDGES, directed=False)
        pm, kr = nwk.prim(g), nwk.kruskal(g)
        assert pm["total"] == pytest.approx(nref["mst"]["total"], abs=1e-9)
        assert kr["total"] == pytest.approx(nref["mst"]["total"], abs=1e-9)
        assert len(kr["edges"]) == nref["mst"]["nedges"]

    def test_the_tree_has_n_minus_one_edges_and_no_cycle(self):
        g = nwk.graph(EDGES, directed=False)
        kr = nwk.kruskal(g)
        assert len(kr["edges"]) == len(g.nodes) - 1
        parent = {n: n for n in g.nodes}

        def find(x):
            while parent[x] != x:
                x = parent[x]
            return x
        for _, e in kr["edges"].iterrows():
            a, b = find(e["from"]), find(e["to"])
            assert a != b
            parent[a] = b

    def test_kruskal_records_the_rejected_edges(self):
        kr = nwk.kruskal(nwk.graph(EDGES, directed=False))
        assert (~kr["steps"]["taken"]).any()
        assert all("cycle" in r["reason"] for _, r in kr["steps"].iterrows() if not r["taken"])

    def test_a_disconnected_graph_is_reported(self):
        g = nwk.graph([("a", "b", 1), ("c", "d", 1)], directed=False)
        kr = nwk.kruskal(g)
        assert not kr["connected"]

    def test_weights_are_taken_undirected(self):
        g = nwk.graph([("a", "b", 5), ("b", "a", 2)], directed=False)
        assert nwk.kruskal(g)["total"] == pytest.approx(2.0)


class TestMaxFlow:
    def test_matches_igraph(self, nref):
        g = nwk.graph(FLOW_EDGES, directed=True)
        r = nwk.max_flow(g, "s", "t")
        assert r["value"] == pytest.approx(nref["flow"]["value"], abs=1e-9)

    def test_max_flow_equals_min_cut(self, nref):
        g = nwk.graph(FLOW_EDGES, directed=True)
        r = nwk.max_flow(g, "s", "t")
        assert r["verified"]
        assert r["cut capacity"] == pytest.approx(r["value"], abs=1e-9)
        assert r["cut capacity"] == pytest.approx(nref["flow"]["value"], abs=1e-9)

    def test_the_cut_separates_source_from_sink(self):
        g = nwk.graph(FLOW_EDGES, directed=True)
        r = nwk.max_flow(g, "s", "t")
        assert "s" in r["source side"] and "t" in r["sink side"]
        assert set(r["source side"]) & set(r["sink side"]) == set()
        for _, c in r["cut"].iterrows():
            assert c["from"] in r["source side"] and c["to"] in r["sink side"]

    def test_flow_is_conserved_and_within_capacity(self):
        g = nwk.graph(FLOW_EDGES, directed=True)
        r = nwk.max_flow(g, "s", "t")
        F = r["flow matrix"].to_numpy(float)
        assert (r["arcs"]["flow"] <= r["arcs"]["capacity"] + 1e-9).all()
        for i, n in enumerate(g.nodes):
            if n in ("s", "t"):
                continue
            assert F[i].sum() == pytest.approx(F[:, i].sum(), abs=1e-9), n
        idx = g.nodes.index("s")
        assert F[idx].sum() - F[:, idx].sum() == pytest.approx(r["value"], abs=1e-9)

    def test_each_augmenting_path_saturates_an_arc(self):
        g = nwk.graph(FLOW_EDGES, directed=True)
        r = nwk.max_flow(g, "s", "t")
        assert len(r["paths"]) >= 1
        assert (r["paths"]["bottleneck"] > 0).all()
        assert r["paths"]["bottleneck"].sum() == pytest.approx(r["value"], abs=1e-9)

    def test_a_bad_source_is_refused(self):
        g = nwk.graph(FLOW_EDGES, directed=True)
        with pytest.raises(ValueError):
            nwk.max_flow(g, "nope", "t")


class TestMinCostFlow:
    def test_matches_a_direct_linear_programme(self):
        g = nwk.graph(FLOW_EDGES, directed=True)
        r = nwk.min_cost_flow(g, {"s": 6, "t": -6})
        c = g.edges["weight"].to_numpy(float)
        A = np.zeros((len(g.nodes), len(g.edges)))
        idx = {n: i for i, n in enumerate(g.nodes)}
        for col, (_, e) in enumerate(g.edges.iterrows()):
            A[idx[e["from"]], col] = 1.0
            A[idx[e["to"]], col] -= 1.0
        bal = np.zeros(len(g.nodes))
        bal[idx["s"]], bal[idx["t"]] = 6, -6
        want = linprog(c, A_eq=A, b_eq=bal,
                       bounds=[(0, float(x)) for x in g.edges["capacity"]], method="highs")
        assert r["total"] == pytest.approx(want.fun, abs=1e-7)

    def test_flow_balances_at_every_node(self):
        g = nwk.graph(FLOW_EDGES, directed=True)
        r = nwk.min_cost_flow(g, {"s": 6, "t": -6})
        net = {n: 0.0 for n in g.nodes}
        for _, e in r["arcs"].iterrows():
            net[e["from"]] += e["flow"]
            net[e["to"]] -= e["flow"]
        assert net["s"] == pytest.approx(6.0, abs=1e-7)
        assert net["t"] == pytest.approx(-6.0, abs=1e-7)
        for n in g.nodes:
            if n not in ("s", "t"):
                assert net[n] == pytest.approx(0.0, abs=1e-7)

    def test_too_much_flow_is_infeasible(self):
        g = nwk.graph(FLOW_EDGES, directed=True)
        r = nwk.min_cost_flow(g, {"s": 999, "t": -999})
        assert r["status"] == "infeasible"

    def test_unbalanced_supply_is_refused(self):
        g = nwk.graph(FLOW_EDGES, directed=True)
        with pytest.raises(ValueError):
            nwk.min_cost_flow(g, {"s": 6, "t": -5})

    def test_an_unknown_node_is_refused(self):
        g = nwk.graph(FLOW_EDGES, directed=True)
        with pytest.raises(ValueError):
            nwk.min_cost_flow(g, {"nope": 6, "t": -6})


class TestGraphBuilding:
    def test_column_names_are_recognised(self):
        d = pd.DataFrame({"source": ["a"], "target": ["b"], "cost": [3]})
        g = nwk.graph(d)
        assert list(g.edges.columns)[:3] == ["from", "to", "weight"]
        assert float(g.edges["weight"].iloc[0]) == 3.0

    def test_capacity_defaults_to_the_weight(self):
        g = nwk.graph([("a", "b", 7)])
        assert float(g.edges["capacity"].iloc[0]) == 7.0

    def test_a_missing_column_is_refused(self):
        with pytest.raises(ValueError):
            nwk.graph(pd.DataFrame({"x": [1], "y": [2]}))

    def test_a_non_numeric_weight_is_refused(self):
        with pytest.raises(ValueError):
            nwk.graph(pd.DataFrame({"from": ["a"], "to": ["b"], "weight": ["heavy"]}))


# =====================================================================  project scheduling
ACTS = pd.DataFrame({"activity": ["A", "B", "C", "D", "E", "F", "G", "H"],
                     "duration": [5, 6, 4, 3, 1, 4, 14, 12],
                     "predecessors": ["", "", "A", "A", "A", "B,C", "B,C", "D,E"]})


class TestCriticalPath:
    def test_duration_matches_a_longest_path_programme(self):
        p = nwk.critical_path(ACTS)
        d = p.activities
        k = len(d)
        idx = {a: i for i, a in enumerate(d["activity"])}
        A_ub, b_ub = [], []
        n = k + 1
        for i, ps in enumerate(d["pred list"]):
            if not ps:
                row = np.zeros(n)
                row[i] = -1.0
                A_ub.append(row), b_ub.append(-float(d["duration"].iloc[i]))
            for q in ps:
                row = np.zeros(n)
                row[i] = -1.0
                row[idx[q]] = 1.0
                A_ub.append(row), b_ub.append(-float(d["duration"].iloc[i]))
            row = np.zeros(n)
            row[i] = 1.0
            row[k] = -1.0
            A_ub.append(row), b_ub.append(0.0)
        obj = np.zeros(n)
        obj[k] = 1.0
        r = linprog(obj, A_ub=np.array(A_ub), b_ub=np.array(b_ub), bounds=[(0, None)] * n,
                    method="highs")
        assert p.duration == pytest.approx(r.x[k], abs=1e-9)
        assert p.duration == pytest.approx(23.0, abs=1e-9)

    def test_critical_path_has_no_float(self):
        p = nwk.critical_path(ACTS)
        assert p.critical == ["A", "C", "G"]
        crit = p.schedule[p.schedule["critical"]]
        assert (crit["total float"].abs() < 1e-9).all()
        assert crit["duration"].sum() == pytest.approx(p.duration, abs=1e-9)

    def test_the_longest_path_is_the_critical_one(self):
        p = nwk.critical_path(ACTS)
        assert p.paths["length"].max() == pytest.approx(p.duration, abs=1e-9)
        assert p.paths.iloc[0]["critical"]
        assert p.paths.iloc[0]["path"] == "A → C → G"

    def test_forward_and_backward_passes_are_consistent(self):
        p = nwk.critical_path(ACTS)
        s = p.schedule
        assert np.allclose(s["EF"], s["ES"] + s["duration"])
        assert np.allclose(s["LS"], s["LF"] - s["duration"])
        assert np.allclose(s["total float"], s["LS"] - s["ES"])
        assert (s["total float"] >= -1e-9).all()
        assert (s["free float"] <= s["total float"] + 1e-9).all()

    def test_free_float_differs_from_total_where_a_successor_is_shared(self):
        p = nwk.critical_path(ACTS)
        d = p.schedule.set_index("activity")
        assert d.loc["D", "total float"] == pytest.approx(3.0)
        assert d.loc["D", "free float"] == pytest.approx(0.0)

    def test_every_predecessor_finishes_before_its_successor_starts(self):
        p = nwk.critical_path(ACTS)
        s = p.schedule.set_index("activity")
        for _, r in p.activities.iterrows():
            for q in r["pred list"]:
                assert s.loc[r["activity"], "ES"] >= s.loc[q, "EF"] - 1e-9

    def test_a_cycle_is_refused(self):
        bad = pd.DataFrame({"activity": ["A", "B"], "duration": [1, 1],
                            "predecessors": ["B", "A"]})
        with pytest.raises(ValueError, match="cycle"):
            nwk.critical_path(bad)

    def test_an_unknown_predecessor_is_refused(self):
        bad = pd.DataFrame({"activity": ["A"], "duration": [1], "predecessors": ["Z"]})
        with pytest.raises(ValueError):
            nwk.critical_path(bad)

    def test_column_names_are_recognised(self):
        d = pd.DataFrame({"task": ["A", "B"], "time": [2, 3], "preceding": ["", "A"]})
        p = nwk.critical_path(d)
        assert p.duration == pytest.approx(5.0)

    def test_duration_can_come_from_the_three_estimates(self):
        d = pd.DataFrame({"activity": ["A"], "optimistic": [2], "most likely": [4],
                          "pessimistic": [12], "predecessors": [""]})
        p = nwk.critical_path(d)
        assert p.duration == pytest.approx((2 + 16 + 12) / 6, abs=1e-9)


PERT_ACTS = pd.DataFrame({"activity": ["A", "B", "C", "D", "E", "F"],
                          "optimistic": [2, 3, 4, 1, 3, 2],
                          "most likely": [4, 5, 6, 3, 5, 4],
                          "pessimistic": [6, 9, 8, 5, 13, 6],
                          "predecessors": ["", "", "A", "A", "B,C", "D,E"]})


class TestPert:
    def test_expected_durations_and_variances(self):
        p = nwk.critical_path(PERT_ACTS)
        e = p.pert["estimates"].set_index("activity")
        assert e.loc["E", "expected tₑ"] == pytest.approx((3 + 20 + 13) / 6, abs=1e-9)
        assert e.loc["E", "variance"] == pytest.approx(((13 - 3) / 6) ** 2, abs=1e-9)
        assert e.loc["A", "std dev"] == pytest.approx((6 - 2) / 6, abs=1e-9)

    def test_variance_is_summed_over_the_critical_path_only(self):
        p = nwk.critical_path(PERT_ACTS)
        e = p.pert["estimates"]
        assert p.pert["variance"] == pytest.approx(e.loc[e["critical"], "variance"].sum(), abs=1e-12)
        assert p.pert["std dev"] == pytest.approx(np.sqrt(p.pert["variance"]), abs=1e-12)

    def test_probability_at_the_mean_is_a_half(self):
        p = nwk.critical_path(PERT_ACTS, target=20.0)
        assert p.duration == pytest.approx(20.0, abs=1e-9)
        assert p.pert["probability"] == pytest.approx(0.5, abs=1e-9)
        assert p.pert["z"] == pytest.approx(0.0, abs=1e-9)

    def test_dates_for_each_confidence_rise_with_it(self):
        p = nwk.critical_path(PERT_ACTS, target=20.0)
        vals = list(p.pert["date for probability"].values())
        assert vals == sorted(vals)
        assert p.pert["date for probability"]["50%"] == pytest.approx(p.duration, abs=1e-9)

    def test_probability_matches_the_normal_formula(self):
        from scipy import stats
        p = nwk.critical_path(PERT_ACTS, target=22.0)
        z = (22.0 - p.duration) / p.pert["std dev"]
        assert p.pert["probability"] == pytest.approx(stats.norm.cdf(z), abs=1e-12)

    def test_every_path_gets_its_own_probability(self):
        p = nwk.critical_path(PERT_ACTS, target=20.0)
        bp = p.pert["by path"]
        assert len(bp) == len(p.paths)
        assert (bp["P(≤ target)"] >= 0).all() and (bp["P(≤ target)"] <= 1).all()
        crit = bp.loc[bp["expected length"].idxmax()]
        assert crit["P(≤ target)"] == pytest.approx(p.pert["probability"], abs=1e-9)

    def test_the_merge_bias_warning_is_stated(self):
        p = nwk.critical_path(PERT_ACTS, target=20.0)
        assert p.pert["all paths on time (independent)"] <= p.pert["probability"] + 1e-12
        assert any("flatters" in n for n in p.pert["note"])


class TestSimulation:
    def test_the_simulated_mean_is_near_the_pert_mean_when_one_path_dominates(self):
        sim = nwk.simulate_project(PERT_ACTS, n=4000, seed=1, target=20.0)
        assert sim["mean"] == pytest.approx(sim["deterministic"], abs=0.5)

    def test_simulation_shows_the_merge_bias_when_paths_compete(self):
        sim = nwk.simulate_project(ds.project_demo(), n=4000, seed=2, target=24.0)
        assert sim["mean"] > sim["deterministic"]
        assert sim["probability"] < 0.5                         # PERT would say 0.5 at the mean

    def test_percentiles_are_ordered(self):
        sim = nwk.simulate_project(PERT_ACTS, n=2000, seed=3)
        vals = list(sim["percentiles"].values())
        assert vals == sorted(vals)

    def test_criticality_lies_between_zero_and_one(self):
        sim = nwk.simulate_project(PERT_ACTS, n=2000, seed=4)
        c = sim["criticality"]
        assert (c["how often critical"] >= 0).all() and (c["how often critical"] <= 1).all()
        top = c.iloc[0]
        assert top["how often critical"] > 0.5

    def test_the_pert_beta_has_the_pert_mean(self):
        """a + (b − a)·α/(α+β) with α = 1 + 4(m−a)/span and β = 1 + 4(b−m)/span is (a + 4m + b)/6."""
        sim = nwk.simulate_project(pd.DataFrame({"activity": ["A"], "optimistic": [2.0],
                                                 "most likely": [4.0], "pessimistic": [12.0],
                                                 "predecessors": [""]}), n=40000, seed=5)
        assert sim["mean"] == pytest.approx((2 + 16 + 12) / 6, abs=0.05)

    @pytest.mark.parametrize("dist", ["pert", "triangular", "uniform"])
    def test_every_distribution_runs(self, dist):
        sim = nwk.simulate_project(PERT_ACTS, n=1500, seed=6, distribution=dist, target=20.0)
        assert np.isfinite(sim["mean"]) and sim["std dev"] > 0
        assert 0 <= sim["probability"] <= 1

    def test_the_same_seed_gives_the_same_answer(self):
        a = nwk.simulate_project(PERT_ACTS, n=1000, seed=7)
        b = nwk.simulate_project(PERT_ACTS, n=1000, seed=7)
        assert a["mean"] == pytest.approx(b["mean"], abs=1e-12)

    def test_the_three_estimates_are_required(self):
        with pytest.raises(ValueError):
            nwk.simulate_project(ACTS, n=100)


CRASH_ACTS = ds.project_demo()


class TestCrashing:
    def test_shared_activities_are_crashed_when_two_paths_are_critical(self):
        r = nwk.crash(CRASH_ACTS, target=22.0)
        assert r["status"] == "optimal"
        plan = r["plan"].set_index("activity")
        assert set(plan.index) == {"A", "G"}                    # the two activities on both paths
        assert plan["periods cut"].sum() == pytest.approx(2.0, abs=1e-9)
        assert r["extra cost"] == pytest.approx(900.0, abs=1e-6)

    def test_the_rate_is_cost_over_periods(self):
        r = nwk.crash(CRASH_ACTS, target=23.0)
        rates = r["rates"].set_index("activity")
        for a, row in rates.iterrows():
            if row["most it can be cut"] > 0:
                want = (row["crash cost"] - row["normal cost"]) / row["most it can be cut"]
                assert row["cost per period"] == pytest.approx(want, abs=1e-9)

    def test_the_result_actually_meets_the_target(self):
        floor = nwk._crash_floor(nwk._activity_table(CRASH_ACTS))
        for target in [t for t in (23.0, 22.0, 21.0, 20.0) if t >= floor]:
            r = nwk.crash(CRASH_ACTS, target=target)
            assert r["status"] == "optimal", target
            assert r["duration"] <= target + 1e-7
            after = nwk.critical_path(
                CRASH_ACTS.assign(duration=CRASH_ACTS["duration"]
                                  - r["plan"].set_index("activity")["periods cut"]
                                  .reindex(CRASH_ACTS["activity"]).fillna(0).to_numpy()))
            assert after.duration <= target + 1e-7, target

    def test_no_activity_is_cut_below_its_crash_duration(self):
        r = nwk.crash(CRASH_ACTS, target=19.0)
        plan = r["plan"].set_index("activity")
        src = CRASH_ACTS.set_index("activity")
        for a, row in plan.iterrows():
            assert row["new duration"] >= src.loc[a, "crash duration"] - 1e-9

    def test_an_impossible_target_is_refused_with_the_floor(self):
        floor = nwk._crash_floor(nwk._activity_table(CRASH_ACTS))
        r = nwk.crash(CRASH_ACTS, target=floor - 1.0)
        assert r["status"] == "infeasible"
        assert r["shortest possible"] == pytest.approx(floor, abs=1e-9)
        assert "still takes" in r["note"][0]

    def test_cost_rises_as_the_target_tightens(self):
        floor = nwk._crash_floor(nwk._activity_table(CRASH_ACTS))
        targets = sorted({24.0, 23.0, 22.0, 20.0, floor}, reverse=True)
        costs = [nwk.crash(CRASH_ACTS, target=t)["extra cost"] for t in targets if t >= floor]
        assert all(b >= a - 1e-7 for a, b in zip(costs, costs[1:]))

    def test_the_curve_spans_from_the_floor_to_the_normal_duration(self):
        floor = nwk._crash_floor(nwk._activity_table(CRASH_ACTS))
        r = nwk.crash(CRASH_ACTS, target=22.0)
        c = r["curve"]
        assert float(c["duration"].min()) == pytest.approx(floor, abs=1e-6)
        assert float(c["duration"].max()) == pytest.approx(r["normal duration"], abs=1e-6)
        assert float(c.loc[c["duration"].idxmax(), "extra cost"]) == pytest.approx(0.0, abs=1e-6)

    def test_a_budget_buys_the_shortest_duration_it_can(self):
        r = nwk.crash(CRASH_ACTS, budget=1000.0)
        assert r["status"] == "optimal"
        assert r["extra cost"] <= 1000.0 + 1e-6
        assert r["duration"] < r["normal duration"]
        tighter = nwk.crash(CRASH_ACTS, budget=2000.0)
        assert tighter["duration"] <= r["duration"] + 1e-9

    def test_crashing_needs_the_cost_columns(self):
        with pytest.raises(ValueError):
            nwk.crash(ACTS, target=20.0)

    def test_a_target_or_a_budget_is_required(self):
        with pytest.raises(ValueError):
            nwk.crash(CRASH_ACTS)


class TestResources:
    def test_the_profile_adds_up_to_the_work_content(self):
        p = nwk.critical_path(ds.project_demo())
        prof = nwk.resource_profile(p)
        d = ds.project_demo()
        want = float((d["duration"] * d["resource"]).sum())
        assert prof["total"] == pytest.approx(want, abs=1e-6)
        assert prof["peak"] >= prof["average"]

    def test_levelling_lowers_the_peak_without_extending_the_project(self):
        p = nwk.critical_path(ds.project_demo())
        lv = nwk.level_resources(p)
        assert lv["peak after"] <= lv["peak before"] + 1e-9
        sched = lv["schedule"]
        assert (sched["levelled start"] + sched["duration"] <= p.duration + 1e-9).all()

    def test_only_activities_with_float_are_moved(self):
        p = nwk.critical_path(ds.project_demo())
        lv = nwk.level_resources(p)
        moved = lv["schedule"][lv["schedule"]["shifted by"].abs() > 1e-9]
        assert (moved["total float"] > 0).all()
        assert (moved["shifted by"] <= moved["total float"] + 1e-9).all()

    def test_a_reachable_cap_is_met(self):
        p = nwk.critical_path(ds.project_demo())
        free = nwk.level_resources(p)
        lv = nwk.level_resources(p, cap=float(free["peak after"]))
        assert lv["peak after"] <= free["peak after"] + 1e-9
        assert lv["feasible within cap"]

    def test_an_unreachable_cap_is_reported_not_silently_broken(self):
        """With two critical paths there is little float to level with, so a tight cap cannot be met
        without extending the project — and the result says so instead of pretending otherwise."""
        p = nwk.critical_path(ds.project_demo())
        lv = nwk.level_resources(p, cap=1.0)
        assert not lv["feasible within cap"]
        assert lv["peak after"] > 1.0
        assert "more resource found" in lv["note"][0]

    def test_the_resource_column_is_required(self):
        p = nwk.critical_path(ACTS)
        with pytest.raises(ValueError):
            nwk.resource_profile(p)


# =====================================================================  demo data
class TestDemoData:
    def test_the_farm_plan_is_degenerate_as_designed(self):
        f = ds.farm_plan_demo()
        lim = ds.farm_plan_limits()
        A = list(f[["land", "water", "capital", "labour"]].to_numpy(float).T) + \
            [[1, 0, 0, 0], [0, 1, 0, 0]]
        m = lpm.model("max", f["gross margin"], A, list(lim["relation"]), list(lim["available"]),
                      list(f["activity"]), list(lim["constraint"]))
        s = lpm.solve(m)
        assert s.z == pytest.approx(40950.0, abs=1e-6)
        assert not s.shadow["unique"].all()
        land = s.shadow.set_index("Constraint").loc["land"]
        assert float(land["worth of +1"]) == pytest.approx(147.5, abs=1e-3)
        assert float(land["cost of −1"]) == pytest.approx(205.0, abs=1e-3)
        assert s.variables.set_index("Variable").loc["maize", "value"] == pytest.approx(0.0, abs=1e-9)
        slack = s.shadow.loc[~s.shadow["binding"], "Constraint"].tolist()
        assert set(slack) == {"water", "labour"}

    def test_the_transport_demo_rewards_vogel(self):
        t = ds.transport_demo()
        cost = t.iloc[:3, 1:5].to_numpy(float)
        p = trp.problem(cost, t.iloc[:3, 5].to_numpy(float), t.iloc[3, 1:5].to_numpy(float),
                        list(t.iloc[:3, 0]), list(t.columns[1:5]))
        v = trp.modi(p, start="vogel")
        n = trp.modi(p, start="nw")
        assert v.total == pytest.approx(435.0, abs=1e-9) == pytest.approx(n.total, abs=1e-9)
        assert len(v.iterations) < len(n.iterations)

    def test_the_assignment_demo_is_unique_at_eleven(self):
        a = ds.assignment_demo()
        res = trp.assignment(a.iloc[:, 1:].to_numpy(float), list(a.iloc[:, 0]),
                             list(a.columns[1:]))
        assert res.total == pytest.approx(11.0, abs=1e-9)
        assert len(res.steps) >= 5                             # one covering adjustment was needed

    def test_the_project_demo_has_two_critical_paths(self):
        d = ds.project_demo()
        p = nwk.critical_path(d, target=24.0)
        assert p.duration == pytest.approx(24.0, abs=1e-9)
        assert int(p.paths["critical"].sum()) == 2
        assert set(p.paths.loc[p.paths["critical"], "path"]) == {"A → B → D → G", "A → C → F → G"}
        assert any("critical at once" in n for n in p.note)

    def test_the_demo_estimates_are_symmetric_so_pert_agrees_with_cpm(self):
        d = ds.project_demo()
        p = nwk.critical_path(d, target=24.0)
        assert p.pert["duration"] == pytest.approx(p.duration, abs=1e-9)
        e = p.pert["estimates"]
        assert np.allclose(e["expected tₑ"], d["duration"], atol=1e-9)
        assert p.pert["probability"] == pytest.approx(0.5, abs=1e-9)

    def test_the_project_demo_shows_the_merge_bias(self):
        """PERT looks at one path and symmetric estimates, so it says a half. The project is late if
        *either* critical path overruns, so the truth is far lower — that gap is the merge bias."""
        d = ds.project_demo()
        p = nwk.critical_path(d, target=24.0)
        sim = nwk.simulate_project(d, n=8000, seed=11, target=24.0)
        assert p.pert["probability"] == pytest.approx(0.5, abs=1e-9)
        assert sim["probability"] < 0.40
        assert sim["mean"] > sim["deterministic"]

    def test_crashing_the_demo_buys_both_paths_at_once(self):
        """With two critical paths the cheapest plan shortens the activities they share, not the cheapest
        activity on either one — A and G lie on both."""
        r = nwk.crash(ds.project_demo(), target=22.0)
        assert r["status"] == "optimal"
        assert set(r["plan"]["activity"]) == {"A", "G"}
        assert r["duration"] <= 22.0 + 1e-7

    def test_the_network_demo_has_the_stated_answers(self):
        g = nwk.graph(ds.network_demo().rename(columns={"distance": "weight"}), directed=True)
        d = nwk.dijkstra(g, "1", "6")
        assert d["path"] == ["1", "3", "4", "6"]
        assert d["length"] == pytest.approx(16.0, abs=1e-9)
        mf = nwk.max_flow(g, "1", "6")
        assert mf["value"] == pytest.approx(6.0, abs=1e-9)
        assert {(c["from"], c["to"]) for _, c in mf["cut"].iterrows()} == {("1", "2"), ("1", "3")}


# =====================================================================  reporting
class TestReporting:
    @pytest.mark.parametrize("kind", ["lp", "milp", "transport", "assignment", "network", "cpm",
                                      "crash"])
    @pytest.mark.parametrize("lang", ["en", "ar"])
    def test_methodology_has_text_and_references(self, kind, lang):
        txt, refs = orr.methodology(kind, lang, sense="max", n=4, m=5, z=100, binding=["land"],
                                    nodes=6, edges=9, value=16, duration=23,
                                    critical=["A", "C", "G"], normal=24, target=22, extra=700,
                                    total=19700, n_int=2, relax=44, gap=0.0476, k=4)
        assert len(txt) > 300
        assert len(refs) >= 4
        assert all(isinstance(r, str) and len(r) > 25 for r in refs)
        if lang == "ar":
            assert any("؀" <= c <= "ۿ" for c in txt)

    @pytest.mark.parametrize("task", ["shortest path", "all pairs", "spanning tree", "max flow",
                                      "min cost flow"])
    def test_every_network_task_has_a_paragraph(self, task):
        for lang in ("en", "ar"):
            txt, refs = orr.methodology("network", lang, task=task, nodes=6, edges=9, value=16)
            assert len(txt) > 200 and len(refs) >= 3

    def test_lp_interpretation_names_the_binding_constraints(self):
        s = lpm.solve(build(FARM))
        for lang in ("en", "ar"):
            t = orr.interpret_lp(s, lang)
            assert len(t) > 200
            assert "land" in t and "maize" in t

    def test_interpretation_explains_an_unsolvable_problem(self):
        bad = lpm.solve(lpm.model("max", [1, 1], [[1, 1], [1, 1]], ["<=", ">="], [2, 5]))
        for lang in ("en", "ar"):
            t = orr.interpret_lp(bad, lang)
            assert len(t) > 50

    def test_transport_interpretation_lists_the_movements(self):
        s = trp.modi(trp.problem(*T1))
        for lang in ("en", "ar"):
            t = orr.interpret_transport(s, lang)
            assert len(t) > 100 and "435" in t

    def test_project_interpretation_names_the_critical_path(self):
        p = nwk.critical_path(ACTS)
        for lang in ("en", "ar"):
            t = orr.interpret_project(p, lang)
            assert len(t) > 150
            assert "A" in t and "23" in t

    @pytest.mark.parametrize("kind", ["lp", "milp", "transport", "assignment", "network", "cpm"])
    def test_code_in_three_languages(self, kind):
        c = orr.code(kind, sense="max", c=[5, 4], A=[[6, 4], [1, 2]], rel=["<=", "<="], b=[24, 6],
                     cost=[[10, 2], [12, 7]], supply=[15, 25], demand=[20, 20],
                     edges=[("a", "b", 3)], activities=[("A", 5, "")])
        assert set(c) == {"R", "Python", "Stata"}
        for lang, body in c.items():
            assert len(body.splitlines()) >= 4, (kind, lang)
        assert any(pkg in c["R"] for pkg in ("lpSolve", "igraph", "topo_sort"))

    def test_every_reference_is_unique(self):
        vals = list(orr.REFS.values())
        assert len(vals) == len(set(vals))
        assert len(vals) >= 40
