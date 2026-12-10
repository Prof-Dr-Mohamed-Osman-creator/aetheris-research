"""v2.0.5 — routing, facility location, lot-sizing, shop scheduling, bi-level policy and network
design. Every exact claim is checked against an independent route: brute force where the instance
is small enough to enumerate, a proved lower bound where it is not, and a structural property
(every customer served once, no machine running two jobs at once) in every case.
"""
import itertools

import numpy as np
import pandas as pd
import pytest

from analytics import supply as su
from analytics import supply_report as sur
from data import samples as smp
from tests.strict_render import assert_renders

RNG = np.random.default_rng(20_260_512)


def _points(n, rng=None):
    rng = rng or RNG
    return rng.uniform(0, 100, size=(n, 2))


def _brute_tsp(D):
    n = len(D)
    best, arg = np.inf, None
    for perm in itertools.permutations(range(1, n)):
        t = (0,) + perm
        L = sum(D[t[i], t[(i + 1) % n]] for i in range(n))
        if L < best:
            best, arg = L, t
    return best, arg


# ---------------------------------------------------------------- distances
def test_haversine_matches_a_known_great_circle_distance():
    # Cairo to Alexandria is about 180 km as the crow flies
    D = su.distances([[30.044, 31.236], [31.200, 29.918]], kind="haversine")
    assert 175 < D.to_numpy()[0, 1] < 185


def test_a_distance_matrix_is_symmetric_with_a_zero_diagonal():
    D = su.distances(_points(8)).to_numpy()
    assert np.allclose(D, D.T) and np.allclose(np.diag(D), 0)


def test_euclidean_and_haversine_disagree_enough_to_matter():
    """Degrees are not kilometres, and treating them as such is not a rounding error."""
    p = [[31.0, 30.0], [31.0, 31.0], [30.0, 30.0]]
    e = su.distances(p, kind="euclidean").to_numpy()
    h = su.distances(p, kind="haversine").to_numpy()
    assert h.max() > 50 * e.max()                       # kilometres against degrees


# ---------------------------------------------------------------- TSP
@pytest.mark.parametrize("n", [5, 6, 7])
def test_the_exact_tour_equals_complete_enumeration(n):
    for _ in range(6):
        D = su.distances(_points(n))
        r = su.tsp(D, method="exact")
        assert r["proved optimal"]
        assert abs(r["length"] - _brute_tsp(D.to_numpy())[0]) < 1e-9


def test_a_tour_visits_every_point_once_and_its_legs_sum_to_its_length():
    D = su.distances(_points(9))
    r = su.tsp(D)
    assert sorted(r["tour"]) == sorted(D.index.astype(str))
    assert abs(r["legs"]["distance"].sum() - r["length"]) < 1e-9
    assert abs(r["legs"]["cumulative"].iloc[-1] - r["length"]) < 1e-9


def test_the_one_tree_bound_never_exceeds_the_proved_optimum():
    """A bound that can exceed the optimum is not a bound, and would make every gap a lie."""
    for n in (6, 7):
        for _ in range(10):
            D = su.distances(_points(n))
            r = su.tsp(D, method="exact")
            assert r["lower bound"] <= r["length"] + 1e-9


def test_two_opt_improves_on_the_nearest_neighbour_it_starts_from():
    D = su.distances(_points(30))
    r = su.tsp(D, method="heuristic")
    stages = r["improvement"].set_index("stage")["length"]
    assert stages.iloc[-1] <= stages.iloc[0] + 1e-9
    assert r["gap %"] >= 0


def test_a_heuristic_answer_is_never_called_optimal():
    r = su.tsp(su.distances(_points(25)), method="heuristic")
    assert not r["proved optimal"]
    assert any("bound" in n.lower() or "حدّ" in n for n in r["note"])


# ---------------------------------------------------------------- VRP
def test_every_customer_is_served_exactly_once_and_no_vehicle_is_overloaded():
    for _ in range(15):
        n = int(RNG.integers(6, 14))
        D = su.distances(_points(n + 1))
        q = np.r_[0.0, RNG.uniform(1, 9, n)]
        cap = float(max(q.max(), q.sum() / 3))
        r = su.vrp(D, q, capacity=cap)
        served = [s for route in r["routes"] for s in route]
        assert sorted(served) == sorted(list(D.index.astype(str))[1:])
        assert (r["table"]["load"] <= cap + 1e-9).all()
        assert r["total"] >= r["lower bound"] - 1e-9


def test_the_fleet_is_never_smaller_than_the_load_alone_requires():
    D = su.distances(_points(13))
    q = np.r_[0.0, RNG.uniform(2, 8, 12)]
    r = su.vrp(D, q, capacity=10.0)
    assert r["vehicles used"] >= r["minimum vehicles"] == int(np.ceil(q.sum() / 10.0))


def test_time_windows_are_respected_when_they_are_imposed():
    D = su.distances(_points(8))
    q = np.r_[0.0, np.full(7, 2.0)]
    tw = [(0.0, 1e6)] + [(0.0, 500.0)] * 7
    r = su.vrp(D, q, capacity=20.0, time_windows=tw, speed=1.0)
    assert all(a <= 500.0 + 1e-6 for a in r["table"]["distance"])


def test_savings_is_close_to_the_optimum_on_instances_small_enough_to_prove():
    """Close, not equal: the point of a heuristic is the bound beside it, not a claim of exactness."""
    gaps = []
    for _ in range(10):
        D = su.distances(_points(7))
        q = np.r_[0.0, np.full(6, 3.0)]
        r = su.vrp(D, q, capacity=9.0)
        best = np.inf
        names = list(D.index.astype(str))[1:]
        for perm in itertools.permutations(names):
            for cut in itertools.combinations(range(1, 6), 1):
                parts = [perm[:cut[0]], perm[cut[0]:]]
                if any(len(p) > 3 for p in parts):
                    continue
                tot = sum(su._route_cost(D.to_numpy(), [0] + [names.index(x) + 1 for x in p] + [0])
                          for p in parts if p)
                best = min(best, tot)
        gaps.append((r["total"] - best) / best)
    assert min(gaps) <= 1e-9                        # it finds the optimum at least sometimes
    assert np.mean(gaps) < 0.15                     # and is never far off


# ---------------------------------------------------------------- location
def _brute_location(D, p, kind, w=None):
    M, best, arg = D.to_numpy(), np.inf, None
    w = np.ones(M.shape[0]) if w is None else w
    for comb in itertools.combinations(range(M.shape[1]), p):
        d = M[:, comb].min(axis=1)
        v = float((w * d).sum()) if kind == "p-median" else float(d.max())
        if v < best:
            best, arg = v, comb
    return best, arg


@pytest.mark.parametrize("kind", ["p-median", "p-center"])
@pytest.mark.parametrize("p", [1, 2, 3])
def test_the_location_optimum_equals_complete_enumeration(kind, p):
    D = pd.DataFrame(RNG.uniform(5, 90, (9, 6)))
    w = RNG.uniform(50, 400, 9)
    r = su.location(D, p=p, kind=kind, demand=w)
    best, _ = _brute_location(D, p, kind, w)
    assert abs(r["objective"] - best) < 1e-6


def test_the_reported_assignment_agrees_with_the_objective_it_was_optimised_for():
    """A p-center plan whose worst distance beats its own objective is reporting a different plan."""
    for _ in range(12):
        D = pd.DataFrame(RNG.uniform(5, 90, (10, 5)))
        r = su.location(D, p=2, kind="p-center")
        assert abs(r["assignment"]["distance"].max() - r["objective"]) < 1e-6
        assert set(r["assignment"]["served by"]) <= set(r["opened"])


def test_equity_costs_total_travel_and_the_model_can_say_how_much():
    D = pd.DataFrame(RNG.uniform(5, 90, (12, 6)))
    w = RNG.uniform(50, 400, 12)
    a = su.location(D, p=2, kind="p-median", demand=w)
    b = su.location(D, p=2, kind="p-center", demand=w)
    assert b["assignment"]["weighted distance"].sum() >= \
        a["assignment"]["weighted distance"].sum() - 1e-6
    assert b["assignment"]["distance"].max() <= a["assignment"]["distance"].max() + 1e-6


def test_set_covering_covers_everyone_with_as_few_sites_as_possible():
    D = pd.DataFrame(RNG.uniform(5, 90, (10, 6)))
    rad = float(D.min(axis=1).max()) + 1.0      # the smallest radius that can cover everyone
    r = su.location(D, kind="set-covering", radius=rad)
    assert r["assignment"]["covered"].all()
    k = len(r["opened"])
    for fewer in range(1, k):                   # fewer sites cannot reach everyone
        assert _brute_location(D, fewer, "p-center")[0] > rad + 1e-9
    M = D.to_numpy()
    chosen = [list(D.columns.astype(str)).index(x) for x in r["opened"]]
    assert (M[:, chosen].min(axis=1) <= rad + 1e-9).all()


def test_coverage_beyond_reach_is_refused_and_says_what_to_use_instead():
    D = pd.DataFrame(RNG.uniform(50, 90, (6, 4)))
    with pytest.raises(ValueError, match="maximal covering"):
        su.location(D, kind="set-covering", radius=10.0)


def test_maximal_covering_matches_enumeration_and_reports_the_share_it_reaches():
    D = pd.DataFrame(RNG.uniform(5, 90, (10, 5)))
    w = RNG.uniform(1, 10, 10)
    rad = 40.0
    r = su.location(D, p=2, kind="maximal-covering", radius=rad, demand=w)
    best = max(float(w[(D.to_numpy()[:, list(c)].min(axis=1) <= rad)].sum())
               for c in itertools.combinations(range(5), 2))
    assert abs(r["objective"] - best) < 1e-6
    assert 0 <= r["coverage %"] <= 100


def test_the_plant_problem_chooses_the_number_of_sites_itself():
    D = pd.DataFrame(RNG.uniform(5, 90, (8, 5)))
    w = RNG.uniform(10, 60, 8)
    f = RNG.uniform(200, 900, 5)
    r = su.location(D, kind="uflp", demand=w, fixed=f)
    best = np.inf
    for k in range(1, 6):
        for c in itertools.combinations(range(5), k):
            best = min(best, float((w * D.to_numpy()[:, list(c)].min(axis=1)).sum()
                                   + f[list(c)].sum()))
    assert abs(r["objective"] - best) < 1e-6


# ---------------------------------------------------------------- lot-sizing
def _brute_ww(d, K, h):
    T = len(d)
    best = np.inf
    for mask in range(1, 2 ** T):
        if not mask & 1:                                   # period 1 must produce
            continue
        runs = [t for t in range(T) if mask >> t & 1]
        cost = K * len(runs)
        for i, s in enumerate(runs):
            end = runs[i + 1] if i + 1 < len(runs) else T
            cost += sum(h * (t - s) * d[t] for t in range(s, end))
        best = min(best, cost)
    return best


def test_wagner_whitin_equals_enumeration_over_every_set_of_production_periods():
    for _ in range(25):
        T = int(RNG.integers(4, 9))
        d = RNG.integers(0, 90, T).astype(float)
        d[0] = max(d[0], 1.0)
        K, h = float(RNG.uniform(100, 900)), float(RNG.uniform(0.5, 6))
        r = su.wagner_whitin(d, setup=K, holding=h)
        assert abs(r["total"] - _brute_ww(d, K, h)) < 1e-7


def test_the_plan_meets_demand_exactly_with_no_backorder_and_nothing_left_over():
    for _ in range(15):
        d = RNG.integers(0, 70, 9).astype(float)
        d[0] = max(d[0], 1.0)
        t = su.wagner_whitin(d, setup=500.0, holding=2.0)["table"]
        stock = 0.0
        for k in range(len(d)):
            stock += t["produce"].iloc[k] - d[k]
            assert stock >= -1e-9
            assert abs(stock - t["closing stock"].iloc[k]) < 1e-9
        assert abs(stock) < 1e-9


def test_a_run_covers_whole_periods_and_never_part_of_one():
    """The Wagner-Whitin property: stock is never carried into a period that also produces."""
    for _ in range(15):
        d = RNG.integers(1, 60, 8).astype(float)
        t = su.wagner_whitin(d, setup=700.0, holding=3.0)["table"]
        prev = 0.0
        for k in range(len(d)):
            if t["produce"].iloc[k] > 1e-9:
                assert prev < 1e-9
            prev = t["closing stock"].iloc[k]


def test_the_exact_plan_is_never_beaten_by_either_rule_of_thumb():
    d = smp.seasonal_demand_demo()["demand (t)"]
    r = su.wagner_whitin(d, setup=900.0, holding=3.0)
    assert r["total"] <= r["comparison"]["cost"].min() + 1e-9


def test_capacity_is_respected_and_never_makes_the_plan_cheaper():
    d = np.array([40.0, 120.0, 30.0, 90.0, 60.0])
    cap = 100.0
    r = su.wagner_whitin(d, setup=400.0, holding=2.0, capacity=cap)
    assert (r["table"]["produce"] <= cap + 1e-6).all()
    assert r["total"] >= su.wagner_whitin(d, setup=400.0, holding=2.0)["total"] - 1e-9


def test_a_period_whose_demand_exceeds_capacity_is_planned_not_refused():
    """Feasibility is cumulative: the surplus can be built earlier, so the plan exists."""
    d = np.array([40.0, 120.0, 30.0, 90.0, 60.0])
    t = su.wagner_whitin(d, setup=400.0, holding=2.0, capacity=100.0)["table"]
    assert t["produce"].iloc[0] > d[0]                      # built ahead
    assert (t["closing stock"] >= -1e-6).all()
    assert abs(t["closing stock"].iloc[-1]) < 1e-6


def test_genuinely_infeasible_capacity_is_refused_with_the_period_that_fails():
    with pytest.raises(ValueError, match="through period 2"):
        su.wagner_whitin([10.0, 500.0], setup=10.0, holding=1.0, capacity=100.0)


def _brute_clsp(d, K, h, cap):
    """Enumerate the setup patterns; the quantities under each are a linear programme."""
    from scipy.optimize import linprog
    T = len(d)
    best = np.inf
    for mask in range(2 ** T):
        runs = [t for t in range(T) if mask >> t & 1]
        if not runs:
            continue
        A_eq = np.zeros((T, 2 * T))
        for t in range(T):
            A_eq[t, t] = 1.0
            A_eq[t, T + t] = -1.0
            if t:
                A_eq[t, T + t - 1] = 1.0
        up = np.r_[[cap if t in runs else 0.0 for t in range(T)], np.full(T, np.inf)]
        res = linprog(np.r_[np.zeros(T), np.full(T, h)], A_eq=A_eq, b_eq=np.asarray(d, float),
                      bounds=list(zip(np.zeros(2 * T), up)))
        if res.success:
            best = min(best, K * len(runs) + res.fun)
    return best


def test_the_capacitated_plan_equals_enumeration_over_every_setup_pattern():
    """With a capacity the whole-period property fails, so the block recursion is not exact and
    the problem is solved as the mixed-integer programme it is. This checks that it really is."""
    gaps = []
    for _ in range(12):
        T = int(RNG.integers(4, 8))
        cap = float(RNG.uniform(60, 120))
        d = RNG.uniform(0, cap * 0.95, T)
        if (np.cumsum(d) - cap * np.arange(1, T + 1) > 0).any():
            continue
        K, h = float(RNG.uniform(100, 600)), float(RNG.uniform(0.5, 4))
        r = su.wagner_whitin(d, setup=K, holding=h, capacity=cap)
        gaps.append(abs(r["total"] - _brute_clsp(d, K, h, cap)))
        # and the cost reported is the cost of the plan shown, to the last setup
        paid = K * int((r["table"]["produce"] > 1e-9).sum()) + h * r["table"]["closing stock"].sum()
        assert abs(r["total"] - paid) < 1e-6
    assert gaps and max(gaps) < 1e-6


# ---------------------------------------------------------------- scheduling
def _permutation_makespan(P, order):
    n, m = len(order), P.shape[1]
    C = np.zeros((n, m))
    for a, j in enumerate(order):
        for k in range(m):
            C[a, k] = max(C[a - 1, k] if a else 0.0, C[a, k - 1] if k else 0.0) + P[j, k]
    return C[-1, -1]


def test_johnsons_rule_equals_complete_enumeration_on_two_machines():
    for _ in range(30):
        n = int(RNG.integers(3, 8))
        P = RNG.integers(1, 20, (n, 2)).astype(float)
        r = su.flow_shop(P, method="johnson")
        best = min(_permutation_makespan(P, o) for o in itertools.permutations(range(n)))
        assert abs(r["makespan"] - best) < 1e-9
        assert r["proved optimal"]


def test_the_reported_makespan_is_the_one_the_reported_order_produces():
    """Jobs come back labelled J1..Jn, so the order is read back through those labels."""
    for _ in range(8):
        P = RNG.integers(1, 15, (7, 3)).astype(float)
        r = su.flow_shop(P)
        order = [int(str(j).lstrip("J")) - 1 for j in r["order"]]
        assert sorted(order) == list(range(len(P)))
        assert abs(_permutation_makespan(P, order) - r["makespan"]) < 1e-9


def test_neh_beats_the_order_the_jobs_arrived_in():
    P = RNG.integers(1, 25, (12, 4)).astype(float)
    r = su.flow_shop(P, method="neh")
    assert r["makespan"] <= _permutation_makespan(P, list(range(12))) + 1e-9


def test_no_machine_ever_runs_two_jobs_at_once():
    for P in (RNG.integers(1, 20, (8, 3)).astype(float), smp.packing_line_demo()[0]):
        g = su.flow_shop(P)["gantt"]
        for m in g["machine"].unique():
            rows = g[g["machine"] == m].sort_values("start")
            assert (rows["start"].to_numpy()[1:]
                    >= rows["finish"].to_numpy()[:-1] - 1e-9).all()


def test_a_job_shop_schedule_respects_both_the_route_and_the_machine():
    _, routes, durations = smp.packing_line_demo()
    j = su.job_shop(routes, durations, time_limit=40)
    g = j["gantt"]
    for job in g["job"].unique():                       # the job's own order
        rows = g[g["job"] == job].sort_values("step")
        assert (rows["start"].to_numpy()[1:]
                >= rows["finish"].to_numpy()[:-1] - 1e-9).all()
    for m in g["machine"].unique():                     # one job at a time on a machine
        rows = g[g["machine"] == m].sort_values("start")
        assert (rows["start"].to_numpy()[1:]
                >= rows["finish"].to_numpy()[:-1] - 1e-9).all()
    assert j["makespan"] >= j["lower bound"] - 1e-9


def test_the_job_shop_bound_holds_for_any_schedule_whatever():
    _, routes, durations = smp.packing_line_demo()
    P = np.asarray(durations, float)
    j = su.job_shop(routes, durations, time_limit=20)
    assert j["lower bound"] >= P.sum(axis=1).max() - 1e-9        # the longest job
    assert j["lower bound"] >= P.sum(axis=0).max() - 1e-9        # the busiest machine


# ---------------------------------------------------------------- bi-level
def test_the_response_is_a_step_and_the_switch_point_is_where_the_margins_cross():
    r = su.bilevel(leader_values=[1.0, 0.0], follower_obj=[10.0, 14.0], A=[[1.0, 1.0]],
                   b=[100.0], policy_range=(0.0, 10.0), steps=101, leader_cost=[1.0, 0.0],
                   names=["wheat", "maize"])
    assert len(r["switch points"]) == 1
    assert abs(r["switch points"][0] - 4.0) < 0.15               # 14 - 10
    below = r["curve"][r["curve"]["policy"] < 3.5]["wheat"]
    above = r["curve"][r["curve"]["policy"] > 4.5]["wheat"]
    assert below.max() < 1e-6 and above.min() > 99.9             # flat, flip, flat


def test_an_instrument_that_changes_nothing_is_reported_as_a_transfer():
    r = su.bilevel(leader_values=[1.0, 0.0], follower_obj=[10.0, 40.0], A=[[1.0, 1.0]],
                   b=[100.0], policy_range=(0.0, 5.0), steps=51, leader_cost=[1.0, 0.0])
    assert r["switch points"] == []
    assert any("transfer" in n or "تحويل" in n for n in r["note"])


def test_the_follower_is_optimal_at_every_point_on_the_grid():
    """The curve is traced, not assumed: each point is a solved programme, not an interpolation."""
    r = su.bilevel(leader_values=[1.0, 0.0], follower_obj=[11.0, 15.0],
                   A=[[1.0, 1.0], [2.5, 4.0]], b=[200.0, 640.0], policy_range=(0.0, 12.0),
                   steps=25, leader_cost=[1.0, 0.0], names=["wheat", "maize"])
    for _, row in r["curve"].iterrows():
        x = np.array([row["wheat"], row["maize"]])
        assert x[0] + x[1] <= 200.0 + 1e-6
        assert 2.5 * x[0] + 4.0 * x[1] <= 640.0 + 1e-6
        got = (11.0 + row["policy"]) * x[0] + 15.0 * x[1]
        corner = max((11.0 + row["policy"]) * min(200.0, 640.0 / 2.5), 15.0 * min(200.0, 640.0 / 4))
        assert got >= corner - 1e-6


# ---------------------------------------------------------------- network design
def test_network_design_equals_enumeration_over_every_subset_of_facilities():
    from scipy.optimize import linprog
    for _ in range(6):
        npl, nmk = 4, 4
        f = RNG.uniform(200, 900, npl)
        cap = RNG.uniform(60, 140, npl)
        C = RNG.uniform(1, 9, (npl, nmk))
        d = RNG.uniform(10, 40, nmk)
        d *= min(1.0, 0.8 * cap.sum() / d.sum())
        r = su.network_design(f, cap, C, d)
        best = np.inf
        for k in range(1, npl + 1):
            for comb in itertools.combinations(range(npl), k):
                if cap[list(comb)].sum() < d.sum() - 1e-9:
                    continue
                sub = C[list(comb)]
                A_eq = np.zeros((nmk, len(comb) * nmk))
                for j in range(nmk):
                    A_eq[j, j::nmk] = 1
                A_ub = np.zeros((len(comb), len(comb) * nmk))
                for i in range(len(comb)):
                    A_ub[i, i * nmk:(i + 1) * nmk] = 1
                res = linprog(sub.ravel(), A_ub, cap[list(comb)], A_eq, d,
                              bounds=(0, None))
                if res.success:
                    best = min(best, res.fun + f[list(comb)].sum())
        assert abs(r["total"] - best) < 1e-5


def test_nothing_ships_from_a_facility_that_is_not_open():
    nd = smp.supply_network_demo()
    r = su.network_design(**nd)
    closed = [p for p in nd["plants"] if p not in r["opened"]]
    t = r["table"].set_index("plant")
    assert all(t.loc[c, "shipped"] < 1e-9 for c in closed)
    assert abs(r["total"] - (r["fixed"] + r["transport"])) < 1e-6


def test_every_market_gets_exactly_what_it_asked_for():
    nd = smp.supply_network_demo()
    r = su.network_design(**nd)
    assert np.allclose(r["flows"].sum(axis=0).to_numpy(), nd["demand"], atol=1e-6)


def test_demand_beyond_every_facility_is_refused_rather_than_half_met():
    with pytest.raises(ValueError, match="capacity"):
        su.network_design([100.0], [10.0], [[1.0]], [50.0])


# ---------------------------------------------------------------- demo data
def test_the_routing_demo_needs_more_vehicles_than_the_load_alone_implies():
    """The lesson of the demo: a fleet sized from total demand is sized wrong."""
    v = smp.village_network_demo()
    D = su.distances(v[["lat", "lon"]], kind="haversine", names=v["village"])
    r = su.vrp(D, v["demand (t)"].to_numpy(float), capacity=12.0, depot="Depot")
    assert r["vehicles used"] > r["minimum vehicles"]


def test_the_location_demo_makes_the_two_objectives_disagree():
    D, dem, _ = smp.collection_sites_demo()
    a = su.location(D, p=2, kind="p-median", demand=dem.to_numpy())
    b = su.location(D, p=2, kind="p-center", demand=dem.to_numpy())
    assert set(a["opened"]) != set(b["opened"])


def test_the_lot_sizing_demo_has_the_shape_the_eoq_cannot_handle():
    d = smp.seasonal_demand_demo()["demand (t)"].to_numpy()
    assert (d == 0).sum() >= 2                       # months at nothing
    assert d.max() > 4 * d[d > 0].min()              # and sharp peaks


def test_the_policy_demo_switches_inside_the_range_it_offers():
    r = su.bilevel(**smp.crop_policy_demo(), steps=97)
    lo, hi = smp.crop_policy_demo()["policy_range"]
    assert r["switch points"] and lo < r["switch points"][0] < hi


# ---------------------------------------------------------------- reporting
TOPICS = ["tsp", "vrp", "location", "lotsize", "flowshop", "jobshop", "bilevel", "design"]


@pytest.mark.parametrize("topic", TOPICS)
@pytest.mark.parametrize("lang", ["en", "ar"])
def test_every_topic_has_a_methodology_paragraph_with_distinct_references(topic, lang):
    text, refs = sur.methodology(topic, lang)
    assert len(text) > 500
    assert refs and len(set(refs)) == len(refs)


@pytest.mark.parametrize("topic", TOPICS)
def test_the_arabic_paragraph_is_arabic(topic):
    ar, _ = sur.methodology(topic, "ar")
    letters = [c for c in ar if c.isalpha()]
    arabic = [c for c in letters if "؀" <= c <= "ۿ"]
    assert len(arabic) / len(letters) > 0.9


@pytest.mark.parametrize("topic", TOPICS)
def test_code_keys_are_capitalised_so_the_ui_can_label_and_highlight_them(topic):
    c = sur.code(topic)
    assert set(c) == {"Python", "R", "Stata"}
    assert all(len(v) > 200 for v in c.values())


def test_the_reporters_declare_their_keywords_instead_of_swallowing_them():
    """A reporter with **kw turns a misspelled keyword into a default printed as a fact."""
    import inspect
    for name in ("_tsp", "_vrp", "_loc", "_lot", "_flow", "_job", "_bi", "_design"):
        sig = inspect.signature(getattr(sur, name))
        assert not any(p.kind is p.VAR_KEYWORD for p in sig.parameters.values()), name


# ---------------------------------------------------------------- the page
SUBS = ["route", "site", "lot", "sched", "policy"]


@pytest.mark.parametrize("sub", SUBS)
@pytest.mark.parametrize("lang,mode", [("en", "guided"), ("ar", "expert")])
def test_each_sub_page_renders_without_the_guard_catching_anything(sub, lang, mode):
    assert_renders(lang, label=f"supply/{sub}/{mode}", nav="operations", or_page="supply",
                   or_mode=mode, or_sc_sub=sub)


@pytest.mark.parametrize("method", ["auto", "exact", "heuristic"])
def test_the_routing_page_renders_under_every_method(method):
    assert_renders(nav="operations", or_page="supply", or_sc_sub="route", or_sc_r_me=method)


@pytest.mark.parametrize("method", ["auto", "johnson", "neh", "exact"])
def test_the_scheduling_page_renders_under_every_method(method):
    assert_renders(nav="operations", or_page="supply", or_sc_sub="sched", or_sc_h_me=method)


def test_the_wing_lists_every_model_it_dispatches_including_the_supply_chain():
    import re
    from pathlib import Path
    src = (Path(__file__).resolve().parents[1] / "analytics" / "or_ui.py").read_text()
    listed = re.search(r"pages = \[(.*?)\]", src, re.S).group(1)
    names = re.findall(r'"([a-z]+)"', listed)
    assert "supply" in names
    disp = re.search(r'\{"lp": _lp_page.*?\}\[page\]', src, re.S).group(0)
    assert sorted(names) == sorted(re.findall(r'"([a-z]+)": _', disp))


# ---------------------------------------------------------------- what this release found
def test_the_offline_library_still_draws_on_every_report_module_it_names():
    """Renaming the dispatcher's first parameter silently emptied this library for five modules.
    The only symptom was a retrieval answering from the wrong module, so it is pinned here."""
    from analytics import ai_assistant as aa
    for lang in ("ar", "en"):
        docs = aa._knowledge(lang) if hasattr(aa, "_knowledge") else None
        if docs is None:                        # the builder is private; go through retrieve
            aa.retrieve("test", lang)
            docs = aa._KB.get(lang, [])
        mods = {d["id"].split(":")[0] for d in docs}
        for want in ("panel_report", "impact_report", "fcst_report", "mts_report", "ts_report"):
            assert want in mods, (lang, want, sorted(mods))


def test_no_report_module_names_its_first_parameter_kind():
    """A reporter may take a `kind` of its own; the dispatcher's first argument must not shadow it.
    That collision broke the dynamic programming page in production for two releases."""
    import glob
    import importlib
    import inspect
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    for f in sorted(glob.glob(str(root / "analytics" / "*_report.py"))):
        mod = importlib.import_module(f"analytics.{Path(f).stem}")
        fn = getattr(mod, "methodology", None)
        if fn is None:
            continue
        first = list(inspect.signature(fn).parameters)[0]
        assert first != "kind", f"{Path(f).name}: methodology({first}, ...)"


def test_an_axis_title_does_not_break_a_figure_with_a_second_axis():
    """style_academic used update_yaxes(secondary_y=False), which needs a make_subplots grid and
    raised on the plain figures the platform actually builds."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    from analytics import charts as ch
    f = go.Figure()
    f.add_bar(x=[1, 2], y=[3, 4])
    f.add_scatter(x=[1, 2], y=[0.1, 0.9], yaxis="y2")
    f.update_layout(yaxis2=dict(title="right", overlaying="y", side="right"))
    ch.style_academic(f, "t", x_title="x", y_title="left")
    assert f.layout.yaxis.title.text == "left" and f.layout.yaxis2.title.text == "right"
    g = make_subplots(specs=[[{"secondary_y": True}]])
    g.add_bar(x=[1, 2], y=[3, 4], secondary_y=False)
    g.add_scatter(x=[1, 2], y=[0.1, 0.9], secondary_y=True)
    g.update_yaxes(title_text="right", secondary_y=True)
    ch.style_academic(g, "t", y_title="left")
    assert g.layout.yaxis.title.text == "left" and g.layout.yaxis2.title.text == "right"


def test_no_generated_widget_key_is_also_written_out_by_hand():
    """A helper that builds keys from a prefix can collide with a literal key on the same page.
    `or_ef_s_o` did, and the efficiency page rendered nothing in the deployed app."""
    import re
    from pathlib import Path
    src = (Path(__file__).resolve().parents[1] / "analytics" / "or_ui.py").read_text()
    prefixes = re.findall(r'_ef_pick\([^)]*?"([a-z0-9_]+)"', src)
    generated = {f"{p}_{s}" for p in prefixes for s in ("u", "i", "o")}
    literal = set(re.findall(r'key=f?"([a-z0-9_]+)"', src))
    assert not (generated & literal), sorted(generated & literal)
