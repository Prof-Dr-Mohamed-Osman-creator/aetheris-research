"""Tests for the stochastic Operations Research engines: inventory, queueing, decision and risk.

The pattern is the one used throughout the platform: a closed form is never trusted on its own. Every
formula here is checked against something computed a different way — a brute-force search over the
decision variable, a discrete-event simulation, an independent optimiser, or exhaustive enumeration — and
the identities the theory guarantees (Little's law, Kleinrock's conservation law, EVPI = expected
opportunity loss, roll-back = best pure strategy) are asserted as identities rather than described.
"""
import numpy as np
import pandas as pd
import pytest

from analytics import decision as dcn
from analytics import inventory as inv
from analytics import queueing as q
from data import samples as smp


# ======================================================================
# inventory
# ======================================================================
class TestEOQ:
    def test_matches_brute_force(self):
        D, S, H = 2400.0, 85.0, 3.2
        r = inv.eoq(D, S, H)
        grid = np.arange(1.0, 2000.0, 0.01)
        cost = D / grid * S + grid / 2 * H
        assert r.quantity == pytest.approx(grid[cost.argmin()], abs=0.02)
        assert r.total == pytest.approx(cost.min(), rel=1e-7)

    def test_holding_equals_ordering_at_the_optimum(self):
        r = inv.eoq(5000.0, 120.0, 4.5)
        assert r.holding == pytest.approx(r.ordering, rel=1e-9)

    def test_doubling_the_order_costs_a_quarter_more(self):
        """The classic flatness result: 2Q* costs 1.25 × the optimum, whatever the parameters."""
        for D, S, H in ((1000.0, 50.0, 2.0), (73.0, 9.5, 0.4), (250000.0, 1200.0, 18.0)):
            r = inv.eoq(D, S, H)
            doubled = D / (2 * r.quantity) * S + (2 * r.quantity) / 2 * H
            assert doubled / r.total == pytest.approx(1.25, rel=1e-9)
            halved = D / (r.quantity / 2) * S + (r.quantity / 2) / 2 * H
            assert halved / r.total == pytest.approx(1.25, rel=1e-9)

    def test_production_run_exceeds_the_eoq(self):
        D, S, H, P = 3000.0, 100.0, 2.0, 5000.0
        e, p = inv.eoq(D, S, H), inv.epq(D, S, H, P)
        assert p.quantity == pytest.approx(e.quantity / np.sqrt(1 - D / P), rel=1e-9)
        assert p.quantity > e.quantity
        assert p.total < e.total                    # a gradual build-up holds less stock

    def test_epq_rejects_demand_above_capacity(self):
        with pytest.raises(ValueError):
            inv.epq(6000.0, 100.0, 2.0, 5000.0)

    def test_backorders_against_brute_force(self):
        D, S, H, B = 1200.0, 60.0, 3.0, 9.0
        r = inv.eoq_backorders(D, S, H, B)
        Q = np.arange(1.0, 1200.0, 0.01)
        frac = B / (H + B)
        cost = D / Q * S + H * (Q * frac) ** 2 / (2 * Q) + B * (Q * (1 - frac)) ** 2 / (2 * Q)
        assert r.quantity == pytest.approx(Q[cost.argmin()], abs=0.02)
        assert r.total == pytest.approx(cost.min(), rel=1e-6)
        assert r.quantity > inv.eoq(D, S, H).quantity

    def test_backorders_approach_the_eoq_as_the_penalty_rises(self):
        D, S, H = 1200.0, 60.0, 3.0
        base = inv.eoq(D, S, H).quantity
        assert inv.eoq_backorders(D, S, H, 1e7).quantity == pytest.approx(base, rel=1e-5)


class TestDiscounts:
    def test_all_units_matches_integer_brute_force(self):
        breaks, prices = [0.0, 1000.0, 2000.0], [5.00, 4.80, 4.75]
        D, S, rate = 5000.0, 49.0, 0.20
        r = inv.quantity_discount(D, S, breaks, prices, holding_rate=rate)
        best, bestq = np.inf, None
        for q_ in range(1, 6001):
            price = prices[max(i for i, lo in enumerate(breaks) if q_ >= lo)]
            c = D / q_ * S + q_ / 2 * price * rate + D * price
            if c < best - 1e-12:
                best, bestq = c, q_
        assert r["quantity"] == pytest.approx(bestq, abs=1.0)
        assert r["total"] == pytest.approx(best, rel=1e-6)

    def test_the_chosen_quantity_is_feasible_for_its_price(self):
        breaks, prices = [0.0, 500.0, 1500.0], [10.0, 9.25, 9.0]
        r = inv.quantity_discount(4000.0, 80.0, breaks, prices, holding_rate=0.25)
        lo = max(b for b in breaks if r["quantity"] >= b - 1e-9)
        assert r["quantity"] >= lo - 1e-9
        assert r["price"] == prices[breaks.index(lo)]

    def test_multi_item_matches_an_independent_optimiser(self):
        from scipy.optimize import minimize
        D = np.array([1200.0, 800.0, 2400.0])
        S = np.array([40.0, 55.0, 30.0])
        H = np.array([3.0, 5.0, 1.5])
        space = np.array([2.0, 4.0, 1.0])
        cap = 600.0
        r = inv.multi_item(D, S, H, space=space, limit=cap, kind="space")

        def total(x):
            return float((D / x * S + x / 2 * H).sum())
        out = minimize(total, np.full(3, 50.0), bounds=[(1, 5000)] * 3,
                       constraints=[{"type": "ineq", "fun": lambda x: cap - float((x * space).sum())}])
        assert r["total"] == pytest.approx(float(out.fun), rel=1e-4)
        assert float((r["table"]["order quantity"] * space).sum()) <= cap + 1e-6

    def test_multi_item_leaves_the_constraint_slack_when_it_does_not_bind(self):
        D, S, H = np.array([100.0, 200.0]), np.array([20.0, 20.0]), np.array([2.0, 2.0])
        r = inv.multi_item(D, S, H, space=np.array([1.0, 1.0]), limit=1e6, kind="space")
        for i, (d, s, h) in enumerate(zip(D, S, H)):
            assert r["table"]["order quantity"].iloc[i] == pytest.approx(inv.eoq(d, s, h).quantity,
                                                                         rel=1e-6)


class TestSafetyStock:
    def test_lead_time_variance_combines_both_sources(self):
        r = inv.reorder_point(50.0, 12.0, 4.0, 0.95, sd_lead=0.5)
        expect = np.sqrt(4.0 * 12.0 ** 2 + 50.0 ** 2 * 0.5 ** 2)
        assert r["sigma over lead time"] == pytest.approx(expect, rel=1e-9)

    def test_safety_stock_matches_simulation(self):
        rng = np.random.default_rng(4)
        d, sd, L = 50.0, 12.0, 4.0
        r = inv.reorder_point(d, sd, L, 0.95)
        draws = rng.normal(d * L, sd * np.sqrt(L), 400_000)
        assert float((draws <= r["reorder point"]).mean()) == pytest.approx(0.95, abs=0.003)

    def test_fill_rate_exceeds_the_cycle_service_level(self):
        """A cycle service level of 90% means a stockout in one cycle in ten; the fill rate is the share
        of *units* served, which is always the higher figure and the one a customer notices."""
        r = inv.fill_rate(50.0, 12.0, 4.0, 300.0, service=0.90)
        assert r["fill rate"] > 0.90
        assert 0.0 < r["expected shortage per cycle"] < 300.0

    def test_fill_rate_shortage_matches_numerical_integration(self):
        from scipy.stats import norm
        from scipy.integrate import quad
        d, sd, L, sl = 50.0, 12.0, 4.0, 0.90
        r = inv.fill_rate(d, sd, L, 300.0, service=sl)
        mu, s = d * L, sd * np.sqrt(L)
        rop = d * L + r["safety stock"]
        exact = quad(lambda x: (x - rop) * norm.pdf(x, mu, s), rop, mu + 12 * s)[0]
        assert r["expected shortage per cycle"] == pytest.approx(exact, rel=1e-4)


class TestNewsvendor:
    def test_critical_ratio_against_brute_force(self):
        from scipy.stats import norm
        cost, price, mu, sd = 3.0, 10.0, 400.0, 90.0
        cu, co = price - cost, cost
        r = inv.newsvendor(cost, price, mean=mu, sd=sd)
        assert r["critical ratio"] == pytest.approx(cu / (cu + co), rel=1e-12)
        assert r["quantity"] == pytest.approx(norm.ppf(cu / (cu + co), mu, sd), rel=1e-6)
        rng = np.random.default_rng(11)
        draws = rng.normal(mu, sd, 300_000)
        grid = np.arange(300.0, 520.0, 1.0)
        profit = [float((cu * np.minimum(draws, g) - co * np.maximum(g - draws, 0)).mean()) for g in grid]
        assert r["quantity"] == pytest.approx(grid[int(np.argmax(profit))], abs=4.0)

    def test_discrete_demand_picks_a_listed_quantity(self):
        d = pd.DataFrame({"demand": [100.0, 150.0, 200.0, 250.0],
                          "probability": [0.2, 0.3, 0.35, 0.15]})
        r = inv.newsvendor(4.0, 9.0, demand_values=d["demand"], probabilities=d["probability"])
        assert r["quantity"] in set(d["demand"])
        t = r["table"]
        best = t["expected profit if ordered"].max()
        assert t.loc[t["demand"] == r["quantity"], "expected profit if ordered"].iloc[0] \
            == pytest.approx(best, rel=1e-12)
        assert r["quantity"] == r["best by enumeration"]

    def test_a_higher_shortage_cost_orders_more(self):
        a = inv.newsvendor(5.0, 10.0, mean=200.0, sd=50.0)["quantity"]
        b = inv.newsvendor(5.0, 10.0, shortage_penalty=20.0, mean=200.0, sd=50.0)["quantity"]
        assert b > a


class TestABC:
    def test_criticality_follows_the_item_through_the_sort(self):
        """A regression test: the table is sorted by value, so ratings aligned by position afterwards
        would be handed to the wrong items."""
        s = smp.stock_items_demo()
        a = inv.abc_analysis(s["annual usage"].to_numpy(float) * s["unit cost"].to_numpy(float),
                             names=s["item"].astype(str), criticality=s["criticality"])
        src = dict(zip(s["item"].astype(str), s["criticality"].astype(str)))
        for _, row in a["table"].iterrows():
            assert row["criticality"] == src[row["item"]][0].upper()

    def test_classes_partition_the_items(self):
        a = inv.abc_analysis([100.0, 50.0, 20.0, 5.0, 1.0])
        assert int(a["summary"]["items"].sum()) == 5
        assert a["summary"]["share of value"].sum() == pytest.approx(1.0, rel=1e-12)
        assert a["table"]["cumulative share"].is_monotonic_increasing

    def test_rejects_a_mismatched_rating_list(self):
        with pytest.raises(ValueError):
            inv.abc_analysis([1.0, 2.0, 3.0], criticality=["V", "E"])

    def test_the_demo_shows_a_cheap_vital_item(self):
        s = smp.stock_items_demo()
        a = inv.abc_analysis(s["annual usage"].to_numpy(float) * s["unit cost"].to_numpy(float),
                             names=s["item"].astype(str), criticality=s["criticality"])
        t = a["table"]
        assert not t.loc[(t["class"] == "C") & (t["criticality"] == "V")].empty


# ======================================================================
# queueing
# ======================================================================
class TestQueueIdentities:
    @pytest.mark.parametrize("lam,mu,c", [(0.6, 1.0, 1), (7.0, 2.0, 5), (0.9, 1.0, 1), (12.0, 2.5, 6)])
    def test_littles_law(self, lam, mu, c):
        r = q.mm1(lam, mu) if c == 1 else q.mmc(lam, mu, c)
        assert r.L == pytest.approx(lam * r.W, rel=1e-9)
        assert r.Lq == pytest.approx(lam * r.Wq, rel=1e-9)
        assert r.L == pytest.approx(r.Lq + lam / mu, rel=1e-9)

    @pytest.mark.parametrize("c", [1, 2, 5, 12, 40])
    def test_state_probabilities_sum_to_one(self, c):
        """The closed form for P(n) overflows int64 once n − c passes about 32, which silently gave an
        infinite sum; the ratio recursion that replaced it must stay exact at every scale."""
        r = q.mmc(0.95 * c * 2.0, 2.0, c)
        assert float(r.distribution["P(n)"].sum()) == pytest.approx(1.0, abs=1e-6)
        assert np.isfinite(r.distribution["P(n)"]).all()

    def test_many_servers_and_a_heavy_load_stay_finite(self):
        r = q.mmc(195.0, 2.0, 100)
        assert np.isfinite(r.Lq) and r.Lq > 0
        assert float(r.distribution["P(n)"].sum()) == pytest.approx(1.0, abs=1e-6)

    def test_mmc_reduces_to_mm1(self):
        a, b = q.mm1(0.7, 1.0), q.mmc(0.7, 1.0, 1)
        assert a.Lq == pytest.approx(b.Lq, rel=1e-9)
        assert a.Wq == pytest.approx(b.Wq, rel=1e-9)

    def test_finite_queue_blocks_and_little_still_holds(self):
        r = q.mm1k(1.2, 1.0, 5)
        pb = r.extras["P(full) = P_K"]
        assert 0.0 < pb < 1.0
        eff = r.extras["effective arrival rate"]
        assert eff == pytest.approx(1.2 * (1 - pb), rel=1e-9)
        assert r.L == pytest.approx(eff * r.W, rel=1e-9)
        assert r.Lq == pytest.approx(eff * r.Wq, rel=1e-9)

    def test_an_unstable_system_is_reported_but_a_finite_one_works(self):
        """ρ ≥ 1 is not an error to hide: the model is reported as unstable with an infinite queue,
        because that is the finding. The same load behind a finite waiting room is perfectly stable."""
        u = q.mm1(1.5, 1.0)
        assert u.stable is False
        assert not np.isfinite(u.L) or u.L > 1e12
        r = q.mm1k(1.5, 1.0, 4)          # blocking makes ρ > 1 perfectly stable
        assert np.isfinite(r.L) and r.L <= 4

    @pytest.mark.parametrize("M", [5, 20, 200])
    def test_machine_repair_is_bounded_by_the_population(self, M):
        r = q.finite_source(M, 0.01, 0.5, servers=2)
        assert 0.0 <= r.L <= M
        assert float(r.distribution["P(n)"].sum()) == pytest.approx(1.0, abs=1e-6)


class TestQueueAgainstSimulation:
    def test_mm1_matches_a_discrete_event_run(self):
        r = q.mm1(0.75, 1.0)
        sim = q.simulate(0.75, 1.0, servers=1, n=200_000, seed=7)
        assert sim["Wq"] == pytest.approx(r.Wq, rel=0.06)
        assert sim["Lq"] == pytest.approx(r.Lq, rel=0.08)

    def test_mmc_matches_a_discrete_event_run(self):
        r = q.mmc(5.0, 2.0, 3)
        sim = q.simulate(5.0, 2.0, servers=3, n=200_000, seed=9)
        assert sim["Wq"] == pytest.approx(r.Wq, rel=0.08)

    @pytest.mark.parametrize("cv", [0.0, 0.5, 1.0, 2.0])
    def test_pollaczek_khinchine_across_service_variability(self, cv):
        lam, mu = 0.7, 1.0
        r = q.mg1(lam, 1 / mu, cv / mu)          # the engine takes the service mean and its sd
        expect = (lam / mu) ** 2 * (1 + cv ** 2) / (2 * (1 - lam / mu))
        assert r.Lq == pytest.approx(expect, rel=1e-9)
        if cv == 1.0:
            assert r.Lq == pytest.approx(q.mm1(lam, mu).Lq, rel=1e-9)
        if cv == 0.0:
            assert r.Lq == pytest.approx(q.md1(lam, mu).Lq, rel=1e-9)

    def test_deterministic_service_halves_the_exponential_queue(self):
        assert q.md1(0.8, 1.0).Lq == pytest.approx(q.mm1(0.8, 1.0).Lq / 2, rel=1e-9)


class TestErlang:
    def test_erlang_b_recursion_matches_the_definition(self):
        from math import factorial
        a, c = 4.0, 6
        direct = (a ** c / factorial(c)) / sum(a ** n / factorial(n) for n in range(c + 1))
        assert q.erlang_b(a, c) == pytest.approx(direct, rel=1e-10)

    def test_erlang_b_survives_a_load_that_would_overflow(self):
        v = q.erlang_b(500.0, 400)
        assert 0.0 < v < 1.0 and np.isfinite(v)

    def test_erlang_c_exceeds_erlang_b(self):
        """Waiting is always likelier than blocking at the same load: a queue admits what a loss system
        would turn away."""
        for a, c in ((3.0, 5), (18.0, 22), (0.5, 2)):
            assert q.erlang_c(a, c) > q.erlang_b(a, c)

    def test_optimal_servers_balances_the_two_costs(self):
        r = q.optimal_servers(8.0, 2.0, wait_cost=40.0, server_cost=100.0)
        t = r["table"]
        best = int(r["servers"])
        row = t.loc[t["servers"] == best, "total cost"].iloc[0]
        assert row == pytest.approx(t["total cost"].min(), rel=1e-12)
        assert best >= int(r["minimum for stability"])
        assert t.loc[t["servers"] < int(r["minimum for stability"]), "total cost"].isna().all()


class TestPriority:
    def test_conservation_law_holds_exactly(self):
        """Kleinrock: Σ ρᵢ·Wqᵢ is the same under every non-preemptive discipline. It is ρ that weights it,
        not λ — the distinction matters as soon as the classes differ in service time."""
        d = smp.queue_demo()
        r = q.priority(d["arrival rate"].to_numpy(float), d["service rate"].to_numpy(float))
        assert r["conserved (Σ ρᵢ·Wqᵢ)"] == pytest.approx(r["conserved under FCFS (ρ·Wq)"], rel=1e-12)

    def test_conservation_survives_every_reordering(self):
        import itertools
        lam = np.array([0.9, 2.3, 1.5]); mu = np.array([12.0, 4.0, 6.0])
        base = None
        for perm in itertools.permutations(range(3)):
            r = q.priority(lam[list(perm)], mu[list(perm)])
            if base is None:
                base = r["conserved (Σ ρᵢ·Wqᵢ)"]
            assert r["conserved (Σ ρᵢ·Wqᵢ)"] == pytest.approx(base, rel=1e-12)

    def test_the_mu_rule_minimises_the_mean_wait_per_customer(self):
        import itertools
        lam = np.array([0.9, 2.3, 1.5]); mu = np.array([12.0, 4.0, 6.0])
        means = {}
        for perm in itertools.permutations(range(3)):
            means[perm] = q.priority(lam[list(perm)], mu[list(perm)])["mean wait per customer"]
        best = min(means, key=means.get)
        assert list(best) == list(np.argsort(-mu))

    def test_equal_service_rates_make_the_two_averages_agree(self):
        r = q.priority([0.3, 0.3, 0.3], [1.2, 1.2, 1.2])
        assert r["mean wait per customer"] == pytest.approx(r["mean wait per customer, FCFS"], rel=1e-9)

    def test_priority_helps_the_first_class_and_hurts_the_last(self):
        d = smp.queue_demo()
        t = q.priority(d["arrival rate"].to_numpy(float), d["service rate"].to_numpy(float))["table"]
        assert t["gain from priority"].iloc[0] > 0
        assert t["gain from priority"].iloc[-1] < 0
        assert t["Wq"].is_monotonic_increasing

    def test_an_overloaded_system_is_refused(self):
        with pytest.raises(ValueError):
            q.priority([1.0, 1.0], [1.0, 1.0])


# ======================================================================
# decision under uncertainty and risk
# ======================================================================
def _demo_payoff(probs=(0.30, 0.45, 0.25)):
    d = smp.payoff_demo()
    return dcn.payoff(d.iloc[:, 1:].to_numpy(float), actions=d["plan"].astype(str).tolist(),
                      states=list(d.columns[1:]), probabilities=list(probs))


class TestUnderUncertainty:
    def test_the_demo_is_irreducible_and_the_criteria_disagree(self):
        p = _demo_payoff()
        assert dcn.dominance(p)["dominated"] == []
        picks = set(dcn.under_uncertainty(p, 0.5)["summary"]["chooses"])
        assert len(picks) >= 3

    def test_regret_is_the_column_maximum_less_the_payoff(self):
        p = _demo_payoff()
        m = p.matrix.to_numpy(float)
        assert np.allclose(p.regret.to_numpy(float), m.max(axis=0) - m)
        assert p.regret.to_numpy(float).min() == pytest.approx(0.0, abs=1e-12)

    def test_hurwicz_ends_match_maximin_and_maximax(self):
        p = _demo_payoff()
        def hurwicz(a):
            t = dcn.under_uncertainty(p, a)["summary"]
            return t.loc[t["criterion"].str.startswith("Hurwicz"), "chooses"].iloc[0]
        s = dcn.under_uncertainty(p, 0.5)["summary"].set_index("criterion")["chooses"]
        assert hurwicz(0.0) == s["Wald (maximin)"]
        assert hurwicz(1.0) == s["maximax"]

    def test_switch_points_are_where_the_choice_really_changes(self):
        p = _demo_payoff()
        u = dcn.under_uncertainty(p, 0.5)
        def hurwicz(a):
            t = dcn.under_uncertainty(p, a)["summary"]
            return t.loc[t["criterion"].str.startswith("Hurwicz"), "chooses"].iloc[0]
        assert len(u["switch points"]) >= 1
        for _, row in u["switch points"].iterrows():
            a = float(row["α"])
            assert 0.0 < a < 1.0
            # the reported α is rounded for reading, so step either side of it
            assert hurwicz(max(a - 0.02, 0.0)) != hurwicz(min(a + 0.02, 1.0))

    def test_dominated_actions_are_found(self):
        p = dcn.payoff([[10.0, 20.0], [5.0, 15.0], [12.0, 14.0]], actions=["a", "b", "c"],
                       states=["s1", "s2"])
        assert "b" in dcn.dominance(p)["dominated"]
        assert "a" not in dcn.dominance(p)["dominated"]

    def test_minimisation_flips_every_criterion(self):
        # A1 has the better worst case but the worse best case, so maximin and minimax part company
        m = [[5.0, 6.0], [4.0, 5.5]]
        hi = dcn.under_uncertainty(dcn.payoff(m, maximise=True), 0.5)["summary"]
        lo = dcn.under_uncertainty(dcn.payoff(m, maximise=False), 0.5)["summary"]

        def wald(t):
            return t.loc[t["criterion"].str.startswith("Wald"), "chooses"].iloc[0]
        assert wald(hi) != wald(lo)
        assert "minimax" in lo.loc[0, "criterion"]      # the label follows the sense of the problem


class TestUnderRisk:
    def test_expected_values_are_right_and_ranked(self):
        p = _demo_payoff()
        r = dcn.under_risk(p)
        expect = p.matrix.to_numpy(float) @ np.array([0.30, 0.45, 0.25])
        assert np.allclose(np.sort(r["table"]["expected value"].to_numpy(float)), np.sort(expect))
        assert r["chooses"] == p.actions[int(expect.argmax())]

    def test_evpi_equals_the_expected_opportunity_loss(self):
        """Two routes to the same number, which is why both are reported: the value of perfect
        information is exactly the regret the chosen action is still exposed to."""
        p = _demo_payoff()
        r = dcn.under_risk(p)
        assert r["EVPI"] == pytest.approx(float(r["EOL of the chosen action"]), rel=1e-10)
        chosen = r["table"].set_index("action").loc[r["chooses"]]
        assert r["EVPI"] == pytest.approx(float(chosen["expected regret (EOL)"]), rel=1e-10)

    def test_evpi_is_never_negative_and_vanishes_under_certainty(self):
        p = _demo_payoff()
        assert dcn.under_risk(p)["EVPI"] >= 0
        sure = dcn.payoff(p.matrix.to_numpy(float), actions=p.actions, states=p.states,
                          probabilities=[1.0, 0.0, 0.0])
        assert dcn.under_risk(sure)["EVPI"] == pytest.approx(0.0, abs=1e-12)

    def test_evpi_matches_simulation(self):
        p = _demo_payoff()
        r = dcn.under_risk(p)
        rng = np.random.default_rng(3)
        m = p.matrix.to_numpy(float)
        draws = rng.choice(len(p.states), 400_000, p=[0.30, 0.45, 0.25])
        with_info = m[:, draws].max(axis=0).mean()
        without = m[p.actions.index(r["chooses"]), draws].mean()
        assert with_info - without == pytest.approx(r["EVPI"], rel=0.02)

    def test_bad_probabilities_are_refused(self):
        with pytest.raises(ValueError):
            dcn.payoff([[1.0, 2.0]], probabilities=[0.6, 0.6])
        with pytest.raises(ValueError):
            dcn.payoff([[1.0, 2.0]], probabilities=[1.2, -0.2])


class TestInformation:
    def _likelihood(self, k, acc=0.8):
        L = np.full((k, k), (1 - acc) / (k - 1))
        np.fill_diagonal(L, acc)
        return L

    def test_posteriors_are_proper_and_average_back_to_the_prior(self):
        p = _demo_payoff()
        rev = dcn.bayes_revision(p.probabilities, self._likelihood(len(p.states)))
        post = rev["posterior"].to_numpy(float)          # rows: states, columns: readings
        marg = rev["marginal"].to_numpy(float)
        assert np.allclose(post.sum(axis=0), 1.0)        # each reading's posterior over the states
        assert marg.sum() == pytest.approx(1.0, rel=1e-12)
        back = (post * marg[None, :]).sum(axis=1)        # average back over the readings
        assert np.allclose(back, np.asarray(p.probabilities, float), atol=1e-10)

    def test_evsi_sits_between_zero_and_evpi(self):
        p = _demo_payoff()
        v = dcn.information_value(p, self._likelihood(len(p.states)), cost=0.0)
        assert 0 <= v["EVSI"] <= v["EVPI"] + 1e-9
        assert 0 <= v["efficiency"] <= 1 + 1e-12

    def test_a_perfect_forecast_is_worth_exactly_evpi(self):
        p = _demo_payoff()
        v = dcn.information_value(p, np.eye(len(p.states)), cost=0.0)
        assert v["EVSI"] == pytest.approx(v["EVPI"], rel=1e-9)
        assert v["efficiency"] == pytest.approx(1.0, rel=1e-9)

    def test_a_useless_forecast_is_worth_nothing(self):
        p = _demo_payoff()
        k = len(p.states)
        flat = np.tile(np.asarray(p.probabilities, float), (k, 1))   # the reading says nothing
        v = dcn.information_value(p, flat, cost=0.0)
        assert v["EVSI"] == pytest.approx(0.0, abs=1e-9)

    def test_evsi_matches_simulation(self):
        p = _demo_payoff()
        L = self._likelihood(len(p.states))
        v = dcn.information_value(p, L, cost=0.0)
        rng = np.random.default_rng(17)
        m = p.matrix.to_numpy(float)
        pri = np.asarray(p.probabilities, float)
        n = 300_000
        state = rng.choice(len(pri), n, p=pri)
        read = np.array([rng.choice(len(pri), p=L[s]) for s in state[:60_000]])
        # best action for each reading, from the posterior
        post = dcn.bayes_revision(pri, L)["posterior"].to_numpy(float)
        best = [int((m @ post[:, r]).argmax()) for r in range(len(pri))]
        got = m[[best[r] for r in read], state[:60_000]].mean()
        base = (m @ pri).max()
        assert got - base == pytest.approx(v["EVSI"], abs=0.9)

    def test_a_row_that_does_not_sum_to_one_is_refused(self):
        p = _demo_payoff()
        bad = np.array([[0.8, 0.1, 0.1], [0.2, 0.5, 0.2], [0.1, 0.1, 0.8]])
        with pytest.raises(ValueError):
            dcn.information_value(p, bad)


class TestTree:
    def _spec(self):
        return {"name": "start", "kind": "decision", "children": [
            {"name": "build", "kind": "chance", "payoff": -180, "children": [
                {"name": "high", "kind": "terminal", "probability": 0.55, "payoff": 400},
                {"name": "low", "kind": "decision", "probability": 0.45, "payoff": 100, "children": [
                    {"name": "advertise", "kind": "chance", "payoff": -30, "children": [
                        {"name": "works", "kind": "terminal", "probability": 0.4, "payoff": 180},
                        {"name": "fails", "kind": "terminal", "probability": 0.6, "payoff": 20}]},
                    {"name": "accept", "kind": "terminal", "payoff": 0}]}]},
            {"name": "nothing", "kind": "terminal", "payoff": 0}]}

    def test_roll_back_equals_the_best_pure_strategy(self):
        t = dcn.roll_back(dcn.tree(self._spec()))
        en = dcn.enumerate_strategies(t)
        assert t.value == pytest.approx(float(en["expected value"].max()), rel=1e-10)

    def test_the_optimal_path_is_connected_and_starts_at_the_root(self):
        t = dcn.roll_back(dcn.tree(self._spec()))
        tt = dcn.tree_table(t)
        path = tt.loc[tt["on the optimal path"]]
        assert path["depth"].tolist() == sorted(path["depth"].tolist())
        assert path["depth"].iloc[0] == 0

    def test_chance_nodes_take_the_expected_value_of_their_branches(self):
        t = dcn.roll_back(dcn.tree(self._spec()))
        tt = dcn.tree_table(t).set_index("node")
        kids = tt.loc[["works", "fails"]]
        ev = float((kids["probability"] * kids["value"]).sum())
        assert tt.loc["advertise", "value"] == pytest.approx(ev + tt.loc["advertise", "payoff"],
                                                             rel=1e-9)

    def test_minimising_a_cost_tree_picks_the_cheapest_branch(self):
        spec = {"name": "root", "kind": "decision", "children": [
            {"name": "cheap", "kind": "terminal", "payoff": 10},
            {"name": "dear", "kind": "terminal", "payoff": 90}]}
        assert dcn.roll_back(dcn.tree(spec), maximise=False).chosen == "cheap"
        assert dcn.roll_back(dcn.tree(spec), maximise=True).chosen == "dear"

    def test_branch_probabilities_must_sum_to_one(self):
        spec = {"name": "root", "kind": "chance", "children": [
            {"name": "a", "kind": "terminal", "probability": 0.5, "payoff": 1},
            {"name": "b", "kind": "terminal", "probability": 0.2, "payoff": 2}]}
        with pytest.raises(ValueError):
            dcn.roll_back(dcn.tree(spec))


class TestUtility:
    def test_a_concave_function_gives_a_positive_risk_premium(self):
        r = dcn.utility([1000.0, 400.0, 0.0], [0.3, 0.5, 0.2], "exponential", 0.001)
        assert r["risk premium"] > 0
        assert r["certainty equivalent"] < r["expected value"]
        assert r["attitude"] == "risk-averse"

    def test_a_linear_function_is_indifferent_to_risk(self):
        r = dcn.utility([1000.0, 400.0, 0.0], [0.3, 0.5, 0.2], "linear")
        assert r["risk premium"] == pytest.approx(0.0, abs=1e-8)
        assert r["certainty equivalent"] == pytest.approx(r["expected value"], rel=1e-9)
        assert r["attitude"] == "risk-neutral"

    def test_the_premium_grows_with_aversion(self):
        prem = [dcn.utility([1000.0, 0.0], [0.5, 0.5], "exponential", a)["risk premium"]
                for a in (0.0005, 0.001, 0.002, 0.004)]
        assert all(b > a for a, b in zip(prem, prem[1:]))

    def test_the_certainty_equivalent_inverts_the_utility(self):
        for kind, par in (("exponential", 0.001), ("log", 1.0), ("power", 0.5), ("quadratic", 0.0004)):
            r = dcn.utility([900.0, 300.0, 50.0], [0.25, 0.5, 0.25], kind, par, wealth=1000.0)
            assert np.isfinite(r["certainty equivalent"])
            assert r["certainty equivalent"] <= r["expected value"] + 1e-6

    def test_the_curve_is_monotone_in_aversion(self):
        c = dcn.risk_attitude_curve([800.0, 100.0], [0.5, 0.5], "exponential")
        assert c["certainty equivalent"].is_monotonic_decreasing


class TestRiskEfficiency:
    def _returns(self):
        return smp.farm_returns_demo().drop(columns="year").to_numpy(float)

    def test_mean_variance_matches_an_independent_quadratic_solver(self):
        from scipy.optimize import minimize
        R = self._returns()
        r = dcn.mean_variance(R, targets=10)
        f = r["frontier"]
        V = np.cov(R, rowvar=False)
        mu = R.mean(axis=0)
        row = f.iloc[len(f) // 2]
        target = float(row["expected return"])
        out = minimize(lambda w: float(w @ V @ w), np.full(R.shape[1], 1 / R.shape[1]),
                       bounds=[(0, 1)] * R.shape[1],
                       constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1},
                                    {"type": "eq", "fun": lambda w: float(w @ mu) - target}])
        assert float(row["std dev"]) == pytest.approx(np.sqrt(out.fun), rel=1e-3)

    def test_diversification_beats_every_single_activity(self):
        """The demo is built on a strongly negative correlation, so the least risky efficient plan must
        be steadier than the steadiest activity on its own."""
        R = self._returns()
        f = dcn.mean_variance(R, targets=15)["frontier"]
        assert f["std dev"].min() < R.std(axis=0, ddof=1).min()

    def test_frontier_weights_are_a_proper_plan(self):
        R = self._returns()
        r = dcn.mean_variance(R, names=["w", "c", "b", "e"], targets=8)
        f = r["frontier"]
        w = f[["w", "c", "b", "e"]].to_numpy(float)
        assert "minimum variance" in r
        assert np.allclose(w.sum(axis=1), 1.0, atol=1e-6)
        assert (w >= -1e-7).all()

    def test_the_frontier_slopes_the_right_way(self):
        f = dcn.mean_variance(self._returns(), targets=12)["frontier"]
        y = f["expected return"] if "expected return" in f else f["expected income"]
        assert pd.Series(np.asarray(y, float)).is_monotonic_increasing
        # only the efficient branch rises in risk; below the minimum-variance plan the locus turns back
        eff = f[f["efficient"]].reset_index(drop=True)
        assert eff["std dev"].is_monotonic_increasing
        assert not eff.empty

    def test_motad_deviation_matches_its_definition(self):
        R = self._returns()
        r = dcn.motad(R, names=list("abcd"), targets=8)
        f = r["frontier"]
        row = f.iloc[len(f) // 2]
        w = row[list("abcd")].to_numpy(float)
        income = R @ w
        mad = float(np.abs(income - income.mean()).mean())
        assert float(row["mean absolute deviation"]) == pytest.approx(mad, rel=1e-5)

    def test_target_motad_only_counts_shortfalls(self):
        R = self._returns()
        tgt = float(R.mean() * 0.8)
        r = dcn.motad(R, targets=6, target_income=tgt)
        t = r["target motad"]
        assert (t["expected shortfall"] >= -1e-9).all()
        row = t.iloc[len(t) // 2]
        w = row[[c for c in t.columns if c in r["frontier"].columns
                 and c not in ("expected income", "mean absolute deviation")]].to_numpy(float)
        if w.size == R.shape[1]:
            short = np.maximum(tgt - R @ w, 0).mean()
            assert float(row["expected shortfall"]) == pytest.approx(short, rel=1e-4, abs=1e-6)

    def test_safety_first_z_matches_a_random_search(self):
        R = self._returns()
        dis = float(R.mean(axis=0).min() * 0.9)
        r = dcn.safety_first(R, disaster=dis)
        rng = np.random.default_rng(23)
        w = rng.dirichlet(np.ones(R.shape[1]), 80_000)
        inc = w @ R.mean(axis=0)
        sd = np.sqrt(np.einsum("ij,jk,ik->i", w, np.cov(R, rowvar=False), w))
        z = (inc - dis) / np.where(sd > 0, sd, np.inf)
        assert r["z"] >= z.max() - 1e-3

    def test_safety_first_prefers_safety_to_income(self):
        R = self._returns()
        r = dcn.safety_first(R, disaster=float(R.mean(axis=0).min() * 0.9))
        assert r["expected income"] <= (r["expected-income plan"].to_numpy(float)
                                        @ R.mean(axis=0)) + 1e-6

    def test_first_degree_dominance_is_detected(self):
        a = np.array([10.0, 12.0, 14.0, 16.0])
        b = a - 1.0
        v = dcn.stochastic_dominance(a, b, names=("a", "b"))["verdict"]
        assert "first" in v.lower()

    def test_second_degree_without_first(self):
        """Same mean, less spread: every risk-averse decision maker prefers it, but not everyone does."""
        a = np.array([100.0, 100.0, 100.0, 100.0])
        b = np.array([40.0, 80.0, 120.0, 160.0])
        v = dcn.stochastic_dominance(a, b, names=("a", "b"))["verdict"].lower()
        assert "second" in v and "first" not in v

    def test_the_dominated_branch_is_flagged_and_excluded(self):
        """A plan below the minimum-variance point gives up return and takes on risk, so it is not part
        of the efficient set and must not be presented as though it were."""
        R = smp.farm_returns_demo().drop(columns="year").to_numpy(float)
        r = dcn.mean_variance(R, targets=20)
        f, eff = r["frontier"], r["efficient frontier"]
        assert 0 < len(eff) <= len(f)
        # the defining property: nothing on the frontier beats an efficient point on both counts
        ret, sd = f["expected return"].to_numpy(float), f["std dev"].to_numpy(float)
        for _, row in eff.iterrows():
            beaten = (ret > row["expected return"] + 1e-6) & (sd < row["std dev"] - 1e-6)
            assert not beaten.any(), f"{row['expected return']} / {row['std dev']} is dominated"
        # and every point left out is beaten by one that was kept
        for _, row in f[~f["efficient"]].iterrows():
            better = eff[(eff["expected return"] >= row["expected return"] - 1e-9)
                         & (eff["std dev"] <= row["std dev"] + 1e-9)]
            assert not better.empty
        # the least risky efficient plan is the least risky plan on the whole locus
        assert eff["std dev"].min() == pytest.approx(f["std dev"].min(), rel=1e-6)
        assert eff["std dev"].min() == pytest.approx(r["minimum variance"]["std dev"], rel=1e-3)

    def test_crossing_distributions_are_inconclusive(self):
        R = smp.farm_returns_demo()
        v = dcn.stochastic_dominance(R["cotton"].to_numpy(float), R["barley"].to_numpy(float),
                                     names=("cotton", "barley"))["verdict"].lower()
        assert "neither" in v or "no" in v


class TestMonteCarlo:
    def test_a_linear_model_matches_its_analytic_mean(self):
        r = dcn.monte_carlo(lambda a, b: a * b, {"a": ("normal", 10.0, 2.0),
                                                 "b": ("normal", 5.0, 1.0)}, n=200_000, seed=5)
        assert r["mean"] == pytest.approx(50.0, rel=0.01)
        assert r["std dev"] == pytest.approx(np.sqrt(25 * 4 + 100 * 1 + 4 * 1), rel=0.03)

    def test_percentiles_are_ordered_and_the_threshold_probability_is_right(self):
        r = dcn.monte_carlo(lambda x: x, {"x": ("normal", 0.0, 1.0)}, n=200_000, seed=6,
                            threshold=0.0)
        v = list(r["percentiles"].values())
        assert v == sorted(v)
        assert r["P(below threshold)"] == pytest.approx(0.5, abs=0.01)

    def test_the_tornado_ranks_the_real_driver_first(self):
        r = dcn.monte_carlo(lambda a, b: 10 * a + b, {"a": ("normal", 0.0, 1.0),
                                                      "b": ("normal", 0.0, 1.0)}, n=80_000, seed=8)
        assert r["tornado"]["input"].iloc[0] == "a"
        assert abs(r["tornado"]["rank correlation with the outcome"].iloc[0]) > 0.9

    def test_a_constant_input_is_named_not_correlated(self):
        r = dcn.monte_carlo(lambda a, f: a + f, {"a": ("normal", 0.0, 1.0), "f": ("fixed", 3.0)},
                            n=20_000, seed=2)
        assert "f" not in set(r["tornado"]["input"])
        assert any("f" in n for n in r["note"])

    def test_triangular_draws_respect_their_support(self):
        r = dcn.monte_carlo(lambda t: t, {"t": ("triangular", 2.0, 3.0, 5.0)}, n=50_000, seed=1)
        assert r["draws"].min() >= 2.0 - 1e-9
        assert r["draws"].max() <= 5.0 + 1e-9
        assert r["mean"] == pytest.approx((2 + 3 + 5) / 3, rel=0.02)

    def test_the_same_seed_reproduces_the_run(self):
        kw = dict(n=10_000, seed=99)
        a = dcn.monte_carlo(lambda x: x ** 2, {"x": ("uniform", 0.0, 1.0)}, **kw)
        b = dcn.monte_carlo(lambda x: x ** 2, {"x": ("uniform", 0.0, 1.0)}, **kw)
        assert a["mean"] == b["mean"]
        assert np.allclose(a["draws"], b["draws"])
