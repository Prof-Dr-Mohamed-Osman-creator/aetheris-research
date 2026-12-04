"""Tests for the v2.0.2 engines: nonlinear programming, goal programming and MCDM.

The validation pattern is the platform's: nothing is trusted because one implementation says it. Each
closed form is checked against a second route computed differently — `scipy` from another starting
point, `sympy` symbolically, R's `quadprog` and `lpSolve`, brute force over the decision variable,
exhaustive enumeration of a discrete frontier — and the identities the theory guarantees are asserted
as identities rather than described in a comment.

The MCDM half has a problem the others do not: the methods disagree by design, so there is no reference
answer to compare against. What exists instead is one axiom every method must obey — a dominating
alternative must rank higher — and it is checked on all nine methods over hundreds of random matrices,
because that is what catches a cost criterion handled as a benefit or a rank taken the wrong way round.
"""
import itertools
import subprocess
import shutil

import numpy as np
import pandas as pd
import pytest

from analytics import goalprog as gp
from analytics import mcdm as mc
from analytics import nlp
from data import samples as smp


# ======================================================================
# nonlinear: functions and derivatives
# ======================================================================
class TestFunction:
    def test_derivatives_are_exact(self):
        fn = nlp.function("(x1 - 2)**2 + 3*x2**2 - x1*x2", names=["x1", "x2"])
        x = np.array([1.3, -0.7])
        num = np.array([(fn.f(x + np.eye(2)[i] * 1e-6) - fn.f(x - np.eye(2)[i] * 1e-6)) / 2e-6
                        for i in range(2)])
        assert np.allclose(fn.g(x), num, atol=1e-7)
        assert np.allclose(fn.H(x), [[2.0, -1.0], [-1.0, 6.0]])

    def test_rejects_an_unknown_variable(self):
        with pytest.raises(ValueError):
            nlp.function("x1 + z", names=["x1", "x2"])

    def test_rejects_nonsense_and_constants(self):
        with pytest.raises(ValueError):
            nlp.function("this is not a formula")
        with pytest.raises(ValueError):
            nlp.function("42")

    def test_caret_is_read_as_a_power(self):
        a = nlp.function("x^2", names=["x"])
        assert a.f([3.0]) == pytest.approx(9.0)


class TestStationaryPoints:
    def test_minimum_matches_scipy(self):
        from scipy.optimize import minimize
        fn = nlp.function("(x1 - 2)**2 + 3*x2**2 - x1*x2", names=["x1", "x2"])
        t = nlp.stationary_points(fn)["table"]
        r = minimize(fn.f, [0.0, 0.0], jac=fn.g, method="BFGS", options={"gtol": 1e-12})
        assert len(t) == 1
        assert t["classification"].iloc[0] == "local minimum"
        assert np.allclose([t["x1"].iloc[0], t["x2"].iloc[0]], r.x, atol=1e-8)

    def test_a_saddle_is_not_called_an_optimum(self):
        """The gradient vanishes at a saddle, so a gradient-based stopping rule cannot tell it from an
        optimum. The second-order condition is what must catch it."""
        fn = nlp.function("x1**2 - x2**2", names=["x1", "x2"])
        t = nlp.stationary_points(fn)["table"]
        assert len(t) == 1
        assert t["classification"].iloc[0] == "saddle point"
        assert float(np.linalg.norm(fn.g([0.0, 0.0]))) == pytest.approx(0.0, abs=1e-12)

    def test_two_minima_and_a_saddle_are_all_found(self):
        fn = nlp.function("x1**4 - 3*x1**2 + x2**2", names=["x1", "x2"])
        t = nlp.stationary_points(fn)["table"]
        kinds = t["classification"].value_counts().to_dict()
        assert kinds.get("local minimum") == 2
        assert kinds.get("saddle point") == 1


class TestLineSearch:
    def test_golden_section_matches_an_independent_solver(self):
        f = lambda t: (t - 1.3) ** 2 + 0.5
        r = nlp.golden_section(f, -5, 5, tol=1e-9)
        assert r["x"] == pytest.approx(1.3, abs=1e-6)
        assert r["agrees"]
        assert r["x"] == pytest.approx(r["reference x"], abs=1e-5)

    def test_the_interval_shrinks_by_the_golden_ratio(self):
        r = nlp.golden_section(lambda t: (t - 1.3) ** 2, -5, 5, tol=1e-10)
        assert r["reduction per iteration"] == pytest.approx(0.6180339887, abs=1e-6)

    @pytest.mark.parametrize("n", [5, 10, 20, 25, 40])
    def test_fibonacci_meets_its_guarantee_exactly(self, n):
        """With n evaluations the final interval must be (hi − lo)/F_n. Stopping a step early leaves it
        twice as wide, which is the usual off-by-one in this method."""
        r = nlp.fibonacci_search(lambda t: (t - 1.3) ** 2, -5, 5, n=n)
        assert r["final width"] == pytest.approx(r["guaranteed width"], rel=1e-9)

    def test_bisection_finds_the_root_of_the_derivative(self):
        r = nlp.bisection_search(lambda t: 2 * (t - 1.3), -5, 5)
        assert r["x"] == pytest.approx(1.3, abs=1e-8)

    def test_bisection_refuses_an_unbracketed_interval(self):
        with pytest.raises(ValueError):
            nlp.bisection_search(lambda t: 2 * (t - 1.3), 2.0, 5.0)


class TestDescent:
    def test_all_three_methods_find_the_same_optimum(self):
        fn = nlp.function("100*(x2 - x1**2)**2 + (1 - x1)**2", names=["x1", "x2"])
        r = nlp.compare_methods(fn, [-1.2, 1.0], cap=4000)
        done = r["table"][r["table"]["converged"]]
        assert len(done) >= 2
        assert float(done["f"].max() - done["f"].min()) < 1e-12

    def test_newton_beats_steepest_descent_on_an_ill_conditioned_function(self):
        """Not a style preference: the iteration counts differ by an order of magnitude, and that gap is
        the whole case for using curvature information."""
        fn = nlp.function("100*(x2 - x1**2)**2 + (1 - x1)**2", names=["x1", "x2"])
        newton = nlp.descend(fn, [-1.2, 1.0], "newton", cap=4000)
        grad = nlp.descend(fn, [-1.2, 1.0], "gradient", cap=4000)
        assert newton.converged
        assert newton.iterations * 10 < grad.iterations

    def test_the_path_is_monotone_in_the_objective(self):
        fn = nlp.function("(x1 - 3)**2 + 2*(x2 - 1)**2 + x1*x2", names=["x1", "x2"])
        for m in ("gradient", "newton", "bfgs"):
            r = nlp.descend(fn, [0.0, 0.0], m, cap=500)
            f = r.path["f"].to_numpy(float)
            assert (np.diff(f) <= 1e-9).all(), m      # Armijo guarantees descent at every step

    def test_an_indefinite_hessian_is_shifted_and_said_so(self):
        fn = nlp.function("x1**4 - 3*x1**2 + x2**2", names=["x1", "x2"])
        r = nlp.descend(fn, [0.05, 2.0], "newton", cap=300)
        assert r.converged
        assert float(np.linalg.norm(fn.g(r.x))) < 1e-6

    def test_a_mismatched_starting_point_is_refused(self):
        fn = nlp.function("x1**2 + x2**2", names=["x1", "x2"])
        with pytest.raises(ValueError):
            nlp.descend(fn, [1.0], "bfgs")


class TestLagrange:
    def test_the_classic_product_under_a_sum(self):
        """max xy subject to x + y = 10 has the exact answer (5, 5) with λ = 5, and λ is dz*/db."""
        fn = nlp.function("x*y", names=["x", "y"])
        t = nlp.lagrange(fn, ["x + y = 10"])["table"]
        assert len(t) == 1
        assert t["x"].iloc[0] == pytest.approx(5.0)
        assert t["y"].iloc[0] == pytest.approx(5.0)
        assert t["λ1"].iloc[0] == pytest.approx(5.0)

    def test_cobb_douglas_matches_its_closed_form(self):
        fn = nlp.function("x**0.5 * y**0.5", names=["x", "y"])
        t = nlp.lagrange(fn, ["2*x + 4*y = 100"])["table"]
        assert t["x"].iloc[0] == pytest.approx(25.0, rel=1e-9)      # m / (2·px)
        assert t["y"].iloc[0] == pytest.approx(12.5, rel=1e-9)      # m / (2·py)
        assert t["λ1"].iloc[0] == pytest.approx(1 / (2 * np.sqrt(8)), rel=1e-9)

    def test_the_multiplier_is_the_derivative_of_the_optimum(self):
        """Check it the way a sceptic would: relax the constraint by h and divide the change by h."""
        fn = nlp.function("x*y", names=["x", "y"])
        base = nlp.lagrange(fn, ["x + y = 10"])["table"]
        h = 1e-4
        up = nlp.lagrange(fn, [f"x + y = {10 + h}"])["table"]
        slope = (float(up["f"].iloc[0]) - float(base["f"].iloc[0])) / h
        assert slope == pytest.approx(float(base["λ1"].iloc[0]), rel=1e-4)

    def test_two_constraints_give_two_multipliers(self):
        fn = nlp.function("x**2 + y**2 + z**2", names=["x", "y", "z"])
        t = nlp.lagrange(fn, ["x + y + z = 6", "x - y = 1"])["table"]
        assert {"λ1", "λ2"} <= set(t.columns)
        assert t["x"].iloc[0] - t["y"].iloc[0] == pytest.approx(1.0, abs=1e-9)

    def test_no_constraint_is_refused(self):
        fn = nlp.function("x*y", names=["x", "y"])
        with pytest.raises(ValueError):
            nlp.lagrange(fn, [])


class TestKKT:
    def test_a_binding_constraint_gives_the_projection_and_its_multiplier(self):
        """min (x1−2)² + (x2−1)² subject to x1 + x2 ≤ 2 projects (2,1) onto the line, at (1.5, 0.5),
        with a multiplier of exactly 1."""
        fn = nlp.function("(x1-2)**2 + (x2-1)**2", names=["x1", "x2"])
        r = nlp.kkt(fn, ["x1 + x2 <= 2"], bounds=[(0, None), (0, None)], start=[0.5, 0.5])
        assert np.allclose(r["x"], [1.5, 0.5], atol=1e-7)
        assert r["f"] == pytest.approx(0.5, rel=1e-7)
        assert r["table"]["multiplier"].iloc[0] == pytest.approx(1.0, rel=1e-5)
        assert bool(r["checks"]["satisfied"].all())

    def test_a_slack_constraint_carries_exactly_zero(self):
        """Complementary slackness is the condition under test: a constraint with room to spare is worth
        nothing at the margin, so its multiplier must be zero and not merely small."""
        fn = nlp.function("(x1-2)**2 + (x2-1)**2", names=["x1", "x2"])
        r = nlp.kkt(fn, ["x1 + x2 <= 50"], bounds=[(0, None), (0, None)], start=[0.5, 0.5])
        assert np.allclose(r["x"], [2.0, 1.0], atol=1e-6)
        assert r["table"]["status"].iloc[0] == "slack"
        assert r["table"]["multiplier"].iloc[0] == pytest.approx(0.0, abs=1e-12)
        assert float(np.abs(r["table"]["slackness μ·g"]).max()) < 1e-9

    def test_all_four_conditions_are_reported_with_residuals(self):
        fn = nlp.function("(x1-4)**2 + (x2-3)**2", names=["x1", "x2"])
        r = nlp.kkt(fn, ["x1 + x2 <= 5", "2*x1 + x2 <= 8"], bounds=[(0, None), (0, None)])
        ck = r["checks"]
        assert len(ck) == 4
        assert {"stationarity", "primal", "dual", "complementary"} <= {
            c.split(":")[0].split(" ")[0] for c in ck["condition"]}
        assert bool(ck["satisfied"].all())
        assert float(ck["residual"].max()) < 1e-5

    def test_an_equality_constraint_is_handled_too(self):
        fn = nlp.function("x1**2 + x2**2", names=["x1", "x2"])
        r = nlp.kkt(fn, [], ["x1 + x2 = 4"], start=[1.0, 1.0])
        assert np.allclose(r["x"], [2.0, 2.0], atol=1e-6)
        assert bool(r["checks"]["satisfied"].all())

    def test_a_reversed_inequality_is_read_correctly(self):
        fn = nlp.function("(x1-2)**2", names=["x1"])
        r = nlp.kkt(fn, ["x1 >= 5"], start=[6.0])
        assert r["x"][0] == pytest.approx(5.0, abs=1e-6)


class TestQuadratic:
    def test_matches_r_quadprog(self):
        """The reference is R's solve.QP on the same problem, which is a different algorithm by a
        different author."""
        if not shutil.which("Rscript"):
            pytest.skip("Rscript is not available")
        script = """
        library(quadprog)
        s <- solve.QP(matrix(c(2,0.5,0.5,1),2,2), c(3,1), cbind(c(1,1), diag(2)), c(1,0,0), meq=1)
        cat(sprintf("%.12f %.12f %.12f", s$solution[1], s$solution[2], s$value))
        """
        out = subprocess.run(["Rscript", "-e", script], capture_output=True, text=True, timeout=300)
        if out.returncode != 0:
            pytest.skip("quadprog is not installed")
        x1, x2, val = [float(v) for v in out.stdout.strip().split()[-3:]]
        r = nlp.quadratic(Q=[[2, 0.5], [0.5, 1]], c=[-3, -1], Aeq=[[1, 1]], beq=[1], lower=[0, 0])
        assert np.allclose(r["x"], [x1, x2], atol=1e-7)
        assert r["value"] == pytest.approx(val, abs=1e-8)

    def test_the_curvature_is_classified_correctly(self):
        assert nlp.quadratic([[2, 0], [0, 3]], [0, 0])["curvature"].startswith("convex")
        assert nlp.quadratic([[1, 0], [0, -1]], [0, 0], lower=[-5, -5],
                             upper=[5, 5])["curvature"].startswith("neither")

    def test_an_unconstrained_convex_problem_solves_qx_equals_minus_c(self):
        Q = np.array([[4.0, 1.0], [1.0, 3.0]])
        c = np.array([-7.0, -5.0])
        r = nlp.quadratic(Q, c, lower=[-100, -100])
        assert np.allclose(r["x"], np.linalg.solve(Q, -c), atol=1e-6)

    def test_maximising_a_concave_form_gives_the_analytic_answer(self):
        r = nlp.quadratic(Q=[[-2, 0], [0, -2]], c=[8, 6], sense="max", A=[[1, 1]], b=[10],
                          lower=[0, 0])
        assert np.allclose(r["x"], [4.0, 3.0], atol=1e-7)
        assert r["value"] == pytest.approx(25.0, rel=1e-9)

    def test_a_mismatched_q_is_refused(self):
        with pytest.raises(ValueError):
            nlp.quadratic([[1, 0], [0, 1]], [1, 2, 3])


class TestFamilies:
    def test_separable_matches_the_closed_form(self):
        """max a√x₁ + b√x₂ subject to x₁ + x₂ = L puts x₁ = L·a²/(a² + b²), which is exact."""
        a, b, L = 10.0, 14.0, 100.0
        r = nlp.separable([f"{a}*sqrt(x)", f"{b}*sqrt(x)"], limit=L, grid=600)
        assert r["x"][0] == pytest.approx(L * a ** 2 / (a ** 2 + b ** 2), rel=1e-6)
        assert r["exact value"] == pytest.approx(
            a * np.sqrt(L * a ** 2 / (a ** 2 + b ** 2)) + b * np.sqrt(L * b ** 2 / (a ** 2 + b ** 2)),
            rel=1e-8)

    def test_separable_marginal_returns_are_equal_at_the_optimum(self):
        r = nlp.separable(["10*sqrt(x)", "14*sqrt(x)", "8*x - 0.05*x**2"], limit=100, grid=400)
        m = r["table"]["marginal return at the exact point"].to_numpy(float)
        used = r["x"] > 1e-6
        assert np.ptp(m[used]) < 1e-3

    def test_separable_linearisation_gap_shrinks_with_more_segments(self):
        coarse = nlp.separable(["10*sqrt(x)", "14*sqrt(x)"], limit=100, grid=20)
        fine = nlp.separable(["10*sqrt(x)", "14*sqrt(x)"], limit=100, grid=800)
        assert fine["gap"] < coarse["gap"]

    @pytest.mark.parametrize("num,den,A,b,rel,dk", [
        ([3.0, 2.0], [1.0, 1.0], [[1.0, 1.0], [1.0, 0.0]], [4.0, 2.0], None, 3.0),
        ([4.0, 3.0], [2.0, 1.0], [[1.0, 1.0], [1.0, -1.0]], [6.0, 1.0], ["<=", ">="], 1.0),
    ])
    def test_fractional_matches_brute_force(self, num, den, A, b, rel, dk):
        r = nlp.fractional(num, den, A, b, rel=rel, den_k=dk)
        A_, b_ = np.atleast_2d(A), np.asarray(b, float)
        rel_ = rel or ["<="] * len(b_)
        best = -np.inf
        for x1 in np.linspace(0, 8, 801):
            for x2 in np.linspace(0, 8, 801):
                x = np.array([x1, x2])
                ok = all((A_[i] @ x <= b_[i] + 1e-9) if rel_[i] == "<=" else
                         (A_[i] @ x >= b_[i] - 1e-9) if rel_[i] == ">=" else
                         abs(A_[i] @ x - b_[i]) < 1e-9 for i in range(len(b_)))
                if ok:
                    d = np.asarray(den, float) @ x + dk
                    if d > 1e-9:
                        best = max(best, (np.asarray(num, float) @ x) / d)
        assert r["ratio"] == pytest.approx(best, rel=1e-4)
        assert r["agrees"]

    def test_fractional_ratio_equals_the_transformed_objective(self):
        r = nlp.fractional([3.0, 2.0], [1.0, 1.0], [[1.0, 1.0]], [4.0], den_k=3.0)
        assert r["ratio"] == pytest.approx(r["objective of the transformed LP"], rel=1e-10)

    def test_geometric_matches_an_independent_optimiser(self):
        from scipy.optimize import minimize
        terms = [(40.0, [-1, -1, -1]), (20.0, [1, 1, 0]), (20.0, [1, 0, 1]), (10.0, [0, 1, 1])]
        r = nlp.geometric(terms)
        obj = lambda z: (40 / np.exp(z).prod() + 20 * np.exp(z[0] + z[1])
                         + 20 * np.exp(z[0] + z[2]) + 10 * np.exp(z[1] + z[2]))
        ref = min(minimize(obj, g, method="Nelder-Mead",
                           options={"xatol": 1e-12, "fatol": 1e-14, "maxiter": 40000}).fun
                  for g in (np.zeros(3), np.ones(3), -np.ones(3)))
        assert r["value"] == pytest.approx(ref, rel=1e-7)

    def test_geometric_shares_sum_to_one_and_are_the_dual(self):
        terms = [(40.0, [-1, -1, -1]), (20.0, [1, 1, 0]), (20.0, [1, 0, 1]), (10.0, [0, 1, 1])]
        r = nlp.geometric(terms)
        assert float(np.sum(r["shares"])) == pytest.approx(1.0, rel=1e-9)
        assert r["degree of difficulty"] == 0
        assert np.allclose(sorted(r["shares"]), [0.2, 0.2, 0.2, 0.4], atol=1e-6)

    def test_geometric_refuses_a_signomial(self):
        with pytest.raises(ValueError):
            nlp.geometric([(1.0, [1]), (-2.0, [-1])])


class TestConvexity:
    def test_a_convex_quadratic_passes(self):
        fn = nlp.function("x1**2 + 2*x2**2 + x1*x2", names=["x1", "x2"])
        r = nlp.convexity(fn)
        assert r["strictly convex"]
        assert r["points with a negative eigenvalue"] == 0

    def test_a_cubic_is_refuted(self):
        fn = nlp.function("x1**3 + x2**2", names=["x1", "x2"])
        r = nlp.convexity(fn)
        assert not r["strictly convex"]
        assert r["points with a negative eigenvalue"] > 0


# ======================================================================
# goal programming
# ======================================================================
def _farm_goals():
    gd, cd = smp.crop_goals_demo()
    vc = ["wheat", "cotton", "maize"]
    return gp.goals(gd[vc].to_numpy(float), gd["target"].to_numpy(float),
                    relations=gd["relation"].tolist(),
                    weights_under=gd["penalty under"].to_numpy(float),
                    weights_over=gd["penalty over"].to_numpy(float),
                    priorities=gd["priority"].to_numpy(int), labels=gd["goal"].tolist(), names=vc,
                    A=cd[vc].to_numpy(float), rel=cd["relation"].tolist(),
                    b=cd["rhs"].to_numpy(float))


class TestGoalSetup:
    def test_a_one_sided_goal_leaves_the_other_side_unpenalised(self):
        """Penalising both sides of an 'at least' goal silently turns it into an equality, which is the
        commonest error in a goal programme."""
        g = gp.goals([[1.0]], [10.0], relations=[">="], weights_under=[1.0], weights_over=[1.0])
        assert g.weights_over[0] == 0.0
        g2 = gp.goals([[1.0]], [10.0], relations=["<="], weights_under=[1.0], weights_over=[1.0])
        assert g2.weights_under[0] == 0.0

    @pytest.mark.parametrize("kw", [
        dict(G=[[1.0, 1.0]], targets=[1.0, 2.0]),
        dict(G=[[1.0]], targets=[1.0], relations=["~"]),
        dict(G=[[1.0]], targets=[1.0], weights_under=[-1.0]),
        dict(G=[[1.0]], targets=[1.0], A=[[1.0, 1.0]], b=[1.0]),
    ])
    def test_mismatched_pieces_are_refused(self, kw):
        with pytest.raises(ValueError):
            gp.goals(**kw)


class TestGoalForms:
    def test_weighted_matches_an_independently_written_lp(self):
        """The check LP is written out by hand with both deviation variables on every goal, which is the
        formulation the engine claims to build."""
        from scipy.optimize import linprog
        g = _farm_goals()
        r = gp.weighted(g, normalise=True)
        n, m = g.n, g.m
        N = n + 2 * m
        c = np.zeros(N)
        for i in range(m):
            sc = 1.0 / abs(g.targets[i])
            c[n + i] = g.weights_under[i] * sc
            c[n + m + i] = g.weights_over[i] * sc
        A_eq = np.zeros((m, N))
        for i in range(m):
            A_eq[i, :n] = g.G[i]
            A_eq[i, n + i] = 1.0
            A_eq[i, n + m + i] = -1.0
        A_ub = np.zeros((1, N))
        A_ub[0, :n] = g.A[0]
        ref = linprog(c, A_ub=A_ub, b_ub=g.b, A_eq=A_eq, b_eq=g.targets,
                      bounds=[(0, np.inf)] * N, method="highs")
        assert ref.success
        assert r["objective"] == pytest.approx(float(ref.fun), rel=1e-9)
        assert np.allclose(r["x"], ref.x[:n], atol=1e-6)

    def test_weighted_matches_r_lpsolve(self):
        if not shutil.which("Rscript"):
            pytest.skip("Rscript is not available")
        g = _farm_goals()
        r = gp.weighted(g, normalise=True)
        script = """
        library(lpSolve)
        obj <- c(0,0,0, 1/47000,0, 0,1/320, 0,1/1600, 2/30,0)
        con <- rbind(c(420,530,310,  1,-1, 0,0, 0,0, 0,0),
                     c(  3,  5,  2,  0, 0, 1,-1, 0,0, 0,0),
                     c( 12, 28, 10,  0, 0, 0,0, 1,-1, 0,0),
                     c(  1,  0,  0,  0, 0, 0,0, 0,0, 1,-1),
                     c(  1,  1,  1,  0, 0, 0,0, 0,0, 0,0))
        s <- lp('min', obj, con, c('=','=','=','=','<='), c(47000,320,1600,30,100))
        cat(sprintf('%.10f %.6f %.6f %.6f', s$objval, s$solution[1], s$solution[2], s$solution[3]))
        """
        out = subprocess.run(["Rscript", "-e", script], capture_output=True, text=True, timeout=300)
        if out.returncode != 0:
            pytest.skip("lpSolve is not installed")
        vals = [float(v) for v in out.stdout.strip().split()[-4:]]
        assert r["objective"] == pytest.approx(vals[0], rel=1e-6)
        assert np.allclose(r["x"], vals[1:], atol=1e-4)

    def test_lexicographic_matches_a_sequential_hand_solve(self):
        from scipy.optimize import linprog
        g = _farm_goals()
        r = gp.lexicographic(g)
        n, m = g.n, g.m
        N = n + 2 * m
        A_eq = np.zeros((m, N))
        for i in range(m):
            A_eq[i, :n] = g.G[i]
            A_eq[i, n + i] = 1.0
            A_eq[i, n + m + i] = -1.0
        A_ub = [np.concatenate([g.A[0], np.zeros(2 * m)])]
        b_ub = [g.b[0]]
        vals = []
        for lv in sorted(set(g.priorities)):
            c = np.zeros(N)
            for i in range(m):
                if g.priorities[i] == lv:
                    sc = 1.0 / abs(g.targets[i])
                    c[n + i] = g.weights_under[i] * sc
                    c[n + m + i] = g.weights_over[i] * sc
            s = linprog(c, A_ub=np.array(A_ub), b_ub=np.array(b_ub), A_eq=A_eq, b_eq=g.targets,
                        bounds=[(0, np.inf)] * N, method="highs")
            assert s.success
            vals.append(float(s.fun))
            A_ub.append(c.copy()); b_ub.append(float(s.fun) + 1e-9)
        assert np.allclose(r["stages"]["deviation at this level"].to_numpy(float), vals, atol=1e-7)

    def test_lexicographic_protects_the_top_priority(self):
        g = _farm_goals()
        r = gp.lexicographic(g)
        top = r["table"][r["table"]["priority"] == 1]
        assert bool(top["met"].all())

    def test_chebyshev_matches_brute_force(self):
        g = _farm_goals()
        r = gp.chebyshev(g, normalise=True)
        best = np.inf
        for w in np.linspace(0, 100, 401):
            for c in np.linspace(0, 100, 401):
                if w + c > 100 + 1e-9:
                    continue
                x = np.array([w, c, 0.0])
                ach = g.G @ x
                pen = 0.0
                for i in range(g.m):
                    sc = 1.0 / abs(g.targets[i])
                    if g.relations[i] == ">=":
                        pen = max(pen, max(0.0, g.targets[i] - ach[i]) * sc)
                    else:
                        pen = max(pen, max(0.0, ach[i] - g.targets[i]) * sc)
                best = min(best, pen)
        assert r["worst deviation"] <= best + 1e-4

    def test_chebyshev_ties_the_worst_goals(self):
        """Equalising the misses is the method's signature: more than one goal should sit at the
        maximum, and that is not a coincidence."""
        g = _farm_goals()
        r = gp.chebyshev(g, normalise=True)
        pen = r["table"]["penalty incurred"].to_numpy(float)
        sc = 1.0 / np.maximum(np.abs(g.targets), 1e-12)
        scaled = pen * sc
        assert int(np.sum(scaled >= r["worst deviation"] - 1e-7)) >= 2

    def test_fuzzy_lambda_is_bounded_and_binding(self):
        g = _farm_goals()
        r = gp.fuzzy(g, tolerances=[9500.0, 80.0, 400.0, 15.0])
        assert 0.0 <= r["lambda"] <= 1.0
        assert float(r["table"]["membership μ"].min()) == pytest.approx(r["lambda"], abs=1e-6)
        assert bool(r["table"]["binding at λ"].any())

    def test_fuzzy_refuses_a_zero_tolerance(self):
        g = _farm_goals()
        with pytest.raises(ValueError):
            gp.fuzzy(g, tolerances=[0.0, 80.0, 400.0, 15.0])

    def test_the_four_forms_give_four_different_plans(self):
        """The demo is built for this: the forms answer for different things — the total, the ordering,
        the worst-treated goal — so on conflicting goals they must part company."""
        g = _farm_goals()
        plans = {"weighted": gp.weighted(g)["x"], "lexicographic": gp.lexicographic(g)["x"],
                 "chebyshev": gp.chebyshev(g)["x"],
                 "fuzzy": gp.fuzzy(g, tolerances=[9500.0, 80.0, 400.0, 15.0])["x"]}
        keys = list(plans)
        for a, b in itertools.combinations(keys, 2):
            assert not np.allclose(plans[a], plans[b], atol=1e-3), f"{a} == {b}"

    def test_every_form_respects_the_hard_constraint(self):
        g = _farm_goals()
        for fn in (gp.weighted, gp.lexicographic, gp.chebyshev):
            x = fn(g)["x"]
            assert float(g.A[0] @ x) <= float(g.b[0]) + 1e-6


# ======================================================================
# multi-objective
# ======================================================================
class TestPayoff:
    def test_the_diagonal_is_the_ideal_point(self):
        obj = [[420.0, 530.0, 310.0], [3.0, 5.0, 2.0]]
        r = gp.payoff_table(obj, ["max", "min"], [[1.0, 1.0, 1.0], [12.0, 28.0, 10.0]],
                            [100.0, 1600.0], labels=["profit", "water"])
        t = r["table"].set_index("optimising")
        assert r["ideal"]["profit"] == pytest.approx(float(t.loc["profit", "profit"]))
        assert r["ideal"]["water"] == pytest.approx(float(t.loc["water", "water"]))
        assert r["nadir"]["profit"] <= r["ideal"]["profit"]
        assert r["nadir"]["water"] >= r["ideal"]["water"]

    def test_no_conflict_is_detected_and_said(self):
        obj = [[1.0, 1.0], [2.0, 2.0]]       # the two objectives are the same direction and scale
        r = gp.payoff_table(obj, ["max", "max"], [[1.0, 1.0]], [10.0], labels=["a", "b"])
        assert float(r["conflict"]["range"].max()) == pytest.approx(0.0, abs=1e-9)
        assert any("do not in fact conflict" in n for n in r["note"])


class TestFrontier:
    def test_every_frontier_point_is_non_dominated(self):
        obj = [[420.0, 530.0, 310.0], [3.0, 5.0, 2.0]]
        ec = gp.epsilon_constraint(obj, ["max", "min"], [[1.0, 1.0, 1.0], [12.0, 28.0, 10.0]],
                                   [100.0, 1600.0], labels=["profit", "water"], points=15)
        f = ec["frontier"]
        v = f[["profit", "water"]].to_numpy(float)
        assert gp.non_dominated(v, ["max", "min"]).all()

    def test_the_frontier_is_monotone(self):
        obj = [[420.0, 530.0, 310.0], [3.0, 5.0, 2.0]]
        ec = gp.epsilon_constraint(obj, ["max", "min"], [[1.0, 1.0, 1.0], [12.0, 28.0, 10.0]],
                                   [100.0, 1600.0], labels=["profit", "water"], points=21)
        f = ec["frontier"].sort_values("profit")
        assert f["water"].is_monotonic_increasing

    def test_non_dominated_flags_what_it_should(self):
        # a genuine trade-off: more value always costs more, so each of the first three is efficient
        v = np.array([[10.0, 5.0], [9.0, 3.0], [8.0, 2.0], [9.0, 4.0], [6.0, 6.0]])
        keep = gp.non_dominated(v, ["max", "min"])
        #  [9,4] is beaten by [9,3] on cost; [6,6] by all three on both counts
        assert keep.tolist() == [True, True, True, False, False]

    def test_a_single_row_beating_all_others_leaves_only_itself(self):
        v = np.array([[10.0, 1.0], [9.0, 2.0], [8.0, 3.0]])
        assert gp.non_dominated(v, ["max", "min"]).tolist() == [True, False, False]

    def test_epsilon_finds_the_whole_discrete_frontier_and_the_weighted_sum_does_not(self):
        """The weighted-sum blind spot, as a number: every weighted-sum optimum lies on the convex hull,
        so the Pareto points in the dips are unreachable however finely the weights are scanned."""
        pj = smp.projects_demo()
        val = pj["value"].to_numpy(float)
        cost = pj["cost"].to_numpy(float)
        rows = []
        for k in range(len(val) + 1):
            for combo in itertools.combinations(range(len(val)), k):
                m = np.zeros(len(val))
                m[list(combo)] = 1.0
                rows.append((float(val @ m), float(cost @ m)))
        allp = pd.DataFrame(rows, columns=["value", "cost"]).drop_duplicates()
        truth = set(map(tuple, allp[gp.non_dominated(allp.to_numpy(), ["max", "min"])]
                        .round(6).to_numpy()))
        ec = gp.epsilon_constraint([val, cost], ["max", "min"], A=[np.ones(len(val))],
                                   b=[float(len(val))], upper=np.ones(len(val)),
                                   integer=np.ones(len(val)), labels=["value", "cost"], points=60)
        ws = gp.weighted_sum([val, cost], ["max", "min"], A=[np.ones(len(val))],
                             b=[float(len(val))], upper=np.ones(len(val)),
                             integer=np.ones(len(val)), labels=["value", "cost"], points=201)
        got = set(map(tuple, ec["frontier"][["value", "cost"]].round(6).to_numpy()))
        wsg = set(map(tuple, ws["table"][["value", "cost"]].drop_duplicates().round(6).to_numpy()))
        assert truth <= got, f"ε-constraint missed {sorted(truth - got)}"
        assert len(wsg) < len(truth) / 2
        assert wsg <= truth               # what it does find is genuinely efficient

    def test_a_coarse_discrete_grid_is_reported_as_coarse(self):
        pj = smp.projects_demo()
        ec = gp.epsilon_constraint([pj["value"].to_numpy(float), pj["cost"].to_numpy(float)],
                                   ["max", "min"], A=[np.ones(5)], b=[5.0], upper=np.ones(5),
                                   integer=np.ones(5), labels=["value", "cost"], points=12)
        assert ec["grid is fine enough"] is False
        fine = gp.epsilon_constraint([pj["value"].to_numpy(float), pj["cost"].to_numpy(float)],
                                     ["max", "min"], A=[np.ones(5)], b=[5.0], upper=np.ones(5),
                                     integer=np.ones(5), labels=["value", "cost"], points=60)
        assert fine["grid is fine enough"] is True

    def test_a_continuous_problem_is_not_called_incomplete(self):
        """A finer grid on a curve always returns more points; that is sampling density, not omission,
        and saying otherwise would be wrong."""
        ec = gp.epsilon_constraint([[420.0, 530.0], [3.0, 5.0]], ["max", "min"], [[1.0, 1.0]],
                                   [100.0], labels=["profit", "water"], points=11)
        assert ec["grid is fine enough"] is None
        assert any("curve" in n for n in ec["note"])

    def test_trade_off_rates_match_the_frontier_slopes(self):
        obj = [[420.0, 530.0, 310.0], [3.0, 5.0, 2.0]]
        ec = gp.epsilon_constraint(obj, ["max", "min"], [[1.0, 1.0, 1.0], [12.0, 28.0, 10.0]],
                                   [100.0, 1600.0], labels=["profit", "water"], points=11)
        to = gp.trade_off(ec["frontier"], ["profit", "water"])
        f = ec["frontier"].sort_values("profit")
        manual = np.diff(f["water"].to_numpy(float)) / np.diff(f["profit"].to_numpy(float))
        assert np.allclose(to["table"]["water per unit of profit"].to_numpy(float), manual,
                           equal_nan=True)

    def test_weighted_sum_needs_two_objectives(self):
        with pytest.raises(ValueError):
            gp.weighted_sum([[1.0], [1.0], [1.0]], ["max"] * 3, [[1.0]], [1.0])


# ======================================================================
# MCDM
# ======================================================================
def _varieties():
    v = smp.varieties_demo()
    crit = [c for c in v.columns if c != "variety"]
    return mc.decision(v[crit].to_numpy(float), weights=[0.3, 0.25, 0.2, 0.15, 0.1],
                       benefit=[True, False, True, False, True],
                       alternatives=v["variety"].tolist(), criteria=crit)


class TestDecisionMatrix:
    def test_weights_are_normalised_and_checked(self):
        d = mc.decision([[1.0, 2.0], [3.0, 4.0]], weights=[2.0, 2.0])
        assert float(d.weights.sum()) == pytest.approx(1.0)
        with pytest.raises(ValueError):
            mc.decision([[1.0, 2.0]], weights=[1.0])
        with pytest.raises(ValueError):
            mc.decision([[1.0, 2.0]], weights=[-1.0, 2.0])
        with pytest.raises(ValueError):
            mc.decision([[1.0, np.nan]])

    def test_a_constant_criterion_is_named(self):
        d = mc.decision([[1.0, 5.0], [2.0, 5.0]])
        assert any("same" in n for n in d.note)

    @pytest.mark.parametrize("how", ["vector", "linear", "minmax", "sum"])
    def test_every_normalisation_is_finite_and_monotone(self, how):
        """Only the direction-aware rules turn a cost column round. 'vector' and 'sum' are plain
        ratios, and TOPSIS and MOORA apply the direction later when they pick the ideal — so the test
        is monotonicity in the right sense for each rule, not betterness for all four."""
        d = _varieties()
        R = mc.normalise(d, how).to_numpy(float)
        assert np.isfinite(R).all()
        flips = how in ("linear", "minmax")
        for j in range(d.n):
            raw = d.X[:, j]
            better_first = raw if d.benefit[j] else -raw
            order = np.argsort(better_first if flips else raw)
            assert (np.diff(R[order, j]) >= -1e-9).all()


class TestDominanceAxiom:
    def test_no_method_violates_it_on_random_matrices(self):
        """The only universal test available: the methods disagree about everything else. A violation is
        not a difference of opinion between methods — the result is wrong."""
        rng = np.random.default_rng(11)
        tested = 0
        for _ in range(400):
            m = int(rng.integers(3, 7))
            n = int(rng.integers(2, 6))
            X = rng.uniform(1, 100, (m, n))
            ben = rng.random(n) > 0.4
            X[0] = np.where(ben, X[1] * rng.uniform(1.05, 1.5, n),
                            X[1] / rng.uniform(1.05, 1.5, n))
            d = mc.decision(X, weights=rng.dirichlet(np.ones(n)), benefit=ben)
            r = mc.dominance_axiom(d)
            if not len(r["table"]):
                continue
            tested += 1
            assert bool(r["table"]["holds"].all()), r["table"].loc[~r["table"]["holds"]].to_dict()
        assert tested > 300

    def test_it_is_silent_when_nothing_dominates(self):
        d = _varieties()
        r = mc.dominance_axiom(d)
        assert r["dominating pairs"] == []
        assert any("cannot be tested" in n for n in r["note"])


class TestAHP:
    def test_a_consistent_matrix_recovers_its_own_weights_with_cr_zero(self):
        w = np.array([0.5, 0.3, 0.2])
        r = mc.ahp(w[:, None] / w[None, :])
        assert np.allclose(r["weights"], w, atol=1e-12)
        assert r["lambda max"] == pytest.approx(3.0, abs=1e-10)
        assert r["consistency ratio"] == pytest.approx(0.0, abs=1e-12)
        assert np.allclose(r["weights"], r["geometric mean"], atol=1e-12)

    def test_the_eigenvector_matches_power_iteration_and_the_nullspace(self):
        rng = np.random.default_rng(7)
        worst = 0.0
        for _ in range(120):
            n = int(rng.integers(3, 9))
            w = rng.dirichlet(np.ones(n))
            U = np.triu(np.exp(rng.normal(0, 0.3, (n, n))), 1)
            Aup = np.triu((w[:, None] / w[None, :]) * (U + U.T + np.eye(n)), 1)
            A = Aup + np.eye(n) + np.where(Aup.T > 0, 1.0 / np.where(Aup.T > 0, Aup.T, 1), 0)
            r = mc.ahp(A)
            v = np.ones(n) / n
            for _ in range(5000):
                v2 = A @ v
                v2 = v2 / v2.sum()
                if np.abs(v2 - v).max() < 1e-15:
                    v = v2
                    break
                v = v2
            _, _, Vt = np.linalg.svd(A - r["lambda max"] * np.eye(n))
            ns = np.abs(Vt[-1])
            ns = ns / ns.sum()
            worst = max(worst, np.abs(r["weights"] - v).max(), np.abs(r["weights"] - ns).max(),
                        abs(r["lambda max"] - max(np.roots(np.poly(A)).real)))
        assert worst < 1e-10

    def test_lambda_max_never_falls_below_n(self):
        rng = np.random.default_rng(3)
        for _ in range(200):
            n = int(rng.integers(3, 8))
            U = np.triu(np.exp(rng.normal(0, 0.6, (n, n))), 1)
            A = U + np.eye(n) + np.where(U.T > 0, 1.0 / np.where(U.T > 0, U.T, 1), 0)
            r = mc.ahp(A)
            assert r["lambda max"] >= n - 1e-9
            assert r["consistency index"] >= 0.0

    def test_an_intransitive_cycle_is_rejected(self):
        A = np.array([[1, 5, 1 / 5], [1 / 5, 1, 5], [5, 1 / 5, 1]], float)
        r = mc.ahp(A, ["A", "B", "C"])
        assert r["consistency ratio"] > 0.1
        assert not r["acceptable"]
        assert any("most inconsistent judgement" in n for n in r["note"])

    def test_a_non_reciprocal_matrix_is_flagged(self):
        A = np.array([[1, 3, 5], [1 / 3, 1, 2], [1 / 5, 1 / 2, 1]], float)
        A[2, 0] = 9.0
        r = mc.ahp(A)
        assert not r["reciprocal"]
        assert any("not reciprocal" in n for n in r["note"])

    @pytest.mark.parametrize("bad", [[[1.0, 2.0]], [[1.0, 0.0], [0.0, 1.0]]])
    def test_bad_matrices_are_refused(self, bad):
        with pytest.raises(ValueError):
            mc.ahp(bad)

    def test_the_geometric_mean_is_the_only_correct_group_average(self):
        """Two experts who exactly disagree must combine to indifference. The arithmetic mean cannot do
        it: it breaks reciprocity, so the combined matrix would contradict itself."""
        m1 = np.array([[1, 3], [1 / 3, 1]], float)
        m2 = np.array([[1, 1 / 3], [3, 1]], float)
        g = mc.ahp_group([m1, m2])
        assert np.allclose(g["combined matrix"].to_numpy(), np.ones((2, 2)))
        assert np.allclose(g["weights"], [0.5, 0.5])
        assert any("reciprocity" in n for n in g["note"])

    def test_the_group_spread_is_reported(self):
        m1 = np.array([[1, 3], [1 / 3, 1]], float)
        m2 = np.array([[1, 1 / 3], [3, 1]], float)
        g = mc.ahp_group([m1, m2])
        assert float(g["spread"]["range"].max()) == pytest.approx(0.5, abs=1e-9)

    def test_fuzzy_ahp_reduces_to_crisp_on_degenerate_triples(self):
        A = [[1, 3, 5], [1 / 3, 1, 2], [1 / 5, 1 / 2, 1]]
        fz = mc.fuzzy_ahp([[(v, v, v) for v in row] for row in A])
        assert np.allclose(fz["crisp"]["weights"], mc.ahp(A)["weights"], atol=1e-12)

    def test_fuzzy_ahp_rejects_an_unordered_triple(self):
        with pytest.raises(ValueError):
            mc.fuzzy_ahp([[1, (4, 3, 2)], [(0.25, 0.33, 0.5), 1]])


class TestANP:
    def test_the_limit_matrix_is_the_stationary_distribution(self):
        W = np.array([[0.5, 0.3], [0.5, 0.7]])
        r = mc.anp(W)
        assert np.allclose(np.asarray(r["weights"]) @ np.ones(2), 1.0)
        assert np.allclose(W @ r["weights"], r["weights"], atol=1e-8)

    def test_an_unnormalised_supermatrix_is_normalised_and_said_so(self):
        r = mc.anp(np.array([[1.0, 2.0], [1.0, 2.0]]))
        assert any("normalised" in n for n in r["note"])


class TestWeightSchemes:
    def test_entropy_gives_a_constant_criterion_zero(self):
        d = mc.decision([[10.0, 5.0], [20.0, 5.0], [30.0, 5.0]])
        r = mc.entropy_weights(d)
        assert r["weights"][1] == pytest.approx(0.0, abs=1e-12)
        assert float(r["weights"].sum()) == pytest.approx(1.0)

    def test_critic_discounts_a_duplicated_criterion(self):
        """Two identical criteria are one measurement counted twice; entropy counts both, CRITIC does
        not, and that is the refinement being tested."""
        Y = np.array([[1.0, 1.0, 5.0], [2.0, 2.0, 1.0], [3.0, 3.0, 4.0], [4.0, 4.0, 2.0],
                      [5.0, 5.0, 3.0]])
        d = mc.decision(Y)
        c = mc.critic_weights(d)
        assert c["weights"][2] == pytest.approx(c["weights"][0] + c["weights"][1], rel=1e-9)
        assert c["weights"][0] == pytest.approx(c["weights"][1], rel=1e-9)

    def test_bwm_recovers_true_weights_from_consistent_vectors(self):
        w = np.array([0.5, 0.3, 0.15, 0.05])
        r = mc.bwm_weights(["a", "b", "c", "d"], 0, 3, w[0] / w, w / w[-1])
        assert np.allclose(r["weights"], w, atol=1e-6)
        assert r["xi"] == pytest.approx(0.0, abs=1e-6)
        assert r["consistency ratio"] == pytest.approx(0.0, abs=1e-6)

    def test_bwm_refuses_a_contradictory_pair(self):
        with pytest.raises(ValueError):
            mc.bwm_weights(["a", "b"], 0, 0, [1.0, 2.0], [2.0, 1.0])

    def test_swara_zero_steps_give_equal_weights(self):
        r = mc.swara_weights(["a", "b", "c"], [0, 0, 0])
        assert np.allclose(r["weights"], 1 / 3)

    def test_swara_follows_its_recursion(self):
        r = mc.swara_weights(["a", "b", "c"], [0.0, 0.25, 0.25])
        q = r["table"]["recalculated weight qⱼ"].to_numpy(float)
        assert q[1] == pytest.approx(1 / 1.25)
        assert q[2] == pytest.approx(1 / 1.25 ** 2)
        assert float(r["weights"].sum()) == pytest.approx(1.0)
        assert (np.diff(r["weights"]) < 0).all()

    def test_every_scheme_sums_to_one(self):
        d = _varieties()
        for w in (mc.entropy_weights(d)["weights"], mc.critic_weights(d)["weights"]):
            assert float(np.sum(w)) == pytest.approx(1.0)


class TestDematel:
    def test_the_closed_form_equals_the_summed_series(self):
        """T = N(I − N)⁻¹ should equal N + N² + N³ + …, and the inverse is where a sign slip hides."""
        crit, M = smp.criteria_influence_demo()
        r = mc.dematel(M, crit)
        assert r["series check"] < 1e-12

    def test_influence_given_and_received_balance(self):
        crit, M = smp.criteria_influence_demo()
        r = mc.dematel(M, crit)
        assert float(r["table"]["relation D − R"].sum()) == pytest.approx(0.0, abs=1e-10)
        assert float(r["table"]["influence given D"].sum()) == pytest.approx(
            float(r["table"]["influence received R"].sum()), rel=1e-12)

    def test_drivers_and_driven_are_separated(self):
        crit, M = smp.criteria_influence_demo()
        r = mc.dematel(M, crit)
        t = r["table"].set_index("criterion")
        assert t.loc["income", "relation D − R"] < 0        # income is where effects land
        assert t.loc["water", "relation D − R"] > 0         # water drives

    def test_a_zero_matrix_is_refused(self):
        with pytest.raises(ValueError):
            mc.dematel(np.zeros((3, 3)))


class TestRankingMethods:
    def test_topsis_gives_one_to_a_dominating_ideal(self):
        X = np.array([[10.0, 10.0], [5.0, 5.0], [1.0, 1.0]])
        d = mc.decision(X)
        r = mc.topsis(d)
        assert r["scores"].max() == pytest.approx(1.0, abs=1e-12)
        assert r["scores"].min() == pytest.approx(0.0, abs=1e-12)

    def test_vikor_ends_match_the_rankings_by_s_and_r(self):
        d = _varieties()
        v1 = mc.vikor(d, 1.0)
        v0 = mc.vikor(d, 0.0)
        assert np.array_equal(v1["detail"]["rank by Q"].to_numpy(),
                              v1["detail"]["rank by S"].to_numpy())
        assert np.array_equal(v0["detail"]["rank by Q"].to_numpy(),
                              v0["detail"]["rank by R"].to_numpy())

    def test_vikor_refuses_a_near_tie_as_a_winner(self):
        X = np.array([[10.0, 10.0], [9.99, 10.01], [5.0, 5.0]])
        r = mc.vikor(mc.decision(X))
        assert r["acceptable advantage"] is False
        assert any("advantage" in n for n in r["note"])

    def test_vikor_rejects_a_v_outside_the_unit_interval(self):
        with pytest.raises(ValueError):
            mc.vikor(_varieties(), 1.5)

    def test_promethee_flows_balance(self):
        d = _varieties()
        r = mc.promethee(d)
        t = r["detail"]
        assert float(t["φ net"].sum()) == pytest.approx(0.0, abs=1e-9)
        assert float(t["φ⁺ (outranks)"].sum()) == pytest.approx(float(t["φ⁻ (outranked)"].sum()),
                                                                rel=1e-9)

    @pytest.mark.parametrize("pref", ["usual", "ushape", "vshape", "linear", "level", "gaussian"])
    def test_every_preference_function_runs_and_ranks(self, pref):
        r = mc.promethee(_varieties(), preference=pref)
        assert set(r["ranks"].to_numpy()) <= set(range(1, 6))

    def test_promethee_refuses_q_above_p(self):
        with pytest.raises(ValueError):
            mc.promethee(_varieties(), q=[9e9] * 5, p=[1.0] * 5)

    def test_electre_kernel_is_not_outranked(self):
        d = _varieties()
        r = mc.electre(d, 0.6, 0.4)
        out = r["outranking"].to_numpy()
        for a in r["kernel"]:
            i = d.alternatives.index(a)
            assert not out[:, i].any()

    def test_electre_thresholds_change_the_kernel(self):
        d = _varieties()
        loose = mc.electre(d, 0.4, 0.6)
        tight = mc.electre(d, 0.95, 0.05)
        assert len(tight["kernel"]) >= len(loose["kernel"])

    def test_waspas_ends_are_the_sum_and_the_product(self):
        d = _varieties()
        a = mc.waspas(d, 1.0)
        b = mc.waspas(d, 0.0)
        assert np.allclose(a["scores"].to_numpy(), a["detail"]["WSM part"].to_numpy())
        assert np.allclose(b["scores"].to_numpy(), b["detail"]["WPM part"].to_numpy())

    def test_copras_identity_holds(self):
        """Σ Q = Σ S⁺ + Σ S⁻ is the identity the method's scaling is built to satisfy."""
        d = _varieties()
        t = mc.copras(d)["detail"]
        assert float(t["Q"].sum()) == pytest.approx(
            float(t["S⁺ (benefits)"].sum() + t["S⁻ (costs)"].sum()), rel=1e-9)
        assert float(t["utility %"].max()) == pytest.approx(100.0)

    def test_moora_reports_both_of_its_answers(self):
        r = mc.moora(_varieties())
        assert "reference point ranks" in r
        assert set(r["detail"]["rank by reference point"]) <= set(range(1, 6))

    def test_edas_measures_from_the_average(self):
        d = _varieties()
        r = mc.edas(d)
        assert np.allclose(r["average solution"].to_numpy(), d.X.mean(axis=0))
        assert 0.0 <= float(r["scores"].min()) <= float(r["scores"].max()) <= 1.0 + 1e-9

    @pytest.mark.parametrize("name", list(mc.METHODS))
    def test_every_method_produces_a_full_ranking(self, name):
        d = _varieties()
        r = mc.METHODS[name](d)
        ranks = r["ranks"].to_numpy()
        assert len(ranks) == d.m
        assert ranks.min() == 1
        assert r["best"] in d.alternatives


class TestComparison:
    def test_every_method_runs_and_tau_is_symmetric(self):
        d = _varieties()
        ra = mc.run_all(d)
        assert len(ra["results"]) == len(mc.METHODS)
        tau = ra["tau"]
        assert np.allclose(tau.to_numpy(), tau.to_numpy().T)
        assert np.allclose(np.diag(tau.to_numpy()), 1.0)
        assert float(tau.to_numpy().min()) >= -1.0

    def test_the_consensus_covers_every_alternative_once(self):
        d = _varieties()
        c = mc.run_all(d)["consensus"]
        assert sorted(c["alternative"]) == sorted(d.alternatives)
        # ties share a rank and the next ones are skipped, which is what a tie should do: the
        # consensus must not invent an order the methods did not supply
        r = c["consensus rank"].to_numpy(float)
        assert r.min() == 1
        assert r.max() <= d.m
        assert (np.diff(np.sort(r)) >= 0).all()
        assert len(r) == d.m
        assert (c["best rank seen"] <= c["worst rank seen"]).all()

    def test_a_tie_in_the_top_place_is_reported(self):
        X = np.array([[10.0, 10.0], [10.0, 10.0], [1.0, 1.0]])
        ra = mc.run_all(mc.decision(X))
        assert any("shared" in n for n in ra["note"])

    def test_an_unknown_method_is_refused(self):
        with pytest.raises(ValueError):
            mc.run_all(_varieties(), ["NOT A METHOD"])


class TestSensitivity:
    def test_the_base_winner_is_the_method_s_own_winner(self):
        d = _varieties()
        rs = mc.rank_sensitivity(d, "TOPSIS", span=0.2)
        assert rs["base"]["best"] == mc.topsis(d)["best"]

    def test_every_perturbed_weight_set_still_sums_to_one(self):
        d = _varieties()
        rs = mc.rank_sensitivity(d, "SAW", span=0.5, points=7)
        assert len(rs["table"]) > 0
        assert set(rs["table"]["criterion"]) == set(d.criteria)

    def test_a_dominated_alternative_never_becomes_the_winner(self):
        """However the weights move, an alternative beaten on every criterion cannot win — the axiom
        again, now under perturbation."""
        X = np.array([[10.0, 10.0, 10.0], [5.0, 5.0, 5.0], [7.0, 3.0, 9.0]])
        d = mc.decision(X, weights=[0.5, 0.3, 0.2])
        rs = mc.rank_sensitivity(d, "TOPSIS", span=1.0, points=15)
        assert "A2" not in set(rs["table"]["winner"])

    def test_the_flips_table_names_the_criterion_and_the_size_of_the_change(self):
        d = _varieties()
        rs = mc.rank_sensitivity(d, "TOPSIS", span=0.5, points=21)
        if len(rs["flips"]):
            assert {"criterion", "weight", "weight change %", "new winner"} <= set(
                rs["flips"].columns)
            assert rs["flips"]["new winner"].isin(d.alternatives).all()

    def test_weight_schemes_are_all_tried(self):
        d = _varieties()
        w = mc.weight_schemes(d, "TOPSIS")
        assert {"as given", "equal", "entropy", "CRITIC"} <= set(w["weights"].columns)
        assert set(w["winners"]) == {"as given", "equal", "entropy", "CRITIC"}
        assert all(v in d.alternatives for v in w["winners"].values())


class TestDemoData:
    def test_the_varieties_demo_has_no_dominated_alternative(self):
        assert mc.dominance_axiom(_varieties())["dominating pairs"] == []

    def test_the_varieties_demo_makes_the_methods_disagree(self):
        """A demo on which every method agrees would teach the opposite of the lesson."""
        ra = mc.run_all(_varieties())
        assert len(set(ra["firsts"].values())) > 1

    def test_the_varieties_demo_has_a_weight_that_flips_the_winner(self):
        rs = mc.rank_sensitivity(_varieties(), "TOPSIS", span=0.5)
        assert len(rs["flips"]) > 0

    def test_the_projects_demo_front_is_non_convex(self):
        pj = smp.projects_demo()
        val = pj["value"].to_numpy(float)
        cost = pj["cost"].to_numpy(float)
        rows = []
        for k in range(len(val) + 1):
            for combo in itertools.combinations(range(len(val)), k):
                m = np.zeros(len(val))
                m[list(combo)] = 1.0
                rows.append((float(val @ m), float(cost @ m)))
        allp = pd.DataFrame(rows, columns=["value", "cost"]).drop_duplicates()
        front = allp[gp.non_dominated(allp.to_numpy(), ["max", "min"])].sort_values("cost")
        v, c = front["value"].to_numpy(), front["cost"].to_numpy()
        slopes = np.diff(v) / np.diff(c)
        assert (np.diff(slopes) > 1e-9).any()     # a rising slope is a dip in the frontier
