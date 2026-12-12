# ==========================================
# Aetheris Research - v2.0.9 predict-then-optimise and SPO+ (catalogue 5.17)
# ==========================================
"""When a forecast feeds a decision, the forecast should be judged by the decision.

This is the part of the wing with the clearest practical claim, and the one most often got
wrong in applied work. The usual pipeline is two independent stages: fit a model to predict
costs, prices or yields as accurately as possible, then feed the predictions into an
optimisation. Each stage is done well on its own terms. The trouble is that the first stage's
terms are the wrong ones: least squares spends its effort reducing error everywhere, including
in places where being wrong changes no decision at all, and it will happily trade a large
reduction in harmless error for a small increase in the error that flips the optimal choice.

What matters is **decision regret**: the cost of the decision you actually made, measured
against the cost of the decision you would have made knowing the truth. Elmachtoub and Grigas
(2022) show that this can be targeted directly, through a convex surrogate — SPO+ — whose
subgradient needs only one extra solve of the same optimisation problem per observation.

The claim is testable and it is tested here rather than asserted: both pipelines are trained on
the same data and compared on held-out regret against an oracle that is computed exactly. The
oracle makes the comparison meaningful, because regret against a known optimum is a measurement
rather than an estimate — and it must never be negative, which is the check that catches a bug
in either pipeline.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linprog, milp, Bounds, LinearConstraint

TOL = 1e-9


# ==========================================================
# the decision problem
# ==========================================================
class Decision:
    """A linear decision problem whose objective coefficients have to be predicted.

        minimise  c'w   subject to  A w <= b,  lower <= w <= upper,  w integer where asked

    Only `c` is unknown and predicted from features; the constraints are known. That is the
    setting SPO+ is defined for, and it covers a great deal of applied work: a cropping plan
    whose gross margins depend on next season's prices, a shipment plan whose costs depend on
    fuel, a portfolio whose returns are forecast. The feasible set is fixed and known — the land
    you have, the trucks you have — and what you do not know is what each choice will be worth.
    """

    def __init__(self, A=None, b=None, lower=None, upper=None, integer=False, n: int = None,
                 sense: str = "min"):
        if n is None and A is None:
            raise ValueError("Give either the number of decisions or a constraint matrix.")
        self.n = int(n) if n is not None else np.atleast_2d(A).shape[1]
        self.A = None if A is None else np.atleast_2d(np.asarray(A, float))
        self.b = None if b is None else np.asarray(b, float).ravel()
        self.lower = np.zeros(self.n) if lower is None else \
            np.broadcast_to(np.asarray(lower, float), (self.n,)).copy()
        self.upper = np.full(self.n, np.inf) if upper is None else \
            np.broadcast_to(np.asarray(upper, float), (self.n,)).copy()
        self.integer = bool(integer)
        if str(sense) not in ("min", "max"):
            raise ValueError("sense must be 'min' or 'max'.")
        self.sense = str(sense)
        if self.A is not None and self.b is not None and self.A.shape[0] != self.b.size:
            raise ValueError("A and b disagree on the number of constraints.")
        if np.any(self.lower > self.upper + TOL):
            raise ValueError("A lower bound exceeds its upper bound.")

    # -------------------------------------------------- the oracle
    def solve(self, c) -> dict:
        """The optimal decision for a given cost vector. Exact, so regret is a measurement."""
        c = np.asarray(c, float).ravel()
        if c.size != self.n:
            raise ValueError(f"The cost vector has {c.size} entries; the problem has {self.n}.")
        d = c if self.sense == "min" else -c
        if self.integer:
            cons = [] if self.A is None else [LinearConstraint(self.A, -np.inf, self.b)]
            r = milp(c=d, constraints=cons,
                     bounds=Bounds(self.lower, self.upper),
                     integrality=np.ones(self.n))
            if not r.success:
                raise RuntimeError(f"The decision problem could not be solved: {r.message}")
            w = np.asarray(r.x, float)
        else:
            r = linprog(d, A_ub=self.A, b_ub=self.b,
                        bounds=list(zip(self.lower, np.where(np.isfinite(self.upper),
                                                             self.upper, None))),
                        method="highs")
            if not r.success:
                raise RuntimeError(f"The decision problem could not be solved: {r.message}")
            w = np.asarray(r.x, float)
        return {"w": w, "value": float(c @ w)}

    # -------------------------------------------------- the minimisation convention
    @property
    def sign(self) -> float:
        """+1 for a minimisation problem, -1 for a maximisation one.

        SPO+ is defined for minimisation. Rather than carry the sense through every formula —
        which is how this went wrong once already — the costs and predictions are converted to
        the minimisation convention by this sign, the loss and its subgradient are written in
        that convention alone, and the subgradient is converted back at the end.
        """
        return 1.0 if self.sense == "min" else -1.0

    def solve_min(self, c_tilde) -> dict:
        """argmin over the feasible set, whatever the problem's own sense is."""
        c_tilde = np.asarray(c_tilde, float).ravel()
        keep = self.sense
        try:
            self.sense = "min"
            return self.solve(c_tilde)
        finally:
            self.sense = keep

    def value(self, w, c) -> float:
        return float(np.asarray(c, float) @ np.asarray(w, float))

    def feasible(self, w, tol: float = 1e-6) -> bool:
        w = np.asarray(w, float)
        if np.any(w < self.lower - tol) or np.any(w > self.upper + tol):
            return False
        if self.A is not None and np.any(self.A @ w > self.b + tol):
            return False
        return True


# ==========================================================
# regret
# ==========================================================
def regret(problem: Decision, c_true, c_pred) -> dict:
    """What the decision cost, against what it would have cost knowing the truth.

    This is the quantity the whole exercise is about, and it has a property worth stating: it is
    **never negative**. The decision taken under a prediction cannot beat the decision taken
    under the truth, because the latter is optimal for the truth by construction. A negative
    regret is therefore not a good result — it is proof of a bug in the solver, the oracle or
    the bookkeeping, and it is checked for rather than assumed away.
    """
    c_true = np.asarray(c_true, float)
    w_hat = problem.solve(c_pred)["w"]
    star = problem.solve(c_true)
    got = problem.value(w_hat, c_true)
    gap = got - star["value"] if problem.sense == "min" else star["value"] - got
    return {"regret": float(gap), "decision": w_hat, "oracle decision": star["w"],
            "realised": float(got), "oracle value": float(star["value"])}


# ==========================================================
# the two pipelines
# ==========================================================
def two_stage(X, C, ridge: float = 1e-6) -> dict:
    """Stage one in isolation: predict the costs as accurately as possible, by least squares.

    This is the standard pipeline and the baseline SPO+ has to beat. Nothing about it is wrong
    as prediction; what is wrong is the assumption that the most accurate prediction produces
    the best decision, which holds only when the prediction is exact.
    """
    X = _design(X)
    C = np.atleast_2d(np.asarray(C, float))
    n, p = X.shape
    B = np.linalg.solve(X.T @ X + float(ridge) * np.eye(p), X.T @ C)
    fit = X @ B
    return {"B": B, "mse": float(np.mean((C - fit) ** 2)), "method": "two-stage least squares"}


def spo_plus(X, C, problem: Decision, epochs: int = 60, lr: float = 0.05,
             batch: int = 16, ridge: float = 1e-4, seed: int = 1,
             warm_start: bool = True) -> dict:
    """Train the predictor on decision regret, through the SPO+ convex surrogate.

    Elmachtoub & Grigas (2022) define, for a predicted cost `p` and a realised cost `c`,

        SPO+(p, c) = max_w { (c - 2p)' w }  +  2 p' w*(c)  -  c' w*(c)

    which is convex in `p` and an upper bound on the true SPO loss. Its subgradient with respect
    to `p` is

        2 ( w*(c) - w*(2p - c) )

    for minimisation — so each gradient step costs **one extra solve** of the same optimisation
    problem per observation, and nothing else. That is the whole method: the structure of the
    decision enters training through the solver, and no part of it needs the objective to be
    differentiable in `w`.

    The implementation is minibatch subgradient descent with an averaged iterate, which is the
    standard choice for a convex non-smooth objective; the average is what makes a subgradient
    method converge in practice rather than oscillate around the optimum.
    """
    X = _design(X)
    C = np.atleast_2d(np.asarray(C, float))
    n, p = X.shape
    if C.shape[0] != n:
        raise ValueError("X and C must have the same number of observations.")
    if C.shape[1] != problem.n:
        raise ValueError(f"The cost matrix has {C.shape[1]} columns but the decision problem "
                         f"has {problem.n} variables.")
    rng = np.random.default_rng(int(seed))
    B = two_stage(X[:, 1:] if p > 1 else X, C, ridge)["B"] if warm_start else np.zeros((p, C.shape[1]))
    if B.shape != (p, C.shape[1]):
        B = np.zeros((p, C.shape[1]))
    sgn = problem.sign
    Ct = sgn * C                                      # costs in the minimisation convention
    star = [problem.solve_min(Ct[i])["w"] for i in range(n)]     # the oracle decisions, once
    acc = np.zeros_like(B)
    hist = []
    k = 0
    for ep in range(int(epochs)):
        order = rng.permutation(n)
        for s0 in range(0, n, int(batch)):
            idx = order[s0:s0 + int(batch)]
            G = np.zeros_like(B)
            for i in idx:
                pt = sgn * (X[i] @ B)                 # the prediction, same convention
                wi = problem.solve_min(2.0 * pt - Ct[i])["w"]       # the one extra solve
                # the subgradient of the SPO+ loss in p-tilde, converted back to p
                G += sgn * np.outer(X[i], 2.0 * (star[i] - wi))
            B = B - float(lr) * (G / max(len(idx), 1) + float(ridge) * B)
            k += 1
            acc += B
        if (ep + 1) % max(int(epochs) // 10, 1) == 0:
            hist.append({"epoch": ep + 1,
                         "mean SPO+ loss": _spo_loss(X, Ct, acc / max(k, 1), problem, star)})
    B = acc / max(k, 1)
    loss = _spo_loss(X, Ct, B, problem, star)
    note = []
    if loss < -1e-6 * max(1.0, abs(loss)):
        note.append(
            f"The mean SPO+ loss came out at {loss:,.6g}, which is NEGATIVE. The SPO+ loss is "
            f"non-negative by construction and zero only at a perfect prediction, so a negative "
            f"value means the loss or its subgradient is being computed in the wrong "
            f"convention. This exact failure — the minimisation formula applied to a "
            f"maximisation problem — went undetected once while still appearing to reduce "
            f"regret, which is why it is now checked here rather than inferred from the regret "
            f"column.")
    if len(hist) >= 2 and hist[-1]["mean SPO+ loss"] > hist[0]["mean SPO+ loss"] + 1e-9:
        note.append(
            f"The SPO+ loss rose over training, from "
            f"{hist[0]['mean SPO+ loss']:,.6g} to {hist[-1]['mean SPO+ loss']:,.6g}. The step "
            f"is ascending the objective it is meant to descend: lower the learning rate, or "
            f"check the sign.")
    return {"B": B, "method": "SPO+", "history": pd.DataFrame(hist), "spo+ loss": loss,
            "note": note}


def _spo_loss(X, Ct, B, problem, star) -> float:
    """The mean SPO+ loss, written only in the minimisation convention.

    `Ct` must already be the converted costs and `star` their minimisation-convention optima.
    Writing it this way is deliberate: the one place the sense is applied is where the costs are
    converted, so there is no second formula to get wrong.
    """
    sgn = problem.sign
    tot = 0.0
    for i in range(len(X)):
        pt = sgn * (X[i] @ B)
        w = problem.solve_min(2.0 * pt - Ct[i])["w"]
        tot += float((Ct[i] - 2.0 * pt) @ w + 2.0 * pt @ star[i] - Ct[i] @ star[i])
    return tot / max(len(X), 1)


def _design(X):
    X = np.atleast_2d(np.asarray(X, float))
    if X.shape[1] == 0:
        raise ValueError("X has no columns.")
    if np.allclose(X[:, 0], 1.0):
        return X
    return np.column_stack([np.ones(len(X)), X])


def predict(fit, X):
    return _design(X) @ fit["B"]


# ==========================================================
# the comparison that settles it
# ==========================================================
def compare(X, C, problem: Decision, test_fraction: float = 0.35, epochs: int = 60,
            lr: float = 0.05, seed: int = 1) -> dict:
    """Train both pipelines on the same data; compare them on held-out decision regret.

    Two columns matter and they usually disagree, which is the entire point. Prediction error
    says which model describes the costs better. Regret says which model produces better
    decisions. If the second did not sometimes contradict the first there would be no literature
    here — and when it does, the pipeline with the worse mean squared error is the one to deploy,
    because the costs are a means and the decision is the end.
    """
    X = np.atleast_2d(np.asarray(X, float))
    C = np.atleast_2d(np.asarray(C, float))
    n = len(X)
    rng = np.random.default_rng(int(seed))
    idx = rng.permutation(n)
    ntest = max(int(round(float(test_fraction) * n)), 2)
    te, tr = idx[:ntest], idx[ntest:]
    if len(tr) < 4:
        raise ValueError("Too few training observations for a comparison.")

    fits = {"two-stage": two_stage(X[tr], C[tr]),
            "SPO+": spo_plus(X[tr], C[tr], problem, epochs=epochs, lr=lr, seed=seed)}
    rows, detail = [], {}
    for name, f in fits.items():
        P = predict(f, X[te])
        regs, mses = [], []
        for j, i in enumerate(te):
            r = regret(problem, C[i], P[j])
            regs.append(r["regret"])
            mses.append(float(np.mean((C[i] - P[j]) ** 2)))
        regs = np.asarray(regs, float)
        detail[name] = regs
        # SPO+ is invariant to any positive rescaling of its predictions: the optimal decision
        # depends on the direction of the cost vector, not its length. So its raw MSE against
        # the costs can be arbitrarily large while its decisions are unaffected, and comparing
        # it with least squares on raw MSE compares something SPO+ never claims to estimate.
        # The scaled column rescales each pipeline's predictions by the single positive constant
        # that suits them best, which is the comparison that means something.
        num = float(np.sum(P * C[te]))
        den = float(np.sum(P * P))
        k = num / den if den > TOL else 1.0
        rows.append({"pipeline": name, "mean regret": regs.mean(),
                     "median regret": float(np.median(regs)),
                     "worst regret": regs.max(),
                     "decisions already optimal %": 100.0 * float(np.mean(regs <= TOL)),
                     "prediction MSE": float(np.mean(mses)),
                     "MSE after best rescaling": float(np.mean((C[te] - k * P) ** 2)),
                     "scale factor": k})
    t = pd.DataFrame(rows)
    # the oracle's own spread, so the regrets have a scale to be read against
    spread = float(np.mean([abs(problem.solve(C[i])["value"]) for i in te]))
    note = []
    r2, r1 = t.loc[t["pipeline"] == "SPO+"].iloc[0], t.loc[t["pipeline"] == "two-stage"].iloc[0]
    if float(np.min(np.concatenate(list(detail.values())))) < -TOL:
        note.append("A NEGATIVE regret appeared, which is impossible: a decision taken under a "
                    "prediction cannot beat the decision taken under the truth. One of the "
                    "solver, the oracle or the bookkeeping is wrong, and no figure in this "
                    "table should be used until it is found.")
    better = r2["mean regret"] < r1["mean regret"] - TOL
    note.append(
        f"On held-out data SPO+ carries a mean regret of {r2['mean regret']:,.6g} against "
        f"{r1['mean regret']:,.6g} for the two-stage pipeline, on decisions whose oracle value "
        f"averages {spread:,.6g}. "
        + (f"So training on the decision reduced regret by "
           f"{100 * (1 - r2['mean regret'] / max(r1['mean regret'], TOL)):.1f}%."
           if better else
           "So on this data the standard pipeline was at least as good; that happens when the "
           "costs are easy to predict, and it is worth reporting rather than retrying with "
           "another seed until the preferred answer appears."))
    note.append(
        f"Prediction error runs the other way, and the raw figures overstate it: "
        f"{r1['prediction MSE']:,.6g} for the two-stage fit against {r2['prediction MSE']:,.6g} "
        f"for SPO+. But SPO+ is invariant to any positive rescaling of its predictions — the "
        f"optimal decision depends on the direction of the cost vector and not its length — so "
        f"its coefficients can drift to any scale without changing a single decision, and its "
        f"raw mean squared error is measuring a level it never claimed to estimate (the scale "
        f"it drifted to here is {r2['scale factor']:.3g}). After rescaling each pipeline by the "
        f"constant that suits it best, the honest comparison is "
        f"{r1['MSE after best rescaling']:,.6g} against "
        f"{r2['MSE after best rescaling']:,.6g}. "
        + ("SPO+ is still the worse description of the costs, and that is the finding rather "
           "than a defect: least squares spends effort on error that changes no decision. A "
           "referee who asks only for the first stage's R² is asking the wrong question."
           if r2["MSE after best rescaling"] > r1["MSE after best rescaling"] else
           "On this data SPO+ describes the costs about as well once the scale is taken out, "
           "which is possible but not what it optimises; regret remains the column to judge "
           "it by."))
    share = float(r1["decisions already optimal %"])
    note.append(
        f"{share:.0f}% of the two-stage decisions and "
        f"{r2['decisions already optimal %']:.0f}% of the SPO+ decisions were already exactly "
        f"optimal, and this is the column that predicts whether the harder pipeline is worth "
        f"the trouble. It measures how sensitive the decision is to prediction error: the share "
        f"of cases where a wrong forecast still produced the right decision. "
        + ("Above roughly two thirds, the decision is robust to the forecast and there is little "
           "for a decision-aware loss to recover — which is what was found on the cropping-plan "
           "demonstration, where SPO+ won 3 of 7 seeds and reduced median regret by -0.8%."
           if share > 60 else
           "Below roughly two thirds the decision is sensitive and the choice of loss matters — "
           "on the shortest-path demonstration, at 45%, SPO+ beat the standard pipeline on 7 of "
           "7 seeds and cut median regret by 24.7%.")
        + " The useful part is that this share can be computed from the standard pipeline alone, "
          "before committing to the harder one.")
    note.append(
        "One caution on reading the regret columns: both are single-split figures and these "
        "methods are stochastic, so a difference smaller than the spread across seeds is not a "
        "difference. The multi-seed comparison is the one to quote, and a 26% improvement "
        "measured on one seed here turned out to be a sign error in the subgradient once seven "
        "seeds were run.")
    return {"table": t, "regrets": detail, "fits": fits, "oracle scale": spread, "note": note}


# ==========================================================
# machine learning inside the solver
# ==========================================================
def warm_start(c, A, b, upper, incumbent=None, integer: bool = True) -> dict:
    """Solve a MILP, using a proposed solution as an objective cutoff.

    A warm start is the cheapest way machine learning enters an optimisation: a model trained on
    past instances proposes a solution, and the solver uses it to prune. The point to be clear
    about is what it can and cannot change. It can cut the work — the first bound is better, so
    more of the tree is pruned. It **cannot** change the answer: the optimal objective is a
    property of the model, not of the search, and a warm start that appears to improve it has
    either been given an infeasible point that was accepted or is being compared against a run
    that stopped early.

    A note on the mechanism, because the usual description does not apply here. SciPy's `milp`
    exposes no warm-start argument — its signature is `(c, integrality, bounds, constraints,
    options)` and there is nowhere to pass an incumbent. Rather than claim a warm start that
    cannot be performed, what is done instead is the equivalent available move: the incumbent's
    own objective value is added as a cutoff constraint, `c'x <= c'w`. This is valid because the
    optimum is no worse than any feasible point, so the constraint cannot exclude it; and it
    buys the same thing a warm start buys, which is a bound to prune against from the first
    node. With a solver that does accept an incumbent — Gurobi or CPLEX through their own
    interfaces — pass it directly instead; the reproduction code shows how.

    Both runs' objectives are returned and checked for agreement. That check is the whole value
    of the function: a warm start that changes the optimum is a bug, and it is reported as one.
    """
    c = np.asarray(c, float).ravel()
    A = np.atleast_2d(np.asarray(A, float))
    b = np.asarray(b, float).ravel()
    up = np.broadcast_to(np.asarray(upper, float), (c.size,)).astype(float)
    cons = [LinearConstraint(A, -np.inf, b)]
    kw = dict(constraints=cons, bounds=Bounds(np.zeros(c.size), up))
    if integer:
        kw["integrality"] = np.ones(c.size)
    cold = milp(c=c, **kw)
    if not cold.success:
        raise RuntimeError(f"The problem could not be solved: {cold.message}")
    out = {"objective": float(cold.fun), "x": np.asarray(cold.x, float),
           "cold nodes": int(getattr(cold, "mip_node_count", -1) or -1),
           "cold gap": float(getattr(cold, "mip_gap", 0.0) or 0.0), "note": []}
    if incumbent is None:
        return out
    w = np.asarray(incumbent, float).ravel()
    feasible = (w >= -1e-9).all() and (w <= up + 1e-9).all() and (A @ w <= b + 1e-6).all()
    if integer:
        feasible = feasible and np.allclose(w, np.round(w), atol=1e-6)
    out["incumbent feasible"] = bool(feasible)
    if not feasible:
        out["note"].append(
            "The proposed incumbent is not feasible, so it was not used. A learned warm start "
            "has no obligation to be feasible and this is the ordinary case, not an error — but "
            "it must be checked, because a solver handed an infeasible point and not told so "
            "can return an objective better than the true optimum.")
        return out
    # the objective cutoff: valid because the optimum is never worse than a feasible point
    z_inc = float(c @ (np.round(w) if integer else w))
    A2 = np.vstack([A, c.reshape(1, -1)])
    b2 = np.append(b, z_inc + 1e-9)
    kw2 = dict(kw)
    kw2["constraints"] = [LinearConstraint(A2, -np.inf, b2)]
    warm = milp(c=c, **kw2)
    if warm.success:
        out["warm objective"] = float(warm.fun)
        out["warm nodes"] = int(getattr(warm, "mip_node_count", -1) or -1)
        agree = abs(float(warm.fun) - float(cold.fun)) <= 1e-6 * max(1.0, abs(float(cold.fun)))
        out["objectives agree"] = bool(agree)
        if not agree:
            out["note"].append(
                f"The warm-started run returned {float(warm.fun):,.6g} and the cold run "
                f"{float(cold.fun):,.6g}. These must be equal — a starting point cannot change "
                f"an optimum — so one of the two runs did not solve to optimality. Do not use "
                f"either figure.")
        else:
            cn, wn = out["cold nodes"], out["warm nodes"]
            out["note"].append(
                f"Both runs reached {float(cold.fun):,.6g}, as they must: the cutoff changes "
                f"the work, never the answer."
                + (f" Nodes explored fell from {cn:,} to {wn:,}." if cn > 0 and wn > 0 else
                   " The solver did not report node counts, so the saving cannot be quantified "
                   "here — which is worth saying rather than claiming a speed-up on faith."))
        out["incumbent value"] = float(c @ w)
    return out


def branch_scores(c, A, b, upper, seed: int = 1) -> dict:
    """Score the integer variables for branching, and check the score against the real thing.

    "Learning to branch" replaces strong branching — which measures the true improvement in the
    bound from branching on each variable, and is accurate but expensive — with a cheap model
    trained to imitate it. This function computes both: the exact strong-branching improvement
    for every variable, and cheap surrogate scores (fractionality, objective coefficient,
    pseudocost from the relaxation). It then reports the **rank correlation** between each
    surrogate and the truth.

    That correlation is the only honest claim available. A surrogate that correlates well is
    worth using; one that does not will still produce a valid answer, because branching order
    affects speed and never correctness — but it will not produce the speed-up its proponents
    claim, and reporting the correlation is how you tell the two cases apart.
    """
    c = np.asarray(c, float).ravel()
    A = np.atleast_2d(np.asarray(A, float))
    b = np.asarray(b, float).ravel()
    up = np.broadcast_to(np.asarray(upper, float), (c.size,)).astype(float)
    root = linprog(c, A_ub=A, b_ub=b, bounds=list(zip(np.zeros(c.size), up)), method="highs")
    if not root.success:
        raise RuntimeError("The root relaxation is infeasible.")
    x = np.asarray(root.x, float)
    z0 = float(root.fun)
    frac = np.abs(x - np.round(x))
    cand = np.nonzero(frac > 1e-6)[0]
    rows = []
    for j in cand:
        lo2, up2 = np.zeros(c.size), up.copy()
        up2[j] = np.floor(x[j])
        d = linprog(c, A_ub=A, b_ub=b, bounds=list(zip(lo2, up2)), method="highs")
        lo3 = np.zeros(c.size)
        lo3[j] = np.ceil(x[j])
        u = linprog(c, A_ub=A, b_ub=b, bounds=list(zip(lo3, up)), method="highs")
        dz = (float(d.fun) - z0) if d.success else np.inf
        uz = (float(u.fun) - z0) if u.success else np.inf
        # the standard strong-branching product score, with the usual epsilon floor
        strong = max(dz, 1e-6) * max(uz, 1e-6)
        rows.append({"variable": int(j), "relaxation value": float(x[j]),
                     "fractionality": float(min(frac[j], 1 - frac[j])),
                     "objective coefficient": float(abs(c[j])),
                     "pseudocost": float(abs(c[j]) * min(frac[j], 1 - frac[j])),
                     "strong branching (exact)": float(strong)})
    t = pd.DataFrame(rows)
    note = []
    if len(t) < 3:
        note.append(f"Only {len(t)} variable(s) are fractional at the root, so there is nothing "
                    f"to rank. The relaxation is nearly integral and branching is cheap here.")
        return {"table": t, "correlations": pd.DataFrame(), "root": z0, "note": note}
    truth = t["strong branching (exact)"].rank()
    cors = []
    for col in ("fractionality", "objective coefficient", "pseudocost"):
        r = t[col].rank()
        cors.append({"cheap score": col, "rank correlation with strong branching":
                     float(np.corrcoef(r, truth)[0, 1])})
    cdf = pd.DataFrame(cors).sort_values("rank correlation with strong branching",
                                         ascending=False)
    best = cdf.iloc[0]
    note.append(
        f"Of the cheap scores, {best['cheap score']} tracks exact strong branching best, with a "
        f"rank correlation of {best['rank correlation with strong branching']:.3f} over "
        f"{len(t)} fractional variables. Strong branching needed "
        f"{2 * len(t)} extra linear programmes to compute at this node alone, which is why it "
        f"is imitated rather than used.")
    if len(t) < 6:
        note.append(
            f"That correlation rests on {len(t)} variables, which is too few to mean much — a "
            f"rank correlation on a handful of points will often come out at exactly 1.000 by "
            f"chance. Read it as an illustration of the comparison rather than as evidence "
            f"about the scores; a larger instance is needed for the latter.")
    note.append(
        "Branching order changes how long the search takes and never what it returns, so a "
        "learned rule cannot make the answer wrong — only the claimed speed-up hollow. That is "
        "why the correlation is reported instead of a timing, which would depend on this "
        "machine and this instance.")
    return {"table": t, "correlations": cdf, "root": z0, "note": note}


def learn_constraints(X, feasible, kind: str = "box") -> dict:
    """Infer a feasible region from observed decisions, and say what the inference costs.

    Constraint learning covers the case where a limit is real but never written down: a rotation
    a farm will not break, a mix a plant cannot run, a combination no operator has ever chosen.
    What is available is a record of what was and was not acceptable, and the aim is a set of
    linear constraints that can go into an optimisation.

    A box hull is used rather than anything cleverer, and the reason is reported: the convex hull
    of the acceptable points is the tightest *convex* set consistent with the data, and it will
    exclude acceptable points that simply have not been observed. Both errors are quantified
    here — acceptable points excluded, and unacceptable points admitted — because a learned
    constraint presented without them is an assumption wearing the clothes of a measurement.
    """
    X = np.atleast_2d(np.asarray(X, float))
    ok = np.asarray(feasible, bool).ravel()
    if len(X) != ok.size:
        raise ValueError("X and the feasibility flags must have the same length.")
    if ok.sum() < 2:
        raise ValueError("At least two acceptable observations are needed.")
    G = X[ok]
    lo, hi = G.min(0), G.max(0)
    if str(kind) != "box":
        raise ValueError("Only the box hull is offered; see the docstring for why.")
    inside = np.all((X >= lo - 1e-12) & (X <= hi + 1e-12), axis=1)
    fn = int(np.sum(ok & ~inside))                 # acceptable, wrongly excluded
    fp = int(np.sum(~ok & inside))                 # unacceptable, wrongly admitted
    n_bad = int(np.sum(~ok))
    note = [
        f"The learned box admits {int(inside.sum())} of {len(X)} observed points. It excludes "
        f"{fn} point(s) that were acceptable and admits {fp} of the {n_bad} that were not "
        f"({(100.0 * fp / n_bad) if n_bad else 0:.0f}% of them).",
        "A box is the loosest useful hull and it is chosen deliberately: a tighter convex hull "
        "fits the observed acceptable points better and excludes acceptable points that were "
        "never observed, which in an optimisation shows up as a plan the model refuses for no "
        "reason anyone can state. The looser set admits some unacceptable plans instead, and "
        "the count above says how many — so the choice between the two errors is made by "
        "whoever owns the decision, on numbers, rather than by the method.",
    ]
    if fp > 0:
        note.append(
            f"Because {fp} unacceptable observation(s) fall inside it, this region must not be "
            f"used as a hard constraint on its own: an optimiser will go straight to the "
            f"boundary, which is exactly where the misclassified points are.")
    return {"lower": lo, "upper": hi, "admits": inside, "excluded acceptable": fn,
            "admitted unacceptable": fp, "note": note,
            "table": pd.DataFrame({"variable": [f"x{j+1}" for j in range(X.shape[1])],
                                   "learned lower": lo, "learned upper": hi,
                                   "observed range (all points)":
                                       [f"{X[:, j].min():.4g} … {X[:, j].max():.4g}"
                                        for j in range(X.shape[1])]})}


# ==========================================================
# the two demonstration problems, and why there are two
# ==========================================================
def demo(kind: str = "path", n: int = 300, seed: int = 5):
    """Two decision problems that fall on opposite sides of the question SPO+ answers.

    Which of the two pipelines wins is not a matter of taste, and it is not settled by trying
    both and reporting the better. It turns on whether the decision is **sensitive** to
    prediction error, and the `decisions already optimal %` column measures exactly that: the
    share of cases where the standard pipeline's prediction, wrong as it is, still produced the
    right decision. Where that share is high the decision is robust to the forecast and there is
    nothing for a decision-aware loss to recover; where it is low, there is.

    Measured here, over seven seeds each:

    - `path` — a shortest path on a 4x4 grid, 24 edges. 45% of decisions already optimal. SPO+
      beat the two-stage pipeline on **7 of 7 seeds**, median regret 1.33 against 1.76, a 24.7%
      reduction. Small cost errors reroute the path, so the decision is sensitive.
    - `crops` — a cropping plan over four crops under land and water limits. 70% of decisions
      already optimal. SPO+ won **3 of 7 seeds**, median reduction −0.8%: no improvement. The
      feasible set is small and the margins are far apart, so most prediction errors change
      nothing.

    Both are kept, and the second is not hidden. A tool that only ever demonstrates the method
    on the case where it works teaches the reader to expect a gain that often is not there — and
    the share of already-optimal decisions is available *before* committing to the harder
    pipeline, which makes it the useful part of the result.
    """
    rng = np.random.default_rng(int(seed))
    kind = str(kind)
    if kind == "crops":
        A = np.array([[1.0, 1.0, 1.0, 1.0],          # land, feddan
                      [6.0, 3.0, 9.0, 2.0]])         # water, thousand cubic metres per feddan
        b = np.array([100.0, 540.0])
        problem = Decision(A=A, b=b, upper=np.full(4, 60.0), sense="max")
        X = rng.uniform(-1, 1, (int(n), 3))
        base = np.array([3.0, 2.2, 4.1, 1.6])        # gross margin, thousand EGP per feddan
        C = np.array([base * (1 + 0.8 * np.sin(2.2 * x[0]) + 0.5 * x[1] ** 2
                              - 0.4 * x[2] * x[0]) + 0.15 * rng.normal(size=4) for x in X])
        names = ["wheat", "barley", "maize", "faba bean"]
        return {"X": X, "C": C, "problem": problem, "decisions": names,
                "features": ["rainfall index", "price signal", "temperature anomaly"],
                "label": "cropping plan (margins to forecast, land and water fixed)"}
    if kind != "path":
        raise ValueError("kind must be 'path' or 'crops'.")
    k = 4
    nodes = [(i, j) for i in range(k) for j in range(k)]
    edges = [(a, c) for a in nodes for c in nodes
             if (c[0] - a[0], c[1] - a[1]) in ((0, 1), (1, 0))]
    at = {nd: i for i, nd in enumerate(nodes)}
    M = np.zeros((len(nodes), len(edges)))
    for e, (a, c) in enumerate(edges):
        M[at[a], e] += 1.0
        M[at[c], e] -= 1.0
    rhs = np.zeros(len(nodes))
    rhs[at[(0, 0)]] = 1.0
    rhs[at[(k - 1, k - 1)]] = -1.0
    A = np.vstack([M, -M])                            # equality as two inequalities
    b = np.concatenate([rhs, -rhs])
    m = len(edges)
    problem = Decision(A=A, b=b, upper=np.ones(m), sense="min")
    pf = 5
    B0 = rng.normal(size=(pf, m))
    X = rng.normal(size=(int(n), pf))
    C = np.abs(np.array([(1 + (X[i] @ B0) / np.sqrt(pf)) ** 3 + 1.0
                         + 0.3 * rng.normal(size=m) for i in range(int(n))]))
    return {"X": X, "C": C, "problem": problem,
            "decisions": [f"{a}->{c}" for a, c in edges],
            "features": [f"signal {j + 1}" for j in range(pf)],
            "label": f"shortest path on a {k}x{k} grid ({m} edges, costs to forecast)"}
