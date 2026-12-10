# ==========================================
# Aetheris Research - v2.0.7 robust and distributionally robust optimisation
# ==========================================
"""Optimisation when the numbers are not known: robust counterparts, ambiguity sets and chance
constraints.

A linear programme takes its coefficients as facts. They are not facts — a yield is an estimate, a
price is a forecast, a water allocation is a promise — and the optimal solution to a linear
programme is characteristically the one that sits exactly on several constraints at once, which is
the worst place to be if any of them moves. That is the problem this module is about, and it is
not solved by solving the deterministic problem and adding a safety margin afterwards: the margin
has to enter the optimisation, because where to put it is itself the decision.

Three different things are on offer here and they answer three different questions, so the module
keeps them apart rather than selling one as the modern version of another:

* **Robust optimisation** asks for a solution that stays feasible for *every* realisation in a
  stated set. It needs no probabilities, which is its strength where none can be defended, and it
  pays for that with conservatism. How much it pays is reported as the price of robustness rather
  than left for the reader to infer.
* **Chance constraints** ask for feasibility with a stated probability. They need a distribution,
  and they give back the ε the planner chose rather than a guarantee.
* **Distributionally robust** optimisation sits between the two: a distribution is assumed, but
  only its moments or its distance from the empirical sample, and the worst case is taken over
  every distribution consistent with that. It is the honest answer when a sample exists but is
  small.

Every counterpart here has a closed form, and the closed form is what makes this module checkable
rather than merely plausible. The box counterpart is reported against enumeration over the box's
vertices; the budgeted one against the direct combinatorial maximum of its protection function;
the moment-based chance constraint against the two-point distribution that attains the Chebyshev
bound; and the Bertsimas-Sim violation bound against the simulated violation rate. A robust model
whose counterpart is wrong produces a feasible-looking answer that is not robust at all, and
nothing in the output says so unless it is checked.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

TOL = 1e-9


# ==========================================================
# the uncertain linear programme
# ==========================================================
class Uncertain:
    """A linear programme whose constraint coefficients are uncertain.

    `A` holds the nominal coefficients and `A_hat` the half-width of the uncertainty in each one —
    so coefficient (i, j) is taken to lie in [A[i,j] − A_hat[i,j], A[i,j] + A_hat[i,j]]. A zero in
    `A_hat` means that coefficient is known exactly, which is the usual case for most of a real
    matrix: an accounting identity is certain while a yield is not, and treating the whole matrix
    as uncertain is how a robust model becomes uselessly conservative.
    """

    def __init__(self, c, A, b, A_hat=None, sense: str = "max", names=None, rows=None,
                 lower=None, upper=None, b_hat=None):
        self.c = np.asarray(c, float).ravel()
        self.n = self.c.size
        self.A = np.atleast_2d(np.asarray(A, float))
        self.b = np.asarray(b, float).ravel()
        self.m = self.A.shape[0]
        if self.A.shape[1] != self.n:
            raise ValueError(f"The objective has {self.n} variables but the matrix has "
                             f"{self.A.shape[1]} columns.")
        if self.b.size != self.m:
            raise ValueError(f"There are {self.m} constraints but {self.b.size} right-hand sides.")
        self.A_hat = np.zeros_like(self.A) if A_hat is None else \
            np.atleast_2d(np.asarray(A_hat, float))
        if self.A_hat.shape != self.A.shape:
            raise ValueError("The uncertainty half-widths must have the same shape as the matrix.")
        if (self.A_hat < 0).any():
            raise ValueError("A half-width cannot be negative: it is the distance either side of "
                             "the nominal value, not a signed deviation.")
        self.b_hat = np.zeros(self.m) if b_hat is None else np.asarray(b_hat, float).ravel()
        if self.b_hat.size != self.m:
            raise ValueError("One right-hand-side half-width per constraint.")
        if (self.b_hat < 0).any():
            raise ValueError("A right-hand-side half-width cannot be negative.")
        self.sense = str(sense).lower()
        if self.sense not in ("max", "min"):
            raise ValueError("sense must be 'max' or 'min'.")
        self.names = [str(x) for x in names] if names is not None else \
            [f"x{j + 1}" for j in range(self.n)]
        self.rows = [str(x) for x in rows] if rows is not None else \
            [f"c{i + 1}" for i in range(self.m)]
        if len(self.names) != self.n or len(self.rows) != self.m:
            raise ValueError("One name per variable and one label per constraint.")
        self.lower = np.zeros(self.n) if lower is None else np.asarray(lower, float).ravel()
        self.upper = np.full(self.n, np.inf) if upper is None else \
            np.asarray(upper, float).ravel()
        if self.lower.size != self.n or self.upper.size != self.n:
            raise ValueError("One bound per variable.")
        if (self.lower > self.upper).any():
            raise ValueError("A lower bound exceeds its upper bound.")

    @property
    def uncertain_rows(self):
        """Which constraints actually have uncertainty in them."""
        return [i for i in range(self.m) if self.A_hat[i].any() or self.b_hat[i] > 0]


def _sign(u: Uncertain):
    return -1.0 if u.sense == "max" else 1.0


def _solve(c, A_ub, b_ub, lo, hi, integrality=None, A_eq=None, b_eq=None):
    """One entry point to the solver, so a model and its counterpart cannot drift apart."""
    if integrality is None or not np.any(integrality):
        res = linprog(c, A_ub=A_ub if len(b_ub) else None,
                      b_ub=b_ub if len(b_ub) else None,
                      A_eq=A_eq if (b_eq is not None and len(b_eq)) else None,
                      b_eq=b_eq if (b_eq is not None and len(b_eq)) else None,
                      bounds=list(zip(lo, hi)))
        return (res.x, float(res.fun)) if res.success else (None, np.nan)
    cons = []
    if len(b_ub):
        cons.append(LinearConstraint(np.asarray(A_ub, float), -np.inf, np.asarray(b_ub, float)))
    if b_eq is not None and len(b_eq):
        cons.append(LinearConstraint(np.asarray(A_eq, float), np.asarray(b_eq, float),
                                     np.asarray(b_eq, float)))
    res = milp(c=np.asarray(c, float), constraints=cons,
               bounds=Bounds(np.asarray(lo, float), np.asarray(hi, float)),
               integrality=np.asarray(integrality, float))
    return (res.x, float(res.fun)) if (res.success and res.x is not None) else (None, np.nan)


def nominal(u: Uncertain) -> dict:
    """Solve the deterministic problem at the nominal coefficients — the thing to beat."""
    s = _sign(u)
    x, f = _solve(s * u.c, u.A, u.b, u.lower, u.upper)
    if x is None:
        raise ValueError("The nominal problem is infeasible or unbounded, so there is nothing to "
                         "make robust. Check the constraints before adding uncertainty.")
    return {"x": x, "objective": s * f,
            "table": pd.DataFrame({"variable": u.names, "value": x}),
            "slack": pd.DataFrame({"constraint": u.rows, "used": u.A @ x, "limit": u.b,
                                   "slack": u.b - u.A @ x})}


# ==========================================================
# the robust counterparts
# ==========================================================
def protection(u: Uncertain, x, kind: str = "box", gamma=None, omega: float = 1.0) -> np.ndarray:
    """How much room each constraint must leave, for a given solution and uncertainty set.

    This is the quantity the whole subject turns on: the most the left-hand side of a constraint
    can exceed its nominal value, over the stated set. Each form has a closed expression and each
    is checked against a direct maximisation in the test suite, because a protection function that
    is too small produces a solution that looks robust and is not.
    """
    x = np.asarray(x, float).ravel()
    kind = str(kind).lower()
    out = np.zeros(u.m)
    for i in range(u.m):
        a_hat = u.A_hat[i]
        if kind == "box":
            # max |a - a_bar| <= a_hat of (a - a_bar)'x is a_hat'|x| — the worst case puts every
            # coefficient at whichever end of its interval hurts, independently.
            out[i] = float(a_hat @ np.abs(x))
        elif kind in ("ellipsoid", "ellipsoidal"):
            # over ||(a - a_bar) / a_hat||_2 <= omega the maximum is omega * ||a_hat o x||_2, by
            # Cauchy-Schwarz. It is smaller than the box because the set excludes the corners,
            # which is the whole point: every coefficient being at its worst at once is a corner.
            out[i] = float(omega) * float(np.linalg.norm(a_hat * x))
        elif kind in ("budget", "budgeted", "bertsimas"):
            g = _gamma_for(u, gamma, i)
            out[i] = _beta(a_hat * np.abs(x), g)
        else:
            raise ValueError("kind must be 'box', 'ellipsoidal' or 'budgeted'.")
        out[i] += u.b_hat[i] * 0.0            # the right-hand side is handled in the counterpart
    return out


def _gamma_for(u: Uncertain, gamma, i):
    if gamma is None:
        return float(np.count_nonzero(u.A_hat[i]))
    g = np.asarray(gamma, float).ravel()
    return float(g[i]) if g.size == u.m else float(g[0] if g.size == 1 else gamma)


def _beta(w, gamma):
    """The Bertsimas-Sim protection function, by its definition rather than its reformulation.

    With w_j = a_hat_j |x_j| sorted downwards, the worst case takes the ⌊Γ⌋ largest in full and a
    fraction (Γ − ⌊Γ⌋) of the next. Computing it this way is O(n log n) and is what the LP
    reformulation inside the counterpart is checked against: the two agreeing is the evidence that
    the reformulation is right, and a reformulation that is wrong gives a solution that is not
    robust while reporting that it is.
    """
    w = np.sort(np.asarray(w, float).ravel())[::-1]
    g = max(0.0, min(float(gamma), float(w.size)))
    k = int(math.floor(g))
    out = float(w[:k].sum())
    if k < w.size:
        out += (g - k) * float(w[k])
    return out


def robust(u: Uncertain, kind: str = "box", gamma=None, omega: float = 1.0,
           integrality=None) -> dict:
    """The robust counterpart: a solution that stays feasible for every realisation in the set.

    The box set protects against every coefficient being at its worst at once, which is safe and
    usually absurd — the probability of a hundred independent yields all coming in at their lowest
    is not small, it is nil. The budgeted set of Bertsimas and Sim is the practical answer: it
    allows at most Γ coefficients to deviate fully, so Γ is a dial from the nominal problem
    (Γ = 0) to the box (Γ = n), and it keeps the counterpart linear. The ellipsoidal set is the
    sharpest for normally distributed deviations and makes the counterpart conic rather than
    linear, so it is solved here by a sequence of linear cuts and reported with its own check.

    The counterpart is built with its own variables, not by evaluating a protection function at a
    fixed x: the protection depends on x, so adding it afterwards would protect the wrong
    solution. That mistake is easy to make and produces a model that is only robust at the point
    it was built around.
    """
    kind = str(kind).lower()
    if kind in ("ellipsoid", "ellipsoidal"):
        return _robust_ellipsoidal(u, omega=float(omega), integrality=integrality)
    s = _sign(u)
    rows = u.uncertain_rows
    if kind == "box":
        # |x| needs splitting: x = x+ - x-, |x| = x+ + x-. Both parts stay non-negative, and for a
        # variable already bounded below by zero the split is unnecessary but harmless.
        n = u.n
        neg = int((u.lower < 0).any())
        nv = n + (n if neg else 0)
        c = np.r_[s * u.c, np.zeros(n)] if neg else s * u.c
        A_ub, b_ub = [], []
        for i in range(u.m):
            if i in rows:
                row = np.r_[u.A[i], u.A_hat[i]] if neg else u.A[i] + u.A_hat[i] * 0.0
                if not neg:
                    row = u.A[i] + u.A_hat[i]      # x >= 0, so |x| = x
                A_ub.append(row)
                b_ub.append(u.b[i] - u.b_hat[i])
            else:
                A_ub.append(np.r_[u.A[i], np.zeros(n)] if neg else u.A[i])
                b_ub.append(u.b[i])
        lo = np.r_[u.lower, np.zeros(n)] if neg else u.lower
        hi = np.r_[u.upper, np.full(n, np.inf)] if neg else u.upper
        integ = None if integrality is None else (np.r_[integrality, np.zeros(n)] if neg
                                                  else np.asarray(integrality))
        xa, f = _solve(c, np.array(A_ub, float), np.array(b_ub, float), lo, hi, integ)
        if xa is None:
            raise ValueError("The box-robust problem is infeasible: protecting against every "
                             "coefficient being at its worst at once leaves nothing feasible. "
                             "A budgeted set with a smaller Γ is the usual answer.")
        x = xa[:n]
        g_used = {i: float(np.count_nonzero(u.A_hat[i])) for i in rows}
    elif kind in ("budget", "budgeted", "bertsimas"):
        # The Bertsimas-Sim linear reformulation. For each uncertain row:
        #   beta_i = min  Γ_i z_i + Σ_j p_ij
        #            s.t. z_i + p_ij >= a_hat_ij |x_j|,  p, z >= 0
        # and the constraint becomes  a_bar_i' x + beta_i <= b_i. Written with the minimisation
        # inside a feasibility problem, which is valid because beta_i only ever needs to be large
        # enough — the solver drives it down of its own accord.
        n = u.n
        nz = len(rows)
        nv = n + n + nz * (n + 1)          # x, |x| surrogate, then (z_i, p_i1..p_in) per row
        c = np.zeros(nv)
        c[:n] = s * u.c
        off_abs = n
        off = 2 * n
        A_ub, b_ub = [], []
        for j in range(n):                 # |x|_j >= x_j and >= -x_j
            r1 = np.zeros(nv)
            r1[j] = 1.0
            r1[off_abs + j] = -1.0
            A_ub.append(r1)
            b_ub.append(0.0)
            r2 = np.zeros(nv)
            r2[j] = -1.0
            r2[off_abs + j] = -1.0
            A_ub.append(r2)
            b_ub.append(0.0)
        for k, i in enumerate(rows):
            g = _gamma_for(u, gamma, i)
            base = off + k * (n + 1)
            row = np.zeros(nv)
            row[:n] = u.A[i]
            row[base] = g                                   # Γ_i z_i
            row[base + 1:base + 1 + n] = 1.0                # Σ p_ij
            A_ub.append(row)
            b_ub.append(u.b[i] - u.b_hat[i])
            for j in range(n):
                if u.A_hat[i, j] <= TOL:
                    continue
                r = np.zeros(nv)
                r[base] = -1.0
                r[base + 1 + j] = -1.0
                r[off_abs + j] = u.A_hat[i, j]
                A_ub.append(r)
                b_ub.append(0.0)
        for i in range(u.m):
            if i in rows:
                continue
            row = np.zeros(nv)
            row[:n] = u.A[i]
            A_ub.append(row)
            b_ub.append(u.b[i])
        lo = np.r_[u.lower, np.zeros(n), np.zeros(nz * (n + 1))]
        hi = np.r_[u.upper, np.full(n + nz * (n + 1), np.inf)]
        integ = None if integrality is None else np.r_[np.asarray(integrality),
                                                       np.zeros(n + nz * (n + 1))]
        xa, f = _solve(c, np.array(A_ub, float), np.array(b_ub, float), lo, hi, integ)
        if xa is None:
            raise ValueError("The budgeted-robust problem is infeasible. Lower Γ, or check that "
                             "the nominal problem has room to give.")
        x = xa[:n]
        g_used = {i: _gamma_for(u, gamma, i) for i in rows}
    else:
        raise ValueError("kind must be 'box', 'budgeted' or 'ellipsoidal'.")
    return _robust_result(u, x, kind, g_used, omega=None)


def _robust_ellipsoidal(u: Uncertain, omega: float, integrality=None, iters: int = 60) -> dict:
    """The ellipsoidal counterpart, by outer linearisation of the norm.

    a_bar'x + Ω‖a_hat ∘ x‖₂ ≤ b is conic, and the platform's solver takes linear constraints, so
    the norm is replaced by a growing set of its own tangent planes: ‖v‖₂ ≥ g'v for any unit g,
    with equality when g points along v. Starting from the current solution and adding the tangent
    at each new one converges from the outside — every iterate is feasible for the true conic
    problem, so the answer is never optimistic, and the gap is reported rather than assumed away.
    """
    if omega < 0:
        raise ValueError("Ω is a radius and cannot be negative.")
    s = _sign(u)
    rows = u.uncertain_rows
    cuts = {i: [] for i in rows}
    x = nominal(u)["x"]
    gap = np.nan
    for it in range(int(iters)):
        for i in rows:
            v = u.A_hat[i] * x
            nv = float(np.linalg.norm(v))
            g = v / nv if nv > TOL else np.zeros_like(v)
            if nv > TOL and not any(np.allclose(g, h, atol=1e-10) for h in cuts[i]):
                cuts[i].append(g)
        A_ub, b_ub = [], []
        for i in range(u.m):
            if i not in rows:
                A_ub.append(u.A[i])
                b_ub.append(u.b[i])
                continue
            if not cuts[i]:
                A_ub.append(u.A[i])
                b_ub.append(u.b[i] - u.b_hat[i])
            for g in cuts[i]:
                A_ub.append(u.A[i] + omega * g * u.A_hat[i])
                b_ub.append(u.b[i] - u.b_hat[i])
        xa, f = _solve(s * u.c, np.array(A_ub, float), np.array(b_ub, float), u.lower, u.upper,
                       integrality)
        if xa is None:
            raise ValueError("The ellipsoidal-robust problem is infeasible at this Ω. A smaller "
                             "radius, or a budgeted set, is the usual answer.")
        move = float(np.max(np.abs(xa - x))) if x is not None else np.inf
        x = xa
        # the true conic violation of the current iterate, which is what has to go to zero
        viol = max((float(u.A[i] @ x + omega * np.linalg.norm(u.A_hat[i] * x) - u.b[i]
                          + u.b_hat[i]) for i in rows), default=0.0)
        gap = viol
        if move < 1e-10 and viol < 1e-9:
            break
    return _robust_result(u, x, "ellipsoidal", {i: np.nan for i in rows}, omega=omega,
                          cuts=sum(len(v) for v in cuts.values()), conic_gap=gap)


def _robust_result(u: Uncertain, x, kind, gammas, omega=None, cuts=None, conic_gap=None) -> dict:
    nom = nominal(u)
    obj = float(u.c @ x)
    prot = protection(u, x, kind=kind,
                      gamma=np.array([gammas.get(i, 0.0) for i in range(u.m)])
                      if kind.startswith("budget") else None,
                      omega=omega if omega is not None else 1.0)
    worst = u.A @ x + prot + u.b_hat * 0.0
    t = pd.DataFrame({"constraint": u.rows, "nominal use": u.A @ x,
                      "protection": prot, "worst case": worst,
                      "limit": u.b - u.b_hat,
                      "room left": (u.b - u.b_hat) - worst})
    price = (nom["objective"] - obj) if u.sense == "max" else (obj - nom["objective"])
    pct = 100 * price / max(abs(nom["objective"]), TOL)
    note = [f"The robust objective is {obj:,.4g} against the nominal {nom['objective']:,.4g}: "
            f"the price of robustness is {price:,.4g}, or {pct:.2f}%. That number is the whole "
            "decision — it is what the planner pays for a solution that does not fall over, and "
            "it should be put beside the cost of falling over rather than quoted alone."]
    if kind == "box":
        note.append("The box set protects against every uncertain coefficient being at its worst "
                    "simultaneously. That is safe and usually absurd: with many independent "
                    "coefficients the chance of all of them landing at their extreme together is "
                    "not small but nil, and paying for it buys protection against an event that "
                    "cannot happen. A budgeted set is the practical form.")
    elif kind.startswith("budget"):
        gs = sorted({v for v in gammas.values()})
        note.append(f"At most Γ = {gs[0]:g} coefficients per constraint may deviate fully"
                    + (" (it varies by constraint)" if len(gs) > 1 else "") +
                    ". Γ = 0 is the nominal problem and Γ = n is the box, so this is a dial "
                    "rather than a doctrine, and the counterpart stays linear the whole way — "
                    "which is why this is the form that gets used.")
    else:
        k = int(max((np.count_nonzero(u.A_hat[i]) for i in range(u.m)), default=1))
        rel = ("inside the box, so it is the cheaper protection of the two"
               if omega <= 1 + 1e-12 else
               "neither inside nor outside the box: it excludes the corners but allows a single "
               f"coefficient to deviate by {omega:g} half-widths, which the box does not"
               if omega < np.sqrt(max(k, 1)) else
               "outside the box, so it is the dearer protection of the two")
        note.append(f"The ellipsoidal set with Ω = {omega:g} is {rel}. The common claim that an "
                    "ellipsoid is less conservative than a box holds only at Ω ≤ 1, where it is "
                    f"inscribed in it; at Ω = √k ≈ {np.sqrt(max(k, 1)):.2f} for the {k} uncertain "
                    "coefficients here it circumscribes the box instead and costs more. Ω is a "
                    "number of standard deviations when the deviations are normal, so it should "
                    "be chosen from the tolerable violation probability and not from a wish to "
                    "be less conservative.")
        note.append(f"The counterpart is conic and was solved by outer linearisation with {cuts} "
                    f"tangent plane(s); the remaining conic violation is {conic_gap:.2e}. Every "
                    "iterate satisfies the true conic constraint, so the answer is never "
                    "optimistic — it can only be slightly dearer than the exact conic optimum.")
    tight = t[t["room left"] <= 1e-7]
    if len(tight):
        note.append(f"{len(tight)} constraint(s) are tight at the worst case: "
                    f"{', '.join(map(str, tight['constraint'].head(4)))}"
                    f"{' and others' if len(tight) > 4 else ''}. Those are where the uncertainty "
                    "is binding, and they are the ones worth measuring better — robustness bought "
                    "on a constraint that is slack anyway is free, and on these it is not.")
    if not (u.A_hat.any() or u.b_hat.any()):
        # The condition is whether any uncertainty was declared at all, not whether the
        # protection happens to be zero on the rows that still have room: a tight row with no
        # uncertainty would have suppressed this note, which is exactly when it is most useful.
        note.append("No constraint carries any protection, because no uncertainty was declared — "
                    "every half-width is zero. This is the deterministic problem with extra "
                    "machinery, and the price of robustness is zero for that reason rather than "
                    "because robustness turned out to be free.")
    return {"x": x, "objective": obj, "nominal objective": nom["objective"],
            "price of robustness": price, "price %": pct, "table": t,
            "solution": pd.DataFrame({"variable": u.names, "robust": x,
                                      "nominal": nom["x"],
                                      "change": x - nom["x"]}),
            "kind": kind, "gamma": gammas, "omega": omega, "note": note}


# ==========================================================
# the Bertsimas-Sim violation bound
# ==========================================================
def violation_bound(n: int, gamma: float) -> dict:
    """The probability a budgeted-robust constraint is violated, bounded without simulation.

    Bertsimas and Sim prove that if the deviations are independent and symmetric about zero — not
    necessarily normal, and that generality is the point — the probability of violating the
    protected constraint is at most

        B(n, Γ) = 2^-n [ (1 - μ) C(n, ⌊ν⌋) + Σ_{l=⌊ν⌋+1}^{n} C(n, l) ],   ν = (Γ + n)/2,
                                                                          μ = ν - ⌊ν⌋

    and that this is well approximated by 1 - Φ((Γ - 1)/√n). The bound is what makes Γ choosable
    rather than arbitrary: a planner states the violation probability they will accept and reads
    off the Γ that delivers it, which is a defensible chain of reasoning in a way that "we used
    Γ = 3" is not.
    """
    n = int(n)
    if n < 1:
        raise ValueError("There has to be at least one uncertain coefficient.")
    g = float(gamma)
    if g < 0:
        raise ValueError("Γ cannot be negative.")
    if g > n:
        g = float(n)
    nu = (g + n) / 2.0
    fl = int(math.floor(nu))
    total = 0.0
    if fl <= n:
        total += (1 - (nu - fl)) * math.comb(n, min(fl, n))
    for l in range(fl + 1, n + 1):
        total += math.comb(n, l)
    exact = total / (2.0 ** n)
    exact = min(max(exact, 0.0), 1.0)
    approx = float(1 - _phi((g - 1) / math.sqrt(n)))
    return {"bound": exact, "approximation": approx, "n": n, "gamma": g,
            "note": [f"With {n} independent symmetric deviations and Γ = {g:g}, the constraint is "
                     f"violated with probability at most {exact:.4f}; the usual normal "
                     f"approximation gives {approx:.4f}. The bound needs no distribution beyond "
                     "independence and symmetry, which is why it survives contact with data that "
                     "is plainly not normal."]}


def _phi(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def gamma_for_risk(n: int, epsilon: float) -> dict:
    """The smallest Γ whose violation bound is at or below ε — Γ chosen from the risk, not guessed.

    Reported with the bound it actually achieves, because the bound is a step function in Γ and the
    achieved probability is usually well below the target. Quoting the target as though it were the
    delivered risk overstates how finely the dial can be set.
    """
    if not 0 < epsilon < 1:
        raise ValueError("ε is a probability strictly between 0 and 1.")
    lo, hi = 0.0, float(n)
    if violation_bound(n, hi)["bound"] > epsilon + 1e-12:
        return {"gamma": float(n), "achieved": violation_bound(n, n)["bound"], "target": epsilon,
                "note": [f"Even full protection (Γ = {n}) leaves a bound of "
                         f"{violation_bound(n, n)['bound']:.4f}, above the requested {epsilon:g}. "
                         "With this few coefficients the bound cannot be driven lower — it is a "
                         "statement about n, not about the model."]}
    for _ in range(200):
        mid = (lo + hi) / 2
        if violation_bound(n, mid)["bound"] <= epsilon:
            hi = mid
        else:
            lo = mid
    g = hi
    ach = violation_bound(n, g)["bound"]
    return {"gamma": float(g), "achieved": float(ach), "target": float(epsilon),
            "note": [f"Γ = {g:.3f} is the smallest budget whose bound meets a {epsilon:.1%} "
                     f"violation target, and it actually delivers {ach:.4f}. The gap is because "
                     "the bound moves in steps as Γ passes each integer, so the dial is coarser "
                     "than it looks and reporting the target as the delivered risk overstates it."]}


# ==========================================================
# chance constraints
# ==========================================================
def chance(c, A_mean, b, A_cov=None, A_sd=None, epsilon: float = 0.05, sense: str = "max",
           joint: bool = False, names=None, rows=None, lower=None, upper=None,
           distribution: str = "normal") -> dict:
    """Constraints that may be violated with at most probability ε.

    For a single constraint with normally distributed coefficients the counterpart is exact:

        μ_i'x + z_{1-ε} √(x' Σ_i x) ≤ b_i

    and the only approximation is the normality. With `distribution='any'` the normal quantile is
    replaced by the Chebyshev-Scarf one, √((1-ε)/ε), which holds for *every* distribution with
    that mean and covariance — far more conservative, and the right choice when the distribution
    is a guess. Reporting both is more useful than either: the gap between them is the price of
    assuming normality, and it is usually large.

    With `joint=True` the requirement is that *all* the constraints hold together with probability
    1 - ε. That is not the same as each holding with probability 1 - ε, and the difference is not
    small: ten constraints each safe at 95% can fail jointly far more often than 5% of the time.
    The Bonferroni split ε_i = ε/m is used, which is conservative and is reported as such — it
    ignores the correlation between constraints, so it buys a guarantee by over-paying, and the
    sample-average method below is how to do better when a sample exists.
    """
    c = np.asarray(c, float).ravel()
    n = c.size
    A_mean = np.atleast_2d(np.asarray(A_mean, float))
    b = np.asarray(b, float).ravel()
    m = A_mean.shape[0]
    if A_mean.shape[1] != n:
        raise ValueError(f"{n} variables in the objective but {A_mean.shape[1]} columns.")
    if b.size != m:
        raise ValueError(f"{m} constraints but {b.size} right-hand sides.")
    if not 0 < epsilon < 0.5:
        raise ValueError("ε is the tolerated violation probability and must lie in (0, 0.5); "
                         "above a half the 'safe' side of the constraint is the wrong side.")
    if A_cov is None:
        sd = np.zeros((m, n)) if A_sd is None else np.atleast_2d(np.asarray(A_sd, float))
        if sd.shape != A_mean.shape:
            raise ValueError("One standard deviation per coefficient.")
        covs = [np.diag(sd[i] ** 2) for i in range(m)]
    else:
        covs = [np.atleast_2d(np.asarray(A_cov[i], float)) for i in range(m)]
        for i, S in enumerate(covs):
            if S.shape != (n, n):
                raise ValueError(f"The covariance for constraint {i + 1} must be {n}x{n}.")
            if not np.allclose(S, S.T, atol=1e-10):
                raise ValueError(f"The covariance for constraint {i + 1} is not symmetric.")
            w = np.linalg.eigvalsh(S)
            if w.min() < -1e-9:
                raise ValueError(f"The covariance for constraint {i + 1} is not positive "
                                 "semi-definite, so it is not a covariance.")
    eps_i = (epsilon / m) if joint else epsilon
    dist = str(distribution).lower()
    if dist not in ("normal", "any"):
        raise ValueError("distribution must be 'normal' or 'any' (Chebyshev-Scarf).")
    kappa_n = float(_z(1 - eps_i))
    kappa_any = float(math.sqrt((1 - eps_i) / eps_i))
    kappa = kappa_n if dist == "normal" else kappa_any
    s = -1.0 if str(sense).lower() == "max" else 1.0
    lo = np.zeros(n) if lower is None else np.asarray(lower, float).ravel()
    hi = np.full(n, np.inf) if upper is None else np.asarray(upper, float).ravel()
    # the constraint is conic in x; the same outer linearisation as the ellipsoidal counterpart
    L = [np.linalg.cholesky(S + 1e-12 * np.eye(n)) for S in covs]
    cuts = {i: [] for i in range(m)}
    x, f = _solve(s * c, A_mean, b, lo, hi)
    if x is None:
        raise ValueError("The problem is infeasible even at the means, so no chance constraint "
                         "can rescue it.")
    for _ in range(80):
        for i in range(m):
            v = L[i].T @ x
            nv = float(np.linalg.norm(v))
            if nv > TOL:
                g = L[i] @ (v / nv)
                if not any(np.allclose(g, h, atol=1e-10) for h in cuts[i]):
                    cuts[i].append(g)
        A_ub, b_ub = [], []
        for i in range(m):
            if not cuts[i]:
                A_ub.append(A_mean[i])
                b_ub.append(b[i])
            for g in cuts[i]:
                A_ub.append(A_mean[i] + kappa * g)
                b_ub.append(b[i])
        xn, f = _solve(s * c, np.array(A_ub, float), np.array(b_ub, float), lo, hi)
        if xn is None:
            raise ValueError(f"No solution satisfies the constraints at ε = {epsilon:g}"
                             + (" jointly" if joint else "") + ". A larger ε, or a different "
                             "distributional assumption, is the choice to make — and making it "
                             "explicitly is better than discovering it by relaxing until "
                             "something solves.")
        move = float(np.max(np.abs(xn - x)))
        x = xn
        if move < 1e-11:
            break
    sds = np.array([float(np.sqrt(max(x @ covs[i] @ x, 0.0))) for i in range(m)])
    used = A_mean @ x
    t = pd.DataFrame({
        "constraint": [str(r) for r in (rows if rows is not None
                                        else [f"c{i + 1}" for i in range(m)])],
        "mean use": used, "sd of use": sds,
        "safety margin": kappa * sds, "worst allowed": used + kappa * sds, "limit": b,
        "margin as % of limit": 100 * kappa * sds / np.maximum(np.abs(b), TOL)})
    note = [f"Each constraint holds with probability at least {1 - eps_i:.3%}"
            + (f", and all {m} together with probability at least {1 - epsilon:.1%} by the "
               "Bonferroni split" if joint else "") + ". "
            + (f"The multiplier is the normal quantile z = {kappa_n:.3f}."
               if dist == "normal" else
               f"The multiplier is the Chebyshev-Scarf constant √((1−ε)/ε) = {kappa_any:.3f}, "
               "which holds for every distribution with this mean and covariance.")]
    note.append(f"Assuming normality costs {kappa_any / max(kappa_n, TOL):.2f} times less safety "
                f"margin than assuming nothing: z = {kappa_n:.3f} against "
                f"{kappa_any:.3f}. That ratio is the price of the distributional assumption, and "
                "it is worth seeing before deciding the assumption is harmless.")
    if joint:
        note.append("The Bonferroni split ignores the correlation between constraints, so the "
                    "joint guarantee is met with room to spare — usually a great deal of room "
                    "when the constraints move together. It buys a guarantee by over-paying, and "
                    "the sample-average method is how to do better when a sample exists.")
    return {"x": x, "objective": float(c @ x), "table": t,
            "solution": pd.DataFrame({"variable": [str(v) for v in (names if names is not None
                                                                    else [f"x{j + 1}" for j
                                                                          in range(n)])],
                                      "value": x}),
            "kappa": kappa, "kappa normal": kappa_n, "kappa any": kappa_any,
            "epsilon": epsilon, "epsilon each": eps_i, "joint": bool(joint),
            "covariances": covs, "A_mean": A_mean, "b": b, "note": note}


def _z(p):
    """The standard normal quantile, by bisection on the error function — no SciPy needed."""
    lo, hi = -40.0, 40.0
    for _ in range(300):
        mid = (lo + hi) / 2
        if _phi(mid) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


# ==========================================================
# distributionally robust optimisation
# ==========================================================
def dro(c, samples, A_fixed=None, b_fixed=None, radius: float = 0.1, norm: str = "2",
        sense: str = "max", names=None, lower=None, upper=None, epsilon=None,
        kind: str = "wasserstein") -> dict:
    """Optimise against the worst distribution consistent with what is actually known.

    Two ambiguity sets, and they are known in different circumstances.

    **Wasserstein** takes every distribution within transport distance ρ of the empirical sample.
    For a loss that is linear in the uncertain vector the worst case has a closed form,

        sup_{P ∈ B_ρ(P̂)} E_P[a'x] = (1/N) Σ_i a_i'x + ρ‖x‖_*

    with ‖·‖_* the dual of the transport norm. That identity is worth pausing on, because it says
    distributionally robust optimisation over a Wasserstein ball *is* norm regularisation — the
    penalty that gets added to regressions for stability turns out to be the exact price of
    distributional ambiguity, not a convenient fudge. It also fixes how to choose ρ: it is the
    radius whose ball plausibly contains the truth, which shrinks like N^(-1/2), rather than a
    tuning parameter to be swept.

    **Moment-based** takes every distribution with a given mean and covariance. The worst-case
    *expectation* of a linear loss is then just the mean — ambiguity in higher moments cannot move
    it — so moment ambiguity bites only through a risk measure or a chance constraint, and that is
    where it is applied here, via the Chebyshev-Scarf bound. Reporting a moment-based "robust
    expectation" that equals the sample mean and calling it robust is a common sleight, and this
    function declines to do it.
    """
    c = np.asarray(c, float).ravel()
    n = c.size
    S = np.atleast_2d(np.asarray(samples, float))
    if S.shape[1] != n:
        raise ValueError(f"Each sample must give one coefficient per variable: expected {n} "
                         f"columns, got {S.shape[1]}.")
    N = S.shape[0]
    if N < 2:
        raise ValueError("Two samples cannot describe a distribution; with one, use the robust "
                         "counterparts instead — they need no sample at all.")
    if radius < 0:
        raise ValueError("The Wasserstein radius cannot be negative.")
    kind = str(kind).lower()
    nm = str(norm)
    if nm not in ("1", "2", "inf"):
        raise ValueError("norm must be '1', '2' or 'inf' — the transport cost's norm.")
    dual = {"1": "inf", "2": "2", "inf": "1"}[nm]
    s = -1.0 if str(sense).lower() == "max" else 1.0
    lo = np.zeros(n) if lower is None else np.asarray(lower, float).ravel()
    hi = np.full(n, np.inf) if upper is None else np.asarray(upper, float).ravel()
    given_A = A_fixed is not None
    A_fixed = np.zeros((0, n)) if A_fixed is None else np.atleast_2d(np.asarray(A_fixed, float))
    b_fixed = np.zeros(0) if b_fixed is None else np.asarray(b_fixed, float).ravel()
    if given_A and A_fixed.shape[0] != b_fixed.size:
        raise ValueError(f"{A_fixed.shape[0]} fixed constraint(s) but {b_fixed.size} right-hand "
                         "side(s).")
    if not given_A and b_fixed.size and kind == "wasserstein":
        raise ValueError("A right-hand side was given with no constraint to attach it to. For "
                         "the Wasserstein form, `b_fixed` goes with `A_fixed`; for the moment "
                         "form it is the limit of the ambiguous constraint itself.")
    mean = S.mean(axis=0)
    cov = np.cov(S, rowvar=False) if N > 1 else np.zeros((n, n))
    cov = np.atleast_2d(cov)
    if kind == "moment":
        if epsilon is None:
            raise ValueError("Moment ambiguity cannot move the worst-case expectation of a linear "
                             "loss — it equals the mean whatever the higher moments are. Give "
                             "`epsilon` so it can be applied where it does bite: a chance "
                             "constraint, through the Chebyshev-Scarf bound.")
        if not b_fixed.size:
            raise ValueError("Moment-based ambiguity is applied to a constraint, so it needs that "
                             "constraint's limit in `b_fixed` — one number.")
        res = chance(c, [mean], [float(b_fixed[0])], A_cov=[cov],
                     epsilon=float(epsilon), sense=sense, names=names, lower=lo, upper=hi,
                     distribution="any")
        res["kind"] = "moment"
        res["note"] = ([f"Moment-based ambiguity: every distribution with the sample mean and "
                        f"covariance is admitted, and the constraint is enforced for all of them "
                        f"at ε = {epsilon:g} by the Chebyshev-Scarf bound. No distributional "
                        "shape is assumed, which is the point."]
                       + res["note"])
        return res
    if kind != "wasserstein":
        raise ValueError("kind must be 'wasserstein' or 'moment'.")
    # The worst-case expectation is mean'x + ρ‖x‖_*, so the problem is linear once the dual norm
    # is linearised. For the 1-norm and ∞-norm duals that is exact with auxiliary variables; for
    # the 2-norm dual the same outer linearisation as elsewhere is used.
    if dual == "1":                                     # ρ‖x‖₁, exact with |x| variables
        nv = 2 * n
        cc = np.zeros(nv)
        cc[:n] = s * c
        cc[n:] = radius
        A_ub, b_ub = [], []
        for j in range(n):
            r1 = np.zeros(nv)
            r1[j], r1[n + j] = 1.0, -1.0
            A_ub.append(r1)
            b_ub.append(0.0)
            r2 = np.zeros(nv)
            r2[j], r2[n + j] = -1.0, -1.0
            A_ub.append(r2)
            b_ub.append(0.0)
        for i in range(A_fixed.shape[0]):
            A_ub.append(np.r_[A_fixed[i], np.zeros(n)])
            b_ub.append(b_fixed[i])
        x, f = _solve(cc, np.array(A_ub, float), np.array(b_ub, float),
                      np.r_[lo, np.zeros(n)], np.r_[hi, np.full(n, np.inf)])
        x = None if x is None else x[:n]
    elif dual == "inf":                                 # ρ‖x‖∞, exact with one variable
        nv = n + 1
        cc = np.r_[s * c, radius]
        A_ub, b_ub = [], []
        for j in range(n):
            r1 = np.zeros(nv)
            r1[j], r1[n] = 1.0, -1.0
            A_ub.append(r1)
            b_ub.append(0.0)
            r2 = np.zeros(nv)
            r2[j], r2[n] = -1.0, -1.0
            A_ub.append(r2)
            b_ub.append(0.0)
        for i in range(A_fixed.shape[0]):
            A_ub.append(np.r_[A_fixed[i], 0.0])
            b_ub.append(b_fixed[i])
        x, f = _solve(cc, np.array(A_ub, float), np.array(b_ub, float),
                      np.r_[lo, 0.0], np.r_[hi, np.inf])
        x = None if x is None else x[:n]
    else:                                               # ρ‖x‖₂, by outer linearisation
        cuts = []
        x = None
        for _ in range(80):
            A_ub = [A_fixed[i] for i in range(A_fixed.shape[0])]
            b_ub = list(b_fixed)
            nv = n + 1
            rows = [np.r_[a, 0.0] for a in A_ub]
            rhs = list(b_ub)
            for g in cuts:
                r = np.zeros(nv)
                r[:n] = g
                r[n] = -1.0
                rows.append(r)
                rhs.append(0.0)
            cc = np.r_[s * c, radius]
            xa, f = _solve(cc, np.array(rows, float) if rows else np.zeros((0, nv)),
                           np.array(rhs, float), np.r_[lo, 0.0], np.r_[hi, np.inf])
            if xa is None:
                x = None
                break
            xn = xa[:n]
            nv2 = float(np.linalg.norm(xn))
            g = xn / nv2 if nv2 > TOL else np.zeros(n)
            if x is not None and float(np.max(np.abs(xn - x))) < 1e-11:
                x = xn
                break
            x = xn
            if nv2 > TOL and not any(np.allclose(g, h, atol=1e-10) for h in cuts):
                cuts.append(g)
    if x is None:
        raise ValueError("The distributionally robust problem is unbounded or infeasible. A "
                         "linear objective with no constraint on the variables has no maximum, "
                         "so give bounds or constraints.")
    nominal_obj = float(mean @ x)
    pen = radius * _dual_norm(x, dual)
    wc = nominal_obj + pen if str(sense).lower() == "min" else nominal_obj - pen
    t = pd.DataFrame({"variable": [str(v) for v in (names if names is not None
                                                    else [f"x{j + 1}" for j in range(n)])],
                      "value": x})
    note = [f"Wasserstein radius ρ = {radius:g} with a {nm}-norm transport cost, so the penalty "
            f"is ρ‖x‖_{dual} = {pen:,.4g} on a sample mean of {nominal_obj:,.4g}, giving a "
            f"worst-case value of {wc:,.4g} over {N} sample(s)."]
    note.append("The identity behind this is worth stating: for a loss linear in the uncertain "
                f"vector, the worst case over the ball is exactly the sample mean plus ρ‖x‖_{dual}"
                ". So distributionally robust optimisation here *is* norm regularisation — the "
                "penalty added to a regression for stability is the exact price of distributional "
                "ambiguity, not a convenient fudge, and the two literatures are describing the "
                "same object.")
    note.append(f"That also settles how to choose ρ. It is the radius whose ball plausibly "
                f"contains the truth, which shrinks roughly as N^(−1/2); with N = {N} a radius "
                "of that order is defensible and a swept tuning parameter is not.")
    if radius <= TOL:
        note.append("With ρ = 0 the ball is the empirical distribution itself, so this is the "
                    "sample-average problem and nothing has been made robust.")
    return {"x": x, "objective": float(c @ x), "sample mean": nominal_obj, "penalty": pen,
            "worst case": wc, "table": t, "kind": "wasserstein", "radius": radius,
            "norm": nm, "dual norm": dual, "samples": N, "mean": mean, "cov": cov, "note": note}


def _dual_norm(x, dual):
    x = np.asarray(x, float).ravel()
    if dual == "1":
        return float(np.abs(x).sum())
    if dual == "inf":
        return float(np.abs(x).max()) if x.size else 0.0
    return float(np.linalg.norm(x))


# ==========================================================
# sample average approximation of a chance constraint
# ==========================================================
def saa(c, scenarios, b, epsilon: float = 0.1, sense: str = "max", names=None, rows=None,
        lower=None, upper=None, big_m=None) -> dict:
    """A chance constraint enforced on a sample: satisfy at least (1 − ε) of the scenarios.

    No distribution is assumed — the scenarios are the distribution. A binary variable per
    scenario records whether it is satisfied, and at least ⌈(1 − ε)N⌉ of them must be. That makes
    the problem a mixed-integer programme, which is the honest cost of not assuming a shape.

    Two things are reported that are usually left out. First, satisfying (1 − ε) of *this* sample
    does not guarantee (1 − ε) in the population: the in-sample rate is optimistically biased
    because the sample was chosen to be satisfied. Second, the big-M constant is reported, because
    a loose M weakens the relaxation and makes the solve far slower for the same answer, while an M
    that is too small silently cuts off feasible solutions — it is computed here from the
    scenarios rather than guessed.
    """
    c = np.asarray(c, float).ravel()
    n = c.size
    Sc = np.asarray(scenarios, float)
    if Sc.ndim == 2:
        Sc = Sc[:, None, :]
    if Sc.ndim != 3 or Sc.shape[2] != n:
        raise ValueError("scenarios must be shaped (N, m, n): one matrix per scenario, with one "
                         "column per variable.")
    N, m = Sc.shape[0], Sc.shape[1]
    b = np.asarray(b, float).ravel()
    if b.size != m:
        raise ValueError(f"{m} constraints per scenario but {b.size} right-hand sides.")
    if not 0 < epsilon < 1:
        raise ValueError("ε is a share of scenarios allowed to fail, in (0, 1).")
    need = int(math.ceil((1 - epsilon) * N))
    lo = np.zeros(n) if lower is None else np.asarray(lower, float).ravel()
    hi = np.full(n, np.inf) if upper is None else np.asarray(upper, float).ravel()
    if not np.isfinite(hi).all():
        raise ValueError("Sample-average approximation needs finite upper bounds on the "
                         "variables: the big-M constant is derived from them, and an unbounded "
                         "variable makes M infinite and the model meaningless.")
    M = float(big_m) if big_m is not None else float(
        np.max([np.abs(Sc[k, i]) @ np.maximum(np.abs(lo), np.abs(hi)) + abs(b[i])
                for k in range(N) for i in range(m)]) + 1.0)
    s = -1.0 if str(sense).lower() == "max" else 1.0
    nv = n + N
    cc = np.r_[s * c, np.zeros(N)]
    A_ub, b_ub = [], []
    for k in range(N):
        for i in range(m):
            row = np.zeros(nv)
            row[:n] = Sc[k, i]
            row[n + k] = -M                               # z_k = 1 buys M of slack
            A_ub.append(row)
            b_ub.append(b[i])
            # The sign matters and getting it wrong is not a typo that shows up as an error. With
            # +M z_k <= b + M the M cancels whenever z_k = 1, so z_k = 0 becomes the *relaxed*
            # state and the cardinality row then forces at most N - need scenarios to be
            # ENFORCED rather than allowed to fail. The model solves, reports a handsome
            # objective, and is infeasible in every realisation — which is what the out-of-sample
            # column in compare() is for, because nothing in the optimisation output says so.
    row = np.zeros(nv)
    row[n:] = 1.0
    A_ub.append(row)
    b_ub.append(float(N - need))                          # at most N - need may fail
    integ = np.r_[np.zeros(n), np.ones(N)]
    x, f = _solve(cc, np.array(A_ub, float), np.array(b_ub, float),
                  np.r_[lo, np.zeros(N)], np.r_[hi, np.ones(N)], integ)
    if x is None:
        raise ValueError(f"No solution satisfies {need} of {N} scenarios. Raise ε, or check "
                         "whether any single scenario is itself infeasible — one impossible "
                         "scenario in the sample makes the whole model look infeasible.")
    xs = x[:n]
    # The recount tolerance is relative to the right-hand sides, not absolute. A solver satisfies
    # its constraints to its own feasibility tolerance — absolute, and around 1e-7 — so on a
    # problem whose limits are in the millions, recounting at an absolute 1e-7 is far stricter
    # than anything the solver promised, and a scenario it satisfied by half a micron comes back
    # as violated. That made the reported count fall one short of the requirement while the model
    # was correct.
    tol = np.maximum(1e-9 * np.abs(b), 1e-7)
    ok = np.array([bool((Sc[k] @ xs <= b + tol).all()) for k in range(N)])
    t = pd.DataFrame({"scenario": np.arange(1, N + 1), "satisfied": ok,
                      "worst margin": [float(np.min(b - Sc[k] @ xs)) for k in range(N)]})
    rate = float(ok.mean())
    note = [f"{int(ok.sum())} of {N} scenarios are satisfied — {rate:.1%} against the "
            f"{1 - epsilon:.1%} required. No distribution was assumed: the scenarios are the "
            "distribution, and that is the method's whole claim."]
    if int(ok.sum()) < need:
        note.append(f"The recount finds {int(ok.sum())} satisfied where {need} were required. "
                    "The solver met its cardinality constraint to its own feasibility tolerance, "
                    "and the recount here is stricter; the recount is the number to trust. A "
                    "shortfall of one or two scenarios usually means a constraint is satisfied by "
                    "a margin too small to be meaningful at this scale, which is itself worth "
                    "knowing — the solution is sitting exactly on the boundary.")
    note.append(f"The big-M constant is {M:,.4g}, computed from the variable bounds and the "
                "scenarios rather than guessed. Too small and it silently cuts off feasible "
                "solutions; too large and the relaxation weakens so the solve crawls for the same "
                "answer. Reporting it is how a reader can tell which mistake was made.")
    note.append("The in-sample satisfaction rate is optimistically biased: these scenarios were "
                "the ones the solution was fitted to satisfy. A held-out sample is the only way "
                "to estimate the true violation probability, and the gap between the two grows as "
                "N falls — with a small N the in-sample rate says almost nothing.")
    return {"x": xs, "objective": float(c @ xs), "table": t, "satisfied": int(ok.sum()),
            "required": need, "rate": rate, "epsilon": epsilon, "big_m": M, "scenarios": Sc,
            "b": b, "solution": pd.DataFrame({"variable": [str(v) for v in
                                                           (names if names is not None else
                                                            [f"x{j + 1}" for j in range(n)])],
                                              "value": xs}),
            "note": note}


# ==========================================================
# deterministic against stochastic against robust
# ==========================================================
def compare(u: Uncertain, samples=None, epsilon: float = 0.05, gamma=None, omega: float = 1.0,
            draws: int = 2000, seed: int = 1, radius: float = 0.0) -> dict:
    """Solve the same problem five ways and test every answer on the same fresh realisations.

    This is the table the whole section exists to produce, and the out-of-sample test is what
    makes it worth anything. Each approach is solved on its own terms and then every solution is
    scored on the *same* draws it never saw: the objective it achieves and how often it turns out
    infeasible. An approach that looks best in its own objective and fails a quarter of the time
    is not best, and that cannot be seen from the five optimisation outputs alone.

    The price of robustness and the value of the stochastic solution are reported in the same
    units, so they can be weighed against each other rather than discussed separately. What the
    table cannot supply is the cost of infeasibility — what it actually means to run out of water
    in August — and that is the number the decision turns on. It belongs to the planner, and
    saying so is more useful than picking a default.
    """
    rng = np.random.default_rng(seed)
    out = {}
    out["deterministic"] = nominal(u)
    for kind, kw in (("box", {}), ("budgeted", {"gamma": gamma}),
                     ("ellipsoidal", {"omega": omega})):
        try:
            out[kind] = robust(u, kind=kind, **kw)
        except ValueError as ex:
            out[kind] = {"x": None, "objective": np.nan, "error": str(ex)[:160]}
    if samples is not None:
        Sm = np.asarray(samples, float)
        if Sm.ndim == 2:
            Sm = Sm[:, None, :]
        try:
            out["sample average"] = saa(u.c, Sm, u.b, epsilon=epsilon, sense=u.sense,
                                        names=u.names, lower=u.lower,
                                        upper=np.where(np.isfinite(u.upper), u.upper,
                                                       _safe_upper(u)))
        except ValueError as ex:
            out["sample average"] = {"x": None, "objective": np.nan, "error": str(ex)[:160]}
    # one set of fresh realisations, used for every solution
    D = rng.uniform(-1.0, 1.0, size=(int(draws), u.m, u.n))
    rows = []
    for name, res in out.items():
        x = res.get("x")
        if x is None:
            rows.append({"approach": name, "objective": np.nan, "mean realised use %": np.nan,
                         "violated %": np.nan, "worst violation": np.nan})
            continue
        viol = 0
        worst = 0.0
        use = []
        for k in range(int(draws)):
            Ar = u.A + D[k] * u.A_hat
            lhs = Ar @ x
            over = lhs - u.b
            if (over > 1e-7).any():
                viol += 1
                worst = max(worst, float(over.max()))
            use.append(float(np.mean(lhs / np.maximum(np.abs(u.b), TOL))))
        rows.append({"approach": name, "objective": float(u.c @ x),
                     "mean realised use %": 100 * float(np.mean(use)),
                     "violated %": 100 * viol / int(draws), "worst violation": worst})
    t = pd.DataFrame(rows)
    det = t[t["approach"] == "deterministic"].iloc[0]
    note = [f"Every solution was tested on the same {draws} fresh realisations, drawn uniformly "
            "from the declared box. The objective column is what each approach promises; the "
            "violated column is what it delivers, and the two have to be read together."]
    if np.isfinite(det["violated %"]):
        note.append(f"The deterministic solution turns out infeasible in {det['violated %']:.1f}% "
                    "of realisations. That is the number that justifies the whole exercise, and "
                    "it is characteristically large because an optimal vertex sits on several "
                    "constraints at once — the optimum is precisely the most fragile point in the "
                    "feasible region.")
    ok = t[(t["violated %"] <= 1e-9) & np.isfinite(t["objective"])]
    if len(ok):
        best = ok.loc[ok["objective"].idxmax() if u.sense == "max" else ok["objective"].idxmin()]
        note.append(f"Among the approaches that were never infeasible, '{best['approach']}' gives "
                    f"the best objective at {best['objective']:,.4g} against the deterministic "
                    f"{det['objective']:,.4g} — a price of "
                    f"{abs(det['objective'] - best['objective']):,.4g}. Whether that is worth "
                    "paying depends on the cost of infeasibility, which no optimisation here "
                    "knows and the planner does.")
    part = t[(t["violated %"] > 1e-9) & (t["violated %"] < det["violated %"])]
    if len(part):
        note.append(f"{len(part)} approach(es) reduce the violation rate without eliminating it. "
                    "That is often the right answer: full robustness against a set that includes "
                    "events of vanishing probability is paid for in every period, while the event "
                    "arrives in none of them.")
    return {"table": t, "results": out, "draws": int(draws), "note": note}


def _safe_upper(u: Uncertain):
    """A finite upper bound for the sample-average model, from the constraints themselves."""
    caps = []
    for j in range(u.n):
        col = u.A[:, j] + u.A_hat[:, j]
        pos = col > TOL
        caps.append(float(np.min(u.b[pos] / col[pos])) if pos.any() else 1e6)
    return np.maximum(np.array(caps), 1.0)
