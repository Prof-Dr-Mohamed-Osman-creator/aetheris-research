# ================================================
# Aetheris Research - v2.0.2 nonlinear programming
# ================================================
"""Nonlinear programming: unconstrained search, line search, Lagrange multipliers, KKT, and the
structured families (quadratic, separable, fractional, geometric, convex).

Every iterative method here records its own path — the point, the gradient, the step, the function value —
because the subject is taught on the path and not only on its endpoint: the reason Newton's method is
preferred near the optimum and distrusted far from it, or steepest descent zig-zags on an ill-conditioned
function, is visible in the trace and invisible in the answer. Each result is then checked against
`scipy.optimize`, which is a different algorithm on the same problem; where the two disagree the result
says so rather than reporting the prettier number.

Functions are supplied as text and parsed with `sympy`, so the gradient and the Hessian are exact
derivatives rather than finite differences. That matters for Newton's method, where a finite-difference
Hessian is the usual reason a textbook example fails to reproduce.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import sympy as sp
from scipy import optimize

TOL = 1e-9
GOLD = (np.sqrt(5.0) - 1.0) / 2.0          # 0.6180339887…, the golden ratio's reciprocal


# =====================================================================  functions from text
@dataclass
class Function:
    """A scalar function of several variables, with exact first and second derivatives."""
    text: str
    names: list
    expr: object
    grad_expr: list
    hess_expr: object
    f: object
    g: object
    H: object

    @property
    def n(self) -> int:
        return len(self.names)

    def written(self) -> str:
        return f"f({', '.join(self.names)}) = {sp.sstr(self.expr)}"

    def gradient_written(self) -> pd.DataFrame:
        return pd.DataFrame({"derivative": [f"∂f/∂{v}" for v in self.names],
                             "expression": [sp.sstr(e) for e in self.grad_expr]})

    def hessian_written(self) -> pd.DataFrame:
        H = [[sp.sstr(self.hess_expr[i, j]) for j in range(self.n)] for i in range(self.n)]
        return pd.DataFrame(H, index=self.names, columns=self.names)


_ALLOWED = {"exp": sp.exp, "log": sp.log, "ln": sp.log, "sqrt": sp.sqrt, "sin": sp.sin, "cos": sp.cos,
            "tan": sp.tan, "sinh": sp.sinh, "cosh": sp.cosh, "abs": sp.Abs, "Abs": sp.Abs,
            "pi": sp.pi, "E": sp.E}


def function(text: str, names=None) -> Function:
    """Parse a function of several variables, e.g. '(x1 - 2)**2 + 3*x2**2 - x1*x2'."""
    text = str(text).strip()
    if not text:
        raise ValueError("The function is empty.")
    text = text.replace("^", "**")
    try:
        expr = sp.sympify(text, locals=dict(_ALLOWED))
    except (sp.SympifyError, SyntaxError, TypeError) as ex:
        raise ValueError(f"The function could not be read: {ex}") from ex
    free = sorted(expr.free_symbols, key=lambda s: s.name)
    if names:
        syms = [sp.Symbol(str(v)) for v in names]
        extra = [s.name for s in free if s not in syms]
        if extra:
            raise ValueError(f"The function uses {', '.join(extra)}, which is not among the variables "
                             f"{', '.join(str(v) for v in names)}.")
    else:
        syms = list(free)
    if not syms:
        raise ValueError("The function has no variables in it.")
    nm = [s.name for s in syms]
    grad = [sp.diff(expr, s) for s in syms]
    hess = sp.hessian(expr, syms)
    f = sp.lambdify(syms, expr, "numpy")
    g = sp.lambdify(syms, grad, "numpy")
    H = sp.lambdify(syms, hess, "numpy")
    return Function(text, nm, expr, grad, hess,
                    lambda x, _f=f: float(_f(*np.atleast_1d(np.asarray(x, float)))),
                    lambda x, _g=g: np.asarray(_g(*np.atleast_1d(np.asarray(x, float))), float).ravel(),
                    lambda x, _H=H: np.atleast_2d(np.asarray(_H(*np.atleast_1d(np.asarray(x, float))),
                                                             float)))


# =====================================================================  stationary points, exactly
def stationary_points(fn: Function) -> dict:
    """Solve ∇f = 0 symbolically and classify each solution by the Hessian.

    This is the analytic route the textbook asks for — the necessary condition, then the sufficient one —
    and it is worth doing before any iteration, because it says how many optima there are. An iterative
    method reports the one it happened to reach and says nothing about the others.
    """
    syms = [sp.Symbol(v) for v in fn.names]
    out, note = [], []
    try:
        sols = sp.solve(fn.grad_expr, syms, dict=True)
    except (NotImplementedError, sp.PolynomialError, TypeError, ValueError):
        sols = []
        note.append("The system ∇f = 0 could not be solved in closed form, which is common once the "
                    "function leaves the polynomial world. The iterative methods below do not need it.")
    for s in sols:
        if any(not getattr(v, "is_real", True) for v in s.values()):
            continue
        try:
            x = np.array([float(s[v]) for v in syms], float)
        except (TypeError, KeyError):
            continue            # a free or complex solution: a curve of stationary points, not a point
        H = fn.H(x)
        ev = np.linalg.eigvalsh((H + H.T) / 2)
        if (ev > TOL).all():
            kind = "local minimum"
        elif (ev < -TOL).all():
            kind = "local maximum"
        elif (np.abs(ev) <= TOL).any():
            kind = "inconclusive (a zero eigenvalue)"
        else:
            kind = "saddle point"
        row = {fn.names[i]: x[i] for i in range(fn.n)}
        row["f"] = fn.f(x)
        row["smallest eigenvalue"] = float(ev.min())
        row["largest eigenvalue"] = float(ev.max())
        row["classification"] = kind
        out.append(row)
    t = pd.DataFrame(out)
    if len(t):
        kinds = t["classification"].value_counts().to_dict()
        note.append("The necessary condition ∇f = 0 gives "
                    + ", ".join(f"{v} {k}{'s' if v > 1 else ''}" for k, v in kinds.items())
                    + ". The sufficient condition is the Hessian: positive definite at a point makes it a "
                      "minimum, negative definite a maximum, and indefinite a saddle — a point the "
                      "gradient alone cannot tell apart from an optimum.")
        if (t["classification"] == "saddle point").any():
            note.append("A saddle point satisfies ∇f = 0 exactly, so any method that stops when the "
                        "gradient vanishes can stop there. This is the reason the second-order condition "
                        "is checked and not assumed.")
    return {"table": t, "note": note}


# =====================================================================  line search
def golden_section(f, lo: float, hi: float, tol: float = 1e-6, cap: int = 200) -> dict:
    """Minimise a function of one variable by the golden-section rule, keeping every interval."""
    lo, hi = float(lo), float(hi)
    if hi <= lo:
        raise ValueError("The interval must have hi greater than lo.")
    rows = []
    a, b = lo, hi
    x1 = b - GOLD * (b - a)
    x2 = a + GOLD * (b - a)
    f1, f2 = f(x1), f(x2)
    calls = 2
    for k in range(1, int(cap) + 1):
        rows.append({"iteration": k, "a": a, "b": b, "x1": x1, "x2": x2, "f(x1)": f1, "f(x2)": f2,
                     "width": b - a, "keeps": "left [a, x2]" if f1 < f2 else "right [x1, b]"})
        if b - a <= tol:
            break
        if f1 < f2:
            b, x2, f2 = x2, x1, f1
            x1 = b - GOLD * (b - a)
            f1 = f(x1); calls += 1
        else:
            a, x1, f1 = x1, x2, f2
            x2 = a + GOLD * (b - a)
            f2 = f(x2); calls += 1
    x = (a + b) / 2
    t = pd.DataFrame(rows)
    ratio = float(np.median(t["width"].to_numpy()[1:] / t["width"].to_numpy()[:-1])) if len(t) > 1 else np.nan
    ref = optimize.minimize_scalar(f, bounds=(lo, hi), method="bounded",
                                   options={"xatol": 1e-12})
    return {"x": x, "f": float(f(x)), "iterations": len(t), "evaluations": calls, "table": t,
            "reduction per iteration": ratio, "reference x": float(ref.x), "reference f": float(ref.fun),
            "agrees": bool(abs(x - float(ref.x)) <= max(1e-4, 10 * tol)),
            "note": [f"The interval closes from {hi - lo:,.6g} to {b - a:,.6g} in {len(t)} iterations "
                     f"on {calls} function evaluations.",
                     f"Each iteration keeps {100 * GOLD:.1f}% of the interval, so the width falls by a "
                     f"constant factor of about {ratio:.6f} — the golden section's whole point is that "
                     "one new evaluation per iteration suffices, because the other test point is reused.",
                     "The method assumes the function is unimodal on the interval. On a function with "
                     "two valleys it converges to whichever one the first pair of test points points "
                     "towards, and reports it with the same confidence."]}


def fibonacci_search(f, lo: float, hi: float, n: int = 20) -> dict:
    """Minimise over an interval with a fixed budget of evaluations, the Fibonacci way.

    Golden section is the limit of this as n grows; Fibonacci is the optimal rule when the number of
    evaluations is fixed in advance, which is the case worth distinguishing.
    """
    lo, hi = float(lo), float(hi)
    n = max(int(n), 3)
    fib = [1, 1]
    while len(fib) < n + 1:
        fib.append(fib[-1] + fib[-2])
    rows = []
    a, b = lo, hi
    k = n
    x1 = a + (fib[k - 2] / fib[k]) * (b - a)
    x2 = a + (fib[k - 1] / fib[k]) * (b - a)
    f1, f2 = f(x1), f(x2)
    # n evaluations allow n − 1 interval reductions; stopping a step early leaves the final interval
    # twice as wide as the guarantee (hi − lo)/F_n, which is the usual off-by-one in this method.
    for it in range(1, n):
        rows.append({"iteration": it, "a": a, "b": b, "x1": x1, "x2": x2, "f(x1)": f1, "f(x2)": f2,
                     "width": b - a, "ratio used": fib[k - 2] / fib[k]})
        k -= 1
        if f1 < f2:
            b, x2, f2 = x2, x1, f1
            x1 = a + (fib[max(k - 2, 0)] / max(fib[k], 1)) * (b - a)
            f1 = f(x1)
        else:
            a, x1, f1 = x1, x2, f2
            x2 = a + (fib[max(k - 1, 1)] / max(fib[k], 1)) * (b - a)
            f2 = f(x2)
        if b - a <= 1e-12:
            break
    x = (a + b) / 2
    ref = optimize.minimize_scalar(f, bounds=(lo, hi), method="bounded", options={"xatol": 1e-12})
    return {"x": x, "f": float(f(x)), "table": pd.DataFrame(rows), "final width": b - a,
            "guaranteed width": (hi - lo) / fib[n],
            "reference x": float(ref.x), "reference f": float(ref.fun),
            "note": [f"With {n} evaluations fixed in advance the final interval is {b - a:,.6g} wide, "
                     f"against the guarantee (hi − lo)/F_n = {(hi - lo) / fib[n]:,.6g}.",
                     "Fibonacci search is the best possible rule for a fixed budget of evaluations; "
                     "golden section is its limit as the budget grows and is easier to use because it "
                     "needs no budget decided in advance."]}


def bisection_search(df, lo: float, hi: float, tol: float = 1e-9, cap: int = 200) -> dict:
    """Find a stationary point of one variable by bisecting the derivative."""
    lo, hi = float(lo), float(hi)
    dl, dh = df(lo), df(hi)
    if dl * dh > 0:
        raise ValueError("The derivative has the same sign at both ends, so no stationary point is "
                         "bracketed. Widen the interval or use the golden section instead.")
    rows = []
    for k in range(1, int(cap) + 1):
        mid = (lo + hi) / 2
        dm = df(mid)
        rows.append({"iteration": k, "a": lo, "b": hi, "midpoint": mid, "f'(midpoint)": dm,
                     "width": hi - lo})
        if abs(dm) <= tol or (hi - lo) <= tol:
            break
        if dl * dm < 0:
            hi, dh = mid, dm
        else:
            lo, dl = mid, dm
    return {"x": (lo + hi) / 2, "iterations": len(rows), "table": pd.DataFrame(rows),
            "note": [f"The derivative changes sign inside the interval, and bisection halves it "
                     f"{len(rows)} times to locate the root of f′.",
                     "Bisection on the derivative converges linearly — one bit per iteration — which is "
                     "slower than Newton's quadratic rate but cannot diverge, so it is the safe "
                     "fallback when the second derivative is awkward or the starting point is poor."]}


# =====================================================================  unconstrained descent
@dataclass
class Run:
    """One run of an iterative method, with its whole path."""
    method: str
    x: np.ndarray
    f: float
    gradient_norm: float
    iterations: int
    converged: bool
    path: pd.DataFrame
    note: list = field(default_factory=list)


def _armijo(fn: Function, x, d, g, step: float = 1.0, c: float = 1e-4, rho: float = 0.5,
            cap: int = 60) -> float:
    """Backtracking until the step gives the decrease the gradient promises (the Armijo condition)."""
    f0 = fn.f(x)
    slope = float(g @ d)
    for _ in range(cap):
        if fn.f(x + step * d) <= f0 + c * step * slope:
            return step
        step *= rho
    return step


def descend(fn: Function, start, method: str = "bfgs", tol: float = 1e-8, cap: int = 200,
            step: str = "armijo", fixed_step: float = 0.1) -> Run:
    """Minimise an unconstrained function, recording the path.

    method: 'gradient' (steepest descent), 'newton' (Newton-Raphson), 'bfgs' (quasi-Newton).
    """
    x = np.asarray(start, float).ravel()
    if x.size != fn.n:
        raise ValueError(f"The function has {fn.n} variables but the starting point has {x.size}.")
    method = str(method).lower()
    rows, note = [], []
    B = np.eye(fn.n)                      # the BFGS inverse-Hessian approximation
    converged = False
    warned_H = False
    for k in range(int(cap)):
        g = fn.g(x)
        gn = float(np.linalg.norm(g))
        fx = fn.f(x)
        if method == "gradient":
            d = -g
        elif method == "newton":
            H = fn.H(x)
            H = (H + H.T) / 2
            ev = np.linalg.eigvalsh(H)
            if (ev <= TOL).any():
                # Newton's step is only a descent direction where the Hessian is positive definite. Far
                # from the optimum it often is not, and the raw step then climbs. Shifting the Hessian
                # just enough to make it definite is what a practical implementation does, and saying so
                # is the lesson: the pure textbook step is not safe on its own.
                shift = float(max(0.0, -ev.min()) + 1e-6)
                H = H + shift * np.eye(fn.n)
                if not warned_H:
                    note.append(f"At iteration {k + 1} the Hessian was not positive definite (its "
                                f"smallest eigenvalue was {ev.min():,.6g}), so the pure Newton step "
                                "would not have been a descent direction. It was shifted by "
                                f"{shift:,.6g} to restore descent — which is what a practical "
                                "implementation does and a textbook derivation leaves out.")
                    warned_H = True
            try:
                d = -np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                d = -g
        elif method == "bfgs":
            d = -B @ g
        else:
            raise ValueError("method must be 'gradient', 'newton' or 'bfgs'.")
        if float(g @ d) > 0:
            d = -g
        t = _armijo(fn, x, d, g) if step == "armijo" else float(fixed_step)
        rows.append({"iteration": k, **{fn.names[i]: x[i] for i in range(fn.n)}, "f": fx,
                     "‖∇f‖": gn, "step": t,
                     "direction norm": float(np.linalg.norm(d))})
        if gn <= tol:
            converged = True
            break
        x_new = x + t * d
        if method == "bfgs":
            s = x_new - x
            y = fn.g(x_new) - g
            sy = float(s @ y)
            if sy > 1e-12:
                rho_ = 1.0 / sy
                I = np.eye(fn.n)
                B = (I - rho_ * np.outer(s, y)) @ B @ (I - rho_ * np.outer(y, s)) + rho_ * np.outer(s, s)
        x = x_new
    else:
        g = fn.g(x)
        gn = float(np.linalg.norm(g))
        converged = gn <= tol
    path = pd.DataFrame(rows)
    ref = optimize.minimize(fn.f, np.asarray(start, float), jac=fn.g, method="BFGS",
                            options={"gtol": 1e-10, "maxiter": 2000})
    agree = bool(abs(fn.f(x) - float(ref.fun)) <= 1e-6 * max(1.0, abs(float(ref.fun))))
    names = {"gradient": "steepest descent", "newton": "Newton-Raphson", "bfgs": "BFGS (quasi-Newton)"}
    note.append(f"{names[method]} reached ‖∇f‖ = {gn:,.3e} in {len(path)} iterations, with "
                f"f = {fn.f(x):,.8g}.")
    if not converged:
        note.append(f"The gradient did not fall below the tolerance within {cap} iterations. On a "
                    "well-conditioned problem that points to the step rule; on an ill-conditioned one "
                    "it is the method itself, and steepest descent is the usual culprit.")
    note.append(f"An independent run of scipy's BFGS from the same start gives f = {float(ref.fun):,.8g}, "
                + ("which agrees." if agree else "which does NOT agree — the result here should be "
                   "treated as unconfirmed and the function and starting point checked."))
    if method == "gradient" and len(path) > 3:
        note.append("Steepest descent turns at a right angle at every step, so on a function whose "
                    "contours are elongated it zig-zags across the valley instead of running down it. "
                    "The iteration count in the table is the cost of that, and it is what Newton and "
                    "quasi-Newton methods buy their way out of with curvature information.")
    return Run(names[method], x, fn.f(x), gn, len(path), converged, path, note)


def compare_methods(fn: Function, start, tol: float = 1e-8, cap: int = 500) -> dict:
    """Run all three descent methods from one starting point and lay the costs side by side."""
    runs = {}
    rows = []
    for m in ("gradient", "newton", "bfgs"):
        try:
            r = descend(fn, start, m, tol=tol, cap=cap)
        except (ValueError, np.linalg.LinAlgError) as ex:
            rows.append({"method": m, "iterations": np.nan, "f": np.nan, "‖∇f‖": np.nan,
                         "converged": False, "note": str(ex)})
            continue
        runs[m] = r
        rows.append({"method": r.method, "iterations": r.iterations, "f": r.f,
                     "‖∇f‖": r.gradient_norm, "converged": r.converged, "note": ""})
    t = pd.DataFrame(rows)
    note = []
    done = t[t["converged"]]
    if len(done) > 1:
        spread = done["f"].max() - done["f"].min()
        note.append(f"All the converged methods agree on the optimum to within {spread:,.3e}, which is "
                    "the check that matters: three different algorithms finding the same point is "
                    "evidence the point is real, while one algorithm's confidence is not.")
        fastest = done.loc[done["iterations"].idxmin()]
        slowest = done.loc[done["iterations"].idxmax()]
        if int(slowest["iterations"]) > int(fastest["iterations"]):
            note.append(f"{fastest['method']} needed {int(fastest['iterations'])} iterations against "
                        f"{int(slowest['iterations'])} for {slowest['method']}. The gap is the value of "
                        "curvature information, and it widens as the function becomes more "
                        "ill-conditioned.")
    return {"table": t, "runs": runs, "note": note}


# =====================================================================  Lagrange and KKT
def lagrange(fn: Function, constraints, names=None) -> dict:
    """Solve an equality-constrained problem by Lagrange multipliers, symbolically.

    Each constraint is text for g(x) = 0. The multiplier is reported with its meaning: it is the rate at
    which the optimum would improve if that constraint's right-hand side were relaxed by one unit, which
    is the same shadow price the simplex method reports for a linear programme.
    """
    cons = [str(c).replace("^", "**") for c in constraints if str(c).strip()]
    if not cons:
        raise ValueError("At least one equality constraint is needed.")
    syms = [sp.Symbol(v) for v in fn.names]
    gs = []
    for c in cons:
        if "=" in c and "==" not in c and "<" not in c and ">" not in c:
            lhs, rhs = c.split("=", 1)
            e = sp.sympify(lhs, locals=dict(_ALLOWED)) - sp.sympify(rhs, locals=dict(_ALLOWED))
        else:
            e = sp.sympify(c, locals=dict(_ALLOWED))
        gs.append(sp.expand(e))
    lam = sp.symbols(f"lambda1:{len(gs) + 1}")
    L = fn.expr - sum(l * g for l, g in zip(lam, gs))
    eqs = [sp.diff(L, s) for s in syms] + list(gs)
    unknowns = syms + list(lam)
    try:
        sols = sp.solve(eqs, unknowns, dict=True)
    except (NotImplementedError, TypeError, ValueError) as ex:
        raise ValueError(f"The Lagrange system could not be solved in closed form: {ex}. The KKT page "
                         "solves the same problem numerically.") from ex
    rows = []
    for s in sols:
        try:
            x = np.array([float(s[v]) for v in syms], float)
            ls = [float(s[l]) for l in lam]
        except (TypeError, KeyError):
            continue
        row = {fn.names[i]: x[i] for i in range(fn.n)}
        row["f"] = fn.f(x)
        for j, v in enumerate(ls):
            row[f"λ{j + 1}"] = v
        rows.append(row)
    t = pd.DataFrame(rows)
    note = ["The stationary points of the Lagrangian L = f − Σ λᵢ·gᵢ are the candidates: the first "
            "n equations are ∂L/∂xⱼ = 0 and the last m are the constraints themselves, so the system is "
            "square and solves for the point and the multipliers together."]
    if len(t):
        lam_cols = [c for c in t.columns if c.startswith("λ")]
        for j, c in enumerate(lam_cols):
            v = float(t[c].iloc[0])
            note.append(f"The multiplier {c} = {v:,.6g} is the rate at which the optimum changes per "
                        f"unit relaxation of constraint {j + 1}. A multiplier of zero would mean the "
                        "constraint is not binding at the optimum; a large one means it is where the "
                        "money is.")
    note.append("Lagrange conditions are necessary, not sufficient: each row is a candidate, and which "
                "is the maximum, the minimum or neither is settled by the bordered Hessian or by "
                "comparing the values in the f column.")
    if len(t) > 1:
        note.append(f"There are {len(t)} candidate points here, which is exactly why the condition is "
                    "called necessary.")
    return {"table": t, "lagrangian": sp.sstr(sp.expand(L)), "constraints": [sp.sstr(g) for g in gs],
            "note": note}


def kkt(fn: Function, inequalities=None, equalities=None, start=None, bounds=None) -> dict:
    """Solve an inequality-constrained problem numerically and check the KKT conditions at the answer.

    Inequalities are text for g(x) ≤ 0. The point of the page is the check, not the solve: a solver
    returns a point, and the KKT conditions are what certify it — stationarity, feasibility, sign of the
    multipliers, and complementary slackness, which is the condition that says a constraint either binds
    or has a zero multiplier and never both.
    """
    ineq = [str(c).replace("^", "**") for c in (inequalities or []) if str(c).strip()]
    eq = [str(c).replace("^", "**") for c in (equalities or []) if str(c).strip()]
    syms = [sp.Symbol(v) for v in fn.names]

    def build(txt):
        if "<=" in txt:
            lhs, rhs = txt.split("<=", 1)
            return sp.sympify(lhs, locals=dict(_ALLOWED)) - sp.sympify(rhs, locals=dict(_ALLOWED))
        if ">=" in txt:
            lhs, rhs = txt.split(">=", 1)
            return sp.sympify(rhs, locals=dict(_ALLOWED)) - sp.sympify(lhs, locals=dict(_ALLOWED))
        if "=" in txt and "==" not in txt:
            lhs, rhs = txt.split("=", 1)
            return sp.sympify(lhs, locals=dict(_ALLOWED)) - sp.sympify(rhs, locals=dict(_ALLOWED))
        return sp.sympify(txt, locals=dict(_ALLOWED))

    g_exprs = [sp.expand(build(c)) for c in ineq]
    h_exprs = [sp.expand(build(c)) for c in eq]
    g_fun = [sp.lambdify(syms, e, "numpy") for e in g_exprs]
    h_fun = [sp.lambdify(syms, e, "numpy") for e in h_exprs]
    g_jac = [sp.lambdify(syms, [sp.diff(e, s) for s in syms], "numpy") for e in g_exprs]
    h_jac = [sp.lambdify(syms, [sp.diff(e, s) for s in syms], "numpy") for e in h_exprs]
    x0 = np.asarray(start if start is not None else np.ones(fn.n), float).ravel()
    cons = []
    for f_, j_ in zip(g_fun, g_jac):
        cons.append({"type": "ineq",
                     "fun": (lambda x, _f=f_: -float(_f(*np.atleast_1d(x)))),
                     "jac": (lambda x, _j=j_: -np.asarray(_j(*np.atleast_1d(x)), float).ravel())})
    for f_, j_ in zip(h_fun, h_jac):
        cons.append({"type": "eq",
                     "fun": (lambda x, _f=f_: float(_f(*np.atleast_1d(x)))),
                     "jac": (lambda x, _j=j_: np.asarray(_j(*np.atleast_1d(x)), float).ravel())})
    r = optimize.minimize(fn.f, x0, jac=fn.g, constraints=cons, bounds=bounds, method="SLSQP",
                          options={"maxiter": 800, "ftol": 1e-12})
    x = np.asarray(r.x, float)
    gv = np.array([float(f_(*np.atleast_1d(x))) for f_ in g_fun]) if g_fun else np.zeros(0)
    hv = np.array([float(f_(*np.atleast_1d(x))) for f_ in h_fun]) if h_fun else np.zeros(0)
    # Recover the multipliers by least squares on the stationarity condition ∇f + Σ μ∇g + Σ ν∇h = 0,
    # taking only the active inequalities. Reading them off the solver's internals is version-dependent;
    # this way the numbers come from the condition they are supposed to satisfy.
    active = np.abs(gv) <= 1e-6 if gv.size else np.zeros(0, bool)
    cols, labels = [], []
    for i in np.flatnonzero(active):
        cols.append(np.asarray(g_jac[i](*np.atleast_1d(x)), float).ravel())
        labels.append(f"μ{i + 1}")
    for i in range(len(h_fun)):
        cols.append(np.asarray(h_jac[i](*np.atleast_1d(x)), float).ravel())
        labels.append(f"ν{i + 1}")
    mult = {}
    resid = float(np.linalg.norm(fn.g(x)))
    if cols:
        M = np.column_stack(cols)
        sol, *_ = np.linalg.lstsq(M, -fn.g(x), rcond=None)
        resid = float(np.linalg.norm(M @ sol + fn.g(x)))
        mult = dict(zip(labels, [float(v) for v in sol]))
    rows = []
    for i in range(len(g_fun)):
        mu = mult.get(f"μ{i + 1}", 0.0)
        rows.append({"constraint": ineq[i], "type": "≤", "g(x*)": gv[i],
                     "status": "binding" if active[i] else "slack",
                     "multiplier": mu, "slackness μ·g": mu * gv[i]})
    for i in range(len(h_fun)):
        rows.append({"constraint": eq[i], "type": "=", "g(x*)": hv[i], "status": "binding",
                     "multiplier": mult.get(f"ν{i + 1}", np.nan), "slackness μ·g": np.nan})
    t = pd.DataFrame(rows)
    checks = []
    checks.append({"condition": "stationarity: ∇f + Σ μ∇g + Σ ν∇h = 0",
                   "residual": resid, "satisfied": bool(resid <= 1e-5)})
    feas = float(max([0.0] + [max(0.0, v) for v in gv] + [abs(v) for v in hv]))
    checks.append({"condition": "primal feasibility: g(x) ≤ 0, h(x) = 0", "residual": feas,
                   "satisfied": bool(feas <= 1e-7)})
    worst_mu = min([0.0] + [mult.get(f"μ{i + 1}", 0.0) for i in range(len(g_fun))])
    checks.append({"condition": "dual feasibility: μ ≥ 0", "residual": -min(0.0, worst_mu),
                   "satisfied": bool(worst_mu >= -1e-7)})
    comp = float(np.max(np.abs(t["slackness μ·g"].to_numpy(float))) if len(g_fun) else 0.0)
    checks.append({"condition": "complementary slackness: μᵢ·gᵢ(x) = 0", "residual": comp,
                   "satisfied": bool(comp <= 1e-6)})
    ck = pd.DataFrame(checks)
    note = [f"The solver reports x* = ({', '.join(f'{v:,.6g}' for v in x)}) with f = {fn.f(x):,.8g}."]
    if bool(ck["satisfied"].all()):
        note.append("All four KKT conditions hold at that point, so it is a legitimate candidate. For a "
                    "convex problem that makes it the global optimum; for a non-convex one it certifies "
                    "a local optimum and says nothing about any other.")
    else:
        bad = ck.loc[~ck["satisfied"], "condition"].tolist()
        note.append("The point does NOT satisfy " + "; ".join(bad) + ". It should not be reported as an "
                    "optimum: either the solver stopped early, or the problem is infeasible, or a "
                    "constraint is written the wrong way round.")
    binding = t.loc[t["status"] == "binding", "constraint"].tolist()
    if binding:
        note.append("Binding at the optimum: " + "; ".join(binding) + ". Complementary slackness is the "
                    "condition doing the work here — a slack constraint must carry a zero multiplier, "
                    "which is why relaxing it would buy nothing.")
    slack = t.loc[t["status"] == "slack", "constraint"].tolist()
    if slack:
        note.append("Slack at the optimum, with a zero multiplier: " + "; ".join(slack) + ". These could "
                    "be removed from the problem without changing the answer — though not before "
                    "solving it, since which constraints bind is not known in advance.")
    return {"x": x, "f": fn.f(x), "table": t, "checks": ck, "multipliers": mult,
            "success": bool(r.success), "solver message": str(r.message), "note": note}


# =====================================================================  quadratic programming
def quadratic(Q, c, A=None, b=None, Aeq=None, beq=None, lower=None, upper=None, names=None,
              sense: str = "min") -> dict:
    """Minimise ½xᵀQx + cᵀx subject to Ax ≤ b, Aeqx = beq and bounds.

    The quadratic programme is the one nonlinear family with a clean theory: convex when Q is positive
    semi-definite, and then the KKT conditions are sufficient and the optimum is global. So the first
    thing reported is the definiteness of Q, because everything else depends on it.
    """
    Q = np.atleast_2d(np.array(Q, float))        # a copy: pandas 3 hands out read-only views
    Q = (Q + Q.T) / 2
    c = np.array(c, float).ravel()
    n = c.size
    if Q.shape != (n, n):
        raise ValueError(f"Q must be {n}×{n} to match the {n} objective coefficients.")
    nm = list(names) if names else [f"x{i + 1}" for i in range(n)]
    s = 1.0 if str(sense).lower().startswith("min") else -1.0
    Qe, ce = s * Q, s * c
    ev = np.linalg.eigvalsh(Qe)
    if (ev >= -1e-10).all():
        kind = "convex (Q is positive semi-definite)"
    elif (ev <= 1e-10).all():
        kind = "concave (Q is negative semi-definite)"
    else:
        kind = "neither convex nor concave (Q is indefinite)"
    cons = []
    if A is not None and len(np.atleast_2d(A)):
        A = np.atleast_2d(np.asarray(A, float)); b = np.asarray(b, float).ravel()
        cons.append(optimize.LinearConstraint(A, -np.inf, b))
    if Aeq is not None and len(np.atleast_2d(Aeq)):
        Aeq = np.atleast_2d(np.asarray(Aeq, float)); beq = np.asarray(beq, float).ravel()
        cons.append(optimize.LinearConstraint(Aeq, beq, beq))
    lo = np.zeros(n) if lower is None else np.asarray(lower, float).ravel()
    up = np.full(n, np.inf) if upper is None else np.asarray(upper, float).ravel()
    bnd = optimize.Bounds(lo, up)

    def obj(x):
        return 0.5 * float(x @ Qe @ x) + float(ce @ x)

    def jac(x):
        return Qe @ x + ce
    x0 = np.clip(np.ones(n), lo, np.where(np.isfinite(up), up, 1.0))
    best = None
    for guess in (x0, np.clip(np.zeros(n), lo, up), np.clip(lo + 1.0, lo, up)):
        r = optimize.minimize(obj, guess, jac=jac, bounds=bnd, constraints=cons, method="SLSQP",
                              options={"maxiter": 1000, "ftol": 1e-14})
        if np.all(np.isfinite(r.x)) and (best is None or r.fun < best.fun):
            best = r
    x = np.asarray(best.x, float)
    val = s * obj(x)
    t = pd.DataFrame({"variable": nm, "value": x, "gradient of the objective": Qe @ x + ce})
    note = [f"The objective is {kind}."]
    if kind.startswith("convex") and str(sense).lower().startswith("min"):
        note.append("Because the problem is convex, the point found is the global optimum and any other "
                    "starting point would reach the same value. That guarantee is what separates "
                    "quadratic programming from nonlinear programming in general.")
    elif kind.startswith("neither"):
        note.append("With Q indefinite the problem can have several local optima, and the point reported "
                    "is whichever one this start reached. It should be described as a local optimum, and "
                    "several starting points are worth trying before any of it is believed.")
    note.append(f"The optimum is {val:,.8g} at ({', '.join(f'{v:,.6g}' for v in x)}).")
    return {"x": x, "value": float(val), "table": t, "curvature": kind,
            "eigenvalues": pd.Series(ev, index=[f"λ{i + 1}" for i in range(n)]),
            "success": bool(best.success), "note": note}


# =====================================================================  structured families
def separable(pieces, limit: float, names=None, grid: int = 400, sense: str = "max") -> dict:
    """Maximise Σ fᵢ(xᵢ) subject to Σ xᵢ ≤ limit, by piecewise linearisation and by exact search.

    A separable objective is the case where a nonlinear problem can be turned into a linear one: each
    curve is approximated by line segments and the result is an LP. The page solves it both ways so the
    approximation error is a number on the screen rather than an assumption.
    """
    from scipy.optimize import linprog
    fns = [sp.lambdify(sp.Symbol("x"), sp.sympify(str(p).replace("^", "**"), locals=dict(_ALLOWED)),
                       "numpy") for p in pieces]
    k = len(fns)
    nm = list(names) if names else [f"x{i + 1}" for i in range(k)]
    limit = float(limit)
    s = 1.0 if str(sense).lower().startswith("max") else -1.0
    # exact: a small nonlinear solve
    def total(x):
        return -s * sum(float(f(xi)) for f, xi in zip(fns, x))
    r = optimize.minimize(total, np.full(k, limit / k), bounds=[(0, limit)] * k,
                          constraints=[{"type": "ineq", "fun": lambda x: limit - x.sum()}],
                          method="SLSQP", options={"maxiter": 600, "ftol": 1e-12})
    x_exact = np.asarray(r.x, float)
    # piecewise linear: one lambda variable per breakpoint of each curve
    bp = np.linspace(0.0, limit, int(grid) + 1)
    cols, blocks = [], []
    for f in fns:
        vals = np.array([float(f(v)) for v in bp], float)
        cols.append(vals)
        blocks.append(bp.copy())
    nvar = k * len(bp)
    c_lp = -s * np.concatenate(cols)
    A_ub = np.zeros((1, nvar))
    for i in range(k):
        A_ub[0, i * len(bp):(i + 1) * len(bp)] = blocks[i]
    A_eq = np.zeros((k, nvar))
    for i in range(k):
        A_eq[i, i * len(bp):(i + 1) * len(bp)] = 1.0
    lp = linprog(c_lp, A_ub=A_ub, b_ub=[limit], A_eq=A_eq, b_eq=np.ones(k), bounds=(0, 1),
                 method="highs")
    x_lin = np.array([float(blocks[i] @ lp.x[i * len(bp):(i + 1) * len(bp)]) for i in range(k)]) \
        if lp.success else np.full(k, np.nan)
    v_exact = s * -total(x_exact)
    v_lin = float(-s * lp.fun) if lp.success else np.nan
    gap = abs(v_exact - v_lin)
    t = pd.DataFrame({"activity": nm, "exact solution": x_exact, "piecewise-linear solution": x_lin,
                      "marginal return at the exact point":
                          [float((fns[i](min(x_exact[i] + 1e-6, limit)) - fns[i](x_exact[i])) / 1e-6)
                           for i in range(k)]})
    note = [f"The exact nonlinear solve gives {v_exact:,.8g} and the piecewise-linear programme with "
            f"{grid} segments gives {v_lin:,.8g} — a gap of {gap:,.3e}.",
            "Separable programming is the bridge from nonlinear to linear: with the objective a sum of "
            "one-variable curves, each curve becomes a set of line segments and the whole problem becomes "
            "an LP that any simplex code solves. The price is the approximation, and the gap above is it.",
            "The marginal returns at the optimum should be equal across activities wherever the resource "
            "is shared — that equality is the economic content of the solution, and an activity whose "
            "marginal return is below the others at a positive level is a sign the solve stopped early."]
    if gap > 1e-3 * max(1.0, abs(v_exact)):
        note.append("The gap is large enough to matter here, which means more segments are needed before "
                    "the linear version can stand in for the real problem.")
    return {"table": t, "exact value": float(v_exact), "piecewise value": v_lin, "gap": float(gap),
            "x": x_exact, "note": note}


def fractional(num_c, den_c, A, b, rel=None, names=None, num_k: float = 0.0,
               den_k: float = 0.0) -> dict:
    """Maximise (cᵀx + α)/(dᵀx + β) over a polyhedron, by the Charnes-Cooper transformation.

    A ratio objective — cost per unit, yield per cubic metre of water, return per unit of risk — is not
    linear, but Charnes and Cooper showed that with t = 1/(dᵀx + β) and y = tx the problem becomes an
    ordinary LP. The page solves the transformed LP and then checks the ratio directly, because the
    transformation is where the mistakes happen.
    """
    from scipy.optimize import linprog
    c = np.array(num_c, float).ravel()
    d = np.array(den_c, float).ravel()
    A = np.atleast_2d(np.array(A, float))
    b = np.array(b, float).ravel()
    n = c.size
    nm = list(names) if names else [f"x{i + 1}" for i in range(n)]
    rel = list(rel) if rel else ["<="] * A.shape[0]
    # variables: y (n of them) then t
    c_lp = -np.concatenate([c, [num_k]])
    ub_rows, ub_b, eq_rows, eq_b = [], [], [], []
    for i, r in enumerate(rel):
        row = np.concatenate([A[i], [-b[i]]])
        if r == "<=":
            ub_rows.append(row); ub_b.append(0.0)
        elif r == ">=":
            ub_rows.append(-row); ub_b.append(0.0)
        else:
            eq_rows.append(row); eq_b.append(0.0)
    eq_rows.append(np.concatenate([d, [den_k]])); eq_b.append(1.0)     # dᵀy + βt = 1
    lp = linprog(c_lp, A_ub=np.array(ub_rows) if ub_rows else None,
                 b_ub=np.array(ub_b) if ub_b else None,
                 A_eq=np.array(eq_rows), b_eq=np.array(eq_b), bounds=[(0, None)] * (n + 1),
                 method="highs")
    if not lp.success:
        raise ValueError(f"The transformed linear programme has no solution: {lp.message}")
    t_val = float(lp.x[-1])
    if t_val <= 1e-12:
        raise ValueError("The transformation gives t = 0, which means the denominator can grow without "
                         "limit on the feasible region. The ratio has no maximum there.")
    x = np.asarray(lp.x[:-1], float) / t_val
    num = float(c @ x + num_k)
    den = float(d @ x + den_k)
    ratio = num / den
    direct = -float(lp.fun)
    tbl = pd.DataFrame({"variable": nm, "y (transformed)": lp.x[:-1], "x = y / t": x})
    return {"x": x, "ratio": ratio, "numerator": num, "denominator": den, "t": t_val, "table": tbl,
            "objective of the transformed LP": direct,
            "agrees": bool(abs(ratio - direct) <= 1e-7 * max(1.0, abs(ratio))),
            "note": [f"The best ratio is {ratio:,.8g} = {num:,.6g} / {den:,.6g}.",
                     f"The transformed LP reports {direct:,.8g} for the same point, which is the check "
                     "that the substitution was done correctly: the two must agree exactly, since they "
                     "are the same number written two ways.",
                     "The transformation requires the denominator to keep one sign on the whole feasible "
                     "region. Where it can cross zero the ratio is unbounded near that crossing and no "
                     "transformation can rescue it — which is the case worth checking before the solve, "
                     "not after."]}


def geometric(terms, names=None) -> dict:
    """Minimise a positive polynomial Σ cᵢ ∏ xⱼ^aᵢⱼ with all cᵢ > 0, by the convex (log) transformation.

    Under x = e^z any such posynomial becomes convex in z, so a problem that looks hopeless — products of
    powers, fractional exponents — is solved to a global optimum. Design problems of the
    'minimise material for a given volume' kind are the classic case.
    """
    rows = list(terms)
    if not rows:
        raise ValueError("At least one term is needed.")
    coef = np.array([float(r[0]) for r in rows], float)
    expo = np.atleast_2d(np.array([np.asarray(r[1], float).ravel() for r in rows], float))
    if (coef <= 0).any():
        raise ValueError("Every coefficient must be positive: a posynomial with a negative term is a "
                         "signomial, which the log transformation does not make convex.")
    n = expo.shape[1]
    nm = list(names) if names else [f"x{i + 1}" for i in range(n)]

    def obj(z):
        return float(coef @ np.exp(expo @ z))

    def jac(z):
        w = coef * np.exp(expo @ z)
        return expo.T @ w
    best = None
    for guess in (np.zeros(n), np.full(n, 0.5), np.full(n, -0.5)):
        r = optimize.minimize(obj, guess, jac=jac, method="L-BFGS-B",
                              options={"maxiter": 2000, "ftol": 1e-16, "gtol": 1e-12})
        if np.all(np.isfinite(r.x)) and (best is None or r.fun < best.fun):
            best = r
    z = np.asarray(best.x, float)
    x = np.exp(z)
    w = coef * np.exp(expo @ z)
    share = w / w.sum()
    t = pd.DataFrame({"term": [f"term {i + 1}" for i in range(len(coef))], "coefficient": coef,
                      "value at the optimum": w, "share of the total": share})
    note = [f"The optimum is {float(best.fun):,.8g} at ({', '.join(f'{nm[i]} = {x[i]:,.6g}' for i in range(n))}).",
            "Substituting x = e^z turns the posynomial into a sum of exponentials of linear functions, "
            "which is convex, so the optimum found is global. This is the reason geometric programming is "
            "worth recognising: the transformed problem has the guarantee the original lacks.",
            "The shares in the last column are the dual variables of the geometric programme. At the "
            "optimum each term contributes a fixed share of the total cost, and those shares — not the "
            "variables — are what the classical solution method solves for."]
    if n > 1 and len(coef) == n + 1:
        note.append("With one more term than variables the degree of difficulty is zero, which is the "
                    "case where the shares follow from the exponents alone by linear algebra and no "
                    "iteration is needed at all.")
    return {"x": x, "z": z, "value": float(best.fun), "table": t, "shares": share,
            "degree of difficulty": int(len(coef) - n - 1), "note": note}


def convexity(fn: Function, points=None, span: float = 3.0, grid: int = 9) -> dict:
    """Test whether a function is convex over a region by sampling the Hessian.

    Convexity is the property that decides whether a local optimum can be trusted as global, and it is
    not something to assume from the shape of a formula. Sampling the Hessian's eigenvalues over a grid
    is an honest answer: it can show a function is *not* convex, which is the useful direction, and it can
    only support convexity over the region actually sampled.
    """
    n = fn.n
    if points is None:
        axes = [np.linspace(-span, span, int(grid)) for _ in range(n)]
        mesh = np.meshgrid(*axes, indexing="ij")
        pts = np.column_stack([m.ravel() for m in mesh])
    else:
        pts = np.atleast_2d(np.asarray(points, float))
    lo, hi, bad = [], [], 0
    for p in pts:
        try:
            H = fn.H(p)
        except (ValueError, FloatingPointError, ZeroDivisionError):
            continue
        H = (H + H.T) / 2
        if not np.all(np.isfinite(H)):
            continue
        ev = np.linalg.eigvalsh(H)
        lo.append(float(ev.min())); hi.append(float(ev.max()))
        if ev.min() < -1e-8:
            bad += 1
    if not lo:
        raise ValueError("The Hessian could not be evaluated anywhere in the region.")
    lo_arr = np.asarray(lo)
    verdict = ("convex over the sampled region" if bad == 0 and lo_arr.min() >= -1e-8 else
               "not convex: the Hessian has a negative eigenvalue somewhere in the region")
    strictly = bool(lo_arr.min() > 1e-8)
    return {"verdict": verdict, "strictly convex": strictly,
            "points sampled": int(len(lo)), "points with a negative eigenvalue": int(bad),
            "smallest eigenvalue seen": float(lo_arr.min()),
            "largest eigenvalue seen": float(np.max(hi)),
            "table": pd.DataFrame({"statistic": ["smallest eigenvalue", "largest eigenvalue",
                                                 "points sampled", "points failing the test"],
                                   "value": [float(lo_arr.min()), float(np.max(hi)), len(lo), bad]}),
            "note": [f"Over {len(lo)} sampled points the Hessian's smallest eigenvalue ranges down to "
                     f"{lo_arr.min():,.6g}: the function is {verdict}.",
                     ("Because the function is convex here, a local minimum in this region is the global "
                      "minimum and any descent method that converges has found it."
                      if bad == 0 else
                      f"{bad} of the sampled points have a negative eigenvalue, so a local minimum in "
                      "this region cannot be assumed global. Several starting points are the minimum "
                      "precaution, and the answer should be reported as local."),
                     "Sampling can refute convexity but cannot prove it: the test covers the points "
                     "visited and nothing between them. A proof needs the algebra, which is why the "
                     "Hessian is also reported symbolically."]}
