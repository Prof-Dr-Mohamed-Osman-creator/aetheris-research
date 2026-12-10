# ==========================================
# Aetheris Research - v2.0.7 fuzzy mathematical programming
# ==========================================
"""Fuzzy linear programming: constraints that bend, coefficients that are not numbers.

A constraint written as "water use ≤ 55.5" is almost never what anybody means. What is meant is
that 55.5 is comfortable, 60 is tolerable with complaint, and 70 is out of the question — a band
rather than a cliff edge. A crisp linear programme cannot express that, and the usual response is
to pick a number and add a safety margin by hand, which hides the judgement in a constant where
nobody can argue with it.

Fuzzy programming puts the judgement in the model instead. Two distinct things are offered here
and they are often confused:

* **Soft constraints** (Zimmermann). The right-hand side becomes a band with a stated tolerance,
  the objective likewise, and the programme maximises the satisfaction of the *least* satisfied
  of them. The result is a single linear programme, and what comes back is a solution plus λ — the
  degree to which everything is satisfied at once — which is a more informative thing to show a
  committee than a number of tonnes.
* **Fuzzy coefficients**. The numbers in the matrix are triangular fuzzy numbers rather than
  bands on the right-hand side. These are handled by α-cuts: at each level of confidence α the
  fuzzy numbers collapse to intervals, and the problem becomes an interval programme with a best
  and a worst case. The band between them narrows to the crisp problem at α = 1, and that
  degeneration is the check that the implementation is right.

A word on what fuzzy programming is not. It is not probability, and the membership function is
not a density: λ = 0.8 does not mean an 80% chance of anything. It is a stated degree of
acceptability, and its only justification is that somebody who knows the system wrote it down and
will defend it. That makes it weaker than a probability where one can be estimated and stronger
where one cannot — which is the common case for a constraint that reflects an institutional limit
rather than a physical one.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linprog

TOL = 1e-9


# ==========================================================
# Zimmermann's fuzzy linear programme
# ==========================================================
def soft(c, A, b, tolerances, sense: str = "max", names=None, rows=None, lower=None,
         upper=None, objective_tolerance=None, rel=None) -> dict:
    """Maximise the least satisfied of a fuzzy objective and a set of soft constraints.

    Each constraint i gets a tolerance p_i: it is fully satisfied at b_i, not at all satisfied at
    b_i + p_i, and linear in between, so its membership is

        μ_i(x) = 1 - (A_i x - b_i) / p_i,  clipped to [0, 1].

    The objective is fuzzified the same way, between the value it reaches when every constraint is
    pushed to its tolerance (the optimistic z_u) and the value it reaches when none is (the
    pessimistic z_l) — both obtained by solving the crisp problem twice, so the band is derived
    rather than asserted. Maximising λ subject to λ ≤ μ_i for all i and λ ≤ μ_objective is then an
    ordinary linear programme, which is the practical appeal of the method.

    λ is the number to report. λ near 1 means the tolerances were generous enough that everything
    can be satisfied at once; λ near 0 means the problem is barely feasible even with the bands,
    and the tolerances are doing all the work. λ exactly at 0 or 1 usually means a tolerance was
    chosen without thinking about it.
    """
    c = np.asarray(c, float).ravel()
    n = c.size
    A = np.atleast_2d(np.asarray(A, float))
    b = np.asarray(b, float).ravel()
    m = A.shape[0]
    if A.shape[1] != n:
        raise ValueError(f"{n} variables in the objective but {A.shape[1]} columns in the matrix.")
    if b.size != m:
        raise ValueError(f"{m} constraints but {b.size} right-hand sides.")
    p = np.asarray(tolerances, float).ravel()
    if (p < 0).any():
        raise ValueError("A tolerance is how far the constraint may be stretched, so it cannot be "
                         "negative. Zero makes that constraint crisp, which is allowed.")
    if p.size == 1:
        # float() on a one-element array is an error in current numpy, so index it. A single
        # tolerance given for several constraints is read as the same tolerance for each.
        p = np.full(m, float(p[0]))
    if p.size != m:
        raise ValueError(f"{m} constraints but {p.size} tolerances.")
    sense = str(sense).lower()
    if sense not in ("max", "min"):
        raise ValueError("sense must be 'max' or 'min'.")
    relations = ["<="] * m if rel is None else [str(r) for r in rel]
    if len(relations) != m:
        raise ValueError("One relation per constraint.")
    for r in relations:
        if r not in ("<=", ">="):
            raise ValueError("A fuzzy constraint is '<=' or '>='; an equality has no slack to "
                             "soften, so make it two inequalities if that is what you mean.")
    # orient every row as <=, carrying the tolerance with it
    Ao = np.array([(-A[i] if relations[i] == ">=" else A[i]) for i in range(m)], float)
    bo = np.array([(-b[i] if relations[i] == ">=" else b[i]) for i in range(m)], float)
    lo = np.zeros(n) if lower is None else np.asarray(lower, float).ravel()
    hi = np.full(n, np.inf) if upper is None else np.asarray(upper, float).ravel()
    s = -1.0 if sense == "max" else 1.0
    # the two crisp solves that define the objective's band
    tight = linprog(s * c, A_ub=Ao, b_ub=bo, bounds=list(zip(lo, hi)))
    loose = linprog(s * c, A_ub=Ao, b_ub=bo + p, bounds=list(zip(lo, hi)))
    if not tight.success and not loose.success:
        raise ValueError("The problem is infeasible even with every constraint stretched to its "
                         "tolerance, so no degree of satisfaction is achievable. The tolerances "
                         "are not the issue — the constraints are.")
    if not tight.success:
        raise ValueError("The problem is infeasible at the stated right-hand sides, so the "
                         "pessimistic end of the objective's band does not exist. Stretch the "
                         "right-hand sides until it does, and state that you have.")
    z_l = float(s * tight.fun)
    z_u = float(s * loose.fun) if loose.success else z_l
    spread = abs(z_u - z_l)
    obj_tol = float(objective_tolerance) if objective_tolerance is not None else spread
    # variables [x, λ]; λ ≤ μ_i for every soft row and λ ≤ μ_objective
    A_ub, b_ub = [], []
    for i in range(m):
        row = np.zeros(n + 1)
        row[:n] = Ao[i]
        row[n] = p[i]                      # A_i x + p_i λ ≤ b_i + p_i
        A_ub.append(row)
        b_ub.append(bo[i] + p[i])
    if obj_tol > TOL:
        row = np.zeros(n + 1)
        row[:n] = s * c                    # for max: -c'x + (z_u - z_l) λ ≤ -z_l
        row[n] = obj_tol
        A_ub.append(row)
        b_ub.append(s * (z_u if sense == "min" else z_l) * 1.0 if False else
                    (-z_l if sense == "max" else z_l))
    cc = np.zeros(n + 1)
    cc[n] = -1.0                           # maximise λ
    Aub = np.array(A_ub, float)
    bub = np.array(b_ub, float)
    res = linprog(cc, A_ub=Aub, b_ub=bub, bounds=list(zip(np.r_[lo, 0.0], np.r_[hi, 1.0])))
    if not res.success:
        raise ValueError("The fuzzy programme itself is infeasible, which should not happen once "
                         "the crisp problem is feasible — check the tolerances for a negative or "
                         "absurdly small value.")
    lam = float(res.x[n])
    # Phase two. Maximising λ alone can leave the objective undetermined: several solutions reach
    # the same λ and Zimmermann's single programme returns whichever vertex the solver lands on.
    # In the degenerate case where every tolerance is zero the objective band collapses, its
    # membership row disappears, and the programme then only asks for feasibility — it returned an
    # arbitrary feasible point instead of the crisp optimum. So λ is fixed at the value phase one
    # achieved and the objective is maximised among the solutions that attain it. That is a strict
    # refinement: it never lowers λ, and it removes an arbitrariness that is invisible in the
    # output.
    A2 = np.vstack([Aub, np.r_[np.zeros(n), -1.0]])
    b2 = np.r_[bub, -(lam - 1e-9)]
    res2 = linprog(np.r_[s * c, 0.0], A_ub=A2, b_ub=b2,
                   bounds=list(zip(np.r_[lo, 0.0], np.r_[hi, 1.0])))
    if res2.success and float(res2.x[n]) >= lam - 1e-7:
        x = res2.x[:n]
        lam = float(res2.x[n])
    else:
        x = res.x[:n]
    use = A @ x
    mu = np.ones(m)
    for i in range(m):
        slackness = (use[i] - b[i]) if relations[i] == "<=" else (b[i] - use[i])
        mu[i] = 1.0 if p[i] <= TOL else float(np.clip(1 - slackness / p[i], 0.0, 1.0))
        if p[i] <= TOL:
            mu[i] = 1.0 if slackness <= 1e-9 else 0.0
    obj = float(c @ x)
    mu_obj = 1.0 if obj_tol <= TOL else float(np.clip(
        (obj - z_l) / obj_tol if sense == "max" else (z_l - obj) / obj_tol, 0.0, 1.0))
    t = pd.DataFrame({
        "constraint": [str(r) for r in (rows if rows is not None
                                        else [f"c{i + 1}" for i in range(m)])],
        "relation": relations, "use": use, "stated limit": b, "tolerance": p,
        "stretched to": b + np.where(np.array(relations) == "<=", p, -p),
        "satisfaction": mu})
    note = [f"λ = {lam:.4f}: every soft constraint and the objective are satisfied to at least "
            f"that degree, and the method maximised the worst of them. "
            + ("λ this close to 1 means the tolerances were generous enough that nothing really "
               "bites; the bands are not doing any work and the crisp problem would have given "
               "much the same answer." if lam > 0.95 else
               "λ this low means the problem is barely feasible even with the bands, so the "
               "tolerances are carrying the solution. Whether they can bear that weight is a "
               "question about where they came from." if lam < 0.2 else
               "That is a usable figure: the bands are binding without being the whole model.")]
    note.append(f"The objective's band runs from {z_l:,.4g} — the crisp optimum at the stated "
                f"limits — to {z_u:,.4g}, reached only if every constraint is stretched to its "
                f"full tolerance. The fuzzy solution gives {obj:,.4g}, a satisfaction of "
                f"{mu_obj:.3f}. Both ends come from solving the crisp problem, so the band is "
                "derived rather than asserted, which is the part of Zimmermann's method that "
                "most implementations skip.")
    worst = t.loc[t["satisfaction"].idxmin()]
    note.append(f"'{worst['constraint']}' is the least satisfied at {worst['satisfaction']:.3f}, "
                "so it is the one holding λ down. Loosening anything else changes nothing until "
                "that one moves, which is the max-min structure doing what it is for.")
    note.append("λ is not a probability and the membership is not a density: λ = 0.8 does not "
                "mean an 80% chance of anything. It is a stated degree of acceptability, and its "
                "whole justification is that somebody who knows the system wrote the tolerance "
                "down and will defend it.")
    return {"x": x, "lambda": lam, "objective": obj, "z_lower": z_l, "z_upper": z_u,
            "objective satisfaction": mu_obj, "table": t,
            "solution": pd.DataFrame({"variable": [str(v) for v in (names if names is not None
                                                                    else [f"x{j + 1}" for j
                                                                          in range(n)])],
                                      "value": x}),
            "note": note}


# ==========================================================
# fuzzy coefficients, by α-cuts
# ==========================================================
def alpha_cuts(c, A_low, A_mid, A_high, b_low, b_mid, b_high, alphas=None, sense: str = "max",
               names=None, rows=None, lower=None, upper=None, c_low=None, c_high=None) -> dict:
    """Triangular fuzzy coefficients, decomposed into interval problems at each confidence level.

    A triangular fuzzy number (l, m, u) is read as: m is the value, and l and u are as far as it
    could plausibly be. At a confidence level α the number collapses to the interval
    [l + α(m − l), u − α(u − m)], which narrows to the single point m at α = 1. So the fuzzy
    programme becomes a family of interval programmes, one per α, and each has a best case and a
    worst case.

    Reporting both ends matters more than the point in the middle. The optimistic end takes every
    coefficient at the value that helps and is what an uncritical fuzzy solver often reports alone;
    the pessimistic end takes every coefficient at the value that hurts and is the robust answer.
    The width between them at α = 0 is the full extent of what the uncertainty can do, and if that
    width is wider than the decision can tolerate then no amount of defuzzification will help —
    the answer is to measure something.
    """
    c = np.asarray(c, float).ravel()
    n = c.size
    Al, Am, Au = (np.atleast_2d(np.asarray(z, float)) for z in (A_low, A_mid, A_high))
    bl, bm, bu = (np.asarray(z, float).ravel() for z in (b_low, b_mid, b_high))
    m = Am.shape[0]
    for nm, M in (("A_low", Al), ("A_high", Au)):
        if M.shape != Am.shape:
            raise ValueError(f"{nm} must have the same shape as A_mid.")
    if not (bl.size == bm.size == bu.size == m):
        raise ValueError("One low, modal and high right-hand side per constraint.")
    if (Al > Am + 1e-12).any() or (Am > Au + 1e-12).any():
        raise ValueError("A triangular fuzzy number needs low ≤ modal ≤ high. A number whose "
                         "modal value sits outside its own support is not a fuzzy number, and the "
                         "α-cut would come out inverted without saying so.")
    if (bl > bm + 1e-12).any() or (bm > bu + 1e-12).any():
        raise ValueError("The right-hand sides need low ≤ modal ≤ high as well.")
    cl = c if c_low is None else np.asarray(c_low, float).ravel()
    cu = c if c_high is None else np.asarray(c_high, float).ravel()
    if cl.size != n or cu.size != n:
        raise ValueError("One objective coefficient per variable at each end.")
    if (cl > c + 1e-12).any() or (c > cu + 1e-12).any():
        raise ValueError("The objective coefficients need low ≤ modal ≤ high too.")
    alphas = np.linspace(0.0, 1.0, 11) if alphas is None else np.asarray(alphas, float).ravel()
    if (alphas < -1e-12).any() or (alphas > 1 + 1e-12).any():
        raise ValueError("A confidence level α lies in [0, 1].")
    sense = str(sense).lower()
    s = -1.0 if sense == "max" else 1.0
    lo = np.zeros(n) if lower is None else np.asarray(lower, float).ravel()
    hi = np.full(n, np.inf) if upper is None else np.asarray(upper, float).ravel()
    rows_out, sols = [], {}
    for a in alphas:
        a = float(np.clip(a, 0.0, 1.0))
        A_lo = Al + a * (Am - Al)
        A_hi = Au - a * (Au - Am)
        b_lo = bl + a * (bm - bl)
        b_hi = bu - a * (bu - bm)
        c_lo = cl + a * (c - cl)
        c_hi = cu - a * (cu - c)
        # optimistic: the smallest left-hand side and the largest right-hand side and objective
        opt = linprog(s * (c_hi if sense == "max" else c_lo), A_ub=A_lo, b_ub=b_hi,
                      bounds=list(zip(lo, hi)))
        # pessimistic: the largest left-hand side and the smallest right-hand side and objective
        pes = linprog(s * (c_lo if sense == "max" else c_hi), A_ub=A_hi, b_ub=b_lo,
                      bounds=list(zip(lo, hi)))
        o = float(s * opt.fun) if opt.success else np.nan
        pv = float(s * pes.fun) if pes.success else np.nan
        rows_out.append({"alpha": a, "pessimistic": pv, "optimistic": o,
                         "width": (o - pv) if np.isfinite(o) and np.isfinite(pv) else np.nan,
                         "feasible both ends": bool(opt.success and pes.success)})
        sols[round(a, 6)] = {"optimistic x": opt.x if opt.success else None,
                             "pessimistic x": pes.x if pes.success else None}
    t = pd.DataFrame(rows_out)
    crisp = linprog(s * c, A_ub=Am, b_ub=bm, bounds=list(zip(lo, hi)))
    crisp_val = float(s * crisp.fun) if crisp.success else np.nan
    at1 = t[np.isclose(t["alpha"], 1.0)]
    note = []
    if len(at1) and np.isfinite(crisp_val):
        gap = float(max(abs(at1["pessimistic"].iloc[0] - crisp_val),
                        abs(at1["optimistic"].iloc[0] - crisp_val)))
        note.append(f"At α = 1 every fuzzy number collapses to its modal value, so both ends must "
                    f"equal the crisp optimum of {crisp_val:,.6g}; they differ by {gap:.2e}. That "
                    "degeneration is the check on the implementation — an α-cut that does not "
                    "close at α = 1 has its interval the wrong way round somewhere, and the "
                    "answer in the middle looks perfectly reasonable.")
    w0 = t[np.isclose(t["alpha"], 0.0)]
    if len(w0) and np.isfinite(w0["width"].iloc[0]):
        rel = 100 * w0["width"].iloc[0] / max(abs(crisp_val), TOL)
        note.append(f"At α = 0 — taking the coefficients at the limits of what is plausible — the "
                    f"objective can be anywhere in a band of width {w0['width'].iloc[0]:,.4g}, "
                    f"which is {rel:.1f}% of the crisp value. If that is wider than the decision "
                    "can tolerate, no method of defuzzifying will fix it: the answer is to "
                    "measure a coefficient, and the α-cut table says which band is worth "
                    "narrowing.")
    note.append("The optimistic end takes every coefficient at the value that helps. It is what "
                "an uncritical fuzzy solver reports on its own, and it is the one number here "
                "that should never be quoted alone — it is the best case of the best case.")
    if not t["feasible both ends"].all():
        bad = t[~t["feasible both ends"]]["alpha"].tolist()
        note.append(f"At α = {', '.join(f'{v:g}' for v in bad[:4])} one end has no solution. The "
                    "pessimistic end going infeasible is informative rather than a failure: it "
                    "says that at that level of confidence the constraints may be unsatisfiable, "
                    "which is a finding about the problem.")
    return {"table": t, "solutions": sols, "crisp": crisp_val, "alphas": alphas, "note": note}


# ==========================================================
# how much a soft constraint is actually buying
# ==========================================================
def tolerance_sweep(c, A, b, tolerances, scale=None, sense: str = "max", points: int = 11,
                    rows=None, lower=None, upper=None, rel=None) -> dict:
    """Scale every tolerance together and watch λ and the objective move.

    A tolerance is a judgement, and the useful question about a judgement is how much the answer
    depends on it. Where the curve is flat the tolerances can be argued about at leisure; where it
    is steep the whole result rests on a number somebody chose, and that should be said out loud
    rather than discovered by a referee.
    """
    base = np.asarray(tolerances, float).ravel()
    scale = np.linspace(0.0, 2.0, int(points)) if scale is None else \
        np.asarray(scale, float).ravel()
    rows_out = []
    for k in scale:
        try:
            r = soft(c, A, b, base * float(k), sense=sense, rows=rows, lower=lower, upper=upper,
                     rel=rel)
            rows_out.append({"tolerance ×": float(k), "lambda": r["lambda"],
                             "objective": r["objective"], "z_upper": r["z_upper"]})
        except ValueError:
            rows_out.append({"tolerance ×": float(k), "lambda": np.nan,
                             "objective": np.nan, "z_upper": np.nan})
    t = pd.DataFrame(rows_out)
    ok = t.dropna()
    note = []
    if len(ok) > 2:
        d = np.gradient(ok["objective"].to_numpy(), ok["tolerance ×"].to_numpy())
        el = float(np.nanmedian(d) * 1.0 / max(abs(ok["objective"].median()), TOL))
        note.append(f"Doubling every tolerance moves the objective from "
                    f"{ok['objective'].iloc[0]:,.4g} to {ok['objective'].iloc[-1]:,.4g}. "
                    + ("The curve is steep, so the result rests on tolerances somebody chose — "
                       "say so in the write-up rather than leaving a referee to find it."
                       if abs(el) > 0.1 else
                       "The curve is shallow, so the tolerances can be argued about without "
                       "changing the conclusion, which is worth stating explicitly."))
        if (ok["lambda"] > 0.999).any():
            first = ok[ok["lambda"] > 0.999]["tolerance ×"].iloc[0]
            note.append(f"At {first:g}× the tolerances λ reaches 1: everything is satisfiable at "
                        "once and the fuzzy model has stopped doing anything. Past that point the "
                        "bands are decoration.")
    return {"table": t, "note": note}
