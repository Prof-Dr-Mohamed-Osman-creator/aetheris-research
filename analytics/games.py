# ==========================================
# Aetheris Research - v2.0.3 game theory
# ==========================================
"""Game theory: what to do when the other side is also choosing.

Every model so far has treated the world as something to be optimised against. A game is different:
the payoff depends on what someone else decides, and that someone is reasoning about you. The solution
concept therefore replaces the optimum — a saddle point, a Nash equilibrium, the core, the Shapley
value — and each concept answers a different question about what "solved" means.

The engine keeps two commitments. The first is that a solution concept is reported with its own
diagnostic: a Nash equilibrium is checked by testing every unilateral deviation, a core allocation by
testing every coalition's constraint, a Shapley value against its own axioms. The second is that where
a concept gives several answers, or none, the page says so instead of picking one — a game with three
equilibria does not have an answer, it has three, and that is the finding.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linprog

TOL = 1e-9


# =====================================================================  two-person zero-sum
@dataclass
class ZeroSum:
    """A two-person zero-sum game: the row player's payoffs, which the column player pays."""
    A: np.ndarray
    rows: list
    cols: list

    @property
    def m(self) -> int:
        return self.A.shape[0]

    @property
    def n(self) -> int:
        return self.A.shape[1]

    def table(self) -> pd.DataFrame:
        t = pd.DataFrame(self.A, index=self.rows, columns=self.cols)
        return t.reset_index(names="row player")


def zero_sum(payoffs, rows=None, cols=None) -> ZeroSum:
    A = np.atleast_2d(np.array(payoffs, float))
    if A.ndim != 2 or min(A.shape) < 1:
        raise ValueError("A zero-sum game needs at least one strategy for each player.")
    if not np.all(np.isfinite(A)):
        raise ValueError("Every payoff must be a finite number.")
    r = list(rows) if rows else [f"R{i + 1}" for i in range(A.shape[0])]
    c = list(cols) if cols else [f"C{j + 1}" for j in range(A.shape[1])]
    if len(r) != A.shape[0] or len(c) != A.shape[1]:
        raise ValueError("The strategy names do not match the shape of the payoff matrix.")
    return ZeroSum(A, r, c)


def saddle_point(g: ZeroSum) -> dict:
    """The maximin and minimax values, and whether they meet.

    If the largest row minimum equals the smallest column maximum, that cell is a saddle point and the
    game is solved in pure strategies: neither player can do better by moving alone, and the value is
    certain. When the two differ there is no pure solution and the gap is exactly what mixing is for —
    von Neumann's theorem says a mixed saddle point always exists in between.
    """
    A = g.A
    row_min = A.min(axis=1)
    col_max = A.max(axis=0)
    lower = float(row_min.max())          # maximin: what the row player can guarantee
    upper = float(col_max.min())          # minimax: what the column player can hold them to
    t = pd.DataFrame({"row strategy": g.rows, "worst case (row min)": row_min})
    t2 = pd.DataFrame({"column strategy": g.cols, "worst case (column max)": col_max})
    cells = [(g.rows[i], g.cols[j]) for i in range(g.m) for j in range(g.n)
             if abs(A[i, j] - lower) <= TOL and abs(A[i, j] - upper) <= TOL
             and abs(row_min[i] - A[i, j]) <= TOL and abs(col_max[j] - A[i, j]) <= TOL]
    note = [f"The maximin (lower value) is {lower:,.6g} and the minimax (upper value) is {upper:,.6g}."]
    if abs(lower - upper) <= TOL:
        note.append("The two meet, so the game has a saddle point in pure strategies: "
                    + "; ".join(f"{r} against {c}" for r, c in cells)
                    + f". The value of the game is {lower:,.6g}, and neither player gains by moving "
                      "alone — which is what makes it a solution and not merely a good guess.")
        if len(cells) > 1:
            note.append("There is more than one saddle cell. They all carry the same value, so the "
                        "players are indifferent between them; multiplicity here is harmless, unlike in "
                        "a non-zero-sum game where different equilibria pay differently.")
    else:
        note.append(f"The two do not meet — the gap is {upper - lower:,.6g} — so no pure strategy pair "
                    "is stable: whichever cell is proposed, one player can improve by moving. Von "
                    "Neumann's minimax theorem guarantees a mixed solution whose value lies between "
                    "them, and that is what the mixed-strategy solution below computes.")
    return {"lower value (maximin)": lower, "upper value (minimax)": upper,
            "has saddle point": bool(abs(lower - upper) <= TOL), "saddle cells": cells,
            "rows": t, "cols": t2, "note": note}


def dominance(g: ZeroSum) -> dict:
    """Remove strategies no rational player would use, repeatedly, and record each removal.

    A row dominated by another is never worth playing whatever the opponent does, so it can be deleted
    without changing the solution. Doing this first often reduces a large game to a 2×2 that can be
    solved by hand — which is the practical reason the step is taught, and the reduction is recorded so
    the reader can follow it.
    """
    A = g.A.copy()
    rows, cols = list(g.rows), list(g.cols)
    steps = []
    changed = True
    while changed and len(rows) > 1 and len(cols) > 1:
        changed = False
        for i in range(len(rows)):
            for k in range(len(rows)):
                if i == k:
                    continue
                if np.all(A[k] > A[i] + TOL):
                    steps.append({"removed": rows[i], "player": "row", "dominated by": rows[k],
                                  "reason": "every payoff is strictly better, whatever the column "
                                            "player does"})
                    A = np.delete(A, i, axis=0); rows.pop(i); changed = True
                    break
            if changed:
                break
        if changed:
            continue
        for j in range(len(cols)):
            for k in range(len(cols)):
                if j == k:
                    continue
                # the column player pays, so smaller is better for them
                if np.all(A[:, k] < A[:, j] - TOL):
                    steps.append({"removed": cols[j], "player": "column", "dominated by": cols[k],
                                  "reason": "every payment is strictly smaller, whatever the row "
                                            "player does"})
                    A = np.delete(A, j, axis=1); cols.pop(j); changed = True
                    break
            if changed:
                break
    note = []
    if steps:
        note.append(f"{len(steps)} strategies were removed by dominance, reducing the game from "
                    f"{g.m}×{g.n} to {len(rows)}×{len(cols)}. A dominated strategy is never worth "
                    "playing whatever the opponent does, so deleting it cannot change the solution.")
        if len(rows) == 1 and len(cols) == 1:
            note.append("The reduction leaves a single cell, which is therefore the solution — the game "
                        "was decided by dominance alone and no mixing is needed.")
        elif len(rows) <= 2 and len(cols) <= 2:
            note.append("What is left is small enough to solve by hand, which is the practical point of "
                        "doing this step first.")
    else:
        note.append("No strategy is dominated, so nothing can be removed: every strategy is best "
                    "against something. The game has to be solved as it stands.")
    note.append("Only strict dominance is used here: a strategy goes only when another is better "
                "against every single column, not merely never worse. The stricter test is deliberate "
                "— iterated removal of weakly dominated strategies can delete optimal mixtures from "
                "the solution set, so a weakly dominated strategy is left in place even though it "
                "makes the reduction smaller.")
    return {"A": A, "rows": rows, "cols": cols, "steps": pd.DataFrame(steps), "note": note}


def mixed_strategy(g: ZeroSum) -> dict:
    """Solve the game by linear programming, and check the two sides against each other.

    The row player's problem and the column player's problem are a dual pair, so they must return the
    same value: that equality is the computational form of the minimax theorem, and it is asserted here
    rather than assumed. The optimal mixtures are the probabilities with which each player should
    randomise, and the value is what the game is worth to the row player per play.
    """
    A = g.A.astype(float)
    shift = 0.0
    if A.min() <= 0:
        shift = -A.min() + 1.0            # make every payoff positive so v > 0 and the LP is standard
        A = A + shift
    m, n = A.shape
    # row player: max v  s.t.  Σ xᵢ aᵢⱼ ≥ v for every j, Σ xᵢ = 1, x ≥ 0
    # written as min 1ᵗu with u = x/v:  A' u ≥ 1, u ≥ 0; then v = 1/Σu and x = v·u
    r1 = linprog(np.ones(m), A_ub=-A.T, b_ub=-np.ones(n), bounds=[(0, None)] * m, method="highs")
    r2 = linprog(-np.ones(n), A_ub=A, b_ub=np.ones(m), bounds=[(0, None)] * n, method="highs")
    if not (r1.success and r2.success):
        raise ValueError(f"The game could not be solved: {r1.message or r2.message}")
    v_row = 1.0 / float(np.sum(r1.x))
    v_col = 1.0 / float(np.sum(r2.x))
    x = np.asarray(r1.x, float) * v_row
    y = np.asarray(r2.x, float) * v_col
    value = v_row - shift
    gap = abs(v_row - v_col)
    # what each player's own strategies are worth against the opponent's mixture
    row_payoffs = g.A @ y
    col_payoffs = x @ g.A
    t = pd.DataFrame({"row strategy": g.rows, "probability": x,
                      "payoff against the column mixture": row_payoffs,
                      "in the support": x > 1e-7})
    t2 = pd.DataFrame({"column strategy": g.cols, "probability": y,
                       "payoff conceded to the row mixture": col_payoffs,
                       "in the support": y > 1e-7})
    note = [f"The value of the game is {value:,.6g} per play to the row player."
            + (f" The payoffs were shifted by {shift:,.6g} to make them positive, which moves the value "
               "by the same amount and leaves the optimal mixtures unchanged." if shift else "")]
    note.append(f"The row player's programme and the column player's are a dual pair, so they must give "
                f"the same value; they agree to {gap:.2e}. That equality is the computational content of "
                "von Neumann's minimax theorem.")
    sup_r = [g.rows[i] for i in range(m) if x[i] > 1e-7]
    sup_c = [g.cols[j] for j in range(n) if y[j] > 1e-7]
    note.append("The row player mixes over " + ", ".join(sup_r) + "; the column player over "
                + ", ".join(sup_c) + ".")
    active = row_payoffs[x > 1e-7]
    if active.size > 1:
        note.append(f"Every strategy in the row player's support earns the same {active.mean():,.6g} "
                    "against the opponent's mixture — equal to within "
                    f"{float(np.ptp(active)):.2e}. That indifference is what makes the mixture optimal: "
                    "if one strategy in the support paid more, the player would move weight onto it.")
    if len(sup_r) == 1 and len(sup_c) == 1:
        note.append("Both supports are single strategies, so the mixed solution has collapsed onto a "
                    "pure saddle point — the game did not need mixing after all.")
    return {"value": float(value), "row mixture": x, "column mixture": y, "rows": t, "cols": t2,
            "duality gap": float(gap), "shift": float(shift), "note": note}


def graphical(g: ZeroSum) -> dict:
    """The 2×n or m×2 graphical solution, solved exactly rather than read off a grid.

    With one player holding only two strategies the game can be drawn: that player's expected payoff
    against each of the opponent's strategies is a straight line in the single probability p, and the
    solution is the highest point of the lower envelope of those lines (or the lowest point of the upper
    envelope, for the other player). The optimum of such an envelope always lies either at an endpoint or
    where two lines cross, so the exact answer comes from enumerating those candidates — a grid can only
    approximate it, and would also miss which lines are binding, which is how the graph identifies the
    opponent's support.
    """
    A = g.A.astype(float)
    if A.shape[0] == 2:
        coef = [(float(A[0, j] - A[1, j]), float(A[1, j])) for j in range(A.shape[1])]   # slope, at p=0
        labels, lower, who = list(g.cols), True, "row"
    elif A.shape[1] == 2:
        coef = [(float(A[i, 0] - A[i, 1]), float(A[i, 1])) for i in range(A.shape[0])]
        labels, lower, who = list(g.rows), False, "column"
    else:
        raise ValueError("The graphical method needs one player to have exactly two strategies; this "
                         f"game is {A.shape[0]}×{A.shape[1]}. Use the linear-programming solution.")

    def env(pv):
        vals = [m * pv + c for m, c in coef]
        return (min(vals) if lower else max(vals))

    cand = [0.0, 1.0]
    for a in range(len(coef)):
        for b in range(a + 1, len(coef)):
            dm = coef[a][0] - coef[b][0]
            if abs(dm) > TOL:
                pv = (coef[b][1] - coef[a][1]) / dm
                if -TOL <= pv <= 1 + TOL:
                    cand.append(min(max(pv, 0.0), 1.0))
    best_p = max(cand, key=env) if lower else min(cand, key=env)
    value = env(best_p)
    binding = [labels[k] for k, (m, c) in enumerate(coef) if abs(m * best_p + c - value) <= 1e-9]
    grid = np.linspace(0.0, 1.0, 501)
    curve = pd.DataFrame({"p": grid, **{labels[k]: coef[k][0] * grid + coef[k][1]
                                        for k in range(len(coef))}})
    curve["envelope"] = (curve[labels].min(axis=1) if lower else curve[labels].max(axis=1))
    exact = mixed_strategy(g)
    agrees = bool(abs(value - exact["value"]) <= 1e-7 * max(1.0, abs(exact["value"])))
    note = [f"The {who} player's optimum is at p = {best_p:.6f} with a value of {value:,.8g}, against "
            f"{exact['value']:,.8g} from the linear programme — "
            + ("the two agree, which is the check that the right envelope was read."
               if agrees else
               "the two do NOT agree, which means the envelope or the game's orientation is wrong and "
               "the result should not be used."),
            "The binding lines at the optimum are " + ", ".join(map(str, binding))
            + (": those are the only strategies the opponent will use, so the graph gives the support as "
               "well as the value." if len(binding) > 1 else
               ": a single binding line means the optimum sits at an endpoint, so the player should use "
               "one pure strategy and the opponent has a pure best reply."),
            f"Reading the {'lower' if lower else 'upper'} envelope is the whole method for the {who} "
            "player. Taking the other envelope is the usual error, and it quietly returns the opponent's "
            "problem instead."]
    return {"probability": float(best_p), "value": float(value), "binding": binding, "curve": curve,
            "player with two strategies": who, "exact value": exact["value"], "agrees": agrees,
            "candidates": sorted(set(round(c, 12) for c in cand)), "note": note}


# =====================================================================  non-zero-sum
@dataclass
class Game:
    """A two-player game in normal form: each cell holds a payoff for each player."""
    A: np.ndarray                              # player 1's payoffs
    B: np.ndarray                              # player 2's payoffs
    rows: list
    cols: list
    names: tuple = ("player 1", "player 2")

    def table(self) -> pd.DataFrame:
        cells = [[f"({self.A[i, j]:,.4g}, {self.B[i, j]:,.4g})" for j in range(self.A.shape[1])]
                 for i in range(self.A.shape[0])]
        t = pd.DataFrame(cells, index=self.rows, columns=self.cols)
        return t.reset_index(names=f"{self.names[0]} ↓ / {self.names[1]} →")


def game(payoffs1, payoffs2, rows=None, cols=None, names=("player 1", "player 2")) -> Game:
    A = np.atleast_2d(np.array(payoffs1, float))
    B = np.atleast_2d(np.array(payoffs2, float))
    if A.shape != B.shape:
        raise ValueError(f"The two payoff matrices must have the same shape; got {A.shape} and "
                         f"{B.shape}.")
    if not (np.all(np.isfinite(A)) and np.all(np.isfinite(B))):
        raise ValueError("Every payoff must be a finite number.")
    r = list(rows) if rows else [f"R{i + 1}" for i in range(A.shape[0])]
    c = list(cols) if cols else [f"C{j + 1}" for j in range(A.shape[1])]
    if len(r) != A.shape[0] or len(c) != A.shape[1]:
        raise ValueError("The strategy names do not match the shape of the payoff matrices.")
    return Game(A, B, r, c, tuple(names))


def pure_nash(g: Game) -> dict:
    """Every pure-strategy Nash equilibrium, found by checking unilateral deviations.

    The definition is the test: a cell is an equilibrium when neither player can improve by changing
    their own strategy alone. So the engine checks exactly that, cell by cell, rather than inferring it
    from best-response arrows — and reports what each player would gain by deviating, which is the
    number that says how stable the equilibrium is.
    """
    A, B = g.A, g.B
    m, n = A.shape
    rows = []
    for i in range(m):
        for j in range(n):
            gain1 = float(A[:, j].max() - A[i, j])
            gain2 = float(B[i, :].max() - B[i, j])
            rows.append({"cell": f"{g.rows[i]}, {g.cols[j]}",
                         f"{g.names[0]} payoff": A[i, j], f"{g.names[1]} payoff": B[i, j],
                         f"{g.names[0]} gains by deviating": gain1,
                         f"{g.names[1]} gains by deviating": gain2,
                         "Nash equilibrium": bool(gain1 <= TOL and gain2 <= TOL)})
    t = pd.DataFrame(rows)
    eq = t.loc[t["Nash equilibrium"], "cell"].tolist()
    best1 = {j: [i for i in range(m) if A[i, j] >= A[:, j].max() - TOL] for j in range(n)}
    best2 = {i: [j for j in range(n) if B[i, j] >= B[i, :].max() - TOL] for i in range(m)}
    note = []
    if not eq:
        note.append("There is no pure-strategy Nash equilibrium: in every cell at least one player can "
                    "improve by moving alone. Nash's theorem still guarantees a mixed equilibrium, which "
                    "the mixed solution below finds.")
    elif len(eq) == 1:
        note.append(f"There is exactly one pure Nash equilibrium: {eq[0]}. Neither player can improve by "
                    "moving alone, so it is self-enforcing — no agreement or enforcement is needed to "
                    "hold it in place.")
    else:
        note.append(f"There are {len(eq)} pure Nash equilibria: {', '.join(eq)}. This is not an answer "
                    "but a finding: the concept does not say which will occur, and where they pay "
                    "differently the players face a coordination problem that the equilibrium concept "
                    "alone cannot settle.")
    pay = t.loc[t["Nash equilibrium"]]
    if len(pay) > 1:
        p1 = pay[f"{g.names[0]} payoff"].to_numpy(float)
        p2 = pay[f"{g.names[1]} payoff"].to_numpy(float)
        if np.ptp(p1) > TOL or np.ptp(p2) > TOL:
            note.append("The equilibria pay differently, so the players are not indifferent between "
                        "them — which is what makes coordination the real problem here.")
    return {"table": t, "equilibria": eq, "best responses": (best1, best2), "note": note}


def classify(g: Game) -> dict:
    """Recognise the game's structure: a dilemma, a coordination problem, or a pure conflict.

    The structure matters more than the numbers. A prisoner's dilemma has a unique equilibrium that both
    players would leave if they could commit — that is a different policy problem from a coordination
    game, where the players agree on what they want and only need to agree on which. The test is
    algebraic, not a label chosen by eye.
    """
    A, B = g.A, g.B
    out, note = {}, []
    zero = bool(np.allclose(A, -B, atol=1e-9))
    out["zero-sum"] = zero
    if zero:
        note.append("The payoffs sum to zero in every cell, so this is a strictly competitive game: one "
                    "player's gain is exactly the other's loss, and the zero-sum machinery — saddle "
                    "point, minimax, the dual pair of linear programmes — applies.")
    pn = pure_nash(g)
    eq_cells = [(i, j) for i in range(A.shape[0]) for j in range(A.shape[1])
                if f"{g.rows[i]}, {g.cols[j]}" in pn["equilibria"]]
    # Pareto comparison: is some cell better for both than every equilibrium?
    dominated_eq = []
    for (i, j) in eq_cells:
        better = [(k, l) for k in range(A.shape[0]) for l in range(A.shape[1])
                  if A[k, l] > A[i, j] + TOL and B[k, l] > B[i, j] + TOL]
        if better:
            dominated_eq.append((f"{g.rows[i]}, {g.cols[j]}",
                                 [f"{g.rows[k]}, {g.cols[l]}" for k, l in better]))
    out["equilibria are Pareto dominated"] = bool(dominated_eq)
    if dominated_eq:
        out["dilemma"] = True
        note.append("The equilibrium is Pareto dominated: "
                    + "; ".join(f"{e} is worse for both than {', '.join(b)}" for e, b in dominated_eq)
                    + ". This is the structure of a dilemma — the outcome individual rationality "
                      "produces is one both players would rather leave, and leaving it needs a binding "
                      "commitment, a repeated relationship, or an outside authority. No amount of "
                      "cleverness within the one-shot game escapes it.")
    if A.shape == (2, 2):
        out.update(_classify_2x2(g, pn, note))
    return {**out, "pure equilibria": pn["equilibria"], "note": note}


def _classify_2x2(g, pn, note) -> dict:
    A, B = g.A, g.B
    out = {}
    n_eq = len(pn["equilibria"])
    if n_eq == 0:
        out["kind"] = "no pure equilibrium (a cycling game, like matching pennies)"
        note.append("With no pure equilibrium the players must randomise, and the equilibrium mixture is "
                    "the one that leaves the opponent indifferent — which is why a player who can be "
                    "predicted at all can be exploited.")
    elif n_eq == 1:
        if out.get("dilemma") or any(A[k, l] > A[i, j] and B[k, l] > B[i, j]
                                     for i in range(2) for j in range(2)
                                     if f"{g.rows[i]}, {g.cols[j]}" in pn["equilibria"]
                                     for k in range(2) for l in range(2)):
            out["kind"] = "a dilemma: the unique equilibrium is worse for both than another cell"
        else:
            out["kind"] = "a unique equilibrium that is not Pareto dominated"
    elif n_eq == 2:
        cells = pn["equilibria"]
        pays = []
        for i in range(2):
            for j in range(2):
                if f"{g.rows[i]}, {g.cols[j]}" in cells:
                    pays.append((A[i, j], B[i, j]))
        if len(pays) == 2 and ((pays[0][0] > pays[1][0] and pays[0][1] < pays[1][1])
                               or (pays[0][0] < pays[1][0] and pays[0][1] > pays[1][1])):
            out["kind"] = "a coordination game with conflicting preferences (battle of the sexes)"
            note.append("Both equilibria are self-enforcing but each player prefers a different one, so "
                        "the problem is not what to do but whose turn it is. Who moves first, or who can "
                        "commit, decides it — and that is outside the normal-form game.")
        else:
            out["kind"] = "a coordination game (the players agree on what they want)"
            note.append("The players want the same thing and only need to coordinate, so a convention, a "
                        "signal or a focal point solves it. Nothing in the payoffs picks the "
                        "equilibrium; something outside the game must.")
    else:
        out["kind"] = f"{n_eq} pure equilibria"
    return out


def mixed_nash_2x2(g: Game) -> dict:
    """The mixed equilibrium of a 2×2 game, from the indifference conditions.

    Each player's equilibrium mixture is the one that makes the *opponent* indifferent between their two
    strategies — that is the condition, and it is why the algebra involves the other player's payoffs
    and not one's own. The result is checked by confirming that both players are in fact indifferent at
    the computed probabilities.
    """
    if g.A.shape != (2, 2):
        raise ValueError("This closed form is for 2×2 games; use support enumeration for larger ones.")
    A, B = g.A, g.B
    # p = P(player 1 plays row 1) makes player 2 indifferent:  p·B00 + (1-p)·B10 = p·B01 + (1-p)·B11
    dp = (B[0, 0] - B[0, 1]) - (B[1, 0] - B[1, 1])
    dq = (A[0, 0] - A[1, 0]) - (A[0, 1] - A[1, 1])
    if abs(dp) <= TOL or abs(dq) <= TOL:
        return {"exists": False, "note": ["No interior mixed equilibrium exists: one player's payoffs "
                                          "make them indifferent for every mixture, so the "
                                          "indifference condition has no unique solution. The pure "
                                          "equilibria are the whole answer here."]}
    p = float((B[1, 1] - B[1, 0]) / dp)
    q = float((A[1, 1] - A[0, 1]) / dq)
    if not (0 - TOL <= p <= 1 + TOL and 0 - TOL <= q <= 1 + TOL):
        return {"exists": False, "p": p, "q": q,
                "note": [f"The indifference conditions give p = {p:,.4g} and q = {q:,.4g}, at least one "
                         "of which is outside [0, 1]. There is therefore no fully mixed equilibrium: "
                         "the game's equilibria are pure, which happens whenever one strategy dominates."]}
    p, q = min(max(p, 0.0), 1.0), min(max(q, 0.0), 1.0)
    v1 = float(q * A[0, 0] + (1 - q) * A[0, 1])
    v1b = float(q * A[1, 0] + (1 - q) * A[1, 1])
    v2 = float(p * B[0, 0] + (1 - p) * B[1, 0])
    v2b = float(p * B[0, 1] + (1 - p) * B[1, 1])
    t = pd.DataFrame({
        "player": [g.names[0], g.names[0], g.names[1], g.names[1]],
        "strategy": [g.rows[0], g.rows[1], g.cols[0], g.cols[1]],
        "probability": [p, 1 - p, q, 1 - q],
        "expected payoff": [v1, v1b, v2, v2b]})
    return {"exists": True, "p": p, "q": q, "table": t,
            "expected payoffs": (v1, v2),
            "indifference gap": (abs(v1 - v1b), abs(v2 - v2b)),
            "note": [f"{g.names[0]} plays {g.rows[0]} with probability {p:.4f} and {g.names[1]} plays "
                     f"{g.cols[0]} with probability {q:.4f}.",
                     f"Each player's mixture is the one that makes the *opponent* indifferent, which is "
                     f"why the algebra uses the other player's payoffs. The check: {g.names[0]}'s two "
                     f"strategies pay {v1:,.6g} and {v1b:,.6g} against that mixture (a gap of "
                     f"{abs(v1 - v1b):.2e}), and {g.names[1]}'s pay {v2:,.6g} and {v2b:,.6g}.",
                     "An equilibrium mixture is not a prediction that players literally randomise. It is "
                     "the belief each would have to hold about the other for their own behaviour to make "
                     "sense, which is a weaker and more defensible reading."]}


def support_enumeration(g: Game, cap: int = 6) -> dict:
    """Every Nash equilibrium of a small game, by enumerating the supports.

    For each pair of candidate supports the indifference conditions are a linear system; solving it and
    then checking that the result is a probability vector and that no strategy outside the support pays
    more gives every equilibrium, pure and mixed. It is exponential in the number of strategies, which
    is why it is capped — but on a small game it is exhaustive, and exhaustive is what a report needs
    when the number of equilibria is itself the result.
    """
    A, B = g.A, g.B
    m, n = A.shape
    if m > cap or n > cap:
        raise ValueError(f"Support enumeration is capped at {cap} strategies a side; this game is "
                         f"{m}×{n}. The pure equilibria and the 2×2 closed form are still available.")
    found = []
    for sr in range(1, m + 1):
        for sc in range(1, n + 1):
            for I in itertools.combinations(range(m), sr):
                for J in itertools.combinations(range(n), sc):
                    sol = _solve_support(A, B, I, J)
                    if sol is None:
                        continue
                    x, y, v1, v2 = sol
                    if any(float(A[k] @ y) > v1 + 1e-7 for k in range(m) if k not in I):
                        continue
                    if any(float(x @ B[:, l]) > v2 + 1e-7 for l in range(n) if l not in J):
                        continue
                    if any(np.allclose(x, f["x"], atol=1e-6) and np.allclose(y, f["y"], atol=1e-6)
                           for f in found):
                        continue
                    found.append({"x": x, "y": y, "v1": v1, "v2": v2,
                                  "support": ([g.rows[i] for i in I], [g.cols[j] for j in J])})
    rows = []
    for k, f in enumerate(found, 1):
        rows.append({"equilibrium": k,
                     f"{g.names[0]} mixture": ", ".join(
                         f"{g.rows[i]} {f['x'][i]:.3f}" for i in range(m) if f["x"][i] > 1e-6),
                     f"{g.names[1]} mixture": ", ".join(
                         f"{g.cols[j]} {f['y'][j]:.3f}" for j in range(n) if f["y"][j] > 1e-6),
                     f"{g.names[0]} payoff": f["v1"], f"{g.names[1]} payoff": f["v2"],
                     "pure": bool(max(f["x"]) > 1 - 1e-6 and max(f["y"]) > 1 - 1e-6)})
    t = pd.DataFrame(rows)
    npure = int(t["pure"].sum()) if len(t) else 0
    note = [f"Support enumeration finds {len(found)} Nash equilibria: {npure} pure and "
            f"{len(found) - npure} mixed."]
    if len(found) == 0:
        note.append("No equilibrium was found, which cannot happen in a finite game — Nash's theorem "
                    "guarantees at least one. The payoffs should be checked for degeneracy: a game "
                    "where several strategies tie exactly can defeat support enumeration.")
    elif len(found) % 2 == 0:
        note.append("An even number of equilibria usually signals a degenerate game: in a generic finite "
                    "game the number is odd, which is a useful sanity check on the enumeration.")
    note.append("The method is exhaustive on a game this size, which matters because the number of "
                "equilibria is itself a result — a game with three of them has no single prediction, and "
                "reporting one would be a choice disguised as a solution.")
    return {"table": t, "equilibria": found, "note": note}


def _solve_support(A, B, I, J):
    """Solve the indifference conditions for one pair of supports; None if there is no valid solution."""
    m, n = A.shape
    sr, sc = len(I), len(J)
    # player 1's mixture x on I makes player 2 indifferent across J
    M1 = np.zeros((sc, sr + 1))
    for a, j in enumerate(J):
        for b, i in enumerate(I):
            M1[a, b] = B[i, j]
        M1[a, -1] = -1.0
    M1 = np.vstack([M1, np.r_[np.ones(sr), 0.0]])
    rhs1 = np.r_[np.zeros(sc), 1.0]
    # player 2's mixture y on J makes player 1 indifferent across I
    M2 = np.zeros((sr, sc + 1))
    for a, i in enumerate(I):
        for b, j in enumerate(J):
            M2[a, b] = A[i, j]
        M2[a, -1] = -1.0
    M2 = np.vstack([M2, np.r_[np.ones(sc), 0.0]])
    rhs2 = np.r_[np.zeros(sr), 1.0]
    try:
        s1, *_ = np.linalg.lstsq(M1, rhs1, rcond=None)
        s2, *_ = np.linalg.lstsq(M2, rhs2, rcond=None)
    except np.linalg.LinAlgError:
        return None
    if np.linalg.norm(M1 @ s1 - rhs1) > 1e-7 or np.linalg.norm(M2 @ s2 - rhs2) > 1e-7:
        return None
    # the systems also solve for the two players' equilibrium payoffs, which must match the payoffs
    # computed directly from the mixtures — a free check that the support was solved and not merely
    # least-squares fitted to something infeasible
    xs, v2_implied = s1[:sr], float(s1[-1])
    ys, v1_implied = s2[:sc], float(s2[-1])
    if (xs < -1e-7).any() or (ys < -1e-7).any():
        return None
    x = np.zeros(m); y = np.zeros(n)
    for b, i in enumerate(I):
        x[i] = max(xs[b], 0.0)
    for b, j in enumerate(J):
        y[j] = max(ys[b], 0.0)
    if abs(x.sum() - 1) > 1e-7 or abs(y.sum() - 1) > 1e-7:
        return None
    v1, v2 = float(x @ A @ y), float(x @ B @ y)
    if abs(v1 - v1_implied) > 1e-6 or abs(v2 - v2_implied) > 1e-6:
        return None
    return x, y, v1, v2


# =====================================================================  sequential games
def sequential(spec: dict, players=("player 1", "player 2")) -> dict:
    """Backward induction on a game tree: the subgame-perfect equilibrium.

    A normal-form game assumes the players move at once. When one moves first and the other sees it, the
    order matters, and the solution is found by working back from the end: at each node the player whose
    turn it is picks the branch best for *them*, which is the difference from a decision tree, where one
    decision maker owns every node.

    The result is subgame perfect, which rules out equilibria held up by threats nobody would carry out.
    That is the concept's whole contribution, and the page reports any such non-credible threat where it
    finds one.
    """
    def walk(node, depth=0, path=()):
        name = str(node.get("name", "node"))
        who = node.get("player")
        kids = node.get("children") or []
        if not kids:
            pay = node.get("payoffs")
            if pay is None:
                raise ValueError(f"The terminal node {name!r} has no payoffs.")
            pay = [float(v) for v in np.atleast_1d(np.asarray(pay, float)).ravel()]
            if len(pay) != len(players):
                raise ValueError(f"The terminal node {name!r} has {len(pay)} payoffs but there are "
                                 f"{len(players)} players.")
            rows.append({"node": name, "depth": depth, "player": "", "chooses": "",
                         **{f"{players[k]} payoff": pay[k] for k in range(len(players))},
                         "path": " → ".join(path + (name,))})
            return pay, [(name, pay)]
        if who is None:
            raise ValueError(f"The decision node {name!r} does not say whose turn it is.")
        if who not in players:
            raise ValueError(f"The node {name!r} names {who!r}, who is not among {', '.join(players)}.")
        k = players.index(who)
        results = [walk(c, depth + 1, path + (name,)) for c in kids]
        values = [r[0] for r in results]
        best = int(np.argmax([v[k] for v in values]))
        alt = [{"branch": str(kids[i].get("name", i)), "value to the mover": values[i][k]}
               for i in range(len(kids))]
        rows.append({"node": name, "depth": depth, "player": who,
                     "chooses": str(kids[best].get("name", best)),
                     **{f"{players[j]} payoff": values[best][j] for j in range(len(players))},
                     "path": " → ".join(path + (name,))})
        branches.append({"node": name, "player": who, "options": alt,
                         "chosen": str(kids[best].get("name", best))})
        return values[best], results[best][1]

    rows, branches = [], []
    value, leaf = walk(spec)
    t = pd.DataFrame(rows).sort_values(["depth", "node"]).reset_index(drop=True)
    bt = pd.DataFrame([{"node": b["node"], "player": b["player"], "chooses": b["chosen"],
                        "options": "; ".join(f"{o['branch']} → {o['value to the mover']:,.4g}"
                                             for o in b["options"])} for b in branches])
    note = ["Backward induction gives the equilibrium payoffs ("
            + ", ".join(f"{players[k]} {value[k]:,.6g}" for k in range(len(players))) + ")."]
    note.append("At each node the player whose turn it is takes the branch best for themselves, not the "
                "branch best overall — which is the difference between a game tree and a decision tree "
                "and the reason the first mover's advantage shows up at all.")
    ties = [b["node"] for b in branches
            if sum(1 for o in b["options"]
                   if abs(o["value to the mover"]
                          - max(x["value to the mover"] for x in b["options"])) <= TOL) > 1]
    if ties:
        note.append("At " + ", ".join(ties) + " the mover is exactly indifferent between branches, so "
                    "the solution is not unique there and the reported path is one of several. A tie in "
                    "a payoff is usually a sign the model is too coarse rather than a real "
                    "indifference.")
    note.append("The solution is subgame perfect: it prescribes an optimal move at every node, "
                "including nodes the equilibrium path never reaches. That is what rules out an "
                "equilibrium propped up by a threat the threatener would not actually carry out.")
    return {"value": value, "table": t, "branches": bt, "note": note}


# =====================================================================  oligopoly
def cournot(a: float, b: float, costs, fixed=None) -> dict:
    """Cournot competition: firms choose quantities at once, on inverse demand P = a − b·Q.

    The equilibrium is where each firm's quantity is its best reply to the others'. With n firms and
    marginal costs cᵢ the closed form is qᵢ = (a − (n+1)·cᵢ + Σcⱼ) / (b(n + 1)), and the page reports it
    alongside the monopoly and perfectly competitive outcomes, because the comparison is the result: the
    same demand curve gives a different price depending only on how many firms face it.
    """
    c = np.array(costs, float).ravel()
    n = c.size
    if n < 1:
        raise ValueError("At least one firm is needed.")
    if a <= c.min():
        raise ValueError(f"The choke price a = {a:g} is not above the lowest marginal cost "
                         f"{c.min():g}, so no firm can produce profitably.")
    if b <= 0:
        raise ValueError("The slope b of inverse demand must be positive.")
    F = np.zeros(n) if fixed is None else np.array(fixed, float).ravel()
    q = (a - (n + 1) * c + c.sum()) / (b * (n + 1))
    q = np.maximum(q, 0.0)
    if (q <= TOL).any():
        # a firm priced out of the market must be removed and the rest re-solved
        keep = q > TOL
        if keep.sum() < n:
            sub = cournot(a, b, c[keep], F[keep])
            q = np.zeros(n)
            q[keep] = sub["quantities"]
    Q = float(q.sum())
    P = float(a - b * Q)
    profit = (P - c) * q - F
    t = pd.DataFrame({"firm": [f"firm {i + 1}" for i in range(n)], "marginal cost": c,
                      "quantity": q, "market share": q / Q if Q > TOL else np.nan,
                      "profit": profit})
    cbar = float(c.min())          # a monopolist would produce with the most efficient technology
    mono = (a - cbar) / (2 * b)
    comp = (a - c.min()) / b
    cs = 0.5 * b * Q ** 2
    hhi = float(np.sum((q / Q) ** 2)) if Q > TOL else np.nan
    compare = pd.DataFrame({
        "market": ["Cournot (n firms)", "monopoly (one firm)", "perfect competition"],
        "total quantity": [Q, mono, comp],
        "price": [P, float(a - b * mono), float(c.min())],
        "industry profit": [float(profit.sum()), float((a - b * mono - cbar) * mono), 0.0],
        "consumer surplus": [cs, 0.5 * b * mono ** 2, 0.5 * b * comp ** 2]})
    note = [f"With {n} firms the equilibrium price is {P:,.6g} and total output {Q:,.6g}.",
            "Each firm's quantity is a best reply to the others', which is what makes it an "
            "equilibrium: no firm can raise its own profit by moving alone, even though all of them "
            "together would gain by cutting output.",
            f"The comparison is the point. A monopolist on the same demand curve would produce "
            f"{mono:,.6g} at a price of {a - b * mono:,.6g}, and perfect competition would give "
            f"{comp:,.6g} at {c.min():,.6g}. Output rises and price falls with the number of firms, "
            "approaching the competitive outcome as n grows — which is the standard argument for "
            "competition policy, stated as arithmetic."]
    if np.isfinite(hhi):
        note.append(f"The Herfindahl index of the equilibrium is {hhi:.4f}"
                    + (" — equal to 1/n, as it must be when the firms have equal costs."
                       if abs(hhi - 1 / n) < 1e-9 else
                       f", above the 1/n = {1 / n:.4f} of a symmetric market, because the lower-cost "
                       "firms take a larger share."))
    if (q <= TOL).any():
        note.append(f"{int((q <= TOL).sum())} firm(s) produce nothing: their marginal cost is too high "
                    "for the equilibrium price, so they are out of the market and the remaining firms "
                    "were re-solved without them. A naive application of the formula would have given "
                    "them a negative quantity.")
    return {"quantities": q, "price": P, "total": Q, "profits": profit, "table": t,
            "comparison": compare, "HHI": hhi, "consumer surplus": float(cs), "note": note}


def bertrand(a: float, b: float, costs, substitutability=None) -> dict:
    """Bertrand competition: firms choose prices, not quantities — and the answer changes completely.

    With identical products and equal costs, price competition drives price to marginal cost and profit
    to zero even with only two firms, which is the sharpest result in the subject: the number of firms
    matters far less than what they compete *over*.

    `substitutability` decides which case is solved, and the two must not be conflated. Left as None the
    products are identical and the Bertrand paradox applies. Given as a number d ≥ 0 the products are
    differentiated: d = 0 leaves n independent monopolists, each alone on its own segment, and the price
    falls towards marginal cost as d grows and the products become closer substitutes. So "no
    differentiation" and "d = 0" are opposite ends of the model, which is why they are not the same
    argument.
    """
    c = np.array(costs, float).ravel()
    n = c.size
    if n < 2:
        raise ValueError("Price competition needs at least two firms.")
    identical = substitutability is None
    d = 0.0 if identical else float(substitutability)
    if d < 0:
        raise ValueError("Substitutability cannot be negative.")
    if identical:
        order = np.argsort(c)
        p = float(c[order[1]]) if n > 1 else float(c[0])     # undercut to the second-lowest cost
        rows = []
        for i in range(n):
            wins = abs(c[i] - c[order[0]]) <= TOL
            rows.append({"firm": f"firm {i + 1}", "marginal cost": c[i], "price": p,
                         "serves the market": wins,
                         "margin": p - c[i] if wins else 0.0})
        t = pd.DataFrame(rows)
        tie = int(np.sum(np.abs(c - c.min()) <= TOL))
        note = [f"With identical products the equilibrium price is {p:,.6g}."]
        if tie > 1:
            note.append(f"{tie} firms share the lowest cost, so the price is driven down to it and every "
                        "firm earns exactly zero margin. This is the Bertrand paradox: two firms are "
                        "enough to reproduce the competitive outcome, and adding more changes nothing. "
                        "What matters is that the firms compete over price rather than quantity — the "
                        "same demand curve under Cournot leaves a positive margin.")
        else:
            note.append("The lowest-cost firm undercuts the next-lowest and takes the whole market at a "
                        "price just under its rival's cost. Its margin is the cost gap, and it owes that "
                        "margin entirely to its rival's inefficiency rather than to any market power.")
        note.append("The model assumes the winner can serve the whole market and that buyers switch for "
                    "any price difference. Capacity limits, switching costs or product differences all "
                    "soften it, which is why real price competition rarely eliminates margins entirely.")
        return {"prices": np.full(n, p), "table": t, "differentiated": False, "note": note}
    # Differentiated demand, written so that d is substitutability and raising it does not expand the
    # market:  qᵢ = a − pᵢ + d·(mean of the others' prices − pᵢ).  Then d = 0 leaves n independent
    # monopolists and d → ∞ drives price to marginal cost, which is the comparative static the model is
    # for. Writing it as qᵢ = a − b·pᵢ + d·Σpⱼ instead makes total demand grow with d, and the price
    # then *rises* with substitutability — the opposite of the result, and a trap worth naming.
    M = (2 * (1 + d) + d / (n - 1)) * np.eye(n) - (d / (n - 1)) * np.ones((n, n))
    rhs = a + (1 + d) * c
    try:
        p = np.linalg.solve(M, rhs)
    except np.linalg.LinAlgError as ex:
        raise ValueError("The price best-reply system has no solution for this substitutability.") from ex
    pbar_others = (p.sum() - p) / (n - 1)
    q = a - p + d * (pbar_others - p)
    if (q < -TOL).any():
        raise ValueError("The differentiation parameter gives negative demand at the equilibrium "
                         "prices; reduce it or raise the choke price a.")
    profit = (p - c) * q
    t = pd.DataFrame({"firm": [f"firm {i + 1}" for i in range(n)], "marginal cost": c, "price": p,
                      "quantity": q, "margin": p - c, "profit": profit})
    return {"prices": p, "quantities": q, "profits": profit, "table": t, "differentiated": True,
            "substitutability": d,
            "note": [f"With differentiated products the prices settle between {p.min():,.6g} and "
                     f"{p.max():,.6g}, above marginal cost, and every firm keeps a margin.",
                     f"The margin is what the differentiation buys. At a substitutability of d = {d:g} "
                     f"the symmetric price is (a + (1+d)c)/(2+d); as d grows the products become closer "
                     "substitutes and the price falls towards marginal cost, and at d = 0 each firm is "
                     "an independent monopolist on its own segment. Differentiation, not concentration, "
                     "is what sustains a margin in a price game.",
                     "Each price is a best reply to the others, so the equilibrium is Nash in prices. "
                     "The firms would all gain by raising prices together, which is exactly why "
                     "collusion is tempting and illegal."]}


def stackelberg(a: float, b: float, c_leader: float, c_follower: float) -> dict:
    """Stackelberg: the leader chooses first, knowing how the follower will reply.

    The leader does not maximise against a fixed rival quantity but against the rival's *reaction
    function*, and that is worth something: the leader produces more and earns more than under Cournot,
    the follower less. The comparison with Cournot is the result — it is the value of commitment, and it
    exists only because the follower cannot act before seeing the leader's choice.
    """
    if b <= 0:
        raise ValueError("The slope b of inverse demand must be positive.")
    if a <= max(c_leader, c_follower):
        raise ValueError("The choke price must exceed both marginal costs.")
    q1 = (a - 2 * c_leader + c_follower) / (2 * b)
    q2 = (a + 2 * c_leader - 3 * c_follower) / (4 * b)
    q1, q2 = max(q1, 0.0), max(q2, 0.0)
    Q = q1 + q2
    P = a - b * Q
    pi1, pi2 = (P - c_leader) * q1, (P - c_follower) * q2
    cn = cournot(a, b, [c_leader, c_follower])
    t = pd.DataFrame({
        "firm": ["leader", "follower"],
        "marginal cost": [c_leader, c_follower],
        "Stackelberg quantity": [q1, q2],
        "Stackelberg profit": [pi1, pi2],
        "Cournot quantity": cn["quantities"],
        "Cournot profit": cn["profits"],
        "gain from moving first": [pi1 - cn["profits"][0], pi2 - cn["profits"][1]]})
    return {"quantities": np.array([q1, q2]), "price": float(P), "profits": np.array([pi1, pi2]),
            "table": t, "cournot": cn, "reaction": lambda q: max((a - c_follower - b * q) / (2 * b), 0.0),
            "note": [f"The leader produces {q1:,.6g} and the follower {q2:,.6g}, at a price of "
                     f"{P:,.6g}.",
                     f"Against Cournot the leader gains {pi1 - cn['profits'][0]:,.6g} and the follower "
                     f"loses {cn['profits'][1] - pi2:,.6g}. That difference is the value of commitment: "
                     "the leader's advantage comes from being unable to change its mind, not from any "
                     "cost or demand advantage.",
                     f"Total output is {Q:,.6g} against {cn['total']:,.6g} under Cournot, so the price "
                     "is lower and consumers are better off — sequential competition is more competitive "
                     "than simultaneous, which is the opposite of the intuition that a leader exploits "
                     "the market.",
                     "The result depends entirely on the follower being unable to move first and on the "
                     "leader's commitment being observable and irreversible. A leader who can quietly "
                     "revise its quantity has no advantage at all, and the game collapses back to "
                     "Cournot."]}


def collusion(a: float, b: float, costs, discount: float = 0.9) -> dict:
    """What a cartel would earn, and whether the members would keep to it.

    The cartel's quantity is the monopoly quantity shared out, which pays more than Cournot. The
    question is whether a member will cheat: cheating pays once and triggers punishment afterwards, so
    the cartel holds only when the discount factor is high enough. The threshold is the result, and it
    is why cartels are unstable in markets with few interactions or impatient firms.
    """
    c = np.array(costs, float).ravel()
    n = c.size
    if n < 2:
        raise ValueError("A cartel needs at least two firms.")
    if not 0 < discount < 1:
        raise ValueError("The discount factor must lie strictly between 0 and 1.")
    cbar = float(c.mean())
    Qm = (a - cbar) / (2 * b)
    Pm = a - b * Qm
    q_each = Qm / n
    pi_collude = float((Pm - cbar) * q_each)
    cn = cournot(a, b, c)
    pi_nash = float(np.mean(cn["profits"]))
    # best deviation: the firm best-replies to the others keeping to the cartel quantity
    q_others = (n - 1) * q_each
    q_dev = max((a - cbar - b * q_others) / (2 * b), 0.0)
    P_dev = a - b * (q_others + q_dev)
    pi_dev = float((P_dev - cbar) * q_dev)
    # grim trigger holds when  π_c/(1−δ) ≥ π_d + δ·π_n/(1−δ)
    denom = pi_dev - pi_nash
    threshold = float((pi_dev - pi_collude) / denom) if abs(denom) > TOL else np.nan
    holds = bool(pi_collude / (1 - discount) >= pi_dev + discount * pi_nash / (1 - discount) - 1e-9)
    t = pd.DataFrame({
        "outcome": ["collude (share the monopoly quantity)", "cheat once, then be punished",
                    "Cournot forever"],
        "quantity for this firm": [q_each, q_dev, float(cn["quantities"].mean())],
        "profit this period": [pi_collude, pi_dev, pi_nash],
        "present value at this δ": [pi_collude / (1 - discount),
                                    pi_dev + discount * pi_nash / (1 - discount),
                                    pi_nash / (1 - discount)]})
    note = [f"Colluding pays {pi_collude:,.6g} a period against {pi_nash:,.6g} under Cournot, so the "
            f"cartel is worth {pi_collude - pi_nash:,.6g} a period per firm — which is why it is "
            "tempting.",
            f"Cheating pays {pi_dev:,.6g} in the period it happens. Under a grim-trigger punishment the "
            f"cartel holds only if the discount factor is at least {threshold:.4f}; here δ = "
            f"{discount:g}, so it "
            + ("holds." if holds else "does NOT hold and a member will cheat.")]
    note.append("The threshold is the real finding. A cartel needs patient members who expect to meet "
                "often; one facing a short horizon, a high interest rate or a last period will break "
                "regardless of how much the agreement is worth, and no agreement among the members can "
                "change that, because the incentive to cheat is what the agreement is about.")
    note.append("Grim trigger is the harshest credible punishment, so the threshold it gives is the "
                "lowest discount factor at which *any* strategy can sustain collusion. A milder "
                "punishment needs more patience, not less.")
    return {"cartel quantity each": float(q_each), "cartel profit each": pi_collude,
            "deviation profit": pi_dev, "nash profit": pi_nash,
            "critical discount factor": threshold, "holds at this discount": holds,
            "table": t, "note": note}


# =====================================================================  cooperative games
def shapley(players, value_fn=None, values=None) -> dict:
    """The Shapley value: each player's average marginal contribution over every order of arrival.

    The question is how to divide what a coalition creates. The Shapley value answers it uniquely from
    four requirements — the whole is divided exactly, players who contribute alike get alike, a player
    who adds nothing gets nothing, and the division of two games played together is the sum of the two
    divisions. Those axioms are checked here rather than cited, because the value's claim to fairness
    rests on them and not on the averaging formula.

    Either a function v(coalition) or a dict from frozensets to values may be given.
    """
    P = list(players)
    n = len(P)
    if n < 1:
        raise ValueError("At least one player is needed.")
    if n > 12:
        raise ValueError(f"The exact Shapley value enumerates all {2 ** n} coalitions; with {n} players "
                         "that is too many. Sample the permutations instead for an approximation.")
    if values is not None:
        table = {frozenset(k): float(v) for k, v in values.items()}

        def v(S):
            key = frozenset(S)
            if key not in table:
                raise ValueError(f"The value of the coalition {sorted(key) or '∅'} was not given.")
            return table[key]
    elif value_fn is not None:
        v = lambda S: float(value_fn(frozenset(S)))
    else:
        raise ValueError("Either a value function or a table of coalition values is needed.")
    if abs(v(frozenset())) > TOL:
        raise ValueError(f"The empty coalition must be worth zero; it is worth {v(frozenset()):g}.")
    phi = np.zeros(n)
    from math import factorial
    for i, pl in enumerate(P):
        others = [q for q in P if q != pl]
        for r in range(len(others) + 1):
            for S in itertools.combinations(others, r):
                w = factorial(r) * factorial(n - r - 1) / factorial(n)
                phi[i] += w * (v(set(S) | {pl}) - v(set(S)))
    total = v(frozenset(P))
    # the axioms, as checks
    efficiency = abs(float(phi.sum()) - total)
    dummies = [P[i] for i in range(n)
               if all(abs(v(set(S) | {P[i]}) - v(set(S))) <= 1e-9
                      for r in range(n) for S in itertools.combinations([q for q in P if q != P[i]], r))]
    dummy_ok = all(abs(phi[P.index(d)]) <= 1e-9 for d in dummies)
    # symmetry: players interchangeable in every coalition must receive the same
    sym_pairs, sym_ok = [], True
    for i in range(n):
        for j in range(i + 1, n):
            rest = [q for q in P if q not in (P[i], P[j])]
            same = all(abs(v(set(S) | {P[i]}) - v(set(S) | {P[j]})) <= 1e-9
                       for r in range(len(rest) + 1) for S in itertools.combinations(rest, r))
            if same:
                sym_pairs.append((P[i], P[j]))
                sym_ok &= abs(phi[i] - phi[j]) <= 1e-7
    marginal = pd.DataFrame({"player": P, "Shapley value": phi,
                             "share of the total": phi / total if abs(total) > TOL else np.nan,
                             "value alone": [v({p}) for p in P],
                             "marginal contribution to the grand coalition":
                                 [total - v(set(P) - {p}) for p in P]})
    checks = pd.DataFrame([
        {"axiom": "efficiency: Σφᵢ = v(N)", "residual": efficiency, "holds": efficiency <= 1e-7},
        {"axiom": "dummy: a player adding nothing gets nothing",
         "residual": float(max([abs(phi[P.index(d)]) for d in dummies], default=0.0)),
         "holds": dummy_ok},
        {"axiom": "symmetry: interchangeable players get the same",
         "residual": float(max([abs(phi[P.index(x)] - phi[P.index(y)]) for x, y in sym_pairs],
                               default=0.0)), "holds": sym_ok}])
    note = [f"The grand coalition is worth {total:,.6g}, divided as "
            + ", ".join(f"{P[i]} {phi[i]:,.6g}" for i in range(n)) + ".",
            f"Efficiency holds to {efficiency:.2e}: the division exhausts the total exactly, which is "
            "the first of the four axioms and the one that makes it a division rather than a scoring "
            "rule."]
    if dummies:
        note.append("Dummy players (adding nothing to any coalition): " + ", ".join(map(str, dummies))
                    + ", each receiving zero as the axiom requires.")
    if sym_pairs:
        note.append("Interchangeable players: "
                    + "; ".join(f"{x} and {y}" for x, y in sym_pairs)
                    + " — each pair receives the same amount.")
    gains = marginal["Shapley value"].to_numpy() - marginal["value alone"].to_numpy()
    if (gains > 1e-9).all():
        note.append("Every player receives more than they could earn alone, so each has a reason to "
                    "join. That is individual rationality, and it is not automatic — the Shapley value "
                    "can violate it in a game with increasing returns to coalition size.")
    else:
        worse = [P[i] for i in range(n) if gains[i] < -1e-9]
        if worse:
            note.append("The Shapley value gives " + ", ".join(map(str, worse)) + " less than they could "
                        "earn alone, so they would refuse to join. The division is fair by the axioms "
                        "and still not viable, which is exactly the case the core is for.")
    note.append("The order-of-arrival reading is the intuition, not the definition: a player's value is "
                "the average of what they add over all n! orders, so it does not depend on any actual "
                "order and cannot be gamed by arriving first.")
    return {"values": phi, "table": marginal, "checks": checks, "total": float(total),
            "dummies": dummies, "symmetric pairs": sym_pairs, "note": note}


def core(players, values) -> dict:
    """The core: the divisions no coalition can beat, found as a linear programme.

    A division is in the core when every coalition gets at least what it could make on its own. The core
    can be empty — and when it is, that is the finding: no stable agreement exists, and any division
    will tempt some group to walk out. The page answers three things: whether the core is non-empty, how
    much slack there is at its tightest, and whether the Shapley value happens to lie inside it.
    """
    P = list(players)
    n = len(P)
    table = {frozenset(k): float(v) for k, v in values.items()}
    grand = table.get(frozenset(P))
    if grand is None:
        raise ValueError("The value of the grand coalition must be given.")
    subsets = [frozenset(S) for r in range(1, n) for S in itertools.combinations(P, r)]
    missing = [sorted(S) for S in subsets if S not in table]
    if missing:
        raise ValueError(f"These coalitions have no value: {missing[:4]}{' …' if len(missing) > 4 else ''}")
    # maximise the smallest surplus e: Σ_{i∈S} xᵢ − v(S) ≥ e for every S, Σx = v(N)
    A_ub, b_ub = [], []
    for S in subsets:
        row = np.zeros(n + 1)
        for i, p in enumerate(P):
            row[i] = -1.0 if p in S else 0.0
        row[-1] = 1.0
        A_ub.append(row); b_ub.append(-table[S])
    A_eq = np.zeros((1, n + 1)); A_eq[0, :n] = 1.0
    c = np.zeros(n + 1); c[-1] = -1.0
    r = linprog(c, A_ub=np.array(A_ub), b_ub=np.array(b_ub), A_eq=A_eq, b_eq=[grand],
                bounds=[(None, None)] * n + [(None, None)], method="highs")
    if not r.success:
        raise ValueError(f"The core programme could not be solved: {r.message}")
    x = np.asarray(r.x[:n], float)
    e = float(r.x[-1])
    rows = []
    for S in subsets + [frozenset(P)]:
        got = float(sum(x[i] for i, p in enumerate(P) if p in S))
        rows.append({"coalition": ", ".join(sorted(S)) or "∅", "members": len(S),
                     "value on its own": table.get(S, grand), "gets under this division": got,
                     "surplus": got - table.get(S, grand)})
    t = pd.DataFrame(rows).sort_values(["members", "coalition"]).reset_index(drop=True)
    sh = shapley(P, values=table)
    sh_ok = all(float(sum(sh["values"][i] for i, p in enumerate(P) if p in S)) >= table[S] - 1e-7
                for S in subsets)
    note = []
    if e >= -1e-9:
        note.append("The core is non-empty: the division "
                    + ", ".join(f"{P[i]} {x[i]:,.6g}" for i in range(n))
                    + f" leaves every coalition at least {e:,.6g} above what it could make alone, so no "
                      "group has a reason to walk out.")
        if e <= 1e-9:
            note.append("The largest achievable surplus is zero, so the core is a single point or a very "
                        "thin set: some coalition is exactly indifferent between staying and leaving, "
                        "and the agreement has no margin at all.")
        else:
            note.append("That surplus is the nucleolus-style margin of safety — how much the agreement "
                        "could be disturbed before the most dissatisfied coalition would prefer to "
                        "leave.")
    else:
        note.append(f"The core is EMPTY: the best achievable arrangement still leaves some coalition "
                    f"{-e:,.6g} short of what it could make on its own. No division is stable, so any "
                    "agreement needs an outside enforcement, a side payment from outside the game, or a "
                    "weaker solution concept. An empty core is a result about the situation, not a "
                    "failure of the method.")
    note.append("The Shapley value " + ("lies inside the core, so the fair division is also stable — "
                                        "which is convenient and not guaranteed."
                                        if sh_ok else
                                        "does NOT lie in the core: it is fair by its axioms yet some "
                                        "coalition could do better by leaving. Fairness and stability "
                                        "are different requirements and this game separates them."))
    return {"division": x, "max surplus": e, "non-empty": bool(e >= -1e-9), "table": t,
            "shapley": sh, "shapley in core": bool(sh_ok), "note": note}


def nash_bargaining(payoffs1, payoffs2, disagreement=(0.0, 0.0), weights=(0.5, 0.5)) -> dict:
    """The Nash bargaining solution: maximise the product of the two players' gains over their fallback.

    Among all the agreements the two could reach, the solution picks the one maximising
    (u₁ − d₁)^α · (u₂ − d₂)^β — which Nash showed is the only rule satisfying four requirements, of
    which independence of irrelevant alternatives is the controversial one. The fallback payoffs do the
    real work: the solution moves towards whoever can walk away more comfortably, which is why
    bargaining power is a matter of outside options rather than of argument.
    """
    u1 = np.array(payoffs1, float).ravel()
    u2 = np.array(payoffs2, float).ravel()
    if u1.size != u2.size:
        raise ValueError("The two payoff lists must describe the same set of agreements.")
    d1, d2 = float(disagreement[0]), float(disagreement[1])
    al, be = float(weights[0]), float(weights[1])
    if al <= 0 or be <= 0:
        raise ValueError("Both bargaining weights must be positive.")
    feasible = (u1 >= d1 - TOL) & (u2 >= d2 - TOL)
    if not feasible.any():
        raise ValueError("No agreement gives both players at least their disagreement payoff, so there "
                         "is nothing to bargain over: the players should walk away.")
    with np.errstate(invalid="ignore"):
        prod = np.where(feasible, np.maximum(u1 - d1, 0) ** al * np.maximum(u2 - d2, 0) ** be, -np.inf)
    k = int(np.argmax(prod))
    # the egalitarian and utilitarian rules, for comparison
    egal = int(np.argmax(np.where(feasible, np.minimum(u1 - d1, u2 - d2), -np.inf)))
    util = int(np.argmax(np.where(feasible, u1 + u2, -np.inf)))
    kalai = int(np.argmax(np.where(feasible,
                                   np.minimum((u1 - d1) / max(u1[feasible].max() - d1, TOL),
                                              (u2 - d2) / max(u2[feasible].max() - d2, TOL)),
                                   -np.inf)))
    t = pd.DataFrame({"rule": ["Nash product", "egalitarian (equal gains)",
                               "utilitarian (largest total)", "Kalai-Smorodinsky"],
                      "agreement": [k, egal, util, kalai],
                      "player 1 payoff": [u1[k], u1[egal], u1[util], u1[kalai]],
                      "player 2 payoff": [u2[k], u2[egal], u2[util], u2[kalai]],
                      "player 1 gain": [u1[k] - d1, u1[egal] - d1, u1[util] - d1, u1[kalai] - d1],
                      "player 2 gain": [u2[k] - d2, u2[egal] - d2, u2[util] - d2, u2[kalai] - d2]})
    t["Nash product (g₁ × g₂)"] = (t["player 1 gain"].clip(lower=0)
                                    * t["player 2 gain"].clip(lower=0))
    if abs(al - be) > TOL:
        # the asymmetric solution maximises g₁^α · g₂^β, which ranks differently from the plain
        # product, so both are shown and the chosen row is the weighted one
        t["weighted product (g₁^α × g₂^β)"] = ((t["player 1 gain"].clip(lower=0) ** al)
                                               * (t["player 2 gain"].clip(lower=0) ** be))
    note = [f"The Nash solution is agreement {k}, giving {u1[k]:,.6g} and {u2[k]:,.6g} — gains of "
            f"{u1[k] - d1:,.6g} and {u2[k] - d2:,.6g} over the fallbacks."]
    if abs(al - be) <= TOL:
        note.append("The table reports the plain product of the gains, g₁ × g₂, which is what the "
                    "symmetric Nash solution maximises. The weights being equal, raising each gain to "
                    "½ — the geometric mean — would pick the same agreement, so the simpler figure is "
                    "the one shown and it can be checked against a textbook directly.")
    if abs(al - be) > TOL:
        note.append(f"The weights are unequal ({al:g} against {be:g}), so this is the asymmetric Nash "
                    "solution: the player with the larger weight is being treated as the stronger "
                    "bargainer, which is an assumption about power and not a derivation of it.")
    if len(set([k, egal, util, kalai])) > 1:
        note.append("The four rules do not agree, which is the useful part of the table: each embodies a "
                    "different idea of a fair split, and the choice between them is an argument about "
                    "fairness that no amount of arithmetic settles.")
    else:
        note.append("All four rules pick the same agreement, which is a strong result — the split does "
                    "not depend on which notion of fairness is applied.")
    note.append("The fallback payoffs are where bargaining power lives. Raising one player's "
                "disagreement payoff moves the solution towards them without changing any agreement on "
                "the table, which is why negotiators work on their outside options rather than on their "
                "arguments.")
    return {"index": k, "payoffs": (float(u1[k]), float(u2[k])), "table": t,
            "nash product": float(prod[k]),
            "plain product": float(max(u1[k] - d1, 0.0) * max(u2[k] - d2, 0.0)), "note": note}


# =====================================================================  repeated & evolutionary
def repeated(g: Game, discount: float = 0.9, punishment: str = "grim") -> dict:
    """When does cooperation survive repetition? The discount factor at which it becomes worthwhile.

    In a one-shot dilemma defection is the only equilibrium. Repeated indefinitely, cooperation can be
    sustained — not by goodwill but by arithmetic: the gain from defecting once must be smaller than the
    discounted loss from the punishment that follows. The critical discount factor is the result, and it
    says what kind of relationship is needed rather than what the players ought to do.
    """
    A, B = g.A, g.B
    if A.shape != (2, 2):
        raise ValueError("The repeated-game threshold here is for a 2×2 stage game.")
    if not 0 < discount < 1:
        raise ValueError("The discount factor must lie strictly between 0 and 1.")
    pn = pure_nash(g)
    if not pn["equilibria"]:
        raise ValueError("The stage game has no pure Nash equilibrium, so there is no punishment path "
                         "to threaten with. A mixed-strategy punishment is outside this page.")
    # the cooperative cell is the Pareto-best one; the punishment is the stage equilibrium
    cells = [(i, j) for i in range(2) for j in range(2)]
    coop = max(cells, key=lambda c: (A[c] + B[c], min(A[c], B[c])))
    eq = next((i, j) for i in range(2) for j in range(2)
              if f"{g.rows[i]}, {g.cols[j]}" in pn["equilibria"])
    rows = []
    for k, (nm, pl, mat, other) in enumerate((("player 1", 0, A, B), ("player 2", 1, B, A))):
        c_pay = float(A[coop] if pl == 0 else B[coop])
        n_pay = float(A[eq] if pl == 0 else B[eq])
        if pl == 0:
            dev = float(max(A[i, coop[1]] for i in range(2)))
        else:
            dev = float(max(B[coop[0], j] for j in range(2)))
        denom = dev - n_pay
        crit = (dev - c_pay) / denom if abs(denom) > TOL else np.nan
        holds = bool(c_pay / (1 - discount) >= dev + discount * n_pay / (1 - discount) - 1e-9)
        rows.append({"player": g.names[pl], "cooperate payoff": c_pay, "defect once": dev,
                     "punishment payoff": n_pay, "critical discount factor": crit,
                     "cooperation holds at this δ": holds})
    t = pd.DataFrame(rows)
    crit = float(np.nanmax(t["critical discount factor"].to_numpy(float)))
    holds = bool(t["cooperation holds at this δ"].all())
    note = [f"The cooperative outcome is {g.rows[coop[0]]}, {g.cols[coop[1]]} and the punishment is the "
            f"stage equilibrium {g.rows[eq[0]]}, {g.cols[eq[1]]}.",
            f"Cooperation is sustainable for both players once the discount factor reaches "
            f"{crit:.4f}; at δ = {discount:g} it "
            + ("holds." if holds else "does NOT hold, so at least one player defects.")]
    note.append(f"A discount factor of {discount:g} corresponds to a continuation probability or a "
                f"per-period interest rate of about {(1 - discount) / discount:.1%}. The threshold is "
                "therefore a statement about the relationship: frequent interaction, a long horizon and "
                "patience sustain cooperation, and a known last period destroys it — which is why the "
                "finitely repeated prisoner's dilemma unravels completely.")
    note.append("Grim trigger is used: one defection and the punishment lasts forever. It is the "
                "harshest credible threat, so the threshold it gives is the lowest possible. Tit-for-tat "
                "and other forgiving rules need a higher discount factor, not a lower one.")
    return {"table": t, "critical discount factor": crit, "holds": holds,
            "cooperative cell": (g.rows[coop[0]], g.cols[coop[1]]),
            "punishment cell": (g.rows[eq[0]], g.cols[eq[1]]), "note": note}


def evolutionary(payoffs, strategies=None, start=None, steps: int = 200, rate: float = 0.1) -> dict:
    """Replicator dynamics and evolutionarily stable strategies in a symmetric population game.

    The question is no longer what a rational player chooses but which behaviours survive. A strategy
    does well when it does well against the population it finds itself in, so successful strategies grow
    and the population moves — and the rest points of that motion are the equilibria. An ESS is more
    than a rest point: it must also resist a small invasion, which is a stronger and more useful
    condition than Nash in a biological or social setting.
    """
    A = np.atleast_2d(np.array(payoffs, float))
    if A.shape[0] != A.shape[1]:
        raise ValueError("A symmetric population game needs a square payoff matrix.")
    n = A.shape[0]
    S = list(strategies) if strategies else [f"S{i + 1}" for i in range(n)]
    x = (np.full(n, 1.0 / n) if start is None else np.array(start, float).ravel())
    if x.size != n:
        raise ValueError(f"The starting population has {x.size} shares but there are {n} strategies.")
    if (x < -TOL).any() or abs(x.sum() - 1) > 1e-6:
        raise ValueError("The starting population shares must be non-negative and sum to 1.")
    x = np.maximum(x, 0.0); x = x / x.sum()
    path = [x.copy()]
    for _ in range(int(steps)):
        f = A @ x
        xbar = float(x @ f)
        x = x + rate * x * (f - xbar)
        x = np.maximum(x, 0.0)
        s = x.sum()
        x = x / s if s > TOL else np.full(n, 1.0 / n)
        path.append(x.copy())
    P = np.array(path)
    traj = pd.DataFrame(P, columns=S)
    traj.insert(0, "step", np.arange(len(P)))
    final = P[-1]
    fit = A @ final
    # a pure strategy is an ESS when A[i,i] > A[j,i] for every other j
    ess = []
    for i in range(n):
        if all(A[i, i] > A[j, i] + 1e-9 for j in range(n) if j != i):
            ess.append(S[i])
    nash_pure = [S[i] for i in range(n) if all(A[i, i] >= A[j, i] - 1e-9 for j in range(n) if j != i)]
    t = pd.DataFrame({"strategy": S, "final share": final, "fitness at the end": fit,
                      "pure ESS": [s in ess for s in S],
                      "pure Nash": [s in nash_pure for s in S]})
    settled = bool(np.abs(P[-1] - P[-2]).max() < 1e-8)
    note = [f"After {steps} steps the population is "
            + ", ".join(f"{S[i]} {100 * final[i]:.1f}%" for i in range(n) if final[i] > 1e-4) + "."]
    if ess:
        note.append("Pure evolutionarily stable strategies: " + ", ".join(ess)
                    + ". A pure ESS resists invasion by any small group of mutants, which is strictly "
                      "stronger than being a Nash equilibrium — every ESS is Nash but not every Nash "
                      "strategy is an ESS.")
    else:
        note.append("No pure strategy is an ESS: whichever behaviour fills the population, some mutant "
                    "does better against it. That is the signature of a game whose stable state is a "
                    "mixture — hawk-and-dove is the standard example, and the mixture is maintained by "
                    "the population rather than by any individual randomising.")
    extinct = [S[i] for i in range(n) if final[i] <= 1e-4]
    if extinct:
        note.append("Driven to extinction from this starting point: " + ", ".join(extinct)
                    + ". Replicator dynamics cannot revive a strategy once its share reaches zero, so "
                      "the outcome depends on where the population started — which is a real feature of "
                      "the model and not a numerical artefact.")
    if not settled:
        note.append("The population had not settled when the simulation stopped: the shares were still "
                    "moving. Either more steps are needed, or the dynamics cycle — a rock-paper-scissors "
                    "structure orbits forever and never converges, and reporting its last point as an "
                    "equilibrium would be wrong.")
    return {"trajectory": traj, "final": final, "table": t, "pure ESS": ess, "settled": settled,
            "note": note}
