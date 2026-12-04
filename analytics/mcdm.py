# ==============================================
# Aetheris Research - v2.0.2 multi-criteria decision
# ==============================================
"""Multi-criteria decision making: a handful of alternatives, several criteria, one ranking.

Goal programming works on a continuous plan. These methods work on a short list — five varieties, four
sites, three technologies — scored on criteria that pull in different directions. The literature holds
dozens of them, and the honest way to present any one is alongside the others, because the methods
disagree, and a ranking that survives every method is a finding while a ranking that holds under only
one is an artefact of the method.

So the engine implements the family and then compares it to itself: the same decision matrix is pushed
through SAW, TOPSIS, VIKOR, PROMETHEE, ELECTRE, WASPAS, COPRAS, MOORA and EDAS, the rankings are set
side by side, Kendall's τ measures the agreement, and the weights are perturbed to see which parts of
the order are stable. One axiom is checked on every method as a test rather than assumed: if one
alternative is at least as good on every criterion and better on one, every method must rank it higher.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

TOL = 1e-12

# Saaty's random-consistency index: the average consistency ratio of randomly filled matrices of each
# order. The judgement matrix is compared against it, because inconsistency should be judged against
# what random answers would produce and not against zero.
SAATY_RI = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49,
            11: 1.51, 12: 1.48, 13: 1.56, 14: 1.57, 15: 1.59}


# =====================================================================  the decision matrix
@dataclass
class Decision:
    """A decision matrix: alternatives down the rows, criteria across the columns."""
    X: np.ndarray
    weights: np.ndarray
    benefit: np.ndarray                        # True where more is better
    alternatives: list
    criteria: list
    note: list = field(default_factory=list)

    @property
    def m(self) -> int:
        return self.X.shape[0]

    @property
    def n(self) -> int:
        return self.X.shape[1]

    def table(self) -> pd.DataFrame:
        t = pd.DataFrame(self.X, index=self.alternatives, columns=self.criteria)
        return t.reset_index(names="alternative")

    def spec(self) -> pd.DataFrame:
        return pd.DataFrame({"criterion": self.criteria, "weight": self.weights,
                             "direction": ["benefit (more is better)" if b else "cost (less is better)"
                                           for b in self.benefit]})


def decision(X, weights=None, benefit=None, alternatives=None, criteria=None) -> Decision:
    """Assemble and check a decision matrix."""
    X = np.atleast_2d(np.array(X, float))        # a copy: pandas 3 hands out read-only views
    if X.ndim != 2 or min(X.shape) < 1:
        raise ValueError("The decision matrix needs at least one alternative and one criterion.")
    m, n = X.shape
    if not np.all(np.isfinite(X)):
        raise ValueError("The decision matrix has missing or infinite values; every alternative must be "
                         "scored on every criterion.")
    w = np.full(n, 1.0 / n) if weights is None else np.array(weights, float).ravel()
    if w.size != n:
        raise ValueError(f"There are {n} criteria but {w.size} weights.")
    if (w < 0).any():
        raise ValueError("A weight cannot be negative.")
    if w.sum() <= TOL:
        raise ValueError("The weights are all zero.")
    w = w / w.sum()
    ben = np.ones(n, bool) if benefit is None else np.array(benefit, bool).ravel()
    if ben.size != n:
        raise ValueError(f"There are {n} criteria but {ben.size} directions.")
    alt = list(alternatives) if alternatives else [f"A{i + 1}" for i in range(m)]
    crt = list(criteria) if criteria else [f"C{j + 1}" for j in range(n)]
    if len(alt) != m or len(crt) != n:
        raise ValueError("The names do not match the shape of the matrix.")
    note = []
    const = [crt[j] for j in range(n) if np.ptp(X[:, j]) <= TOL]
    if const:
        note.append("Every alternative scores the same on " + ", ".join(const) + ", so "
                    + ("that criterion" if len(const) == 1 else "those criteria")
                    + " cannot affect the ranking whatever weight is given. Carrying a criterion that "
                    "does not discriminate inflates the apparent breadth of the analysis and changes "
                    "nothing in it.")
    return Decision(X, w, ben, alt, crt, note)


# =====================================================================  normalisation
def normalise(d: Decision, how: str = "vector") -> pd.DataFrame:
    """Put the criteria on a common scale. The choice of rule changes the ranking, so it is reported.

    'vector' divides by the column's Euclidean norm (TOPSIS's rule); 'linear' divides by the best value
    (SAW's usual rule); 'minmax' maps the column onto [0, 1]; 'sum' divides by the column total.
    """
    X = d.X.astype(float)
    m, n = X.shape
    R = np.zeros_like(X)
    how = str(how).lower()
    for j in range(n):
        col = X[:, j]
        if how == "vector":
            nrm = np.sqrt((col ** 2).sum())
            R[:, j] = col / nrm if nrm > TOL else 0.0
        elif how == "linear":
            if d.benefit[j]:
                R[:, j] = col / col.max() if abs(col.max()) > TOL else 0.0
            else:
                R[:, j] = (col.min() / col) if np.all(np.abs(col) > TOL) else 0.0
        elif how == "minmax":
            rng = col.max() - col.min()
            if rng <= TOL:
                R[:, j] = 1.0
            elif d.benefit[j]:
                R[:, j] = (col - col.min()) / rng
            else:
                R[:, j] = (col.max() - col) / rng
        elif how == "sum":
            s = col.sum()
            R[:, j] = col / s if abs(s) > TOL else 0.0
        else:
            raise ValueError("how must be 'vector', 'linear', 'minmax' or 'sum'.")
    return pd.DataFrame(R, index=d.alternatives, columns=d.criteria)


def _rank(score, higher_is_better: bool = True) -> np.ndarray:
    s = np.asarray(score, float)
    order = (-s) if higher_is_better else s
    return stats.rankdata(order, method="min")


def _result(d: Decision, score, higher: bool, name: str, extra=None, note=None) -> dict:
    r = _rank(score, higher)
    t = pd.DataFrame({"alternative": d.alternatives, "score": np.asarray(score, float), "rank": r})
    t = t.sort_values("rank").reset_index(drop=True)
    best = t["alternative"].iloc[0]
    out = {"method": name, "table": t, "scores": pd.Series(np.asarray(score, float),
                                                           index=d.alternatives),
           "ranks": pd.Series(r, index=d.alternatives), "best": best,
           "note": list(note or [])}
    if extra:
        out.update(extra)
    return out


# =====================================================================  weighting schemes
def entropy_weights(d: Decision) -> dict:
    """Shannon entropy weights: a criterion that spreads the alternatives out carries more information.

    This is an objective scheme — it reads the weights off the matrix and asks the decision maker
    nothing. That is its appeal and its limit: information is not importance. A criterion on which the
    alternatives happen to differ wildly gets a large weight even if nobody cares about it, and a
    decisive criterion on which they happen to be close gets almost none.
    """
    X = d.X.astype(float)
    m, n = X.shape
    P = np.zeros_like(X)
    for j in range(n):
        col = X[:, j] - X[:, j].min() + 1e-12 if (X[:, j] <= 0).any() else X[:, j]
        s = col.sum()
        P[:, j] = col / s if abs(s) > TOL else 1.0 / m
    with np.errstate(divide="ignore", invalid="ignore"):
        E = -np.nansum(np.where(P > 0, P * np.log(P), 0.0), axis=0) / np.log(m) if m > 1 else np.zeros(n)
    div = 1.0 - E
    w = div / div.sum() if div.sum() > TOL else np.full(n, 1.0 / n)
    t = pd.DataFrame({"criterion": d.criteria, "entropy": E, "divergence 1 − E": div, "weight": w})
    note = [f"The weights run from {w.min():.4f} to {w.max():.4f}, the largest on "
            f"{d.criteria[int(np.argmax(w))]}.",
            "Entropy weighting measures how much the alternatives differ on each criterion, not how "
            "much the decision maker cares. It is the right choice when no defensible subjective "
            "weights exist, and the wrong one whenever they do."]
    if (np.ptp(d.X, axis=0) <= TOL).any():
        note.append("A criterion on which every alternative scores alike has zero divergence and so "
                    "zero weight here, which is the scheme behaving correctly.")
    return {"weights": w, "table": t, "note": note}


def critic_weights(d: Decision) -> dict:
    """CRITIC: contrast (the standard deviation) times conflict (how little the criterion correlates).

    The refinement over entropy is the second half. A criterion that duplicates another adds nothing,
    however much it varies, so CRITIC discounts it by its correlation with the rest — which is the right
    treatment for the usual case of several criteria measuring one underlying thing.
    """
    R = normalise(d, "minmax").to_numpy(float)
    n = R.shape[1]
    sd = R.std(axis=0, ddof=1) if R.shape[0] > 1 else np.zeros(n)
    with np.errstate(invalid="ignore"):
        C = np.corrcoef(R, rowvar=False) if n > 1 else np.ones((1, 1))
    C = np.nan_to_num(np.atleast_2d(C), nan=0.0)
    conflict = (1.0 - C).sum(axis=0)
    info = sd * conflict
    w = info / info.sum() if info.sum() > TOL else np.full(n, 1.0 / n)
    t = pd.DataFrame({"criterion": d.criteria, "contrast (sd)": sd, "conflict Σ(1 − r)": conflict,
                      "information": info, "weight": w})
    note = [f"The largest weight goes to {d.criteria[int(np.argmax(w))]}, which combines a wide spread "
            "with little overlap with the other criteria.",
            "CRITIC discounts a criterion that moves with the others, on the ground that it adds no new "
            "information. Where two criteria are nearly the same measurement, entropy weighting counts "
            "the pair twice and CRITIC does not."]
    if n > 1:
        off = C[~np.eye(n, dtype=bool)]
        if np.abs(off).max() > 0.9:
            i, j = np.unravel_index(np.argmax(np.abs(C - np.eye(n))), C.shape)
            note.append(f"{d.criteria[i]} and {d.criteria[j]} correlate at {C[i, j]:+.3f}. At that level "
                        "they are close to the same criterion counted twice, and whether they should "
                        "both be in the analysis is a question for the analyst, not for a weighting "
                        "formula.")
    return {"weights": w, "table": t, "correlation": pd.DataFrame(C, d.criteria, d.criteria),
            "note": note}


def bwm_weights(criteria, best: int, worst: int, best_to_others, others_to_worst) -> dict:
    """Rezaei's Best-Worst Method: two comparison vectors instead of a whole matrix.

    AHP asks for n(n−1)/2 comparisons and most of them are redundant; BWM asks for 2n−3 by comparing
    everything against the best criterion and against the worst. Fewer questions mean less fatigue and,
    in Rezaei's results, more consistent answers. The consistency ratio is derived from the two vectors
    and reported the same way.
    """
    from scipy.optimize import minimize
    crt = list(criteria)
    n = len(crt)
    aB = np.asarray(best_to_others, float).ravel()
    aW = np.asarray(others_to_worst, float).ravel()
    if aB.size != n or aW.size != n:
        raise ValueError(f"Both comparison vectors need one entry per criterion ({n}).")
    if not (0 <= int(best) < n and 0 <= int(worst) < n):
        raise ValueError("The best and worst criteria must be among the criteria.")
    if int(best) == int(worst) and n > 1:
        raise ValueError("The best and the worst criterion cannot be the same one.")

    def obj(z):
        return z[-1]

    cons = []
    for j in range(n):
        if j != int(best):
            cons.append({"type": "ineq",
                         "fun": (lambda z, j=j: z[-1] - abs(z[int(best)] - aB[j] * z[j]))})
        if j != int(worst):
            cons.append({"type": "ineq",
                         "fun": (lambda z, j=j: z[-1] - abs(z[j] - aW[j] * z[int(worst)]))})
    cons.append({"type": "eq", "fun": lambda z: z[:n].sum() - 1.0})
    z0 = np.append(np.full(n, 1.0 / n), 0.1)
    r = minimize(obj, z0, constraints=cons, bounds=[(0, 1)] * n + [(0, None)], method="SLSQP",
                 options={"maxiter": 2000, "ftol": 1e-14})
    w = np.asarray(r.x[:n], float)
    w = w / w.sum()
    xi = float(r.x[-1])
    aBW = float(aB[int(worst)])
    # Rezaei's consistency index: the largest possible ξ for a given a_BW
    ci_table = {1: 0.0, 2: 0.44, 3: 1.0, 4: 1.63, 5: 2.30, 6: 3.0, 7: 3.73, 8: 4.47, 9: 5.23}
    ci = ci_table.get(int(round(aBW)), 5.23)
    cr = xi / ci if ci > TOL else 0.0
    t = pd.DataFrame({"criterion": crt, "best over this": aB, "this over worst": aW, "weight": w})
    note = [f"The weights sum to 1 with the largest, {w.max():.4f}, on {crt[int(np.argmax(w))]}.",
            f"The consistency ratio is {cr:.4f} (ξ* = {xi:.4f} against a consistency index of {ci:.2f} "
            f"for a best-to-worst judgement of {aBW:g}). "
            + ("That is comfortably consistent." if cr <= 0.1 else
               "Above about 0.1 the two comparison vectors are telling different stories and are worth "
               "revisiting with the expert.")]
    note.append(f"BWM needed {2 * n - 3} comparisons here against {n * (n - 1) // 2} for a full AHP "
                "matrix of the same size — the saving is the method's reason for existing, and it grows "
                "quadratically with the number of criteria.")
    return {"weights": w, "table": t, "xi": xi, "consistency ratio": cr, "note": note}


def swara_weights(criteria, comparative) -> dict:
    """SWARA: rank the criteria, then state how much less important each is than the one above it.

    The expert's first task is only to put the criteria in order, which is far easier than assigning
    numbers, and the second is a single ratio per step. The weights follow by recursion. It is the
    lightest of the subjective schemes and the most transparent to a non-specialist.
    """
    crt = list(criteria)
    n = len(crt)
    s = np.asarray(comparative, float).ravel()
    if s.size != n:
        raise ValueError(f"One comparative importance per criterion is needed ({n}); the first is "
                         "ignored because there is nothing above it.")
    if (s[1:] < 0).any():
        raise ValueError("A comparative importance cannot be negative.")
    k = np.ones(n)
    k[1:] = s[1:] + 1.0
    q = np.ones(n)
    for j in range(1, n):
        q[j] = q[j - 1] / k[j]
    w = q / q.sum()
    t = pd.DataFrame({"criterion": crt, "comparative importance sⱼ": s, "coefficient kⱼ = sⱼ + 1": k,
                      "recalculated weight qⱼ": q, "weight": w})
    return {"weights": w, "table": t,
            "note": [f"The criteria were taken in the order given, and the weights fall from "
                     f"{w[0]:.4f} to {w[-1]:.4f}.",
                     "SWARA's weights depend entirely on the order the criteria were put in: the method "
                     "formalises an expert's ranking and adds no information of its own. Changing the "
                     "order changes everything, so the order is the result to defend."]}


# =====================================================================  AHP
def ahp(matrix, criteria=None, method: str = "eigen") -> dict:
    """The analytic hierarchy process: priorities from a matrix of pairwise comparisons.

    Two numbers come out. The priority vector is the principal eigenvector, which is Saaty's answer and
    the one to report. The consistency ratio is the diagnostic, and it is what makes AHP more than a
    questionnaire: a decision maker who says A is twice B, B twice C and A five times C has contradicted
    himself, and the ratio measures by how much against what random answers would give.
    """
    A = np.atleast_2d(np.array(matrix, float))
    n = A.shape[0]
    if A.shape[0] != A.shape[1]:
        raise ValueError("A comparison matrix must be square.")
    if (A <= 0).any():
        raise ValueError("Every entry of a comparison matrix must be positive.")
    crt = list(criteria) if criteria else [f"C{i + 1}" for i in range(n)]
    off = ~np.eye(n, dtype=bool)
    recip = np.abs(A * A.T - 1.0)[off]
    reciprocal = bool(recip.max() <= 1e-6) if n > 1 else True
    if str(method).lower().startswith("eig"):
        ev, V = np.linalg.eig(A)
        i = int(np.argmax(ev.real))
        lam = float(ev.real[i])
        w = np.abs(V[:, i].real)
        w = w / w.sum()
    else:
        w = np.prod(A, axis=1) ** (1.0 / n)         # the geometric-mean (row-average) approximation
        w = w / w.sum()
        lam = float((A @ w / w).mean())
    gm = np.prod(A, axis=1) ** (1.0 / n)
    gm = gm / gm.sum()
    # λmax ≥ n always, with equality only for a perfectly consistent matrix; floating-point error can
    # put it a hair below and turn the index into a small negative number, which reads as nonsense.
    ci = max((lam - n) / (n - 1), 0.0) if n > 2 else 0.0
    ri = SAATY_RI.get(n, 1.59 + 0.01 * (n - 15))
    cr = ci / ri if ri > TOL else 0.0
    t = pd.DataFrame({"criterion": crt, "priority (eigenvector)": w, "priority (geometric mean)": gm,
                      "difference": w - gm})
    note = [f"The priorities run from {w.min():.4f} to {w.max():.4f}, the largest on "
            f"{crt[int(np.argmax(w))]}.",
            f"λmax = {lam:.6f} against n = {n}, so the consistency index is {ci:.4f} and the "
            f"consistency ratio is {cr:.4f}."]
    if n <= 2:
        note.append("A matrix of order two cannot be inconsistent, so the ratio is zero by construction "
                    "and carries no reassurance.")
    elif cr <= 0.1 + 1e-12:
        note.append("Saaty's rule of thumb accepts a ratio up to 0.10, so these judgements are "
                    "consistent enough to use. The threshold is a convention and not a test — it has no "
                    "sampling distribution behind it.")
    else:
        worst = _ahp_worst(A, w, crt)
        note.append(f"The ratio exceeds 0.10, so the judgements contradict one another more than random "
                    "answers would be expected to. The priorities should not be used until they are "
                    f"revisited; the single most inconsistent judgement is {worst}.")
    if not reciprocal:
        note.append("The matrix is not reciprocal: some aᵢⱼ·aⱼᵢ differs from 1. AHP assumes it is, and "
                    "the eigenvector of a non-reciprocal matrix is not a priority vector. This is "
                    "usually a data-entry error.")
    note.append(f"The eigenvector and the geometric-mean approximation differ by at most "
                f"{np.abs(w - gm).max():.5f} here. They coincide exactly when the matrix is perfectly "
                "consistent, and the gap between them is itself a sign of how much inconsistency there "
                "is.")
    return {"weights": w, "priorities": pd.Series(w, index=crt), "table": t, "lambda max": lam,
            "consistency index": ci, "random index": ri, "consistency ratio": cr,
            "acceptable": bool(cr <= 0.1 + 1e-12), "reciprocal": reciprocal,
            "geometric mean": gm, "note": note}


def _ahp_worst(A, w, crt) -> str:
    """Find the judgement that departs most from what the derived priorities imply."""
    n = A.shape[0]
    worst, where = 0.0, (0, 1)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            implied = w[i] / w[j] if w[j] > TOL else np.inf
            dev = abs(np.log(A[i, j] / implied)) if implied > 0 else np.inf
            if dev > worst:
                worst, where = dev, (i, j)
    i, j = where
    return (f"{crt[i]} against {crt[j]}, judged {A[i, j]:.3g} where the derived priorities imply "
            f"{w[i] / w[j]:.3g}")


def ahp_group(matrices, criteria=None) -> dict:
    """Combine several experts' matrices by the geometric mean, which is the only correct average here.

    The arithmetic mean of judgements breaks reciprocity: if one expert says 3 and another says 1/3, the
    arithmetic mean is 1.67 and the reverse comparison averages to the same, so the combined matrix
    contradicts itself. The geometric mean gives 1 both ways, which is the answer the experts' own
    disagreement implies. The page reports the spread between experts as well as the combination,
    because a tight combination of wildly different judgements is not a consensus.
    """
    Ms = [np.atleast_2d(np.asarray(M, float)) for M in matrices]
    if not Ms:
        raise ValueError("At least one matrix is needed.")
    n = Ms[0].shape[0]
    for M in Ms:
        if M.shape != (n, n):
            raise ValueError("Every expert's matrix must have the same size.")
        if (M <= 0).any():
            raise ValueError("Every entry must be positive.")
    crt = list(criteria) if criteria else [f"C{i + 1}" for i in range(n)]
    G = np.exp(np.mean([np.log(M) for M in Ms], axis=0))
    A_mean = np.mean(Ms, axis=0)
    one = ahp(G, crt)
    each = [ahp(M, crt) for M in Ms]
    W = np.column_stack([e["weights"] for e in each])
    spread = pd.DataFrame({"criterion": crt, "combined weight": one["weights"],
                           "lowest expert": W.min(axis=1), "highest expert": W.max(axis=1),
                           "range": W.max(axis=1) - W.min(axis=1)})
    off = ~np.eye(n, dtype=bool)
    arith_breaks = float(np.abs(A_mean * A_mean.T - 1.0)[off].max()) if n > 1 else 0.0
    note = [f"{len(Ms)} experts were combined by the geometric mean of their judgements.",
            "The individual consistency ratios are "
            + ", ".join(f"{e['consistency ratio']:.3f}" for e in each)
            + f", and the combined matrix's is {one['consistency ratio']:.3f}. Combining usually "
              "improves consistency, which is a property of averaging and not evidence that the group "
              "agrees."]
    if arith_breaks > 1e-6:
        note.append(f"Had the arithmetic mean been used instead, reciprocity would have failed by up to "
                    f"{arith_breaks:.3f} — the combined matrix would have said A is x times B and B is "
                    "more than 1/x times A at the same time. That is the reason the geometric mean is "
                    "the only correct average for pairwise comparisons.")
    widest = spread.loc[spread["range"].idxmax()]
    note.append(f"The experts disagree most about {widest['criterion']}, whose weight ranges from "
                f"{widest['lowest expert']:.4f} to {widest['highest expert']:.4f}. A combined weight "
                "hides that spread, so it is reported beside it.")
    return {"weights": one["weights"], "combined matrix": pd.DataFrame(G, crt, crt), "ahp": one,
            "per expert": each, "spread": spread, "note": note}


def fuzzy_ahp(matrix, criteria=None) -> dict:
    """AHP on triangular fuzzy judgements, by Chang's extent analysis.

    An expert who says "about three times as important" is not saying exactly three. A triangular number
    (l, m, u) carries the hedge through the arithmetic, and the result is a weight plus a sense of how
    much the vagueness matters. Each entry is a triple; a crisp number may be given as one value and is
    read as (v, v, v).
    """
    rows = []
    for r in matrix:
        row = []
        for e in r:
            v = np.atleast_1d(np.asarray(e, float)).ravel()
            if v.size == 1:
                row.append((float(v[0]), float(v[0]), float(v[0])))
            elif v.size == 3:
                if not (v[0] <= v[1] <= v[2]):
                    raise ValueError(f"A triangular number must satisfy l ≤ m ≤ u; got {tuple(v)}.")
                row.append((float(v[0]), float(v[1]), float(v[2])))
            else:
                raise ValueError("Each entry must be a number or a triple (l, m, u).")
        rows.append(row)
    n = len(rows)
    if any(len(r) != n for r in rows):
        raise ValueError("The fuzzy comparison matrix must be square.")
    crt = list(criteria) if criteria else [f"C{i + 1}" for i in range(n)]
    L = np.array([[rows[i][j][0] for j in range(n)] for i in range(n)], float)
    M = np.array([[rows[i][j][1] for j in range(n)] for i in range(n)], float)
    U = np.array([[rows[i][j][2] for j in range(n)] for i in range(n)], float)
    # fuzzy synthetic extent: row sums, then divide by the total (reciprocal reverses l and u)
    rs = np.column_stack([L.sum(axis=1), M.sum(axis=1), U.sum(axis=1)])
    tot = rs.sum(axis=0)
    S = np.column_stack([rs[:, 0] / tot[2], rs[:, 1] / tot[1], rs[:, 2] / tot[0]])

    def degree(a, b):
        """V(a ≥ b) for triangular numbers."""
        if a[1] >= b[1]:
            return 1.0
        if b[0] >= a[2]:
            return 0.0
        return float((b[0] - a[2]) / ((a[1] - a[2]) - (b[1] - b[0])))
    d = np.array([min(degree(S[i], S[k]) for k in range(n) if k != i) if n > 1 else 1.0
                  for i in range(n)], float)
    w = d / d.sum() if d.sum() > TOL else np.full(n, 1.0 / n)
    crisp = ahp(M, crt)
    t = pd.DataFrame({"criterion": crt, "S lower": S[:, 0], "S middle": S[:, 1], "S upper": S[:, 2],
                      "minimum degree d": d, "weight": w, "crisp AHP weight": crisp["weights"],
                      "difference": w - crisp["weights"]})
    note = [f"The fuzzy weights run from {w.min():.4f} to {w.max():.4f}, the largest on "
            f"{crt[int(np.argmax(w))]}.",
            f"Against crisp AHP on the middle values the weights differ by up to "
            f"{np.abs(w - crisp['weights']).max():.4f}"
            + (", and the ranking of the criteria is unchanged."
               if np.array_equal(_rank(w), _rank(crisp["weights"]))
               else ", and the ranking of the criteria changes — the vagueness in the judgements is "
                    "doing real work here, which is the case where the fuzzy treatment earns its keep.")]
    if (d <= TOL).any():
        note.append("One or more criteria received a minimum degree of zero, which Chang's method turns "
                    "into a zero weight — it drops a criterion from the analysis entirely. This is a "
                    "known and much-criticised feature of extent analysis, not a property of the data, "
                    "and the crisp weights are the safer report where it happens.")
    return {"weights": w, "table": t, "synthetic extent": S, "degrees": d, "crisp": crisp, "note": note}


def anp(matrix, criteria=None, cap: int = 200) -> dict:
    """The analytic network process: priorities when the criteria depend on one another.

    AHP assumes a hierarchy — criteria influence alternatives and nothing influences the criteria. ANP
    drops that and takes the supermatrix's limit instead, which is where the feedback settles. The
    column-stochastic supermatrix raised to a power converges on it, exactly as a Markov chain converges
    on its stationary distribution.
    """
    W = np.atleast_2d(np.array(matrix, float))
    n = W.shape[0]
    if W.shape[0] != W.shape[1]:
        raise ValueError("A supermatrix must be square.")
    if (W < 0).any():
        raise ValueError("A supermatrix cannot have negative entries.")
    crt = list(criteria) if criteria else [f"C{i + 1}" for i in range(n)]
    cs = W.sum(axis=0)
    if np.abs(cs - 1).max() > 1e-6:
        W = W / np.where(cs > TOL, cs, 1.0)        # make it column-stochastic, as ANP requires
        normalised = True
    else:
        normalised = False
    P = W.copy()
    hist = []
    for k in range(1, int(cap) + 1):
        P_new = P @ W
        shift = float(np.abs(P_new - P).max())
        hist.append({"power": k + 1, "largest change": shift})
        P = P_new
        if shift <= 1e-12:
            break
    lim = P[:, 0] if np.abs(P - P[:, [0]]).max() <= 1e-6 else P.mean(axis=1)
    w = lim / lim.sum() if lim.sum() > TOL else np.full(n, 1.0 / n)
    note = [f"The supermatrix converged after {len(hist)} multiplications; the limit priorities run from "
            f"{w.min():.4f} to {w.max():.4f}.",
            "The limit matrix is where the feedback between criteria settles. Reading the priorities off "
            "the supermatrix itself instead would answer a different question — one round of influence "
            "rather than all of it."]
    if normalised:
        note.append("The columns did not sum to 1, so they were normalised. ANP requires a "
                    "column-stochastic supermatrix, and an unnormalised one either diverges or "
                    "collapses towards zero.")
    if np.abs(P - P[:, [0]]).max() > 1e-6:
        note.append("The columns of the limit matrix differ, which means the network is not irreducible: "
                    "the priorities depend on where the influence starts. The average over the columns "
                    "is reported, and the structure of the network is worth re-examining.")
    return {"weights": w, "priorities": pd.Series(w, index=crt),
            "limit matrix": pd.DataFrame(P, crt, crt),
            "convergence": pd.DataFrame(hist), "note": note}


def dematel(matrix, criteria=None, threshold=None) -> dict:
    """DEMATEL: which criteria drive the others, from a matrix of direct influences.

    Pairwise comparison says how important each criterion is. DEMATEL asks a different question — which
    of them causes which — and separates the drivers from the driven. The total-relation matrix sums
    influence over every path, not only the direct ones, and the prominence (D + R) and relation (D − R)
    coordinates place each criterion in a cause-and-effect map.
    """
    A = np.atleast_2d(np.array(matrix, float))   # a copy: the diagonal is cleared below
    n = A.shape[0]
    if A.shape[0] != A.shape[1]:
        raise ValueError("A direct-influence matrix must be square.")
    np.fill_diagonal(A, 0.0)                     # a criterion does not influence itself
    if (A < 0).any():
        raise ValueError("An influence cannot be negative.")
    crt = list(criteria) if criteria else [f"C{i + 1}" for i in range(n)]
    s = max(A.sum(axis=1).max(), A.sum(axis=0).max())
    if s <= TOL:
        raise ValueError("The influence matrix is all zeros.")
    N = A / s
    I = np.eye(n)
    T = N @ np.linalg.inv(I - N)                 # the sum of the geometric series N + N² + N³ + …
    # Check it directly by summing the series, because the inverse is where a sign slip hides.
    S, P = np.zeros((n, n)), N.copy()
    for _ in range(400):
        S = S + P
        P = P @ N
        if np.abs(P).max() < 1e-15:
            break
    series_gap = float(np.abs(T - S).max())
    D = T.sum(axis=1)
    R = T.sum(axis=0)
    thr = float(T.mean()) if threshold is None else float(threshold)
    rel = pd.DataFrame({"criterion": crt, "influence given D": D, "influence received R": R,
                        "prominence D + R": D + R, "relation D − R": D - R,
                        "role": ["cause (a driver)" if v > 0 else "effect (driven)" for v in (D - R)]})
    links = [{"from": crt[i], "to": crt[j], "total influence": float(T[i, j])}
             for i in range(n) for j in range(n) if i != j and T[i, j] > thr]
    note = [f"The total-relation matrix sums influence over every path. Its own check: the closed form "
            f"N(I − N)⁻¹ and the summed series N + N² + … agree to {series_gap:.2e}.",
            "Drivers (D − R above zero): " + (", ".join(rel.loc[rel['relation D − R'] > 0, 'criterion'])
                                               or "none") + ". These are where an intervention "
            "propagates; the criteria on the other side mostly register what happens elsewhere.",
            f"The most prominent criterion overall is {rel.loc[rel['prominence D + R'].idxmax(), 'criterion']}, "
            "which is the one most entangled with the rest — prominence says involvement, not importance."]
    if not links:
        note.append(f"No influence exceeds the threshold of {thr:.4f}, so the map has no arrows. A lower "
                    "threshold shows more structure at the cost of showing noise.")
    return {"normalised": pd.DataFrame(N, crt, crt), "total relation": pd.DataFrame(T, crt, crt),
            "table": rel, "links": pd.DataFrame(links), "threshold": thr,
            "series check": series_gap, "note": note}


# =====================================================================  the ranking methods
def saw(d: Decision, how: str = "linear") -> dict:
    """Simple additive weighting: normalise, multiply by the weights, add up."""
    R = normalise(d, how).to_numpy(float)
    score = R @ d.weights
    return _result(d, score, True, "SAW",
                   {"normalised": normalise(d, how)},
                   [f"{d.alternatives[int(np.argmax(score))]} scores highest at {score.max():.6f}.",
                    "SAW assumes the criteria are additive and compensatory: a poor score on one can be "
                    "bought off by a good score on another. Where a criterion is a requirement rather "
                    "than a preference — a minimum protein content, a legal limit — that assumption is "
                    "wrong and the criterion belongs in the constraints, not the weights."])


def topsis(d: Decision) -> dict:
    """TOPSIS: rank by closeness to the ideal and distance from the worst.

    The idea is geometric. Build the best imaginable alternative out of the best score on every
    criterion, and the worst imaginable out of the worst, then measure each real alternative's distance
    from both. The index is the share of the total distance taken by the gap from the worst, so 1 is the
    ideal and 0 the anti-ideal.
    """
    R = normalise(d, "vector").to_numpy(float)
    V = R * d.weights
    best = np.where(d.benefit, V.max(axis=0), V.min(axis=0))
    worst = np.where(d.benefit, V.min(axis=0), V.max(axis=0))
    dp = np.sqrt(((V - best) ** 2).sum(axis=1))
    dm = np.sqrt(((V - worst) ** 2).sum(axis=1))
    denom = dp + dm
    score = np.where(denom > TOL, dm / np.where(denom > TOL, denom, 1.0), 0.0)
    t = pd.DataFrame({"alternative": d.alternatives, "distance to the ideal": dp,
                      "distance to the anti-ideal": dm, "closeness": score})
    note = [f"{d.alternatives[int(np.argmax(score))]} is closest to the ideal with "
            f"{score.max():.6f}.",
            "The ideal is assembled from the best score on each criterion and usually belongs to no "
            "alternative at all; the ranking is by resemblance to something that does not exist, which "
            "is the method's strength and the reason its ranking can change when an alternative is "
            "added or removed."]
    if score.max() >= 1 - 1e-9:
        note.append("One alternative scores exactly 1, which means it holds the best value on every "
                    "criterion. The decision needed no method.")
    return _result(d, score, True, "TOPSIS",
                   {"detail": t, "ideal": pd.Series(best, index=d.criteria),
                    "anti-ideal": pd.Series(worst, index=d.criteria)}, note)


def _fuzzy_topsis_core(X, W, ben):
    """Chen's fuzzy TOPSIS on triangular numbers: linear normalisation, then vertex distances."""
    m, n, _ = X.shape
    R = np.zeros_like(X)
    for j in range(n):
        if ben[j]:
            c = X[:, j, 2].max()
            R[:, j, :] = X[:, j, :] / (c if abs(c) > TOL else 1.0)
        else:
            a = X[:, j, 0].min()
            R[:, j, 0] = a / np.where(np.abs(X[:, j, 2]) > TOL, X[:, j, 2], 1.0)
            R[:, j, 1] = a / np.where(np.abs(X[:, j, 1]) > TOL, X[:, j, 1], 1.0)
            R[:, j, 2] = a / np.where(np.abs(X[:, j, 0]) > TOL, X[:, j, 0], 1.0)
    V = R * W[None, :, :]

    def vertex(a, b):
        return np.sqrt(((a - b) ** 2).sum(axis=-1) / 3.0)
    dp = vertex(V, np.ones((n, 3))[None, :, :]).sum(axis=1)
    dm = vertex(V, np.zeros((n, 3))[None, :, :]).sum(axis=1)
    score = dm / np.where(dp + dm > TOL, dp + dm, 1.0)
    return score, dp, dm, V


def fuzzy_topsis(matrix, weights, benefit=None, alternatives=None, criteria=None) -> dict:
    """TOPSIS where each score is a triangular number (l, m, u), with vertex distances.

    Scores given by a panel are rarely single numbers — "between 6 and 8, most likely 7" is the usual
    form. Carrying the triple through to the distance calculation keeps the hedge in the answer instead
    of averaging it away at the start.

    The comparison reported is against this same method run on the middle values alone, which isolates
    the effect of the vagueness. Comparing it against ordinary TOPSIS instead would not: Chen's method
    normalises linearly and measures from a fixed ideal of 1, while Hwang and Yoon's normalises by the
    Euclidean norm and measures from the best value actually attained, so those two differ even when
    every triple collapses to a point — and blaming that difference on the vagueness would be wrong.
    """
    X = np.array(matrix, float)
    if X.ndim != 3 or X.shape[2] != 3:
        raise ValueError("The fuzzy matrix must be alternatives × criteria × 3, each entry (l, m, u).")
    m, n, _ = X.shape
    if (X[:, :, 0] > X[:, :, 1] + 1e-12).any() or (X[:, :, 1] > X[:, :, 2] + 1e-12).any():
        raise ValueError("Every entry must satisfy l ≤ m ≤ u.")
    W = np.array(weights, float)
    if W.ndim == 1:
        W = np.column_stack([W, W, W])
    if W.shape != (n, 3):
        raise ValueError("The weights must be one number or one triple per criterion.")
    ben = np.ones(n, bool) if benefit is None else np.asarray(benefit, bool).ravel()
    if ben.size != n:
        raise ValueError(f"There are {n} criteria but {ben.size} directions.")
    alt = list(alternatives) if alternatives else [f"A{i + 1}" for i in range(m)]
    crt = list(criteria) if criteria else [f"C{j + 1}" for j in range(n)]
    score, dp, dm, V = _fuzzy_topsis_core(X, W, ben)
    mid = np.stack([X[:, :, 1]] * 3, axis=2)
    mid_w = np.column_stack([W[:, 1]] * 3)
    sharp, _, _, _ = _fuzzy_topsis_core(mid, mid_w, ben)
    t = pd.DataFrame({"alternative": alt, "distance to the ideal": dp,
                      "distance to the anti-ideal": dm, "closeness": score,
                      "closeness on the middle values alone": sharp,
                      "rank": _rank(score)}).sort_values("rank").reset_index(drop=True)
    width = float(np.mean(X[:, :, 2] - X[:, :, 0]))
    same = bool(np.array_equal(_rank(score), _rank(sharp)))
    hwang = topsis(decision(X[:, :, 1], W[:, 1], ben, alt, crt))
    note = [f"{t['alternative'].iloc[0]} ranks first with a closeness of {score.max():.6f}.",
            "Distances are vertex distances between triangular numbers, which keeps the arithmetic in "
            "the fuzzy domain until the last step."]
    if width <= 1e-12:
        note.append("Every triple is a single point, so this is Chen's method applied to crisp data and "
                    "the vagueness plays no part in the result.")
    elif same:
        note.append(f"Run on the middle values alone the same method gives the same ranking, so the "
                    f"vagueness — an average spread of {width:,.4g} across the matrix — does not change "
                    "the decision. Worth saying plainly, because it means the simpler analysis would "
                    "have served.")
    else:
        note.append(f"Run on the middle values alone the same method gives a DIFFERENT ranking. The "
                    f"vagueness, an average spread of {width:,.4g}, is deciding the outcome here, so "
                    "the width of the triples is as much a result as the ranking and belongs in the "
                    "report with it.")
    note.append("Ordinary TOPSIS on the middle values ranks "
                + ", ".join(hwang["table"]["alternative"].astype(str))
                + ". Where that differs, the cause is the normalisation and the choice of ideal, not "
                  "the fuzziness: Chen measures from a fixed ideal of 1 after a linear normalisation, "
                  "Hwang and Yoon from the best value attained after a Euclidean one.")
    return {"method": "fuzzy TOPSIS", "table": t, "scores": pd.Series(score, index=alt),
            "ranks": pd.Series(_rank(score), index=alt), "best": t["alternative"].iloc[0],
            "crisp": hwang, "middle only": pd.Series(sharp, index=alt),
            "average spread": width, "vagueness changes the ranking": not same, "note": note}


def vikor(d: Decision, v: float = 0.5) -> dict:
    """VIKOR: a compromise ranking, balancing the group's regret against the worst individual regret.

    S is the weighted sum of each alternative's shortfall from the best — the group's view. R is the
    largest single shortfall — the worst-treated criterion's view. Q mixes them, and v is the mix: 0.5
    is the usual compromise, 1 is pure group utility, 0 pure veto. The method also tests whether its own
    winner is sound, and that test is the reason to prefer it over TOPSIS where it applies.
    """
    X = d.X.astype(float)
    m, n = X.shape
    if not 0 <= v <= 1:
        raise ValueError("v must lie between 0 and 1.")
    best = np.where(d.benefit, X.max(axis=0), X.min(axis=0))
    worst = np.where(d.benefit, X.min(axis=0), X.max(axis=0))
    rng = best - worst
    gap = np.where(np.abs(rng) > TOL, (best - X) / np.where(np.abs(rng) > TOL, rng, 1.0), 0.0)
    S = (d.weights * gap).sum(axis=1)
    R = (d.weights * gap).max(axis=1)
    def mix(a):
        lo, hi = a.min(), a.max()
        return np.where(abs(hi - lo) > TOL, (a - lo) / (hi - lo if abs(hi - lo) > TOL else 1.0), 0.0)
    Q = v * mix(S) + (1 - v) * mix(R)
    t = pd.DataFrame({"alternative": d.alternatives, "S (group regret)": S,
                      "R (worst regret)": R, "Q": Q, "rank by S": _rank(S, False),
                      "rank by R": _rank(R, False), "rank by Q": _rank(Q, False)})
    t = t.sort_values("rank by Q").reset_index(drop=True)
    # VIKOR's two acceptance conditions
    order = t["alternative"].tolist()
    q = t["Q"].to_numpy(float)
    dq = 1.0 / (m - 1) if m > 1 else 0.0
    c1 = bool(len(q) > 1 and (q[1] - q[0]) >= dq)
    c2 = bool(len(q) > 1 and (t["rank by S"].iloc[0] == 1 or t["rank by R"].iloc[0] == 1))
    note = [f"The compromise ranking puts {order[0]} first (Q = {q[0]:.6f}) with v = {v:g}."]
    if c1 and c2:
        note.append(f"Both of VIKOR's conditions hold: the lead over the runner-up is at least "
                    f"DQ = {dq:.4f}, and the winner also leads on S or on R. The single winner can be "
                    "proposed as such.")
    else:
        if not c1:
            tied = [order[i] for i in range(len(q)) if q[i] - q[0] < dq]
            note.append(f"The acceptable-advantage condition fails: {', '.join(tied)} are within "
                        f"DQ = {dq:.4f} of each other and must be reported as a set of compromise "
                        "solutions, not a winner and the rest. Most applications of VIKOR skip this "
                        "test and announce a winner anyway.")
        if not c2:
            note.append("The acceptable-stability condition fails: the winner on Q leads on neither S "
                        "nor R, so its position depends on the value of v. The ranking should be shown "
                        "for several values of v before anything is concluded from it.")
    note.append("S and R answer different questions — the total shortfall and the worst single "
                "shortfall — and v decides which matters more. Reporting Q without v is reporting half "
                "the result.")
    out = _result(d, Q, False, "VIKOR", {"detail": t, "v": v, "DQ": dq,
                                         "acceptable advantage": c1, "acceptable stability": c2}, note)
    return out


def promethee(d: Decision, preference: str = "linear", p=None, q=None) -> dict:
    """PROMETHEE I and II: outranking by pairwise preference flows.

    Instead of scoring alternatives against an ideal, every pair is compared on every criterion and a
    preference function turns each difference into a degree between 0 and 1. The positive flow is how
    much an alternative outranks the others, the negative flow how much it is outranked. PROMETHEE II
    subtracts them for a complete ranking; PROMETHEE I keeps them apart and leaves pairs incomparable
    where the two flows disagree — which is a more honest answer than a forced order.
    """
    X = d.X.astype(float)
    m, n = X.shape
    pref = str(preference).lower()
    rng = np.ptp(X, axis=0)
    p_ = np.where(rng > TOL, rng, 1.0) if p is None else np.asarray(p, float).ravel()
    q_ = np.zeros(n) if q is None else np.asarray(q, float).ravel()
    if p_.size != n or q_.size != n:
        raise ValueError("The preference and indifference thresholds need one value per criterion.")
    if (q_ > p_ + TOL).any():
        raise ValueError("An indifference threshold cannot exceed its preference threshold.")
    P = np.zeros((m, m))
    for j in range(n):
        col = X[:, j] if d.benefit[j] else -X[:, j]
        diff = col[:, None] - col[None, :]
        if pref == "usual":
            Pj = (diff > TOL).astype(float)
        elif pref == "ushape":
            Pj = (diff > q_[j]).astype(float)
        elif pref == "vshape":
            Pj = np.clip(diff / p_[j], 0, 1)
        elif pref == "linear":
            Pj = np.clip((diff - q_[j]) / max(p_[j] - q_[j], TOL), 0, 1)
        elif pref == "level":
            Pj = np.where(diff > p_[j], 1.0, np.where(diff > q_[j], 0.5, 0.0))
        elif pref == "gaussian":
            s = max(p_[j] / 2, TOL)
            Pj = np.where(diff > 0, 1 - np.exp(-(diff ** 2) / (2 * s ** 2)), 0.0)
        else:
            raise ValueError("preference must be 'usual', 'ushape', 'vshape', 'linear', 'level' or "
                             "'gaussian'.")
        np.fill_diagonal(Pj, 0.0)
        P += d.weights[j] * Pj
    plus = P.sum(axis=1) / (m - 1) if m > 1 else np.zeros(m)
    minus = P.sum(axis=0) / (m - 1) if m > 1 else np.zeros(m)
    net = plus - minus
    t = pd.DataFrame({"alternative": d.alternatives, "φ⁺ (outranks)": plus,
                      "φ⁻ (outranked)": minus, "φ net": net, "rank (PROMETHEE II)": _rank(net)})
    t = t.sort_values("rank (PROMETHEE II)").reset_index(drop=True)
    # PROMETHEE I: a partial order, with incomparable pairs
    pairs = []
    for i in range(m):
        for k in range(i + 1, m):
            if plus[i] >= plus[k] - TOL and minus[i] <= minus[k] + TOL and \
               (plus[i] > plus[k] + TOL or minus[i] < minus[k] - TOL):
                rel = f"{d.alternatives[i]} outranks {d.alternatives[k]}"
            elif plus[k] >= plus[i] - TOL and minus[k] <= minus[i] + TOL and \
                 (plus[k] > plus[i] + TOL or minus[k] < minus[i] - TOL):
                rel = f"{d.alternatives[k]} outranks {d.alternatives[i]}"
            elif abs(plus[i] - plus[k]) <= TOL and abs(minus[i] - minus[k]) <= TOL:
                rel = "indifferent"
            else:
                rel = "incomparable"
            pairs.append({"pair": f"{d.alternatives[i]} vs {d.alternatives[k]}", "relation": rel})
    pt = pd.DataFrame(pairs)
    inc = int((pt["relation"] == "incomparable").sum()) if len(pt) else 0
    note = [f"PROMETHEE II ranks {t['alternative'].iloc[0]} first with a net flow of "
            f"{t['φ net'].iloc[0]:+.6f}, using the {pref} preference function."]
    if inc:
        note.append(f"PROMETHEE I leaves {inc} of the {len(pt)} pairs incomparable: one alternative "
                    "outranks more of the field while being more heavily outranked itself. The complete "
                    "ranking of PROMETHEE II resolves that by subtraction, which is a convention rather "
                    "than a discovery — reporting the incomparability is the more faithful answer.")
    else:
        note.append("No pair is incomparable, so PROMETHEE I's partial order is already complete and "
                    "PROMETHEE II adds nothing but a number. That agreement is a point in the "
                    "ranking's favour.")
    note.append("The thresholds are part of the model, not a technicality: q is the difference too small "
                "to care about and p the difference beyond which preference is total. Both should come "
                "from the decision maker, and the ranking should be shown to be stable against them.")
    return _result(d, net, True, "PROMETHEE II",
                   {"detail": t, "preference matrix": pd.DataFrame(P, d.alternatives, d.alternatives),
                    "partial order": pt, "incomparable pairs": inc}, note)


def electre(d: Decision, c_threshold: float = 0.7, d_threshold: float = 0.3) -> dict:
    """ELECTRE I: concordance and discordance, and the outranking kernel.

    ELECTRE does not score. It asks, for each ordered pair, how much of the weight supports the claim
    that one outranks the other (concordance) and how badly that claim fails on its worst criterion
    (discordance). Pairs passing both thresholds form a graph, and the kernel — the alternatives nothing
    in the graph outranks — is the answer: a shortlist rather than a ranking, which is the right output
    when the criteria are not commensurable.
    """
    X = d.X.astype(float)
    m, n = X.shape
    rng = np.ptp(X, axis=0)
    C = np.zeros((m, m)); D = np.zeros((m, m))
    for i in range(m):
        for k in range(m):
            if i == k:
                continue
            better = np.array([(X[i, j] >= X[k, j]) if d.benefit[j] else (X[i, j] <= X[k, j])
                               for j in range(n)])
            C[i, k] = d.weights[better].sum()
            worse = []
            for j in range(n):
                gap = (X[k, j] - X[i, j]) if d.benefit[j] else (X[i, j] - X[k, j])
                if gap > 0 and rng[j] > TOL:
                    worse.append(gap / rng[j])
            D[i, k] = max(worse) if worse else 0.0
    out = (C >= c_threshold) & (D <= d_threshold)
    np.fill_diagonal(out, False)
    dominated = out.any(axis=0)
    kernel = [d.alternatives[i] for i in range(m) if not dominated[i]]
    score = out.sum(axis=1).astype(float) - out.sum(axis=0)
    t = pd.DataFrame({"alternative": d.alternatives, "outranks": out.sum(axis=1),
                      "outranked by": out.sum(axis=0), "net": score,
                      "in the kernel": [a in kernel for a in d.alternatives]})
    note = [f"With a concordance threshold of {c_threshold:g} and a discordance threshold of "
            f"{d_threshold:g}, the kernel is " + (", ".join(kernel) if kernel else "empty") + "."]
    if len(kernel) == m:
        note.append("Every alternative is in the kernel, which means no pair cleared both thresholds. "
                    "The thresholds are too demanding to say anything; lower the concordance or raise "
                    "the discordance until the graph has edges.")
    elif len(kernel) == 1:
        note.append("A kernel of one is as decisive as ELECTRE I gets, and stronger than a first place "
                    "in a scoring method: nothing in the set outranks it on this evidence.")
    else:
        note.append(f"The kernel holds {len(kernel)} alternatives, and ELECTRE I does not rank within "
                    "it. That is the method being careful rather than unhelpful — the members are not "
                    "comparable on these criteria, and forcing an order would invent information.")
    note.append("The thresholds are the whole model here and a ranking that changes with them is no "
                "ranking. They should be reported with the result and varied before it is trusted.")
    return _result(d, score, True, "ELECTRE I",
                   {"concordance": pd.DataFrame(C, d.alternatives, d.alternatives),
                    "discordance": pd.DataFrame(D, d.alternatives, d.alternatives),
                    "outranking": pd.DataFrame(out, d.alternatives, d.alternatives),
                    "kernel": kernel, "detail": t}, note)


def waspas(d: Decision, lam: float = 0.5) -> dict:
    """WASPAS: a weighted sum and a weighted product, mixed by λ.

    The sum forgives a bad score that is offset elsewhere; the product does not, because a near-zero
    factor drags the whole product down. Mixing them is a way of taking a position between full
    compensation and none, and λ is that position.
    """
    R = normalise(d, "linear").to_numpy(float)
    wsm = R @ d.weights
    with np.errstate(divide="ignore", invalid="ignore"):
        wpm = np.exp((d.weights * np.log(np.where(R > TOL, R, TOL))).sum(axis=1))
    q = lam * wsm + (1 - lam) * wpm
    t = pd.DataFrame({"alternative": d.alternatives, "WSM part": wsm, "WPM part": wpm, "Q": q})
    note = [f"λ = {lam:g} puts {100 * lam:.0f}% of the weight on the additive part.",
            "The two parts disagree where an alternative is uneven: the sum rewards a high total and "
            "the product punishes a weak link. Comparing the columns shows which alternatives owe their "
            "position to compensation."]
    flip = np.array_equal(_rank(wsm), _rank(wpm))
    if not flip:
        note.append("The additive and multiplicative parts give different rankings, so λ is deciding "
                    "the outcome. It should be set deliberately and the result shown across its range.")
    return _result(d, q, True, "WASPAS", {"detail": t, "lambda": lam}, note)


def copras(d: Decision) -> dict:
    """COPRAS: the benefit sum weighed against the cost sum, as a proportion of the best.

    The output is on a scale a non-specialist can read: the best alternative scores 100 and the others
    are a percentage of it, which answers "how much worse?" and not only "which is better?".
    """
    R = normalise(d, "sum").to_numpy(float)
    V = R * d.weights
    S_plus = V[:, d.benefit].sum(axis=1) if d.benefit.any() else np.zeros(d.m)
    S_minus = V[:, ~d.benefit].sum(axis=1) if (~d.benefit).any() else np.zeros(d.m)
    if (~d.benefit).any() and S_minus.sum() > TOL:
        # Qᵢ = S⁺ᵢ + (S⁻min · Σ S⁻) / (S⁻ᵢ · Σ (S⁻min / S⁻)) — the cost side enters inversely, so an
        # alternative with small costs gains, and the scaling keeps Σ Q equal to Σ S⁺ + Σ S⁻.
        Sm = np.where(S_minus > TOL, S_minus, TOL)
        Q = S_plus + (S_minus.min() * Sm.sum()) / (Sm * np.sum(S_minus.min() / Sm))
    else:
        Q = S_plus.copy()
    U = 100.0 * Q / Q.max() if Q.max() > TOL else np.zeros(d.m)
    t = pd.DataFrame({"alternative": d.alternatives, "S⁺ (benefits)": S_plus,
                      "S⁻ (costs)": S_minus, "Q": Q, "utility %": U})
    return _result(d, U, True, "COPRAS", {"detail": t},
                   [f"{d.alternatives[int(np.argmax(U))]} scores 100% and the rest follow as a "
                    f"percentage of it, down to {U.min():.2f}%.",
                    "Reporting the gap as a percentage is COPRAS's practical contribution: a ranking "
                    "says which to choose, and the percentage says whether the choice matters."])


def moora(d: Decision) -> dict:
    """MOORA: the ratio system and the reference-point approach, side by side.

    Two answers from one normalisation. The ratio system subtracts the weighted cost criteria from the
    weighted benefit ones, which is compensatory; the reference-point approach minimises the largest
    weighted gap from the ideal, which is not. Where they disagree, the alternative in question is
    uneven across the criteria, and that is worth knowing before choosing it.
    """
    R = normalise(d, "vector").to_numpy(float)
    V = R * d.weights
    y = V[:, d.benefit].sum(axis=1) - V[:, ~d.benefit].sum(axis=1)
    ref = np.where(d.benefit, V.max(axis=0), V.min(axis=0))
    tche = np.abs(V - ref).max(axis=1)
    t = pd.DataFrame({"alternative": d.alternatives, "ratio system y": y,
                      "rank by ratio": _rank(y), "reference-point gap": tche,
                      "rank by reference point": _rank(tche, False)})
    agree = bool(np.array_equal(_rank(y), _rank(tche, False)))
    note = [f"The ratio system puts {d.alternatives[int(np.argmax(y))]} first; the reference-point "
            f"approach puts {d.alternatives[int(np.argmin(tche))]} first.",
            ("The two agree throughout, which is a point in the ranking's favour."
             if agree else
             "They disagree, which happens when an alternative wins on the total while being weakest "
             "somewhere: the ratio system allows the trade and the reference point does not.")]
    return _result(d, y, True, "MOORA", {"detail": t, "reference point ranks": _rank(tche, False),
                                         "methods agree": agree}, note)


def edas(d: Decision) -> dict:
    """EDAS: distance from the average solution, not from the ideal.

    Where TOPSIS measures against the best and worst imaginable, EDAS measures against the mean, and
    counts only how far above it (desirable) and below it (undesirable) each alternative falls. That
    makes it stable when one extreme alternative would otherwise stretch the whole scale, which is the
    case TOPSIS handles worst.
    """
    X = d.X.astype(float)
    av = X.mean(axis=0)
    pda = np.zeros_like(X); nda = np.zeros_like(X)
    for j in range(d.n):
        base = av[j] if abs(av[j]) > TOL else TOL
        if d.benefit[j]:
            pda[:, j] = np.maximum(0.0, X[:, j] - av[j]) / abs(base)
            nda[:, j] = np.maximum(0.0, av[j] - X[:, j]) / abs(base)
        else:
            pda[:, j] = np.maximum(0.0, av[j] - X[:, j]) / abs(base)
            nda[:, j] = np.maximum(0.0, X[:, j] - av[j]) / abs(base)
    sp = (d.weights * pda).sum(axis=1)
    sn = (d.weights * nda).sum(axis=1)
    nsp = sp / sp.max() if sp.max() > TOL else np.zeros(d.m)
    nsn = 1 - sn / sn.max() if sn.max() > TOL else np.ones(d.m)
    score = (nsp + nsn) / 2
    t = pd.DataFrame({"alternative": d.alternatives, "SP (above average)": sp,
                      "SN (below average)": sn, "normalised SP": nsp, "normalised SN": nsn,
                      "appraisal score": score})
    return _result(d, score, True, "EDAS", {"detail": t,
                                            "average solution": pd.Series(av, index=d.criteria)},
                   [f"{d.alternatives[int(np.argmax(score))]} appraises highest at {score.max():.6f}.",
                    "The yardstick is the average alternative, so the scores say how much better than "
                    "typical each option is. Adding a very poor alternative moves the average and "
                    "therefore every score, which is the trade for the stability gained elsewhere."])


# =====================================================================  comparison and sensitivity
METHODS = {"SAW": saw, "TOPSIS": topsis, "VIKOR": vikor, "PROMETHEE II": promethee,
           "ELECTRE I": electre, "WASPAS": waspas, "COPRAS": copras, "MOORA": moora, "EDAS": edas}


def run_all(d: Decision, methods=None) -> dict:
    """Push one decision matrix through every method and set the rankings side by side.

    This is the part of the analysis that is usually left out, and it is the part that decides whether
    the result means anything. A first place that survives nine methods is a finding. A first place that
    holds under one is a property of that method's normalisation, and publishing it alone — which is
    what most applications do — presents a modelling choice as a conclusion.
    """
    names = list(methods) if methods else list(METHODS)
    out, ranks, scores, fails = {}, {}, {}, []
    for nm in names:
        fn = METHODS.get(nm)
        if fn is None:
            raise ValueError(f"{nm!r} is not one of {', '.join(METHODS)}.")
        try:
            r = fn(d)
        except (ValueError, np.linalg.LinAlgError) as ex:
            fails.append({"method": nm, "reason": str(ex)})
            continue
        out[nm] = r
        ranks[nm] = r["ranks"].reindex(d.alternatives).to_numpy(float)
        scores[nm] = r["scores"].reindex(d.alternatives).to_numpy(float)
    R = pd.DataFrame(ranks, index=d.alternatives)
    R.index.name = "alternative"
    firsts = {nm: d.alternatives[int(np.argmin(v))] for nm, v in ranks.items()}
    tally = pd.Series(list(firsts.values())).value_counts()
    # Kendall's τ between every pair of methods: how much the orderings agree
    cols = list(R.columns)
    tau = pd.DataFrame(np.eye(len(cols)), index=cols, columns=cols)
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            t_ = stats.kendalltau(R[a], R[b]).correlation if len(R) > 1 else 1.0
            tau.loc[a, b] = tau.loc[b, a] = float(t_ if np.isfinite(t_) else 0.0)
    mean_rank = R.mean(axis=1)
    borda = pd.DataFrame({"alternative": d.alternatives, "mean rank across methods": mean_rank.to_numpy(),
                          "best rank seen": R.min(axis=1).to_numpy(),
                          "worst rank seen": R.max(axis=1).to_numpy(),
                          "times ranked first": [int(sum(1 for v in ranks.values() if v[i] == 1))
                                                 for i in range(d.m)]})
    borda["consensus rank"] = _rank(borda["mean rank across methods"].to_numpy(), False)
    borda = borda.sort_values("consensus rank").reset_index(drop=True)
    off = tau.to_numpy()[~np.eye(len(cols), dtype=bool)] if len(cols) > 1 else np.array([1.0])
    note = [f"{len(out)} methods were run on the same matrix."]
    if len(tally) == 1:
        note.append(f"Every method puts {tally.index[0]} first. That unanimity is the strongest result "
                    "this kind of analysis can produce: the choice does not depend on the method.")
    else:
        note.append("The methods disagree on the winner — "
                    + "; ".join(f"{k} for {v}" for v, k in
                                zip(tally.index, tally.to_numpy()))
                    + f". {tally.index[0]} is first under the most methods, but the disagreement "
                      "itself is the finding and should be reported, not resolved by picking the "
                      "method with the preferred answer.")
    note.append(f"Kendall's τ between the methods averages {off.mean():+.3f}"
                + (" — close agreement on the order as a whole." if off.mean() > 0.8 else
                   " — only moderate agreement, so the ranking below first place is not stable across "
                   "methods either."))
    # A method that declines to separate its top alternatives is making a statement, and reporting only
    # the first name in its table would hide it: ELECTRE's kernel in particular is a shortlist by design.
    ties = {nm: [d.alternatives[i] for i in range(d.m) if v[i] == 1]
            for nm, v in ranks.items() if int(np.sum(v == 1)) > 1}
    if ties:
        note.append("Methods that leave the top place shared: "
                    + "; ".join(f"{nm} ({', '.join(a)})" for nm, a in ties.items())
                    + ". A tie there is a result in itself — the method is saying the evidence does not "
                    "separate them — and it should not be broken by reading the first name off a sorted "
                    "table.")
    stable = borda.loc[(borda["best rank seen"] == borda["worst rank seen"]), "alternative"].tolist()
    if stable:
        note.append("Ranked identically by every method: " + ", ".join(map(str, stable)) + ".")
    if fails:
        note.append("Could not be run: " + "; ".join(f"{f['method']} ({f['reason']})" for f in fails))
    return {"ranks": R.reset_index(), "scores": pd.DataFrame(scores, index=d.alternatives).reset_index(
        names="alternative"), "tau": tau, "consensus": borda, "firsts": firsts,
        "results": out, "failures": fails, "note": note}


def dominance_axiom(d: Decision, methods=None) -> dict:
    """Check the one axiom every method must obey: a dominating alternative must rank higher.

    If alternative A is at least as good as B on every criterion and strictly better on one, no
    defensible method may rank B above A. It is the only universal test available — the methods disagree
    about everything else — and it is what catches a benefit criterion handled as a cost, a sign slip in
    a normalisation, or a rank taken the wrong way round. Where no pair dominates another the test is
    silent, and that is reported rather than passed over.
    """
    X = d.X.astype(float)
    sign = np.where(d.benefit, 1.0, -1.0)
    Z = X * sign
    pairs = []
    for i in range(d.m):
        for k in range(d.m):
            if i == k:
                continue
            if (Z[i] >= Z[k] - TOL).all() and (Z[i] > Z[k] + TOL).any():
                pairs.append((i, k))
    names = list(methods) if methods else list(METHODS)
    rows = []
    for nm in names:
        try:
            r = METHODS[nm](d)
        except (ValueError, np.linalg.LinAlgError):
            continue
        rk = r["ranks"].reindex(d.alternatives).to_numpy(float)
        bad = [f"{d.alternatives[k]} above {d.alternatives[i]}" for i, k in pairs if rk[k] < rk[i]]
        rows.append({"method": nm, "dominating pairs": len(pairs), "violations": len(bad),
                     "holds": len(bad) == 0, "detail": "; ".join(bad)})
    t = pd.DataFrame(rows)
    note = []
    if not pairs:
        note.append("No alternative dominates another on this matrix — every one is better than every "
                    "other somewhere — so the axiom cannot be tested here. That is the normal case for "
                    "a well-chosen shortlist, and it is also why the methods are free to disagree.")
    else:
        note.append(f"{len(pairs)} dominating pair(s) exist in this matrix.")
        if len(t) and bool(t["holds"].all()):
            note.append("Every method respects them, which is the minimum any ranking must do and the "
                        "check that catches a cost criterion entered as a benefit.")
        else:
            bad = t.loc[~t["holds"], "method"].tolist()
            note.append("These methods violate the axiom: " + ", ".join(bad) + ". A violation is not a "
                        "matter of taste between methods — the result is wrong and should not be used.")
    return {"table": t, "dominating pairs": pairs, "note": note}


def rank_sensitivity(d: Decision, method: str = "TOPSIS", span: float = 0.5, points: int = 21) -> dict:
    """Vary each criterion's weight and watch for the point where the winner changes.

    A ranking is worth as much as the weights behind it, and the weights are the softest number in the
    analysis. The test is mechanical: take each criterion in turn, move its weight across a band,
    rescale the others to keep the sum at one, and record where the first place changes hands. A winner
    that survives the whole band is robust; one that changes at a 10% nudge is an artefact of the
    weights and should be reported as such.
    """
    fn = METHODS.get(method)
    if fn is None:
        raise ValueError(f"{method!r} is not one of {', '.join(METHODS)}.")
    base = fn(d)
    base_best = base["best"]
    rows, flips = [], []
    for j in range(d.n):
        w0 = d.weights[j]
        lo, hi = max(0.0, w0 * (1 - span)), min(1.0, w0 * (1 + span))
        for wj in np.linspace(lo, hi, int(points)):
            w = d.weights.copy()
            rest = 1.0 - wj
            others = np.delete(np.arange(d.n), j)
            s = d.weights[others].sum()
            w[j] = wj
            w[others] = d.weights[others] * (rest / s) if s > TOL else rest / max(len(others), 1)
            try:
                r = fn(decision(d.X, w, d.benefit, d.alternatives, d.criteria))
            except (ValueError, np.linalg.LinAlgError):
                continue
            rows.append({"criterion": d.criteria[j], "weight": wj, "winner": r["best"],
                         **{f"rank of {a}": int(r["ranks"][a]) for a in d.alternatives}})
            if r["best"] != base_best:
                flips.append({"criterion": d.criteria[j], "weight": wj,
                              "weight change %": 100 * (wj - w0) / w0 if w0 > TOL else np.nan,
                              "new winner": r["best"]})
    t = pd.DataFrame(rows)
    f = pd.DataFrame(flips)
    note = [f"The base ranking under {method} puts {base_best} first, with weights "
            + ", ".join(f"{c} {w:.3f}" for c, w in zip(d.criteria, d.weights)) + "."]
    if f.empty:
        note.append(f"Moving any single weight by up to {100 * span:.0f}% never changes the winner, so "
                    "the first place does not rest on the exact weights. That is the strongest "
                    "statement a sensitivity analysis can make in its favour.")
    else:
        tight = f.loc[f["weight change %"].abs().idxmin()]
        note.append(f"The winner changes to {tight['new winner']} once {tight['criterion']}'s weight "
                    f"moves by {tight['weight change %']:+.1f}%. A result that turns on a change that "
                    "small should be presented as a close call between the two, not as a ranking.")
        note.append("Criteria whose weight can flip the result: "
                    + ", ".join(sorted(f["criterion"].unique())) + ". Those are the ones worth a second "
                    "round of elicitation; the others can be left alone.")
    return {"table": t, "flips": f, "base": base, "note": note}


def weight_schemes(d: Decision, method: str = "TOPSIS") -> dict:
    """Rank the alternatives under equal, entropy and CRITIC weights, and compare.

    The weights are usually the most contested part of the analysis, so the useful report is not one
    ranking but the ranking under each defensible scheme. Where they agree the weights do not matter and
    the argument can be dropped; where they disagree the argument is the analysis.
    """
    fn = METHODS.get(method)
    if fn is None:
        raise ValueError(f"{method!r} is not one of {', '.join(METHODS)}.")
    schemes = {"as given": d.weights,
               "equal": np.full(d.n, 1.0 / d.n),
               "entropy": entropy_weights(d)["weights"],
               "CRITIC": critic_weights(d)["weights"]}
    wt = pd.DataFrame(schemes, index=d.criteria)
    rk, best = {}, {}
    for nm, w in schemes.items():
        r = fn(decision(d.X, w, d.benefit, d.alternatives, d.criteria))
        rk[nm] = r["ranks"].reindex(d.alternatives).to_numpy(float)
        best[nm] = r["best"]
    R = pd.DataFrame(rk, index=d.alternatives).reset_index(names="alternative")
    agree = len(set(best.values())) == 1
    note = [f"Under {method}, the winner is " + ", ".join(f"{v} with {k} weights" for k, v in best.items())
            + "."]
    note.append("The weights do not change the winner, so no further argument about them is needed."
                if agree else
                "The winner depends on the weighting scheme, which means the weights — not the data — "
                "are deciding the outcome. Whichever scheme is used must then be defended on its own "
                "terms, and the alternatives it favours reported together.")
    return {"weights": wt.reset_index(names="criterion"), "ranks": R, "winners": best,
            "agree": agree, "note": note}
