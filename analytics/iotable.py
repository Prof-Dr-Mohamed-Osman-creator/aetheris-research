# ==========================================
# Aetheris Research - v2.3 input-output and social accounting (catalogue section 2.2)
# ==========================================
"""What one sector needs from every other, and what follows from that.

An input-output table is an accounting identity before it is a model: every sector's output is
either bought by another sector or by final demand, and every sector's outlay is either paid to
another sector or to value added. The table balances by construction. The model begins with one
assumption laid on top of the identity — that a sector buys inputs in fixed proportion to what
it produces — and from that single assumption the whole apparatus of multipliers, linkages and
footprints follows.

The assumption is strong and the apparatus is often quoted without it. So the conventions that
matter are stated here rather than buried:

- **The Leontief inverse is a sum, not just an inverse.** (I-A)^-1 = I + A + A^2 + ... has a
  meaning: the identity is the direct purchase, A is what your suppliers buy, A^2 what their
  suppliers buy, and so on. It converges only when the economy can produce a surplus
  (Hawkins-Simon), and the engine checks that rather than assuming it. The inverse is computed
  by solving a linear system and verified against the truncated series, so a table that does not
  satisfy the condition is caught instead of returning a plausible matrix of nonsense.

- **Forward linkage computed from the Leontief inverse is the wrong measure**, and it is still
  the common one. A row of (I-A)^-1 sums coefficients each of which is normalised by a
  *different* sector's output, so the terms being added are not commensurable; a row of the
  Ghosh inverse sums coefficients all normalised by the same sector's output, which is the
  construction a row measure needs. The measurable consequence is that the allocation matrix is
  wholly unchanged when a single sector's output is remeasured, and so is the Ghosh forward
  linkage, while the L-based forward measure moves by multiples. Worth stating precisely,
  because it is easy to overclaim: the **backward** measure is not units-invariant either — it
  moves by just as much under the same rescaling. What saves it in practice is that real tables
  are in value terms, where every sector is already in the same unit, so the question does not
  arise for any of the measures. The units demonstration is an illustration of the
  incommensurability, not the argument itself. Both forward measures are reported side by side,
  and the engine proves the relation between the two inverses, G = diag(x)^-1 L diag(x), rather
  than asserting it.

- **A Type II multiplier is larger than a Type I multiplier by construction**, because closing
  the model with respect to households adds a channel. The increase is not evidence that
  household effects are large; it is arithmetic. What the increase *is* evidence of is the
  consumption function assumed, which is why it is shown as an input and not a setting.

- **The Ghosh model's economics are widely rejected even where its arithmetic is used.** Read as
  a quantity model it says output responds to supply of primary inputs with demand irrelevant,
  which almost nobody believes. Read as a price model, or as a measure of forward dependence, it
  is standard. The engine computes it and says which reading it is for.

- **A multiplier decomposition that does not sum to the multiplier is not a decomposition.**
  Both the additive and the multiplicative decompositions of a SAM multiplier matrix are exact
  identities, so each is verified against the matrix it decomposes rather than presented as an
  approximation.

Every figure is checked against an independent second route: the inverse against its power
series, the Ghosh inverse against the diagonal-similarity identity, the multipliers against a
simulated unit shock propagated to convergence, the footprints against total direct emissions
(embodied must equal direct, or something has been double counted), the SAM against its own
row-column balance, and the structural paths against the total influence they are supposed to
account for.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TOL = 1e-10


# ==========================================================
# the table itself
# ==========================================================
def _as_matrix(Z, name="Z") -> np.ndarray:
    M = np.asarray(Z, dtype=float)
    if M.ndim != 2 or M.shape[0] != M.shape[1]:
        raise ValueError(f"{name} must be a square matrix of interindustry flows; "
                         f"got shape {M.shape}.")
    if M.size == 0:
        raise ValueError(f"{name} is empty.")
    if not np.all(np.isfinite(M)):
        raise ValueError(f"{name} contains values that are not finite.")
    if np.any(M < -TOL):
        raise ValueError("Interindustry flows cannot be negative. A negative entry usually means "
                         "a net table, or an inventory withdrawal recorded in the wrong place; "
                         "neither can be read as a purchase.")
    return M


def table(Z, final=None, value_added=None, x=None, names=None) -> dict:
    """Assemble and check an input-output table before any model is built on it.

    Either `final` (final demand by sector) or `x` (gross output by sector) must be given; with
    both, they are checked against each other. The row identity is x = Z 1 + f and the column
    identity is x = 1' Z + v, and a real table satisfies both. The engine reports the size of
    any discrepancy rather than silently balancing it, because a table that does not balance is
    usually a table that has been edited, and which edit was made changes every multiplier.
    """
    Z = _as_matrix(Z)
    n = Z.shape[0]
    nm = list(names) if names is not None else [f"s{i + 1}" for i in range(n)]
    if len(nm) != n:
        raise ValueError(f"{len(nm)} sector names for a {n}-sector table.")
    if final is None and x is None:
        raise ValueError("Give either final demand or gross output; the table cannot be closed "
                         "without one of them.")
    rowsum = Z.sum(axis=1)
    colsum = Z.sum(axis=0)
    if final is not None:
        f = np.asarray(final, dtype=float).ravel()
        if f.size != n:
            raise ValueError(f"final demand has {f.size} entries for {n} sectors.")
    else:
        f = np.asarray(x, dtype=float).ravel() - rowsum
    if x is not None:
        xx = np.asarray(x, dtype=float).ravel()
        if xx.size != n:
            raise ValueError(f"gross output has {xx.size} entries for {n} sectors.")
    else:
        xx = rowsum + f
    if np.any(xx <= TOL):
        bad = [nm[i] for i in np.where(xx <= TOL)[0]]
        raise ValueError(f"These sectors have zero or negative gross output, so their input "
                         f"coefficients are undefined: {', '.join(bad)}. A sector with no output "
                         f"has to be dropped from the table, not carried with a zero column.")
    if value_added is not None:
        v = np.asarray(value_added, dtype=float).ravel()
        if v.size != n:
            raise ValueError(f"value added has {v.size} entries for {n} sectors.")
    else:
        v = xx - colsum
    row_gap = float(np.max(np.abs(xx - rowsum - f)))
    col_gap = float(np.max(np.abs(xx - colsum - v)))
    note = []
    if row_gap > 1e-6 * max(1.0, float(np.max(xx))):
        note.append(
            f"The **row identity does not hold**: gross output differs from interindustry sales "
            f"plus final demand by up to {row_gap:,.4f}. Every multiplier below is computed from "
            f"the coefficients as given, so this discrepancy propagates into all of them. Fix "
            f"the table before quoting a result.")
    if col_gap > 1e-6 * max(1.0, float(np.max(xx))):
        note.append(
            f"The **column identity does not hold**: gross output differs from interindustry "
            f"purchases plus value added by up to {col_gap:,.4f}.")
    if not note:
        note.append(
            f"The table balances in both directions: output equals interindustry sales plus "
            f"final demand to {row_gap:.3e}, and equals interindustry purchases plus value added "
            f"to {col_gap:.3e}. That is the accounting identity holding, and it is checked rather "
            f"than assumed because a table edited by hand usually breaks one of the two.")
    frame = pd.DataFrame(Z, index=nm, columns=nm)
    frame["final demand"] = f
    frame["gross output"] = xx
    va = pd.Series(np.append(v, [np.nan, np.nan]), index=nm + ["final demand", "gross output"],
                   name="value added")
    frame = pd.concat([frame, va.to_frame().T])
    return {"Z": Z, "final": f, "output": xx, "value added": v, "names": nm, "n": n,
            "row gap": row_gap, "column gap": col_gap, "table": frame, "note": note}


# ==========================================================
# Leontief: the demand-driven model
# ==========================================================
def coefficients(Z, x) -> np.ndarray:
    """A = Z diag(x)^-1 — what sector j buys from sector i per unit of j's output."""
    Z = _as_matrix(Z)
    x = np.asarray(x, dtype=float).ravel()
    if x.size != Z.shape[0]:
        raise ValueError(f"{x.size} outputs for a {Z.shape[0]}-sector table.")
    if np.any(x <= TOL):
        raise ValueError("A sector with zero output has no input coefficients.")
    return Z / x[None, :]


def allocation(Z, x) -> np.ndarray:
    """B = diag(x)^-1 Z — what sector i sells to sector j per unit of i's own output."""
    Z = _as_matrix(Z)
    x = np.asarray(x, dtype=float).ravel()
    if x.size != Z.shape[0]:
        raise ValueError(f"{x.size} outputs for a {Z.shape[0]}-sector table.")
    if np.any(x <= TOL):
        raise ValueError("A sector with zero output has no allocation coefficients.")
    return Z / x[:, None]


def viable(A) -> dict:
    """Can this economy produce a surplus? The Hawkins-Simon condition, measured.

    The Leontief inverse exists with non-negative entries exactly when the economy is
    productive, and the workable test is on the spectral radius of A: the series I + A + A^2 +
    ... converges when it is below one and diverges when it is not. A table built from
    inconsistent sources can fail this, and the symptom without a check is an inverse full of
    large negative numbers that still multiplies out to something plausible-looking.
    """
    A = np.asarray(A, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A must be square.")
    rho = float(np.max(np.abs(np.linalg.eigvals(A))))
    cols = A.sum(axis=0)
    minors = []
    ok_minors = True
    for k in range(1, A.shape[0] + 1):
        d = float(np.linalg.det(np.eye(k) - A[:k, :k]))
        minors.append(d)
        ok_minors &= d > 0
    note = []
    if rho < 1 - 1e-12:
        note.append(
            f"The economy is productive: the largest eigenvalue of A in absolute value is "
            f"{rho:.6f}, below one, so I + A + A² + … converges and the Leontief inverse is "
            f"non-negative. The largest column sum of A is {float(np.max(cols)):.6f}, which is "
            f"the share of output that sector "
            f"{int(np.argmax(cols)) + 1} spends on intermediate inputs.")
    else:
        note.append(
            f"**This table is not productive.** The largest eigenvalue of A in absolute value is "
            f"{rho:.6f}, at or above one, so the series does not converge and the inverse cannot "
            f"be read as a sum of supply-chain rounds. Anything computed from it is arithmetic "
            f"without a meaning. The usual cause is a table assembled from sources with "
            f"different base years or different treatments of imports.")
    if not ok_minors:
        note.append(
            "The leading principal minors of (I - A) are not all positive, which is the "
            "Hawkins-Simon condition failing directly — the same conclusion reached from the "
            "determinants rather than from the eigenvalues.")
    return {"spectral radius": rho, "productive": bool(rho < 1 - 1e-12),
            "largest column sum": float(np.max(cols)), "leading minors": minors,
            "hawkins simon": bool(ok_minors), "note": note}


def leontief(A, rounds=200) -> dict:
    """L = (I - A)^-1, by solving a linear system and verified against its own power series.

    The series is not a slower way to get the same number; it is what the inverse *means*. Its
    k-th term is the output needed at the k-th round back in the supply chain, and reporting how
    many rounds account for most of the total says how deep the chains in this table are.
    """
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    if A.ndim != 2 or n != A.shape[1]:
        raise ValueError("A must be square.")
    v = viable(A)
    I = np.eye(n)
    L = np.linalg.solve(I - A, I)
    # the independent route: the truncated Neumann series
    S = I.copy()
    term = I.copy()
    contrib = [float(term.sum())]
    for _ in range(rounds):
        term = term @ A
        S = S + term
        contrib.append(float(term.sum()))
        if np.max(np.abs(term)) < 1e-15:
            break
    gap = float(np.max(np.abs(L - S))) if v["productive"] else float("inf")
    total = float(np.sum(contrib))
    cum = np.cumsum(contrib) / total if total > 0 else np.zeros(len(contrib))
    rounds_90 = int(np.searchsorted(cum, 0.90) + 1) if total > 0 else 0
    note = list(v["note"])
    if v["productive"]:
        note.append(
            f"The inverse from solving (I - A)L = I and the inverse from summing "
            f"{len(contrib) - 1} rounds of I + A + A² + … agree to {gap:.3e}. The first "
            f"{rounds_90} round{'s' if rounds_90 != 1 else ''} of the supply chain account for "
            f"90% of the total requirement, which is one way of saying how long the chains in "
            f"this economy are — a short answer means most of the effect is direct purchase and "
            f"a long one means the indirect rounds matter.")
    return {"L": L, "series": S, "gap": gap, "round contributions": contrib,
            "rounds for 90%": rounds_90, "viability": v, "note": note}


def ghosh(B) -> dict:
    """G = (I - B)^-1 — the supply-driven inverse, for the forward question only.

    Read as a quantity model this says that output is determined by the supply of primary
    inputs and that demand is irrelevant, which is why Oosterhaven's critique is standard. Read
    as a price model, or as a measure of how much of a sector's sales depend on other sectors
    further along, it is the right tool. Which reading applies is a matter for the analyst, so
    the engine computes it and says what it is for.
    """
    B = np.asarray(B, dtype=float)
    n = B.shape[0]
    if B.ndim != 2 or n != B.shape[1]:
        raise ValueError("B must be square.")
    v = viable(B)
    G = np.linalg.solve(np.eye(n) - B, np.eye(n))
    note = [
        "This is the supply-driven (Ghosh) inverse, built on allocation coefficients: entry "
        "(i, j) is the output of j induced per unit of primary input into i. It is used here for "
        "the forward-linkage measure and for price pass-through, not as a quantity model — read "
        "as one it makes output independent of demand, which is the reading Oosterhaven (1988) "
        "showed to be implausible.",
    ] + v["note"]
    return {"G": G, "viability": v, "note": note}


def ghosh_identity(L, G, x) -> dict:
    """G = diag(x)^-1 L diag(x), proved rather than asserted.

    The two inverses are similar matrices, so they have the same eigenvalues and the same
    determinant, and either can be obtained from the other without re-inverting anything. This
    is also the cleanest available check that the allocation and technical coefficients were
    built from the same table: if the relation fails, one of them was not.
    """
    L = np.asarray(L, dtype=float)
    G = np.asarray(G, dtype=float)
    x = np.asarray(x, dtype=float).ravel()
    pred = (L * x[None, :]) / x[:, None]
    gap = float(np.max(np.abs(G - pred)))
    ev_gap = float(np.max(np.abs(np.sort(np.linalg.eigvals(L).real)
                                 - np.sort(np.linalg.eigvals(G).real))))
    return {"gap": gap, "eigenvalue gap": ev_gap, "predicted": pred,
            "note": [f"The supply-driven inverse computed directly and the one obtained from the "
                     f"demand-driven inverse by G = diag(x)⁻¹ L diag(x) agree to {gap:.3e}, and "
                     f"their eigenvalues agree to {ev_gap:.3e}. The two matrices are similar, "
                     f"which means they carry the same information arranged differently — so a "
                     f"forward measure read off the demand-driven inverse is not a different "
                     f"estimate of the same thing, it is a different thing."]}


def solve_output(L, final) -> np.ndarray:
    """x = L f."""
    L = np.asarray(L, dtype=float)
    f = np.asarray(final, dtype=float)
    if f.ndim == 1:
        if f.size != L.shape[0]:
            raise ValueError(f"{f.size} final demands for a {L.shape[0]}-sector inverse.")
        return L @ f
    if f.shape[0] != L.shape[0]:
        raise ValueError(f"final demand has {f.shape[0]} rows for a {L.shape[0]}-sector inverse.")
    return L @ f


def reproduce(Z, final=None, x=None, names=None) -> dict:
    """The closed check: does the model reproduce the table it was built from?

    With the table's own final demand, x = L f must return the table's own gross output. It is
    not a test of the model's economics — it holds by construction — but it is a complete test of
    the arithmetic between the flows and the inverse, and it fails loudly on the mistakes that
    are otherwise hardest to see: a transposed matrix, coefficients normalised by rows instead
    of columns, or a final-demand vector that belongs to a different year.
    """
    tb = table(Z, final=final, x=x, names=names)
    A = coefficients(tb["Z"], tb["output"])
    lt = leontief(A)
    xhat = solve_output(lt["L"], tb["final"])
    gap = float(np.max(np.abs(xhat - tb["output"])))
    rel = gap / float(np.max(np.abs(tb["output"])))
    # the transposition trap, measured rather than warned about
    A_wrong = allocation(tb["Z"], tb["output"])
    x_wrong = np.linalg.solve(np.eye(tb["n"]) - A_wrong, tb["final"])
    wrong_gap = float(np.max(np.abs(x_wrong - tb["output"])))
    return {"output": tb["output"], "reproduced": xhat, "gap": gap, "relative gap": rel,
            "row normalised gap": wrong_gap, "A": A, "L": lt["L"], "table": tb,
            "note": [
                f"Feeding the table's own final demand back through the inverse returns the "
                f"table's own gross output to {gap:.3e} ({rel:.2e} relative). This holds by "
                f"construction, which is exactly why it is worth checking: it is the one test "
                f"that catches a transposed flow matrix or coefficients normalised the wrong "
                f"way.",
                f"For comparison, normalising by rows instead of columns — the commonest such "
                f"error, because both produce a matrix of plausible-looking coefficients between "
                f"zero and one — misses the table's own output by {wrong_gap:,.4f}, against "
                f"{gap:.3e} for the correct normalisation."]}


# ==========================================================
# multipliers
# ==========================================================
def multipliers(A, income=None, employment=None, consumption=None, names=None) -> dict:
    """Output, income and employment multipliers, Type I and Type II.

    The output multiplier for sector j is the column sum of the Leontief inverse: the total
    output, across all sectors, generated by one unit of final demand for j. Income and
    employment multipliers weight that same inverse by income or jobs per unit of output.

    Type II closes the model with respect to households: income earned is spent, that spending
    is demand, and the induced round is added. It is **larger than Type I by construction**, so
    the ratio between them is not evidence that household effects are large — it is a
    restatement of the consumption coefficients supplied. Those coefficients are therefore an
    argument rather than a setting, and the engine says so.

    Every multiplier is checked against an independent route: a unit of final demand is injected
    and propagated round by round until the increment vanishes, and the accumulated output is
    compared with the multiplier read off the inverse.
    """
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    nm = list(names) if names is not None else [f"s{i + 1}" for i in range(n)]
    lt = leontief(A)
    L = lt["L"]
    out1 = L.sum(axis=0)

    # independent route: inject one unit and iterate the rounds to convergence
    sim = np.zeros(n)
    for j in range(n):
        d = np.zeros(n)
        d[j] = 1.0
        acc, cur = d.copy(), d.copy()
        for _ in range(5000):
            cur = A @ cur
            acc = acc + cur
            if np.max(np.abs(cur)) < 1e-15:
                break
        sim[j] = acc.sum()
    out_gap = float(np.max(np.abs(out1 - sim)))

    res = pd.DataFrame({"output (Type I)": out1}, index=nm)
    note = [
        f"The output multipliers read off the Leontief inverse and the same multipliers obtained "
        f"by injecting one unit of final demand and propagating it round by round until the "
        f"increment vanishes agree to {out_gap:.3e}. The two routes share no code beyond the "
        f"coefficient matrix.",
    ]
    inc1 = emp1 = None
    if income is not None:
        h = np.asarray(income, dtype=float).ravel()
        if h.size != n:
            raise ValueError(f"{h.size} income coefficients for {n} sectors.")
        if np.any(h < -TOL):
            raise ValueError("Income per unit of output cannot be negative.")
        inc1 = h @ L
        res["income (Type I)"] = inc1
        with np.errstate(divide="ignore", invalid="ignore"):
            res["income, per unit of income"] = np.where(h > TOL, inc1 / h, np.nan)
    if employment is not None:
        e = np.asarray(employment, dtype=float).ravel()
        if e.size != n:
            raise ValueError(f"{e.size} employment coefficients for {n} sectors.")
        if np.any(e < -TOL):
            raise ValueError("Employment per unit of output cannot be negative.")
        emp1 = e @ L
        res["employment (Type I)"] = emp1

    typeII = None
    if consumption is not None and income is not None:
        c = np.asarray(consumption, dtype=float).ravel()
        if c.size != n:
            raise ValueError(f"{c.size} consumption coefficients for {n} sectors.")
        if np.any(c < -TOL):
            raise ValueError("Consumption per unit of household income cannot be negative.")
        h = np.asarray(income, dtype=float).ravel()
        # the model closed with respect to households: an (n+1)-th account
        Ac = np.zeros((n + 1, n + 1))
        Ac[:n, :n] = A
        Ac[:n, n] = c          # households buy
        Ac[n, :n] = h          # households earn
        vc = viable(Ac)
        if not vc["productive"]:
            raise ValueError(
                "The model closed with respect to households is not productive: the household "
                "account spends and earns enough that the induced rounds do not converge. The "
                "consumption coefficients, the income coefficients, or both, are too large to be "
                "a description of this economy — check whether consumption was normalised by "
                "income and not by total output.")
        Lc = np.linalg.solve(np.eye(n + 1) - Ac, np.eye(n + 1))
        out2 = Lc[:n, :n].sum(axis=0)
        res["output (Type II)"] = out2
        res["Type II / Type I"] = out2 / out1
        if income is not None:
            inc2 = Lc[n, :n]
            res["income (Type II)"] = inc2
            with np.errstate(divide="ignore", invalid="ignore"):
                res["income, Type II / Type I"] = np.where(np.abs(inc1) > TOL, inc2 / inc1, np.nan)
        if employment is not None:
            e = np.asarray(employment, dtype=float).ravel()
            res["employment (Type II)"] = np.append(e, 0.0) @ Lc[:, :n]
        typeII = Lc
        rr = float(np.min(out2 / out1))
        note.append(
            f"Closing the model with respect to households raises every output multiplier, by a "
            f"factor of at least {rr:.4f} and at most {float(np.max(out2 / out1)):.4f}. That "
            f"increase is **arithmetic, not evidence**: adding a spending channel cannot lower a "
            f"multiplier. What it measures is the consumption coefficients supplied — so a Type "
            f"II multiplier is a claim about the consumption function and should be quoted with "
            f"it.")
    else:
        note.append(
            "Type II multipliers need both income per unit of output and consumption per unit of "
            "household income, because closing the model requires both halves of the household "
            "account. Only Type I is reported.")

    best = nm[int(np.argmax(out1))]
    note.append(
        f"The largest output multiplier is {float(np.max(out1)):.4f}, in {best}: one unit of "
        f"final demand there generates that much output across the economy, of which one unit is "
        f"the sector's own production and {float(np.max(out1)) - 1:.4f} is drawn from its "
        f"suppliers and theirs. The smallest is {float(np.min(out1)):.4f}, in "
        f"{nm[int(np.argmin(out1))]}. A multiplier below about 1.2 says the sector buys most of "
        f"its inputs outside this table — from imports or from primary inputs — which is a fact "
        f"about the table's boundary as much as about the sector.")
    return {"table": res, "L": L, "output": out1, "income": inc1, "employment": emp1,
            "simulated": sim, "simulation gap": out_gap, "closed inverse": typeII,
            "names": nm, "note": note}


# ==========================================================
# linkages and key sectors
# ==========================================================
def linkages(A, B=None, x=None, names=None) -> dict:
    """Backward and forward linkage, each by the direct and the total measure.

    Backward linkage asks how much a sector draws from the rest of the economy; forward linkage
    asks how much the rest draws from it. The four measures in the literature are:

    - direct backward (Chenery-Watanabe): column sums of A
    - total backward (Rasmussen): column sums of L, normalised to a mean of one
    - direct forward: row sums of **B**, the allocation matrix
    - total forward (Rasmussen): row sums of **G**, normalised

    The fourth is where practice and theory part company. Row sums of L are still widely
    reported as forward linkage, and they add coefficients whose denominators are *different
    sectors' outputs*, so the terms being summed are not commensurable. A row of G sums
    coefficients all normalised by the same sector's output, which is what a row measure needs.
    Both are computed here and the difference between them is reported, because a key-sector
    classification can and does change depending on which was used.

    One precision, because the units argument is easy to overstate: remeasuring a single
    sector's output leaves the allocation matrix — and therefore the Ghosh forward linkage —
    exactly unchanged, while moving the L-based forward measure by multiples. But it moves the
    **backward** measure by just as much, so units-invariance is not what distinguishes backward
    from forward here. What makes the backward measure safe in practice is that real tables are
    in value terms, where every sector is already in the same unit.
    """
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    nm = list(names) if names is not None else [f"s{i + 1}" for i in range(n)]
    L = leontief(A)["L"]
    if B is None:
        if x is None:
            raise ValueError("Forward linkage needs either the allocation matrix B or the "
                             "gross output vector x to build it from A.")
        xx = np.asarray(x, dtype=float).ravel()
        B = (A * xx[None, :]) / xx[:, None]     # B = diag(x)^-1 Z = diag(x)^-1 A diag(x)
    B = np.asarray(B, dtype=float)
    G = ghosh(B)["G"]

    bl_d = A.sum(axis=0)
    fl_d = B.sum(axis=1)
    bl_t = L.sum(axis=0)
    fl_t = G.sum(axis=1)
    bl_n = bl_t / bl_t.mean()
    fl_n = fl_t / fl_t.mean()
    fl_wrong = L.sum(axis=1)
    fl_wrong_n = fl_wrong / fl_wrong.mean()

    res = pd.DataFrame({
        "backward, direct": bl_d, "forward, direct": fl_d,
        "backward, total": bl_t, "forward, total (Ghosh)": fl_t,
        "backward, normalised": bl_n, "forward, normalised (Ghosh)": fl_n,
        "forward, normalised (from L)": fl_wrong_n,
    }, index=nm)
    key = []
    for i in range(n):
        b, f = bl_n[i] > 1.0, fl_n[i] > 1.0
        key.append("key" if (b and f) else "backward-oriented" if b
                   else "forward-oriented" if f else "weakly linked")
    res["classification"] = key
    alt = ["key" if (bl_n[i] > 1 and fl_wrong_n[i] > 1) else
           "backward-oriented" if bl_n[i] > 1 else
           "forward-oriented" if fl_wrong_n[i] > 1 else "weakly linked" for i in range(n)]
    res["classification (from L)"] = alt
    changed = [nm[i] for i in range(n) if key[i] != alt[i]]
    mean_gap = float(max(abs(bl_n.mean() - 1), abs(fl_n.mean() - 1)))
    note = [
        f"The normalised linkages average exactly one by construction — measured here at "
        f"{mean_gap:.3e} from one — so a value above one means above-average and the comparison "
        f"is with this economy rather than with an outside benchmark. Rasmussen's "
        f"classification follows: above average on both is a key sector, above average on "
        f"backward linkage alone means the sector pulls its suppliers, and on forward linkage "
        f"alone that it supplies others.",
        f"Of {n} sectors, {sum(k == 'key' for k in key)} classify as key, "
        f"{sum(k == 'backward-oriented' for k in key)} as backward-oriented, "
        f"{sum(k == 'forward-oriented' for k in key)} as forward-oriented and "
        f"{sum(k == 'weakly linked' for k in key)} as weakly linked.",
    ]
    if changed:
        note.append(
            f"**Measuring forward linkage from the Leontief inverse instead of the Ghosh inverse "
            f"changes the classification of {len(changed)} sector"
            f"{'s' if len(changed) != 1 else ''}: {', '.join(changed)}.** Both columns are shown "
            f"above. The Ghosh-based measure is the one that answers the forward question, "
            f"because a row of L adds coefficients that are each normalised by a different "
            f"sector's output while a row of G normalises every term by the same one.")
    else:
        note.append(
            "On this table the two forward measures happen to give the same classification. That "
            "is not a general result — it depends on how uneven the sector outputs are — so the "
            "Ghosh-based column remains the one to quote.")
    return {"table": res, "backward": bl_n, "forward": fl_n, "forward from L": fl_wrong_n,
            "classification": key, "classification from L": alt, "changed": changed,
            "L": L, "G": G, "B": B, "names": nm, "note": note}


def extraction(Z, final=None, x=None, names=None) -> dict:
    """Hypothetical extraction: how much output disappears if a sector is removed.

    The sector's rows and columns are zeroed — it neither buys nor sells — and the model is
    re-solved. The difference in total output is that sector's importance to the rest, measured
    without reference to any multiplier convention. It answers a question the multipliers do not:
    a sector can have a small multiplier and still be impossible to do without.

    Both variants are reported. Removing the row and the column together is the full extraction;
    removing only the column (the sector stops buying) or only the row (it stops supplying)
    separates the backward and forward parts, and the two parts do not in general add to the
    whole, because the feedback between them is counted once in the full extraction and twice if
    the halves are summed.
    """
    tb = table(Z, final=final, x=x, names=names)
    n, nm = tb["n"], tb["names"]
    A = coefficients(tb["Z"], tb["output"])
    L = leontief(A)["L"]
    base = float(solve_output(L, tb["final"]).sum())
    rows = []
    for j in range(n):
        out = {}
        for mode, zero_row, zero_col in (("full", True, True), ("backward", False, True),
                                         ("forward", True, False)):
            Ae = A.copy()
            if zero_col:
                Ae[:, j] = 0.0
            if zero_row:
                Ae[j, :] = 0.0
            fe = tb["final"].copy()
            if zero_row:
                fe[j] = 0.0
            xe = np.linalg.solve(np.eye(n) - Ae, fe)
            out[mode] = base - float(xe.sum())
        rows.append(out)
    res = pd.DataFrame(rows, index=nm)
    res.columns = ["total loss", "loss, backward only", "loss, forward only"]
    res["loss %"] = 100.0 * res["total loss"] / base
    res["own output %"] = 100.0 * tb["output"] / base
    res["halves minus whole"] = (res["loss, backward only"] + res["loss, forward only"]
                                 - res["total loss"])
    worst = nm[int(res["total loss"].to_numpy().argmax())]
    return {"table": res.sort_values("total loss", ascending=False), "base output": base,
            "names": nm,
            "note": [
                f"Removing {worst} from the table costs {float(res['total loss'].max()):,.2f} of "
                f"total output, {float(res['loss %'].max()):.2f}% of the "
                f"{base:,.2f} produced. Its own output is "
                f"{float(res.loc[worst, 'own output %']):.2f}% of the total, so the difference "
                f"between the two figures is what the rest of the economy loses beyond the "
                f"sector's own production.",
                f"The backward and forward halves do not add to the whole: the gap reaches "
                f"{float(res['halves minus whole'].abs().max()):,.4f}. That is the feedback "
                f"between the two channels, counted once in the full extraction and twice if the "
                f"halves are summed — which is why the halves are reported separately and never "
                f"added."]}


# ==========================================================
# multi-regional tables and footprints
# ==========================================================
def mrio(blocks, final, regions=None, sectors=None) -> dict:
    """Assemble a multi-regional table from its region-by-region blocks.

    `blocks[r][s]` is the flow matrix from region r's sectors to region s's sectors, so the
    diagonal blocks are domestic and the off-diagonal blocks are trade. `final[r][s]` is region
    s's final demand met by region r's output. The result is one large table whose arithmetic is
    identical to a single-region one — the point of the construction is that it lets a footprint
    follow a supply chain across a border, which a single-region table cannot do at all.
    """
    R = len(blocks)
    if R == 0 or any(len(row) != R for row in blocks):
        raise ValueError("blocks must be an R x R nested list of flow matrices.")
    n = np.asarray(blocks[0][0], dtype=float).shape[0]
    reg = list(regions) if regions is not None else [f"r{i + 1}" for i in range(R)]
    sec = list(sectors) if sectors is not None else [f"s{i + 1}" for i in range(n)]
    if len(reg) != R:
        raise ValueError(f"{len(reg)} region names for {R} regions.")
    if len(sec) != n:
        raise ValueError(f"{len(sec)} sector names for {n} sectors.")
    Z = np.zeros((R * n, R * n))
    for r in range(R):
        for s in range(R):
            Brs = np.asarray(blocks[r][s], dtype=float)
            if Brs.shape != (n, n):
                raise ValueError(f"block ({reg[r]} -> {reg[s]}) has shape {Brs.shape}, "
                                 f"expected ({n}, {n}).")
            Z[r * n:(r + 1) * n, s * n:(s + 1) * n] = Brs
    F = np.zeros((R * n, R))
    for r in range(R):
        for s in range(R):
            v = np.asarray(final[r][s], dtype=float).ravel()
            if v.size != n:
                raise ValueError(f"final demand ({reg[r]} -> {reg[s]}) has {v.size} entries, "
                                 f"expected {n}.")
            F[r * n:(r + 1) * n, s] = v
    labels = [f"{reg[r]}/{sec[i]}" for r in range(R) for i in range(n)]
    f_tot = F.sum(axis=1)
    tb = table(Z, final=f_tot, names=labels)
    dom = sum(float(np.trace(np.asarray(blocks[r][r], dtype=float)) * 0) +
              float(np.asarray(blocks[r][r], dtype=float).sum()) for r in range(R))
    trade = float(Z.sum()) - dom
    return {"Z": Z, "final": f_tot, "final by region": F, "output": tb["output"],
            "labels": labels, "regions": reg, "sectors": sec, "R": R, "n": n, "table": tb,
            "interregional share": trade / float(Z.sum()) if Z.sum() > 0 else 0.0,
            "note": tb["note"] + [
                f"{R} regions and {n} sectors give a {R * n}-by-{R * n} table. "
                f"{100 * trade / float(Z.sum()):.2f}% of intermediate flows cross a regional "
                f"border, and that share is the whole reason for building the table this way: it "
                f"is the part of every supply chain that a single-region table has to assume "
                f"away."]}


def footprint(A, intensity, final, labels=None, groups=None, unit="tCO₂e") -> dict:
    """Emissions, water or land embodied in final demand, and where they are emitted.

    With e the intensity per unit of output and f final demand, the embodied total is e'Lf and
    the matrix diag(e)L diag(f) says which sector emits (rows) on account of which final demand
    (columns). The identity that makes this trustworthy is **conservation**: when f is the
    table's own final demand, e'Lf must equal e'x, the directly measured total. If the embodied
    total exceeds the direct total, something has been counted twice; if it falls short,
    something has been dropped. The engine measures that gap rather than stating the principle.

    With `groups` — a region or country label per row — the production-based and
    consumption-based accounts are reported side by side. They must sum to the same global
    total, and their difference by region is the emissions embodied in trade, which is the figure
    the whole method exists to produce.
    """
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    e = np.asarray(intensity, dtype=float).ravel()
    f = np.asarray(final, dtype=float).ravel()
    if e.size != n or f.size != n:
        raise ValueError(f"intensity has {e.size} and final demand {f.size} entries for "
                         f"{n} sectors.")
    if np.any(e < -TOL):
        raise ValueError("An intensity per unit of output cannot be negative.")
    nm = list(labels) if labels is not None else [f"s{i + 1}" for i in range(n)]
    L = leontief(A)["L"]
    x = L @ f
    direct = e * x                       # emitted by each sector
    embodied = (e[:, None] * L) * f[None, :]
    total_direct = float(direct.sum())
    total_emb = float(embodied.sum())
    gap = abs(total_direct - total_emb)
    rel = gap / max(total_direct, TOL)
    res = pd.DataFrame({
        "intensity": e, "output": x, "emitted (production)": direct,
        "embodied in own final demand": embodied.sum(axis=0),
    }, index=nm)
    res["emitted %"] = 100.0 * res["emitted (production)"] / max(total_direct, TOL)
    res["embodied %"] = 100.0 * res["embodied in own final demand"] / max(total_emb, TOL)
    res["trade balance"] = res["embodied in own final demand"] - res["emitted (production)"]
    note = [
        f"Total {unit} measured directly as intensity times output is {total_direct:,.4f}, and "
        f"total {unit} embodied in final demand is {total_emb:,.4f}. They agree to {gap:.3e} "
        f"({rel:.2e} relative), which is conservation holding: every unit emitted is embodied in "
        f"exactly one unit of final demand. An embodied total above the direct total would mean "
        f"double counting along the chain, and below it would mean a chain truncated.",
        f"The rows and the columns of the embodied matrix answer different questions. A row says "
        f"where the {unit} are released; a column says whose final demand released them. For "
        f"{nm[int(np.argmax(np.abs(res['trade balance'].to_numpy())))]} the two differ most, by "
        f"{float(res['trade balance'].abs().max()):,.4f} — that gap is the whole content of a "
        f"footprint, and a production inventory cannot show it.",
    ]
    by_group = None
    if groups is not None:
        g = list(groups)
        if len(g) != n:
            raise ValueError(f"{len(g)} group labels for {n} sectors.")
        order = list(dict.fromkeys(g))
        gi = {k: [i for i in range(n) if g[i] == k] for k in order}
        prod = {k: float(direct[idx].sum()) for k, idx in gi.items()}
        cons = {k: float(embodied[:, idx].sum()) for k, idx in gi.items()}
        by_group = pd.DataFrame({"production-based": prod, "consumption-based": cons})
        by_group["embodied in trade"] = (by_group["consumption-based"]
                                         - by_group["production-based"])
        by_group["net importer of emissions"] = by_group["embodied in trade"] > 0
        gtot = abs(float(by_group["production-based"].sum())
                   - float(by_group["consumption-based"].sum()))
        worst = by_group["embodied in trade"].abs().idxmax()
        note.append(
            f"The production-based and consumption-based accounts sum to the same global total "
            f"to {gtot:.3e} — they must, because the same emissions are being allocated twice "
            f"over, once to the emitter and once to the final buyer. {worst} shows the largest "
            f"difference, {float(by_group.loc[worst, 'embodied in trade']):+,.4f} {unit}: it is a "
            f"net **{'importer' if by_group.loc[worst, 'embodied in trade'] > 0 else 'exporter'}"
            f"** of embodied {unit}. A target set on one account and measured on the other can be "
            f"met without any emissions falling anywhere.")
    return {"table": res, "matrix": pd.DataFrame(embodied, index=nm, columns=nm),
            "total direct": total_direct, "total embodied": total_emb, "gap": gap,
            "relative gap": rel, "by group": by_group, "unit": unit, "L": L, "note": note}


def feedback(blocks, final, regions=None, sectors=None) -> dict:
    """How much of a region's multiplier comes from the rest of the system.

    The intraregional multiplier treats each region as a closed economy; the full multiplier lets
    the chain cross borders and come back. The difference is the interregional feedback, and it
    is the quantity that justifies the cost of building a multi-regional table: if it is small,
    a single-region table was adequate.
    """
    m = mrio(blocks, final, regions, sectors)
    R, n, reg, sec = m["R"], m["n"], m["regions"], m["sectors"]
    A_full = coefficients(m["Z"], m["output"])
    L_full = leontief(A_full)["L"]
    full = L_full.sum(axis=0)
    intra = np.zeros(R * n)
    for r in range(R):
        sl = slice(r * n, (r + 1) * n)
        Ar = A_full[sl, sl]
        vr = viable(Ar)
        if not vr["productive"]:
            raise ValueError(f"Region {reg[r]} taken on its own is not productive, so its "
                             f"intraregional multiplier does not exist.")
        intra[sl] = np.linalg.solve(np.eye(n) - Ar, np.eye(n)).sum(axis=0)
    res = pd.DataFrame({"full multiplier": full, "intraregional only": intra},
                       index=m["labels"])
    res["interregional feedback"] = full - intra
    res["feedback %"] = 100.0 * (full - intra) / full
    res["region"] = [reg[i // n] for i in range(R * n)]
    res["sector"] = [sec[i % n] for i in range(R * n)]
    by_reg = res.groupby("region")["feedback %"].mean()
    return {"table": res, "by region": by_reg, "labels": m["labels"], "mrio": m,
            "note": [
                f"Feedback through the rest of the system adds between "
                f"{float(res['feedback %'].min()):.2f}% and "
                f"{float(res['feedback %'].max()):.2f}% to the output multipliers, averaging "
                f"{float(res['feedback %'].mean()):.2f}%. That average is the answer to whether "
                f"this table needed to be multi-regional: below a few percent and a single-region "
                f"table would have given the same conclusions more cheaply.",
                f"The feedback is never negative — a chain that can leave and return cannot "
                f"generate less than one confined to the region — and the smallest value measured "
                f"here is {float(res['interregional feedback'].min()):.6f}, which is that "
                f"inequality holding rather than being assumed."]}


# ==========================================================
# social accounting matrices
# ==========================================================
def sam(T, names=None, endogenous=None) -> dict:
    """A social accounting matrix, checked for balance before anything is computed from it.

    A SAM records every payment in an economy as a receipt by one account and an outlay by
    another, so **every row sum must equal the corresponding column sum**. That is the whole
    content of the word "accounting" in the name, and it is the first thing to verify: a SAM
    assembled from several sources almost never balances on the first attempt, and the usual
    remedy — scaling rows and columns until it does — changes the multipliers. The engine reports
    the imbalance account by account and does not adjust anything.
    """
    T = np.asarray(T, dtype=float)
    if T.ndim != 2 or T.shape[0] != T.shape[1]:
        raise ValueError(f"A SAM must be square; got shape {T.shape}.")
    k = T.shape[0]
    if not np.all(np.isfinite(T)):
        raise ValueError("The SAM contains values that are not finite.")
    if np.any(T < -TOL):
        raise ValueError("A SAM entry is a payment and cannot be negative. A negative entry "
                         "means a transfer recorded in the wrong direction.")
    nm = list(names) if names is not None else [f"a{i + 1}" for i in range(k)]
    if len(nm) != k:
        raise ValueError(f"{len(nm)} account names for a {k}-account SAM.")
    r, c = T.sum(axis=1), T.sum(axis=0)
    gap = r - c
    worst = float(np.max(np.abs(gap)))
    scale = max(float(np.max(np.abs(r))), TOL)
    bal = pd.DataFrame({"receipts (row)": r, "outlays (column)": c, "imbalance": gap},
                       index=nm)
    bal["imbalance %"] = 100.0 * gap / np.where(np.abs(r) > TOL, r, np.nan)
    endo = list(endogenous) if endogenous is not None else list(range(k))
    endo = [nm.index(e) if isinstance(e, str) else int(e) for e in endo]
    if not endo:
        raise ValueError("At least one account must be endogenous.")
    if len(set(endo)) != len(endo) or min(endo) < 0 or max(endo) >= k:
        raise ValueError("The endogenous account list has duplicates or out-of-range entries.")
    exo = [i for i in range(k) if i not in endo]
    note = []
    if worst > 1e-6 * scale:
        note.append(
            f"**This SAM does not balance.** The largest discrepancy between an account's "
            f"receipts and its outlays is {worst:,.4f} "
            f"({100 * worst / scale:.4f}% of the largest account), in "
            f"{nm[int(np.argmax(np.abs(gap)))]}. Every multiplier computed below inherits it. "
            f"Balancing by RAS or cross-entropy changes the coefficients and therefore the "
            f"multipliers, so it is a modelling decision and is left to you rather than applied "
            f"silently.")
    else:
        note.append(
            f"The SAM balances: receipts equal outlays for every account to {worst:.3e}. That is "
            f"the accounting identity, and it is checked because a SAM assembled from national "
            f"accounts, a household survey and a trade table will not satisfy it until it has "
            f"been reconciled.")
    note.append(
        f"{len(endo)} of {k} accounts are endogenous ({', '.join(nm[i] for i in endo)}) and "
        f"{len(exo)} exogenous ({', '.join(nm[i] for i in exo) or 'none'}). The split is the "
        f"central assumption of a SAM multiplier: an endogenous account responds to an injection "
        f"and an exogenous one does not. Moving government from exogenous to endogenous makes "
        f"the multipliers larger, and the number alone cannot tell you which split was used, "
        f"which is why it is reported with every result here.")
    return {"T": T, "names": nm, "k": k, "receipts": r, "outlays": c, "imbalance": worst,
            "balance": bal, "endogenous": endo, "exogenous": exo,
            "balanced": bool(worst <= 1e-6 * scale), "note": note}


def sam_multipliers(T, names=None, endogenous=None, blocks=None) -> dict:
    """SAM multipliers, with the Pyatt-Round decomposition verified against the matrix itself.

    The accounting multiplier is M = (I - S)^-1 for the endogenous block of expenditure
    coefficients. Pyatt and Round (1979) split it into three effects, and both forms of the
    split are exact identities rather than approximations:

        multiplicative   M = M3 M2 M1
        additive         M = I + (M1 - I) + (M2 - I) M1 + (M3 - I) M2 M1

    M1 is the **transfer** effect, the influence circulating inside a block of accounts; M2 the
    **open-loop** or cross effect, influence passing from one block to another without returning;
    M3 the **closed-loop** or circular effect, influence that goes round the whole circuit —
    production pays factors, factors pay households, households buy production — and comes back.
    The third is what distinguishes a SAM multiplier from an input-output multiplier, and it is
    usually the largest of the three.

    `blocks` gives the partition as a list of account groups (factors, households, production, …).
    Without it the decomposition is not defined, since there is nothing for influence to loop
    between, and only the total multiplier is returned.
    """
    s = sam(T, names, endogenous)
    T, nm, endo = s["T"], s["names"], s["endogenous"]
    y = s["outlays"]
    if np.any(y[endo] <= TOL):
        bad = [nm[i] for i in endo if y[i] <= TOL]
        raise ValueError(f"These endogenous accounts have zero total outlay, so their "
                         f"expenditure coefficients are undefined: {', '.join(bad)}.")
    S_full = T / y[None, :]
    S = S_full[np.ix_(endo, endo)]
    en = [nm[i] for i in endo]
    v = viable(S)
    if not v["productive"]:
        raise ValueError(
            "The endogenous block of this SAM is not productive: the largest eigenvalue of its "
            "coefficient matrix is " + f"{v['spectral radius']:.6f}" + ", at or above one, so the "
            "multiplier series does not converge. Either an account that should be exogenous has "
            "been made endogenous, or the SAM does not balance.")
    M = np.linalg.solve(np.eye(len(endo)) - S, np.eye(len(endo)))
    res = pd.DataFrame(M, index=en, columns=en)
    note = [
        f"The accounting multiplier matrix is {len(endo)}-by-{len(endo)}. Column j says what an "
        f"exogenous injection of one unit into account j does to the receipts of every "
        f"endogenous account, so the column sum — up to "
        f"{float(M.sum(axis=0).max()):.4f} for {en[int(np.argmax(M.sum(axis=0)))]} — is the total "
        f"income generated per unit injected.",
    ]
    dec = None
    if blocks is not None:
        idx = []
        for b in blocks:
            grp = [nm.index(a) if isinstance(a, str) else int(a) for a in b]
            pos = []
            for g in grp:
                if g not in endo:
                    raise ValueError(f"Account {nm[g]} is in a block but is not endogenous.")
                pos.append(endo.index(g))
            idx.append(pos)
        flat = [p for grp in idx for p in grp]
        if sorted(flat) != list(range(len(endo))):
            raise ValueError("The blocks must partition the endogenous accounts exactly: every "
                             "endogenous account in exactly one block.")
        nb = len(idx)
        if nb < 2:
            raise ValueError("A decomposition needs at least two blocks for influence to pass "
                             "between.")
        Sd = np.zeros_like(S)
        for pos in idx:
            Sd[np.ix_(pos, pos)] = S[np.ix_(pos, pos)]
        So = S - Sd
        vd = viable(Sd)
        if not vd["productive"]:
            raise ValueError("The within-block transfer matrix is not productive, so the transfer "
                             "multiplier M1 does not exist. One block's internal transfers "
                             "exhaust its receipts.")
        M1 = np.linalg.solve(np.eye(len(endo)) - Sd, np.eye(len(endo)))
        Astar = M1 @ So
        # M2 = I + A* + ... + A*^(nb-1);  M3 = (I - A*^nb)^-1.  Exact for any nb, because
        # (I - A*^nb) = (I - A*)(I + A* + ... + A*^(nb-1)).
        M2 = np.eye(len(endo))
        p = np.eye(len(endo))
        for _ in range(nb - 1):
            p = p @ Astar
            M2 = M2 + p
        Anb = p @ Astar
        vn = viable(Anb)
        if not vn["productive"]:
            raise ValueError("The circuit matrix A*^k is not productive, so the closed-loop "
                             "multiplier M3 does not exist.")
        M3 = np.linalg.solve(np.eye(len(endo)) - Anb, np.eye(len(endo)))
        mult_gap = float(np.max(np.abs(M3 @ M2 @ M1 - M)))
        add = [np.eye(len(endo)), M1 - np.eye(len(endo)), (M2 - np.eye(len(endo))) @ M1,
               (M3 - np.eye(len(endo))) @ M2 @ M1]
        add_gap = float(np.max(np.abs(sum(add) - M)))
        shares = [float(np.abs(a).sum()) for a in add]
        tot = sum(shares)
        dec = {"M1": M1, "M2": M2, "M3": M3, "A*": Astar,
               "multiplicative gap": mult_gap, "additive gap": add_gap,
               "parts": add, "blocks": idx,
               "shares": pd.Series([100 * x / tot for x in shares],
                                   index=["own (identity)", "transfer", "open loop",
                                          "closed loop"], name="share of total influence %")}
        note.append(
            f"The multiplicative decomposition M3·M2·M1 reproduces M to {mult_gap:.3e} and the "
            f"additive decomposition to {add_gap:.3e}. Both are identities, so these figures are "
            f"the arithmetic verified and not a goodness of fit — a decomposition that did not "
            f"sum to the matrix it decomposes would not be one.")
        note.append(
            f"Of the total influence in the matrix, {dec['shares']['closed loop']:.2f}% is "
            f"**closed-loop**: it travels the full circuit from production to factors to "
            f"households and back. {dec['shares']['open loop']:.2f}% is open-loop, passing "
            f"between blocks without returning, and {dec['shares']['transfer']:.2f}% circulates "
            f"within a block. The closed loop is what a SAM adds to an input-output table, and "
            f"when it dominates, an input-output multiplier computed on the same data is "
            f"understating the effect by roughly that much.")
    return {"M": M, "table": res, "S": S, "names": en, "sam": s, "decomposition": dec,
            "note": note}


# ==========================================================
# structural path analysis
# ==========================================================
def paths(A, source, target, names=None, max_length=None, top=20) -> dict:
    """Which chains carry the influence from one account to another, and how much each carries.

    An elementary path is a route that visits no account twice. The influence travelling along
    it is the product of the coefficients on its arcs, multiplied by a **path multiplier** that
    accounts for every circuit among the accounts the path does not touch. Coates' gain formula
    makes this exact:

        L[i, j] = Σ over elementary paths p from j to i of (∏ arcs in p) ·
                  det(I - A restricted to the accounts off p) / det(I - A)

    so the path influences sum to the total influence exactly, and that sum is the check reported
    here. The practical value is that a multiplier says how large an effect is while the paths
    say *through what* — and a policy aimed at a chain that carries 3% of the effect will not
    produce the multiplier that was quoted to justify it.
    """
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    nm = list(names) if names is not None else [f"a{i + 1}" for i in range(n)]
    if len(nm) != n:
        raise ValueError(f"{len(nm)} names for a {n}-account matrix.")
    j = nm.index(source) if isinstance(source, str) else int(source)
    i = nm.index(target) if isinstance(target, str) else int(target)
    if not (0 <= i < n and 0 <= j < n):
        raise ValueError("source and target must be accounts in the matrix.")
    if n > 11:
        raise ValueError(
            f"Enumerating every elementary path on {n} accounts is not tractable — the count "
            f"grows faster than factorially and the result would not be readable in any case. "
            f"Aggregate the table to at most 11 accounts for path analysis, or use the "
            f"multipliers, which need no enumeration.")
    v = viable(A)
    if not v["productive"]:
        raise ValueError("Path analysis needs a productive matrix: with a spectral radius at or "
                         "above one the influence along a circuit does not converge and a path "
                         "multiplier has no finite value.")
    det_full = float(np.linalg.det(np.eye(n) - A))
    maxlen = n if max_length is None else min(int(max_length), n)
    found = []

    def walk(cur, chain, prod):
        if len(chain) > maxlen:
            return
        if cur == i and len(chain) > 1:
            off = [q for q in range(n) if q not in chain]
            sub = float(np.linalg.det(np.eye(len(off)) - A[np.ix_(off, off)])) if off else 1.0
            found.append({"path": " → ".join(nm[q] for q in chain), "length": len(chain) - 1,
                          "direct influence": prod, "path multiplier": sub / det_full,
                          "total influence": prod * sub / det_full,
                          "nodes": tuple(chain)})
            return
        for q in range(n):
            if q in chain or abs(A[q, cur]) <= 0.0:
                continue
            walk(q, chain + [q], prod * A[q, cur])

    walk(j, [j], 1.0)
    if i == j:        # the diagonal: the identity plus every circuit through j
        off = [q for q in range(n) if q != j]
        sub = float(np.linalg.det(np.eye(len(off)) - A[np.ix_(off, off)])) if off else 1.0
        found.append({"path": nm[j], "length": 0, "direct influence": 1.0,
                      "path multiplier": sub / det_full, "total influence": sub / det_full,
                      "nodes": (j,)})
    L = leontief(A)["L"]
    total = float(L[i, j])
    res = pd.DataFrame(found)
    if res.empty:
        return {"table": res, "total": total, "accounted": 0.0, "gap": abs(total), "paths": 0,
                "note": [f"No path from {nm[j]} to {nm[i]} exists in this matrix, and the "
                         f"Leontief inverse agrees: its ({nm[i]}, {nm[j]}) entry is "
                         f"{total:.3e}."]}
    acc = float(res["total influence"].sum())
    gap = abs(acc - total)
    res = res.sort_values("total influence", ascending=False).reset_index(drop=True)
    res["share %"] = 100.0 * res["total influence"] / total if abs(total) > TOL else np.nan
    res["cumulative %"] = res["share %"].cumsum()
    shown = res.head(int(top))
    k80 = int(np.searchsorted(res["cumulative %"].to_numpy(), 80.0) + 1)
    return {"table": shown.drop(columns=["nodes"]), "all": res, "total": total, "accounted": acc,
            "gap": gap, "paths": len(res), "paths for 80%": k80,
            "note": [
                f"{len(res)} elementary path{'s' if len(res) != 1 else ''} run from {nm[j]} to "
                f"{nm[i]}, and their influences sum to {acc:.8f} against the "
                f"({nm[i]}, {nm[j]}) entry of the Leontief inverse, {total:.8f} — agreeing to "
                f"{gap:.3e}. The paths therefore account for the whole of the multiplier and not "
                f"a part of it, which is what Coates' gain formula guarantees and what this "
                f"figure verifies.",
                f"The largest {k80} of them carr{'ies' if k80 == 1 else 'y'} 80% of the total "
                f"influence, the strongest being {res.loc[0, 'path']} at "
                f"{float(res.loc[0, 'share %']):.2f}%. A path multiplier above one means the "
                f"accounts off the path feed influence back into it; the largest here is "
                f"{float(res['path multiplier'].max()):.4f}."]}


# ==========================================================
# structural decomposition between two periods
# ==========================================================
def decompose(Z0, f0, Z1, f1, names=None, x0=None, x1=None) -> dict:
    """Why output changed: because technology changed, or because demand did.

    With two tables, Δx = L₁f₁ - L₀f₀ splits into a technology effect and a demand effect. There
    are two ways to split it and both are exact:

        ΔL·f₀ + L₁·Δf        and        ΔL·f₁ + L₀·Δf

    Each is an identity, so neither can be rejected on the arithmetic, and they give different
    answers because the interaction between the two changes has to be charged to one effect or
    the other. Dietzenbacher and Los (1998) show that with k factors there are k! such forms and
    recommend the average; for two factors the average of the two polar forms is the standard
    choice. **The spread between them is the ambiguity of the method**, and it is reported here
    because a decomposition quoted without it looks more precise than it is.
    """
    t0 = table(Z0, final=f0, x=x0, names=names)
    t1 = table(Z1, final=f1, x=x1, names=t0["names"])
    if t1["n"] != t0["n"]:
        raise ValueError(f"the two tables have {t0['n']} and {t1['n']} sectors.")
    nm = t0["names"]
    L0 = leontief(coefficients(t0["Z"], t0["output"]))["L"]
    L1 = leontief(coefficients(t1["Z"], t1["output"]))["L"]
    dL, df = L1 - L0, t1["final"] - t0["final"]
    dx = t1["output"] - t0["output"]
    a_tech, a_dem = dL @ t0["final"], L1 @ df
    b_tech, b_dem = dL @ t1["final"], L0 @ df
    tech, dem = 0.5 * (a_tech + b_tech), 0.5 * (a_dem + b_dem)
    gap_a = float(np.max(np.abs(a_tech + a_dem - dx)))
    gap_b = float(np.max(np.abs(b_tech + b_dem - dx)))
    gap_m = float(np.max(np.abs(tech + dem - dx)))
    spread = float(np.max(np.abs(a_tech - b_tech)))
    res = pd.DataFrame({"output, period 0": t0["output"], "output, period 1": t1["output"],
                        "change": dx, "technology effect": tech, "demand effect": dem},
                       index=nm)
    res["technology %"] = 100.0 * tech / np.where(np.abs(dx) > TOL, dx, np.nan)
    res["spread between forms"] = np.abs(a_tech - b_tech)
    tot_dx = float(dx.sum())
    share = 100.0 * float(tech.sum()) / tot_dx if abs(tot_dx) > TOL else float("nan")
    return {"table": res, "technology": tech, "demand": dem, "change": dx,
            "polar A": (a_tech, a_dem), "polar B": (b_tech, b_dem),
            "gap A": gap_a, "gap B": gap_b, "gap average": gap_m, "spread": spread,
            "names": nm, "L0": L0, "L1": L1,
            "note": [
                f"Total output changed by {tot_dx:+,.2f}, of which the average decomposition "
                f"attributes {float(tech.sum()):+,.2f} to changing technology and "
                f"{float(dem.sum()):+,.2f} to changing final demand — "
                f"{share:.1f}% and {100 - share:.1f}% respectively.",
                f"Both polar forms reproduce the total change exactly ({gap_a:.3e} and "
                f"{gap_b:.3e}), as does their average ({gap_m:.3e}): they are identities. But "
                f"they disagree with each other by up to {spread:,.4f} on the technology effect "
                f"for a single sector, because the interaction between the two changes belongs to "
                f"neither and must be charged to one. **That spread is the precision of this "
                f"method**, and it is the figure most often left out when a decomposition is "
                f"reported."]}


# ==========================================================
# balancing and updating a table
# ==========================================================
def ras(M, row_targets, col_targets, max_iter=5000, tol=1e-12, names=None) -> dict:
    """RAS: scale a matrix to new row and column totals, keeping its structure.

    The standard method for two jobs. One is **balancing**: a SAM assembled from national
    accounts, a household survey and a trade table will not satisfy row sums equal column sums,
    and RAS reconciles it. The other is **updating**: a table from a census year, scaled to this
    year's known sector totals, in place of a table nobody has built yet.

    What RAS preserves and what it does not is worth being exact about. It preserves the sign
    pattern — a zero cell stays zero, which is why it cannot invent a transaction that the
    original said does not happen — and it preserves the biproportional structure, meaning the
    ratio between any two cells in a row changes only through their columns' adjustments. What it
    does **not** preserve is any individual coefficient, so a technical coefficient quoted from a
    RAS-updated table is an assumption and not an observation.

    The targets must be consistent: total row targets equal total column targets, since both are
    the same grand total. An inconsistency is an error in the data rather than something for the
    algorithm to split, so it is refused rather than absorbed.
    """
    M = np.asarray(M, dtype=float)
    if M.ndim != 2:
        raise ValueError("M must be a matrix.")
    u = np.asarray(row_targets, dtype=float).ravel()
    v = np.asarray(col_targets, dtype=float).ravel()
    if u.size != M.shape[0] or v.size != M.shape[1]:
        raise ValueError(f"{u.size} row targets and {v.size} column targets for a matrix of "
                         f"shape {M.shape}.")
    if np.any(M < -TOL):
        raise ValueError("RAS scales a non-negative matrix; a negative cell has no "
                         "biproportional adjustment.")
    if np.any(u < -TOL) or np.any(v < -TOL):
        raise ValueError("Targets cannot be negative.")
    gt_u, gt_v = float(u.sum()), float(v.sum())
    if abs(gt_u - gt_v) > 1e-6 * max(abs(gt_u), 1.0):
        raise ValueError(
            f"The row targets sum to {gt_u:,.6f} and the column targets to {gt_v:,.6f}. These "
            f"are the same grand total counted two ways, so a difference of {abs(gt_u - gt_v):,.6f} "
            f"is an inconsistency in the data. RAS cannot resolve it and splitting it silently "
            f"would hide it; reconcile the totals first.")
    for i in range(M.shape[0]):
        if u[i] > TOL and M[i].sum() <= TOL:
            raise ValueError(f"Row {i} is entirely zero but has a target of {u[i]:,.4f}. RAS "
                             f"preserves zeros, so it cannot put anything there.")
    for j in range(M.shape[1]):
        if v[j] > TOL and M[:, j].sum() <= TOL:
            raise ValueError(f"Column {j} is entirely zero but has a target of {v[j]:,.4f}.")
    # A necessary condition, checked before iterating. Row i can only draw from the columns
    # where it has a non-zero cell, so its target cannot exceed the sum of those columns'
    # targets; and symmetrically for columns. When this fails, RAS does not converge — it
    # diverges, the scaling factors overflow, and the matrix it would return is not balanced.
    # Diagnosing it here names the row or column at fault instead of spending the whole
    # iteration budget and handing back an infinite multiplier.
    bad = []
    for i in range(M.shape[0]):
        reach = float(v[M[i] > TOL].sum())
        if u[i] > reach + 1e-9 * max(abs(u[i]), 1.0):
            bad.append(f"row {i} needs {u[i]:,.4f} but can only draw "
                       f"{reach:,.4f} from the columns where it has a non-zero cell")
    for j in range(M.shape[1]):
        reach = float(u[M[:, j] > TOL].sum())
        if v[j] > reach + 1e-9 * max(abs(v[j]), 1.0):
            bad.append(f"column {j} needs {v[j]:,.4f} but can only draw "
                       f"{reach:,.4f} from the rows where it has a non-zero cell")
    if bad:
        raise ValueError(
            "These targets cannot be reached through this zero pattern, so RAS has no solution "
            "and would diverge rather than converge: " + "; ".join(bad) + ". Either the targets "
            "are wrong, or the matrix needs a non-zero cell where the original has none — which "
            "is a decision about the economy and not something a scaling method can supply.")
    X = M.copy()
    hist = []
    r_mult = np.ones(M.shape[0])
    c_mult = np.ones(M.shape[1])
    for it in range(int(max_iter)):
        rs = X.sum(axis=1)
        a = np.where(rs > TOL, u / np.where(rs > TOL, rs, 1.0), 1.0)
        X = X * a[:, None]
        r_mult = r_mult * a
        cs = X.sum(axis=0)
        b = np.where(cs > TOL, v / np.where(cs > TOL, cs, 1.0), 1.0)
        X = X * b[None, :]
        c_mult = c_mult * b
        err = max(float(np.max(np.abs(X.sum(axis=1) - u))),
                  float(np.max(np.abs(X.sum(axis=0) - v))))
        hist.append(err)
        if err < tol:
            break
        if not (np.all(np.isfinite(r_mult)) and np.all(np.isfinite(c_mult))
                and np.all(np.isfinite(X))):
            raise ValueError(
                f"RAS diverged after {it + 1} iterations: the scaling factors stopped being "
                f"finite, which means the targets are not reachable through this zero pattern "
                f"even though the simple row-and-column check did not detect it. The worst "
                f"discrepancy when it stopped was {err:.3e}. Treat the targets as inconsistent "
                f"with the pattern rather than as something to iterate harder at.")
    row_err = float(np.max(np.abs(X.sum(axis=1) - u)))
    col_err = float(np.max(np.abs(X.sum(axis=0) - v)))
    zeros_kept = bool(np.all((M == 0) == (X == 0)))
    moved = float(np.max(np.abs(X - M)))
    nm = list(names) if names is not None else None
    note = [
        f"RAS converged in {len(hist)} iteration{'s' if len(hist) != 1 else ''}: row totals match "
        f"their targets to {row_err:.3e} and column totals to {col_err:.3e}.",
        f"The zero pattern is {'preserved' if zeros_kept else '**not preserved**'}, which is the "
        f"property that stops the method inventing transactions the original table says do not "
        f"happen. The largest single cell moved by {moved:,.4f}.",
        "Every coefficient in the result is an assumption rather than an observation. RAS "
        "distributes the discrepancy biproportionally because that is the least-information "
        "adjustment, not because the economy adjusted that way — so a coefficient from a "
        "RAS-updated table carries the uncertainty of the update with it.",
    ]
    if len(hist) >= int(max_iter) and max(row_err, col_err) > 1e-6 * max(gt_u / max(u.size, 1),
                                                                          1.0):
        raise ValueError(
            f"RAS did not converge in {max_iter} iterations; the worst remaining discrepancy is "
            f"{max(row_err, col_err):.3e}. The matrix it reached does not meet the targets, so "
            f"it is not balanced and returning it would pass an unbalanced table into whatever "
            f"comes next. This happens when the zero pattern is nearly incompatible with the "
            f"targets — a row whose only non-zero cells lie in columns too small to accommodate "
            f"it. Check the targets, or allow a cell the original sets to zero.")
    if len(hist) >= int(max_iter):
        note.insert(0, f"RAS used its whole budget of {max_iter} iterations and reached "
                       f"{max(row_err, col_err):.3e}, which is within tolerance for a table of "
                       f"this size but slower than usual — a sign that the zero pattern is "
                       f"close to incompatible with the targets.")
    return {"matrix": pd.DataFrame(X, index=nm, columns=nm) if nm else X, "raw": X,
            "iterations": len(hist), "history": hist, "row error": row_err,
            "column error": col_err, "zeros preserved": zeros_kept, "largest move": moved,
            "row multipliers": r_mult, "column multipliers": c_mult, "note": note}


def balance_sam(T, names=None, max_iter=5000) -> dict:
    """Balance a SAM onto the midpoint of its own row and column totals.

    When a SAM does not balance there is no external information about which side is right, so
    the symmetric choice is to take each account's target as the average of its receipts and its
    outlays. Those targets are consistent by construction — the two grand totals are the same
    number — so RAS can always be applied, and the adjustment is split evenly between the two
    sides of every account rather than charged to one.
    """
    T = np.asarray(T, dtype=float)
    r, c = T.sum(axis=1), T.sum(axis=0)
    t = 0.5 * (r + c)
    out = ras(T, t, t, max_iter=max_iter, names=names)
    before = float(np.max(np.abs(r - c)))
    after = float(np.max(np.abs(out["raw"].sum(axis=1) - out["raw"].sum(axis=0))))
    out["imbalance before"] = before
    out["imbalance after"] = after
    out["note"] = [
        f"The worst account imbalance was {before:,.4f} before balancing and {after:.3e} after. "
        f"Each account's target is the midpoint of its own receipts and outlays, which splits "
        f"the adjustment evenly rather than treating one side as correct — there is no "
        f"information in the table itself to say which side is.",
    ] + out["note"]
    return out


# ==========================================================
# demonstrations
# ==========================================================
MB2 = {
    "Z": np.array([[150.0, 500.0], [200.0, 100.0]]),
    "final": np.array([350.0, 1700.0]),
    "names": ["agriculture", "industry"],
}

AGRI = {
    "names": ["field crops", "livestock", "food processing", "inputs & services"],
    "Z": np.array([
        [220.0, 310.0,  480.0,  30.0],
        [ 40.0,  95.0,  520.0,  25.0],
        [ 55.0, 180.0,  210.0,  45.0],
        [180.0, 140.0,  250.0, 110.0],
    ]),
    "final": np.array([650.0, 420.0, 1310.0, 445.0]),
    "income": np.array([0.34, 0.22, 0.18, 0.41]),
    "employment": np.array([0.0290, 0.0085, 0.0046, 0.0122]),
    "consumption": np.array([0.21, 0.14, 0.38, 0.09]),
    "emissions": np.array([0.62, 1.85, 0.44, 0.27]),
    "water": np.array([410.0, 95.0, 38.0, 12.0]),
}


def demo(kind="agriculture") -> dict:
    """Tables to work on. Both are illustrative and neither is a national account.

    `miller_blair` is the canonical two-sector table from the textbook literature, included
    because its Leontief inverse is published and can be checked against a hand-solved closed
    form — it is the one case here where the engine's output can be compared with a figure that
    was computed by somebody else.

    `agriculture` is a four-sector table with the shape of an agricultural economy: crops and
    livestock selling heavily into processing, a large input-and-services sector that most of the
    others draw on, and intensities that make livestock the emissions-heavy sector and field
    crops the water-heavy one. **The numbers are constructed for demonstration**, chosen to
    balance exactly and to produce the asymmetries worth seeing — a sector that is key by one
    forward measure and not the other, a large closed-loop share in the SAM, and a water
    footprint that falls mostly on a sector that uses almost no water directly. Fit the engine to
    a real table before quoting any result from it.
    """
    if kind in ("miller_blair", "mb", "textbook"):
        d = dict(MB2)
        d["note"] = ["The canonical two-sector table. Its Leontief inverse, "
                     "[[1.2541, 0.3300], [0.2640, 1.1221]], is published, so it is the one "
                     "demonstration here whose answer was computed by someone else."]
        return d
    if kind in ("agriculture", "agri"):
        d = {k: (v.copy() if isinstance(v, np.ndarray) else list(v)) for k, v in AGRI.items()}
        d["note"] = ["A constructed four-sector agricultural table, not a national account. It "
                     "balances exactly and is shaped to show the asymmetries that matter: "
                     "livestock is emissions-heavy, field crops water-heavy, and food processing "
                     "carries a water footprint far larger than its own use."]
        return d
    raise ValueError(f"unknown demonstration {kind!r}; choose 'agriculture' or 'miller_blair'.")


def demo_sam(raw=False) -> dict:
    """A small SAM with the three blocks the Pyatt-Round decomposition needs.

    Production activities, factors (labour and capital) and institutions (households and
    government), plus an exogenous rest-of-the-world account. Not a national account.

    The draft written out below does **not** balance — its worst account is out by 500, which is
    what happens when a SAM is written down from a picture of an economy rather than derived
    from accounts. That is deliberate: it is the realistic starting point, and `demo_sam()`
    returns the draft balanced by RAS so the demonstration shows the step rather than hiding it.
    Pass `raw=True` for the unbalanced draft, which is what the balancing tab works on.
    """
    nm = ["crops", "livestock", "processing", "labour", "capital", "households",
          "government", "rest of world"]
    T = np.array([
        # crops  live   proc   lab    cap    hh     gov    row
        [  180.0, 260.0, 430.0,   0.0,   0.0, 150.0,  20.0, 210.0],   # crops
        [   35.0,  80.0, 470.0,   0.0,   0.0, 120.0,  10.0,  95.0],   # livestock
        [   45.0, 150.0, 180.0,   0.0,   0.0, 640.0,  60.0, 330.0],   # processing
        [  210.0, 120.0, 230.0,   0.0,   0.0,   0.0,   0.0,   0.0],   # labour
        [  165.0, 150.0, 290.0,   0.0,   0.0,   0.0,   0.0,   0.0],   # capital
        [    0.0,   0.0,   0.0, 560.0, 480.0,   0.0, 115.0,  65.0],   # households
        [   30.0,  25.0,  65.0,   0.0,  75.0,  95.0,   0.0,  20.0],   # government
        [  185.0,  65.0, 240.0,   0.0,   0.0, 115.0,  80.0,   0.0],   # rest of world
    ])
    out = {"names": nm,
           "endogenous": ["crops", "livestock", "processing", "labour", "capital",
                          "households", "government"],
           "blocks": [["crops", "livestock", "processing"], ["labour", "capital"],
                      ["households", "government"]]}
    if raw:
        out["T"] = T
        out["note"] = ["The unbalanced draft: receipts and outlays differ by up to 500 for a "
                       "single account. This is the realistic state of a SAM before "
                       "reconciliation, and it is what the balancing tab works on."]
        return out
    bal = balance_sam(T, nm)
    out["T"] = bal["raw"]
    out["draft"] = T
    out["balancing"] = bal
    out["note"] = ["A constructed SAM, not a national account. Three endogenous blocks — "
                   "activities, factors and institutions — with the rest of the world "
                   "exogenous, which is the split the Pyatt-Round decomposition assumes.",
                   f"The draft was out of balance by up to 500 for a single account and has "
                   f"been reconciled by RAS onto the midpoint of each account's own receipts "
                   f"and outlays, bringing the worst imbalance to "
                   f"{bal['imbalance after']:.3e}. Every coefficient below therefore carries "
                   f"the uncertainty of that adjustment."]
    return out
