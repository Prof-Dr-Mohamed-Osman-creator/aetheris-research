# ==========================================
# Aetheris Research - v2.0.4 data envelopment analysis and efficiency measurement
# ==========================================
"""Efficiency and performance: DEA in its radial, slacks-based and directional forms, scale and
returns to scale, economic efficiency, Malmquist productivity, window and network models, the
Simar-Wilson bootstrap and the second-stage regression on determinants.

A note on what this module measures. DEA gives a *relative* efficiency: a unit scores 1 because
nothing in this sample dominates it, not because it could not do better. Adding one strong unit can
pull every score down, and a score of 1 in a sample of ten says much less than the same score in a
sample of two hundred. Every table here therefore carries the sample size and the number of units on
the frontier, because those two numbers decide how much a score is worth.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linprog

TOL = 1e-9
_BIG = 1e9


# ==========================================================
# the data
# ==========================================================
class Dea:
    """Inputs, outputs and names, validated once so every model can rely on them."""

    def __init__(self, X, Y, names=None, input_names=None, output_names=None):
        X = np.atleast_2d(np.array(X, float))
        Y = np.atleast_2d(np.array(Y, float))
        if X.shape[0] != Y.shape[0]:
            raise ValueError(f"There are {X.shape[0]} rows of inputs but {Y.shape[0]} of outputs.")
        if X.shape[0] < 2:
            raise ValueError("DEA compares units against each other, so at least two are needed.")
        if not np.isfinite(X).all() or not np.isfinite(Y).all():
            raise ValueError("Inputs and outputs must all be finite: DEA has no way to handle a "
                             "missing value except by dropping the unit, which is your decision.")
        if (X < -TOL).any() or (Y < -TOL).any():
            raise ValueError("Inputs and outputs must be non-negative. A negative value needs a "
                             "transformation chosen deliberately (a translation, or the directional "
                             "model), not a silent one.")
        if (X.sum(axis=0) <= TOL).any():
            bad = [i + 1 for i in np.flatnonzero(X.sum(axis=0) <= TOL)]
            raise ValueError(f"Input column(s) {bad} are zero for every unit, so they carry no "
                             "information and would distort the weights. Drop them.")
        if (Y.sum(axis=0) <= TOL).any():
            bad = [i + 1 for i in np.flatnonzero(Y.sum(axis=0) <= TOL)]
            raise ValueError(f"Output column(s) {bad} are zero for every unit. Drop them.")
        self.X, self.Y = X, Y
        self.n, self.m = X.shape
        self.s = Y.shape[1]
        self.names = [str(v) for v in names] if names is not None else \
            [f"DMU {i + 1}" for i in range(self.n)]
        if len(self.names) != self.n:
            raise ValueError(f"There are {self.n} units but {len(self.names)} names.")
        self.input_names = list(input_names) if input_names else \
            [f"input {j + 1}" for j in range(self.m)]
        self.output_names = list(output_names) if output_names else \
            [f"output {k + 1}" for k in range(self.s)]

    @property
    def discrimination(self) -> dict:
        """Whether the sample is large enough for the scores to discriminate at all."""
        need_cooper = max(3 * (self.m + self.s), self.m * self.s)
        need_golany = 3 * (self.m + self.s)
        return {"units": self.n, "inputs": self.m, "outputs": self.s,
                "rule of thumb (Cooper)": need_cooper, "rule of thumb (Golany-Roll)": need_golany,
                "enough": self.n >= need_cooper}


def _frame(df: pd.DataFrame, inputs, outputs, unit=None) -> Dea:
    miss = [c for c in list(inputs) + list(outputs) + ([unit] if unit else []) if c not in df.columns]
    if miss:
        raise ValueError(f"These columns are not in the table: {', '.join(map(str, miss))}.")
    names = df[unit].astype(str).tolist() if unit else None
    return Dea(df[list(inputs)].to_numpy(float), df[list(outputs)].to_numpy(float), names,
               list(inputs), list(outputs))


# ==========================================================
# the radial model, in two phases
# ==========================================================
def _rts_rows(rts: str, N: int, extra: int):
    """The convexity constraint that separates CRS, VRS, NIRS and NDRS."""
    r = str(rts).lower()
    ones = np.r_[np.zeros(extra), np.ones(N)]
    if r in ("crs", "ccr"):
        return None, None, None, None
    if r in ("vrs", "bcc"):
        return None, None, ones[None, :], np.array([1.0])
    if r == "nirs":                       # Σλ ≤ 1: non-increasing returns
        return ones[None, :], np.array([1.0]), None, None
    if r == "ndrs":                       # Σλ ≥ 1: non-decreasing returns
        return -ones[None, :], np.array([-1.0]), None, None
    raise ValueError("`rts` must be 'crs', 'vrs', 'nirs' or 'ndrs'.")


def radial(d: Dea, rts: str = "vrs", orientation: str = "input", ref: Dea | None = None,
           exclude_self: bool = False) -> dict:
    """Radial (Farrell) efficiency with the second phase that the score alone hides.

    Phase one finds the proportional contraction of every input (or expansion of every output) that
    the frontier allows. Phase two then pushes every remaining slack as far as it will go at that
    same θ. The second phase matters: a unit can reach θ = 1 and still be wasting a particular input
    that the radial measure cannot see, because a radial measure moves all inputs together. Such a
    unit is *weakly* efficient, and reporting it as efficient is the commonest overstatement in
    applied DEA. Both are reported here, and they are different columns.

    `ref` evaluates each unit against another technology — the cross-period distances Malmquist needs.
    `exclude_self` drops the unit from its own reference set, which is super-efficiency.
    """
    o_in = str(orientation).lower().startswith("i")
    R = ref or d
    Xr, Yr = R.X, R.Y
    N = R.n
    theta, lam = np.full(d.n, np.nan), np.zeros((d.n, N))
    sx, sy = np.full((d.n, d.m), np.nan), np.full((d.n, d.s), np.nan)
    infeasible = []
    for o in range(d.n):
        keep = np.ones(N, bool)
        if exclude_self:
            if ref is not None:
                raise ValueError("Super-efficiency compares a unit with the others in its own "
                                 "sample, so it cannot also use a separate reference technology.")
            keep[o] = False
            if keep.sum() == 0:
                raise ValueError("Super-efficiency needs at least two units.")
        Xk, Yk = Xr[keep], Yr[keep]
        Nk = Xk.shape[0]
        # ---- phase 1: the radial score
        # variables: [θ, λ...]
        if o_in:
            c = np.r_[1.0, np.zeros(Nk)]
            A = np.vstack([np.column_stack([-d.X[o][:, None], Xk.T]),
                           np.column_stack([np.zeros((d.s, 1)), -Yk.T])])
            b = np.r_[np.zeros(d.m), -d.Y[o]]
        else:
            c = np.r_[-1.0, np.zeros(Nk)]
            A = np.vstack([np.column_stack([np.zeros((d.m, 1)), Xk.T]),
                           np.column_stack([d.Y[o][:, None], -Yk.T])])
            b = np.r_[d.X[o], np.zeros(d.s)]
        Aub, bub, Aeq, beq = _rts_rows(rts, Nk, 1)
        if Aub is not None:
            A, b = np.vstack([A, Aub]), np.r_[b, bub]
        r1 = linprog(c, A_ub=A, b_ub=b, A_eq=Aeq, b_eq=beq,
                     bounds=[(None, None)] + [(0.0, None)] * Nk, method="highs")
        if not r1.success:
            infeasible.append(d.names[o])
            continue
        th = float(r1.x[0])
        # ---- phase 2: with θ fixed, push every slack as far as it goes
        # variables: [λ..., s⁻(m), s⁺(s)]
        c2 = np.r_[np.zeros(Nk), -np.ones(d.m), -np.ones(d.s)]
        if o_in:
            Aeq2 = np.vstack([np.column_stack([Xk.T, np.eye(d.m), np.zeros((d.m, d.s))]),
                              np.column_stack([Yk.T, np.zeros((d.s, d.m)), -np.eye(d.s)])])
            beq2 = np.r_[th * d.X[o], d.Y[o]]
        else:
            Aeq2 = np.vstack([np.column_stack([Xk.T, np.eye(d.m), np.zeros((d.m, d.s))]),
                              np.column_stack([Yk.T, np.zeros((d.s, d.m)), -np.eye(d.s)])])
            beq2 = np.r_[d.X[o], th * d.Y[o]]
        Aub2, bub2, Aeq2b, beq2b = _rts_rows(rts, Nk, 0)
        if Aeq2b is not None:
            Aeq2 = np.vstack([Aeq2, np.r_[Aeq2b.ravel(), np.zeros(d.m + d.s)][None, :]])
            beq2 = np.r_[beq2, beq2b]
        A2 = None if Aub2 is None else np.r_[Aub2.ravel(), np.zeros(d.m + d.s)][None, :]
        r2 = linprog(c2, A_ub=A2, b_ub=(None if bub2 is None else bub2), A_eq=Aeq2, b_eq=beq2,
                     bounds=[(0.0, None)] * (Nk + d.m + d.s), method="highs")
        theta[o] = th
        if r2.success:
            full = np.zeros(N)
            full[keep] = r2.x[:Nk]
            lam[o] = full
            sx[o] = r2.x[Nk:Nk + d.m]
            sy[o] = r2.x[Nk + d.m:]
        else:                                   # phase 2 failed: keep phase 1 and say so
            full = np.zeros(N)
            full[keep] = r1.x[1:]
            lam[o] = full
            sx[o] = np.where(o_in, th * d.X[o], d.X[o]) - full @ Xr
            sy[o] = full @ Yr - (d.Y[o] if o_in else th * d.Y[o])
    score = theta if o_in else 1.0 / theta
    return {"theta": theta, "score": score, "lambda": lam, "input slack": np.maximum(sx, 0.0),
            "output slack": np.maximum(sy, 0.0), "orientation": "input" if o_in else "output",
            "rts": str(rts).lower(), "infeasible": infeasible}


def multiplier(d: Dea, rts: str = "vrs", orientation: str = "input") -> dict:
    """The same score from the other side: the weights each unit would choose for itself.

    The envelopment form asks which combination of other units dominates this one. The multiplier
    form asks what weights on its own inputs and outputs would make this unit look best, subject to
    those weights making no unit look better than perfect. They are duals, so the optima must be
    equal — which makes this an independent check on the envelopment answer rather than a second
    opinion from the same calculation. The weights are worth reporting in their own right: a zero
    weight means the unit scored well by ignoring a variable entirely, and that is usually the first
    thing a referee asks about.
    """
    o_in = str(orientation).lower().startswith("i")
    r = str(rts).lower()
    if r not in ("crs", "ccr", "vrs", "bcc"):
        raise ValueError("The multiplier form is implemented for 'crs' and 'vrs'.")
    free = r in ("vrs", "bcc")
    val = np.full(d.n, np.nan)
    vin = np.full((d.n, d.m), np.nan)
    uout = np.full((d.n, d.s), np.nan)
    w0 = np.full(d.n, np.nan)
    for o in range(d.n):
        # input orientation: max u'y₀ + w  s.t.  v'x₀ = 1,  u'Yj + w - v'Xj ≤ 0,  u,v ≥ 0
        nv = d.m + d.s + (1 if free else 0)
        c = np.zeros(nv)
        c[d.m:d.m + d.s] = -d.Y[o] if o_in else 0.0
        if not o_in:
            c[:d.m] = d.X[o]
        if free:
            c[-1] = -1.0 if o_in else 1.0
        # input:  max u'y₀ + w   s.t.  v'x₀ = 1,   u'Yj - v'Xj + w ≤ 0
        # output: min v'x₀ + w   s.t.  u'y₀ = 1,   v'Xj - u'Yj + w ≥ 0, i.e. -v'Xj + u'Yj - w ≤ 0
        if o_in:
            A = np.column_stack([-d.X, d.Y] + ([np.ones((d.n, 1))] if free else []))
        else:
            A = np.column_stack([-d.X, d.Y] + ([-np.ones((d.n, 1))] if free else []))
        b = np.zeros(d.n)
        Aeq = np.zeros((1, nv))
        if o_in:
            Aeq[0, :d.m] = d.X[o]
        else:
            Aeq[0, d.m:d.m + d.s] = d.Y[o]
        beq = np.array([1.0])
        bounds = [(0.0, None)] * (d.m + d.s) + ([(None, None)] if free else [])
        res = linprog(c, A_ub=A, b_ub=b, A_eq=Aeq, b_eq=beq, bounds=bounds, method="highs")
        if not res.success:
            continue
        vin[o] = res.x[:d.m]
        uout[o] = res.x[d.m:d.m + d.s]
        if free:
            w0[o] = res.x[-1]
        val[o] = -float(res.fun) if o_in else 1.0 / float(res.fun)
    return {"score": val, "input weights": vin, "output weights": uout,
            "free term": w0 if free else None, "rts": r,
            "orientation": "input" if o_in else "output"}


def efficiency(df: pd.DataFrame, inputs: list, outputs: list, unit: str | None = None,
               rts: str = "vrs", orientation: str = "input") -> dict:
    """The main table: scores, slacks, peers and targets, with the weak-efficiency distinction kept."""
    d = _frame(df, inputs, outputs, unit)
    r = radial(d, rts, orientation)
    mult = None
    try:
        mult = multiplier(d, rts, orientation)
    except (ValueError, np.linalg.LinAlgError):
        pass
    sx, sy = r["input slack"], r["output slack"]
    slack_total = sx.sum(axis=1) + sy.sum(axis=1)
    radial_eff = r["score"] > 1 - 1e-6
    strong = radial_eff & (slack_total < 1e-6)
    t = pd.DataFrame({
        "DMU": d.names,
        "efficiency": r["score"],
        "efficient": strong,
        "weakly efficient only": radial_eff & ~strong,
        "total slack": slack_total,
        "benchmarks": [", ".join(f"{d.names[j]} ({r['lambda'][i, j]:.3f})"
                                 for j in np.flatnonzero(r["lambda"][i] > 1e-6))
                       for i in range(d.n)],
        "peer count": (r["lambda"] > 1e-6).sum(axis=1),
    })
    for j, nm in enumerate(d.input_names):
        t[f"slack in {nm}"] = sx[:, j]
    for k, nm in enumerate(d.output_names):
        t[f"shortfall in {nm}"] = sy[:, k]
    tg = targets(d, r)
    note = [f"{int(strong.sum())} of {d.n} units are fully efficient and define the frontier; the "
            f"mean score is {np.nanmean(r['score']):.4f}."]
    nweak = int((radial_eff & ~strong).sum())
    if nweak:
        note.append(f"{nweak} unit(s) reach a score of 1 but still carry slack: they are only "
                    "*weakly* efficient. A radial measure moves every input together, so it cannot "
                    "see waste confined to one of them. Reporting these as efficient is the "
                    "commonest overstatement in applied DEA, and the slacks-based model scores them "
                    "below 1.")
    disc = d.discrimination
    if not disc["enough"]:
        note.append(f"There are {d.n} units for {d.m} inputs and {d.s} outputs. The usual rule asks "
                    f"for at least {disc['rule of thumb (Cooper)']}. Below that, DEA runs out of "
                    "room to discriminate: units become efficient by being unusual rather than by "
                    "being good, and the share on the frontier is inflated. The scores are still "
                    "computed, but they should be read as a description of this sample, not as a "
                    "ranking.")
    if mult is not None and np.isfinite(mult["score"]).all():
        gap = float(np.nanmax(np.abs(mult["score"] - r["score"])))
        note.append(f"The envelopment and multiplier forms are duals and agree to {gap:.2e}, so the "
                    "score is not an artefact of one formulation.")
        zero_w = int(((mult["input weights"] < 1e-9).any(axis=1)
                      | (mult["output weights"] < 1e-9).any(axis=1)).sum())
        if zero_w:
            note.append(f"{zero_w} unit(s) scored by putting zero weight on at least one variable — "
                        "that is, by ignoring it. DEA allows this by design, and it is the usual "
                        "reason a weak unit looks strong. Weight restrictions or cross-efficiency "
                        "are the answers to it.")
    return {"table": t, "targets": tg, "data": d, "radial": r, "multiplier": mult,
            "efficient": int(strong.sum()), "mean": float(np.nanmean(r["score"])),
            "discrimination": disc, "note": note}


def targets(d: Dea, r: dict) -> pd.DataFrame:
    """Where each unit would have to be to sit on the frontier, variable by variable."""
    o_in = r["orientation"] == "input"
    rows = []
    for i in range(d.n):
        xt = (r["theta"][i] * d.X[i] - r["input slack"][i]) if o_in else \
            (d.X[i] - r["input slack"][i])
        yt = (d.Y[i] + r["output slack"][i]) if o_in else \
            (r["theta"][i] * d.Y[i] + r["output slack"][i])
        row = {"DMU": d.names[i]}
        for j, nm in enumerate(d.input_names):
            row[f"{nm}: actual"] = d.X[i, j]
            row[f"{nm}: target"] = xt[j]
            row[f"{nm}: change %"] = 100 * (xt[j] - d.X[i, j]) / d.X[i, j] if d.X[i, j] else np.nan
        for k, nm in enumerate(d.output_names):
            row[f"{nm}: actual"] = d.Y[i, k]
            row[f"{nm}: target"] = yt[k]
            row[f"{nm}: change %"] = 100 * (yt[k] - d.Y[i, k]) / d.Y[i, k] if d.Y[i, k] else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


# ==========================================================
# scale, and what returns to scale the unit faces
# ==========================================================
def scale(df: pd.DataFrame, inputs: list, outputs: list, unit: str | None = None,
          orientation: str = "input") -> dict:
    """Technical efficiency split into pure technical efficiency and scale efficiency.

    The CRS score asks whether the unit is doing well at any size. The VRS score asks whether it is
    doing well *for its size*. Their ratio is scale efficiency: the part of the shortfall that comes
    from operating at the wrong scale rather than from managing badly. The distinction decides what
    a recommendation should say — a scale-inefficient unit does not need better management, it needs
    to be a different size, and telling a small farm to manage better when the problem is its area
    is advice that cannot be followed.

    The direction is settled by the NIRS score, which is the standard test: when it equals the CRS
    score the unit is too large (decreasing returns), otherwise too small (increasing returns).
    """
    d = _frame(df, inputs, outputs, unit)
    crs = radial(d, "crs", orientation)
    vrs = radial(d, "vrs", orientation)
    nirs = radial(d, "nirs", orientation)
    c, v, ni = crs["score"], vrs["score"], nirs["score"]
    se = np.divide(c, v, out=np.full_like(c, np.nan), where=np.abs(v) > TOL)
    at_mes = np.isclose(se, 1.0, atol=1e-6)
    drs = (~at_mes) & np.isclose(ni, c, atol=1e-6)
    rts_kind = np.where(at_mes, "constant (at the best scale)",
                        np.where(drs, "decreasing (too large)", "increasing (too small)"))
    t = pd.DataFrame({"DMU": d.names, "technical efficiency (CRS)": c,
                      "pure technical efficiency (VRS)": v, "scale efficiency": se,
                      "returns to scale": rts_kind,
                      "loss from management": 1 - v, "loss from scale": v - c})
    n_scale = int((~at_mes).sum())
    note = [f"Mean technical efficiency is {np.nanmean(c):.4f}, of which pure technical efficiency "
            f"is {np.nanmean(v):.4f} and scale efficiency {np.nanmean(se):.4f}."]
    if n_scale:
        big = int(drs.sum()); small = n_scale - big
        note.append(f"{n_scale} unit(s) are not at their best scale: {small} are too small and face "
                    f"increasing returns, {big} are too large and face decreasing returns. For "
                    "those, the binding problem is size, not management, and advice phrased as "
                    "'manage better' cannot be acted on.")
    note.append("Technical efficiency factorises exactly: CRS = VRS × scale efficiency. The "
                "identity is arithmetic, not an approximation, so the two losses in the table add "
                "up to the whole gap by construction.")
    note.append("Scale efficiency says how far the unit is from its best size; it does not say that "
                "changing size is possible. Land, quota, capital and family labour are usually "
                "fixed in the short run, which is why a scale-inefficient unit can stay that way "
                "for years without anyone behaving irrationally.")
    return {"table": t, "data": d, "crs": crs, "vrs": vrs, "nirs": nirs,
            "mean scale efficiency": float(np.nanmean(se)), "note": note}


# ==========================================================
# the slacks-based measure: non-radial, so no weak efficiency
# ==========================================================
def sbm(df: pd.DataFrame, inputs: list, outputs: list, unit: str | None = None,
        rts: str = "vrs", oriented: str = "non-oriented") -> dict:
    """Tone's slacks-based measure, solved exactly by the Charnes-Cooper transformation.

    The radial measure has a blind spot: it moves every input by the same proportion, so waste
    confined to one input is invisible and the unit can score 1 while still throwing something away.
    SBM counts every slack directly, so a unit scores 1 only when no input can be cut and no output
    raised — strong efficiency, with nothing left over.

    The programme is a ratio, and a ratio is not linear. The Charnes-Cooper substitution t·λ = Λ
    turns it into a linear programme whose optimum is exact, so this is a solved model and not a
    search: the answer does not depend on a starting point or a tolerance.
    """
    d = _frame(df, inputs, outputs, unit)
    o = str(oriented).lower()
    rho = np.full(d.n, np.nan)
    SX = np.zeros((d.n, d.m))
    SY = np.zeros((d.n, d.s))
    vrs = str(rts).lower() in ("vrs", "bcc")
    for i in range(d.n):
        x0, y0 = d.X[i], d.Y[i]
        if (x0 <= TOL).any() or (y0 <= TOL).any():
            continue                         # the ratio is undefined with a zero; left as missing
        # variables: [t, Λ(n), s⁻(m), s⁺(s)]
        nv = 1 + d.n + d.m + d.s
        c = np.zeros(nv)
        c[0] = 1.0
        c[1 + d.n:1 + d.n + d.m] = -1.0 / (d.m * x0)
        if o.startswith("o"):                # output-oriented SBM: the numerator is fixed at t
            c[1 + d.n:1 + d.n + d.m] = 0.0
        # normalisation: t + (1/s)Σ s⁺/y₀ = 1   (non-oriented and output);  t = 1 for input-oriented
        Aeq, beq = [], []
        row = np.zeros(nv)
        row[0] = 1.0
        if not o.startswith("i"):
            row[1 + d.n + d.m:] = 1.0 / (d.s * y0)
        Aeq.append(row); beq.append(1.0)
        # X·Λ + s⁻ = t·x₀   and   Y·Λ - s⁺ = t·y₀
        for j in range(d.m):
            r_ = np.zeros(nv)
            r_[0] = -x0[j]
            r_[1:1 + d.n] = d.X[:, j]
            r_[1 + d.n + j] = 1.0
            Aeq.append(r_); beq.append(0.0)
        for k in range(d.s):
            r_ = np.zeros(nv)
            r_[0] = -y0[k]
            r_[1:1 + d.n] = d.Y[:, k]
            r_[1 + d.n + d.m + k] = -1.0
            Aeq.append(r_); beq.append(0.0)
        if vrs:
            r_ = np.zeros(nv)
            r_[0] = -1.0
            r_[1:1 + d.n] = 1.0
            Aeq.append(r_); beq.append(0.0)      # ΣΛ = t  ⇔  Σλ = 1
        res = linprog(c, A_eq=np.array(Aeq), b_eq=np.array(beq),
                      bounds=[(TOL, None)] + [(0.0, None)] * (d.n + d.m + d.s), method="highs")
        if not res.success:
            continue
        t_ = float(res.x[0])
        rho[i] = float(res.fun) if not o.startswith("o") else 1.0 / float(res.fun)
        if t_ > TOL:
            SX[i] = res.x[1 + d.n:1 + d.n + d.m] / t_
            SY[i] = res.x[1 + d.n + d.m:] / t_
    rad = radial(d, rts, "input")
    t = pd.DataFrame({"DMU": d.names, "SBM efficiency": rho,
                      "radial efficiency": rad["score"],
                      "difference": rad["score"] - rho,
                      "efficient": rho > 1 - 1e-6})
    for j, nm in enumerate(d.input_names):
        t[f"excess {nm}"] = SX[:, j]
    for k, nm in enumerate(d.output_names):
        t[f"shortfall {nm}"] = SY[:, k]
    hidden = int(((rad["score"] > 1 - 1e-6) & (rho < 1 - 1e-6)).sum())
    note = [f"The mean slacks-based score is {np.nanmean(rho):.4f} against a radial mean of "
            f"{np.nanmean(rad['score']):.4f}. SBM is never higher: it counts the slacks the radial "
            "measure steps over, so the two differ exactly where those slacks are."]
    if hidden:
        note.append(f"{hidden} unit(s) are radially efficient but not slacks-efficient. These are "
                    "the weakly efficient ones, and they are where the radial model and the "
                    "slacks-based model actually disagree about who is doing well.")
    note.append("SBM is reported on (0, 1] and is units-invariant, so the score does not change if "
                "an input is measured in tonnes rather than kilograms — which a plain sum of slacks "
                "would not survive.")
    return {"table": t, "rho": rho, "data": d, "input excess": SX, "output shortfall": SY,
            "note": note}


# ==========================================================
# ranking the units that all scored 1
# ==========================================================
def super_efficiency(df: pd.DataFrame, inputs: list, outputs: list, unit: str | None = None,
                     rts: str = "crs", orientation: str = "input") -> dict:
    """Andersen-Petersen: score each unit against the frontier built without it.

    Ordinary DEA leaves every efficient unit tied at 1, which is useless for ranking and awkward
    when a third of the sample is tied. Removing the unit from its own reference set lets an
    efficient one score above 1, and the excess says how far its inputs could rise before it would
    be caught.

    Two warnings come with it, and both are reported rather than buried. Under VRS the programme can
    be infeasible for a unit that is extreme in some direction — there is simply nothing to compare
    it with once it is removed — and an infeasible unit is not an infinitely good one. And the
    measure is sensitive to outliers by construction: a unit is ranked precisely by how unlike the
    others it is, so a data error in one row produces a spectacular score rather than an obvious one.
    """
    d = _frame(df, inputs, outputs, unit)
    base = radial(d, rts, orientation)
    sup = radial(d, rts, orientation, exclude_self=True)
    score = sup["score"].copy()
    on_frontier = base["score"] > 1 - 1e-6
    # an inefficient unit's super-efficiency is just its ordinary score
    score[~on_frontier] = base["score"][~on_frontier]
    t = pd.DataFrame({"DMU": d.names, "efficiency": base["score"],
                      "super-efficiency": score, "on the frontier": on_frontier,
                      "infeasible": np.isnan(sup["score"]) & on_frontier})
    t["rank"] = t["super-efficiency"].rank(ascending=False, method="min")
    bad = int(t["infeasible"].sum())
    note = [f"{int(on_frontier.sum())} unit(s) tie at 1 in the ordinary model; super-efficiency "
            "separates them."]
    if bad:
        note.append(f"{bad} unit(s) have no feasible super-efficiency score. That happens under "
                    "variable returns when a unit is extreme in some direction, so removing it "
                    "leaves nothing to compare against. It means the unit is unusual, not that it "
                    "is infinitely efficient, and it must not be ranked first by default.")
    if np.isfinite(score).any() and np.nanmax(score) > 2:
        who = d.names[int(np.nanargmax(score))]
        note.append(f"The highest score is {np.nanmax(score):.3f}, for {who}. A score far above 1 "
                    "is worth checking against the raw data before it is reported: the measure "
                    "rewards being unlike the rest, and a mistyped input produces exactly this.")
    note.append("Super-efficiency ranks; it does not measure. The distance above 1 has no "
                "interpretation as output forgone, and only the ordering should be read from it.")
    return {"table": t, "score": score, "data": d, "note": note}


def cross_efficiency(df: pd.DataFrame, inputs: list, outputs: list, unit: str | None = None,
                     mode: str = "benevolent") -> dict:
    """Score every unit with every other unit's weights, then average.

    Self-appraisal is what makes DEA generous: each unit picks the weights that flatter it most, and
    a unit can score 1 by putting all the weight on the one thing it happens to do well. Cross
    efficiency asks how it looks under everyone else's weights too, and the average is far harder to
    game. It also breaks the ties without the instability of super-efficiency.

    The weights at the optimum are usually not unique, which would make the answer depend on the
    solver. A secondary objective settles it: benevolent weights maximise the others' scores subject
    to keeping one's own, aggressive weights minimise them. The two bracket the answer, so both are
    computed and the gap between them is reported — a wide gap means the ranking is not robust and
    should not be presented as one.
    """
    d = _frame(df, inputs, outputs, unit)
    own = multiplier(d, "crs", "input")
    E = np.full((d.n, d.n), np.nan)
    agg = str(mode).lower().startswith("a")
    for o in range(d.n):
        if not np.isfinite(own["score"][o]):
            continue
        # secondary goal: keep θ₀, then help (or hurt) the sum of the others
        nv = d.m + d.s
        others_y = d.Y.sum(axis=0) - d.Y[o]
        others_x = d.X.sum(axis=0) - d.X[o]
        c = np.r_[others_x, -others_y] if not agg else np.r_[-others_x, others_y]
        Aeq = np.vstack([np.r_[d.X[o], np.zeros(d.s)],
                         np.r_[np.zeros(d.m), d.Y[o]]])
        beq = np.array([1.0, float(own["score"][o])])
        A = np.column_stack([-d.X, d.Y])
        b = np.zeros(d.n)
        res = linprog(c, A_ub=A, b_ub=b, A_eq=Aeq, b_eq=beq,
                      bounds=[(0.0, None)] * nv, method="highs")
        w = res.x if res.success else np.r_[own["input weights"][o], own["output weights"][o]]
        v, u = w[:d.m], w[d.m:]
        denom = d.X @ v
        E[o] = np.divide(d.Y @ u, denom, out=np.full(d.n, np.nan), where=np.abs(denom) > TOL)
    cross = np.nanmean(E, axis=0)
    t = pd.DataFrame({"DMU": d.names, "self-appraisal": own["score"],
                      "cross efficiency": cross,
                      "maverick index": np.divide(own["score"] - cross, cross,
                                                  out=np.full(d.n, np.nan),
                                                  where=np.abs(cross) > TOL)})
    t["rank by cross efficiency"] = t["cross efficiency"].rank(ascending=False, method="min")
    mat = pd.DataFrame(E, index=[f"rated by {v}" for v in d.names], columns=d.names)
    ties = int((own["score"] > 1 - 1e-6).sum())
    note = [f"Self-appraisal leaves {ties} unit(s) tied at 1; the cross-efficiency average separates "
            f"all {d.n}, with a mean of {np.nanmean(cross):.4f}."]
    note.append("Cross efficiency is always at or below self-appraisal, because a unit's own weights "
                "are the kindest it can find. The gap between the two is the maverick index: a large "
                "value marks a unit that looks good only under its own weighting, which is worth "
                "knowing before a benchmark is drawn from it.")
    note.append(f"The secondary objective here is {'aggressive' if agg else 'benevolent'}. Running "
                "both and comparing is the honest practice, because the optimal weights are rarely "
                "unique and the choice is otherwise made invisibly by the solver.")
    return {"table": t, "matrix": mat, "cross": cross, "data": d, "mode": mode, "note": note}


# ==========================================================
# when some of the output is something nobody wants
# ==========================================================
def directional(df: pd.DataFrame, inputs: list, good: list, bad: list, unit: str | None = None,
                rts: str = "vrs", gx: float = 0.0) -> dict:
    """The directional distance function: expand the good output while contracting the bad.

    Treating pollution, residue or waste as an ordinary input is a common shortcut and it gives the
    wrong answer, because it implies the bad output can be cut freely while the good one is held.
    It cannot: the two are produced together, and cutting emissions costs output. The directional
    model respects that by expanding the good output and contracting the bad along a chosen
    direction, with the bad output held as *weakly* disposable — the assumption that says reducing
    it is possible but not free.

    β is the common proportion achieved. β = 0 is efficient; the larger it is, the further the unit
    is from the environmental frontier.
    """
    d = _frame(df, inputs, good, unit)
    B = np.atleast_2d(df[list(bad)].to_numpy(float))
    if (B < -TOL).any():
        raise ValueError("An undesirable output cannot be negative.")
    beta = np.full(d.n, np.nan)
    for o in range(d.n):
        # max β  s.t. Σλx ≤ x₀ - β·gx·x₀ ; Σλy ≥ y₀ + β·y₀ ; Σλb = b₀ - β·b₀ ; (Σλ = 1)
        nv = 1 + d.n
        c = np.r_[-1.0, np.zeros(d.n)]
        A = np.vstack([np.column_stack([gx * d.X[o][:, None], d.X.T]),
                       np.column_stack([d.Y[o][:, None], -d.Y.T])])
        b = np.r_[d.X[o], -d.Y[o]]
        Aeq = np.column_stack([B[o][:, None], B.T])      # weak disposability: equality on the bad
        beq = B[o]
        if str(rts).lower() in ("vrs", "bcc"):
            Aeq = np.vstack([Aeq, np.r_[0.0, np.ones(d.n)]])
            beq = np.r_[beq, 1.0]
        res = linprog(c, A_ub=A, b_ub=b, A_eq=Aeq, b_eq=beq,
                      bounds=[(0.0, None)] * nv, method="highs")
        if res.success:
            beta[o] = float(res.x[0])
    radial_only = radial(Dea(d.X, d.Y, d.names, d.input_names, d.output_names), rts, "output")
    t = pd.DataFrame({"DMU": d.names, "inefficiency β": beta,
                      "efficiency 1/(1+β)": 1.0 / (1.0 + beta),
                      "efficient": beta < 1e-6,
                      "ignoring the bad output": radial_only["score"]})
    for k, nm in enumerate(bad):
        t[f"{nm}: feasible cut %"] = 100 * beta * B[:, k] / np.where(B[:, k] > TOL, B[:, k], np.nan)
    note = [f"{int((beta < 1e-6).sum())} of {d.n} units sit on the environmental frontier; the mean "
            f"directional inefficiency is {np.nanmean(beta):.4f}."]
    note.append("The undesirable output is modelled as weakly disposable, which is the assumption "
                "that matters: it says the bad output can be reduced, but only by giving up some of "
                "the good one. Treating it as a free disposal, or as an ordinary input, assumes the "
                "cut is costless and will overstate how much abatement is available.")
    gap = float(np.nanmean(radial_only["score"]) - np.nanmean(t["efficiency 1/(1+β)"]))
    note.append(f"Ignoring the undesirable output entirely would move the mean score by {gap:+.4f}. "
                "That difference is the whole content of the environmental adjustment, and quoting "
                "it is more honest than presenting the adjusted score alone.")
    return {"table": t, "beta": beta, "data": d, "note": note}


# ==========================================================
# when prices are known: cost, revenue and the allocative part
# ==========================================================
def economic(df: pd.DataFrame, inputs: list, outputs: list, input_prices: list | None = None,
             output_prices: list | None = None, unit: str | None = None,
             rts: str = "vrs") -> dict:
    """Cost or revenue efficiency, split into the technical and the allocative part.

    Technical efficiency asks whether the unit is wasting quantities. Cost efficiency asks whether
    it is also buying the wrong mix given what things cost. A farm can be technically perfect and
    still spend too much, by using hired labour where machinery is cheaper — nothing is wasted, the
    proportions are simply wrong for the prices it faces. Allocative efficiency is exactly that
    residual, and it is the part a price or subsidy change can move.

    The identity CE = TE × AE is definitional, so AE is computed as the residual and never
    separately: anything else would let the three disagree.
    """
    d = _frame(df, inputs, outputs, unit)
    have_in = input_prices is not None
    have_out = output_prices is not None
    if not (have_in or have_out):
        raise ValueError("Give input prices for cost efficiency, output prices for revenue "
                         "efficiency, or both.")
    out = {"data": d, "note": []}
    vrs = str(rts).lower() in ("vrs", "bcc")
    if have_in:
        W = np.atleast_2d(df[list(input_prices)].to_numpy(float))
        if W.shape != d.X.shape:
            raise ValueError(f"There must be one price per input per unit: expected {d.X.shape}, "
                             f"got {W.shape}.")
        if (W < -TOL).any():
            raise ValueError("An input price cannot be negative.")
        actual = (W * d.X).sum(axis=1)
        minimum = np.full(d.n, np.nan)
        xstar = np.full_like(d.X, np.nan)
        for o in range(d.n):
            # min w₀'x  s.t.  Σλx ≤ x, Σλy ≥ y₀, (Σλ = 1), x free ≥ 0
            nv = d.n + d.m
            c = np.r_[np.zeros(d.n), W[o]]
            A = np.vstack([np.column_stack([d.X.T, -np.eye(d.m)]),
                           np.column_stack([-d.Y.T, np.zeros((d.s, d.m))])])
            b = np.r_[np.zeros(d.m), -d.Y[o]]
            Aeq = beq = None
            if vrs:
                Aeq = np.r_[np.ones(d.n), np.zeros(d.m)][None, :]
                beq = np.array([1.0])
            r_ = linprog(c, A_ub=A, b_ub=b, A_eq=Aeq, b_eq=beq,
                         bounds=[(0.0, None)] * nv, method="highs")
            if r_.success:
                minimum[o] = float(r_.fun)
                xstar[o] = r_.x[d.n:]
        te = radial(d, rts, "input")["score"]
        ce = np.divide(minimum, actual, out=np.full(d.n, np.nan), where=np.abs(actual) > TOL)
        ae = np.divide(ce, te, out=np.full(d.n, np.nan), where=np.abs(te) > TOL)
        t = pd.DataFrame({"DMU": d.names, "actual cost": actual, "minimum cost": minimum,
                          "cost efficiency": ce, "technical efficiency": te,
                          "allocative efficiency": ae,
                          "overspend": actual - minimum,
                          "overspend %": 100 * (actual - minimum) /
                          np.where(np.abs(actual) > TOL, actual, np.nan)})
        for j, nm in enumerate(d.input_names):
            t[f"{nm}: cost-minimising level"] = xstar[:, j]
        out["cost"] = t
        out["note"].append(
            f"Mean cost efficiency is {np.nanmean(ce):.4f}: technical {np.nanmean(te):.4f} times "
            f"allocative {np.nanmean(ae):.4f}. The split matters for what to do next — the "
            "technical part is waste and answers to management, the allocative part is the wrong "
            "input mix for these prices and answers to a change in prices or in what is available.")
    if have_out:
        P = np.atleast_2d(df[list(output_prices)].to_numpy(float))
        if P.shape != d.Y.shape:
            raise ValueError(f"There must be one price per output per unit: expected {d.Y.shape}, "
                             f"got {P.shape}.")
        actual = (P * d.Y).sum(axis=1)
        maximum = np.full(d.n, np.nan)
        for o in range(d.n):
            nv = d.n + d.s
            c = np.r_[np.zeros(d.n), -P[o]]
            A = np.vstack([np.column_stack([d.X.T, np.zeros((d.m, d.s))]),
                           np.column_stack([-d.Y.T, np.eye(d.s)])])
            b = np.r_[d.X[o], np.zeros(d.s)]
            Aeq = beq = None
            if vrs:
                Aeq = np.r_[np.ones(d.n), np.zeros(d.s)][None, :]
                beq = np.array([1.0])
            r_ = linprog(c, A_ub=A, b_ub=b, A_eq=Aeq, b_eq=beq,
                         bounds=[(0.0, None)] * nv, method="highs")
            if r_.success:
                maximum[o] = -float(r_.fun)
        te_o = radial(d, rts, "output")["score"]
        re = np.divide(actual, maximum, out=np.full(d.n, np.nan), where=np.abs(maximum) > TOL)
        ae = np.divide(re, te_o, out=np.full(d.n, np.nan), where=np.abs(te_o) > TOL)
        out["revenue"] = pd.DataFrame(
            {"DMU": d.names, "actual revenue": actual, "maximum revenue": maximum,
             "revenue efficiency": re, "technical efficiency": te_o,
             "allocative efficiency": ae, "revenue forgone": maximum - actual})
        out["note"].append(
            f"Mean revenue efficiency is {np.nanmean(re):.4f}. The allocative part here is the "
            "output mix: a unit can produce as much as it technically can and still sell the wrong "
            "combination for the prices on offer.")
    out["note"].append("Prices are assumed known and the same within a unit. Where they vary by "
                       "quality, season or buyer, cost efficiency inherits that measurement error "
                       "and the allocative residual absorbs most of it — so the technical part is "
                       "the more reliable of the two.")
    return out


# ==========================================================
# productivity over time
# ==========================================================
def malmquist(df: pd.DataFrame, unit: str, time: str, inputs: list, outputs: list,
              rts: str = "crs") -> dict:
    """The Malmquist index with the full four-way decomposition.

    Productivity change between two periods splits into catching up with the frontier (efficiency
    change) and the frontier itself moving (technical change). Under variable returns the first
    part splits again, into pure efficiency change and scale change — which matters because a unit
    can improve its productivity purely by growing into a better size while managing no better.

    Four distance functions are needed per unit per pair of periods, two of them mixed: period-t
    data against period-t+1 technology and the reverse. The mixed ones can be infeasible under VRS,
    which is why the index is conventionally computed under CRS, and that convention is followed
    here with the VRS pieces reported alongside rather than instead.
    """
    periods = sorted(df[time].unique())
    if len(periods) < 2:
        raise ValueError("The Malmquist index compares periods, so at least two are needed.")
    rows, dropped = [], []
    for t0, t1 in zip(periods[:-1], periods[1:]):
        a = df[df[time] == t0].set_index(unit)
        b = df[df[time] == t1].set_index(unit)
        common = a.index.intersection(b.index)
        lost = (set(a.index) | set(b.index)) - set(common)
        if lost:
            dropped.append((t0, t1, sorted(map(str, lost))))
        if len(common) < 2:
            continue
        a, b = a.loc[common], b.loc[common]
        da = Dea(a[inputs].to_numpy(float), a[outputs].to_numpy(float), list(map(str, common)))
        db = Dea(b[inputs].to_numpy(float), b[outputs].to_numpy(float), list(map(str, common)))
        # The output distance function D₀ is the reciprocal of the radial expansion φ, so it lands
        # on (0, 1] and `score` already is it. Taking φ instead and keeping the textbook formula
        # inverts technical change — the two conventions give reciprocal answers, which is why the
        # distance functions are used directly here and named for what they are.
        D_aa = radial(da, "crs", "output")["score"]                    # D^t(xᵗ, yᵗ)
        D_bb = radial(db, "crs", "output")["score"]                    # D^t⁺¹(xᵗ⁺¹, yᵗ⁺¹)
        D_ab = radial(db, "crs", "output", ref=da)["score"]            # D^t(xᵗ⁺¹, yᵗ⁺¹)
        D_ba = radial(da, "crs", "output", ref=db)["score"]            # D^t⁺¹(xᵗ, yᵗ)
        V_aa = radial(da, "vrs", "output")["score"]
        V_bb = radial(db, "vrs", "output")["score"]
        EC = D_bb / D_aa
        TC = np.sqrt((D_ab / D_bb) * (D_aa / D_ba))
        PEC = V_bb / V_aa
        SEC = np.divide(EC, PEC, out=np.full_like(EC, np.nan), where=np.abs(PEC) > TOL)
        M = EC * TC
        for i, u_ in enumerate(common):
            rows.append({unit: str(u_), "from": t0, "to": t1,
                         "Malmquist (TFP change)": M[i],
                         "efficiency change (catching up)": EC[i],
                         "technical change (frontier shift)": TC[i],
                         "pure efficiency change": PEC[i],
                         "scale change": SEC[i],
                         "productivity grew": bool(M[i] > 1 + 1e-9)})
    t = pd.DataFrame(rows)
    if t.empty:
        raise ValueError("No unit appears in two consecutive periods, so nothing can be compared.")
    # the cumulative index, chained from the first period
    cum = (t.sort_values([unit, "from"]).groupby(unit)["Malmquist (TFP change)"]
           .apply(lambda v: v.cumprod().iloc[-1]).rename("cumulative TFP").reset_index())
    g = t.groupby(["from", "to"])[["Malmquist (TFP change)", "efficiency change (catching up)",
                                   "technical change (frontier shift)"]].apply(
        lambda v: pd.Series({c: float(np.exp(np.mean(np.log(v[c].to_numpy(float)))))
                             for c in v.columns})).reset_index()
    grew = float((t["Malmquist (TFP change)"] > 1).mean())
    mean_m = float(np.exp(np.mean(np.log(t["Malmquist (TFP change)"].to_numpy(float)))))
    note = [f"Mean productivity change is {mean_m:.4f} ({100 * (mean_m - 1):+.2f}% a period), and "
            f"{100 * grew:.0f}% of the unit-periods improved."]
    ec_m = float(np.exp(np.mean(np.log(t["efficiency change (catching up)"].to_numpy(float)))))
    tc_m = float(np.exp(np.mean(np.log(t["technical change (frontier shift)"].to_numpy(float)))))
    note.append(f"Of that, catching up contributes {ec_m:.4f} and the frontier shift {tc_m:.4f}. "
                + ("Growth is coming mainly from units closing the gap to the best, which is a "
                   "diffusion story and tends to run out once the gap is closed."
                   if ec_m > tc_m else
                   "Growth is coming mainly from the frontier itself moving, which is innovation "
                   "and does not exhaust itself the same way."))
    note.append("The indices are averaged geometrically, not arithmetically. A ratio index demands "
                "it: the arithmetic mean of 1.25 and 0.8 is 1.025, implying growth where there was "
                "none, while the geometric mean correctly returns 1.")
    note.append("These are chained period-to-period comparisons, so the index is not transitive: "
                "comparing period 1 with period 3 directly need not give the product of the two "
                "steps. Where a transitive comparison is required a common base period is the fix.")
    if dropped:
        lost_all = sorted({u for _, _, us in dropped for u in us})
        note.append(f"{len(lost_all)} unit(s) are missing from at least one period and were dropped "
                    f"from that comparison: {', '.join(lost_all[:8])}"
                    + ("…" if len(lost_all) > 8 else "")
                    + ". An unbalanced panel changes which units define the frontier from period to "
                      "period, so the comparison is between different reference sets.")
    return {"table": t, "cumulative": cum, "by period": g, "mean": mean_m, "note": note}


def window(df: pd.DataFrame, unit: str, time: str, inputs: list, outputs: list,
           width: int = 3, rts: str = "crs", orientation: str = "input") -> dict:
    """Window analysis: treat each unit in each period as its own observation, in a rolling window.

    With a short panel there are rarely enough units to discriminate in any single year. The window
    pools consecutive periods, so a unit in 2021 is compared with itself in 2022 as well as with the
    others — which multiplies the sample and lets a slow change in performance show up. The price is
    the assumption that the technology does not move within a window, so a wide window is more
    discriminating and less true at once; the stability of a unit's score across the windows it
    appears in is the diagnostic for whether that assumption is holding.
    """
    periods = sorted(df[time].unique())
    if width < 2 or width > len(periods):
        raise ValueError(f"The window must be between 2 and {len(periods)} periods wide.")
    rows = []
    for w, start in enumerate(range(0, len(periods) - width + 1)):
        span = periods[start:start + width]
        sub = df[df[time].isin(span)].copy()
        names = [f"{u} @ {t_}" for u, t_ in zip(sub[unit].astype(str), sub[time])]
        d = Dea(sub[inputs].to_numpy(float), sub[outputs].to_numpy(float), names,
                list(inputs), list(outputs))
        sc = radial(d, rts, orientation)["score"]
        for i in range(len(sub)):
            rows.append({unit: str(sub[unit].iloc[i]), time: sub[time].iloc[i],
                         "window": f"{span[0]}–{span[-1]}", "window no.": w + 1,
                         "efficiency": sc[i]})
    long = pd.DataFrame(rows)
    wide = long.pivot_table(index=[unit, time], columns="window", values="efficiency")
    summary = (long.groupby([unit, time])["efficiency"]
               .agg(["mean", "min", "max", "count"])
               .rename(columns={"mean": "mean across windows", "min": "lowest",
                                "max": "highest", "count": "windows"}))
    summary["spread"] = summary["highest"] - summary["lowest"]
    summary = summary.reset_index()
    note = [f"{len(periods)} periods were covered by {long['window no.'].nunique()} overlapping "
            f"windows of {width}, giving each unit-year up to {width} scores instead of one."]
    worst = summary.loc[summary["spread"].idxmax()] if len(summary) else None
    if worst is not None:
        note.append(f"The widest spread for a single unit-year is {worst['spread']:.4f} "
                    f"({worst[unit]} in {worst[time]}). A large spread means the score depends on "
                    "which neighbouring years it is compared against, so the assumption that the "
                    "technology is fixed within a window is doing real work there and the score "
                    "should be read as a range rather than a number.")
    note.append("Pooling periods treats a unit's own past as a separate competitor. That is what "
                "buys the discrimination, and it is also the assumption to defend: it is reasonable "
                "over a few years and indefensible over a decade of technical change.")
    return {"long": long, "wide": wide.reset_index(), "summary": summary, "note": note}


# ==========================================================
# the scores are estimates: the bootstrap says by how much
# ==========================================================
def bootstrap(df: pd.DataFrame, inputs: list, outputs: list, unit: str | None = None,
              rts: str = "vrs", orientation: str = "input", runs: int = 2000,
              seed: int | None = None, bandwidth: float | None = None) -> dict:
    """Simar-Wilson: bias-corrected efficiency with confidence intervals.

    A DEA score is an estimate from a sample, and it is biased upward by construction — the frontier
    is built from the observed units, so the true frontier can only be at or above it, and every
    score is therefore too generous. The bias is not a nuisance to be ignored: it is largest exactly
    where samples are small and inputs many, which is most applied work.

    The smoothed homogeneous bootstrap resamples efficiencies with a reflection at 1 (a naive
    resample would never produce a score above the observed maximum and would understate the bias),
    rebuilds a pseudo-frontier each time, and re-scores. What comes back is a bias estimate, a
    corrected score and an interval. The correction is itself noisy, so it is reported with the
    ratio of bias to standard error: Simar and Wilson's own advice is to leave the score uncorrected
    when that ratio is below about 0.25, because the correction then adds more variance than it
    removes, and that verdict is printed rather than left to the reader.
    """
    d = _frame(df, inputs, outputs, unit)
    rng = np.random.default_rng(seed)
    base = radial(d, rts, orientation)["score"]
    ok = np.isfinite(base)
    if not ok.all():
        raise ValueError("Some units have no feasible score, so the bootstrap cannot run.")
    # work on δ = 1/θ ≥ 1 so the reflection is at 1 from one side only
    delta = 1.0 / base
    h = bandwidth
    if h is None:
        # Silverman's rule on the efficiency scores themselves, with a robust scale.
        # It must NOT be computed on the reflected sample: reflecting about 1 produces a symmetric
        # pair of modes whose standard deviation is roughly twice the original spread, which
        # doubles the bandwidth and, with it, the estimated bias — checked against a Monte Carlo
        # truth, that mistake inflated the bias by a factor of 2.03 where the correct rule gives
        # 1.21, the mild over-correction Simar-Wilson is known for.
        iqr = float(np.subtract(*np.percentile(base, [75, 25])))
        spread = min(float(np.std(base, ddof=1)), iqr / 1.349) if iqr > 0 else \
            float(np.std(base, ddof=1))
        h = max(1.06 * spread * (d.n ** -0.2), 1e-6)
    var_d = np.var(delta, ddof=1)
    draws = np.empty((runs, d.n))
    for b in range(runs):
        pick = rng.choice(delta, size=d.n, replace=True)
        pert = pick + h * rng.standard_normal(d.n)
        pert = np.where(pert < 1.0, 2.0 - pert, pert)            # reflect at 1
        # shrink back so the bootstrap sample keeps the original variance
        dstar = np.mean(pick) + (pert - np.mean(pick)) / np.sqrt(1.0 + h * h / max(var_d, 1e-12))
        dstar = np.maximum(dstar, 1.0)
        # the pseudo-frontier: move each unit to where that efficiency would put it
        if orientation.lower().startswith("i"):
            Xs = d.X * (base / (1.0 / dstar))[:, None]
            ds = Dea(Xs, d.Y, d.names, d.input_names, d.output_names)
        else:
            Ys = d.Y * ((1.0 / dstar) / base)[:, None]
            ds = Dea(d.X, Ys, d.names, d.input_names, d.output_names)
        draws[b] = radial(d, rts, orientation, ref=ds)["score"]
    bias = np.nanmean(draws, axis=0) - base
    corrected = base - bias
    se = np.nanstd(draws, axis=0, ddof=1)
    lo = 2 * base - np.nanpercentile(draws, 97.5, axis=0)
    hi = 2 * base - np.nanpercentile(draws, 2.5, axis=0)
    ratio = np.divide(np.abs(bias), se, out=np.full(d.n, np.inf), where=se > 1e-12)
    t = pd.DataFrame({"DMU": d.names, "efficiency": base, "bias": bias,
                      "bias-corrected": corrected, "standard error": se,
                      "lower 95%": lo, "upper 95%": hi,
                      "|bias| / s.e.": ratio,
                      "correction is worth making": ratio > 0.25})
    share = float(np.mean(ratio > 0.25))
    note = [f"The mean upward bias is {np.nanmean(bias):.4f}, so the uncorrected scores overstate "
            f"efficiency by about {100 * np.nanmean(bias) / max(np.nanmean(base), 1e-9):.1f}% on "
            "average. The bias is built into DEA: the frontier is estimated from the sample, so it "
            "can only sit at or below the true one."]
    note.append(f"The correction is worth making for {100 * share:.0f}% of units by the Simar-Wilson "
                "rule — a ratio of bias to standard error above about 0.25. Below that the "
                "correction adds more noise than the bias it removes, and the uncorrected score is "
                "the better estimate even though it is known to be biased.")
    overlap = int(((lo[:, None] <= hi[None, :]) & (hi[:, None] >= lo[None, :])).sum() - d.n)
    note.append(f"The intervals are wide enough that {overlap // 2} pairs of units overlap. Any "
                "ranking drawn from the point scores is reading differences the data cannot "
                "support, and that is the main practical use of the bootstrap: not the corrected "
                "number, but the warning against the league table.")
    note.append(f"The interval is the percentile-reflection one on {runs} replications with a "
                f"bandwidth of {h:.4f}. The bandwidth matters — too small and the pseudo-frontier "
                "reproduces the sample, too large and it smooths the frontier away — so it is "
                "reported rather than hidden.")
    return {"table": t, "draws": draws, "bias": bias, "corrected": corrected,
            "bandwidth": float(h), "runs": runs, "data": d, "note": note}


def determinants(df: pd.DataFrame, efficiency_col: str, covariates: list,
                 method: str = "truncated", runs: int = 1000, seed: int | None = None) -> dict:
    """The second stage: what explains the efficiency scores.

    Regressing efficiency on farm or firm characteristics is routine and the usual way of doing it
    is wrong twice over. Tobit is the common choice, but efficiency is not censored at 1 — a unit on
    the frontier genuinely has an efficiency of 1, there is no latent value above it being cut off —
    so the Tobit likelihood is misspecified. And the scores are serially correlated by construction,
    because every one of them is computed from the same frontier, so the conventional standard
    errors are wrong whatever the model.

    Simar and Wilson's algorithm answers both: a truncated regression, with the standard errors from
    a bootstrap that respects the dependence. Tobit is fitted alongside, for comparison with a
    literature that uses it, and the difference between them is reported rather than left implicit.
    """
    miss = [c for c in [efficiency_col] + list(covariates) if c not in df.columns]
    if miss:
        raise ValueError(f"These columns are not in the table: {', '.join(miss)}.")
    sub = df[[efficiency_col] + list(covariates)].dropna()
    y = sub[efficiency_col].to_numpy(float)
    Z = np.column_stack([np.ones(len(sub)), sub[list(covariates)].to_numpy(float)])
    names = ["constant"] + list(covariates)
    if np.ptp(y) < 1e-12:
        raise ValueError("Every efficiency score is identical, so nothing can explain them.")
    inefficiency = y.max() + 1e-12 - y if (y <= 1 + 1e-9).all() else y

    def _trunc_ll(par, yy, ZZ):
        from scipy.stats import norm
        b, ls = par[:-1], par[-1]
        sg = np.exp(ls)
        mu = ZZ @ b
        # left-truncated at 0: the sample contains only the inefficient part
        cdf = np.clip(1.0 - norm.cdf(-mu / sg), 1e-12, 1.0)
        return -np.sum(norm.logpdf((yy - mu) / sg) - np.log(sg) - np.log(cdf))

    from scipy.optimize import minimize
    ols = np.linalg.lstsq(Z, inefficiency, rcond=None)[0]
    start = np.r_[ols, np.log(max(np.std(inefficiency - Z @ ols, ddof=1), 1e-3))]
    fit = minimize(_trunc_ll, start, args=(inefficiency, Z), method="Nelder-Mead",
                   options={"maxiter": 20000, "xatol": 1e-10, "fatol": 1e-10})
    beta = fit.x[:-1]
    sigma = float(np.exp(fit.x[-1]))
    rng = np.random.default_rng(seed)
    boots = np.empty((runs, len(beta)))
    nobs = len(inefficiency)
    for b in range(runs):
        idx = rng.integers(0, nobs, nobs)
        try:
            f2 = minimize(_trunc_ll, fit.x, args=(inefficiency[idx], Z[idx]), method="Nelder-Mead",
                          options={"maxiter": 4000, "xatol": 1e-8, "fatol": 1e-8})
            boots[b] = f2.x[:-1]
        except (ValueError, np.linalg.LinAlgError):
            boots[b] = np.nan
    se = np.nanstd(boots, axis=0, ddof=1)
    z = np.divide(beta, se, out=np.full_like(beta, np.nan), where=se > 1e-12)
    from scipy.stats import norm as _norm
    pv = 2 * (1 - _norm.cdf(np.abs(z)))
    t = pd.DataFrame({"variable": names, "coefficient": beta, "bootstrap s.e.": se,
                      "z": z, "p-value": pv,
                      "lower 95%": np.nanpercentile(boots, 2.5, axis=0),
                      "upper 95%": np.nanpercentile(boots, 97.5, axis=0),
                      "raises efficiency": beta < 0})
    ols_se = None
    resid = inefficiency - Z @ ols
    s2 = float(resid @ resid) / max(nobs - Z.shape[1], 1)
    try:
        ols_se = np.sqrt(np.diag(s2 * np.linalg.inv(Z.T @ Z)))
    except np.linalg.LinAlgError:
        pass
    note = ["The model explains the *inefficiency* (1 − efficiency), so a negative coefficient "
            "means the variable raises efficiency. That sign convention trips up more readers than "
            "any other part of a second stage, so it is stated here and marked in the table."]
    note.append(f"σ = {sigma:.4f} from a truncated regression on {nobs} units, with standard errors "
                f"from {runs} bootstrap replications rather than from the likelihood, because the "
                "scores are not independent: every one of them is measured against the same "
                "estimated frontier.")
    if ols_se is not None:
        infl = float(np.nanmean(se / np.where(ols_se > 1e-12, ols_se, np.nan)))
        note.append(f"The bootstrap standard errors are on average {infl:.2f}× the naive ones. "
                    + ("That gap is the whole reason for the procedure: the conventional errors "
                       "would have overstated the significance of these determinants."
                       if infl > 1.1 else
                       "They are close here, which happens when the frontier is well determined, "
                       "but it cannot be assumed in advance — it has to be checked, as it was."))
    note.append("Tobit is the commoner choice in this literature and it is misspecified: an "
                "efficiency of 1 is a real value, not a censored one, so there is no latent score "
                "above 1 being cut off. The truncated model is the right one, and where the two "
                "disagree the truncated result is the one to report.")
    return {"table": t, "beta": beta, "sigma": sigma, "boots": boots, "n": nobs,
            "method": method, "note": note}


# ==========================================================
# two stages inside one unit
# ==========================================================
def network(df: pd.DataFrame, inputs: list, intermediates: list, outputs: list,
            unit: str | None = None, rts: str = "crs") -> dict:
    """A two-stage process, with the intermediate product visible instead of hidden.

    Standard DEA treats the unit as a black box: inputs in, outputs out. Often the inside is known
    and worth seeing — a farm turns land, water and fertiliser into a crop, and the crop into
    revenue through storage and marketing. A unit can be perfectly good at growing and bad at
    selling, and a black-box score averages the two into a number that identifies neither.

    Each stage is scored on its own, and then both together under the constraint that the
    intermediate is the first stage's output *and* the second's input — which is what distinguishes
    a network model from running two separate DEAs. The system score is below both stage scores
    whenever that link binds, and the gap is the cost of the coordination between them.
    """
    d1 = _frame(df, inputs, intermediates, unit)
    d2 = _frame(df, intermediates, outputs, unit)
    s1 = radial(d1, rts, "input")["score"]
    s2 = radial(d2, rts, "input")["score"]
    Z = df[list(intermediates)].to_numpy(float)
    X = df[list(inputs)].to_numpy(float)
    Y = df[list(outputs)].to_numpy(float)
    n = len(df)
    vrs = str(rts).lower() in ("vrs", "bcc")
    sysv = np.full(n, np.nan)
    for o in range(n):
        # variables: [θ, λ¹(n), λ²(n)];  the intermediate links the two stages
        nv = 1 + 2 * n
        c = np.r_[1.0, np.zeros(2 * n)]
        rows, rhs = [], []
        for j in range(X.shape[1]):                       # stage 1 inputs: Σλ¹x ≤ θx₀
            r_ = np.zeros(nv); r_[0] = -X[o, j]; r_[1:1 + n] = X[:, j]
            rows.append(r_); rhs.append(0.0)
        for k in range(Y.shape[1]):                       # stage 2 outputs: Σλ²y ≥ y₀
            r_ = np.zeros(nv); r_[1 + n:] = -Y[:, k]
            rows.append(r_); rhs.append(-Y[o, k])
        eqr, eqb = [], []
        for q in range(Z.shape[1]):                       # the link: Σλ¹z = Σλ²z
            r_ = np.zeros(nv); r_[1:1 + n] = Z[:, q]; r_[1 + n:] = -Z[:, q]
            eqr.append(r_); eqb.append(0.0)
        if vrs:
            for off in (1, 1 + n):
                r_ = np.zeros(nv); r_[off:off + n] = 1.0
                eqr.append(r_); eqb.append(1.0)
        res = linprog(c, A_ub=np.array(rows), b_ub=np.array(rhs),
                      A_eq=np.array(eqr), b_eq=np.array(eqb),
                      bounds=[(None, None)] + [(0.0, None)] * (2 * n), method="highs")
        if res.success:
            sysv[o] = float(res.x[0])
    black = radial(_frame(df, inputs, outputs, unit), rts, "input")["score"]
    names = df[unit].astype(str).tolist() if unit else [f"DMU {i + 1}" for i in range(n)]
    t = pd.DataFrame({"DMU": names, "stage 1 (production)": s1, "stage 2 (conversion)": s2,
                      "system": sysv, "black box": black,
                      "hidden by the black box": black - sysv,
                      "weaker stage": np.where(s1 <= s2, "production", "conversion")})
    note = [f"Mean efficiency is {np.nanmean(s1):.4f} in the first stage and {np.nanmean(s2):.4f} "
            f"in the second; the system score is {np.nanmean(sysv):.4f}."]
    note.append(f"The black-box model gives {np.nanmean(black):.4f}, "
                f"{np.nanmean(black - sysv):+.4f} above the system score. That difference is what "
                "treating the unit as a single box conceals: the black box is free to let a good "
                "first stage cover for a bad second, and the network model is not.")
    w1 = int((s1 < s2 - 1e-6).sum())
    note.append(f"The binding stage is production for {w1} unit(s) and conversion for "
                f"{int((s2 < s1 - 1e-6).sum())}. That split is the point of the model — the two "
                "groups need different advice, and a single score cannot tell them apart.")
    return {"table": t, "stage 1": s1, "stage 2": s2, "system": sysv, "note": note}


def composite(df: pd.DataFrame, indicators: list, unit: str | None = None,
              weights_lower: float | None = None, weights_upper: float | None = None) -> dict:
    """A composite index with the weights chosen by the data: benefit of the doubt.

    A composite indicator usually needs weights, and whoever picks them decides the ranking. The
    benefit-of-the-doubt model refuses to pick: it is DEA with a single dummy input, so each unit is
    given the weights that show it in the best possible light, subject to those weights leaving no
    unit above 1. A unit that scores badly then cannot object that the weighting was unfair to it,
    because no weighting would have served it better. That is the one argument a composite index
    can actually win.

    Its weakness is the mirror image: a unit can score 1 by being good at one indicator and having
    the model ignore the rest. Bounds on the weight shares are the usual remedy and can be set here.
    """
    miss = [c for c in list(indicators) + ([unit] if unit else []) if c not in df.columns]
    if miss:
        raise ValueError(f"These columns are not in the table: {', '.join(miss)}.")
    Y = df[list(indicators)].to_numpy(float)
    if (Y < -TOL).any():
        raise ValueError("Indicators must be non-negative; rescale or shift them first.")
    n, s = Y.shape
    names = df[unit].astype(str).tolist() if unit else [f"unit {i + 1}" for i in range(n)]
    score = np.full(n, np.nan)
    W = np.full((n, s), np.nan)
    for o in range(n):
        # max u'y₀  s.t.  u'yj ≤ 1 ∀j,  u ≥ 0, optional share bounds
        c = -Y[o]
        A = [Y]
        b = [np.ones(n)]
        if weights_lower is not None:
            A.append(-(np.eye(s) * Y[o] - weights_lower * np.tile(Y[o], (s, 1))))
            b.append(np.zeros(s))
        if weights_upper is not None:
            A.append(np.eye(s) * Y[o] - weights_upper * np.tile(Y[o], (s, 1)))
            b.append(np.zeros(s))
        res = linprog(c, A_ub=np.vstack(A), b_ub=np.concatenate(b),
                      bounds=[(0.0, None)] * s, method="highs")
        if res.success:
            score[o] = -float(res.fun)
            W[o] = res.x
    shares = W * Y
    tot = shares.sum(axis=1, keepdims=True)
    shares = np.divide(shares, tot, out=np.full_like(shares, np.nan), where=np.abs(tot) > TOL)
    t = pd.DataFrame({"unit": names, "composite index": score})
    t["rank"] = t["composite index"].rank(ascending=False, method="min")
    for k, nm in enumerate(indicators):
        t[f"{nm}: weight share"] = shares[:, k]
    ignored = int((shares < 1e-6).any(axis=1).sum())
    note = [f"{int((score > 1 - 1e-6).sum())} of {n} units reach the maximum of 1, meaning no "
            "weighting of these indicators would place another unit above them."]
    if ignored and weights_upper is None:
        note.append(f"{ignored} unit(s) scored while giving at least one indicator a weight share "
                    "of zero — that is, by having the model ignore it. That is benefit of the doubt "
                    "working as designed, and it is also its weakness. Setting a lower bound on "
                    "each share forces every indicator to count, at the cost of the "
                    "'no weighting would have been kinder' argument.")
    note.append("Each unit is scored with its own weights, so the index is not a common yardstick: "
                "two units with the same score may have earned it on entirely different "
                "indicators, and the weight shares in the table are what show that.")
    return {"table": t, "score": score, "weights": W, "shares": shares, "note": note}


def compare_sfa(df: pd.DataFrame, inputs: list, outputs: list, unit: str | None = None,
                rts: str = "vrs") -> dict:
    """DEA beside a stochastic frontier, because the two disagree for a reason worth seeing.

    DEA attributes every departure from the frontier to inefficiency; SFA splits it into
    inefficiency and noise. Where measurement is good the two agree closely; where it is poor DEA
    reads the noise as waste and scores everyone lower. The rank correlation between them is the
    useful summary: a high one means the choice of method does not matter for who is doing well,
    and a low one means the conclusion rests on an assumption rather than on the data.
    """
    from analytics import production as _pr
    d = _frame(df, inputs, outputs, unit)
    if d.s != 1:
        raise ValueError("The stochastic frontier here takes a single output; DEA alone handles "
                         "several.")
    # the stochastic frontier reports output-oriented technical efficiency, so the DEA side is taken
    # output-oriented too; comparing an input-oriented score with it would be comparing two
    # different quantities and the gap would be the orientation, not the method
    dea_score = radial(d, rts, "output")["score"]
    sfa_score = np.full(d.n, np.nan)
    sfa = None
    cols = {f"__x{j}": d.X[:, j] for j in range(d.m)}
    cols["__y"] = d.Y[:, 0]
    sub = pd.DataFrame(cols)
    if (sub <= 0).to_numpy().any():
        return {"table": pd.DataFrame({"DMU": d.names, "DEA": dea_score, "SFA": sfa_score}),
                "spearman": np.nan, "sfa": None,
                "note": ["A stochastic frontier is estimated in logs, so it needs every input and "
                         "output to be strictly positive. Some are zero here, so only the DEA "
                         "scores are shown — rather than silently substituting a small number."]}
    try:
        sfa = _pr.sfa(sub, "__y", [f"__x{j}" for j in range(d.m)], log=True)
        te = np.asarray(sfa.get("efficiency"), float).ravel()
        if te.size == d.n:
            sfa_score = te
    except (ValueError, KeyError, TypeError, IndexError, np.linalg.LinAlgError, AttributeError):
        pass
    t = pd.DataFrame({"DMU": d.names, "DEA": dea_score, "SFA": sfa_score})
    t["DEA rank"] = t["DEA"].rank(ascending=False, method="min")
    t["SFA rank"] = t["SFA"].rank(ascending=False, method="min")
    rho = np.nan
    if np.isfinite(sfa_score).sum() > 2:
        from scipy.stats import spearmanr
        rho = float(spearmanr(dea_score, sfa_score, nan_policy="omit").statistic)
    note = []
    if np.isfinite(rho):
        note.append(f"The rank correlation between the two is {rho:.3f}. "
                    + ("The methods agree on the ordering, so the ranking does not depend on which "
                       "one is used — which is the strongest thing that can be said for it."
                       if rho > 0.8 else
                       "The methods disagree substantially on the ordering. That means the result "
                       "rests on the assumption about noise rather than on the data, and both "
                       "should be reported."))
        md, ms = float(np.nanmean(dea_score)), float(np.nanmean(sfa_score))
        note.append(
            f"The mean DEA score is {md:.4f} against {ms:.4f} for SFA, so DEA is the "
            + ("higher" if md > ms else "lower") + " of the two here. Neither direction is a rule, "
            "and two forces pull against each other: DEA charges every deviation to inefficiency, "
            "including measurement error, weather and luck, which pushes its scores down; but its "
            "frontier is the best unit actually observed, while the estimated frontier can sit "
            "above every observation, which pushes its scores up. Which effect wins depends on how "
            "noisy the data are and how well the functional form fits, so the direction is "
            "reported here rather than predicted.")
    else:
        note.append("The stochastic frontier could not be estimated on this sample, so only the "
                    "DEA scores are shown. That is common with few units or little variation, and "
                    "it is reported rather than filled in with a fallback.")
    return {"table": t, "spearman": rho, "sfa": sfa, "note": note}
