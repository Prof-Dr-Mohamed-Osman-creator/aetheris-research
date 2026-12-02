# ==========================================
# Aetheris Research - Response surface methodology & screening designs (v1.15.1)
# ==========================================
"""Second-order designs and their analysis, plus the screening designs that precede them.

* Central composite designs (rotatable, spherical and face-centred), Box-Behnken designs and the full/fractional
  factorials they are built from, in coded (-1, +1) and natural units.
* Second-order models with lack-of-fit against pure error, canonical analysis (stationary point, eigenvalues,
  the nature of the surface), ridge analysis of a saddle and the path of steepest ascent.
* Multi-response optimisation by Derringer & Suich desirability.
* Fractional factorials 2^(k-p) with their generators, resolution and alias structure, Plackett-Burman designs and
  Taguchi orthogonal arrays with signal-to-noise ratios; effects with Lenth's pseudo standard error, half-normal and
  Pareto plots for unreplicated designs.

Validated against the R packages rsm (canonical analysis, steepest ascent, ccd / bbd) and published tables of
generators (Box, Hunter & Hunter 2005; Montgomery 2017).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations, product

import numpy as np
import pandas as pd
from scipy import optimize, stats

# --------------------------------------------------------------------------------------------- generators
# Minimum-aberration generators, Box, Hunter & Hunter (2005) Table 6.19 / Montgomery (2017) Table 8.14.
GENERATORS = {
    (3, 1): ["C=AB"], (4, 1): ["D=ABC"], (5, 1): ["E=ABCD"], (6, 1): ["F=ABCDE"], (7, 1): ["G=ABCDEF"],
    (5, 2): ["D=AB", "E=AC"], (6, 2): ["E=ABC", "F=BCD"], (7, 2): ["F=ABCD", "G=ABDE"], (8, 2): ["G=ABCD", "H=ABEF"],
    (6, 3): ["D=AB", "E=AC", "F=BC"], (7, 3): ["E=ABC", "F=BCD", "G=ACD"], (8, 3): ["F=ABC", "G=ABD", "H=BCDE"],
    (9, 3): ["G=ABCD", "H=ACEF", "J=CDEF"],
    (7, 4): ["D=AB", "E=AC", "F=BC", "G=ABC"], (8, 4): ["E=BCD", "F=ACD", "G=ABC", "H=ABD"],
    (9, 4): ["F=BCDE", "G=ACDE", "H=ABDE", "J=ABCE"], (10, 4): ["G=BCDF", "H=ACDF", "J=ABDE", "K=ABCE"],
    (8, 5): ["D=AB", "E=AC", "F=BC", "G=ABC", "H=AB"], (9, 5): ["E=ABC", "F=BCD", "G=ACD", "H=ABD", "J=ABCD"],
    (10, 5): ["F=ABCD", "G=ABCE", "H=ABDE", "J=ACDE", "K=BCDE"], (11, 5): ["G=ABC", "H=ABD", "J=ACD", "K=BCD", "L=ABCD"],
    (11, 7): ["E=ABC", "F=ABD", "G=ACD", "H=BCD", "J=ABCD", "K=AB", "L=AC"],
}
PB_SEEDS = {   # first rows of the Plackett-Burman (1946) cyclic designs
    12: "+ + - + + + - - - + -", 20: "+ + - - + + + + - + - + - - - - + + -",
    24: "+ + + + + - + - + + - - + + - - + - + - - - -",
}
TAGUCHI = {
    "L4 (2^3)": dict(runs=4, levels=3 * [2]), "L8 (2^7)": dict(runs=8, levels=7 * [2]),
    "L12 (2^11)": dict(runs=12, levels=11 * [2]), "L16 (2^15)": dict(runs=16, levels=15 * [2]),
    "L9 (3^4)": dict(runs=9, levels=4 * [3]), "L27 (3^13)": dict(runs=27, levels=13 * [3]),
    "L18 (2^1 3^7)": dict(runs=18, levels=[2] + 7 * [3]),
}
SN = {"larger": ("Larger-the-better", "كلما زاد كان أفضل"), "smaller": ("Smaller-the-better", "كلما قلّ كان أفضل"),
      "nominal": ("Nominal-the-best", "القيمة الاسمية هي الأفضل")}


def _lab(i: int) -> str:
    """Factor letters, skipping I (reserved for the identity)."""
    letters = [c for c in "ABCDEFGHJKLMNOPQRSTUVWXYZ"]
    return letters[i]


def _words(gens: list) -> list:
    """Defining words of the generators, e.g. 'D=ABC' -> frozenset('ABCD')."""
    out = []
    for g in gens:
        left, right = g.replace(" ", "").split("=")
        out.append(frozenset(left) ^ frozenset(right) if False else frozenset(left) | frozenset(right))
    return out


def defining_relation(gens: list) -> list:
    """Complete defining relation: all products of the generator words (symmetric difference)."""
    words = _words(gens)
    rel = []
    for r in range(1, len(words) + 1):
        for comb in combinations(words, r):
            w = frozenset()
            for x in comb:
                w = w ^ x
            if w:
                rel.append(w)
    return sorted(set(rel), key=lambda w: (len(w), sorted(w)))


def resolution(gens: list) -> int:
    rel = defining_relation(gens)
    return min((len(w) for w in rel), default=99)


def aliases(k: int, gens: list, max_order: int = 2) -> pd.DataFrame:
    """Alias structure up to interactions of order max_order."""
    rel = defining_relation(gens)
    names = [_lab(i) for i in range(k)]
    rows = []
    seen = set()
    for r in range(0, max_order + 1):
        for eff in combinations(names, r):
            e = frozenset(eff)
            if e in seen:
                continue
            group = sorted({frozenset(e) ^ w for w in rel} | {e}, key=lambda w: (len(w), sorted(w)))
            seen |= set(group)
            label = lambda w: "I" if not w else "".join(sorted(w))  # noqa: E731
            rows.append({"Effect": label(e), "Aliased with": " = ".join(label(w) for w in group[1:] if len(w) <= max(3, max_order + 1)) or "—",
                         "Order": r})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------- designs
@dataclass
class Design:
    book: pd.DataFrame           # the run order (coded and natural units)
    kind: str
    k: int
    coded: list                  # coded column names (x1…xk)
    natural: list                # natural column names
    info: dict = field(default_factory=dict)
    alias: pd.DataFrame | None = None


def _natural(coded: np.ndarray, lo: float, hi: float) -> np.ndarray:
    c, h = (hi + lo) / 2, (hi - lo) / 2
    return c + coded * h


def _factorial_points(k: int, p: int = 0, gens: list | None = None) -> np.ndarray:
    base = k - p
    full = np.array(list(product([-1, 1], repeat=base)), float)[:, ::-1]   # standard (Yates) order: x1 varies fastest
    if p == 0:
        return full
    gens = gens or GENERATORS[(k, p)]
    cols = [full[:, i] for i in range(base)]
    names = {_lab(i): i for i in range(base)}
    for g in gens:
        left, right = g.replace(" ", "").split("=")
        v = np.ones(len(full))
        for ch in right:
            v = v * full[:, names[ch]]
        cols.append(v)
        names[left] = len(cols) - 1
    order = [names[_lab(i)] for i in range(k)]
    return np.column_stack(cols)[:, order]


def frac_factorial(k: int, p: int = 0, reps: int = 1, center: int = 0, names: list | None = None,
                   lo_hi: list | None = None, randomize: bool = True, seed: int = 1, blocks: int = 1) -> Design:
    """Full (p = 0) or fractional 2^(k-p) factorial with optional centre points and replication."""
    gens = GENERATORS.get((k, p)) if p else []
    if p and gens is None:
        raise ValueError(f"No tabulated minimum-aberration generators for 2^({k}-{p})")
    F = _factorial_points(k, p, gens)
    X = np.vstack([F] * int(reps) + ([np.zeros((center, k))] if center else []))
    cod = [f"x{i + 1}" for i in range(k)]
    nm = names or [_lab(i) for i in range(k)]
    book = pd.DataFrame(X, columns=cod)
    book.insert(0, "type", ["factorial"] * (len(F) * reps) + ["centre"] * center)
    if lo_hi:
        for i, (lo, hi) in enumerate(lo_hi):
            book[nm[i]] = _natural(book[cod[i]].to_numpy(), lo, hi)
    if blocks > 1:
        book["block"] = _blocking(F, k, blocks, reps, center)
    if randomize:
        book = book.sample(frac=1, random_state=seed).reset_index(drop=True) if blocks == 1 else \
            book.groupby("block", group_keys=False).apply(lambda g: g.sample(frac=1, random_state=seed)).reset_index(drop=True)
    book.insert(0, "run", range(1, len(book) + 1))
    res = resolution(gens) if p else 99
    info = {"generators": gens, "resolution": res, "runs": len(book), "fraction": f"1/{2 ** p}" if p else "full",
            "defining relation": "I = " + " = ".join("".join(sorted(w)) for w in defining_relation(gens)) if p else "I"}
    return Design(book, f"2^({k}-{p})" if p else f"2^{k}", k, cod, nm, info, aliases(k, gens) if p else None)


def _blocking(F, k, blocks, reps, center):
    """Confound the highest-order interactions with blocks."""
    nb = int(np.log2(blocks))
    names = [_lab(i) for i in range(k)]
    defs = [names[-(i + 1):] for i in range(1, nb + 1)] if nb else []
    sign = np.ones((len(F), nb))
    for j, d in enumerate(defs):
        for ch in d:
            sign[:, j] *= F[:, names.index(ch)]
    code = np.zeros(len(F), int)
    for j in range(nb):
        code += (sign[:, j] < 0).astype(int) * 2 ** j
    out = list(code % blocks + 1) * reps + [1] * center
    return out[:len(F) * reps + center]


def plackett_burman(n: int, k: int | None = None, names: list | None = None, lo_hi: list | None = None,
                    center: int = 0, randomize: bool = True, seed: int = 1) -> Design:
    """Plackett-Burman screening design in n runs (n = 12, 20, 24) for up to n-1 two-level factors."""
    if n not in PB_SEEDS:
        raise ValueError("Plackett-Burman designs are tabulated here for 12, 20 and 24 runs")
    row = [1.0 if c == "+" else -1.0 for c in PB_SEEDS[n].split()]
    M = np.array([np.roll(row, i) for i in range(n - 1)] + [[-1.0] * (n - 1)])
    k = k or n - 1
    X = M[:, :k]
    if center:
        X = np.vstack([X, np.zeros((center, k))])
    cod = [f"x{i + 1}" for i in range(k)]
    nm = names or [_lab(i) for i in range(k)]
    book = pd.DataFrame(X, columns=cod)
    book.insert(0, "type", ["screening"] * (n) + ["centre"] * center)
    if lo_hi:
        for i, (lo, hi) in enumerate(lo_hi):
            book[nm[i]] = _natural(book[cod[i]].to_numpy(), lo, hi)
    if randomize:
        book = book.sample(frac=1, random_state=seed).reset_index(drop=True)
    book.insert(0, "run", range(1, len(book) + 1))
    return Design(book, f"Plackett-Burman {n}", k, cod, nm,
                  {"runs": len(book), "resolution": 3, "note": "main effects are partially aliased with two-factor interactions"})


def ccd(k: int, center: int = 5, alpha: str | float = "rotatable", p: int = 0, names: list | None = None,
        lo_hi: list | None = None, blocks: int = 1, center_factorial: int | None = None, randomize: bool = True,
        seed: int = 1) -> Design:
    """Central composite design: factorial (or fractional) points, 2k axial points and centre points.
    alpha: 'rotatable' = (2^(k-p))^(1/4), 'spherical' = sqrt(k), 'face' (CCF) = 1, or a number."""
    F = _factorial_points(k, p, GENERATORS.get((k, p)) if p else [])
    nf = len(F)
    a = {"rotatable": nf ** 0.25, "spherical": float(np.sqrt(k)), "face": 1.0, "orthogonal": _alpha_orthogonal(nf, k, center)}.get(alpha, alpha)
    a = float(a)
    A = np.zeros((2 * k, k))
    for i in range(k):
        A[2 * i, i], A[2 * i + 1, i] = -a, a
    cf = center if center_factorial is None else center_factorial
    ca = center - cf if center_factorial is not None else center
    parts = [("factorial", F), ("centre", np.zeros((cf, k))), ("axial", A), ("centre", np.zeros((max(ca, 0), k)))] if blocks > 1 else \
            [("factorial", F), ("axial", A), ("centre", np.zeros((center, k)))]
    X = np.vstack([p_ for _, p_ in parts if len(p_)])
    typ = sum([[t] * len(p_) for t, p_ in parts if len(p_)], [])
    cod = [f"x{i + 1}" for i in range(k)]
    nm = names or [_lab(i) for i in range(k)]
    book = pd.DataFrame(X, columns=cod)
    book.insert(0, "type", typ)
    if blocks > 1:                       # orthogonal blocking: factorial block(s) + one axial block
        blk = []
        fb = _blocking(F, k, blocks - 1, 1, 0) if blocks > 2 else [1] * nf
        blk += list(fb) + [1] * cf if blocks == 2 else list(fb) + [1] * cf
        blk += [blocks] * (2 * k + max(ca, 0))
        book["block"] = blk[:len(book)]
    if lo_hi:
        for i, (lo, hi) in enumerate(lo_hi):
            book[nm[i]] = _natural(book[cod[i]].to_numpy(), lo, hi)
    if randomize:
        book = (book.sample(frac=1, random_state=seed) if "block" not in book else
                book.groupby("block", group_keys=False).apply(lambda g: g.sample(frac=1, random_state=seed))).reset_index(drop=True)
    book.insert(0, "run", range(1, len(book) + 1))
    info = {"alpha": a, "runs": len(book), "factorial points": nf, "axial points": 2 * k, "centre points": center,
            "type": {1.0: "face-centred (CCF)"}.get(round(a, 6), "rotatable" if abs(a - nf ** 0.25) < 1e-9 else
                                                    ("spherical" if abs(a - np.sqrt(k)) < 1e-9 else "custom")),
            "fraction": f"1/{2 ** p}" if p else "full"}
    return Design(book, f"CCD k={k}", k, cod, nm, info)


def _alpha_orthogonal(nf, k, center):
    return float(np.sqrt(np.sqrt(nf * (nf + 2 * k + center)) - nf) / 2 * np.sqrt(2)) if nf else 1.0


# Box & Behnken (1960) incomplete-block structure: pairs of factors at ±1, the rest at 0.
BB_BLOCKS = {3: [(0, 1), (0, 2), (1, 2)], 4: [(0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2)],
             5: [(0, 1), (2, 3), (0, 3), (1, 4), (2, 4), (0, 2), (1, 3), (3, 4), (0, 4), (1, 2)],
             6: [(0, 1, 3), (1, 2, 4), (2, 3, 5), (0, 3, 4), (1, 4, 5), (0, 2, 5)],
             7: [(3, 4, 5), (0, 5, 6), (0, 1, 6), (1, 2, 3), (2, 4, 6), (0, 2, 4), (1, 3, 5)]}


def box_behnken(k: int, center: int = 3, names: list | None = None, lo_hi: list | None = None,
                randomize: bool = True, seed: int = 1) -> Design:
    """Box-Behnken design for 3–7 factors (three levels, no corner runs)."""
    if k not in BB_BLOCKS:
        raise ValueError("Box-Behnken designs are defined here for 3 to 7 factors")
    rows = []
    for blk in BB_BLOCKS[k]:
        for combo in product([-1, 1], repeat=len(blk)):
            r = np.zeros(k)
            for idx, v in zip(blk, combo):
                r[idx] = v
            rows.append(r)
    X = np.vstack([np.array(rows, float), np.zeros((center, k))])
    cod = [f"x{i + 1}" for i in range(k)]
    nm = names or [_lab(i) for i in range(k)]
    book = pd.DataFrame(X, columns=cod)
    book.insert(0, "type", ["design"] * len(rows) + ["centre"] * center)
    if lo_hi:
        for i, (lo, hi) in enumerate(lo_hi):
            book[nm[i]] = _natural(book[cod[i]].to_numpy(), lo, hi)
    if randomize:
        book = book.sample(frac=1, random_state=seed).reset_index(drop=True)
    book.insert(0, "run", range(1, len(book) + 1))
    return Design(book, f"Box-Behnken k={k}", k, cod, nm, {"runs": len(book), "centre points": center, "blocks": len(BB_BLOCKS[k])})


# --------------------------------------------------------------------------------------------- fitting
@dataclass
class Surface:
    coef: pd.DataFrame
    anova: pd.DataFrame
    r2: float
    r2adj: float
    r2pred: float
    rmse: float
    n: int
    order: int
    factors: list
    beta: np.ndarray
    names: list
    fitted: np.ndarray
    resid: np.ndarray
    data: pd.DataFrame
    y: str
    lof: dict = field(default_factory=dict)
    blocks: list = field(default_factory=list)
    centers: dict = field(default_factory=dict)      # natural centre and half-range per factor, for decoding


def _terms(k: int, order: int, factors: list):
    names, idx = ["Intercept"], [()]
    for i in range(k):
        names.append(factors[i])
        idx.append((i,))
    if order >= 2:
        for i, j in combinations(range(k), 2):
            names.append(f"{factors[i]}:{factors[j]}")
            idx.append((i, j))
        for i in range(k):
            names.append(f"{factors[i]}^2")
            idx.append((i, i))
    return names, idx


def _model_matrix(X: np.ndarray, k: int, order: int, factors: list):
    names, idx = _terms(k, order, factors)
    cols = []
    for t in idx:
        v = np.ones(len(X))
        for i in t:
            v = v * X[:, i]
        cols.append(v)
    return np.column_stack(cols), names


def fit_surface(df: pd.DataFrame, y: str, factors: list, order: int = 2, block: str | None = None,
                coded: bool = True, lo_hi: list | None = None) -> Surface:
    """Least-squares fit of a first- or second-order response surface in coded units, with lack of fit."""
    d = df[[y] + list(factors) + ([block] if block else [])].copy()
    for c in [y] + list(factors):                      # the block may be a label, so only these are numeric
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna().reset_index(drop=True)
    if len(d) < len(_terms(len(factors), order, list(factors))[0]):
        raise ValueError("Not enough complete runs for this model")
    Xn = d[list(factors)].to_numpy(float)
    centers = {}
    if coded:
        Xc = Xn
        for i, f in enumerate(factors):
            centers[f] = (0.0, 1.0)
    else:
        Xc = np.empty_like(Xn)
        for i, f in enumerate(factors):
            lo, hi = (lo_hi[i] if lo_hi else (Xn[:, i].min(), Xn[:, i].max()))
            c, h = (hi + lo) / 2, (hi - lo) / 2
            h = h or 1.0
            Xc[:, i] = (Xn[:, i] - c) / h
            centers[f] = (c, h)
    yv = d[y].to_numpy(float)
    M, names = _model_matrix(Xc, len(factors), order, list(factors))
    blocks = []
    if block:
        codes, uniq = pd.factorize(d[block].astype(str), sort=True)
        if len(uniq) > 1:
            B = np.zeros((len(d), len(uniq) - 1))
            for j in range(len(uniq) - 1):
                B[:, j] = (codes == j).astype(float) - (codes == len(uniq) - 1).astype(float)
            M = np.column_stack([M, B])
            blocks = [f"block[{u}]" for u in uniq[:-1]]
            names = names + blocks
    beta, *_ = np.linalg.lstsq(M, yv, rcond=None)
    fit = M @ beta
    res = yv - fit
    n, pq = len(yv), np.linalg.matrix_rank(M)
    sse = float(res @ res)
    sst = float(((yv - yv.mean()) ** 2).sum())
    dfe = n - pq
    mse = sse / dfe if dfe > 0 else np.nan
    XtXi = np.linalg.pinv(M.T @ M)
    se = np.sqrt(np.diag(XtXi) * mse)
    tval = beta / se
    pval = 2 * stats.t.sf(np.abs(tval), dfe) if dfe > 0 else np.full(len(beta), np.nan)
    coef = pd.DataFrame({"Term": names, "Coefficient": beta, "Std. error": se, "t": tval, "p-value": pval})
    h = np.einsum("ij,jk,ik->i", M, XtXi, M)
    press = float((res / (1 - np.clip(h, None, 1 - 1e-12))) @ (res / (1 - np.clip(h, None, 1 - 1e-12))))
    # ---- ANOVA: sequential (type I) sums of squares in model order, as rsm::anova reports them
    rows = []
    groups = []
    if blocks:
        groups.append(("Blocks", [i for i, nm in enumerate(names) if nm.startswith("block[")]))
    groups.append(("Linear", [i for i, nm in enumerate(names) if nm in factors]))
    if order >= 2:
        groups.append(("Interaction", [i for i, nm in enumerate(names) if ":" in nm]))
        groups.append(("Quadratic", [i for i, nm in enumerate(names) if nm.endswith("^2")]))
    cum = [0]
    prev = float(((yv - yv.mean()) ** 2).sum())
    for gname, ix in groups:
        cum = cum + ix
        b2, *_ = np.linalg.lstsq(M[:, cum], yv, rcond=None)
        rss = float(((yv - M[:, cum] @ b2) ** 2).sum())
        ss = prev - rss
        prev = rss
        rows.append({"Source": gname, "df": len(ix), "SS": ss, "MS": ss / len(ix) if ix else np.nan,
                     "F": (ss / len(ix)) / mse if ix and mse else np.nan})
    lof = lack_of_fit(Xc, yv, res, dfe, sse, d[block].astype(str).to_numpy() if block else None)
    rows.append({"Source": "Residual", "df": dfe, "SS": sse, "MS": mse, "F": np.nan})
    if lof:
        rows.append({"Source": "  Lack of fit", "df": lof["df_lof"], "SS": lof["ss_lof"], "MS": lof["ms_lof"], "F": lof["F"]})
        rows.append({"Source": "  Pure error", "df": lof["df_pe"], "SS": lof["ss_pe"], "MS": lof["ms_pe"], "F": np.nan})
    rows.append({"Source": "Total", "df": n - 1, "SS": sst, "MS": np.nan, "F": np.nan})
    an = pd.DataFrame(rows)
    an["p-value"] = [float(stats.f.sf(r["F"], r["df"], lof["df_pe"] if str(r["Source"]).strip() == "Lack of fit" else dfe))
                     if np.isfinite(r["F"]) and r["df"] > 0 else np.nan for _, r in an.iterrows()]
    return Surface(coef, an, 1 - sse / sst, 1 - (sse / dfe) / (sst / (n - 1)) if dfe > 0 else np.nan,
                   1 - press / sst, float(np.sqrt(mse)), n, order, list(factors), beta, names, fit, res, d, y, lof, blocks, centers)


def lack_of_fit(X: np.ndarray, y: np.ndarray, resid: np.ndarray, dfe: int, sse: float, block=None) -> dict:
    """Pure error from replicated design points (within a block, when the model has blocks); the rest is lack of fit."""
    key = pd.DataFrame(np.round(np.asarray(X, float), 8)).astype(str).agg("|".join, axis=1)
    if block is not None:
        key = key + "|" + pd.Series(block, index=key.index).astype(str)
    y = np.asarray(y, float).ravel()
    g = pd.DataFrame({"k": key, "y": y}).groupby("k")["y"]
    ss_pe = float(((g.transform("mean") - y) ** 2).sum())
    df_pe = int(len(y) - g.ngroups)
    df_lof = int(dfe - df_pe)
    if df_pe <= 0 or df_lof <= 0:
        return {}
    ss_lof = sse - ss_pe
    ms_lof, ms_pe = ss_lof / df_lof, ss_pe / df_pe
    F = ms_lof / ms_pe if ms_pe > 0 else np.nan
    return {"ss_lof": ss_lof, "df_lof": df_lof, "ms_lof": ms_lof, "ss_pe": ss_pe, "df_pe": df_pe, "ms_pe": ms_pe,
            "F": F, "p-value": float(stats.f.sf(F, df_lof, df_pe)) if np.isfinite(F) else np.nan}


# --------------------------------------------------------------------------------------------- canonical
def _bB(s: Surface):
    k = len(s.factors)
    idx = {nm: i for i, nm in enumerate(s.names)}
    b = np.array([s.beta[idx[f]] for f in s.factors])
    B = np.zeros((k, k))
    for i in range(k):
        B[i, i] = s.beta[idx[f"{s.factors[i]}^2"]]
    for i, j in combinations(range(k), 2):
        nm = f"{s.factors[i]}:{s.factors[j]}"
        B[i, j] = B[j, i] = s.beta[idx[nm]] / 2
    return b, B


def canonical(s: Surface) -> dict:
    """Stationary point, its nature and the canonical (eigen) form of the second-order surface."""
    if s.order < 2:
        raise ValueError("Canonical analysis needs a second-order model")
    b, B = _bB(s)
    xs = np.linalg.solve(2 * B, -b) if abs(np.linalg.det(B)) > 1e-12 else np.full(len(b), np.nan)
    idx = {nm: i for i, nm in enumerate(s.names)}
    ys = float(s.beta[idx["Intercept"]] + 0.5 * b @ xs) if np.isfinite(xs).all() else np.nan
    w, V = np.linalg.eigh(B)
    order = np.argsort(-w)
    w, V = w[order], V[:, order]
    if (w < 0).all():
        nature, nat_ar = "maximum", "قيمة عظمى"
    elif (w > 0).all():
        nature, nat_ar = "minimum", "قيمة صغرى"
    else:
        nature, nat_ar = "saddle point", "نقطة سرج"
    nat = {"natural": {f: s.centers[f][0] + xs[i] * s.centers[f][1] for i, f in enumerate(s.factors)}} if np.isfinite(xs).all() else {"natural": {}}
    per_block = {}
    if s.blocks:
        eff = [s.beta[s.names.index(b_)] for b_ in s.blocks]
        per_block = {b_.replace("block[", "").rstrip("]"): ys + e for b_, e in zip(s.blocks, eff)}
        per_block["(last block)"] = ys - sum(eff)
    return {"stationary_coded": dict(zip(s.factors, xs)), "stationary_natural": nat["natural"], "predicted": ys,
            "predicted_by_block": per_block,
            "eigenvalues": w, "eigenvectors": pd.DataFrame(V, index=s.factors, columns=[f"w{i + 1}" for i in range(len(w))]),
            "nature": nature, "nature_ar": nat_ar, "in_region": bool(np.isfinite(xs).all() and np.sqrt(xs @ xs) <= max(1.5, np.abs(s.data[s.factors].to_numpy(float)).max()))}


def steepest(s: Surface, distances=None, descent: bool = False) -> pd.DataFrame:
    """Path of steepest ascent (first-order) or the ridge path of a second-order surface (rsm::steepest)."""
    distances = list(np.arange(0, 5.5, 0.5) if distances is None else distances)
    idx = {nm: i for i, nm in enumerate(s.names)}
    rows = []
    if s.order == 1:
        g = np.array([s.beta[idx[f]] for f in s.factors])
        g = g / np.linalg.norm(g) * (-1 if descent else 1)
        for d in distances:
            x = g * d
            rows.append(dict(distance=d, **{f: x[i] for i, f in enumerate(s.factors)}, predicted=_pred(s, x)))
    else:
        b, B = _bB(s)
        for d in distances:
            x = _ridge_point(b, B, d, descent)
            rows.append(dict(distance=d, **{f: x[i] for i, f in enumerate(s.factors)}, predicted=_pred(s, x)))
    out = pd.DataFrame(rows)
    for i, f in enumerate(s.factors):
        c, h = s.centers[f]
        out[f"{f} (natural)"] = c + out[f] * h
    return out


def canonical_path(s: Surface, distances=None, descent: bool = False) -> pd.DataFrame:
    """Path away from the stationary point along the flattest eigenvector (rsm::canonical.path): the direction in
    which the response changes least, i.e. the ridge along which the optimum region extends."""
    cn = canonical(s)
    xs = np.array([cn["stationary_coded"][f] for f in s.factors])
    w = cn["eigenvalues"]
    V = cn["eigenvectors"].to_numpy()
    j = int(np.argmin(np.abs(w)))
    v = V[:, j]
    if (w[j] < 0) != descent:            # for a maximum, move along +v if the response rises
        v = v * np.sign(_pred(s, xs + 0.1 * v) - _pred(s, xs - 0.1 * v) or 1.0)
    rows = []
    for d in list(np.arange(0, 5.5, 0.5) if distances is None else distances):
        x = xs + d * v
        rows.append(dict(distance=d, **{f: x[i] for i, f in enumerate(s.factors)}, predicted=_pred(s, x)))
    out = pd.DataFrame(rows)
    for i, f in enumerate(s.factors):
        c, h = s.centers[f]
        out[f"{f} (natural)"] = c + out[f] * h
    return out


def _ridge_point(b, B, d, descent=False):
    """Maximise (or minimise) the predicted response on the sphere of radius d: (B - mu I) x = -b/2."""
    if d == 0:
        return np.zeros(len(b))
    w = np.linalg.eigvalsh(B)
    lo, hi = (w.max() + 1e-9, w.max() + 1e4) if not descent else (w.min() - 1e4, w.min() - 1e-9)
    for _ in range(200):
        mu = (lo + hi) / 2
        try:
            x = np.linalg.solve(B - mu * np.eye(len(b)), -b / 2)
        except np.linalg.LinAlgError:
            return np.full(len(b), np.nan)
        r = np.linalg.norm(x)
        if (r > d) == (not descent):
            lo = mu
        else:
            hi = mu
    return x


def _pred(s: Surface, x: np.ndarray) -> float:
    M, _ = _model_matrix(np.atleast_2d(x), len(s.factors), s.order, s.factors)
    if s.blocks:
        M = np.column_stack([M, np.zeros((1, len(s.blocks)))])
    return float((M @ s.beta).ravel()[0])


def predict_grid(s: Surface, i: int, j: int, hold: dict | None = None, n: int = 40, span: float | None = None) -> tuple:
    """Grid of predictions for a contour / surface plot of two factors, the others held at their coded value."""
    X = s.data[s.factors].to_numpy(float)
    span = span or float(np.abs(X).max())
    gx = np.linspace(-span, span, n)
    gy = np.linspace(-span, span, n)
    base = np.zeros(len(s.factors))
    for f, v in (hold or {}).items():
        base[s.factors.index(f)] = v
    Z = np.empty((n, n))
    for a in range(n):
        for b_ in range(n):
            x = base.copy()
            x[i], x[j] = gx[b_], gy[a]
            Z[a, b_] = _pred(s, x)
    ci, hi_ = s.centers[s.factors[i]]
    cj, hj = s.centers[s.factors[j]]
    return ci + gx * hi_, cj + gy * hj, Z


# --------------------------------------------------------------------------------------------- desirability
def desirability_single(y: np.ndarray, goal: str, low: float, high: float, target: float | None = None,
                        weight: float = 1.0) -> np.ndarray:
    """Derringer & Suich (1980) individual desirability."""
    y = np.asarray(y, float)
    d = np.zeros_like(y)
    if goal == "max":
        d = np.clip((y - low) / (high - low), 0, 1) ** weight
    elif goal == "min":
        d = np.clip((high - y) / (high - low), 0, 1) ** weight
    else:
        t = target if target is not None else (low + high) / 2
        up = (y <= t) & (y >= low)
        dn = (y > t) & (y <= high)
        d[up] = ((y[up] - low) / (t - low)) ** weight
        d[dn] = ((high - y[dn]) / (high - t)) ** weight
    return d


def optimise(surfaces: list, goals: list, span: float = 1.0, n_start: int = 40, seed: int = 0) -> dict:
    """Maximise the geometric mean of the individual desirabilities of several responses inside the coded region."""
    k = len(surfaces[0].factors)
    rng = np.random.default_rng(seed)

    def neg_D(x):
        ds = []
        for s, g in zip(surfaces, goals):
            yh = _pred(s, np.asarray(x))
            ds.append(float(desirability_single(np.array([yh]), g["goal"], g["low"], g["high"], g.get("target"), g.get("weight", 1.0))[0]))
        ds = np.array(ds)
        if (ds <= 0).any():
            return 1.0 - 1e-6 * float(ds.sum())
        return -float(np.exp(np.mean(np.log(ds))))
    best = None
    for x0 in np.vstack([np.zeros((1, k)), rng.uniform(-span, span, (n_start, k))]):
        r = optimize.minimize(neg_D, x0, method="L-BFGS-B", bounds=[(-span, span)] * k)
        if best is None or r.fun < best.fun:
            best = r
    x = best.x
    out = {"coded": dict(zip(surfaces[0].factors, x)), "D": -best.fun,
           "natural": {f: surfaces[0].centers[f][0] + x[i] * surfaces[0].centers[f][1] for i, f in enumerate(surfaces[0].factors)},
           "responses": {}}
    for s, g in zip(surfaces, goals):
        yh = _pred(s, x)
        out["responses"][s.y] = {"predicted": yh,
                                 "desirability": float(desirability_single(np.array([yh]), g["goal"], g["low"], g["high"], g.get("target"), g.get("weight", 1.0))[0])}
    return out


# --------------------------------------------------------------------------------------------- unreplicated effects
def effects(df: pd.DataFrame, y: str, factors: list, order: int = 2) -> pd.DataFrame:
    """Factorial effects (2 × coefficient) with Lenth's pseudo standard error for unreplicated designs."""
    d = df[[y] + list(factors)].apply(pd.to_numeric, errors="coerce").dropna()
    X = d[list(factors)].to_numpy(float)
    X = np.sign(X)
    M, names = _model_matrix(X, len(factors), 1, list(factors))
    cols, nm = [M[:, 0]], ["Intercept"]
    for r in range(1, order + 1):
        for comb in combinations(range(len(factors)), r):
            v = np.ones(len(X))
            for i in comb:
                v = v * X[:, i]
            cols.append(v)
            nm.append(":".join(factors[i] for i in comb))
    M = np.column_stack(cols)
    beta, *_ = np.linalg.lstsq(M, d[y].to_numpy(float), rcond=None)
    eff = 2 * beta[1:]
    s0 = 1.5 * np.median(np.abs(eff))
    pse = 1.5 * np.median([abs(e) for e in eff if abs(e) < 2.5 * s0] or [s0])
    t = eff / pse if pse else np.full(len(eff), np.nan)
    m = len(eff)
    df_lenth = max(1, m // 3)
    p = 2 * stats.t.sf(np.abs(t), df_lenth)
    tot = float((eff ** 2).sum())
    out = pd.DataFrame({"Effect": nm[1:], "Estimate": eff, "Coefficient": beta[1:], "|t| (Lenth)": np.abs(t), "p-value": p,
                        "Contribution %": 100 * eff ** 2 / tot if tot else np.full(len(eff), np.nan)})
    out["Margin of error (ME)"] = stats.t.ppf(0.975, df_lenth) * pse
    out["Simultaneous (SME)"] = stats.t.ppf((1 + 0.95 ** (1 / m)) / 2, df_lenth) * pse
    return out.sort_values("Contribution %", ascending=False).reset_index(drop=True)


def half_normal(eff: pd.DataFrame) -> pd.DataFrame:
    a = eff.copy().sort_values("Estimate", key=np.abs).reset_index(drop=True)
    m = len(a)
    a["Half-normal quantile"] = stats.norm.ppf((np.arange(1, m + 1) - 0.5) / (2 * m) + 0.5)
    a["|Estimate|"] = a["Estimate"].abs()
    return a


# --------------------------------------------------------------------------------------------- Taguchi
def taguchi_array(name: str, names: list | None = None, randomize: bool = False, seed: int = 1) -> Design:
    """Standard Taguchi orthogonal array (built from the linear-graph construction)."""
    spec = TAGUCHI[name]
    runs, levels = spec["runs"], spec["levels"]
    if runs == 12:                          # L12 is a Plackett-Burman design, not a 2^k group array
        A = (plackett_burman(12, 11, randomize=False).book[[f"x{i + 1}" for i in range(11)]].to_numpy() < 0).astype(int) + 1
    elif set(levels) == {2}:
        k = int(np.log2(runs))
        base = np.array(list(product([0, 1], repeat=k)))[:, ::-1]
        cols, used = [], []
        for r in range(1, k + 1):
            for comb in combinations(range(k), r):
                v = np.zeros(runs, int)
                for i in comb:
                    v ^= base[:, i]
                cols.append(v)
                used.append(comb)
        order = np.argsort([len(c) for c in used], kind="stable")
        A = np.column_stack([cols[i] for i in order])[:, :len(levels)] + 1
    elif set(levels) == {3}:
        k = int(round(np.log(runs) / np.log(3)))
        base = np.array(list(product([0, 1, 2], repeat=k)))[:, ::-1]
        cols = [base[:, i] for i in range(k)]
        for r in range(2, k + 1):
            for comb in combinations(range(k), r):
                for mult in product([1, 2], repeat=r - 1):
                    v = base[:, comb[0]].copy()
                    for i, m_ in zip(comb[1:], mult):
                        v = (v + m_ * base[:, i]) % 3
                    cols.append(v)
        A = np.column_stack(cols)[:, :len(levels)] + 1
    else:                                   # L18: one 2-level and seven 3-level columns
        L18 = _l18()
        A = L18[:, :len(levels)]
    nm = names or [f"F{i + 1}" for i in range(len(levels))]
    book = pd.DataFrame(A, columns=nm)
    book.insert(0, "run", range(1, runs + 1))
    if randomize:
        book = book.sample(frac=1, random_state=seed).reset_index(drop=True)
    return Design(book, name, len(levels), [], nm, {"runs": runs, "levels": levels,
                                                    "note": "orthogonal array: every pair of columns shows each level combination equally often"})


def _l18():
    """Standard Taguchi L18 (2^1 × 3^7) orthogonal array."""
    rows = [[1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 2, 2, 2, 2, 2, 2], [1, 1, 3, 3, 3, 3, 3, 3],
            [1, 2, 1, 1, 2, 2, 3, 3], [1, 2, 2, 2, 3, 3, 1, 1], [1, 2, 3, 3, 1, 1, 2, 2],
            [1, 3, 1, 2, 1, 3, 2, 3], [1, 3, 2, 3, 2, 1, 3, 1], [1, 3, 3, 1, 3, 2, 1, 2],
            [2, 1, 1, 3, 3, 2, 2, 1], [2, 1, 2, 1, 1, 3, 3, 2], [2, 1, 3, 2, 2, 1, 1, 3],
            [2, 2, 1, 2, 3, 1, 3, 2], [2, 2, 2, 3, 1, 2, 1, 3], [2, 2, 3, 1, 2, 3, 2, 1],
            [2, 3, 1, 3, 2, 3, 1, 2], [2, 3, 2, 1, 3, 1, 2, 3], [2, 3, 3, 2, 1, 2, 3, 1]]
    return np.array(rows)


def sn_ratio(values: np.ndarray, kind: str = "larger", target: float | None = None) -> float:
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return np.nan
    if kind == "larger":
        return float(-10 * np.log10(np.mean(1 / np.where(v == 0, np.nan, v) ** 2)))
    if kind == "smaller":
        return float(-10 * np.log10(np.mean(v ** 2)))
    s = v.std(ddof=1)
    if target is not None:
        return float(-10 * np.log10(np.mean((v - target) ** 2)))
    return float(10 * np.log10(v.mean() ** 2 / s ** 2)) if s > 0 else np.nan


def taguchi_analysis(df: pd.DataFrame, y: str, factors: list, kind: str = "larger", target: float | None = None,
                     rep_cols: list | None = None) -> dict:
    """Level means (and S/N ratios when a run is replicated), the response table and the optimal combination."""
    d = df.copy()
    reps = rep_cols or [y]
    d["_mean"] = d[reps].apply(pd.to_numeric, errors="coerce").mean(axis=1)
    if len(reps) > 1:
        d["_sn"] = [sn_ratio(r, kind, target) for r in d[reps].apply(pd.to_numeric, errors="coerce").to_numpy()]
    rows, best = [], {}
    for f in factors:
        g = d.groupby(f)
        means = g["_mean"].mean()
        rec = {"Factor": f, "Delta (mean)": float(means.max() - means.min())}
        for lev, v in means.items():
            rec[f"Level {lev}"] = float(v)
        if "_sn" in d:
            sns = g["_sn"].mean()
            rec["Delta (S/N)"] = float(sns.max() - sns.min())
            best[f] = sns.idxmax()
        else:
            best[f] = means.idxmax() if kind == "larger" else means.idxmin()
        rows.append(rec)
    tab = pd.DataFrame(rows)
    tab["Rank"] = tab["Delta (S/N)" if "Delta (S/N)" in tab else "Delta (mean)"].rank(ascending=False).astype(int)
    overall = float(d["_mean"].mean())
    pred = overall + float(np.nansum([float(d[d[f] == best[f]]["_mean"].mean()) - overall for f in factors]))
    return {"response_table": tab, "optimal": best, "grand_mean": overall, "predicted_optimum": pred,
            "levels": {f: sorted(d[f].unique()) for f in factors},
            "means": {f: d.groupby(f)["_mean"].mean() for f in factors},
            "sn": {f: d.groupby(f)["_sn"].mean() for f in factors} if "_sn" in d else {}}
