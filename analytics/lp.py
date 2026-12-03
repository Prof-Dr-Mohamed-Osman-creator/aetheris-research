# ==========================================
# Aetheris Research - v2.0 linear programming
# ==========================================
"""Linear programming: the simplex method with every tableau kept, duality, and sensitivity analysis.

The engine solves the problem twice over. `scipy`'s HiGHS gives the optimum to machine precision, and a
tableau simplex written out here reproduces the same answer while recording each iteration — the entering and
leaving variables, the ratios, the pivot and the whole tableau — because a student is asked to show the steps,
not only the answer. Where the two disagree the result says so rather than hiding it.
"""
from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import linprog

TOL = 1e-9
BIG = 1e30


# =====================================================================  the problem
@dataclass
class Model:
    """A linear programme in the user's own terms, before any conversion."""
    sense: str                                   # "max" or "min"
    c: np.ndarray                                # objective coefficients
    A: np.ndarray                                # constraint coefficients
    rel: list                                    # "<=", ">=", "=" per constraint
    b: np.ndarray                                # right-hand sides
    names: list                                  # variable names
    rows: list                                   # constraint names
    lower: np.ndarray                            # variable lower bounds (0 by default)
    upper: np.ndarray                            # variable upper bounds (inf by default)
    integer: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))
    binary: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))

    @property
    def n(self) -> int:
        return len(self.c)

    @property
    def m(self) -> int:
        return len(self.b)

    def table(self) -> pd.DataFrame:
        """The model as a table, the way it is written in a thesis appendix."""
        d = pd.DataFrame(self.A, columns=self.names, index=self.rows)
        d.insert(len(d.columns), "", [f" {r} " for r in self.rel])
        d.insert(len(d.columns), "RHS", self.b)
        obj = pd.DataFrame([list(self.c) + ["", np.nan]], columns=list(d.columns),
                           index=[f"{self.sense} Z"])
        return pd.concat([obj, d])

    def written(self) -> str:
        """The model written out in algebra."""
        def term(co, nm, first=False):
            if abs(co) < TOL:
                return ""
                                                            # a sign on the first term only when negative
            sign = ("-" if co < 0 else ("" if first else "+"))
            mag = "" if abs(abs(co) - 1) < TOL else _num(abs(co))
            return f" {sign} {mag}{nm}".replace("  ", " ")
        out = [f"{'Maximise' if self.sense == 'max' else 'Minimise'}   Z ="
               + "".join(term(co, nm, i == 0 or all(abs(x) < TOL for x in self.c[:i]))
                         for i, (co, nm) in enumerate(zip(self.c, self.names))),
               "subject to"]
        for i in range(self.m):
            lhs = "".join(term(co, nm, j == 0 or all(abs(x) < TOL for x in self.A[i, :j]))
                          for j, (co, nm) in enumerate(zip(self.A[i], self.names)))
            out.append(f"   {lhs}  {self.rel[i]}  {_num(self.b[i])}        ({self.rows[i]})")
        free = [nm for nm, lo in zip(self.names, self.lower) if lo <= -BIG / 2]
        bounded = [f"{_num(lo)} ≤ {nm} ≤ {_num(up)}" for nm, lo, up in
                   zip(self.names, self.lower, self.upper)
                   if up < BIG / 2 and lo > -BIG / 2 and (abs(lo) > TOL or up < BIG / 2)]
        nonneg = [nm for nm, lo, up in zip(self.names, self.lower, self.upper)
                  if abs(lo) < TOL and up >= BIG / 2]
        if nonneg:
            out.append("   " + ", ".join(nonneg) + " ≥ 0")
        for t in bounded:
            out.append("   " + t)
        if free:
            out.append("   " + ", ".join(free) + " free")
        if len(self.integer) and self.integer.any():
            out.append("   " + ", ".join(np.asarray(self.names)[self.integer]) + " integer")
        if len(self.binary) and self.binary.any():
            out.append("   " + ", ".join(np.asarray(self.names)[self.binary]) + " ∈ {0, 1}")
        return "\n".join(out)


def _num(x) -> str:
    x = float(x)
    if not np.isfinite(x):
        return "∞" if x > 0 else "-∞"
    if abs(x - round(x)) < 1e-9:
        return str(int(round(x)))
    return f"{x:.6g}"


def model(sense: str, c, A, rel, b, names=None, rows=None, lower=None, upper=None,
          integer=None, binary=None) -> Model:
    """Build a model, filling in the usual defaults: x ≥ 0 and generic names."""
    c = np.asarray(c, float).ravel()
    A = np.atleast_2d(np.asarray(A, float))
    b = np.asarray(b, float).ravel()
    n, m = len(c), len(b)
    if A.shape != (m, n):
        raise ValueError(f"A is {A.shape}; with {m} constraints and {n} variables it must be ({m}, {n}).")
    rel = [_rel(r) for r in (list(rel) if not isinstance(rel, str) else [rel] * m)]
    if len(rel) != m:
        raise ValueError("One relation is needed per constraint.")
    sense = sense.strip().lower()[:3]
    sense = "max" if sense.startswith("max") else "min"
    names = list(names) if names is not None else [f"x{j + 1}" for j in range(n)]
    rows = list(rows) if rows is not None else [f"C{i + 1}" for i in range(m)]
    lower = np.zeros(n) if lower is None else np.asarray(lower, float).ravel()
    upper = np.full(n, np.inf) if upper is None else np.asarray(upper, float).ravel()
    integer = np.zeros(n, bool) if integer is None else np.asarray(integer, bool).ravel()
    binary = np.zeros(n, bool) if binary is None else np.asarray(binary, bool).ravel()
    if binary.any():
        lower = np.where(binary, 0.0, lower)
        upper = np.where(binary, 1.0, upper)
        integer = integer | binary
    return Model(sense, c, A, rel, b, names, rows, lower, upper, integer, binary)


def _rel(r) -> str:
    r = str(r).strip()
    return {"<": "<=", "=<": "<=", "≤": "<=", "<=": "<=",
            ">": ">=", "=>": ">=", "≥": ">=", ">=": ">=",
            "=": "=", "==": "="}.get(r, r)


# =====================================================================  reading a model from text
_OBJ = re.compile(r"^\s*(max(?:imi[sz]e)?|min(?:imi[sz]e)?)\b\s*(?:z\s*=)?\s*(.*)$", re.I)
_SUBJ = re.compile(r"^\s*(s\.?\s*t\.?|subject\s+to|constraints?)\s*:?\s*$", re.I)
_TERM = re.compile(r"([+-]?\s*\d*\.?\d*(?:[eE][+-]?\d+)?)\s*\*?\s*([A-Za-z_][A-Za-z0-9_]*)")
_RELS = re.compile(r"(<=|=<|>=|=>|≤|≥|==|<|>|=)")
_INT = re.compile(r"^\s*(integers?|int|binar(?:y|ies)|bin|free)\s*:?\s*(.*)$", re.I)


def parse(text: str) -> Model:
    """Read a model written the way it appears in a textbook.

        max 5x1 + 4x2
        s.t.
        6x1 + 4x2 <= 24
        x1 + 2x2 <= 6
        x1 >= 0, x2 >= 0

    A name on a constraint is written before a colon: `labour: 6x1 + 4x2 <= 24`. Sections may be headed
    `integer:`, `binary:` or `free:`. Lines beginning with `#` are comments.
    """
    sense, c_terms, cons, special = None, None, [], {}
    for raw in str(text).splitlines():
        line = raw.split("#")[0].strip()
        if not line or _SUBJ.match(line):
            continue
        m = _OBJ.match(line)
        if m and sense is None:
            sense = "max" if m.group(1).lower().startswith("max") else "min"
            c_terms = _terms(m.group(2))
            continue
        m = _INT.match(line)
        if m and not _RELS.search(line):
            special[m.group(1).lower()[:3]] = [v.strip() for v in re.split(r"[,\s]+", m.group(2)) if v.strip()]
            continue
        label = None
        if ":" in line and not _RELS.search(line.split(":")[0]):
            label, line = line.split(":", 1)
            label, line = label.strip(), line.strip()
        for part in _split_commas(line):
            if not part.strip():
                continue
            if not _RELS.search(part):
                raise ValueError(f"This line has no relation (<=, >= or =): {part!r}")
            cons.append((label, part.strip()))
            label = None
    if sense is None or not c_terms:
        raise ValueError("No objective found. Begin with a line such as 'max 3x1 + 2x2'.")
    order = list(c_terms)
    parsed = []
    for label, part in cons:
        pieces = _RELS.split(part)
        if len(pieces) != 3:
            raise ValueError(f"Only one relation per constraint, please: {part!r}")
        lhs, rel, rhs = pieces[0], _rel(pieces[1]), pieces[2]
        lt, rt = _terms(lhs), _terms(rhs)
        const = lt.pop("", 0.0) - rt.pop("", 0.0)
        coef = {k: lt.get(k, 0.0) - rt.get(k, 0.0) for k in set(lt) | set(rt)}
        for k in coef:
            if k not in order:
                order.append(k)
        parsed.append((label, coef, rel, -const))
    bounds_lo = {k: 0.0 for k in order}
    bounds_up = {k: np.inf for k in order}
    keep = []
    for label, coef, rel, rhs in parsed:                       # a bound on one variable is not a constraint
        live = {k: v for k, v in coef.items() if abs(v) > TOL}
        if len(live) == 1 and label is None:
            (k, v), = live.items()
            val = rhs / v
            r = rel if v > 0 else {"<=": ">=", ">=": "<=", "=": "="}[rel]
            if r == ">=" and abs(val) < TOL:
                continue                                       # x ≥ 0 is the default
            if r == ">=":
                bounds_lo[k] = val
                continue
            if r == "<=" and val >= 0:
                bounds_up[k] = val
                continue
            if r == "=":
                bounds_lo[k] = bounds_up[k] = val
                continue
        keep.append((label, coef, rel, rhs))
    n = len(order)
    A = np.zeros((len(keep), n))
    for i, (_, coef, _, _) in enumerate(keep):
        for k, v in coef.items():
            A[i, order.index(k)] = v
    for k in special.get("fre", []):
        if k in bounds_lo:
            bounds_lo[k] = -np.inf
    integer = np.array([k in special.get("int", []) or k in special.get("bin", []) for k in order])
    binary = np.array([k in special.get("bin", []) for k in order])
    return model(sense, [c_terms.get(k, 0.0) for k in order], A,
                 [r for _, _, r, _ in keep], [rhs for _, _, _, rhs in keep], order,
                 [lab or f"C{i + 1}" for i, (lab, _, _, _) in enumerate(keep)],
                 [bounds_lo[k] for k in order], [bounds_up[k] for k in order], integer, binary)


def _split_commas(line: str) -> list:
    """Split `x1 >= 0, x2 >= 0` into separate constraints, leaving a single constraint alone."""
    parts = [p for p in line.split(",") if p.strip()]
    return parts if all(_RELS.search(p) for p in parts) else [line]


def _terms(expr: str) -> dict:
    """Pull the coefficients out of one side of a constraint; a bare number lands under the key ''."""
    expr = str(expr).replace(" ", "")
    if not expr:
        return {}
    out, pos = {}, 0
    for m in _TERM.finditer(expr):
        if m.start() > pos:
            chunk = expr[pos:m.start()]
            if chunk.strip("+-"):
                out[""] = out.get("", 0.0) + float(chunk)
        co = m.group(1).replace(" ", "")
        co = {"": 1.0, "+": 1.0, "-": -1.0}.get(co, None) if co in ("", "+", "-") else float(co)
        out[m.group(2)] = out.get(m.group(2), 0.0) + co
        pos = m.end()
    tail = expr[pos:]
    if tail.strip("+-"):
        out[""] = out.get("", 0.0) + float(tail)
    return out


# =====================================================================  standard form and the tableau
@dataclass
class Standard:
    """The problem as the simplex works on it: minimise c'x subject to Ax = b, x ≥ 0, b ≥ 0."""
    A: np.ndarray
    b: np.ndarray
    c: np.ndarray
    names: list                                  # every column, structural then slack/surplus/artificial
    kind: list                                   # "structural" | "slack" | "surplus" | "artificial"
    rows: list
    basis: list                                  # column index basic in each row
    artificial: list                             # indices of the artificial columns
    maximise: bool
    flipped: list                                # rows multiplied by -1 to make b ≥ 0
    free_split: dict                             # a free variable became x⁺ − x⁻
    bound_rows: list                             # constraints added for non-default bounds


def standardise(mod: Model) -> Standard:
    """Add slack, surplus and artificial variables, and make every right-hand side non-negative."""
    A, b, rel = mod.A.copy(), mod.b.copy(), list(mod.rel)
    rows, names = list(mod.rows), list(mod.names)
    c = mod.c.copy()
    lower, upper = mod.lower.copy(), mod.upper.copy()
    bound_rows, free_split = [], {}
    # a free variable is written as the difference of two non-negative ones
    for j in np.where(lower <= -BIG / 2)[0][::-1]:
        A = np.hstack([A, -A[:, [j]]])
        c = np.append(c, -c[j])
        free_split[names[j]] = (names[j] + "⁺", names[j] + "⁻")
        names.append(names[j] + "⁻")
        names[j] = names[j] + "⁺"
        lower = np.append(lower, 0.0)
        lower[j] = 0.0
        upper = np.append(upper, np.inf)
    # a non-zero lower bound is shifted away; an upper bound becomes a constraint
    shift = np.where(np.isfinite(lower) & (np.abs(lower) > TOL), lower, 0.0)
    if np.any(np.abs(shift) > TOL):
        b = b - A @ shift
    for j in np.where(np.isfinite(upper) & (upper < BIG / 2))[0]:
        row = np.zeros(A.shape[1])
        row[j] = 1.0
        A = np.vstack([A, row])
        b = np.append(b, upper[j] - shift[j])
        rel.append("<=")
        rows.append(f"{names[j]} ≤ {_num(upper[j])}")
        bound_rows.append(len(rows) - 1)
    flipped = []
    for i in range(len(b)):
        if b[i] < -TOL:
            A[i], b[i] = -A[i], -b[i]
            rel[i] = {"<=": ">=", ">=": "<=", "=": "="}[rel[i]]
            flipped.append(i)
    m, n0 = A.shape
    kind = ["structural"] * n0
    cols, basis, artificial = [], [0] * m, []
    for i, r in enumerate(rel):
        if r == "<=":
            e = np.zeros(m)
            e[i] = 1.0
            cols.append(e)
            names.append(f"s{i + 1}")
            kind.append("slack")
            basis[i] = n0 + len(cols) - 1
        elif r == ">=":
            e = np.zeros(m)
            e[i] = -1.0
            cols.append(e)
            names.append(f"e{i + 1}")
            kind.append("surplus")
    for i, r in enumerate(rel):                                # artificials where there is no basic column
        if r in (">=", "="):
            e = np.zeros(m)
            e[i] = 1.0
            cols.append(e)
            names.append(f"a{i + 1}")
            kind.append("artificial")
            basis[i] = n0 + len(cols) - 1
            artificial.append(n0 + len(cols) - 1)
    A = np.hstack([A, np.array(cols).T if cols else np.zeros((m, 0))])
    c = np.concatenate([c, np.zeros(A.shape[1] - len(c))])
    obj = -c if mod.sense == "max" else c.copy()               # work internally as a minimisation
    st = Standard(A, b, obj, names, kind, rows, basis, artificial, mod.sense == "max", flipped,
                  free_split, bound_rows)
    st.shift = shift                                           # noqa: B010  (recorded for un-shifting later)
    st.n_structural = n0
    return st


def _tableau_frame(st: Standard, T: np.ndarray, basis: list, maximise: bool, show_sense: bool) -> pd.DataFrame:
    """One tableau as a table, with the objective row written in the user's own sense."""
    cols = list(st.names) + ["RHS"]
    body = pd.DataFrame(T[1:], columns=cols)
    body.insert(0, "basic", [st.names[j] for j in basis])
    z = T[0].copy()
    if maximise and show_sense:
        z = -z                                                 # cⱼ − zⱼ, the usual row for a max problem
        z[-1] = -z[-1]
    head = pd.DataFrame([["Z"] + list(z)], columns=["basic"] + cols)
    out = pd.concat([body, head], ignore_index=True)
    return out


@dataclass
class Simplex:
    """The run of the algorithm: every tableau, the pivots and what the final tableau says."""
    tableaux: list
    steps: pd.DataFrame
    status: str
    x: np.ndarray
    z: float
    basis: list
    final: np.ndarray
    method: str
    phase1_tableaux: list = field(default_factory=list)
    note: list = field(default_factory=list)
    iterations: int = 0


def _pivot(T: np.ndarray, basis: list, row: int, col: int):
    T[row + 1] = T[row + 1] / T[row + 1, col]
    for r in range(T.shape[0]):
        if r != row + 1 and abs(T[r, col]) > TOL:
            T[r] = T[r] - T[r, col] * T[row + 1]
    basis[row] = col


def _entering(z: np.ndarray, allowed: np.ndarray, rule: str) -> int:
    """Pick the entering column: the most negative reduced cost, or the lowest index (Bland, no cycling)."""
    z = z[:len(allowed)]                                       # the last entry is the RHS, not a column
    neg = np.where(allowed & (z < -1e-9))[0]
    if not len(neg):
        return -1
    return int(neg[0]) if rule == "bland" else int(neg[np.argmin(z[neg])])


def _ratios(T: np.ndarray, col: int) -> pd.Series:
    out = []
    for i in range(1, T.shape[0]):
        out.append(T[i, -1] / T[i, col] if T[i, col] > 1e-9 else np.nan)
    return pd.Series(out)


def _run(T: np.ndarray, basis: list, st: Standard, allowed: np.ndarray, rule: str, label: str,
         maximise: bool, show_sense: bool, cap: int = 400) -> tuple:
    """Iterate to optimality, recording each tableau before its pivot."""
    tableaux, steps, status = [], [], "optimal"
    for it in range(cap):
        col = _entering(T[0], allowed, rule)
        frame = _tableau_frame(st, T, basis, maximise, show_sense)
        if col < 0:
            tableaux.append({"phase": label, "iteration": it, "table": frame, "entering": None,
                             "leaving": None, "ratios": None, "pivot": None})
            break
        rat = _ratios(T, col)
        if rat.isna().all():
            tableaux.append({"phase": label, "iteration": it, "table": frame,
                             "entering": st.names[col], "leaving": None, "ratios": rat, "pivot": None})
            status = "unbounded"
            break
        row = int(rat.idxmin())
        tableaux.append({"phase": label, "iteration": it, "table": frame, "entering": st.names[col],
                         "leaving": st.names[basis[row]], "ratios": rat,
                         "pivot": (row, col, float(T[row + 1, col]))})
        steps.append({"iteration": it + 1, "entering": st.names[col], "leaving": st.names[basis[row]],
                      "pivot row": st.rows[row] if row < len(st.rows) else f"R{row + 1}",
                      "pivot element": float(T[row + 1, col]),
                      "minimum ratio": float(rat.min()),
                      "Z": float(-T[0, -1] if not maximise else T[0, -1])})
        _pivot(T, basis, row, col)
    else:
        status = "iteration limit"
    return T, basis, tableaux, pd.DataFrame(steps), status


def simplex(mod: Model, method: str = "two-phase", rule: str = "dantzig", big_m: float = None) -> Simplex:
    """Solve by the tableau simplex, keeping every tableau.

    `method` is "two-phase" or "big-m" where artificial variables are needed, and plain simplex otherwise.
    `rule` is "dantzig" (the most negative reduced cost) or "bland" (the lowest index, which cannot cycle).
    """
    st = standardise(mod)
    m, n = st.A.shape
    note = []
    if st.flipped:
        note.append(f"{len(st.flipped)} constraint(s) had a negative right-hand side and were multiplied "
                    "through by −1, which reverses the relation.")
    if st.free_split:
        note.append("A free variable was written as the difference of two non-negative variables: "
                    + ", ".join(f"{k} = {v[0]} − {v[1]}" for k, v in st.free_split.items()) + ".")
    if st.bound_rows:
        note.append(f"{len(st.bound_rows)} upper bound(s) were added as constraints so that they appear in "
                    "the tableau and get a shadow price of their own.")
    allowed = np.ones(n, bool)
    T = np.zeros((m + 1, n + 1))
    T[1:, :n], T[1:, -1] = st.A, st.b
    basis = list(st.basis)
    p1_tab = []
    if st.artificial:
        if method == "big-m":
            M = big_m if big_m else max(1e3, 1e3 * (np.max(np.abs(st.c)) + 1))
            c = st.c.copy()
            c[st.artificial] = M
            T[0, :n] = c
            for i, bj in enumerate(basis):                     # price out the basic columns
                if abs(T[0, bj]) > TOL:
                    T[0] = T[0] - T[0, bj] * T[1 + i]
            note.append(f"Big-M method with M = {_num(M)}: the artificial variables carry a penalty large "
                        "enough that the optimum drives them out of the basis.")
            T, basis, tableaux, steps, status = _run(T, basis, st, allowed, rule, "big-m",
                                                     st.maximise, True)
        else:
            c1 = np.zeros(n)
            c1[st.artificial] = 1.0
            T[0, :n] = c1
            for i, bj in enumerate(basis):
                if abs(T[0, bj]) > TOL:
                    T[0] = T[0] - T[0, bj] * T[1 + i]
            T, basis, p1_tab, s1, status = _run(T, basis, st, allowed, rule, "phase 1", False, False)
            infeas = -T[0, -1]
            if status == "optimal" and infeas > 1e-7:
                return Simplex([], s1, "infeasible", np.full(mod.n, np.nan), np.nan, basis, T,
                               "two-phase", p1_tab,
                               note + [f"Phase 1 ends with the artificial variables summing to "
                                       f"{_num(infeas)} > 0, so the constraints cannot all be met: the "
                                       "problem is infeasible."], len(s1))
            for i, bj in enumerate(basis):                     # drive any artificial still basic at zero out
                if bj in st.artificial:
                    cand = [j for j in range(st.n_structural) if abs(T[1 + i, j]) > 1e-9]
                    if cand:
                        _pivot(T, basis, i, cand[0])
            allowed[st.artificial] = False
            T[0] = 0.0
            T[0, :n] = st.c
            T[0, st.artificial] = 0.0
            for i, bj in enumerate(basis):
                if abs(T[0, bj]) > TOL:
                    T[0] = T[0] - T[0, bj] * T[1 + i]
            note.append(f"Phase 1 cleared the artificial variables in {len(s1)} iteration(s); phase 2 then "
                        "optimises the original objective from that feasible basis.")
            T, basis, tableaux, steps, status = _run(T, basis, st, allowed, rule, "phase 2",
                                                     st.maximise, True)
            steps = pd.concat([s1.assign(phase="phase 1"), steps.assign(phase="phase 2")],
                              ignore_index=True) if len(steps) else s1.assign(phase="phase 1")
            method = "two-phase"
    else:
        T[0, :n] = st.c
        method = "simplex"
        T, basis, tableaux, steps, status = _run(T, basis, st, allowed, rule, "simplex",
                                                 st.maximise, True)
    xfull = np.zeros(n)
    for i, bj in enumerate(basis):
        xfull[bj] = T[1 + i, -1]
    x = _unpack(xfull, st, mod)
    z = float(-T[0, -1]) if not st.maximise else float(T[0, -1])
    if status == "unbounded":
        z = np.inf if st.maximise else -np.inf
        note.append("The entering column has no positive entry, so the objective can be improved without "
                    "limit: the problem is unbounded. A constraint is missing.")
    return Simplex(tableaux, steps, status, x, z, basis, T, method, p1_tab, note,
                   int(len(steps)))


def _unpack(xfull: np.ndarray, st: Standard, mod: Model) -> np.ndarray:
    """Recover the user's variables from the standard-form solution."""
    x = np.array(xfull[:st.n_structural], float)
    for orig, (plus, minus) in st.free_split.items():
        jp, jm = st.names.index(plus), st.names.index(minus)
        x[jp] = x[jp] - xfull[jm]
    out = x[:mod.n] + getattr(st, "shift", np.zeros(mod.n))[:mod.n]
    return out


# =====================================================================  duality
def dual(mod: Model) -> Model:
    """The dual problem. Every constraint of the primal becomes a dual variable whose optimal value is the
    shadow price of that constraint, and every primal variable becomes a dual constraint."""
    sense = "min" if mod.sense == "max" else "max"
    A, b, c, rel = mod.A, mod.b, mod.c, list(mod.rel)
    # put the primal in canonical form first: for a max problem every row ≤, for a min problem every row ≥
    want = "<=" if mod.sense == "max" else ">="
    rows_A, rows_b, dual_lower, dual_upper, names = [], [], [], [], []
    for i in range(mod.m):
        if rel[i] == "=":
            rows_A.append(A[i]), rows_b.append(b[i])
            dual_lower.append(-np.inf), dual_upper.append(np.inf)
            names.append(f"y{i + 1}")
        elif rel[i] == want:
            rows_A.append(A[i]), rows_b.append(b[i])
            dual_lower.append(0.0), dual_upper.append(np.inf)
            names.append(f"y{i + 1}")
        else:
            rows_A.append(-A[i]), rows_b.append(-b[i])
            dual_lower.append(0.0), dual_upper.append(np.inf)
            names.append(f"y{i + 1}")
    Ad = np.array(rows_A).T
    rel_d = [">=" if mod.sense == "max" else "<="] * mod.n
    return model(sense, rows_b, Ad, rel_d, c, names,
                 [f"dual of {nm}" for nm in mod.names], dual_lower, dual_upper)


def duality_table(mod: Model, res) -> pd.DataFrame:
    """Primal and dual side by side, with the complementary-slackness check."""
    out = []
    for i, r in enumerate(mod.rows):
        slack = float(mod.b[i] - mod.A[i] @ res.x)
        y = float(res.shadow["shadow price"].iloc[i])
        out.append({"Constraint": r, "relation": mod.rel[i], "RHS": float(mod.b[i]),
                    "used": float(mod.A[i] @ res.x), "slack/surplus": abs(slack),
                    "binding": abs(slack) < 1e-7, "dual variable": f"y{i + 1}", "shadow price": y,
                    "complementary": bool(abs(slack) < 1e-7 or abs(y) < 1e-7)})
    return pd.DataFrame(out)


# =====================================================================  the full solve, with sensitivity
@dataclass
class Solution:
    model: Model
    status: str
    x: np.ndarray
    z: float
    variables: pd.DataFrame
    shadow: pd.DataFrame
    ranging_obj: pd.DataFrame
    ranging_rhs: pd.DataFrame
    binding: list
    tableau: Simplex
    diagnostics: pd.DataFrame
    alternates: list = field(default_factory=list)
    note: list = field(default_factory=list)


def solve(mod: Model, method: str = "two-phase", rule: str = "dantzig", sensitivity: bool = True) -> Solution:
    """Solve the programme and report everything a thesis table needs.

    The optimum is taken from HiGHS, which is numerically the safer solver; the tableau simplex is run
    alongside so the steps can be shown, and a disagreement between the two is reported, not hidden.
    """
    bounds = list(zip(np.where(np.isfinite(mod.lower), mod.lower, None),
                      np.where(np.isfinite(mod.upper), mod.upper, None)))
    A_ub, b_ub, A_eq, b_eq = [], [], [], []
    for i in range(mod.m):
        if mod.rel[i] == "<=":
            A_ub.append(mod.A[i]), b_ub.append(mod.b[i])
        elif mod.rel[i] == ">=":
            A_ub.append(-mod.A[i]), b_ub.append(-mod.b[i])
        else:
            A_eq.append(mod.A[i]), b_eq.append(mod.b[i])
    c = -mod.c if mod.sense == "max" else mod.c
    r = linprog(c, A_ub=np.array(A_ub) if A_ub else None, b_ub=np.array(b_ub) if b_ub else None,
                A_eq=np.array(A_eq) if A_eq else None, b_eq=np.array(b_eq) if b_eq else None,
                bounds=bounds, method="highs")
    status = {0: "optimal", 2: "infeasible", 3: "unbounded", 1: "iteration limit"}.get(r.status, "failed")
    tab = simplex(mod, method=method, rule=rule)
    note = list(tab.note)
    if status == "optimal":
        x = np.asarray(r.x, float)
        z = float(-r.fun if mod.sense == "max" else r.fun)
        if tab.status == "optimal" and abs(tab.z - z) > 1e-6 * max(1.0, abs(z)):
            note.append(f"The tableau simplex reached Z = {_num(tab.z)} while HiGHS reached {_num(z)}; the "
                        "HiGHS answer is reported. Tell us about this model — it should not happen.")
    else:
        x = np.full(mod.n, np.nan)
        z = np.nan if status != "unbounded" else (np.inf if mod.sense == "max" else -np.inf)
        if status != tab.status:
            note.append(f"HiGHS reports the problem {status} while the tableau simplex reports "
                        f"{tab.status}.")
    if status != "optimal":
        empty = pd.DataFrame()
        return Solution(mod, status, x, z, empty, empty, empty, empty, [], tab,
                        _diagnostics(mod, None, status), [], note)
    shadow, r_obj, r_rhs, binding = _sensitivity(mod, x, z, r) if sensitivity else (
        pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), [])
    red = _reduced_costs(mod, x, shadow)
    varr = pd.DataFrame({"Variable": mod.names, "value": x,
                         "objective coefficient": mod.c, "reduced cost": red,
                         "status": ["basic" if abs(v) > 1e-9 else "non-basic" for v in x],
                         "contribution": mod.c * x})
    if sensitivity and len(r_obj):
        varr = varr.merge(r_obj, on="Variable", how="left")
    alts = _alternate_optima(mod, x, z)
    diag = _diagnostics(mod, (x, z, shadow, varr, alts), status)
    return Solution(mod, status, x, z, varr, shadow, r_obj, r_rhs, binding, tab, diag, alts, note)


def _duals(mod: Model, r) -> np.ndarray:
    """The dual value of every constraint, in the user's own row order, read off the solver.

    HiGHS returns a marginal per inequality and per equality row in the order they were handed over, so they
    have to be put back into the user's order, and the sign restored: a `≥` row was negated on the way in,
    and a maximisation was solved as a minimisation.
    """
    y = np.zeros(mod.m)
    ineq = np.asarray(getattr(r, "ineqlin").marginals, float) if hasattr(r, "ineqlin") else np.zeros(0)
    eq = np.asarray(getattr(r, "eqlin").marginals, float) if hasattr(r, "eqlin") else np.zeros(0)
    k_i = k_e = 0
    flip = -1.0 if mod.sense == "max" else 1.0
    for i in range(mod.m):
        if mod.rel[i] == "<=":
            y[i] = flip * ineq[k_i]
            k_i += 1
        elif mod.rel[i] == ">=":
            y[i] = -flip * ineq[k_i]                           # the row was multiplied by −1 on the way in
            k_i += 1
        else:
            y[i] = flip * eq[k_e]
            k_e += 1
    return np.where(np.abs(y) < 1e-10, 0.0, y)


def _sensitivity(mod: Model, x: np.ndarray, z: float, r) -> tuple:
    """Shadow prices, their one-sided derivatives, and the ranges over which the basis stays optimal.

    The shadow price is the solver's dual value, which is exact. Because a degenerate programme has more
    than one dual solution, the derivative of the optimum is also computed on each side: when relaxing a
    constraint by a unit is worth less than tightening it by a unit costs, the shadow price is not unique
    and the table says so — a warning no standard solver prints, and the commonest way a sensitivity table
    is misread.
    """
    y_all = _duals(mod, r)
    shadow_rows, binding = [], []
    for i in range(mod.m):
        slack = float(mod.b[i] - mod.A[i] @ x)
        tight = abs(slack) < 1e-7 or mod.rel[i] == "="
        if tight:
            binding.append(mod.rows[i])
        y = float(y_all[i])
        right, left = _one_sided(mod, i, z)
        lo, hi = _rhs_range(mod, i, y, z)
        shadow_rows.append({"Constraint": mod.rows[i], "relation": mod.rel[i], "RHS": float(mod.b[i]),
                            "used": float(mod.A[i] @ x), "slack/surplus": abs(slack), "binding": tight,
                            "shadow price": y,
                            "worth of +1": right, "cost of −1": left,
                            "unique": bool(not np.isfinite(right) or not np.isfinite(left)
                                           or abs(right - left) < 1e-5),
                            "lower RHS": lo, "upper RHS": hi,
                            "allowable decrease": float(mod.b[i]) - lo,
                            "allowable increase": hi - float(mod.b[i])})
    shadow = pd.DataFrame(shadow_rows)
    obj_rows = []
    for j in range(mod.n):
        lo, hi = _obj_range(mod, j, x)
        obj_rows.append({"Variable": mod.names[j], "coefficient": float(mod.c[j]),
                         "lower coefficient": lo, "upper coefficient": hi,
                         "allowable decrease": float(mod.c[j]) - lo,
                         "allowable increase": hi - float(mod.c[j])})
    return shadow, pd.DataFrame(obj_rows), shadow[["Constraint", "RHS", "lower RHS", "upper RHS",
                                                   "allowable decrease", "allowable increase"]], binding


def _one_sided(mod: Model, i: int, z: float, h: float = 1e-6) -> tuple:
    """The right and left derivative of the optimum with respect to one right-hand side."""
    out = []
    for step in (h, -h):
        b2 = mod.b.copy()
        b2[i] += step
        zz = _z_of(mod, b=b2)
        out.append((zz - z) / step if np.isfinite(zz) else np.nan)
    return float(np.round(out[0], 6)), float(np.round(out[1], 6))


def _z_of(mod: Model, c=None, b=None) -> float:
    """The optimum with one coefficient vector or right-hand side replaced."""
    cc = mod.c if c is None else c
    bb = mod.b if b is None else b
    A_ub, b_ub, A_eq, b_eq = [], [], [], []
    for i in range(mod.m):
        if mod.rel[i] == "<=":
            A_ub.append(mod.A[i]), b_ub.append(bb[i])
        elif mod.rel[i] == ">=":
            A_ub.append(-mod.A[i]), b_ub.append(-bb[i])
        else:
            A_eq.append(mod.A[i]), b_eq.append(bb[i])
    bounds = list(zip(np.where(np.isfinite(mod.lower), mod.lower, None),
                      np.where(np.isfinite(mod.upper), mod.upper, None)))
    r = linprog(-cc if mod.sense == "max" else cc,
                A_ub=np.array(A_ub) if A_ub else None, b_ub=np.array(b_ub) if b_ub else None,
                A_eq=np.array(A_eq) if A_eq else None, b_eq=np.array(b_eq) if b_eq else None,
                bounds=bounds, method="highs")
    if r.status != 0:
        return np.nan
    return float(-r.fun if mod.sense == "max" else r.fun)


def _rhs_range(mod: Model, i: int, y: float, z: float, span: float = 1e9) -> tuple:
    """How far bᵢ can move before the shadow price changes.

    Z is piecewise linear in b, so the breakpoint is where it stops following the line z + y·δ. The bracket
    is widened geometrically and then bisected to machine precision.
    """
    def ok(delta):
        b2 = mod.b.copy()
        b2[i] += delta
        zz = _z_of(mod, b=b2)
        if not np.isfinite(zz):
            return False
        # compare slopes, not levels: a tiny step is close in Z however wrong the rate
        return abs(zz - (z + y * delta)) <= 1e-10 * max(1.0, abs(y)) * abs(delta) + 1e-11
    out = []
    for sign in (-1.0, 1.0):
        if not ok(sign * 1e-7):
            out.append(0.0)
            continue
        lo = 1e-7
        hi = lo
        while hi < span and ok(sign * hi * 10):                # grow the bracket while still linear
            hi *= 10
        if hi >= span:
            out.append(np.inf)
            continue
        lo, hi = hi, hi * 10
        for _ in range(80):
            mid = (lo + hi) / 2
            if ok(sign * mid):
                lo = mid
            else:
                hi = mid
        out.append(lo)
    return float(mod.b[i]) - out[0], float(mod.b[i]) + out[1]


def _obj_range(mod: Model, j: int, x: np.ndarray, span: float = 1e9) -> tuple:
    """How far cⱼ can move before the optimal solution changes."""
    def ok(delta):
        c2 = mod.c.copy()
        c2[j] += delta
        A_ub, b_ub, A_eq, b_eq = [], [], [], []
        for i in range(mod.m):
            if mod.rel[i] == "<=":
                A_ub.append(mod.A[i]), b_ub.append(mod.b[i])
            elif mod.rel[i] == ">=":
                A_ub.append(-mod.A[i]), b_ub.append(-mod.b[i])
            else:
                A_eq.append(mod.A[i]), b_eq.append(mod.b[i])
        bounds = list(zip(np.where(np.isfinite(mod.lower), mod.lower, None),
                          np.where(np.isfinite(mod.upper), mod.upper, None)))
        r = linprog(-c2 if mod.sense == "max" else c2,
                    A_ub=np.array(A_ub) if A_ub else None, b_ub=np.array(b_ub) if b_ub else None,
                    A_eq=np.array(A_eq) if A_eq else None, b_eq=np.array(b_eq) if b_eq else None,
                    bounds=bounds, method="highs")
        if r.status != 0:
            return False
        return float(np.max(np.abs(np.asarray(r.x, float) - x))) <= 1e-7 * max(1.0, float(np.max(np.abs(x))))
    out = []
    for sign in (-1.0, 1.0):
        if not ok(sign * 1e-8):
            out.append(0.0)
            continue
        lo = 1e-8
        hi = lo
        while hi < span and ok(sign * hi * 10):
            hi *= 10
        if hi >= span:
            out.append(np.inf)
            continue
        lo, hi = hi, hi * 10
        for _ in range(80):
            mid = (lo + hi) / 2
            if ok(sign * mid):
                lo = mid
            else:
                hi = mid
        out.append(lo)
    return float(mod.c[j]) - out[0], float(mod.c[j]) + out[1]


def _reduced_costs(mod: Model, x: np.ndarray, shadow: pd.DataFrame) -> np.ndarray:
    """cⱼ − yᵀAⱼ: what one unit of a variable now left out would cost the objective."""
    if not len(shadow):
        return np.zeros(mod.n)
    y = shadow["shadow price"].to_numpy(float)
    red = mod.c - mod.A.T @ y
    red = np.where(np.abs(x) > 1e-9, 0.0, red)                 # a variable in use has no reduced cost
    return np.where(np.abs(red) < 1e-9, 0.0, red)


def _alternate_optima(mod: Model, x: np.ndarray, z: float, cap: int = 4) -> list:
    """Look for a second optimal vertex: a different solution with the same objective value."""
    found = []
    for j in range(mod.n):
        if len(found) >= cap:
            break
        for direction in (1.0, -1.0):
            A_ub, b_ub, A_eq, b_eq = [], [], [], []
            for i in range(mod.m):
                if mod.rel[i] == "<=":
                    A_ub.append(mod.A[i]), b_ub.append(mod.b[i])
                elif mod.rel[i] == ">=":
                    A_ub.append(-mod.A[i]), b_ub.append(-mod.b[i])
                else:
                    A_eq.append(mod.A[i]), b_eq.append(mod.b[i])
            A_eq.append(mod.c), b_eq.append(z)                 # hold the objective at its optimum
            e = np.zeros(mod.n)
            e[j] = -direction
            bounds = list(zip(np.where(np.isfinite(mod.lower), mod.lower, None),
                              np.where(np.isfinite(mod.upper), mod.upper, None)))
            r = linprog(e, A_ub=np.array(A_ub) if A_ub else None, b_ub=np.array(b_ub) if b_ub else None,
                        A_eq=np.array(A_eq), b_eq=np.array(b_eq), bounds=bounds, method="highs")
            if r.status == 0:
                xx = np.asarray(r.x, float)
                if np.max(np.abs(xx - x)) > 1e-6 and all(np.max(np.abs(xx - f)) > 1e-6 for f in found):
                    found.append(xx)
                    break
    return found


def _diagnostics(mod: Model, res, status: str) -> pd.DataFrame:
    """The special cases a student is asked to spot, each with what it means."""
    rows = [{"Check": "status", "Finding": status,
             "What it means": {"optimal": "A finite optimum exists and was found.",
                               "infeasible": "No point satisfies every constraint; one of them must be "
                                             "relaxed or a mistake found.",
                               "unbounded": "The objective improves without limit, so a constraint is "
                                            "missing from the model.",
                               }.get(status, "The solver did not finish.")}]
    if res is None:
        return pd.DataFrame(rows)
    x, z, shadow, varr, alts = res
    deg = []
    if len(shadow):
        deg = [r["Constraint"] for _, r in shadow.iterrows()
               if (r["binding"] and abs(r["shadow price"]) < 1e-9) or not r.get("unique", True)]
    rows.append({"Check": "multiple optima", "Finding": "yes" if alts else "no",
                 "What it means": ("More than one solution gives the same optimal Z, so the decision maker "
                                   "may choose among them on other grounds."
                                   if alts else "The optimal solution is unique.")})
    rows.append({"Check": "degeneracy", "Finding": "yes" if deg else "no",
                 "What it means": (f"More constraints pass through the optimal vertex than there are "
                                   f"variables ({', '.join(map(str, deg))}), so the shadow price is not "
                                   "unique: relaxing such a constraint by a unit need not be worth what "
                                   "tightening it by a unit costs. Read the two one-sided columns, not the "
                                   "single shadow price."
                                   if deg else "The optimal vertex is non-degenerate, so each shadow price "
                                               "is unique and holds in both directions.")})
    unused = [r["Constraint"] for _, r in shadow.iterrows() if not r["binding"]] if len(shadow) else []
    rows.append({"Check": "slack resources", "Finding": f"{len(unused)} of {mod.m}",
                 "What it means": ("Not binding, so there is spare capacity and its shadow price is zero: "
                                   + ", ".join(map(str, unused)) if unused else
                                   "Every constraint is binding at the optimum.")})
    zero = [nm for nm, v in zip(mod.names, x) if abs(v) < 1e-9]
    rows.append({"Check": "variables left out", "Finding": f"{len(zero)} of {mod.n}",
                 "What it means": ("These are not worth using at these prices: " + ", ".join(zero)
                                   + ". Their reduced cost says by how much the objective coefficient "
                                     "would have to improve before they entered."
                                   if zero else "Every variable is used.")})
    return pd.DataFrame(rows)


# =====================================================================  parametric programming
def parametric(mod: Model, target: str, index: int, lo: float, hi: float, steps: int = 60) -> pd.DataFrame:
    """Trace the optimum as one coefficient moves, so the breakpoints of the basis become visible.

    `target` is "rhs" for a right-hand side or "obj" for an objective coefficient.
    """
    out = []
    for v in np.linspace(lo, hi, int(steps)):
        if target == "rhs":
            b2 = mod.b.copy()
            b2[index] = v
            z = _z_of(mod, b=b2)
            m2 = model(mod.sense, mod.c, mod.A, mod.rel, b2, mod.names, mod.rows, mod.lower, mod.upper)
        else:
            c2 = mod.c.copy()
            c2[index] = v
            z = _z_of(mod, c=c2)
            m2 = model(mod.sense, c2, mod.A, mod.rel, mod.b, mod.names, mod.rows, mod.lower, mod.upper)
        row = {"value": float(v), "Z": z}
        if np.isfinite(z):
            s = solve(m2, sensitivity=False)
            for nm, xv in zip(mod.names, s.x):
                row[nm] = float(xv)
        out.append(row)
    d = pd.DataFrame(out)
    if "Z" in d and len(d) > 3:            # a kink in Z marks where the basis, and so the shadow price, changes
        v, zz = d["value"].to_numpy(float), d["Z"].to_numpy(float)
        slope = np.diff(zz) / np.diff(v)
        jump = np.abs(np.diff(slope))
        scale = max(1e-12, float(np.nanmax(np.abs(slope))))
        flag = np.zeros(len(d), bool)
        flag[1:-1] = jump > 1e-6 * scale
        d["breakpoint"] = flag
        d.attrs["slopes"] = slope
    return d


# =====================================================================  the graphical method
def graphical(mod: Model) -> dict:
    """Everything needed to draw a two-variable problem: the vertices of the feasible region, each
    constraint as a line, and the optimal iso-profit line."""
    if mod.n != 2:
        raise ValueError("The graphical method applies to exactly two decision variables.")
    A, b, rel = mod.A, mod.b, mod.rel
    rows = [(A[i, 0], A[i, 1], b[i], rel[i], mod.rows[i]) for i in range(mod.m)]
    for j, (lo, up) in enumerate(zip(mod.lower, mod.upper)):
        e = [0.0, 0.0]
        e[j] = 1.0
        rows.append((e[0], e[1], max(lo, 0.0), ">=", f"{mod.names[j]} ≥ {_num(max(lo, 0.0))}"))
        if np.isfinite(up):
            rows.append((e[0], e[1], up, "<=", f"{mod.names[j]} ≤ {_num(up)}"))
    pts = []
    for (a1, a2, r1, _, n1), (c1, c2, r2, _, n2) in itertools.combinations(rows, 2):
        M = np.array([[a1, a2], [c1, c2]])
        if abs(np.linalg.det(M)) < 1e-12:
            continue
        p = np.linalg.solve(M, np.array([r1, r2]))
        if _feasible(p, rows):
            pts.append({"x": float(p[0]), "y": float(p[1]), "from": f"{n1} ∩ {n2}"})
    uniq = []
    for p in pts:
        if all(abs(p["x"] - q["x"]) > 1e-7 or abs(p["y"] - q["y"]) > 1e-7 for q in uniq):
            uniq.append(p)
    v = pd.DataFrame(uniq)
    if len(v):
        v["Z"] = mod.c[0] * v["x"] + mod.c[1] * v["y"]
        v = v.sort_values("Z", ascending=(mod.sense == "min")).reset_index(drop=True)
        cen = v[["x", "y"]].mean().to_numpy()
        ang = np.arctan2(v["y"] - cen[1], v["x"] - cen[0])
        hull = v.iloc[np.argsort(ang.to_numpy())].reset_index(drop=True)
    else:
        hull = v
    best = v.iloc[0] if len(v) else None
    lines = []
    span = max(1.0, float(np.nanmax(np.abs(v[["x", "y"]].to_numpy()))) * 1.35) if len(v) else 10.0
    for a1, a2, rr, rl, nm in rows:
        if abs(a1) < 1e-12 and abs(a2) < 1e-12:
            continue
        if abs(a2) < 1e-12:
            lines.append({"name": nm, "x": [rr / a1, rr / a1], "y": [0.0, span], "relation": rl})
        elif abs(a1) < 1e-12:
            lines.append({"name": nm, "x": [0.0, span], "y": [rr / a2, rr / a2], "relation": rl})
        else:
            lines.append({"name": nm, "x": [0.0, span],
                          "y": [rr / a2, (rr - a1 * span) / a2], "relation": rl})
    return {"vertices": v, "hull": hull, "lines": lines, "optimum": best, "span": span,
            "iso": None if best is None else
            {"z": float(best["Z"]),
             "x": [0.0, span] if abs(mod.c[1]) > 1e-12 else [best["Z"] / mod.c[0]] * 2,
             "y": ([float(best["Z"]) / mod.c[1], float(best["Z"] - mod.c[0] * span) / mod.c[1]]
                   if abs(mod.c[1]) > 1e-12 else [0.0, span])}}


def _feasible(p: np.ndarray, rows: list, tol: float = 1e-7) -> bool:
    for a1, a2, rr, rl, _ in rows:
        v = a1 * p[0] + a2 * p[1]
        if rl == "<=" and v > rr + tol:
            return False
        if rl == ">=" and v < rr - tol:
            return False
        if rl == "=" and abs(v - rr) > tol:
            return False
    return True
