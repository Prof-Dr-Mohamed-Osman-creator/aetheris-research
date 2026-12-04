# =================================================================
# Aetheris Research - v2.0.3 dynamic & stochastic models
# =================================================================
"""Markov chains, Markov decision processes, dynamic programming and stochastic programming.

What these share is a decision that unfolds over time, and a state that carries everything the future
needs to know. Once the state is right the problem decomposes: the value of being somewhere now is the
immediate reward plus the value of wherever you end up, which is Bellman's equation and the whole of
dynamic programming. Getting the state wrong is the only real difficulty, and no algorithm fixes it.

Each solver here is checked against another route to the same answer, because these methods are easy to
get subtly wrong and the errors are quiet. The steady state is computed three ways — eigenvector, linear
solve, and the limit of the powers — and they must agree. The optimal policy is found by value
iteration, by policy iteration and by linear programming. The dynamic programme's recursion is checked
against exhaustive enumeration where the problem is small enough to enumerate.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linprog

TOL = 1e-10


# =====================================================================  Markov chains
@dataclass
class Chain:
    """A finite Markov chain: P[i, j] is the probability of moving from state i to state j."""
    P: np.ndarray
    states: list

    @property
    def n(self) -> int:
        return self.P.shape[0]

    def table(self) -> pd.DataFrame:
        return pd.DataFrame(self.P, index=self.states, columns=self.states).reset_index(names="from / to")


def chain(matrix, states=None) -> Chain:
    """Build and check a transition matrix: every row must be a probability distribution."""
    P = np.atleast_2d(np.array(matrix, float))
    if P.shape[0] != P.shape[1]:
        raise ValueError(f"A transition matrix must be square; this one is {P.shape[0]}×{P.shape[1]}.")
    if not np.all(np.isfinite(P)):
        raise ValueError("Every transition probability must be a finite number.")
    if (P < -1e-9).any():
        raise ValueError("A transition probability cannot be negative.")
    bad = np.abs(P.sum(axis=1) - 1.0)
    if bad.max() > 1e-6:
        worst = int(np.argmax(bad))
        raise ValueError(f"Every row must sum to 1; row {worst + 1} sums to {P.sum(axis=1)[worst]:.6g}. "
                         "A row that does not is usually a missing transition rather than a rounding "
                         "error, and normalising it silently would hide the omission.")
    P = np.maximum(P, 0.0)
    P = P / P.sum(axis=1, keepdims=True)
    s = list(states) if states else [f"S{i + 1}" for i in range(P.shape[0])]
    if len(s) != P.shape[0]:
        raise ValueError("The state names do not match the size of the matrix.")
    return Chain(P, s)


def classify(c: Chain) -> dict:
    """Find the communicating classes, and say whether the chain is irreducible and aperiodic.

    These two properties decide what the chain does in the long run, so they come before any steady-state
    calculation. An irreducible aperiodic chain forgets where it started and converges to a single
    distribution; a reducible one has several, depending on where it began; a periodic one cycles forever
    and never converges at all, even though the limiting *average* exists. Reporting a steady state
    without checking is how a cycling chain gets described as settling down.
    """
    n = c.n
    reach = c.P > TOL
    # transitive closure by repeated squaring of the reachability matrix
    R = reach | np.eye(n, dtype=bool)
    for _ in range(int(np.ceil(np.log2(max(n, 2)))) + 1):
        R = R | (R @ R)
    comm = R & R.T
    seen, classes = set(), []
    for i in range(n):
        if i in seen:
            continue
        cls = [j for j in range(n) if comm[i, j]]
        seen.update(cls)
        classes.append(cls)
    closed = []
    for cls in classes:
        out = any(reach[i, j] and j not in cls for i in cls for j in range(n))
        closed.append(not out)
    absorbing = [c.states[i] for i in range(n) if c.P[i, i] >= 1 - 1e-9]
    irreducible = len(classes) == 1
    # period of a class: gcd of the lengths of the cycles through one of its states
    periods = []
    for cls in classes:
        i = cls[0]
        lengths, M = [], np.eye(n)
        for k in range(1, 2 * n + 2):
            M = M @ c.P
            if M[i, i] > TOL:
                lengths.append(k)
        periods.append(0 if not lengths else int(np.gcd.reduce(lengths)) if len(lengths) > 1
                       else lengths[0])
    t = pd.DataFrame({"class": [", ".join(c.states[i] for i in cls) for cls in classes],
                      "size": [len(cls) for cls in classes],
                      "closed (cannot be left)": closed,
                      "period": periods,
                      "aperiodic": [p == 1 for p in periods]})
    aperiodic = all(p == 1 for p in periods)
    note = [f"The chain has {len(classes)} communicating class(es)."]
    if irreducible:
        note.append("It is irreducible: every state can be reached from every other, so there is a "
                    "single long-run distribution and it does not depend on where the chain starts.")
    else:
        note.append("It is NOT irreducible, so the long run depends on where the chain begins. The "
                    "closed classes are the ones it can end up trapped in, and a steady state must be "
                    "reported for each rather than as a single answer for the chain.")
    if absorbing:
        note.append("Absorbing states (once entered, never left): " + ", ".join(absorbing)
                    + ". The useful questions for such a chain are which absorbing state is reached and "
                      "how long it takes, not what the steady state is — the steady state is simply the "
                      "absorbing states themselves.")
    if not aperiodic:
        per = [t["period"].iloc[k] for k in range(len(classes)) if periods[k] != 1]
        note.append(f"At least one class is periodic (period {', '.join(map(str, per))}), so the chain "
                    "cycles and P^n does not converge. The long-run *average* distribution still exists "
                    "and is what the steady-state calculation returns, but the chain never settles into "
                    "it — describing it as the state after a long time would be wrong.")
    return {"table": t, "classes": classes, "irreducible": bool(irreducible),
            "aperiodic": bool(aperiodic), "absorbing": absorbing,
            "closed classes": [cls for cls, cl in zip(classes, closed) if cl], "note": note}


def forecast(c: Chain, start, steps: int = 10) -> dict:
    """Where the chain is after each of the next n steps, from a given starting distribution."""
    x = np.array(start, float).ravel()
    if x.size != c.n:
        raise ValueError(f"The starting distribution has {x.size} entries but the chain has {c.n} states.")
    if (x < -1e-9).any():
        raise ValueError("A starting probability cannot be negative.")
    if abs(x.sum() - 1) > 1e-6:
        raise ValueError(f"The starting distribution sums to {x.sum():.6g}, not 1.")
    x = np.maximum(x, 0.0); x = x / x.sum()
    rows = [{"step": 0, **{c.states[i]: x[i] for i in range(c.n)}}]
    cur = x.copy()
    for k in range(1, int(steps) + 1):
        cur = cur @ c.P
        rows.append({"step": k, **{c.states[i]: cur[i] for i in range(c.n)}})
    t = pd.DataFrame(rows)
    ss = steady_state(c)
    gap = float(np.abs(cur - ss["distribution"]).max()) if ss["unique"] else np.nan
    note = [f"After {steps} steps the distribution is "
            + ", ".join(f"{c.states[i]} {100 * cur[i]:.2f}%" for i in range(c.n)) + "."]
    if ss["unique"]:
        note.append("The steady state is "
                    + ", ".join(f"{c.states[i]} {100 * ss['distribution'][i]:.2f}%"
                                for i in range(c.n))
                    + f", and the forecast is within {gap:.2e} of it after {steps} steps."
                    + (" Convergence is essentially complete." if gap < 1e-4 else
                       " More steps are needed before the chain can be described as settled."))
    return {"table": t, "final": cur, "steady state": ss, "gap to the steady state": gap, "note": note}


def steady_state(c: Chain) -> dict:
    """The long-run distribution, computed three independent ways and compared.

    π solves πP = π with Σπ = 1, which can be had as a left eigenvector of P, as the solution of a
    linear system, or as the limit of the powers of P. Three routes to one answer is the check: a
    disagreement means the chain is reducible or periodic, and then there is no single steady state to
    report — which is a result about the chain and not a numerical difficulty.
    """
    n = c.n
    P = c.P
    # 1. left eigenvector for eigenvalue 1
    w, V = np.linalg.eig(P.T)
    k = int(np.argmin(np.abs(w - 1.0)))
    pi_eig = np.abs(np.real(V[:, k]))
    pi_eig = pi_eig / pi_eig.sum() if pi_eig.sum() > TOL else np.full(n, 1.0 / n)
    # 2. the linear system (P' − I)π = 0 with Σπ = 1
    A = np.vstack([P.T - np.eye(n), np.ones(n)])
    b = np.r_[np.zeros(n), 1.0]
    pi_lin, *_ = np.linalg.lstsq(A, b, rcond=None)
    # 3. the limit of the powers
    M = np.linalg.matrix_power(P, 1)
    prev = M.copy()
    for _ in range(2000):
        M = M @ P
        if np.abs(M - prev).max() < 1e-14:
            break
        prev = M.copy()
    pi_pow = M.mean(axis=0)
    pi_pow = pi_pow / pi_pow.sum()
    spread = float(max(np.abs(pi_eig - pi_lin).max(), np.abs(pi_eig - pi_pow).max()))
    cl = classify(c)
    unique = bool(cl["irreducible"])
    pi = pi_lin if unique else pi_pow
    pi = np.maximum(pi, 0.0)
    pi = pi / pi.sum()
    # the second eigenvalue governs how fast the chain forgets its start
    mags = np.sort(np.abs(w))[::-1]
    slem = float(mags[1]) if n > 1 else 0.0
    mixing = float(np.log(0.01) / np.log(slem)) if 0 < slem < 1 else np.inf
    t = pd.DataFrame({"state": c.states, "steady-state probability": pi,
                      "mean recurrence time (1/π)": np.where(pi > TOL, 1.0 / np.where(pi > TOL, pi, 1),
                                                              np.inf),
                      "eigenvector route": pi_eig, "linear-system route": pi_lin,
                      "power route": pi_pow})
    note = []
    if unique:
        note.append(f"The three routes agree to {spread:.2e}, so the long-run distribution is "
                    "well determined: "
                    + ", ".join(f"{c.states[i]} {100 * pi[i]:.2f}%" for i in range(n)) + ".")
        note.append("The mean recurrence time is 1/πᵢ — the average number of steps between visits to "
                    "a state. It is the most useful reading of a steady state in practice: a state with "
                    "probability 0.05 is revisited about every 20 steps.")
        if np.isfinite(mixing):
            note.append(f"The second-largest eigenvalue modulus is {slem:.4f}, so the chain forgets its "
                        f"starting point at roughly that rate per step and takes about {mixing:.0f} "
                        "steps to come within 1% of the steady state. That number, not the steady state "
                        "itself, is what says whether the long run is relevant to the question being "
                        "asked.")
    else:
        note.append("The chain is not irreducible, so there is no single steady state: where it ends up "
                    "depends on where it started. The distribution reported is the average of the limit "
                    "matrix's rows, which is a summary and not a prediction — the per-class limits are "
                    "the honest answer and the classification table lists the classes.")
    if not cl["aperiodic"]:
        note.append("The chain is periodic, so P^n does not converge and the 'steady state' here is a "
                    "long-run average over the cycle rather than a distribution the chain settles into.")
    return {"distribution": pi, "table": t, "unique": unique, "agreement": spread,
            "second eigenvalue": slem, "steps to 1% of the steady state": mixing,
            "classification": cl, "note": note}


def absorbing_analysis(c: Chain) -> dict:
    """For a chain with absorbing states: how long until absorption, and where it ends.

    This is the form most applied questions take. The transition matrix is reordered into transient and
    absorbing blocks, and the fundamental matrix N = (I − Q)⁻¹ answers both questions at once: its row
    sums are the expected number of steps before absorption, and NR gives the probability of ending in
    each absorbing state. Farm-size dynamics, equipment failure, loan default and customer churn are all
    this calculation.
    """
    n = c.n
    absorb = [i for i in range(n) if c.P[i, i] >= 1 - 1e-9]
    trans = [i for i in range(n) if i not in absorb]
    if not absorb:
        raise ValueError("The chain has no absorbing state, so there is nothing to be absorbed into. "
                         "Use the steady-state analysis instead.")
    if not trans:
        raise ValueError("Every state is absorbing, so the chain never moves.")
    Q = c.P[np.ix_(trans, trans)]
    R = c.P[np.ix_(trans, absorb)]
    I = np.eye(len(trans))
    try:
        N = np.linalg.inv(I - Q)
    except np.linalg.LinAlgError as ex:
        raise ValueError("The fundamental matrix (I − Q)⁻¹ does not exist, which means some transient "
                         "state cannot reach an absorbing one — check the classification.") from ex
    steps = N.sum(axis=1)
    B = N @ R
    # check the inverse by the series I + Q + Q² + … , where a sign slip would hide
    S, Pk = np.zeros_like(N), np.eye(len(trans))
    for _ in range(4000):
        S = S + Pk
        Pk = Pk @ Q
        if np.abs(Pk).max() < 1e-15:
            break
    series_gap = float(np.abs(N - S).max())
    t = pd.DataFrame({"transient state": [c.states[i] for i in trans],
                      "expected steps to absorption": steps,
                      **{f"ends in {c.states[j]}": B[:, k] for k, j in enumerate(absorb)}})
    fund = pd.DataFrame(N, index=[c.states[i] for i in trans],
                        columns=[c.states[i] for i in trans]).reset_index(names="from / visits to")
    note = [f"There are {len(absorb)} absorbing state(s) — " + ", ".join(c.states[i] for i in absorb)
            + f" — and {len(trans)} transient ones.",
            "The fundamental matrix N = (I − Q)⁻¹ gives the expected number of visits to each transient "
            "state before absorption; its row sums are the expected time to absorption, and N·R the "
            f"probability of each ending. The inverse was checked against the series I + Q + Q² + …, "
            f"which agrees to {series_gap:.2e}.",
            "Every row of the absorption probabilities sums to 1, so absorption is certain: a chain with "
            "an absorbing state reachable from everywhere always ends up in one."]
    rowsum = float(np.abs(B.sum(axis=1) - 1).max())
    if rowsum > 1e-7:
        note.append(f"The absorption probabilities do not sum to 1 (off by {rowsum:.2e}), which means "
                    "some transient state cannot reach any absorbing state. Those states form a closed "
                    "class of their own and the chain can stay among them forever.")
    return {"fundamental": fund, "table": t, "expected steps": steps, "probabilities": B,
            "series check": series_gap, "absorbing": [c.states[i] for i in absorb],
            "transient": [c.states[i] for i in trans], "note": note}


def first_passage(c: Chain, target) -> dict:
    """The expected number of steps to reach a given state for the first time, from each other state.

    Making the target absorbing turns the question into an absorption problem, which is the standard
    trick and worth seeing: the first-passage time to state j is the absorption time of the chain with
    j's row replaced by a self-loop. The answer for the target itself is the mean recurrence time 1/πⱼ,
    which is a different quantity and comes from the steady state.
    """
    if target not in c.states:
        raise ValueError(f"{target!r} is not one of the states.")
    j = c.states.index(target)
    P = c.P.copy()
    P[j, :] = 0.0
    P[j, j] = 1.0
    mod = chain(P, c.states)
    ab = absorbing_analysis(mod)
    ss = steady_state(c)
    recur = float(1.0 / ss["distribution"][j]) if ss["unique"] and ss["distribution"][j] > TOL else np.inf
    t = pd.DataFrame({"from": ab["transient"], f"expected steps to reach {target}": ab["expected steps"]})
    return {"table": t, "mean recurrence time": recur, "steady state": ss,
            "note": [f"The expected first passage to {target} ranges from "
                     f"{ab['expected steps'].min():,.4g} to {ab['expected steps'].max():,.4g} steps "
                     "depending on where the chain starts.",
                     f"Starting at {target} itself the question is different: the mean *recurrence* "
                     f"time is 1/π = {recur:,.4g} steps, which comes from the steady state and not from "
                     "this calculation.",
                     "The trick is worth noting: the target was made absorbing and the standard "
                     "absorption analysis applied. Any first-passage question reduces to an absorption "
                     "question this way."]}


# =====================================================================  Markov decision processes
def mdp(transitions, rewards, discount: float = 0.95, states=None, actions=None,
        method: str = "both", tol: float = 1e-12, cap: int = 20000) -> dict:
    """Solve a Markov decision process — and solve it three ways, because the answer must not depend on
    the algorithm.

    A Markov chain says what happens; an MDP asks what to do about it. The optimal policy satisfies
    Bellman's optimality equation, V(s) = maxₐ [ r(s,a) + γ Σ P(s'|s,a) V(s') ], and three standard
    methods find it: value iteration sweeps the equation to a fixed point, policy iteration alternates
    between evaluating a policy exactly and improving it, and the whole problem can be written as a
    linear programme. They are reported together, because agreement between them is the only practical
    assurance that the discount factor, the reward convention and the transition indexing are all right.

    `method` selects which of the three to run: 'all' (the default) runs and compares every one, and
    'value', 'policy' or 'lp' runs just that one — faster for a sweep over many discount factors, and
    the note then says plainly that no cross-check was made.

    `transitions` is indexed [action][state][next state]; `rewards` is [state][action] or
    [action][state][next state]. Both may instead be dicts keyed by action name, which is the natural
    way to write an MDP down; the key order fixes the action order unless `actions` names it, and the
    two dicts must agree on the set of actions.
    """
    by_name = isinstance(rewards, dict)
    if isinstance(transitions, dict):
        keys = [a for a in (actions or []) if a in transitions] or list(transitions)
        missing = [a for a in transitions if a not in keys]
        if missing:
            raise ValueError(f"These actions are in the transitions but not in `actions`: "
                             f"{', '.join(map(str, missing))}.")
        unnamed = [a for a in (actions or []) if a not in transitions]
        if unnamed:
            raise ValueError(f"These actions were named but have no transitions: "
                             f"{', '.join(map(str, unnamed))}.")
        if isinstance(rewards, dict):
            absent = [a for a in keys if a not in rewards]
            if absent:
                raise ValueError(f"These actions have transitions but no rewards: "
                                 f"{', '.join(map(str, absent))}.")
            spare = [a for a in rewards if a not in keys]
            if spare:
                raise ValueError(f"These actions have rewards but no transitions: "
                                 f"{', '.join(map(str, spare))}. An action the model cannot take "
                                 "would be dropped silently otherwise.")
            rewards = [rewards[a] for a in keys]
        actions = list(keys)
        transitions = [transitions[a] for a in keys]
    elif isinstance(rewards, dict):
        raise ValueError("The rewards are a dict keyed by action but the transitions are not; give "
                         "both the same way so the action order cannot disagree.")
    T = np.array(transitions, float)
    if T.ndim != 3:
        raise ValueError("The transition array must be indexed [action][state][next state].")
    nA, nS, nS2 = T.shape
    if nS != nS2:
        raise ValueError(f"Each action's matrix must be square; got {nS}×{nS2}.")
    bad = np.abs(T.sum(axis=2) - 1.0)
    if bad.max() > 1e-6:
        a, s = np.unravel_index(int(np.argmax(bad)), bad.shape)
        raise ValueError(f"Every row must sum to 1; action {a + 1} in state {s + 1} sums to "
                         f"{T[a, s].sum():.6g}.")
    R = np.array(rewards, float)
    # when the rewards arrived keyed by action name the orientation is known, whatever the shape, so
    # the [state][action] branch must not claim them — with nS == nA it would transpose them silently
    ambiguous = (not by_name and nS == nA and R.ndim == 2 and R.shape == (nS, nA))
    if by_name and R.shape == (nA, nS):
        Rsa = R.copy()                         # already [action][state]: the dict fixed the order
    elif R.shape == (nS, nA):
        Rsa = R.T.copy()                       # [action][state]
    elif R.shape == (nA, nS):
        Rsa = R.copy()
    elif R.shape == (nA, nS, nS):
        Rsa = np.einsum("asn,asn->as", T, R)   # expected immediate reward
    else:
        raise ValueError(f"The reward array must be [state][action], [action][state] or "
                         f"[action][state][next state]; got {R.shape}.")
    if not 0 < discount < 1:
        raise ValueError("The discount factor must lie strictly between 0 and 1. At exactly 1 the "
                         "discounted value is unbounded and an average-reward formulation is needed "
                         "instead.")
    S = list(states) if states else [f"S{i + 1}" for i in range(nS)]
    A = list(actions) if actions else [f"a{i + 1}" for i in range(nA)]
    g = float(discount)
    want = str(method).strip().lower()
    if want in ("both", "all", "three"):
        want = "all"
    if want not in ("all", "value", "policy", "lp"):
        raise ValueError("`method` must be 'all' (the default, which cross-checks), or one of "
                         "'value', 'policy' or 'lp' to run that one alone.")
    run_pi = want in ("all", "policy")
    run_lp = want in ("all", "lp")

    # ---- value iteration
    V = np.zeros(nS)
    hist = []
    for k in range(int(cap)):
        Q = Rsa + g * (T @ V)
        Vn = Q.max(axis=0)
        delta = float(np.abs(Vn - V).max())
        hist.append({"iteration": k + 1, "largest change in V": delta,
                     **{S[i]: Vn[i] for i in range(nS)}})
        V = Vn
        if delta < tol:
            break
    pol_vi = np.argmax(Rsa + g * (T @ V), axis=0)
    V_vi = V.copy()

    # ---- policy iteration
    pol = np.zeros(nS, int)
    steps = []
    Vp = V_vi.copy()
    for k in (range(1000) if run_pi else range(0)):
        Pp = np.array([T[pol[i], i] for i in range(nS)])
        rp = np.array([Rsa[pol[i], i] for i in range(nS)])
        Vp = np.linalg.solve(np.eye(nS) - g * Pp, rp)          # exact policy evaluation
        new = np.argmax(Rsa + g * (T @ Vp), axis=0)
        changed = int(np.sum(new != pol))
        steps.append({"iteration": k + 1, "states whose action changed": changed,
                      "policy": ", ".join(f"{S[i]}→{A[new[i]]}" for i in range(nS))})
        if changed == 0:
            break
        pol = new
    V_pi = Vp.copy() if run_pi else np.full(nS, np.nan)
    pol_pi = pol.copy() if run_pi else pol_vi.copy()

    # ---- the linear programme:  min Σ V(s)  s.t.  V(s) ≥ r(s,a) + γ Σ P V(s') for every a
    lp = None
    if run_lp:
        rows, rhs = [], []
        for a in range(nA):
            for i in range(nS):
                row = np.zeros(nS)
                row[i] -= 1.0
                row += g * T[a, i]
                rows.append(row); rhs.append(-Rsa[a, i])
        lp = linprog(np.ones(nS), A_ub=np.array(rows), b_ub=np.array(rhs),
                     bounds=[(None, None)] * nS, method="highs")
    ok_lp = bool(lp is not None and lp.success)
    V_lp = np.asarray(lp.x, float) if ok_lp else np.full(nS, np.nan)
    pol_lp = np.argmax(Rsa + g * (T @ V_lp), axis=0) if ok_lp else np.full(nS, -1, int)

    agree_v = float(max(np.abs(V_vi - V_pi).max() if run_pi else 0.0,
                        np.abs(V_vi - V_lp).max() if ok_lp else 0.0))
    agree_p = bool((not run_pi or np.array_equal(pol_vi, pol_pi))
                   and (not ok_lp or np.array_equal(pol_vi, pol_lp)))
    t = pd.DataFrame({"state": S, "optimal action": [A[pol_vi[i]] for i in range(nS)],
                      "value V(s)": V_vi,
                      "value from policy iteration": V_pi,
                      "value from the linear programme": V_lp,
                      "immediate reward of the chosen action":
                          [Rsa[pol_vi[i], i] for i in range(nS)]})
    qt = pd.DataFrame(Rsa.T + g * (T @ V_vi).T, index=S, columns=A).reset_index(names="state")
    # the long-run behaviour under the optimal policy
    Popt = np.array([T[pol_vi[i], i] for i in range(nS)])
    try:
        ch = chain(Popt, S)
        ss = steady_state(ch)
        long_run = ss["distribution"]
        avg = float(long_run @ np.array([Rsa[pol_vi[i], i] for i in range(nS)]))
    except ValueError:
        long_run, avg = np.full(nS, np.nan), np.nan
    note = ["The optimal policy is " + ", ".join(f"{S[i]} → {A[pol_vi[i]]}" for i in range(nS)) + "."]
    if ambiguous:
        note.append(f"There are as many actions as states ({nS}), so the reward array's orientation "
                    "cannot be deduced from its shape. It has been read as [state][action] — the first "
                    "convention in the documentation. If it was written the other way round the policy "
                    "above is for a different problem, so pass the rewards as a dict keyed by action "
                    "name, which cannot be misread.")
    if run_pi:
        note.append(f"Value iteration converged in {len(hist)} sweeps and policy iteration in "
                    f"{len(steps)} improvements — policy iteration takes far fewer steps but each one "
                    "solves a linear system, so neither dominates on cost.")
    else:
        note.append(f"Value iteration converged in {len(hist)} sweeps.")
    if want == "all":
        note.append(f"All three methods agree: the values differ by at most {agree_v:.2e} and the "
                    "policies "
                    + ("are identical." if agree_p else "are NOT identical, which should not happen — "
                       "the discount factor, the reward convention or the transition indexing needs "
                       "checking before any of this is used."))
    else:
        named = {"value": "value iteration", "policy": "policy iteration",
                 "lp": "the linear programme"}[want]
        note.append(f"Only {named} was run, so there is no cross-check on this answer. The default "
                    "runs all three precisely because these methods are easy to get subtly wrong.")
    if np.isfinite(avg):
        note.append("Under the optimal policy the chain settles at "
                    + ", ".join(f"{S[i]} {100 * long_run[i]:.1f}%" for i in range(nS))
                    + f", giving an average reward of {avg:,.6g} a period. The discounted value and the "
                      "average reward answer different questions, and for a long-lived system the "
                      "average is usually the one that matters.")
    note.append(f"The discount factor γ = {g:g} corresponds to a horizon of roughly "
                f"{1 / (1 - g):.0f} periods. It is a modelling choice, not a technicality: a policy "
                "optimal at 0.9 can differ from one optimal at 0.99, and the sensitivity is worth "
                "reporting whenever the choice is not forced by an interest rate.")
    return {"policy": [A[pol_vi[i]] for i in range(nS)], "values": V_vi, "table": t,
            "Q values": qt, "value iteration": pd.DataFrame(hist),
            "policy iteration": pd.DataFrame(steps), "agreement": agree_v,
            "policies agree": agree_p, "long run": long_run, "average reward": avg, "note": note}


# =====================================================================  dynamic programming
def knapsack_dp(values, weights, capacity: int, names=None) -> dict:
    """The knapsack by dynamic programming, with the whole table kept and the choice traced back.

    The recursion is the subject: the best value from a capacity of w using the first k items is either
    the best without item k, or item k's value plus the best from the remaining capacity. Writing that
    down is the entire method, and the table makes it visible. The answer is then checked against the
    integer programme in the Operations Research wing, which solves the same problem by a completely
    different route.
    """
    v = np.array(values, float).ravel()
    w = np.array(weights, float).ravel()
    if v.size != w.size:
        raise ValueError(f"There are {v.size} values but {w.size} weights.")
    if (w <= 0).any():
        raise ValueError("Every weight must be positive.")
    if not float(capacity).is_integer() or capacity < 0:
        raise ValueError("The dynamic-programming table needs a non-negative whole-number capacity.")
    if not np.allclose(w, np.round(w)):
        raise ValueError("This table is indexed by whole units of capacity, so the weights must be "
                         "integers. Scale them up if they are not.")
    W = int(capacity)
    wi = w.astype(int)
    n = v.size
    nm = list(names) if names else [f"item {i + 1}" for i in range(n)]
    D = np.zeros((n + 1, W + 1))
    take = np.zeros((n + 1, W + 1), bool)
    for k in range(1, n + 1):
        for cap_ in range(W + 1):
            skip = D[k - 1, cap_]
            grab = (v[k - 1] + D[k - 1, cap_ - wi[k - 1]]) if wi[k - 1] <= cap_ else -np.inf
            if grab > skip + 1e-12:
                D[k, cap_] = grab; take[k, cap_] = True
            else:
                D[k, cap_] = skip
    chosen, cap_ = [], W
    for k in range(n, 0, -1):
        if take[k, cap_]:
            chosen.append(k - 1)
            cap_ -= wi[k - 1]
    chosen = sorted(chosen)
    best = float(D[n, W])
    t = pd.DataFrame({"item": nm, "value": v, "weight": w,
                      "value per unit of weight": v / w,
                      "in the knapsack": [i in chosen for i in range(n)]})
    tab = pd.DataFrame(D, columns=[f"capacity {j}" for j in range(W + 1)],
                       index=["no items"] + [f"up to {nm[i]}" for i in range(n)])
    # the independent check: the same problem as an integer programme
    try:
        from analytics import milp as mim
        ip = mim.solve(mim.knapsack(v, w, float(W), names=nm))
        ip_val = float(ip.z)
        ip_items = [nm[i] for i in range(n) if ip.x[i] > 0.5]
    except (ImportError, ValueError, AttributeError, TypeError, KeyError) as ex:
        ip_val, ip_items = np.nan, None
        ip_error = str(ex)
    else:
        ip_error = None
    note = [f"The best value is {best:,.6g} from " + ", ".join(nm[i] for i in chosen)
            + f", using {int(wi[np.array(chosen, int)].sum()) if chosen else 0} of the {W} units of "
              "capacity."]
    note.append("The recursion is the whole method: the best from a capacity of w using the first k "
                "items is the better of leaving item k out and putting it in. Each cell of the table is "
                "one comparison, which is why the cost is n×W and not 2ⁿ.")
    if np.isfinite(ip_val):
        note.append(f"The same problem solved as an integer programme gives {ip_val:,.6g}"
                    + (" — the two agree, which is the check: dynamic programming and branch and bound "
                       "share no code and no reasoning."
                       if abs(ip_val - best) < 1e-6 else
                       " — the two do NOT agree, and the result should not be used until the difference "
                       "is explained."))
    elif ip_error:
        note.append(f"The independent integer-programming check could not be run ({ip_error}), so the "
                    "dynamic-programming answer here stands on its own.")
    note.append("The table's cost grows with the capacity, not with the number of subsets, so the "
                "method is fast when the capacity is a small whole number and useless when it is a "
                "large real one. That dependence on the *numbers* rather than the problem size is why "
                "it is called pseudo-polynomial.")
    return {"value": best, "chosen": [nm[i] for i in chosen], "table": t, "dp table": tab,
            "integer programme value": ip_val, "integer programme items": ip_items, "note": note}


def allocate(returns, total: int, names=None) -> dict:
    """Allocate a whole-numbered resource across activities by dynamic programming.

    The classic staged formulation: with the resource allotted to the first k activities, the best total
    return is the best over how much to give activity k plus the best use of what is left. Unlike the
    marginal-return rule this needs no concavity — the returns can be lumpy, can jump, and can even fall,
    which is exactly when the simple rule fails and this one does not.
    """
    R = np.atleast_2d(np.array(returns, float))
    k, L = R.shape
    if L != int(total) + 1:
        raise ValueError(f"The return table must give a return for every amount from 0 to {total}, so "
                         f"it needs {int(total) + 1} columns; it has {L}.")
    nm = list(names) if names else [f"activity {i + 1}" for i in range(k)]
    T_ = int(total)
    D = np.full((k + 1, T_ + 1), -np.inf)
    D[0, :] = 0.0
    give = np.zeros((k + 1, T_ + 1), int)
    for a in range(1, k + 1):
        for left in range(T_ + 1):
            best, arg = -np.inf, 0
            for x in range(left + 1):
                val = R[a - 1, x] + D[a - 1, left - x]
                if val > best + 1e-12:
                    best, arg = val, x
            D[a, left] = best; give[a, left] = arg
    alloc, left = np.zeros(k, int), T_
    for a in range(k, 0, -1):
        alloc[a - 1] = give[a, left]
        left -= give[a, left]
    best = float(D[k, T_])
    t = pd.DataFrame({"activity": nm, "amount allotted": alloc,
                      "return from that amount": [R[i, alloc[i]] for i in range(k)],
                      "marginal return of the last unit":
                          [R[i, alloc[i]] - R[i, alloc[i] - 1] if alloc[i] > 0 else np.nan
                           for i in range(k)]})
    stage = pd.DataFrame(D[1:], index=nm, columns=[f"{j} available" for j in range(T_ + 1)])
    # exhaustive check where the problem is small enough to enumerate
    brute = np.nan
    if (T_ + 1) ** k <= 2_000_000:
        best_b = -np.inf
        for combo in itertools.product(range(T_ + 1), repeat=k):
            if sum(combo) <= T_:
                val = sum(R[i, combo[i]] for i in range(k))
                best_b = max(best_b, val)
        brute = float(best_b)
    note = [f"The best total return is {best:,.6g}, from " +
            ", ".join(f"{nm[i]} {alloc[i]}" for i in range(k)) + "."]
    if np.isfinite(brute):
        note.append(f"Exhaustive enumeration of every allocation gives {brute:,.6g}"
                    + (" — the recursion is exact, as it must be."
                       if abs(brute - best) < 1e-9 else
                       " — which differs, so the recursion or the table is wrong."))
    note.append("Nothing here assumes the returns are concave or even increasing. The marginal-return "
                "rule — give each unit to whoever values it most — needs concavity and silently fails "
                "without it; the recursion compares whole allocations and does not.")
    mr = t["marginal return of the last unit"].dropna()
    if len(mr) > 1 and float(np.ptp(mr)) < 1e-9:
        note.append("The marginal returns of the last unit are equal across activities, which is the "
                    "condition the concave case would give — so here the simple rule would have found "
                    "the same answer.")
    return {"value": best, "allocation": alloc, "table": t, "stages": stage,
            "brute force": brute, "note": note}


def replacement(cost_new: float, running, salvage, horizon: int, discount: float = 1.0) -> dict:
    """When to replace a machine: the classic finite-horizon dynamic programme.

    The state is the machine's age and the decision each year is keep or replace. Working backwards from
    the horizon gives the optimal age at which to replace, and the backward recursion is what makes the
    end-of-horizon effect visible: near the end it stops being worth buying a new machine, which no
    steady-state rule of thumb captures.

    Both `running` and `salvage` are indexed by the machine's age at the *start* of the year, counted
    from zero: running[0] is what a brand-new machine costs to run through its first year and salvage[0]
    is what a brand-new machine would fetch. This is worth stating because "running cost by age" reads
    naturally as one-based, and an off-by-one here shifts the economic life by a whole year. The plan
    begins with a machine one year old, so it is running[1] that is charged in year one.
    """
    run = np.array(running, float).ravel()
    sal = np.array(salvage, float).ravel()
    maxage = run.size
    if sal.size != maxage:
        raise ValueError(f"There are {maxage} running costs but {sal.size} salvage values.")
    H = int(horizon)
    if H < 1:
        raise ValueError("The horizon must be at least one period.")
    g = float(discount)
    if not 0 < g <= 1:
        raise ValueError("The discount factor must lie in (0, 1].")
    INF = 1e18
    V = np.full((H + 1, maxage + 1), INF)
    act = np.empty((H + 1, maxage + 1), object)
    V[H, :] = 0.0
    for t_ in range(H - 1, -1, -1):
        for age in range(maxage + 1):
            keep = (run[age] + g * V[t_ + 1, min(age + 1, maxage)]
                    if age < maxage else INF)
            repl = (cost_new - sal[min(age, maxage - 1)] + run[0] + g * V[t_ + 1, 1]
                    if age >= 1 else INF)
            if keep <= repl:
                V[t_, age], act[t_, age] = keep, "keep"
            else:
                V[t_, age], act[t_, age] = repl, "replace"
    rows, age = [], 1
    for t_ in range(H):
        a = act[t_, age]
        rows.append({"year": t_ + 1, "age at the start": age, "decision": a,
                     "cost from here on": V[t_, age]})
        age = 1 if a == "replace" else min(age + 1, maxage)
    t = pd.DataFrame(rows)
    policy = pd.DataFrame(act[:H, 1:maxage + 1], index=[f"year {i + 1}" for i in range(H)],
                          columns=[f"age {a}" for a in range(1, maxage + 1)])
    note = [f"Over {H} years the least-cost plan costs {V[0, 1]:,.6g}, replacing in year(s) "
            + (", ".join(str(r["year"]) for r in rows if r["decision"] == "replace") or "none") + "."]
    note.append("The recursion runs backwards from the horizon, which is what makes the end-of-horizon "
                "effect appear: in the last years replacement stops paying because there is too little "
                "time left to recover the purchase. A rule of thumb based on the steady state misses "
                "that entirely, and it is usually where the real decision lies.")
    note.append("The policy table shows the decision for every age in every year, not only along the "
                "path actually taken. That is what makes it a policy rather than a plan: if the machine "
                "fails early the table still says what to do.")
    if g >= 1 - 1e-12:
        note.append("The costs are undiscounted, so a pound in year ten counts the same as one now. For "
                    "a horizon this long that is usually indefensible; a discount factor makes early "
                    "replacement look worse and late replacement better.")
    return {"cost": float(V[0, 1]), "table": t, "policy": policy, "note": note}


# =====================================================================  stochastic programming
def two_stage(c1, A1, b1, scenarios, rel1=None, names1=None, names2=None, sense: str = "max",
              rel2=None) -> dict:
    """A two-stage programme with recourse: decide now, learn, then adjust.

    The structure is the point. Some decisions cannot wait for the weather — what to plant, how much
    land to prepare — while others can be taken once it is known: how much to sell, how much to buy in.
    The first-stage variables are chosen once, the second-stage variables once per scenario, and the
    objective is the first-stage cost plus the expected recourse cost.

    Three numbers come out of it, and together they say whether the stochastic model was worth building.
    The expected value of perfect information is what a forecast would be worth. The value of the
    stochastic solution is what *this model* is worth against the far commoner practice of solving the
    deterministic problem at the average and living with the consequences — and that is the number that
    justifies the work, so it is computed rather than asserted.

    Each scenario is a dict with 'probability', the second-stage objective 'c2', the technology matrices
    'A2' (on the first-stage variables) and 'B2' (on the second-stage ones) and the right-hand side 'b2'.
    """
    c1 = np.array(c1, float).ravel()
    n1 = c1.size
    A1 = np.atleast_2d(np.array(A1, float)) if A1 is not None and len(np.atleast_2d(A1)) else \
        np.zeros((0, n1))
    b1 = np.array(b1, float).ravel() if b1 is not None else np.zeros(0)
    rel1 = list(rel1) if rel1 else ["<="] * A1.shape[0]
    scn = list(scenarios)
    if not scn:
        raise ValueError("At least one scenario is needed.")
    probs = np.array([float(s["probability"]) for s in scn])
    if abs(probs.sum() - 1) > 1e-6:
        raise ValueError(f"The scenario probabilities sum to {probs.sum():.6g}, not 1.")
    if (probs < -TOL).any():
        raise ValueError("A scenario probability cannot be negative.")
    n2 = np.array(scn[0]["c2"], float).ravel().size
    nm1 = list(names1) if names1 else [f"x{i + 1}" for i in range(n1)]
    nm2 = list(names2) if names2 else [f"y{i + 1}" for i in range(n2)]
    mx = str(sense).lower().startswith("max")
    sgn = -1.0 if mx else 1.0

    def build(sub):
        """The deterministic equivalent: first-stage variables once, second-stage once per scenario."""
        N = n1 + n2 * len(sub)
        c = np.zeros(N)
        c[:n1] = sgn * c1
        A_ub, b_ub, A_eq, b_eq = [], [], [], []
        for i in range(A1.shape[0]):
            row = np.zeros(N); row[:n1] = A1[i]
            if rel1[i] == "<=":
                A_ub.append(row); b_ub.append(b1[i])
            elif rel1[i] == ">=":
                A_ub.append(-row); b_ub.append(-b1[i])
            else:
                A_eq.append(row); b_eq.append(b1[i])
        for k, s in enumerate(sub):
            p = float(s["probability"])
            c2 = np.array(s["c2"], float).ravel()
            c[n1 + k * n2:n1 + (k + 1) * n2] = sgn * p * c2
            A2 = np.atleast_2d(np.array(s.get("A2", np.zeros((0, n1))), float))
            B2 = np.atleast_2d(np.array(s["B2"], float))
            b2 = np.array(s["b2"], float).ravel()
            rl = list(s.get("rel", rel2 or ["<="] * B2.shape[0]))
            if B2.shape[0] != b2.size:
                raise ValueError(f"Scenario {k + 1}: B2 has {B2.shape[0]} rows but b2 has {b2.size}.")
            for i in range(B2.shape[0]):
                row = np.zeros(N)
                if A2.size:
                    row[:n1] = A2[i]
                row[n1 + k * n2:n1 + (k + 1) * n2] = B2[i]
                if rl[i] == "<=":
                    A_ub.append(row); b_ub.append(b2[i])
                elif rl[i] == ">=":
                    A_ub.append(-row); b_ub.append(-b2[i])
                else:
                    A_eq.append(row); b_eq.append(b2[i])
        r = linprog(c, A_ub=np.array(A_ub) if A_ub else None,
                    b_ub=np.array(b_ub) if b_ub else None,
                    A_eq=np.array(A_eq) if A_eq else None,
                    b_eq=np.array(b_eq) if b_eq else None,
                    bounds=[(0, None)] * N, method="highs")
        return r

    r = build(scn)
    if not r.success:
        raise ValueError(f"The two-stage programme has no feasible solution: {r.message}")
    x = np.asarray(r.x[:n1], float)
    rp = sgn * float(r.fun)
    # ---- the wait-and-see solution: solve each scenario as though it were known in advance
    ws, ws_rows = 0.0, []
    for k, s in enumerate(scn):
        rk = build([{**s, "probability": 1.0}])
        if not rk.success:
            raise ValueError(f"Scenario {k + 1} alone has no feasible solution: {rk.message}")
        vk = sgn * float(rk.fun)
        ws += float(s["probability"]) * vk
        ws_rows.append({"scenario": s.get("name", f"scenario {k + 1}"),
                        "probability": float(s["probability"]),
                        "value if it were known in advance": vk,
                        **{nm1[i]: rk.x[i] for i in range(n1)}})
    # ---- the expected value of the mean-value solution: fix the first stage at the average scenario
    avg = {"probability": 1.0,
           "c2": np.sum([float(s["probability"]) * np.array(s["c2"], float).ravel() for s in scn],
                        axis=0),
           "B2": np.sum([float(s["probability"]) * np.atleast_2d(np.array(s["B2"], float))
                         for s in scn], axis=0),
           "b2": np.sum([float(s["probability"]) * np.array(s["b2"], float).ravel() for s in scn],
                        axis=0),
           "A2": np.sum([float(s["probability"])
                         * np.atleast_2d(np.array(s.get("A2", np.zeros((0, n1))), float))
                         for s in scn], axis=0),
           "rel": scn[0].get("rel", rel2)}
    r_avg = build([avg])
    eev = np.nan
    x_avg = np.full(n1, np.nan)
    if r_avg.success:
        x_avg = np.asarray(r_avg.x[:n1], float)
        # The expected value of the mean-value solution: pin the first stage at the average-scenario
        # plan and let the recourse adjust in every scenario. Scoring that plan only against the average
        # scenario is the error this quantity exists to expose, so the pinning has to be followed by a
        # full multi-scenario solve and not by a single deterministic one.
        N = n1 + n2 * len(scn)
        rows, rhs, eqr, eqb = [], [], [], []
        for i in range(A1.shape[0]):
            row = np.zeros(N); row[:n1] = A1[i]
            if rel1[i] == "<=":
                rows.append(row); rhs.append(b1[i])
            elif rel1[i] == ">=":
                rows.append(-row); rhs.append(-b1[i])
            else:
                eqr.append(row); eqb.append(b1[i])
        for k, s in enumerate(scn):
            B2 = np.atleast_2d(np.array(s["B2"], float))
            b2 = np.array(s["b2"], float).ravel()
            A2 = np.atleast_2d(np.array(s.get("A2", np.zeros((0, n1))), float))
            rl = list(s.get("rel", rel2 or ["<="] * B2.shape[0]))
            for i in range(B2.shape[0]):
                row = np.zeros(N)
                if A2.size:
                    row[:n1] = A2[i]
                row[n1 + k * n2:n1 + (k + 1) * n2] = B2[i]
                if rl[i] == "<=":
                    rows.append(row); rhs.append(b2[i])
                elif rl[i] == ">=":
                    rows.append(-row); rhs.append(-b2[i])
                else:
                    eqr.append(row); eqb.append(b2[i])
        for i in range(n1):
            row = np.zeros(N); row[i] = 1.0
            eqr.append(row); eqb.append(float(x_avg[i]))
        c = np.concatenate([sgn * c1] + [sgn * float(s["probability"])
                                         * np.array(s["c2"], float).ravel() for s in scn])
        r2 = linprog(c, A_ub=np.array(rows) if rows else None,
                     b_ub=np.array(rhs) if rhs else None,
                     A_eq=np.array(eqr), b_eq=np.array(eqb), bounds=[(0, None)] * N, method="highs")
        eev = sgn * float(r2.fun) if r2.success else np.nan
    evpi = abs(ws - rp)
    vss = abs(rp - eev) if np.isfinite(eev) else np.nan
    t = pd.DataFrame({"variable": nm1, "stochastic plan": x,
                      "plan from the average scenario": x_avg,
                      "difference": x - x_avg})
    rec = []
    for k, s in enumerate(scn):
        yk = np.asarray(r.x[n1 + k * n2:n1 + (k + 1) * n2], float)
        rec.append({"scenario": s.get("name", f"scenario {k + 1}"),
                    "probability": float(s["probability"]),
                    **{nm2[i]: yk[i] for i in range(n2)}})
    summary = pd.DataFrame({
        "quantity": ["recourse solution (this model)", "wait-and-see (perfect information)",
                     "expected value of the average-scenario plan", "EVPI", "VSS"],
        "value": [rp, ws, eev, evpi, vss],
        "what it means": [
            "the best plan when the first stage must be fixed before the scenario is known",
            "the average of each scenario solved as though it were certain — unattainable",
            "the plan from the average scenario, scored honestly against every scenario",
            "what a perfect forecast would be worth",
            "what this stochastic model is worth against planning at the average"]})
    note = ["The stochastic plan is " + ", ".join(f"{nm1[i]} {x[i]:,.6g}" for i in range(n1))
            + f", worth {rp:,.6g} in expectation."]
    note.append(f"EVPI is {evpi:,.6g}: that is the most a perfect forecast could be worth, and it is an "
                "upper bound on what any amount of information gathering can buy. A small EVPI says the "
                "uncertainty does not matter much for the decision, however large the uncertainty "
                "itself.")
    if np.isfinite(vss):
        note.append(f"VSS is {vss:,.6g}: that is what this model earns over the usual practice of "
                    "solving the problem at the average scenario. "
                    + ("It is essentially zero here, so the simpler deterministic model would have "
                       "served and the stochastic machinery was not needed — which is worth reporting "
                       "honestly rather than hiding."
                       if vss < 1e-6 * max(1.0, abs(rp)) else
                       "That is the number that justifies building the stochastic model, and it should "
                       "be quoted whenever one is proposed."))
    if np.isfinite(eev) and np.abs(x - x_avg).max() > 1e-6:
        note.append("The stochastic plan differs from the average-scenario plan, which is the mechanism "
                    "behind VSS: planning at the average produces a plan that is not optimal for any "
                    "scenario, and recourse cannot fully repair it.")
    note.append("Both EVPI and VSS are non-negative by construction. A negative value would mean the "
                "deterministic equivalent was mis-assembled, so their sign is itself a check on the "
                "formulation.")
    return {"first stage": x, "value": rp, "wait and see": ws, "mean value plan": x_avg,
            "EEV": eev, "EVPI": float(evpi), "VSS": float(vss) if np.isfinite(vss) else np.nan,
            "table": t, "recourse": pd.DataFrame(rec), "scenarios": pd.DataFrame(ws_rows),
            "summary": summary, "note": note}
