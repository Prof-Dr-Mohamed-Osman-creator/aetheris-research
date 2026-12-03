# ==========================================
# Aetheris Research - v2.0.1 decision analysis under uncertainty and risk
# ==========================================
"""Choosing without knowing: the criteria for ignorance, expected value and regret under risk, decision
trees, the value of information, utility, and the risk-efficiency family used in farm planning.

The distinction that organises the subject is between *uncertainty*, where the states have no
probabilities, and *risk*, where they do. The criteria in the first group are not better or worse than one
another — they encode different attitudes, and they disagree, which is the honest content of the subject.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import optimize, stats

TOL = 1e-12


# =====================================================================  the payoff table
@dataclass
class Payoff:
    matrix: pd.DataFrame                         # actions × states
    probabilities: np.ndarray = None
    maximise: bool = True
    regret: pd.DataFrame = None
    note: list = field(default_factory=list)

    @property
    def actions(self) -> list:
        return list(self.matrix.index)

    @property
    def states(self) -> list:
        return list(self.matrix.columns)


def payoff(matrix, actions=None, states=None, probabilities=None, maximise: bool = True) -> Payoff:
    """Build a payoff table: one row per action, one column per state of nature."""
    if isinstance(matrix, pd.DataFrame):
        m = matrix.copy()
        if actions is not None:
            m.index = list(actions)
        if states is not None:
            m.columns = list(states)
    else:
        a = np.atleast_2d(np.asarray(matrix, float))
        m = pd.DataFrame(a,
                         index=list(actions) if actions is not None
                         else [f"A{i + 1}" for i in range(a.shape[0])],
                         columns=list(states) if states is not None
                         else [f"S{j + 1}" for j in range(a.shape[1])])
    m = m.astype(float)
    pr = None
    if probabilities is not None:
        pr = np.asarray(probabilities, float).ravel()
        if len(pr) != m.shape[1]:
            raise ValueError(f"{len(pr)} probabilities for {m.shape[1]} states.")
        if abs(pr.sum() - 1) > 1e-6:
            raise ValueError(f"The probabilities sum to {pr.sum():g}, not 1.")
        if (pr < 0).any():
            raise ValueError("A probability cannot be negative.")
    best = m.max(axis=0) if maximise else m.min(axis=0)
    reg = (best - m) if maximise else (m - best)               # opportunity loss, always non-negative
    return Payoff(m, pr, maximise, reg)


def dominance(p: Payoff) -> dict:
    """Which actions can be discarded before any criterion is applied.

    An action dominated in every state is never chosen by any criterion that respects the ordering, so
    removing it simplifies the problem without affecting the answer. Reporting it also catches a common
    data-entry error.
    """
    m = p.matrix.to_numpy(float)
    k = m.shape[0]
    dom = {}
    for i in range(k):
        for j in range(k):
            if i == j:
                continue
            better = (m[j] >= m[i] - 1e-12) if p.maximise else (m[j] <= m[i] + 1e-12)
            strict = (m[j] > m[i] + 1e-12) if p.maximise else (m[j] < m[i] - 1e-12)
            if better.all() and strict.any():
                dom.setdefault(p.actions[i], []).append(p.actions[j])
    rows = [{"action": a, "dominated by": ", ".join(map(str, b)), "can be discarded": True}
            for a, b in dom.items()]
    for a in p.actions:
        if a not in dom:
            rows.append({"action": a, "dominated by": "—", "can be discarded": False})
    return {"table": pd.DataFrame(rows).set_index("action").loc[p.actions].reset_index(),
            "dominated": list(dom),
            "note": ([f"{', '.join(map(str, dom))} are dominated — some other action is at least as good "
                      "in every state and better in at least one — so no criterion that respects the "
                      "payoffs would ever choose them."]
                     if dom else ["No action is dominated, so every one of them is the best choice in at "
                                  "least one state and the criteria can genuinely disagree."])}


# =====================================================================  decision under uncertainty
def under_uncertainty(p: Payoff, alpha: float = 0.5) -> dict:
    """The classical criteria for when the states have no probabilities.

    They are not rival estimates of one right answer: each encodes an attitude, and their disagreement is
    the information. Maximin asks what is the worst that can happen; maximax what is the best; Hurwicz
    weighs the two by α; Laplace treats ignorance as equal probability; Savage minimises the regret you
    would feel on learning the truth.
    """
    m = p.matrix
    mx = p.maximise
    rows = []
    worst = m.min(axis=1) if mx else m.max(axis=1)
    best = m.max(axis=1) if mx else m.min(axis=1)
    rows.append({"criterion": "Wald (maximin)" if mx else "Wald (minimax)",
                 "value by action": worst,
                 "chooses": worst.idxmax() if mx else worst.idxmin(),
                 "attitude": "pessimistic: secure the best of the worst outcomes"})
    rows.append({"criterion": "maximax" if mx else "minimin",
                 "value by action": best,
                 "chooses": best.idxmax() if mx else best.idxmin(),
                 "attitude": "optimistic: aim for the best outcome available"})
    hur = alpha * best + (1 - alpha) * worst
    rows.append({"criterion": f"Hurwicz (α = {alpha:g})", "value by action": hur,
                 "chooses": hur.idxmax() if mx else hur.idxmin(),
                 "attitude": f"α = {alpha:g} weight on the best case, {1 - alpha:g} on the worst"})
    lap = m.mean(axis=1)
    rows.append({"criterion": "Laplace (equal probability)", "value by action": lap,
                 "chooses": lap.idxmax() if mx else lap.idxmin(),
                 "attitude": "treats having no information as every state being equally likely"})
    mreg = p.regret.max(axis=1)
    rows.append({"criterion": "Savage (minimax regret)", "value by action": mreg,
                 "chooses": mreg.idxmin(),
                 "attitude": "minimise the largest opportunity loss you could look back on"})
    t = pd.DataFrame({"criterion": [r["criterion"] for r in rows],
                      "chooses": [r["chooses"] for r in rows],
                      "attitude": [r["attitude"] for r in rows]})
    detail = pd.DataFrame({r["criterion"]: r["value by action"] for r in rows})
    picks = list(dict.fromkeys(t["chooses"]))
    note = [f"The five criteria choose {'the same action, ' + str(picks[0]) if len(picks) == 1 else ', '.join(map(str, picks))}."]
    if len(picks) > 1:
        note.append("They disagree because they encode different attitudes to not knowing, not different "
                    "estimates of the same thing. Which to use is a judgement about the decision maker, "
                    "and the honest report is the spread, not one number.")
    else:
        note.append("Agreement among criteria that embody opposite attitudes is a strong signal: the "
                    "choice does not depend on how pessimistic the decision maker is.")
    hur_curve = pd.DataFrame({"α": np.linspace(0, 1, 101)})
    for a in p.actions:
        hur_curve[a] = [aa * float(best[a]) + (1 - aa) * float(worst[a]) for aa in hur_curve["α"]]
    hur_curve["chooses"] = hur_curve[p.actions].idxmax(axis=1) if mx else \
        hur_curve[p.actions].idxmin(axis=1)
    return {"summary": t, "detail": detail, "regret": p.regret, "hurwicz curve": hur_curve,
            "switch points": _switches(hur_curve), "note": note}


def _switches(curve: pd.DataFrame) -> pd.DataFrame:
    """Where the Hurwicz criterion changes its mind as α moves from total pessimism to total optimism."""
    ch = curve["chooses"].to_numpy()
    out = []
    for i in range(1, len(ch)):
        if ch[i] != ch[i - 1]:
            out.append({"α": float(curve["α"].iloc[i]), "from": ch[i - 1], "to": ch[i]})
    return pd.DataFrame(out)


# =====================================================================  decision under risk
def under_risk(p: Payoff) -> dict:
    """Expected value, expected regret, and the value of knowing the state in advance.

    EVPI — the expected value of perfect information — is the most useful number in the table: it is the
    most any forecast, survey or trial could possibly be worth, so a consultant's fee above it can be
    declined without further analysis. It equals the expected regret of the best action, which is why the
    two columns always agree.
    """
    if p.probabilities is None:
        raise ValueError("Decision under risk needs a probability for each state.")
    m, pr = p.matrix, p.probabilities
    ev = m.to_numpy(float) @ pr
    ev = pd.Series(ev, index=p.actions)
    eol = pd.Series(p.regret.to_numpy(float) @ pr, index=p.actions)
    pick = ev.idxmax() if p.maximise else ev.idxmin()
    best_state = m.max(axis=0) if p.maximise else m.min(axis=0)
    ev_pi = float(best_state.to_numpy(float) @ pr)             # expected value with perfect information
    ev_best = float(ev[pick])
    evpi = ev_pi - ev_best if p.maximise else ev_best - ev_pi
    sd = pd.Series(np.sqrt(((m.to_numpy(float) - ev.to_numpy()[:, None]) ** 2) @ pr), index=p.actions)
    t = pd.DataFrame({"action": p.actions, "expected value": ev.to_numpy(),
                      "expected regret (EOL)": eol.to_numpy(), "std dev": sd.to_numpy(),
                      "worst": (m.min(axis=1) if p.maximise else m.max(axis=1)).to_numpy(),
                      "best": (m.max(axis=1) if p.maximise else m.min(axis=1)).to_numpy(),
                      "coefficient of variation": (sd / ev.abs().replace(0, np.nan)).to_numpy()})
    return {"table": t, "chooses": pick, "expected value": ev_best,
            "expected value with perfect information": ev_pi, "EVPI": float(evpi),
            "EOL of the chosen action": float(eol[pick]),
            "note": [f"On expected value the choice is {pick}, worth {ev_best:,.4f}.",
                     f"Knowing the state in advance every time would be worth {ev_pi:,.4f}, so perfect "
                     f"information is worth {evpi:,.4f} — EVPI. No forecast, survey or trial can be worth "
                     "more than that, which makes it the ceiling on what to pay for information.",
                     f"EVPI equals the expected regret of {pick} ({float(eol[pick]):,.4f}); they are the "
                     "same quantity computed two ways, which is a useful check."]}


def bayes_revision(prior, likelihood, indicators=None, states=None) -> dict:
    """Revise the probabilities of the states on an imperfect signal.

    `likelihood` is P(indicator | state), one row per state and one column per indicator. The posterior
    for each indicator is what the decision should be taken on once it is observed, and the marginal
    probability of each indicator weights them when the signal's value is computed in advance.
    """
    pri = np.asarray(prior, float).ravel()
    L = np.atleast_2d(np.asarray(likelihood, float))
    if L.shape[0] != len(pri):
        raise ValueError(f"The likelihood has {L.shape[0]} rows for {len(pri)} states.")
    if not np.allclose(L.sum(axis=1), 1, atol=1e-6):
        raise ValueError("Each row of the likelihood must sum to 1: it is P(indicator | state).")
    if abs(pri.sum() - 1) > 1e-6:
        raise ValueError(f"The prior sums to {pri.sum():g}, not 1.")
    st = list(states) if states is not None else [f"S{i + 1}" for i in range(len(pri))]
    ind = list(indicators) if indicators is not None else [f"I{j + 1}" for j in range(L.shape[1])]
    joint = pri[:, None] * L
    marg = joint.sum(axis=0)
    post = np.divide(joint, marg[None, :], out=np.zeros_like(joint), where=marg[None, :] > 0)
    return {"prior": pd.Series(pri, index=st, name="prior"),
            "likelihood": pd.DataFrame(L, index=st, columns=ind),
            "joint": pd.DataFrame(joint, index=st, columns=ind),
            "marginal": pd.Series(marg, index=ind, name="P(indicator)"),
            "posterior": pd.DataFrame(post, index=st, columns=ind),
            "note": ["Each column of the posterior is what to believe once that indicator is seen; the "
                     "marginal row is how often each is seen, and it is what weights them when the "
                     "signal is being valued before it arrives."]}


def information_value(p: Payoff, likelihood, indicators=None, cost: float = 0.0) -> dict:
    """EVSI: what an imperfect signal is worth, and how it compares with the ceiling set by EVPI.

    For each indicator the posterior is computed, the best action under it chosen, and its expected payoff
    taken; averaging those over how often each indicator occurs gives the expected value with the signal.
    The difference from acting on the prior alone is the signal's value. The efficiency EVSI/EVPI says how
    much of the attainable information the signal actually delivers.
    """
    if p.probabilities is None:
        raise ValueError("The value of information needs a prior probability for each state.")
    rev = bayes_revision(p.probabilities, likelihood, indicators, p.states)
    post, marg = rev["posterior"], rev["marginal"]
    m = p.matrix.to_numpy(float)
    rows = []
    ev_with = 0.0
    for j, ind in enumerate(post.columns):
        pj = post.iloc[:, j].to_numpy(float)
        ev_j = m @ pj
        pick = int(np.argmax(ev_j)) if p.maximise else int(np.argmin(ev_j))
        ev_with += float(marg.iloc[j]) * float(ev_j[pick])
        rows.append({"indicator": ind, "P(indicator)": float(marg.iloc[j]),
                     "best action": p.actions[pick], "expected payoff": float(ev_j[pick]),
                     **{f"posterior {s}": float(pj[i]) for i, s in enumerate(p.states)}})
    base = under_risk(p)
    evsi = ev_with - base["expected value"] if p.maximise else base["expected value"] - ev_with
    eff = evsi / base["EVPI"] if base["EVPI"] > TOL else np.nan
    return {"table": pd.DataFrame(rows), "revision": rev,
            "expected value with the signal": ev_with,
            "expected value without it": base["expected value"],
            "EVSI": float(evsi), "EVPI": base["EVPI"], "efficiency": float(eff),
            "cost": float(cost), "worth buying": bool(evsi > float(cost)),
            "net gain": float(evsi - float(cost)),
            "note": [f"The signal is worth {evsi:,.4f} — EVSI — against a ceiling of {base['EVPI']:,.4f} "
                     f"from perfect information, an efficiency of {100 * eff:.1f}%.",
                     (f"At a cost of {cost:,.4f} it is worth buying, for a net gain of "
                      f"{evsi - float(cost):,.4f}." if evsi > float(cost) else
                      f"At a cost of {cost:,.4f} it is not worth buying: the information would gain "
                      f"{evsi:,.4f}, which is less than it costs."),
                     "An imperfect signal is worth strictly less than perfect information, and often far "
                     "less — the efficiency figure is what tells you whether a better forecast is worth "
                     "pursuing or whether the decision is simply not very sensitive to the state."]}


# =====================================================================  decision trees
@dataclass
class Node:
    name: str
    kind: str                                    # "decision" | "chance" | "terminal"
    children: list = field(default_factory=list)
    probability: float = None                    # for a branch out of a chance node
    payoff: float = 0.0                          # earned on the branch leading here
    value: float = None
    chosen: str = None


def tree(spec: dict) -> Node:
    """Build a tree from nested dictionaries.

        {"name": "invest?", "kind": "decision", "children": [
            {"name": "build", "payoff": -100, "kind": "chance", "children": [
                {"name": "good", "probability": 0.6, "payoff": 300, "kind": "terminal"},
                {"name": "poor", "probability": 0.4, "payoff": 50,  "kind": "terminal"}]},
            {"name": "do nothing", "payoff": 0, "kind": "terminal"}]}
    """
    kind = str(spec.get("kind", "terminal")).lower()
    node = Node(str(spec.get("name", "?")), kind, [],
                None if spec.get("probability") is None else float(spec["probability"]),
                float(spec.get("payoff", 0.0)))
    for ch in spec.get("children", []) or []:
        node.children.append(tree(ch))
    if node.children and kind == "terminal":
        node.kind = "chance" if node.children[0].probability is not None else "decision"
    if node.kind == "chance":
        tot = sum(c.probability or 0.0 for c in node.children)
        if node.children and abs(tot - 1) > 1e-6:
            raise ValueError(f"The branches out of chance node {node.name!r} have probabilities summing "
                             f"to {tot:g}, not 1.")
    return node


def roll_back(node: Node, maximise: bool = True) -> Node:
    """Backward induction: evaluate from the leaves inward.

    A chance node takes the expected value of its branches; a decision node takes the best, and records
    which. Working backwards is what makes the tree solvable: the right choice at an early decision
    depends on what will be chosen later, so the later choices must be settled first.
    """
    if not node.children:
        node.value = node.payoff
        return node
    for c in node.children:
        roll_back(c, maximise)
    if node.kind == "chance":
        node.value = node.payoff + sum((c.probability or 0.0) * c.value for c in node.children)
    else:
        vals = [c.value for c in node.children]
        pick = int(np.argmax(vals)) if maximise else int(np.argmin(vals))
        node.value = node.payoff + node.children[pick].value
        node.chosen = node.children[pick].name
    return node


def tree_table(node: Node, depth: int = 0, path: str = "") -> pd.DataFrame:
    """The tree as a table, with each node's value and the branch chosen at every decision."""
    rows = []

    def walk(n, d, pth, on_path=True):
        here = f"{pth} → {n.name}" if pth else n.name
        rows.append({"depth": d, "node": n.name, "kind": n.kind,
                     "probability": n.probability, "payoff": n.payoff, "value": n.value,
                     "chosen branch": n.chosen or "", "path": here,
                     "on the optimal path": on_path})
        for c in n.children:
            keep = on_path and (n.kind != "decision" or c.name == n.chosen)
            walk(c, d + 1, here, keep)
    walk(node, depth, path)
    return pd.DataFrame(rows)


def enumerate_strategies(node: Node, maximise: bool = True) -> pd.DataFrame:
    """Every pure strategy and its expected value, as an independent check on the rolled-back answer.

    A strategy fixes a choice at every decision node. Enumerating them is exponential and no way to solve
    a real tree, which is the point of backward induction — but on a small tree it proves the answer.
    """
    decisions = []

    def collect(n):
        if n.kind == "decision" and n.children:
            decisions.append(n)
        for c in n.children:
            collect(c)
    collect(node)
    import itertools
    options = [[c.name for c in d.children] for d in decisions]
    rows = []
    for combo in itertools.product(*options) if options else [()]:
        fixed = dict(zip([d.name for d in decisions], combo))

        def val(n):
            if not n.children:
                return n.payoff
            if n.kind == "chance":
                return n.payoff + sum((c.probability or 0.0) * val(c) for c in n.children)
            pick = next((c for c in n.children if c.name == fixed.get(n.name)), n.children[0])
            return n.payoff + val(pick)
        rows.append({**fixed, "expected value": float(val(node))})
    t = pd.DataFrame(rows)
    t = t.sort_values("expected value", ascending=not maximise).reset_index(drop=True)
    return t


# =====================================================================  utility and risk attitude
def utility(payoffs, probabilities=None, kind: str = "exponential", parameter: float = None,
            wealth: float = 0.0) -> dict:
    """Expected utility, the certainty equivalent and the risk premium.

    Expected value treats a gamble worth 100 on average as equal to 100 for certain, which no one does.
    A concave utility function makes the certain sum worth more; the gap is the risk premium — what the
    decision maker would pay to be rid of the risk, and the number that justifies insurance, contracts and
    diversification.
    """
    x = np.asarray(payoffs, float).ravel()
    pr = (np.asarray(probabilities, float).ravel() if probabilities is not None
          else np.full(len(x), 1 / len(x)))
    if abs(pr.sum() - 1) > 1e-6:
        raise ValueError(f"The probabilities sum to {pr.sum():g}, not 1.")
    w = x + float(wealth)
    ev = float(x @ pr)
    if kind == "exponential":                                  # u(w) = 1 − e^(−aw), constant absolute risk aversion
        a = float(parameter) if parameter else 1.0 / max(np.std(x), 1.0)
        u = 1 - np.exp(-a * w)
        eu = float(u @ pr)
        ce = -np.log(1 - eu) / a - float(wealth)
        label = f"exponential, u(w) = 1 − e^(−{a:.6g}w): constant absolute risk aversion"
    elif kind == "log":                                        # u(w) = ln w, constant relative risk aversion of 1
        if (w <= 0).any():
            raise ValueError("Logarithmic utility needs every outcome positive; add a wealth level.")
        u = np.log(w)
        eu = float(u @ pr)
        ce = float(np.exp(eu)) - float(wealth)
        label = "logarithmic, u(w) = ln w: constant relative risk aversion of 1"
    elif kind == "power":                                      # u(w) = w^(1−γ)/(1−γ)
        g = float(parameter) if parameter is not None else 2.0
        if (w <= 0).any():
            raise ValueError("Power utility needs every outcome positive; add a wealth level.")
        if abs(g - 1) < 1e-9:
            return utility(payoffs, probabilities, "log", None, wealth)
        u = w ** (1 - g) / (1 - g)
        eu = float(u @ pr)
        ce = float(((1 - g) * eu) ** (1 / (1 - g))) - float(wealth)
        label = f"power, u(w) = w^(1−{g:g})/(1−{g:g}): constant relative risk aversion of {g:g}"
    elif kind == "quadratic":                                  # u(w) = w − bw², the mean-variance form
        b = float(parameter) if parameter is not None else 1 / (4 * max(np.max(np.abs(w)), 1.0))
        u = w - b * w ** 2
        eu = float(u @ pr)
        ce = float((1 - np.sqrt(max(1 - 4 * b * eu, 0.0))) / (2 * b)) - float(wealth)
        label = f"quadratic, u(w) = w − {b:.6g}w²: the form that makes mean-variance exact"
    elif kind == "linear":
        u = w
        eu = float(u @ pr)
        ce = eu - float(wealth)
        label = "linear: risk-neutral, so the certainty equivalent is the expected value"
    else:
        raise ValueError("The utility must be exponential, log, power, quadratic or linear.")
    prem = ev - ce
    att = ("risk-averse" if prem > 1e-9 else ("risk-seeking" if prem < -1e-9 else "risk-neutral"))
    return {"expected value": ev, "expected utility": eu, "certainty equivalent": float(ce),
            "risk premium": float(prem), "attitude": att, "function": label,
            "table": pd.DataFrame({"payoff": x, "probability": pr, "wealth": w, "utility": u}),
            "note": [f"The gamble is worth {ev:,.4f} on average but only {ce:,.4f} to this decision "
                     f"maker, so the risk premium is {prem:,.4f} — what they would give up to have the "
                     f"certain sum instead. That makes them {att}.",
                     "The premium is not a property of the gamble alone: it depends on the utility "
                     "function, which is why two people can rationally take opposite sides of the same "
                     "bet."]}


def risk_attitude_curve(payoffs, probabilities=None, kind: str = "exponential",
                        lo: float = None, hi: float = None, points: int = 60) -> pd.DataFrame:
    """How the certainty equivalent moves as risk aversion rises, from neutral to strongly averse."""
    x = np.asarray(payoffs, float).ravel()
    sd = max(float(np.std(x)), 1e-9)
    lo = 1e-6 if lo is None else float(lo)
    hi = (5.0 / sd) if hi is None else float(hi)
    rows = []
    for a in np.linspace(lo, hi, int(points)):
        u = utility(x, probabilities, kind, a)
        rows.append({"risk aversion": a, "certainty equivalent": u["certainty equivalent"],
                     "risk premium": u["risk premium"]})
    return pd.DataFrame(rows)


# =====================================================================  risk efficiency
def mean_variance(returns, names=None, budget: float = 1.0, targets: int = 25,
                  allow_short: bool = False) -> dict:
    """The mean-variance frontier: for every level of expected return, the lowest variance that attains it.

    This is Markowitz's problem and, in farm planning, the E-V frontier. Nothing on the frontier is better
    than anything else on it — the choice along it is the decision maker's attitude to risk, and the
    frontier's job is to rule out everything beneath it.
    """
    R = np.atleast_2d(np.asarray(returns, float))
    if R.shape[0] < 2:
        raise ValueError("Give several observations (rows) of each activity's return (columns).")
    k = R.shape[1]
    nm = list(names) if names is not None else [f"act{j + 1}" for j in range(k)]
    mu = R.mean(axis=0)
    S = np.cov(R, rowvar=False, ddof=1)
    lo, hi = float(mu.min()), float(mu.max())
    rows = []
    for tgt in np.linspace(lo, hi, int(targets)):
        cons = [{"type": "eq", "fun": lambda w: float(w.sum() - budget)},
                {"type": "eq", "fun": lambda w, t=tgt: float(w @ mu - t * budget)}]
        bnds = [(None, None)] * k if allow_short else [(0.0, None)] * k
        r = optimize.minimize(lambda w: float(w @ S @ w), np.full(k, budget / k),
                              constraints=cons, bounds=bnds, method="SLSQP",
                              options={"maxiter": 800, "ftol": 1e-12})
        if r.success:
            w = np.asarray(r.x, float)
            rows.append({"target return": tgt, "expected return": float(w @ mu),
                         "variance": float(w @ S @ w), "std dev": float(np.sqrt(max(w @ S @ w, 0))),
                         **{nm[j]: float(w[j]) for j in range(k)}})
    f = pd.DataFrame(rows)
    gmv = None
    cons = [{"type": "eq", "fun": lambda w: float(w.sum() - budget)}]
    # Start from the least risky plan the frontier grid already found. Started from an equal split, the
    # solver can stop just short of it and report a "minimum variance" riskier than a point on its own
    # frontier, which then puts the efficient/dominated boundary in the wrong place.
    start = np.full(k, budget / k)
    if len(f):
        start = f.loc[f["std dev"].idxmin(), nm].to_numpy(float)
    best = None
    for guess in ([start, np.full(k, budget / k)] if len(f) else [start]):
        r = optimize.minimize(lambda w: float(w @ S @ w), guess, constraints=cons,
                              bounds=[(None, None)] * k if allow_short else [(0.0, None)] * k,
                              method="SLSQP", options={"maxiter": 2000, "ftol": 1e-14})
        # SLSQP often reports failure for loss of precision at a point that is nonetheless the optimum,
        # so judge the candidate by whether it is feasible and better, not by the success flag alone.
        w = np.asarray(r.x, float)
        feasible = (abs(w.sum() - budget) < 1e-6 and (allow_short or (w >= -1e-7).all())
                    and np.isfinite(r.fun))
        if feasible and (best is None or r.fun < best.fun):
            best = r
    if best is not None:
        w = np.asarray(best.x, float)
        gmv = {"weights": dict(zip(nm, w.round(8))), "expected return": float(w @ mu),
               "std dev": float(np.sqrt(max(w @ S @ w, 0)))}
    # Points below the minimum-variance plan are on the lower, dominated branch of the locus: a plan there
    # gives *less* return at *more* risk than the minimum-variance plan, so it is not efficient and should
    # not be drawn or described as though it were. The flag lets the caller separate the two branches.
    if len(f):
        grid_floor = float(f.loc[f["std dev"].idxmin(), "expected return"])
        floor = min(gmv["expected return"], grid_floor) if gmv else grid_floor
        f["efficient"] = f["expected return"] >= floor - 1e-9
    return {"frontier": f, "means": pd.Series(mu, index=nm), "covariance": pd.DataFrame(S, nm, nm),
            "minimum variance": gmv,
            "efficient frontier": (f[f["efficient"]].reset_index(drop=True) if len(f) else f),
            "note": [f"The frontier runs from an expected return of {lo:,.4f} to {hi:,.4f}. "
                     + (f"The least risky mix attainable has a standard deviation of "
                        f"{gmv['std dev']:,.4f} at an expected return of {gmv['expected return']:,.4f}. "
                        if gmv else "")
                     + "Every point below the frontier is dominated: the same return is available at less "
                       "risk, so those plans can be discarded whatever the decision maker's attitude. "
                     + (f"So is the stretch of the locus below that least risky mix — "
                        f"{int((~f['efficient']).sum())} of the {len(f)} points computed here — which "
                        "gives up return *and* takes on risk; the efficient set begins at the minimum "
                        "and runs upwards."
                        if len(f) and bool((~f["efficient"]).any()) else ""),
                     "Mean-variance is exactly right only for a quadratic utility or a normal "
                     "distribution of returns; with skewed returns — which crop yields are — it "
                     "penalises an upside surprise as much as a downside one, which is why MOTAD and the "
                     "safety-first models below are often preferred in farm planning."]}


def motad(returns, names=None, budget: float = 1.0, targets: int = 25, target_income: float = None,
          constraint_matrix=None, constraint_rhs=None, constraint_sense=None) -> dict:
    """MOTAD: minimise the total absolute deviation of income, as a linear programme.

    Hazell's model replaces the variance with the mean absolute deviation, which makes the problem linear
    and so solvable with the same tools as the plan itself. Target MOTAD goes further and penalises only
    the shortfalls below a stated income, which is what a farmer actually minds — the variance treats a
    good year as a cost.
    """
    from analytics import lp as lpm
    R = np.atleast_2d(np.asarray(returns, float))
    n_obs, k = R.shape
    nm = list(names) if names is not None else [f"act{j + 1}" for j in range(k)]
    mu = R.mean(axis=0)
    dev = R - mu[None, :]
    rows = []
    lo, hi = float(mu.min()), float(mu.max())
    for tgt in np.linspace(lo, hi, int(targets)):
        # variables: x (k activities), then y⁻ and y⁺ per observation (absolute deviation split)
        nv = k + 2 * n_obs
        A, rel, b, rnames = [], [], [], []
        row = np.zeros(nv)
        row[:k] = 1.0
        A.append(row), rel.append("<="), b.append(budget), rnames.append("resource")
        row = np.zeros(nv)
        row[:k] = mu
        A.append(row), rel.append(">="), b.append(tgt * budget), rnames.append("income target")
        for i in range(n_obs):
            row = np.zeros(nv)
            row[:k] = dev[i]
            row[k + i] = 1.0                                   # y⁻ picks up a shortfall
            row[k + n_obs + i] = -1.0                           # y⁺ picks up a surplus
            A.append(row), rel.append("="), b.append(0.0), rnames.append(f"deviation {i + 1}")
        if constraint_matrix is not None:
            C = np.atleast_2d(np.asarray(constraint_matrix, float))
            cb = np.asarray(constraint_rhs, float).ravel()
            cs = list(constraint_sense) if constraint_sense is not None else ["<="] * len(cb)
            for i in range(C.shape[0]):
                row = np.zeros(nv)
                row[:k] = C[i]
                A.append(row), rel.append(cs[i]), b.append(cb[i]), rnames.append(f"extra {i + 1}")
        c = np.zeros(nv)
        c[k:k + n_obs] = 1.0                                   # minimise the sum of negative deviations
        mod = lpm.model("min", c, A, rel, b,
                        nm + [f"neg{i + 1}" for i in range(n_obs)]
                        + [f"pos{i + 1}" for i in range(n_obs)], rnames)
        sol = lpm.solve(mod, sensitivity=False)
        if sol.status == "optimal":
            x = sol.x[:k]
            inc = R @ x
            rows.append({"target return": tgt, "expected income": float(mu @ x),
                         "mean absolute deviation": float(np.abs(inc - inc.mean()).mean()),
                         "total absolute deviation": float(sol.z),
                         "std dev": float(inc.std(ddof=1)),
                         "minimum income": float(inc.min()),
                         **{nm[j]: float(x[j]) for j in range(k)}})
    f = pd.DataFrame(rows)
    out = {"frontier": f, "means": pd.Series(mu, index=nm),
           "note": ["MOTAD traces the same kind of frontier as mean-variance but in absolute deviation, "
                    "which keeps the problem linear — so it can be solved inside the same programme that "
                    "chooses the plan, with the same resource constraints.",
                    "The estimate σ ≈ MAD·√(π/2) connects the two when returns are normal; where they "
                    "are not, the two frontiers select genuinely different plans."]}
    if target_income is not None:
        out["target motad"] = _target_motad(R, nm, budget, float(target_income), int(targets))
        out["note"].append(f"Target MOTAD penalises only income below {target_income:,.4f}, which is what "
                           "a farmer minds; the variance and the mean absolute deviation both treat a "
                           "good year as a cost.")
    return out


def _target_motad(R, nm, budget, target, targets) -> pd.DataFrame:
    """Target MOTAD: maximise expected income subject to the expected shortfall below a target."""
    from analytics import lp as lpm
    n_obs, k = R.shape
    mu = R.mean(axis=0)
    rows = []
    for lam in np.linspace(0.0, 1.0, int(targets)):
        nv = k + n_obs
        A, rel, b, rnames = [], [], [], []
        row = np.zeros(nv)
        row[:k] = 1.0
        A.append(row), rel.append("<="), b.append(budget), rnames.append("resource")
        for i in range(n_obs):
            row = np.zeros(nv)
            row[:k] = -R[i]
            row[k + i] = -1.0
            A.append(row), rel.append("<="), b.append(-target), rnames.append(f"shortfall {i + 1}")
        allow = lam * target
        row = np.zeros(nv)
        row[k:] = 1.0 / n_obs
        A.append(row), rel.append("<="), b.append(allow), rnames.append("expected shortfall")
        c = np.zeros(nv)
        c[:k] = mu
        mod = lpm.model("max", c, A, rel, b, list(nm) + [f"short{i + 1}" for i in range(n_obs)], rnames)
        sol = lpm.solve(mod, sensitivity=False)
        if sol.status == "optimal":
            x = sol.x[:k]
            inc = R @ x
            rows.append({"allowed expected shortfall": allow, "expected income": float(mu @ x),
                         "expected shortfall": float(np.maximum(target - inc, 0).mean()),
                         "worst year": float(inc.min()),
                         "P(below target)": float((inc < target).mean()),
                         **{nm[j]: float(x[j]) for j in range(k)}})
    return pd.DataFrame(rows)


def safety_first(returns, names=None, budget: float = 1.0, disaster: float = None,
                 alpha: float = 0.05) -> dict:
    """Roy's safety-first rule: maximise the chance of clearing a disaster level of income.

    Where survival is at stake a farmer does not maximise expected income; they minimise the chance of
    falling below the level at which they cannot continue. Under normality that means maximising
    (E − d)/σ — the same ratio Sharpe later used for portfolios — and the plan it picks can differ sharply
    from the expected-income plan.
    """
    R = np.atleast_2d(np.asarray(returns, float))
    k = R.shape[1]
    nm = list(names) if names is not None else [f"act{j + 1}" for j in range(k)]
    mu = R.mean(axis=0)
    S = np.cov(R, rowvar=False, ddof=1)
    d = float(disaster) if disaster is not None else float(mu.min() * budget * 0.8)

    def neg_ratio(w):
        sd = float(np.sqrt(max(w @ S @ w, 1e-18)))
        return -(float(w @ mu) - d) / sd
    r = optimize.minimize(neg_ratio, np.full(k, budget / k),
                          constraints=[{"type": "eq", "fun": lambda w: float(w.sum() - budget)}],
                          bounds=[(0.0, None)] * k, method="SLSQP",
                          options={"maxiter": 1000, "ftol": 1e-12})
    w = np.asarray(r.x, float)
    sd = float(np.sqrt(max(w @ S @ w, 0)))
    ev = float(w @ mu)
    z = (ev - d) / max(sd, 1e-18)
    inc = R @ w
    best_ev = np.zeros(k)
    best_ev[int(np.argmax(mu))] = budget
    inc_ev = R @ best_ev
    return {"weights": pd.Series(w, index=nm), "expected income": ev, "std dev": sd,
            "disaster level": d, "z": float(z),
            "P(below disaster), normal": float(stats.norm.cdf(-z)),
            "P(below disaster), observed": float((inc < d).mean()),
            "expected-income plan": pd.Series(best_ev, index=nm),
            "expected-income plan std dev": float(inc_ev.std(ddof=1)),
            "expected-income plan P(below)": float((inc_ev < d).mean()),
            "note": [f"The safety-first plan earns {ev:,.4f} with a standard deviation of {sd:,.4f}, "
                     f"giving {z:.4f} standard deviations of cover above the disaster level {d:,.4f} — a "
                     f"{100 * stats.norm.cdf(-z):.2f}% chance of falling below it under normality, and "
                     f"{100 * (inc < d).mean():.2f}% in the observed years.",
                     f"The plan that simply maximises expected income falls below the disaster level in "
                     f"{100 * (inc_ev < d).mean():.2f}% of the observed years. Which plan is right depends "
                     "on whether falling below that level is survivable."]}


def stochastic_dominance(a, b, names=("A", "B")) -> dict:
    """First and second-degree stochastic dominance between two risky prospects.

    FSD: A's cumulative distribution never lies above B's, so every decision maker who prefers more to
    less prefers A — no utility function or probability belief required beyond that. SSD: the integral of
    the difference never turns negative, so every risk-averse decision maker prefers A. These are the
    strongest statements that can be made without assuming a utility function, which is why they are
    worth checking before any mean-variance comparison.
    """
    x = np.sort(np.asarray(a, float).ravel())
    y = np.sort(np.asarray(b, float).ravel())
    grid = np.unique(np.r_[x, y])
    Fa = np.searchsorted(x, grid, side="right") / len(x)
    Fb = np.searchsorted(y, grid, side="right") / len(y)
    diff = Fb - Fa                                             # positive where A is better
    fsd_a = bool(np.all(diff >= -1e-12) and np.any(diff > 1e-12))
    fsd_b = bool(np.all(diff <= 1e-12) and np.any(diff < -1e-12))
    dx = np.r_[np.diff(grid), 0.0]
    cum = np.cumsum(diff * dx)
    ssd_a = bool(np.all(cum >= -1e-9) and np.any(cum > 1e-9))
    ssd_b = bool(np.all(cum <= 1e-9) and np.any(cum < -1e-9))
    verdict = ("neither prospect dominates the other")
    if fsd_a:
        verdict = f"{names[0]} dominates {names[1]} in the first degree"
    elif fsd_b:
        verdict = f"{names[1]} dominates {names[0]} in the first degree"
    elif ssd_a:
        verdict = f"{names[0]} dominates {names[1]} in the second degree"
    elif ssd_b:
        verdict = f"{names[1]} dominates {names[0]} in the second degree"
    note = [verdict + "."]
    if fsd_a or fsd_b:
        note.append("First-degree dominance is the strongest result available: every decision maker who "
                    "prefers more to less agrees, whatever their attitude to risk.")
    elif ssd_a or ssd_b:
        note.append("Second-degree dominance holds but not first: every *risk-averse* decision maker "
                    "agrees, while a risk-seeking one might not.")
    else:
        note.append("Without dominance the choice genuinely depends on the utility function, and a "
                    "mean-variance or safety-first comparison is the next step rather than a stronger "
                    "claim.")
    return {"grid": pd.DataFrame({"value": grid, f"F({names[0]})": Fa, f"F({names[1]})": Fb,
                                  "difference": diff, "integral of the difference": cum}),
            "FSD": (names[0] if fsd_a else (names[1] if fsd_b else None)),
            "SSD": (names[0] if ssd_a else (names[1] if ssd_b else None)),
            "means": (float(x.mean()), float(y.mean())),
            "std devs": (float(x.std(ddof=1)), float(y.std(ddof=1))),
            "verdict": verdict, "note": note}


def monte_carlo(fn, draws: dict, n: int = 10000, seed: int = 20250, percentiles=(5, 25, 50, 75, 95),
                threshold: float = None) -> dict:
    """Monte Carlo risk analysis: draw the uncertain inputs, run the model, summarise the outcome.

    `draws` maps each input name to a distribution — ("normal", mean, sd), ("triangular", a, m, b),
    ("uniform", a, b), ("lognormal", mean, sd), ("discrete", values, probabilities) — and `fn` takes the
    drawn inputs as keyword arguments and returns the outcome.
    """
    rng = np.random.default_rng(int(seed))
    cols = {}
    for name, spec in draws.items():
        kind = str(spec[0]).lower()
        if kind == "normal":
            cols[name] = rng.normal(float(spec[1]), float(spec[2]), int(n))
        elif kind == "triangular":
            cols[name] = rng.triangular(float(spec[1]), float(spec[2]), float(spec[3]), int(n))
        elif kind == "uniform":
            cols[name] = rng.uniform(float(spec[1]), float(spec[2]), int(n))
        elif kind == "lognormal":
            m, sd = float(spec[1]), float(spec[2])
            sig = np.sqrt(np.log(1 + (sd / m) ** 2))
            cols[name] = rng.lognormal(np.log(m) - sig ** 2 / 2, sig, int(n))
        elif kind == "discrete":
            cols[name] = rng.choice(np.asarray(spec[1], float), int(n),
                                    p=np.asarray(spec[2], float) if len(spec) > 2 else None)
        elif kind == "fixed":
            cols[name] = np.full(int(n), float(spec[1]))
        else:
            raise ValueError(f"Unknown distribution {spec[0]!r} for {name!r}.")
    inputs = pd.DataFrame(cols)
    out = np.asarray([float(fn(**{k: float(v) for k, v in row.items()}))
                      for _, row in inputs.iterrows()], float)
    pct = {f"P{q}": float(np.percentile(out, q)) for q in percentiles}
    # Which input drives the outcome: the rank correlation of each with the result. A rank correlation is
    # used rather than Pearson's because the model need not be linear in its inputs. An input held fixed
    # has no correlation to report, so it is left out rather than shown as undefined.
    varying = [c for c in inputs.columns if float(inputs[c].std(ddof=0)) > 1e-12]
    tornado = pd.DataFrame({
        "input": varying,
        "rank correlation with the outcome": [float(stats.spearmanr(inputs[c], out).statistic)
                                              for c in varying]})
    tornado["absolute"] = tornado["rank correlation with the outcome"].abs()
    tornado = tornado.sort_values("absolute", ascending=False).reset_index(drop=True)
    held = [c for c in inputs.columns if c not in varying]
    res = {"draws": out, "inputs": inputs, "mean": float(out.mean()),
           "std dev": float(out.std(ddof=1)), "percentiles": pct,
           "min": float(out.min()), "max": float(out.max()),
           "tornado": tornado,
           "note": [f"Over {n:,} draws the outcome averages {out.mean():,.4f} with a standard deviation of "
                    f"{out.std(ddof=1):,.4f}; nine times in ten it falls between {pct.get('P5', float('nan')):,.4f} "
                    f"and {pct.get('P95', float('nan')):,.4f}.",
                    (f"The outcome moves most with {tornado['input'].iloc[0]} (rank correlation "
                     f"{tornado['rank correlation with the outcome'].iloc[0]:+.3f}); that is where better "
                     "information or tighter control is worth most."
                     if len(tornado) else "Every input was held fixed, so there is nothing to rank.")
                    + (f" {', '.join(held)} " + ("was" if len(held) == 1 else "were")
                       + " held fixed and so cannot be ranked." if held else "")]}
    if threshold is not None:
        res["threshold"] = float(threshold)
        res["P(below threshold)"] = float((out < float(threshold)).mean())
        res["note"].append(f"The chance of coming out below {threshold:,.4f} is "
                           f"{100 * (out < float(threshold)).mean():.2f}%.")
    return res
