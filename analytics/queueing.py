# ==========================================
# Aetheris Research - v2.0.1 queueing models
# ==========================================
"""Waiting lines: the standard Markovian models, M/G/1, priority queues, and the economics of capacity.

Every analytic result here is checked in the tests against a discrete-event simulation of the same system,
which is the only way to be sure a formula was transcribed correctly — and the simulation is offered in the
wing too, because it answers questions the formulas cannot: what the queue looks like over time, and how
long the worst customer waits rather than the average one.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

TOL = 1e-12


# =====================================================================  results
@dataclass
class Queue:
    model: str
    arrival: float                               # λ
    service: float                               # μ per server
    servers: int                                 # c
    rho: float                                   # utilisation λ/(cμ)
    p0: float                                    # probability the system is empty
    L: float                                     # customers in the system
    Lq: float                                    # customers waiting
    W: float                                     # time in the system
    Wq: float                                    # time waiting
    stable: bool
    extras: dict = field(default_factory=dict)
    distribution: pd.DataFrame = None
    table: pd.DataFrame = None
    note: list = field(default_factory=list)

    def summary(self) -> pd.DataFrame:
        rows = [("Model", self.model), ("Arrival rate λ", self.arrival),
                ("Service rate μ (per server)", self.service), ("Servers c", self.servers),
                ("Utilisation ρ", self.rho), ("P(system empty) P₀", self.p0),
                ("In the system L", self.L), ("Waiting Lq", self.Lq),
                ("Time in the system W", self.W), ("Time waiting Wq", self.Wq)]
        rows += [(k, v) for k, v in self.extras.items() if isinstance(v, (int, float, np.floating))]
        return pd.DataFrame({"Measure": [r[0] for r in rows], "Value": [r[1] for r in rows]})


def _little_check(q: Queue) -> bool:
    """Little's law: L = λ_eff·W and Lq = λ_eff·Wq. It holds for any stable queue whatever the
    distributions, which makes it the strongest single check on a set of formulas."""
    lam = q.extras.get("effective arrival rate", q.arrival)
    return (abs(q.L - lam * q.W) < 1e-7 * max(1.0, abs(q.L))
            and abs(q.Lq - lam * q.Wq) < 1e-7 * max(1.0, abs(q.Lq)))


# =====================================================================  M/M/1
def _tail_rows(rho: float, n_min: int, tol: float = 1e-9, cap: int = 100_000) -> int:
    """How many states to tabulate so that almost none of the probability falls off the table.

    Above c the state probabilities decay geometrically at ρ, so the mass beyond state N is of order
    ρ^(N+1). A table that stops at a fixed row leaves that mass out silently, and at ρ = 0.95 that is
    several per cent — enough to make a chart of "the distribution" wrong and a sum that should be 1
    read as 0.95. The row count is therefore chosen from ρ, with the requested minimum as a floor.
    """
    n = int(n_min)
    if 0.0 < rho < 1.0:
        import math as _m
        need = int(_m.ceil(_m.log(tol) / _m.log(rho))) + 1
        n = max(n, min(need, int(cap)))
    return n


def mm1(arrival: float, service: float, n_max: int = 40) -> Queue:
    """One server, Poisson arrivals, exponential service, no limit on the queue.

    Everything follows from ρ = λ/μ: L = ρ/(1 − ρ). The non-linearity is the point — at ρ = 0.9 the queue
    holds nine customers, at ρ = 0.95 nineteen. Capacity planning that aims at "90% busy" is planning for a
    queue that doubles if demand rises a few per cent.
    """
    lam, mu = float(arrival), float(service)
    _positive(lam, mu)
    rho = lam / mu
    if rho >= 1 - 1e-12:
        return _unstable("M/M/1", lam, mu, 1, rho)
    L = rho / (1 - rho)
    Lq = rho ** 2 / (1 - rho)
    W = 1 / (mu - lam)
    Wq = rho / (mu - lam)
    rows = _tail_rows(rho, n_max)
    n = np.arange(0, rows + 1)
    pn = (1 - rho) * rho ** n
    q = Queue("M/M/1", lam, mu, 1, rho, 1 - rho, L, Lq, W, Wq, True,
              {"P(wait) = ρ": rho, "P(n > 0)": rho, "average busy period": 1 / (mu - lam),
               "states tabulated": rows, "P(n > last state tabulated)": float(1.0 - pn.sum()),
               "P(W > t) decay rate": mu - lam,
               "90th percentile of W": float(np.log(10) / (mu - lam)),
               "95th percentile of Wq": float(max(0.0, np.log(20 * rho) / (mu - lam))
                                              if rho > 0.05 else 0.0)},
              pd.DataFrame({"n": n, "P(n)": pn, "cumulative": np.cumsum(pn)}))
    q.note = [f"The server is busy {100 * rho:.2f}% of the time and there are on average {L:.4f} customers "
              f"in the system, of whom {Lq:.4f} are waiting.",
              f"A customer waits {Wq:.4f} on average but the distribution is skewed: nine customers in ten "
              f"are served within {q.extras['90th percentile of W']:.4f}, and the tail is what people "
              "complain about."]
    return q


def mmc(arrival: float, service: float, servers: int, n_max: int = 60) -> Queue:
    """c parallel servers sharing one queue.

    The waiting probability is Erlang's C formula. One queue feeding c servers beats c separate queues of
    λ/c each, and by a wide margin: pooling removes the chance of one server idle while another has a
    queue, which is why a single ticketed line is both faster and fairer than parallel lines.
    """
    lam, mu, c = float(arrival), float(service), int(servers)
    _positive(lam, mu)
    if c < 1:
        raise ValueError("There must be at least one server.")
    a = lam / mu                                               # offered load in erlangs
    rho = a / c
    if rho >= 1 - 1e-12:
        return _unstable("M/M/c", lam, mu, c, rho)
    terms = [a ** k / math.factorial(k) for k in range(c)]
    tail = a ** c / (math.factorial(c) * (1 - rho))
    p0 = 1 / (sum(terms) + tail)
    pw = tail * p0                                             # Erlang C: the probability of waiting
    Lq = pw * rho / (1 - rho)
    L = Lq + a
    Wq = Lq / lam
    W = Wq + 1 / mu
    rows = _tail_rows(rho, max(int(n_max), 2 * c + 20))
    n = np.arange(0, rows + 1)
    pn = _mmc_states(a, c, rows, p0)
    q = Queue("M/M/c", lam, mu, c, rho, p0, L, Lq, W, Wq, True,
              {"offered load a = λ/μ": a, "Erlang C: P(wait)": pw,
               "states tabulated": rows, "P(n > last state tabulated)": float(1.0 - pn.sum()),
               "P(all servers busy)": pw, "average servers busy": a,
               "P(wait > 0) if c were 1": min(1.0, lam / mu),
               "idle servers on average": c - a},
              pd.DataFrame({"n": n, "P(n)": pn, "cumulative": np.cumsum(pn)}))
    single = mm1(lam / c, mu) if lam / c < mu else None
    q.note = [f"With {c} servers the load is {a:.4f} erlangs and each server is busy {100 * rho:.2f}% of "
              f"the time. A customer waits at all with probability {pw:.4f} (Erlang C) and waits "
              f"{Wq:.4f} on average."]
    if single is not None:
        q.note.append(f"Split into {c} separate queues of λ/{c} each, the wait would be {single.Wq:.4f} — "
                      f"{single.Wq / max(Wq, 1e-12):.1f} times longer. That is the value of pooling: one "
                      "queue feeding every server never leaves a server idle while someone waits.")
    return q


def _mmc_states(a: float, c: int, n_max: int, p0: float = None) -> np.ndarray:
    """P(n) for an M/M/c queue, by the ratio recursion P(n)/P(n−1) = a/n below c and a/c above it.

    The closed form carries c^(n−c), which overflows a 64-bit integer once n − c passes about 32 and gave
    an infinite probability without any error. The recursion cannot overflow and is what a textbook does
    by hand anyway.
    """
    u = np.ones(int(n_max) + 1)
    for k in range(1, int(n_max) + 1):
        u[k] = u[k - 1] * a / (k if k < c else c)
    return u * (p0 if p0 is not None else 1 / u.sum())


def mm1k(arrival: float, service: float, capacity: int) -> Queue:
    """One server and room for K in the system; arrivals that find it full are turned away.

    Because the system cannot overflow it is stable at any λ, and the interesting quantity is the loss
    rate λ·P_K — the business turned away, which is what justifies more capacity.
    """
    lam, mu, K = float(arrival), float(service), int(capacity)
    _positive(lam, mu)
    if K < 1:
        raise ValueError("The capacity must be at least 1.")
    r = lam / mu
    n = np.arange(0, K + 1)
    if abs(r - 1) < 1e-12:
        pn = np.full(K + 1, 1 / (K + 1))
    else:
        pn = r ** n * (1 - r) / (1 - r ** (K + 1))
    p0, pk = float(pn[0]), float(pn[-1])
    L = float((n * pn).sum())
    lam_eff = lam * (1 - pk)
    Lq = L - (1 - p0)
    W = L / lam_eff
    Wq = Lq / lam_eff
    q = Queue("M/M/1/K", lam, mu, 1, lam_eff / mu, p0, L, Lq, W, Wq, True,
              {"capacity K": K, "P(full) = P_K": pk, "effective arrival rate": lam_eff,
               "customers lost per period": lam * pk, "loss fraction": pk,
               "throughput": lam_eff, "server utilisation": 1 - p0},
              pd.DataFrame({"n": n, "P(n)": pn, "cumulative": np.cumsum(pn)}))
    q.note = [f"The system holds at most {K}. It is full {100 * pk:.3f}% of the time, so {lam * pk:.4f} "
              f"customers per period are turned away and the throughput is {lam_eff:.4f} rather than "
              f"{lam:.4f}.",
              "A finite queue is stable at any arrival rate — it simply loses the excess. The question is "
              "never whether it is stable but how much business the lost fraction represents."]
    return q


def mmck(arrival: float, service: float, servers: int, capacity: int) -> Queue:
    """c servers and room for K in the system (K ≥ c); arrivals that find it full are lost."""
    lam, mu, c, K = float(arrival), float(service), int(servers), int(capacity)
    _positive(lam, mu)
    if K < c:
        raise ValueError(f"The capacity K ({K}) cannot be less than the number of servers c ({c}).")
    a = lam / mu
    un = _mmc_states(a, c, K, p0=1.0)                          # unnormalised, by the same recursion
    pn = un / un.sum()
    p0, pk = float(pn[0]), float(pn[-1])
    n = np.arange(0, K + 1)
    L = float((n * pn).sum())
    Lq = float((np.maximum(n - c, 0) * pn).sum())
    lam_eff = lam * (1 - pk)
    W = L / lam_eff
    Wq = Lq / lam_eff
    busy = float((np.minimum(n, c) * pn).sum())
    q = Queue("M/M/c/K", lam, mu, c, busy / c, p0, L, Lq, W, Wq, True,
              {"capacity K": K, "P(full) = P_K": pk, "effective arrival rate": lam_eff,
               "customers lost per period": lam * pk, "loss fraction": pk,
               "average servers busy": busy, "throughput": lam_eff,
               "P(wait)": float(pn[c:].sum()) if c <= K else 0.0},
              pd.DataFrame({"n": n, "P(n)": pn, "cumulative": np.cumsum(pn)}))
    q.note = [f"{c} servers with room for {K} in all. The system is full {100 * pk:.3f}% of the time, "
              f"losing {lam * pk:.4f} customers per period.",
              f"On average {busy:.4f} of the {c} servers are busy, so each is occupied "
              f"{100 * busy / c:.2f}% of the time."]
    return q


def finite_source(units: int, failure_rate: float, repair_rate: float, servers: int = 1) -> Queue:
    """The machine-repair problem: a finite population of M units, each failing at rate λ when running.

    The arrival rate falls as more units are already down, so the infinite-population formulas overstate
    the queue badly for small M. This is the model for a workshop with a known number of machines, or a
    clinic serving a fixed panel.
    """
    M, lam, mu, c = int(units), float(failure_rate), float(repair_rate), int(servers)
    _positive(lam, mu)
    if M < 1 or c < 1 or c > M:
        raise ValueError("Need M ≥ 1 units and 1 ≤ c ≤ M repair channels.")
    # P(n)/P(n−1) = (M − n + 1)(λ/μ)/n below c, and (M − n + 1)(λ/μ)/c above it. Written this way the
    # binomial coefficients and factorials never appear, so nothing overflows for a large population.
    r = lam / mu
    un = np.ones(M + 1)
    for n in range(1, M + 1):
        un[n] = un[n - 1] * (M - n + 1) * r / (n if n < c else c)
    pn = un / un.sum()
    n = np.arange(0, M + 1)
    L = float((n * pn).sum())
    Lq = float((np.maximum(n - c, 0) * pn).sum())
    lam_eff = lam * (M - L)
    W = L / lam_eff
    Wq = Lq / lam_eff
    busy = float((np.minimum(n, c) * pn).sum())
    q = Queue("M/M/c/M/M (finite source)", lam, mu, c, busy / c, float(pn[0]), L, Lq, W, Wq, True,
              {"units M": M, "effective arrival rate": lam_eff,
               "units running on average": M - L, "availability": (M - L) / M,
               "average channels busy": busy, "operator utilisation": busy / c},
              pd.DataFrame({"n": n, "P(n)": pn, "cumulative": np.cumsum(pn)}))
    q.note = [f"Of {M} units, {M - L:.4f} are running on average — an availability of "
              f"{100 * (M - L) / M:.2f}% — and {L:.4f} are down, of which {Lq:.4f} are waiting for "
              "attention rather than being worked on.",
              "The arrival rate here is not constant: a unit cannot fail while it is already broken, so "
              "the queue feeds back on itself. Treating this as M/M/c with λ = Mλ would overstate the "
              "waiting badly."]
    return q


def mg1(arrival: float, service_mean: float, service_sd: float) -> Queue:
    """One server, Poisson arrivals, any service distribution: the Pollaczek-Khinchine formula.

    Lq = ρ²(1 + C²)/(2(1 − ρ)) where C is the coefficient of variation of service time. The whole content
    of the formula is that variability costs as much as load: halving the variance of service time does as
    much for the queue as a substantial cut in utilisation, which is the case for standardising a process
    rather than merely speeding it up.
    """
    lam, es, sd = float(arrival), float(service_mean), float(service_sd)
    if es <= 0:
        raise ValueError("The mean service time must be positive.")
    if sd < 0:
        raise ValueError("The standard deviation cannot be negative.")
    mu = 1 / es
    rho = lam * es
    if rho >= 1 - 1e-12:
        return _unstable("M/G/1", lam, mu, 1, rho)
    cv = sd / es
    Lq = rho ** 2 * (1 + cv ** 2) / (2 * (1 - rho))
    L = Lq + rho
    Wq = Lq / lam
    W = Wq + es
    md1 = rho ** 2 / (2 * (1 - rho))
    mm1_lq = rho ** 2 / (1 - rho)
    q = Queue("M/G/1", lam, mu, 1, rho, 1 - rho, L, Lq, W, Wq, True,
              {"E[S]": es, "SD[S]": sd, "coefficient of variation C": cv,
               "C²": cv ** 2, "Lq if service were constant (M/D/1)": md1,
               "Lq if service were exponential (M/M/1)": mm1_lq,
               "variability multiplier (1 + C²)/2": (1 + cv ** 2) / 2})
    q.note = [f"With ρ = {rho:.4f} and a coefficient of variation of {cv:.4f}, the queue holds "
              f"{Lq:.4f} customers.",
              f"Constant service times at the same mean would give {md1:.4f} and exponential ones "
              f"{mm1_lq:.4f}. The queue is proportional to (1 + C²), so variability in service is as much "
              "the problem as the load is — and it is often the cheaper of the two to attack."]
    return q


def md1(arrival: float, service_rate: float) -> Queue:
    """Constant service time — the best any single server can do at a given load."""
    lam, mu = float(arrival), float(service_rate)
    _positive(lam, mu)
    q = mg1(lam, 1 / mu, 0.0)
    q.model = "M/D/1"
    q.note = [f"Service takes exactly {1 / mu:.4f} every time. The queue, {q.Lq:.4f}, is half what "
              "exponential service would give: with no variability in service the only randomness left is "
              "in the arrivals."]
    return q


def priority(arrival_rates, service_rates, servers: int = 1, preemptive: bool = False) -> dict:
    """Several classes served in priority order, highest class first.

    Non-preemptive: a job in service finishes. The waiting time of class k depends only on classes 1..k
    and on the total load, which is why giving one class priority costs the others nothing until the
    system is busy — and then costs them a great deal.
    """
    lam = np.asarray(arrival_rates, float).ravel()
    mu = np.asarray(service_rates, float).ravel()
    if len(lam) != len(mu):
        raise ValueError("One service rate per class, please.")
    c = int(servers)
    k = len(lam)
    rho_i = lam / (mu * c)
    rho = float(rho_i.sum())
    if rho >= 1 - 1e-12:
        raise ValueError(f"The total utilisation is {rho:.4f}; the system is unstable.")
    # Cobham's formula for the non-preemptive M/M/c priority queue
    rows = []
    cum = 0.0
    # Cobham's result writes every class's wait in terms of one quantity: the delay an arrival would face
    # if no class had priority, scaled by (1 − ρ). Taking it from the pooled result keeps the two
    # consistent, so that Kleinrock's conservation law holds exactly — see the check below.
    base = mmc(float(lam.sum()), float(lam.sum() / (lam / mu).sum()), c)
    W0 = base.Wq * (1 - rho)
    for i in range(k):
        prev = cum
        cum += rho_i[i]
        wq = W0 / ((1 - prev) * (1 - cum)) if not preemptive else \
            (W0 / ((1 - prev) * (1 - cum)) + (1 / mu[i]) * prev / (1 - prev))
        rows.append({"class": i + 1, "λ": lam[i], "μ": mu[i], "ρ class": rho_i[i],
                     "ρ up to this class": cum, "Wq": wq, "W": wq + 1 / mu[i],
                     "Lq": lam[i] * wq, "L": lam[i] * (wq + 1 / mu[i])})
    t = pd.DataFrame(rows)
    pooled = mmc(float(lam.sum()), float(lam.sum() / (lam / mu).sum()), c)
    t["Wq without priority"] = pooled.Wq
    t["gain from priority"] = pooled.Wq - t["Wq"]
    # Kleinrock's conservation law: the work-weighted mean wait, Σ ρᵢ·Wqᵢ, is the same under every
    # non-preemptive discipline, priority or not. Note that it is ρ that weights it, not λ: when the
    # classes have different service times the λ-weighted mean wait does change, and saying otherwise is
    # a common error. The two coincide only when every class is served at the same rate.
    conserved = float((rho_i * t["Wq"].to_numpy(float)).sum())
    pooled_work = float(rho * pooled.Wq)
    gap = abs(conserved - pooled_work)
    lam_mean = float((lam * t["Wq"].to_numpy(float)).sum() / lam.sum())
    same_service = bool(np.ptp(mu) <= 1e-12)
    note = [f"The system is {100 * rho:.2f}% utilised. Class 1 waits {t['Wq'].iloc[0]:.4f} "
            f"against {pooled.Wq:.4f} if every class were treated alike, while class {k} waits "
            f"{t['Wq'].iloc[-1]:.4f}.",
            "Priority moves waiting from one class to another; it does not reduce the total work waiting "
            f"in the system. Kleinrock's conservation law puts a figure on that: Σ ρᵢ·Wqᵢ = "
            f"{conserved:.6f} here, and {pooled_work:.6f} under first-come-first-served — the same number "
            f"to within {gap:.2e}, whatever order the classes are served in. So priority is worth having "
            "only when one class's time is genuinely worth more than another's."]
    if not same_service:
        best = np.argsort(-mu)                       # shortest expected service first: the μ-rule
        ideal = (priority(lam[best], mu[best], servers=c, preemptive=preemptive)["mean wait per customer"]
                 if list(best) != list(range(k)) else lam_mean)
        order = ", ".join(f"class {i + 1}" for i in best)
        note.append("The quantity the law preserves is weighted by ρ, the work each class brings, not by "
                    "λ, the number of arrivals. Because the classes here are served at different rates, "
                    f"the plain average wait per customer does change: {lam_mean:.4f} under this priority "
                    f"order against {pooled.Wq:.4f} without any priority. The order that makes that "
                    f"average as small as possible serves the quickest class first — {order}, giving "
                    f"{ideal:.4f} — which is the μ-rule, or shortest expected service first. Any other "
                    "order, this one included, trades that efficiency for whatever the ranking is "
                    "meant to protect, and the trade should be stated rather than assumed.")
    return {"table": t, "total utilisation": rho, "pooled": pooled, "W0": W0,
            "conserved (Σ ρᵢ·Wqᵢ)": conserved, "conserved under FCFS (ρ·Wq)": pooled_work,
            "mean wait per customer": lam_mean, "mean wait per customer, FCFS": float(pooled.Wq),
            "note": note}


def erlang_b(load: float, servers: int) -> float:
    """Erlang B: the probability a call is blocked when there is no queue at all (loss system).

    Computed by the recursion B(0, a) = 1, B(c, a) = aB(c−1, a)/(c + aB(c−1, a)), which cannot overflow
    however large c is — the direct formula overflows at about c = 170.
    """
    a = float(load)
    b = 1.0
    for i in range(1, int(servers) + 1):
        b = a * b / (i + a * b)
    return float(b)


def erlang_c(load: float, servers: int) -> float:
    """Erlang C: the probability of having to wait in an M/M/c queue, from Erlang B."""
    a, c = float(load), int(servers)
    if a >= c:
        return 1.0
    b = erlang_b(a, c)
    return float(b / (1 - (a / c) * (1 - b)))


# =====================================================================  the economics of capacity
def optimal_servers(arrival: float, service: float, wait_cost: float, server_cost: float,
                    max_servers: int = 40, capacity: int = None, in_system: bool = True,
                    target_wq: float = None, target_pwait: float = None) -> dict:
    """How many servers to provide: the total of waiting cost and service cost.

    The waiting cost is the value of customers' time — Cw·L if they are your own staff or machines, Cw·Lq
    if only the queue matters — and the service cost is Cs per server. The total is U-shaped, and the
    answer is usually at a utilisation well below what intuition suggests.
    """
    lam, mu = float(arrival), float(service)
    rows = []
    cmin = max(1, int(np.ceil(lam / mu)))
    for c in range(1, int(max_servers) + 1):
        try:
            q = mmck(lam, mu, c, capacity) if capacity is not None else mmc(lam, mu, c)
        except ValueError:
            continue
        if not q.stable:
            rows.append({"servers": c, "stable": False, "ρ": q.rho, "L": np.nan, "Lq": np.nan,
                         "W": np.nan, "Wq": np.nan, "P(wait)": np.nan,
                         "waiting cost": np.nan, "service cost": float(server_cost) * c,
                         "total cost": np.nan})
            continue
        waiting = float(wait_cost) * (q.L if in_system else q.Lq)
        serving = float(server_cost) * c
        rows.append({"servers": c, "stable": True, "ρ": q.rho, "L": q.L, "Lq": q.Lq, "W": q.W,
                     "Wq": q.Wq, "P(wait)": q.extras.get("Erlang C: P(wait)",
                                                         q.extras.get("P(wait)", np.nan)),
                     "waiting cost": waiting, "service cost": serving,
                     "total cost": waiting + serving})
    t = pd.DataFrame(rows)
    ok = t[t["stable"]]
    best = int(ok.loc[ok["total cost"].idxmin(), "servers"]) if len(ok) else cmin
    out = {"table": t, "servers": best,
           "total cost": float(ok["total cost"].min()) if len(ok) else np.nan,
           "minimum for stability": cmin}
    note = [f"At least {cmin} server(s) are needed for stability. The cheapest number is {best}, where "
            f"the total of waiting and service cost is {out['total cost']:,.2f} and each server is busy "
            f"{100 * float(ok.loc[ok['servers'] == best, 'ρ'].iloc[0]):.1f}% of the time."]
    if target_wq is not None:
        meet = ok[ok["Wq"] <= float(target_wq)]
        out["servers for target Wq"] = int(meet["servers"].min()) if len(meet) else None
        note.append(f"To hold the average wait at or below {target_wq:g} takes "
                    + (f"{out['servers for target Wq']} server(s)." if len(meet) else
                       "more servers than were examined."))
    if target_pwait is not None:
        meet = ok[ok["P(wait)"] <= float(target_pwait)]
        out["servers for target P(wait)"] = int(meet["servers"].min()) if len(meet) else None
        note.append(f"To keep the chance of waiting at or below {100 * target_pwait:g}% takes "
                    + (f"{out['servers for target P(wait)']} server(s)." if len(meet) else
                       "more servers than were examined."))
    out["note"] = note
    return out


def _positive(lam, mu):
    if lam <= 0 or mu <= 0:
        raise ValueError("The arrival and service rates must both be positive.")


def _unstable(model, lam, mu, c, rho) -> Queue:
    q = Queue(model, lam, mu, c, rho, 0.0, np.inf, np.inf, np.inf, np.inf, False,
              {"offered load a = λ/μ": lam / mu})
    q.note = [f"The system is unstable: ρ = {rho:.4f} ≥ 1, so arrivals come at least as fast as they can "
              f"be served and the queue grows without limit. At least {int(np.ceil(lam / mu))} server(s) "
              "are needed, and more than that for a queue of workable length — at ρ just under 1 the "
              "waiting is finite but enormous."]
    return q


# =====================================================================  discrete-event simulation
def simulate(arrival: float, service: float, servers: int = 1, capacity: int = None,
             n: int = 20000, seed: int = 20250, service_dist: str = "exponential",
             service_sd: float = None, warmup: float = 0.1) -> dict:
    """Simulate the queue customer by customer, as a check on the formulas and for what they cannot give.

    The analytic results are long-run averages. The simulation gives the distribution of the wait — the
    percentiles, which is what a service standard is written against — and the queue over time.
    """
    rng = np.random.default_rng(int(seed))
    lam, mu, c = float(arrival), float(service), int(servers)
    _positive(lam, mu)
    k = int(n)
    gaps = rng.exponential(1 / lam, k)
    arrive = np.cumsum(gaps)
    if service_dist == "exponential":
        dur = rng.exponential(1 / mu, k)
    elif service_dist == "constant":
        dur = np.full(k, 1 / mu)
    elif service_dist == "normal":
        sd = (service_sd if service_sd is not None else 0.25 / mu)
        dur = np.clip(rng.normal(1 / mu, sd, k), 1e-9, None)
    elif service_dist == "lognormal":
        sd = (service_sd if service_sd is not None else 1 / mu)
        var = sd ** 2
        m = 1 / mu
        sig = np.sqrt(np.log(1 + var / m ** 2))
        dur = rng.lognormal(np.log(m) - sig ** 2 / 2, sig, k)
    else:
        raise ValueError("The service distribution must be exponential, constant, normal or lognormal.")
    free = np.zeros(c)                                         # when each server next becomes free
    start = np.empty(k)
    finish = np.empty(k)
    lost = np.zeros(k, bool)
    in_system_at = []
    for i in range(k):
        t = arrive[i]
        if capacity is not None:
            # how many are present at t: those who arrived, were not lost, and have not finished
            busy = int(np.sum(free > t + 1e-15))
            waiting = 0
            if i > 0:
                waiting = int(np.sum((start[:i] > t) & (~lost[:i])))
            if busy + waiting >= int(capacity):
                lost[i] = True
                start[i] = finish[i] = t
                continue
        j = int(np.argmin(free))
        start[i] = max(t, free[j])
        finish[i] = start[i] + dur[i]
        free[j] = finish[i]
        in_system_at.append((t, 1))
        in_system_at.append((finish[i], -1))
    keep = ~lost
    cut = float(np.quantile(arrive, warmup)) if warmup else 0.0
    sel = keep & (arrive >= cut)
    wq = start[sel] - arrive[sel]
    w = finish[sel] - arrive[sel]
    span = float(arrive[sel].max() - arrive[sel].min()) if sel.sum() > 1 else 1.0
    lam_eff = float(sel.sum()) / max(span, TOL)
    ev = sorted(in_system_at)
    tt = np.array([e[0] for e in ev])
    cnt = np.cumsum([e[1] for e in ev])
    dt = np.diff(np.r_[tt, tt[-1]])
    live = tt >= cut
    L_sim = float(np.sum(cnt[live] * dt[live]) / max(np.sum(dt[live]), TOL))
    busy_time = float(np.sum(np.minimum(cnt[live], c) * dt[live]))
    out = {"model": f"simulated M/{service_dist[:1].upper()}/{c}" + (f"/{capacity}" if capacity else ""),
           "customers": int(sel.sum()), "lost": int(lost.sum()),
           "loss fraction": float(lost.mean()),
           "effective arrival rate": lam_eff,
           "Wq": float(wq.mean()), "W": float(w.mean()),
           "Lq": float(lam_eff * wq.mean()), "L": L_sim,
           "L (from the time average)": L_sim,
           "utilisation": busy_time / max(np.sum(dt[live]), TOL) / c,
           "P(wait)": float((wq > 1e-12).mean()),
           "percentiles of Wq": {f"P{q}": float(np.percentile(wq, q))
                                 for q in (50, 75, 90, 95, 99)},
           "percentiles of W": {f"P{q}": float(np.percentile(w, q)) for q in (50, 75, 90, 95, 99)},
           "waits": wq, "times": w,
           "queue over time": pd.DataFrame({"time": tt[live], "in the system": cnt[live]})}
    out["note"] = [
        f"{out['customers']:,} customers after a warm-up of the first {100 * warmup:.0f}%. The average "
        f"wait is {out['Wq']:.4f}, but half of them wait at most "
        f"{out['percentiles of Wq']['P50']:.4f} and one in twenty waits more than "
        f"{out['percentiles of Wq']['P95']:.4f}.",
        "The median wait is well below the mean because the distribution is skewed: a service standard "
        "written on the average will be missed far more often than the average suggests."]
    return out


def compare_with_formula(arrival: float, service: float, servers: int = 1, capacity: int = None,
                         n: int = 40000, seed: int = 20250) -> pd.DataFrame:
    """The analytic result beside the simulated one, which is how the formulas are checked."""
    q = (mmck(arrival, service, servers, capacity) if capacity is not None
         else (mm1(arrival, service) if servers == 1 else mmc(arrival, service, servers)))
    s = simulate(arrival, service, servers, capacity, n=n, seed=seed)
    rows = [("L", q.L, s["L"]), ("Lq", q.Lq, s["Lq"]), ("W", q.W, s["W"]), ("Wq", q.Wq, s["Wq"]),
            ("utilisation", q.rho, s["utilisation"])]
    if capacity is not None:
        rows.append(("loss fraction", q.extras["loss fraction"], s["loss fraction"]))
    t = pd.DataFrame(rows, columns=["measure", "formula", "simulated"])
    t["difference"] = t["simulated"] - t["formula"]
    t["relative"] = t["difference"] / t["formula"].replace(0, np.nan)
    return t
