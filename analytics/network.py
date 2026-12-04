# ==========================================
# Aetheris Research - v2.0 networks and project management
# ==========================================
"""Network models and project scheduling.

Shortest path by Dijkstra and by Floyd-Warshall, the minimum spanning tree by Prim and by Kruskal, maximum
flow by Ford-Fulkerson with the minimum cut that proves it, and minimum-cost flow. Then the project side:
the critical path with every float, PERT with the probability of finishing by a date, crashing as a
time-cost trade-off, resource loading and levelling, and a Monte Carlo of the schedule.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import linprog

INF = float("inf")


# =====================================================================  building a graph
@dataclass
class Graph:
    nodes: list
    edges: pd.DataFrame                          # from, to, weight, capacity
    directed: bool

    def matrix(self, field_: str = "weight") -> pd.DataFrame:
        k = len(self.nodes)
        M = np.full((k, k), INF)
        np.fill_diagonal(M, 0.0)
        idx = {n: i for i, n in enumerate(self.nodes)}
        for _, e in self.edges.iterrows():
            i, j = idx[e["from"]], idx[e["to"]]
            w = float(e[field_])
            M[i, j] = min(M[i, j], w)
            if not self.directed:
                M[j, i] = min(M[j, i], w)
        return pd.DataFrame(M, index=self.nodes, columns=self.nodes)


def graph(edges, directed: bool = True, nodes=None) -> Graph:
    """Build a graph from a table or a list of (from, to, weight) — or (from, to, weight, capacity)."""
    if isinstance(edges, pd.DataFrame):
        d = edges.copy()
        cols = {c.lower().strip(): c for c in d.columns}
        ren = {}
        for want, alts in (("from", ("from", "source", "tail", "i", "u", "start")),
                           ("to", ("to", "target", "head", "j", "v", "end")),
                           ("weight", ("weight", "cost", "distance", "length", "time", "w")),
                           ("capacity", ("capacity", "cap", "flow", "upper"))):
            for a in alts:
                if a in cols:
                    ren[cols[a]] = want
                    break
        d = d.rename(columns=ren)
    else:
        rows = [list(e) for e in edges]
        width = max(len(r) for r in rows)
        names = ["from", "to", "weight", "capacity"][:width]
        d = pd.DataFrame(rows, columns=names)
    if "from" not in d or "to" not in d:
        raise ValueError("The edge table needs a 'from' and a 'to' column.")
    if "weight" not in d:
        d["weight"] = 1.0
    if "capacity" not in d:
        d["capacity"] = d["weight"]
    d["from"] = d["from"].astype(str)
    d["to"] = d["to"].astype(str)
    d["weight"] = pd.to_numeric(d["weight"], errors="coerce")
    d["capacity"] = pd.to_numeric(d["capacity"], errors="coerce").fillna(d["weight"])
    if d["weight"].isna().any():
        raise ValueError("Every edge needs a numeric weight.")
    nd = list(dict.fromkeys(list(nodes) if nodes is not None
                            else list(d["from"]) + list(d["to"])))
    return Graph([str(n) for n in nd], d.reset_index(drop=True), directed)


# =====================================================================  shortest path
def dijkstra(g: Graph, source: str, target: str = None) -> dict:
    """Dijkstra's algorithm, recording the label of every node at each pass.

    It requires non-negative weights: the argument that a settled label is final rests on it, and with a
    negative edge the algorithm can settle a node too early. Bellman-Ford is used instead when one is found.
    """
    if (g.edges["weight"] < 0).any():
        return bellman_ford(g, source, target)
    idx = {n: i for i, n in enumerate(g.nodes)}
    if source not in idx:
        raise ValueError(f"{source!r} is not a node of this graph.")
    k = len(g.nodes)
    adj = [[] for _ in range(k)]
    for _, e in g.edges.iterrows():
        adj[idx[e["from"]]].append((idx[e["to"]], float(e["weight"])))
        if not g.directed:
            adj[idx[e["to"]]].append((idx[e["from"]], float(e["weight"])))
    dist = np.full(k, INF)
    prev = [None] * k
    dist[idx[source]] = 0.0
    settled = np.zeros(k, bool)
    steps = []
    while not settled.all():
        open_ = np.where(~settled & np.isfinite(dist))[0]
        if not len(open_):
            break
        u = int(open_[np.argmin(dist[open_])])
        settled[u] = True
        steps.append({"pass": len(steps) + 1, "settled": g.nodes[u], "its distance": float(dist[u]),
                      "labels": {g.nodes[i]: (float(dist[i]) if np.isfinite(dist[i]) else None)
                                 for i in range(k)},
                      "still open": [g.nodes[i] for i in range(k) if not settled[i]]})
        for v, w in adj[u]:
            if not settled[v] and dist[u] + w < dist[v] - 1e-12:
                dist[v] = dist[u] + w
                prev[v] = u
    table = pd.DataFrame({"node": g.nodes, "distance": dist,
                          "previous": [g.nodes[p] if p is not None else "" for p in prev],
                          "reachable": np.isfinite(dist)})
    out = {"table": table, "steps": pd.DataFrame(steps), "distance": dict(zip(g.nodes, dist)),
           "method": "Dijkstra"}
    if target is not None:
        out["path"], out["length"] = _trace(g, prev, idx, source, target, dist)
    return out


def bellman_ford(g: Graph, source: str, target: str = None) -> dict:
    """Bellman-Ford, which tolerates negative weights and detects a negative cycle."""
    idx = {n: i for i, n in enumerate(g.nodes)}
    k = len(g.nodes)
    dist = np.full(k, INF)
    dist[idx[source]] = 0.0
    prev = [None] * k
    arcs = [(idx[e["from"]], idx[e["to"]], float(e["weight"])) for _, e in g.edges.iterrows()]
    if not g.directed:
        arcs += [(j, i, w) for i, j, w in arcs]
    steps = []
    for it in range(k - 1):
        changed = False
        for u, v, w in arcs:
            if np.isfinite(dist[u]) and dist[u] + w < dist[v] - 1e-12:
                dist[v] = dist[u] + w
                prev[v] = u
                changed = True
        steps.append({"pass": it + 1,
                      "labels": {g.nodes[i]: (float(dist[i]) if np.isfinite(dist[i]) else None)
                                 for i in range(k)}, "changed": changed})
        if not changed:
            break
    negative = any(np.isfinite(dist[u]) and dist[u] + w < dist[v] - 1e-9 for u, v, w in arcs)
    table = pd.DataFrame({"node": g.nodes, "distance": dist,
                          "previous": [g.nodes[p] if p is not None else "" for p in prev],
                          "reachable": np.isfinite(dist)})
    out = {"table": table, "steps": pd.DataFrame(steps), "distance": dict(zip(g.nodes, dist)),
           "method": "Bellman-Ford", "negative cycle": negative,
           "note": (["A negative cycle was found, so no shortest path exists: going round the cycle "
                     "again always lowers the total."] if negative else
                    ["Negative weights are present, so Bellman-Ford was used in place of Dijkstra."])}
    if target is not None:
        out["path"], out["length"] = _trace(g, prev, idx, source, target, dist)
    return out


def _trace(g, prev, idx, source, target, dist):
    if target not in idx or not np.isfinite(dist[idx[target]]):
        return [], INF
    path, cur = [], idx[target]
    while cur is not None:
        path.append(g.nodes[cur])
        cur = prev[cur]
    return path[::-1], float(dist[idx[target]])


def floyd_warshall(g: Graph) -> dict:
    """Every shortest path at once, by allowing one intermediate node at a time."""
    M = g.matrix("weight").to_numpy(float).copy()
    k = M.shape[0]
    nxt = np.full((k, k), -1)
    for i in range(k):
        for j in range(k):
            if i != j and np.isfinite(M[i, j]):
                nxt[i, j] = j
    rounds = []
    for m in range(k):
        better = M[:, [m]] + M[[m], :] < M - 1e-12
        np.fill_diagonal(better, False)
        M = np.where(better, M[:, [m]] + M[[m], :], M)
        nxt = np.where(better, nxt[:, [m]], nxt)
        rounds.append({"through": g.nodes[m], "improved": int(better.sum()),
                       "matrix": pd.DataFrame(M.copy(), index=g.nodes, columns=g.nodes)})
    neg = bool(np.any(np.diag(M) < -1e-9))
    return {"distance": pd.DataFrame(M, index=g.nodes, columns=g.nodes),
            "next": pd.DataFrame(nxt, index=g.nodes, columns=g.nodes),
            "rounds": rounds, "negative cycle": neg,
            "note": (["A negative value on the diagonal means a negative cycle: a node can reach itself "
                      "at a negative cost."] if neg else [])}


def path_between(fw: dict, nodes: list, a: str, b: str) -> list:
    nxt = fw["next"]
    if a not in nxt.index or b not in nxt.columns or nxt.loc[a, b] < 0:
        return []
    out, cur = [a], a
    while cur != b:
        j = int(nxt.loc[cur, b])
        cur = nodes[j]
        out.append(cur)
        if len(out) > len(nodes) + 1:
            return []
    return out


# =====================================================================  minimum spanning tree
def prim(g: Graph, start: str = None) -> dict:
    """Grow a tree one cheapest edge at a time from a starting node."""
    nodes = g.nodes
    idx = {n: i for i, n in enumerate(nodes)}
    M = g.matrix("weight").to_numpy(float).copy()
    if g.directed:
        M = np.minimum(M, M.T)                                 # a tree has no direction
    k = len(nodes)
    inside = np.zeros(k, bool)
    s = idx[start] if start else 0
    inside[s] = True
    chosen, steps = [], []
    while inside.sum() < k:
        best = None
        for i in np.where(inside)[0]:
            for j in np.where(~inside)[0]:
                if np.isfinite(M[i, j]) and (best is None or M[i, j] < M[best[0], best[1]]):
                    best = (i, j)
        if best is None:
            break
        i, j = best
        inside[j] = True
        chosen.append((nodes[i], nodes[j], float(M[i, j])))
        steps.append({"step": len(steps) + 1, "edge": f"{nodes[i]} — {nodes[j]}", "weight": float(M[i, j]),
                      "reason": "the cheapest edge leaving the tree",
                      "tree so far": ", ".join(nodes[x] for x in np.where(inside)[0]),
                      "running total": float(sum(w for _, _, w in chosen))})
    return {"edges": pd.DataFrame(chosen, columns=["from", "to", "weight"]),
            "total": float(sum(w for _, _, w in chosen)), "steps": pd.DataFrame(steps),
            "connected": bool(inside.all()), "method": "Prim"}


def kruskal(g: Graph) -> dict:
    """Take the cheapest edge anywhere that does not close a cycle. Prim and Kruskal reach the same total —
    and the same tree when no two edges tie — by two different routes."""
    nodes = g.nodes
    idx = {n: i for i, n in enumerate(nodes)}
    seen = {}
    for _, e in g.edges.iterrows():
        a, b = idx[e["from"]], idx[e["to"]]
        key = (min(a, b), max(a, b))
        w = float(e["weight"])
        if key not in seen or w < seen[key]:
            seen[key] = w
    arcs = sorted(((w, a, b) for (a, b), w in seen.items()))
    parent = list(range(len(nodes)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    chosen, steps = [], []
    for w, a, b in arcs:
        ra, rb = find(a), find(b)
        if ra == rb:
            steps.append({"step": len(steps) + 1, "edge": f"{nodes[a]} — {nodes[b]}", "weight": w,
                          "taken": False, "reason": "rejected: it would close a cycle",
                          "running total": float(sum(x for _, _, x in chosen))})
            continue
        parent[ra] = rb
        chosen.append((nodes[a], nodes[b], w))
        steps.append({"step": len(steps) + 1, "edge": f"{nodes[a]} — {nodes[b]}", "weight": w,
                      "taken": True, "reason": "accepted: it joins two separate pieces",
                      "running total": float(sum(x for _, _, x in chosen))})
        if len(chosen) == len(nodes) - 1:
            break
    return {"edges": pd.DataFrame(chosen, columns=["from", "to", "weight"]),
            "total": float(sum(w for _, _, w in chosen)), "steps": pd.DataFrame(steps),
            "connected": len(chosen) == len(nodes) - 1, "method": "Kruskal"}


# =====================================================================  maximum flow and minimum cut
def max_flow(g: Graph, source: str, sink: str) -> dict:
    """Ford-Fulkerson with breadth-first augmenting paths (Edmonds-Karp), keeping each path.

    The minimum cut is read off the final residual graph: the nodes still reachable from the source, and
    those not. Its capacity equals the maximum flow — the max-flow min-cut theorem, which is what makes the
    answer verifiable by hand.
    """
    idx = {n: i for i, n in enumerate(g.nodes)}
    if source not in idx or sink not in idx:
        raise ValueError("The source and the sink must both be nodes of the graph.")
    k = len(g.nodes)
    cap = np.zeros((k, k))
    for _, e in g.edges.iterrows():
        i, j = idx[e["from"]], idx[e["to"]]
        cap[i, j] += float(e["capacity"])
        if not g.directed:
            cap[j, i] += float(e["capacity"])
    res = cap.copy()
    s, t = idx[source], idx[sink]
    total, paths = 0.0, []
    while True:
        prev = [-1] * k
        prev[s] = s
        queue = [s]
        while queue and prev[t] < 0:
            u = queue.pop(0)
            for v in range(k):
                if prev[v] < 0 and res[u, v] > 1e-12:
                    prev[v] = u
                    queue.append(v)
        if prev[t] < 0:
            break
        path, v = [t], t
        while v != s:
            v = prev[v]
            path.append(v)
        path = path[::-1]
        bottleneck = min(res[path[i], path[i + 1]] for i in range(len(path) - 1))
        for i in range(len(path) - 1):
            res[path[i], path[i + 1]] -= bottleneck
            res[path[i + 1], path[i]] += bottleneck
        total += bottleneck
        paths.append({"augmentation": len(paths) + 1,
                      "path": " → ".join(g.nodes[p] for p in path),
                      "bottleneck": float(bottleneck),
                      "saturated arc": " → ".join(
                          g.nodes[path[i]] + "–" + g.nodes[path[i + 1]]
                          for i in range(len(path) - 1)
                          if abs(res[path[i], path[i + 1]]) < 1e-12),
                      "flow so far": float(total)})
    reach = np.zeros(k, bool)
    reach[s] = True
    queue = [s]
    while queue:
        u = queue.pop(0)
        for v in range(k):
            if not reach[v] and res[u, v] > 1e-12:
                reach[v] = True
                queue.append(v)
    cut = [{"from": g.nodes[i], "to": g.nodes[j], "capacity": float(cap[i, j])}
           for i in range(k) for j in range(k) if reach[i] and not reach[j] and cap[i, j] > 1e-12]
    flow = cap - res
    flow = np.where(flow > 1e-12, flow, 0.0)
    arcs = [{"from": g.nodes[i], "to": g.nodes[j], "capacity": float(cap[i, j]),
             "flow": float(flow[i, j]), "spare": float(cap[i, j] - flow[i, j]),
             "saturated": bool(cap[i, j] - flow[i, j] < 1e-12)}
            for i in range(k) for j in range(k) if cap[i, j] > 1e-12]
    cut_cap = float(sum(c["capacity"] for c in cut))
    return {"value": float(total), "paths": pd.DataFrame(paths),
            "arcs": pd.DataFrame(arcs), "cut": pd.DataFrame(cut), "cut capacity": cut_cap,
            "source side": [g.nodes[i] for i in range(k) if reach[i]],
            "sink side": [g.nodes[i] for i in range(k) if not reach[i]],
            "flow matrix": pd.DataFrame(flow, index=g.nodes, columns=g.nodes),
            "verified": bool(abs(cut_cap - total) < 1e-7),
            "note": [f"The maximum flow is {total:g} and the minimum cut has the same capacity, which "
                     "proves no larger flow exists: the cut names the arcs that have to be widened to "
                     "move more."]}


def min_cost_flow(g: Graph, supply: dict) -> dict:
    """Send the required flow at least cost, respecting each arc's capacity.

    `supply` is positive at a source and negative at a sink; the values must sum to zero.
    """
    idx = {n: i for i, n in enumerate(g.nodes)}
    k, e = len(g.nodes), len(g.edges)
    bal = np.zeros(k)
    for nm, v in supply.items():
        if str(nm) not in idx:
            raise ValueError(f"{nm!r} is not a node of this graph.")
        bal[idx[str(nm)]] += float(v)
    if abs(bal.sum()) > 1e-7:
        raise ValueError(f"Supply and demand must balance; they differ by {bal.sum():g}.")
    A = np.zeros((k, e))
    for col, (_, row) in enumerate(g.edges.iterrows()):
        A[idx[row["from"]], col] += 1.0
        A[idx[row["to"]], col] -= 1.0
    r = linprog(g.edges["weight"].to_numpy(float), A_eq=A, b_eq=bal,
                bounds=[(0, float(c)) for c in g.edges["capacity"]], method="highs")
    if r.status != 0:
        return {"status": "infeasible", "note": ["The required flow cannot be sent within these "
                                                 "capacities."]}
    x = np.asarray(r.x, float)
    arcs = g.edges.copy()
    arcs["flow"] = x
    arcs["cost"] = x * arcs["weight"]
    arcs["spare"] = arcs["capacity"] - x
    arcs["saturated"] = arcs["spare"] < 1e-9
    duals = -np.asarray(r.eqlin.marginals, float) if hasattr(r, "eqlin") else np.zeros(k)
    return {"status": "optimal", "total": float(r.fun), "arcs": arcs,
            "node prices": pd.DataFrame({"node": g.nodes, "supply": bal, "price": duals}),
            "note": [f"The cheapest way to move the flow costs {r.fun:g}. A node's price is what one more "
                     "unit entering there would cost, so the difference between two prices is what a new "
                     "arc between them would have to beat."]}


# =====================================================================  project scheduling: CPM and PERT
@dataclass
class Project:
    activities: pd.DataFrame
    schedule: pd.DataFrame
    duration: float
    critical: list
    paths: pd.DataFrame
    pert: dict
    note: list = field(default_factory=list)


def _activity_table(activities) -> pd.DataFrame:
    """Read a table of activities with their predecessors, in any of the usual column spellings."""
    d = pd.DataFrame(activities).copy()
    cols = {str(c).lower().strip(): c for c in d.columns}
    ren = {}
    for want, alts in (("activity", ("activity", "task", "id", "name", "code", "النشاط")),
                       ("duration", ("duration", "time", "days", "weeks", "d", "المدة")),
                       ("predecessors", ("predecessors", "predecessor", "preceding", "pred", "depends on",
                                         "السابق", "السوابق")),
                       ("optimistic", ("optimistic", "a", "o", "متفائل")),
                       ("most likely", ("most likely", "m", "likely", "mode", "الأكثر")),
                       ("pessimistic", ("pessimistic", "b", "p", "متشائم")),
                       ("resource", ("resource", "resources", "crew", "labour", "workers", "الموارد")),
                       ("cost", ("cost", "normal cost", "التكلفة")),
                       ("crash duration", ("crash duration", "crash time", "crashed duration")),
                       ("crash cost", ("crash cost", "crashed cost"))):
        for a in alts:
            if a in cols:
                ren[cols[a]] = want
                break
    d = d.rename(columns=ren)
    if "activity" not in d:
        raise ValueError("The activity table needs an 'activity' column.")
    d["activity"] = d["activity"].astype(str).str.strip()
    if "duration" not in d:
        if {"optimistic", "most likely", "pessimistic"} <= set(d.columns):
            d["duration"] = (d["optimistic"] + 4 * d["most likely"] + d["pessimistic"]) / 6
        else:
            raise ValueError("Give either a 'duration' or the three PERT estimates.")
    d["duration"] = pd.to_numeric(d["duration"], errors="coerce")
    if d["duration"].isna().any():
        raise ValueError("Every activity needs a numeric duration.")
    if "predecessors" not in d:
        d["predecessors"] = ""
    d["predecessors"] = d["predecessors"].fillna("").astype(str)
    known = set(d["activity"])
    preds = []
    for _, r in d.iterrows():
        ps = [p.strip() for p in str(r["predecessors"]).replace(";", ",").replace("+", ",").split(",")
              if p.strip() and p.strip().lower() not in ("-", "none", "nan", "–", "—")]
        bad = [p for p in ps if p not in known]
        if bad:
            raise ValueError(f"Activity {r['activity']} lists a predecessor that is not in the table: "
                             + ", ".join(bad))
        preds.append(ps)
    d["pred list"] = preds
    return d.reset_index(drop=True)


def critical_path(activities, target: float = None, confidence: float = 0.95) -> Project:
    """The forward and backward pass: earliest and latest times, the floats, and the critical path.

    An activity's total float is how long it can slip without delaying the project; its free float is how
    long it can slip without delaying any following activity. An activity on the critical path has no float
    at all, which is why the project's duration is exactly the length of the longest path through it.
    """
    d = _activity_table(activities)
    k = len(d)
    idx = {a: i for i, a in enumerate(d["activity"])}
    succ = [[] for _ in range(k)]
    for i, ps in enumerate(d["pred list"]):
        for p in ps:
            succ[idx[p]].append(i)
    order = _toposort(d["pred list"], idx, k, d["activity"].tolist())
    dur = d["duration"].to_numpy(float)
    es = np.zeros(k)
    for i in order:
        ps = [idx[p] for p in d["pred list"].iloc[i]]
        es[i] = max((es[p] + dur[p] for p in ps), default=0.0)
    ef = es + dur
    T = float(ef.max()) if k else 0.0
    lf = np.full(k, T)
    for i in reversed(order):
        if succ[i]:
            lf[i] = min(lf[s] - dur[s] for s in succ[i])
    ls = lf - dur
    total_float = ls - es
    free_float = np.array([
        (min(es[s] for s in succ[i]) - ef[i]) if succ[i] else (T - ef[i]) for i in range(k)])
    sched = pd.DataFrame({
        "activity": d["activity"], "duration": dur,
        "predecessors": [", ".join(p) if p else "—" for p in d["pred list"]],
        "ES": es, "EF": ef, "LS": ls, "LF": lf,
        "total float": np.round(total_float, 10), "free float": np.round(free_float, 10),
        "critical": np.abs(total_float) < 1e-9})
    crit = sched.loc[sched["critical"], "activity"].tolist()
    paths = _all_paths(d, idx, succ, dur, T)
    note = [f"The project takes {T:g} and the critical path runs "
            + " → ".join(paths.iloc[0]["path"].split(" → ")) + ". "
            "Delay any activity on it and the whole project slips by the same amount."]
    if len(paths) > 1 and abs(paths.iloc[1]["length"] - T) < 1e-9:
        note.append(f"{int((np.abs(paths['length'] - T) < 1e-9).sum())} paths are critical at once, so "
                    "there is more than one way for the project to be late and shortening one path alone "
                    "will not help.")
    near = paths[(paths["length"] < T - 1e-9) & (paths["length"] >= 0.9 * T)]
    if len(near):
        note.append(f"{len(near)} path(s) are within a tenth of the critical length, so a modest slip "
                    "elsewhere would make them critical too; they are worth watching.")
    pert = pert_analysis(d, sched, paths, target, confidence) if {"optimistic", "most likely",
                                                                  "pessimistic"} <= set(d.columns) else {}
    if pert and abs(pert["duration"] - T) > 1e-6:
        note.append(f"The stated durations give {T:g} while the three-point estimates give "
                    f"{pert['duration']:g}. The PERT tab uses its own expected durations, as it must; the "
                    "schedule above uses the durations in the table.")
    return Project(d, sched, T, crit, paths, pert, note)


def _toposort(pred_lists, idx, k, names) -> list:
    indeg = np.zeros(k, int)
    for i, ps in enumerate(pred_lists):
        indeg[i] = len(ps)
    succ = [[] for _ in range(k)]
    for i, ps in enumerate(pred_lists):
        for p in ps:
            succ[idx[p]].append(i)
    queue = [i for i in range(k) if indeg[i] == 0]
    order = []
    while queue:
        u = queue.pop(0)
        order.append(u)
        for v in succ[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                queue.append(v)
    if len(order) != k:
        stuck = [names[i] for i in range(k) if i not in order]
        raise ValueError("The precedence relations contain a cycle, so no schedule exists. Activities "
                         "involved: " + ", ".join(stuck))
    return order


def _all_paths(d, idx, succ, dur, T, cap: int = 2000) -> pd.DataFrame:
    """Every path from a start activity to an end activity, with its length."""
    starts = [i for i, ps in enumerate(d["pred list"]) if not ps]
    out = []

    def walk(i, path, length):
        if len(out) >= cap:
            return
        path = path + [i]
        length = length + dur[i]
        if not succ[i]:
            out.append((path, length))
            return
        for s in succ[i]:
            walk(s, path, length)
    for s in starts:
        walk(s, [], 0.0)
    rows = [{"path": " → ".join(d["activity"].iloc[p] for p in path), "length": float(ln),
             "critical": bool(abs(ln - T) < 1e-9), "float": float(T - ln)}
            for path, ln in out]
    return pd.DataFrame(rows).sort_values("length", ascending=False).reset_index(drop=True)


def pert_analysis(d: pd.DataFrame, sched: pd.DataFrame, paths: pd.DataFrame,
                  target: float = None, confidence: float = 0.95) -> dict:
    """PERT: the three-point estimates, the variance of the critical path, and the probability of finishing.

    The expected duration of an activity is (a + 4m + b)/6 and its variance ((b − a)/6)². The project's
    duration is treated as normal with the mean and variance of the critical path, by the central limit
    theorem — which is the assumption to be wary of: it ignores every other path, so when a second path is
    nearly as long the real risk of overrunning is higher than this figure says.
    """
    a = d["optimistic"].to_numpy(float)
    m = d["most likely"].to_numpy(float)
    b = d["pessimistic"].to_numpy(float)
    te = (a + 4 * m + b) / 6
    var = ((b - a) / 6) ** 2
    # PERT schedules on the expected durations. Where the table also carries a `duration` column that
    # differs from (a + 4m + b)/6, the critical path can differ too, so it is recomputed here rather than
    # borrowing the one found at the stated durations.
    own = d[["activity", "predecessors"]].copy()
    own["duration"] = te
    pe_sched = critical_path(own).schedule
    crit_te = pe_sched["critical"].to_numpy()
    est = pd.DataFrame({"activity": d["activity"], "optimistic": a, "most likely": m, "pessimistic": b,
                        "expected tₑ": te, "variance": var, "std dev": np.sqrt(var),
                        "critical": crit_te})
    T = float(pe_sched["EF"].max())
    v_crit = float(est.loc[est["critical"], "variance"].sum())
    sd = float(np.sqrt(v_crit))
    out = {"estimates": est, "duration": T, "variance": v_crit, "std dev": sd}
    if sd > 0:
        out["date for probability"] = {
            f"{int(q * 100)}%": float(T + stats.norm.ppf(q) * sd) for q in (0.5, 0.75, 0.9, 0.95, 0.99)}
        out["target"] = None if target is None else float(target)
        if target is not None:
            z = (float(target) - T) / sd
            out["z"] = float(z)
            out["probability"] = float(stats.norm.cdf(z))
        out["needed for confidence"] = float(T + stats.norm.ppf(confidence) * sd)
        # the same probability over every path, which is the honest version
        rows = []
        for _, r in paths.iterrows():
            acts = [x.strip() for x in r["path"].split("→")]
            sel = est["activity"].isin(acts)
            mu, vv = float(est.loc[sel, "expected tₑ"].sum()), float(est.loc[sel, "variance"].sum())
            s2 = np.sqrt(vv)
            rows.append({"path": r["path"], "expected length": mu, "std dev": s2,
                         "P(≤ target)": (float(stats.norm.cdf((float(target) - mu) / s2))
                                         if (target is not None and s2 > 0) else np.nan)})
        out["by path"] = pd.DataFrame(rows)
        if target is not None and len(rows):
            joint = float(np.prod([r["P(≤ target)"] for r in rows if np.isfinite(r["P(≤ target)"])]))
            out["all paths on time (independent)"] = joint
            out["note"] = [
                f"On the critical path alone the chance of finishing by {float(target):g} is "
                f"{out['probability']:.1%}. Requiring every path to be on time — treating them as "
                f"independent, which overstates the penalty where they share activities — gives "
                f"{joint:.1%}. The truth lies between the two, and the gap is a measure of how much the "
                "textbook PERT figure flatters the schedule."]
    return out


# =====================================================================  crashing: the time-cost trade-off
def crash(activities, target: float = None, budget: float = None,
          curve: bool = True) -> dict:
    """Shorten the project at least cost, as a linear programme.

    Each activity may be shortened from its normal duration to its crash duration at a cost per period of
    (crash cost − normal cost) / (normal duration − crash duration). The programme chooses how much of each
    to buy; the event times are variables and every precedence relation is a constraint, which is why the
    answer automatically respects whichever path becomes critical as the schedule tightens.
    """
    d = _activity_table(activities)
    need = {"crash duration", "crash cost", "cost"}
    if not need <= set(d.columns):
        raise ValueError("Crashing needs a 'cost', a 'crash duration' and a 'crash cost' for each "
                         "activity.")
    base = critical_path(d)
    normal_T, normal_cost = base.duration, float(d["cost"].sum())
    dur = d["duration"].to_numpy(float)
    cdur = pd.to_numeric(d["crash duration"], errors="coerce").to_numpy(float)
    ccost = pd.to_numeric(d["crash cost"], errors="coerce").to_numpy(float)
    ncost = pd.to_numeric(d["cost"], errors="coerce").to_numpy(float)
    max_cut = np.maximum(dur - cdur, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = np.where(max_cut > 1e-12, (ccost - ncost) / np.where(max_cut > 0, max_cut, 1), np.inf)
    rates = pd.DataFrame({"activity": d["activity"], "normal duration": dur, "crash duration": cdur,
                          "normal cost": ncost, "crash cost": ccost,
                          "most it can be cut": max_cut, "cost per period": rate,
                          "critical": base.schedule["critical"].to_numpy()})
    k = len(d)
    idx = {a: i for i, a in enumerate(d["activity"])}
    # variables: y (cut per activity), t (finish time per activity), P (project duration)
    n = 2 * k + 1
    A_ub, b_ub, A_eq, b_eq = [], [], [], []
    for i, ps in enumerate(d["pred list"]):
        if not ps:                                             # tᵢ ≥ dᵢ − yᵢ
            row = np.zeros(n)
            row[k + i] = -1.0
            row[i] = -1.0
            A_ub.append(row), b_ub.append(-dur[i])
        for p in ps:                                           # tᵢ ≥ t_p + dᵢ − yᵢ
            row = np.zeros(n)
            row[k + i] = -1.0
            row[k + idx[p]] = 1.0
            row[i] = -1.0
            A_ub.append(row), b_ub.append(-dur[i])
        if True:                                               # P ≥ tᵢ
            row = np.zeros(n)
            row[k + i] = 1.0
            row[2 * k] = -1.0
            A_ub.append(row), b_ub.append(0.0)
    bounds = [(0.0, float(mc)) for mc in max_cut] + [(0.0, None)] * k + [(0.0, None)]
    c = np.zeros(n)
    finite = np.isfinite(rate)
    c[:k] = np.where(finite, rate, 1e9)
    note = []
    if target is not None:
        row = np.zeros(n)
        row[2 * k] = 1.0
        A_ub.append(row), b_ub.append(float(target))
        objective = c
    elif budget is not None:
        row = np.zeros(n)
        row[:k] = c[:k]
        A_ub.append(row), b_ub.append(float(budget) - 0.0)
        objective = np.zeros(n)
        objective[2 * k] = 1.0                                 # shortest project within the budget
    else:
        raise ValueError("Give a target duration or a budget for the extra cost.")
    r = linprog(objective, A_ub=np.array(A_ub), b_ub=np.array(b_ub),
                A_eq=np.array(A_eq) if A_eq else None, b_eq=np.array(b_eq) if b_eq else None,
                bounds=bounds, method="highs")
    if r.status != 0:
        floor = _crash_floor(d)
        return {"status": "infeasible", "rates": rates, "normal duration": normal_T,
                "normal cost": normal_cost, "shortest possible": floor,
                "note": [f"The project cannot be shortened to that: with every activity fully crashed it "
                         f"still takes {floor:g}."]}
    y = np.asarray(r.x, float)[:k]
    P = float(np.asarray(r.x, float)[2 * k])
    extra = float(np.sum(np.where(finite, rate, 0.0) * y))
    plan = pd.DataFrame({"activity": d["activity"], "normal duration": dur,
                         "periods cut": np.round(y, 9), "new duration": dur - y,
                         "cost per period": rate,
                         "extra cost": np.where(finite, rate, 0.0) * y}).query("`periods cut` > 1e-9")
    newd = d.copy()
    newd["duration"] = dur - y
    after = critical_path(newd)
    tc = _crash_curve(d, normal_T, _crash_floor(d)) if curve else pd.DataFrame()
    note.append(f"Shortening the project from {normal_T:g} to {P:g} costs {extra:,.2f} extra. "
                "Only activities on a critical path are worth crashing, and each period bought may make a "
                "second path critical — which is why the cheapest plan is not simply the cheapest "
                "activity.")
    return {"status": "optimal", "rates": rates, "plan": plan, "duration": P, "extra cost": extra,
            "total cost": normal_cost + extra, "normal duration": normal_T,
            "normal cost": normal_cost, "schedule": after.schedule, "critical after": after.critical,
            "curve": tc, "note": note}


def _crash_floor(d: pd.DataFrame) -> float:
    full = d.copy()
    full["duration"] = pd.to_numeric(full["crash duration"], errors="coerce")
    return float(critical_path(full).duration)


def _crash_curve(d: pd.DataFrame, normal_T: float, floor: float, points: int = 12) -> pd.DataFrame:
    """The least cost of every attainable duration: the time-cost curve a manager chooses a point on."""
    rows = []
    for T in np.linspace(floor, normal_T, int(points)):
        try:
            r = crash(d, target=float(T), curve=False)
        except ValueError:
            continue
        if r.get("status") == "optimal":
            rows.append({"duration": float(T), "extra cost": r["extra cost"],
                         "total cost": r["total cost"]})
    return pd.DataFrame(rows)


# =====================================================================  resources and simulation
def resource_profile(project: Project, start: str = "ES") -> dict:
    """How much resource each period needs if every activity starts as early (or as late) as it can."""
    d = project.activities
    if "resource" not in d.columns:
        raise ValueError("Add a 'resource' column — how much of the resource each activity uses per period.")
    sched = project.schedule
    T = int(np.ceil(project.duration))
    load = np.zeros(T)
    for _, r in sched.iterrows():
        res = float(d.loc[d["activity"] == r["activity"], "resource"].iloc[0])
        s = float(r["ES"] if start == "ES" else r["LS"])
        for t in range(int(np.floor(s)), int(np.ceil(s + r["duration"]))):
            if 0 <= t < T:
                load[t] += res
    prof = pd.DataFrame({"period": np.arange(1, T + 1), "resource required": load})
    return {"profile": prof, "peak": float(load.max()) if T else 0.0,
            "total": float(load.sum()), "average": float(load.mean()) if T else 0.0,
            "note": [f"The peak requirement is {load.max():g} against an average of {load.mean():.2f}; the "
                     "ratio of the two is what levelling tries to bring down."]}


def level_resources(project: Project, cap: float = None) -> dict:
    """Shift activities within their float to flatten the resource profile, without extending the project.

    Only activities with float can move, so levelling never delays the project; it reduces the peak by
    using the slack that the critical path leaves elsewhere. The search is a simple descent: move the
    activity whose shift lowers the sum of squared period loads most, and repeat.
    """
    d = project.activities
    if "resource" not in d.columns:
        raise ValueError("Add a 'resource' column to level.")
    sched = project.schedule.copy()
    T = int(np.ceil(project.duration))
    res = {r["activity"]: float(d.loc[d["activity"] == r["activity"], "resource"].iloc[0])
           for _, r in sched.iterrows()}
    startt = {r["activity"]: float(r["ES"]) for _, r in sched.iterrows()}
    limits = {r["activity"]: (float(r["ES"]), float(r["LS"])) for _, r in sched.iterrows()}
    durs = {r["activity"]: float(r["duration"]) for _, r in sched.iterrows()}

    def profile(st):
        load = np.zeros(T)
        for a, s in st.items():
            for t in range(int(np.floor(s)), int(np.ceil(s + durs[a]))):
                if 0 <= t < T:
                    load[t] += res[a]
        return load
    best = profile(startt)
    moves = []
    for _ in range(200):
        improved = False
        for a, (lo, hi) in limits.items():
            if hi - lo < 1e-9:
                continue
            for s in np.arange(lo, hi + 1e-9, 1.0):
                if abs(s - startt[a]) < 1e-9:
                    continue
                trial = dict(startt)
                trial[a] = float(s)
                p2 = profile(trial)
                if (p2 ** 2).sum() < (best ** 2).sum() - 1e-9 and (cap is None or p2.max() <= cap + 1e-9):
                    moves.append({"activity": a, "from": startt[a], "to": float(s),
                                  "peak": float(p2.max()),
                                  "sum of squares": float((p2 ** 2).sum())})
                    startt[a] = float(s)
                    best = p2
                    improved = True
                    break
            if improved:
                break
        if not improved:
            break
    before = profile({r["activity"]: float(r["ES"]) for _, r in sched.iterrows()})
    out = pd.DataFrame({"period": np.arange(1, T + 1), "before levelling": before,
                        "after levelling": best})
    sched["levelled start"] = [startt[a] for a in sched["activity"]]
    sched["shifted by"] = sched["levelled start"] - sched["ES"]
    return {"profile": out, "schedule": sched, "moves": pd.DataFrame(moves),
            "peak before": float(before.max()), "peak after": float(best.max()),
            "feasible within cap": bool(cap is None or best.max() <= cap + 1e-9),
            "note": [(f"The peak falls from {before.max():g} to {best.max():g} without extending the "
                      "project, by using the float that non-critical activities already have."
                      if best.max() < before.max() - 1e-9 else
                      f"The peak stays at {before.max():g}: the float available lies where moving it does "
                      "not relieve the peak, which happens when the activities that coincide at the peak "
                      "are themselves critical. Lowering it would mean extending the project or changing "
                      "the plan, not merely rescheduling within the float.")
                     + ("" if cap is None else
                        f" The cap of {cap:g} is "
                        + ("met." if best.max() <= cap + 1e-9 else
                           "still exceeded, which means the project must be extended or more resource "
                           "found."))]}


def simulate_project(activities, n: int = 10000, seed: int = 20250, target: float = None,
                     distribution: str = "pert") -> dict:
    """Monte Carlo of the schedule: draw each activity's duration and take the longest path each time.

    This is the honest answer to "how likely are we to finish on time", because it lets whichever path
    happens to be longest in that draw determine the outcome, instead of assuming the critical path found
    at the mean durations is always the critical one.
    """
    d = _activity_table(activities)
    if not {"optimistic", "most likely", "pessimistic"} <= set(d.columns):
        raise ValueError("Simulation needs the three estimates: optimistic, most likely and pessimistic.")
    rng = np.random.default_rng(seed)
    a = d["optimistic"].to_numpy(float)
    m = d["most likely"].to_numpy(float)
    b = d["pessimistic"].to_numpy(float)
    k = len(d)
    idx = {x: i for i, x in enumerate(d["activity"])}
    order = _toposort(d["pred list"], idx, k, d["activity"].tolist())
    preds = [[idx[p] for p in ps] for ps in d["pred list"]]
    succ = [[] for _ in range(k)]
    for i, ps in enumerate(preds):
        for p in ps:
            succ[p].append(i)
    if distribution == "triangular":
        draws = rng.triangular(a, m, b, size=(int(n), k))
    elif distribution == "uniform":
        draws = rng.uniform(a, b, size=(int(n), k))
    else:                                                      # the PERT beta, mean (a+4m+b)/6
        span = np.where(b - a > 1e-12, b - a, 1.0)
        al = 1 + 4 * (m - a) / span
        be = 1 + 4 * (b - m) / span
        draws = a + rng.beta(al, be, size=(int(n), k)) * span
    totals = np.zeros(int(n))
    crit_count = np.zeros(k)
    for s in range(int(n)):
        dur = draws[s]
        ef = np.zeros(k)
        for i in order:
            ef[i] = max((ef[p] for p in preds[i]), default=0.0) + dur[i]
        T = ef.max()
        totals[s] = T
        lf = np.full(k, T)
        for i in reversed(order):
            if succ[i]:
                lf[i] = min(lf[j] - dur[j] for j in succ[i])
        crit_count += (np.abs(lf - dur - (ef - dur)) < 1e-9)
    base = critical_path(d)
    pct = {f"P{q}": float(np.percentile(totals, q)) for q in (5, 10, 25, 50, 75, 90, 95, 99)}
    out = {"draws": totals, "mean": float(totals.mean()), "std dev": float(totals.std(ddof=1)),
           "percentiles": pct, "deterministic": base.duration,
           "criticality": pd.DataFrame({"activity": d["activity"],
                                        "how often critical": crit_count / int(n),
                                        "critical at the mean": base.schedule["critical"].to_numpy()})
           .sort_values("how often critical", ascending=False).reset_index(drop=True)}
    if target is not None:
        out["target"] = float(target)
        out["probability"] = float(np.mean(totals <= float(target)))
    bias = out["mean"] - base.duration
    out["note"] = [
        f"The simulated mean duration is {out['mean']:.2f} against {base.duration:.2f} from the expected "
        f"durations — a difference of {bias:+.2f}. That difference is the merge bias: where two paths can "
        "overtake one another the project waits for whichever is longer in the event, so the simulated "
        "mean runs above the deterministic one and the gap measures how optimistic a plan built on the "
        "critical path alone would be. Where one path dominates throughout, the two agree and the gap is "
        "near zero.",
        "The criticality column is what to manage by: an activity critical in most draws deserves "
        "attention whether or not it is critical at the mean durations."]
    return out
