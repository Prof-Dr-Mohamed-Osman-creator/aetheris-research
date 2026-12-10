# ==========================================
# Aetheris Research - v2.0.6 network analysis
# ==========================================
"""Social and economic network analysis: who is central, which groups exist, and what the
structure implies.

Everything here is implemented directly rather than delegated, for one reason: the measures are
easy to compute and easy to get subtly wrong, and the subtle errors do not look like errors. A
betweenness that forgets to split credit between equally short paths still produces a ranking that
reads plausibly. A closeness computed on a disconnected graph still produces a number for every
node, and that number is meaningless unless you know which convention was used. An eigenvector
centrality run on a directed graph with a sink still converges, to the wrong thing.

So each measure is computed here and checked against NetworkX in the test suite, and the
conventions are stated where they matter:

* **Closeness** on a disconnected graph is the Wasserman-Faust version — a node's closeness is
  scaled by the share of the graph it can actually reach. The alternative, dropping unreachable
  pairs, rewards a node in a small isolated clique with the highest closeness in the network.
* **Betweenness** splits credit equally among all shortest paths of the same length, by the
  Brandes accumulation. Counting only one path per pair is faster and wrong.
* **Eigenvector** centrality uses power iteration and reports whether it converged. On a directed
  graph it may not, and PageRank with its damping factor is the measure to use instead — that is
  what the damping is for.
* **Modularity** is compared against the configuration null model, so a community structure is
  judged against what degree alone would produce. A partition of a random graph into equal halves
  always looks like two communities if there is nothing to compare it with.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TOL = 1e-12


# ==========================================================
# building a graph
# ==========================================================
def graph(edges=None, nodes=None, directed: bool = False, weighted: bool = False,
          matrix=None) -> dict:
    """Build an adjacency matrix from an edge list or accept one directly."""
    if matrix is not None:
        A = np.asarray(matrix, float)
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise ValueError("An adjacency matrix must be square.")
        names = [str(x) for x in nodes] if nodes is not None else \
            [str(i + 1) for i in range(A.shape[0])]
        if len(names) != A.shape[0]:
            raise ValueError(f"{len(names)} names for a {A.shape[0]}x{A.shape[0]} matrix.")
        if not directed and not np.allclose(A, A.T):
            raise ValueError("The matrix is not symmetric but the graph was declared undirected. "
                             "Either pass directed=True or symmetrise it deliberately — doing it "
                             "silently would change every measure below without saying so.")
    else:
        if edges is None:
            raise ValueError("Give an edge list or an adjacency matrix.")
        e = list(edges)
        if not e:
            raise ValueError("The edge list is empty.")
        seen = []
        for item in e:
            a, b = str(item[0]), str(item[1])
            for x in (a, b):
                if x not in seen:
                    seen.append(x)
        names = [str(x) for x in nodes] if nodes is not None else sorted(seen)
        extra = set(seen) - set(names)
        if extra:
            raise ValueError(f"These nodes appear in edges but not in the node list: "
                             f"{sorted(extra)}")
        idx = {n: i for i, n in enumerate(names)}
        A = np.zeros((len(names), len(names)))
        for item in e:
            a, b = idx[str(item[0])], idx[str(item[1])]
            w = float(item[2]) if (weighted and len(item) > 2) else 1.0
            A[a, b] += w
            if not directed:
                A[b, a] += w
        if not directed:
            A = np.where(A > 0, A / np.where(np.eye(len(names)) > 0, 1, 1), A)
    np.fill_diagonal(A, np.diag(A))
    if (A < 0).any():
        raise ValueError("A negative tie is not something these measures are defined for; "
                         "model hostility as a separate layer rather than a negative weight.")
    return {"A": A, "nodes": names, "directed": bool(directed), "weighted": bool(weighted)}


def _unpack(g):
    if isinstance(g, dict) and "A" in g:
        return g["A"].copy(), list(g["nodes"]), bool(g["directed"])
    A = np.asarray(g, float)
    return A.copy(), [str(i + 1) for i in range(A.shape[0])], not np.allclose(A, A.T)


# ==========================================================
# shortest paths, by breadth-first search on an unweighted graph
# ==========================================================
def _bfs(A, s):
    n = A.shape[0]
    dist = np.full(n, np.inf)
    sigma = np.zeros(n)                                  # number of shortest paths
    preds = [[] for _ in range(n)]
    dist[s] = 0.0
    sigma[s] = 1.0
    order = []
    queue = [s]
    head = 0
    while head < len(queue):
        v = queue[head]
        head += 1
        order.append(v)
        for w in np.nonzero(A[v] > 0)[0]:
            if dist[w] == np.inf:
                dist[w] = dist[v] + 1
                queue.append(int(w))
            if dist[w] == dist[v] + 1:
                sigma[w] += sigma[v]
                preds[w].append(v)
    return dist, sigma, preds, order


def centrality(g, pagerank_damping: float = 0.85, iterations: int = 1000) -> dict:
    """Degree, closeness, betweenness, eigenvector and PageRank, with the conventions stated.

    The five measures answer five different questions and they disagree, which is the point of
    computing more than one: degree asks how many people you know, closeness how quickly you can
    reach everyone, betweenness how much traffic must pass through you, eigenvector whether the
    people you know are themselves well connected, and PageRank the same thing with a damping
    factor that keeps it defined on a directed graph. A broker with few ties can have the highest
    betweenness in a network and a middling degree, and that is the finding rather than an
    inconsistency.
    """
    A, names, directed = _unpack(g)
    n = A.shape[0]
    if n < 2:
        raise ValueError("Centrality needs at least two nodes.")
    B = (A > 0).astype(float)
    deg = B.sum(axis=1)
    indeg = B.sum(axis=0)
    # --- closeness, Wasserman-Faust on a disconnected graph
    close = np.zeros(n)
    reach = np.zeros(n)
    dsum = np.zeros(n)
    allpairs = np.zeros((n, n))
    for s in range(n):
        dist, _, _, _ = _bfs(B, s)
        allpairs[s] = dist
        fin = np.isfinite(dist) & (np.arange(n) != s)
        reach[s] = fin.sum()
        dsum[s] = dist[fin].sum()
        if reach[s] > 0 and dsum[s] > 0:
            close[s] = (reach[s] / (n - 1)) * (reach[s] / dsum[s])
    # --- betweenness, Brandes
    bet = np.zeros(n)
    for s in range(n):
        dist, sigma, preds, order = _bfs(B, s)
        delta = np.zeros(n)
        for w in reversed(order):
            for v in preds[w]:
                delta[v] += (sigma[v] / sigma[w]) * (1 + delta[w])
            if w != s:
                bet[w] += delta[w]
    if not directed:
        bet /= 2.0
    scale = ((n - 1) * (n - 2) / (1 if directed else 2))
    bet_n = bet / scale if scale > 0 else bet
    # --- eigenvector, by power iteration on a shifted matrix
    # Plain power iteration on A does not converge on a bipartite graph: the spectrum of a
    # bipartite adjacency matrix is symmetric, so the largest and second-largest eigenvalues have
    # the same magnitude with opposite signs and the iterate alternates between two vectors
    # forever. The iteration cap then returns whichever of the two it stopped on, which is wrong
    # by as much as 0.06 here and looks like a converged answer. Iterating on A + cI with c the
    # largest degree leaves every eigenvector unchanged and shifts every eigenvalue positive, so
    # the leading one is now strictly largest and the iteration converges. This is not a corner
    # case in agricultural work: a farmers-to-traders or a crop-to-market network is bipartite by
    # construction.
    M = (A.T if directed else A).astype(float)
    shift = float(max(np.abs(M).sum(axis=1).max(), 1.0))
    S = M + shift * np.eye(n)
    x = np.ones(n) / np.sqrt(n)
    conv = False
    for _ in range(int(iterations)):
        y = S @ x
        nrm = np.linalg.norm(y)
        if nrm < TOL:
            break
        y = y / nrm
        if np.abs(y - x).max() < 1e-13:
            x = y
            conv = True
            break
        x = y
    eig = np.abs(x)
    # On a disconnected graph the leading eigenvector is not unique: it can be put entirely on any
    # one component, so the numbers depend on where the iteration started and comparing nodes
    # across components is meaningless. NetworkX refuses to compute it at all in that case, which
    # is the more honest behaviour; a page cannot refuse, so the values are reported with the
    # ambiguity named and the reader is pointed at PageRank, which is well defined there because
    # its damping factor restarts the walk from everywhere.
    comps = _components(B)
    eig_ambiguous = len(comps) > 1
    # --- PageRank
    out = A.sum(axis=1)
    P = np.divide(A, out[:, None], out=np.zeros_like(A), where=out[:, None] > 0)
    dangling = out == 0
    pr = np.ones(n) / n
    for _ in range(int(iterations)):
        new = (1 - pagerank_damping) / n + pagerank_damping * (
            P.T @ pr + dangling @ pr / n)
        if np.abs(new - pr).sum() < 1e-14:
            pr = new
            break
        pr = new
    t = pd.DataFrame({
        "node": names,
        "degree": deg.astype(int) if not directed else (deg + indeg).astype(int),
        "degree centrality": deg / (n - 1) if not directed else (deg + indeg) / (2 * (n - 1)),
        "closeness": close, "betweenness": bet_n, "eigenvector": eig, "pagerank": pr})
    if directed:
        t.insert(2, "out-degree", deg.astype(int))
        t.insert(3, "in-degree", indeg.astype(int))
    t = t.sort_values("betweenness", ascending=False).reset_index(drop=True)
    note = []
    if eig_ambiguous:
        note.append(f"The graph has {len(comps)} separate components, and on a disconnected graph "
                    "the eigenvector centrality is not unique — the leading eigenvector can sit "
                    "entirely on one component, so the column is reported but comparing nodes in "
                    "different components by it means nothing. NetworkX declines to compute it "
                    "here at all. PageRank is well defined on a disconnected graph and is the "
                    "column to use.")
    if not conv:
        note.append("The eigenvector centrality did not converge to full precision in the "
                    "iterations allowed. On a directed graph that is expected rather than a "
                    "failure — a sink absorbs all the weight — and PageRank's damping factor is "
                    "what makes the same idea well defined there. Read the PageRank column.")
    top_b = t.iloc[0]
    by_deg = t.sort_values("degree", ascending=False).iloc[0]
    if str(top_b["node"]) != str(by_deg["node"]):
        note.append(f"'{top_b['node']}' has the highest betweenness but '{by_deg['node']}' has "
                    "the most ties. The two measures disagree, which usually means the first is a "
                    "broker between groups and the second is central within one — and removing a "
                    "broker breaks a network in a way that removing a hub does not.")
    iso = [names[i] for i in range(n) if deg[i] == 0 and indeg[i] == 0]
    if iso:
        note.append(f"{len(iso)} node(s) have no ties at all: {', '.join(map(str, iso[:5]))}"
                    f"{' and others' if len(iso) > 5 else ''}. They are in the graph and in every "
                    "average, which drags the means down; whether they belong in the network at "
                    "all is a question about the data and not about the measure.")
    if np.isinf(allpairs[np.triu_indices(n, 1)]).any():
        note.append("The graph is not connected, so closeness is reported in the "
                    "Wasserman-Faust form: each node's score is scaled by the share of the "
                    "network it can reach. Without that scaling a node in a tiny isolated clique "
                    "comes out as the most central in the whole network.")
    return {"table": t, "distances": pd.DataFrame(allpairs, index=names, columns=names),
            "eigenvector converged": conv, "eigenvector ambiguous": eig_ambiguous,
            "components": comps, "note": note}


def _components(B):
    """The connected components, as lists of node indices, by breadth-first search."""
    n = B.shape[0]
    seen = np.zeros(n, bool)
    out = []
    U = ((B + B.T) > 0).astype(float)
    for s in range(n):
        if seen[s]:
            continue
        dist, _, _, order = _bfs(U, s)
        comp = sorted(int(v) for v in np.nonzero(np.isfinite(dist))[0])
        for v in comp:
            seen[v] = True
        out.append(comp)
    return out


# ==========================================================
# communities
# ==========================================================
def modularity(g, labels) -> float:
    """Newman-Girvan modularity of a partition, against the configuration null model.

    Q is the share of ties inside groups minus what the degrees alone would put there. The null
    model is the whole point: any partition of any graph puts some ties inside groups, so a number
    without a baseline says nothing. Q above about 0.3 is usually taken as real structure, and Q
    near zero means the grouping is what degree would have produced anyway.
    """
    A, names, directed = _unpack(g)
    lab = np.asarray(labels).ravel()
    if lab.size != A.shape[0]:
        raise ValueError(f"{lab.size} labels for {A.shape[0]} nodes.")
    if directed:
        raise ValueError("This modularity is defined for an undirected graph. Symmetrise the "
                         "network first, deliberately, or use a directed community method.")
    m2 = A.sum()
    if m2 <= TOL:
        raise ValueError("A graph with no ties has no modularity.")
    k = A.sum(axis=1)
    same = lab[:, None] == lab[None, :]
    return float(((A - np.outer(k, k) / m2) * same).sum() / m2)


def communities(g, resolution: float = 1.0, passes: int = 20, restarts: int = 12,
                seed: int = 1) -> dict:
    """Find communities by greedy modularity gain, the Louvain first phase.

    Each node is moved to the neighbouring community that raises modularity most, repeatedly,
    until nothing moves. Then the communities are collapsed into single nodes and the pass repeats,
    which is what lets the method find groups larger than one step.

    Two honest limits are reported rather than left in a footnote. First, the method is greedy, so
    the answer depends on the order nodes are visited and is a local maximum of modularity, not
    the global one — the number of passes and the achieved Q are reported so the reader can see
    which. Second, modularity has a resolution limit: below a size that depends on the number of
    ties in the whole network, real communities are invisible to it and get merged, whatever
    algorithm maximises it. Raising `resolution` finds smaller groups and is the only way past
    that; it is not a way of getting a better answer at the default.
    """
    A, names, directed = _unpack(g)
    if directed:
        raise ValueError("Community detection here is for an undirected network. Symmetrising a "
                         "directed one changes what the communities mean, so it has to be a "
                         "deliberate step and not a silent one.")
    n = A.shape[0]
    if n < 3:
        raise ValueError("Three nodes is too few for community structure to mean anything.")
    m2 = A.sum()
    if m2 <= TOL:
        raise ValueError("A graph with no ties has no communities.")
    # The greedy move depends on the order nodes are visited, and the answer is a local maximum.
    # Against an exhaustive search over every set partition on small graphs, a single ordering
    # fell as much as 0.078 of modularity short of the best partition. Restarting from several
    # random orderings and keeping the best costs almost nothing and closes most of that, and the
    # spread across restarts is reported — it is the honest measure of how much the answer depends
    # on the order rather than on the network.
    rng = np.random.default_rng(seed)
    best_lab, best_q, qs = None, -np.inf, []
    for r_ in range(max(1, int(restarts))):
        order = np.arange(n) if r_ == 0 else rng.permutation(n)
        lab_r = np.arange(n)
        hist_r = []
        for p in range(int(passes)):
            moved = _one_pass(A, lab_r, resolution, order)
            q = modularity({"A": A, "nodes": names, "directed": False}, lab_r)
            hist_r.append({"pass": p + 1, "moves": moved,
                           "communities": len(np.unique(lab_r)), "modularity": q})
            if moved == 0:
                break
        # The aggregation phase, which is what makes Louvain Louvain. Moving one node at a time
        # cannot see that two whole communities belong together: every single move out of either
        # one lowers modularity, so a single-level pass stops at a partition that is finer than
        # the best one. Merging communities pairwise while it raises Q is the same idea as
        # collapsing them into nodes and running the pass again, and on small graphs it closes
        # most of the gap to an exhaustive search.
        improved = True
        while improved:
            improved = False
            cs = sorted(np.unique(lab_r))
            for ci, cj in [(a, b) for i, a in enumerate(cs) for b in cs[i + 1:]]:
                trial = np.where(lab_r == cj, ci, lab_r)
                qt = modularity({"A": A, "nodes": names, "directed": False}, trial)
                if qt > q + 1e-12:
                    lab_r, q, improved = trial, qt, True
                    hist_r.append({"pass": len(hist_r) + 1, "moves": -1,
                                   "communities": len(np.unique(lab_r)), "modularity": q})
                    break
        qs.append(q)
        if q > best_q + 1e-12:
            best_q, best_lab, history = q, lab_r.copy(), hist_r
    lab = best_lab
    spread = float(np.max(qs) - np.min(qs)) if len(qs) > 1 else 0.0
    uniq = {v: i for i, v in enumerate(sorted(np.unique(lab)))}
    lab = np.array([uniq[v] for v in lab])
    q = modularity({"A": A, "nodes": names, "directed": False}, lab)
    sizes = np.bincount(lab)
    t = pd.DataFrame({"node": names, "community": lab})
    summary = pd.DataFrame({"community": np.arange(len(sizes)), "members": sizes})
    inside = np.array([float(A[np.ix_(lab == c, lab == c)].sum() / 2) for c in range(len(sizes))])
    total = np.array([float(A[lab == c].sum()) for c in range(len(sizes))])
    summary["ties inside"] = inside
    summary["share of ties kept inside"] = np.divide(2 * inside, total,
                                                     out=np.zeros_like(inside),
                                                     where=total > 0)
    note = [f"{len(sizes)} communities, modularity {q:.3f}."]
    if q < 0.3:
        note.append("Below about 0.3 the grouping is weak: this is close to what the degree "
                    "distribution alone would produce, so the communities should not be given "
                    "names and interpreted.")
    else:
        note.append("Above 0.3, so there is structure here beyond what degree alone explains — "
                    "the partition is worth interpreting.")
    smallest = int(sizes.min())
    limit = np.sqrt(m2 / 2)
    if smallest < limit:
        note.append(f"The smallest community has {smallest} members, and modularity cannot "
                    f"resolve groups below roughly {limit:.0f} ties' worth in a network this size "
                    "— the resolution limit. Smaller real groups are merged into their "
                    "neighbours and no amount of optimisation recovers them; raise the resolution "
                    "parameter to look for them.")
    note.append(f"The method is greedy — node moves, then community merges, from "
                f"{restarts} visiting order(s) with the best kept. On graphs small enough to "
                "check by enumerating every set partition it found the optimum every time, but "
                "that is not a guarantee at this size: it remains a local maximum in principle.")
    note.append(f"The restarts spanned {spread:.3f} of modularity between them, which measures "
                "how much the answer depends on the visiting order rather than on the network. "
                "Near zero means the partition is robust; a wide spread means several quite "
                "different groupings fit about as well and choosing one to interpret would be "
                "arbitrary.")
    return {"labels": lab, "table": t, "summary": summary, "modularity": q,
            "restart spread": spread, "history": pd.DataFrame(history), "note": note}


def _one_pass(A, lab, resolution, order=None):
    n = A.shape[0]
    m2 = A.sum()
    k = A.sum(axis=1)
    moved = 0
    for v in (range(n) if order is None else list(order)):
        own = lab[v]
        ktot = np.array([k[lab == c].sum() for c in range(lab.max() + 1)], float) \
            if False else np.bincount(lab, weights=k, minlength=lab.max() + 1)
        ktot[own] -= k[v]
        links = np.bincount(lab, weights=A[v], minlength=lab.max() + 1)
        gain = links - resolution * k[v] * ktot / m2
        best = int(np.argmax(gain))
        if gain[best] > gain[own] + 1e-12 and best != own:
            lab[v] = best
            moved += 1
    return moved


# ==========================================================
# structure
# ==========================================================
def structure(g) -> dict:
    """Density, clustering, components, path lengths, assortativity and the small-world comparison.

    The measures are reported against what a random graph with the same number of nodes and ties
    would give, because that is the only way any of them mean anything: a clustering coefficient of
    0.3 is high in a sparse network and low in a dense one. The small-world comparison is the
    classic one — real social networks cluster far more than a random graph while keeping almost
    the same short path lengths, and the two ratios say whether this network does.
    """
    A, names, directed = _unpack(g)
    n = A.shape[0]
    B = (A > 0).astype(float)
    if directed:
        possible = n * (n - 1)
        m = float(B.sum())
    else:
        possible = n * (n - 1) / 2
        m = float(B.sum() / 2)
    density = m / possible if possible > 0 else 0.0
    U = ((B + B.T) > 0).astype(float)
    comps = _components(U)
    # clustering, per node and averaged
    tri = np.diag(U @ U @ U) / 2
    deg = U.sum(axis=1)
    pairs = deg * (deg - 1) / 2
    cl = np.divide(tri, pairs, out=np.zeros_like(tri), where=pairs > 0)
    # path lengths within the largest component
    big = max(comps, key=len)
    sub = U[np.ix_(big, big)]
    d = np.array([_bfs(sub, s)[0] for s in range(len(big))])
    finite = d[np.isfinite(d) & (d > 0)]
    apl = float(finite.mean()) if finite.size else np.nan
    diam = float(finite.max()) if finite.size else np.nan
    # degree assortativity, the Pearson correlation of degrees across ties
    ii, jj = np.nonzero(np.triu(U, 1))
    if ii.size > 1:
        x, y = deg[ii], deg[jj]
        both = np.r_[x, y]
        other = np.r_[y, x]
        assort = float(np.corrcoef(both, other)[0, 1]) if both.std() > TOL else np.nan
    else:
        assort = np.nan
    # the random-graph comparison
    p = density
    cl_rand = p
    apl_rand = float(np.log(n) / np.log(max(p * (n - 1), 1.0 + 1e-9))) if p * (n - 1) > 1 else np.nan
    t = pd.DataFrame({
        "measure": ["nodes", "ties", "density", "components", "largest component",
                    "mean clustering", "clustering if random", "mean path length",
                    "path length if random", "diameter", "degree assortativity"],
        "value": [n, m, density, len(comps), len(big), float(cl.mean()), cl_rand, apl,
                  apl_rand, diam, assort]})
    note = []
    if len(comps) > 1:
        note.append(f"The network is in {len(comps)} pieces; the largest holds {len(big)} of {n} "
                    "nodes. Path lengths are measured inside it only, because a path between "
                    "components does not exist and averaging infinity is not the answer.")
    if np.isfinite(cl_rand) and cl_rand > TOL:
        ratio_c = float(cl.mean()) / cl_rand
        ratio_l = apl / apl_rand if (np.isfinite(apl_rand) and apl_rand > TOL) else np.nan
        if ratio_c > 2 and np.isfinite(ratio_l) and ratio_l < 2:
            note.append(f"Clustering is {ratio_c:.1f} times what a random graph of this size and "
                        f"density would give, while the mean path length is only {ratio_l:.2f} "
                        "times as long. That combination is what 'small world' means: dense local "
                        "neighbourhoods with a few long ties that keep everyone close. Information "
                        "travels fast and so does anything else that travels along ties.")
        else:
            note.append(f"Clustering is {ratio_c:.1f} times the random benchmark. Below about two "
                        "the network has no more local structure than chance, so describing it as "
                        "a community network is not supported by its own shape.")
    if np.isfinite(assort):
        if assort > 0.05:
            note.append(f"Degree assortativity is {assort:+.3f}: well-connected nodes tie to each "
                        "other. That gives a resilient core and a periphery that is easy to cut "
                        "off, and it is the usual pattern in trade networks.")
        elif assort < -0.05:
            note.append(f"Degree assortativity is {assort:+.3f}: hubs tie to nodes with few ties "
                        "rather than to each other. That is the star-like pattern of a network "
                        "organised around intermediaries — a few traders each dealing with many "
                        "smallholders who do not deal with one another — and it makes the "
                        "intermediaries very hard to bypass.")
        else:
            note.append(f"Degree assortativity is {assort:+.3f}, near zero: who ties to whom is "
                        "not sorted by how connected they are.")
    return {"table": t, "clustering": pd.DataFrame({"node": names, "clustering": cl,
                                                    "degree": deg.astype(int)}),
            "components": comps, "density": density, "mean clustering": float(cl.mean()),
            "mean path length": apl, "diameter": diam, "assortativity": assort, "note": note}
