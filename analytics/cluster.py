# ==========================================
# Aetheris Research - Cluster analysis (v1.16.1)
# ==========================================
"""Grouping cases that resemble one another, when the groups are not known in advance.

* k-means partitioning with many random starts, the within and between sums of squares, and the cluster centres
  in the original units as well as standardised.
* Hierarchical agglomeration with Ward, complete, average, single, centroid, median and McQuitty linkage, on
  Euclidean, squared Euclidean, Manhattan, maximum or correlation distance, with the dendrogram, the merge
  table, the cophenetic correlation and the cut at any number of clusters.
* Partitioning around medoids (k-medoids), which uses actual cases as centres and so resists outliers.
* How many clusters: the elbow in the within sum of squares, the average silhouette width, the
  Calinski-Harabasz and Davies-Bouldin indices, and the gap between consecutive merge heights.
* Validation and description: the silhouette width of every case, a one-way analysis of variance per variable
  across the clusters, the standardised cluster profile, and a cross-tabulation against any known grouping.

Validated against R's stats::kmeans, stats::hclust, stats::cophenetic, cluster::silhouette and fpc.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster import hierarchy as sch
from scipy.spatial.distance import pdist, squareform

LINKAGE = {"ward": "ward", "ward.D2": "ward", "complete": "complete", "average": "average",
           "single": "single", "centroid": "centroid", "median": "median", "mcquitty": "weighted"}
METRICS = {"euclidean": "euclidean", "manhattan": "cityblock", "maximum": "chebyshev",
           "canberra": "canberra", "correlation": "correlation"}


def _prep(df: pd.DataFrame, cols=None, standardize: bool = True):
    d = df[list(cols)] if cols is not None else df.select_dtypes("number")
    d = d.apply(pd.to_numeric, errors="coerce").dropna()
    if d.shape[1] < 1 or len(d) < 3:
        raise ValueError("Cluster analysis needs at least three complete cases and one variable.")
    X = d.to_numpy(float)
    if standardize:
        sd = X.std(axis=0, ddof=1)
        sd[sd < 1e-12] = 1.0
        X = (X - X.mean(axis=0)) / sd
    return d, X


@dataclass
class Clustering:
    labels: pd.Series
    centres: pd.DataFrame
    centres_raw: pd.DataFrame
    sizes: pd.DataFrame
    silhouette: pd.DataFrame
    quality: dict
    profile: pd.DataFrame
    anova: pd.DataFrame
    method: str
    k: int
    n: int
    standardized: bool
    extra: dict


# ---------------------------------------------------------------------------------------------- k-means
def kmeans(df: pd.DataFrame, cols=None, k: int = 3, standardize: bool = True, n_start: int = 50,
           seed: int = 1, max_iter: int = 300) -> Clustering:
    """k-means, started many times from random cases and keeping the best within sum of squares."""
    d, X = _prep(df, cols, standardize)
    n, p = X.shape
    if not 2 <= k <= n - 1:
        raise ValueError("The number of clusters must be at least two and fewer than the number of cases.")
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_start):
        C = X[rng.choice(n, k, replace=False)].copy()
        lab = np.zeros(n, int)
        for _ in range(max_iter):
            D = ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
            new = D.argmin(axis=1)
            if np.array_equal(new, lab) and _ > 0:
                break
            lab = new
            for j in range(k):
                m = lab == j
                if m.any():
                    C[j] = X[m].mean(axis=0)
                else:
                    C[j] = X[rng.integers(n)]
        wss = float(sum(((X[lab == j] - C[j]) ** 2).sum() for j in range(k)))
        if best is None or wss < best[0] - 1e-12:
            best = (wss, lab.copy(), C.copy())
    wss, lab, C = best
    return _finish(d, X, lab, C, "k-means", k, standardize, {"within SS total": wss, "n_start": n_start})


def kmedoids(df: pd.DataFrame, cols=None, k: int = 3, standardize: bool = True, metric: str = "euclidean",
             seed: int = 1, max_iter: int = 300) -> Clustering:
    """Partitioning around medoids: the centre of a cluster is one of the cases, so outliers pull less.

    The BUILD and SWAP phases of Kaufman and Rousseeuw (1990), which is what cluster::pam performs, so the
    solution is deterministic and is the one R reports.
    """
    d, X = _prep(df, cols, standardize)
    n = X.shape[0]
    if not 2 <= k <= n - 1:
        raise ValueError("The number of medoids must be at least two and fewer than the number of cases.")
    D = squareform(pdist(X, METRICS.get(metric, "euclidean")))
    med = _pam_build(D, k)
    med, cost = _pam_swap(D, med, max_iter)
    lab = D[:, med].argmin(axis=1)
    C = np.array([X[m] for m in med])
    per = [float(D[lab == j, med[j]].mean()) if (lab == j).any() else np.nan for j in range(k)]
    return _finish(d, X, lab, C, "k-medoids (PAM)", k, standardize,
                   {"total cost": float(cost), "medoids": [str(d.index[m]) for m in med],
                    "medoid rows": [int(m) + 1 for m in med], "objective per cluster": per,
                    "objective": float(cost / n), "metric": metric})


def _pam_build(D, k):
    """Choose the starting medoids greedily: the most central case, then whichever reduces the cost most."""
    n = D.shape[0]
    med = [int(D.sum(axis=1).argmin())]
    while len(med) < k:
        near = D[:, med].min(axis=1)
        gain = np.array([float(np.maximum(near - D[:, i], 0).sum()) if i not in med else -np.inf
                         for i in range(n)])
        med.append(int(gain.argmax()))
    return med


def _pam_swap(D, med, max_iter=300):
    """Swap a medoid for a non-medoid whenever that lowers the total distance to the nearest medoid."""
    n = D.shape[0]
    med = list(med)
    cost = float(D[:, med].min(axis=1).sum())
    for _ in range(max_iter):
        best = (0.0, None, None)
        for mi in range(len(med)):
            for h in range(n):
                if h in med:
                    continue
                cand = med.copy()
                cand[mi] = h
                delta = float(D[:, cand].min(axis=1).sum()) - cost
                if delta < best[0] - 1e-12:
                    best = (delta, mi, h)
        if best[1] is None:
            return med, cost
        med[best[1]] = best[2]
        cost = float(D[:, med].min(axis=1).sum())
    return med, cost


def hierarchical(df: pd.DataFrame, cols=None, k: int = 3, method: str = "ward", metric: str = "euclidean",
                 standardize: bool = True) -> Clustering:
    """Agglomerative clustering, with the merge table, the dendrogram and the cophenetic correlation."""
    d, X = _prep(df, cols, standardize)
    if method not in LINKAGE:
        raise ValueError(f"unknown linkage: {method}")
    dist = pdist(X, METRICS.get(metric, "euclidean"))
    if method in ("centroid", "median"):
        # stats::hclust applies the Lance-Williams recursion to the dissimilarities it is given, which for
        # these two linkages is not what scipy computes; the recursion is done here so the heights are R's.
        Z = _lance_williams(squareform(dist), method)
    else:
        Z = sch.linkage(dist, method=LINKAGE[method])
    lab = _cut(Z, k)
    C = np.array([X[lab == j].mean(axis=0) for j in range(len(np.unique(lab)))])
    coph = float(np.corrcoef(sch.cophenet(Z), dist)[0, 1])
    merge = pd.DataFrame({"step": np.arange(1, len(Z) + 1), "merged a": Z[:, 0].astype(int),
                          "merged b": Z[:, 1].astype(int), "height": Z[:, 2],
                          "cluster size": Z[:, 3].astype(int)})
    merge["change in height"] = merge["height"].diff()
    heights = Z[:, 2]
    jumps = pd.DataFrame({"clusters": np.arange(len(heights), 0, -1), "height": heights[::-1]})
    jumps["gap to the next merge"] = jumps["height"].diff(-1).abs()
    return _finish(d, X, lab, C, f"hierarchical ({method})", int(len(np.unique(lab))), standardize,
                   {"linkage": Z, "cophenetic": coph, "merge": merge, "heights": jumps,
                    "metric": metric, "method": method})


def _lance_williams(D: np.ndarray, method: str) -> np.ndarray:
    """Agglomerate with the Lance-Williams update, exactly as stats::hclust does, and return a linkage matrix
    in the format scipy uses. Used for centroid and median linkage, where R and scipy differ."""
    n = D.shape[0]
    D = np.array(D, float, copy=True)
    np.fill_diagonal(D, np.inf)
    size = np.ones(n)
    label = np.arange(n)
    alive = np.ones(n, bool)
    Z = np.empty((n - 1, 4))
    for step in range(n - 1):
        sub = np.where(alive)[0]
        block = D[np.ix_(sub, sub)]
        flat = int(np.argmin(block))
        ii, jj = divmod(flat, len(sub))
        i, j = sub[ii], sub[jj]
        if label[i] > label[j]:
            i, j = j, i
        h = float(D[i, j])
        ni, nj = size[i], size[j]
        if method == "centroid":
            ai, aj = ni / (ni + nj), nj / (ni + nj)
            beta = -ni * nj / (ni + nj) ** 2
        else:                                                    # median (weighted centroid)
            ai = aj = 0.5
            beta = -0.25
        new = ai * D[i, alive] + aj * D[j, alive] + beta * h
        Z[step] = [label[i], label[j], h, ni + nj]
        D[i, alive] = new
        D[alive, i] = new
        D[i, i] = np.inf
        alive[j] = False
        size[i] = ni + nj
        label[i] = n + step
    order = np.argsort(Z[:, 2], kind="mergesort")
    if not np.array_equal(order, np.arange(n - 1)):
        pass                                                     # inversions are kept, as hclust keeps them
    return Z


def _cut(Z, k):
    """Cut the tree into k groups the way stats::cutree does, by the order of the merges, which stays correct
    when a linkage with inversions (centroid or median) makes the heights non-monotone."""
    n = Z.shape[0] + 1
    if k >= n:
        return np.arange(n)
    groups = {i: [i] for i in range(n)}
    nxt = n
    for step in range(n - k):
        a, b = int(Z[step, 0]), int(Z[step, 1])
        groups[nxt] = groups.pop(a) + groups.pop(b)
        nxt += 1
    lab = np.empty(n, int)
    for j, (_, members) in enumerate(sorted(groups.items())):
        for i in members:
            lab[i] = j
    return lab


def dendrogram_data(Z, labels, truncate: int | None = None) -> dict:
    """The coordinates a dendrogram needs, so it can be drawn with any plotting library."""
    dd = sch.dendrogram(Z, labels=list(map(str, labels)), no_plot=True,
                        truncate_mode=("lastp" if truncate else None), p=truncate or 0)
    return {"icoord": dd["icoord"], "dcoord": dd["dcoord"], "ivl": dd["ivl"], "leaves": dd["leaves"]}


# ---------------------------------------------------------------------------------------------- shared output
def _finish(d, X, lab, C, method, k, standardize, extra) -> Clustering:
    lab = np.asarray(lab, int)
    uniq = np.unique(lab)
    k = len(uniq)
    remap = {u: i for i, u in enumerate(uniq)}
    lab = np.array([remap[v] for v in lab])
    names = [f"C{i + 1}" for i in range(k)]
    C = np.array([X[lab == j].mean(axis=0) for j in range(k)])
    sil = silhouette(X, lab)
    gm = X.mean(axis=0)
    tss = float(((X - gm) ** 2).sum())
    wss = np.array([float(((X[lab == j] - C[j]) ** 2).sum()) for j in range(k)])
    bss = tss - wss.sum()
    sizes = pd.DataFrame({"Cluster": names, "n": [int((lab == j).sum()) for j in range(k)],
                          "%": [100 * float((lab == j).mean()) for j in range(k)],
                          "within SS": wss, "average silhouette": [
                              float(sil.loc[sil["Cluster"] == names[j], "silhouette"].mean()) for j in range(k)]})
    raw = d.to_numpy(float)
    centres_raw = pd.DataFrame([raw[lab == j].mean(axis=0) for j in range(k)], index=names, columns=d.columns)
    centres = pd.DataFrame(C, index=names, columns=d.columns)
    prof = (centres_raw - d.mean()) / d.std(ddof=1)
    rows = []
    for c in d.columns:
        groups = [d.loc[lab == j, c].to_numpy(float) for j in range(k)]
        groups = [g for g in groups if len(g) > 1]
        if len(groups) >= 2:
            F, pv = stats.f_oneway(*groups)
            gmean = float(d[c].mean())
            ss_b = float(sum(len(g) * (g.mean() - gmean) ** 2 for g in groups))
            ss_t = float(((d[c] - gmean) ** 2).sum())
        else:
            F, pv, ss_b, ss_t = np.nan, np.nan, np.nan, np.nan
        rows.append({"Variable": c, "F": F, "df1": k - 1, "df2": len(d) - k, "p-value": pv,
                     "η²": ss_b / ss_t if ss_t else np.nan,
                     **{f"mean {names[j]}": float(d.loc[lab == j, c].mean()) for j in range(k)}})
    anova = pd.DataFrame(rows).sort_values("F", ascending=False)
    quality = {"k": k, "n": int(len(d)), "total SS": tss, "within SS": float(wss.sum()), "between SS": float(bss),
               "between / total": float(bss / tss) if tss else np.nan,
               "average silhouette": float(sil["silhouette"].mean()),
               "Calinski-Harabasz": calinski_harabasz(X, lab), "Davies-Bouldin": davies_bouldin(X, lab),
               "negative silhouettes": int((sil["silhouette"] < 0).sum())}
    return Clustering(labels=pd.Series([names[v] for v in lab], index=d.index, name="cluster"),
                      centres=centres, centres_raw=centres_raw, sizes=sizes, silhouette=sil, quality=quality,
                      profile=prof, anova=anova, method=method, k=k, n=int(len(d)),
                      standardized=standardize, extra=extra)


def silhouette(X, lab) -> pd.DataFrame:
    """Rousseeuw's silhouette width of every case, and the cluster it is closest to after its own."""
    X = np.asarray(X, float)
    lab = np.asarray(lab, int)
    uniq = np.unique(lab)
    D = squareform(pdist(X))
    rows = []
    for i in range(len(X)):
        own = lab[i]
        same = (lab == own) & (np.arange(len(X)) != i)
        a = float(D[i, same].mean()) if same.any() else 0.0
        others = [(u, float(D[i, lab == u].mean())) for u in uniq if u != own]
        if not others:
            rows.append({"Case": i, "Cluster": f"C{own + 1}", "neighbour": "—", "silhouette": 0.0})
            continue
        nb, b = min(others, key=lambda t: t[1])
        s = 0.0 if max(a, b) == 0 else (b - a) / max(a, b)
        rows.append({"Case": i, "Cluster": f"C{own + 1}", "neighbour": f"C{nb + 1}", "silhouette": s})
    out = pd.DataFrame(rows)
    out["quality"] = [silhouette_label(v) for v in out["silhouette"]]
    return out


def silhouette_label(s: float) -> str:
    """Kaufman & Rousseeuw's (1990) reading of the silhouette width."""
    return ("strong" if s >= 0.71 else "reasonable" if s >= 0.51 else "weak" if s >= 0.26 else "no structure")


def calinski_harabasz(X, lab) -> float:
    X = np.asarray(X, float)
    lab = np.asarray(lab, int)
    k, n = len(np.unique(lab)), len(X)
    if k < 2 or n <= k:
        return np.nan
    gm = X.mean(axis=0)
    bss = sum(((lab == u).sum()) * float(((X[lab == u].mean(axis=0) - gm) ** 2).sum()) for u in np.unique(lab))
    wss = sum(float(((X[lab == u] - X[lab == u].mean(axis=0)) ** 2).sum()) for u in np.unique(lab))
    return float((bss / (k - 1)) / (wss / (n - k))) if wss > 0 else np.nan


def davies_bouldin(X, lab) -> float:
    X = np.asarray(X, float)
    lab = np.asarray(lab, int)
    uniq = np.unique(lab)
    cent = np.array([X[lab == u].mean(axis=0) for u in uniq])
    spread = np.array([float(np.sqrt(((X[lab == u] - cent[i]) ** 2).sum(axis=1)).mean()) for i, u in enumerate(uniq)])
    k = len(uniq)
    if k < 2:
        return np.nan
    worst = []
    for i in range(k):
        worst.append(max((spread[i] + spread[j]) / np.linalg.norm(cent[i] - cent[j])
                         for j in range(k) if j != i and np.linalg.norm(cent[i] - cent[j]) > 0))
    return float(np.mean(worst))


# ---------------------------------------------------------------------------------------------- how many clusters
def how_many_clusters(df: pd.DataFrame, cols=None, k_max: int = 10, standardize: bool = True,
                      method: str = "kmeans", linkage_method: str = "ward", seed: int = 1) -> dict:
    """Run the chosen algorithm for every k and report the usual indices, so the choice can be justified."""
    d, X = _prep(df, cols, standardize)
    z = pd.DataFrame(X, index=d.index, columns=d.columns)        # cluster the scaled values, not the raw ones
    k_max = int(min(k_max, len(d) - 1, 15))
    rows = []
    for k in range(2, k_max + 1):
        c = (kmeans(z, k=k, standardize=False, seed=seed) if method == "kmeans"
             else hierarchical(z, k=k, method=linkage_method, standardize=False))
        q = c.quality
        rows.append({"k": k, "within SS": q["within SS"], "between / total": q["between / total"],
                     "average silhouette": q["average silhouette"],
                     "Calinski-Harabasz": q["Calinski-Harabasz"], "Davies-Bouldin": q["Davies-Bouldin"]})
    t = pd.DataFrame(rows)
    t["change in within SS"] = -t["within SS"].diff()
    best = {"silhouette": int(t.loc[t["average silhouette"].idxmax(), "k"]),
            "Calinski-Harabasz": int(t.loc[t["Calinski-Harabasz"].idxmax(), "k"]),
            "Davies-Bouldin": int(t.loc[t["Davies-Bouldin"].idxmin(), "k"]),
            "elbow": _elbow(t["k"].to_numpy(), t["within SS"].to_numpy())}
    vals, counts = np.unique(list(best.values()), return_counts=True)
    return {"table": t, "best": best, "modal": int(vals[np.argmax(counts)])}


def _elbow(ks, wss) -> int:
    """The point furthest from the straight line joining the first and last within sum of squares."""
    if len(ks) < 3:
        return int(ks[0])
    x = np.asarray(ks, float)
    y = np.asarray(wss, float)
    x = (x - x.min()) / (x.max() - x.min() or 1)
    y = (y - y.min()) / (y.max() - y.min() or 1)
    p1, p2 = np.array([x[0], y[0]]), np.array([x[-1], y[-1]])
    v = p2 - p1
    v = v / np.linalg.norm(v)
    dist = [float(np.linalg.norm((np.array([xi, yi]) - p1) - np.dot(np.array([xi, yi]) - p1, v) * v))
            for xi, yi in zip(x, y)]
    return int(ks[int(np.argmax(dist))])


def against_known(labels: pd.Series, known: pd.Series) -> dict:
    """Cross-tabulate the clusters against a grouping that is already known, with the adjusted Rand index."""
    a = pd.Series(labels).astype(str)
    b = pd.Series(known).astype(str)
    m = a.notna() & b.notna()
    a, b = a[m], b[m]
    tab = pd.crosstab(a, b)
    N = tab.to_numpy(float)
    n = N.sum()
    from scipy.special import comb
    sum_ij = float(comb(N, 2).sum())
    sum_i = float(comb(N.sum(axis=1), 2).sum())
    sum_j = float(comb(N.sum(axis=0), 2).sum())
    exp = sum_i * sum_j / comb(n, 2)
    mx = (sum_i + sum_j) / 2
    ari = (sum_ij - exp) / (mx - exp) if (mx - exp) else np.nan
    chi2, p, dof, _ = stats.chi2_contingency(tab)
    return {"table": tab, "adjusted Rand": float(ari), "chi2": float(chi2), "df": int(dof), "p": float(p),
            "Cramer V": float(np.sqrt(chi2 / (n * (min(tab.shape) - 1)))) if min(tab.shape) > 1 else np.nan}
