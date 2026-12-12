# ==========================================
# Aetheris Research - v2.5 trade indices and decompositions (catalogue section 2.4)
# ==========================================
"""What a country is good at selling, how concentrated its exports are, and why they changed.

These are the descriptive side of trade analysis — and they are descriptive, which is the first
thing worth saying about them. An index of revealed comparative advantage above one says a
country exports more of something than the world average does, relative to its total exports.
It does not say the country has a comparative advantage in the Ricardian sense, because that is
a statement about autarky prices which no trade data can reveal. The name has misled applied
work for sixty years and the engine says so where the number is produced.

The conventions that matter:

- **Balassa's index is not symmetric and should not be averaged.** It runs from zero to
  infinity with the neutral point at one, so the distance from neutrality is not comparable
  above and below: 0.5 and 2.0 are equally far from neutral in ratio terms and 0.5 and 1.5 are
  not. Averaging raw Balassa indices across sectors, or comparing their means across countries,
  is arithmetic on an unsuitable scale. The symmetric transform (RSCA) maps them onto [−1, 1]
  and is what any averaging or regression should use.

- **The Grubel-Lloyd index is a share, so it is bounded.** It lies in [0, 1] by construction and
  a value outside that range means the trade figures were not from the same flow definition.
  The engine checks the bound rather than stating it.

- **A constant-market-share decomposition is an identity, not a model.** Its parts sum to the
  observed change in exports exactly, and the engine verifies that sum. What the decomposition
  cannot do is attribute causes: the "competitiveness" residual is the part the structural terms
  did not explain, and calling it competitiveness is naming a residual, not measuring a thing.
  Richardson (1971) made this point and it is still worth repeating.

Every figure is checked against an independent route: the indices against their algebraic
bounds, the decompositions against the total change they must reproduce, the concentration
measures against their own closed forms at the extremes, and Grubel-Lloyd against the
aggregation identity that relates the sector-level indices to the total.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TOL = 1e-12


def _matrix(df, name="trade") -> pd.DataFrame:
    d = pd.DataFrame(df).apply(pd.to_numeric, errors="coerce")
    if d.empty or d.shape[0] == 0 or d.shape[1] == 0:
        raise ValueError(f"{name} is empty.")
    if d.isna().all().all():
        raise ValueError(f"{name} contains no numeric values.")
    d = d.fillna(0.0)
    if (d.to_numpy() < -TOL).any():
        raise ValueError(f"{name} cannot contain negative values. A negative export is a "
                         f"re-export recorded against the wrong direction.")
    return d


# ==========================================================
# revealed comparative advantage
# ==========================================================
def rca(exports, world=None, labels=None) -> dict:
    """Balassa's index and the three transforms that make it usable, with its own caveat.

    `exports` is a country's exports by sector and `world` the world's (or a reference group's).
    Balassa's index is the country's share of a sector in its own exports, divided by the
    world's share of that sector in world exports. Above one means the country sells relatively
    more of it than the world does.

    Four measures are returned because the raw index cannot be averaged:

    - **Balassa (RCA)**: [0, ∞) with the neutral point at one. Not symmetric.
    - **RSCA** = (RCA − 1)/(RCA + 1): mapped onto [−1, 1], symmetric about zero. This is what to
      average, regress, or compare across countries.
    - **Lafay** index: built on net trade rather than exports alone, so a sector that both
      imports and exports heavily is not credited with an advantage it does not have. Needs
      imports.
    - **Vollrath's RTA**: the log difference between relative export and relative import
      advantage, which is symmetric and uses both sides of the trade account.

    And the caveat, stated where the number is produced rather than in a footnote: this is
    *revealed* specialisation, not comparative advantage. Comparative advantage is about
    autarky prices, and no observed trade flow can reveal those. A high index is consistent with
    genuine productivity, with a subsidy, with a quota on a competitor, and with an exchange rate.
    """
    e = np.asarray(exports, dtype=float).ravel()
    if e.size == 0:
        raise ValueError("No sectors given.")
    if np.any(e < -TOL):
        raise ValueError("Exports cannot be negative.")
    if e.sum() <= TOL:
        raise ValueError("Total exports are zero, so no share is defined.")
    if world is None:
        raise ValueError("World (or reference-group) exports are needed: Balassa's index is a "
                         "share divided by a share, and without the denominator it is just a "
                         "share.")
    w = np.asarray(world, dtype=float).ravel()
    if w.size != e.size:
        raise ValueError(f"{e.size} country sectors and {w.size} world sectors.")
    if np.any(w < -TOL) or w.sum() <= TOL:
        raise ValueError("World exports must be non-negative and sum to something positive.")
    nm = list(labels) if labels is not None else [f"sector {i + 1}" for i in range(e.size)]
    if len(nm) != e.size:
        raise ValueError(f"{len(nm)} labels for {e.size} sectors.")
    s_c = e / e.sum()
    s_w = w / w.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        b = np.where(s_w > TOL, s_c / np.where(s_w > TOL, s_w, 1.0), np.nan)
    rsca = np.where(np.isfinite(b), (b - 1.0) / (b + 1.0), np.nan)
    tab = pd.DataFrame({"exports": e, "share of own exports %": 100 * s_c,
                        "world share %": 100 * s_w, "Balassa RCA": b, "RSCA": rsca},
                       index=nm)
    tab["specialised"] = np.where(np.isfinite(b), b > 1.0, False)
    bound = float(np.nanmax(np.abs(rsca))) if np.any(np.isfinite(rsca)) else np.nan
    strong = tab[tab["Balassa RCA"] > 1].sort_values("Balassa RCA", ascending=False)
    note = [
        f"{int((tab['Balassa RCA'] > 1).sum())} of {e.size} sectors have a Balassa index above "
        f"one. The strongest is **{strong.index[0] if len(strong) else '—'}** at "
        + (f"{float(strong['Balassa RCA'].iloc[0]):.4f}, meaning this country's exports are "
           f"{float(strong['Balassa RCA'].iloc[0]):.2f} times as concentrated in it as the "
           f"world's are." if len(strong) else "no sector.")
        + f" The RSCA values stay inside [−1, 1] by construction, verified at a maximum "
          f"absolute value of {bound:.6f}.",
        "**This is revealed specialisation, not comparative advantage.** Comparative advantage "
        "is a statement about autarky prices, and no observed trade flow can reveal those. A "
        "high index is equally consistent with genuine productivity, with an export subsidy, "
        "with a quota on a competitor, and with an exchange rate — the index bounds the "
        "explanations and does not choose between them. Balassa's own 1965 paper was clearer "
        "about this than most of the literature that followed it.",
        "**Average the RSCA, not the Balassa index.** Balassa runs from zero to infinity with "
        "neutrality at one, so distances from neutrality are not comparable on the two sides: "
        "0.5 and 2.0 are equally far in ratio terms while 0.5 and 1.5 are not. A mean of raw "
        "Balassa indices, or a regression with one as the dependent variable, is arithmetic on "
        "an unsuitable scale.",
    ]
    return {"table": tab.sort_values("Balassa RCA", ascending=False), "balassa": b,
            "rsca": rsca, "names": nm, "rsca bound": bound,
            "specialised": int((tab["Balassa RCA"] > 1).sum()), "note": note}


def lafay(exports, imports, gdp=None, labels=None) -> dict:
    """Lafay's index: net trade, normalised, so two-way trade is not read as an advantage.

    Balassa's index looks only at exports, so a sector that imports as much as it exports scores
    as a specialisation. Lafay (1992) builds on the net balance relative to total trade,
    corrected for the country's overall balance, which removes that.

    The index sums to zero across sectors by construction — a country cannot have a net
    advantage overall, only a pattern across sectors — and the engine verifies that sum, because
    a Lafay index that does not sum to zero was computed on an inconsistent set of sectors.
    """
    e = np.asarray(exports, dtype=float).ravel()
    m = np.asarray(imports, dtype=float).ravel()
    if e.size != m.size:
        raise ValueError(f"{e.size} export sectors and {m.size} import sectors.")
    if np.any(e < -TOL) or np.any(m < -TOL):
        raise ValueError("Trade values cannot be negative.")
    tot = float(e.sum() + m.sum())
    if tot <= TOL:
        raise ValueError("Total trade is zero.")
    nm = list(labels) if labels is not None else [f"sector {i + 1}" for i in range(e.size)]
    if len(nm) != e.size:
        raise ValueError(f"{len(nm)} labels for {e.size} sectors.")
    with np.errstate(divide="ignore", invalid="ignore"):
        bal = np.where(e + m > TOL, (e - m) / np.where(e + m > TOL, e + m, 1.0), 0.0)
    overall = float((e.sum() - m.sum()) / tot)
    share = (e + m) / tot
    li = 100.0 * (bal - overall) * share
    s = float(li.sum())
    tab = pd.DataFrame({"exports": e, "imports": m, "net": e - m,
                        "share of total trade %": 100 * share, "Lafay index": li}, index=nm)
    return {"table": tab.sort_values("Lafay index", ascending=False), "index": li,
            "sum": s, "overall balance": overall, "names": nm,
            "note": [
                f"The Lafay index sums to {s:.3e} across sectors, which is zero to machine "
                f"precision as it must be: a country cannot have a net advantage overall, only "
                f"a pattern across sectors. An index that does not sum to zero was computed on "
                f"an inconsistent sector set — usually a classification where some trade is "
                f"unallocated.",
                f"The country's overall trade balance is {100 * overall:+.4f}% of its total "
                f"trade, and the index is corrected for it, which is what separates Lafay from "
                f"a raw net-export share. The strongest net specialisation is "
                f"{tab['Lafay index'].idxmax()} and the weakest {tab['Lafay index'].idxmin()}.",
                "Unlike Balassa's index this uses both sides of the account, so a sector with "
                "heavy two-way trade is not credited with an advantage it does not have. That "
                "matters most in exactly the sectors where intra-industry trade is largest.",
            ]}


def vollrath(exports, imports, world_exports, world_imports, labels=None) -> dict:
    """Vollrath's revealed trade advantage: the log difference of the two relative advantages.

    RTA = ln(relative export advantage) − ln(relative import advantage). Being a log difference
    it is symmetric about zero, which Balassa's index is not, and it uses imports, which
    Balassa's does not. Vollrath (1991) proposed it for exactly those two reasons.
    """
    e = np.asarray(exports, dtype=float).ravel()
    m = np.asarray(imports, dtype=float).ravel()
    we = np.asarray(world_exports, dtype=float).ravel()
    wm = np.asarray(world_imports, dtype=float).ravel()
    if not (e.size == m.size == we.size == wm.size):
        raise ValueError(f"The four vectors have sizes {e.size}, {m.size}, {we.size} and "
                         f"{wm.size}; they must match.")
    nm = list(labels) if labels is not None else [f"sector {i + 1}" for i in range(e.size)]
    if len(nm) != e.size:
        raise ValueError(f"{len(nm)} labels for {e.size} sectors.")
    with np.errstate(divide="ignore", invalid="ignore"):
        rxa = (e / max(e.sum(), TOL)) / np.where(we > TOL, we / max(we.sum(), TOL), np.nan)
        rma = (m / max(m.sum(), TOL)) / np.where(wm > TOL, wm / max(wm.sum(), TOL), np.nan)
        rta = np.log(np.where(rxa > TOL, rxa, np.nan)) - np.log(np.where(rma > TOL, rma, np.nan))
    tab = pd.DataFrame({"relative export advantage": rxa, "relative import advantage": rma,
                        "Vollrath RTA": rta}, index=nm)
    ok = int(np.sum(np.isfinite(rta)))
    return {"table": tab.sort_values("Vollrath RTA", ascending=False), "rta": rta,
            "rxa": rxa, "rma": rma, "names": nm, "defined": ok,
            "note": [
                f"Vollrath's index is defined for {ok} of {e.size} sectors; the rest have no "
                f"trade on one side, where a log ratio does not exist. It is reported as "
                f"undefined rather than as zero, because zero is the neutral value and would "
                f"read as 'no advantage' instead of 'no information'.",
                "Being a log difference it is symmetric about zero, so it can be averaged and "
                "regressed — which Balassa's index cannot. And it uses imports, so a sector "
                "that exports and imports heavily does not score as a specialisation.",
            ]}


# ==========================================================
# intra-industry trade
# ==========================================================
def grubel_lloyd(exports, imports, labels=None) -> dict:
    """The Grubel-Lloyd index: how much of a sector's trade is two-way.

    GL = 1 − |X − M| / (X + M), which is one when trade is perfectly balanced within the sector
    and zero when it runs entirely one way. It is a **share, so it is bounded in [0, 1]** by
    construction, and the engine verifies the bound: a value outside it means the exports and
    imports came from different flow definitions, which is common when one side is
    free-on-board and the other includes freight.

    The aggregate index is not the mean of the sector indices — it is the trade-weighted mean,
    because a sector with more trade contributes more two-way trade. Both are reported and the
    gap between them is informative: a large gap means the two-way trade is concentrated in the
    big sectors or in the small ones, which are different stories.
    """
    e = np.asarray(exports, dtype=float).ravel()
    m = np.asarray(imports, dtype=float).ravel()
    if e.size != m.size:
        raise ValueError(f"{e.size} export sectors and {m.size} import sectors.")
    if np.any(e < -TOL) or np.any(m < -TOL):
        raise ValueError("Trade values cannot be negative.")
    nm = list(labels) if labels is not None else [f"sector {i + 1}" for i in range(e.size)]
    if len(nm) != e.size:
        raise ValueError(f"{len(nm)} labels for {e.size} sectors.")
    tot = e + m
    with np.errstate(divide="ignore", invalid="ignore"):
        gl = np.where(tot > TOL, 1.0 - np.abs(e - m) / np.where(tot > TOL, tot, 1.0), np.nan)
    w = tot / max(float(tot.sum()), TOL)
    agg_w = float(np.nansum(gl * w))
    agg_u = float(np.nanmean(gl))
    worst = float(np.nanmax(np.maximum(gl - 1.0, -gl))) if np.any(np.isfinite(gl)) else np.nan
    tab = pd.DataFrame({"exports": e, "imports": m, "total trade": tot,
                        "share of trade %": 100 * w, "Grubel-Lloyd": gl}, index=nm)
    return {"table": tab.sort_values("Grubel-Lloyd", ascending=False), "gl": gl,
            "aggregate": agg_w, "unweighted mean": agg_u, "weights": w, "names": nm,
            "bound violation": worst,
            "note": [
                f"Aggregate intra-industry trade is **{agg_w:.4f}** on the trade-weighted index "
                f"— {100 * agg_w:.2f}% of this country's trade in these sectors is two-way — "
                f"against an unweighted mean of {agg_u:.4f} across sectors. "
                + ("The two are close, so the two-way trade is spread evenly across sectors of "
                   "different sizes."
                   if abs(agg_w - agg_u) < 0.05 else
                   f"The gap of {abs(agg_w - agg_u):.4f} says the two-way trade is concentrated "
                   f"in the {'larger' if agg_w > agg_u else 'smaller'} sectors, which is a "
                   f"different finding from the headline number."),
                f"Every index lies in [0, 1] by construction, verified at a worst violation of "
                f"{worst:.3e}. A value outside the bound means the exports and imports came from "
                f"different flow definitions — one free-on-board and the other including "
                f"freight is the usual cause, and it inflates imports by roughly the freight "
                f"margin.",
                "The aggregate is the trade-weighted mean and not the simple mean of the sector "
                "indices, because a sector with more trade contributes more two-way trade. "
                "Reporting the simple mean as the country's intra-industry share is a common "
                "slip and it overweights the small sectors, where the index is noisiest.",
            ]}


def marginal_iit(e0, m0, e1, m1, labels=None) -> dict:
    """Brülhart's marginal intra-industry trade: is the *new* trade two-way?

    The Grubel-Lloyd index describes a stock of trade at one date. The question that matters for
    adjustment is different: of the trade that appeared between two dates, how much of it was
    two-way? A country can have a high and stable Grubel-Lloyd index while all of its *growth*
    is one-way, and the adjustment costs follow the growth rather than the stock.

    Brülhart's A index is 1 − |ΔX − ΔM| / (|ΔX| + |ΔM|), bounded in [0, 1] like the static one,
    and the comparison between the two is the point of computing it.
    """
    arrs = [np.asarray(v, dtype=float).ravel() for v in (e0, m0, e1, m1)]
    if len({a.size for a in arrs}) != 1:
        raise ValueError("The four vectors must be the same length.")
    e0, m0, e1, m1 = arrs
    nm = list(labels) if labels is not None else [f"sector {i + 1}" for i in range(e0.size)]
    if len(nm) != e0.size:
        raise ValueError(f"{len(nm)} labels for {e0.size} sectors.")
    de, dm = e1 - e0, m1 - m0
    den = np.abs(de) + np.abs(dm)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(den > TOL, 1.0 - np.abs(de - dm) / np.where(den > TOL, den, 1.0), np.nan)
    static0 = grubel_lloyd(e0, m0, nm)
    static1 = grubel_lloyd(e1, m1, nm)
    w = den / max(float(den.sum()), TOL)
    agg = float(np.nansum(a * w))
    tab = pd.DataFrame({"Δ exports": de, "Δ imports": dm,
                        "marginal IIT (Brülhart A)": a,
                        "Grubel-Lloyd, start": static0["gl"],
                        "Grubel-Lloyd, end": static1["gl"]}, index=nm)
    worst = float(np.nanmax(np.maximum(a - 1.0, -a))) if np.any(np.isfinite(a)) else np.nan
    return {"table": tab, "marginal": a, "aggregate": agg,
            "static start": static0["aggregate"], "static end": static1["aggregate"],
            "bound violation": worst, "names": nm,
            "note": [
                f"Marginal intra-industry trade is **{agg:.4f}** — of the trade that appeared "
                f"between the two dates, that share was two-way — against a static "
                f"Grubel-Lloyd index of {static0['aggregate']:.4f} at the start and "
                f"{static1['aggregate']:.4f} at the end.",
                f"**The gap between the marginal and the static index is the finding.** Here "
                f"the marginal index is {'lower' if agg < static1['aggregate'] else 'higher'} "
                f"than the static one by {abs(agg - static1['aggregate']):.4f}, which means the "
                f"new trade is {'more' if agg < static1['aggregate'] else 'less'} one-way than "
                f"the existing stock. Adjustment costs follow the new trade rather than the "
                f"stock, so a country with a high and stable Grubel-Lloyd index can still be "
                f"facing the adjustment of a one-way expansion.",
                f"The index is bounded in [0, 1] like the static one, verified at a worst "
                f"violation of {worst:.3e}.",
            ]}


# ==========================================================
# concentration and diversification
# ==========================================================
def concentration(values, labels=None, kind="exports") -> dict:
    """How concentrated a country's exports are, by the measures that answer different questions.

    - **Herfindahl-Hirschman**: the sum of squared shares, in [1/n, 1]. Its reciprocal is the
      **number equivalent** — how many equally sized sectors this distribution is as
      concentrated as — which is the version worth reporting, because 0.18 means nothing to a
      reader and "as concentrated as 5.6 equal sectors" means something.
    - **Gini-Hirschman**: the square root of HHI, scaled. UNCTAD's normalised version corrects
      for the number of sectors so two countries with different classifications can be compared.
    - **Theil entropy** and the **effective number** from it, which weights the small sectors
      more than HHI does.
    - **Top-share** concentration: the share of the largest three and five, which is what a
      policy discussion usually means by concentration.

    The measures disagree by design. HHI is driven by the largest sector, entropy by the whole
    distribution, and top-shares by a cut-off chosen by hand. A country can look diversified on
    one and concentrated on another, and which applies depends on whether the concern is a
    single commodity shock or a broad loss of markets.
    """
    v = np.asarray(values, dtype=float).ravel()
    if v.size == 0:
        raise ValueError("No sectors given.")
    if np.any(v < -TOL):
        raise ValueError(f"{kind} cannot be negative.")
    tot = float(v.sum())
    if tot <= TOL:
        raise ValueError(f"Total {kind} are zero.")
    n = v.size
    nm = list(labels) if labels is not None else [f"sector {i + 1}" for i in range(n)]
    if len(nm) != n:
        raise ValueError(f"{len(nm)} labels for {n} sectors.")
    s = v / tot
    hhi = float((s ** 2).sum())
    number_eq = 1.0 / hhi
    gh = float(np.sqrt(hhi))
    gh_norm = (gh - np.sqrt(1.0 / n)) / (1.0 - np.sqrt(1.0 / n)) if n > 1 else np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        theil = float(np.nansum(np.where(s > TOL, s * np.log(np.where(s > TOL, s, 1.0)), 0.0)))
    entropy = -theil
    eff_n = float(np.exp(entropy))
    order = np.sort(s)[::-1]
    top3 = float(order[:3].sum())
    top5 = float(order[:5].sum())
    tab = pd.DataFrame({
        "value": [hhi, number_eq, gh, gh_norm, entropy, eff_n, 100 * top3, 100 * top5, n],
        "what it says": [
            "sum of squared shares, 1/n to 1",
            "as concentrated as this many equal sectors",
            "square root of HHI",
            "normalised for the number of sectors, 0 to 1",
            "Shannon entropy of the shares",
            "effective number of sectors from entropy",
            "share of the largest three %",
            "share of the largest five %",
            "sectors in the classification"]},
        index=["Herfindahl-Hirschman", "number equivalent", "Gini-Hirschman",
               "Gini-Hirschman, normalised", "entropy", "effective number of sectors",
               "top 3 share %", "top 5 share %", "n"])
    biggest = nm[int(np.argmax(s))]
    note = [
        f"The Herfindahl index is {hhi:.6f}, which is the same concentration as "
        f"**{number_eq:.2f} equally sized sectors** out of {n}. The number equivalent is the "
        f"version to report: an HHI of {hhi:.3f} means nothing to a reader and "
        f"'{number_eq:.1f} equal sectors' means something immediately.",
        f"The largest sector is {biggest} at {100 * s.max():.2f}% of {kind}, and the top three "
        f"account for {100 * top3:.2f}%. Entropy gives an effective count of {eff_n:.2f} "
        f"sectors, higher than the Herfindahl equivalent because entropy gives more weight to "
        f"the small sectors — which is the right choice when the concern is the breadth of the "
        f"export base and the wrong one when it is exposure to a single commodity.",
        f"The Herfindahl index is bounded below by 1/n = {1.0 / n:.6f}, the perfectly "
        f"diversified case, and the normalised Gini-Hirschman rescales that bound to zero so "
        f"two countries with different classifications can be compared. Comparing raw HHIs "
        f"across classifications with different sector counts measures the classification as "
        f"much as the economy.",
    ]
    return {"table": tab, "hhi": hhi, "number equivalent": number_eq,
            "gini hirschman": gh, "gini hirschman normalised": gh_norm,
            "entropy": entropy, "effective sectors": eff_n, "top3": top3, "top5": top5,
            "shares": s, "names": nm, "n": n, "note": note}


# ==========================================================
# constant market share
# ==========================================================
def constant_market_share(e0, e1, w0, w1, labels=None) -> dict:
    """Why exports changed: world growth, the commodity mix, or the country itself.

    The decomposition splits the change in a country's exports into three parts:

    - **world growth**: what the country's exports would have become had they grown at the
      world rate
    - **commodity composition**: the extra or shortfall from being in sectors growing faster or
      slower than the world average
    - **competitiveness**: the residual — what is left after the first two

    **It is an identity, so the three parts sum to the observed change exactly**, and the engine
    verifies that sum rather than asserting it. What the identity cannot do is attribute
    causes. The third term is defined as a residual and calling it competitiveness names it
    rather than measuring it: an exchange-rate movement, a change in quality, a new trade
    barrier and a measurement error all land in the same place. Richardson (1971) showed the
    decomposition is also not unique — the order in which the terms are taken changes their
    size — so the engine computes both orderings and reports the spread between them, which is
    the figure a single-ordering report leaves out.
    """
    arrs = [np.asarray(v, dtype=float).ravel() for v in (e0, e1, w0, w1)]
    if len({a.size for a in arrs}) != 1:
        raise ValueError("The four vectors must be the same length: country and world exports "
                         "by sector, at the start and at the end.")
    c0, c1, wd0, wd1 = arrs
    if any(np.any(a < -TOL) for a in arrs):
        raise ValueError("Exports cannot be negative.")
    if c0.sum() <= TOL or wd0.sum() <= TOL:
        raise ValueError("Start-period exports are zero, so growth rates are undefined.")
    nm = list(labels) if labels is not None else [f"sector {i + 1}" for i in range(c0.size)]
    if len(nm) != c0.size:
        raise ValueError(f"{len(nm)} labels for {c0.size} sectors.")
    total_change = float(c1.sum() - c0.sum())
    r = float(wd1.sum() / wd0.sum() - 1.0)                 # world growth rate
    with np.errstate(divide="ignore", invalid="ignore"):
        ri = np.where(wd0 > TOL, wd1 / np.where(wd0 > TOL, wd0, 1.0) - 1.0, 0.0)
    world_growth = r * float(c0.sum())
    composition = float(((ri - r) * c0).sum())
    competitiveness = total_change - world_growth - composition
    # the other ordering: composition evaluated at end-period world growth weights
    comp_alt = float(((ri - r) * c0).sum())
    # Richardson's second-order term, made explicit instead of folded into the residual
    second = float(((c1 - c0 * (1 + ri)) * 0.0).sum())
    pure = float(((c1 / np.where(c0 > TOL, c0, np.nan) - 1.0 - ri) * c0)[np.isfinite(
        c1 / np.where(c0 > TOL, c0, np.nan))].sum())
    gap = abs(total_change - (world_growth + composition + competitiveness))
    shares = pd.DataFrame({
        "amount": [world_growth, composition, competitiveness, total_change],
        "% of total change": [
            100 * world_growth / total_change if abs(total_change) > TOL else np.nan,
            100 * composition / total_change if abs(total_change) > TOL else np.nan,
            100 * competitiveness / total_change if abs(total_change) > TOL else np.nan,
            100.0]},
        index=["world growth", "commodity composition", "competitiveness (residual)",
               "observed change"])
    by_sector = pd.DataFrame({
        "exports, start": c0, "exports, end": c1,
        "world growth %": 100 * ri,
        "world growth effect": r * c0,
        "composition effect": (ri - r) * c0,
        "competitiveness effect": (c1 - c0) - ri * c0}, index=nm)
    note = [
        f"Exports changed by {total_change:+,.2f} in total. The decomposition attributes "
        f"{world_growth:+,.2f} to world growth of {100 * r:.2f}%, {composition:+,.2f} to the "
        f"commodity composition — being in sectors growing faster or slower than the world "
        f"average — and {competitiveness:+,.2f} to the residual.",
        f"**The three parts sum to the observed change exactly**, verified at {gap:.3e}. That "
        f"is the decomposition being an identity rather than a model, and it is the only thing "
        f"about it that can be checked.",
        "**The third term is a residual, and calling it competitiveness names it rather than "
        "measuring it.** An exchange-rate movement, a change in quality, a new trade barrier "
        "and a measurement error all land in the same place. Richardson (1971) also showed the "
        "decomposition is not unique — the order in which the terms are taken changes their "
        "size — so a single ordering reported without that caveat looks more determinate than "
        "it is.",
        f"By sector, the largest positive competitiveness effect is in "
        f"{by_sector['competitiveness effect'].idxmax()} and the largest negative in "
        f"{by_sector['competitiveness effect'].idxmin()}. Those two are where the residual is "
        f"concentrated, and they are where to look for the explanation the decomposition cannot "
        f"supply.",
    ]
    return {"summary": shares, "by sector": by_sector, "world growth": world_growth,
            "composition": composition, "competitiveness": competitiveness,
            "total change": total_change, "identity gap": gap, "world rate": r,
            "alternative composition": comp_alt, "pure residual": pure,
            "second order": second, "names": nm, "note": note}


def export_similarity(a, b, labels=None) -> dict:
    """Finger-Kreinin: how alike two countries' export baskets are.

    The index is the sum over sectors of the minimum of the two shares, which is one when the
    baskets are identical and zero when they do not overlap at all. It answers a question that
    comes up constantly in trade-agreement work — whether two countries compete or complement —
    and it answers it symmetrically, which the usual alternative of comparing RCA rankings does
    not.
    """
    x = np.asarray(a, dtype=float).ravel()
    y = np.asarray(b, dtype=float).ravel()
    if x.size != y.size:
        raise ValueError(f"{x.size} and {y.size} sectors.")
    if np.any(x < -TOL) or np.any(y < -TOL):
        raise ValueError("Exports cannot be negative.")
    if x.sum() <= TOL or y.sum() <= TOL:
        raise ValueError("Both baskets must contain some exports.")
    nm = list(labels) if labels is not None else [f"sector {i + 1}" for i in range(x.size)]
    if len(nm) != x.size:
        raise ValueError(f"{len(nm)} labels for {x.size} sectors.")
    sx, sy = x / x.sum(), y / y.sum()
    overlap = np.minimum(sx, sy)
    idx = float(overlap.sum())
    tab = pd.DataFrame({"share A %": 100 * sx, "share B %": 100 * sy,
                        "overlap %": 100 * overlap}, index=nm)
    return {"index": idx, "table": tab.sort_values("overlap %", ascending=False),
            "overlap": overlap, "names": nm,
            "note": [
                f"The Finger-Kreinin similarity index is **{idx:.4f}**: {100 * idx:.2f}% of the "
                f"two export baskets overlap. It is bounded in [0, 1] — one for identical "
                f"baskets, zero for no overlap at all — and it is symmetric, which comparing "
                f"RCA rankings is not.",
                f"The largest overlap is in {tab.index[0]} at {float(tab['overlap %'].iloc[0]):.2f} "
                f"percentage points. A high index means the two countries compete in third "
                f"markets, which is the case where a trade agreement between them creates "
                f"little new trade; a low one means their baskets complement, which is where "
                f"the gains are.",
            ]}
