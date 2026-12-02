"""v1.15.1 incomplete block designs, validated against agricolae 1.3.8 (BIB.test, DAU.test, design.alpha) on the
published examples of Kuehl (2001) and Federer's augmented design. Reference: tests/fixtures/v1151/r_results.json."""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analytics import ibd  # noqa: E402

D = os.path.join(os.path.dirname(__file__), "fixtures", "v1151")
R = json.load(open(os.path.join(D, "r_results.json")))


def test_bib_analysis_matches_agricolae():
    d = pd.read_csv(os.path.join(D, "bib_kuehl.csv"))
    m = ibd.analyse(d, "block", "trt", "y", method="tukey")
    ref = pd.DataFrame(R["bib"]["means"]).set_index("trt")
    ref.index = ref.index.astype(str)
    mine = m.means.set_index("Treatment")
    assert np.abs(mine.loc[ref.index, "Adjusted mean"].to_numpy() - ref["mean.adj"].to_numpy()).max() < 1e-9
    assert np.abs(mine.loc[ref.index, "Unadjusted mean"].to_numpy() - ref["monovinyl"].to_numpy()).max() < 1e-9
    assert np.abs(mine.loc[ref.index, "SE"].to_numpy() - ref["SE"].to_numpy()).max() < 1e-6
    par, stat = R["bib"]["parameters"], R["bib"]["statistics"]
    assert m.parameters["lambda"] == par["lambda"] and m.parameters["treatments"] == par["treatmeans"]
    assert m.parameters["blocks"] == par["blocks"] and m.parameters["block size"] == par["blockSize"]
    assert m.parameters["replicates"] == par["r"] and m.parameters["balanced"]
    assert abs(m.parameters["efficiency"] - stat["Efficiency"]) < 1e-9
    assert abs(m.cv - stat["CV"]) < 1e-6 and abs(m.grand - stat["Mean"]) < 1e-9
    an = m.anova_trt.set_index("Source")
    ref_an = pd.DataFrame(R["bib"]["anova"]).set_index("Source")
    assert abs(an.loc["Blocks (unadjusted)", "SS"] - ref_an.loc["run", "SS"]) < 1e-6
    assert abs(an.loc["trt (adjusted)", "SS"] - ref_an.loc["factor(psi)", "SS"]) < 1e-6
    assert abs(an.loc["trt (adjusted)", "F"] - ref_an.loc["factor(psi)", "F"]) < 1e-6
    assert abs(m.mse - ref_an.loc["Residuals", "MS"]) < 1e-9 and m.dfe == int(ref_an.loc["Residuals", "df"])
    # Tukey letters on the adjusted means
    gref = {round(g["monovinyl"], 6): g["groups"] for g in R["bib"]["groups"]}
    for _, r in m.means.iterrows():
        assert r["Groups"] == gref[round(r["Adjusted mean"], 6)]
    # the standard error of a difference is the classic sqrt(2 k MSE / (lambda t))
    k, lam, t = 3, 3, 5
    assert abs(m.sed["SED"].iloc[0] - np.sqrt(2 * k * m.mse / (lam * t))) < 1e-9


def test_augmented_matches_agricolae():
    d = pd.read_csv(os.path.join(D, "dau.csv"))
    a = ibd.analyse_augmented(d, "block", "trt", "y", ["A", "B", "C", "D"])
    ref = pd.DataFrame(R["dau"]["means"]).set_index("trt")
    mine = a["means"].set_index("trt")
    assert np.abs(mine.loc[ref.index, "Adjusted mean"].to_numpy() - ref["mean.adj"].to_numpy()).max() < 1e-9
    assert abs(a["cv"] - R["dau"]["statistics"]["CV"]) < 0.05
    sed = a["sed"].set_index("Comparison")["SED"]
    nb, nc, mse = 3, 4, a["mse"]
    assert abs(sed["Two check treatments"] - np.sqrt(2 * mse / nb)) < 1e-12
    assert abs(sed["Two new entries in the same block"] - np.sqrt(2 * mse)) < 1e-12
    assert abs(sed["Two new entries in different blocks"] - np.sqrt(2 * mse * (1 + 1 / nc))) < 1e-12
    assert abs(sed["A new entry and a check"] - np.sqrt(mse * (1 + 1 / nb + 1 / nc - 1 / (nb * nc)))) < 1e-12
    an = a["anova"].set_index("Source")
    ref_b = pd.DataFrame(R["dau"]["block_adjusted"]).set_index("Source")
    assert abs(an.loc["trt (unadjusted)", "SS"] - ref_b.loc["ft", "SS"]) < 1e-6
    assert abs(an.loc["Blocks (adjusted)", "SS"] - ref_b.loc["fb", "SS"]) < 1e-6
    assert abs(an.loc["Blocks (adjusted)", "F"] - ref_b.loc["fb", "F"]) < 1e-6
    assert abs(an.loc["  Checks", "SS"] - 52.9166666667) < 1e-6          # agricolae's "Control"
    assert abs(an.loc["  New entries", "SS"] - 505.875) < 1e-6           # agricolae's "Augmented"
    assert abs(an.loc["  Checks vs new entries", "SS"] - 16.875) < 1e-6
    ref_t = pd.DataFrame(R["dau"]["trt_adjusted"]).set_index("Source")
    assert abs(a["mse"] - ref_t.loc["Residuals", "MS"]) < 1e-9 and a["dfe"] == int(ref_t.loc["Residuals", "df"])
    gref = {g["_row"]: g["groups"] for g in R["dau"]["groups"]}
    for _, r in a["means"].iterrows():
        assert r["Groups"] == gref[r["trt"]], r["trt"]


@pytest.mark.parametrize("t,k", [(5, 3), (7, 3), (9, 3), (13, 4), (11, 5), (4, 2), (16, 4), (25, 5), (7, 4)])
def test_bib_generation_is_balanced(t, k):
    par = ibd.bib_parameters(t, k)
    d = ibd.design_bib([f"T{i + 1}" for i in range(t)], k, seed=3)
    book = d["book"]
    assert len(book) == par["b"] * k
    assert book.groupby("block").size().nunique() == 1 and book.groupby("block").size().iloc[0] == k
    rep = book.groupby("treatment").size()
    assert rep.nunique() == 1 and rep.iloc[0] == par["r"]
    C = d["concurrence"].to_numpy()
    off = C[~np.eye(t, dtype=bool)]
    assert set(off) == {par["lambda"]}, sorted(set(off))
    assert abs(ibd.efficiency_from_book(book) - par["E"]) < 1e-9
    assert abs(par["E"] - par["lambda"] * t / (par["r"] * k)) < 1e-12


def test_bib_parameters_and_failure():
    assert ibd.bib_parameters(7, 3) == {"t": 7, "k": 3, "lambda": 1, "r": 3, "b": 7, "E": 7 / 9}
    with pytest.raises(ValueError):
        ibd.bib_parameters(5, 5)
    with pytest.raises(ValueError):
        ibd.bib_parameters(5, 1)


@pytest.mark.parametrize("t,k,r,series", [(12, 3, 3, "III"), (30, 3, 2, "I"), (24, 4, 3, "III"), (20, 4, 4, "IV"),
                                          (15, 3, 3, "II")])
def test_alpha_designs(t, k, r, series):
    d = ibd.design_alpha([f"G{i + 1}" for i in range(t)], k, r, seed=5)
    p, book = d["parameters"], d["book"]
    assert p["series"] == series and p["s"] == t // k
    assert len(book) == t * r and book.groupby("block").size().unique().tolist() == [k]
    assert book.groupby("treatment").size().unique().tolist() == [r]
    # resolvable: every replicate holds every entry exactly once
    assert (book.groupby(["replication", "treatment"]).size() == 1).all()
    off = d["concurrence"].to_numpy()[~np.eye(t, dtype=bool)]
    assert off.max() <= 2 and p["E (realised)"] < p["E (upper bound)"] + 1e-9
    assert abs(p["E (upper bound)"] - (t - 1) * (r - 1) / ((t - 1) * (r - 1) + r * (t // k - 1))) < 1e-12


def test_alpha_efficiency_matches_agricolae():
    """agricolae::design.alpha reports E = (t-1)(r-1) / [(t-1)(r-1) + r(s-1)] — 0.7096774 for 12 entries, k=3, r=3."""
    p = ibd.design_alpha([f"G{i + 1}" for i in range(12)], 3, 3, seed=5)["parameters"]
    assert abs(p["E (upper bound)"] - 0.7096774193548387) < 1e-12


@pytest.mark.parametrize("t,r", [(9, 3), (16, 3), (25, 4), (49, 3), (16, 5)])
def test_lattice_designs(t, r):
    d = ibd.design_lattice([f"G{i + 1}" for i in range(t)], r, seed=4)
    book, p = d["book"], d["parameters"]
    k = p["k"]
    assert k * k == t and len(book) == t * r
    assert book.groupby("block").size().unique().tolist() == [k]
    assert book.groupby("treatment").size().unique().tolist() == [r]
    assert (book.groupby(["replication", "treatment"]).size() == 1).all()
    off = d["concurrence"].to_numpy()[~np.eye(t, dtype=bool)]
    assert off.max() <= 1 or r > k + 1          # a lattice has lambda 0/1 up to k+1 replicates
    if r == k + 1:                              # the balanced lattice is a balanced incomplete block design
        assert set(off) == {1}


def test_lattice_and_alpha_analysis_recover_treatment_effects():
    """On data generated with known treatment and block effects, the adjusted means recover the treatments."""
    rng = np.random.default_rng(11)
    t, k, r = 16, 4, 3
    d = ibd.design_lattice([f"G{i + 1}" for i in range(t)], r, seed=2)["book"]
    eff = dict(zip([f"G{i + 1}" for i in range(t)], np.linspace(0, 6, t)))
    blk = {b: rng.normal(0, 3) for b in d["block"].unique()}
    d["y"] = 10 + d["treatment"].map(eff) + d["block"].map(blk) + rng.normal(0, 0.3, len(d))
    m = ibd.analyse(d, "block", "treatment", "y", replication="replication")
    adj = m.means.set_index("Treatment")["Adjusted mean"]
    unadj = m.means.set_index("Treatment")["Unadjusted mean"]
    true = pd.Series(eff) + 10
    assert np.corrcoef(adj.reindex(true.index), true)[0, 1] > 0.995
    # removing the block effects helps: the adjusted means are closer to the truth than the raw ones
    assert float(((adj.reindex(true.index) - true) ** 2).mean()) < float(((unadj.reindex(true.index) - true) ** 2).mean())
    assert m.parameters["efficiency"] > 0.6 and m.dfe > 0
    assert an_ok(m.anova_trt) and an_ok(m.anova_block)


def an_ok(an):
    tot = an[an["Source"] == "Total"]
    rest = an[~an["Source"].isin(["Total"])]
    return abs(rest["SS"].sum() - float(tot["SS"].iloc[0])) < 1e-6 and int(rest["df"].sum()) == int(tot["df"].iloc[0])


def test_augmented_generation():
    d = ibd.design_augmented(["C1", "C2", "C3"], [f"N{i + 1}" for i in range(20)], blocks=4, seed=1)
    book, p = d["book"], d["parameters"]
    assert p["checks"] == 3 and p["new"] == 20 and p["blocks"] == 4
    assert len(book) == 3 * 4 + 20
    assert (book[book["kind"] == "check"].groupby("treatment").size() == 4).all()
    assert (book[book["kind"] == "new"].groupby("treatment").size() == 1).all()
    assert book.groupby("block")["treatment"].apply(lambda s: s.isin(["C1", "C2", "C3"]).sum()).eq(3).all()
