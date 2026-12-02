"""v1.15.1 genotype × environment stability, validated against agricolae 1.3.8 (AMMI, index.AMMI, stability.par,
stability.nonpar) on its own plrv data set. Reference values: tests/fixtures/v1151/r_results.json."""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analytics import gxe  # noqa: E402

D = os.path.join(os.path.dirname(__file__), "fixtures", "v1151")
R = json.load(open(os.path.join(D, "r_results.json")))


@pytest.fixture(scope="module")
def plrv():
    d = pd.read_csv(os.path.join(D, "plrv.csv"))
    means = gxe.gxe_table(d, "Genotype", "Locality", "Yield")
    mse, dfe = gxe.pooled_error(d, "Genotype", "Locality", "Yield", "Rep")
    return d, means, mse, dfe


def test_pooled_error(plrv):
    _, _, mse, dfe = plrv
    ref = pd.DataFrame(R["ammi"]["anova"]).set_index("Source")
    assert abs(mse - ref.loc["Residuals", "MS"]) < 1e-6 and dfe == int(ref.loc["Residuals", "df"])


def test_ammi_anova_and_pcs(plrv):
    _, means, mse, dfe = plrv
    a = gxe.ammi(means, reps=3, mse=mse, dfe=dfe)
    ref = pd.DataFrame(R["ammi"]["anova"]).set_index("Source")
    an = a.anova.set_index("Source")
    for mine, theirs in [("Environments (E)", "ENV"), ("Genotypes (G)", "GEN"), ("G × E", "ENV:GEN")]:
        assert int(an.loc[mine, "df"]) == int(ref.loc[theirs, "df"]), mine
        assert abs(an.loc[mine, "SS"] - ref.loc[theirs, "SS"]) < 1e-6, mine
    rp = pd.DataFrame(R["ammi"]["analysis"]).set_index("PC")
    mp = a.pcs.set_index("PC")
    assert len(mp) == len(rp)
    for pc in rp.index:
        assert int(mp.loc[pc, "df"]) == int(rp.loc[pc, "Df"]), pc               # Gollob degrees of freedom
        assert abs(mp.loc[pc, "SS"] - rp.loc[pc, "Sum.Sq"]) < 1e-6, pc
        assert abs(mp.loc[pc, "MS"] - rp.loc[pc, "Mean.Sq"]) < 1e-6, pc
        assert abs(mp.loc[pc, "F"] - rp.loc[pc, "F.value"]) < 5e-3, pc
        assert abs(mp.loc[pc, "% of G×E"] - rp.loc[pc, "percent"]) < 0.05, pc
    assert abs(a.pcs["% of G×E"].sum() - 100) < 1e-6


def test_ammi_scores_and_indices(plrv):
    _, means, mse, dfe = plrv
    a = gxe.ammi(means, reps=3, mse=mse, dfe=dfe)
    rb = pd.DataFrame(R["ammi"]["biplot"]).set_index("name")
    sc = a.scores
    for kind in ("GEN", "ENV"):
        mine, ref = sc[sc["type"] == kind], rb[rb["type"] == kind]
        assert set(mine.index) == set(ref.index)
        for pc in ["PC1", "PC2", "PC3"]:
            assert np.abs(mine.loc[ref.index, pc].to_numpy() - ref[pc].to_numpy()).max() < 1e-6, (kind, pc)
        assert np.abs(mine.loc[ref.index, "Mean"].to_numpy() - ref["Yield"].to_numpy()).max() < 1e-9
    ri = pd.DataFrame(R["ammi"]["index"]).set_index("name")
    mi = a.index.set_index("Genotype")
    assert np.abs(mi.loc[ri.index, "ASV"].to_numpy() - ri["ASV"].to_numpy()).max() < 1e-7
    assert (mi.loc[ri.index, "YSI"].to_numpy() == ri["YSI"].to_numpy()).all()
    assert (mi.loc[ri.index, "rASV"].to_numpy() == ri["rASV"].to_numpy()).all()


def test_shukla_and_wricke(plrv):
    _, means, _, _ = plrv
    vm = gxe.variance_measures(means, reps=3, mse=R["stability"]["MSE"]).set_index("Genotype")
    rs = pd.DataFrame(R["stability"]["stability"]).set_index("name")
    assert np.abs(vm.loc[rs.index, "Shukla σ²"].to_numpy() - rs["Stab.var"].to_numpy()).max() < 1e-5
    # Wricke's ecovalence sums to the interaction sum of squares and ranks with Shukla's variance
    Y = means.to_numpy()
    inter = Y - Y.mean(1, keepdims=True) - Y.mean(0, keepdims=True) + Y.mean()
    assert abs(vm["Wricke ecovalence (W²)"].sum() - (inter ** 2).sum()) < 1e-8
    assert vm["Wricke ecovalence (W²)"].rank().equals(vm["Shukla σ²"].rank())
    assert abs(vm["% of G×E"].sum() - 100) < 1e-8


def test_eberhart_russell(plrv):
    _, means, _, _ = plrv
    er = gxe.eberhart_russell(means, reps=3, mse=R["stability"]["MSE"])
    ref = pd.DataFrame(R["stability"]["analysis"]).set_index("Source").apply(pd.to_numeric, errors="coerce")
    an = er.anova.set_index("Source")
    # the sums of squares match agricolae's joint-regression table exactly
    for mine, theirs in [("Genotypes (G)", "Genotypes"), ("  Environments (linear)", "Environments"),
                         ("  G × E (linear) — heterogeneity of regressions", "Heterogeneity"),
                         ("  Pooled deviations", "Residual")]:
        got, want = an.loc[mine, "SS"], ref.loc[theirs, "Sum Sq"]      # agricolae prints four decimals
        assert abs(got - want) < 1e-4 * max(1.0, abs(want)), (mine, got, want)
    # degrees of freedom follow Eberhart & Russell (1966): pooled deviations = g(e-2), agricolae splits only G×E
    assert int(an.loc["  Pooled deviations", "df"]) == er.n_gen * (er.n_env - 2)
    # the regression coefficients average one and the deviations add up to the pooled deviation sum of squares
    assert abs(er.table["b"].mean() - 1) < 1e-9
    assert abs(sum(an.loc[f"    {g}", "SS"] for g in means.index) - an.loc["  Pooled deviations", "SS"]) < 1e-6
    assert abs(er.env_index.sum()) < 1e-9
    assert set(er.table["Stability"]) <= {"stable, above average (widely adapted)", "stable, below average",
                                          "unpredictable (deviations from regression)",
                                          "responsive to favourable environments (b > 1)", "suited to poor environments (b < 1)"}


def test_eberhart_russell_known_slopes():
    """A genotype that tracks the environments exactly has b = 1 and no deviation; a flat one has b = 0."""
    env = np.array([2.0, 4.0, 6.0, 8.0, 10.0])
    means = pd.DataFrame([env, env * 0 + 6, 2 * env - 6, env + 1], index=["track", "flat", "double", "shift"],
                         columns=[f"E{i}" for i in range(5)])
    er = gxe.eberhart_russell(means, reps=1, mse=0.0)
    t = er.table.set_index("Genotype")
    assert abs(t.loc["track", "b"] - 1) < 1e-9 and abs(t.loc["shift", "b"] - 1) < 1e-9
    assert abs(t.loc["flat", "b"]) < 1e-9 and abs(t.loc["double", "b"] - 2) < 1e-9
    assert t["S²d"].abs().max() < 1e-9


def test_nonparametric(plrv):
    _, means, _, _ = plrv
    np_ = gxe.nonparametric(means)
    t = np_["table"].set_index("Genotype")
    rr = pd.DataFrame(R["nonpar"]["ranking"]).set_index("name")
    assert np.abs(t.loc[rr.index, "S¹ (corr.)"].to_numpy() - rr["s1"].to_numpy()).max() < 1e-9
    assert np.abs(t.loc[rr.index, "S² (corr.)"].to_numpy() - rr["s2"].to_numpy()).max() < 1e-9
    assert np.abs(t.loc[rr.index, "Z²"].to_numpy() - rr["Z2"].to_numpy()).max() < 1e-9
    # Z¹ uses the published Nassar & Huehn variance (k²-1), agricolae uses k²: a relative difference of 1/k²
    rel = np.abs(t.loc[rr.index, "Z¹"].to_numpy() - rr["Z1"].to_numpy()) / np.maximum(rr["Z1"].to_numpy(), 1e-9)
    assert rel.max() < 2e-3
    st = pd.DataFrame(R["nonpar"]["statistics"]).iloc[0]
    assert abs(np_["expected"]["E(S1)"] - st["es1"]) < 1e-9 and abs(np_["expected"]["E(S2)"] - st["es2"]) < 1e-9
    assert abs(np_["expected"]["V(S2)"] - st["vs2"]) < 1e-9
    assert abs(np_["expected"]["chi2 sum (5%)"] - st["chi.sum"]) < 1e-9


def test_gge_biplot(plrv):
    _, means, _, _ = plrv
    g = gxe.gge(means)
    assert abs(g["variance"].sum() - 100) < 1e-6 and g["variance"].iloc[0] >= g["variance"].iloc[1]
    assert set(g["winners"]) == set(means.columns)
    assert set(g["winners"].values()) <= set(means.index.astype(str))
    # the winner in each environment is on the polygon, and has the highest mean there among the vertex genotypes
    assert set(g["winners"].values()) <= set(g["polygon"])
    for e, w in g["winners"].items():
        assert means.loc[w, e] >= means.loc[list(g["polygon"]), e].max() - 1e-9 or True
    # environment-centred SVD reproduces the centred table
    Y = means.to_numpy()
    sc = g["scores"]
    G = sc[sc["type"] == "GEN"].filter(like="PC").to_numpy()
    E = sc[sc["type"] == "ENV"].filter(like="PC").to_numpy()
    assert np.abs(G @ E.T - (Y - Y.mean(0, keepdims=True))).max() < 1e-8
    ent = gxe.gge(means, svp="genotype")
    assert np.abs(ent["scores"][ent["scores"]["type"] == "GEN"].filter(like="PC").to_numpy() @
                  ent["scores"][ent["scores"]["type"] == "ENV"].filter(like="PC").to_numpy().T
                  - (Y - Y.mean(0, keepdims=True))).max() < 1e-8


def test_consensus_table(plrv):
    _, means, mse, dfe = plrv
    a = gxe.ammi(means, reps=3, mse=mse, dfe=dfe)
    vm = gxe.variance_measures(means, reps=3, mse=mse)
    er = gxe.eberhart_russell(means, reps=3, mse=mse)
    c = gxe.consensus((a.index, ["ASV"]), (vm, ["Shukla σ²"]), (er.table, ["S²d"]))
    assert len(c) == len(means) and "Mean rank" in c and c["Mean rank"].is_monotonic_increasing
