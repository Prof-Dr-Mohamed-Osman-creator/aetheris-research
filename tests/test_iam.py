"""v1.13 §2.6: integrated assessment models validated against published outputs.

* DICE-2016R2 — the GAMS optimal run (MimiDICE2016R2 data) and the MimiDICE2016R2 SCC validation file.
* RICE-2010 — the Excel base case (MimiRICE2010 validation data).
* PAGE09 — the PAGE09 Excel validation files shipped with MimiPAGE2009.
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
V = os.path.join(ROOT, "docs", "validation", "iam")

from analytics import iam, page09 as pg, rice  # noqa: E402


@pytest.fixture(scope="module")
def gams():
    return pd.read_csv(os.path.join(V, "dice2016r2_gams_outputs.csv"), encoding="latin1")


def _col(g, start):
    return g[[c for c in g.columns if c.startswith(start)][0]].to_numpy()


def test_dice_simulation_reproduces_gams(gams):
    W, d = iam.simulate(iam.DICE2016R2, gams["Emissions Control Rate"].to_numpy(), gams["Savings rate, S"].to_numpy())
    assert abs(W - gams["Welfare"].iloc[0]) < 1e-6
    for mine, theirs in (("TATM", "Atmospheric Temperature"), ("MAT", "Atmospheric concentration, GtC"), ("YGROSS", "Gross output"),
                         ("CPC", "Consumption Per Capita"), ("E", "Total Emissions"), ("K", "Capital")):
        a, b = d[mine].to_numpy()[:60], _col(gams, theirs)[:60]
        assert np.max(np.abs(a - b) / np.abs(b)) < 1e-7, mine


def test_dice_optimum_matches_gams(gams):
    r = iam.default_solution()
    assert r.info["converged"]
    assert abs(r.welfare - gams["Welfare"].iloc[0]) < 1e-3
    assert np.max(np.abs(r.paths["MIU"].to_numpy()[:38] - gams["Emissions Control Rate"].to_numpy()[:38])) < 2e-3
    assert np.max(np.abs(r.paths["S"].to_numpy()[:38] - gams["Savings rate, S"].to_numpy()[:38])) < 1e-3
    assert 30 < r.scc[2020] < 40 and r.scc[2050] > r.scc[2020]
    d = r.paths.set_index("Year")
    assert abs(d.loc[2100, "TATM"] - 3.5) < 0.1


def test_dice_pulse_scc_matches_mimi():
    c = pd.read_csv(os.path.join(V, "dice2016r2_excel_base_controls.csv"))
    _, base = iam.simulate(iam.DICE2016R2, c["MIU"].to_numpy(), c["S"].to_numpy())
    v = pd.read_csv(os.path.join(V, "dice2016r2_mimi_scc.csv"))
    for _, row in v[v.year == 2020].iterrows():
        sc = iam.scc_pulse(base, iam.DICE2016R2, 2020, row.prtp, row.eta, int(row.last_year))["SCC"]
        assert abs(sc - row.SC) / row.SC < 1e-8


def test_dice_scenarios_ordering():
    opt = iam.default_solution()
    bau = iam.run_scenario("bau", warm=opt)
    st = iam.run_scenario("stern", warm=opt)
    assert bau.paths.set_index("Year").loc[2100, "TATM"] > opt.paths.set_index("Year").loc[2100, "TATM"]
    assert abs(bau.paths.set_index("Year").loc[2100, "TATM"] - 4.1) < 0.15          # Nordhaus (2018): ≈4.1 °C baseline
    assert st.scc[2020] > 5 * opt.scc[2020]
    assert iam.compare({"opt": opt, "bau": bau})["PV damages 2015–2300 @3% (tril. $)"].iloc[1] > 0


def test_rice_reproduces_excel():
    r = rice.base()
    vd = os.path.join(V, "rice2010")
    for f, k in (("climatedynamics-TATM", "TATM"), ("co2cycle-MAT", "MAT"), ("emissions-E", "E"), ("sealevelrise-TOTALSLR", "TOTALSLR")):
        ref = pd.read_csv(os.path.join(vd, f + ".csv")).iloc[:, 0].to_numpy(float)
        assert np.nanmax(np.abs(r.glob[k].to_numpy() - ref) / np.abs(ref)) < 1e-10, k
    for f, k in (("grosseconomy-YGROSS", "YGROSS"), ("neteconomy-CPC", "CPC"), ("damages-DAMFRAC", "DAMFRAC"), ("emissions-ABATECOST", "ABATECOST")):
        ref = pd.read_csv(os.path.join(vd, f + ".csv")).to_numpy(float)
        ok = np.isfinite(ref)
        assert np.max(np.abs(r.reg(k).to_numpy()[ok] - ref[ok]) / np.maximum(np.abs(ref[ok]), 1e-12)) < 1e-10, k
    assert abs(r.welfare - pd.read_csv(os.path.join(vd, "welfare-UTILITY.csv")).iloc[0, 0]) < 1e-8


def test_rice_policy_and_scc():
    b = rice.base()
    s1, s2, s3 = rice.scc(b)["world"], rice.scc(b, last_year=2295)["world"], rice.scc(b, last_year=2295, prtp=0.02)["world"]
    assert s2 < s1 and s3 < s2                                                       # the MimiRICE2010 test relations
    p = rice.uniform_price(40, 0.03)
    assert p.glob.loc[2105, "TATM"] < b.glob.loc[2105, "TATM"] and p.welfare > b.welfare
    c = rice.uniform_price(40, 0.03, coalition=["US", "EU"])
    assert b.glob.loc[2105, "TATM"] > c.glob.loc[2105, "TATM"] > p.glob.loc[2105, "TATM"]


def test_page09_reproduces_excel():
    a = pg.run()
    vd = os.path.join(V, "page09")
    for f, k, tol in (("rt_g_globaltemperature", "rt_g", 1e-9), ("rtl_realizedtemperature", "rtl", 1e-7), ("s_sealevel", "s", 1e-7),
                      ("c_co2concentration", "c_co2", 1e-8), ("ft_totalforcing", "ft", 1e-8), ("gdp", "gdp", 1e-6),
                      ("cons_percap_aftercosts", "cons_after", 1e-9), ("isat_ImpactinclSaturationandAdaptation_Market", "isat_m", 1e-6),
                      ("rcons_per_cap_DiscRemainConsumption", "rcons_dis", 1e-9), ("addt_equityweightedimpact_discountedaggregated", "addt", 1e-8)):
        ref = np.asarray(pg._read(os.path.join(vd, f + ".csv")))
        assert np.nanmax(np.abs(a.out[k] - ref) / np.maximum(np.abs(ref), 1e-12)) < tol, f
    assert abs(a.te - 213208136.69903600) / 213208136.699 < 1e-9
    b = pg.run(policy="policy-b")
    assert np.max(np.abs(b.out["rt_g"] - pg._read(os.path.join(vd, "policy-b", "rt_g_globaltemperature.csv")))) < 1e-9
    assert abs(b.te - 224812034.49558273) / 224812034.5 < 1e-9


def test_page09_scc_relations():
    s1 = pg.scc(2020)["SCC"]
    assert pg.scc(2020, params={"emuc": 0.0, "ptp": 3.0})["SCC"] < s1               # higher discounting → lower SCC
    assert pg.scc(2020, params={"tcr": 2.2})["SCC"] > s1                            # higher climate response → higher SCC
    assert pg.scc(2050)["SCC"] > s1
    mc = pg.monte_carlo(40, seed=3)
    assert len(mc) == 40 and mc["SCC"].mean() > mc["SCC"].median()                 # right-skewed distribution
