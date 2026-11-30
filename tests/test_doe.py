"""v1.15 Design & Analysis of Experiments, validated against R 4.3 (agricolae 1.3.8, stats::aov with Error strata,
multcomp). Reference values: tests/fixtures/v115/r_results.json, produced by tools/make_v115_fixtures.py + tools/v115_fixtures.R."""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analytics import doe, doe_report  # noqa: E402

D = os.path.join(os.path.dirname(__file__), "fixtures", "v115")
R = json.load(open(os.path.join(D, "r_results.json")))


def rd(name):
    return pd.read_csv(os.path.join(D, name))


def ref_table(rows):
    t = pd.DataFrame(rows)
    return t.set_index("Source")


def check_terms(a, ref, mapping, F=True, tol=1e-8):
    for mine, theirs in mapping.items():
        m = a.table.set_index("Source").loc[mine]
        r = ref.loc[theirs]
        assert int(m["df"]) == int(r["df"]), (mine, m["df"], r["df"])
        assert abs(m["SS"] - r["SS"]) < tol * max(1, abs(r["SS"])), (mine, m["SS"], r["SS"])
        if F and r.get("F") is not None and np.isfinite(r["F"]):
            assert abs(m["F"] - r["F"]) < 1e-6 * max(1, abs(r["F"])), (mine, m["F"], r["F"])
            assert abs(m["p-value"] - r["p"]) < 1e-8, (mine, m["p-value"], r["p"])


def letters(sep):
    return dict(zip(sep["means"]["Treatment"].astype(str).str.replace("·", ":"), sep["means"]["Groups"]))


def ref_letters(rows):
    return {str(r["trt"]): r["groups"] for r in rows}


# ------------------------------------------------------------------ CRD and every mean-separation method
@pytest.fixture(scope="module")
def crd():
    return doe.analyse(rd("crd.csv"), "dry_weight_g", "crd", {"treatment": "treatment"})


def test_crd_anova(crd):
    check_terms(crd, ref_table(R["crd"]["anova"]), {"treatment": "treatment", "Residual": "Residuals"})


@pytest.mark.parametrize("method,key", [("lsd", "lsd"), ("bonferroni", "bonf"), ("tukey", "tukey"), ("duncan", "duncan"), ("snk", "snk"),
                                        ("scheffe", "scheffe")])
def test_crd_letters(crd, method, key):
    assert letters(doe.effect_means(crd, "treatment", method)) == ref_letters(R["crd"][key])


def test_crd_critical_values(crd):
    assert abs(doe.effect_means(crd, "treatment", "lsd")["msd"] - R["crd"]["lsd_stat"]["LSD"]) < 1e-9
    assert abs(doe.effect_means(crd, "treatment", "tukey")["msd"] - R["crd"]["tukey_stat"]["MSD"]) < 1e-7
    assert np.allclose(doe.effect_means(crd, "treatment", "duncan")["msd"], R["crd"]["duncan_range"], atol=1e-8)


def test_dunnett(crd):
    s = doe.effect_means(crd, "treatment", "dunnett", control="Control")
    ref = dict(zip([n.replace(" - ", " − ") for n in R["crd"]["dunnett"]["names"]], R["crd"]["dunnett"]["p"]))
    got = dict(zip(s["pairs"]["Comparison"], s["pairs"]["p-value"]))
    for k, p in ref.items():                       # multivariate-t integration has Monte-Carlo error in R (mvtnorm) and scipy
        assert abs(got[k] - p) < 2e-3 + 0.05 * p, (k, got[k], p)
    assert abs(s["critical"] - R["crd"]["dunnett"]["crit"]) < 5e-3


def test_crd_assumptions(crd):
    t = doe.assumptions(crd).set_index("Test")
    assert abs(t.loc["Bartlett (homogeneity of variances)", "Statistic"] - R["crd"]["bartlett"]) < 1e-9


# ------------------------------------------------------------------ RCBD, non-additivity, trend
def test_rcbd():
    a = doe.analyse(rd("rcbd.csv"), "grain_yield_t_ha", "rcbd", {"block": "block", "treatment": "n_rate"})
    check_terms(a, ref_table(R["rcbd"]["anova"]), {"Block": "block", "n_rate": "n", "Residual": "Residuals"})
    assert letters(doe.effect_means(a, "n_rate", "duncan")) == ref_letters(R["rcbd"]["duncan"])
    assert letters(doe.effect_means(a, "n_rate", "lsd")) == ref_letters(R["rcbd"]["lsd"])
    na = doe.nonadditivity(a)
    assert abs(na["F"] - R["rcbd"]["nonadd"]["F"]) < 1e-8 and abs(na["SS"] - R["rcbd"]["nonadd"]["SS"]) < 1e-10
    assert abs(a.cv()["Residual"] - R["rcbd"]["cv"]) < 1e-9
    tr = doe.trend(a, "n_rate").set_index("Contrast")
    ref = ref_table(R["rcbd"]["trend"])
    for mine, theirs in (("Linear", "n: L"), ("Quadratic", "n: Q"), ("Cubic", "n: C")):
        assert abs(tr.loc[mine, "SS"] - ref.loc[theirs, "SS"]) < 1e-9 and abs(tr.loc[mine, "F"] - ref.loc[theirs, "F"]) < 1e-6
    assert abs(tr["SS"].sum() - ref.loc["n", "SS"]) > 0          # cubic of 5 df: L+Q+C is part of the treatment SS


def test_latin_and_factorial():
    a = doe.analyse(rd("latin.csv"), "yield_t_ha", "latin", {"row": "row", "column": "column", "treatment": "irrigation"})
    check_terms(a, ref_table(R["latin"]["anova"]), {"Row": "row", "Column": "column", "irrigation": "irrigation", "Residual": "Residuals"})
    assert letters(doe.effect_means(a, "irrigation", "tukey")) == ref_letters(R["latin"]["tukey"])
    f = doe.analyse(rd("factorial.csv"), "seed_yield_t_fed", "fact_rcbd", {"block": "block", "A": "variety", "B": "n_kg_fed"})
    check_terms(f, ref_table(R["factorial"]["anova"]), {"Block": "block", "variety": "variety", "n_kg_fed": "n", "variety:n_kg_fed": "variety:n",
                                                        "Residual": "Residuals"})
    assert letters(doe.effect_means(f, "variety:n_kg_fed", "lsd")) == ref_letters(R["factorial"]["inter_lsd"])
    assert letters(doe.effect_means(f, "variety", "duncan")) == ref_letters(R["factorial"]["var_duncan"])
    tw = doe.two_way_table(f, "variety", "n_kg_fed")
    assert list(tw.columns[1:5]) == ["0", "15", "30", "45"] and tw.iloc[-1, 0] == "Mean n_kg_fed"


# ------------------------------------------------------------------ split plots, strip plot, nested
def test_split_plot_rcbd():
    a = doe.analyse(rd("split.csv"), "grain_yield_t_ha", "split_rcbd", {"block": "block", "main": "irrigation", "sub": "cultivar"})
    ref = ref_table(R["split"]["anova"])
    check_terms(a, ref, {"irrigation": "irrigation", "Error (a)": "Ea", "cultivar": "cultivar", "irrigation:cultivar": "irrigation:cultivar", "Residual": "Eb"})
    check_terms(a, ref, {"Block": "block"}, F=False)               # agricolae tests blocks against Eb; Gomez & Gomez against Ea
    assert abs(a.errors["Error (a)"][0] - R["split"]["Ea"]) < 1e-12 and abs(a.errors["Residual"][0] - R["split"]["Eb"]) < 1e-12
    assert letters(doe.effect_means(a, "cultivar", "lsd")) == ref_letters(R["split"]["sub_lsd"])
    assert letters(doe.effect_means(a, "irrigation", "lsd")) == ref_letters(R["split"]["main_lsd"])
    assert letters(doe.effect_means(a, "irrigation:cultivar", "lsd")) == ref_letters(R["split"]["inter_lsd"])
    sed = doe.split_plot_sed(a).set_index("Comparison")
    Ea, Eb = R["split"]["Ea"], R["split"]["Eb"]
    assert abs(sed.iloc[0]["SED"] - np.sqrt(2 * Ea / 16)) < 1e-12 and abs(sed.iloc[3]["SED"] - np.sqrt(2 * (3 * Eb + Ea) / 16)) < 1e-12


def test_split_plot_crd_and_split_split():
    a = doe.analyse(rd("split_crd.csv"), "y", "split_crd", {"rep": "rep", "main": "main", "sub": "sub"})
    check_terms(a, ref_table(R["split_crd"]["main"]), {"main": "main", "Error (a)": "Residuals"})
    check_terms(a, ref_table(R["split_crd"]["within"]), {"sub": "sub", "main:sub": "main:sub", "Residual": "Residuals"})
    s = doe.analyse(rd("splitsplit.csv"), "y", "splitsplit", {"block": "block", "main": "A", "sub": "B", "subsub": "C"})
    check_terms(s, ref_table(R["splitsplit"]["anova"]), {"A": "A", "Error (a)": "Ea", "B": "B", "A:B": "A:B", "Error (b)": "Eb", "C": "C",
                                                         "A:C": "C:A", "B:C": "C:B", "A:B:C": "C:A:B", "Residual": "Ec"})


def test_strip_and_nested():
    a = doe.analyse(rd("strip.csv"), "yield_t_ha", "strip", {"block": "block", "horizontal": "tillage", "vertical": "sowing_date"})
    check_terms(a, ref_table(R["strip"]["anova"]), {"tillage": "tillage", "Error (a)": "Ea", "sowing_date": "sowing_date", "Error (b)": "Eb",
                                                    "tillage:sowing_date": "sowing_date:tillage", "Residual": "Ec"})
    n = doe.analyse(rd("nested.csv"), "weaning_kg", "nested", {"A": "sire", "B_in_A": "dam"})
    ref = ref_table(R["nested"]["anova"])
    check_terms(n, ref, {"dam(sire)": "sire:dam", "Residual": "Residuals"})
    check_terms(n, ref, {"sire": "sire"}, F=False)
    t = n.table.set_index("Source")                                  # sires against dams within sires (random dams)
    assert abs(t.loc["sire", "F"] - ref.loc["sire", "MS"] / ref.loc["sire:dam", "MS"]) < 1e-9


def test_combined_analysis():
    d = rd("multienv.csv")
    a = doe.analyse(d, "grain_yield_t_ha", "combined", {"env": "environment", "block": "block", "treatment": "genotype"})
    ref = ref_table(R["combined"]["anova"])
    check_terms(a, ref, {"environment": "environment", "Block(Env)": "environment:block", "genotype": "genotype",
                         "environment:genotype": "environment:genotype", "Residual": "Residuals"}, F=False)
    t = a.table.set_index("Source")
    assert abs(t.loc["genotype", "F"] - ref.loc["genotype", "MS"] / ref.loc["environment:genotype", "MS"]) < 1e-9
    assert abs(t.loc["environment", "F"] - ref.loc["environment", "MS"] / ref.loc["environment:block", "MS"]) < 1e-9
    fixed = doe.analyse(d, "grain_yield_t_ha", "combined", {"env": "environment", "block": "block", "treatment": "genotype"}, env_random=False)
    assert abs(fixed.table.set_index("Source").loc["genotype", "F"] - ref.loc["genotype", "F"]) < 1e-6
    h = doe.env_homogeneity(d, "grain_yield_t_ha", "environment", "block", "genotype")
    assert abs(h["bartlett"] - R["combined"]["bartlett"]) < 1e-9 and len(h["table"]) == 6


def test_unbalanced_letters():
    a = doe.analyse(rd("unbalanced.csv"), "y", "crd", {"treatment": "trt"})
    assert not a.balanced
    for m in ("tukey", "duncan", "lsd", "snk", "scheffe"):
        assert letters(doe.effect_means(a, "trt", m)) == ref_letters(R["unbalanced"][m]), m


# ------------------------------------------------------------------ planning, advisor, report
def test_planning_and_advisor():
    fb = doe.randomize("rcbd", ["A", "B", "C", "D"], 3, seed=7)
    assert len(fb) == 12 and (fb.groupby("block")["treatment"].nunique() == 4).all()
    assert fb.equals(doe.randomize("rcbd", ["A", "B", "C", "D"], 3, seed=7))
    ls = doe.randomize("latin", list("ABCDE"), 5, seed=3)
    assert (ls.groupby("row")["treatment"].nunique() == 5).all() and (ls.groupby("col")["treatment"].nunique() == 5).all()
    sp = doe.randomize("split_rcbd", ["I1", "I2", "I3"], 4, factor_b=["V1", "V2"])
    assert len(sp) == 24 and (sp.groupby(["block", "main"])["sub"].nunique() == 2).all()
    rr = doe.replications_needed(10, 15, 6)
    assert rr["Power"].is_monotonic_increasing and 4 <= int(rr[rr["Adequate"]]["Replicates"].iloc[0]) <= 8
    assert doe.advise(1, "one", False, False, False, False) == "rcbd" and doe.advise(2, "one", True, False, False, False) == "split_rcbd"
    assert doe.advise(2, "one", False, True, False, False) == "strip" and doe.advise(1, "one", False, False, True, False) == "combined"


def test_report_text_and_code():
    a = doe.analyse(rd("split.csv"), "grain_yield_t_ha", "split_rcbd", {"block": "block", "main": "irrigation", "sub": "cultivar"})
    seps = {"cultivar": doe.effect_means(a, "cultivar", "duncan")}
    for lang in ("en", "ar"):
        txt, refs = doe_report.methodology("split_rcbd", "duncan", lang=lang)
        assert len(txt) > 300 and any("Duncan" in r for r in refs)
        assert "irrigation:cultivar" in doe_report.interpret(a, seps, 0.05, doe.assumptions(a), lang)
    for design, f in (("split_rcbd", {"block": "block", "main": "irrigation", "sub": "cultivar"}), ("rcbd", {"block": "block", "treatment": "n"}),
                      ("combined", {"env": "e", "block": "b", "treatment": "g"}), ("strip", {"block": "b", "horizontal": "h", "vertical": "v"})):
        c = doe_report.code(design, "y", f, "lsd")
        assert set(c) == {"R", "Python", "Stata"} and "anova" in c["Stata"]
