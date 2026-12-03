# ==========================================
# v1.17: structural equation modelling, PLS-SEM, MANOVA and MANCOVA against R
# fixtures: tools/v117_fixtures.R  (lavaan 0.6.17, seminr, car, heplots)
# ==========================================
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analytics import manova as mvn
from analytics import plssem as pls
from analytics import sem as smd
from analytics import sem_report as smr
from data import samples as ds

FIX = Path(__file__).parent / "fixtures" / "v117"


@pytest.fixture(scope="module")
def ref():
    return json.loads((FIX / "reference.json").read_text())


@pytest.fixture(scope="module")
def sem_data():
    return pd.read_csv(FIX / "sem.csv")


@pytest.fixture(scope="module")
def mobi():
    return pd.read_csv(FIX / "mobi.csv")


@pytest.fixture(scope="module")
def mv_data():
    return pd.read_csv(FIX / "manova.csv")


MODEL_LATENT = """Eff =~ e1 + e2 + e3
Kno =~ k1 + k2 + k3
Ado =~ a1 + a2 + a3
Kno ~ a1_*Eff
Ado ~ b_*Kno + cp_*Eff
ind := a1_*b_
tot := cp_ + a1_*b_"""
MODEL_PATH = "M ~ a*X\nY ~ b*M + c*X\nind := a*b\ntot := c + a*b"
MODEL_SAT = "M ~ X + Z\nY ~ M + X + Z"
MODEL_MIXED = "Eff =~ e1 + e2 + e3\nM ~ Eff\nY ~ M + Eff"

MEASURES = ["chisq", "df", "pvalue", "cfi", "tli", "rmsea", "rmsea.ci.lower", "rmsea.ci.upper",
            "rmsea.pvalue", "srmr", "gfi", "agfi", "aic", "bic", "logl", "npar", "nfi", "rfi", "ifi"]


@pytest.fixture(scope="module")
def fit_latent(sem_data):
    return smd.sem(sem_data, MODEL_LATENT, fix_x=False)


@pytest.fixture(scope="module")
def fit_path(sem_data):
    return smd.sem(sem_data, MODEL_PATH)                            # lavaan's default: fixed.x = TRUE


# =====================================================================  maximum-likelihood SEM
class TestFitMeasures:
    @pytest.mark.parametrize("key", MEASURES)
    def test_latent_fit_matches_lavaan(self, fit_latent, ref, key):
        got, want = fit_latent.measures[key], ref["sem_latent"]["measures"][key]
        assert got == pytest.approx(want, abs=1e-6, rel=1e-8), key

    def test_baseline_model(self, fit_latent, ref):
        m, r = fit_latent.measures, ref["sem_latent"]["measures"]
        assert m["baseline.chisq"] == pytest.approx(r["baseline.chisq"], rel=1e-9)
        assert int(m["baseline.df"]) == int(r["baseline.df"])

    def test_chisq_equals_n_times_fml(self, fit_latent):
        assert fit_latent.measures["chisq"] == pytest.approx(
            fit_latent.n * fit_latent.measures.get("fmin", fit_latent.measures["chisq"] / fit_latent.n), rel=1e-9)

    def test_degrees_of_freedom_from_moments(self, fit_latent):
        p = len(fit_latent.residuals.index)                         # the observed variables
        assert p == 9
        assert int(fit_latent.measures["df"]) == p * (p + 1) // 2 - fit_latent.npar

    def test_fixed_x_changes_df_not_chisq(self, sem_data, ref):
        f = smd.sem(sem_data, MODEL_LATENT, fix_x=True)
        r = ref["sem_latent_fixedx"]
        assert f.measures["chisq"] == pytest.approx(r["chisq"], abs=1e-6)
        assert int(f.measures["df"]) == int(r["df"])
        assert int(f.measures["npar"]) == int(r["npar"])

    def test_fit_table_verdicts(self, fit_latent):
        t = fit_latent.fit
        assert set(t.columns) == {"Index", "Value", "Criterion", "Verdict"}
        assert (t.loc[t["Index"] == "CFI", "Verdict"] == "good").all()
        assert (t.loc[t["Index"] == "RMSEA", "Verdict"] == "good").all()

    def test_converged(self, fit_latent):
        assert fit_latent.converged


class TestParameters:
    def _ref(self, ref, block="sem_latent"):
        return pd.DataFrame(ref[block]["est"])

    def test_estimates_match_lavaan(self, fit_latent, ref):
        want = self._ref(ref)
        got = fit_latent.parameters
        want = want[want["op"] != ":="]
        merged = want.merge(got, on=["lhs", "op", "rhs"], suffixes=("_r", "_p"))
        assert len(merged) == len(want)
        assert np.abs(merged["est_r"] - merged["est_p"]).max() == pytest.approx(0, abs=1e-6)

    def test_standard_errors_match_lavaan(self, fit_latent, ref):
        want = self._ref(ref)
        want = want[(want["op"] != ":=") & want["se"].notna() & (want["se"] > 0)]
        merged = want.merge(fit_latent.parameters, on=["lhs", "op", "rhs"], suffixes=("_r", "_p"))
        assert np.abs(merged["se_r"] - merged["se_p"]).max() == pytest.approx(0, abs=1e-7)

    def test_standardised_solution_matches_lavaan(self, fit_latent, ref):
        want = self._ref(ref)
        want = want[want["op"] != ":="]
        merged = want.merge(fit_latent.parameters, on=["lhs", "op", "rhs"], suffixes=("_r", "_p"))
        assert np.abs(merged["std.all_r"] - merged["std.all_p"]).max() == pytest.approx(0, abs=1e-6)
        assert np.abs(merged["std.lv_r"] - merged["std.lv_p"]).max() == pytest.approx(0, abs=1e-6)

    def test_z_and_p_values(self, fit_latent, ref):
        want = self._ref(ref)
        want = want[(want["op"] != ":=") & want["z"].notna()]
        merged = want.merge(fit_latent.parameters, on=["lhs", "op", "rhs"], suffixes=("_r", "_p"))
        assert np.abs(merged["z_r"] - merged["z_p"]).max() == pytest.approx(0, abs=1e-5)
        assert np.abs(merged["pvalue"] - merged["p-value"]).max() == pytest.approx(0, abs=1e-8)

    def test_first_loading_is_fixed(self, fit_latent):
        first = fit_latent.parameters[(fit_latent.parameters["op"] == "=~")
                                      & (fit_latent.parameters["rhs"] == "e1")]
        assert float(first["est"].iloc[0]) == pytest.approx(1.0)
        assert not bool(first["free"].iloc[0])

    def test_std_lv_frees_every_loading(self, sem_data, ref):
        f = smd.sem(sem_data, MODEL_LATENT, std_lv=True, fix_x=False)
        want = pd.DataFrame(ref["sem_latent_std"]["est"])
        want = want[want["op"] != ":="]
        merged = want.merge(f.parameters, on=["lhs", "op", "rhs"], suffixes=("_r", "_p"))
        assert np.abs(merged["est_r"] - merged["est_p"]).max() == pytest.approx(0, abs=1e-6)
        loads = f.parameters[f.parameters["op"] == "=~"]
        assert bool(loads["free"].all())

    def test_std_lv_leaves_fit_unchanged(self, sem_data, fit_latent):
        f = smd.sem(sem_data, MODEL_LATENT, std_lv=True, fix_x=False)
        assert f.measures["chisq"] == pytest.approx(fit_latent.measures["chisq"], abs=1e-6)
        assert int(f.measures["df"]) == int(fit_latent.measures["df"])


class TestExplainedVariance:
    def test_r2_matches_lavaan(self, fit_latent, ref):
        want = ref["sem_latent"]["r2"]
        got = dict(zip(fit_latent.r2["Variable"], fit_latent.r2["R²"]))
        assert set(want) <= set(got)
        for k, v in want.items():
            assert got[k] == pytest.approx(v, abs=1e-7), k

    def test_indicator_r2_is_squared_standardised_loading(self, fit_latent):
        load = fit_latent.parameters[(fit_latent.parameters["op"] == "=~")]
        r2 = dict(zip(fit_latent.r2["Variable"], fit_latent.r2["R²"]))
        for _, r in load.iterrows():
            assert r2[r["rhs"]] == pytest.approx(float(r["std.all"]) ** 2, abs=1e-8)


class TestDefinedParameters:
    def test_defined_match_lavaan(self, fit_latent, ref):
        want = pd.DataFrame(ref["sem_latent"]["defined"])
        got = fit_latent.defined.set_index("Parameter")
        for _, r in want.iterrows():
            g = got.loc[r["lhs"]]
            assert float(g["est"]) == pytest.approx(r["est"], abs=1e-7), r["lhs"]
            assert float(g["se"]) == pytest.approx(r["se"], abs=1e-7), r["lhs"]
            assert float(g["z"]) == pytest.approx(r["z"], abs=1e-5), r["lhs"]

    def test_indirect_is_the_product(self, fit_latent):
        p = fit_latent.parameters
        a = float(p.loc[p["label"] == "a1_", "est"].iloc[0])
        b = float(p.loc[p["label"] == "b_", "est"].iloc[0])
        ind = float(fit_latent.defined.set_index("Parameter").loc["ind", "est"])
        assert ind == pytest.approx(a * b, abs=1e-10)

    def test_total_is_direct_plus_indirect(self, fit_latent):
        d = fit_latent.defined.set_index("Parameter")["est"]
        p = fit_latent.parameters
        cp = float(p.loc[p["label"] == "cp_", "est"].iloc[0])
        assert float(d["tot"]) == pytest.approx(cp + float(d["ind"]), abs=1e-10)


class TestModificationIndices:
    def test_all_indices_match_lavaan(self, fit_latent, ref):
        want = pd.DataFrame(ref["sem_latent"]["mi"])
        got = fit_latent.modification
        merged = want.merge(got, on=["lhs", "op", "rhs"], suffixes=("_r", "_p"))
        assert len(merged) == len(want) == 54
        assert np.abs(merged["mi_r"] - merged["mi_p"]).max() == pytest.approx(0, abs=1e-4)

    def test_expected_parameter_change(self, fit_latent, ref):
        want = pd.DataFrame(ref["sem_latent"]["mi"])
        merged = want.merge(fit_latent.modification, on=["lhs", "op", "rhs"], suffixes=("_r", "_p"))
        assert np.abs(merged["epc_r"] - merged["epc_p"]).max() == pytest.approx(0, abs=1e-5)

    def test_sorted_descending(self, fit_latent):
        assert (fit_latent.modification["mi"].diff().dropna() <= 1e-9).all()


class TestPathAnalysis:
    @pytest.mark.parametrize("key", ["chisq", "df", "cfi", "srmr", "npar"])
    def test_fit(self, fit_path, ref, key):
        assert fit_path.measures[key] == pytest.approx(ref["path"]["measures"][key], abs=1e-6, rel=1e-8)

    def test_just_identified_indices_are_undefined_not_perfect(self, fit_path, ref):
        """This model is just-identified. lavaan fills in TLI = 1, RMSEA = 0 and no p-value by convention;
        this engine returns NaN, because an index with no degrees of freedom to spend is not defined. The
        estimates below, which are what a saturated model is for, agree to machine precision."""
        assert int(fit_path.measures["df"]) == 0
        assert ref["path"]["measures"]["tli"] == 1 and ref["path"]["measures"]["rmsea"] == 0
        assert np.isnan(fit_path.measures["tli"]) and np.isnan(fit_path.measures["rmsea"])
        assert np.isnan(fit_path.measures["pvalue"])

    def test_coefficients(self, fit_path, ref):
        want = pd.DataFrame(ref["path"]["est"])
        want = want[want["op"] != ":="]
        want["se"] = want["se"].fillna(0.0)
        merged = want.merge(fit_path.parameters, on=["lhs", "op", "rhs"], suffixes=("_r", "_p"))
        assert len(merged) == len(want)
        # agreement to eight significant figures: beyond that the two optimisers' convergence floors differ
        assert np.abs(merged["est_r"] - merged["est_p"]).max() == pytest.approx(0, abs=1e-7)
        assert np.abs(merged["se_r"] - merged["se_p"]).max() == pytest.approx(0, abs=1e-7)

    def test_defined(self, fit_path, ref):
        want = pd.DataFrame(ref["path"]["defined"])
        want.columns = ["lhs", "est", "se", "z", "pvalue"][:len(want.columns)] \
            if not {"lhs", "est"} <= set(want.columns) else want.columns
        want = want.set_index("lhs")
        got = fit_path.defined.set_index("Parameter")
        for k in want.index:
            assert float(got.loc[k, "est"]) == pytest.approx(want.loc[k, "est"], abs=1e-7)
            assert float(got.loc[k, "se"]) == pytest.approx(want.loc[k, "se"], abs=1e-7)

    def test_saturated_model_has_zero_df(self, sem_data, ref):
        f = smd.sem(sem_data, MODEL_SAT)
        assert int(f.measures["df"]) == 0
        assert f.measures["chisq"] == pytest.approx(0, abs=1e-6)
        want = pd.DataFrame(ref["path_sat"]["est"])
        want = want[want["op"] != ":="]
        merged = want.merge(f.parameters, on=["lhs", "op", "rhs"], suffixes=("_r", "_p"))
        assert np.abs(merged["est_r"] - merged["est_p"]).max() == pytest.approx(0, abs=1e-7)

    def test_mixed_latent_and_observed(self, sem_data, ref):
        f = smd.sem(sem_data, MODEL_MIXED)
        for k in ("chisq", "df", "cfi", "rmsea", "srmr"):
            assert f.measures[k] == pytest.approx(ref["mixed"]["measures"][k], abs=1e-6), k
        want = pd.DataFrame(ref["mixed"]["est"])
        merged = want.merge(f.parameters, on=["lhs", "op", "rhs"], suffixes=("_r", "_p"))
        assert np.abs(merged["est_r"] - merged["est_p"]).max() == pytest.approx(0, abs=1e-7)


class TestEffectDecomposition:
    def test_total_and_indirect_match_lavaan(self, fit_path, ref):
        want = pd.DataFrame(ref["effects"])
        want = want.set_index("lhs")
        e = fit_path.effects
        row = e[(e["From"] == "X") & (e["To"] == "Y")].iloc[0]
        assert float(row["total"]) == pytest.approx(want.loc["total_x", "est"], abs=1e-7)
        assert float(row["indirect"]) == pytest.approx(want.loc["indirect_x", "est"], abs=1e-7)
        assert float(row["SE (total)"]) == pytest.approx(want.loc["total_x", "se"], abs=1e-7)
        assert float(row["SE (indirect)"]) == pytest.approx(want.loc["indirect_x", "se"], abs=1e-7)

    def test_direct_plus_indirect_is_total(self, fit_latent):
        e = fit_latent.effects
        assert np.abs(e["direct"] + e["indirect"] - e["total"]).max() == pytest.approx(0, abs=1e-10)

    def test_no_indirect_without_a_mediator(self, fit_path):
        e = fit_path.effects
        row = e[(e["From"] == "M") & (e["To"] == "Y")].iloc[0]
        assert float(row["indirect"]) == pytest.approx(0, abs=1e-12)


class TestSemExtras:
    def test_bootstrap_intervals_bracket_the_estimate(self, sem_data):
        f = smd.sem(sem_data, MODEL_PATH, n_boot=300, seed=11)
        d = f.defined.set_index("Parameter")
        assert "boot lower" in f.defined.columns or "lower" in f.defined.columns
        lo = float(d.get("boot lower", d["lower"]).loc["ind"])
        hi = float(d.get("boot upper", d["upper"]).loc["ind"])
        assert lo < float(d.loc["ind", "est"]) < hi

    def test_factor_scores_correlate_with_the_latent(self, fit_latent, sem_data):
        sc = fit_latent.scores
        assert sc is not None and len(sc) == len(sem_data)
        r = np.corrcoef(sc["Eff"], sem_data[["e1", "e2", "e3"]].mean(axis=1))[0, 1]
        assert r > 0.95

    def test_reliability_of_the_latents(self, fit_latent):
        rel = fit_latent.reliability.set_index("Latent")
        assert set(rel.index) == {"Eff", "Kno", "Ado"}
        assert (rel["CR"] > 0.80).all()
        assert (rel["AVE"] > 0.50).all()

    def test_residuals_are_small_for_a_fitting_model(self, fit_latent):
        assert np.abs(fit_latent.standardized_residuals.to_numpy()).max() < 4.0

    def test_compare_two_nested_models(self, sem_data):
        t = smd.compare({"constrained": MODEL_LATENT, "freed": MODEL_LATENT + "\ne1 ~~ k1"}, sem_data)
        assert len(t) == 2
        chi = t.set_index(t.columns[0])
        col = [c for c in t.columns if "χ²" in str(c) or "chisq" in str(c).lower()][0]
        assert float(chi.loc["constrained", col]) >= float(chi.loc["freed", col]) - 1e-8

    def test_bad_syntax_is_refused(self, sem_data):
        with pytest.raises(ValueError):
            smd.sem(sem_data, "this is not a model")

    def test_missing_variable_is_refused(self, sem_data):
        with pytest.raises((ValueError, KeyError)):
            smd.sem(sem_data, "Y ~ not_a_column")

    def test_parse_labels_and_fixed_values(self):
        m = smd.parse("Y ~ a*X + 0.8*Z\nF =~ x1 + x2\nx1 ~~ x2\nq := a*2")
        assert m["measurement"]["F"] == ["x1", "x2"]
        assert set(m["regressions"]["Y"]) == {"X", "Z"}
        assert ("x1", "x2") in m["covariances"] or ("x2", "x1") in m["covariances"]
        assert m["labels"][("path", "Y", "X")] == "a"
        assert m["fixed"][("path", "Y", "Z")] == pytest.approx(0.8)
        assert ("q", "a*2") in m["defined"]

    def test_comments_and_blank_lines_are_ignored(self):
        m = smd.parse("# a comment\n\nY ~ X\n   \n# another\n")
        assert m["regressions"] == {"Y": ["X"]}


# =====================================================================  PLS-SEM
_PRE = {"Image": "IMAG", "Expect": "CUEX", "Quality": "PERQ", "Loyal": "CUSL"}
MM = {"Image": [f"IMAG{i}" for i in range(1, 6)], "Expect": [f"CUEX{i}" for i in range(1, 4)],
      "Quality": [f"PERQ{i}" for i in range(1, 8)], "Loyal": [f"CUSL{i}" for i in range(1, 4)]}
SM = {"Expect": ["Image"], "Quality": ["Image", "Expect"], "Loyal": ["Image", "Expect", "Quality"]}


@pytest.fixture(scope="module")
def fit_pls(mobi):
    return pls.estimate(mobi, MM, SM, blindfold=0)


def _mat(ref_block, got: pd.DataFrame) -> pd.DataFrame:
    """seminr's matrices come out of jsonlite as bare arrays; give them this engine's row and column names."""
    a = np.asarray(ref_block, float)
    assert a.shape == got.shape, (a.shape, got.shape)
    return pd.DataFrame(a, index=got.index, columns=got.columns)


class TestPlsMeasurement:
    def test_loadings_match_seminr(self, fit_pls, ref):
        want = _mat(ref["pls"]["loadings"], fit_pls.loadings)
        assert np.abs(want.to_numpy() - fit_pls.loadings.to_numpy(float)).max() == pytest.approx(0, abs=1e-7)

    def test_weights_match_seminr(self, fit_pls, ref):
        want = _mat(ref["pls"]["weights"], fit_pls.weights)
        assert np.abs(want.to_numpy() - fit_pls.weights.to_numpy(float)).max() == pytest.approx(0, abs=1e-7)

    def test_loadings_are_zero_outside_the_block(self, fit_pls):
        for con in fit_pls.loadings.columns:
            outside = [i for i in fit_pls.loadings.index if not str(i).startswith(_PRE[con])]
            assert np.abs(fit_pls.loadings.loc[outside, con].to_numpy(float)).max() == 0.0

    def test_iterations_match(self, fit_pls, ref):
        assert int(fit_pls.iterations) == int(ref["pls"]["iterations"])

    def test_reliability_matches_seminr(self, fit_pls, ref):
        want = pd.DataFrame(ref["pls"]["reliability"]).set_index("_row")
        got = fit_pls.reliability.set_index("Construct")
        for con in got.index:
            assert float(got.loc[con, "alpha"]) == pytest.approx(want.loc[con, "alpha"], abs=1e-8), con
            assert float(got.loc[con, "rhoC"]) == pytest.approx(want.loc[con, "rhoC"], abs=1e-8), con
            assert float(got.loc[con, "AVE"]) == pytest.approx(want.loc[con, "AVE"], abs=1e-8), con
            assert float(got.loc[con, "rhoA"]) == pytest.approx(want.loc[con, "rhoA"], abs=1e-7), con

    def test_htmt_matches_seminr(self, fit_pls, ref):
        got = fit_pls.discriminant["htmt"]
        want = _mat(ref["pls"]["validity_htmt"], got)
        for a in got.index:
            for b in got.columns:
                if a == b:
                    continue
                w = want.loc[a, b]
                if not np.isfinite(w):                              # seminr fills one triangle only
                    w = want.loc[b, a]
                assert float(got.loc[a, b]) == pytest.approx(float(w), abs=1e-7), (a, b)

    def test_fornell_larcker_diagonal_is_root_ave(self, fit_pls):
        fl = fit_pls.discriminant["fornell_larcker"]
        rel = fit_pls.reliability.set_index("Construct")
        for con in fl.index:
            assert float(fl.loc[con, con]) == pytest.approx(np.sqrt(rel.loc[con, "AVE"]), abs=1e-10)

    def test_cross_loadings_match_seminr(self, fit_pls, ref):
        got = fit_pls.cross_loadings
        want = _mat(ref["pls"]["cross_loadings"], got)
        assert np.abs(want.to_numpy() - got.to_numpy(float)).max() == pytest.approx(0, abs=1e-7)


class TestPlsStructure:
    def test_paths_match_seminr(self, fit_pls, ref):
        want = _mat(ref["pls"]["paths"], fit_pls.path_matrix)
        for _, r in fit_pls.paths.iterrows():
            assert float(r["beta"]) == pytest.approx(float(want.loc[r["From"], r["To"]]), abs=1e-8), \
                (r["From"], r["To"])

    def test_r2_matches_seminr(self, fit_pls, ref):
        names = ref["pls"]["rsq_names"]
        want = dict(zip(names, ref["pls"]["rsq"]))
        adj = dict(zip(names, ref["pls"]["rsq_adj"]))
        got = fit_pls.r2.set_index("Construct")
        for con in got.index:
            assert float(got.loc[con, "R²"]) == pytest.approx(want[con], abs=1e-8), con
            assert float(got.loc[con, "adjusted R²"]) == pytest.approx(adj[con], abs=1e-8), con

    def test_total_effects_match_seminr(self, fit_pls, ref):
        want = _mat(ref["pls"]["total_effects"], fit_pls.path_matrix)
        for _, r in fit_pls.effects.iterrows():
            assert float(r["total"]) == pytest.approx(float(want.loc[r["From"], r["To"]]), abs=1e-8), \
                (r["From"], r["To"])

    def test_f_squared_matches_seminr(self, fit_pls, ref):
        want = _mat(ref["pls"]["fsquare"], fit_pls.path_matrix)
        for _, r in fit_pls.paths.iterrows():
            assert float(r["f²"]) == pytest.approx(float(want.loc[r["From"], r["To"]]), abs=1e-6), \
                (r["From"], r["To"])

    def test_structural_vif_matches_seminr(self, fit_pls, ref):
        want = ref["pls"]["vif"]                                    # seminr's vif_antecedents
        got = fit_pls.vif_structural
        checked = 0
        for dep, vals in want.items():
            if vals is None:                                        # a single predictor: seminr reports none
                continue
            sub = got[got["Construct"] == dep]
            assert len(sub) == len(vals), dep
            assert np.abs(sub["VIF"].to_numpy(float) - np.asarray(vals, float)).max() \
                == pytest.approx(0, abs=1e-7), dep
            checked += 1
        assert checked >= 2

    def test_indicator_vif_is_one_per_indicator(self, fit_pls, mobi):
        got = fit_pls.vif
        assert len(got) == sum(len(v) for v in MM.values() if len(v) > 1)
        assert (got["VIF"] >= 1 - 1e-9).all()

    def test_mode_b_weights_match_seminr(self, mobi, ref):
        mm = {"Image": MM["Image"], "Expect": MM["Expect"], "Loyal": MM["Loyal"]}
        sm_ = {"Expect": ["Image"], "Loyal": ["Image", "Expect"]}
        f = pls.estimate(mobi, mm, sm_, modes={"Image": "B"}, blindfold=0)
        wl = _mat(ref["pls_modeB"]["loadings"], f.loadings)
        ww = _mat(ref["pls_modeB"]["weights"], f.weights)
        assert np.abs(wl.to_numpy() - f.loadings.to_numpy(float)).max() == pytest.approx(0, abs=1e-7)
        assert np.abs(ww.to_numpy() - f.weights.to_numpy(float)).max() == pytest.approx(0, abs=1e-7)
        wp = _mat(ref["pls_modeB"]["paths"], f.path_matrix)
        for _, r in f.paths.iterrows():
            assert float(r["beta"]) == pytest.approx(float(wp.loc[r["From"], r["To"]]), abs=1e-7)
        assert f.reliability.set_index("Construct").loc["Image", "mode"].endswith("(B)")

    def test_factorial_scheme_matches_seminr(self, mobi, ref):
        f = pls.estimate(mobi, MM, SM, inner_weights="factorial", blindfold=0)
        want = _mat(ref["pls_factorial"]["paths"], f.path_matrix)
        for _, r in f.paths.iterrows():
            assert float(r["beta"]) == pytest.approx(float(want.loc[r["From"], r["To"]]), abs=1e-8)

    def test_centroid_scheme_runs(self, mobi):
        f = pls.estimate(mobi, MM, SM, inner_weights="centroid", blindfold=0)
        assert f.iterations >= 1
        assert (f.r2["R²"] > 0).all()

    def test_scores_are_standardised(self, fit_pls):
        sc = fit_pls.scores
        assert np.abs(sc.mean()).max() == pytest.approx(0, abs=1e-8)
        assert np.abs(sc.std(ddof=1) - 1).max() == pytest.approx(0, abs=1e-6)

    def test_srmr_is_small(self, fit_pls):
        assert 0 <= fit_pls.fit["SRMR"] < 0.12

    def test_blindfolding_gives_positive_q2(self, mobi):
        f = pls.estimate(mobi, MM, SM, blindfold=7)
        q = f.fit["Q²"]
        assert set(q) == set(SM)
        assert all(np.isfinite(v) and v > 0 for v in q.values()), q

    def test_omission_distance_avoids_dividing_the_block(self, mobi):
        f = pls.estimate(mobi, MM, SM, blindfold=7)
        used = f.fit["omission distance"]
        assert used["Quality"] != 7                                 # 7 indicators: 7 would blank a whole one
        for con, dd in used.items():
            assert len(MM[con]) % dd != 0, con

    def test_bootstrap_reports_every_path(self, mobi):
        f = pls.estimate(mobi, MM, SM, n_boot=200, seed=7, blindfold=0)
        assert f.boot is not None
        paths = {(r["From"], r["To"]) for _, r in f.paths.iterrows()}
        boot = {(r["From"], r["To"]) for _, r in f.boot.iterrows() if r.get("From") is not None}
        assert paths <= boot

    def test_unknown_construct_is_refused(self, mobi):
        with pytest.raises((ValueError, KeyError)):
            pls.estimate(mobi, MM, {"Loyal": ["NotAConstruct"]}, blindfold=0)


# =====================================================================  MANOVA / MANCOVA
DVS = ["y1", "y2", "y3"]
CRITS = ["Pillai", "Wilks", "Hotelling-Lawley", "Roy"]


def _check_block(got: pd.DataFrame, want: dict, effect: str):
    """car's criterion functions return [statistic, F, df1, df2]; the fixture appends the p-value."""
    for crit in CRITS:
        row = got[(got["Effect"] == effect) & (got["Test"] == crit)]
        assert len(row) == 1, (effect, crit)
        row = row.iloc[0]
        stat, fval, df1, df2, pval = [float(x) for x in want[crit]]
        assert float(row["Statistic"]) == pytest.approx(stat, abs=1e-8), (effect, crit, "stat")
        assert float(row["F"]) == pytest.approx(fval, abs=1e-6), (effect, crit, "F")
        assert float(row["df1"]) == pytest.approx(df1, abs=1e-8), (effect, crit, "df1")
        assert float(row["df2"]) == pytest.approx(df2, abs=1e-6), (effect, crit, "df2")
        assert float(row["p-value"]) == pytest.approx(pval, abs=1e-9, rel=1e-6), (effect, crit, "p")


class TestMultivariateTests:
    def test_one_way_matches_car(self, mv_data, ref):
        m = mvn.manova(mv_data, DVS, ["group"], ss_type="III")
        _check_block(m.multivariate, ref["mv_oneway"]["group"], "group")

    @pytest.mark.parametrize("effect", ["group", "sex", "group:sex"])
    def test_factorial_type_iii_matches_car(self, mv_data, ref, effect):
        m = mvn.manova(mv_data, DVS, ["group", "sex"], ss_type="III")
        _check_block(m.multivariate, ref["mv_fact_III"][effect], effect)

    @pytest.mark.parametrize("effect", ["group", "sex", "group:sex"])
    def test_factorial_type_ii_matches_car(self, mv_data, ref, effect):
        m = mvn.manova(mv_data, DVS, ["group", "sex"], ss_type="II")
        _check_block(m.multivariate, ref["mv_fact_II"][effect], effect)

    @pytest.mark.parametrize("effect", ["group", "sex", "pretest"])
    def test_mancova_matches_car(self, mv_data, ref, effect):
        m = mvn.manova(mv_data, DVS, ["group", "sex"], covariates=["pretest"], ss_type="III", order=1)
        _check_block(m.multivariate, ref["mv_mancova"][effect], effect)

    def test_eigenvalues_match_car(self, mv_data, ref):
        m = mvn.manova(mv_data, DVS, ["group"], ss_type="III")
        row = m.multivariate[(m.multivariate["Effect"] == "group")
                             & (m.multivariate["Test"] == "Pillai")].iloc[0]
        got = np.sort(np.asarray(row["eigenvalues"], float))[::-1]
        want = np.asarray(ref["mv_oneway"]["group"]["eig"], float)
        want = np.sort(want[np.abs(want) > 1e-10])[::-1]             # car keeps a numerically zero root
        assert len(got) == len(want) == 2
        assert np.abs(got - want).max() == pytest.approx(0, abs=1e-6)

    def test_partial_eta_squared_from_pillai(self, mv_data):
        m = mvn.manova(mv_data, DVS, ["group"], ss_type="III")
        row = m.multivariate[(m.multivariate["Test"] == "Pillai")].iloc[0]
        s = min(len(DVS), 2)
        assert float(row["partial η²"]) == pytest.approx(float(row["Statistic"]) / s, abs=1e-10)

    def test_wilks_lambda_is_a_product_of_eigenvalues(self, mv_data):
        m = mvn.manova(mv_data, DVS, ["group"], ss_type="III")
        row = m.multivariate[(m.multivariate["Test"] == "Wilks")].iloc[0]
        eig = np.asarray(row["eigenvalues"], float)                  # reported rounded, hence the tolerance
        assert float(row["Statistic"]) == pytest.approx(float(np.prod(1 / (1 + eig))), abs=1e-6)

    def test_roy_uses_the_largest_root(self, mv_data):
        m = mvn.manova(mv_data, DVS, ["group"], ss_type="III")
        row = m.multivariate[(m.multivariate["Test"] == "Roy")].iloc[0]
        assert float(row["Statistic"]) == pytest.approx(float(np.max(row["eigenvalues"])), abs=1e-6)


class TestUnivariateFollowUps:
    def test_sums_of_squares_match_r(self, mv_data, ref):
        m = mvn.manova(mv_data, DVS, ["group"], ss_type="III")
        for dv, w in ref["mv_univariate"].items():
            ss, dfn, fval, pval, sse, dfe = [float(x) for x in w]
            row = m.univariate[(m.univariate["Outcome"] == dv) & (m.univariate["Effect"] == "group")].iloc[0]
            assert float(row["SS"]) == pytest.approx(ss, abs=1e-6), dv
            assert int(row["df"]) == int(dfn), dv
            assert float(row["F"]) == pytest.approx(fval, abs=1e-6), dv
            assert float(row["p-value"]) == pytest.approx(pval, abs=1e-10, rel=1e-6), dv
            assert float(row["MS"]) == pytest.approx(ss / dfn, abs=1e-6), dv

    def test_bonferroni_inflates_p(self, mv_data):
        m = mvn.manova(mv_data, DVS, ["group"], adjust="bonferroni")
        sub = m.univariate[m.univariate["Effect"] == "group"]
        assert (sub["p (adjusted)"] >= sub["p-value"] - 1e-12).all()
        assert (sub["p (adjusted)"] <= 1.0 + 1e-12).all()

    @pytest.mark.parametrize("method", ["bonferroni", "holm", "fdr"])
    def test_every_correction_runs(self, mv_data, method):
        m = mvn.manova(mv_data, DVS, ["group"], adjust=method)
        assert m.univariate["p (adjusted)"].notna().all()

    def test_effect_sizes_rank_the_outcomes(self, mv_data):
        """y3 carries the weakest group effect by construction; y2 inherits part of y1's."""
        m = mvn.manova(mv_data, DVS, ["group"], adjust="bonferroni")
        eta = m.univariate[m.univariate["Effect"] == "group"].set_index("Outcome")["partial η²"]
        assert eta["y3"] < eta["y1"] and eta["y3"] < eta["y2"]
        assert eta["y3"] < 0.1

    def test_omega_squared_is_below_eta_squared(self, mv_data):
        m = mvn.manova(mv_data, DVS, ["group"])
        sub = m.univariate[m.univariate["Effect"] == "group"]
        assert (sub["ω²"] < sub["η²"] + 1e-12).all()


class TestAssumptions:
    def test_box_m_matches_heplots(self, mv_data, ref):
        b = mvn.box_m(mv_data, DVS, ["group"])
        assert b["chi2"] == pytest.approx(ref["boxm"]["statistic"], abs=1e-6)
        assert int(b["df"]) == int(ref["boxm"]["df"])
        assert b["p"] == pytest.approx(ref["boxm"]["p"], abs=1e-9)

    def test_box_m_log_determinants(self, mv_data, ref):
        b = mvn.box_m(mv_data, DVS, ["group"])
        want = np.asarray(ref["boxm"]["logdet"], float)
        got = np.asarray(list(b["log determinants"]) + [b["pooled log determinant"]], float)
        assert np.abs(np.sort(got) - np.sort(want)).max() == pytest.approx(0, abs=1e-8)

    def test_box_m_across_two_factors(self, mv_data, ref):
        b = mvn.box_m(mv_data, DVS, ["group", "sex"])
        assert b["chi2"] == pytest.approx(ref["boxm_2f"]["statistic"], abs=1e-6)
        assert b["p"] == pytest.approx(ref["boxm_2f"]["p"], abs=1e-9)

    def test_levene_matches_car(self, mv_data, ref):
        m = mvn.manova(mv_data, DVS, ["group"])
        a = m.assumptions.set_index("Outcome")
        for dv, w in ref["levene"].items():
            fval, df1, df2, pval = [float(x) for x in w]
            assert float(a.loc[dv, "Levene W (median)"]) == pytest.approx(fval, abs=1e-8), dv
            assert float(a.loc[dv, "p (Levene)"]) == pytest.approx(pval, abs=1e-10), dv

    def test_mahalanobis_matches_r(self, mv_data, ref):
        d = mvn.mahalanobis(mv_data[DVS]).set_index("Case").sort_index()
        want = pd.Series(np.asarray(ref["mahalanobis"], float), index=mv_data.index)
        assert np.abs(d["Mahalanobis D²"].to_numpy(float)
                      - want.loc[d.index].to_numpy(float)).max() == pytest.approx(0, abs=1e-8)

    def test_mahalanobis_flags_by_chi_square(self, mv_data):
        d = mvn.mahalanobis(mv_data[DVS], alpha=0.001)
        from scipy import stats as sst
        crit = sst.chi2.ppf(0.999, len(DVS))
        assert (d["outlier"] == (d["Mahalanobis D²"] > crit)).all()

    def test_multivariate_normality_reports_three_tests(self, mv_data):
        t = mvn.multivariate_normality(mv_data[DVS])
        assert {"Mardia skewness", "Mardia kurtosis", "Henze-Zirkler"} == set(t["Test"])
        assert t["p-value"].between(0, 1).all()
        assert t["normal"].all()                                     # these data were generated normal

    def test_normality_tests_reject_skewed_data(self):
        rng = np.random.default_rng(5)
        skewed = pd.DataFrame(rng.exponential(size=(300, 3)), columns=list("abc"))
        t = mvn.multivariate_normality(skewed).set_index("Test")
        assert (t["p-value"] < 0.001).all()
        assert not t["normal"].any()


class TestDiscriminant:
    def test_eigenvalues_match_car(self, mv_data, ref):
        m = mvn.manova(mv_data, DVS, ["group"])
        got = m.discriminant["functions"]["eigenvalue"].to_numpy(float)
        want = np.sort(np.asarray(ref["disc_eig"], float))[::-1][:len(got)]
        assert np.abs(got - want).max() == pytest.approx(0, abs=1e-8)

    def test_proportions_sum_to_one(self, mv_data):
        m = mvn.manova(mv_data, DVS, ["group"])
        fn = m.discriminant["functions"]
        assert float(fn["proportion"].sum()) == pytest.approx(1.0, abs=1e-10)
        assert float(fn["cumulative"].iloc[-1]) == pytest.approx(1.0, abs=1e-10)

    def test_structure_matrix_is_a_correlation(self, mv_data):
        m = mvn.manova(mv_data, DVS, ["group"])
        s = m.discriminant["structure"]
        assert s.shape[0] == len(DVS)
        assert np.abs(s.to_numpy(float)).max() <= 1.0 + 1e-12

    def test_centroids_sit_on_the_scores(self, mv_data):
        m = mvn.manova(mv_data, DVS, ["group"])
        sc, cen = m.discriminant["scores"], m.discriminant["centroids"]
        g = mv_data.loc[sc.index, "group"].astype(str)
        for lv in cen.index:
            assert float(sc.loc[g == str(lv)].iloc[:, 0].mean()) == pytest.approx(
                float(cen.loc[lv].iloc[0]), abs=1e-9)

    def test_number_of_functions(self, mv_data):
        m = mvn.manova(mv_data, DVS, ["group"])
        assert len(m.discriminant["functions"]) == min(len(DVS), 3 - 1)


class TestManovaGuards:
    def test_one_outcome_is_refused(self, mv_data):
        with pytest.raises(ValueError):
            mvn.manova(mv_data, ["y1"], ["group"])

    def test_no_factor_is_refused(self, mv_data):
        with pytest.raises(ValueError):
            mvn.manova(mv_data, DVS, [])

    def test_a_variable_cannot_hold_two_roles(self, mv_data):
        with pytest.raises(ValueError):
            mvn.manova(mv_data, DVS, ["group"], covariates=["y1"])

    def test_missing_column_is_refused(self, mv_data):
        with pytest.raises(ValueError):
            mvn.manova(mv_data, DVS + ["nope"], ["group"])

    def test_contrasts_cover_every_pair(self, mv_data):
        m = mvn.manova(mv_data, DVS, ["group"])
        sub = m.contrasts[(m.contrasts["Outcome"] == "y1") & (m.contrasts["Factor"] == "group")]
        assert len(sub) == 3                                        # 3 levels -> 3 pairs


# =====================================================================  demo data and reporting
class TestDemoData:
    def test_sem_demo_fits_well_and_finds_the_shared_residual(self):
        d = ds.sem_adoption_demo()
        model = ("Support =~ sup1 + sup2 + sup3 + sup4\nEfficacy =~ eff1 + eff2 + eff3 + eff4\n"
                 "Knowledge =~ kno1 + kno2 + kno3 + kno4\nAdoption =~ ado1 + ado2 + ado3 + ado4\n"
                 "Efficacy ~ Support\nKnowledge ~ Support + Efficacy\n"
                 "Adoption ~ Support + Efficacy + Knowledge")
        f = smd.sem(d, model)
        assert f.measures["cfi"] > 0.95 and f.measures["rmsea"] < 0.06
        top = f.modification.iloc[0]
        assert {top["lhs"], top["rhs"]} == {"kno3", "kno4"} and top["op"] == "~~"
        freed = smd.sem(d, model + "\nkno3 ~~ kno4")
        assert freed.measures["chisq"] < f.measures["chisq"]
        assert freed.measures["cfi"] > f.measures["cfi"]

    def test_sem_demo_path_coefficients_are_recovered(self):
        d = ds.sem_adoption_demo()
        f = smd.sem(d, "Support =~ sup1 + sup2 + sup3 + sup4\nEfficacy =~ eff1 + eff2 + eff3 + eff4\n"
                       "Efficacy ~ Support")
        beta = float(f.parameters.loc[(f.parameters["op"] == "~"), "std.all"].iloc[0])
        assert 0.40 < beta < 0.65                                   # built at 0.55

    def test_path_demo_is_saturated(self):
        d = ds.sem_adoption_demo()
        f = smd.sem(d, "efficacy_score ~ support_score\n"
                       "knowledge_score ~ support_score + efficacy_score\n"
                       "adoption_score ~ support_score + efficacy_score + knowledge_score")
        assert int(f.measures["df"]) == 0
        assert (f.r2["R²"] > 0.15).all()

    def test_pls_demo_has_one_weak_block(self):
        d = ds.pls_service_demo()
        mm = {"Reputation": [f"REP{i}" for i in range(1, 4)],
              "Quality": [f"QUAL{i}" for i in range(1, 5)],
              "Satisfaction": [f"SAT{i}" for i in range(1, 4)],
              "Loyalty": [f"LOY{i}" for i in range(1, 4)]}
        sm_ = {"Quality": ["Reputation"], "Satisfaction": ["Reputation", "Quality"],
               "Loyalty": ["Quality", "Satisfaction"]}
        f = pls.estimate(d, mm, sm_, blindfold=0)
        rel = f.reliability.set_index("Construct")
        assert rel.loc["Reputation", "alpha"] < 0.70                # the facet block, a Mode B candidate
        assert (rel.drop(index="Reputation")["rhoC"] > 0.80).all()
        assert f.discriminant["htmt_ok"]
        assert (f.r2["R²"] > 0.05).all()

    def test_manova_demo_moves_three_of_four_outcomes(self):
        d = ds.manova_trial_demo()
        dvs = ["yield_t_ha", "protein_pct", "water_use_eff", "plant_height_cm"]
        m = mvn.manova(d, dvs, ["treatment", "sex"], covariates=["pretest"], ss_type="III")
        pil = m.multivariate[m.multivariate["Test"] == "Pillai"].set_index("Effect")
        assert pil.loc["treatment", "p-value"] < 0.001
        assert pil.loc["sex", "p-value"] < 0.05
        sub = m.univariate[(m.univariate["Effect"] == "treatment")].set_index("Outcome")
        assert bool(sub.loc["yield_t_ha", "significant"])
        assert not bool(sub.loc["plant_height_cm", "significant"])  # why the follow-up matters

    def test_manova_demo_covariance_matrices_are_equal(self):
        d = ds.manova_trial_demo()
        b = mvn.box_m(d, ["yield_t_ha", "protein_pct", "water_use_eff"], ["treatment"])
        assert b["p"] > 0.01


class TestReporting:
    @pytest.mark.parametrize("kind", ["sem", "path", "plssem", "manova", "discriminant"])
    @pytest.mark.parametrize("lang", ["en", "ar"])
    def test_methodology_has_text_and_references(self, kind, lang):
        txt, refs = smr.methodology(kind, lang, n=400, p=9, latent=3, paths=3, dvs=["y1", "y2"],
                                    factors=["group"], covariates=[], box_p=0.03, constructs=4, items=18,
                                    groups=3, functions=2)
        assert len(txt) > 300
        assert len(refs) >= 4
        assert all(isinstance(r, str) and len(r) > 25 for r in refs)
        if lang == "ar":
            assert any("؀" <= c <= "ۿ" for c in txt)

    def test_interpretation_of_sem(self, fit_latent):
        for lang in ("en", "ar"):
            t = smr.interpret_sem(fit_latent, lang)
            assert len(t) > 150
            assert "Eff" in t

    def test_interpretation_of_pls(self, fit_pls):
        for lang in ("en", "ar"):
            t = smr.interpret_pls(fit_pls, lang)
            assert len(t) > 150

    def test_interpretation_of_manova(self, mv_data):
        m = mvn.manova(mv_data, DVS, ["group"])
        for lang in ("en", "ar"):
            t = smr.interpret_manova(m, "Pillai", lang)
            assert len(t) > 150
            assert "group" in t

    @pytest.mark.parametrize("kind", ["sem", "path", "plssem", "manova"])
    def test_code_snippets_in_three_languages(self, kind):
        c = smr.code(kind, model="Y ~ X", measurement={"F": ["a", "b"]}, structure={"F": []},
                     dvs=["y1", "y2"], factors=["g"], covariates=[])
        assert set(c) == {"R", "Python", "Stata"}
        for lang, body in c.items():
            assert len(body.splitlines()) >= 4, lang
        assert "lavaan" in c["R"] or "car" in c["R"] or "seminr" in c["R"]

    def test_every_reference_is_unique(self):
        vals = list(smr.REFS.values())
        assert len(vals) == len(set(vals))
        assert len(vals) >= 35
