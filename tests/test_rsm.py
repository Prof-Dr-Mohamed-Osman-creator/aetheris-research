"""v1.15.1 response surface and screening designs, validated against R (rsm 2.10.6) and published generator tables.
Reference values: tests/fixtures/v1151/r_results.json (tools/v1151_fixtures.R)."""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analytics import rsm  # noqa: E402

D = os.path.join(os.path.dirname(__file__), "fixtures", "v1151")
R = json.load(open(os.path.join(D, "r_results.json")))


def rd(n):
    return pd.read_csv(os.path.join(D, n))


@pytest.fixture(scope="module")
def chem():
    return rsm.fit_surface(rd("chemreact.csv"), "Yield", ["Time", "Temp"], 2, block="Block", coded=False,
                           lo_hi=[(80, 90), (170, 180)])


def test_second_order_coefficients_match_rsm(chem):
    ref = pd.DataFrame(R["chemreact"]["coef"]).set_index("Term")
    mine = chem.coef.set_index("Term")
    for term, rterm in [("Time", "x1"), ("Temp", "x2"), ("Time:Temp", "x1:x2"), ("Time^2", "x1^2"), ("Temp^2", "x2^2")]:
        assert abs(mine.loc[term, "Coefficient"] - ref.loc[rterm, "Estimate"]) < 1e-10, term
        assert abs(mine.loc[term, "Std. error"] - ref.loc[rterm, "SE"]) < 1e-10
        assert abs(mine.loc[term, "p-value"] - ref.loc[rterm, "p"]) < 1e-9
    assert abs(chem.r2 - R["chemreact"]["r2"]) < 1e-12
    # the block is parameterised sum-to-zero here and with treatment contrasts in R: twice the coefficient
    assert abs(2 * mine.loc["block[B1]", "Coefficient"] + ref.loc["BlockB2", "Estimate"]) < 1e-9


def test_sequential_anova_matches_rsm(chem):
    ref = pd.DataFrame(R["chemreact"]["anova"]).set_index("Source")
    mine = chem.anova.set_index("Source")
    for a, b in [("Blocks", "Block"), ("Linear", "FO(x1, x2)"), ("Interaction", "TWI(x1, x2)"), ("Quadratic", "PQ(x1, x2)"),
                 ("Residual", "Residuals")]:
        assert int(mine.loc[a, "df"]) == int(ref.loc[b, "df"]), a
        assert abs(mine.loc[a, "SS"] - ref.loc[b, "SS"]) < 1e-8, a
        if np.isfinite(mine.loc[a, "F"]):
            assert abs(mine.loc[a, "F"] - ref.loc[b, "F"]) < 1e-6, a
    # lack of fit plus pure error add up to the residual, and replicates are pooled within a block
    assert chem.lof["df_lof"] + chem.lof["df_pe"] == int(mine.loc["Residual", "df"])
    assert abs(chem.lof["ss_lof"] + chem.lof["ss_pe"] - mine.loc["Residual", "SS"]) < 1e-9
    assert chem.lof["p-value"] > 0.05


def test_canonical_analysis_matches_rsm(chem):
    cn = rsm.canonical(chem)
    ref = R["chemreact"]["xs"]
    assert abs(cn["stationary_coded"]["Time"] - ref["x1"]) < 1e-9
    assert abs(cn["stationary_coded"]["Temp"] - ref["x2"]) < 1e-9
    assert np.allclose(cn["eigenvalues"], R["chemreact"]["eigen"], atol=1e-9)
    assert cn["nature"] == "maximum" and cn["in_region"]
    assert abs(cn["predicted_by_block"]["(last block)"] - R["chemreact"]["yhat_xs"]) < 1e-8
    assert abs(cn["stationary_natural"]["Time"] - (85 + 5 * ref["x1"])) < 1e-9


def test_canonical_path_and_steepest_match_rsm(chem):
    p = rsm.canonical_path(chem, [0, 0.5, 1, 1.5, 2])
    ref = pd.DataFrame(R["chemreact"]["path"])
    assert np.allclose(p["Time"], [r[1] for r in ref.to_numpy()], atol=1e-3)
    assert np.allclose(p["Temp"], [r[2] for r in ref.to_numpy()], atol=1e-3)
    assert np.allclose(p["Time (natural)"], [r[4] for r in ref.to_numpy()], atol=1e-2)
    # the path is flat: the response changes slowly along the least curved eigenvector
    assert p["predicted"].iloc[0] >= p["predicted"].max() - 1e-9
    fo = rsm.fit_surface(rd("chemreact.csv").iloc[:7], "Yield", ["Time", "Temp"], 1, coded=False, lo_hi=[(80, 90), (170, 180)])
    assert np.allclose(fo.beta, R["chemreact_fo"]["coef"], atol=1e-10)
    st = rsm.steepest(fo, [0, 0.5, 1, 1.5])
    ref = np.array(R["chemreact_fo"]["steepest"], dtype=object)
    assert np.allclose(st["Time"], [float(r[1]) for r in ref], atol=1e-3)
    assert np.allclose(st["predicted"], [float(r[7]) for r in ref], atol=1e-3)


def test_rising_ridge():
    s = rsm.fit_surface(rd("ridge.csv"), "Response", ["A", "B"], 2, coded=True)
    assert np.allclose(s.beta, R["ridge"]["coef"], atol=1e-9)
    cn = rsm.canonical(s)
    assert np.allclose(list(cn["stationary_coded"].values()), R["ridge"]["xs"], atol=1e-8)
    assert np.allclose(cn["eigenvalues"], R["ridge"]["eigen"], atol=1e-8)
    assert not cn["in_region"]                       # the stationary point is far outside the design region
    r = rsm.steepest(s, [0, 1, 2])                   # ridge analysis stays inside and keeps rising
    assert r["predicted"].is_monotonic_increasing


def test_design_generators_match_rsm():
    c = rsm.ccd(3, center=2, alpha="rotatable", randomize=False)
    ref = pd.DataFrame(R["designs"]["ccd3"]).astype(float)
    mine = c.book[["x1", "x2", "x3"]].astype(float)
    assert len(mine) == len(ref) and abs(c.info["alpha"] - R["designs"]["alpha_rot_k3"]) < 1e-12
    assert {tuple(np.round(r, 6)) for r in mine.to_numpy()} == {tuple(np.round(r, 6)) for r in ref.to_numpy()}
    b = rsm.box_behnken(3, 3, randomize=False)
    refb = pd.DataFrame(R["designs"]["bbd3"]).astype(float)
    assert {tuple(r) for r in b.book[["x1", "x2", "x3"]].to_numpy()} == {tuple(r) for r in refb.to_numpy()}
    assert len(b.book) == 15 and (b.book[["x1", "x2", "x3"]].abs().sum(1) <= 2).all()
    assert abs(rsm.ccd(4, alpha="rotatable").info["alpha"] - R["designs"]["alpha_rot_k4"]) < 1e-12
    assert abs(rsm.ccd(3, alpha="face").info["alpha"] - 1.0) < 1e-12
    assert abs(rsm.ccd(3, alpha="spherical").info["alpha"] - np.sqrt(3)) < 1e-12


@pytest.mark.parametrize("k,p,res", [(3, 1, 3), (4, 1, 4), (5, 1, 5), (5, 2, 3), (6, 2, 4), (7, 2, 4), (8, 2, 5),
                                     (6, 3, 3), (7, 3, 4), (8, 3, 4), (7, 4, 3), (8, 4, 4), (9, 4, 4), (10, 4, 4),
                                     (11, 7, 3)])
def test_fractional_factorial_resolution(k, p, res):
    """Resolutions of the minimum-aberration designs, Montgomery (2017) Table 8.14."""
    d = rsm.frac_factorial(k, p, randomize=False)
    assert d.info["resolution"] == res and len(d.book) == 2 ** (k - p)
    X = d.book[[f"x{i + 1}" for i in range(k)]].to_numpy()
    assert set(np.unique(X)) == {-1.0, 1.0}
    assert np.allclose(X.T @ X, len(X) * np.eye(k))          # orthogonal main effects
    al = rsm.aliases(k, rsm.GENERATORS[(k, p)])
    assert len(al) >= 1 + k and al.iloc[0]["Effect"] == "I"


def test_plackett_burman_and_taguchi():
    pb = rsm.plackett_burman(12, randomize=False)
    X = pb.book[[f"x{i + 1}" for i in range(11)]].to_numpy()
    assert X.shape == (12, 11) and np.allclose(X.T @ X, 12 * np.eye(11)) and np.allclose(X.sum(0), 0)
    for name in rsm.TAGUCHI:
        a = rsm.taguchi_array(name)
        A = a.book[a.natural].to_numpy()
        assert A.shape[0] == rsm.TAGUCHI[name]["runs"]
        for i in range(A.shape[1]):
            assert pd.Series(A[:, i]).value_counts().std() == 0, (name, i)       # balanced levels
            for j in range(i + 1, A.shape[1]):
                assert pd.crosstab(A[:, i], A[:, j]).to_numpy().std() == 0, (name, i, j)   # orthogonal pairs


def test_effects_lenth_and_desirability():
    # Montgomery's filtration experiment, 2^4, single replicate (Table 6.10): A, C, D and AC, AD are active
    y = [45, 71, 48, 65, 68, 60, 80, 65, 43, 100, 45, 104, 75, 86, 70, 96]
    d = rsm.frac_factorial(4, 0, randomize=False).book
    d["y"] = y
    eff = rsm.effects(d, "y", ["x1", "x2", "x3", "x4"], order=4).set_index("Effect")
    assert abs(eff.loc["x1", "Estimate"] - 21.625) < 1e-9 and abs(eff.loc["x3", "Estimate"] - 9.875) < 1e-9
    assert abs(eff.loc["x4", "Estimate"] - 14.625) < 1e-9 and abs(eff.loc["x1:x3", "Estimate"] + 18.125) < 1e-9
    top = list(eff.index[:5])
    assert {"x1", "x3", "x4", "x1:x3", "x1:x4"} == set(top)
    hn = rsm.half_normal(eff.reset_index())
    assert hn["|Estimate|"].is_monotonic_increasing
    d1 = rsm.desirability_single(np.array([0, 5, 10]), "max", 0, 10)
    assert np.allclose(d1, [0, 0.5, 1])
    assert np.allclose(rsm.desirability_single(np.array([0, 5, 10]), "min", 0, 10), [1, 0.5, 0])
    assert np.allclose(rsm.desirability_single(np.array([0, 5, 10]), "target", 0, 10, 5), [0, 1, 0])


def test_multi_response_optimisation():
    h = rd("heli.csv")
    s1 = rsm.fit_surface(h, "ave", ["x1", "x2", "x3", "x4"], 2, block="block", coded=True)
    assert abs(s1.r2 - R["heli"]["r2"]) < 1e-9
    cn = rsm.canonical(s1)
    assert np.allclose(list(cn["stationary_coded"].values()), R["heli"]["xs"], atol=1e-6)
    assert np.allclose(cn["eigenvalues"], R["heli"]["eigen"], atol=1e-7)
    s2 = rsm.fit_surface(h, "logSD", ["x1", "x2", "x3", "x4"], 2, block="block", coded=True)
    best = rsm.optimise([s1, s2], [{"goal": "max", "low": h["ave"].min(), "high": h["ave"].max()},
                                   {"goal": "min", "low": h["logSD"].min(), "high": h["logSD"].max()}], span=1.0)
    assert 0 < best["D"] <= 1 and len(best["natural"]) == 4
    assert all(abs(v) <= 1.0001 for v in best["coded"].values())
    assert best["responses"]["ave"]["predicted"] > h["ave"].mean()


def test_taguchi_analysis():
    a = rsm.taguchi_array("L9 (3^4)", names=["A", "B", "C", "D"])
    book = a.book.copy()
    rng = np.random.default_rng(0)
    book["y1"] = [12, 15, 18, 14, 17, 11, 16, 13, 19]
    book["y2"] = book["y1"] + rng.normal(0, 0.5, 9).round(2)
    out = rsm.taguchi_analysis(book, "y1", ["A", "B", "C", "D"], kind="larger", rep_cols=["y1", "y2"])
    assert set(out["response_table"]["Factor"]) == {"A", "B", "C", "D"}
    assert out["response_table"]["Rank"].tolist().count(1) == 1
    assert set(out["optimal"]) == {"A", "B", "C", "D"}
    assert abs(rsm.sn_ratio(np.array([10.0, 10.0]), "smaller") + 20) < 1e-9
    assert abs(rsm.sn_ratio(np.array([10.0, 10.0]), "larger") - 20) < 1e-9
