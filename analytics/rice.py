"""RICE-2010: the Regional Integrated model of Climate and the Economy (Nordhaus 2010, PNAS 107: 11721–11726).

Twelve regions, 60 decades from 2005, with regional production, emissions, abatement costs and damages (temperature
and sea-level rise: thermal expansion, glaciers, Greenland and Antarctica) and one global carbon cycle and climate.
Implemented exactly as the distributed Excel model (base case); welfare is the Negishi-weighted sum of regional
utilities. On top of the base case the planner can solve:

* the cooperative optimum (choose μ(t, r) and s(t, r) to maximise Negishi-weighted welfare),
* a harmonised (uniform) carbon price, or a price in a coalition of regions only (the others stay at the base case),
* regional and global social costs of carbon from an emissions pulse (Ramsey discounting at each region's own
  consumption growth).

Validated against the MimiRICE2010 validation data (Excel outputs) for every variable.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from analytics import autograd as ag

_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "iam", "rice2010.json")
REGION_AR = {"US": "الولايات المتحدة", "EU": "الاتحاد الأوروبي", "Japan": "اليابان", "Russia": "روسيا", "Eurasia": "أوراسيا",
             "China": "الصين", "India": "الهند", "MidEast": "الشرق الأوسط", "Africa": "أفريقيا", "LatAm": "أمريكا اللاتينية",
             "OHI": "دول مرتفعة الدخل أخرى", "OthAsia": "بقية آسيا"}

GLOBAL = dict(T=60, tstep=10, start=2005, gama=0.300, mat0=787.0, mat1=829.0, mu0=1600.0, ml0=10010.0,
              b11=0.88, b12=0.12, b21=0.04704, b22=0.94796, b23=0.005, b32=0.00075, b33=0.99925,
              t2xco2=3.2, tocean0=0.0068, tatm0=0.83, tatm1=0.98, c1=0.208, c3=0.310, c4=0.05, fco22x=3.8)

_CACHE: dict = {}


def load() -> dict:
    if "p" not in _CACHE:
        with open(_PATH, encoding="utf-8") as fh:
            raw = json.load(fh)
        p = dict(GLOBAL)
        for k, v in raw.items():
            if k.startswith("_"):
                continue
            p[k] = np.asarray(v, float).T if isinstance(v, list) and np.ndim(v) == 2 else (np.asarray(v, float) if isinstance(v, list) and k != "regions" else v)
        p["etree"] = p["regtree"].sum(1)
        _CACHE["p"] = p
    return dict(_CACHE["p"])


def years(p=None) -> np.ndarray:
    p = p or GLOBAL
    return p["start"] + p["tstep"] * np.arange(p["T"])


def _v(x):
    return x.data if isinstance(x, ag.T) else np.asarray(x, float)


def _log10(x):
    return ag.log(x) / np.log(10) if isinstance(x, ag.T) else np.log10(x)


def simulate(p: dict, miu, s, e_pulse=None, record: bool = True, damage_scale: float = 1.0):
    """miu, s: sequences of length T of region vectors (arrays or tensors). e_pulse: GtC per year added to world E(t)."""
    T, R = p["T"], len(p["regions"])
    gama = p["gama"]
    K = p["k0"]
    MAT, MU, ML = p["mat0"], p["mu0"], p["ml0"]
    TATM, TOC = p["tatm0"], p["tocean0"]
    CCA = 0.0
    W = 0.0
    rec = {k: [] for k in ("YGROSS", "EIND", "ABATECOST", "CPRICE", "DAMFRAC", "DAMAGES", "YNET", "Y", "I", "C", "CPC", "K", "SLRDAM")} if record else None
    grec = {k: [] for k in ("E", "MAT", "MU", "ML", "FORC", "TATM", "TOCEAN", "TOTALSLR", "CCA")} if record else None
    cum = np.zeros(R)
    prev = {}
    # sea-level rise state
    slr = {}
    yg0 = None
    for i in range(T):
        m_i, s_i = miu[i], s[i]
        if i > 0:
            K = (1 - p["dk"]) ** 10 * K + 10 * prev["I"]
        yg = p["al"][i] * (p["l"][i] / 1000) ** (1 - gama) * K ** gama
        eind = p["sigma"][i] * yg * (1 - m_i)
        E = eind.sum() + p["etree"][i] if isinstance(eind, ag.T) else float(np.sum(eind)) + p["etree"][i]
        if e_pulse is not None:
            E = E + e_pulse[i]
        CCA = CCA + (eind.sum() if isinstance(eind, ag.T) else np.sum(eind)) * 10.0
        mpow = m_i ** p["expcost2"]
        abate = yg * p["cost1"][i] * mpow
        # carbon cycle (MAT(t) from t−1)
        if i == 1:
            MAT, MU, ML = p["mat1"], prev["MAT"] * p["b12"] + prev["MU"] * p["b22"] + prev["ML"] * p["b32"], prev["ML"] * p["b33"] + prev["MU"] * p["b23"]
        elif i > 1:
            MAT, MU, ML = (prev["MAT"] * p["b11"] + prev["MU"] * p["b21"] + prev["E"] * 10,
                           prev["MAT"] * p["b12"] + prev["MU"] * p["b22"] + prev["ML"] * p["b32"], prev["ML"] * p["b33"] + prev["MU"] * p["b23"])
        if i == 0:
            forc = p["fco22x"] * (_log10(((MAT + p["mat1"]) / 2 + 1e-6) / 596.4) / np.log10(2)) + p["forcoth"][i]
        else:
            matsum = MAT + (MAT * p["b11"] + MU * p["b21"] + E * 10)
            forc = p["fco22x"] * (_log10((matsum / 2 + 1e-6) / 596.4) / np.log10(2)) + p["forcoth"][i]
        if i == 1:
            TATM, TOC = p["tatm1"], prev["TOCEAN"] + p["c4"] * (prev["TATM"] - prev["TOCEAN"])
        elif i > 1:
            TATM = prev["TATM"] + p["c1"] * ((forc - (p["fco22x"] / p["t2xco2"]) * prev["TATM"]) - p["c3"] * (prev["TATM"] - prev["TOCEAN"]))
            TOC = prev["TOCEAN"] + p["c4"] * (prev["TATM"] - prev["TOCEAN"])
        # sea-level rise
        therm_eq = TATM * p["thermeq"]
        if i == 0:
            slr["therm"] = p["therm0"] + p["thermadj"] * (therm_eq - p["therm0"])
            gsic_rate = 0.01464
            slr["gsiccum"] = gsic_rate
            slr["gisremain"] = p["gis0"]
            gis_rate = p["gismelt0"]
            slr["giscum"] = p["gismelt0"] / 100
            slr["gisexp"] = 1.0
        else:
            slr["therm"] = slr["therm"] + p["thermadj"] * (therm_eq - slr["therm"])
            gsic_remain = p["gsictotal"] - slr["gsiccum"]
            gsic_rate = p["gsicmelt"] * 10 * (gsic_remain / p["gsictotal"]) ** p["gsicexp"] * TATM
            slr["gsiccum"] = slr["gsiccum"] + gsic_rate
            slr["gisremain"] = slr["gisremain"] - slr["gisrate"] / 100
            gis_rate = p["gismelt0"] if i == 1 else (p["gismeltabove"] * (TATM - p["gismineq"]) + p["gismelt0"]) * slr["gisexp"]
            slr["giscum"] = slr["giscum"] + gis_rate / 100
            slr["gisexp"] = 1.0 if i == 1 else 1.0 - (slr["giscum"] / p["gis0"]) ** p["gisexp"]
        slr["gisrate"] = gis_rate
        intercept = p["aisintercept"] if i < 11 else p["aismelt0"]
        if float(_v(TATM)) < 3.0:
            ais_rate = p["aismeltlow"] * TATM * p["aisratio"] + intercept
        else:
            ais_rate = p["aisinflection"] * p["aismeltlow"] + p["aismeltup"] * (TATM - 3.0) + intercept
        slr["aiscum"] = ais_rate / 100 if i == 0 else slr["aiscum"] + ais_rate / 100
        totalslr = slr["therm"] + slr["gsiccum"] + slr["giscum"] + slr["aiscum"]
        # damages
        if i == 0:
            slrdam = np.zeros(R)
        else:
            slrdam = 100.0 * p["slrmultiplier"] * (prev["TOTALSLR"] * p["slrdamlinear"] + prev["TOTALSLR"] ** 2 * p["slrdamquadratic"]) * \
                (prev["YGROSS"] / yg0) ** (1 / p["slrelasticity"])
        damfrac = damage_scale * ((p["a1"] * TATM + p["a2"] * TATM ** p["a3"]) / 100 + slrdam / 100)
        if i == 0:
            dam = yg * (1 - 1 / (1 + damfrac))
            ynet = yg / (1 + damfrac)
            yg0 = yg
        else:
            dam = yg * damfrac / (1.0 + damfrac ** 10)
            ynet = yg - dam
        Y = ynet - abate
        I = s_i * Y
        C = prev["C"] if i == T - 1 else Y - I
        cpc = 1000 * C / p["l"][i]
        el = p["elasmu"]
        periodu = ((1.0 / (1.0 - el)) * cpc ** (1.0 - el) + 1.0) * p["alpha"][i]
        cem = periodu * p["l"][i] * p["rr"][i]
        if i == T - 1:
            cem = cem / (1.0 - ((p["rr"][i - 1] / (1.0 + 0.015) ** 10) / p["rr"][i - 1]))
        if isinstance(cem, ag.T):
            W = W + (cem * (10 * p["scale1"])).sum()
        else:
            W = W + float(np.sum(cem * 10 * p["scale1"]))
        if record:
            cum = cum + _v(cem)
            for k, v in (("YGROSS", yg), ("EIND", eind), ("ABATECOST", abate), ("DAMFRAC", damfrac), ("DAMAGES", dam), ("YNET", ynet),
                         ("Y", Y), ("I", I), ("C", C), ("CPC", cpc), ("K", K), ("SLRDAM", slrdam)):
                rec[k].append(np.array(_v(v), float) * np.ones(R))
            rec["CPRICE"].append(p["pbacktime"][i] * 1000 * np.maximum(_v(m_i), 0) ** (p["expcost2"] - 1))
            for k, v in (("E", E), ("MAT", MAT), ("MU", MU), ("ML", ML), ("FORC", forc), ("TATM", TATM), ("TOCEAN", TOC),
                         ("TOTALSLR", totalslr), ("CCA", CCA)):
                grec[k].append(float(_v(v)))
        prev = dict(MAT=MAT, MU=MU, ML=ML, E=E, TATM=TATM, TOCEAN=TOC, TOTALSLR=totalslr, YGROSS=yg, I=I, C=C)
    W = W + float(np.sum(p["scale2"]))
    if not record:
        return W, None
    yr = years(p)
    reg = {k: pd.DataFrame(np.array(v), index=yr, columns=p["regions"]) for k, v in rec.items()}
    glob = pd.DataFrame(grec, index=yr)
    glob.index.name = "Year"
    reg["MIU"] = pd.DataFrame(np.array([_v(m) * np.ones(R) for m in miu]), index=yr, columns=p["regions"])
    reg["S"] = pd.DataFrame(np.array([_v(x) * np.ones(R) for x in s]), index=yr, columns=p["regions"])
    reg["REGUTILITY"] = pd.Series(10 * p["scale1"] * cum + p["scale2"], index=p["regions"])
    return W, {"regional": reg, "global": glob}


@dataclass
class RiceResult:
    scenario: str
    welfare: float
    out: dict
    info: dict = field(default_factory=dict)

    @property
    def glob(self) -> pd.DataFrame:
        return self.out["global"]

    def reg(self, k: str) -> pd.DataFrame:
        return self.out["regional"][k]


def base(p: dict | None = None, damage_scale: float = 1.0) -> RiceResult:
    p = p or load()
    W, out = simulate(p, list(p["MIU"]), list(p["S"]), damage_scale=damage_scale)
    return RiceResult("base", W, out, {})


def miu_from_price(p: dict, price) -> np.ndarray:
    """μ(t, r) implied by a carbon price ($/tC): CPRICE = 1000·pback(t, r)·μ^(θ₂−1)."""
    price = np.asarray(price, float).reshape(-1, 1) * np.ones((1, len(p["regions"])))
    return np.clip((np.maximum(price, 0) / (1000 * p["pbacktime"])) ** (1 / (p["expcost2"] - 1)), 0, 1)


def price_path(p: dict, p0: float, growth: float, start: int = 2015) -> np.ndarray:
    """Carbon price in $ per ton of carbon (×12/44 for $ per tCO₂)."""
    yr = years(p)
    return np.where(yr >= start, p0 * (1 + growth) ** (yr - start), 0.0)


def uniform_price(p0_co2: float, growth: float, coalition=None, p: dict | None = None, start: int = 2015,
                  damage_scale: float = 1.0) -> RiceResult:
    """A harmonised carbon price (given in $/tCO₂, converted to $/tC) applied in the regions of `coalition`
    (all if None); other regions keep the base-case control rates; savings stay at the base case."""
    p = p or load()
    pr = price_path(p, p0_co2 * 44 / 12, growth, start)
    m_new = miu_from_price(p, pr)
    miu = np.array(p["MIU"], float)
    cols = np.ones(len(p["regions"]), bool) if coalition is None else np.isin(p["regions"], list(coalition))
    use = (years(p) >= start)[:, None] & cols[None, :]
    miu = np.where(use, np.maximum(m_new, miu * 0 + m_new), miu)
    W, out = simulate(p, list(miu), list(p["S"]), damage_scale=damage_scale)
    return RiceResult("price", W, out, {"price 2015 ($/tCO2)": p0_co2, "growth": growth, "coalition": list(np.array(p["regions"])[cols])})


def optimise(p: dict | None = None, maxiter: int = 1500, x0=None, damage_scale: float = 1.0, fix_savings: bool = False,
             progress=None) -> RiceResult:
    """Cooperative (Negishi-weighted) optimum over μ(t, r) ∈ [0, 1] and s(t, r) ∈ [0, 1]; first period fixed at the base
    case. With fix_savings=True only μ is chosen (savings at the base case)."""
    p = p or load()
    T, R = p["T"], len(p["regions"])
    m0 = np.asarray(p["MIU"] if x0 is None else x0[0], float)
    s0 = np.asarray(p["S"] if x0 is None else x0[1], float)
    nv = (T - 1) * R
    scale = 1e-4
    it = [0]

    def f(x):
        xm = x[:nv].reshape(T - 1, R)
        xs = None if fix_savings else x[nv:].reshape(T - 1, R)
        lm = [ag.param(row) for row in xm]
        ls = [] if fix_savings else [ag.param(row) for row in xs]
        miu = [p["MIU"][0]] + lm
        s = [p["S"][0]] + (list(p["S"][1:]) if fix_savings else ls)
        W, _ = simulate(p, miu, s, record=False, damage_scale=damage_scale)
        out = -W * scale
        out.backward()
        g = np.concatenate([np.zeros(R) if l.grad is None else l.grad for l in lm + ls])
        it[0] += 1
        if progress and it[0] % 20 == 0:
            progress(min(it[0] / maxiter, 0.99), f"{it[0]}")
        return float(out.data), g
    x0v = np.r_[np.clip(m0[1:].ravel(), 0, 1)] if fix_savings else np.r_[np.clip(m0[1:].ravel(), 0, 1), np.clip(s0[1:].ravel(), 0.01, 0.99)]
    bnds = [(0.0, 1.0)] * nv + ([] if fix_savings else [(0.01, 0.99)] * nv)
    r = minimize(f, x0v, jac=True, method="L-BFGS-B", bounds=bnds, options=dict(maxiter=maxiter, ftol=1e-11, gtol=1e-8, maxcor=30))
    miu = np.vstack([p["MIU"][0], r.x[:nv].reshape(T - 1, R)])
    s = np.asarray(p["S"], float).copy() if fix_savings else np.vstack([p["S"][0], r.x[nv:].reshape(T - 1, R)])
    W, out = simulate(p, list(miu), list(s), damage_scale=damage_scale)
    return RiceResult("opt", W, out, {"converged": bool(r.success), "message": str(r.message), "iterations": int(r.nit)})


def scc(res: RiceResult, p: dict | None = None, year: int = 2015, prtp: float = 0.015, last_year: int = 2595,
        damage_scale: float = 1.0, eta: float = 1.5, discount: str = "global") -> dict:
    """SCC by region and world ($ per tCO₂): a pulse of 1 GtC/yr for one decade in `year`; the change in each region's
    consumption is discounted with the Ramsey factor (c₀/cₜ)^η/(1+ρ)^(t−t₀), using world consumption per capita
    (discount="global", as MimiRICE2010.compute_scc) or each region's own (discount="regional")."""
    p = p or load()
    yr = years(p)
    i0 = int(np.where(yr == year)[0][0])
    miu = res.reg("MIU").to_numpy()
    s = res.reg("S").to_numpy()
    e = np.zeros(p["T"])
    e[i0] = 1.0
    _, b = simulate(p, list(miu), list(s), damage_scale=damage_scale)
    _, m = simulate(p, list(miu), list(s), e_pulse=e, damage_scale=damage_scale)
    dC = -(m["regional"]["C"] - b["regional"]["C"]) * 1e12 / (10 * 1e9) * 12 / 44     # $ per tCO₂ per year of decade
    keep = (yr >= year) & (yr <= last_year)
    if discount == "global":
        gc = 1000 * b["regional"]["C"].sum(1) / p["l"].sum(1)
        cpc = pd.DataFrame(np.repeat(gc.to_numpy()[:, None], len(p["regions"]), 1), index=yr, columns=p["regions"])
        el = eta
    else:
        cpc = b["regional"]["CPC"]
        el = p["elasmu"]
    df = (cpc.iloc[i0] / cpc) ** el / ((1 + prtp) ** (yr - year))[:, None]
    reg = (dC * df * 10)[keep].sum()
    return {"regional": reg, "world": float(reg.sum()), "marginal damages": dC}
