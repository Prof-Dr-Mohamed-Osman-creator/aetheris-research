"""PAGE09: Policy Analysis of the Greenhouse Effect (Hope 2011, 2013), deterministic (mean-value) version with optional
Monte Carlo over its triangular distributions.

Eight regions (EU, USA, other OECD, former USSR & rest of Europe, China & centrally planned Asia, India & South-East
Asia, Africa & Middle East, Latin America), ten uneven analysis years 2009–2200, four gases (CO₂, CH₄, N₂O and the
linear gases) plus sulphates, a regional temperature pattern, sea-level rise, economic, non-economic and
sea-level impacts with adaptation, a discontinuity (large-scale) impact, abatement costs on marginal abatement cost
curves with learning, and equity-weighted discounted totals. Two emission scenarios ship with the model: policy A
(the A2 business-as-usual baseline) and policy B (a 2 °C-consistent path, emissions down about 50% by 2050). The
social cost of carbon is the change in equity-weighted discounted impacts from a 100 Gt CO₂ pulse, divided by the
pulse and re-expressed in the pulse year (as in MimiPAGE2009.compute_scc).

The equations follow MimiPAGE2009.jl component by component; outputs are compared with the PAGE09 Excel validation
files shipped with it.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "iam", "page09")
YEARS = np.array([2009, 2010, 2020, 2030, 2040, 2050, 2075, 2100, 2150, 2200], float)
Y0 = 2008.0
REGIONS = ["EU", "USA", "OECD", "USSR", "China", "SEAsia", "Africa", "LatAmerica"]
REGION_LABELS = {"EU": ("European Union", "الاتحاد الأوروبي"), "USA": ("United States", "الولايات المتحدة"),
                 "OECD": ("Other OECD", "بقية دول منظمة التعاون"), "USSR": ("Former USSR & rest of Europe", "الاتحاد السوفيتي السابق وبقية أوروبا"),
                 "China": ("China & centrally planned Asia", "الصين وآسيا المخططة مركزياً"), "SEAsia": ("India & South-East Asia", "الهند وجنوب شرق آسيا"),
                 "Africa": ("Africa & Middle East", "أفريقيا والشرق الأوسط"), "LatAmerica": ("Latin America", "أمريكا اللاتينية")}


def _read(path: str):
    with open(path, encoding="utf-8") as fh:
        lines = [ln.rstrip("\n") for ln in fh]
    kind = lines[0].strip()
    body = [ln for ln in lines if ln and not ln.startswith("#")]
    rows = [r.split(",") for r in body[1:]]
    if kind == "# Index: region" or kind == "# Index: time":
        return np.array([float(r[1]) for r in rows])
    return np.array([[float(x) for x in r[1:]] for r in rows])


def _f(name: str, policy: str = "policy-a", sub: str = "shared_parameters"):
    alt = os.path.join(_DIR, sub, policy, name + ".csv")
    if policy != "policy-a" and os.path.exists(alt):
        return _read(alt)
    return _read(os.path.join(_DIR, sub, name + ".csv"))


# scalar defaults (MimiPAGE2009 components); the uncertain ones are the triangular means
DEFAULTS = dict(
    # CO2 cycle
    e0_globalCO2emissions=38191.0315797948, pic_co2=278000.0, c0_co2=395000.0, air_co2=62.0, stay_co2=0.3, ccf_co2=9.66666666666667,
    ccfmax_co2=53.3333333333333, ce0_co2=2050000.0, res_co2=73.3333333333333, den_co2=7.8, f0_co2=1.735, fslope_co2=5.5,
    # CH4
    e0_ch4=363.00000000000006, pic_ch4=700.0, c0_ch4=1860.0, air_ch4=100.0, res_ch4=10.5, den_ch4=2.78, stim_ch4=0.0, f0_ch4=0.550, fslope_ch4=0.036,
    # N2O
    e0_n2o=11.046520000000001, pic_n2o=270.0, c0_n2o=322.0, air_n2o=100.0, res_n2o=114.0, den_n2o=7.8, stim_n2o=0.0, f0_n2o=0.180, fslope_n2o=0.12,
    # linear gases
    e0_lg=557.2112715473608, pic_lg=0.0, c0_lg=0.11, air_lg=100.0, res_lg=1000.0, den_lg=100000.0, stim_lg=0.0, f0_lg=0.022, fslope_lg=0.2,
    # sulphates
    d_sulph=-0.46666666666666673, ind_sulph=-0.4000000000000001,
    # climate
    tcr=1.70, frt=35.0, pole=1.50, lat_g=30.21989459076828, rlo=1.40,
    # sea level
    sltemp=1.7333333333333334, sla=1.00, sltau=1000.0, s0=0.15,
    # economy
    save=15.0, isat0=33.333333333333336,
    # market damages
    W_M=0.5, ipow_M=-0.13333333333333333, iben_M=0.1333333333333, tcal=3.0, gdp_focus0=27934.244777382406, pow_M=2.16666666666665,
    # non-market
    W_NM=0.5333333333333333, ipow_NM=0.0, iben_NM=0.08333333333333333, pow_NM=2.1666666666666665,
    # sea-level impacts
    W_SLR=1.0, ipow_SLR=-0.30, pow_SLR=0.7333333333333334, iben_SLR=0.0, scal_SLR=0.5,
    # discontinuity
    rand_dis=0.5, wdis=15.0, ipow_dis=-0.13333333333333333, distau=90.0, tdis=3.0, pdis=20.0,
    # equity weighting
    emuc=1.1666666667, equity=1.0, ptp=1.0333333333, civ=5.3e10,
    # abatement (shared)
    q0propmult=0.733333333333333334, qmaxmult=1.2666666666666666, c0mult=0.8333333333333334, curve_below=0.5, curve_above=0.4,
    cross=0.2, learn=0.2, automult=0.65, automult_adapt=0.65,
)

GAS_ABATE = {
    "CO2": dict(emit=8.333333333333334, q0prop=20.0, c0=-233.333333333333, qmaxminusq0=70.0, cmax=400.0, ies=150000.0, e0="e0_baselineCO2emissions", bau="bau_co2emissions", er="er_CO2emissionsgrowth"),
    "CH4": dict(emit=25.0, q0prop=10.0, c0=-4333.3333333333333, qmaxminusq0=51.66666666666666664, cmax=6333.33333333333, ies=2000.0, e0="e0_baselineCH4emissions", bau="bau_ch4emissions", er="er_CH4emissionsgrowth"),
    "N2O": dict(emit=0.0, q0prop=10.0, c0=-7333.333333333333, qmaxminusq0=51.66666666666666664, cmax=27333.3333333333, ies=53.3333333333333, e0="e0_baselineN2Oemissions", bau="bau_n2oemissions", er="er_N2Oemissionsgrowth"),
    "Lin": dict(emit=0.0, q0prop=10.0, c0=-233.333333333333, qmaxminusq0=70.0, cmax=333.333333333333, ies=2000.0, e0="e0_baselineLGemissions", bau="bau_linemissions", er="er_LGemissionsgrowth"),
}

ADAPT = {
    "SLR": dict(impmax="impmax_sealevel", plateau="sealevel_plateau", pstart="sealeveladaptstart", pyears="sealeveladapttimetoeffect",
                impred="sealevelimpactreduction", istart="sealevelimpactstart", iyears="sealevelimpactyearstoeffect", cp=0.0233333333333333, ci=0.00116666666666667),
    "M": dict(impmax="impmax_economic", plateau="plateau_increaseintolerableplateaufromadaptationM", pstart="pstart_startdateofadaptpolicyM",
              pyears="pyears_yearstilfulleffectM", impred="impred_eventualpercentreductionM", istart="istart_startdateM", iyears="iyears_yearstilfulleffectM", cp=0.0116666666666667, ci=0.0040000000),
    "NM": dict(impmax="impmax_noneconomic", plateau="plateau_increaseintolerableplateaufromadaptationNM", pstart="pstart_startdateofadaptpolicyNM",
               pyears="pyears_yearstilfulleffectNM", impred="impred_eventualpercentreductionNM", istart="istart_startdateNM", iyears="iyears_yearstilfulleffectNM", cp=0.0233333333333333, ci=0.00566666666666667),
}

POLICIES = {"policy-a": ("Policy A: business as usual (SRES A2)", "السياسة أ: استمرار الوضع الراهن (A2)"),
            "policy-b": ("Policy B: 2 °C-consistent abatement (−50% by 2050)", "السياسة ب: خفض متوافق مع 2 °م (−50% بحلول 2050)")}


def load(policy: str = "policy-a") -> dict:
    d = {"policy": policy}
    for nm in ("area", "e0_baselineCO2emissions", "e0_baselineCH4emissions", "e0_baselineN2Oemissions", "e0_baselineLGemissions",
               "pop0_initpopulation", "emitf_uncertaintyinBAUemissfactor", "q0f_negativecostpercentagefactor", "cmaxf_maxcostfactor",
               "cf_costregional", "wincf_weightsfactor", "impmax_sealevel", "impmax_economic", "impmax_noneconomic"):
        d[nm] = _f(nm, policy)
    for nm in ("er_CO2emissionsgrowth", "er_CH4emissionsgrowth", "er_N2Oemissionsgrowth", "er_LGemissionsgrowth",
               "grw_gdpgrowthrate", "popgrw_populationgrowth"):
        d[nm] = _f(nm, policy)
    for nm in ("lat_latitude", "rtl_0_realizedtemperature", "gdp_0", "nf_naturalsfx", "pse_sulphatevsbase", "se0_sulphateemissionsbase", "exf_excessforcing"):
        comp = {"lat_latitude": "ClimateTemperature", "rtl_0_realizedtemperature": "ClimateTemperature", "gdp_0": "GDP", "nf_naturalsfx": "SulphateForcing",
                "pse_sulphatevsbase": "SulphateForcing", "se0_sulphateemissionsbase": "SulphateForcing", "exf_excessforcing": "TotalForcing"}[nm]
        d[nm] = _f(f"{comp}-{nm}", policy, "unshared_parameters")
    for g in GAS_ABATE.values():
        d[g["bau"]] = _f(g["bau"], policy, "other_abatement_parameters")
    for a in ADAPT.values():
        for k in ("plateau", "pstart", "pyears", "impred", "istart", "iyears"):
            d[a[k]] = _f(a[k], policy, "other_adaptation_parameters")
    return d


def _yagg():
    y = YEARS
    lo = np.r_[Y0, (y[1:] + y[:-1]) / 2]
    hi = np.r_[(y[1:] + y[:-1]) / 2, y[-1]]
    return hi - lo


def _dt():
    return np.diff(np.r_[Y0, YEARS])


def _gas_cycle(e, e0, pic, c0, air, res, den, stim, land_t, land_t0):
    """CH₄ / N₂O / linear gases: one-box decay with natural feedback from land temperature."""
    n = len(YEARS)
    dt = _dt()
    tea = np.empty(n)
    re = np.empty(n)
    exc = c0 - pic
    rebase = exc * den
    for t in range(n):
        nte = stim * (land_t0 if t == 0 else land_t[t - 1])
        tea[t] = (e[t] + nte) * air / 100
        tea_prev = (e0 + stim * land_t0) * air / 100 if t == 0 else tea[t - 1]
        teay = (tea[t] + tea_prev) * dt[t] / 2
        prev = rebase if t == 0 else re[t - 1]
        re[t] = prev * np.exp(-dt[t] / res) + teay * res * (1 - np.exp(-dt[t] / res)) / dt[t]
    return pic + exc * re / rebase


def _overlap(ch4, n2o):
    return -0.47 * np.log(1 + 2.0e-5 * (ch4 * n2o) ** 0.75 + 5.3e-15 * ch4 * (ch4 * n2o) ** 1.52)


def _mac(g: dict, d: dict, er: np.ndarray, yagg, P):
    """Abatement cost of one gas class: MAC curves (exponential below and above zero cost) with learning and
    autonomous technical change. Returns total cost ($ million) by period and region and the reductions."""
    n, R = len(YEARS), len(REGIONS)
    e0 = d[g["e0"]]
    bau = d[g["bau"]]
    span = YEARS[-1] - Y0
    emitR = g["emit"] * d["emitf_uncertaintyinBAUemissfactor"]
    q0init = g["q0prop"] * d["q0f_negativecostpercentagefactor"]
    cmaxinit = g["cmax"] * d["cmaxf_maxcostfactor"]
    auto = (1 - P["automult"] ** (1 / span)) * 100
    c0g = (P["c0mult"] ** (1 / span) - 1) * 100
    qmg = (P["qmaxmult"] ** (1 / span) - 1) * 100
    q0g = (P["q0propmult"] ** (1 / span) - 1) * 100
    tc = np.zeros((n, R))
    cbe = np.zeros((n, R))
    cum = np.zeros(R)
    for t in range(n):
        yrs = YEARS[t] - Y0
        zc = (1 + emitR / 100 * yrs / span) * bau[t]
        if t > 0:
            cum = cum + cbe[t - 1] * yagg[t - 1]
        cumg = cum.sum()
        autofac = (1 - auto / 100) ** yrs
        c0 = g["c0"] * (1 + c0g / 100) ** yrs
        qmm = g["qmaxminusq0"] * (1 + qmg / 100) ** yrs
        learnfac = ((P["cross"] * cumg + (1 - P["cross"]) * cum + g["ies"]) / g["ies"]) ** -(np.log(1 / (1 - P["learn"])) / np.log(2))
        q0prop = q0init * (1 + q0g / 100) ** yrs
        q0 = (q0prop / 100) * (zc / 100) * e0
        qmax = (qmm / 100) * (zc / 100) * e0 + q0
        cmax = cmaxinit * learnfac * autofac
        blo = -2 * np.log((1 + P["curve_below"]) / (1 - P["curve_below"])) / q0
        alo = c0 / (np.exp(-blo * q0) - 1)
        bhi = 2 * np.log((1 + P["curve_above"]) / (1 - P["curve_above"])) / (qmax - q0)
        ahi = cmax / (np.exp(bhi * (qmax - q0)) - 1)
        cb = np.maximum(zc - er[t], 0)
        cbe[t] = cb * e0 / 100
        tcq0 = np.where(q0 == 0, 0.0, (alo / blo) * (1 - np.exp(-blo * q0)) - alo * q0)
        below = cbe[t] < q0
        tc[t] = np.where(below, (alo / blo) * (np.exp(blo * (cbe[t] - q0)) - np.exp(-blo * q0)) - alo * cbe[t],
                         (ahi / bhi) * (np.exp(bhi * (cbe[t] - q0)) - 1) - ahi * (cbe[t] - q0) + tcq0)
    return tc, cbe


def _adapt(a: dict, d: dict, gdp: np.ndarray, P):
    span = YEARS[-1] - Y0
    autop = (1 - P["automult_adapt"] ** (1 / span)) * 100
    autofac = ((1 - autop / 100) ** (YEARS - Y0))[:, None]
    y = YEARS[:, None]
    ps, py, pl = d[a["pstart"]], d[a["pyears"]], d[a["plateau"]]
    atl = np.where(y - ps < 0, 0.0, np.where((y - ps) / py < 1, (y - ps) / py * pl, pl))
    is_, iy, ir = d[a["istart"]], d[a["iyears"]], d[a["impred"]]
    imp = np.where(y - is_ < 0, 0.0, np.where((y - is_) / iy < 1, (y - is_) / iy * ir, ir))
    cp = a["cp"] * d["cf_costregional"]
    ci = a["ci"] * d["cf_costregional"]
    ac = atl * cp * gdp * autofac / 100 + imp * ci * gdp * d[a["impmax"]] * autofac / 100
    return atl, imp, ac


def _impact(i, W, iben, cal, powe, wincf, gdp_pc, focus, ipow, isatg, save, imp, impmax):
    iref = wincf * ((W + iben * cal) * (i / cal) ** powe - i * iben)
    igdp = iref * (gdp_pc / focus) ** ipow
    top = 100 - save
    isat = np.where(igdp < isatg, igdp, isatg + (top - isatg) * ((igdp - isatg) / ((top - isatg) + (igdp - isatg))))
    with np.errstate(divide="ignore", invalid="ignore"):
        isat = np.where(i < impmax, isat * (1 - imp / 100), isat * (1 - (imp / 100) * impmax / np.where(i == 0, 1, i)))
    return iref, igdp, isat


@dataclass
class PageResult:
    policy: str
    te: float
    td: float
    tpc: float
    tac: float
    out: dict

    def g(self, k):
        return self.out[k]


def run(d: dict | None = None, policy: str = "policy-a", params: dict | None = None, co2_pulse: dict | None = None,
        damage_mult: float = 1.0) -> PageResult:
    """Run PAGE09 once. `params` overrides scalar defaults; `co2_pulse` = {"year": y, "size": Mt CO₂} adds a pulse
    spread over the period around `year` (as MimiPAGE2009)."""
    d = d or load(policy)
    P = dict(DEFAULTS, **(params or {}))
    n, R = len(YEARS), len(REGIONS)
    dt = _dt()
    yagg = _yagg()
    area = d["area"]
    # ------------------------------------------------------------------ emissions
    E = {}
    for gas, key, e0 in (("CO2", "er_CO2emissionsgrowth", "e0_baselineCO2emissions"), ("CH4", "er_CH4emissionsgrowth", "e0_baselineCH4emissions"),
                         ("N2O", "er_N2Oemissionsgrowth", "e0_baselineN2Oemissions"), ("LG", "er_LGemissionsgrowth", "e0_baselineLGemissions")):
        E[gas] = d[key] * d[e0] / 100
    eg = {k: v.sum(1) for k, v in E.items()}
    if co2_pulse:
        i = int(np.where(YEARS == co2_pulse["year"])[0][0])
        eg["CO2"] = eg["CO2"].copy()
        eg["CO2"][i] += co2_pulse["size"] / yagg[i]
    # ------------------------------------------------------------------ climate (base temperatures)
    ocean = 1.0 - area.sum() / 510000000.0
    rtl0 = d["rtl_0_realizedtemperature"]
    rtl_g0 = float((rtl0 * area).sum() / area.sum())
    rt_g0 = ocean * rtl_g0 / P["rlo"] + (1 - ocean) * rtl_g0
    sens = P["tcr"] / (1.0 - (P["frt"] / 70.0) * (1.0 - np.exp(-70.0 / P["frt"])))
    rt_adj = (P["pole"] / 90.0) * (np.abs(d["lat_latitude"]) - P["lat_g"])
    conv = 1.0 + ocean / P["rlo"] - ocean
    # sulphate forcing
    se = d["se0_sulphateemissionsbase"] * d["pse_sulphatevsbase"] / 100
    sfx = se / area
    big0 = d["se0_sulphateemissionsbase"] / area
    bigSFD0 = P["d_sulph"] * big0 / ((big0 * area).sum() / area.sum())
    fs = bigSFD0 * sfx / big0 + P["ind_sulph"] / np.log(2) * np.log((d["nf_naturalsfx"] + sfx) / d["nf_naturalsfx"])
    # CO2 cycle with temperature feedback needs the temperature of the previous period: solve period by period
    rt = np.zeros((n, R))
    rtl = np.zeros((n, R))
    rtl_g = np.zeros(n)
    rt_g = np.zeros(n)
    c_co2 = np.zeros(n)
    tea = np.zeros(n)
    cea = np.zeros(n)
    renoccf = np.zeros(n)
    exc = P["c0_co2"] - P["pic_co2"]
    rebase = exc * P["den_co2"]
    # non-CO2 gases need land temperature of the previous period → compute inside the loop as well
    ch4 = np.zeros(n)
    n2o = np.zeros(n)
    lg = np.zeros(n)
    st = {g: dict(tea=0.0, re=0.0) for g in ("ch4", "n2o", "lg")}
    gas_par = {"ch4": ("CH4", P["e0_ch4"], P["pic_ch4"], P["c0_ch4"], P["air_ch4"], P["res_ch4"], P["den_ch4"], P["stim_ch4"]),
               "n2o": ("N2O", P["e0_n2o"], P["pic_n2o"], P["c0_n2o"], P["air_n2o"], P["res_n2o"], P["den_n2o"], P["stim_n2o"]),
               "lg": ("LG", P["e0_lg"], P["pic_lg"], P["c0_lg"], P["air_lg"], P["res_lg"], P["den_lg"], P["stim_lg"])}
    conc = {"ch4": ch4, "n2o": n2o, "lg": lg}
    ft = np.zeros(n)
    over_base = _overlap(P["c0_ch4"], P["c0_n2o"])
    for t in range(n):
        # CO2
        tea[t] = eg["CO2"][t] * P["air_co2"] / 100
        if t == 0:
            gain = P["ccf_co2"] * rt_g0
            tea0 = P["e0_globalCO2emissions"] * P["air_co2"] / 100
            teay = (tea[t] + tea0) * dt[t] / 2
            renoccf0 = rebase / (1 + gain / 100)
            ceabase = P["ce0_co2"] * P["air_co2"] / 100
            cea[t] = ceabase + teay
            renoccf[t] = P["stay_co2"] * ceabase * (1 - np.exp(-dt[t] / P["res_co2"])) + renoccf0 * np.exp(-dt[t] / P["res_co2"]) + \
                teay * np.exp(-dt[t] / (2 * P["res_co2"]))
        else:
            gain = min(P["ccf_co2"] * rt_g[t - 1], P["ccfmax_co2"])
            teay = (tea[t] + tea[t - 1]) * dt[t] / 2
            cea[t] = cea[t - 1] + teay
            renoccf[t] = P["stay_co2"] * cea[t - 1] * (1 - np.exp(-dt[t] / P["res_co2"])) + renoccf[t - 1] * np.exp(-dt[t] / P["res_co2"]) + \
                teay * np.exp(-dt[t] / (2 * P["res_co2"]))
        re_co2 = renoccf[t] * (1 + gain / 100)
        c_co2[t] = P["pic_co2"] + exc * re_co2 / rebase
        # other gases
        for k, (gname, e0, pic, c0, air, res, den, stim) in gas_par.items():
            nte = stim * (rtl_g0 if t == 0 else rtl_g[t - 1])
            tea_k = (eg[gname][t] + nte) * air / 100
            tea_prev = (e0 + stim * rtl_g0) * air / 100 if t == 0 else st[k]["tea"]
            teay_k = (tea_k + tea_prev) * dt[t] / 2
            excg = c0 - pic
            rb = excg * den
            prev = rb if t == 0 else st[k]["re"]
            re_k = prev * np.exp(-dt[t] / res) + teay_k * res * (1 - np.exp(-dt[t] / res)) / dt[t]
            st[k] = dict(tea=tea_k, re=re_k)
            conc[k][t] = pic + excg * re_k / rb
        f_co2 = P["f0_co2"] + P["fslope_co2"] * np.log(c_co2[t] / P["c0_co2"])
        f_ch4 = P["f0_ch4"] + P["fslope_ch4"] * (np.sqrt(ch4[t]) - np.sqrt(P["c0_ch4"])) + _overlap(ch4[t], P["c0_n2o"]) - over_base
        f_n2o = P["f0_n2o"] + P["fslope_n2o"] * (np.sqrt(n2o[t]) - np.sqrt(P["c0_n2o"])) + _overlap(P["c0_ch4"], n2o[t]) - over_base
        f_lg = P["f0_lg"] + P["fslope_lg"] * (lg[t] - P["c0_lg"])
        ft[t] = f_co2 + f_ch4 + f_n2o + f_lg + d["exf_excessforcing"][t]
        et = (sens / np.log(2.0)) * (ft[t] + fs[t]) / P["fslope_co2"]
        if t == 0:
            rt0 = (rtl0 - rt_adj) * conv
            rt[t] = rt0 + (1 - np.exp(-dt[t] / P["frt"])) * (et - rt0)
        else:
            rt[t] = rt[t - 1] + (1 - np.exp(-dt[t] / P["frt"])) * (et - rt[t - 1])
        rtl[t] = rt[t] / conv + rt_adj
        rtl_g[t] = (rtl[t] * area).sum() / area.sum()
        rt_g[t] = ocean * rtl_g[t] / P["rlo"] + (1 - ocean) * rtl_g[t]
    # sea level
    s = np.zeros(n)
    for t in range(n):
        es = P["sltemp"] * rt_g[t] + P["sla"]
        prev = P["s0"] if t == 0 else s[t - 1]
        s[t] = prev + (es - prev) * (1 - np.exp(-dt[t] / P["sltau"]))
    # ------------------------------------------------------------------ socio-economics
    pop = np.zeros((n, R))
    gdp = np.zeros((n, R))
    for t in range(n):
        base_p = d["pop0_initpopulation"] if t == 0 else pop[t - 1]
        pop[t] = base_p * (1 + d["popgrw_populationgrowth"][t] / 100) ** dt[t]
        base_g = d["gdp_0"] if t == 0 else gdp[t - 1]
        gdp[t] = base_g * (1 + d["grw_gdpgrowthrate"][t] / 100) ** dt[t]
    save = P["save"]
    isatg = P["isat0"] * (1 - save / 100)
    cons = gdp * (1 - save / 100)
    cons_pc = cons / pop
    cons_pc0 = (d["gdp_0"] / d["pop0_initpopulation"]) * (1 - save / 100)
    # abatement
    tct = np.zeros((n, R))
    cuts = {}
    for gas, g in GAS_ABATE.items():
        tc, cbe = _mac(g, d, d[g["er"]], yagg, P)
        tct += tc
        cuts[gas] = cbe
    tct_pc = tct / pop
    # adaptation
    A = {k: _adapt(a, d, gdp, P) for k, a in ADAPT.items()}
    act = sum(A[k][2] for k in A)
    act_pc = act / pop
    # impacts: sea level → market → non-market → discontinuity
    wincf = d["wincf_weightsfactor"]
    focus = P["gdp_focus0"]
    cons_after = cons_pc - tct_pc - act_pc
    gdp_after = cons_after / (1 - save / 100)
    i_slr = np.maximum(s[:, None] - A["SLR"][0], 0)
    _, _, isat_slr = _impact(i_slr, P["W_SLR"] * damage_mult, P["iben_SLR"], P["scal_SLR"], P["pow_SLR"], wincf, gdp_after, focus, P["ipow_SLR"],
                             isatg, save, A["SLR"][1], d["impmax_sealevel"])
    slr_pc = isat_slr / 100 * gdp_after
    rcons_slr = cons_after - slr_pc
    rgdp_slr = rcons_slr / (1 - save / 100)
    i_m = np.maximum(rtl - A["M"][0], 0)
    _, _, isat_m = _impact(i_m, P["W_M"] * damage_mult, P["iben_M"], P["tcal"], P["pow_M"], wincf, rgdp_slr, focus, P["ipow_M"], isatg, save,
                           A["M"][1], d["impmax_economic"])
    m_pc = isat_m / 100 * rgdp_slr
    rcons_m = rcons_slr - m_pc
    rgdp_m = rcons_m / (1 - save / 100)
    i_nm = np.maximum(rtl - A["NM"][0], 0)
    _, _, isat_nm = _impact(i_nm, P["W_NM"] * damage_mult, P["iben_NM"], P["tcal"], P["pow_NM"], wincf, rgdp_m, focus, P["ipow_NM"], isatg, save,
                            A["NM"][1], d["impmax_noneconomic"])
    nm_pc = isat_nm / 100 * rgdp_m
    rcons_nm = rcons_m - nm_pc
    rgdp_nm = rcons_nm / (1 - save / 100)
    # discontinuity
    idis = np.maximum(0, rt_g - P["tdis"])
    occur = np.zeros(n)
    igdp_dis = np.zeros((n, R))
    for t in range(n):
        hit = idis[t] * (P["pdis"] / 100) > P["rand_dis"]
        occur[t] = 1.0 if (hit or (t > 0 and occur[t - 1] == 1)) else 0.0
        expf = np.exp(-dt[t] / P["distau"])
        eq = wincf * P["wdis"] * damage_mult * (rgdp_nm[t] / focus) ** P["ipow_dis"]
        prev = np.zeros(R) if t == 0 else igdp_dis[t - 1]
        igdp_dis[t] = (occur[t] * (1 - expf) * eq) if t == 0 else prev + occur[t] * (1 - expf) * (eq - prev)
    isat_dis = np.where(igdp_dis < isatg, igdp_dis, isatg + (100 - isatg) * ((igdp_dis - isatg) / ((100 - isatg) + (igdp_dis - isatg))))
    dis_pc = isat_dis / 100 * rgdp_nm
    rcons_dis = rcons_nm - dis_pc
    # ------------------------------------------------------------------ equity weighting and discounting
    emuc, eq = P["emuc"], P["equity"]
    df = (1 + P["ptp"] / 100) ** (-(YEARS - Y0))
    k0 = (cons_pc0[0] ** emuc) / (1 - emuc)
    wtct = k0 * (cons_pc ** (1 - emuc) - (cons_pc - tct_pc) ** (1 - emuc))
    eact = k0 * (cons_pc ** (1 - emuc) - (cons_pc - act_pc) ** (1 - emuc))
    dr = P["ptp"] + emuc * (d["grw_gdpgrowthrate"] - d["popgrw_populationgrowth"])
    dfc = np.cumprod((1 + dr / 100) ** (-dt[:, None]), axis=0)
    if eq == 0:
        pct = tct_pc * pop
        pcdt = pct * dfc
        wacdt = act * dfc
        wit = (cons_after - rcons_dis) * pop
        widt = wit * dfc
    else:
        pct = ((1 - eq) * tct_pc + eq * wtct) * pop
        wact = ((1 - eq) * act_pc + eq * eact) * pop
        pcdt = pct * df[:, None]
        wacdt = wact * df[:, None]
        wit = k0 * (cons_after ** (1 - emuc) - rcons_dis ** (1 - emuc)) * pop
        widt = wit * df[:, None]
    pcdat = pcdt * yagg[:, None]
    addt = widt * yagg[:, None]
    aact = wacdt * yagg[:, None]
    tpc = float(pcdat.sum())
    addt_gt = float(addt.sum())
    tac = float(aact.sum())
    td = min(addt_gt, P["civ"])
    te = min(td + tpc + tac, P["civ"])
    out = dict(year=YEARS, rt_g=rt_g, rtl=rtl, rtl_g=rtl_g, s=s, c_co2=c_co2, c_ch4=ch4, c_n2o=n2o, c_lg=lg, ft=ft, fs=fs, e_co2=eg["CO2"],
               e_ch4=eg["CH4"], e_n2o=eg["N2O"], e_lg=eg["LG"], gdp=gdp, pop=pop, cons_pc=cons_pc, cons_pc0=cons_pc0, tct=tct, tct_pc=tct_pc,
               act=act, act_pc=act_pc, slr_pc=slr_pc, market_pc=m_pc, nonmarket_pc=nm_pc, dis_pc=dis_pc, rcons_dis=rcons_dis,
               cons_after=cons_after, isat_m=isat_m, isat_nm=isat_nm, isat_slr=isat_slr, isat_dis=isat_dis, df=df, dfc=dfc, dr=dr,
               addt=addt, pcdat=pcdat, aact=aact, occur=occur, cuts=cuts, yagg=yagg, A=A, sens=sens, P=P)
    return PageResult(d["policy"], te, td, tpc, tac, out)


def scc(year: int = 2020, policy: str = "policy-a", params: dict | None = None, pulse: float = 100_000.0, d: dict | None = None,
        damage_mult: float = 1.0) -> dict:
    """Social cost of CO₂ ($ per tCO₂ in `year` dollars): Δ(equity-weighted discounted impacts)/pulse, undiscounted to
    `year` with df(year)·(c_focus(year)/c_focus,0)^−η (MimiPAGE2009.compute_scc)."""
    d = d or load(policy)
    b = run(d, policy, params, damage_mult=damage_mult)
    m = run(d, policy, params, co2_pulse={"year": year, "size": pulse}, damage_mult=damage_mult)
    i = int(np.where(YEARS == year)[0][0])
    P = b.out["P"]
    und = b.out["df"][i] * (b.out["cons_pc"][i, 0] / b.out["cons_pc0"][0]) ** (-P["emuc"])
    val = (m.td - b.td) / pulse / und
    contrib = (m.out["addt"] - b.out["addt"]).sum(1) / pulse / und
    by_region = (m.out["addt"] - b.out["addt"]).sum(0) / pulse / und
    return {"SCC": float(val), "by period": pd.Series(contrib, index=YEARS.astype(int)), "by region": pd.Series(by_region, index=REGIONS)}


# triangular distributions (min, mode, max) of the main PAGE09 uncertain parameters — Hope (2011); MimiPAGE2009 mcs.jl.
# The deterministic defaults above are their means (min + mode + max)/3.
TRIANGULAR = {
    "tcr": (1.0, 1.3, 2.8), "frt": (10.0, 30.0, 65.0), "air_co2": (57.0, 62.0, 67.0), "res_co2": (50.0, 70.0, 100.0),
    "ccf_co2": (4.0, 10.0, 15.0), "ccfmax_co2": (30.0, 50.0, 80.0), "stay_co2": (0.25, 0.3, 0.35),
    "d_sulph": (-0.8, -0.4, -0.2), "ind_sulph": (-0.8, -0.4, 0.0), "rlo": (1.2, 1.4, 1.6), "pole": (1.0, 1.5, 2.0),
    "s0": (0.1, 0.15, 0.2), "sltemp": (0.7, 1.5, 3.0), "sla": (0.5, 1.0, 1.5), "sltau": (500.0, 1000.0, 1500.0),
    "isat0": (20.0, 30.0, 50.0), "save": (10.0, 15.0, 20.0), "tcal": (2.5, 3.0, 3.5),
    "W_M": (0.2, 0.5, 0.8), "pow_M": (1.5, 2.0, 3.0), "iben_M": (0.0, 0.1, 0.3), "ipow_M": (-0.3, -0.1, 0.0),
    "W_NM": (0.1, 0.5, 1.0), "pow_NM": (1.5, 2.0, 3.0), "iben_NM": (0.0, 0.05, 0.2), "ipow_NM": (-0.2, 0.0, 0.2),
    "W_SLR": (0.5, 1.0, 1.5), "pow_SLR": (0.5, 0.7, 1.0), "ipow_SLR": (-0.4, -0.3, -0.2), "scal_SLR": (0.45, 0.5, 0.55),
    "tdis": (2.0, 3.0, 4.0), "pdis": (10.0, 20.0, 30.0), "wdis": (5.0, 15.0, 25.0), "distau": (20.0, 50.0, 200.0), "ipow_dis": (-0.3, -0.1, 0.0),
    "civ": (1e10, 5e10, 1e11), "emuc": (0.5, 1.0, 2.0), "ptp": (0.1, 1.0, 2.0), "automult_adapt": (0.5, 0.65, 0.8),
    "q0propmult": (0.3, 0.7, 1.2), "qmaxmult": (1.0, 1.3, 1.5),
}


def monte_carlo(n: int = 500, policy: str = "policy-a", year: int = 2020, seed: int = 1, progress=None) -> pd.DataFrame:
    """Draw the uncertain parameters from their triangular distributions and the discontinuity trigger from U(0,1);
    report the SCC, warming and total effect for each draw."""
    rng = np.random.default_rng(seed)
    d = load(policy)
    rows = []
    for j in range(n):
        if progress and j % 25 == 0:
            progress((j + 1) / n, f"{j + 1}/{n}")
        pr = {k: float(rng.triangular(*v)) for k, v in TRIANGULAR.items()}
        pr["rand_dis"] = float(rng.uniform())
        try:
            sc = scc(year, policy, pr, d=d)
            b = run(d, policy, pr)
            rows.append({**{k: pr[k] for k in ("tcr", "frt", "W_M", "emuc", "ptp")}, "SCC": sc["SCC"], "T 2100": b.out["rt_g"][7],
                         "T 2200": b.out["rt_g"][-1], "Total effect ($ trillion)": b.te / 1e6})
        except Exception:  # noqa: BLE001
            continue
    return pd.DataFrame(rows)
