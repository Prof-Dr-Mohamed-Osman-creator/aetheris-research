"""Integrated assessment models of climate and the economy (§2.6).

* DICE-2016R2 (Nordhaus 2017, 2018): the full GAMS model, 100 five-year periods from 2015. The planner chooses the
  emission-control rate μ(t) and the saving rate s(t) to maximise discounted utility; the gradient of welfare with
  respect to all 189 controls comes from reverse-mode automatic differentiation of the simulation (analytics.autograd)
  and the problem is solved by L-BFGS-B with the GAMS bounds. The social cost of carbon is the ratio of the welfare
  shadow prices of emissions and consumption, −1000·∂W/∂E(t) / ∂W/∂C(t), as in the GAMS code, and also by the
  marginal-damage (pulse) method with constant or Ramsey discounting (as in MimiDICE / the US EPA).
* Scenarios: business as usual (μ fixed at its 2015 value), optimal policy, temperature limits (2 °C, 1.5 °C, via a
  smooth penalty), a carbon-price path, Stern-type discounting, and user-defined parameter changes.
* Sensitivity: climate sensitivity, damage coefficient, discounting, backstop price; Monte Carlo over the uncertain
  parameters.

Validated against the published DICE-2016R2 GAMS outputs (optimal run) and the MimiDICE2016R2 SCC validation file.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from analytics import autograd as ag

# ---------------------------------------------------------------------------------------------- parameters
DICE2016R2 = dict(
    T=100, tstep=5, start=2015,
    # population and technology
    pop0=7403.0, popadj=0.134, popasym=11500.0, gama=0.300, dk=0.100, q0=105.5, k0=223.0, a0=5.115, ga0=0.076, dela=0.005,
    # emissions
    gsigma1=-0.0152, dsig=-0.001, eland0=2.6, deland=0.115, e0=35.85, miu0=0.03, cca0=400.0, cumetree0=100.0, fosslim=6000.0,
    # carbon cycle
    mat0=851.0, mu0=460.0, ml0=1740.0, mateq=588.0, mueq=360.0, mleq=1720.0, b12=0.12, b23=0.007,
    # climate
    t2xco2=3.1, fex0=0.5, fex1=1.0, tocean0=0.0068, tatm0=0.85, c1=0.1005, c3=0.088, c4=0.025, fco22x=3.6813,
    # damages
    a1=0.0, a2=0.00227, a3=2.0,
    # abatement
    expcost2=2.6, pback=550.0, gback=0.025, limmiu=1.2, tnopol=45, cprice0=2.0, gcprice=0.02,
    # preferences
    elasmu=1.45, prstp=0.015, scale1=0.0302455265681763, scale2=-10993.704,
)

PARAM_LABELS = {
    "t2xco2": ("Equilibrium climate sensitivity (°C per CO₂ doubling)", "حساسية المناخ التوازنية (°م لكل تضاعف CO₂)"),
    "a2": ("Damage coefficient (fraction of output per °C²)", "معامل الضرر (نسبة الناتج لكل °م²)"),
    "a3": ("Damage exponent", "أسّ دالة الضرر"),
    "prstp": ("Pure rate of time preference", "معدل التفضيل الزمني الصرف"),
    "elasmu": ("Elasticity of marginal utility (η)", "مرونة المنفعة الحدية (η)"),
    "pback": ("Backstop price 2015 ($/tCO₂)", "سعر تقنية الإحلال 2015 (دولار/طن CO₂)"),
    "gback": ("Backstop cost decline per period", "انخفاض تكلفة الإحلال لكل فترة"),
    "expcost2": ("Exponent of the abatement cost function", "أسّ دالة تكلفة الخفض"),
    "ga0": ("Initial TFP growth per 5 years", "نمو الإنتاجية الكلية الأولي لكل 5 سنوات"),
    "popasym": ("Asymptotic population (millions)", "عدد السكان النهائي (مليون)"),
    "gsigma1": ("Initial decarbonisation rate (per year)", "معدل إزالة الكربون الأولي (سنوياً)"),
    "limmiu": ("Upper limit on control rate (negative emissions)", "الحد الأعلى لمعدل التحكم (انبعاثات سالبة)"),
    "fosslim": ("Fossil-fuel limit (GtC)", "حد الوقود الأحفوري (جيجا طن كربون)"),
}

SCENARIOS = {
    "bau": ("Business as usual (no new policy)", "استمرار الوضع الراهن (بلا سياسة جديدة)"),
    "opt": ("Optimal policy (cost–benefit)", "السياسة المثلى (التكلفة والعائد)"),
    "t2": ("Limit warming to 2 °C", "حصر الاحترار عند 2 °م"),
    "t15": ("Limit warming to 1.5 °C", "حصر الاحترار عند 1.5 °م"),
    "stern": ("Stern discounting (ρ = 0.1%, η = 1)", "خصم ستيرن (ρ = 0.1%، η = 1)"),
    "tax": ("Carbon-price path (user)", "مسار سعر الكربون (من المستخدم)"),
}


def years(p: dict = DICE2016R2) -> np.ndarray:
    return p["start"] + p["tstep"] * np.arange(p["T"])


@dataclass
class Exog:
    L: np.ndarray
    al: np.ndarray
    sigma: np.ndarray
    pbacktime: np.ndarray
    cost1: np.ndarray
    etree: np.ndarray
    cumetree: np.ndarray
    forcoth: np.ndarray
    rr: np.ndarray
    lrsav: float


def exogenous(p: dict) -> Exog:
    T, ts = p["T"], p["tstep"]
    t = np.arange(1, T + 1)
    L = np.empty(T)
    L[0] = p["pop0"]
    for i in range(1, T):
        L[i] = L[i - 1] * (p["popasym"] / L[i - 1]) ** p["popadj"]
    ga = p["ga0"] * np.exp(-p["dela"] * ts * (t - 1))
    al = np.empty(T)
    al[0] = p["a0"]
    for i in range(1, T):
        al[i] = al[i - 1] / (1 - ga[i - 1])
    gsig = p["gsigma1"] * (1 + p["dsig"]) ** (ts * (t - 1))
    sigma = np.empty(T)
    sigma[0] = p["e0"] / (p["q0"] * (1 - p["miu0"]))
    for i in range(1, T):
        sigma[i] = sigma[i - 1] * np.exp(gsig[i - 1] * ts)
    pbacktime = p["pback"] * (1 - p["gback"]) ** (t - 1)
    cost1 = pbacktime * sigma / p["expcost2"] / 1000
    etree = p["eland0"] * (1 - p["deland"]) ** (t - 1)
    cumetree = p["cumetree0"] + np.r_[0, np.cumsum(etree[:-1] * ts / 3.666)]
    forcoth = np.where(t < 18, p["fex0"] + (1 / 17) * (p["fex1"] - p["fex0"]) * (t - 1), p["fex1"])
    rr = 1 / (1 + p["prstp"]) ** (ts * (t - 1))
    lrsav = (p["dk"] + .004) / (p["dk"] + .004 * p["elasmu"] + p["prstp"]) * p["gama"]
    return Exog(L, al, sigma, pbacktime, cost1, etree, cumetree, forcoth, rr, lrsav)


def _v(x):
    return x.data if isinstance(x, ag.T) else x


def simulate(p: dict, miu, s, ex: Exog | None = None, e_pulse=None, c_pulse=None, record: bool = True,
             penalty: dict | None = None):
    """Run DICE forward. `miu`, `s` (length T) may be arrays or autograd tensors; `e_pulse` (GtCO₂/yr added to E(t)) and
    `c_pulse` (trillion $ added to C(t)) are used for shadow prices. Returns (utility, paths)."""
    ex = ex or exogenous(p)
    T, ts = p["T"], p["tstep"]
    b11, b12, b23 = 1 - p["b12"], p["b12"], p["b23"]
    b21 = b12 * p["mateq"] / p["mueq"]
    b22 = 1 - b21 - b23
    b32 = b23 * p["mueq"] / p["mleq"]
    b33 = 1 - b32
    lam = p["fco22x"] / p["t2xco2"]
    K, MAT, MU, ML, TATM, TOC, CCA = p["k0"], p["mat0"], p["mu0"], p["ml0"], p["tatm0"], p["tocean0"], p["cca0"]
    util = 0.0
    pen = 0.0
    TATM_prev = TOC_prev = None
    rec = {k: [] for k in ("K", "YGROSS", "DAMFRAC", "DAMAGES", "ABATECOST", "YNET", "Y", "I", "C", "CPC", "EIND", "E", "MAT",
                           "MU", "ML", "FORC", "TATM", "TOCEAN", "CCA", "CPRICE", "MIU", "S")} if record else None
    for i in range(T):
        m_i, s_i = miu[i], s[i]
        ygross = ex.al[i] * (ex.L[i] / 1000) ** (1 - p["gama"]) * K ** p["gama"]
        eind = ex.sigma[i] * ygross * (1 - m_i)
        E = eind + ex.etree[i]
        if e_pulse is not None:
            E = E + e_pulse[i]
        forc = p["fco22x"] * ag.log(MAT / p["mateq"]) / np.log(2) + ex.forcoth[i] if isinstance(MAT, ag.T) else \
            p["fco22x"] * np.log(MAT / p["mateq"]) / np.log(2) + ex.forcoth[i]
        if i > 0:                                                   # TATM(t) uses FORC(t), as in GAMS
            TATM = TATM_prev + p["c1"] * ((forc - lam * TATM_prev) - p["c3"] * (TATM_prev - TOC_prev))
            TOC = TOC_prev + p["c4"] * (TATM_prev - TOC_prev)
        damfrac = p["a1"] * TATM + p["a2"] * TATM ** p["a3"]
        mpow = m_i ** p["expcost2"] if isinstance(m_i, ag.T) else max(_v(m_i), 0.0) ** p["expcost2"]
        abate = ygross * ex.cost1[i] * mpow
        ynet = ygross * (1 - damfrac)
        Y = ynet - abate
        I = s_i * Y
        C = Y - I
        if c_pulse is not None:
            C = C + c_pulse[i]
        cpc = 1000 * C / ex.L[i]
        periodu = (cpc ** (1 - p["elasmu"]) - 1) / (1 - p["elasmu"]) - 1 if abs(p["elasmu"] - 1) > 1e-9 else \
            (ag.log(cpc) if isinstance(cpc, ag.T) else np.log(cpc)) - 1
        util = util + periodu * ex.L[i] * ex.rr[i]
        if penalty is not None and penalty.get("tmax") is not None:
            over = TATM - penalty["tmax"]
            if isinstance(over, ag.T):
                pen = pen + ag.maximum(over, 0.0) ** 2
            else:
                pen = pen + max(over, 0.0) ** 2
        if record:
            for k, v in (("K", K), ("YGROSS", ygross), ("DAMFRAC", damfrac), ("DAMAGES", ygross * damfrac), ("ABATECOST", abate),
                         ("YNET", ynet), ("Y", Y), ("I", I), ("C", C), ("CPC", cpc), ("EIND", eind), ("E", E), ("MAT", MAT),
                         ("MU", MU), ("ML", ML), ("FORC", forc), ("TATM", TATM), ("TOCEAN", TOC), ("CCA", CCA), ("MIU", m_i), ("S", s_i)):
                rec[k].append(float(_v(v)))
            rec["CPRICE"].append(float(ex.pbacktime[i] * max(float(_v(m_i)), 0.0) ** (p["expcost2"] - 1)))
        # transitions to t+1
        TATM_prev, TOC_prev = TATM, TOC
        K = (1 - p["dk"]) ** ts * K + ts * I
        MAT, MU, ML = MAT * b11 + MU * b21 + E * (ts / 3.666), MAT * b12 + MU * b22 + ML * b32, ML * b33 + MU * b23
        CCA = CCA + eind * ts / 3.666
    W = ts * p["scale1"] * util + p["scale2"]
    if penalty is not None and penalty.get("tmax") is not None:
        W = W - penalty.get("weight", 1e4) * pen
    if not record:
        return W, None
    out = pd.DataFrame({k: np.asarray(v) for k, v in rec.items()})
    out.insert(0, "Year", years(p))
    out["L"] = ex.L
    out["SIGMA"] = ex.sigma
    out["RI"] = np.r_[(1 + p["prstp"]) * (out["CPC"].to_numpy()[1:] / out["CPC"].to_numpy()[:-1]) ** (p["elasmu"] / ts) - 1, np.nan]
    out["CCATOT"] = out["CCA"] + ex.cumetree
    out["PPM"] = out["MAT"] / 2.13
    return W, out


# ---------------------------------------------------------------------------------------------- optimisation
def mu_upper(p: dict, neg_from: int | None = None) -> np.ndarray:
    """GAMS bounds: μ ≤ 1 before period 30 (2160), μ ≤ limmiu afterwards; `neg_from` moves the start of negative
    emissions (μ > 1) to another year."""
    yr = years(p)
    first = 2160 if neg_from is None else neg_from
    return np.where(yr >= first, p["limmiu"], 1.0)


def _bounds(p: dict, free_miu: np.ndarray, free_s: np.ndarray, mu_up=None):
    mu_up = mu_upper(p) if mu_up is None else mu_up
    return [(0.0, mu_up[i]) for i in np.where(free_miu)[0]] + [(1e-4, 0.9999) for _ in np.where(free_s)[0]]


@dataclass
class DiceResult:
    scenario: str
    params: dict
    paths: pd.DataFrame
    welfare: float
    scc: pd.Series | None = None
    info: dict = field(default_factory=dict)

    def summary(self, at=(2020, 2030, 2050, 2100)) -> pd.DataFrame:
        d = self.paths.set_index("Year")
        cols = {"TATM": "Temperature (°C)", "E": "Emissions (GtCO₂/yr)", "MIU": "Control rate μ", "CPRICE": "Carbon price ($/tCO₂)",
                "DAMFRAC": "Damages (% of GDP)", "PPM": "CO₂ (ppm)", "YGROSS": "Gross output (tril. $)", "CPC": "Consumption per capita (000 $)"}
        out = d.loc[[a for a in at if a in d.index], list(cols)].rename(columns=cols)
        out["Damages (% of GDP)"] *= 100
        if self.scc is not None:
            out.insert(0, "SCC ($/tCO₂)", self.scc.reindex(out.index).to_numpy())
        return out


def _controls(p, ex, x, fixed_miu, fixed_s, free_miu, free_s, as_tensor):
    nm = int(free_miu.sum())
    if as_tensor:
        xm, xs = x[:nm], x[nm:]
        miu = [None] * p["T"]
        s = [None] * p["T"]
        jm = js = 0
        for i in range(p["T"]):
            if free_miu[i]:
                miu[i] = xm[jm]
                jm += 1
            else:
                miu[i] = float(fixed_miu[i])
            if free_s[i]:
                s[i] = xs[js]
                js += 1
            else:
                s[i] = float(fixed_s[i])
        return miu, s
    miu = fixed_miu.copy()
    s = fixed_s.copy()
    miu[free_miu] = x[:nm]
    s[free_s] = x[nm:]
    return miu, s


def optimise(p: dict | None = None, scenario: str = "opt", tmax: float | None = None, fix_miu=None, fix_s=None,
             x0: tuple | None = None, maxiter: int = 3000, tol: float = 1e-10, scc: bool = True, mu_up=None,
             neg_from: int | None = None) -> DiceResult:
    """Solve the planner's problem. `fix_miu` (array with NaN where free) pins control rates (e.g. BAU or a carbon-price
    path); `fix_s` pins savings. The last 10 saving rates are fixed at the long-run optimum as in GAMS."""
    p = dict(DICE2016R2 if p is None else p)
    ex = exogenous(p)
    T = p["T"]
    fixed_miu = np.full(T, np.nan) if fix_miu is None else np.asarray(fix_miu, float).copy()
    fixed_miu[0] = p["miu0"]
    fixed_s = np.full(T, np.nan) if fix_s is None else np.asarray(fix_s, float).copy()
    fixed_s[T - 10:] = np.where(np.isnan(fixed_s[T - 10:]), ex.lrsav, fixed_s[T - 10:])
    free_miu, free_s = np.isnan(fixed_miu), np.isnan(fixed_s)
    fixed_miu = np.nan_to_num(fixed_miu)
    fixed_s = np.nan_to_num(fixed_s)
    pen = {"tmax": tmax, "weight": 1e4} if tmax is not None else None
    if x0 is None and p != DICE2016R2 and scenario != "default":
        ref = default_solution()
        x0 = (ref.paths["MIU"].to_numpy(), ref.paths["S"].to_numpy())
    if x0 is None:
        m0 = np.clip(np.linspace(0.05, 1.0, T), 0, 1)
        x0v = np.r_[m0[free_miu], np.full(int(free_s.sum()), 0.25)]
    else:
        x0v = np.r_[np.asarray(x0[0])[free_miu], np.asarray(x0[1])[free_s]]
    scale = 1e-3                                                    # welfare is O(1e3); scale for L-BFGS-B

    nm = int(free_miu.sum())
    im, is_ = np.where(free_miu)[0], np.where(free_s)[0]

    def f(x):                                                       # scalar leaves: cheaper than indexing one tensor
        leaves = [ag.param(v) for v in x]
        miu = [float(v) for v in fixed_miu]
        s = [float(v) for v in fixed_s]
        for j, i in enumerate(im):
            miu[i] = leaves[j]
        for j, i in enumerate(is_):
            s[i] = leaves[nm + j]
        W, _ = simulate(p, miu, s, ex, record=False, penalty=pen)
        out = -W * scale
        out.backward()
        return float(out.data), np.array([0.0 if l.grad is None else float(l.grad) for l in leaves])
    mu_up = mu_upper(p, neg_from) if mu_up is None else np.asarray(mu_up, float)
    bnds = _bounds(p, free_miu, free_s, mu_up)
    if len(x0v):
        x0v = np.clip(x0v, [b[0] for b in bnds], [b[1] for b in bnds])
        for w in ((1e2, 1e4, 1e6) if pen else (None,)):
            if pen:
                pen["weight"] = w
            r = minimize(f, x0v, jac=True, method="L-BFGS-B", bounds=bnds, options=dict(maxiter=maxiter, ftol=tol, gtol=1e-9, maxcor=30))
            x0v = r.x
        x = r.x
        info = {"converged": bool(r.success), "message": str(r.message), "iterations": int(r.nit)}
    else:
        x = x0v
        info = {"converged": True, "message": "no free controls", "iterations": 0}
    miu, s = _controls(p, ex, x, fixed_miu, fixed_s, free_miu, free_s, False)
    W, paths = simulate(p, miu, s, ex, penalty=None)
    info["max TATM"] = float(paths["TATM"].max())
    if tmax is not None:
        info["target"] = tmax
        info["target met"] = bool(paths["TATM"].max() <= tmax + 0.01)
    info["CCA within fossil limit"] = bool(paths["CCA"].max() <= p["fosslim"] + 1e-6)
    res = DiceResult(scenario, p, paths, float(W), None, info)
    if scc:
        res.scc = scc_shadow(p, miu, s, ex)
    return res


_DEFAULT: dict = {}


def default_solution() -> DiceResult:
    """The optimal DICE-2016R2 run (cached; used as the warm start for every other scenario)."""
    if "opt" not in _DEFAULT:
        _DEFAULT["opt"] = optimise(dict(DICE2016R2), "default")
    return _DEFAULT["opt"]


def scc_shadow(p: dict, miu, s, ex: Exog | None = None) -> pd.Series:
    """SCC(t) = −1000·(∂W/∂E(t)) / (∂W/∂C(t)) in 2010 $ per tCO₂ (GAMS definition)."""
    ex = ex or exogenous(p)
    T = p["T"]

    def wE(e):
        return simulate(p, list(miu), list(s), ex, e_pulse=e, record=False)[0]

    def wC(c):
        return simulate(p, list(miu), list(s), ex, c_pulse=c, record=False)[0]
    miu = [float(m) for m in miu]
    s = [float(x) for x in s]
    _, gE = ag.grad_of(lambda e: wE(e), np.zeros(T))
    _, gC = ag.grad_of(lambda c: wC(c), np.zeros(T))
    return pd.Series(-1000 * gE / gC, index=years(p), name="SCC")


def scc_pulse(paths: pd.DataFrame, p: dict, year: int = 2020, prtp: float | None = None, eta: float | None = None,
              last_year: int = 2300, ramsey: bool = True, pulse: float = 1.0) -> dict:
    """Marginal-damage SCC: add `pulse` GtCO₂/yr for one period (5 years) in `year` with μ and s held at their paths,
    take the change in consumption, discount it with the Ramsey factor (c₀/cₜ)^η/(1+ρ)^(t−t₀) (or at a constant rate
    ρ when ramsey=False), and divide by the pulse. Matches MimiDICE2016R2.compute_scc."""
    prtp = p["prstp"] if prtp is None else prtp
    eta = p["elasmu"] if eta is None else eta
    ex = exogenous(p)
    yr = years(p)
    i0 = int(np.where(yr == year)[0][0])
    e = np.zeros(p["T"])
    e[i0] = pulse
    miu, s = paths["MIU"].to_numpy(), paths["S"].to_numpy()
    _, base = simulate(p, miu, s, ex)
    _, mod = simulate(p, miu, s, ex, e_pulse=e)
    md = -(mod["C"].to_numpy() - base["C"].to_numpy()) * 1e12 / (pulse * 5 * 1e9)
    cpc = base["CPC"].to_numpy()
    keep = (yr >= year) & (yr <= last_year)
    df = (cpc[i0] / cpc) ** (eta if ramsey else 0.0) / (1 + prtp) ** (yr - year)
    scc = float(np.sum((df * md * 5)[keep]))
    return {"SCC": scc, "marginal damages": pd.Series(md, index=yr), "discount factors": pd.Series(df, index=yr)}


# ---------------------------------------------------------------------------------------------- scenarios
def cprice_base(p: dict) -> np.ndarray:
    """DICE baseline carbon-price ceiling: cprice0·(1+gcprice)^(5(t−1))."""
    t = np.arange(1, p["T"] + 1)
    return p["cprice0"] * (1 + p["gcprice"]) ** (p["tstep"] * (t - 1))


def bau_miu_upper(p: dict) -> np.ndarray:
    """Baseline (GAMS ifopt = 0): the carbon price may not exceed the base path, i.e. μ ≤ (cpricebase/pback(t))^(1/(θ₂−1))."""
    return np.minimum(miu_from_price(p, cprice_base(p)), mu_upper(p))


def miu_from_price(p: dict, price: np.ndarray) -> np.ndarray:
    """Control rate implied by a carbon price: CPRICE = pback(t)·μ^(θ₂−1) ⇒ μ = (P/pback(t))^(1/(θ₂−1))."""
    ex = exogenous(p)
    t = np.arange(1, p["T"] + 1)
    up = np.where(t >= 30, p["limmiu"], 1.0)
    return np.clip((np.maximum(np.asarray(price, float), 0) / ex.pbacktime) ** (1 / (p["expcost2"] - 1)), 0, up)


def price_path(p: dict, p0: float, growth: float, start: int = 2020) -> np.ndarray:
    yr = years(p)
    return np.where(yr >= start, p0 * (1 + growth) ** (yr - start), 0.0)


def run_scenario(key: str, p: dict | None = None, price0: float = 50.0, price_growth: float = 0.03,
                 warm: DiceResult | None = None, neg_from: int | None = None) -> DiceResult:
    p = dict(DICE2016R2 if p is None else p)
    x0 = None if warm is None else (warm.paths["MIU"].to_numpy(), warm.paths["S"].to_numpy())
    if key == "bau":
        return optimise(p, "bau", mu_up=bau_miu_upper(p), x0=x0)
    if key == "opt":
        if p == DICE2016R2 and neg_from is None:
            r = default_solution()
            return DiceResult("opt", p, r.paths, r.welfare, r.scc, dict(r.info))
        return optimise(p, "opt", x0=x0, neg_from=neg_from)
    if key in ("t2", "t15"):
        return optimise(p, key, tmax=2.0 if key == "t2" else 1.5, x0=x0, neg_from=neg_from)
    if key == "stern":
        q = dict(p, prstp=0.001, elasmu=1.0001)
        return optimise(q, "stern", x0=x0, neg_from=neg_from)
    if key == "tax":
        m = miu_from_price(p, price_path(p, price0, price_growth))
        m[0] = p["miu0"]
        return optimise(p, "tax", fix_miu=np.maximum(m, p["miu0"] * (years(p) < 2020)), x0=x0)
    raise KeyError(key)


def compare(results: dict, lang: str = "en", at=(2030, 2050, 2100)) -> pd.DataFrame:
    rows = []
    for k, r in results.items():
        d = r.paths.set_index("Year")
        row = {"Scenario": SCENARIOS.get(k, (k, k))[1 if lang == "ar" else 0], "Welfare": r.welfare,
               "SCC 2020 ($/tCO₂)": (r.scc.get(2020) if r.scc is not None else np.nan),
               "Peak temperature (°C)": d["TATM"].max(), "Year of peak": int(d["TATM"].idxmax())}
        for a in at:
            row[f"T {a} (°C)"] = d.loc[a, "TATM"]
            row[f"Emissions {a}"] = d.loc[a, "E"]
            row[f"Carbon price {a}"] = d.loc[a, "CPRICE"]
        disc = 1 / (1 + 0.03) ** (d.index - 2015)
        row["PV damages 2015–2300 @3% (tril. $)"] = float(np.sum((d["DAMAGES"] * disc * 5)[d.index <= 2300]))
        row["PV abatement 2015–2300 @3% (tril. $)"] = float(np.sum((d["ABATECOST"] * disc * 5)[d.index <= 2300]))
        rows.append(row)
    return pd.DataFrame(rows)


def sensitivity(base: dict | None = None, grid: dict | None = None, progress=None) -> pd.DataFrame:
    """One-at-a-time sensitivity of the optimal 2020 SCC, 2100 temperature and peak temperature."""
    base = dict(DICE2016R2 if base is None else base)
    grid = grid or {"t2xco2": [2.0, 3.1, 4.5], "a2": [0.00118, 0.00227, 0.00454], "prstp": [0.005, 0.015, 0.03],
                    "elasmu": [1.0001, 1.45, 2.0], "pback": [275.0, 550.0, 1100.0]}
    ref = optimise(base)
    rows = []
    n = sum(len(v) for v in grid.values())
    j = 0
    for k, vals in grid.items():
        for v in vals:
            j += 1
            if progress:
                progress(j / n, f"{k} = {v}")
            q = dict(base, **{k: v})
            r = ref if v == base[k] else optimise(q, x0=(ref.paths["MIU"].to_numpy(), ref.paths["S"].to_numpy()))
            d = r.paths.set_index("Year")
            rows.append({"Parameter": k, "Value": v, "SCC 2020": r.scc.get(2020), "T 2100": d.loc[2100, "TATM"],
                         "Peak T": d["TATM"].max(), "μ 2050": d.loc[2050, "MIU"], "Year μ ≥ 1": int(d.index[d["MIU"] >= 0.999][0]) if (d["MIU"] >= 0.999).any() else np.nan})
    return pd.DataFrame(rows)


def monte_carlo(n: int = 50, base: dict | None = None, seed: int = 1, progress=None) -> pd.DataFrame:
    """Uncertainty in climate sensitivity (log-normal, median 3.1, as in Nordhaus 2018), the damage coefficient (normal,
    sd 0.0013 truncated at 0) and TFP growth (normal, sd 0.0036). Each draw re-solves the optimal policy."""
    base = dict(DICE2016R2 if base is None else base)
    rng = np.random.default_rng(seed)
    ref = optimise(base)
    x0 = (ref.paths["MIU"].to_numpy(), ref.paths["S"].to_numpy())
    rows = []
    for j in range(n):
        if progress:
            progress((j + 1) / n, f"{j + 1}/{n}")
        q = dict(base, t2xco2=float(np.exp(rng.normal(np.log(3.1), 0.27))), a2=float(max(1e-5, rng.normal(0.00227, 0.0013))),
                 ga0=float(max(0.0, rng.normal(0.076, 0.0036))))
        r = optimise(q, x0=x0)
        d = r.paths.set_index("Year")
        rows.append({"ECS": q["t2xco2"], "a2": q["a2"], "ga0": q["ga0"], "SCC 2020": r.scc.get(2020), "T 2100": d.loc[2100, "TATM"],
                     "Peak T": d["TATM"].max(), "Damages 2100 (%)": 100 * d.loc[2100, "DAMFRAC"]})
    return pd.DataFrame(rows)
