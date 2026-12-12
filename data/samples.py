# ==========================================
# Aetheris Research - Demo datasets
# ------------------------------------------
# SYNTHETIC data generated with a fixed seed so visitors can try every
# wing instantly. Clearly labelled: it must never be cited as real data.
# ==========================================

import numpy as np
import pandas as pd


def climate_crop_demo(seed: int = 42) -> pd.DataFrame:
    """Synthetic governorate-year-crop panel: climate drivers and yields."""
    rng = np.random.default_rng(seed)
    governorates = ["Matrouh", "New Valley", "Red Sea", "North Sinai",
                    "South Sinai", "Giza (desert)", "Minya (desert)", "Aswan (desert)"]
    crops = {"Wheat": (2.7, 0.012), "Barley": (1.6, 0.008), "Maize": (3.3, 0.010), "Faba bean": (1.4, 0.006)}
    rows = []
    for g_i, g in enumerate(governorates):
        base_t = 21 + g_i * 0.6
        for year in range(2000, 2024):
            t = base_t + 0.035 * (year - 2000) + rng.normal(0, 0.45)
            rain = max(0.0, rng.gamma(2.0, 20 if g_i < 2 else 6))
            for crop, (y0, trend) in crops.items():
                heat_penalty = -0.07 * max(0.0, t - 24)
                yld = y0 * (1 + trend) ** (year - 2000) * (1 + heat_penalty) * (1 + 0.0009 * rain)
                yld *= np.exp(rng.normal(0, 0.08))
                area = rng.lognormal(mean=8.5 - g_i * 0.15, sigma=0.3)
                rows.append({"governorate": g, "year": year, "crop": crop,
                             "avg_temp_c": round(t, 2), "rainfall_mm": round(rain, 1),
                             "area_feddan": round(area), "yield_t_per_feddan": round(yld, 3),
                             "production_t": round(area * yld)})
    return pd.DataFrame(rows)


def farm_survey_demo(seed: int = 7, n: int = 320) -> pd.DataFrame:
    """Synthetic cross-section of farms for regression training: Cobb-Douglas technology with
    heteroskedastic errors, an irrigation factor, education and credit effects."""
    rng = np.random.default_rng(seed)
    regions = np.array(["Delta", "Middle Egypt", "Upper Egypt", "New Lands"])
    irrigation = np.array(["Canal", "Groundwater", "Drip"])
    region = rng.choice(regions, n, p=[0.35, 0.25, 0.25, 0.15])
    irr = rng.choice(irrigation, n, p=[0.55, 0.30, 0.15])
    land = np.round(rng.lognormal(1.3, 0.6, n), 2)                          # feddan
    labour = np.round(land * rng.lognormal(3.4, 0.35, n))                    # man-days
    fert = np.round(land * rng.lognormal(4.6, 0.30, n))                      # kg N
    educ = rng.integers(0, 17, n)
    exper = rng.integers(2, 45, n)
    credit = rng.choice(["No", "Yes"], n, p=[0.6, 0.4])
    irr_eff = pd.Series(irr).map({"Canal": 0.0, "Groundwater": 0.06, "Drip": 0.18}).to_numpy()
    reg_eff = pd.Series(region).map({"Delta": 0.10, "Middle Egypt": 0.03, "Upper Egypt": -0.05, "New Lands": -0.08}).to_numpy()
    lnq = (1.2 + 0.52 * np.log(land) + 0.23 * np.log(labour) + 0.19 * np.log(fert) + irr_eff + reg_eff
           + 0.012 * educ + 0.006 * exper - 0.0001 * exper ** 2 + 0.05 * (credit == "Yes")
           + rng.normal(0, 0.12 + 0.04 * np.log1p(land), n))
    output = np.round(np.exp(lnq), 2)                                         # tonnes
    price = np.round(rng.normal(9.5, 0.8, n), 2)                              # EGP '000 per tonne
    return pd.DataFrame({"farm_id": np.arange(1, n + 1), "region": region, "irrigation": irr,
                         "land_feddan": land, "labour_days": labour, "fertilizer_kg": fert,
                         "education_years": educ, "experience_years": exper, "credit_access": credit,
                         "output_tonnes": output, "farm_price": price,
                         "revenue_k_egp": np.round(output * price, 1)})


def household_survey_demo(seed: int = 15, n: int = 1500) -> pd.DataFrame:
    """Synthetic farm-household survey for limited-dependent-variable, count and survival models:
    technology adoption (binary), technology choice (multinomial), satisfaction (ordered), fertilizer
    spending with zeros (Tobit / hurdle), off-farm wage observed only for participants (Heckman),
    share of output sold (fractional), extension visits (count with excess zeros) and years until
    adoption with right-censoring (survival)."""
    rng = np.random.default_rng(seed)
    region = rng.choice(["Delta", "Middle Egypt", "Upper Egypt", "New Lands"], n, p=[0.35, 0.25, 0.25, 0.15])
    female_head = rng.binomial(1, 0.18, n)
    educ = np.clip(np.round(rng.normal(7, 4, n)), 0, 18)
    age = np.clip(np.round(rng.normal(46, 11, n)), 20, 80)
    farm_size = np.round(rng.lognormal(1.0, 0.7, n), 2)
    dist_market = np.round(rng.gamma(3, 4, n), 1)
    credit = rng.binomial(1, 1 / (1 + np.exp(-(-1 + 0.08 * educ + 0.3 * np.log(farm_size)))), n)
    hh_size = rng.integers(2, 12, n)
    n_children = np.clip(hh_size - 2 - rng.integers(0, 3, n), 0, None)
    reg_eff = pd.Series(region).map({"Delta": 0.3, "Middle Egypt": 0.1, "Upper Egypt": -0.2, "New Lands": 0.0}).to_numpy()
    # extension visits: zero-inflated negative binomial
    structural_zero = rng.random(n) < 1 / (1 + np.exp(-(0.2 + 0.06 * dist_market - 0.1 * educ)))
    mu = np.exp(0.2 + 0.05 * educ + 0.25 * np.log(farm_size) - 0.03 * dist_market + 0.4 * credit + reg_eff)
    visits = np.where(structural_zero, 0, rng.negative_binomial(2, 2 / (2 + mu)))
    # adoption (probit latent index)
    xb = -1.2 + 0.09 * educ + 0.35 * np.log(farm_size) + 0.5 * credit + 0.12 * np.minimum(visits, 8) \
        - 0.03 * dist_market - 0.3 * female_head + reg_eff
    adopt = (xb + rng.normal(size=n) > 0).astype(int)
    # technology choice (multinomial logit utilities)
    u_seed = 0.2 + 0.05 * educ + 0.3 * credit - 0.02 * dist_market + rng.gumbel(size=n)
    u_drip = -1.5 + 0.08 * educ + 0.6 * np.log(farm_size) + 0.7 * credit + 0.3 * (region == "New Lands") + rng.gumbel(size=n)
    u_trad = rng.gumbel(size=n)
    choice = np.array(["Traditional", "Improved seed", "Drip irrigation"])[np.argmax(np.c_[u_trad, u_seed, u_drip], axis=1)]
    # satisfaction with extension service (ordered logit, 1–5)
    s_star = 0.25 * np.minimum(visits, 8) + 0.05 * educ - 0.02 * dist_market + 0.4 * adopt + rng.logistic(size=n)
    satisfaction = np.digitize(s_star, [-0.5, 0.6, 1.6, 2.8]) + 1
    # fertilizer spending: Tobit, censored at zero
    f_star = -300 + 180 * np.log(farm_size) + 25 * educ + 220 * credit - 6 * dist_market + 350 * adopt + rng.normal(0, 260, n)
    fert_spend = np.round(np.maximum(0, f_star), 1)
    # off-farm work (selection) and wage (outcome); n_children is the exclusion restriction
    u, v = rng.multivariate_normal([0, 0], [[1, 0.5], [0.5, 1]], n).T
    works = (0.3 + 0.04 * educ - 0.02 * (age - 45) - 0.25 * n_children - 0.2 * np.log(farm_size) + 0.2 * female_head + v > 0)
    ln_wage = 2.0 + 0.07 * educ + 0.02 * (age - 20) - 0.0003 * (age - 20) ** 2 - 0.15 * female_head + 0.35 * u
    offfarm_wage = np.where(works, np.round(np.exp(ln_wage), 2), np.nan)
    # share of output sold (fractional)
    share = 1 / (1 + np.exp(-(-0.5 + 0.4 * np.log(farm_size) - 0.04 * dist_market + 0.3 * credit + 0.05 * educ
                              + rng.normal(0, 0.6, n))))
    share_sold = np.round(np.clip(np.where(rng.random(n) < 0.05, 0, share), 0, 1), 3)
    # years until adoption (Weibull PH), censored at 10 years of observation
    lam = np.exp(-3.3 + 0.08 * educ + 0.45 * credit + 0.25 * np.log(farm_size) - 0.02 * dist_market)
    t = (-np.log(rng.random(n)) / lam) ** (1 / 1.3)
    years = np.round(np.minimum(t, 10), 2)
    adopted_event = (t <= 10).astype(int)
    return pd.DataFrame({
        "hh_id": np.arange(1, n + 1), "region": region, "female_head": female_head, "education_years": educ,
        "age": age, "farm_size_feddan": farm_size, "distance_market_km": dist_market, "credit_access": credit,
        "household_size": hh_size, "n_children": n_children, "extension_visits": visits, "adopt_technology": adopt,
        "technology_choice": choice, "satisfaction_1to5": satisfaction, "fertilizer_spend_egp": fert_spend,
        "works_offfarm": works.astype(int), "offfarm_wage_egp_day": offfarm_wage, "share_sold": share_sold,
        "years_to_adoption": years, "adopted_by_end": adopted_event})


def labour_iv_demo(seed: int = 21, n: int = 1200) -> pd.DataFrame:
    """Synthetic wage data where education is endogenous (unobserved ability) and distance to college and
    parents' schooling are instruments — for IV / 2SLS / LIML / GMM training."""
    rng = np.random.default_rng(seed)
    ability = rng.normal(size=n)
    dist_college = np.round(rng.gamma(2, 15, n), 1)
    father_educ = np.clip(np.round(rng.normal(8, 3.5, n)), 0, 20)
    mother_educ = np.clip(np.round(0.5 * father_educ + rng.normal(4, 3, n)), 0, 20)
    female = rng.binomial(1, 0.45, n)
    urban = rng.binomial(1, 0.55, n)
    exper = np.clip(np.round(rng.normal(15, 8, n)), 0, 40)
    educ = np.clip(np.round(8 + 0.25 * father_educ + 0.15 * mother_educ - 0.04 * dist_college + 1.2 * ability
                            + 0.8 * urban + rng.normal(0, 1.5, n)), 4, 22)
    ln_wage = 1.0 + 0.075 * educ + 0.035 * exper - 0.0006 * exper ** 2 - 0.18 * female + 0.10 * urban \
        + 0.12 * ability + rng.normal(0, 0.35 + 0.01 * exper, n)
    return pd.DataFrame({"person_id": np.arange(1, n + 1), "wage_egp_hour": np.round(np.exp(ln_wage), 2),
                         "education_years": educ, "experience_years": exper, "female": female, "urban": urban,
                         "distance_college_km": dist_college, "father_education": father_educ,
                         "mother_education": mother_educ, "region": rng.choice(["North", "South", "East", "West"], n)})


def market_sem_demo(seed: int = 3, n: int = 60) -> pd.DataFrame:
    """Synthetic annual market for a crop: demand and supply determined simultaneously.
    Demand: Q = 120 − 2.0 P + 0.8 Income + u;  Supply: Q = 20 + 1.5 P + 0.4 Rainfall − 1.2 InputCost + v."""
    rng = np.random.default_rng(seed)
    year = np.arange(2026 - n, 2026)
    income = 50 + 0.8 * np.arange(n) + rng.normal(0, 4, n)
    rain = rng.normal(100, 20, n)
    cost = 20 + 0.2 * np.arange(n) + rng.normal(0, 3, n)
    u, v = rng.normal(0, 6, n), rng.normal(0, 5, n)
    P = (120 + 0.8 * income + u - 20 - 0.4 * rain + 1.2 * cost - v) / (2.0 + 1.5)
    Q = 20 + 1.5 * P + 0.4 * rain - 1.2 * cost + v
    return pd.DataFrame({"year": year, "quantity": np.round(Q, 2), "price": np.round(P, 3),
                         "income": np.round(income, 2), "rainfall": np.round(rain, 1), "input_cost": np.round(cost, 2)})


def macro_ts_demo(seed: int = 11) -> pd.DataFrame:
    """Synthetic monthly series (Jan 2000 – Dec 2025) for time-series training: a seasonal I(1) price index
    with drift, an ARIMA(1,1,1) commodity price, a stationary AR(2) unemployment rate, a seasonal
    stationary rainfall series and a long-memory (d ≈ 0.3) river-flow index."""
    rng = np.random.default_rng(seed)
    n = 312
    date = pd.date_range("2000-01-01", periods=n, freq="MS")
    month = date.month.to_numpy()
    seas = 0.012 * np.sin(2 * np.pi * month / 12) + 0.006 * np.cos(2 * np.pi * month / 12)
    lcpi = 4.6 + np.cumsum(0.006 + rng.normal(0, 0.008, n)) + seas
    e = rng.normal(0, 4, n + 1)
    dp = np.zeros(n)
    for t in range(1, n):
        dp[t] = 0.5 * dp[t - 1] + e[t] + 0.3 * e[t - 1]
    wheat = 3000 + np.cumsum(dp)
    u = np.zeros(n)
    for t in range(2, n):
        u[t] = 1.1 * u[t - 1] - 0.3 * u[t - 2] + rng.normal(0, 0.25)
    unemp = 9 + u
    rain = np.maximum(0, 20 + 15 * np.cos(2 * np.pi * (month - 1) / 12) + rng.normal(0, 5, n))
    d = 0.3
    w = np.empty(600)
    w[0] = 1.0
    for k in range(1, 600):
        w[k] = w[k - 1] * (k - 1 + d) / k
    eps = rng.normal(size=n + 600)
    flow = np.array([w @ eps[t:t + 600][::-1] for t in range(n)])
    return pd.DataFrame({"date": date, "cpi_index": np.round(np.exp(lcpi), 2), "wheat_price_egp_t": np.round(wheat, 1),
                         "unemployment_rate": np.round(unemp, 2), "rainfall_mm": np.round(rain, 1),
                         "nile_flow_index": np.round(100 + 5 * flow, 2)})


def quarterly_demo(seed: int = 5) -> pd.DataFrame:
    """Synthetic quarterly agricultural output (1990Q1–2025Q4) with seasonal unit roots — for the HEGY test."""
    rng = np.random.default_rng(seed)
    n = 144
    x = np.zeros(n + 4)
    for t in range(4, n + 4):
        x[t] = x[t - 4] + 0.5 + rng.normal(0, 1.0)
    return pd.DataFrame({"quarter": pd.date_range("1990-01-01", periods=n, freq="QS"),
                         "ag_output_index": np.round(100 + x[4:], 2)})


def macro_var_demo(seed: int = 21) -> pd.DataFrame:
    """Synthetic quarterly macro system (1990Q1–2025Q4) for VAR / VECM training: log GDP, consumption and investment
    share one stochastic trend (two cointegrating relations c − y and i − y), while inflation and the policy rate form a
    stationary block in which the rate reacts to inflation and feeds back into output growth."""
    rng = np.random.default_rng(seed)
    n = 144
    infl, rate = np.full(n, 8.0), np.full(n, 10.0)
    y, u1, u2 = np.zeros(n), np.zeros(n), np.zeros(n)
    y[0] = 6.0
    for t in range(1, n):
        infl[t] = 3.2 + 0.6 * infl[t - 1] + rng.normal(0, 1.2)
        rate[t] = 1.5 + 0.65 * rate[t - 1] + 0.30 * infl[t - 1] + rng.normal(0, 0.6)
        y[t] = y[t - 1] + 0.010 - 0.0012 * (rate[t - 1] - 10.0) + rng.normal(0, 0.008)
        u1[t] = 0.70 * u1[t - 1] + rng.normal(0, 0.010)
        u2[t] = 0.80 * u2[t - 1] + rng.normal(0, 0.030)
    c = y - 0.25 + u1
    inv = y - 1.60 + u2
    return pd.DataFrame({"quarter": pd.date_range("1990-01-01", periods=n, freq="QS"),
                         "gdp_bn": np.round(np.exp(y), 2), "consumption_bn": np.round(np.exp(c), 2),
                         "investment_bn": np.round(np.exp(inv), 2), "inflation_pct": np.round(infl, 2),
                         "policy_rate_pct": np.round(rate, 2)})


def price_transmission_demo(seed: int = 8) -> pd.DataFrame:
    """Synthetic monthly wheat price transmission (2005-01 – 2025-12): world price and exchange rate (with two
    devaluations) form the import-parity price; the domestic price adjusts to it with asymmetric pass-through
    (long-run 0.85 for increases, 0.60 for decreases) — for ARDL bounds testing and NARDL."""
    rng = np.random.default_rng(seed)
    n = 252
    date = pd.date_range("2005-01-01", periods=n, freq="MS")
    lw = 5.3 + np.cumsum(rng.normal(0, 0.03, n))
    le = np.log(5.6) + np.cumsum(rng.normal(0.002, 0.008, n))
    le[date >= "2016-11-01"] += np.log(2.0)
    le[date >= "2024-03-01"] += np.log(1.55)
    x = lw + le
    dx = np.r_[0.0, np.diff(x)]
    xp, xn = np.cumsum(np.maximum(dx, 0)), np.cumsum(np.minimum(dx, 0))
    rain = rng.normal(0, 1, n)
    d = np.zeros(n)
    c0 = 0.05 + x[0]
    d[0] = c0
    for t in range(1, n):
        ec = d[t - 1] - c0 - 0.85 * xp[t - 1] - 0.60 * xn[t - 1]
        dd_prev = d[t - 1] - d[t - 2] if t > 1 else 0.0
        d[t] = d[t - 1] - 0.15 * ec + 0.30 * max(dx[t], 0) + 0.10 * min(dx[t], 0) + 0.20 * dd_prev \
            - 0.004 * rain[t] + rng.normal(0, 0.018)
    return pd.DataFrame({"date": date, "world_wheat_usd_t": np.round(np.exp(lw), 2),
                         "exchange_rate_egp_usd": np.round(np.exp(le), 4), "import_parity_egp_t": np.round(np.exp(x), 1),
                         "domestic_wheat_egp_t": np.round(np.exp(d), 1), "rainfall_anomaly": np.round(rain, 3)})


def financial_returns_demo(seed: int = 4) -> pd.DataFrame:
    """Synthetic daily prices (2018–2025, business days) of an equity index, a bank stock and gold, generated from
    GJR-GARCH(1,1) margins with Student-t(6) shocks and DCC(1,1) correlations — for GARCH-family and multivariate
    GARCH training. Analyse the log returns (×100)."""
    rng = np.random.default_rng(seed)
    date = pd.bdate_range("2018-01-01", "2025-12-31")
    n = len(date)
    par = [(0.03, 0.04, 0.10, 0.88, 0.04), (0.05, 0.05, 0.12, 0.85, 0.03), (0.01, 0.04, 0.02, 0.93, 0.02)]
    Rbar = np.array([[1.0, 0.65, -0.10], [0.65, 1.0, -0.05], [-0.10, -0.05, 1.0]])
    a, b = 0.04, 0.93
    Q = Rbar.copy()
    h = np.array([w / (1 - al - g / 2 - be) for w, al, g, be, _ in par])
    r = np.zeros((n, 3))
    zprev = np.zeros(3)
    eprev = np.zeros(3)
    nu = 6.0
    for t in range(n):
        if t:
            Q = (1 - a - b) * Rbar + a * np.outer(zprev, zprev) + b * Q
            h = np.array([w + (al + g * (eprev[i] < 0)) * eprev[i] ** 2 + be * h[i]
                          for i, (w, al, g, be, _) in enumerate(par)])
        d = 1 / np.sqrt(np.diag(Q))
        R = Q * np.outer(d, d)
        t6 = rng.standard_t(nu, 3) * np.sqrt((nu - 2) / nu)
        z = np.linalg.cholesky(R) @ t6
        eprev = np.sqrt(h) * z
        zprev = z
        r[t] = np.array([p[4] for p in par]) + eprev
    prices = 100 * np.exp(np.cumsum(r / 100, axis=0))
    return pd.DataFrame({"date": date, "equity_index": np.round(prices[:, 0] * 120, 2),
                         "bank_stock_egp": np.round(prices[:, 1] * 0.6, 3), "gold_usd_oz": np.round(prices[:, 2] * 13.2, 2)})


def macro_panel_demo(seed: int = 15) -> pd.DataFrame:
    """Synthetic macro panel (20 countries, 1985–2024): I(1) income and energy use cointegrated with CO₂ emissions
    through a common long-run relation (0.30 income, 0.80 energy) and heterogeneous adjustment speeds — for panel
    unit roots, cointegration, PMG / MG and CCE. A common global factor induces cross-sectional dependence."""
    rng = np.random.default_rng(seed)
    N, T = 20, 40
    years = np.arange(1985, 1985 + T)
    f = np.cumsum(rng.normal(0, 0.02, T))                       # global factor
    rows = []
    for i in range(N):
        lam = rng.uniform(0.5, 1.5)
        a_i = rng.normal(8.5, 0.8)
        y = a_i + np.cumsum(rng.normal(0.018, 0.025, T)) + lam * f
        e = rng.normal(6.8, 0.3) + 0.6 * (y - a_i) + np.cumsum(rng.normal(0, 0.02, T)) + 0.5 * lam * f
        phi = rng.uniform(-0.55, -0.15)
        c = np.zeros(T)
        mu_i = rng.normal(-1.0, 0.3)
        c[0] = mu_i + 0.30 * y[0] + 0.80 * e[0]
        for t in range(1, T):
            ec = c[t - 1] - mu_i - 0.30 * y[t - 1] - 0.80 * e[t - 1]
            c[t] = c[t - 1] + phi * ec + rng.uniform(0.1, 0.5) * (y[t] - y[t - 1]) + rng.uniform(0.4, 0.9) * (e[t] - e[t - 1]) \
                + 0.3 * lam * (f[t] - f[t - 1]) + rng.normal(0, 0.02)
        trade = np.zeros(T)
        trade[0] = rng.normal(60, 15)
        for t in range(1, T):
            trade[t] = trade[0] * 0.3 + 0.7 * trade[t - 1] + rng.normal(0, 3)
        for t in range(T):
            rows.append({"country": f"Country {i + 1:02d}", "year": int(years[t]), "gdp_pc_usd": round(float(np.exp(y[t] - 0.5)), 1),
                         "energy_kgoe_pc": round(float(np.exp(e[t])), 1), "co2_t_pc": round(float(np.exp(c[t] - 6.0)), 3),
                         "trade_pct_gdp": round(float(trade[t]), 2)})
    return pd.DataFrame(rows)


def firm_panel_demo(seed: int = 3) -> pd.DataFrame:
    """Synthetic firm panel (400 firms, 2017–2024) for dynamic panel GMM: log sales follow
    y_it = 0.5 y_i,t−1 + 0.25 k_it + 0.35 l_it + α_i + λ_t + ε_it with capital predetermined, labour endogenous and the
    firm effect correlated with the regressors (so pooled OLS is biased up and within biased down)."""
    rng = np.random.default_rng(seed)
    N, T, burn = 400, 8, 20
    sectors = ["Food", "Textiles", "Chemicals", "Engineering"]
    lam = rng.normal(0, 0.05, T + burn)
    rows = []
    for i in range(N):
        a = rng.normal(0, 0.5)
        sec = sectors[i % 4]
        y = k = l = 0.0
        e_prev = 0.0
        for t in range(T + burn):
            e = rng.normal(0, 0.2)
            k = 0.7 * k + 0.2 * a + 0.3 * e_prev + rng.normal(0, 0.2)
            l = 0.6 * l + 0.2 * a + 0.4 * e + rng.normal(0, 0.2)
            y = 0.5 * y + 0.25 * k + 0.35 * l + a + lam[t] + e
            e_prev = e
            if t >= burn:
                rows.append({"firm_id": f"F{i + 1:03d}", "year": 2017 + t - burn, "sector": sec, "ln_sales": round(y + 3, 4),
                             "ln_capital": round(k + 2, 4), "ln_labour": round(l + 1.5, 4), "exporter": int(a > 0.3)})
    return pd.DataFrame(rows)


def monthly_forecast_demo(seed: int = 19) -> pd.DataFrame:
    """Synthetic monthly series (Jan 2008 – Dec 2025) for forecasting practice: electricity demand with trend,
    multiplicative seasonality and a temperature effect; tourist arrivals with logistic growth, seasonality and a
    2020–21 collapse; a food price index (I(1) with drift); temperature and the exchange rate as drivers for
    scenario forecasts."""
    rng = np.random.default_rng(seed)
    n = 216
    date = pd.date_range("2008-01-01", periods=n, freq="MS")
    m = date.month.to_numpy()
    t = np.arange(n)
    temp = 22 + 7 * np.sin(2 * np.pi * (m - 4) / 12) + 0.01 * t + rng.normal(0, 1.0, n)
    fx = 7 * np.exp(np.cumsum(0.008 + rng.normal(0, 0.02, n)))
    seas = 1 + 0.12 * np.sin(2 * np.pi * (m - 4) / 12) + 0.04 * np.cos(4 * np.pi * m / 12)
    u = np.zeros(n)
    for i in range(1, n):
        u[i] = 0.5 * u[i - 1] + rng.normal(0, 0.015)
    elec = (9000 + 25 * t) * seas * np.exp(u) + 60 * (temp - 22)
    cap = 1600
    trend = cap / (1 + np.exp(-(t - 90) / 30))
    shock = np.where((date >= "2020-03-01") & (date <= "2021-06-01"), 0.25, 1.0)
    tseas = 1 + 0.25 * np.cos(2 * np.pi * (m - 1) / 12)
    arrivals = trend * tseas * shock * np.exp(rng.normal(0, 0.04, n))
    food = 100 * np.exp(np.cumsum(0.007 + 0.25 * np.r_[0, np.diff(np.log(fx))] + rng.normal(0, 0.006, n)))
    return pd.DataFrame({"date": date, "electricity_gwh": np.round(elec, 1), "tourist_arrivals_k": np.round(arrivals, 1),
                         "food_price_index": np.round(food, 2), "temperature_c": np.round(temp, 2),
                         "exchange_rate": np.round(fx, 3)})


def nowcast_demo(seed: int = 23) -> pd.DataFrame:
    """Synthetic monthly indicators (Jan 2005 – Oct 2025) and quarterly GDP growth for nowcasting practice. All
    series load on one common AR(2) business-cycle factor. `gdp_growth_q` (quarter-on-quarter, %) is recorded in the
    last month of each quarter and is not yet published for 2025Q3–Q4; the indicators end with a ragged edge
    (the latest month is missing for exports and retail sales)."""
    rng = np.random.default_rng(seed)
    date = pd.date_range("2005-01-01", "2025-10-01", freq="MS")
    n = len(date)
    f = np.zeros(n)
    for i in range(2, n):
        f[i] = 1.2 * f[i - 1] - 0.4 * f[i - 2] + rng.normal(0, 0.6)
    f[(date >= "2008-10-01") & (date <= "2009-06-01")] -= 2.5
    f[(date >= "2020-03-01") & (date <= "2020-05-01")] -= 6
    ip = 0.25 + 0.9 * f + rng.normal(0, 0.8, n)
    pmi = 51 + 2.2 * f + rng.normal(0, 1.2, n)
    exp_ = 0.4 + 1.3 * f + rng.normal(0, 2.0, n)
    ret = 0.3 + 0.6 * f + rng.normal(0, 0.7, n)
    cons_conf = -5 + 3 * np.r_[f[1:], f[-1]] + rng.normal(0, 3, n)
    fq = pd.Series(f, index=date).resample("QS").mean()
    g = 0.9 + 0.55 * fq.to_numpy() + rng.normal(0, 0.25, len(fq))
    gdp = pd.Series(np.nan, index=date)
    for q, v in zip(fq.index, g):
        last = q + pd.DateOffset(months=2)
        if last in gdp.index and last < pd.Timestamp("2025-07-01"):
            gdp[last] = v
    df = pd.DataFrame({"date": date, "gdp_growth_q": np.round(gdp.to_numpy(), 3), "industrial_production_mom": np.round(ip, 3),
                       "pmi": np.round(pmi, 2), "exports_mom": np.round(exp_, 3), "retail_sales_mom": np.round(ret, 3),
                       "consumer_confidence": np.round(cons_conf, 2)})
    df.loc[df.index[-1], ["exports_mom", "retail_sales_mom"]] = np.nan
    return df


def realized_vol_demo(seed: int = 31) -> pd.DataFrame:
    """Synthetic daily returns (%) and realized variance (2014–2025, business days) generated by a HAR process for
    the log realized variance — for HAR-RV, GARCH and VaR forecasting practice."""
    rng = np.random.default_rng(seed)
    date = pd.bdate_range("2014-01-01", "2025-12-31")
    n = len(date)
    lrv = np.full(n, np.log(1.0))
    for t in range(22, n):
        w = lrv[t - 5:t].mean()
        mth = lrv[t - 22:t].mean()
        lrv[t] = 0.02 + 0.38 * lrv[t - 1] + 0.32 * w + 0.22 * mth + rng.normal(0, 0.35)
    rv = np.exp(lrv)
    r = 0.03 + np.sqrt(rv) * rng.standard_t(8, n) * np.sqrt(6 / 8)
    price = 1000 * np.exp(np.cumsum(r / 100))
    return pd.DataFrame({"date": date, "index_level": np.round(price, 2), "return_pct": np.round(r, 4),
                         "realized_variance": np.round(rv * np.exp(rng.normal(0, 0.15, n)), 5)})


def farm_efficiency_demo(seed: int = 41) -> pd.DataFrame:
    """Synthetic panel of 150 farms × 6 seasons (2019–2024) for production-function, stochastic-frontier, DEA,
    meta-frontier and Malmquist practice. Cobb-Douglas frontier with region-specific technologies; inefficiency
    u ~ N⁺(δ0 + δ1·education + δ2·extension + δ3·credit, σu²) (Battese-Coelli 1995); prices for cost and profit work."""
    rng = np.random.default_rng(seed)
    regions = {"Delta": (1.10, 0.45, 0.25, 0.20), "Middle Egypt": (0.95, 0.40, 0.30, 0.20), "New Lands": (0.70, 0.50, 0.20, 0.25)}
    rows = []
    fid = 0
    for reg, (a0, bl, bw, bf) in regions.items():
        for _ in range(50):
            fid += 1
            land0 = np.exp(rng.normal(1.3, 0.5))
            educ = int(rng.integers(0, 17))
            for yr in range(2019, 2025):
                land = land0 * np.exp(rng.normal(0, 0.05))
                labour = np.exp(np.log(land) * 0.8 + rng.normal(3.6, 0.3))
                fert = np.exp(np.log(land) + rng.normal(4.9, 0.35))
                ext = int(rng.poisson(2))
                credit = int(rng.random() < 0.45)
                mu = 0.55 - 0.035 * educ - 0.06 * ext - 0.15 * credit
                u = stats_truncnorm_draw(rng, mu, 0.25)
                v = rng.normal(0, 0.15)
                tech = 0.015 * (yr - 2019)
                lny = a0 + tech + bl * np.log(land) + bw * np.log(labour) + bf * np.log(fert) - 2.2 + v - u
                rows.append({"farm_id": f"F{fid:03d}", "region": reg, "year": yr, "output_tonnes": round(float(np.exp(lny)), 3),
                             "land_feddan": round(float(land), 3), "labour_days": round(float(labour), 1), "fertilizer_kg": round(float(fert), 1),
                             "education_years": educ, "extension_visits": ext, "credit_access": credit,
                             "price_output": round(float(4000 * np.exp(rng.normal(0.03 * (yr - 2019), 0.05))), 1),
                             "wage_day": round(float(150 * np.exp(rng.normal(0.08 * (yr - 2019), 0.06))), 1),
                             "fert_price_kg": round(float(12 * np.exp(rng.normal(0.1 * (yr - 2019), 0.08))), 2),
                             "land_rent": round(float(5000 * np.exp(rng.normal(0.05 * (yr - 2019), 0.05))), 1)})
    df = pd.DataFrame(rows)
    df["total_cost"] = (df.labour_days * df.wage_day + df.fertilizer_kg * df.fert_price_kg + df.land_feddan * df.land_rent).round(1)
    return df


def stats_truncnorm_draw(rng, mu, sigma):
    """One draw from N(mu, sigma²) truncated below at zero."""
    from scipy.stats import truncnorm
    a = (0 - mu) / sigma
    return float(truncnorm.rvs(a, np.inf, loc=mu, scale=sigma, random_state=rng))


def fertilizer_trial_demo(seed: int = 9) -> pd.DataFrame:
    """Synthetic nitrogen trial for yield-response practice: 4 sites × 7 N rates × 4 replicates; quadratic-plateau
    response (plateau ≈ 7 t/ha reached near 190 kg N/ha), wheat and urea-N prices for the economic optimum."""
    rng = np.random.default_rng(seed)
    rows = []
    for site, off in (("Site A", 0.0), ("Site B", -0.4), ("Site C", 0.3), ("Site D", -0.2)):
        for n in (0, 40, 80, 120, 160, 200, 240):
            for rep in range(1, 5):
                x0 = 190.0
                b1, b2 = 0.0425, -0.0425 / (2 * x0)
                y = 3.0 + off + (b1 * min(n, x0) + b2 * min(n, x0) ** 2) + rng.normal(0, 0.3)
                rows.append({"site": site, "replicate": rep, "n_kg_ha": n, "yield_t_ha": round(y, 3)})
    df = pd.DataFrame(rows)
    df["wheat_price_egp_t"] = 12000
    df["n_price_egp_kg"] = 35
    return df


def firm_cost_demo(seed: int = 12) -> pd.DataFrame:
    """Synthetic cross-section of 240 flour mills for cost-function practice: translog cost with known parameters
    (three inputs: labour, capital, energy), cost shares, two outputs (flour, bran) for economies of scope."""
    rng = np.random.default_rng(seed)
    n = 240
    lnq = rng.normal(9.0, 0.8, n)
    lw = np.column_stack([rng.normal(5.2, 0.25, n), rng.normal(3.0, 0.3, n), rng.normal(1.5, 0.35, n)])
    a = np.array([0.45, 0.35, 0.20])
    G = np.array([[0.10, -0.06, -0.04], [-0.06, 0.09, -0.03], [-0.04, -0.03, 0.07]])
    aq, aqq, gq = 0.75, 0.06, np.array([-0.02, 0.03, -0.01])
    lw_c = lw - lw.mean(0)
    lq_c = lnq - lnq.mean()
    lnC = (10.5 + lw_c @ a + 0.5 * np.einsum("ij,jk,ik->i", lw_c, G, lw_c) + aq * lq_c + 0.5 * aqq * lq_c ** 2 + lq_c * (lw_c @ gq)
           + lw.mean(0) @ a + rng.normal(0, 0.06, n))
    S = a + lw_c @ G + np.outer(lq_c, gq) + rng.normal(0, 0.015, (n, 3)) @ np.array([[1, -0.5, -0.5], [-0.5, 1, -0.5], [-0.5, -0.5, 1]]) * 0.8
    S = S / S.sum(1, keepdims=True)
    q = np.exp(lnq)
    share_bran = np.clip(rng.normal(0.22, 0.06, n), 0.02, 0.5)
    single = rng.random(n) < 0.25
    q2 = np.where(single, 0.0, q * share_bran)
    q1 = q - q2 * 0.5
    return pd.DataFrame({"mill_id": [f"M{i + 1:03d}" for i in range(n)], "output_t": np.round(q, 1), "flour_t": np.round(q1, 1),
                         "bran_t": np.round(q2, 1), "wage": np.round(np.exp(lw[:, 0]), 2), "capital_price": np.round(np.exp(lw[:, 1]), 3),
                         "energy_price": np.round(np.exp(lw[:, 2]), 3), "total_cost_k": np.round(np.exp(lnC) / 1000, 3),
                         "share_labour": np.round(S[:, 0], 4), "share_capital": np.round(S[:, 1], 4), "share_energy": np.round(S[:, 2], 4)})


def firm_tfp_demo(seed: int = 27) -> pd.DataFrame:
    """Synthetic panel of 300 firms × 10 years for productivity estimation (Olley-Pakes, Levinsohn-Petrin,
    Ackerberg-Caves-Frazer). Value added y = 1 + 0.6 l + 0.3 k + ω + ε with ω AR(1) (ρ = 0.7); labour responds to ω
    (so OLS is biased), materials and investment are monotone in ω. True β_l = 0.6, β_k = 0.3."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(300):
        k = rng.normal(4.0, 0.8)
        w = rng.normal(0, 0.3)
        for t in range(14):
            w = 0.7 * w + rng.normal(0, 0.25)
            lab = 1.0 + 0.6 * w + 0.35 * k + rng.normal(0, 0.25)
            mat = 0.5 + 1.2 * w + 0.4 * k
            inv = np.exp(0.2 + 0.9 * w + 0.15 * k)
            y = 1.0 + 0.6 * lab + 0.3 * k + w + rng.normal(0, 0.1)
            if t >= 4:
                rows.append({"firm_id": f"N{i + 1:03d}", "year": 2011 + t, "ln_value_added": round(y, 5), "ln_labour": round(lab, 5),
                             "ln_capital": round(k, 5), "ln_materials": round(mat, 5), "investment": round(inv, 5)})
            k = np.log((1 - rng.uniform(0.02, 0.25)) * np.exp(k) + inv)
    return pd.DataFrame(rows)


def household_budget_demo(seed: int = 33) -> pd.DataFrame:
    """Synthetic household budget survey (2,400 households, 4 regions × 6 survey rounds with price variation) for
    demand-system practice: food budget shares of five groups generated by a QUAIDS with homogeneity and symmetry,
    total food expenditure, group prices, household size and annual income."""
    rng = np.random.default_rng(seed)
    G = 5
    names = ["cereals", "meat_fish", "dairy_eggs", "fruit_veg", "other_food"]
    alpha = np.array([0.34, 0.22, 0.15, 0.17, 0.12])
    beta = np.array([-0.09, 0.06, 0.02, 0.0, 0.01])
    lam = np.array([0.012, -0.008, -0.002, 0.0, -0.002])
    gam = np.array([[0.08, -0.03, -0.02, -0.02, -0.01], [-0.03, 0.07, -0.015, -0.015, -0.01], [-0.02, -0.015, 0.05, -0.01, -0.005],
                    [-0.02, -0.015, -0.01, 0.06, -0.015], [-0.01, -0.01, -0.005, -0.015, 0.04]])
    a0 = 7.8
    base = np.array([1.6, 4.4, 3.3, 2.5, 3.0])
    rows = []
    cells = [(r, s) for r in range(4) for s in range(6)]
    lp_cell = {c: rng.normal(0, 0.18, G) + 0.04 * (c[1] - 2.5) for c in cells}
    for h in range(2400):
        c = cells[h % len(cells)]
        lp = lp_cell[c] + rng.normal(0, 0.03, G)
        hs = int(rng.integers(1, 9))
        lnx = rng.normal(8.2, 0.45) + 0.25 * np.log(hs)
        lna = a0 + alpha @ lp + 0.5 * lp @ gam @ lp
        lnb = beta @ lp
        z = lnx - lna
        w = alpha + gam @ lp + beta * z + lam / np.exp(lnb) * z ** 2 + rng.normal(0, 0.03, G) @ (np.eye(G) - 1 / G)
        w = np.clip(w, 0.005, None)
        w = w / w.sum()
        row = {"hh_id": h + 1, "region": ["Cairo", "Delta", "Upper Egypt", "Canal"][c[0]], "round": c[1] + 1, "household_size": hs,
               "food_expenditure": round(float(np.exp(lnx)), 1), "income": round(float(np.exp(lnx) / rng.uniform(0.35, 0.6)), 0)}
        for g, nm in enumerate(names):
            row[f"w_{nm}"] = round(float(w[g]), 5)
            row[f"p_{nm}"] = round(float(np.exp(lp[g] + base[g])), 3)
        rows.append(row)
    return pd.DataFrame(rows)


def supply_response_demo(seed: int = 17) -> pd.DataFrame:
    """Synthetic annual wheat sector (1980–2025) for supply-response practice: Nerlove partial adjustment of area to
    the expected real price (A = 3.0 + 0.35 P₋₁ − 0.15 Pc₋₁ + 0.6 A₋₁ + trend, in logs), yields with trend and rainfall, a
    competing crop (berseem clover), fertilizer price and the consumer demand side for cobweb analysis."""
    rng = np.random.default_rng(seed)
    yrs = np.arange(1980, 2026)
    n = len(yrs)
    lp = np.zeros(n)
    lpc = np.zeros(n)
    la = np.zeros(n)
    lp[0], lpc[0], la[0] = np.log(2.0), np.log(1.5), np.log(2600)
    rain = rng.normal(0, 1, n)
    for t in range(1, n):
        lp[t] = 0.6 * lp[t - 1] + 0.4 * np.log(2.0) + 0.03 + rng.normal(0, 0.08)
        lpc[t] = 0.7 * lpc[t - 1] + 0.3 * np.log(1.5) + 0.02 + rng.normal(0, 0.07)
        la[t] = 3.0 + 0.35 * lp[t - 1] - 0.15 * lpc[t - 1] + 0.6 * la[t - 1] + 0.002 * (yrs[t] - 1980) + rng.normal(0, 0.03)
    ly = np.log(2.1) + 0.012 * (yrs - 1980) + 0.03 * rain + rng.normal(0, 0.03, n)
    area = np.exp(la)
    yld = np.exp(ly)
    prod = area * yld
    return pd.DataFrame({"year": yrs, "wheat_area_kfed": np.round(area, 1), "wheat_yield_t_fed": np.round(yld, 3),
                         "wheat_production_kt": np.round(prod, 1), "real_wheat_price": np.round(np.exp(lp), 4),
                         "real_berseem_price": np.round(np.exp(lpc), 4), "real_fert_price": np.round(np.exp(rng.normal(0, 0.1, n) + 0.01 * (yrs - 1980)), 4),
                         "rainfall_index": np.round(rain, 3), "per_capita_income": np.round(np.exp(8 + 0.02 * (yrs - 1980) + rng.normal(0, 0.03, n)), 1),
                         "consumption_kt": np.round(prod * np.exp(0.45 + 0.02 * (yrs - 1980) + rng.normal(0, 0.04, n)), 1)})


# ----------------------------------------------------------------- v1.11 demos
def _knn_w(xy, k=6):
    d = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1))
    np.fill_diagonal(d, np.inf)
    W = np.zeros_like(d)
    idx = np.argsort(d, 1)[:, :k]
    for i in range(len(xy)):
        W[i, idx[i]] = 1
    return W / W.sum(1, keepdims=True)


def spatial_districts_demo(seed: int = 51) -> pd.DataFrame:
    """Synthetic cross-section of 150 districts (longitude / latitude in a Nile-valley-like strip) for spatial
    econometrics: agricultural land value follows a spatial Durbin process (ρ = 0.45 with 6-nearest-neighbour weights),
    with irrigation share, distance to market, soil quality and average temperature as regressors."""
    rng = np.random.default_rng(seed)
    n = 150
    lat = rng.uniform(22.0, 31.5, n)
    lon = 31.0 + 0.35 * (lat - 22) * 0.2 + rng.normal(0, 0.9, n)
    xy = np.column_stack([lon, lat])
    W = _knn_w(xy, 6)
    irrig = np.clip(0.3 + 0.05 * (lat - 22) + W @ rng.normal(0, 0.1, n) + rng.normal(0, 0.08, n), 0.02, 0.98)
    dist = np.abs(rng.normal(30, 15, n)) + 2
    soil = rng.normal(0, 1, n)
    temp = 30 - 0.7 * (lat - 22) + rng.normal(0, 0.6, n)
    X = np.column_stack([irrig, np.log(dist), soil, temp])
    beta = np.array([1.2, -0.25, 0.15, -0.04])
    theta = np.array([0.5, 0.0, 0.0, 0.0])
    e = rng.normal(0, 0.25, n)
    A = np.linalg.inv(np.eye(n) - 0.45 * W)
    y = A @ (4.0 + X @ beta + W @ X @ theta + e)
    return pd.DataFrame({"district": [f"D{i + 1:03d}" for i in range(n)], "longitude": np.round(lon, 4), "latitude": np.round(lat, 4),
                         "ln_land_value": np.round(y, 4), "irrigation_share": np.round(irrig, 4), "distance_market_km": np.round(dist, 2),
                         "soil_index": np.round(soil, 3), "avg_temp_c": np.round(temp, 2),
                         "poverty_rate": np.round(np.clip(0.45 - 0.25 * irrig + 0.002 * dist + W @ rng.normal(0, 0.05, n) + rng.normal(0, 0.03, n), 0.02, 0.9), 4)})


def spatial_panel_demo(seed: int = 52) -> pd.DataFrame:
    """Synthetic spatial panel: the 150 districts of spatial_districts_demo over 2017–2024, spatial-lag model with
    district fixed effects (ρ = 0.35)."""
    rng = np.random.default_rng(seed)
    base = spatial_districts_demo()
    xy = base[["longitude", "latitude"]].to_numpy()
    W = _knn_w(xy, 6)
    n = len(base)
    mu = rng.normal(0, 0.4, n)
    A = np.linalg.inv(np.eye(n) - 0.35 * W)
    rows = []
    for t, yr in enumerate(range(2017, 2025)):
        rain = rng.normal(0, 1, n) + 0.3 * rng.normal()
        fert = np.exp(rng.normal(5.5 + 0.03 * t, 0.2, n))
        y = A @ (1.0 + mu + 0.35 * np.log(fert) + 0.08 * rain + rng.normal(0, 0.12, n))
        for i in range(n):
            rows.append({"district": base.district[i], "year": yr, "longitude": xy[i, 0], "latitude": xy[i, 1], "ln_yield": round(y[i], 4),
                         "ln_fertilizer": round(float(np.log(fert[i])), 4), "rainfall_anomaly": round(rain[i], 3)})
    return pd.DataFrame(rows)


def rct_extension_demo(seed: int = 61) -> pd.DataFrame:
    """Synthetic randomised trial: 1,200 farmers, half randomly offered an extension programme stratified by region;
    true average effect on log yield 0.08 (larger for smallholders); baseline covariates and baseline yield."""
    rng = np.random.default_rng(seed)
    n = 1200
    region = rng.choice(["Delta", "Middle", "Upper"], n, p=[0.45, 0.3, 0.25])
    land = np.exp(rng.normal(1.0, 0.6, n))
    educ = rng.integers(0, 16, n)
    base = 1.2 + 0.1 * np.log(land) + 0.01 * educ + rng.normal(0, 0.25, n)
    treat = np.zeros(n, int)
    for r in np.unique(region):
        idx = np.where(region == r)[0]
        treat[rng.choice(idx, len(idx) // 2, replace=False)] = 1
    eff = 0.08 + 0.04 * (land < np.median(land))
    take = (rng.random(n) < 0.85) & (treat == 1)
    y = 0.3 + 0.75 * base + 0.02 * educ + eff * take + rng.normal(0, 0.18, n)
    return pd.DataFrame({"farmer_id": np.arange(1, n + 1), "region": region, "treatment_offered": treat, "participated": take.astype(int),
                         "land_feddan": np.round(land, 3), "education_years": educ, "baseline_ln_yield": np.round(base, 4), "ln_yield": np.round(y, 4)})


def staggered_did_demo(seed: int = 62) -> pd.DataFrame:
    """Synthetic panel of 300 villages × 2010–2024 with staggered adoption of an irrigation-modernisation programme
    (cohorts 2014, 2017, 2020, never treated); effects grow with exposure (0.03 per year, capped) and differ by cohort,
    so two-way fixed effects are biased while Callaway-Sant'Anna / Sun-Abraham recover the dynamic effects."""
    rng = np.random.default_rng(seed)
    cohorts = rng.choice([2014, 2017, 2020, 0], 300, p=[0.25, 0.25, 0.2, 0.3])
    rows = []
    for i, g in enumerate(cohorts):
        a = rng.normal(0, 0.3)
        x = rng.normal(0, 1)
        for yr in range(2010, 2025):
            e = yr - g if g else -99
            te = (0.05 + 0.03 * min(e, 5)) * (1 + 0.5 * (g == 2014)) if g and e >= 0 else 0.0
            y = 2 + a + 0.02 * (yr - 2010) + 0.01 * (yr - 2010) * x + te + rng.normal(0, 0.08)
            rows.append({"village": f"V{i + 1:03d}", "year": yr, "first_treated": int(g), "treated": int(g > 0 and yr >= g),
                         "ln_water_productivity": round(y, 4), "baseline_x": round(x, 3)})
    return pd.DataFrame(rows)


def rdd_scholarship_demo(seed: int = 63) -> pd.DataFrame:
    """Synthetic regression-discontinuity data: 3,000 students; scholarship if the entrance score ≥ 60 (sharp), and a
    fuzzy take-up (90% above, 15% below the cutoff); effect of the scholarship on first-year GPA 0.30."""
    rng = np.random.default_rng(seed)
    n = 3000
    score = np.clip(rng.normal(58, 12, n), 20, 99)
    elig = (score >= 60).astype(int)
    take = np.where(elig == 1, rng.random(n) < 0.9, rng.random(n) < 0.15).astype(int)
    gpa = 1.2 + 0.03 * score - 0.0001 * (score - 60) ** 2 + 0.30 * take + rng.normal(0, 0.35, n)
    return pd.DataFrame({"student_id": np.arange(1, n + 1), "entrance_score": np.round(score, 2), "eligible": elig, "scholarship": take,
                         "gpa": np.round(gpa, 3), "female": rng.integers(0, 2, n)})


def scm_regions_demo(seed: int = 64) -> pd.DataFrame:
    """Synthetic panel of 25 regions × 1995–2024 for synthetic control / synthetic DiD: region 'Sinai Coast' receives a
    tourism-investment policy in 2012; its outcome is a convex combination of three donors plus a policy effect that
    rises to about 12%."""
    rng = np.random.default_rng(seed)
    R, years = 25, np.arange(1995, 2025)
    f = np.cumsum(rng.normal(0.02, 0.03, (3, len(years))), 1)
    load = rng.dirichlet(np.ones(3), R)
    lev = rng.normal(9, 0.3, R)
    Y = lev[:, None] + load @ f + rng.normal(0, 0.015, (R, len(years)))
    w = np.zeros(R); w[[3, 7, 12]] = [0.5, 0.3, 0.2]
    Y[0] = w @ Y + rng.normal(0, 0.012, len(years))
    eff = np.where(years >= 2012, 0.12 * (1 - np.exp(-(years - 2011) / 3)), 0)
    Y[0] += eff
    names = ["Sinai Coast"] + [f"Region {i:02d}" for i in range(1, R)]
    rows = []
    for r in range(R):
        for t, yr in enumerate(years):
            rows.append({"region": names[r], "year": int(yr), "ln_gdp_pc": round(Y[r, t], 4),
                         "investment_share": round(0.2 + 0.05 * load[r, 0] + rng.normal(0, 0.01), 4),
                         "schooling_years": round(7 + 2 * load[r, 1] + 0.05 * t + rng.normal(0, 0.1), 3), "treated_unit": int(r == 0)})
    return pd.DataFrame(rows)


def credit_program_demo(seed: int = 65) -> pd.DataFrame:
    """Synthetic observational data (2,000 households) for matching / weighting: participation in a micro-credit
    programme depends on observables (selection on observables); true ATT on log income 0.12, ATE 0.10."""
    rng = np.random.default_rng(seed)
    n = 2000
    age = rng.normal(42, 11, n)
    educ = rng.integers(0, 17, n)
    land = np.exp(rng.normal(0.8, 0.7, n))
    female = rng.integers(0, 2, n)
    dist = np.abs(rng.normal(8, 5, n))
    z = -1.0 + 0.08 * educ - 0.05 * dist + 0.4 * female - 0.3 * np.log(land) + 0.01 * (age - 42)
    d = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    te = 0.08 + 0.04 * female + 0.002 * educ
    y = 8.5 + 0.03 * educ + 0.15 * np.log(land) + 0.005 * age - 0.01 * dist + te * d + rng.normal(0, 0.3, n)
    return pd.DataFrame({"hh_id": np.arange(1, n + 1), "participant": d, "ln_income": np.round(y, 4), "age": np.round(age, 1), "education_years": educ,
                         "land_feddan": np.round(land, 3), "female_head": female, "distance_branch_km": np.round(dist, 2)})


def crop_climate_panel_demo(seed: int = 71) -> pd.DataFrame:
    """Synthetic district-year panel (40 districts × 1995–2024) for climate–yield econometrics: growing degree days
    (8–29 °C), killing degree days (> 29 °C), season precipitation and days in temperature bins; log wheat yield responds
    positively to GDD and sharply negatively to KDD (Schlenker-Roberts style), with district effects and trends."""
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(40):
        clim = rng.normal(22, 2.5)
        a = rng.normal(0, 0.15)
        for t, yr in enumerate(range(1995, 2025)):
            tmean = clim + 0.04 * t + rng.normal(0, 0.8) + rng.normal(0, 4.5, 150)
            tmax = tmean + 6 + rng.normal(0, 1, 150)
            tmin = tmean - 6 + rng.normal(0, 1, 150)
            gdd = np.sum(np.clip(np.minimum(tmean, 29) - 8, 0, None))
            kdd = np.sum(np.clip(tmax - 29, 0, None))
            prec = max(rng.gamma(4, 40), 5)
            bins = np.histogram(tmax, bins=[-50, 10, 15, 20, 25, 30, 35, 100])[0]
            ly = 0.5 + a + 0.0004 * gdd - 0.0025 * kdd + 0.0015 * prec - 2.5e-6 * prec ** 2 + 0.008 * t + rng.normal(0, 0.05)
            rows.append({"district": f"G{d + 1:02d}", "year": yr, "ln_yield": round(ly, 4), "gdd": round(gdd, 1), "kdd": round(kdd, 1),
                         "precip_mm": round(prec, 1), "tmean_season": round(tmean.mean(), 2), "tmin_season": round(tmin.mean(), 2),
                         **{f"days_tmax_{lab}": int(b) for lab, b in zip(["lt10", "10_15", "15_20", "20_25", "25_30", "30_35", "gt35"], bins)}})
    return pd.DataFrame(rows)


def daily_weather_demo(seed: int = 72) -> pd.DataFrame:
    """Synthetic daily minimum / maximum temperature and rainfall for 5 stations over the 2020–2024 wheat seasons
    (Nov–Apr) — for degree-day calculations."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(5):
        for yr in range(2020, 2025):
            dates = pd.date_range(f"{yr - 1}-11-15", f"{yr}-04-15")
            doy = np.arange(len(dates))
            base = 16 + 8 * np.sin(np.pi * (doy - 70) / 150) + s * 0.8
            tmax = base + 7 + rng.normal(0, 2.5, len(dates))
            tmin = base - 6 + rng.normal(0, 2.0, len(dates))
            rain = np.where(rng.random(len(dates)) < 0.08, rng.gamma(2, 4, len(dates)), 0)
            for dte, a, b, r in zip(dates, tmin, tmax, rain):
                rows.append({"station": f"Station {s + 1}", "season": yr, "date": dte, "tmin": round(a, 2), "tmax": round(b, 2), "rain_mm": round(r, 2)})
    return pd.DataFrame(rows)


def ricardian_demo(seed: int = 73) -> pd.DataFrame:
    """Synthetic cross-section of 400 farms for the Ricardian approach: land value per feddan depends on seasonal
    climate normals (winter and summer temperature and precipitation, quadratic), soils and market access."""
    rng = np.random.default_rng(seed)
    n = 400
    tw = rng.normal(16, 2.5, n)
    ts = rng.normal(30, 2.5, n)
    pw = np.abs(rng.normal(40, 25, n))
    ps = np.abs(rng.normal(10, 8, n))
    soil = rng.normal(0, 1, n)
    dist = np.abs(rng.normal(25, 12, n))
    irr = (rng.random(n) < 0.6).astype(int)
    lv = (60 + 5 * tw - 0.18 * tw ** 2 + 9 * ts - 0.17 * ts ** 2 + 0.12 * pw - 0.0009 * pw ** 2 + 0.1 * ps + 6 * soil - 0.3 * dist + 25 * irr
          + rng.normal(0, 8, n))
    return pd.DataFrame({"farm_id": np.arange(1, n + 1), "land_value_k_egp": np.round(lv * 3, 2), "temp_winter": np.round(tw, 2), "temp_summer": np.round(ts, 2),
                         "precip_winter": np.round(pw, 1), "precip_summer": np.round(ps, 1), "soil_quality": np.round(soil, 3),
                         "distance_city_km": np.round(dist, 1), "irrigated": irr})


def country_emissions_demo(seed: int = 74) -> pd.DataFrame:
    """Synthetic country panel (50 countries × 1990–2023) for STIRPAT, EKC, Tapio decoupling, LMDI (Kaya identity) and
    climate–growth damage functions: population, GDP per capita, energy use, CO₂, temperature (Burke-Hsiang-Miguel
    style concave effect of temperature on growth, optimum ≈ 13 °C)."""
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(50):
        T0 = rng.uniform(5, 28)
        pop = np.exp(rng.normal(16.5, 1.2))
        gdp = np.exp(rng.normal(8.5, 1.0))
        ei = np.exp(rng.normal(-1.8, 0.3))
        ci = np.exp(rng.normal(-2.8, 0.2))
        a = rng.normal(0.015, 0.01)
        for yr in range(1990, 2024):
            temp = T0 + 0.025 * (yr - 1990) + rng.normal(0, 0.35)
            g = a + 0.0127 * temp - 0.0005 * temp ** 2 - (0.0127 * T0 - 0.0005 * T0 ** 2) + rng.normal(0, 0.02)
            if yr > 1990:
                gdp *= np.exp(g)
                pop *= np.exp(rng.normal(0.015, 0.003))
                ei *= np.exp(rng.normal(-0.004, 0.01))
                ci *= np.exp(rng.normal(-0.004 * (np.log(gdp) > 9.3), 0.01))
            # income-related structural change: energy intensity falls with (ln y − 8)², giving an inverted-U
            # (EKC) in CO2 per capita with a turning point near ln y = 9.25 (≈ 10,400 USD)
            energy = pop * gdp * ei * np.exp(-0.4 * (np.log(gdp) - 8.0) ** 2) / 1e7
            co2 = energy * ci
            rows.append({"country": f"C{c + 1:02d}", "year": yr, "population": round(pop), "gdp_pc_usd": round(gdp, 2), "energy_pj": round(energy, 3),
                         "co2_mt": round(co2, 4), "temperature_c": round(temp, 3), "gdp_growth": round(g if yr > 1990 else np.nan, 5) if yr > 1990 else np.nan})
    df = pd.DataFrame(rows)
    return df


def macro_dashboard_demo(seed: int = 112) -> pd.DataFrame:
    """Synthetic monthly macro indicators 2005-01 … 2024-12 for the decision-maker dashboard: inflation, exchange rate,
    reserves (months of imports), private-credit growth, unemployment, a food-price index, the current account and a
    binary currency-crisis indicator. Before each of the three crisis episodes reserves fall, credit booms and
    inflation accelerates — so the early-warning signals have something to find."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2005-01-01", "2024-12-01", freq="MS")
    n = len(dates)
    crisis = np.zeros(n, int)
    episodes = [(dates.get_loc(pd.Timestamp("2008-10-01")), 6), (dates.get_loc(pd.Timestamp("2016-11-01")), 8), (dates.get_loc(pd.Timestamp("2022-03-01")), 10)]
    pressure = np.zeros(n)
    for s0, L in episodes:
        crisis[s0:s0 + L] = 1
        ramp = np.clip((np.arange(n) - (s0 - 18)) / 18, 0, 1) * (np.arange(n) < s0 + L)
        decay = np.exp(-np.clip(np.arange(n) - (s0 + L), 0, None) / 6) * (np.arange(n) >= s0 + L)
        pressure += ramp + decay * (np.arange(n) >= s0 + L)
    e = lambda s: rng.normal(0, s, n)  # noqa: E731
    infl = 8 + 6 * pressure + np.cumsum(e(0.15)) * 0.3 + e(0.6)
    fx = 5.5 * np.exp(np.cumsum(0.002 + 0.03 * crisis + e(0.004)))
    lfx = np.log(fx)
    infl = infl + 30 * (lfx - np.r_[np.full(12, lfx[0]), lfx[:-12]])          # exchange-rate pass-through (y/y depreciation)
    reserves = np.clip(7 - 3.5 * pressure + np.cumsum(e(0.05)) * 0.2 + e(0.25), 1.2, None)
    credit = 12 + 9 * np.roll(pressure, -6) * (np.arange(n) < n - 6) - 6 * crisis + e(1.2)
    unemp = 10 + 2.5 * np.roll(crisis.astype(float), 4).cumsum() / np.arange(1, n + 1) * 20 + e(0.25)
    food = 100 * np.exp(np.cumsum(0.004 + 0.012 * pressure / 3 + e(0.01)))
    ca = -2 - 3 * pressure + e(0.5)
    df = pd.DataFrame({"date": dates, "year": dates.year, "inflation_pct": infl.round(2), "exchange_rate": fx.round(3), "reserves_months_imports": reserves.round(2),
                       "private_credit_growth_pct": credit.round(2), "unemployment_pct": unemp.round(2), "food_price_index": food.round(1),
                       "current_account_pct_gdp": ca.round(2), "crisis": crisis})
    return df


# ============================================================ v1.15 design of experiments (synthetic)
def _plot_noise(rng, sd):
    return float(rng.normal(0, sd))


def doe_crd_demo(seed: int = 151) -> pd.DataFrame:
    """CRD pot experiment: 5 biofertilizer treatments × 4 pots; plant dry weight (g)."""
    rng = np.random.default_rng(seed)
    eff = {"Control": 0.0, "Azotobacter": 3.1, "Azospirillum": 2.4, "Mycorrhiza": 4.6, "Mixture": 6.2}
    rows = [{"treatment": t, "pot": i + 1, "dry_weight_g": round(18 + e + _plot_noise(rng, 1.6), 2)} for t, e in eff.items() for i in range(4)]
    return pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)


def doe_rcbd_demo(seed: int = 152) -> pd.DataFrame:
    """RCBD field trial: 6 nitrogen rates (0–250 kg N/ha) × 4 blocks; wheat grain yield (t/ha), quadratic response."""
    rng = np.random.default_rng(seed)
    rows = []
    for b in range(1, 5):
        bo = rng.normal(0, 0.35)
        for n in (0, 50, 100, 150, 200, 250):
            y = 3.1 + 0.032 * n - 0.000085 * n ** 2 + bo + _plot_noise(rng, 0.28)
            rows.append({"block": b, "n_rate": n, "grain_yield_t_ha": round(y, 3)})
    return pd.DataFrame(rows)


def doe_latin_demo(seed: int = 153) -> pd.DataFrame:
    """5 × 5 Latin square: irrigation intervals in a field with gradients in both directions; maize yield (t/ha)."""
    rng = np.random.default_rng(seed)
    trts = ["I7", "I10", "I14", "I18", "I21"]
    eff = dict(zip(trts, [1.2, 1.0, 0.4, -0.5, -1.4]))
    k = 5
    sq = [[trts[(i + 2 * j) % k] for j in range(k)] for i in range(k)]
    rows = []
    for i in range(k):
        for j in range(k):
            t = sq[i][j]
            rows.append({"row": i + 1, "column": j + 1, "irrigation": t,
                         "yield_t_ha": round(8 + eff[t] + 0.3 * i - 0.2 * j + _plot_noise(rng, 0.35), 3)})
    return pd.DataFrame(rows)


def doe_factorial_demo(seed: int = 154) -> pd.DataFrame:
    """Factorial 3 varieties × 4 nitrogen rates in an RCBD with 3 blocks (variety × N interaction); faba bean seed yield."""
    rng = np.random.default_rng(seed)
    vs = {"Giza 716": 0.0, "Sakha 4": 0.25, "Nubaria 3": -0.15}
    rows = []
    for b in range(1, 4):
        bo = rng.normal(0, 0.12)
        for v, ve in vs.items():
            for n in (0, 15, 30, 45):
                resp = {"Giza 716": 0.012, "Sakha 4": 0.020, "Nubaria 3": 0.006}[v]
                y = 2.6 + ve + resp * n + bo + _plot_noise(rng, 0.11)
                rows.append({"block": b, "variety": v, "n_kg_fed": n, "seed_yield_t_fed": round(y, 3)})
    return pd.DataFrame(rows)


def doe_split_demo(seed: int = 155) -> pd.DataFrame:
    """Split plot in RCBD: irrigation regime (main plots, 3 levels) × wheat cultivar (sub-plots, 4) × 4 blocks."""
    rng = np.random.default_rng(seed)
    irr = {"100% ETc": 0.0, "80% ETc": -0.45, "60% ETc": -1.25}
    cul = {"Misr 1": 0.3, "Giza 171": 0.15, "Sakha 95": 0.0, "Shandaweel 1": -0.2}
    rows = []
    for b in range(1, 5):
        bo = rng.normal(0, 0.25)
        for i, ie in irr.items():
            ea = rng.normal(0, 0.22)                 # main-plot error
            for c, ce in cul.items():
                tol = {"Misr 1": 0.0, "Giza 171": 0.1, "Sakha 95": 0.25, "Shandaweel 1": 0.35}[c]
                y = 6.5 + ie + ce + (tol if ie < -1 else 0) + bo + ea + _plot_noise(rng, 0.15)
                rows.append({"block": b, "irrigation": i, "cultivar": c, "grain_yield_t_ha": round(y, 3)})
    return pd.DataFrame(rows)


def doe_strip_demo(seed: int = 156) -> pd.DataFrame:
    """Strip plot: 3 tillage systems (horizontal strips) × 4 sowing dates (vertical strips) × 3 blocks; sorghum yield."""
    rng = np.random.default_rng(seed)
    til = {"Conventional": 0.3, "Minimum": 0.1, "Zero": -0.2}
    sow = {"1 May": 0.4, "15 May": 0.2, "1 Jun": -0.1, "15 Jun": -0.6}
    rows = []
    for b in range(1, 4):
        bo = rng.normal(0, 0.2)
        ea = {t: rng.normal(0, 0.15) for t in til}
        eb = {s: rng.normal(0, 0.15) for s in sow}
        for t, te in til.items():
            for s, se in sow.items():
                y = 5.0 + te + se + bo + ea[t] + eb[s] + _plot_noise(rng, 0.12)
                rows.append({"block": b, "tillage": t, "sowing_date": s, "yield_t_ha": round(y, 3)})
    return pd.DataFrame(rows)


def doe_multienv_demo(seed: int = 157) -> pd.DataFrame:
    """RCBD repeated over 3 locations × 2 seasons: 6 barley genotypes × 3 blocks; genotype × environment interaction."""
    rng = np.random.default_rng(seed)
    gen = {"G1": 0.30, "G2": 0.10, "G3": 0.0, "G4": -0.10, "G5": 0.25, "G6": -0.30}
    envs = {("Siwa", "2023/24"): -0.6, ("Siwa", "2024/25"): -0.4, ("Matrouh", "2023/24"): 0.2, ("Matrouh", "2024/25"): 0.35,
            ("New Valley", "2023/24"): -0.2, ("New Valley", "2024/25"): 0.1}
    rows = []
    for (loc, season), ee in envs.items():
        gxe = {g: rng.normal(0, 0.15) for g in gen}
        for b in range(1, 4):
            bo = rng.normal(0, 0.12)
            for g, ge in gen.items():
                y = 3.2 + ee + ge + gxe[g] + bo + _plot_noise(rng, 0.18)
                rows.append({"location": loc, "season": season, "environment": f"{loc} {season}", "block": b, "genotype": g,
                             "grain_yield_t_ha": round(y, 3)})
    return pd.DataFrame(rows)


# ============================================================ v1.15.1 response surface, screening, stability, incomplete blocks
def rsm_extraction_demo(seed: int = 1511) -> pd.DataFrame:
    """Central composite design (rotatable, 3 factors, 6 centre points): extraction of phenolics from olive leaves.
    Temperature (°C), time (min) and ethanol concentration (%); yield (mg GAE/g) and purity (%)."""
    from analytics import rsm as _r
    rng = np.random.default_rng(seed)
    d = _r.ccd(3, center=6, alpha="rotatable", names=["temperature", "time", "ethanol"],
               lo_hi=[(50, 80), (30, 90), (40, 80)], randomize=False, seed=seed).book
    x1, x2, x3 = d["x1"].to_numpy(), d["x2"].to_numpy(), d["x3"].to_numpy()
    d["yield_mg_g"] = (38.5 + 4.1 * x1 + 2.3 * x2 + 3.4 * x3 - 3.2 * x1 ** 2 - 2.1 * x2 ** 2 - 2.8 * x3 ** 2
                       + 1.6 * x1 * x3 - 0.9 * x1 * x2 + rng.normal(0, 0.55, len(d))).round(2)
    d["purity_pct"] = (71 - 2.8 * x1 + 1.1 * x2 + 2.2 * x3 - 1.2 * x3 ** 2 + rng.normal(0, 0.8, len(d))).round(2)
    return d.drop(columns=["type"])


def screening_demo(seed: int = 1512) -> pd.DataFrame:
    """Unreplicated 2^(7-4) fractional factorial screening seven factors of a drip-irrigation trial; only three
    factors and one interaction are active."""
    from analytics import rsm as _r
    rng = np.random.default_rng(seed)
    names = ["irrigation", "nitrogen", "potassium", "mulch", "spacing", "variety", "biostimulant"]
    d = _r.frac_factorial(7, 4, names=names, lo_hi=[(60, 100), (100, 200), (0, 60), (0, 1), (20, 40), (0, 1), (0, 1)],
                          randomize=False, seed=seed).book
    x = {f"x{i + 1}": d[f"x{i + 1}"].to_numpy() for i in range(7)}
    d["yield_t_ha"] = (42 + 5.2 * x["x1"] + 3.8 * x["x2"] + 0.4 * x["x3"] - 0.3 * x["x4"] + 2.6 * x["x5"]
                       + 1.9 * x["x1"] * x["x2"] + rng.normal(0, 0.45, len(d))).round(2)
    return d.drop(columns=["type"])


def taguchi_demo(seed: int = 1513) -> pd.DataFrame:
    """Taguchi L9 (four factors at three levels) for a seed-priming protocol, each run measured three times."""
    from analytics import rsm as _r
    rng = np.random.default_rng(seed)
    d = _r.taguchi_array("L9 (3^4)", names=["priming_agent", "concentration", "duration", "temperature"]).book
    base = {1: 0.0, 2: 3.5, 3: 2.0}
    eff = (d["priming_agent"].map(base) + d["concentration"].map({1: 0.0, 2: 2.2, 3: 3.9})
           + d["duration"].map({1: 1.0, 2: 2.4, 3: 0.6}) + d["temperature"].map({1: 0.5, 2: 1.8, 3: 0.0}))
    for i in range(1, 4):
        d[f"germination_{i}"] = (78 + eff + rng.normal(0, 1.4, len(d))).round(1).clip(0, 100)
    return d


def stability_demo(seed: int = 1514) -> pd.DataFrame:
    """Twelve wheat genotypes in eight environments (four sites × two seasons), RCBD with three blocks:
    a wide-adaptation genotype, two responsive ones, one suited to poor sites and one unstable."""
    rng = np.random.default_rng(seed)
    sites = {"Siwa": -1.3, "Matrouh": -0.4, "New Valley": 0.3, "Nubaria": 1.4}
    seasons = {"2023/24": -0.15, "2024/25": 0.15}
    # (mean effect, slope b on the environmental index, sd of the deviation from that regression)
    gen = {"Misr 1": (0.55, 1.00, 0.03), "Misr 3": (0.35, 1.05, 0.04), "Giza 171": (0.30, 1.35, 0.04),
           "Sakha 95": (0.10, 1.30, 0.03), "Sakha 96": (0.00, 0.95, 0.03), "Shandaweel 1": (-0.10, 0.70, 0.04),
           "Gemmeiza 11": (0.20, 1.00, 0.55), "Gemmeiza 12": (-0.05, 0.60, 0.03), "Sids 12": (0.15, 1.10, 0.04),
           "Sids 14": (-0.25, 0.85, 0.03), "Line 7": (0.40, 1.00, 0.03), "Line 9": (-0.45, 0.65, 0.50)}
    rows = []
    for site, se in sites.items():
        for season, ss in seasons.items():
            idx = se + ss
            for g, (mu, b, sd) in gen.items():
                dev = rng.normal(0, sd)          # deviation from the genotype's own regression line
                for blk in range(1, 4):
                    y = 6.3 + mu + b * idx + dev + rng.normal(0, 0.30)
                    rows.append({"site": site, "season": season, "environment": f"{site} {season}", "block": blk,
                                 "genotype": g, "grain_yield_t_ha": round(y, 3)})
    return pd.DataFrame(rows)


def alpha_trial_demo(seed: int = 1515) -> pd.DataFrame:
    """α-design variety trial: 24 barley lines in blocks of four, three replicates, with a field gradient."""
    from analytics import ibd as _i
    rng = np.random.default_rng(seed)
    lines = [f"BL-{i + 1:02d}" for i in range(24)]
    d = _i.design_alpha(lines, 4, 3, seed=seed)["book"]
    eff = dict(zip(lines, np.round(np.linspace(-0.9, 1.1, 24) + rng.normal(0, 0.12, 24), 3)))
    blk = {b: rng.normal(0, 0.45) for b in d["block"].unique()}
    d["grain_yield_t_ha"] = (4.6 + d["treatment"].map(eff) + d["block"].map(blk) + rng.normal(0, 0.22, len(d))).round(3)
    return d.rename(columns={"treatment": "line"})


def augmented_nursery_demo(seed: int = 1516) -> pd.DataFrame:
    """Augmented design: 3 check cultivars in every block plus 30 unreplicated new lines over 5 blocks."""
    from analytics import ibd as _i
    rng = np.random.default_rng(seed)
    checks = ["Giza 168", "Misr 2", "Sakha 95"]
    new = [f"NL-{i + 1:02d}" for i in range(30)]
    d = _i.design_augmented(checks, new, blocks=5, seed=seed)["book"]
    eff = {**{c: v for c, v in zip(checks, [0.35, 0.10, -0.10])},
           **dict(zip(new, np.round(rng.normal(0.05, 0.55, 30), 3)))}
    blk = {b: rng.normal(0, 0.6) for b in d["block"].unique()}
    d["grain_yield_t_ha"] = (5.2 + d["treatment"].map(eff) + d["block"].map(blk) + rng.normal(0, 0.25, len(d))).round(3)
    return d.rename(columns={"treatment": "entry"})


# ==========================================================================  v1.16 psychometrics
def attitude_scale_demo(seed: int = 1601, n: int = 240) -> pd.DataFrame:
    """A 30-item, five-point attitude scale with three dimensions, two reverse-worded items, one weak item per
    dimension, a concurrent criterion, a predictive criterion, a later re-test of the total score, and background
    variables for separate norms.

    Dimensions: ATT (attitude towards the subject, 10 items), SELF (self-efficacy, 10), ANX (anxiety, 10). The
    dimensions share a general factor, so they correlate moderately: reliability is good (alpha about 0.89 per
    dimension), discriminant validity holds comfortably (HTMT about 0.45) and the average variance extracted sits
    on the 0.50 borderline, which is where a real questionnaire usually lands.
    """
    rng = np.random.default_rng(seed)
    load = {"ATT": [.90, .87, .84, .81, .78, .75, .72, .69, .66, .25],      # the last item is deliberately weak
            "SELF": [.90, .87, .84, .81, .78, .75, .72, .69, .66, .25],
            "ANX": [.90, .87, .84, .81, .78, .75, .72, .69, .66, .25]}
    g = rng.normal(size=n)                                                  # a general attitude factor
    specific = {k: rng.normal(size=n) for k in load}
    data, true = {}, {}
    for dim, ls in load.items():
        f = 0.68 * g + np.sqrt(max(1 - 0.68 ** 2, 0)) * specific[dim]
        true[dim] = f
        for j, l in enumerate(ls, start=1):
            z = l * f + np.sqrt(max(1 - l ** 2, 1e-6)) * rng.normal(size=n)
            data[f"{dim}{j}"] = np.clip(np.round(3 + 1.05 * z), 1, 5).astype(int)
    d = pd.DataFrame(data)
    for c in ("ATT9", "ANX8"):                                              # two reverse-worded items
        d[c] = 6 - d[c]
    total = d.drop(columns=["ATT9", "ANX8"]).sum(axis=1) + (6 - d["ATT9"]) + (6 - d["ANX8"])
    d["achievement"] = np.clip(np.round(0.45 * (total - total.mean()) / total.std(ddof=1) * 12 + 68
                                        + rng.normal(0, 7, n)), 0, 100).astype(int)   # concurrent criterion
    d["gpa_next_term"] = np.round(np.clip(2.1 + 0.42 * (total - total.mean()) / total.std(ddof=1)
                                          + rng.normal(0, 0.45, n), 0, 4), 2)         # predictive criterion
    d["retest_total"] = np.round(total + rng.normal(0, 4.2, n)).astype(int)
    d["sex"] = rng.choice(["female", "male"], n)
    d["grade"] = rng.choice(["grade 10", "grade 11", "grade 12"], n)
    return d


def achievement_test_demo(seed: int = 1602, n: int = 300) -> pd.DataFrame:
    """A 30-item achievement test scored 0/1, generated from a two-parameter logistic model with a spread of
    difficulties, one item of near-zero discrimination and one mis-keyed (negatively discriminating) item."""
    rng = np.random.default_rng(seed)
    k = 30
    theta = rng.normal(size=n)
    b = np.linspace(-2.0, 2.0, k)
    a = np.clip(rng.normal(1.15, 0.28, k), 0.35, 2.2)
    P = 1 / (1 + np.exp(-a * (theta[:, None] - b)))
    X = (rng.random((n, k)) < P).astype(int)
    X[:, 14] = (rng.random(n) < 0.55).astype(int)                           # an item unrelated to ability
    X[:, 22] = 1 - X[:, 22]                                                 # a mis-keyed item
    d = pd.DataFrame(X, columns=[f"I{j:02d}" for j in range(1, k + 1)])
    d["theta_true"] = np.round(theta, 3)
    d["sex"] = rng.choice(["female", "male"], n)
    d["school"] = rng.choice(["Al-Nahda", "Al-Salam", "Al-Orouba"], n)
    return d


def mcq_responses_demo(seed: int = 1603, n: int = 220) -> pd.DataFrame:
    """Raw multiple-choice answers (A–D) for 20 items: the keys are A for the odd items and C for the even ones,
    with one dead distractor and one distractor that attracts the stronger examinees."""
    rng = np.random.default_rng(seed)
    k = 20
    theta = rng.normal(size=n)
    b = np.linspace(-1.6, 1.6, k)
    keys = {f"Q{j:02d}": ("A" if j % 2 else "C") for j in range(1, k + 1)}
    cols = {}
    for j in range(1, k + 1):
        name = f"Q{j:02d}"
        p = 0.22 + 0.78 / (1 + np.exp(-1.3 * (theta - b[j - 1])))
        right = rng.random(n) < p
        wrong_pool = [o for o in "ABCD" if o != keys[name]]
        if j == 5:                                                          # one distractor nobody chooses
            w = rng.choice(wrong_pool[:2], n)
        elif j == 12:                                                       # a distractor that tempts the strong
            tempt = (theta > 0.6) & ~right
            w = np.where(tempt, wrong_pool[0], rng.choice(wrong_pool, n))
        else:
            w = rng.choice(wrong_pool, n)
        cols[name] = np.where(right, keys[name], w)
    d = pd.DataFrame(cols)
    d["candidate"] = [f"C{i + 1:03d}" for i in range(n)]
    return d


def raters_demo(seed: int = 1604, n_items: int = 40, n_judges: int = 8) -> pd.DataFrame:
    """Eight judges rating 40 items on a four-point relevance scale: six judges agree closely, one is systematically
    lenient and one rates almost at random, so the agreement coefficients have something to find."""
    rng = np.random.default_rng(seed)
    severity = np.clip(rng.normal(3.1, 0.75, n_items), 1, 4)
    out = {}
    for j in range(1, n_judges + 1):
        if j == n_judges - 1:                                               # the lenient judge
            v = np.clip(np.round(severity + 0.8 + rng.normal(0, 0.4, n_items)), 1, 4)
        elif j == n_judges:                                                 # the erratic judge
            v = rng.integers(1, 5, n_items)
        else:
            v = np.clip(np.round(severity + rng.normal(0, 0.45, n_items)), 1, 4)
        out[f"judge_{j}"] = v.astype(int)
    d = pd.DataFrame(out)
    d.insert(0, "item", [f"Item {i + 1:02d}" for i in range(n_items)])
    return d


def content_validity_demo(seed: int = 1605, n_items: int = 25, n_judges: int = 9) -> pd.DataFrame:
    """A content-validity panel: nine experts rate 25 draft items for relevance on a four-point scale (1 = not
    relevant … 4 = highly relevant). Five items are deliberately weak, so they fall below the critical CVR."""
    rng = np.random.default_rng(seed)
    quality = np.r_[np.full(n_items - 5, 3.55), np.full(5, 2.15)]
    rows = []
    for i in range(n_items):
        rows.append(np.clip(np.round(rng.normal(quality[i], 0.55, n_judges)), 1, 4).astype(int))
    d = pd.DataFrame(rows, columns=[f"expert_{j + 1}" for j in range(n_judges)])
    d.insert(0, "item", [f"Item {i + 1:02d}" for i in range(n_items)])
    d.insert(1, "dimension", np.repeat(["knowledge", "skills", "attitudes"], [9, 8, 8])[:n_items])
    return d


# ==========================================================================  v1.16.1 factor, cluster, process
def factor_structure_demo(seed: int = 1611, n: int = 320) -> pd.DataFrame:
    """An 18-item questionnaire with three correlated factors of six items each, one item that loads on two
    factors and one that loads on none, plus a pair of items whose wording overlaps so that their residuals
    correlate — the case a modification index is meant to find.

    Built so the number of factors is unambiguous (parallel analysis, the scree plot and the minimum average
    partial all point to three) while the solution still has something to discuss.
    """
    rng = np.random.default_rng(seed)
    g = rng.normal(size=n)
    dims = ["TEACH", "CONT", "ASSESS"]                                      # teaching, content, assessment
    f = {dim: 0.62 * g + np.sqrt(1 - 0.62 ** 2) * rng.normal(size=n) for dim in dims}
    load = [.84, .80, .76, .72, .68, .64]
    data = {}
    for dim in dims:
        for j, l in enumerate(load, start=1):
            e = rng.normal(size=n)
            data[f"{dim}{j}"] = l * f[dim] + np.sqrt(max(1 - l ** 2, 1e-6)) * e
    shared = rng.normal(size=n)                                             # a residual the two items share
    data["TEACH5"] = data["TEACH5"] + 0.45 * shared
    data["TEACH6"] = data["TEACH6"] + 0.45 * shared
    data["CONT6"] = 0.45 * f["CONT"] + 0.42 * f["ASSESS"] + 0.70 * rng.normal(size=n)   # cross-loading
    data["ASSESS6"] = 0.12 * f["ASSESS"] + 0.99 * rng.normal(size=n)                    # loads on nothing
    d = pd.DataFrame({k: np.clip(np.round(3 + 1.05 * (v / np.std(v))), 1, 5).astype(int)
                      for k, v in data.items()})
    tot = d.sum(axis=1)
    d["satisfaction"] = np.clip(np.round(0.5 * (tot - tot.mean()) / tot.std(ddof=1) * 1.2 + 4
                                         + rng.normal(0, 0.7, n)), 1, 7).astype(int)
    d["faculty"] = rng.choice(["science", "arts", "engineering"], n)
    d["year"] = rng.choice([1, 2, 3, 4], n)
    return d


def segmentation_demo(seed: int = 1612, n: int = 260) -> pd.DataFrame:
    """Farm-household segmentation: four groups that differ on size, inputs, yield, mechanisation and
    off-farm income, with a known label to check the recovered clusters against, and a handful of cases that
    sit between groups so that some silhouettes come out small.

    Groups: smallholder, intensive, mechanised-extensive, and part-time.
    """
    rng = np.random.default_rng(seed)
    profile = {
        "smallholder":          dict(area=1.3, fertilizer=110, yield_=2.4, machinery=0.6, offfarm=22, age=56),
        "intensive":            dict(area=3.4, fertilizer=360, yield_=6.8, machinery=2.9, offfarm=10, age=43),
        "mechanised-extensive": dict(area=21.0, fertilizer=185, yield_=4.2, machinery=7.0, offfarm=8, age=47),
        "part-time":            dict(area=1.9, fertilizer=90, yield_=2.7, machinery=1.0, offfarm=78, age=37),
    }
    share = [0.34, 0.26, 0.17, 0.23]
    groups = rng.choice(list(profile), n, p=share)
    rows = []
    for g in groups:
        p = profile[g]
        rows.append({"farm_area_ha": max(rng.normal(p["area"], p["area"] * 0.22), 0.2),
                     "fertilizer_kg_ha": max(rng.normal(p["fertilizer"], 32), 10),
                     "yield_t_ha": max(rng.normal(p["yield_"], 0.52), 0.3),
                     "machinery_index": max(rng.normal(p["machinery"], 0.52), 0.0),
                     "offfarm_income_pct": float(np.clip(rng.normal(p["offfarm"], 9), 0, 100)),
                     "operator_age": float(np.clip(rng.normal(p["age"], 8), 20, 80)),
                     "segment": g})
    d = pd.DataFrame(rows)
    blur = rng.choice(len(d), max(int(0.06 * len(d)), 4), replace=False)     # cases between two groups
    num = [c for c in d.columns if c != "segment"]
    d.loc[blur, num] = (d.loc[blur, num].to_numpy() * 0.5 + d[num].mean().to_numpy() * 0.5)
    d[num] = d[num].round(3)
    d["governorate"] = rng.choice(["Beheira", "Minya", "Sharqia", "New Valley"], len(d))
    return d


def process_demo(seed: int = 1613, n: int = 280) -> pd.DataFrame:
    """Data for a conditional process model: training raises self-efficacy and knowledge, which in turn raise
    adoption, and the effect of training on adoption is stronger where extension contact is higher.

    X = training hours, M1 = self-efficacy, M2 = knowledge, W = extension contact, Y = adoption score,
    with education and farm size as covariates. The true indirect effects are both positive and the
    interaction is real, so the whole PROCESS family has something to find.
    """
    rng = np.random.default_rng(seed)
    edu = rng.normal(0, 1, n)
    size = rng.normal(0, 1, n)
    x = 0.30 * edu + rng.normal(0, 1, n)                                    # training hours (standardised)
    w = 0.20 * edu + rng.normal(0, 1, n)                                    # extension contact
    m1 = 0.55 * x + 0.18 * edu + rng.normal(0, 0.80, n)                     # self-efficacy
    m2 = 0.42 * x + 0.22 * m1 + 0.10 * size + rng.normal(0, 0.85, n)        # knowledge
    y = (0.22 * x + 0.46 * m1 + 0.28 * m2 + 0.34 * x * w + 0.15 * edu + 0.12 * size
         + rng.normal(0, 0.85, n))
    d = pd.DataFrame({
        "training_hours": np.round(18 + 6 * x, 2),
        "self_efficacy": np.round(3.5 + 0.7 * m1, 3),
        "knowledge_score": np.round(60 + 12 * m2, 2),
        "extension_contact": np.round(4 + 1.5 * w, 3),
        "adoption_score": np.round(50 + 10 * y, 2),
        "education_years": np.round(np.clip(11 + 3 * edu, 0, 22), 1),
        "farm_area_ha": np.round(np.clip(3 + 1.2 * size, 0.2, None), 2),
    })
    d["sex"] = rng.choice(["female", "male"], n)
    return d


# ==========================================================================  v1.17 SEM, PLS-SEM, MANOVA
def sem_adoption_demo(seed: int = 1701, n: int = 420) -> pd.DataFrame:
    """A latent mediation model with three constructs of four indicators each: extension support raises
    self-efficacy, self-efficacy raises knowledge, and both raise the adoption of a new practice.

    Built so that the full model fits well, both indirect effects are real, and one pair of indicators shares
    wording (their residuals correlate) — the misspecification a modification index should find. Observed
    copies of the three constructs are included as well, so the same data serve a path analysis.
    """
    rng = np.random.default_rng(seed)
    support = rng.normal(size=n)                                            # exogenous latent
    efficacy = 0.55 * support + np.sqrt(1 - 0.55 ** 2) * rng.normal(size=n)
    knowledge = 0.30 * support + 0.45 * efficacy + 0.78 * rng.normal(size=n)
    adoption = 0.18 * support + 0.34 * efficacy + 0.40 * knowledge + 0.72 * rng.normal(size=n)
    load = [.86, .82, .78, .74]
    out = {}
    for name, f in (("sup", support), ("eff", efficacy), ("kno", knowledge), ("ado", adoption)):
        for j, l in enumerate(load, start=1):
            out[f"{name}{j}"] = l * f + np.sqrt(max(1 - l ** 2, 1e-6)) * rng.normal(size=n)
    shared = rng.normal(size=n)                                             # two items worded alike
    out["kno3"] = out["kno3"] + 0.42 * shared
    out["kno4"] = out["kno4"] + 0.42 * shared
    d = pd.DataFrame({k: np.round(v, 5) for k, v in out.items()})
    d["support_score"] = np.round(support + rng.normal(0, 0.28, n), 5)      # observed, for a path model
    d["efficacy_score"] = np.round(efficacy + rng.normal(0, 0.28, n), 5)
    d["knowledge_score"] = np.round(knowledge + rng.normal(0, 0.28, n), 5)
    d["adoption_score"] = np.round(adoption + rng.normal(0, 0.28, n), 5)
    d["region"] = rng.choice(["Delta", "Upper Egypt", "New Lands"], n)
    return d


def pls_service_demo(seed: int = 1702, n: int = 260) -> pd.DataFrame:
    """A service-quality model for PLS-SEM, on seven-point items: reputation and perceived quality feed
    satisfaction, and satisfaction feeds loyalty, with a direct path from quality to loyalty as well.

    One construct (reputation) is built from facets that do not correlate strongly with one another, so it is
    the natural candidate for formative (Mode B) measurement — which is the case PLS-SEM exists to handle.
    """
    rng = np.random.default_rng(seed)
    rep = rng.normal(size=n)
    qual = 0.42 * rep + np.sqrt(1 - 0.42 ** 2) * rng.normal(size=n)
    sat = 0.33 * rep + 0.49 * qual + 0.72 * rng.normal(size=n)
    loy = 0.21 * qual + 0.52 * sat + 0.70 * rng.normal(size=n)
    out = {}
    for pre, f, loads in (("REP", rep, [.62, .58, .55]),                    # a weakly coherent block
                          ("QUAL", qual, [.85, .82, .79, .75]),
                          ("SAT", sat, [.88, .85, .81]),
                          ("LOY", loy, [.87, .83, .60])):
        for j, l in enumerate(loads, start=1):
            z = l * f + np.sqrt(max(1 - l ** 2, 1e-6)) * rng.normal(size=n)
            out[f"{pre}{j}"] = np.clip(np.round(4 + 1.35 * z), 1, 7).astype(int)
    d = pd.DataFrame(out)
    d["tenure_years"] = np.round(np.clip(rng.gamma(2.2, 2.6, n), 0.2, 40), 1)
    d["segment"] = rng.choice(["household", "commercial"], n, p=[0.68, 0.32])
    return d


def manova_trial_demo(seed: int = 1703, n_per: int = 45) -> pd.DataFrame:
    """A three-arm trial with two crossed factors and four correlated outcomes, plus a pre-test covariate.

    The treatment moves three of the four outcomes and leaves the fourth alone; sex moves one outcome only;
    their interaction is real but small. The outcomes correlate, so the multivariate test has more power than
    four separate analyses of variance — and the fourth outcome shows why the univariate follow-up matters.
    """
    rng = np.random.default_rng(seed)
    arms = ["control", "standard", "intensive"]
    sexes = ["female", "male"]
    rows = []
    gain = dict(zip(arms, [0.0, 0.62, 1.28]))
    for arm in arms:
        for sx in sexes:
            for _ in range(n_per // 2):
                pre = rng.normal(52, 9)
                base = 2.1 * gain[arm] + (0.30 if sx == "male" else 0.0)
                inter = 0.42 if (arm == "intensive" and sx == "male") else 0.0
                shared = rng.normal(0, 0.55)
                rows.append({
                    "yield_t_ha": round(3.2 + 0.52 * base + 0.52 * inter + 0.012 * (pre - 52) + shared
                                        + rng.normal(0, 0.42), 4),
                    "protein_pct": round(11.4 + 0.41 * base + 0.41 * inter + 0.6 * shared
                                         + rng.normal(0, 0.55), 4),
                    "water_use_eff": round(1.35 + 0.22 * base + 0.3 * shared + rng.normal(0, 0.21), 4),
                    "plant_height_cm": round(88 + 0.0 * base + (2.4 if sx == "male" else 0.0)
                                             + rng.normal(0, 6.5), 3),
                    "treatment": arm, "sex": sx, "pretest": round(pre, 3),
                })
    d = pd.DataFrame(rows)
    d["block"] = rng.choice(["I", "II", "III"], len(d))
    return d
# ==========================================================================  v2.0 operations research
def farm_plan_demo() -> pd.DataFrame:
    """The coefficient table of a farm-planning linear programme, as a thesis appendix would print it.

    Four crops on 100 feddan with limits on land, water, capital, labour and the area of two of them. The
    optimum (40,950) leaves maize out of the plan, with water and labour left slack. The optimal vertex is
    degenerate, so none of the binding constraints has a single shadow price: relaxing land by a feddan is
    worth 147.5 while losing one costs 205 — which is exactly the case the one-sided columns exist for, and
    the reason maize sits at zero with a reduced cost of zero, on the point of entering.
    """
    return pd.DataFrame({
        "activity": ["wheat", "barley", "maize", "cotton"],
        "gross margin": [420.0, 530.0, 310.0, 275.0],
        "land": [1.0, 1.0, 1.0, 1.0],
        "water": [3.0, 5.0, 2.0, 1.0],
        "capital": [120.0, 180.0, 90.0, 60.0],
        "labour": [8.0, 11.0, 6.0, 14.0],
    })


def farm_plan_limits() -> pd.DataFrame:
    """The right-hand sides that go with `farm_plan_demo`."""
    return pd.DataFrame({
        "constraint": ["land", "water", "capital", "labour", "wheat cap", "barley cap"],
        "relation": ["<=", "<=", "<=", "<=", "<=", "<="],
        "available": [100.0, 320.0, 12000.0, 1400.0, 40.0, 30.0],
    })


def transport_demo() -> pd.DataFrame:
    """A transportation problem with three silos and four mills, laid out as a cost table with the supply
    in the last column and the demand in the last row — the way it appears in a textbook.

    Supply (50) exceeds demand (50) exactly, so it is balanced; Vogel's rule reaches the optimum in one
    MODI iteration while the north-west corner rule needs three, which is the comparison worth showing.
    """
    d = pd.DataFrame([[10.0, 2.0, 20.0, 11.0], [12.0, 7.0, 9.0, 20.0], [4.0, 14.0, 16.0, 18.0]],
                     index=["Silo A", "Silo B", "Silo C"],
                     columns=["Mill 1", "Mill 2", "Mill 3", "Mill 4"])
    d["supply"] = [15.0, 25.0, 10.0]
    d.loc["demand"] = [5.0, 15.0, 15.0, 15.0, 50.0]
    return d.reset_index(names="source")


def assignment_demo() -> pd.DataFrame:
    """Four extension officers and four districts, with the cost (in days of travel) of each posting.

    The optimum is unique at a total of 11, and the Hungarian method needs one covering adjustment to get
    there, so the worked steps show the interesting case rather than the trivial one.
    """
    return pd.DataFrame([[13.0, 4.0, 7.0, 6.0], [1.0, 11.0, 5.0, 4.0],
                         [6.0, 7.0, 2.0, 8.0], [1.0, 3.0, 5.0, 9.0]],
                        index=["Ali", "Badr", "Cem", "Dina"],
                        columns=["North", "South", "East", "West"]).reset_index(names="officer")


def project_demo() -> pd.DataFrame:
    """A seven-activity irrigation project with everything the project page needs: predecessors, three-point
    estimates, normal and crash costs, and a resource requirement.

    Two paths are critical at once — A→B→D→G and A→C→F→G, both 24 periods — which is what makes this a
    teaching case: PERT puts the chance of finishing in 24 at exactly a half, because it looks at one path
    and the estimates are symmetric, while the Monte Carlo puts it near a quarter, because the project is
    late if *either* path overruns. The gap between the two figures is the merge bias.

    The three estimates are symmetric, so (a + 4m + b)/6 equals the stated duration and the two halves of
    the page agree. Crashing is cheapest on D, which is on a critical path and the least expensive period
    to buy.
    """
    return pd.DataFrame({
        "activity": ["A", "B", "C", "D", "E", "F", "G"],
        "description": ["survey", "main canal", "pump house", "lining", "wiring", "testing",
                        "commissioning"],
        "duration": [4.0, 8.0, 9.0, 9.0, 4.0, 8.0, 3.0],
        "predecessors": ["", "A", "A", "B", "C", "C", "D,E,F"],
        "optimistic": [2.0, 5.0, 6.0, 6.0, 2.0, 5.0, 2.0],
        "most likely": [4.0, 8.0, 9.0, 9.0, 4.0, 8.0, 3.0],
        "pessimistic": [6.0, 11.0, 12.0, 12.0, 6.0, 11.0, 4.0],
        "cost": [2100.0, 5000.0, 3600.0, 3200.0, 1800.0, 2400.0, 900.0],
        "crash duration": [3.0, 6.0, 7.0, 7.0, 2.0, 7.0, 2.0],
        "crash cost": [2600.0, 6400.0, 4800.0, 3900.0, 2400.0, 3000.0, 1300.0],
        "resource": [4.0, 6.0, 3.0, 5.0, 2.0, 4.0, 3.0],
    })


def network_demo() -> pd.DataFrame:
    """A six-node distribution network as an edge list, with a distance and a capacity on every arc.

    The shortest route from node 1 to node 6 is 1→3→4→6 at 16, which is not the route a greedy first step
    would take — the arc 1→2 is shorter than 1→3 but leads nowhere useful. The maximum flow from 1 to 6 is
    limited by the two arcs leaving node 1, which the minimum cut names.
    """
    return pd.DataFrame({
        "from": ["1", "1", "2", "2", "3", "3", "4", "4", "5"],
        "to": ["2", "3", "3", "4", "4", "5", "5", "6", "6"],
        "distance": [4.0, 2.0, 5.0, 10.0, 3.0, 8.0, 4.0, 11.0, 9.0],
        "capacity": [4.0, 2.0, 5.0, 10.0, 3.0, 8.0, 4.0, 11.0, 9.0],
    })


def stock_items_demo() -> pd.DataFrame:
    """Twelve stores items with annual usage, unit cost and a criticality rating, for the ABC/VED page.

    The classification is worth teaching on because the two rankings disagree where it matters. Diesel and
    urea are 2 of the 12 items and carry 79% of the annual value, which is the Pareto result; but the pump
    impeller and the pump bearing come out class C and vital, cheap enough for a value-only analysis to
    leave on a simple reorder rule and the first things whose absence stops a season. That disagreement is
    the argument for crossing the two classifications rather than running ABC alone, and the demo is built
    so the cross-tabulation shows it rather than merely allowing for it.
    """
    return pd.DataFrame({
        "item": ["diesel", "urea", "hybrid seed", "pump impeller", "drip emitters", "lube oil",
                 "filters", "valve seals", "gloves", "shade net", "pump bearing", "fuses"],
        "annual usage": [48000.0, 36000.0, 1200.0, 6.0, 90000.0, 900.0, 400.0, 150.0, 1800.0, 60.0,
                         4.0, 240.0],
        "unit cost": [14.5, 9.8, 160.0, 820.0, 0.35, 22.0, 18.0, 12.0, 3.2, 95.0, 640.0, 1.1],
        "criticality": ["vital", "essential", "vital", "vital", "essential", "desirable", "essential",
                        "essential", "desirable", "desirable", "vital", "essential"],
    })


def queue_demo() -> pd.DataFrame:
    """Three priority classes at a cooperative's grain intake, for the priority-discipline page.

    Together they load the single weighbridge to exactly ρ = 0.9, which is the region where priority
    matters. Kleinrock's conservation law fixes the work-weighted mean wait Σ ρᵢ·Wqᵢ whatever order the
    classes are served in, so a priority rule can only move waiting about: the refrigerated loads, served
    first, wait about a ninth of what they would under first-come-first-served, and the bagged grain at
    the back waits nearly three times as long. The page reports that cost rather than hiding it, because
    a priority rule is a decision about whose time matters, not a free improvement.

    The three classes are deliberately served at different rates, which exposes a distinction usually
    glossed over: it is the ρ-weighted mean wait that the law preserves, not the plain average wait per
    customer, and here the two differ.
    """
    return pd.DataFrame({
        "class": [1, 2, 3],
        "description": ["refrigerated", "bulk grain", "bagged grain"],
        "arrival rate": [0.9, 2.3, 1.5],
        "service rate": [12.0, 4.0, 6.0],
    })


def payoff_demo() -> pd.DataFrame:
    """Four planting plans against three rainfall seasons, for the decision pages.

    All four criteria disagree on purpose, which is the point of the page: maximin picks the drought-proof
    barley, maximax the rainfed wheat that wins in a wet year, minimax regret the mixed rotation, and
    expected value the irrigated maize once rainfall probabilities of 0.30 / 0.45 / 0.25 are attached. No
    plan dominates another, so the table cannot be reduced, and the Hurwicz switch points fall inside
    (0, 1) — the recommendation genuinely turns on how optimistic the farmer is, which is the honest
    finding to report rather than a single answer.
    """
    return pd.DataFrame({
        "plan": ["irrigated maize", "rainfed wheat", "barley + fallow", "mixed rotation"],
        "dry season": [120.0, -90.0, 135.0, 60.0],
        "normal season": [200.0, 210.0, 128.0, 195.0],
        "wet season": [205.0, 420.0, 140.0, 300.0],
    })


def farm_returns_demo() -> pd.DataFrame:
    """Ten years of gross margin per hectare for four activities, for the risk-efficiency page.

    The set is built so that diversification pays and can be seen to pay: cotton earns the most and swings
    the most, barley earns least and barely moves, and berseem moves against cotton, so the efficient
    frontier bulges well to the left of any single activity. A variance analysis and an absolute-deviation
    (MOTAD) analysis then rank the middle of the frontier slightly differently, which is the comparison the
    page is for. Cotton and berseem correlate at about −0.99, so the least risky efficient plan is steadier
    than the steadiest single activity — the result that makes the whole subject worth teaching. The
    dominance test is inconclusive between cotton and barley, which is the case where a utility function
    really is needed, while wheat dominates berseem in the second degree but not the first.
    """
    return pd.DataFrame({
        "year": list(range(2016, 2026)),
        "wheat": [118.0, 132.0, 126.0, 141.0, 109.0, 137.0, 122.0, 148.0, 131.0, 124.0],
        "cotton": [210.0, 95.0, 268.0, 142.0, 60.0, 305.0, 180.0, 118.0, 240.0, 155.0],
        "barley": [88.0, 94.0, 91.0, 97.0, 85.0, 96.0, 90.0, 99.0, 93.0, 89.0],
        "berseem": [96.0, 158.0, 74.0, 132.0, 176.0, 68.0, 112.0, 149.0, 85.0, 128.0],
    })


def crop_goals_demo() -> tuple:
    """A three-crop plan with four goals that cannot all be met, for the goal-programming page.

    The profit target is set at 47,000 against an attainable maximum of 43,100 once water, labour and
    the wheat-area floor are respected, so the goals genuinely cannot all be met and the forms have
    something to disagree about: the weighted form buys the cheapest total, the lexicographic form
    protects profit and the wheat area absolutely and lets water give way, and min-max spreads the
    misses instead of minimising them. The wheat-area goal shares priority 1 with profit on purpose,
    so the first lexicographic stage has two goals in it and the freezing step has something to bite
    on.

    Returns the goal table and the hard-constraint table, in the shape the page's editors expect.
    """
    goals = pd.DataFrame({
        "goal": ["profit", "water use", "labour days", "wheat area"],
        "wheat": [420.0, 3.0, 12.0, 1.0],
        "cotton": [530.0, 5.0, 28.0, 0.0],
        "maize": [310.0, 2.0, 10.0, 0.0],
        "relation": [">=", "<=", "<=", ">="],
        "target": [47000.0, 320.0, 1600.0, 30.0],
        "penalty under": [1.0, 1.0, 1.0, 2.0],
        "penalty over": [1.0, 1.0, 1.0, 1.0],
        "priority": [1, 2, 3, 1],
    })
    hard = pd.DataFrame({"constraint": ["land"], "wheat": [1.0], "cotton": [1.0], "maize": [1.0],
                         "relation": ["<="], "rhs": [100.0]})
    return goals, hard


def projects_demo() -> pd.DataFrame:
    """Five indivisible projects with a value and a cost, for the non-convex Pareto demonstration.

    Indivisibility is the whole point. With 32 possible subsets the efficient frontier is a set of
    twenty isolated points, several of which sit in dips that no weighted sum can reach: the
    weighted-sum method finds six of the twenty however finely the weights are scanned, while the
    ε-constraint method finds all twenty once the grid is fine enough. That gap is the theory made
    visible, and it is the reason the page offers both.
    """
    return pd.DataFrame({
        "project": ["canal lining", "laser levelling", "drip conversion", "farm pond",
                    "pumping station"],
        "value": [60.0, 30.0, 45.0, 20.0, 70.0],
        "cost": [30.0, 10.0, 25.0, 8.0, 45.0],
    })


def varieties_demo() -> pd.DataFrame:
    """Five wheat varieties on five criteria, for the multi-criteria pages.

    No variety dominates another — each is best at something — which is what a real shortlist looks
    like and also why the methods are free to disagree on it. They do: the matrix is built so that
    TOPSIS and VIKOR part company over the second place, and the winner changes when the weights move
    by about a tenth, so the sensitivity page has something real to report rather than a reassuring
    flat line.
    """
    return pd.DataFrame({
        "variety": ["Giza 171", "Sakha 95", "Misr 3", "Shandaweel 1", "Gemmeiza 12"],
        "yield (t/ha)": [7.2, 6.8, 6.4, 7.0, 6.1],
        "water need (mm)": [520.0, 470.0, 440.0, 505.0, 430.0],
        "rust resistance (1-9)": [8.0, 7.0, 6.0, 5.0, 9.0],
        "seed cost (EGP/ha)": [2600.0, 2400.0, 2100.0, 2500.0, 2300.0],
        "protein (%)": [12.4, 13.1, 12.8, 11.9, 13.4],
    })


def criteria_influence_demo() -> tuple:
    """A five-criterion influence matrix for DEMATEL, with a clear split into drivers and driven.

    Water and labour are made to influence much and be influenced little, and income the reverse —
    income is where the effects of everything else land, which is exactly the finding a planner needs
    and exactly what an importance weighting cannot show. Returns the criteria and the matrix.
    """
    crit = ["water", "soil quality", "labour", "yield", "income"]
    M = np.array([
        [0.0, 3.0, 1.0, 4.0, 2.0],      # water drives yield strongly
        [2.0, 0.0, 1.0, 3.0, 2.0],      # soil quality likewise
        [1.0, 2.0, 0.0, 3.0, 2.0],      # labour
        [0.0, 1.0, 1.0, 0.0, 4.0],      # yield feeds income
        [1.0, 1.0, 2.0, 1.0, 0.0],      # income buys inputs back
    ])
    return crit, M


def market_game_demo() -> tuple:
    """A zero-sum marketing game with no saddle point, so mixing is genuinely required.

    Two cooperatives sell into the same wholesale market and each chooses when to release its crop.
    The entries are the first cooperative's share of the margin above the second's, in pounds per
    tonne, so one matrix suffices. The matrix is built so that maximin (−10) and minimax (20) differ
    and no row or column is strictly dominated: the game cannot be reduced and cannot be solved in
    pure strategies, which is the case worth teaching. Returns the row names, column names and the
    payoff matrix.
    """
    rows = ["release early", "hold for the peak", "stagger the release"]
    cols = ["release early", "hold for the peak", "stagger the release"]
    A = np.array([
        [30.0, -10.0, 20.0],
        [-20.0, 40.0, 10.0],
        [10.0, 20.0, -30.0],
    ])
    return rows, cols, A


def entry_game_demo() -> tuple:
    """A 2x2 investment game with the prisoner's-dilemma structure, in a plain agricultural setting.

    Two neighbouring farms share a canal. Each can invest in lining its own stretch, which costs it
    and benefits both. The dominant strategy for each is to let the other pay, and the equilibrium is
    the outcome both would rather avoid — the classic collective-action failure, with the numbers
    arranged so that defection strictly dominates and the equilibrium is Pareto-inefficient. Returns
    the strategy names and the two payoff matrices.
    """
    names = ["line my stretch", "leave it to the neighbour"]
    A = np.array([[6.0, 1.0], [9.0, 3.0]])      # farm 1
    B = np.array([[6.0, 9.0], [1.0, 3.0]])      # farm 2
    return names, A, B


def condition_chain_demo() -> tuple:
    """An orchard-condition Markov chain with one absorbing state, for the whole Markov page.

    Trees move between healthy, stressed and declining condition from season to season and can be
    grubbed out, which is absorbing. The chain is therefore reducible with a single absorbing class,
    so absorption is certain and the interesting quantities are how long it takes and from where —
    which is what the fundamental matrix answers. The transient block is chosen to make the expected
    time to removal differ sharply by starting state (roughly 14 seasons from healthy against 5 from
    declining), so the fundamental matrix says something a glance at the matrix does not. Returns the
    state names and the transition matrix.
    """
    states = ["healthy", "stressed", "declining", "grubbed out"]
    P = np.array([
        [0.85, 0.12, 0.02, 0.01],
        [0.25, 0.55, 0.15, 0.05],
        [0.05, 0.20, 0.55, 0.20],
        [0.00, 0.00, 0.00, 1.00],
    ])
    return states, P


def weather_chain_demo() -> tuple:
    """An irreducible, aperiodic rainfall-state chain, for steady states and mixing.

    Three states — dry, normal and wet seasons — with persistence on the diagonal. Being irreducible
    and aperiodic it has a unique limiting distribution reached from any start, so the three routes to
    the steady state can be compared and the mean recurrence times read off as reciprocals. The
    persistence is strong enough that the relaxation time is several seasons, which is the point of
    reporting mixing time beside the steady state. Returns the state names and the matrix.
    """
    states = ["dry", "normal", "wet"]
    P = np.array([
        [0.60, 0.30, 0.10],
        [0.25, 0.50, 0.25],
        [0.10, 0.35, 0.55],
    ])
    return states, P


def irrigation_mdp_demo() -> tuple:
    """A small Markov decision process: when to overhaul an irrigation pump.

    Three condition states and two actions. Running a good pump earns well and rarely degrades;
    running a poor one earns little and often fails; overhauling costs money and returns the pump to
    good condition with near certainty. The numbers are set so the optimal policy is not the naive one
    — it overhauls from 'worn' rather than waiting for 'failed', because the expected loss from
    running a worn pump already exceeds the overhaul cost. A policy that only reacts to failure is
    therefore visibly beaten, which is what makes the example worth solving. Returns the state names,
    the action names, the transition dictionary and the reward dictionary.
    """
    states = ["good", "worn", "failed"]
    actions = ["run", "overhaul"]
    transitions = {
        "run": [[0.80, 0.18, 0.02],
                [0.00, 0.65, 0.35],
                [0.00, 0.00, 1.00]],
        "overhaul": [[0.95, 0.05, 0.00],
                     [0.90, 0.10, 0.00],
                     [0.85, 0.15, 0.00]],
    }
    rewards = {
        "run": [1200.0, 500.0, -800.0],
        "overhaul": [-600.0, -600.0, -900.0],
    }
    return states, actions, transitions, rewards


def pump_replacement_demo() -> tuple:
    """Running costs and salvage values for an equipment-replacement recursion.

    A pump costs 120,000 new. Running costs climb with age and salvage falls, so the economic life is
    interior rather than at either end — the case where the recursion earns its keep. Returns the
    purchase cost, the running costs by age and the salvage values by age.
    """
    cost_new = 120_000.0
    running = [18_000.0, 24_000.0, 33_000.0, 46_000.0, 64_000.0]
    salvage = [78_000.0, 56_000.0, 40_000.0, 28_000.0, 18_000.0]
    return cost_new, running, salvage


def crop_scenarios_demo() -> dict:
    """The two-stage planting problem: fix the area now, buy and sell once the season is known.

    Three hundred feddans, three crops, and three rainfall scenarios of equal probability in which
    yields run 20% above, at, and 20% below normal. The farm must meet its own feed requirement and
    can buy the shortfall at a premium or sell the surplus, and a quota caps the price of the cash
    crop. This is the structure of Birge and Louveaux's farmer problem in local units, chosen because
    its answer is known: the stochastic plan differs from the plan the average season would suggest,
    so the value of the stochastic solution is strictly positive and can be checked rather than
    asserted. Returns a dict ready to pass to dynamic.two_stage.
    """
    def scen(mult, name):
        yw, yc, yb = 2.5 * mult, 3.0 * mult, 20.0 * mult
        return {"name": name, "probability": 1.0 / 3.0,
                "c2": [170.0, -238.0, 150.0, -210.0, 36.0, 10.0],
                "A2": [[-yw, 0.0, 0.0], [0.0, -yc, 0.0], [0.0, 0.0, -yb], [0.0, 0.0, 0.0]],
                "B2": [[1.0, -1.0, 0.0, 0.0, 0.0, 0.0],
                       [0.0, 0.0, 1.0, -1.0, 0.0, 0.0],
                       [0.0, 0.0, 0.0, 0.0, 1.0, 1.0],
                       [0.0, 0.0, 0.0, 0.0, 1.0, 0.0]],
                "b2": [-200.0, -240.0, 0.0, 6000.0],
                "rel": ["<=", "<=", "<=", "<="]}
    return {"c1": [-150.0, -230.0, -260.0], "A1": [[1.0, 1.0, 1.0]], "b1": [500.0],
            "rel1": ["<="], "sense": "max",
            "names1": ["wheat", "maize", "sugar beet"],
            "names2": ["wheat sold", "wheat bought", "maize sold", "maize bought",
                       "beet at the quota price", "beet above the quota"],
            "scenarios": [scen(1.2, "a wet season"), scen(1.0, "a normal season"),
                          scen(0.8, "a dry season")]}


def dea_farms_demo() -> pd.DataFrame:
    """Twenty-four farms with inputs, outputs, prices and characteristics — the whole efficiency page.

    Every model on the page needs something to find, so the frame is constructed rather than drawn.
    A Cobb-Douglas frontier sets the maximum output for each farm's inputs; most farms are placed
    below it by a margin that rises with schooling and falls at the extremes of size, so scale
    analysis finds increasing returns among the smallest and decreasing among the largest instead of
    putting everyone at the optimum.

    Two farms are then placed deliberately. F08 sits exactly on the frontier and is fully efficient.
    F09 is given F08's land and output exactly, and half as much water again: it cannot be improved
    proportionally, because cutting every input by the same fraction would take its land below F08's,
    so the radial model scores it 1 — yet it is plainly wasting water. That is weak efficiency, built
    on purpose, because it is the distinction between the radial and the slacks-based model and a
    demonstration dataset that fails to produce it teaches the opposite of what it claims.

    Input prices vary across farms, so cost efficiency separates from technical efficiency rather
    than duplicating it. Schooling genuinely raises efficiency and distance to market genuinely does
    not, so a second-stage regression has both a signal and a decoy.
    """
    rng = np.random.default_rng(20_260_412)
    n = 24
    area = np.array([2.0, 3.0, 4.0, 5.5, 7.0, 9.0, 11.0, 13.0, 13.0, 16.0, 19.0, 22.0,
                     26.0, 30.0, 34.0, 38.0, 2.5, 6.0, 10.0, 15.0, 21.0, 28.0, 33.0, 42.0])
    schooling = np.array([6, 9, 12, 16, 12, 9, 16, 12, 12, 6, 16, 9,
                          12, 6, 16, 12, 9, 12, 6, 16, 12, 9, 16, 6], float)
    water = np.round(area * rng.uniform(2.8, 3.6, n), 2)
    fert = np.round(area * rng.uniform(0.14, 0.22, n), 3)

    def frontier(a, w, f):
        return 3.05 * a ** 0.58 * w ** 0.24 * f ** 0.15

    # the shortfall: better schooling closes it, and both extremes of size widen it
    size_gap = 0.055 * (np.log(area) - np.log(11.0)) ** 2
    shortfall = np.clip(0.26 - 0.012 * (schooling - 6) + size_gap, 0.02, 0.42)
    crop = np.round(frontier(area, water, fert) * (1 - shortfall), 2)
    crop[7] = round(float(frontier(area[7], water[7], fert[7])), 2)      # F08: on the frontier
    # F09: F08's land and output exactly, 50% more water -> radially efficient, visibly wasteful
    area[8], crop[8] = area[7], crop[7]
    water[8] = round(float(water[7] * 1.5), 2)
    fert[8] = fert[7]
    # the second output must answer to the same management, or it hands out efficiency for free:
    # a farm whose livestock revenue is unrelated to its inputs can reach the frontier on that
    # dimension alone, and the sample stops discriminating
    livestock = np.round(4.4 * area ** 0.82 * (1 - 0.85 * shortfall)
                         * rng.uniform(0.96, 1.04, n), 2)
    livestock[7] = round(float(4.4 * area[7] ** 0.82), 2)
    livestock[8] = livestock[7]
    return pd.DataFrame({
        "farm": [f"F{i + 1:02d}" for i in range(n)],
        "governorate": (["Beheira"] * 6 + ["Sharqia"] * 6 + ["Fayoum"] * 6 + ["Minya"] * 6),
        "area (feddan)": area,
        "water (000 m3)": water,
        "fertiliser (t)": fert,
        "crop output (t)": crop,
        "livestock revenue (000 LE)": livestock,
        "price of land": np.round(rng.uniform(5.0, 9.0, n), 2),
        "price of water": np.round(rng.uniform(0.9, 1.6, n), 3),
        "price of fertiliser": np.round(rng.uniform(11.0, 17.0, n), 2),
        "schooling (years)": schooling,
        "distance to market (km)": np.round(rng.uniform(3, 45, n), 1),
        "co2 (t)": np.round(fert * rng.uniform(2.1, 3.4, n) + area * 0.09, 2),
    })


def dea_panel_demo() -> pd.DataFrame:
    """The same farms over five seasons, for the Malmquist index and window analysis.

    Productivity rises for two separable reasons, so the decomposition has two distinguishable parts
    to recover rather than one: the frontier moves out by 3% a season (technical change) while the
    farms behind it close a fifth of their gap each season (catching up). Two farms are missing a
    season each, so the unbalanced-panel warning fires on a real case instead of being theoretical.
    """
    rng = np.random.default_rng(20_260_413)
    base = dea_farms_demo()
    rows = []
    for k, season in enumerate([2021, 2022, 2023, 2024, 2025]):
        shift = 1.03 ** k
        closed = 1.0 - 0.8 ** k            # the share of the gap already closed
        for _i, r in base.iterrows():
            a = r["area (feddan)"] * rng.uniform(0.97, 1.04)
            w = r["water (000 m3)"] * rng.uniform(0.94, 1.07)
            f = r["fertiliser (t)"] * rng.uniform(0.93, 1.08)
            front = 3.05 * a ** 0.58 * w ** 0.24 * f ** 0.15
            gap0 = 1 - r["crop output (t)"] / (3.05 * r["area (feddan)"] ** 0.58
                                               * r["water (000 m3)"] ** 0.24
                                               * r["fertiliser (t)"] ** 0.15)
            rows.append({"farm": r["farm"], "season": season,
                         "area (feddan)": round(a, 3), "water (000 m3)": round(w, 2),
                         "fertiliser (t)": round(f, 3),
                         "crop output (t)": round(float(front * shift
                                                        * (1 - gap0 * (1 - closed))
                                                        * rng.uniform(0.985, 1.015)), 2)})
    df = pd.DataFrame(rows)
    df = df.drop(df[(df["farm"] == "F07") & (df["season"] == 2023)].index)
    df = df.drop(df[(df["farm"] == "F18") & (df["season"] == 2024)].index)
    return df.reset_index(drop=True)


def dea_network_demo() -> pd.DataFrame:
    """Twelve cooperatives with a two-stage process, for the network model.

    Stage one turns land, labour and capital into tonnes collected; stage two turns those tonnes
    into revenue through grading, storage and sale. Four cooperatives are built to be good at one
    stage and poor at the other, so the black-box score averages the two into something that
    identifies neither and the network model locates the binding stage — which is the only reason
    to prefer the harder model over the simpler one.
    """
    rng = np.random.default_rng(20_260_414)
    n = 12
    land = np.round(rng.uniform(50, 400, n), 1)
    labour = np.round(land * rng.uniform(8, 14, n), 0)
    capital = np.round(land * rng.uniform(2.0, 4.5, n), 1)
    e1 = np.array([0.97, 0.90, 0.60, 0.99, 0.62, 0.88, 0.55, 0.95, 0.80, 0.58, 0.91, 0.75])
    e2 = np.array([0.58, 0.85, 0.98, 0.60, 0.96, 0.82, 0.99, 0.63, 0.79, 0.94, 0.70, 0.88])
    collected = 1.9 * land ** 0.55 * labour ** 0.20 * capital ** 0.18 * e1
    revenue = 6.2 * collected ** 0.92 * e2
    return pd.DataFrame({
        "cooperative": [f"C{i + 1:02d}" for i in range(n)],
        "land (feddan)": land, "labour (days)": labour, "capital (000 LE)": capital,
        "collected (t)": np.round(collected, 2), "revenue (000 LE)": np.round(revenue, 2)})


def village_network_demo() -> pd.DataFrame:
    """A depot and fifteen villages in the Beheira delta, with loads — for routing.

    Coordinates are real latitudes and longitudes in the western delta, so the haversine distance
    is the right one and a plain Euclidean distance on degrees would overstate the east-west legs
    by about a fifth. Loads are set so that two vehicles are enough on capacity grounds but three
    are needed once the geography is respected, which is the gap the routing model exists to show:
    a fleet sized from total demand alone is sized wrong.
    """
    rows = [
        ("Depot", 31.034, 30.468, 0.0), ("Kafr Dawud", 30.939, 30.586, 1.8),
        ("Shubrakhit", 31.040, 30.705, 2.4), ("Ityay al-Barud", 30.885, 30.661, 1.5),
        ("Abu Hummus", 31.107, 30.307, 2.9), ("Rashid", 31.404, 30.416, 1.2),
        ("Edku", 31.303, 30.295, 2.1), ("Kom Hamada", 30.763, 30.700, 3.3),
        ("Badr", 30.860, 30.380, 1.7), ("Wadi Natrun", 30.410, 30.330, 2.6),
        ("Hosh Issa", 30.918, 30.291, 1.4), ("Mahmoudiyah", 31.182, 30.528, 2.2),
        ("Rahmaniyah", 31.130, 30.650, 1.9), ("Delengat", 30.838, 30.537, 2.8),
        ("Abu al-Matamir", 30.903, 30.172, 2.0), ("Nubariyah", 30.686, 30.090, 3.1),
    ]
    return pd.DataFrame(rows, columns=["village", "lat", "lon", "demand (t)"])


def collection_sites_demo() -> tuple:
    """Candidate collection points against the villages they would serve, for facility location.

    Road distances in kilometres, not straight lines, because the two give different answers and
    the straight line is the one that is wrong. The matrix is built so that the p-median and the
    p-center solutions disagree — the utilitarian plan leaves one village much further out than
    the equitable plan does — which is the whole reason both models exist, and a demonstration
    where they coincide teaches nothing. Returns the distance frame, the demand and the fixed cost
    of opening each site.
    """
    rng = np.random.default_rng(20_260_510)
    villages = ["Kafr Dawud", "Shubrakhit", "Ityay al-Barud", "Abu Hummus", "Rashid", "Edku",
                "Kom Hamada", "Badr", "Hosh Issa", "Mahmoudiyah", "Delengat", "Nubariyah"]
    sites = ["Damanhur", "Kafr al-Dawwar", "Rashid", "Abu al-Matamir", "Kom Hamada", "Itay"]
    base = np.array([
        [12, 28, 41, 55, 31, 22], [9, 33, 38, 52, 36, 18], [21, 44, 60, 47, 24, 6],
        [26, 14, 35, 29, 48, 39], [58, 46, 4, 72, 80, 64], [51, 33, 13, 66, 74, 58],
        [34, 57, 72, 40, 5, 19], [19, 38, 52, 24, 27, 14], [24, 17, 48, 11, 42, 31],
        [16, 23, 30, 44, 39, 26], [11, 31, 46, 33, 21, 9], [47, 36, 69, 18, 55, 52]], float)
    D = pd.DataFrame(base, index=villages, columns=sites)
    demand = pd.Series(np.round(rng.uniform(80, 420, len(villages)), 0), index=villages,
                       name="demand (t)")
    fixed = pd.Series([520.0, 480.0, 390.0, 350.0, 430.0, 300.0], index=sites,
                      name="fixed cost (000 LE)")
    return D, demand, fixed


def seasonal_demand_demo() -> pd.DataFrame:
    """Twelve months of uneven demand for a packing line, for dynamic lot-sizing.

    Demand is a harvest: two sharp peaks and three months at nothing. That is precisely the shape
    the economic order quantity cannot handle — it assumes a steady stream, so it cannot see that
    producing just before a peak is cheap and just after one is expensive — and it is the shape
    almost all agricultural demand actually has.
    """
    return pd.DataFrame({
        "month": ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov",
                  "Dec"],
        "demand (t)": [40.0, 0.0, 0.0, 180.0, 460.0, 390.0, 70.0, 0.0, 120.0, 510.0, 280.0, 60.0]})


def packing_line_demo() -> tuple:
    """Eight batches through a packing line, and the same batches through a general shop.

    The line case has three machines in a fixed order — washing, grading, packing — which is a flow
    shop. The shop case gives each batch its own route, because a batch destined for export is
    graded before washing and one for the local market is not. Returns the flow-shop matrix, the
    job-shop routes and the job-shop durations.
    """
    flow = np.array([[7, 4, 6], [3, 9, 2], [8, 2, 5], [5, 6, 8],
                     [2, 7, 4], [9, 3, 7], [4, 8, 3], [6, 5, 9]], float)
    routes = [[0, 1, 2], [1, 0, 2], [0, 2, 1], [2, 1, 0], [1, 2, 0]]
    durations = np.array([[7, 4, 6], [3, 9, 2], [8, 2, 5], [5, 6, 8], [2, 7, 4]], float)
    return flow, routes, durations


def crop_policy_demo() -> dict:
    """A subsidy problem with a threshold, for the bi-level model.

    The farm has 200 feddan and two crops. Maize is more profitable unsubsidised, so the whole area
    goes to maize and no amount of talk changes it. Wheat becomes the better choice only once the
    subsidy closes a gap of 4 pounds, and at that moment the entire area switches at once — the
    response is a step, not a slope. A policy analysis that holds the cropping pattern fixed and
    applies the subsidy to it would report a smooth, gentle response and recommend the wrong
    instrument level.
    """
    return {"leader_values": [1.0, 0.0],             # the ministry counts wheat feddans only
            "follower_obj": [11.0, 15.0],            # margin per feddan before the subsidy
            "A": [[1.0, 1.0], [2.5, 4.0]],           # land, then irrigation water
            "b": [200.0, 640.0],
            "leader_cost": [1.0, 0.0],               # the subsidy is paid per feddan of wheat
            "names": ["wheat", "maize"],
            "policy_range": (0.0, 12.0)}


def supply_network_demo() -> dict:
    """Four candidate stores against five governorate markets, for network design.

    Fixed costs are large relative to transport, so the network wants to concentrate and the answer
    turns on the opening costs — which is worth noticing, because an opening cost has to be
    estimated while a distance can be measured, so the less reliable figure is the one driving the
    result. That is the case for a sensitivity run, and the page says so.
    """
    return {"plants": ["Beheira", "Sharqia", "Minya", "Sohag"],
            "markets": ["Cairo", "Alexandria", "Tanta", "Assiut", "Aswan"],
            "fixed": [1800.0, 1650.0, 1400.0, 1250.0],
            "capacity": [520.0, 480.0, 430.0, 390.0],
            "demand": [380.0, 240.0, 190.0, 160.0, 120.0],
            "supply_cost": [[3.1, 1.8, 2.2, 6.4, 9.8],
                            [2.4, 3.6, 2.0, 5.9, 9.1],
                            [4.0, 6.2, 5.1, 1.9, 5.3],
                            [5.2, 7.4, 6.3, 2.4, 3.6]]}


def farmer_trader_network_demo() -> tuple:
    """A village marketing network: smallholders, village traders and two wholesale markets.

    Built so the centrality measures disagree, because that is what they are for. One trader has
    the most ties and sits inside a cluster; another has fewer ties but is the only route between
    two halves of the network, so it has the highest betweenness and is the one whose removal
    actually breaks the market. A model that reports degree alone cannot see the difference, and
    the difference is the whole policy question about intermediaries. Returns the edge list and a
    node attribute frame.
    """
    edges = [
        # The western cluster. The five smallholders are fully tied to one another as well as to
        # T1, so T1 carries almost no traffic *within* its own cluster — which is what makes a
        # trader with many ties still easy to bypass locally.
        ("F01", "T1"), ("F02", "T1"), ("F03", "T1"), ("F04", "T1"), ("F05", "T1"),
        ("F01", "F02"), ("F01", "F03"), ("F01", "F04"), ("F01", "F05"), ("F02", "F03"),
        ("F02", "F04"), ("F02", "F05"), ("F03", "F04"), ("F03", "F05"), ("F04", "F05"),
        # the eastern cluster around T2, which also reaches a wholesale market directly
        ("F06", "T2"), ("F07", "T2"), ("F08", "T2"), ("F09", "T2"),
        ("F07", "F08"), ("F08", "F09"), ("T2", "Cairo"),
        # the southern cluster around T3
        ("F10", "T3"), ("F11", "T3"), ("F12", "T3"), ("F10", "F11"), ("T3", "Alexandria"),
        # T4 has only three ties and is the sole route from the west to anywhere else. It is the
        # node whose removal splits the market, and it is nowhere near the top on degree.
        ("T1", "T4"), ("T2", "T4"), ("T3", "T4"),
        ("Cairo", "Alexandria"),
    ]
    kind = {}
    for a, b in edges:
        for x in (a, b):
            kind[x] = ("farmer" if x.startswith("F") else
                       "trader" if x.startswith("T") else "wholesale market")
    attrs = pd.DataFrame({"node": sorted(kind), "kind": [kind[k] for k in sorted(kind)]})
    return edges, attrs


def causal_diagram_demo() -> pd.DataFrame:
    """A causal diagram of the wheat price-acreage loop, with one reinforcing and two balancing
    loops, so the polarity calculation has something to find. Signs are the modeller's claim about
    the direction of each influence; the polarity of each loop is then a fact about the diagram.
    """
    rows = [
        ("price", "expected profit", +1), ("expected profit", "area planted", +1),
        ("area planted", "harvest", +1), ("harvest", "supply", +1), ("supply", "price", -1),
        ("price", "imports", -1), ("imports", "supply", +1),
        ("harvest", "soil depletion", +1), ("soil depletion", "yield", -1),
        ("yield", "harvest", +1),
        ("price", "input credit", +1), ("input credit", "yield", +1),
    ]
    return pd.DataFrame(rows, columns=["from", "to", "sign"])


def wheat_history_demo() -> pd.DataFrame:
    """Twenty years of a wheat self-sufficiency series, for the behaviour-reproduction test.

    Not real data: it is a plausible pattern — a slow decline with a policy-driven recovery — built
    so the Theil decomposition has something to decompose. A model fitted to it should show mostly
    covariation error; a model with the wrong trend will show bias, which is the distinction the
    test exists to make.
    """
    yrs = np.arange(2005, 2025)
    base = 58 - 0.9 * (yrs - 2005) + 1.6 * np.maximum(0, yrs - 2014)
    rng = np.random.default_rng(20_260_610)
    return pd.DataFrame({"year": yrs,
                         "self sufficiency %": np.round(base + rng.normal(0, 1.8, yrs.size), 1)})


def uncertain_farm_demo() -> dict:
    """A cropping plan whose water and labour coefficients are not known exactly.

    Built so the lesson of the section is visible rather than asserted. The land row is an
    accounting identity and is certain; the water and labour rows are estimates with real spread.
    The nominal optimum sits exactly on three constraints — as the optimum of a linear programme
    with three variables must — so it is the most fragile point in the feasible region, and it
    turns out infeasible in most realisations. A robust plan costs a few per cent of margin and
    never fails. Those two numbers side by side are the whole argument, and a demo where the
    nominal plan happens to be safe would make it invisible.

    Magnitudes are the right order for an Egyptian smallholding of about 3,000 feddan: water in
    cubic metres a feddan, labour in days, margins in pounds a feddan.
    """
    crops = ["wheat", "maize", "clover", "vegetables"]
    return {
        "crops": crops,
        "rows": ["water (m³)", "land (feddan)", "labour (days)", "rotation limit"],
        "margin": [5200.0, 6100.0, 4800.0, 9400.0],
        "A": [[5500.0, 7200.0, 4100.0, 8600.0],       # water need per feddan
              [1.0, 1.0, 1.0, 1.0],                   # land: an identity, certain
              [12.0, 9.0, 15.0, 34.0],                # labour days per feddan
              [0.0, 0.0, 0.0, 1.0]],                  # vegetables are capped by rotation
        "A_hat": [[825.0, 1080.0, 615.0, 1290.0],     # ±15% on water
                  [0.0, 0.0, 0.0, 0.0],
                  [2.4, 1.8, 3.0, 6.8],               # ±20% on labour
                  [0.0, 0.0, 0.0, 0.0]],
        "b": [19_000_000.0, 3000.0, 42_000.0, 400.0],
        "tolerances": [1_500_000.0, 0.0, 4_000.0, 0.0],
        "upper": [2000.0, 2000.0, 2000.0, 400.0],
    }


def uncertain_samples_demo(draws: int = 120, seed: int = 20_260_712):
    """Observed coefficient matrices for the sample-based methods, with one deliberate oddity.

    The draws are not uniform over the declared box: water need is right-skewed, because a dry
    year costs much more water than a wet year saves, and that asymmetry is exactly what a box or
    an ellipsoid cannot represent and a sample can. Three draws are extreme — a drought — so the
    sample-average method has something to exclude and the difference between an ε of 2% and 10%
    is visible rather than nominal.
    """
    d = uncertain_farm_demo()
    A = np.asarray(d["A"], float)
    Ah = np.asarray(d["A_hat"], float)
    rng = np.random.default_rng(seed)
    out = np.empty((int(draws), *A.shape))
    for k in range(int(draws)):
        z = rng.beta(2.0, 5.0, A.shape) * 2 - 0.4      # right-skewed, mostly in [-0.4, 1.0]
        out[k] = A + np.clip(z, -1.0, 1.0) * Ah
    # Three drought years, placed proportionally so a small sample still contains them. Hard
    # indices crashed for any sample shorter than 98 draws, and a demo that only works at its
    # default size is not a demo.
    for frac in (0.03, 0.34, 0.81):
        out[min(int(frac * draws), int(draws) - 1)] = A + Ah
    return out
