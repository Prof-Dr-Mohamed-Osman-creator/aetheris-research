# Aetheris Research

**Global Research Platform for Economists & Decision-Makers**

Aetheris Research is a commercial research platform that enables economists, researchers, and decision-makers to:

- Access reliable international data
- Upload their own datasets (CSV, Excel, etc.)
- Perform rigorous statistical and econometric analysis
- Generate professional reports
- Access training content and community features

## Vision

A complete research workflow inside one integrated environment:  
**Data → Analysis → Insights → Reports → Recommendations**

## Current Status

- Version: `1.16.1-alpha`
- Live: https://aetheris-research.streamlit.app
- Languages: English + Arabic (full RTL support)
- ✅ Data Hub: file upload, World Bank WDI, FRED, Data Basket (multi-dataset memory + merge)
- ✅ Descriptive Statistics wing: 40 measures in 6 groups (central tendency, dispersion, shape, position, concentration), Gini & Lorenz, automatic academic interpretation, CSV/Excel export
- ✅ Academic Chart Builder: 17 chart types, journal styling, figure numbering & source notes, 300-dpi PNG / SVG / HTML export
- ✅ Inferential Statistics wing: Test Advisor, 30+ parametric & non-parametric tests, post-hoc (Tukey, Games-Howell, Dunn) with compact letters, two-way & repeated-measures ANOVA, effect sizes, APA reporting, bootstrap CIs, power & sample size (G*Power-validated), survey sample size
- ✅ **Econometrics Lab (v1.4 — catalogue §1.1 + §1.3):** guided & expert regression builder; 5 functional forms + Box-Cox; dummies/ANCOVA, polynomials, interactions (simple slopes, Johnson-Neyman), mediation (Sobel + bootstrap); stepwise, best subsets, hierarchical; OLS, WLS, FGLS, GLS-AR(1), robust M (Huber/Tukey), restricted LS, nonlinear LS; HC0–HC3, Newey-West, cluster & bootstrap SEs; 25+ diagnostics (BP/Koenker, White, Glejser, Park, Goldfeld-Quandt, exact Durbin-Watson, Breusch-Godfrey, Ljung-Box, Durbin h, RESET, Chow, CUSUM/CUSUMSQ, JB/SW/K²/AD, VIF & Belsley, Cook/DFFITS/DFBETAS); Wald/LR/LM; elasticities & marginal effects (delta method); journal-style multi-model tables; bilingual interpretation; policy brief + what-if; methodology paragraph with APA references; Excel / Word / LaTeX export and reproducible Python / R / Stata code. Validated against statsmodels (`tests/test_regression.py`) and against R — the exported R code is executed and must reproduce every estimate, SE and diagnostic (`tests/test_r_crosscheck.py`, skipped if R is absent). A self-checking Stata do-file is in `docs/validation/stata_check.do` (regenerate with `python tools/make_stata_check.py`).
- ✅ **Econometrics Lab v1.5 (catalogue §1.2, §1.4, §1.5):** IV — 2SLS, LIML, Fuller, efficient GMM with first-stage diagnostics, Cragg-Donald / Stock-Yogo, Anderson-Rubin, Sargan / Basmann / Hansen J, Durbin / Wu-Hausman; systems — identification, ILS, 2SLS, 3SLS, SUR / iterated SUR; qualitative response — LPM, logit, probit, cloglog, multinomial logit (IIA), ordered logit / probit (Brant); censored & selection — Tobit, truncated, Heckman (two-step / ML), Cragg and double hurdle, fractional response; count — Poisson, NB2, ZIP / ZINB, hurdle, PPML; survival — Kaplan-Meier, log-rank, Cox (Schoenfeld test, Harrell C), parametric AFT, discrete-time hazard. Average marginal effects and policy scenarios for every model; validated against R (`tests/test_r_crosscheck_v15.py`), linearmodels and lifelines (`tests/test_v15.py`).
- ✅ **Econometrics Lab v1.6 (catalogue §1.7):** univariate time series — series preparation (panel filters, logs, period detection), STL / classical decomposition, HP / Baxter-King / Christiano-Fitzgerald filters; unit roots — ADF, Phillips-Perron, KPSS, DF-GLS, Ng-Perron, Zivot-Andrews, seasonal HEGY and an automatic I(0)/I(1)/I(2) strategy; Box-Jenkins — ACF/PACF, automatic order search (AIC/AICc/BIC), exact-ML ARMA / ARIMA / SARIMA, residual diagnostics and inverse roots, forecasts with fan charts (log back-transform), hold-out evaluation with Diebold-Mariano; long memory — GPH, local Whittle, ARFIMA (Whittle). Validated against R urca / uroot / fracdiff / arima / forecast (`tests/test_r_crosscheck_ts.py`) and `tests/test_ts.py`; Stata checks added to `docs/validation/stata_check.do`.
- ✅ **Econometrics Lab v1.7 (catalogue §1.8, §1.9):** VAR (lag selection, stability, portmanteau / LM / Edgerton-Shukur / multivariate JB and ARCH, Granger, instantaneous and Toda-Yamamoto causality, orthogonalised and generalised IRF with bootstrap bands, FEVD, forecasts); structural VAR (A / B / AB by scoring ML, Blanchard-Quah); cointegration (Engle-Granger + ECM, Johansen with the five deterministic cases and simulated p-values, Gregory-Hansen, FMOLS / DOLS / CCR); VECM (β, α, Γ, β and weak-exogeneity LR tests, levels IRF); ARDL bounds testing (five cases, simulated asymptotic and finite-sample critical values, long-run multipliers, restricted ECM, CUSUM), NARDL with asymmetry tests and dynamic multipliers, QARDL; volatility — ARCH, GARCH, GARCH-M, GJR / TGARCH, EGARCH with normal / t / GED / skew-t errors, robust SEs, news impact, VaR / ES backtests, and CCC / DCC / BEKK with the Engle-Sheppard test and hedge ratios. Validated against R vars, urca, cointReg, ARDL, quantreg, fGarch (`tests/test_r_crosscheck_v17.py`) and the Python arch package; Stata checks added to `docs/validation/stata_check.do`.
- ✅ **Econometrics Lab v1.8 (catalogue §1.15 — panel data):** pooled, one- and two-way FE, Swamy-Arora RE, between, FD and FGLS; F, Breusch-Pagan / Honda, Hausman and robust (Mundlak) Hausman, Pesaran CD / LM / scaled LM, Wooldridge serial correlation, modified Wald, Pesaran-Yamagata slope homogeneity; cluster, Driscoll-Kraay and PCSE standard errors; panel unit roots (LLC, IPS, Maddala-Wu, Choi, Hadri, CIPS) and cointegration (Kao, Pedroni, Westerlund); difference and system GMM (Arellano-Bond / Blundell-Bond, Windmeijer, Hansen, AR(1)/AR(2), collapse, long-run effects); panel ARDL (PMG, MG, DFE with Hausman tests); MG / CCE-MG / CCE pooled, interactive fixed effects (Bai), Hansen panel threshold with bootstrap, panel VAR with IRFs; Dumitrescu-Hurlin causality. Validated against R plm / pgmm (`tests/test_r_crosscheck_v18.py`); Stata checks (xtreg, xtgls, xtabond2) added to `docs/validation/stata_check.do`.
- ✅ **Forecasting Studio v1.9 (catalogue §3.1–3.4, §3.6):** a new wing with an automatic model horse-race (rolling-origin backtests, MASE / RMSE ranking, Diebold-Mariano tests, combination of the top three); benchmarks, ETS (R forecast::ets conventions), theta, ARIMA / SARIMAX with automatic order selection, structural state-space models, BSTS (Gibbs sampler) and growth curves; nowcasting with bridge equations, MIDAS (U-MIDAS, exponential Almon, beta, Almon) and a mixed-frequency dynamic factor model; Bayesian VAR (Minnesota / NIW prior with marginal-likelihood λ) and local projections; HAR-RV, GARCH / EWMA / historical-simulation VaR backtests (Kupiec, Christoffersen) and volatility-forecast comparison (QLIKE, Mincer-Zarnowitz); random forest, gradient boosting, LightGBM, SVR with conformal intervals and a Prophet-style model; forecast combinations (inverse-MSE, Bates-Granger, Granger-Ramanathan); fan charts and scenario forecasts for decision-makers. Validated against R forecast and stats::nls (`tests/test_r_crosscheck_v19.py`), the R BVAR package and independent base-R implementations of MIDAS, bridge equations and local projections (`tests/test_r_crosscheck_extra.py`); XGBoost, CatBoost and Meta's Prophet are integrated (machine-learning tab and horse-race); Stata checks added to `docs/validation/stata_check.do`.
- ✅ **Applied Economics Lab v1.10 (catalogue §2.7–2.8):** a new wing with production functions (Cobb-Douglas, translog, CES, generalized Leontief, quadratic, transcendental, Leontief) and their economics (elasticities, RTS, Allen / Morishima substitution, stages of production, isoquants); yield response with the economic optimum rate; optimal input use (VMP = price); cubic and long-run cost, scale and scope economies; translog cost and profit systems by restricted iterated SUR; stochastic frontiers (half-normal, truncated, exponential, Battese-Coelli 1995 determinants, Battese-Coelli 1992 panel), meta-frontier, DEA and Malmquist; Olley-Pakes / Levinsohn-Petrin / ACF and Törnqvist / Fisher productivity; Nerlove supply response and cobweb; demand, Engel curves, LES, LA-AIDS, AIDS, QUAIDS and Rotterdam with exact welfare measures; consumption functions. Validated against R nls, systemfit and lpSolve (`tests/test_r_crosscheck_v110.py`) and independently coded R likelihoods for ALS, exponential, Battese-Coelli 1995 and 1992 frontiers (`tests/test_r_crosscheck_extra.py`); Stata checks (frontier, xtfrontier, quaids, prodest) added to `docs/validation/stata_check.do`.
- ✅ **Impact, Spatial & Climate Lab v1.11 (catalogue §1.14, §1.16, §1.20, §1.26):** a new wing with quantile regression (quantile-process plots against OLS, journal tables, nid / iid / kernel / bootstrap SEs, Koenker-Bassett slope-equality tests, panel MMQR, cross-quantilogram); spatial econometrics (k-nearest / distance-band / inverse-distance weights, Moran's I and Geary's C, LISA cluster maps, LM and robust LM tests, OLS / SLX / SAR / SEM / SDM / SDEM / SAC by maximum likelihood with LeSage-Pace direct and spillover impacts and a spillover simulator, GWR with AICc bandwidth and local-coefficient maps, fixed-effects spatial panels); policy evaluation (RCTs with Neyman and Lin estimators, balance and heterogeneity, IV / LATE, 2×2 DiD, TWFE event studies, Callaway-Sant'Anna ATT(g,t) with all aggregations, Sun-Abraham, Goodman-Bacon decomposition, synthetic control with placebo inference, synthetic DiD, sharp and fuzzy RDD via rdrobust / rddensity, propensity-score matching, IPW and AIPW with balance and overlap diagnostics, cost-benefit scale-up simulations); climate economics (degree days and temperature bins from daily weather, GDD/KDD, bin and quadratic temperature-yield panels with warming scenarios, Ricardian analysis, Burke-Hsiang-Miguel damages with projections, an illustrative social cost of carbon, STIRPAT with ridge, emission projections, EKC turning points with delta and Fieller intervals, Tapio decoupling and LMDI Kaya decomposition). Validated against R quantreg, spdep, spatialreg, did, fixest, ivreg, MatchIt, WeightIt and Synth, PySAL mgwr (`tests/test_r_crosscheck_v111.py`) and `tests/test_v111.py`; Stata checks (qreg, xtqreg, spregress, ivregress, csdid, teffects, rdrobust, sdid, reghdfe) added to `docs/validation/stata_check.do`.
- ✅ **Report Studio, AI Research Assistant and Decision Dashboard v1.12 (catalogue §8):** every analysis that offers a Word report in any wing is captured automatically (tables, charts, interpretations, references); the Report Studio assembles selected results into one report — title page, abstract, numbered sections, APA / journal tables and figures, a merged reference list — and exports Word, PDF (Arabic shaped with HarfBuzz), LaTeX (zip with figures), interactive HTML and Markdown, right-to-left or left-to-right. The AI assistant (Claude via the Anthropic API when `ANTHROPIC_API_KEY` is set; an offline mode otherwise) recommends models from the data structure and research goal, drafts methodology / results / discussion / abstracts / policy briefs only from computed results with a number checker that flags any figure not found in them, and answers methodological questions in Arabic from the platform's methodology library. The decision dashboard shows key findings in plain language, KPI cards, early-warning traffic lights (z-score, percentile, real-time HP gap, fixed thresholds) with a composite index, the Kaminsky-Lizondo-Reinhart signals approach, forecast-based breach probabilities and what-if scenarios. Tests: `tests/test_v112.py`.
- ✅ **v1.12.1 — multi-provider AI:** the assistant works with Claude, ChatGPT, Gemini (free tier), Groq and OpenRouter (free models) or any OpenAI-compatible endpoint (DeepSeek, Mistral, a local Ollama); researchers choose the provider and model (live model list or any ID) and may use their own key (session only), otherwise the platform key is used under an optional access code, daily per-session and platform-wide limits and low-cost models only. Setup guide: [docs/AI_SETUP.md](docs/AI_SETUP.md); secrets template: `.streamlit/secrets.toml.example`. Tests: `tests/test_ai_providers.py`.
- ✅ **v1.12.2 — research writing workspace:** draft the introduction, problem and objectives, literature review, theoretical framework, conceptual model and hypotheses, methodology, discussion or conclusions in a conversation with any configured AI model, grounded only in the sources the researcher pastes or uploads (PDF, Word, BibTeX, text) and optionally the computed results; the model writes “[reference needed]” instead of inventing references, every in-text citation is checked against the supplied sources, and drafts go into the Report Studio with their references (offline: structured outlines). Tests: `tests/test_writing.py`.
- ✅ **v1.12.3 — free AI conversation:** an open chat with the configured model (a free Gemini or Groq key is enough) that answers from its own knowledge, with optional context (dataset structure, session results, writing draft), Crossref verification of any reference in an answer (verified / partial / not found, with DOI), and export / add-to-report / send-to-writing actions. Tests: `tests/test_free_chat.py`.
- ✅ **v1.13 — deep-learning forecasting and integrated assessment models (catalogue §3.5, §2.6):** a deep-learning tab in the Forecasting Studio with MLP, RNN, LSTM, GRU, Bi-LSTM, N-BEATS (generic and interpretable), N-HiTS, DeepAR, an echo state network, PatchTST, a TFT-style attention LSTM and the hybrid ARIMA–ANN and GARCH–LSTM, all trained on the platform's own reverse-mode autodiff (no PyTorch needed on the free tier) with early stopping, deep ensembles, split-conformal intervals, learning curves, attention maps and N-BEATS trend/seasonal components; foundation models (Chronos, TimesFM when installed locally; TimeGPT with the researcher's Nixtla key). A new integrated-assessment tab in the Impact & Climate Lab with the full DICE-2016R2 (189-control optimum by L-BFGS-B with exact gradients, SCC from shadow prices and by the pulse method, BAU / optimal / 2 °C / 1.5 °C / Stern / carbon-price scenarios, sensitivity and Monte Carlo), RICE-2010 (12 regions with sea-level rise, cooperative optimum, harmonised carbon prices and coalitions, regional SCC) and PAGE09 (8 regions, four gases, impacts with adaptation and discontinuity, equity weighting, policies A/B, SCC and Monte Carlo). Validated against PyTorch layer by layer (`tests/test_deep.py`), the DICE-2016R2 GAMS output and MimiDICE2016R2 SCC file, the RICE-2010 and PAGE09 Excel outputs (`tests/test_iam.py`).
- ✅ **v1.13.1 — Chronos, TimesFM, Informer and Autoformer:** Chronos-Bolt (tiny / mini / small / base) and TimesFM 2.5 run on the hosted platform without PyTorch — NumPy re-implementations load the official Hugging Face weights (safetensors) once and reproduce the official forecasts, including Chronos's long-horizon quantile heuristic and TimesFM's autoregressive decoding, flip invariance and continuous quantile head; Informer (ProbSparse attention, distilling, generative decoder) and Autoformer (FFT auto-correlation, progressive decomposition) are trainable networks in the deep-learning tab. Each is checked against the official PyTorch code with identical weights (`tests/test_foundation.py`, fixtures from `tools/make_v113_fixtures.py`).
- Strategic plan: see [ROADMAP.md](ROADMAP.md) · Full model catalogue: [docs/MODEL_CATALOG.md](docs/MODEL_CATALOG.md)
- ✅ **v1.14 — global Data Hub, phase 1 (economy, trade, finance, carbon):** live connectors with caching for every country, all delivering one tidy layout (source · indicator · ISO3 country · frequency · period · value) with an APA citation: the World Bank API (all ~70 databases and ~29,000 indicators, annual / quarterly / monthly), IMF DataMapper (WEO with projections flagged), DBnomics (80+ official providers, daily to annual), SDMX agencies (OECD, Eurostat, ECB, BIS, ILO, IMF, UNICEF), FRED, UN Comtrade (HS products, bilateral, annual / monthly; public preview without a key), WITS trade indicators and tariffs, an importer for files exported from Trade Map (which has no public API) and Our World in Data carbon and energy. A unified search across sources, country groups (continents, G20, BRICS, EU, OECD, Arab League, GCC, ASEAN, LDCs, SIDS…) with Arabic names, frequency conversion, panel layout, a data-quality report, quick charts, Excel/CSV export and a connection test. Saved datasets carry their citations into the Data Basket and the reports (`tests/test_data_hub.py`).
- ✅ **v1.14.2 — Data Hub phase 2 (agriculture, climate, electricity):** FAOSTAT for 245+ countries since 1961 — every domain from FAO's public bulk files without an account (downloaded once, kept as a compact Parquet copy, queries in under a second), or through the FAOSTAT API with the researcher's free account; climate for countries, first-level regions (3,776 governorates / provinces / states, with names) and points — World Bank Climate Change Knowledge Portal (ERA5 1950–present, CRU TS since 1901, CMIP6 ensemble median / p10 / p90 under SSP1-2.6 … SSP5-8.5 to 2100), NASA POWER agro-climatology (daily / monthly since 1981), Open-Meteo ERA5 daily weather since 1940 (with FAO-56 ET₀) and CMIP6 HighResMIP daily projections to 2050; Ember electricity generation, capacity, demand and power-sector emissions (yearly / monthly). Parsers checked on real provider snapshots (`tests/fixtures/v114`).
- ✅ **v1.14.3 — chart legends:** every chart's horizontal legend now sits at the bottom edge of the figure, below the x-axis title and the source note, instead of on the axis labels (where a click on it hid series by accident); applied once to every chart through the platform's plotly wrapper, so exports and reports get it too. Two duplicate widget keys fixed (RICE coalition vs. RD covariates in the Impact lab; structural VAR vs. survival in the Econometrics lab).
- ✅ **v1.15 — Design & Analysis of Experiments wing:** design advisor; randomized field plans with field books and replicate numbers from power; CRD, RCBD, Latin square, factorials in CRD / RCBD, split plot (CRD and RCBD), split-split plot, strip plot, nested designs and combined analysis over locations / seasons (Bartlett homogeneity, environments random or fixed), each with its error strata; mean separation letters with LSD (and Bonferroni), Tukey-Kramer, Duncan, SNK, Scheffé and Dunnett; thesis two-way tables with letters, simple effects, split-plot standard errors of differences (Gomez & Gomez); orthogonal polynomial and custom contrasts; Shapiro-Wilk, Bartlett, Brown-Forsythe and Tukey non-additivity checks, CVs, transformations, non-parametric alternatives and ANCOVA; methodology, references, interpretation, Excel / Word and R / Python / Stata code. Validated against R (agricolae, aov with Error strata, multcomp) in `tests/test_doe.py`.
- ✅ **v1.15.1 — response surfaces, screening designs, variety stability and incomplete blocks** (four more tabs in the Experiments wing): central composite and Box-Behnken designs with lack of fit, canonical analysis, contour / 3-D surfaces, steepest ascent and ridge paths, and multi-response optimisation by desirability; fractional factorials 2^(k−p) with generators, resolution and the full alias structure, Plackett-Burman designs, Taguchi arrays (L4–L27) with signal-to-noise ratios, and Lenth effects with half-normal and Pareto plots; BIB, lattice, α (Patterson-Williams) and augmented designs, generated and analysed intra-block with adjusted means, the design's standard errors of a difference and its efficiency factor; and stability across environments — Eberhart-Russell, Finlay-Wilkinson, Shukla, Wricke, AMMI with Gollob degrees of freedom and AMMI1 / AMMI2 biplots, GGE which-won-where and mean-vs-stability biplots, Huehn / Nassar-Huehn / Kang non-parametric measures and a consensus ranking. Validated against R (`rsm`, `agricolae`) in `tests/test_rsm.py`, `tests/test_gxe.py` and `tests/test_ibd.py`.
- ✅ **v1.16 — Social & Psychological Statistics wing:** reliability (Cronbach's alpha with its standard error, Feldt confidence interval and alpha-if-item-deleted table, McDonald's omega, Guttman's λ1–λ6 and the split-half family with Spearman-Brown, KR-20/21, test-retest, the intraclass correlation in all six Shrout-Fleiss forms with confidence limits, the standard error of measurement and the minimal detectable change, and reliability per dimension); agreement among judges (percent agreement, Cohen's kappa unweighted and with linear or quadratic weights, Fleiss' kappa with per-category kappas, Krippendorff's alpha at all four levels of measurement with missing judgements allowed, and Kendall's W); content validity (Lawshe's CVR against the exact binomial critical values of Ayre & Scally, I-CVI, S-CVI/Ave, S-CVI/UA, the modified kappa and Aiken's V with its score interval); construct and criterion validity (corrected item-dimension and item-total correlations, the extreme-groups 27% test with Cohen's d, concurrent and predictive correlations with the correction for attenuation, and AVE, CR, Fornell-Larcker and HTMT); item analysis (difficulty and discrimination, the point-biserial and biserial correlations, the guessing correction, Ebel-Frisbie verdicts and distractor analysis); item response theory (Rasch, 2PL and 3PL by marginal maximum likelihood over Gauss-Hermite quadrature, EAP and ML ability estimates, item characteristic curves, item and test information, infit/outfit and person separation); and norms (z, T, percentile, stanine, decile, normalised and IQ-type scores, a conversion table for every raw score, and cut scores by standard deviations or percentiles). Validated against R (`psych`, `irr`, `ltm`), the published Ayre & Scally critical-value table and Krippendorff's own worked example in `tests/test_psychometrics.py`.
- ✅ **v1.16.1 — factor analysis, clustering and the PROCESS family** (same wing): factorability (Kaiser-Meyer-Olkin overall and per variable, Bartlett's test of sphericity); the number of factors from eigenvalues, the scree plot with optimal coordinates and the acceleration factor, Horn's parallel analysis on simulated and resampled data, and Velicer's minimum average partial, all in one table; extraction by principal components or by common-factor analysis with minimum residuals, maximum likelihood or iterated principal axis; rotation by the Jennrich gradient-projection algorithm — varimax, quartimax, equamax, parsimax, factor parsimony, bifactor, oblimin, quartimin, geomin, bentler, simplimax and promax; model fit with the residual matrix, RMSR, the Bartlett-corrected chi-square, TLI and RMSEA with its interval. Confirmatory factor analysis from a lavaan-style model (including fixed loadings and correlated residuals) by maximum likelihood, with the chi-square, CFI, TLI, NFI, RFI, IFI, GFI, AGFI, RMSEA with its 90% interval and test of close fit, SRMR, AIC and BIC, standardised loadings with standard errors and Wald tests, factor correlations, per-indicator R², composite reliability and average variance extracted, standardised residuals, modification indices with expected parameter change, and a nested-model comparison. Cluster analysis by k-means, k-medoids (PAM with its build and swap phases) and seven hierarchical linkages on five distance measures, with the dendrogram, merge table, cophenetic correlation, per-case silhouettes, the Caliński-Harabasz and Davies-Bouldin indices, the elbow, cluster profiles with a per-variable analysis of variance, and the adjusted Rand index against a known grouping. Mediation (simple, parallel and serial) with percentile and bias-corrected bootstrap intervals, the Sobel, Aroian and Goodman tests and mediator contrasts; moderation with centred product terms, ΔR², simple slopes and the Johnson-Neyman region; and moderated mediation with conditional indirect effects and the index of moderated mediation. Validated against R (`psych`, `GPArotation`, `stats`, `cluster`, `fpc`, `lavaan`) in `tests/test_factor.py`.
- ✅ **v2.0 — Operations Research wing** (linear and integer programming, transportation and assignment, networks and project management): linear programmes written the way a textbook writes them and solved by a tableau simplex that **keeps every tableau** — the entering and leaving variables, the ratios, the pivot — by the two-phase or Big-M method and under Dantzig's or Bland's pivot rule, with the special cases (unbounded, infeasible, multiple optima, degeneracy) each explained rather than merely named; shadow prices with **both one-sided derivatives, so a non-unique shadow price under degeneracy is flagged instead of quietly reported as a single number**; ranging over every right-hand side and every objective coefficient; reduced costs; the dual problem written out with the complementary-slackness table and a check of strong duality; parametric programming that marks where the basis changes; and the graphical method for two variables with the feasible region, its vertices and the iso-profit line. Integer and mixed-integer programming by branch and bound **with the whole search tree** (each node's added restriction, its relaxation, and why it was closed), Gomory fractional cuts derived from the tableau, the price of integrality, and the standard families — knapsack, fixed charge with its linking constraint, set covering, capacitated and uncapacitated facility location. Transportation by north-west corner, least cost and Vogel's approximation, **with the three compared on how far each starts from the optimum and how many MODI iterations it then needs**, then MODI (u-v) showing the potentials, improvement indices, closed loop and θ at every iteration; unbalanced problems with a dummy row or column, degeneracy, prohibited routes, maximisation, transshipment, and assignment by the Hungarian method **with every intermediate matrix** and the line covering justified by Kőnig's theorem. Networks: Dijkstra with its labels at each pass (falling back to Bellman-Ford on a negative arc and detecting a negative cycle), Floyd-Warshall round by round, Prim and Kruskal, Ford-Fulkerson with its augmenting paths and the **minimum cut read off the residual network and verified to equal the flow**, and minimum-cost flow with node prices. Project management: the critical path with total and free float, every path with its length, a Gantt chart, PERT with the probability of finishing by a date **and the same probability for every other path alongside a warning about merge bias**, a Monte Carlo that reports **how often each activity is critical**, crashing as a linear programme over all paths at once with the time-cost curve, and resource loading and levelling within the float. Validated against R (`lpSolve` with `compute.sens`, `lp.transport`, `lp.assign`; `igraph` for shortest paths, spanning trees and maximum flow), against independent HiGHS formulations for the longest path, minimum-cost flow and transshipment, and by exhaustive enumeration for facility location and for the validity of every Gomory cut, in `tests/test_or.py`.

## Project Structure

```
aetheris-research/
├── app.py                     # Main entry point & navigation
├── config/                    # Settings and language dictionary
├── core/
│   ├── memory.py              # Smart Memory (multi-dataset library + active dataset)
│   ├── report_store.py        # v1.12 automatic capture of results for the Report Studio
│   └── utils.py               # i18n helpers, RTL styling, shared widgets
├── data/
│   ├── engines/
│   │   ├── worldbank.py       # World Bank Indicators API (no key)
│   │   └── fred.py            # FRED CSV endpoint (no key)
│   ├── upload.py              # My Data (CSV, Excel, TSV, JSON)
│   ├── global_data.py         # Global Data UI
│   ├── hub_ui.py              # v1.14 Data Hub UI (unified search, one page per source, connection test)
│   ├── hub/                   # v1.14 connectors: World Bank, IMF, DBnomics, SDMX, FRED, Comtrade, WITS, Trade Map, OWID, FAOSTAT, CCKP, NASA POWER, Open-Meteo, Ember + countries/HS/region tables
│   ├── basket.py              # Data Basket UI
│   ├── merge.py               # Dataset merging engine
│   └── samples.py             # Synthetic demo dataset
├── analytics/
│   ├── descriptive.py         # Descriptive statistics engine (pure, tested)
│   ├── descriptive_ui.py      # Descriptive Statistics wing
│   ├── inferential.py         # Hypothesis tests, post-hoc, effect sizes, CIs (pure, tested)
│   ├── inferential_ui.py      # Inferential Statistics wing + Test Advisor
│   ├── power.py               # Power analysis & sample size
│   ├── regression.py          # Regression engine §1.1 (pure, tested)
│   ├── diagnostics.py         # Full diagnostic battery §1.3 (pure, tested)
│   ├── reg_report.py          # Journal tables, elasticities, interpretation, what-if, methodology, code export
│   ├── reg_charts.py          # Residual / influence / CUSUM / effect charts
│   ├── econometrics_ui.py     # Econometrics Lab wing
│   ├── iv.py                  # IV / GMM / systems §1.2 (pure, tested)
│   ├── ldv.py                 # Limited dependent variables §1.4 (pure, tested)
│   ├── count_surv.py          # Count & survival models §1.5 (pure, tested)
│   ├── margins.py             # Average marginal effects & policy scenarios for any model
│   ├── model_report.py        # v1.5 diagnostics, interpretation, methodology, references
│   ├── model_code.py          # v1.5 reproducible Python / R / Stata code
│   ├── model_charts.py        # ROC, probability curves, rootograms, survival curves
│   ├── econ_models_ui.py      # v1.5 Econometrics Lab tabs
│   ├── ts.py                  # Univariate time series & unit roots §1.7 (pure, tested)
│   ├── ts_report.py           # v1.6 interpretation, methodology, Python / R / Stata code
│   ├── ts_ui.py               # v1.6 Time-series tab
│   ├── var.py                 # VAR / SVAR / cointegration / VECM §1.8 (pure, tested)
│   ├── ardl.py                # ARDL bounds, NARDL, QARDL §1.8 (pure, tested)
│   ├── garch.py               # GARCH family and multivariate GARCH §1.9 (pure, tested)
│   ├── mts_report.py          # v1.7 interpretation, methodology, Python / R / Stata code
│   ├── mts_ui.py              # v1.7 tabs: VAR & cointegration, ARDL / NARDL, volatility
│   ├── panel.py               # v1.8 static panel models, tests, robust SEs, unit roots, CIPS, DH, MG / CCE
│   ├── panel_gmm.py           # v1.8 difference / system GMM (pgmm / xtabond2 conventions)
│   ├── panel_adv.py           # v1.8 panel ARDL, cointegration, IFE, threshold, panel VAR
│   ├── panel_report.py        # v1.8 advice, methodology, Python / R / Stata code
│   ├── panel_ui.py            # v1.8 panel-data tab
│   ├── fcst.py                # v1.9 forecasting engines, evaluation, combination, horse-race, VaR
│   ├── nowcast.py             # v1.9 bridge, MIDAS, dynamic factors, BVAR, local projections
│   ├── fcst_report.py         # v1.9 interpretation, methodology, Python / R / Stata code
│   ├── forecast_ui.py         # v1.9 Forecasting Studio wing
│   ├── production.py          # v1.10 production, cost, SUR, frontiers, DEA, Malmquist, TFP
│   ├── demand.py              # v1.10 supply response, demand, Engel, demand systems, welfare, consumption
│   ├── applied_report.py      # v1.10 methodology, references, Python / R / Stata code
│   ├── applied_ui.py          # v1.10 Applied Economics Lab wing
│   ├── quantile.py            # v1.11 quantile regression, slope tests, MMQR, cross-quantilogram
│   ├── spatial.py             # v1.11 weights, Moran / LISA, LM tests, SAR / SEM / SDM / SAC, GWR, spatial panels
│   ├── causal.py              # v1.11 RCT, IV, DiD (CS, SA, Bacon), synthetic control, SDiD, RDD, PSM / IPW / AIPW
│   ├── climate.py             # v1.11 degree days, temperature response, Ricardian, BHM, SCC, STIRPAT, EKC, Tapio, LMDI
│   ├── impact_report.py       # v1.11 methodology, references, Python / R / Stata code
│   ├── impact_ui.py           # v1.11 Impact, Spatial & Climate Lab wing
│   ├── report_studio.py       # v1.12 report assembly; Word / PDF / LaTeX / HTML / Markdown; number checker
│   ├── reports_ui.py          # v1.12 Report Studio wing
│   ├── ai_assistant.py        # v1.12 model advisor, grounded writer, Q&A (any provider or offline)
│   ├── ai_providers.py        # v1.12.1 Claude / ChatGPT / Gemini / Groq / OpenRouter / OpenAI-compatible; key governance
│   ├── ai_settings_ui.py      # v1.12.1 provider, model, own key, access code, usage
│   ├── writing.py             # v1.12.2 grounded research writing: sources, prompts, citation checks, outlines
│   ├── free_chat.py           # v1.12.3 free AI conversation; Crossref verification of references
│   ├── assistant_ui.py        # v1.12 AI Research Assistant wing
│   ├── dashboard.py           # v1.12 KPIs, early-warning signals, KLR signals approach, scenarios
│   ├── dashboard_ui.py        # v1.12 Decision Dashboard wing
│   ├── factor.py              # v1.16.1 factorability, how many factors, PCA / EFA, every standard rotation
│   ├── cfa.py                 # v1.16.1 confirmatory factor analysis by maximum likelihood
│   ├── cluster.py             # v1.16.1 k-means, PAM, hierarchical linkages, silhouettes, validity indices
│   ├── mediation.py           # v1.16.1 mediation, moderation, moderated mediation (PROCESS-style)
│   ├── fa_report.py           # v1.16.1 methodology, references, interpretation, R / Python / Stata code
│   ├── lp.py                  # v2.0 simplex with every tableau, duality, sensitivity, parametric LP
│   ├── milp.py                # v2.0 branch and bound with its tree, Gomory cuts, model families
│   ├── transport.py           # v2.0 transportation (NW / least cost / Vogel + MODI), transshipment, Hungarian
│   ├── network.py             # v2.0 shortest path, MST, max flow, min-cost flow, CPM / PERT, crashing
│   ├── or_report.py           # v2.0 methodology, references, interpretation, R / Python / Stata code
│   ├── or_ui.py               # v2.0 Operations Research wing
│   ├── psychometrics.py       # v1.16 reliability, judges' agreement, content / construct / criterion validity
│   ├── items.py               # v1.16 item analysis, distractors, IRT (Rasch/2PL/3PL), norms and cut scores
│   ├── psy_report.py          # v1.16 methodology, references, interpretation, R / Python / Stata code
│   ├── psy_ui.py              # v1.16 Social & Psychological Statistics wing
│   ├── rsm.py                 # v1.15.1 response surface, fractional factorial, Plackett-Burman, Taguchi
│   ├── gxe.py                 # v1.15.1 stability: Eberhart-Russell, Shukla, Wricke, AMMI, GGE, non-parametric
│   ├── ibd.py                 # v1.15.1 incomplete blocks: BIB, lattice, α-designs, augmented (Federer)
│   ├── doe2_report.py         # v1.15.1 methodology, references, interpretation, R / Python / Stata code
│   ├── doe2_ui.py             # v1.15.1 wing tabs: response surface, screening, stability, incomplete blocks
│   ├── doe.py                 # v1.15 experimental designs: ANOVA with error strata, mean separation (agricolae), contrasts, planning
│   ├── doe_report.py          # v1.15 methodology, references, interpretation, R / Python / Stata code
│   ├── doe_ui.py              # v1.15 Design & Analysis of Experiments wing
│   ├── autograd.py            # v1.13 reverse-mode automatic differentiation on NumPy (+ Adam)
│   ├── deep_fcst.py           # v1.13 LSTM / GRU / N-BEATS / N-HiTS / DeepAR / ESN / PatchTST / TFT-style / hybrids / foundation models
│   ├── deep_tsf.py            # v1.13.1 Informer and Autoformer (matched to the official PyTorch code)
│   ├── foundation_np.py       # v1.13.1 Chronos-Bolt and TimesFM 2.5 in NumPy with the official weights
│   ├── deep_ui.py             # v1.13 deep-learning tab of the Forecasting Studio
│   ├── iam.py                 # v1.13 DICE-2016R2 (optimisation, SCC, scenarios, sensitivity, Monte Carlo)
│   ├── rice.py                # v1.13 RICE-2010 (12 regions, cooperative optimum, carbon prices, regional SCC)
│   ├── page09.py              # v1.13 PAGE09 (deterministic + Monte Carlo, SCC)
│   ├── iam_ui.py              # v1.13 integrated-assessment tab (DICE · RICE · PAGE · SCC comparison)
│   ├── v113_report.py         # v1.13 methodology, references, interpretation and code
│   ├── charts.py              # Academic chart engine (17 chart types)
│   └── chart_builder_ui.py    # Chart Builder
├── tests/                     # Unit tests (pytest)
├── reports/  academy/  community/
├── ROADMAP.md
└── requirements.txt
```

## How to Run (Local)

```bash
pip install -r requirements.txt
streamlit run app.py
```

Run the tests:

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

## Roadmap (summary)

1. ✅ Core structure + bilingual support + Smart Memory
2. ✅ Data Hub (Upload + World Bank + FRED + Data Basket)
3. ✅ Descriptive Statistics
4. ✅ Inferential Statistics + Test Advisor
4b. ✅ Design & Analysis of Experiments (v1.15, v1.15.1) + Social & Psychological Statistics (v1.16, v1.16.1)
5. ⏳ Econometrics Lab (OLS diagnostics, ARDL, panel, VAR, SFA…)
6. 🔄 Operations Research — v2.0 done (LP / MILP, transportation / assignment, networks, projects); DEA, inventory, queueing, decision analysis, game theory to follow
7. ⏳ Report Studio + grounded AI assistant
8. ⏳ Academy (courses, training, certificates) & Community

---

Built with focus on cleanliness, expandability, and professional research experience.

### Optional validation environment
The BVAR cross-check uses the R package `BVAR` from conda-forge; point `AETHERIS_RSCRIPT_BVAR` to that Rscript (default `/opt/mm/renv/bin/Rscript`). Tests are skipped when a reference package is missing.
