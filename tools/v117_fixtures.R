# ==========================================
# Reference fixtures for structural equation modelling, PLS-SEM and MANOVA (v1.17)
# lavaan 0.6.17 / seminr / car / heplots
# Rscript tools/v117_fixtures.R
# ==========================================
suppressPackageStartupMessages({library(lavaan); library(jsonlite)})
set.seed(20271)
out <- list(); dir.create("tests/fixtures/v117", showWarnings = FALSE, recursive = TRUE)

# ---------- a latent mediation model: 3 latents x 3 indicators, 400 cases
n <- 400
xi  <- rnorm(n)                       # Efficacy
eta1 <- 0.55*xi + rnorm(n, sd = sqrt(1 - 0.55^2))            # Knowledge
eta2 <- 0.30*xi + 0.45*eta1 + rnorm(n, sd = 0.75)            # Adoption
lam <- c(.85, .80, .75)
mk <- function(f, pre) {
  m <- sapply(lam, function(l) l*f + rnorm(n, sd = sqrt(1 - l^2)))
  colnames(m) <- paste0(pre, 1:3); m
}
D <- cbind(mk(xi, "e"), mk(eta1, "k"), mk(eta2, "a"))
d <- as.data.frame(round(D, 6))
# observed variables for the path model
d$X <- round(xi + rnorm(n, sd = .3), 6)
d$M <- round(0.5*d$X + rnorm(n, sd = .9), 6)
d$Y <- round(0.25*d$X + 0.4*d$M + rnorm(n, sd = .9), 6)
d$Z <- round(rnorm(n), 6)
write.csv(d, "tests/fixtures/v117/sem.csv", row.names = FALSE)

keys <- c("chisq","df","pvalue","cfi","tli","nnfi","rmsea","rmsea.ci.lower","rmsea.ci.upper","rmsea.pvalue",
          "srmr","gfi","agfi","aic","bic","bic2","logl","npar","baseline.chisq","baseline.df","nfi","rfi","ifi","rni")
grab <- function(fit) {
  pe <- as.data.frame(parameterEstimates(fit, standardized = TRUE))
  if (!"label" %in% names(pe)) pe$label <- ""
  list(measures = as.list(fitMeasures(fit)[keys]),
       est = pe[, c("lhs","op","rhs","label","est","se","z","pvalue","std.all","std.lv")],
       r2 = as.list(inspect(fit, "r2")))
}

# full latent SEM
m1 <- '
  Eff =~ e1 + e2 + e3
  Kno =~ k1 + k2 + k3
  Ado =~ a1 + a2 + a3
  Kno ~ a1_*Eff
  Ado ~ b_*Kno + cp_*Eff
  ind := a1_*b_
  tot := cp_ + a1_*b_
'
f1 <- sem(m1, data = d)
out$sem_latent <- grab(f1)
out$sem_latent$defined <- as.data.frame(parameterEstimates(f1)[parameterEstimates(f1)$op == ":=",
                                                               c("lhs","est","se","z","pvalue")])
out$sem_latent$mi <- as.data.frame(modindices(f1, sort = FALSE)[, c("lhs","op","rhs","mi","epc","sepc.all")])
out$sem_latent_std <- grab(sem(m1, data = d, std.lv = TRUE))

# the same model with the latents standardised and total effects via lavaan's own syntax
f1b <- sem(m1, data = d, fixed.x = TRUE)
out$sem_latent_fixedx <- as.list(fitMeasures(f1b)[c("chisq","df","npar")])

# path analysis on observed variables
m2 <- 'M ~ a*X
       Y ~ b*M + c*X
       ind := a*b
       tot := c + a*b'
f2 <- sem(m2, data = d)
out$path <- grab(f2)
out$path$defined <- as.data.frame(parameterEstimates(f2)[parameterEstimates(f2)$op == ":=",
                                                         c("lhs","est","se","z","pvalue")])
# path model that is saturated (just-identified)
m3 <- 'M ~ X + Z
       Y ~ M + X + Z'
f3 <- sem(m3, data = d)
out$path_sat <- grab(f3)

# a model mixing a latent and an observed variable
m4 <- '
  Eff =~ e1 + e2 + e3
  M ~ Eff
  Y ~ M + Eff
'
f4 <- sem(m4, data = d)
out$mixed <- grab(f4)

# effect decomposition from lavaan, for checking the (I - B)^-1 algebra
m5 <- 'M ~ a*X
       Y ~ b*M + c*X
       total_x := c + a*b
       indirect_x := a*b'
f5 <- sem(m5, data = d)
out$effects <- as.data.frame(parameterEstimates(f5)[parameterEstimates(f5)$op == ":=",
                                                    c("lhs","est","se","z","pvalue")])
write(toJSON(out, digits = 12, auto_unbox = TRUE, na = "null"), "tests/fixtures/v117/reference.json")
cat("sem fixtures written\n")

# ==========================================================  PLS-SEM (seminr)
suppressPackageStartupMessages(library(seminr))
data(mobi)
write.csv(mobi, "tests/fixtures/v117/mobi.csv", row.names = FALSE)
mm <- constructs(composite("Image", multi_items("IMAG", 1:5)),
                 composite("Expect", multi_items("CUEX", 1:3)),
                 composite("Quality", multi_items("PERQ", 1:7)),
                 composite("Loyal", multi_items("CUSL", 1:3)))
sm_ <- relationships(paths(from = "Image", to = c("Expect", "Quality", "Loyal")),
                     paths(from = "Expect", to = c("Quality", "Loyal")),
                     paths(from = "Quality", to = "Loyal"))
pls <- estimate_pls(data = mobi, measurement_model = mm, structural_model = sm_)
sp <- summary(pls)
out$pls <- list(loadings = unclass(pls$outer_loadings), weights = unclass(pls$outer_weights),
                paths = unclass(pls$path_coef), rsq = as.vector(pls$rSquared["Rsq", ]), rsq_adj = as.vector(pls$rSquared["AdjRsq", ]),
                rsq_names = colnames(pls$rSquared), iterations = pls$iterations,
                reliability = as.data.frame(unclass(sp$reliability)),
                total_effects = unclass(sp$total_effects),
                fsquare = unclass(sp$fSquare),
                paths_tab = as.data.frame(unclass(sp$paths)),
                validity_htmt = unclass(sp$validity$htmt),
                validity_fl = unclass(sp$validity$fl_criteria),
                cross_loadings = unclass(sp$validity$cross_loadings),
                vif = unclass(sp$vif_antecedents))
# a formative (Mode B) construct, to check the regression weights
mmB <- constructs(composite("Image", multi_items("IMAG", 1:5), weights = mode_B),
                  composite("Expect", multi_items("CUEX", 1:3)),
                  composite("Loyal", multi_items("CUSL", 1:3)))
smB <- relationships(paths(from = "Image", to = c("Expect", "Loyal")), paths(from = "Expect", to = "Loyal"))
plsB <- estimate_pls(data = mobi, measurement_model = mmB, structural_model = smB)
out$pls_modeB <- list(loadings = unclass(plsB$outer_loadings), weights = unclass(plsB$outer_weights),
                      paths = unclass(plsB$path_coef), rsq = as.vector(plsB$rSquared["Rsq", ]), rsq_names = colnames(plsB$rSquared))
# the centroid and factorial inner-weighting schemes
# seminr offers the factorial inner-weighting scheme as path_factorial (there is no centroid scheme there)
pc <- estimate_pls(data = mobi, measurement_model = mm, structural_model = sm_, inner_weights = path_factorial)
out$pls_factorial <- list(paths = unclass(pc$path_coef), loadings = unclass(pc$outer_loadings),
                          weights = unclass(pc$outer_weights), rsq = as.vector(pc$rSquared["Rsq", ]),
                          rsq_names = colnames(pc$rSquared))
write(toJSON(out, digits = 12, auto_unbox = TRUE, na = "null"), "tests/fixtures/v117/reference.json")
cat("pls fixtures written\n")

# ==========================================================  MANOVA / MANCOVA
suppressPackageStartupMessages({library(car); library(heplots)})
set.seed(20272)
nm <- 40
grp <- rep(c("control","low","high"), each = nm)
sex <- rep(rep(c("female","male"), each = nm/2), 3)
cov1 <- rnorm(3*nm, 50, 10)
eff <- c(control = 0, low = 0.6, high = 1.3)[grp]
sef <- ifelse(sex == "male", 0.25, 0)
y1 <- 10 + 2.2*eff + 0.9*sef + 0.05*cov1 + rnorm(3*nm, sd = 1.1)
y2 <-  8 + 1.4*eff - 0.6*sef + 0.03*cov1 + rnorm(3*nm, sd = 1.0) + 0.5*y1
y3 <-  5 + 0.4*eff + 1.1*sef + 0.00*cov1 + rnorm(3*nm, sd = 1.2)
mv <- data.frame(y1 = round(y1,6), y2 = round(y2,6), y3 = round(y3,6),
                 group = grp, sex = sex, pretest = round(cov1,6))
write.csv(mv, "tests/fixtures/v117/manova.csv", row.names = FALSE)

# car's own criterion functions, applied to the eigenvalues of SSPE^-1 SSPH, are exactly what it prints
crit <- function(st) {
  eig <- Re(eigen(solve(st$SSPE, st$SSPH), symmetric = FALSE)$values)
  q <- as.numeric(st$df); dfr <- as.numeric(st$df.residual)
  f <- list(Pillai = car:::Pillai, Wilks = car:::Wilks, "Hotelling-Lawley" = car:::HL, Roy = car:::Roy)
  o <- list(SSPH = unclass(st$SSPH), SSPE = unclass(st$SSPE), df = q, df_res = dfr, eig = eig)
  for (nmx in names(f)) {
    v <- f[[nmx]](eig, q, dfr)
    o[[nmx]] <- c(stat = v[1], F = v[2], df1 = v[3], df2 = v[4],
                  p = pf(v[2], v[3], v[4], lower.tail = FALSE))
  }
  o
}
collect <- function(fit, type, terms) {
  a <- Anova(fit, type = type)
  s <- summary(a, test = "Pillai")$multivariate.tests
  out2 <- list()
  for (trm in terms) out2[[trm]] <- crit(s[[trm]])
  out2
}
out$mv_oneway <- collect(lm(cbind(y1,y2,y3) ~ group, data = mv), "III", "group")
out$mv_fact_II  <- collect(lm(cbind(y1,y2,y3) ~ group * sex, data = mv), "II",
                           c("group","sex","group:sex"))
# car's documentation requires sum-to-zero contrasts for a meaningful type III test
old_contr <- options(contrasts = c("contr.sum", "contr.poly"))
out$mv_fact_III <- collect(lm(cbind(y1,y2,y3) ~ group * sex, data = mv), "III",
                           c("group","sex","group:sex"))
out$mv_mancova  <- collect(lm(cbind(y1,y2,y3) ~ group + sex + pretest, data = mv), "III",
                           c("group","sex","pretest"))
options(old_contr)
# univariate follow-ups for the one-way design
uni <- list()
for (dv in c("y1","y2","y3")) {
  ff <- lm(as.formula(paste(dv, "~ group")), data = mv)
  aa <- anova(ff)
  uni[[dv]] <- c(SS = aa$"Sum Sq"[1], df = aa$Df[1], F = aa$"F value"[1], p = aa$"Pr(>F)"[1],
                 SSE = aa$"Sum Sq"[2], dfe = aa$Df[2])
}
out$mv_univariate <- uni
# Box's M
bm <- boxM(mv[, c("y1","y2","y3")], mv$group)
out$boxm <- list(statistic = as.numeric(bm$statistic), df = as.numeric(bm$parameter),
                 p = as.numeric(bm$p.value), logdet = as.vector(bm$logDet))
bm2 <- boxM(mv[, c("y1","y2","y3")], interaction(mv$group, mv$sex))
out$boxm_2f <- list(statistic = as.numeric(bm2$statistic), df = as.numeric(bm2$parameter), p = as.numeric(bm2$p.value))
# Levene per outcome (car, centre = median)
lv <- list()
for (dv in c("y1","y2","y3")) {
  l <- leveneTest(as.formula(paste(dv, "~ group")), data = mv)
  lv[[dv]] <- c(F = l$"F value"[1], df1 = l$Df[1], df2 = l$Df[2], p = l$"Pr(>F)"[1])
}
out$levene <- lv
# Mahalanobis distances
out$mahalanobis <- as.vector(mahalanobis(mv[, c("y1","y2","y3")], colMeans(mv[, c("y1","y2","y3")]),
                                         cov(mv[, c("y1","y2","y3")])))
# canonical discriminant analysis via manova eigenvalues
out$disc_eig <- out$mv_oneway$group$eig
write(toJSON(out, digits = 12, auto_unbox = TRUE, na = "null"), "tests/fixtures/v117/reference.json")
cat("manova fixtures written\n")
