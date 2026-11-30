# Reference results for tests/test_doe.py (R 4.3, agricolae 1.3.8, multcomp, car). Run from the repository root:
#   python tools/make_v115_fixtures.py && Rscript tools/v115_fixtures.R
suppressPackageStartupMessages({library(agricolae); library(jsonlite); library(multcomp); library(car)})
D <- "tests/fixtures/v115"
rd <- function(f) read.csv(file.path(D, f), stringsAsFactors = TRUE)
tab <- function(s) { # summary(aov) stratum -> data.frame
  x <- as.data.frame(s[[1]]); x$Source <- trimws(rownames(x)); rownames(x) <- NULL
  names(x) <- c("df", "SS", "MS", "F", "p", "Source"); x }
grp <- function(t) { g <- t$groups; data.frame(trt = rownames(g), mean = g[, 1], groups = as.character(g$groups)) }
stat <- function(t) as.list(t$statistics)
out <- list()

# ---- CRD
d <- rd("crd.csv"); m <- aov(dry_weight_g ~ treatment, d)
out$crd <- list(anova = tab(summary(m)),
  lsd = grp(LSD.test(m, "treatment")), lsd_stat = stat(LSD.test(m, "treatment")),
  bonf = grp(LSD.test(m, "treatment", p.adj = "bonferroni")),
  tukey = grp(HSD.test(m, "treatment")), tukey_stat = stat(HSD.test(m, "treatment")),
  duncan = grp(duncan.test(m, "treatment")), duncan_range = as.list(duncan.test(m, "treatment")$duncan$CriticalRange),
  snk = grp(SNK.test(m, "treatment")), scheffe = grp(scheffe.test(m, "treatment")),
  bartlett = unname(bartlett.test(dry_weight_g ~ treatment, d)$statistic),
  dunnett = { d$treatment <- relevel(d$treatment, "Control"); mm <- aov(dry_weight_g ~ treatment, d)
              s <- summary(glht(mm, linfct = mcp(treatment = "Dunnett"))); list(names = names(s$test$coefficients), p = unname(s$test$pvalues),
              crit = unname(attr(confint(glht(mm, linfct = mcp(treatment = "Dunnett")))$confint, "calpha"))) })
# ---- RCBD (+ non-additivity, polynomial trend)
d <- rd("rcbd.csv"); d$block <- factor(d$block); d$n <- factor(d$n_rate)
m <- aov(grain_yield_t_ha ~ block + n, d)
na <- nonadditivity(d$grain_yield_t_ha, d$block, d$n, df.residual(m), deviance(m) / df.residual(m))
contrasts(d$n) <- contr.poly(6, scores = c(0, 50, 100, 150, 200, 250)); mp <- aov(grain_yield_t_ha ~ block + n, d)
sp <- summary(mp, split = list(n = list(L = 1, Q = 2, C = 3)))
out$rcbd <- list(anova = tab(summary(m)), duncan = grp(duncan.test(m, "n")), lsd = grp(LSD.test(m, "n")),
  nonadd = list(F = unname(na$ANOVA[1, "F value"]), p = unname(na$ANOVA[1, "Pr(>F)"]), SS = unname(na$ANOVA[1, "Sum Sq"])), trend = tab(sp),
  cv = cv.model(m))
# ---- Latin square
d <- rd("latin.csv"); d$row <- factor(d$row); d$column <- factor(d$column); m <- aov(yield_t_ha ~ row + column + irrigation, d)
out$latin <- list(anova = tab(summary(m)), tukey = grp(HSD.test(m, "irrigation")))
# ---- factorial RCBD
d <- rd("factorial.csv"); d$block <- factor(d$block); d$n <- factor(d$n_kg_fed)
m <- aov(seed_yield_t_fed ~ block + variety * n, d)
out$factorial <- list(anova = tab(summary(m)), inter_lsd = grp(LSD.test(m, c("variety", "n"))), var_duncan = grp(duncan.test(m, "variety")))
# ---- split plot RCBD: agricolae sp.plot and aov with Error()
d <- rd("split.csv"); d$block <- factor(d$block)
s <- with(d, sp.plot(block, irrigation, cultivar, grain_yield_t_ha))
a <- as.data.frame(s$ANOVA); a$Source <- trimws(rownames(a))
out$split <- list(anova = setNames(a, c("df", "SS", "MS", "F", "p", "Source")), Ea = s$Ea, Eb = s$Eb, gla = s$gl.a, glb = s$gl.b,
  sub_lsd = grp(with(d, LSD.test(grain_yield_t_ha, cultivar, s$gl.b, s$Eb))),
  main_lsd = grp(with(d, LSD.test(grain_yield_t_ha, irrigation, s$gl.a, s$Ea))),
  inter_lsd = grp(with(d, LSD.test(grain_yield_t_ha, interaction(irrigation, cultivar, sep = ":"), s$gl.b, s$Eb))))
# ---- split plot CRD
d <- rd("split_crd.csv"); d$rep <- factor(d$rep)
m <- aov(y ~ main * sub + Error(main:rep), d); ss <- summary(m)
out$split_crd <- list(main = tab(ss[["Error: main:rep"]]), within = tab(ss[["Error: Within"]]))
# ---- split-split plot
d <- rd("splitsplit.csv"); d$block <- factor(d$block)
s <- with(d, ssp.plot(block, A, B, C, y)); a <- as.data.frame(s$ANOVA); a$Source <- trimws(rownames(a))
out$splitsplit <- list(anova = setNames(a, c("df", "SS", "MS", "F", "p", "Source")), Ea = s$Ea, Eb = s$Eb, Ec = s$Ec)
# ---- strip plot
d <- rd("strip.csv"); d$block <- factor(d$block)
s <- with(d, strip.plot(block, tillage, sowing_date, yield_t_ha)); a <- as.data.frame(s$ANOVA); a$Source <- trimws(rownames(a))
out$strip <- list(anova = setNames(a, c("df", "SS", "MS", "F", "p", "Source")), Ea = s$Ea, Eb = s$Eb, Ec = s$Ec)
# ---- nested
d <- rd("nested.csv"); m <- aov(weaning_kg ~ sire / dam, d); out$nested <- list(anova = tab(summary(m)))
# ---- combined analysis (environment random): treatment tested against E × T
d <- rd("multienv.csv"); d$block <- factor(d$block)
m <- aov(grain_yield_t_ha ~ environment + environment:block + genotype + environment:genotype, d)
out$combined <- list(anova = tab(summary(m)),
  bartlett = { ms <- sapply(split(d, d$environment), function(g) { mm <- aov(grain_yield_t_ha ~ factor(block) + genotype, g); deviance(mm) / df.residual(mm) })
               dfe <- rep(10, length(ms)); N <- sum(dfe); sp <- sum(dfe * ms) / N; k <- length(ms)
               (N * log(sp) - sum(dfe * log(ms))) / (1 + (sum(1 / dfe) - 1 / N) / (3 * (k - 1))) })
# ---- unbalanced one-way
d <- rd("unbalanced.csv"); m <- aov(y ~ trt, d)
out$unbalanced <- list(tukey = grp(HSD.test(m, "trt")), duncan = grp(duncan.test(m, "trt")), lsd = grp(LSD.test(m, "trt")),
  snk = grp(SNK.test(m, "trt")), scheffe = grp(scheffe.test(m, "trt")))
writeLines(toJSON(out, digits = 12, auto_unbox = TRUE, na = "null"), file.path(D, "r_results.json"))
cat("ok\n")
