# ==========================================
# Reference fixtures for the social and psychological statistics wing (v1.16)
# psych 2.4.1 / irr 0.85 / lavaan 0.6.17
# Rscript tools/v116_fixtures.R
# ==========================================
suppressPackageStartupMessages({library(psych); library(irr); library(jsonlite)})
set.seed(2026)
out <- list(); dir.create("tests/fixtures/v116", showWarnings = FALSE, recursive = TRUE)

# ---------- data: a 10-item attitude scale, 120 respondents, 5-point Likert, two dimensions
n <- 120; k <- 10
f1 <- rnorm(n); f2 <- rnorm(n)
load1 <- c(.75,.70,.66,.62,.58, 0,0,0,0,0)
load2 <- c(0,0,0,0,0, .72,.68,.64,.60,.55)
Z <- sapply(1:k, function(j) load1[j]*f1 + load2[j]*f2 + rnorm(n, sd = sqrt(1-load1[j]^2-load2[j]^2)))
X <- round(pmin(pmax(Z*0.9 + 3, 1), 5))
colnames(X) <- paste0("Q", 1:k)
scale <- as.data.frame(X)
write.csv(scale, "tests/fixtures/v116/scale.csv", row.names = FALSE)

a <- alpha(scale, check.keys = FALSE, warnings = FALSE)
out$alpha <- list(total = as.list(a$total), drop = as.data.frame(a$alpha.drop),
                  items = as.data.frame(a$item.stats),
                  ci = unlist(alpha.ci(a$total$raw_alpha, n.obs = n, n.var = k)[c("lower.ci","upper.ci")]))
sh <- splitHalf(scale, check.keys = FALSE)
out$splithalf <- as.list(unlist(sh[c("maxrb","minrb","av.r","alpha","lambda2","lambda6","meanr")]))
g <- suppressWarnings(guttman(scale))
out$guttman <- list(lambda1 = g$lambda.1, lambda2 = g$lambda.2, lambda3 = g$lambda.3,
                    lambda5 = g$lambda.5, lambda6 = g$lambda.6)
om <- suppressWarnings(omega(scale, nfactors = 1, plot = FALSE, flip = FALSE))
out$omega <- list(omega_tot = om$omega.tot, alpha = om$alpha, loadings = as.vector(om$schmid$sl[,1]),
                  omega_model = sum(om$schmid$sl[,1])^2/(sum(om$schmid$sl[,1])^2 + sum(1-om$schmid$sl[,1]^2)))
om1 <- suppressWarnings(fa(scale, nfactors = 1, fm = "minres", rotate = "none"))
out$fa1 <- list(loadings = as.vector(om1$loadings[,1]), communality = as.vector(om1$communality))

# dimension-level alpha
out$alpha_d1 <- as.list(alpha(scale[,1:5], check.keys = FALSE, warnings = FALSE)$total)
out$alpha_d2 <- as.list(alpha(scale[,6:10], check.keys = FALSE, warnings = FALSE)$total)

# ---------- KR-20 / KR-21 : dichotomous achievement test, 25 items, 150 examinees
ni <- 25; ne <- 150
theta <- rnorm(ne); b <- seq(-1.6, 1.6, length.out = ni)
P <- t(sapply(theta, function(t) 1/(1+exp(-(1.4*(t-b))))))
R01 <- (matrix(runif(ne*ni), ne, ni) < P) * 1
colnames(R01) <- paste0("I", 1:ni)
test <- as.data.frame(R01)
write.csv(test, "tests/fixtures/v116/test01.csv", row.names = FALSE)
at <- alpha(test, check.keys = FALSE, warnings = FALSE)
tot <- rowSums(test); p <- colMeans(test); vt <- var(tot)
out$kr <- list(kr20 = at$total$raw_alpha,
               kr21 = (ni/(ni-1))*(1 - mean(tot)*(ni-mean(tot))/(ni*vt)),
               sem = sd(tot)*sqrt(1-at$total$raw_alpha), variance = vt, mean = mean(tot))
# item difficulty / discrimination against the upper-lower 27 percent
ord <- order(tot); g <- round(0.27*ne)
lo <- ord[1:g]; hi <- ord[(ne-g+1):ne]
out$items01 <- list(p = as.vector(p), D = as.vector(colMeans(test[hi,]) - colMeans(test[lo,])),
                    rpb = as.vector(sapply(1:ni, function(j) cor(test[,j], tot - test[,j]))),
                    group = g)

# ---------- ICC : 30 subjects x 4 raters
icc_d <- as.data.frame(matrix(round(rnorm(120, 5, 1.5), 2), 30, 4))
colnames(icc_d) <- paste0("R", 1:4)
write.csv(icc_d, "tests/fixtures/v116/icc.csv", row.names = FALSE)
out$icc <- as.data.frame(ICC(icc_d, lmer = FALSE)$results)
out$icc_irr <- as.list(unlist(lapply(
  list(a1 = icc(icc_d, "oneway", "agreement", "single"), c2 = icc(icc_d, "twoway", "consistency", "single"),
       a2 = icc(icc_d, "twoway", "agreement", "single"), a1k = icc(icc_d, "oneway", "agreement", "average"),
       c2k = icc(icc_d, "twoway", "consistency", "average"), a2k = icc(icc_d, "twoway", "agreement", "average")),
  function(z) c(value = z$value, lbound = z$lbound, ubound = z$ubound, Fvalue = z$Fvalue, p = z$p.value))))

# ---------- agreement: judges rating 40 items on a 1-4 relevance scale
nj <- 8; ni2 <- 40
sev <- round(pmin(pmax(rnorm(ni2, 3.2, 0.7), 1), 4))
J <- t(sapply(sev, function(s) round(pmin(pmax(rnorm(nj, s, 0.55), 1), 4))))
colnames(J) <- paste0("J", 1:nj); rownames(J) <- paste0("Item", 1:ni2)
judges <- as.data.frame(J)
write.csv(judges, "tests/fixtures/v116/judges.csv", row.names = TRUE)
out$kappa2 <- list(
  unweighted = as.list(unlist(kappa2(judges[,1:2])[c("value","statistic","p.value","subjects","raters")])),
  linear = as.list(unlist(kappa2(judges[,1:2], weight = "equal")[c("value","statistic","p.value")])),
  squared = as.list(unlist(kappa2(judges[,1:2], weight = "squared")[c("value","statistic","p.value")])))
kf <- kappam.fleiss(judges)
out$fleiss <- as.list(unlist(kf[c("value","statistic","p.value","subjects","raters")]))
out$fleiss_cat <- as.vector(kappam.fleiss(judges, detail = TRUE)$detail[,"Kappa"])
out$kripp <- list(nominal = kripp.alpha(t(as.matrix(judges)), method = "nominal")$value,
                  ordinal = kripp.alpha(t(as.matrix(judges)), method = "ordinal")$value,
                  interval = kripp.alpha(t(as.matrix(judges)), method = "interval")$value,
                  ratio = kripp.alpha(t(as.matrix(judges)), method = "ratio")$value)
out$kendall <- as.list(unlist(kendall(judges, correct = TRUE)[c("value","statistic","p.value","subjects","raters")]))
out$kendall_nc <- as.list(unlist(kendall(judges, correct = FALSE)[c("value","statistic")]))
out$agree <- as.list(unlist(agree(judges)[c("value","subjects","raters")]))
out$agree_tol <- agree(judges, tolerance = 1)$value

# ---------- criterion validity
crit <- rowSums(scale) * 0.5 + rnorm(n, 0, 6)
write.csv(data.frame(criterion = crit), "tests/fixtures/v116/criterion.csv", row.names = FALSE)
ct <- cor.test(rowSums(scale), crit)
out$criterion <- list(r = as.numeric(ct$estimate), p = ct$p.value, ci = ct$conf.int,
                      rho = cor(rowSums(scale), crit, method = "spearman"),
                      corrected = as.numeric(ct$estimate) / sqrt(a$total$raw_alpha * 0.90))

# ---------- extreme groups on the Likert scale
tot_s <- rowSums(scale); g2 <- round(0.27*n)
o2 <- order(tot_s); lo2 <- o2[1:g2]; hi2 <- o2[(n-g2+1):n]
eg <- t(sapply(1:k, function(j) {
  tt <- t.test(scale[hi2, j], scale[lo2, j])
  c(upper = mean(scale[hi2, j]), lower = mean(scale[lo2, j]), t = tt$statistic, df = tt$parameter, p = tt$p.value)
}))
out$extreme <- as.data.frame(eg); out$extreme_group <- g2

# ---------- test-retest
retest <- rowSums(scale) + rnorm(n, 0, 2.5)
write.csv(data.frame(retest = retest), "tests/fixtures/v116/retest.csv", row.names = FALSE)
rt <- cor.test(rowSums(scale), retest)
out$retest <- list(r = as.numeric(rt$estimate), p = rt$p.value, ci = rt$conf.int,
                   icc3 = ICC(data.frame(t1 = rowSums(scale), t2 = retest), lmer = FALSE)$results[3, "ICC"],
                   t = as.numeric(t.test(rowSums(scale), retest, paired = TRUE)$statistic))

write(toJSON(out, digits = 12, auto_unbox = TRUE, na = "null"), "tests/fixtures/v116/reference.json")
cat("fixtures written\n")

# ---------- item response theory (ltm): 1PL / Rasch with a free common slope, and 2PL
suppressPackageStartupMessages(library(ltm))
small <- test[, 1:12]
r1 <- rasch(small)
out$irt_1pl <- list(coef = as.data.frame(coef(r1, prob = FALSE, IRT = TRUE)), logLik = as.numeric(logLik(r1)),
                    AIC = AIC(r1), BIC = BIC(r1))
r2 <- ltm(small ~ z1)
out$irt_2pl <- list(coef = as.data.frame(coef(r2, prob = FALSE, IRT = TRUE)), logLik = as.numeric(logLik(r2)),
                    AIC = AIC(r2), BIC = BIC(r2))
out$irt_theta <- as.vector(factor.scores(r2, resp.patterns = small)$score.dat$z1)
write.csv(small, "tests/fixtures/v116/irt12.csv", row.names = FALSE)

write(toJSON(out, digits = 12, auto_unbox = TRUE, na = "null"), "tests/fixtures/v116/reference.json")
cat("fixtures written (with IRT)\n")
