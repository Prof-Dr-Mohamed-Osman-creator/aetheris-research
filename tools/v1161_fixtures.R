# ==========================================
# Reference fixtures for factor analysis, clustering and mediation (v1.16.1)
# psych 2.4.1 / GPArotation / lavaan 0.6.17 / cluster / fpc
# Rscript tools/v1161_fixtures.R
# ==========================================
suppressPackageStartupMessages({library(psych); library(GPArotation); library(lavaan); library(jsonlite)})
set.seed(20261)
out <- list(); dir.create("tests/fixtures/v1161", showWarnings = FALSE, recursive = TRUE)

# ---------- data: 15 items, 3 correlated factors, 300 cases
n <- 300; k <- 15
g <- rnorm(n)
fs <- lapply(1:3, function(i) 0.55*g + sqrt(1-0.55^2)*rnorm(n))
lam <- c(.80,.76,.72,.68,.64)
X <- do.call(cbind, lapply(1:3, function(i)
  sapply(lam, function(l) l*fs[[i]] + sqrt(1-l^2)*rnorm(n))))
colnames(X) <- paste0(rep(c("A","B","C"), each=5), rep(1:5, 3))
d <- as.data.frame(round(X, 6))
write.csv(d, "tests/fixtures/v1161/items.csv", row.names = FALSE)
R <- cor(d)

out$kmo <- list(MSA = KMO(d)$MSA, MSAi = as.vector(KMO(d)$MSAi))
b <- cortest.bartlett(R, n = n)
out$bartlett <- list(chisq = b$chisq, p = b$p.value, df = b$df, det = det(R))
out$eigen <- list(pc = eigen(R)$values, fa = eigen(R - diag(1 - smc(R)))$values)

# ---------- principal components
for (rot in c("none", "varimax", "promax")) {
  p3 <- principal(d, nfactors = 3, rotate = rot)
  out[[paste0("pca_", rot)]] <- list(loadings = unclass(p3$loadings)[,1:3], communality = as.vector(p3$communality),
                                     uniquenesses = as.vector(p3$uniquenesses), values = p3$values,
                                     Vaccounted = unclass(p3$Vaccounted),
                                     phi = if (!is.null(p3$Phi)) unclass(p3$Phi) else NULL,
                                     complexity = as.vector(p3$complexity))
}

# ---------- exploratory factor analysis
for (fm in c("minres", "ml", "pa")) {
  f3 <- fa(d, nfactors = 3, rotate = "none", fm = fm)
  out[[paste0("efa_", fm)]] <- list(loadings = unclass(f3$loadings)[,1:3],
                                    communality = as.vector(f3$communality),
                                    uniquenesses = as.vector(f3$uniquenesses),
                                    dof = f3$dof, objective = f3$objective, STATISTIC = f3$STATISTIC,
                                    PVAL = f3$PVAL, chi = f3$chi, rms = f3$rms, crms = f3$crms,
                                    TLI = f3$TLI, RMSEA = as.vector(f3$RMSEA), BIC = f3$BIC,
                                    fit = f3$fit, fit.off = f3$fit.off, null.model = f3$null.model,
                                    null.chisq = f3$null.chisq, complexity = as.vector(f3$complexity),
                                    Vaccounted = unclass(f3$Vaccounted))
}
for (rot in c("varimax", "oblimin", "promax", "quartimax", "geominQ", "bentlerQ", "equamax")) {
  f3 <- fa(d, nfactors = 3, rotate = rot, fm = "minres")
  out[[paste0("efa_rot_", rot)]] <- list(loadings = unclass(f3$loadings)[,1:3],
                                         phi = if (!is.null(f3$Phi)) unclass(f3$Phi) else NULL,
                                         communality = as.vector(f3$communality),
                                         Vaccounted = unclass(f3$Vaccounted),
                                         complexity = as.vector(f3$complexity))
}
# raw GPArotation on a fixed loading matrix, so the rotation itself is checked apart from the extraction
A <- unclass(fa(d, nfactors = 3, rotate = "none", fm = "minres")$loadings)[,1:3]
write.csv(A, "tests/fixtures/v1161/unrotated.csv", row.names = FALSE)
out$gpa <- list(
  varimax = unclass(stats::varimax(A)$loadings)[,1:3],
  varimax_nonorm = unclass(stats::varimax(A, normalize = FALSE)$loadings)[,1:3],
  quartimax = unclass(GPArotation::quartimax(A)$loadings)[,1:3],
  equamax = unclass(GPArotation::cfT(A, kappa = 3/(2*15))$loadings)[,1:3],
  parsimax = unclass(GPArotation::cfT(A, kappa = (3-1)/(15+3-2))$loadings)[,1:3],
  oblimin = unclass(GPArotation::oblimin(A)$loadings)[,1:3],
  oblimin_phi = unclass(GPArotation::oblimin(A)$Phi),
  quartimin = unclass(GPArotation::quartimin(A)$loadings)[,1:3],
  geomin = unclass(GPArotation::geominQ(A)$loadings)[,1:3],
  geomin_phi = unclass(GPArotation::geominQ(A)$Phi),
  bentler = unclass(GPArotation::bentlerQ(A)$loadings)[,1:3],
  bentler_phi = unclass(GPArotation::bentlerQ(A)$Phi),
  promax = unclass(stats::promax(A)$loadings)[,1:3])

# ---------- MAP and scree rules
vss <- suppressWarnings(VSS(d, n = 6, rotate = "none", plot = FALSE))
out$map <- list(map = as.vector(vss$map), nfactors = which.min(vss$map))

# ---------- confirmatory factor analysis
mod <- 'A =~ A1 + A2 + A3 + A4 + A5
        B =~ B1 + B2 + B3 + B4 + B5
        C =~ C1 + C2 + C3 + C4 + C5'
fit <- cfa(mod, data = d, std.lv = FALSE)
m <- fitMeasures(fit)
out$cfa <- list(measures = as.list(m[c("chisq","df","pvalue","cfi","tli","nnfi","rmsea","rmsea.ci.lower",
                                       "rmsea.ci.upper","rmsea.pvalue","srmr","gfi","agfi","aic","bic","bic2",
                                       "logl","npar","baseline.chisq","baseline.df","nfi","rfi","ifi","rni")]),
                est = as.data.frame(parameterEstimates(fit, standardized = TRUE))[, c("lhs","op","rhs","est","se","z","pvalue","std.all")])
fit_std <- cfa(mod, data = d, std.lv = TRUE)
out$cfa_std <- list(measures = as.list(fitMeasures(fit_std)[c("chisq","df","cfi","rmsea","srmr")]),
                    est = as.data.frame(parameterEstimates(fit_std, standardized = TRUE))[, c("lhs","op","rhs","est","std.all")])
# a one-factor model, to check the simplest case
fit1 <- cfa('F =~ A1 + A2 + A3 + A4 + A5', data = d)
out$cfa_1f <- list(measures = as.list(fitMeasures(fit1)[c("chisq","df","pvalue","cfi","tli","rmsea","srmr","aic","bic","logl","npar")]),
                   est = as.data.frame(parameterEstimates(fit1, standardized = TRUE))[, c("lhs","op","rhs","est","se","std.all")])

write(toJSON(out, digits = 12, auto_unbox = TRUE, na = "null"), "tests/fixtures/v1161/reference.json")
cat("factor fixtures written\n")

# ---------- modification indices
out$cfa_mi <- as.data.frame(modindices(fit, sort = FALSE)[, c("lhs","op","rhs","mi","epc","sepc.all")])
write(toJSON(out, digits = 12, auto_unbox = TRUE, na = "null"), "tests/fixtures/v1161/reference.json")
cat("modification indices added\n")

# ==========================================================  clustering and mediation
suppressPackageStartupMessages({library(cluster); library(fpc)})
set.seed(20262)
# three well-separated groups in four variables
g <- rep(1:3, each = 40)
cen <- rbind(c(0,0,0,0), c(4,4,0,0), c(0,4,4,0))
Xc <- cen[g, ] + matrix(rnorm(120*4, sd = 0.9), 120, 4)
colnames(Xc) <- paste0("v", 1:4)
cl <- as.data.frame(round(Xc, 6)); cl$group <- paste0("G", g)
write.csv(cl, "tests/fixtures/v1161/clusters.csv", row.names = FALSE)
Z <- scale(as.matrix(cl[,1:4]))

km <- kmeans(Z, centers = 3, nstart = 100)
out$kmeans <- list(tot.withinss = km$tot.withinss, totss = km$totss, betweenss = km$betweenss,
                   withinss = km$withinss[order(km$size)], size = sort(km$size),
                   cluster = as.vector(km$cluster))
D <- dist(Z)
for (mth in c("ward.D2","complete","average","single","centroid","mcquitty","median")) {
  hc <- hclust(D, method = mth)
  out[[paste0("hclust_", gsub("\\\\.", "_", mth))]] <- list(height = hc$height,
    coph = as.numeric(cor(cophenetic(hc), D)), cut3 = as.vector(cutree(hc, 3)),
    sizes = as.vector(sort(table(cutree(hc, 3)))))
}
hc <- hclust(D, method = "ward.D2"); k3 <- cutree(hc, 3)
sil <- silhouette(k3, D)
out$silhouette <- list(avg = mean(sil[, "sil_width"]), widths = as.vector(sil[, "sil_width"]),
                       cluster = as.vector(sil[, "cluster"]), neighbor = as.vector(sil[, "neighbor"]))
out$sil_kmeans <- list(avg = mean(silhouette(km$cluster, D)[, "sil_width"]))
st <- cluster.stats(D, k3)
out$cluster_stats <- list(ch = st$ch, within.ss = st$within.cluster.ss, avg.sil = st$avg.silwidth,
                          dunn = st$dunn, wb.ratio = st$wb.ratio)
pm <- pam(Z, 3)
out$pam <- list(medoids = as.vector(pm$id.med), cluster = as.vector(pm$clustering),
                objective = as.vector(pm$objective), avg.sil = pm$silinfo$avg.width)

# ---------- mediation and moderation
set.seed(20263)
nm <- 250
Xv <- rnorm(nm); Wv <- rnorm(nm)
Mv <- 0.55*Xv + rnorm(nm, sd = 0.8)
M2 <- 0.40*Xv + 0.25*Mv + rnorm(nm, sd = 0.85)
Yv <- 0.30*Xv + 0.45*Mv + 0.20*M2 + 0.35*Xv*Wv + rnorm(nm, sd = 0.9)
Cv <- rnorm(nm)
md <- data.frame(X = round(Xv,6), M = round(Mv,6), M2 = round(M2,6), Y = round(Yv,6),
                 W = round(Wv,6), CV = round(Cv,6))
write.csv(md, "tests/fixtures/v1161/mediation.csv", row.names = FALSE)
fa_ <- lm(M ~ X, data = md); fb_ <- lm(Y ~ X + M, data = md); fc_ <- lm(Y ~ X, data = md)
out$med_simple <- list(a = coef(fa_)[2], a_se = summary(fa_)$coef[2,2],
                       b = coef(fb_)[3], b_se = summary(fb_)$coef[3,2],
                       cprime = coef(fb_)[2], cprime_se = summary(fb_)$coef[2,2],
                       c = coef(fc_)[2], c_se = summary(fc_)$coef[2,2],
                       indirect = coef(fa_)[2]*coef(fb_)[3],
                       sobel_se = sqrt(coef(fb_)[3]^2*summary(fa_)$coef[2,2]^2 +
                                       coef(fa_)[2]^2*summary(fb_)$coef[3,2]^2),
                       r2_m = summary(fa_)$r.squared, r2_y = summary(fb_)$r.squared)
fp <- lm(Y ~ X + M + M2, data = md); fp2 <- lm(M2 ~ X, data = md)
out$med_parallel <- list(a1 = coef(fa_)[2], a2 = coef(fp2)[2], b1 = coef(fp)[3], b2 = coef(fp)[4],
                         ind1 = coef(fa_)[2]*coef(fp)[3], ind2 = coef(fp2)[2]*coef(fp)[4],
                         cprime = coef(fp)[2])
# with a covariate
fac <- lm(M ~ X + CV, data = md); fbc <- lm(Y ~ X + M + CV, data = md)
out$med_cov <- list(a = coef(fac)[2], b = coef(fbc)[3], cprime = coef(fbc)[2],
                    indirect = coef(fac)[2]*coef(fbc)[3])
# lavaan with the delta-method standard error of the indirect effect
library(lavaan)
lf <- sem('M ~ a*X
           Y ~ cp*X + b*M
           ind := a*b
           tot := cp + a*b', data = md, fixed.x = TRUE)
pe <- parameterEstimates(lf)
out$med_lavaan <- as.data.frame(pe[pe$label != "", c("label","est","se","z","pvalue")])
# moderation on centred predictors
md$xc <- md$X - mean(md$X); md$wc <- md$W - mean(md$W); md$xw <- md$xc*md$wc
fm <- lm(Y ~ xc + wc + xw, data = md); fr <- lm(Y ~ xc + wc, data = md)
out$mod <- list(coef = as.data.frame(summary(fm)$coef), r2 = summary(fm)$r.squared,
                r2_red = summary(fr)$r.squared, vcov = as.matrix(vcov(fm)), df = fm$df.residual)
sdw <- sd(md$W); mw <- mean(md$W)
out$mod_slopes <- t(sapply(c(-sdw, 0, sdw), function(wc) {
  b <- coef(fm); V <- vcov(fm)
  s <- b[2] + b[4]*wc; se <- sqrt(V[2,2] + 2*wc*V[2,4] + wc^2*V[4,4])
  c(w = wc + mw, slope = s, se = se, t = s/se, p = 2*pt(-abs(s/se), fm$df.residual))
}))
write(toJSON(out, digits = 12, auto_unbox = TRUE, na = "null"), "tests/fixtures/v1161/reference.json")
cat("cluster and mediation fixtures written\n")
