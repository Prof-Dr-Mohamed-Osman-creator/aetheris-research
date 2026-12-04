# ==========================================================
# Aetheris Research - v2.0 reference fixtures
# ==========================================================
# Generates tests/fixtures/v20/{lp,transport,network}.json from R.
#   lpSolve  — the simplex, its duals and both sensitivity ranges; lp.transport; lp.assign
#   igraph   — shortest paths, all-pairs distances, the minimum spanning tree, maximum flow
# Run from the repository root:   Rscript tools/v20_fixtures.R
#
# Note on conventions, asserted in tests/test_or.py:
#   * lpSolve reports +-1e30 for the right-hand-side range of any constraint whose dual is zero. The
#     platform reports the textbook range instead (a <= row with slack can fall by its slack), so the
#     ranging comparison is made on the binding rows of a non-degenerate problem.
#   * Under degeneracy the dual is not unique. lpSolve and HiGHS agree on one of them - the right-hand
#     derivative - and the platform reports that, plus the left-hand derivative beside it.
# ==========================================================

dir.create("tests/fixtures/v20", recursive = TRUE, showWarnings = FALSE)

# ---------------------------------------------------------- linear and integer programming
library(lpSolve)
out <- list()
# 1. product mix (max, all <=)
f <- c(5,4); A <- matrix(c(6,4, 1,2, -1,1), ncol=2, byrow=TRUE); b <- c(24,6,1)
r <- lp("max", f, A, rep("<=",3), b, compute.sens=1)
out$mix <- list(obj=r$objval, x=r$solution, duals=r$duals[1:3],
                dfrom=r$duals.from[1:3], dto=r$duals.to[1:3],
                cfrom=r$sens.coef.from, cto=r$sens.coef.to)
# 2. diet (min, all >=)
f2 <- c(0.6,1.0); A2 <- matrix(c(10,4, 5,5, 2,6), ncol=2, byrow=TRUE); b2 <- c(20,20,12)
r2 <- lp("min", f2, A2, rep(">=",3), b2, compute.sens=1)
out$diet <- list(obj=r2$objval, x=r2$solution, duals=r2$duals[1:3],
                 dfrom=r2$duals.from[1:3], dto=r2$duals.to[1:3],
                 cfrom=r2$sens.coef.from, cto=r2$sens.coef.to)
# 3. mixed relations with an equality
f3 <- c(3,2,4); A3 <- matrix(c(1,1,1, 2,1,3, 1,-1,0), ncol=3, byrow=TRUE)
b3 <- c(100,210,0); d3 <- c("<=",">=","=")
r3 <- lp("max", f3, A3, d3, b3, compute.sens=1)
out$mixed <- list(obj=r3$objval, x=r3$solution, duals=r3$duals[1:3],
                  dfrom=r3$duals.from[1:3], dto=r3$duals.to[1:3],
                  cfrom=r3$sens.coef.from, cto=r3$sens.coef.to)
# 4. degenerate
f4 <- c(3,9); A4 <- matrix(c(1,4, 1,2, 1,0), ncol=2, byrow=TRUE); b4 <- c(8,4,3)
r4 <- lp("max", f4, A4, rep("<=",3), b4, compute.sens=1)
out$degen <- list(obj=r4$objval, x=r4$solution, duals=r4$duals[1:3])
# 5. integer knapsack
f5 <- c(16,22,12,8); A5 <- matrix(c(5,7,4,3), ncol=4, byrow=TRUE); b5 <- 14
r5 <- lp("max", f5, A5, "<=", b5, all.bin=TRUE)
out$knap <- list(obj=r5$objval, x=r5$solution)
# 6. a larger farm-planning LP
set.seed(1)
f6 <- c(420, 530, 310, 275)
A6 <- matrix(c(1,1,1,1,  3,5,2,1,  120,180,90,60,  1,0,0,0,  0,1,0,0), ncol=4, byrow=TRUE)
b6 <- c(100, 320, 12000, 40, 30); d6 <- c("<=","<=","<=","<=","<=")
r6 <- lp("max", f6, A6, d6, b6, compute.sens=1)
out$farm <- list(obj=r6$objval, x=r6$solution, duals=r6$duals[1:5],
                 dfrom=r6$duals.from[1:5], dto=r6$duals.to[1:5],
                 cfrom=r6$sens.coef.from, cto=r6$sens.coef.to)
cat(jsonlite::toJSON(out, auto_unbox = TRUE, digits = 12, na = "null"),
    file = "tests/fixtures/v20/lp.json")
rm(out)

# ---------------------------------------------------------- transportation and assignment
library(lpSolve)
out <- list()
grab <- function(r, C) list(obj=r$objval, x=r$solution, status=r$status)
C <- matrix(c(10,2,20,11, 12,7,9,20, 4,14,16,18), nrow=3, byrow=TRUE)
out$t1 <- grab(lp.transport(C,"min",rep("=",3),c(15,25,10),rep("=",4),c(5,15,15,15)), C)
C2 <- matrix(c(8,6,10,9, 9,12,13,7, 14,9,16,5), nrow=3, byrow=TRUE)
out$t2 <- grab(lp.transport(C2,"min",rep("<=",3),c(35,50,40),rep(">=",4),c(45,20,30,30)), C2)
# supply 235 > demand 215: supply <=, demand =
C3 <- matrix(c(4,8,8, 16,24,16, 8,16,24), nrow=3, byrow=TRUE)
out$t3 <- grab(lp.transport(C3,"min",rep("<=",3),c(76,82,77),rep("=",3),c(72,102,41)), C3)
# demand 230 > supply 215: supply =, demand <=
C5 <- matrix(c(5,8,4, 6,6,3, 3,9,6, 4,7,5), nrow=4, byrow=TRUE)
out$t5 <- grab(lp.transport(C5,"min",rep("=",4),c(50,60,55,50),rep("<=",3),c(80,90,60)), C5)
P <- matrix(c(12,18,6, 8,7,10, 14,3,11), nrow=3, byrow=TRUE)
out$t4 <- grab(lp.transport(P,"max",rep("=",3),c(20,30,25),rep("=",3),c(25,25,25)), P)
# a balanced degenerate case
C6 <- matrix(c(4,8,8, 16,24,16, 8,16,24), nrow=3, byrow=TRUE)
out$t6 <- grab(lp.transport(C6,"min",rep("=",3),c(76,82,77),rep("=",3),c(72,102,61)), C6)
A <- matrix(c(13,4,7,6, 1,11,5,4, 6,7,2,8, 1,3,5,9), nrow=4, byrow=TRUE)
out$a1 <- grab(lp.assign(A), A)
A2 <- matrix(c(10,5,13,15,16, 3,9,18,13,6, 10,7,2,2,2, 7,11,9,7,12, 7,9,10,4,12), nrow=5, byrow=TRUE)
out$a2 <- grab(lp.assign(A2), A2)
A3 <- matrix(c(62,78,50,101,82, 71,84,61,73,59, 87,92,111,71,81, 48,64,87,77,80), nrow=4, byrow=TRUE)
out$a3 <- grab(lp.assign(rbind(A3, rep(0,5))), A3)
ra4 <- lp.assign(max(A2) - A2)
out$a4 <- list(obj=sum(A2 * ra4$solution), regret=ra4$objval, status=ra4$status)
cat(jsonlite::toJSON(out, auto_unbox = TRUE, digits = 12, na = "null"),
    file = "tests/fixtures/v20/transport.json")
rm(out)

# ---------------------------------------------------------- networks
suppressMessages(library(igraph)); out <- list()
E <- data.frame(from=c("1","1","2","2","3","3","4","4","5"),
                to  =c("2","3","3","4","4","5","5","6","6"),
                w   =c(4,2,5,10,3,8,4,11,9))
g <- graph_from_data_frame(E, directed=TRUE)
out$dij <- list(dist=as.numeric(distances(g,"1",mode="out",weights=E$w)),
                nodes=V(g)$name,
                path=names(shortest_paths(g,"1","6",mode="out",weights=E$w)$vpath[[1]]),
                len=as.numeric(distances(g,"1","6",mode="out",weights=E$w)))
gu <- graph_from_data_frame(E, directed=FALSE)
out$fw <- list(d=as.matrix(distances(gu, weights=E$w)), nodes=V(gu)$name)
mst <- mst(gu, weights=E$w)
out$mst <- list(total=sum(E(mst)$w), nedges=ecount(mst))
EC <- data.frame(from=c("s","s","a","a","b","b","c","d","c"),
                 to  =c("a","b","b","c","c","d","t","t","d"),
                 cap =c(10,10,2,4,8,9,10,10,6))
gc <- graph_from_data_frame(EC, directed=TRUE)
mf <- max_flow(gc, "s", "t", capacity=EC$cap)
out$flow <- list(value=mf$value, cut=as.numeric(mf$cut), partition1=names(mf$partition1))
out$mstdir <- list(total=sum(E(mst)$w))
cat(jsonlite::toJSON(out, auto_unbox = TRUE, digits = 12, na = "null"),
    file = "tests/fixtures/v20/network.json")
rm(out)

cat("v2.0 fixtures written to tests/fixtures/v20/\n")
