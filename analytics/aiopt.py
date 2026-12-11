# ==========================================
# Aetheris Research - v2.0.9 Bayesian optimisation and surrogate models (catalogue 5.17)
# ==========================================
"""Optimisation when every evaluation is expensive.

The methods in `meta.py` assume evaluations are cheap: twenty thousand of them is a few seconds
of arithmetic. That assumption fails for the problems an economist actually meets — a simulation
that takes a minute a run, a field trial that takes a season, a survey that costs money. There
the budget is thirty evaluations, not twenty thousand, and a genetic algorithm has barely
finished initialising.

What changes is that it becomes worth spending real computation deciding where to look next. A
model is fitted to what has been seen, and the next point is chosen to maximise something the
model can compute — expected improvement, say. The model is wrong, of course; the point is that
a wrong model consulted carefully still beats a random guess when guesses are scarce.

Everything here is checked against a second route: the Gaussian-process posterior against
scikit-learn's, expected improvement against a Monte Carlo estimate of its own definition, and
the optimiser against random search on an equal budget of evaluations.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.stats import norm

TOL = 1e-12
JITTER = 1e-10


# ==========================================================
# kernels
# ==========================================================
def _sqdist(A, B, ls):
    """Squared distance with per-dimension length scales, in the stable expanded form."""
    A = np.atleast_2d(A) / ls
    B = np.atleast_2d(B) / ls
    d = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
    return np.maximum(d, 0.0)


def kernel(A, B, kind: str = "matern52", amplitude: float = 1.0, length_scale=1.0):
    """The covariance between two sets of points.

    Matérn 5/2 is the default rather than the squared exponential, and the choice is not
    cosmetic. The squared exponential assumes the function is infinitely differentiable, which
    makes the posterior extremely confident between observations — so an optimiser using it
    stops exploring too early on anything with a kink in it. Matérn 5/2 assumes two derivatives,
    which is closer to what a simulation output or a yield response actually looks like, and it
    is what the Bayesian-optimisation literature settled on for that reason (Snoek et al., 2012).
    """
    kind = str(kind).lower()
    ls = np.atleast_1d(np.asarray(length_scale, float))
    d2 = _sqdist(A, B, ls)
    if kind in ("rbf", "se", "squared_exponential"):
        return float(amplitude) ** 2 * np.exp(-0.5 * d2)
    r = np.sqrt(d2)
    if kind == "matern32":
        s = np.sqrt(3.0) * r
        return float(amplitude) ** 2 * (1.0 + s) * np.exp(-s)
    if kind == "matern52":
        s = np.sqrt(5.0) * r
        return float(amplitude) ** 2 * (1.0 + s + s ** 2 / 3.0) * np.exp(-s)
    raise ValueError("kind must be 'matern52', 'matern32' or 'rbf'.")


# ==========================================================
# the Gaussian process
# ==========================================================
class GP:
    """A Gaussian process with a constant mean, fitted by maximising the marginal likelihood.

    The posterior is the textbook conditional Gaussian and nothing more:
        mean = m + K(x*, X) [K(X, X) + sigma^2 I]^-1 (y - m)
        var  = K(x*, x*) - K(x*, X) [K(X, X) + sigma^2 I]^-1 K(X, x*)
    computed through a Cholesky factor rather than an explicit inverse, which is both faster and
    the only numerically respectable way to do it.

    The hyperparameters — amplitude, length scales, noise — are fitted by maximising the log
    marginal likelihood, which is the quantity that trades fit against complexity automatically.
    Fixing them by hand, as tutorials often do, is what produces a posterior that is confidently
    wrong.
    """

    def __init__(self, kind: str = "matern52", normalise: bool = True):
        """`normalise` centres and scales the observations before conditioning, and undoes it
        afterwards. It is on by default because a constant prior mean of zero is a strong and
        usually wrong assumption: with yields around 4 t/ha, a zero-mean process pulls every
        prediction towards zero wherever the data is thin, and the pull looks like a real
        feature of the response. Turning it off means exactly that — no centring and no scaling,
        a true zero-mean process — which is what makes the posterior comparable with
        scikit-learn's `normalize_y=False`. Getting this flag to mean only half of what it says
        was the first defect found in this module: the standard deviations matched scikit-learn
        to 1e-10 while the means were out by up to 0.3, which is precisely the signature of a
        disagreement on the prior mean rather than on the algebra.
        """
        self.kind = str(kind)
        self.normalise = bool(normalise)
        self.fitted = False

    # -------------------------------------------------- likelihood
    def _nll(self, theta, X, y):
        amp, noise = np.exp(theta[0]), np.exp(theta[1])
        ls = np.exp(theta[2:])
        K = kernel(X, X, self.kind, amp, ls) + (noise ** 2 + JITTER) * np.eye(len(X))
        try:
            c, low = cho_factor(K, lower=True)
        except np.linalg.LinAlgError:
            return 1e12
        alpha = cho_solve((c, low), y)
        # -log p(y | X, theta), dropping the constant
        return float(0.5 * y @ alpha + np.log(np.diag(c)).sum() + 0.5 * len(X) * np.log(2 * np.pi))

    def log_marginal_likelihood(self) -> float:
        """The fitted model's log marginal likelihood — the number the fit maximised."""
        if not self.fitted:
            raise RuntimeError("Fit the process before asking for its likelihood.")
        return -self._nll(self.theta_, self.X_, self.yc_)

    # -------------------------------------------------- fitting
    def fit(self, X, y, restarts: int = 4, seed: int = 1, fixed=None):
        X = np.atleast_2d(np.asarray(X, float))
        y = np.asarray(y, float).ravel()
        if len(X) != len(y):
            raise ValueError("X and y must have the same number of rows.")
        if len(X) < 2:
            raise ValueError("A Gaussian process needs at least two observations.")
        self.X_, self.y_ = X, y
        self.mean_ = float(y.mean()) if self.normalise else 0.0
        self.scale_ = float(y.std(ddof=0)) if self.normalise and y.std(ddof=0) > TOL else 1.0
        self.yc_ = (y - self.mean_) / self.scale_
        d = X.shape[1]
        span = np.maximum(X.max(0) - X.min(0), 1e-6)
        if fixed is not None:
            self.theta_ = np.log(np.concatenate([[fixed["amplitude"], fixed["noise"]],
                                                 np.atleast_1d(fixed["length_scale"]) * np.ones(d)]))
        else:
            rng = np.random.default_rng(int(seed))
            start = np.log(np.concatenate([[1.0, 1e-3], span / 2.0]))
            bounds = [(np.log(1e-3), np.log(1e3)), (np.log(1e-6), np.log(1e1))] + \
                     [(np.log(1e-3 * s), np.log(1e3 * s)) for s in span]
            best, best_v = start, self._nll(start, X, self.yc_)
            for r in range(max(int(restarts), 1)):
                s0 = start if r == 0 else np.array(
                    [rng.uniform(lo, hi) for lo, hi in bounds])
                try:
                    res = minimize(self._nll, s0, args=(X, self.yc_), method="L-BFGS-B",
                                   bounds=bounds)
                    if res.fun < best_v:
                        best, best_v = res.x, float(res.fun)
                except Exception:
                    continue
            self.theta_ = best
        amp, noise = np.exp(self.theta_[0]), np.exp(self.theta_[1])
        K = kernel(X, X, self.kind, amp, np.exp(self.theta_[2:])) + \
            (noise ** 2 + JITTER) * np.eye(len(X))
        self.chol_ = cho_factor(K, lower=True)
        self.alpha_ = cho_solve(self.chol_, self.yc_)
        self.amplitude_ = float(amp)
        self.noise_ = float(noise)
        self.length_scale_ = np.exp(self.theta_[2:])
        self.fitted = True
        return self

    # -------------------------------------------------- prediction
    def predict(self, Xs, return_std: bool = True):
        if not self.fitted:
            raise RuntimeError("Fit the process before predicting from it.")
        Xs = np.atleast_2d(np.asarray(Xs, float))
        Ks = kernel(Xs, self.X_, self.kind, self.amplitude_, self.length_scale_)
        mu = self.mean_ + self.scale_ * (Ks @ self.alpha_)
        if not return_std:
            return mu
        v = cho_solve(self.chol_, Ks.T)
        kss = kernel(Xs, Xs, self.kind, self.amplitude_, self.length_scale_).diagonal()
        var = np.maximum(kss - np.einsum("ij,ji->i", Ks, v), 0.0)
        return mu, self.scale_ * np.sqrt(var)


# ==========================================================
# acquisition functions
# ==========================================================
def acquisition(mu, sd, best: float, kind: str = "ei", xi: float = 0.01,
                kappa: float = 2.0):
    """How desirable a point is, given what the model believes about it. Minimisation.

    Each of these is a closed form for a quantity that could instead be estimated by sampling,
    and `tests/test_aiopt.py` checks the closed form against exactly that estimate — which is
    the only way to be sure the formula was transcribed correctly rather than merely plausibly.

    - `ei`  expected improvement: E[max(0, best - Y)] for Y ~ N(mu, sd^2). The default, because
            it balances the two concerns without a tuning constant: a point is attractive if the
            model thinks it is good, or if the model does not know.
    - `pi`  probability of improvement: P(Y < best). Greedier — it is indifferent between an
            improvement of 0.001 and one of 100, so it clusters around the incumbent.
    - `lcb` lower confidence bound: mu - kappa * sd. Explicit about the trade-off, which is an
            advantage when you want to control it and a nuisance when you do not.
    """
    mu = np.asarray(mu, float)
    sd = np.maximum(np.asarray(sd, float), 0.0)
    kind = str(kind).lower()
    if kind == "lcb":
        return mu - float(kappa) * sd
    safe = np.maximum(sd, 1e-12)
    imp = float(best) - mu - float(xi)
    z = imp / safe
    if kind == "pi":
        out = -norm.cdf(z)                      # negated: everything here is minimised
    elif kind == "ei":
        out = -(imp * norm.cdf(z) + safe * norm.pdf(z))
    else:
        raise ValueError("kind must be 'ei', 'pi' or 'lcb'.")
    return np.where(sd > 1e-12, out, 0.0 if kind != "pi" else 0.0)


def _propose(gp, lo, hi, best, kind, xi, kappa, rng, candidates: int = 2000,
             starts: int = 5):
    """Where to look next: a dense random scan, then local refinement from the best few.

    The acquisition surface is cheap but multimodal and usually has large flat regions where the
    model is confident, so a gradient method started once lands in a flat region and stops. The
    scan finds the basins and the refinement sharpens them; this is the standard practical
    recipe rather than anything novel.
    """
    d = len(lo)
    C = rng.uniform(lo, hi, size=(int(candidates), d))
    mu, sd = gp.predict(C)
    a = acquisition(mu, sd, best, kind, xi, kappa)
    order = np.argsort(a)[:max(int(starts), 1)]

    def obj(x):
        m, s = gp.predict(np.atleast_2d(x))
        return float(acquisition(m, s, best, kind, xi, kappa)[0])

    bx, bv = C[order[0]], float(a[order[0]])
    for i in order:
        try:
            r = minimize(obj, C[i], method="L-BFGS-B", bounds=list(zip(lo, hi)))
            if float(r.fun) < bv:
                bx, bv = np.clip(r.x, lo, hi), float(r.fun)
        except Exception:
            continue
    return bx


# ==========================================================
# Bayesian optimisation
# ==========================================================
def bayesopt(p, budget: int = 40, initial: int | None = None, kind: str = "ei",
             kernel_kind: str = "matern52", xi: float = 0.01, kappa: float = 2.0,
             seed: int = 1, refit_every: int = 1) -> dict:
    """Optimise an expensive function by modelling it and choosing where to look next.

    The budget is counted in function evaluations, exactly as in `meta.py`, so a result here is
    directly comparable with a result from a genetic algorithm — which matters, because the
    honest claim for Bayesian optimisation is not that it is better but that it is better *per
    evaluation*, and that claim is empty unless both are counted the same way.

    The initial design is a Latin hypercube. Its size is the one parameter worth thinking about:
    too few points and the first fitted model is nonsense, too many and the modelling never gets
    to earn its keep. The default of max(5, 2d) is the common rule of thumb and the output says
    what fraction of the budget it consumed, because at a budget of 20 in 5 dimensions that is
    half of it.

    **When this is the right tool, measured.** At a budget of 40 evaluations in three variables
    it had the best median of five methods on all six benchmark functions (mean rank 1.00 against
    differential evolution, particle swarm, iterated local search and random search). At a budget
    of 100 it still won on quality — and took 25 seconds a run where differential evolution took
    milliseconds, because fitting the process is cubic in the number of observations. So it wins
    per *evaluation* and loses badly per *second*. That is the right trade when an evaluation is
    a simulation run or a field season, and an absurd one when the objective is arithmetic. The
    comparison panel exists to make that choice on evidence rather than on fashion.

    `refit_every` controls how often the hyperparameters are re-estimated rather than carried
    forward. Refitting every step is the default because relaxing it to every fifth step halved
    the running time and made the answer materially worse on the multimodal functions — 8.51 to
    15.22 on Rastrigin and 2.99 to 4.60 on Ackley. Worth recording is that the pooled median
    across four functions was *identical to four significant figures* at every setting, which
    said the parameter did nothing; only the per-problem figures showed the damage. A pooled
    summary hiding a real effect is the same mistake this wing was built to prevent, and it is
    now in `docs/DEFERRED.md` for that reason.
    """
    from analytics import meta as mhe

    lo = np.asarray(p["lo"], float)
    hi = np.asarray(p["hi"], float)
    d = lo.size
    budget = int(budget)
    # The rule of thumb max(5, 2d) exceeds a small budget as soon as the problem has a few
    # variables — at ten variables and a budget of twenty it IS the budget, leaving the model
    # nothing to do. An explicit `initial` is the caller's business and is refused if it does
    # not fit; the default is clamped to half the budget instead of failing, and the note says
    # what happened.
    clamped = False
    if initial:
        n0 = int(initial)
        if n0 >= budget:
            raise ValueError(f"The initial design of {n0} points uses the whole budget of "
                             f"{budget}. Raise the budget or lower `initial`.")
    else:
        want = max(5, 2 * d)
        n0 = min(want, max(3, budget // 2))
        clamped = n0 < want
    if n0 >= budget:
        raise ValueError(f"A budget of {budget} is too small to fit any initial design.")
    rng = np.random.default_rng(int(seed))
    b = mhe.Budget(p["fn"], budget)
    X = mhe._init(rng, n0, lo, hi)
    y = []
    try:
        for x in X:
            y.append(b(x))
        y = np.asarray(y, float)
        gp = GP(kernel_kind).fit(X, y, seed=int(seed))
        while True:
            x = _propose(gp, lo, hi, float(np.min(y)), kind, xi, kappa, rng)
            fx = b(x)
            X = np.vstack([X, x])
            y = np.append(y, fx)
            if len(y) % max(int(refit_every), 1) == 0:
                gp = GP(kernel_kind).fit(X, y, seed=int(seed))
            else:
                gp.fit(X, y, fixed=dict(amplitude=gp.amplitude_, noise=gp.noise_,
                                        length_scale=gp.length_scale_))
    except mhe._Exhausted:
        pass
    y = np.asarray(y, float)
    i = int(np.argmin(y))
    out = mhe._result(b, "bayesopt", p, {"acquisition": kind, "kernel": kernel_kind,
                                         "initial design": n0})
    out["x"] = np.asarray(X[i], float)
    out["design"] = pd.DataFrame(
        {**{f"x{j + 1}": np.asarray(X, float)[:, j] for j in range(d)},
         "f": y, "stage": ["initial"] * n0 + ["model-chosen"] * (len(y) - n0),
         "best so far": np.minimum.accumulate(y)})
    out["seconds per evaluation"] = None
    frac = n0 / budget
    out["note"] = list(out.get("note", []))
    if clamped:
        out["note"].append(
            f"The usual rule of thumb for the initial design, max(5, 2d), wants "
            f"{max(5, 2 * d)} points in {d} variables, which would have consumed the whole "
            f"budget of {budget}. It was clamped to {n0}. The first fitted model is therefore "
            f"built on fewer points than is comfortable, so treat early proposals as little "
            f"better than random; a budget of about {max(5, 2 * d) * 3} would suit this many "
            f"variables.")
    out["note"].append(
        f"The initial Latin-hypercube design used {n0} of the {budget} evaluations "
        f"({frac:.0%} of the budget); the remaining {budget - n0} were chosen by the model. "
        + ("At this ratio most of the budget went on the design rather than on the method, so "
           "the result is closer to a stratified random search than to Bayesian optimisation. "
           "Raise the budget or lower `initial` before concluding anything about the method."
           if frac > 0.5 else
           "That leaves the method enough of the budget to be the thing being measured."))
    if len(y) > n0:
        gain = float(np.min(y[:n0]) - np.min(y))
        out["note"].append(
            f"The model-chosen points improved on the best initial point by {gain:,.6g}. "
            + ("That improvement is what the modelling bought; without it the method reduces to "
               "its initial design." if gain > TOL else
               "No improvement at all: on this function and this budget the modelling bought "
               "nothing, which is a result worth reporting rather than hiding."))
    return out


# ==========================================================
# surrogate-based optimisation
# ==========================================================
def _rbf_fit(X, y, epsilon=None, kind: str = "multiquadric", smooth: float = 0.0):
    """A radial-basis interpolant. Exact at the data points when `smooth` is zero.

    No stabilising jitter is added, and that is deliberate. Adding 1e-10 to the diagonal looked
    harmless and left the interpolation error at 4e-6 rather than 1e-12, because a multiquadric
    system is badly conditioned and the regularisation is amplified by exactly that condition
    number. An interpolant that silently stops interpolating is worse than one that fails
    loudly, so the system is solved as it stands, the conditioning is measured, and the
    interpolation error is checked and carried in the result for the caller to see.
    """
    X = np.atleast_2d(np.asarray(X, float))
    y = np.asarray(y, float).ravel()
    r = np.sqrt(_sqdist(X, X, np.ones(X.shape[1])))
    eps = float(epsilon) if epsilon else max(np.median(r[r > 0]), 1e-9)
    A = _rbf_basis(r, eps, kind) + float(smooth) * np.eye(len(X))
    cond = float(np.linalg.cond(A))
    try:
        w = np.linalg.solve(A, y)
    except np.linalg.LinAlgError:
        w, *_ = np.linalg.lstsq(A, y, rcond=None)
    m = {"X": X, "w": w, "eps": eps, "kind": kind, "condition": cond}
    m["interpolation error"] = float(np.max(np.abs(_rbf_predict(m, X) - y))) if not smooth \
        else np.nan
    return m


def _rbf_basis(r, eps, kind):
    kind = str(kind).lower()
    if kind == "multiquadric":
        return np.sqrt((r / eps) ** 2 + 1.0)
    if kind == "inverse":
        return 1.0 / np.sqrt((r / eps) ** 2 + 1.0)
    if kind == "gaussian":
        return np.exp(-((r / eps) ** 2))
    if kind == "linear":
        return r
    if kind == "cubic":
        return r ** 3
    if kind == "thin_plate":
        out = np.zeros_like(r)
        m = r > 0
        out[m] = r[m] ** 2 * np.log(r[m])
        return out
    raise ValueError("kind must be multiquadric, inverse, gaussian, linear, cubic or thin_plate.")


def _rbf_predict(m, Xs):
    Xs = np.atleast_2d(np.asarray(Xs, float))
    r = np.sqrt(_sqdist(Xs, m["X"], np.ones(m["X"].shape[1])))
    return _rbf_basis(r, m["eps"], m["kind"]) @ m["w"]


def surrogate(p, budget: int = 60, initial: int | None = None, model: str = "gp",
              rbf: str = "multiquadric", folds: int = 5, seed: int = 1,
              rounds: int | None = None) -> dict:
    """Fit a cheap stand-in for an expensive function, optimise the stand-in, check the answer.

    This is what engineers do when a single evaluation is a finite-element run, and it is the
    method most likely to mislead, because the surrogate's optimum is reported as the function's
    optimum and the two can be far apart. So two things are always reported here.

    The first is **honest cross-validated error**, by k-fold on the design points. A surrogate
    that interpolates — an RBF with no smoothing — has *zero* error at its own data by
    construction, so quoting in-sample fit for one is not a weak check, it is no check at all.
    Cross-validation is what tells you whether the surface between the points means anything.

    The second is the **true value at the surrogate's optimum**, spending real evaluations on it.
    The gap between what the surrogate predicted there and what the function actually returned
    is the only direct measure of whether the exercise worked, and it is reported whether it
    flatters the method or not.
    """
    from analytics import meta as mhe

    lo = np.asarray(p["lo"], float)
    hi = np.asarray(p["hi"], float)
    d = lo.size
    budget = int(budget)
    if initial:
        n0 = int(initial)
        if n0 >= budget:
            raise ValueError(f"The design of {n0} points uses the whole budget of {budget}.")
    else:
        n0 = min(max(8, 4 * d), max(4, budget // 2))     # clamped, as in `bayesopt`
    if n0 >= budget:
        raise ValueError(f"A budget of {budget} is too small to fit any design.")
    rounds = int(rounds) if rounds else max(1, (budget - n0) // max(n0 // 2, 1))
    rng = np.random.default_rng(int(seed))
    b = mhe.Budget(p["fn"], budget)
    X, y, hist = None, None, []
    try:
        X = mhe._init(rng, n0, lo, hi)
        y = np.array([b(x) for x in X])
        for rd in range(rounds):
            fit = _surr_fit(X, y, model, rbf, seed)
            cv = _surr_cv(X, y, model, rbf, int(folds), seed)
            xo, pred = _surr_optimum(fit, lo, hi, rng)
            true = b(xo)                                  # spend a real evaluation to check
            X = np.vstack([X, xo])
            y = np.append(y, true)
            hist.append({"round": rd + 1, "design points": len(y) - 1,
                         "cv RMSE": cv["rmse"], "cv R²": cv["r2"],
                         "surrogate said": pred, "function gave": true,
                         "surrogate error there": true - pred})
    except mhe._Exhausted:
        pass
    y = np.asarray(y, float)
    i = int(np.argmin(y))
    out = mhe._result(b, "surrogate", p, {"model": model, "design": n0, "rounds": len(hist)})
    out["x"] = np.asarray(X, float)[i]
    out["rounds"] = pd.DataFrame(hist)
    out["note"] = list(out.get("note", []))
    if hist:
        err = np.abs([h["surrogate error there"] for h in hist])
        last = hist[-1]
        out["note"].append(
            f"At its own proposed optimum the surrogate predicted {last['surrogate said']:,.6g} "
            f"and the function returned {last['function gave']:,.6g}, an error of "
            f"{last['surrogate error there']:,.6g}. Across {len(hist)} rounds the worst such "
            f"error was {err.max():,.6g}. This is the number that matters: a surrogate is only "
            f"useful to the extent that its optimum is also the function's.")
        out["note"].append(
            f"Cross-validated RMSE on the design points finished at {last['cv RMSE']:,.6g} "
            f"(R² {last['cv R²']:.4f}). "
            + ("An interpolating surrogate has zero error at its own data by construction, so "
               "this held-out figure is the only one worth reading." if model == "rbf" else
               "In-sample fit is not reported, because for a surface fitted this way it is not "
               "evidence."))
    if model == "rbf":
        m = _rbf_fit(np.atleast_2d(X), y, kind=rbf)
        if m["condition"] > 1e12:
            out["note"].append(
                f"The radial-basis system is badly conditioned (condition number "
                f"{m['condition']:.1e}), so the interpolant reproduces its own data only to "
                f"{m['interpolation error']:.1e} rather than to machine precision. That is the "
                f"limit of double arithmetic rather than a fault, but it means the surface "
                f"between the points is not to be trusted here: use a smoother kernel, a "
                f"smoothing term, or the Gaussian process instead.")
    return out


def _surr_fit(X, y, model, rbf, seed):
    model = str(model).lower()
    if model == "gp":
        return ("gp", GP("matern52").fit(X, y, seed=int(seed)))
    if model == "rbf":
        return ("rbf", _rbf_fit(X, y, kind=rbf))
    if model == "forest":
        from sklearn.ensemble import RandomForestRegressor
        m = RandomForestRegressor(n_estimators=200, random_state=int(seed)).fit(X, y)
        return ("forest", m)
    if model == "quadratic":
        return ("quadratic", _quad_fit(X, y))
    raise ValueError("model must be 'gp', 'rbf', 'forest' or 'quadratic'.")


def _quad_fit(X, y):
    """A full quadratic by least squares — the response-surface workhorse, kept as a baseline
    because a method that cannot beat a quadratic on a smooth function is not earning anything."""
    Z = _quad_design(X)
    beta, *_ = np.linalg.lstsq(Z, np.asarray(y, float), rcond=None)
    return beta


def _quad_design(X):
    X = np.atleast_2d(np.asarray(X, float))
    n, d = X.shape
    cols = [np.ones(n)] + [X[:, j] for j in range(d)] + [X[:, j] ** 2 for j in range(d)]
    cols += [X[:, a] * X[:, c] for a in range(d) for c in range(a + 1, d)]
    return np.column_stack(cols)


def _surr_predict(fit, Xs):
    kind, m = fit
    if kind == "gp":
        return np.atleast_1d(m.predict(Xs, return_std=False))
    if kind == "rbf":
        return np.atleast_1d(_rbf_predict(m, Xs))
    if kind == "forest":
        return np.atleast_1d(m.predict(np.atleast_2d(Xs)))
    return np.atleast_1d(_quad_design(Xs) @ m)


def _surr_cv(X, y, model, rbf, folds, seed):
    """k-fold error. The only honest accuracy figure for an interpolating surrogate."""
    X = np.atleast_2d(np.asarray(X, float))
    y = np.asarray(y, float)
    n = len(y)
    k = int(min(max(folds, 2), n))
    idx = np.random.default_rng(int(seed)).permutation(n)
    parts = np.array_split(idx, k)
    pred = np.full(n, np.nan)
    for q in parts:
        tr = np.setdiff1d(idx, q)
        if len(tr) < 3:
            continue
        try:
            pred[q] = _surr_predict(_surr_fit(X[tr], y[tr], model, rbf, seed), X[q])
        except Exception:
            continue
    ok = np.isfinite(pred)
    if ok.sum() < 2:
        return {"rmse": np.nan, "r2": np.nan}
    res = y[ok] - pred[ok]
    ss = float(np.sum((y[ok] - y[ok].mean()) ** 2))
    return {"rmse": float(np.sqrt(np.mean(res ** 2))),
            "r2": float(1.0 - np.sum(res ** 2) / ss) if ss > TOL else np.nan}


def _surr_optimum(fit, lo, hi, rng, candidates: int = 4000):
    C = rng.uniform(lo, hi, size=(int(candidates), len(lo)))
    v = _surr_predict(fit, C)
    x0 = C[int(np.argmin(v))]
    try:
        r = minimize(lambda x: float(_surr_predict(fit, np.atleast_2d(x))[0]), x0,
                     method="L-BFGS-B", bounds=list(zip(lo, hi)))
        if float(r.fun) < float(np.min(v)):
            x0 = np.clip(r.x, lo, hi)
    except Exception:
        pass
    return x0, float(_surr_predict(fit, np.atleast_2d(x0))[0])
