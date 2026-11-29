"""A small reverse-mode automatic differentiation engine on NumPy arrays.

It powers the deep-learning forecasters (§3.5) and the gradient of the DICE/RICE welfare objectives (§2.6) without
PyTorch, which is too heavy for the free hosting tier. Every primitive has a vector–Jacobian product; broadcasting is
undone in the backward pass. Gradients were checked against finite differences and against PyTorch (tests).
"""
from __future__ import annotations

import numpy as np


def _unbroadcast(g: np.ndarray, shape: tuple) -> np.ndarray:
    if g.shape == shape:
        return g
    while g.ndim > len(shape):
        g = g.sum(0)
    for i, s in enumerate(shape):
        if s == 1 and g.shape[i] != 1:
            g = g.sum(i, keepdims=True)
    return g


class T:
    """A differentiable tensor."""
    __slots__ = ("data", "grad", "_parents", "_back", "requires_grad")
    __array_priority__ = 100

    def __init__(self, data, parents=(), back=None, requires_grad=False):
        self.data = np.asarray(data, dtype=float)
        self.grad = None
        self._parents = parents
        self._back = back
        self.requires_grad = requires_grad or any(p.requires_grad for p in parents)

    # ------------------------------------------------------------------ helpers
    @property
    def shape(self):
        return self.data.shape

    @property
    def ndim(self):
        return self.data.ndim

    def __len__(self):
        return len(self.data)

    def __repr__(self):
        return f"T({self.data!r})"

    def item(self):
        return float(self.data)

    def numpy(self):
        return self.data

    def backward(self, grad=None):
        topo, seen = [], set()
        stack = [(self, False)]
        while stack:                                   # iterative DFS (deep graphs from long recurrences)
            node, done = stack.pop()
            if done:
                topo.append(node)
                continue
            if id(node) in seen:
                continue
            seen.add(id(node))
            stack.append((node, True))
            for p in node._parents:
                if p.requires_grad and id(p) not in seen:
                    stack.append((p, False))
        self.grad = np.ones_like(self.data) if grad is None else np.asarray(grad, float)
        for node in reversed(topo):
            if node._back is not None and node.grad is not None:
                gs = node._back(node.grad)
                for p, g in zip(node._parents, gs):
                    if p.requires_grad and g is not None:
                        p.grad = g if p.grad is None else p.grad + g

    # ------------------------------------------------------------------ arithmetic
    def __add__(self, o):
        o = _t(o)
        return T(self.data + o.data, (self, o), lambda g: (_unbroadcast(g, self.shape), _unbroadcast(g, o.shape)))

    __radd__ = __add__

    def __sub__(self, o):
        o = _t(o)
        return T(self.data - o.data, (self, o), lambda g: (_unbroadcast(g, self.shape), _unbroadcast(-g, o.shape)))

    def __rsub__(self, o):
        return _t(o) - self

    def __mul__(self, o):
        o = _t(o)
        return T(self.data * o.data, (self, o), lambda g: (_unbroadcast(g * o.data, self.shape), _unbroadcast(g * self.data, o.shape)))

    __rmul__ = __mul__

    def __truediv__(self, o):
        o = _t(o)
        return T(self.data / o.data, (self, o),
                 lambda g: (_unbroadcast(g / o.data, self.shape), _unbroadcast(-g * self.data / o.data ** 2, o.shape)))

    def __rtruediv__(self, o):
        return _t(o) / self

    def __neg__(self):
        return T(-self.data, (self,), lambda g: (-g,))

    def __pow__(self, p):
        if isinstance(p, T):
            return exp(p * log(self))
        out = self.data ** p
        return T(out, (self,), lambda g: (_unbroadcast(g * p * self.data ** (p - 1), self.shape),))

    def __rpow__(self, base):                          # base ** self with a constant base
        out = np.power(base, self.data)
        return T(out, (self,), lambda g: (_unbroadcast(g * out * np.log(base), self.shape),))

    def __matmul__(self, o):
        o = _t(o)
        a, b = self.data, o.data

        def back(g):
            ga = g @ np.swapaxes(b, -1, -2) if b.ndim > 1 else np.multiply.outer(g, b)
            gb = np.swapaxes(a, -1, -2) @ g if a.ndim > 1 else np.multiply.outer(a, g)
            return _unbroadcast(ga, a.shape), _unbroadcast(gb, b.shape)
        return T(a @ b, (self, o), back)

    def __rmatmul__(self, o):
        return _t(o) @ self

    def __getitem__(self, idx):
        def back(g):
            z = np.zeros_like(self.data)
            np.add.at(z, idx, g)
            return (z,)
        return T(self.data[idx], (self,), back)

    # ------------------------------------------------------------------ reductions and shape
    def sum(self, axis=None, keepdims=False):
        def back(g):
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            return (np.broadcast_to(g, self.shape).copy(),)
        return T(self.data.sum(axis=axis, keepdims=keepdims), (self,), back)

    def mean(self, axis=None, keepdims=False):
        n = self.data.size if axis is None else np.prod([self.shape[a] for a in np.atleast_1d(axis)])
        return self.sum(axis, keepdims) / n

    def reshape(self, *shape):
        return T(self.data.reshape(*shape), (self,), lambda g: (g.reshape(self.shape),))

    def transpose(self, *axes):
        axes = axes or tuple(reversed(range(self.ndim)))
        inv = np.argsort(axes)
        return T(self.data.transpose(axes), (self,), lambda g: (g.transpose(inv),))

    @property
    def Tt(self):
        return self.transpose()


def _t(x) -> T:
    return x if isinstance(x, T) else T(x)


def param(x) -> T:
    return T(x, requires_grad=True)


# ---------------------------------------------------------------------- elementwise functions
def exp(x):
    x = _t(x)
    out = np.exp(x.data)
    return T(out, (x,), lambda g: (g * out,))


def log(x):
    x = _t(x)
    return T(np.log(x.data), (x,), lambda g: (g / x.data,))


def sqrt(x):
    x = _t(x)
    out = np.sqrt(x.data)
    return T(out, (x,), lambda g: (g * 0.5 / out,))


def tanh(x):
    x = _t(x)
    out = np.tanh(x.data)
    return T(out, (x,), lambda g: (g * (1 - out ** 2),))


def sigmoid(x):
    x = _t(x)
    out = 0.5 * (1 + np.tanh(0.5 * x.data))
    return T(out, (x,), lambda g: (g * out * (1 - out),))


def relu(x):
    x = _t(x)
    m = x.data > 0
    return T(x.data * m, (x,), lambda g: (g * m,))


def softplus(x):
    x = _t(x)
    out = np.logaddexp(0, x.data)
    return T(out, (x,), lambda g: (g * 0.5 * (1 + np.tanh(0.5 * x.data)),))


def gelu(x):                                            # tanh approximation (as in PyTorch approximate="tanh")
    c = np.sqrt(2 / np.pi)
    x = _t(x)
    return 0.5 * x * (1 + tanh(c * (x + 0.044715 * x ** 3)))


def maximum(x, lo: float):
    x = _t(x)
    m = x.data > lo
    return T(np.where(m, x.data, lo), (x,), lambda g: (g * m,))


def minimum(x, hi: float):
    x = _t(x)
    m = x.data < hi
    return T(np.where(m, x.data, hi), (x,), lambda g: (g * m,))


def elu(x, alpha: float = 1.0):
    x = _t(x)
    e = np.exp(np.minimum(x.data, 0)) - 1
    out = np.where(x.data > 0, x.data, alpha * e)
    return T(out, (x,), lambda g: (g * np.where(x.data > 0, 1.0, alpha * (e + 1)),))


def cumsum(x, axis=-1):
    x = _t(x)
    return T(np.cumsum(x.data, axis=axis), (x,), lambda g: (np.flip(np.cumsum(np.flip(g, axis), axis=axis), axis),))


def scatter(shape, idx, val):
    """A tensor of zeros of `shape` with val placed at index `idx` (the adjoint of indexing)."""
    val = _t(val)
    z = np.zeros(shape)
    z[idx] = val.data
    return T(z, (val,), lambda g: (g[idx],))


def circ_xcorr(q, k):
    """Circular cross-correlation along the last axis by FFT: out[..., τ] = Σ_t q[..., (t+τ) mod L] k[..., t]."""
    q, k = _t(q), _t(k)
    L = q.shape[-1]
    Qf, Kf = np.fft.rfft(q.data, axis=-1), np.fft.rfft(k.data, axis=-1)
    out = np.fft.irfft(Qf * np.conj(Kf), n=L, axis=-1)

    def back(g):
        Gf = np.fft.rfft(g, axis=-1)
        gq = np.fft.irfft(Gf * Kf, n=L, axis=-1)
        gk = np.fft.irfft(Qf * np.conj(Gf), n=L, axis=-1)
        return _unbroadcast(gq, q.shape), _unbroadcast(gk, k.shape)
    return T(out, (q, k), back)


def concat(xs, axis=-1):
    xs = [_t(x) for x in xs]
    sizes = np.cumsum([x.shape[axis] for x in xs])[:-1]

    def back(g):
        return tuple(np.split(g, sizes, axis=axis))
    return T(np.concatenate([x.data for x in xs], axis=axis), tuple(xs), back)


def stack(xs, axis=0):
    xs = [_t(x) for x in xs]

    def back(g):
        return tuple(np.moveaxis(g, axis, 0))
    return T(np.stack([x.data for x in xs], axis=axis), tuple(xs), back)


def softmax(x, axis=-1):
    x = _t(x)
    z = x.data - x.data.max(axis=axis, keepdims=True)
    e = np.exp(z)
    s = e / e.sum(axis=axis, keepdims=True)

    def back(g):
        return (s * (g - (g * s).sum(axis=axis, keepdims=True)),)
    return T(s, (x,), back)


def layer_norm(x, gamma, beta, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    xc = x - mu
    var = (xc * xc).mean(-1, keepdims=True)
    return xc / sqrt(var + eps) * gamma + beta


def gauss_nll(y, mu, sigma):
    """Mean Gaussian negative log-likelihood (DeepAR)."""
    y = _t(y)
    z = (y - mu) / sigma
    return (log(sigma) + 0.5 * z * z).mean() + 0.5 * np.log(2 * np.pi)


def mse(a, b):
    d = _t(a) - _t(b)
    return (d * d).mean()


def mae(a, b):
    d = _t(a) - _t(b)
    s = np.sign(d.data)
    return T(np.abs(d.data).mean(), (d,), lambda g: (g * s / d.data.size,))


def quantile_loss(y, q_pred, qs):
    """Pinball loss averaged over quantiles; q_pred[..., j] is the qs[j] quantile."""
    y = _t(y)
    d = y - q_pred                                       # (..., Q)
    qs = np.asarray(qs, float)
    m = (d.data >= 0)
    w = np.where(m, qs, qs - 1)
    return T((d.data * w).mean(), (d,), lambda g: (g * w / d.data.size,))


# ---------------------------------------------------------------------- optimiser
class Adam:
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, clip: float | None = 5.0):
        self.params = list(params)
        self.lr, self.b1, self.b2, self.eps, self.wd, self.clip = lr, betas[0], betas[1], eps, weight_decay, clip
        self.m = [np.zeros_like(p.data) for p in self.params]
        self.v = [np.zeros_like(p.data) for p in self.params]
        self.t = 0

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    def step(self):
        self.t += 1
        gs = [np.zeros_like(p.data) if p.grad is None else p.grad for p in self.params]
        if self.clip:
            norm = np.sqrt(sum(float((g * g).sum()) for g in gs))
            if norm > self.clip:
                gs = [g * self.clip / norm for g in gs]
        for i, (p, g) in enumerate(zip(self.params, gs)):
            if self.wd:
                g = g + self.wd * p.data
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * g * g
            mh = self.m[i] / (1 - self.b1 ** self.t)
            vh = self.v[i] / (1 - self.b2 ** self.t)
            p.data = p.data - self.lr * mh / (np.sqrt(vh) + self.eps)


def grad_of(f, x: np.ndarray):
    """Value and gradient of a scalar function f(T) -> T at x."""
    xt = param(np.asarray(x, float))
    out = f(xt)
    out.backward()
    return float(out.data), (np.zeros_like(xt.data) if xt.grad is None else xt.grad)
