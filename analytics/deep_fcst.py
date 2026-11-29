"""Deep-learning and foundation-model forecasting (§3.5).

All networks are written on the platform's own reverse-mode autodiff (analytics.autograd) and NumPy, so they run on the
free hosting tier without PyTorch; each layer reproduces the PyTorch definition (gate order, initialisation scheme,
GELU, layer norm) and was checked against PyTorch with identical weights (tests/test_deep.py).

Models
  * MLP (multi-input multi-output), RNN (Elman), LSTM, GRU, Bi-LSTM encoders with a dense multi-horizon head
  * N-BEATS (generic and interpretable trend/seasonality stacks; Oreshkin et al. 2020)
  * N-HiTS (multi-rate input pooling and hierarchical interpolation; Challu et al. 2023)
  * DeepAR (autoregressive LSTM with a Gaussian likelihood, forecasts by ancestral sampling; Salinas et al. 2020)
  * Echo state network (reservoir computing with a ridge read-out; Jaeger 2001)
  * PatchTST (patching + channel-independent Transformer encoder; Nie et al. 2023)
  * Informer (ProbSparse attention, distilling; Zhou et al. 2021) and Autoformer (auto-correlation, decomposition;
    Wu et al. 2021) — analytics.deep_tsf, matched to the official PyTorch code
  * Temporal-fusion-style attention LSTM (LSTM encoder + interpretable multi-head attention + gated residual network;
    a compact variant of Lim et al. 2021)
  * Hybrids: ARIMA–ANN (Zhang 2003) and GARCH–LSTM for volatility (Kim & Won 2018)
  * Foundation models: Chronos-Bolt and TimesFM 2.5 in NumPy with their official weights (analytics.foundation_np),
    and TimeGPT through the Nixtla API with the researcher's own key.

Every model is trained on rolling windows with early stopping on the last windows, averaged over several random seeds
(a small deep ensemble), and gets split-conformal prediction intervals from its validation errors at each horizon.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from analytics import autograd as ag
from analytics.fcst import LEVELS, Fc, ndiffs

MODELS = {
    "mlp": ("MLP (feed-forward network)", "الشبكة متعددة الطبقات (MLP)"),
    "rnn": ("RNN (Elman)", "الشبكة المتكررة البسيطة (RNN)"),
    "lstm": ("LSTM", "الذاكرة طويلة-قصيرة المدى (LSTM)"),
    "gru": ("GRU", "الوحدة المتكررة ذات البوابات (GRU)"),
    "bilstm": ("Bi-LSTM", "LSTM ثنائية الاتجاه (Bi-LSTM)"),
    "nbeats": ("N-BEATS (generic)", "N-BEATS (عام)"),
    "nbeats_i": ("N-BEATS (interpretable: trend + seasonality)", "N-BEATS (قابل للتفسير: اتجاه + موسمية)"),
    "nhits": ("N-HiTS", "N-HiTS"),
    "deepar": ("DeepAR (probabilistic LSTM)", "DeepAR (LSTM احتمالي)"),
    "esn": ("Echo state network (reservoir computing)", "شبكة حالة الصدى (الحوسبة الخزانية)"),
    "patchtst": ("PatchTST (Transformer)", "PatchTST (المحوّلات)"),
    "tft": ("Attention LSTM (TFT-style)", "LSTM بالانتباه (على نمط TFT)"),
    "informer": ("Informer (ProbSparse attention)", "Informer (انتباه متناثر احتمالي)"),
    "autoformer": ("Autoformer (auto-correlation + decomposition)", "Autoformer (الارتباط الذاتي + التفكيك)"),
    "arima_ann": ("Hybrid ARIMA–ANN (Zhang)", "الهجين ARIMA–ANN (جانغ)"),
}
FOUNDATION = {"chronos": ("Chronos-Bolt (Amazon)", "Chronos-Bolt (أمازون)"), "timesfm": ("TimesFM 2.5 (Google)", "TimesFM 2.5 (جوجل)"),
              "timegpt": ("TimeGPT (Nixtla API)", "TimeGPT (واجهة Nixtla)")}

DEFAULTS = dict(hidden=32, layers=2, epochs=200, lr=3e-3, batch=64, patience=25, dropout=0.0, seeds=3, weight_decay=1e-4)


# ====================================================================================== layers
class Module:
    def params(self) -> list:
        out = []
        for v in self.__dict__.values():
            if isinstance(v, ag.T) and v.requires_grad:
                out.append(v)
            elif isinstance(v, Module):
                out += v.params()
            elif isinstance(v, (list, tuple)):
                for u in v:
                    if isinstance(u, Module):
                        out += u.params()
                    elif isinstance(u, ag.T) and u.requires_grad:
                        out.append(u)
        return out

    def n_params(self) -> int:
        return int(sum(p.data.size for p in self.params()))


def _uniform(rng, shape, k):
    return ag.param(rng.uniform(-k, k, size=shape))


class Linear(Module):
    """y = x Wᵀ + b with PyTorch's default init U(−1/√in, 1/√in)."""

    def __init__(self, n_in, n_out, rng, bias=True):
        k = 1 / np.sqrt(n_in)
        self.W = _uniform(rng, (n_out, n_in), k)
        self.b = _uniform(rng, (n_out,), k) if bias else None

    def __call__(self, x):
        y = x @ self.W.transpose()
        return y + self.b if self.b is not None else y


class LSTMCell(Module):
    """PyTorch gate order (i, f, g, o): i = σ, f = σ, g = tanh, o = σ."""

    def __init__(self, n_in, h, rng):
        k = 1 / np.sqrt(h)
        self.W_ih = _uniform(rng, (4 * h, n_in), k)
        self.W_hh = _uniform(rng, (4 * h, h), k)
        self.b_ih = _uniform(rng, (4 * h,), k)
        self.b_hh = _uniform(rng, (4 * h,), k)
        self.h = h

    def __call__(self, x, state):
        hp, cp = state
        z = x @ self.W_ih.transpose() + self.b_ih + hp @ self.W_hh.transpose() + self.b_hh
        H = self.h
        i, f, g, o = ag.sigmoid(z[:, :H]), ag.sigmoid(z[:, H:2 * H]), ag.tanh(z[:, 2 * H:3 * H]), ag.sigmoid(z[:, 3 * H:])
        c = f * cp + i * g
        return o * ag.tanh(c), c


class GRUCell(Module):
    """PyTorch GRU: r, z = σ(·); n = tanh(W_in x + b_in + r ⊙ (W_hn h + b_hn)); h' = (1 − z) ⊙ n + z ⊙ h."""

    def __init__(self, n_in, h, rng):
        k = 1 / np.sqrt(h)
        self.W_ih = _uniform(rng, (3 * h, n_in), k)
        self.W_hh = _uniform(rng, (3 * h, h), k)
        self.b_ih = _uniform(rng, (3 * h,), k)
        self.b_hh = _uniform(rng, (3 * h,), k)
        self.h = h

    def __call__(self, x, hp):
        H = self.h
        gi = x @ self.W_ih.transpose() + self.b_ih
        gh = hp @ self.W_hh.transpose() + self.b_hh
        r = ag.sigmoid(gi[:, :H] + gh[:, :H])
        z = ag.sigmoid(gi[:, H:2 * H] + gh[:, H:2 * H])
        n = ag.tanh(gi[:, 2 * H:] + r * gh[:, 2 * H:])
        return (1 - z) * n + z * hp


class RNNCell(Module):
    def __init__(self, n_in, h, rng):
        k = 1 / np.sqrt(h)
        self.W_ih = _uniform(rng, (h, n_in), k)
        self.W_hh = _uniform(rng, (h, h), k)
        self.b_ih = _uniform(rng, (h,), k)
        self.b_hh = _uniform(rng, (h,), k)

    def __call__(self, x, hp):
        return ag.tanh(x @ self.W_ih.transpose() + self.b_ih + hp @ self.W_hh.transpose() + self.b_hh)


def run_rnn(cells, X, kind: str, reverse: bool = False, return_seq: bool = False):
    """X: (B, L, d). Stacked cells; returns the last hidden state of the top layer (and the sequence)."""
    B, L, _ = X.shape
    seq = [X[:, t, :] for t in (range(L - 1, -1, -1) if reverse else range(L))]
    for cell in cells:
        H = cell.h if hasattr(cell, "h") else cell.W_hh.shape[1]
        h = ag.T(np.zeros((B, H)))
        c = ag.T(np.zeros((B, H)))
        out = []
        for x in seq:
            if kind == "lstm":
                h, c = cell(x, (h, c))
            else:
                h = cell(x, h)
            out.append(h)
        seq = out
    return (seq[-1], seq) if return_seq else seq[-1]


class MultiHeadAttention(Module):
    """PyTorch nn.MultiheadAttention (batch_first) with packed in-projection."""

    def __init__(self, d, heads, rng):
        self.d, self.hd, self.nh = d, d // heads, heads
        k = np.sqrt(6 / (d + 3 * d))                      # xavier_uniform on (3d, d)
        self.in_W = ag.param(rng.uniform(-k, k, (3 * d, d)))
        self.in_b = ag.param(np.zeros(3 * d))
        self.out = Linear(d, d, rng)
        self.out.b = ag.param(np.zeros(d))
        self.last_attn = None

    def __call__(self, x):
        B, L, d = x.shape
        qkv = x @ self.in_W.transpose() + self.in_b          # (B, L, 3d)
        q, k, v = qkv[:, :, :d], qkv[:, :, d:2 * d], qkv[:, :, 2 * d:]

        def split(t):
            return t.reshape(B, L, self.nh, self.hd).transpose(0, 2, 1, 3)   # (B, h, L, hd)
        q, k, v = split(q), split(k), split(v)
        s = (q @ k.transpose(0, 1, 3, 2)) / np.sqrt(self.hd)
        a = ag.softmax(s, axis=-1)
        self.last_attn = a.data.mean(1)
        o = (a @ v).transpose(0, 2, 1, 3).reshape(B, L, d)
        return self.out(o)


class EncoderLayer(Module):
    """nn.TransformerEncoderLayer(norm_first=False, activation='gelu' (tanh approx.), dropout=0)."""

    def __init__(self, d, heads, ff, rng):
        self.attn = MultiHeadAttention(d, heads, rng)
        self.l1, self.l2 = Linear(d, ff, rng), Linear(ff, d, rng)
        self.g1, self.b1 = ag.param(np.ones(d)), ag.param(np.zeros(d))
        self.g2, self.b2 = ag.param(np.ones(d)), ag.param(np.zeros(d))

    def __call__(self, x):
        x = ag.layer_norm(x + self.attn(x), self.g1, self.b1)
        return ag.layer_norm(x + self.l2(ag.gelu(self.l1(x))), self.g2, self.b2)


class GRN(Module):
    """Gated residual network of the temporal fusion transformer: LN(x + GLU(W₂ ELU(W₁x)))."""

    def __init__(self, d, rng):
        self.l1, self.l2 = Linear(d, d, rng), Linear(d, 2 * d, rng)
        self.g, self.b = ag.param(np.ones(d)), ag.param(np.zeros(d))
        self.d = d

    def __call__(self, x):
        h = self.l2(ag.relu(self.l1(x)))
        glu = h[..., :self.d] * ag.sigmoid(h[..., self.d:])
        return ag.layer_norm(x + glu, self.g, self.b)


# ====================================================================================== networks
class MLPNet(Module):
    def __init__(self, L, H, hid, layers, rng):
        sizes = [L] + [hid] * layers
        self.ls = [Linear(a, b, rng) for a, b in zip(sizes[:-1], sizes[1:])]
        self.out = Linear(sizes[-1], H, rng)

    def __call__(self, x):
        h = x
        for lin in self.ls:
            h = ag.relu(lin(h))
        return self.out(h)


class RNNNet(Module):
    def __init__(self, kind, L, H, hid, layers, rng, n_feat=1):
        self.kind = "lstm" if kind in ("lstm", "bilstm") else kind
        mk = {"lstm": LSTMCell, "gru": GRUCell, "rnn": RNNCell}[self.kind]
        self.fw = [mk(n_feat if i == 0 else hid, hid, rng) for i in range(layers)]
        self.bi = kind == "bilstm"
        self.bw = [mk(n_feat if i == 0 else hid, hid, rng) for i in range(layers)] if self.bi else []
        self.out = Linear(hid * (2 if self.bi else 1), H, rng)

    def __call__(self, x):
        X = x.reshape(x.shape[0], x.shape[1], -1) if x.ndim == 2 else x
        h = run_rnn(self.fw, X, self.kind)
        if self.bi:
            h = ag.concat([h, run_rnn(self.bw, X, self.kind, reverse=True)], axis=-1)
        return self.out(h)


class NBeatsBlock(Module):
    def __init__(self, L, H, hid, layers, rng, basis="generic", degree=3, harmonics=None):
        sizes = [L] + [hid] * layers
        self.fc = [Linear(a, b, rng) for a, b in zip(sizes[:-1], sizes[1:])]
        self.basis = basis
        tb = np.arange(L) / L
        tf = np.arange(H) / H
        if basis == "generic":
            self.theta_b, self.theta_f = Linear(hid, L, rng), Linear(hid, H, rng)
        elif basis == "trend":
            self.Pb = np.vstack([tb ** i for i in range(degree + 1)])
            self.Pf = np.vstack([tf ** i for i in range(degree + 1)])
            self.theta = Linear(hid, degree + 1, rng, bias=False)
        else:                                                   # seasonality: Fourier basis
            K = harmonics or max(1, H // 2 - 1)
            def F(t):
                return np.vstack([np.ones_like(t)] + [f(2 * np.pi * k * t) for k in range(1, K + 1) for f in (np.cos, np.sin)])
            self.Pb, self.Pf = F(np.arange(L) / H), F(np.arange(L, L + H) / H)
            self.theta = Linear(hid, self.Pb.shape[0], rng, bias=False)

    def __call__(self, x):
        h = x
        for lin in self.fc:
            h = ag.relu(lin(h))
        if self.basis == "generic":
            return self.theta_b(h), self.theta_f(h)
        th = self.theta(h)
        return th @ self.Pb, th @ self.Pf


class NBeats(Module):
    def __init__(self, L, H, hid, rng, interpretable=False, blocks=3, layers=4, s: int = 1):
        if interpretable:
            self.blocks = [NBeatsBlock(L, H, hid, layers, rng, "trend") for _ in range(blocks)] + \
                          [NBeatsBlock(L, H, hid, layers, rng, "season") for _ in range(blocks)]
        else:
            self.blocks = [NBeatsBlock(L, H, hid, layers, rng) for _ in range(2 * blocks)]
        self.interpretable = interpretable
        self.parts = None

    def __call__(self, x):
        res, fc = x, 0.0
        parts = {"trend": 0.0, "seasonality": 0.0}
        for b in self.blocks:
            bc, f = b(res)
            res = res - bc
            fc = fc + f
            if self.interpretable:
                parts["trend" if b.basis == "trend" else "seasonality"] = parts["trend" if b.basis == "trend" else "seasonality"] + f
        self.parts = {k: (v.data if isinstance(v, ag.T) else v) for k, v in parts.items()}
        return fc


class NHits(Module):
    """N-HiTS: each stack pools the input with kernel k (max-pooling), predicts H/r knots and interpolates linearly."""

    def __init__(self, L, H, hid, rng, pools=(4, 2, 1), layers=2):
        self.blocks = []
        for k in pools:
            r = max(1, min(k, H))
            nk = int(np.ceil(H / r))
            Lp = int(np.ceil(L / k))
            sizes = [Lp] + [hid] * layers
            fc = [Linear(a, b, rng) for a, b in zip(sizes[:-1], sizes[1:])]
            self.blocks.append(dict(k=k, nk=nk, Lp=Lp, fc=fc, tb=Linear(hid, L, rng), tf=Linear(hid, nk, rng),
                                    I=self._interp(nk, H)))
        self.L, self.H = L, H

    def params(self):
        out = []
        for b in self.blocks:
            for lin in b["fc"] + [b["tb"], b["tf"]]:
                out += lin.params()
        return out

    @staticmethod
    def _interp(nk, H):
        if nk == H:
            return np.eye(H)
        xs = np.linspace(0, 1, nk)
        xt = np.linspace(0, 1, H)
        M = np.zeros((nk, H))
        for j, x in enumerate(xt):
            i = min(np.searchsorted(xs, x, side="right") - 1, nk - 2)
            w = (x - xs[i]) / (xs[i + 1] - xs[i])
            M[i, j] += 1 - w
            M[i + 1, j] += w
        return M

    @staticmethod
    def _pool(x, k):
        B, L = x.shape
        pad = (-L) % k
        if pad:
            x = ag.concat([ag.T(np.repeat(x.data[:, :1], pad, 1)), x], axis=1)
        Lp = x.shape[1] // k
        xr = x.reshape(B, Lp, k).data
        idx = xr.argmax(-1)
        flat = (np.arange(B)[:, None] * x.shape[1] + np.arange(Lp)[None, :] * k + idx)
        return x.reshape(-1)[flat.ravel()].reshape(B, Lp)

    def __call__(self, x):
        res, fc = x, 0.0
        for b in self.blocks:
            h = self._pool(res, b["k"]) if b["k"] > 1 else res
            for lin in b["fc"]:
                h = ag.relu(lin(h))
            res = res - b["tb"](h)
            fc = fc + b["tf"](h) @ b["I"]
        return fc


class PatchTST(Module):
    def __init__(self, L, H, rng, patch=None, stride=None, d=32, heads=4, layers=2, ff=64):
        self.P = patch or max(2, min(16, L // 4))
        self.S = stride or max(1, self.P // 2)
        self.n = (L - self.P) // self.S + 1
        self.emb = Linear(self.P, d, rng)
        self.pos = ag.param(rng.uniform(-0.02, 0.02, (self.n, d)))
        self.enc = [EncoderLayer(d, heads, ff, rng) for _ in range(layers)]
        self.head = Linear(self.n * d, H, rng)
        self.idx = np.array([np.arange(i * self.S, i * self.S + self.P) for i in range(self.n)])
        self.L = L

    def __call__(self, x):
        B = x.shape[0]
        off = self.L - (self.idx[-1, -1] + 1)
        patches = x[:, (self.idx + off).ravel()].reshape(B, self.n, self.P)
        z = self.emb(patches) + self.pos
        for layer in self.enc:
            z = layer(z)
        return self.head(z.reshape(B, -1))

    def attention(self):
        return None if not self.enc else self.enc[-1].attn.last_attn


class AttnLSTM(Module):
    """TFT-style: LSTM encoder → multi-head self-attention over encoder states → GRN → dense multi-horizon head."""

    def __init__(self, L, H, hid, rng, heads=4):
        self.proj = Linear(1, hid, rng)
        self.lstm = [LSTMCell(hid, hid, rng)]
        self.attn = MultiHeadAttention(hid, heads, rng)
        self.grn = GRN(hid, rng)
        self.head = Linear(hid, H, rng)
        self.g, self.b = ag.param(np.ones(hid)), ag.param(np.zeros(hid))

    def __call__(self, x):
        B, L = x.shape
        X = self.proj(x.reshape(B, L, 1))
        _, seq = run_rnn(self.lstm, X, "lstm", return_seq=True)
        S = ag.stack(seq, axis=1)                                  # (B, L, hid)
        A = ag.layer_norm(S + self.attn(S), self.g, self.b)
        return self.head(self.grn(A[:, -1, :]))

    def attention(self):
        return self.attn.last_attn


class DeepARNet(Module):
    """LSTM over (z_{t−1}, covariates) → (μ_t, σ_t) with σ = softplus."""

    def __init__(self, hid, layers, rng, n_cov=0):
        self.cells = [LSTMCell((1 + n_cov) if i == 0 else hid, hid, rng) for i in range(layers)]
        self.mu, self.sig = Linear(hid, 1, rng), Linear(hid, 1, rng)
        self.hid = hid

    def step(self, x, states):
        new = []
        h = x
        for cell, st in zip(self.cells, states):
            hh, cc = cell(h, st)
            new.append((hh, cc))
            h = hh
        return self.mu(h), ag.softplus(self.sig(h)) + 1e-3, new

    def init(self, B):
        return [(ag.T(np.zeros((B, self.hid))), ag.T(np.zeros((B, self.hid)))) for _ in self.cells]


# ====================================================================================== data
def windows(z: np.ndarray, L: int, H: int):
    n = len(z) - L - H + 1
    if n <= 0:
        raise ValueError("Series too short for the chosen lookback and horizon.")
    idx = np.arange(L)[None, :] + np.arange(n)[:, None]
    X = z[idx]
    Y = z[np.arange(L, L + H)[None, :] + np.arange(n)[:, None]]
    return X, Y


@dataclass
class Prep:
    y: np.ndarray
    z: np.ndarray
    diff: bool
    mu: float
    sd: float

    def inverse_path(self, zpath: np.ndarray, last: float) -> np.ndarray:
        x = zpath * self.sd + self.mu
        return last + np.cumsum(x, axis=-1) if self.diff else x


def prep(y, difference: bool | None = None) -> Prep:
    y = np.asarray(y, float)
    d = (ndiffs(y, max_d=1) > 0) if difference is None else bool(difference)
    x = np.diff(y) if d else y.copy()
    mu, sd = float(np.mean(x)), float(np.std(x) or 1.0)
    return Prep(y, (x - mu) / sd, d, mu, sd)


# ====================================================================================== training
def _build(kind, L, H, cfg, rng, s):
    hid, layers = cfg["hidden"], cfg["layers"]
    if kind == "mlp":
        return MLPNet(L, H, hid * 2, layers, rng)
    if kind in ("rnn", "lstm", "gru", "bilstm"):
        return RNNNet(kind, L, H, hid, layers, rng)
    if kind == "nbeats":
        return NBeats(L, H, hid * 2, rng, False, blocks=2, layers=3)
    if kind == "nbeats_i":
        return NBeats(L, H, hid * 2, rng, True, blocks=2, layers=3, s=s)
    if kind == "nhits":
        return NHits(L, H, hid * 2, rng, pools=tuple(p for p in (max(2, L // 4), 2, 1) if p <= L))
    if kind == "patchtst":
        return PatchTST(L, H, rng, d=hid, heads=4 if hid % 4 == 0 else 1, layers=max(1, layers), ff=2 * hid)
    if kind == "tft":
        return AttnLSTM(L, H, hid, rng, heads=4 if hid % 4 == 0 else 1)
    if kind in ("informer", "autoformer"):
        from analytics import deep_tsf as TS
        heads = 4 if hid % 4 == 0 else 1
        if kind == "informer":
            return TS.Informer(L, max(1, L // 2), H, rng, d=hid, heads=heads, e_layers=max(1, layers), d_layers=1, ff=2 * hid,
                               factor=3, n_time=0, distil=layers > 1)
        k = (s if s % 2 else s + 1) if s > 1 else 5
        return TS.Autoformer(L, max(1, L // 2), H, rng, d=hid, heads=heads, e_layers=max(1, layers), d_layers=1, ff=2 * hid,
                             moving_avg=min(k, L - 1 if L % 2 == 0 else L), n_time=0)
    raise KeyError(kind)


def _fit_net(net, Xtr, Ytr, Xva, Yva, cfg, rng, progress=None, label=""):
    opt = ag.Adam(net.params(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    best, best_w, wait = np.inf, None, 0
    hist = []
    n = len(Xtr)
    bs = min(cfg["batch"], n)
    t0 = time.time()
    for ep in range(cfg["epochs"]):
        perm = rng.permutation(n)
        tl = 0.0
        if hasattr(net, "train"):
            net.train(True)
        for b0 in range(0, n, bs):
            ib = perm[b0:b0 + bs]
            opt.zero_grad()
            loss = ag.mse(net(ag.T(Xtr[ib])), Ytr[ib])
            loss.backward()
            opt.step()
            tl += float(loss.data) * len(ib)
        if hasattr(net, "train"):
            net.train(False)
        vl = float(ag.mse(net(ag.T(Xva)), Yva).data) if len(Xva) else tl / n
        hist.append((tl / n, vl))
        if vl < best - 1e-6:
            best, wait = vl, 0
            best_w = [p.data.copy() for p in net.params()]
        else:
            wait += 1
            if wait >= cfg["patience"]:
                break
        if progress and ep % 10 == 0:
            progress(ep, label)
        if time.time() - t0 > cfg.get("time_limit", 120):
            break
    if best_w is not None:
        for p, w in zip(net.params(), best_w):
            p.data = w
    if hasattr(net, "train"):
        net.train(False)
    return pd.DataFrame(hist, columns=["train", "validation"])


def _esn_fit(Xtr, Ytr, Xva, Yva, rng, units=200, rho=0.9, leak=0.3, ridge=None):
    W_in = rng.uniform(-0.5, 0.5, (units, 1))
    W = rng.uniform(-0.5, 0.5, (units, units))
    W[rng.random((units, units)) > 0.1] = 0.0
    eig = np.max(np.abs(np.linalg.eigvals(W))) or 1.0
    W *= rho / eig

    def states(X):
        h = np.zeros((len(X), units))
        for t in range(X.shape[1]):
            h = (1 - leak) * h + leak * np.tanh(X[:, t:t + 1] @ W_in.T + h @ W.T)
        return np.c_[h, X[:, -1:], np.ones(len(X))]
    Str, Sva = states(Xtr), states(Xva)
    best = None
    for lam in ([ridge] if ridge else (1e-4, 1e-3, 1e-2, 1e-1, 1, 10)):
        Wout = np.linalg.solve(Str.T @ Str + lam * np.eye(Str.shape[1]), Str.T @ Ytr)
        err = np.mean((Sva @ Wout - Yva) ** 2) if len(Xva) else 0.0
        if best is None or err < best[0]:
            best = (err, lam, Wout)
    _, lam, Wout = best

    class _ESN:
        n_params_ = Wout.size

        def __call__(self, x):
            xx = x.data if isinstance(x, ag.T) else x
            return ag.T(states(xx) @ Wout)

        def n_params(self):
            return int(Wout.size)
    return _ESN(), pd.DataFrame({"ridge λ": [lam]})


@dataclass
class DeepFit:
    kind: str
    fc: Fc
    history: list = field(default_factory=list)
    info: dict = field(default_factory=dict)


def _intervals(mean, E, levels):
    pi = {}
    if len(E) >= 5:
        for lv in levels:
            q = np.nanquantile(np.abs(E), lv / 100, axis=0)
            pi[lv] = (mean - q, mean + q)
    return pi


def forecast(y, h: int, kind: str = "lstm", lookback: int | None = None, s: int = 1, difference: bool | None = None,
             cfg: dict | None = None, seed: int = 1, levels=LEVELS, progress=None) -> DeepFit:
    """Train an ensemble of `seeds` networks on rolling windows and forecast h steps (direct multi-output). The last
    ≈20% of windows are held out for early stopping and for the conformal intervals."""
    cfg = dict(DEFAULTS, **(cfg or {}))
    if kind == "arima_ann":
        return arima_ann(y, h, s, lookback, cfg, seed, levels)
    if kind == "deepar":
        return deepar(y, h, lookback, s, difference, cfg, seed, levels, progress)
    pr = prep(y, difference)
    z = pr.z
    L = int(lookback or max(2 * h, min(3 * max(s, 1), 36), 8))
    L = min(L, len(z) - h - 4)
    X, Y = windows(z, L, h)
    nva = max(4, int(0.2 * len(X)))
    if len(X) - nva < 8:
        raise ValueError("Too few windows to train: shorten the lookback or the horizon.")
    Xtr, Ytr, Xva, Yva = X[:-nva], Y[:-nva], X[-nva:], Y[-nva:]
    last = z[-L:][None, :]
    preds, vals, hists, nets = [], [], [], []
    for k in range(int(cfg["seeds"])):
        rng = np.random.default_rng(seed + 1000 * k)
        if kind == "esn":
            net, hist = _esn_fit(Xtr, Ytr, Xva, Yva, rng)
        else:
            net = _build(kind, L, h, cfg, rng, s)
            hist = _fit_net(net, Xtr, Ytr, Xva, Yva, cfg, rng, progress, f"{kind} seed {k + 1}")
        preds.append(net(ag.T(last)).data[0])
        vals.append(net(ag.T(Xva)).data)
        hists.append(hist)
        nets.append(net)
    zp = np.mean(preds, 0)
    zva = np.mean(vals, 0)
    anchor_last = pr.y[-1]
    mean = pr.inverse_path(zp, anchor_last)
    # validation errors on the original scale, re-integrated from each window's anchor
    n = len(pr.y)
    off = 1 if pr.diff else 0
    E = []
    for j in range(nva):
        w = len(X) - nva + j                  # window index; its target starts at z index w + L → y index w + L + off
        start = w + L + off
        anchor = pr.y[start - 1]
        path = pr.inverse_path(zva[j], anchor)
        E.append(pr.y[start:start + h] - path)
    E = np.array(E)
    pi = _intervals(mean, E, levels)
    # in-sample one-step fitted values (first horizon of every window)
    fz = np.mean([net(ag.T(X)).data[:, 0] for net in nets], 0)
    fitted = np.full(n, np.nan)
    for w in range(len(X)):
        i = w + L + off
        fitted[i] = (pr.y[i - 1] + (fz[w] * pr.sd + pr.mu)) if pr.diff else fz[w] * pr.sd + pr.mu
    info = {"lookback": L, "differenced": pr.diff, "windows (train/validation)": (len(Xtr), nva), "parameters": nets[0].n_params(),
            "seeds": int(cfg["seeds"]), "validation errors": E, "epochs run": [len(hh) for hh in hists]}
    if kind == "nbeats_i":
        nets[0](ag.T(last))
        info["components"] = {k: pr.inverse_path(v[0], 0.0) if not pr.diff else (v[0] * pr.sd) for k, v in nets[0].parts.items()}
    if kind in ("patchtst", "tft"):
        nets[0](ag.T(last))
        info["attention"] = nets[0].attention()
    fc = Fc(MODELS[kind][0], mean, pi, fitted, pr.y - fitted, info)
    return DeepFit(kind, fc, hists, info)


def deepar(y, h, lookback=None, s=1, difference=None, cfg=None, seed=1, levels=LEVELS, progress=None, samples: int = 300) -> DeepFit:
    """DeepAR: one-step Gaussian likelihood with teacher forcing on windows of length L + h; forecasts by sampling
    paths and feeding the samples back."""
    cfg = dict(DEFAULTS, **(cfg or {}))
    pr = prep(y, difference)
    z = pr.z
    L = int(lookback or max(2 * h, min(3 * max(s, 1), 36), 8))
    L = min(L, len(z) - h - 4)
    T = L + h
    idx = np.arange(T)[None, :] + np.arange(len(z) - T + 1)[:, None]
    W = z[idx]
    nva = max(4, int(0.2 * len(W)))
    Wtr, Wva = W[:-nva], W[-nva:]
    hid = cfg["hidden"]
    sims_all, hists = [], []
    for k in range(int(cfg["seeds"])):
        rng = np.random.default_rng(seed + 1000 * k)
        net = DeepARNet(hid, max(1, cfg["layers"]), rng)
        opt = ag.Adam(net.params(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])

        def nll(batch):
            B = len(batch)
            st = net.init(B)
            loss = 0.0
            for t in range(1, T):
                mu, sig, st = net.step(ag.T(batch[:, t - 1:t]), st)
                loss = loss + ag.gauss_nll(batch[:, t:t + 1], mu, sig)
            return loss / (T - 1)
        best, best_w, wait, hist = np.inf, None, 0, []
        t0 = time.time()
        for ep in range(cfg["epochs"]):
            perm = rng.permutation(len(Wtr))
            tl = 0.0
            for b0 in range(0, len(Wtr), cfg["batch"]):
                ib = perm[b0:b0 + cfg["batch"]]
                opt.zero_grad()
                loss = nll(Wtr[ib])
                loss.backward()
                opt.step()
                tl += float(loss.data) * len(ib)
            vl = float(nll(Wva).data)
            hist.append((tl / len(Wtr), vl))
            if vl < best - 1e-6:
                best, wait, best_w = vl, 0, [p.data.copy() for p in net.params()]
            else:
                wait += 1
                if wait >= cfg["patience"]:
                    break
            if progress and ep % 10 == 0:
                progress(ep, f"DeepAR seed {k + 1}")
            if time.time() - t0 > cfg.get("time_limit", 120):
                break
        for p, w in zip(net.params(), best_w):
            p.data = w
        hists.append(pd.DataFrame(hist, columns=["train", "validation"]))
        # ancestral sampling
        ns = samples // int(cfg["seeds"])
        hist_z = np.repeat(z[-L:][None, :], ns, 0)
        st = net.init(ns)
        for t in range(1, L):
            _, _, st = net.step(ag.T(hist_z[:, t - 1:t]), st)
        prev = hist_z[:, -1:]
        path = []
        for _ in range(h):
            mu, sig, st = net.step(ag.T(prev), st)
            draw = mu.data + sig.data * rng.standard_normal((ns, 1))
            path.append(draw[:, 0])
            prev = draw
        sims_all.append(np.array(path).T)
    S = np.vstack(sims_all)
    paths = np.array([pr.inverse_path(p, pr.y[-1]) for p in S])
    mean = np.median(paths, 0)
    pi = {lv: (np.quantile(paths, 0.5 - lv / 200, 0), np.quantile(paths, 0.5 + lv / 200, 0)) for lv in levels}
    info = {"lookback": L, "differenced": pr.diff, "samples": len(paths), "parameters": net.n_params(), "seeds": int(cfg["seeds"])}
    fc = Fc(MODELS["deepar"][0], mean, pi, None, None, info, sims=paths)
    return DeepFit("deepar", fc, hists, info)


def arima_ann(y, h, s=1, lookback=None, cfg=None, seed=1, levels=LEVELS) -> DeepFit:
    """Zhang (2003): ARIMA captures the linear part; an MLP on lagged ARIMA residuals captures the non-linear part;
    forecast = ARIMA forecast + MLP residual forecast."""
    from analytics.fcst import arima_auto
    cfg = dict(DEFAULTS, **(cfg or {}))
    y = np.asarray(y, float)
    a = arima_auto(y, h, s)
    e = np.asarray(a.resid, float)
    e = np.where(np.isfinite(e), e, 0.0)
    L = int(lookback or max(4, min(2 * max(s, 1), 24)))
    sd = float(np.std(e) or 1.0)
    ez = e / sd
    X, Y = windows(ez, L, h)
    nva = max(4, int(0.2 * len(X)))
    preds, vals = [], []
    for k in range(int(cfg["seeds"])):
        rng = np.random.default_rng(seed + 1000 * k)
        net = MLPNet(L, h, cfg["hidden"], 1, rng)
        _fit_net(net, X[:-nva], Y[:-nva], X[-nva:], Y[-nva:], cfg, rng)
        preds.append(net(ag.T(ez[-L:][None, :])).data[0])
        vals.append(net(ag.T(X[-nva:])).data)
    corr = np.mean(preds, 0) * sd
    mean = a.mean + corr
    E = Y[-nva:] * sd - np.mean(vals, 0) * sd
    pi = _intervals(mean, E, levels) or a.pi
    info = {"ARIMA": a.info.get("order", a.name), "residual network lookback": L, "non-linear correction": corr}
    return DeepFit("arima_ann", Fc(MODELS["arima_ann"][0], mean, pi, a.fitted, a.resid, info), [], info)


def garch_lstm(returns, h: int = 1, lookback: int = 22, cfg: dict | None = None, seed: int = 1, test: int = 250) -> dict:
    """Hybrid GARCH–LSTM volatility model: the LSTM sees past squared returns and the GARCH(1,1) conditional variance
    and predicts next-period variance (trained on log variance proxies). Out-of-sample QLIKE and MSE are compared
    with GARCH(1,1) on the last `test` observations."""
    cfg = dict(DEFAULTS, **(cfg or {}))
    r = np.asarray(returns, float)
    r = r - r.mean()
    from analytics.garch import fit_garch
    g = fit_garch(r[:-test] if test else r, "garch", 1, 1, "norm", "zero")
    om, al, be = g.p_(g.names[0]), g.p_([n for n in g.names if n.startswith("alpha") or n.startswith("α")][0]), \
        g.p_([n for n in g.names if n.startswith("beta") or n.startswith("β")][0])
    s2 = np.empty(len(r))
    s2[0] = r.var()
    for t in range(1, len(r)):
        s2[t] = om + al * r[t - 1] ** 2 + be * s2[t - 1]
    proxy = r ** 2
    feats = np.c_[np.log(proxy + 1e-8), np.log(s2)]
    mu, sd = feats[:-test].mean(0), feats[:-test].std(0)
    F = (feats - mu) / sd
    target = np.log(proxy + 1e-8)
    tm, ts_ = target[:-test].mean(), target[:-test].std()
    T = (target - tm) / ts_
    idx = np.arange(lookback, len(r))
    X = np.stack([F[i - lookback:i] for i in idx])
    Yv = T[idx][:, None]
    split = len(r) - test - lookback
    rng = np.random.default_rng(seed)
    net = RNNNet("lstm", lookback, 1, cfg["hidden"], 1, rng, n_feat=2)
    nva = max(20, int(0.15 * split))
    _fit_net(net, X[:split - nva], Yv[:split - nva], X[split - nva:split], Yv[split - nva:split], dict(cfg, epochs=min(cfg["epochs"], 80)), rng)
    pred_log = net(ag.T(X[split:])).data[:, 0] * ts_ + tm
    # bias correction for log-target (mean of exp of residual on validation)
    val_log = net(ag.T(X[split - nva:split])).data[:, 0] * ts_ + tm
    adj = np.mean(proxy[idx[split - nva:split]] / np.exp(val_log))
    v_lstm = np.exp(pred_log) * adj
    v_garch = s2[idx[split:]]
    actual = proxy[idx[split:]]
    from analytics.fcst import qlike
    return {"variance (LSTM)": v_lstm, "variance (GARCH)": v_garch, "actual (r²)": actual,
            "QLIKE": {"GARCH–LSTM": float(qlike(actual, v_lstm)), "GARCH(1,1)": float(qlike(actual, v_garch))},
            "MSE": {"GARCH–LSTM": float(np.mean((actual - v_lstm) ** 2)), "GARCH(1,1)": float(np.mean((actual - v_garch) ** 2))}}


# ====================================================================================== foundation models
def foundation_available() -> dict:
    """Chronos-Bolt and TimesFM 2.5 run in NumPy (analytics.foundation_np) with the official weights downloaded once from
    the Hugging Face Hub; TimeGPT needs only the researcher's Nixtla key."""
    return {"chronos": True, "timesfm": True, "timegpt": True}


_FM_CACHE: dict = {}


def _fm_model(kind: str, size: str = "small", progress=None):
    from analytics import foundation_np as FN
    key = (kind, size)
    if key not in _FM_CACHE:
        _FM_CACHE.clear()                                    # keep one large model in memory at a time
        _FM_CACHE[key] = FN.ChronosBolt.from_pretrained(size, progress) if kind == "chronos" else FN.TimesFM25.from_pretrained(progress=progress)
    return _FM_CACHE[key]


def chronos_forecast(y, h, size: str = "small", levels=LEVELS, progress=None, model=None) -> Fc:
    m = model or _fm_model("chronos", size, progress)
    Q = m.predict(np.asarray(y, float), h)                   # (9, h) for q = 0.1 … 0.9
    qs = [round(q, 2) for q in m.q]
    pi = {}
    for lv in levels:
        lo, hi = round(0.5 - lv / 200, 2), round(0.5 + lv / 200, 2)
        if lo in qs and hi in qs:
            pi[lv] = (Q[qs.index(lo)], Q[qs.index(hi)])
    if not pi:                                               # 95% is outside the 10–90% grid: report the 80% band
        pi[80] = (Q[qs.index(0.1)], Q[qs.index(0.9)])
    return Fc(FOUNDATION["chronos"][0] + f" [{size}]", Q[qs.index(0.5)], pi, None, None, {"zero-shot": True, "quantiles": Q, "levels": qs})


def timesfm_forecast(y, h, levels=LEVELS, progress=None, model=None) -> Fc:
    m = model or _fm_model("timesfm", progress=progress)
    point, Q = m.forecast(np.asarray(y, float), h, max_context=min(1024, max(32, len(y))))
    pi = {80: (Q[:, 1], Q[:, 9])}
    return Fc(FOUNDATION["timesfm"][0], point, pi, None, None, {"zero-shot": True, "quantiles": Q[:, 1:].T})


def timegpt_forecast(y, h, api_key: str, dates=None, freq: str | None = None, levels=LEVELS, timeout: int = 60) -> Fc:
    """Nixtla TimeGPT REST API (the researcher's own key; nothing is stored)."""
    import requests
    y = np.asarray(y, float)
    if dates is None:
        dates = pd.date_range("2000-01-01", periods=len(y), freq="MS")
        freq = freq or "MS"
    dates = pd.to_datetime(pd.Index(dates))
    freq = freq or pd.infer_freq(dates) or "MS"
    body = {"series": {"sizes": [len(y)], "y": [float(v) for v in y]}, "freq": freq, "h": int(h), "level": [int(lv) for lv in levels],
            "model": "timegpt-1", "clean_ex_first": True}
    r = requests.post("https://api.nixtla.io/v2/forecast", json=body, headers={"Authorization": f"Bearer {api_key}"}, timeout=timeout)
    if r.status_code != 200:
        raise RuntimeError(f"TimeGPT API error {r.status_code}: {r.text[:300]}")
    js = r.json()
    mean = np.asarray(js["mean"], float)
    iv = js.get("intervals") or {}
    pi = {}
    for lv in levels:
        lo, hi = iv.get(f"lo-{lv}"), iv.get(f"hi-{lv}")
        if lo is not None and hi is not None:
            pi[lv] = (np.asarray(lo, float), np.asarray(hi, float))
    return Fc(FOUNDATION["timegpt"][0], mean, pi, None, None, {"zero-shot": True, "freq": freq})


# ====================================================================================== evaluation
def holdout(y, h: int, kinds, test: int, s: int = 1, cfg=None, lookback=None, seed=1, progress=None) -> tuple:
    """Train each model on y[:-test], forecast `test` steps (≤ h steps at a time from the cut) and report accuracy
    against seasonal-naive; then retrain on the full series and forecast h."""
    from analytics.fcst import accuracy, naive, snaive
    y = np.asarray(y, float)
    tr, te = y[:-test], y[-test:]
    acc, full = [], {}
    for i, k in enumerate(kinds):
        if progress:
            progress(i / len(kinds), MODELS.get(k, (k,))[0])
        try:
            ho = forecast(tr, test, k, lookback, s, cfg=cfg, seed=seed)
            acc.append({"Model": MODELS[k][0], "key": k, **accuracy(te, ho.fc.mean, tr, s)})
            full[k] = forecast(y, h, k, lookback, s, cfg=cfg, seed=seed)
        except Exception as e:  # noqa: BLE001
            acc.append({"Model": MODELS.get(k, (k,))[0], "key": k, "error": str(e)[:120]})
    bench = snaive(tr, test, s) if s > 1 else naive(tr, test)
    acc.append({"Model": bench.name + " (benchmark)", "key": "bench", **accuracy(te, bench.mean, tr, s)})
    return pd.DataFrame(acc), full
