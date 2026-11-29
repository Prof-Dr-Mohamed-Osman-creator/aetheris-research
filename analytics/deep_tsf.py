"""Long-sequence Transformers for forecasting: Informer (Zhou et al. 2021) and Autoformer (Wu et al. 2021).

Both are written on analytics.autograd and follow the official PyTorch code layer by layer (zhouhaoyi/Informer2020,
thuml/Autoformer) — embeddings (circular token convolution, sinusoidal positions, time-feature linear), ProbSparse
self-attention with the max-mean sparsity measure and the cumulative-sum initial context, self-attention distilling
(circular conv + batch norm + ELU + max-pool), the generative-style decoder with the "mix" head layout; Autoformer's
series decomposition with replicate-padded moving averages, the auto-correlation mechanism with top-k time-delay
aggregation (inference form, per sample), the progressive trend accumulation and the seasonal layer norm.
tests/test_deep.py checks outputs and gradients against the official modules with identical weights.
"""
from __future__ import annotations

import math

import numpy as np

from analytics import autograd as ag
from analytics.deep_fcst import Linear, Module


# ====================================================================================== shared pieces
def _circ_conv(x, W, b=None):
    """Conv1d(kernel 3, padding 1, circular) on (B, L, C_in) with W (C_out, C_in, 3)."""
    xp = ag.concat([x[:, -1:, :], x, x[:, :1, :]], axis=1)
    L = x.shape[1]
    out = 0.0
    for k in range(3):
        out = out + xp[:, k:k + L, :] @ W[:, :, k].transpose()
    return out + b if b is not None else out


def _kaiming_conv(rng, c_out, c_in, k=3):
    gain = math.sqrt(2.0 / (1 + 0.01 ** 2))                       # leaky_relu, fan_in
    std = gain / math.sqrt(c_in * k)
    return ag.param(rng.normal(0, std, (c_out, c_in, k)))


def sinusoid(L, d):
    pe = np.zeros((L, d))
    pos = np.arange(L)[:, None]
    div = np.exp(np.arange(0, d, 2) * -(math.log(10000.0) / d))
    pe[:, 0::2] = np.sin(pos * div)
    pe[:, 1::2] = np.cos(pos * div)
    return pe


class DataEmbedding(Module):
    """Value (circular conv) + time features (linear, 'timeF') [+ sinusoidal position]."""

    def __init__(self, c_in, d, n_time, rng, position=True, bias=False):
        self.W = _kaiming_conv(rng, d, c_in)
        kb = 1 / math.sqrt(3 * c_in)
        self.b = ag.param(rng.uniform(-kb, kb, d)) if bias else None          # Informer's convolution and linear have biases
        self.temporal = Linear(n_time, d, rng, bias=bias) if n_time else None
        self.position = position
        self.d = d

    def __call__(self, x, mark=None):
        out = _circ_conv(x, self.W, self.b)
        if self.temporal is not None and mark is not None:
            out = out + self.temporal(ag.T(mark))
        if self.position:
            out = out + sinusoid(x.shape[1], self.d)
        return out


def _ln_params(d):
    return ag.param(np.ones(d)), ag.param(np.zeros(d))


def _act(name):
    return ag.relu if name == "relu" else (lambda z: 0.5 * z * (1 + _erf(z / math.sqrt(2))))


def _erf(x):
    """erf with its derivative (for the exact GELU used by torch.nn.functional.gelu)."""
    from scipy.special import erf
    x = ag._t(x)
    return ag.T(erf(x.data), (x,), lambda g: (g * 2 / math.sqrt(math.pi) * np.exp(-x.data ** 2),))


# ====================================================================================== Informer
class ProbAttention:
    def __init__(self, mask_flag, factor, rng=None, sampler=None):
        self.mask_flag, self.factor = mask_flag, factor
        self.rng = rng or np.random.default_rng(0)
        self.sampler = sampler                                     # optional hook returning index_sample (tests)

    def __call__(self, q, k, v):                                   # (B, L, H, E)
        B, LQ, H, D = q.shape
        LK = k.shape[1]
        Q, K, V = q.transpose(0, 2, 1, 3), k.transpose(0, 2, 1, 3), v.transpose(0, 2, 1, 3)
        U = min(self.factor * int(np.ceil(np.log(LK))), LK)
        u = min(self.factor * int(np.ceil(np.log(LQ))), LQ)
        idx_s = self.sampler(LK, LQ, U) if self.sampler else self.rng.integers(0, LK, (LQ, U))
        # sparsity measure M = max − mean over sampled keys (no gradient flows through the selection in PyTorch either:
        # topk indices are discrete; the scores used afterwards are recomputed from Q and K)
        Ks = K.data[:, :, idx_s, :]                                 # (B, H, LQ, U, D)
        qk = np.einsum("bhld,bhlud->bhlu", Q.data, Ks)
        M = qk.max(-1) - qk.sum(-1) / LK
        top = np.argpartition(-M, u - 1, axis=-1)[..., :u]          # (B, H, u)
        bi, hi = np.arange(B)[:, None, None], np.arange(H)[None, :, None]
        Qr = Q[bi, hi, top, :]                                       # (B, H, u, D)
        scores = (Qr @ K.transpose(0, 1, 3, 2)) * (1.0 / math.sqrt(D))
        if self.mask_flag:
            ctx0 = ag.cumsum(V, axis=2)
            mask = np.triu(np.ones((LQ, LK), bool), 1)[top]         # (B, H, u, LK)
            scores = scores + np.where(mask, -1e30, 0.0)
        else:
            ctx0 = V.mean(axis=2, keepdims=True) * np.ones((1, 1, LQ, 1))
        A = ag.softmax(scores, axis=-1)
        upd = A @ V                                                  # (B, H, u, D)
        sel = np.zeros((B, H, LQ, 1))
        sel[bi, hi, top, 0] = 1.0
        ctx = ctx0 * (1.0 - sel) + ag.scatter((B, H, LQ, D), (bi, hi, top), upd)
        return ctx.transpose(0, 2, 1, 3)                             # (B, LQ, H, D)


class FullAttention:
    def __init__(self, mask_flag):
        self.mask_flag = mask_flag

    def __call__(self, q, k, v):
        B, L, H, E = q.shape
        S = k.shape[1]
        s = (q.transpose(0, 2, 1, 3) @ k.transpose(0, 2, 3, 1)) * (1.0 / math.sqrt(E))
        if self.mask_flag:
            s = s + np.where(np.triu(np.ones((L, S), bool), 1), -1e30, 0.0)
        A = ag.softmax(s, axis=-1)
        return (A @ v.transpose(0, 2, 1, 3)).transpose(0, 2, 1, 3)


class AttentionLayer(Module):
    def __init__(self, inner, d, heads, rng, mix=False):
        self.inner = inner
        self.q, self.k, self.v, self.o = (Linear(d, d, rng) for _ in range(4))
        self.h, self.mix = heads, mix

    def __call__(self, x, cross=None):
        cross = x if cross is None else cross
        B, L, _ = x.shape
        S = cross.shape[1]
        H = self.h
        out = self.inner(self.q(x).reshape(B, L, H, -1), self.k(cross).reshape(B, S, H, -1), self.v(cross).reshape(B, S, H, -1))
        if self.mix:
            out = out.transpose(0, 2, 1, 3)
        return self.o(out.reshape(B, L, -1))


class _FF(Module):
    """Conv1d(kernel 1) × 2 = position-wise feed-forward."""

    def __init__(self, d, ff, rng, bias=True):
        self.c1, self.c2 = Linear(d, ff, rng, bias=bias), Linear(ff, d, rng, bias=bias)


class InfEncoderLayer(Module):
    def __init__(self, attn, d, ff, rng, act="gelu"):
        self.attn, self.ff = attn, _FF(d, ff, rng)
        self.g1, self.b1 = _ln_params(d)
        self.g2, self.b2 = _ln_params(d)
        self.act = _act(act)

    def __call__(self, x):
        x = ag.layer_norm(x + self.attn(x), self.g1, self.b1)
        y = self.ff.c2(self.act(self.ff.c1(x)))
        return ag.layer_norm(x + y, self.g2, self.b2)


class DistilConv(Module):
    """Conv1d(k=3, circular) → BatchNorm1d → ELU → MaxPool1d(3, stride 2, padding 1)."""

    def __init__(self, d, rng):
        k = 1 / math.sqrt(3 * d)
        self.W = ag.param(rng.uniform(-k, k, (d, d, 3)))
        self.b = ag.param(rng.uniform(-k, k, d))
        self.gamma, self.beta = ag.param(np.ones(d)), ag.param(np.zeros(d))
        self.rm, self.rv = np.zeros(d), np.ones(d)
        self.training = True

    def __call__(self, x):
        y = _circ_conv(x, self.W, self.b)                            # (B, L, d)
        if self.training:
            mu = y.mean(axis=(0, 1), keepdims=True)
            var = ((y - mu) * (y - mu)).mean(axis=(0, 1), keepdims=True)
            n = y.shape[0] * y.shape[1]
            self.rm = 0.9 * self.rm + 0.1 * mu.data.ravel()
            self.rv = 0.9 * self.rv + 0.1 * var.data.ravel() * n / max(n - 1, 1)
            y = (y - mu) / ag.sqrt(var + 1e-5) * self.gamma + self.beta
        else:
            y = (y - self.rm) / np.sqrt(self.rv + 1e-5) * self.gamma + self.beta
        y = ag.elu(y)
        L = y.shape[1]
        Lo = (L + 2 - 3) // 2 + 1
        pad = ag.concat([ag.T(np.full((y.shape[0], 1, y.shape[2]), -np.inf)), y, ag.T(np.full((y.shape[0], 1, y.shape[2]), -np.inf))], axis=1)
        win = np.arange(Lo)[:, None] * 2 + np.arange(3)[None, :]     # (Lo, 3) into the padded axis
        P = pad.data[:, win, :]                                      # (B, Lo, 3, d)
        am = P.argmax(2)                                             # (B, Lo, d)
        B, d = y.shape[0], y.shape[2]
        rows = win[np.arange(Lo)[None, :, None], am]                 # padded positions
        return pad[np.arange(B)[:, None, None], rows, np.arange(d)[None, None, :]]


class InfDecoderLayer(Module):
    def __init__(self, self_attn, cross_attn, d, ff, rng, act="gelu"):
        self.sa, self.ca, self.ff = self_attn, cross_attn, _FF(d, ff, rng)
        self.g1, self.b1 = _ln_params(d)
        self.g2, self.b2 = _ln_params(d)
        self.g3, self.b3 = _ln_params(d)
        self.act = _act(act)

    def __call__(self, x, cross):
        x = ag.layer_norm(x + self.sa(x), self.g1, self.b1)
        x = ag.layer_norm(x + self.ca(x, cross), self.g2, self.b2)
        y = self.ff.c2(self.act(self.ff.c1(x)))
        return ag.layer_norm(x + y, self.g3, self.b3)


class Informer(Module):
    def __init__(self, seq_len, label_len, pred_len, rng, d=32, heads=4, e_layers=2, d_layers=1, ff=64, factor=5,
                 n_time=1, distil=True, act="gelu", attn="prob", c_in=1, mix=True):
        self.L, self.LL, self.H = seq_len, label_len, pred_len
        Attn = (lambda m: ProbAttention(m, factor, rng)) if attn == "prob" else FullAttention
        self.enc_emb = DataEmbedding(c_in, d, n_time, rng, bias=True)
        self.dec_emb = DataEmbedding(c_in, d, n_time, rng, bias=True)
        self.enc = [InfEncoderLayer(AttentionLayer(Attn(False), d, heads, rng), d, ff, rng, act) for _ in range(e_layers)]
        self.conv = [DistilConv(d, rng) for _ in range(e_layers - 1)] if distil else []
        self.eg, self.eb = _ln_params(d)
        self.dec = [InfDecoderLayer(AttentionLayer(Attn(True), d, heads, rng, mix=mix), AttentionLayer(FullAttention(False), d, heads, rng),
                                    d, ff, rng, act) for _ in range(d_layers)]
        self.dg, self.db = _ln_params(d)
        self.proj = Linear(d, c_in, rng)

    def params(self):
        out = super().params()
        for lay in self.enc:
            out += lay.attn.params()
        for lay in self.dec:
            out += lay.sa.params() + lay.ca.params()
        seen, uniq = set(), []
        for p in out:
            if id(p) not in seen:
                seen.add(id(p))
                uniq.append(p)
        return uniq

    def train(self, flag=True):
        for c in self.conv:
            c.training = flag

    def __call__(self, x_enc, mark_enc=None, x_dec=None, mark_dec=None):
        if x_enc.ndim == 2:
            x_enc = x_enc.reshape(x_enc.shape[0], x_enc.shape[1], 1)
        if x_dec is None:
            B = x_enc.shape[0]
            x_dec = ag.concat([x_enc[:, -self.LL:, :], ag.T(np.zeros((B, self.H, x_enc.shape[2])))], axis=1)
        e = self.enc_emb(x_enc, mark_enc)
        if self.conv:
            for lay, cv in zip(self.enc[:-1], self.conv):
                e = cv(lay(e))
            e = self.enc[-1](e)
        else:
            for lay in self.enc:
                e = lay(e)
        e = ag.layer_norm(e, self.eg, self.eb)
        z = self.dec_emb(x_dec, mark_dec)
        for lay in self.dec:
            z = lay(z, e)
        z = ag.layer_norm(z, self.dg, self.db)
        out = self.proj(z)[:, -self.H:, :]
        return out.reshape(out.shape[0], -1) if out.shape[2] == 1 else out


# ====================================================================================== Autoformer
def moving_avg_matrix(L, k):
    """Replicate-padded centred moving average as an (L × L) matrix (AvgPool1d over [front, x, end])."""
    p = (k - 1) // 2
    M = np.zeros((L, L))
    for t in range(L):
        for j in range(t - p, t - p + k):
            M[t, min(max(j, 0), L - 1)] += 1.0 / k
    return M


def decomp(x, k):
    trend = moving_avg_matrix(x.shape[1], k) @ x
    return x - trend, trend


class AutoCorrelation:
    """Inference form of the auto-correlation (per-sample top-k delays, softmax weights, rolled values)."""

    def __init__(self, factor=1):
        self.factor = factor

    def __call__(self, q, k, v):                                    # (B, L, H, E)
        B, L, H, E = q.shape
        S = v.shape[1]
        if L > S:
            z = ag.T(np.zeros((B, L - S, H, E)))
            v, k = ag.concat([v, z], axis=1), ag.concat([k, z], axis=1)
        else:
            v, k = v[:, :L], k[:, :L]
        Q, K, V = q.transpose(0, 2, 3, 1), k.transpose(0, 2, 3, 1), v.transpose(0, 2, 3, 1)   # (B, H, E, L)
        corr = ag.circ_xcorr(Q, K)                                      # corr[..., τ] = Σ_t q_{t+τ} k_t = irfft(Q·conj K)
        top_k = int(self.factor * math.log(L))
        mv = corr.mean(axis=(1, 2))                                     # (B, L)
        delay = np.argsort(-mv.data, axis=-1, kind="stable")[:, :top_k]   # (B, k)
        w = ag.softmax(mv[np.arange(B)[:, None], delay], axis=-1)      # (B, k)
        agg = 0.0
        bi, hi, ei = np.arange(B)[:, None, None, None], np.arange(H)[None, :, None, None], np.arange(E)[None, None, :, None]
        for i in range(top_k):
            idx = (np.arange(L)[None, :] + delay[:, i:i + 1]) % L        # (B, L)
            pat = V[bi, hi, ei, idx[:, None, None, :]]
            agg = agg + pat * w[:, i].reshape(B, 1, 1, 1)
        self.last_delays = delay
        return agg.transpose(0, 3, 1, 2)                                # (B, L, H, E)


class SeasonalNorm(Module):
    def __init__(self, d):
        self.g, self.b = _ln_params(d)

    def __call__(self, x):
        xh = ag.layer_norm(x, self.g, self.b)
        return xh - xh.mean(axis=1, keepdims=True)


class AutoEncoderLayer(Module):
    def __init__(self, d, heads, ff, k, rng, act="gelu", factor=1):
        self.attn = AttentionLayer(AutoCorrelation(factor), d, heads, rng)
        self.ff = _FF(d, ff, rng, bias=False)
        self.k, self.act = k, _act(act)

    def __call__(self, x):
        x, _ = decomp(x + self.attn(x), self.k)
        y = self.ff.c2(self.act(self.ff.c1(x)))
        res, _ = decomp(x + y, self.k)
        return res


class AutoDecoderLayer(Module):
    def __init__(self, d, heads, ff, k, c_out, rng, act="gelu", factor=1):
        self.sa = AttentionLayer(AutoCorrelation(factor), d, heads, rng)
        self.ca = AttentionLayer(AutoCorrelation(factor), d, heads, rng)
        self.ff = _FF(d, ff, rng, bias=False)
        kk = 1 / math.sqrt(3 * d)
        self.Wp = ag.param(rng.uniform(-kk, kk, (c_out, d, 3)))
        self.k, self.act = k, _act(act)

    def __call__(self, x, cross):
        x, t1 = decomp(x + self.sa(x), self.k)
        x, t2 = decomp(x + self.ca(x, cross), self.k)
        y = self.ff.c2(self.act(self.ff.c1(x)))
        x, t3 = decomp(x + y, self.k)
        return x, _circ_conv(t1 + t2 + t3, self.Wp)


class Autoformer(Module):
    def __init__(self, seq_len, label_len, pred_len, rng, d=32, heads=4, e_layers=2, d_layers=1, ff=64, moving_avg=25,
                 n_time=1, act="gelu", factor=1, c_in=1):
        self.L, self.LL, self.H = seq_len, label_len, pred_len
        self.k = moving_avg if moving_avg % 2 == 1 else moving_avg + 1
        self.enc_emb = DataEmbedding(c_in, d, n_time, rng, position=False)
        self.dec_emb = DataEmbedding(c_in, d, n_time, rng, position=False)
        self.enc = [AutoEncoderLayer(d, heads, ff, self.k, rng, act, factor) for _ in range(e_layers)]
        self.enorm = SeasonalNorm(d)
        self.dec = [AutoDecoderLayer(d, heads, ff, self.k, c_in, rng, act, factor) for _ in range(d_layers)]
        self.dnorm = SeasonalNorm(d)
        self.proj = Linear(d, c_in, rng)
        self.last_trend = self.last_season = None

    def params(self):
        out = super().params()
        for lay in self.enc:
            out += lay.attn.params()
        for lay in self.dec:
            out += lay.sa.params() + lay.ca.params()
        seen, uniq = set(), []
        for p in out:
            if id(p) not in seen:
                seen.add(id(p))
                uniq.append(p)
        return uniq

    def train(self, flag=True):
        pass

    def __call__(self, x_enc, mark_enc=None, x_dec=None, mark_dec=None):
        if x_enc.ndim == 2:
            x_enc = x_enc.reshape(x_enc.shape[0], x_enc.shape[1], 1)
        B, _, C = x_enc.shape
        mean = x_enc.mean(axis=1, keepdims=True) * np.ones((1, self.H, 1))
        seas, trend = decomp(x_enc, self.k)
        trend_init = ag.concat([trend[:, -self.LL:, :], mean], axis=1)
        seas_init = ag.concat([seas[:, -self.LL:, :], ag.T(np.zeros((B, self.H, C)))], axis=1)
        e = self.enc_emb(x_enc, mark_enc)
        for lay in self.enc:
            e = lay(e)
        e = self.enorm(e)
        z = self.dec_emb(seas_init, mark_dec)
        trend = trend_init
        for lay in self.dec:
            z, rt = lay(z, e)
            trend = trend + rt
        z = self.proj(self.dnorm(z))
        self.last_trend, self.last_season = trend.data[:, -self.H:, :], z.data[:, -self.H:, :]
        out = (trend + z)[:, -self.H:, :]
        return out.reshape(out.shape[0], -1) if out.shape[2] == 1 else out
