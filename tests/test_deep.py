"""v1.13 §3.5: autodiff engine and deep forecasters. Layers are checked against PyTorch (when installed) with the
same weights: forward outputs and gradients."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analytics import autograd as ag  # noqa: E402
from analytics import deep_fcst as D  # noqa: E402

torch = pytest.importorskip("torch") if os.environ.get("AETHERIS_TORCH_TESTS") else None


def _fd_check(f, x, eps=1e-6):
    v, g = ag.grad_of(f, x)
    num = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        xp, xm = x.copy(), x.copy()
        xp[i] += eps
        xm[i] -= eps
        num[i] = (f(ag.T(xp)).data - f(ag.T(xm)).data) / (2 * eps)
    return np.abs(g - num).max() / max(1e-12, np.abs(num).max())


def test_autograd_finite_differences():
    rng = np.random.default_rng(0)
    W = rng.normal(size=(4, 3))
    x = rng.normal(size=(5, 4))

    def f(w):
        h = ag.tanh(ag.T(x) @ w)
        z = ag.layer_norm(h * ag.softmax(h, -1), np.ones(3), np.zeros(3))
        return (ag.gelu(z) ** 2).mean() + ag.log(ag.softplus(h) + 1).sum() + ag.gauss_nll(0.3, h, ag.exp(0.1 * h))
    assert _fd_check(f, W) < 1e-6


def test_broadcast_power_gradient():
    a = np.array([2.0, 2.5, 3.0])

    def f(t):
        return (t[0] ** a).sum()                           # scalar ** vector must reduce the gradient to a scalar
    assert _fd_check(f, np.array([1.3])) < 1e-6


@pytest.mark.skipif(torch is None, reason="set AETHERIS_TORCH_TESTS=1 with PyTorch installed")
def test_layers_match_pytorch():
    import torch.nn as nn
    rng = np.random.default_rng(1)
    B, L, d, H = 3, 7, 1, 8
    X = rng.normal(size=(B, L, d))
    for kind, tcls, mycls in (("lstm", nn.LSTM, D.LSTMCell), ("gru", nn.GRU, D.GRUCell), ("rnn", nn.RNN, D.RNNCell)):
        tm = tcls(d, H, batch_first=True).double()
        cell = mycls(d, H, rng)
        cell.W_ih.data = tm.weight_ih_l0.detach().numpy().copy()
        cell.W_hh.data = tm.weight_hh_l0.detach().numpy().copy()
        cell.b_ih.data = tm.bias_ih_l0.detach().numpy().copy()
        cell.b_hh.data = tm.bias_hh_l0.detach().numpy().copy()
        xt = torch.tensor(X, requires_grad=True)
        out, _ = tm(xt)
        out[:, -1, :].pow(2).sum().backward()
        xa = ag.param(X)
        h = D.run_rnn([cell], xa, kind)
        (h * h).sum().backward()
        assert np.allclose(h.data, out[:, -1, :].detach().numpy(), atol=1e-10), kind
        assert np.allclose(xa.grad, xt.grad.numpy(), atol=1e-9), kind
        assert np.allclose(cell.W_hh.grad, tm.weight_hh_l0.grad.numpy(), atol=1e-9), kind
    # transformer encoder layer (post-norm, GELU tanh, no dropout)
    dm, nh = 8, 2
    tl = nn.TransformerEncoderLayer(dm, nh, 16, dropout=0.0, activation=lambda z: nn.functional.gelu(z, approximate="tanh"),
                                    batch_first=True).double()
    my = D.EncoderLayer(dm, nh, 16, rng)
    my.attn.in_W.data = tl.self_attn.in_proj_weight.detach().numpy().copy()
    my.attn.in_b.data = tl.self_attn.in_proj_bias.detach().numpy().copy()
    my.attn.out.W.data = tl.self_attn.out_proj.weight.detach().numpy().copy()
    my.attn.out.b.data = tl.self_attn.out_proj.bias.detach().numpy().copy()
    my.l1.W.data, my.l1.b.data = tl.linear1.weight.detach().numpy().copy(), tl.linear1.bias.detach().numpy().copy()
    my.l2.W.data, my.l2.b.data = tl.linear2.weight.detach().numpy().copy(), tl.linear2.bias.detach().numpy().copy()
    Z = rng.normal(size=(2, 5, dm))
    zt = torch.tensor(Z, requires_grad=True)
    ot = tl(zt)
    ot.pow(3).sum().backward()
    za = ag.param(Z)
    om = my(za)
    (om ** 3).sum().backward()
    assert np.allclose(om.data, ot.detach().numpy(), atol=1e-9)
    assert np.allclose(za.grad, zt.grad.numpy(), atol=1e-8)
    assert np.allclose(my.attn.in_W.grad, tl.self_attn.in_proj_weight.grad.numpy(), atol=1e-8)


def _series(n=160, s=12, seed=3):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    return 50 + 0.3 * t + 6 * np.sin(2 * np.pi * t / s) + rng.normal(0, 1.0, n)


@pytest.mark.parametrize("kind", ["mlp", "lstm", "gru", "bilstm", "nbeats", "nbeats_i", "nhits", "esn", "patchtst", "tft"])
def test_models_learn_and_beat_naive(kind):
    from analytics.fcst import accuracy, naive
    y = _series()
    tr, te = y[:-12], y[-12:]
    cfg = dict(epochs=60, seeds=1, hidden=16, layers=1, patience=15, time_limit=60)
    f = D.forecast(tr, 12, kind, lookback=24, s=12, cfg=cfg)
    assert f.fc.mean.shape == (12,) and np.isfinite(f.fc.mean).all()
    assert 80 in f.fc.pi and np.all(f.fc.pi[80][1] >= f.fc.pi[80][0])
    a = accuracy(te, f.fc.mean, tr, 12)["RMSE"]
    b = accuracy(te, naive(tr, 12).mean, tr, 12)["RMSE"]
    assert a < b, (kind, a, b)


def test_deepar_and_hybrid():
    y = _series()
    cfg = dict(epochs=25, seeds=1, hidden=12, layers=1, patience=10)
    f = D.forecast(y, 6, "deepar", lookback=12, s=12, cfg=cfg)
    assert f.fc.sims.shape[1] == 6 and np.all(f.fc.pi[95][1] > f.fc.pi[95][0])
    g = D.forecast(y, 6, "arima_ann", s=12, cfg=dict(cfg, epochs=30))
    assert np.isfinite(g.fc.mean).all()
