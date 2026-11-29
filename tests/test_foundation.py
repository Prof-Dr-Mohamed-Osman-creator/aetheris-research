"""v1.13.1: Chronos-Bolt and TimesFM 2.5 in NumPy, Informer and Autoformer on the platform's autodiff — each checked
against the forecasts of the OFFICIAL PyTorch code for the same weights (fixtures made by tools/make_v113_fixtures.py,
so these tests need no PyTorch)."""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
FX = os.path.join(ROOT, "tests", "fixtures", "v113")

from analytics import autograd as ag  # noqa: E402
from analytics import deep_tsf as T  # noqa: E402
from analytics import foundation_np as FN  # noqa: E402


def test_chronos_bolt_matches_official():
    m = FN.ChronosBolt(json.load(open(os.path.join(FX, "chronos_config.json"))), FN.read_safetensors(os.path.join(FX, "chronos.safetensors")))
    e = np.load(os.path.join(FX, "chronos_expected.npz"))
    for h, key in ((12, "q12"), (30, "q30")):                       # 30 > prediction_length: the official long-horizon heuristic
        q = m.predict(e["y"], h)
        assert q.shape == (9, h)
        assert np.abs(q - e[key]).max() / np.abs(e[key]).max() < 2e-6


def test_timesfm25_matches_official():
    m = FN.TimesFM25(FN.read_safetensors(os.path.join(FX, "timesfm.safetensors")))
    e = np.load(os.path.join(FX, "timesfm_expected.npz"))
    point, Q = m.forecast(e["y"], 200, max_context=256, max_horizon=256)    # two autoregressive output patches
    assert np.abs(point - e["point"]).max() / np.abs(e["point"]).max() < 2e-6
    assert np.abs(Q - e["quantiles"]).max() / np.abs(e["quantiles"]).max() < 2e-6


def test_safetensors_bf16_and_half():
    import struct
    import tempfile
    a = np.random.default_rng(0).normal(size=(4, 3)).astype(np.float32)
    bf = (a.view(np.uint32) >> 16).astype(np.uint16)
    hdr = json.dumps({"x": {"dtype": "BF16", "shape": [4, 3], "data_offsets": [0, bf.nbytes]}}).encode()
    p = os.path.join(tempfile.mkdtemp(), "t.safetensors")
    with open(p, "wb") as fh:
        fh.write(struct.pack("<Q", len(hdr)) + hdr + bf.tobytes())
    x = FN.read_safetensors(p)["x"]
    assert np.abs(x - a).max() < 1e-2 and x.dtype == np.float32
    assert FN.read_safetensors(p, half_above=1)["x"].dtype == np.float16


def _load(net, f):
    for i, p in enumerate(net.params()):
        assert p.data.shape == f[f"p{i}"].shape
        p.data = f[f"p{i}"].copy()


def test_informer_matches_official():
    f = np.load(os.path.join(FX, "informer.npz"))
    net = T.Informer(24, 12, 6, np.random.default_rng(0), d=16, heads=4, e_layers=2, d_layers=1, ff=32, factor=2, n_time=1, distil=True)
    _load(net, f)
    net.train(False)
    cnt = [0]

    def sampler(LK, LQ, U):                                         # the same key samples the fixture fed to torch.randint
        s = np.random.default_rng(cnt[0]).integers(0, LK, (LQ, U))
        cnt[0] += 1
        return s
    for lay in net.enc:
        lay.attn.inner.sampler = sampler
    for lay in net.dec:
        lay.sa.inner.sampler = sampler
    out = net(ag.T(f["x"]), f["me"], None, f["md"]).data
    assert np.abs(out - f["out"]).max() < 1e-6


def test_autoformer_matches_official():
    f = np.load(os.path.join(FX, "autoformer.npz"))
    net = T.Autoformer(24, 12, 6, np.random.default_rng(0), d=16, heads=4, e_layers=2, d_layers=1, ff=32, moving_avg=5, n_time=1)
    _load(net, f)
    out = net(ag.T(f["x"]), f["me"], None, f["md"]).data
    assert np.abs(out - f["out"]).max() < 1e-10


def test_new_autograd_ops():
    from test_deep import _fd_check
    rng = np.random.default_rng(2)
    A, B = rng.normal(size=(2, 3, 8)), rng.normal(size=(2, 3, 8))
    assert _fd_check(lambda q: (ag.circ_xcorr(q, B) ** 2).sum() + (ag.circ_xcorr(B, q) ** 3).sum(), A) < 1e-6
    assert _fd_check(lambda q: (ag.cumsum(q, axis=1) ** 2).sum() + ag.elu(q).sum(), A) < 1e-6
    corr = ag.circ_xcorr(A, B).data
    assert np.allclose(corr, np.fft.irfft(np.fft.rfft(A) * np.conj(np.fft.rfft(B)), n=8))


def test_informer_autoformer_learn():
    from analytics import deep_fcst as D
    from analytics.fcst import accuracy, naive
    from test_deep import _series
    y = _series()
    tr, te = y[:-12], y[-12:]
    for kind in ("informer", "autoformer"):
        f = D.forecast(tr, 12, kind, lookback=24, s=12, cfg=dict(epochs=40, seeds=1, hidden=16, layers=2, patience=12))
        assert np.isfinite(f.fc.mean).all()
        assert accuracy(te, f.fc.mean, tr, 12)["RMSE"] < accuracy(te, naive(tr, 12).mean, tr, 12)["RMSE"], kind
