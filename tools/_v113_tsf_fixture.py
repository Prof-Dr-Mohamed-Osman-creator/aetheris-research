"""Helper for tools/make_v113_fixtures.py: Informer or Autoformer from the official repository with random weights,
copied into the platform model (same parameter order as analytics.deep_tsf) and saved with the official output."""
import os
import sys
import types

import numpy as np
import torch

name, REF, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REF, "Informer2020" if name == "informer" else "Autoformer"))
sys.path.insert(1, ROOT)
from analytics import deep_tsf as T  # noqa: E402

L, LL, H, d, h, B = 24, 12, 6, 16, 4, 3
rng = np.random.default_rng(0)
torch.manual_seed(0)


def cp(dst, t):
    dst.data = t.detach().numpy().astype(float).copy()


def cpl(m, t):
    cp(m.W, t.weight)
    if m.b is not None:
        cp(m.b, t.bias)


def cpc(m, t):
    cp(m.W, t.weight[:, :, 0])
    if m.b is not None and t.bias is not None:
        cp(m.b, t.bias)


def cpatt(m, t):
    for a, b in ((m.q, t.query_projection), (m.k, t.key_projection), (m.v, t.value_projection), (m.o, t.out_projection)):
        cpl(a, b)


x = rng.normal(size=(B, L, 1))
me = rng.normal(size=(B, L, 1))
md = rng.normal(size=(B, LL + H, 1))
if name == "informer":
    from models.model import Informer
    tm = Informer(1, 1, 1, L, LL, H, factor=2, d_model=d, n_heads=h, e_layers=2, d_layers=1, d_ff=32, dropout=0.0, attn="prob", embed="timeF",
                  freq="m", activation="gelu", distil=True, mix=True, device=torch.device("cpu")).double().eval()
    cnt = [0]

    def fake_randint(high, size, *a, **k):
        s = np.random.default_rng(cnt[0]).integers(0, high, size)
        cnt[0] += 1
        return torch.tensor(s)
    torch.randint = fake_randint
    my = T.Informer(L, LL, H, rng, d=d, heads=h, e_layers=2, d_layers=1, ff=32, factor=2, n_time=1, distil=True)
    for e, t in ((my.enc_emb, tm.enc_embedding), (my.dec_emb, tm.dec_embedding)):
        cp(e.W, t.value_embedding.tokenConv.weight)
        cp(e.b, t.value_embedding.tokenConv.bias)
        cpl(e.temporal, t.temporal_embedding.embed)
    for a, b in zip(my.enc, tm.encoder.attn_layers):
        cpatt(a.attn, b.attention)
        cpc(a.ff.c1, b.conv1)
        cpc(a.ff.c2, b.conv2)
        cp(a.g1, b.norm1.weight), cp(a.b1, b.norm1.bias), cp(a.g2, b.norm2.weight), cp(a.b2, b.norm2.bias)
    for a, b in zip(my.conv, tm.encoder.conv_layers):
        cp(a.W, b.downConv.weight), cp(a.b, b.downConv.bias), cp(a.gamma, b.norm.weight), cp(a.beta, b.norm.bias)
    cp(my.eg, tm.encoder.norm.weight), cp(my.eb, tm.encoder.norm.bias)
    for a, b in zip(my.dec, tm.decoder.layers):
        cpatt(a.sa, b.self_attention)
        cpatt(a.ca, b.cross_attention)
        cpc(a.ff.c1, b.conv1)
        cpc(a.ff.c2, b.conv2)
        for i in (1, 2, 3):
            cp(getattr(a, f"g{i}"), getattr(b, f"norm{i}").weight)
            cp(getattr(a, f"b{i}"), getattr(b, f"norm{i}").bias)
    cp(my.dg, tm.decoder.norm.weight), cp(my.db, tm.decoder.norm.bias), cpl(my.proj, tm.projection)
    xd = np.concatenate([x[:, -LL:], np.zeros((B, H, 1))], 1)
    with torch.no_grad():
        out = tm(torch.tensor(x), torch.tensor(me), torch.tensor(xd), torch.tensor(md)).numpy()[..., 0]
else:
    from models.Autoformer import Model
    cfg = types.SimpleNamespace(seq_len=L, label_len=LL, pred_len=H, output_attention=False, moving_avg=5, enc_in=1, dec_in=1, c_out=1, d_model=d,
                                embed="timeF", freq="m", dropout=0.0, factor=1, n_heads=h, d_ff=32, e_layers=2, d_layers=1, activation="gelu")
    tm = Model(cfg).double().eval()
    my = T.Autoformer(L, LL, H, rng, d=d, heads=h, e_layers=2, d_layers=1, ff=32, moving_avg=5, n_time=1)
    for e, t in ((my.enc_emb, tm.enc_embedding), (my.dec_emb, tm.dec_embedding)):
        cp(e.W, t.value_embedding.tokenConv.weight)
        cpl(e.temporal, t.temporal_embedding.embed)
    for a, b in zip(my.enc, tm.encoder.attn_layers):
        cpatt(a.attn, b.attention)
        cpc(a.ff.c1, b.conv1)
        cpc(a.ff.c2, b.conv2)
    cp(my.enorm.g, tm.encoder.norm.layernorm.weight), cp(my.enorm.b, tm.encoder.norm.layernorm.bias)
    for a, b in zip(my.dec, tm.decoder.layers):
        cpatt(a.sa, b.self_attention)
        cpatt(a.ca, b.cross_attention)
        cpc(a.ff.c1, b.conv1)
        cpc(a.ff.c2, b.conv2)
        cp(a.Wp, b.projection.weight)
    cp(my.dnorm.g, tm.decoder.norm.layernorm.weight), cp(my.dnorm.b, tm.decoder.norm.layernorm.bias), cpl(my.proj, tm.decoder.projection)
    with torch.no_grad():
        out = tm(torch.tensor(x), torch.tensor(me), torch.zeros(B, LL + H, 1, dtype=torch.float64), torch.tensor(md)).numpy()[..., 0]
np.savez(os.path.join(OUT, f"{name}.npz"), x=x, me=me, md=md, out=out, **{f"p{i}": p.data for i, p in enumerate(my.params())})
print(name, "ok")
