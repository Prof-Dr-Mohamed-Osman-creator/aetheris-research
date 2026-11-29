"""Time-series foundation models in pure NumPy (no PyTorch): Chronos-Bolt (Amazon) and TimesFM 2.5 (Google).

The official weights are downloaded once from the Hugging Face Hub (safetensors) into a local cache and run with a
NumPy re-implementation of each network. tests/test_foundation.py builds the official PyTorch models (chronos-forecasting
and timesfm packages) with random weights, saves them as safetensors, and checks that this module reproduces their
forecasts exactly — so the real checkpoints give the official forecasts.
"""
from __future__ import annotations

import json
import math
import os
import struct

import numpy as np

CACHE = os.environ.get("AETHERIS_MODEL_CACHE", os.path.join(os.path.expanduser("~"), ".cache", "aetheris_models"))
CHRONOS_REPOS = {"tiny": "amazon/chronos-bolt-tiny", "mini": "amazon/chronos-bolt-mini", "small": "amazon/chronos-bolt-small",
                 "base": "amazon/chronos-bolt-base"}


# ====================================================================================== weights
_DT = {"F32": np.float32, "F16": np.float16, "F64": np.float64, "I64": np.int64, "I32": np.int32}


def read_safetensors(path: str, half_above: float | None = None) -> dict:
    """Minimal safetensors reader (F32 / F16 / BF16 / F64 / integers) → dict of float32 arrays; matrices with more
    than `half_above` elements are kept in float16 to halve memory (cast back to float32 at use)."""
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(n))
        base = 8 + n
        out = {}
        mm = np.memmap(path, dtype=np.uint8, mode="r")
        for k, v in header.items():
            if k == "__metadata__":
                continue
            a, b = v["data_offsets"]
            raw = mm[base + a: base + b]
            if v["dtype"] == "BF16":
                u = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
                arr = u.view(np.float32)
            else:
                arr = np.frombuffer(raw, dtype=_DT[v["dtype"]])
            arr = arr.reshape(v["shape"])
            if arr.dtype.kind == "f":
                arr = arr.astype(np.float16 if half_above and arr.size > half_above else np.float32)
            out[k] = arr
    return out


def hf_download(repo: str, filename: str, progress=None) -> str:
    """Download https://huggingface.co/{repo}/resolve/main/{filename} into the cache (once)."""
    import requests
    d = os.path.join(CACHE, repo.replace("/", "__"))
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, filename.replace("/", "__"))
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    url = f"https://huggingface.co/{repo}/resolve/main/{filename}"
    with requests.get(url, stream=True, timeout=60) as r:
        if r.status_code != 200:
            raise RuntimeError(f"Could not download {url} (HTTP {r.status_code}).")
        total = int(r.headers.get("content-length", 0)) or None
        tmp = path + ".part"
        got = 0
        with open(tmp, "wb") as fh:
            for chunk in r.iter_content(1 << 20):
                fh.write(chunk)
                got += len(chunk)
                if progress and total:
                    progress(min(got / total, 1.0), f"{filename}: {got >> 20} / {total >> 20} MB")
        os.replace(tmp, path)
    return path


# ====================================================================================== building blocks
def relu(x):
    return np.maximum(x, 0)


def gelu_tanh(x):
    return 0.5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3)))


def silu(x):
    return x / (1 + np.exp(-x))


ACT = {"relu": relu, "gelu_new": gelu_tanh, "gelu": lambda x: 0.5 * x * (1 + _erf(x / math.sqrt(2))), "silu": silu, "swish": silu}


def _erf(x):
    from scipy.special import erf
    return erf(x)


def softmax(x, axis=-1):
    z = x - x.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def lin(x, W, b=None):
    y = x @ W.T
    return y + b if b is not None else y


# ====================================================================================== Chronos-Bolt
class ChronosBolt:
    """NumPy Chronos-Bolt: instance norm → patches (+ mask) → residual-MLP embedding → T5 encoder → one-token T5
    decoder → residual-MLP head producing quantiles for `prediction_length` steps."""

    def __init__(self, config: dict, weights: dict):
        self.c = config
        self.cc = config["chronos_config"]
        self.w = weights
        if "shared.weight" not in self.w:                      # tied embeddings may be stored under another name
            for alt in ("encoder.embed_tokens.weight", "decoder.embed_tokens.weight"):
                if alt in self.w:
                    self.w["shared.weight"] = self.w[alt]
                    break
        self.q = list(self.cc["quantiles"])
        proj = str(config.get("feed_forward_proj", "relu"))
        self.act = ACT[config.get("dense_act_fn") or ("gelu_new" if proj == "gated-gelu" else proj.split("-")[-1])]
        self.ff_gated = str(config.get("feed_forward_proj", "relu")).startswith("gated")
        self.ff_act = self.act                                  # T5 uses config.dense_act_fn in both FF variants
        self.H, self.dk = config["num_heads"], config["d_kv"]
        self.eps = config.get("layer_norm_epsilon", 1e-6)

    @classmethod
    def from_pretrained(cls, size_or_repo: str = "small", progress=None):
        repo = CHRONOS_REPOS.get(size_or_repo, size_or_repo)
        cfg = json.load(open(hf_download(repo, "config.json")))
        w = read_safetensors(hf_download(repo, "model.safetensors", progress))
        return cls(cfg, w)

    # ---------------------------------------------------------------- T5 pieces
    def _rms(self, x, w):
        return x / np.sqrt((x.astype(np.float64) ** 2).mean(-1, keepdims=True) + self.eps) * w

    def _bucket(self, rel, bidirectional):
        nb, md = self.c["relative_attention_num_buckets"], self.c["relative_attention_max_distance"]
        out = np.zeros_like(rel)
        if bidirectional:
            nb //= 2
            out += (rel > 0).astype(rel.dtype) * nb
            rel = np.abs(rel)
        else:
            rel = -np.minimum(rel, 0)
        max_exact = nb // 2
        small = rel < max_exact
        with np.errstate(divide="ignore"):
            large = max_exact + (np.log(np.maximum(rel, 1) / max_exact) / math.log(md / max_exact) * (nb - max_exact)).astype(np.int64)
        large = np.minimum(large, nb - 1)
        return out + np.where(small, rel, large)

    def _bias(self, prefix, Lq, Lk, bidirectional):
        rel = np.arange(Lk)[None, :] - np.arange(Lq)[:, None]
        b = self.w[f"{prefix}.relative_attention_bias.weight"][self._bucket(rel, bidirectional)]   # (Lq, Lk, H)
        return b.transpose(2, 0, 1)[None]                                                           # (1, H, Lq, Lk)

    def _attn(self, prefix, x, kv, bias, mask):
        B, Lq, _ = x.shape
        Lk = kv.shape[1]
        H, dk = self.H, self.dk
        q = lin(x, self.w[f"{prefix}.q.weight"]).reshape(B, Lq, H, dk).transpose(0, 2, 1, 3)
        k = lin(kv, self.w[f"{prefix}.k.weight"]).reshape(B, Lk, H, dk).transpose(0, 2, 1, 3)
        v = lin(kv, self.w[f"{prefix}.v.weight"]).reshape(B, Lk, H, dk).transpose(0, 2, 1, 3)
        s = q @ k.transpose(0, 1, 3, 2) + bias + mask
        o = (softmax(s) @ v).transpose(0, 2, 1, 3).reshape(B, Lq, H * dk)
        return lin(o, self.w[f"{prefix}.o.weight"])

    def _ff(self, prefix, x):
        if self.ff_gated:
            h = self.ff_act(lin(x, self.w[f"{prefix}.wi_0.weight"])) * lin(x, self.w[f"{prefix}.wi_1.weight"])
        else:
            h = self.ff_act(lin(x, self.w[f"{prefix}.wi.weight"]))
        return lin(h, self.w[f"{prefix}.wo.weight"])

    def _resblock(self, prefix, x):
        w = self.w
        hid = self.act(lin(x, w[f"{prefix}.hidden_layer.weight"], w.get(f"{prefix}.hidden_layer.bias")))
        out = lin(hid, w[f"{prefix}.output_layer.weight"], w.get(f"{prefix}.output_layer.bias"))
        return out + lin(x, w[f"{prefix}.residual_layer.weight"], w.get(f"{prefix}.residual_layer.bias"))

    # ---------------------------------------------------------------- forward
    def forward(self, context: np.ndarray) -> np.ndarray:
        """context (B, T) with NaN for missing → quantile predictions (B, Q, prediction_length) on the original scale."""
        x = np.asarray(context, np.float64)
        CL = self.cc["context_length"]
        if x.shape[-1] > CL:
            x = x[..., -CL:]
        mask = (~np.isnan(x)).astype(np.float64)
        loc = np.nan_to_num(np.nanmean(x, -1, keepdims=True), nan=0.0)
        with np.errstate(invalid="ignore"):
            scale = np.nan_to_num(np.sqrt(np.nanmean((x - loc) ** 2, -1, keepdims=True)), nan=1.0)
        scale = np.where(scale == 0, 1e-5, scale)
        z = (x - loc) / scale
        P, S = self.cc["input_patch_size"], self.cc["input_patch_stride"]
        L = z.shape[-1]
        if L % P:
            pad = np.full((z.shape[0], P - L % P), np.nan)
            z, mask = np.concatenate([pad, z], -1), np.concatenate([pad, mask], -1)
        n = (z.shape[-1] - P) // S + 1
        idx = np.arange(n)[:, None] * S + np.arange(P)[None, :]
        pc, pm = z[:, idx], np.nan_to_num(mask[:, idx], nan=0.0)
        pc = np.where(pm > 0, pc, 0.0)
        feats = np.concatenate([pc, pm], -1)
        att = (pm.sum(-1) > 0).astype(np.float64)
        emb = self._resblock("input_patch_embedding", feats)
        if self.cc.get("use_reg_token"):
            reg = self.w["shared.weight"][1][None, None, :].repeat(emb.shape[0], 0)
            emb = np.concatenate([emb, reg], 1)
            att = np.concatenate([att, np.ones((att.shape[0], 1))], 1)
        neg = np.finfo(np.float32).min
        emask = ((1.0 - att) * neg)[:, None, None, :]
        Lx = emb.shape[1]
        h = emb
        nl = self.c["num_layers"]
        ebias = self._bias("encoder.block.0.layer.0.SelfAttention", Lx, Lx, True)
        for i in range(nl):
            p = f"encoder.block.{i}"
            h = h + self._attn(f"{p}.layer.0.SelfAttention", self._rms(h, self.w[f"{p}.layer.0.layer_norm.weight"]),
                               self._rms(h, self.w[f"{p}.layer.0.layer_norm.weight"]), ebias, emask)
            h = h + self._ff(f"{p}.layer.1.{'DenseReluDense'}", self._rms(h, self.w[f"{p}.layer.1.layer_norm.weight"]))
        enc = self._rms(h, self.w["encoder.final_layer_norm.weight"])
        # decoder: one start token
        B = enc.shape[0]
        d = self.w["shared.weight"][self.c.get("decoder_start_token_id", 0)][None, None, :].repeat(B, 0)
        dbias = self._bias("decoder.block.0.layer.0.SelfAttention", 1, 1, False)
        for i in range(self.c.get("num_decoder_layers", nl)):
            p = f"decoder.block.{i}"
            hn = self._rms(d, self.w[f"{p}.layer.0.layer_norm.weight"])
            d = d + self._attn(f"{p}.layer.0.SelfAttention", hn, hn, dbias, 0.0)
            hn = self._rms(d, self.w[f"{p}.layer.1.layer_norm.weight"])
            d = d + self._attn(f"{p}.layer.1.EncDecAttention", hn, enc, 0.0, emask)
            d = d + self._ff(f"{p}.layer.2.DenseReluDense", self._rms(d, self.w[f"{p}.layer.2.layer_norm.weight"]))
        d = self._rms(d, self.w["decoder.final_layer_norm.weight"])
        out = self._resblock("output_patch_embedding", d)[:, 0, :].reshape(B, len(self.q), self.cc["prediction_length"])
        return out * scale[:, :, None] + loc[:, :, None]

    def predict(self, y, h: int) -> np.ndarray:
        """Quantile forecasts (Q, h); beyond the model's horizon the official heuristic feeds every quantile back."""
        ctx = np.asarray(y, np.float64)[None, :]
        CL, PL = self.cc["context_length"], self.cc["prediction_length"]
        ctx = ctx[:, -CL:]
        pred = self.forward(ctx)                               # (1, Q, PL)
        preds = [pred]
        rem = h - PL
        Q = len(self.q)
        if rem > 0:
            ctx = np.repeat(ctx[:, None, :], Q, 1)
        while rem > 0:
            ctx = np.concatenate([ctx, pred], -1)[..., -CL:]
            Bq, nq, cl = ctx.shape
            p2 = self.forward(ctx.reshape(Bq * nq, cl)).reshape(Bq, nq * nq, -1)
            pred = _torch_quantile(p2, self.q, axis=1).transpose(1, 0, 2)
            preds.append(pred)
            rem -= PL
        return np.concatenate(preds, -1)[0, :, :h]


def _torch_quantile(x, qs, axis):
    """torch.quantile (linear interpolation) along `axis`, returning (len(qs), ...)."""
    return np.quantile(x, qs, axis=axis, method="linear")


# ====================================================================================== TimesFM 2.5
def _revin(x, mu, sigma, reverse=False):
    if mu.ndim == x.ndim - 1:
        mu, sigma = mu[..., None], sigma[..., None]
    elif mu.ndim == x.ndim - 2:
        mu, sigma = mu[..., None, None], sigma[..., None, None]
    s = np.where(sigma < 1e-6, 1.0, sigma)
    return x * s + mu if reverse else (x - mu) / s


def _running(n, mu, sigma, x, mask):
    legit = ~mask
    inc_n = legit.sum(-1).astype(np.float64)
    safe = np.where(inc_n == 0, 1.0, inc_n)
    inc_mu = np.where(inc_n == 0, 0.0, (x * legit).sum(-1) / safe)
    inc_var = np.where(inc_n == 0, 0.0, (((x - inc_mu[:, None]) ** 2) * legit).sum(-1) / safe)
    inc_sigma = np.sqrt(inc_var)
    new_n = n + inc_n
    ns = np.where(new_n == 0, 1.0, new_n)
    new_mu = np.where(new_n == 0, 0.0, (n * mu + inc_mu * inc_n) / ns)
    new_var = np.where(new_n == 0, 0.0, (n * sigma ** 2 + inc_n * inc_sigma ** 2 + n * (mu - new_mu) ** 2 + inc_n * (inc_mu - new_mu) ** 2) / ns)
    return new_n, new_mu, np.sqrt(np.maximum(new_var, 0.0))


class TimesFM25:
    """NumPy TimesFM 2.5 (decoder-only, patched, RoPE + QK-RMS-norm attention, AR decoding with a KV cache, flip
    invariance, continuous quantile head) following timesfm_2p5_torch."""

    REPO = "google/timesfm-2.5-200m-pytorch"

    def __init__(self, weights: dict, p: int = 32, o: int = 128, os_: int = 1024, low_memory: bool = False):
        self.w = {k: (v.astype(np.float16) if low_memory and v.ndim == 2 and v.size > 1e6 else v) for k, v in weights.items()}
        for k, v in list(self.w.items()):
            if v.dtype == np.float16 and v.ndim == 1:
                self.w[k] = v.astype(np.float32)
        self.p, self.o, self.os = p, o, os_
        self.m = o // p
        self.nl = len({k.split(".")[1] for k in weights if k.startswith("stacked_xf.")})
        self.md = weights["stacked_xf.0.attn.out.weight"].shape[0]
        self.hd = weights["stacked_xf.0.attn.query_ln.scale"].shape[0]
        self.h = self.md // self.hd
        self.q = weights["output_projection_point.output_layer.weight"].shape[0] // o
        self.aridx = 5

    @classmethod
    def from_pretrained(cls, repo: str | None = None, progress=None, low_memory: bool = True):
        return cls(read_safetensors(hf_download(repo or cls.REPO, "model.safetensors", progress), 1e6 if low_memory else None), low_memory=low_memory)

    def _W(self, k):
        w = self.w[k]
        return w.astype(np.float32) if w.dtype == np.float16 else w

    def _rb(self, prefix, x, act=silu):
        b = lambda n: self.w.get(f"{prefix}.{n}.bias")  # noqa: E731
        return lin(act(lin(x, self._W(f"{prefix}.hidden_layer.weight"), b("hidden_layer"))), self._W(f"{prefix}.output_layer.weight"), b("output_layer")) + \
            lin(x, self._W(f"{prefix}.residual_layer.weight"), b("residual_layer"))

    @staticmethod
    def _rms(x, scale, eps=1e-6):
        return x / np.sqrt((x ** 2).mean(-1, keepdims=True) + eps) * scale

    def _rope(self, x, pos):                                     # x (B, n, H, hd), pos (B, n)
        half = self.hd // 2
        ts = 10000.0 ** (2 * np.arange(half) / self.hd)
        ang = pos[..., None, None] / ts[None, None, None, :]
        s, c = np.sin(ang), np.cos(ang)
        a, b = x[..., :half], x[..., half:]
        return np.concatenate([a * c - b * s, b * c + a * s], -1)

    def _layer(self, i, x, patch_mask, cache):
        P = f"stacked_xf.{i}"
        w = self.w
        B, n, _ = x.shape
        hin = self._rms(x, w[f"{P}.pre_attn_ln.scale"])
        qkv = lin(hin, self._W(f"{P}.attn.qkv_proj.weight"))
        q, k, v = np.split(qkv, 3, -1)
        q, k, v = (t.reshape(B, n, self.h, self.hd) for t in (q, k, v))
        num_masked = patch_mask.sum(-1) + cache["num_masked"]
        nxt = cache["next_index"].copy()
        pos = np.arange(n)[None, :] + nxt[:, None] - num_masked[:, None]
        q, k = self._rope(q, pos.astype(np.float64)), self._rope(k, pos.astype(np.float64))
        q = self._rms(q, w[f"{P}.attn.query_ln.scale"])
        k = self._rms(k, w[f"{P}.attn.key_ln.scale"])
        q = q * (1.442695041 / math.sqrt(self.hd) * np.logaddexp(0, w[f"{P}.attn.per_dim_scale.per_dim_scale"]))
        st = int(cache["next_index"][0])
        cache["key"][:, st:st + n] = k
        cache["value"][:, st:st + n] = v
        cache["next_index"] = cache["next_index"] + n
        cache["num_masked"] = num_masked
        K, V = cache["key"], cache["value"]
        S = K.shape[1]
        qi = np.arange(n)[None, None, :, None] + nxt[:, None, None, None]
        ki = np.arange(S)[None, None, None, :]
        mask = (qi >= ki) & (ki >= num_masked[:, None, None, None])
        s = np.einsum("bqhd,bkhd->bhqk", q, K)
        s = np.where(mask, s, -np.finfo(np.float32).max / 2)
        a = softmax(s)
        o = np.einsum("bhqk,bkhd->bqhd", a, V).reshape(B, n, self.md)
        att = lin(o, self._W(f"{P}.attn.out.weight"))
        x = self._rms(att, w[f"{P}.post_attn_ln.scale"]) + x
        f = lin(silu(lin(self._rms(x, w[f"{P}.pre_ff_ln.scale"]), self._W(f"{P}.ff0.weight"))), self._W(f"{P}.ff1.weight"))
        return self._rms(f, w[f"{P}.post_ff_ln.scale"]) + x

    def _forward(self, inputs, masks, caches):
        emb = self._rb("tokenizer", np.concatenate([inputs, masks.astype(inputs.dtype)], -1))
        x = emb
        for i in range(self.nl):
            x = self._layer(i, x, masks[..., -1], caches[i])
        return self._rb("output_projection_point", x), self._rb("output_projection_quantiles", x)

    def _decode(self, horizon, inputs, masks):
        B, ctx = inputs.shape
        steps = (horizon - 1) // self.o
        nin = ctx // self.p
        size = nin + steps * self.m
        pi, pm = inputs.reshape(B, -1, self.p), masks.reshape(B, -1, self.p)
        n = mu = sg = np.zeros(B)
        mus, sgs = [], []
        for i in range(nin):
            n, mu, sg = _running(n, mu, sg, pi[:, i], pm[:, i])
            mus.append(mu)
            sgs.append(sg)
        last = (n, mu, sg)
        cmu, csg = np.stack(mus, 1), np.stack(sgs, 1)
        caches = [dict(next_index=np.zeros(B, int), num_masked=np.zeros(B, int), key=np.zeros((B, size, self.h, self.hd)),
                       value=np.zeros((B, size, self.h, self.hd))) for _ in range(self.nl)]
        normed = np.where(pm, 0.0, _revin(pi, cmu, csg))
        out, qs = self._forward(normed, pm, caches)
        ren = _revin(out, cmu, csg, True).reshape(B, -1, self.o, self.q)
        ren_q = _revin(qs, cmu, csg, True).reshape(B, -1, self.os, self.q)[:, -1]
        ar = []
        lastout = ren[:, -1, :, self.aridx]
        for _ in range(steps):
            new = lastout.reshape(B, self.m, self.p)
            nm = np.zeros_like(new, dtype=bool)
            n, mu, sg = last
            nmu, nsg = [], []
            for i in range(self.m):
                n, mu, sg = _running(n, mu, sg, new[:, i], nm[:, i])
                nmu.append(mu)
                nsg.append(sg)
            last = (n, mu, sg)
            a_mu, a_sg = np.stack(nmu, 1), np.stack(nsg, 1)
            o2, _ = self._forward(_revin(new, a_mu, a_sg), nm, caches)
            r2 = _revin(o2, a_mu, a_sg, True).reshape(B, self.m, self.o, self.q)
            ar.append(r2[:, -1])
            lastout = r2[:, -1, :, self.aridx]
        return ren, ren_q, (np.stack(ar, 1) if ar else None)

    def forecast(self, y, horizon: int, max_context: int = 1024, max_horizon: int | None = None, normalize_inputs: bool = True,
                 use_continuous_quantile_head: bool = True, force_flip_invariance: bool = True, infer_is_positive: bool = True,
                 fix_quantile_crossing: bool = True):
        """Point forecast (h,) and quantiles (h, 10: mean + q0.1…q0.9) as TimesFM_2p5_200M_torch.forecast after
        compile(ForecastConfig(...)) with the same flags."""
        max_context = int(math.ceil(max_context / self.p) * self.p)
        max_horizon = int(math.ceil((max_horizon or horizon) / self.o) * self.o)
        v = np.asarray(y, np.float64)
        v = v[np.argmax(~np.isnan(v)):] if np.isnan(v).any() else v
        if np.isnan(v).any():
            idx = np.arange(len(v))
            v = v.copy()
            v[np.isnan(v)] = np.interp(idx[np.isnan(v)], idx[~np.isnan(v)], v[~np.isnan(v)])
        if len(v) >= max_context:
            v, mask = v[-max_context:], np.zeros(max_context, bool)
        else:
            w = len(v)
            mask = np.r_[np.ones(max_context - w, bool), np.zeros(w, bool)]
            v = np.pad(v, (max_context - w, 0))
        inputs, masks = v[None, :], mask[None, :]
        is_pos = np.all(inputs >= 0, -1, keepdims=True) if infer_is_positive else None
        if normalize_inputs:
            mag = np.maximum(np.abs(inputs).max(-1, keepdims=True), 1.0)
            sc = inputs / mag
            mu = sc.mean(-1, keepdims=True) * mag
            sigma = sc.std(-1, ddof=1, keepdims=True) * mag
            inputs = _revin(inputs, mu, sigma)
        pf, qsp, arr = self._decode(max_horizon, inputs, masks)
        full = np.concatenate([pf[:, -1]] + ([arr.reshape(1, -1, self.q)] if arr is not None else []), 1)
        if force_flip_invariance:
            fpf, fq, far = self._decode(max_horizon, -inputs, masks)
            flip = lambda x: np.concatenate([x[..., :1], x[..., 1:][..., ::-1]], -1)  # noqa: E731
            fq, fpf = flip(fq), flip(fpf)
            ffull = np.concatenate([fpf[:, -1]] + ([flip(far.reshape(1, -1, self.q))] if far is not None else []), 1)
            qsp = (qsp - fq) / 2
            full = (full - ffull) / 2
        if use_continuous_quantile_head:
            for qi in (1, 2, 3, 4, 6, 7, 8, 9):
                full[:, :, qi] = qsp[:, :max_horizon, qi] - qsp[:, :max_horizon, 5] + full[:, :max_horizon, 5]
        full = full[:, :horizon]
        if fix_quantile_crossing:
            for i in (4, 3, 2, 1):
                full[:, :, i] = np.where(full[:, :, i] < full[:, :, i + 1], full[:, :, i], full[:, :, i + 1])
            for i in (6, 7, 8, 9):
                full[:, :, i] = np.where(full[:, :, i] > full[:, :, i - 1], full[:, :, i], full[:, :, i - 1])
        if normalize_inputs:
            full = _revin(full, mu, sigma, True)
        if is_pos is not None:
            full = np.where(is_pos[..., None], np.maximum(full, 0), full)
        return full[0, :, 5], full[0]
