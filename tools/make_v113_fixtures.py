"""Regenerate the v1.13.1 reference fixtures from the OFFICIAL PyTorch code (needs torch, transformers, einops,
huggingface_hub, safetensors and clones of amazon-science/chronos-forecasting, google-research/timesfm,
thuml/Autoformer and zhouhaoyi/Informer2020 under $AETHERIS_REF, default /tmp/ref).

  python tools/make_v113_fixtures.py

Writes tests/fixtures/v113/: small random-weight models (safetensors / npz) and the forecasts the official code gives
for them; tests/test_foundation.py checks that the platform's NumPy implementations reproduce those forecasts."""
import dataclasses
import json
import os
import subprocess
import sys

REF = os.environ.get("AETHERIS_REF", "/tmp/ref")
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tests", "fixtures", "v113")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def chronos():
    import numpy as np
    import torch
    from transformers import T5Config
    sys.path.insert(0, os.path.join(REF, "chronos-forecasting", "src"))
    from chronos.chronos_bolt import ChronosBoltModelForForecasting, ChronosBoltPipeline
    from safetensors.torch import save_file
    torch.manual_seed(0)
    cfg = T5Config(d_model=32, d_kv=8, d_ff=48, num_layers=2, num_decoder_layers=2, num_heads=4, relative_attention_num_buckets=32,
                   relative_attention_max_distance=128, feed_forward_proj="relu", dropout_rate=0.0, decoder_start_token_id=0,
                   chronos_config=dict(context_length=64, prediction_length=12, input_patch_size=8, input_patch_stride=8,
                                       quantiles=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], use_reg_token=True))
    cfg.dense_act_fn = "relu"
    m = ChronosBoltModelForForecasting(cfg).eval()
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    save_file({k: v.contiguous().clone() for k, v in m.state_dict().items() if "embed_tokens" not in k}, os.path.join(OUT, "chronos.safetensors"))
    json.dump(cfg.to_dict(), open(os.path.join(OUT, "chronos_config.json"), "w"))
    rng = np.random.default_rng(1)
    y = 50 + np.cumsum(rng.normal(size=90))
    y[5] = np.nan
    pipe = ChronosBoltPipeline(m)
    np.savez(os.path.join(OUT, "chronos_expected.npz"), y=y, q12=pipe.predict(torch.tensor(y, dtype=torch.float32), prediction_length=12).numpy()[0],
             q30=pipe.predict(torch.tensor(y, dtype=torch.float32), prediction_length=30).numpy()[0])


def timesfm():
    import numpy as np
    import torch
    sys.path.insert(0, os.path.join(REF, "timesfm", "src"))
    from timesfm import configs
    from timesfm.timesfm_2p5 import timesfm_2p5_base as tb, timesfm_2p5_torch as tt
    from safetensors.torch import save_file
    md, hd = 32, 16
    D = tb.TimesFM_2p5_200M_Definition()
    tt.TimesFM_2p5_200M_torch_module.config = dataclasses.replace(
        D, tokenizer=configs.ResidualBlockConfig(64, md, md, True, "swish"),
        stacked_transformers=configs.StackedTransformersConfig(2, dataclasses.replace(D.stacked_transformers.transformer, model_dims=md, hidden_dims=md, num_heads=md // hd)),
        output_projection_point=configs.ResidualBlockConfig(md, md, 128 * 10, False, "swish"),
        output_projection_quantiles=configs.ResidualBlockConfig(md, md, 1024 * 10, False, "swish"))
    torch.manual_seed(0)
    w = tt.TimesFM_2p5_200M_torch(torch_compile=False)
    with torch.no_grad():
        for p in w.model.parameters():
            p.copy_(torch.randn_like(p) * 0.1)
    save_file({k: v.half() if v.numel() > 100000 else v for k, v in w.model.state_dict().items()}, os.path.join(OUT, "timesfm.safetensors"))
    sd = {k: (v.half().float() if v.numel() > 100000 else v) for k, v in w.model.state_dict().items()}
    w.model.load_state_dict(sd)
    rng = np.random.default_rng(0)
    y = 20 + 5 * np.sin(np.arange(300) / 6) + rng.normal(size=300)
    w.compile(configs.ForecastConfig(max_context=256, max_horizon=256, normalize_inputs=True, use_continuous_quantile_head=True,
                                     force_flip_invariance=True, infer_is_positive=True, fix_quantile_crossing=True))
    pt, qt = w.forecast(200, [y.astype(np.float32)])
    np.savez(os.path.join(OUT, "timesfm_expected.npz"), y=y, point=pt[0], quantiles=qt[0])


def transformers_ts():
    """Informer / Autoformer: run tools/_v113_tsf_fixture.py in separate processes (their repos use clashing package names)."""
    for name in ("informer", "autoformer"):
        subprocess.check_call([sys.executable, os.path.join(ROOT, "tools", "_v113_tsf_fixture.py"), name, REF, OUT])


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    chronos()
    timesfm()
    transformers_ts()
    print("fixtures written to", OUT)
