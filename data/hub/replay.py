"""Replay a Data Hub fetch (v2.4.1): every connector call is recorded as (kind, arguments) so a dataset saved in the Data
Basket can be refreshed from its sources later — with the same selection, or extended to the latest period."""
from __future__ import annotations

import re
from datetime import date

import pandas as pd

from data.hub import climate, core, dbnomics, energy, fao, global_files, health, imf, national, others, sdg, sdmx, specialised, trade, worldbank

FETCHERS = {"wb": worldbank.fetch, "imf": imf.fetch, "dbn_series": dbnomics.fetch_series, "dbn_dataset": dbnomics.fetch_dataset,
            "sdmx": sdmx.fetch, "fred": others.fred_fetch, "owid": others.owid_fetch, "comtrade": trade.comtrade, "wits": trade.wits,
            "fao_bulk": fao.fetch_bulk, "fao_api": fao.fetch_api, "cckp": climate.cckp_fetch, "power": climate.power_fetch,
            "om_hist": climate.openmeteo_history, "om_clim": climate.openmeteo_climate, "ember": energy.fetch,
            "sdg": sdg.fetch, "who": health.fetch, "pink": global_files.pink_fetch, "pwt": global_files.pwt_fetch,
            "grapher": global_files.grapher_fetch, "statcan": national.statcan_fetch, "ibge": national.ibge_fetch,
            "bls": national.bls_fetch, "ons": national.ons_fetch,
            "spec": specialised.fetch, "wid": specialised.wid_fetch}

# projections and point-in-time archives are not "extended": their periods are fixed by design
_NO_EXTEND = {"om_clim", "cckp"}


def run(kind: str, args: dict):
    """Call the connector and return (tidy frame, fetch record as a dict carrying its own replay spec)."""
    df, f = FETCHERS[kind](**args)
    rec = dict(f.__dict__) if f else None
    if rec is not None:
        rec["replay"] = {"kind": kind, "args": args}
    return df, rec


def extend_args(kind: str, args: dict, today: date | None = None) -> dict:
    """The same selection with its end moved to the current period (years, dates or year lists)."""
    if kind in _NO_EXTEND:
        return dict(args)
    t = today or date.today()
    a = dict(args)
    for k, v in args.items():
        if k == "end" and v not in (None, ""):
            if isinstance(v, int) or (isinstance(v, str) and re.fullmatch(r"\d{4}", v)):
                a[k] = max(int(v), t.year) if isinstance(v, int) else str(max(int(v), t.year))
            elif isinstance(v, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", v):
                a[k] = max(v, t.isoformat())
        elif k == "years" and isinstance(v, list) and v and all(str(y).isdigit() for y in v):
            ys = sorted(int(y) for y in v)
            a[k] = list(range(ys[0], max(ys[-1], t.year - 1) + 1))  # trade data trail by a year
    return a


def replayable(meta: dict) -> bool:
    fs = (meta or {}).get("fetches") or []
    return bool(fs) and all(isinstance(f, dict) and f.get("replay", {}).get("kind") in FETCHERS for f in fs)


def rebuild(meta: dict, extend: bool = False, runner=None) -> tuple[pd.DataFrame, list[dict]]:
    """Re-run every recorded fetch, then apply the dataset's frequency and layout again. `runner(kind, args)` defaults to
    run(); the UI passes its cached runner."""
    runner = runner or run
    frames, recs = [], []
    for f in meta["fetches"]:
        kind, args = f["replay"]["kind"], f["replay"]["args"]
        if extend:
            args = extend_args(kind, args)
        df, rec = runner(kind, args)
        frames.append(df)
        recs.append(rec)
    d = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=core.TIDY)
    tgt = meta.get("frequency", "keep")
    if tgt and tgt != "keep" and not d.empty:
        d = core.convert_frequency(d, tgt, meta.get("aggregation", "mean"))
    out = core.to_wide(d) if meta.get("layout", "wide") == "wide" else d
    return out.reset_index(drop=True), recs
