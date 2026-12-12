"""Registry of the Data Hub sources: unified search across all catalogues and a live connection test."""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from data.hub import climate, dbnomics, energy, fao, global_files, health, imf, national, others, sdg, specialised, sdmx, trade, worldbank

SOURCES = {
    "worldbank": dict(name=worldbank.NAME, key=None, domains=worldbank.DOMAINS, search=worldbank.search, probe=worldbank.probe,
                      site="https://data.worldbank.org"),
    "imf": dict(name=imf.NAME, key=None, domains=imf.DOMAINS, search=imf.search, probe=imf.probe, site="https://www.imf.org/external/datamapper"),
    "dbnomics": dict(name=dbnomics.NAME, key=None, domains=dbnomics.DOMAINS, search=dbnomics.search, probe=dbnomics.probe, site="https://db.nomics.world"),
    "sdmx:OECD": dict(name=sdmx.PROVIDERS["OECD"]["name"], key=None, domains=sdmx.DOMAINS, search=lambda q: sdmx.search(q, ["OECD"]),
                      probe=lambda: sdmx.probe("OECD"), site=sdmx.PROVIDERS["OECD"]["url"]),
    "sdmx:ESTAT": dict(name=sdmx.PROVIDERS["ESTAT"]["name"], key=None, domains=sdmx.DOMAINS, search=lambda q: sdmx.search(q, ["ESTAT"]),
                       probe=lambda: sdmx.probe("ESTAT"), site=sdmx.PROVIDERS["ESTAT"]["url"]),
    "sdmx:ECB": dict(name=sdmx.PROVIDERS["ECB"]["name"], key=None, domains=("finance", "prices"), search=lambda q: sdmx.search(q, ["ECB"]),
                     probe=lambda: sdmx.probe("ECB"), site=sdmx.PROVIDERS["ECB"]["url"]),
    "sdmx:BIS": dict(name=sdmx.PROVIDERS["BIS"]["name"], key=None, domains=("finance",), search=lambda q: sdmx.search(q, ["BIS"]),
                     probe=lambda: sdmx.probe("BIS"), site=sdmx.PROVIDERS["BIS"]["url"]),
    "sdmx:ILO": dict(name=sdmx.PROVIDERS["ILO"]["name"], key=None, domains=("labour",), search=lambda q: sdmx.search(q, ["ILO"]),
                     probe=lambda: sdmx.probe("ILO"), site=sdmx.PROVIDERS["ILO"]["url"]),
    "sdmx:IMF": dict(name=sdmx.PROVIDERS["IMF"]["name"], key=None, domains=("economy", "finance"), search=lambda q: sdmx.search(q, ["IMF"]),
                     probe=lambda: sdmx.probe("IMF"), site=sdmx.PROVIDERS["IMF"]["url"]),
    "sdmx:UNICEF": dict(name=sdmx.PROVIDERS["UNICEF"]["name"], key=None, domains=("social",), search=lambda q: sdmx.search(q, ["UNICEF"]),
                        probe=lambda: sdmx.probe("UNICEF"), site=sdmx.PROVIDERS["UNICEF"]["url"]),
    "fred": dict(name=others.FRED_NAME, key=others.FRED_KEY, domains=("economy", "finance"), search=others.fred_search, probe=others.probe_fred,
                 site="https://fred.stlouisfed.org"),
    "comtrade": dict(name=("UN Comtrade — bilateral trade by product", "UN Comtrade — التجارة الثنائية حسب المنتج"), key=trade.KEY, domains=("trade",),
                     search=trade.search, probe=trade.probe, site="https://comtradeplus.un.org"),
    "wits": dict(name=("WITS — trade indicators & tariffs (World Bank)", "WITS — مؤشرات التجارة والتعريفات (البنك الدولي)"), key=None, domains=("trade",),
                 search=None, probe=trade.probe_wits, site="https://wits.worldbank.org"),
    "owid": dict(name=others.OWID_NAME, key=None, domains=("environment", "energy"), search=others.owid_search, probe=others.probe_owid,
                 site="https://ourworldindata.org"),
    # ---- v1.14 phase 2: agriculture, climate, energy
    "fao": dict(name=("FAOSTAT — food & agriculture (FAO)", "FAOSTAT — الغذاء والزراعة (الفاو)"), key=None, domains=("agriculture", "food", "environment"),
                search=fao.search, probe=fao.probe, site="https://www.fao.org/faostat"),
    "cckp": dict(name=("World Bank Climate Knowledge Portal — ERA5 / CRU (countries & regions)", "بوابة المناخ للبنك الدولي — ERA5 / CRU (دول وأقاليم)"),
                 key=None, domains=("climate",), search=lambda q: climate_search(q), probe=climate.probe_cckp, site=climate.CCKP_SITE),
    "cckp:cmip6": dict(name=("World Bank Climate Knowledge Portal — CMIP6 projections", "بوابة المناخ للبنك الدولي — توقعات CMIP6"), key=None,
                       domains=("climate",), search=None, probe=climate.probe_cckp_cmip6, site=climate.CCKP_SITE),
    "power": dict(name=("NASA POWER — agro-climatology at any point", "NASA POWER — المناخ الزراعي لأي نقطة"), key=None, domains=("climate", "agriculture"),
                  search=None, probe=climate.probe_power, site="https://power.larc.nasa.gov"),
    "openmeteo": dict(name=("Open-Meteo — ERA5 daily weather since 1940", "Open-Meteo — الطقس اليومي ERA5 منذ 1940"), key=None, domains=("climate",),
                      search=None, probe=climate.probe_openmeteo, site="https://open-meteo.com"),
    "openmeteo:climate": dict(name=("Open-Meteo — CMIP6 daily projections to 2050", "Open-Meteo — توقعات CMIP6 اليومية حتى 2050"), key=None,
                              domains=("climate",), search=None, probe=climate.probe_openmeteo_climate, site="https://open-meteo.com"),
    "ember": dict(name=("Ember — electricity & power-sector emissions", "Ember — الكهرباء وانبعاثات قطاع الطاقة"), key=None, domains=("energy", "environment"),
                  search=None, probe=energy.probe, site="https://ember-energy.org"),
    # v2.4.1 — more global sources for every country
    "sdg": dict(name=sdg.NAME, key=None, domains=("social", "economy", "environment", "health", "education"), search=sdg.search,
                probe=sdg.probe, site=sdg.SITE),
    "who": dict(name=health.NAME, key=None, domains=("health",), search=health.search, probe=health.probe, site=health.SITE),
    "pink": dict(name=global_files.PINK_NAME, key=None, domains=("prices", "agriculture", "energy"), search=None,
                 probe=global_files.probe_pink, site=global_files.PINK_SITE),
    "pwt": dict(name=global_files.PWT_NAME, key=None, domains=("economy", "productivity"), search=None, probe=global_files.probe_pwt,
                site=global_files.PWT_SITE),
    "grapher": dict(name=global_files.GRAPHER_NAME, key=None, domains=("social", "health", "education", "environment"), search=None,
                    probe=global_files.probe_grapher, site="https://ourworldindata.org"),
    # v2.4.2 — national statistics offices with public APIs
    "statcan": dict(name=national.STATCAN_NAME, key=None, domains=("economy", "prices", "labour", "social"), search=None,
                    probe=national.probe_statcan, site=national.STATCAN_SITE),
    "ibge": dict(name=national.IBGE_NAME, key=None, domains=("economy", "prices", "labour", "social", "agriculture"), search=None,
                 probe=national.probe_ibge, site=national.IBGE_SITE),
    "bls": dict(name=national.BLS_NAME, key=national.BLS_KEY, domains=("prices", "labour"), search=None, probe=national.probe_bls,
                site=national.BLS_SITE),
    "ons": dict(name=national.ONS_NAME, key=None, domains=("economy", "prices", "labour", "trade"), search=None, probe=national.probe_ons,
                site=national.ONS_SITE),
    # v2.4.2 — specialised international organisations (DBnomics mirrors) and WID.world (via Our World in Data)
    "spec": dict(name=specialised.NAME, key=None, domains=("trade", "investment", "labour", "industry", "education", "development"), search=None,
                 probe=specialised.probe, site=specialised.SITE),
    "wid": dict(name=("World Inequality Database (WID.world) — income shares, Palma ratio", "قاعدة بيانات عدم المساواة العالمية (WID) — حصص الدخل ونسبة بالما"),
                key=None, domains=("inequality", "social"), search=None, probe=specialised.probe_wid, site=specialised.WID_SITE),
}


def climate_search(q: str) -> pd.DataFrame:
    """Match the climate variables of CCKP (countries / regions)."""
    rows = []
    for code, (en, ar, unit) in climate.CCKP_VARS.items():
        hay = f"{code} {en} climate".lower()
        if all(w in hay for w in q.lower().split()):
            rows.append({"source": "cckp", "id": code, "name": en, "dataset": "World Bank CCKP (ERA5 · CRU · CMIP6)", "unit": unit,
                         "note": "countries & 1st-level regions"})
    return pd.DataFrame(rows)


def unified_search(q: str, sources=None, limit: int = 60) -> pd.DataFrame:
    """Search every catalogue in parallel; failures of one source do not stop the others."""
    keys = [k for k in (sources or SOURCES) if SOURCES[k]["search"]]
    frames, errors = [], {}

    def one(k):
        try:
            d = SOURCES[k]["search"](q)
            return k, d.head(limit) if isinstance(d, pd.DataFrame) else pd.DataFrame(), None
        except Exception as e:  # noqa: BLE001
            return k, pd.DataFrame(), str(e)[:160]
    with ThreadPoolExecutor(max_workers=6) as ex:
        for k, d, err in ex.map(one, keys):
            if err:
                errors[k] = err
            elif len(d):
                frames.append(d.assign(source_key=k))
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["source", "id", "name", "dataset", "freq", "unit", "note"])
    out.attrs["errors"] = errors
    return out


def connection_test(sources=None) -> pd.DataFrame:
    """Run each source's probe (a small real query) and report status, time and result."""
    rows = []

    def one(k):
        t = time.time()
        try:
            msg = SOURCES[k]["probe"]()
            return {"source": k, "status": "✅ OK", "seconds": round(time.time() - t, 1), "result": msg}
        except Exception as e:  # noqa: BLE001
            return {"source": k, "status": "❌", "seconds": round(time.time() - t, 1), "result": f"{type(e).__name__}: {str(e)[:200]}"}
    with ThreadPoolExecutor(max_workers=6) as ex:
        rows = list(ex.map(one, list(sources or SOURCES)))
    return pd.DataFrame(rows)
