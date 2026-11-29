"""Registry of the Data Hub sources: unified search across all catalogues and a live connection test."""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from data.hub import dbnomics, imf, others, sdmx, trade, worldbank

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
}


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
