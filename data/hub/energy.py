"""Ember — electricity generation, capacity, demand, power-sector emissions and carbon intensity for 200+ geographies,
yearly since 2000 and monthly since 2019 (v1.14 phase 2). Public CSV releases (CC BY 4.0), no key:
https://files.ember-energy.org/public-downloads/generation/outputs/release_generation_{yearly|monthly}_global.csv
"""
from __future__ import annotations

import pandas as pd

from data.hub import core
from data.hub import countries as C

FILES = {"A": "https://files.ember-energy.org/public-downloads/generation/outputs/release_generation_yearly_global.csv",
         "M": "https://files.ember-energy.org/public-downloads/generation/outputs/release_generation_monthly_global.csv"}
METRICS = {
    "Generation (TWh)": ("Electricity generation", "توليد الكهرباء", "TWh"),
    "Share of generation (%)": ("Share of generation", "الحصة من التوليد", "%"),
    "Capacity (GW)": ("Installed capacity", "القدرة المركبة", "GW"),
    "Emissions (MtCO2e)": ("Power-sector emissions", "انبعاثات قطاع الكهرباء", "MtCO2e"),
    "Emissions intensity (gCO2e/kWh)": ("Carbon intensity of electricity", "الكثافة الكربونية للكهرباء", "gCO2e/kWh"),
    "Share of emissions (%)": ("Share of power-sector emissions", "الحصة من انبعاثات القطاع", "%"),
}
SOURCES = ["Total generation", "Demand", "Net imports", "Fossil", "Clean", "Renewables", "Wind and solar", "Solar", "Wind", "Hydro",
           "Bioenergy", "Other renewables", "Nuclear", "Coal", "Gas", "Other fossil", "Hydro, bioenergy and other renewables"]


def table(freq: str = "A") -> pd.DataFrame:
    path = core.download(FILES[freq], f"ember_{freq}.csv", max_age_days=14, max_mb=250)
    return pd.read_csv(path, low_memory=False)


def fetch(metrics, sources, countries=(), start=None, end=None, freq: str = "A", regions: bool = False) -> tuple[pd.DataFrame, core.Fetch]:
    t = table(freq)
    iso = t.get("ISO 3 code", pd.Series("", index=t.index)).fillna("").astype(str)
    keep = iso.isin(set(countries)) if countries else iso.ne("")
    if regions:
        keep |= t["Area type"].astype(str).str.contains("Region", case=False) if "Area type" in t else False
    t = t[keep & t["Electricity source"].isin(sources)]
    per = t["Year"].astype(str) if freq == "A" else t["Date"].astype(str).str[:7]
    y = pd.to_numeric(per.str[:4], errors="coerce")
    t, per = t[(y >= int(start or 0)) & (y <= int(end or 9999))], per[(y >= int(start or 0)) & (y <= int(end or 9999))]
    frames = []
    for m in metrics:
        if m not in t:
            continue
        lab, _, unit = METRICS.get(m, (m, m, ""))
        frames.append(pd.DataFrame({
            "source": "Ember", "dataset": "Ember electricity data", "series_id": (m.split(" (")[0] + " — " + t["Electricity source"]).str.replace(" ", "_"),
            "indicator": lab + " — " + t["Electricity source"], "unit": unit,
            "country": t["ISO 3 code"].fillna("").astype(str), "country_name": t["Area"].astype(str), "period": per, "value": t[m]}))
    df = core.tidy(pd.concat(frames, ignore_index=True) if frames else [])
    blank = df["country"].eq("")
    if blank.any():
        df.loc[blank, "country"] = df.loc[blank, "country_name"].map(lambda n: C.to_iso3(n) or "")
    cite = core.apa("Ember", pd.Timestamp.today().year, f"{'Yearly' if freq == 'A' else 'Monthly'} electricity data", "https://ember-energy.org/data/")
    return df, core.Fetch("ember", freq, {"metrics": list(metrics), "sources": list(sources), "countries": list(countries), "freq": freq}, cite, url=FILES[freq])


def probe() -> str:
    df, _ = fetch(["Generation (TWh)"], ["Total generation"], ["EGY"], 2015, 2025)
    return f"{len(df)} observations (generation, Egypt)"
