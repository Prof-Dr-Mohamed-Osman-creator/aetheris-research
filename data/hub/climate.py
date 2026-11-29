"""Climate data for every country, region and point (v1.14 phase 2).

* World Bank Climate Change Knowledge Portal (CCKP) — country and sub-national (first administrative level, 3,776
  regions) area-weighted series: ERA5 0.25° reanalysis 1950–present, CRU TS 0.5° observations since 1901 and the
  bias-corrected CMIP6 0.25° multi-model ensemble (median, 10th, 90th percentile) under SSP1-2.6 … SSP5-8.5.
  API template: https://cckpapi.worldbank.org/cckp/v1/{collection}_{type}_{variable}_{product}_{aggregation}_{period}_
  {statistic}_{scenario}_{model}_mean/{geocode}?_format=json → {"metadata": …, "data": {code: {"YYYY-07" | "YYYY-MM": v}}}.
  The collection period (e.g. 1950-2025) moves with each CCKP update, so several vintages are tried in turn.
* NASA POWER — daily / monthly agro-climatology for any point (MERRA-2 and CERES, 1981–present).
* Open-Meteo — ERA5 / ERA5-Land daily history since 1940 at any point, and CMIP6 HighResMIP daily climate projections
  to 2050 (7 models).
"""
from __future__ import annotations

import os
from functools import lru_cache

import numpy as np
import pandas as pd

from data.hub import core
from data.hub import countries as C

CCKP = "https://cckpapi.worldbank.org/cckp/v1"
CCKP_SITE = "https://climateknowledgeportal.worldbank.org"
POWER = "https://power.larc.nasa.gov/api/temporal"
OM_ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
OM_CLIMATE = "https://climate-api.open-meteo.com/v1/climate"

CCKP_VARS = {
    "tas": ("Mean surface air temperature", "متوسط درجة حرارة الهواء", "°C"),
    "tasmax": ("Maximum temperature", "درجة الحرارة العظمى", "°C"),
    "tasmin": ("Minimum temperature", "درجة الحرارة الصغرى", "°C"),
    "pr": ("Precipitation", "الهطول", "mm"),
    "txx": ("Hottest day (max of daily Tmax)", "أحر يوم (أعلى درجة عظمى)", "°C"),
    "tnn": ("Coldest night (min of daily Tmin)", "أبرد ليلة (أدنى درجة صغرى)", "°C"),
    "hd35": ("Hot days (Tmax ≥ 35 °C)", "الأيام الحارة (العظمى ≥ 35°م)", "days"),
    "hd40": ("Very hot days (Tmax ≥ 40 °C)", "الأيام شديدة الحرارة (العظمى ≥ 40°م)", "days"),
    "fd": ("Frost days (Tmin < 0 °C)", "أيام الصقيع (الصغرى < 0°م)", "days"),
    "tr": ("Tropical nights (Tmin > 20 °C)", "الليالي المدارية (الصغرى > 20°م)", "days"),
    "rx1day": ("Max 1-day precipitation", "أقصى هطول في يوم", "mm"),
    "rx5day": ("Max 5-day precipitation", "أقصى هطول في 5 أيام", "mm"),
    "cdd": ("Max consecutive dry days", "أطول فترة جفاف متصلة", "days"),
    "cwd": ("Max consecutive wet days", "أطول فترة رطبة متصلة", "days"),
    "r20mm": ("Days with precipitation ≥ 20 mm", "أيام الهطول ≥ 20 مم", "days"),
    "spei12": ("SPEI drought index (12-month)", "مؤشر الجفاف SPEI (12 شهراً)", "index"),
}
# collection → (label, [(period, model), …] newest first, scenario list, statistics)
CCKP_COLLECTIONS = {
    "era5": ("ERA5 reanalysis 0.25° (observed, 1950–present)", "era5-x0.25",
             [("1950-2025", "era5_x0.25"), ("1950-2024", "era5_x0.25"), ("1950-2023", "era5_x0.25"), ("1950-2022", "era5_x0.25")],
             ["historical"], ["mean"]),
    "cru": ("CRU TS 0.5° (observed, 1901–present)", "cru-x0.5",
            [("1901-2024", "cru_ts4.09"), ("1901-2023", "cru_ts4.08"), ("1901-2022", "cru_ts4.07")], ["historical"], ["mean"]),
    "cmip6": ("CMIP6 ensemble 0.25° (projections to 2100)", "cmip6-x0.25",
              [("2015-2100", "ensemble_all"), ("1950-2014", "ensemble_all")],
              ["ssp126", "ssp245", "ssp370", "ssp585", "historical"], ["median", "p10", "p90"]),
}
SSP_LABEL = {"historical": "Historical", "ssp119": "SSP1-1.9", "ssp126": "SSP1-2.6 (low)", "ssp245": "SSP2-4.5 (intermediate)",
             "ssp370": "SSP3-7.0 (high)", "ssp585": "SSP5-8.5 (very high)"}


@lru_cache(maxsize=1)
def regions() -> pd.DataFrame:
    """CCKP geocodes with names: countries (ISO3) and first-level regions (e.g. EGY.4076561520 = Giza)."""
    df = pd.read_csv(os.path.join(os.path.dirname(__file__), "cckp_regions.csv"), dtype=str)
    df["country"] = df["code"].str[:3].replace({"KSV": "XKX"})
    df["level"] = np.where(df["code"].str.contains(r"\."), 1, 0)
    return df


def region_options(iso3: str) -> dict:
    r = regions()
    r = r[(r["country"] == iso3) & (r["level"] == 1)]
    return dict(zip(r["code"], r["name"]))


def _cckp_url(coll: str, var: str, agg: str, period: str, stat: str, scen: str, model: str, geo: str) -> str:
    return f"{CCKP}/{coll}_timeseries_{var}_timeseries_{agg}_{period}_{stat}_{scen}_{model}_mean/{geo}"


def cckp_fetch(variables, countries=(), regions_codes=(), collection: str = "era5", scenario: str = "historical",
               statistic: str = "mean", aggregation: str = "annual", start=None, end=None) -> tuple[pd.DataFrame, core.Fetch]:
    """Country (ISO3) and/or sub-national (CCKP codes) climate series."""
    label, coll, vintages, scens, stats = CCKP_COLLECTIONS[collection]
    statistic = statistic if statistic in stats else stats[0]
    scenario = scenario if scenario in scens else scens[0]
    if collection == "cmip6":
        vintages = [v for v in vintages if (v[0] == "1950-2014") == (scenario == "historical")]
    regions_codes = list(regions_codes or [])
    countries = list(countries or [])
    geos = countries + regions_codes
    if not geos:
        raise core.HubError("Choose at least one country or region.")
    big = len(geos) > 8
    names = dict(zip(regions()["code"], regions()["name"]))
    out, used = [], ""
    for var in variables:
        targets = (["all_countries_subnationals" if regions_codes else "all_countries"] if big else geos)
        for geo in targets:
            js, err = None, None
            for period, model in vintages:
                url = _cckp_url(coll, var, aggregation, period, statistic, scenario, model, geo)
                try:
                    js = core.http_get(url, {"_format": "json"}, timeout=120)
                    used = url
                    break
                except core.HubError as e:          # vintage not (yet) published → try the next one
                    err = e
            if js is None:
                raise core.HubError(f"CCKP has no {var} series for this selection ({err})")
            data = js.get("data", {}) if isinstance(js, dict) else {}
            keep = set(geos) if big else None
            for code, series in data.items():
                if keep is not None and code not in keep:
                    continue
                for k, v in (series or {}).items():
                    per = str(k)[:4] if aggregation == "annual" else str(k)[:7]
                    iso = code[:3].replace("KSV", "XKX")
                    out.append({"source": "World Bank CCKP", "dataset": label, "series_id": f"{var}_{collection}_{scenario}_{statistic}",
                                "indicator": f"{CCKP_VARS.get(var, (var,))[0]} — {label.split(' (')[0]}, {SSP_LABEL.get(scenario, scenario)}"
                                             + ("" if statistic == "mean" else f", {statistic}"),
                                "unit": CCKP_VARS.get(var, ("", "", ""))[2], "country": iso,
                                "country_name": names.get(code, C.name(iso, "en") or code) if "." in code else (C.name(iso, "en") or names.get(code, code)),
                                "region": code if "." in code else "", "region_name": names.get(code, "") if "." in code else "",
                                "period": per, "value": v, "scenario": scenario})
    df = core.tidy(out)
    if len(df) and (start or end):
        y = df["date"].dt.year
        df = df[(y >= int(start or 0)) & (y <= int(end or 9999))].reset_index(drop=True)
    cite = core.apa("World Bank", pd.Timestamp.today().year, f"Climate Change Knowledge Portal: {label}", CCKP_SITE)
    return df, core.Fetch("cckp", collection, {"variables": list(variables), "geos": geos, "scenario": scenario, "statistic": statistic,
                                               "aggregation": aggregation}, cite, url=used)


# ---------------------------------------------------------------------------------------------- points
def capitals() -> pd.DataFrame:
    """Capital-city coordinates of every economy (World Bank country API), for point-based climate sources."""
    from data.hub import worldbank
    m = worldbank.country_meta()
    m = m[(~m["aggregate"]) & (m["latitude"].astype(str) != "")]
    return pd.DataFrame({"name": m["capital"] + ", " + m["name"], "country": m["iso3"],
                         "lat": pd.to_numeric(m["latitude"], errors="coerce"), "lon": pd.to_numeric(m["longitude"], errors="coerce")}).dropna()


def parse_points(text: str) -> list[dict]:
    """'name, lat, lon' per line (decimal degrees) → [{'name','lat','lon'}]."""
    pts = []
    for line in str(text).splitlines():
        parts = [p.strip() for p in line.replace("؛", ",").replace(";", ",").split(",") if p.strip()]
        if len(parts) < 2:
            continue
        try:
            lat, lon = float(parts[-2]), float(parts[-1])
        except ValueError:
            continue
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            raise core.HubError(f"Coordinates out of range: {line}")
        pts.append({"name": ", ".join(parts[:-2]) or f"{lat:.3f}, {lon:.3f}", "lat": lat, "lon": lon})
    return pts


POWER_PARAMS = {
    "T2M": ("Mean temperature at 2 m", "متوسط درجة الحرارة على ارتفاع 2 م"),
    "T2M_MAX": ("Maximum temperature at 2 m", "درجة الحرارة العظمى"),
    "T2M_MIN": ("Minimum temperature at 2 m", "درجة الحرارة الصغرى"),
    "PRECTOTCORR": ("Precipitation (bias-corrected)", "الهطول (مصحح)"),
    "RH2M": ("Relative humidity at 2 m", "الرطوبة النسبية"),
    "QV2M": ("Specific humidity at 2 m", "الرطوبة النوعية"),
    "WS2M": ("Wind speed at 2 m", "سرعة الرياح على ارتفاع 2 م"),
    "ALLSKY_SFC_SW_DWN": ("Solar radiation (all-sky surface shortwave)", "الإشعاع الشمسي"),
    "ALLSKY_SFC_PAR_TOT": ("Photosynthetically active radiation", "الإشعاع النشط في البناء الضوئي"),
    "T2MDEW": ("Dew point at 2 m", "نقطة الندى"),
    "GWETROOT": ("Root-zone soil wetness (0–1)", "رطوبة تربة منطقة الجذور (0–1)"),
    "GWETTOP": ("Surface soil wetness (0–1)", "رطوبة التربة السطحية (0–1)"),
    "EVPTRNS": ("Evapotranspiration energy flux", "تدفق طاقة البخر-نتح"),
    "PS": ("Surface pressure", "الضغط السطحي"),
    "T2M_RANGE": ("Diurnal temperature range", "المدى الحراري اليومي"),
}


def power_fetch(points, parameters, start, end, freq: str = "M") -> tuple[pd.DataFrame, core.Fetch]:
    """NASA POWER point data. freq 'D' (daily, YYYYMMDD) or 'M' (monthly, plus the annual mean as month 13)."""
    out, url = [], ""
    for pt in points:
        if freq == "D":
            url = f"{POWER}/daily/point"
            params = {"start": f"{int(start)}0101", "end": f"{int(end)}1231"}
        else:
            url = f"{POWER}/monthly/point"
            params = {"start": int(start), "end": int(end)}
        params.update({"parameters": ",".join(parameters), "community": "AG", "latitude": pt["lat"], "longitude": pt["lon"], "format": "JSON"})
        js = core.http_get(url, params, timeout=180)
        fill = (js.get("header") or {}).get("fill_value", -999)
        meta = js.get("parameters", {})
        for par, series in ((js.get("properties") or {}).get("parameter") or {}).items():
            unit = (meta.get(par) or {}).get("units", "")
            name = (meta.get(par) or {}).get("longname", POWER_PARAMS.get(par, (par,))[0])
            for k, v in series.items():
                k = str(k)
                if freq != "D" and k.endswith("13"):          # annual value
                    continue
                per = f"{k[:4]}-{k[4:6]}-{k[6:8]}" if freq == "D" else f"{k[:4]}-{k[4:6]}"
                out.append({"source": "NASA POWER", "dataset": "POWER Agroclimatology", "series_id": par, "indicator": name, "unit": unit,
                            "country": pt.get("country", ""), "country_name": pt["name"], "period": per,
                            "value": np.nan if v is None or float(v) == float(fill) else v, "lat": pt["lat"], "lon": pt["lon"]})
    df = core.tidy(out)
    cite = core.apa("NASA Langley Research Center", pd.Timestamp.today().year,
                    "POWER Project: Prediction Of Worldwide Energy Resources, agroclimatology community (MERRA-2 / CERES)", "https://power.larc.nasa.gov")
    return df, core.Fetch("power", "POWER", {"points": points, "parameters": list(parameters), "start": start, "end": end, "freq": freq}, cite, url=url)


OM_DAILY = {
    "temperature_2m_mean": ("Mean temperature", "متوسط درجة الحرارة"),
    "temperature_2m_max": ("Maximum temperature", "العظمى"),
    "temperature_2m_min": ("Minimum temperature", "الصغرى"),
    "precipitation_sum": ("Precipitation", "الهطول"),
    "rain_sum": ("Rain", "المطر"),
    "et0_fao_evapotranspiration": ("Reference evapotranspiration ET₀ (FAO-56)", "البخر-نتح المرجعي ET₀ (فاو-56)"),
    "shortwave_radiation_sum": ("Solar radiation", "الإشعاع الشمسي"),
    "wind_speed_10m_max": ("Maximum wind speed", "أقصى سرعة للرياح"),
    "sunshine_duration": ("Sunshine duration", "مدة سطوع الشمس"),
    "relative_humidity_2m_mean": ("Mean relative humidity", "متوسط الرطوبة النسبية"),
}
OM_CLIMATE_DAILY = {k: v for k, v in OM_DAILY.items() if k in ("temperature_2m_mean", "temperature_2m_max", "temperature_2m_min",
                                                              "precipitation_sum", "rain_sum", "shortwave_radiation_sum", "relative_humidity_2m_mean")}
OM_MODELS = ["EC_Earth3P_HR", "MPI_ESM1_2_XR", "MRI_AGCM3_2_S", "CMCC_CM2_VHR4", "FGOALS_f3_H", "HiRAM_SIT_HR", "NICAM16_8S"]


def _om(url: str, points, params: dict, kind: str, models=None):
    p = dict(params)
    p.update({"latitude": ",".join(str(x["lat"]) for x in points), "longitude": ",".join(str(x["lon"]) for x in points), "timezone": "GMT"})
    js = core.http_get(url, p, timeout=180)
    return js if isinstance(js, list) else [js]


def openmeteo_history(points, variables, start: str, end: str, model: str = "") -> tuple[pd.DataFrame, core.Fetch]:
    params = {"start_date": start, "end_date": end, "daily": ",".join(variables)}
    if model:
        params["models"] = model
    res = _om(OM_ARCHIVE, points, params, "history")
    out = []
    for pt, js in zip(points, res):
        d, units = js.get("daily") or {}, js.get("daily_units") or {}
        t = d.get("time", [])
        for v in variables:
            for k, x in zip(t, d.get(v, [])):
                out.append({"source": "Open-Meteo", "dataset": "ERA5 historical weather", "series_id": v, "indicator": OM_DAILY.get(v, (v,))[0],
                            "unit": units.get(v, ""), "country": pt.get("country", ""), "country_name": pt["name"], "period": k, "value": x,
                            "lat": pt["lat"], "lon": pt["lon"]})
    df = core.tidy(out)
    cite = core.apa("Zippenfeld, P.", pd.Timestamp.today().year, "Open-Meteo.com Weather API: historical weather (ERA5 / ERA5-Land, Copernicus C3S)",
                    "https://open-meteo.com/en/docs/historical-weather-api")
    return df, core.Fetch("openmeteo", "archive", {"points": points, "variables": list(variables), "start": start, "end": end}, cite, url=OM_ARCHIVE)


def openmeteo_climate(points, variables, start: str, end: str, models=None) -> tuple[pd.DataFrame, core.Fetch]:
    models = list(models or OM_MODELS[:3])
    res = _om(OM_CLIMATE, points, {"start_date": start, "end_date": end, "daily": ",".join(variables), "models": ",".join(models)}, "climate")
    out = []
    for pt, js in zip(points, res):
        d, units = js.get("daily") or {}, js.get("daily_units") or {}
        t = d.get("time", [])
        for key, vals in d.items():
            if key == "time":
                continue
            var = next((v for v in variables if key == v or key.startswith(v + "_")), key)
            model = key[len(var) + 1:] if key != var else (models[0] if len(models) == 1 else "")
            for k, x in zip(t, vals):
                out.append({"source": "Open-Meteo", "dataset": "CMIP6 HighResMIP climate projections", "series_id": f"{var}_{model}".strip("_"),
                            "indicator": f"{OM_DAILY.get(var, (var,))[0]} — {model}", "unit": units.get(key, units.get(var, "")),
                            "country": pt.get("country", ""), "country_name": pt["name"], "period": k, "value": x, "model": model,
                            "lat": pt["lat"], "lon": pt["lon"]})
    df = core.tidy(out)
    cite = core.apa("Zippenfeld, P.", pd.Timestamp.today().year, "Open-Meteo.com Climate Change API: CMIP6 HighResMIP downscaled daily projections",
                    "https://open-meteo.com/en/docs/climate-api")
    return df, core.Fetch("openmeteo", "climate", {"points": points, "variables": list(variables), "models": models}, cite, url=OM_CLIMATE)


# ---------------------------------------------------------------------------------------------- probes
def probe_cckp() -> str:
    df, _ = cckp_fetch(["tas"], ["EGY"], collection="era5")
    return f"{len(df)} observations (ERA5 temperature, Egypt)"


def probe_cckp_cmip6() -> str:
    df, _ = cckp_fetch(["tas"], ["EGY"], collection="cmip6", scenario="ssp245", statistic="median")
    return f"{len(df)} observations (CMIP6 SSP2-4.5 temperature, Egypt)"


def probe_power() -> str:
    df, _ = power_fetch([{"name": "Cairo", "lat": 30.04, "lon": 31.24}], ["T2M", "PRECTOTCORR"], 2020, 2021)
    return f"{len(df)} observations (monthly, Cairo)"


def probe_openmeteo() -> str:
    df, _ = openmeteo_history([{"name": "Cairo", "lat": 30.04, "lon": 31.24}], ["temperature_2m_mean"], "2024-01-01", "2024-01-31")
    return f"{len(df)} observations (daily ERA5, Cairo)"


def probe_openmeteo_climate() -> str:
    df, _ = openmeteo_climate([{"name": "Cairo", "lat": 30.04, "lon": 31.24}], ["temperature_2m_mean"], "2040-01-01", "2040-01-31", ["MRI_AGCM3_2_S"])
    return f"{len(df)} observations (CMIP6 HighResMIP, Cairo, 2040)"
