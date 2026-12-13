"""
AedesWatch — Daily Automated Weather Pipeline (Google Earth Engine)
Fetches NASA GPM IMERG V07 (precipitation) and ECMWF ERA5-Land Daily Aggregated
(2m air temperature & dewpoint temperature) for the Malang school cluster,
computes 14-day cumulative rainfall (H), 7-day mean temperature (T7),
7-day mean relative humidity (RH), empirical percentiles vs 2019–2025
climatology (±15 days), and the composite weather risk score (1–3).
"""

import json
import math
import os
from datetime import datetime, timedelta, timezone
import ee

LAT = -7.9615
LON = 112.6223
WIB = timezone(timedelta(hours=7))


def init_ee():
    sa_json = os.environ.get("GEE_SERVICE_ACCOUNT_JSON", "").strip()
    if sa_json:
        info = json.loads(sa_json)
        credentials = ee.ServiceAccountCredentials(info["client_email"], key_data=sa_json)
        ee.Initialize(credentials, project=info.get("project_id"))
    else:
        ee.Initialize()


def calc_rh(temp_c: float, dew_c: float) -> int:
    es = math.exp((17.625 * temp_c) / (243.04 + temp_c))
    e = math.exp((17.625 * dew_c) / (243.04 + dew_c))
    rh = max(0.0, min(100.0, 100.0 * (e / es)))
    return round(rh)


def latest_image_date(col: ee.ImageCollection, lookback_days: int = 20) -> str:
    now_utc = datetime.now(timezone.utc)
    start = (now_utc - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    end = (now_utc + timedelta(days=1)).strftime("%Y-%m-%d")
    sub = col.filterDate(start, end).sort("system:time_start", False)
    first = ee.Image(sub.first())
    ts_ms = first.get("system:time_start").getInfo()
    if ts_ms is None:
        raise RuntimeError("No recent imagery found in GEE collection.")
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")


def compute_empirical_percentile(current_val: float, samples: list[float]) -> int:
    clean = [x for x in samples if x is not None]
    if not clean:
        return 50
    below_or_eq = sum(1 for x in clean if x <= current_val)
    pct = round((below_or_eq / len(clean)) * 100)
    return max(1, min(99, pct))


def main():
    init_ee()
    pt = ee.Geometry.Point([LON, LAT])

    imerg_col = ee.ImageCollection("NASA/GPM_L3/IMERG_V07").select("precipitation")
    era5_col = ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR").select(
        ["temperature_2m", "dewpoint_temperature_2m"]
    )

    # 1. Detect latest available dates (handles IMERG ~1d & ERA5-Land ~5d lag automatically)
    imerg_end_str = latest_image_date(imerg_col, lookback_days=15)
    era5_end_str = latest_image_date(era5_col, lookback_days=20)

    imerg_end_dt = datetime.strptime(imerg_end_str, "%Y-%m-%d")
    era5_end_dt = datetime.strptime(era5_end_str, "%Y-%m-%d")

    # 2. Daily IMERG rainfall (mm) for the last 14 days ending on imerg_end_dt
    daily_records = []
    rain_14d_vals = []
    for offset in range(13, -1, -1):
        d0 = imerg_end_dt - timedelta(days=offset)
        d1 = d0 + timedelta(days=1)
        d_str = d0.strftime("%Y-%m-%d")
        # Each IMERG granule is 30 min (0.5 hr) in mm/hr -> multiply sum by 0.5 for mm
        day_img = imerg_col.filterDate(d_str, d1.strftime("%Y-%m-%d")).sum().multiply(0.5)
        val = day_img.reduceRegion(
            reducer=ee.Reducer.first(), geometry=pt, scale=11132
        ).get("precipitation").getInfo()
        rain_mm = round(float(val), 1) if val is not None else 0.0
        rain_14d_vals.append(rain_mm)
        daily_records.append({"date": d_str, "rain": rain_mm, "temp": None, "rh": None})

    H_mm = round(sum(rain_14d_vals), 1)

    # 3. Daily ERA5-Land temperature & RH for the last 7 days ending on era5_end_dt
    temp_7d_vals = []
    rh_7d_vals = []
    era5_by_date = {}
    for offset in range(6, -1, -1):
        d0 = era5_end_dt - timedelta(days=offset)
        d1 = d0 + timedelta(days=1)
        d_str = d0.strftime("%Y-%m-%d")
        img = ee.Image(era5_col.filterDate(d_str, d1.strftime("%Y-%m-%d")).first())
        stats = img.reduceRegion(
            reducer=ee.Reducer.first(), geometry=pt, scale=9000
        ).getInfo()
        t_k = stats.get("temperature_2m")
        td_k = stats.get("dewpoint_temperature_2m")
        if t_k is not None and td_k is not None:
            t_c = round(float(t_k) - 273.15, 1)
            td_c = round(float(td_k) - 273.15, 1)
            rh = calc_rh(t_c, td_c)
            temp_7d_vals.append(t_c)
            rh_7d_vals.append(rh)
            era5_by_date[d_str] = (t_c, rh)

    T7_c = round(sum(temp_7d_vals) / len(temp_7d_vals), 1) if temp_7d_vals else 25.0
    RH_pct = round(sum(rh_7d_vals) / len(rh_7d_vals)) if rh_7d_vals else 80

    for rec in daily_records:
        if rec["date"] in era5_by_date:
            rec["temp"], rec["rh"] = era5_by_date[rec["date"]]

    # 4. Climatology 2019–2025 (±15 days around current DOY) percentiles
    clim_H_samples = []
    clim_T7_samples = []
    for yr in range(2019, 2026):
        try:
            anchor_imerg = imerg_end_dt.replace(year=yr)
            anchor_era5 = era5_end_dt.replace(year=yr)
        except ValueError:
            anchor_imerg = imerg_end_dt.replace(year=yr, day=28)
            anchor_era5 = era5_end_dt.replace(year=yr, day=28)

        # Sample every 5 days across ±15 days (7 windows/year × 7 years = 49 samples)
        for shift in range(-15, 16, 5):
            w_end_r = anchor_imerg + timedelta(days=shift)
            w_start_r = w_end_r - timedelta(days=13)
            r_sum = (
                imerg_col.filterDate(
                    w_start_r.strftime("%Y-%m-%d"),
                    (w_end_r + timedelta(days=1)).strftime("%Y-%m-%d"),
                )
                .sum()
                .multiply(0.5)
                .reduceRegion(reducer=ee.Reducer.first(), geometry=pt, scale=11132)
                .get("precipitation")
                .getInfo()
            )
            if r_sum is not None:
                clim_H_samples.append(float(r_sum))

            w_end_t = anchor_era5 + timedelta(days=shift)
            w_start_t = w_end_t - timedelta(days=6)
            t_mean = (
                era5_col.select("temperature_2m")
                .filterDate(
                    w_start_t.strftime("%Y-%m-%d"),
                    (w_end_t + timedelta(days=1)).strftime("%Y-%m-%d"),
                )
                .mean()
                .reduceRegion(reducer=ee.Reducer.first(), geometry=pt, scale=9000)
                .get("temperature_2m")
                .getInfo()
            )
            if t_mean is not None:
                clim_T7_samples.append(float(t_mean) - 273.15)

    pct_H = compute_empirical_percentile(H_mm, clim_H_samples)
    pct_T7 = compute_empirical_percentile(T7_c, clim_T7_samples)

    cond_h = pct_H >= 75
    cond_t = pct_T7 >= 50
    weather_score = 3 if (cond_h and cond_t) else (2 if (cond_h or cond_t) else 1)

    now_wib = datetime.now(WIB).strftime("%Y-%m-%d %H:%M WIB")
    output = {
        "updated_at_wib": now_wib,
        "source": "Google Earth Engine (IMERG V07 + ERA5-Land Daily)",
        "coords": {"lat": LAT, "lon": LON},
        "imerg_end_date": imerg_end_str,
        "era5_end_date": era5_end_str,
        "summary": {
            "H": H_mm,
            "T7": T7_c,
            "RH": RH_pct,
            "pct_H": pct_H,
            "pct_T7": pct_T7,
            "weather_score": weather_score,
        },
        "daily": daily_records,
    }

    with open("weather_latest.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print("Successfully updated weather_latest.json:", json.dumps(output["summary"]))


if __name__ == "__main__":
    main()
