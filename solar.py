import os
import sys

import numpy as np
import pandas as pd

import config as cfg


def size_solar(feeder_id):
    """
    Size a rooftop PV system for each of a feeder's representative homes and write
    solar_sizing.csv.

    Args:
        feeder_id (str): feeder to size, as named in demo_feeders.json

    Returns:
        out_path (str): path to the solar_sizing.csv written for this feeder
    """
    feeder_dir = os.path.join(cfg.FEEDERS_DIR, feeder_id)
    weights = pd.read_csv(os.path.join(feeder_dir, "weights.csv"))
    solar_wide = pd.read_parquet(os.path.join(feeder_dir, "solar_profile.parquet"))
    yield_per_kw = float(solar_wide["tmy"].sum() * cfg.DT)
    print(f"  Annual yield per kW (TMY): {yield_per_kw:.0f} kWh/kW/yr")

    metadata = pd.read_parquet(cfg.RESSTOCK_METADATA_PQ).set_index("bldg_id")

    rows = []
    for rsid in weights["resstock_id"].astype(int):
        load_path = os.path.join(cfg.RESSTOCK_TMY_DIR, f"{rsid}.parquet")
        annual_load = np.nan
        if os.path.exists(load_path):
            total = pd.read_parquet(load_path)["total"].sum() * cfg.DT
            if total >= 1:  # zero-load homes are excluded, as in the paper run
                annual_load = float(total)

        if rsid not in metadata.index:
            rows.append(dict(resstock_id=rsid, building_type="Unknown",
                             roof_area_ft2=np.nan, gcr=np.nan,
                             solar_max_kw=np.nan, solar_nz_kw=np.nan,
                             solar_kw=np.nan))
            continue

        brow = metadata.loc[rsid]
        stories = max(int(brow["in.geometry_stories"]), 1)
        roof_ft2 = float(brow["in.sqft..ft2"]) / stories
        btype = str(brow["in.geometry_building_type_acs"])
        gcr = cfg.GCR_FLAT if "Multi-Family" in btype else cfg.GCR_SLANTED
        solar_max_kw = roof_ft2 * cfg.PV_DENSITY * gcr
        solar_nz_kw = annual_load / yield_per_kw if not np.isnan(annual_load) else np.nan
        if np.isnan(solar_max_kw) or np.isnan(solar_nz_kw):
            solar_kw = np.nan
        else:
            solar_kw = float(min(solar_max_kw, solar_nz_kw))

        rows.append(dict(
            resstock_id=rsid, building_type=btype,
            roof_area_ft2=round(roof_ft2, 2), gcr=gcr,
            solar_max_kw=round(solar_max_kw, 4),
            solar_nz_kw=round(solar_nz_kw, 4) if not np.isnan(solar_nz_kw) else np.nan,
            solar_kw=round(solar_kw, 4) if not np.isnan(solar_kw) else np.nan,
        ))

    out_path = os.path.join(feeder_dir, "solar_sizing.csv")
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"  Saved: {out_path}")
    return out_path


def _run_pvwatts_on_weather(df, lat, lon, tilt, elev, shift_steps=cfg.UTC_TO_PST_STEPS):
    """
    Run PVWatts v8 on one weather year for a 1 kW south-facing system.

    Args:
        df (df): time-indexed weather with dni, dhi, ghi, wind_speed, and temp_air
        lat (float): site latitude
        lon (float): site longitude
        tilt (float): panel tilt in degrees
        elev (float): site elevation in meters
        shift_steps (int): timesteps to roll the output by to go from UTC to PST; the
            default assumes 15-minute weather, so pass the hour offset for hourly weather

    Returns:
        ac (numpy array): AC generation per kW installed, shifted from UTC to PST
    """
    import PySAM.Pvwattsv8 as pvwatts

    resource = dict(
        lat=lat, lon=lon, tz=0, elev=elev,
        year=df.index.year.tolist(), month=df.index.month.tolist(),
        day=df.index.day.tolist(), hour=df.index.hour.tolist(),
        minute=df.index.minute.tolist(),
        dn=df["dni"].tolist(), df=df["dhi"].tolist(), gh=df["ghi"].tolist(),
        wspd=df["wind_speed"].tolist(), tdry=df["temp_air"].tolist(),
    )
    pv = pvwatts.new()
    pv.SolarResource.solar_resource_data = resource
    pv.SystemDesign.system_capacity = 1.0
    pv.SystemDesign.azimuth = cfg.SOLAR_AZIMUTH
    pv.SystemDesign.tilt = tilt
    pv.SystemDesign.array_type = cfg.SOLAR_ARRAY_TYPE
    pv.SystemDesign.module_type = cfg.SOLAR_MODULE_TYPE
    pv.SystemDesign.losses = cfg.SOLAR_LOSSES_PCT
    pv.SystemDesign.dc_ac_ratio = cfg.SOLAR_DC_AC_RATIO
    pv.SystemDesign.inv_eff = cfg.SOLAR_INV_EFF_PCT
    pv.execute()
    return np.roll(np.array(pv.Outputs.ac) / 1000.0, shift_steps)


def generate_profile(feeder_id, lat, lon):
    """
    Regenerate a feeder's solar_profile.parquet with PVWatts.

    Simulates a 1 kW south-facing system tilted at cfg.SOLAR_TILT_DEG against four
    weather years: hourly TMY weather and actual 2021-2023 weather, both from the NLR
    NSRDB PSM4 API (needs NREL_API_KEY and NREL_EMAIL). The demo bundle
    ships this file pre-built, so this step is optional.

    Args:
        feeder_id (str): feeder to generate the profile for
        lat (float): feeder centroid latitude
        lon (float): feeder centroid longitude

    Returns:
        out_path (str): path to the solar_profile.parquet written, with columns tmy,
        amy_2021, amy_2022, and amy_2023 in AC kW per kW installed (PST)
    """
    import pvlib

    api_key = os.environ.get("NREL_API_KEY")
    email = os.environ.get("NREL_EMAIL")
    if not api_key or not email:
        sys.exit(
            "ERROR: solar profile generation needs NREL_API_KEY and NREL_EMAIL "
            "environment variables (free key: https://developer.nrel.gov/signup/)"
        )

    tilt = cfg.SOLAR_TILT_DEG
    print(f"  PVWatts at lat={lat:.4f}, lon={lon:.4f}, tilt={tilt:.1f} deg")

    print("  Fetching NSRDB PSM4 TMY weather ...")
    tmy, meta = pvlib.iotools.get_nsrdb_psm4_tmy(
        latitude=lat, longitude=lon, api_key=api_key, email=email,
        year="tmy", time_step=60,
        parameters=["ghi", "dhi", "dni", "wind_speed", "air_temperature"],
        utc=True, map_variables=True,
    )
    ac_hourly = _run_pvwatts_on_weather(
        tmy, lat, lon, tilt, meta.get("elevation"), shift_steps=cfg.PST_UTC_OFFSET_HOURS,
    )
    ac_15min = np.interp(np.arange(cfg.N_STEPS) * cfg.DT, np.arange(8760), ac_hourly)
    solar_wide = pd.DataFrame(
        {"tmy": ac_15min},
        index=pd.date_range("2018-01-01 00:15", periods=cfg.N_STEPS, freq="15min"),
    )
    print(f"  TMY annual yield: {solar_wide['tmy'].sum() * cfg.DT:.0f} kWh/kW/yr")

    for yr in cfg.WEATHER_YEARS:
        print(f"  Fetching NSRDB PSM4 weather for {yr} ...")
        df_wx, meta = pvlib.iotools.get_nsrdb_psm4_conus(
            latitude=lat, longitude=lon, api_key=api_key, email=email,
            year=yr, time_step=15,
            parameters=["ghi", "dhi", "dni", "wind_speed", "air_temperature"],
            utc=True, map_variables=True,
        )
        ac = _run_pvwatts_on_weather(df_wx, lat, lon, tilt, meta.get("elevation"))
        print(f"  {yr} annual yield: {ac.sum() * cfg.DT:.0f} kWh/kW/yr")
        solar_wide[f"amy_{yr}"] = ac

    out_path = os.path.join(cfg.FEEDERS_DIR, feeder_id, "solar_profile.parquet")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    solar_wide.to_parquet(out_path)
    print(f"  Saved: {out_path}  (columns: {list(solar_wide.columns)})")
    return out_path
