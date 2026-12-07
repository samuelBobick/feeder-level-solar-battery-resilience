import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import config as cfg
from dispatch import run_pool, stitch_yearly_pool


def run_feeder(feeder_id, out_dir, seed=None):
    """
    Run the battery + solar dispatch simulation for one feeder.

    Reproduces the paper's main configuration: ResStock TMY load profiles,
    actual-weather solar profiles, and representative-home mode, in which
    each sampled representative home is simulated once and weighted by its household
    count. All parameters come from config.py. The LP formulations live in dispatch.py.

    Reads weights.csv, solar_sizing.csv, solar_profile.parquet, and outages.csv from
    data/feeders/<feeder>/, plus the representative home load profiles in
    data/resstock/tmy/, data/tariffs.csv, and demo_feeders.json. Writes two files to
    out_dir:
        homes.csv       one row per representative home-year with pct_total_served
        outage_log.csv  one row per outage event, weighted across representative homes

    Args:
        feeder_id (str): feeder to simulate, as named in demo_feeders.json
        out_dir (str): directory to write results to
        seed (int, optional): outage-assignment seed. Defaults to cfg.SEED.

    Returns:
        out_dir (str): the directory the results were written to
    """
    seed = cfg.SEED if seed is None else seed
    feeder_dir = os.path.join(cfg.FEEDERS_DIR, feeder_id)

    with open(cfg.DEMO_FEEDERS_JSON) as f:
        feeders = json.load(f)
    if feeder_id not in feeders:
        sys.exit(f"ERROR: feeder {feeder_id} not in {cfg.DEMO_FEEDERS_JSON}")
    # Bernoulli denominator: total customers on the feeder, matching the scale of
    # customers_affected in outages.csv. When an event's customers_affected equals
    # this total, p = 1.0 and every home experiences the event.
    n_total_customers = int(feeders[feeder_id]["feeder_total_customers"])

    solar_unit = pd.read_parquet(os.path.join(feeder_dir, "solar_profile.parquet"))
    weights_df = pd.read_csv(os.path.join(feeder_dir, "weights.csv"))
    solar_sizing = pd.read_csv(
        os.path.join(feeder_dir, "solar_sizing.csv")
    ).set_index("resstock_id")
    outages = pd.read_csv(
        os.path.join(feeder_dir, "outages.csv"),
        parse_dates=["outage_start", "outage_end"],
    )
    outages = _prepare_outages(outages)

    feeder_rsids = set(weights_df["resstock_id"].astype(int))
    weights = dict(
        zip(weights_df["resstock_id"].astype(int), weights_df["n_properties"])
    )

    sim_years = sorted(outages["weather_year"].dropna().astype(int).unique())
    if not sim_years:
        sys.exit("ERROR: no outage source years remain after filtering")

    def get_solar_for_year(yr):
        col = f"amy_{yr}"  # SOLAR_MODE = "amy" in the paper run
        return (solar_unit[col] if col in solar_unit.columns else solar_unit["tmy"]).values

    solar_by_yr = {yr: get_solar_for_year(yr) for yr in sim_years}

    print(f"Feeder {feeder_id}: {len(feeder_rsids)} representative homes, "
          f"{len(outages)} outage events, sim years {sim_years}, "
          f"N_total={n_total_customers:,}")

    tariffs = pd.read_csv(cfg.TARIFFS_CSV)
    tou_arr = tariffs["tou_rate"].values
    nbt_eff_arr = np.minimum(tariffs["nbt_total_rate"].values, tou_arr)

    # Load representative home profiles in the same lexicographic file order as the
    # paper run.
    parquet_files, dfs = [], []
    for f in sorted(glob.glob(os.path.join(cfg.RESSTOCK_TMY_DIR, "*.parquet"))):
        rsid = int(Path(f).stem)
        if rsid not in feeder_rsids:
            continue
        df_i = pd.read_parquet(f)
        if df_i["total"].sum() * cfg.DT < 1:  # skip zero-load homes
            continue
        parquet_files.append(f)
        dfs.append(df_i)
    if not dfs:
        sys.exit(f"ERROR: no representative home parquets found in "
                 f"{cfg.RESSTOCK_TMY_DIR}; run the 'loads' stage first")
    print(f"Loaded {len(dfs)} representative home load profiles")

    # Build per-year pool entries, then stitch them into one continuous path each.
    pool = []
    for f, df_i in zip(parquet_files, dfs):
        rsid = int(Path(f).stem)
        ess = df_i["essential"].values
        ne = df_i["non_essential"].values
        ts_idx = pd.to_datetime(df_i.index)
        for yr, ac_arr in solar_by_yr.items():
            sol = ac_arr * float(solar_sizing.loc[rsid, "solar_kw"])
            pool.append((rsid, ess, ne, sol, ts_idx, yr))

    pool, tou_arr, nbt_eff_arr = stitch_yearly_pool(pool, sim_years, tou_arr, nbt_eff_arr)
    pool_weights = np.array([weights.get(rsid, 1) for rsid, *_ in pool], dtype=float)
    n_sim_homes = int(pool_weights.sum())
    n_sim_home_years = n_sim_homes * len(sim_years)
    print(f"Stitched {len(pool)} continuous representative home paths "
          f"({n_sim_home_years} simulated home-years)")

    all_results = run_pool(
        pool, outages, tou_arr, nbt_eff_arr, weights, n_total_customers, seed
    )

    # Split out per-event records before building the homes DataFrame.
    all_outage_events = []
    for m in all_results:
        for rec in m.pop("outage_events", []):
            rec = dict(rec)
            rec["rsid"] = m["rsid"]
            all_outage_events.append(rec)

    res_df = pd.DataFrame(all_results)

    os.makedirs(out_dir, exist_ok=True)
    homes_path = os.path.join(out_dir, "homes.csv")
    res_df.to_csv(homes_path, index=False)
    print(f"Saved {len(res_df)} representative home-year rows -> {homes_path}")

    log_df = _build_outage_log(all_outage_events, outages, weights, n_sim_homes)
    if log_df is not None:
        log_path = os.path.join(out_dir, "outage_log.csv")
        log_df.to_csv(log_path, index=False)
        print(f"Saved {len(log_df)} event rows -> {log_path}")

    return out_dir


def _prepare_outages(outages):
    """
    Validate and filter the outage events.

    outage_start and outage_end are ordinary timestamps in the year the event happened,
    so the weather year is just outage_start.year and no separate simulation calendar is
    needed. Events shorter than one timestep are dropped, and events in years the solar
    profile does not cover are dropped.

    Events longer than MAX_OUTAGE_HOURS are truncated to that length by pulling
    outage_end back, so the simulation keeps the first MAX_OUTAGE_HOURS of the event.
    Keeping the head rather than the tail is what makes the cap meaningful: the home
    enters the outage with a known state of charge and the battery drains from there.

    Overlapping events are rejected rather than merged. dispatch.sim_continuous_period
    solves one LP per outage and attributes its shed energy to a single event, so the
    event log is only exact when no two events overlap.

    Args:
        outages (df): raw outage events, one per row

    Returns:
        outages (df): the surviving events in file order, with weather_year added
    """
    outages = outages.copy()

    bad = outages["outage_end"] <= outages["outage_start"]
    if bad.any():
        sys.exit(f"ERROR: {int(bad.sum())} outage event(s) end at or before they start; "
                 f"first offending row: {outages.index[bad][0]}")

    outages["weather_year"] = outages["outage_start"].dt.year
    off_year = ~outages["weather_year"].isin(cfg.WEATHER_YEARS)
    if off_year.any():
        print(f"NOTE: dropping {int(off_year.sum())} outage event(s) outside "
              f"{cfg.WEATHER_YEARS}; the solar profile covers only those years")
    outages = outages[~off_year]

    duration = outages["outage_end"] - outages["outage_start"]
    too_short = duration < pd.Timedelta(hours=cfg.MIN_OUTAGE_HOURS)
    if too_short.any():
        print(f"NOTE: dropping {int(too_short.sum())} outage event(s) shorter than "
              f"one {cfg.MIN_OUTAGE_HOURS}h timestep")
    outages = outages[~too_short].copy()

    # Truncate long events. This runs before the overlap check, since shortening an
    # event can only remove overlaps, never create them.
    duration = outages["outage_end"] - outages["outage_start"]
    too_long = duration > pd.Timedelta(hours=cfg.MAX_OUTAGE_HOURS)
    if too_long.any():
        print(f"NOTE: truncating {int(too_long.sum())} outage event(s) longer than "
              f"{cfg.MAX_OUTAGE_HOURS}h to their first {cfg.MAX_OUTAGE_HOURS}h")
        outages.loc[too_long, "outage_end"] = (
            outages.loc[too_long, "outage_start"]
            + pd.Timedelta(hours=cfg.MAX_OUTAGE_HOURS)
        )

    # Overlap check runs on a sorted view. The events themselves stay in file order,
    # because assign_outages consumes the RNG in iteration order.
    ordered = outages.sort_values("outage_start")
    clash = (ordered["outage_start"].shift(-1) < ordered["outage_end"]).values
    if clash.any():
        k = int(np.argmax(clash))
        a, b = ordered.iloc[k], ordered.iloc[k + 1]
        sys.exit(
            f"ERROR: outages.csv contains overlapping events, which this release does "
            f"not support. {a['outage_start']} to {a['outage_end']} overlaps "
            f"{b['outage_start']} to {b['outage_end']}. Merge overlapping events into "
            f"a single row before running."
        )
    return outages


def _build_outage_log(event_records, outages, weights, n_sim_homes):
    """
    Collapse the per-home event records into one row per source outage event.

    Each representative home stands in for `weight` feeder households, so every
    quantity is weighted by that count: the avg_* columns are household-weighted means
    over the homes that experienced the event, and the w_* columns are household-weighted
    totals. The percentages come from the w_* energy totals, so they stay energy-weighted
    rather than an average of per-home percentages.

    Args:
        event_records (list): per-home event dicts from run_pool, each tagged with rsid
        outages (df): the filtered outage events, indexed as run_pool saw them
        weights (dict): resstock_id -> number of households it represents
        n_sim_homes (int): total feeder households represented, the exposure denominator

    Returns:
        log_df (df): one row per event, sorted by event_idx, or None if no home
        experienced any outage
    """
    if not event_records:
        return None

    events_df = pd.DataFrame(event_records)
    meta_cols = [c for c in ["customers_affected"] if c in outages.columns]
    events_df = events_df.join(outages[meta_cols], on="event_idx", how="left")
    events_df["weight"] = events_df["rsid"].map(weights).fillna(1.0)

    log_rows = []
    for ev_idx, grp in events_df.groupby("event_idx"):
        w = grp["weight"].values
        W = w.sum()

        def wmean(col):
            return float((w * grp[col].values).sum() / W) if W > 0 else float("nan")

        def wtotal(col):
            return float((w * grp[col].values).sum())

        w_ess = wtotal("ess_kwh")
        w_ne = wtotal("ne_kwh")
        w_shed_ess = wtotal("shed_ess_kwh")
        w_shed_ne = wtotal("shed_ne_kwh")
        w_load = w_ess + w_ne
        w_shed = w_shed_ess + w_shed_ne

        first = grp.iloc[0]
        log_rows.append({
            "event_idx": ev_idx,
            "weather_year": first.get("weather_year"),
            "event_start_ts": first.get("event_start_ts"),
            "event_end_ts": first.get("event_end_ts"),
            "duration_h": first.get("duration_h"),
            "customers_affected": first.get("customers_affected"),
            "n_homes_affected": W,
            "pct_homes_affected": 100.0 * W / n_sim_homes if n_sim_homes > 0 else float("nan"),
            "avg_soc_start": wmean("soc_start"),
            "avg_soc_end": wmean("soc_end"),
            "avg_ess_kwh": wmean("ess_kwh"),
            "avg_ne_kwh": wmean("ne_kwh"),
            "avg_solar_kwh": wmean("solar_kwh"),
            "avg_shed_ess_kwh": wmean("shed_ess_kwh"),
            "avg_shed_ne_kwh": wmean("shed_ne_kwh"),
            "pct_ess_served": 100.0 * (1 - w_shed_ess / w_ess) if w_ess > 0 else 100.0,
            "pct_ne_served": 100.0 * (1 - w_shed_ne / w_ne) if w_ne > 0 else 100.0,
            "pct_total_served": 100.0 * (1 - w_shed / w_load) if w_load > 0 else 100.0,
            "w_ess_kwh": w_ess,
            "w_ne_kwh": w_ne,
            "w_shed_ess_kwh": w_shed_ess,
            "w_shed_ne_kwh": w_shed_ne,
        })

    return pd.DataFrame(log_rows).sort_values("event_idx").reset_index(drop=True)
