from collections import defaultdict
import cvxpy as cp
import numpy as np
import pandas as pd
import config as cfg


def bluesky_seg(load, solar, tou, nbt_eff, soc0_frac, soc_terminal_min=0.0):
    """
    Compute the bill-minimizing battery schedule for a grid-connected segment.

    Minimizes TOU import cost minus NBT export credit, subject to battery power and
    energy limits, split round-trip efficiency, and the SOC floor. If an outage
    drained the battery below the floor, the floor is relaxed for however many
    timesteps a max-rate recharge needs, so the program stays feasible.

    Args:
        load (numpy array): time series (length T) of total load in kW
        solar (numpy array): time series (length T) of PV generation in kW
        tou (numpy array): time series (length T) of import rates in $/kWh
        nbt_eff (numpy array): time series (length T) of export credit rates in $/kWh
        soc0_frac (float): state of charge at the start of the segment
        soc_terminal_min (float, optional): minimum state of charge at the end of the segment.

    Returns:
        (float, dict): 2-tuple of the final state of charge and the solved trajectory
        (E, imp, exp). Raises TypeError if the solver failed.
    """
    T = len(load)
    net = load - solar
    batt_kwh = cfg.BATT_KWH
    batt_kw = batt_kwh / cfg.BATT_DURATION
    dt = cfg.DT

    charge = cp.Variable(T, nonneg=True)
    discharge = cp.Variable(T, nonneg=True)
    E = cp.Variable(T + 1)
    imp = cp.Variable(T, nonneg=True)
    exp = cp.Variable(T, nonneg=True)

    # if we start below the floor due to a prior outage, force a recharge to recover
    if soc0_frac < cfg.SOC_FLOOR: 
        n_recovery = int(np.ceil(
            (cfg.SOC_FLOOR - soc0_frac) * batt_kwh / (cfg.BATT_CHARGE_EFF * batt_kw * dt)
        ))
        n_recovery = min(n_recovery, T)
    else:
        n_recovery = 0

    obj = cp.Minimize(dt * (tou @ imp - nbt_eff @ exp))
    cons = [
        imp - exp == net + charge - discharge,
        charge <= batt_kw,
        discharge <= batt_kw,
        E >= 0,
        E <= batt_kwh,
        E[0] == soc0_frac * batt_kwh,
        E[1:] == E[:-1] + cfg.BATT_CHARGE_EFF * charge * dt
        - (discharge / cfg.BATT_DISCHARGE_EFF) * dt,
    ]
    if n_recovery < T:
        cons.append(E[n_recovery + 1:] >= cfg.SOC_FLOOR * batt_kwh)
    if soc_terminal_min > 0:
        cons.append(E[-1] >= soc_terminal_min * batt_kwh)

    prob = cp.Problem(obj, cons)
    prob.solve(solver=cp.CLARABEL, verbose=False)

    soc_f = float(E.value[-1]) / batt_kwh
    traj = {"E": E.value, "imp": imp.value, "exp": exp.value}
    return soc_f, traj


def outage_seg(essential_load, nonessential_load, solar, soc0_frac):
    """
    Compute the shed-minimizing battery schedule for an islanded outage segment.

    The objective is ESSENTIAL_VOLL * essential_shed +
    NONESSENTIAL_VOLL * nonessential_shed (dimensionless priority weights). The SOC
    floor is not enforced, so the battery may run to empty.

    Args:
        essential_load (numpy array): time series (length T) of essential load in kW
        nonessential_load (numpy array): time series (length T) of non-essential load in kW
        solar (numpy array): time series (length T) of PV generation in kW
        soc0_frac (float): state of charge at the start of the outage

    Returns:
        (float, dict): 2-tuple of the final state of charge and the solved trajectory
        (E, essential_shed, nonessential_shed). Raises RuntimeError if the solver failed.
    """
    T = len(essential_load)
    batt_kwh = cfg.BATT_KWH
    batt_kw = batt_kwh / cfg.BATT_DURATION
    dt = cfg.DT

    charge = cp.Variable(T, nonneg=True)
    discharge = cp.Variable(T, nonneg=True)
    E = cp.Variable(T + 1)
    essential_shed = cp.Variable(T, nonneg=True)
    nonessential_shed = cp.Variable(T, nonneg=True)
    curtail = cp.Variable(T, nonneg=True)

    obj = cp.Minimize(
        cfg.ESSENTIAL_VOLL * cp.sum(essential_shed)
        + cfg.NONESSENTIAL_VOLL * cp.sum(nonessential_shed)
    )
    cons = [
        charge <= batt_kw,
        discharge <= batt_kw,
        E >= 0,
        E <= batt_kwh,
        E[0] == soc0_frac * batt_kwh,
        E[1:] == E[:-1] + cfg.BATT_CHARGE_EFF * charge * dt
        - (discharge / cfg.BATT_DISCHARGE_EFF) * dt,
        essential_shed <= essential_load,
        nonessential_shed <= nonessential_load,
        solar + discharge
        == (essential_load - essential_shed)
        + (nonessential_load - nonessential_shed)
        + charge
        + curtail,
    ]
    prob = cp.Problem(obj, cons)
    prob.solve(solver=cp.CLARABEL, verbose=False)

    soc_f = float(E.value[-1]) / batt_kwh
    traj = {
        "E": E.value,
        "essential_shed": essential_shed.value,
        "nonessential_shed": nonessential_shed.value,
    }
    return soc_f, traj


def stitch_yearly_pool(pool, sim_years, tou_arr, nbt_eff_arr):
    """
    Concatenate a home's per-year profiles into one continuous multi-year path.

    Stitching lets the simulation carry state of charge across year boundaries instead
    of restarting each year. The tariff series are tiled to match the new length.
    
    Args:
        pool (list): entries (rsid, ess, ne, solar, ts_idx, year), one per home-year
        sim_years (list): source years to stitch, in order
        tou_arr (numpy array): one year of import rates in $/kWh
        nbt_eff_arr (numpy array): one year of export credit rates in $/kWh

    Returns:
        (list, numpy array, numpy array): 3-tuple of the stitched pool, where each
        entry is (rsid, ess, ne, solar, ts_idx, year_slices) with year_slices =
        [(year, t0, t1), ...], plus the tiled TOU and export rate series
    """
    for name, arr in (("tou_arr", tou_arr), ("nbt_eff_arr", nbt_eff_arr)):
        if len(arr) != cfg.N_STEPS:
            raise ValueError(
                f"{name} has {len(arr)} timesteps; one year is {cfg.N_STEPS}"
            )

    grouped = defaultdict(dict)
    for rsid, ess, ne, sol, ts_idx, yr in pool:
        ts_idx = pd.DatetimeIndex(pd.to_datetime(ts_idx))
        ts_idx, (ess, ne, sol) = _drop_leap_day(ts_idx, [ess, ne, sol])
        grouped[rsid][int(yr)] = (ess, ne, sol, ts_idx)

    stitched_pool = []
    for rsid, year_map in grouped.items():
        ess_parts, ne_parts, sol_parts, ts_parts = [], [], [], []
        year_slices = []
        cursor = 0
        for yr in sim_years:
            if yr not in year_map:
                continue
            ess, ne, sol, ts_idx = year_map[yr]
            lengths = [len(a) for a in (ts_idx, ess, ne, sol)]
            if any(n != cfg.N_STEPS for n in lengths):
                raise ValueError(
                    f"rsid {rsid} year {yr}: expected {cfg.N_STEPS} timesteps per year, "
                    f"got timestamps={lengths[0]}, essential={lengths[1]}, "
                    f"non_essential={lengths[2]}, solar={lengths[3]}"
                )
            n = cfg.N_STEPS
            ess_parts.append(np.asarray(ess))
            ne_parts.append(np.asarray(ne))
            sol_parts.append(np.asarray(sol))
            ts_parts.append(_restamp_year(ts_idx, int(yr)))
            year_slices.append((int(yr), cursor, cursor + n))
            cursor += n
        if not year_slices:
            continue
        stitched_pool.append(
            (
                rsid,
                np.concatenate(ess_parts),
                np.concatenate(ne_parts),
                np.concatenate(sol_parts),
                pd.DatetimeIndex(np.concatenate([p.to_numpy() for p in ts_parts])),
                year_slices,
            )
        )

    tou_stitched = np.tile(np.asarray(tou_arr), len(sim_years))
    nbt_eff_stitched = np.tile(np.asarray(nbt_eff_arr), len(sim_years))
    return stitched_pool, tou_stitched, nbt_eff_stitched


def sim_continuous_period(
    essential_load,
    nonessential_load,
    solar,
    tou,
    nbt_eff,
    ts_idx,
    outage_windows,
    year_slices,
):
    """
    Simulate one home over its whole stitched multi-year path.

    Blue-sky and outage segments alternate with state of charge carried across every
    boundary. Each outage event is its own segment, which simulate._prepare_outages
    guarantees by rejecting overlapping events. Blue-sky segments are solved as a
    receding-horizon MPC: bluesky_seg plans MPC_HORIZON_HOURS ahead, the first part of
    the plan is executed, and the horizon rolls forward.

    Args:
        essential_load (numpy array): time series (length T) of essential load in kW
        nonessential_load (numpy array): time series (length T) of non-essential load in kW
        solar (numpy array): time series (length T) of PV generation in kW
        tou (numpy array): time series (length T) of import rates in $/kWh
        nbt_eff (numpy array): time series (length T) of export credit rates in $/kWh
        ts_idx (DatetimeIndex): timestamp of each of the T timesteps
        outage_windows (list): (start, end, event_idx) windows this home experiences
        year_slices (list): [(year, t0, t1), ...] index ranges of each source year

    Returns:
        period_results (list): one metrics dict per source year, each holding the
        year's outage load, shed energy, percent of outage load served, and the
        per-source-event records under "outage_events"
    """
    T = len(essential_load)
    dt = cfg.DT
    batt_kwh = cfg.BATT_KWH
    horizon_steps = (
        max(1, int(round(cfg.MPC_HORIZON_HOURS / dt))) if cfg.MPC_HORIZON_HOURS > 0 else T
    )

    # Map outage windows (timestamps) onto index ranges.
    windows = []
    for s, e, ev_idx in outage_windows:
        idx = np.where((ts_idx >= s) & (ts_idx < e))[0]
        if len(idx):
            windows.append((int(idx[0]), int(idx[-1]) + 1, ev_idx))
    windows.sort(key=lambda x: x[0])

    # Tile the outage and blue sky segments into contiguous segments. Back-to-back
    # events get no blue-sky segment between them, they just carry state of charge.
    segments, current_loc = [], 0
    for a, b, ev_idx in windows:
        if a < current_loc:
            raise ValueError(
                f"overlapping outage windows at timesteps {a}-{b}; "
                f"sim_continuous_period requires one event per segment"
            )
        if a > current_loc:
            segments.append((current_loc, a, "blue_sky", None))
        segments.append((a, b, "outage", ev_idx))
        current_loc = b
    if current_loc < T:
        segments.append((current_loc, T, "blue_sky", None))

    year_slices = [(yr, int(t0), int(t1)) for yr, t0, t1 in year_slices]

    # Setup annual metrics dictionary
    metrics_by_year = {}
    outage_events_by_year = defaultdict(list)
    for yr, _, _ in year_slices:
        metrics_by_year[yr] = dict(
            weather_year=yr,
            ess_during_outage_kwh=0.0,
            ne_during_outage_kwh=0.0,
            shed_ess_kwh=0.0,
            shed_ne_kwh=0.0,
        )

    # Loop over the entire timeline and optimize each segment, carrying the SOC across
    # boundaries
    soc = cfg.SOC_0
    for t0, t1, mode, ev_idx in segments:
        sl = slice(t0, t1)
        if mode == "blue_sky":
            t = t0
            while t < t1:
                plan_end = min(t + horizon_steps, T)
                exec_end = min(t + horizon_steps, t1)
                _, traj = bluesky_seg(
                    essential_load[t:plan_end] + nonessential_load[t:plan_end],
                    solar[t:plan_end],
                    tou[t:plan_end],
                    nbt_eff[t:plan_end],
                    soc,
                )
                if traj is None:
                    soc = float(np.clip(soc, cfg.SOC_FLOOR, 1.0))
                else:
                    soc = float(traj["E"][exec_end - t]) / batt_kwh
                t = exec_end
        else:
            soc = float(np.clip(soc, 0.0, 1.0))
            soc_in = soc
            soc, traj = outage_seg(
                essential_load[sl],
                np.maximum(0.0, nonessential_load[sl]),
                solar[sl],
                soc,
            )
            ess_shed = np.maximum(0.0, traj["essential_shed"])
            ne_shed = np.maximum(0.0, traj["nonessential_shed"])

            # One event per segment, so the segment's energy is that event's energy.
            # An event straddling a year boundary contributes to each year it covers.
            for yr, y0, y1 in year_slices:
                a, b = max(t0, y0), min(t1, y1)
                if b <= a:
                    continue
                ev_ess = _slice_sum(essential_load, a, b, dt)
                ev_ne = _slice_sum(nonessential_load, a, b, dt)
                ev_shed_ess = float(ess_shed[a - t0:b - t0].sum() * dt)
                ev_shed_ne = float(ne_shed[a - t0:b - t0].sum() * dt)

                metrics = metrics_by_year[yr]
                metrics["ess_during_outage_kwh"] += ev_ess
                metrics["ne_during_outage_kwh"] += ev_ne
                metrics["shed_ess_kwh"] += ev_shed_ess
                metrics["shed_ne_kwh"] += ev_shed_ne

                outage_events_by_year[yr].append({
                    "event_idx": ev_idx,
                    "weather_year": yr,
                    "event_start_ts": ts_idx[a],
                    "event_end_ts": ts_idx[b - 1],
                    "duration_h": (b - a) * dt,
                    "ess_kwh": ev_ess,
                    "ne_kwh": ev_ne,
                    "solar_kwh": _slice_sum(solar, a, b, dt),
                    "shed_ess_kwh": ev_shed_ess,
                    "shed_ne_kwh": ev_shed_ne,
                    "soc_start": soc_in,
                    "soc_end": soc,
                })

    return [
        _finalize_period_metrics(metrics_by_year[yr], outage_events_by_year[yr])
        for yr, _, _ in year_slices
    ]


def assign_outages(outages_df, n_rep_homes, N_total, seed):
    """
    Draw which representative homes experience each outage event.

    Exposure is Bernoulli with p = customers_affected / N_total, so an event affecting
    a subset of a feeder's customers reaches a correspondingly random subset of homes.
    When customers_affected equals the feeder total, p = 1.0 and every representative
    home sees every event.

    Args:
        outages_df (df): outage events, one per row
        n_rep_homes (int): number of representative homes to draw for
        N_total (int): feeder customer total, the Bernoulli denominator
        seed (int): draw seed

    Returns:
        house_outages (dict): pool index -> [(start, end, event_idx), ...], where
        event_idx is the row label of the event in outages_df
    """
    rng = np.random.default_rng(seed)
    house_outages = defaultdict(list)
    for ev_idx, ev in outages_df.iterrows():
        start, end = ev["outage_start"], ev["outage_end"]
        n_affected = ev["customers_affected"]
        n_affected = max(1, int(n_affected) if pd.notna(n_affected) else 1)
        p = min(n_affected / N_total, 1.0)
        hits = rng.random(n_rep_homes) < p
        for pool_idx in np.where(hits)[0]:
            house_outages[int(pool_idx)].append((start, end, ev_idx))
    return house_outages


def run_pool(pool, outages_df, tou_arr, nbt_eff_arr, weights, n_total_customers, seed):
    """
    Assign outages and simulate every representative home in the stitched pool.

    Outages are drawn separately per source year, each with its own seed, then the home
    is simulated over its full continuous multi-year path.

    Args:
        pool (list): stitched pool entries, as returned by stitch_yearly_pool
        outages_df (df): outage events, one per row
        tou_arr (numpy array): stitched import rates in $/kWh
        nbt_eff_arr (numpy array): stitched export credit rates in $/kWh
        weights (dict): resstock_id -> number of households it represents
        n_total_customers (int): feeder customer total, the Bernoulli denominator
        seed (int): base outage-assignment seed; year y uses seed + y

    Returns:
        results (list): one metrics dict per representative home-year, tagged with rsid
        and weight, each carrying its per-source-event records under "outage_events"
    """
    N_total = int(n_total_customers)

    house_outages = defaultdict(list)
    for yr in sorted(outages_df["weather_year"].dropna().astype(int).unique()):
        yr_outages = outages_df[outages_df["weather_year"] == yr]
        local = assign_outages(yr_outages, len(pool), N_total, seed=seed + int(yr))
        for pool_idx, windows in local.items():
            house_outages[int(pool_idx)].extend(windows)

    results = []
    for pool_idx, entry in enumerate(pool):
        rsid, ess_arr, ne_arr, sol_arr, ts_idx, year_slices = entry
        print(f"  representative home {pool_idx + 1}/{len(pool)} (rsid={rsid}) ...",
              flush=True)
        period_results = sim_continuous_period(
            ess_arr,
            ne_arr,
            sol_arr,
            tou_arr,
            nbt_eff_arr,
            ts_idx,
            house_outages.get(pool_idx, []),
            year_slices,
        )
        for row in period_results:
            row["rsid"] = rsid
            row["weight"] = weights.get(rsid, 1)
            results.append(row)
    return results


def _drop_leap_day(ts_idx, arrays):
    """
    Drop Feb 29 from one year of profile data, so every year is N_STEPS long.

    Load and solar profiles are stamped at the end of each interval, so the last step
    of Feb 29 carries a Mar 1 00:00 label. The mask is built on interval starts, which
    removes all 96 steps of the leap day rather than 95 of them. With Feb 29 gone,
    re-stamping the index onto a non-leap simulation year is always valid.

    Only arrays that line up with the index are filtered. A profile of some other
    length is passed through untouched, for the length check in stitch_yearly_pool
    to report.

    Args:
        ts_idx (DatetimeIndex): the year's timestamps
        arrays (list): profile arrays to filter alongside the index

    Returns:
        (DatetimeIndex, list): 2-tuple of the index and arrays with Feb 29 removed
    """
    arrays = [np.asarray(a) for a in arrays]
    starts = ts_idx - pd.Timedelta(hours=cfg.DT)
    keep = ~((starts.month == 2) & (starts.day == 29))
    if keep.all():
        return ts_idx, arrays
    n = len(ts_idx)
    return ts_idx[keep], [a[keep] if len(a) == n else a for a in arrays]


def _restamp_year(ts_idx, year):
    """
    Move one year of end-of-interval timestamps onto another calendar year.

    The year is re-stamped on interval starts and the timestep added back, which keeps
    the boundary labels honest. The last interval of Feb 28 lands on Mar 1 00:00 once
    the leap day has been dropped, and the last interval of December lands on Jan 1
    00:00 of the following year, so consecutive stitched years run continuously
    instead of jumping backwards.

    Args:
        ts_idx (DatetimeIndex): the year's timestamps, with Feb 29 already dropped
        year (int): target calendar year

    Returns:
        ts_idx (DatetimeIndex): the timestamps re-stamped onto the target year
    """
    dt = pd.Timedelta(hours=cfg.DT)
    starts = ts_idx - dt
    return pd.DatetimeIndex([s.replace(year=year) for s in starts]) + dt


def _slice_sum(arr, t0, t1, dt):
    """
    Integrate a kW time series over a slice.

    Args:
        arr (numpy array): time series in kW
        t0 (int): first timestep of the slice
        t1 (int): one past the last timestep of the slice
        dt (float): hours per timestep

    Returns:
        energy (float): energy over the slice in kWh
    """
    if t1 <= t0:
        return 0.0
    return float(np.asarray(arr)[t0:t1].sum() * dt)


def _finalize_period_metrics(metrics, outage_event_records):
    """
    Derive one year's percent of outage load served from its accumulated totals.

    Args:
        metrics (dict): accumulated totals for one home-year, updated in place
        outage_event_records (list): per-source-event records for that year

    Returns:
        metrics (dict): the same dict, with pct_total_served and the per-event records
        filled in. A year with no outage exposure counts as 100% served.
    """
    tot_total = metrics["ess_during_outage_kwh"] + metrics["ne_during_outage_kwh"]
    served = tot_total - metrics["shed_ess_kwh"] - metrics["shed_ne_kwh"]
    metrics["pct_total_served"] = 100 * served / tot_total if tot_total > 0 else 100.0
    metrics["outage_events"] = outage_event_records
    return metrics
