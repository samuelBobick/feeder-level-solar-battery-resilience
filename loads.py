import os
import re
import sys
import numpy as np
import pandas as pd
import config as cfg


def bootstrap_loads(feeder_id, info, seed=None, download=True):
    """
    Build one feeder's housing stock and write it to weights.csv.

    The pool is defined by the shipped metadata parquet (ordered by bldg_id), so the
    draw depends only on the seed, not on which load profiles happen to be present
    on disk.

    Args:
        feeder_id (str): feeder to build, as named in demo_feeders.json
        info (dict): that feeder's demo_feeders.json entry (n_homes, county_fips, puma)
        seed (int, optional): sampling seed. Defaults to cfg.SAMPLING_SEED.
        download (bool, optional): whether to fetch missing load profiles from S3.
            Defaults to True.

    Returns:
        weights_path (str): path to the weights.csv written for this feeder
    """
    seed = cfg.SAMPLING_SEED if seed is None else seed
    n_homes = int(info["n_homes"])

    metadata = pd.read_parquet(cfg.RESSTOCK_METADATA_PQ)
    pool_df, label = build_pool(metadata, info["county_fips"], info.get("puma"))
    print(f"  Pool: {label} ({len(pool_df)} buildings), n_homes={n_homes}, seed={seed}")

    weights = sample_representative_homes(pool_df, n_homes, np.random.default_rng(seed))
    print(f"  Sampled {n_homes} homes -> {len(weights)} unique representative homes")

    out_dir = os.path.join(cfg.FEEDERS_DIR, feeder_id)
    os.makedirs(out_dir, exist_ok=True)
    weights_path = os.path.join(out_dir, "weights.csv")
    weights.reset_index().to_csv(weights_path, index=False)
    print(f"  Saved: {weights_path}")

    if download:
        download_load_profiles(weights.index)
    return weights_path


def build_pool(metadata, county_fips, puma_id):
    """
    Select the ResStock buildings that a feeder's housing stock is sampled from.

    The pool is the feeder's county. If that county holds fewer than
    MIN_COUNTY_BUILDINGS buildings, the pool falls back to the feeder's PUMA (Census
    Public Use Microdata Area, in ResStock GISJOIN format). This only occurs for very rural counties.

    Args:
        metadata (df): ResStock building metadata, one row per bldg_id
        county_fips (str): 5-digit FIPS code of the feeder's county
        puma_id (str): the feeder's PUMA GISJOIN, used only for the fallback

    Returns:
        (df, str): 2-tuple of the pool of candidate buildings and a label describing
        which geography it came from
    """
    county_id = county_fips_to_gisjoin(county_fips)
    subset = metadata[metadata["in.county"] == county_id]
    if len(subset) >= cfg.MIN_COUNTY_BUILDINGS:
        return subset, f"county {county_id}"

    if not puma_id:
        sys.exit(
            f"ERROR: county {county_id} has {len(subset)} buildings "
            f"(< {cfg.MIN_COUNTY_BUILDINGS}) and no 'puma' fallback is set "
            f"in demo_feeders.json"
        )
    print(f"  WARNING: county {county_id} has {len(subset)} buildings "
          f"(< {cfg.MIN_COUNTY_BUILDINGS}); falling back to PUMA {puma_id}")
    subset = metadata[metadata["in.puma"] == puma_id]
    if subset.empty:
        sys.exit(f"ERROR: no ResStock buildings in PUMA {puma_id}")
    return subset, f"PUMA {puma_id} (county fallback)"


def sample_representative_homes(pool_df, n_homes, rng):
    """
    Draw the feeder's representative homes from the sampling pool.

    Buildings are drawn uniformly with replacement, so a sampled building's
    multiplicity is the number of households that representative home stands in
    for on the feeder.

    Args:
        pool_df (df): pool of candidate buildings, as returned by build_pool
        n_homes (int): number of households on the feeder
        rng (numpy Generator): seeded random generator

    Returns:
        weights (series): number of households represented by each sampled bldg_id
    """
    sampled = rng.choice(pool_df["bldg_id"].values, size=n_homes, replace=True)
    return (
        pd.Series(sampled)
        .value_counts()
        .rename_axis("resstock_id")
        .rename("n_properties")
    )


def download_load_profiles(bldg_ids, out_dir=None):
    """
    Fetch any missing representative home load profiles from the public NLR OEDI S3 bucket.

    Downloaded profiles are reduced by process_raw_profile before being written, so
    only the three load columns are stored locally.

    Args:
        bldg_ids (list or index): ResStock building IDs the feeder needs
        out_dir (str, optional): directory to write profiles to. Defaults to
            cfg.RESSTOCK_TMY_DIR.
    """
    out_dir = out_dir or cfg.RESSTOCK_TMY_DIR
    missing = [
        rsid
        for rsid in sorted(set(int(i) for i in bldg_ids))
        if not os.path.exists(os.path.join(out_dir, f"{rsid}.parquet"))
    ]
    if not missing:
        print("  All representative home profiles already present locally.")
        return

    try:
        import s3fs
    except ImportError:
        sys.exit(
            f"ERROR: {len(missing)} representative home profiles are missing "
            f"({missing[:5]}...) and `s3fs` is not installed. "
            f"pip install s3fs, or place the files in {out_dir}/"
        )

    os.makedirs(out_dir, exist_ok=True)
    fs = s3fs.S3FileSystem(anon=True)
    print(f"  Listing {cfg.RESSTOCK_S3_TIMESERIES} ...")
    all_files = fs.glob(cfg.RESSTOCK_S3_TIMESERIES + "/*.parquet")
    id_to_path = {}
    for f in all_files:
        m = re.search(r"/(\d+)-\d+\.parquet$", f)
        if m:
            id_to_path[int(m.group(1))] = f

    for rsid in missing:
        if rsid not in id_to_path:
            print(f"  WARNING: bldg_id {rsid} not found on S3")
            continue
        print(f"  Downloading {rsid} ...")
        with fs.open(id_to_path[rsid], "rb") as fp:
            raw = pd.read_parquet(fp)
        process_raw_profile(raw).to_parquet(os.path.join(out_dir, f"{rsid}.parquet"))
    print(f"  Downloaded {len(missing)} profiles -> {out_dir}/")


# Helpers

def process_raw_profile(raw):
    """
    Reduce a raw ResStock timeseries to the three load columns the simulation uses.

    total is the sum of the 23 out.electricity.* end uses, essential is the 13
    essential end uses plus half of plug loads, and non_essential is the remainder.

    ResStock reports each end use as energy per timestep (kWh per 15 minutes), so
    the sums are divided by cfg.DT to convert them to average power (kW), the unit
    every downstream stage assumes.

    Args:
        raw (df): a building's raw ResStock timeseries parquet

    Returns:
        out (df): timestamp-indexed frame with total, essential, and non_essential
        columns in kW
    """
    present_total = [c for c in cfg.RESSTOCK_TOTAL_COLS if c in raw.columns]
    present_ess = [c for c in cfg.RESSTOCK_ESSENTIAL_COLS if c in raw.columns]
    plug_col = next(
        (c for c in raw.columns if "plug_loads" in c and "electricity" in c), None
    )

    out = pd.DataFrame(index=pd.to_datetime(raw["timestamp"]))
    out.index.name = "timestamp"
    # kWh per timestep -> kW
    out["total"] = raw[present_total].sum(axis=1).values / cfg.DT
    out["essential"] = (
        raw[present_ess].sum(axis=1).values
        + 0.5 * (raw[plug_col].values if plug_col else 0) # half of plug loads are essential
    ) / cfg.DT
    out["non_essential"] = out["total"] - out["essential"]
    return out


def county_fips_to_gisjoin(county_fips):
    """
    Convert a county FIPS code to the GISJOIN format used by ResStock's in.county column.

    GISJOIN pads each level with a leading zero: 'G' + state(2) + '0' + county(3) + '0',
    so '06001' becomes 'G0600010'.

    Args:
        county_fips (str): 5-digit county FIPS code

    Returns:
        gisjoin (str): the county's ResStock in.county identifier
    """
    return "G" + county_fips[:2] + "0" + county_fips[2:] + "0"
