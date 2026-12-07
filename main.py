#!/usr/bin/env python
import argparse
import json
import os
import sys
import time

import config as cfg
import loads
import simulate
import solar

ALL_STAGES = ["loads", "solar", "dispatch"]  # 3 ordered stages of the pipeline
DEFAULT_STAGES = list(ALL_STAGES)

EXAMPLES = """
Examples:
    # Full pipeline on the shipped demo feeder
    python main.py --feeder example_feeder

    # Only re-run the dispatch stage
    python main.py --feeder example_feeder --stages dispatch

    # Regenerate the PVWatts solar profile as well
    NREL_API_KEY=... NREL_EMAIL=... \\
        python main.py --feeder example_feeder --generate-solar-profile
"""


def main():
    parser = argparse.ArgumentParser(
        description="Run the DER resilience pipeline for one feeder.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=EXAMPLES,
    )
    parser.add_argument("--feeder", required=True,
                        help="Feeder ID defined in data/demo_feeders.json")
    parser.add_argument("--out-dir", default=None,
                        help="Results directory (default: results/<feeder>)")
    parser.add_argument("--stages", default=",".join(DEFAULT_STAGES),
                        help=f"Comma-separated stages to run. "
                             f"Default: {','.join(DEFAULT_STAGES)}. "
                             f"All: {','.join(ALL_STAGES)}")
    parser.add_argument("--seed", type=int, default=cfg.SEED,
                        help=f"Dispatch/outage-assignment seed (default: {cfg.SEED})")
    parser.add_argument("--sampling-seed", type=int, default=cfg.SAMPLING_SEED,
                        help=f"Representative-home bootstrap seed "
                             f"(default: {cfg.SAMPLING_SEED})")
    parser.add_argument("--no-download", action="store_true",
                        help="Do not fetch missing ResStock profiles from S3")
    parser.add_argument("--generate-solar-profile", action="store_true",
                        help="Regenerate solar_profile.parquet with PVWatts "
                             "(needs NREL_API_KEY and NREL_EMAIL)")
    args = parser.parse_args()

    stages = parse_stages(args.stages)
    info = load_feeder_info(args.feeder)
    out_dir = args.out_dir or os.path.join(cfg.RESULTS_DIR, args.feeder)
    feeder_dir = os.path.join(cfg.FEEDERS_DIR, args.feeder)

    # Outage events are an input
    outages_csv = os.path.join(feeder_dir, "outages.csv")
    if "dispatch" in stages and not os.path.exists(outages_csv):
        sys.exit(f"ERROR: no outage events found at {outages_csv}. "
                 f"See the README for the expected schema.")

    print(f"Feeder {args.feeder} | county {info['county_fips']} | "
          f"stages: {', '.join(stages)}")
    t_start = time.perf_counter()

    if "loads" in stages:
        print("\n[loads] bootstrapping ResStock representative homes ...")
        loads.bootstrap_loads(
            args.feeder, info, seed=args.sampling_seed,
            download=not args.no_download,
        )

    if "solar" in stages:
        if args.generate_solar_profile:
            print("\n[solar] regenerating PVWatts solar profile ...")
            solar.generate_profile(
                args.feeder, float(info["lat"]), float(info["lon"])
            )
        print("\n[solar] sizing rooftop PV ...")
        solar.size_solar(args.feeder)

    if "dispatch" in stages:
        print("\n[dispatch] running battery dispatch simulation ...")
        simulate.run_feeder(args.feeder, out_dir, seed=args.seed)

    print(f"\nDone in {time.perf_counter() - t_start:.1f}s. Results: {out_dir}/")


def parse_stages(raw):
    """
    Parse the --stages argument into the pipeline stages to run.

    Args:
        raw (str): comma-separated stage names, in any order

    Returns:
        stages (list): the requested stages, in canonical pipeline order
    """
    stages = [s.strip() for s in raw.split(",") if s.strip()]
    unknown = [s for s in stages if s not in ALL_STAGES]
    if unknown:
        sys.exit(f"ERROR: unknown stage(s) {unknown}; choose from {ALL_STAGES}")
    return [s for s in ALL_STAGES if s in stages]


def load_feeder_info(feeder_id):
    """
    Look up one feeder's entry in demo_feeders.json.

    Args:
        feeder_id (str): feeder to look up

    Returns:
        info (dict): that feeder's lat, lon, n_homes, county_fips, and customer counts
    """
    with open(cfg.DEMO_FEEDERS_JSON) as f:
        feeders = json.load(f)
    if feeder_id not in feeders:
        sys.exit(
            f"ERROR: feeder {feeder_id} not in {cfg.DEMO_FEEDERS_JSON}. "
            f"Known feeders: {', '.join(sorted(feeders))}"
        )
    return feeders[feeder_id]


if __name__ == "__main__":
    main()
