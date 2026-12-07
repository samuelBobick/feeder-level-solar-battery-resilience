# Feeder-Level Solar-Battery Resilience Simulation

This is the codebase for "Power Outages and Extreme Weather: Implications for Solar–Battery Resilience," presented at the AGU26 Annual Meeting. The codebase implements the simulation of a residential solar-battery system in response to outage events.

We do not have permission to share the feeder-level outage data used to generate results in our work. Therefore, we instead present this codebase as a general framework to demonstrate the method we use to perform feeder-level outage resilience analysis. The included `example_feeder` is invented for illustration purposes.

## Setup

Runs with Python 3.12.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Quickstart

```bash
python main.py --feeder example_feeder
```

Runs the entire simulation and writes results to `results/example_feeder/`. Below is an explanation of each stage.

- **`loads`** builds the feeder's housing stock. It draws `n_homes`
  households from the ResStock buildings in the feeder's county and splits each
  one's electricity demand into an essential and a non-essential component. Buildings are
  drawn with replacement, so each unique building is a **representative home** whose weight
  is the number of feeder households it stands in for. Consistent with [Sun et al. (2025)](https://www.nature.com/articles/s41560-025-01821-w), we consider refrigeration, lighting, hot water, heating, cooling and half of plug loads as "essential".
- **`solar`** gives every representative home a rooftop PV system. The solar system is sized so that the total annual solar generation = total annual load (in kWh), subject to the roof constraint defined by [Gorman et al. (2023)](https://www.sciencedirect.com/science/article/pii/S0306261923005305).
- **`dispatch`** is the resilience simulation. It simulates the operation of a 10 kWh/5 kW battery with 92% round-trip efficiency, its sized PV system, and its simulated loads. Solar/battery specifications are modifiable in **`config`**.

  -  Grid-connected periods run a 24-hour perfect-forecast receding-horizon linear program minimizing the user's bill (we use the March 2026 PG&E [E-ELEC time-of-use tariffs](https://www.pge.com/en/account/rate-plans/electric-home.html) and [Energy Export Credit Values](https://www.pge.com/en/clean-energy/solar/getting-started-with-solar/solar-billing-plan.html#energyexportcredit)) while maintaining a 20% reserve floor. 
  - During outages, the home islands and a second linear program minimizes load shed.

## Outputs

The `dispatch` stage writes two files to `results/<feeder>/`:

- **`homes.csv`** contains one row per representative home for each simulated year. Each row reports how much load that home faced while it was out, how much of that load went unserved, and the resulting share of outage load its solar-battery system covered.
- **`outage_log.csv`** contains one row per outage event. Each row combines the representative homes that experienced the event, weighting each by the number of feeder households it stands in for, and reports the event's duration, the share of homes affected, the average state of charge entering and leaving the outage, and the share of essential, non-essential, and total load served.

## Data
Data sources are listed in the table below.

| Data | Source |
|---|---|
| Residential load profiles | [NLR ResStock TMY3 2024 release 2](https://oedi-data-lake.s3.amazonaws.com/nrel-pds-building-stock/end-use-load-profiles-for-us-building-stock/2024/resstock_tmy3_release_2/resstock_documentation_2024_release_2.pdf), upgrade 0 |
| ResStock building metadata | [ResStock Data Lake](https://data.openei.org/s3_viewer?bucket=oedi-data-lake&prefix=nrel-pds-building-stock%2Fend-use-load-profiles-for-us-building-stock%2F2024%2Fresstock_tmy3_release_2%2Fmetadata%2F&limit=50) |
| Solar weather (TMY and AMY years 2021–2023) | [NLR NSRDB PSM4](https://nsrdb.nlr.gov/)  |
| Tariff | March 2026 PG&E [E-ELEC time-of-use rates](https://www.pge.com/en/account/rate-plans/electric-home.html) (import) and Solar Billing Plan [Energy Export Credit values](https://www.pge.com/en/clean-energy/solar/getting-started-with-solar/solar-billing-plan.html#energyexportcredit) (export). `data/tariffs.csv` holds one year of 15-minute prices (35,040 rows, no leap day), all rates in USD/kWh. The dispatch reads two columns: `tou_rate` (price paid to import from the grid) and `nbt_total_rate` (credit earned for exporting to the grid). Rows are matched to the load profiles by position, and the year repeats for each simulated year. In each interval the export credit is capped at the import price, so the battery cannot profit by charging from the grid and exporting that energy, which is not allowed by the utility. |
| Outage events | A log of outages that a given distribution feeder experienced. We do not have permission to share this data. One row per event at `data/feeders/<feeder>/outages.csv`, with columns `outage_start`, `outage_end` (timestamps in the year the event happened) and `customers_affected` (how many customers on the feeder lost power). |
| Feeder centroid / customer counts | [PG&E Grid Resource Integration Portal API](https://www.pge.com/assets/pge/docs/about/doing-business-with-pge/pge-grip-user-guide.pdf#page=3.13) |

## Citation

If you use this repository or ideas from it, please cite the following work:

Samuel Bobick, Tao Sun, Chad Zanocco, June Flora, and Ram Rajagopal. “Power Outages and Extreme Weather: Implications for Solar–Battery Resilience.” Poster presented at the AGU26 Annual Meeting, 2026.

```bibtex
@misc{bobick2026outages,
  author       = {Bobick, Samuel and Sun, Tao and Zanocco, Chad and Flora, June and Rajagopal, Ram},
  title        = {Power Outages and Extreme Weather: Implications for Solar--Battery Resilience},
  howpublished = {Poster presented at the AGU26 Annual Meeting},
  year         = {2026}
}
```
