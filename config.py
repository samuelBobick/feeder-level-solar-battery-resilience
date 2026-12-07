import os

_ROOT = os.path.dirname(os.path.abspath(__file__))

# Paths
DATA_DIR = os.path.join(_ROOT, "data")
RESULTS_DIR = os.path.join(_ROOT, "results")
DEMO_FEEDERS_JSON = os.path.join(DATA_DIR, "demo_feeders.json")
TARIFFS_CSV = os.path.join(DATA_DIR, "tariffs.csv")
RESSTOCK_METADATA_PQ = os.path.join(DATA_DIR, "resstock_metadata_ca.parquet")
RESSTOCK_TMY_DIR = os.path.join(DATA_DIR, "resstock", "tmy")
FEEDERS_DIR = os.path.join(DATA_DIR, "feeders")

# Seeds
SEED = 0  # outage assignment
SAMPLING_SEED = 42  # ResStock bootstrap sampling

# Simulation
DT = 0.25  # hours per timestep (15-minute resolution)
N_STEPS = 35040  # timesteps in one year (4 * 24 * 365)
SIM_CALENDAR_YEAR = 2018  # calendar year of the ResStock load profiles
WEATHER_YEARS = [2021, 2022, 2023]  # source years the simulation stitches together

# Outage bounds
MIN_OUTAGE_HOURS = 0.25  # events shorter than one timestep are dropped
MAX_OUTAGE_HOURS = 168  # events longer than 7 days keep only their first 7 days

# Battery specs
BATT_KWH = 10.0  # energy capacity (kWh)
BATT_DURATION = 2.0  # duration (h); power rating = BATT_KWH / BATT_DURATION
BATT_ROUND_TRIP_EFF = 0.92
BATT_CHARGE_EFF = BATT_ROUND_TRIP_EFF**0.5  # one-way charge efficiency
BATT_DISCHARGE_EFF = BATT_ROUND_TRIP_EFF**0.5  # one-way discharge efficiency
SOC_0 = 0.5  # initial state of charge (as a fraction) at the first timestep of the simulation
SOC_FLOOR = 0.20  # minimum SOC during blue-sky operation

# Dispatch objective weights
ESSENTIAL_VOLL = 1.0  # priority weight on essential load shed during outages
NONESSENTIAL_VOLL = 1.0  # priority weight on non-essential load shed
LEAD_IN_TIME = 0.0  # hours of battery pre-charge before an outage
MPC_HORIZON_HOURS = 24.0  # receding-horizon planning window for blue-sky MPC

# Solar spec (assumptions consistent with Sun et al. 2025 - https://www.nature.com/articles/s41560-025-01821-w)
PV_DENSITY = 0.01886  # roof-mounted PV capacity density (kW per ft^2)
GCR_SLANTED = 0.98  # ground coverage ratio, slanted roofs (single-family/mobile)
GCR_FLAT = 0.70  # ground coverage ratio, flat roofs (multi-family)
SOLAR_AZIMUTH = 180  # panel azimuth (180 = south-facing)
SOLAR_ARRAY_TYPE = 1  # PVWatts array type (1 = fixed open rack)
SOLAR_MODULE_TYPE = 0  # PVWatts module type (0 = standard)
SOLAR_LOSSES_PCT = 14  # system losses (%)
SOLAR_DC_AC_RATIO = 1.2  # inverter DC-to-AC oversizing ratio
SOLAR_INV_EFF_PCT = 96.0  # inverter efficiency (%)
PST_UTC_OFFSET_HOURS = -8  # PST is UTC-8; none of our datasets observe DST
UTC_TO_PST_STEPS = int(round(PST_UTC_OFFSET_HOURS / DT))  # timestep shift UTC -> PST
SOLAR_TILT_DEG = 20.0  # panel tilt (degrees from horizontal)

# Tariff (March 2026 PG&E E-ELEC TOU - https://www.pge.com/en/account/rate-plans/electric-home.html)
RATE_SUMMER_PEAK = 0.55214  # $/kWh, Jun-Sep, 4-9 pm
RATE_SUMMER_PART_PEAK = 0.39026  # $/kWh, Jun-Sep, 3-4 pm and 9-12 pm
RATE_SUMMER_OFFPEAK = 0.33358  # $/kWh, all other summer hours
RATE_WINTER_PEAK = 0.32063  # $/kWh, Oct-May, 4-9 pm
RATE_WINTER_PART_PEAK = 0.29854  # $/kWh, Oct-May, 3-4 pm and 9-12 pm
RATE_WINTER_OFFPEAK = 0.28468  # $/kWh, all other winter hours
SUMMER_MONTHS = [6, 7, 8, 9]
PEAK_START_HOUR = 16
PEAK_END_HOUR = 21
PART_PEAK_HOUR = 15

# The 23 out.electricity.* ResStock end-use columns summed into total load.
RESSTOCK_TOTAL_COLS = [
    "out.electricity.ceiling_fan.energy_consumption",
    "out.electricity.clothes_dryer.energy_consumption",
    "out.electricity.clothes_washer.energy_consumption",
    "out.electricity.cooling_fans_pumps.energy_consumption",
    "out.electricity.cooling.energy_consumption",
    "out.electricity.dishwasher.energy_consumption",
    "out.electricity.freezer.energy_consumption",
    "out.electricity.heating_fans_pumps.energy_consumption",
    "out.electricity.heating_hp_bkup.energy_consumption",
    "out.electricity.heating.energy_consumption",
    "out.electricity.hot_tub_heater.energy_consumption",
    "out.electricity.hot_tub_pump.energy_consumption",
    "out.electricity.hot_water.energy_consumption",
    "out.electricity.lighting_exterior.energy_consumption",
    "out.electricity.lighting_garage.energy_consumption",
    "out.electricity.lighting_interior.energy_consumption",
    "out.electricity.mech_vent.energy_consumption",
    "out.electricity.plug_loads.energy_consumption",
    "out.electricity.pool_heater.energy_consumption",
    "out.electricity.pool_pump.energy_consumption",
    "out.electricity.range_oven.energy_consumption",
    "out.electricity.refrigerator.energy_consumption",
    "out.electricity.well_pump.energy_consumption",
]

# The 13 columns classified as essential loads. Plug loads are split 50/50
# essential/non-essential in loads.py.
RESSTOCK_ESSENTIAL_COLS = [
    "out.electricity.ceiling_fan.energy_consumption",
    "out.electricity.cooling_fans_pumps.energy_consumption",
    "out.electricity.cooling.energy_consumption",
    "out.electricity.heating_fans_pumps.energy_consumption",
    "out.electricity.heating_hp_bkup.energy_consumption",
    "out.electricity.heating.energy_consumption",
    "out.electricity.hot_water.energy_consumption",
    "out.electricity.lighting_exterior.energy_consumption",
    "out.electricity.lighting_garage.energy_consumption",
    "out.electricity.lighting_interior.energy_consumption",
    "out.electricity.mech_vent.energy_consumption",
    "out.electricity.range_oven.energy_consumption",
    "out.electricity.refrigerator.energy_consumption",
]

# ResStock sampling
# If a county contains fewer than 15 ResStock entries, we expand the
# load sampling pool to the full public use microdata area (PUMA)
MIN_COUNTY_BUILDINGS = 15

# ResStock public S3 source (TMY3 2024 release 2, CA, upgrade 0)
RESSTOCK_S3_TIMESERIES = (
    "oedi-data-lake/nrel-pds-building-stock/end-use-load-profiles-for-us-building-stock/"
    "2024/resstock_tmy3_release_2/timeseries_individual_buildings/by_state/"
    "upgrade=0/state=CA"
)
