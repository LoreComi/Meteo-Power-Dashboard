# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "5"
# ///
# DBTITLE 1,Power Desk Sandbox Refresh
"""
Power Desk Sandbox Refresh
==========================
Populates dna_snbx_weather.power_desk.* from the Volue delta-share tables and
the Meteomatics silver layer. Schedule: every 6 hours via Lakeflow Jobs
(after the 00z / 12z EC-ENS runs land, ~05:00 and ~17:00 UTC, plus two
in-between refreshes for the hydro / historical legs).

Tables written (all read by weather-power-desk-app/_data.py):
  pop_weights           persons per country per 0.5° grid point (GHS-POP 2025),
                        loaded once from pop_weights_0p5.csv — every Meteomatics
                        country mean below is population-weighted with it
  wind_weights          MW of wind farms per country per 0.5° grid point, loaded once
                        from wind_weights_0p5.csv — the weights of the Meteomatics
                        models' capacity-weighted wind speed in morning_daily (family 'ws')
  fcst_runs            one row per (model_family, pattern, reference_date) kept
  fcst_daily            daily ensemble stats per provider/model/run/metric/area:
                        ens_mean, p10..p90, spread_std, min, max, n_members,
                        normal, anomaly, lead_day
  fcst_spread_clim      "normal" ensemble spread per metric/area/lead_day
                        (and per run month) from the last 365 days of EC-ENS runs
  fcst_members          the last two EC-ENS runs, per member daily values (Volue,
                        reference_date = the INIT time) and the latest Meteomatics
                        EC-ENS / AIFS-ENS members as population-weighted country means
  fcst_member_spatial   the AIFS-ENS 500 hPa geopotential height members (metric
                        Z500) and 2 m temperature members (T2M) on the scenario grid
                        (2°, 35–72 N / 15 W–35 E), departure from the ensemble mean —
                        the EC-AI field the Scenarios tab clusters and maps.
                        (The EC-ENS field, fcst_member_spatial_ecens, and the AIFS-ENS
                        country members, fcst_members_eq, are written by pipeline/:
                        the silver layer has no ecmwf-ens Z500 members)
  hist_daily            actual + normal + anomaly per metric/area/day, with a
                        `source` column: Volue ('AF' / 'N') for every metric since
                        2013, and Meteomatics for temperature — the gold-layer ERA5
                        climatology (the Anomaly Maps' rows) reduced to population-
                        weighted country means since HIST_MM_START_YEAR. The
                        Historical section reads Meteomatics for temperature; the
                        Gas Demand seed keeps Volue
  hydro_daily           Volue hydro reservoir components (WTR/SGW/BAL),
                        actual (SA) and normal (N), per area/day: silver table
                        since 2013 for the Western / Nordic areas, the share
                        (since 2026-05) for SEE and the Eastern European countries
  river_temp_volue      the deltashare's 27 river-temperature stations (`riv`
  river_stations_volue  curves): daily synthetic actual + latest ec00/ec12 run,
                        in the layout of the pipeline's river_temp_eq
  gas_demand_daily      daily temperature / wind / solar with the normal, per
                        pattern and run, last 8 days of runs — ENS means
                        (ec00ens/ec12ens/gfs00ens, tag='Avg') plus Op
                        deterministic runs (ec00/gfs00, tag='__no_tag__').
                        Feeds the Gas Demand section (LDZ + wind/solar RDL)
  wr_patterns           the 7 fixed weather-regime patterns on the 121 x 241
  wr_norm / wr_amplitude  domain, their normalisation constants and the
                        day-of-year amplitude — built once from wr_patterns.npz
  wr_gph_clim           ERA5 day-of-year mean Z500 per grid point (once)
  wr_forecast_members   per run / member / lead day: 7 IWR values + regime
  wr_reanalysis_daily   ERA5 classified into regimes, for the climatology
  reanalysis_daily      Meteologica ERA5 reanalysis wind / solar generation per
                        country and CET day since 1979, latest vintage only
  weather_indexes       CREATE IF NOT EXISTS — daily teleconnection indices, loaded
                        by pipeline/indices_upload.py from all_daily_indices.csv
  meteologica_members   CREATE IF NOT EXISTS — populated only if METEOLOGICA_TABLE set

Lookup tables below mirror weather-power-desk-app/_config.py — update both.
"""
import os
from datetime import datetime

VOLUE = "dna_prod_silver.volue"               # set to the delta-share catalog if mounted elsewhere
MM = "dna_prod_silver.meteomatics"
SBX = "dna_snbx_weather.power_desk"
APP_SP = "82058742-a661-4413-9d6c-9fffe0f6e45d"  # weather-power-desk-app service principal

METEOMATICS_MEMBER_TABLE = ""   # e.g. "dna_snbx_weather.meteomatics_members.temperature_forecast_members"
METEOLOGICA_TABLE = ""          # e.g. "dna_snbx_weather.meteologica.ensext_daily"

print(f"Refresh started: {datetime.now()}")
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {SBX}")
try:
    spark.sql(f"GRANT USE CATALOG ON CATALOG dna_snbx_weather TO `{APP_SP}`")
    spark.sql(f"GRANT USE SCHEMA, SELECT ON SCHEMA {SBX} TO `{APP_SP}`")
    print("Grants re-applied for the app SP")
except Exception as e:  # governance jobs sometimes own these grants
    print(f"Grant skipped: {e}")

# COMMAND ----------

# DBTITLE 1,Lookup tables (mirror _config.py)
AREAS = ["DE", "FR", "IT", "ES", "UK", "NL", "BE", "PL", "CZ", "HU", "NO", "SE", "FI", "DK",
         "PT", "SI", "SK", "HR", "EE", "LV", "LT", "AT", "CH", "RO"]
AREA_SQL = ",".join(f"'{a}'" for a in AREAS)

METRICS = {
    # name: (category, forecast table, history table, scale to display unit)
    "Temperature":          ("TT",  "temperature_consumption_forecast", "temperature_consumption", 1.0),
    "Wind":                 ("WND", "production_forecast",              "production",              0.001),
    "Solar":                ("SPV", "production_forecast",              "production",              0.001),
    "Precipitation energy": ("RRE", "precipitation_forecast",           "precipitation",           1.0),
}

VOLUE_MODELS = {
    "EC-ENS":      ["ec00ens", "ec12ens"],
    "EC-Extended": ["ecmonthly"],
    "GFS-ENS":     ["gfs00ens"],
}
N_RUNS_KEPT = 6

METEOMATICS_MODELS = {
    "Meteomatics EC-ENS":   ("ecmwf-ens",      "t_mean_2m_24h_c_ecmwf_ens_p1d"),
    "Meteomatics AIFS-ENS": ("ecmwf-aifs-ens", "t_mean_2m_24h_c_ecmwf_aifs_ens_p1d"),
}

COUNTRY_BBOX = {
    "DE": (47.5, 55.0, 6.0, 15.0),   "FR": (42.5, 51.0, -4.5, 8.0),   "IT": (37.0, 47.0, 7.0, 18.5),
    "ES": (36.0, 43.5, -9.5, 3.0),   "UK": (50.0, 58.5, -7.5, 1.5),   "NL": (50.5, 53.5, 3.5, 7.0),
    "BE": (49.5, 51.5, 2.5, 6.5),    "PL": (49.0, 54.5, 14.0, 24.0),  "CZ": (48.5, 51.0, 12.0, 18.5),
    "HU": (45.5, 48.5, 16.0, 22.5),  "NO": (58.0, 64.0, 5.0, 12.0),   "SE": (55.5, 64.0, 11.5, 19.0),
    "FI": (60.0, 66.0, 21.0, 30.0),  "DK": (54.5, 57.5, 8.0, 12.5),   "PT": (37.0, 42.0, -9.5, -6.5),
    "SI": (45.5, 46.5, 13.5, 16.5),  "SK": (47.5, 49.5, 17.0, 22.5),  "HR": (42.5, 46.5, 13.5, 19.5),
    "EE": (57.5, 59.5, 22.0, 28.0),  "LV": (55.5, 58.0, 21.0, 28.0),  "LT": (54.0, 56.5, 21.0, 26.5),
    # last on purpose: the first matching box wins and Romania's west overlaps Hungary's east
    "RO": (43.5, 48.3, 20.2, 29.7),
}

# Hydro areas: the silver table (long history, 2011-2013 →) covers the Western and
# Nordic ones; SEE and the Eastern European countries exist only in the Volue
# share (since 2026-05-19) and are read from there — cell 6 unions the two.
HYDRO_AREAS = ["FR", "CH", "AT", "IT", "NP", "ES", "SEE", "DE", "NO", "SE", "FI",
               "SI", "HR", "BA", "RS", "MK", "BG", "RO", "GR"]
HYDRO_COMPONENTS = ["WTR", "SGW", "BAL"]
VOLUE_DS = "dna_prod_silver.volue_deltashare"    # the share: river `riv` curves (6b) and the Eastern hydro areas (6)

# Gold-layer ERA5 climatology: value / normal / anomaly per 0.5° grid point and
# day. Two cells read it — 8 (the Anomaly Maps' monthly grid means) and 5 (the
# Meteomatics temperature history) — so that a country's anomaly in the history
# tab and the map it sits on are the same numbers. The notebook must run as a
# user with dna_prod_gold access; the app SP never touches it.
GOLD = "dna_prod_gold.weather"
GOLD_BBOX = "CAST(t.latitude AS DOUBLE) BETWEEN 34 AND 72 AND CAST(t.longitude AS DOUBLE) BETWEEN -12 AND 36"
MAP_SOURCES = [
    # (app metric name, gold table, curve, unit)
    ("Temperature",          "temperature_meteomatics_climatology",              "t_mean_2m_24h_c_ecmwf_era5_p1d",      "°C"),
    ("Wind speed (200 hPa)", "wind_speed_meteomatics_climatology",               "wind_speed_200hpa_ms_ecmwf_era5_p1d",  "m/s"),
    ("Precipitation",        "precipitation_forecast_meteomatics_climatology",   "precip_24h_mm_mix_p1d",                "mm"),
]
HIST_MM_TABLE, HIST_MM_CURVE = MAP_SOURCES[0][1], MAP_SOURCES[0][2]   # the temperature rows
HIST_MM_START_YEAR = 1979           # ERA5 record as far back as the maps offer it


def country_case_sql(lat="latitude", lon="longitude") -> str:
    lines = ["CASE"]
    for code, (la0, la1, lo0, lo1) in COUNTRY_BBOX.items():
        lines.append(f"  WHEN {lat} >= {la0} AND {lat} <= {la1} AND {lon} >= {lo0} AND {lon} <= {lo1} THEN '{code}'")
    lines.append("END")
    return "\n".join(lines)


COUNTRY_CASE = country_case_sql()
CET_DAY = "DATE(from_utc_timestamp(delivery_start, 'CET'))"

# Meteomatics country means are POPULATION-WEIGHTED (cell 1a, build_pop_weights.py):
# {SBX}.pop_weights holds, per country and 0.5° grid point, the persons of that
# country in that cell, and a country mean is SUM(value * population) /
# SUM(population) over the cells that join. COUNTRY_BBOX / COUNTRY_CASE above are
# only the fallback for when the weights have not been loaded yet.
POP_WEIGHTS_PATH = os.environ.get(
    "POP_WEIGHTS_PATH",
    "/Workspace/Users/lorenzo.comi@axpo.com/Meteo-Power-Dashboard/weather-power-desk-app/pop_weights_0p5.csv")
WIND_WEIGHTS_PATH = os.environ.get("WIND_WEIGHTS_PATH", os.path.join(os.path.dirname(POP_WEIGHTS_PATH), "wind_weights_0p5.csv"))
POP_GRID_RES = 0.5                      # the weights' grid step — the Meteomatics silver grid
# Pruning box for every gridded Meteomatics read (alias `t`): the weights' extent.
MM_BBOX = "t.latitude BETWEEN 34 AND 72 AND t.longitude BETWEEN -12 AND 36"


def count(table: str) -> None:
    n = spark.sql(f"SELECT COUNT(*) FROM {SBX}.{table}").first()[0]
    print(f"{table}: {n:,} rows")


# COMMAND ----------

# DBTITLE 1,1a. Population weights for Meteomatics country means (loaded once)
# Built offline by build_pop_weights.py from GHS-POP 2025 (JRC GHSL, ~1 km) and
# Europe_merged.shp: per country and 0.5° grid point, the persons of that country
# living in that cell. Population is assigned to countries at ~1 km and only then
# summed into the 0.5° cells, so a border cell carries both countries' shares and
# coastal population is not lost with a cell whose centre happens to be at sea.
#
# A country mean of a gridded Meteomatics field is then the population-weighted
# mean over the cells that join — the consumption-weighted temperature the desk
# reads (Morning_Report/meteomatics_morning_report.py), not the arithmetic mean
# over a bounding box. Persons rather than fractions are stored so that a group
# of countries (Nordics, Iberia, SEE) is weighted right by summing over the group.
if spark.catalog.tableExists(f"{SBX}.pop_weights"):
    print("pop_weights already loaded — skipping (drop the table to reload a new file)")
elif os.path.exists(POP_WEIGHTS_PATH):
    import pandas as _pd
    _w = _pd.read_csv(POP_WEIGHTS_PATH)
    assert {"area", "latitude", "longitude", "population"} <= set(_w.columns), list(_w.columns)
    spark.createDataFrame(_w).write.mode("overwrite").saveAsTable(f"{SBX}.pop_weights")
    print(f"pop_weights: {len(_w):,} cells, {_w['area'].nunique()} countries, "
          f"{_w['population'].sum() / 1e6:,.1f} M persons")
else:
    print(f"!! {POP_WEIGHTS_PATH} not found — Meteomatics country means fall back to bounding-box "
          "averages until the file is uploaded and this cell re-run")
POP_WEIGHTED = spark.catalog.tableExists(f"{SBX}.pop_weights")

# Wind-capacity weights, the same way: per country and 0.5° grid point the MW of wind farms
# standing in that cell (build_wind_weights.py, from wind_power_europe.gpkg) — the weights of
# the capacity-weighted wind speed of cell 7. The local pipeline creates the table too
# (pipeline/google_weathernext.py reads the same CSV), so it is normally already there.
if spark.catalog.tableExists(f"{SBX}.wind_weights"):
    print("wind_weights already loaded — skipping (drop the table to reload a new file)")
elif os.path.exists(WIND_WEIGHTS_PATH):
    import pandas as _pd
    _ww = _pd.read_csv(WIND_WEIGHTS_PATH)
    assert {"area", "latitude", "longitude", "capacity_mw"} <= set(_ww.columns), list(_ww.columns)
    spark.createDataFrame(_ww).write.mode("overwrite").saveAsTable(f"{SBX}.wind_weights")
    print(f"wind_weights: {len(_ww):,} cells, {_ww['area'].nunique()} countries, {_ww['capacity_mw'].sum() / 1e3:,.1f} GW")
else:
    print(f"!! {WIND_WEIGHTS_PATH} not found — no capacity-weighted wind speed for the Meteomatics models (cell 7)")
WIND_WEIGHTED = spark.catalog.tableExists(f"{SBX}.wind_weights")


def snap(col: str) -> str:
    """Snap a silver-table coordinate onto the weights' grid, so the join does not
    depend on the two tables' floats agreeing to the last bit."""
    k = round(1 / POP_GRID_RES)
    return f"ROUND(CAST({col} AS DOUBLE) * {k}) / {k}"


# The fragments every Meteomatics country mean is written with. The gridded source
# is aliased `t`; `area` and `mean` go into the SELECT, `join` right after the FROM.
if POP_WEIGHTED:
    CM = {"join": f"JOIN {SBX}.pop_weights w ON w.latitude = {snap('t.latitude')} "
                  f"AND w.longitude = {snap('t.longitude')}",
          "area": "w.area", "weight": "w.population", "method": "population-weighted"}
else:
    CM = {"join": "", "area": country_case_sql("t.latitude", "t.longitude"), "weight": "1.0",
          "method": "bounding-box average"}
CM["mean"] = f"SUM(t.value * {CM['weight']}) / SUM({CM['weight']})"
print(f"Meteomatics country means: {CM['method']}")

# Do the weights meet the silver grid? Every populated cell should find a forecast
# point; a misaligned grid would silently drop people, so say so loudly.
if POP_WEIGHTED:
    _model = next(iter(METEOMATICS_MODELS.values()))[0]
    _cov = spark.sql(f"""
        WITH g AS (
          SELECT DISTINCT {snap('t.latitude')} AS latitude, {snap('t.longitude')} AS longitude
          FROM {MM}.temperature_forecast t
          WHERE t.model = '{_model}' AND {MM_BBOX}
            AND t.created_at = (SELECT MAX(created_at) FROM {MM}.temperature_forecast WHERE model = '{_model}')
        )
        SELECT SUM(w.population) AS pop,
               SUM(CASE WHEN g.latitude IS NOT NULL THEN w.population ELSE 0 END) AS pop_matched
        FROM {SBX}.pop_weights w
        LEFT JOIN g ON g.latitude = w.latitude AND g.longitude = w.longitude
    """).first()
    _share = (_cov["pop_matched"] or 0) / _cov["pop"] if _cov["pop"] else 0.0
    print(f"pop_weights coverage by the {_model} grid: {_share:.1%} of the population sits on a forecast point")
    if _share < 0.95:
        print("!! the silver grid does not line up with the 0.5° weights — check POP_GRID_RES and the "
              "latitude/longitude values of temperature_forecast before trusting the country means")

# COMMAND ----------

# DBTITLE 1,1. Forecast runs kept per model family
# Volue's reference_date is the run's ISSUE DAY at midnight CET, stored in UTC —
# 22:00 (summer) or 23:00 (winter) the evening before — and it is the SAME for
# the 00z and the 12z run of that day. So a run is (CET day of reference_date,
# init_hour), init_hour coming from the pattern name (ec00ens → 0, ec12ens → 12),
# and runs are ranked on exactly that: ordering on reference_date alone put a
# 12z run ahead of the next morning's 00z and made "Latest -1 / -2 / -3" jump
# between dates. The app derives the same init time (_data.volue_init_time).
INIT_DAY = "DATE(from_utc_timestamp(reference_date, 'CET'))"
run_unions = []
for family, patterns in VOLUE_MODELS.items():
    for pat in patterns:
        init_hour = 12 if "12" in pat else 0
        run_unions.append(f"""
        SELECT '{family}' AS model_family, '{pat}' AS pattern,
               {init_hour} AS init_hour, reference_date
        FROM {VOLUE}.temperature_consumption_forecast
        WHERE curve_name LIKE '%{pat}%' AND data_type = 'F' AND tag = 'Avg'
          AND array_contains(categories, 'TT')
          AND reference_date >= current_timestamp() - INTERVAL 14 DAYS
        GROUP BY reference_date
        """)

spark.sql(f"""
CREATE OR REPLACE TABLE {SBX}.fcst_runs AS
WITH all_runs AS ({" UNION ALL ".join(run_unions)}),
ranked AS (
  SELECT model_family, pattern, init_hour, reference_date, {INIT_DAY} AS init_day,
         DENSE_RANK() OVER (PARTITION BY model_family
                            ORDER BY {INIT_DAY} DESC, init_hour DESC) AS run_rank
  FROM all_runs
)
SELECT model_family, pattern, init_hour, reference_date, init_day, run_rank,
       CASE WHEN run_rank = 1 THEN 'Latest' ELSE CONCAT('Latest -', run_rank - 1) END AS run_label,
       current_timestamp() AS snapshot_ts
FROM ranked WHERE run_rank <= {N_RUNS_KEPT}
""")
count("fcst_runs")

# COMMAND ----------

# DBTITLE 1,2. Daily ensemble statistics per run / metric / area (Volue)
# The silver layer carries only part of Volue's catalogue: no Austria / Switzerland, precipitation
# energy only for some zones (NO1-5, SE1-4, IB…), no national temperature normal for CZ ES PT SK SI
# HR NO SE DK. Power_dashboard/pipeline (volue_fcst_extra.py, run_morning.bat) reads those from
# wapi into two sandbox tables in this cell's own units and daily convention (raw Volue unit,
# CET-day average): fcst_extra_daily (the ensemble statistics below, per run) and
# fcst_extra_normals. They fill ONLY what silver lacks — a run / area silver has, or a normal day
# silver has, is never taken from them — and are skipped while they do not exist.
EXTRA_DAILY, EXTRA_NORMALS = f"{SBX}.fcst_extra_daily", f"{SBX}.fcst_extra_normals"


def _table_ok(name: str) -> bool:
    try:
        spark.table(name).limit(1).collect()
        return True
    except Exception as e:
        print(f"{name} not readable ({str(e)[:80]}) — skipped")
        return False


HAS_EXTRA_DAILY, HAS_EXTRA_NORMALS = _table_ok(EXTRA_DAILY), _table_ok(EXTRA_NORMALS)
SCALE_CASE = "CASE {col} " + " ".join(f"WHEN '{n}' THEN {m[3]}" for n, m in METRICS.items()) + " END"


def normals_sql(names, days_back: int = 2, days_ahead: int = 50) -> str:
    """metric, area, day, normal (display unit) for the given METRICS names: the silver history
    table's 'N' curves, topped up from fcst_extra_normals for the (metric, area, day) silver lacks."""
    window = f"current_date() - INTERVAL {days_back} DAYS AND current_date() + INTERVAL {days_ahead} DAYS"
    silver = " UNION ALL ".join(f"""
        SELECT '{n}' AS metric, area, {CET_DAY} AS day, AVG(value) * {METRICS[n][3]} AS normal
        FROM {VOLUE}.{METRICS[n][2]}
        WHERE array_contains(categories, '{METRICS[n][0]}') AND data_type = 'N'
          AND area IN ({AREA_SQL}) AND delivery_start BETWEEN {window}
        GROUP BY area, {CET_DAY}""" for n in names)
    if not HAS_EXTRA_NORMALS:
        return silver
    in_names = ",".join(f"'{n}'" for n in names)
    return f"""
        SELECT * FROM ({silver})
        UNION ALL
        SELECT e.metric, e.area, e.day, e.normal * {SCALE_CASE.format(col="e.metric")} AS normal
        FROM {EXTRA_NORMALS} e LEFT ANTI JOIN ({silver}) s ON s.metric = e.metric AND s.area = e.area AND s.day = e.day
        WHERE e.metric IN ({in_names}) AND e.area IN ({AREA_SQL}) AND e.day BETWEEN {window}"""


metric_blocks = []
for name, (cat, fcst_tbl, hist_tbl, scale) in METRICS.items():
    metric_blocks.append(f"""
    SELECT 'Volue' AS provider, r.model_family, r.pattern, r.init_hour, r.reference_date, r.run_rank, r.run_label,
           '{name}' AS metric, f.area, {CET_DAY} AS day, f.tag, AVG(f.value) * {scale} AS value
    FROM {VOLUE}.{fcst_tbl} f
    JOIN {SBX}.fcst_runs r
      ON f.curve_name LIKE CONCAT('%', r.pattern, '%')
     AND f.reference_date BETWEEN r.reference_date - INTERVAL 3 HOURS AND r.reference_date + INTERVAL 3 HOURS
    WHERE array_contains(f.categories, '{cat}') AND f.data_type = 'F'
      AND f.area IN ({AREA_SQL})
      AND f.delivery_start >= current_date() - INTERVAL 2 DAYS
    GROUP BY r.model_family, r.pattern, r.init_hour, r.reference_date, r.run_rank, r.run_label, f.area, {CET_DAY}, f.tag
    """)

# the pipeline's statistics for the runs / areas silver lacks, on the same run list and ranks
_sc = SCALE_CASE.format(col="e.metric")
extra_cte = f""",
extra AS (
  SELECT 'Volue' AS provider, r.model_family, r.pattern, r.init_hour, r.reference_date, r.run_rank, r.run_label,
         e.metric, e.area, e.day,
         e.ens_mean * {_sc} AS ens_mean, e.p10 * {_sc} AS p10, e.p25 * {_sc} AS p25, e.p50 * {_sc} AS p50,
         e.p75 * {_sc} AS p75, e.p90 * {_sc} AS p90, e.spread_std * {_sc} AS spread_std,
         e.ens_min * {_sc} AS ens_min, e.ens_max * {_sc} AS ens_max, CAST(e.n_members AS BIGINT) AS n_members
  FROM {EXTRA_DAILY} e
  JOIN {SBX}.fcst_runs r
    ON r.pattern = e.pattern
   AND e.reference_date BETWEEN r.reference_date - INTERVAL 3 HOURS AND r.reference_date + INTERVAL 3 HOURS
  WHERE e.area IN ({AREA_SQL}) AND e.day >= current_date() - INTERVAL 2 DAYS
),
agg_all AS (
  SELECT * FROM agg_silver
  UNION ALL
  SELECT x.* FROM extra x LEFT ANTI JOIN agg_silver a
    ON a.pattern = x.pattern AND a.reference_date = x.reference_date AND a.metric = x.metric AND a.area = x.area
)""" if HAS_EXTRA_DAILY else ",\nagg_all AS (SELECT * FROM agg_silver)"

spark.sql(f"""
CREATE OR REPLACE TABLE {SBX}.fcst_daily AS
WITH member_daily AS ({" UNION ALL ".join(metric_blocks)}),
agg_silver AS (
  SELECT provider, model_family, pattern, init_hour, reference_date, run_rank, run_label, metric, area, day,
         MAX(CASE WHEN tag = 'Avg' THEN value END)                          AS ens_mean,
         percentile_approx(CASE WHEN tag != 'Avg' THEN value END, 0.10)     AS p10,
         percentile_approx(CASE WHEN tag != 'Avg' THEN value END, 0.25)     AS p25,
         percentile_approx(CASE WHEN tag != 'Avg' THEN value END, 0.50)     AS p50,
         percentile_approx(CASE WHEN tag != 'Avg' THEN value END, 0.75)     AS p75,
         percentile_approx(CASE WHEN tag != 'Avg' THEN value END, 0.90)     AS p90,
         STDDEV(CASE WHEN tag != 'Avg' THEN value END)                      AS spread_std,
         MIN(CASE WHEN tag != 'Avg' THEN value END)                         AS ens_min,
         MAX(CASE WHEN tag != 'Avg' THEN value END)                         AS ens_max,
         COUNT(DISTINCT CASE WHEN tag != 'Avg' THEN tag END)                AS n_members
  FROM member_daily
  GROUP BY provider, model_family, pattern, init_hour, reference_date, run_rank, run_label, metric, area, day
){extra_cte},
normals AS ({normals_sql(list(METRICS))})
SELECT a.provider, a.model_family, a.pattern, a.init_hour, a.reference_date, a.run_rank, a.run_label,
       a.metric, a.area, a.day,
       DATEDIFF(a.day, DATE(a.reference_date)) AS lead_day,
       COALESCE(a.ens_mean, a.p50) AS ens_mean,
       a.p10, a.p25, a.p50, a.p75, a.p90, a.spread_std, a.ens_min, a.ens_max, a.n_members,
       n.normal,
       COALESCE(a.ens_mean, a.p50) - n.normal AS anomaly,
       CASE WHEN n.normal IS NOT NULL AND n.normal != 0
            THEN (COALESCE(a.ens_mean, a.p50) / n.normal - 1) * 100 END AS anomaly_pct,
       current_timestamp() AS snapshot_ts
FROM agg_all a
LEFT JOIN normals n ON n.metric = a.metric AND n.area = a.area AND n.day = a.day
""")
count("fcst_daily")

# COMMAND ----------

# DBTITLE 1,2b. Meteomatics EC-ENS / AIFS-ENS ensemble means as population-weighted country means
# The silver Meteomatics tables' ensemble mean, reduced to one value per country
# with the population weights of cell 1a (CM fragments), so they contribute a
# second and third "mean" line to the forecast values view.
mm_blocks = []
for label, (model, curve) in METEOMATICS_MODELS.items():
    mm_blocks.append(f"""
    SELECT 'Meteomatics' AS provider, '{label}' AS model_family, '{model}' AS pattern,
           t.created_at AS reference_date, 1 AS run_rank, 'Latest' AS run_label,
           'Temperature' AS metric, {CM['area']} AS area, CAST(t.delivery_start AS DATE) AS day,
           {CM['mean']} AS ens_mean
    FROM {MM}.temperature_forecast t {CM['join']}
    WHERE t.model = '{model}' AND t.curve_name = '{curve}'
      AND t.created_at = (SELECT MAX(created_at) FROM {MM}.temperature_forecast WHERE model = '{model}')
      AND {MM_BBOX}
    GROUP BY t.created_at, {CM['area']}, CAST(t.delivery_start AS DATE)
    """)

spark.sql(f"""
INSERT INTO {SBX}.fcst_daily
WITH mm AS ({" UNION ALL ".join(mm_blocks)}),
normals AS ({normals_sql(["Temperature"])})
SELECT m.provider, m.model_family, m.pattern,
       -- the cycle this load belongs to: the latest 00z / 12z at least 5 h before created_at. The silver
       -- layer is loaded about 07:45 and 19:45 UTC and both loads of a day cover the same days with
       -- different values: the morning load is the 00z, the evening one the 12z (the app, _data.snap_to_init_time,
       -- applies the same rule to morning_daily's Meteomatics rows)
       CASE WHEN HOUR(m.reference_date) >= 17 THEN 12 WHEN HOUR(m.reference_date) >= 5 THEN 0 ELSE 12 END AS init_hour,
       m.reference_date, m.run_rank, m.run_label,
       m.metric, m.area, m.day, DATEDIFF(m.day, DATE(m.reference_date)) AS lead_day,
       m.ens_mean, NULL AS p10, NULL AS p25, NULL AS p50, NULL AS p75, NULL AS p90,
       NULL AS spread_std, NULL AS ens_min, NULL AS ens_max, 0 AS n_members,
       n.normal, m.ens_mean - n.normal AS anomaly,
       CASE WHEN n.normal IS NOT NULL AND n.normal != 0 THEN (m.ens_mean / n.normal - 1) * 100 END AS anomaly_pct,
       current_timestamp() AS snapshot_ts
FROM mm m LEFT JOIN normals n ON n.area = m.area AND n.day = m.day
WHERE m.area IS NOT NULL
""")
count("fcst_daily")

# COMMAND ----------

# DBTITLE 1,3. Normal ensemble spread per lead day (uncertainty baseline)
# For every EC-ENS 00z run in the last year: per member daily mean, then the
# across-member std per (metric, area, lead_day). Aggregated two ways — all
# runs, and runs grouped by calendar month — so the app can compare today's
# spread with "a normal spread for this lead day at this time of year".
spread_blocks = []
for name, (cat, fcst_tbl, hist_tbl, scale) in METRICS.items():
    if name == "Precipitation energy":
        continue
    spread_blocks.append(f"""
    SELECT '{name}' AS metric, area, reference_date, tag,
           {CET_DAY} AS day, AVG(value) * {scale} AS value
    FROM {VOLUE}.{fcst_tbl}
    WHERE array_contains(categories, '{cat}') AND data_type = 'F' AND tag != 'Avg'
      AND curve_name LIKE '%ec00ens%'
      AND area IN ({AREA_SQL})
      AND reference_date >= current_timestamp() - INTERVAL 365 DAYS
      AND delivery_start >= reference_date
    GROUP BY area, reference_date, tag, {CET_DAY}
    """)

spark.sql(f"""
CREATE OR REPLACE TABLE {SBX}.fcst_spread_clim AS
WITH member_daily AS ({" UNION ALL ".join(spread_blocks)}),
per_run AS (
  SELECT metric, area, reference_date, DATEDIFF(day, DATE(reference_date)) AS lead_day,
         MONTH(reference_date) AS run_month,
         STDDEV(value) AS spread_std, percentile_approx(value, 0.9) - percentile_approx(value, 0.1) AS spread_p90_p10,
         COUNT(DISTINCT tag) AS n_members
  FROM member_daily
  GROUP BY metric, area, reference_date, DATEDIFF(day, DATE(reference_date)), MONTH(reference_date)
  HAVING COUNT(DISTINCT tag) >= 5
)
SELECT metric, area, lead_day, 0 AS run_month,
       AVG(spread_std) AS spread_std_mean, percentile_approx(spread_std, 0.25) AS spread_std_p25,
       percentile_approx(spread_std, 0.75) AS spread_std_p75,
       AVG(spread_p90_p10) AS spread_p90_p10_mean, COUNT(*) AS n_runs
FROM per_run GROUP BY metric, area, lead_day
UNION ALL
SELECT metric, area, lead_day, run_month,
       AVG(spread_std), percentile_approx(spread_std, 0.25), percentile_approx(spread_std, 0.75),
       AVG(spread_p90_p10), COUNT(*)
FROM per_run GROUP BY metric, area, lead_day, run_month
""")
count("fcst_spread_clim")

# COMMAND ----------

# DBTITLE 1,4. Per-member daily values of the latest EC-ENS run (scenario inputs)
member_blocks = []
for name, (cat, fcst_tbl, hist_tbl, scale) in METRICS.items():
    if name == "Precipitation energy":
        continue
    # The last two EC-ENS runs (00z and 12z), each stamped with its INIT time —
    # init_day at init_hour UTC — not Volue's issue-day stamp, which is the same
    # for both cycles: the Scenarios tab reads these members on the member IDs of
    # a Z500 field fetched separately (pipeline, EC-ENS) and must pick the rows of
    # the SAME run, since member 7 of the 00z is a different atmosphere from
    # member 7 of the 12z. Two runs kept so the match survives the hours between
    # the two refresh schedules.
    member_blocks.append(f"""
    SELECT 'Volue' AS provider, 'EC-ENS' AS model,
           CAST(CONCAT(CAST(r.init_day AS STRING), ' ', LPAD(CAST(r.init_hour AS STRING), 2, '0'), ':00:00') AS TIMESTAMP) AS reference_date,
           '{name}' AS metric, f.area,
           {CET_DAY} AS day, f.tag AS member, AVG(f.value) * {scale} AS value
    FROM {VOLUE}.{fcst_tbl} f
    JOIN (SELECT pattern, reference_date, init_day, init_hour FROM {SBX}.fcst_runs
          WHERE model_family = 'EC-ENS' AND run_rank <= 2) r
      ON f.curve_name LIKE CONCAT('%', r.pattern, '%')
     AND f.reference_date BETWEEN r.reference_date - INTERVAL 3 HOURS AND r.reference_date + INTERVAL 3 HOURS
    WHERE array_contains(f.categories, '{cat}') AND f.data_type = 'F' AND f.tag != 'Avg'
      AND f.area IN ({AREA_SQL}) AND f.delivery_start >= current_date()
    GROUP BY r.init_day, r.init_hour, f.area, {CET_DAY}, f.tag
    """)

spark.sql(f"""
CREATE OR REPLACE TABLE {SBX}.fcst_members AS
WITH members AS ({" UNION ALL ".join(member_blocks)}),
normals AS ({normals_sql(["Temperature", "Wind", "Solar"], 0, 20)})
SELECT m.provider, m.model, m.reference_date, m.metric, m.area, m.day,
       DATEDIFF(m.day, DATE(m.reference_date)) AS lead_day,
       m.member, m.value, n.normal, m.value - n.normal AS anomaly,
       current_timestamp() AS snapshot_ts
FROM members m LEFT JOIN normals n ON n.metric = m.metric AND n.area = m.area AND n.day = m.day
""")
count("fcst_members")

# COMMAND ----------

# DBTITLE 1,4b. Gridded AIFS-ENS Z500 members (the EC-AI scenario field)
# ---------------------------------------------------------------------------
# The Forecast → Scenarios tab clusters the members of an ensemble on their
# weekly-mean 500 hPa geopotential height field — the spatial pattern that
# sets a week's weather — and reads temperature, wind and solar per scenario
# off the member IDs afterwards. This cell writes that field for the AI
# ensemble, ecmwf-aifs-ens, whose per-member Z500 the silver layer carries
# (cell 7c projects the same rows onto the weather regimes). The standard
# ecmwf-ens has no Z500 members in Databricks: the local pipeline fetches it
# from the Meteomatics API into fcst_member_spatial_ecens, in this very
# layout (pipeline/mm_z500_members.py). The app reads both through
# SCENARIO_SPATIAL_SOURCES in _config.py; the grid below MUST stay equal to
# SPATIAL_GRID_RES / SPATIAL_BBOX there and to Z500_GRID_RES / Z500_LAT /
# Z500_LON in the pipeline, or the two ensembles land on different points.
#
# `anomaly` is the departure from the ensemble mean (a constant per grid
# point and day, so it cannot change the clusters — it makes the scenario
# centroid maps readable). The 0.5° silver cells are averaged into 2° bins.
# ---------------------------------------------------------------------------
SPATIAL_MODEL = "ecmwf-aifs-ens"
SPATIAL_CURVE = "geopotential_height_500hpa_m_ecmwf_aifs_ens_p1d"
SPATIAL_METRIC = "Z500"
SPATIAL_T2M_CURVE = "t_mean_2m_24h_c_ecmwf_aifs_ens_p1d"     # the 2 m temperature members, for the scenario maps
BB_LAT = (35, 72)          # _config.SPATIAL_BBOX (Europe)
BB_LON = (-15, 35)
GRID_RES = 2.0             # _config.SPATIAL_GRID_RES — Z500 is smooth, 2° resolves every ridge and trough


def spatial_member_sql(src_table: str, model: str, curve: str, metric: str, bb_lat, bb_lon, res: float) -> str:
    """The gridded member field of the latest load of one curve, binned to `res`°."""
    snap_lat = f"ROUND(CAST(latitude AS DOUBLE) / {res}) * {res}"
    snap_lon = f"ROUND(CAST(longitude AS DOUBLE) / {res}) * {res}"
    return f"""
WITH latest AS (
  SELECT MAX(created_at) AS max_ca
  FROM {src_table}
  WHERE model = '{model}' AND curve_name = '{curve}'
    AND curve_member IS NOT NULL AND CAST(curve_member AS STRING) != ''
),
raw AS (
  SELECT CAST(curve_member AS STRING) AS member,
         DATE(delivery_start) AS day,
         {snap_lat} AS latitude,
         {snap_lon} AS longitude,
         AVG(value) AS value
  FROM {src_table}, latest
  WHERE model = '{model}' AND curve_name = '{curve}'
    AND created_at = latest.max_ca
    AND latitude BETWEEN {bb_lat[0]} AND {bb_lat[1]}
    AND longitude BETWEEN {bb_lon[0]} AND {bb_lon[1]}
    AND curve_member IS NOT NULL AND CAST(curve_member AS STRING) != ''
  GROUP BY CAST(curve_member AS STRING), DATE(delivery_start), {snap_lat}, {snap_lon}
),
ens_mean AS (
  SELECT day, latitude, longitude, AVG(value) AS ens_mean
  FROM raw GROUP BY day, latitude, longitude
)
SELECT 'Meteomatics' AS provider, '{model}' AS model,
       (SELECT max_ca FROM latest) AS reference_date,
       '{metric}' AS metric,
       r.member, r.day,
       DATEDIFF(r.day, DATE((SELECT max_ca FROM latest))) AS lead_day,
       r.latitude, r.longitude, r.value,
       e.ens_mean, r.value - e.ens_mean AS anomaly,
       current_timestamp() AS snapshot_ts
FROM raw r
JOIN ens_mean e ON e.day = r.day AND e.latitude = r.latitude AND e.longitude = r.longitude
"""


spark.sql(f"CREATE OR REPLACE TABLE {SBX}.fcst_member_spatial AS "
          + spatial_member_sql(f"{MM}.geopotential_height_forecast", SPATIAL_MODEL, SPATIAL_CURVE, SPATIAL_METRIC,
                               BB_LAT, BB_LON, GRID_RES))
# the same members' 2 m temperature (daily mean), on the same grid — the scenario maps
spark.sql(f"INSERT INTO {SBX}.fcst_member_spatial "
          + spatial_member_sql(f"{MM}.temperature_forecast", SPATIAL_MODEL, SPATIAL_T2M_CURVE, "T2M",
                               BB_LAT, BB_LON, GRID_RES))
count("fcst_member_spatial")
for _m in (SPATIAL_METRIC, "T2M"):
    _sp = spark.sql(f"""SELECT COUNT(DISTINCT member) AS members, COUNT(DISTINCT day) AS days,
                               COUNT(DISTINCT latitude, longitude) AS points, MAX(reference_date) AS run
                        FROM {SBX}.fcst_member_spatial WHERE metric = '{_m}'""").first()
    print(f"fcst_member_spatial: {SPATIAL_MODEL} {_m} — {_sp['members']} members × {_sp['days']} days × "
          f"{_sp['points']} grid points ({GRID_RES:g}°), load {_sp['run']}")

# COMMAND ----------

# DBTITLE 1,4c. Meteomatics per-member country means (curve_member in the silver table)
# The silver temperature_forecast table carries individual members in
# `curve_member` (the spatial cell above relies on it). Population-weighted
# country means of those members (CM fragments, cell 1a) feed the "Meteomatics
# EC-ENS / AIFS-ENS members" scenario sources. METEOMATICS_MEMBER_TABLE can still
# point at another member table, as long as it has latitude / longitude.
MEMBER_SRC = METEOMATICS_MEMBER_TABLE or f"{MM}.temperature_forecast"
cols = {f.name.lower() for f in spark.table(MEMBER_SRC).schema.fields}
member_col = next((c for c in ("curve_member", "member", "ens_member", "perturbation", "number") if c in cols), None)
run_col = "created_at" if "created_at" in cols else "reference_date"
if member_col is None:
    print(f"{MEMBER_SRC} has no member column — Meteomatics members not available; "
          "scenarios will cluster Volue EC-ENS members")
else:
    for label, (model, curve) in METEOMATICS_MODELS.items():
        curve_filter = f"AND t.curve_name = '{curve}'" if "curve_name" in cols else ""
        spark.sql(f"""
            INSERT INTO {SBX}.fcst_members
            WITH latest AS (SELECT MAX(t.{run_col}) AS rd FROM {MEMBER_SRC} t
                            WHERE t.model = '{model}' {curve_filter}
                              AND t.{member_col} IS NOT NULL AND CAST(t.{member_col} AS STRING) != ''),
            country AS (
              SELECT t.{run_col} AS reference_date, {CM['area']} AS area, CAST(t.delivery_start AS DATE) AS day,
                     CAST(t.{member_col} AS STRING) AS member, {CM['mean']} AS value
              FROM {MEMBER_SRC} t CROSS JOIN latest {CM['join']}
              WHERE t.model = '{model}' {curve_filter} AND t.{run_col} = latest.rd
                AND t.{member_col} IS NOT NULL AND CAST(t.{member_col} AS STRING) != ''
                AND {MM_BBOX}
              GROUP BY t.{run_col}, {CM['area']}, CAST(t.delivery_start AS DATE), t.{member_col}
            ),
            normals AS ({normals_sql(["Temperature"], 0, 20)})
            SELECT 'Meteomatics' AS provider, '{model}' AS model, c.reference_date, 'Temperature' AS metric,
                   c.area, c.day, DATEDIFF(c.day, DATE(c.reference_date)) AS lead_day,
                   c.member, c.value, n.normal, c.value - n.normal AS anomaly, current_timestamp() AS snapshot_ts
            FROM country c LEFT JOIN normals n ON n.area = c.area AND n.day = c.day
            WHERE c.area IS NOT NULL
            """)
    count("fcst_members")

# COMMAND ----------

# DBTITLE 1,5. Historical actuals + normals per metric/area/day — Volue, and Meteomatics for temperature
# Two sources, told apart by the `source` column:
#
#   'Volue'        wind, solar, precipitation energy — and temperature — as the
#                  daily CET mean of the actual ('AF') and normal ('N') curves per
#                  Volue area since 2013, exactly as before. The Volue temperature
#                  stays in the table because the Gas Demand section seeds its
#                  LDZ curves with it: those curves were fitted on Volue
#                  temperatures and the forecast leg is Volue, so the trailing
#                  actual must be the same series or the first forecast day gets
#                  a step. The Historical section does NOT show it.
#
#   'Meteomatics'  temperature only: the ERA5 climatology of the gold layer —
#                  the very rows the Anomaly Maps tab is drawn from (value,
#                  normal and anomaly per 0.5° grid point and day) — reduced to
#                  one value per country with the population weights of cell 1a,
#                  the way every Meteomatics forecast mean is. Value, normal and
#                  anomaly are each the weighted mean of the gold column, so the
#                  country anomaly in the history tab is the population-weighted
#                  mean of the map's anomaly field, not a different normal.
#                  Since HIST_MM_START_YEAR, i.e. as far back as the maps go.
#
# The two must not be averaged together in the app (different normals, different
# grids); _data.hist_source_filter picks one per metric.
#
# The silver copy of Volue starts late for many countries (wind / solar 2017 for AT BE DE FR NL, 2020 CH,
# 2021 CZ EE HU LT PL SK, 2023 ES PT), has no precipitation energy beyond DE FI FR PL and lacks
# Romania / Bulgaria / Greece for wind and solar. pipeline/volue_hist_extra.py reads those from wapi
# (from 2013) into {SBX}.hist_extra_daily, raw Volue units, the same daily CET average and the same
# 'AF' / 'N' data types. For every (metric, area) series it holds, the API rows REPLACE silver's
# altogether rather than filling its gaps: silver is a copy taken at load time and the actuals are
# revised afterwards (Austria's June-2025 solar: 1.2 GW in silver, 2.0 GW in Volue today), so silver
# days next to API days would put a step in the series where they meet. Series the API table does not
# hold (and every series while the table is missing) stay on silver.
HIST_AREAS = AREAS + ["BG", "GR"]                # the forecast tabs have no rows for these two, the history has
HIST_AREA_SQL = ",".join(f"'{a}'" for a in HIST_AREAS)
HIST_EXTRA = f"{SBX}.hist_extra_daily"
try:
    spark.table(HIST_EXTRA).limit(1).collect()
    HAS_HIST_EXTRA = True
except Exception as _e:
    HAS_HIST_EXTRA = False
    print(f"{HIST_EXTRA} not readable ({str(_e)[:80]}) — hist_daily gets the silver history only; "
          "run pipeline/run_daily.py --only hist-extra for the full Volue history")
hist_blocks = []
for name, (cat, fcst_tbl, hist_tbl, scale) in METRICS.items():
    hist_blocks.append(f"""
    SELECT '{name}' AS metric, area, {CET_DAY} AS day, data_type, AVG(value) * {scale} AS value
    FROM {VOLUE}.{hist_tbl}
    WHERE array_contains(categories, '{cat}') AND data_type IN ('AF', 'N')
      AND area IN ({HIST_AREA_SQL})
      AND delivery_start >= '2013-01-01' AND delivery_start < current_date()
    GROUP BY area, {CET_DAY}, data_type
    """)
_hist_scale = "CASE e.metric " + " ".join(f"WHEN '{n}' THEN {m[3]}" for n, m in METRICS.items()) + " END"
hist_extra_cte = f""",
extra_raw AS (
  SELECT e.metric, e.area, e.day, e.data_type, e.value * {_hist_scale} AS value
  FROM {HIST_EXTRA} e
  WHERE e.area IN ({HIST_AREA_SQL}) AND e.day >= DATE'2013-01-01' AND e.day < current_date()
),
raw AS (
  SELECT s.* FROM raw_silver s
  LEFT ANTI JOIN (SELECT DISTINCT metric, area FROM extra_raw) x ON x.metric = s.metric AND x.area = s.area
  UNION ALL
  SELECT * FROM extra_raw
)""" if HAS_HIST_EXTRA else \
    ",\nraw AS (SELECT * FROM raw_silver)"

# The Meteomatics block. CM (cell 1a) is the same population-weighted reduction
# the forecast means use; with the weights missing it degrades to the bounding-
# box CASE like everything else, and says so. A cell contributes only when both
# value and normal are present, so numerator and denominator cover the same
# people; the gold anomaly is taken as stored, falling back to value - normal.
_w = CM["weight"]
mm_hist_sql = f"""
    SELECT 'Meteomatics' AS source, 'Temperature' AS metric, {CM['area']} AS area,
           CAST(t.delivery_start AS DATE) AS day,
           SUM(t.value * {_w}) / SUM({_w})                                   AS actual,
           SUM(t.normal * {_w}) / SUM({_w})                                  AS normal,
           SUM(COALESCE(t.anomaly, t.value - t.normal) * {_w}) / SUM({_w})   AS anomaly,
           FALSE                                                             AS normal_fallback
    FROM {GOLD}.{HIST_MM_TABLE} t {CM['join']}
    WHERE t.curve_name = '{HIST_MM_CURVE}' AND {GOLD_BBOX}
      AND t.delivery_start >= '{HIST_MM_START_YEAR}-01-01' AND t.delivery_start < current_date()
      AND t.value IS NOT NULL AND t.normal IS NOT NULL
    GROUP BY {CM['area']}, CAST(t.delivery_start AS DATE)
"""

# Without gold access the Volue half is still built, so the rest of the app is
# not held hostage by a grant — but the Historical section then has no
# Meteomatics temperature and says so (hist_source_filter finds no such rows).
try:
    spark.table(f"{GOLD}.{HIST_MM_TABLE}").limit(1).count()
    GOLD_OK = True
except Exception as _e:
    GOLD_OK = False
    print(f"!! {GOLD}.{HIST_MM_TABLE} not readable ({str(_e)[:160]}) — hist_daily gets Volue rows only; "
          "run the notebook as a user with dna_prod_gold access for the Meteomatics temperature history")

mm_union = f"UNION ALL SELECT source, metric, area, day, actual, normal, anomaly, normal_fallback FROM meteomatics" if GOLD_OK else ""
mm_cte = f", meteomatics AS (SELECT * FROM ({mm_hist_sql}) WHERE area IS NOT NULL)" if GOLD_OK else ""

spark.sql(f"""
CREATE OR REPLACE TABLE {SBX}.hist_daily AS
WITH raw_silver AS ({" UNION ALL ".join(hist_blocks)}){hist_extra_cte},
pivoted AS (
  SELECT metric, area, day,
         MAX(CASE WHEN data_type = 'AF' THEN value END) AS actual,
         MAX(CASE WHEN data_type = 'N'  THEN value END) AS normal_dated
  FROM raw GROUP BY metric, area, day
),
-- day-of-year normal from whatever years the N curve covers, as a fallback
-- for older dates where the dated normal is absent
doy_normal AS (
  SELECT metric, area, DAYOFYEAR(day) AS doy, AVG(normal_dated) AS normal_doy
  FROM pivoted WHERE normal_dated IS NOT NULL GROUP BY metric, area, DAYOFYEAR(day)
),
volue AS (
  -- normal_fallback: no dated normal for the day, the day-of-year mean of the years that have one stands in.
  -- Volue's wind / solar normals for most countries only begin in 2020 (and are the fleet of those years), so
  -- before that the "anomaly" is partly the fleet's growth — the app says so where this is set.
  SELECT 'Volue' AS source, p.metric, p.area, p.day, p.actual,
         COALESCE(p.normal_dated, d.normal_doy) AS normal,
         p.actual - COALESCE(p.normal_dated, d.normal_doy) AS anomaly,
         p.normal_dated IS NULL AS normal_fallback
  FROM pivoted p LEFT JOIN doy_normal d ON d.metric = p.metric AND d.area = p.area AND d.doy = DAYOFYEAR(p.day)
  WHERE p.actual IS NOT NULL
){mm_cte},
all_rows AS (
  SELECT source, metric, area, day, actual, normal, anomaly, normal_fallback FROM volue
  {mm_union}
)
SELECT source, metric, area, day, YEAR(day) AS year, MONTH(day) AS month,
       WEEKOFYEAR(day) AS iso_week, DATE_TRUNC('week', day) AS week_start,
       actual, normal, anomaly,
       CASE WHEN normal IS NOT NULL AND normal != 0 THEN (actual / normal - 1) * 100 END AS anomaly_pct,
       normal_fallback, current_timestamp() AS snapshot_ts
FROM all_rows
""")
count("hist_daily")
for _r in spark.sql(f"""
    SELECT source, metric, COUNT(DISTINCT area) AS areas, MIN(day) AS first_day, MAX(day) AS last_day, COUNT(*) AS n
    FROM {SBX}.hist_daily GROUP BY source, metric ORDER BY source, metric
""").collect():
    print(f"  {_r['source']:<12s} {_r['metric']:<22s} {_r['areas']:>3d} areas  {_r['first_day']} -> {_r['last_day']}  {_r['n']:>9,d} rows")
if GOLD_OK:
    # Did the gold grid meet the weights? Same check as cell 1a, on the gold table:
    # a share well under 100 % means the climatology is not on the 0.5° points.
    _cov = spark.sql(f"""
        WITH g AS (
          SELECT DISTINCT {snap('t.latitude')} AS latitude, {snap('t.longitude')} AS longitude
          FROM {GOLD}.{HIST_MM_TABLE} t
          WHERE t.curve_name = '{HIST_MM_CURVE}' AND {GOLD_BBOX}
            AND t.delivery_start >= current_date() - INTERVAL 10 DAYS
        )
        SELECT SUM(w.population) AS pop,
               SUM(CASE WHEN g.latitude IS NOT NULL THEN w.population ELSE 0 END) AS pop_matched
        FROM {SBX}.pop_weights w LEFT JOIN g ON g.latitude = w.latitude AND g.longitude = w.longitude
    """).first() if POP_WEIGHTED else None
    if _cov is not None and _cov["pop"]:
        _share = (_cov["pop_matched"] or 0) / _cov["pop"]
        print(f"  pop_weights coverage by the gold ERA5 grid: {_share:.1%} of the population sits on a climatology point")
        if _share < 0.95:
            print("  !! the gold grid does not line up with the 0.5° weights — the Meteomatics temperature history "
                  "is weighted on a subset of the population; check latitude/longitude in the gold table")

# COMMAND ----------

# DBTITLE 1,5b. Meteologica ERA5 reanalysis — wind and solar generation per country/day, one vintage
# dna_prod_silver.meteologica.reanalysis holds Meteologica's ERA5-driven hourly wind and
# PV generation per country since 1979 — what TODAY's fleet would have produced in the
# weather of each past hour. Two traps in the table:
#
#   * It is re-delivered about monthly, and every delivery (update_id) carries the whole
#     1979 → delivery history again, rescaled to the fleet installed at that delivery
#     (Italy wind, 15 Jan 2020 12:00: 531 MW in the Aug-2025 vintage, 403 MW in the
#     Sep-2026 one, because capacity went 12.6 → 13.4 GW). Averaging across updates
#     would blur the vintages; summing them would multiply the series by 11–16. So each
#     content_id is read from its LATEST update_id only: one fleet, constant over all
#     the years, so the series is weather and nothing else (no capacity growth in it).
#   * The values are strings in `forecast` (`observation` is a sparse real measurement
#     and is not used — it would put metered, fleet-growing values next to a fixed-fleet
#     series).
#
# One row per country, technology and CET day (the same CET_DAY as hist_daily's Volue
# rows, so the two compare day for day), the mean MW over the day's hours; a day needs
# at least 23 of its 24 hours (the spring-forward day has 23) or it is dropped.
# `capacity_mw` is the fleet the vintage is scaled to, so the app can show a capacity
# factor. The app turns this into monthly anomalies against a 1991-2020 climatology.
REANALYSIS_TABLE = "dna_prod_silver.meteologica.reanalysis"
REANALYSIS_COUNTRIES = {
    "Germany": "DE", "France": "FR", "Italy": "IT", "Spain": "ES", "UK": "UK", "Netherlands": "NL",
    "Belgium": "BE", "Poland": "PL", "Norway": "NO", "Sweden": "SE", "Finland": "FI", "Denmark": "DK",
    "Portugal": "PT", "Austria": "AT", "Switzerland": "CH",
}
REANALYSIS_TECH = {"wind": "Wind", "photovoltaic": "Solar"}
_rean_country_case = "CASE " + " ".join(f"WHEN country = '{n}' THEN '{c}'" for n, c in REANALYSIS_COUNTRIES.items()) + " END"
_rean_tech_case = "CASE " + " ".join(f"WHEN tech = '{t}' THEN '{m}'" for t, m in REANALYSIS_TECH.items()) + " END"

reanalysis_sql = f"""
WITH latest AS (
  SELECT content_id, MAX(update_id) AS update_id FROM {REANALYSIS_TABLE} GROUP BY content_id
),
parsed AS (
  SELECT r.content_id, r.update_id, r.delivery_start,
         regexp_extract(r.content_name, '^(.+) (wind|photovoltaic) power generation reanalysis', 1) AS country,
         regexp_extract(r.content_name, '^(.+) (wind|photovoltaic) power generation reanalysis', 2) AS tech,
         CAST(r.forecast AS DOUBLE) AS mw,
         CAST(regexp_extract(r.installed_capacity, '^([0-9.]+)', 1) AS DOUBLE) AS capacity_mw
  FROM {REANALYSIS_TABLE} r JOIN latest l ON l.content_id = r.content_id AND l.update_id = r.update_id
  WHERE r.forecast IS NOT NULL
),
named AS (
  SELECT content_id, update_id, delivery_start, mw, capacity_mw,
         {_rean_country_case} AS area, {_rean_tech_case} AS metric
  FROM parsed
)
SELECT metric, area, {CET_DAY} AS day, YEAR({CET_DAY}) AS year, MONTH({CET_DAY}) AS month,
       AVG(mw) AS value_mw, MAX(capacity_mw) AS capacity_mw, COUNT(*) AS n_hours,
       MAX(update_id) AS update_id, current_timestamp() AS snapshot_ts
FROM named
WHERE area IS NOT NULL AND metric IS NOT NULL
GROUP BY metric, area, {CET_DAY}
HAVING COUNT(*) >= 23
"""
try:
    spark.sql(f"CREATE OR REPLACE TABLE {SBX}.reanalysis_daily AS {reanalysis_sql}")
    count("reanalysis_daily")
    for _r in spark.sql(f"""
        SELECT metric, COUNT(DISTINCT area) AS areas, MIN(day) AS first_day, MAX(day) AS last_day,
               MAX(update_id) AS vintage, COUNT(*) AS n
        FROM {SBX}.reanalysis_daily GROUP BY metric ORDER BY metric
    """).collect():
        print(f"  {_r['metric']:<6s} {_r['areas']:>3d} areas  {_r['first_day']} -> {_r['last_day']}  "
              f"vintage {_r['vintage']}  {_r['n']:>8,d} rows")

    # The reanalysis has no normal of its own (the table is values only), so one is made here:
    # the mean of each calendar day over REANALYSIS_NORMAL_YEARS, smoothed with a centred
    # 15-day window (a single day-of-year mean over 30 years is noisy; the window is cut
    # short in the first and last week of the year). Rows go into hist_daily as source
    # 'Reanalysis' — same layout, display unit GWh/h like Volue's — so the Historical →
    # History tab offers it next to Volue for wind and solar. Cell 5 recreates hist_daily
    # on every run, and the DELETE keeps a lone re-run of this cell from duplicating rows.
    REANALYSIS_NORMAL_YEARS = (1991, 2020)
    reanalysis_hist_sql = f"""
    WITH base AS (
      SELECT metric, area, day, value_mw * 0.001 AS actual FROM {SBX}.reanalysis_daily
    ),
    clim AS (
      SELECT metric, area, DAYOFYEAR(day) AS doy, AVG(actual) AS m FROM base
      WHERE YEAR(day) BETWEEN {REANALYSIS_NORMAL_YEARS[0]} AND {REANALYSIS_NORMAL_YEARS[1]}
      GROUP BY metric, area, DAYOFYEAR(day)
    ),
    smooth AS (
      SELECT metric, area, doy,
             AVG(m) OVER (PARTITION BY metric, area ORDER BY doy ROWS BETWEEN 7 PRECEDING AND 7 FOLLOWING) AS normal
      FROM clim
    )
    SELECT 'Reanalysis' AS source, b.metric, b.area, b.day, YEAR(b.day) AS year, MONTH(b.day) AS month,
           WEEKOFYEAR(b.day) AS iso_week, DATE_TRUNC('week', b.day) AS week_start,
           b.actual, s.normal, b.actual - s.normal AS anomaly,
           CASE WHEN s.normal != 0 THEN (b.actual / s.normal - 1) * 100 END AS anomaly_pct,
           FALSE AS normal_fallback, current_timestamp() AS snapshot_ts
    FROM base b JOIN smooth s ON s.metric = b.metric AND s.area = b.area AND s.doy = DAYOFYEAR(b.day)
    """
    spark.sql(f"DELETE FROM {SBX}.hist_daily WHERE source = 'Reanalysis'")
    spark.sql(f"INSERT INTO {SBX}.hist_daily {reanalysis_hist_sql}")
    print(f"hist_daily: + Reanalysis rows (normal {REANALYSIS_NORMAL_YEARS[0]}-{REANALYSIS_NORMAL_YEARS[1]}, "
          f"15-day smoothed day-of-year mean)")
except Exception as _e:   # no access to the silver table must not stop the rest of the refresh
    print(f"!! {REANALYSIS_TABLE} not readable ({str(_e)[:200]}) — reanalysis_daily left as-is; "
          "the Teleconnections tab then offers the Volue (2013+) and Meteomatics sources only")

# COMMAND ----------

# DBTITLE 1,6. Hydro components — actual (SA) and normal (N): the whole silver history + the share for the Eastern areas
# The silver hydro_reservoir table carries only the Western / Nordic areas (and
# their bidding-zone sub-areas). The Volue share's reservoir_hydro view adds SEE
# and the Eastern European countries with the same curve families
# (`res <area> hydro <wtr|sgw|bal> gwh cet h sa` and `… h n`), but only since
# 2026-05-19 and with the normal published to date only — so those areas have an
# anomaly vs normal and no percentile until a year has completed. Every area is
# taken from the silver table when it is there, from the share otherwise.
hydro_area_sql = ",".join(f"'{a}'" for a in HYDRO_AREAS)
comp_blocks = []
for comp in HYDRO_COMPONENTS:
    comp_blocks.append(f"""
    SELECT UPPER(area) AS area, '{comp}' AS component, {CET_DAY} AS day, data_type, AVG(value) AS value
    FROM {VOLUE}.hydro_reservoir
    WHERE UPPER(area) IN ({hydro_area_sql}) AND data_type IN ('SA', 'N')
      AND array_contains(categories, 'RES') AND array_contains(categories, 'HYDRO')
      AND array_contains(categories, '{comp}')
      -- no start cut: every day Volue has (NO/SE/FI from 2012, CH/AT/FR/DE from 2017) — the
      -- app puts the reservoir levels on the official scale and history (hydro_official_weekly)
    GROUP BY area, {CET_DAY}, data_type
    """)

_silver_areas = {r[0] for r in spark.sql(f"SELECT DISTINCT UPPER(area) FROM {VOLUE}.hydro_reservoir "
                                         f"WHERE UPPER(area) IN ({hydro_area_sql})").collect()}
HYDRO_SHARE_AREAS = [a for a in HYDRO_AREAS if a not in _silver_areas]
print(f"hydro areas from the silver table: {sorted(_silver_areas)}; from the share: {HYDRO_SHARE_AREAS}")
share_blocks = []
for comp in HYDRO_COMPONENTS:
    names = ",".join(f"'res {a.lower()} hydro {comp.lower()} gwh cet h {k}'" for a in HYDRO_SHARE_AREAS for k in ("sa", "n"))
    share_blocks.append(f"""
    SELECT UPPER(split(curve_name, ' ')[1]) AS area, '{comp}' AS component, {CET_DAY} AS day,
           CASE WHEN curve_name LIKE '% sa' THEN 'SA' ELSE 'N' END AS data_type, AVG(value) AS value
    FROM {VOLUE_DS}.reservoir_hydro
    WHERE curve_name IN ({names})
    GROUP BY split(curve_name, ' ')[1], {CET_DAY}, CASE WHEN curve_name LIKE '% sa' THEN 'SA' ELSE 'N' END
    """)

try:
    spark.sql(f"""
    CREATE OR REPLACE TABLE {SBX}.hydro_daily AS
    SELECT area, component, day, data_type, value, current_timestamp() AS snapshot_ts
    FROM ({" UNION ALL ".join(comp_blocks + (share_blocks if HYDRO_SHARE_AREAS else []))})
    """)
except Exception as _e:
    print(f"!! hydro share query failed, falling back to silver-only: {str(_e)[:200]}")
    spark.sql(f"""
    CREATE OR REPLACE TABLE {SBX}.hydro_daily AS
    SELECT area, component, day, data_type, value, current_timestamp() AS snapshot_ts
    FROM ({" UNION ALL ".join(comp_blocks)})
    """)
count("hydro_daily")
for _r in spark.sql(f"SELECT area, MIN(day) first_day, MAX(day) last_day, COUNT(DISTINCT component) comps "
                    f"FROM {SBX}.hydro_daily WHERE data_type = 'SA' GROUP BY area ORDER BY area").collect():
    print(f"  {_r['area']:5s} {_r['first_day']} -> {_r['last_day']}  {_r['comps']} components")

# COMMAND ----------

# DBTITLE 1,6b. River temperatures from the Volue share — `riv` curves, daily means
# The deltashare's temperature_hydro view carries 27 river-temperature stations
# (`tt <area> <river>-<site> riv °c cet min15 …`: BE, CH, DE, FR, NL, SK) with a
# synthetic actual (`sa`), an actual (`af`) and the EC 00z / 12z deterministic
# runs (`ec00` / `ec12`, 15 days; the ensemble versions stopped in June 2026).
# History starts 2026-05-19 and there is no normal curve, so these stations show
# a level and a forecast but no anomaly — the Energy Quantified stations (loaded
# by Power_dashboard/pipeline into river_temp_eq) carry the normals.
#
# Written in the SAME layout as river_temp_eq so the app reads both sources
# through one code path (_config.HYDRO_RIVER_SOURCES):
#   river_temp_volue      curve_name, station_key, station, area, data_type
#                         ('actual' | 'forecast'), day, value, issued, tag, unit, loaded_at
#   river_stations_volue  station_key, station, area, river, site, latitude, longitude, data_types
# Coordinates are not in the share; the dict below places the stations by the
# gauge's town (approximate — a station without an entry is listed in the deep
# dive but not drawn on the map).
VOLUE_DS = "dna_prod_silver.volue_deltashare"
RIVER_VOLUE_COORDS = {
    "aare-beznau": (47.552, 8.228), "aare-mühleberg": (46.969, 7.269), "meuse-eijsden": (50.780, 5.698),
    "danube-donauworth": (48.711, 10.802), "danube-ingolstadt": (48.760, 11.425), "danube-passau": (48.574, 13.462),
    "ems-rheda": (51.846, 8.301), "isar-landshut-birket": (48.546, 12.155), "isar-munich": (48.137, 11.575),
    "lippe-wesel": (51.652, 6.645), "main-kahl": (50.067, 9.005), "main-schweinfurt": (50.044, 10.233),
    "neckar-lauffen": (49.072, 9.160), "rhine-bad-honnef": (50.645, 7.227), "rhine-flehe": (51.187, 6.776),
    "rhine-karlsruhe": (49.011, 8.298), "rhine-kobelnz": (50.357, 7.598), "weser-porta": (52.249, 8.922),
    "rhine-rheinfelden": (47.554, 7.794), "rhone-lyon": (45.757, 4.832), "rhine-bimmen": (51.857, 6.078),
    "danube-bratislava": (48.139, 17.107), "danube-sturovo": (47.797, 18.718), "hron-brehy": (48.405, 18.654),
    "laborec-izkovce": (48.47, 21.94), "nitra-chalmova": (48.70, 18.40),
    # "erft-brata": gauge not placed
}
try:
    import pandas as _pd
    _st = spark.sql(f"""
        SELECT DISTINCT split(curve_name, ' ')[1] AS area_lc, split(curve_name, ' ')[2] AS station_lc
        FROM {VOLUE_DS}.temperature_hydro WHERE LOWER(curve_name) LIKE '% riv %'
    """).toPandas()
    if _st.empty:
        raise RuntimeError("no ' riv ' curves in temperature_hydro")
    _rows = []
    for a, s_ in zip(_st["area_lc"], _st["station_lc"]):
        name = "-".join(p.capitalize() for p in s_.split("-"))
        lat, lon = RIVER_VOLUE_COORDS.get(s_, (None, None))
        river, _, site = name.partition("-")
        _rows.append({"station_key": f"volue-{a}-{s_}", "station_lc": s_, "station": name, "area": a.upper(),
                      "river": river, "site": site, "latitude": lat, "longitude": lon,
                      "data_types": "actual,forecast", "loaded_at": datetime.utcnow()})
    spark.createDataFrame(_pd.DataFrame(_rows)).write.mode("overwrite").option("overwriteSchema", "true") \
        .saveAsTable(f"{SBX}.river_stations_volue")
    _placed = sum(1 for r in _rows if r["latitude"] is not None)
    print(f"river_stations_volue: {len(_rows)} stations, {_placed} with coordinates")

    spark.sql(f"""
    CREATE OR REPLACE TABLE {SBX}.river_temp_volue AS
    WITH src AS (
      SELECT curve_name, split(curve_name, ' ')[1] AS area_lc, split(curve_name, ' ')[2] AS station_lc,
             issue_date, delivery_start, value
      FROM {VOLUE_DS}.temperature_hydro
      WHERE LOWER(curve_name) LIKE '% riv %'
    ),
    actual AS (
      SELECT curve_name, area_lc, station_lc, 'actual' AS data_type, {CET_DAY} AS day, AVG(value) AS value,
             CAST(NULL AS TIMESTAMP) AS issued, '' AS tag
      FROM src WHERE curve_name LIKE '% sa'
      GROUP BY curve_name, area_lc, station_lc, {CET_DAY}
    ),
    fc_latest AS (
      SELECT curve_name, MAX(issue_date) AS issue_date FROM src
      WHERE curve_name LIKE '% ec00 %' OR curve_name LIKE '% ec12 %' GROUP BY curve_name
    ),
    forecast AS (
      -- issue_date is Volue's issue DAY (midnight CET stored in UTC, the same for 00z and 12z);
      -- `issued` is that day at the cycle hour, as _data.volue_init_time labels runs
      SELECT s.curve_name, s.area_lc, s.station_lc, 'forecast' AS data_type, {CET_DAY.replace('delivery_start', 's.delivery_start')} AS day,
             AVG(s.value) AS value,
             CAST(DATE(from_utc_timestamp(s.issue_date, 'CET')) AS TIMESTAMP)
               + (CASE WHEN s.curve_name LIKE '% ec12 %' THEN INTERVAL 12 HOURS ELSE INTERVAL 0 HOURS END) AS issued,
             CASE WHEN s.curve_name LIKE '% ec00 %' THEN 'ec00' ELSE 'ec12' END AS tag
      FROM src s JOIN fc_latest f ON f.curve_name = s.curve_name AND f.issue_date = s.issue_date
      GROUP BY s.curve_name, s.area_lc, s.station_lc, {CET_DAY.replace('delivery_start', 's.delivery_start')}, s.issue_date,
               CASE WHEN s.curve_name LIKE '% ec00 %' THEN 'ec00' ELSE 'ec12' END
    ),
    all_rows AS (SELECT * FROM actual UNION ALL SELECT * FROM forecast)
    SELECT r.curve_name, st.station_key, st.station, st.area, r.data_type, r.day, r.value, r.issued, r.tag,
           '°C' AS unit, current_timestamp() AS loaded_at
    FROM all_rows r JOIN {SBX}.river_stations_volue st ON st.station_lc = r.station_lc
    """)
    count("river_temp_volue")
except Exception as _e:
    print(f"!! river_temp_volue skipped: {str(_e)[:200]}")

# COMMAND ----------

# DBTITLE 1,7. Morning Call — daily values per run for the report's exact Volue curves
# Port of Morning_Report/import_00z_add_solar_np_tot.py. The wapi script asks
# for `tt fr con ec00ens °c cet min15 f` etc.; here the same curve names are
# matched on LOWER(curve_name) so the `area` column convention is irrelevant.
# Daily CET mean (tt/wnd/spv) or daily sum (rre) of the 'Avg' tag, for every
# run of the last MORNING_RUN_HISTORY_DAYS days of each model pattern, plus the
# normal curve on the same days. The app picks today's 00z and the previous
# 00z (Friday's on a Monday) and forms the weekly windows.
MORNING_REGIONS = ["fr", "de", "uk", "it", "hu", "np", "ib", "see", "cwe", "it-nord"]
MORNING_PATTERNS = ["ec00ens", "ec12ens", "gfs00ens", "ecmonthly"]
MORNING_FAMILIES = {
    # family: (table, forecast curve template, normal table, normal curve template, daily agg)
    "tt":  ("temperature_consumption_forecast", "tt {r} con {run} °c cet min15 f",
            "temperature_consumption",          "tt {r} con °c cet min15 n",           "AVG"),
    "wnd": ("production_forecast",              "pro {r} wnd {run} mwh/h cet min15 f",
            "production",                       "pro {r} wnd mwh/h cet min15 n",       "AVG"),
    "spv": ("production_forecast",              "pro {r} spv {run} mwh/h cet min15 f",
            "production",                       "pro {r} spv mwh/h cet min15 n",       "AVG"),
    "rre": ("precipitation_forecast",           "rre {r} {run} gwh cet min15 f",
            "precipitation",                    "rre {r} gwh cet min15 n",             "SUM"),
}
MORNING_RUN_HISTORY_DAYS = 8

fcst_blocks, norm_blocks = [], []
for fam, (ftbl, ftpl, ntbl, ntpl, agg) in MORNING_FAMILIES.items():
    fcst_names = ",".join(f"'{ftpl.format(r=r, run=p).lower()}'" for r in MORNING_REGIONS for p in MORNING_PATTERNS)
    norm_names = ",".join(f"'{ntpl.format(r=r).lower()}'" for r in MORNING_REGIONS)
    fcst_blocks.append(f"""
    SELECT '{fam}' AS family, LOWER(curve_name) AS curve_name, reference_date,
           {CET_DAY} AS day, {agg}(value) AS value, COUNT(*) AS n_points
    FROM {VOLUE}.{ftbl}
    WHERE LOWER(curve_name) IN ({fcst_names}) AND data_type = 'F' AND tag = 'Avg'
      AND reference_date >= current_timestamp() - INTERVAL {MORNING_RUN_HISTORY_DAYS} DAYS
      AND delivery_start >= current_date() - INTERVAL {MORNING_RUN_HISTORY_DAYS + 1} DAYS
    GROUP BY LOWER(curve_name), reference_date, {CET_DAY}
    """)
    norm_blocks.append(f"""
    SELECT '{fam}' AS family, LOWER(curve_name) AS curve_name, {CET_DAY} AS day, {agg}(value) AS normal
    FROM {VOLUE}.{ntbl}
    WHERE LOWER(curve_name) IN ({norm_names}) AND data_type = 'N'
      AND delivery_start BETWEEN current_date() - INTERVAL {MORNING_RUN_HISTORY_DAYS + 1} DAYS
                             AND current_date() + INTERVAL 50 DAYS
    GROUP BY LOWER(curve_name), {CET_DAY}
    """)

# region / pattern are parsed back out of the curve name so the app can pivot on them
region_case = "CASE " + " ".join(
    f"WHEN f.curve_name LIKE '% {r} %' OR f.curve_name LIKE 'rre {r} %' THEN '{r}'"
    for r in sorted(MORNING_REGIONS, key=len, reverse=True)) + " END"
pattern_case = "CASE " + " ".join(f"WHEN f.curve_name LIKE '%{p}%' THEN '{p}'" for p in MORNING_PATTERNS) + " END"
norm_region_case = "CASE " + " ".join(
    f"WHEN n.curve_name LIKE '% {r} %' OR n.curve_name LIKE 'rre {r} %' THEN '{r}'"
    for r in sorted(MORNING_REGIONS, key=len, reverse=True)) + " END"

spark.sql(f"""
CREATE OR REPLACE TABLE {SBX}.morning_daily AS
WITH f AS ({" UNION ALL ".join(fcst_blocks)}),
n AS ({" UNION ALL ".join(norm_blocks)}),
f2 AS (
  SELECT f.family, f.curve_name, {region_case} AS region, {pattern_case} AS pattern,
         f.reference_date, f.day, f.value, f.n_points
  FROM f
),
n2 AS (SELECT n.family, {norm_region_case} AS region, n.day, n.normal FROM n)
SELECT 'Volue' AS provider, f2.family, f2.region, f2.pattern, f2.curve_name, f2.reference_date,
       f2.day, f2.value, f2.n_points, n2.normal, current_timestamp() AS snapshot_ts
FROM f2 LEFT JOIN n2 ON n2.family = f2.family AND n2.region = f2.region AND n2.day = f2.day
WHERE f2.region IS NOT NULL AND f2.pattern IS NOT NULL
""")
count("morning_daily")

# Meteomatics EC-ENS / AIFS-ENS temperature on the report's regions, for the model
# comparison. A region is a group of countries and its value is the population-
# weighted mean over ALL the group's cells (CM fragments, cell 1a) — the Nordics
# are NO+SE+FI+DK weighted by where people live, not an average of four country
# means. Hungary belongs to both 'hu' and 'see', which is why the mapping is a
# join and not a CASE (a CASE stops at the first match and left SEE without HU).
MM_REGION_GROUPS = {"fr": ["FR"], "de": ["DE"], "uk": ["UK"], "it": ["IT"], "hu": ["HU"],
                    "np": ["NO", "SE", "FI", "DK"], "ib": ["ES", "PT"], "see": ["SI", "HR", "SK", "HU"],
                    "be": ["BE"], "nl": ["NL"]}          # be / nl: the Gas Demand section's LDZ countries
# The app's "AI models" source reads these rows (provider 'Meteomatics'): the AIFS-ENS
# AI model is the reference, the physics ensembles on the same method sit next to it.
MORNING_MM_MODELS = {**METEOMATICS_MODELS,
                     "Meteomatics GFS-ENS": ("ncep-gfs-ens", "t_mean_2m_24h_c_ncep_gfs_ens_p1d")}
mm_region_values = ", ".join(f"('{r}', '{c}')" for r, cs in MM_REGION_GROUPS.items() for c in cs)
mm_blocks = []
for label, (model, curve) in MORNING_MM_MODELS.items():
    mm_blocks.append(f"""
    SELECT 'tt' AS family, r.region, '{model}' AS pattern, c.reference_date, c.day,
           SUM(c.value * c.weight) / SUM(c.weight) AS value
    FROM (SELECT t.created_at AS reference_date, CAST(t.delivery_start AS DATE) AS day, t.value,
                 {CM['area']} AS area, {CM['weight']} AS weight
          FROM {MM}.temperature_forecast t {CM['join']}
          WHERE t.model = '{model}' AND t.curve_name = '{curve}'
            AND t.created_at >= current_timestamp() - INTERVAL {MORNING_RUN_HISTORY_DAYS} DAYS
            AND {MM_BBOX}) c
    JOIN regions r ON r.area = c.area
    GROUP BY r.region, c.reference_date, c.day
    """)
spark.sql(f"""
INSERT INTO {SBX}.morning_daily
WITH regions AS (SELECT * FROM VALUES {mm_region_values} AS r(region, area)),
mm AS ({" UNION ALL ".join(mm_blocks)}),
n AS (
  SELECT {CET_DAY} AS day, LOWER(curve_name) AS curve_name, AVG(value) AS normal
  FROM {VOLUE}.temperature_consumption
  WHERE LOWER(curve_name) IN ({",".join(f"'tt {r} con °c cet min15 n'" for r in MM_REGION_GROUPS)}) AND data_type = 'N'
    AND delivery_start BETWEEN current_date() - INTERVAL 2 DAYS AND current_date() + INTERVAL 20 DAYS
  GROUP BY {CET_DAY}, LOWER(curve_name)
),
n2 AS (SELECT day, normal, {"CASE " + " ".join(f"WHEN curve_name = 'tt {r} con °c cet min15 n' THEN '{r}'" for r in MM_REGION_GROUPS) + " END"} AS region FROM n)
SELECT 'Meteomatics', mm.family, mm.region, mm.pattern, mm.pattern AS curve_name, mm.reference_date, mm.day, mm.value,
       96 AS n_points, n2.normal, current_timestamp()
FROM mm LEFT JOIN n2 ON n2.region = mm.region AND n2.day = mm.day
WHERE mm.region IS NOT NULL
""")
count("morning_daily")

# The same models' 100 m wind speed on the report's wind regions (family 'ws', m/s), weighted by
# installed wind capacity (wind_weights, cell 1a): the wind where the turbines stand — a region's
# value is SUM(value × MW) / SUM(MW) over ALL the cells of its countries, offshore included. Not a
# production figure. SEE is every south-eastern country with wind farms in the weights. Mirrored by
# pipeline/google_weathernext.py (WIND_REGION_GROUPS) for the WeatherNext rows — keep them in sync.
#   - No normal: Databricks has no 100 m wind-speed climatology (gold carries 200 / 10 hPa only).
#   - What a row is: the silver 'p1d' wind rows hold ONE instantaneous value a day, at the load's
#     time of day (≈ 07:18 UTC for the morning load, ≈ 19:18 for the evening one) — checked
#     2026-11-23 against WeatherNext's 3-hourly fields: they match its wind at that hour (0.3–0.4 m/s)
#     twice as well as any 24 h mean (0.6–0.7 m/s). So a run compares with the same cycle's earlier
#     run, and a 00z row is the morning wind while a 12z row is the evening wind.
MM_WIND_GROUPS = {"de": ["DE"], "uk": ["UK"], "fr": ["FR"], "it": ["IT"],
                  "np": ["NO", "SE", "FI", "DK"], "ib": ["ES", "PT"],
                  "see": ["HU", "HR", "RO", "BG", "GR", "RS", "BA", "MK", "ME", "AL", "XK"]}
MORNING_MM_WIND = {"ecmwf-aifs-ens": "wind_speed_100m_ms_ecmwf_aifs_ens_p1d",
                   "ecmwf-ens": "wind_speed_100m_ms_ecmwf_ens_p1d",
                   "ncep-gfs-ens": "wind_speed_100m_ms_ncep_gfs_ens_p1d"}
if WIND_WEIGHTED:
    ws_region_values = ", ".join(f"('{r}', '{c}')" for r, cs in MM_WIND_GROUPS.items() for c in cs)
    ws_blocks = []
    for model, curve in MORNING_MM_WIND.items():
        ws_blocks.append(f"""
        SELECT 'ws' AS family, r.region, '{model}' AS pattern, c.reference_date, c.day,
               SUM(c.value * c.weight) / SUM(c.weight) AS value
        FROM (SELECT t.created_at AS reference_date, CAST(t.delivery_start AS DATE) AS day, t.value,
                     w.area, w.capacity_mw AS weight
              FROM {MM}.wind_speed_forecast t
              JOIN {SBX}.wind_weights w ON w.latitude = {snap('t.latitude')} AND w.longitude = {snap('t.longitude')}
              WHERE t.model = '{model}' AND t.curve_name = '{curve}'
                AND t.created_at >= current_timestamp() - INTERVAL {MORNING_RUN_HISTORY_DAYS} DAYS
                AND {MM_BBOX}) c
        JOIN regions r ON r.area = c.area
        GROUP BY r.region, c.reference_date, c.day
        """)
    spark.sql(f"""
    INSERT INTO {SBX}.morning_daily
    WITH regions AS (SELECT * FROM VALUES {ws_region_values} AS r(region, area)),
    ws AS ({" UNION ALL ".join(ws_blocks)})
    SELECT 'Meteomatics', ws.family, ws.region, ws.pattern, ws.pattern AS curve_name, ws.reference_date, ws.day, ws.value,
           96 AS n_points, CAST(NULL AS DOUBLE) AS normal, current_timestamp()
    FROM ws
    """)
    count("morning_daily")
else:
    print("no wind_weights table — the Meteomatics models carry no wind-speed rows")

# COMMAND ----------

# DBTITLE 1,7b. Gas Demand — daily temperature / wind / solar per run (ENS + Op)
# Feeds the Gas Demand section, which ports EU-gas-demand/ldz_forecast.py and
# rdl_forecast.py. Both scripts pull, through wapi, the ensemble-MEAN daily
# value of one curve per country for TODAY's run and for the run they compare
# against (yesterday's, or Friday's on a Monday) — so what the app needs is
# the same daily 'Avg' series, per run, for several days back.
#
# Since v2, the section also shows EC and GFS operational (deterministic) runs
# (ec00, gfs00) alongside the ensemble means. Op curves carry tag='__no_tag__'
# and are matched with '% ec00 %' to avoid hitting ec00ens.
#
# fcst_daily cannot serve this: it keeps only N_RUNS_KEPT=6 runs *per model
# family*, and the EC-ENS family interleaves 00z and 12z, so a Monday's
# "ec00ens vs the ec00ens of 3 days ago" comparison falls outside the window.
# This table is therefore keyed by pattern and keeps GAS_RUN_HISTORY_DAYS of
# runs, the same way morning_daily does.
#
# Units match the scripts' arithmetic after their own conversions:
#   tt  → °C          (scale 1.0)
#   wnd → GW          (MWh/h * 0.001;  rdl_forecast.py's `fcst_mean/1000`)
#   spv → GW          (same)
# The normal ('N') curve is joined on the same day, in the same units, which is
# rdl_forecast.py's `norm` line.
GAS_AREAS = ["DE", "UK", "FR", "BE", "NL", "IT", "ES", "PT"]
GAS_AREA_SQL = ",".join(f"'{a}'" for a in GAS_AREAS)
GAS_PATTERNS = ["ec00ens", "ec12ens", "gfs00ens"]
GAS_OP_PATTERNS = ["ec00", "gfs00"]  # deterministic; tag='__no_tag__', match with '% pat %' to avoid ens
GAS_FAMILIES = {
    # family: (category, forecast table, history table, scale)
    "tt":  ("TT",  "temperature_consumption_forecast", "temperature_consumption", 1.0),
    "wnd": ("WND", "production_forecast",              "production",              0.001),
    "spv": ("SPV", "production_forecast",              "production",              0.001),
}
GAS_RUN_HISTORY_DAYS = 8

gas_fcst_blocks, gas_norm_blocks = [], []
for fam, (cat, ftbl, ntbl, scale) in GAS_FAMILIES.items():
    # Ensemble runs: tag = 'Avg', pattern embedded in the curve name
    for pat in GAS_PATTERNS:
        gas_fcst_blocks.append(f"""
        SELECT '{fam}' AS family, '{pat}' AS pattern, area, reference_date,
               {CET_DAY} AS day, AVG(value) * {scale} AS value, COUNT(*) AS n_points
        FROM {VOLUE}.{ftbl}
        WHERE curve_name LIKE '%{pat}%' AND data_type = 'F' AND tag = 'Avg'
          AND array_contains(categories, '{cat}') AND area IN ({GAS_AREA_SQL})
          AND reference_date >= current_timestamp() - INTERVAL {GAS_RUN_HISTORY_DAYS} DAYS
          AND delivery_start >= current_date() - INTERVAL {GAS_RUN_HISTORY_DAYS + 1} DAYS
        GROUP BY area, reference_date, {CET_DAY}
        """)
    # Operational (deterministic) runs: tag = '__no_tag__'; use '% pat %' to
    # match only the Op curve name (e.g. '... ec00 ...') without hitting ec00ens.
    for pat in GAS_OP_PATTERNS:
        gas_fcst_blocks.append(f"""
        SELECT '{fam}' AS family, '{pat}' AS pattern, area, reference_date,
               {CET_DAY} AS day, AVG(value) * {scale} AS value, COUNT(*) AS n_points
        FROM {VOLUE}.{ftbl}
        WHERE curve_name LIKE '% {pat} %' AND data_type = 'F' AND tag = '__no_tag__'
          AND array_contains(categories, '{cat}') AND area IN ({GAS_AREA_SQL})
          AND reference_date >= current_timestamp() - INTERVAL {GAS_RUN_HISTORY_DAYS} DAYS
          AND delivery_start >= current_date() - INTERVAL {GAS_RUN_HISTORY_DAYS + 1} DAYS
        GROUP BY area, reference_date, {CET_DAY}
        """)
    gas_norm_blocks.append(f"""
    SELECT '{fam}' AS family, area, {CET_DAY} AS day, AVG(value) * {scale} AS normal
    FROM {VOLUE}.{ntbl}
    WHERE data_type = 'N' AND array_contains(categories, '{cat}') AND area IN ({GAS_AREA_SQL})
      AND delivery_start BETWEEN current_date() - INTERVAL {GAS_RUN_HISTORY_DAYS + 1} DAYS
                             AND current_date() + INTERVAL 30 DAYS
    GROUP BY area, {CET_DAY}
    """)

spark.sql(f"""
CREATE OR REPLACE TABLE {SBX}.gas_demand_daily AS
WITH f AS ({" UNION ALL ".join(gas_fcst_blocks)}),
n AS ({" UNION ALL ".join(gas_norm_blocks)})
SELECT 'Volue' AS provider, f.family, f.pattern, f.area, f.reference_date, f.day,
       f.value, f.n_points, n.normal, current_timestamp() AS snapshot_ts
FROM f LEFT JOIN n ON n.family = f.family AND n.area = f.area AND n.day = f.day
""")
count("gas_demand_daily")

# COMMAND ----------

# DBTITLE 1,7c. European Weather Regimes — project Z500 members onto the 7 regimes
# Port of Franziska_Intern/corso_model_wr/working_wr_tool/max_proj_members.py
# (Michel & Rivière 2011), reading Databricks instead of the DSL NetCDF drops.
#
# The projection is an area-weighted inner product between the standardised
# geopotential anomaly and each fixed regime pattern, so it is a JOIN on
# (latitude, longitude) plus a GROUP BY (member, day) — the 22 M grid rows of a
# run never leave Spark, and only ~850 rows per run are written.
#
# Tables written:
#   wr_patterns          the 7 fixed patterns on the 121 x 241 domain, one row
#                        per grid point, pre-multiplied by cos(latitude).
#                        Built ONCE from wr_patterns.npz (shipped with the app);
#                        set WR_PATTERNS_PATH to wherever you put that file.
#   wr_gph_clim          ERA5 day-of-year mean Z500 per grid point — turns the
#                        absolute heights the silver table stores into the
#                        anomalies the projection needs.
#   wr_reanalysis_daily  ERA5 classified through the same projection: the
#                        climatological frequency, persistence and transitions.
#                        Backfilled once, then appended daily.
#   wr_forecast_members  per run / member / lead day: the 7 IWR values and the
#                        assigned regime. This is what the app reads.
#
# The patterns are the fixed output of the original 1979-2019 k-means study and
# cannot be derived from Databricks; everything else comes from the silver layer.
GPH_FCST = f"{MM}.geopotential_height_forecast"
GPH_ACT = f"{MM}.geopotential_height"
# Where wr_patterns.npz (shipped in weather-power-desk-app/) was uploaded.
# Read once, on the first run only; override with the WR_PATTERNS_PATH env var
# or just edit this line. A Workspace path or a UC volume path both work.
WR_PATTERNS_PATH = os.environ.get("WR_PATTERNS_PATH", "/Workspace/Users/lorenzo.comi@axpo.com/Meteo-Power-Dashboard/weather-power-desk-app/wr_patterns.npz")

WR_REGIMES = ["ScTr", "GL", "EuBl", "AR", "AT", "ScBl", "ZO"]
WR_LAT_MIN, WR_LAT_MAX, WR_LON_MIN, WR_LON_MAX = 30.0, 90.0, -80.0, 40.0
WR_THRESHOLD, WR_LEAD_FACTOR = 1.0, -0.018774217528098960
WR_MODELS = {
    "ecmwf-aifs-ens": "geopotential_height_500hpa_m_ecmwf_aifs_ens_p1d",
    "ncep-gfs-ens": "geopotential_height_500hpa_m_ncep_gfs_ens_p1d",
}
WR_ERA5_CURVE = "geopotential_height_500hpa_m_ecmwf_era5_p1d"
WR_RUN_HISTORY_DAYS = 8
WR_CLIM_START_YEAR = 1979
WR_MAX_HORIZON_DAYS = 17

def wr_domain(alias: str = "") -> str:
    """The domain predicate, qualified by table alias. It MUST be qualified in the
    projection queries: the pattern and climatology tables also carry
    latitude/longitude, so an unqualified reference is ambiguous."""
    p = f"{alias}." if alias else ""
    return (f"{p}latitude BETWEEN {WR_LAT_MIN} AND {WR_LAT_MAX} "
            f"AND {p}longitude BETWEEN {WR_LON_MIN} AND {WR_LON_MAX}")


def wr_tables_exist(*names) -> bool:
    return all(spark.catalog.tableExists(f"{SBX}.{n}") for n in names)


# --- 7c.1 patterns (once) -----------------------------------------------------
if spark.catalog.tableExists(f"{SBX}.wr_patterns"):
    print("wr_patterns already built — skipping")
else:
    import numpy as _np
    import pandas as _pd

    _z = _np.load(WR_PATTERNS_PATH)
    _pat, _lats, _lons = _z["patterns"], _z["lats"], _z["lons"]   # (7, lat, lon)
    assert _pat.shape == (7, len(_lats), len(_lons)), f"unexpected pattern shape {_pat.shape}"
    _coslat = _np.cos(_np.deg2rad(_lats))
    _rows = {
        "latitude": _np.repeat(_lats, len(_lons)),
        "longitude": _np.tile(_lons, len(_lats)),
    }
    # store the pattern already multiplied by cos(lat): the SQL then only sums
    _for_k = _pat * _coslat[None, :, None]
    for _k, _name in enumerate(WR_REGIMES):
        _rows[f"w_{_name}"] = _for_k[_k].ravel()
    spark.createDataFrame(_pd.DataFrame(_rows)).write.mode("overwrite").saveAsTable(f"{SBX}.wr_patterns")

    # normalisation constants + the day-of-year amplitude, as a second small table
    _norm = _pd.DataFrame({"regime": WR_REGIMES,
                           "proj_avg": _z["proj_avg"], "denom": _z["denom"]})
    spark.createDataFrame(_norm).write.mode("overwrite").saveAsTable(f"{SBX}.wr_norm")
    _amp = _pd.DataFrame({"month": _z["amp_month"].astype(int), "day_of_month": _z["amp_day"].astype(int),
                          "amplitude": _z["amp_value"]})
    spark.createDataFrame(_amp).write.mode("overwrite").saveAsTable(f"{SBX}.wr_amplitude")
    # the projection divides by sum(cos(lat)) * n_lon — a pure domain constant
    print(f"wr_patterns: {len(_lats)} x {len(_lons)} grid, "
          f"normalizer = {float(_coslat.sum()) * len(_lons):.6f}")
count("wr_patterns")

WR_NORMALIZER = spark.sql(f"""
    SELECT SUM(c) * (SELECT COUNT(DISTINCT longitude) FROM {SBX}.wr_patterns)
    FROM (SELECT DISTINCT latitude, COS(RADIANS(latitude)) AS c FROM {SBX}.wr_patterns)
""").first()[0]
print(f"normalizer = {WR_NORMALIZER}")

# --- 7c.2 ERA5 day-of-year climatology (once) ---------------------------------
# The silver tables store absolute heights; the projection needs anomalies.
# A day-of-year mean per grid point over the ERA5 record is what the original
# MATLAB climatology provided — verified to give identical regime assignments.
#
# The ERA5 actuals are stamped at 23:00 UTC = midnight CET of the FOLLOWING
# calendar day (checked 2026-11-03 against the DSL gateway: the row stamped
# 18 Oct 23:00 UTC holds the 19 Oct 00 UTC field), so the valid day is
# delivery_start + 1 hour — DATE(delivery_start) labelled every reanalysis day
# one day early. The forecast tables are stamped on the valid day and need
# nothing. Drop wr_gph_clim and wr_reanalysis_daily once to rebuild them with
# the right dates.
ERA5_VALID = "(delivery_start + INTERVAL 1 HOUR)"
if spark.catalog.tableExists(f"{SBX}.wr_gph_clim"):
    print("wr_gph_clim already built — skipping")
else:
    spark.sql(f"""
    CREATE OR REPLACE TABLE {SBX}.wr_gph_clim AS
    SELECT latitude, longitude,
           DAYOFYEAR({ERA5_VALID})
             - CASE WHEN MONTH({ERA5_VALID}) > 2
                     AND (YEAR({ERA5_VALID}) % 4 = 0
                          AND (YEAR({ERA5_VALID}) % 100 != 0 OR YEAR({ERA5_VALID}) % 400 = 0))
                    THEN 1 ELSE 0 END          AS doy,
           AVG(value)   AS gph_normal,
           COUNT(*)     AS n_years
    FROM {GPH_ACT}
    WHERE curve_name = '{WR_ERA5_CURVE}' AND {wr_domain()}
      AND YEAR({ERA5_VALID}) >= {WR_CLIM_START_YEAR}
    GROUP BY latitude, longitude, 3
    """)
    _cov = spark.sql(f"SELECT MIN(n_years), MAX(n_years), COUNT(DISTINCT doy) FROM {SBX}.wr_gph_clim").first()
    print(f"wr_gph_clim: {_cov[2]} days of year, {_cov[0]}-{_cov[1]} years per grid point")
count("wr_gph_clim")

# --- 7c.3 the projection, as a reusable SQL block -----------------------------
# anomaly = value - day-of-year normal; standardised by the day's domain
# amplitude; projected onto each cos-lat-weighted pattern; then normalised.
_proj_cols = ",\n           ".join(
    f"SUM((f.value - c.gph_normal) / a.amplitude * p.w_{r}) / {WR_NORMALIZER} AS raw_{r}"
    for r in WR_REGIMES)
_iwr_cols = ",\n       ".join(
    f"(raw_{r} - (SELECT proj_avg FROM {SBX}.wr_norm WHERE regime = '{r}')) "
    f"/ (SELECT denom FROM {SBX}.wr_norm WHERE regime = '{r}') AS iwr_{r}"
    for r in WR_REGIMES)
_greatest = "GREATEST(" + ", ".join(f"iwr_{r}" for r in WR_REGIMES) + ")"
_which = "CASE " + " ".join(
    f"WHEN max_iwr = iwr_{r} THEN '{r}'" for r in WR_REGIMES) + " END"

# --- 7c.4 forecast members ----------------------------------------------------
_fc_models = ",".join(f"'{m}'" for m in WR_MODELS)
spark.sql(f"""
CREATE OR REPLACE TABLE {SBX}.wr_forecast_members
TBLPROPERTIES('delta.feature.allowColumnDefaults' = 'supported') AS
WITH raw AS (
  SELECT f.model, f.created_at AS reference_date,
         DATE(f.delivery_start) AS day,
         CAST(f.curve_member AS STRING) AS member,
         {_proj_cols}
  FROM {GPH_FCST} f
  JOIN {SBX}.wr_patterns p ON p.latitude = f.latitude AND p.longitude = f.longitude
  JOIN {SBX}.wr_gph_clim c ON c.latitude = f.latitude AND c.longitude = f.longitude
       AND c.doy = DAYOFYEAR(f.delivery_start)
         - CASE WHEN MONTH(f.delivery_start) > 2
                 AND (YEAR(f.delivery_start) % 4 = 0
                      AND (YEAR(f.delivery_start) % 100 != 0 OR YEAR(f.delivery_start) % 400 = 0))
                THEN 1 ELSE 0 END
  JOIN {SBX}.wr_amplitude a ON a.month = MONTH(f.delivery_start)
       AND a.day_of_month = DAY(f.delivery_start)
  WHERE f.model IN ({_fc_models}) AND {wr_domain('f')}
    AND f.curve_member IS NOT NULL AND CAST(f.curve_member AS STRING) != ''
    AND f.created_at >= current_timestamp() - INTERVAL {WR_RUN_HISTORY_DAYS} DAYS
    AND f.delivery_start >= current_date() - INTERVAL {WR_RUN_HISTORY_DAYS + 1} DAYS
  GROUP BY f.model, f.created_at, DATE(f.delivery_start), CAST(f.curve_member AS STRING)
),
iwr AS (
  SELECT model, reference_date, day, member,
       {_iwr_cols}
  FROM raw
),
scored AS (
  SELECT *, DATEDIFF(day, DATE(reference_date)) AS lead_day, {_greatest} AS max_iwr FROM iwr
)
SELECT model, reference_date, day, lead_day, member,
       {", ".join(f"iwr_{r}" for r in WR_REGIMES)},
       max_iwr,
       {WR_THRESHOLD} + lead_day * {WR_LEAD_FACTOR} AS threshold,
       CASE WHEN max_iwr >= {WR_THRESHOLD} + lead_day * {WR_LEAD_FACTOR}
            THEN {_which} ELSE 'no' END AS regime,
       current_timestamp() AS snapshot_ts
FROM scored
WHERE lead_day BETWEEN 0 AND {WR_MAX_HORIZON_DAYS}
""")
count("wr_forecast_members")

# --- 7c.5 classified ERA5 reanalysis (backfill once, then append) -------------
# Same projection over the actuals table. The first run is the expensive one
# (the whole ERA5 record); afterwards only the days not yet classified are
# added, which is one or two per refresh.
_era5_exists = spark.catalog.tableExists(f"{SBX}.wr_reanalysis_daily")
_since = f"YEAR({ERA5_VALID}) >= {WR_CLIM_START_YEAR}"
if _era5_exists:
    _last = spark.sql(f"SELECT MAX(day) FROM {SBX}.wr_reanalysis_daily").first()[0]
    if _last is not None:
        _since = f"DATE({ERA5_VALID}) > DATE '{_last}'"
    print(f"wr_reanalysis_daily exists — appending days after {_last}")
else:
    print(f"wr_reanalysis_daily: first build, classifying ERA5 from {WR_CLIM_START_YEAR} "
          "(this run is slow; later runs only append new days)")

_era5_proj = ",\n           ".join(
    f"SUM((f.value - c.gph_normal) / a.amplitude * p.w_{r}) / {WR_NORMALIZER} AS raw_{r}"
    for r in WR_REGIMES)
_era5_valid = "(f.delivery_start + INTERVAL 1 HOUR)"          # see 7c.2: the actuals are stamped the evening before
_era5_sql = f"""
WITH raw AS (
  SELECT DATE({_era5_valid}) AS day, {_era5_proj}
  FROM {GPH_ACT} f
  JOIN {SBX}.wr_patterns p ON p.latitude = f.latitude AND p.longitude = f.longitude
  JOIN {SBX}.wr_gph_clim c ON c.latitude = f.latitude AND c.longitude = f.longitude
       AND c.doy = DAYOFYEAR({_era5_valid})
         - CASE WHEN MONTH({_era5_valid}) > 2
                 AND (YEAR({_era5_valid}) % 4 = 0
                      AND (YEAR({_era5_valid}) % 100 != 0 OR YEAR({_era5_valid}) % 400 = 0))
                THEN 1 ELSE 0 END
  JOIN {SBX}.wr_amplitude a ON a.month = MONTH({_era5_valid})
       AND a.day_of_month = DAY({_era5_valid})
  WHERE f.curve_name = '{WR_ERA5_CURVE}' AND {wr_domain('f')} AND {_since.replace('delivery_start', 'f.delivery_start')}
  GROUP BY DATE({_era5_valid})
),
iwr AS (SELECT day, {_iwr_cols} FROM raw),
scored AS (SELECT *, {_greatest} AS max_iwr FROM iwr)
SELECT day, {", ".join(f"iwr_{r}" for r in WR_REGIMES)}, max_iwr,
       CASE WHEN max_iwr >= {WR_THRESHOLD} THEN {_which} ELSE 'no' END AS regime,
       current_timestamp() AS snapshot_ts
FROM scored
"""
if _era5_exists:
    spark.sql(f"INSERT INTO {SBX}.wr_reanalysis_daily {_era5_sql}")
else:
    spark.sql(f"CREATE OR REPLACE TABLE {SBX}.wr_reanalysis_daily AS {_era5_sql}")
count("wr_reanalysis_daily")

_span = spark.sql(f"SELECT MIN(day), MAX(day), COUNT(*) FROM {SBX}.wr_reanalysis_daily").first()
print(f"wr_reanalysis_daily spans {_span[0]} -> {_span[1]} ({_span[2]:,} days)")

# COMMAND ----------

# DBTITLE 1,8. Placeholders — weather indexes and Meteologica
spark.sql(f"""
CREATE TABLE IF NOT EXISTS {SBX}.weather_indexes (
  index_name STRING COMMENT 'column of all_daily_indices.csv: NAO_EOF, AO, PNA, SCAND, NINO34, MJO Amplitude, ...',
  date       DATE,
  value      DOUBLE,
  source     STRING COMMENT 'e.g. NOAA CPC, BoM, ERA5-derived',
  loaded_at  TIMESTAMP
) COMMENT 'Daily teleconnection indices for the Historical -> Teleconnections tab. Loaded by pipeline/indices_upload.py, not by this notebook.'
""")

spark.sql(f"""
CREATE TABLE IF NOT EXISTS {SBX}.meteologica_members (
  provider       STRING,
  model          STRING,
  reference_date TIMESTAMP,
  metric         STRING COMMENT 'Temperature | Wind | Solar | Hydro',
  area           STRING,
  day            DATE,
  lead_day       INT,
  member         STRING,
  value          DOUBLE,
  snapshot_ts    TIMESTAMP
) COMMENT 'Meteologica ECMWF ENS / ENSEXT members, same layout as fcst_members. Empty until ingested.'
""")

if METEOLOGICA_TABLE:
    spark.sql(f"""
    INSERT OVERWRITE {SBX}.meteologica_members
    WITH latest AS (SELECT MAX(reference_date) AS rd FROM {METEOLOGICA_TABLE})
    SELECT 'Meteologica', 'ECMWF ENS', reference_date, metric, UPPER(area), delivery_date,
           DATEDIFF(delivery_date, DATE(reference_date)), CAST(member AS STRING), value, current_timestamp()
    FROM {METEOLOGICA_TABLE}, latest WHERE reference_date = latest.rd
    """)
    count("meteologica_members")
else:
    print("METEOLOGICA_TABLE not set — meteologica_members left as-is")

print(f"Refresh finished: {datetime.now()}")

# COMMAND ----------

# DBTITLE 1,8. Anomaly maps — monthly grid-point averages from gold layer (ERA5)
# Pre-aggregate the ERA5 climatology from the gold layer into monthly
# grid-point means. The app reads this sandbox table instead of querying
# the gold catalog directly (the app SP has no USE CATALOG on dna_prod_gold).
#
# Same approach as the gas desk anomaly_map table: notebook runs as the user
# (who does have access), sandbox table inherits the SP grants.
#
# GOLD and MAP_SOURCES live in the lookup cell: cell 5 reads the temperature
# table of this list for the population-weighted country history, so the two
# views are built from the same rows.
BBOX = "CAST(latitude AS DOUBLE) BETWEEN 35 AND 72 AND CAST(longitude AS DOUBLE) BETWEEN -12 AND 35"

blocks = []
for metric_name, table, curve, unit in MAP_SOURCES:
    blocks.append(f"""
    SELECT '{metric_name}' AS metric,
           CAST(latitude AS DOUBLE) AS latitude,
           CAST(longitude AS DOUBLE) AS longitude,
           FIRST(city) AS city,
           YEAR(delivery_start) AS year,
           MONTH(delivery_start) AS month,
           AVG(value) AS value,
           AVG(normal) AS normal,
           AVG(anomaly) AS anomaly
    FROM {GOLD}.{table}
    WHERE curve_name = '{curve}' AND {BBOX}
    GROUP BY latitude, longitude, YEAR(delivery_start), MONTH(delivery_start)
    """)

full_sql = " UNION ALL ".join(blocks)
spark.sql(f"""
    CREATE OR REPLACE TABLE {SBX}.anomaly_map AS
    SELECT *, current_timestamp() AS snapshot_ts
    FROM ({full_sql})
""")
count("anomaly_map")
