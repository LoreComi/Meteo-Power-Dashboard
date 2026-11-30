"""Daily hydro pipeline — run from run_daily.bat (Task Scheduler) in the snow_obs env.

Steps, each isolated so one failure does not stop the others:
  1. swe-model   run Hydro_Report/SWE_Exolabs/Scripts/SWE_main.py (what 102_SWE_lorenzo.bat does)
  2. swe         upload the model's CSVs to {schema}.swe_daily
  3. rivers      Energy Quantified river temperatures and flows to {schema}.river_temp_eq / river_flow_eq
  4. morning     Energy Quantified Morning Call input (every model, every cycle) to {schema}.morning_daily_eq
  5. volue       Volue (wapi) Morning Call / Gas Demand input to {schema}.morning_daily_volue
  6. hydro-prod  Volue (wapi) hydro production, its forecast and precipitation energy to {schema}.hydro_prod_daily
  7. reservoir   the French reservoir outlook (reservoir_model_fr.json on today's Volue inputs) to {schema}.hydro_reservoir_outlook
  7b. official   official weekly reservoir content (SFOE for CH, NVE for NO, ENTSO-E 16.1.D for the others, NP = NO+SE+FI)
                 to {schema}.hydro_official_weekly — the scale and history of the Hydro section's Reservoir levels
  8. indices     all_daily_indices.csv (teleconnection indices) to {schema}.weather_indexes
  9. z500        EC-ENS 500 hPa geopotential members from the Meteomatics API to {schema}.fcst_member_spatial_ecens
 10. eq-members  AIFS-ENS per-member temperature / wind / solar by country from EQ to {schema}.fcst_members_eq
 11. wr-ecens    EC-ENS members projected onto the 7 European weather regimes to {schema}.wr_forecast_members_ecens
 12. load        Energy Quantified actual power demand and temperature per country, and the latest temperature / load
                 forecast, to {schema}.power_load_daily / power_load_fcst (the Power Demand section)
 14. hist-extra  Volue (wapi) daily actual + normal of wind, solar and precipitation energy from 2013 for the countries / years the
                 silver tables lack (RO BG GR; AT CH ES PT CZ HU SK … before 2017-2023) to {schema}.hist_extra_daily — the
                 Historical section, merged into hist_daily by power_desk_refresh.py cell 5
 13. fcst-extra  Volue (wapi) forecasts and normals the silver tables lack (AT, CH; national precipitation energy of
                 NO SE ES IT PT; temperature normals of CZ ES PT SK SI HR NO SE DK) to {schema}.fcst_extra_daily /
                 fcst_extra_normals — the Forecast section, merged into fcst_daily by power_desk_refresh.py cell 2
 14. google      Google WeatherNext 3 ensemble-mean temperature (Zarr on Google Cloud Storage), population-weighted per
                 country and Morning Call region, to {schema}.google_wn_daily — the AI models source and the Forecast overlay

    python run_daily.py                      everything except google, incremental
    python run_daily.py --skip-swe-model     upload only (the model already ran today)
    python run_daily.py --backfill           full history for both tables (first run)
    python run_daily.py --dry-run            no Databricks: frames to pipeline/out/, SQL logged
    python run_daily.py --only rivers
    python run_daily.py --only morning       the EQ feed, every couple of hours
    python run_daily.py --only volue         the Volue feed (what the dashboard shows for now)
    python run_daily.py --only hydro-prod    the hydro Production tab's feed
    python run_daily.py --only reservoir     the Reservoir outlook tab's feed
    python run_daily.py --only official      the official reservoir levels (SFOE, NVE, ENTSO-E)
    python run_daily.py --only indices       the Teleconnections tab's indices (after refreshing the CSV)
    python run_daily.py --only z500 --only eq-members --only wr-ecens   the Scenarios / Weather Regimes inputs (run_scenarios.bat, twice a day)
    python run_daily.py --only load          the Power Demand section's feed (--backfill reloads the history since 2015)
    python run_daily.py --only hist-extra    the Historical section's wind / solar / precipitation-energy history the silver tables lack
                                             (a series not loaded yet is read in full from 2013 by itself; --backfill reloads all)
    python run_daily.py --only fcst-extra    the Forecast section's extra countries / normals (--backfill: the last 7 issue days)
    python run_daily.py --only google        Google WeatherNext (needs zarr + obstore and a Google login; see google_weathernext.py)

Exit code 0 when every requested step succeeded, 1 otherwise. Logs in pipeline/logs/.
"""
from __future__ import annotations

import argparse
import datetime as dt
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pipeline_config import load_settings, setup_logging  # noqa: E402

log = logging.getLogger("pipeline")
STEPS = ["swe-model", "swe", "rivers", "morning", "volue", "hydro-prod", "reservoir", "official", "indices", "z500", "eq-members",
         "wr-ecens", "load", "fcst-extra", "hist-extra", "google"]
UPLOAD_STEPS = [s for s in STEPS if s != "swe-model"]
# Not part of the plain "everything" run: google needs zarr + obstore and a Google login on the machine
# (google_weathernext.py), so it runs where it is asked for with --only google.
ONLY_ON_REQUEST = {"google"}


def run_swe_model(settings) -> None:
    """SWE_main.py as a subprocess of this interpreter (snow_obs), from its own
    folder so `import download_SWE` resolves, with a non-interactive matplotlib
    backend because Task Scheduler has no desktop."""
    script = settings.swe_main_py
    if not script.exists():
        raise FileNotFoundError(f"SWE_main.py not found at {script}")
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONIOENCODING="utf-8")
    log.info("running %s (timeout %d min)", script, settings.swe_model_timeout_min)
    t0 = time.time()
    proc = subprocess.run([sys.executable, str(script)], cwd=str(script.parent), env=env,
                          capture_output=True, text=True, encoding="utf-8", errors="replace",
                          timeout=settings.swe_model_timeout_min * 60)
    tail = "\n".join((proc.stdout or "").splitlines()[-25:])
    log.info("SWE_main.py finished in %.0f s, rc=%d\n--- last lines ---\n%s", time.time() - t0, proc.returncode, tail)
    if proc.returncode != 0:
        err = "\n".join((proc.stderr or "").splitlines()[-25:])
        raise RuntimeError(f"SWE_main.py exited with {proc.returncode}\n{err}")


def make_writer(settings, dry_run: bool):
    from dbx_upload import DatabricksWriter, DryRunWriter
    if dry_run or not settings.databricks_ready():
        if not dry_run:
            log.warning("no Databricks credentials in pipeline/.env — falling back to a dry run (frames to %s)",
                        settings.out_dir)
        return DryRunWriter(settings.out_dir, settings.merge_chunk_rows)
    return DatabricksWriter.from_settings(settings)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=STEPS, action="append", help="run only this step (repeatable)")
    ap.add_argument("--skip-swe-model", action="store_true")
    ap.add_argument("--skip-swe", action="store_true")
    ap.add_argument("--skip-rivers", action="store_true")
    ap.add_argument("--skip-morning", action="store_true")
    ap.add_argument("--skip-volue", action="store_true")
    ap.add_argument("--skip-hydro-prod", action="store_true")
    ap.add_argument("--skip-reservoir", action="store_true")
    ap.add_argument("--skip-official", action="store_true")
    ap.add_argument("--skip-indices", action="store_true")
    ap.add_argument("--skip-z500", action="store_true")
    ap.add_argument("--skip-eq-members", action="store_true")
    ap.add_argument("--skip-wr-ecens", action="store_true")
    ap.add_argument("--skip-load", action="store_true")
    ap.add_argument("--skip-fcst-extra", action="store_true")
    ap.add_argument("--skip-hist-extra", action="store_true")
    ap.add_argument("--backfill", action="store_true", help="full history instead of the incremental window")
    ap.add_argument("--dry-run", action="store_true", help="do not touch Databricks; write frames to pipeline/out/")
    ap.add_argument("--no-heightbands", action="store_true", help="skip the per-catchment height-band rows")
    a = ap.parse_args(argv)

    settings = load_settings()
    if a.no_heightbands:
        settings.swe_include_heightbands = False
    log_path = setup_logging(settings.log_dir)
    log.info("hydro pipeline start — schema %s, log %s", settings.schema, log_path)

    steps = list(a.only) if a.only else [s for s, skip in zip(STEPS, [a.skip_swe_model, a.skip_swe, a.skip_rivers, a.skip_morning,
                                                                      a.skip_volue, a.skip_hydro_prod, a.skip_reservoir, a.skip_official, a.skip_indices,
                                                                      a.skip_z500, a.skip_eq_members, a.skip_wr_ecens, a.skip_load,
                                                                      a.skip_fcst_extra, a.skip_hist_extra])
                                        if not skip and s not in ONLY_ON_REQUEST]
    results: dict[str, str] = {}
    writer = None
    try:
        if "swe-model" in steps:
            try:
                run_swe_model(settings)
                results["swe-model"] = "ok"
            except Exception as e:
                log.exception("swe-model failed")
                results["swe-model"] = f"FAILED: {str(e)[:200]}"
        if any(x in steps for x in UPLOAD_STEPS):
            writer = make_writer(settings, a.dry_run)
        if "swe" in steps:
            try:
                import swe_upload
                results["swe"] = f"ok {swe_upload.run(settings, writer, backfill=a.backfill)}"
            except Exception as e:
                log.exception("swe upload failed")
                results["swe"] = f"FAILED: {str(e)[:200]}"
        if "rivers" in steps:
            try:
                import eq_river_temps
                results["rivers"] = f"ok {eq_river_temps.run(settings, writer, backfill=a.backfill)}"
            except Exception as e:
                log.exception("rivers failed")
                results["rivers"] = f"FAILED: {str(e)[:200]}"
        if "morning" in steps:
            try:
                import eq_morning
                results["morning"] = f"ok {eq_morning.run(settings, writer, backfill=a.backfill)}"
            except Exception as e:
                log.exception("morning failed")
                results["morning"] = f"FAILED: {str(e)[:200]}"
        if "volue" in steps:
            try:
                import volue_morning
                results["volue"] = f"ok {volue_morning.run(settings, writer, backfill=a.backfill)}"
            except Exception as e:
                log.exception("volue morning failed")
                results["volue"] = f"FAILED: {str(e)[:200]}"
        if "hydro-prod" in steps:
            try:
                import volue_hydro_prod
                results["hydro-prod"] = f"ok {volue_hydro_prod.run(settings, writer, backfill=a.backfill)}"
            except Exception as e:
                log.exception("hydro production failed")
                results["hydro-prod"] = f"FAILED: {str(e)[:200]}"
        if "reservoir" in steps:
            try:
                import volue_reservoir_outlook
                results["reservoir"] = f"ok {volue_reservoir_outlook.run(settings, writer, backfill=a.backfill)}"
            except Exception as e:
                log.exception("reservoir outlook failed")
                results["reservoir"] = f"FAILED: {str(e)[:200]}"
        if "official" in steps:
            try:
                import official_reservoirs
                results["official"] = f"ok {official_reservoirs.run(settings, writer, backfill=a.backfill)}"
            except Exception as e:
                log.exception("official reservoir levels failed")
                results["official"] = f"FAILED: {str(e)[:200]}"
        if "indices" in steps:
            try:
                import indices_upload
                results["indices"] = f"ok {indices_upload.run(settings, writer, backfill=a.backfill)}"
            except Exception as e:
                log.exception("indices upload failed")
                results["indices"] = f"FAILED: {str(e)[:200]}"
        if "z500" in steps:
            try:
                import mm_z500_members
                results["z500"] = f"ok {mm_z500_members.run(settings, writer, backfill=a.backfill)}"
            except Exception as e:
                log.exception("z500 members failed")
                results["z500"] = f"FAILED: {str(e)[:200]}"
        if "eq-members" in steps:
            try:
                import eq_members
                results["eq-members"] = f"ok {eq_members.run(settings, writer, backfill=a.backfill)}"
            except Exception as e:
                log.exception("eq members failed")
                results["eq-members"] = f"FAILED: {str(e)[:200]}"
        if "wr-ecens" in steps:
            try:
                import wr_ecens
                results["wr-ecens"] = f"ok {wr_ecens.run(settings, writer, backfill=a.backfill)}"
            except Exception as e:
                log.exception("wr-ecens failed")
                results["wr-ecens"] = f"FAILED: {str(e)[:200]}"
        if "fcst-extra" in steps:
            try:
                import volue_fcst_extra
                results["fcst-extra"] = f"ok {volue_fcst_extra.run(settings, writer, backfill=a.backfill)}"
            except Exception as e:
                log.exception("fcst-extra failed")
                results["fcst-extra"] = f"FAILED: {str(e)[:200]}"
        if "hist-extra" in steps:
            try:
                import volue_hist_extra
                results["hist-extra"] = f"ok {volue_hist_extra.run(settings, writer, backfill=a.backfill)}"
            except Exception as e:
                log.exception("hist-extra failed")
                results["hist-extra"] = f"FAILED: {str(e)[:200]}"
        if "load" in steps:
            try:
                import eq_load
                results["load"] = f"ok {eq_load.run(settings, writer, backfill=a.backfill)}"
            except Exception as e:
                log.exception("load failed")
                results["load"] = f"FAILED: {str(e)[:200]}"
        if "google" in steps:
            try:
                import google_weathernext
                results["google"] = f"ok {google_weathernext.run(settings, writer, backfill=a.backfill)}"
            except Exception as e:
                log.exception("google weathernext failed")
                results["google"] = f"FAILED: {str(e)[:300]}"
    finally:
        if writer is not None:
            writer.close()

    log.info("summary %s:\n  %s", dt.date.today(), "\n  ".join(f"{k:10s} {v}" for k, v in results.items()))
    return 0 if results and all(not v.startswith("FAILED") for v in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
