"""Historical section — wind, solar and precipitation-energy history the Databricks copy of Volue lacks → {schema}.hist_extra_daily.

The notebook (power_desk_refresh.py, cell 5) builds hist_daily from dna_prod_silver.volue. That copy
of Volue's catalogue starts late for many countries — wind / solar actuals only in 2017 (AT BE DE FR NL),
2020 (CH), 2021 (CZ EE HU LT PL SK), 2023 (ES PT) — has no Romania / Bulgaria / Greece at all, and
precipitation energy for DE FI FR PL only. Volue itself (wapi) has every one of these from 1 Jan 2013:

  actual    '<pro {r} wnd|spv mwh/h | rre {r} gwh> cet min15 af'   (falling back to '… a' where there is no 'af')
  normal    the same curve with 'n'                                (a dated normal exists only from 2020, or 2016 for
                                                                    some precipitation series — cell 5 fills the older
                                                                    days from the day-of-year mean, exactly as it does
                                                                    for the silver rows)

Both are the CET-day AVERAGE of the 15-min values — what cell 5 computes with AVG(value) — in Volue's
raw unit (MWh/h, GWh): the notebook applies its own display scale. Precipitation energy uses the
national net curve 'rre {r} gwh …' (the gross curve is identical for the countries that have both).

Table hist_extra_daily, one row per (metric, area, day, data_type): metric is the notebook's name
('Wind', 'Solar', 'Precipitation energy'), data_type 'AF' (actual) or 'N' (normal). The notebook uses
these rows INSTEAD of silver's for every series they hold, not just for the days silver lacks: silver is
a copy taken at load time and Volue revises its actuals afterwards (Austria's June-2025 solar is 1.2 GW
in silver and 2.0 GW in Volue today), so silver days beside API days would put a step in the series.

Loading. Each run re-reads the last LOOKBACK_DAYS days of every series and replaces them (DELETE + one
bulk INSERT — a MERGE of the ~400 k full-history rows would take hours). A series with no rows in the
table yet is loaded in full from 2013 automatically, so a forgotten --backfill cannot leave history
half-empty; --backfill reloads every series. Series that Volue does not have (Ukraine; precipitation
for UK NL BE DK and the Baltics) are simply not listed.
"""
from __future__ import annotations

import datetime as dt
import logging
import os
import time

import pandas as pd

from volue_morning import _credentials

log = logging.getLogger("pipeline.hist_extra")

TABLE = os.environ.get("HIST_EXTRA_TABLE", "hist_extra_daily")
COLUMNS = [("metric", "STRING"), ("area", "STRING"), ("day", "DATE"), ("data_type", "STRING"), ("value", "DOUBLE"),
           ("curve_name", "STRING"), ("loaded_at", "TIMESTAMP")]
HISTORY_START = dt.date(int(os.environ.get("HIST_EXTRA_START_YEAR", "2013")), 1, 1)    # the licence starts here
LOOKBACK_DAYS = int(os.environ.get("HIST_EXTRA_LOOKBACK_DAYS", "45"))
MIN_AGE_HOURS = float(os.environ.get("HIST_EXTRA_MIN_AGE_HOURS", "12"))                # skip a run that follows another this closely

WIND_SOLAR_AREAS = ["DE", "FR", "IT", "ES", "UK", "NL", "BE", "PL", "CZ", "HU", "NO", "SE", "FI", "DK", "PT", "SI", "SK",
                    "HR", "EE", "LV", "LT", "AT", "CH", "RO", "BG", "GR"]
PRECIP_AREAS = ["DE", "FR", "IT", "ES", "PL", "CZ", "HU", "NO", "SE", "FI", "PT", "SI", "SK", "HR", "AT", "CH", "RO", "BG", "GR"]

# notebook metric -> (actual curve templates in order of preference, normal template)
CURVES = {
    "Wind": (["pro {r} wnd mwh/h cet min15 af", "pro {r} wnd mwh/h cet min15 a"], "pro {r} wnd mwh/h cet min15 n"),
    "Solar": (["pro {r} spv mwh/h cet min15 af", "pro {r} spv mwh/h cet min15 a"], "pro {r} spv mwh/h cet min15 n"),
    "Precipitation energy": (["rre {r} gwh cet min15 af"], "rre {r} gwh cet min15 n"),
}
SERIES = ([("Wind", a) for a in WIND_SOLAR_AREAS] + [("Solar", a) for a in WIND_SOLAR_AREAS]
          + [("Precipitation energy", a) for a in PRECIP_AREAS])


def _get(curve, a: dt.date, b: dt.date) -> pd.Series:
    """Daily CET-day AVERAGE of one curve over [a, b] (b inclusive); an empty series for a range Volue
    has nothing for or no licence for (403: not retried)."""
    for attempt in (1, 2, 3):
        try:
            ts = curve.get_data(data_from=pd.Timestamp(a), data_to=pd.Timestamp(b + dt.timedelta(days=1)),
                                function="AVERAGE", frequency="D")
            s = ts.to_pandas().dropna()
            if getattr(s.index, "tz", None) is not None:
                s = s.tz_localize(None)                        # CET wall-clock days, as the notebook's CET_DAY
            s.index = pd.DatetimeIndex(s.index).normalize()
            return s.astype(float)
        except Exception as e:
            msg = str(e).lower()
            if any(k in msg for k in ("403", "do not have access", "not found", "no data", "404")):
                return pd.Series(dtype=float)
            if attempt == 3:
                raise
            log.warning("  %s %s..%s failed (%s) — retry %d/3", getattr(curve, "name", "?"), a, b, str(e)[:100], attempt)
            time.sleep(5 * attempt)
    return pd.Series(dtype=float)


def fetch(curve, first: dt.date, last: dt.date) -> pd.Series:
    """[first, last] in calendar-year pieces (a 15-min curve over many years is too much for one call)."""
    parts = []
    for y in range(first.year, last.year + 1):
        a, b = max(first, dt.date(y, 1, 1)), min(last, dt.date(y, 12, 31))
        s = _get(curve, a, b)
        if len(s):
            parts.append(s)
    return pd.concat(parts).sort_index() if parts else pd.Series(dtype=float)


def _curve(session, name: str):
    try:
        return session.get_curve(name=name)
    except Exception:
        return None


def load_series(session, metric: str, area: str, first: dt.date, last: dt.date) -> pd.DataFrame:
    actual_names, normal_name = CURVES[metric]
    frames = []
    for name in (n.format(r=area.lower()) for n in actual_names):
        c = _curve(session, name)
        if c is None:
            continue
        s = fetch(c, first, last)
        if len(s):
            frames.append(pd.DataFrame({"data_type": "AF", "day": s.index, "value": s.values, "curve_name": name}))
            break                                              # the first curve that has data
    nm = normal_name.format(r=area.lower())
    c = _curve(session, nm)
    if c is not None:
        s = fetch(c, first, last)
        if len(s):
            frames.append(pd.DataFrame({"data_type": "N", "day": s.index, "value": s.values, "curve_name": nm}))
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df.insert(0, "area", area)
    df.insert(0, "metric", metric)
    return df


def _loaded(writer, table: str) -> tuple[set, pd.Timestamp | None] | None:
    """({(metric, area)} that have rows, the latest load) — None for a writer that cannot read (dry run)."""
    query = getattr(writer, "query_df", None)
    if query is None:
        return None
    try:
        df = query(f"SELECT metric, area, MAX(loaded_at) AS loaded FROM {table} GROUP BY metric, area")
    except Exception as e:
        log.info("cannot read %s (%s) — loading every series in full", table, str(e)[:100])
        return None
    if df.empty:
        return set(), None
    return {(r.metric, r.area) for r in df.itertuples()}, pd.to_datetime(df["loaded"]).max()


def run(settings, writer, backfill: bool = False, today: dt.date | None = None) -> dict:
    import wapi
    today = today or dt.date.today()
    table = f"{settings.schema}.{TABLE}"
    writer.ensure_table(table, COLUMNS,
                        "Historical section: Volue daily actual ('AF') and normal ('N') of wind, solar and precipitation energy "
                        "from 2013 for the countries / years the silver tables lack. Raw Volue units, CET-day average. "
                        "Written by Power_dashboard/pipeline (volue_hist_extra.py), read by power_desk_refresh.py cell 5.")
    have = _loaded(writer, table)
    full = {s for s in SERIES} if (backfill or have is None) else {s for s in SERIES if s not in have[0]}
    if not full and not backfill and have is not None and have[1] is not None:
        age_h = (pd.Timestamp.utcnow().tz_localize(None) - have[1]).total_seconds() / 3600
        if age_h < MIN_AGE_HOURS:
            log.info("hist-extra: loaded %.1f h ago (< %.0f h) — nothing to do", age_h, MIN_AGE_HOURS)
            return {"skipped": f"loaded {age_h:.1f} h ago"}
    last = today - dt.timedelta(days=1)                         # complete days only, as cell 5 (delivery_start < current_date)
    since = today - dt.timedelta(days=LOOKBACK_DAYS)
    cid, sec = _credentials()
    session = wapi.Session(client_id=cid, client_secret=sec, timeout=60000)

    frames, failed, t0 = [], [], time.time()
    for i, (metric, area) in enumerate(SERIES, 1):
        first = HISTORY_START if (metric, area) in full else since
        try:
            d = load_series(session, metric, area, first, last)
        except Exception as e:
            log.warning("%s %s failed: %s", metric, area, str(e)[:160])
            failed.append(f"{metric} {area}")
            full.discard((metric, area))                        # nothing was read: do not delete what is there
            continue
        if d.empty:
            log.info("  %s %s: no data in Volue", metric, area)
            continue
        d["_full"] = (metric, area) in full
        frames.append(d)
        if i % 10 == 0:
            log.info("  %d / %d series read (%.0f s)", i, len(SERIES), time.time() - t0)
    if not frames:
        return {"rows": 0, "failed": failed}
    df = pd.concat(frames, ignore_index=True)
    df["day"] = pd.to_datetime(df["day"]).dt.date
    df["loaded_at"] = pd.Timestamp.utcnow().tz_localize(None)

    # replace: the series read in full lose everything, the others the window just re-read. Raise on a
    # failed DELETE — inserting on top of rows that are still there would duplicate them.
    key = "concat(metric, '|', area)"
    read = {(m, a) for m, a in zip(df["metric"], df["area"])}
    exe = getattr(writer, "execute", None)

    def delete(where: str) -> None:
        if exe is not None:
            exe(f"DELETE FROM {table} WHERE {where}")
            log.info("%s: deleted WHERE %s", table, where[:120])
        else:
            writer.prune(table, where)                          # dry run: logs only

    lit = lambda keys: ",".join(f"'{m}|{a}'" for m, a in sorted(keys))
    full_read = {k for k in read if k in full}
    if full_read:
        delete(f"{key} IN ({lit(full_read)})")
    if read - full_read:
        delete(f"{key} IN ({lit(read - full_read)}) AND day >= '{since}'")
    out = df[[c for c, _ in COLUMNS]]
    n = writer.insert(table, out)
    summary = {"rows": n, "series": len(read), "loaded_in_full": len(full_read), "failed": failed,
               "first_day": str(out["day"].min()), "last_day": str(out["day"].max())}
    log.info("hist extra done: %s", summary)
    return summary
