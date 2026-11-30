"""Section 2 — Historical & Analysis.

Tab 1  History by country: monthly, weekly or yearly values, any combination of years
       and months, one panel per country, shown as anomaly vs normal (default) or actual
       vs normal; below, a full year × month map per country that follows the same switch
       (anomaly, or the monthly mean with the normal as its last row). Temperature is the
       Meteomatics / ERA5 gold climatology reduced to population-weighted
       country means (hist_daily, source 'Meteomatics' — the same rows as the
       Anomaly Maps tab); wind, solar and precipitation energy are Volue
       actuals vs the Volue normal (source 'Volue'), from 2013 for every country the
       Volue API has: pipeline/volue_hist_extra.py tops the Databricks copy up where that starts late.
Tab 2  Anomaly Maps: gridded ERA5 anomalies from the gold layer (via anomaly_map).
Tab 3  Teleconnections (_teleconnections.py): the weather indices against temperature,
       wind, solar and precipitation energy by country — correlations, anomalies by index
       phase, blends and joint regimes of several indices, regression, analogue years —
       per month or calendar quarter, with the Meteologica ERA5 reanalysis (since 1979)
       next to Volue for wind and solar.
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd
import streamlit as st

from _config import (
    HIST_AREAS, DEFAULT_AREAS, METRICS, DEFAULT_METRIC, MONTH_NAMES,
    SBX_SCHEMA, area_label, MAP_METRICS, HIST_SOURCE_NOTES, HIST_DEFAULT_SOURCE,
)
from _data import (
    load_hist_years, load_hist_coverage, load_hist_fallback, load_hist_daily, load_hist_monthly_all, load_anomaly_map,
    resolve_hist_source, hist_source_options,
)
from _charts import (
    make_year_month_heatmap, make_period_panels, make_anomaly_heatmap,
    make_geo_anomaly_map,
)
from _teleconnections import render_teleconnections
from _style import PAGE_CSS
from _ui import anomaly_kpi, kpi_row, status_banner, view_switch, keyed, sec_header


def _aggregate(df: pd.DataFrame, granularity: str) -> pd.DataFrame:
    if df.empty:
        return df
    if granularity == "Monthly":
        g = df.groupby(["area", "year", "month"]).agg(actual=("actual", "mean"), normal=("normal", "mean"),
                                                        anomaly=("anomaly", "mean"), n_days=("actual", "count")).reset_index()
        g["period"] = [f"{int(y)}-{MONTH_NAMES[int(m) - 1]}" for y, m in zip(g["year"], g["month"])]
        g["sort"] = g["year"] * 100 + g["month"]
    elif granularity == "Yearly":
        # mean over the selected months of each year; the normal is averaged over the very same days,
        # so the anomaly of a part-year (the running one) is fair, while its `actual` is not a full-year level
        g = df.groupby(["area", "year"]).agg(actual=("actual", "mean"), normal=("normal", "mean"),
                                              anomaly=("anomaly", "mean"), n_days=("actual", "count")).reset_index()
        g["period"] = g["year"].astype(int).astype(str)
        g["sort"] = g["year"]
    else:
        g = df.groupby(["area", "week_start"]).agg(actual=("actual", "mean"), normal=("normal", "mean"),
                                                    anomaly=("anomaly", "mean"), n_days=("actual", "count")).reset_index()
        g["period"] = g["week_start"].dt.strftime("%G-W%V")
        g["sort"] = g["week_start"]
    g["anomaly_pct"] = np.where(g["normal"].abs() > 0, (g["actual"] / g["normal"] - 1) * 100, np.nan)
    return g.sort_values(["sort", "area"])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — HISTORY
# ══════════════════════════════════════════════════════════════════════════════

_METRIC_ICON = {"Temperature": "tt", "Wind": "wnd", "Solar": "spv", "Precipitation energy": "rre"}
_SOURCE_LABEL = {"Volue": "Volue actuals (2013+)", "Reanalysis": "Meteologica reanalysis (1979+)"}


def _keep(key: str, options: list, default: list) -> None:
    """Make the widget `key`'s remembered selection valid for `options` (a metric or source that
    does not have a remembered country / year drops it) — must run before the widget is drawn."""
    kept = [v for v in st.session_state.get(key, default) if v in options]
    st.session_state[key] = kept or default


def _render_history():
    st.markdown(PAGE_CSS, unsafe_allow_html=True)
    # --- controls, in one card: what · where · how to draw it ---
    with keyed("tb_hist"):
        c1, c2, c3, c4 = st.columns([1.3, 2.2, 1.9, 1.6])
        with c1:
            metric = st.selectbox("Metric", list(METRICS.keys()), index=list(METRICS).index(DEFAULT_METRIC), key="h_metric")
        # Temperature reads the Meteomatics / ERA5 rows of hist_daily, wind and solar Volue's or the Meteologica
        # reanalysis, precipitation energy Volue's; an older sandbox (no `source` column) or a notebook run
        # without gold access falls back and says so.
        opts = hist_source_options(metric)
        with c2:
            choice = st.radio("Source", opts, horizontal=True, key=f"h_src_{metric}",
                              format_func=lambda s: _SOURCE_LABEL.get(s, s)) if len(opts) > 1 else None
        with c3:
            view = st.radio("Show", ["Anomaly", "Actual vs normal"], horizontal=True, key="h_view")
        with c4:
            gran = st.radio("Period", ["Monthly", "Weekly", "Yearly"], horizontal=True, key="h_gran")
        source, note = resolve_hist_source(metric, choice)
        try:
            cov = load_hist_coverage(metric, source)
            years_avail = load_hist_years(metric, source)
        except Exception as e:
            st.error(f"Failed to read history: {e}")
            return
        if cov.empty or not years_avail:
            status_banner("hist_daily is empty — run power_desk_refresh.py.", "warning")
            return
        have = set(cov["area"])
        avail = [a for a in HIST_AREAS if a in have] + sorted(have - set(HIST_AREAS))
        _keep("h_areas", avail, [a for a in DEFAULT_AREAS if a in avail] or avail[:4])
        areas = st.multiselect("Countries", avail, key="h_areas", format_func=area_label)
        y1, y2 = st.columns([1, 1])
        _keep("h_years", years_avail, years_avail[-3:])
        with y1:
            years = st.multiselect("Years", years_avail, key="h_years")
        with y2:
            months = st.multiselect("Months", list(range(1, 13)), list(range(1, 13)),
                                    format_func=lambda m: MONTH_NAMES[m - 1], key="h_months")
    if note:
        status_banner(note, "warning")
    if not (areas and years and months):
        st.info("Select at least one country, year and month.")
        return

    m = METRICS[metric]
    try:
        df = load_hist_daily(metric, tuple(areas), tuple(years), tuple(months), source)
        monthly_all = load_hist_monthly_all(metric, tuple(areas), source)
    except Exception as e:
        st.error(f"Failed to load history: {e}")
        return
    if df.empty:
        status_banner("No rows for that selection.", "warning")
        return

    agg = _aggregate(df, gran)
    a_col = "anomaly" if m["anomaly_kind"] == "diff" else "anomaly_pct"
    a_unit = m["unit"] if m["anomaly_kind"] == "diff" else "%"
    icon = _METRIC_ICON.get(metric, "forecast")
    src_note = HIST_SOURCE_NOTES.get(source, "")
    late = cov[cov["area"].isin(areas) & (cov["first_day"] > pd.Timestamp(f"{min(years_avail)}-02-01"))]
    if not late.empty and source != "Reanalysis":
        src_note += (" · starts later: " if src_note else "starts later: ") + ", ".join(
            f"{area_label(r.area)} {r.first_day:%b %Y}" for r in late.itertuples())

    # --- the selection at a glance: mean over every selected year and month, per country ---
    sel_mean = df.groupby("area").agg(actual=("actual", "mean"), normal=("normal", "mean"))
    sel_mean["anom"] = sel_mean["actual"] - sel_mean["normal"] if a_col == "anomaly" else \
        (sel_mean["actual"] / sel_mean["normal"] - 1) * 100
    label = f"{len(years)} yr × {len(months)} mo mean"
    kpi_row([anomaly_kpi(f"{area_label(a)} · {label}", sel_mean.loc[a, "actual"] if a in sel_mean.index else None,
                         m["unit"], sel_mean.loc[a, "anom"] if a in sel_mean.index else None,
                         anomaly_unit=(f" {m['unit']}" if a_col == "anomaly" else "%"),
                         warm_is_positive=m["warm_is_positive"]) for a in areas])

    # --- the chosen period: one panel per country ---
    what = f"{gran.lower()} anomaly vs normal ({a_unit})" if view == "Anomaly" else f"{gran.lower()} actual vs normal ({m['unit']})"
    sec_header(icon, f"{metric} · {what}", src_note)
    title = ""
    if view == "Anomaly":
        fig = make_period_panels(agg, a_unit, title, "period", a_col, "anomaly", m["warm_is_positive"])
    else:
        fig = make_period_panels(agg, m["unit"], title, "period", "actual", "actual")
    st.plotly_chart(fig, use_container_width=True)
    if view == "Anomaly" and not m["warm_is_positive"]:
        st.caption("Blue = above normal (more supply), red = below normal.")
    if view == "Anomaly" and source == "Volue":
        fb = load_hist_fallback(metric, tuple(areas), source)
        if not fb.empty:
            st.caption("No dated Volue normal for " + ", ".join(f"{area_label(r.area)} until {r.last_day:%Y}" for r in fb.itertuples())
                       + ": the normal there is the day-of-year average of the later years, so anomalies that far back "
                         "partly show how the fleet (or hydro system) has grown since, not only the weather.")

    if gran == "Yearly":
        full = agg.groupby("area")["n_days"].transform("max")
        part = agg[agg["n_days"] < 0.9 * full]
        if not part.empty:
            st.caption("Part-years: " + ", ".join(sorted(f"{p}" for p in part["period"].unique())))
    if gran == "Weekly" and view == "Anomaly":
        st.plotly_chart(make_anomaly_heatmap(
            agg.rename(columns={"week_start": "day"}), a_col, a_unit,
            title=f"{metric} — weekly anomaly by country ({a_unit})"), use_container_width=True)

    # --- every year and month of the record: follows the Show switch ---
    if view == "Anomaly":
        sec_header("table", "Full history · year × month", f"monthly anomaly vs normal ({a_unit}) — every year on record, "
                   "whatever the year and month filters above")
    else:
        sec_header("table", "Full history · year × month", f"monthly mean actual ({m['unit']}) — every year on record; "
                   "the last row of each map is the normal")
    cols = st.columns(2)
    for i, a in enumerate(areas):
        with cols[i % 2]:
            if view == "Anomaly":
                fig = make_year_month_heatmap(monthly_all, a, a_unit, a_col, mode="anomaly",
                                              warm_is_positive=m["warm_is_positive"])
            else:
                fig = make_year_month_heatmap(monthly_all, a, m["unit"], "actual", mode="actual")
            st.plotly_chart(fig, use_container_width=True, key=f"h_hm_{a}_{view}")

    with st.expander("Values — table"):
        piv = agg.pivot_table(index="period", columns="area", values=a_col if view == "Anomaly" else "actual",
                              aggfunc="mean", sort=False)
        piv.columns = [area_label(c) for c in piv.columns]
        st.dataframe(piv.round(2), use_container_width=True)
        st.download_button("Download CSV", agg.drop(columns=["sort"]).to_csv(index=False).encode(),
                           f"history_{metric}_{gran}.csv", "text/csv", key="h_dl")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — ANOMALY MAPS (gold layer)
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_data(ttl=3600, max_entries=16, show_spinner=False)
def _anomaly_map_png(metric: str, years: tuple[int, ...], months: tuple[int, ...]) -> dict | None:
    """The rendered map (griddata + Cartopy, the slow part) as PNG bytes with its
    summary, per selection — None when the selection has no data. Rendered as
    st.pyplot would (dpi 200, tight box)."""
    import matplotlib.pyplot as plt
    df = load_anomaly_map(metric, years, months)
    if df.empty:
        return None
    m = MAP_METRICS[metric]
    title = (f"{metric} anomaly \u2014 {', '.join(MONTH_NAMES[mm - 1] for mm in months)} "
             f"{', '.join(str(y) for y in years)}")
    fig = make_geo_anomaly_map(df, m["unit"], title, m["symmetric"], m["warm_is_positive"])
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    return {"png": buf.getvalue(), "n_points": len(df), "mean_anomaly": float(df["anomaly"].mean())}


def _render_maps():
    """Gridded ERA5 anomaly maps from dna_prod_gold.weather for temperature,
    wind and precipitation. User selects metric, year(s) and month(s); the
    query averages the anomaly per grid point over the selection."""
    from datetime import datetime as _dt
    cur_year = _dt.now().year
    c1, c2, c3 = st.columns([1.4, 2.2, 3])
    with c1:
        metric = st.selectbox("Variable", list(MAP_METRICS.keys()), key="map_metric")
    with c2:
        years = st.multiselect("Years", list(range(cur_year, 1977, -1)), [cur_year], key="map_years")
    with c3:
        months = st.multiselect("Months", list(range(1, 13)),
                                [_dt.now().month],
                                format_func=lambda m: MONTH_NAMES[m - 1], key="map_months")
    if not (years and months):
        st.info("Select at least one year and one month.")
        return

    m = MAP_METRICS[metric]
    with st.spinner("Loading anomaly map..."):
        try:
            res = _anomaly_map_png(metric, tuple(sorted(years)), tuple(sorted(months)))
        except Exception as e:
            st.error(f"Failed to load anomaly map: {e}")
            return
    if res is None:
        st.warning("No data for that selection.")
        return

    st.image(res["png"], use_container_width=True)
    st.caption(f"{res['n_points']:,} grid points \u00b7 mean anomaly {res['mean_anomaly']:+.2f} {m['unit']} "
               f"\u00b7 source: {SBX_SCHEMA}.anomaly_map (ERA5 via gold layer)")


def render_historical():
    st.markdown("#### HISTORICAL & ANALYSIS")
    renders = {"History by country": _render_history, "Anomaly Maps": _render_maps,
               "Teleconnections": render_teleconnections}
    view = view_switch("View", list(renders), "hist_view",
                       {"History by country": ("h_",), "Anomaly Maps": ("map_",), "Teleconnections": ("tc_",)})
    renders[view]()
