"""Chart builders — Power Desk Weather Dashboard.

All charts are Plotly figures in the light desk theme. Color follows the job:
  - provider / area identity  -> fixed categorical hue per entity
  - ensemble spread           -> one hue at stepped opacity (fan)
  - anomaly polarity          -> diverging blue (below) / red (above)
  - scenario identity         -> SCENARIO_COLORS by cluster rank
  - hydro climatology         -> grey history, blue ramp recent years, red current
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

from _config import AREAS, HIST_AREAS, MONTH_NAMES, SPREAD_RATIO_HIGH, SPREAD_RATIO_LOW, WR_COLORS
from _style import (
    PLOTLY_LAYOUT, INK_PRIMARY, INK_SECONDARY, INK_MUTED, BASELINE, GRIDLINE,
    CATEGORICAL, PROVIDER_COLORS, SCENARIO_COLORS, ENS_FAN_ALPHA, SEQ_BLUE,
    DIV_NEG, DIV_POS, DIV_MID, STATUS_WARNING, STATUS_GOOD, STATUS_CRITICAL,
    HYDRO_HIST_GREY, HYDRO_CURRENT_RED, hydro_recent_colours, hex_to_rgba,
    CAT_BLUE, CAT_ORANGE, CAT_RED, CAT_AQUA, CAT_VIOLET, CAT_MAGENTA, CAT_YELLOW, CAT_GREEN,
)

from _config import MAP_EUROPE_BBOX, HYDRO_MAP_EXTENT
from _hydro_quantify import year_label

AREA_COLORS: dict[str, str] = {code: CATEGORICAL[i % len(CATEGORICAL)] for i, code in enumerate(HIST_AREAS)}
RUN_OPACITY = {1: 1.0, 2: 0.55, 3: 0.4, 4: 0.3, 5: 0.22, 6: 0.16}
DIVERGING_SCALE = [[0.0, DIV_NEG], [0.5, DIV_MID], [1.0, DIV_POS]]


def _base_fig(title: str = "", height: int = 400) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(**PLOTLY_LAYOUT, title=dict(text=title, font=dict(size=14)), height=height)
    return fig


def _area_name(code: str) -> str:
    return HIST_AREAS.get(code, code)


# ══════════════════════════════════════════════════════════════════════════════
# FORECAST — values
# ══════════════════════════════════════════════════════════════════════════════

def make_fan_chart(df: pd.DataFrame, area: str, unit: str, color: str = CAT_BLUE,
                   prev_runs: pd.DataFrame | None = None, other_means: pd.DataFrame | None = None,
                   title: str | None = None) -> go.Figure:
    """Ensemble fan for one area: P10-P90 and P25-P75 bands, median, mean, normal,
    earlier runs' means (faded), and other providers' means (their fixed hue)."""
    fig = _base_fig(title or f"{_area_name(area)} — ensemble forecast", height=430)
    d = df.sort_values("day")
    if d.empty:
        return fig

    has_members = d["n_members"].fillna(0).max() > 0
    if has_members:
        fig.add_trace(go.Scatter(x=d["day"], y=d["p90"], mode="lines", line=dict(width=0),
                                 showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=d["day"], y=d["p10"], mode="lines", line=dict(width=0), fill="tonexty",
                                 fillcolor=hex_to_rgba(color, ENS_FAN_ALPHA["outer"]), name="P10–P90",
                                 hovertemplate="P10 %{y:.1f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=d["day"], y=d["p75"], mode="lines", line=dict(width=0),
                                 showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=d["day"], y=d["p25"], mode="lines", line=dict(width=0), fill="tonexty",
                                 fillcolor=hex_to_rgba(color, ENS_FAN_ALPHA["inner"]), name="P25–P75",
                                 hovertemplate="P25 %{y:.1f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=d["day"], y=d["p50"], mode="lines", name="Median",
                                 line=dict(color=color, width=1.5, dash="dot"),
                                 hovertemplate="Median %{y:.1f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=d["day"], y=d["ens_mean"], mode="lines", name="Ensemble mean (Volue)",
                             line=dict(color=color, width=2.5),
                             hovertemplate="Mean %{y:.1f}<extra></extra>"))
    if d["normal"].notna().any():
        fig.add_trace(go.Scatter(x=d["day"], y=d["normal"], mode="lines", name="Normal",
                                 line=dict(color=INK_PRIMARY, width=1.8, dash="dash"),
                                 hovertemplate="Normal %{y:.1f}<extra></extra>"))

    if prev_runs is not None and not prev_runs.empty:
        for i, (rank, rdf) in enumerate(prev_runs.sort_values("run_rank").groupby("run_rank")):
            rdf = rdf.sort_values("day")
            fig.add_trace(go.Scatter(x=rdf["day"], y=rdf["ens_mean"], mode="lines",
                                     name="Earlier runs", legendgroup="prev", showlegend=i == 0,
                                     line=dict(color=INK_MUTED, width=1.2),
                                     opacity=RUN_OPACITY.get(int(rank), 0.15),
                                     hovertemplate=f"{rdf['run_label'].iloc[0]} %{{y:.1f}}<extra></extra>"))

    if other_means is not None and not other_means.empty:
        for fam, odf in other_means.groupby("model_family"):
            odf = odf.sort_values("day")
            fig.add_trace(go.Scatter(x=odf["day"], y=odf["ens_mean"], mode="lines+markers", name=f"{fam} mean",
                                     line=dict(color=PROVIDER_COLORS.get(fam, INK_MUTED), width=1.6),
                                     marker=dict(size=5),
                                     hovertemplate=f"{fam} %{{y:.1f}}<extra></extra>"))

    fig.update_yaxes(title_text=unit)
    # the legend sits under the axis, never over the fan: compact, no box, room kept for it
    fig.update_layout(margin=dict(l=50, r=12, t=46, b=118),
                      legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="left", x=0,
                                  bgcolor="rgba(0,0,0,0)", borderwidth=0, font=dict(size=10), itemwidth=30,
                                  tracegroupgap=0))
    return fig


def make_anomaly_heatmap(df: pd.DataFrame, value_col: str = "anomaly", unit: str = "°C",
                         title: str = "Daily anomaly vs normal — all selected countries",
                         symmetric: bool = True) -> go.Figure:
    """Area × day heatmap of ensemble-mean anomaly. Diverging blue/red, zero at grey."""
    if df.empty:
        return _base_fig(title, height=300)
    piv = df.pivot_table(index="area", columns="day", values=value_col, aggfunc="mean")
    piv = piv.reindex([a for a in HIST_AREAS if a in piv.index])
    z = piv.values.astype(float)
    lim = float(np.nanmax(np.abs(z))) if np.isfinite(z).any() else 1.0
    lim = max(lim, 0.1)
    fig = go.Figure(go.Heatmap(
        z=z, x=piv.columns, y=[_area_name(a) for a in piv.index],
        colorscale=DIVERGING_SCALE, zmid=0, zmin=-lim if symmetric else None, zmax=lim if symmetric else None,
        colorbar=dict(title=unit, thickness=12, len=0.9),
        hovertemplate="%{y} · %{x|%a %d %b}<br>%{z:+.1f} " + unit + "<extra></extra>",
        xgap=2, ygap=2,
    ))
    fig.update_layout(**PLOTLY_LAYOUT, title=dict(text=title, font=dict(size=14)),
                      height=max(260, 40 + 28 * len(piv.index)))
    fig.update_layout(hovermode="closest")
    fig.update_yaxes(autorange="reversed")
    return fig


def make_multi_area_lines(df: pd.DataFrame, value_col: str, unit: str, title: str,
                          areas: list[str]) -> go.Figure:
    """One line per country (fixed hue per country) — mean anomaly by day."""
    fig = _base_fig(title, height=360)
    for a in areas:
        adf = df[df["area"] == a].sort_values("day")
        if adf.empty:
            continue
        fig.add_trace(go.Scatter(x=adf["day"], y=adf[value_col], mode="lines", name=_area_name(a),
                                 line=dict(color=AREA_COLORS.get(a, INK_MUTED), width=2),
                                 hovertemplate=f"{_area_name(a)} %{{y:+.1f}}<extra></extra>"))
    fig.add_hline(y=0, line_color=BASELINE, line_width=1.2)
    fig.update_yaxes(title_text=unit)
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# HISTORICAL — gridded anomaly maps
# ══════════════════════════════════════════════════════════════════════════════

_MPL_STYLE = {
    'figure.facecolor': '#fafaf8',
    'axes.facecolor':   '#ffffff',
    'text.color':       INK_PRIMARY,
    'axes.labelcolor':  INK_SECONDARY,
    'xtick.color':      INK_MUTED,
    'ytick.color':      INK_MUTED,
    'axes.titlecolor':  INK_PRIMARY,
    'axes.edgecolor':   GRIDLINE,
    'grid.color':       GRIDLINE,
    'axes.titlesize':   13,
    'font.family':      'sans-serif',
}
_LAND_COLOR  = '#e2e8f0'
_OCEAN_COLOR = '#dbeafe'
_COAST_COLOR = '#475569'
_BORDER_CLR  = '#94a3b8'


def make_geo_anomaly_map(df: pd.DataFrame, unit: str, title: str,
                         symmetric: bool = True, warm_is_positive: bool = True):
    """Smooth contourf anomaly map over Europe — matplotlib + cartopy,
    same style as the coal desk weather app (country outlines, ocean mask,
    filled contours).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.interpolate import griddata

    bb = MAP_EUROPE_BBOX
    if df.empty:
        fig_mpl, ax = plt.subplots(figsize=(12, 7))
        ax.set_title(title)
        return fig_mpl

    z = df["anomaly"].values.astype(float)
    lim = float(np.nanmax(np.abs(z))) if np.isfinite(z).any() else 1.0
    lim = max(lim, 0.5)
    cmap = "RdBu_r" if warm_is_positive else "RdBu"
    levels = np.linspace(-lim, lim, 21)

    # Build regular grid and interpolate
    lats_raw, lons_raw = df["latitude"].values, df["longitude"].values
    lon_fine = np.arange(bb["lon_min"], bb["lon_max"] + 0.01, 0.25)
    lat_fine = np.arange(bb["lat_min"], bb["lat_max"] + 0.01, 0.25)
    lon_grid, lat_grid = np.meshgrid(lon_fine, lat_fine)
    z_grid = griddata((lons_raw, lats_raw), z, (lon_grid, lat_grid), method="cubic")

    try:
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
        has_cartopy = True
    except ImportError:
        has_cartopy = False

    with plt.rc_context(_MPL_STYLE):
        if has_cartopy:
            fig_mpl, ax = plt.subplots(
                1, 1, figsize=(12, 7),
                subplot_kw={"projection": ccrs.PlateCarree()},
            )
            ax.set_facecolor(_OCEAN_COLOR)
            ax.set_extent(
                [bb["lon_min"], bb["lon_max"], bb["lat_min"], bb["lat_max"]],
                crs=ccrs.PlateCarree(),
            )
            ax.add_feature(cfeature.OCEAN, color=_OCEAN_COLOR, zorder=0)
            ax.add_feature(cfeature.LAND,  color=_LAND_COLOR,  zorder=0)
            ax.add_feature(cfeature.BORDERS, linewidth=0.5,
                           edgecolor=_BORDER_CLR, zorder=2)
            ax.coastlines(linewidth=0.8, color=_COAST_COLOR, zorder=2)
            cf = ax.contourf(
                lon_grid, lat_grid, z_grid, levels=levels,
                cmap=cmap, extend="both",
                transform=ccrs.PlateCarree(), zorder=1,
            )
            gl = ax.gridlines(draw_labels=True, linewidth=0.4,
                              color="#e2e8f0", alpha=0.9)
            gl.top_labels = False
            gl.right_labels = False
            gl.xlabel_style = {"color": INK_MUTED, "size": 7}
            gl.ylabel_style = {"color": INK_MUTED, "size": 7}
        else:
            fig_mpl, ax = plt.subplots(1, 1, figsize=(12, 7))
            cf = ax.contourf(lon_grid, lat_grid, z_grid, levels=levels,
                             cmap=cmap, extend="both")
            ax.set_xlim(bb["lon_min"], bb["lon_max"])
            ax.set_ylim(bb["lat_min"], bb["lat_max"])
            ax.set_xlabel("Longitude")
            ax.set_ylabel("Latitude")

        cbar = fig_mpl.colorbar(cf, ax=ax, orientation="horizontal",
                                pad=0.06, fraction=0.046, label=f"Anomaly ({unit})")
        cbar.ax.xaxis.label.set_color(INK_SECONDARY)
        cbar.ax.tick_params(labelsize=7, colors=INK_MUTED)
        cbar.outline.set_edgecolor(GRIDLINE)
        ax.set_title(title, pad=8, fontsize=13, fontweight="bold")
        plt.tight_layout()
    return fig_mpl


# ══════════════════════════════════════════════════════════════════════════════
# FORECAST — uncertainty
# ══════════════════════════════════════════════════════════════════════════════

def make_spread_vs_normal_chart(cur: pd.DataFrame, clim: pd.DataFrame, area: str, unit: str) -> go.Figure:
    """Today's ensemble spread (std across members) per lead day against the
    climatological spread for that lead day (mean and P25-P75 band)."""
    fig = _base_fig(f"{_area_name(area)} — ensemble spread vs normal spread by lead day", height=340)
    c = clim.sort_values("lead_day")
    if not c.empty:
        fig.add_trace(go.Scatter(x=c["lead_day"], y=c["spread_std_p75"], mode="lines", line=dict(width=0),
                                 showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=c["lead_day"], y=c["spread_std_p25"], mode="lines", line=dict(width=0),
                                 fill="tonexty", fillcolor=hex_to_rgba(INK_MUTED, 0.18),
                                 name="Normal spread P25–P75", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=c["lead_day"], y=c["spread_std_mean"], mode="lines", name="Normal spread (mean)",
                                 line=dict(color=INK_PRIMARY, width=1.8, dash="dash"),
                                 hovertemplate="normal σ %{y:.2f}<extra></extra>"))
    d = cur.sort_values("lead_day")
    if not d.empty:
        fig.add_trace(go.Scatter(x=d["lead_day"], y=d["spread_std"], mode="lines+markers", name="This run's spread",
                                 line=dict(color=CAT_ORANGE, width=2.5), marker=dict(size=7),
                                 hovertemplate="lead %{x} · σ %{y:.2f}<extra></extra>"))
    fig.update_xaxes(title_text="Lead day", dtick=1)
    fig.update_yaxes(title_text=f"σ across members ({unit})", rangemode="tozero")
    return fig


def make_spread_ratio_heatmap(ratio: pd.DataFrame, title: str = "Spread ratio: this run / normal spread") -> go.Figure:
    """Area × lead-day heatmap of spread ratio; 1 = normal, >1.3 unusually uncertain."""
    if ratio.empty:
        return _base_fig(title, height=300)
    piv = ratio.pivot_table(index="area", columns="lead_day", values="ratio", aggfunc="mean")
    piv = piv.reindex([a for a in HIST_AREAS if a in piv.index])
    fig = go.Figure(go.Heatmap(
        z=piv.values, x=piv.columns, y=[_area_name(a) for a in piv.index],
        colorscale=[[0.0, DIV_NEG], [0.5, DIV_MID], [1.0, DIV_POS]], zmid=1.0, zmin=0.4, zmax=1.6,
        colorbar=dict(title="ratio", thickness=12, len=0.9),
        hovertemplate="%{y} · lead %{x}<br>%{z:.2f}× normal<extra></extra>", xgap=2, ygap=2,
    ))
    fig.update_layout(**PLOTLY_LAYOUT, title=dict(text=title, font=dict(size=14)),
                      height=max(260, 40 + 28 * len(piv.index)))
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(title_text="Lead day", dtick=1)
    fig.update_yaxes(autorange="reversed")
    return fig


def make_member_distribution(members: pd.DataFrame, area: str, unit: str, normal: float | None,
                             day_label: str) -> go.Figure:
    """Histogram of member values for one country/day, with the normal marked."""
    fig = _base_fig(f"{_area_name(area)} — member distribution, {day_label}", height=300)
    if members.empty:
        return fig
    fig.add_trace(go.Histogram(x=members["value"], nbinsx=15, marker_color=hex_to_rgba(CAT_BLUE, 0.6),
                               marker_line=dict(color="#ffffff", width=1), name="Members",
                               hovertemplate="%{x} · %{y} members<extra></extra>"))
    mean = float(members["value"].mean())
    fig.add_vline(x=mean, line_color=CAT_BLUE, line_width=2, annotation_text=f"mean {mean:.1f}",
                  annotation_position="top right")
    if normal is not None and not np.isnan(normal):
        fig.add_vline(x=normal, line_color=INK_PRIMARY, line_dash="dash", line_width=1.6,
                      annotation_text=f"normal {normal:.1f}", annotation_position="top left")
    fig.update_layout(hovermode="closest", bargap=0.04)
    fig.update_xaxes(title_text=unit)
    fig.update_yaxes(title_text="members")
    return fig


def make_member_strips(members: pd.DataFrame, area: str, unit: str) -> go.Figure:
    """Box per day of member values for one country — the day-by-day distribution."""
    fig = _base_fig(f"{_area_name(area)} — daily member distribution", height=360)
    if members.empty:
        return fig
    d = members.sort_values("day")
    fig.add_trace(go.Box(x=d["day"], y=d["value"], name="Members", marker_color=CAT_BLUE,
                         line=dict(width=1.4), fillcolor=hex_to_rgba(CAT_BLUE, 0.25), boxpoints="outliers",
                         marker=dict(size=4, opacity=0.6)))
    if "normal" in d.columns and d["normal"].notna().any():
        nrm = d.groupby("day")["normal"].mean().reset_index()
        fig.add_trace(go.Scatter(x=nrm["day"], y=nrm["normal"], mode="lines", name="Normal",
                                 line=dict(color=INK_PRIMARY, width=1.8, dash="dash")))
    fig.update_layout(hovermode="closest")
    fig.update_yaxes(title_text=unit)
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# FORECAST — scenarios
# ══════════════════════════════════════════════════════════════════════════════

def scenario_color(scenario: int) -> str:
    if int(scenario) == 0:
        return INK_MUTED
    return SCENARIO_COLORS[(int(scenario) - 1) % len(SCENARIO_COLORS)]


def make_scenario_lines(summary: pd.DataFrame, area: str, unit: str, value_label: str,
                        members_tagged: pd.DataFrame | None = None) -> go.Figure:
    """Per-scenario mean path for one country (with member spaghetti faded behind),
    the full-ensemble mean in ink and the normal dashed."""
    fig = _base_fig(f"{_area_name(area)} — {value_label} by scenario", height=380)
    s = summary[summary["area"] == area].sort_values("day")
    if s.empty:
        return fig
    if members_tagged is not None and not members_tagged.empty:
        m = members_tagged[members_tagged["area"] == area]
        for (scen, mem), g in m.groupby(["scenario", "member_id"]):
            g = g.sort_values("day")
            fig.add_trace(go.Scatter(x=g["day"], y=g["value"], mode="lines", showlegend=False, hoverinfo="skip",
                                     line=dict(color=scenario_color(scen), width=0.7), opacity=0.25))
    for scen, g in s.groupby("scenario"):
        g = g.sort_values("day")
        name = "Other" if scen == 0 else f"Scenario {scen}"
        fig.add_trace(go.Scatter(x=g["day"], y=g["mean"], mode="lines", name=f"{name} (n={int(g['n'].iloc[0])})",
                                 line=dict(color=scenario_color(scen), width=2.6),
                                 hovertemplate=f"{name} %{{y:.1f}}<extra></extra>"))
    ens = s.drop_duplicates("day").sort_values("day")
    fig.add_trace(go.Scatter(x=ens["day"], y=ens["ens_mean"], mode="lines", name="Ensemble mean",
                             line=dict(color=INK_PRIMARY, width=1.8)))
    if "normal" in ens.columns and ens["normal"].notna().any():
        fig.add_trace(go.Scatter(x=ens["day"], y=ens["normal"], mode="lines", name="Normal",
                                 line=dict(color=INK_PRIMARY, width=1.4, dash="dash")))
    fig.update_yaxes(title_text=unit)
    return fig


def make_scenario_table_heatmap(table: pd.DataFrame, unit: str, title: str) -> go.Figure:
    """Scenario × country heatmap of horizon-mean anomaly."""
    if table.empty:
        return _base_fig(title, height=240)
    z = table.values.astype(float)
    lim = max(float(np.nanmax(np.abs(z))), 0.1)
    fig = go.Figure(go.Heatmap(
        z=z, x=[_area_name(a) for a in table.columns], y=list(table.index),
        colorscale=DIVERGING_SCALE, zmid=0, zmin=-lim, zmax=lim,
        text=[[f"{v:+.1f}" for v in row] for row in z], texttemplate="%{text}",
        textfont=dict(size=11, color=INK_PRIMARY),
        colorbar=dict(title=unit, thickness=12), xgap=2, ygap=2,
        hovertemplate="%{y} · %{x}<br>%{z:+.2f} " + unit + "<extra></extra>",
    ))
    fig.update_layout(**PLOTLY_LAYOUT, title=dict(text=title, font=dict(size=14)),
                      height=max(220, 80 + 40 * len(table.index)))
    fig.update_layout(hovermode="closest")
    return fig


def make_scenario_temperature_maps(maps: pd.DataFrame, titles: dict[int, str], scen_ids: list[int],
                                   bbox: dict | None = None, unit: str = "°C"):
    """The scenarios side by side as temperature patterns: each one's weekly-mean 2 m
    temperature departure from the ensemble mean on the scenario grid, filled contours
    on one shared symmetric scale (red = milder than the ensemble, blue = colder), with
    coastlines and borders — matplotlib + cartopy as the Anomaly Maps."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ids = [s for s in scen_ids if s != 0 and not maps[maps["scenario"] == s].empty]
    n = max(1, len(ids))
    z_all = maps["anomaly"].values.astype(float) if not maps.empty else np.array([0.0])
    lim = float(np.nanmax(np.abs(z_all))) if np.isfinite(z_all).any() else 1.0
    lim = max(float(np.ceil(lim * 2) / 2), 1.0)
    levels = np.linspace(-lim, lim, 21)
    try:
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
        has_cartopy = True
    except ImportError:
        has_cartopy = False
    with plt.rc_context(_MPL_STYLE):
        fig, axes = plt.subplots(1, n, figsize=(5.6 * n, 4.8),
                                 subplot_kw={"projection": ccrs.PlateCarree()} if has_cartopy else {})
        axes = np.atleast_1d(axes)
        cf = None
        for ax, s in zip(axes, ids):
            d = maps[maps["scenario"] == s]
            piv = d.pivot_table(index="latitude", columns="longitude", values="anomaly")
            lon, lat = piv.columns.values.astype(float), piv.index.values.astype(float)
            z = piv.values.astype(float)
            if has_cartopy:
                if bbox:
                    ax.set_extent([bbox["lon_min"], bbox["lon_max"], bbox["lat_min"], bbox["lat_max"]], crs=ccrs.PlateCarree())
                ax.add_feature(cfeature.OCEAN, color=_OCEAN_COLOR, zorder=0)
                ax.add_feature(cfeature.LAND, color=_LAND_COLOR, zorder=0)
                cf = ax.contourf(lon, lat, z, levels=levels, cmap="RdBu_r", extend="both", alpha=0.9,
                                 transform=ccrs.PlateCarree(), zorder=1)
                ax.add_feature(cfeature.BORDERS, linewidth=0.4, edgecolor=_BORDER_CLR, zorder=3)
                ax.coastlines(linewidth=0.7, color=_COAST_COLOR, zorder=3)
                gl = ax.gridlines(draw_labels=True, linewidth=0.3, color=GRIDLINE, alpha=0.9)
                gl.top_labels = False
                gl.right_labels = False
                gl.xlabel_style = {"color": INK_MUTED, "size": 7}
                gl.ylabel_style = {"color": INK_MUTED, "size": 7}
            else:
                cf = ax.contourf(lon, lat, z, levels=levels, cmap="RdBu_r", extend="both")
                ax.set_xlabel("Longitude")
                ax.set_ylabel("Latitude")
            ax.set_title(titles.get(s, f"Scenario {s}"), fontsize=10, fontweight="bold", pad=6,
                         color=SCENARIO_COLORS[(int(s) - 1) % len(SCENARIO_COLORS)])
        for ax in axes[len(ids):]:
            ax.set_visible(False)
        if cf is not None:
            cbar = fig.colorbar(cf, ax=list(axes[:len(ids)]), orientation="horizontal", pad=0.08, fraction=0.04,
                                label=f"2 m temperature, weekly mean, departure from the ensemble mean ({unit})")
            cbar.ax.xaxis.label.set_color(INK_SECONDARY)
            cbar.ax.tick_params(labelsize=7, colors=INK_MUTED)
            cbar.outline.set_edgecolor(GRIDLINE)
    return fig


def make_country_scenario_panel(summaries: dict[str, pd.DataFrame], area: str, units: dict[str, str],
                                weeks: list[pd.Timestamp] | None = None, height: int = 320) -> go.Figure:
    """One country, three panels side by side (Temperature | Wind | Solar): each scenario's
    daily mean path in its fixed hue, the full-ensemble mean in ink, the normal dashed, and
    Monday gridlines so the trading weeks are visible."""
    from plotly.subplots import make_subplots
    metrics = [m for m in ("Temperature", "Wind", "Solar") if m in summaries]
    fig = make_subplots(rows=1, cols=max(1, len(metrics)), subplot_titles=[f"{m} ({units.get(m, '')})" for m in metrics],
                        horizontal_spacing=0.06)
    shown_legend: set = set()
    for i, m in enumerate(metrics, start=1):
        s = summaries[m]
        s = s[s["area"] == area].sort_values("day") if not s.empty else s
        if s.empty:
            continue
        for scen, g in s.groupby("scenario"):
            name = "Other" if scen == 0 else f"Scenario {scen}"
            fig.add_trace(go.Scatter(x=g["day"], y=g["mean"], mode="lines", name=name,
                                     line=dict(color=scenario_color(scen), width=2.6),
                                     legendgroup=name, showlegend=name not in shown_legend,
                                     hovertemplate=f"{name} %{{y:.1f}}<extra></extra>"), row=1, col=i)
            shown_legend.add(name)
        ens = s.drop_duplicates("day").sort_values("day")
        fig.add_trace(go.Scatter(x=ens["day"], y=ens["ens_mean"], mode="lines", name="Ensemble mean",
                                 line=dict(color=INK_PRIMARY, width=1.6), legendgroup="ens",
                                 showlegend="ens" not in shown_legend), row=1, col=i)
        shown_legend.add("ens")
        if "normal" in ens.columns and ens["normal"].notna().any():
            fig.add_trace(go.Scatter(x=ens["day"], y=ens["normal"], mode="lines", name="Normal",
                                     line=dict(color=INK_PRIMARY, width=1.3, dash="dash"), legendgroup="nrm",
                                     showlegend="nrm" not in shown_legend), row=1, col=i)
            shown_legend.add("nrm")
        for w in weeks or []:
            fig.add_vline(x=pd.Timestamp(w), line_color=BASELINE, line_width=1, line_dash="dot", row=1, col=i)
    layout = dict(PLOTLY_LAYOUT)
    layout["legend"] = dict(layout["legend"], y=-0.28)
    fig.update_layout(**layout, title=dict(text=f"{_area_name(area)} — scenarios side by side", font=dict(size=14)),
                      height=height)
    for ann in fig.layout.annotations:
        ann.font.size = 12
    return fig


def make_model_compare_chart(df: pd.DataFrame, unit: str, title: str, model_colors: dict[str, str]) -> go.Figure:
    """Grouped bars: one group per region, one bar per model — the 'confront the models' view."""
    fig = _base_fig(title, height=340)
    if df.empty:
        return fig
    for model, g in df.groupby("model", sort=False):
        fig.add_trace(go.Bar(x=g["region"], y=g["value"], name=model, marker_color=model_colors.get(model, INK_MUTED),
                             marker_line_width=0, hovertemplate=f"{model} · %{{x}}<br>%{{y:.1f}} {unit}<extra></extra>"))
    if "normal" in df.columns and df["normal"].notna().any():
        n = df.drop_duplicates("region")
        fig.add_trace(go.Scatter(x=n["region"], y=n["normal"], mode="markers", name="Normal",
                                 marker=dict(symbol="line-ew-open", size=26, color=INK_PRIMARY, line=dict(width=2)),
                                 hovertemplate="normal %{y:.1f}<extra></extra>"))
    fig.update_layout(barmode="group", bargap=0.2, bargroupgap=0.05, hovermode="closest")
    fig.update_yaxes(title_text=unit)
    return fig


def make_silhouette_chart(sil_by_k: dict[int, float], chosen_k: int) -> go.Figure:
    fig = _base_fig("Cluster count selection (silhouette)", height=220)
    if not sil_by_k:
        return fig
    ks = sorted(sil_by_k)
    fig.add_trace(go.Bar(x=[str(k) for k in ks], y=[sil_by_k[k] for k in ks],
                         marker_color=[CAT_BLUE if k == chosen_k else hex_to_rgba(INK_MUTED, 0.5) for k in ks],
                         hovertemplate="k=%{x} · silhouette %{y:.3f}<extra></extra>", showlegend=False))
    fig.update_layout(hovermode="closest", bargap=0.3)
    fig.update_xaxes(title_text="k")
    fig.update_yaxes(title_text="silhouette", rangemode="tozero")
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# HISTORICAL
# ══════════════════════════════════════════════════════════════════════════════

def _decimals(vals: np.ndarray) -> int:
    """Decimals for a heatmap's cell text: enough to tell the cells apart, no more."""
    v = np.abs(vals[np.isfinite(vals)])
    top = float(v.max()) if v.size else 1.0
    return 0 if top >= 100 else 1 if top >= 10 else 2 if top >= 1 else 3


# one hue, light enough for dark cell text — the cells carry their number
ACTUAL_SCALE = [[0.0, "#f4f8fd"], [0.5, "#bcd7f7"], [1.0, "#5598e7"]]


def make_year_month_heatmap(monthly: pd.DataFrame, area: str, unit: str, value_col: str = "anomaly",
                            title: str | None = None, mode: str = "anomaly",
                            warm_is_positive: bool | None = None) -> go.Figure:
    """Year × month heatmap for one country.

    mode "anomaly": `value_col` on the diverging scale, zero in the middle. warm_is_positive False
    (wind, solar, precipitation: more is more supply) turns the colours round, blue = above normal,
    as everywhere else in the app; None keeps the temperature-style colouring (red = above).
    mode "actual": the monthly mean actual (`value_col`) on one hue, and the normal — its mean over
    the years — as the last row, so each cell can be read against it.
    """
    name = _area_name(area)
    m = monthly[monthly["area"] == area]
    if title is None:
        title = (f"{name} — monthly anomaly vs normal" if mode == "anomaly"
                 else f"{name} — monthly mean, normal in the last row")
    if m.empty:
        return _base_fig(title, height=300)
    piv = m.pivot_table(index="year", columns="month", values=value_col, aggfunc="mean").reindex(columns=range(1, 13))
    labels = [str(int(y)) for y in piv.index]
    z = piv.values.astype(float)
    if mode == "actual":
        if "normal" in m.columns:
            nrm = m.groupby("month")["normal"].mean().reindex(range(1, 13)).values.astype(float)
            z = np.vstack([z, nrm])
            labels = labels + ["normal"]
        finite = z[np.isfinite(z)]
        zmin, zmax = (float(finite.min()), float(finite.max())) if finite.size else (0.0, 1.0)
        scale, zmid, hover = ACTUAL_SCALE, None, "%{y} %{x}<br>%{z:.3f} " + unit + "<extra></extra>"
    else:
        lim = max(float(np.nanmax(np.abs(z[np.isfinite(z)]))) if np.isfinite(z).any() else 1.0, 0.1)
        zmin, zmax, zmid = -lim, lim, 0
        scale = DIVERGING_SCALE if warm_is_positive in (None, True) else [[0.0, DIV_POS], [0.5, DIV_MID], [1.0, DIV_NEG]]
        hover = "%{y} %{x}<br>%{z:+.2f} " + unit + "<extra></extra>"
    d, sign = _decimals(z), ("+" if mode != "actual" else "")
    text = [[("" if not np.isfinite(v) else f"{v:{sign}.{d}f}") for v in row] for row in z]
    fig = go.Figure(go.Heatmap(
        z=z, x=MONTH_NAMES, y=labels, colorscale=scale, zmid=zmid, zmin=zmin, zmax=zmax,
        text=text, texttemplate="%{text}", textfont=dict(size=10, color=INK_PRIMARY),
        colorbar=dict(title=unit, thickness=12), xgap=2, ygap=2, hovertemplate=hover,
    ))
    fig.update_layout(**PLOTLY_LAYOUT, title=dict(text=title, font=dict(size=14)),
                      height=max(280, 70 + 24 * len(labels)))
    fig.update_layout(hovermode="closest")
    # every year gets its label (the axis skips alternate rows when they are close)
    fig.update_yaxes(type="category", categoryorder="array", categoryarray=labels, autorange="reversed",
                     tickmode="linear", dtick=1)
    return fig


def make_period_panels(agg: pd.DataFrame, unit: str, title: str, x_col: str, value_col: str, view: str,
                       warm_is_positive: bool = True) -> go.Figure:
    """One panel per country on a shared time axis — each country reads on its own scale.

    view "anomaly": bars of `value_col` from zero, coloured by sign on the app's diverging pair
    (blue = above normal for wind, solar and precipitation, red = above for temperature).
    view "actual": the actual as a line with the normal dashed beneath it.
    """
    from plotly.subplots import make_subplots
    if agg.empty:
        return _base_fig(title, height=300)
    present = set(agg["area"])
    areas = [a for a in HIST_AREAS if a in present] + sorted(present - set(HIST_AREAS))
    n = len(areas)
    labels = _chronological(agg, x_col)
    step = max(1, int(np.ceil(len(labels) / 14)))
    key = "sort" if "sort" in agg.columns else x_col
    fig = make_subplots(rows=n, cols=1, shared_xaxes=True, vertical_spacing=0 if n == 1 else min(0.07, 0.6 / (n - 1)))
    up, down = (DIV_POS, DIV_NEG) if warm_is_positive else (DIV_NEG, DIV_POS)
    for i, a in enumerate(areas, 1):
        g = agg[agg["area"] == a].sort_values(key)
        x = g[x_col].astype(str)
        if view == "anomaly":
            y = g[value_col]
            fig.add_trace(go.Bar(x=x, y=y, marker_color=[up if v > 0 else down for v in y], marker_line_width=0,
                                 showlegend=False,
                                 hovertemplate=f"{_area_name(a)} · %{{x}}<br>%{{y:+.2f}} {unit}<extra></extra>"), row=i, col=1)
            fig.add_hline(y=0, line_color=BASELINE, line_width=1, row=i, col=1)
        else:
            fig.add_trace(go.Scatter(x=x, y=g[value_col], mode="lines+markers", name="actual", showlegend=i == 1,
                                     line=dict(color=CAT_BLUE, width=2), marker=dict(size=4),
                                     hovertemplate=f"{_area_name(a)} · %{{x}}<br>actual %{{y:.2f}} {unit}<extra></extra>"),
                          row=i, col=1)
            if "normal" in g.columns:
                fig.add_trace(go.Scatter(x=x, y=g["normal"], mode="lines", name="normal", showlegend=i == 1,
                                         line=dict(color=INK_MUTED, width=1.4, dash="dash"),
                                         hovertemplate=f"{_area_name(a)} · %{{x}}<br>normal %{{y:.2f}} {unit}<extra></extra>"),
                              row=i, col=1)
        ax = "" if i == 1 else str(i)
        fig.add_annotation(text=f"<b>{_area_name(a)}</b>", xref=f"x{ax} domain", yref=f"y{ax} domain", x=0.0, y=1.0,
                           xanchor="left", yanchor="bottom", showarrow=False, font=dict(size=12, color=INK_PRIMARY))
    fig.update_layout(**{k: v for k, v in PLOTLY_LAYOUT.items() if k not in ("xaxis", "yaxis", "margin", "legend", "hovermode")},
                      title=dict(text=title, font=dict(size=14)), height=max(300, 100 + 130 * n),
                      margin=dict(l=55, r=20, t=50, b=60), hovermode="closest",
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1, bgcolor="rgba(0,0,0,0)"))
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=labels, gridcolor=GRIDLINE, linecolor=GRIDLINE)
    fig.update_xaxes(tickmode="array", tickvals=labels[::step], tickangle=-45, tickfont=dict(color=INK_MUTED, size=11),
                     row=n, col=1)
    fig.update_yaxes(gridcolor=GRIDLINE, zerolinecolor=BASELINE, linecolor=GRIDLINE,
                     tickfont=dict(color=INK_MUTED, size=10), title_text=None)
    if view == "anomaly":
        fig.update_yaxes(ticksuffix=" %" if unit == "%" else "")
    return fig


def _chronological(agg: pd.DataFrame, x_col: str) -> list[str]:
    """The x labels of `agg` in time order (by its `sort` column when it has one), each once."""
    d = agg.sort_values("sort") if "sort" in agg.columns else agg.sort_values(x_col)
    return list(dict.fromkeys(d[x_col].astype(str)))


# ══════════════════════════════════════════════════════════════════════════════
# TELECONNECTIONS
# ══════════════════════════════════════════════════════════════════════════════
# Colour: correlation / anomaly sign uses the diverging pair (blue negative, red
# positive); the phase of an index is an identity, not a polarity, so its classes
# get categorical hues (Low aqua, Neutral grey, High orange).

PHASE_COLORS = {"Low": CAT_AQUA, "Neutral": HYDRO_HIST_GREY, "High": CAT_ORANGE,
                "Regime": CAT_VIOLET, "Analogues": CAT_VIOLET, "Rest": HYDRO_HIST_GREY}


def _stars(p: float) -> str:
    return "" if not np.isfinite(p) else ("**" if p < 0.01 else "*" if p < 0.05 else "")


def make_corr_heatmap(r: np.ndarray, p: np.ndarray, n: np.ndarray, x_labels: list[str], y_labels: list[str],
                      title: str, height: int | None = None, xtitle: str = "") -> go.Figure:
    """Correlation grid, −1…+1 on the diverging scale, r in each cell, * p<0.05 and ** p<0.01
    (against zero, per cell — with this many cells a few stars are chance, the tab's caption
    says so). Hover adds the number of years behind the cell."""
    r = np.asarray(r, dtype=float)
    lim = max(0.5, float(np.nanmax(np.abs(r))) if np.isfinite(r).any() else 0.5)
    lim = min(1.0, np.ceil(lim * 10) / 10)
    text = [[("" if not np.isfinite(v) else f"{v:+.2f}{_stars(pv)}") for v, pv in zip(rv, pr)] for rv, pr in zip(r, p)]
    fig = go.Figure(go.Heatmap(
        z=r, x=x_labels, y=y_labels, colorscale=DIVERGING_SCALE, zmid=0, zmin=-lim, zmax=lim,
        text=text, texttemplate="%{text}", textfont=dict(size=10, color=INK_PRIMARY),
        customdata=np.asarray(n), xgap=2, ygap=2, colorbar=dict(title="r", thickness=12),
        hovertemplate="%{y} · %{x}<br>r = %{z:+.2f} over %{customdata} years<extra></extra>",
    ))
    fig.update_layout(**PLOTLY_LAYOUT, title=dict(text=title, font=dict(size=14)),
                      height=height or max(260, 110 + 30 * len(y_labels)))
    fig.update_layout(hovermode="closest")
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(side="top", title_text=xtitle)
    return fig


def make_index_period_bars(z: pd.Series, label: str, thr: float, years_marked: list[int] | None = None) -> go.Figure:
    """One bar per year: the index (z-score) in the selected period, red above / blue below
    zero, dotted lines at ±thr; `years_marked` (analogues, regime years) get a dot."""
    fig = _base_fig(f"{label} — z-score of the selected period, by year", height=300)
    z = z.dropna()
    if z.empty:
        return fig
    fig.add_trace(go.Bar(x=[str(int(y)) for y in z.index], y=z.values,
                         marker_color=[DIV_POS if v >= 0 else DIV_NEG for v in z.values],
                         marker_line_width=0, hovertemplate="%{x}: %{y:+.2f} σ<extra></extra>", showlegend=False))
    marked = [y for y in (years_marked or []) if y in z.index]
    if marked:   # a trace, not annotations: year-like strings on a category axis are read as positions
        fig.add_trace(go.Scatter(x=[str(int(y)) for y in marked], y=[float(z[y]) + (0.12 if z[y] >= 0 else -0.12) for y in marked],
                                 mode="markers", marker=dict(size=8, color=CAT_ORANGE), showlegend=False, hoverinfo="skip"))
    for t in (thr, -thr):
        fig.add_hline(y=t, line_dash="dot", line_color=INK_MUTED, line_width=1)
    fig.add_hline(y=0, line_color=BASELINE, line_width=1.2)
    fig.update_yaxes(title_text="σ")
    fig.update_xaxes(type="category", tickangle=-60)
    return fig


def make_index_recent_chart(recent: pd.DataFrame, names: list[str]) -> go.Figure:
    """The last weeks of the selected indices, daily, one line each (identity hues)."""
    fig = _base_fig("Selected indices — last 45 days (daily, native units)", height=300)
    for i, n in enumerate(names):
        d = recent[recent["index_name"] == n].sort_values("date")
        if d.empty:
            continue
        fig.add_trace(go.Scatter(x=d["date"], y=d["value"], mode="lines", name=n,
                                 line=dict(color=CATEGORICAL[i % len(CATEGORICAL)], width=2)))
    fig.add_hline(y=0, line_color=BASELINE, line_width=1.2)
    return fig


def make_tele_scatter(df: pd.DataFrame, xlabel: str, ylabel: str, title: str,
                      r: float | None = None, p: float | None = None) -> go.Figure:
    """Index z (x) against the target anomaly (y), one point per year labelled with the year,
    least-squares line. `df` has year, x, y (already detrended when the tab says so)."""
    fig = _base_fig(title, height=340)
    d = df.dropna()
    if d.empty:
        return fig
    fig.add_trace(go.Scatter(x=d["x"], y=d["y"], mode="markers+text", text=[str(int(y)) for y in d["year"]],
                             textposition="top center", textfont=dict(size=9, color=INK_MUTED),
                             marker=dict(size=7, color=CAT_BLUE), showlegend=False,
                             hovertemplate="%{text}<br>index %{x:+.2f} σ · anomaly %{y:+.2f}<extra></extra>"))
    if len(d) >= 3 and d["x"].std() > 0:
        k, c = np.polyfit(d["x"], d["y"], 1)
        xs = np.array([d["x"].min(), d["x"].max()])
        fig.add_trace(go.Scatter(x=xs, y=k * xs + c, mode="lines", line=dict(color=CAT_ORANGE, width=2),
                                 showlegend=False, hoverinfo="skip"))
    if r is not None and np.isfinite(r):
        fig.add_annotation(xref="paper", yref="paper", x=0.01, y=0.99, showarrow=False, align="left",
                           text=f"r = {r:+.2f}{_stars(p if p is not None else np.nan)}  ·  n = {len(d)}",
                           font=dict(size=12, color=INK_PRIMARY))
    fig.add_hline(y=0, line_color=BASELINE, line_width=1)
    fig.add_vline(x=0, line_color=BASELINE, line_width=1)
    fig.update_xaxes(title_text=xlabel)
    fig.update_yaxes(title_text=ylabel)
    return fig


def make_composite_bars(comp: pd.DataFrame, x_labels: dict[tuple[str, str], str], order: list[str],
                        unit: str, title: str, now: str | None = None) -> go.Figure:
    """Mean anomaly per (country, source) in each class of years, grouped bars; the hover
    carries the number of years and the p-value against all the other years. `now` names the
    class the current value falls in — its legend entry reads '<class> · now'."""
    fig = _base_fig(title, height=380)
    if comp.empty:
        return fig
    keys = list(x_labels.keys())
    for grp in order:
        g = comp[comp["group"] == grp].set_index(["area", "source"])
        ys, hov = [], []
        for k in keys:
            if k in g.index:
                row = g.loc[k]
                ys.append(row["mean"])
                hov.append(f"{int(row['n'])} yrs · p={row['p']:.2f}" if np.isfinite(row["p"]) else f"{int(row['n'])} yrs")
            else:
                ys.append(np.nan)
                hov.append("")
        fig.add_trace(go.Bar(x=[x_labels[k] for k in keys], y=ys, name=f"{grp} · now" if grp == now else grp,
                             marker_color=PHASE_COLORS.get(grp, INK_MUTED),
                             marker_line_width=0, customdata=hov,
                             hovertemplate=f"{grp} · %{{x}}<br>%{{y:+.2f}} {unit}<br>%{{customdata}}<extra></extra>"))
    fig.add_hline(y=0, line_color=BASELINE, line_width=1.2)
    fig.update_layout(barmode="group", bargap=0.18, bargroupgap=0.06, hovermode="closest")
    fig.update_yaxes(title_text=f"mean anomaly ({unit})")
    return fig


def make_regression_fit(years: list[int], observed: np.ndarray, predicted: np.ndarray, title: str, unit: str,
                        now: dict[int, float] | None = None) -> go.Figure:
    """Observed anomaly per year (bars) against the model's OUT-OF-SAMPLE prediction for that
    year (line: each year predicted without having seen it). Years where the prediction had
    the wrong sign are drawn in orange, so a model's misses are visible, not averaged away.
    `now` = predictions for years the target does not have yet, shown as a diamond."""
    fig = _base_fig(title, height=320)
    xs = [str(int(y)) for y in years]
    miss = np.sign(observed) != np.sign(predicted)
    fig.add_trace(go.Bar(x=xs, y=observed, name="observed", marker_line_width=0,
                         marker_color=[CAT_ORANGE if m else HYDRO_HIST_GREY for m in miss],
                         hovertemplate="%{x}: %{y:+.1f} " + unit + "<extra>observed</extra>"))
    fig.add_trace(go.Scatter(x=xs, y=predicted, name="predicted without that year", mode="lines+markers",
                             line=dict(color=CAT_BLUE, width=2), marker=dict(size=5)))
    if now:
        fig.add_trace(go.Scatter(x=[str(int(y)) for y in now], y=list(now.values()), name="prediction now", mode="markers",
                                 marker=dict(size=11, symbol="diamond", color=CAT_VIOLET)))
    fig.add_hline(y=0, line_color=BASELINE, line_width=1.2)
    fig.update_yaxes(title_text=unit)
    fig.update_xaxes(type="category", tickangle=-60)
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# HYDRO — climatology chart (Plotly port of hydro_plot_style.plot_climatology)
# ══════════════════════════════════════════════════════════════════════════════

def make_hydro_climatology_chart(clim: dict, hist_years: list[int], recent_years: list[int],
                                 title: str, unit: str, height: int = 400,
                                 show_legend: bool = True) -> go.Figure:
    """Grey historical spread, blue ramp for recent years, dashed norm, red current year
    with the latest value direct-labelled — same picture as the Hydro Report figures."""
    df_years: pd.DataFrame = clim["climatology"]
    this_year: pd.Series = clim["current_year"]
    sm = clim.get("start_month", 1)           # 10 = hydrological year Oct–Sep: years named '2025/26'
    lab = lambda y: year_label(y, sm)          # noqa: E731
    fig = _base_fig(title, height=height)
    x = df_years.index

    for i, y in enumerate(hist_years):
        if y not in df_years.columns:
            continue
        fig.add_trace(go.Scatter(x=x, y=df_years[y], mode="lines", line=dict(color=HYDRO_HIST_GREY, width=0.8),
                                 name=f"{lab(min(hist_years))}–{lab(max(hist_years))}", legendgroup="hist",
                                 showlegend=(i == 0 and show_legend), hovertemplate=f"{lab(y)} %{{y:,.0f}}<extra></extra>"))
    for col, y in zip(hydro_recent_colours(len(recent_years)), recent_years):
        if y not in df_years.columns:
            continue
        fig.add_trace(go.Scatter(x=x, y=df_years[y], mode="lines", line=dict(color=col, width=1.6), name=lab(y),
                                 showlegend=show_legend, hovertemplate=f"{lab(y)} %{{y:,.0f}}<extra></extra>"))
    fig.add_trace(go.Scatter(x=x, y=df_years["norm"], mode="lines", line=dict(color=INK_PRIMARY, width=2, dash="dash"),
                             name="norm", showlegend=show_legend, hovertemplate="norm %{y:,.0f}<extra></extra>"))
    ty = this_year.dropna()
    if not ty.empty:
        cur_year = lab(clim.get("current_hy", pd.Timestamp.today().year))
        fig.add_trace(go.Scatter(x=ty.index, y=ty.values, mode="lines", line=dict(color=HYDRO_CURRENT_RED, width=2.8),
                                 name=str(cur_year), showlegend=show_legend,
                                 hovertemplate=f"{cur_year} %{{y:,.0f}}<extra></extra>"))
        fig.add_trace(go.Scatter(x=[ty.index[-1]], y=[ty.iloc[-1]], mode="markers+text",
                                 marker=dict(size=9, color=HYDRO_CURRENT_RED, line=dict(color="#ffffff", width=1.5)),
                                 text=[f"{ty.iloc[-1]:,.0f}"], textposition="middle right" if x.get_loc(ty.index[-1]) < 300 else "middle left",
                                 textfont=dict(color=HYDRO_CURRENT_RED, size=11, family="Roboto Mono, monospace"),
                                 showlegend=False, hoverinfo="skip"))
    fig.update_xaxes(tickformat="%b", hoverformat="%d %b", dtick="M1", range=[x[0], x[-1]])
    fig.update_yaxes(title_text=unit, tickformat=",.0f")
    fig.update_layout(hovermode="x")
    return fig


def make_hydro_europe_map(painted: list[dict], zmin: float, zmax: float, zmid: float | None,
                          colorbar_title: str, title: str = "", height: int = 640,
                          stations: list[dict] | None = None, station_range: float = 4.0,
                          station_scale: dict | None = None) -> go.Figure:
    """The hydro overview: a Europe choropleth, one colour per painted country, with
    the country's numbers written on it and the full read-out on hover.

    `painted` rows: iso3, z (the colour value, or None for "no series"), label (text
    drawn on the country, <br> allowed), hover (html), lat, lon (label position).
    Colour is polarity on the app's diverging pair — red = deficit / low, blue =
    surplus / high — so the map reads like the anomaly bars and the KPI cards.
    Countries without a series are drawn in the land colour with a muted label.

    `stations` (optional) are river points: lat, lon, z (the colour value, or None),
    hover, code. By default z is the temperature anomaly in °C and markers take
    the temperature convention — red = warmer than normal, blue = colder —
    saturating at ±station_range. `station_scale` = dict(cmin, cmax, cmid,
    colorscale) overrides that, e.g. flow as % of normal with red = low water.

    Plotly's built-in country outlines are used (locationmode ISO-3); the browser
    fetches them from cdn.plot.ly, as it already does the fonts.
    """
    ext = HYDRO_MAP_EXTENT
    fig = _base_fig(title, height=height)
    with_z = [r for r in painted if r.get("z") is not None]
    without = [r for r in painted if r.get("z") is None]
    # customdata carries [hover html, selection code]: the hover shows the first,
    # a click hands the second ("area:FR", "station:<key>|FR") back to the app.
    def cdata(rows):
        return [[r["hover"], r.get("code", "")] for r in rows]

    if without:
        fig.add_trace(go.Choropleth(
            locations=[r["iso3"] for r in without], locationmode="ISO-3",
            z=[0] * len(without), zmin=0, zmax=1, colorscale=[[0, _LAND_COLOR], [1, _LAND_COLOR]],
            showscale=False, marker_line_color=_BORDER_CLR, marker_line_width=0.6,
            customdata=cdata(without), hovertemplate="%{customdata[0]}<extra></extra>",
            selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=0.85)),
            name="no series"))
    if with_z:
        fig.add_trace(go.Choropleth(
            locations=[r["iso3"] for r in with_z], locationmode="ISO-3",
            z=[r["z"] for r in with_z], zmin=zmin, zmax=zmax, zmid=zmid,
            colorscale=[[0.0, DIV_POS], [0.5, DIV_MID], [1.0, DIV_NEG]],
            marker_line_color=_COAST_COLOR, marker_line_width=0.8,
            colorbar=dict(title=dict(text=colorbar_title, font=dict(size=11, color=INK_SECONDARY), side="right"),
                          orientation="h", thickness=10, len=0.6, y=-0.01, yanchor="top", x=0.5, xanchor="center",
                          outlinewidth=0, tickfont=dict(size=10, color=INK_MUTED)),
            customdata=cdata(with_z), hovertemplate="%{customdata[0]}<extra></extra>",
            selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=0.85)),
            name=colorbar_title))
    labelled = [r for r in painted if r.get("label") and r.get("lat") is not None]
    if labelled:
        fig.add_trace(go.Scattergeo(
            lat=[r["lat"] for r in labelled], lon=[r["lon"] for r in labelled], mode="text",
            text=[r["label"] for r in labelled],
            textfont=dict(family="Roboto Mono, monospace", size=10,
                          color=[INK_PRIMARY if r.get("z") is not None else INK_MUTED for r in labelled]),
            hoverinfo="skip", showlegend=False))
    for subset, has_z in ((
            [s for s in (stations or []) if s.get("z") is not None and s.get("lat") is not None], True),
            ([s for s in (stations or []) if s.get("z") is None and s.get("lat") is not None], False)):
        if not subset:
            continue
        marker = dict(size=13, symbol="circle", line=dict(color="#ffffff", width=1.6), opacity=0.95)
        if has_z:
            scale = station_scale or dict(cmin=-station_range, cmax=station_range, cmid=0.0,
                                          colorscale=[[0.0, DIV_NEG], [0.5, DIV_MID], [1.0, DIV_POS]])
            marker.update(color=[s["z"] for s in subset], cmin=scale["cmin"], cmax=scale["cmax"],
                          cmid=scale.get("cmid"), colorscale=scale["colorscale"], showscale=False)
        else:
            marker.update(color=INK_MUTED)
        fig.add_trace(go.Scattergeo(
            lat=[s["lat"] for s in subset], lon=[s["lon"] for s in subset], mode="markers", marker=marker,
            customdata=cdata(subset), hovertemplate="%{customdata[0]}<extra></extra>",
            selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=0.9)),
            name="river temperature", showlegend=False))
    fig.update_geos(
        scope="europe", resolution=50, domain=dict(x=[0, 1], y=[0, 1]),
        lonaxis_range=[ext["lon_min"], ext["lon_max"]], lataxis_range=[ext["lat_min"], ext["lat_max"]],
        showland=True, landcolor=_LAND_COLOR, showocean=True, oceancolor=_OCEAN_COLOR,
        showlakes=False, showrivers=False, showcountries=True, countrycolor=_BORDER_CLR,
        showcoastlines=True, coastlinecolor=_COAST_COLOR, showframe=False, bgcolor="rgba(0,0,0,0)",
    )
    fig.update_layout(margin=dict(l=0, r=0, t=40 if title else 6, b=46), hovermode="closest", showlegend=False)
    return fig


def make_river_chart(series: pd.DataFrame, title: str, unit: str = "°C", threshold: float | None = None,
                     height: int = 320, fmt: str = ".1f") -> go.Figure:
    """One river station, one variable: the observation (backcast / actual) as a
    line, the normal dashed, the latest issue of each forecast tag continuing
    past the last observation, and an optional threshold as a dotted line.
    `series` is the long frame of _data.load_river_series for one station and
    one variable (temperature in °C, or flow in m³/s)."""
    fig = _base_fig(title, height=height)
    if series is None or series.empty:
        return fig
    s = series.sort_values("day")
    tmpl = "%{y:" + fmt + "} " + unit
    obs = s[s["data_type"].isin(["backcast", "actual"])]
    if not obs.empty:
        # one observed line: backcast where it exists, actual otherwise
        pref = obs.assign(_p=(obs["data_type"] != "backcast").astype(int)).sort_values(["day", "_p"])
        pref = pref.drop_duplicates("day", keep="first")
        fig.add_trace(go.Scatter(x=pref["day"], y=pref["value"], mode="lines", name="observed",
                                 line=dict(color=INK_PRIMARY, width=2),
                                 hovertemplate=tmpl + "<extra>observed</extra>"))
    nm = s[s["data_type"] == "normal"]
    if not nm.empty:
        fig.add_trace(go.Scatter(x=nm["day"], y=nm["value"], mode="lines", name="normal",
                                 line=dict(color=INK_MUTED, width=1.6, dash="dash"),
                                 hovertemplate=tmpl + "<extra>normal</extra>"))
    fc = s[s["data_type"] == "forecast"]
    last_obs = obs.sort_values("day").iloc[-1] if not obs.empty else None
    for i, (tag, g) in enumerate(sorted(fc.groupby("tag"), key=lambda kv: kv[0])):
        g = g.sort_values("day")
        x, y = list(g["day"]), list(g["value"])
        if last_obs is not None and len(x) and x[0] > last_obs["day"]:
            x, y = [last_obs["day"]] + x, [last_obs["value"]] + y       # join the forecast to the last observation
        issued = g["issued"].dropna()
        lbl = f"{tag}" + (f" · {pd.Timestamp(issued.iloc[0]):%d %b %Hz}" if len(issued) else "")
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name=lbl,
                                 line=dict(color=CATEGORICAL[(i + 5) % len(CATEGORICAL)], width=2,
                                           dash="solid" if i == 0 else "dot"),
                                 hovertemplate=tmpl + "<extra>" + lbl + "</extra>"))
    if threshold is not None:
        fig.add_hline(y=threshold, line=dict(color=STATUS_CRITICAL, width=1, dash="dot"),
                      annotation_text=f"{threshold:.0f} {unit}", annotation_position="top left",
                      annotation_font=dict(size=10, color=INK_MUTED))
    fig.update_yaxes(title_text=unit, rangemode="tozero" if unit != "°C" else "normal")
    # tick labels follow the zoom: day + month when zoomed in, month + year when zoomed out
    fig.update_xaxes(
        tickformat="%b %y", hoverformat="%a %d %b %Y",
        tickformatstops=[
            dict(dtickrange=[None, 86_400_000 * 2], value="%d %b %Y"),
            dict(dtickrange=[86_400_000 * 2, "M1"], value="%d %b"),
            dict(dtickrange=["M1", "M12"], value="%b %Y"),
            dict(dtickrange=["M12", None], value="%Y"),
        ])
    fig.update_layout(hovermode="x unified", legend=dict(y=-0.25))
    return fig


def make_river_temp_chart(series: pd.DataFrame, title: str, hot_c: float | None = None,
                          height: int = 320) -> go.Figure:
    """Temperature flavour of make_river_chart (kept for callers)."""
    return make_river_chart(series, title, "°C", hot_c, height)


def make_hydro_anomaly_bars(rows: list[dict], title: str = "Anomaly vs normal today (GWh)",
                            unit: str = "GWh") -> go.Figure:
    """Diverging bars of today's anomaly per country (blue above, red below normal)."""
    fig = _base_fig(title, height=300)
    if not rows:
        return fig
    names = [r["country"] for r in rows]
    vals = [r["anomaly"] for r in rows]
    fig.add_trace(go.Bar(x=names, y=vals, marker_color=[DIV_NEG if v >= 0 else DIV_POS for v in vals],
                         marker_line_width=0, text=[f"{v:+,.0f}" for v in vals], textposition="outside",
                         textfont=dict(color=INK_PRIMARY, size=11), showlegend=False,
                         hovertemplate=f"%{{x}}<br>%{{y:+,.0f}} {unit}<extra></extra>"))
    fig.add_hline(y=0, line_color=BASELINE, line_width=1.2)
    fig.update_layout(hovermode="closest", bargap=0.3)
    fig.update_yaxes(title_text=unit)
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# WEATHER REGIMES
# ══════════════════════════════════════════════════════════════════════════════
# Colour is regime identity throughout — one fixed hue per regime (WR_COLORS,
# matching the original tool's plots), never reused for magnitude or status.

def make_wr_iwr_chart(iwr: pd.DataFrame, threshold: pd.Series, no_regime_days: list,
                      title: str, spread: dict | None = None) -> go.Figure:
    """Ensemble-mean IWR per regime over the forecast, the lead-decaying
    threshold, and grey shading on days where no regime clears it.

    `iwr` is indexed by day with one column per regime; `spread` optionally maps
    a regime to (low, high) series drawn as a band, so the member disagreement
    behind the mean line is visible rather than implied.
    """
    fig = _base_fig(title, height=420)
    if iwr.empty:
        return fig
    for day in no_regime_days:
        fig.add_vrect(x0=day - pd.Timedelta(hours=12), x1=day + pd.Timedelta(hours=12),
                      fillcolor=INK_MUTED, opacity=0.13, line_width=0, layer="below")
    if spread:
        for regime, (lo, hi) in spread.items():
            c = WR_COLORS.get(regime, INK_MUTED)
            fig.add_trace(go.Scatter(x=list(hi.index) + list(lo.index[::-1]),
                                     y=list(hi.values) + list(lo.values[::-1]),
                                     fill="toself", fillcolor=hex_to_rgba(c, 0.13),
                                     line=dict(width=0), hoverinfo="skip",
                                     showlegend=False, legendgroup=regime))
    for regime in iwr.columns:
        c = WR_COLORS.get(regime, INK_MUTED)
        fig.add_trace(go.Scatter(x=iwr.index, y=iwr[regime], name=regime, legendgroup=regime,
                                 line=dict(color=c, width=2.6),
                                 hovertemplate=f"{regime} %{{x|%a %d %b}}<br>IWR %{{y:.2f}}<extra></extra>"))
    if threshold is not None and len(threshold):
        fig.add_trace(go.Scatter(x=threshold.index, y=threshold.values, name="Threshold",
                                 line=dict(color=INK_PRIMARY, width=1.4, dash="dash"),
                                 hovertemplate="threshold %{y:.2f}<extra></extra>"))
    fig.add_hline(y=0, line_color=BASELINE, line_width=1)
    fig.update_yaxes(title_text="IWR (standardised projection)")
    return fig


def make_wr_percent_chart(perc: pd.DataFrame, title: str, n_members: int) -> go.Figure:
    """Stacked share of ensemble members assigned to each regime, per day."""
    fig = _base_fig(title, height=360)
    if perc.empty:
        return fig
    for regime in perc.columns:
        fig.add_trace(go.Bar(x=perc.index, y=perc[regime], name=regime,
                             marker_color=WR_COLORS.get(regime, INK_MUTED), marker_line_width=0,
                             hovertemplate=(f"{regime} %{{x|%a %d %b}}<br>%{{y:.0f}}%% of "
                                            f"{n_members} members<extra></extra>")))
    fig.update_layout(barmode="stack", bargap=0.15)
    fig.update_yaxes(title_text="% of members", range=[0, 100])
    return fig


def make_wr_clim_compare(fcst: pd.DataFrame, clim: pd.DataFrame, title: str) -> go.Figure:
    """Forecast regime share against the day-of-year climatological share.

    Grouped bars per regime: what this run says, and what the reanalysis says is
    normal for these calendar days. The gap is the signal.
    """
    fig = _base_fig(title, height=340)
    if fcst.empty:
        return fig
    regimes = list(fcst.index)
    fig.add_trace(go.Bar(x=regimes, y=fcst.values, name="This run",
                         marker_color=[WR_COLORS.get(r, INK_MUTED) for r in regimes],
                         marker_line_width=0,
                         hovertemplate="%{x}<br>forecast %{y:.0f}%<extra></extra>"))
    fig.add_trace(go.Bar(x=regimes, y=clim.reindex(regimes).values, name="Climatology",
                         marker_color="rgba(0,0,0,0)", marker_line=dict(color=INK_SECONDARY, width=1.6),
                         hovertemplate="%{x}<br>climatology %{y:.0f}%<extra></extra>"))
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.05, hovermode="closest")
    fig.update_yaxes(title_text="% of days / members")
    return fig


def make_wr_seasonal_clim(clim_doy: pd.DataFrame, window_days: tuple | None,
                          title: str) -> go.Figure:
    """Climatological frequency of each regime through the year, with the
    forecast window marked — the seasonal backdrop the run sits against."""
    fig = _base_fig(title, height=340)
    if clim_doy.empty:
        return fig
    for regime in clim_doy.columns:
        fig.add_trace(go.Scatter(x=clim_doy.index, y=clim_doy[regime], name=regime,
                                 line=dict(color=WR_COLORS.get(regime, INK_MUTED), width=2),
                                 hovertemplate=f"{regime} day %{{x}}<br>%{{y:.1f}}%<extra></extra>"))
    if window_days:
        fig.add_vrect(x0=window_days[0], x1=window_days[1], fillcolor=CAT_BLUE, opacity=0.10,
                      line_width=0, layer="below", annotation_text="forecast window",
                      annotation_position="top left",
                      annotation_font=dict(size=10, color=INK_SECONDARY))
    fig.update_xaxes(title_text="day of year")
    fig.update_yaxes(title_text="% of days", rangemode="tozero")
    return fig


def make_wr_persistence(durations: list, p25: float, mean: float, p75: float,
                        regime: str, title: str) -> go.Figure:
    """Forecast episode durations for one regime against the climatological
    quartiles — the tool's persistence histogram."""
    fig = _base_fig(title, height=280)
    if not durations:
        return fig
    fig.add_trace(go.Histogram(x=durations, xbins=dict(start=0.5, end=20.5, size=1),
                               marker_color=WR_COLORS.get(regime, INK_MUTED), marker_line_width=0,
                               name="forecast members",
                               hovertemplate="%{x} days<br>%{y} members<extra></extra>"))
    for value, dash, label in ((p25, "dot", "clim p25"), (mean, "solid", "clim mean"),
                               (p75, "dash", "clim p75")):
        if value is not None and not np.isnan(value):
            fig.add_vline(x=value, line_color=INK_PRIMARY, line_width=1.3, line_dash=dash,
                          annotation_text=label, annotation_position="top",
                          annotation_font=dict(size=9, color=INK_SECONDARY))
    fig.update_layout(bargap=0.1, hovermode="closest", showlegend=False)
    fig.update_xaxes(title_text="episode length (days)")
    fig.update_yaxes(title_text="members")
    return fig


def make_wr_transition_heatmap(matrix: pd.DataFrame, title: str, unit: str = "%") -> go.Figure:
    """Regime-to-regime transitions across the members (or the climatology)."""
    fig = _base_fig(title, height=420)
    if matrix.empty:
        return fig
    fig.add_trace(go.Heatmap(z=matrix.values, x=list(matrix.columns), y=list(matrix.index),
                             colorscale=SEQ_BLUE, colorbar=dict(title=unit, thickness=12),
                             hovertemplate="from %{y} → to %{x}<br>%{z:.0f}" + unit + "<extra></extra>"))
    fig.update_xaxes(title_text="to regime", side="bottom")
    fig.update_yaxes(title_text="from regime", autorange="reversed")
    return fig


# Bottom-to-top stacking of the forecast bars, so the blocked / Atlantic regimes
# sit together and "no regime" caps the column.
WR_STACK_ORDER = ["ZO", "AT", "ScTr", "EuBl", "ScBl", "AR", "GL", "no"]


def make_wr_forecast_change_chart(perc: pd.DataFrame, change: pd.DataFrame | None,
                                  clim_share: pd.Series | None, title: str, change_title: str,
                                  n_members: int, majority: float = 50.0) -> go.Figure:
    """Member share per regime per day, stacked, with the run-to-run change below.

    Top strip: the day's regime when more than `majority` % of members agree on one
    (grey when none does). Main panel: stacked member shares, labelled when >= 10 %,
    with the climatological share for the window as one column on the right. Bottom
    panel (when `change` is given): this run minus the comparison run, in percentage
    points, one bar per regime per day.
    """
    from plotly.subplots import make_subplots

    has_change = change is not None and not change.empty
    rows = 3 if has_change else 2
    titles = ["", "", "", ""] + ([change_title, ""] if has_change else [])
    fig = make_subplots(rows=rows, cols=2, column_widths=[0.95, 0.05],
                        row_heights=[0.05, 0.6, 0.35] if has_change else [0.07, 0.93],
                        shared_xaxes=True, vertical_spacing=0.05, horizontal_spacing=0.012,
                        subplot_titles=titles)
    fig.update_layout(**PLOTLY_LAYOUT)
    fig.update_layout(title=dict(text=title, font=dict(size=14), y=0.985, yanchor="top"),
                      height=700 if has_change else 490, barmode="relative", hovermode="closest",
                      margin=dict(t=95),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, traceorder="normal"))
    if perc.empty:
        return fig

    # Numeric x (one slot per day) rather than categories: the change bars are placed
    # side by side by hand, which keeps the stacked panel's bars full width.
    n = len(perc)
    pos = np.arange(n, dtype=float)
    labels = [d.strftime("%a %d<br>%b") for d in perc.index]
    hover_day = [d.strftime("%a %d %b") for d in perc.index]
    iso_day = [d.strftime("%Y-%m-%d") for d in perc.index]
    regimes = [r for r in WR_STACK_ORDER if r in perc.columns and perc[r].sum() > 0]
    if clim_share is not None and len(clim_share):
        regimes = [r for r in WR_STACK_ORDER
                   if r in regimes or float(clim_share.get(r, 0.0)) > 0]

    # majority strip
    lead = perc[[r for r in perc.columns if r != "no"]]
    top, top_share = lead.idxmax(axis=1), lead.max(axis=1)
    strip_col = [WR_COLORS.get(t, INK_MUTED) if v > majority else "#dcdcdc"
                 for t, v in zip(top, top_share)]
    strip_txt = [f"{t}: {v:.0f}% of members" if v > majority else f"no regime above {majority:.0f}%"
                 for t, v in zip(top, top_share)]
    fig.add_trace(go.Bar(x=pos, y=[1] * n, width=0.94, marker_color=strip_col,
                         marker_line=dict(color=INK_SECONDARY, width=0.6), showlegend=False,
                         customdata=np.column_stack([hover_day, strip_txt]),
                         hovertemplate="%{customdata[0]}<br>%{customdata[1]}<extra></extra>"),
                  row=1, col=1)

    w = 0.9 / max(len(regimes), 1)                      # width of one change bar
    for k, regime in enumerate(regimes):                # bottom of the stack first
        c = WR_COLORS.get(regime, INK_MUTED)
        y = perc[regime] if regime in perc.columns else pd.Series(0.0, index=perc.index)
        chg = (change[regime].reindex(perc.index) if has_change and regime in change.columns
               else pd.Series(np.nan, index=perc.index))
        chg_txt = ["n/a" if pd.isna(v) else f"{v:+.0f} pp" for v in chg]
        fig.add_trace(go.Bar(x=pos, y=y, width=0.94, name=regime, legendgroup=regime,
                             legendrank=len(regimes) - k,       # legend reads top of stack first
                             marker_color=c, marker_line=dict(color="white", width=0.5),
                             customdata=np.column_stack([hover_day, chg_txt, iso_day]),
                             text=[f"{v:.0f}" if v >= 10 else "" for v in y],
                             textposition="inside", insidetextanchor="end",
                             textfont=dict(color="white", size=11),
                             hovertemplate=(f"{regime} %{{customdata[0]}}<br>%{{y:.0f}}% of {n_members} "
                                            "members<br>change from previous: %{customdata[1]}"
                                            "<extra></extra>")),
                      row=2, col=1)
        if clim_share is not None and len(clim_share):
            v = float(clim_share.get(regime, 0.0))
            fig.add_trace(go.Bar(x=[0], y=[v], width=0.9, legendgroup=regime, showlegend=False,
                                 marker_color=c, marker_line=dict(color="white", width=0.5),
                                 text=[f"{v:.0f}" if v >= 8 else ""],
                                 textposition="inside", insidetextanchor="end",
                                 textfont=dict(color="white", size=10),
                                 hovertemplate=f"{regime}<br>climatology %{{y:.0f}}%<extra></extra>"),
                          row=2, col=2)
        if has_change and regime in change.columns:
            fig.add_trace(go.Bar(x=pos - 0.45 + w * (k + 0.5), y=chg, width=w * 0.9,
                                 legendgroup=regime, showlegend=False,
                                 marker_color=c, marker_line_width=0,
                                 customdata=np.column_stack([hover_day, chg_txt, iso_day]),
                                 hovertemplate=f"{regime} %{{customdata[0]}}<br>%{{y:+.0f}} pp<extra></extra>"),
                          row=3, col=1)

    xr = [-0.5, n - 0.5]
    last_row = 3 if has_change else 2
    for r in range(1, last_row + 1):
        fig.update_xaxes(range=xr, tickmode="array", tickvals=list(pos), ticktext=labels,
                         showticklabels=(r == last_row), showgrid=False, row=r, col=1)
    fig.update_yaxes(visible=False, range=[0, 1], row=1, col=1)
    fig.update_yaxes(title_text="% of members", range=[0, 100], row=2, col=1)
    fig.update_xaxes(tickmode="array", tickvals=[0], ticktext=["climo"], range=[-0.5, 0.5],
                     showticklabels=True, row=2, col=2)
    fig.update_yaxes(range=[0, 100], showticklabels=False, row=2, col=2)
    for r in range(1, last_row + 1):
        if r != 2:
            fig.update_xaxes(visible=False, row=r, col=2)
            fig.update_yaxes(visible=False, row=r, col=2)
    if has_change:
        vals = change.to_numpy(dtype=float)
        lim = float(np.ceil(np.nanmax(np.abs(vals)) / 25) * 25) if np.isfinite(vals).any() else 25.0
        fig.update_yaxes(title_text="pp", range=[-max(lim, 25.0), max(lim, 25.0)], zeroline=True,
                         zerolinecolor=BASELINE, row=3, col=1)
        for i in range(1, n):
            fig.add_vline(x=i - 0.5, line_color=GRIDLINE, line_width=1, row=3, col=1)
    return fig


def make_wr_impact_chart(stats: pd.DataFrame, title: str, unit: str, warm_is_positive: bool,
                        below_label: str) -> go.Figure:
    """Composite anomaly per region for one regime: bar = mean over the regime's
    days in the seasonal window, whisker = P25–P75 of those days, hollow diamond =
    the regime's all-year mean. Red / blue follow the desk convention: red is
    warmer, or less wind; blue colder, or more wind."""
    fig = _base_fig(title, height=330)
    if stats.empty:
        return fig
    x = list(stats.index)
    m = stats["mean"].to_numpy(dtype=float)
    pos_col, neg_col = (DIV_POS, DIV_NEG) if warm_is_positive else (DIV_NEG, DIV_POS)
    nd = 1 if unit == "°C" else 0
    fmt = lambda v: f"{(round(v, nd) + 0.0):+.{nd}f}"     # + 0.0: no "-0"
    extra = stats.get("extra", pd.Series("", index=stats.index)).fillna("")
    hover = [f"<b>{r}</b><br>mean {fmt(mm)} {unit} · P25–P75 {fmt(a)} to {fmt(b)}"
             f"<br>{bl:.0f}% of days {below_label}<br>all-year mean {fmt(ay)} {unit}"
             f"<br>{int(n)} days{ex}"
             for r, mm, a, b, bl, ay, n, ex in zip(x, m, stats["p25"], stats["p75"], stats["below"],
                                                   stats["all_mean"], stats["n"], extra)]
    fig.add_trace(go.Bar(
        x=x, y=m, marker_color=[pos_col if v >= 0 else neg_col for v in m], marker_line_width=0,
        error_y=dict(type="data", symmetric=False, array=stats["p75"] - m, arrayminus=m - stats["p25"],
                     color=INK_SECONDARY, thickness=1.2, width=5),
        showlegend=False, hovertext=hover, hovertemplate="%{hovertext}<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=x, y=stats["all_mean"], mode="markers", name="regime's all-year mean",
        marker=dict(symbol="diamond-open", size=10, color=INK_PRIMARY, line=dict(width=1.6)),
        hovertemplate="%{x} all-year mean %{y:+.1f}" + f" {unit}<extra></extra>"))
    fig.add_hline(y=0, line_color=BASELINE, line_width=1.2)
    fig.update_layout(hovermode="closest", bargap=0.35,
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, x=1, xanchor="right"))
    # the values sit under the region names, where whiskers and markers cannot cover them
    fig.update_xaxes(tickmode="array", tickvals=x,
                     ticktext=[f"{r}<br><b>{fmt(v)}</b>" for r, v in zip(x, m)])
    fig.update_yaxes(title_text=unit, zeroline=False)
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# MORNING CALL — anomaly and change, as arrows
# ══════════════════════════════════════════════════════════════════════════════
# Compare-run markers are identity colours that stay clear of the diverging
# red / blue the reference run's anomaly is painted in.
MORNING_COMPARE_COLORS = [CATEGORICAL[1], CATEGORICAL[5], CATEGORICAL[6], CATEGORICAL[2], CATEGORICAL[4], CATEGORICAL[3]]


def make_morning_anomaly_chart(cells: pd.DataFrame, blocks: dict, windows: list[tuple[str, str]],
                               col_labels: list[str], height: int | None = None, px_per_row: int = 18,
                               compact: bool = False) -> go.Figure:
    """The Morning Call grid as one picture: per block (rows) and window (columns),
    every region's departure from normal on the x axis. The reference run is the
    filled dot (red = warmer / less wind, solar, precipitation; blue = colder /
    more), the hollow dot is where its previous run stood, the bar between them
    is the change since then — so direction and size of the move and the anomaly
    itself are read in one glance. The other runs shown in the grid are small
    diamonds at their own anomaly.

    `cells` is _morning.compute_grid's frame; `windows` = [(wkey, title), …];
    `col_labels[i]` names grid column i (0 = reference). The precipitation
    block is the 15-day sum and is drawn once, in the first column.
    """
    from plotly.subplots import make_subplots

    names = [n for n in blocks if not cells[cells["block"] == n].empty] or list(blocks)
    n_rows, n_cols = len(names), max(len(windows), 1)
    row_units = [max(len(blocks[n]["rows"]), 3) + 1.8 for n in names]
    if height is None:
        height = int(sum(row_units) * px_per_row + 120)
    fig = make_subplots(rows=n_rows, cols=n_cols, row_heights=row_units,
                        horizontal_spacing=0.07, vertical_spacing=min(0.12, 44 / height))
    layout = {k: v for k, v in PLOTLY_LAYOUT.items() if k not in ("xaxis", "yaxis", "hovermode", "legend", "margin")}
    fig.update_layout(**layout, height=height, hovermode="closest", showlegend=True,
                      margin=dict(l=56 if compact else 66, r=16, t=30, b=64),
                      legend=dict(orientation="h", yanchor="top", y=-0.012, xanchor="left", x=0,
                                  bgcolor="rgba(0,0,0,0)", font=dict(size=10.5, color=INK_SECONDARY)))
    # one left-aligned title per subplot: block [unit] · window
    for r, name in enumerate(names, start=1):
        b = blocks[name]
        short = name.split(" (")[0]
        for c, (wkey, wtitle) in enumerate(windows, start=1):
            if b["agg"] == "sum" and c > 1:
                continue
            txt = (f"<b>{short}</b> [{b['unit']}] · sum of the first 15 forecast days" if b["agg"] == "sum"
                   else f"<b>{short}</b> [{b['unit']}] · {wtitle}")
            sp = fig.get_subplot(r, c)
            fig.add_annotation(text=txt, showarrow=False, xref="paper", yref="paper",
                               x=sp.xaxis.domain[0], y=sp.yaxis.domain[1], xanchor="left", yanchor="bottom",
                               yshift=4, font=dict(size=11, color=INK_SECONDARY))

    shown: set[str] = set()

    def _legend(group: str) -> bool:
        if group in shown:
            return False
        shown.add(group)
        return True

    def _sgn(v: float, fmt: str) -> str:
        r = round(v, 1)
        return ("+" if r > 0 else "") + fmt.format(0.0 if r == 0 else v)

    for r, name in enumerate(names, start=1):
        b = blocks[name]
        unit, fmt, hs, wip = b["unit"], b["fmt"], float(b["heat_scale"]), bool(b["warm_is_positive"])
        regions = [lbl for lbl, _ in b["rows"]]
        blk = cells[cells["block"] == name]
        is_sum = b["agg"] == "sum"
        both = pd.concat([blk["d_norm"], blk["d_norm"] - blk["d_run"]]).abs()
        m = max(hs * 1.3, float(both.max()) * 1.25 if both.notna().any() else 0.0)
        for c, (wkey, wtitle) in enumerate(windows, start=1):
            if is_sum and c > 1:
                sp = fig.get_subplot(r, c)
                fig.add_annotation(text="15-day sum — drawn once, in the first column", showarrow=False,
                                   xref="paper", yref="paper", x=float(np.mean(sp.xaxis.domain)),
                                   y=float(np.mean(sp.yaxis.domain)), font=dict(size=11, color=INK_MUTED))
                fig.update_xaxes(visible=False, row=r, col=c)
                fig.update_yaxes(visible=False, row=r, col=c)
                continue
            sel = blk[blk["window"] == ("w1" if is_sum else wkey)]
            ref = sel[sel["col"] == 0].drop_duplicates("region").set_index("region")
            seg_x, seg_y = [], []
            prev_x, prev_y, prev_h = [], [], []
            cur_x, cur_y, cur_c, cur_t, cur_p, cur_h = [], [], [], [], [], []
            for reg in regions:
                if reg not in ref.index:
                    continue
                row = ref.loc[reg]
                dn, dr, val = float(row["d_norm"]), float(row["d_run"]), float(row["value"])
                if np.isnan(dn):
                    continue
                if not np.isnan(dr):
                    px = dn - dr
                    seg_x += [px, dn, None]
                    seg_y += [reg, reg, None]
                    prev_x.append(px)
                    prev_y.append(reg)
                    prev_h.append(f"{reg} · previous run<br>{_sgn(px, fmt)} {unit} vs normal")
                cur_x.append(dn)
                cur_y.append(reg)
                zero = round(dn, 1) == 0
                cur_c.append(INK_MUTED if zero else (DIV_POS if (dn > 0) == wip else DIV_NEG))
                cur_t.append(_sgn(dn, fmt))
                cur_p.append("middle right" if dn >= 0 else "middle left")
                cur_h.append(f"{reg} · {col_labels[0]}<br>vs normal {_sgn(dn, fmt)} {unit}<br>"
                             f"change vs previous run {'n/a' if np.isnan(dr) else _sgn(dr, fmt) + ' ' + unit}<br>"
                             f"value {fmt.format(val)} {unit}")
            if seg_x:
                fig.add_trace(go.Scatter(x=seg_x, y=seg_y, mode="lines", line=dict(color=BASELINE, width=4),
                                         hoverinfo="skip", showlegend=False), row=r, col=c)
            if prev_x:
                fig.add_trace(go.Scatter(x=prev_x, y=prev_y, mode="markers", name="where the previous run stood",
                                         marker=dict(symbol="circle-open", size=10, color=INK_MUTED, line=dict(width=1.8)),
                                         legendgroup="prev", showlegend=_legend("prev"),
                                         hovertext=prev_h, hoverinfo="text"), row=r, col=c)
            if cur_x:
                fig.add_trace(go.Scatter(x=cur_x, y=cur_y, mode="markers+text", name=f"{col_labels[0]} — vs normal",
                                         marker=dict(size=13, color=cur_c, line=dict(width=1.2, color="#ffffff")),
                                         text=cur_t, textposition=cur_p,
                                         textfont=dict(size=10.5, color=INK_SECONDARY, family="Roboto Mono, monospace"),
                                         legendgroup="ref", showlegend=_legend("ref"),
                                         hovertext=cur_h, hoverinfo="text"), row=r, col=c)
            for ci in sorted(int(i) for i in sel["col"].unique() if int(i) > 0):
                sub = sel[sel["col"] == ci].drop_duplicates("region").set_index("region")
                xs, ys, hs_ = [], [], []
                for reg in regions:
                    if reg in sub.index and not np.isnan(float(sub.loc[reg, "d_norm"])):
                        dn = float(sub.loc[reg, "d_norm"])
                        dref = float(sub.loc[reg, "d_ref"])
                        xs.append(dn)
                        ys.append(reg)
                        hs_.append(f"{reg} · {col_labels[ci] if ci < len(col_labels) else ci}<br>vs normal {_sgn(dn, fmt)} {unit}"
                                   f"<br>vs reference {'n/a' if np.isnan(dref) else _sgn(dref, fmt) + ' ' + unit}")
                if xs:
                    colour = MORNING_COMPARE_COLORS[(ci - 1) % len(MORNING_COMPARE_COLORS)]
                    fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers", name=col_labels[ci] if ci < len(col_labels) else str(ci),
                                             marker=dict(symbol="diamond", size=8, color=colour, line=dict(width=0.8, color="#ffffff")),
                                             legendgroup=f"c{ci}", showlegend=_legend(f"c{ci}"),
                                             hovertext=hs_, hoverinfo="text"), row=r, col=c)
            fig.add_vline(x=0, line_color=INK_MUTED, line_width=1.1, row=r, col=c)
            fig.update_xaxes(range=[-m, m], zeroline=False, gridcolor=GRIDLINE, linecolor=GRIDLINE,
                             tickfont=dict(color=INK_MUTED, size=10), ticksuffix=f" {unit}" if not compact else "",
                             row=r, col=c)
            fig.update_yaxes(categoryorder="array", categoryarray=regions[::-1], gridcolor=GRIDLINE, linecolor=GRIDLINE,
                             automargin=True, tickfont=dict(color=INK_PRIMARY, size=11 if not compact else 10.5),
                             row=r, col=c)
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# GAS DEMAND
# ══════════════════════════════════════════════════════════════════════════════
# Colour job here is "which run": the previous run is the same hue at lower
# weight, the current run solid — so the eye reads the shift, not two series.
GAS_PREV_COLOR = "#86b6ef"       # previous run  (royalblue in the scripts)
GAS_CURR_COLOR = CAT_BLUE        # current run   (blue in the scripts)
GAS_NORM_COLOR = INK_MUTED       # normal        (grey in the scripts)


def _delta_window_shading(fig, d_in, d_out, row: int | None = None) -> None:
    """The two red vertical lines the scripts draw around the delta window."""
    kw = {"row": row, "col": 1} if row else {}
    for x in (d_in, d_out):
        fig.add_vline(x=x, line_color=DIV_POS, line_width=1.2, line_dash="dot", **kw)


def make_ldz_panel(eff_prev: pd.Series, eff_cur: pd.Series, ldz_prev: pd.Series, ldz_cur: pd.Series,
                   d_in, d_out, prev_label: str, cur_label: str, title: str,
                   norm: pd.Series | None = None) -> go.Figure:
    """Two panels for one country — the figure ldz_forecast.py plots:
    left the effective temperature of both runs, right the LDZ demand they imply,
    with the delta window marked."""
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=1, cols=2, subplot_titles=("Effective temperature", "LDZ demand"),
                        horizontal_spacing=0.09)
    layout = {k: v for k, v in PLOTLY_LAYOUT.items() if k not in ("xaxis", "yaxis")}
    fig.update_layout(**layout, title=dict(text=title, font=dict(size=14)), height=360)

    for col, (prev, cur, unit) in enumerate(
            ((eff_prev, eff_cur, "°C"), (ldz_prev, ldz_cur, "GWh/d")), start=1):
        if prev is not None and not prev.empty:
            fig.add_trace(go.Scatter(x=prev.index, y=prev.values, name=prev_label, legendgroup="prev",
                                     showlegend=(col == 1), line=dict(color=GAS_PREV_COLOR, width=2),
                                     hovertemplate=f"{prev_label} %{{x|%a %d %b}}<br>%{{y:.1f}} {unit}<extra></extra>"),
                          row=1, col=col)
        if cur is not None and not cur.empty:
            fig.add_trace(go.Scatter(x=cur.index, y=cur.values, name=cur_label, legendgroup="cur",
                                     showlegend=(col == 1), line=dict(color=GAS_CURR_COLOR, width=2.4),
                                     hovertemplate=f"{cur_label} %{{x|%a %d %b}}<br>%{{y:.1f}} {unit}<extra></extra>"),
                          row=1, col=col)

    if norm is not None and not norm.empty:
        fig.add_trace(go.Scatter(x=norm.index, y=norm.values, name="Normal temp", legendgroup="norm",
                                 line=dict(color=GAS_NORM_COLOR, width=1.4, dash="dash"),
                                 hovertemplate="normal %{y:.1f} °C<extra></extra>"), row=1, col=1)

    for col in (1, 2):
        for x in (d_in, d_out):
            fig.add_vline(x=x, line_color=DIV_POS, line_width=1.2, line_dash="dot", row=1, col=col)
        fig.update_xaxes(gridcolor=GRIDLINE, linecolor=GRIDLINE, tickfont=dict(color=INK_MUTED, size=10),
                         row=1, col=col)
    fig.update_yaxes(title_text="°C", gridcolor=GRIDLINE, linecolor=GRIDLINE,
                     tickfont=dict(color=INK_MUTED, size=10), row=1, col=1)
    fig.update_yaxes(title_text="GWh/d", gridcolor=GRIDLINE, linecolor=GRIDLINE,
                     tickfont=dict(color=INK_MUTED, size=10), row=1, col=2)
    for ann in fig.layout.annotations:
        ann.font = dict(size=11, color=INK_SECONDARY)
    return fig


def make_rdl_chart(prev: pd.Series, cur: pd.Series, norm: pd.Series | None,
                   d_in, d_out, prev_label: str, cur_label: str, title: str) -> go.Figure:
    """Wind + solar expressed as displaced gas — the figure rdl_forecast.py plots:
    both runs plus the normal, with the delta window marked."""
    fig = _base_fig(title, height=320)
    if norm is not None and not norm.empty:
        fig.add_trace(go.Scatter(x=norm.index, y=norm.values, name="Normal",
                                 line=dict(color=GAS_NORM_COLOR, width=1.6, dash="dash"),
                                 hovertemplate="normal %{y:,.0f} GWh<extra></extra>"))
    if prev is not None and not prev.empty:
        fig.add_trace(go.Scatter(x=prev.index, y=prev.values, name=prev_label,
                                 line=dict(color=GAS_PREV_COLOR, width=2),
                                 hovertemplate=f"{prev_label} %{{x|%a %d %b}}<br>%{{y:,.0f}} GWh<extra></extra>"))
    if cur is not None and not cur.empty:
        fig.add_trace(go.Scatter(x=cur.index, y=cur.values, name=cur_label,
                                 line=dict(color=GAS_CURR_COLOR, width=2.4),
                                 hovertemplate=f"{cur_label} %{{x|%a %d %b}}<br>%{{y:,.0f}} GWh<extra></extra>"))
    _delta_window_shading(fig, d_in, d_out)
    fig.update_yaxes(title_text="GWh of gas displaced", rangemode="tozero")
    return fig


def make_gas_delta_bars(labels: list[str], values: list[float], title: str,
                        bullish_positive: bool = True) -> go.Figure:
    """Run-over-run demand delta per country. Colour is the price read, not the
    sign: bullish gas red, bearish blue — so LDZ and wind/solar, whose signs
    mean opposite things, stay comparable side by side."""
    fig = _base_fig(title, height=300)
    if not labels:
        return fig
    colors = []
    for v in values:
        bullish = (v > 0) if bullish_positive else (v < 0)
        colors.append(DIV_POS if bullish else DIV_NEG)
    fig.add_trace(go.Bar(x=labels, y=values, marker_color=colors, marker_line_width=0,
                         text=[f"{v:+,.0f}" for v in values], textposition="outside",
                         textfont=dict(color=INK_PRIMARY, size=11), showlegend=False,
                         hovertemplate="%{x}<br>%{y:+,.0f} GWh<extra></extra>"))
    fig.add_hline(y=0, line_color=BASELINE, line_width=1.2)
    fig.update_layout(hovermode="closest", bargap=0.35)
    fig.update_yaxes(title_text="Δ GWh over the window")
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# HYDRO — production vs precipitation energy (the Production tab)
# ══════════════════════════════════════════════════════════════════════════════

HYDRO_ROR_COLOR = CAT_BLUE          # the hues analysis_ror_reservoir_italy.py uses
HYDRO_RES_COLOR = CAT_ORANGE
HYDRO_RRE_COLOR = CAT_AQUA
HYDRO_RRE_OTHER_COLORS = [CAT_VIOLET, CAT_MAGENTA, CAT_YELLOW]
_DAY_TICKS = [
    dict(dtickrange=[None, 86_400_000 * 2], value="%d %b %Y"),
    dict(dtickrange=[86_400_000 * 2, "M1"], value="%d %b"),
    dict(dtickrange=["M1", "M12"], value="%b %Y"),
    dict(dtickrange=["M12", None], value="%Y"),
]


def make_hydro_production_chart(s: dict, title: str, window: int, precip_patterns: list[str],
                                height: int = 480) -> go.Figure:
    """One area, two panels on one time axis: production as stacked daily bars —
    run-of-river and reservoir observed, then hatched for the latest Volue issue —
    with the normal dashed; below it the precipitation energy observed, its normal
    and the latest issue of each ensemble. `s` is _hydro_quantify.production_series;
    the x range is the observed window and the forward window of the same length."""
    from plotly.subplots import make_subplots
    layout = {k: v for k, v in PLOTLY_LAYOUT.items() if k not in ("xaxis", "yaxis", "hovermode", "legend")}
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.09, row_heights=[0.58, 0.42],
                        subplot_titles=("Production · GWh/day", "Precipitation energy · GWh/day"))
    fig.update_layout(**layout, title=dict(text=title, font=dict(size=14)), height=height, barmode="stack",
                      bargap=0.25, hovermode="x unified",
                      legend=dict(orientation="h", yanchor="top", y=-0.1, x=0, font=dict(size=10)))
    for a in fig.layout.annotations:
        a.update(font=dict(size=11, color=INK_SECONDARY), x=0, xanchor="left")
    last = s.get("last_obs")
    if last is None:
        return fig
    x0, x1 = last - pd.Timedelta(days=window - 1), last + pd.Timedelta(days=window)
    edge = dict(color="#ffffff", width=1)        # the 2px surface gap between stacked segments

    def bars(series, name, color, row, forecast=False, legendgroup=None):
        d = series.loc[x0:x1].dropna()
        if d.empty:
            return
        fig.add_trace(go.Bar(x=d.index, y=d.values, name=name, legendgroup=legendgroup or name,
                             marker=dict(color=hex_to_rgba(color, 0.55) if forecast else color, line=edge,
                                         pattern=dict(shape="/", fgcolor=color, solidity=0.35) if forecast else None),
                             hovertemplate=f"{name} %{{y:,.0f}} GWh<extra></extra>"), row=row, col=1)

    def line(series, name, color, row, dash="dash", width=1.6, markers=False):
        d = series.loc[x0:x1].dropna()
        if d.empty:
            return
        fig.add_trace(go.Scatter(x=d.index, y=d.values, name=name, mode="lines+markers" if markers else "lines",
                                 line=dict(color=color, width=width, dash=dash), marker=dict(size=5),
                                 hovertemplate=f"{name} %{{y:,.0f}} GWh<extra></extra>"), row=row, col=1)

    bars(s["ror"], "Run-of-river", HYDRO_ROR_COLOR, 1)
    bars(s["res"], "Reservoir", HYDRO_RES_COLOR, 1)
    fc_lbl = f" · issued {s['fc_issued']:%d %b}" if s.get("fc_issued") is not None else ""
    fwd = s["ror_f"][s["ror_f"].index > last] if len(s["ror_f"]) else s["ror_f"]
    bars(fwd, "Run-of-river · Volue fcst" + fc_lbl, HYDRO_ROR_COLOR, 1, forecast=True)
    fwd = s["res_f"][s["res_f"].index > last] if len(s["res_f"]) else s["res_f"]
    bars(fwd, "Reservoir · Volue fcst" + fc_lbl, HYDRO_RES_COLOR, 1, forecast=True)
    line(s["tot_n"], "Total · normal", INK_MUTED, 1)

    bars(s["rre"], "Precip. energy", HYDRO_RRE_COLOR, 2)
    line(s["rre_n"], "Precip. energy · normal", INK_MUTED, 2)
    for i, p in enumerate([p for p in precip_patterns if p in s["rre_f"]]):
        ser, iss = s["rre_f"][p]
        ser = ser[ser.index > last]
        lbl = p + (f" · {iss:%d %b %Hz}" if iss is not None else "")
        line(ser, lbl, HYDRO_RRE_COLOR if i == 0 else HYDRO_RRE_OTHER_COLORS[(i - 1) % len(HYDRO_RRE_OTHER_COLORS)],
             2, dash="solid" if i == 0 else "dot", width=2, markers=True)

    split = (last + pd.Timedelta(hours=12)).isoformat()
    fig.add_shape(type="line", x0=split, x1=split, y0=0, y1=1, xref="x", yref="paper",
                  line=dict(color=BASELINE, width=1, dash="dot"))
    fig.add_annotation(x=split, y=1, xref="x", yref="paper", text="forecast →", showarrow=False,
                       xanchor="left", yanchor="bottom", font=dict(size=10, color=INK_MUTED))
    pad = pd.Timedelta(hours=14)
    fig.update_xaxes(range=[(x0 - pad).isoformat(), (x1 + pad).isoformat()], tickformat="%d %b", tickformatstops=_DAY_TICKS,
                     hoverformat="%a %d %b %Y", showgrid=False)
    fig.update_yaxes(rangemode="tozero", tickformat=",.0f", gridcolor=GRIDLINE)
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# HYDRO — reservoir outlook (the model's path, its band, Volue's forecast, analogue years)
# ══════════════════════════════════════════════════════════════════════════════

RESERVOIR_MODEL_COLOR = CAT_BLUE
RESERVOIR_VOLUE_COLOR = CAT_ORANGE
RESERVOIR_WEATHER_COLOR = CAT_AQUA
RESERVOIR_STATE_COLOR = CAT_VIOLET


def make_reservoir_outlook_chart(observed: pd.Series, normal: pd.Series, paths: pd.DataFrame, issue: pd.Timestamp,
                                 title: str, show_volue: bool = True, show_analogues: bool = True, show_band: bool = True,
                                 height: int = 460) -> go.Figure:
    """The reservoir level: observed (to the issue), the Volue normal, the model path with its
    P10–P90 and P25–P75 band, Volue's own forecast and the analogue years' re-anchored paths.
    `paths` is the latest issue's frame (series, day, value); one GWh axis for everything."""
    fig = _base_fig(title, height=height)
    P = paths.pivot(index="day", columns="series", values="value").sort_index() if not paths.empty else pd.DataFrame()
    obs = observed.dropna()
    if not obs.empty:
        fig.add_trace(go.Scatter(x=obs.index, y=obs.values, mode="lines", name="Observed", line=dict(color=INK_PRIMARY, width=2),
                                 hovertemplate="observed %{y:,.0f} GWh<extra></extra>"))
    nrm = normal.dropna()
    if not nrm.empty:
        fig.add_trace(go.Scatter(x=nrm.index, y=nrm.values, mode="lines", name="Normal", line=dict(color=INK_MUTED, width=1.6, dash="dash"),
                                 hovertemplate="normal %{y:,.0f} GWh<extra></extra>"))
    if P.empty:
        return fig
    if show_analogues:
        years = sorted([c for c in P.columns if c.startswith("analogue_")], key=lambda c: int(c.split("_")[1]))
        for i, c in enumerate(years):
            s = P[c].dropna()
            fig.add_trace(go.Scatter(x=s.index, y=s.values, mode="lines", name="Analogue years" if i == 0 else c.split("_")[1],
                                     legendgroup="analogues", showlegend=(i == 0), line=dict(color=HYDRO_HIST_GREY, width=1.1),
                                     hovertemplate=c.split("_")[1] + " %{y:,.0f} GWh<extra></extra>"))
            fig.add_annotation(x=s.index[-1].isoformat(), y=float(s.values[-1]), text=c.split("_")[1], showarrow=False, xanchor="left",
                               xshift=4, font=dict(size=9, color=INK_MUTED))
    if "baseline" in P:
        s = P["baseline"].dropna()
        fig.add_trace(go.Scatter(x=s.index, y=s.values, mode="lines", name="Seasonal path from today", line=dict(color=INK_MUTED, width=1.2, dash="dot"),
                                 hovertemplate="seasonal path %{y:,.0f} GWh<extra></extra>"))
    if show_band and {"model_p10", "model_p90"} <= set(P.columns):
        for lo, hi, a, nm in (("model_p10", "model_p90", 0.12, "P10–P90"), ("model_p25", "model_p75", 0.22, "P25–P75")):
            if lo in P and hi in P:
                l, h = P[lo].dropna(), P[hi].dropna()
                fig.add_trace(go.Scatter(x=h.index, y=h.values, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
                fig.add_trace(go.Scatter(x=l.index, y=l.values, mode="lines", line=dict(width=0), fill="tonexty",
                                         fillcolor=hex_to_rgba(RESERVOIR_MODEL_COLOR, a), name=f"Model {nm}", hoverinfo="skip"))
    if show_volue and "volue" in P:
        s = P["volue"].dropna()
        fig.add_trace(go.Scatter(x=s.index, y=s.values, mode="lines", name="Volue forecast", line=dict(color=RESERVOIR_VOLUE_COLOR, width=1.8, dash="dash"),
                                 hovertemplate="Volue %{y:,.0f} GWh<extra></extra>"))
    if "model" in P:
        s = P["model"].dropna()
        fig.add_trace(go.Scatter(x=s.index, y=s.values, mode="lines", name="Model", line=dict(color=RESERVOIR_MODEL_COLOR, width=2.6),
                                 hovertemplate="model %{y:,.0f} GWh<extra></extra>"))
    split = pd.Timestamp(issue).isoformat()
    fig.add_shape(type="line", x0=split, x1=split, y0=0, y1=1, xref="x", yref="paper", line=dict(color=BASELINE, width=1, dash="dot"))
    fig.add_annotation(x=split, y=1, xref="x", yref="paper", text=f"issued {pd.Timestamp(issue):%d %b}", showarrow=False,
                       xanchor="left", yanchor="bottom", font=dict(size=10, color=INK_MUTED))
    fig.update_xaxes(tickformat="%b %y", tickformatstops=_DAY_TICKS, hoverformat="%a %d %b %Y")
    fig.update_yaxes(title_text="GWh", tickformat=",.0f", rangemode="tozero")
    fig.update_layout(hovermode="x unified", legend=dict(orientation="h", yanchor="top", y=-0.12, x=0, font=dict(size=10)))
    return fig


def make_reservoir_terms_chart(paths: pd.DataFrame, issue: pd.Timestamp, title: str, height: int = 260) -> go.Figure:
    """What moves the model away from the seasonal path: the weather term (precipitation-energy
    ensemble) and the state term (mean reversion + snowpack), in GWh, over the horizon."""
    fig = _base_fig(title, height=height)
    P = paths.pivot(index="day", columns="series", values="value").sort_index() if not paths.empty else pd.DataFrame()
    if P.empty:
        return fig
    for col, name, color in (("weather", "Weather · precipitation energy", RESERVOIR_WEATHER_COLOR), ("state", "State · mean reversion + snow", RESERVOIR_STATE_COLOR)):
        if col in P:
            s = P[col].dropna()
            fig.add_trace(go.Scatter(x=s.index, y=s.values, mode="lines", name=name, line=dict(color=color, width=2),
                                     hovertemplate=name + " %{y:+,.0f} GWh<extra></extra>"))
    if "weather" in P and "state" in P:
        s = (P["weather"] + P["state"]).dropna()
        fig.add_trace(go.Scatter(x=s.index, y=s.values, mode="lines", name="Total vs seasonal path", line=dict(color=INK_PRIMARY, width=1.4, dash="dot"),
                                 hovertemplate="total %{y:+,.0f} GWh<extra></extra>"))
    fig.add_hline(y=0, line_color=BASELINE, line_width=1.2)
    fig.update_xaxes(tickformat="%b %y", tickformatstops=_DAY_TICKS, hoverformat="%a %d %b %Y")
    fig.update_yaxes(title_text="GWh vs seasonal path", tickformat="+,.0f")
    fig.update_layout(hovermode="x unified", legend=dict(orientation="h", yanchor="top", y=-0.18, x=0, font=dict(size=10)))
    return fig


def make_reservoir_verification_chart(observed: pd.Series, issues: pd.DataFrame, title: str, height: int = 320) -> go.Figure:
    """Earlier issues' model paths against what the level then did — the live check of the
    model. `issues`: issue_date, series, day, value for several issues; older issues fade."""
    fig = _base_fig(title, height=height)
    obs = observed.dropna()
    if not obs.empty:
        fig.add_trace(go.Scatter(x=obs.index, y=obs.values, mode="lines", name="Observed", line=dict(color=INK_PRIMARY, width=2),
                                 hovertemplate="observed %{y:,.0f} GWh<extra></extra>"))
    if issues.empty:
        return fig
    dates = sorted(issues["issue_date"].unique())
    n = len(dates)
    for i, d in enumerate(dates):
        g = issues[(issues["issue_date"] == d) & (issues["series"] == "model")].sort_values("day")
        b = issues[(issues["issue_date"] == d) & (issues["series"] == "baseline")].sort_values("day")
        alpha = 0.35 + 0.65 * (i + 1) / n
        lbl = f"{pd.Timestamp(d):%d %b}"
        fig.add_trace(go.Scatter(x=g["day"], y=g["value"], mode="lines", name=f"Model · {lbl}", legendgroup=lbl,
                                 line=dict(color=hex_to_rgba(RESERVOIR_MODEL_COLOR, alpha), width=1.8),
                                 hovertemplate=f"model {lbl} %{{y:,.0f}} GWh<extra></extra>"))
        if not b.empty:
            fig.add_trace(go.Scatter(x=b["day"], y=b["value"], mode="lines", name=f"Seasonal · {lbl}", legendgroup=lbl, showlegend=False,
                                     line=dict(color=hex_to_rgba(INK_MUTED, alpha), width=1, dash="dot"),
                                     hovertemplate=f"seasonal {lbl} %{{y:,.0f}} GWh<extra></extra>"))
    fig.update_xaxes(tickformat="%d %b", tickformatstops=_DAY_TICKS, hoverformat="%a %d %b %Y")
    fig.update_yaxes(title_text="GWh", tickformat=",.0f")
    fig.update_layout(hovermode="x unified", legend=dict(orientation="h", yanchor="top", y=-0.15, x=0, font=dict(size=10)))
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# POWER DEMAND — load vs temperature, temperature sensitivity
# ══════════════════════════════════════════════════════════════════════════════
# Colour jobs: in the scatter, which year (or month) a day belongs to; in the
# sensitivity charts, the direction of the temperature shift — colder blue, warmer
# red, whatever the sign of the load change it produces.
POWER_COLD_COLOR = DIV_NEG
POWER_WARM_COLOR = DIV_POS
# one hue per month, by season: winter blues, spring greens, summer yellow to red, autumn violets
POWER_MONTH_COLORS = ["#184f95", "#2a78d6", "#1baf7a", "#008300", "#8fbf2f", "#eda100",
                      "#eb6834", "#e34948", "#e87ba4", "#a45fc4", "#4a3aa7", "#0d366b"]


def power_group_colours(labels: list[str], by_month: bool = False) -> dict[str, str]:
    """Fixed colour per scatter group. Months: the seasonal wheel. Years: the categorical
    hues while they last, beyond that a light-to-dark blue ramp with the latest year red."""
    if by_month:
        return {l: POWER_MONTH_COLORS[MONTH_NAMES.index(l)] for l in labels}
    if len(labels) <= len(CATEGORICAL):
        return {l: CATEGORICAL[i] for i, l in enumerate(labels)}
    return dict(zip(labels, hydro_recent_colours(len(labels) - 1) + [HYDRO_CURRENT_RED]))


def make_load_scatter(points: pd.DataFrame, curves: dict[str, tuple], colours: dict[str, str], title: str,
                      x_title: str = "Temperature (°C)", recent: pd.DataFrame | None = None) -> go.Figure:
    """Daily load against temperature, one colour per group (year or month), with each
    group's fitted curve. `points`: x, load (MW), group, day; `curves`: group -> (x, MW).
    `recent` (x, load, day): the latest days, drawn on top as a path in date order,
    the dots growing towards the last one, which carries its date."""
    fig = _base_fig(title, height=520)
    for g in colours:
        d = points[points["group"] == g]
        if d.empty:
            continue
        fig.add_trace(go.Scattergl(x=d["x"], y=d["load"] / 1000.0, mode="markers", name=g, legendgroup=g,
                                   marker=dict(size=5, color=hex_to_rgba(colours[g], 0.45), line=dict(width=0)),
                                   customdata=d["day"].dt.strftime("%a %d %b %Y"),
                                   hovertemplate="%{customdata}<br>%{x:.1f} °C · %{y:.1f} GW<extra>" + g + "</extra>"))
    for g, (xs, ys) in curves.items():
        fig.add_trace(go.Scatter(x=xs, y=np.asarray(ys) / 1000.0, mode="lines", name=f"{g} fit", legendgroup=g,
                                 showlegend=False, line=dict(color=colours.get(g, INK_PRIMARY), width=2.6),
                                 hovertemplate=g + " fit · %{x:.1f} °C · %{y:.1f} GW<extra></extra>"))
    if recent is not None and not recent.empty:
        r = recent.sort_values("day")
        n = len(r)
        fig.add_trace(go.Scatter(x=r["x"], y=r["load"] / 1000.0, mode="lines+markers+text", name=f"Last {n} days",
                                 line=dict(color=INK_PRIMARY, width=1.4, dash="dot"),
                                 marker=dict(size=list(np.linspace(7, 11, n - 1)) + [16] if n > 1 else [16],
                                             color=INK_PRIMARY, line=dict(color="#ffffff", width=1.5)),
                                 text=[""] * (n - 1) + [f"<b>{r['day'].iloc[-1]:%d %b}</b>"], textposition="top center",
                                 textfont=dict(size=12, color=INK_PRIMARY),
                                 customdata=r["day"].dt.strftime("%a %d %b %Y"),
                                 hovertemplate="%{customdata}<br>%{x:.1f} °C · %{y:.1f} GW<extra>latest days</extra>"))
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(title_text=x_title)
    fig.update_yaxes(title_text="Load (GW, daily mean)")
    return fig


def make_load_slope_heatmap(slope: pd.DataFrame, r2: pd.DataFrame, title: str, min_r2: float = 0.15) -> go.Figure:
    """Year × month grid of the load change per °C (MW). Blue = load rises as it gets
    colder (heating), red = load rises as it gets warmer (cooling); a month whose line
    explains less than `min_r2` of its days keeps its colour but loses its number."""
    if slope.empty:
        return _base_fig(title, height=300)
    slope = slope.reindex(columns=range(1, 13))
    r2 = r2.reindex(index=slope.index, columns=slope.columns)
    z = slope.values.astype(float)
    lim = max(float(np.nanmax(np.abs(z))) if np.isfinite(z).any() else 1.0, 1.0)
    text = [[("" if not np.isfinite(v) or not (q >= min_r2) else f"{v:+,.0f}") for v, q in zip(zr, qr)]
            for zr, qr in zip(z, r2.values.astype(float))]
    fig = go.Figure(go.Heatmap(
        z=z, x=MONTH_NAMES, y=[str(int(y)) for y in slope.index], customdata=r2.values.astype(float),
        colorscale=DIVERGING_SCALE, zmid=0, zmin=-lim, zmax=lim, text=text, texttemplate="%{text}",
        textfont=dict(size=10, color=INK_PRIMARY), colorbar=dict(title="MW/°C", thickness=12), xgap=2, ygap=2,
        hovertemplate="%{y} %{x}<br>%{z:+,.0f} MW per °C · R² %{customdata:.2f}<extra></extra>",
    ))
    fig.update_layout(**PLOTLY_LAYOUT, title=dict(text=title, font=dict(size=14)),
                      height=max(280, 60 + 26 * len(slope.index)))
    fig.update_layout(hovermode="closest")
    fig.update_yaxes(autorange="reversed")
    return fig


def make_sensitivity_bars(labels: list[str], colder: list[float], warmer: list[float], delta: float,
                          title: str) -> go.Figure:
    """Mean load change over the window per country, for the forecast `delta` °C colder
    and warmer — two bars per country, so an asymmetric response (near a knot) shows."""
    fig = _base_fig(title, height=340)
    if not labels:
        return fig
    for name, vals, col in ((f"{delta:g} °C colder", colder, POWER_COLD_COLOR), (f"{delta:g} °C warmer", warmer, POWER_WARM_COLOR)):
        fig.add_trace(go.Bar(x=labels, y=vals, name=name, marker_color=col, marker_line_width=0,
                             text=[("" if v is None or np.isnan(v) else f"{v:+,.0f}") for v in vals],
                             textposition="outside", textfont=dict(color=INK_PRIMARY, size=10),
                             hovertemplate="%{x} · " + name + "<br>%{y:+,.0f} MW<extra></extra>"))
    fig.add_hline(y=0, line_color=BASELINE, line_width=1.2)
    fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.05, hovermode="closest")
    fig.update_yaxes(title_text="Δ load (MW, window mean)")
    return fig


def make_sensitivity_days(days: pd.DataFrame, delta: float, w_start, w_end, title: str) -> go.Figure:
    """One country, day by day: the temperature forecast (members' P10–P90, normal) on
    top, the load change for the forecast `delta` °C colder / warmer underneath, the
    window shaded. `days`: day, temp, temp_p10, temp_p90, temp_normal, d_cold, d_warm."""
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.45, 0.55], vertical_spacing=0.08,
                        subplot_titles=("Temperature forecast", f"Load change for ±{delta:g} °C"))
    layout = {k: v for k, v in PLOTLY_LAYOUT.items() if k not in ("xaxis", "yaxis")}
    fig.update_layout(**layout, title=dict(text=title, font=dict(size=14)), height=470, barmode="group", bargap=0.25)
    d = days.sort_values("day")
    if d["temp_p10"].notna().any():
        fig.add_trace(go.Scatter(x=d["day"], y=d["temp_p90"], mode="lines", line=dict(width=0), showlegend=False,
                                 hoverinfo="skip"), row=1, col=1)
        fig.add_trace(go.Scatter(x=d["day"], y=d["temp_p10"], mode="lines", line=dict(width=0), fill="tonexty",
                                 fillcolor=hex_to_rgba(CAT_BLUE, ENS_FAN_ALPHA["outer"]), name="Members P10–P90",
                                 hovertemplate="P10 %{y:.1f} °C<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(x=d["day"], y=d["temp"], mode="lines+markers", name="Ensemble mean",
                             line=dict(color=CAT_BLUE, width=2.4), marker=dict(size=5),
                             hovertemplate="mean %{y:.1f} °C<extra></extra>"), row=1, col=1)
    if d["temp_normal"].notna().any():
        fig.add_trace(go.Scatter(x=d["day"], y=d["temp_normal"], mode="lines", name="Normal",
                                 line=dict(color=INK_PRIMARY, width=1.6, dash="dash"),
                                 hovertemplate="normal %{y:.1f} °C<extra></extra>"), row=1, col=1)
    for name, col, colour in ((f"{delta:g} °C colder", "d_cold", POWER_COLD_COLOR), (f"{delta:g} °C warmer", "d_warm", POWER_WARM_COLOR)):
        fig.add_trace(go.Bar(x=d["day"], y=d[col], name=name, marker_color=colour, marker_line_width=0,
                             hovertemplate=name + " %{y:+,.0f} MW<extra></extra>"), row=2, col=1)
    fig.add_hline(y=0, line_color=BASELINE, line_width=1.2, row=2, col=1)
    half = pd.Timedelta(hours=12)
    for row in (1, 2):
        fig.add_vrect(x0=pd.Timestamp(w_start) - half, x1=pd.Timestamp(w_end) + half, fillcolor=INK_MUTED, opacity=0.08,
                      line_width=0, row=row, col=1)
        fig.update_xaxes(gridcolor=GRIDLINE, linecolor=GRIDLINE, tickfont=dict(color=INK_MUTED, size=10),
                         tickformat="%a %d", row=row, col=1)
    fig.update_yaxes(title_text="°C", gridcolor=GRIDLINE, linecolor=GRIDLINE, tickfont=dict(color=INK_MUTED, size=10), row=1, col=1)
    fig.update_yaxes(title_text="Δ MW", gridcolor=GRIDLINE, linecolor=GRIDLINE, tickfont=dict(color=INK_MUTED, size=10),
                     tickformat=",.0f", row=2, col=1)
    for ann in fig.layout.annotations:
        ann.font = dict(size=11, color=INK_SECONDARY)
    return fig


# Load forecast view: the provider's forecast in its model's hue, the own curve's in
# green whatever the model, the actual in ink, the normal dashed.
POWER_MODEL_COLORS = {"EC-ENS": CAT_BLUE, "AIFS-ENS": CAT_ORANGE}
POWER_OWN_COLOR = CAT_GREEN


def make_load_forecast_chart(actual: pd.DataFrame, latest: pd.DataFrame, own_latest: pd.DataFrame | None,
                             past: pd.DataFrame | None, corrected: pd.DataFrame | None, issue, model: str,
                             lead_label: str, title: str) -> go.Figure:
    """The load forecasts in front of the actual: the actual days (ink) and the normal
    (dashed) over the whole span; the latest issue — the provider's in the model's
    colour, the own curve's on the same temperature in green, and, off by default, the
    provider's minus its recent bias per lead day; on the past days what both had
    forecast for them at the chosen lead (hollow markers), the hits and misses behind
    the scores. `actual`: day, load, load_normal (MW); `latest`: day, load; `own_latest`:
    day, own; `past`: day, load, own; `corrected`: day, load."""
    colour = POWER_MODEL_COLORS.get(model, CAT_BLUE)
    fig = _base_fig(title, height=440)
    a = actual.sort_values("day")
    if a["load_normal"].notna().any():
        fig.add_trace(go.Scatter(x=a["day"], y=a["load_normal"] / 1000.0, mode="lines", name="Normal",
                                 line=dict(color=INK_MUTED, width=1.4, dash="dash"),
                                 hovertemplate="normal %{y:,.1f} GW<extra></extra>"))
    act = a.dropna(subset=["load"])
    fig.add_trace(go.Scatter(x=act["day"], y=act["load"] / 1000.0, mode="lines+markers", name="Actual",
                             line=dict(color=INK_PRIMARY, width=2.4), marker=dict(size=5),
                             hovertemplate="actual %{y:,.1f} GW<extra></extra>"))
    if past is not None and not past.empty:
        for col, name, c, symbol in (("load", f"Provider at {lead_label}", colour, "circle"),
                                     ("own", f"Own curve at {lead_label}", POWER_OWN_COLOR, "diamond")):
            p = past.dropna(subset=[col])
            if not p.empty:
                fig.add_trace(go.Scatter(x=p["day"], y=p[col] / 1000.0, mode="markers", name=name,
                                         marker=dict(size=9, symbol=symbol, color="rgba(0,0,0,0)", line=dict(color=c, width=2)),
                                         hovertemplate=name.lower() + " %{y:,.1f} GW<extra></extra>"))
    if latest is not None and not latest.empty:
        lt = latest.sort_values("day")
        fig.add_trace(go.Scatter(x=lt["day"], y=lt["load"] / 1000.0, mode="lines+markers",
                                 name=f"Provider · {model} {issue:%a %d %b %H}z", line=dict(color=colour, width=2.6),
                                 marker=dict(size=5), hovertemplate="provider %{y:,.1f} GW<extra></extra>"))
    if own_latest is not None and not own_latest.empty:
        ol = own_latest.sort_values("day")
        fig.add_trace(go.Scatter(x=ol["day"], y=ol["own"] / 1000.0, mode="lines+markers",
                                 name=f"Own curve · {model} temperature", line=dict(color=POWER_OWN_COLOR, width=2.6),
                                 marker=dict(size=5, symbol="diamond"), hovertemplate="own curve %{y:,.1f} GW<extra></extra>"))
    if corrected is not None and not corrected.empty:
        fig.add_trace(go.Scatter(x=corrected["day"], y=corrected["load"] / 1000.0, mode="lines",
                                 name="Provider minus its recent bias", line=dict(color=colour, width=2, dash="dot"),
                                 visible="legendonly", hovertemplate="provider minus its bias %{y:,.1f} GW<extra></extra>"))
    fig.add_vline(x=pd.Timestamp(issue).normalize().to_pydatetime(), line_color=BASELINE, line_width=1, line_dash="dot")
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(tickformat="%a %d %b")
    fig.update_yaxes(title_text="GW (daily mean)", tickformat=",.0f")
    return fig


def make_skill_by_lead(lines: list[tuple[str, str, str, pd.DataFrame]], title: str) -> go.Figure:
    """Bias (left) and mean absolute error (right) per lead day, the forecasts side by
    side on the same target days. `lines`: (name, colour, dash, frame) with frame:
    lead_day, bias, mae (MW), bias_pct, mae_pct, n."""
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.1,
                        subplot_titles=("Bias — forecast minus actual (MW)", "Mean absolute error (MW)"))
    layout = {k: v for k, v in PLOTLY_LAYOUT.items() if k not in ("xaxis", "yaxis", "hovermode")}
    fig.update_layout(**layout, title=dict(text=title, font=dict(size=14)), height=380, hovermode="x unified")
    for name, colour, dash, d in lines:
        if d is None or d.empty:
            continue
        for col, pct, c, fmt in (("bias", "bias_pct", 1, "%{y:+,.0f} MW (%{customdata[0]:+.1f} %)"),
                                 ("mae", "mae_pct", 2, "%{y:,.0f} MW (%{customdata[0]:.1f} %)")):
            fig.add_trace(go.Scatter(x=d["lead_day"], y=d[col], mode="lines+markers", name=name, legendgroup=name,
                                     showlegend=c == 1, line=dict(color=colour, width=2.4 if dash == "solid" else 1.6, dash=dash),
                                     marker=dict(size=6 if dash == "solid" else 4),
                                     customdata=np.column_stack([d[pct], d["n"]]),
                                     hovertemplate=f"{name} {fmt} · %{{customdata[1]}} days<extra></extra>"),
                          row=1, col=c)
    fig.add_hline(y=0, line_color=BASELINE, line_width=1.2, row=1, col=1)
    for c in (1, 2):
        fig.update_xaxes(title_text="Lead day (D+n)", title_font=dict(size=11, color=INK_SECONDARY), dtick=1,
                         zeroline=False, gridcolor=GRIDLINE, linecolor=GRIDLINE,
                         tickfont=dict(color=INK_MUTED, size=10), row=1, col=c)
        fig.update_yaxes(tickformat=",.0f", gridcolor=GRIDLINE, linecolor=GRIDLINE, tickfont=dict(color=INK_MUTED, size=10),
                         rangemode="tozero" if c == 2 else "normal", row=1, col=c)
    for ann in fig.layout.annotations:
        ann.font = dict(size=11, color=INK_SECONDARY)
    return fig


def make_daily_error_chart(d: pd.DataFrame, model: str, title: str) -> go.Figure:
    """Day by day over the scored window at one lead: the provider's and the own
    curve's error (bars side by side, forecast minus actual), the part the temperature
    error alone accounts for (that error × the country's MW per °C, ink line) and the
    temperature error itself (°C, right axis, dotted — the two forecasts share it).
    Frame: day, err, err_own, temp_err, err_temp (NaN without a curve)."""
    from plotly.subplots import make_subplots

    colour = POWER_MODEL_COLORS.get(model, CAT_BLUE)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    layout = {k: v for k, v in PLOTLY_LAYOUT.items() if k != "hovermode"}
    fig.update_layout(**layout, title=dict(text=title, font=dict(size=14)), height=380, bargap=0.2, barmode="group",
                      hovermode="x unified")
    fig.add_trace(go.Bar(x=d["day"], y=d["err"], name="Provider", marker_color=hex_to_rgba(colour, 0.85),
                         marker_line_width=0, hovertemplate="provider %{y:+,.0f} MW<extra></extra>"), secondary_y=False)
    if d["err_own"].notna().any():
        fig.add_trace(go.Bar(x=d["day"], y=d["err_own"], name="Own curve", marker_color=hex_to_rgba(POWER_OWN_COLOR, 0.85),
                             marker_line_width=0, hovertemplate="own curve %{y:+,.0f} MW<extra></extra>"), secondary_y=False)
    if d["err_temp"].notna().any():
        fig.add_trace(go.Scatter(x=d["day"], y=d["err_temp"], mode="lines+markers", name="From the temperature error",
                                 line=dict(color=INK_PRIMARY, width=2), marker=dict(size=5),
                                 hovertemplate="from temperature %{y:+,.0f} MW<extra></extra>"), secondary_y=False)
    fig.add_trace(go.Scatter(x=d["day"], y=d["temp_err"], mode="lines", name="Temperature error (°C)",
                             line=dict(color=INK_MUTED, width=1.6, dash="dot"),
                             hovertemplate="temperature error %{y:+.1f} °C<extra></extra>"), secondary_y=True)
    fig.add_hline(y=0, line_color=BASELINE, line_width=1.2)
    fig.update_xaxes(tickformat="%a %d %b")
    # both axes share their zero: the MW range padded, the °C range the same shape scaled
    mw = np.concatenate([d[c].to_numpy(float) for c in ("err", "err_own", "err_temp")] + [np.array([0.0])])
    lo, hi = float(np.nanmin(mw)), float(np.nanmax(mw))
    pad = 0.12 * max(hi - lo, 1.0)
    lo, hi = lo - (pad if lo < 0 else 0.0), hi + (pad if hi > 0 else 0.0)
    lim_t = max(float(np.nanmax(np.abs(d["temp_err"]))) if d["temp_err"].notna().any() else 0.0, 0.5) * 1.15
    k = lim_t / max(abs(lo), abs(hi))
    fig.update_yaxes(title_text="MW", tickformat=",.0f", range=[lo, hi], secondary_y=False)
    fig.update_yaxes(title_text="°C", range=[lo * k, hi * k], showgrid=False, zeroline=False,
                     tickfont=dict(color=INK_MUTED, size=10), secondary_y=True)
    return fig


def make_response_curve(xs: np.ndarray, ys: np.ndarray, partial: pd.DataFrame, window: pd.DataFrame, delta: float,
                        title: str, x_title: str = "Temperature (°C)") -> go.Figure:
    """Where the forecast sits on the country's curve: the fitted response (a working
    day, at the window's time of year), recent actual days adjusted to the same footing
    behind it, the window's days as markers and the ±`delta` °C band around their mean.
    `partial`: x, load (MW); `window`: x, load (MW), day."""
    fig = _base_fig(title, height=470)
    if partial is not None and not partial.empty:
        fig.add_trace(go.Scattergl(x=partial["x"], y=partial["load"] / 1000.0, mode="markers", name="Actual days, season-adjusted",
                                   marker=dict(size=4, color=hex_to_rgba(INK_MUTED, 0.35)), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=xs, y=np.asarray(ys) / 1000.0, mode="lines", name="Fitted response",
                             line=dict(color=INK_PRIMARY, width=2.6),
                             hovertemplate="%{x:.1f} °C · %{y:.1f} GW<extra></extra>"))
    if window is not None and not window.empty:
        mid = float(window["x"].mean())
        fig.add_vrect(x0=mid - delta, x1=mid + delta, fillcolor=CAT_ORANGE, opacity=0.12, line_width=0)
        fig.add_trace(go.Scatter(x=window["x"], y=window["load"] / 1000.0, mode="markers", name="Forecast days in the window",
                                 marker=dict(size=10, color=CAT_ORANGE, line=dict(color="#ffffff", width=1.2)),
                                 customdata=window["day"].dt.strftime("%a %d %b"),
                                 hovertemplate="%{customdata}<br>%{x:.1f} °C · %{y:.1f} GW<extra></extra>"))
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(title_text=x_title)
    fig.update_yaxes(title_text="Load (GW, working day)")
    return fig
