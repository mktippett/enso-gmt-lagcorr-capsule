# %% [markdown]
# # Warm and cool ENSO composites of surface temperature anomalies
#
# Composites from June of year 0 through September of year +1.
#
# | Figure | Output |
# |---|---|
# | Fig. 3 a, c | `figures/zonal-mean-composite-window.pdf` |
# | Fig. 3 b, d | `figures/mean-tropics-composite-window.pdf` |
# | Fig. 4 | `figures/basin-mean-tropics-composite-window.pdf` |
# | Fig. 5 | `figures/{warm,cool}-composite-window-world-map.png` |
# | Figs. S6–S8 | Figs. 3–5 without detrending, `figures/*-nodetrend.*` |
# | Fig. S9 | `figures/{warm,cool}-composite-window-world-map-europe.png` |
#
# ENSO years follow the NOAA CPC ONI v6 table (`lib.ENSO_WARM`, `lib.ENSO_COOL`).
# Significance: two-sided permutation test against composites of the same
# number of years drawn without replacement from all complete years (1000
# permutations, seed 42). Hovmöller diagrams: white dots 0.01 ≤ p < 0.05,
# black dots p < 0.01. Line plots: open and filled markers for the same
# levels. Maps: Benjamini–Hochberg FDR control at 0.15 over all six months.

# %%
import calendar

import cartopy.crs as ccrs
import numpy as np
from matplotlib.lines import Line2D
from scipy.stats import false_discovery_control

from lib import (BASINS, ENSO_COOL, ENSO_WARM, MONTH_LETTERS, NMONTHS, START_MONTH, TLAT,
                 add_significance_marker_legend, basin_sum, composite_anomalies,
                 extract_windows, format_lat, format_lon, permutation_test_window, plt,
                 roll_longitude, savefig)

NBOOT = 1000
DEFAULT_C0 = plt.rcParams["axes.prop_cycle"].by_key()["color"][0]   # '#1f77b4'

# File-name suffix and title text, keyed by whether the anomalies are detrended.
SUFFIX = {True: "", False: "-nodetrend"}
LABEL = {True: "Detrended", False: "Not detrended"}
NOTE = {True: "", False: " (not detrended)"}

anomalies = {detrended: composite_anomalies(detrended) for detrended in (True, False)}

# %% [markdown]
# ## Zonal mean (Figs. 3 a, c and S6)

# %%
def fig_zonal_mean(t2_anom, all_years, detrended):
    """Zonal mean on a sin(latitude) axis."""
    t2_anom_zonal = t2_anom.mean('longitude')
    # Outer edges of the grid cells included in the tropical (±TLAT) means:
    # TLAT is a cell center on the 5° grid, so the cells span ±(TLAT + 2.5°).
    half_cell = float(abs(t2_anom_zonal.latitude.diff('latitude')).max()) / 2
    trop_edge = TLAT + half_cell
    sin_lat = np.sin(np.deg2rad(t2_anom_zonal.latitude))
    mon_grid, lat_grid = np.meshgrid(np.arange(NMONTHS), sin_lat.values)

    fig, axs = plt.subplots(2, 1, figsize=(6.5, 6), layout="constrained")
    for ax, state, label in zip(axs, [ENSO_WARM, ENSO_COOL], ['(a) Warm ENSO', '(c) Cool ENSO']):
        comp = extract_windows(t2_anom_zonal, state, NMONTHS).mean('enso_year')
        p = permutation_test_window(t2_anom_zonal, state, all_years, nmonths=NMONTHS, nboot=NBOOT)
        g = comp.assign_coords(latitude=sin_lat.values).plot(ax=ax, x='enso_month', vmax=0.7,
                                                             add_colorbar=False)
        sig = (p < 0.05) & (p >= 0.01)
        ax.scatter(mon_grid[sig.values.T], lat_grid[sig.values.T], s=0.5, c='w', zorder=3)
        sig = p < 0.01
        ax.scatter(mon_grid[sig.values.T], lat_grid[sig.values.T], s=0.5, c='k', zorder=3)

        ax.set_xticks(np.arange(NMONTHS), MONTH_LETTERS, fontsize=8, fontfamily="DejaVu Sans Mono")
        major_ticks = np.arange(-75, 100, 25)
        ax.set_yticks(np.sin(np.deg2rad(major_ticks)), [format_lat(l) for l in major_ticks], fontsize=8)
        ax.set_ylabel('Latitude')
        ax.set_xlabel('Month')
        ax.set_title(label)
        # Edges of the tropical cells, ±25°.
        for lat in (-trop_edge, trop_edge):
            ax.axhline(np.sin(np.deg2rad(lat)), linestyle='--', lw=1, color='gray')

    fig.colorbar(g, ax=axs, shrink=1.0, pad=0.02, aspect=30, label='[°C]')
    fig.suptitle(f'{LABEL[detrended]} zonal mean temperature anomaly', fontweight='bold', y=1.04, x=0.45)
    savefig(fig, f'zonal-mean-composite-window{SUFFIX[detrended]}.pdf', format='pdf')


for detrended, (t2_anom, all_years) in anomalies.items():
    fig_zonal_mean(t2_anom, all_years, detrended)

# %% [markdown]
# ## Tropical meridional mean (Figs. 3 b, d and S6)

# %%
def plot_hovmoller_composite(ax, da, state, all_years, title=None):
    """One composite Hovmöller panel (month vs longitude) with stippling."""
    lon_grid, mon_grid = np.meshgrid(da.longitude.values, np.arange(NMONTHS))

    comp = extract_windows(da, state, NMONTHS).mean('enso_year')
    im = comp.plot(ax=ax, vmax=None, add_colorbar=False)
    p = permutation_test_window(da, state, all_years, nmonths=NMONTHS, nboot=NBOOT)
    for mask, color in [((p < 0.05) & (p >= 0.01), 'w'), (p < 0.01, 'k')]:
        ax.scatter(lon_grid[mask], mon_grid[mask], s=0.5, c=color, zorder=3)

    ax.set_yticks(np.arange(NMONTHS), MONTH_LETTERS, fontsize=8, fontfamily="DejaVu Sans Mono")
    major_ticks = np.arange(90, 360 + 45, 45)
    ax.set_xticks(major_ticks, [format_lon(l) for l in major_ticks], fontsize=8)
    ax.set_ylabel('Month')
    ax.set_xlabel('Longitude')
    if title:
        ax.set_title(title)
    for key, basin in BASINS.items():
        if key == 'tropics':
            continue
        lo, hi = basin['lon']
        ax.axvline(lo + 1, linestyle='--', lw=1.5, color=basin['color'])
        ax.axvline(hi - 1, linestyle='--', lw=1.5, color=basin['color'])
    return im


def fig_mean_tropics(t2_anom, all_years, detrended):
    t2_rolled = roll_longitude(t2_anom, lon_shift=45)
    weights = np.cos(np.deg2rad(t2_rolled.latitude))
    t2_trop = t2_rolled.sel(latitude=slice(-TLAT, TLAT)).weighted(weights).mean('latitude')

    fig, axs = plt.subplots(2, 1, figsize=(6.5, 6), layout='constrained')
    for ax, state, label in zip(axs, [ENSO_WARM, ENSO_COOL], ['(b) Warm ENSO', '(d) Cool ENSO']):
        im = plot_hovmoller_composite(ax, t2_trop, state, all_years, title=label)
    fig.colorbar(im, ax=axs, shrink=1.0, pad=0.02, aspect=30, label='[°C]')
    fig.suptitle(f'{LABEL[detrended]} tropical meridional-mean temperature anomaly', fontweight='bold', y=1.04, x=0.45)
    savefig(fig, f'mean-tropics-composite-window{SUFFIX[detrended]}.pdf', format='pdf')


for detrended, (t2_anom, all_years) in anomalies.items():
    fig_mean_tropics(t2_anom, all_years, detrended)

# %% [markdown]
# ## Tropical regions (Figs. 4 and S7)

# %%
def plot_basin_line(ax, series, color, label, all_years):
    """Warm (solid, labeled) and cool (dashed) composites of a basin series
    against month, with open (p < 0.05) / filled (p < 0.01) markers."""
    mon_grid = np.arange(NMONTHS)
    for ifig, state in enumerate([ENSO_WARM, ENSO_COOL]):
        comp = extract_windows(series, state, NMONTHS).mean('enso_year')
        if ifig == 0:
            comp.plot(ax=ax, y='enso_month', color=color, linestyle='-', label=label)
        else:
            comp.plot(ax=ax, y='enso_month', linestyle='--', color=color)
        p = permutation_test_window(series, state, all_years, nmonths=NMONTHS, nboot=NBOOT)
        sig = (p < 0.05) & (p >= 0.01)
        ax.plot(comp[sig], mon_grid[sig], 'o', color=color, markerfacecolor="none", zorder=3)
        sig = p < 0.01
        ax.plot(comp[sig], mon_grid[sig], 'o', color=color, zorder=3)
        ax.set_yticks(np.arange(NMONTHS), MONTH_LETTERS, fontsize=8, fontfamily="DejaVu Sans Mono")


def finish_basin_panel(ax, title):
    leg1 = ax.legend(loc='upper right', fontsize=8)
    ax.add_artist(leg1)
    style_handles = [
        Line2D([0], [0], color="0.5", lw=2, ls="-", label="Warm ENSO"),
        Line2D([0], [0], color="0.5", lw=2, ls="--", label="Cool ENSO"),
    ]
    ax.legend(handles=style_handles, loc="lower right", title=None, fontsize=8)
    ax.axvline(color='gray', linestyle=':', lw=1)
    xmax = max(abs(x) for x in ax.get_xlim())   # symmetric about 0
    ax.set_xlim(-xmax, xmax)
    ax.set_xlabel('[°C]')
    ax.set_ylabel('Month')
    add_significance_marker_legend(ax, loc="lower left", sig_label=f"Significant ({100 * 0.01:1.0g}%)",
                                   nonsig_label=f"Significant ({100 * 0.05:1.0g}%)")
    ax.set_title(title)


def fig_basin_mean(t2_anom, all_years, detrended):
    """(a) Tropics, tropical Pacific, and the sum of the remote basins;
    (b) each remote basin. Basin values are area totals over tropical area."""
    remote = [k for k in BASINS if k not in {"tropical_pacific", "tropics"}]
    fig, axs = plt.subplots(1, 2, figsize=(10, 7), constrained_layout=True)

    ax = axs[0]
    remote_sum = 0.0
    for key in remote:
        remote_sum += basin_sum(t2_anom, basin_key=key)
    plot_basin_line(ax, remote_sum, DEFAULT_C0, 'Remote', all_years)
    for key in ["tropical_pacific", "tropics"]:
        plot_basin_line(ax, basin_sum(t2_anom, basin_key=key), BASINS[key]['color'],
                        BASINS[key]['label'], all_years)
    finish_basin_panel(ax, '(a) Tropics, Pacific, and remote regions')

    ax = axs[1]
    for key in remote:
        plot_basin_line(ax, basin_sum(t2_anom, basin_key=key), BASINS[key]['color'],
                        BASINS[key]['label'], all_years)
    finish_basin_panel(ax, '(b) Remote regions')

    fig.suptitle('Area-weighted regional-mean ENSO composites' + NOTE[detrended], fontsize=13, fontweight='bold')
    savefig(fig, f'basin-mean-tropics-composite-window{SUFFIX[detrended]}.pdf')


for detrended, (t2_anom, all_years) in anomalies.items():
    fig_basin_mean(t2_anom, all_years, detrended)

# %% [markdown]
# ## Maps, November–April (Figs. 5, S8 and S9)

# %%
SIX_MONTHS = slice(5, 10)   # enso_month labels 5..10 = Nov..Apr (0 = June)
FDR = 0.15


def fdr_masked_composite(t2_anom, state, all_years):
    """Nov–Apr composite masked to BH-adjusted p <= FDR; also returns the
    largest raw p-value kept."""
    comp = extract_windows(t2_anom, state, NMONTHS).mean('enso_year')
    p = permutation_test_window(t2_anom, state, all_years, nmonths=NMONTHS, nboot=NBOOT)
    comp = comp.sel(enso_month=SIX_MONTHS)
    p = p.sel(enso_month=SIX_MONTHS)

    valid = np.isfinite(p.values)
    p_fdr = np.full(p.shape, np.nan)
    p_fdr[valid] = false_discovery_control(p.values[valid], method="bh")
    keep = p_fdr <= FDR
    pmax = np.max(p.where(keep)).values
    return comp.where(keep), pmax


def fig_world_maps(t2_anom, all_years, detrended):
    month_labels = [calendar.month_abbr[(START_MONTH - 1 + i) % 12 + 1] for i in range(NMONTHS)][5:11]
    extent = [-15, 35, 35, 70]   # Europe: lon_min, lon_max, lat_min, lat_max

    for state, name, title in [(ENSO_COOL, 'cool', 'Cool'), (ENSO_WARM, 'warm', 'Warm')]:
        comp, pmax = fdr_masked_composite(t2_anom, state, all_years)

        # Global
        g = comp.plot(col='enso_month', col_wrap=3, vmax=2, transform=ccrs.PlateCarree(),
                      subplot_kws={'projection': ccrs.Robinson(central_longitude=5)},
                      aspect=1.8, size=2.5, cbar_kwargs={'label': '(°C)'})
        for imonth, ax in enumerate(g.axs.flat):
            ax.coastlines(resolution="110m", linewidth=0.5)
            ax.set_title(month_labels[imonth])
        g.fig.suptitle(f'{title} ENSO temperature anomaly composites (FDR={FDR}; $p_{{max}}$={pmax:.3f})' + NOTE[detrended],
                       x=0.4, y=1.02, fontsize=12)
        savefig(g.fig, f'{name}-composite-window-world-map{SUFFIX[detrended]}.png', format='png', dpi=200)

        if not detrended:
            continue

        # Europe. Longitudes relabeled to −180–180 because the box spans 0°.
        lon_min, lon_max, lat_min, lat_max = extent
        comp_pm = comp.assign_coords(longitude=(comp.longitude + 180) % 360 - 180).sortby('longitude')
        comp_eu = comp_pm.sel(longitude=slice(lon_min, lon_max), latitude=slice(lat_min, lat_max))
        assert float(comp_eu.longitude.min()) < 0 < float(comp_eu.longitude.max())
        style = {} if name == 'cool' else {'vmin': -1.2, 'cmap': 'RdBu_r'}
        g = comp_eu.plot(col='enso_month', col_wrap=3, vmax=1.2, **style,
                         transform=ccrs.PlateCarree(),
                         subplot_kws={'projection': ccrs.LambertConformal(central_longitude=10.0,
                                                                          central_latitude=50.0)},
                         aspect=0.9, size=2)
        for imonth, ax in enumerate(g.axs.flat):
            ax.coastlines(resolution="110m", linewidth=0.5)
            ax.set_title(month_labels[imonth])
            ax.set_extent(extent, ccrs.Geodetic())
        g.fig.suptitle(f'{title} ENSO temperature anomaly composites', x=0.45, y=1.04, fontsize=12)
        savefig(g.fig, f'{name}-composite-window-world-map-europe.png', format='png', dpi=200)


for detrended, (t2_anom, all_years) in anomalies.items():
    fig_world_maps(t2_anom, all_years, detrended)
