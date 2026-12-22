# %% [markdown]
# # Maps of the lag correlation of Niño-3.4 with surface temperature
#
# | Figure | Output |
# |---|---|
# | Fig. S2 (detrended) | `figures/lag-corr-maps.png` |
# | Fig. S3 (tendencies) | `figures/lag-corr-maps-diff.png` |
#
# Significance: two-sided bootstrap p-values from 100 resamples of June–May
# year blocks (seed 42). Black dots p < 0.01, white dots 0.01 ≤ p < 0.05.
# Panel titles give the area-weighted global mean of the correlation; the lag
# with the largest global mean is in bold.

# %%
import cartopy.crs as ccrs
import numpy as np
import xarray as xr

from lib import (ac_ci_with_loop, global_mean, lagged, load_grid, load_series, my_diff, plt,
                 savefig)

NBOOT = 100
LMAX_PLOT = 12           # panels: lags 0..11
CENTRAL_LONGITUDE = 205


def plot_lag_maps(c, p, vmax, sig_black, suptitle, outname):
    """sig_black: p threshold for black dots (white dots, 0.01 <= p < 0.05,
    are drawn on top)."""
    global_means = [global_mean(c.sel(lag=lag)) for lag in np.arange(LMAX_PLOT)]
    max_lag = int(np.argmax(global_means))

    lon2, lat2 = np.meshgrid(c.longitude, c.latitude)
    s = 1
    data_proj = ccrs.PlateCarree()
    map_proj = ccrs.PlateCarree(central_longitude=CENTRAL_LONGITUDE)
    fig, axs = plt.subplots(4, 3, sharex=True, sharey=True, figsize=(11, 8),
                            subplot_kw={"projection": map_proj}, constrained_layout=True)

    for lag in np.arange(LMAX_PLOT):
        ax = axs.flatten()[lag]
        c0 = c.sel(lag=lag)
        gm = global_means[lag]
        g = c0.plot(ax=ax, vmax=vmax, add_colorbar=False, transform=data_proj)
        ax.set_title(f'lag={lag}, global mean = {gm:.3f}', fontsize=8,
                     fontweight='bold' if lag == max_lag else 'normal')
        ax.set_xlabel('')
        ax.set_ylabel('')
        ax.set_xticks([])
        ax.set_yticks([])
        ax.coastlines(resolution="110m", linewidth=0.25)
        p0 = p.sel(lag=lag)
        dot = p0 < sig_black
        ax.scatter(lon2[dot], lat2[dot], s=s, color='k', marker='.', transform=data_proj)
        dot = (p0 >= 0.01) & (p0 < 0.05)
        ax.scatter(lon2[dot], lat2[dot], s=s, color='w', marker='.', transform=data_proj)

    fig.colorbar(g, ax=axs[:, :], orientation="vertical", pad=0.02, aspect=30, label='correlation')
    fig.suptitle(suptitle, fontweight='bold')
    savefig(fig, outname, format='png', dpi=200)


ds = xr.merge([load_series()[["n34a", "n34a_detrend"]], load_grid()])
lag = lagged(ds[["ta", "ta_detrend"]]).sel(lag=slice(0, LMAX_PLOT))

# %% [markdown]
# ## Fig. S2: detrended surface temperature

# %%
# Black dots are drawn for p < 0.05 and then covered by white ones for
# 0.01 <= p < 0.05, leaving black visible only for p < 0.01.
c, _, _, p = ac_ci_with_loop(ds.n34a_detrend, lag.ta_detrend, nboot=NBOOT, dim='time')
plot_lag_maps(c, p, vmax=1, sig_black=0.05,
              suptitle='Lag correlation with detrended surface temperature',
              outname='lag-corr-maps.png')

# %% [markdown]
# ## Fig. S3: surface temperature tendencies

# %%
c, _, _, p = ac_ci_with_loop(ds.n34a, my_diff(lag.ta), nboot=NBOOT, dim='time')
plot_lag_maps(c, p, vmax=0.4, sig_black=0.01,
              suptitle='Lag correlation with surface temperature tendencies',
              outname='lag-corr-maps-diff.png')
