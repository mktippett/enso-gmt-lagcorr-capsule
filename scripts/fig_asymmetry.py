# %% [markdown]
# # Asymmetry of the warm and cool ENSO composites
#
# Fig. S10: `figures/asymmetry-hovmoller.pdf`
#
# The statistic is θ = mean(warm) + mean(cool) − 2 mean(neutral), which is zero
# when the warm and cool responses are equal and opposite about the neutral
# state, and does not depend on the anomaly baseline.
#
# Significance: two-sided bootstrap test in which warm, cool and neutral years
# are resampled with replacement within their own group (10,000 resamples,
# seed 42). θ = 0 is a linear contrast rather than a statement of
# exchangeability, so a permutation test does not apply. The non-studentized
# bootstrap is calibrated for equal numbers of warm and cool years, which holds
# here (16 each). White dots 0.01 ≤ p < 0.05, black dots p < 0.01.

# %%
import numpy as np
import xarray as xr

from lib import (ENSO_COOL, ENSO_WARM, MONTH_LETTERS, NMONTHS, TLAT, composite_anomalies,
                 extract_windows, format_lat, format_lon, plt, roll_longitude, savefig)

NBOOT = 10_000
SEED = 42


def asymmetry_bootstrap(da, all_years, nboot, seed=SEED, chunk=25):
    """theta = W + C - 2N composite contrast and its two-sided three-group
    bootstrap p-value, for any field with a monthly `time` dim.

    Returns a Dataset with theta, p and the three group composites
    (dims enso_month, ...)."""
    windows = extract_windows(da, all_years, NMONTHS)
    years = windows.enso_year
    groups = {
        "warm": windows.sel(enso_year=years.isin(ENSO_WARM)),
        "cool": windows.sel(enso_year=years.isin(ENSO_COOL)),
        "neutral": windows.sel(enso_year=~years.isin(np.concatenate([ENSO_WARM, ENSO_COOL]))),
    }
    n = {g: v.sizes["enso_year"] for g, v in groups.items()}
    assert n["warm"] == len(ENSO_WARM) and n["cool"] == len(ENSO_COOL), n
    assert n["warm"] == n["cool"], f"non-studentized test needs a balanced design: {n}"
    coef = {"warm": 1.0, "cool": 1.0, "neutral": -2.0}

    comps = {g: v.mean("enso_year") for g, v in groups.items()}
    theta = sum(coef[g] * comps[g] for g in groups)

    rng = np.random.default_rng(seed)
    idx = {g: rng.integers(0, n[g], (nboot, n[g])) for g in groups}
    le = xr.zeros_like(theta, dtype=np.int64)
    ge = xr.zeros_like(theta, dtype=np.int64)
    for b0 in range(0, nboot, chunk):
        theta_b = sum(
            coef[g] * groups[g].isel(enso_year=xr.DataArray(idx[g][b0:b0 + chunk],
                                                            dims=("draw", "enso_year"))).mean("enso_year")
            for g in groups)
        le = le + (theta_b <= 0).sum("draw")
        ge = ge + (theta_b >= 0).sum("draw")
    p = np.minimum(2 * np.minimum(le, ge) / nboot, 1.0).where(theta.notnull())

    ds = xr.Dataset({"theta": theta, "p": p,
                     **{f"composite_{g}": c for g, c in comps.items()}})
    ds["theta"].attrs = {"long_name": "warm + cool - 2 neutral composite", "units": "degC"}
    ds["p"].attrs = {"long_name": "two-sided three-group bootstrap p-value for theta = 0"}
    ds.attrs.update(nboot=nboot, seed=seed, **{f"n_{g}": v for g, v in n.items()},
                    test="three-group non-studentized bootstrap (within-group resampling)")
    return ds

# %%
def stipple(ax, x, y, p):
    """White dots 0.01 <= p < 0.05, black p < 0.01 (as Fig. 3)."""
    for mask, color in [((p < 0.05) & (p >= 0.01), "w"), (p < 0.01, "k")]:
        ax.scatter(x[mask], y[mask], s=0.5, c=color, zorder=3)


def fig_hovmoller(t2_anom, all_years, nboot):
    """(a) Zonal mean vs latitude, (b) tropical mean vs longitude."""
    zonal = t2_anom.mean("longitude")
    rolled = roll_longitude(t2_anom, lon_shift=45)
    trop = (rolled.sel(latitude=slice(-TLAT, TLAT))
            .weighted(np.cos(np.deg2rad(rolled.latitude))).mean("latitude"))
    dz = asymmetry_bootstrap(zonal, all_years, nboot)
    dt = asymmetry_bootstrap(trop, all_years, nboot)

    # Separate color scales: the zonal mean's polar values would wash out the tropics.
    cbar = {"label": "W + C − 2N [°C]"}
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    ax = axs[0]
    sin_lat = np.sin(np.deg2rad(dz.latitude))
    dz.theta.assign_coords(latitude=sin_lat.values).plot(
        ax=ax, x="enso_month", robust=True, center=0, cmap="RdBu_r", cbar_kwargs=cbar)
    mon, lat = np.meshgrid(np.arange(NMONTHS), sin_lat.values)
    stipple(ax, mon, lat, dz.p.transpose("latitude", "enso_month").values)
    ax.set_xticks(np.arange(NMONTHS), MONTH_LETTERS, fontsize=8, fontfamily="DejaVu Sans Mono")
    ticks = np.arange(-75, 100, 25)
    ax.set_yticks(np.sin(np.deg2rad(ticks)), [format_lat(l) for l in ticks], fontsize=8)
    ax.set(xlabel="Month", ylabel="Latitude", title="(a) Zonal mean")

    ax = axs[1]
    dt.theta.plot(ax=ax, center=0, cmap="RdBu_r", cbar_kwargs=cbar)
    lon, mon = np.meshgrid(dt.longitude.values, np.arange(NMONTHS))
    stipple(ax, lon, mon, dt.p.transpose("enso_month", "longitude").values)
    ax.set_yticks(np.arange(NMONTHS), MONTH_LETTERS, fontsize=8, fontfamily="DejaVu Sans Mono")
    ticks = np.arange(90, 405, 45)
    ax.set_xticks(ticks, [format_lon(l) for l in ticks], fontsize=8)
    ax.set(xlabel="Longitude", ylabel="Month", title=f"(b) Tropical (±{TLAT}°) mean")

    fig.suptitle("Detrended ENSO asymmetry of temperature anomaly", fontsize=12, fontweight="bold")
    savefig(fig, "asymmetry-hovmoller.pdf")


t2_anom, all_years = composite_anomalies()
fig_hovmoller(t2_anom, all_years, NBOOT)
