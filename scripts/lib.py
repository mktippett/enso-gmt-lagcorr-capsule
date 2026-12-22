"""Data loading, region definitions, statistics and plotting helpers shared by
the analysis scripts."""
import calendar
import functools
import string
from datetime import datetime

import cartopy
import cartopy.crs as ccrs
import matplotlib
import numpy as np
import xarray as xr

# Headless rendering. Other backends (e.g. macOS) lay out text slightly
# differently, so figures would not match the reference copies.
matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D

from config import DATA_DIR, FIGURES_DIR, LMAX, PERIOD, SST_PATH, TEMPERATURE_PATH, VALUES_DIR

# Coastlines, land and borders come from data/shapefiles, not from a download.
cartopy.config["pre_existing_data_dir"] = DATA_DIR

MONTH_STR = [datetime(2019, m, 1).strftime("%b") for m in range(1, 13)]
M_STR = [w[0] for w in MONTH_STR]                      # J F M A ...
FIG_LETTERS = [f"({a}) " for a in string.ascii_lowercase]

# ---------------------------------------------------------------------------
# Regions
# ---------------------------------------------------------------------------
TLAT = 22.5   # tropical latitude bound (degrees)

# Tropical basins: longitude bounds in 0–360°E (Africa wraps past 360).
# No box covers 130–175°E, so the boxes do not add up to the whole tropics.
BASINS = {
    'indian_ocean': {
        'lon': (45, 90),
        'label': 'Indian Ocean',
        'color': '#2ca02c',
        'shortname': 'IO',
    },
    'south_china_sea': {
        'lon': (90, 130),
        'label': 'South China Sea',
        'color': '#9467bd',
        'shortname': 'SCS',
    },
    'tropical_pacific': {
        'lon': (175, 280),
        'label': 'Tropical Pacific',
        'color': '#d62728',
        'shortname': 'Pac',
    },
    'tropical_atlantic': {
        'lon': (320, 360),
        'label': 'Tropical Atlantic',
        'color': '#1f77b4',
        'shortname': 'Atl',
    },
    'south_america': {
        'lon': (280, 320),
        'label': 'South America',
        'color': 'orange',
        'shortname': 'SA',
    },
    'africa': {
        'lon': (360, 405),
        'label': 'Africa',
        'color': '#bcbd22',
        'shortname': 'Africa',
    },
    'tropics': {
        'lon': (0, 360),
        'label': 'Tropics',
        'color': 'k',
        'shortname': 'Tropics',
    },
}


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------
def savefig(fig, name, **kwargs):
    """Save to FIGURES_DIR/name; PDFs carry no CreationDate, so reruns are byte-stable."""
    if name.endswith('.pdf'):
        kwargs.setdefault('metadata', {'CreationDate': None})
    fig.savefig(FIGURES_DIR / name, bbox_inches='tight', **kwargs)
    print(f"wrote {name}")


def write_values(name, text):
    """Write a text file of computed values to VALUES_DIR/name and echo it."""
    (VALUES_DIR / name).write_text(text, encoding="utf-8")
    print(text)
    print(f"wrote {name}")


def draw_lonlat_box(ax, lon1, lon2, lat1, lat2, n=200, crs=None, **plot_kwargs):
    """Draw a latitude-longitude box on a Cartopy GeoAxes.

    lon/lat bounds are in degrees in `crs` (default PlateCarree). Edges are
    drawn with `n` points so they curve correctly in projected views.
    `plot_kwargs` go to `ax.plot`; a `label` is attached to the bottom edge
    only. Returns the four line artists [bottom, top, left, right].
    """
    if crs is None:
        crs = ccrs.PlateCarree()

    lat_lo, lat_hi = sorted([lat1, lat2])
    lons = np.linspace(lon1, lon2, n)
    lats = np.linspace(lat_lo, lat_hi, n)

    label = plot_kwargs.pop('label', None)
    artists = []
    artists += ax.plot(lons, np.full_like(lons, lat_lo), transform=crs, label=label, **plot_kwargs)
    artists += ax.plot(lons, np.full_like(lons, lat_hi), transform=crs, **plot_kwargs)
    artists += ax.plot(np.full_like(lats, lon1), lats, transform=crs, **plot_kwargs)
    artists += ax.plot(np.full_like(lats, lon2), lats, transform=crs, **plot_kwargs)
    return artists


def add_significance_marker_legend(
    ax, *, sig_label="Significant (5%)", nonsig_label="Not significant",
    title="", loc="upper right", color="0.5", markersize=6,
    keep_existing_legend=True, existing_legend_kwargs=None, marker="o",
    frameon=False, fontsize=8,
):
    """Add a legend explaining filled vs open markers, preserving any
    existing legend on `ax`. Returns the new marker-key legend."""
    if keep_existing_legend:
        main_leg = ax.get_legend()
        if main_leg is None and existing_legend_kwargs is not None:
            main_leg = ax.legend(**existing_legend_kwargs)
        if main_leg is not None:
            ax.add_artist(main_leg)

    handles = [
        Line2D([0], [0], marker=marker, linestyle="None",
               markerfacecolor=color, markeredgecolor=color,
               markersize=markersize, label=sig_label),
        Line2D([0], [0], marker=marker, linestyle="None",
               markerfacecolor="none", markeredgecolor=color,
               markersize=markersize, label=nonsig_label),
    ]
    return ax.legend(handles=handles, loc=loc, title=title, frameon=frameon, fontsize=fontsize)


# ---------------------------------------------------------------------------
# Area averages (cos-latitude weighted)
# ---------------------------------------------------------------------------
def n34_average(x):
    """Niño-3.4 box: 5°S–5°N, 190–240°E."""
    x = x.sortby("latitude")
    weights = np.cos(np.deg2rad(x.latitude))
    y = x.sel(longitude=slice(190, 240)).sel(latitude=slice(-5, 5)).weighted(weights).mean(['longitude', 'latitude'])
    y.attrs = x.attrs.copy()
    return y


def tropical_average(x, tlat=TLAT):
    x = x.sortby("latitude")
    weights = np.cos(np.deg2rad(x.latitude))
    y = x.sel(latitude=slice(-tlat, tlat)).weighted(weights).mean(['longitude', 'latitude'])
    y.attrs = x.attrs.copy()
    return y


def global_mean(x):
    weights = np.cos(np.deg2rad(x.latitude))
    y = x.weighted(weights).mean(['longitude', 'latitude'])
    y.attrs = x.attrs.copy()
    return y


# ---------------------------------------------------------------------------
# Time-series operations
# ---------------------------------------------------------------------------
def remove_climatology(da, units='degC', long_name=None):
    """Subtract the calendar-month mean over the full length of `da`."""
    da = da.groupby('time.month') - da.groupby('time.month').mean('time')
    da.attrs['units'] = units
    da.attrs['long_name'] = long_name
    return da


def detrend(da, deg=1):
    """Remove a least-squares polynomial trend in time."""
    trend = da.polyfit(dim='time', deg=deg)
    out = da - xr.polyval(da.time, trend).polyfit_coefficients
    out.attrs = da.attrs
    return out


def my_diff(y, dim="time"):
    """First difference y(t) - y(t-1), labeled by the later time; the first
    value is NaN so the result keeps the input's length and coordinates."""
    dy = y.diff(dim, label="upper")
    if np.issubdtype(y.dtype, np.datetime64):
        fill = np.datetime64("NaT")
    elif np.issubdtype(y.dtype, np.timedelta64):
        fill = np.timedelta64("NaT")
    else:
        fill = np.nan
    pad = xr.full_like(y.isel({dim: 0}), fill_value=fill).expand_dims({dim: [y[dim].values[0]]})
    out = xr.concat([pad, dy], dim=dim)
    out = out.assign_coords({dim: y[dim]})
    out.attrs.update(y.attrs)
    return out


def lagged(ds, lmax=LMAX):
    """Stack ds shifted forward by 0..lmax-1 months along a new `lag` dim:
    lagged(ds).isel(lag=k) at time t holds ds at time t+k (NaN past the end)."""
    return xr.concat([ds.shift(time=-k) for k in range(lmax)],
                     dim=xr.DataArray(np.arange(lmax), dims='lag'))


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def _read_inputs():
    """Read the inputs once: ERSSTv6 sst (Niño-3.4 region) and NOAAGlobalTemp anom."""
    with xr.open_dataset(SST_PATH) as ds:
        sst = ds.load().rename({'lat': 'latitude', 'lon': 'longitude'}).sst
    with xr.open_dataset(TEMPERATURE_PATH) as ds:
        t = ds.load().rename({'lat': 'latitude', 'lon': 'longitude'}).squeeze('z', drop=True).anom
    return sst, t


def load_grid(period=PERIOD):
    """Gridded surface temperature anomalies over `period`.

    Returns an xr.Dataset with ta (monthly climatology over `period`
    removed) and ta_detrend (ta with its linear trend removed per grid point).
    """
    _, t = _read_inputs()
    ta = remove_climatology(t.sel(time=period))
    ds = xr.Dataset({"ta": ta, "ta_detrend": detrend(ta)})
    print(f"load_grid: period {period.start} – {period.stop}, dims {dict(ds.sizes)}")
    return ds


def load_series(period=PERIOD):
    """Niño-3.4 and area-mean temperature anomaly series over `period`.

    Area means are taken on the full NOAAGlobalTemp record, then restricted
    to `period`; monthly climatologies are removed over `period`; linear
    trends are removed over `period`.

    Returns an xr.Dataset with n34a, gmt, gmt_tropical and their
    `_detrend` versions.
    """
    sst, t = _read_inputs()

    n34 = n34_average(sst).sel(time=period)
    gmt = global_mean(t).sel(time=period)
    gmt_tropical = tropical_average(t).sel(time=period)
    assert n34.time.equals(gmt.time), "ERSST and GlobalTemp time axes differ over period"

    n34a = remove_climatology(n34, long_name='Nino-3.4')
    gmt = remove_climatology(gmt, long_name='global')
    gmt_tropical = remove_climatology(gmt_tropical)

    ds = xr.Dataset({
        "n34a": n34a, "n34a_detrend": detrend(n34a),
        "gmt": gmt, "gmt_detrend": detrend(gmt),
        "gmt_tropical": gmt_tropical, "gmt_tropical_detrend": detrend(gmt_tropical),
    })
    print(f"load_series: period {period.start} – {period.stop}, "
          f"{ds.sizes['time']} months ({ds.sizes['time'] / 12:g} years); vars {list(ds)}")
    return ds


# ---------------------------------------------------------------------------
# Correlation and year-block bootstrap
# ---------------------------------------------------------------------------
def ac_by_month(x, y, dim="time", eps=1e-12, pairwise=None):
    """Calendar-month Pearson correlation of x and y along `dim`.

    Reductions in float64; result cast back to the input dtype and clipped
    to [-1, 1]. pairwise=None masks to jointly finite pairs whenever either
    input has a NaN.
    """
    group = f"{dim}.month"
    out_dtype = np.result_type(x.dtype, y.dtype)

    x = x.astype('float64', copy=False)
    y = y.astype('float64', copy=False)

    if pairwise is None:
        pairwise = bool((~np.isfinite(x)).any()) or bool((~np.isfinite(y)).any())
    if pairwise:
        ok = np.isfinite(x) & np.isfinite(y)
        x = x.where(ok)
        y = y.where(ok)

    mx = x.groupby(group).mean(dim, skipna=True)
    my = y.groupby(group).mean(dim, skipna=True)
    mxy = (x * y).groupby(group).mean(dim, skipna=True)
    mxx = (x * x).groupby(group).mean(dim, skipna=True)
    myy = (y * y).groupby(group).mean(dim, skipna=True)

    cov = mxy - mx * my
    var_x = mxx - mx * mx
    var_y = myy - my * my
    var_x = xr.where(var_x > eps, var_x, 0.0)
    var_y = xr.where(var_y > eps, var_y, 0.0)
    denom = np.sqrt(var_x * var_y)

    r = xr.where(denom > eps, cov / denom, np.nan).clip(-1.0, 1.0)
    r = r.astype(out_dtype, copy=False)
    r.attrs["long_name"] = "correlation"
    if "month" in r.coords:
        r["month"].attrs["long_name"] = "month"
    return r


def bootstrap_isel(da, dim, idx):
    """Resample `da` along `dim` with integer indices idx (nboot, n), keeping
    the `dim` coordinate 1-D. Returns dims ("bootstrap", dim, ...)."""
    idx = np.asarray(idx)
    if dim not in da.dims:
        raise ValueError(f"{dim!r} is not a dimension of da")
    if "bootstrap" in da.dims:
        raise ValueError("da already has a 'bootstrap' dimension")
    if not np.issubdtype(idx.dtype, np.integer):
        raise TypeError("idx must be integer indices")
    if idx.ndim != 2 or idx.shape[1] != da.sizes[dim]:
        raise ValueError(f"idx must have shape (nboot, {da.sizes[dim]})")

    boot = da.isel({dim: xr.DataArray(idx, dims=("bootstrap", dim))})
    if dim in boot.coords:
        boot = boot.drop_vars(dim)
    return boot.assign_coords({dim: da[dim]})


def year_block_idx(time, nboot, seed=42, dim="time", block=12):
    """Bootstrap indices resampling consecutive `block`-month blocks (with
    replacement), defined by position from the first time step — e.g.
    Jun 1979–May 2026 gives 47 Jun→May blocks. Requires gap-free monthly
    time whose length is a multiple of `block`. Returns (bootstrap, time)."""
    rng = np.random.default_rng(seed)
    ntime = time.size
    if ntime % block != 0:
        raise ValueError(
            f"year_block_idx requires time length to be a multiple of {block}. "
            f"Found {ntime} steps ({ntime / block:.3f} blocks).")
    nblock = ntime // block
    ords = time.dt.year.values * 12 + (time.dt.month.values - 1)
    if not np.all(np.diff(ords) == 1):
        raise ValueError("time must be monotonic, gap-free monthly steps")
    block_pos = np.arange(ntime).reshape(nblock, block)
    sampled = rng.integers(0, nblock, size=(nboot, nblock))
    idx = block_pos[sampled].reshape(nboot, ntime)
    return xr.DataArray(idx, dims=("bootstrap", dim))


def ac_by_month_ci(x, y, dim='time', eps=1e-12, alpha=0.05, nboot=1000, seed=42):
    """Calendar-month correlation with year-block bootstrap.

    Returns (r0, lower, upper, p): r0 from the original sample; lower/upper
    the alpha/2, 1-alpha/2 bootstrap quantiles; p the two-sided bootstrap
    p-value for r = 0, 2*min(P(r*>0), P(r*<=0)).
    """
    r0 = ac_by_month(x, y, dim=dim, eps=eps)

    ok = np.isfinite(x) & np.isfinite(y)
    x = x.where(ok)
    y = y.where(ok)

    idx = year_block_idx(x[dim], nboot=nboot, seed=seed)
    x = bootstrap_isel(x, dim, idx)
    y = bootstrap_isel(y, dim, idx)
    r = ac_by_month(x, y, dim=dim, eps=eps)

    lower, upper = r.quantile([alpha/2, 1 - alpha/2], 'bootstrap')
    p = (r > 0).mean('bootstrap')
    p = xr.apply_ufunc(np.minimum, 2*p, 2*(1 - p))
    return r0, lower, upper, p


def ac_ci(x, y, dim='time', alpha=0.05, method='block', nboot=1000, seed=42):
    """All-months (pooled) correlation with bootstrap CI and p-value.

    method='block': year-block bootstrap (year_block_idx); otherwise iid
    resampling of time steps. Returns (r0, lower, upper, p) as in
    ac_by_month_ci.
    """
    x, y = xr.align(x, y, join="inner")
    r0 = xr.corr(x, y, dim=dim)

    if method == 'block':
        idx = year_block_idx(x[dim], nboot=nboot, seed=seed)
    else:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, x.sizes[dim], size=(nboot, x.sizes[dim]))
        idx = xr.DataArray(idx, dims=("bootstrap", dim))

    x = bootstrap_isel(x, dim, idx)
    y = bootstrap_isel(y, dim, idx)
    r = xr.corr(x, y, dim=dim)

    lower, upper = r.quantile([alpha/2, 1 - alpha/2], 'bootstrap')
    p = (r > 0).mean('bootstrap', skipna=True)
    p = xr.apply_ufunc(np.minimum, 2*p, 2*(1 - p))
    return r0, lower, upper, p


def ac_ci_with_loop(x, y, dim="time", alpha=0.05, nboot=1000, seed=42, dtype=np.float32):
    """Pooled correlation with year-block bootstrap, looping over replicates
    so bootstrap-expanded copies of x and y are never built (for grids).
    Returns (r0, lower, upper, p) as in ac_ci with method='block'; bootstrap
    correlations are stored as `dtype`.
    """
    x, y = xr.align(x, y, join="inner")
    r0 = xr.corr(x, y, dim=dim)

    idx = year_block_idx(x[dim], nboot=nboot, seed=seed)
    boot_coord = idx["bootstrap"] if "bootstrap" in idx.coords else xr.DataArray(
        np.arange(nboot), dims="bootstrap", name="bootstrap")
    out_dims = ("bootstrap",) + r0.dims
    out_coords = {"bootstrap": boot_coord}
    for d in r0.dims:
        out_coords[d] = r0.coords[d]

    r_data = np.empty((nboot,) + tuple(r0.shape), dtype=dtype)
    for b in range(nboot):
        idx_b = idx.isel(bootstrap=b)
        rb = xr.corr(x.isel({dim: idx_b}), y.isel({dim: idx_b}), dim=dim)
        r_data[b, ...] = np.asarray(rb.data, dtype=dtype)
    r = xr.DataArray(r_data, dims=out_dims, coords=out_coords, name="r_boot")

    lower, upper = r.quantile([alpha/2, 1 - alpha/2], dim="bootstrap")
    ppos = (r > 0).mean("bootstrap")
    p = xr.apply_ufunc(np.minimum, 2 * ppos, 2 * (1 - ppos)).rename("p_value")
    return r0, lower, upper, p


# ---------------------------------------------------------------------------
# Axis labels
# ---------------------------------------------------------------------------
def format_lon(lon):
    lon = lon % 360
    if lon == 0 or lon == 180:
        return f"{int(lon)}"
    if lon < 180:
        return f"{int(lon)}E"
    return f"{int(360 - lon)}W"


def format_lat(lat):
    if lat == 0:
        return "EQ"
    if lat > 0:
        return f"{int(lat)}N"
    return f"{int(-lat)}S"


# ---------------------------------------------------------------------------
# Basin sums and longitude rolling
# ---------------------------------------------------------------------------
def basin_sum(x, basin_key, tlat=TLAT):
    """Area-weighted total over a BASINS box (±tlat) divided by the total
    tropical (±tlat) area, so each value is the contribution of the box to the tropical mean.
    Handles 0–360 or -180–180 longitudes and boxes wrapping past 360."""
    lon_lo, lon_hi = BASINS[basin_key]["lon"]

    x = x.sortby("latitude")
    lon = x["longitude"]
    lat = x["latitude"]
    lat_mask = (lat >= -tlat) & (lat <= tlat)

    if float(lon.min()) >= 0:
        if lon_hi <= 360:
            lon_mask = (lon >= lon_lo) & (lon <= lon_hi)
        else:
            lon_mask = (lon >= lon_lo) | (lon <= lon_hi - 360)
    else:
        lo = lon_lo if lon_lo <= 180 else lon_lo - 360
        hi = lon_hi if lon_hi <= 180 else lon_hi - 360
        if lo <= hi:
            lon_mask = (lon >= lo) & (lon <= hi)
        else:
            lon_mask = (lon >= lo) | (lon <= hi)

    x_sel = x.where(lon_mask & lat_mask, drop=True)
    num = x_sel.weighted(np.cos(np.deg2rad(x_sel["latitude"]))).sum(["longitude", "latitude"])

    area2d = xr.ones_like(x.isel(time=0)).where(lat_mask)
    den = (np.cos(np.deg2rad(lat)) * area2d).sum(["latitude", "longitude"])

    y = num / den
    y.attrs = x.attrs.copy()
    y.attrs["basin"] = BASINS[basin_key]["label"]
    return y


def roll_longitude(da, lon_shift=45, lon_name='longitude'):
    """Roll so longitudes run from lon_shift to lon_shift + 360 (relabeled,
    not wrapped back into 0–360)."""
    lon = da[lon_name]
    dx = (lon[1] - lon[0]).values
    lon_roll = int(lon_shift / dx)
    da_rolled = da.roll({lon_name: -lon_roll}, roll_coords=False)
    return da_rolled.assign_coords({lon_name: lon.values + lon_shift})


# ---------------------------------------------------------------------------
# ENSO composites
# ---------------------------------------------------------------------------
# ENSO years from NOAA CPC ONI v6 (ERSSTv6-based) DJF values
# (https://www.cpc.ncep.noaa.gov/products/analysis_monitoring/enso/oni/v6/).
# ONI names events by the Jan year; here a year is the June start of the
# June–May window, so ONI Jan year - 1 (e.g. 1997/98 El Niño -> 1997).
ENSO_WARM = np.array([1980, 1983, 1987, 1988, 1992, 1995, 1998, 2003,
                      2005, 2007, 2010, 2015, 2016, 2019, 2020, 2024]) - 1
ENSO_COOL = np.array([1984, 1985, 1989, 1996, 1999, 2000, 2001, 2006,
                      2008, 2009, 2011, 2012, 2018, 2021, 2022, 2023]) - 1

START_MONTH = 6   # composite windows start in June
NMONTHS = 16      # June of year 0 through September of year +1
MONTH_LETTERS = [calendar.month_abbr[(START_MONTH - 1 + i) % 12 + 1][0] for i in range(NMONTHS)]


def _window_end(yr, start_month, nmonths):
    """Label of the last month of the window starting at yr-start_month."""
    return np.datetime64(f"{yr}-{start_month:02d}", "M") + np.timedelta64(nmonths - 1, "M")


def complete_window_years(time, start_month=START_MONTH, nmonths=NMONTHS):
    """Years whose `nmonths` window starting in `start_month` lies within `time`."""
    t_last = time.max().values.astype("datetime64[M]")
    years = np.unique(time.dt.year.where(time.dt.month == start_month, drop=True).astype(int))
    return np.array([yr for yr in years if _window_end(yr, start_month, nmonths) <= t_last])


def extract_windows(da, years, nmonths=NMONTHS, start_month=START_MONTH):
    """Stack the `nmonths`-month windows starting in `start_month` of each
    year in `years`: dims (enso_year, enso_month, ...), enso_month 0-based.

    Each window is selected by label, from its first to its last month.
    Windows with fewer than `nmonths` months (data gaps or the record end)
    are dropped.
    """
    windows = []
    kept_years = []
    for yr in years:
        start = f"{yr}-{start_month:02d}"
        end = str(_window_end(yr, start_month, nmonths))
        da_slice = da.sel(time=slice(start, end))
        if da_slice.sizes['time'] < nmonths:
            continue
        windows.append(da_slice.assign_coords(time=np.arange(nmonths)))
        kept_years.append(yr)
    return (xr.concat(windows, dim=xr.DataArray(kept_years, dims="enso_year", name="enso_year"))
            .rename({"time": "enso_month"}))


def permutation_test_window(da, years, all_years, nmonths=NMONTHS, nboot=1000,
                            start_month=START_MONTH, seed=42, chunk=50):
    """Two-sided permutation test of a composite mean: p = fraction of
    composites of len(years) years drawn without replacement from all_years
    with |null| >= |observed|.

    Works for series and grids: the permutations (argsort of
    uniforms, seed `seed`) are drawn up front and evaluated `chunk` at a
    time, so memory stays bounded on grids and the random stream does not
    depend on the input's shape.
    """
    years = np.asarray(years)
    all_years = np.asarray(all_years)
    n, n_all = len(years), len(all_years)
    if n > n_all:
        raise ValueError("len(years) cannot exceed len(all_years) when sampling without replacement.")

    observed = extract_windows(da, years, nmonths, start_month=start_month).mean("enso_year")
    abs_observed = np.abs(observed)

    rng = np.random.default_rng(seed=seed)
    idx = rng.random((nboot, n_all)).argsort(axis=1)[:, :n]

    all_windows = extract_windows(da, all_years, nmonths, start_month=start_month)
    exceed = xr.zeros_like(observed, dtype=np.int64)
    for b0 in range(0, nboot, chunk):
        idx_c = xr.DataArray(idx[b0:b0 + chunk], dims=("bootstrap", "enso_year"))
        null = all_windows.isel(enso_year=idx_c).mean("enso_year")
        exceed = exceed + (np.abs(null) >= abs_observed).sum("bootstrap")
    p = exceed / nboot
    p.attrs.update(nboot=nboot, sample_size=n, start_month=start_month, nmonths=nmonths)
    return p


def composite_anomalies(detrended=True):
    """Temperature anomalies used in the composites, detrended or not, with
    their monthly climatology removed (again, after detrending), and the
    years with complete composite windows."""
    grid = load_grid()
    ta = grid.ta_detrend if detrended else grid.ta
    t2_anom = ta.groupby('time.month') - ta.groupby('time.month').mean('time')
    t2_anom.attrs["units"] = 'degC'
    # Unnamed: xarray would otherwise build a colorbar label from the name.
    t2_anom = t2_anom.rename(None)

    all_years = complete_window_years(t2_anom.time)
    assert np.isin(np.concatenate([ENSO_WARM, ENSO_COOL]), all_years).all()
    print(f"composites: {'detrended' if detrended else 'not detrended'}; "
          f"{len(all_years)} complete years {all_years[0]}–{all_years[-1]}; "
          f"{len(ENSO_WARM)} warm, {len(ENSO_COOL)} cool")
    return t2_anom, all_years
