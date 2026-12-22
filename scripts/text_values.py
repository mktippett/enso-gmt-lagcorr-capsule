# %% [markdown]
# # Values behind statements in the text that have no figure
#
# | Output | Statement |
# |---|---|
# | `values/gmst-trend-variance.txt` | Share of monthly GMST variance explained by a linear trend, 1950–1998 and 1979–2026 (Summary) |
# | `values/nino34-trends.txt` | Niño-3.4 trends are weak and not significant, yet explain the offsets of the curves in Fig. 2 (Results) |
# | `values/nino34-persistence.txt` | Niño-3.4 persistence changes little between February and March target months; April and May values are modestly correlated with the following winter (Results) |

# %%
import numpy as np
import xarray as xr
from scipy.stats import false_discovery_control

from config import PERIOD
from lib import MONTH_STR, ac_by_month_ci, lagged, load_series, write_values

SEED = 42
ds = load_series()


def month_name(m):
    return MONTH_STR[int(m) - 1]


# %% [markdown]
# ## GMST variance explained by a linear trend
#
# 1 − var(detrended GMST) / var(GMST anomaly), with the monthly climatology and
# the linear trend both computed over the period in question.

# %%
def trend_share(period):
    series = load_series(period)
    return float(1 - series.gmt_detrend.var("time") / series.gmt.var("time"))


lines = ["Share of monthly GMST variance explained by a linear trend", ""]
for period in [slice("1950-06-01", "1998-05-01"), PERIOD]:
    lines.append(f"June {period.start[:4]} - May {period.stop[:4]}: {trend_share(period):.2f}")
write_values("gmst-trend-variance.txt", "\n".join(lines) + "\n")


# %% [markdown]
# ## Trends by calendar month and their contribution to Fig. 2
#
# The trend in each calendar month is tested through r(x, year) over the 47
# June–May years with a two-sided permutation test that shuffles years (10,000
# permutations), p = (1 + k) / (1 + n).
#
# With both series indexed by June–May year y, the correlation of Niño-3.4 in
# base month b with temperature in target month t separates exactly into
#
# r(N_b, T_t) = r(N_b, y) r(T_t, y) + √(1 − r(N_b, y)²) √(1 − r(T_t, y)²) r(N_b′, T_t′),
#
# where ′ denotes the residual from the linear trend of that calendar month.
# The first term is the contribution of the trends.

# %%
NPERM = 10_000
SERIES = {"Nino-3.4": "n34a", "GMST": "gmt", "TMST": "gmt_tropical"}
MONTHS = [6, 7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5]
BASE_MONTHS = [6, 7, 8, 9, 10, 11, 12, 1, 2]
TARGET_MONTHS = [1, 2]


def by_june_may_year(da):
    """(time) -> (jyear, month): jyear is the year in which the June–May year starts."""
    jyear = da.time.dt.year - (da.time.dt.month < 6)
    out = (da.assign_coords(jyear=jyear, month=da.time.dt.month)
             .set_index(time=["jyear", "month"]).unstack("time"))
    assert not out.isnull().any(), "incomplete June–May years"
    return out


def trend_residual(x, year):
    """Residual of x from a least-squares line in `year` along jyear."""
    xa, ya = x - x.mean("jyear"), year - year.mean("jyear")
    return xa - (xa * ya).sum("jyear") / (ya ** 2).sum("jyear") * ya


x = xr.concat([by_june_may_year(ds[v]) for v in SERIES.values()],
              dim=xr.DataArray(list(SERIES), dims="series", name="series"))
year = x.jyear.astype(float)
r_time = xr.corr(x, year, dim="jyear")
slope = xr.cov(x, year, dim="jyear") / year.var("jyear", ddof=1) * 10   # °C/decade

rng = np.random.default_rng(SEED)
perm = xr.DataArray(np.argsort(rng.random((NPERM, x.sizes["jyear"])), axis=1), dims=("perm", "jyear"))
year_perm = year.isel(jyear=perm).drop_vars("jyear")
r_perm = xr.corr(x.drop_vars("jyear"), year_perm, dim="jyear")
p = (1 + (abs(r_perm) >= abs(r_time) - 1e-12).sum("perm")) / (1 + NPERM)
p_bh = xr.apply_ufunc(false_discovery_control, p, input_core_dims=[["month"]],
                      output_core_dims=[["month"]], vectorize=True)

nino = x.sel(series="Nino-3.4", month=BASE_MONTHS, drop=True).rename(month="base")
temp = x.sel(series=["GMST", "TMST"], month=TARGET_MONTHS).rename(month="target")
r_nino = r_time.sel(series="Nino-3.4", month=BASE_MONTHS, drop=True).rename(month="base")
r_temp = r_time.sel(series=["GMST", "TMST"], month=TARGET_MONTHS).rename(month="target")
r_raw = xr.corr(nino, temp, dim="jyear")
r_resid = xr.corr(trend_residual(nino, year), trend_residual(temp, year), dim="jyear")
trend_term = r_nino * r_temp
resid_term = np.sqrt(1 - r_nino ** 2) * np.sqrt(1 - r_temp ** 2) * r_resid
assert float(abs(trend_term + resid_term - r_raw).max()) < 1e-5

lines = ["Linear trend by calendar month, June 1979 - May 2026",
         "r = correlation with year; p = two-sided permutation p-value;",
         "p_BH = Benjamini-Hochberg adjusted over the 12 months", ""]
for s in SERIES:
    lines += [s, f"  {'month':<6}{'degC/decade':>12}{'r':>7}{'p':>8}{'p_BH':>8}"]
    for m in MONTHS:
        k = dict(series=s, month=m)
        lines.append(f"  {month_name(m):<6}{float(slope.sel(k)):>12.3f}{float(r_time.sel(k)):>7.2f}"
                     f"{float(p.sel(k)):>8.4f}{float(p_bh.sel(k)):>8.4f}")
    lines.append("")
lines += ["Correlation of Nino-3.4 (base month) with temperature (target month),",
          "not detrended, as the sum of a trend term and a residual term", ""]
june_first = lambda m: (int(m) - 6) % 12
for s in ["GMST", "TMST"]:
    for t in TARGET_MONTHS:
        lines += [f"{s}, target month {month_name(t)}",
                  f"  {'base':<6}{'r':>7}{'trend':>8}{'residual':>10}"]
        for b in BASE_MONTHS:
            if june_first(b) > june_first(t):   # target precedes base
                continue
            k = dict(series=s, target=t, base=b)
            lines.append(f"  {month_name(b):<6}{float(r_raw.sel(k)):>7.2f}"
                         f"{float(trend_term.sel(k)):>+8.2f}{float(resid_term.sel(k)):>+10.2f}")
        lines.append("")
write_values("nino34-trends.txt", "\n".join(lines).rstrip() + "\n")


# %% [markdown]
# ## Niño-3.4 persistence
#
# Correlation of Niño-3.4 in a base month with Niño-3.4 at lags of 0–16 months,
# computed as in Fig. 2 (year-block bootstrap, 1000 resamples).

# %%
lines = ["Lag correlation of Nino-3.4 with itself, June 1979 - May 2026",
         "Rows: base month; columns: lag in months; * p < 0.05, two-sided bootstrap"]
for title, var in [("Not detrended", "n34a"), ("Detrended", "n34a_detrend")]:
    r, _, _, p_boot = ac_by_month_ci(ds[var], lagged(ds[var]), seed=SEED)
    assert float(abs(r.sel(lag=0) - 1).max()) < 1e-5
    lines += ["", title, "      " + "".join(f"{int(k):>7d}" for k in r.lag)]
    for m in MONTHS:
        cells = "".join(f"{float(r.sel(month=m, lag=k)):>6.2f}"
                        + ("*" if float(p_boot.sel(month=m, lag=k)) < 0.05 else " ") for k in r.lag)
        lines.append(f"  {month_name(m):<4}" + cells.rstrip())
write_values("nino34-persistence.txt", "\n".join(lines) + "\n")
